// One pool for all blocks from 64 KB up, header only.
//
// A solve takes and returns a few thousand big arrays. malloc fetches each of them from the system and gives it back:
// every page is cleared and faulted in again, 10 to 20 % of a short run. The pool reserves one range of addresses, hands
// out pieces of it (lowest address that fits, free neighbours joined at once) and keeps what is returned for the next
// request. On Linux the range asks for pages of 2 MB; on Windows memory is committed in steps of 2 MB as it is needed.
//
// It never holds much more than malloc would: free memory above max(256 MB, 1/8 of what is in use) goes back to the
// system, largest pieces first. Where no range can be reserved (a limit on the address space, FS_POOL=0, a build with
// the address sanitizer) take() returns nullptr and the caller uses malloc.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <new>
#include <vector>
#ifdef _WIN32
#include "win.hpp"
#else
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#ifdef __APPLE__
#define FS_POOL_DROP MADV_FREE // MADV_DONTNEED keeps the memory there
#else
#define FS_POOL_DROP MADV_DONTNEED
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define FS_POOL_OFF 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define FS_POOL_OFF 1
#endif
#endif

namespace fs {
namespace pool {

constexpr size_t kMin = (size_t)64 << 10;     // smaller blocks stay with malloc
constexpr size_t kPage = 4096;                // step of the block sizes
constexpr size_t kChunk = (size_t)2 << 20;    // step in which memory comes from the system and goes back
constexpr size_t kRange = (size_t)256 << 30;  // addresses asked for (only addresses, no memory)
constexpr size_t kKeep = (size_t)256 << 20;   // free memory that is always kept

struct Head {      // in the 64 bytes before the block
    uint64_t span; // whole piece, a multiple of kPage
    uint64_t size; // bytes asked for
    int32_t cat;   // category of the ledger (memtrack.hpp), -1: not booked
};

class Pool {
public:
    char *base = nullptr;
    size_t len = 0;

    Pool()
    {
#ifndef FS_POOL_OFF
        const char *e = std::getenv("FS_POOL");
        if (e && e[0] == '0') return;
#ifdef _WIN32
        for (size_t want = kRange; want >= ((size_t)4 << 30) && !base; want /= 2)
            if (char *p = (char *)VirtualAlloc(nullptr, want, MEM_RESERVE, PAGE_READWRITE)) set(p, want);
#else
        struct rlimit lim;
        if (getrlimit(RLIMIT_AS, &lim) == 0 && lim.rlim_cur != RLIM_INFINITY) return;
        for (size_t want = kRange; want >= ((size_t)4 << 30) && !base; want /= 2) {
            void *p = mmap(nullptr, want, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (p != MAP_FAILED) set((char *)p, want);
        }
#ifdef MADV_HUGEPAGE
        if (base) madvise(base, len, MADV_HUGEPAGE);
#endif
#endif
        if (base) free_[0] = len;
#endif
    }

    bool owns(const void *p) const { return (uintptr_t)p - (uintptr_t)base < len; } // len 0: never

    void *take(size_t n)
    {
        if (!base || n > len / 2) return nullptr;
        const size_t span = (n + 64 + kPage - 1) & ~(kPage - 1);
        size_t at;
        {
            std::lock_guard<std::mutex> lk(m_);
            auto it = free_.begin();
            while (it != free_.end() && it->second < span) ++it;
            if (it == free_.end()) return nullptr;
            at = it->first;
            const size_t rest = it->second - span;
            if (!back(at, span)) return nullptr;
            auto next = free_.erase(it);
            if (rest) free_.emplace_hint(next, at + span, rest);
            live_ += span;
        }
        Head *h = (Head *)(base + at);
        h->span = span;
        h->size = n;
        h->cat = -1;
        return base + at + 64;
    }

    static Head &head(void *p) { return *(Head *)((char *)p - 64); }

    void give(void *p)
    {
        const size_t span = (size_t)head(p).span;
        size_t at = (size_t)((char *)p - 64 - base), n = span;
        std::lock_guard<std::mutex> lk(m_);
        auto next = free_.lower_bound(at);
        if (next != free_.end() && at + n == next->first) {
            n += next->second;
            next = free_.erase(next);
        }
        bool joined = false;
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == at) {
                prev->second += n;
                joined = true;
            }
        }
        if (!joined) free_.emplace_hint(next, at, n);
        live_ -= span;
        const size_t keep = live_ / 8 > kKeep ? live_ / 8 : kKeep;
        if (backed_ > live_ && backed_ - live_ > keep) trim(keep / 2);
    }

    // What is free now will not fit what comes next: all of it goes back to the system, in whole chunks. With `holes` so do the
    // pieces of 64 KB and more in chunks that are partly in use, and what malloc holds free. That splits large pages and costs
    // a system call for each piece: once before the blocks that make the peak, not in a loop.
    void tidy(bool holes = false)
    {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (base) trim(0);
            if (base && holes) trim_edges();
        }
#ifdef __GLIBC__
        if (holes) malloc_trim(0);
#endif
    }

private:
    std::mutex m_;
    std::map<size_t, size_t> free_;                    // free pieces: offset, length; its nodes are far below kMin
    unsigned char has_[kRange / kChunk] = {};          // the chunk has memory behind it; 2: not behind all of its pages (Windows)
    size_t live_ = 0, backed_ = 0;

    void set(char *p, size_t want) // cut to whole chunks at chunk addresses: a page of 2 MB needs that
    {
        char *a = (char *)(((uintptr_t)p + kChunk - 1) & ~(uintptr_t)(kChunk - 1));
        len = (want - (size_t)(a - p)) & ~(kChunk - 1);
        base = a;
    }
    bool back(size_t at, size_t n)
    {
        const size_t c1 = (at + n - 1) / kChunk + 1;
        for (size_t c = at / kChunk; c < c1;) {
            if (has_[c]) {
#ifdef _WIN32
                if (has_[c] == 2) { // pages that have memory already keep what is in them
                    const size_t lo = std::max(at, c * kChunk), hi = std::min(at + n, (c + 1) * kChunk);
                    if (!VirtualAlloc(base + lo, hi - lo, MEM_COMMIT, PAGE_READWRITE)) return false;
                }
#endif
                c++;
                continue;
            }
            size_t e = c + 1;
            while (e < c1 && !has_[e]) e++;
#ifdef _WIN32
            if (!VirtualAlloc(base + c * kChunk, (e - c) * kChunk, MEM_COMMIT, PAGE_READWRITE)) return false;
#endif
            backed_ += (e - c) * kChunk;
            for (; c < e; c++) has_[c] = 1;
        }
        return true;
    }
    void trim_edges() // after trim(0): the free pieces of chunks that are partly in use
    {
        auto drop = [&](size_t lo, size_t hi) { // within one chunk
            if (hi < lo + kMin || !has_[lo / kChunk]) return;
#ifdef _WIN32
            if (VirtualFree(base + lo, hi - lo, MEM_DECOMMIT)) has_[lo / kChunk] = 2;
#else
            static const size_t page = (size_t)std::max(sysconf(_SC_PAGESIZE), 1L); // 16 or 64 KB on ARM64: only pages that are free as a whole
            lo = (lo + page - 1) / page * page;
            hi = hi / page * page;
            if (hi > lo) madvise(base + lo, hi - lo, FS_POOL_DROP);
#endif
        };
        for (const auto &f : free_) {
            const size_t lo = f.first, hi = lo + f.second, up = (lo / kChunk + 1) * kChunk, down = hi / kChunk * kChunk;
            drop(lo, std::min(hi, up));
            if (down >= up) drop(down, hi);
        }
    }
    void trim(size_t keep) // the largest free pieces first, until at most `keep` free bytes have memory behind them
    {
        std::vector<std::pair<size_t, size_t>> big; // length, offset
        big.reserve(2048); // 32 KB: must stay below kMin, the lock is held
        for (const auto &f : free_)
            if (f.second >= kChunk && big.size() < 2048) big.push_back({f.second, f.first});
        while (!big.empty() && backed_ > live_ + keep) {
            size_t b = 0;
            for (size_t i = 1; i < big.size(); i++)
                if (big[i].first > big[b].first) b = i;
            const size_t c1 = (big[b].second + big[b].first) / kChunk;
            for (size_t c = (big[b].second + kChunk - 1) / kChunk; c < c1;) {
                if (!has_[c]) { c++; continue; }
                size_t e = c + 1;
                while (e < c1 && has_[e]) e++;
#ifdef _WIN32
                VirtualFree(base + c * kChunk, (e - c) * kChunk, MEM_DECOMMIT);
#else
                madvise(base + c * kChunk, (e - c) * kChunk, FS_POOL_DROP);
#endif
                backed_ -= (e - c) * kChunk;
                for (; c < e; c++) has_[c] = 0;
            }
            big[b] = big.back();
            big.pop_back();
        }
    }
};

inline Pool &pool() // never destroyed: blocks are returned until the very end of the program
{
    alignas(Pool) static unsigned char room[sizeof(Pool)];
    static Pool *p = ::new ((void *)room) Pool;
    return *p;
}

// FS_FILL=1 (a test): every block of operator new is handed out full of NaN, integers -1. Code that relies on fresh memory
// being zero then fails at once.
inline bool fill()
{
    static const bool on = [] { const char *e = std::getenv("FS_FILL"); return e && e[0] == '1'; }();
    return on;
}

// For code that calls malloc and free itself.
inline void *get(size_t n)
{
    if (n >= kMin)
        if (void *p = pool().take(n)) return p;
    return std::malloc(n);
}
inline void put(void *p)
{
    if (!p) return;
    if (pool().owns(p)) pool().give(p);
    else std::free(p);
}

} // namespace pool
} // namespace fs
