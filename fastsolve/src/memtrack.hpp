// Memory instrumentation, header only: phase snapshots of the process counters and a ledger of big buffers.
//
//   fs::mem::mark("setup")      end of a phase: WS, peak WS, commit, peak commit and private MB of the process,
//                               the ledger MB and (with --backend ocl) the live device MB
//   fs::mem::Scope s("hier")    big allocations made inside the scope are booked to category "hier"
//   fs::mem::json()             the `"mem": {...}` block of the run JSON (phases + ledger + device)
//
// The ledger sees every block of the pool (64 KB and up) and, where there is no pool, every allocation of 1 MB and up made
// with operator new / new[] / std::vector (not malloc, Eigen's aligned_malloc or the OpenCL runtime). operator new/delete are
// replaced in main.cpp only (FS_MEMTRACK_DEFINE), so the other targets just get the (empty) API. Blocks from 64 KB up come from the pool of bigpool.hpp; the ledger costs
// a big one two atomic adds. Nothing here runs inside a solve loop.
// FS_MEMTRACK=0 turns the big-block header off at run time (then the ledger stays empty).
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <vector>
#include "bigpool.hpp"
#include "win.hpp"
#ifdef __APPLE__
#include <sys/resource.h>
#endif

namespace fs {
namespace mem {

constexpr size_t kBig = (size_t)1 << 20;
constexpr int kMaxCat = 48;

struct Proc {
    double ws = 0, peak_ws = 0, commit = 0, peak_commit = 0, priv = 0; // MB
};

inline Proc proc()
{
    Proc p;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX c;
    std::memset(&c, 0, sizeof c);
    c.cb = sizeof c;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&c, sizeof c)) {
        p.ws = (double)c.WorkingSetSize / 1048576.0;
        p.peak_ws = (double)c.PeakWorkingSetSize / 1048576.0;
        p.commit = (double)c.PagefileUsage / 1048576.0;
        p.peak_commit = (double)c.PeakPagefileUsage / 1048576.0;
        p.priv = (double)c.PrivateUsage / 1048576.0;
    }
#else
#ifdef __APPLE__
    struct rusage ru; // no /proc there: only the peak
    if (getrusage(RUSAGE_SELF, &ru) == 0) p.peak_ws = (double)ru.ru_maxrss / 1048576.0;
#endif
    if (FILE *f = std::fopen("/proc/self/status", "r")) {
        char ln[256];
        while (std::fgets(ln, sizeof ln, f)) {
            double kb;
            if (std::sscanf(ln, "VmRSS: %lf", &kb) == 1) p.ws = kb / 1024.0;
            else if (std::sscanf(ln, "VmHWM: %lf", &kb) == 1) p.peak_ws = kb / 1024.0;
            else if (std::sscanf(ln, "VmSize: %lf", &kb) == 1) p.commit = kb / 1024.0;
            else if (std::sscanf(ln, "VmPeak: %lf", &kb) == 1) p.peak_commit = kb / 1024.0;
            else if (std::sscanf(ln, "RssAnon: %lf", &kb) == 1) p.priv = kb / 1024.0;
        }
        std::fclose(f);
    }
    const double range = (double)pool::pool().len / 1048576.0; // addresses of the pool, not memory
    if (p.commit > range) p.commit -= range;
    if (p.peak_commit > range) p.peak_commit -= range;
#endif
    return p;
}

struct Ledger {
    std::atomic<long long> cur[kMaxCat], peak[kMaxCat];
    std::atomic<long long> tot, tot_peak, n_big;
    std::atomic<int> active, ncat;
    char names[kMaxCat][24];
};
inline Ledger g_led; // static storage: zero before the first allocation, no constructor to run
inline std::mutex &mtx() { static std::mutex m; return m; }

inline int cat_id(const char *name)
{
    Ledger &L = g_led;
    int n = L.ncat.load();
    for (int i = 0; i < n; i++)
        if (std::strncmp(L.names[i], name, sizeof L.names[i] - 1) == 0) return i;
    std::lock_guard<std::mutex> lk(mtx());
    n = L.ncat.load();
    if (n == 0) { // category 0 is the default one: whatever no Scope claims
        std::strcpy(L.names[0], "other");
        L.ncat.store(n = 1);
    }
    for (int i = 0; i < n; i++)
        if (std::strncmp(L.names[i], name, sizeof L.names[i] - 1) == 0) return i;
    if (n >= kMaxCat - 1) return kMaxCat - 1; // overflow bucket
    std::strncpy(L.names[n], name, sizeof L.names[n] - 1);
    L.ncat.store(n + 1);
    return n;
}

// The active category is process wide (not per thread): an OpenMP team allocates for the phase its master is in.
struct Scope {
    int prev;
    explicit Scope(const char *name) : prev(g_led.active.load()) { g_led.active.store(cat_id(name)); }
    void set(const char *name) { g_led.active.store(cat_id(name)); } // switch category, still restored at scope exit
    ~Scope() { g_led.active.store(prev); }
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;
};

inline void peak_max(std::atomic<long long> &pk, long long v)
{
    long long p = pk.load(std::memory_order_relaxed);
    while (v > p && !pk.compare_exchange_weak(p, v, std::memory_order_relaxed)) {}
}
inline void led_add(int cat, long long n)
{
    Ledger &L = g_led;
    peak_max(L.peak[cat], L.cur[cat].fetch_add(n, std::memory_order_relaxed) + n);
    peak_max(L.tot_peak, L.tot.fetch_add(n, std::memory_order_relaxed) + n);
    L.n_big.fetch_add(1, std::memory_order_relaxed);
}
inline void led_sub(int cat, long long n)
{
    g_led.cur[cat].fetch_sub(n, std::memory_order_relaxed);
    g_led.tot.fetch_sub(n, std::memory_order_relaxed);
}

// ---- big blocks: header page-aligned, user pointer = header + 64, so  (uintptr_t)p % 4096 == 64
constexpr uint64_t kMagic = 0x46534D454D424947ull; // "FSMEMBIG"
struct BigHdr {
    uint64_t magic;
    void *raw;
    uint64_t size;
    int32_t cat;
};
inline bool enabled()
{
    static const bool on = [] { const char *e = std::getenv("FS_MEMTRACK"); return !(e && e[0] == '0'); }();
    return on;
}
// The user pointers of the live big blocks. delete must tell a big block from any other without reading the 64 bytes
// before p, which for a block of malloc are not its own. Open addressing, under a spin lock (a mutex could allocate);
// only pointers with p % 4096 == 64 are looked up. Constant-initialized: operator new may run before main.
struct BigSet {
    static constexpr size_t N = (size_t)1 << 14; // 16384 slots, half of them used at most: 8192 live blocks of 1 MB up
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    void *slot[N] = {};
    size_t n = 0;
    static size_t at(const void *p) { return (size_t)((((uintptr_t)p >> 12) * 0x9E3779B97F4A7C15ull) >> 50); } // 14 bits
    void lock() { while (busy.test_and_set(std::memory_order_acquire)) {} }
    void unlock() { busy.clear(std::memory_order_release); }
    bool add(void *p) // false: full, the block is then not booked
    {
        lock();
        const bool room = n < N / 2;
        if (room) {
            size_t i = at(p);
            while (slot[i]) i = (i + 1) & (N - 1);
            slot[i] = p;
            n++;
        }
        unlock();
        return room;
    }
    bool take(void *p) // true: p was a big block, now removed
    {
        lock();
        size_t i = at(p);
        while (slot[i] && slot[i] != p) i = (i + 1) & (N - 1);
        const bool found = slot[i] != nullptr;
        if (found) { // backward-shift deletion keeps every chain unbroken
            slot[i] = nullptr;
            n--;
            for (size_t j = (i + 1) & (N - 1); slot[j]; j = (j + 1) & (N - 1)) {
                const size_t k = at(slot[j]);
                if (i <= j ? (i < k && k <= j) : (i < k || k <= j)) continue; // its home lies between: it may stay
                slot[i] = slot[j];
                slot[j] = nullptr;
                i = j;
            }
        }
        unlock();
        return found;
    }
};
inline BigSet g_bigs;

inline void *big_alloc(size_t n)
{
    char *raw = (char *)std::malloc(n + 4096 + 64);
    if (!raw) return nullptr;
    char *a = (char *)(((uintptr_t)raw + 4095) & ~(uintptr_t)4095);
    if (!g_bigs.add(a + 64)) { std::free(raw); return std::malloc(n); } // not booked
    BigHdr *h = (BigHdr *)a;
    h->magic = kMagic;
    h->raw = raw;
    h->size = n;
    h->cat = g_led.active.load(std::memory_order_relaxed);
    led_add(h->cat, (long long)n);
    return a + 64;
}
// true: p is a big block (then no longer listed, so big_free must follow)
inline bool take_big(void *p)
{
    return ((uintptr_t)p & 4095) == 64 && g_bigs.take(p);
}
inline void big_free(void *p)
{
    BigHdr *h = (BigHdr *)((char *)p - 64);
    led_sub(h->cat, (long long)h->size);
    void *raw = h->raw;
    h->magic = 0;
    std::free(raw);
}

// live device MB of a backend (the OpenCL host sets it at its init), recorded with every mark
inline double (*&dev_live_fn())() { static double (*f)() = nullptr; return f; }

// ---- phase snapshots
struct Snap {
    std::string name;
    double t;
    Proc p;
    double ledger_mb, dev_mb;
};
inline std::vector<Snap> &snaps() { static std::vector<Snap> s; return s; }
inline double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline double t0_s()
{
    static const double t = now_s();
    return t;
}
inline void reset_run() // a new job in --batch mode: new phase list, the ledger peaks restart from what is live now
{
    std::lock_guard<std::mutex> lk(mtx());
    snaps().clear();
    for (int i = 0; i < g_led.ncat.load(); i++) g_led.peak[i].store(g_led.cur[i].load());
    g_led.tot_peak.store(g_led.tot.load());
    g_led.n_big.store(0);
}
inline void mark(const char *name)
{
    t0_s();
    Snap s{name, now_s() - t0_s(), proc(), (double)g_led.tot.load() / 1048576.0, dev_live_fn() ? dev_live_fn()() : -1.0};
    std::lock_guard<std::mutex> lk(mtx());
    snaps().push_back(std::move(s));
}
inline void mark_if_new(const char *name) // no second mark when the last phase already has this name
{
    {
        std::lock_guard<std::mutex> lk(mtx());
        if (!snaps().empty() && snaps().back().name == name) return;
    }
    mark(name);
}

// extra JSON members from a backend (the OpenCL host reports live / peak device MB here), set once at its init
inline std::function<std::string()> &ext_json()
{
    static std::function<std::string()> f;
    return f;
}

inline std::string fnum(double v)
{
    char b[40];
    std::snprintf(b, sizeof b, "%.1f", v);
    return b;
}

// The `"mem": {...}` member (no trailing comma/newline). Call at the end of the run, after the last mark().
inline std::string json()
{
    Ledger &L = g_led;
    cat_id("other");
    std::string j = "\"mem\": {\"phases\": [";
    {
        std::lock_guard<std::mutex> lk(mtx());
        bool first = true;
        for (const Snap &s : snaps()) {
            if (!first) j += ", ";
            first = false;
            j += "{\"name\": \"" + s.name + "\", \"t\": " + fnum(s.t * 1000.0) + ", \"ws_mb\": " + fnum(s.p.ws) + ", \"peak_ws_mb\": " + fnum(s.p.peak_ws) +
                 ", \"commit_mb\": " + fnum(s.p.commit) + ", \"peak_commit_mb\": " + fnum(s.p.peak_commit) + ", \"private_mb\": " + fnum(s.p.priv) +
                 ", \"ledger_mb\": " + fnum(s.ledger_mb) + (s.dev_mb >= 0.0 ? ", \"dev_mb\": " + fnum(s.dev_mb) : std::string()) + "}";
        }
    }
    const Proc e = proc();
    j += "], \"end\": {\"ws_mb\": " + fnum(e.ws) + ", \"peak_ws_mb\": " + fnum(e.peak_ws) + ", \"commit_mb\": " + fnum(e.commit) +
         ", \"peak_commit_mb\": " + fnum(e.peak_commit) + ", \"private_mb\": " + fnum(e.priv) + "}, \"ledger\": {";
    const int n = L.ncat.load();
    for (int i = 0; i < n; i++) {
        j += "\"" + std::string(L.names[i]) + "\": {\"cur_mb\": " + fnum((double)L.cur[i].load() / 1048576.0) + ", \"peak_mb\": " +
             fnum((double)L.peak[i].load() / 1048576.0) + "}, ";
    }
    j += "\"_total\": {\"cur_mb\": " + fnum((double)L.tot.load() / 1048576.0) + ", \"peak_mb\": " + fnum((double)L.tot_peak.load() / 1048576.0) +
         ", \"n_big_allocs\": " + std::to_string(L.n_big.load()) + "}}";
    if (ext_json()) {
        const std::string x = ext_json()();
        if (!x.empty()) j += ", " + x;
    }
    j += "}";
    return j;
}

} // namespace mem
} // namespace fs

#ifdef FS_MEMTRACK_DEFINE
// Replacement allocation functions (exactly one translation unit of the program: main.cpp)
#include <new>
void *operator new(std::size_t n)
{
    const bool book = n >= fs::mem::kBig && fs::mem::enabled();
    void *p = n >= fs::pool::kMin ? fs::pool::pool().take(n) : nullptr;
    if (p && fs::mem::enabled()) {
        const int cat = fs::mem::g_led.active.load(std::memory_order_relaxed);
        fs::pool::Pool::head(p).cat = cat;
        fs::mem::led_add(cat, (long long)n);
    }
    if (!p) p = book ? fs::mem::big_alloc(n) : std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    if (fs::pool::fill()) std::memset(p, 0xff, n);
    return p;
}
void *operator new[](std::size_t n) { return operator new(n); }
void *operator new(std::size_t n, const std::nothrow_t &) noexcept
{
    try { return operator new(n); } catch (...) { return nullptr; }
}
void *operator new[](std::size_t n, const std::nothrow_t &) noexcept
{
    try { return operator new(n); } catch (...) { return nullptr; }
}
void operator delete(void *p) noexcept
{
    if (!p) return;
    fs::pool::Pool &pool = fs::pool::pool();
    if (pool.owns(p)) {
        const fs::pool::Head &h = fs::pool::Pool::head(p);
        if (h.cat >= 0) fs::mem::led_sub(h.cat, (long long)h.size);
        pool.give(p);
    }
    else if (fs::mem::take_big(p)) fs::mem::big_free(p);
    else std::free(p);
}
void operator delete[](void *p) noexcept { operator delete(p); }
void operator delete(void *p, std::size_t) noexcept { operator delete(p); }
void operator delete[](void *p, std::size_t) noexcept { operator delete(p); }
void operator delete(void *p, const std::nothrow_t &) noexcept { operator delete(p); }
void operator delete[](void *p, const std::nothrow_t &) noexcept { operator delete(p); }
#endif
