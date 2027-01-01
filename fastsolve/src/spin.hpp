// A small team of threads for short jobs, and the waiting that it and the sparse Cholesky team (spchol_team.hpp) use.
// An OpenMP region of MinGW's libgomp costs a sleep and a wake (40 to 65 us); here part w of a job runs on worker w, which
// spins between jobs, and part 0 on the caller.
//
// Waiting: spin for a while, then sleep in the kernel until the awaited word changes. Never spin or yield without an end:
// where other programs want the same cores, a waiting thread holds the core of the thread it waits for, and a yield gives
// the core away for a whole time slice, thousands of times in a solve. A wait whose clock jumps was off its core: the
// machine is busy, and for a quarter of a second every wait sleeps at once and the parts of a job go to whoever is awake.
#pragma once
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#ifdef _WIN32
#include "win.hpp"
#elif defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#else
#include <condition_variable>
#include <mutex>
#endif
#include "simd.hpp"

namespace fsspin {
typedef std::atomic<unsigned> Word;
static_assert(sizeof(Word) == 4, "the kernel waits on 4 bytes");
#ifdef _WIN32
struct Sync { // WaitOnAddress without a library to link
    BOOL(WINAPI *wait)(volatile VOID *, PVOID, SIZE_T, DWORD) = nullptr;
    void(WINAPI *wake)(PVOID) = nullptr;
    Sync()
    {
        if (HMODULE h = GetModuleHandleW(L"kernelbase.dll")) {
            wait = (decltype(wait))(void *)GetProcAddress(h, "WaitOnAddress");
            wake = (decltype(wake))(void *)GetProcAddress(h, "WakeByAddressAll");
            if (!wake) wait = nullptr;
        }
    }
};
inline const Sync &sync() { static const Sync s; return s; }
inline void sleep_while(const Word &w, unsigned old) // may come back early
{
    if (sync().wait) sync().wait((volatile VOID *)&w, &old, sizeof old, INFINITE);
    else Sleep(1);
}
inline void wake(const Word &w) { if (sync().wait) sync().wake((PVOID)&w); }
#elif defined(__linux__)
inline void sleep_while(const Word &w, unsigned old) { syscall(SYS_futex, (const void *)&w, FUTEX_WAIT_PRIVATE, old, nullptr, nullptr, 0); }
inline void wake(const Word &w) { syscall(SYS_futex, (const void *)&w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0); }
#else // macOS has no public wait on a word: one condition for all of them. A wake for another word brings the sleeper back early.
struct Sync { std::mutex mu; std::condition_variable cv; };
inline Sync &sync() { static Sync *s = new Sync; return *s; } // never destroyed: the team may still sleep on it at the end of the program
inline void sleep_while(const Word &w, unsigned old)
{
    std::unique_lock<std::mutex> l(sync().mu);
    if (w.load() == old) sync().cv.wait(l);
}
inline void wake(const Word &) { { std::lock_guard<std::mutex> l(sync().mu); } sync().cv.notify_all(); } // the word has changed before
#endif

// Ticks of the time stamp counter (2 to 4 GHz; simd.hpp): how long a wait spins, and when it offers its core in between.
struct Limits {
    int64_t offer = 100000, calm = 2000000, busy = 40000, jump = 200000, memory = 600000000;
    Limits() { if (const char *s = std::getenv("FS_WAIT")) { long long v[4]; if (std::sscanf(s, "%lld,%lld,%lld,%lld", v, v + 1, v + 2, v + 3) == 4) offer = v[0], calm = v[1], busy = v[2], jump = v[3]; } }
};
inline const Limits limits;
struct alignas(64) Until { std::atomic<int64_t> t{INT64_MIN}; };
inline Until busy_until;
inline bool busy() { return fs::ticks() < busy_until.t.load(std::memory_order_relaxed); }

struct Patience {
    int64_t first = 0, last = 0;
    bool spin() // false: time to sleep
    {
        const int64_t t = fs::ticks();
        if (!first) first = last = t;
        if (t - last > limits.jump) busy_until.t.store(t + limits.memory, std::memory_order_relaxed);
        last = t;
        const bool b = t < busy_until.t.load(std::memory_order_relaxed);
        if (t - first > (b ? limits.busy : limits.calm)) { first = 0; return false; }
        if (b || t - first < limits.offer) fs::cpu_relax(); else std::this_thread::yield();
        return true;
    }
};

// Waits until w is no longer old; whoever changes it calls announce() with the same count of sleepers.
inline unsigned await_change(const Word &w, unsigned old, std::atomic<int> &sleepers, const std::atomic<bool> *at_once = nullptr)
{
    Patience p;
    for (unsigned v;;) {
        if ((v = w.load(std::memory_order_acquire)) != old) return v;
        if (!(at_once && at_once->load(std::memory_order_relaxed)) && p.spin()) continue;
        sleepers.fetch_add(1);
        if (w.load() == old) sleep_while(w, old);
        sleepers.fetch_sub(1);
    }
}
inline void announce(Word &w, unsigned value, std::atomic<int> &sleepers) // both sides seq_cst: one of them sees the other
{
    w.store(value);
    if (sleepers.load() > 0) wake(w);
}

struct Lock { // 0 free, 1 held, 2 held and somebody may sleep
    Word state{0};
    void lock()
    {
        unsigned c = 0;
        if (state.compare_exchange_strong(c, 1, std::memory_order_acquire)) return;
        for (Patience p; p.spin();) {
            c = 0;
            if (state.load(std::memory_order_relaxed) == 0 && state.compare_exchange_strong(c, 1, std::memory_order_acquire)) return;
        }
        while (state.exchange(2, std::memory_order_acquire) != 0) sleep_while(state, 2);
    }
    void unlock() { if (state.exchange(0, std::memory_order_release) == 2) wake(state); }
};

struct Bell { // for threads that look for work: heard() before the look, wait(heard) after a look in vain
    Word rings{0};
    std::atomic<int> sleepers{0};
    unsigned heard() const { return rings.load(); }
    void ring() { rings.fetch_add(1); if (sleepers.load() > 0) wake(rings); }
    void wait(unsigned heard) { await_change(rings, heard, sleepers); }
};

struct alignas(64) Slot { // a part of the job: the last job in which somebody took it, and in which it was finished
    Word taken{0}, done{0};
    std::atomic<int> sleepers{0};
};
struct State {
    std::atomic<int> nt{0}; // threads of the team with the caller; 0 = off
    alignas(64) Word epoch{0};
    std::atomic<int> sleepers{0};
    std::atomic<bool> parked{false}; // the cores belong to OpenMP or to nobody: idle workers sleep at once
    alignas(64) void (*fn)(int, void *) = nullptr;
    void *ctx = nullptr;
    std::vector<Slot> slot;
};
inline State &st() { static State s; return s; }
inline int threads() { return st().nt.load(std::memory_order_relaxed); }
inline void park(bool on) { st().parked.store(on, std::memory_order_relaxed); }
// Part i of job e, if nobody has it yet. Who comes late, with the number of a job that is over, finds every part taken
// and does not touch fn or ctx, which may belong to the next job.
inline void take(State &s, int i, unsigned e)
{
    Slot &p = s.slot[(size_t)i];
    unsigned c = p.taken.load(std::memory_order_relaxed);
    if ((int)(c - e) >= 0 || !p.taken.compare_exchange_strong(c, e, std::memory_order_acq_rel)) return;
    s.fn(i, s.ctx);
    announce(p.done, e, p.sleepers);
}
inline void worker(int w, unsigned e) // e: the last job before it came
{
    State &s = st();
    for (;;) {
        e = await_change(s.epoch, e, s.sleepers, &s.parked);
        take(s, w, e);
        if (const int n = threads(); busy()) for (int k = 1; k < n; k++) if ((w + k) % n) take(s, (w + k) % n, e);
    }
}
// A team of nt threads (nt - 1 workers, detached: they end with the process); nt < 2 leaves it off. A team that is there
// grows and never shrinks: in an open session the first model does not decide for the larger ones after it. Between jobs only.
inline void start(int nt)
{
    State &s = st();
    if (nt > 64) nt = 64;
    const int old = threads();
    if (nt < 2 || nt <= old) return;
    if (s.slot.empty()) s.slot = std::vector<Slot>(64); // never moved: a late worker may still look into it
    const unsigned e = s.epoch.load(std::memory_order_relaxed);
    for (int w = old; w < nt; w++) { s.slot[(size_t)w].taken.store(e); s.slot[(size_t)w].done.store(e); }
    s.nt.store(nt);
    for (int w = std::max(1, old); w < nt; w++) std::thread(worker, w, e).detach();
}
// Parts may wait for each other (SpinBarrier): then part 0 ends only when every part runs, and no thread that could be
// needed for a part waits in another one.
inline void run(int n, void (*fn)(int, void *), void *ctx)
{
    State &s = st();
    const int team = threads();
    if (n > team || n < 2) { // not a job for the team: the caller runs it all
        for (int i = 0; i < n; i++) fn(i, ctx);
        return;
    }
    s.fn = fn; s.ctx = ctx;
    const unsigned e = s.epoch.load(std::memory_order_relaxed) + 1;
    for (int w = n; w < team; w++) s.slot[(size_t)w].taken.store(e, std::memory_order_relaxed);
    announce(s.epoch, e, s.sleepers);
    fn(0, ctx);
    for (int w = 1; w < n; w++) take(s, w, e);
    for (int w = 1; w < n; w++) {
        Slot &p = s.slot[(size_t)w];
        for (unsigned d; (d = p.done.load(std::memory_order_acquire)) != e;) await_change(p.done, d, p.sleepers);
    }
}
template <class F> inline void pfor(int n, F &f) // f(i) for i in [0, n), part i on thread i
{
    run(n, [](int i, void *c) { (*static_cast<F *>(c))(i); }, &f);
}
template <class F> inline void prange(long long n, F &f) // f(lo, hi): [0, n) in one slab per thread
{
    const int T = threads();
    if (T < 2 || n <= 0) { f((std::ptrdiff_t)0, (std::ptrdiff_t)n); return; }
    auto g = [&](int i) { f((std::ptrdiff_t)(n * i / T), (std::ptrdiff_t)(n * (i + 1) / T)); };
    pfor(T, g);
}
struct alignas(64) RedSlot { double v[4]; };
template <class F> inline double preduce_sum(long long n, F &&f)
{
    const int T = threads();
    if (T < 2 || n <= 0) return f((std::ptrdiff_t)0, (std::ptrdiff_t)n);
    RedSlot acc[64];
    auto g = [&](int i) { acc[i].v[0] = f((std::ptrdiff_t)(n * i / T), (std::ptrdiff_t)(n * (i + 1) / T)); };
    pfor(T, g);
    double s = 0;
    for (int i = 0; i < T; i++) s += acc[i].v[0];
    return s;
}
template <int K, class F> inline void preduce_sum_k(long long n, double *out, F &&f)
{
    const int T = threads();
    if (T < 2 || n <= 0) {
        double tmp[K] = {0};
        f((std::ptrdiff_t)0, (std::ptrdiff_t)n, tmp);
        for (int k = 0; k < K; k++) out[k] = tmp[k];
        return;
    }
    RedSlot acc[64];
    auto g = [&](int i) {
        double tmp[K] = {0};
        f((std::ptrdiff_t)(n * i / T), (std::ptrdiff_t)(n * (i + 1) / T), tmp);
        for (int k = 0; k < K; k++) acc[i].v[k] = tmp[k];
    };
    pfor(T, g);
    for (int k = 0; k < K; k++) {
        double s = 0;
        for (int i = 0; i < T; i++) s += acc[i].v[k];
        out[k] = s;
    }
}
} // namespace fsspin
