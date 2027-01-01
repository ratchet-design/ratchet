// The team of threads that runs the parts of the sparse Cholesky factorization (spchol.cpp, spchol_order.hpp).
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include "simd.hpp"
#include <omp.h>
#include "spin.hpp"

namespace fs {

// Who runs a job: the calling thread, the spin team (spin.hpp, main thread only) or an OpenMP team.
enum class CholTeam { one, spin, omp };

inline int chol_threads(CholTeam team, int nt)
{
    if (team == CholTeam::one) nt = 1;
    if (team == CholTeam::spin) nt = std::min(nt, fsspin::threads());
    return std::max(1, nt);
}

// The first row of thread me's share of n rows, by their entries ptr[i] .. ptr[i + 1]; n for me = threads
inline int chol_share(const int *ptr, int n, int me, int threads)
{
    return me >= threads ? n : (int)(std::lower_bound(ptr, ptr + n, (int)((int64_t)ptr[n] * me / threads)) - ptr);
}

typedef fsspin::Lock SpinLock;
typedef fsspin::Bell Bell;

struct SpinBarrier {
    std::atomic<int> in{0}, sleepers{0};
    fsspin::Word round{0};
    int nt = 1;
    explicit SpinBarrier(int threads = 1) : nt(threads) {}
    template <class F> void wait(F &&last) // last(): run by the last thread to arrive, before any other goes on
    {
        if (nt < 2) { last(); return; }
        const unsigned r = round.load(std::memory_order_relaxed);
        if (in.fetch_add(1, std::memory_order_acq_rel) == nt - 1) {
            last();
            in.store(0, std::memory_order_relaxed);
            fsspin::announce(round, r + 1, sleepers);
            return;
        }
        fsspin::await_change(round, r, sleepers);
    }
    void wait() { wait([] {}); }
};

struct FlushTiny { // denormal numbers count as zero: entries of L that decay far from their source would cost 100 cycles each
#if FS_X86
    const unsigned old = _mm_getcsr();
    FlushTiny() { _mm_setcsr(old | 0x8040); }
    ~FlushTiny() { _mm_setcsr(old); }
#elif defined(__aarch64__)
    static uint64_t get() { uint64_t v; __asm__ __volatile__("mrs %0, fpcr" : "=r"(v)); return v; }
    static void set(uint64_t v) { __asm__ __volatile__("msr fpcr, %0" : : "r"(v)); }
    const uint64_t old = get();
    FlushTiny() { set(old | (uint64_t)1 << 24); }
    ~FlushTiny() { set(old); }
#else
    FlushTiny() {}
#endif
    FlushTiny(const FlushTiny &) = delete;
    FlushTiny &operator=(const FlushTiny &) = delete;
};

// body(me, threads) on every thread; bar, if given, is set up for the threads that really came
template <class F> inline void chol_team(CholTeam team, int nt, F &&body, SpinBarrier *bar = nullptr)
{
    nt = chol_threads(team, nt);
    if (bar) bar->nt = nt;
    if (nt == 1) { FlushTiny z; body(0, 1); return; }
    if (team == CholTeam::spin) {
        auto f = [&](int i) { FlushTiny z; body(i, nt); };
        fsspin::pfor(nt, f);
        return;
    }
#pragma omp parallel num_threads(nt)
    {
#pragma omp single
        if (bar) bar->nt = omp_get_num_threads();
        FlushTiny z;
        body(omp_get_thread_num(), omp_get_num_threads());
    }
}

} // namespace fs
