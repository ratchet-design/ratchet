// fastmesh/native/fm_kernels.cpp
// Standalone C++17 parallel native kernels for fastmesh (Windows .dll / Linux .so).
// Zero external runtime DLL dependencies (uses native Win32 SRWLOCK/CONDITION_VARIABLE
// on Windows and std::thread on POSIX; statically linked libgcc/libstdc++).
// Built with -ffp-contract=off (build.py): the mesh does not depend on what the compiler puts inline.
//

#include "fm_export.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#define FM_API __declspec(dllexport)
#else
#include <condition_variable>
#include <mutex>
#include <thread>
#define FM_API __attribute__((visibility("default")))
#endif

namespace {

// ---------------------------------------------------------------------------
// Low-latency persistent thread pool (0% CPU when idle; synchronous join
// before every API call returns so zero background work remains).
// ---------------------------------------------------------------------------
using WorkFn = void (*)(void* arg, int tid, int nthreads);

// run(nt, fn, arg) always calls fn(arg, t, nt) once for every t in [0, nt): the kernels size per-thread slots and buckets by
// nt, so a run on fewer threads (a lower cap, a smaller pool, a nested call) gives each thread several t, never drops one.
// Calls from several threads at once are served one after the other (run_lock_): the pool holds one job at a time.
thread_local bool tl_in_pool_job = false;

class ThreadPool {
public:
    ThreadPool() {
        int logical = detect_logical_cpus();
        // Use physical cores (~logical/2 on HT machines), capped at 8 to avoid
        // oversubscription and memory-bandwidth saturation.
        int phys = (logical >= 8) ? (logical / 2) : logical;
        max_threads_ = std::max(1, std::min(8, phys));
    }

    int num_threads() const { return max_threads_; }

    int effective_threads() const {
        return started_.load() ? active_cap_.load() : max_threads_.load();
    }

    void run(int nt, WorkFn fn, void* arg) {
        if (nt <= 1) {
            fn(arg, 0, 1);
            return;
        }
        if (tl_in_pool_job) {  // a kernel inside a job: its own thread does all of it
            run_serial(nt, fn, arg);
            return;
        }
        lock_run();
        struct Unlock { ThreadPool* p; ~Unlock() { p->unlock_run(); } } unlock{this};  // also when a job throws
        ensure_started();
        int phys = std::min(nt, std::min(active_cap_.load(), pool_size_));
        if (phys <= 1) {
            run_serial(nt, fn, arg);
            return;
        }
#ifdef _WIN32
        AcquireSRWLockExclusive(&lock_);
        cur_fn_ = fn;
        cur_arg_ = arg;
        cur_nt_ = nt;
        cur_phys_ = phys;
        remaining_ = pool_size_ - 1;
        ++gen_;
        WakeAllConditionVariable(&cv_start_);
        ReleaseSRWLockExclusive(&lock_);

        run_share(fn, arg, 0, phys, nt);

        AcquireSRWLockExclusive(&lock_);
        while (remaining_ > 0) {
            SleepConditionVariableSRW(&cv_done_, &lock_, INFINITE, 0);
        }
        ReleaseSRWLockExclusive(&lock_);
#else
        {
            std::unique_lock<std::mutex> lk(mu_);
            cur_fn_ = fn;
            cur_arg_ = arg;
            cur_nt_ = nt;
            cur_phys_ = phys;
            remaining_ = pool_size_ - 1;
            ++gen_;
        }
        cv_start_.notify_all();

        run_share(fn, arg, 0, phys, nt);

        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return remaining_ == 0; });
        }
#endif
        if (err_) {  // a job threw on some thread: the caller gets it, after every thread is done
            std::exception_ptr e = err_;
            err_ = nullptr;
            std::rethrow_exception(e);
        }
    }

    void shutdown() {
        lock_run();
        if (!started_) {
            unlock_run();
            return;
        }
#ifdef _WIN32
        AcquireSRWLockExclusive(&lock_);
        stop_ = true;
        ++gen_;
        WakeAllConditionVariable(&cv_start_);
        ReleaseSRWLockExclusive(&lock_);
        if (!handles_.empty()) {
            WaitForMultipleObjects(static_cast<DWORD>(handles_.size()), handles_.data(), TRUE, 5000);
            for (HANDLE h : handles_) CloseHandle(h);
            handles_.clear();
        }
#else
        {
            std::unique_lock<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
        threads_.clear();
#endif
        started_ = false;
        stop_ = false;
        pool_size_ = 1;
        unlock_run();
    }

private:
    static void run_serial(int nt, WorkFn fn, void* arg) {
        const bool was = tl_in_pool_job;
        tl_in_pool_job = true;
        try {
            for (int t = 0; t < nt; ++t) fn(arg, t, nt);
        } catch (...) {
            tl_in_pool_job = was;
            throw;
        }
        tl_in_pool_job = was;
    }

    // Thread `tid` of `phys` running threads does the parts tid, tid + phys, ... of nt. An exception (a worker thread must not let
    // one out: std::terminate) is kept for run(), the first one wins.
    void run_share(WorkFn fn, void* arg, int tid, int phys, int nt) {
        tl_in_pool_job = true;
        try {
            for (int t = tid; t < nt; t += phys) fn(arg, t, nt);
        } catch (...) {
#ifdef _WIN32
            AcquireSRWLockExclusive(&lock_);
            if (!err_) err_ = std::current_exception();
            ReleaseSRWLockExclusive(&lock_);
#else
            std::lock_guard<std::mutex> lk(mu_);
            if (!err_) err_ = std::current_exception();
#endif
        }
        tl_in_pool_job = false;
    }

#ifdef _WIN32
    void lock_run() { AcquireSRWLockExclusive(&run_lock_); }
    void unlock_run() { ReleaseSRWLockExclusive(&run_lock_); }
#else
    void lock_run() { run_mu_.lock(); }
    void unlock_run() { run_mu_.unlock(); }
#endif

    static int detect_logical_cpus() {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return std::max(1, static_cast<int>(si.dwNumberOfProcessors));
#else
        unsigned c = std::thread::hardware_concurrency();
        return c ? static_cast<int>(c) : 4;
#endif
    }

    void ensure_started() {  // under run_lock_
        if (started_) return;
        pool_size_ = max_threads_;
        active_cap_.store(max_threads_.load());
        if (pool_size_ <= 1) {
            started_ = true;
            return;
        }
#ifdef _WIN32
        InitializeSRWLock(&lock_);
        InitializeConditionVariable(&cv_start_);
        InitializeConditionVariable(&cv_done_);
        handles_.reserve(pool_size_ - 1);
        worker_args_.resize(pool_size_ - 1);
        for (int i = 1; i < pool_size_; ++i) {
            worker_args_[i - 1] = {this, i};
            uintptr_t h = _beginthreadex(nullptr, 0, &ThreadPool::win_worker_entry,
                                         &worker_args_[i - 1], 0, nullptr);
            if (h) handles_.push_back(reinterpret_cast<HANDLE>(h));
        }
        pool_size_ = 1 + static_cast<int>(handles_.size());
        active_cap_.store(std::min(active_cap_.load(), pool_size_));
#else
        threads_.reserve(pool_size_ - 1);
        for (int i = 1; i < pool_size_; ++i) {
            threads_.emplace_back(&ThreadPool::worker_loop, this, i);
        }
#endif
        started_ = true;
    }

#ifdef _WIN32
    struct WorkerArg {
        ThreadPool* self;
        int tid;
    };

    static unsigned __stdcall win_worker_entry(void* p) {
        auto* wa = static_cast<WorkerArg*>(p);
        wa->self->worker_loop(wa->tid);
        return 0;
    }
#endif

    void worker_loop(int tid) {
        uint64_t my_gen = 0;
#ifdef _WIN32
        AcquireSRWLockExclusive(&lock_);
        for (;;) {
            while (gen_ == my_gen && !stop_) {
                SleepConditionVariableSRW(&cv_start_, &lock_, INFINITE, 0);
            }
            if (stop_) break;
            my_gen = gen_;
            WorkFn fn = cur_fn_;
            void* arg = cur_arg_;
            int nt = cur_nt_;
            int phys = cur_phys_;
            ReleaseSRWLockExclusive(&lock_);

            if (tid < phys) run_share(fn, arg, tid, phys, nt);

            AcquireSRWLockExclusive(&lock_);
            if (--remaining_ == 0) {
                WakeConditionVariable(&cv_done_);
            }
        }
        ReleaseSRWLockExclusive(&lock_);
#else
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_start_.wait(lk, [this, my_gen]() { return gen_ != my_gen || stop_; });
            if (stop_) break;
            my_gen = gen_;
            WorkFn fn = cur_fn_;
            void* arg = cur_arg_;
            int nt = cur_nt_;
            int phys = cur_phys_;
            lk.unlock();

            if (tid < phys) run_share(fn, arg, tid, phys, nt);

            lk.lock();
            if (--remaining_ == 0) {
                cv_done_.notify_one();
            }
        }
#endif
    }

    std::atomic<int> max_threads_{1};
    int pool_size_ = 1;
    std::atomic<int> active_cap_{1};
    std::atomic<bool> started_{false};
    bool stop_ = false;
    uint64_t gen_ = 0;
    int remaining_ = 0;
    WorkFn cur_fn_ = nullptr;
    void* cur_arg_ = nullptr;
    int cur_nt_ = 1;
    int cur_phys_ = 1;
    std::exception_ptr err_;  // under lock_ / mu_

#ifdef _WIN32
    SRWLOCK run_lock_ = SRWLOCK_INIT;
    SRWLOCK lock_{};
    CONDITION_VARIABLE cv_start_{};
    CONDITION_VARIABLE cv_done_{};
    std::vector<HANDLE> handles_;
    std::vector<WorkerArg> worker_args_;
#else
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> threads_;
#endif
};

ThreadPool& pool() {
    static ThreadPool* p = new ThreadPool();
    return *p;
}

// ---------------------------------------------------------------------------
// Precomputed tet10 shape-function derivatives at all 15 Jacobian sample pts.
// Exact match to app/engine.py:_build_dn_flat() and J/drive.py:_build_dn_flat().
// ---------------------------------------------------------------------------
static constexpr int TET_EDGES[6][2] = {
    {0, 1}, {1, 2}, {0, 2}, {0, 3}, {2, 3}, {1, 3}
};

struct DNTable {
    double dn[15][10][3];

    DNTable() {
        static constexpr int MID_K[6] = {4, 5, 6, 7, 8, 9};
        static constexpr double dL[4][3] = {
            {-1.0, -1.0, -1.0},
            { 1.0,  0.0,  0.0},
            { 0.0,  1.0,  0.0},
            { 0.0,  0.0,  1.0},
        };
        const double a = 0.5854101966;
        const double b = 0.1381966011;
        double pts[15][4] = {
            {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1},
            {0.5, 0.5, 0, 0}, {0, 0.5, 0.5, 0}, {0.5, 0, 0.5, 0},
            {0.5, 0, 0, 0.5}, {0, 0, 0.5, 0.5}, {0, 0.5, 0, 0.5},
            {0.25, 0.25, 0.25, 0.25},
            {a, b, b, b}, {b, a, b, b}, {b, b, a, b}, {b, b, b, a},
        };
        for (int pi = 0; pi < 15; ++pi) {
            const double* L = pts[pi];
            for (int i = 0; i < 4; ++i) {
                double f = 4.0 * L[i] - 1.0;
                dn[pi][i][0] = f * dL[i][0];
                dn[pi][i][1] = f * dL[i][1];
                dn[pi][i][2] = f * dL[i][2];
            }
            for (int m = 0; m < 6; ++m) {
                int i = TET_EDGES[m][0], j = TET_EDGES[m][1], k = MID_K[m];
                dn[pi][k][0] = 4.0 * (L[j] * dL[i][0] + L[i] * dL[j][0]);
                dn[pi][k][1] = 4.0 * (L[j] * dL[i][1] + L[i] * dL[j][1]);
                dn[pi][k][2] = 4.0 * (L[j] * dL[i][2] + L[i] * dL[j][2]);
            }
        }
    }
};

const DNTable& dn_table() {
    static const DNTable t;
    return t;
}

static constexpr double SQRT2 = 1.4142135623730950488016887242097;

inline uint8_t eval_elem_inv_qual(
    const double* __restrict X,
    const int64_t* __restrict c,
    const double (&DN)[15][10][3],
    double* __restrict q_out_ptr
) {
    const int64_t n0 = c[0] * 3, n1 = c[1] * 3, n2 = c[2] * 3, n3 = c[3] * 3;
    const double p0x = X[n0], p0y = X[n0 + 1], p0z = X[n0 + 2];
    const double p1x = X[n1], p1y = X[n1 + 1], p1z = X[n1 + 2];
    const double p2x = X[n2], p2y = X[n2 + 1], p2z = X[n2 + 2];
    const double p3x = X[n3], p3y = X[n3 + 1], p3z = X[n3 + 2];

    const double e01x = p1x - p0x, e01y = p1y - p0y, e01z = p1z - p0z;
    const double e02x = p2x - p0x, e02y = p2y - p0y, e02z = p2z - p0z;
    const double e03x = p3x - p0x, e03y = p3y - p0y, e03z = p3z - p0z;
    const double e12x = p2x - p1x, e12y = p2y - p1y, e12z = p2z - p1z;
    const double e13x = p3x - p1x, e13y = p3y - p1y, e13z = p3z - p1z;
    const double e23x = p3x - p2x, e23y = p3y - p2y, e23z = p3z - p2z;

    const double cx = e01y * e02z - e01z * e02y;
    const double cy = e01z * e02x - e01x * e02z;
    const double cz = e01x * e02y - e01y * e02x;
    const double vol6 = cx * e03x + cy * e03y + cz * e03z;

    const double l01 = e01x * e01x + e01y * e01y + e01z * e01z;
    const double l02 = e02x * e02x + e02y * e02y + e02z * e02z;
    const double l03 = e03x * e03x + e03y * e03y + e03z * e03z;
    const double l12 = e12x * e12x + e12y * e12y + e12z * e12z;
    const double l13 = e13x * e13x + e13y * e13y + e13z * e13z;
    const double l23 = e23x * e23x + e23y * e23y + e23z * e23z;

    double l2_max = l01;
    if (l02 > l2_max) l2_max = l02;
    if (l03 > l2_max) l2_max = l03;
    if (l12 > l2_max) l2_max = l12;
    if (l13 > l2_max) l2_max = l13;
    if (l23 > l2_max) l2_max = l23;

    if (q_out_ptr) {
        const double sl6 = l01 + l02 + l03 + l12 + l13 + l23;
        const double s = std::sqrt(sl6 * (1.0 / 6.0));
        const double den = s * s * s;
        *q_out_ptr = (den > 0.0) ? ((6.0 * SQRT2 * (vol6 * (1.0 / 6.0))) / den) : 0.0;
    }

    if (!(vol6 > 1e-6 * l2_max * std::sqrt(l2_max))) {
        return 1;
    }

    // Load 6 midside nodes (gmsh order: 0-1, 1-2, 0-2, 0-3, 2-3, 1-3)
    const int64_t n4 = c[4] * 3, n5 = c[5] * 3, n6 = c[6] * 3;
    const int64_t n7 = c[7] * 3, n8 = c[8] * 3, n9 = c[9] * 3;
    const double p4x = X[n4], p4y = X[n4 + 1], p4z = X[n4 + 2];
    const double p5x = X[n5], p5y = X[n5 + 1], p5z = X[n5 + 2];
    const double p6x = X[n6], p6y = X[n6 + 1], p6z = X[n6 + 2];
    const double p7x = X[n7], p7y = X[n7 + 1], p7z = X[n7 + 2];
    const double p8x = X[n8], p8y = X[n8 + 1], p8z = X[n8 + 2];
    const double p9x = X[n9], p9y = X[n9 + 1], p9z = X[n9 + 2];

    const double d4x = p4x - 0.5 * (p0x + p1x), d4y = p4y - 0.5 * (p0y + p1y), d4z = p4z - 0.5 * (p0z + p1z);
    const double d5x = p5x - 0.5 * (p1x + p2x), d5y = p5y - 0.5 * (p1y + p2y), d5z = p5z - 0.5 * (p1z + p2z);
    const double d6x = p6x - 0.5 * (p0x + p2x), d6y = p6y - 0.5 * (p0y + p2y), d6z = p6z - 0.5 * (p0z + p2z);
    const double d7x = p7x - 0.5 * (p0x + p3x), d7y = p7y - 0.5 * (p0y + p3y), d7z = p7z - 0.5 * (p0z + p3z);
    const double d8x = p8x - 0.5 * (p2x + p3x), d8y = p8y - 0.5 * (p2y + p3y), d8z = p8z - 0.5 * (p2z + p3z);
    const double d9x = p9x - 0.5 * (p1x + p3x), d9y = p9y - 0.5 * (p1y + p3y), d9z = p9z - 0.5 * (p1z + p3z);

    const double q4 = d4x * d4x + d4y * d4y + d4z * d4z;
    const double q5 = d5x * d5x + d5y * d5y + d5z * d5z;
    const double q6 = d6x * d6x + d6y * d6y + d6z * d6z;
    const double q7 = d7x * d7x + d7y * d7y + d7z * d7z;
    const double q8 = d8x * d8x + d8y * d8y + d8z * d8z;
    const double q9 = d9x * d9x + d9y * d9y + d9z * d9z;

    const bool c4_off = q4 > 1e-18 * l01;
    const bool c5_off = q5 > 1e-18 * l12;
    const bool c6_off = q6 > 1e-18 * l02;
    const bool c7_off = q7 > 1e-18 * l03;
    const bool c8_off = q8 > 1e-18 * l23;
    const bool c9_off = q9 > 1e-18 * l13;

    if (!(c4_off || c5_off || c6_off || c7_off || c8_off || c9_off)) return 0;

    // Airtight sufficient condition: ||J(xi) J_lin^{-1} - I||_2 <= 4 * (sum |d_k|) * max_f(2 Area_f) / vol6 < 0.90
    // proves det(J(xi)) > 0 everywhere on the tet, skipping the 15-point Jacobian loop on >99% of curved tets.
    double s_d = 0.0;
    if (c4_off) s_d += std::sqrt(q4);
    if (c5_off) s_d += std::sqrt(q5);
    if (c6_off) s_d += std::sqrt(q6);
    if (c7_off) s_d += std::sqrt(q7);
    if (c8_off) s_d += std::sqrt(q8);
    if (c9_off) s_d += std::sqrt(q9);

    double a2 = cx * cx + cy * cy + cz * cz;
    {
        double nx = e01y * e03z - e01z * e03y, ny = e01z * e03x - e01x * e03z, nz = e01x * e03y - e01y * e03x;
        double na = nx * nx + ny * ny + nz * nz; if (na > a2) a2 = na;
        nx = e02y * e03z - e02z * e03y; ny = e02z * e03x - e02x * e03z; nz = e02x * e03y - e02y * e03x;
        na = nx * nx + ny * ny + nz * nz; if (na > a2) a2 = na;
        nx = e12y * e13z - e12z * e13y; ny = e12z * e13x - e12x * e13z; nz = e12x * e13y - e12y * e13x;
        na = nx * nx + ny * ny + nz * nz; if (na > a2) a2 = na;
    }
    if (16.0 * (s_d * s_d) * a2 < 0.81 * vol6 * vol6) return 0;

    const double px[10] = {p0x, p1x, p2x, p3x, p4x, p5x, p6x, p7x, p8x, p9x};
    const double py[10] = {p0y, p1y, p2y, p3y, p4y, p5y, p6y, p7y, p8y, p9y};
    const double pz[10] = {p0z, p1z, p2z, p3z, p4z, p5z, p6z, p7z, p8z, p9z};

    for (int p = 0; p < 15; ++p) {
        double j00 = 0, j01 = 0, j02 = 0;
        double j10 = 0, j11 = 0, j12 = 0;
        double j20 = 0, j21 = 0, j22 = 0;
        for (int a = 0; a < 10; ++a) {
            const double d0 = DN[p][a][0];
            const double d1 = DN[p][a][1];
            const double d2 = DN[p][a][2];
            j00 += px[a] * d0; j01 += px[a] * d1; j02 += px[a] * d2;
            j10 += py[a] * d0; j11 += py[a] * d1; j12 += py[a] * d2;
            j20 += pz[a] * d0; j21 += pz[a] * d1; j22 += pz[a] * d2;
        }
        const double det = j00 * (j11 * j22 - j12 * j21)
                         - j01 * (j10 * j22 - j12 * j20)
                         + j02 * (j10 * j21 - j11 * j20);
        if (!(det > 1e-6 * vol6)) return 1;  // a zero (two curved edges with one tangent at a corner) comes out as rounding noise of either sign
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 1. inverted_and_quality & inverted_subset
// ---------------------------------------------------------------------------
struct InvQualArgs {
    const double* X;
    const int64_t* conn;
    int64_t m;
    uint8_t* inv_out;
    double* q_out;
};

void inv_qual_worker(void* raw, int tid, int nt) {
    const auto* a = static_cast<const InvQualArgs*>(raw);
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    const auto& DN = dn_table().dn;
    const double* __restrict X = a->X;
    const int64_t* __restrict conn = a->conn;
    uint8_t* __restrict inv_out = a->inv_out;
    double* __restrict q_out = a->q_out;

    for (int64_t e = lo; e < hi; ++e) {
        inv_out[e] = eval_elem_inv_qual(X, conn + e * 10, DN, q_out ? q_out + e : nullptr);
    }
}

struct InvSubsetArgs {
    const double* X;
    const int64_t* conn;
    const int64_t* idx;
    int64_t n_idx;
    uint8_t* inv_out;
};

void inv_subset_worker(void* raw, int tid, int nt) {
    const auto* a = static_cast<const InvSubsetArgs*>(raw);
    const int64_t lo = (a->n_idx * tid) / nt;
    const int64_t hi = (a->n_idx * (tid + 1)) / nt;
    const auto& DN = dn_table().dn;
    for (int64_t i = lo; i < hi; ++i) {
        const int64_t e = a->idx[i];
        a->inv_out[i] = eval_elem_inv_qual(a->X, a->conn + e * 10, DN, nullptr);
    }
}

// ---------------------------------------------------------------------------
// 2. tet4_to_tet10 (2-phase parallel bucket-by-u CSR edge deduplication)
// ---------------------------------------------------------------------------
struct RawEdge {
    uint32_t u;
    uint32_t v;
    uint32_t loc;  // e * 6 + k
};

struct CsrEdgeItem {
    uint32_t v;
    uint32_t loc;
};

struct UniqueEdge {
    uint32_t u;
    uint32_t v;
    uint32_t csr_start;
    uint32_t csr_end;
};

struct Tet10State : FmState {
    int64_t m = 0;
    int64_t n4 = 0;
    int B = 1;
    int64_t bucket_span = 1;
    std::vector<int64_t> bucket_edge_off;
    std::vector<std::vector<CsrEdgeItem>> bucket_csr;
    std::vector<std::vector<UniqueEdge>> bucket_edges;
};

struct T10CountScatterArgs {
    const int64_t* conn4;
    int64_t m;
    int B;
    int64_t bucket_span;
    std::vector<int64_t>* counts;  // B * B flattened [t * B + b]
    std::vector<int64_t>* offsets; // B * B flattened [t * B + b]
    RawEdge* raw;
};

void t10_count_worker(void* raw, int tid, int nt) {
    auto* a = static_cast<T10CountScatterArgs*>(raw);
    const int B = a->B;
    const int64_t span = a->bucket_span;
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    int64_t* cnt = a->counts->data() + static_cast<size_t>(tid) * B;
    const int64_t* __restrict c4 = a->conn4;

    for (int64_t e = lo; e < hi; ++e) {
        const int64_t* c = c4 + e * 4;
        const uint32_t v0 = static_cast<uint32_t>(c[0]);
        const uint32_t v1 = static_cast<uint32_t>(c[1]);
        const uint32_t v2 = static_cast<uint32_t>(c[2]);
        const uint32_t v3 = static_cast<uint32_t>(c[3]);
        const uint32_t u0 = v0 < v1 ? v0 : v1;
        const uint32_t u1 = v1 < v2 ? v1 : v2;
        const uint32_t u2 = v0 < v2 ? v0 : v2;
        const uint32_t u3 = v0 < v3 ? v0 : v3;
        const uint32_t u4 = v2 < v3 ? v2 : v3;
        const uint32_t u5 = v1 < v3 ? v1 : v3;
        ++cnt[u0 / span];
        ++cnt[u1 / span];
        ++cnt[u2 / span];
        ++cnt[u3 / span];
        ++cnt[u4 / span];
        ++cnt[u5 / span];
    }
}

void t10_scatter_worker(void* raw, int tid, int nt) {
    auto* a = static_cast<T10CountScatterArgs*>(raw);
    const int B = a->B;
    const int64_t span = a->bucket_span;
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    int64_t* off = a->offsets->data() + static_cast<size_t>(tid) * B;
    const int64_t* __restrict c4 = a->conn4;
    RawEdge* __restrict out = a->raw;

    for (int64_t e = lo; e < hi; ++e) {
        const int64_t* c = c4 + e * 4;
        const uint32_t base_loc = static_cast<uint32_t>(e * 6);
        for (int k = 0; k < 6; ++k) {
            uint32_t u = static_cast<uint32_t>(c[TET_EDGES[k][0]]);
            uint32_t v = static_cast<uint32_t>(c[TET_EDGES[k][1]]);
            if (u > v) std::swap(u, v);
            const int b = static_cast<int>(u / span);
            out[off[b]++] = {u, v, base_loc + static_cast<uint32_t>(k)};
        }
    }
}

struct T10DedupArgs {
    Tet10State* st;
    const RawEdge* raw;
    const std::vector<int64_t>* b_start;
    const std::vector<int64_t>* b_end;
};

void t10_dedup_worker(void* raw_p, int tid, int /*nt*/) {
    auto* a = static_cast<T10DedupArgs*>(raw_p);
    Tet10State* st = a->st;
    const int b = tid;
    const int64_t r0 = (*a->b_start)[b];
    const int64_t r1 = (*a->b_end)[b];
    const int64_t n_items = r1 - r0;
    if (n_items == 0) return;

    const int64_t u_lo = static_cast<int64_t>(b) * st->bucket_span;
    const int64_t u_hi = std::min(st->n4, u_lo + st->bucket_span);
    const int64_t u_len = u_hi - u_lo;

    std::vector<uint32_t> head(static_cast<size_t>(u_len) + 1, 0);
    const RawEdge* __restrict raw = a->raw + r0;
    for (int64_t i = 0; i < n_items; ++i) {
        ++head[raw[i].u - u_lo + 1];
    }
    for (int64_t i = 0; i < u_len; ++i) {
        head[i + 1] += head[i];
    }

    auto& csr = st->bucket_csr[b];
    csr.resize(static_cast<size_t>(n_items));
    std::vector<uint32_t> cur(head.begin(), head.begin() + u_len);
    for (int64_t i = 0; i < n_items; ++i) {
        const uint32_t du = static_cast<uint32_t>(raw[i].u - u_lo);
        csr[cur[du]++] = {raw[i].v, raw[i].loc};
    }

    auto& edges = st->bucket_edges[b];
    edges.reserve(static_cast<size_t>(n_items / 4 + 16));

    for (int64_t du = 0; du < u_len; ++du) {
        const uint32_t s = head[du];
        const uint32_t e = head[du + 1];
        if (s == e) continue;
        const uint32_t len = e - s;
        CsrEdgeItem* ptr = csr.data() + s;
        if (len <= 32) {
            for (uint32_t i = 1; i < len; ++i) {
                CsrEdgeItem key = ptr[i];
                uint32_t j = i;
                while (j > 0 && ptr[j - 1].v > key.v) {
                    ptr[j] = ptr[j - 1];
                    --j;
                }
                ptr[j] = key;
            }
        } else {
            std::sort(ptr, ptr + len, [](const CsrEdgeItem& x, const CsrEdgeItem& y) {
                return x.v < y.v;
            });
        }
        const uint32_t u_val = static_cast<uint32_t>(u_lo + du);
        uint32_t i = s;
        while (i < e) {
            const uint32_t v_val = csr[i].v;
            uint32_t j = i + 1;
            while (j < e && csr[j].v == v_val) ++j;
            edges.push_back({u_val, v_val, i, j});
            i = j;
        }
    }
}

struct T10FillArgs {
    const Tet10State* st;
    const double* X4;
    const int64_t* conn4;
    double* X10;
    int64_t* conn10;
    int64_t* edge_keys;
    int64_t* edge_pairs;
};

void t10_copy_c4_worker(void* raw_p, int tid, int nt) {
    const auto* a = static_cast<const T10FillArgs*>(raw_p);
    const int64_t m = a->st->m;
    const int64_t lo = (m * tid) / nt;
    const int64_t hi = (m * (tid + 1)) / nt;
    const int64_t* __restrict c4 = a->conn4;
    int64_t* __restrict c10 = a->conn10;
    for (int64_t e = lo; e < hi; ++e) {
        c10[e * 10 + 0] = c4[e * 4 + 0];
        c10[e * 10 + 1] = c4[e * 4 + 1];
        c10[e * 10 + 2] = c4[e * 4 + 2];
        c10[e * 10 + 3] = c4[e * 4 + 3];
    }
}

void t10_fill_worker(void* raw_p, int tid, int /*nt*/) {
    const auto* a = static_cast<const T10FillArgs*>(raw_p);
    const Tet10State* st = a->st;
    const int b = tid;
    const auto& edges = st->bucket_edges[b];
    const auto& csr = st->bucket_csr[b];
    const int64_t base_eid = st->bucket_edge_off[b];
    const int64_t n4 = st->n4;
    const double* __restrict X4 = a->X4;
    double* __restrict X10 = a->X10;
    int64_t* __restrict c10 = a->conn10;
    int64_t* __restrict ekeys = a->edge_keys;
    int64_t* __restrict epairs = a->edge_pairs;

    const size_t n_e = edges.size();
    for (size_t idx = 0; idx < n_e; ++idx) {
        const UniqueEdge& ue = edges[idx];
        const int64_t eid = base_eid + static_cast<int64_t>(idx);
        const int64_t u = ue.u;
        const int64_t v = ue.v;
        ekeys[eid] = (u << 28) | v;
        epairs[eid * 2 + 0] = u;
        epairs[eid * 2 + 1] = v;
        const int64_t mid_node = n4 + eid;
        X10[mid_node * 3 + 0] = 0.5 * (X4[u * 3 + 0] + X4[v * 3 + 0]);
        X10[mid_node * 3 + 1] = 0.5 * (X4[u * 3 + 1] + X4[v * 3 + 1]);
        X10[mid_node * 3 + 2] = 0.5 * (X4[u * 3 + 2] + X4[v * 3 + 2]);
        for (uint32_t p = ue.csr_start; p < ue.csr_end; ++p) {
            const uint32_t loc = csr[p].loc;
            const int64_t e = static_cast<int64_t>(loc / 6);
            const int64_t k = static_cast<int64_t>(loc % 6);
            c10[e * 10 + 4 + k] = mid_node;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. boundary_faces (2-phase parallel bucket-by-s0 CSR unique-face extraction)
// Exact match to app/engine.py FACES = ((0,1,2), (0,3,1), (1,3,2), (2,3,0)).
// ---------------------------------------------------------------------------
static constexpr int FACE_V[4][3] = {
    {0, 1, 2}, {0, 3, 1}, {1, 3, 2}, {2, 3, 0}
};

struct RawFace {
    uint32_t s0;
    uint32_t loc;  // (e << 2) | k
    uint64_t s12;  // ((uint64_t)s1 << 32) | s2
};

struct CsrFaceItem {
    uint64_t s12;
    uint32_t loc;
};

struct BfState : FmState {
    int64_t n_corners = 0;
    int B = 1;
    int64_t bucket_span = 1;
    std::vector<int64_t> bucket_bf_off;
    std::vector<std::vector<uint32_t>> bucket_locs;
};

struct BfCountScatterArgs {
    const int64_t* conn;
    int64_t m;
    int B;
    int64_t bucket_span;
    std::vector<int64_t>* counts;
    std::vector<int64_t>* offsets;
    RawFace* raw;
    const uint8_t* surf_mask;
    uint32_t mask_len;
};

inline void sort3(uint32_t& a, uint32_t& b, uint32_t& c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
}

void bf_count_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<BfCountScatterArgs*>(raw_p);
    const int B = a->B;
    const int64_t span = a->bucket_span;
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    int64_t* cnt = a->counts->data() + static_cast<size_t>(tid) * B;
    const int64_t* __restrict c4 = a->conn;

    for (int64_t e = lo; e < hi; ++e) {
        const int64_t* c = c4 + e * 4;
        const uint32_t v0 = static_cast<uint32_t>(c[0]);
        const uint32_t v1 = static_cast<uint32_t>(c[1]);
        const uint32_t v2 = static_cast<uint32_t>(c[2]);
        const uint32_t v3 = static_cast<uint32_t>(c[3]);
        const uint32_t m01 = v0 < v1 ? v0 : v1;
        const uint32_t m23 = v2 < v3 ? v2 : v3;
        const uint32_t s0_0 = m01 < v2 ? m01 : v2;  // min(0,1,2)
        const uint32_t s0_1 = m01 < v3 ? m01 : v3;  // min(0,3,1)
        const uint32_t s0_2 = v1 < m23 ? v1 : m23;  // min(1,3,2)
        const uint32_t s0_3 = v0 < m23 ? v0 : m23;  // min(2,3,0)
        ++cnt[s0_0 / span];
        ++cnt[s0_1 / span];
        ++cnt[s0_2 / span];
        ++cnt[s0_3 / span];
    }
}

void bf_scatter_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<BfCountScatterArgs*>(raw_p);
    const int B = a->B;
    const int64_t span = a->bucket_span;
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    int64_t* off = a->offsets->data() + static_cast<size_t>(tid) * B;
    const int64_t* __restrict c4 = a->conn;
    RawFace* __restrict out = a->raw;

    for (int64_t e = lo; e < hi; ++e) {
        const int64_t* c = c4 + e * 4;
        const uint32_t base_loc = static_cast<uint32_t>(e << 2);
        for (int k = 0; k < 4; ++k) {
            uint32_t s0 = static_cast<uint32_t>(c[FACE_V[k][0]]);
            uint32_t s1 = static_cast<uint32_t>(c[FACE_V[k][1]]);
            uint32_t s2 = static_cast<uint32_t>(c[FACE_V[k][2]]);
            sort3(s0, s1, s2);
            const int b = static_cast<int>(s0 / span);
            out[off[b]++] = {s0, base_loc | static_cast<uint32_t>(k),
                             (static_cast<uint64_t>(s1) << 32) | s2};
        }
    }
}

struct BfDedupArgs {
    BfState* st;
    const RawFace* raw;
    const std::vector<int64_t>* b_start;
    const std::vector<int64_t>* b_end;
};

void bf_dedup_worker(void* raw_p, int tid, int /*nt*/) {
    auto* a = static_cast<BfDedupArgs*>(raw_p);
    BfState* st = a->st;
    const int b = tid;
    const int64_t r0 = (*a->b_start)[b];
    const int64_t r1 = (*a->b_end)[b];
    const int64_t n_items = r1 - r0;
    if (n_items == 0) return;

    const int64_t u_lo = static_cast<int64_t>(b) * st->bucket_span;
    const int64_t u_hi = std::min(st->n_corners, u_lo + st->bucket_span);
    const int64_t u_len = u_hi - u_lo;

    std::vector<uint32_t> head(static_cast<size_t>(u_len) + 1, 0);
    const RawFace* __restrict raw = a->raw + r0;
    for (int64_t i = 0; i < n_items; ++i) {
        ++head[raw[i].s0 - u_lo + 1];
    }
    for (int64_t i = 0; i < u_len; ++i) {
        head[i + 1] += head[i];
    }

    std::vector<CsrFaceItem> csr(static_cast<size_t>(n_items));
    std::vector<uint32_t> cur(head.begin(), head.begin() + u_len);
    for (int64_t i = 0; i < n_items; ++i) {
        const uint32_t du = static_cast<uint32_t>(raw[i].s0 - u_lo);
        csr[cur[du]++] = {raw[i].s12, raw[i].loc};
    }

    auto& locs = st->bucket_locs[b];
    locs.reserve(static_cast<size_t>(n_items / 8 + 16));

    for (int64_t du = 0; du < u_len; ++du) {
        const uint32_t s = head[du];
        const uint32_t e = head[du + 1];
        if (s == e) continue;
        const uint32_t len = e - s;
        CsrFaceItem* ptr = csr.data() + s;
        if (len <= 32) {
            for (uint32_t i = 1; i < len; ++i) {
                CsrFaceItem key = ptr[i];
                uint32_t j = i;
                while (j > 0 && ptr[j - 1].s12 > key.s12) {
                    ptr[j] = ptr[j - 1];
                    --j;
                }
                ptr[j] = key;
            }
        } else {
            std::sort(ptr, ptr + len, [](const CsrFaceItem& x, const CsrFaceItem& y) {
                return x.s12 < y.s12;
            });
        }
        uint32_t i = s;
        while (i < e) {
            const uint64_t key = csr[i].s12;
            uint32_t j = i + 1;
            while (j < e && csr[j].s12 == key) ++j;
            if (j == i + 1) {
                locs.push_back(csr[i].loc);
            }
            i = j;
        }
    }
}

// Boundary faces of m tets with corner ids under n_corners: count and scatter by smallest corner, then keep the faces met once.
int64_t bf_extract(const int64_t* conn, int64_t m, int64_t n_corners, const uint8_t* surf_mask,
                   WorkFn count, WorkFn scatter, void** out_state) {
    auto* st = new BfState();
    FmOwn own_(st);
    st->n_corners = n_corners;
    const int nt = (m >= 4096 && n_corners >= 64) ? pool().effective_threads() : 1;
    st->bucket_span = std::max<int64_t>(1, (n_corners + nt - 1) / nt);
    st->B = static_cast<int>((n_corners + st->bucket_span - 1) / st->bucket_span);

    const int B = st->B;
    std::vector<int64_t> counts(static_cast<size_t>(B) * B, 0);
    std::vector<int64_t> offsets(static_cast<size_t>(B) * B, 0);

    BfCountScatterArgs csa{conn, m, B, st->bucket_span, &counts, &offsets, nullptr, surf_mask, static_cast<uint32_t>(n_corners)};
    pool().run(B, count, &csa);

    std::vector<int64_t> b_start(B, 0), b_end(B, 0);
    int64_t cursor = 0;
    for (int b = 0; b < B; ++b) {
        b_start[b] = cursor;
        for (int t = 0; t < B; ++t) {
            offsets[static_cast<size_t>(t) * B + b] = cursor;
            cursor += counts[static_cast<size_t>(t) * B + b];
        }
        b_end[b] = cursor;
    }
    if (cursor <= 0) return 0;
    std::unique_ptr<RawFace[]> raw(new RawFace[static_cast<size_t>(cursor)]);
    csa.raw = raw.get();
    pool().run(B, scatter, &csa);

    st->bucket_locs.resize(B);
    BfDedupArgs da{st, raw.get(), &b_start, &b_end};
    pool().run(B, &bf_dedup_worker, &da);

    st->bucket_bf_off.resize(B, 0);
    int64_t tot = 0;
    for (int b = 0; b < B; ++b) {
        st->bucket_bf_off[b] = tot;
        tot += static_cast<int64_t>(st->bucket_locs[b].size());
    }
    *out_state = own_.release();
    return tot;
}

struct BfFillArgs {
    const BfState* st;
    const int64_t* conn4;
    int64_t* bf_el;
    int64_t* bf_k;
    int64_t* bf_c3;
};

void bf_fill_worker(void* raw_p, int tid, int /*nt*/) {
    const auto* a = static_cast<const BfFillArgs*>(raw_p);
    const BfState* st = a->st;
    const int b = tid;
    const auto& locs = st->bucket_locs[b];
    const int64_t base = st->bucket_bf_off[b];
    const int64_t* __restrict c4 = a->conn4;
    int64_t* __restrict bf_el = a->bf_el;
    int64_t* __restrict bf_k = a->bf_k;
    int64_t* __restrict bf_c3 = a->bf_c3;

    const size_t n = locs.size();
    for (size_t i = 0; i < n; ++i) {
        const uint32_t loc = locs[i];
        const int64_t e = static_cast<int64_t>(loc >> 2);
        const int64_t k = static_cast<int64_t>(loc & 3u);
        const int64_t idx = base + static_cast<int64_t>(i);
        bf_el[idx] = e;
        bf_k[idx] = k;
        const int64_t* c = c4 + e * 4;
        bf_c3[idx * 3 + 0] = c[FACE_V[k][0]];
        bf_c3[idx * 3 + 1] = c[FACE_V[k][1]];
        bf_c3[idx * 3 + 2] = c[FACE_V[k][2]];
    }
}

// ---------------------------------------------------------------------------
// 4. mark_touching_nodes (scan conn_gmsh for elements containing target_node)
// ---------------------------------------------------------------------------
struct TouchArgs {
    const int64_t* conn;
    int64_t m;
    int64_t target;
    std::vector<std::vector<int64_t>>* hits;
};

void touch_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<TouchArgs*>(raw_p);
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    const int64_t target = a->target;
    const int64_t* __restrict c = a->conn;
    auto& out = (*a->hits)[tid];
    for (int64_t e = lo; e < hi; ++e) {
        const int64_t* row = c + e * 10;
        for (int j = 0; j < 10; ++j) {
            if (row[j] == target) {
                out.push_back(e);
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Fast hash for check_seams
// ---------------------------------------------------------------------------
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct SeamSlot {
    int64_t x, y, z;
    uint8_t used;
};

struct SeamItem { int64_t x, y, z; uint64_t h; };

inline SeamItem seam_item(const double* p, double inv_tol) {
    const int64_t qx = static_cast<int64_t>(std::llrint(p[0] * inv_tol));
    const int64_t qy = static_cast<int64_t>(std::llrint(p[1] * inv_tol));
    const int64_t qz = static_cast<int64_t>(std::llrint(p[2] * inv_tol));
    uint64_t h = splitmix64(static_cast<uint64_t>(qx));
    h ^= splitmix64(static_cast<uint64_t>(qy) + 0x517cc1b727220a95ULL);
    h ^= splitmix64(static_cast<uint64_t>(qz) + 0x94d049bb133111ebULL);
    return {qx, qy, qz, h};
}

// How many of item(0) .. item(n - 1) repeat an earlier one.
template <class Item>
int64_t count_seam_dups(int64_t n, Item item) {
    size_t cap = 16;
    const size_t target = static_cast<size_t>(n) * 2 + 1;
    while (cap < target) cap <<= 1;
    const size_t mask = cap - 1;
    std::vector<SeamSlot> table(cap);
    std::memset(table.data(), 0, cap * sizeof(SeamSlot));
    int64_t dup = 0;
    for (int64_t i = 0; i < n; ++i) {
        const SeamItem it = item(i);
        size_t pos = static_cast<size_t>(it.h) & mask;
        for (;;) {
            SeamSlot& s = table[pos];
            if (!s.used) {
                s.x = it.x; s.y = it.y; s.z = it.z; s.used = 1;
                break;
            }
            if (s.x == it.x && s.y == it.y && s.z == it.z) {
                ++dup;
                break;
            }
            pos = (pos + 1) & mask;
        }
    }
    return dup;
}

// ---------------------------------------------------------------------------
// 6. Fast ASCII formatting helpers using C++17 std::to_chars
// ---------------------------------------------------------------------------
inline char* append_term(char* p, char* end, int64_t node, int32_t dof, double coef) {
    auto r1 = std::to_chars(p, end, node);
    if (r1.ec != std::errc{}) return nullptr;
    p = r1.ptr;
    if (end - p < 6) return nullptr;
    *p++ = ','; *p++ = ' ';
    auto r2 = std::to_chars(p, end, dof);
    if (r2.ec != std::errc{}) return nullptr;
    p = r2.ptr;
    if (end - p < 4) return nullptr;
    *p++ = ','; *p++ = ' ';
    // Normalize -0.0 to 0.0 to avoid "-0" noise
    if (coef == 0.0) coef = 0.0;
    auto r3 = std::to_chars(p, end, coef, std::chars_format::general, 9);
    if (r3.ec != std::errc{}) return nullptr;
    return r3.ptr;
}

}  // namespace

extern "C" {

FM_LAST_ERROR_EXPORT
FM_STATE_FREE_EXPORT

FM_API int fm_get_threads() {
    FM_TRY
    return pool().effective_threads();
    FM_CATCH(-1)
}

FM_API void fm_shutdown() {
    FM_TRY
    pool().shutdown();
    FM_CATCH()
}

FM_API void fm_inverted_and_quality(
    const double* X,
    const int64_t* conn_gmsh,
    int64_t m,
    uint8_t* inv_out,
    double* q_out
) {
    FM_TRY
    if (m <= 0) return;
    InvQualArgs args{X, conn_gmsh, m, inv_out, q_out};
    const int nt = (m >= 4096) ? pool().effective_threads() : 1;
    pool().run(nt, &inv_qual_worker, &args);
    FM_CATCH()
}

FM_API void fm_inverted_subset(
    const double* X,
    const int64_t* conn_gmsh,
    const int64_t* idx,
    int64_t n_idx,
    uint8_t* inv_out
) {
    FM_TRY
    if (n_idx <= 0) return;
    InvSubsetArgs args{X, conn_gmsh, idx, n_idx, inv_out};
    const int nt = (n_idx >= 4096) ? pool().effective_threads() : 1;
    pool().run(nt, &inv_subset_worker, &args);
    FM_CATCH()
}

FM_API int64_t fm_tet4_to_tet10_phase1(
    const int64_t* conn4,
    int64_t m,
    int64_t n4,
    void** out_state
) {
    FM_TRY
    *out_state = nullptr;
    if (m <= 0 || n4 <= 0) return 0;

    auto* st = new Tet10State();

    FmOwn own_(st);
    st->m = m;
    st->n4 = n4;
    const int nt = (m >= 4096 && n4 >= 64) ? pool().effective_threads() : 1;
    st->B = nt;
    st->bucket_span = std::max<int64_t>(1, (n4 + nt - 1) / nt);
    // Ensure B covers [0, n4) cleanly even if n4 is small
    st->B = static_cast<int>((n4 + st->bucket_span - 1) / st->bucket_span);

    const int B = st->B;
    std::vector<int64_t> counts(static_cast<size_t>(B) * B, 0);
    std::vector<int64_t> offsets(static_cast<size_t>(B) * B, 0);
    std::unique_ptr<RawEdge[]> raw(new RawEdge[static_cast<size_t>(m) * 6]);

    T10CountScatterArgs csa{conn4, m, B, st->bucket_span, &counts, &offsets, raw.get()};
    pool().run(B, &t10_count_worker, &csa);

    std::vector<int64_t> b_start(B, 0), b_end(B, 0);
    int64_t cursor = 0;
    for (int b = 0; b < B; ++b) {
        b_start[b] = cursor;
        for (int t = 0; t < B; ++t) {
            offsets[static_cast<size_t>(t) * B + b] = cursor;
            cursor += counts[static_cast<size_t>(t) * B + b];
        }
        b_end[b] = cursor;
    }

    pool().run(B, &t10_scatter_worker, &csa);

    st->bucket_csr.resize(B);
    st->bucket_edges.resize(B);
    T10DedupArgs da{st, raw.get(), &b_start, &b_end};
    pool().run(B, &t10_dedup_worker, &da);

    st->bucket_edge_off.resize(B, 0);
    int64_t tot = 0;
    for (int b = 0; b < B; ++b) {
        st->bucket_edge_off[b] = tot;
        tot += static_cast<int64_t>(st->bucket_edges[b].size());
    }
    *out_state = own_.release();
    return tot;
    FM_CATCH(-1)
}

FM_API void fm_tet4_to_tet10_phase2(
    void* state_ptr,
    const double* X4,
    const int64_t* conn4,
    double* X10,
    int64_t* conn10,
    int64_t* edge_keys,
    int64_t* edge_pairs
) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<Tet10State*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    std::memcpy(X10, X4, static_cast<size_t>(st->n4) * 3 * sizeof(double));
    T10FillArgs fa{st, X4, conn4, X10, conn10, edge_keys, edge_pairs};
    pool().run(st->B, &t10_copy_c4_worker, &fa);
    pool().run(st->B, &t10_fill_worker, &fa);
    FM_CATCH()
}

FM_API int64_t fm_boundary_faces_phase1(
    const int64_t* conn4,
    int64_t m,
    int64_t n_corners,
    void** out_state
) {
    FM_TRY
    *out_state = nullptr;
    if (m <= 0) return 0;

    int64_t max_id = 0;
    const int64_t total_v = m * 4;
    for (int64_t i = 0; i < total_v; ++i) {
        if (conn4[i] > max_id) max_id = conn4[i];
    }
    if (n_corners <= max_id) n_corners = max_id + 1;
    if (n_corners <= 0) return 0;

    return bf_extract(conn4, m, n_corners, nullptr, &bf_count_worker, &bf_scatter_worker, out_state);
    FM_CATCH(-1)
}

FM_API void fm_boundary_faces_phase2(
    void* state_ptr,
    const int64_t* conn4,
    int64_t* bf_el,
    int64_t* bf_k,
    int64_t* bf_c3
) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<BfState*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    BfFillArgs fa{st, conn4, bf_el, bf_k, bf_c3};
    pool().run(st->B, &bf_fill_worker, &fa);
    FM_CATCH()
}

FM_API int64_t fm_check_seams(
    const double* X,
    const int64_t* node_idx,
    int64_t n_idx,
    double tol
) {
    FM_TRY
    if (n_idx <= 1) return 0;
    const double inv_tol = 1.0 / tol;
    const int nt = (n_idx >= 8192) ? pool().effective_threads() : 1;
    if (nt <= 1) {
        return count_seam_dups(n_idx, [&](int64_t i) { return seam_item(X + (node_idx ? node_idx[i] : i) * 3, inv_tol); });
    }

    // Parallel radix-bucketed seam check: each bucket fits in L2 cache
    const int B = nt;
    std::vector<int64_t> counts(static_cast<size_t>(B) * B, 0);
    std::vector<int64_t> offsets(static_cast<size_t>(B) * B, 0);
    std::vector<SeamItem> items(static_cast<size_t>(n_idx));

    struct SeamCountArgs {
        const double* X;
        const int64_t* idx;
        int64_t n;
        double inv_tol;
        int B;
        int64_t* counts;
        int64_t* offsets;
        SeamItem* items;
    };
    auto count_fn = [](void* raw_p, int tid, int n_t) {
        auto* a = static_cast<SeamCountArgs*>(raw_p);
        const int64_t lo = (a->n * tid) / n_t;
        const int64_t hi = (a->n * (tid + 1)) / n_t;
        int64_t* cnt = a->counts + static_cast<size_t>(tid) * a->B;
        const double itol = a->inv_tol;
        const uint64_t ub = static_cast<uint64_t>(a->B);
        for (int64_t i = lo; i < hi; ++i) {
            const SeamItem it = seam_item(a->X + (a->idx ? a->idx[i] : i) * 3, itol);
            ++cnt[static_cast<int>((it.h >> 32) % ub)];
        }
    };
    auto scatter_fn = [](void* raw_p, int tid, int n_t) {
        auto* a = static_cast<SeamCountArgs*>(raw_p);
        const int64_t lo = (a->n * tid) / n_t;
        const int64_t hi = (a->n * (tid + 1)) / n_t;
        int64_t* off = a->offsets + static_cast<size_t>(tid) * a->B;
        const double itol = a->inv_tol;
        const uint64_t ub = static_cast<uint64_t>(a->B);
        for (int64_t i = lo; i < hi; ++i) {
            const SeamItem it = seam_item(a->X + (a->idx ? a->idx[i] : i) * 3, itol);
            const int b = static_cast<int>((it.h >> 32) % ub);
            a->items[off[b]++] = it;
        }
    };
    SeamCountArgs ca{X, node_idx, n_idx, inv_tol, B, counts.data(), offsets.data(), items.data()};
    pool().run(B, count_fn, &ca);

    std::vector<int64_t> b_start(B, 0), b_end(B, 0);
    int64_t cur = 0;
    for (int b = 0; b < B; ++b) {
        b_start[b] = cur;
        for (int t = 0; t < B; ++t) {
            offsets[static_cast<size_t>(t) * B + b] = cur;
            cur += counts[static_cast<size_t>(t) * B + b];
        }
        b_end[b] = cur;
    }
    pool().run(B, scatter_fn, &ca);

    std::vector<int64_t> dups(B, 0);
    struct SeamDedupArgs {
        const SeamItem* items;
        const int64_t* b_start;
        const int64_t* b_end;
        int64_t* dups;
    };
    auto dedup_fn = [](void* raw_p, int tid, int /*n_t*/) {
        auto* a = static_cast<SeamDedupArgs*>(raw_p);
        const int64_t s0 = a->b_start[tid];
        const int64_t s1 = a->b_end[tid];
        a->dups[tid] = (s1 - s0 <= 1) ? 0 : count_seam_dups(s1 - s0, [&](int64_t i) { return a->items[s0 + i]; });
    };
    SeamDedupArgs da{items.data(), b_start.data(), b_end.data(), dups.data()};
    pool().run(B, dedup_fn, &da);

    int64_t total_dup = 0;
    for (int b = 0; b < B; ++b) total_dup += dups[b];
    return total_dup;
    FM_CATCH(-1)
}

FM_API void fm_mark_touching_nodes(
    const int64_t* conn_gmsh,
    int64_t m,
    int64_t target_node,
    uint8_t* near_mask
) {
    FM_TRY
    if (m <= 0) return;
    const int nt = (m >= 16384) ? pool().effective_threads() : 1;
    std::vector<std::vector<int64_t>> hits(nt);
    TouchArgs args{conn_gmsh, m, target_node, &hits};
    pool().run(nt, &touch_worker, &args);
    for (int t = 0; t < nt; ++t) {
        for (int64_t e : hits[t]) {
            const int64_t* row = conn_gmsh + e * 10;
            for (int j = 0; j < 10; ++j) {
                near_mask[row[j]] = 1;
            }
        }
    }
    FM_CATCH()
}

FM_API int64_t fm_format_equation_terms(
    const int64_t* nodes,
    const int32_t* dofs,
    const double* coefs,
    int64_t n,
    int64_t first_idx,
    const int64_t* ref_nodes,
    const int32_t* ref_dofs,
    const double* ref_coefs,
    int64_t n_ref,
    char* out_buf,
    int64_t buf_cap
) {
    FM_TRY
    char* p = out_buf;
    char* const end = out_buf + buf_cap;
    const int64_t total = n_ref + n;
    static constexpr const char HDR[] = "*EQUATION\n";
    if (end - p < 32) return -1;
    std::memcpy(p, HDR, sizeof(HDR) - 1);
    p += sizeof(HDR) - 1;
    auto rh = std::to_chars(p, end, total);
    if (rh.ec != std::errc{}) return -1;
    p = rh.ptr;
    if (p >= end) return -1;
    *p++ = '\n';

    int64_t emitted = 0;
    auto emit = [&](int64_t nd, int32_t df, double cf) -> bool {
        if (emitted > 0) {
            if ((emitted & 3) == 0) {
                if (p >= end) return false;
                *p++ = '\n';
            } else {
                if (end - p < 2) return false;
                *p++ = ','; *p++ = ' ';
            }
        }
        p = append_term(p, end, nd, df, cf);
        if (!p) return false;
        ++emitted;
        return true;
    };

    if (n_ref > 0) {
        for (int64_t i = 0; i < n_ref; ++i) {
            if (!emit(ref_nodes[i], ref_dofs[i], ref_coefs[i])) return -1;
        }
        for (int64_t i = 0; i < n; ++i) {
            if (!emit(nodes[i], dofs[i], coefs[i])) return -1;
        }
    } else {
        if (first_idx >= 0 && first_idx < n) {
            if (!emit(nodes[first_idx], dofs[first_idx], coefs[first_idx])) return -1;
        }
        for (int64_t i = 0; i < n; ++i) {
            if (i == first_idx) continue;
            if (!emit(nodes[i], dofs[i], coefs[i])) return -1;
        }
    }
    return static_cast<int64_t>(p - out_buf);
    FM_CATCH(-1)
}

FM_API int64_t fm_format_cload_lines(
    const int64_t* nodes,
    const int32_t* dofs,
    const double* vals,
    int64_t n,
    char* out_buf,
    int64_t buf_cap
) {
    FM_TRY
    char* p = out_buf;
    char* const end = out_buf + buf_cap;
    for (int64_t i = 0; i < n; ++i) {
        if (i > 0) {
            if (p >= end) return -1;
            *p++ = '\n';
        }
        p = append_term(p, end, nodes[i], dofs[i], vals[i]);
        if (!p) return -1;
    }
    return static_cast<int64_t>(p - out_buf);
    FM_CATCH(-1)
}

}  // extern "C"

// ---------------------------------------------------------------------------
// 7. Round 6 kernels: parallel tet4 qual, midside update, analytic projection,
//    3-col CSR Jacobi-PCG, 3D edge Laplacian CSR, stride-10 boundary faces,
//    GMSH->CCX copy, and conformal priority-edge tet4 bisection.
// ---------------------------------------------------------------------------
namespace {

struct Tet4QualArgs {
    const double* X;
    const int64_t* c4;
    int64_t m;
    double qmin;
    double* qual_out;
    int64_t* bad_per_t;
};

void tet4_qual_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<Tet4QualArgs*>(raw_p);
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    const double* __restrict X = a->X;
    const int64_t* __restrict c4 = a->c4;
    double* __restrict qout = a->qual_out;
    const double qmin = a->qmin;
    const double s2 = std::sqrt(2.0);
    int64_t bad = 0;
    for (int64_t i = lo; i < hi; ++i) {
        const double* p0 = X + 3 * c4[4 * i];
        const double* p1 = X + 3 * c4[4 * i + 1];
        const double* p2 = X + 3 * c4[4 * i + 2];
        const double* p3 = X + 3 * c4[4 * i + 3];
        const double ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
        const double bx = p2[0] - p0[0], by = p2[1] - p0[1], bz = p2[2] - p0[2];
        const double cx = p3[0] - p0[0], cy = p3[1] - p0[1], cz = p3[2] - p0[2];
        const double v = (ay * bz - az * by) * cx + (az * bx - ax * bz) * cy + (ax * by - ay * bx) * cz;
        const double dx = bx - ax, dy = by - ay, dz = bz - az;
        const double ex = cx - ax, ey = cy - ay, ez = cz - az;
        const double fx = cx - bx, fy = cy - by, fz = cz - bz;
        const double s01 = ax * ax + ay * ay + az * az;
        const double s02 = bx * bx + by * by + bz * bz;
        const double s03 = cx * cx + cy * cy + cz * cz;
        const double s12 = dx * dx + dy * dy + dz * dz;
        const double s13 = ex * ex + ey * ey + ez * ez;
        const double s23 = fx * fx + fy * fy + fz * fz;
        const double sl6 = s01 + s02 + s03 + s12 + s13 + s23;
        const double r = std::sqrt(sl6 * (1.0 / 6.0));
        const double den = r * r * r;
        const double q = (den > 0.0) ? (s2 * v / den) : 0.0;
        if (qout) qout[i] = q;
        if (!(q >= qmin)) ++bad;
    }
    a->bad_per_t[tid] = bad;
}

struct MidUpdateArgs {
    double* X;
    const int64_t* edge_pairs;
    int64_t n4;
    int64_t ne;
};

void mid_update_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<MidUpdateArgs*>(raw_p);
    const int64_t lo = (a->ne * tid) / nt;
    const int64_t hi = (a->ne * (tid + 1)) / nt;
    double* __restrict X = a->X;
    const int64_t* __restrict ep = a->edge_pairs;
    const int64_t n4 = a->n4;
    for (int64_t e = lo; e < hi; ++e) {
        const double* p0 = X + 3 * ep[2 * e];
        const double* p1 = X + 3 * ep[2 * e + 1];
        double* pm = X + 3 * (n4 + e);
        pm[0] = 0.5 * (p0[0] + p1[0]);
        pm[1] = 0.5 * (p0[1] + p1[1]);
        pm[2] = 0.5 * (p0[2] + p1[2]);
    }
}

struct ProjArgs {
    double* X;
    const int32_t* idx;
    int64_t n_idx;
    int kind;  // 0=Plane, 1=Cylinder, 2=Sphere, 3=Cone, 4=Torus, 5=Circle
    const double* p;
};

void proj_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<ProjArgs*>(raw_p);
    const int64_t lo = (a->n_idx * tid) / nt;
    const int64_t hi = (a->n_idx * (tid + 1)) / nt;
    double* __restrict X = a->X;
    const int32_t* __restrict idx = a->idx;
    const double* pr = a->p;
    const int kind = a->kind;

    if (kind == 0) {  // Plane: ox,oy,oz, nx,ny,nz
        const double ox = pr[0], oy = pr[1], oz = pr[2];
        const double nx = pr[3], ny = pr[4], nz = pr[5];
        for (int64_t i = lo; i < hi; ++i) {
            double* q = X + 3 * static_cast<int64_t>(idx[i]);
            const double d = (q[0] - ox) * nx + (q[1] - oy) * ny + (q[2] - oz) * nz;
            q[0] -= d * nx; q[1] -= d * ny; q[2] -= d * nz;
        }
    } else if (kind == 1) {  // Cylinder: ox,oy,oz, ax,ay,az, r
        const double ox = pr[0], oy = pr[1], oz = pr[2];
        const double ax = pr[3], ay = pr[4], az = pr[5], r = pr[6];
        for (int64_t i = lo; i < hi; ++i) {
            double* q = X + 3 * static_cast<int64_t>(idx[i]);
            const double vx = q[0] - ox, vy = q[1] - oy, vz = q[2] - oz;
            const double z = vx * ax + vy * ay + vz * az;
            const double rx = vx - z * ax, ry = vy - z * ay, rz = vz - z * az;
            const double rn = std::sqrt(rx * rx + ry * ry + rz * rz);
            const double sc = (rn > 1e-15) ? (r / rn) : 0.0;
            q[0] = ox + z * ax + rx * sc;
            q[1] = oy + z * ay + ry * sc;
            q[2] = oz + z * az + rz * sc;
        }
    } else if (kind == 2) {  // Sphere: ox,oy,oz, r
        const double ox = pr[0], oy = pr[1], oz = pr[2], r = pr[3];
        for (int64_t i = lo; i < hi; ++i) {
            double* q = X + 3 * static_cast<int64_t>(idx[i]);
            const double vx = q[0] - ox, vy = q[1] - oy, vz = q[2] - oz;
            const double rn = std::sqrt(vx * vx + vy * vy + vz * vz);
            const double sc = (rn > 1e-15) ? (r / rn) : 0.0;
            q[0] = ox + vx * sc; q[1] = oy + vy * sc; q[2] = oz + vz * sc;
        }
    } else if (kind == 3) {  // Cone: ox,oy,oz, ax,ay,az, ref_r, cos_a, sin_a
        const double ox = pr[0], oy = pr[1], oz = pr[2];
        const double ax = pr[3], ay = pr[4], az = pr[5];
        const double rr = pr[6], ca = pr[7], sa = pr[8];
        for (int64_t i = lo; i < hi; ++i) {
            double* q = X + 3 * static_cast<int64_t>(idx[i]);
            const double vx = q[0] - ox, vy = q[1] - oy, vz = q[2] - oz;
            const double z = vx * ax + vy * ay + vz * az;
            const double rx = vx - z * ax, ry = vy - z * ay, rz = vz - z * az;
            const double rho = std::sqrt(rx * rx + ry * ry + rz * rz);
            const double s = z * ca + (rho - rr) * sa;
            const double zp = s * ca;
            const double rhop = rr + s * sa;
            const double sc = (rho > 1e-15) ? (rhop / rho) : 0.0;
            q[0] = ox + zp * ax + rx * sc;
            q[1] = oy + zp * ay + ry * sc;
            q[2] = oz + zp * az + rz * sc;
        }
    } else if (kind == 4) {  // Torus: ox,oy,oz, ax,ay,az, R_maj, r_min
        const double ox = pr[0], oy = pr[1], oz = pr[2];
        const double ax = pr[3], ay = pr[4], az = pr[5];
        const double R = pr[6], r = pr[7];
        for (int64_t i = lo; i < hi; ++i) {
            double* q = X + 3 * static_cast<int64_t>(idx[i]);
            const double vx = q[0] - ox, vy = q[1] - oy, vz = q[2] - oz;
            const double z = vx * ax + vy * ay + vz * az;
            const double rx = vx - z * ax, ry = vy - z * ay, rz = vz - z * az;
            const double rho = std::sqrt(rx * rx + ry * ry + rz * rz);
            const double rsc = (rho > 1e-15) ? (R / rho) : 0.0;
            const double cx = rx * rsc, cy = ry * rsc, cz = rz * rsc;
            const double dx = vx - cx, dy = vy - cy, dz = vz - cz;
            const double dn = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double dsc = (dn > 1e-15) ? (r / dn) : 0.0;
            q[0] = ox + cx + dx * dsc;
            q[1] = oy + cy + dy * dsc;
            q[2] = oz + cz + dz * dsc;
        }
    } else if (kind == 5) {  // Circle 1D: cx,cy,cz, ax,ay,az, r
        const double cx = pr[0], cy = pr[1], cz = pr[2];
        const double ax = pr[3], ay = pr[4], az = pr[5], r = pr[6];
        for (int64_t i = lo; i < hi; ++i) {
            double* q = X + 3 * static_cast<int64_t>(idx[i]);
            const double vx = q[0] - cx, vy = q[1] - cy, vz = q[2] - cz;
            const double z = vx * ax + vy * ay + vz * az;
            const double rx = vx - z * ax, ry = vy - z * ay, rz = vz - z * az;
            const double rn = std::sqrt(rx * rx + ry * ry + rz * rz);
            const double sc = (rn > 1e-15) ? (r / rn) : 0.0;
            q[0] = cx + rx * sc;
            q[1] = cy + ry * sc;
            q[2] = cz + rz * sc;
        }
    }
}

// Parallel 3-column CSR Jacobi-PCG
struct PcgSpmvArgs {
    int64_t n;
    const int32_t* indptr;
    const int32_t* indices;
    const double* data;
    const double* x;
    double* y;
    double* dot_out;  // 3 doubles per thread
};

void pcg_spmv_dot_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<PcgSpmvArgs*>(raw_p);
    const int64_t lo = (a->n * tid) / nt;
    const int64_t hi = (a->n * (tid + 1)) / nt;
    const int32_t* __restrict ptr = a->indptr;
    const int32_t* __restrict idx = a->indices;
    const double* __restrict dat = a->data;
    const double* __restrict x = a->x;
    double* __restrict y = a->y;
    double d0 = 0.0, d1 = 0.0, d2 = 0.0;
    for (int64_t i = lo; i < hi; ++i) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        const int32_t p0 = ptr[i], p1 = ptr[i + 1];
        for (int32_t p = p0; p < p1; ++p) {
            const double w = dat[p];
            const double* xj = x + 3 * static_cast<int64_t>(idx[p]);
            s0 += w * xj[0];
            s1 += w * xj[1];
            s2 += w * xj[2];
        }
        y[3 * i + 0] = s0;
        y[3 * i + 1] = s1;
        y[3 * i + 2] = s2;
        d0 += x[3 * i + 0] * s0;
        d1 += x[3 * i + 1] * s1;
        d2 += x[3 * i + 2] * s2;
    }
    if (a->dot_out) {
        a->dot_out[3 * tid + 0] = d0;
        a->dot_out[3 * tid + 1] = d1;
        a->dot_out[3 * tid + 2] = d2;
    }
}

struct PcgUpdateArgs {
    int64_t n;
    double* X;
    double* R;
    const double* P;
    const double* AP;
    const double* inv_diag;
    double* Z;
    double alpha[3];
    double* r2_out;  // 3 per thread
    double* rz_out;  // 3 per thread
};

void pcg_update_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<PcgUpdateArgs*>(raw_p);
    const int64_t lo = (a->n * tid) / nt;
    const int64_t hi = (a->n * (tid + 1)) / nt;
    double* __restrict X = a->X;
    double* __restrict R = a->R;
    const double* __restrict P = a->P;
    const double* __restrict AP = a->AP;
    const double* __restrict id = a->inv_diag;
    double* __restrict Z = a->Z;
    const double a0 = a->alpha[0], a1 = a->alpha[1], a2 = a->alpha[2];
    double rn0 = 0.0, rn1 = 0.0, rn2 = 0.0;
    double rz0 = 0.0, rz1 = 0.0, rz2 = 0.0;
    for (int64_t i = lo; i < hi; ++i) {
        const int64_t k = 3 * i;
        X[k + 0] += a0 * P[k + 0];
        X[k + 1] += a1 * P[k + 1];
        X[k + 2] += a2 * P[k + 2];
        const double r0 = R[k + 0] - a0 * AP[k + 0];
        const double r1 = R[k + 1] - a1 * AP[k + 1];
        const double r2 = R[k + 2] - a2 * AP[k + 2];
        R[k + 0] = r0; R[k + 1] = r1; R[k + 2] = r2;
        const double invd = id[i];
        const double z0 = invd * r0, z1 = invd * r1, z2 = invd * r2;
        Z[k + 0] = z0; Z[k + 1] = z1; Z[k + 2] = z2;
        rn0 += r0 * r0; rn1 += r1 * r1; rn2 += r2 * r2;
        rz0 += r0 * z0; rz1 += r1 * z1; rz2 += r2 * z2;
    }
    a->r2_out[3 * tid + 0] = rn0; a->r2_out[3 * tid + 1] = rn1; a->r2_out[3 * tid + 2] = rn2;
    a->rz_out[3 * tid + 0] = rz0; a->rz_out[3 * tid + 1] = rz1; a->rz_out[3 * tid + 2] = rz2;
}

struct PcgPUpdateArgs {
    int64_t n;
    double* P;
    const double* Z;
    double beta[3];
};

void pcg_p_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<PcgPUpdateArgs*>(raw_p);
    const int64_t lo = (a->n * tid) / nt;
    const int64_t hi = (a->n * (tid + 1)) / nt;
    double* __restrict P = a->P;
    const double* __restrict Z = a->Z;
    const double b0 = a->beta[0], b1 = a->beta[1], b2 = a->beta[2];
    for (int64_t i = lo; i < hi; ++i) {
        const int64_t k = 3 * i;
        P[k + 0] = Z[k + 0] + b0 * P[k + 0];
        P[k + 1] = Z[k + 1] + b1 * P[k + 1];
        P[k + 2] = Z[k + 2] + b2 * P[k + 2];
    }
}

// Fast C++ 3D Laplacian CSR builder from unique edge_pairs (ne, 2) + edge mult
struct Lap3dState : FmState {
    std::vector<int32_t> indptr_II;
    std::vector<int32_t> indices_II;
    std::vector<double> data_II;
    std::vector<int32_t> indptr_IB;
    std::vector<int32_t> indices_IB;
    std::vector<double> data_IB;
    std::vector<double> inv_diag;
};

// Stride-10 boundary face extraction (zero conn[:,:4] copy) + bf_m3 + bnd_mask
void bf10_count_mask_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<BfCountScatterArgs*>(raw_p);
    const int B = a->B;
    const int64_t span = a->bucket_span;
    const uint8_t* __restrict sm = a->surf_mask;
    const uint32_t mlen = a->mask_len;
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    int64_t* cnt = a->counts->data() + static_cast<size_t>(tid) * B;
    const int64_t* __restrict c10 = a->conn;
    for (int64_t e = lo; e < hi; ++e) {
        const int64_t* c = c10 + e * 10;
        const uint32_t v0 = static_cast<uint32_t>(c[0]);
        const uint32_t v1 = static_cast<uint32_t>(c[1]);
        const uint32_t v2 = static_cast<uint32_t>(c[2]);
        const uint32_t v3 = static_cast<uint32_t>(c[3]);
        const int i0 = (v0 < mlen) && sm[v0];
        const int i1 = (v1 < mlen) && sm[v1];
        const int i2 = (v2 < mlen) && sm[v2];
        const int i3 = (v3 < mlen) && sm[v3];
        const int ni = i0 + i1 + i2 + i3;
        if (ni < 3) continue;
        const uint32_t m01 = v0 < v1 ? v0 : v1;
        const uint32_t m23 = v2 < v3 ? v2 : v3;
        if (ni == 4) {
            ++cnt[(m01 < v2 ? m01 : v2) / span];
            ++cnt[(m01 < v3 ? m01 : v3) / span];
            ++cnt[(v1 < m23 ? v1 : m23) / span];
            ++cnt[(v0 < m23 ? v0 : m23) / span];
        } else {
            if (!i3) ++cnt[(m01 < v2 ? m01 : v2) / span];
            else if (!i2) ++cnt[(m01 < v3 ? m01 : v3) / span];
            else if (!i0) ++cnt[(v1 < m23 ? v1 : m23) / span];
            else ++cnt[(v0 < m23 ? v0 : m23) / span];
        }
    }
}

void bf10_scatter_mask_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<BfCountScatterArgs*>(raw_p);
    const int64_t span = a->bucket_span;
    const uint8_t* __restrict sm = a->surf_mask;
    const uint32_t mlen = a->mask_len;
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    int64_t* off = a->offsets->data() + static_cast<size_t>(tid) * a->B;
    const int64_t* __restrict c10 = a->conn;
    RawFace* __restrict out = a->raw;
    for (int64_t e = lo; e < hi; ++e) {
        const int64_t* c = c10 + e * 10;
        const uint32_t v0 = static_cast<uint32_t>(c[0]);
        const uint32_t v1 = static_cast<uint32_t>(c[1]);
        const uint32_t v2 = static_cast<uint32_t>(c[2]);
        const uint32_t v3 = static_cast<uint32_t>(c[3]);
        const int ni = ((v0 < mlen) && sm[v0]) + ((v1 < mlen) && sm[v1]) + ((v2 < mlen) && sm[v2]) + ((v3 < mlen) && sm[v3]);
        if (ni < 3) continue;
        const uint32_t base_loc = static_cast<uint32_t>(e << 2);
        for (int k = 0; k < 4; ++k) {
            uint32_t s0 = static_cast<uint32_t>(c[FACE_V[k][0]]);
            uint32_t s1 = static_cast<uint32_t>(c[FACE_V[k][1]]);
            uint32_t s2 = static_cast<uint32_t>(c[FACE_V[k][2]]);
            if (s0 >= mlen || !sm[s0] || s1 >= mlen || !sm[s1] || s2 >= mlen || !sm[s2]) continue;
            sort3(s0, s1, s2);
            const int b = static_cast<int>(s0 / span);
            out[off[b]++] = {s0, base_loc | static_cast<uint32_t>(k),
                             (static_cast<uint64_t>(s1) << 32) | s2};
        }
    }
}

void bf10_count_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<BfCountScatterArgs*>(raw_p);
    const int B = a->B;
    const int64_t span = a->bucket_span;
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    int64_t* cnt = a->counts->data() + static_cast<size_t>(tid) * B;
    const int64_t* __restrict c10 = a->conn;
    for (int64_t e = lo; e < hi; ++e) {
        const int64_t* c = c10 + e * 10;
        const uint32_t v0 = static_cast<uint32_t>(c[0]);
        const uint32_t v1 = static_cast<uint32_t>(c[1]);
        const uint32_t v2 = static_cast<uint32_t>(c[2]);
        const uint32_t v3 = static_cast<uint32_t>(c[3]);
        const uint32_t m01 = v0 < v1 ? v0 : v1;
        const uint32_t m23 = v2 < v3 ? v2 : v3;
        ++cnt[(m01 < v2 ? m01 : v2) / span];
        ++cnt[(m01 < v3 ? m01 : v3) / span];
        ++cnt[(v1 < m23 ? v1 : m23) / span];
        ++cnt[(v0 < m23 ? v0 : m23) / span];
    }
}

void bf10_scatter_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<BfCountScatterArgs*>(raw_p);
    const int64_t span = a->bucket_span;
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    int64_t* off = a->offsets->data() + static_cast<size_t>(tid) * a->B;
    const int64_t* __restrict c10 = a->conn;
    RawFace* __restrict out = a->raw;
    for (int64_t e = lo; e < hi; ++e) {
        const int64_t* c = c10 + e * 10;
        const uint32_t base_loc = static_cast<uint32_t>(e << 2);
        for (int k = 0; k < 4; ++k) {
            uint32_t s0 = static_cast<uint32_t>(c[FACE_V[k][0]]);
            uint32_t s1 = static_cast<uint32_t>(c[FACE_V[k][1]]);
            uint32_t s2 = static_cast<uint32_t>(c[FACE_V[k][2]]);
            sort3(s0, s1, s2);
            const int b = static_cast<int>(s0 / span);
            out[off[b]++] = {s0, base_loc | static_cast<uint32_t>(k),
                             (static_cast<uint64_t>(s1) << 32) | s2};
        }
    }
}

static constexpr int FMID_G[4][3] = {
    {4, 5, 6}, {7, 9, 4}, {9, 8, 5}, {8, 7, 6}
};

struct Bf10FillArgs {
    const BfState* st;
    const int64_t* conn10;
    int64_t* bf_el;
    int64_t* bf_k;
    int64_t* bf_c3;
    int64_t* bf_m3;
    uint8_t* bnd_mask;
};

void bf10_fill_worker(void* raw_p, int tid, int /*nt*/) {
    const auto* a = static_cast<const Bf10FillArgs*>(raw_p);
    const BfState* st = a->st;
    const auto& locs = st->bucket_locs[tid];
    const int64_t base = st->bucket_bf_off[tid];
    const int64_t* __restrict c10 = a->conn10;
    int64_t* __restrict bf_el = a->bf_el;
    int64_t* __restrict bf_k = a->bf_k;
    int64_t* __restrict bf_c3 = a->bf_c3;
    int64_t* __restrict bf_m3 = a->bf_m3;
    uint8_t* __restrict bmask = a->bnd_mask;
    const size_t n = locs.size();
    for (size_t i = 0; i < n; ++i) {
        const uint32_t loc = locs[i];
        const int64_t e = static_cast<int64_t>(loc >> 2);
        const int64_t k = static_cast<int64_t>(loc & 3u);
        const int64_t idx = base + static_cast<int64_t>(i);
        bf_el[idx] = e;
        bf_k[idx] = k;
        const int64_t* c = c10 + e * 10;
        const int64_t c0 = c[FACE_V[k][0]], c1 = c[FACE_V[k][1]], c2 = c[FACE_V[k][2]];
        const int64_t m0 = c[FMID_G[k][0]], m1 = c[FMID_G[k][1]], m2 = c[FMID_G[k][2]];
        bf_c3[idx * 3 + 0] = c0; bf_c3[idx * 3 + 1] = c1; bf_c3[idx * 3 + 2] = c2;
        if (bf_m3) {
            bf_m3[idx * 3 + 0] = m0; bf_m3[idx * 3 + 1] = m1; bf_m3[idx * 3 + 2] = m2;
        }
        if (bmask) {
            bmask[c0] = 1; bmask[c1] = 1; bmask[c2] = 1;
            bmask[m0] = 1; bmask[m1] = 1; bmask[m2] = 1;
        }
    }
}

struct CopyCcxArgs {
    const int64_t* src;
    int64_t* dst;
    int64_t m;
};

void copy_ccx_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<CopyCcxArgs*>(raw_p);
    const int64_t lo = (a->m * tid) / nt;
    const int64_t hi = (a->m * (tid + 1)) / nt;
    const int64_t* __restrict s = a->src;
    int64_t* __restrict d = a->dst;
    for (int64_t i = lo; i < hi; ++i) {
        const int64_t* r = s + i * 10;
        int64_t* w = d + i * 10;
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2]; w[3] = r[3];
        w[4] = r[4]; w[5] = r[5]; w[6] = r[6]; w[7] = r[7];
        w[8] = r[9]; w[9] = r[8];
    }
}

// Conformal priority-edge tet4 + boundary-triangle bisection
struct MarkSlot {
    uint64_t key;   // ((u << 32) | v) + 1 (0 = empty)
    int64_t mid;    // new corner vertex id >= n4
    int32_t rank;   // strictly unique priority rank 1..n_mark (higher bisects first)
};

struct BisectState : FmState {
    std::vector<int64_t> c4_out;
    std::vector<int64_t> tri_out;
    std::vector<int32_t> tri_fid_out;
    std::vector<int32_t> new_v_f1;  // for each new vertex k=0..n_mark-1: first CAD face id (0 = interior)
    std::vector<int32_t> new_v_f2;  // second CAD face id (0 = single face or interior)
};

inline bool mark_lookup(const std::vector<MarkSlot>& tab, size_t mask, int64_t a, int64_t b, int64_t& mid, int32_t& rank) {
    const uint64_t u = static_cast<uint64_t>(a < b ? a : b);
    const uint64_t v = static_cast<uint64_t>(a < b ? b : a);
    const uint64_t key = ((u << 32) | v) + 1ULL;
    size_t pos = static_cast<size_t>(splitmix64(key)) & mask;
    for (;;) {
        const MarkSlot& s = tab[pos];
        if (s.key == 0) return false;
        if (s.key == key) {
            mid = s.mid;
            rank = s.rank;
            return true;
        }
        pos = (pos + 1) & mask;
    }
}

}  // namespace

extern "C" {

// Straight tet4 check in one pass: the count of tets whose quality
// 6*sqrt(2)*V / l_rms^3 is under qmin (flat, inverted and NaN tets count too).
FM_API int64_t fm_tet4_check_qual(
    const double* X,
    const int64_t* c4,
    int64_t m,
    double qmin,
    double* qual_out
) {
    FM_TRY
    if (m <= 0) return 0;
    const int nt = (m >= 8192) ? pool().effective_threads() : 1;
    std::vector<int64_t> bad_t(nt, 0);
    Tet4QualArgs args{X, c4, m, qmin, qual_out, bad_t.data()};
    pool().run(nt, &tet4_qual_worker, &args);
    int64_t tot = 0;
    for (int t = 0; t < nt; ++t) tot += bad_t[t];
    return tot;
    FM_CATCH(-1)
}

// Indices of the tet10 elements with at least one marked mid-side node (columns 4..9); returns the count.
FM_API int64_t fm_select_marked_mid(
    const int64_t* conn10,
    int64_t m,
    const uint8_t* mark,
    int64_t* idx_out
) {
    FM_TRY
    int64_t k = 0;
    for (int64_t i = 0; i < m; ++i) {
        const int64_t* c = conn10 + 10 * i;
        if (mark[c[4]] | mark[c[5]] | mark[c[6]] | mark[c[7]] | mark[c[8]] | mark[c[9]]) idx_out[k++] = i;
    }
    return k;
    FM_CATCH(-1)
}

FM_API void fm_update_midsides(
    double* X,
    const int64_t* edge_pairs,
    int64_t n4,
    int64_t ne
) {
    FM_TRY
    if (ne <= 0) return;
    const int nt = (ne >= 8192) ? pool().effective_threads() : 1;
    MidUpdateArgs args{X, edge_pairs, n4, ne};
    pool().run(nt, &mid_update_worker, &args);
    FM_CATCH()
}

FM_API void fm_project_surf_batch(
    double* X,
    const int32_t* idx,
    int64_t n_idx,
    int kind,
    const double* params
) {
    FM_TRY
    if (n_idx <= 0) return;
    const int nt = (n_idx >= 4096) ? pool().effective_threads() : 1;
    ProjArgs args{X, idx, n_idx, kind, params};
    pool().run(nt, &proj_worker, &args);
    FM_CATCH()
}

// Where each edge lo[i]-hi[i] stands in a table of sorted unique edges: indices[indptr[a] .. indptr[a + 1]) are the other ends of node a, rising,
// for the n nodes a of the table. -1 for one that is not there (0 is the place of the first edge) and for a node lo[i] outside 0 .. n - 1.
FM_API void fm_edge_ids(const int32_t* indptr, const int32_t* indices, int64_t n, const int32_t* lo, const int32_t* hi, int64_t k, int32_t* out) {
    FM_TRY
    for (int64_t i = 0; i < k; ++i) {
        if (lo[i] < 0 || lo[i] >= n) { out[i] = -1; continue; }
        const int32_t *a = indices + indptr[lo[i]], *b = indices + indptr[lo[i] + 1], *p = std::lower_bound(a, b, hi[i]);
        out[i] = p < b && *p == hi[i] ? static_cast<int32_t>(p - indices) : -1;
    }
    FM_CATCH()
}

// The cheapest one-to-one pairing of the rows and columns of the full matrix C (n x n): col[i] is the column of row i. Every row in turn takes the shortest
// path to a free column (Jonker and Volgenant, Computing 38, 1987, the augmenting part; Kuhn 1955). Returns 0, or -1 (col untouched) when a cost is
// NaN or infinite: no pairing is the cheapest then.
FM_API int fm_pairs(int64_t n, const double* C, int32_t* col) {
    FM_TRY
    for (int64_t i = 0; i < n * n; ++i) if (!std::isfinite(C[i])) return -1;
    const size_t m = static_cast<size_t>(n) + 1; const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> u(m, 0.0), v(m, 0.0), best(m); std::vector<size_t> of(m, 0), way(m); std::vector<char> used(m);  // of[j]: the row at column j, both from 1; column 0 holds the new row
    for (size_t i = 1; i < m; ++i) {
        size_t j = 0; of[0] = i; std::fill(best.begin(), best.end(), inf); std::fill(used.begin(), used.end(), 0);
        do {
            used[j] = 1; const size_t r = of[j]; size_t next = 0; double step = inf; const double* c = C + (r - 1) * static_cast<size_t>(n);
            for (size_t k = 1; k < m; ++k) if (!used[k]) {
                const double d = c[k - 1] - u[r] - v[k];
                if (d < best[k]) { best[k] = d; way[k] = j; }
                if (best[k] < step) { step = best[k]; next = k; }
            }
            if (!next) return -1;  // not reached with finite costs
            for (size_t k = 0; k < m; ++k) if (used[k]) { u[of[k]] += step; v[k] -= step; } else best[k] -= step;
            j = next;
        } while (of[j]);
        for (; j; j = way[j]) of[j] = of[way[j]];
    }
    for (size_t k = 1; k < m; ++k) col[of[k] - 1] = static_cast<int32_t>(k - 1);
    return 0;
    FM_CATCH(-1)
}

// Y = A X for three columns side by side.
FM_API void fm_csr_mul3(int64_t n, const int32_t* indptr, const int32_t* indices, const double* data, const double* X, double* Y) {
    FM_TRY
    for (int64_t i = 0; i < n; ++i) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (int32_t p = indptr[i]; p < indptr[i + 1]; ++p) {
            const double w = data[p], *x = X + 3 * static_cast<int64_t>(indices[p]);
            s0 += w * x[0]; s1 += w * x[1]; s2 += w * x[2];
        }
        Y[3 * i] = s0; Y[3 * i + 1] = s1; Y[3 * i + 2] = s2;
    }
    FM_CATCH()
}

FM_API int fm_pcg3_csr(
    int64_t n,
    const int32_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* inv_diag,
    const double* rhs,
    double* x_io,
    double tol,
    int max_iter
) {
    FM_TRY
    if (n <= 0) return 0;
    const size_t n3 = static_cast<size_t>(n) * 3;
    std::vector<double> R(n3), Z(n3), P(n3);

    if (n < 32768 && indptr[n] < 400000) {
        // Tight single-threaded L2/L3-hot path: zero thread-pool wakeup overhead
        double b2[3] = {0.0, 0.0, 0.0};
        double r2[3] = {0.0, 0.0, 0.0};
        double rz[3] = {0.0, 0.0, 0.0};
        for (int64_t i = 0; i < n; ++i) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            const int32_t p0 = indptr[i], p1 = indptr[i + 1];
            for (int32_t p = p0; p < p1; ++p) {
                const double w = data[p];
                const double* xj = x_io + 3 * static_cast<int64_t>(indices[p]);
                s0 += w * xj[0]; s1 += w * xj[1]; s2 += w * xj[2];
            }
            const int64_t k = 3 * i;
            const double id = inv_diag[i];
            const double rv0 = rhs[k + 0] - s0, rv1 = rhs[k + 1] - s1, rv2 = rhs[k + 2] - s2;
            R[k + 0] = rv0; R[k + 1] = rv1; R[k + 2] = rv2;
            const double zv0 = id * rv0, zv1 = id * rv1, zv2 = id * rv2;
            Z[k + 0] = zv0; Z[k + 1] = zv1; Z[k + 2] = zv2;
            P[k + 0] = zv0; P[k + 1] = zv1; P[k + 2] = zv2;
            b2[0] += rhs[k + 0] * rhs[k + 0]; b2[1] += rhs[k + 1] * rhs[k + 1]; b2[2] += rhs[k + 2] * rhs[k + 2];
            r2[0] += rv0 * rv0; r2[1] += rv1 * rv1; r2[2] += rv2 * rv2;
            rz[0] += rv0 * zv0; rz[1] += rv1 * zv1; rz[2] += rv2 * zv2;
        }
        double thr2[3];
        for (int c = 0; c < 3; ++c) {
            const double t = std::max(tol * std::sqrt(b2[c]), 1e-13);
            thr2[c] = t * t;
        }
        const int n_act0 = (r2[0] > thr2[0]) + (r2[1] > thr2[1]) + (r2[2] > thr2[2]);
        if (n_act0 == 0) return 0;

        // Contiguous 1-column scalar CG fast path (3x less bandwidth & L2-resident when only 1 axis moves)
        auto run_col1 = [&](int ac, int it_start) -> int {
            std::vector<double> x1(static_cast<size_t>(n)), r1(static_cast<size_t>(n)),
                                z1(static_cast<size_t>(n)), p1(static_cast<size_t>(n)),
                                ap1(static_cast<size_t>(n));
            double* __restrict x1p = x1.data();
            double* __restrict r1p = r1.data();
            double* __restrict z1p = z1.data();
            double* __restrict p1p = p1.data();
            double* __restrict ap1p = ap1.data();
            for (int64_t i = 0; i < n; ++i) {
                const int64_t k = 3 * i + ac;
                x1p[i] = x_io[k];
                r1p[i] = R[k];
                z1p[i] = Z[k];
                p1p[i] = P[k];
            }
            double rzc = rz[ac];
            const double thr2c = thr2[ac];
            int done_it = max_iter;
            for (int it = it_start; it <= max_iter; ++it) {
                double pAp = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    double s = 0.0;
                    const int32_t j0 = indptr[i], j1 = indptr[i + 1];
                    for (int32_t p = j0; p < j1; ++p) {
                        s += data[p] * p1p[indices[p]];
                    }
                    ap1p[i] = s;
                    pAp += p1p[i] * s;
                }
                if (!(pAp > 1e-30)) { done_it = it - 1; break; }
                const double a = rzc / pAp;
                double rn = 0.0, rzn = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    x1p[i] += a * p1p[i];
                    const double rv = r1p[i] - a * ap1p[i];
                    r1p[i] = rv;
                    const double zv = inv_diag[i] * rv;
                    z1p[i] = zv;
                    rn += rv * rv;
                    rzn += rv * zv;
                }
                if (rn <= thr2c) { done_it = it; break; }
                const double beta = (rzc > 1e-30) ? (rzn / rzc) : 0.0;
                rzc = rzn;
                for (int64_t i = 0; i < n; ++i) {
                    p1p[i] = z1p[i] + beta * p1p[i];
                }
            }
            for (int64_t i = 0; i < n; ++i) {
                x_io[3 * i + ac] = x1p[i];
            }
            return done_it;
        };

        if (n_act0 == 1) {
            const int ac = (r2[0] > thr2[0]) ? 0 : ((r2[1] > thr2[1]) ? 1 : 2);
            return run_col1(ac, 1);
        }

        std::vector<double> AP(n3);
        double* __restrict Rp = R.data();
        double* __restrict Zp = Z.data();
        double* __restrict Pp = P.data();
        double* __restrict APp = AP.data();
        for (int it = 1; it <= max_iter; ++it) {
            double pAp0 = 0.0, pAp1 = 0.0, pAp2 = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                const int32_t p0 = indptr[i], p1 = indptr[i + 1];
                for (int32_t p = p0; p < p1; ++p) {
                    const double w = data[p];
                    const double* pj = Pp + 3 * static_cast<int64_t>(indices[p]);
                    s0 += w * pj[0]; s1 += w * pj[1]; s2 += w * pj[2];
                }
                const int64_t k = 3 * i;
                APp[k + 0] = s0; APp[k + 1] = s1; APp[k + 2] = s2;
                pAp0 += Pp[k + 0] * s0; pAp1 += Pp[k + 1] * s1; pAp2 += Pp[k + 2] * s2;
            }
            const double pAp[3] = {pAp0, pAp1, pAp2};
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            const bool act0 = (r2[0] > thr2[0]) && (pAp[0] > 1e-30);
            const bool act1 = (r2[1] > thr2[1]) && (pAp[1] > 1e-30);
            const bool act2 = (r2[2] > thr2[2]) && (pAp[2] > 1e-30);
            if (!(act0 || act1 || act2)) return it - 1;
            if (act0) a0 = rz[0] / pAp[0];
            if (act1) a1 = rz[1] / pAp[1];
            if (act2) a2 = rz[2] / pAp[2];

            double rn0 = 0.0, rn1 = 0.0, rn2 = 0.0;
            double rz0 = 0.0, rz1 = 0.0, rz2 = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t k = 3 * i;
                x_io[k + 0] += a0 * Pp[k + 0]; x_io[k + 1] += a1 * Pp[k + 1]; x_io[k + 2] += a2 * Pp[k + 2];
                const double rv0 = Rp[k + 0] - a0 * APp[k + 0];
                const double rv1 = Rp[k + 1] - a1 * APp[k + 1];
                const double rv2 = Rp[k + 2] - a2 * APp[k + 2];
                Rp[k + 0] = rv0; Rp[k + 1] = rv1; Rp[k + 2] = rv2;
                const double id = inv_diag[i];
                const double zv0 = id * rv0, zv1 = id * rv1, zv2 = id * rv2;
                Zp[k + 0] = zv0; Zp[k + 1] = zv1; Zp[k + 2] = zv2;
                rn0 += rv0 * rv0; rn1 += rv1 * rv1; rn2 += rv2 * rv2;
                rz0 += rv0 * zv0; rz1 += rv1 * zv1; rz2 += rv2 * zv2;
            }
            r2[0] = rn0; r2[1] = rn1; r2[2] = rn2;
            const int n_rem = (rn0 > thr2[0]) + (rn1 > thr2[1]) + (rn2 > thr2[2]);
            if (n_rem == 0) return it;
            const double b0 = (act0 && rz[0] > 1e-30) ? (rz0 / rz[0]) : 0.0;
            const double b1 = (act1 && rz[1] > 1e-30) ? (rz1 / rz[1]) : 0.0;
            const double b2 = (act2 && rz[2] > 1e-30) ? (rz2 / rz[2]) : 0.0;
            rz[0] = rz0; rz[1] = rz1; rz[2] = rz2;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t k = 3 * i;
                Pp[k + 0] = Zp[k + 0] + b0 * Pp[k + 0];
                Pp[k + 1] = Zp[k + 1] + b1 * Pp[k + 1];
                Pp[k + 2] = Zp[k + 2] + b2 * Pp[k + 2];
            }
            if (n_rem == 1 && it < max_iter) {
                const int ac = (rn0 > thr2[0]) ? 0 : ((rn1 > thr2[1]) ? 1 : 2);
                return run_col1(ac, it + 1);
            }
        }
        return max_iter;
    }

    std::vector<double> AP(n3);

    const int nt = pool().effective_threads();
    std::vector<double> t_dot(static_cast<size_t>(nt) * 3, 0.0);
    std::vector<double> t_r2(static_cast<size_t>(nt) * 3, 0.0);

    // Initial residual R = rhs - A @ x_io
    PcgSpmvArgs spmv_init{n, indptr, indices, data, x_io, AP.data(), nullptr};
    pool().run(nt, &pcg_spmv_dot_worker, &spmv_init);

    double b2[3] = {0.0, 0.0, 0.0};
    double r2[3] = {0.0, 0.0, 0.0};
    double rz[3] = {0.0, 0.0, 0.0};
    for (int64_t i = 0; i < n; ++i) {
        const int64_t k = 3 * i;
        const double id = inv_diag[i];
        for (int c = 0; c < 3; ++c) {
            const double bv = rhs[k + c];
            const double rv = bv - AP[k + c];
            const double zv = id * rv;
            R[k + c] = rv;
            Z[k + c] = zv;
            P[k + c] = zv;
            b2[c] += bv * bv;
            r2[c] += rv * rv;
            rz[c] += rv * zv;
        }
    }
    double thr2[3];
    for (int c = 0; c < 3; ++c) {
        const double t = std::max(tol * std::sqrt(b2[c]), 1e-13);
        thr2[c] = t * t;
    }
    if (r2[0] <= thr2[0] && r2[1] <= thr2[1] && r2[2] <= thr2[2]) return 0;

    PcgSpmvArgs spmv{n, indptr, indices, data, P.data(), AP.data(), t_dot.data()};
    PcgUpdateArgs upd{n, x_io, R.data(), P.data(), AP.data(), inv_diag, Z.data(), {0, 0, 0}, t_r2.data(), t_dot.data()};
    PcgPUpdateArgs pup{n, P.data(), Z.data(), {0, 0, 0}};

    for (int it = 1; it <= max_iter; ++it) {
        pool().run(nt, &pcg_spmv_dot_worker, &spmv);
        double pAp[3] = {0.0, 0.0, 0.0};
        for (int t = 0; t < nt; ++t) {
            pAp[0] += t_dot[3 * t + 0];
            pAp[1] += t_dot[3 * t + 1];
            pAp[2] += t_dot[3 * t + 2];
        }
        bool any_act = false;
        bool act[3];
        for (int c = 0; c < 3; ++c) {
            act[c] = (r2[c] > thr2[c]) && (pAp[c] > 1e-30);
            upd.alpha[c] = act[c] ? (rz[c] / pAp[c]) : 0.0;
            any_act |= act[c];
        }
        if (!any_act) return it - 1;

        pool().run(nt, &pcg_update_worker, &upd);
        double r2_new[3] = {0.0, 0.0, 0.0};
        double rz_new[3] = {0.0, 0.0, 0.0};
        for (int t = 0; t < nt; ++t) {
            for (int c = 0; c < 3; ++c) {
                r2_new[c] += t_r2[3 * t + c];
                rz_new[c] += t_dot[3 * t + c];
            }
        }
        r2[0] = r2_new[0]; r2[1] = r2_new[1]; r2[2] = r2_new[2];
        if (r2[0] <= thr2[0] && r2[1] <= thr2[1] && r2[2] <= thr2[2]) return it;

        for (int c = 0; c < 3; ++c) {
            pup.beta[c] = (act[c] && rz[c] > 1e-30) ? (rz_new[c] / rz[c]) : 0.0;
            rz[c] = rz_new[c];
        }
        pool().run(nt, &pcg_p_worker, &pup);
    }
    return max_iter;
    FM_CATCH(-1)
}

// SSOR-preconditioned 3-column CG on sorted-column SPD CSR matrix: M = (D + w*L) D^{-1} (D + w*U), SPD for all w in (0, 2)
FM_API int fm_pcg3_ssor_csr(
    int64_t n,
    const int32_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* inv_diag,
    const double* rhs,
    double* x_io,
    double tol,
    int max_iter,
    double omega
) {
    FM_TRY
    if (n <= 0) return 0;
    if (omega <= 0.0 || omega >= 2.0) omega = 1.0;

    std::vector<int32_t> diag_pos(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        int32_t p = indptr[i];
        const int32_t p1 = indptr[i + 1];
        while (p < p1 && indices[p] < static_cast<int32_t>(i)) ++p;
        if (p >= p1 || indices[p] != static_cast<int32_t>(i)) {
            return fm_pcg3_csr(n, indptr, indices, data, inv_diag, rhs, x_io, tol, max_iter);
        }
        diag_pos[static_cast<size_t>(i)] = p;
    }

    const size_t n3 = static_cast<size_t>(n) * 3;
    std::vector<double> R(n3), Z(n3), P(n3), AP(n3);
    double* __restrict Rp = R.data();
    double* __restrict Zp = Z.data();
    double* __restrict Pp = P.data();
    double* __restrict APp = AP.data();
    const int32_t* __restrict dp = diag_pos.data();

    auto apply_ssor = [&](const double* __restrict r_in, double* __restrict z_out) {
        for (int64_t i = 0; i < n; ++i) {
            const int64_t k = 3 * i;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            const int32_t p0 = indptr[i], pd = dp[i];
            for (int32_t p = p0; p < pd; ++p) {
                const double w = data[p];
                const double* zj = z_out + 3 * static_cast<int64_t>(indices[p]);
                s0 += w * zj[0]; s1 += w * zj[1]; s2 += w * zj[2];
            }
            const double id = inv_diag[i];
            z_out[k + 0] = id * (r_in[k + 0] - omega * s0);
            z_out[k + 1] = id * (r_in[k + 1] - omega * s1);
            z_out[k + 2] = id * (r_in[k + 2] - omega * s2);
        }
        for (int64_t i = n - 1; i >= 0; --i) {
            const int64_t k = 3 * i;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            const int32_t pd = dp[i], p1 = indptr[i + 1];
            for (int32_t p = pd + 1; p < p1; ++p) {
                const double w = data[p];
                const double* zj = z_out + 3 * static_cast<int64_t>(indices[p]);
                s0 += w * zj[0]; s1 += w * zj[1]; s2 += w * zj[2];
            }
            const double wid = omega * inv_diag[i];
            z_out[k + 0] -= wid * s0;
            z_out[k + 1] -= wid * s1;
            z_out[k + 2] -= wid * s2;
        }
    };

    double b2[3] = {0.0, 0.0, 0.0};
    double r2[3] = {0.0, 0.0, 0.0};
    for (int64_t i = 0; i < n; ++i) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        const int32_t p0 = indptr[i], p1 = indptr[i + 1];
        for (int32_t p = p0; p < p1; ++p) {
            const double w = data[p];
            const double* xj = x_io + 3 * static_cast<int64_t>(indices[p]);
            s0 += w * xj[0]; s1 += w * xj[1]; s2 += w * xj[2];
        }
        const int64_t k = 3 * i;
        const double rv0 = rhs[k + 0] - s0, rv1 = rhs[k + 1] - s1, rv2 = rhs[k + 2] - s2;
        Rp[k + 0] = rv0; Rp[k + 1] = rv1; Rp[k + 2] = rv2;
        b2[0] += rhs[k + 0] * rhs[k + 0]; b2[1] += rhs[k + 1] * rhs[k + 1]; b2[2] += rhs[k + 2] * rhs[k + 2];
        r2[0] += rv0 * rv0; r2[1] += rv1 * rv1; r2[2] += rv2 * rv2;
    }
    double thr2[3];
    for (int c = 0; c < 3; ++c) {
        const double t = std::max(tol * std::sqrt(b2[c]), 1e-13);
        thr2[c] = t * t;
    }
    if (r2[0] <= thr2[0] && r2[1] <= thr2[1] && r2[2] <= thr2[2]) return 0;

    apply_ssor(Rp, Zp);
    double rz[3] = {0.0, 0.0, 0.0};
    for (int64_t i = 0; i < n; ++i) {
        const int64_t k = 3 * i;
        Pp[k + 0] = Zp[k + 0]; Pp[k + 1] = Zp[k + 1]; Pp[k + 2] = Zp[k + 2];
        rz[0] += Rp[k + 0] * Zp[k + 0];
        rz[1] += Rp[k + 1] * Zp[k + 1];
        rz[2] += Rp[k + 2] * Zp[k + 2];
    }

    for (int it = 1; it <= max_iter; ++it) {
        double pAp0 = 0.0, pAp1 = 0.0, pAp2 = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            const int32_t p0 = indptr[i], p1 = indptr[i + 1];
            for (int32_t p = p0; p < p1; ++p) {
                const double w = data[p];
                const double* pj = Pp + 3 * static_cast<int64_t>(indices[p]);
                s0 += w * pj[0]; s1 += w * pj[1]; s2 += w * pj[2];
            }
            const int64_t k = 3 * i;
            APp[k + 0] = s0; APp[k + 1] = s1; APp[k + 2] = s2;
            pAp0 += Pp[k + 0] * s0; pAp1 += Pp[k + 1] * s1; pAp2 += Pp[k + 2] * s2;
        }
        const bool act0 = (r2[0] > thr2[0]) && (pAp0 > 1e-30);
        const bool act1 = (r2[1] > thr2[1]) && (pAp1 > 1e-30);
        const bool act2 = (r2[2] > thr2[2]) && (pAp2 > 1e-30);
        if (!(act0 || act1 || act2)) return it - 1;
        const double a0 = act0 ? (rz[0] / pAp0) : 0.0;
        const double a1 = act1 ? (rz[1] / pAp1) : 0.0;
        const double a2 = act2 ? (rz[2] / pAp2) : 0.0;

        double rn0 = 0.0, rn1 = 0.0, rn2 = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t k = 3 * i;
            x_io[k + 0] += a0 * Pp[k + 0]; x_io[k + 1] += a1 * Pp[k + 1]; x_io[k + 2] += a2 * Pp[k + 2];
            const double rv0 = Rp[k + 0] - a0 * APp[k + 0];
            const double rv1 = Rp[k + 1] - a1 * APp[k + 1];
            const double rv2 = Rp[k + 2] - a2 * APp[k + 2];
            Rp[k + 0] = rv0; Rp[k + 1] = rv1; Rp[k + 2] = rv2;
            rn0 += rv0 * rv0; rn1 += rv1 * rv1; rn2 += rv2 * rv2;
        }
        r2[0] = rn0; r2[1] = rn1; r2[2] = rn2;
        if (rn0 <= thr2[0] && rn1 <= thr2[1] && rn2 <= thr2[2]) return it;

        apply_ssor(Rp, Zp);
        double rz0 = 0.0, rz1 = 0.0, rz2 = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t k = 3 * i;
            rz0 += Rp[k + 0] * Zp[k + 0];
            rz1 += Rp[k + 1] * Zp[k + 1];
            rz2 += Rp[k + 2] * Zp[k + 2];
        }
        const double b0 = (act0 && rz[0] > 1e-30) ? (rz0 / rz[0]) : 0.0;
        const double b1 = (act1 && rz[1] > 1e-30) ? (rz1 / rz[1]) : 0.0;
        const double b2 = (act2 && rz[2] > 1e-30) ? (rz2 / rz[2]) : 0.0;
        rz[0] = rz0; rz[1] = rz1; rz[2] = rz2;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t k = 3 * i;
            Pp[k + 0] = Zp[k + 0] + b0 * Pp[k + 0];
            Pp[k + 1] = Zp[k + 1] + b1 * Pp[k + 1];
            Pp[k + 2] = Zp[k + 2] + b2 * Pp[k + 2];
        }
    }
    return max_iter;
    FM_CATCH(-1)
}

FM_API int64_t fm_build_lap3d_phase1(
    const double* X0,
    const int64_t* edge_pairs,
    int64_t ne,
    const int64_t* conn10,
    int64_t m,
    int64_t n4,
    const int32_t* free_id,
    const int32_t* bc_id,
    int64_t n_free,
    int64_t n_bc,
    int64_t* out_nnz_II,
    int64_t* out_nnz_IB,
    void** out_state
) {
    FM_TRY
    *out_state = nullptr;
    *out_nnz_II = 0;
    *out_nnz_IB = 0;
    if (n_free <= 0 || ne <= 0) return 0;

    // Count tet multiplicity per edge (mid-side node n4+e) in one linear pass
    std::vector<int32_t> mult(static_cast<size_t>(ne), 0);
    if (conn10 && m > 0) {
        for (int64_t i = 0; i < m; ++i) {
            const int64_t* c = conn10 + i * 10;
            for (int k = 4; k < 10; ++k) {
                const int64_t e = c[k] - n4;
                if (e >= 0 && e < ne) ++mult[static_cast<size_t>(e)];
            }
        }
    } else {
        std::fill(mult.begin(), mult.end(), 1);
    }

    auto* st = new Lap3dState();
    FmOwn own_(st);
    st->indptr_II.assign(static_cast<size_t>(n_free) + 1, 0);
    st->indptr_IB.assign(static_cast<size_t>(n_free) + 1, 0);
    st->inv_diag.assign(static_cast<size_t>(n_free), 0.0);

    // Every free node has 1 diagonal entry in L_II
    for (int64_t i = 0; i < n_free; ++i) st->indptr_II[static_cast<size_t>(i) + 1] = 1;

    // Pass 1: count off-diagonals and accumulate diagonal weights
    std::vector<double> e_w(static_cast<size_t>(ne), 0.0);
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t u = edge_pairs[2 * e];
        const int64_t v = edge_pairs[2 * e + 1];
        const int32_t fu = free_id[u];
        const int32_t fv = free_id[v];
        if (fu < 0 && fv < 0) continue;
        const double* pu = X0 + 3 * u;
        const double* pv = X0 + 3 * v;
        const double dx = pu[0] - pv[0], dy = pu[1] - pv[1], dz = pu[2] - pv[2];
        const double L = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-12);
        const double w = static_cast<double>(mult[static_cast<size_t>(e)]) / L;
        e_w[static_cast<size_t>(e)] = w;
        if (fu >= 0 && fv >= 0) {
            ++st->indptr_II[static_cast<size_t>(fu) + 1];
            ++st->indptr_II[static_cast<size_t>(fv) + 1];
            st->inv_diag[static_cast<size_t>(fu)] += w;
            st->inv_diag[static_cast<size_t>(fv)] += w;
        } else if (fu >= 0) {
            ++st->indptr_IB[static_cast<size_t>(fu) + 1];
            st->inv_diag[static_cast<size_t>(fu)] += w;
        } else {
            ++st->indptr_IB[static_cast<size_t>(fv) + 1];
            st->inv_diag[static_cast<size_t>(fv)] += w;
        }
    }

    for (int64_t i = 0; i < n_free; ++i) {
        st->indptr_II[static_cast<size_t>(i) + 1] += st->indptr_II[static_cast<size_t>(i)];
        st->indptr_IB[static_cast<size_t>(i) + 1] += st->indptr_IB[static_cast<size_t>(i)];
    }
    const int32_t nnz_II = st->indptr_II[static_cast<size_t>(n_free)];
    const int32_t nnz_IB = st->indptr_IB[static_cast<size_t>(n_free)];
    st->indices_II.resize(static_cast<size_t>(nnz_II));
    st->data_II.resize(static_cast<size_t>(nnz_II));
    st->indices_IB.resize(static_cast<size_t>(nnz_IB));
    st->data_IB.resize(static_cast<size_t>(nnz_IB));

    std::vector<int32_t> cur_II(st->indptr_II.begin(), st->indptr_II.begin() + static_cast<size_t>(n_free));
    std::vector<int32_t> cur_IB(st->indptr_IB.begin(), st->indptr_IB.begin() + static_cast<size_t>(n_free));
    for (int64_t i = 0; i < n_free; ++i) {
        const double d = std::max(st->inv_diag[static_cast<size_t>(i)], 1e-18);
        const int32_t p = cur_II[static_cast<size_t>(i)]++;
        st->indices_II[static_cast<size_t>(p)] = static_cast<int32_t>(i);
        st->data_II[static_cast<size_t>(p)] = d;
        st->inv_diag[static_cast<size_t>(i)] = 1.0 / d;
    }

    for (int64_t e = 0; e < ne; ++e) {
        const double w = e_w[static_cast<size_t>(e)];
        if (w == 0.0) continue;
        const int64_t u = edge_pairs[2 * e];
        const int64_t v = edge_pairs[2 * e + 1];
        const int32_t fu = free_id[u];
        const int32_t fv = free_id[v];
        if (fu >= 0 && fv >= 0) {
            int32_t pu = cur_II[static_cast<size_t>(fu)]++;
            st->indices_II[static_cast<size_t>(pu)] = fv;
            st->data_II[static_cast<size_t>(pu)] = -w;
            int32_t pv = cur_II[static_cast<size_t>(fv)]++;
            st->indices_II[static_cast<size_t>(pv)] = fu;
            st->data_II[static_cast<size_t>(pv)] = -w;
        } else if (fu >= 0) {
            int32_t pu = cur_IB[static_cast<size_t>(fu)]++;
            st->indices_IB[static_cast<size_t>(pu)] = bc_id[v];
            st->data_IB[static_cast<size_t>(pu)] = -w;
        } else {
            int32_t pv = cur_IB[static_cast<size_t>(fv)]++;
            st->indices_IB[static_cast<size_t>(pv)] = bc_id[u];
            st->data_IB[static_cast<size_t>(pv)] = -w;
        }
    }

    *out_nnz_II = nnz_II;
    *out_nnz_IB = nnz_IB;
    *out_state = own_.release();
    return 1;
    FM_CATCH(-1)
}

FM_API void fm_build_lap3d_phase2(
    void* state_ptr,
    int32_t* indptr_II,
    int32_t* indices_II,
    double* data_II,
    int32_t* indptr_IB,
    int32_t* indices_IB,
    double* data_IB,
    double* inv_diag
) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<Lap3dState*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    std::memcpy(indptr_II, st->indptr_II.data(), st->indptr_II.size() * sizeof(int32_t));
    if (!st->indices_II.empty()) {
        std::memcpy(indices_II, st->indices_II.data(), st->indices_II.size() * sizeof(int32_t));
        std::memcpy(data_II, st->data_II.data(), st->data_II.size() * sizeof(double));
    }
    std::memcpy(indptr_IB, st->indptr_IB.data(), st->indptr_IB.size() * sizeof(int32_t));
    if (!st->indices_IB.empty()) {
        std::memcpy(indices_IB, st->indices_IB.data(), st->indices_IB.size() * sizeof(int32_t));
        std::memcpy(data_IB, st->data_IB.data(), st->data_IB.size() * sizeof(double));
    }
    std::memcpy(inv_diag, st->inv_diag.data(), st->inv_diag.size() * sizeof(double));
    FM_CATCH()
}

FM_API int64_t fm_boundary_faces_c10_phase1(
    const int64_t* conn10,
    int64_t m,
    void** out_state
) {
    FM_TRY
    *out_state = nullptr;
    if (m <= 0) return 0;
    int64_t max_id = 0;
    for (int64_t i = 0; i < m; ++i) {
        const int64_t* c = conn10 + i * 10;
        if (c[0] > max_id) max_id = c[0];
        if (c[1] > max_id) max_id = c[1];
        if (c[2] > max_id) max_id = c[2];
        if (c[3] > max_id) max_id = c[3];
    }
    return bf_extract(conn10, m, max_id + 1, nullptr, &bf10_count_worker, &bf10_scatter_worker, out_state);
    FM_CATCH(-1)
}

FM_API int64_t fm_boundary_faces_c10_mask_phase1(
    const int64_t* conn10,
    int64_t m,
    const uint8_t* surf_mask,
    int64_t mask_len,
    void** out_state
) {
    FM_TRY
    if (!surf_mask || mask_len <= 0) {
        return fm_boundary_faces_c10_phase1(conn10, m, out_state);
    }
    *out_state = nullptr;
    if (m <= 0) return 0;
    return bf_extract(conn10, m, mask_len, surf_mask, &bf10_count_mask_worker, &bf10_scatter_mask_worker, out_state);
    FM_CATCH(-1)
}

FM_API void fm_boundary_faces_c10_phase2(
    void* state_ptr,
    const int64_t* conn10,
    int64_t* bf_el,
    int64_t* bf_k,
    int64_t* bf_c3,
    int64_t* bf_m3,
    uint8_t* bnd_mask
) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<BfState*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    Bf10FillArgs fa{st, conn10, bf_el, bf_k, bf_c3, bf_m3, bnd_mask};
    pool().run(st->B, &bf10_fill_worker, &fa);
    FM_CATCH()
}

FM_API void fm_copy_gmsh_to_ccx(
    const int64_t* src,
    int64_t* dst,
    int64_t m
) {
    FM_TRY
    if (m <= 0) return;
    const int nt = (m >= 8192) ? pool().effective_threads() : 1;
    CopyCcxArgs args{src, dst, m};
    pool().run(nt, &copy_ccx_worker, &args);
    FM_CATCH()
}

FM_API void fm_bisect_tet4_phase1(
    const int64_t* c4,
    int64_t m,
    int64_t n4,
    const int64_t* tri_c3,
    const int32_t* tri_fid,
    int64_t nt_in,
    const int64_t* mark_u,
    const int64_t* mark_v,
    const int32_t* mark_rank,
    int64_t n_mark,
    int64_t* out_m,
    int64_t* out_nt,
    void** out_state
) {
    FM_TRY
    *out_state = nullptr;
    *out_m = 0;
    *out_nt = 0;
    if (m <= 0 || n_mark <= 0) return;

    size_t cap = 16;
    const size_t target = static_cast<size_t>(n_mark) * 2 + 1;
    while (cap < target) cap <<= 1;
    const size_t mask = cap - 1;
    std::vector<MarkSlot> tab(cap, {0, 0, 0});
    for (int64_t k = 0; k < n_mark; ++k) {
        int64_t a = mark_u[k], b = mark_v[k];
        if (a > b) std::swap(a, b);
        const uint64_t key = ((static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b)) + 1ULL;
        size_t pos = static_cast<size_t>(splitmix64(key)) & mask;
        while (tab[pos].key != 0) pos = (pos + 1) & mask;
        tab[pos] = {key, n4 + k, mark_rank[k]};
    }

    auto* st = new BisectState();

    FmOwn own_(st);
    st->c4_out.reserve(static_cast<size_t>(m) * 8);
    st->tri_out.reserve(static_cast<size_t>(nt_in) * 6);
    st->tri_fid_out.reserve(static_cast<size_t>(nt_in) * 2);
    st->new_v_f1.assign(static_cast<size_t>(n_mark), 0);
    st->new_v_f2.assign(static_cast<size_t>(n_mark), 0);

    // 1. Conformal priority-edge bisection of all tets
    int64_t stk[64][4];
    for (int64_t e = 0; e < m; ++e) {
        int top = 1;
        stk[0][0] = c4[4 * e + 0]; stk[0][1] = c4[4 * e + 1];
        stk[0][2] = c4[4 * e + 2]; stk[0][3] = c4[4 * e + 3];
        while (top > 0) {
            --top;
            int64_t v[4] = {stk[top][0], stk[top][1], stk[top][2], stk[top][3]};
            int best_k = -1;
            int32_t best_rank = -1;
            int64_t best_mid = -1;
            for (int k = 0; k < 6; ++k) {
                const int64_t va = v[TET_EDGES[k][0]], vb = v[TET_EDGES[k][1]];
                if (va >= n4 || vb >= n4) continue;
                int64_t mid; int32_t rk;
                if (mark_lookup(tab, mask, va, vb, mid, rk) && rk > best_rank) {
                    best_rank = rk;
                    best_mid = mid;
                    best_k = k;
                }
            }
            if (best_k < 0) {
                st->c4_out.push_back(v[0]); st->c4_out.push_back(v[1]);
                st->c4_out.push_back(v[2]); st->c4_out.push_back(v[3]);
            } else {
                const int ia = TET_EDGES[best_k][0], ib = TET_EDGES[best_k][1];
                // Sub-tet 1: replace vb with best_mid (preserves positive volume)
                stk[top][0] = v[0]; stk[top][1] = v[1]; stk[top][2] = v[2]; stk[top][3] = v[3];
                stk[top][ib] = best_mid;
                ++top;
                // Sub-tet 2: replace va with best_mid (preserves positive volume)
                stk[top][0] = v[0]; stk[top][1] = v[1]; stk[top][2] = v[2]; stk[top][3] = v[3];
                stk[top][ia] = best_mid;
                ++top;
            }
        }
    }

    // 2. Identical conformal priority-edge bisection of all boundary triangles
    static constexpr int TE3[3][2] = {{0, 1}, {1, 2}, {2, 0}};
    int64_t tstk[32][3];
    for (int64_t ti = 0; ti < nt_in; ++ti) {
        const int32_t fid = tri_fid[ti];
        int top = 1;
        tstk[0][0] = tri_c3[3 * ti + 0]; tstk[0][1] = tri_c3[3 * ti + 1]; tstk[0][2] = tri_c3[3 * ti + 2];
        while (top > 0) {
            --top;
            int64_t v[3] = {tstk[top][0], tstk[top][1], tstk[top][2]};
            int best_k = -1;
            int32_t best_rank = -1;
            int64_t best_mid = -1;
            for (int k = 0; k < 3; ++k) {
                const int64_t va = v[TE3[k][0]], vb = v[TE3[k][1]];
                if (va >= n4 || vb >= n4) continue;
                int64_t mid; int32_t rk;
                if (mark_lookup(tab, mask, va, vb, mid, rk) && rk > best_rank) {
                    best_rank = rk;
                    best_mid = mid;
                    best_k = k;
                }
            }
            if (best_k < 0) {
                st->tri_out.push_back(v[0]); st->tri_out.push_back(v[1]); st->tri_out.push_back(v[2]);
                st->tri_fid_out.push_back(fid);
            } else {
                const size_t mk = static_cast<size_t>(best_mid - n4);
                if (fid > 0) {
                    if (st->new_v_f1[mk] == 0) st->new_v_f1[mk] = fid;
                    else if (st->new_v_f1[mk] != fid && st->new_v_f2[mk] == 0) st->new_v_f2[mk] = fid;
                }
                const int ia = TE3[best_k][0], ib = TE3[best_k][1];
                tstk[top][0] = v[0]; tstk[top][1] = v[1]; tstk[top][2] = v[2];
                tstk[top][ib] = best_mid;
                ++top;
                tstk[top][0] = v[0]; tstk[top][1] = v[1]; tstk[top][2] = v[2];
                tstk[top][ia] = best_mid;
                ++top;
            }
        }
    }

    *out_m = static_cast<int64_t>(st->c4_out.size() / 4);
    *out_nt = static_cast<int64_t>(st->tri_fid_out.size());
    *out_state = own_.release();
    FM_CATCH()
}

FM_API void fm_bisect_tet4_phase2(
    void* state_ptr,
    int64_t* c4_out,
    int64_t* tri_out,
    int32_t* tri_fid_out,
    int32_t* new_v_f1,
    int32_t* new_v_f2
) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<BisectState*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    if (!st->c4_out.empty())
        std::memcpy(c4_out, st->c4_out.data(), st->c4_out.size() * sizeof(int64_t));
    if (!st->tri_out.empty()) {
        std::memcpy(tri_out, st->tri_out.data(), st->tri_out.size() * sizeof(int64_t));
        std::memcpy(tri_fid_out, st->tri_fid_out.data(), st->tri_fid_out.size() * sizeof(int32_t));
    }
    if (!st->new_v_f1.empty()) {
        std::memcpy(new_v_f1, st->new_v_f1.data(), st->new_v_f1.size() * sizeof(int32_t));
        std::memcpy(new_v_f2, st->new_v_f2.data(), st->new_v_f2.size() * sizeof(int32_t));
    }
    FM_CATCH()
}

// ---------------------------------------------------------------------------
// 11. Fast C++ 2D Face Laplacian CSR builder (exact match to move_fast)
// ---------------------------------------------------------------------------
namespace {

struct Lap2dState : FmState {
    std::vector<int32_t> indptr_ff;
    std::vector<int32_t> indices_ff;
    std::vector<double> data_ff;
    std::vector<int32_t> indptr_fb;
    std::vector<int32_t> indices_fb;
    std::vector<double> data_fb;
    std::vector<double> inv_diag;
};

struct ColVal {
    int32_t c;
    double v;
};

inline double tet_q_4pts(
    const double* p0, const double* p1, const double* p2, const double* p3
) {
    const double e01x = p1[0] - p0[0], e01y = p1[1] - p0[1], e01z = p1[2] - p0[2];
    const double e02x = p2[0] - p0[0], e02y = p2[1] - p0[1], e02z = p2[2] - p0[2];
    const double e03x = p3[0] - p0[0], e03y = p3[1] - p0[1], e03z = p3[2] - p0[2];
    const double e12x = p2[0] - p1[0], e12y = p2[1] - p1[1], e12z = p2[2] - p1[2];
    const double e13x = p3[0] - p1[0], e13y = p3[1] - p1[1], e13z = p3[2] - p1[2];
    const double e23x = p3[0] - p2[0], e23y = p3[1] - p2[1], e23z = p3[2] - p2[2];
    const double cx = e01y * e02z - e01z * e02y;
    const double cy = e01z * e02x - e01x * e02z;
    const double cz = e01x * e02y - e01y * e02x;
    const double vol6 = cx * e03x + cy * e03y + cz * e03z;
    const double sl6 = (e01x * e01x + e01y * e01y + e01z * e01z) +
                       (e02x * e02x + e02y * e02y + e02z * e02z) +
                       (e03x * e03x + e03y * e03y + e03z * e03z) +
                       (e12x * e12x + e12y * e12y + e12z * e12z) +
                       (e13x * e13x + e13y * e13y + e13z * e13z) +
                       (e23x * e23x + e23y * e23y + e23z * e23z);
    const double s = std::sqrt(sl6 * (1.0 / 6.0));
    const double den = s * s * s;
    return (den > 1e-300) ? ((SQRT2 * vol6) / den) : 0.0;
}

}  // namespace

FM_API void fm_build_lap2d_phase1(
    const double* X0,
    const int64_t* tris,
    int64_t nt,
    const int32_t* int_nodes,
    int64_t n_int,
    const int32_t* bnd_nodes,
    int64_t n_bnd,
    int32_t* work_id,
    int64_t* out_nnz_ff,
    int64_t* out_nnz_fb,
    void** out_state
) {
    FM_TRY
    *out_state = nullptr;
    *out_nnz_ff = 0;
    *out_nnz_fb = 0;
    if (n_int <= 0 || nt <= 0) return;

    for (int64_t i = 0; i < n_int; ++i) work_id[int_nodes[i]] = static_cast<int32_t>(i);
    for (int64_t j = 0; j < n_bnd; ++j) work_id[bnd_nodes[j]] = -static_cast<int32_t>(j + 2);

    std::vector<int32_t> off_ff(static_cast<size_t>(n_int) + 1, 0);
    std::vector<int32_t> off_fb(static_cast<size_t>(n_int) + 1, 0);
    std::vector<double> diag(static_cast<size_t>(n_int), 0.0);
    for (int64_t i = 0; i < n_int; ++i) off_ff[static_cast<size_t>(i) + 1] = 1;

    static constexpr int TE[3][2] = {{0, 1}, {1, 2}, {2, 0}};
    for (int64_t t = 0; t < nt; ++t) {
        const int64_t* tr = tris + 3 * t;
        for (int e = 0; e < 3; ++e) {
            const int64_t u = tr[TE[e][0]], v = tr[TE[e][1]];
            const int32_t iu = work_id[u], iv = work_id[v];
            if (iu < 0 && iv < 0) continue;
            const double* pu = X0 + 3 * u;
            const double* pv = X0 + 3 * v;
            const double dx = pu[0] - pv[0], dy = pu[1] - pv[1], dz = pu[2] - pv[2];
            const double w = 1.0 / std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-12);
            if (iu >= 0 && iv >= 0) {
                diag[static_cast<size_t>(iu)] += w;
                diag[static_cast<size_t>(iv)] += w;
                ++off_ff[static_cast<size_t>(iu) + 1];
                ++off_ff[static_cast<size_t>(iv) + 1];
            } else if (iu >= 0) {
                diag[static_cast<size_t>(iu)] += w;
                if (iv <= -2) ++off_fb[static_cast<size_t>(iu) + 1];
            } else {
                diag[static_cast<size_t>(iv)] += w;
                if (iu <= -2) ++off_fb[static_cast<size_t>(iv) + 1];
            }
        }
    }

    for (int64_t i = 0; i < n_int; ++i) {
        off_ff[static_cast<size_t>(i) + 1] += off_ff[static_cast<size_t>(i)];
        off_fb[static_cast<size_t>(i) + 1] += off_fb[static_cast<size_t>(i)];
    }

    std::vector<ColVal> raw_ff(static_cast<size_t>(off_ff[static_cast<size_t>(n_int)]));
    std::vector<ColVal> raw_fb(static_cast<size_t>(off_fb[static_cast<size_t>(n_int)]));
    std::vector<int32_t> cur_ff(off_ff.begin(), off_ff.begin() + static_cast<size_t>(n_int));
    std::vector<int32_t> cur_fb(off_fb.begin(), off_fb.begin() + static_cast<size_t>(n_int));

    for (int64_t i = 0; i < n_int; ++i) {
        const double d = std::max(diag[static_cast<size_t>(i)], 1e-18);
        raw_ff[static_cast<size_t>(cur_ff[static_cast<size_t>(i)]++)] = {static_cast<int32_t>(i), d};
    }

    for (int64_t t = 0; t < nt; ++t) {
        const int64_t* tr = tris + 3 * t;
        for (int e = 0; e < 3; ++e) {
            const int64_t u = tr[TE[e][0]], v = tr[TE[e][1]];
            const int32_t iu = work_id[u], iv = work_id[v];
            if (iu < 0 && iv < 0) continue;
            const double* pu = X0 + 3 * u;
            const double* pv = X0 + 3 * v;
            const double dx = pu[0] - pv[0], dy = pu[1] - pv[1], dz = pu[2] - pv[2];
            const double w = 1.0 / std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-12);
            if (iu >= 0 && iv >= 0) {
                raw_ff[static_cast<size_t>(cur_ff[static_cast<size_t>(iu)]++)] = {iv, -w};
                raw_ff[static_cast<size_t>(cur_ff[static_cast<size_t>(iv)]++)] = {iu, -w};
            } else if (iu >= 0 && iv <= -2) {
                raw_fb[static_cast<size_t>(cur_fb[static_cast<size_t>(iu)]++)] = {-iv - 2, -w};
            } else if (iv >= 0 && iu <= -2) {
                raw_fb[static_cast<size_t>(cur_fb[static_cast<size_t>(iv)]++)] = {-iu - 2, -w};
            }
        }
    }

    for (int64_t i = 0; i < n_int; ++i) work_id[int_nodes[i]] = -1;
    for (int64_t j = 0; j < n_bnd; ++j) work_id[bnd_nodes[j]] = -1;

    auto* st = new Lap2dState();
    FmOwn own_(st);
    st->indptr_ff.resize(static_cast<size_t>(n_int) + 1);
    st->indptr_fb.resize(static_cast<size_t>(n_int) + 1);
    st->indices_ff.reserve(raw_ff.size());
    st->data_ff.reserve(raw_ff.size());
    st->indices_fb.reserve(raw_fb.size());
    st->data_fb.reserve(raw_fb.size());
    st->inv_diag.resize(static_cast<size_t>(n_int));

    // One row: sorted by column, doubles summed
    auto put_row = [](ColVal* it, ColVal* end, std::vector<int32_t>& indices, std::vector<double>& data) {
        std::sort(it, end, [](const ColVal& a, const ColVal& b) { return a.c < b.c; });
        while (it != end) {
            int32_t c = it->c;
            double s = it->v;
            ++it;
            while (it != end && it->c == c) { s += it->v; ++it; }
            indices.push_back(c);
            data.push_back(s);
        }
    };
    for (int64_t i = 0; i < n_int; ++i) {
        const size_t r = static_cast<size_t>(i);
        st->inv_diag[r] = 1.0 / std::max(diag[r], 1e-18);
        st->indptr_ff[r] = static_cast<int32_t>(st->indices_ff.size());
        put_row(raw_ff.data() + off_ff[r], raw_ff.data() + off_ff[r + 1], st->indices_ff, st->data_ff);
        st->indptr_fb[r] = static_cast<int32_t>(st->indices_fb.size());
        put_row(raw_fb.data() + off_fb[r], raw_fb.data() + off_fb[r + 1], st->indices_fb, st->data_fb);
    }
    st->indptr_ff[static_cast<size_t>(n_int)] = static_cast<int32_t>(st->indices_ff.size());
    st->indptr_fb[static_cast<size_t>(n_int)] = static_cast<int32_t>(st->indices_fb.size());

    *out_nnz_ff = static_cast<int64_t>(st->indices_ff.size());
    *out_nnz_fb = static_cast<int64_t>(st->indices_fb.size());
    *out_state = own_.release();
    FM_CATCH()
}

FM_API void fm_build_lap2d_phase2(
    void* state_ptr,
    int32_t* indptr_ff,
    int32_t* indices_ff,
    double* data_ff,
    int32_t* indptr_fb,
    int32_t* indices_fb,
    double* data_fb,
    double* inv_diag
) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<Lap2dState*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    std::memcpy(indptr_ff, st->indptr_ff.data(), st->indptr_ff.size() * sizeof(int32_t));
    if (!st->indices_ff.empty()) {
        std::memcpy(indices_ff, st->indices_ff.data(), st->indices_ff.size() * sizeof(int32_t));
        std::memcpy(data_ff, st->data_ff.data(), st->data_ff.size() * sizeof(double));
    }
    std::memcpy(indptr_fb, st->indptr_fb.data(), st->indptr_fb.size() * sizeof(int32_t));
    if (!st->indices_fb.empty()) {
        std::memcpy(indices_fb, st->indices_fb.data(), st->indices_fb.size() * sizeof(int32_t));
        std::memcpy(data_fb, st->data_fb.data(), st->data_fb.size() * sizeof(double));
    }
    std::memcpy(inv_diag, st->inv_diag.data(), st->inv_diag.size() * sizeof(double));
    FM_CATCH()
}

// ---------------------------------------------------------------------------
// 12. Fast C++ interior corner quality repair (exact match to move_fast)
// ---------------------------------------------------------------------------
FM_API int fm_repair_corners(
    double* X,
    const int64_t* conn,
    int64_t stride,
    double* qual,
    const uint8_t* free_mask,
    int64_t n4,
    int64_t m,
    double lim,
    int max_sweeps
) {
    FM_TRY
    std::vector<int64_t> bad;
    bad.reserve(256);
    for (int64_t e = 0; e < m; ++e) {
        if (qual[e] < lim) {
            bad.push_back(e);
            if (bad.size() > 4000) return 0;
        }
    }
    if (bad.empty()) return 0;

    // O(4m) counting-sort node-to-tet CSR for corners [0..n4)
    std::vector<int32_t> ptr(static_cast<size_t>(n4) + 1, 0);
    for (int64_t e = 0; e < m; ++e) {
        const int64_t* c = conn + e * stride;
        ++ptr[static_cast<size_t>(c[0]) + 1];
        ++ptr[static_cast<size_t>(c[1]) + 1];
        ++ptr[static_cast<size_t>(c[2]) + 1];
        ++ptr[static_cast<size_t>(c[3]) + 1];
    }
    for (int64_t i = 0; i < n4; ++i) ptr[static_cast<size_t>(i) + 1] += ptr[static_cast<size_t>(i)];
    std::vector<int32_t> tets(static_cast<size_t>(ptr[static_cast<size_t>(n4)]));
    std::vector<int32_t> cur(ptr.begin(), ptr.begin() + static_cast<size_t>(n4));
    for (int64_t e = 0; e < m; ++e) {
        const int64_t* c = conn + e * stride;
        const int32_t e32 = static_cast<int32_t>(e);
        tets[static_cast<size_t>(cur[static_cast<size_t>(c[0])]++)] = e32;
        tets[static_cast<size_t>(cur[static_cast<size_t>(c[1])]++)] = e32;
        tets[static_cast<size_t>(cur[static_cast<size_t>(c[2])]++)] = e32;
        tets[static_cast<size_t>(cur[static_cast<size_t>(c[3])]++)] = e32;
    }

    std::vector<uint8_t> seen(static_cast<size_t>(n4), 0);
    std::vector<int64_t> nodes;
    nodes.reserve(1024);
    std::vector<int64_t> neigh;
    neigh.reserve(64);
    bool changed = false;

    for (int sw = 0; sw < max_sweeps; ++sw) {
        nodes.clear();
        for (int64_t e : bad) {
            const int64_t* c = conn + e * stride;
            for (int k = 0; k < 4; ++k) {
                const int64_t v = c[k];
                if (v < n4 && free_mask[v] && !seen[static_cast<size_t>(v)]) {
                    seen[static_cast<size_t>(v)] = 1;
                    nodes.push_back(v);
                }
            }
        }
        for (int64_t v : nodes) seen[static_cast<size_t>(v)] = 0;
        if (nodes.empty()) break;
        std::sort(nodes.begin(), nodes.end());

        bool moved = false;
        for (int64_t nd : nodes) {
            const int32_t p0 = ptr[static_cast<size_t>(nd)];
            const int32_t p1 = ptr[static_cast<size_t>(nd) + 1];
            if (p0 == p1) continue;

            double q_cur = 1e30;
            int32_t worst_t = -1;
            for (int32_t pi = p0; pi < p1; ++pi) {
                const int32_t te = tets[static_cast<size_t>(pi)];
                if (qual[te] < q_cur) {
                    q_cur = qual[te];
                    worst_t = te;
                }
            }
            if (q_cur >= lim * 1.5 || worst_t < 0) continue;

            const double x0[3] = {X[3 * nd], X[3 * nd + 1], X[3 * nd + 2]};
            neigh.clear();
            for (int32_t pi = p0; pi < p1; ++pi) {
                const int64_t* c = conn + static_cast<int64_t>(tets[static_cast<size_t>(pi)]) * stride;
                for (int k = 0; k < 4; ++k) {
                    if (c[k] != nd) neigh.push_back(c[k]);
                }
            }
            std::sort(neigh.begin(), neigh.end());
            neigh.erase(std::unique(neigh.begin(), neigh.end()), neigh.end());
            if (neigh.empty()) continue;

            double cen[3] = {0.0, 0.0, 0.0};
            for (int64_t nb : neigh) {
                cen[0] += X[3 * nb]; cen[1] += X[3 * nb + 1]; cen[2] += X[3 * nb + 2];
            }
            const double inv_nb = 1.0 / static_cast<double>(neigh.size());
            cen[0] *= inv_nb; cen[1] *= inv_nb; cen[2] *= inv_nb;

            // Opposite face of worst tet
            const int64_t* cw = conn + static_cast<int64_t>(worst_t) * stride;
            const double* op[3];
            int oi = 0;
            double pm[3] = {0.0, 0.0, 0.0};
            for (int k = 0; k < 4; ++k) {
                const double* pk = X + 3 * cw[k];
                pm[0] += pk[0]; pm[1] += pk[1]; pm[2] += pk[2];
                if (cw[k] != nd && oi < 3) op[oi++] = pk;
            }
            pm[0] *= 0.25; pm[1] *= 0.25; pm[2] *= 0.25;
            double s2 = 0.0;
            for (int k = 0; k < 4; ++k) {
                const double* pk = X + 3 * cw[k];
                const double dx = pk[0] - pm[0], dy = pk[1] - pm[1], dz = pk[2] - pm[2];
                s2 += dx * dx + dy * dy + dz * dz;
            }
            const double ln = std::sqrt(s2 * 0.5);

            double cands[7][3];
            int n_cands = 0;
            static constexpr double A_STEP[3] = {1.0, 0.5, 0.25};
            for (int s = 0; s < 3; ++s) {
                cands[n_cands][0] = x0[0] + A_STEP[s] * (cen[0] - x0[0]);
                cands[n_cands][1] = x0[1] + A_STEP[s] * (cen[1] - x0[1]);
                cands[n_cands][2] = x0[2] + A_STEP[s] * (cen[2] - x0[2]);
                ++n_cands;
            }
            if (oi == 3) {
                const double u0 = op[1][0] - op[0][0], u1 = op[1][1] - op[0][1], u2 = op[1][2] - op[0][2];
                const double v0 = op[2][0] - op[0][0], v1 = op[2][1] - op[0][1], v2 = op[2][2] - op[0][2];
                double nx = u1 * v2 - u2 * v1, ny = u2 * v0 - u0 * v2, nz = u0 * v1 - u1 * v0;
                const double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (nl > 0.0) {
                    const double dot = (x0[0] - op[0][0]) * nx + (x0[1] - op[0][1]) * ny + (x0[2] - op[0][2]) * nz;
                    const double sc = (dot >= 0.0 ? 1.0 : -1.0) / nl;
                    nx *= sc; ny *= sc; nz *= sc;
                    static constexpr double B_STEP[3] = {0.4, 0.2, 0.1};
                    for (int s = 0; s < 3; ++s) {
                        cands[n_cands][0] = x0[0] + B_STEP[s] * ln * nx;
                        cands[n_cands][1] = x0[1] + B_STEP[s] * ln * ny;
                        cands[n_cands][2] = x0[2] + B_STEP[s] * ln * nz;
                        ++n_cands;
                    }
                    cands[n_cands][0] = x0[0] + 0.5 * (cen[0] - x0[0]) + 0.2 * ln * nx;
                    cands[n_cands][1] = x0[1] + 0.5 * (cen[1] - x0[1]) + 0.2 * ln * ny;
                    cands[n_cands][2] = x0[2] + 0.5 * (cen[2] - x0[2]) + 0.2 * ln * nz;
                    ++n_cands;
                }
            }

            double best_q = q_cur;
            int best_ci = -1;
            for (int ci = 0; ci < n_cands; ++ci) {
                const double* xc = cands[ci];
                double qm = 1e30;
                for (int32_t pi = p0; pi < p1; ++pi) {
                    const int64_t* c = conn + static_cast<int64_t>(tets[static_cast<size_t>(pi)]) * stride;
                    const double* q0 = (c[0] == nd) ? xc : (X + 3 * c[0]);
                    const double* q1 = (c[1] == nd) ? xc : (X + 3 * c[1]);
                    const double* q2 = (c[2] == nd) ? xc : (X + 3 * c[2]);
                    const double* q3 = (c[3] == nd) ? xc : (X + 3 * c[3]);
                    const double qt = tet_q_4pts(q0, q1, q2, q3);
                    if (qt < qm) qm = qt;
                    if (qm <= best_q + 1e-4) break;
                }
                if (qm > best_q + 1e-4) {
                    best_q = qm;
                    best_ci = ci;
                }
            }

            if (best_ci >= 0) {
                X[3 * nd] = cands[best_ci][0];
                X[3 * nd + 1] = cands[best_ci][1];
                X[3 * nd + 2] = cands[best_ci][2];
                for (int32_t pi = p0; pi < p1; ++pi) {
                    const int32_t te = tets[static_cast<size_t>(pi)];
                    const int64_t* c = conn + static_cast<int64_t>(te) * stride;
                    qual[te] = tet_q_4pts(X + 3 * c[0], X + 3 * c[1], X + 3 * c[2], X + 3 * c[3]);
                }
                moved = true;
            }
        }
        if (!moved) break;
        changed = true;
        bad.clear();
        for (int64_t e = 0; e < m; ++e) {
            if (qual[e] < lim) bad.push_back(e);
        }
        if (bad.empty()) break;
    }
    return changed ? 1 : 0;
    FM_CATCH(-1)
}

// ---------------------------------------------------------------------------
// 14. Parallel element-incidence bincount over (m, 10) connectivity
// ---------------------------------------------------------------------------
FM_API void fm_bincount_conn(
    const int64_t* conn10,
    int64_t m,
    int64_t n_nodes,
    int64_t* out_cnt
) {
    FM_TRY
    if (n_nodes <= 0) return;
    if (m <= 0) {
        std::memset(out_cnt, 0, static_cast<size_t>(n_nodes) * sizeof(int64_t));
        return;
    }
    const int nt = (m >= 8192) ? pool().effective_threads() : 1;
    if (nt <= 1) {
        std::memset(out_cnt, 0, static_cast<size_t>(n_nodes) * sizeof(int64_t));
        const int64_t tot = m * 10;
        for (int64_t i = 0; i < tot; ++i) {
            const int64_t nd = conn10[i];
            if (static_cast<uint64_t>(nd) < static_cast<uint64_t>(n_nodes)) ++out_cnt[nd];
        }
        return;
    }

    // Use uint16_t thread-local histograms (fits L2 cache); fall back to uint32_t if any bucket saturates
    std::vector<uint16_t> loc16(static_cast<size_t>(nt) * static_cast<size_t>(n_nodes), 0);
    std::atomic<int> overflow{0};
    struct Bc16Args {
        const int64_t* c;
        int64_t m, n;
        uint16_t* loc;
        std::atomic<int>* ov;
    };
    auto w16 = [](void* raw_p, int tid, int n_t) {
        auto* a = static_cast<Bc16Args*>(raw_p);
        const int64_t lo = ((a->m * tid) / n_t) * 10;
        const int64_t hi = ((a->m * (tid + 1)) / n_t) * 10;
        uint16_t* dst = a->loc + static_cast<size_t>(tid) * static_cast<size_t>(a->n);
        const uint64_t un = static_cast<uint64_t>(a->n);
        const int64_t* __restrict c = a->c;
        for (int64_t i = lo; i < hi; ++i) {
            const int64_t nd = c[i];
            if (static_cast<uint64_t>(nd) < un) {
                uint16_t v = dst[nd];
                if (v == 65535u) { a->ov->store(1, std::memory_order_relaxed); return; }
                dst[nd] = static_cast<uint16_t>(v + 1u);
            }
        }
    };
    Bc16Args a16{conn10, m, n_nodes, loc16.data(), &overflow};
    pool().run(nt, w16, &a16);

    if (!overflow.load(std::memory_order_relaxed)) {
        struct Red16Args { const uint16_t* loc; int64_t n; int nt; int64_t* out; };
        auto r16 = [](void* raw_p, int tid, int n_t) {
            auto* a = static_cast<Red16Args*>(raw_p);
            const int64_t lo = (a->n * tid) / n_t;
            const int64_t hi = (a->n * (tid + 1)) / n_t;
            for (int64_t i = lo; i < hi; ++i) a->out[i] = a->loc[i];
            for (int t = 1; t < a->nt; ++t) {
                const uint16_t* src = a->loc + static_cast<size_t>(t) * static_cast<size_t>(a->n);
                for (int64_t i = lo; i < hi; ++i) a->out[i] += src[i];
            }
        };
        Red16Args ra{loc16.data(), n_nodes, nt, out_cnt};
        pool().run(nt, r16, &ra);
        return;
    }

    // Rare saturation fallback (>65535 elements sharing one node)
    std::vector<uint32_t> loc32(static_cast<size_t>(nt) * static_cast<size_t>(n_nodes), 0);
    struct Bc32Args { const int64_t* c; int64_t m, n; uint32_t* loc; };
    auto w32 = [](void* raw_p, int tid, int n_t) {
        auto* a = static_cast<Bc32Args*>(raw_p);
        const int64_t lo = ((a->m * tid) / n_t) * 10;
        const int64_t hi = ((a->m * (tid + 1)) / n_t) * 10;
        uint32_t* dst = a->loc + static_cast<size_t>(tid) * static_cast<size_t>(a->n);
        const uint64_t un = static_cast<uint64_t>(a->n);
        for (int64_t i = lo; i < hi; ++i) {
            const int64_t nd = a->c[i];
            if (static_cast<uint64_t>(nd) < un) ++dst[nd];
        }
    };
    Bc32Args a32{conn10, m, n_nodes, loc32.data()};
    pool().run(nt, w32, &a32);
    struct Red32Args { const uint32_t* loc; int64_t n; int nt; int64_t* out; };
    auto r32 = [](void* raw_p, int tid, int n_t) {
        auto* a = static_cast<Red32Args*>(raw_p);
        const int64_t lo = (a->n * tid) / n_t;
        const int64_t hi = (a->n * (tid + 1)) / n_t;
        for (int64_t i = lo; i < hi; ++i) a->out[i] = a->loc[i];
        for (int t = 1; t < a->nt; ++t) {
            const uint32_t* src = a->loc + static_cast<size_t>(t) * static_cast<size_t>(a->n);
            for (int64_t i = lo; i < hi; ++i) a->out[i] += src[i];
        }
    };
    Red32Args ra32{loc32.data(), n_nodes, nt, out_cnt};
    pool().run(nt, r32, &ra32);
    FM_CATCH()
}

// ---------------------------------------------------------------------------
// 15. Parallel geometric region primitive mask (plane / cylinder / box / ellipse)
// ---------------------------------------------------------------------------
FM_API void fm_region_prim_mask(
    const double* X,
    int64_t n,
    int kind,
    const double* params,
    uint8_t* out_mask
) {
    FM_TRY
    if (n <= 0) return;
    struct RegArgs { const double* X; int64_t n; int kind; const double* p; uint8_t* out; };
    auto worker = [](void* raw_p, int tid, int n_t) {
        auto* a = static_cast<RegArgs*>(raw_p);
        const int64_t lo = (a->n * tid) / n_t;
        const int64_t hi = (a->n * (tid + 1)) / n_t;
        const double* __restrict X = a->X;
        const double* p = a->p;
        uint8_t* __restrict out = a->out;
        if (a->kind == 0) {  // plane: axis, at, tol
            const int ax = static_cast<int>(p[0]);
            const double at = p[1], tol = p[2];
            for (int64_t i = lo; i < hi; ++i) {
                out[i] = (std::abs(X[3 * i + ax] - at) <= tol) ? 1 : 0;
            }
        } else if (a->kind == 1) {  // cylinder surface: u, w, cu, cw, rad, tol
            const int u = static_cast<int>(p[0]), w = static_cast<int>(p[1]);
            const double cu = p[2], cw = p[3], rad = p[4], tol = p[5];
            const double rlo = std::max(0.0, rad - tol);
            const double rhi = rad + tol;
            const double rlo2 = rlo * rlo, rhi2 = rhi * rhi;
            for (int64_t i = lo; i < hi; ++i) {
                const double du = X[3 * i + u] - cu;
                const double dw = X[3 * i + w] - cw;
                const double r2 = du * du + dw * dw;
                out[i] = (r2 >= rlo2 && r2 <= rhi2 && std::abs(std::sqrt(r2) - rad) <= tol) ? 1 : 0;
            }
        } else if (a->kind == 2) {  // cylinder inside: u, w, cu, cw, rad+tol
            const int u = static_cast<int>(p[0]), w = static_cast<int>(p[1]);
            const double cu = p[2], cw = p[3], rlim = p[4];
            const double r2lim = rlim * rlim;
            for (int64_t i = lo; i < hi; ++i) {
                const double du = X[3 * i + u] - cu;
                const double dw = X[3 * i + w] - cw;
                out[i] = (du * du + dw * dw <= r2lim) ? 1 : 0;
            }
        } else if (a->kind == 3) {  // box: lo0, hi0, lo1, hi1, lo2, hi2
            const double x0 = p[0], x1 = p[1], y0 = p[2], y1 = p[3], z0 = p[4], z1 = p[5];
            for (int64_t i = lo; i < hi; ++i) {
                const double x = X[3 * i], y = X[3 * i + 1], z = X[3 * i + 2];
                out[i] = (x >= x0 && x <= x1 && y >= y0 && y <= y1 && z >= z0 && z <= z1) ? 1 : 0;
            }
        } else if (a->kind == 4) {  // ellipse: u, w, c0, c1, inv_a, inv_b, tol
            const int u = static_cast<int>(p[0]), w = static_cast<int>(p[1]);
            const double c0 = p[2], c1 = p[3], ia = p[4], ib = p[5], tol = p[6];
            for (int64_t i = lo; i < hi; ++i) {
                const double du = (X[3 * i + u] - c0) * ia;
                const double dw = (X[3 * i + w] - c1) * ib;
                out[i] = (std::abs(du * du + dw * dw - 1.0) <= tol) ? 1 : 0;
            }
        }
    };
    const int nt = (n >= 16384) ? pool().effective_threads() : 1;
    RegArgs args{X, n, kind, params, out_mask};
    pool().run(nt, worker, &args);
    FM_CATCH()
}

// ---------------------------------------------------------------------------
// 16. Fast bearing load nodal weight assembly (replaces NumPy cross/bincount)
// ---------------------------------------------------------------------------
FM_API int64_t fm_bearing_load_weights(
    const double* X,
    const int64_t* conn_gmsh,
    const int64_t* bf_el,
    const int64_t* bf_k,
    const int64_t* bf_c3,
    const int64_t* bf_m3,
    const int64_t* sel,
    int64_t n_sel,
    const double* Fh,
    double F_norm,
    int64_t* out_nodes_1b,
    double* out_w
) {
    FM_TRY
    if (n_sel <= 0 || F_norm <= 0.0) return 0;
    static constexpr int OPP_V[4] = {3, 2, 0, 1};
    const double fhx = Fh[0], fhy = Fh[1], fhz = Fh[2];

    struct PosFace { int64_t f; double wA; };
    std::vector<PosFace> pos;
    pos.reserve(static_cast<size_t>(n_sel));
    double tot_wA = 0.0;

    for (int64_t s = 0; s < n_sel; ++s) {
        const int64_t f = sel[s];
        const int64_t c0 = bf_c3[3 * f + 0];
        const int64_t c1 = bf_c3[3 * f + 1];
        const int64_t c2 = bf_c3[3 * f + 2];
        const double* p0 = X + 3 * c0;
        const double* p1 = X + 3 * c1;
        const double* p2 = X + 3 * c2;
        const double ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
        const double bx = p2[0] - p0[0], by = p2[1] - p0[1], bz = p2[2] - p0[2];
        double vx = 0.5 * (ay * bz - az * by);
        double vy = 0.5 * (az * bx - ax * bz);
        double vz = 0.5 * (ax * by - ay * bx);

        const int64_t opp = conn_gmsh[bf_el[f] * 10 + OPP_V[bf_k[f]]];
        const double* po = X + 3 * opp;
        const double dot_o = (po[0] - p0[0]) * vx + (po[1] - p0[1]) * vy + (po[2] - p0[2]) * vz;
        if (dot_o > 0.0) { vx = -vx; vy = -vy; vz = -vz; }
        const double wA = -(vx * fhx + vy * fhy + vz * fhz);
        if (wA > 0.0) {
            pos.push_back({f, wA});
            tot_wA += wA;
        }
    }
    if (pos.empty() || tot_wA <= 0.0) return 0;

    const double sc = F_norm / (3.0 * tot_wA);
    size_t cap = 16;
    const size_t target = pos.size() * 6 + 1;
    while (cap < target) cap <<= 1;
    const size_t mask = cap - 1;
    struct WSlot { int64_t id; double w; uint8_t used; };
    std::vector<WSlot> tbl(cap);
    std::memset(tbl.data(), 0, cap * sizeof(WSlot));

    for (const auto& pf : pos) {
        const double w = pf.wA * sc;
        const int64_t* m3 = bf_m3 + 3 * pf.f;
        for (int j = 0; j < 3; ++j) {
            const int64_t nid = m3[j];
            size_t p = static_cast<size_t>(splitmix64(static_cast<uint64_t>(nid))) & mask;
            for (;;) {
                WSlot& sl = tbl[p];
                if (!sl.used) {
                    sl.id = nid; sl.w = w; sl.used = 1;
                    break;
                }
                if (sl.id == nid) {
                    sl.w += w;
                    break;
                }
                p = (p + 1) & mask;
            }
        }
    }

    std::vector<std::pair<int64_t, double>> nz;
    nz.reserve(pos.size() * 2);
    for (size_t i = 0; i < cap; ++i) {
        if (tbl[i].used && tbl[i].w != 0.0) nz.push_back({tbl[i].id, tbl[i].w});
    }
    std::sort(nz.begin(), nz.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t i = 0; i < nz.size(); ++i) {
        out_nodes_1b[i] = nz[i].first + 1;
        out_w[i] = nz[i].second;
    }
    return static_cast<int64_t>(nz.size());
    FM_CATCH(-1)
}

// ---------------------------------------------------------------------------
// 17. Fast C++ cavity shell extraction for topo_fast (replaces NumPy unique+isin)
// ---------------------------------------------------------------------------
namespace {
struct CavState : FmState {
    std::vector<int64_t> s_int;  // flat (n_int * 3)
    std::vector<int64_t> s_ext;  // flat (n_ext * 3)
};
}  // namespace

FM_API int fm_cavity_faces_phase1(
    const double* Xp,
    const int64_t* conn4,
    int64_t m,
    const double* lo3,
    const double* hi3,
    double max_share,
    int64_t n_nodes,
    uint8_t* drop_u8,
    uint8_t* adj_u8,
    int64_t* out_n_drop,
    int64_t* out_n_int,
    int64_t* out_n_ext,
    void** out_state
) {
    FM_TRY
    *out_n_drop = 0; *out_n_int = 0; *out_n_ext = 0; *out_state = nullptr;
    if (m <= 0 || n_nodes <= 0) return 0;
    std::memset(adj_u8, 0, static_cast<size_t>(m));

    // Step 0: bbox node test + 4-iter cavity closure
    std::vector<uint8_t> inb(static_cast<size_t>(n_nodes), 0);
    const double lx = lo3[0], ly = lo3[1], lz = lo3[2];
    const double hx = hi3[0], hy = hi3[1], hz = hi3[2];
    const int nt = (m >= 8192) ? pool().effective_threads() : 1;
    struct BboxArgs { const double* X; int64_t n; double lx, ly, lz, hx, hy, hz; uint8_t* inb; };
    auto bbox_fn = [](void* raw_p, int tid, int n_t) {
        auto* a = static_cast<BboxArgs*>(raw_p);
        const int64_t lo = (a->n * tid) / n_t;
        const int64_t hi = (a->n * (tid + 1)) / n_t;
        const double* __restrict X = a->X;
        uint8_t* __restrict out = a->inb;
        for (int64_t i = lo; i < hi; ++i) {
            const double x = X[3 * i], y = X[3 * i + 1], z = X[3 * i + 2];
            out[i] = (x >= a->lx && x <= a->hx && y >= a->ly && y <= a->hy && z >= a->lz && z <= a->hz) ? 1 : 0;
        }
    };
    BboxArgs ba{Xp, n_nodes, lx, ly, lz, hx, hy, hz, inb.data()};
    pool().run(nt, bbox_fn, &ba);

    std::vector<int64_t> drop_cnts(static_cast<size_t>(nt), 0);
    struct DropInitArgs { const int64_t* c4; int64_t m; const uint8_t* inb; uint8_t* drop; int64_t* cnts; };
    auto dinit_fn = [](void* raw_p, int tid, int n_t) {
        auto* a = static_cast<DropInitArgs*>(raw_p);
        const int64_t lo = (a->m * tid) / n_t;
        const int64_t hi = (a->m * (tid + 1)) / n_t;
        const int64_t* __restrict c4 = a->c4;
        const uint8_t* __restrict inb = a->inb;
        uint8_t* __restrict drop = a->drop;
        int64_t cnt = 0;
        for (int64_t e = lo; e < hi; ++e) {
            const int64_t* c = c4 + e * 4;
            const uint8_t d = (inb[c[0]] | inb[c[1]] | inb[c[2]] | inb[c[3]]) ? 1 : 0;
            drop[e] = d;
            cnt += d;
        }
        a->cnts[tid] = cnt;
    };
    DropInitArgs dia{conn4, m, inb.data(), drop_u8, drop_cnts.data()};
    pool().run(nt, dinit_fn, &dia);
    int64_t n_drop = 0;
    for (int t = 0; t < nt; ++t) n_drop += drop_cnts[t];
    if (n_drop == 0) { *out_n_drop = 0; return -1; }

    std::vector<uint8_t> dn(static_cast<size_t>(n_nodes), 0);
    for (int iter = 0; iter < 4; ++iter) {
        std::memset(dn.data(), 0, static_cast<size_t>(n_nodes));
        for (int64_t e = 0; e < m; ++e) {
            if (!drop_u8[e]) continue;
            const int64_t* c = conn4 + e * 4;
            dn[c[0]] = 1; dn[c[1]] = 1; dn[c[2]] = 1; dn[c[3]] = 1;
        }
        std::fill(drop_cnts.begin(), drop_cnts.end(), 0);
        struct ExpArgs { const int64_t* c4; int64_t m; const uint8_t* dn; uint8_t* drop; int64_t* added; };
        auto exp_fn = [](void* raw_p, int tid, int n_t) {
            auto* a = static_cast<ExpArgs*>(raw_p);
            const int64_t lo = (a->m * tid) / n_t;
            const int64_t hi = (a->m * (tid + 1)) / n_t;
            const int64_t* __restrict c4 = a->c4;
            const uint8_t* __restrict dn = a->dn;
            uint8_t* __restrict drop = a->drop;
            int64_t add = 0;
            for (int64_t e = lo; e < hi; ++e) {
                if (drop[e]) continue;
                const int64_t* c = c4 + e * 4;
                if (dn[c[0]] & dn[c[1]] & dn[c[2]] & dn[c[3]]) {
                    drop[e] = 1;
                    ++add;
                }
            }
            a->added[tid] = add;
        };
        ExpArgs ea{conn4, m, dn.data(), drop_u8, drop_cnts.data()};
        pool().run(nt, exp_fn, &ea);
        int64_t added = 0;
        for (int t = 0; t < nt; ++t) added += drop_cnts[t];
        n_drop += added;
        if (added == 0) break;
    }
    *out_n_drop = n_drop;
    if (static_cast<double>(n_drop) > max_share * static_cast<double>(m)) return -2;

    auto hash3 = [](uint32_t a, uint32_t b, uint32_t c) -> uint64_t {
        uint64_t h = splitmix64((static_cast<uint64_t>(a) << 32) | b);
        return h ^ splitmix64(static_cast<uint64_t>(c) + 0x9e3779b97f4a7c15ULL);
    };

    // Pass 1: hash all 4*n_drop faces of dropped tets
    size_t cap = 64;
    const size_t target = static_cast<size_t>(n_drop) * 8 + 16;
    while (cap < target) cap <<= 1;
    const size_t mask = cap - 1;
    struct DSlot { uint32_t s0, s1, s2; int64_t f0, f1, f2; uint32_t cnt; };
    std::vector<DSlot> dtab(cap);
    std::memset(dtab.data(), 0, cap * sizeof(DSlot));

    for (int64_t e = 0; e < m; ++e) {
        if (!drop_u8[e]) continue;
        const int64_t* c = conn4 + e * 4;
        for (int k = 0; k < 4; ++k) {
            const int64_t f0 = c[FACE_V[k][0]];
            const int64_t f1 = c[FACE_V[k][1]];
            const int64_t f2 = c[FACE_V[k][2]];
            uint32_t s0 = static_cast<uint32_t>(f0);
            uint32_t s1 = static_cast<uint32_t>(f1);
            uint32_t s2 = static_cast<uint32_t>(f2);
            sort3(s0, s1, s2);
            size_t p = static_cast<size_t>(hash3(s0, s1, s2)) & mask;
            for (;;) {
                DSlot& sl = dtab[p];
                if (sl.cnt == 0) {
                    sl.s0 = s0; sl.s1 = s1; sl.s2 = s2;
                    sl.f0 = f0; sl.f1 = f1; sl.f2 = f2;
                    sl.cnt = 1;
                    break;
                }
                if (sl.s0 == s0 && sl.s1 == s1 && sl.s2 == s2) {
                    ++sl.cnt;
                    break;
                }
                p = (p + 1) & mask;
            }
        }
    }

    // Collect boundary faces of dropped region (cnt == 1) + mark boundary verts + build compact lookup table
    struct CandF { uint32_t s0, s1, s2; int64_t f0, f1, f2; };
    std::vector<CandF> cands;
    cands.reserve(static_cast<size_t>(n_drop) + 64);
    std::vector<uint8_t> bv(static_cast<size_t>(n_nodes), 0);
    for (size_t i = 0; i < cap; ++i) {
        if (dtab[i].cnt == 1) {
            const auto& sl = dtab[i];
            cands.push_back({sl.s0, sl.s1, sl.s2, sl.f0, sl.f1, sl.f2});
            bv[static_cast<size_t>(sl.f0)] = 1;
            bv[static_cast<size_t>(sl.f1)] = 1;
            bv[static_cast<size_t>(sl.f2)] = 1;
        }
    }
    const size_t n_cand = cands.size();
    if (n_cand == 0) return 0;

    size_t fcap = 32;
    while (fcap < n_cand * 3 + 8) fcap <<= 1;
    const size_t fmask = fcap - 1;
    struct FSlot { uint32_t s0, s1, s2; int32_t idx; };
    std::vector<FSlot> ftab(fcap);
    for (size_t i = 0; i < fcap; ++i) ftab[i].idx = -1;
    for (size_t i = 0; i < n_cand; ++i) {
        const auto& cf = cands[i];
        size_t p = static_cast<size_t>(hash3(cf.s0, cf.s1, cf.s2)) & fmask;
        while (ftab[p].idx >= 0) p = (p + 1) & fmask;
        ftab[p] = {cf.s0, cf.s1, cf.s2, static_cast<int32_t>(i)};
    }

    // Pass 2 (parallel): find kept tets touching bv, mark adj_u8 and is_int[cand_idx]
    std::vector<uint8_t> is_int(n_cand, 0);
    struct AdjArgs {
        const int64_t* conn4;
        int64_t m;
        const uint8_t* drop;
        const uint8_t* bv;
        const FSlot* ftab;
        size_t fmask;
        uint8_t* adj;
        uint8_t* is_int;
    };
    auto adj_fn = [](void* raw_p, int tid, int n_t) {
        auto* a = static_cast<AdjArgs*>(raw_p);
        const int64_t lo = (a->m * tid) / n_t;
        const int64_t hi = (a->m * (tid + 1)) / n_t;
        const int64_t* __restrict c4 = a->conn4;
        const uint8_t* __restrict drop = a->drop;
        const uint8_t* __restrict bv = a->bv;
        const FSlot* __restrict ftab = a->ftab;
        const size_t fmask = a->fmask;
        for (int64_t e = lo; e < hi; ++e) {
            if (drop[e]) continue;
            const int64_t* c = c4 + e * 4;
            if (!(bv[c[0]] | bv[c[1]] | bv[c[2]] | bv[c[3]])) continue;
            a->adj[e] = 1;
            for (int k = 0; k < 4; ++k) {
                uint32_t s0 = static_cast<uint32_t>(c[FACE_V[k][0]]);
                uint32_t s1 = static_cast<uint32_t>(c[FACE_V[k][1]]);
                uint32_t s2 = static_cast<uint32_t>(c[FACE_V[k][2]]);
                sort3(s0, s1, s2);
                uint64_t h = splitmix64((static_cast<uint64_t>(s0) << 32) | s1)
                           ^ splitmix64(static_cast<uint64_t>(s2) + 0x9e3779b97f4a7c15ULL);
                size_t p = static_cast<size_t>(h) & fmask;
                for (;;) {
                    const int32_t idx = ftab[p].idx;
                    if (idx < 0) break;
                    if (ftab[p].s0 == s0 && ftab[p].s1 == s1 && ftab[p].s2 == s2) {
                        a->is_int[idx] = 1;
                        break;
                    }
                    p = (p + 1) & fmask;
                }
            }
        }
    };
    AdjArgs aa{conn4, m, drop_u8, bv.data(), ftab.data(), fmask, adj_u8, is_int.data()};
    pool().run(nt, adj_fn, &aa);

    auto* st = new CavState();

    FmOwn own_(st);
    st->s_int.reserve(n_cand * 3);
    st->s_ext.reserve(n_cand * 3);
    for (size_t i = 0; i < n_cand; ++i) {
        auto& dst = is_int[i] ? st->s_int : st->s_ext;
        dst.push_back(cands[i].f0);
        dst.push_back(cands[i].f1);
        dst.push_back(cands[i].f2);
    }
    *out_n_int = static_cast<int64_t>(st->s_int.size() / 3);
    *out_n_ext = static_cast<int64_t>(st->s_ext.size() / 3);
    *out_state = own_.release();
    return 1;
    FM_CATCH(-1)
}

FM_API void fm_cavity_faces_phase2(void* state_ptr, int64_t* s_int_out, int64_t* s_ext_out) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<CavState*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    if (!st->s_int.empty()) std::memcpy(s_int_out, st->s_int.data(), st->s_int.size() * sizeof(int64_t));
    if (!st->s_ext.empty()) std::memcpy(s_ext_out, st->s_ext.data(), st->s_ext.size() * sizeof(int64_t));
    FM_CATCH()
}

// ---------------------------------------------------------------------------
// 18. Fast C++ topo stitch node usage + kept row copy
// ---------------------------------------------------------------------------
FM_API void fm_topo_mark_and_copy(
    const int64_t* c10,
    int64_t m_old,
    const uint8_t* drop_u8,
    const int64_t* cn,
    int64_t m_new,
    int64_t nP,
    int64_t n_xa,
    uint8_t* usedm,
    int64_t* out_kept_conn
) {
    FM_TRY
    std::memset(usedm, 0, static_cast<size_t>(n_xa));
    std::vector<uint8_t> pu(static_cast<size_t>(nP), 0);

    // Parallel mark of usedm (kept) and pu (all old) + compact kept_conn copy
    const int nt = (m_old >= 8192) ? pool().effective_threads() : 1;
    std::vector<int64_t> kept_cnt(static_cast<size_t>(nt), 0);
    struct MarkArgs {
        const int64_t* c10; int64_t m_old; const uint8_t* drop;
        uint8_t* usedm; uint8_t* pu; int64_t* kept_cnt;
    };
    auto mark_fn = [](void* raw_p, int tid, int n_t) {
        auto* a = static_cast<MarkArgs*>(raw_p);
        const int64_t lo = (a->m_old * tid) / n_t;
        const int64_t hi = (a->m_old * (tid + 1)) / n_t;
        int64_t kc = 0;
        for (int64_t e = lo; e < hi; ++e) {
            const int64_t* row = a->c10 + e * 10;
            if (a->drop[e]) {
                for (int j = 0; j < 10; ++j) a->pu[row[j]] = 1;
            } else {
                ++kc;
                for (int j = 0; j < 10; ++j) {
                    const int64_t nd = row[j];
                    a->usedm[nd] = 1;
                    a->pu[nd] = 1;
                }
            }
        }
        a->kept_cnt[tid] = kc;
    };
    MarkArgs ma{c10, m_old, drop_u8, usedm, pu.data(), kept_cnt.data()};
    pool().run(nt, mark_fn, &ma);

    for (int64_t e = 0; e < m_new; ++e) {
        const int64_t* row = cn + e * 10;
        for (int j = 0; j < 10; ++j) usedm[row[j]] = 1;
    }
    for (int64_t i = 0; i < nP; ++i) {
        if (!pu[i]) usedm[i] = 1;
    }

    if (out_kept_conn) {
        std::vector<int64_t> off(static_cast<size_t>(nt), 0);
        int64_t cur = 0;
        for (int t = 0; t < nt; ++t) { off[t] = cur; cur += kept_cnt[t]; }
        struct CopyArgs {
            const int64_t* c10; int64_t m_old; const uint8_t* drop;
            const int64_t* off; int64_t* out;
        };
        auto copy_fn = [](void* raw_p, int tid, int n_t) {
            auto* a = static_cast<CopyArgs*>(raw_p);
            const int64_t lo = (a->m_old * tid) / n_t;
            const int64_t hi = (a->m_old * (tid + 1)) / n_t;
            int64_t dst = a->off[tid];
            for (int64_t e = lo; e < hi; ++e) {
                if (!a->drop[e]) {
                    std::memcpy(a->out + dst * 10, a->c10 + e * 10, 10 * sizeof(int64_t));
                    ++dst;
                }
            }
        };
        CopyArgs ca{c10, m_old, drop_u8, off.data(), out_kept_conn};
        pool().run(nt, copy_fn, &ca);
    }
    FM_CATCH()
}

// ---------------------------------------------------------------------------
// 19. Persistent C++ equation cascade reducer & pivot selector for _FastConn
// ---------------------------------------------------------------------------
namespace {
struct RedEq {
    int64_t piv_key;
    std::vector<int64_t> keys;
    std::vector<double> vals;
};
struct EqReducer {
    std::vector<double> scr;
    std::vector<uint32_t> mark;
    uint32_t gen = 0;
    std::vector<int64_t> touched;
    std::vector<RedEq> eqs;
    std::vector<int64_t> tmp_n;
    std::vector<int32_t> tmp_d;
    std::vector<double> tmp_c;
    std::vector<int64_t> em_n;
    std::vector<int32_t> em_d;
    std::vector<double> em_c;

    // Above this many dofs (36 MB of scr and mark) a buffer more than four times too large is given back.
    static constexpr size_t KEEP = 3000000;

    void reset(int64_t n3) {
        eqs.clear();
        const size_t want = n3 > 0 ? static_cast<size_t>(n3) : 0;
        if (scr.size() < want || (scr.size() > KEEP && scr.size() / 4 > want)) {
            // Empty while the new ones are made: both never stand next to the old ones, and a failure leaves none of them half sized
            std::vector<double>().swap(scr);
            std::vector<uint32_t>().swap(mark);
            gen = 0;
            std::vector<uint32_t> mk(want, 0);
            scr.assign(want, 0.0);
            mark.swap(mk);
        }
    }
    void bump_gen() {
        ++gen;
        if (gen == 0) {
            std::fill(mark.begin(), mark.end(), 0);
            gen = 1;
        }
    }
};
// One per thread: fast/post_fast.py makes a _FastConn (fm_eq_reset) and adds its equations (fm_eq_step*) on one thread, so two meshes
// on two threads never share equations or buffers. Never freed, like pool(): a destructor here ran while Windows unloaded the library
// at the end of the program and crashed it after the mesh was written. The program meshes on one thread, which lives as long as it does.
EqReducer& eq_red() {
    static thread_local EqReducer* red = new EqReducer();
    return *red;
}
}  // namespace

FM_API void fm_eq_reset(int64_t n_mesh) {
    FM_TRY
    eq_red().reset(n_mesh * 3);
    FM_CATCH()
}

FM_API int fm_eq_step(
    const int64_t* nodes_1b,
    const int32_t* dofs_1b,
    const double* coefs,
    int64_t k,
    int64_t n_mesh,
    const uint8_t* blocked_u8,
    uint8_t* dep_u8,
    const uint8_t* near_u8,
    const int64_t* ecnt,
    int64_t* out_nodes_1b,
    int32_t* out_dofs_1b,
    double* out_coefs,
    int64_t* out_k,
    int64_t* out_pick_idx
) {
    FM_TRY
    *out_k = 0;
    // 0. Every term names a node 1..n_mesh and a dof 1..3, else -1 before anything is written
    if (k < 0 || n_mesh <= 0) return -1;
    for (int64_t i = 0; i < k; ++i) {
        if (nodes_1b[i] < 1 || nodes_1b[i] > n_mesh || dofs_1b[i] < 1 || dofs_1b[i] > 3) return -1;
    }
    EqReducer& red = eq_red();
    const int64_t n3 = n_mesh * 3;
    if (static_cast<int64_t>(red.scr.size()) < n3) red.reset(n3);

    // 1. Terms of the same node and dof add up (first place kept), then numerical zeros (< 1e-9 * max_abs) go
    double* __restrict scr = red.scr.data();
    uint32_t* __restrict mark = red.mark.data();
    red.bump_gen();
    int64_t ku = 0;
    for (int64_t i = 0; i < k; ++i) {
        const int64_t key = (nodes_1b[i] - 1) * 3 + (dofs_1b[i] - 1);
        if (mark[key] != red.gen) {
            mark[key] = red.gen;
            scr[key] = coefs[i];
            out_nodes_1b[ku] = nodes_1b[i];
            out_dofs_1b[ku] = dofs_1b[i];
            ++ku;
        } else {
            scr[key] += coefs[i];
        }
    }
    double cmax = 0.0;
    for (int64_t i = 0; i < ku; ++i) {
        const double a = std::abs(scr[(out_nodes_1b[i] - 1) * 3 + (out_dofs_1b[i] - 1)]);
        if (a > cmax) cmax = a;
    }
    const double cthr = 1e-9 * cmax;
    int64_t k2 = 0;
    for (int64_t i = 0; i < ku; ++i) {
        const int64_t key = (out_nodes_1b[i] - 1) * 3 + (out_dofs_1b[i] - 1);
        const double v = scr[key];
        scr[key] = 0.0;
        if (std::abs(v) >= cthr) {
            out_nodes_1b[k2] = out_nodes_1b[i];
            out_dofs_1b[k2] = out_dofs_1b[i];
            out_coefs[k2] = v;
            ++k2;
        }
    }
    *out_k = k2;
    if (k2 == 0) return 0;

    // 2. Populate dense scratch & reduce against previous equations
    red.bump_gen();
    const uint32_t gen = red.gen;
    auto& touched = red.touched;
    touched.clear();
    touched.reserve(static_cast<size_t>(k2) * 2 + 16);

    for (int64_t i = 0; i < k2; ++i) {
        const int64_t key = (out_nodes_1b[i] - 1) * 3 + (out_dofs_1b[i] - 1);
        if (mark[key] != gen) {
            mark[key] = gen;
            scr[key] = out_coefs[i];
            touched.push_back(key);
        } else {
            scr[key] += out_coefs[i];
        }
    }
    for (const auto& eq : red.eqs) {
        const double f = scr[eq.piv_key];
        if (f != 0.0) {
            const size_t m_eq = eq.keys.size();
            const int64_t* __restrict ek = eq.keys.data();
            const double* __restrict ec = eq.vals.data();
            for (size_t j = 0; j < m_eq; ++j) {
                const int64_t kk = ek[j];
                scr[kk] -= f * ec[j];
                if (mark[kk] != gen) {
                    mark[kk] = gen;
                    touched.push_back(kk);
                }
            }
            scr[eq.piv_key] = 0.0;
        }
    }

    // 3. Find max reduced coefficient over free dofs
    double max_red = -1.0;
    int64_t n_ok = 0;
    for (int64_t i = 0; i < k2; ++i) {
        const int64_t key = (out_nodes_1b[i] - 1) * 3 + (out_dofs_1b[i] - 1);
        if (!blocked_u8[key] && !dep_u8[key]) {
            ++n_ok;
            const double r = std::abs(scr[key]);
            if (r > max_red) max_red = r;
        }
    }
    if (n_ok == 0) {
        for (int64_t tk : touched) scr[tk] = 0.0;
        return 0;
    }

    // 4. Pick best sound candidate (matches post_fast.py exactly)
    const double red_floor = 1e-6 * max_red;
    int64_t best_idx = -1;
    double max_abs = -1.0;
    for (int64_t i = 0; i < k2; ++i) {
        const int64_t key = (out_nodes_1b[i] - 1) * 3 + (out_dofs_1b[i] - 1);
        if (blocked_u8[key] || dep_u8[key]) continue;
        const double ao = std::abs(out_coefs[i]);
        const double ro = std::abs(scr[key]);
        if (ro >= std::max(1e-3 * ao, red_floor)) {
            if (ao > max_abs) { max_abs = ao; best_idx = i; }
        }
    }
    bool used_fallback_sound = false;
    if (best_idx < 0) {
        used_fallback_sound = true;
        for (int64_t i = 0; i < k2; ++i) {
            const int64_t key = (out_nodes_1b[i] - 1) * 3 + (out_dofs_1b[i] - 1);
            if (blocked_u8[key] || dep_u8[key]) continue;
            const double ro = std::abs(scr[key]);
            if (ro >= max_red) {
                const double ao = std::abs(out_coefs[i]);
                if (ao > max_abs) { max_abs = ao; best_idx = i; }
            }
        }
    }

    int64_t pick_idx = best_idx;
    if (k2 >= 300 && ecnt != nullptr) {
        const double abs_cut = 0.9 * max_abs;
        int64_t best_far = -1;
        int64_t min_ec = INT64_MAX;
        double best_far_abs = -1.0;
        for (int64_t i = 0; i < k2; ++i) {
            const int64_t n0 = out_nodes_1b[i] - 1;
            const int64_t key = n0 * 3 + (out_dofs_1b[i] - 1);
            if (blocked_u8[key] || dep_u8[key] || near_u8[n0]) continue;
            const double ao = std::abs(out_coefs[i]);
            if (ao < abs_cut) continue;
            const double ro = std::abs(scr[key]);
            const bool is_sound = used_fallback_sound ? (ro >= max_red) : (ro >= std::max(1e-3 * ao, red_floor));
            if (!is_sound) continue;
            const int64_t ec = ecnt[n0];
            if (ec < min_ec || (ec == min_ec && ao > best_far_abs)) {
                min_ec = ec; best_far_abs = ao; best_far = i;
            }
        }
        if (best_far >= 0) pick_idx = best_far;
    }

    const int64_t piv_key = (out_nodes_1b[pick_idx] - 1) * 3 + (out_dofs_1b[pick_idx] - 1);
    const double piv = scr[piv_key];
    const double inv_piv = 1.0 / piv;
    dep_u8[piv_key] = 1;

    RedEq req;
    req.piv_key = piv_key;
    req.keys.reserve(touched.size());
    req.vals.reserve(touched.size());
    for (int64_t tk : touched) {
        const double v = scr[tk];
        scr[tk] = 0.0;
        if (v != 0.0 && tk != piv_key) {
            req.keys.push_back(tk);
            req.vals.push_back(v * inv_piv);
        }
    }
    red.eqs.push_back(std::move(req));
    *out_pick_idx = pick_idx;
    return 1;
    FM_CATCH(-1)
}

// ---------------------------------------------------------------------------
// 20. Fast C++ distributing coupling weights, rotation tensor, and term emitter
// ---------------------------------------------------------------------------
FM_API void fm_conn_weights_cached(
    const double* X,
    const int64_t* bc3,
    const int64_t* s,
    int64_t ns,
    const int64_t* cnt_s,
    const int64_t* inv,
    const int64_t* ids,
    int64_t n_ids,
    double* out_wt,
    double* out_c
) {
    FM_TRY
    std::memset(out_wt, 0, static_cast<size_t>(n_ids) * sizeof(double));
    int64_t pos = 0;
    for (int64_t j = 0; j < ns; ++j) {
        const int64_t f = s[j];
        const double* p0 = X + 3 * bc3[3 * f + 0];
        const double* p1 = X + 3 * bc3[3 * f + 1];
        const double* p2 = X + 3 * bc3[3 * f + 2];
        const double ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
        const double bx = p2[0] - p0[0], by = p2[1] - p0[1], bz = p2[2] - p0[2];
        const double cx = ay * bz - az * by;
        const double cy = az * bx - ax * bz;
        const double cz = ax * by - ay * bx;
        const double w = std::sqrt(cx * cx + cy * cy + cz * cz) * (1.0 / 6.0);
        const int64_t c_j = cnt_s[j];
        for (int64_t r = 0; r < c_j; ++r) {
            out_wt[inv[pos++]] += w;
        }
    }
    double sum_w = 0.0;
    for (int64_t i = 0; i < n_ids; ++i) sum_w += out_wt[i];
    const double inv_sum = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int64_t i = 0; i < n_ids; ++i) {
        const double wi = out_wt[i] * inv_sum;
        out_wt[i] = wi;
        const double* pi = X + 3 * ids[i];
        cx += wi * pi[0]; cy += wi * pi[1]; cz += wi * pi[2];
    }
    out_c[0] = cx; out_c[1] = cy; out_c[2] = cz;
    FM_CATCH()
}

FM_API void fm_conn_rot_tensor(
    const double* X,
    const int64_t* ids,
    const double* wt,
    int64_t K,
    double* out_c,
    double* out_C,
    double* out_thr
) {
    FM_TRY
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int64_t i = 0; i < K; ++i) {
        const double wi = wt[i];
        const double* pi = X + 3 * ids[i];
        cx += wi * pi[0]; cy += wi * pi[1]; cz += wi * pi[2];
    }
    out_c[0] = cx; out_c[1] = cy; out_c[2] = cz;

    double r2 = 0.0;
    double rrt[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    for (int64_t i = 0; i < K; ++i) {
        const double wi = wt[i];
        const double* pi = X + 3 * ids[i];
        const double rx = pi[0] - cx, ry = pi[1] - cy, rz = pi[2] - cz;
        r2 += wi * (rx * rx + ry * ry + rz * rz);
        rrt[0][0] += wi * rx * rx; rrt[0][1] += wi * rx * ry; rrt[0][2] += wi * rx * rz;
        rrt[1][1] += wi * ry * ry; rrt[1][2] += wi * ry * rz; rrt[2][2] += wi * rz * rz;
    }
    double A[3][3] = {
        {r2 - rrt[0][0], -rrt[0][1], -rrt[0][2]},
        {-rrt[0][1], r2 - rrt[1][1], -rrt[1][2]},
        {-rrt[0][2], -rrt[1][2], r2 - rrt[2][2]}
    };
    double V[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    // Symmetric 3x3 Jacobi eigendecomposition (machine precision)
    for (int sweep = 0; sweep < 20; ++sweep) {
        int p = 0, q = 1;
        double mx = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > mx) { mx = std::abs(A[0][2]); p = 0; q = 2; }
        if (std::abs(A[1][2]) > mx) { mx = std::abs(A[1][2]); p = 1; q = 2; }
        if (mx < 1e-30) break;
        const double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        const int r = 3 - p - q;
        const double arp = A[r][p], arq = A[r][q];
        A[r][p] = A[p][r] = c * arp - s * arq;
        A[r][q] = A[q][r] = s * arp + c * arq;
        for (int i = 0; i < 3; ++i) {
            const double vip = V[i][p], viq = V[i][q];
            V[i][p] = c * vip - s * viq;
            V[i][q] = s * vip + c * viq;
        }
    }
    const double l0 = A[0][0], l1 = A[1][1], l2 = A[2][2];
    const double lmax = std::max({std::abs(l0), std::abs(l1), std::abs(l2)});
    const double lcut = 1e-9 * lmax;
    const double il[3] = {
        (std::abs(l0) > lcut) ? (1.0 / l0) : 0.0,
        (std::abs(l1) > lcut) ? (1.0 / l1) : 0.0,
        (std::abs(l2) > lcut) ? (1.0 / l2) : 0.0
    };
    double Iv[3][3];
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            Iv[a][b] = V[a][0] * il[0] * V[b][0] + V[a][1] * il[1] * V[b][1] + V[a][2] * il[2] * V[b][2];
        }
    }
    for (int64_t i = 0; i < K; ++i) {
        const double wi = wt[i];
        const double* pi = X + 3 * ids[i];
        const double rx = pi[0] - cx, ry = pi[1] - cy, rz = pi[2] - cz;
        double* Ci = out_C + i * 9;
        double mabs = 1e-300;
        for (int a = 0; a < 3; ++a) {
            const double vx = Iv[a][0], vy = Iv[a][1], vz = Iv[a][2];
            const double c0 = wi * (vy * rz - vz * ry);
            const double c1 = wi * (vz * rx - vx * rz);
            const double c2 = wi * (vx * ry - vy * rx);
            Ci[3 * a + 0] = c0; Ci[3 * a + 1] = c1; Ci[3 * a + 2] = c2;
            const double a0 = std::abs(c0), a1 = std::abs(c1), a2 = std::abs(c2);
            if (a0 > mabs) mabs = a0;
            if (a1 > mabs) mabs = a1;
            if (a2 > mabs) mabs = a2;
        }
        out_thr[i] = 1e-12 * mabs;
    }
    FM_CATCH()
}

FM_API int64_t fm_conn_emit_terms(
    const int64_t* ids,
    const double* wt,
    const double* at,
    const double* c,
    const double* C,
    const double* thr,
    int64_t K,
    int dof,
    int64_t* out_n,
    int32_t* out_d,
    double* out_cf
) {
    FM_TRY
    int64_t pos = 0;
    if (dof >= 4) {
        const int a = dof - 4;
        for (int64_t i = 0; i < K; ++i) {
            const double th = thr[i];
            const double* Ca = C + i * 9 + a * 3;
            const int64_t nid = ids[i] + 1;
            for (int j = 0; j < 3; ++j) {
                if (std::abs(Ca[j]) > th) {
                    out_n[pos] = nid;
                    out_d[pos] = j + 1;
                    out_cf[pos] = Ca[j];
                    ++pos;
                }
            }
        }
        return pos;
    }
    const double d0 = at[0] - c[0], d1 = at[1] - c[1], d2 = at[2] - c[2];
    const double d[3] = {d0, d1, d2};
    const int k1 = dof % 3;
    const double s1 = d[(dof + 1) % 3];
    const int k2 = (dof + 1) % 3;
    const double s2 = -d[dof % 3];
    const int prim = dof - 1;
    const int cols[3] = {prim, (prim == 0) ? 1 : 0, (prim == 2) ? 1 : 2};

    // Emit primary column first (all K rows present), then the 2 secondary columns
    for (int ci = 0; ci < 3; ++ci) {
        const int j = cols[ci];
        const bool is_prim = (j == prim);
        for (int64_t i = 0; i < K; ++i) {
            const double th = thr[i];
            const double* Ci = C + i * 9;
            double v = is_prim ? wt[i] : 0.0;
            bool pres = is_prim;
            if (s1 != 0.0) {
                const double c1 = Ci[k1 * 3 + j];
                if (std::abs(c1) > th) { v += s1 * c1; pres = true; }
            }
            if (s2 != 0.0) {
                const double c2 = Ci[k2 * 3 + j];
                if (std::abs(c2) > th) { v += s2 * c2; pres = true; }
            }
            if (pres) {
                out_n[pos] = ids[i] + 1;
                out_d[pos] = j + 1;
                out_cf[pos] = v;
                ++pos;
            }
        }
    }
    return pos;
    FM_CATCH(-1)
}

// ---------------------------------------------------------------------------
// 21. Round 10: Fused eq_step + ASCII format, and compact touching-nodes list
// ---------------------------------------------------------------------------
static int64_t format_picked(EqReducer& red, int64_t k2, int64_t pick_idx, char* out_buf, int64_t buf_cap,
                             int64_t* out_pick_node_0b, int32_t* out_pick_dof_0b) {
    if (pick_idx < 0 || k2 <= 0) return 0;
    *out_pick_node_0b = red.tmp_n[static_cast<size_t>(pick_idx)] - 1;
    *out_pick_dof_0b = red.tmp_d[static_cast<size_t>(pick_idx)] - 1;
    const int64_t written = fm_format_equation_terms(
        red.tmp_n.data(), red.tmp_d.data(), red.tmp_c.data(), k2, pick_idx,
        nullptr, nullptr, nullptr, 0, out_buf, buf_cap
    );
    return (written < 0) ? -2 : written;
}

FM_API int64_t fm_eq_step_fmt(
    const int64_t* nodes_1b,
    const int32_t* dofs_1b,
    const double* coefs,
    int64_t k,
    int64_t n_mesh,
    const uint8_t* blocked_u8,
    uint8_t* dep_u8,
    const uint8_t* near_u8,
    const int64_t* ecnt,
    char* out_buf,
    int64_t buf_cap,
    int64_t* out_pick_node_0b,
    int32_t* out_pick_dof_0b
) {
    FM_TRY
    EqReducer& red = eq_red();
    if (static_cast<int64_t>(red.tmp_n.size()) < k) {
        red.tmp_n.resize(static_cast<size_t>(k));
        red.tmp_d.resize(static_cast<size_t>(k));
        red.tmp_c.resize(static_cast<size_t>(k));
    }
    int64_t k2 = 0, pick_idx = -1;
    int ok = fm_eq_step(
        nodes_1b, dofs_1b, coefs, k, n_mesh,
        blocked_u8, dep_u8, near_u8, ecnt,
        red.tmp_n.data(), red.tmp_d.data(), red.tmp_c.data(), &k2, &pick_idx
    );
    if (ok < 0) return -3;  // a term out of range
    return ok ? format_picked(red, k2, pick_idx, out_buf, buf_cap, out_pick_node_0b, out_pick_dof_0b) : 0;
    FM_CATCH(-1)
}

FM_API int64_t fm_touching_nodes_list(
    const int64_t* conn_gmsh,
    int64_t m,
    int64_t target_node,
    uint8_t* near_mask,
    int64_t* out_nodes,
    int64_t max_out
) {
    FM_TRY
    if (m <= 0) return 0;
    const int nt = (m >= 16384) ? pool().effective_threads() : 1;
    std::vector<std::vector<int64_t>> hits(nt);
    TouchArgs args{conn_gmsh, m, target_node, &hits};
    pool().run(nt, &touch_worker, &args);
    std::vector<int64_t> uniq;
    uniq.reserve(256);
    for (int t = 0; t < nt; ++t) {
        for (int64_t e : hits[t]) {
            const int64_t* row = conn_gmsh + e * 10;
            for (int j = 0; j < 10; ++j) {
                const int64_t nd = row[j];
                near_mask[nd] = 1;
                uniq.push_back(nd);
            }
        }
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    const int64_t cnt = static_cast<int64_t>(uniq.size());
    if (cnt > max_out) return -1;
    if (cnt > 0) std::memcpy(out_nodes, uniq.data(), static_cast<size_t>(cnt) * sizeof(int64_t));
    return cnt;
    FM_CATCH(-1)
}

// ---------------------------------------------------------------------------
// 22. Round 13: Parallel surface face-node + fid_keys/fid_vals builder for t10_fast
// ---------------------------------------------------------------------------
namespace {

struct SurfFnKeyFid {
    int64_t key;
    int32_t fid;
};

struct SurfFnState : FmState {
    int64_t n4 = 0;
    int64_t n_tris = 0;
    int32_t max_fid = 0;
    std::vector<std::vector<int32_t>> f_corners;
    std::vector<std::vector<int32_t>> f_edges;
    std::vector<SurfFnKeyFid> kf;
};

struct SurfEdgeLookupArgs {
    const int32_t* indptr;
    const int32_t* indices;
    const int64_t* tris;
    const int32_t* tri_fids;
    int64_t n_tris;
    int32_t* tri_e3;
    SurfFnKeyFid* kf;
    std::atomic<int>* err_flag;
};

inline int32_t csr_find_edge(const int32_t* __restrict indptr, const int32_t* __restrict indices, int32_t u, int32_t v) {
    if (u > v) std::swap(u, v);
    int32_t lo = indptr[u], hi = indptr[u + 1];
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t val = indices[mid];
        if (val < v) lo = mid + 1;
        else if (val > v) hi = mid;
        else return mid;
    }
    return -1;
}

void surf_edge_lookup_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<SurfEdgeLookupArgs*>(raw_p);
    const int64_t lo = (a->n_tris * tid) / nt;
    const int64_t hi = (a->n_tris * (tid + 1)) / nt;
    const int32_t* __restrict indptr = a->indptr;
    const int32_t* __restrict indices = a->indices;
    const int64_t* __restrict tris = a->tris;
    const int32_t* __restrict tfids = a->tri_fids;
    int32_t* __restrict te3 = a->tri_e3;
    SurfFnKeyFid* __restrict kf = a->kf;
    bool bad = false;
    for (int64_t t = lo; t < hi; ++t) {
        const int32_t v0 = static_cast<int32_t>(tris[3 * t + 0]);
        const int32_t v1 = static_cast<int32_t>(tris[3 * t + 1]);
        const int32_t v2 = static_cast<int32_t>(tris[3 * t + 2]);
        const int32_t e0 = csr_find_edge(indptr, indices, v0, v1);
        const int32_t e1 = csr_find_edge(indptr, indices, v1, v2);
        const int32_t e2 = csr_find_edge(indptr, indices, v2, v0);
        if ((e0 | e1 | e2) < 0) bad = true;
        te3[3 * t + 0] = e0;
        te3[3 * t + 1] = e1;
        te3[3 * t + 2] = e2;
        uint32_t s0 = static_cast<uint32_t>(v0), s1 = static_cast<uint32_t>(v1), s2 = static_cast<uint32_t>(v2);
        sort3(s0, s1, s2);
        kf[t] = {(static_cast<int64_t>(s0) << 42) | (static_cast<int64_t>(s1) << 21) | static_cast<int64_t>(s2), tfids[t]};
    }
    if (bad) a->err_flag->store(1, std::memory_order_relaxed);
}

struct SurfFaceDedupArgs {
    SurfFnState* st;
    const int64_t* tris;
    const int32_t* tri_e3;
    const int32_t* f_off;
    const int32_t* f_tris;
    const int32_t* f_order;
    int32_t max_fid;
    std::atomic<int32_t>* next_idx;
};

void surf_face_dedup_worker(void* raw_p, int tid, int nt) {
    (void)tid; (void)nt;
    auto* a = static_cast<SurfFaceDedupArgs*>(raw_p);
    while (true) {
        const int32_t idx = a->next_idx->fetch_add(1, std::memory_order_relaxed);
        if (idx >= a->max_fid) break;
        const int32_t f = a->f_order[idx];
        const int32_t p0 = a->f_off[f], p1 = a->f_off[f + 1];
        const int32_t cnt = p1 - p0;
        if (cnt <= 0) continue;
        auto& fc = a->st->f_corners[static_cast<size_t>(f)];
        auto& fe = a->st->f_edges[static_cast<size_t>(f)];
        fc.resize(static_cast<size_t>(cnt) * 3);
        fe.resize(static_cast<size_t>(cnt) * 3);
        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t t = a->f_tris[p0 + k];
            fc[3 * k + 0] = static_cast<int32_t>(a->tris[3 * static_cast<int64_t>(t) + 0]);
            fc[3 * k + 1] = static_cast<int32_t>(a->tris[3 * static_cast<int64_t>(t) + 1]);
            fc[3 * k + 2] = static_cast<int32_t>(a->tris[3 * static_cast<int64_t>(t) + 2]);
            fe[3 * k + 0] = a->tri_e3[3 * static_cast<int64_t>(t) + 0];
            fe[3 * k + 1] = a->tri_e3[3 * static_cast<int64_t>(t) + 1];
            fe[3 * k + 2] = a->tri_e3[3 * static_cast<int64_t>(t) + 2];
        }
        std::sort(fc.begin(), fc.end());
        fc.erase(std::unique(fc.begin(), fc.end()), fc.end());
        std::sort(fe.begin(), fe.end());
        fe.erase(std::unique(fe.begin(), fe.end()), fe.end());
    }
}

struct SurfKfSortArgs {
    SurfFnKeyFid* kf;
    int64_t n;
};

void surf_kf_sort_worker(void* raw_p, int tid, int nt) {
    auto* a = static_cast<SurfKfSortArgs*>(raw_p);
    const int64_t lo = (a->n * tid) / nt;
    const int64_t hi = (a->n * (tid + 1)) / nt;
    std::sort(a->kf + lo, a->kf + hi, [](const SurfFnKeyFid& x, const SurfFnKeyFid& y) {
        return x.key < y.key;
    });
}

}  // namespace

FM_API int fm_surf_face_nodes_phase1(
    int64_t n4,
    const int32_t* indptr,
    const int32_t* indices,
    const int64_t* tris,
    const int32_t* tri_fids,
    int64_t n_tris,
    int32_t max_fid,
    int64_t* out_tot_fn,
    int64_t* out_tot_e,
    void** out_state
) {
    FM_TRY
    *out_state = nullptr;
    *out_tot_fn = 0;
    *out_tot_e = 0;
    if (n_tris <= 0 || max_fid <= 0 || n4 <= 0 || n4 >= (1LL << 21)) return 0;

    auto* st = new SurfFnState();

    FmOwn own_(st);
    st->n4 = n4;
    st->n_tris = n_tris;
    st->max_fid = max_fid;
    st->kf.resize(static_cast<size_t>(n_tris));
    std::unique_ptr<int32_t[]> tri_e3(new int32_t[static_cast<size_t>(n_tris) * 3]);

    std::atomic<int> err_flag{0};
    SurfEdgeLookupArgs la{indptr, indices, tris, tri_fids, n_tris, tri_e3.get(), st->kf.data(), &err_flag};
    const int nt = (n_tris >= 4096) ? pool().effective_threads() : 1;
    pool().run(nt, &surf_edge_lookup_worker, &la);
    if (err_flag.load(std::memory_order_relaxed) != 0) {
        return 0;
    }

    // Bucket triangles by CAD face id
    std::vector<int32_t> f_off(static_cast<size_t>(max_fid) + 2, 0);
    for (int64_t t = 0; t < n_tris; ++t) {
        const int32_t f = tri_fids[t];
        if (f >= 1 && f <= max_fid) ++f_off[static_cast<size_t>(f) + 1];
    }
    for (int32_t f = 0; f <= max_fid; ++f) f_off[static_cast<size_t>(f) + 1] += f_off[static_cast<size_t>(f)];
    std::vector<int32_t> cur(f_off.begin(), f_off.begin() + static_cast<size_t>(max_fid) + 1);
    std::vector<int32_t> f_tris(static_cast<size_t>(f_off[static_cast<size_t>(max_fid) + 1]));
    for (int64_t t = 0; t < n_tris; ++t) {
        const int32_t f = tri_fids[t];
        if (f >= 1 && f <= max_fid) f_tris[static_cast<size_t>(cur[static_cast<size_t>(f)]++)] = static_cast<int32_t>(t);
    }

    // LPT schedule faces largest-first so huge planar faces never serialize on one thread
    std::vector<int32_t> f_order(static_cast<size_t>(max_fid));
    for (int32_t i = 0; i < max_fid; ++i) f_order[static_cast<size_t>(i)] = i + 1;
    std::sort(f_order.begin(), f_order.end(), [&](int32_t a, int32_t b) {
        return (f_off[static_cast<size_t>(a) + 1] - f_off[static_cast<size_t>(a)]) >
               (f_off[static_cast<size_t>(b) + 1] - f_off[static_cast<size_t>(b)]);
    });

    st->f_corners.resize(static_cast<size_t>(max_fid) + 1);
    st->f_edges.resize(static_cast<size_t>(max_fid) + 1);
    std::atomic<int32_t> next_idx{0};
    SurfFaceDedupArgs da{st, tris, tri_e3.get(), f_off.data(), f_tris.data(), f_order.data(), max_fid, &next_idx};
    const int nt_f = (n_tris >= 4096 && max_fid >= 2) ? std::min(pool().effective_threads(), static_cast<int>(max_fid)) : 1;
    pool().run(nt_f, &surf_face_dedup_worker, &da);

    if (n_tris >= 8192 && nt > 1) {
        SurfKfSortArgs sa{st->kf.data(), n_tris};
        pool().run(nt, &surf_kf_sort_worker, &sa);
        std::vector<SurfFnKeyFid> tmp_kf(static_cast<size_t>(n_tris));
        std::vector<int64_t> bounds(static_cast<size_t>(nt) + 1);
        for (int t = 0; t <= nt; ++t) bounds[static_cast<size_t>(t)] = (n_tris * t) / nt;
        SurfFnKeyFid* src = st->kf.data();
        SurfFnKeyFid* dst = tmp_kf.data();
        int nruns = nt;
        while (nruns > 1) {
            int next_runs = 0;
            std::vector<int64_t> next_bounds;
            next_bounds.reserve(static_cast<size_t>(nruns) / 2 + 2);
            next_bounds.push_back(0);
            for (int r = 0; r < nruns; r += 2) {
                if (r + 1 < nruns) {
                    std::merge(
                        src + bounds[static_cast<size_t>(r)], src + bounds[static_cast<size_t>(r + 1)],
                        src + bounds[static_cast<size_t>(r + 1)], src + bounds[static_cast<size_t>(r + 2)],
                        dst + bounds[static_cast<size_t>(r)],
                        [](const SurfFnKeyFid& x, const SurfFnKeyFid& y) { return x.key < y.key; }
                    );
                    next_bounds.push_back(bounds[static_cast<size_t>(r + 2)]);
                } else {
                    std::memcpy(
                        dst + bounds[static_cast<size_t>(r)],
                        src + bounds[static_cast<size_t>(r)],
                        static_cast<size_t>(bounds[static_cast<size_t>(r + 1)] - bounds[static_cast<size_t>(r)]) * sizeof(SurfFnKeyFid)
                    );
                    next_bounds.push_back(bounds[static_cast<size_t>(r + 1)]);
                }
                ++next_runs;
            }
            std::swap(src, dst);
            bounds = std::move(next_bounds);
            nruns = next_runs;
        }
        if (src != st->kf.data()) st->kf.swap(tmp_kf);
    } else {
        std::sort(st->kf.begin(), st->kf.end(), [](const SurfFnKeyFid& x, const SurfFnKeyFid& y) {
            return x.key < y.key;
        });
    }

    int64_t tot_fn = 0, tot_e = 0;
    for (int32_t f = 1; f <= max_fid; ++f) {
        tot_fn += static_cast<int64_t>(st->f_corners[static_cast<size_t>(f)].size() + st->f_edges[static_cast<size_t>(f)].size());
        tot_e += static_cast<int64_t>(st->f_edges[static_cast<size_t>(f)].size());
    }
    *out_tot_fn = tot_fn;
    *out_tot_e = tot_e;
    *out_state = own_.release();
    return 1;
    FM_CATCH(-1)
}

FM_API void fm_surf_face_nodes_phase2(
    void* state_ptr,
    int64_t* fn_ptr,
    int64_t* fn_nodes,
    int64_t* e_ptr,
    int32_t* e_out,
    int64_t* fid_keys,
    int32_t* fid_vals
) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<SurfFnState*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    const int64_t n4 = st->n4;
    int64_t fn_pos = 0, e_pos = 0;
    fn_ptr[0] = 0; e_ptr[0] = 0;
    for (int32_t f = 1; f <= st->max_fid; ++f) {
        fn_ptr[f] = fn_pos;
        e_ptr[f] = e_pos;
        for (int32_t c : st->f_corners[static_cast<size_t>(f)]) fn_nodes[fn_pos++] = static_cast<int64_t>(c);
        for (int32_t e : st->f_edges[static_cast<size_t>(f)]) {
            fn_nodes[fn_pos++] = n4 + static_cast<int64_t>(e);
            e_out[e_pos++] = e;
        }
    }
    fn_ptr[st->max_fid + 1] = fn_pos;
    e_ptr[st->max_fid + 1] = e_pos;

    const int64_t nt = st->n_tris;
    for (int64_t t = 0; t < nt; ++t) {
        fid_keys[t] = st->kf[static_cast<size_t>(t)].key;
        fid_vals[t] = st->kf[static_cast<size_t>(t)].fid;
    }
    FM_CATCH()
}

// ---------------------------------------------------------------------------
// 23. Round 14: Single-pass SIMD bbox diagonal + fused conn_emit_eq_step_fmt
// ---------------------------------------------------------------------------
FM_API double fm_bbox_diag(const double* X, int64_t n) {
    FM_TRY
    if (n <= 0 || !X) return 0.0;
    const int nt = (n >= 32768) ? pool().effective_threads() : 1;
    struct BBoxArgs { const double* X; int64_t n; double lo[16][3]; double hi[16][3]; };
    BBoxArgs a;
    a.X = X; a.n = n;
    const int ntu = std::min(nt, 16);
    pool().run(ntu, [](void* raw, int tid, int nthreads) {
        auto* p = static_cast<BBoxArgs*>(raw);
        const int64_t lo = (p->n * tid) / nthreads;
        const int64_t hi = (p->n * (tid + 1)) / nthreads;
        const double* Xp = p->X;
        double x0 = Xp[3 * lo + 0], y0 = Xp[3 * lo + 1], z0 = Xp[3 * lo + 2];
        double x1 = x0, y1 = y0, z1 = z0;
        for (int64_t i = lo + 1; i < hi; ++i) {
            const double x = Xp[3 * i + 0], y = Xp[3 * i + 1], z = Xp[3 * i + 2];
            if (x < x0) x0 = x; else if (x > x1) x1 = x;
            if (y < y0) y0 = y; else if (y > y1) y1 = y;
            if (z < z0) z0 = z; else if (z > z1) z1 = z;
        }
        p->lo[tid][0] = x0; p->lo[tid][1] = y0; p->lo[tid][2] = z0;
        p->hi[tid][0] = x1; p->hi[tid][1] = y1; p->hi[tid][2] = z1;
    }, &a);
    double x0 = a.lo[0][0], y0 = a.lo[0][1], z0 = a.lo[0][2];
    double x1 = a.hi[0][0], y1 = a.hi[0][1], z1 = a.hi[0][2];
    for (int t = 1; t < ntu; ++t) {
        if (a.lo[t][0] < x0) x0 = a.lo[t][0]; if (a.hi[t][0] > x1) x1 = a.hi[t][0];
        if (a.lo[t][1] < y0) y0 = a.lo[t][1]; if (a.hi[t][1] > y1) y1 = a.hi[t][1];
        if (a.lo[t][2] < z0) z0 = a.lo[t][2]; if (a.hi[t][2] > z1) z1 = a.hi[t][2];
    }
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
    FM_CATCH(std::numeric_limits<double>::quiet_NaN())
}

// Fused emit_terms + eq_step + ASCII format in one zero-alloc C++ call per distributing DOF
FM_API int64_t fm_conn_emit_eq_fmt(
    const int64_t* ids,
    const double* wt,
    const double* at,
    const double* c,
    const double* C,
    const double* thr,
    int64_t K,
    int dof,
    int64_t n_mesh,
    const uint8_t* blocked_u8,
    uint8_t* dep_u8,
    const uint8_t* near_u8,
    const int64_t* ecnt,
    char* out_buf,
    int64_t buf_cap,
    int64_t* out_pick_node_0b,
    int32_t* out_pick_dof_0b,
    int64_t* out_k_terms
) {
    FM_TRY
    EqReducer& red = eq_red();
    const size_t cap_t = static_cast<size_t>(K) * 3;
    if (red.tmp_n.size() < cap_t) {
        red.tmp_n.resize(cap_t);
        red.tmp_d.resize(cap_t);
        red.tmp_c.resize(cap_t);
    }
    if (red.em_n.size() < cap_t) {
        red.em_n.resize(cap_t); red.em_d.resize(cap_t); red.em_c.resize(cap_t);
    }
    const int64_t k = fm_conn_emit_terms(
        ids, wt, at, c, C, thr, K, dof,
        red.em_n.data(), red.em_d.data(), red.em_c.data()
    );
    *out_k_terms = k;
    int64_t k2 = 0, pick_idx = -1;
    const int ok = fm_eq_step(
        red.em_n.data(), red.em_d.data(), red.em_c.data(), k, n_mesh,
        blocked_u8, dep_u8, near_u8, (k >= 300) ? ecnt : nullptr,
        red.tmp_n.data(), red.tmp_d.data(), red.tmp_c.data(), &k2, &pick_idx
    );
    if (ok < 0) return -3;  // a term out of range
    return ok ? format_picked(red, k2, pick_idx, out_buf, buf_cap, out_pick_node_0b, out_pick_dof_0b) : 0;
    FM_CATCH(-1)
}

}  // extern "C"
