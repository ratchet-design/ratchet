// Worker threads for loops over faces: started at the first use, asleep between the loops.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#undef near
#undef far
#undef small
#else
#include <condition_variable>
#include <mutex>
#include <thread>
#endif

namespace fms {

class Pool {
public:
    static Pool& get() { static Pool* p = new Pool; return *p; }  // never taken down: the threads end with the process

    int threads() const { return most; }

    // fn(i) for i = 0..n-1 in any order, the caller works too. A second caller at the same time gets no help.
    template <class Fn> void each(int n, const Fn& fn) {
        std::atomic<int> next{0};
        std::atomic<bool> failed{false};
        std::exception_ptr err;
        auto work = [&] {
            for (int i; (i = next.fetch_add(1)) < n;) {
                try { fn(i); } catch (...) { if (!failed.exchange(true)) err = std::current_exception(); next = n; }
            }
        };
        if (n < 2 || most < 2 || busy.exchange(true)) work();
        else {
            start(n - 1, [](void* a) { (*(decltype(work)*)a)(); }, &work);
            work();
            wait();
            busy = false;
        }
        if (err) std::rethrow_exception(err);
    }

private:
    using Job = void (*)(void*);
    int most = 1, have = 0;            // threads wanted (the caller is one), threads running
    std::atomic<bool> busy{false};
    int open = 0, active = 0;          // helpers that may still take the job, helpers at work
    Job job = nullptr; void* arg = nullptr;

#ifdef _WIN32
    SRWLOCK mu = SRWLOCK_INIT; CONDITION_VARIABLE go = CONDITION_VARIABLE_INIT, done = CONDITION_VARIABLE_INIT;
    void lock() { AcquireSRWLockExclusive(&mu); }
    void unlock() { ReleaseSRWLockExclusive(&mu); }
    void sleep(CONDITION_VARIABLE& c) { SleepConditionVariableSRW(&c, &mu, INFINITE, 0); }
    static void wake(CONDITION_VARIABLE& c) { WakeAllConditionVariable(&c); }
    static unsigned __stdcall entry(void* p) { ((Pool*)p)->serve(); return 0; }
    bool spawn() { uintptr_t h = _beginthreadex(nullptr, 0, &Pool::entry, this, 0, nullptr); if (h) CloseHandle((HANDLE)h); return h != 0; }
    static int cpus() { SYSTEM_INFO s; GetSystemInfo(&s); return (int)s.dwNumberOfProcessors; }
#else
    std::mutex mu; std::condition_variable go, done;
    void lock() { mu.lock(); }
    void unlock() { mu.unlock(); }
    void sleep(std::condition_variable& c) { std::unique_lock<std::mutex> l(mu, std::adopt_lock); c.wait(l); l.release(); }
    static void wake(std::condition_variable& c) { c.notify_all(); }
    bool spawn() { try { std::thread([this] { serve(); }).detach(); return true; } catch (...) { return false; } }
    static int cpus() { return (int)std::thread::hardware_concurrency(); }
#endif

    Pool() {
        const int c = cpus();
        most = std::max(1, std::min(8, c >= 8 ? c / 2 : c));
    }
    void start(int n, Job j, void* a) {
        n = std::min(n, most - 1);
        lock();
        while (have < n && spawn()) ++have;
        open = std::min(n, have); job = j; arg = a;
        unlock();
        wake(go);
    }
    void wait() {
        lock();
        open = 0;  // whoever has not started yet need not
        while (active > 0) sleep(done);
        unlock();
    }
    void serve() {
        lock();
        for (;;) {
            while (open <= 0) sleep(go);
            --open; ++active;
            Job j = job; void* a = arg;
            unlock();
            j(a);
            lock();
            if (--active == 0) wake(done);
        }
    }
};

}  // namespace fms
