// A helper thread with the interface of std::thread whose Windows thread is reused and never ends.
// Windows builds use gcc's win32 thread model. There the thread-local data of an ending thread is freed first and
// libgomp's own cleanup reads and frees through it afterwards: every short-lived thread that ran an OpenMP region
// damaged the heap when it ended (crashes and hangs under --serve). So these threads wait for the next job instead.
#pragma once
#include <omp.h>
#include <type_traits>
#include <exception>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace fs {
class Helper {
    struct Worker {
        std::mutex mu;
        std::condition_variable cv;
        std::function<void()> job; // empty: idle or done
    };
    struct Pool {
        std::mutex mu;
        std::vector<Worker *> idle;
    };
    static Pool &pool()
    {
        static Pool *p = new Pool; // never destroyed: the threads outlive every static object
        return *p;
    }
    static void loop(Worker *w)
    {
        const int threads = omp_get_max_threads(); // what a new thread starts with
        std::unique_lock<std::mutex> lk(w->mu);
        for (;;) {
            w->cv.wait(lk, [w] { return (bool)w->job; });
            lk.unlock();
            w->job();
            // Gives this thread's OpenMP team back, as the end of the thread would: idle teams make libgomp count more
            // threads than cores, and every other team then waits in the slow way.
            omp_pause_resource(omp_pause_soft, omp_get_initial_device());
            omp_set_num_threads(threads);
            lk.lock();
            w->job = nullptr;
            w->cv.notify_all();
        }
    }
    Worker *w = nullptr;

public:
    Helper() = default;
    template <class F, class = std::enable_if_t<!std::is_same_v<std::decay_t<F>, Helper>>> explicit Helper(F &&f)
    {
        Pool &p = pool();
        {
            std::lock_guard<std::mutex> lk(p.mu);
            if (!p.idle.empty()) { w = p.idle.back(); p.idle.pop_back(); }
        }
        if (!w) {
            std::unique_ptr<Worker> nw(new Worker);
            std::thread(loop, nw.get()).detach();
            w = nw.release();
        }
        std::lock_guard<std::mutex> lk(w->mu);
        w->job = std::forward<F>(f);
        w->cv.notify_all();
    }
    Helper(Helper &&o) noexcept : w(std::exchange(o.w, nullptr)) {}
    Helper &operator=(Helper &&o) noexcept
    {
        if (w) std::terminate(); // as std::thread
        w = std::exchange(o.w, nullptr);
        return *this;
    }
    ~Helper() { if (w) std::terminate(); }
    bool joinable() const { return w != nullptr; }
    void join()
    {
        {
            std::unique_lock<std::mutex> lk(w->mu);
            w->cv.wait(lk, [this] { return !w->job; });
        }
        Pool &p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        p.idle.push_back(std::exchange(w, nullptr));
    }
};

struct HelperScope { // joins at the end of the scope
    Helper h;
    ~HelperScope() { if (h.joinable()) h.join(); }
};
} // namespace fs
