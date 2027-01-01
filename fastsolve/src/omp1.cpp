// A parallel region that gets one thread (`omp parallel ... if (n > FS_PAR_MIN)` on a small model, or --threads 1)
// runs its body directly. libgomp would build and tear down a team of one, and with it Windows semaphores: 5 to 600 us
// per region on a busy PC, hundreds of regions per Krylov iteration. Linked with -Wl,--wrap=GOMP_parallel.
// Outside every region omp_get_thread_num() is 0 and omp_get_num_threads() is 1 (OpenMP 5.0, 3.2.2 and 3.2.4), so the
// body sees the same team of one.
#include <omp.h>

extern "C" {
void __real_GOMP_parallel(void (*fn)(void *), void *data, unsigned num_threads, unsigned flags);
void __wrap_GOMP_parallel(void (*fn)(void *), void *data, unsigned num_threads, unsigned flags)
{
    if ((num_threads == 1 || (num_threads == 0 && omp_get_max_threads() == 1)) && omp_get_level() == 0) fn(data);
    else __real_GOMP_parallel(fn, data, num_threads, flags);
}
}
