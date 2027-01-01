// Vector kernels for the CG loop. OpenCL C 1.2 feature level.
// Build with -DUSE_DOUBLE for float64 (needs cl_khr_fp64), without it for float32.
// All vectors are plain contiguous arrays of `real`, length n.
//
// Reductions (dot, cg_update) use G work items; item t handles entries t, t+G, t+2G, ...
// so neighbouring work items read neighbouring addresses. Each item writes one partial sum
// to part[t] (length G); the host (or a second pass) adds the G partials.
#ifdef USE_DOUBLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
#else
typedef float real;
#endif

__kernel void noop(__global real *y) { }

// y += a x          global size n
__kernel void axpy(const real a, __global const real *x, __global real *y)
{
    const size_t i = get_global_id(0);
    y[i] += a * x[i];
}

// part[t] = sum x[i] y[i] over i = t (mod G)          global size G
__kernel void dot_strided(const int n, const int G, __global const real *x, __global const real *y, __global real *part)
{
    const int t = (int)get_global_id(0);
    real s = 0;
    for (int i = t; i < n; i += G) s += x[i] * y[i];
    part[t] = s;
}

// Fused CG update: x += alpha p, r -= alpha q, part[t] = partial sum of r.r          global size G
__kernel void cg_update(const int n, const int G, const real alpha, __global const real *p, __global const real *q,
                        __global real *x, __global real *r, __global real *part)
{
    const int t = (int)get_global_id(0);
    real s = 0;
    for (int i = t; i < n; i += G) {
        x[i] += alpha * p[i];
        const real ri = r[i] - alpha * q[i];
        r[i] = ri;
        s += ri * ri;
    }
    part[t] = s;
}
