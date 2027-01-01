// Outer conjugate gradient in float64 that keeps its scalars on the device. OpenCL C 1.2 + cl_khr_fp64.
//
// sc double[8], the device scalars:  sc[0] = r.z of the previous iteration, sc[1] = p.Ap,
//                                    sc[2] = r.r (the host reads this one to test convergence), sc[3] = r.z
// One iteration, all launches, no host read:
//   z = M r                                   (preconditioner, other kernels)
//   dot_part(r, z) -> reduce_stage -> reduce_final(slot 3)
//   cg_xpay:    p = z + (sc[3] / sc[0]) p     (first iteration: p = 0 and sc[0] = 1)
//   sc_move(0 <- 3)
//   Ap = A p                                  (operator, other kernels)
//   dot_part(p, Ap) -> reduce_stage -> reduce_final(slot 1)
//   cg_update:  x += a p, r -= a Ap with a = sc[0] / sc[1], partial sums of r.r
//   reduce_stage -> reduce_final(slot 2)
// Reductions: G work items, item t handles the entries t, t+G, t+2G, ... and writes part[t].
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// part[t] = sum of x[i] y[i] over i = t (mod G).          Global size G.
__kernel void dot_part(const int n, const int G, __global const double *x, __global const double *y, __global double *part)
{
    const int t = (int)get_global_id(0);
    double s = 0;
    for (int i = t; i < n; i += G) s += x[i] * y[i];
    part[t] = s;
}

// out[t] = sum of in[i] over i = t (mod G), i < nin.       Global size G.
__kernel void reduce_stage(const int nin, const int G, __global const double *in, __global double *out)
{
    const int t = (int)get_global_id(0);
    double s = 0;
    for (int i = t; i < nin; i += G) s += in[i];
    out[t] = s;
}

// sc[slot] = sum of in[0 .. nin).                          Global size 1.
__kernel void reduce_final(const int nin, const int slot, __global const double *in, __global double *sc)
{
    double s = 0;
    for (int i = 0; i < nin; i++) s += in[i];
    sc[slot] = s;
}

// p = z + (sc[3] / sc[0]) p.                               Global size n.
__kernel void cg_xpay(__global const double *sc, __global const double *z, __global double *p)
{
    const size_t i = get_global_id(0);
    p[i] = z[i] + (sc[3] / sc[0]) * p[i];
}

// sc[dst] = sc[src].                                       Global size 1.
__kernel void sc_move(const int dst, const int src, __global double *sc) { sc[dst] = sc[src]; }

// Energy-norm bookkeeping of the step about to be taken (Hestenes-Stiefel): g = a r.z = sc[0]^2 / sc[1] is |x_k - x_k-1|_A^2.
// sc[4] += g (|x_k|_A^2 so far), sc[6] = g of the step before, sc[7] = g.     Global size 1.
__kernel void cg_energy(__global double *sc) { const double g = sc[0] * sc[0] / sc[1]; sc[4] += g; sc[6] = sc[7]; sc[7] = g; }

// x += a p, r -= a q with a = sc[0] / sc[1]; part[t] = partial sum of r.r.      Global size G.
__kernel void cg_update(const int n, const int G, __global const double *sc, __global const double *p, __global const double *q,
                        __global double *x, __global double *r, __global double *part)
{
    const int t = (int)get_global_id(0);
    const double a = sc[0] / sc[1];
    double s = 0;
    for (int i = t; i < n; i += G) {
        x[i] += a * p[i];
        const double ri = r[i] - a * q[i];
        r[i] = ri;
        s += ri * ri;
    }
    part[t] = s;
}

// Precision changes between the float64 outer loop and a float32 preconditioner. Global size n.
__kernel void to_float(__global const double *src, __global float *dst) { const size_t i = get_global_id(0); dst[i] = (float)src[i]; }
__kernel void to_double(__global const float *src, __global double *dst) { const size_t i = get_global_id(0); dst[i] = (double)src[i]; }
__kernel void copy_double(__global const double *src, __global double *dst) { const size_t i = get_global_id(0); dst[i] = src[i]; }

// Residual replacement (float32 operator in the recurrence, round 8): r = b - q with q = A x in float64; part[t] = partial sum of r.r.   Global size G.
__kernel void cg_resid(const int n, const int G, __global const double *b, __global const double *q, __global double *r, __global double *part)
{
    const int t = (int)get_global_id(0);
    double s = 0;
    for (int i = t; i < n; i += G) {
        const double ri = b[i] - q[i];
        r[i] = ri;
        s += ri * ri;
    }
    part[t] = s;
}
