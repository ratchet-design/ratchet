// Multigrid level kernels: sparse matvec, Chebyshev-Jacobi smoother, dense coarse solve.
// OpenCL C 1.2. Build with -DUSE_DOUBLE for float64 (needs cl_khr_fp64), without it for float32.
//
// Sparse matrices are scalar CSR: ptr int[rows + 1], col int[nnz], val real[nnz]. The same kernel
// applies level matrices, prolongation, restriction and the constraint matrices T and T'.
//
// Chebyshev-Jacobi on a level (dinv = 1 / diagonal; eigenvalues of dinv A assumed in [lo, hi],
// theta = (hi + lo) / 2, delta = (hi - lo) / 2, sigma = theta / delta, rho_0 = 1 / sigma,
// rho_j = 1 / (2 sigma - rho_{j-1}), c1_j = rho_j rho_{j-1}, c2_j = 2 rho_j / delta):
//   start     x = 0, r = b:   scaled_dinv(1 / theta)           d = dinv r / theta
//   step j    t = A d, then   cheb_update(c1_j, c2_j)          x += d, r -= t, d = c1 d + c2 dinv r
// After a coarse correction e (prolonged into d): t = A d, cheb_update(0, 1 / theta), which adds the
// correction, updates the residual and leaves the first direction of the post-smoothing in d.
// The last post-smoothing step is add (x += d).
#ifdef USE_DOUBLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
#else
typedef float real;
#endif

// y = A x.                                   Global size rows.
__kernel void csr_matvec(__global const int *ptr, __global const int *col, __global const real *val,
                         __global const real *x, __global real *y)
{
    const int r = (int)get_global_id(0);
    // eight partial sums: the gathers of a pass do not wait for one another
    int p = ptr[r]; const int e = ptr[r + 1];
    real s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    for (; p + 7 < e; p += 8) {
        s0 += val[p] * x[col[p]]; s1 += val[p + 1] * x[col[p + 1]]; s2 += val[p + 2] * x[col[p + 2]]; s3 += val[p + 3] * x[col[p + 3]];
        s4 += val[p + 4] * x[col[p + 4]]; s5 += val[p + 5] * x[col[p + 5]]; s6 += val[p + 6] * x[col[p + 6]]; s7 += val[p + 7] * x[col[p + 7]];
    }
    for (; p < e; p++) s0 += val[p] * x[col[p]];
    y[r] = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

// d = c dinv r.                              Global size n.
__kernel void scaled_dinv(const real c, __global const real *dinv, __global const real *r, __global real *d)
{
    const size_t k = get_global_id(0);
    d[k] = c * dinv[k] * r[k];
}

// x += d, r -= t, d = c1 d + c2 dinv r.      Global size n.
__kernel void cheb_update(const real c1, const real c2, __global const real *dinv, __global const real *t,
                          __global real *x, __global real *r, __global real *d)
{
    const size_t k = get_global_id(0);
    const real dk = d[k], rk = r[k] - t[k];
    x[k] += dk;
    r[k] = rk;
    d[k] = c1 * dk + c2 * dinv[k] * rk;
}

// x += d.                                    Global size n.
__kernel void add(__global const real *d, __global real *x) { const size_t k = get_global_id(0); x[k] += d[k]; }

// x = 0.                                     Global size n.
__kernel void zero(__global real *x) { x[get_global_id(0)] = 0; }

// x = Ainv b, Ainv real[n * n] row-major (the inverse of the coarsest matrix).   Global size n.
__kernel void dense_matvec(const int n, __global const real *Ainv, __global const real *b, __global real *x)
{
    const int i = (int)get_global_id(0);
    real s = 0;
    for (int j = 0; j < n; j++) s += Ainv[i * n + j] * b[j];
    x[i] = s;
}

// Rows too long for one work item (the reference and rotation node of a rigid body touch every slave):
// the host leaves them empty in the main matrix and gives them as a second CSR with lptr int[nl + 1],
// lrows int[nl] (the row numbers). Run after csr_matvec on the same y.
// part[S j + t] = sum over the entries t, t + S, t + 2S, ... of long row j.   Global size nl * S.
__kernel void csr_long_part(const int S, __global const int *lptr, __global const int *col, __global const real *val,
                            __global const real *x, __global real *part)
{
    const int g = (int)get_global_id(0), j = g / S;
    real s = 0;
    for (int p = lptr[j] + g % S; p < lptr[j + 1]; p += S) s += val[p] * x[col[p]];
    part[g] = s;
}

// y[lrows[j]] = sum of part[S j .. S j + S).                                  Global size nl.
__kernel void csr_long_final(const int S, __global const int *lrows, __global const real *part, __global real *y)
{
    const int j = (int)get_global_id(0);
    real s = 0;
    for (int t = 0; t < S; t++) s += part[S * j + t];
    y[lrows[j]] = s;
}
