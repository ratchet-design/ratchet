// The symmetric solves of the heat solver (host: ocl/ocl_thermal.cpp): conduction and capacity of tet10 elements with one unknown a node,
// conjugate gradients and the p-multigrid cycle down to the corner nodes.
// Built twice: float (everything) and, with -DDP, double (the elements only, for the true residual).
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define WG 64      // work-group of every kernel, elements of a patch, rows of a slice
#define PN 640     // nodes a patch can have
#ifdef DP
typedef double T;
#else
typedef float T;
#endif

// ------------------------------------------------------------------ elements
// The four Gauss points of a tet10 (th_tet10_apply_vec in src/thermal_kernel.h, the same numbers)
#define GA 0.5854101966249685
#define GB 0.1381966011250105
#define GB4 ((T)(4 * GB))
#define CB4 ((T)(4 * GB - 1))
#define S4 ((T)(4 * (GA - GB)))
#define NCB ((T)(GB * (2 * GB - 1)))
#define NMA ((T)(4 * GA * GB))
#define NMB ((T)(4 * GB * GB))
#define DN_C ((T)(GA * (2 * GA - 1) - GB * (2 * GB - 1)))
#define DN_M ((T)(4 * GA * GB - 4 * GB * GB))

#define GEN 0
#define AFF 1
#define ISO 2

// One Gauss point: p, q0, q1, q2 = the forces on the four corners of its small tetrahedron
#define GP(g, ua, ub, uc, ud) { \
    const T r0 = rb0 + S4 * (ub - ua), r1 = rb1 + S4 * (uc - ua), r2 = rb2 + S4 * (ud - ua); \
    const int o = MODE == GEN ? 6 * g : 0; \
    q0 = m[o] * r0 + m[o + 1] * r1 + m[o + 2] * r2; \
    q1 = m[o + 1] * r0 + m[o + 3] * r1 + m[o + 4] * r2; \
    q2 = m[o + 2] * r0 + m[o + 4] * r1 + m[o + 5] * r2; \
    if (MODE == ISO) { q0 *= k[g]; q1 *= k[g]; q2 *= k[g]; } \
    p = -(q0 + q1 + q2); ps1 += q0; ps2 += q1; ps3 += q2; }

// Patch p: 64 elements, an item each. pn: its nodes, ~node where other patches have the node too; the sums of those go to `slot`, which
// sum_shared adds up. nref, refs: where in lf the forces on a node stand.
__attribute__((always_inline)) static inline void patch_apply(const int MODE, const int CAP, __global const int *restrict pptr, __global const int *restrict pn,
    __global const uint *restrict nref, __global const ushort *restrict conn, __global const ushort *restrict refs, __global const T *restrict M,
    __global const T *restrict K, __global const T *restrict C, __global const T *restrict x, __global T *restrict y, __global T *restrict slot,
    const int p0, const T inv_dt, const T cmin, __local T *restrict lx, __local T *restrict lf)
{
    const int g = (int)get_group_id(0), l = (int)get_local_id(0), pa = p0 + g, lo = pptr[pa], n = pptr[pa + 1] - lo;
    for (int j = l; j < n; j += WG) { const int v = pn[lo + j]; lx[j] = x[v < 0 ? ~v : v]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    T u[10], f[10], m[24], k[4], c[4];
    __global const ushort *cn = conn + (size_t)pa * PN + l;
    for (int a = 0; a < 10; a++) u[a] = lx[cn[a * WG]];
    const int nm = MODE == GEN ? 24 : 6;
    __global const T *mp = M + (size_t)g * nm * WG + l;
    for (int i = 0; i < nm; i++) m[i] = mp[i * WG];
    if (MODE == ISO) for (int i = 0; i < 4; i++) k[i] = K[((size_t)g * 4 + i) * WG + l];

    const T s0 = u[4] + u[6] + u[7], s1 = u[4] + u[5] + u[8], s2 = u[5] + u[6] + u[9], s3 = u[7] + u[8] + u[9];
    if (CAP) { // the capacity at the four points times the temperature there
        const T tb = NCB * (u[0] + u[1] + u[2] + u[3]) + (T)0.5 * NMB * (s0 + s1 + s2 + s3);
        if (MODE == AFF) c[0] = c[1] = c[2] = c[3] = inv_dt * C[(size_t)g * WG + l];
        else for (int i = 0; i < 4; i++) c[i] = inv_dt * fmax(C[((size_t)g * 4 + i) * WG + l], cmin);
        c[0] *= tb + DN_C * u[0] + DN_M * s0;
        c[1] *= tb + DN_C * u[1] + DN_M * s1;
        c[2] *= tb + DN_C * u[2] + DN_M * s2;
        c[3] *= tb + DN_C * u[3] + DN_M * s3;
    }
    const T b0 = CB4 * u[0] + GB4 * s0, rb0 = (CB4 * u[1] + GB4 * s1) - b0, rb1 = (CB4 * u[2] + GB4 * s2) - b0, rb2 = (CB4 * u[3] + GB4 * s3) - b0;
    T ps1 = 0, ps2 = 0, ps3 = 0, p, q0, q1, q2;
    GP(0, u[0], u[4], u[6], u[7]) f[0] = p; f[4] = q0; f[6] = q1; f[7] = q2;
    GP(1, u[4], u[1], u[5], u[8]) f[4] += p; f[1] = q0; f[5] = q1; f[8] = q2;
    GP(2, u[6], u[5], u[2], u[9]) f[6] += p; f[5] += q0; f[2] = q1; f[9] = q2;
    GP(3, u[7], u[8], u[9], u[3]) f[7] += p; f[8] += q0; f[9] += q1; f[3] = q2;
    const T ps0 = -(ps1 + ps2 + ps3), t01 = GB4 * (ps0 + ps1), t12 = GB4 * (ps1 + ps2), t20 = GB4 * (ps2 + ps0);
    f[0] = S4 * f[0] + CB4 * ps0; f[1] = S4 * f[1] + CB4 * ps1; f[2] = S4 * f[2] + CB4 * ps2; f[3] = S4 * f[3] + CB4 * ps3;
    f[4] = S4 * f[4] + t01; f[9] = S4 * f[9] - t01;
    f[5] = S4 * f[5] + t12; f[7] = S4 * f[7] - t12;
    f[6] = S4 * f[6] + t20; f[8] = S4 * f[8] - t20;
    if (CAP) {
        const T vs = c[0] + c[1] + c[2] + c[3], vc = NCB * vs, vm = NMB * vs, va = NMA * vs;
        const T d01 = DN_M * (c[0] + c[1]), d12 = DN_M * (c[1] + c[2]), d20 = DN_M * (c[2] + c[0]);
        for (int a = 0; a < 4; a++) f[a] += vc + DN_C * c[a];
        f[4] += vm + d01; f[9] += va - d01; f[5] += vm + d12; f[7] += va - d12; f[6] += vm + d20; f[8] += va - d20;
    }
    for (int a = 0; a < 10; a++) lf[a * WG + l] = f[a];
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const ushort *rf = refs + (size_t)pa * PN;
    for (int j = l; j < n; j += WG) {
        const uint r = nref[lo + j], from = r & 0xffffu, to = from + (r >> 16);
        T s = 0;
        for (uint i = from; i < to; i++) s += lf[rf[i]];
        const int v = pn[lo + j];
        if (v < 0) slot[lo + j] = s; else y[v] = s;
    }
}
#define PATCH(name, MODE, CAP) \
__kernel __attribute__((reqd_work_group_size(WG, 1, 1))) void name(__global const int *restrict pptr, __global const int *restrict pn, \
    __global const uint *restrict nref, __global const ushort *restrict conn, __global const ushort *restrict refs, __global const T *restrict M, \
    __global const T *restrict K, __global const T *restrict C, __global const T *restrict x, __global T *restrict y, __global T *restrict slot, \
    const int p0, const double inv_dt, const double cmin) \
{ \
    __local T lx[PN], lf[PN]; \
    patch_apply(MODE, CAP, pptr, pn, nref, conn, refs, M, K, C, x, y, slot, p0, (T)inv_dt, (T)cmin, lx, lf); \
}
PATCH(gen_k, GEN, 0)
PATCH(gen_kc, GEN, 1)
PATCH(aff_k, AFF, 0)
PATCH(aff_kc, AFF, 1)
PATCH(iso_k, ISO, 0)
PATCH(iso_kc, ISO, 1)

// The nodes of several patches, and those of none
__kernel __attribute__((reqd_work_group_size(WG, 1, 1))) void sum_shared(__global const int *restrict sn, __global const int *restrict sptr, __global const int *restrict sref,
    __global const T *restrict slot, __global T *restrict y, const int n)
{
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    T s = 0;
    for (int k = sptr[i]; k < sptr[i + 1]; k++) s += slot[sref[k]];
    y[sn[i]] = s;
}

// Films, radiating faces, ties and gaps: rows of a sparse matrix
__kernel __attribute__((reqd_work_group_size(WG, 1, 1))) void add_rows(__global const int *restrict row, __global const int *restrict ptr, __global const int *restrict col,
    __global const T *restrict val, __global const T *restrict x, __global T *restrict y, const int n)
{
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    T s = 0;
    for (int k = ptr[i]; k < ptr[i + 1]; k++) s += val[k] * x[col[k]];
    y[row[i]] += s;
}

#ifndef DP
#define KERNEL __kernel __attribute__((reqd_work_group_size(WG, 1, 1)))

KERNEL void to_float(__global const double *restrict a, __global float *restrict b, const double least, const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) b[i] = (float)fmax(a[i], least);
}

// ------------------------------------------------------------------ sums: 128 groups with a part each, added up by a kernel of one item or the host
#define NG 128
#define EACH(i, n) const int lo_ = (int)((long)(n) * get_group_id(0) / NG), hi_ = (int)((long)(n) * (get_group_id(0) + 1) / NG); \
    for (int i = lo_ + (int)get_local_id(0); i < hi_; i += WG)
#define KEEP(k, v) { l_[get_local_id(0)] = v; barrier(CLK_LOCAL_MEM_FENCE); \
    if (get_local_id(0) == 0) { double s_ = 0; for (int j_ = 0; j_ < WG; j_++) s_ += l_[j_]; part[(k) * NG + get_group_id(0)] = s_; } \
    barrier(CLK_LOCAL_MEM_FENCE); }
#define KEEP_MAX(k, v) { l_[get_local_id(0)] = v; barrier(CLK_LOCAL_MEM_FENCE); \
    if (get_local_id(0) == 0) { double s_ = 0; for (int j_ = 0; j_ < WG; j_++) s_ = fmax(s_, l_[j_]); part[(k) * NG + get_group_id(0)] = s_; } \
    barrier(CLK_LOCAL_MEM_FENCE); }
static inline double total(__global const double *part, int k) { double s = 0; for (int g = 0; g < NG; g++) s += part[k * NG + g]; return s; }

// The numbers of one inner solve (enum of the host)
enum { STATUS, ITERS, RR0, RR, RZ, ALPHA, BETA, DAD, STOP, STAG, MOST };
enum { RUN = 0, DONE = 1, BROKEN = 2, STUCK = 3, FULL = 4 };

// x = 0, r = b / scale in float32, d = D r
KERNEL void begin(__global const double *restrict b, __global const float *restrict D, __global float *restrict x, __global float *restrict r,
    __global float *restrict d, __global double *restrict part, const double scale, const int n)
{
    __local double l_[WG];
    double r2 = 0, b2 = 0, rm = 0, rz = 0, rr = 0, zm = 0;
    EACH(i, n) {
        const double v = b[i];
        const float di = D[i], f = di != 0 ? (float)(v * scale) : 0.0f, z = di * f;
        x[i] = 0; r[i] = f; d[i] = z;
        b2 += v * v;
        if (di != 0) { r2 += v * v; rm = fmax(rm, fabs(v)); rz += (double)f * z; rr += (double)f * f; zm = fmax(zm, fabs((double)z)); }
        // fmax drops a NaN; r2 keeps it
    }
    KEEP(0, r2) KEEP(1, b2) KEEP_MAX(2, rm) KEEP(3, rz) KEEP(4, rr) KEEP_MAX(5, zm)
}

// d·q and d·r
KERNEL void dots(__global const float *restrict d, __global const float *restrict q, __global const float *restrict r, __global double *restrict part, const int n)
{
    __local double l_[WG];
    double dq = 0, dr = 0;
    EACH(i, n) { const double v = d[i]; dq += v * q[i]; dr += v * r[i]; }
    KEEP(0, dq) KEEP(1, dr)
}
// The step length. A solve that has ended keeps x and r: all steps after it are of length 0
__kernel void length_(__global const double *restrict part, __global double *restrict S)
{
    if (S[STATUS] != RUN) { S[ALPHA] = 0; return; }
    const double dq = total(part, 0), dr = total(part, 1);
    if (!(dq > 0) || !isfinite(dq) || !isfinite(dr)) { S[STATUS] = BROKEN; S[ALPHA] = 0; return; }
    S[DAD] = dq;
    S[ALPHA] = dr / dq;
}
KERNEL void step_(__global const double *restrict S, __global const float *restrict D, __global const float *restrict d, __global const float *restrict q,
    __global float *restrict x, __global float *restrict r, __global double *restrict part, const int n)
{
    __local double l_[WG];
    const float a = (float)S[ALPHA];
    double rr = 0, rz = 0;
    EACH(i, n) {
        const float di = D[i], f = di != 0 ? r[i] - a * q[i] : 0.0f;
        x[i] += a * d[i];
        r[i] = f;
        rr += (double)f * f; rz += (double)f * (di * f);
    }
    KEEP(0, rr) KEEP(1, rz)
}
__kernel void check(__global const double *restrict part, __global double *restrict S)
{
    if (S[STATUS] != RUN) return;
    const double rr = total(part, 0), rz = total(part, 1);
    S[ITERS] += 1;
    if (!isfinite(rr) || !isfinite(rz) || rz < 0.0) { S[STATUS] = BROKEN; return; }
    if (rr <= S[STOP]) S[STATUS] = DONE;
    else if (rr < 4e-10 * S[RR0] && rr >= 0.98 * S[RR]) { S[STAG] += 1; if (S[STAG] >= 2) S[STATUS] = STUCK; }
    else S[STAG] = 0;
    if (S[STATUS] == RUN && S[ITERS] >= S[MOST]) S[STATUS] = FULL;
    S[RR] = rr;
    S[BETA] = S[RZ] > 0.0 ? rz / S[RZ] : 0.0;
    S[RZ] = rz;
}
KERNEL void turn_jacobi(__global const double *restrict S, __global const float *restrict D, __global const float *restrict r, __global float *restrict d, const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) d[i] = D[i] * r[i] + (float)S[BETA] * d[i];
}
// With the multigrid cycle, whose result z does not depend on r in a linear way: d is made orthogonal to the one before
KERNEL void dot_zq(__global const float *restrict z, __global const float *restrict q, __global double *restrict part, const int n)
{
    __local double l_[WG];
    double s = 0;
    EACH(i, n) s += (double)z[i] * q[i];
    KEEP(0, s)
}
__kernel void ortho(__global const double *restrict part, __global double *restrict S) { S[BETA] = -total(part, 0) / S[DAD]; }
KERNEL void turn(__global const double *restrict S, __global const float *restrict z, __global float *restrict d, const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) d[i] = z[i] + (float)S[BETA] * d[i];
}

// ------------------------------------------------------------------ outer steps in float64
KERNEL void add_x(__global const float *restrict xf, __global double *restrict x, const double scale, const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) x[i] += scale * xf[i];
}
KERNEL void residual(__global const double *restrict b, __global const double *restrict w, __global const float *restrict D, __global double *restrict r,
    __global double *restrict part, const int n)
{
    __local double l_[WG];
    double r2 = 0, rm = 0;
    EACH(i, n) { const double v = D[i] != 0 ? b[i] - w[i] : 0.0; r[i] = v; r2 += v * v; rm = fmax(rm, fabs(v)); }
    KEEP(0, r2) KEEP_MAX(1, rm)
}

// ------------------------------------------------------------------ the cycle between tet10 and tet4
KERNEL void smooth0(__global const float *restrict D, __global const float *restrict r, __global float *restrict z, const float om, const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) z[i] = om * (D[i] * r[i]);
}
KERNEL void smooth(__global const float *restrict D, __global const float *restrict r, __global const float *restrict w, __global float *restrict z, const float om, const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) z[i] += om * D[i] * (r[i] - w[i]);
}
KERNEL void to_corners(__global const int *restrict ptr, __global const int *restrict col, __global const float *restrict wt, __global const float *restrict D,
    __global const float *restrict r, __global const float *restrict w, __global float *restrict rc, const int n)
{
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    float s = 0;
    for (int k = ptr[i]; k < ptr[i + 1]; k++) { const int v = col[k]; if (D[v] != 0) s += wt[k] * (r[v] - w[v]); }
    rc[i] = s;
}
KERNEL void from_corners(__global const int *restrict c1, __global const int *restrict c2, __global const float *restrict D, __global const float *restrict e,
    __global float *restrict z, const int n)
{
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    const int a = c1[i];
    if (a >= 0 && D[i] != 0) z[i] += 0.5f * (e[a] + e[c2[i]]);
}
#endif
