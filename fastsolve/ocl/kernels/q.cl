// fastsolve_ocl kernels: rigid body maps, masked gather/restrict, tet10<->tet4 transfers, and tet4 BSR32 AMG smoother.
// Compiled twice: float32 (default) and float64 (-DUSE_DOUBLE).
#ifdef USE_DOUBLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
#else
typedef float real;
#endif

// Offset of an incidence entry (e << 4 | a) in the 30 element forces per element.
#define IQ3(v) (30 * ((v) >> 4) + 3 * ((v) & 15))

// Helper: gather 64-byte-aligned block-scaled int16 element forces for node [p0, pe). inc16 encodes (e << 4) | a.
static inline void gather_i16(const int p0, const int pe, __global const int *inc16, __global const short *fe16, float out[3])
{
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
    int p = p0;
    for (; p + 1 < pe; p += 2) {
        const int ea = inc16[p], eb = inc16[p + 1];
        const int ba = (ea >> 4) << 5, oa = ba + 3 * (ea & 15);
        const int bb = (eb >> 4) << 5, ob = bb + 3 * (eb & 15);
        const float sa = *(__global const float *)(fe16 + ba + 30);
        const float sb = *(__global const float *)(fe16 + bb + 30);
        s0 += sa * (float)fe16[oa]; s1 += sa * (float)fe16[oa + 1]; s2 += sa * (float)fe16[oa + 2];
        t0 += sb * (float)fe16[ob]; t1 += sb * (float)fe16[ob + 1]; t2 += sb * (float)fe16[ob + 2];
    }
    if (p < pe) {
        const int ea = inc16[p], ba = (ea >> 4) << 5, oa = ba + 3 * (ea & 15);
        const float sa = *(__global const float *)(fe16 + ba + 30);
        s0 += sa * (float)fe16[oa]; s1 += sa * (float)fe16[oa + 1]; s2 += sa * (float)fe16[oa + 2];
    }
    out[0] = s0 + t0; out[1] = s1 + t1; out[2] = s2 + t2;
}

// Sum of the value of every item of a work-group into sm[0] (sm: one local double per item, half: half the group size), by
// a tree with a barrier per level or, with USE_SG (OpenCL 2.0 and later), by the built-in sum, which the compiler makes of
// subgroup instructions.
#ifdef USE_SG
#define GROUP_SUM(sm, tid, v, half) { \
        const real group_s = work_group_reduce_add((real)(v)); \
        if (tid == 0) sm[0] = group_s; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }
#else
#define GROUP_SUM(sm, tid, v, half) \
    sm[tid] = (v); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (int off = half; off > 0; off >>= 1) { \
        if (tid < off) sm[tid] += sm[tid + off]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }
#endif
// Helper: gather_i16 for float32 element forces. inc encodes (e << 4) | a.
static inline void gather_f32(const int p0, const int pe, __global const int *inc, __global const float *fe, float out[3])
{
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
    int p = p0;
    for (; p + 1 < pe; p += 2) {
        const int q = IQ3(inc[p]), q2 = IQ3(inc[p + 1]);
        s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2];
        t0 += fe[q2]; t1 += fe[q2 + 1]; t2 += fe[q2 + 2];
    }
    if (p < pe) { const int q = IQ3(inc[p]); s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2]; }
    out[0] = s0 + t0; out[1] = s1 + t1; out[2] = s2 + t2;
}

// u = T (mask q). map[k] = q-node of node k, or -(s + 1) for slave s. dinv[i] == 0 marks fixed dofs. Global size N.
__kernel void expand_q(__global const int *map, __global const int *sref, __global const int *srot, __global const real *sr,
                       __global const float *dinv, __global const real *q, __global real *u)
{
    const int k = (int)get_global_id(0), j = map[k];
    if (j >= 0) {
        const int p = 3 * j;
        u[3 * k]     = dinv[p]     != 0.0f ? q[p]     : (real)0;
        u[3 * k + 1] = dinv[p + 1] != 0.0f ? q[p + 1] : (real)0;
        u[3 * k + 2] = dinv[p + 2] != 0.0f ? q[p + 2] : (real)0;
        return;
    }
    const int s = -j - 1, a = 3 * sref[s], b = 3 * srot[s];
    const real rx = sr[3 * s], ry = sr[3 * s + 1], rz = sr[3 * s + 2];
    const real ax = dinv[a]     != 0.0f ? q[a]     : (real)0;
    const real ay = dinv[a + 1] != 0.0f ? q[a + 1] : (real)0;
    const real az = dinv[a + 2] != 0.0f ? q[a + 2] : (real)0;
    const real tx = dinv[b]     != 0.0f ? q[b]     : (real)0;
    const real ty = dinv[b + 1] != 0.0f ? q[b + 1] : (real)0;
    const real tz = dinv[b + 2] != 0.0f ? q[b + 2] : (real)0;
    u[3 * k]     = ax + ty * rz - tz * ry;
    u[3 * k + 1] = ay + tz * rx - tx * rz;
    u[3 * k + 2] = az + tx * ry - ty * rx;
}

// Node gather with fixed-dof masking (for ident=true float64 outer CG apply). Global size N.
__kernel void node_gather_mask(__global const int *ptr, __global const int *inc, __global const real *fe,
                               __global const float *dinv, __global real *y)
{
    const int n = (int)get_global_id(0);
    int p = ptr[n]; const int e = ptr[n + 1];
    real s0 = 0, s1 = 0, s2 = 0, t0 = 0, t1 = 0, t2 = 0;
    for (; p + 1 < e; p += 2) {
        const int q = IQ3(inc[p]), q2 = IQ3(inc[p + 1]);
        s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2];
        t0 += fe[q2]; t1 += fe[q2 + 1]; t2 += fe[q2 + 2];
    }
    if (p < e) { const int q = IQ3(inc[p]); s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2]; }
    s0 += t0; s1 += t1; s2 += t2;
    const int k = 3 * n;
    y[k]     = dinv[k]     != 0.0f ? s0 : (real)0;
    y[k + 1] = dinv[k + 1] != 0.0f ? s1 : (real)0;
    y[k + 2] = dinv[k + 2] != 0.0f ? s2 : (real)0;
}

// Sum of the element forces at entries p0 <= p < pe that belong to the elements e0 <= e < e0 + ne (fe starts at element e0).
static inline void gather_part(const int p0, const int pe, __global const int *inc, __global const real *fe, const int e0, const int ne, real s[3])
{
    s[0] = 0; s[1] = 0; s[2] = 0;
    for (int p = p0; p < pe; p++) {
        const int v = inc[p] - (e0 << 4);
        if (v < 0 || (v >> 4) >= ne) continue;
        const int q = IQ3(v);
        s[0] += fe[q]; s[1] += fe[q + 1]; s[2] += fe[q + 2];
    }
}

// node_gather_mask for a part of the elements; the first part (e0 == 0) writes y, the next ones add to it. Global size N.
__kernel void node_gather_mask_part(__global const int *ptr, __global const int *inc, __global const real *fe,
                                    __global const float *dinv, __global real *y, const int e0, const int ne)
{
    const int n = (int)get_global_id(0), k = 3 * n;
    real s[3];
    gather_part(ptr[n], ptr[n + 1], inc, fe, e0, ne, s);
    for (int i = 0; i < 3; i++) {
        const real v = dinv[k + i] != 0.0f ? s[i] : (real)0;
        y[k + i] = e0 > 0 ? y[k + i] + v : v;
    }
}

// node_gather_mask_rb for a part of the elements; the first part (e0 == 0) writes, the next ones add. Global size N.
__kernel void node_gather_mask_rb_part(__global const int *ptr, __global const int *inc, __global const real *fe,
                                       __global const int *map, __global const int *rslot, __global const float *dinv,
                                       __global real *y, __global real *out, const int e0, const int ne)
{
    const int n = (int)get_global_id(0), j = map[n];
    real s[3];
    gather_part(ptr[n], ptr[n + 1], inc, fe, e0, ne, s);
    if (j < 0 || rslot[j] >= 0) {
        for (int i = 0; i < 3; i++) y[3 * n + i] = e0 > 0 ? y[3 * n + i] + s[i] : s[i];
        return;
    }
    for (int i = 0; i < 3; i++) {
        const real v = dinv[3 * j + i] != 0.0f ? s[i] : (real)0;
        out[3 * j + i] = e0 > 0 ? out[3 * j + i] + v : v;
    }
}

// Fused node_gather + mask for non-ident (rigid body) meshes: writes normal kept nodes directly into `out`,
// writes only slaves and rigid ref/rot nodes into `y` for the tiny follow-up `rigid_finish_mask` kernel. Global size N.
__kernel void node_gather_mask_rb(__global const int *ptr, __global const int *inc, __global const real *fe,
                                  __global const int *map, __global const int *rslot, __global const float *dinv,
                                  __global real *y, __global real *out)
{
    const int n = (int)get_global_id(0);
    int p = ptr[n]; const int e = ptr[n + 1];
    real s0 = 0, s1 = 0, s2 = 0, t0 = 0, t1 = 0, t2 = 0;
    for (; p + 1 < e; p += 2) {
        const int q = IQ3(inc[p]), q2 = IQ3(inc[p + 1]);
        s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2];
        t0 += fe[q2]; t1 += fe[q2 + 1]; t2 += fe[q2 + 2];
    }
    if (p < e) { const int q = IQ3(inc[p]); s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2]; }
    s0 += t0; s1 += t1; s2 += t2;
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y[3 * n] = s0; y[3 * n + 1] = s1; y[3 * n + 2] = s2;
        return;
    }
    const int k = 3 * j;
    out[k]     = dinv[k]     != 0.0f ? s0 : (real)0;
    out[k + 1] = dinv[k + 1] != 0.0f ? s1 : (real)0;
    out[k + 2] = dinv[k + 2] != 0.0f ? s2 : (real)0;
}

// Single-pass workgroup reduction for rigid ref/rot nodes (global = R * 256, local = 256) -> writes masked `out`.
__kernel void rigid_finish_mask(__global const int *rj, __global const int *keep, __global const int *xptr, __global const int *xs,
                                __global const int *isrot, __global const int *snode, __global const real *sr,
                                __global const real *y, __global const float *dinv, __global real *out)
{
    __local real sm0[256], sm1[256], sm2[256];
    const int b = (int)get_group_id(0), tid = (int)get_local_id(0);
    const int j = rj[b], rot = isrot[j];
    real s0 = 0, s1 = 0, s2 = 0;
    for (int p = xptr[j] + tid; p < xptr[j + 1]; p += 256) {
        const int s = xs[p], n = 3 * snode[s];
        const real fx = y[n], fy = y[n + 1], fz = y[n + 2];
        if (rot) {
            const real rx = sr[3 * s], ry = sr[3 * s + 1], rz = sr[3 * s + 2];
            s0 += ry * fz - rz * fy; s1 += rz * fx - rx * fz; s2 += rx * fy - ry * fx;
        } else { s0 += fx; s1 += fy; s2 += fz; }
    }
    sm0[tid] = s0; sm1[tid] = s1; sm2[tid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { sm0[tid] += sm0[tid + off]; sm1[tid] += sm1[tid + off]; sm2[tid] += sm2[tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        const int k = 3 * keep[j], q = 3 * j;
        const real o0 = y[k] + sm0[0], o1 = y[k + 1] + sm1[0], o2 = y[k + 2] + sm2[0];
        out[q]     = dinv[q]     != 0.0f ? o0 : (real)0;
        out[q + 1] = dinv[q + 1] != 0.0f ? o1 : (real)0;
        out[q + 2] = dinv[q + 2] != 0.0f ? o2 : (real)0;
    }
}

// Force (reference node) or moment (rotation node) of the element forces y on rigid node j: sm0/1/2[0] after it. All 256
// work items of the group call it; the caller holds the local arrays.
static inline void rigid_force_sum(const int j, __global const int *xptr, __global const int *xs, __global const int *isrot, __global const int *snode,
                                   __global const float *sr, __global const float *y, __local float *sm0, __local float *sm1, __local float *sm2)
{
    const int tid = (int)get_local_id(0), rot = isrot[j];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int p = xptr[j] + tid; p < xptr[j + 1]; p += 256) {
        const int s = xs[p], n = 3 * snode[s];
        const float fx = y[n], fy = y[n + 1], fz = y[n + 2];
        if (rot) {
            const float rx = sr[3 * s], ry = sr[3 * s + 1], rz = sr[3 * s + 2];
            s0 += ry * fz - rz * fy; s1 += rz * fx - rx * fz; s2 += rx * fy - ry * fx;
        } else { s0 += fx; s1 += fy; s2 += fz; }
    }
    sm0[tid] = s0; sm1[tid] = s1; sm2[tid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { sm0[tid] += sm0[tid + off]; sm1[tid] += sm1[tid + off]; sm2[tid] += sm2[tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#ifdef USE_DOUBLE
// Masked precision conversions between float64 CG and float32 V cycle. Global size n.
__kernel void to_float_mask(__global const float *dinv, __global const double *src, __global float *dst)
{
    const size_t i = get_global_id(0);
    dst[i] = dinv[i] != 0.0f ? (float)src[i] : 0.0f;
}
// Masked zero on double vector in place. Global size n.
__kernel void mask_d64(__global const float *dinv, __global double *v)
{
    const size_t i = get_global_id(0);
    if (dinv[i] == 0.0f) v[i] = 0.0;
}
// Warm-start scaling: x *= c, r = b - c * Ap, partial sum of r.r. Global size G.
__kernel void warm_scale_xr(const int n, const int G, const double c,
                            __global const double *b, __global const double *Ap,
                            __global double *x, __global double *r, __global double *part)
{
    const int t = (int)get_global_id(0);
    double s = 0;
    for (int i = t; i < n; i += G) {
        x[i] *= c;
        const double ri = b[i] - c * Ap[i];
        r[i] = ri;
        s += ri * ri;
    }
    part[t] = s;
}
// Single-workgroup dot product (global=256, local=256) for small vectors (n <= 65536): writes sc[slot] directly (1 launch instead of 3).
__kernel void dot_wg1(const int n, const int slot, __global const double *x, __global const double *y, __global double *sc)
{
    __local double sm[256];
    const int tid = (int)get_local_id(0);
    double s = 0.0;
    for (int i = tid; i < n; i += 256) s += x[i] * y[i];
    GROUP_SUM(sm, tid, s, 128)
    if (tid == 0) {
        if (slot == 3) { sc[3] = (sc[0] > 0.0) ? (sm[0] / sc[0]) : 0.0; sc[0] = sm[0]; }
        else {
            sc[slot] = sm[0];
            if (slot == 1) { const double g = (sm[0] > 0.0) ? (sc[0] * sc[0] / sm[0]) : 0.0; sc[4] += g; sc[6] = sc[7]; sc[7] = g; }
        }
    }
}
// Fused reduce_final(slot=3) + beta = rz_new / rz_old + sc[0] = rz_new (eliminates sc_move launch every iter!). Global size 1.
__kernel void reduce_final_rz(const int nin, __global const double *in, __global double *sc)
{
    double s = 0.0;
    for (int i = 0; i < nin; i++) s += in[i];
    sc[3] = (sc[0] > 0.0) ? (s / sc[0]) : 0.0;
    sc[0] = s;
}
// p = z + sc[3] * p (reads precomputed beta from sc[3]). Global size n.
__kernel void cg_xpay_b(__global const double *sc, __global const double *z, __global double *p)
{
    const size_t i = get_global_id(0);
    p[i] = z[i] + sc[3] * p[i];
}
// Fused cg_xpay + to_float_mask for ident=true float32 CG iterations (kills k_to_f_p launch + DRAM read). Global size n.
__kernel void cg_xpay_to_f32(__global const double *sc, __global const double *z, __global const float *dinv,
                             __global double *p, __global float *d)
{
    const size_t i = get_global_id(0);
    const double pi = z[i] + sc[3] * p[i];
    p[i] = pi;
    d[i] = (dinv[i] != 0.0f) ? (float)pi : 0.0f;
}
static inline float lz_hash_f(const int i)
{
    ulong z = ((ulong)i + 1UL) * 0x9E3779B97F4A7C15UL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    z ^= z >> 31;
    return (float)((double)(z >> 11) / 9007199254740992.0 - 0.5);
}
// Zero-sync GPU Lanczos kernels (6 steps on D^-1 A in D inner product -> single 160B read at end).
__kernel void lanczos_init(const int n, __global const uchar *fixb, __global const float *dinv,
                           __global float *v, __global float *vp, __global double *part2)
{
    __local double sm[64];
    const int gid = (int)get_global_id(0), tid = (int)get_local_id(0);
    double s = 0.0;
    for (int i = gid; i < n; i += 4096) {
        const float di = dinv[i];
        const float vi = (!fixb[i] && di > 0.0f) ? lz_hash_f(i) : 0.0f;
        v[i] = vi;
        vp[i] = 0.0f;
        if (di > 0.0f) s += (double)vi * (double)vi / (double)di;
    }
    GROUP_SUM(sm, tid, s, 32)
    if (tid == 0) part2[get_group_id(0)] = sm[0];
}
__kernel void lanczos_init_done(const int nin, __global const double *part2, __global double *lz)
{
    double s = 0.0;
    for (int i = 0; i < nin; i++) s += part2[i];
    lz[0] = sqrt(s);
    lz[1] = 0.0;
}
__kernel void lanczos_dot(const int n, __global const float *r, __global const float *v, __global double *part2)
{
    __local double sm[64];
    const int gid = (int)get_global_id(0), tid = (int)get_local_id(0);
    double s = 0.0;
    for (int i = gid; i < n; i += 4096) s += (double)r[i] * (double)v[i];
    GROUP_SUM(sm, tid, s, 32)
    if (tid == 0) part2[get_group_id(0)] = sm[0];
}
__kernel void lanczos_set_alpha(const int k, const int nin, __global const double *part2, __global double *lz)
{
    double s = 0.0;
    for (int i = 0; i < nin; i++) s += part2[i];
    const double b = lz[0];
    const double al = (b > 0.0) ? (s / (b * b)) : 0.0;
    lz[1] = al;
    lz[4 + k] = al;
    if (k > 0) lz[12 + k - 1] = b;
}
__kernel void lanczos_step(const int n, const int k, __global const float *dinv, __global const float *r,
                           __global float *v, __global float *vp, __global const double *lz, __global double *part2)
{
    __local double sm[64];
    const int gid = (int)get_global_id(0), tid = (int)get_local_id(0);
    const double b = lz[0], al = lz[1];
    const float sc = (b > 0.0) ? (float)(1.0 / b) : 0.0f;
    const float af = (float)al, bp = (k > 0) ? (float)b : 0.0f;
    double s = 0.0;
    for (int i = gid; i < n; i += 4096) {
        const float di = dinv[i];
        const float vi = sc * v[i];
        const float t = (di > 0.0f) ? (sc * di * r[i] - af * vi - bp * vp[i]) : 0.0f;
        vp[i] = vi;
        v[i] = t;
        if (di > 0.0f) s += (double)t * (double)t / (double)di;
    }
    GROUP_SUM(sm, tid, s, 32)
    if (tid == 0) part2[get_group_id(0)] = sm[0];
}
__kernel void lanczos_set_beta(const int nin, __global const double *part2, __global double *lz)
{
    double s = 0.0;
    for (int i = 0; i < nin; i++) s += part2[i];
    const double bnew = sqrt(s);
    lz[0] = (bnew > 1e-12 * fabs(lz[1])) ? bnew : 0.0;
}
// Single-workgroup Lanczos kernels (global=256, local=256) for wg_small vectors: kills 12 tiny reduce launches!
__kernel void lanczos_init_wg1(const int n, __global const uchar *fixb, __global const float *dinv,
                               __global float *v, __global float *vp, __global double *lz)
{
    __local double sm[256];
    const int tid = (int)get_local_id(0);
    double s = 0.0;
    for (int i = tid; i < n; i += 256) {
        const float di = dinv[i];
        const float vi = (!fixb[i] && di > 0.0f) ? lz_hash_f(i) : 0.0f;
        v[i] = vi;
        vp[i] = 0.0f;
        if (di > 0.0f) s += (double)vi * (double)vi / (double)di;
    }
    GROUP_SUM(sm, tid, s, 128)
    if (tid == 0) { lz[0] = sqrt(sm[0]); lz[1] = 0.0; }
}
__kernel void lanczos_dot_al_wg1(const int n, const int k, __global const float *r, __global const float *v, __global double *lz)
{
    __local double sm[256];
    const int tid = (int)get_local_id(0);
    double s = 0.0;
    for (int i = tid; i < n; i += 256) s += (double)r[i] * (double)v[i];
    GROUP_SUM(sm, tid, s, 128)
    if (tid == 0) {
        const double b = lz[0];
        const double al = (b > 0.0) ? (sm[0] / (b * b)) : 0.0;
        lz[1] = al;
        lz[4 + k] = al;
        if (k > 0) lz[12 + k - 1] = b;
    }
}
__kernel void lanczos_step_be_wg1(const int n, const int k, __global const float *dinv, __global const float *r,
                                  __global float *v, __global float *vp, __global double *lz)
{
    __local double sm[256];
    const int tid = (int)get_local_id(0);
    const double b = lz[0], al = lz[1];
    const float sc = (b > 0.0) ? (float)(1.0 / b) : 0.0f;
    const float af = (float)al, bp = (k > 0) ? (float)b : 0.0f;
    double s = 0.0;
    for (int i = tid; i < n; i += 256) {
        const float di = dinv[i];
        const float vi = sc * v[i];
        const float t = (di > 0.0f) ? (sc * di * r[i] - af * vi - bp * vp[i]) : 0.0f;
        vp[i] = vi;
        v[i] = t;
        if (di > 0.0f) s += (double)t * (double)t / (double)di;
    }
    GROUP_SUM(sm, tid, s, 128)
    if (tid == 0) {
        const double bnew = sqrt(sm[0]);
        lz[0] = (bnew > 1e-12 * fabs(lz[1])) ? bnew : 0.0;
    }
}
// 64-workgroup dot product (global=4096, local=64) for large vectors: writes part2[64] directly (2 launches instead of 3).
__kernel void dot_wg2(const int n, __global const double *x, __global const double *y, __global double *part2)
{
    __local double sm[64];
    const int gid = (int)get_global_id(0), tid = (int)get_local_id(0);
    double s = 0.0;
    for (int i = gid; i < n; i += 4096) s += x[i] * y[i];
    GROUP_SUM(sm, tid, s, 32)
    if (tid == 0) part2[get_group_id(0)] = sm[0];
}
// Fused reduce_final(slot=1) + cg_energy. Global size 1.
__kernel void reduce_final_energy(const int nin, __global const double *in, __global double *sc)
{
    double s = 0.0;
    for (int i = 0; i < nin; i++) s += in[i];
    sc[1] = s;
    const double g = (s > 0.0) ? (sc[0] * sc[0] / s) : 0.0;
    sc[4] += g; sc[6] = sc[7]; sc[7] = g;
}
// The same sums by one group of 64 (global = local = 64, nin <= 64): each item reads one value, then a tree in local memory.
double sum64(const int nin, __global const double *in, __local double *sm)
{
    const int t = (int)get_local_id(0);
    GROUP_SUM(sm, t, t < nin ? in[t] : 0.0, 32)
    return sm[0];
}
__kernel __attribute__((reqd_work_group_size(64, 1, 1))) void reduce_tree(const int nin, const int slot, __global const double *in, __global double *sc)
{
    __local double sm[64];
    const double s = sum64(nin, in, sm);
    if (get_local_id(0) == 0) sc[slot] = s;
}
__kernel __attribute__((reqd_work_group_size(64, 1, 1))) void reduce_tree_rz(const int nin, __global const double *in, __global double *sc)
{
    __local double sm[64];
    const double s = sum64(nin, in, sm);
    if (get_local_id(0) == 0) { sc[3] = (sc[0] > 0.0) ? (s / sc[0]) : 0.0; sc[0] = s; }
}
__kernel __attribute__((reqd_work_group_size(64, 1, 1))) void reduce_tree_energy(const int nin, __global const double *in, __global double *sc)
{
    __local double sm[64];
    const double s = sum64(nin, in, sm);
    if (get_local_id(0) == 0) {
        sc[1] = s;
        const double g = (s > 0.0) ? (sc[0] * sc[0] / s) : 0.0;
        sc[4] += g; sc[6] = sc[7]; sc[7] = g;
    }
}
// Single-workgroup fused cg_update + r.r -> sc[2] (global=256, local=256) for n <= 65536.
__kernel void cg_upd_wg1(const int n, __global const double *sc, __global const double *p, __global const double *q,
                         __global double *x, __global double *r, __global double *sc_out)
{
    __local double sm[256];
    const int tid = (int)get_local_id(0);
    const double a = (sc[1] > 0.0) ? (sc[0] / sc[1]) : 0.0;
    double s = 0.0;
    for (int i = tid; i < n; i += 256) {
        x[i] += a * p[i];
        const double ri = r[i] - a * q[i];
        r[i] = ri;
        s += ri * ri;
    }
    GROUP_SUM(sm, tid, s, 128)
    if (tid == 0) sc_out[2] = sm[0];
}
// 64-workgroup fused cg_update + r.r -> part2[64] (global=4096, local=64) for n > 65536.
__kernel void cg_upd_wg2(const int n, __global const double *sc, __global const double *p, __global const double *q,
                         __global double *x, __global double *r, __global double *part2)
{
    __local double sm[64];
    const int gid = (int)get_global_id(0), tid = (int)get_local_id(0);
    const double a = (sc[1] > 0.0) ? (sc[0] / sc[1]) : 0.0;
    double s = 0.0;
    for (int i = gid; i < n; i += 4096) {
        x[i] += a * p[i];
        const double ri = r[i] - a * q[i];
        r[i] = ri;
        s += ri * ri;
    }
    GROUP_SUM(sm, tid, s, 32)
    if (tid == 0) part2[get_group_id(0)] = sm[0];
}

// ---- Wave 5 fused mixed f32/f64 V-cycle & outer-CG kernels (built in p_q64) ----
// Fused pre-smooth init (ident=true, deg=1): r = mask(float(cr64)), x = it * dinv * r. Global size n.
__kernel void pre_init_deg1_id(const float it, __global const float *dinv, __global const double *cr64,
                               __global float *r, __global float *x)
{
    const size_t i = get_global_id(0);
    const float di = dinv[i];
    const float ri = (di != 0.0f) ? (float)cr64[i] : 0.0f;
    r[i] = ri;
    x[i] = it * di * ri;
}

// Fused pre-smooth init (ident=true, deg>=2): r = mask(float(cr64)), d = it * dinv * r, x = 0. Global size n.
__kernel void pre_init_deg2_id(const float it, __global const float *dinv, __global const double *cr64,
                               __global float *r, __global float *x, __global float *d)
{
    const size_t i = get_global_id(0);
    const float di = dinv[i];
    const float ri = (di != 0.0f) ? (float)cr64[i] : 0.0f;
    r[i] = ri;
    d[i] = it * di * ri;
    x[i] = 0.0f;
}

// Fused pre-smooth init + expand_q (ident=false, deg1=0 or 1). Global size N.
__kernel void pre_init_exp_rb(const float it, const int deg1,
                              __global const int *map, __global const int *sref, __global const int *srot,
                              __global const float *sr32, __global const float *dinv, __global const double *cr64,
                              __global float *r, __global float *x, __global float *d, __global float *u32)
{
    const int k = (int)get_global_id(0), j = map[k];
    if (j >= 0) {
        const int p = 3 * j;
        for (int i = 0; i < 3; i++) {
            const float di = dinv[p + i];
            const float ri = (di != 0.0f) ? (float)cr64[p + i] : 0.0f;
            const float xi = it * di * ri;
            r[p + i] = ri;
            if (deg1) x[p + i] = xi;
            else { d[p + i] = xi; x[p + i] = 0.0f; }
            u32[3 * k + i] = xi;
        }
        return;
    }
    const int s = -j - 1, a = 3 * sref[s], b = 3 * srot[s];
    const float rx = sr32[3 * s], ry = sr32[3 * s + 1], rz = sr32[3 * s + 2];
    const float ax = it * dinv[a]     * (float)cr64[a];
    const float ay = it * dinv[a + 1] * (float)cr64[a + 1];
    const float az = it * dinv[a + 2] * (float)cr64[a + 2];
    const float tx = it * dinv[b]     * (float)cr64[b];
    const float ty = it * dinv[b + 1] * (float)cr64[b + 1];
    const float tz = it * dinv[b + 2] * (float)cr64[b + 2];
    u32[3 * k]     = ax + ty * rz - tz * ry;
    u32[3 * k + 1] = ay + tz * rx - tx * rz;
    u32[3 * k + 2] = az + tx * ry - ty * rx;
}

// Fused final post-smooth gather + x_final -> double cz64 (ident=true). c1p1 = 1 + c1. Global size N.
__kernel void node_gather_post_f64(const float c1p1, const float c2,
                                   __global const int *ptr, __global const int *inc, __global const float *fe32,
                                   __global const float *dinv, __global const float *x, __global const float *r,
                                   __global const float *d, __global double *cz64)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe32, kd);
    for (int i = 0; i < 3; i++) {
        const int k = 3 * n + i;
        const float di = dinv[k];
        cz64[k] = (di != 0.0f) ? (double)(x[k] + c1p1 * d[k] + c2 * di * (r[k] - kd[i])) : 0.0;
    }
}

// Fused final post-smooth gather + x_final -> double cz64 (ident=false). Global size N.
__kernel void node_gather_post_f64_rb(const float c1p1, const float c2,
                                      __global const int *ptr, __global const int *inc, __global const float *fe32,
                                      __global const int *map, __global const int *rslot, __global const float *dinv,
                                      __global float *y32, __global const float *x, __global const float *r,
                                      __global const float *d, __global double *cz64)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe32, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y32[3 * n] = kd[0]; y32[3 * n + 1] = kd[1]; y32[3 * n + 2] = kd[2];
        return;
    }
    for (int i = 0; i < 3; i++) {
        const int k = 3 * j + i;
        const float di = dinv[k];
        cz64[k] = (di != 0.0f) ? (double)(x[k] + c1p1 * d[k] + c2 * di * (r[k] - kd[i])) : 0.0;
    }
}

// Single-pass rigid reduction + final post-smooth -> double cz64 (global = R * 256, local = 256).
__kernel void rigid_finish_post_f64(const float c1p1, const float c2,
                                    __global const int *rj, __global const int *keep, __global const int *xptr, __global const int *xs,
                                    __global const int *isrot, __global const int *snode, __global const float *sr32,
                                    __global const float *y32, __global const float *dinv,
                                    __global const float *x, __global const float *r, __global const float *d,
                                    __global double *cz64)
{
    __local float sm0[256], sm1[256], sm2[256];
    const int b = (int)get_group_id(0), tid = (int)get_local_id(0);
    const int j = rj[b];
    rigid_force_sum(j, xptr, xs, isrot, snode, sr32, y32, sm0, sm1, sm2);
    if (tid == 0) {
        const int k = 3 * keep[j];
        const float kd[3] = {y32[k] + sm0[0], y32[k + 1] + sm1[0], y32[k + 2] + sm2[0]};
        for (int i = 0; i < 3; i++) {
            const int q = 3 * j + i;
            const float di = dinv[q];
            cz64[q] = (di != 0.0f) ? (double)(x[q] + c1p1 * d[q] + c2 * di * (r[q] - kd[i])) : 0.0;
        }
    }
}

// Fused expand_q reading double q64 directly into float u32 (eliminates to_float_mask on outer f32 CG). Global size N.
__kernel void expand_q_f64_to_f32(__global const int *map, __global const int *sref, __global const int *srot,
                                  __global const float *sr32, __global const float *dinv,
                                  __global const double *q64, __global float *u32)
{
    const int k = (int)get_global_id(0), j = map[k];
    if (j >= 0) {
        const int p = 3 * j;
        u32[3 * k]     = dinv[p]     != 0.0f ? (float)q64[p]     : 0.0f;
        u32[3 * k + 1] = dinv[p + 1] != 0.0f ? (float)q64[p + 1] : 0.0f;
        u32[3 * k + 2] = dinv[p + 2] != 0.0f ? (float)q64[p + 2] : 0.0f;
        return;
    }
    const int s = -j - 1, a = 3 * sref[s], b = 3 * srot[s];
    const float rx = sr32[3 * s], ry = sr32[3 * s + 1], rz = sr32[3 * s + 2];
    const float ax = dinv[a]     != 0.0f ? (float)q64[a]     : 0.0f;
    const float ay = dinv[a + 1] != 0.0f ? (float)q64[a + 1] : 0.0f;
    const float az = dinv[a + 2] != 0.0f ? (float)q64[a + 2] : 0.0f;
    const float tx = dinv[b]     != 0.0f ? (float)q64[b]     : 0.0f;
    const float ty = dinv[b + 1] != 0.0f ? (float)q64[b + 1] : 0.0f;
    const float tz = dinv[b + 2] != 0.0f ? (float)q64[b + 2] : 0.0f;
    u32[3 * k]     = ax + ty * rz - tz * ry;
    u32[3 * k + 1] = ay + tz * rx - tx * rz;
    u32[3 * k + 2] = az + tx * ry - ty * rx;
}

// Fused node_gather(fe32) -> masked double out64 (ident=true). Global size N.
__kernel void node_gather_mask_f32_to_f64(__global const int *ptr, __global const int *inc, __global const float *fe32,
                                          __global const float *dinv, __global double *out64)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe32, kd);
    const int k = 3 * n;
    out64[k]     = dinv[k]     != 0.0f ? (double)kd[0] : 0.0;
    out64[k + 1] = dinv[k + 1] != 0.0f ? (double)kd[1] : 0.0;
    out64[k + 2] = dinv[k + 2] != 0.0f ? (double)kd[2] : 0.0;
}

// Fused node_gather(fe32) -> masked double out64 (ident=false). Global size N.
__kernel void node_gather_mask_f32_to_f64_rb(__global const int *ptr, __global const int *inc, __global const float *fe32,
                                             __global const int *map, __global const int *rslot, __global const float *dinv,
                                             __global float *y32, __global double *out64)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe32, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y32[3 * n] = kd[0]; y32[3 * n + 1] = kd[1]; y32[3 * n + 2] = kd[2];
        return;
    }
    const int k = 3 * j;
    out64[k]     = dinv[k]     != 0.0f ? (double)kd[0] : 0.0;
    out64[k + 1] = dinv[k + 1] != 0.0f ? (double)kd[1] : 0.0;
    out64[k + 2] = dinv[k + 2] != 0.0f ? (double)kd[2] : 0.0;
}

// Single-pass rigid reduction (float y32) -> masked double out64 (global = R * 256, local = 256).
__kernel void rigid_finish_mask_f32_to_f64(__global const int *rj, __global const int *keep, __global const int *xptr, __global const int *xs,
                                           __global const int *isrot, __global const int *snode, __global const float *sr32,
                                           __global const float *y32, __global const float *dinv, __global double *out64)
{
    __local float sm0[256], sm1[256], sm2[256];
    const int b = (int)get_group_id(0), tid = (int)get_local_id(0);
    const int j = rj[b];
    rigid_force_sum(j, xptr, xs, isrot, snode, sr32, y32, sm0, sm1, sm2);
    if (tid == 0) {
        const int k = 3 * keep[j], q = 3 * j;
        const float o0 = y32[k] + sm0[0], o1 = y32[k + 1] + sm1[0], o2 = y32[k + 2] + sm2[0];
        out64[q]     = dinv[q]     != 0.0f ? (double)o0 : 0.0;
        out64[q + 1] = dinv[q + 1] != 0.0f ? (double)o1 : 0.0;
        out64[q + 2] = dinv[q + 2] != 0.0f ? (double)o2 : 0.0;
    }
}

// Block-scaled int16 variants of mixed f32->f64 gather kernels (fe16: 64 bytes/element, inc16: (e<<4)|a).
__kernel void node_gather_post_f64_i16(const float c1p1, const float c2,
                                       __global const int *ptr, __global const int *inc16, __global const short *fe16,
                                       __global const float *dinv, __global const float *x, __global const float *r,
                                       __global const float *d, __global double *cz64)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    for (int i = 0; i < 3; i++) {
        const int k = 3 * n + i;
        const float di = dinv[k];
        cz64[k] = (di != 0.0f) ? (double)(x[k] + c1p1 * d[k] + c2 * di * (r[k] - kd[i])) : 0.0;
    }
}

__kernel void node_gather_post_f64_rb_i16(const float c1p1, const float c2,
                                          __global const int *ptr, __global const int *inc16, __global const short *fe16,
                                          __global const int *map, __global const int *rslot, __global const float *dinv,
                                          __global float *y32, __global const float *x, __global const float *r,
                                          __global const float *d, __global double *cz64)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y32[3 * n] = kd[0]; y32[3 * n + 1] = kd[1]; y32[3 * n + 2] = kd[2];
        return;
    }
    for (int i = 0; i < 3; i++) {
        const int k = 3 * j + i;
        const float di = dinv[k];
        cz64[k] = (di != 0.0f) ? (double)(x[k] + c1p1 * d[k] + c2 * di * (r[k] - kd[i])) : 0.0;
    }
}

// ---- Wave 11: 3x3 point-block Jacobi tet10 kernels (p_q64: exact double 3x3 inverse + Lanczos + pre/post) ----
static inline void invert_block3_node(const int j, const float d00, const float d11, const float d22,
                                      const float d01, const float d02, const float d12,
                                      __global const uchar *fixed, __global float *diag3,
                                      __global float *dinv3, __global float *dinv)
{
    const int p = 3 * j, p6 = 6 * j;
    const int f0 = (!fixed[p]     && d00 > 0.0f);
    const int f1 = (!fixed[p + 1] && d11 > 0.0f);
    const int f2 = (!fixed[p + 2] && d22 > 0.0f);
    diag3[p6 + 0] = f0 ? d00 : 0.0f;
    diag3[p6 + 1] = f1 ? d11 : 0.0f;
    diag3[p6 + 2] = f2 ? d22 : 0.0f;
    diag3[p6 + 3] = (f0 && f1) ? d01 : 0.0f;
    diag3[p6 + 4] = (f0 && f2) ? d02 : 0.0f;
    diag3[p6 + 5] = (f1 && f2) ? d12 : 0.0f;
    const double m00 = f0 ? (double)d00 : 1.0, m11 = f1 ? (double)d11 : 1.0, m22 = f2 ? (double)d22 : 1.0;
    const double m01 = (f0 && f1) ? (double)d01 : 0.0;
    const double m02 = (f0 && f2) ? (double)d02 : 0.0;
    const double m12 = (f1 && f2) ? (double)d12 : 0.0;
    const double c00 = m11 * m22 - m12 * m12;
    const double c11 = m00 * m22 - m02 * m02;
    const double c22 = m00 * m11 - m01 * m01;
    const double c01 = m02 * m12 - m01 * m22;
    const double c02 = m01 * m12 - m02 * m11;
    const double c12 = m01 * m02 - m00 * m12;
    const double det = m00 * c00 + m01 * c01 + m02 * c02;
    float o0 = f0 ? (float)(1.0 / m00) : 0.0f;
    float o1 = f1 ? (float)(1.0 / m11) : 0.0f;
    float o2 = f2 ? (float)(1.0 / m22) : 0.0f;
    float o01 = 0.0f, o02 = 0.0f, o12 = 0.0f;
    if (det > 1e-12 * m00 * m11 * m22) {
        const double inv = 1.0 / det;
        if (f0) o0 = (float)(c00 * inv);
        if (f1) o1 = (float)(c11 * inv);
        if (f2) o2 = (float)(c22 * inv);
        if (f0 && f1) o01 = (float)(c01 * inv);
        if (f0 && f2) o02 = (float)(c02 * inv);
        if (f1 && f2) o12 = (float)(c12 * inv);
    }
    dinv3[p6 + 0] = o0; dinv3[p6 + 1] = o1; dinv3[p6 + 2] = o2;
    dinv3[p6 + 3] = o01; dinv3[p6 + 4] = o02; dinv3[p6 + 5] = o12;
    dinv[p + 0] = f0 ? (float)(1.0 / m00) : 0.0f;
    dinv[p + 1] = f1 ? (float)(1.0 / m11) : 0.0f;
    dinv[p + 2] = f2 ? (float)(1.0 / m22) : 0.0f;
}

__kernel void diag3_to_dinv3_id(__global const uchar *fixed, __global float *diag3,
                                __global float *dinv3, __global float *dinv)
{
    const int j = (int)get_global_id(0), p6 = 6 * j;
    invert_block3_node(j, diag3[p6], diag3[p6 + 1], diag3[p6 + 2], diag3[p6 + 3], diag3[p6 + 4], diag3[p6 + 5],
                       fixed, diag3, dinv3, dinv);
}

__kernel void diag3_to_dinv3(__global const int *keep, __global const uchar *fixed, __global const float *y6,
                             __global float *diag3, __global float *dinv3, __global float *dinv)
{
    const int j = (int)get_global_id(0), k6 = 6 * keep[j];
    invert_block3_node(j, y6[k6], y6[k6 + 1], y6[k6 + 2], y6[k6 + 3], y6[k6 + 4], y6[k6 + 5],
                       fixed, diag3, dinv3, dinv);
}

// Start vector of node j; returns its part of v . D v.
static inline double lanczos_init_node_b3(const int j, __global const uchar *fixb, __global const float *dinv,
                                          __global const float *diag3, __global float *v, __global float *vp)
{
    const int p = 3 * j, p6 = 6 * j;
    const float v0 = (!fixb[p]     && dinv[p]     > 0.0f) ? lz_hash_f(p)     : 0.0f;
    const float v1 = (!fixb[p + 1] && dinv[p + 1] > 0.0f) ? lz_hash_f(p + 1) : 0.0f;
    const float v2 = (!fixb[p + 2] && dinv[p + 2] > 0.0f) ? lz_hash_f(p + 2) : 0.0f;
    v[p] = v0; v[p + 1] = v1; v[p + 2] = v2;
    vp[p] = 0.0f; vp[p + 1] = 0.0f; vp[p + 2] = 0.0f;
    const double x0 = (double)v0, x1 = (double)v1, x2 = (double)v2;
    return (double)diag3[p6] * x0 * x0 + (double)diag3[p6 + 1] * x1 * x1 + (double)diag3[p6 + 2] * x2 * x2 +
           2.0 * ((double)diag3[p6 + 3] * x0 * x1 + (double)diag3[p6 + 4] * x0 * x2 + (double)diag3[p6 + 5] * x1 * x2);
}

__kernel void lanczos_init_b3(const int Q, __global const uchar *fixb, __global const float *dinv,
                              __global const float *diag3, __global float *v, __global float *vp,
                              __global double *part2)
{
    __local double sm[64];
    const int gid = (int)get_global_id(0), tid = (int)get_local_id(0);
    double s = 0.0;
    for (int j = gid; j < Q; j += 4096) {
        s += lanczos_init_node_b3(j, fixb, dinv, diag3, v, vp);
    }
    GROUP_SUM(sm, tid, s, 32)
    if (tid == 0) part2[get_group_id(0)] = sm[0];
}

// Lanczos step at node j; returns its part of v . D v.
static inline double lanczos_step_node_b3(const int j, const float sc, const float af, const float bp,
                                          __global const float *dinv3, __global const float *diag3,
                                          __global const float *r, __global float *v, __global float *vp)
{
    const int p = 3 * j, p6 = 6 * j;
    const float d0 = dinv3[p6], d1 = dinv3[p6 + 1], d2 = dinv3[p6 + 2];
    const float d3 = dinv3[p6 + 3], d4 = dinv3[p6 + 4], d5 = dinv3[p6 + 5];
    const float r0 = r[p], r1 = r[p + 1], r2 = r[p + 2];
    const float dw0 = d0 * r0 + d3 * r1 + d4 * r2;
    const float dw1 = d3 * r0 + d1 * r1 + d5 * r2;
    const float dw2 = d4 * r0 + d5 * r1 + d2 * r2;
    const float vi0 = sc * v[p], vi1 = sc * v[p + 1], vi2 = sc * v[p + 2];
    const float t0 = (d0 > 0.0f) ? (sc * dw0 - af * vi0 - bp * vp[p])     : 0.0f;
    const float t1 = (d1 > 0.0f) ? (sc * dw1 - af * vi1 - bp * vp[p + 1]) : 0.0f;
    const float t2 = (d2 > 0.0f) ? (sc * dw2 - af * vi2 - bp * vp[p + 2]) : 0.0f;
    vp[p] = vi0; vp[p + 1] = vi1; vp[p + 2] = vi2;
    v[p] = t0; v[p + 1] = t1; v[p + 2] = t2;
    const double x0 = (double)t0, x1 = (double)t1, x2 = (double)t2;
    return (double)diag3[p6] * x0 * x0 + (double)diag3[p6 + 1] * x1 * x1 + (double)diag3[p6 + 2] * x2 * x2 +
           2.0 * ((double)diag3[p6 + 3] * x0 * x1 + (double)diag3[p6 + 4] * x0 * x2 + (double)diag3[p6 + 5] * x1 * x2);
}

__kernel void lanczos_step_b3(const int Q, const int k, __global const float *dinv3, __global const float *diag3,
                              __global const float *r, __global float *v, __global float *vp,
                              __global const double *lz, __global double *part2)
{
    __local double sm[64];
    const int gid = (int)get_global_id(0), tid = (int)get_local_id(0);
    const double b = lz[0], al = lz[1];
    const float sc = (b > 0.0) ? (float)(1.0 / b) : 0.0f;
    const float af = (float)al, bp = (k > 0) ? (float)b : 0.0f;
    double s = 0.0;
    for (int j = gid; j < Q; j += 4096) {
        s += lanczos_step_node_b3(j, sc, af, bp, dinv3, diag3, r, v, vp);
    }
    GROUP_SUM(sm, tid, s, 32)
    if (tid == 0) part2[get_group_id(0)] = sm[0];
}

__kernel void lanczos_init_wg1_b3(const int Q, __global const uchar *fixb, __global const float *dinv,
                                  __global const float *diag3, __global float *v, __global float *vp,
                                  __global double *lz)
{
    __local double sm[256];
    const int tid = (int)get_local_id(0);
    double s = 0.0;
    for (int j = tid; j < Q; j += 256) {
        s += lanczos_init_node_b3(j, fixb, dinv, diag3, v, vp);
    }
    GROUP_SUM(sm, tid, s, 128)
    if (tid == 0) { lz[0] = sqrt(sm[0]); lz[1] = 0.0; }
}

__kernel void lanczos_step_be_wg1_b3(const int Q, const int k, __global const float *dinv3, __global const float *diag3,
                                     __global const float *r, __global float *v, __global float *vp,
                                     __global double *lz)
{
    __local double sm[256];
    const int tid = (int)get_local_id(0);
    const double b = lz[0], al = lz[1];
    const float sc = (b > 0.0) ? (float)(1.0 / b) : 0.0f;
    const float af = (float)al, bp = (k > 0) ? (float)b : 0.0f;
    double s = 0.0;
    for (int j = tid; j < Q; j += 256) {
        s += lanczos_step_node_b3(j, sc, af, bp, dinv3, diag3, r, v, vp);
    }
    GROUP_SUM(sm, tid, s, 128)
    if (tid == 0) {
        const double bnew = sqrt(sm[0]);
        lz[0] = (bnew > 1e-12 * fabs(lz[1])) ? bnew : 0.0;
    }
}

__kernel void pre_init_deg1_id_b3(const float it, __global const float *dinv3, __global const double *cr64,
                                  __global float *r, __global float *x)
{
    const int j = (int)get_global_id(0), p = 3 * j, p6 = 6 * j;
    const float d0 = dinv3[p6], d1 = dinv3[p6 + 1], d2 = dinv3[p6 + 2];
    const float d3 = dinv3[p6 + 3], d4 = dinv3[p6 + 4], d5 = dinv3[p6 + 5];
    const float r0 = (d0 != 0.0f) ? (float)cr64[p]     : 0.0f;
    const float r1 = (d1 != 0.0f) ? (float)cr64[p + 1] : 0.0f;
    const float r2 = (d2 != 0.0f) ? (float)cr64[p + 2] : 0.0f;
    r[p] = r0; r[p + 1] = r1; r[p + 2] = r2;
    x[p]     = it * (d0 * r0 + d3 * r1 + d4 * r2);
    x[p + 1] = it * (d3 * r0 + d1 * r1 + d5 * r2);
    x[p + 2] = it * (d4 * r0 + d5 * r1 + d2 * r2);
}

__kernel void pre_init_deg2_id_b3(const float it, __global const float *dinv3, __global const double *cr64,
                                  __global float *r, __global float *x, __global float *d)
{
    const int j = (int)get_global_id(0), p = 3 * j, p6 = 6 * j;
    const float d0 = dinv3[p6], d1 = dinv3[p6 + 1], d2 = dinv3[p6 + 2];
    const float d3 = dinv3[p6 + 3], d4 = dinv3[p6 + 4], d5 = dinv3[p6 + 5];
    const float r0 = (d0 != 0.0f) ? (float)cr64[p]     : 0.0f;
    const float r1 = (d1 != 0.0f) ? (float)cr64[p + 1] : 0.0f;
    const float r2 = (d2 != 0.0f) ? (float)cr64[p + 2] : 0.0f;
    r[p] = r0; r[p + 1] = r1; r[p + 2] = r2;
    d[p]     = it * (d0 * r0 + d3 * r1 + d4 * r2);
    d[p + 1] = it * (d3 * r0 + d1 * r1 + d5 * r2);
    d[p + 2] = it * (d4 * r0 + d5 * r1 + d2 * r2);
    x[p] = 0.0f; x[p + 1] = 0.0f; x[p + 2] = 0.0f;
}

__kernel void pre_init_exp_rb_b3(const float it, const int deg1,
                                 __global const int *map, __global const int *sref, __global const int *srot,
                                 __global const float *sr32, __global const float *dinv, __global const float *dinv3,
                                 __global const double *cr64, __global float *r, __global float *x,
                                 __global float *d, __global float *u32)
{
    const int k = (int)get_global_id(0), j = map[k];
    if (j >= 0) {
        const int p = 3 * j, p6 = 6 * j;
        const float d0 = dinv3[p6], d1 = dinv3[p6 + 1], d2 = dinv3[p6 + 2];
        const float d3 = dinv3[p6 + 3], d4 = dinv3[p6 + 4], d5 = dinv3[p6 + 5];
        const float r0 = (d0 != 0.0f) ? (float)cr64[p]     : 0.0f;
        const float r1 = (d1 != 0.0f) ? (float)cr64[p + 1] : 0.0f;
        const float r2 = (d2 != 0.0f) ? (float)cr64[p + 2] : 0.0f;
        const float x0 = it * (d0 * r0 + d3 * r1 + d4 * r2);
        const float x1 = it * (d3 * r0 + d1 * r1 + d5 * r2);
        const float x2 = it * (d4 * r0 + d5 * r1 + d2 * r2);
        r[p] = r0; r[p + 1] = r1; r[p + 2] = r2;
        if (deg1) { x[p] = x0; x[p + 1] = x1; x[p + 2] = x2; }
        else { d[p] = x0; d[p + 1] = x1; d[p + 2] = x2; x[p] = 0.0f; x[p + 1] = 0.0f; x[p + 2] = 0.0f; }
        u32[3 * k] = x0; u32[3 * k + 1] = x1; u32[3 * k + 2] = x2;
        return;
    }
    const int s = -j - 1, a = 3 * sref[s], b = 3 * srot[s];
    const float rx = sr32[3 * s], ry = sr32[3 * s + 1], rz = sr32[3 * s + 2];
    const float ax = it * dinv[a]     * (float)cr64[a];
    const float ay = it * dinv[a + 1] * (float)cr64[a + 1];
    const float az = it * dinv[a + 2] * (float)cr64[a + 2];
    const float tx = it * dinv[b]     * (float)cr64[b];
    const float ty = it * dinv[b + 1] * (float)cr64[b + 1];
    const float tz = it * dinv[b + 2] * (float)cr64[b + 2];
    u32[3 * k]     = ax + ty * rz - tz * ry;
    u32[3 * k + 1] = ay + tz * rx - tx * rz;
    u32[3 * k + 2] = az + tx * ry - ty * rx;
}

__kernel void node_gather_post_f64_b3(const float c1p1, const float c2,
                                      __global const int *ptr, __global const int *inc, __global const float *fe32,
                                      __global const float *dinv3, __global const float *x, __global const float *r,
                                      __global const float *d, __global double *cz64)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe32, kd);
    const int k = 3 * n, k6 = 6 * n;
    const float d0 = dinv3[k6], d1 = dinv3[k6 + 1], d2 = dinv3[k6 + 2];
    const float d3 = dinv3[k6 + 3], d4 = dinv3[k6 + 4], d5 = dinv3[k6 + 5];
    const float rk0 = (d0 != 0.0f) ? (r[k]     - kd[0]) : 0.0f;
    const float rk1 = (d1 != 0.0f) ? (r[k + 1] - kd[1]) : 0.0f;
    const float rk2 = (d2 != 0.0f) ? (r[k + 2] - kd[2]) : 0.0f;
    cz64[k]     = (d0 != 0.0f) ? (double)(x[k]     + c1p1 * d[k]     + c2 * (d0 * rk0 + d3 * rk1 + d4 * rk2)) : 0.0;
    cz64[k + 1] = (d1 != 0.0f) ? (double)(x[k + 1] + c1p1 * d[k + 1] + c2 * (d3 * rk0 + d1 * rk1 + d5 * rk2)) : 0.0;
    cz64[k + 2] = (d2 != 0.0f) ? (double)(x[k + 2] + c1p1 * d[k + 2] + c2 * (d4 * rk0 + d5 * rk1 + d2 * rk2)) : 0.0;
}

__kernel void node_gather_post_f64_i16_b3(const float c1p1, const float c2,
                                          __global const int *ptr, __global const int *inc16, __global const short *fe16,
                                          __global const float *dinv3, __global const float *x, __global const float *r,
                                          __global const float *d, __global double *cz64)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int k = 3 * n, k6 = 6 * n;
    const float d0 = dinv3[k6], d1 = dinv3[k6 + 1], d2 = dinv3[k6 + 2];
    const float d3 = dinv3[k6 + 3], d4 = dinv3[k6 + 4], d5 = dinv3[k6 + 5];
    const float rk0 = (d0 != 0.0f) ? (r[k]     - kd[0]) : 0.0f;
    const float rk1 = (d1 != 0.0f) ? (r[k + 1] - kd[1]) : 0.0f;
    const float rk2 = (d2 != 0.0f) ? (r[k + 2] - kd[2]) : 0.0f;
    cz64[k]     = (d0 != 0.0f) ? (double)(x[k]     + c1p1 * d[k]     + c2 * (d0 * rk0 + d3 * rk1 + d4 * rk2)) : 0.0;
    cz64[k + 1] = (d1 != 0.0f) ? (double)(x[k + 1] + c1p1 * d[k + 1] + c2 * (d3 * rk0 + d1 * rk1 + d5 * rk2)) : 0.0;
    cz64[k + 2] = (d2 != 0.0f) ? (double)(x[k + 2] + c1p1 * d[k + 2] + c2 * (d4 * rk0 + d5 * rk1 + d2 * rk2)) : 0.0;
}

__kernel void node_gather_post_f64_rb_b3(const float c1p1, const float c2,
                                         __global const int *ptr, __global const int *inc, __global const float *fe32,
                                         __global const int *map, __global const int *rslot, __global const float *dinv3,
                                         __global float *y32, __global const float *x, __global const float *r,
                                         __global const float *d, __global double *cz64)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe32, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y32[3 * n] = kd[0]; y32[3 * n + 1] = kd[1]; y32[3 * n + 2] = kd[2];
        return;
    }
    const int k = 3 * j, k6 = 6 * j;
    const float d0 = dinv3[k6], d1 = dinv3[k6 + 1], d2 = dinv3[k6 + 2];
    const float d3 = dinv3[k6 + 3], d4 = dinv3[k6 + 4], d5 = dinv3[k6 + 5];
    const float rk0 = (d0 != 0.0f) ? (r[k]     - kd[0]) : 0.0f;
    const float rk1 = (d1 != 0.0f) ? (r[k + 1] - kd[1]) : 0.0f;
    const float rk2 = (d2 != 0.0f) ? (r[k + 2] - kd[2]) : 0.0f;
    cz64[k]     = (d0 != 0.0f) ? (double)(x[k]     + c1p1 * d[k]     + c2 * (d0 * rk0 + d3 * rk1 + d4 * rk2)) : 0.0;
    cz64[k + 1] = (d1 != 0.0f) ? (double)(x[k + 1] + c1p1 * d[k + 1] + c2 * (d3 * rk0 + d1 * rk1 + d5 * rk2)) : 0.0;
    cz64[k + 2] = (d2 != 0.0f) ? (double)(x[k + 2] + c1p1 * d[k + 2] + c2 * (d4 * rk0 + d5 * rk1 + d2 * rk2)) : 0.0;
}

__kernel void node_gather_post_f64_rb_i16_b3(const float c1p1, const float c2,
                                             __global const int *ptr, __global const int *inc16, __global const short *fe16,
                                             __global const int *map, __global const int *rslot, __global const float *dinv3,
                                             __global float *y32, __global const float *x, __global const float *r,
                                             __global const float *d, __global double *cz64)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y32[3 * n] = kd[0]; y32[3 * n + 1] = kd[1]; y32[3 * n + 2] = kd[2];
        return;
    }
    const int k = 3 * j, k6 = 6 * j;
    const float d0 = dinv3[k6], d1 = dinv3[k6 + 1], d2 = dinv3[k6 + 2];
    const float d3 = dinv3[k6 + 3], d4 = dinv3[k6 + 4], d5 = dinv3[k6 + 5];
    const float rk0 = (d0 != 0.0f) ? (r[k]     - kd[0]) : 0.0f;
    const float rk1 = (d1 != 0.0f) ? (r[k + 1] - kd[1]) : 0.0f;
    const float rk2 = (d2 != 0.0f) ? (r[k + 2] - kd[2]) : 0.0f;
    cz64[k]     = (d0 != 0.0f) ? (double)(x[k]     + c1p1 * d[k]     + c2 * (d0 * rk0 + d3 * rk1 + d4 * rk2)) : 0.0;
    cz64[k + 1] = (d1 != 0.0f) ? (double)(x[k + 1] + c1p1 * d[k + 1] + c2 * (d3 * rk0 + d1 * rk1 + d5 * rk2)) : 0.0;
    cz64[k + 2] = (d2 != 0.0f) ? (double)(x[k + 2] + c1p1 * d[k + 2] + c2 * (d4 * rk0 + d5 * rk1 + d2 * rk2)) : 0.0;
}
#else
// Fused node_gather + Chebyshev update for non-ident (rigid body) meshes. Global size N.
__kernel void node_gather_cheb_rb(const float c1, const float c2,
                                  __global const int *ptr, __global const int *inc, __global const float *fe,
                                  __global const int *map, __global const int *rslot, __global const float *dinv,
                                  __global float *y, __global float *x, __global float *r, __global float *d)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y[3 * n] = kd[0]; y[3 * n + 1] = kd[1]; y[3 * n + 2] = kd[2];
        return;
    }
    for (int i = 0; i < 3; i++) {
        const int q = 3 * j + i;
        const float di = dinv[q], dk = d[q], rk = (di != 0.0f) ? (r[q] - kd[i]) : 0.0f;
        x[q] += dk; r[q] = rk; d[q] = c1 * dk + c2 * di * rk;
    }
}

// Single-pass workgroup reduction + Chebyshev update for rigid ref/rot nodes (global = R * 256, local = 256).
__kernel void rigid_finish_cheb(const float c1, const float c2,
                                __global const int *rj, __global const int *keep, __global const int *xptr, __global const int *xs,
                                __global const int *isrot, __global const int *snode, __global const float *sr,
                                __global const float *y, __global const float *dinv,
                                __global float *x, __global float *r, __global float *d)
{
    __local float sm0[256], sm1[256], sm2[256];
    const int b = (int)get_group_id(0), tid = (int)get_local_id(0);
    const int j = rj[b];
    rigid_force_sum(j, xptr, xs, isrot, snode, sr, y, sm0, sm1, sm2);
    if (tid == 0) {
        const int k = 3 * keep[j];
        const float kd[3] = {y[k] + sm0[0], y[k + 1] + sm1[0], y[k + 2] + sm2[0]};
        for (int i = 0; i < 3; i++) {
            const int q = 3 * j + i;
            const float di = dinv[q], dk = d[q], rk = (di != 0.0f) ? (r[q] - kd[i]) : 0.0f;
            x[q] += dk; r[q] = rk; d[q] = c1 * dk + c2 * di * rk;
        }
    }
}

// Fused node_gather_cheb_rb + expand_q write to u32 (for degree >= 2 rigid-body meshes). Global size N.
__kernel void node_gather_cheb_rb_exp(const float c1, const float c2,
                                      __global const int *ptr, __global const int *inc, __global const float *fe,
                                      __global const int *map, __global const int *rslot, __global const float *dinv,
                                      __global float *y, __global float *x, __global float *r, __global float *d,
                                      __global float *u32)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y[3 * n] = kd[0]; y[3 * n + 1] = kd[1]; y[3 * n + 2] = kd[2];
        return;
    }
    for (int i = 0; i < 3; i++) {
        const int q = 3 * j + i;
        const float di = dinv[q], dk = d[q], rk = (di != 0.0f) ? (r[q] - kd[i]) : 0.0f;
        const float dn = (di != 0.0f) ? (c1 * dk + c2 * di * rk) : 0.0f;
        x[q] += dk; r[q] = rk; d[q] = dn;
        u32[3 * n + i] = dn;
    }
}

// Single-WG rigid finish + slave expand_q to u32 (global = 256, local = 256, R <= 16): kills expand_q launch on degree>=2!
__kernel void rigid_finish_cheb_exp(const float c1, const float c2, const int R, const int S,
                                    __global const int *rj, __global const int *keep, __global const int *xptr, __global const int *xs,
                                    __global const int *isrot, __global const int *snode, __global const int *sref, __global const int *srot,
                                    __global const float *sr, __global const float *y, __global const float *dinv,
                                    __global float *x, __global float *r, __global float *d, __global float *u32)
{
    __local float sm0[256], sm1[256], sm2[256];
    const int tid = (int)get_local_id(0);
    for (int b = 0; b < R; b++) {
        const int j = rj[b];
        rigid_force_sum(j, xptr, xs, isrot, snode, sr, y, sm0, sm1, sm2);
        if (tid == 0) {
            const int k = 3 * keep[j];
            const float kd[3] = {y[k] + sm0[0], y[k + 1] + sm1[0], y[k + 2] + sm2[0]};
            for (int i = 0; i < 3; i++) {
                const int q = 3 * j + i;
                const float di = dinv[q], dk = d[q], rk = (di != 0.0f) ? (r[q] - kd[i]) : 0.0f;
                const float dn = (di != 0.0f) ? (c1 * dk + c2 * di * rk) : 0.0f;
                x[q] += dk; r[q] = rk; d[q] = dn;
                u32[k + i] = dn;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int s = tid; s < S; s += 256) {
        const int a = 3 * sref[s], b = 3 * srot[s], k = 3 * snode[s];
        const float rx = sr[3 * s], ry = sr[3 * s + 1], rz = sr[3 * s + 2];
        const float ax = d[a], ay = d[a + 1], az = d[a + 2];
        const float tx = d[b], ty = d[b + 1], tz = d[b + 2];
        u32[k]     = ax + ty * rz - tz * ry;
        u32[k + 1] = ay + tz * rx - tx * rz;
        u32[k + 2] = az + tx * ry - ty * rx;
    }
}

// Helper: weighted sum of r over the restriction entries [z0, ze).
static inline void restrict_sum(const int z0, const int ze, __global const int *rcol, __global const float *rw,
                                __global const float *r, float out[3])
{
    int z = z0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
    for (; z + 1 < ze; z += 2) {
        const int q0 = 3 * rcol[z], q1 = 3 * rcol[z + 1];
        const float w0 = rw[z], w1 = rw[z + 1];
        s0 += w0 * r[q0]; s1 += w0 * r[q0 + 1]; s2 += w0 * r[q0 + 2];
        t0 += w1 * r[q1]; t1 += w1 * r[q1 + 1]; t2 += w1 * r[q1 + 2];
    }
    if (z < ze) {
        const int q0 = 3 * rcol[z]; const float w0 = rw[z];
        s0 += w0 * r[q0]; s1 += w0 * r[q0 + 1]; s2 += w0 * r[q0 + 2];
    }
    out[0] = s0 + t0; out[1] = s1 + t1; out[2] = s2 + t2;
}

// uc = P' r at coarse node k (r is already masked zero on fixed dofs by node_gather_cheb[_rb]). Global size: coarse nodes.
__kernel void coarse_restrict(__global const int *rptr, __global const int *rcol, __global const float *rw,
                              __global const float *r, __global float *uc)
{
    const int k = (int)get_global_id(0);
    float s[3];
    restrict_sum(rptr[k], rptr[k + 1], rcol, rw, r, s);
    uc[3 * k] = s[0]; uc[3 * k + 1] = s[1]; uc[3 * k + 2] = s[2];
}

static inline void prolong_one(const int j, __global const int *c1, __global const int *c2,
                               __global const float *uc, __global const float *dinv, float out[3])
{
    const int a = c1[j], b = c2[j];
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    if (a >= 0) {
        o0 = uc[3 * a]; o1 = uc[3 * a + 1]; o2 = uc[3 * a + 2];
        if (b >= 0) { o0 = 0.5f * (o0 + uc[3 * b]); o1 = 0.5f * (o1 + uc[3 * b + 1]); o2 = 0.5f * (o2 + uc[3 * b + 2]); }
    }
    const int p = 3 * j;
    out[0] = dinv[p]     != 0.0f ? o0 : 0.0f;
    out[1] = dinv[p + 1] != 0.0f ? o1 : 0.0f;
    out[2] = dinv[p + 2] != 0.0f ? o2 : 0.0f;
}

// d = mask P uc at fine q-node p. Global size: fine q-nodes.
__kernel void coarse_prolong(__global const int *c1, __global const int *c2, __global const float *uc,
                             __global const float *dinv, __global float *d)
{
    const int p = (int)get_global_id(0);
    float o[3];
    prolong_one(p, c1, c2, uc, dinv, o);
    d[3 * p] = o[0]; d[3 * p + 1] = o[1]; d[3 * p + 2] = o[2];
}

// ---- Device tet4 AMG level (3x3 block float32 CSR smoother + R/P) ----
// Fused zero-start: p = x = a0 * dinv * b. Global size n4.
__kernel void bsr3_zero_start(const float a0, __global const float *dinv, __global const float *b,
                              __global float *p, __global float *x)
{
    const size_t i = get_global_id(0);
    const float v = a0 * dinv[i] * b[i];
    p[i] = v;
    x[i] = v;
}

// Fused prolongation add: z[i] += (P u)[i]. Global size n4.
__kernel void csr_mv_add(__global const int *ptr, __global const int *col, __global const float *val,
                         __global const float *u, __global float *z)
{
    const int i = (int)get_global_id(0);
    float s = 0.0f;
    for (int k = ptr[i]; k < ptr[i + 1]; k++) s += val[k] * u[col[k]];
    z[i] += s;
}

// Build dinv on device from gathered node diagonal y (ident=true). Global size n.
__kernel void diag_to_dinv_id(__global const uchar *fixed, __global const float *y, __global float *dinv)
{
    const size_t i = get_global_id(0);
    const float v = y[i];
    dinv[i] = (fixed[i] || !(v > 0.0f)) ? 0.0f : (1.0f / v);
}

// Build dinv on device from gathered node diagonal y via keep map (ident=false). Global size Q.
__kernel void diag_to_dinv(__global const int *keep, __global const uchar *fixed,
                           __global const float *y, __global float *dinv)
{
    const int j = (int)get_global_id(0), k = keep[j];
    for (int i = 0; i < 3; i++) {
        const int p = 3 * j + i;
        const float v = y[3 * k + i];
        dinv[p] = (fixed[p] || !(v > 0.0f)) ? 0.0f : (1.0f / v);
    }
}

// ---- Level 1 coalesced SELL-32 scalar CSR32 smoother + long-row split + coarsest dense inverse ----
__kernel void csr_to_sell32(const int n, const int max_len,
                            __global const int *ptr, __global const int *col, __global const float *val,
                            __global const int *cptr, __global int *scol, __global float *sval)
{
    const int i = (int)get_global_id(0);
    const int c = i >> 5, l = i & 31;
    const int s0 = cptr[c], len = cptr[c + 1] - s0;
    const int o0 = (i < n) ? ptr[i] : 0;
    const int raw_len = (i < n) ? (ptr[i + 1] - o0) : 0;
    const int is_long = raw_len > max_len;
    const int rlen = is_long ? 0 : raw_len;
    for (int k = 0; k < len; k++) {
        const int idx = ((s0 + k) << 5) + l;
        if (k < rlen) { scol[idx] = col[o0 + k]; sval[idx] = val[o0 + k]; }
        else { scol[idx] = (k == 0 && is_long) ? -1 : 0; sval[idx] = 0.0f; }
    }
}

__kernel void csr_sell32_cheb_step_pp(const int n, const float a, const float bb,
                                      __global const int *cptr, __global const int *scol, __global const float *sval,
                                      __global const float *dinv, __global const float *b,
                                      __global const float *xin, __global float *p, __global float *xout)
{
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    const int c = i >> 5, l = i & 31;
    const int s0 = cptr[c], se = cptr[c + 1];
    if (s0 < se && scol[(s0 << 5) + l] < 0) return;
    float sum = 0.0f;
    for (int slot = s0; slot < se; slot++) {
        const int idx = (slot << 5) + l;
        sum += sval[idx] * xin[scol[idx]];
    }
    const float pv = a * dinv[i] * (b[i] - sum) + bb * p[i];
    p[i] = pv;
    xout[i] = xin[i] + pv;
}

__kernel void csr_long_cheb_step_pp(const float a, const float bb, __global const int *lrows,
                                    __global const int *ptr, __global const int *col, __global const float *val,
                                    __global const float *dinv, __global const float *b,
                                    __global const float *xin, __global float *p, __global float *xout)
{
    __local float sm[256];
    const int i = lrows[get_group_id(0)], tid = (int)get_local_id(0);
    float s = 0.0f;
    for (int k = ptr[i] + tid; k < ptr[i + 1]; k += 256) s += val[k] * xin[col[k]];
    GROUP_SUM(sm, tid, s, 128)
    if (tid == 0) {
        const float pv = a * dinv[i] * (b[i] - sm[0]) + bb * p[i];
        p[i] = pv;
        xout[i] = xin[i] + pv;
    }
}

__kernel void csr_sell32_res(const int n, __global const int *cptr, __global const int *scol, __global const float *sval,
                             __global const float *b, __global const float *x, __global float *t)
{
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    const int c = i >> 5, l = i & 31;
    const int s0 = cptr[c], se = cptr[c + 1];
    if (s0 < se && scol[(s0 << 5) + l] < 0) return;
    float sum = 0.0f;
    for (int slot = s0; slot < se; slot++) {
        const int idx = (slot << 5) + l;
        sum += sval[idx] * x[scol[idx]];
    }
    t[i] = b[i] - sum;
}

__kernel void csr_long_res(__global const int *lrows, __global const int *ptr, __global const int *col, __global const float *val,
                           __global const float *b, __global const float *x, __global float *t)
{
    __local float sm[256];
    const int i = lrows[get_group_id(0)], tid = (int)get_local_id(0);
    float s = 0.0f;
    for (int k = ptr[i] + tid; k < ptr[i + 1]; k += 256) s += val[k] * x[col[k]];
    GROUP_SUM(sm, tid, s, 128)
    if (tid == 0) t[i] = b[i] - sm[0];
}

// ---- Level 1 as SELL-32 of 6x6 blocks in two byte planes (quant_pack.hpp, BlockQ8) ----
// Work item = group of up to 6 rows with one column pattern. The matrix is S A S with a unit diagonal, which is not stored
// but applied in float32; every vector is in the scaled space (r = S b, x = S^-1 u). An entry is scale * (hi + lo / 256):
//   hi alone (int8, 42 bytes per block instead of 288) drives the smoother, which only ever works on a correction d from
//   zero: 7 bits on the whole solution would spoil the rows of A times a smooth vector, on a correction they do not;
//   hi and lo (16 bits) update the residual once per smoothing, r -= A d.
// A slot that a short row does not use has scale 0. Groups of less than 6 rows read up to 5 entries past their own columns,
// with codes 0: the vectors that A multiplies have 8 spare zeros at the end.
#define Q8B6_HI(w) convert_float4(as_char4(val[base + 32 * w]))
#define Q8B6_HL(w) (convert_float4(as_char4(val[base + 32 * w])) + 0.00390625f * convert_float4(as_char4(lo[base + 32 * w])))
#define Q8B6_ROWS(Y) \
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f; \
    for (int slot = cptr[I >> 5], se = cptr[(I >> 5) + 1]; slot < se; slot++) { \
        const int idx = (slot << 5) + (I & 31), base = slot * 288 + (I & 31); \
        const float h = vload_half(idx, scl); \
        const __global float *yc = Y + col[idx]; \
        const float4 u = h * vload4(0, yc); \
        const float2 v = h * vload2(0, yc + 4); \
        const float4 a0 = Q8B6_HI(0), a1 = Q8B6_HI(1), a2 = Q8B6_HI(2), a3 = Q8B6_HI(3), a4 = Q8B6_HI(4), a5 = Q8B6_HI(5), a6 = Q8B6_HI(6), a7 = Q8B6_HI(7), a8 = Q8B6_HI(8); \
        s0 += a0.x * u.x + a0.y * u.y + a0.z * u.z + a0.w * u.w + a1.x * v.x + a1.y * v.y; \
        s1 += a1.z * u.x + a1.w * u.y + a2.x * u.z + a2.y * u.w + a2.z * v.x + a2.w * v.y; \
        s2 += a3.x * u.x + a3.y * u.y + a3.z * u.z + a3.w * u.w + a4.x * v.x + a4.y * v.y; \
        s3 += a4.z * u.x + a4.w * u.y + a5.x * u.z + a5.y * u.w + a5.z * v.x + a5.w * v.y; \
        s4 += a6.x * u.x + a6.y * u.y + a6.z * u.z + a6.w * u.w + a7.x * v.x + a7.y * v.y; \
        s5 += a7.z * u.x + a7.w * u.y + a8.x * u.z + a8.y * u.w + a8.z * v.x + a8.w * v.y; \
    }
#define Q8B6_ROWS16(Y) \
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f; \
    for (int slot = cptr[I >> 5], se = cptr[(I >> 5) + 1]; slot < se; slot++) { \
        const int idx = (slot << 5) + (I & 31), base = slot * 288 + (I & 31); \
        const float h = vload_half(idx, scl); \
        const __global float *yc = Y + col[idx]; \
        const float4 u = h * vload4(0, yc); \
        const float2 v = h * vload2(0, yc + 4); \
        const float4 a0 = Q8B6_HL(0), a1 = Q8B6_HL(1), a2 = Q8B6_HL(2), a3 = Q8B6_HL(3), a4 = Q8B6_HL(4), a5 = Q8B6_HL(5), a6 = Q8B6_HL(6), a7 = Q8B6_HL(7), a8 = Q8B6_HL(8); \
        s0 += a0.x * u.x + a0.y * u.y + a0.z * u.z + a0.w * u.w + a1.x * v.x + a1.y * v.y; \
        s1 += a1.z * u.x + a1.w * u.y + a2.x * u.z + a2.y * u.w + a2.z * v.x + a2.w * v.y; \
        s2 += a3.x * u.x + a3.y * u.y + a3.z * u.z + a3.w * u.w + a4.x * v.x + a4.y * v.y; \
        s3 += a4.z * u.x + a4.w * u.y + a5.x * u.z + a5.y * u.w + a5.z * v.x + a5.w * v.y; \
        s4 += a6.x * u.x + a6.y * u.y + a6.z * u.z + a6.w * u.w + a7.x * v.x + a7.y * v.y; \
        s5 += a7.z * u.x + a7.w * u.y + a8.x * u.z + a8.y * u.w + a8.z * v.x + a8.w * v.y; \
    }

// Chebyshev step on the correction: p = a (r - A d) + bb p, dout = d + p. Global size: groups, rounded up to 32.
__kernel void q8b6_step(const int nbr, const float a, const float bb,
                        __global const int *cptr, __global const int *col, __global const uint *val, __global const half *scl,
                        __global const int *rmeta, __global const float *r, __global float *p,
                        __global const float *d, __global float *dout)
{
    const int I = (int)get_global_id(0);
    if (I >= nbr) return;
    Q8B6_ROWS(d)
    const int r0 = rmeta[I] & 0x0fffffff, nk = rmeta[I] >> 28;
#define Q8B6_OUT(q, s) if (nk > q) { const float y = d[r0 + q], pv = a * (r[r0 + q] - y - s) + bb * p[r0 + q]; p[r0 + q] = pv; dout[r0 + q] = y + pv; }
    Q8B6_OUT(0, s0) Q8B6_OUT(1, s1) Q8B6_OUT(2, s2) Q8B6_OUT(3, s3) Q8B6_OUT(4, s4) Q8B6_OUT(5, s5)
#undef Q8B6_OUT
}

// Take the correction in: r -= A d, x = keep x + d, and the residual in the physical space, t = sd r.
__kernel void q8b6_update(const int nbr,
                          __global const int *cptr, __global const int *col, __global const uint *val, __global const half *scl,
                          __global const int *rmeta, __global const uint *lo, __global const float *sd,
                          __global float *r, __global float *x, __global float *t, const float keep, __global const float *d)
{
    const int I = (int)get_global_id(0);
    if (I >= nbr) return;
    Q8B6_ROWS16(d)
    const int r0 = rmeta[I] & 0x0fffffff, nk = rmeta[I] >> 28;
#define Q8B6_OUT(q, s) if (nk > q) { const int i = r0 + q; const float y = d[i], v = r[i] - y - s; r[i] = v; t[i] = sd[i] * v; x[i] = keep != 0.0f ? x[i] + y : y; }
    Q8B6_OUT(0, s0) Q8B6_OUT(1, s1) Q8B6_OUT(2, s2) Q8B6_OUT(3, s3) Q8B6_OUT(4, s4) Q8B6_OUT(5, s5)
#undef Q8B6_OUT
}

// x = s x, in place.
__kernel void vec_scale(__global const float *s, __global float *x)
{
    const size_t i = get_global_id(0);
    x[i] *= s[i];
}

// First Chebyshev step from zero: p = d = a r.
__kernel void vec_zero_start(const float a, __global const float *r, __global float *p, __global float *d)
{
    const size_t i = get_global_id(0);
    const float v = a * r[i];
    p[i] = v;
    d[i] = v;
}

// y = sd (P u)
__kernel void csr_mv_s(__global const int *ptr, __global const int *col, __global const float *val,
                       __global const float *sd, __global const float *u, __global float *y)
{
    const int i = (int)get_global_id(0);
    float s = 0.0f;
    for (int k = ptr[i]; k < ptr[i + 1]; k++) s += val[k] * u[col[k]];
    y[i] = sd[i] * s;
}

// The solution in the physical space: d = sdi (x + d)
__kernel void vec_add_scale(__global const float *sdi, __global const float *x, __global float *d)
{
    const size_t i = get_global_id(0);
    d[i] = sdi[i] * (x[i] + d[i]);
}

// Coalesced symmetric dense matvec: x[i] = sum_j Ainv[j*n + i] * b[j] (Ainv symmetric). Global size ((n+63)/64)*64.
__kernel void dense_mv_sym(const int n, __global const float *Ainv, __global const float *b, __global float *x)
{
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int j = 0;
    for (; j + 3 < n; j += 4) {
        s0 += Ainv[(j + 0) * n + i] * b[j + 0];
        s1 += Ainv[(j + 1) * n + i] * b[j + 1];
        s2 += Ainv[(j + 2) * n + i] * b[j + 2];
        s3 += Ainv[(j + 3) * n + i] * b[j + 3];
    }
    for (; j < n; j++) s0 += Ainv[j * n + i] * b[j];
    x[i] = (s0 + s1) + (s2 + s3);
}

// ---- Wave 5 fused float32 V-cycle kernels (built in p_q) ----
// Degree-1 pre-smooth gather: r = mask(r - Kd) (skips reading/writing x and d completely). Global size N.
__kernel void node_gather_pre1(__global const int *ptr, __global const int *inc, __global const float *fe32,
                               __global const float *dinv, __global float *r)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe32, kd);
    const int k = 3 * n;
    r[k]     = dinv[k]     != 0.0f ? (r[k]     - kd[0]) : 0.0f;
    r[k + 1] = dinv[k + 1] != 0.0f ? (r[k + 1] - kd[1]) : 0.0f;
    r[k + 2] = dinv[k + 2] != 0.0f ? (r[k + 2] - kd[2]) : 0.0f;
}

// Degree-1 pre-smooth gather for rigid-body meshes: r = mask(r - Kd). Global size N.
__kernel void node_gather_pre1_rb(__global const int *ptr, __global const int *inc, __global const float *fe32,
                                  __global const int *map, __global const int *rslot, __global const float *dinv,
                                  __global float *y32, __global float *r)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe32, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y32[3 * n] = kd[0]; y32[3 * n + 1] = kd[1]; y32[3 * n + 2] = kd[2];
        return;
    }
    const int k = 3 * j;
    r[k]     = dinv[k]     != 0.0f ? (r[k]     - kd[0]) : 0.0f;
    r[k + 1] = dinv[k + 1] != 0.0f ? (r[k + 1] - kd[1]) : 0.0f;
    r[k + 2] = dinv[k + 2] != 0.0f ? (r[k + 2] - kd[2]) : 0.0f;
}

// Single-pass rigid reduction for degree-1 pre-smooth: r = mask(r - Kd) (global = R * 256, local = 256).
__kernel void rigid_finish_pre1(__global const int *rj, __global const int *keep, __global const int *xptr, __global const int *xs,
                                __global const int *isrot, __global const int *snode, __global const float *sr32,
                                __global const float *y32, __global const float *dinv, __global float *r)
{
    __local float sm0[256], sm1[256], sm2[256];
    const int b = (int)get_group_id(0), tid = (int)get_local_id(0);
    const int j = rj[b];
    rigid_force_sum(j, xptr, xs, isrot, snode, sr32, y32, sm0, sm1, sm2);
    if (tid == 0) {
        const int k = 3 * keep[j], q = 3 * j;
        const float kd0 = y32[k] + sm0[0], kd1 = y32[k + 1] + sm1[0], kd2 = y32[k + 2] + sm2[0];
        r[q]     = dinv[q]     != 0.0f ? (r[q]     - kd0) : 0.0f;
        r[q + 1] = dinv[q + 1] != 0.0f ? (r[q + 1] - kd1) : 0.0f;
        r[q + 2] = dinv[q + 2] != 0.0f ? (r[q + 2] - kd2) : 0.0f;
    }
}

// Fused coarse_prolong + expand_q for rigid-body meshes: writes both d[3*j] and u32[3*k]. Global size N.
__kernel void coarse_prolong_exp_rb(__global const int *map, __global const int *sref, __global const int *srot,
                                    __global const float *sr32, __global const int *c1, __global const int *c2,
                                    __global const float *uc, __global const float *dinv,
                                    __global float *d, __global float *u32)
{
    const int k = (int)get_global_id(0), j = map[k];
    if (j >= 0) {
        float o[3];
        prolong_one(j, c1, c2, uc, dinv, o);
        const int p = 3 * j;
        d[p] = o[0]; d[p + 1] = o[1]; d[p + 2] = o[2];
        u32[3 * k] = o[0]; u32[3 * k + 1] = o[1]; u32[3 * k + 2] = o[2];
        return;
    }
    const int s = -j - 1;
    float a[3], th[3];
    prolong_one(sref[s], c1, c2, uc, dinv, a);
    prolong_one(srot[s], c1, c2, uc, dinv, th);
    const float rx = sr32[3 * s], ry = sr32[3 * s + 1], rz = sr32[3 * s + 2];
    u32[3 * k]     = a[0] + th[1] * rz - th[2] * ry;
    u32[3 * k + 1] = a[1] + th[2] * rx - th[0] * rz;
    u32[3 * k + 2] = a[2] + th[0] * ry - th[1] * rx;
}

// The tet4 matrix of the scaled FP16 smoother in SELL-32, in one of two formats:
//   half     column (3 J) in scol, 9 halves per block in sval_h: 22 bytes per block; a row that is too long has column -1.
//   T4_Q8    one uint4 (16 bytes) per block: 9 codes of 11 bits and a 29-bit block column, one float scale per scalar row in
//            rscale (negative: a row that is too long). The unit diagonal is not stored but applied in float32.
//            8 bits are not enough on this level: with 7 bits the scaled matrix is indefinite and the CG diverges.
//            Bits: w0 = c0 c1 J[0:10], w1 = c2 c3 J[10:20], w2 = c4 c5 J[20:30], w3 = c6 c7 c8 (c8 even, 10 bits stored).
#ifdef T4_Q8
#define T4_SELL_ARGS __global const int *cptr, __global const float *rscale, __global const uint4 *sval_q
#define T4_SELL_PASS cptr, rscale, sval_q
#define T4_LONG_ROW (rscale[i3] < 0.0f)
#define T4_DIAG_SUB(Y) s0 -= Y[i3]; s1 -= Y[i3 + 1]; s2 -= Y[i3 + 2];
#define T4_SELL_SUB(Y) { \
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f; \
    for (int k = (s0_slot << 5) + l, ke = se << 5; k < ke; k += 32) { \
        const uint4 w = sval_q[k]; \
        const int col = 3 * (int)((w.x & 1023u) | ((w.y & 1023u) << 10) | ((w.z & 1023u) << 20)); \
        const float4 a = convert_float4(as_int4(w & 0xffe00000u)), b = convert_float4(as_int4((w << 11) & 0xffe00000u)); \
        const float y0 = Y[col], y1 = Y[col + 1], y2 = Y[col + 2]; \
        q0 += a.x * y0 + b.x * y1 + a.y * y2; \
        q1 += b.y * y0 + a.z * y1 + b.z * y2; \
        q2 += a.w * y0 + b.w * y1 + (float)(int)(w.w << 22) * y2; \
    } \
    s0 -= rscale[i3] * q0; s1 -= rscale[i3 + 1] * q1; s2 -= rscale[i3 + 2] * q2; }
#else
#define T4_SELL_ARGS __global const int *cptr, __global const int *scol, __global const half *sval_h
#define T4_SELL_PASS cptr, scol, sval_h
#define T4_LONG_ROW (s0_slot < se && scol[(s0_slot << 5) + l] < 0)
#define T4_DIAG_SUB(Y)
#define T4_SELL_SUB(Y) \
    for (int slot = s0_slot; slot < se; slot++) { \
        const int col = scol[(slot << 5) + l]; \
        const float y0 = Y[col], y1 = Y[col + 1], y2 = Y[col + 2]; \
        const int base = (slot * 9) * 32 + l; \
        s0 -= vload_half(base + 0 * 32, sval_h) * y0 + vload_half(base + 1 * 32, sval_h) * y1 + vload_half(base + 2 * 32, sval_h) * y2; \
        s1 -= vload_half(base + 3 * 32, sval_h) * y0 + vload_half(base + 4 * 32, sval_h) * y1 + vload_half(base + 5 * 32, sval_h) * y2; \
        s2 -= vload_half(base + 6 * 32, sval_h) * y0 + vload_half(base + 7 * 32, sval_h) * y1 + vload_half(base + 8 * 32, sval_h) * y2; \
    }
#endif

#ifdef T4_Q8
// One 3x3 block of the scaled matrix: S_I A_IJ S_J (point scaling) or Li_I A_IJ Li_J' (block scaling).
void t4_block_s(const int I, const int J, __global const float *v, __global const float *sd_inv, float *o)
{
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) o[3 * r + c] = (I == J && r == c) ? 0.0f : sd_inv[3 * I + r] * v[3 * r + c] * sd_inv[3 * J + c];
}
void t4_block_b3(const int I, const int J, __global const float *v, __global const float *Li_tri, float *o)
{
    const __global float *Li = Li_tri + 6 * I, *Lj = Li_tri + 6 * J;
    for (int c = 0; c < 3; c++) {
        o[c] = Li[0] * v[c];
        o[3 + c] = Li[1] * v[c] + Li[2] * v[3 + c];
        o[6 + c] = Li[3] * v[c] + Li[4] * v[3 + c] + Li[5] * v[6 + c];
    }
    for (int r = 0; r < 3; r++) {
        const float t0 = o[3 * r], t1 = o[3 * r + 1], t2 = o[3 * r + 2];
        o[3 * r] = t0 * Lj[0];
        o[3 * r + 1] = t0 * Lj[1] + t1 * Lj[2];
        o[3 * r + 2] = t0 * Lj[3] + t1 * Lj[4] + t2 * Lj[5];
    }
}
// Pack into 11-bit codes. The rounding error of a code is carried to the next one of the same scalar row and column component:
// the row sums, and with them the action on smooth vectors, keep far more than 10 bits. Global size nchunk * 32.
#define BSR3_TO_SELL32_Q8(NAME, BLOCK, SKIP_DIAG) \
__kernel void NAME(const int nb, const int max_len, \
                   __global const int *bptr, __global const int *bcol, __global const float *bval, \
                   __global const float *sf, __global const int *cptr, __global float *rscale, __global uint4 *sval_q) \
{ \
    const int I = (int)get_global_id(0); \
    const int c = I >> 5, l = I & 31, s0 = cptr[c], len = cptr[c + 1] - s0; \
    const int o0 = (I < nb) ? bptr[I] : 0, o1 = (I < nb) ? bptr[I + 1] : 0; \
    const int is_long = o1 - o0 - (I < nb ? SKIP_DIAG : 0) > max_len; \
    float o[9], carry[9], mx[3] = {0.0f, 0.0f, 0.0f}, sc[3], inv[3]; \
    for (int k = o0; k < o1 && !is_long; k++) { \
        if (SKIP_DIAG && bcol[k] == I) continue; \
        BLOCK(I, bcol[k], bval + 9 * k, sf, o); \
        for (int m = 0; m < 9; m++) mx[m / 3] = fmax(mx[m / 3], fabs(o[m])); \
    } \
    for (int r = 0; r < 3; r++) { \
        sc[r] = is_long ? -1.0f : mx[r] / 1020.0f; \
        inv[r] = sc[r] > 0.0f ? 1.0f / sc[r] : 0.0f; \
        if (I < nb) rscale[3 * I + r] = is_long ? -1.0f : sc[r] * 0x1p-21f; \
    } \
    for (int m = 0; m < 9; m++) carry[m] = 0.0f; \
    int src = o0; \
    for (int k = 0; k < len; k++) { \
        uint q[9] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}, J = 0u; \
        while (SKIP_DIAG && src < o1 && bcol[src] == I) src++; \
        if (!is_long && src < o1) { \
            J = (uint)bcol[src]; \
            BLOCK(I, J, bval + 9 * src, sf, o); \
            for (int m = 0; m < 9; m++) { \
                const float t = o[m] * inv[m / 3] + carry[m]; \
                const float v = m < 8 ? clamp(rint(t), -1023.0f, 1023.0f) : 2.0f * clamp(rint(0.5f * t), -511.0f, 511.0f); \
                carry[m] = t - v; \
                q[m] = (uint)(int)v & 2047u; \
            } \
            src++; \
        } \
        sval_q[((s0 + k) << 5) + l] = (uint4)((q[0] << 21) | (q[1] << 10) | (J & 1023u), (q[2] << 21) | (q[3] << 10) | ((J >> 10) & 1023u), \
                                              (q[4] << 21) | (q[5] << 10) | (J >> 20), (q[6] << 21) | (q[7] << 10) | (q[8] >> 1)); \
    } \
}
BSR3_TO_SELL32_Q8(bsr3_to_sell32_q8, t4_block_s, 0)
BSR3_TO_SELL32_Q8(bsr3_to_sell32_q8_b3, t4_block_b3, 1)
#endif

// ---- Symmetrically-scaled FP16 (half) SELL-32 BSR3 smoother (2x lower DRAM traffic, guaranteed [-1,1] range!) ----
// Pack Ah = D^-1/2 A D^-1/2 into half sval_h. Global size nchunk * 32.
__kernel void bsr3_to_sell32_h(const int nb, const int max_len,
                               __global const int *bptr, __global const int *bcol, __global const float *bval,
                               __global const float *sd_inv, __global const int *cptr,
                               __global int *scol, __global half *sval_h)
{
    const int I = (int)get_global_id(0);
    const int c = I >> 5, l = I & 31;
    const int s0 = cptr[c], len = cptr[c + 1] - s0;
    const int o0 = (I < nb) ? bptr[I] : 0;
    const int raw_len = (I < nb) ? (bptr[I + 1] - o0) : 0;
    const int is_long = raw_len > max_len;
    const int rlen = is_long ? 0 : raw_len;
    const int i3 = 3 * I;
    const float si0 = (I < nb) ? sd_inv[i3] : 0.0f;
    const float si1 = (I < nb) ? sd_inv[i3 + 1] : 0.0f;
    const float si2 = (I < nb) ? sd_inv[i3 + 2] : 0.0f;
    for (int k = 0; k < len; k++) {
        const int slot = s0 + k;
        const int base = (slot * 9) * 32 + l;
        if (k < rlen) {
            const int col = 3 * bcol[o0 + k];
            scol[(slot << 5) + l] = col;
            const float sj0 = sd_inv[col], sj1 = sd_inv[col + 1], sj2 = sd_inv[col + 2];
            const __global float *v = bval + 9 * (o0 + k);
            vstore_half(si0 * v[0] * sj0, base + 0 * 32, sval_h);
            vstore_half(si0 * v[1] * sj1, base + 1 * 32, sval_h);
            vstore_half(si0 * v[2] * sj2, base + 2 * 32, sval_h);
            vstore_half(si1 * v[3] * sj0, base + 3 * 32, sval_h);
            vstore_half(si1 * v[4] * sj1, base + 4 * 32, sval_h);
            vstore_half(si1 * v[5] * sj2, base + 5 * 32, sval_h);
            vstore_half(si2 * v[6] * sj0, base + 6 * 32, sval_h);
            vstore_half(si2 * v[7] * sj1, base + 7 * 32, sval_h);
            vstore_half(si2 * v[8] * sj2, base + 8 * 32, sval_h);
        } else {
            scol[(slot << 5) + l] = (k == 0 && is_long) ? -1 : 0;
            for (int m = 0; m < 9; m++) vstore_half(0.0f, base + m * 32, sval_h);
        }
    }
}

// Coalesced FP16 SELL-32 Chebyshev step in scaled y-space (NO dinv loads, 2x less matrix bandwidth!). Global size nchunk * 32.
__kernel void sell32h_cheb_step_pp(const int nb, const float a, const float bb,
                                   T4_SELL_ARGS,
                                   __global const float *bh, __global const float *yin, __global float *p, __global float *yout)
{
    const int I = (int)get_global_id(0);
    if (I >= nb) return;
    const int c = I >> 5, l = I & 31, i3 = 3 * I;
    const int s0_slot = cptr[c], se = cptr[c + 1];
    if (T4_LONG_ROW) return;
    float s0 = bh[i3], s1 = bh[i3 + 1], s2 = bh[i3 + 2];
    T4_DIAG_SUB(yin)
    T4_SELL_SUB(yin)
    const float p0 = a * s0 + bb * p[i3];
    const float p1 = a * s1 + bb * p[i3 + 1];
    const float p2 = a * s2 + bb * p[i3 + 2];
    p[i3] = p0; p[i3 + 1] = p1; p[i3 + 2] = p2;
    yout[i3] = yin[i3] + p0; yout[i3 + 1] = yin[i3 + 1] + p1; yout[i3 + 2] = yin[i3 + 2] + p2;
}

// Coalesced FP16 SELL-32 residual back to physical space: t = sd * (bh - Ah * y) = b - A x. Global size nchunk * 32.
__kernel void sell32h_res(const int nb, T4_SELL_ARGS,
                          __global const float *sd, __global const float *bh, __global const float *y, __global float *t)
{
    const int I = (int)get_global_id(0);
    if (I >= nb) return;
    const int c = I >> 5, l = I & 31, i3 = 3 * I;
    const int s0_slot = cptr[c], se = cptr[c + 1];
    if (T4_LONG_ROW) return;
    float s0 = bh[i3], s1 = bh[i3 + 1], s2 = bh[i3 + 2];
    T4_DIAG_SUB(y)
    T4_SELL_SUB(y)
    t[i3] = sd[i3] * s0; t[i3 + 1] = sd[i3 + 1] * s1; t[i3 + 2] = sd[i3 + 2] * s2;
}

// Fused FP16 SELL-32 + long-row BSR32 Chebyshev step (global = (n_sell_wgs + nlong) * 64, local = 64): kills separate lstep launch!
__kernel void sell32h_cheb_step_pp_all(const int nb, const float a, const float bb, const int n_sell_wgs,
                                       T4_SELL_ARGS,
                                       __global const float *bh, __global const float *yin, __global float *p, __global float *yout,
                                       __global const int *lrows, __global const int *bptr, __global const int *bcol,
                                       __global const float *bval, __global const float *sd_inv)
{
    __local float sm0[64], sm1[64], sm2[64];
    const int wg = (int)get_group_id(0);
    if (wg < n_sell_wgs) {
        const int I = (int)get_global_id(0);
        if (I >= nb) return;
        const int c = I >> 5, l = I & 31, i3 = 3 * I;
        const int s0_slot = cptr[c], se = cptr[c + 1];
        if (T4_LONG_ROW) return;
        float s0 = bh[i3], s1 = bh[i3 + 1], s2 = bh[i3 + 2];
        T4_DIAG_SUB(yin)
        T4_SELL_SUB(yin)
        const float p0 = a * s0 + bb * p[i3];
        const float p1 = a * s1 + bb * p[i3 + 1];
        const float p2 = a * s2 + bb * p[i3 + 2];
        p[i3] = p0; p[i3 + 1] = p1; p[i3 + 2] = p2;
        yout[i3] = yin[i3] + p0; yout[i3 + 1] = yin[i3 + 1] + p1; yout[i3 + 2] = yin[i3 + 2] + p2;
        return;
    }
    const int I = lrows[wg - n_sell_wgs], tid = (int)get_local_id(0);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int o = bptr[I] + tid; o < bptr[I + 1]; o += 64) {
        const int c = 3 * bcol[o];
        const float x0 = sd_inv[c] * yin[c], x1 = sd_inv[c + 1] * yin[c + 1], x2 = sd_inv[c + 2] * yin[c + 2];
        const __global float *v = bval + 9 * o;
        s0 += v[0] * x0 + v[1] * x1 + v[2] * x2;
        s1 += v[3] * x0 + v[4] * x1 + v[5] * x2;
        s2 += v[6] * x0 + v[7] * x1 + v[8] * x2;
    }
    sm0[tid] = s0; sm1[tid] = s1; sm2[tid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) { sm0[tid] += sm0[tid + off]; sm1[tid] += sm1[tid + off]; sm2[tid] += sm2[tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        const int i3 = 3 * I;
        const float r0 = bh[i3] - sd_inv[i3] * sm0[0];
        const float r1 = bh[i3 + 1] - sd_inv[i3 + 1] * sm1[0];
        const float r2 = bh[i3 + 2] - sd_inv[i3 + 2] * sm2[0];
        const float p0 = a * r0 + bb * p[i3];
        const float p1 = a * r1 + bb * p[i3 + 1];
        const float p2 = a * r2 + bb * p[i3 + 2];
        p[i3] = p0; p[i3 + 1] = p1; p[i3 + 2] = p2;
        yout[i3] = yin[i3] + p0; yout[i3 + 1] = yin[i3 + 1] + p1; yout[i3 + 2] = yin[i3 + 2] + p2;
    }
}

// Fused FP16 SELL-32 + long-row BSR32 residual (global = (n_sell_wgs + nlong) * 64, local = 64): kills separate lres launch!
__kernel void sell32h_res_all(const int nb, const int n_sell_wgs,
                              T4_SELL_ARGS,
                              __global const float *sd, __global const float *bh, __global const float *y, __global float *t,
                              __global const int *lrows, __global const int *bptr, __global const int *bcol,
                              __global const float *bval, __global const float *sd_inv)
{
    __local float sm0[64], sm1[64], sm2[64];
    const int wg = (int)get_group_id(0);
    if (wg < n_sell_wgs) {
        const int I = (int)get_global_id(0);
        if (I >= nb) return;
        const int c = I >> 5, l = I & 31, i3 = 3 * I;
        const int s0_slot = cptr[c], se = cptr[c + 1];
        if (T4_LONG_ROW) return;
        float s0 = bh[i3], s1 = bh[i3 + 1], s2 = bh[i3 + 2];
        T4_DIAG_SUB(y)
        T4_SELL_SUB(y)
        t[i3] = sd[i3] * s0; t[i3 + 1] = sd[i3 + 1] * s1; t[i3 + 2] = sd[i3 + 2] * s2;
        return;
    }
    const int I = lrows[wg - n_sell_wgs], tid = (int)get_local_id(0);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int o = bptr[I] + tid; o < bptr[I + 1]; o += 64) {
        const int c = 3 * bcol[o];
        const float x0 = sd_inv[c] * y[c], x1 = sd_inv[c + 1] * y[c + 1], x2 = sd_inv[c + 2] * y[c + 2];
        const __global float *v = bval + 9 * o;
        s0 += v[0] * x0 + v[1] * x1 + v[2] * x2;
        s1 += v[3] * x0 + v[4] * x1 + v[5] * x2;
        s2 += v[6] * x0 + v[7] * x1 + v[8] * x2;
    }
    sm0[tid] = s0; sm1[tid] = s1; sm2[tid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) { sm0[tid] += sm0[tid + off]; sm1[tid] += sm1[tid + off]; sm2[tid] += sm2[tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        const int i3 = 3 * I;
        t[i3]     = sd[i3]     != 0.0f ? (sd[i3]     * bh[i3]     - sm0[0]) : 0.0f;
        t[i3 + 1] = sd[i3 + 1] != 0.0f ? (sd[i3 + 1] * bh[i3 + 1] - sm1[0]) : 0.0f;
        t[i3 + 2] = sd[i3 + 2] != 0.0f ? (sd[i3 + 2] * bh[i3 + 2] - sm2[0]) : 0.0f;
    }
}

// Scaled prolongation add in y-space: y[i] += sd[i] * (P u)[i]. Global size n4.
__kernel void csr_mv_add_s(__global const int *ptr, __global const int *col, __global const float *val,
                           __global const float *sd, __global const float *u, __global float *y)
{
    const int i = (int)get_global_id(0);
    float s = 0.0f;
    for (int k = ptr[i]; k < ptr[i + 1]; k++) s += val[k] * u[col[k]];
    y[i] += sd[i] * s;
}

// Unscale y -> physical x with mask (ident=true): dst[i] = mask[i] * sd_inv[i] * src[i]. Global size n4.
__kernel void scale_mask_copy_f32(__global const float *mask, __global const float *sd_inv,
                                  __global const float *src, __global float *dst)
{
    const size_t i = get_global_id(0);
    dst[i] = mask[i] != 0.0f ? (sd_inv[i] * src[i]) : 0.0f;
}

static inline void eval_t4_s(const int cnode, __global const int *cmap, __global const int *csref, __global const int *csrot,
                             __global const float *csr, __global const float *cmask, __global const float *sd_inv,
                             __global const float *y4, float out[3])
{
    const int j = cmap[cnode];
    if (j >= 0) {
        const int p = 3 * j;
        out[0] = cmask[p]     != 0.0f ? sd_inv[p]     * y4[p]     : 0.0f;
        out[1] = cmask[p + 1] != 0.0f ? sd_inv[p + 1] * y4[p + 1] : 0.0f;
        out[2] = cmask[p + 2] != 0.0f ? sd_inv[p + 2] * y4[p + 2] : 0.0f;
        return;
    }
    const int s = -j - 1, a = 3 * csref[s], b = 3 * csrot[s];
    const float rx = csr[3 * s], ry = csr[3 * s + 1], rz = csr[3 * s + 2];
    const float ax = cmask[a]     != 0.0f ? sd_inv[a]     * y4[a]     : 0.0f;
    const float ay = cmask[a + 1] != 0.0f ? sd_inv[a + 1] * y4[a + 1] : 0.0f;
    const float az = cmask[a + 2] != 0.0f ? sd_inv[a + 2] * y4[a + 2] : 0.0f;
    const float tx = cmask[b]     != 0.0f ? sd_inv[b]     * y4[b]     : 0.0f;
    const float ty = cmask[b + 1] != 0.0f ? sd_inv[b + 1] * y4[b + 1] : 0.0f;
    const float tz = cmask[b + 2] != 0.0f ? sd_inv[b + 2] * y4[b + 2] : 0.0f;
    out[0] = ax + ty * rz - tz * ry;
    out[1] = ay + tz * rx - tx * rz;
    out[2] = az + tx * ry - ty * rx;
}

// Unscale + expand_q for rigid-body tet4 level: u = T (mask (sd_inv * y)). Global size N_c.
__kernel void expand_q_s(__global const int *map, __global const int *sref, __global const int *srot, __global const float *sr,
                         __global const float *mask, __global const float *sd_inv, __global const float *y, __global float *u)
{
    const int k = (int)get_global_id(0);
    float o[3];
    eval_t4_s(k, map, sref, srot, sr, mask, sd_inv, y, o);
    u[3 * k] = o[0]; u[3 * k + 1] = o[1]; u[3 * k + 2] = o[2];
}

// Fused coarse_restrict + cmask + scaled zero-start for ident tet4 FP16 (kills 2 launches + ucd round-trip). Global size ncn.
__kernel void coarse_restrict_t4_zero_s(const float a0,
                                        __global const int *rptr, __global const int *rcol, __global const float *rw,
                                        __global const float *r, __global const float *cmask, __global const float *sd_inv,
                                        __global float *bh_out, __global float *p, __global float *y)
{
    const int k = (int)get_global_id(0);
    float s[3];
    restrict_sum(rptr[k], rptr[k + 1], rcol, rw, r, s);
    const int o = 3 * k;
    for (int i = 0; i < 3; i++) {
        const float bh = (cmask[o + i] != 0.0f) ? (sd_inv[o + i] * s[i]) : 0.0f;
        bh_out[o + i] = bh;
        const float v = a0 * bh;
        p[o + i] = v;
        y[o + i] = v;
    }
}

// Fused rigid_part + restrict_q_mask + scaled zero-start for rigid-body tet4 FP16 (global = (n_q_wgs + R) * 64, local = 64).
__kernel void restrict_q_t4_zero_s_all(const int Q, const int n_q_wgs, const float a0,
                                       __global const int *keep, __global const int *rslot,
                                       __global const int *rj, __global const int *xptr, __global const int *xs,
                                       __global const int *isrot, __global const int *snode, __global const float *sr32,
                                       __global const float *uc, __global const float *cmask, __global const float *sd_inv,
                                       __global float *bh_out, __global float *p, __global float *y)
{
    __local float sm0[64], sm1[64], sm2[64];
    const int wg = (int)get_group_id(0);
    if (wg < n_q_wgs) {
        const int j = (int)get_global_id(0);
        if (j >= Q || rslot[j] >= 0) return;
        const int k = 3 * keep[j], o = 3 * j;
        for (int i = 0; i < 3; i++) {
            const float bh = (cmask[o + i] != 0.0f) ? (sd_inv[o + i] * uc[k + i]) : 0.0f;
            bh_out[o + i] = bh;
            const float v = a0 * bh;
            p[o + i] = v;
            y[o + i] = v;
        }
        return;
    }
    const int tid = (int)get_local_id(0);
    const int j = rj[wg - n_q_wgs], rot = isrot[j];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int pi = xptr[j] + tid; pi < xptr[j + 1]; pi += 64) {
        const int s = xs[pi], n = 3 * snode[s];
        const float fx = uc[n], fy = uc[n + 1], fz = uc[n + 2];
        if (rot) {
            const float rx = sr32[3 * s], ry = sr32[3 * s + 1], rz = sr32[3 * s + 2];
            s0 += ry * fz - rz * fy; s1 += rz * fx - rx * fz; s2 += rx * fy - ry * fx;
        } else { s0 += fx; s1 += fy; s2 += fz; }
    }
    sm0[tid] = s0; sm1[tid] = s1; sm2[tid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) { sm0[tid] += sm0[tid + off]; sm1[tid] += sm1[tid + off]; sm2[tid] += sm2[tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        const int k = 3 * keep[j], o = 3 * j;
        const float s[3] = {uc[k] + sm0[0], uc[k + 1] + sm1[0], uc[k + 2] + sm2[0]};
        for (int i = 0; i < 3; i++) {
            const float bh = (cmask[o + i] != 0.0f) ? (sd_inv[o + i] * s[i]) : 0.0f;
            bh_out[o + i] = bh;
            const float v = a0 * bh;
            p[o + i] = v;
            y[o + i] = v;
        }
    }
}

// Fused expand_q_s + coarse_prolong_exp_rb for rigid-body tet4 FP16 (kills expand_q_s launch + ucd round-trip). Global size N.
static inline void prolong_one_s(const int j, __global const int *c1, __global const int *c2,
                                 __global const int *cmap, __global const int *csref, __global const int *csrot,
                                 __global const float *csr, __global const float *cmask, __global const float *sd_inv,
                                 __global const float *y4, __global const float *dinv, float out[3])
{
    const int a = c1[j], b = c2[j];
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    if (a >= 0) {
        float va[3];
        eval_t4_s(a, cmap, csref, csrot, csr, cmask, sd_inv, y4, va);
        o0 = va[0]; o1 = va[1]; o2 = va[2];
        if (b >= 0) {
            float vb[3];
            eval_t4_s(b, cmap, csref, csrot, csr, cmask, sd_inv, y4, vb);
            o0 = 0.5f * (o0 + vb[0]); o1 = 0.5f * (o1 + vb[1]); o2 = 0.5f * (o2 + vb[2]);
        }
    }
    const int p = 3 * j;
    out[0] = dinv[p]     != 0.0f ? o0 : 0.0f;
    out[1] = dinv[p + 1] != 0.0f ? o1 : 0.0f;
    out[2] = dinv[p + 2] != 0.0f ? o2 : 0.0f;
}

__kernel void coarse_prolong_exp_s_rb(__global const int *map, __global const int *sref, __global const int *srot,
                                      __global const float *sr32, __global const int *c1, __global const int *c2,
                                      __global const int *cmap, __global const int *csref, __global const int *csrot,
                                      __global const float *csr32, __global const float *cmask, __global const float *sd_inv,
                                      __global const float *y4, __global const float *dinv,
                                      __global float *d, __global float *u32)
{
    const int k = (int)get_global_id(0), j = map[k];
    if (j >= 0) {
        float o[3];
        prolong_one_s(j, c1, c2, cmap, csref, csrot, csr32, cmask, sd_inv, y4, dinv, o);
        const int p = 3 * j;
        d[p] = o[0]; d[p + 1] = o[1]; d[p + 2] = o[2];
        u32[3 * k] = o[0]; u32[3 * k + 1] = o[1]; u32[3 * k + 2] = o[2];
        return;
    }
    const int s = -j - 1;
    float a[3], th[3];
    prolong_one_s(sref[s], c1, c2, cmap, csref, csrot, csr32, cmask, sd_inv, y4, dinv, a);
    prolong_one_s(srot[s], c1, c2, cmap, csref, csrot, csr32, cmask, sd_inv, y4, dinv, th);
    const float rx = sr32[3 * s], ry = sr32[3 * s + 1], rz = sr32[3 * s + 2];
    u32[3 * k]     = a[0] + th[1] * rz - th[2] * ry;
    u32[3 * k + 1] = a[1] + th[2] * rx - th[0] * rz;
    u32[3 * k + 2] = a[2] + th[0] * ry - th[1] * rx;
}

// Fused unscale+mask + coarse_prolong for ident tet4 FP16 (kills 1 launch + ucd round-trip). Global size fine q-nodes.
__kernel void coarse_prolong_s(__global const int *c1, __global const int *c2,
                               __global const float *cmask, __global const float *sd_inv, __global const float *y4,
                               __global const float *dinv, __global float *d)
{
    const int p = (int)get_global_id(0), a = c1[p], b = c2[p];
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    if (a >= 0) {
        const int a3 = 3 * a;
        o0 = (cmask[a3]     != 0.0f) ? (sd_inv[a3]     * y4[a3])     : 0.0f;
        o1 = (cmask[a3 + 1] != 0.0f) ? (sd_inv[a3 + 1] * y4[a3 + 1]) : 0.0f;
        o2 = (cmask[a3 + 2] != 0.0f) ? (sd_inv[a3 + 2] * y4[a3 + 2]) : 0.0f;
        if (b >= 0) {
            const int b3 = 3 * b;
            const float b0 = (cmask[b3]     != 0.0f) ? (sd_inv[b3]     * y4[b3])     : 0.0f;
            const float b1 = (cmask[b3 + 1] != 0.0f) ? (sd_inv[b3 + 1] * y4[b3 + 1]) : 0.0f;
            const float b2 = (cmask[b3 + 2] != 0.0f) ? (sd_inv[b3 + 2] * y4[b3 + 2]) : 0.0f;
            o0 = 0.5f * (o0 + b0); o1 = 0.5f * (o1 + b1); o2 = 0.5f * (o2 + b2);
        }
    }
    const int k = 3 * p;
    d[k]     = dinv[k]     != 0.0f ? o0 : 0.0f;
    d[k + 1] = dinv[k + 1] != 0.0f ? o1 : 0.0f;
    d[k + 2] = dinv[k + 2] != 0.0f ? o2 : 0.0f;
}

// Block-scaled int16 variants of float32 V-cycle gather kernels.
__kernel void node_gather_mask_i16(__global const int *ptr, __global const int *inc16, __global const short *fe16,
                                   __global const float *dinv, __global float *y)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int k = 3 * n;
    y[k]     = dinv[k]     != 0.0f ? kd[0] : 0.0f;
    y[k + 1] = dinv[k + 1] != 0.0f ? kd[1] : 0.0f;
    y[k + 2] = dinv[k + 2] != 0.0f ? kd[2] : 0.0f;
}

__kernel void node_gather_mask_rb_i16(__global const int *ptr, __global const int *inc16, __global const short *fe16,
                                      __global const int *map, __global const int *rslot, __global const float *dinv,
                                      __global float *y, __global float *out)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y[3 * n] = kd[0]; y[3 * n + 1] = kd[1]; y[3 * n + 2] = kd[2];
        return;
    }
    const int k = 3 * j;
    out[k]     = dinv[k]     != 0.0f ? kd[0] : 0.0f;
    out[k + 1] = dinv[k + 1] != 0.0f ? kd[1] : 0.0f;
    out[k + 2] = dinv[k + 2] != 0.0f ? kd[2] : 0.0f;
}

__kernel void node_gather_cheb_rb_i16(const float c1, const float c2,
                                      __global const int *ptr, __global const int *inc16, __global const short *fe16,
                                      __global const int *map, __global const int *rslot, __global const float *dinv,
                                      __global float *y, __global float *x, __global float *r, __global float *d)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y[3 * n] = kd[0]; y[3 * n + 1] = kd[1]; y[3 * n + 2] = kd[2];
        return;
    }
    for (int i = 0; i < 3; i++) {
        const int q = 3 * j + i;
        const float di = dinv[q], dk = d[q], rk = (di != 0.0f) ? (r[q] - kd[i]) : 0.0f;
        x[q] += dk; r[q] = rk; d[q] = c1 * dk + c2 * di * rk;
    }
}

__kernel void node_gather_cheb_rb_exp_i16(const float c1, const float c2,
                                          __global const int *ptr, __global const int *inc16, __global const short *fe16,
                                          __global const int *map, __global const int *rslot, __global const float *dinv,
                                          __global float *y, __global float *x, __global float *r, __global float *d,
                                          __global float *u32)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y[3 * n] = kd[0]; y[3 * n + 1] = kd[1]; y[3 * n + 2] = kd[2];
        return;
    }
    for (int i = 0; i < 3; i++) {
        const int q = 3 * j + i;
        const float di = dinv[q], dk = d[q], rk = (di != 0.0f) ? (r[q] - kd[i]) : 0.0f;
        const float dn = (di != 0.0f) ? (c1 * dk + c2 * di * rk) : 0.0f;
        x[q] += dk; r[q] = rk; d[q] = dn;
        u32[3 * n + i] = dn;
    }
}

__kernel void node_gather_pre1_i16(__global const int *ptr, __global const int *inc16, __global const short *fe16,
                                   __global const float *dinv, __global float *r)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int k = 3 * n;
    r[k]     = dinv[k]     != 0.0f ? (r[k]     - kd[0]) : 0.0f;
    r[k + 1] = dinv[k + 1] != 0.0f ? (r[k + 1] - kd[1]) : 0.0f;
    r[k + 2] = dinv[k + 2] != 0.0f ? (r[k + 2] - kd[2]) : 0.0f;
}

__kernel void node_gather_pre1_rb_i16(__global const int *ptr, __global const int *inc16, __global const short *fe16,
                                      __global const int *map, __global const int *rslot, __global const float *dinv,
                                      __global float *y32, __global float *r)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y32[3 * n] = kd[0]; y32[3 * n + 1] = kd[1]; y32[3 * n + 2] = kd[2];
        return;
    }
    const int k = 3 * j;
    r[k]     = dinv[k]     != 0.0f ? (r[k]     - kd[0]) : 0.0f;
    r[k + 1] = dinv[k + 1] != 0.0f ? (r[k + 1] - kd[1]) : 0.0f;
    r[k + 2] = dinv[k + 2] != 0.0f ? (r[k + 2] - kd[2]) : 0.0f;
}

// ---- Wave 11: 3x3 point-block Jacobi tet10 RB gather kernels (p_q) ----
static inline void cheb_node_b3(const int j, const float c1, const float c2, const float kd[3], __global const float *dinv3,
                                __global float *x, __global float *r, __global float *d)
{
    const int k = 3 * j, k6 = 6 * j;
    const float d0 = dinv3[k6], d1 = dinv3[k6 + 1], d2 = dinv3[k6 + 2];
    const float d3 = dinv3[k6 + 3], d4 = dinv3[k6 + 4], d5 = dinv3[k6 + 5];
    const float r0 = (d0 != 0.0f) ? (r[k]     - kd[0]) : 0.0f;
    const float r1 = (d1 != 0.0f) ? (r[k + 1] - kd[1]) : 0.0f;
    const float r2 = (d2 != 0.0f) ? (r[k + 2] - kd[2]) : 0.0f;
    const float dk0 = d[k], dk1 = d[k + 1], dk2 = d[k + 2];
    x[k] += dk0; x[k + 1] += dk1; x[k + 2] += dk2;
    r[k] = r0; r[k + 1] = r1; r[k + 2] = r2;
    d[k]     = c1 * dk0 + c2 * (d0 * r0 + d3 * r1 + d4 * r2);
    d[k + 1] = c1 * dk1 + c2 * (d3 * r0 + d1 * r1 + d5 * r2);
    d[k + 2] = c1 * dk2 + c2 * (d4 * r0 + d5 * r1 + d2 * r2);
}

__kernel void node_gather_cheb_rb_b3(const float c1, const float c2,
                                     __global const int *ptr, __global const int *inc, __global const float *fe,
                                     __global const int *map, __global const int *rslot, __global const float *dinv3,
                                     __global float *y, __global float *x, __global float *r, __global float *d)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y[3 * n] = kd[0]; y[3 * n + 1] = kd[1]; y[3 * n + 2] = kd[2];
        return;
    }
    cheb_node_b3(j, c1, c2, kd, dinv3, x, r, d);
}

__kernel void node_gather_cheb_rb_i16_b3(const float c1, const float c2,
                                         __global const int *ptr, __global const int *inc16, __global const short *fe16,
                                         __global const int *map, __global const int *rslot, __global const float *dinv3,
                                         __global float *y, __global float *x, __global float *r, __global float *d)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y[3 * n] = kd[0]; y[3 * n + 1] = kd[1]; y[3 * n + 2] = kd[2];
        return;
    }
    cheb_node_b3(j, c1, c2, kd, dinv3, x, r, d);
}

// cheb_node_b3 with a zero guard on the new d, which also goes to u32 of node n.
static inline void cheb_node_exp_b3(const int j, const int n, const float c1, const float c2, const float kd[3], __global const float *dinv3,
                                    __global float *x, __global float *r, __global float *d, __global float *u32)
{
    const int k = 3 * j, k6 = 6 * j;
    const float d0 = dinv3[k6], d1 = dinv3[k6 + 1], d2 = dinv3[k6 + 2];
    const float d3 = dinv3[k6 + 3], d4 = dinv3[k6 + 4], d5 = dinv3[k6 + 5];
    const float r0 = (d0 != 0.0f) ? (r[k]     - kd[0]) : 0.0f;
    const float r1 = (d1 != 0.0f) ? (r[k + 1] - kd[1]) : 0.0f;
    const float r2 = (d2 != 0.0f) ? (r[k + 2] - kd[2]) : 0.0f;
    const float dk0 = d[k], dk1 = d[k + 1], dk2 = d[k + 2];
    const float dn0 = (d0 != 0.0f) ? (c1 * dk0 + c2 * (d0 * r0 + d3 * r1 + d4 * r2)) : 0.0f;
    const float dn1 = (d1 != 0.0f) ? (c1 * dk1 + c2 * (d3 * r0 + d1 * r1 + d5 * r2)) : 0.0f;
    const float dn2 = (d2 != 0.0f) ? (c1 * dk2 + c2 * (d4 * r0 + d5 * r1 + d2 * r2)) : 0.0f;
    x[k] += dk0; x[k + 1] += dk1; x[k + 2] += dk2;
    r[k] = r0; r[k + 1] = r1; r[k + 2] = r2;
    d[k] = dn0; d[k + 1] = dn1; d[k + 2] = dn2;
    u32[3 * n] = dn0; u32[3 * n + 1] = dn1; u32[3 * n + 2] = dn2;
}

__kernel void node_gather_cheb_rb_exp_b3(const float c1, const float c2,
                                         __global const int *ptr, __global const int *inc, __global const float *fe,
                                         __global const int *map, __global const int *rslot, __global const float *dinv3,
                                         __global float *y, __global float *x, __global float *r, __global float *d,
                                         __global float *u32)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_f32(ptr[n], ptr[n + 1], inc, fe, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y[3 * n] = kd[0]; y[3 * n + 1] = kd[1]; y[3 * n + 2] = kd[2];
        return;
    }
    cheb_node_exp_b3(j, n, c1, c2, kd, dinv3, x, r, d, u32);
}

__kernel void node_gather_cheb_rb_exp_i16_b3(const float c1, const float c2,
                                             __global const int *ptr, __global const int *inc16, __global const short *fe16,
                                             __global const int *map, __global const int *rslot, __global const float *dinv3,
                                             __global float *y, __global float *x, __global float *r, __global float *d,
                                             __global float *u32)
{
    const int n = (int)get_global_id(0);
    float kd[3];
    gather_i16(ptr[n], ptr[n + 1], inc16, fe16, kd);
    const int j = map[n];
    if (j < 0 || rslot[j] >= 0) {
        y[3 * n] = kd[0]; y[3 * n + 1] = kd[1]; y[3 * n + 2] = kd[2];
        return;
    }
    cheb_node_exp_b3(j, n, c1, c2, kd, dinv3, x, r, d, u32);
}

// ---- Wave 11: Diagonal-free 3x3 block Cholesky FP16 SELL-32 tet4 smoother (Ah = I + Li * A_off * Li^T) ----
__kernel void bsr3_to_sell32_h_b3(const int nb, const int max_len,
                                  __global const int *bptr, __global const int *bcol, __global const float *bval,
                                  __global const float *Li_tri, __global const int *cptr,
                                  __global int *scol, __global half *sval_h)
{
    const int I = (int)get_global_id(0);
    const int c = I >> 5, l = I & 31;
    const int s0 = cptr[c], len = cptr[c + 1] - s0;
    const int o0 = (I < nb) ? bptr[I] : 0;
    const int o1 = (I < nb) ? bptr[I + 1] : 0;
    const int raw_len = (I < nb) ? (o1 - o0 - 1) : 0;
    const int is_long = raw_len > max_len;
    float a00 = 0.0f, a10 = 0.0f, a11 = 0.0f, a20 = 0.0f, a21 = 0.0f, a22 = 0.0f;
    if (I < nb) {
        const __global float *Li = Li_tri + 6 * I;
        a00 = Li[0]; a10 = Li[1]; a11 = Li[2]; a20 = Li[3]; a21 = Li[4]; a22 = Li[5];
    }
    int src = o0;
    for (int k = 0; k < len; k++) {
        const int slot = s0 + k;
        const int base = (slot * 9) * 32 + l;
        if (!is_long) {
            while (src < o1 && bcol[src] == I) src++;
        }
        if (!is_long && src < o1) {
            const int J = bcol[src];
            scol[(slot << 5) + l] = 3 * J;
            const __global float *Lj = Li_tri + 6 * J;
            const float b00 = Lj[0], b10 = Lj[1], b11 = Lj[2], b20 = Lj[3], b21 = Lj[4], b22 = Lj[5];
            const __global float *v = bval + 9 * src;
            const float t00 = a00 * v[0], t01 = a00 * v[1], t02 = a00 * v[2];
            const float t10 = a10 * v[0] + a11 * v[3], t11 = a10 * v[1] + a11 * v[4], t12 = a10 * v[2] + a11 * v[5];
            const float t20 = a20 * v[0] + a21 * v[3] + a22 * v[6];
            const float t21 = a20 * v[1] + a21 * v[4] + a22 * v[7];
            const float t22 = a20 * v[2] + a21 * v[5] + a22 * v[8];
            vstore_half(t00 * b00,                               base + 0 * 32, sval_h);
            vstore_half(t00 * b10 + t01 * b11,                   base + 1 * 32, sval_h);
            vstore_half(t00 * b20 + t01 * b21 + t02 * b22,       base + 2 * 32, sval_h);
            vstore_half(t10 * b00,                               base + 3 * 32, sval_h);
            vstore_half(t10 * b10 + t11 * b11,                   base + 4 * 32, sval_h);
            vstore_half(t10 * b20 + t11 * b21 + t12 * b22,       base + 5 * 32, sval_h);
            vstore_half(t20 * b00,                               base + 6 * 32, sval_h);
            vstore_half(t20 * b10 + t21 * b11,                   base + 7 * 32, sval_h);
            vstore_half(t20 * b20 + t21 * b21 + t22 * b22,       base + 8 * 32, sval_h);
            src++;
        } else {
            scol[(slot << 5) + l] = (k == 0 && is_long) ? -1 : 0;
            for (int m = 0; m < 9; m++) vstore_half(0.0f, base + m * 32, sval_h);
        }
    }
}

static inline void sell32h_cheb_row_b3(const int I, const int nb, const float a, const float bb, T4_SELL_ARGS,
                                       __global const float *bh, __global const float *yin, __global float *p, __global float *yout)
{
    if (I >= nb) return;
    const int c = I >> 5, l = I & 31, i3 = 3 * I;
    const int s0_slot = cptr[c], se = cptr[c + 1];
    if (T4_LONG_ROW) return;
    const float yi0 = yin[i3], yi1 = yin[i3 + 1], yi2 = yin[i3 + 2];
    float s0 = bh[i3] - yi0, s1 = bh[i3 + 1] - yi1, s2 = bh[i3 + 2] - yi2;
    T4_SELL_SUB(yin)
    const float p0 = a * s0 + bb * p[i3];
    const float p1 = a * s1 + bb * p[i3 + 1];
    const float p2 = a * s2 + bb * p[i3 + 2];
    p[i3] = p0; p[i3 + 1] = p1; p[i3 + 2] = p2;
    yout[i3] = yi0 + p0; yout[i3 + 1] = yi1 + p1; yout[i3 + 2] = yi2 + p2;
}

__kernel void sell32h_cheb_step_pp_b3(const int nb, const float a, const float bb,
                                      T4_SELL_ARGS,
                                      __global const float *bh, __global const float *yin, __global float *p, __global float *yout)
{
    sell32h_cheb_row_b3((int)get_global_id(0), nb, a, bb, T4_SELL_PASS, bh, yin, p, yout);
}

// One work item's part (every 64th block from o0) of the long row product A Li^T y.
static inline void long_row_part_b3(const int o0, const int oe, __global const int *bcol, __global const float *bval,
                                    __global const float *Li_tri, __global const float *y, float out[3])
{
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int o = o0; o < oe; o += 64) {
        const int J = bcol[o], c = 3 * J;
        const __global float *Lj = Li_tri + 6 * J;
        const float y0 = y[c], y1 = y[c + 1], y2 = y[c + 2];
        const float x0 = Lj[0] * y0 + Lj[1] * y1 + Lj[3] * y2;
        const float x1 =              Lj[2] * y1 + Lj[4] * y2;
        const float x2 =                           Lj[5] * y2;
        const __global float *v = bval + 9 * o;
        s0 += v[0] * x0 + v[1] * x1 + v[2] * x2;
        s1 += v[3] * x0 + v[4] * x1 + v[5] * x2;
        s2 += v[6] * x0 + v[7] * x1 + v[8] * x2;
    }
    out[0] = s0; out[1] = s1; out[2] = s2;
}

__kernel void sell32h_cheb_step_pp_all_b3(const int nb, const float a, const float bb, const int n_sell_wgs,
                                          T4_SELL_ARGS,
                                          __global const float *bh, __global const float *yin, __global float *p, __global float *yout,
                                          __global const int *lrows, __global const int *bptr, __global const int *bcol,
                                          __global const float *bval, __global const float *Li_tri)
{
    __local float sm0[64], sm1[64], sm2[64];
    const int wg = (int)get_group_id(0);
    if (wg < n_sell_wgs) {
        const int I = (int)get_global_id(0);
        sell32h_cheb_row_b3(I, nb, a, bb, T4_SELL_PASS, bh, yin, p, yout);
        return;
    }
    const int I = lrows[wg - n_sell_wgs], tid = (int)get_local_id(0);
    float s[3];
    long_row_part_b3(bptr[I] + tid, bptr[I + 1], bcol, bval, Li_tri, yin, s);
    sm0[tid] = s[0]; sm1[tid] = s[1]; sm2[tid] = s[2];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) { sm0[tid] += sm0[tid + off]; sm1[tid] += sm1[tid + off]; sm2[tid] += sm2[tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        const int i3 = 3 * I;
        const __global float *Li = Li_tri + 6 * I;
        const float a0 = Li[0] * sm0[0];
        const float a1 = Li[1] * sm0[0] + Li[2] * sm1[0];
        const float a2 = Li[3] * sm0[0] + Li[4] * sm1[0] + Li[5] * sm2[0];
        const float r0 = bh[i3] - a0, r1 = bh[i3 + 1] - a1, r2 = bh[i3 + 2] - a2;
        const float p0 = a * r0 + bb * p[i3];
        const float p1 = a * r1 + bb * p[i3 + 1];
        const float p2 = a * r2 + bb * p[i3 + 2];
        p[i3] = p0; p[i3 + 1] = p1; p[i3 + 2] = p2;
        yout[i3] = yin[i3] + p0; yout[i3 + 1] = yin[i3 + 1] + p1; yout[i3 + 2] = yin[i3 + 2] + p2;
    }
}

static inline void sell32h_res_row_b3(const int I, const int nb, T4_SELL_ARGS,
                                      __global const float *L_tri, __global const float *bh, __global const float *y,
                                      __global float *t, const int apply_L)
{
    if (I >= nb) return;
    const int c = I >> 5, l = I & 31, i3 = 3 * I;
    const int s0_slot = cptr[c], se = cptr[c + 1];
    if (T4_LONG_ROW) return;
    float s0 = bh[i3] - y[i3], s1 = bh[i3 + 1] - y[i3 + 1], s2 = bh[i3 + 2] - y[i3 + 2];
    T4_SELL_SUB(y)
    if (apply_L) {
        const __global float *L = L_tri + 6 * I;
        t[i3]     = L[0] * s0;
        t[i3 + 1] = L[1] * s0 + L[2] * s1;
        t[i3 + 2] = L[3] * s0 + L[4] * s1 + L[5] * s2;
    } else {
        t[i3] = s0; t[i3 + 1] = s1; t[i3 + 2] = s2;
    }
}

__kernel void sell32h_res_b3(const int nb, T4_SELL_ARGS,
                             __global const float *L_tri, __global const float *bh, __global const float *y,
                             __global float *t, const int apply_L)
{
    sell32h_res_row_b3((int)get_global_id(0), nb, T4_SELL_PASS, L_tri, bh, y, t, apply_L);
}

__kernel void sell32h_res_all_b3(const int nb, const int n_sell_wgs,
                                 T4_SELL_ARGS,
                                 __global const float *L_tri, __global const float *bh, __global const float *y, __global float *t,
                                 __global const int *lrows, __global const int *bptr, __global const int *bcol,
                                 __global const float *bval, __global const float *Li_tri, const int apply_L)
{
    __local float sm0[64], sm1[64], sm2[64];
    const int wg = (int)get_group_id(0);
    if (wg < n_sell_wgs) {
        const int I = (int)get_global_id(0);
        sell32h_res_row_b3(I, nb, T4_SELL_PASS, L_tri, bh, y, t, apply_L);
        return;
    }
    const int I = lrows[wg - n_sell_wgs], tid = (int)get_local_id(0);
    float s[3];
    long_row_part_b3(bptr[I] + tid, bptr[I + 1], bcol, bval, Li_tri, y, s);
    sm0[tid] = s[0]; sm1[tid] = s[1]; sm2[tid] = s[2];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) { sm0[tid] += sm0[tid + off]; sm1[tid] += sm1[tid + off]; sm2[tid] += sm2[tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        const int i3 = 3 * I;
        if (apply_L) {
            const __global float *L = L_tri + 6 * I;
            const float b0 = bh[i3], b1 = bh[i3 + 1], b2 = bh[i3 + 2];
            t[i3]     = L[0] * b0                         - sm0[0];
            t[i3 + 1] = L[1] * b0 + L[2] * b1             - sm1[0];
            t[i3 + 2] = L[3] * b0 + L[4] * b1 + L[5] * b2 - sm2[0];
        } else {
            const __global float *Li = Li_tri + 6 * I;
            t[i3]     = bh[i3]     - (Li[0] * sm0[0]);
            t[i3 + 1] = bh[i3 + 1] - (Li[1] * sm0[0] + Li[2] * sm1[0]);
            t[i3 + 2] = bh[i3 + 2] - (Li[3] * sm0[0] + Li[4] * sm1[0] + Li[5] * sm2[0]);
        }
    }
}

// Prolongation add in y-space for unscaled P (smoothed PH_F): y += L^T * (P u). Global size nb4.
__kernel void csr_mv_add_b3(__global const int *ptr, __global const int *col, __global const float *val,
                            __global const float *L_tri, __global const float *u, __global float *y)
{
    const int I = (int)get_global_id(0), i3 = 3 * I;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
    for (int k = ptr[i3];     k < ptr[i3 + 1]; k++) u0 += val[k] * u[col[k]];
    for (int k = ptr[i3 + 1]; k < ptr[i3 + 2]; k++) u1 += val[k] * u[col[k]];
    for (int k = ptr[i3 + 2]; k < ptr[i3 + 3]; k++) u2 += val[k] * u[col[k]];
    const __global float *L = L_tri + 6 * I;
    y[i3]     += L[0] * u0 + L[1] * u1 + L[3] * u2;
    y[i3 + 1] +=             L[2] * u1 + L[4] * u2;
    y[i3 + 2] +=                         L[5] * u2;
}

__kernel void coarse_restrict_t4_zero_s_b3(const float a0,
                                           __global const int *rptr, __global const int *rcol, __global const float *rw,
                                           __global const float *r, __global const float *cmask, __global const float *Li_tri,
                                           __global float *bh_out, __global float *p, __global float *y)
{
    const int k = (int)get_global_id(0);
    float s[3];
    restrict_sum(rptr[k], rptr[k + 1], rcol, rw, r, s);
    const int o = 3 * k;
    const float r0 = (cmask[o]     != 0.0f) ? s[0] : 0.0f;
    const float r1 = (cmask[o + 1] != 0.0f) ? s[1] : 0.0f;
    const float r2 = (cmask[o + 2] != 0.0f) ? s[2] : 0.0f;
    const __global float *Li = Li_tri + 6 * k;
    const float bh0 = Li[0] * r0;
    const float bh1 = Li[1] * r0 + Li[2] * r1;
    const float bh2 = Li[3] * r0 + Li[4] * r1 + Li[5] * r2;
    bh_out[o] = bh0; bh_out[o + 1] = bh1; bh_out[o + 2] = bh2;
    p[o] = y[o] = a0 * bh0;
    p[o + 1] = y[o + 1] = a0 * bh1;
    p[o + 2] = y[o + 2] = a0 * bh2;
}

__kernel void restrict_q_t4_zero_s_all_b3(const int Q, const int n_q_wgs, const float a0,
                                          __global const int *keep, __global const int *rslot,
                                          __global const int *rj, __global const int *xptr, __global const int *xs,
                                          __global const int *isrot, __global const int *snode, __global const float *sr32,
                                          __global const float *uc, __global const float *cmask, __global const float *Li_tri,
                                          __global float *bh_out, __global float *p, __global float *y)
{
    __local float sm0[64], sm1[64], sm2[64];
    const int wg = (int)get_group_id(0);
    if (wg < n_q_wgs) {
        const int j = (int)get_global_id(0);
        if (j >= Q || rslot[j] >= 0) return;
        const int k = 3 * keep[j], o = 3 * j;
        const float r0 = (cmask[o]     != 0.0f) ? uc[k]     : 0.0f;
        const float r1 = (cmask[o + 1] != 0.0f) ? uc[k + 1] : 0.0f;
        const float r2 = (cmask[o + 2] != 0.0f) ? uc[k + 2] : 0.0f;
        const __global float *Li = Li_tri + 6 * j;
        const float bh0 = Li[0] * r0;
        const float bh1 = Li[1] * r0 + Li[2] * r1;
        const float bh2 = Li[3] * r0 + Li[4] * r1 + Li[5] * r2;
        bh_out[o] = bh0; bh_out[o + 1] = bh1; bh_out[o + 2] = bh2;
        p[o] = y[o] = a0 * bh0;
        p[o + 1] = y[o + 1] = a0 * bh1;
        p[o + 2] = y[o + 2] = a0 * bh2;
        return;
    }
    const int tid = (int)get_local_id(0);
    const int j = rj[wg - n_q_wgs], rot = isrot[j];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int pi = xptr[j] + tid; pi < xptr[j + 1]; pi += 64) {
        const int s = xs[pi], n = 3 * snode[s];
        const float fx = uc[n], fy = uc[n + 1], fz = uc[n + 2];
        if (rot) {
            const float rx = sr32[3 * s], ry = sr32[3 * s + 1], rz = sr32[3 * s + 2];
            s0 += ry * fz - rz * fy; s1 += rz * fx - rx * fz; s2 += rx * fy - ry * fx;
        } else { s0 += fx; s1 += fy; s2 += fz; }
    }
    sm0[tid] = s0; sm1[tid] = s1; sm2[tid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) { sm0[tid] += sm0[tid + off]; sm1[tid] += sm1[tid + off]; sm2[tid] += sm2[tid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        const int k = 3 * keep[j], o = 3 * j;
        const float r0 = (cmask[o]     != 0.0f) ? (uc[k]     + sm0[0]) : 0.0f;
        const float r1 = (cmask[o + 1] != 0.0f) ? (uc[k + 1] + sm1[0]) : 0.0f;
        const float r2 = (cmask[o + 2] != 0.0f) ? (uc[k + 2] + sm2[0]) : 0.0f;
        const __global float *Li = Li_tri + 6 * j;
        const float bh0 = Li[0] * r0;
        const float bh1 = Li[1] * r0 + Li[2] * r1;
        const float bh2 = Li[3] * r0 + Li[4] * r1 + Li[5] * r2;
        bh_out[o] = bh0; bh_out[o + 1] = bh1; bh_out[o + 2] = bh2;
        p[o] = y[o] = a0 * bh0;
        p[o + 1] = y[o + 1] = a0 * bh1;
        p[o + 2] = y[o + 2] = a0 * bh2;
    }
}

static inline void unscale_node_b3(const int j, __global const float *cmask, __global const float *Li_tri,
                                   __global const float *y4, float out[3])
{
    const int p = 3 * j;
    const __global float *Li = Li_tri + 6 * j;
    const float y0 = y4[p], y1 = y4[p + 1], y2 = y4[p + 2];
    const float x0 = Li[0] * y0 + Li[1] * y1 + Li[3] * y2;
    const float x1 =              Li[2] * y1 + Li[4] * y2;
    const float x2 =                           Li[5] * y2;
    out[0] = cmask[p]     != 0.0f ? x0 : 0.0f;
    out[1] = cmask[p + 1] != 0.0f ? x1 : 0.0f;
    out[2] = cmask[p + 2] != 0.0f ? x2 : 0.0f;
}

static inline void eval_t4_s_b3(const int cnode, __global const int *cmap, __global const int *csref, __global const int *csrot,
                                __global const float *csr, __global const float *cmask, __global const float *Li_tri,
                                __global const float *y4, float out[3])
{
    const int j = cmap[cnode];
    if (j >= 0) { unscale_node_b3(j, cmask, Li_tri, y4, out); return; }
    const int s = -j - 1;
    float a[3], th[3];
    unscale_node_b3(csref[s], cmask, Li_tri, y4, a);
    unscale_node_b3(csrot[s], cmask, Li_tri, y4, th);
    const float rx = csr[3 * s], ry = csr[3 * s + 1], rz = csr[3 * s + 2];
    out[0] = a[0] + th[1] * rz - th[2] * ry;
    out[1] = a[1] + th[2] * rx - th[0] * rz;
    out[2] = a[2] + th[0] * ry - th[1] * rx;
}

static inline void prolong_one_s_b3(const int j, __global const int *c1, __global const int *c2,
                                    __global const int *cmap, __global const int *csref, __global const int *csrot,
                                    __global const float *csr, __global const float *cmask, __global const float *Li_tri,
                                    __global const float *y4, __global const float *dinv, float out[3])
{
    const int a = c1[j], b = c2[j];
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    if (a >= 0) {
        float va[3];
        eval_t4_s_b3(a, cmap, csref, csrot, csr, cmask, Li_tri, y4, va);
        o0 = va[0]; o1 = va[1]; o2 = va[2];
        if (b >= 0) {
            float vb[3];
            eval_t4_s_b3(b, cmap, csref, csrot, csr, cmask, Li_tri, y4, vb);
            o0 = 0.5f * (o0 + vb[0]); o1 = 0.5f * (o1 + vb[1]); o2 = 0.5f * (o2 + vb[2]);
        }
    }
    const int p = 3 * j;
    out[0] = dinv[p]     != 0.0f ? o0 : 0.0f;
    out[1] = dinv[p + 1] != 0.0f ? o1 : 0.0f;
    out[2] = dinv[p + 2] != 0.0f ? o2 : 0.0f;
}

__kernel void coarse_prolong_exp_s_rb_b3(__global const int *map, __global const int *sref, __global const int *srot,
                                         __global const float *sr32, __global const int *c1, __global const int *c2,
                                         __global const int *cmap, __global const int *csref, __global const int *csrot,
                                         __global const float *csr32, __global const float *cmask, __global const float *Li_tri,
                                         __global const float *y4, __global const float *dinv,
                                         __global float *d, __global float *u32)
{
    const int k = (int)get_global_id(0), j = map[k];
    if (j >= 0) {
        float o[3];
        prolong_one_s_b3(j, c1, c2, cmap, csref, csrot, csr32, cmask, Li_tri, y4, dinv, o);
        const int p = 3 * j;
        d[p] = o[0]; d[p + 1] = o[1]; d[p + 2] = o[2];
        u32[3 * k] = o[0]; u32[3 * k + 1] = o[1]; u32[3 * k + 2] = o[2];
        return;
    }
    const int s = -j - 1;
    float a[3], th[3];
    prolong_one_s_b3(sref[s], c1, c2, cmap, csref, csrot, csr32, cmask, Li_tri, y4, dinv, a);
    prolong_one_s_b3(srot[s], c1, c2, cmap, csref, csrot, csr32, cmask, Li_tri, y4, dinv, th);
    const float rx = sr32[3 * s], ry = sr32[3 * s + 1], rz = sr32[3 * s + 2];
    u32[3 * k]     = a[0] + th[1] * rz - th[2] * ry;
    u32[3 * k + 1] = a[1] + th[2] * rx - th[0] * rz;
    u32[3 * k + 2] = a[2] + th[0] * ry - th[1] * rx;
}

__kernel void coarse_prolong_s_b3(__global const int *c1, __global const int *c2,
                                  __global const float *cmask, __global const float *Li_tri, __global const float *y4,
                                  __global const float *dinv, __global float *d)
{
    const int p = (int)get_global_id(0), a = c1[p], b = c2[p];
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    if (a >= 0) {
        float va[3];
        unscale_node_b3(a, cmask, Li_tri, y4, va);
        o0 = va[0]; o1 = va[1]; o2 = va[2];
        if (b >= 0) {
            float vb[3];
            unscale_node_b3(b, cmask, Li_tri, y4, vb);
            o0 = 0.5f * (o0 + vb[0]); o1 = 0.5f * (o1 + vb[1]); o2 = 0.5f * (o2 + vb[2]);
        }
    }
    const int k = 3 * p;
    d[k]     = dinv[k]     != 0.0f ? o0 : 0.0f;
    d[k + 1] = dinv[k + 1] != 0.0f ? o1 : 0.0f;
    d[k + 2] = dinv[k + 2] != 0.0f ? o2 : 0.0f;
}

__kernel void scale_mask_copy_f32_b3(__global const float *cmask, __global const float *Li_tri,
                                     __global const float *src, __global float *dst)
{
    const int I = (int)get_global_id(0), i3 = 3 * I;
    float o[3];
    unscale_node_b3(I, cmask, Li_tri, src, o);
    dst[i3] = o[0]; dst[i3 + 1] = o[1]; dst[i3 + 2] = o[2];
}

__kernel void expand_q_s_b3(__global const int *map, __global const int *sref, __global const int *srot, __global const float *sr,
                            __global const float *cmask, __global const float *Li_tri, __global const float *y4, __global float *u)
{
    const int k = (int)get_global_id(0);
    float o[3];
    eval_t4_s_b3(k, map, sref, srot, sr, cmask, Li_tri, y4, o);
    u[3 * k] = o[0]; u[3 * k + 1] = o[1]; u[3 * k + 2] = o[2];
}
#endif
