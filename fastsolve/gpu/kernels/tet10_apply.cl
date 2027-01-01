// Matrix-free stiffness apply y = K u for 10-node tetrahedra (CalculiX C3D10 node order),
// linear elasticity, one isotropic material, 4 integration points per element.
// OpenCL C 1.2 feature level. Build with -DUSE_DOUBLE for float64 (needs cl_khr_fp64).
//
// Array layout (a C++ host can fill the same buffers):
//   u, y   real[3*N]      node-major: u[3*n + i], i = x, y, z
//   tets   int [10*E]     tets[10*e + a], 0-based node numbers (or the packed form of CONN16 below), a in C3D10 order:
//                         corners 0..3, then mid-side nodes on the corner pairs
//                         (0,1) (1,2) (2,0) (0,3) (1,3) (2,3)
//   geo    real[40*E]     geo[40*e + 10*g + 3*k + j] = d xi_k / d x_j at integration point g
//                         (inverse Jacobian; xi = (L2, L3, L4), L1 = 1 - sum),
//                         geo[40*e + 10*g + 9]       = det J / 24 (integration weight)
//                         Point g has L_g = 0.58541..., the other three L = 0.13819...
//   lam, mu               Lame constants
//
// Two race-free ways to add the element forces into y:
//   1. tet10_apply_color: elements sorted by colour (no two elements of one colour share a
//      node). One launch per colour over the elements [e0, e1). y must be zero before the
//      first colour (kernel zero).
//   2. tet10_elem_force + node_gather: first every element writes its 30 forces to
//      fe[30*e + 3*a + i]; then every node adds its entries. ptr int[N+1], inc int[10*E]:
//      node n owns inc[ptr[n] .. ptr[n+1]), each entry = 10*e + a. y is overwritten.
#ifdef USE_DOUBLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
#else
typedef float real;
#endif

#define GA4 ((real)(4.0 * 0.5854101966249685))
#define GB4 ((real)(4.0 * 0.1381966011250105))
#define CB4 ((real)(4.0 * 0.1381966011250105 - 1.0))
#define S4  ((real)(4.0 * (0.5854101966249685 - 0.1381966011250105)))

// -DGEO_IDX (C++ OpenCL host only): every element has its one-point entry geo_aff[10*e] (Gauss point 0, in the
// kernel's precision). A curved element (not affine in float64; gidx[e] = its slot, else -1) also has 30 float32
// deltas gdel[30*slot + 10*(g-1) + k] = geo(g)[k] - geo(0)[k] for Gauss points 1-3, shared by the float64 and the
// float32 kernels (120 bytes a curved element instead of 320 + 160). The float32 kernels use the one-point entry
// alone when the looser float32 affinity test passes (is_aff = is_aff32). The float64 kernels read the one-point entry
// as the float32 value plus its float32 remainder geo_lo (48 significant bits), so both precisions share geo_aff.
// -DMULTI_MAT (with GEO_IDX): several linear isotropic materials. mat[e] = the material of element e, one byte. tet10_geo_split
// takes mu_material / mu into the Gauss weights, so mu stays one number for all kernels; lamtab[mat[e]] = lam mu / mu_material
// takes the place of lam. Without it the kernels are the ones of a single material, token for token.
#ifdef MULTI_MAT
#define LAM_ARG lam_unused
#define MAT_ARG , __global const uchar *mat, __constant real *lamtab
#define MAT_LAM(T) const T lam = lamtab[mat[e]];
#else
#define LAM_ARG lam
#define MAT_ARG
#define MAT_LAM(T)
#endif

#ifdef GEO_IDX
#define GIDX_ARG , __global const int *gidx
#ifdef USE_DOUBLE
#define GLO_ARG , __global const float *geo_lo
#else
#define GLO_ARG
#endif
#define GSLOT(e) gidx[e]
#define GFULL_T float
#define GFULL_OFF(e) (30 * gidx[e])
#define DIAG_GEO_ARGS , __global const real *geo_aff, __global const uchar *is_aff, __global const int *gidx
// a run over a part of the elements fills the buffer from its start: first = the first element of the part
#define PART_ARG , const int first
#define PART_FIRST first
#define DIAG_LOAD(J, e, g) \
    for (int k_ = 0; k_ < 10; k_++) \
        J[k_] = (is_aff[e] || (g) == 0) ? geo_aff[10 * (e) + k_] : geo_aff[10 * (e) + k_] + (real)geo[30 * gidx[e] + 10 * ((g) - 1) + k_];
#else
#define GIDX_ARG
#define GLO_ARG
#define GSLOT(e) (e)
#define GFULL_T real
#define GFULL_OFF(e) (40 * (e))
#define DIAG_GEO_ARGS
#define PART_ARG
#define PART_FIRST 0
#define DIAG_LOAD(J, e, g) for (int k_ = 0; k_ < 10; k_++) J[k_] = geo[40 * (e) + 10 * (g) + k_];
#endif

__constant int EI[6] = {0, 1, 2, 0, 1, 2};
__constant int EJ[6] = {1, 2, 0, 3, 3, 3};

// Offset of an incidence entry in the element forces: 3 * (10 * e + a), or with -DGEO_IDX the packed e << 4 | a.
// Node a of element e. CONN16: `tets` holds records of 64 elements, four base nodes (or first minus the offset of the int32
// numbers of a patch that spans too many nodes) and 64 * 10 uint16, number of the base << 14 | offset (qpack::pack_conn16):
// 20 bytes per element in two loads.
#ifdef CONN16
#define CONN_LOAD(t, e) \
    const __global int *conn_p = (t) + 324 * ((e) >> 6); \
    const int4 conn_b = vload4(0, conn_p); \
    int8 conn_l; int2 conn_h; \
    if (conn_b.x >= 0) { \
        const __global ushort *conn_s = (const __global ushort *)(conn_p + 4 + 5 * ((e) & 63)); \
        const int8 conn_v = convert_int8(vload8(0, conn_s)); const int2 conn_w = convert_int2(vload2(4, conn_s)); \
        conn_l = (conn_v & 0x3fff) + select(select((int8)conn_b.x, (int8)conn_b.y, (conn_v & 0x4000) != 0), \
                                            select((int8)conn_b.z, (int8)conn_b.w, (conn_v & 0x4000) != 0), conn_v >= 0x8000); \
        conn_h = (conn_w & 0x3fff) + select(select((int2)conn_b.x, (int2)conn_b.y, (conn_w & 0x4000) != 0), \
                                            select((int2)conn_b.z, (int2)conn_b.w, (conn_w & 0x4000) != 0), conn_w >= 0x8000); \
    } else { \
        conn_l = vload8(0, (t) - conn_b.x + 10 * ((e) & 63)); conn_h = vload2(4, (t) - conn_b.x + 10 * ((e) & 63)); \
    } \
    const int conn_n[10] = {conn_l.s0, conn_l.s1, conn_l.s2, conn_l.s3, conn_l.s4, conn_l.s5, conn_l.s6, conn_l.s7, conn_h.x, conn_h.y};
#define CONN_NODE(t, e, a) conn_n[a]
inline int conn_at(__global const int *t, const int e, const int a)
{
    const __global int *p = t + 324 * (e >> 6);
    const int k = 10 * (e & 63) + a;
    if (p[0] < 0) return t[k - p[0]];
    const int v = ((const __global ushort *)(p + 4))[k];
    return p[v >> 14] + (v & 0x3fff);
}
#else
#define CONN_LOAD(t, e)
#define CONN_NODE(t, e, a) (t)[10 * (e) + (a)]
inline int conn_at(__global const int *t, const int e, const int a) { return t[10 * e + a]; }
#endif

#ifdef GEO_IDX
#define IQ3(v) (30 * ((v) >> 4) + 3 * ((v) & 15))
#else
#define IQ3(v) (3 * (v))
#endif

// fe = K_e ue for one element: exact factored GB4 + (GA4 - GB4) reference pullback/pushforward
// (3-4x fewer reference ops, symmetric 6-component stress, lower VGPR pressure).
// When affine != 0, ge points to 10 values (J0[9], w0) shared by all 4 Gauss points; else, with gd == 0, 40 values;
// else ge holds Gauss point 0 and gd the 30 float32 deltas of points 1-3 (point g = ge + gd[10*(g-1) ..]).
#if defined(GEO_IDX) && defined(USE_DOUBLE)
#define GE_T const real
#else
#define GE_T __global const real
#endif
static inline void tet10_force_impl(const real *ue, GE_T *ge, __global const float *gd, const int affine, const real lam, const real mu, real *fe)
{
    real rb[9], ps[9];
    for (int i = 0; i < 3; i++) {
        const real u0 = ue[0 + i], u1 = ue[3 + i], u2 = ue[6 + i], u3 = ue[9 + i];
        const real u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i], u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i];
        const real b0 = CB4 * u0 + GB4 * (u4 + u6 + u7);
        rb[3 * i + 0] = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0;
        rb[3 * i + 1] = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0;
        rb[3 * i + 2] = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0;
        ps[3 * i + 0] = (real)0; ps[3 * i + 1] = (real)0; ps[3 * i + 2] = (real)0;
    }
    real J00 = 0, J01 = 0, J02 = 0, J10 = 0, J11 = 0, J12 = 0, J20 = 0, J21 = 0, J22 = 0, w = 0;
    if (affine) {
        J00 = ge[0]; J01 = ge[1]; J02 = ge[2];
        J10 = ge[3]; J11 = ge[4]; J12 = ge[5];
        J20 = ge[6]; J21 = ge[7]; J22 = ge[8]; w = ge[9];
    }
    for (int g = 0; g < 4; g++) {
        if (!affine && gd) {
            J00 = ge[0]; J01 = ge[1]; J02 = ge[2];
            J10 = ge[3]; J11 = ge[4]; J12 = ge[5];
            J20 = ge[6]; J21 = ge[7]; J22 = ge[8]; w = ge[9];
            if (g > 0) {
                __global const float *D = gd + 10 * (g - 1);
                J00 += (real)D[0]; J01 += (real)D[1]; J02 += (real)D[2];
                J10 += (real)D[3]; J11 += (real)D[4]; J12 += (real)D[5];
                J20 += (real)D[6]; J21 += (real)D[7]; J22 += (real)D[8]; w += (real)D[9];
            }
        } else if (!affine) {
            GE_T *J = ge + 10 * g;
            J00 = J[0]; J01 = J[1]; J02 = J[2];
            J10 = J[3]; J11 = J[4]; J12 = J[5];
            J20 = J[6]; J21 = J[7]; J22 = J[8]; w = J[9];
        }
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21;
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24;
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27;
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9;
        real h00, h01, h02, h10, h11, h12, h20, h21, h22;
        {
            const real r0 = rb[0] + S4 * (ue[ib + 0] - ue[ia + 0]);
            const real r1 = rb[1] + S4 * (ue[ic + 0] - ue[ia + 0]);
            const real r2 = rb[2] + S4 * (ue[id + 0] - ue[ia + 0]);
            h00 = r0*J00 + r1*J10 + r2*J20; h01 = r0*J01 + r1*J11 + r2*J21; h02 = r0*J02 + r1*J12 + r2*J22;
        }
        {
            const real r0 = rb[3] + S4 * (ue[ib + 1] - ue[ia + 1]);
            const real r1 = rb[4] + S4 * (ue[ic + 1] - ue[ia + 1]);
            const real r2 = rb[5] + S4 * (ue[id + 1] - ue[ia + 1]);
            h10 = r0*J00 + r1*J10 + r2*J20; h11 = r0*J01 + r1*J11 + r2*J21; h12 = r0*J02 + r1*J12 + r2*J22;
        }
        {
            const real r0 = rb[6] + S4 * (ue[ib + 2] - ue[ia + 2]);
            const real r1 = rb[7] + S4 * (ue[ic + 2] - ue[ia + 2]);
            const real r2 = rb[8] + S4 * (ue[id + 2] - ue[ia + 2]);
            h20 = r0*J00 + r1*J10 + r2*J20; h21 = r0*J01 + r1*J11 + r2*J21; h22 = r0*J02 + r1*J12 + r2*J22;
        }
        const real tr = lam * w * (h00 + h11 + h22), m2 = mu * w, two_m2 = (real)2 * m2;
        const real s00 = tr + two_m2 * h00, s11 = tr + two_m2 * h11, s22 = tr + two_m2 * h22;
        const real s01 = m2 * (h01 + h10), s12 = m2 * (h12 + h21), s02 = m2 * (h02 + h20);
        for (int i = 0; i < 3; i++) {
            const real si0 = (i == 0) ? s00 : (i == 1) ? s01 : s02;
            const real si1 = (i == 0) ? s01 : (i == 1) ? s11 : s12;
            const real si2 = (i == 0) ? s02 : (i == 1) ? s12 : s22;
            const real p1 = si0*J00 + si1*J01 + si2*J02;
            const real p2 = si0*J10 + si1*J11 + si2*J12;
            const real p3 = si0*J20 + si1*J21 + si2*J22;
            const real p0 = -(p1 + p2 + p3);
            ps[3 * i + 0] += p1; ps[3 * i + 1] += p2; ps[3 * i + 2] += p3;
            const real sp0 = S4 * p0, sp1 = S4 * p1, sp2 = S4 * p2, sp3 = S4 * p3;
            if (g == 0) { fe[0 + i] = sp0; fe[12 + i] = sp1; fe[18 + i] = sp2; fe[21 + i] = sp3; }
            else if (g == 1) { fe[12 + i] += sp0; fe[3 + i] = sp1; fe[15 + i] = sp2; fe[24 + i] = sp3; }
            else if (g == 2) { fe[18 + i] += sp0; fe[15 + i] += sp1; fe[6 + i] = sp2; fe[27 + i] = sp3; }
            else { fe[21 + i] += sp0; fe[24 + i] += sp1; fe[27 + i] += sp2; fe[9 + i] = sp3; }
        }
    }
    for (int i = 0; i < 3; i++) {
        const real p1 = ps[3 * i + 0], p2 = ps[3 * i + 1], p3 = ps[3 * i + 2];
        const real p0 = -(p1 + p2 + p3);
        fe[0 + i] += CB4 * p0; fe[3 + i] += CB4 * p1; fe[6 + i] += CB4 * p2; fe[9 + i] += CB4 * p3;
        const real t01 = GB4 * (p0 + p1), t12 = GB4 * (p1 + p2), t20 = GB4 * (p2 + p0);
        fe[12 + i] += t01; fe[27 + i] -= t01;
        fe[15 + i] += t12; fe[21 + i] -= t12;
        fe[18 + i] += t20; fe[24 + i] -= t20;
    }
}

#if !(defined(GEO_IDX) && defined(USE_DOUBLE)) // not used by the C++ host
static inline void tet10_force(const real *ue, __global const real *ge, const real lam, const real mu, real *fe)
{
    tet10_force_impl(ue, ge, 0, 0, lam, mu, fe);
}

// Scheme 1: one colour, elements [e0, e1). Global size >= e1 - e0.
__kernel void tet10_apply_color(const int e0, const int e1, const real lam, const real mu,
                                __global const int *tets, __global const real *geo,
                                __global const real *u, __global real *y)
{
    const int e = e0 + (int)get_global_id(0);
    if (e >= e1) return;
    int nd[10];
    real ue[30], fe[30];
    CONN_LOAD(tets, e)
    for (int a = 0; a < 10; a++) {
        const int n = CONN_NODE(tets, e, a);
        nd[a] = n;
        ue[3 * a] = u[3 * n]; ue[3 * a + 1] = u[3 * n + 1]; ue[3 * a + 2] = u[3 * n + 2];
    }
    tet10_force(ue, geo + 40 * e, lam, mu, fe);
    for (int a = 0; a < 10; a++) {
        const int n = nd[a];
        y[3 * n] += fe[3 * a]; y[3 * n + 1] += fe[3 * a + 1]; y[3 * n + 2] += fe[3 * a + 2];
    }
}

// Scheme 2, pass 1: element forces. Global size E.
__kernel void tet10_elem_force(const real lam, const real mu,
                               __global const int *tets, __global const real *geo,
                               __global const real *u, __global real *fe_out)
{
    const int e = (int)get_global_id(0);
    real ue[30], fe[30];
    CONN_LOAD(tets, e)
    for (int a = 0; a < 10; a++) {
        const int n = CONN_NODE(tets, e, a);
        ue[3 * a] = u[3 * n]; ue[3 * a + 1] = u[3 * n + 1]; ue[3 * a + 2] = u[3 * n + 2];
    }
    tet10_force(ue, geo + 40 * e, lam, mu, fe);
    for (int q = 0; q < 30; q++) fe_out[30 * e + q] = fe[q];
}
#endif

// Scheme 2, pass 1 (affine-aware): straight elements load 10 floats (4x less geo traffic), curved load 40. Global size E.
__kernel void tet10_elem_force_aff(const real LAM_ARG, const real mu,
                                   __global const int *tets, __global const GFULL_T *geo_aff, __global const GFULL_T *geo_full,
                                   __global const uchar *is_aff, __global const real *u, __global real *fe_out GIDX_ARG GLO_ARG PART_ARG MAT_ARG)
{
    const int e = (int)get_global_id(0);
    MAT_LAM(real)
    real ue[30], fe[30];
    CONN_LOAD(tets, e)
    for (int a = 0; a < 10; a++) {
        const int n = CONN_NODE(tets, e, a);
        ue[3 * a] = u[3 * n]; ue[3 * a + 1] = u[3 * n + 1]; ue[3 * a + 2] = u[3 * n + 2];
    }
#if defined(GEO_IDX) && defined(USE_DOUBLE)
    real g0[10];
    for (int k = 0; k < 10; k++) g0[k] = (real)geo_aff[10 * e + k] + (real)geo_lo[10 * e + k];
    if (is_aff[e]) tet10_force_impl(ue, g0, 0, 1, lam, mu, fe);
    else tet10_force_impl(ue, g0, geo_full + GFULL_OFF(e), 0, lam, mu, fe);
#elif defined(GEO_IDX)
    if (is_aff[e]) tet10_force_impl(ue, geo_aff + 10 * e, 0, 1, lam, mu, fe);
    else tet10_force_impl(ue, geo_aff + 10 * e, geo_full + GFULL_OFF(e), 0, lam, mu, fe);
#else
    if (is_aff[e]) tet10_force_impl(ue, geo_aff + 10 * e, 0, 1, lam, mu, fe);
    else tet10_force_impl(ue, geo_full + 40 * e, 0, 0, lam, mu, fe);
#endif
    const int o = 30 * (e - PART_FIRST);
    for (int q = 0; q < 30; q++) fe_out[o + q] = fe[q];
}

#ifndef USE_DOUBLE
// 64-byte cache-line-aligned block-scaled int16 element forces (15-bit signed mantissa = 3e-5 precision,
// full float32 exponent range, 2x smaller buffer fitting in GPU Infinity Cache). Global size E.
__kernel void tet10_elem_force_aff_i16(const float LAM_ARG, const float mu,
                                       __global const int *tets, __global const float *geo_aff, __global const float *geo_full,
                                       __global const uchar *is_aff, __global const float *u, __global short *fe16 GIDX_ARG MAT_ARG)
{
    const int e = (int)get_global_id(0);
    MAT_LAM(float)
    float ue[30], fe[30];
    CONN_LOAD(tets, e)
    for (int a = 0; a < 10; a++) {
        const int n = CONN_NODE(tets, e, a);
        ue[3 * a] = u[3 * n]; ue[3 * a + 1] = u[3 * n + 1]; ue[3 * a + 2] = u[3 * n + 2];
    }
#ifdef GEO_IDX
    if (is_aff[e]) tet10_force_impl(ue, geo_aff + 10 * e, 0, 1, lam, mu, fe);
    else tet10_force_impl(ue, geo_aff + 10 * e, geo_full + GFULL_OFF(e), 0, lam, mu, fe);
#else
    if (is_aff[e]) tet10_force_impl(ue, geo_aff + 10 * e, 0, 1, lam, mu, fe);
    else tet10_force_impl(ue, geo_full + 40 * e, 0, 0, lam, mu, fe);
#endif
    float mx = 0.0f;
    for (int q = 0; q < 30; q++) mx = fmax(mx, fabs(fe[q]));
    const float sc = mx * (1.0f / 32767.0f);
    const float inv_sc = (mx > 0.0f) ? (32767.0f / mx) : 0.0f;
    __global short *dst = fe16 + 32 * e;
    __global short2 *dst2 = (__global short2 *)dst;
    for (int q = 0; q < 15; q++)
        dst2[q] = (short2)(convert_short_sat_rte(fe[2 * q] * inv_sc), convert_short_sat_rte(fe[2 * q + 1] * inv_sc));
    *(__global float *)(dst + 30) = sc;
}

// Sum of the block-scaled int16 element forces at node n.
static inline void gather_i16(const int n, __global const int *ptr, __global const int *inc16, __global const short *fe16, float *s)
{
    int p = ptr[n]; const int e = ptr[n + 1];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
    for (; p + 1 < e; p += 2) {
        const int ea = inc16[p], eb = inc16[p + 1];
        const int ba = (ea >> 4) << 5, oa = ba + 3 * (ea & 15);
        const int bb = (eb >> 4) << 5, ob = bb + 3 * (eb & 15);
        const float sa = *(__global const float *)(fe16 + ba + 30);
        const float sb = *(__global const float *)(fe16 + bb + 30);
        s0 += sa * (float)fe16[oa]; s1 += sa * (float)fe16[oa + 1]; s2 += sa * (float)fe16[oa + 2];
        t0 += sb * (float)fe16[ob]; t1 += sb * (float)fe16[ob + 1]; t2 += sb * (float)fe16[ob + 2];
    }
    if (p < e) {
        const int ea = inc16[p], ba = (ea >> 4) << 5, oa = ba + 3 * (ea & 15);
        const float sa = *(__global const float *)(fe16 + ba + 30);
        s0 += sa * (float)fe16[oa]; s1 += sa * (float)fe16[oa + 1]; s2 += sa * (float)fe16[oa + 2];
    }
    s[0] = s0 + t0; s[1] = s1 + t1; s[2] = s2 + t2;
}

// Block-scaled int16 Chebyshev gather for ident=true meshes. inc16 encodes (e << 4) | a. Global size N.
__kernel void node_gather_cheb_i16(const float c1, const float c2, __global const int *ptr, __global const int *inc16,
                                   __global const short *fe16, __global const float *dinv,
                                   __global float *x, __global float *r, __global float *d)
{
    const int n = (int)get_global_id(0);
    float s[3]; gather_i16(n, ptr, inc16, fe16, s);
    for (int i = 0; i < 3; i++) {
        const int k = 3 * n + i;
        const float di = dinv[k], dk = d[k], rk = (di != 0.0f) ? (r[k] - s[i]) : 0.0f;
        x[k] += dk; r[k] = rk;
        d[k] = c1 * dk + c2 * di * rk;
    }
}

// 3x3 point-block diagonal of K, pass 1: writes 60 floats/elem [d00,d11,d22,d01,d02,d12] x 10 nodes to fe6_out. Global size E.
__kernel void tet10_elem_diag3(const float LAM_ARG, const float mu, __global const GFULL_T *geo, __global float *fe6_out DIAG_GEO_ARGS PART_ARG MAT_ARG)
{
    const int e = (int)get_global_id(0);
    MAT_LAM(float)
    float de[60];
    for (int q = 0; q < 60; q++) de[q] = 0.0f;
    const float lm = lam + mu;
    for (int g = 0; g < 4; g++) {
        float J[10];
        DIAG_LOAD(J, e, g);
        const float w = J[9];
        float L4[4], dL[4][3];
        for (int j = 0; j < 4; j++) L4[j] = (j == g) ? GA4 : GB4;
        for (int x = 0; x < 3; x++) {
            dL[1][x] = J[x]; dL[2][x] = J[3 + x]; dL[3][x] = J[6 + x];
            dL[0][x] = -(J[x] + J[3 + x] + J[6 + x]);
        }
        for (int a = 0; a < 10; a++) {
            float G0, G1, G2;
            if (a < 4) {
                const float f = L4[a] - 1.0f;
                G0 = f * dL[a][0]; G1 = f * dL[a][1]; G2 = f * dL[a][2];
            } else {
                const int i0 = EI[a - 4], j0 = EJ[a - 4];
                const float li = L4[i0], lj = L4[j0];
                G0 = lj * dL[i0][0] + li * dL[j0][0];
                G1 = lj * dL[i0][1] + li * dL[j0][1];
                G2 = lj * dL[i0][2] + li * dL[j0][2];
            }
            const float gg = mu * (G0 * G0 + G1 * G1 + G2 * G2);
            const float wlm = w * lm;
            de[6 * a + 0] += w * (lm * G0 * G0 + gg);
            de[6 * a + 1] += w * (lm * G1 * G1 + gg);
            de[6 * a + 2] += w * (lm * G2 * G2 + gg);
            de[6 * a + 3] += wlm * G0 * G1;
            de[6 * a + 4] += wlm * G0 * G2;
            de[6 * a + 5] += wlm * G1 * G2;
        }
    }
    const int o = 60 * (e - PART_FIRST);
    for (int q = 0; q < 60; q++) fe6_out[o + q] = de[q];
}

// Gather 6-component element nodal 3x3 diagonal blocks per node. Global size N.
__kernel void node_gather6(__global const int *ptr, __global const int *inc,
                           __global const float *fe6, __global float *y6)
{
    const int n = (int)get_global_id(0);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
    for (int p = ptr[n]; p < ptr[n + 1]; p++) {
        const int q = (2 * IQ3(inc[p]));
        s0 += fe6[q]; s1 += fe6[q + 1]; s2 += fe6[q + 2];
        s3 += fe6[q + 3]; s4 += fe6[q + 4]; s5 += fe6[q + 5];
    }
    y6[6 * n + 0] = s0; y6[6 * n + 1] = s1; y6[6 * n + 2] = s2;
    y6[6 * n + 3] = s3; y6[6 * n + 4] = s4; y6[6 * n + 5] = s5;
}

#ifdef GEO_IDX
// node_gather6 for the elements e0 <= e < e0 + ne only (fe6 starts at element e0); adds to y6 when e0 > 0.
__kernel void node_gather6_part(__global const int *ptr, __global const int *inc,
                                __global const float *fe6, __global float *y6, const int e0, const int ne)
{
    const int n = (int)get_global_id(0);
    float s[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = ptr[n]; p < ptr[n + 1]; p++) {
        const int v = inc[p] - (e0 << 4);
        if (v < 0 || (v >> 4) >= ne) continue;
        const int q = 2 * IQ3(v);
        for (int k = 0; k < 6; k++) s[k] += fe6[q + k];
    }
    for (int k = 0; k < 6; k++) y6[6 * n + k] = e0 > 0 ? y6[6 * n + k] + s[k] : s[k];
}
#endif

// Chebyshev step of node n with its 3x3 diagonal block, s: the summed element forces.
static inline void cheb_step_b3(const int n, const float c1, const float c2, __global const float *dinv3, const float *s,
                                __global float *x, __global float *r, __global float *d)
{
    const int k = 3 * n, k6 = 6 * n;
    const float d0 = dinv3[k6], d1 = dinv3[k6 + 1], d2 = dinv3[k6 + 2];
    const float d3 = dinv3[k6 + 3], d4 = dinv3[k6 + 4], d5 = dinv3[k6 + 5];
    const float r0 = (d0 != 0.0f) ? (r[k]     - s[0]) : 0.0f;
    const float r1 = (d1 != 0.0f) ? (r[k + 1] - s[1]) : 0.0f;
    const float r2 = (d2 != 0.0f) ? (r[k + 2] - s[2]) : 0.0f;
    const float dk0 = d[k], dk1 = d[k + 1], dk2 = d[k + 2];
    x[k] += dk0; x[k + 1] += dk1; x[k + 2] += dk2;
    r[k] = r0; r[k + 1] = r1; r[k + 2] = r2;
    d[k]     = c1 * dk0 + c2 * (d0 * r0 + d3 * r1 + d4 * r2);
    d[k + 1] = c1 * dk1 + c2 * (d3 * r0 + d1 * r1 + d5 * r2);
    d[k + 2] = c1 * dk2 + c2 * (d4 * r0 + d5 * r1 + d2 * r2);
}

// 3x3 point-block Jacobi Chebyshev gather (ident=true, float32 fe). Global size N.
__kernel void node_gather_cheb_b3(const float c1, const float c2, __global const int *ptr, __global const int *inc,
                                  __global const float *fe, __global const float *dinv3,
                                  __global float *x, __global float *r, __global float *d)
{
    const int n = (int)get_global_id(0);
    int p = ptr[n]; const int e = ptr[n + 1];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
    for (; p + 1 < e; p += 2) {
        const int q = IQ3(inc[p]), q2 = IQ3(inc[p + 1]);
        s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2];
        t0 += fe[q2]; t1 += fe[q2 + 1]; t2 += fe[q2 + 2];
    }
    if (p < e) { const int q = IQ3(inc[p]); s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2]; }
    const float s[3] = {s0 + t0, s1 + t1, s2 + t2};
    cheb_step_b3(n, c1, c2, dinv3, s, x, r, d);
}

// 3x3 point-block Jacobi Chebyshev gather (ident=true, block-scaled int16 fe16). Global size N.
__kernel void node_gather_cheb_i16_b3(const float c1, const float c2, __global const int *ptr, __global const int *inc16,
                                      __global const short *fe16, __global const float *dinv3,
                                      __global float *x, __global float *r, __global float *d)
{
    const int n = (int)get_global_id(0);
    float s[3]; gather_i16(n, ptr, inc16, fe16, s);
    cheb_step_b3(n, c1, c2, dinv3, s, x, r, d);
}

// d = c * D_3x3^{-1} r (first Chebyshev direction for non-cgmode fallback). Global size Q.
__kernel void scaled_dinv_b3(const float c, __global const float *dinv3, __global const float *r, __global float *d)
{
    const int j = (int)get_global_id(0);
    const int p = 3 * j, p6 = 6 * j;
    const float d0 = dinv3[p6], d1 = dinv3[p6 + 1], d2 = dinv3[p6 + 2];
    const float d3 = dinv3[p6 + 3], d4 = dinv3[p6 + 4], d5 = dinv3[p6 + 5];
    const float r0 = (d0 != 0.0f) ? r[p]     : 0.0f;
    const float r1 = (d1 != 0.0f) ? r[p + 1] : 0.0f;
    const float r2 = (d2 != 0.0f) ? r[p + 2] : 0.0f;
    d[p]     = c * (d0 * r0 + d3 * r1 + d4 * r2);
    d[p + 1] = c * (d3 * r0 + d1 * r1 + d5 * r2);
    d[p + 2] = c * (d4 * r0 + d5 * r1 + d2 * r2);
}
#endif

// Scheme 2, pass 2: every node adds its element forces. Global size N.
__kernel void node_gather(__global const int *ptr, __global const int *inc,
                          __global const real *fe, __global real *y)
{
    const int n = (int)get_global_id(0);
    real s0 = 0, s1 = 0, s2 = 0;
#ifdef GN2  // two entries a pass, each with its own partial sums
    int p = ptr[n]; const int e = ptr[n + 1];
    real t0 = 0, t1 = 0, t2 = 0;
    for (; p + 1 < e; p += 2) {
        const int q = IQ3(inc[p]), q2 = IQ3(inc[p + 1]);
        s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2]; t0 += fe[q2]; t1 += fe[q2 + 1]; t2 += fe[q2 + 2];
    }
    if (p < e) { const int q = IQ3(inc[p]); s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2]; }
    s0 += t0; s1 += t1; s2 += t2;
#else
    for (int p = ptr[n]; p < ptr[n + 1]; p++) {
        const int q = IQ3(inc[p]);
        s0 += fe[q]; s1 += fe[q + 1]; s2 += fe[q + 2];
    }
#endif
    y[3 * n] = s0; y[3 * n + 1] = s1; y[3 * n + 2] = s2;
}

// Diagonal of K, pass 1: the element's 30 diagonal entries to fe_out[30*e + 3*a + i]. Global size E.
// Pass 2 is node_gather (y = diag K).
__kernel void tet10_elem_diag(const real LAM_ARG, const real mu, __global const GFULL_T *geo, __global real *fe_out DIAG_GEO_ARGS MAT_ARG)
{
    const int e = (int)get_global_id(0);
    MAT_LAM(real)
    real de[30];
    for (int q = 0; q < 30; q++) de[q] = 0;
    for (int g = 0; g < 4; g++) {
        real J[10];
        DIAG_LOAD(J, e, g);
        const real w = J[9];
        real L4[4], dL[4][3];  // dL[j][x] = d L_j / d x
        for (int j = 0; j < 4; j++) L4[j] = (j == g) ? GA4 : GB4;
        for (int x = 0; x < 3; x++) {
            dL[1][x] = J[x]; dL[2][x] = J[3 + x]; dL[3][x] = J[6 + x];
            dL[0][x] = -(J[x] + J[3 + x] + J[6 + x]);
        }
        for (int a = 0; a < 10; a++) {
            real G[3];  // gradient of shape function a
            if (a < 4) { for (int x = 0; x < 3; x++) G[x] = (L4[a] - (real)1) * dL[a][x]; }
            else { const int i0 = EI[a - 4], j0 = EJ[a - 4]; for (int x = 0; x < 3; x++) G[x] = L4[j0] * dL[i0][x] + L4[i0] * dL[j0][x]; }
            const real gg = mu * (G[0] * G[0] + G[1] * G[1] + G[2] * G[2]);
            for (int i = 0; i < 3; i++) de[3 * a + i] += w * ((lam + mu) * G[i] * G[i] + gg);
        }
    }
    for (int q = 0; q < 30; q++) fe_out[30 * e + q] = de[q];
}

// Chebyshev smoother step fused with the node gather (scheme 2, pass 2). Before the launch
// fe holds the element forces of d (tet10_elem_force with u = d). Per node:
//   Kd = gathered forces;  x += d;  r -= Kd;  d = c1 d + c2 dinv r
// dinv real[3*N] = 1 / diag K, and 0 on a fixed degree of freedom (d, x stay 0 there).
// Start: x = 0 (or any x with r = b - K x), d = dinv r / theta. Global size N.
__kernel void node_gather_cheb(const real c1, const real c2, __global const int *ptr, __global const int *inc,
                               __global const real *fe, __global const real *dinv,
                               __global real *x, __global real *r, __global real *d)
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
    const real s[3] = {s0 + t0, s1 + t1, s2 + t2};
    for (int i = 0; i < 3; i++) {
        const int k = 3 * n + i;
        const real di = dinv[k], dk = d[k], rk = (di != (real)0) ? (r[k] - s[i]) : (real)0;
        x[k] += dk; r[k] = rk;
        d[k] = c1 * dk + c2 * di * rk;
    }
}

// d = c dinv r (first Chebyshev direction, c = 1 / theta). Global size 3*N.
__kernel void scaled_dinv(const real c, __global const real *dinv, __global const real *r, __global real *d)
{
    const size_t k = get_global_id(0);
    d[k] = c * dinv[k] * r[k];
}

// y = 0. Global size 3*N.
__kernel void zero(__global real *y) { y[get_global_id(0)] = 0; }

// round 20 (FS_GPU_DGEO): the geometry factors of fsg_geometry on the device, from the node coordinates: geo[40 e + 10 g + 3 k + j] = d xi_k / d x_j
// at Gauss point g, [.. + 9] = det J / 24. One work item an element. Run in the double program; the float copy is cg.cl's to_float.
__kernel void tet10_geo(__global const int *tets, __global const real *X, __global real *geo)
{
    const int e = get_global_id(0);
    const int EA[6] = {0, 1, 2, 0, 1, 2}, EB[6] = {1, 2, 0, 3, 3, 3};
    const real ga = (real)0.5854101966249685, gb = (real)0.1381966011250105;
    real x[10][3];
    CONN_LOAD(tets, e)
    for (int a = 0; a < 10; a++) { const int n = CONN_NODE(tets, e, a); x[a][0] = X[3 * n]; x[a][1] = X[3 * n + 1]; x[a][2] = X[3 * n + 2]; }
    for (int g = 0; g < 4; g++) {
        real L[4] = {gb, gb, gb, gb}; L[g] = ga;
        real J[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for (int a = 0; a < 10; a++) {
            real dl[4] = {0, 0, 0, 0};
            if (a < 4) dl[a] = 4 * L[a] - 1;
            else { dl[EA[a - 4]] = 4 * L[EB[a - 4]]; dl[EB[a - 4]] = 4 * L[EA[a - 4]]; }
            for (int k = 0; k < 3; k++) { const real dn = dl[k + 1] - dl[0]; J[0][k] += x[a][0] * dn; J[1][k] += x[a][1] * dn; J[2][k] += x[a][2] * dn; }
        }
        const real c00 = J[1][1] * J[2][2] - J[1][2] * J[2][1], c01 = J[1][2] * J[2][0] - J[1][0] * J[2][2], c02 = J[1][0] * J[2][1] - J[1][1] * J[2][0];
        const real det = J[0][0] * c00 + J[0][1] * c01 + J[0][2] * c02, d = 1 / det;
        const int o = 40 * e + 10 * g;
        geo[o + 0] = c00 * d; geo[o + 1] = (J[0][2] * J[2][1] - J[0][1] * J[2][2]) * d; geo[o + 2] = (J[0][1] * J[1][2] - J[0][2] * J[1][1]) * d;
        geo[o + 3] = c01 * d; geo[o + 4] = (J[0][0] * J[2][2] - J[0][2] * J[2][0]) * d; geo[o + 5] = (J[0][2] * J[1][0] - J[0][0] * J[1][2]) * d;
        geo[o + 6] = c02 * d; geo[o + 7] = (J[0][1] * J[2][0] - J[0][0] * J[2][1]) * d; geo[o + 8] = (J[0][0] * J[1][1] - J[0][1] * J[1][0]) * d;
        geo[o + 9] = det / 24;
    }
}

#ifdef USE_DOUBLE
#ifdef GEO_IDX
// Geometry kernel. mode 0: the one-point entries (Gauss point 0: geo32_aff + geo_lo) and the flags is_aff32, is_aff64 of every element;
// 1: the float32 deltas gdel of points 1-3 of the elements with a slot (gidx[e] >= 0); 2: both in one pass
// (sets *miss when a curved element has no slot, so the host must assign the slots again).   Global size E.
__kernel void tet10_geo_split(__global const int *tets, __global const double *X,
                              __global float *gdel, __global float *geo_lo, __global float *geo32_aff,
                              __global uchar *is_aff32, __global uchar *is_aff64, __global const int *gidx, const int mode, __global int *miss,
                              __global const double *stiff, const int fstep // stiffness factor of element e: stiff[e * fstep]
#ifdef MULTI_MAT
                              , __global const uchar *mat // stiff[mat[e]] instead: mu of the material / mu of the kernels
#endif
                              )
{
    const int e = (int)get_global_id(0);
    const int sl = gidx[e];
    if (mode == 1 && sl < 0) return;
    const int EA[6] = {0, 1, 2, 0, 1, 2}, EB[6] = {1, 2, 0, 3, 3, 3};
    const double ga = 0.5854101966249685, gb = 0.1381966011250105;
    double x[10][3];
    CONN_LOAD(tets, e)
    for (int a = 0; a < 10; a++) { const int n = CONN_NODE(tets, e, a); x[a][0] = X[3 * n]; x[a][1] = X[3 * n + 1]; x[a][2] = X[3 * n + 2]; }
    double j0[10];
    double s0 = 0.0, dmax = 0.0, wdmax = 0.0;
    for (int g = 0; g < 4; g++) {
        double L[4] = {gb, gb, gb, gb}; L[g] = ga;
        double J[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for (int a = 0; a < 10; a++) {
            double dl[4] = {0, 0, 0, 0};
            if (a < 4) dl[a] = 4.0 * L[a] - 1.0;
            else { dl[EA[a - 4]] = 4.0 * L[EB[a - 4]]; dl[EB[a - 4]] = 4.0 * L[EA[a - 4]]; }
            for (int k = 0; k < 3; k++) { const double dn = dl[k + 1] - dl[0]; J[0][k] += x[a][0] * dn; J[1][k] += x[a][1] * dn; J[2][k] += x[a][2] * dn; }
        }
        const double c00 = J[1][1] * J[2][2] - J[1][2] * J[2][1], c01 = J[1][2] * J[2][0] - J[1][0] * J[2][2], c02 = J[1][0] * J[2][1] - J[1][1] * J[2][0];
        const double det = J[0][0] * c00 + J[0][1] * c01 + J[0][2] * c02, d = 1.0 / det;
        double cur[10];
        cur[0] = c00 * d; cur[1] = (J[0][2] * J[2][1] - J[0][1] * J[2][2]) * d; cur[2] = (J[0][1] * J[1][2] - J[0][2] * J[1][1]) * d;
        cur[3] = c01 * d; cur[4] = (J[0][0] * J[2][2] - J[0][2] * J[2][0]) * d; cur[5] = (J[0][2] * J[1][0] - J[0][0] * J[1][2]) * d;
        cur[6] = c02 * d; cur[7] = (J[0][1] * J[2][0] - J[0][0] * J[2][1]) * d; cur[8] = (J[0][0] * J[1][1] - J[0][1] * J[1][0]) * d;
        cur[9] = det / 24.0;
#ifdef MULTI_MAT
        cur[9] *= stiff[mat[e]];
#else
        cur[9] *= stiff[e * fstep];
#endif
        if (mode != 0 && g > 0 && sl >= 0)
            for (int k = 0; k < 10; k++) gdel[30 * sl + 10 * (g - 1) + k] = (float)(cur[k] - j0[k]);
        if (mode == 1) { // point 0 is recomputed bit-identically to the mode-0 value
            if (g == 0) for (int k = 0; k < 10; k++) j0[k] = cur[k];
            continue;
        }
        if (g == 0) {
            for (int k = 0; k < 10; k++) {
                j0[k] = cur[k]; geo32_aff[10 * e + k] = (float)cur[k];
                geo_lo[10 * e + k] = (float)(cur[k] - (double)(float)cur[k]);
            }
            for (int k = 0; k < 9; k++) s0 = fmax(s0, fabs(j0[k]));
        } else {
            for (int k = 0; k < 9; k++) dmax = fmax(dmax, fabs(cur[k] - j0[k]));
            wdmax = fmax(wdmax, fabs(cur[9] - j0[9]));
        }
    }
    if (mode == 1) return;
    const double aw0 = fabs(j0[9]);
    is_aff32[e] = (dmax <= 1e-5 * s0 && wdmax <= 1e-5 * aw0) ? (uchar)1 : (uchar)0;
    is_aff64[e] = (dmax <= 1e-12 * s0 && wdmax <= 1e-12 * aw0) ? (uchar)1 : (uchar)0;
    if (mode == 2 && sl < 0 && !is_aff64[e]) {
        *miss = 1;
        is_aff32[e] = is_aff64[e] = (uchar)1; // no slot: keep the kernels of this pass off gdel; mode 0 sets the flags again
    }
}
#endif
#else
// GPU node-element incidence builder (replaces ~22 ms serial CPU build + 21.5 MB PCIe upload on 1M DOF).
__kernel void inc_count(const int n10, __global const int *tets, __global int *ptr)
{
    const int k = (int)get_global_id(0);
    if (k < n10) atomic_inc(ptr + conn_at(tets, k / 10, k % 10) + 1);
}

// 3-pass parallel prefix sum on ptr[0..len) using fixed 256 WGs x 256 threads (works for any len >= 1).
__kernel void inc_scan1(const int len, const int chunk, __global int *ptr, __global int *wsum)
{
    __local int sm[256];
    const int wg = (int)get_group_id(0), tid = (int)get_local_id(0);
    const int gid = wg * 256 + tid;
    const int i0 = gid * chunk, i1 = min(i0 + chunk, len);
    int sum = 0;
    for (int i = i0; i < i1; i++) { sum += ptr[i]; ptr[i] = sum; }
    sm[tid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 1; off < 256; off <<= 1) {
        const int v = (tid >= off) ? sm[tid - off] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        sm[tid] += v;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int add = (tid > 0) ? sm[tid - 1] : 0;
    for (int i = i0; i < i1; i++) ptr[i] += add;
    if (tid == 255) wsum[wg] = sm[255];
}

__kernel void inc_scan2(__global int *wsum)
{
    __local int sm[256];
    const int tid = (int)get_local_id(0);
    sm[tid] = wsum[tid];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 1; off < 256; off <<= 1) {
        const int v = (tid >= off) ? sm[tid - off] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        sm[tid] += v;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    wsum[tid] = (tid > 0) ? sm[tid - 1] : 0;
}

__kernel void inc_scan3(const int len, const int chunk, __global int *ptr, __global const int *wsum, __global int *cur)
{
    const int wg = (int)get_group_id(0), tid = (int)get_local_id(0);
    const int gid = wg * 256 + tid;
    const int i0 = gid * chunk, i1 = min(i0 + chunk, len);
    const int add = wsum[wg];
    for (int i = i0; i < i1; i++) {
        const int v = ptr[i] + add;
        ptr[i] = v;
        cur[i] = v;
    }
}

__kernel void inc_scatter(const int E, __global const int *tets, __global int *cur, __global int *inc)
{
    const int e = (int)get_global_id(0);
    if (e >= E) return;
    for (int a = 0; a < 10; a++) {
        const int pos = atomic_inc(cur + conn_at(tets, e, a));
        inc[pos] = (e << 4) | a;
    }
}
#endif
