/* Scalar C3D10 thermal element kernels (CalculiX 10-node tetrahedron, 4 Gauss points).
 *
 * Kept strictly separate from tet10_kernel.h so the linear structural fast path stays untouched.
 * Uses the exact same Gauss points (FS_GA, FS_GB), inverse Jacobian layout jinv[9*g + 3*k + i],
 * and quadrature weights wdet[g] = det(J)/24 as Model::jinv / Model::wdet.
 */
#ifndef FS_THERMAL_KERNEL_H
#define FS_THERMAL_KERNEL_H

#include <cmath>
#include <cstring>
#ifdef __AVX__
#include <immintrin.h>
#endif

namespace fs {

#if defined(__GNUC__) || defined(__clang__)
#define FS_TH_FORCE_INLINE inline __attribute__((always_inline))
#define FS_TH_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define FS_TH_FORCE_INLINE __forceinline
#define FS_TH_NOINLINE __declspec(noinline)
#else
#define FS_TH_FORCE_INLINE inline
#define FS_TH_NOINLINE
#endif

#if defined(__GNUC__) && !defined(__OPENCL_VERSION__)
#define FS_TH_HAVE_SIMD 1
typedef double fs_th_v4  __attribute__((vector_size(32), aligned(8), may_alias));
typedef float  fs_th_v8f __attribute__((vector_size(32), aligned(4), may_alias));
#endif

// A template argument loses the attributes of its type, so inside a template fs_th_v4 would be a vector the compiler takes as
// aligned to 32 bytes; the arrays it is laid over are aligned to 16 (Linux: vmovapd faults). th_mem<V> is the type with them.
template <class V> struct ThMem { typedef V type; };
#if defined(FS_TH_HAVE_SIMD)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif
template <> struct ThMem<fs_th_v4> { typedef fs_th_v4 type; };
template <> struct ThMem<fs_th_v8f> { typedef fs_th_v8f type; };
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif
template <class V> using th_mem = typename ThMem<V>::type;

FS_TH_FORCE_INLINE double th_vmax0(double a) { return a > 0.0 ? a : 0.0; }
FS_TH_FORCE_INLINE float  th_vmax0(float a)  { return a > 0.0f ? a : 0.0f; }
#if defined(FS_TH_HAVE_SIMD)
FS_TH_FORCE_INLINE fs_th_v4 th_vmax0(fs_th_v4 a)
{
#ifdef __AVX__
    __m256d av;
    std::memcpy(&av, &a, sizeof(av));
    av = _mm256_max_pd(av, _mm256_setzero_pd());
    fs_th_v4 r;
    std::memcpy(&r, &av, sizeof(r));
    return r;
#else
    fs_th_v4 z = {0.0, 0.0, 0.0, 0.0};
    return (a > z) ? a : z;
#endif
}
FS_TH_FORCE_INLINE fs_th_v8f th_vmax0(fs_th_v8f a)
{
#ifdef __AVX__
    __m256 av;
    std::memcpy(&av, &a, sizeof(av));
    av = _mm256_max_ps(av, _mm256_setzero_ps());
    fs_th_v8f r;
    std::memcpy(&r, &av, sizeof(r));
    return r;
#else
    fs_th_v8f z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    return (a > z) ? a : z;
#endif
}

// Explicit unrolled scalar gather & zero-stack register-extract scatter helpers.
// Note: AVX2 vgatherps/vgatherpd is microcoded and slower on Zen3+; scalar vector init
// lowers cleanly to fast scalar loads + vinsert/vunpck without spills.
FS_TH_FORCE_INLINE fs_th_v8f th_gather_v8f(const float * __restrict__ xp, const int * __restrict__ na)
{
    return fs_th_v8f{xp[na[0]], xp[na[1]], xp[na[2]], xp[na[3]],
                     xp[na[4]], xp[na[5]], xp[na[6]], xp[na[7]]};
}

FS_TH_FORCE_INLINE fs_th_v4 th_gather_v4(const double * __restrict__ xp, const int * __restrict__ na)
{
    return fs_th_v4{xp[na[0]], xp[na[1]], xp[na[2]], xp[na[3]]};
}

FS_TH_FORCE_INLINE void th_gather10_v8f(const float * __restrict__ xp, const int * __restrict__ nd, fs_th_v8f out[10])
{
    out[0] = th_gather_v8f(xp, nd + 0);
    out[1] = th_gather_v8f(xp, nd + 8);
    out[2] = th_gather_v8f(xp, nd + 16);
    out[3] = th_gather_v8f(xp, nd + 24);
    out[4] = th_gather_v8f(xp, nd + 32);
    out[5] = th_gather_v8f(xp, nd + 40);
    out[6] = th_gather_v8f(xp, nd + 48);
    out[7] = th_gather_v8f(xp, nd + 56);
    out[8] = th_gather_v8f(xp, nd + 64);
    out[9] = th_gather_v8f(xp, nd + 72);
}

FS_TH_FORCE_INLINE void th_gather10_v4(const double * __restrict__ xp, const int * __restrict__ nd, fs_th_v4 out[10])
{
    out[0] = th_gather_v4(xp, nd + 0);
    out[1] = th_gather_v4(xp, nd + 4);
    out[2] = th_gather_v4(xp, nd + 8);
    out[3] = th_gather_v4(xp, nd + 12);
    out[4] = th_gather_v4(xp, nd + 16);
    out[5] = th_gather_v4(xp, nd + 20);
    out[6] = th_gather_v4(xp, nd + 24);
    out[7] = th_gather_v4(xp, nd + 28);
    out[8] = th_gather_v4(xp, nd + 32);
    out[9] = th_gather_v4(xp, nd + 36);
}

template <bool INTERIOR>
FS_TH_FORCE_INLINE void th_scatter_add_v8f(float * __restrict__ yp, const int * __restrict__ na,
                                           fs_th_v8f v, int lo, unsigned ulen)
{
    alignas(32) float fb[8];
    std::memcpy(fb, &v, sizeof(fb));
    if constexpr (INTERIOR) {
        yp[na[0]] += fb[0]; yp[na[1]] += fb[1]; yp[na[2]] += fb[2]; yp[na[3]] += fb[3];
        yp[na[4]] += fb[4]; yp[na[5]] += fb[5]; yp[na[6]] += fb[6]; yp[na[7]] += fb[7];
    } else {
        if ((unsigned)(na[0] - lo) < ulen) yp[na[0]] += fb[0];
        if ((unsigned)(na[1] - lo) < ulen) yp[na[1]] += fb[1];
        if ((unsigned)(na[2] - lo) < ulen) yp[na[2]] += fb[2];
        if ((unsigned)(na[3] - lo) < ulen) yp[na[3]] += fb[3];
        if ((unsigned)(na[4] - lo) < ulen) yp[na[4]] += fb[4];
        if ((unsigned)(na[5] - lo) < ulen) yp[na[5]] += fb[5];
        if ((unsigned)(na[6] - lo) < ulen) yp[na[6]] += fb[6];
        if ((unsigned)(na[7] - lo) < ulen) yp[na[7]] += fb[7];
    }
}

template <bool INTERIOR>
FS_TH_FORCE_INLINE void th_scatter_add_v4(double * __restrict__ yp, const int * __restrict__ na,
                                          fs_th_v4 v, int lo, unsigned ulen)
{
    alignas(32) double fb[4];
    std::memcpy(fb, &v, sizeof(fb));
    if constexpr (INTERIOR) {
        yp[na[0]] += fb[0]; yp[na[1]] += fb[1]; yp[na[2]] += fb[2]; yp[na[3]] += fb[3];
    } else {
        if ((unsigned)(na[0] - lo) < ulen) yp[na[0]] += fb[0];
        if ((unsigned)(na[1] - lo) < ulen) yp[na[1]] += fb[1];
        if ((unsigned)(na[2] - lo) < ulen) yp[na[2]] += fb[2];
        if ((unsigned)(na[3] - lo) < ulen) yp[na[3]] += fb[3];
    }
}

template <bool INTERIOR>
FS_TH_FORCE_INLINE void th_scatter10_v8f(float * __restrict__ yp, const int * __restrict__ nd,
                                         const fs_th_v8f fe[10], int lo, unsigned ulen)
{
    th_scatter_add_v8f<INTERIOR>(yp, nd + 0,  fe[0], lo, ulen);
    th_scatter_add_v8f<INTERIOR>(yp, nd + 8,  fe[1], lo, ulen);
    th_scatter_add_v8f<INTERIOR>(yp, nd + 16, fe[2], lo, ulen);
    th_scatter_add_v8f<INTERIOR>(yp, nd + 24, fe[3], lo, ulen);
    th_scatter_add_v8f<INTERIOR>(yp, nd + 32, fe[4], lo, ulen);
    th_scatter_add_v8f<INTERIOR>(yp, nd + 40, fe[5], lo, ulen);
    th_scatter_add_v8f<INTERIOR>(yp, nd + 48, fe[6], lo, ulen);
    th_scatter_add_v8f<INTERIOR>(yp, nd + 56, fe[7], lo, ulen);
    th_scatter_add_v8f<INTERIOR>(yp, nd + 64, fe[8], lo, ulen);
    th_scatter_add_v8f<INTERIOR>(yp, nd + 72, fe[9], lo, ulen);
}

template <bool INTERIOR>
FS_TH_FORCE_INLINE void th_scatter10_v4(double * __restrict__ yp, const int * __restrict__ nd,
                                        const fs_th_v4 fe[10], int lo, unsigned ulen)
{
    th_scatter_add_v4<INTERIOR>(yp, nd + 0,  fe[0], lo, ulen);
    th_scatter_add_v4<INTERIOR>(yp, nd + 4,  fe[1], lo, ulen);
    th_scatter_add_v4<INTERIOR>(yp, nd + 8,  fe[2], lo, ulen);
    th_scatter_add_v4<INTERIOR>(yp, nd + 12, fe[3], lo, ulen);
    th_scatter_add_v4<INTERIOR>(yp, nd + 16, fe[4], lo, ulen);
    th_scatter_add_v4<INTERIOR>(yp, nd + 20, fe[5], lo, ulen);
    th_scatter_add_v4<INTERIOR>(yp, nd + 24, fe[6], lo, ulen);
    th_scatter_add_v4<INTERIOR>(yp, nd + 28, fe[7], lo, ulen);
    th_scatter_add_v4<INTERIOR>(yp, nd + 32, fe[8], lo, ulen);
    th_scatter_add_v4<INTERIOR>(yp, nd + 36, fe[9], lo, ulen);
}
#endif

static constexpr double FS_TH_GA = 0.5854101966249685;
static constexpr double FS_TH_GB = 0.1381966011250105;

static constexpr int FS_TH_EDGE_I[6] = {0, 1, 2, 0, 1, 2};
static constexpr int FS_TH_EDGE_J[6] = {1, 2, 0, 3, 3, 3};

// Precompute 4-GP C3D10 reference shape functions N4[4*10] and reference gradients dN4[4*30].
inline void th_tet10_tables(double N4[40], double dN4[120])
{
    for (int g = 0; g < 4; g++) {
        double L[4];
        for (int a = 0; a < 4; a++) L[a] = (a == g) ? FS_TH_GA : FS_TH_GB;
        double *N = N4 + 10 * g;
        for (int a = 0; a < 4; a++) N[a] = L[a] * (2.0 * L[a] - 1.0);
        for (int m = 0; m < 6; m++) N[4 + m] = 4.0 * L[FS_TH_EDGE_I[m]] * L[FS_TH_EDGE_J[m]];

        double dL[40] = {0.0};
        for (int a = 0; a < 4; a++) dL[4 * a + a] = 4.0 * L[a] - 1.0;
        for (int m = 0; m < 6; m++) {
            dL[4 * (4 + m) + FS_TH_EDGE_I[m]] = 4.0 * L[FS_TH_EDGE_J[m]];
            dL[4 * (4 + m) + FS_TH_EDGE_J[m]] = 4.0 * L[FS_TH_EDGE_I[m]];
        }
        double *dN = dN4 + 30 * g;
        for (int a = 0; a < 10; a++)
            for (int j = 0; j < 3; j++) dN[3 * a + j] = dL[4 * a + j + 1] - dL[4 * a];
    }
}

// 3-point interior Gauss rule on reference quadratic triangle (exact CalculiX C3D10 face rule).
// Weights are 1/6 * ||t_xi x t_eta||.
static constexpr double FS_TH_TRI3_XI[3]  = {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0};
static constexpr double FS_TH_TRI3_ETA[3] = {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0};
static constexpr double FS_TH_TRI3_W      = 1.0 / 6.0;

inline void th_tri6_gp3_table(double Ntri[18])
{
    for (int p = 0; p < 3; p++) {
        const double xi = FS_TH_TRI3_XI[p], eta = FS_TH_TRI3_ETA[p];
        const double z = 1.0 - xi - eta;
        double *N = Ntri + 6 * p;
        N[0] = z * (2.0 * z - 1.0);
        N[1] = xi * (2.0 * xi - 1.0);
        N[2] = eta * (2.0 * eta - 1.0);
        N[3] = 4.0 * z * xi;
        N[4] = 4.0 * xi * eta;
        N[5] = 4.0 * eta * z;
    }
}

// Symmetric 3x3 metric M = w * J^{-1} diag(k0,k1,k2) J^{-T} in reference coords (6 floats/doubles:
// M00, M01, M02, M11, M12, M22). Then for any scalar field T on the 10 nodes:
//   g_ref[k] = sum_a dN[3*a + k] * T[a]
//   q_ref[k] = sum_l M[k,l] * g_ref[l]
//   f_e[a]  += sum_k dN[3*a + k] * q_ref[k]
// Only 6 scalars per GP (24 per element) instead of 36 jinv + 4 wdet!
inline void th_tet10_gp_metric(const double *ji, double w, const double k[3], double M[6])
{
    // Row r of J^{-1} is (ji[3*r+0], ji[3*r+1], ji[3*r+2])
    const double wk0 = w * k[0], wk1 = w * k[1], wk2 = w * k[2];
    M[0] = wk0 * ji[0] * ji[0] + wk1 * ji[1] * ji[1] + wk2 * ji[2] * ji[2]; // 00
    M[1] = wk0 * ji[0] * ji[3] + wk1 * ji[1] * ji[4] + wk2 * ji[2] * ji[5]; // 01
    M[2] = wk0 * ji[0] * ji[6] + wk1 * ji[1] * ji[7] + wk2 * ji[2] * ji[8]; // 02
    M[3] = wk0 * ji[3] * ji[3] + wk1 * ji[4] * ji[4] + wk2 * ji[5] * ji[5]; // 11
    M[4] = wk0 * ji[3] * ji[6] + wk1 * ji[4] * ji[7] + wk2 * ji[5] * ji[8]; // 12
    M[5] = wk0 * ji[6] * ji[6] + wk1 * ji[7] * ji[7] + wk2 * ji[8] * ji[8]; // 22
}

// Element diagonal of conductance + capacitance from packed M4[24] and C4[4].
inline void th_tet10_diag_packed(const double *N4, const double *dN4,
                                 const double M4[24], const double C4[4],
                                 double de[10])
{
    for (int a = 0; a < 10; a++) de[a] = 0.0;
    for (int g = 0; g < 4; g++) {
        const double *dN = dN4 + 30 * g;
        const double *N = N4 + 10 * g;
        const double *M = M4 + 6 * g;
        const double cw = C4[g];
        for (int a = 0; a < 10; a++) {
            const double r0 = dN[3 * a + 0], r1 = dN[3 * a + 1], r2 = dN[3 * a + 2];
            const double kd = r0 * (M[0] * r0 + M[1] * r1 + M[2] * r2)
                            + r1 * (M[1] * r0 + M[3] * r1 + M[4] * r2)
                            + r2 * (M[2] * r0 + M[4] * r1 + M[5] * r2);
            de[a] += kd + cw * N[a] * N[a];
        }
    }
}

// Coarse conductance and capacitance of an element with ten free nodes, from the metric summed over its four points.
inline void free_coarse_u10(double m00, double m01, double m02, double m11, double m12, double m22, const double C[4],
                            double kc10[10], double mc10[10])
{
    const double k01 = -(m00 + m01 + m02);
    const double k02 = -(m01 + m11 + m12);
    const double k03 = -(m02 + m12 + m22);
    kc10[0] = -(k01 + k02 + k03);
    kc10[1] = k01; kc10[2] = k02; kc10[3] = k03;
    kc10[4] = m00; kc10[5] = m01; kc10[6] = m02;
    kc10[7] = m11; kc10[8] = m12;
    kc10[9] = m22;

    const double c0 = C[0], c1 = C[1], c2 = C[2], c3 = C[3];
    const double csum = c0 + c1 + c2 + c3;
    if (csum == 0.0) {
        for (int i = 0; i < 10; i++) mc10[i] = 0.0;
    } else {
        static constexpr double GB2 = FS_TH_GB * FS_TH_GB;
        static constexpr double D_DIAG = FS_TH_GA * FS_TH_GA - GB2;
        static constexpr double D_OFF = FS_TH_GA * FS_TH_GB - GB2;
        const double base = csum * GB2;
        mc10[0] = base + c0 * D_DIAG;
        mc10[1] = base + (c0 + c1) * D_OFF;
        mc10[2] = base + (c0 + c2) * D_OFF;
        mc10[3] = base + (c0 + c3) * D_OFF;
        mc10[4] = base + c1 * D_DIAG;
        mc10[5] = base + (c1 + c2) * D_OFF;
        mc10[6] = base + (c1 + c3) * D_OFF;
        mc10[7] = base + c2 * D_DIAG;
        mc10[8] = base + (c2 + c3) * D_OFF;
        mc10[9] = base + c3 * D_DIAG;
    }
}

// Coarse 4x4 Galerkin conductance & capacitance matrices (P_e^T K_e P_e, P_e^T C_e P_e)
// where masked prolongation P_e (10 x 4) satisfies:
//   corner a in 0..3: row a = (free[a] ? e_a : 0)
//   midside 4+m (edge i,j): row 4+m = (free[4+m] ? 0.5*(e_i + e_j) : 0)
// When all 10 nodes are free (95%+ of elements), P_e reproduces linear functions exactly so
// dN_coarse = dN_lin (constant over tet) and N_coarse = L (barycentric coords): exact closed form!
// Returns the 10 upper-triangle entries in row-major order: (0,0),(0,1),(0,2),(0,3),(1,1),(1,2),(1,3),(2,2),(2,3),(3,3).
inline void th_tet10_coarse_ke_ce_u10(const double *N4, const double *dN4,
                                      const double M4[24], const double C4[4],
                                      const char free10[10],
                                      double kc10[10], double mc10[10])
{
    if (free10[0] && free10[1] && free10[2] && free10[3] && free10[4] &&
        free10[5] && free10[6] && free10[7] && free10[8] && free10[9]) {
        const double m00 = M4[0] + M4[6]  + M4[12] + M4[18];
        const double m01 = M4[1] + M4[7]  + M4[13] + M4[19];
        const double m02 = M4[2] + M4[8]  + M4[14] + M4[20];
        const double m11 = M4[3] + M4[9]  + M4[15] + M4[21];
        const double m12 = M4[4] + M4[10] + M4[16] + M4[22];
        const double m22 = M4[5] + M4[11] + M4[17] + M4[23];
        free_coarse_u10(m00, m01, m02, m11, m12, m22, C4, kc10, mc10);
        return;
    }

    for (int i = 0; i < 10; i++) { kc10[i] = 0.0; mc10[i] = 0.0; }
    for (int g = 0; g < 4; g++) {
        const double *dN = dN4 + 30 * g;
        const double *N = N4 + 10 * g;
        const double *M = M4 + 6 * g;
        double dNc[12] = {0.0};
        double Nc[4] = {0.0};
        for (int a = 0; a < 4; a++) {
            if (!free10[a]) continue;
            dNc[3 * a + 0] += dN[3 * a + 0];
            dNc[3 * a + 1] += dN[3 * a + 1];
            dNc[3 * a + 2] += dN[3 * a + 2];
            Nc[a] += N[a];
        }
        for (int m = 0; m < 6; m++) {
            if (!free10[4 + m]) continue;
            const int i = FS_TH_EDGE_I[m], j = FS_TH_EDGE_J[m];
            const double r0 = 0.5 * dN[3 * (4 + m) + 0];
            const double r1 = 0.5 * dN[3 * (4 + m) + 1];
            const double r2 = 0.5 * dN[3 * (4 + m) + 2];
            const double nv = 0.5 * N[4 + m];
            dNc[3 * i + 0] += r0; dNc[3 * i + 1] += r1; dNc[3 * i + 2] += r2; Nc[i] += nv;
            dNc[3 * j + 0] += r0; dNc[3 * j + 1] += r1; dNc[3 * j + 2] += r2; Nc[j] += nv;
        }
        const double cw = C4[g];
        int idx = 0;
        for (int a = 0; a < 4; a++) {
            const double r0 = dNc[3 * a + 0], r1 = dNc[3 * a + 1], r2 = dNc[3 * a + 2];
            const double q0 = M[0] * r0 + M[1] * r1 + M[2] * r2;
            const double q1 = M[1] * r0 + M[3] * r1 + M[4] * r2;
            const double q2 = M[2] * r0 + M[4] * r1 + M[5] * r2;
            const double na = Nc[a];
            for (int b = a; b < 4; b++) {
                kc10[idx] += q0 * dNc[3 * b + 0] + q1 * dNc[3 * b + 1] + q2 * dNc[3 * b + 2];
                mc10[idx] += cw * na * Nc[b];
                idx++;
            }
        }
    }
}

// Precomputed reference diagonal tables for fast element diagonal assembly.
struct ThDiagTables {
    double D6[240];     // [4][10][6]: {d0^2, 2*d0*d1, 2*d0*d2, d1^2, 2*d1*d2, d2^2}
    double N2[40];      // [4][10]: N_a(g)^2
};

inline void th_tet10_diag_tables(const double N4[40], const double dN4[120], ThDiagTables &dt)
{
    for (int g = 0; g < 4; g++) {
        const double *dN = dN4 + 30 * g;
        const double *Ng = N4 + 10 * g;
        for (int a = 0; a < 10; a++) {
            const double r0 = dN[3 * a + 0], r1 = dN[3 * a + 1], r2 = dN[3 * a + 2];
            double *dst = dt.D6 + 60 * g + 6 * a;
            dst[0] = r0 * r0;
            dst[1] = 2.0 * r0 * r1;
            dst[2] = 2.0 * r0 * r2;
            dst[3] = r1 * r1;
            dst[4] = 2.0 * r1 * r2;
            dst[5] = r2 * r2;
            dt.N2[10 * g + a] = Ng[a] * Ng[a];
        }
    }
}

inline void th_tet10_diag_fast(const ThDiagTables &dt, const double M4[24], const double C4[4], double de[10])
{
    for (int a = 0; a < 10; a++) de[a] = 0.0;
    for (int g = 0; g < 4; g++) {
        const double *M = M4 + 6 * g;
        const double m0 = M[0], m1 = M[1], m2 = M[2], m3 = M[3], m4 = M[4], m5 = M[5];
        const double cw = C4[g];
        const double *dg = dt.D6 + 60 * g;
        const double *ng = dt.N2 + 10 * g;
        for (int a = 0; a < 10; a++) {
            const double *c = dg + 6 * a;
            de[a] += c[0] * m0 + c[1] * m1 + c[2] * m2 + c[3] * m3 + c[4] * m4 + c[5] * m5 + cw * ng[a];
        }
    }
}

// Factored C3D10 scalar/SIMD element apply (zero N4/dN4 table loads, exact to machine precision).
// Works for V = double (Real=double), fs_th_v4 (Real=double), fs_th_v8f (Real=float).
// Layout:
//   MODE == 1 (AFF):     M[0..5] (6 vectors), K=nullptr, C[0] (1 vector, scaled by cap_scale), S ignored
//   MODE == 2 (ISO_AFF): M[0..5]=G_iso (6 vectors), K[0..3] (1 per GP), C[0..3] (1 per GP, scaled by cap_scale), S[0..11] (3 per GP if HAS_S)
//   MODE == 0 (GEN):     M[0..23] (6 vectors per GP), K=nullptr, C[0..3] (1 per GP, scaled by cap_scale), S[0..11] (3 per GP if HAS_S)
//   DIFF_CAP=true: capacitance uses (Te - Tpe) instead of Te (for linear transient eval_residual).
//   PRECOMP_CAP=true: C[0..3] holds precomputed GP capacitance loads cap_v[0..3] directly (for nonlinear residual).
template <class T, class Real, int MODE, bool HAS_CAP, bool HAS_S, bool CLAMP_C, bool DIFF_CAP, bool PRECOMP_CAP = false>
FS_TH_FORCE_INLINE void th_tet10_apply_vec(const th_mem<T> * __restrict__ M, const th_mem<T> * __restrict__ K,
                                           const th_mem<T> * __restrict__ C, const th_mem<T> * __restrict__ S,
                                           Real cap_scale, const th_mem<T> Te[10], const th_mem<T> * __restrict__ Tpe, th_mem<T> fe[10])
{
    using V = th_mem<T>;
    constexpr Real GA   = (Real)0.5854101966249685;
    constexpr Real GB   = (Real)0.1381966011250105;
    constexpr Real GB4  = (Real)4.0 * GB;
    constexpr Real CB4  = GB4 - (Real)1.0;
    constexpr Real S4   = (Real)4.0 * (GA - GB);
    constexpr Real NCA  = GA * ((Real)2.0 * GA - (Real)1.0);
    constexpr Real NCB  = GB * ((Real)2.0 * GB - (Real)1.0);
    constexpr Real NMA  = (Real)4.0 * GA * GB;
    constexpr Real NMB  = (Real)4.0 * GB * GB;
    constexpr Real H_NMB = (Real)0.5 * NMB;
    constexpr Real DN_C = NCA - NCB;
    constexpr Real DN_M = NMA - NMB;

    const V u0 = Te[0], u1 = Te[1], u2 = Te[2], u3 = Te[3];
    const V u4 = Te[4], u5 = Te[5], u6 = Te[6], u7 = Te[7], u8 = Te[8], u9 = Te[9];

    const V s0 = u4 + u6 + u7;
    const V s1 = u4 + u5 + u8;
    const V s2 = u5 + u6 + u9;
    const V s3 = u7 + u8 + u9;

    V xg[4];
    V cap_v[4];
    if constexpr ((HAS_CAP && !PRECOMP_CAP) || HAS_S) {
        const V tb = NCB * ((u0 + u1) + (u2 + u3)) + H_NMB * ((s0 + s1) + (s2 + s3));
        const V tg0 = tb + DN_C * u0 + DN_M * s0;
        const V tg1 = tb + DN_C * u1 + DN_M * s1;
        const V tg2 = tb + DN_C * u2 + DN_M * s2;
        const V tg3 = tb + DN_C * u3 + DN_M * s3;
        if constexpr (HAS_S) {
            xg[0] = tg0; xg[1] = tg1; xg[2] = tg2; xg[3] = tg3;
        }
        if constexpr (HAS_CAP && !PRECOMP_CAP) {
            V tv0 = tg0, tv1 = tg1, tv2 = tg2, tv3 = tg3;
            if constexpr (DIFF_CAP) {
                tv0 -= Tpe[0]; tv1 -= Tpe[1]; tv2 -= Tpe[2]; tv3 -= Tpe[3];
            }
            if constexpr (MODE == 1) {
                V cw = cap_scale * C[0];
                if constexpr (CLAMP_C) cw = th_vmax0(cw);
                cap_v[0] = cw * tv0; cap_v[1] = cw * tv1; cap_v[2] = cw * tv2; cap_v[3] = cw * tv3;
            } else {
                V c0 = cap_scale * C[0], c1 = cap_scale * C[1], c2 = cap_scale * C[2], c3 = cap_scale * C[3];
                if constexpr (CLAMP_C) {
                    c0 = th_vmax0(c0); c1 = th_vmax0(c1); c2 = th_vmax0(c2); c3 = th_vmax0(c3);
                }
                cap_v[0] = c0 * tv0; cap_v[1] = c1 * tv1; cap_v[2] = c2 * tv2; cap_v[3] = c3 * tv3;
            }
        }
    }

    const V b0  = CB4 * u0 + GB4 * s0;
    const V rb0 = (CB4 * u1 + GB4 * s1) - b0;
    const V rb1 = (CB4 * u2 + GB4 * s2) - b0;
    const V rb2 = (CB4 * u3 + GB4 * s3) - b0;

    auto do_gp = [&](int g, const V &ua, const V &ub, const V &uc, const V &ud,
                     V &p0_o, V &q0_o, V &q1_o, V &q2_o) {
        const V * __restrict__ Mg = (MODE == 0) ? (M + 6 * g) : M;
        const V r0 = rb0 + S4 * (ub - ua);
        const V r1 = rb1 + S4 * (uc - ua);
        const V r2 = rb2 + S4 * (ud - ua);
        V q0 = Mg[0] * r0 + Mg[1] * r1 + Mg[2] * r2;
        V q1 = Mg[1] * r0 + Mg[3] * r1 + Mg[4] * r2;
        V q2 = Mg[2] * r0 + Mg[4] * r1 + Mg[5] * r2;
        if constexpr (MODE == 2) {
            const V kg = K[g];
            q0 = kg * q0;
            q1 = kg * q1;
            q2 = kg * q2;
        }
        if constexpr (HAS_S) {
            const V * __restrict__ Sg = S + 3 * g;
            const V xgg = xg[g];
            q0 += Sg[0] * xgg;
            q1 += Sg[1] * xgg;
            q2 += Sg[2] * xgg;
        }
        q0_o = q0; q1_o = q1; q2_o = q2;
        p0_o = -(q0 + q1 + q2);
    };

    V p0, q0, q1, q2;
    V ps1, ps2, ps3;
    // g = 0: (0, 4, 6, 7)
    do_gp(0, u0, u4, u6, u7, p0, q0, q1, q2);
    fe[0] = p0; fe[4] = q0; fe[6] = q1; fe[7] = q2;
    ps1 = q0; ps2 = q1; ps3 = q2;
    // g = 1: (4, 1, 5, 8)
    do_gp(1, u4, u1, u5, u8, p0, q0, q1, q2);
    fe[4] += p0; fe[1] = q0; fe[5] = q1; fe[8] = q2;
    ps1 += q0; ps2 += q1; ps3 += q2;
    // g = 2: (6, 5, 2, 9)
    do_gp(2, u6, u5, u2, u9, p0, q0, q1, q2);
    fe[6] += p0; fe[5] += q0; fe[2] = q1; fe[9] = q2;
    ps1 += q0; ps2 += q1; ps3 += q2;
    // g = 3: (7, 8, 9, 3)
    do_gp(3, u7, u8, u9, u3, p0, q0, q1, q2);
    fe[7] += p0; fe[8] += q0; fe[9] += q1; fe[3] = q2;
    ps1 += q0; ps2 += q1; ps3 += q2;

    const V ps0 = -(ps1 + ps2 + ps3);
    fe[0] = S4 * fe[0] + CB4 * ps0;
    fe[1] = S4 * fe[1] + CB4 * ps1;
    fe[2] = S4 * fe[2] + CB4 * ps2;
    fe[3] = S4 * fe[3] + CB4 * ps3;
    const V t01 = GB4 * (ps0 + ps1), t12 = GB4 * (ps1 + ps2), t20 = GB4 * (ps2 + ps0);
    fe[4] = S4 * fe[4] + t01; fe[9] = S4 * fe[9] - t01;
    fe[5] = S4 * fe[5] + t12; fe[7] = S4 * fe[7] - t12;
    fe[6] = S4 * fe[6] + t20; fe[8] = S4 * fe[8] - t20;

    if constexpr (HAS_CAP) {
        V v0, v1, v2, v3;
        if constexpr (PRECOMP_CAP) {
            v0 = C[0]; v1 = C[1]; v2 = C[2]; v3 = C[3];
        } else {
            v0 = cap_v[0]; v1 = cap_v[1]; v2 = cap_v[2]; v3 = cap_v[3];
        }
        const V vsum = (v0 + v1) + (v2 + v3);
        const V vc   = NCB * vsum;
        fe[0] += vc + DN_C * v0;
        fe[1] += vc + DN_C * v1;
        fe[2] += vc + DN_C * v2;
        fe[3] += vc + DN_C * v3;
        const V vm  = NMB * vsum;
        const V vmA = NMA * vsum;
        const V d01 = DN_M * (v0 + v1), d12 = DN_M * (v1 + v2), d20 = DN_M * (v2 + v0);
        fe[4] += vm + d01; fe[9] += vmA - d01;
        fe[5] += vm + d12; fe[7] += vmA - d12;
        fe[6] += vm + d20; fe[8] += vmA - d20;
    }
}

// Factored scalar/SIMD GP evaluation for nonlinear eval_residual & update_tangent (zero N4/dN4 loads).
template <class T, class Real>
FS_TH_FORCE_INLINE void th_tet10_eval_gp_T_vec(const th_mem<T> Te[10], th_mem<T> Tg[4])
{
    using V = th_mem<T>;
    constexpr Real GA   = (Real)0.5854101966249685;
    constexpr Real GB   = (Real)0.1381966011250105;
    constexpr Real NCA  = GA * ((Real)2.0 * GA - (Real)1.0);
    constexpr Real NCB  = GB * ((Real)2.0 * GB - (Real)1.0);
    constexpr Real NMA  = (Real)4.0 * GA * GB;
    constexpr Real NMB  = (Real)4.0 * GB * GB;
    constexpr Real DN_C = NCA - NCB;
    constexpr Real DN_M = NMA - NMB;
    const V u0 = Te[0], u1 = Te[1], u2 = Te[2], u3 = Te[3];
    const V u4 = Te[4], u5 = Te[5], u6 = Te[6], u7 = Te[7], u8 = Te[8], u9 = Te[9];
    const V tb = NCB * ((u0 + u1) + (u2 + u3)) + NMB * (((u4 + u5) + (u6 + u7)) + (u8 + u9));
    Tg[0] = tb + DN_C * u0 + DN_M * (u4 + u6 + u7);
    Tg[1] = tb + DN_C * u1 + DN_M * (u4 + u5 + u8);
    Tg[2] = tb + DN_C * u2 + DN_M * (u5 + u6 + u9);
    Tg[3] = tb + DN_C * u3 + DN_M * (u7 + u8 + u9);
}

template <class T, class Real>
FS_TH_FORCE_INLINE void th_tet10_eval_gp_vals_vec(const th_mem<T> Te[10], th_mem<T> Tg[4], th_mem<T> gr[12])
{
    using V = th_mem<T>;
    constexpr Real GA   = (Real)0.5854101966249685;
    constexpr Real GB   = (Real)0.1381966011250105;
    constexpr Real GB4  = (Real)4.0 * GB;
    constexpr Real CB4  = GB4 - (Real)1.0;
    constexpr Real S4   = (Real)4.0 * (GA - GB);
    th_tet10_eval_gp_T_vec<V, Real>(Te, Tg);
    const V u0 = Te[0], u1 = Te[1], u2 = Te[2], u3 = Te[3];
    const V u4 = Te[4], u5 = Te[5], u6 = Te[6], u7 = Te[7], u8 = Te[8], u9 = Te[9];
    const V b0  = CB4 * u0 + GB4 * (u4 + u6 + u7);
    const V rb0 = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0;
    const V rb1 = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0;
    const V rb2 = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0;
    gr[0]  = rb0 + S4 * (u4 - u0); gr[1]  = rb1 + S4 * (u6 - u0); gr[2]  = rb2 + S4 * (u7 - u0);
    gr[3]  = rb0 + S4 * (u1 - u4); gr[4]  = rb1 + S4 * (u5 - u4); gr[5]  = rb2 + S4 * (u8 - u4);
    gr[6]  = rb0 + S4 * (u5 - u6); gr[7]  = rb1 + S4 * (u2 - u6); gr[8]  = rb2 + S4 * (u9 - u6);
    gr[9]  = rb0 + S4 * (u8 - u7); gr[10] = rb1 + S4 * (u9 - u7); gr[11] = rb2 + S4 * (u3 - u7);
}

template <class T, class Real, bool HAS_CAP>
FS_TH_FORCE_INLINE void th_tet10_push_gp_vals_vec(const th_mem<T> q[12], const th_mem<T> cap_v[4], th_mem<T> fe[10])
{
    using V = th_mem<T>;
    constexpr Real GA   = (Real)0.5854101966249685;
    constexpr Real GB   = (Real)0.1381966011250105;
    constexpr Real GB4  = (Real)4.0 * GB;
    constexpr Real CB4  = GB4 - (Real)1.0;
    constexpr Real S4   = (Real)4.0 * (GA - GB);
    const V q00 = q[0], q01 = q[1], q02 = q[2], p00 = -(q00 + q01 + q02);
    const V q10 = q[3], q11 = q[4], q12 = q[5], p10 = -(q10 + q11 + q12);
    const V q20 = q[6], q21 = q[7], q22 = q[8], p20 = -(q20 + q21 + q22);
    const V q30 = q[9], q31 = q[10], q32 = q[11], p30 = -(q30 + q31 + q32);

    const V ps1 = q00 + q10 + q20 + q30;
    const V ps2 = q01 + q11 + q21 + q31;
    const V ps3 = q02 + q12 + q22 + q32;
    const V ps0 = -(ps1 + ps2 + ps3);
    fe[0] = S4 * p00 + CB4 * ps0;
    fe[1] = S4 * q10 + CB4 * ps1;
    fe[2] = S4 * q21 + CB4 * ps2;
    fe[3] = S4 * q32 + CB4 * ps3;
    const V t01 = GB4 * (ps0 + ps1), t12 = GB4 * (ps1 + ps2), t20 = GB4 * (ps2 + ps0);
    fe[4] = S4 * (q00 + p10) + t01;
    fe[5] = S4 * (q11 + q20) + t12;
    fe[6] = S4 * (q01 + p20) + t20;
    fe[7] = S4 * (q02 + p30) - t12;
    fe[8] = S4 * (q12 + q30) - t20;
    fe[9] = S4 * (q22 + q31) - t01;

    if constexpr (HAS_CAP) {
        constexpr Real NCA  = GA * ((Real)2.0 * GA - (Real)1.0);
        constexpr Real NCB  = GB * ((Real)2.0 * GB - (Real)1.0);
        constexpr Real NMA  = (Real)4.0 * GA * GB;
        constexpr Real NMB  = (Real)4.0 * GB * GB;
        constexpr Real DN_C = NCA - NCB;
        constexpr Real DN_M = NMA - NMB;
        const V v0 = cap_v[0], v1 = cap_v[1], v2 = cap_v[2], v3 = cap_v[3];
        const V vsum = (v0 + v1) + (v2 + v3);
        const V vc   = NCB * vsum;
        fe[0] += vc + DN_C * v0;
        fe[1] += vc + DN_C * v1;
        fe[2] += vc + DN_C * v2;
        fe[3] += vc + DN_C * v3;
        const V vm  = NMB * vsum;
        const V vmA = NMA * vsum;
        const V d01 = DN_M * (v0 + v1), d12 = DN_M * (v1 + v2), d20 = DN_M * (v2 + v0);
        fe[4] += vm + d01; fe[9] += vmA - d01;
        fe[5] += vm + d12; fe[7] += vmA - d12;
        fe[6] += vm + d20; fe[8] += vmA - d20;
    }
}

// Factored exact C3D10 diagonal for affine isotropic (M_g = K[g] * G_iso) elements in scalar/SIMD (zero table loads).
template <class T, class Real>
FS_TH_FORCE_INLINE void th_tet10_diag_iso_aff_vec(const th_mem<T> G[6], const th_mem<T> K[4], th_mem<T> de[10])
{
    using V = th_mem<T>;
    constexpr Real GA   = (Real)0.5854101966249685;
    constexpr Real GB   = (Real)0.1381966011250105;
    constexpr Real CA   = (Real)4.0 * GA - (Real)1.0;
    constexpr Real CB   = (Real)4.0 * GB - (Real)1.0;
    constexpr Real CA2  = CA * CA;
    constexpr Real CB2  = CB * CB;
    constexpr Real DC_K = CA2 - CB2;
    constexpr Real MGB2 = (Real)16.0 * GB * GB;
    constexpr Real DM_D = (Real)16.0 * (GA * GA - GB * GB);
    constexpr Real DM_X = (Real)32.0 * (GA * GB - GB * GB);

    const V g00 = G[0], g01 = G[1], g02 = G[2], g11 = G[3], g12 = G[4], g22 = G[5];
    const V q01 = -(g00 + g01 + g02);
    const V q02 = -(g01 + g11 + g12);
    const V q03 = -(g02 + g12 + g22);
    const V q00 = -(q01 + q02 + q03);

    const V k0 = K[0], k1 = K[1], k2 = K[2], k3 = K[3];
    const V ksum = (k0 + k1) + (k2 + k3);
    const V cb_s = CB2 * ksum;
    de[0] = (cb_s + DC_K * k0) * q00;
    de[1] = (cb_s + DC_K * k1) * g00;
    de[2] = (cb_s + DC_K * k2) * g11;
    de[3] = (cb_s + DC_K * k3) * g22;

    const V bm  = MGB2 * ksum;
    const V bm2 = bm + bm;
    const V w0 = bm + DM_D * k0;
    const V w1 = bm + DM_D * k1;
    const V w2 = bm + DM_D * k2;
    const V w3 = bm + DM_D * k3;
    de[4] = w1 * q00 + w0 * g00 + (bm2 + DM_X * (k0 + k1)) * q01;
    de[5] = w2 * g00 + w1 * g11 + (bm2 + DM_X * (k1 + k2)) * g01;
    de[6] = w0 * g11 + w2 * q00 + (bm2 + DM_X * (k2 + k0)) * q02;
    de[7] = w3 * q00 + w0 * g22 + (bm2 + DM_X * (k0 + k3)) * q03;
    de[8] = w3 * g00 + w1 * g22 + (bm2 + DM_X * (k1 + k3)) * g02;
    de[9] = w3 * g11 + w2 * g22 + (bm2 + DM_X * (k2 + k3)) * g12;

}

// Factored exact C3D10 capacitance-only diagonal for 4-GP Cpos[0..3] (unscaled by 1/dt).
template <class T, class Real>
FS_TH_FORCE_INLINE void th_tet10_diag_cap_vec(const th_mem<T> Cpos[4], th_mem<T> dc[10])
{
    using V = th_mem<T>;
    constexpr Real GA   = (Real)0.5854101966249685;
    constexpr Real GB   = (Real)0.1381966011250105;
    constexpr Real NCA  = GA * ((Real)2.0 * GA - (Real)1.0);
    constexpr Real NCB  = GB * ((Real)2.0 * GB - (Real)1.0);
    constexpr Real NMA  = (Real)4.0 * GA * GB;
    constexpr Real NMB  = (Real)4.0 * GB * GB;
    constexpr Real NCA2 = NCA * NCA;
    constexpr Real NCB2 = NCB * NCB;
    constexpr Real NMA2 = NMA * NMA;
    constexpr Real NMB2 = NMB * NMB;
    constexpr Real DNC2 = NCA2 - NCB2;
    constexpr Real DNM2 = NMA2 - NMB2;
    const V c0 = Cpos[0], c1 = Cpos[1], c2 = Cpos[2], c3 = Cpos[3];
    const V csum = (c0 + c1) + (c2 + c3);
    const V cc = NCB2 * csum;
    dc[0] = cc + DNC2 * c0;
    dc[1] = cc + DNC2 * c1;
    dc[2] = cc + DNC2 * c2;
    dc[3] = cc + DNC2 * c3;
    const V cm  = NMB2 * csum;
    const V cmA = NMA2 * csum;
    const V d01 = DNM2 * (c0 + c1);
    const V d12 = DNM2 * (c1 + c2);
    const V d20 = DNM2 * (c2 + c0);
    dc[4] = cm + d01; dc[9] = cmA - d01;
    dc[5] = cm + d12; dc[7] = cmA - d12;
    dc[6] = cm + d20; dc[8] = cmA - d20;
}

// Factored exact C3D10 diagonal for static affine (constant M[6]) elements in scalar/SIMD.
template <class T, class Real>
FS_TH_FORCE_INLINE void th_tet10_diag_aff_vec(const th_mem<T> M[6], th_mem<T> de[10])
{
    using V = th_mem<T>;
    constexpr Real GA   = (Real)0.5854101966249685;
    constexpr Real GB   = (Real)0.1381966011250105;
    constexpr Real CA   = (Real)4.0 * GA - (Real)1.0;
    constexpr Real CB   = (Real)4.0 * GB - (Real)1.0;
    constexpr Real C_CK = CA * CA + (Real)3.0 * CB * CB;
    constexpr Real C_MD = (Real)16.0 * (GA * GA + (Real)3.0 * GB * GB);
    constexpr Real C_MX = (Real)32.0 * ((Real)2.0 * GA * GB + (Real)2.0 * GB * GB);

    const V g00 = M[0], g01 = M[1], g02 = M[2], g11 = M[3], g12 = M[4], g22 = M[5];
    const V q01 = -(g00 + g01 + g02);
    const V q02 = -(g01 + g11 + g12);
    const V q03 = -(g02 + g12 + g22);
    const V q00 = -(q01 + q02 + q03);

    de[0] = C_CK * q00;
    de[1] = C_CK * g00;
    de[2] = C_CK * g11;
    de[3] = C_CK * g22;
    de[4] = C_MD * (q00 + g00) + C_MX * q01;
    de[5] = C_MD * (g00 + g11) + C_MX * g01;
    de[6] = C_MD * (g11 + q00) + C_MX * q02;
    de[7] = C_MD * (q00 + g22) + C_MX * q03;
    de[8] = C_MD * (g00 + g22) + C_MX * g02;
    de[9] = C_MD * (g11 + g22) + C_MX * g12;

}

inline void th_tet10_eval_gp_T(const double Te[10], double Tg[4])
{
    th_tet10_eval_gp_T_vec<double, double>(Te, Tg);
}

inline void th_tet10_eval_gp_vals(const double Te[10], double Tg[4], double gr[12])
{
    th_tet10_eval_gp_vals_vec<double, double>(Te, Tg, gr);
}

inline void th_tet10_push_gp_vals(const double q[12], const double cap_v[4], bool has_cap, double fe[10])
{
    if (has_cap) th_tet10_push_gp_vals_vec<double, double, true>(q, cap_v, fe);
    else th_tet10_push_gp_vals_vec<double, double, false>(q, cap_v, fe);
}

} // namespace fs
#endif // FS_THERMAL_KERNEL_H
