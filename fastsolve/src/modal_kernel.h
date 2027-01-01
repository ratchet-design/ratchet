/* Element kernels for C3D10 modal analysis (exact CalculiX 4-GP consistent mass & stiffness).
 *
 * Builds on tet10_kernel.h (fs_v4, fs_v8f, FS_GA, FS_GB).
 * At 4 Gauss points g = 0..3 (L_g = FS_GA, L_{k!=g} = FS_GB):
 *   Corner shape functions:   N_c(g) = -0.1 + 0.2 * delta_{c,g}
 *   Mid-side shape functions: N_{4+m}(g) = NM1 + DM * (delta_{ei[m],g} + delta_{ej[m],g})
 *   where NM0 = (1 + sqrt(5))/10, NM1 = (3 - sqrt(5))/10, DM = NM0 - NM1 = (sqrt(5) - 1)/5.
 */
#ifndef FS_MODAL_KERNEL_H
#define FS_MODAL_KERNEL_H

#include "tet10_kernel.h"

#define FS_M_NM0   0.32360679774997896964
#define FS_M_NM1   0.07639320225002103036
#define FS_M_DM    0.24721359549995793928
#define FS_M_NM1_2 0.00583592135001261822
#define FS_M_DM2   0.09888543819998317571

#define FS_M_NM1F  0.0763932023f
#define FS_M_DMF   0.2472135955f

/* Scalar fe = M_e ue (exact 4-GP C3D10 consistent mass, fe overwritten). */
FS_INLINE void fs_tet10_mass_apply(const double *wdet, double rho, const double *ue, double *fe)
{
    const double rw0 = rho * wdet[0], rw1 = rho * wdet[1], rw2 = rho * wdet[2], rw3 = rho * wdet[3];
    int i;
    for (i = 0; i < 3; i++) {
        const double u0 = ue[0 + i],  u1 = ue[3 + i],  u2 = ue[6 + i],  u3 = ue[9 + i];
        const double u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i];
        const double u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i];
        const double b = -0.1 * (u0 + u1 + u2 + u3) + FS_M_NM1 * (u4 + u5 + u6 + u7 + u8 + u9);
        const double p0 = rw0 * (b + 0.2 * u0 + FS_M_DM * (u4 + u6 + u7));
        const double p1 = rw1 * (b + 0.2 * u1 + FS_M_DM * (u4 + u5 + u8));
        const double p2 = rw2 * (b + 0.2 * u2 + FS_M_DM * (u5 + u6 + u9));
        const double p3 = rw3 * (b + 0.2 * u3 + FS_M_DM * (u7 + u8 + u9));
        const double P = p0 + p1 + p2 + p3;
        const double cP = -0.1 * P, mP = FS_M_NM1 * P;
        fe[0 + i]  = cP + 0.2 * p0;
        fe[3 + i]  = cP + 0.2 * p1;
        fe[6 + i]  = cP + 0.2 * p2;
        fe[9 + i]  = cP + 0.2 * p3;
        fe[12 + i] = mP + FS_M_DM * (p0 + p1);
        fe[15 + i] = mP + FS_M_DM * (p1 + p2);
        fe[18 + i] = mP + FS_M_DM * (p2 + p0);
        fe[21 + i] = mP + FS_M_DM * (p0 + p3);
        fe[24 + i] = mP + FS_M_DM * (p1 + p3);
        fe[27 + i] = mP + FS_M_DM * (p2 + p3);
    }
}

/* Exact scalar diagonal of 4-GP C3D10 consistent mass: de[a] (same for x,y,z of node a, 10 values). */
FS_INLINE void fs_tet10_mass_diag10(const double *wdet, double rho, double *de10)
{
    const double w0 = wdet[0], w1 = wdet[1], w2 = wdet[2], w3 = wdet[3];
    const double W = w0 + w1 + w2 + w3;
    const double cd = 0.01 * rho * W;
    const double mb = FS_M_NM1_2 * W;
    de10[0] = cd; de10[1] = cd; de10[2] = cd; de10[3] = cd;
    de10[4] = rho * (mb + FS_M_DM2 * (w0 + w1));
    de10[5] = rho * (mb + FS_M_DM2 * (w1 + w2));
    de10[6] = rho * (mb + FS_M_DM2 * (w2 + w0));
    de10[7] = rho * (mb + FS_M_DM2 * (w0 + w3));
    de10[8] = rho * (mb + FS_M_DM2 * (w1 + w3));
    de10[9] = rho * (mb + FS_M_DM2 * (w2 + w3));
}

/* Exact 10x10 scalar mass matrix m10[10*a + b] (M_e = m10 kron I_3). */
FS_INLINE void fs_tet10_me10(const double *wdet, double rho, double *m10)
{
    const int ei[6] = {0, 1, 2, 0, 1, 2};
    const int ej[6] = {1, 2, 0, 3, 3, 3};
    double N[4][10];
    int g, a, b;
    for (g = 0; g < 4; g++) {
        for (a = 0; a < 4; a++) N[g][a] = (a == g) ? 0.1 : -0.1;
        for (a = 0; a < 6; a++) N[g][4 + a] = (ei[a] == g || ej[a] == g) ? FS_M_NM0 : FS_M_NM1;
    }
    for (a = 0; a < 100; a++) m10[a] = 0.0;
    for (g = 0; g < 4; g++) {
        const double rw = rho * wdet[g];
        for (a = 0; a < 10; a++) {
            const double ra = rw * N[g][a];
            for (b = 0; b < 10; b++) m10[10 * a + b] += ra * N[g][b];
        }
    }
}

/* Exact 30x30 consistent mass matrix me[30*(3*a+i) + 3*b+j]. */
FS_INLINE void fs_tet10_me(const double *wdet, double rho, double *me)
{
    double m10[100];
    int a, b, i;
    fs_tet10_me10(wdet, rho, m10);
    for (i = 0; i < 900; i++) me[i] = 0.0;
    for (a = 0; a < 10; a++)
        for (b = 0; b < 10; b++) {
            const double v = m10[10 * a + b];
            me[30 * (3 * a + 0) + 3 * b + 0] = v;
            me[30 * (3 * a + 1) + 3 * b + 1] = v;
            me[30 * (3 * a + 2) + 3 * b + 2] = v;
        }
}

/* Exact Galerkin tet4 coarse mass m4[4*a + b] = rho * sum_g wdet[g] * L_a(g) * L_b(g) (M_c_e = m4 kron I_3). */
FS_INLINE void fs_tet4_me4(const double *wdet, double rho, double *m4)
{
    int g, a, b;
    for (a = 0; a < 16; a++) m4[a] = 0.0;
    for (g = 0; g < 4; g++) {
        const double rw = rho * wdet[g];
        for (a = 0; a < 4; a++) {
            const double la = (a == g) ? FS_GA : FS_GB;
            const double ra = rw * la;
            for (b = 0; b < 4; b++) {
                const double lb = (b == g) ? FS_GA : FS_GB;
                m4[4 * a + b] += ra * lb;
            }
        }
    }
}

#ifdef FS_HAVE_BATCH4

/* 4-wide FP64 C3D10 consistent mass apply: STEP=0 affine (rhow[0]), STEP=1 curved (rhow[0..3]). */
#define FS_TET10_MASS_B4_BODY(STEP) do { \
    const fs_v4 rw0 = rhow[0]; \
    const fs_v4 rw1 = (STEP) ? rhow[1] : rw0; \
    const fs_v4 rw2 = (STEP) ? rhow[2] : rw0; \
    const fs_v4 rw3 = (STEP) ? rhow[3] : rw0; \
    int i; \
    for (i = 0; i < 3; i++) { \
        const fs_v4 u0 = ue[0 + i],  u1 = ue[3 + i],  u2 = ue[6 + i],  u3 = ue[9 + i]; \
        const fs_v4 u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i]; \
        const fs_v4 u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const fs_v4 b = (-0.1) * (u0 + u1 + u2 + u3) + FS_M_NM1 * (u4 + u5 + u6 + u7 + u8 + u9); \
        const fs_v4 p0 = rw0 * (b + 0.2 * u0 + FS_M_DM * (u4 + u6 + u7)); \
        const fs_v4 p1 = rw1 * (b + 0.2 * u1 + FS_M_DM * (u4 + u5 + u8)); \
        const fs_v4 p2 = rw2 * (b + 0.2 * u2 + FS_M_DM * (u5 + u6 + u9)); \
        const fs_v4 p3 = rw3 * (b + 0.2 * u3 + FS_M_DM * (u7 + u8 + u9)); \
        const fs_v4 P = p0 + p1 + p2 + p3; \
        const fs_v4 cP = (-0.1) * P, mP = FS_M_NM1 * P; \
        fe[0 + i]  = cP + 0.2 * p0; \
        fe[3 + i]  = cP + 0.2 * p1; \
        fe[6 + i]  = cP + 0.2 * p2; \
        fe[9 + i]  = cP + 0.2 * p3; \
        fe[12 + i] = mP + FS_M_DM * (p0 + p1); \
        fe[15 + i] = mP + FS_M_DM * (p1 + p2); \
        fe[18 + i] = mP + FS_M_DM * (p2 + p0); \
        fe[21 + i] = mP + FS_M_DM * (p0 + p3); \
        fe[24 + i] = mP + FS_M_DM * (p1 + p3); \
        fe[27 + i] = mP + FS_M_DM * (p2 + p3); \
    } \
} while (0)

FS_INLINE void fs_tet10_mass_apply_b4_aff(const fs_v4 *rhow, const fs_v4 *ue, fs_v4 *fe) { FS_TET10_MASS_B4_BODY(0); }
FS_INLINE void fs_tet10_mass_apply_b4_curv(const fs_v4 *rhow, const fs_v4 *ue, fs_v4 *fe) { FS_TET10_MASS_B4_BODY(1); }

/* 4-wide FP64 C3D10 stiffness apply with pre-multiplied per-lane lw = lam*wdet, mw = mu*wdet (multi-material safe). */
FS_INLINE void fs_tet10_k_b4_pre_aff(const fs_v4 *jinv, const fs_v4 *lw_in, const fs_v4 *mw_in, const fs_v4 *ue, fs_v4 *fe) { FS_TET10_VEC_BODY(fs_v4, double, 0, lw_in[g], mw_in[g]); }
FS_INLINE void fs_tet10_k_b4_pre_curv(const fs_v4 *jinv, const fs_v4 *lw_in, const fs_v4 *mw_in, const fs_v4 *ue, fs_v4 *fe) { FS_TET10_VEC_BODY(fs_v4, double, 1, lw_in[g], mw_in[g]); }

/* 8-wide FP32 C3D10 stiffness + optional sigma*mass apply (for p-MG smoother). The macro adds the mass part to fe. */
#define FS_TET10_M_B8F_ADD(STEP) do { \
    int i; \
    const fs_v8f rw0 = srhow_in[0]; \
    const fs_v8f rw1 = (STEP) ? srhow_in[1] : rw0; \
    const fs_v8f rw2 = (STEP) ? srhow_in[2] : rw0; \
    const fs_v8f rw3 = (STEP) ? srhow_in[3] : rw0; \
    for (i = 0; i < 3; i++) { \
        const fs_v8f u0 = ue[0 + i],  u1 = ue[3 + i],  u2 = ue[6 + i],  u3 = ue[9 + i]; \
        const fs_v8f u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i]; \
        const fs_v8f u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const fs_v8f b = (-0.1f) * (u0 + u1 + u2 + u3) + FS_M_NM1F * (u4 + u5 + u6 + u7 + u8 + u9); \
        const fs_v8f q0 = rw0 * (b + 0.2f * u0 + FS_M_DMF * (u4 + u6 + u7)); \
        const fs_v8f q1 = rw1 * (b + 0.2f * u1 + FS_M_DMF * (u4 + u5 + u8)); \
        const fs_v8f q2 = rw2 * (b + 0.2f * u2 + FS_M_DMF * (u5 + u6 + u9)); \
        const fs_v8f q3 = rw3 * (b + 0.2f * u3 + FS_M_DMF * (u7 + u8 + u9)); \
        const fs_v8f P = q0 + q1 + q2 + q3; \
        const fs_v8f cP = (-0.1f) * P, mP = FS_M_NM1F * P; \
        fe[0 + i]  += cP + 0.2f * q0; \
        fe[3 + i]  += cP + 0.2f * q1; \
        fe[6 + i]  += cP + 0.2f * q2; \
        fe[9 + i]  += cP + 0.2f * q3; \
        fe[12 + i] += mP + FS_M_DMF * (q0 + q1); \
        fe[15 + i] += mP + FS_M_DMF * (q1 + q2); \
        fe[18 + i] += mP + FS_M_DMF * (q2 + q0); \
        fe[21 + i] += mP + FS_M_DMF * (q0 + q3); \
        fe[24 + i] += mP + FS_M_DMF * (q1 + q3); \
        fe[27 + i] += mP + FS_M_DMF * (q2 + q3); \
    } \
} while (0)

FS_INLINE void fs_tet10_k_b8f_pre_aff(const fs_v8f *jinv, const fs_v8f *lw_in, const fs_v8f *mw_in, const fs_v8f *ue, fs_v8f *fe)
{ FS_TET10_VEC_BODY(fs_v8f, float, 0, lw_in[g], mw_in[g]); }
FS_INLINE void fs_tet10_k_b8f_pre_curv(const fs_v8f *jinv, const fs_v8f *lw_in, const fs_v8f *mw_in, const fs_v8f *ue, fs_v8f *fe)
{ FS_TET10_VEC_BODY(fs_v8f, float, 1, lw_in[g], mw_in[g]); }
FS_INLINE void fs_tet10_km_b8f_pre_aff(const fs_v8f *jinv, const fs_v8f *lw_in, const fs_v8f *mw_in, const fs_v8f *srhow_in, const fs_v8f *ue, fs_v8f *fe)
{ FS_TET10_VEC_BODY(fs_v8f, float, 0, lw_in[g], mw_in[g]); FS_TET10_M_B8F_ADD(0); }
FS_INLINE void fs_tet10_km_b8f_pre_curv(const fs_v8f *jinv, const fs_v8f *lw_in, const fs_v8f *mw_in, const fs_v8f *srhow_in, const fs_v8f *ue, fs_v8f *fe)
{ FS_TET10_VEC_BODY(fs_v8f, float, 1, lw_in[g], mw_in[g]); FS_TET10_M_B8F_ADD(1); }

#endif /* FS_HAVE_BATCH4 */

#endif /* FS_MODAL_KERNEL_H */
