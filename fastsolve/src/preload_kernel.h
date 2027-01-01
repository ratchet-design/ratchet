/* The stiffness of a C3D10 that already carries a load: total Lagrangian tangent at the displacement u_base, whose stress S is the
 * linear one of u_base (the state of a static step without large deflection). Method: K. J. Bathe, "Finite Element Procedures",
 * 2nd ed., 6.3 (total Lagrangian formulation) and R. D. Cook et al., "Concepts and Applications of Finite Element Analysis", 4th ed.,
 * 18.4 (stress stiffness, spin softening).
 *
 *   P(h) = F dS + h S,  F = I + A,  A = grad u_base,  dS = C : sym(F' h),  K_T = sum of G' P(G u)
 *   D = K_T - K_0:  P_D(h) = C : sym(A' h) + A dS + h S
 *
 * Order of the six stresses: xx yy zz xy yz zx. Tensors are row major: A[3 i + k] = d u_i / d x_k. */
#ifndef FS_PRELOAD_KERNEL_H
#define FS_PRELOAD_KERNEL_H

#include "modal_kernel.h"

/* P_D(h) of one point */
FS_INLINE void fs_pre_pk1(const double *A, const double *S, double lam, double mu, const double *h, double *P)
{
    double B[9], d[6], e[6], tb, th;
    int i, j, k;
    for (j = 0; j < 3; j++)
        for (k = 0; k < 3; k++) B[3 * j + k] = A[j] * h[k] + A[3 + j] * h[3 + k] + A[6 + j] * h[6 + k];
    tb = lam * (B[0] + B[4] + B[8]);
    th = lam * (h[0] + h[4] + h[8]);
    e[0] = tb + 2.0 * mu * B[0]; e[1] = tb + 2.0 * mu * B[4]; e[2] = tb + 2.0 * mu * B[8];
    e[3] = mu * (B[1] + B[3]); e[4] = mu * (B[5] + B[7]); e[5] = mu * (B[2] + B[6]);
    d[0] = e[0] + th + 2.0 * mu * h[0]; d[1] = e[1] + th + 2.0 * mu * h[4]; d[2] = e[2] + th + 2.0 * mu * h[8];
    d[3] = e[3] + mu * (h[1] + h[3]); d[4] = e[4] + mu * (h[5] + h[7]); d[5] = e[5] + mu * (h[2] + h[6]);
    for (i = 0; i < 3; i++) {
        const double a0 = A[3 * i], a1 = A[3 * i + 1], a2 = A[3 * i + 2], h0 = h[3 * i], h1 = h[3 * i + 1], h2 = h[3 * i + 2];
        P[3 * i + 0] = a0 * d[0] + a1 * d[3] + a2 * d[5] + h0 * S[0] + h1 * S[3] + h2 * S[5];
        P[3 * i + 1] = a0 * d[3] + a1 * d[1] + a2 * d[4] + h0 * S[3] + h1 * S[1] + h2 * S[4];
        P[3 * i + 2] = a0 * d[5] + a1 * d[4] + a2 * d[2] + h0 * S[5] + h1 * S[4] + h2 * S[2];
    }
    P[0] += e[0]; P[1] += e[3]; P[2] += e[5];
    P[3] += e[3]; P[4] += e[1]; P[5] += e[4];
    P[6] += e[5]; P[7] += e[4]; P[8] += e[2];
}

/* A[9 g + 3 i + k] and S[6 g + c] at the four points from the displacements ub[30] of the preload */
FS_INLINE void fs_pre_state(const double *jinv, double lam, double mu, const double *ub, double *A, double *S)
{
    double G[30];
    int g, a, i, k;
    for (g = 0; g < 4; g++) {
        double *Ag = A + 9 * g;
        fs_tet10_phys_grads(g, jinv + 9 * g, G);
        for (i = 0; i < 9; i++) Ag[i] = 0.0;
        for (a = 0; a < 10; a++)
            for (i = 0; i < 3; i++)
                for (k = 0; k < 3; k++) Ag[3 * i + k] += ub[3 * a + i] * G[3 * a + k];
    }
    fs_tet10_gp_stress(jinv, lam, mu, ub, S);
}

/* K += w sum of G_a' P_D(e_j G_b) for nn nodes with the gradients G[3 a + i] at one point; K is 3 nn square */
FS_INLINE void fs_pre_add_point(int nn, const double *G, const double *A, const double *S, double lam, double mu, double w, double *K)
{
    int a, b, i, j, k;
    for (b = 0; b < nn; b++)
        for (j = 0; j < 3; j++) {
            double h[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, P[9];
            for (k = 0; k < 3; k++) h[3 * j + k] = w * G[3 * b + k];
            fs_pre_pk1(A, S, lam, mu, h, P);
            for (a = 0; a < nn; a++)
                for (i = 0; i < 3; i++)
                    K[3 * nn * (3 * a + i) + 3 * b + j] += P[3 * i] * G[3 * a] + P[3 * i + 1] * G[3 * a + 1] + P[3 * i + 2] * G[3 * a + 2];
        }
}

/* K[i][j] entry of the density tensor T (order of the stresses) */
FS_INLINE double fs_pre_sym(const double *T, int i, int j)
{
    return i == j ? T[i] : i + j == 1 ? T[3] : i + j == 3 ? T[4] : T[5];
}

/* K (30 x 30) += D; T: density tensor of the spin softening or null */
FS_INLINE void fs_tet10_pre_add_ke(const double *jinv, const double *wdet, double lam, double mu, const double *ub, const double *T, double *K)
{
    double A[36], S[24], G[30];
    int g, a, b, i, j;
    fs_pre_state(jinv, lam, mu, ub, A, S);
    for (g = 0; g < 4; g++) {
        fs_tet10_phys_grads(g, jinv + 9 * g, G);
        fs_pre_add_point(10, G, A + 9 * g, S + 6 * g, lam, mu, wdet[g], K);
    }
    if (T)
        for (b = 0; b < 10; b++) {
            double u[30] = {0.0}, f[30];
            for (i = 0; i < 3; i++) u[3 * b + i] = 1.0;
            fs_tet10_mass_apply(wdet, 1.0, u, f);
            for (a = 0; a < 10; a++)
                for (i = 0; i < 3; i++)
                    for (j = 0; j < 3; j++) K[30 * (3 * a + i) + 3 * b + j] -= f[3 * a] * fs_pre_sym(T, i, j);
        }
}

/* K (12 x 12) += the same D seen by the four corner nodes with linear shapes: exactly P' D P with the mid-side nodes halfway */
FS_INLINE void fs_tet4_pre_add_ke(const double *jinv, const double *wdet, double lam, double mu, const double *ub, const double *T, double *K)
{
    double A[36], S[24], G[12], m4[16];
    int g, a, b, i, j;
    fs_pre_state(jinv, lam, mu, ub, A, S);
    for (g = 0; g < 4; g++) {
        const double *jg = jinv + 9 * g;
        for (i = 0; i < 3; i++) G[i] = -(jg[i] + jg[3 + i] + jg[6 + i]);
        for (i = 0; i < 9; i++) G[3 + i] = jg[i];
        fs_pre_add_point(4, G, A + 9 * g, S + 6 * g, lam, mu, wdet[g], K);
    }
    if (T) {
        fs_tet4_me4(wdet, 1.0, m4);
        for (a = 0; a < 4; a++)
            for (b = 0; b < 4; b++)
                for (i = 0; i < 3; i++)
                    for (j = 0; j < 3; j++) K[12 * (3 * a + i) + 3 * b + j] -= m4[4 * a + b] * fs_pre_sym(T, i, j);
    }
}

/* fe += D ue */
FS_INLINE void fs_tet10_pre_add_apply(const double *jinv, const double *wdet, double lam, double mu, const double *ub, const double *T, const double *ue, double *fe)
{
    double A[36], S[24], G[30], h[9], P[9];
    int g, a, i, k;
    fs_pre_state(jinv, lam, mu, ub, A, S);
    for (g = 0; g < 4; g++) {
        fs_tet10_phys_grads(g, jinv + 9 * g, G);
        for (i = 0; i < 9; i++) h[i] = 0.0;
        for (a = 0; a < 10; a++)
            for (i = 0; i < 3; i++)
                for (k = 0; k < 3; k++) h[3 * i + k] += wdet[g] * ue[3 * a + i] * G[3 * a + k];
        fs_pre_pk1(A + 9 * g, S + 6 * g, lam, mu, h, P);
        for (a = 0; a < 10; a++)
            for (i = 0; i < 3; i++) fe[3 * a + i] += P[3 * i] * G[3 * a] + P[3 * i + 1] * G[3 * a + 1] + P[3 * i + 2] * G[3 * a + 2];
    }
    if (T) {
        double f[30];
        fs_tet10_mass_apply(wdet, 1.0, ue, f);
        for (a = 0; a < 10; a++)
            for (i = 0; i < 3; i++)
                fe[3 * a + i] -= fs_pre_sym(T, i, 0) * f[3 * a] + fs_pre_sym(T, i, 1) * f[3 * a + 1] + fs_pre_sym(T, i, 2) * f[3 * a + 2];
    }
}

#ifdef FS_HAVE_BATCH4
/* A and Sw = S wdet of four elements at their points, from the displacements ub of the preload; step 0: jinv 9, lw 1, mw 1; else 36, 4, 4 */
FS_INLINE void fs_pre_state_b4(int step, const fs_v4 *jinv, const fs_v4 *lw, const fs_v4 *mw, const fs_v4 *ub, fs_v4 *A, fs_v4 *Sw)
{
    const double GB4 = 4.0 * 0.1381966011250105;
    const double CB4 = GB4 - 1.0;
    const double S4  = 4.0 * (0.5854101966249685 - 0.1381966011250105);
    static const int nd[4][4] = {{0, 12, 18, 21}, {12, 3, 15, 24}, {18, 15, 6, 27}, {21, 24, 27, 9}};
    fs_v4 rb[9];
    int i, k, g;
    for (i = 0; i < 3; i++) {
        const fs_v4 u4 = ub[12 + i], u5 = ub[15 + i], u6 = ub[18 + i], u7 = ub[21 + i], u8 = ub[24 + i], u9 = ub[27 + i];
        const fs_v4 b0 = CB4 * ub[i] + GB4 * (u4 + u6 + u7);
        rb[3 * i + 0] = (CB4 * ub[3 + i] + GB4 * (u4 + u5 + u8)) - b0;
        rb[3 * i + 1] = (CB4 * ub[6 + i] + GB4 * (u5 + u6 + u9)) - b0;
        rb[3 * i + 2] = (CB4 * ub[9 + i] + GB4 * (u7 + u8 + u9)) - b0;
    }
    for (g = 0; g < 4; g++) {
        const fs_v4 *J = step ? jinv + 9 * g : jinv;
        const fs_v4 l = step ? lw[g] : lw[0], m = step ? mw[g] : mw[0];
        fs_v4 *a = A + 9 * g, *s = Sw + 6 * g;
        for (i = 0; i < 3; i++) {
            const fs_v4 r0 = rb[3 * i] + S4 * (ub[nd[g][1] + i] - ub[nd[g][0] + i]);
            const fs_v4 r1 = rb[3 * i + 1] + S4 * (ub[nd[g][2] + i] - ub[nd[g][0] + i]);
            const fs_v4 r2 = rb[3 * i + 2] + S4 * (ub[nd[g][3] + i] - ub[nd[g][0] + i]);
            for (k = 0; k < 3; k++) a[3 * i + k] = r0 * J[k] + r1 * J[3 + k] + r2 * J[6 + k];
        }
        const fs_v4 tr = l * (a[0] + a[4] + a[8]);
        s[0] = tr + 2.0 * m * a[0]; s[1] = tr + 2.0 * m * a[4]; s[2] = tr + 2.0 * m * a[8];
        s[3] = m * (a[1] + a[3]); s[4] = m * (a[5] + a[7]); s[5] = m * (a[2] + a[6]);
    }
}

/* fe = K_T ue (without the softening) of four elements. The pullback and the pushforward are those of FS_TET10_VEC_BODY.
 * jinv: 9 (STEP 0) or 36; lw = lam wdet and mw = mu wdet: 1 or 4; A: 36; Sw = S wdet: 24. */
#define FS_TET10_KT_B4_BODY(STEP) do { \
    const double GB4 = 4.0 * 0.1381966011250105; \
    const double CB4 = GB4 - 1.0; \
    const double S4  = 4.0 * (0.5854101966249685 - 0.1381966011250105); \
    static const int nd[4][4] = {{0, 12, 18, 21}, {12, 3, 15, 24}, {18, 15, 6, 27}, {21, 24, 27, 9}}; \
    fs_v4 rb[9], ps[9]; \
    int i, k, g; \
    for (i = 0; i < 3; i++) { \
        const fs_v4 u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i], u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const fs_v4 b0 = CB4 * ue[i] + GB4 * (u4 + u6 + u7); \
        rb[3 * i + 0] = (CB4 * ue[3 + i] + GB4 * (u4 + u5 + u8)) - b0; \
        rb[3 * i + 1] = (CB4 * ue[6 + i] + GB4 * (u5 + u6 + u9)) - b0; \
        rb[3 * i + 2] = (CB4 * ue[9 + i] + GB4 * (u7 + u8 + u9)) - b0; \
        ps[3 * i + 0] = ps[3 * i + 1] = ps[3 * i + 2] = u4 - u4; \
    } \
    for (i = 0; i < 30; i++) fe[i] = ps[0]; \
    for (g = 0; g < 4; g++) { \
        const fs_v4 *J = (STEP) ? jinv + 9 * g : jinv; \
        const fs_v4 lw = (STEP) ? lw_in[g] : lw_in[0], mw = (STEP) ? mw_in[g] : mw_in[0], m2 = 2.0 * mw; \
        const fs_v4 *a = A + 9 * g, *s = Sw + 6 * g; \
        const int ia = nd[g][0], ib = nd[g][1], ic = nd[g][2], id = nd[g][3]; \
        fs_v4 h[9]; \
        for (i = 0; i < 3; i++) { \
            const fs_v4 r0 = rb[3 * i] + S4 * (ue[ib + i] - ue[ia + i]); \
            const fs_v4 r1 = rb[3 * i + 1] + S4 * (ue[ic + i] - ue[ia + i]); \
            const fs_v4 r2 = rb[3 * i + 2] + S4 * (ue[id + i] - ue[ia + i]); \
            for (k = 0; k < 3; k++) h[3 * i + k] = r0 * J[k] + r1 * J[3 + k] + r2 * J[6 + k]; \
        } \
        /* q = F' h */ \
        const fs_v4 q00 = h[0] + a[0] * h[0] + a[3] * h[3] + a[6] * h[6]; \
        const fs_v4 q11 = h[4] + a[1] * h[1] + a[4] * h[4] + a[7] * h[7]; \
        const fs_v4 q22 = h[8] + a[2] * h[2] + a[5] * h[5] + a[8] * h[8]; \
        const fs_v4 q01 = h[1] + h[3] + a[0] * h[1] + a[3] * h[4] + a[6] * h[7] + a[1] * h[0] + a[4] * h[3] + a[7] * h[6]; \
        const fs_v4 q12 = h[5] + h[7] + a[1] * h[2] + a[4] * h[5] + a[7] * h[8] + a[2] * h[1] + a[5] * h[4] + a[8] * h[7]; \
        const fs_v4 q02 = h[2] + h[6] + a[0] * h[2] + a[3] * h[5] + a[6] * h[8] + a[2] * h[0] + a[5] * h[3] + a[8] * h[6]; \
        const fs_v4 tr = lw * (q00 + q11 + q22); \
        const fs_v4 d0 = tr + m2 * q00, d1 = tr + m2 * q11, d2 = tr + m2 * q22, d3 = mw * q01, d4 = mw * q12, d5 = mw * q02; \
        for (i = 0; i < 3; i++) { \
            const fs_v4 a0 = a[3 * i], a1 = a[3 * i + 1], a2 = a[3 * i + 2], h0 = h[3 * i], h1 = h[3 * i + 1], h2 = h[3 * i + 2]; \
            const fs_v4 t0 = ((i == 0) ? d0 : (i == 1) ? d3 : d5) + a0 * d0 + a1 * d3 + a2 * d5 + h0 * s[0] + h1 * s[3] + h2 * s[5]; \
            const fs_v4 t1 = ((i == 0) ? d3 : (i == 1) ? d1 : d4) + a0 * d3 + a1 * d1 + a2 * d4 + h0 * s[3] + h1 * s[1] + h2 * s[4]; \
            const fs_v4 t2 = ((i == 0) ? d5 : (i == 1) ? d4 : d2) + a0 * d5 + a1 * d4 + a2 * d2 + h0 * s[5] + h1 * s[4] + h2 * s[2]; \
            const fs_v4 p1 = t0 * J[0] + t1 * J[1] + t2 * J[2]; \
            const fs_v4 p2 = t0 * J[3] + t1 * J[4] + t2 * J[5]; \
            const fs_v4 p3 = t0 * J[6] + t1 * J[7] + t2 * J[8]; \
            ps[3 * i] += p1; ps[3 * i + 1] += p2; ps[3 * i + 2] += p3; \
            fe[ia + i] -= S4 * (p1 + p2 + p3); fe[ib + i] += S4 * p1; fe[ic + i] += S4 * p2; fe[id + i] += S4 * p3; \
        } \
    } \
    for (i = 0; i < 3; i++) { \
        const fs_v4 p1 = ps[3 * i + 0], p2 = ps[3 * i + 1], p3 = ps[3 * i + 2]; \
        const fs_v4 p0 = -(p1 + p2 + p3); \
        fe[0 + i] += CB4 * p0; fe[3 + i] += CB4 * p1; fe[6 + i] += CB4 * p2; fe[9 + i] += CB4 * p3; \
        const fs_v4 t01 = GB4 * (p0 + p1), t12 = GB4 * (p1 + p2), t20 = GB4 * (p2 + p0); \
        fe[12 + i] += t01; fe[27 + i] -= t01; \
        fe[15 + i] += t12; fe[21 + i] -= t12; \
        fe[18 + i] += t20; fe[24 + i] -= t20; \
    } \
} while (0)

FS_INLINE void fs_tet10_kt_b4_aff(const fs_v4 *jinv, const fs_v4 *lw_in, const fs_v4 *mw_in, const fs_v4 *A, const fs_v4 *Sw, const fs_v4 *ue, fs_v4 *fe) { FS_TET10_KT_B4_BODY(0); }
FS_INLINE void fs_tet10_kt_b4_curv(const fs_v4 *jinv, const fs_v4 *lw_in, const fs_v4 *mw_in, const fs_v4 *A, const fs_v4 *Sw, const fs_v4 *ue, fs_v4 *fe) { FS_TET10_KT_B4_BODY(1); }
#endif

#endif
