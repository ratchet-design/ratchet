/* Pulled-back geometric stiffness K_G(sigma_0) kernels for 10-node tetrahedron (CalculiX C3D10, 4 Gauss points)
 * and exact Galerkin tet4 coarse geometric stiffness P^T K_G P.
 *
 * Mathematical identity:
 *   At each Gauss point g of element e, physical gradients satisfy grad_x(phi) = J_g^{-T} grad_xi(phi), so
 *     w_g (grad_x phi_i)^T sigma_{0,g} (grad_x phi_i) = (grad_xi phi_i)^T M_{e,g} (grad_xi phi_i),
 *   where M_{e,g} = J_g^{-1} (w_g sigma_{0,g}) J_g^{-T} is symmetric 3x3 (6 doubles/GP, 24 doubles/elem).
 *   Because K_G is block-diagonal across displacement components (x, y, z) with identical 10x10 scalar blocks,
 *   the factored reference pullback/pushforward (GB4/CB4/S4) needs zero jinv loads in the hot loop and
 *   amortizes each load of M_{e,0..3} across all 3*B scalar fields of a B-vector LOBPCG block.
 *
 * Exact tet4 coarse identity:
 *   On linear tet4 prolongation P, grad_xi(P_e v_c) = (v_1 - v_0, v_2 - v_0, v_3 - v_0) is constant over all
 *   4 Gauss points, so P_e^T K_{G,e} P_e is algebraically exact with Mbar_e = sum_{g=0..3} M_{e,g} (6 doubles/elem). */
#ifndef FS_BUCKLE_KERNEL_H
#define FS_BUCKLE_KERNEL_H

#include <math.h>
#include "tet10_kernel.h"

/* Linearized Total Lagrangian perturbation 2nd PK stress at all 4 Gauss points of a C3D10 element:
 *   F_base = I + grad_X(u_base), H_pert = grad_X(u_pert),
 *   dE = 0.5 * (F_base^T H_pert + H_pert^T F_base),
 *   dS = lam * tr(dE) * I + 2 * mu * dE.
 * Matches CalculiX *STEP, PERTURBATION + *BUCKLE after either linear *STATIC or *STATIC, NLGEOM.
 * Output gp[6*g + 0..5] = (xx, yy, zz, xy, yz, zx). */
static inline void fs_tet10_gp_stress_tl(const double *jinv, double lam, double mu,
                                         const double *u_base, const double *u_pert, double *gp)
{
    double G[30];
    int g, a, i;
    for (g = 0; g < 4; g++) {
        double Fb[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        double Hp[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        fs_tet10_phys_grads(g, jinv + 9 * g, G);
        for (a = 0; a < 10; a++) {
            const double g0 = G[3 * a + 0], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
            for (i = 0; i < 3; i++) {
                const double ubi = u_base[3 * a + i];
                const double upi = u_pert[3 * a + i];
                Fb[3 * i + 0] += ubi * g0; Fb[3 * i + 1] += ubi * g1; Fb[3 * i + 2] += ubi * g2;
                Hp[3 * i + 0] += upi * g0; Hp[3 * i + 1] += upi * g1; Hp[3 * i + 2] += upi * g2;
            }
        }
        /* dE_{JK} = 0.5 * sum_i (Fb_{iJ} Hp_{iK} + Hp_{iJ} Fb_{iK}) */
        const double e00 = Fb[0] * Hp[0] + Fb[3] * Hp[3] + Fb[6] * Hp[6];
        const double e11 = Fb[1] * Hp[1] + Fb[4] * Hp[4] + Fb[7] * Hp[7];
        const double e22 = Fb[2] * Hp[2] + Fb[5] * Hp[5] + Fb[8] * Hp[8];
        const double g01 = (Fb[0] * Hp[1] + Fb[3] * Hp[4] + Fb[6] * Hp[7]) + (Hp[0] * Fb[1] + Hp[3] * Fb[4] + Hp[6] * Fb[7]);
        const double g12 = (Fb[1] * Hp[2] + Fb[4] * Hp[5] + Fb[7] * Hp[8]) + (Hp[1] * Fb[2] + Hp[4] * Fb[5] + Hp[7] * Fb[8]);
        const double g02 = (Fb[0] * Hp[2] + Fb[3] * Hp[5] + Fb[6] * Hp[8]) + (Hp[0] * Fb[2] + Hp[3] * Fb[5] + Hp[6] * Fb[8]);
        const double ltr = lam * (e00 + e11 + e22);
        double *sg = gp + 6 * g;
        sg[0] = ltr + 2.0 * mu * e00;
        sg[1] = ltr + 2.0 * mu * e11;
        sg[2] = ltr + 2.0 * mu * e22;
        sg[3] = mu * g01;
        sg[4] = mu * g12;
        sg[5] = mu * g02;
    }
}

/* Symmetric 3x3 pullback at one Gauss point:
 *   ji[3*k + i] = d xi_k / d x_i
 *   s[6]        = (sxx, syy, szz, sxy, syz, szx)
 *   M[6]        = (M00, M11, M22, M01, M12, M02) = J^{-1} (w * sigma) J^{-T} */
static inline void fs_buckle_pullback_gp(const double *ji, double w, const double *s, double *M)
{
    const double s00 = w * s[0], s11 = w * s[1], s22 = w * s[2];
    const double s01 = w * s[3], s12 = w * s[4], s02 = w * s[5];
    const double j00 = ji[0], j01 = ji[1], j02 = ji[2];
    const double j10 = ji[3], j11 = ji[4], j12 = ji[5];
    const double j20 = ji[6], j21 = ji[7], j22 = ji[8];

    /* T = (w * sigma) * J^{-T}, column l = (w * sigma) * row_l(J^{-1}) */
    const double t00 = s00 * j00 + s01 * j01 + s02 * j02;
    const double t10 = s01 * j00 + s11 * j01 + s12 * j02;
    const double t20 = s02 * j00 + s12 * j01 + s22 * j02;

    const double t01 = s00 * j10 + s01 * j11 + s02 * j12;
    const double t11 = s01 * j10 + s11 * j11 + s12 * j12;
    const double t21 = s02 * j10 + s12 * j11 + s22 * j12;

    const double t02 = s00 * j20 + s01 * j21 + s02 * j22;
    const double t12 = s01 * j20 + s11 * j21 + s12 * j22;
    const double t22 = s02 * j20 + s12 * j21 + s22 * j22;

    M[0] = j00 * t00 + j01 * t10 + j02 * t20; /* M00 */
    M[1] = j10 * t01 + j11 * t11 + j12 * t21; /* M11 */
    M[2] = j20 * t02 + j21 * t12 + j22 * t22; /* M22 */
    M[3] = j00 * t01 + j01 * t11 + j02 * t21; /* M01 */
    M[4] = j10 * t02 + j11 * t12 + j12 * t22; /* M12 */
    M[5] = j00 * t02 + j01 * t12 + j02 * t22; /* M02 */
}

/* Returns 1 if symmetric 3x3 stress tensor s = (xx, yy, zz, xy, yz, zx) has a strictly negative
 * (compressive) principal stress beyond numerical noise tol_rel * ||s||_F, else 0. */
static inline int fs_stress_has_compression(const double *s, double tol_rel)
{
    const double f2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]);
    if (f2 <= 0.0) return 0;
    const double eps = tol_rel * sqrt(f2);
    const double a = s[0] + eps, b = s[1] + eps, c = s[2] + eps;
    const double d = s[3], e = s[4], f = s[5];
    if (a < 0.0 || b < 0.0 || c < 0.0) return 1;
    const double m01 = a * b - d * d;
    const double m12 = b * c - e * e;
    const double m02 = a * c - f * f;
    if (m01 < 0.0 || m12 < 0.0 || m02 < 0.0) return 1;
    const double det = a * m12 - d * (d * c - e * f) + f * (d * e - b * f);
    return det < 0.0 ? 1 : 0;
}

/* Returns 1 if symmetric 3x3 stress tensor s has a strictly positive (tensile) principal stress. */
static inline int fs_stress_has_tension(const double *s, double tol_rel)
{
    const double neg[6] = {-s[0], -s[1], -s[2], -s[3], -s[4], -s[5]};
    return fs_stress_has_compression(neg, tol_rel);
}

/* Scalar C3D10 geometric stiffness apply on one scalar component u[10] -> f[10] (overwritten).
 * M24[6*g + 0..5] = (M00, M11, M22, M01, M12, M02) for g = 0..3. */
static inline void fs_tet10_kg_scalar_ref(const double *M24, const double *u, double *f)
{
    const double GB4 = 4.0 * 0.1381966011250105;
    const double CB4 = GB4 - 1.0;
    const double S4  = 4.0 * (0.5854101966249685 - 0.1381966011250105);
    const double b0  = CB4 * u[0] + GB4 * (u[4] + u[6] + u[7]);
    const double rb0 = (CB4 * u[1] + GB4 * (u[4] + u[5] + u[8])) - b0;
    const double rb1 = (CB4 * u[2] + GB4 * (u[5] + u[6] + u[9])) - b0;
    const double rb2 = (CB4 * u[3] + GB4 * (u[7] + u[8] + u[9])) - b0;
    double ps0 = 0.0, ps1 = 0.0, ps2 = 0.0;
    int g;
    for (g = 0; g < 4; g++) {
        const double *M = M24 + 6 * g;
        const int ia = (g == 0) ? 0 : (g == 1) ? 4 : (g == 2) ? 6 : 7;
        const int ib = (g == 0) ? 4 : (g == 1) ? 1 : (g == 2) ? 5 : 8;
        const int ic = (g == 0) ? 6 : (g == 1) ? 5 : (g == 2) ? 2 : 9;
        const int id = (g == 0) ? 7 : (g == 1) ? 8 : (g == 2) ? 9 : 3;
        const double ua = u[ia];
        const double r0 = rb0 + S4 * (u[ib] - ua);
        const double r1 = rb1 + S4 * (u[ic] - ua);
        const double r2 = rb2 + S4 * (u[id] - ua);
        const double p1 = M[0] * r0 + M[3] * r1 + M[5] * r2;
        const double p2 = M[3] * r0 + M[1] * r1 + M[4] * r2;
        const double p3 = M[5] * r0 + M[4] * r1 + M[2] * r2;
        const double p0 = -(p1 + p2 + p3);
        ps0 += p1; ps1 += p2; ps2 += p3;
        const double sp0 = S4 * p0, sp1 = S4 * p1, sp2 = S4 * p2, sp3 = S4 * p3;
        if (g == 0)      { f[0] = sp0;  f[4] = sp1;  f[6] = sp2;  f[7] = sp3; }
        else if (g == 1) { f[4] += sp0; f[1] = sp1;  f[5] = sp2;  f[8] = sp3; }
        else if (g == 2) { f[6] += sp0; f[5] += sp1; f[2] = sp2;  f[9] = sp3; }
        else             { f[7] += sp0; f[8] += sp1; f[9] += sp2; f[3] = sp3; }
    }
    const double p0 = -(ps0 + ps1 + ps2);
    f[0] += CB4 * p0; f[1] += CB4 * ps0; f[2] += CB4 * ps1; f[3] += CB4 * ps2;
    const double t01 = GB4 * (p0 + ps0), t12 = GB4 * (ps0 + ps1), t20 = GB4 * (ps1 + p0);
    f[4] += t01; f[9] -= t01;
    f[5] += t12; f[7] -= t12;
    f[6] += t20; f[8] -= t20;
}

/* Full 30-DOF scalar element K_G apply: ue[3*a+i] -> fe[3*a+i] (overwritten). */
static inline void fs_tet10_kg_apply(const double *M24, const double *ue, double *fe)
{
    double u[10], f[10];
    int i, a;
    for (i = 0; i < 3; i++) {
        for (a = 0; a < 10; a++) u[a] = ue[3 * a + i];
        fs_tet10_kg_scalar_ref(M24, u, f);
        for (a = 0; a < 10; a++) fe[3 * a + i] = f[a];
    }
}

/* Explicit 30x30 element geometric stiffness matrix kge[30*(3*a+i) + 3*b+j] (for unit test verification). */
static inline void fs_tet10_kge(const double *jinv, const double *wdet, const double *gp_stress24, double *kge)
{
    double G[30];
    int g, a, b, i;
    for (i = 0; i < 900; i++) kge[i] = 0.0;
    for (g = 0; g < 4; g++) {
        const double w = wdet[g];
        const double *s = gp_stress24 + 6 * g;
        const double s00 = w * s[0], s11 = w * s[1], s22 = w * s[2];
        const double s01 = w * s[3], s12 = w * s[4], s02 = w * s[5];
        fs_tet10_phys_grads(g, jinv + 9 * g, G);
        for (a = 0; a < 10; a++) {
            const double ga0 = G[3 * a + 0], ga1 = G[3 * a + 1], ga2 = G[3 * a + 2];
            const double t0 = s00 * ga0 + s01 * ga1 + s02 * ga2;
            const double t1 = s01 * ga0 + s11 * ga1 + s12 * ga2;
            const double t2 = s02 * ga0 + s12 * ga1 + s22 * ga2;
            for (b = 0; b < 10; b++) {
                const double v = t0 * G[3 * b + 0] + t1 * G[3 * b + 1] + t2 * G[3 * b + 2];
                for (i = 0; i < 3; i++) kge[30 * (3 * a + i) + 3 * b + i] += v;
            }
        }
    }
}

/* Exact tet4 coarse geometric stiffness element apply on one scalar component u[4] -> f[4] (overwritten).
 * Mbar[6] = sum_{g=0..3} M_{e,g}. */
static inline void fs_tet4_kg_scalar(const double *Mbar, const double *u, double *f)
{
    const double d0 = u[1] - u[0], d1 = u[2] - u[0], d2 = u[3] - u[0];
    const double p1 = Mbar[0] * d0 + Mbar[3] * d1 + Mbar[5] * d2;
    const double p2 = Mbar[3] * d0 + Mbar[1] * d1 + Mbar[4] * d2;
    const double p3 = Mbar[5] * d0 + Mbar[4] * d1 + Mbar[2] * d2;
    f[0] = -(p1 + p2 + p3);
    f[1] = p1;
    f[2] = p2;
    f[3] = p3;
}

#ifdef FS_HAVE_BATCH4
/* Reference gradients at the 4 Gauss points of a field u[10] on 4 elements: r[3 * g + k] = du / dxi_k. A Gauss point sees the
 * corner tet it lies in, (0,4,6,7), (4,1,5,8), (6,5,2,9) or (7,8,9,3), plus a part common to all four. */
static inline __attribute__((always_inline)) void fs_tet10_ref_grad_b4(const fs_v4 *u, fs_v4 *r)
{
    const double GB4 = 4.0 * 0.1381966011250105, CB4 = GB4 - 1.0, S4 = 4.0 * (0.5854101966249685 - 0.1381966011250105);
    const fs_v4 b0  = CB4 * u[0] + GB4 * (u[4] + u[6] + u[7]);
    const fs_v4 rb0 = (CB4 * u[1] + GB4 * (u[4] + u[5] + u[8])) - b0;
    const fs_v4 rb1 = (CB4 * u[2] + GB4 * (u[5] + u[6] + u[9])) - b0;
    const fs_v4 rb2 = (CB4 * u[3] + GB4 * (u[7] + u[8] + u[9])) - b0;
    r[0] = rb0 + S4 * (u[4] - u[0]); r[1]  = rb1 + S4 * (u[6] - u[0]); r[2]  = rb2 + S4 * (u[7] - u[0]);
    r[3] = rb0 + S4 * (u[1] - u[4]); r[4]  = rb1 + S4 * (u[5] - u[4]); r[5]  = rb2 + S4 * (u[8] - u[4]);
    r[6] = rb0 + S4 * (u[5] - u[6]); r[7]  = rb1 + S4 * (u[2] - u[6]); r[8]  = rb2 + S4 * (u[9] - u[6]);
    r[9] = rb0 + S4 * (u[8] - u[7]); r[10] = rb1 + S4 * (u[9] - u[7]); r[11] = rb2 + S4 * (u[3] - u[7]);
}

/* The transpose: f[10] = sum over g and k of p[3 * g + k] * d(r[3 * g + k]) / du (overwritten). */
static inline __attribute__((always_inline)) void fs_tet10_ref_grad_t_b4(const fs_v4 *p, fs_v4 *f)
{
    const double GB4 = 4.0 * 0.1381966011250105, CB4 = GB4 - 1.0, S4 = 4.0 * (0.5854101966249685 - 0.1381966011250105);
    const fs_v4 s0 = p[0] + p[3] + p[6] + p[9], s1 = p[1] + p[4] + p[7] + p[10], s2 = p[2] + p[5] + p[8] + p[11];
    const fs_v4 sm = -(s0 + s1 + s2);
    const fs_v4 t01 = GB4 * (sm + s0), t12 = GB4 * (s0 + s1), t20 = GB4 * (s1 + sm);
    f[0] = CB4 * sm - S4 * (p[0] + p[1] + p[2]);
    f[1] = CB4 * s0 + S4 * p[3];
    f[2] = CB4 * s1 + S4 * p[7];
    f[3] = CB4 * s2 + S4 * p[11];
    f[4] = t01 + S4 * (p[0] - (p[3] + p[4] + p[5]));
    f[5] = t12 + S4 * (p[4] + p[6]);
    f[6] = t20 + S4 * (p[1] - (p[6] + p[7] + p[8]));
    f[7] = S4 * (p[2] - (p[9] + p[10] + p[11])) - t12;
    f[8] = S4 * (p[5] + p[9]) - t20;
    f[9] = S4 * (p[8] + p[10]) - t01;
}

/* 4-element-wide AVX2 FP64 scalar K_G kernel: M24 holds 24 fs_v4 (6 per GP x 4 GPs),
 * u[10] -> f[10] (overwritten). Exact to machine precision on both affine and curved C3D10. */
static inline void fs_tet10_kg_scalar_b4(const fs_v4 *M24, const fs_v4 *u, fs_v4 *f)
{
    fs_v4 r[12], p[12];
    int g;
    fs_tet10_ref_grad_b4(u, r);
    for (g = 0; g < 4; g++) {
        const fs_v4 *M = M24 + 6 * g, *a = r + 3 * g;
        p[3 * g]     = M[0] * a[0] + M[3] * a[1] + M[5] * a[2];
        p[3 * g + 1] = M[3] * a[0] + M[1] * a[1] + M[4] * a[2];
        p[3 * g + 2] = M[5] * a[0] + M[4] * a[1] + M[2] * a[2];
    }
    fs_tet10_ref_grad_t_b4(p, f);
}
#endif /* FS_HAVE_BATCH4 */

#endif /* FS_BUCKLE_KERNEL_H */
