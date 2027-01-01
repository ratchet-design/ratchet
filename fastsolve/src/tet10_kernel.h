/* Element kernels of the 10-node tetrahedron (CalculiX C3D10 node order), 4 Gauss points.
 *
 * C99 subset, no includes, no globals: the file compiles as C, as C++ and as OpenCL C.
 * Before including it a host may define
 *   FS_REAL    the floating point type (default double)
 *   FS_INLINE  the function qualifier (default static inline)
 *
 * Per element the solver stores, for each of the 4 Gauss points g,
 *   jinv[9*g + 3*k + i] = d xi_k / d x_i   (inverse Jacobian)
 *   wdet[g]             = det(J) / 24      (weight times Jacobian determinant)
 * xi = (L2, L3, L4), L1 = 1 - L2 - L3 - L4. Mid-side nodes 4..9 lie on the corner pairs
 * (0,1) (1,2) (2,0) (0,3) (1,3) (2,3).
 * Element vectors hold 3 values per node: ue[3*a + i]. */
#ifndef FS_TET10_KERNEL_H
#define FS_TET10_KERNEL_H

#ifndef FS_REAL
#define FS_REAL double
#endif
#ifndef FS_INLINE
#define FS_INLINE static inline
#endif

#define FS_GA ((FS_REAL)0.5854101966249685)
#define FS_GB ((FS_REAL)0.1381966011250105)

/* dN[3*a + k] = d N_a / d xi_k at Gauss point g */
FS_INLINE void fs_tet10_ref_grads(int g, FS_REAL *dN)
{
    const int ei[6] = {0, 1, 2, 0, 1, 2};
    const int ej[6] = {1, 2, 0, 3, 3, 3};
    FS_REAL L[4];
    FS_REAL dL[40]; /* d N_a / d L_j */
    int a, j, m;
    for (a = 0; a < 4; a++) L[a] = (a == g) ? FS_GA : FS_GB;
    for (a = 0; a < 40; a++) dL[a] = (FS_REAL)0;
    for (a = 0; a < 4; a++) dL[4 * a + a] = (FS_REAL)4 * L[a] - (FS_REAL)1;
    for (m = 0; m < 6; m++) {
        dL[4 * (4 + m) + ei[m]] = (FS_REAL)4 * L[ej[m]];
        dL[4 * (4 + m) + ej[m]] = (FS_REAL)4 * L[ei[m]];
    }
    for (a = 0; a < 10; a++)
        for (j = 0; j < 3; j++) dN[3 * a + j] = dL[4 * a + j + 1] - dL[4 * a];
}

/* G[3*a + i] = d N_a / d x_i at Gauss point g, from that point's inverse Jacobian ji (9 values) */
FS_INLINE void fs_tet10_phys_grads(int g, const FS_REAL *ji, FS_REAL *G)
{
    FS_REAL dN[30];
    int a, i;
    fs_tet10_ref_grads(g, dN);
    for (a = 0; a < 10; a++)
        for (i = 0; i < 3; i++) G[3 * a + i] = dN[3 * a] * ji[i] + dN[3 * a + 1] * ji[3 + i] + dN[3 * a + 2] * ji[6 + i];
}

/* fe = K_e ue without forming K_e (fe is overwritten). lam, mu: Lame constants. */
FS_INLINE void fs_tet10_apply(const FS_REAL *jinv, const FS_REAL *wdet, FS_REAL lam, FS_REAL mu, const FS_REAL *ue, FS_REAL *fe)
{
    FS_REAL G[30], H[9], S[9];
    int g, a, i, k;
    for (i = 0; i < 30; i++) fe[i] = (FS_REAL)0;
    for (g = 0; g < 4; g++) {
        FS_REAL tr, w = wdet[g];
        fs_tet10_phys_grads(g, jinv + 9 * g, G);
        for (i = 0; i < 9; i++) H[i] = (FS_REAL)0;
        for (a = 0; a < 10; a++)
            for (i = 0; i < 3; i++)
                for (k = 0; k < 3; k++) H[3 * i + k] += ue[3 * a + i] * G[3 * a + k]; /* d u_i / d x_k */
        tr = lam * (H[0] + H[4] + H[8]);
        for (i = 0; i < 3; i++)
            for (k = 0; k < 3; k++) S[3 * i + k] = w * (mu * (H[3 * i + k] + H[3 * k + i]) + (i == k ? tr : (FS_REAL)0));
        for (a = 0; a < 10; a++)
            for (i = 0; i < 3; i++) fe[3 * a + i] += S[3 * i] * G[3 * a] + S[3 * i + 1] * G[3 * a + 1] + S[3 * i + 2] * G[3 * a + 2];
    }
}

/* ke[30*(3*a + i) + 3*b + j]: the 30 x 30 element stiffness matrix (overwritten) */
FS_INLINE void fs_tet10_ke(const FS_REAL *jinv, const FS_REAL *wdet, FS_REAL lam, FS_REAL mu, FS_REAL *ke)
{
    FS_REAL G[30];
    int g, a, b, i, j;
    for (i = 0; i < 900; i++) ke[i] = (FS_REAL)0;
    for (g = 0; g < 4; g++) {
        FS_REAL w = wdet[g];
        fs_tet10_phys_grads(g, jinv + 9 * g, G);
        for (a = 0; a < 10; a++)
            for (b = 0; b < 10; b++) {
                FS_REAL dd = w * mu * (G[3 * a] * G[3 * b] + G[3 * a + 1] * G[3 * b + 1] + G[3 * a + 2] * G[3 * b + 2]);
                for (i = 0; i < 3; i++)
                    for (j = 0; j < 3; j++)
                        ke[30 * (3 * a + i) + 3 * b + j] += w * (lam * G[3 * a + i] * G[3 * b + j] + mu * G[3 * a + j] * G[3 * b + i]) + (i == j ? dd : (FS_REAL)0);
            }
    }
}

/* s[6*g + c]: stress at the 4 Gauss points, components xx yy zz xy yz zx */
FS_INLINE void fs_tet10_gp_stress(const FS_REAL *jinv, FS_REAL lam, FS_REAL mu, const FS_REAL *ue, FS_REAL *s)
{
    FS_REAL G[30], H[9];
    int g, a, i, k;
    for (g = 0; g < 4; g++) {
        FS_REAL tr;
        fs_tet10_phys_grads(g, jinv + 9 * g, G);
        for (i = 0; i < 9; i++) H[i] = (FS_REAL)0;
        for (a = 0; a < 10; a++)
            for (i = 0; i < 3; i++)
                for (k = 0; k < 3; k++) H[3 * i + k] += ue[3 * a + i] * G[3 * a + k];
        tr = lam * (H[0] + H[4] + H[8]);
        s[6 * g + 0] = tr + (FS_REAL)2 * mu * H[0];
        s[6 * g + 1] = tr + (FS_REAL)2 * mu * H[4];
        s[6 * g + 2] = tr + (FS_REAL)2 * mu * H[8];
        s[6 * g + 3] = mu * (H[1] + H[3]);
        s[6 * g + 4] = mu * (H[5] + H[7]);
        s[6 * g + 5] = mu * (H[2] + H[6]);
    }
}

/* ---- table versions: the reference gradients of all 4 Gauss points are computed once by the host ---- */

/* Geometry of one element using precomputed dN4[120]. Returns the smallest det(J), 0 when one is NaN or infinite. */
FS_INLINE FS_REAL fs_tet10_geom_t(const FS_REAL *dN4, const FS_REAL *xe, FS_REAL *jinv, FS_REAL *wdet)
{
    FS_REAL J[9], mindet = (FS_REAL)0;
    int g, a, i, all_finite = 1;
    for (g = 0; g < 4; g++) {
        FS_REAL det, id;
        const FS_REAL *dN = dN4 + 30 * g;
        FS_REAL *ji = jinv + 9 * g;
        for (i = 0; i < 9; i++) J[i] = (FS_REAL)0;
        for (a = 0; a < 10; a++) {
            const FS_REAL d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
            for (i = 0; i < 3; i++) {
                const FS_REAL xai = xe[3 * a + i];
                J[3 * i + 0] += xai * d0;
                J[3 * i + 1] += xai * d1;
                J[3 * i + 2] += xai * d2;
            }
        }
        det = J[0] * (J[4] * J[8] - J[5] * J[7]) - J[1] * (J[3] * J[8] - J[5] * J[6]) + J[2] * (J[3] * J[7] - J[4] * J[6]);
        id = (FS_REAL)1 / det;
        ji[0] = (J[4] * J[8] - J[5] * J[7]) * id;
        ji[1] = (J[2] * J[7] - J[1] * J[8]) * id;
        ji[2] = (J[1] * J[5] - J[2] * J[4]) * id;
        ji[3] = (J[5] * J[6] - J[3] * J[8]) * id;
        ji[4] = (J[0] * J[8] - J[2] * J[6]) * id;
        ji[5] = (J[2] * J[3] - J[0] * J[5]) * id;
        ji[6] = (J[3] * J[7] - J[4] * J[6]) * id;
        ji[7] = (J[1] * J[6] - J[0] * J[7]) * id;
        ji[8] = (J[0] * J[4] - J[1] * J[3]) * id;
        wdet[g] = det / (FS_REAL)24;
        if (g == 0 || det < mindet) mindet = det;
        if (!(det - det == (FS_REAL)0)) all_finite = 0; /* NaN or Inf: no comparison above sees it */
    }
    return all_finite ? mindet : (FS_REAL)0;
}

/* dN4[30*g + 3*a + k] = d N_a / d xi_k at Gauss point g */
FS_INLINE void fs_tet10_ref_grads4(FS_REAL *dN4)
{
    int g;
    for (g = 0; g < 4; g++) fs_tet10_ref_grads(g, dN4 + 30 * g);
}

/* fe = K_e ue (fe is overwritten); same result as fs_tet10_apply */
FS_INLINE void fs_tet10_apply_t(const FS_REAL *dN4, const FS_REAL *jinv, const FS_REAL *wdet, FS_REAL lam, FS_REAL mu, const FS_REAL *ue, FS_REAL *fe)
{
    FS_REAL Hr[9], H[9], S[9], Sr[9];
    int g, a, i, j, k;
    for (i = 0; i < 30; i++) fe[i] = (FS_REAL)0;
    for (g = 0; g < 4; g++) {
        const FS_REAL *dN = dN4 + 30 * g;
        const FS_REAL *ji = jinv + 9 * g;
        FS_REAL tr, w = wdet[g];
        for (i = 0; i < 9; i++) Hr[i] = (FS_REAL)0;
        for (a = 0; a < 10; a++)
            for (i = 0; i < 3; i++)
                for (k = 0; k < 3; k++) Hr[3 * i + k] += ue[3 * a + i] * dN[3 * a + k]; /* d u_i / d xi_k */
        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++) H[3 * i + j] = Hr[3 * i] * ji[j] + Hr[3 * i + 1] * ji[3 + j] + Hr[3 * i + 2] * ji[6 + j];
        tr = lam * (H[0] + H[4] + H[8]);
        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++) S[3 * i + j] = w * (mu * (H[3 * i + j] + H[3 * j + i]) + (i == j ? tr : (FS_REAL)0));
        for (i = 0; i < 3; i++)
            for (k = 0; k < 3; k++) Sr[3 * i + k] = S[3 * i] * ji[3 * k] + S[3 * i + 1] * ji[3 * k + 1] + S[3 * i + 2] * ji[3 * k + 2];
        for (a = 0; a < 10; a++)
            for (i = 0; i < 3; i++) fe[3 * a + i] += Sr[3 * i] * dN[3 * a] + Sr[3 * i + 1] * dN[3 * a + 1] + Sr[3 * i + 2] * dN[3 * a + 2];
    }
}

/* de[3*a + i]: the diagonal of K_e (overwritten) */
FS_INLINE void fs_tet10_diag_t(const FS_REAL *dN4, const FS_REAL *jinv, const FS_REAL *wdet, FS_REAL lam, FS_REAL mu, FS_REAL *de)
{
    int g, a, i;
    for (i = 0; i < 30; i++) de[i] = (FS_REAL)0;
    for (g = 0; g < 4; g++) {
        const FS_REAL *dN = dN4 + 30 * g;
        const FS_REAL *ji = jinv + 9 * g;
        FS_REAL w = wdet[g];
        for (a = 0; a < 10; a++) {
            FS_REAL G[3], gg;
            for (i = 0; i < 3; i++) G[i] = dN[3 * a] * ji[i] + dN[3 * a + 1] * ji[3 + i] + dN[3 * a + 2] * ji[6 + i];
            gg = mu * (G[0] * G[0] + G[1] * G[1] + G[2] * G[2]);
            for (i = 0; i < 3; i++) de[3 * a + i] += w * ((lam + mu) * G[i] * G[i] + gg);
        }
    }
}

/* Precompute C[6*a + {00,11,22,01,02,12}] = sum_{g=0..3} dN_{g,a} dN_{g,a}' for fast affine diagonal */
FS_INLINE void fs_tet10_diag_cmat(const FS_REAL *dN4, FS_REAL *C60)
{
    int a, g;
    for (a = 0; a < 10; a++) {
        FS_REAL c00 = 0, c11 = 0, c22 = 0, c01 = 0, c02 = 0, c12 = 0;
        for (g = 0; g < 4; g++) {
            const FS_REAL d0 = dN4[30 * g + 3 * a], d1 = dN4[30 * g + 3 * a + 1], d2 = dN4[30 * g + 3 * a + 2];
            c00 += d0 * d0; c11 += d1 * d1; c22 += d2 * d2;
            c01 += d0 * d1; c02 += d0 * d2; c12 += d1 * d2;
        }
        C60[6 * a + 0] = c00; C60[6 * a + 1] = c11; C60[6 * a + 2] = c22;
        C60[6 * a + 3] = (FS_REAL)2 * c01; C60[6 * a + 4] = (FS_REAL)2 * c02; C60[6 * a + 5] = (FS_REAL)2 * c12;
    }
}

/* Fast exact diagonal for an affine element (constant ji[9], w0): 5x fewer flops than fs_tet10_diag_t */
FS_INLINE void fs_tet10_diag_aff(const FS_REAL *C60, const FS_REAL *ji, FS_REAL w0, FS_REAL lam, FS_REAL mu, FS_REAL *de)
{
    FS_REAL a00[3], a11[3], a22[3], a01[3], a02[3], a12[3];
    const FS_REAL lm = lam + mu;
    int i, a;
    for (i = 0; i < 3; i++) {
        const FS_REAL j0 = ji[i], j1 = ji[3 + i], j2 = ji[6 + i];
        a00[i] = j0 * j0; a11[i] = j1 * j1; a22[i] = j2 * j2;
        a01[i] = j0 * j1; a02[i] = j0 * j2; a12[i] = j1 * j2;
    }
    for (a = 0; a < 10; a++) {
        const FS_REAL *c = C60 + 6 * a;
        const FS_REAL g0 = c[0]*a00[0] + c[1]*a11[0] + c[2]*a22[0] + c[3]*a01[0] + c[4]*a02[0] + c[5]*a12[0];
        const FS_REAL g1 = c[0]*a00[1] + c[1]*a11[1] + c[2]*a22[1] + c[3]*a01[1] + c[4]*a02[1] + c[5]*a12[1];
        const FS_REAL g2 = c[0]*a00[2] + c[1]*a11[2] + c[2]*a22[2] + c[3]*a01[2] + c[4]*a02[2] + c[5]*a12[2];
        const FS_REAL gg = mu * (g0 + g1 + g2);
        de[3 * a + 0] = w0 * (lm * g0 + gg);
        de[3 * a + 1] = w0 * (lm * g1 + gg);
        de[3 * a + 2] = w0 * (lm * g2 + gg);
    }
}

/* de6[6*a + {00,11,22,01,02,12}]: exact 3x3 symmetric nodal diagonal blocks of K_e (curved) */
FS_INLINE void fs_tet10_diag3_t(const FS_REAL *dN4, const FS_REAL *jinv, const FS_REAL *wdet, FS_REAL lam, FS_REAL mu, FS_REAL *de6)
{
    int g, a, i;
    const FS_REAL lm = lam + mu;
    for (i = 0; i < 60; i++) de6[i] = (FS_REAL)0;
    for (g = 0; g < 4; g++) {
        const FS_REAL *dN = dN4 + 30 * g;
        const FS_REAL *ji = jinv + 9 * g;
        const FS_REAL w = wdet[g], wlm = w * lm, wmu = w * mu;
        for (a = 0; a < 10; a++) {
            const FS_REAL d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
            const FS_REAL g0 = d0 * ji[0] + d1 * ji[3] + d2 * ji[6];
            const FS_REAL g1 = d0 * ji[1] + d1 * ji[4] + d2 * ji[7];
            const FS_REAL g2 = d0 * ji[2] + d1 * ji[5] + d2 * ji[8];
            const FS_REAL gg = wmu * (g0 * g0 + g1 * g1 + g2 * g2);
            de6[6 * a + 0] += wlm * g0 * g0 + gg;
            de6[6 * a + 1] += wlm * g1 * g1 + gg;
            de6[6 * a + 2] += wlm * g2 * g2 + gg;
            de6[6 * a + 3] += wlm * g0 * g1;
            de6[6 * a + 4] += wlm * g0 * g2;
            de6[6 * a + 5] += wlm * g1 * g2;
        }
    }
}

/* Fast exact 3x3 symmetric nodal diagonal blocks for an affine element (constant ji[9], w0) */
FS_INLINE void fs_tet10_diag3_aff(const FS_REAL *C60, const FS_REAL *ji, FS_REAL w0, FS_REAL lam, FS_REAL mu, FS_REAL *de6)
{
    const FS_REAL j00 = ji[0], j10 = ji[3], j20 = ji[6];
    const FS_REAL j01 = ji[1], j11 = ji[4], j21 = ji[7];
    const FS_REAL j02 = ji[2], j12 = ji[5], j22 = ji[8];
    const FS_REAL wlm = w0 * (lam + mu), wmu = w0 * mu;
    int a;
    for (a = 0; a < 10; a++) {
        const FS_REAL *c = C60 + 6 * a;
        const FS_REAL c00 = c[0], c11 = c[1], c22 = c[2];
        const FS_REAL c01 = (FS_REAL)0.5 * c[3], c02 = (FS_REAL)0.5 * c[4], c12 = (FS_REAL)0.5 * c[5];
        const FS_REAL t0 = c00 * j00 + c01 * j10 + c02 * j20;
        const FS_REAL t1 = c01 * j00 + c11 * j10 + c12 * j20;
        const FS_REAL t2 = c02 * j00 + c12 * j10 + c22 * j20;
        const FS_REAL g00 = j00 * t0 + j10 * t1 + j20 * t2;
        const FS_REAL g01 = j01 * t0 + j11 * t1 + j21 * t2;
        const FS_REAL g02 = j02 * t0 + j12 * t1 + j22 * t2;
        const FS_REAL u0 = c00 * j01 + c01 * j11 + c02 * j21;
        const FS_REAL u1 = c01 * j01 + c11 * j11 + c12 * j21;
        const FS_REAL u2 = c02 * j01 + c12 * j11 + c22 * j21;
        const FS_REAL g11 = j01 * u0 + j11 * u1 + j21 * u2;
        const FS_REAL g12 = j02 * u0 + j12 * u1 + j22 * u2;
        const FS_REAL v0 = c00 * j02 + c01 * j12 + c02 * j22;
        const FS_REAL v1 = c01 * j02 + c11 * j12 + c12 * j22;
        const FS_REAL v2 = c02 * j02 + c12 * j12 + c22 * j22;
        const FS_REAL g22 = j02 * v0 + j12 * v1 + j22 * v2;
        const FS_REAL gg = wmu * (g00 + g11 + g22);
        de6[6 * a + 0] = wlm * g00 + gg;
        de6[6 * a + 1] = wlm * g11 + gg;
        de6[6 * a + 2] = wlm * g22 + gg;
        de6[6 * a + 3] = wlm * g01;
        de6[6 * a + 4] = wlm * g02;
        de6[6 * a + 5] = wlm * g12;
    }
}

/* ---- 4 elements at once, one per SIMD lane (GCC/Clang vector extension; hosts only) ---- */
#if defined(__GNUC__) && !defined(__OPENCL_VERSION__) && !defined(FS_NO_BATCH4)
#define FS_HAVE_BATCH4 1
typedef double fs_v4 __attribute__((vector_size(32), aligned(8), may_alias));

/* the same in single precision, 8 elements per register: for the applies inside the V cycle */
typedef float fs_v8f __attribute__((vector_size(32), aligned(4), may_alias));
/* LW, MW: lam wdet and mu wdet of Gauss point g */
/* fe = K_e ue for 4 elements (fe overwritten); ue, fe: 30 vectors, lane l = element l.
 * Uses the exact factored GB4 + (GA4 - GB4) reference pullback/pushforward (3-4x fewer reference ops)
 * and symmetric 6-component stress (lower AVX2 register pressure). Exact to machine precision on both
 * affine (STEP 0) and curved (STEP 1) elements. */
#define FS_TET10_VEC_BODY(VEC, REAL, STEP, LW, MW) do { \
    const REAL GB4 = (REAL)4.0 * (REAL)0.1381966011250105; \
    const REAL CB4 = GB4 - (REAL)1.0; \
    const REAL S4  = (REAL)4.0 * ((REAL)0.5854101966249685 - (REAL)0.1381966011250105); \
    VEC rb[9], ps[9]; \
    int i, g = 0; \
    for (i = 0; i < 3; i++) { \
        const VEC u0 = ue[0 + i], u1 = ue[3 + i], u2 = ue[6 + i], u3 = ue[9 + i]; \
        const VEC u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i], u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const VEC b0 = CB4 * u0 + GB4 * (u4 + u6 + u7); \
        rb[3 * i + 0] = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0; \
        rb[3 * i + 1] = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0; \
        rb[3 * i + 2] = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0; \
        ps[3 * i + 0] = ps[3 * i + 1] = ps[3 * i + 2] = u0 - u0; \
    } \
    VEC J00 = jinv[0], J01 = jinv[1], J02 = jinv[2]; \
    VEC J10 = jinv[3], J11 = jinv[4], J12 = jinv[5]; \
    VEC J20 = jinv[6], J21 = jinv[7], J22 = jinv[8]; \
    VEC lw = LW, m2 = MW, two_m2 = (REAL)2.0 * m2; \
    for (g = 0; g < 4; g++) { \
        if (STEP && g > 0) { \
            const VEC *ji = jinv + 9 * g; \
            J00 = ji[0]; J01 = ji[1]; J02 = ji[2]; \
            J10 = ji[3]; J11 = ji[4]; J12 = ji[5]; \
            J20 = ji[6]; J21 = ji[7]; J22 = ji[8]; \
            lw = LW; m2 = MW; two_m2 = (REAL)2.0 * m2; \
        } \
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21; \
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24; \
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27; \
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9; \
        VEC h00, h01, h02, h10, h11, h12, h20, h21, h22; \
        { \
            const VEC r0 = rb[0] + S4 * (ue[ib + 0] - ue[ia + 0]); \
            const VEC r1 = rb[1] + S4 * (ue[ic + 0] - ue[ia + 0]); \
            const VEC r2 = rb[2] + S4 * (ue[id + 0] - ue[ia + 0]); \
            h00 = r0*J00 + r1*J10 + r2*J20; h01 = r0*J01 + r1*J11 + r2*J21; h02 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const VEC r0 = rb[3] + S4 * (ue[ib + 1] - ue[ia + 1]); \
            const VEC r1 = rb[4] + S4 * (ue[ic + 1] - ue[ia + 1]); \
            const VEC r2 = rb[5] + S4 * (ue[id + 1] - ue[ia + 1]); \
            h10 = r0*J00 + r1*J10 + r2*J20; h11 = r0*J01 + r1*J11 + r2*J21; h12 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const VEC r0 = rb[6] + S4 * (ue[ib + 2] - ue[ia + 2]); \
            const VEC r1 = rb[7] + S4 * (ue[ic + 2] - ue[ia + 2]); \
            const VEC r2 = rb[8] + S4 * (ue[id + 2] - ue[ia + 2]); \
            h20 = r0*J00 + r1*J10 + r2*J20; h21 = r0*J01 + r1*J11 + r2*J21; h22 = r0*J02 + r1*J12 + r2*J22; \
        } \
        const VEC tr = lw * (h00 + h11 + h22); \
        const VEC s00 = tr + two_m2 * h00, s11 = tr + two_m2 * h11, s22 = tr + two_m2 * h22; \
        const VEC s01 = m2 * (h01 + h10), s12 = m2 * (h12 + h21), s02 = m2 * (h02 + h20); \
        for (i = 0; i < 3; i++) { \
            const VEC si0 = (i == 0) ? s00 : (i == 1) ? s01 : s02; \
            const VEC si1 = (i == 0) ? s01 : (i == 1) ? s11 : s12; \
            const VEC si2 = (i == 0) ? s02 : (i == 1) ? s12 : s22; \
            const VEC p1 = si0*J00 + si1*J01 + si2*J02; \
            const VEC p2 = si0*J10 + si1*J11 + si2*J12; \
            const VEC p3 = si0*J20 + si1*J21 + si2*J22; \
            const VEC p0 = -(p1 + p2 + p3); \
            ps[3 * i + 0] += p1; ps[3 * i + 1] += p2; ps[3 * i + 2] += p3; \
            const VEC sp0 = S4 * p0, sp1 = S4 * p1, sp2 = S4 * p2, sp3 = S4 * p3; \
            if (g == 0) { fe[0 + i] = sp0; fe[12 + i] = sp1; fe[18 + i] = sp2; fe[21 + i] = sp3; } \
            else if (g == 1) { fe[12 + i] += sp0; fe[3 + i] = sp1; fe[15 + i] = sp2; fe[24 + i] = sp3; } \
            else if (g == 2) { fe[18 + i] += sp0; fe[15 + i] += sp1; fe[6 + i] = sp2; fe[27 + i] = sp3; } \
            else { fe[21 + i] += sp0; fe[24 + i] += sp1; fe[27 + i] += sp2; fe[9 + i] = sp3; } \
        } \
    } \
    for (i = 0; i < 3; i++) { \
        const VEC p1 = ps[3 * i + 0], p2 = ps[3 * i + 1], p3 = ps[3 * i + 2]; \
        const VEC p0 = -(p1 + p2 + p3); \
        fe[0 + i] += CB4 * p0; fe[3 + i] += CB4 * p1; fe[6 + i] += CB4 * p2; fe[9 + i] += CB4 * p3; \
        const VEC t01 = GB4 * (p0 + p1), t12 = GB4 * (p1 + p2), t20 = GB4 * (p2 + p0); \
        fe[12 + i] += t01; fe[27 + i] -= t01; \
        fe[15 + i] += t12; fe[21 + i] -= t12; \
        fe[18 + i] += t20; fe[24 + i] -= t20; \
    } \
} while (0)
FS_INLINE void fs_tet10_apply_b4_aff(const fs_v4 *jinv, const fs_v4 *wdet, double lam, double mu, const fs_v4 *ue, fs_v4 *fe) { FS_TET10_VEC_BODY(fs_v4, double, 0, lam * wdet[g], mu * wdet[g]); }
FS_INLINE void fs_tet10_apply_b4_curv(const fs_v4 *jinv, const fs_v4 *wdet, double lam, double mu, const fs_v4 *ue, fs_v4 *fe) { FS_TET10_VEC_BODY(fs_v4, double, 1, lam * wdet[g], mu * wdet[g]); }
FS_INLINE void fs_tet10_apply_b8f_aff(const fs_v8f *jinv, const fs_v8f *wdet, float lam, float mu, const fs_v8f *ue, fs_v8f *fe) { FS_TET10_VEC_BODY(fs_v8f, float, 0, lam * wdet[g], mu * wdet[g]); }
FS_INLINE void fs_tet10_apply_b8f_curv(const fs_v8f *jinv, const fs_v8f *wdet, float lam, float mu, const fs_v8f *ue, fs_v8f *fe) { FS_TET10_VEC_BODY(fs_v8f, float, 1, lam * wdet[g], mu * wdet[g]); }
#endif

#endif /* FS_TET10_KERNEL_H */
