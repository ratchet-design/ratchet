// Matrix-free C3D10 Total Lagrangian NLGEOM solid mechanics with AVX2 4-wide FP64 & 8-wide FP32
// batched kernels, zero-latency spin-team dispatch, 3x3 node-block diagonal, closed-form SVK coarse
// tangent assembly (CSR + direct float32 BSR3), follower *DLOAD P1..P4 + GRAV, and Cauchy stress.
#include "nl_solid.hpp"
#include "nl_aniso.hpp"
#include "nl_law.hpp"
#include "nl_dynamic.hpp"
#include "nl_elem.hpp"
#include "nl_j2.hpp"
#include "elastic.hpp"
#include "nl_contact.hpp"
#include "nl_spring.hpp"
#include "nl_surface.hpp"
#include "nl_kernel.h"
#include "nodemat.hpp"
#include "spin.hpp"

#include <algorithm>
#include <atomic>
#include <utility>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <set>
#include <unordered_map>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifndef FS_NL_HAVE_SIMD
#error "nl_solid.cpp needs GCC vector types (nl_kernel.h, FS_NL_HAVE_SIMD)"
#endif

namespace fs {
namespace {

static const int EDGE_I[6] = {0, 1, 2, 0, 1, 2};
static const int EDGE_J[6] = {1, 2, 0, 3, 3, 3};

// Rule for the pressure on a 6-node face: 3 points, exact up to degree 2 (weights sum to 0.5). A flat face needs no more;
// on a curved one it is the rule CalculiX uses for C3D10, so nodal loads and reactions agree.
struct TriGp { double xi, eta, w; };
static const int FACE_NGP = 3;
static const TriGp FACE_GP[FACE_NGP] = {
    {1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0},
    {2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0},
    {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0}
};

using gp::det3;

inline void mat3_sym6(const double A[9], const double S[6], double P[9])
{
    for (int i = 0; i < 3; i++) {
        const double a0 = A[3 * i + 0], a1 = A[3 * i + 1], a2 = A[3 * i + 2];
        P[3 * i + 0] = a0 * S[0] + a1 * S[3] + a2 * S[5];
        P[3 * i + 1] = a0 * S[3] + a1 * S[1] + a2 * S[4];
        P[3 * i + 2] = a0 * S[5] + a1 * S[4] + a2 * S[2];
    }
}

inline void sym_C_and_inv(const double F[9], double J, double C[6], double Ci[6])
{
    C[0] = F[0] * F[0] + F[3] * F[3] + F[6] * F[6];
    C[1] = F[1] * F[1] + F[4] * F[4] + F[7] * F[7];
    C[2] = F[2] * F[2] + F[5] * F[5] + F[8] * F[8];
    C[3] = F[0] * F[1] + F[3] * F[4] + F[6] * F[7];
    C[4] = F[1] * F[2] + F[4] * F[5] + F[7] * F[8];
    C[5] = F[0] * F[2] + F[3] * F[5] + F[6] * F[8];
    const double inv_det = 1.0 / (J * J);
    Ci[0] = (C[1] * C[2] - C[4] * C[4]) * inv_det;
    Ci[1] = (C[0] * C[2] - C[5] * C[5]) * inv_det;
    Ci[2] = (C[0] * C[1] - C[3] * C[3]) * inv_det;
    Ci[3] = (C[4] * C[5] - C[3] * C[2]) * inv_det;
    Ci[4] = (C[3] * C[5] - C[0] * C[4]) * inv_det;
    Ci[5] = (C[3] * C[4] - C[1] * C[5]) * inv_det;
}

inline void neg_triple_sym(const double Ci[6], const double dC[6], double out[6])
{
    const double d00 = dC[0], d11 = dC[1], d22 = dC[2], d01 = dC[3], d12 = dC[4], d02 = dC[5];
    const double c00 = Ci[0], c11 = Ci[1], c22 = Ci[2], c01 = Ci[3], c12 = Ci[4], c02 = Ci[5];
    const double t00 = d00 * c00 + d01 * c01 + d02 * c02;
    const double t01 = d00 * c01 + d01 * c11 + d02 * c12;
    const double t02 = d00 * c02 + d01 * c12 + d02 * c22;
    const double t10 = d01 * c00 + d11 * c01 + d12 * c02;
    const double t11 = d01 * c01 + d11 * c11 + d12 * c12;
    const double t12 = d01 * c02 + d11 * c12 + d12 * c22;
    const double t20 = d02 * c00 + d12 * c01 + d22 * c02;
    const double t21 = d02 * c01 + d12 * c11 + d22 * c12;
    const double t22 = d02 * c02 + d12 * c12 + d22 * c22;
    out[0] = -(c00 * t00 + c01 * t10 + c02 * t20);
    out[1] = -(c01 * t01 + c11 * t11 + c12 * t21);
    out[2] = -(c02 * t02 + c12 * t12 + c22 * t22);
    out[3] = -(c00 * t01 + c01 * t11 + c02 * t21);
    out[4] = -(c01 * t02 + c11 * t12 + c12 * t22);
    out[5] = -(c00 * t02 + c01 * t12 + c02 * t22);
}

inline void eval_constitutive_stress(const Model::MatProps &mp, bool nlgeom, const double H[9], const double F[9], double J, double S[6])
{
    if (!nlgeom && !mp.is_hyperelastic) {
        const double tr = mp.lam * (H[0] + H[4] + H[8]);
        S[0] = tr + 2.0 * mp.mu * H[0];
        S[1] = tr + 2.0 * mp.mu * H[4];
        S[2] = tr + 2.0 * mp.mu * H[8];
        S[3] = mp.mu * (H[1] + H[3]);
        S[4] = mp.mu * (H[5] + H[7]);
        S[5] = mp.mu * (H[2] + H[6]);
        return;
    }
    if (mp.is_hyperelastic) {
        double C[6], Ci[6];
        sym_C_and_inv(F, J, C, Ci);
        const double I1 = C[0] + C[1] + C[2];
        const double c_iso = 2.0 * mp.C10 * std::pow(J, -2.0 / 3.0);
        const double c_vol = (2.0 / mp.D1) * J * (J - 1.0);
        const double coef_Ci = c_vol - c_iso * (I1 / 3.0);
        S[0] = c_iso + coef_Ci * Ci[0];
        S[1] = c_iso + coef_Ci * Ci[1];
        S[2] = c_iso + coef_Ci * Ci[2];
        S[3] = coef_Ci * Ci[3];
        S[4] = coef_Ci * Ci[4];
        S[5] = coef_Ci * Ci[5];
        return;
    }
    const double E0 = H[0] + 0.5 * (H[0] * H[0] + H[3] * H[3] + H[6] * H[6]);
    const double E1 = H[4] + 0.5 * (H[1] * H[1] + H[4] * H[4] + H[7] * H[7]);
    const double E2 = H[8] + 0.5 * (H[2] * H[2] + H[5] * H[5] + H[8] * H[8]);
    const double E3 = 0.5 * (H[1] + H[3] + H[0] * H[1] + H[3] * H[4] + H[6] * H[7]);
    const double E4 = 0.5 * (H[5] + H[7] + H[1] * H[2] + H[4] * H[5] + H[7] * H[8]);
    const double E5 = 0.5 * (H[2] + H[6] + H[0] * H[2] + H[3] * H[5] + H[6] * H[8]);
    const double tr = mp.lam * (E0 + E1 + E2);
    S[0] = tr + 2.0 * mp.mu * E0;
    S[1] = tr + 2.0 * mp.mu * E1;
    S[2] = tr + 2.0 * mp.mu * E2;
    S[3] = 2.0 * mp.mu * E3;
    S[4] = 2.0 * mp.mu * E4;
    S[5] = 2.0 * mp.mu * E5;
}

inline void nh_prepare_gp(const Model::MatProps &mp, const double F[9], double J, NhGpCache &c)
{
    double C[6];
    sym_C_and_inv(F, J, C, c.Ci);
    const double I1 = C[0] + C[1] + C[2];
    c.c_iso = 2.0 * mp.C10 * std::pow(J, -2.0 / 3.0);
    c.k1 = I1 / 3.0;
    c.k2 = (1.0 / mp.D1) * J * (2.0 * J - 1.0);
    c.k3 = (2.0 / mp.D1) * J * (J - 1.0) - c.c_iso * c.k1;
}

inline void nh_dP_cached(const NhGpCache &c, bool include_geo, const double F[9], const double S[6], const double dF[9], double dP[9])
{
    const double dC[6] = {
        2.0 * (F[0] * dF[0] + F[3] * dF[3] + F[6] * dF[6]),
        2.0 * (F[1] * dF[1] + F[4] * dF[4] + F[7] * dF[7]),
        2.0 * (F[2] * dF[2] + F[5] * dF[5] + F[8] * dF[8]),
        F[0] * dF[1] + F[3] * dF[4] + F[6] * dF[7] + dF[0] * F[1] + dF[3] * F[4] + dF[6] * F[7],
        F[1] * dF[2] + F[4] * dF[5] + F[7] * dF[8] + dF[1] * F[2] + dF[4] * F[5] + dF[7] * F[8],
        F[0] * dF[2] + F[3] * dF[5] + F[6] * dF[8] + dF[0] * F[2] + dF[3] * F[5] + dF[6] * F[8]
    };
    const double *Ci = c.Ci;
    const double dI1 = dC[0] + dC[1] + dC[2];
    const double t = Ci[0] * dC[0] + Ci[1] * dC[1] + Ci[2] * dC[2]
                   + 2.0 * (Ci[3] * dC[3] + Ci[4] * dC[4] + Ci[5] * dC[5]);
    double dCi[6];
    neg_triple_sym(Ci, dC, dCi);
    const double a_I = -c.c_iso * (t / 3.0);
    const double a_Ci = c.c_iso * (c.k1 * t / 3.0 - dI1 / 3.0) + c.k2 * t;
    const double dS[6] = {
        a_I + a_Ci * Ci[0] + c.k3 * dCi[0],
        a_I + a_Ci * Ci[1] + c.k3 * dCi[1],
        a_I + a_Ci * Ci[2] + c.k3 * dCi[2],
        a_Ci * Ci[3] + c.k3 * dCi[3],
        a_Ci * Ci[4] + c.k3 * dCi[4],
        a_Ci * Ci[5] + c.k3 * dCi[5]
    };
    mat3_sym6(F, dS, dP);
    if (include_geo) {
        double dFS[9];
        mat3_sym6(dF, S, dFS);
        for (int k = 0; k < 9; k++) dP[k] += dFS[k];
    }
}

inline void eval_constitutive_dP(const Model::MatProps &mp, bool nlgeom, bool include_geo,
                                 const double F[9], double J, const double S[6], const double dF[9], double dP[9])
{
    if (!nlgeom && !mp.is_hyperelastic) {
        const double tr = mp.lam * (dF[0] + dF[4] + dF[8]);
        dP[0] = tr + 2.0 * mp.mu * dF[0];
        dP[4] = tr + 2.0 * mp.mu * dF[4];
        dP[8] = tr + 2.0 * mp.mu * dF[8];
        dP[1] = dP[3] = mp.mu * (dF[1] + dF[3]);
        dP[5] = dP[7] = mp.mu * (dF[5] + dF[7]);
        dP[2] = dP[6] = mp.mu * (dF[2] + dF[6]);
        return;
    }
    if (mp.is_hyperelastic) {
        NhGpCache c;
        nh_prepare_gp(mp, F, J, c);
        nh_dP_cached(c, include_geo, F, S, dF, dP);
        return;
    }
    const double dE[6] = {
        F[0] * dF[0] + F[3] * dF[3] + F[6] * dF[6],
        F[1] * dF[1] + F[4] * dF[4] + F[7] * dF[7],
        F[2] * dF[2] + F[5] * dF[5] + F[8] * dF[8],
        0.5 * (F[0] * dF[1] + F[3] * dF[4] + F[6] * dF[7] + dF[0] * F[1] + dF[3] * F[4] + dF[6] * F[7]),
        0.5 * (F[1] * dF[2] + F[4] * dF[5] + F[7] * dF[8] + dF[1] * F[2] + dF[4] * F[5] + dF[7] * F[8]),
        0.5 * (F[0] * dF[2] + F[3] * dF[5] + F[6] * dF[8] + dF[0] * F[2] + dF[3] * F[5] + dF[6] * F[8])
    };
    double dS[6];
    const double tr = mp.lam * (dE[0] + dE[1] + dE[2]);
    dS[0] = tr + 2.0 * mp.mu * dE[0];
    dS[1] = tr + 2.0 * mp.mu * dE[1];
    dS[2] = tr + 2.0 * mp.mu * dE[2];
    dS[3] = 2.0 * mp.mu * dE[3];
    dS[4] = 2.0 * mp.mu * dE[4];
    dS[5] = 2.0 * mp.mu * dE[5];
    mat3_sym6(F, dS, dP);
    if (include_geo) {
        double dFS[9];
        mat3_sym6(dF, S, dFS);
        for (int k = 0; k < 9; k++) dP[k] += dFS[k];
    }
}

inline void inv3(const double F[9], double J, double Fi[9])
{
    const double invJ = 1.0 / J;
    Fi[0] = (F[4] * F[8] - F[5] * F[7]) * invJ;
    Fi[1] = (F[2] * F[7] - F[1] * F[8]) * invJ;
    Fi[2] = (F[1] * F[5] - F[2] * F[4]) * invJ;
    Fi[3] = (F[5] * F[6] - F[3] * F[8]) * invJ;
    Fi[4] = (F[0] * F[8] - F[2] * F[6]) * invJ;
    Fi[5] = (F[2] * F[3] - F[0] * F[5]) * invJ;
    Fi[6] = (F[3] * F[7] - F[4] * F[6]) * invJ;
    Fi[7] = (F[1] * F[6] - F[0] * F[7]) * invJ;
    Fi[8] = (F[0] * F[4] - F[1] * F[3]) * invJ;
}

// Symmetric congruence: out = A * B * A^T where B is symmetric 6-comp (00,11,22,01,12,02)
inline void sym_congruence(const double A[9], const double B[6], double out[6])
{
    double T[9];
    mat3_sym6(A, B, T);
    out[0] = T[0] * A[0] + T[1] * A[1] + T[2] * A[2];
    out[1] = T[3] * A[3] + T[4] * A[4] + T[5] * A[5];
    out[2] = T[6] * A[6] + T[7] * A[7] + T[8] * A[8];
    out[3] = T[0] * A[3] + T[1] * A[4] + T[2] * A[5];
    out[4] = T[3] * A[6] + T[4] * A[7] + T[5] * A[8];
    out[5] = T[0] * A[6] + T[1] * A[7] + T[2] * A[8];
}

inline double hist_size(const double t[6], double unit)
{
    const double a = t[0] - unit, b = t[1] - unit, c = t[2] - unit;
    return std::sqrt(a * a + b * b + c * c + 2.0 * (t[3] * t[3] + t[4] * t[4] + t[5] * t[5]));
}

// J2 isotropic-hardening plasticity return mapping:
// - Small-strain (!nlgeom): standard radial return on eps = sym(grad u)
// - Finite-strain (nlgeom): Simo (1988) CMAME 66 with Cauchy-stress yield & no det-renormalization on Cp_inv
// NLGEOM SVK stress with eigenstrain e0 (xx yy zz xy yz zx): multiplicative split F = Fe Fth with Fth = I + e0, so
// S = det(Fth) Fth^-1 S_svk(Fe) Fth^-1 (for isotropic e0 = eth I this is ccx's (1 + eth) S_svk(F / (1 + eth))).
// s0 (may be null) is a strain-free birth offset taken off S_svk(Fe) first (ccx: emec - prestr, then the same map);
// se (may be null) receives S_svk(Fe) itself, which is how that offset is taken when an element is added.
inline bool eigen_svk_stress(const Model::MatProps &mp, const double F[9], const double e0[6], const double *s0,
                             double S[6], double *se = nullptr, EigSvkGpCache *ec = nullptr)
{
    if (e0[3] == 0.0 && e0[4] == 0.0 && e0[5] == 0.0) {
        // Diagonal Fth (the usual AM case: isotropic or orthotropic shrinkage): Fe = F scaled by column, no inverse.
        const double a0 = 1.0 + e0[0], a1 = 1.0 + e0[1], a2 = 1.0 + e0[2];
        const double jt = a0 * a1 * a2;
        if (!(jt > 1e-12) || !std::isfinite(jt)) return false;
        const double i0 = 1.0 / a0, i1 = 1.0 / a1, i2 = 1.0 / a2;
        double Fe[9], He[9], Se[6];
        for (int i = 0; i < 3; i++) {
            Fe[3 * i + 0] = F[3 * i + 0] * i0;
            Fe[3 * i + 1] = F[3 * i + 1] * i1;
            Fe[3 * i + 2] = F[3 * i + 2] * i2;
        }
        for (int k = 0; k < 9; k++) He[k] = Fe[k];
        He[0] -= 1.0; He[4] -= 1.0; He[8] -= 1.0;
        eval_constitutive_stress(mp, true, He, Fe, det3(Fe), Se);
        if (se) for (int k = 0; k < 6; k++) se[k] = Se[k];
        if (s0) for (int k = 0; k < 6; k++) Se[k] -= s0[k];
        if (ec) { // exact tangent cache, as the general branch below (Fi = diag(1 / a))
            for (int k = 0; k < 9; k++) { ec->Fi[k] = 0.0; ec->Fe[k] = Fe[k]; }
            ec->Fi[0] = i0; ec->Fi[4] = i1; ec->Fi[8] = i2;
            for (int k = 0; k < 6; k++) ec->Se[k] = Se[k];
            ec->jt = jt;
            ec->active = true;
        }
        S[0] = jt * i0 * i0 * Se[0];
        S[1] = jt * i1 * i1 * Se[1];
        S[2] = jt * i2 * i2 * Se[2];
        S[3] = jt * i0 * i1 * Se[3];
        S[4] = jt * i1 * i2 * Se[4];
        S[5] = jt * i0 * i2 * Se[5];
        return true;
    }
    const double a00 = 1.0 + e0[0], a11 = 1.0 + e0[1], a22 = 1.0 + e0[2], a01 = e0[3], a12 = e0[4], a02 = e0[5];
    const double c00 = a11 * a22 - a12 * a12, c01 = a02 * a12 - a01 * a22, c02 = a01 * a12 - a02 * a11;
    const double jt = a00 * c00 + a01 * c01 + a02 * c02;
    if (!(jt > 1e-12) || !std::isfinite(jt)) return false;
    const double ij = 1.0 / jt;
    double Fi[9];
    Fi[0] = c00 * ij; Fi[1] = c01 * ij; Fi[2] = c02 * ij;
    Fi[3] = Fi[1]; Fi[4] = (a00 * a22 - a02 * a02) * ij; Fi[5] = (a01 * a02 - a00 * a12) * ij;
    Fi[6] = Fi[2]; Fi[7] = Fi[5]; Fi[8] = (a00 * a11 - a01 * a01) * ij;
    double Fe[9], He[9], Se[6], M[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            Fe[3 * i + j] = F[3 * i] * Fi[j] + F[3 * i + 1] * Fi[3 + j] + F[3 * i + 2] * Fi[6 + j];
    for (int k = 0; k < 9; k++) He[k] = Fe[k];
    He[0] -= 1.0; He[4] -= 1.0; He[8] -= 1.0;
    eval_constitutive_stress(mp, true, He, Fe, det3(Fe), Se);
    if (se) for (int k = 0; k < 6; k++) se[k] = Se[k];
    if (s0) for (int k = 0; k < 6; k++) Se[k] -= s0[k];
    if (ec) {
        for (int k = 0; k < 9; k++) { ec->Fi[k] = Fi[k]; ec->Fe[k] = Fe[k]; }
        for (int k = 0; k < 6; k++) ec->Se[k] = Se[k];
        ec->jt = jt;
        ec->active = true;
    }
    mat3_sym6(Fi, Se, M);
    S[0] = jt * (M[0] * Fi[0] + M[1] * Fi[3] + M[2] * Fi[6]);
    S[1] = jt * (M[3] * Fi[1] + M[4] * Fi[4] + M[5] * Fi[7]);
    S[2] = jt * (M[6] * Fi[2] + M[7] * Fi[5] + M[8] * Fi[8]);
    S[3] = jt * (M[0] * Fi[1] + M[1] * Fi[4] + M[2] * Fi[7]);
    S[4] = jt * (M[3] * Fi[2] + M[4] * Fi[5] + M[5] * Fi[8]);
    S[5] = jt * (M[0] * Fi[2] + M[1] * Fi[5] + M[2] * Fi[8]);
    return true;
}

// NLGEOM eigenstrain tangent F scale c: the SVK tangent kernel dP = dF S + Ft (C : sym(Ft^T dF)) is fed Ft = c F with
// the residual's S kept as is. The geometric term does not see Ft; the material term is quadratic in it. For an
// isotropic Fth = a I, eigen_svk_stress gives dS = C : sym(F^T dF) / a, so c = a^(-1/2) makes the tangent exact; for
// a general Fth, c = det(Fth)^(-1/6) (the same value in the isotropic case) is the best scalar fit. Tangent only:
// never the residual P = F S, the nodal stress or the stored F.
inline double eig_tan_f_scale(const double e0[6])
{
    if (e0[3] == 0.0 && e0[4] == 0.0 && e0[5] == 0.0) {
        const double a0 = 1.0 + e0[0], a1 = 1.0 + e0[1], a2 = 1.0 + e0[2];
        if (a0 == a1 && a1 == a2) return (a0 > 1e-12) ? (1.0 / std::sqrt(a0)) : 1.0;
        const double jt = a0 * a1 * a2;
        return (jt > 1e-12) ? std::pow(jt, -1.0 / 6.0) : 1.0;
    }
    const double a00 = 1.0 + e0[0], a11 = 1.0 + e0[1], a22 = 1.0 + e0[2];
    const double a01 = e0[3], a12 = e0[4], a02 = e0[5];
    const double jt = a00 * (a11 * a22 - a12 * a12)
                    + a01 * (a02 * a12 - a01 * a22)
                    + a02 * (a01 * a12 - a02 * a11);
    return (jt > 1e-12) ? std::pow(jt, -1.0 / 6.0) : 1.0;
}

// NLGEOM: Am (may be null = identity) maps the total F to the mechanical F_m = F Am (eigenstrain, Am = Fth^-1). The
// return mapping runs on F_m; st.S is the total second Piola-Kirchhoff stress j_A F^-1 tau_m F^-T with
// j_A = 1 / det(Am), so P = F S and Cauchy = tau_m / det(F_m).
// D0 (may be null): strain-free birth offset of a born point (xx yy zz xy yz zx). ccx subtracts the birth Green
// strain, C_m = Am^T C Am - D0, so F_m is then the upper Cholesky factor of C_m (the J2 model only sees C_m and the
// Lagrangian Cp^-1, so any factor gives the same S) and st.S = j_A N tau_m N^T with N = Am F_m^-1 (pc.born).
// elastic: no more yielding, whatever the stress (perturbation steps). H0: at the start of the increment, for a small-strain
// return that follows the strain on its way (j2_return_path).
inline bool eval_plastic_stress(const Model::MatProps &mp, bool nlgeom, const double H[9],
                                const GpState &st_c, GpState &st, PlasticGpCache &pc, const double *Am = nullptr,
                                const double *D0 = nullptr, bool elastic = false, bool loading = false, const double *H0 = nullptr)
{
    static constexpr double SQRT23 = 0.81649658092772603273;
    static constexpr double ON_SURFACE = 1e-5; // loading: a point this near its yield stress has the plastic tangent, for dg = 0
    const double K = mp.lam + (2.0 / 3.0) * mp.mu;
    if (!nlgeom) {
        const YieldCurve *curve = &mp.plastic;
        J2Point<double> o;
        if (!(H0 ? j2_return_path<double>(mp.lam, mp.mu, &curve, H, H0, st_c.eps_p, st_c.eq_p, elastic, loading, o)
                 : j2_return_small<double>(mp.lam, mp.mu, &curve, H, st_c.eps_p, st_c.eq_p, elastic, loading, o))) return false;
        for (int k = 0; k < 6; k++) { st.S[k] = o.S[k]; st.eps_p[k] = o.eps_p[k]; st.Cp_inv[k] = st_c.Cp_inv[k]; pc.n[k] = o.n[k]; }
        st.eq_p = o.eq_p;
        pc.J_e = 1.0;
        pc.j_eig = 1.0;
        pc.active = o.active;
        pc.mu_eff = o.mu;
        pc.lam_eff = o.lam;
        pc.cn = o.cn;
        return true;
    }

    // Finite-strain Simo (1988) CMAME 66, on the mechanical F_m = F Am
    inv3(st.F, st.J, pc.F_inv);
    double Fm[9], Fm_inv[9];
    double Jm = st.J, j_A = 1.0;
    pc.born = (D0 != nullptr);
    if (D0) {
        double FA[9];
        if (Am) {
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    FA[3 * i + j] = st.F[3 * i] * Am[j] + st.F[3 * i + 1] * Am[3 + j] + st.F[3 * i + 2] * Am[6 + j];
            const double dA = det3(Am);
            if (!(dA > 1e-12) || !std::isfinite(dA)) return false;
            j_A = 1.0 / dA;
        } else {
            for (int k = 0; k < 9; k++) FA[k] = st.F[k];
        }
        auto cc = [&](int i, int j) { return FA[i] * FA[j] + FA[3 + i] * FA[3 + j] + FA[6 + i] * FA[6 + j]; };
        const double c00 = cc(0, 0) - D0[0], c11 = cc(1, 1) - D0[1], c22 = cc(2, 2) - D0[2];
        const double c01 = cc(0, 1) - D0[3], c12 = cc(1, 2) - D0[4], c02 = cc(0, 2) - D0[5];
        if (!(c00 > 0.0)) return false;
        const double r00 = std::sqrt(c00), r01 = c01 / r00, r02 = c02 / r00;
        const double q11 = c11 - r01 * r01;
        if (!(q11 > 0.0)) return false;
        const double r11 = std::sqrt(q11), r12 = (c12 - r01 * r02) / r11;
        const double q22 = c22 - r02 * r02 - r12 * r12;
        if (!(q22 > 0.0) || !std::isfinite(q22)) return false;
        const double r22 = std::sqrt(q22);
        Fm[0] = r00; Fm[1] = r01; Fm[2] = r02;
        Fm[3] = 0.0; Fm[4] = r11; Fm[5] = r12;
        Fm[6] = 0.0; Fm[7] = 0.0; Fm[8] = r22;
        Jm = r00 * r11 * r22;
        if (!(Jm > 1e-12)) return false;
        inv3(Fm, Jm, Fm_inv);
        if (Am) {
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    pc.N[3 * i + j] = Am[3 * i] * Fm_inv[j] + Am[3 * i + 1] * Fm_inv[3 + j] + Am[3 * i + 2] * Fm_inv[6 + j];
        } else {
            for (int k = 0; k < 9; k++) pc.N[k] = Fm_inv[k];
        }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                pc.Q[3 * i + j] = st.F[3 * i] * pc.N[j] + st.F[3 * i + 1] * pc.N[3 + j] + st.F[3 * i + 2] * pc.N[6 + j];
    } else if (Am) {
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                Fm[3 * i + j] = st.F[3 * i] * Am[j] + st.F[3 * i + 1] * Am[3 + j] + st.F[3 * i + 2] * Am[6 + j];
        Jm = det3(Fm);
        if (!(Jm > 1e-12) || !std::isfinite(Jm)) return false;
        j_A = st.J / Jm;
        inv3(Fm, Jm, Fm_inv);
    } else {
        for (int k = 0; k < 9; k++) { Fm[k] = st.F[k]; Fm_inv[k] = pc.F_inv[k]; }
    }
    pc.J_e = Jm;
    pc.j_eig = j_A;
    double b_tr[6];
    sym_congruence(Fm, st_c.Cp_inv, b_tr);
    const double jm23 = std::pow(Jm, -2.0 / 3.0);
    for (int k = 0; k < 6; k++) pc.bbar_tr[k] = jm23 * b_tr[k];
    const double Ib = pc.bbar_tr[0] + pc.bbar_tr[1] + pc.bbar_tr[2];
    pc.I_bbar = Ib;
    const double Ib3 = Ib / 3.0;
    const double s_tr[6] = {
        mp.mu * (pc.bbar_tr[0] - Ib3),
        mp.mu * (pc.bbar_tr[1] - Ib3),
        mp.mu * (pc.bbar_tr[2] - Ib3),
        mp.mu * pc.bbar_tr[3],
        mp.mu * pc.bbar_tr[4],
        mp.mu * pc.bbar_tr[5]
    };
    const double p = 0.5 * K * (Jm * Jm - 1.0);
    const double snorm = std::sqrt(s_tr[0] * s_tr[0] + s_tr[1] * s_tr[1] + s_tr[2] * s_tr[2]
                                 + 2.0 * (s_tr[3] * s_tr[3] + s_tr[4] * s_tr[4] + s_tr[5] * s_tr[5]));
    const double sy_n = eval_hardening_sy(mp.plastic, st_c.eq_p);
    const double f_tr = snorm - SQRT23 * Jm * sy_n;
    for (int k = 0; k < 6; k++) st.eps_p[k] = st_c.eps_p[k];
    auto in_rounding = [&]() {
        double f2 = 0.0;
        for (int k = 0; k < 9; k++) f2 += Fm[k] * Fm[k];
        return f_tr <= HIST_EPS * (mp.mu * jm23 * f2 * hist_size(st_c.Cp_inv, 1.0) + Jm * sy_n);
    };
    if (elastic || f_tr <= YIELD_BAND * Jm * sy_n || !(snorm > 0.0) || in_rounding()) {
        pc.active = false;
        pc.tau[0] = p + s_tr[0]; pc.tau[1] = p + s_tr[1]; pc.tau[2] = p + s_tr[2];
        pc.tau[3] = s_tr[3];     pc.tau[4] = s_tr[4];     pc.tau[5] = s_tr[5];
        sym_congruence(pc.born ? pc.N : pc.F_inv, pc.tau, st.S);
        if (Am) for (int k = 0; k < 6; k++) st.S[k] *= j_A;
        for (int k = 0; k < 6; k++) st.Cp_inv[k] = st_c.Cp_inv[k];
        st.eq_p = st_c.eq_p;
        const double mu_b = (mp.mu / 3.0) * Ib;
        double dg = 0.0, sy = sy_n, Hslope = 0.0;
        if (loading && f_tr >= -ON_SURFACE * Jm * sy_n && solve_j2_return(mp.plastic, st_c.eq_p, std::max(snorm, SQRT23 * Jm * sy_n), mu_b, Jm, dg, sy, Hslope)) {
            for (int k = 0; k < 6; k++) pc.n[k] = s_tr[k] / snorm;
            pc.active = true;
            pc.dg = pc.beta = 0.0;
            pc.mu_bar = mu_b;
            pc.denom_inv = 1.0 / (2.0 * mu_b + (2.0 / 3.0) * Jm * Hslope);
            pc.J_sy = SQRT23 * Jm * sy;
        }
        return true;
    }
    const double mu_bar = (mp.mu / 3.0) * Ib;
    double dg = 0.0, sy = sy_n, Hslope = 0.0;
    if (!solve_j2_return(mp.plastic, st_c.eq_p, snorm, mu_bar, Jm, dg, sy, Hslope)) return false;
    const double denom = 2.0 * mu_bar + (2.0 / 3.0) * Jm * Hslope;
    if (!(denom > 1e-12 * mu_bar)) return false;
    const double inv_sn = 1.0 / snorm;
    for (int k = 0; k < 6; k++) pc.n[k] = s_tr[k] * inv_sn;
    const double beta = (2.0 * mu_bar * dg) * inv_sn;
    const double s_fac = 1.0 - beta;
    pc.active = true;
    pc.dg = dg;
    pc.mu_bar = mu_bar;
    pc.beta = beta;
    pc.denom_inv = 1.0 / denom;
    pc.J_sy = SQRT23 * Jm * sy;
    pc.tau[0] = p + s_fac * s_tr[0]; pc.tau[1] = p + s_fac * s_tr[1]; pc.tau[2] = p + s_fac * s_tr[2];
    pc.tau[3] = s_fac * s_tr[3];     pc.tau[4] = s_fac * s_tr[4];     pc.tau[5] = s_fac * s_tr[5];
    sym_congruence(pc.born ? pc.N : pc.F_inv, pc.tau, st.S);
    if (Am) for (int k = 0; k < 6; k++) st.S[k] *= j_A;
    const double b_drop = (2.0 / 3.0) * dg * Ib;
    double bbar_e[6];
    for (int k = 0; k < 6; k++) bbar_e[k] = pc.bbar_tr[k] - b_drop * pc.n[k];
    sym_congruence(Fm_inv, bbar_e, st.Cp_inv);
    const double jp23 = 1.0 / jm23;
    for (int k = 0; k < 6; k++) st.Cp_inv[k] *= jp23;
    st.eq_p = st_c.eq_p + SQRT23 * dg;
    return true;
}

// The record of a point at the end of its yielding becomes the one of the same point as it unloads
inline void unload(PlasticGpCache &pc, bool nlgeom)
{
    if (nlgeom && pc.active)
        for (int k = 0; k < 6; k++) pc.bbar_tr[k] -= (2.0 / 3.0) * pc.dg * pc.I_bbar * pc.n[k];
    pc.active = false;
}

inline void eval_plastic_dP(const Model::MatProps &mp, bool nlgeom, bool include_geo, bool spd_reg,
                            const PlasticGpCache &pc, const double dF[9], double dP[9])
{
    if (!nlgeom) {
        const double d00 = dF[0], d11 = dF[4], d22 = dF[8];
        const double d01 = 0.5 * (dF[1] + dF[3]);
        const double d12 = 0.5 * (dF[5] + dF[7]);
        const double d02 = 0.5 * (dF[2] + dF[6]);
        if (!pc.active) {
            const double tr = mp.lam * (d00 + d11 + d22);
            dP[0] = tr + 2.0 * mp.mu * d00;
            dP[4] = tr + 2.0 * mp.mu * d11;
            dP[8] = tr + 2.0 * mp.mu * d22;
            dP[1] = dP[3] = 2.0 * mp.mu * d01;
            dP[5] = dP[7] = 2.0 * mp.mu * d12;
            dP[2] = dP[6] = 2.0 * mp.mu * d02;
            return;
        }
        const double cn = spd_reg ? std::min(pc.cn, 0.98 * 2.0 * pc.mu_eff) : pc.cn;
        const double tr = pc.lam_eff * (d00 + d11 + d22);
        const double nd = pc.n[0] * d00 + pc.n[1] * d11 + pc.n[2] * d22
                        + 2.0 * (pc.n[3] * d01 + pc.n[4] * d12 + pc.n[5] * d02);
        const double cnd = cn * nd;
        dP[0] = tr + 2.0 * pc.mu_eff * d00 - cnd * pc.n[0];
        dP[4] = tr + 2.0 * pc.mu_eff * d11 - cnd * pc.n[1];
        dP[8] = tr + 2.0 * pc.mu_eff * d22 - cnd * pc.n[2];
        dP[1] = dP[3] = 2.0 * pc.mu_eff * d01 - cnd * pc.n[3];
        dP[5] = dP[7] = 2.0 * pc.mu_eff * d12 - cnd * pc.n[4];
        dP[2] = dP[6] = 2.0 * pc.mu_eff * d02 - cnd * pc.n[5];
        return;
    }

    // Finite-strain Simo (1988) exact consistent tangent: l = dF * F^{-1}
    // Born point (pc.born): X = dF N and the symmetric l = sym(Q^T X) = F_m^-T (dC_m / 2) F_m^-1 (the rotation part
    // of dF_m F_m^-1 does not change S); then dP = j (X tau + Q (dtau - l tau - tau l)) N^T.
    const double *Fi = pc.F_inv;
    double l[9], X[9];
    if (pc.born) {
        const double *Nb = pc.N, *Qb = pc.Q;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                X[3 * i + j] = dF[3 * i] * Nb[j] + dF[3 * i + 1] * Nb[3 + j] + dF[3 * i + 2] * Nb[6 + j];
        double T[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                T[3 * i + j] = Qb[i] * X[j] + Qb[3 + i] * X[3 + j] + Qb[6 + i] * X[6 + j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) l[3 * i + j] = 0.5 * (T[3 * i + j] + T[3 * j + i]);
    } else {
        for (int i = 0; i < 3; i++) {
            const double a0 = dF[3 * i + 0], a1 = dF[3 * i + 1], a2 = dF[3 * i + 2];
            l[3 * i + 0] = a0 * Fi[0] + a1 * Fi[3] + a2 * Fi[6];
            l[3 * i + 1] = a0 * Fi[1] + a1 * Fi[4] + a2 * Fi[7];
            l[3 * i + 2] = a0 * Fi[2] + a1 * Fi[5] + a2 * Fi[8];
        }
    }
    const double trl = l[0] + l[4] + l[8];
    const double K = mp.lam + (2.0 / 3.0) * mp.mu;
    const double dp = K * pc.J_e * pc.J_e * trl; // mechanical J_e (= J without eigenstrain)

    const double *b = pc.bbar_tr;
    double lb[9];
    mat3_sym6(l, b, lb);
    const double m23_trl = (-2.0 / 3.0) * trl;
    const double db[6] = {
        2.0 * lb[0] + m23_trl * b[0],
        2.0 * lb[4] + m23_trl * b[1],
        2.0 * lb[8] + m23_trl * b[2],
        lb[1] + lb[3] + m23_trl * b[3],
        lb[5] + lb[7] + m23_trl * b[4],
        lb[2] + lb[6] + m23_trl * b[5]
    };
    const double dI = db[0] + db[1] + db[2];
    const double dI3 = dI / 3.0;
    double ds[6] = {
        mp.mu * (db[0] - dI3),
        mp.mu * (db[1] - dI3),
        mp.mu * (db[2] - dI3),
        mp.mu * db[3],
        mp.mu * db[4],
        mp.mu * db[5]
    };
    if (pc.active) {
        const double *n = pc.n;
        const double nds = n[0] * ds[0] + n[1] * ds[1] + n[2] * ds[2]
                         + 2.0 * (n[3] * ds[3] + n[4] * ds[4] + n[5] * ds[5]);
        const double dmu_bar = (mp.mu / 3.0) * dI;
        const double ddg = (nds - 2.0 * pc.dg * dmu_bar - (spd_reg ? 0.0 : pc.J_sy * trl)) * pc.denom_inv;
        const double s_fac = 1.0 - pc.beta;
        double n_coef = pc.beta * nds - 2.0 * pc.dg * dmu_bar - 2.0 * pc.mu_bar * ddg;
        if (spd_reg) n_coef = std::max(n_coef, -0.95 * s_fac * nds);
        for (int k = 0; k < 6; k++) ds[k] = s_fac * ds[k] + n_coef * n[k];
    }
    const double dtau[6] = {ds[0] + dp, ds[1] + dp, ds[2] + dp, ds[3], ds[4], ds[5]};
    const double *t = pc.tau;
    if (pc.born) {
        double lt[9], Hm[9], Y[9];
        mat3_sym6(l, t, lt); // l tau; tau l = (l tau)^T
        const double dt9[9] = {dtau[0], dtau[3], dtau[5], dtau[3], dtau[1], dtau[4], dtau[5], dtau[4], dtau[2]};
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) Hm[3 * i + j] = dt9[3 * i + j] - lt[3 * i + j] - lt[3 * j + i];
        const double *Qb = pc.Q, *Nb = pc.N;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                Y[3 * i + j] = Qb[3 * i] * Hm[j] + Qb[3 * i + 1] * Hm[3 + j] + Qb[3 * i + 2] * Hm[6 + j];
        if (include_geo) {
            double Xt[9];
            mat3_sym6(X, t, Xt);
            for (int k = 0; k < 9; k++) Y[k] += Xt[k];
        }
        const double je = pc.j_eig;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                dP[3 * i + j] = je * (Y[3 * i] * Nb[3 * j] + Y[3 * i + 1] * Nb[3 * j + 1] + Y[3 * i + 2] * Nb[3 * j + 2]);
        return;
    }
    const double t00 = t[0], t11 = t[1], t22 = t[2], t01 = t[3], t12 = t[4], t02 = t[5];
    double M[9];
    M[0] = dtau[0] - (t00 * l[0] + t01 * l[1] + t02 * l[2]);
    M[1] = dtau[3] - (t00 * l[3] + t01 * l[4] + t02 * l[5]);
    M[2] = dtau[5] - (t00 * l[6] + t01 * l[7] + t02 * l[8]);
    M[3] = dtau[3] - (t01 * l[0] + t11 * l[1] + t12 * l[2]);
    M[4] = dtau[1] - (t01 * l[3] + t11 * l[4] + t12 * l[5]);
    M[5] = dtau[4] - (t01 * l[6] + t11 * l[7] + t12 * l[8]);
    M[6] = dtau[5] - (t02 * l[0] + t12 * l[1] + t22 * l[2]);
    M[7] = dtau[4] - (t02 * l[3] + t12 * l[4] + t22 * l[5]);
    M[8] = dtau[2] - (t02 * l[6] + t12 * l[7] + t22 * l[8]);
    if (!include_geo) {
        double lt[9];
        mat3_sym6(l, t, lt);
        for (int k = 0; k < 9; k++) M[k] -= lt[k];
    }
    const double je = pc.j_eig; // P = j_eig tau_m F^-T
    for (int i = 0; i < 3; i++) {
        const double m0 = je * M[3 * i + 0], m1 = je * M[3 * i + 1], m2 = je * M[3 * i + 2];
        dP[3 * i + 0] = m0 * Fi[0] + m1 * Fi[1] + m2 * Fi[2];
        dP[3 * i + 1] = m0 * Fi[3] + m1 * Fi[4] + m2 * Fi[5];
        dP[3 * i + 2] = m0 * Fi[6] + m1 * Fi[7] + m2 * Fi[8];
    }
}

// Compute exact 29-double spatial tangent state for one J2 plastic GP (small-strain or Simo-1988 finite-strain):
//   sp[0..8]   = J_cur = jinv * F^{-1} (or jinv when !nlgeom)
//   sp[9..14]  = b_tilde (sym: 00, 11, 22, 01, 12, 02)
//   sp[15]     = c1,  sp[16] = m3
//   sp[17..22] = m_tilde (sym: 00, 11, 22, 01, 12, 02; zero if elastic GP)
//   sp[23..28] = n       (sym: 00, 11, 22, 01, 12, 02; zero if elastic GP)
// Exact pushforward:
//   w*M = (l - (2/3)*tr(l)*I)*b_tilde + (c1*tr(l) - (2/3)*(b_tilde:l))*I + m3*l^T + (m_tilde:l)*n.
// NLGEOM with eigenstrain: sp[0..8] keeps the total F^-1 (l = dF F^-1 = dF_m F_m^-1), the weight is w j_eig and
// the volumetric terms use the mechanical J_e.
inline void plastic_gp_spatial(const Model::MatProps &mp, bool nlgeom, const double *ji, double w_ref,
                               const PlasticGpCache &pc, double sp[29])
{
    double w = w_ref;
    if (!nlgeom) {
        for (int k = 0; k < 9; k++) sp[k] = ji[k];
        const double lam_e = pc.active ? pc.lam_eff : mp.lam;
        const double mu_e  = pc.active ? pc.mu_eff  : mp.mu;
        const double wmu = w * mu_e;
        sp[9] = wmu; sp[10] = wmu; sp[11] = wmu;
        sp[12] = 0.0; sp[13] = 0.0; sp[14] = 0.0;
        sp[15] = w * lam_e + (4.0 / 3.0) * wmu;
        sp[16] = wmu;
        if (pc.active) {
            const double mwcn = -w * pc.cn;
            for (int k = 0; k < 6; k++) {
                sp[17 + k] = mwcn * pc.n[k];
                sp[23 + k] = pc.n[k];
            }
        } else {
            for (int k = 17; k < 29; k++) sp[k] = 0.0;
        }
        return;
    }

    const double *Fi = pc.F_inv;
    for (int r = 0; r < 3; r++) {
        const double j0 = ji[3 * r + 0], j1 = ji[3 * r + 1], j2 = ji[3 * r + 2];
        sp[3 * r + 0] = j0 * Fi[0] + j1 * Fi[3] + j2 * Fi[6];
        sp[3 * r + 1] = j0 * Fi[1] + j1 * Fi[4] + j2 * Fi[7];
        sp[3 * r + 2] = j0 * Fi[2] + j1 * Fi[5] + j2 * Fi[8];
    }
    w = w_ref * pc.j_eig;
    const double s_fac = pc.active ? (1.0 - pc.beta) : 1.0;
    const double ws_mu = w * s_fac * mp.mu;
    const double *b = pc.bbar_tr;
    for (int k = 0; k < 6; k++) sp[9 + k] = ws_mu * b[k];
    const double K = mp.lam + (2.0 / 3.0) * mp.mu;
    const double J2 = pc.J_e * pc.J_e;
    const double p = 0.5 * K * (J2 - 1.0);
    sp[15] = w * (K * J2) + (2.0 / 9.0) * ws_mu * pc.I_bbar;
    sp[16] = (1.0 / 3.0) * ws_mu * pc.I_bbar - w * p;
    if (!pc.active) {
        for (int k = 17; k < 29; k++) sp[k] = 0.0;
        return;
    }
    const double *n = pc.n;
    const double two_mub_d = 2.0 * pc.mu_bar * pc.denom_inv;
    const double c_nds = pc.beta - two_mub_d;
    const double c_dI = (-2.0 / 3.0) * mp.mu * pc.dg * (1.0 - two_mub_d);
    const double c_trl = two_mub_d * pc.J_sy;
    const double A00 = 2.0 * (n[0] * b[0] + n[3] * b[3] + n[5] * b[5]);
    const double A11 = 2.0 * (n[3] * b[3] + n[1] * b[1] + n[4] * b[4]);
    const double A22 = 2.0 * (n[5] * b[5] + n[4] * b[4] + n[2] * b[2]);
    const double A01 = n[0] * b[3] + n[3] * b[1] + n[5] * b[4] + b[0] * n[3] + b[3] * n[1] + b[5] * n[4];
    const double A12 = n[3] * b[5] + n[1] * b[4] + n[4] * b[2] + b[3] * n[5] + b[1] * n[4] + b[4] * n[2];
    const double A02 = n[0] * b[5] + n[3] * b[4] + n[5] * b[2] + b[0] * n[5] + b[3] * n[4] + b[5] * n[2];
    const double nb_dot = 0.5 * (A00 + A11 + A22);
    const double mu_cnds = mp.mu * c_nds;
    const double two_cdI = 2.0 * c_dI;
    const double c_I = c_trl - (2.0 / 3.0) * (mu_cnds * nb_dot + c_dI * pc.I_bbar);
    sp[17] = w * (mu_cnds * A00 + two_cdI * b[0] + c_I);
    sp[18] = w * (mu_cnds * A11 + two_cdI * b[1] + c_I);
    sp[19] = w * (mu_cnds * A22 + two_cdI * b[2] + c_I);
    sp[20] = w * (mu_cnds * A01 + two_cdI * b[3]);
    sp[21] = w * (mu_cnds * A12 + two_cdI * b[4]);
    sp[22] = w * (mu_cnds * A02 + two_cdI * b[5]);
    for (int k = 0; k < 6; k++) sp[23 + k] = n[k];
}

// Point g of the compact state of plastic_elem_small as the 29 vectors of plastic_gp_spatial
template <typename V> inline void nl_plastic_small_to_spatial(const V *v, int g, V *sp)
{
    const V *p = v + 18 + 9 * g, zero = v[0] - v[0];
    for (int k = 0; k < 9; k++) sp[k] = v[k];
    for (int k = 0; k < 3; k++) { sp[9 + k] = p[1]; sp[12 + k] = zero; }
    sp[15] = p[0] + (p[1] + p[1] + p[1] + p[1]) / 3;
    sp[16] = p[1];
    for (int k = 0; k < 6; k++) { sp[17 + k] = -p[2] * p[3 + k]; sp[23 + k] = p[3 + k]; }
}

// Compute sign-aligned Rayleigh-matched 1-GP smoother average sm[29] from 4-GP spatial states sp4[4][29].
inline void plastic_elem_sm_avg(const double sp4[4][29], const PlasticGpCache *elem_pl, double sm[29])
{
    for (int k = 0; k < 17; k++)
        sm[k] = 0.25 * (sp4[0][k] + sp4[1][k] + sp4[2][k] + sp4[3][k]);
    int g0 = -1;
    for (int g = 0; g < 4; g++) {
        if (elem_pl[g].active) { g0 = g; break; }
    }
    if (g0 < 0) {
        for (int k = 17; k < 29; k++) sm[k] = 0.0;
        return;
    }
    auto dot6 = [](const double *a, const double *b) {
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + 2.0 * (a[3]*b[3] + a[4]*b[4] + a[5]*b[5]);
    };
    const double *nref = &sp4[g0][23];
    double sgn[4] = {0.0, 0.0, 0.0, 0.0};
    double nsum[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int g = 0; g < 4; g++) {
        if (!elem_pl[g].active) continue;
        sgn[g] = (dot6(&sp4[g][23], nref) < 0.0) ? -1.0 : 1.0;
        for (int k = 0; k < 6; k++) nsum[k] += sgn[g] * sp4[g][23 + k];
    }
    const double nnorm = std::sqrt(dot6(nsum, nsum));
    if (!(nnorm > 1e-12)) {
        for (int k = 17; k < 29; k++) sm[k] = 0.0;
        return;
    }
    const double inv_nn = 1.0 / nnorm;
    for (int k = 0; k < 6; k++) sm[23 + k] = nsum[k] * inv_nn;
    for (int k = 0; k < 6; k++) sm[17 + k] = 0.0;
    for (int g = 0; g < 4; g++) {
        if (!elem_pl[g].active) continue;
        const double pg = sgn[g] * dot6(&sp4[g][23], &sm[23]);
        const double wf = 0.25 * pg * sgn[g];
        for (int k = 0; k < 6; k++) sm[17 + k] += wf * sp4[g][17 + k];
    }
}

// The same for a straight element with small deflection, v[54] as SimdGroup::pl_small keeps it. True when a point yields.
// The smoother has the mean of (lam, mu) and one direction N with the stiffness that the points lose along it.
template <class V>
inline bool plastic_elem_small(const V ji[9], const V wd[4], const J2Point<V> pt[4], V v[54])
{
    const V zero = V{}, one = zero + 1.0;
    for (int k = 0; k < 9; k++) v[k] = ji[k];
    for (int k = 9; k < 18; k++) v[k] = zero;
    V nref[6] = {zero, zero, zero, zero, zero, zero}, nsum[6] = {zero, zero, zero, zero, zero, zero}, seen = zero;
    for (int g = 0; g < 4; g++) {
        const J2Point<V> &o = pt[g];
        V *p = v + 18 + 9 * g;
        p[0] = wd[g] * o.lam;
        p[1] = wd[g] * o.mu;
        p[2] = wd[g] * o.cn;
        for (int k = 0; k < 6; k++) p[3 + k] = o.n[k];
        v[9] += 0.25 * p[0];
        v[10] += 0.25 * p[1];
        for (int k = 0; k < 6; k++) nref[k] = j2_sel(seen > zero, nref[k], o.n[k]); // the first point that yields
        seen = j2_sel(o.active, one, seen);
        const V s = j2_sel(j2_dot(o.n, nref) < zero, -one, one);
        for (int k = 0; k < 6; k++) nsum[k] += s * o.n[k];
    }
    if (!j2_any(seen > zero)) return false;
    const V nn = j2_sqrt(j2_dot(nsum, nsum));
    const auto ok = nn > zero + 1e-12;
    const V inv = one / j2_sel(ok, nn, one);
    for (int k = 0; k < 6; k++) v[12 + k] = j2_sel(ok, nsum[k] * inv, zero);
    for (int g = 0; g < 4; g++) {
        const V q = j2_dot(pt[g].n, v + 12);
        v[11] += 0.25 * q * q * v[18 + 9 * g + 2];
    }
    return true;
}

inline void eval_gp_dP(const Model::MatProps &mp, bool nlgeom, bool include_geo, bool spd_reg,
                       const GpState &st, const NhGpCache *nhp, const PlasticGpCache *plp,
                       const double dF[9], double dP[9], const EigSvkGpCache *ep = nullptr)
{
    if (ep && ep->active && nlgeom && !mp.has_plastic && !mp.is_hyperelastic) {
        // dP = jt dPe(dF Fi) Fi (Fi symmetric)
        const double *Fi = ep->Fi;
        double dFe[9], dPe[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                dFe[3 * i + j] = dF[3 * i] * Fi[j] + dF[3 * i + 1] * Fi[3 + j] + dF[3 * i + 2] * Fi[6 + j];
        eval_constitutive_dP(mp, true, include_geo, ep->Fe, 1.0, ep->Se, dFe, dPe);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                dP[3 * i + j] = ep->jt * (dPe[3 * i] * Fi[j] + dPe[3 * i + 1] * Fi[3 + j] + dPe[3 * i + 2] * Fi[6 + j]);
        return;
    }
    if (mp.has_plastic && plp) {
        eval_plastic_dP(mp, nlgeom, include_geo, spd_reg, *plp, dF, dP);
    } else if (mp.is_hyperelastic && nhp) {
        nh_dP_cached(*nhp, include_geo, st.F, st.S, dF, dP);
    } else {
        eval_constitutive_dP(mp, nlgeom, include_geo, st.F, st.J, st.S, dF, dP);
    }
}

// Rotate 3x3 row-major block B by Qa^T * B * Qb where Q is column-major [e1, e2, e3]
inline void rot_blk_nl(const double *Qa, const double *B, const double *Qb, double *out)
{
    double T[9];
    for (int i = 0; i < 3; i++) {
        const double b0 = B[3 * i + 0], b1 = B[3 * i + 1], b2 = B[3 * i + 2];
        for (int j = 0; j < 3; j++)
            T[3 * i + j] = b0 * Qb[3 * j + 0] + b1 * Qb[3 * j + 1] + b2 * Qb[3 * j + 2];
    }
    for (int i = 0; i < 3; i++) {
        const double q0 = Qa[3 * i + 0], q1 = Qa[3 * i + 1], q2 = Qa[3 * i + 2];
        for (int j = 0; j < 3; j++)
            out[3 * i + j] = q0 * T[0 + j] + q1 * T[3 + j] + q2 * T[6 + j];
    }
}

inline void rot_sym6_nl(const double *Q, const double *d6, double *out6)
{
    const double B[9] = {
        d6[0], d6[3], d6[5],
        d6[3], d6[1], d6[4],
        d6[5], d6[4], d6[2]
    };
    double R[9];
    rot_blk_nl(Q, B, Q, R);
    out6[0] = R[0];
    out6[1] = R[4];
    out6[2] = R[8];
    out6[3] = 0.5 * (R[1] + R[3]);
    out6[4] = 0.5 * (R[5] + R[7]);
    out6[5] = 0.5 * (R[2] + R[6]);
}

inline void q_to_u_nl(const double *Q, double q0, double q1, double q2, double *u)
{
    u[0] = Q[0] * q0 + Q[3] * q1 + Q[6] * q2;
    u[1] = Q[1] * q0 + Q[4] * q1 + Q[7] * q2;
    u[2] = Q[2] * q0 + Q[5] * q1 + Q[8] * q2;
}

inline void u_to_q_nl(const double *Q, double u0, double u1, double u2, double *q)
{
    q[0] = Q[0] * u0 + Q[1] * u1 + Q[2] * u2;
    q[1] = Q[3] * u0 + Q[4] * u1 + Q[5] * u2;
    q[2] = Q[6] * u0 + Q[7] * u1 + Q[8] * u2;
}

inline void q_to_u_f32(const double *Q, float q0, float q1, float q2, float *u)
{
    u[0] = (float)Q[0] * q0 + (float)Q[3] * q1 + (float)Q[6] * q2;
    u[1] = (float)Q[1] * q0 + (float)Q[4] * q1 + (float)Q[7] * q2;
    u[2] = (float)Q[2] * q0 + (float)Q[5] * q1 + (float)Q[8] * q2;
}

inline void u_to_q_f32(const double *Q, float u0, float u1, float u2, float *q)
{
    q[0] = (float)Q[0] * u0 + (float)Q[1] * u1 + (float)Q[2] * u2;
    q[1] = (float)Q[3] * u0 + (float)Q[4] * u1 + (float)Q[5] * u2;
    q[2] = (float)Q[6] * u0 + (float)Q[7] * u1 + (float)Q[8] * u2;
}

inline void term_block_nl(const Model &m, const double *ke, int nd, int a, const Term &ta, int b, const Term &tb, double *blk)
{
    term_block(m, ke, nd, a, ta, b, tb, blk);
    if (m.has_transform) {
        double tmp[9];
        rot_blk_nl(&m.node_Q[9 * (size_t)ta.q], blk, &m.node_Q[9 * (size_t)tb.q], tmp);
        for (int i = 0; i < 9; i++) blk[i] = tmp[i];
    }
}

// Gauss-point displacement gradients H of element e from nodal displacements, in the scalar residual's rb/S4 form
// (bitwise the same H as eval_residual's per-Gauss-point path).
inline void nl_elem_gp_H(const Model &m, const double *up, int e, bool is_curv, double H[4][9])
{
    const double GB4 = 4.0 * 0.1381966011250105;
    const double CB4 = GB4 - 1.0;
    const double S4  = 4.0 * (0.5854101966249685 - 0.1381966011250105);
    const int *c = &m.tets[10 * (size_t)e];
    double ue[30], rb[9];
    for (int a = 0; a < 10; a++) {
        const double *u = up + 3 * (size_t)c[a];
        ue[3 * a + 0] = u[0]; ue[3 * a + 1] = u[1]; ue[3 * a + 2] = u[2];
    }
    for (int i = 0; i < 3; i++) {
        const double b0 = CB4 * ue[0 + i] + GB4 * (ue[12 + i] + ue[18 + i] + ue[21 + i]);
        rb[3 * i + 0] = (CB4 * ue[3 + i] + GB4 * (ue[12 + i] + ue[15 + i] + ue[24 + i])) - b0;
        rb[3 * i + 1] = (CB4 * ue[6 + i] + GB4 * (ue[15 + i] + ue[18 + i] + ue[27 + i])) - b0;
        rb[3 * i + 2] = (CB4 * ue[9 + i] + GB4 * (ue[21 + i] + ue[24 + i] + ue[27 + i])) - b0;
    }
    const double *ji_e = &m.jinv[36 * (size_t)e];
    for (int g = 0; g < 4; g++) {
        const double *ji = is_curv ? (ji_e + 9 * g) : ji_e;
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21;
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24;
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27;
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9;
        for (int i = 0; i < 3; i++) {
            const double r0 = rb[3 * i + 0] + S4 * (ue[ib + i] - ue[ia + i]);
            const double r1 = rb[3 * i + 1] + S4 * (ue[ic + i] - ue[ia + i]);
            const double r2 = rb[3 * i + 2] + S4 * (ue[id + i] - ue[ia + i]);
            H[g][3 * i + 0] = r0 * ji[0] + r1 * ji[3] + r2 * ji[6];
            H[g][3 * i + 1] = r0 * ji[1] + r1 * ji[4] + r2 * ji[7];
            H[g][3 * i + 2] = r0 * ji[2] + r1 * ji[5] + r2 * ji[8];
        }
    }
}

#ifdef FS_NL_HAVE_SIMD
// Four straight elements at once with isotropic elasticity or *PLASTIC and small deflection: NlSolidProblem::lean_elem in lanes
struct LeanSmall4 {
    j2_v4 ji[9], wd[4];
    J2Point<j2_v4> pt[4];
};

inline void nl_hist4(const GpHist *const h[4], j2_v4 eps_p[6], j2_v4 &eq_p)
{
#ifdef __AVX2__
    static_assert(sizeof(GpHist) == 7 * sizeof(float), "seven floats in a row");
    for (int half = 0; half < 2; half++) { // values 0..3, then 3..6
        __m128 r[4];
        for (int l = 0; l < 4; l++) r[l] = _mm_loadu_ps(reinterpret_cast<const float *>(h[l]) + 3 * half);
        _MM_TRANSPOSE4_PS(r[0], r[1], r[2], r[3]);
        for (int k = 0; k < 4; k++) (half && k == 3 ? eq_p : eps_p[3 * half + k]) = (j2_v4)_mm256_cvtps_pd(r[k]);
    }
#else
    for (int k = 0; k < 6; k++) eps_p[k] = j2_v4{h[0]->t[k], h[1]->t[k], h[2]->t[k], h[3]->t[k]};
    eq_p = j2_v4{h[0]->eq_p, h[1]->eq_p, h[2]->eq_p, h[3]->eq_p};
#endif
}

inline bool nl_lean_small4(const Model &m, const int el[4], const double *up, const double *from, const GpHist *hist, bool elastic, bool loading, LeanSmall4 &o)
{
    const double GB4 = 4.0 * 0.1381966011250105, CB4 = GB4 - 1.0, S4 = 4.0 * (0.5854101966249685 - 0.1381966011250105);
    const Model::MatProps *mp[4];
    const YieldCurve *curve[4];
    const double *j[4], *w[4];
    const int *c[4];
    for (int l = 0; l < 4; l++) {
        const size_t e = (size_t)el[l];
        mp[l] = &m.materials[m.single_material ? 0 : (size_t)m.elem_mat[e]];
        curve[l] = mp[l]->has_plastic ? &mp[l]->plastic : nullptr;
        j[l] = &m.jinv[36 * e];
        w[l] = &m.wdet[4 * e];
        c[l] = &m.tets[10 * e];
    }
    auto four = [](const double *const p[4], int k) { return j2_v4{p[0][k], p[1][k], p[2][k], p[3][k]}; };
    const j2_v4 lam = {mp[0]->lam, mp[1]->lam, mp[2]->lam, mp[3]->lam}, mu = {mp[0]->mu, mp[1]->mu, mp[2]->mu, mp[3]->mu};
    for (int k = 0; k < 9; k++) o.ji[k] = four(j, k);
    for (int g = 0; g < 4; g++) o.wd[g] = four(w, g);
    static const int AT[4][4] = {{0, 12, 18, 21}, {12, 3, 15, 24}, {18, 15, 6, 27}, {21, 24, 27, 9}};
    auto gradients = [&](const double *disp, j2_v4 Hg[4][9]) {
        j2_v4 ue[30], rb[9];
        for (int a = 0; a < 10; a++) {
            const double *u[4];
            for (int l = 0; l < 4; l++) u[l] = disp + 3 * (size_t)c[l][a];
            for (int i = 0; i < 3; i++) ue[3 * a + i] = four(u, i);
        }
        for (int i = 0; i < 3; i++) {
            const j2_v4 b0 = CB4 * ue[0 + i] + GB4 * (ue[12 + i] + ue[18 + i] + ue[21 + i]);
            rb[3 * i + 0] = (CB4 * ue[3 + i] + GB4 * (ue[12 + i] + ue[15 + i] + ue[24 + i])) - b0;
            rb[3 * i + 1] = (CB4 * ue[6 + i] + GB4 * (ue[15 + i] + ue[18 + i] + ue[27 + i])) - b0;
            rb[3 * i + 2] = (CB4 * ue[9 + i] + GB4 * (ue[21 + i] + ue[24 + i] + ue[27 + i])) - b0;
        }
        for (int g = 0; g < 4; g++) {
            const int *at = AT[g];
            for (int i = 0; i < 3; i++) {
                const j2_v4 r0 = rb[3 * i + 0] + S4 * (ue[at[1] + i] - ue[at[0] + i]);
                const j2_v4 r1 = rb[3 * i + 1] + S4 * (ue[at[2] + i] - ue[at[0] + i]);
                const j2_v4 r2 = rb[3 * i + 2] + S4 * (ue[at[3] + i] - ue[at[0] + i]);
                for (int k = 0; k < 3; k++) Hg[g][3 * i + k] = r0 * o.ji[k] + r1 * o.ji[3 + k] + r2 * o.ji[6 + k];
            }
        }
    };
    j2_v4 H[4][9], H0[4][9];
    gradients(up, H);
    if (from) gradients(from, H0);
    for (int g = 0; g < 4; g++) {
        const GpHist *h[4];
        for (int l = 0; l < 4; l++) h[l] = hist + 4 * (size_t)el[l] + g;
        j2_v4 eps_p[6], eq_p;
        nl_hist4(h, eps_p, eq_p);
        if (!(from ? j2_return_path(lam, mu, curve, H[g], H0[g], eps_p, eq_p, elastic, loading, o.pt[g])
                   : j2_return_small(lam, mu, curve, H[g], eps_p, eq_p, elastic, loading, o.pt[g]))) return false;
    }
    return true;
}

// Nodal forces of the four elements, as eval_residual adds them up for one
inline void nl_small_force4(const LeanSmall4 &o, j2_v4 fe[30])
{
    const double GB4 = 4.0 * 0.1381966011250105, CB4 = GB4 - 1.0, S4 = 4.0 * (0.5854101966249685 - 0.1381966011250105);
    static const int AT[4][4] = {{0, 12, 18, 21}, {12, 3, 15, 24}, {18, 15, 6, 27}, {21, 24, 27, 9}};
    const j2_v4 *ji = o.ji;
    j2_v4 ps[9];
    for (int k = 0; k < 30; k++) fe[k] = j2_v4{};
    for (int k = 0; k < 9; k++) ps[k] = j2_v4{};
    for (int g = 0; g < 4; g++) {
        const j2_v4 *S = o.pt[g].S, w = o.wd[g];
        const j2_v4 P[9] = {w * S[0], w * S[3], w * S[5], w * S[3], w * S[1], w * S[4], w * S[5], w * S[4], w * S[2]};
        for (int i = 0; i < 3; i++) {
            const j2_v4 q1 = P[3 * i] * ji[0] + P[3 * i + 1] * ji[1] + P[3 * i + 2] * ji[2];
            const j2_v4 q2 = P[3 * i] * ji[3] + P[3 * i + 1] * ji[4] + P[3 * i + 2] * ji[5];
            const j2_v4 q3 = P[3 * i] * ji[6] + P[3 * i + 1] * ji[7] + P[3 * i + 2] * ji[8];
            ps[3 * i] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3;
            fe[AT[g][0] + i] -= S4 * (q1 + q2 + q3);
            fe[AT[g][1] + i] += S4 * q1; fe[AT[g][2] + i] += S4 * q2; fe[AT[g][3] + i] += S4 * q3;
        }
    }
    for (int i = 0; i < 3; i++) {
        const j2_v4 q1 = ps[3 * i], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2], q0 = -(q1 + q2 + q3);
        fe[0 + i] += CB4 * q0; fe[3 + i] += CB4 * q1; fe[6 + i] += CB4 * q2; fe[9 + i] += CB4 * q3;
        const j2_v4 t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0);
        fe[12 + i] += t01; fe[27 + i] -= t01;
        fe[15 + i] += t12; fe[21 + i] -= t12;
        fe[18 + i] += t20; fe[24 + i] -= t20;
    }
}
#endif

// One Gauss point of an eigenstrain / strain-free element (SVK, no plasticity, no hyperelasticity), with the scalar
// residual's law: NLGEOM S = eigen_svk_stress(F, e0, s0); small strain S = C:(sym(H) - e0) - s0. H is overwritten.
// Returns false on J <= 0 or a degenerate eigenstrain.
inline bool nl_eig_gp_state(const Model::MatProps &mp, double H[9], bool nlgeom, const double e0[6], const double *s0,
                            GpState &st)
{
    if (nlgeom) {
        for (int k = 0; k < 9; k++) st.F[k] = H[k];
        st.F[0] += 1.0; st.F[4] += 1.0; st.F[8] += 1.0;
        st.J = det3(st.F);
        if (!(st.J > 1e-12) || !std::isfinite(st.J)) return false;
    } else {
        st.F[0] = 1.0; st.F[1] = 0.0; st.F[2] = 0.0;
        st.F[3] = 0.0; st.F[4] = 1.0; st.F[5] = 0.0;
        st.F[6] = 0.0; st.F[7] = 0.0; st.F[8] = 1.0;
        st.J = 1.0;
    }
    const bool with_e0 = e0[0] != 0.0 || e0[1] != 0.0 || e0[2] != 0.0 || e0[3] != 0.0 || e0[4] != 0.0 || e0[5] != 0.0;
    if (with_e0 && !nlgeom) {
        H[0] -= e0[0]; H[4] -= e0[1]; H[8] -= e0[2];
        H[1] -= e0[3]; H[3] -= e0[3];
        H[5] -= e0[4]; H[7] -= e0[4];
        H[2] -= e0[5]; H[6] -= e0[5];
    }
    if ((with_e0 || s0) && nlgeom) return eigen_svk_stress(mp, st.F, e0, s0, st.S);
    eval_constitutive_stress(mp, nlgeom, H, st.F, st.J, st.S);
    if (s0) for (int k = 0; k < 6; k++) st.S[k] -= s0[k];
    return true;
}

// Compute 4-GP states (and NhGpCache for hyperelastic) for a single element directly from nodal displacements.
// Used as rare fallback when compact_state_ skips allocating state_trial_/nh_cache_ (CSR coarse, boundary/curved coarse, SPD fallback).
inline void eval_elem_gp_state(const Model &m, const double *up, int e, bool cur_nlgeom, bool is_curv,
                               GpState st_out[4], NhGpCache nh_out[4], bool linear_stress = false)
{
    const int mi = m.single_material ? 0 : m.elem_mat[e];
    const auto &mp = m.materials[mi];
    double Hg[4][9];
    nl_elem_gp_H(m, up, e, is_curv, Hg);
    for (int g = 0; g < 4; g++) {
        const double *H = Hg[g];
        GpState &st = st_out[g];
        if (cur_nlgeom || mp.is_hyperelastic) {
            for (int k = 0; k < 9; k++) st.F[k] = H[k];
            st.F[0] += 1.0; st.F[4] += 1.0; st.F[8] += 1.0;
            st.J = det3(st.F);
        } else {
            st.F[0] = 1.0; st.F[1] = 0.0; st.F[2] = 0.0;
            st.F[3] = 0.0; st.F[4] = 1.0; st.F[5] = 0.0;
            st.F[6] = 0.0; st.F[7] = 0.0; st.F[8] = 1.0;
            st.J = 1.0;
        }
        if (mp.is_hyperelastic) {
            NhGpCache &nhc = nh_out[g];
            nh_prepare_gp(mp, st.F, st.J, nhc);
            st.S[0] = nhc.c_iso + nhc.k3 * nhc.Ci[0];
            st.S[1] = nhc.c_iso + nhc.k3 * nhc.Ci[1];
            st.S[2] = nhc.c_iso + nhc.k3 * nhc.Ci[2];
            st.S[3] = nhc.k3 * nhc.Ci[3];
            st.S[4] = nhc.k3 * nhc.Ci[4];
            st.S[5] = nhc.k3 * nhc.Ci[5];
        } else {
            eval_constitutive_stress(mp, cur_nlgeom && !linear_stress, H, st.F, st.J, st.S);
        }
    }
}

// Cauchy stress s = J^-1 F S F' of a Gauss point, or S itself with small strain (fin false)
inline void nl_cauchy(const double F[9], const double S[6], double J, bool fin, double s[6])
{
    if (fin) {
        double P[9];
        mat3_sym6(F, S, P);
        const double invJ = 1.0 / J;
        s[0] = invJ * (P[0] * F[0] + P[1] * F[1] + P[2] * F[2]);
        s[1] = invJ * (P[3] * F[3] + P[4] * F[4] + P[5] * F[5]);
        s[2] = invJ * (P[6] * F[6] + P[7] * F[7] + P[8] * F[8]);
        s[3] = invJ * (P[0] * F[3] + P[1] * F[4] + P[2] * F[5]);
        s[4] = invJ * (P[3] * F[6] + P[4] * F[7] + P[5] * F[8]);
        s[5] = invJ * (P[0] * F[6] + P[1] * F[7] + P[2] * F[8]);
    } else {
        for (int k = 0; k < 6; k++) s[k] = S[k];
    }
}

// Element internal force fe[30] from its 4 Gauss-point states (P = F S), the scalar residual's scatter_fint math.
inline void nl_elem_fint(const Model &m, int e, bool is_curv, const GpState st[4], double fe[30])
{
    const double GB4 = 4.0 * 0.1381966011250105;
    const double CB4 = GB4 - 1.0;
    const double S4 = 4.0 * (0.5854101966249685 - 0.1381966011250105);
    const double *ji_e = &m.jinv[36 * (size_t)e];
    const double *wd_e = &m.wdet[4 * (size_t)e];
    double ps[9] = {0};
    for (int g = 0; g < 4; g++) {
        const double *ji = is_curv ? (ji_e + 9 * g) : ji_e;
        const double w = wd_e[g];
        double P[9];
        mat3_sym6(st[g].F, st[g].S, P);
        for (int k = 0; k < 9; k++) P[k] *= w;
        for (int i = 0; i < 3; i++) {
            const double q1 = P[3 * i + 0] * ji[0] + P[3 * i + 1] * ji[1] + P[3 * i + 2] * ji[2];
            const double q2 = P[3 * i + 0] * ji[3] + P[3 * i + 1] * ji[4] + P[3 * i + 2] * ji[5];
            const double q3 = P[3 * i + 0] * ji[6] + P[3 * i + 1] * ji[7] + P[3 * i + 2] * ji[8];
            const double q0 = -(q1 + q2 + q3);
            ps[3 * i + 0] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3;
            const double sq0 = S4 * q0, sq1 = S4 * q1, sq2 = S4 * q2, sq3 = S4 * q3;
            if (g == 0) { fe[0 + i] = sq0; fe[12 + i] = sq1; fe[18 + i] = sq2; fe[21 + i] = sq3; }
            else if (g == 1) { fe[12 + i] += sq0; fe[3 + i] = sq1; fe[15 + i] = sq2; fe[24 + i] = sq3; }
            else if (g == 2) { fe[18 + i] += sq0; fe[15 + i] += sq1; fe[6 + i] = sq2; fe[27 + i] = sq3; }
            else { fe[21 + i] += sq0; fe[24 + i] += sq1; fe[27 + i] += sq2; fe[9 + i] = sq3; }
        }
    }
    for (int i = 0; i < 3; i++) {
        const double q1 = ps[3 * i + 0], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2];
        const double q0 = -(q1 + q2 + q3);
        fe[0 + i] += CB4 * q0; fe[3 + i] += CB4 * q1; fe[6 + i] += CB4 * q2; fe[9 + i] += CB4 * q3;
        const double t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0);
        fe[12 + i] += t01; fe[27 + i] -= t01;
        fe[15 + i] += t12; fe[21 + i] -= t12;
        fe[18 + i] += t20; fe[24 + i] -= t20;
    }
}

inline void fill_q_fp(const Vec &q, double fp[4])
{
    const size_t n = q.size();
    if (n == 0) { fp[0] = fp[1] = fp[2] = fp[3] = 0.0; return; }
    fp[0] = q[n / 7];
    fp[1] = q[(3 * n) / 7];
    fp[2] = q[(5 * n) / 7];
    fp[3] = q[(6 * n) / 7];
}

#ifdef FS_NL_HAVE_SIMD
inline void nl_store_v4_f32(float *dst, fs_v4 v)
{
#ifdef __AVX2__
    _mm_storeu_ps(dst, _mm256_cvtpd_ps((__m256d)v));
#else
    const double *p = reinterpret_cast<const double *>(&v);
    dst[0] = (float)p[0]; dst[1] = (float)p[1]; dst[2] = (float)p[2]; dst[3] = (float)p[3];
#endif
}

// Lane-major Gauss-point states of a 4-element block (st[lane][g]) to the SVK pack's F_out / S_out vectors.
inline void nl_lanes_to_v4(const GpState st[4][4], fs_v4 F_out[4][9], fs_v4 S_out[4][6])
{
    for (int g = 0; g < 4; g++) {
        for (int k = 0; k < 9; k++) F_out[g][k] = fs_v4{st[0][g].F[k], st[1][g].F[k], st[2][g].F[k], st[3][g].F[k]};
        for (int k = 0; k < 6; k++) S_out[g][k] = fs_v4{st[0][g].S[k], st[1][g].S[k], st[2][g].S[k], st[3][g].S[k]};
    }
}

inline void nl_zero4_f32(float *dst)
{
#ifdef __AVX2__
    _mm_storeu_ps(dst, _mm_setzero_ps());
#else
    dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
#endif
}

inline void nl_pack_svk_b4_to_f32(bool is_curv, bool is_bd, int t, int b, int nl,
                                  const int *elems, const int *elem_owner, const fs_v4 *wdp,
                                  const fs_v4 F_out[4][9], const fs_v4 S_out[4][6],
                                  float *st8, float *st8_sm, float *elem_avg_svk)
{
    const int b8 = b >> 1, off = (b & 1) * 4;
    float *dst_b = st8 + (size_t)b8 * 60 * 8 + off;
    float *dst_sm = st8_sm + (size_t)b8 * 9 * 8 + off;
    const fs_v4 z4 = {0.0, 0.0, 0.0, 0.0};
    const fs_v4 vm = {nl > 0 ? 1.0 : 0.0, nl > 1 ? 1.0 : 0.0, nl > 2 ? 1.0 : 0.0, nl > 3 ? 1.0 : 0.0};
    fs_v4 Fsum[9], wSsum[6];
    for (int k = 0; k < 9; k++) Fsum[k] = z4;
    for (int k = 0; k < 6; k++) wSsum[k] = z4;
    for (int g = 0; g < 4; g++) {
        const fs_v4 wg = wdp[is_curv ? g : 0];
        float *dg = dst_b + 15 * g * 8;
        for (int k = 0; k < 9; k++) {
            const fs_v4 fv = (nl == 4) ? F_out[g][k] : (F_out[g][k] * vm);
            Fsum[k] += fv;
            nl_store_v4_f32(dg + k * 8, fv);
        }
        for (int k = 0; k < 6; k++) {
            const fs_v4 wsv = wg * S_out[g][k];
            wSsum[k] += wsv;
            nl_store_v4_f32(dg + (9 + k) * 8, wsv);
        }
    }
    for (int k = 0; k < 9; k++) nl_store_v4_f32(dst_sm + k * 8, 0.25 * Fsum[k]);
    if (!is_curv && elem_avg_svk) {
        float ws_f[6][4];
        for (int k = 0; k < 6; k++) nl_store_v4_f32(ws_f[k], wSsum[k]);
        for (int l = 0; l < nl; l++) {
            const int e = elems[4 * b + l];
            if (is_bd && elem_owner[e] != t) continue;
            float *dst_e = elem_avg_svk + 15 * (size_t)e;
            for (int k = 0; k < 9; k++) dst_e[k] = dst_sm[k * 8 + l];
            for (int k = 0; k < 6; k++) dst_e[9 + k] = ws_f[k][l];
        }
    }
}

// The stress for the stress stiffness of the mixed-integration-point tangent (NlSolidProblem::mip), 4 elements at once.
// cb: node offsets (3 * node) as in Block4, rp: displacements the tangent refers to, F: gradient at the state.
inline void nl_mip_stress_b4(int mode, const int *cb, const double *rp, const fs_v4 *ji_b, bool is_curv,
                             const fs_v4 &lam, const fs_v4 &mu, const fs_v4 F[4][9], fs_v4 S[4][6])
{
    const double GB4 = 4.0 * 0.1381966011250105;
    const double CB4 = GB4 - 1.0;
    const double S4 = 4.0 * (0.5854101966249685 - 0.1381966011250105);
    fs_v4 ue[30], rb[9];
    for (int a = 0; a < 10; a++) {
        const int n0 = cb[4 * a + 0], n1 = cb[4 * a + 1], n2 = cb[4 * a + 2], n3 = cb[4 * a + 3];
        for (int i = 0; i < 3; i++) ue[3 * a + i] = fs_v4{rp[n0 + i], rp[n1 + i], rp[n2 + i], rp[n3 + i]};
    }
    for (int i = 0; i < 3; i++) {
        const fs_v4 b0 = CB4 * ue[0 + i] + GB4 * (ue[12 + i] + ue[18 + i] + ue[21 + i]);
        rb[3 * i + 0] = (CB4 * ue[3 + i] + GB4 * (ue[12 + i] + ue[15 + i] + ue[24 + i])) - b0;
        rb[3 * i + 1] = (CB4 * ue[6 + i] + GB4 * (ue[15 + i] + ue[18 + i] + ue[27 + i])) - b0;
        rb[3 * i + 2] = (CB4 * ue[9 + i] + GB4 * (ue[21 + i] + ue[24 + i] + ue[27 + i])) - b0;
    }
    static const int IA[4] = {0, 12, 18, 21}, IB[4] = {12, 3, 15, 24}, IC[4] = {18, 15, 6, 27}, ID[4] = {21, 24, 27, 9};
    const fs_v4 one = {1.0, 1.0, 1.0, 1.0};
    for (int g = 0; g < 4; g++) {
        const fs_v4 *ji = is_curv ? (ji_b + 9 * g) : ji_b;
        fs_v4 H[9];
        for (int i = 0; i < 3; i++) {
            const fs_v4 r0 = rb[3 * i + 0] + S4 * (ue[IB[g] + i] - ue[IA[g] + i]);
            const fs_v4 r1 = rb[3 * i + 1] + S4 * (ue[IC[g] + i] - ue[IA[g] + i]);
            const fs_v4 r2 = rb[3 * i + 2] + S4 * (ue[ID[g] + i] - ue[IA[g] + i]);
            for (int c = 0; c < 3; c++) H[3 * i + c] = r0 * ji[c] + r1 * ji[3 + c] + r2 * ji[6 + c];
        }
        H[0] += one; H[4] += one; H[8] += one;
        if (mode == 1) for (int k = 0; k < 9; k++) H[k] = F[g][k] - H[k];
        auto D = [&](int i, int j) { return H[i] * H[j] + H[3 + i] * H[3 + j] + H[6 + i] * H[6 + j]; };
        const fs_v4 D0 = D(0, 0), D1 = D(1, 1), D2 = D(2, 2), D3 = D(0, 1), D4 = D(1, 2), D5 = D(0, 2);
        if (mode == 1) {
            const fs_v4 ltr = 0.5 * lam * (D0 + D1 + D2);
            S[g][0] -= ltr + mu * D0; S[g][1] -= ltr + mu * D1; S[g][2] -= ltr + mu * D2;
            S[g][3] -= mu * D3; S[g][4] -= mu * D4; S[g][5] -= mu * D5;
        } else {
            const fs_v4 e0 = D0 - one, e1 = D1 - one, e2 = D2 - one;
            const fs_v4 ltr = 0.5 * lam * (e0 + e1 + e2);
            S[g][0] = ltr + mu * e0; S[g][1] = ltr + mu * e1; S[g][2] = ltr + mu * e2;
            S[g][3] = mu * D3; S[g][4] = mu * D4; S[g][5] = mu * D5;
        }
    }
}

// The 17 values of a Neo-Hookean Gauss point the tangent kernels read: dxi/dx by rows, w c_iso b, then the two
// volumetric factors. ji: dxi/dX. k0, wk2, wk3: the weighted c_iso, k2, k3 of NhGpCache.
inline __attribute__((always_inline)) void nl_nh_spatial_v4(const fs_v4 F[9], const fs_v4 &invJ, const fs_v4 *ji, const fs_v4 &k0,
                                                            const fs_v4 &k1, const fs_v4 &wk2, const fs_v4 &wk3, fs_v4 s[17])
{
    const fs_v4 F00 = F[0], F01 = F[1], F02 = F[2];
    const fs_v4 F10 = F[3], F11 = F[4], F12 = F[5];
    const fs_v4 F20 = F[6], F21 = F[7], F22 = F[8];
    const fs_v4 fi00 = (F11*F22 - F12*F21) * invJ, fi01 = (F02*F21 - F01*F22) * invJ, fi02 = (F01*F12 - F02*F11) * invJ;
    const fs_v4 fi10 = (F12*F20 - F10*F22) * invJ, fi11 = (F00*F22 - F02*F20) * invJ, fi12 = (F02*F10 - F00*F12) * invJ;
    const fs_v4 fi20 = (F10*F21 - F11*F20) * invJ, fi21 = (F01*F20 - F00*F21) * invJ, fi22 = (F00*F11 - F01*F10) * invJ;
    s[0] = ji[0]*fi00 + ji[1]*fi10 + ji[2]*fi20;
    s[1] = ji[0]*fi01 + ji[1]*fi11 + ji[2]*fi21;
    s[2] = ji[0]*fi02 + ji[1]*fi12 + ji[2]*fi22;
    s[3] = ji[3]*fi00 + ji[4]*fi10 + ji[5]*fi20;
    s[4] = ji[3]*fi01 + ji[4]*fi11 + ji[5]*fi21;
    s[5] = ji[3]*fi02 + ji[4]*fi12 + ji[5]*fi22;
    s[6] = ji[6]*fi00 + ji[7]*fi10 + ji[8]*fi20;
    s[7] = ji[6]*fi01 + ji[7]*fi11 + ji[8]*fi21;
    s[8] = ji[6]*fi02 + ji[7]*fi12 + ji[8]*fi22;
    s[9] = k0 * (F00*F00 + F01*F01 + F02*F02);
    s[10] = k0 * (F10*F10 + F11*F11 + F12*F12);
    s[11] = k0 * (F20*F20 + F21*F21 + F22*F22);
    s[12] = k0 * (F00*F10 + F01*F11 + F02*F12);
    s[13] = k0 * (F10*F20 + F11*F21 + F12*F22);
    s[14] = k0 * (F00*F20 + F01*F21 + F02*F22);
    s[15] = (2.0 / 3.0) * k0 * k1 + 2.0 * wk2;
    s[16] = -wk3;
}

// The 3 values of each node of four elements, four lanes wide. cb: three times the node, by node and lane.
inline void nl_gather_v4(const int *cb, const double *u, fs_v4 ue[30])
{
    for (int a = 0; a < 10; a++) {
        const int n0 = cb[4 * a + 0], n1 = cb[4 * a + 1], n2 = cb[4 * a + 2], n3 = cb[4 * a + 3];
        ue[3 * a + 0] = fs_v4{u[n0 + 0], u[n1 + 0], u[n2 + 0], u[n3 + 0]};
        ue[3 * a + 1] = fs_v4{u[n0 + 1], u[n1 + 1], u[n2 + 1], u[n3 + 1]};
        ue[3 * a + 2] = fs_v4{u[n0 + 2], u[n1 + 2], u[n2 + 2], u[n3 + 2]};
    }
}

// y += the node values of the first nl lanes. Boundary batches (bd) add to the nodes of the thread alone, [lo3, hi3).
inline __attribute__((always_inline)) void nl_scatter_v4(bool bd, const int *cb, int nl, int lo3, int hi3, const fs_v4 fe[30], double *y)
{
    for (int a = 0; a < 10; a++) {
        const double *fx = reinterpret_cast<const double *>(&fe[3 * a + 0]);
        const double *fy = reinterpret_cast<const double *>(&fe[3 * a + 1]);
        const double *fz = reinterpret_cast<const double *>(&fe[3 * a + 2]);
        for (int l = 0; l < nl; l++) {
            const int n = cb[4 * a + l];
            if (bd && (n < lo3 || n >= hi3)) continue;
            y[n + 0] += fx[l]; y[n + 1] += fy[l]; y[n + 2] += fz[l];
        }
    }
}

// The same for the six values of the 3x3 diagonal blocks
inline __attribute__((always_inline)) void nl_scatter_diag3_v4(bool bd, const int *cb, int nl, int lo3, int hi3, const fs_v4 d3e[60], double *d3)
{
    for (int a = 0; a < 10; a++) {
        const double *s = reinterpret_cast<const double *>(&d3e[6 * a]);
        for (int l = 0; l < nl; l++) {
            const int n3 = cb[4 * a + l];
            if (bd && (n3 < lo3 || n3 >= hi3)) continue;
            double *dst = d3 + 2 * (size_t)n3;
            for (int k = 0; k < 6; k++) dst[k] += s[4 * k + l];
        }
    }
}

// Linear buckling: the stress of the small strain in place of the St. Venant-Kirchhoff one
inline void nl_linear_stress_v4(const fs_v4 &lam_v, const fs_v4 &mu_v, const fs_v4 F_out[4][9], fs_v4 S_out[4][6])
{
    const fs_v4 one = {1.0, 1.0, 1.0, 1.0}, two_mu = 2.0 * mu_v;
    for (int g = 0; g < 4; g++) {
        const fs_v4 e00 = F_out[g][0] - one, e11 = F_out[g][4] - one, e22 = F_out[g][8] - one;
        const fs_v4 ltr = lam_v * (e00 + e11 + e22);
        S_out[g][0] = ltr + two_mu * e00;
        S_out[g][1] = ltr + two_mu * e11;
        S_out[g][2] = ltr + two_mu * e22;
        S_out[g][3] = mu_v * (F_out[g][1] + F_out[g][3]);
        S_out[g][4] = mu_v * (F_out[g][5] + F_out[g][7]);
        S_out[g][5] = mu_v * (F_out[g][2] + F_out[g][6]);
    }
}

// True when one of the first nl elements has a Gauss point whose J is not positive, or not a number
inline bool nl_inverted_v4(const fs_v4 J[4], int nl)
{
    for (int g = 0; g < 4; g++)
        for (int l = 0; l < nl; l++) {
            const double j = reinterpret_cast<const double *>(&J[g])[l];
            if (!(j > 1e-12) || !std::isfinite(j)) return true;
        }
    return false;
}

inline void nl_pack_nh_b4_to_f32(bool is_curv, bool is_bd, int t, int b, int nl,
                                 const int *elems, const int *elem_owner, const fs_v4 *jip, const fs_v4 *wdp,
                                 const fs_v4 F_out[4][9], const fs_v4 J_out[4], const fs_v4 c_iso_out[4],
                                 const fs_v4 k1_out[4], const fs_v4 k2_out[4], const fs_v4 k3_out[4],
                                 float *st8, float *st8_sm, float *elem_avg_nh)
{
    const int b8 = b >> 1, off = (b & 1) * 4;
    float *dst_b = st8 + (size_t)b8 * 68 * 8 + off;
    float *dst_sm = st8_sm + (size_t)b8 * 17 * 8 + off;
    const fs_v4 z4 = {0.0, 0.0, 0.0, 0.0};
    fs_v4 sm_acc[17];
    for (int k = 0; k < 17; k++) sm_acc[k] = z4;
    for (int g = 0; g < 4; g++) {
        const fs_v4 wg = wdp[is_curv ? g : 0];
        const double *jp = reinterpret_cast<const double *>(&J_out[g]);
        const fs_v4 invJ = {
            (nl > 0 && jp[0] > 1e-12) ? (1.0 / jp[0]) : 0.0,
            (nl > 1 && jp[1] > 1e-12) ? (1.0 / jp[1]) : 0.0,
            (nl > 2 && jp[2] > 1e-12) ? (1.0 / jp[2]) : 0.0,
            (nl > 3 && jp[3] > 1e-12) ? (1.0 / jp[3]) : 0.0
        };
        fs_v4 sp[17];
        nl_nh_spatial_v4(F_out[g], invJ, jip + (is_curv ? 9 * g : 0), wg * c_iso_out[g], k1_out[g], wg * k2_out[g], wg * k3_out[g], sp);
        float *dg = dst_b + 17 * g * 8;
        for (int k = 0; k < 17; k++) {
            nl_store_v4_f32(dg + k * 8, sp[k]);
            sm_acc[k] += sp[k];
        }
    }
    for (int k = 0; k < 17; k++) nl_store_v4_f32(dst_sm + k * 8, 0.25 * sm_acc[k]);
    if (!is_curv && elem_avg_nh) {
        float sum_f[8][4];
        for (int k = 0; k < 8; k++) nl_store_v4_f32(sum_f[k], sm_acc[9 + k]);
        for (int l = 0; l < nl; l++) {
            const int e = elems[4 * b + l];
            if (is_bd && elem_owner[e] != t) continue;
            float *dst_e = elem_avg_nh + 17 * (size_t)e;
            for (int k = 0; k < 9; k++) dst_e[k] = dst_sm[k * 8 + l];
            for (int k = 0; k < 8; k++) dst_e[9 + k] = sum_f[k][l];
        }
    }
}

inline void nl_zero_odd_tail_f32(bool is_nh, int nb4, int nb8, float *st8, float *st8_sm)
{
    if ((nb4 & 1) == 0 || nb8 == 0 || !st8) return;
    const int b8 = nb8 - 1;
    if (!is_nh) {
        float *dst_b = st8 + (size_t)b8 * 60 * 8 + 4;
        float *dst_sm = st8_sm + (size_t)b8 * 9 * 8 + 4;
        for (int k = 0; k < 60; k++) nl_zero4_f32(dst_b + k * 8);
        for (int k = 0; k < 9; k++) nl_zero4_f32(dst_sm + k * 8);
    } else {
        float *dst_b = st8 + (size_t)b8 * 68 * 8 + 4;
        float *dst_sm = st8_sm + (size_t)b8 * 17 * 8 + 4;
        for (int k = 0; k < 68; k++) nl_zero4_f32(dst_b + k * 8);
        for (int k = 0; k < 17; k++) nl_zero4_f32(dst_sm + k * 8);
    }
}

inline void nl_scatter_coarse_blk10_f32(const fs_v8f blk[10][9], int nv, const int *e2b_base,
                                        const uint8_t *rmask_base, float *bval)
{
    auto add_blk = [&](float *dst, int bi, int l) {
        const fs_v8f *b = blk[bi];
        dst[0] += reinterpret_cast<const float *>(&b[0])[l];
        dst[1] += reinterpret_cast<const float *>(&b[1])[l];
        dst[2] += reinterpret_cast<const float *>(&b[2])[l];
        dst[3] += reinterpret_cast<const float *>(&b[3])[l];
        dst[4] += reinterpret_cast<const float *>(&b[4])[l];
        dst[5] += reinterpret_cast<const float *>(&b[5])[l];
        dst[6] += reinterpret_cast<const float *>(&b[6])[l];
        dst[7] += reinterpret_cast<const float *>(&b[7])[l];
        dst[8] += reinterpret_cast<const float *>(&b[8])[l];
    };
    auto add_blk_t = [&](float *dst, int bi, int l) {
        const fs_v8f *b = blk[bi];
        dst[0] += reinterpret_cast<const float *>(&b[0])[l];
        dst[1] += reinterpret_cast<const float *>(&b[3])[l];
        dst[2] += reinterpret_cast<const float *>(&b[6])[l];
        dst[3] += reinterpret_cast<const float *>(&b[1])[l];
        dst[4] += reinterpret_cast<const float *>(&b[4])[l];
        dst[5] += reinterpret_cast<const float *>(&b[7])[l];
        dst[6] += reinterpret_cast<const float *>(&b[2])[l];
        dst[7] += reinterpret_cast<const float *>(&b[5])[l];
        dst[8] += reinterpret_cast<const float *>(&b[8])[l];
    };
    for (int l = 0; l < nv; l++) {
        const int *eb = e2b_base + 16 * l;
        const uint8_t rm = rmask_base[l];
        if (rm == 0xFu) {
            add_blk(bval + 9 * (size_t)eb[0],  0, l);
            add_blk(bval + 9 * (size_t)eb[1],  1, l); add_blk_t(bval + 9 * (size_t)eb[4],  1, l);
            add_blk(bval + 9 * (size_t)eb[2],  2, l); add_blk_t(bval + 9 * (size_t)eb[8],  2, l);
            add_blk(bval + 9 * (size_t)eb[3],  3, l); add_blk_t(bval + 9 * (size_t)eb[12], 3, l);
            add_blk(bval + 9 * (size_t)eb[5],  4, l);
            add_blk(bval + 9 * (size_t)eb[6],  5, l); add_blk_t(bval + 9 * (size_t)eb[9],  5, l);
            add_blk(bval + 9 * (size_t)eb[7],  6, l); add_blk_t(bval + 9 * (size_t)eb[13], 6, l);
            add_blk(bval + 9 * (size_t)eb[10], 7, l);
            add_blk(bval + 9 * (size_t)eb[11], 8, l); add_blk_t(bval + 9 * (size_t)eb[14], 8, l);
            add_blk(bval + 9 * (size_t)eb[15], 9, l);
        } else {
            if (rm & 1u) {
                add_blk(bval + 9 * (size_t)eb[0], 0, l);
                add_blk(bval + 9 * (size_t)eb[1], 1, l);
                add_blk(bval + 9 * (size_t)eb[2], 2, l);
                add_blk(bval + 9 * (size_t)eb[3], 3, l);
            }
            if (rm & 2u) {
                add_blk_t(bval + 9 * (size_t)eb[4], 1, l);
                add_blk(bval + 9 * (size_t)eb[5],   4, l);
                add_blk(bval + 9 * (size_t)eb[6],   5, l);
                add_blk(bval + 9 * (size_t)eb[7],   6, l);
            }
            if (rm & 4u) {
                add_blk_t(bval + 9 * (size_t)eb[8],  2, l);
                add_blk_t(bval + 9 * (size_t)eb[9],  5, l);
                add_blk(bval + 9 * (size_t)eb[10],   7, l);
                add_blk(bval + 9 * (size_t)eb[11],   8, l);
            }
            if (rm & 8u) {
                add_blk_t(bval + 9 * (size_t)eb[12], 3, l);
                add_blk_t(bval + 9 * (size_t)eb[13], 6, l);
                add_blk_t(bval + 9 * (size_t)eb[14], 8, l);
                add_blk(bval + 9 * (size_t)eb[15],   9, l);
            }
        }
    }
}
#endif

// The blocks below the diagonal of a 12 x 12 element matrix from those above it
inline void nl_mirror_upper12(double kc[144])
{
    for (int a = 0; a < 4; a++)
        for (int b = a + 1; b < 4; b++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    kc[12 * (3 * b + j) + 3 * a + i] = kc[12 * (3 * a + i) + 3 * b + j];
}

inline void nl_symmetrize12(double kc[144])
{
    for (int r = 0; r < 12; r++)
        for (int c = r + 1; c < 12; c++) {
            const double sym = 0.5 * (kc[12 * r + c] + kc[12 * c + r]);
            kc[12 * r + c] = kc[12 * c + r] = sym;
        }
}

// Closed-form exact 12x12 coarse tet4 element tangent for SVK/linear & Neo-Hookean (all-free fast path), or general partially-fixed.
// When fast_1gp=true (used only for BSR3 FastGeo preconditioner on affine tets), evaluates once at the centroid state (4x faster).
inline void compute_coarse_ke12(const Model &m, const double *dN4, const GpState *elem_st,
                                const NhGpCache *elem_nh, const PlasticGpCache *elem_pl, const EigSvkGpCache *elem_eig,
                                const std::vector<char> &sfix, int e,
                                bool cur_nlgeom, bool include_geo, bool spd_reg, double kc[144], bool fast_1gp = false)
{
    const int *t10 = &m.tets[10 * (size_t)e];
    const int mi = m.single_material ? 0 : m.elem_mat[e];
    const auto &mp = m.materials[mi];
    const double *ji_e = &m.jinv[36 * (size_t)e];
    const double *wd_e = &m.wdet[4 * (size_t)e];

    bool free_[30], all_free = true;
    for (int a = 0; a < 10; a++) {
        const int p = m.qn[t10[a]];
        for (int i = 0; i < 3; i++) {
            const bool fr = !(p >= 0 && sfix[3 * (size_t)p + i]);
            free_[3 * a + i] = fr;
            all_free &= fr;
        }
    }
    std::memset(kc, 0, 144 * sizeof(double));

    if (all_free && mp.is_hyperelastic) {
        // Exact closed-form compressible Neo-Hookean upper-triangle 3x3 blocks (zero pow()/inversions!)
        const int ng = fast_1gp ? 1 : 4;
        for (int g = 0; g < ng; g++) {
            double Fm[9], Sm[6], w;
            NhGpCache nhm;
            if (fast_1gp) {
                w = wd_e[0] + wd_e[1] + wd_e[2] + wd_e[3];
                std::memset(Fm, 0, sizeof(Fm)); std::memset(Sm, 0, sizeof(Sm));
                std::memset(nhm.Ci, 0, sizeof(nhm.Ci));
                nhm.c_iso = nhm.k1 = nhm.k2 = nhm.k3 = 0.0;
                for (int q = 0; q < 4; q++) {
                    const GpState &st = elem_st[q];
                    NhGpCache loc;
                    const NhGpCache &c = elem_nh ? elem_nh[q] : (nh_prepare_gp(mp, st.F, st.J, loc), loc);
                    for (int k = 0; k < 9; k++) Fm[k] += 0.25 * st.F[k];
                    for (int k = 0; k < 6; k++) { Sm[k] += 0.25 * st.S[k]; nhm.Ci[k] += 0.25 * c.Ci[k]; }
                    nhm.c_iso += 0.25 * c.c_iso; nhm.k1 += 0.25 * c.k1;
                    nhm.k2 += 0.25 * c.k2; nhm.k3 += 0.25 * c.k3;
                }
            } else {
                const GpState &st = elem_st[g];
                w = wd_e[g];
                std::memcpy(Fm, st.F, sizeof(Fm)); std::memcpy(Sm, st.S, sizeof(Sm));
                if (elem_nh) nhm = elem_nh[g];
                else nh_prepare_gp(mp, st.F, st.J, nhm);
            }
            const double *jg = ji_e + 9 * g;
            const double hc[12] = {
                -(jg[0] + jg[3] + jg[6]), -(jg[1] + jg[4] + jg[7]), -(jg[2] + jg[5] + jg[8]),
                jg[0], jg[1], jg[2], jg[3], jg[4], jg[5], jg[6], jg[7], jg[8]
            };
            const double *F = Fm, *S = Sm, *Ci = nhm.Ci;
            double p[12], r[12]; // p_a = F*g_a, r_a = F*(Ci*g_a)
            for (int a = 0; a < 4; a++) {
                const double g0 = hc[3 * a], g1 = hc[3 * a + 1], g2 = hc[3 * a + 2];
                p[3 * a + 0] = F[0] * g0 + F[1] * g1 + F[2] * g2;
                p[3 * a + 1] = F[3] * g0 + F[4] * g1 + F[5] * g2;
                p[3 * a + 2] = F[6] * g0 + F[7] * g1 + F[8] * g2;
                const double q0 = Ci[0] * g0 + Ci[3] * g1 + Ci[5] * g2;
                const double q1 = Ci[3] * g0 + Ci[1] * g1 + Ci[4] * g2;
                const double q2 = Ci[5] * g0 + Ci[4] * g1 + Ci[2] * g2;
                r[3 * a + 0] = F[0] * q0 + F[1] * q1 + F[2] * q2;
                r[3 * a + 1] = F[3] * q0 + F[4] * q1 + F[5] * q2;
                r[3 * a + 2] = F[6] * q0 + F[7] * q1 + F[8] * q2;
            }
            const double c_rr = w * (2.0 * nhm.k2 + (2.0 / 3.0) * nhm.c_iso * nhm.k1);
            const double c_pr = -w * ((2.0 / 3.0) * nhm.c_iso);
            const double c_k3 = -w * nhm.k3;
            for (int a = 0; a < 4; a++) {
                const double *ga = hc + 3 * a, *pa = p + 3 * a, *ra = r + 3 * a;
                const double sga0 = include_geo ? (S[0] * ga[0] + S[3] * ga[1] + S[5] * ga[2]) : 0.0;
                const double sga1 = include_geo ? (S[3] * ga[0] + S[1] * ga[1] + S[4] * ga[2]) : 0.0;
                const double sga2 = include_geo ? (S[5] * ga[0] + S[4] * ga[1] + S[2] * ga[2]) : 0.0;
                for (int b = a; b < 4; b++) {
                    const double *gb = hc + 3 * b, *pb = p + 3 * b, *rb = r + 3 * b;
                    const double rdot = ra[0] * rb[0] + ra[1] * rb[1] + ra[2] * rb[2];
                    const double ws = (include_geo ? w * (sga0 * gb[0] + sga1 * gb[1] + sga2 * gb[2]) : 0.0) + c_k3 * rdot;
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++) {
                            double v = c_rr * ra[i] * rb[j] + c_pr * (pa[i] * rb[j] + ra[i] * pb[j]) + c_k3 * rb[i] * ra[j];
                            if (i == j) v += ws;
                            kc[12 * (3 * a + i) + 3 * b + j] += v;
                        }
                }
            }
        }
        nl_mirror_upper12(kc);
        return;
    }

    const bool eig_act = cur_nlgeom && elem_eig &&
                         (elem_eig[0].active || elem_eig[1].active || elem_eig[2].active || elem_eig[3].active);
    if (all_free && !mp.is_hyperelastic && !mp.has_plastic && !eig_act) {
        // Exact closed-form SVK / linear upper-triangle 3x3 blocks (15x faster than 12-column dP calls!)
        const double lam = mp.lam, mu = mp.mu;
        const int ng = fast_1gp ? 1 : 4;
        for (int g = 0; g < ng; g++) {
            double Fm[9], Sm[6], w;
            if (fast_1gp) {
                w = wd_e[0] + wd_e[1] + wd_e[2] + wd_e[3];
                if (cur_nlgeom) {
                    std::memset(Fm, 0, sizeof(Fm)); std::memset(Sm, 0, sizeof(Sm));
                    for (int q = 0; q < 4; q++) {
                        const GpState &st = elem_st[q];
                        for (int k = 0; k < 9; k++) Fm[k] += 0.25 * st.F[k];
                        for (int k = 0; k < 6; k++) Sm[k] += 0.25 * st.S[k];
                    }
                }
            } else {
                const GpState &st = elem_st[g];
                w = wd_e[g];
                if (cur_nlgeom) { std::memcpy(Fm, st.F, sizeof(Fm)); std::memcpy(Sm, st.S, sizeof(Sm)); }
            }
            const double *jg = ji_e + 9 * g;
            const double hc[12] = {
                -(jg[0] + jg[3] + jg[6]), -(jg[1] + jg[4] + jg[7]), -(jg[2] + jg[5] + jg[8]),
                jg[0], jg[1], jg[2], jg[3], jg[4], jg[5], jg[6], jg[7], jg[8]
            };
            const double wl = w * lam, wm = w * mu;
            if (!cur_nlgeom) {
                for (int a = 0; a < 4; a++) {
                    const double *ga = hc + 3 * a;
                    for (int b = a; b < 4; b++) {
                        const double *gb = hc + 3 * b;
                        const double dd = wm * (ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2]);
                        for (int i = 0; i < 3; i++)
                            for (int j = 0; j < 3; j++) {
                                double v = wl * ga[i] * gb[j] + wm * gb[i] * ga[j];
                                if (i == j) v += dd;
                                kc[12 * (3 * a + i) + 3 * b + j] += v;
                            }
                    }
                }
            } else {
                const double *F = Fm, *S = Sm;
                double p[12]; // p_a = F * g_a
                for (int a = 0; a < 4; a++) {
                    const double g0 = hc[3 * a], g1 = hc[3 * a + 1], g2 = hc[3 * a + 2];
                    p[3 * a + 0] = F[0] * g0 + F[1] * g1 + F[2] * g2;
                    p[3 * a + 1] = F[3] * g0 + F[4] * g1 + F[5] * g2;
                    p[3 * a + 2] = F[6] * g0 + F[7] * g1 + F[8] * g2;
                }
                // B = F * F^T (symmetric)
                const double B[9] = {
                    F[0] * F[0] + F[1] * F[1] + F[2] * F[2],
                    F[0] * F[3] + F[1] * F[4] + F[2] * F[5],
                    F[0] * F[6] + F[1] * F[7] + F[2] * F[8],
                    F[0] * F[3] + F[1] * F[4] + F[2] * F[5],
                    F[3] * F[3] + F[4] * F[4] + F[5] * F[5],
                    F[3] * F[6] + F[4] * F[7] + F[5] * F[8],
                    F[0] * F[6] + F[1] * F[7] + F[2] * F[8],
                    F[3] * F[6] + F[4] * F[7] + F[5] * F[8],
                    F[6] * F[6] + F[7] * F[7] + F[8] * F[8]
                };
                for (int a = 0; a < 4; a++) {
                    const double *ga = hc + 3 * a, *pa = p + 3 * a;
                    const double sga0 = include_geo ? (S[0] * ga[0] + S[3] * ga[1] + S[5] * ga[2]) : 0.0;
                    const double sga1 = include_geo ? (S[3] * ga[0] + S[1] * ga[1] + S[4] * ga[2]) : 0.0;
                    const double sga2 = include_geo ? (S[5] * ga[0] + S[4] * ga[1] + S[2] * ga[2]) : 0.0;
                    for (int b = a; b < 4; b++) {
                        const double *gb = hc + 3 * b, *pb = p + 3 * b;
                        const double wmg = wm * (ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2]);
                        const double ws = include_geo ? w * (sga0 * gb[0] + sga1 * gb[1] + sga2 * gb[2]) : 0.0;
                        for (int i = 0; i < 3; i++)
                            for (int j = 0; j < 3; j++) {
                                double v = wl * pa[i] * pb[j] + wm * pb[i] * pa[j] + wmg * B[3 * i + j];
                                if (i == j) v += ws;
                                kc[12 * (3 * a + i) + 3 * b + j] += v;
                            }
                    }
                }
            }
        }
        nl_mirror_upper12(kc);
        return;
    }

    if (all_free && mp.has_plastic && elem_pl && !spd_reg && (include_geo == cur_nlgeom) &&
        !(elem_pl[0].born || elem_pl[1].born || elem_pl[2].born || elem_pl[3].born)) {
        // Exact closed-form 4-GP spatial symmetrized upper-triangle 3x3 blocks for J2 plasticity (~20x faster than 48 eval_plastic_dP calls!)
        for (int g = 0; g < 4; g++) {
            double sp[29];
            plastic_gp_spatial(mp, cur_nlgeom, ji_e + 9 * g, wd_e[g], elem_pl[g], sp);
            const double J00 = sp[0], J01 = sp[1], J02 = sp[2];
            const double J10 = sp[3], J11 = sp[4], J12 = sp[5];
            const double J20 = sp[6], J21 = sp[7], J22 = sp[8];
            const double h[4][3] = {
                {-(J00 + J10 + J20), -(J01 + J11 + J21), -(J02 + J12 + J22)},
                {J00, J01, J02},
                {J10, J11, J12},
                {J20, J21, J22}
            };
            const double b00 = sp[9], b11 = sp[10], b22 = sp[11], b01 = sp[12], b12 = sp[13], b02 = sp[14];
            const double c1 = sp[15], m3 = sp[16];
            const bool act = elem_pl[g].active;
            double bh[4][3], t[4][3], q[4][3], mh3[4][3], nh[4][3], pmh[4][3];
            for (int a = 0; a < 4; a++) {
                const double h0 = h[a][0], h1 = h[a][1], h2 = h[a][2];
                bh[a][0] = b00 * h0 + b01 * h1 + b02 * h2;
                bh[a][1] = b01 * h0 + b11 * h1 + b12 * h2;
                bh[a][2] = b02 * h0 + b12 * h1 + b22 * h2;
                for (int i = 0; i < 3; i++) {
                    t[a][i] = (-2.0 / 3.0) * bh[a][i];
                    q[a][i] = c1 * h[a][i] + t[a][i];
                    mh3[a][i] = m3 * h[a][i];
                }
                if (act) {
                    pmh[a][0] = sp[17] * h0 + sp[20] * h1 + sp[22] * h2;
                    pmh[a][1] = sp[20] * h0 + sp[18] * h1 + sp[21] * h2;
                    pmh[a][2] = sp[22] * h0 + sp[21] * h1 + sp[19] * h2;
                    nh[a][0]  = sp[23] * h0 + sp[26] * h1 + sp[28] * h2;
                    nh[a][1]  = sp[26] * h0 + sp[24] * h1 + sp[27] * h2;
                    nh[a][2]  = sp[28] * h0 + sp[27] * h1 + sp[25] * h2;
                }
            }
            for (int a = 0; a < 4; a++) {
                for (int b = a; b < 4; b++) {
                    const double hbh = h[a][0] * bh[b][0] + h[a][1] * bh[b][1] + h[a][2] * bh[b][2];
                    for (int i = 0; i < 3; i++) {
                        for (int j = 0; j < 3; j++) {
                            double v = q[a][i] * h[b][j] + mh3[b][i] * h[a][j] + h[a][i] * t[b][j];
                            if (i == j) v += hbh;
                            if (act) v += 0.5 * (nh[a][i] * pmh[b][j] + pmh[a][i] * nh[b][j]);
                            kc[12 * (3 * a + i) + 3 * b + j] += v;
                        }
                    }
                }
            }
        }
        nl_mirror_upper12(kc);
        return;
    }

    // Hyperelastic law at Gauss point g: the stored one, or computed here into own
    auto nh_at = [&](int g, NhGpCache &own) -> const NhGpCache * {
        if (!mp.is_hyperelastic) return nullptr;
        if (elem_nh) return &elem_nh[g];
        nh_prepare_gp(mp, elem_st[g].F, elem_st[g].J, own);
        return &own;
    };

    // General path (Neo-Hookean or element with fixed DOFs)
    if (m.has_transform && !all_free) {
        // Exact global-frame projection M_a = Q_a * diag(free_a) * Q_a^T for each fine node a = 0..9
        double Ma[10][9];
        for (int a = 0; a < 10; a++) {
            const int p = m.qn[t10[a]];
            if (p < 0) {
                std::memset(Ma[a], 0, sizeof(Ma[a]));
                Ma[a][0] = Ma[a][4] = Ma[a][8] = 1.0;
            } else {
                const double *Q = &m.node_Q[9 * (size_t)p];
                std::memset(Ma[a], 0, sizeof(Ma[a]));
                for (int d = 0; d < 3; d++) {
                    if (!free_[3 * a + d]) continue;
                    const double *ed = Q + 3 * d;
                    for (int r = 0; r < 3; r++)
                        for (int c = 0; c < 3; c++) Ma[a][3 * r + c] += ed[r] * ed[c];
                }
            }
        }
        for (int g = 0; g < 4; g++) {
            const GpState &st = elem_st[g];
            const double w = wd_e[g];
            const double *jg = ji_e + 9 * g;
            double G[30];
            gp::grads(dN4 + 30 * g, jg, G);
            double dF_col[12][9];
            std::memset(dF_col, 0, sizeof(dF_col));
            for (int c = 0; c < 4; c++) {
                for (int j = 0; j < 3; j++) {
                    double *dFc = dF_col[3 * c + j];
                    for (int i = 0; i < 3; i++) {
                        const double mij = Ma[c][3 * i + j];
                        dFc[3 * i + 0] += mij * G[3 * c + 0];
                        dFc[3 * i + 1] += mij * G[3 * c + 1];
                        dFc[3 * i + 2] += mij * G[3 * c + 2];
                    }
                    for (int q = 0; q < 6; q++) {
                        if (EDGE_I[q] != c && EDGE_J[q] != c) continue;
                        const int a = 4 + q;
                        for (int i = 0; i < 3; i++) {
                            const double mij = 0.5 * Ma[a][3 * i + j];
                            dFc[3 * i + 0] += mij * G[3 * a + 0];
                            dFc[3 * i + 1] += mij * G[3 * a + 1];
                            dFc[3 * i + 2] += mij * G[3 * a + 2];
                        }
                    }
                }
            }
            NhGpCache local_nhc;
            const NhGpCache *nhp = nh_at(g, local_nhc);
            for (int col = 0; col < 12; col++) {
                double dP[9];
                eval_gp_dP(mp, cur_nlgeom, include_geo, spd_reg, st, nhp, elem_pl ? &elem_pl[g] : nullptr, dF_col[col], dP,
                           elem_eig ? &elem_eig[g] : nullptr);
                for (int row = 0; row < 12; row++) {
                    const double *dFr = dF_col[row];
                    double s = 0.0;
                    for (int k = 0; k < 9; k++) s += dP[k] * dFr[k];
                    kc[12 * row + col] += w * s;
                }
            }
        }
        if (mp.has_plastic && cur_nlgeom) nl_symmetrize12(kc);
        return;
    }

    for (int g = 0; g < 4; g++) {
        const GpState &st = elem_st[g];
        const double w = wd_e[g];
        const double *jg = ji_e + 9 * g;
        double Hc[36];
        if (all_free) {
            const double hc[12] = {
                -(jg[0] + jg[3] + jg[6]), -(jg[1] + jg[4] + jg[7]), -(jg[2] + jg[5] + jg[8]),
                jg[0], jg[1], jg[2], jg[3], jg[4], jg[5], jg[6], jg[7], jg[8]
            };
            for (int c = 0; c < 4; c++)
                for (int i = 0; i < 3; i++) {
                    Hc[3 * (3 * c + i) + 0] = hc[3 * c + 0];
                    Hc[3 * (3 * c + i) + 1] = hc[3 * c + 1];
                    Hc[3 * (3 * c + i) + 2] = hc[3 * c + 2];
                }
        } else {
            double G[30];
            gp::grads(dN4 + 30 * g, jg, G);
            std::memset(Hc, 0, sizeof(Hc));
            for (int a = 0; a < 4; a++)
                for (int i = 0; i < 3; i++)
                    if (free_[3 * a + i])
                        for (int K = 0; K < 3; K++) Hc[3 * (3 * a + i) + K] += G[3 * a + K];
            for (int q = 0; q < 6; q++)
                for (int i = 0; i < 3; i++)
                    if (free_[3 * (4 + q) + i])
                        for (int K = 0; K < 3; K++) {
                            const double v = 0.5 * G[3 * (4 + q) + K];
                            Hc[3 * (3 * EDGE_I[q] + i) + K] += v;
                            Hc[3 * (3 * EDGE_J[q] + i) + K] += v;
                        }
        }
        NhGpCache local_nhc;
        const NhGpCache *nhp = nh_at(g, local_nhc);
        for (int col = 0; col < 12; col++) {
            const int j = col % 3;
            const double *hc_col = &Hc[3 * col];
            double dF[9] = {0}, dP[9];
            dF[3 * j + 0] = hc_col[0];
            dF[3 * j + 1] = hc_col[1];
            dF[3 * j + 2] = hc_col[2];
            eval_gp_dP(mp, cur_nlgeom, include_geo, spd_reg, st, nhp, elem_pl ? &elem_pl[g] : nullptr, dF, dP,
                       elem_eig ? &elem_eig[g] : nullptr);
            for (int row = 0; row < 12; row++) {
                const int i = row % 3;
                const double *hc_row = &Hc[3 * row];
                kc[12 * row + col] += w * (dP[3 * i + 0] * hc_row[0] + dP[3 * i + 1] * hc_row[1] + dP[3 * i + 2] * hc_row[2]);
            }
        }
    }
    if (mp.has_plastic && cur_nlgeom) nl_symmetrize12(kc);
}

} // namespace

// The pressures of LawContributor on q vectors
namespace {
struct SolidPressures final : PressureUnknowns {
    const Model &m;
    const NlSolidProblem &p;
    LawContributor &law;
    Vec &un, &fn; // on the nodes, lent by the problem: it uses them within one call only
    mutable Vec fq, g;
    SolidPressures(const Model &m_, const NlSolidProblem &p_, LawContributor &l, Vec &u, Vec &f) : m(m_), p(p_), law(l), un(u), fn(f) {}
    int count() const override { return law.n_pressures(); }
    void hold(bool on) override { law.hold_pressures(on); }
    void start() override { law.start_pressures(); }
    void volume(const Vec &dq, Vec &v) const override
    {
        m.expand(dq, un);
        law.volume(un.data(), v);
    }
    void add(const double *x, bool residual_b, Vec &y, bool exact = false) const
    {
        const auto all = [](size_t size, const auto &f) {
            if (fsspin::threads() > 1) fsspin::prange((long long)size, f);
            else f((std::ptrdiff_t)0, (std::ptrdiff_t)size);
        };
        fn.resize(3 * (size_t)m.n_nodes);
        all(fn.size(), [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::fill(fn.begin() + lo, fn.begin() + hi, 0.0); });
        law.pressure_force(x, fn, residual_b, exact);
        m.restrict(fn, fq);
        const char *fix = p.step_fixed().data();
        all(fq.size(), [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t i = lo; i < hi; i++)
                if (!fix[i]) y[(size_t)i] += fq[(size_t)i];
        });
    }
    void force(const Vec &x, Vec &y, bool exact) const override { add(x.data(), false, y, exact); }
    const Vec &stiffness() const override { return law.pressure_stiffness(); }
    const Vec &row_norm() const override { return law.pressure_row_norm(); }
    const Vec &schur() const override { return law.pressure_schur(); }
    const Vec &gap() const override { return law.pressure_gap(); }
    void set_step(const Vec &dq, const Vec &x) override
    {
        m.expand(dq, un);
        law.set_pressure_step(un.data(), x);
    }
    double mismatch(double alpha, Vec &y) const override
    {
        const double s = law.pressure_mismatch(alpha, g);
        add(g.data(), true, y);
        return s;
    }
    void take(double alpha) override { law.take_pressures(alpha); }
};
// The state of all Gauss points, new or copied, by all threads
template <class T> void fill_records(RecordVec<T> &v, size_t n)
{
    v.resize(n);
    auto f = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::uninitialized_fill(v.data() + lo, v.data() + hi, T()); };
    fsspin::prange((long long)n, f);
}
template <class T> void copy_records(RecordVec<T> &to, const RecordVec<T> &from)
{
    to.resize(from.size());
    auto f = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::copy(from.data() + lo, from.data() + hi, to.data() + lo); };
    fsspin::prange((long long)from.size(), f);
}
} // namespace

NlSolidProblem::NlSolidProblem(const Model &m) : m_(m), tangent_op_(*this)
{
    if (m_.jinv.empty() || m_.wdet.empty())
        fail("NlSolidProblem requires precomputed element reference geometry (jinv, wdet)");
    fs_tet10_ref_grads4(dN4_);
    for (int k = 0; k < 120; k++) dN4_f32_[k] = (float)dN4_[k];
    for (int g = 0; g < 4; g++) {
        double L[4];
        for (int a = 0; a < 4; a++) L[a] = (a == g) ? FS_GA : FS_GB;
        double *Ng = N4_ + 10 * g;
        for (int a = 0; a < 4; a++) Ng[a] = L[a] * (2.0 * L[a] - 1.0);
        for (int q = 0; q < 6; q++) Ng[4 + q] = 4.0 * L[EDGE_I[q]] * L[EDGE_J[q]];
    }

    for (int gp = 0; gp < FACE_NGP; gp++) {
        tri6_shape(FACE_GP[gp].xi, FACE_GP[gp].eta, tri7_N_[gp], tri7_dNx_[gp], tri7_dNe_[gp]);
        tri7_w_[gp] = FACE_GP[gp].w;
    }

    // Activate zero-latency spin team for parallel matrix-free applies & BLAS
    const int max_t = std::max(1, omp_get_max_threads());
    if (m_.n_elems >= 512 && max_t > 1 && fsspin::threads() == 0) fsspin::start(max_t);
    nt_ = (m_.n_elems < 512) ? 1 : (fsspin::threads() > 0 ? std::min(max_t, fsspin::threads()) : max_t);
    use_spin_ = (nt_ > 1 && fsspin::threads() >= nt_);

    // Element-weighted node-range partitioning (matches pmg.cpp load balance across corner/midside nodes)
    std::vector<int> nw((size_t)m_.n_nodes, 0);
    for (int v : m_.tets) nw[(size_t)v]++;
    nlo_.assign((size_t)nt_ + 1, m_.n_nodes);
    nlo_[0] = 0;
    long long run = 0, total_inc = (long long)m_.tets.size();
    int cur_t = 1;
    for (int k = 0; k < m_.n_nodes && cur_t < nt_; k++) {
        run += nw[(size_t)k];
        while (cur_t < nt_ && run >= total_inc * cur_t / nt_) nlo_[(size_t)cur_t++] = k + 1;
    }
    std::vector<int> node_owner((size_t)m_.n_nodes, 0);
    for (int r = 0; r < nt_; r++)
        for (int k = nlo_[(size_t)r]; k < nlo_[(size_t)r + 1]; k++) node_owner[(size_t)k] = r;

    el_in_.resize((size_t)nt_);
    el_bd_.resize((size_t)nt_);
    elem_owner_.resize((size_t)m_.n_elems);
    for (int e = 0; e < m_.n_elems; e++) {
        const int *c = &m_.tets[10 * (size_t)e];
        int t0 = node_owner[(size_t)c[0]], t1 = t0;
        for (int a = 1; a < 10; a++) {
            const int ta = node_owner[(size_t)c[a]];
            if (ta < t0) t0 = ta;
            if (ta > t1) t1 = ta;
        }
        elem_owner_[(size_t)e] = t0;
        if (t0 == t1) {
            el_in_[(size_t)t0].push_back(e);
        } else {
            for (int t = t0; t <= t1; t++) {
                bool hits = false;
                for (int a = 0; a < 10; a++) {
                    if (node_owner[(size_t)c[a]] == t) { hits = true; break; }
                }
                if (hits) el_bd_[(size_t)t].push_back(e);
            }
        }
    }

    if (m_.has_model_change) {
        el_in_all_ = el_in_;
        el_bd_all_ = el_bd_;
        // Strain-free birth (ccx's default for ADD, ADD=STRAIN FREE): the offset is a strain of the elastic law
        // (sf_s0_) or, for J2 plastic elements, of the mechanical strain before the return mapping (sf_eps0_,
        // sf_D0_), so hyperelastic elements cannot be added that way.
        for (const auto &sd : m_.step_data)
            for (int e : sd.added_strain_free) {
                has_sf_ = true;
                const auto &mp = m_.materials[(size_t)(m_.single_material ? 0 : m_.elem_mat[(size_t)e])];
                if (mp.is_hyperelastic)
                    fail("*MODEL CHANGE, ADD=STRAIN FREE (the ccx default for ADD) is handled for linear elastic "
                         "and plastic elements only; use ADD=WITH STRAIN for hyperelastic elements");
            }
    }
    // Curvature flag per element (fixed geometry): computed once, the lazily rebuilt SIMD layout only groups by it.
    {
    const int E = m_.n_elems;
    elem_is_curv_.assign((size_t)E, 0);
    auto check_curv = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t e = lo; e < hi; e++) {
            const double *ji = &m_.jinv[36 * (size_t)e];
            const double *wd = &m_.wdet[4 * (size_t)e];
            double s = 0.0, dmax = 0.0, wdmax = 0.0;
            for (int k = 0; k < 9; k++) s = std::max(s, std::fabs(ji[k]));
            const double aw0 = std::fabs(wd[0]);
            for (int g = 1; g < 4; g++) {
                wdmax = std::max(wdmax, std::fabs(wd[g] - wd[0]));
                const double *jg = ji + 9 * g;
                for (int k = 0; k < 9; k++) dmax = std::max(dmax, std::fabs(jg[k] - ji[k]));
            }
            elem_is_curv_[(size_t)e] = (dmax > 1e-6 * s || wdmax > 1e-6 * aw0) ? 1 : 0;
        }
    };
    if (use_spin_ && E > 4096) fsspin::prange(E, check_curv);
    else check_curv(0, E);
    }
    if (!m_.has_law) build_simd_layout();
    else { // with the law, on first use; begin_step decides what the kernels keep
        slices_.resize((size_t)nt_);
        for (int t = 0; t < nt_; t++) { slices_[(size_t)t].lo = nlo_[(size_t)t]; slices_[(size_t)t].hi = nlo_[(size_t)t + 1]; }
    }

    has_eig_ = m_.has_eigenstrain; // rubber has it in law_ alone (model.cpp)
    if (has_sf_) {
        has_eig_ = true; // the birth offset runs on the eigenstrain (per-Gauss-point state) path
        sf_s0_.assign(24 * (size_t)m_.n_elems, 0.0);
        sf_on_.assign((size_t)m_.n_elems, 0);
        if (m_.has_plastic) {
            sf_eps0_.assign(24 * (size_t)m_.n_elems, 0.0);
            sf_D0_.assign(24 * (size_t)m_.n_elems, 0.0);
        }
    }
#ifdef FS_NL_HAVE_SIMD
    // FS_NL_REDUCED_F32=0: models with rigid bodies keep the per-Gauss-point state and the FP64 tangent.
    const char *env_red = std::getenv("FS_NL_REDUCED_F32");
    reduced_f32_ = !(env_red && std::atoi(env_red) == 0);
    compact_state_ = !m_.has_plastic && m_.n_elems > 64 && (!reduced() || (reduced_f32_ && !has_eig_));
    // FS_NL_NO_COMPACT=1 keeps the per-Gauss-point state arrays (reference path for tests and debugging).
    if (const char *nc = std::getenv("FS_NL_NO_COMPACT")) if (nc[0] == '1') compact_state_ = false;
    // FS_NL_F64_STATE=1: the product in double takes the state of the tangent in double too (reference path for tests).
    if (const char *fs8 = std::getenv("FS_NL_F64_STATE")) f64_state_ = fs8[0] == '1';
#else
    compact_state_ = false;
#endif
    if (has_sf_) sf_birth_step_.assign((size_t)m_.n_elems, -1);
    if (has_eig_ && !compact_state_) {
        // Exact eigenstrain SVK NLGEOM tangent cache: per-Gauss-point path only. Compact state runs eigenstrain on the
        // SIMD layout (FP64 eig_compact residual, eig_tan_f_scale tangent) and keeps no Gauss-point arrays.
        bool any_svk = false;
        for (const auto &mp : m_.materials) any_svk = any_svk || (!mp.has_plastic && !mp.is_hyperelastic);
        if (any_svk) {
            eig_svk_.resize(4 * (size_t)m_.n_elems);
            eig_svk_committed_.resize(4 * (size_t)m_.n_elems);
        }
    }
    lean_ = m_.has_plastic && !has_eig_ && !m_.has_model_change;
    if (const char *nc = std::getenv("FS_NL_NO_COMPACT")) lean_ = lean_ && nc[0] != '1';
    follow_ = lean_ && (m_.has_contact || loads_repeat());
    if (const char *fp = std::getenv("FS_NL_PATH")) follow_ = lean_ && fp[0] == '1';
    if (lean_) {
        hist_.resize(4 * (size_t)m_.n_elems);
        auto zero = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::fill(hist_.begin() + lo, hist_.begin() + hi, GpHist{}); };
        fsspin::prange((long long)hist_.size(), zero);
        u_state_.assign(3 * (size_t)m_.n_nodes, 0.0);
        u_base_ = u_state_;
        if (m_.has_hyperelastic) nh_cache_.resize(4 * (size_t)m_.n_elems);
    } else if (!compact_state_) {
        fill_records(state_committed_, 4 * (size_t)m_.n_elems);
        fill_records(state_trial_, 4 * (size_t)m_.n_elems);
        if (m_.has_hyperelastic) nh_cache_.resize(4 * (size_t)m_.n_elems);
        if (m_.has_plastic) {
            fill_records(plastic_cache_, 4 * (size_t)m_.n_elems);
            fill_records(plastic_cache_committed_, 4 * (size_t)m_.n_elems);
        }
    } else {
        if (!m_.has_law) { elem_avg_svk_.resize(avg_size(false)); elem_avg_nh_.resize(avg_size(true)); } // otherwise begin_step
    }
    diag_q_.assign((size_t)m_.nq(), 1.0);
    diag3_q_.assign(6 * (size_t)m_.nq_nodes, 0.0);
    // u_cur_nodes_ stands in for q_cur_ where every node has its own three dofs, in the axes of the node or not (q_of_nodes).
    if (!own_dofs()) q_cur_.assign((size_t)m_.nq(), 0.0);
    if (m_.has_nlgeom || m_.has_hyperelastic) {
        for (const auto &s : m_.slaves) {
            const auto it = std::find(rigid_rot_.begin(), rigid_rot_.end(), s.rot_q);
            rigid_of_.push_back((int)(it - rigid_rot_.begin()));
            if (it == rigid_rot_.end()) rigid_rot_.push_back(s.rot_q);
        }
        rigid_.resize(rigid_rot_.size());
        rigid_trial_ = rigid_;
    }
    u_cur_nodes_.assign(3 * (size_t)m_.n_nodes, 0.0);
    // u_scratch_, f_int_nodes_, f_ext_nodes_, du_nodes_ and y_nodes_ (3 n_nodes each) are sized where a path that
    // works in the node layout (slaves, transforms, contributors) first needs them; the direct-q path never does.
    u4_f32_.resize(4 * (size_t)m_.n_nodes);
    f4_f32_.resize(4 * (size_t)m_.n_nodes);
    if (has_eig_) {
        bool any_ee = false;
        for (const auto &sd : m_.step_data) any_ee = any_ee || !sd.elem_eigen.empty() || sd.elem_eigen_reset;
        if (any_ee) {
            eig_start_.assign(6 * (size_t)m_.n_elems, 0.0);
            eig_end_.assign(6 * (size_t)m_.n_elems, 0.0);
        }
        if (m_.has_temperature && m_.T_init.size() == (size_t)m_.n_nodes) {
            Tgp0_.resize(4 * (size_t)m_.n_elems);
            interp_gp_temp(m_.T_init, Tgp0_);
            Tgp_start_ = Tgp0_;
            Tgp_end_ = Tgp0_;
        }
    }

    if (!m_.ties.empty()) {
        auto c = std::make_unique<TieContributor>(m_);
        tie_c_ = c.get();
        add_contributor(std::move(c));
    }
    if (!m_.contacts.empty()) {
        add_contributor(std::make_unique<ContactContributor>(m_));
        contributors_.back()->friction_follows(follow_);
    }
    if (!m_.springs.empty()) {
        add_contributor(std::make_unique<SpringContributor>(m_));
    }
    if (m_.has_aniso) {
        auto c = std::make_unique<AnisoContributor>(m_, *this);
        aniso_ = c.get();
        add_contributor(std::move(c));
    }
    if (m_.has_law) {
        auto c = std::make_unique<LawContributor>(m_, *this);
        law_ = c.get();
        simd_layout_dirty_ = true; // the layout above was built without the groups of the law
        if (c->n_pressures()) pressures_ = std::make_unique<SolidPressures>(m_, *this, *c, u_scratch_, f_ext_nodes_);
        add_contributor(std::move(c));
    }
    if (m_.has_spin_large) add_contributor(std::make_unique<SpinContributor>(m_, *this));
    if (m_.has_dynamic) {
        auto c = std::make_unique<DynamicsContributor>(m_, *this);
        dyn_ = c.get();
        add_contributor(std::move(c));
    }
}

NlSolidProblem::~NlSolidProblem() = default;

void NlSolidProblem::add_mass(double s, bool in_step)
{
    add_contributor(std::make_unique<DynamicsContributor>(m_, *this, s));
    if (in_step) contributors_.back()->begin_step(cur_step_, cur_nlgeom_, step_fixed());
}

// The SIMD groups list only the active elements, so a *MODEL CHANGE marks the layout dirty and the next kernel that
// reads slices_ rebuilds it (begin_step replays for post-processing then rebuild nothing).
void NlSolidProblem::ensure_simd_layout() const
{
    if (simd_layout_dirty_) const_cast<NlSolidProblem *>(this)->build_simd_layout();
    if (aniso_ && ani_ver_ != aniso_->version()) const_cast<NlSolidProblem *>(this)->pack_aniso();
}

void NlSolidProblem::pack_aniso()
{
    // place of C(i, j) in the 21 numbers for i = j and for the lam coupling of xx, yy, zz
    static const int DG[6] = {0, 6, 11, 15, 18, 20}, OF[3] = {1, 2, 7};
    auto pack_t = [&](int t) {
        for (SimdGroup &gr : slices_[(size_t)t].groups) {
            gr.is_ani = false;
            if (gr.is_nh || gr.is_pl || gr.n_el == 0) continue;
            for (int e : gr.elems) if (aniso_->row_of(e, 0) >= 0) { gr.is_ani = true; break; }
            if (!gr.is_ani) continue;
            const int n_wd = gr.is_curv ? 4 : 1;
            gr.wd8.resize((size_t)gr.nb8 * n_wd * 8);
            gr.ani_at.resize((size_t)gr.nb8);
            gr.ani_step.resize((size_t)gr.nb8);
            struct Key { int row; double lam, mu; bool operator==(const Key &o) const { return row == o.row && lam == o.lam && mu == o.mu; } };
            auto keys = [&](int b, Key k[4][8]) { // true: one stiffness for the whole block
                bool same = true;
                for (int l = 0; l < 8; l++) {
                    const int idx = 8 * b + l, e = gr.elems[(size_t)(idx < gr.n_el ? idx : 8 * b)];
                    double lam, mu;
                    m_.elem_lame(e, lam, mu);
                    for (int g = 0; g < 4; g++) {
                        k[g][l] = {aniso_->row_of(e, g), lam, mu};
                        same = same && k[g][l] == k[0][0];
                    }
                }
                return same;
            };
            Key k[4][8], last{-2, 0.0, 0.0};
            int nv = 0, last_at = 0;
            for (int b = 0; b < gr.nb8; b++) {
                const bool same = keys(b, k);
                if (same && k[0][0] == last) { gr.ani_at[(size_t)b] = last_at; gr.ani_step[(size_t)b] = 0; continue; }
                gr.ani_at[(size_t)b] = nv;
                gr.ani_step[(size_t)b] = same ? 0 : 21;
                if (same) { last = k[0][0]; last_at = nv; }
                nv += same ? 21 : 84;
            }
            gr.ani8.resize((size_t)nv * 8);
            for (int b = 0; b < gr.nb8; b++) {
                keys(b, k);
                for (int g = 0; g < (gr.ani_step[(size_t)b] ? 4 : 1); g++) {
                    float *dst = &gr.ani8[(size_t)(gr.ani_at[(size_t)b] + 21 * g) * 8];
                    for (int l = 0; l < 8; l++) {
                        const Key &q = k[g][l];
                        const float *d = q.row >= 0 ? aniso_->row_data(q.row) : nullptr;
                        double c[21];
                        for (int i = 0; i < 21; i++) c[i] = d ? (double)d[i] : 0.0;
                        for (int i = 0; i < 6; i++) c[DG[i]] += i < 3 ? q.lam + 2.0 * q.mu : q.mu;
                        for (int i = 0; i < 3; i++) c[OF[i]] += q.lam;
                        for (int i = 0; i < 21; i++) dst[8 * i + l] = (float)c[i];
                    }
                }
                for (int l = 0; l < 8; l++) {
                    const int idx = 8 * b + l;
                    const double *wd = &m_.wdet[4 * (size_t)gr.elems[(size_t)(idx < gr.n_el ? idx : 8 * b)]];
                    for (int g = 0; g < n_wd; g++)
                        gr.wd8[((size_t)b * n_wd + (size_t)g) * 8 + (size_t)l] =
                            idx >= gr.n_el ? 0.0f : (float)(gr.is_curv ? wd[g] : 0.25 * (wd[0] + wd[1] + wd[2] + wd[3]));
                }
            }
        }
    };
    if (use_spin_) fsspin::pfor(nt_, pack_t);
    else for (int t = 0; t < nt_; t++) pack_t(t);
    ani_ver_ = aniso_->version();
}

void NlSolidProblem::ensure_law_state(bool smoother) const
{
#ifdef FS_NL_HAVE_SIMD
    if (law_state_dirty_) {
        law_state_dirty_ = false;
        law_mean_dirty_ = true;
        law_->share_tangent();
    }
    if (!smoother || !law_mean_dirty_) return;
    law_mean_dirty_ = false;
    for (ThreadSlice &sl : const_cast<std::vector<ThreadSlice> &>(slices_))
        for (SimdGroup &gr : sl.law) gr.st8_sm.resize((size_t)gr.nb8 * 36 * 8);
    auto pack = [&](int t) { // the mean of the four points, for the smoother
        for (const SimdGroup &gr : slices_[(size_t)t].law)
            for (int b = 0; b < gr.nb8; b++) {
                fs_v8f buf[144];
                const float *s = reinterpret_cast<const float *>(law_->tangent_block(gr.law_at + (size_t)b, buf));
                float *d = const_cast<float *>(&gr.st8_sm[(size_t)b * 288]);
                for (size_t k = 0; k < 288; k++) d[k] = 0.25f * (s[k] + s[288 + k] + s[576 + k] + s[864 + k]);
            }
    };
    if (use_spin_) fsspin::pfor(nt_, pack);
    else {
#pragma omp parallel num_threads(nt_)
        pack(omp_get_thread_num());
    }
#endif
}

bool NlSolidProblem::contributors_outside_kernels() const
{
#ifdef FS_NL_HAVE_SIMD
    for (const auto &c : contributors_)
        if (c.get() != aniso_ && (c.get() != law_ || law_->has_volume_part())) return true;
    return false;
#else
    return !contributors_.empty();
#endif
}

void NlSolidProblem::add_contributor_tangent(const Vec &du, Vec &y, bool aniso_done) const
{
    for (const auto &c : contributors_) {
        if (aniso_done && c.get() == aniso_) continue;
#ifdef FS_NL_HAVE_SIMD
        if (c.get() == law_ && !law_scalar_) { law_->apply_rest(du.data(), y.data()); continue; }
#endif
        c->apply_tangent(u_cur_nodes_, cur_lambda_, du, y);
    }
}

// The double-precision geometry of four elements, side by side: built where it is used, from the model, instead of kept
struct NlSolidProblem::Block4 {
    int conn[40];              // 3 * node, the four lanes of node a at 4 * a
    fs_v4 ji[36];              // 9, curved: 36
    fs_v4 wd[4], wl[4], wm[4]; // 1, curved: 4; the same times m1 and m2
    fs_v4 m1, m2;              // (lam, mu) for SVK; (C10, 1/D1) for NH
};

inline void NlSolidProblem::load_block4(const SimdGroup &gr, int b, Block4 &k) const
{
    const int *c8 = &gr.conn8[(size_t)(b >> 1) * 80 + (size_t)(4 * (b & 1))]; // 4 * node, 8 lanes
    const int left = gr.n_el - 4 * b;
    if (left >= 4) {
        for (int a = 0; a < 10; a++) for (int l = 0; l < 4; l++) k.conn[4 * a + l] = c8[8 * a + l] / 4 * 3;
    } else {
        for (int a = 0; a < 10; a++) for (int l = 0; l < 4; l++) k.conn[4 * a + l] = c8[8 * a + (l < left ? l : 0)] / 4 * 3;
    }
    if (gr.is_pl) return;
    double ji[36][4], wd[4][4], m1[4], m2[4];
    const int n_ji = gr.is_curv ? 36 : 9, n_wd = gr.is_curv ? 4 : 1;
    for (int l = 0; l < 4; l++) {
        const bool valid = l < left;
        const int e = gr.elems[(size_t)(4 * b + (valid ? l : 0))];
        const double *j = &m_.jinv[36 * (size_t)e], *w = &m_.wdet[4 * (size_t)e];
        if (gr.is_curv) {
            for (int i = 0; i < 36; i++) ji[i][l] = j[i];
            for (int g = 0; g < 4; g++) wd[g][l] = valid ? w[g] : 0.0;
        } else {
            for (int i = 0; i < 9; i++) ji[i][l] = 0.25 * (j[i] + j[9 + i] + j[18 + i] + j[27 + i]);
            wd[0][l] = valid ? 0.25 * (w[0] + w[1] + w[2] + w[3]) : 0.0;
        }
        if (gr.is_nh) {
            const auto &mp = m_.materials[m_.single_material ? 0 : (size_t)m_.elem_mat[(size_t)e]];
            m1[l] = mp.C10;
            m2[l] = 1.0 / mp.D1;
        } else m_.elem_lame(e, m1[l], m2[l]);
    }
    for (int i = 0; i < n_ji; i++) k.ji[i] = *reinterpret_cast<const fs_v4 *>(ji[i]);
    k.m1 = *reinterpret_cast<const fs_v4 *>(m1);
    k.m2 = *reinterpret_cast<const fs_v4 *>(m2);
    for (int g = 0; g < n_wd; g++) {
        k.wd[g] = *reinterpret_cast<const fs_v4 *>(wd[g]);
        k.wl[g] = k.wd[g] * k.m1;
        k.wm[g] = k.wd[g] * k.m2;
    }
}

size_t NlSolidProblem::avg_size(bool nh) const
{
    const size_t n = (size_t)m_.n_elems;
    if (!nh && !svk_state_ && !m_.has_law) return 0; // F = I, S = 0
    return nh ? (m_.has_hyperelastic ? 17 * n : 0) : (!m_.has_hyperelastic || !m_.single_material ? 15 * n : 0);
}

// The tangent of the linear elastic elements needs a state only with NLGEOM: its arrays come with the first such step
void NlSolidProblem::set_nlgeom(bool on)
{
    cur_nlgeom_ = on;
    if (!on || svk_state_) return;
    svk_state_ = true;
    if (compact_state_ && !m_.has_law) elem_avg_svk_.resize(avg_size(false)); // otherwise begin_step
    for (ThreadSlice &sl : slices_)
        for (SimdGroup &gr : sl.groups)
            if (!gr.is_nh && !gr.is_pl && gr.nb8 > 0) {
                gr.st8.resize((size_t)gr.nb8 * 480);
                gr.st8_sm.resize((size_t)gr.nb8 * 72);
            }
}

bool NlSolidProblem::law_only(int e) const { return law_ && law_->full() && law_->index_of(e) >= 0; }

void NlSolidProblem::set_plastic_form(SimdGroup &gr) const
{
#ifdef FS_NL_HAVE_SIMD
    gr.pl_small = !gr.is_curv && !cur_nlgeom_;
#endif
    const size_t n = (size_t)gr.nb8 * 8 * (gr.pl_small ? 54 : 116), n_sm = gr.pl_small ? 0 : (size_t)gr.nb8 * 8 * 29;
    if (gr.st8.size() != n) { NoInitVec<float>().swap(gr.st8); gr.st8.resize(n); }
    if (gr.st8_sm.size() != n_sm) { NoInitVec<float>().swap(gr.st8_sm); gr.st8_sm.resize(n_sm); }
    gr.pl_on.assign(gr.pl_small ? (size_t)gr.nb8 : 0, 0);
}

void NlSolidProblem::build_simd_layout()
{
    simd_layout_dirty_ = false;
    simd_layout_ver_++;
    c_grp_ready_ = false; // c_t_pl_at_ points into the arrays built here
    ani_ver_ = 0;
    st4_dirty_ = true; // st4 is freed below; ensure_tangent_state_f64 allocates and packs it again
    st8_is_tangent_ = false;
    law_state_dirty_ = law_ != nullptr;
    slices_.resize((size_t)nt_);
    auto build_t = [&](int t) {
        ThreadSlice &sl = slices_[t];
        sl.lo = nlo_[t];
        sl.hi = nlo_[t + 1];
        for (int g = 0; g < 12; g++) {
            const int mk = (g % 6) / 2;
            sl.groups[g].is_bd = (g >= 6);
            sl.groups[g].is_nh = (mk == 1);
            sl.groups[g].is_pl = (mk == 2);
            sl.groups[g].is_curv = (g & 1) != 0;
            sl.groups[g].elems.clear();
        }
        for (int e : el_in_[t]) {
            if (law_only(e)) continue;
            const int mi = m_.single_material ? 0 : m_.elem_mat[e];
            const auto &mp = m_.materials[mi];
            const int mk = mp.has_plastic ? 2 : (mp.is_hyperelastic ? 1 : 0);
            const int gid = mk * 2 + (elem_is_curv_[e] ? 1 : 0);
            sl.groups[gid].elems.push_back(e);
        }
        for (int e : el_bd_[t]) {
            if (law_only(e)) continue;
            const int mi = m_.single_material ? 0 : m_.elem_mat[e];
            const auto &mp = m_.materials[mi];
            const int mk = mp.has_plastic ? 2 : (mp.is_hyperelastic ? 1 : 0);
            const int gid = 6 + mk * 2 + (elem_is_curv_[e] ? 1 : 0);
            sl.groups[gid].elems.push_back(e);
        }
        for (int bd = 0; bd < 2 && law_; bd++) {
            SimdGroup &gr = sl.law[bd];
            gr.is_bd = bd == 1;
            gr.elems.clear();
            for (int e : bd ? el_bd_[t] : el_in_[t]) if (law_->index_of(e) >= 0) gr.elems.push_back(e);
            gr.n_el = (int)gr.elems.size();
            gr.nb8 = (gr.n_el + 7) / 8;
            gr.conn8.resize((size_t)gr.nb8 * 80);
            for (int i = 0; i < 8 * gr.nb8; i++) {
                const int *c = &m_.tets[10 * (size_t)gr.elems[(size_t)(i < gr.n_el ? i : i / 8 * 8)]];
                for (int a = 0; a < 10; a++) gr.conn8[(size_t)(i / 8) * 80 + (size_t)(8 * a + i % 8)] = 4 * c[a];
            }
            for (int &e : gr.elems) e = law_->index_of(e);
        }

        for (int gid = 0; gid < 12; gid++) {
            SimdGroup &gr = sl.groups[gid];
            gr.n_el = (int)gr.elems.size();
            if (gr.n_el == 0) {
                // A *MODEL CHANGE can empty a group: drop its blocks so no kernel runs the previous mask's elements.
                gr.nb4 = 0;
                gr.nb8 = 0;
                NoInitVec<double>().swap(gr.st4);
                for (auto *v : {&gr.ji8, &gr.wl8, &gr.wm8, &gr.st8, &gr.st8_sm}) std::remove_pointer_t<decltype(v)>().swap(*v);
                decltype(gr.conn8)().swap(gr.conn8);
                continue;
            }
            const bool is_svk = !gr.is_nh && !gr.is_pl;
            const int n_ji = gr.is_curv ? 36 : 9;
            const int n_wd = gr.is_curv ? 4 : 1;
            const int st_stride = gr.is_nh ? 17 : 15;
            const int sm_stride = gr.is_nh ? 17 : 9;

            gr.nb4 = (gr.n_el + 3) / 4;
            // The FP64 tangent state is packed only by ensure_tangent_state_f64 (the FP32 st8 path is the main one):
            // it is allocated there on first use instead of here.
            NoInitVec<double>().swap(gr.st4);

            // Pack 8-wide FP32 static geometry & padded 4-float/node connectivity (4 * c[a])
            gr.nb8 = (gr.n_el + 7) / 8;
            gr.conn8.resize((size_t)gr.nb8 * 80);
            if (is_svk) {
                gr.ji8.resize((size_t)gr.nb8 * n_ji * 8);
                gr.wl8.resize((size_t)gr.nb8 * n_wd * 8);
                gr.wm8.resize((size_t)gr.nb8 * n_wd * 8);
            }
            const bool state = !is_svk || svk_state_;
            if (gr.is_pl) set_plastic_form(gr);
            else {
                gr.st8.resize(state ? (size_t)gr.nb8 * 4 * st_stride * 8 : 0);
                gr.st8_sm.resize(state ? (size_t)gr.nb8 * sm_stride * 8 : 0);
            }
            for (int b = 0; b < gr.nb8; b++) {
                const int e_pad = gr.elems[(size_t)(8 * b)];
                for (int l = 0; l < 8; l++) {
                    const int idx = 8 * b + l;
                    const bool valid = idx < gr.n_el;
                    const int e = valid ? gr.elems[(size_t)idx] : e_pad;
                    const int *c = &m_.tets[10 * (size_t)e];
                    for (int a = 0; a < 10; a++) gr.conn8[(size_t)b * 80 + 8 * a + l] = 4 * c[a];
                    if (is_svk) {
                        const double *ji = &m_.jinv[36 * (size_t)e];
                        if (!gr.is_curv) {
                            for (int k = 0; k < 9; k++)
                                gr.ji8[((size_t)b * 9 + k) * 8 + l] = (float)(0.25 * (ji[k] + ji[9 + k] + ji[18 + k] + ji[27 + k]));
                        } else {
                            for (int k = 0; k < 36; k++) gr.ji8[((size_t)b * 36 + k) * 8 + l] = (float)ji[k];
                        }
                        double lam, mu;
                        m_.elem_lame(e, lam, mu);
                        const double *wd = &m_.wdet[4 * (size_t)e];
                        if (!gr.is_curv) {
                            const double wd_avg = 0.25 * (wd[0] + wd[1] + wd[2] + wd[3]);
                            gr.wl8[(size_t)b * 8 + l] = valid ? (float)(wd_avg * lam) : 0.0f;
                            gr.wm8[(size_t)b * 8 + l] = valid ? (float)(wd_avg * mu) : 0.0f;
                        } else {
                            for (int k = 0; k < 4; k++) {
                                gr.wl8[((size_t)b * 4 + k) * 8 + l] = valid ? (float)(wd[k] * lam) : 0.0f;
                                gr.wm8[((size_t)b * 4 + k) * 8 + l] = valid ? (float)(wd[k] * mu) : 0.0f;
                            }
                        }
                    }
                }
            }
        }
    };
    if (use_spin_) fsspin::pfor(nt_, build_t);
    else {
#pragma omp parallel num_threads(nt_)
        build_t(omp_get_thread_num());
    }
    if (!law_) return;
    std::vector<const std::vector<int> *> groups;
    for (const ThreadSlice &sl : slices_) for (const SimdGroup &gr : sl.law) groups.push_back(&gr.elems);
    const std::vector<size_t> first = law_->lay_out(groups);
    for (size_t k = 0; k < first.size(); k++) {
        slices_[k / 2].law[k % 2].law = law_;
        slices_[k / 2].law[k % 2].law_at = first[k];
    }
}

void NlSolidProblem::recompute_compact_state_from_u(const double *up, double lambda, bool use_committed_eig)
{
    tan_lambda_ = lambda;
    tan_use_committed_eig_ = use_committed_eig;
#ifdef FS_NL_HAVE_SIMD
    ensure_simd_layout();
    float *avg_svk = elem_avg_svk_.empty() ? nullptr : elem_avg_svk_.data();
    float *avg_nh = elem_avg_nh_.empty() ? nullptr : elem_avg_nh_.data();
    const int mip_mode = mip() ? mip_tan_mode_ : 0;
    const double *mip_ref = mip_tan_ref_.data();
    const int *eown = elem_owner_.data();
    auto pack_t = [&](int t) {
        ThreadSlice &sl = slices_[t];
        for (int gid = 0; gid < 12; gid++) {
            SimdGroup &gr = sl.groups[gid];
            if (gr.nb4 == 0 || gr.is_pl || (!gr.is_nh && !cur_nlgeom_)) continue;
            for (int b = 0; b < gr.nb4; b++) {
                Block4 g4;
                load_block4(gr, b, g4);
                const int *cb = g4.conn;
                const int nl = (b + 1 < gr.nb4) ? 4 : (gr.n_el - 4 * b);
                if (has_eig_ && !gr.is_nh) {
                    // Eigenstrain / strain-free SVK: FP64 per-element states (eigen_svk_stress), FP32 pack.
                    GpState stl[4][4];
                    for (int l = 0; l < nl; l++) eig_tan_elem_state(gr.elems[(size_t)(4 * b + l)], up, stl[l]);
                    fs_v4 F_out[4][9], S_out[4][6];
                    nl_lanes_to_v4(stl, F_out, S_out);
                    nl_pack_svk_b4_to_f32(gr.is_curv, gr.is_bd, t, b, nl,
                                          gr.elems.data(), eown, g4.wd, F_out, S_out,
                                          gr.st8.data(), gr.st8_sm.data(), avg_svk);
                    continue;
                }
                fs_v4 ue[30], fe[30];
                nl_gather_v4(cb, up, ue);
                if (!gr.is_nh) {
                    fs_v4 F_out[4][9], S_out[4][6], J_out[4];
                    if (!gr.is_curv) fs_nl_svk_res_b4_aff(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe, F_out, S_out, J_out);
                    else fs_nl_svk_res_b4_curv(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe, F_out, S_out, J_out);
                    if (cur_pert_lin_buckle_ && !has_eig_) nl_linear_stress_v4(g4.m1, g4.m2, F_out, S_out);
                    if (mip_mode) nl_mip_stress_b4(mip_mode, cb, mip_ref, g4.ji, gr.is_curv, g4.m1, g4.m2, F_out, S_out);
                    nl_pack_svk_b4_to_f32(gr.is_curv, gr.is_bd, t, b, nl,
                                          gr.elems.data(), eown, g4.wd, F_out, S_out,
                                          gr.st8.data(), gr.st8_sm.data(), avg_svk);
                } else {
                    fs_v4 F_out[4][9], S_out[4][6], J_out[4], Ci_out[4][6], c_iso_out[4], k1_out[4], k2_out[4], k3_out[4];
                    if (!gr.is_curv) fs_nl_nh_res_b4_aff(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe,
                                                         F_out, S_out, J_out, Ci_out, c_iso_out, k1_out, k2_out, k3_out);
                    else fs_nl_nh_res_b4_curv(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe,
                                              F_out, S_out, J_out, Ci_out, c_iso_out, k1_out, k2_out, k3_out);
                    nl_pack_nh_b4_to_f32(gr.is_curv, gr.is_bd, t, b, nl,
                                         gr.elems.data(), eown, g4.ji, g4.wd,
                                         F_out, J_out, c_iso_out, k1_out, k2_out, k3_out,
                                         gr.st8.data(), gr.st8_sm.data(), avg_nh);
                }
            }
            nl_zero_odd_tail_f32(gr.is_nh, gr.nb4, gr.nb8, gr.st8.data(), gr.st8_sm.data());
        }
    };
    if (use_spin_) fsspin::pfor(nt_, pack_t);
    else {
#pragma omp parallel num_threads(nt_)
        pack_t(omp_get_thread_num());
    }
#else
    (void)up;
#endif
}

void NlSolidProblem::pack_tangent_state_f32(bool compute_diag3)
{
    ensure_simd_layout();
    st8_is_tangent_ = true; // compact: update_tangent has packed it already
#ifdef FS_NL_HAVE_SIMD
    if (compact_state_) {
        if (!compute_diag3) return;
        double *d3p = diag3_q_.data();
        double *dp = diag_q_.data();
        auto diag_f32_t = [&](int t) {
            const ThreadSlice &sl = slices_[t];
            const int lo = sl.lo, hi = sl.hi;
            std::memset(d3p + 6 * (size_t)lo, 0, 6 * (size_t)(hi - lo) * sizeof(double));
            for (int gid = 0; gid < 12; gid++) {
                const SimdGroup &gr = sl.groups[gid];
                if (gr.nb8 == 0 || gr.is_pl) continue;
                const int n_ji = gr.is_curv ? 36 : 9;
                const int n_wd = gr.is_curv ? 4 : 1;
                const int *cp8 = gr.conn8.data();
                const fs_v8f *jip8 = gr.is_nh ? nullptr : reinterpret_cast<const fs_v8f *>(gr.ji8.data());
                const fs_v8f *wlp8 = gr.is_nh ? nullptr : reinterpret_cast<const fs_v8f *>(gr.wl8.data());
                const fs_v8f *wmp8 = gr.is_nh ? nullptr : reinterpret_cast<const fs_v8f *>(gr.wm8.data());
                const fs_v8f *stp8 = reinterpret_cast<const fs_v8f *>(gr.st8.data());
                const int st_n = gr.is_nh ? 68 : 60;
                for (int b8 = 0; b8 < gr.nb8; b8++) {
                    fs_v8f d3e[60];
                    if (!gr.is_nh) {
                        fs_nl_diag3_svk_b8f(dN4_f32_, jip8 + (size_t)b8 * n_ji, gr.is_curv ? 1 : 0,
                                            wlp8 + (size_t)b8 * n_wd, wmp8 + (size_t)b8 * n_wd,
                                            stp8 + (size_t)b8 * st_n, cur_nlgeom_ ? 1 : 0, d3e);
                    } else {
                        fs_nl_diag3_nh_b8f(dN4_f32_, stp8 + (size_t)b8 * st_n, d3e);
                    }
                    const int nv = (b8 + 1 < gr.nb8) ? 8 : (gr.n_el - 8 * b8);
                    const int *cb8 = cp8 + (size_t)b8 * 80;
                    if (!gr.is_bd) {
                        for (int a = 0; a < 10; a++) {
                            const float *s0 = reinterpret_cast<const float *>(&d3e[6 * a + 0]);
                            const float *s1 = reinterpret_cast<const float *>(&d3e[6 * a + 1]);
                            const float *s2 = reinterpret_cast<const float *>(&d3e[6 * a + 2]);
                            const float *s3 = reinterpret_cast<const float *>(&d3e[6 * a + 3]);
                            const float *s4 = reinterpret_cast<const float *>(&d3e[6 * a + 4]);
                            const float *s5 = reinterpret_cast<const float *>(&d3e[6 * a + 5]);
                            for (int l = 0; l < nv; l++) {
                                double *dst = d3p + 6 * (size_t)(cb8[8 * a + l] >> 2);
                                dst[0] += (double)s0[l]; dst[1] += (double)s1[l]; dst[2] += (double)s2[l];
                                dst[3] += (double)s3[l]; dst[4] += (double)s4[l]; dst[5] += (double)s5[l];
                            }
                        }
                    } else {
                        for (int a = 0; a < 10; a++) {
                            const float *s0 = reinterpret_cast<const float *>(&d3e[6 * a + 0]);
                            const float *s1 = reinterpret_cast<const float *>(&d3e[6 * a + 1]);
                            const float *s2 = reinterpret_cast<const float *>(&d3e[6 * a + 2]);
                            const float *s3 = reinterpret_cast<const float *>(&d3e[6 * a + 3]);
                            const float *s4 = reinterpret_cast<const float *>(&d3e[6 * a + 4]);
                            const float *s5 = reinterpret_cast<const float *>(&d3e[6 * a + 5]);
                            for (int l = 0; l < nv; l++) {
                                const int nd = cb8[8 * a + l] >> 2;
                                if (nd >= lo && nd < hi) {
                                    double *dst = d3p + 6 * (size_t)nd;
                                    dst[0] += (double)s0[l]; dst[1] += (double)s1[l]; dst[2] += (double)s2[l];
                                    dst[3] += (double)s3[l]; dst[4] += (double)s4[l]; dst[5] += (double)s5[l];
                                }
                            }
                        }
                    }
                }
            }
            for (int nd = lo; nd < hi; nd++) {
                dp[3 * (size_t)nd + 0] = d3p[6 * (size_t)nd + 0];
                dp[3 * (size_t)nd + 1] = d3p[6 * (size_t)nd + 1];
                dp[3 * (size_t)nd + 2] = d3p[6 * (size_t)nd + 2];
            }
        };
        if (use_spin_) fsspin::pfor(nt_, diag_f32_t);
        else {
#pragma omp parallel num_threads(nt_)
            diag_f32_t(omp_get_thread_num());
        }
        return;
    }
#endif
    const NhGpCache *nhc_all = nh_cache_valid_ ? nh_cache_.data() : nullptr;
    double *d3p = compute_diag3 ? diag3_q_.data() : nullptr;
    double *dp = compute_diag3 ? diag_q_.data() : nullptr;
#ifdef FS_NL_HAVE_SIMD
    for (ThreadSlice &sl : slices_)
        for (SimdGroup &gr : sl.groups)
            if (gr.is_pl && gr.n_el > 0 && gr.pl_small != (!gr.is_curv && !cur_nlgeom_)) {
                set_plastic_form(gr);
                c_grp_ready_ = false; // c_t_pl_at_ points into st8
            }
#endif

#ifdef FS_NL_HAVE_SIMD
    // Models that keep records of their points (eigenstrain, *MODEL CHANGE)
    auto small_from_records = [&](const int el[4], LeanSmall4 &o) {
        for (int l = 0; l < 4; l++) {
            const size_t e = (size_t)el[l];
            const auto &mp = m_.materials[m_.single_material ? 0 : (size_t)m_.elem_mat[e]];
            const double *ji = &m_.jinv[36 * e];
            for (int k = 0; k < 9; k++) o.ji[k][l] = ji[k];
            for (int g = 0; g < 4; g++) {
                const PlasticGpCache &pc = plastic_cache_[4 * e + (size_t)g];
                J2Point<j2_v4> &pt = o.pt[g];
                o.wd[g][l] = m_.wdet[4 * e + (size_t)g];
                pt.lam[l] = pc.active ? pc.lam_eff : mp.lam;
                pt.mu[l] = pc.active ? pc.mu_eff : mp.mu;
                pt.cn[l] = pc.active ? pc.cn : 0.0;
                pt.active[l] = pc.active ? -1 : 0;
                for (int k = 0; k < 6; k++) pt.n[k][l] = pc.active ? pc.n[k] : 0.0;
            }
        }
    };
#endif
    auto pack_t = [&](int t) {
        ThreadSlice &sl = slices_[t];
        const int lo3 = 3 * sl.lo, hi3 = 3 * sl.hi;
        if (compute_diag3) std::memset(d3p + 6 * (size_t)sl.lo, 0, 6 * (size_t)(sl.hi - sl.lo) * sizeof(double));
        ElemGp loc[4];
#ifdef FS_NL_HAVE_SIMD
        for (int gid = 0; gid < 12; gid++) {
            SimdGroup &gr = sl.groups[gid];
            if (gr.n_el == 0) continue;

            if (gr.pl_small) {
                for (int b8 = 0; b8 < gr.nb8; b8++) {
                    float *dst = &gr.st8[(size_t)b8 * 54 * 8];
                    const int nv = std::min(8, gr.n_el - 8 * b8);
                    bool on = false;
                    j2_v4 v4[2][54];
                    for (int h = 0; h < 2; h++) {
                        if (4 * h < nv) {
                            int el[4];
                            for (int l = 0; l < 4; l++) el[l] = gr.elems[(size_t)(8 * b8 + std::min(4 * h + l, nv - 1))];
                            LeanSmall4 o;
                            if (!lean_) small_from_records(el, o);
                            else if (!nl_lean_small4(m_, el, u_state_.data(), path_start(), hist_.data(), cur_perturbation_, tan_load_, o))
                                nl_lean_small4(m_, el, u_state_.data(), nullptr, hist_.data(), true, false, o); // elastic: no local iteration, cannot fail
                            on |= plastic_elem_small(o.ji, o.wd, o.pt, v4[h]);
                        }
                        for (int l = std::max(0, nv - 4 * h); l < 4; l++)
                            for (int k = 0; k < 54; k++) v4[h][k][l] = 0.0;
                        for (int k = 0; k < 54; k++) nl_store_v4_f32(dst + 8 * k + 4 * h, v4[h][k]);
                    }
                    gr.pl_on[(size_t)b8] = on;
                    if (!compute_diag3) continue;
                    const int *cb = &gr.conn8[(size_t)b8 * 80];
                    for (int h = 0; 4 * h < nv; h++) {
                        fs_v4 d3e[60];
                        fs_nl_diag3_pls_b4(dN4_, reinterpret_cast<const fs_v4 *>(v4[h]), reinterpret_cast<const fs_v4 *>(v4[h] + 18), on, d3e);
                        const double *d = reinterpret_cast<const double *>(d3e);
                        for (int a = 0; a < 10; a++)
                            for (int l = 4 * h; l < std::min(nv, 4 * h + 4); l++) {
                                const int nd = cb[8 * a + l] >> 2;
                                if (gr.is_bd && (nd < sl.lo || nd >= sl.hi)) continue;
                                for (int k = 0; k < 6; k++) d3p[6 * (size_t)nd + k] += d[4 * (6 * a + k) + l % 4];
                            }
                    }
                }
            } else if (gr.is_pl) {
                for (int b8 = 0; b8 < gr.nb8; b8++) {
                    float *dst_b = &gr.st8[(size_t)b8 * 116 * 8];
                    float *dst_sm = &gr.st8_sm[(size_t)b8 * 29 * 8];
                    for (int h = 0; h < 2; h++) {
                        const int b4 = 2 * b8 + h;
                        const int off = 4 * h;
                        if (b4 >= gr.nb4) {
                            for (int k = 0; k < 116; k++) nl_zero4_f32(dst_b + k * 8 + off);
                            for (int k = 0; k < 29; k++) nl_zero4_f32(dst_sm + k * 8 + off);
                            continue;
                        }
                        const int nl = std::min(4, gr.n_el - 4 * b4);
                        Block4 g4;
                        load_block4(gr, b4, g4);
                        double sp_lanes[4][4][29];
                        double sm_lanes[4][29];
                        for (int l = 0; l < nl; l++) {
                            const int e = gr.elems[(size_t)(4 * b4 + l)];
                            const PlasticGpCache *epc;
                            elem_gp(e, loc[l], &epc);
                            const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
                            const auto &mp = m_.materials[(size_t)mi];
                            const double *ji_e = &m_.jinv[36 * (size_t)e];
                            const double *wd_e = &m_.wdet[4 * (size_t)e];
                            for (int g = 0; g < 4; g++)
                                plastic_gp_spatial(mp, cur_nlgeom_, gr.is_curv ? (ji_e + 9 * g) : ji_e, wd_e[g],
                                                   epc[g], sp_lanes[l][g]);
                            plastic_elem_sm_avg(sp_lanes[l], epc, sm_lanes[l]);
                        }
                        fs_v4 sp_v4[4][29];
                        for (int g = 0; g < 4; g++) {
                            float *dg = dst_b + 29 * g * 8 + off;
                            for (int k = 0; k < 29; k++) {
                                const fs_v4 v = {
                                    nl > 0 ? sp_lanes[0][g][k] : 0.0,
                                    nl > 1 ? sp_lanes[1][g][k] : 0.0,
                                    nl > 2 ? sp_lanes[2][g][k] : 0.0,
                                    nl > 3 ? sp_lanes[3][g][k] : 0.0
                                };
                                sp_v4[g][k] = v;
                                nl_store_v4_f32(dg + k * 8, v);
                            }
                        }
                        for (int k = 0; k < 29; k++) {
                            const fs_v4 vm = {
                                nl > 0 ? sm_lanes[0][k] : 0.0,
                                nl > 1 ? sm_lanes[1][k] : 0.0,
                                nl > 2 ? sm_lanes[2][k] : 0.0,
                                nl > 3 ? sm_lanes[3][k] : 0.0
                            };
                            nl_store_v4_f32(dst_sm + k * 8 + off, vm);
                        }
                        if (compute_diag3) {
                            fs_v4 d3e[60];
                            fs_nl_diag3_pl_b4(dN4_, sp_v4, d3e);
                            nl_scatter_diag3_v4(gr.is_bd, g4.conn, nl, lo3, hi3, d3e, d3p);
                        }
                    }
                }
            } else if (!gr.is_nh) {
                for (int b8 = 0; b8 < gr.nb8; b8++) {
                    float *dst_b = gr.st8.data() + (size_t)b8 * 60 * 8;
                    float *dst_sm = gr.st8_sm.data() + (size_t)b8 * 9 * 8;
                    for (int h = 0; h < 2; h++) {
                        const int b4 = 2 * b8 + h;
                        const int off = 4 * h;
                        if (b4 >= gr.nb4) {
                            if (!cur_nlgeom_) continue;
                            for (int k = 0; k < 60; k++) nl_zero4_f32(dst_b + k * 8 + off);
                            for (int k = 0; k < 9; k++) nl_zero4_f32(dst_sm + k * 8 + off);
                            continue;
                        }
                        const int nl = std::min(4, gr.n_el - 4 * b4);
                        Block4 g4;
                        load_block4(gr, b4, g4);
                        int es[4];
                        const double *wds[4];
                        for (int l = 0; l < nl; l++) {
                            es[l] = gr.elems[(size_t)(4 * b4 + l)];
                            wds[l] = &m_.wdet[4 * (size_t)es[l]];
                        }
                        fs_v4 Fv[4][9], wSv[4][6];
                        const fs_v4 z4 = {0.0, 0.0, 0.0, 0.0};
                        if (!cur_nlgeom_) {
                            const fs_v4 one_v = {nl > 0 ? 1.0 : 0.0, nl > 1 ? 1.0 : 0.0, nl > 2 ? 1.0 : 0.0, nl > 3 ? 1.0 : 0.0};
                            for (int g = 0; g < 4; g++) {
                                for (int k = 0; k < 9; k++) Fv[g][k] = (k == 0 || k == 4 || k == 8) ? one_v : z4;
                                for (int k = 0; k < 6; k++) wSv[g][k] = z4;
                            }
                        } else {
                            fs_v4 Fsum[9];
                            for (int k = 0; k < 9; k++) Fsum[k] = z4;
                            const GpState *est[4] = {nullptr, nullptr, nullptr, nullptr};
                            for (int l = 0; l < nl; l++) est[l] = elem_gp(es[l], loc[l]);
                            for (int g = 0; g < 4; g++) {
                                float *dg = dst_b + 15 * g * 8 + off;
                                const GpState *stp[4] = {nullptr, nullptr, nullptr, nullptr};
                                double wl_arr[4] = {0, 0, 0, 0};
                                for (int l = 0; l < nl; l++) {
                                    stp[l] = est[l] + g;
                                    wl_arr[l] = wds[l][g];
                                }
                                for (int k = 0; k < 9; k++) {
                                    const fs_v4 v = {
                                        nl > 0 ? stp[0]->F[k] : 0.0,
                                        nl > 1 ? stp[1]->F[k] : 0.0,
                                        nl > 2 ? stp[2]->F[k] : 0.0,
                                        nl > 3 ? stp[3]->F[k] : 0.0
                                    };
                                    Fv[g][k] = v;
                                    Fsum[k] += v;
                                    nl_store_v4_f32(dg + k * 8, v);
                                }
                                for (int k = 0; k < 6; k++) {
                                    const fs_v4 v = {
                                        nl > 0 ? wl_arr[0] * stp[0]->S[k] : 0.0,
                                        nl > 1 ? wl_arr[1] * stp[1]->S[k] : 0.0,
                                        nl > 2 ? wl_arr[2] * stp[2]->S[k] : 0.0,
                                        nl > 3 ? wl_arr[3] * stp[3]->S[k] : 0.0
                                    };
                                    wSv[g][k] = v;
                                    nl_store_v4_f32(dg + (9 + k) * 8, v);
                                }
                            }
                            for (int k = 0; k < 9; k++) nl_store_v4_f32(dst_sm + k * 8 + off, 0.25 * Fsum[k]);
                        }
                        if (compute_diag3) {
                            fs_v4 d3e[60];
                            fs_nl_diag3_svk_b4(dN4_, g4.ji, gr.is_curv ? 1 : 0,
                                               g4.wl, g4.wm,
                                               Fv, wSv, cur_nlgeom_ ? 1 : 0, d3e);
                            nl_scatter_diag3_v4(gr.is_bd, g4.conn, nl, lo3, hi3, d3e, d3p);
                        }
                    }
                }
            } else {
                const fs_v4 z4 = {0.0, 0.0, 0.0, 0.0};
                for (int b8 = 0; b8 < gr.nb8; b8++) {
                    float *dst_b = &gr.st8[(size_t)b8 * 68 * 8];
                    float *dst_sm = &gr.st8_sm[(size_t)b8 * 17 * 8];
                    for (int h = 0; h < 2; h++) {
                        const int b4 = 2 * b8 + h;
                        const int off = 4 * h;
                        if (b4 >= gr.nb4) {
                            for (int k = 0; k < 68; k++) nl_zero4_f32(dst_b + k * 8 + off);
                            for (int k = 0; k < 17; k++) nl_zero4_f32(dst_sm + k * 8 + off);
                            continue;
                        }
                        const int nl = std::min(4, gr.n_el - 4 * b4);
                        Block4 g4;
                        load_block4(gr, b4, g4);
                        int es[4];
                        const double *wds[4];
                        for (int l = 0; l < nl; l++) {
                            es[l] = gr.elems[(size_t)(4 * b4 + l)];
                            wds[l] = &m_.wdet[4 * (size_t)es[l]];
                        }
                        const fs_v4 *ji_b4 = g4.ji;
                        fs_v4 Fv[4][9], wSv[4][6], Civ[4][6], k0v[4], k1v[4], wk2v[4], wk3v[4];
                        fs_v4 sm_acc[17];
                        for (int k = 0; k < 17; k++) sm_acc[k] = z4;
                        const GpState *est[4] = {nullptr, nullptr, nullptr, nullptr};
                        for (int l = 0; l < nl; l++) est[l] = elem_gp(es[l], loc[l]);
                        for (int g = 0; g < 4; g++) {
                            float *dg = dst_b + 17 * g * 8 + off;
                            const GpState *stp[4] = {nullptr, nullptr, nullptr, nullptr};
                            const NhGpCache *nhp[4] = {nullptr, nullptr, nullptr, nullptr};
                            double wl_arr[4] = {0, 0, 0, 0};
                            double invJ_arr[4] = {0, 0, 0, 0};
                            for (int l = 0; l < nl; l++) {
                                const size_t id = 4 * (size_t)es[l] + g;
                                stp[l] = est[l] + g;
                                nhp[l] = &nhc_all[id];
                                wl_arr[l] = wds[l][g];
                                invJ_arr[l] = (stp[l]->J > 1e-12) ? (1.0 / stp[l]->J) : 0.0;
                            }
                            for (int k = 0; k < 9; k++) {
                                Fv[g][k] = fs_v4{
                                    nl > 0 ? stp[0]->F[k] : 0.0,
                                    nl > 1 ? stp[1]->F[k] : 0.0,
                                    nl > 2 ? stp[2]->F[k] : 0.0,
                                    nl > 3 ? stp[3]->F[k] : 0.0
                                };
                            }
                            k0v[g] = fs_v4{
                                nl > 0 ? wl_arr[0] * nhp[0]->c_iso : 0.0,
                                nl > 1 ? wl_arr[1] * nhp[1]->c_iso : 0.0,
                                nl > 2 ? wl_arr[2] * nhp[2]->c_iso : 0.0,
                                nl > 3 ? wl_arr[3] * nhp[3]->c_iso : 0.0
                            };
                            k1v[g] = fs_v4{
                                nl > 0 ? nhp[0]->k1 : 0.0,
                                nl > 1 ? nhp[1]->k1 : 0.0,
                                nl > 2 ? nhp[2]->k1 : 0.0,
                                nl > 3 ? nhp[3]->k1 : 0.0
                            };
                            wk2v[g] = fs_v4{
                                nl > 0 ? wl_arr[0] * nhp[0]->k2 : 0.0,
                                nl > 1 ? wl_arr[1] * nhp[1]->k2 : 0.0,
                                nl > 2 ? wl_arr[2] * nhp[2]->k2 : 0.0,
                                nl > 3 ? wl_arr[3] * nhp[3]->k2 : 0.0
                            };
                            wk3v[g] = fs_v4{
                                nl > 0 ? wl_arr[0] * nhp[0]->k3 : 0.0,
                                nl > 1 ? wl_arr[1] * nhp[1]->k3 : 0.0,
                                nl > 2 ? wl_arr[2] * nhp[2]->k3 : 0.0,
                                nl > 3 ? wl_arr[3] * nhp[3]->k3 : 0.0
                            };
                            if (compute_diag3) {
                                for (int k = 0; k < 6; k++) {
                                    wSv[g][k] = fs_v4{
                                        nl > 0 ? wl_arr[0] * stp[0]->S[k] : 0.0,
                                        nl > 1 ? wl_arr[1] * stp[1]->S[k] : 0.0,
                                        nl > 2 ? wl_arr[2] * stp[2]->S[k] : 0.0,
                                        nl > 3 ? wl_arr[3] * stp[3]->S[k] : 0.0
                                    };
                                    Civ[g][k] = fs_v4{
                                        nl > 0 ? nhp[0]->Ci[k] : 0.0,
                                        nl > 1 ? nhp[1]->Ci[k] : 0.0,
                                        nl > 2 ? nhp[2]->Ci[k] : 0.0,
                                        nl > 3 ? nhp[3]->Ci[k] : 0.0
                                    };
                                }
                            }
                            const fs_v4 invJ = {invJ_arr[0], invJ_arr[1], invJ_arr[2], invJ_arr[3]};
                            fs_v4 sp[17];
                            nl_nh_spatial_v4(Fv[g], invJ, ji_b4 + (gr.is_curv ? 9 * g : 0), k0v[g], k1v[g], wk2v[g], wk3v[g], sp);
                            for (int k = 0; k < 17; k++) {
                                nl_store_v4_f32(dg + k * 8, sp[k]);
                                sm_acc[k] += sp[k];
                            }
                        }
                        for (int k = 0; k < 17; k++) nl_store_v4_f32(dst_sm + k * 8 + off, 0.25 * sm_acc[k]);
                        if (compute_diag3) {
                            fs_v4 d3e[60];
                            fs_nl_diag3_nh_b4(dN4_, g4.ji, gr.is_curv ? 1 : 0,
                                              Fv, wSv, Civ, k0v, k1v, wk2v, wk3v, d3e);
                            nl_scatter_diag3_v4(gr.is_bd, g4.conn, nl, lo3, hi3, d3e, d3p);
                        }
                    }
                }
            }
        }
#endif
        if (compute_diag3) {
            for (int nd = sl.lo; nd < sl.hi; nd++) {
                dp[3 * (size_t)nd + 0] = d3p[6 * (size_t)nd + 0];
                dp[3 * (size_t)nd + 1] = d3p[6 * (size_t)nd + 1];
                dp[3 * (size_t)nd + 2] = d3p[6 * (size_t)nd + 2];
            }
        }
    };
    if (use_spin_) fsspin::pfor(nt_, pack_t);
    else {
#pragma omp parallel num_threads(nt_)
        pack_t(omp_get_thread_num());
    }
}

void NlSolidProblem::ensure_tangent_state_f64() const
{
    ensure_host_tangent();
    if (!st4_dirty_) return;
    ensure_simd_layout();
    for (const ThreadSlice &sl : slices_)
        for (int gid = 0; gid < 12; gid++) {
            SimdGroup &gr = const_cast<SimdGroup &>(sl.groups[gid]);
            // small strains, linear elastic: F = I and no stress, the product knows that without a table
            const bool unit = !gr.is_nh && !gr.is_pl && !cur_nlgeom_;
            const size_t need = gr.n_el == 0 || unit ? 0 : (size_t)gr.nb4 * 4 * (gr.is_pl ? 29 : (gr.is_nh ? 17 : 15)) * 4;
            if (need == 0) NoInitVec<double>().swap(gr.st4);
            else if (gr.st4.size() != need) gr.st4.resize(need); // lazily allocated (build_simd_layout frees it)
        }
#ifdef FS_NL_HAVE_SIMD
    if (compact_state_) {
        const double *up = u_cur_nodes_.data();
        const int mip_mode = mip() ? mip_tan_mode_ : 0;
        const double *mip_ref = mip_tan_ref_.data();
        auto pack_u_t = [&](int t) {
            const ThreadSlice &sl = slices_[t];
            for (int gid = 0; gid < 12; gid++) {
                const SimdGroup &gr = sl.groups[gid];
                if (gr.nb4 == 0 || gr.is_pl || (!gr.is_nh && !cur_nlgeom_)) continue;
                fs_v4 *st4v = reinterpret_cast<fs_v4 *>(const_cast<double *>(gr.st4.data()));
                for (int b = 0; b < gr.nb4; b++) {
                    const int nl = (b + 1 < gr.nb4) ? 4 : (gr.n_el - 4 * b);
                    const fs_v4 vm = {nl > 0 ? 1.0 : 0.0, nl > 1 ? 1.0 : 0.0, nl > 2 ? 1.0 : 0.0, nl > 3 ? 1.0 : 0.0};
                    Block4 g4;
                    load_block4(gr, b, g4);
                    const int *cb = g4.conn;
                    fs_v4 ue[30], fe[30];
                    nl_gather_v4(cb, up, ue);
                    if (!gr.is_nh) {
                        fs_v4 F_out[4][9], S_out[4][6], J_out[4];
                        if (has_eig_) {
                            GpState stl[4][4];
                            for (int l = 0; l < nl; l++) eig_tan_elem_state(gr.elems[(size_t)(4 * b + l)], up, stl[l]);
                            nl_lanes_to_v4(stl, F_out, S_out);
                        } else if (!gr.is_curv) fs_nl_svk_res_b4_aff(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe, F_out, S_out, J_out);
                        else fs_nl_svk_res_b4_curv(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe, F_out, S_out, J_out);
                        if (cur_pert_lin_buckle_ && !has_eig_) nl_linear_stress_v4(g4.m1, g4.m2, F_out, S_out);
                        if (mip_mode) nl_mip_stress_b4(mip_mode, cb, mip_ref, g4.ji, gr.is_curv, g4.m1, g4.m2, F_out, S_out);
                        fs_v4 *dst_b = st4v + (size_t)b * 60;
                        for (int g = 0; g < 4; g++) {
                            fs_v4 wg = g4.wd[gr.is_curv ? g : 0];
                            if (has_eig_) {
                                // Eigenstrain states come from the per-Gauss-point residual law (nl_elem_fint weights
                                // with m_.wdet): pack with the same weights so the FP64 tangent matches it exactly.
                                double wl[4] = {0.0, 0.0, 0.0, 0.0};
                                for (int l = 0; l < nl; l++) wl[l] = m_.wdet[4 * (size_t)gr.elems[(size_t)(4 * b + l)] + g];
                                wg = fs_v4{wl[0], wl[1], wl[2], wl[3]};
                            }
                            fs_v4 *dg = dst_b + 15 * g;
                            for (int k = 0; k < 9; k++) dg[k] = (nl == 4) ? F_out[g][k] : (F_out[g][k] * vm);
                            for (int k = 0; k < 6; k++) dg[9 + k] = wg * S_out[g][k];
                        }
                    } else {
                        fs_v4 F_out[4][9], S_out[4][6], J_out[4], Ci_out[4][6], c_iso_out[4], k1_out[4], k2_out[4], k3_out[4];
                        if (!gr.is_curv) fs_nl_nh_res_b4_aff(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe,
                                                             F_out, S_out, J_out, Ci_out, c_iso_out, k1_out, k2_out, k3_out);
                        else fs_nl_nh_res_b4_curv(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe,
                                                  F_out, S_out, J_out, Ci_out, c_iso_out, k1_out, k2_out, k3_out);
                        fs_v4 *dst_b = st4v + (size_t)b * 68;
                        for (int g = 0; g < 4; g++) {
                            const fs_v4 wg = g4.wd[gr.is_curv ? g : 0];
                            const double *jp = reinterpret_cast<const double *>(&J_out[g]);
                            const fs_v4 invJ = {
                                (nl > 0 && jp[0] > 1e-12) ? (1.0 / jp[0]) : 0.0,
                                (nl > 1 && jp[1] > 1e-12) ? (1.0 / jp[1]) : 0.0,
                                (nl > 2 && jp[2] > 1e-12) ? (1.0 / jp[2]) : 0.0,
                                (nl > 3 && jp[3] > 1e-12) ? (1.0 / jp[3]) : 0.0
                            };
                            nl_nh_spatial_v4(F_out[g], invJ, g4.ji + (gr.is_curv ? 9 * g : 0), wg * c_iso_out[g],
                                             k1_out[g], wg * k2_out[g], wg * k3_out[g], dst_b + 17 * g);
                        }
                    }
                }
            }
        };
        if (use_spin_) fsspin::pfor(nt_, pack_u_t);
        else {
#pragma omp parallel num_threads(nt_)
            pack_u_t(omp_get_thread_num());
        }
        st4_dirty_ = false;
        return;
    }
#endif
    const NhGpCache *nhc_all = nh_cache_valid_ ? nh_cache_.data() : nullptr;
    auto pack_t = [&](int t) {
        ElemGp loc[1];
        const ThreadSlice &sl = slices_[t];
        for (int gid = 0; gid < 12; gid++) {
            const SimdGroup &gr = sl.groups[gid];
            if (gr.n_el == 0 || (!gr.is_nh && !gr.is_pl && !cur_nlgeom_)) continue;
            double *st4p = const_cast<double *>(gr.st4.data());
            if (gr.is_pl) {
                for (int b = 0; b < gr.nb4; b++) {
                    double *dst_b = st4p + (size_t)b * 116 * 4;
                    for (int l = 0; l < 4; l++) {
                        const int idx = 4 * b + l;
                        if (idx >= gr.n_el) {
                            for (int k = 0; k < 116; k++) dst_b[k * 4 + l] = 0.0;
                            continue;
                        }
                        const int e = gr.elems[(size_t)idx];
                        const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
                        const auto &mp = m_.materials[(size_t)mi];
                        const double *ji_e = &m_.jinv[36 * (size_t)e];
                        const double *wd_e = &m_.wdet[4 * (size_t)e];
                        const PlasticGpCache *epc;
                        elem_gp(e, loc[0], &epc);
                        for (int g = 0; g < 4; g++) {
                            double sp[29];
                            plastic_gp_spatial(mp, cur_nlgeom_, gr.is_curv ? (ji_e + 9 * g) : ji_e, wd_e[g],
                                               epc[g], sp);
                            double *dg = dst_b + 29 * g * 4;
                            for (int k = 0; k < 29; k++) dg[k * 4 + l] = sp[k];
                        }
                    }
                }
            } else if (!gr.is_nh) {
                for (int b = 0; b < gr.nb4; b++) {
                    double *dst_b = st4p + (size_t)b * 60 * 4;
                    for (int l = 0; l < 4; l++) {
                        const int idx = 4 * b + l;
                        if (idx >= gr.n_el) {
                            for (int k = 0; k < 60; k++) dst_b[k * 4 + l] = 0.0;
                            continue;
                        }
                        const int e = gr.elems[(size_t)idx];
                        const double *wd = &m_.wdet[4 * (size_t)e];
                        const GpState *est = elem_gp(e, loc[0]);
                        for (int g = 0; g < 4; g++) {
                            double *dg = dst_b + 15 * g * 4;
                            const GpState &st = est[g];
                            const double w = wd[g];
                            for (int k = 0; k < 9; k++) dg[k * 4 + l] = st.F[k];
                            for (int k = 0; k < 6; k++) dg[(9 + k) * 4 + l] = w * st.S[k];
                        }
                    }
                }
            } else {
                for (int b = 0; b < gr.nb4; b++) {
                    double *dst_b = st4p + (size_t)b * 68 * 4;
                    for (int l = 0; l < 4; l++) {
                        const int idx = 4 * b + l;
                        if (idx >= gr.n_el) {
                            for (int k = 0; k < 68; k++) dst_b[k * 4 + l] = 0.0;
                            continue;
                        }
                        const int e = gr.elems[(size_t)idx];
                        const double *wd = &m_.wdet[4 * (size_t)e];
                        const double *ji_e = &m_.jinv[36 * (size_t)e];
                        const GpState *est = elem_gp(e, loc[0]);
                        for (int g = 0; g < 4; g++) {
                            const size_t id = 4 * (size_t)e + g;
                            const GpState &st = est[g];
                            const NhGpCache &c = nhc_all[id];
                            const double w = wd[g];
                            const double *ji = ji_e + (gr.is_curv ? 9 * g : 0);
                            const double *F = st.F;
                            const double invJ = (st.J > 1e-12) ? (1.0 / st.J) : 0.0;
                            const double fi[9] = {
                                (F[4]*F[8] - F[5]*F[7]) * invJ, (F[2]*F[7] - F[1]*F[8]) * invJ, (F[1]*F[5] - F[2]*F[4]) * invJ,
                                (F[5]*F[6] - F[3]*F[8]) * invJ, (F[0]*F[8] - F[2]*F[6]) * invJ, (F[2]*F[3] - F[0]*F[5]) * invJ,
                                (F[3]*F[7] - F[4]*F[6]) * invJ, (F[1]*F[6] - F[0]*F[7]) * invJ, (F[0]*F[4] - F[1]*F[3]) * invJ
                            };
                            const double k0 = w * c.c_iso;
                            double *dg = dst_b + 17 * g * 4;
                            for (int r = 0; r < 3; r++)
                                for (int col = 0; col < 3; col++)
                                    dg[(3 * r + col) * 4 + l] = ji[3*r+0]*fi[col] + ji[3*r+1]*fi[3+col] + ji[3*r+2]*fi[6+col];
                            dg[9  * 4 + l] = k0 * (F[0]*F[0] + F[1]*F[1] + F[2]*F[2]);
                            dg[10 * 4 + l] = k0 * (F[3]*F[3] + F[4]*F[4] + F[5]*F[5]);
                            dg[11 * 4 + l] = k0 * (F[6]*F[6] + F[7]*F[7] + F[8]*F[8]);
                            dg[12 * 4 + l] = k0 * (F[0]*F[3] + F[1]*F[4] + F[2]*F[5]);
                            dg[13 * 4 + l] = k0 * (F[3]*F[6] + F[4]*F[7] + F[5]*F[8]);
                            dg[14 * 4 + l] = k0 * (F[0]*F[6] + F[1]*F[7] + F[2]*F[8]);
                            dg[15 * 4 + l] = (2.0 / 3.0) * k0 * c.k1 + 2.0 * (w * c.k2);
                            dg[16 * 4 + l] = -(w * c.k3);
                        }
                    }
                }
            }
        }
    };
    if (use_spin_) fsspin::pfor(nt_, pack_t);
    else {
#pragma omp parallel num_threads(nt_)
        pack_t(omp_get_thread_num());
    }
    st4_dirty_ = false;
}

void NlSolidProblem::add_contributor(std::unique_ptr<ForceContributor> c)
{
    if (c) contributors_.push_back(std::move(c));
}

void NlSolidProblem::rigid_pose(const Vec &u, std::vector<RigidPose> &p) const
{
    p = rigid_;
    for (size_t b = 0; b < p.size(); b++) {
        const RigidPose &a = rigid_[b];
        RigidPose &n = p[b];
        for (int i = 0; i < 3; i++) n.t[i] = u[3 * (size_t)m_.keep[(size_t)rigid_rot_[b]] + (size_t)i];
        const double w[3] = {n.t[0] - a.t[0], n.t[1] - a.t[1], n.t[2] - a.t[2]};
        const double W[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
        double D[9]; // the turn of the levers: exp(W) - I, or W in a step with small rotations
        const double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
        double s = 1.0, c = 0.0;
        if (cur_nlgeom_) {
            const double th = std::sqrt(th2);
            s = th > 1e-4 ? std::sin(th) / th : 1.0 - th2 / 6.0;
            c = th > 1e-4 ? (1.0 - std::cos(th)) / th2 : 0.5 - th2 / 24.0;
        }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) D[3 * i + j] = s * W[3 * i + j] + c * (w[i] * w[j] - (i == j ? th2 : 0.0));
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                const double dR = D[3 * i] * a.R[j] + D[3 * i + 1] * a.R[3 + j] + D[3 * i + 2] * a.R[6 + j];
                n.C[3 * i + j] = a.C[3 * i + j] + dR;
                if (cur_nlgeom_) n.R[3 * i + j] = a.R[3 * i + j] + dR;
            }
    }
}

void NlSolidProblem::expand_pose(const std::vector<RigidPose> &p, Vec &u) const
{
    for (size_t k = 0; k < m_.slaves.size(); k++) {
        const Model::Slave &s = m_.slaves[k];
        const double *C = p[(size_t)rigid_of_[k]].C;
        const size_t n = 3 * (size_t)s.node, a = 3 * (size_t)m_.keep[(size_t)s.ref_q];
        const double r[3] = {m_.X[n] - m_.X[a], m_.X[n + 1] - m_.X[a + 1], m_.X[n + 2] - m_.X[a + 2]};
        for (size_t i = 0; i < 3; i++) u[n + i] = u[a + i] + C[3 * i] * r[0] + C[3 * i + 1] * r[1] + C[3 * i + 2] * r[2];
    }
}

void NlSolidProblem::expand_total(const Vec &q, Vec &u) const
{
    m_.expand(q, u);
    if (rigid_.empty()) return;
    std::vector<RigidPose> p;
    rigid_pose(u, p);
    expand_pose(p, u);
}

// The levers of Model::expand and restrict, which carry the increments and the forces
void NlSolidProblem::set_levers(const std::vector<RigidPose> &p) const
{
    for (size_t k = 0; k < (p.empty() ? 0 : m_.slaves.size()); k++) {
        const Model::Slave &s = m_.slaves[k];
        const double *R = p[(size_t)rigid_of_[k]].R;
        const size_t n = 3 * (size_t)s.node, a = 3 * (size_t)m_.keep[(size_t)s.ref_q];
        const double r[3] = {m_.X[n] - m_.X[a], m_.X[n + 1] - m_.X[a + 1], m_.X[n + 2] - m_.X[a + 2]};
        for (size_t i = 0; i < 3; i++) s.r[i] = R[3 * i] * r[0] + R[3 * i + 1] * r[1] + R[3 * i + 2] * r[2];
    }
}

void NlSolidProblem::set_coarse_levers(const Coarse &co) const
{
    if (rigid_.empty()) return;
    for (const auto &s : co.mc.slaves)
        std::copy_n(m_.slaves[(size_t)m_.slave_of[(size_t)s.node]].r, 3, s.r);
}

// As a body turns by d, the moment r x f of a nodal force changes by (d x r) x f = r (f . d) - (r . f) d. Summed up, the
// part of it that is not symmetric is half of the moment of all forces: with no moment from outside it is zero in balance.
void NlSolidProblem::rigid_moment_tangent(const Vec &f_int, const Vec *f_ext)
{
    for (auto &p : rigid_trial_) { std::fill_n(p.K, 9, 0.0); std::fill_n(p.M, 3, 0.0); }
    if (!cur_nlgeom_) return;
    for (size_t k = 0; k < m_.slaves.size(); k++) {
        const Model::Slave &s = m_.slaves[k];
        double f[3];
        for (size_t i = 0; i < 3; i++) f[i] = f_int[3 * (size_t)s.node + i] - (f_ext ? (*f_ext)[3 * (size_t)s.node + i] : 0.0);
        const double rf = s.r[0] * f[0] + s.r[1] * f[1] + s.r[2] * f[2];
        double *K = rigid_trial_[(size_t)rigid_of_[k]].K;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) K[3 * i + j] += rigid_moment_ ? s.r[i] * f[j] : 0.5 * (s.r[i] * f[j] + s.r[j] * f[i]);
            K[4 * i] -= rf;
        }
        if (!rigid_moment_)
            for (int i = 0; i < 3; i++) rigid_trial_[(size_t)rigid_of_[k]].M[i] -= 0.5 * (s.r[(i + 1) % 3] * f[(i + 2) % 3] - s.r[(i + 2) % 3] * f[(i + 1) % 3]);
    }
}

// Forces that keep their direction on nodes of rigid bodies: force and moment about the reference node, with the lever of now
void NlSolidProblem::add_slave_loads(double lw, double t_step, double t0, std::vector<RigidPose> *tangent, Vec &f_ext) const
{
    auto add = [&](const Model::StepData::SlaveLoad &l, double v) {
        if (v == 0.0) return;
        const Model::Slave &s = m_.slaves[(size_t)l.slave];
        double f[3] = {0.0, 0.0, 0.0};
        f[l.dof] = v;
        const double *r = s.r;
        double mo[3] = {r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]};
        if (tangent) { // as in rigid_moment_tangent, which has the inner forces
            double *K = (*tangent)[(size_t)rigid_of_[(size_t)l.slave]].K;
            const double rf = r[l.dof] * v;
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) K[3 * i + j] -= rigid_moment_ ? r[i] * f[j] : 0.5 * (r[i] * f[j] + r[j] * f[i]);
                K[4 * i] += rf;
            }
            if (!rigid_moment_) for (int i = 0; i < 3; i++) (*tangent)[(size_t)rigid_of_[(size_t)l.slave]].M[i] += 0.5 * mo[i];
        }
        if (m_.has_transform) {
            const double a[3] = {f[0], f[1], f[2]}, b[3] = {mo[0], mo[1], mo[2]};
            u_to_q_nl(&m_.node_Q[9 * (size_t)s.ref_q], a[0], a[1], a[2], f);
            u_to_q_nl(&m_.node_Q[9 * (size_t)s.rot_q], b[0], b[1], b[2], mo);
        }
        for (size_t i = 0; i < 3; i++) { f_ext[3 * (size_t)s.ref_q + i] += f[i]; f_ext[3 * (size_t)s.rot_q + i] += mo[i]; }
    };
    const auto *cur = cur_step_ < (int)m_.step_data.size() ? &m_.step_data[(size_t)cur_step_].slave_loads : nullptr;
    if (has_prev_step_ && lw < 1.0)
        for (const auto &l : prev_slave_loads_) add(l, (1.0 - lw) * l.v);
    if (cur) for (const auto &l : *cur) add(l, l.v * (l.amp < 0 ? lw : m_.amplitudes[(size_t)l.amp].eval(t_step, t0)));
}

void NlSolidProblem::add_rigid_tangent(const Vec &dq, Vec &y) const
{
    for (size_t b = 0; b < rigid_trial_.size(); b++) {
        const size_t p = (size_t)rigid_rot_[b];
        const double *K = rigid_trial_[b].K;
        double Kq[9];
        if (m_.has_transform) rot_blk_nl(&m_.node_Q[9 * p], K, &m_.node_Q[9 * p], Kq);
        else std::copy_n(K, 9, Kq);
        for (size_t i = 0; i < 3; i++)
            for (size_t j = 0; j < 3; j++) y[3 * p + i] += Kq[3 * i + j] * dq[3 * p + j];
    }
}

bool NlSolidProblem::eliminate_ties()
{
    const char *env = std::getenv("FS_NL_TIE_EXACT");
    if ((env && *env == '0') || !tie_c_) return false;
    if (!m_.slaves.empty() || m_.nq_nodes != m_.n_nodes || m_.has_transform || !m_.C.empty() || !m_.pilot_lock.empty() ||
        m_.has_contact || m_.has_dynamic || m_.has_perturbation || m_.has_frequency || m_.has_buckle ||
        m_.has_model_change || m_.has_aniso || m_.has_law) return false;
    for (const auto &sd : m_.step_data)
        if (sd.perturbation || ((sd.nlgeom || m_.has_nlgeom) && !sd.face_loads.empty())) return false;
    tie_want_ = true;
    return true;
}

void NlSolidProblem::complete_increment(const Vec &q, Vec &dq) const
{
    if (!tie_on_) return;
    const int n = m_.nq();
    Vec &v = tie_tmp_;
    v.resize((size_t)n);
    const double *qp = q.data(), *dp = dq.data();
    double *vp = v.data();
    auto sum = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) vp[i] = qp[i] + dp[i]; };
    if (use_spin_ && n >= 8192) fsspin::prange(n, sum);
    else sum(0, n);
    tie_.expand<3>(vp);
    const auto &bc = bc_fixed(), &all = tie_.fixed();
    for (int i = 0; i < n; i++) if (all[(size_t)i] && !bc[(size_t)i]) dq[(size_t)i] = v[(size_t)i] - q[(size_t)i];
}

// The solve moves a rigid body by a small turn d from where it is. Its three unknowns are the rotation vector w since the
// last converged increment, and exp(w + dw) = exp(d) exp(w) to first order for dw = d - w x d / 2 + c w x (w x d) with
// c = 1/|w|^2 - cot(|w|/2) / (2 |w|) (inverse of the left Jacobian of SO(3), e.g. Sola et al. 2018, arXiv 1812.01537).
// Without it Newton is exact only for turns about one axis. The map has a pole at a full turn: past 4 rad (c = 0.12) the
// plain step stays.
void NlSolidProblem::turn_increment(const Vec &q, const std::vector<char> &fixed, Vec &dq) const
{
    // Rows of equations and springs act on w itself
    if (rigid_.empty() || !cur_nlgeom_ || cur_perturbation_ || !m_.C.empty() || !m_.pilot_eq.empty() || !contributors_.empty()) return;
    for (size_t b = 0; b < rigid_.size(); b++) {
        const size_t p = (size_t)rigid_rot_[b], at = 3 * p;
        if (fixed[at] || fixed[at + 1] || fixed[at + 2]) continue;
        const double *Q = m_.has_transform ? &m_.node_Q[9 * p] : nullptr; // columns: the axes of the node
        double w[3], d[3];
        for (size_t i = 0; i < 3; i++) {
            w[i] = Q ? Q[i] * q[at] + Q[3 + i] * q[at + 1] + Q[6 + i] * q[at + 2] : q[at + i];
            d[i] = Q ? Q[i] * dq[at] + Q[3 + i] * dq[at + 1] + Q[6 + i] * dq[at + 2] : dq[at + i];
            w[i] -= rigid_[b].t[i];
        }
        const double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2], th = std::sqrt(th2);
        if (th > 4.0) continue;
        const double c = th > 1e-2 ? 1.0 / th2 - 0.5 / (th * std::tan(0.5 * th)) : 1.0 / 12.0 + th2 / 720.0;
        const double a[3] = {w[1] * d[2] - w[2] * d[1], w[2] * d[0] - w[0] * d[2], w[0] * d[1] - w[1] * d[0]};
        const double e[3] = {w[1] * a[2] - w[2] * a[1], w[2] * a[0] - w[0] * a[2], w[0] * a[1] - w[1] * a[0]};
        for (int i = 0; i < 3; i++) d[i] += c * e[i] - 0.5 * a[i];
        for (size_t i = 0; i < 3; i++) dq[at + i] = Q ? Q[3 * i] * d[0] + Q[3 * i + 1] * d[1] + Q[3 * i + 2] * d[2] : d[i];
    }
}

void NlSolidProblem::q_of_nodes(const Vec &u, Vec &q) const
{
    q = u;
    if (!m_.has_transform) return;
    const NodeAxes::Ptr Qp = m_.node_Q.data();
    for (size_t p = 0; p < (size_t)m_.n_nodes; p++) u_to_q_nl(Qp + 9 * p, u[3 * p], u[3 * p + 1], u[3 * p + 2], &q[3 * p]);
}

void NlSolidProblem::begin_step(int step_idx)
{
    own_history();
    tie_on_ = false; // until the end of this function
    const bool next_is_pert = (step_idx >= 0 && step_idx < (int)m_.step_data.size() && m_.step_data[step_idx].perturbation);
    post_lambda_ = 1.0;
    // Masks of steps that are neither this one nor the one before go back to their packed form (contributors keep a
    // pointer to the fixed mask of the step they last saw, so only without them).
    if (contributors_.empty() && step_idx >= 0 && step_idx < (int)m_.step_data.size()) {
        const auto &a = m_.step_data[(size_t)step_idx], &b = m_.step_data[(size_t)std::max(0, step_idx - 1)];
        const auto &c = m_.step_data[(size_t)std::clamp(cur_step_, 0, (int)m_.step_data.size() - 1)];
        auto drop = [&](SharedMask Model::StepData::*f) {
            for (const auto &sd : m_.step_data) {
                const SharedMask &k = sd.*f;
                if (!k.same_block(a.*f) && !k.same_block(b.*f) && !k.same_block(c.*f)) k.drop();
            }
        };
        drop(&Model::StepData::fixed);
        drop(&Model::StepData::hold);
        drop(&Model::StepData::elem_active);
    }
    if (step_idx == 0) {
        std::fill(q_prev_step_end_.begin(), q_prev_step_end_.end(), 0.0);
        F_prev_ = nullptr;
        F_prev_step_.clear();
        prev_slave_loads_.clear();
        prev_face_loads_.clear();
        prev_grav_loads_.clear();
        has_prev_step_ = false;
        q_step_end_valid_ = false;
        last_general_step_ = -1;
        base_nlgeom_ = false;
        cur_perturbation_ = false;
    } else {
        if (!cur_perturbation_ && cur_step_ < (int)m_.step_data.size()) {
            // u_cur_nodes_/q_cur_ follow update_tangent, so they can be one Newton correction behind the committed
            // solution; that matters for dofs that were free and are fixed now (a *MODEL CHANGE hold).
            if (q_step_end_valid_ && q_step_end_.size() == (size_t)m_.nq()) {
                q_prev_step_end_.swap(q_step_end_);
                Vec().swap(q_step_end_);
            } else if (own_dofs()) q_of_nodes(u_cur_nodes_, q_prev_step_end_);
            else q_prev_step_end_ = q_cur_;
            q_step_end_valid_ = false;
            last_general_step_ = cur_step_;
            base_nlgeom_ = cur_nlgeom_;
        }
        if (last_general_step_ >= 0 && last_general_step_ < (int)m_.step_data.size()) {
            const auto &prev_sd = m_.step_data[(size_t)last_general_step_];
            const double pt_end = prev_sd.t_end > 0.0 ? prev_sd.t_end : 1.0;
            if (last_general_step_ < (int)m_.F.size()) {
                F_prev_ = &m_.F[(size_t)last_general_step_]; // empty F: no load
                if (prev_sd.amp_cloads.empty()) Vec().swap(F_prev_step_);
                else {
                    F_prev_step_ = *F_prev_;
                    F_prev_ = &F_prev_step_;
                    F_prev_step_.resize((size_t)m_.nq(), 0.0);
                    for (const auto &kv : prev_sd.amp_cloads) {
                        const double av = m_.amplitudes[kv.first].eval(pt_end, prev_sd.t0);
                        for (size_t i = 0; i < F_prev_step_.size(); i++) F_prev_step_[i] += av * kv.second[i];
                    }
                }
            }
            prev_face_loads_.clear();
            const auto *next_sd = (!next_is_pert && step_idx < (int)m_.step_data.size()) ? &m_.step_data[step_idx] : nullptr;
            prev_slave_loads_.clear();
            for (auto l : prev_sd.slave_loads) {
                // An amplitude takes the place of the old value at once
                if (next_sd && std::any_of(next_sd->slave_loads.begin(), next_sd->slave_loads.end(), [&](const auto &n) { return n.amp >= 0 && n.slave == l.slave && n.dof == l.dof; })) continue;
                if (l.amp >= 0) { l.v *= m_.amplitudes[(size_t)l.amp].eval(pt_end, prev_sd.t0); l.amp = -1; }
                prev_slave_loads_.push_back(l);
            }
            for (auto fl : prev_sd.face_loads) {
                bool overridden = false;
                if (next_sd) {
                    for (const auto &nfl : next_sd->face_loads)
                        if (nfl.elem == fl.elem && nfl.face == fl.face && nfl.amp >= 0) { overridden = true; break; }
                }
                if (overridden) continue;
                if (fl.amp >= 0) { fl.p *= m_.amplitudes[fl.amp].eval(pt_end, prev_sd.t0); fl.amp = -1; }
                prev_face_loads_.push_back(fl);
            }
            prev_grav_loads_.clear();
            prev_grav_loads_.reserve(prev_sd.grav_loads.size());
            for (auto gl : prev_sd.grav_loads) {
                bool overridden = false;
                if (next_sd) {
                    // An amplitude-driven load of the next step on the same GRAV key (target set, direction)
                    // replaces this one outright (no ramp from the old value, as in ccx).
                    for (const auto &ngl : next_sd->grav_loads)
                        if (ngl.elem == gl.elem && ngl.amp >= 0 && (gl.key < 0 || ngl.key == gl.key)) { overridden = true; break; }
                }
                if (overridden) continue;
                if (gl.amp >= 0) {
                    const double av = m_.amplitudes[gl.amp].eval(pt_end, prev_sd.t0);
                    gl.b[0] *= av; gl.b[1] *= av; gl.b[2] *= av;
                    gl.amp = -1;
                }
                prev_grav_loads_.push_back(gl);
            }
            has_prev_step_ = true;
        }
    }
    // The eigenvalue steps: stress stiffness of the base stresses, also after a base without NLGEOM
    const bool next_is_buckle = (step_idx >= 0 && step_idx < (int)m_.step_data.size() && (m_.step_data[step_idx].is_buckle || m_.step_data[step_idx].is_frequency));
    cur_step_ = step_idx;
    cur_perturbation_ = next_is_pert;
    cur_pert_lin_buckle_ = cur_perturbation_ && next_is_buckle && !base_nlgeom_ && !m_.has_hyperelastic && !m_.has_plastic;
    if (cur_perturbation_) {
        set_nlgeom(base_nlgeom_ || cur_pert_lin_buckle_);
        if (lean_) {
            u_state_ = u_base_;
            state_new_ = false;
        } else {
            if (!compact_state_) copy_records(state_trial_, state_committed_);
            if (m_.has_plastic) {
                copy_records(plastic_cache_, plastic_cache_committed_);
                for (PlasticGpCache &pc : plastic_cache_) unload(pc, cur_nlgeom_);
            }
        }
        if (!eig_svk_.empty()) eig_svk_ = eig_svk_committed_;
    } else {
        set_nlgeom(m_.has_hyperelastic || (step_idx < (int)m_.step_data.size() ? (bool)m_.step_data[step_idx].nlgeom : m_.has_nlgeom));
        tan_load_ = false;
    }
    set_history_form(cur_nlgeom_);
    // A step that counts from the undeformed part starts with unturned rigid bodies and a material that never yielded
    from_start_ = next_is_buckle && !next_is_pert;
    if (step_idx == 0 || from_start_) rigid_.assign(rigid_.size(), RigidPose());
    if (from_start_ && m_.has_plastic) forget_yielding();
    if (cur_perturbation_) // K comes from the last iteration, which keeps all of it when a moment acts; from here on solvers for symmetric matrices
        for (auto &p : rigid_)
            for (int i = 0; i < 3; i++) {
                double &a = p.K[3 * ((i + 2) % 3) + (i + 1) % 3], &b = p.K[3 * ((i + 1) % 3) + (i + 2) % 3];
                p.M[i] += 0.5 * (a - b);
                a = b = 0.5 * (a + b);
            }
    rigid_trial_ = rigid_;
    set_levers(rigid_);
    rigid_moment_ = false;
    if (cur_nlgeom_ && !cur_perturbation_)
        for (const int p : rigid_rot_)
            for (size_t i = 3 * (size_t)p; i < 3 * (size_t)p + 3; i++) {
                for (const Vec &F : m_.F) rigid_moment_ |= i < F.size() && F[i] != 0.0;
                for (const auto &sd : m_.step_data)
                    for (const auto &kv : sd.amp_cloads) rigid_moment_ |= kv.second[i] != 0.0;
            }
    // Elements removed by this step's *MODEL CHANGE: their release is captured once the step's eigenstrain and
    // temperature start values are set (below).
    const bool want_rel = !cur_perturbation_ && m_.has_model_change && has_prev_step_ && step_idx > rel_step_done_ &&
                          step_idx < (int)m_.step_data.size();
    std::vector<char> prev_on;
    if (want_rel) prev_on = elem_on_;
    apply_element_mask(step_idx);
    nh_cache_valid_ = false;
    st8_from_res_ = false;
    st8_is_tangent_ = false;
    st4_dirty_ = true;
    mip_next_ = mip_tan_mode_ = 0;
    Vec().swap(u_com_);
    c_grp_ready_ = false;
    face_tan_cache_.clear();
    face_edges_.edge.clear();

    // Precompute constant Total Lagrangian gravity force vectors once per step (zero element loop during eval_residual!)
    has_grav_prev_ = has_prev_step_ && !prev_grav_loads_.empty();
    if (has_grav_prev_) {
        grav_f_prev_.assign(3 * (size_t)m_.n_nodes, 0.0);
        eval_grav_loads_force(prev_grav_loads_, 1.0, grav_f_prev_);
    } else {
        grav_f_prev_.clear();
    }
    grav_f_cur_amp_.clear();
    has_grav_cur_ = false;
    grav_f_cur_.clear();
    if (cur_step_ < (int)m_.step_data.size() && !m_.step_data[cur_step_].grav_loads.empty()) {
        const auto &all_g = m_.step_data[cur_step_].grav_loads;
        std::vector<Model::GravLoad> some_g;
        std::map<int, std::vector<Model::GravLoad>> amp_g;
        const bool all_plain = std::all_of(all_g.begin(), all_g.end(), [&](const Model::GravLoad &gl) { return gl.amp < 0 && elem_on(gl.elem); });
        if (!all_plain)
            for (const auto &gl : all_g) {
                if (!elem_on(gl.elem)) continue;
                if (gl.amp < 0) some_g.push_back(gl);
                else amp_g[gl.amp].push_back(gl);
            }
        const auto &plain_g = all_plain ? all_g : some_g;
        if (!plain_g.empty()) {
            has_grav_cur_ = true;
            grav_f_cur_.assign(3 * (size_t)m_.n_nodes, 0.0);
            eval_grav_loads_force(plain_g, 1.0, grav_f_cur_);
        }
        for (const auto &kv : amp_g) {
            Vec gv(3 * (size_t)m_.n_nodes, 0.0);
            eval_grav_loads_force(kv.second, 1.0, gv);
            grav_f_cur_amp_.push_back({kv.first, std::move(gv)});
        }
    }
    if (has_eig_) {
        // Step-start values = previous step-end values; new targets ramp over a general step and hold afterwards.
        if (step_idx == 0) {
            std::fill(eig_end_.begin(), eig_end_.end(), 0.0);
            Tgp_end_ = Tgp0_;
        }
        eig_start_ = eig_end_;
        Tgp_start_ = Tgp_end_;
        eig_prev_end_valid_ = false; // eig_start_ is the previous step's end until a reset or !ramp target moves it
        if (!cur_perturbation_ && step_idx >= 0 && step_idx < (int)m_.step_data.size()) {
            const auto &sd = m_.step_data[(size_t)step_idx];
            if (!sd.T.empty() && !Tgp_end_.empty()) interp_gp_temp(sd.T, Tgp_end_);
            if (sd.elem_eigen_reset) {
                // *INHERENT STRAIN, OP=NEW: every target goes to zero, ramped over the step or at its start.
                if (eig_end_.empty()) {
                    eig_start_.assign(6 * (size_t)m_.n_elems, 0.0);
                    eig_end_.assign(6 * (size_t)m_.n_elems, 0.0);
                }
                std::fill(eig_end_.begin(), eig_end_.end(), 0.0);
                if (!sd.elem_eigen_reset_ramp) {
                    save_eig_prev_end();
                    std::fill(eig_start_.begin(), eig_start_.end(), 0.0);
                }
            }
            for (const auto &ee : sd.elem_eigen) set_elem_eigenstrain(ee.elem, ee.e, ee.ramp);
        }
        eig_fref_dirty_ = true;
        eig_first_tan_ = true;
    }
    if (want_rel) {
        rel_step_done_ = step_idx;
        capture_removal_release(prev_on);
    }
    step_zero_load_birth_ = detect_zero_load_birth(step_idx);
    const auto &sfix_now = bc_fixed();
    tie_dt_ = 0.0;
    if (tie_want_) {
        TieExact t;
        const auto t0 = std::chrono::steady_clock::now();
        const bool on = t.build(m_, sfix_now);
        if (!on || !t.same_ties(tie_)) { tie_ = std::move(t); tie_ver_++; }
        else { t = TieExact(); tie_.set_fixed(sfix_now); }
        tie_on_ = on;
        tie_c_->set_exact(on, tie_ver_);
        const char *tr_env = std::getenv("FS_NL_TRACE");
        if (tr_env && std::atoi(tr_env) != 0)
            std::fprintf(stderr, "  [TIE] eliminated=%d nodes=%d %.2fms\n", (int)on, tie_.size(),
                         1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
#ifdef FS_NL_HAVE_SIMD
    if (law_) {
        // Everything of an element with a general law in one pass, where only the grouped kernels run
        const bool full = compact_state_ && !m_.has_model_change && !cur_perturbation_;
        if (full != law_->full()) {
            law_->set_full(full);
            simd_layout_dirty_ = true;
        }
        const size_t n = full && law_->n_elements() == m_.n_elems ? 0 : (size_t)m_.n_elems; // the averages are the kernels'
        if (compact_state_ && elem_avg_svk_.size() + elem_avg_nh_.size() != (n ? avg_size(false) + avg_size(true) : 0)) {
            NoInitVec<float>().swap(elem_avg_svk_);
            NoInitVec<float>().swap(elem_avg_nh_);
            if (n) { elem_avg_svk_.resize(avg_size(false)); elem_avg_nh_.resize(avg_size(true)); }
        }
    }
#endif
    for (auto &c : contributors_) c->begin_step(step_idx, cur_nlgeom_, sfix_now);
}

// Internal force of the elements this step removes, at the previous step's end: from their committed Gauss-point
// states, or (compact state, which keeps none) recomputed from the previous step-end displacement with the residual's
// law. Before the removal the remaining model was in equilibrium with it, so -(1 - lambda) rel_q_ in f_ext keeps that
// equilibrium at lambda = 0 and releases it linearly over the step; at lambda = 1 the step is the plain removal. The
// ramp is a fallback only (on_increment_cutback): the default stays the instant release.
void NlSolidProblem::capture_removal_release(const std::vector<char> &prev_on)
{
    rel_q_.clear();
    rel_step_ = -1;
    rel_ramp_on_ = false;
    rel_committed_ = false;
    std::vector<int> rem;
    for (int e = 0; e < m_.n_elems; e++) {
        const bool was_on = prev_on.empty() || prev_on[(size_t)e] != 0;
        if (was_on && !elem_on(e)) rem.push_back(e);
    }
    if (rem.empty()) return;
    if (!compact_state_ && state_committed_.size() != 4 * (size_t)m_.n_elems) return;
    Vec u0;
    if (compact_state_) {
        if (q_prev_step_end_.size() != (size_t)m_.nq()) return;
        expand_total(q_prev_step_end_, u0);
    }
    Vec fn(3 * (size_t)m_.n_nodes, 0.0);
    bool any = false;
    for (int e : rem) {
        const bool is_curv = elem_is_curv_[(size_t)e] != 0;
        GpState st[4];
        bool ok = true;
        if (!compact_state_) {
            for (int g = 0; g < 4; g++) st[g] = state_committed_[4 * (size_t)e + g];
        } else {
            const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
            const auto &mp = m_.materials[(size_t)mi];
            if (mp.is_hyperelastic) {
                NhGpCache nh[4];
                eval_elem_gp_state(m_, u0.data(), e, base_nlgeom_, is_curv, st, nh);
            } else {
                double Hg[4][9];
                nl_elem_gp_H(m_, u0.data(), e, is_curv, Hg);
                const double *s0 = sf_offset_for_step(e, last_general_step_);
                for (int g = 0; g < 4 && ok; g++) {
                    double e0[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    if (has_eig_) committed_eigenstrain(4 * (size_t)e + g, mp, e0);
                    ok = nl_eig_gp_state(mp, Hg[g], base_nlgeom_, e0, s0 ? s0 + 6 * g : nullptr, st[g]);
                }
            }
        }
        if (!ok) continue;
        double fe[30];
        nl_elem_fint(m_, e, is_curv, st, fe);
        const int *cn = &m_.tets[10 * (size_t)e];
        for (int a = 0; a < 10; a++)
            for (int i = 0; i < 3; i++) fn[3 * (size_t)cn[a] + i] += fe[3 * a + i];
        any = true;
    }
    if (!any) return;
    m_.restrict(fn, rel_q_);
    if (rel_q_.size() != (size_t)m_.nq()) { rel_q_.clear(); return; }
    rel_step_ = cur_step_;
}

// A step that only switches elements on strain-free, with every load, prescribed displacement, eigenstrain and
// temperature held at the previous step's end values, keeps the previous equilibrium: the born elements are stress
// free at the current position and no other term of the residual changes. Called at the end of begin_step.
bool NlSolidProblem::detect_zero_load_birth(int step_idx) const
{
    if (cur_perturbation_ || step_idx <= 0 || step_idx >= (int)m_.step_data.size()) return false;
    if (m_.has_contact || m_.has_plastic || !m_.has_model_change || !has_prev_step_) return false;
    if (!contributors_.empty() || last_general_step_ < 0 || last_general_step_ >= (int)m_.step_data.size()) return false;
    if (cur_nlgeom_ != base_nlgeom_) return false;
    const auto &sd = m_.step_data[(size_t)step_idx];
    const auto &pd = m_.step_data[(size_t)last_general_step_];
    if (sd.added_strain_free.empty() || !sd.added_with_strain.empty()) return false;
    // No element active in the previous step is removed now.
    if (!pd.elem_active.empty() || !sd.elem_active.empty()) {
        for (int e = 0; e < m_.n_elems; e++) {
            const bool was_on = pd.elem_active.empty() || pd.elem_active[(size_t)e] != 0;
            const bool is_on = sd.elem_active.empty() || sd.elem_active[(size_t)e] != 0;
            if (was_on && !is_on) return false;
        }
    }
    // External loads: no amplitude loads, no face or body loads, the same concentrated loads as at the previous end.
    if (!sd.amp_cloads.empty() || !sd.slave_loads.empty() || !sd.face_loads.empty() || !sd.grav_loads.empty()) return false;
    if (!prev_slave_loads_.empty() || !prev_face_loads_.empty() || !prev_grav_loads_.empty()) return false;
    const Vec *F_cur = (step_idx < (int)m_.F.size()) ? &m_.F[(size_t)step_idx] : nullptr;
    const size_t n_prev = F_prev_ ? F_prev_->size() : 0;
    for (size_t i = 0; i < n_prev; i++) {
        const double f1 = (F_cur && i < F_cur->size()) ? (*F_cur)[i] : 0.0;
        if (f1 != (*F_prev_)[i]) return false;
    }
    // Entries past the previous step's load vector were zero then: they must still be zero.
    if (F_cur) for (size_t i = n_prev; i < F_cur->size(); i++) if ((*F_cur)[i] != 0.0) return false;
    // Eigenstrain and temperature held over the step.
    if (sd.elem_eigen_reset || !sd.elem_eigen.empty()) return false;
    if (eig_start_ != eig_end_ || Tgp_start_ != Tgp_end_) return false;
    // Prescribed displacements: every fixed dof keeps its previous-step value, and every dof freed now was a hold
    // dof (used only by removed elements) in the previous step, so no reaction is released.
    const auto &sfix = step_fixed();
    const auto &pfix = pd.has_step_bc ? pd.fixed : m_.fixed;
    const std::vector<char> *hold = sd.hold.empty() ? nullptr : &sd.hold.get();
    const std::vector<char> *phold = pd.hold.empty() ? nullptr : &pd.hold.get();
    const Vec *ubc = sd.u_bc.empty() ? nullptr : &sd.u_bc;
    const int n = m_.nq();
    if (q_prev_step_end_.size() != (size_t)n || sfix.size() != (size_t)n || pfix.size() != (size_t)n) return false;
    for (int i = 0; i < n; i++) {
        if (sfix[(size_t)i]) {
            if (hold && (*hold)[(size_t)i]) {
                // A hold dof stays at its previous-step value (apply_dirichlet); an explicit, different target on it
                // would be a prescribed change, so take the general path then.
                if (!sd.u_bc_amp.empty() && sd.u_bc_amp[(size_t)i] >= 0) return false;
                const double u1 = ubc ? (*ubc)[(size_t)i] : 0.0;
                if (u1 != 0.0 && u1 != q_prev_step_end_[(size_t)i]) return false;
                continue;
            }
            if (!sd.u_bc_amp.empty() && sd.u_bc_amp[(size_t)i] >= 0) return false;
            const double u1 = ubc ? (*ubc)[(size_t)i] : 0.0;
            if (u1 != q_prev_step_end_[(size_t)i]) return false;
        } else if (pfix[(size_t)i] && !(phold && (*phold)[(size_t)i])) {
            return false;
        }
    }
    return true;
}

// Switches el_in_/el_bd_ and the SIMD groups to the step's *MODEL CHANGE mask. main.cpp calls begin_step again
// for each step when it writes the stress, so this only acts when the mask differs and the re-activation hook
// runs once per step, during the solve.
void NlSolidProblem::apply_element_mask(int step_idx)
{
    if (!m_.has_model_change) return;
    static const std::vector<char> all_on;
    const bool in_range = step_idx >= 0 && step_idx < (int)m_.step_data.size();
    const std::vector<char> &want = in_range ? m_.step_data[(size_t)step_idx].elem_active : all_on;
    if (want != elem_on_) {
        elem_on_ = want;
        for (int t = 0; t < nt_; t++) {
            el_in_[(size_t)t].clear();
            for (int e : el_in_all_[(size_t)t]) if (elem_on(e)) el_in_[(size_t)t].push_back(e);
            el_bd_[(size_t)t].clear();
            for (int e : el_bd_all_[(size_t)t]) if (elem_on(e)) el_bd_[(size_t)t].push_back(e);
        }
        simd_layout_dirty_ = true; // rebuilt by the next kernel that needs it (none in a post-processing replay)
        st8_from_res_ = false;
        active_ver_++;
    }
    if (in_range && step_idx > hook_step_done_) {
        hook_step_done_ = step_idx;
        const auto &sd = m_.step_data[(size_t)step_idx];
        on_elements_added(sd.added_strain_free);
    }
}

// Hook for elements switched back on, ADD=STRAIN FREE, at the start of a step (q_prev_step_end_ holds the previous step's committed
// solution). ADD=WITH STRAIN needs nothing: the elastic stress follows from the total displacement (minus an offset
// from an earlier strain-free birth, which stays, as in ccx), and a plastic element resumes from the state it was
// removed with. ADD=STRAIN FREE: the element's mechanical strain at this moment becomes a pre-strain subtracted from
// then on; it is taken in capture_birth_offsets() at the step's first residual, once the step's temperatures are set.
void NlSolidProblem::on_elements_added(const std::vector<int> &elems)
{
    if (sf_frozen_) return;
    for (int e : elems) {
        sf_on_[(size_t)e] = 0;
        sf_pending_.push_back(e);
    }
}

// Strain-free birth offset of the elements added this step: their mechanical stress S_svk(Fe) at the step-start
// displacement, with the eigenstrain and thermal strain at the load factor of the step's first residual. ccx takes
// prestr in the step's first results() call the same way (vold, temperatures at the end of the first increment), so
// the element starts stress-free in the position its nodes have, also where a node had never been active.
void NlSolidProblem::capture_birth_offsets(double lambda)
{
    Vec u0;
    expand_total(q_prev_step_end_, u0);
    for (int e : sf_pending_) {
        const int *c = &m_.tets[10 * (size_t)e];
        const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
        const auto &mp = m_.materials[(size_t)mi];
        const double *ji_e = &m_.jinv[36 * (size_t)e];
        const bool is_curv = elem_is_curv_[(size_t)e] != 0;
        double s0_new[24];
        for (int g = 0; g < 4; g++) {
            double G[30], F[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, e0[6], S[6];
            gp::grads(dN4_ + 30 * g, is_curv ? (ji_e + 9 * g) : ji_e, G);
            for (int a = 0; a < 10; a++) {
                const double *u = &u0[3 * (size_t)c[a]];
                for (int i = 0; i < 3; i++) {
                    F[3 * i + 0] += u[i] * G[3 * a + 0];
                    F[3 * i + 1] += u[i] * G[3 * a + 1];
                    F[3 * i + 2] += u[i] * G[3 * a + 2];
                }
            }
            gp_eigenstrain(4 * (size_t)e + g, lambda, mp, e0);
            if (!cur_nlgeom_) {
                // Small-strain birth step (a *PLASTIC model): the linear stress of sym(H) - e0, as the residual uses.
                double H[9];
                for (int k = 0; k < 9; k++) H[k] = F[k] - ((k % 4 == 0) ? 1.0 : 0.0);
                H[0] -= e0[0]; H[4] -= e0[1]; H[8] -= e0[2];
                H[1] -= e0[3]; H[3] -= e0[3];
                H[5] -= e0[4]; H[7] -= e0[4];
                H[2] -= e0[5]; H[6] -= e0[5];
                eval_constitutive_stress(mp, false, H, F, 1.0, s0_new + 6 * g);
            } else if (!eigen_svk_stress(mp, F, e0, nullptr, S, s0_new + 6 * g))
                fail("*MODEL CHANGE, ADD=STRAIN FREE: the eigenstrain of an added element is not invertible (I + e0)");
            if (mp.has_plastic) {
                // Small strain: the birth mechanical strain sym(H) - e0. NLGEOM: D0 = Fth^-1 C Fth^-1 - I, the birth
                // Green strain (times 2) that ccx takes off, so C_m = I at birth. The plastic state is kept (as in ccx).
                const size_t gid = 4 * (size_t)e + (size_t)g;
                double *ep0 = &sf_eps0_[6 * gid];
                ep0[0] = F[0] - 1.0 - e0[0]; ep0[1] = F[4] - 1.0 - e0[1]; ep0[2] = F[8] - 1.0 - e0[2];
                ep0[3] = 0.5 * (F[1] + F[3]) - e0[3];
                ep0[4] = 0.5 * (F[5] + F[7]) - e0[4];
                ep0[5] = 0.5 * (F[2] + F[6]) - e0[5];
                const double Jb = det3(F);
                if (!(Jb > 1e-12) || !std::isfinite(Jb))
                    fail("*MODEL CHANGE, ADD=STRAIN FREE: an added plastic element is inverted at its birth position");
                const double Fth[9] = {1.0 + e0[0], e0[3], e0[5], e0[3], 1.0 + e0[1], e0[4], e0[5], e0[4], 1.0 + e0[2]};
                const double jt = det3(Fth);
                if (!(jt > 1e-12) || !std::isfinite(jt))
                    fail("*MODEL CHANGE, ADD=STRAIN FREE: the eigenstrain of an added element is not invertible (I + e0)");
                double Ti[9], FT[9];
                inv3(Fth, jt, Ti);
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        FT[3 * i + j] = F[3 * i] * Ti[j] + F[3 * i + 1] * Ti[3 + j] + F[3 * i + 2] * Ti[6 + j];
                auto cc = [&](int i, int j) { return FT[i] * FT[j] + FT[3 + i] * FT[3 + j] + FT[6 + i] * FT[6 + j]; };
                double *D0 = &sf_D0_[6 * gid];
                D0[0] = cc(0, 0) - 1.0; D0[1] = cc(1, 1) - 1.0; D0[2] = cc(2, 2) - 1.0;
                D0[3] = cc(0, 1); D0[4] = cc(1, 2); D0[5] = cc(0, 2);
                pl_born_ = true;
            }
        }
        // Rebirth: archive the offset of the previous life so the stress of earlier steps can still be recomputed.
        double *s0_e = &sf_s0_[24 * (size_t)e];
        if (sf_birth_step_[(size_t)e] >= 0) {
            SfArchive a;
            a.step_lo = sf_birth_step_[(size_t)e];
            a.step_hi = cur_step_;
            a.elem = e;
            std::memcpy(a.s0.data(), s0_e, 24 * sizeof(double));
            sf_s0_archive_.push_back(a);
        }
        std::memcpy(s0_e, s0_new, 24 * sizeof(double));
        sf_birth_step_[(size_t)e] = cur_step_;
        sf_on_[(size_t)e] = 1;
    }
    sf_pending_.clear();
    st8_from_res_ = false;
}

void NlSolidProblem::am_birth_offset(int e, const double *u0, const double e0b[6], bool nlgeom, double s0[24]) const
{
    const int *c = &m_.tets[10 * (size_t)e];
    const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
    const auto &mp = m_.materials[(size_t)mi];
    const double *ji_e = &m_.jinv[36 * (size_t)e];
    const bool is_curv = elem_is_curv_[(size_t)e] != 0;
    for (int g = 0; g < 4; g++) {
        double G[30], F[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, S[6];
        gp::grads(dN4_ + 30 * g, is_curv ? (ji_e + 9 * g) : ji_e, G);
        for (int a = 0; a < 10; a++) {
            const double *u = &u0[3 * (size_t)c[a]];
            for (int i = 0; i < 3; i++) {
                F[3 * i + 0] += u[i] * G[3 * a + 0];
                F[3 * i + 1] += u[i] * G[3 * a + 1];
                F[3 * i + 2] += u[i] * G[3 * a + 2];
            }
        }
        if (!nlgeom) {
            double H[9];
            for (int k = 0; k < 9; k++) H[k] = F[k] - ((k % 4 == 0) ? 1.0 : 0.0);
            H[0] -= e0b[0]; H[4] -= e0b[1]; H[8] -= e0b[2];
            H[1] -= e0b[3]; H[3] -= e0b[3];
            H[5] -= e0b[4]; H[7] -= e0b[4];
            H[2] -= e0b[5]; H[6] -= e0b[5];
            eval_constitutive_stress(mp, false, H, F, 1.0, s0 + 6 * g);
        } else if (!eigen_svk_stress(mp, F, e0b, nullptr, S, s0 + 6 * g))
            fail("*MODEL CHANGE, ADD=STRAIN FREE: the eigenstrain of an added element is not invertible (I + e0)");
    }
}

void NlSolidProblem::am_elem_force(int e, const double *u0, const double e0[6], const double *s0, double fe[30]) const
{
    const int *c = &m_.tets[10 * (size_t)e];
    const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
    const auto &mp = m_.materials[(size_t)mi];
    const double *ji_e = &m_.jinv[36 * (size_t)e];
    const double *wd_e = &m_.wdet[4 * (size_t)e];
    const bool is_curv = elem_is_curv_[(size_t)e] != 0;
    for (int k = 0; k < 30; k++) fe[k] = 0.0;
    for (int g = 0; g < 4; g++) {
        double G[30], F[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, S[6], P[9];
        gp::grads(dN4_ + 30 * g, is_curv ? (ji_e + 9 * g) : ji_e, G);
        for (int a = 0; a < 10; a++) {
            const double *u = &u0[3 * (size_t)c[a]];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) F[3 * i + j] += u[i] * G[3 * a + j];
        }
        if (!eigen_svk_stress(mp, F, e0, s0 ? s0 + 6 * g : nullptr, S))
            fail("am-onesolve: the eigenstrain of an element is not invertible (I + e0)");
        mat3_sym6(F, S, P);
        const double w = wd_e[g];
        for (int a = 0; a < 10; a++)
            for (int i = 0; i < 3; i++)
                fe[3 * a + i] += w * (P[3 * i] * G[3 * a] + P[3 * i + 1] * G[3 * a + 1] + P[3 * i + 2] * G[3 * a + 2]);
    }
}

void NlSolidProblem::am_set_births(const Vec *s0, const std::vector<int> &birth_step)
{
    if (!has_sf_) fail("am_set_births: the model adds no element strain-free");
    if (s0) sf_s0_ = *s0;
    for (size_t e = 0; e < (size_t)m_.n_elems; e++) {
        sf_birth_step_[e] = birth_step[e];
        sf_on_[e] = birth_step[e] >= 0 ? 1 : 0;
    }
    sf_pending_.clear();
    sf_s0_archive_.clear();
    sf_frozen_ = true;
    st8_from_res_ = false;
}

const double *NlSolidProblem::sf_offset_for_step(int e, int step_idx) const
{
    if (!has_sf_ || e < 0 || e >= m_.n_elems) return nullptr;
    const int birth = sf_birth_step_[(size_t)e];
    if (birth < 0) return nullptr;
    if (step_idx >= birth) return sf_on_[(size_t)e] ? &sf_s0_[24 * (size_t)e] : nullptr;
    for (const auto &a : sf_s0_archive_)
        if (a.elem == e && a.step_lo <= step_idx && step_idx < a.step_hi) return a.s0.data();
    return nullptr;
}

const std::vector<char> *NlSolidProblem::step_hold() const
{
    if (cur_step_ < 0 || cur_step_ >= (int)m_.step_data.size()) return nullptr;
    const std::vector<char> &h = m_.step_data[(size_t)cur_step_].hold.get();
    return h.empty() ? nullptr : &h;
}

void NlSolidProblem::set_step_end_q(int step_idx, const Vec &q)
{
    (void)step_idx;
    if (cur_perturbation_) return;
    q_step_end_ = q;
    q_step_end_valid_ = true;
}

void NlSolidProblem::release_solve()
{
    auto drop = [](auto &...v) { (std::remove_reference_t<decltype(v)>().swap(v), ...); };
    drop(diag_q_, diag3_q_, dq_free_, u4_f64_, f4_f64_, y_red_, face_tan_cache_, face_edges_.edge);
    drop(f_bptr_, f_bcol_, f_e2b_, f_slave_els_, f_nptr_, f_nel_);
    f_pattern_ = 0;
    release_coarse();
}

void NlSolidProblem::release_coarse()
{
    auto drop = [](auto &...v) { (std::remove_reference_t<decltype(v)>().swap(v), ...); };
    drop(c_ptr_, c_col_, c_bptr_, c_bcol_, c_rows_, c_nptr_, c_eptr_, c_elist_, c_qlo_, c_qhi_, c_tlo_, c_t_elems_, c_e2b_, c_diag_b_);
#ifdef FS_NL_HAVE_SIMD
    for (ThreadSlice &sl : const_cast<std::vector<ThreadSlice> &>(slices_))
        for (SimdGroup &gr : sl.law) drop(gr.st8_sm); // only the smoother reads it
    law_mean_dirty_ = law_ != nullptr;
#endif
    drop(c_t_fast_svk_, c_t_fast_nh_, c_t_law_, c_t_pl_, c_t_pl_at_, c_t_gen_, c_t_ani_);
    coarse_pat_ready_ = coarse_csr_ready_ = c_grp_ready_ = false;
}

void NlSolidProblem::drop_operator_vectors()
{
    NoInitVec<double>().swap(u4_f64_);
    NoInitVec<double>().swap(f4_f64_);
    Vec().swap(du_nodes_);
    Vec().swap(y_nodes_);
    Vec().swap(dq_free_);
}

void NlSolidProblem::end_step(int step_idx)
{
    own_history();
    drop_operator_vectors(); // the results need the room
    if (cur_perturbation_) return;
    // Only plasticity needs the converged snapshot (its stress is path dependent); elastic, eigenstrain and
    // strain-free stress is recomputed per step from q in compute_nodal_stress, so nothing is kept per step.
    if (!m_.has_plastic || step_idx < 0 || !keep_stress_snapshots_) return;
    if (step_gp_cauchy_.size() <= (size_t)step_idx) step_gp_cauchy_.resize((size_t)step_idx + 1);
    Vec &snap = step_gp_cauchy_[(size_t)step_idx];
    snap.resize(24 * (size_t)m_.n_elems);
    const int E = m_.n_elems;
    auto snap_range = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        ElemGp loc;
        for (std::ptrdiff_t e = lo; e < hi; e++) {
            if (lean_) lean_elem((int)e, u_base_.data(), hist_.data(), loc);
            const GpState *est = lean_ ? loc.st : &state_committed_[4 * (size_t)e];
            const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
            const auto &mp = m_.materials[(size_t)mi];
            const bool fin = cur_nlgeom_ || mp.is_hyperelastic;
            double *dst = &snap[24 * (size_t)e];
            for (int g = 0; g < 4; g++) {
                const GpState &st = est[g];
                nl_cauchy(st.F, st.S, st.J, fin, dst + 6 * g);
            }
        }
    };
    if (use_spin_ && E >= 1024) fsspin::prange(E, snap_range);
    else snap_range(0, E);
}

void NlSolidProblem::step_time_breakpoints(int step_idx, std::vector<double> &ts) const
{
    ts.clear();
    if (!m_.has_amplitude || step_idx < 0 || step_idx >= (int)m_.step_data.size()) return;
    const auto &sd = m_.step_data[(size_t)step_idx];
    const double t_end = sd.t_end > 0.0 ? sd.t_end : 1.0;
    std::vector<char> used_amp(m_.amplitudes.size(), 0);
    for (int ai : sd.u_bc_amp) if (ai >= 0) used_amp[(size_t)ai] = 1;
    for (const auto &kv : sd.amp_cloads) if (kv.first >= 0) used_amp[(size_t)kv.first] = 1;
    for (const auto &l : sd.slave_loads) if (l.amp >= 0) used_amp[(size_t)l.amp] = 1;
    for (const auto &fl : sd.face_loads) if (fl.amp >= 0) used_amp[(size_t)fl.amp] = 1;
    for (const auto &gl : sd.grav_loads) if (gl.amp >= 0) used_amp[(size_t)gl.amp] = 1;
    for (size_t ai = 0; ai < used_amp.size(); ai++) {
        if (!used_amp[ai]) continue;
        const auto &amp = m_.amplitudes[ai];
        if (amp.pts.size() < 3 || amp.pts.size() > 64) continue;
        for (size_t i = 1; i + 1 < amp.pts.size(); i++) {
            const double t_s = amp.total_time ? (amp.pts[i].first - sd.t0) : amp.pts[i].first;
            if (t_s <= 1e-9 * t_end || t_s >= t_end - 1e-9 * t_end) continue;
            const double dt0 = std::max(amp.pts[i].first - amp.pts[i - 1].first, 1e-30);
            const double dt1 = std::max(amp.pts[i + 1].first - amp.pts[i].first, 1e-30);
            const double s0 = (amp.pts[i].second - amp.pts[i - 1].second) / dt0;
            const double s1 = (amp.pts[i + 1].second - amp.pts[i].second) / dt1;
            if (std::fabs(s1 - s0) > 1e-6 * std::max({std::fabs(s0), std::fabs(s1), 1e-12}))
                ts.push_back(t_s);
        }
    }
    std::sort(ts.begin(), ts.end());
    size_t w = 0;
    for (size_t i = 0; i < ts.size(); i++) {
        if (w == 0 || ts[i] - ts[w - 1] > 1e-9 * t_end) ts[w++] = ts[i];
    }
    ts.resize(w);
}

// Whether a load or a prescribed displacement goes one way, back and that way again, over all steps with their amplitudes.
// Ways of less than 1 % of the largest value of that load do not count.
bool NlSolidProblem::loads_repeat() const
{
    const int n_steps = (int)m_.step_data.size();
    if (n_steps < 3 && !m_.has_amplitude) return false;
    struct Way { std::vector<double> v; int step = -1; };
    // Turns of a series that starts at `at`; first: where the first one is
    auto turns = [](const std::vector<double> &v, double at, double top, size_t *first) {
        int n = 0, dir = 0;
        size_t last = 0;
        for (size_t i = 0; i < v.size(); i++) {
            const double d = v[i] - at;
            if (!(d * dir > 0.0)) {
                if (!(std::fabs(d) > 0.01 * top)) continue;
                if (dir && n++ == 0 && first) *first = last;
                dir = d > 0.0 ? 1 : -1;
            }
            at = v[i];
            last = i;
        }
        return n;
    };
    auto largest = [](const std::vector<double> &v) { double a = 0.0; for (double x : v) a = std::max(a, std::fabs(x)); return a; };

    enum Kind { FORCE, MOVE, FACE, BODY, SLAVE, KINDS };
    std::unordered_map<int64_t, Way> ways;
    for (int s = 0; s < n_steps; s++) {
        const Model::StepData &sd = m_.step_data[(size_t)s];
        if (sd.dynamic) return false;
        if (sd.perturbation || sd.is_frequency || sd.is_buckle) continue;
        const double t_end = sd.t_end > 0.0 ? sd.t_end : 1.0;
        const std::vector<char> &fixed = sd.has_step_bc ? sd.fixed.get() : m_.fixed, &hold = sd.hold.get();
        struct Load { int64_t key; double v; int amp; };
        std::vector<Load> loads;
        auto add = [&](Kind k, int64_t at, double v, int amp) { if (v != 0.0) loads.push_back({((int64_t)k << 48) + at, v, amp}); };
        if (s < (int)m_.F.size())
            for (size_t i = 0; i < m_.F[(size_t)s].size(); i++) if (!fixed[i]) add(FORCE, (int64_t)i, m_.F[(size_t)s][i], -1);
        for (const auto &kv : sd.amp_cloads)
            for (size_t i = 0; i < kv.second.size(); i++) if (!fixed[i]) add(FORCE, (int64_t)i, kv.second[i], kv.first);
        for (size_t i = 0; i < sd.u_bc.size(); i++)
            if (fixed[i] && (hold.empty() || !hold[i])) add(MOVE, (int64_t)i, sd.u_bc[i], sd.u_bc_amp.empty() ? -1 : sd.u_bc_amp[i]);
        for (const auto &l : sd.face_loads) add(FACE, 4 * (int64_t)l.elem + l.face, l.p, l.amp);
        std::set<int> bodies; // one element stands for all with the same load
        for (const auto &l : sd.grav_loads) {
            const double *b = l.b;
            const int k = std::fabs(b[0]) >= std::max(std::fabs(b[1]), std::fabs(b[2])) ? 0 : std::fabs(b[1]) >= std::fabs(b[2]) ? 1 : 2;
            if (b[k] != 0.0 && bodies.insert(l.key).second) add(BODY, 3 * ((int64_t)l.key + 1) + k, b[k], l.amp);
        }
        for (const auto &l : sd.slave_loads) add(SLAVE, 8 * (int64_t)l.slave + l.dof, l.v, l.amp);

        // The times that tell: the start for the jump of an amplitude, where one turns, and the end
        std::set<int> amps;
        for (const Load &l : loads) if (l.amp >= 0) amps.insert(l.amp);
        std::set<double> times;
        if (!amps.empty()) times.insert(0.0);
        for (const int a : amps) {
            const Model::Amplitude &amp = m_.amplitudes[(size_t)a];
            std::vector<double> t = {0.0}, v;
            for (const auto &p : amp.pts) {
                const double ts = p.first - (amp.total_time ? sd.t0 : 0.0);
                if (ts > 0.0 && ts < t_end) t.push_back(ts);
            }
            t.push_back(t_end);
            for (const double x : t) v.push_back(amp.eval(x, sd.t0));
            size_t first = 0;
            const int n = turns(v, v[0], largest(v), &first);
            if (n >= 2) return true;
            if (n == 1) times.insert(t[first]);
        }
        times.erase(t_end);
        std::vector<double> at(times.begin(), times.end());
        at.push_back(t_end);
        for (size_t k = 0; k < at.size(); k++) {
            const bool end = k + 1 == at.size();
            std::vector<double> scale(m_.amplitudes.size(), 0.0);
            for (const int a : amps) scale[(size_t)a] = m_.amplitudes[(size_t)a].eval(at[k], sd.t0);
            std::unordered_map<int64_t, double> now;
            for (const Load &l : loads) if (end || l.amp >= 0) now[l.key] += l.amp >= 0 ? scale[(size_t)l.amp] * l.v : l.v;
            for (const auto &x : now) { Way &w = ways[x.first]; w.v.push_back(x.second); w.step = s; }
        }
        for (auto &x : ways) { // what this step no longer has goes back to nothing; a support that is let go or held does not
            const size_t i = (size_t)(x.first & (((int64_t)1 << 48) - 1));
            if (x.second.step != s && ((x.first >> 48) != MOVE || (fixed[i] && (hold.empty() || !hold[i])))) x.second.v.push_back(0.0);
        }
    }
    double most[KINDS] = {};
    for (const auto &x : ways) { double &a = most[x.first >> 48]; a = std::max(a, largest(x.second.v)); }
    for (const auto &x : ways) {
        const double top = largest(x.second.v);
        if (top > 1e-6 * most[x.first >> 48] && turns(x.second.v, 0.0, top, nullptr) >= 2) return true;
    }
    return false;
}

bool NlSolidProblem::is_linear_step(int step_idx) const
{
    if (is_perturbation_step(step_idx)) return true;
    const bool nl = (step_idx < (int)m_.step_data.size()) ? m_.step_data[step_idx].nlgeom : m_.has_nlgeom;
    if (nl || m_.has_hyperelastic || m_.has_plastic) return false;
    for (const auto &c : contributors_)
        if (!c->is_linear()) return false;
    return !(is_dynamic_step(step_idx) && aniso_ && aniso_->stiffness_varies()); // its stiffness changes over the step
}

bool NlSolidProblem::is_dynamic_step(int step_idx) const
{
    return dyn_ && step_idx >= 0 && step_idx < (int)m_.step_data.size() && m_.step_data[(size_t)step_idx].dynamic;
}

void NlSolidProblem::begin_increment(double dt, bool start, bool whole)
{
    if (!dyn_) return;
    dyn_->begin_increment(dt, start);
    if (!tie_c_ || tie_c_->num_pairs() == 0) return;
    if (whole || !dyn_->active()) {
        tie_c_->set_added_stiffness(nullptr);
        tie_dt_ = 0.0;
    } else if (const double now = start ? -dt : dt; now != tie_dt_) {
        Vec d(6 * (size_t)m_.n_nodes, 0.0);
        dyn_->add_diag3(d, 1.0, d);
        tie_c_->set_added_stiffness(&d);
        tie_dt_ = now;
    }
}

// The loads as eval_residual adds them up in a *DYNAMIC step, the supports as dirichlet_gap
bool NlSolidProblem::dynamic_shapes(const Vec &q0, std::vector<std::pair<int, Vec>> &loads, std::vector<std::pair<int, Vec>> &supports)
{
    if (!dyn_ || has_eig_ || !rigid_.empty() || rel_ramp_on_ || cur_step_ >= (int)m_.step_data.size()) return false;
    const Model::StepData &sd = m_.step_data[(size_t)cur_step_];
    const size_t n3 = 3 * (size_t)m_.n_nodes, nq_ = (size_t)m_.nq();
    const auto &sfix = step_fixed();
    auto add = [&](std::vector<std::pair<int, Vec>> &to, int amp, Vec &&x) {
        if (&to == &loads) for (size_t i = 0; i < nq_; i++) if (sfix[i]) x[i] = 0.0;
        if (std::any_of(x.begin(), x.end(), [](double v) { return v != 0.0; })) to.emplace_back(amp, std::move(x));
    };
    // What springs, ties and the like do without any displacement has to stay the same over the step
    const Vec zero(n3, 0.0);
    Vec rest[2];
    for (int k = 0; k < 2; k++) {
        Vec fi(n3, 0.0), fe(n3, 0.0);
        for (auto &c : contributors_)
            if (c.get() != dyn_ && !c->eval_force(zero, k ? 1.0 : 0.3, fi, fe)) return false;
        for (size_t i = 0; i < n3; i++) fe[i] -= fi[i];
        rest[k] = std::move(fe);
    }
    double top = 0.0, diff = 0.0;
    for (size_t i = 0; i < n3; i++) {
        top = std::max(top, std::fabs(rest[1][i]));
        diff = std::max(diff, std::fabs(rest[1][i] - rest[0][i]));
    }
    if (diff > 1e-12 * top) return false;

    std::vector<int> amps;
    auto use = [&](int a) { if (std::find(amps.begin(), amps.end(), a) == amps.end()) amps.push_back(a); };
    for (const auto &fl : sd.face_loads) use(fl.amp < 0 ? -1 : fl.amp);
    for (const auto &kv : grav_f_cur_amp_) use(kv.first);
    for (const auto &kv : sd.amp_cloads) use(kv.first);
    use(-1);
    if (amps.size() > 24) return false;
    Vec q;
    for (int a : amps) {
        Vec f = a < 0 ? rest[1] : Vec(n3, 0.0);
        std::vector<Model::FaceLoad> fl;
        for (const auto &l : sd.face_loads) if ((l.amp < 0 ? -1 : l.amp) == a) { fl.push_back(l); fl.back().amp = -1; }
        if (!fl.empty()) eval_face_loads_force(zero, fl, 1.0, false, f, false, 0.0, 0.0);
        if (a < 0 && has_grav_cur_) for (size_t i = 0; i < n3; i++) f[i] += grav_f_cur_[i];
        for (const auto &kv : grav_f_cur_amp_) if (kv.first == a) for (size_t i = 0; i < n3; i++) f[i] += kv.second[i];
        m_.restrict(f, q);
        if (a < 0 && cur_step_ < (int)m_.F.size() && !m_.F[(size_t)cur_step_].empty())
            for (size_t i = 0; i < nq_; i++) q[i] += m_.F[(size_t)cur_step_][i];
        for (const auto &kv : sd.amp_cloads) if (kv.first == a) for (size_t i = 0; i < nq_; i++) q[i] += kv.second[i];
        add(loads, a, Vec(q));
    }

    const std::vector<char> *hold = step_hold();
    std::map<int, Vec> sup;
    auto at = [&](int a) -> Vec & { Vec &x = sup[a]; x.resize(nq_, 0.0); return x; };
    for (size_t i = 0; i < nq_; i++) {
        if (!sfix[i]) continue;
        const double u0 = has_prev_step_ ? q_prev_step_end_[i] : 0.0, u1 = sd.u_bc.empty() ? 0.0 : sd.u_bc[i];
        const int a = sd.u_bc.empty() || sd.u_bc_amp.empty() ? -1 : sd.u_bc_amp[i];
        const bool held = hold && (*hold)[i];
        const double c = (held || a < 0 ? u0 : 0.0) - q0[i];
        if (c != 0.0) at(-1)[i] = c;
        if (held) continue;
        if (a >= 0) { if (u1 != 0.0) at(a)[i] = u1; }
        else if (u1 != u0) at(-2)[i] = u1 - u0;
    }
    if (sup.size() > 24) return false;
    for (auto &kv : sup) add(supports, kv.first, std::move(kv.second));
    return true;
}

void NlSolidProblem::dynamic_apply(int part, const Vec &x, Vec &y) const
{
    if (part == 0) {
        dyn_->skip_tangent(true);
        apply_tangent_unmasked(x, y);
        dyn_->skip_tangent(false);
        return;
    }
    const bool direct_q = m_.slaves.empty() && m_.nq_nodes == m_.n_nodes && !m_.has_transform;
    if (part == 3) {
        m_.expand(x, du_nodes_);
        y_nodes_.assign(3 * (size_t)m_.n_nodes, 0.0);
        for (const auto &c : contributors_)
            if (dynamic_cast<const TieContributor *>(c.get())) c->apply_tangent(du_nodes_, 1.0, du_nodes_, y_nodes_);
        m_.restrict(y_nodes_, y);
    } else if (direct_q) {
        y.assign((size_t)m_.nq(), 0.0);
        dyn_->apply_part(part == 2, x.data(), y.data());
    } else {
        m_.expand(x, du_nodes_);
        y_nodes_.assign(3 * (size_t)m_.n_nodes, 0.0);
        dyn_->apply_part(part == 2, du_nodes_.data(), y_nodes_.data());
        m_.restrict(y_nodes_, y);
    }
    const auto &sfix = step_fixed();
    for (size_t i = 0; i < y.size(); i++) if (sfix[i]) y[i] = 0.0;
}

bool NlSolidProblem::dynamic_mass(int q, const double *const *x, double *const *y) const
{
    if (!m_.slaves.empty() || m_.nq_nodes != m_.n_nodes || m_.has_transform) return false;
    dyn_->mass_columns(q, x, y);
    const auto &sfix = step_fixed();
    auto each0 = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++) if (sfix[(size_t)i]) for (int c = 0; c < q; c++) y[c][i] = 0.0;
    };
    fsspin::prange((std::ptrdiff_t)m_.nq(), each0);
    return true;
}

bool NlSolidProblem::dynamic_ties() const
{
    for (const auto &c : contributors_)
        if (const auto *t = dynamic_cast<const TieContributor *>(c.get())) if (t->num_pairs() > 0) return true;
    return false;
}

int NlSolidProblem::dynamic_damping(double &alpha) const { return dyn_->damping(alpha); }

bool NlSolidProblem::dynamic_mass_diag(Vec &d) const
{
    const size_t nq_ = (size_t)m_.nq();
    Vec dn;
    dyn_->mass_diag(dn);
    d.assign(nq_, 0.0);
    std::vector<char> rigid((size_t)m_.nq_nodes, 0);
    for (const auto &r : m_.slaves) rigid[(size_t)r.ref_q] = rigid[(size_t)r.rot_q] = 1;
    for (int k = 0; k < m_.n_nodes; k++)
        if (m_.qn[(size_t)k] >= 0)
            for (int i = 0; i < 3; i++) d[3 * (size_t)m_.qn[(size_t)k] + (size_t)i] = dn[3 * (size_t)k + (size_t)i];
    std::vector<int> nodes; // the nodes of rigid bodies carry the mass of the whole body
    for (int p = 0; p < m_.nq_nodes; p++) if (rigid[(size_t)p]) nodes.push_back(p);
    if (nodes.size() > 40) return false;
    Vec e(nq_, 0.0), y;
    for (int p : nodes)
        for (size_t i = 3 * (size_t)p; i < 3 * (size_t)p + 3; i++) {
            if (step_fixed()[i]) continue;
            e[i] = 1.0;
            dynamic_apply(1, e, y);
            e[i] = 0.0;
            d[i] = y[i];
        }
    double sum = 0.0;
    size_t cnt = 0;
    for (double v : d) if (v > 0.0) { sum += v; cnt++; }
    if (cnt == 0) return false;
    for (double &v : d) if (!(v > 0.0)) v = sum / (double)cnt; // nodes without an element
    return true;
}

void NlSolidProblem::set_dynamic_state(const Vec &q, const Vec &v, const Vec &a, const Vec &ties, double load_factor, Vec &f_int)
{
    Vec un, vn, an, fe;
    if (dynamic_ties()) {
        m_.expand(ties, un);
        for (auto &c : contributors_)
            if (auto *t = dynamic_cast<TieContributor *>(c.get())) t->augment(un, 1.0, 0.0);
    }
    expand_total(q, un);
    m_.expand(v, vn);
    m_.expand(a, an);
    dyn_->set_state(un, vn, an);
    dyn_->plain(true);
    const bool ok = eval_residual(q, load_factor, f_int, fe);
    dyn_->plain(false);
    if (!ok) fail("the forces of a *DYNAMIC step cannot be evaluated");
    commit_state();
}

const Vec *NlSolidProblem::velocity() const { return dyn_ ? &dyn_->velocity() : nullptr; }

bool NlSolidProblem::is_perturbation_step(int step_idx) const
{
    return (step_idx >= 0 && step_idx < (int)m_.step_data.size() && m_.step_data[step_idx].perturbation);
}

void NlSolidProblem::eval_perturbation_rhs(Vec &f_ext_pert, Vec &du_bc_pert) const
{
    const int nq_ = m_.nq();
    const auto &sfix = bc_fixed();
    const Model::StepData *sd = (cur_step_ >= 0 && cur_step_ < (int)m_.step_data.size()) ? &m_.step_data[cur_step_] : nullptr;
    du_bc_pert.assign((size_t)nq_, 0.0);
    if (sd && !sd->u_bc.empty()) {
        for (int i = 0; i < nq_; i++)
            if (sfix[(size_t)i] && (sd->hold.empty() || !sd->hold[(size_t)i])) du_bc_pert[(size_t)i] = sd->u_bc[(size_t)i];
    }

    const double t_end = (sd && sd->t_end > 0.0) ? sd->t_end : 1.0;
    const double t0 = sd ? sd->t0 : 0.0;
    const bool has_nodal = (sd && !sd->face_loads.empty()) || has_grav_cur_ || !grav_f_cur_amp_.empty();
    if (has_nodal) {
        f_ext_nodes_.assign(3 * (size_t)m_.n_nodes, 0.0);
        if (has_grav_cur_) {
            for (size_t i = 0; i < f_ext_nodes_.size(); i++) f_ext_nodes_[i] += grav_f_cur_[i];
        }
        for (const auto &kv : grav_f_cur_amp_) {
            const double av = m_.amplitudes[(size_t)kv.first].eval(t_end, t0);
            for (size_t i = 0; i < f_ext_nodes_.size(); i++) f_ext_nodes_[i] += av * kv.second[i];
        }
        if (sd && !sd->face_loads.empty()) {
            eval_face_loads_force(u_cur_nodes_, sd->face_loads, 1.0, base_nlgeom_, f_ext_nodes_, true, t_end, t0);
        }
        m_.restrict(f_ext_nodes_, f_ext_pert);
    } else {
        f_ext_pert.assign((size_t)nq_, 0.0);
    }

    if (sd && !sd->slave_loads.empty()) add_slave_loads(1.0, t_end, t0, nullptr, f_ext_pert);
    if (cur_step_ >= 0 && cur_step_ < (int)m_.F.size() && !m_.F[(size_t)cur_step_].empty()) {
        const Vec &Fc = m_.F[(size_t)cur_step_];
        for (int i = 0; i < nq_; i++) f_ext_pert[(size_t)i] += Fc[(size_t)i];
    }
    if (sd && !sd->amp_cloads.empty()) {
        for (const auto &kv : sd->amp_cloads) {
            const double av = m_.amplitudes[(size_t)kv.first].eval(t_end, t0);
            for (int i = 0; i < nq_; i++) f_ext_pert[(size_t)i] += av * kv.second[(size_t)i];
        }
    }
    for (int i = 0; i < nq_; i++)
        if (sfix[(size_t)i]) f_ext_pert[(size_t)i] = 0.0;
}

bool NlSolidProblem::is_path_dependent() const
{
    if (m_.has_plastic) return true;
    for (const auto &c : contributors_)
        if (c->is_path_dependent()) return true;
    return false;
}

bool NlSolidProblem::augment_constraints(const Vec &q_total, double tol)
{
    if (contributors_.empty()) return false;
    const bool direct_q = m_.slaves.empty() && m_.nq_nodes == m_.n_nodes && !m_.has_transform;
    if (!direct_q) expand_total(q_total, u_scratch_);
    const Vec &u_ref_vec = direct_q ? q_total : u_scratch_;
    double u_max = 0.0;
    for (double v : u_ref_vec) u_max = std::max(u_max, std::fabs(v));
    bool changed = false;
    for (auto &c : contributors_) {
        if (c->augment(u_ref_vec, u_max, tol)) changed = true;
    }
    return changed;
}

int NlSolidProblem::contact_kept_at_rim() const
{
    int n = 0;
    for (const auto &c : contributors_) n += c->kept_at_rim();
    return n;
}

bool NlSolidProblem::renew_contact_pairing(const Vec &q_total)
{
    if (!m_.has_contact) return false;
    expand_total(q_total, u_scratch_);
    bool changed = false;
    for (auto &c : contributors_) changed |= c->renew_pairing(u_scratch_);
    return changed;
}

ContactPassed NlSolidProblem::contact_passed(const Vec &q_total)
{
    ContactPassed out;
    if (contributors_.empty()) return out;
    expand_total(q_total, u_scratch_);
    for (auto &c : contributors_) c->passed_through(u_scratch_, out);
    return out;
}

void NlSolidProblem::contact_touching(std::vector<int> &n) const
{
    n.clear();
    for (const auto &c : contributors_) c->count_touching(n);
}

void NlSolidProblem::friction_pairs(std::vector<char> &p) const
{
    p.clear();
    for (const auto &c : contributors_) c->friction_pairs(p);
}

void NlSolidProblem::save_pairing(std::vector<PairingSave> &p) const
{
    p.assign(contributors_.size(), {});
    for (size_t i = 0; i < p.size(); i++) contributors_[i]->save_pairing(p[i]);
}

void NlSolidProblem::load_pairing(const std::vector<PairingSave> &p)
{
    for (size_t i = 0; i < p.size(); i++) contributors_[i]->load_pairing(p[i]);
}

void NlSolidProblem::reset_warm_contact_pairing()
{
    for (auto &c : contributors_) c->reset_warm_contact_pairing();
}

ContactSums NlSolidProblem::contact_sums() const
{
    ContactSums c;
    for (const auto &k : contributors_) k->contact_sums(c);
    return c;
}

void NlSolidProblem::plastic_sums(int &yielded, double &most, double &l2) const
{
    yielded = 0;
    most = l2 = 0.0;
    for (int e = 0; e < m_.n_elems; e++)
        for (int g = 0; g < 4; g++) {
            const double p = eq_plastic(e, g);
            if (!(p > 0.0)) continue;
            yielded++;
            most = std::max(most, p);
            l2 += p * p;
        }
    l2 = std::sqrt(l2);
}

bool NlSolidProblem::hold_contact_pairing(const Vec &q_total)
{
    if (contributors_.empty()) return false;
    expand_total(q_total, u_scratch_);
    bool held = false;
    for (auto &c : contributors_) held |= c->hold_pairing(u_scratch_);
    return held;
}

bool NlSolidProblem::coarse_pattern_changed() const
{
    if (!coarse_pat_ready_) return false;
    if (coarse_active_ver_ != active_ver_) return true; // *MODEL CHANGE switched elements on or off
    if (contributors_.empty()) return false;
    uint64_t ver = 0;
    for (const auto &c : contributors_) {
        ver = ver * 1315423911ULL + c->coarse_pattern_version() + 1ULL;
    }
    return ver != coarse_pat_ver_;
}

const std::vector<char> &NlSolidProblem::step_fixed() const { return tie_on_ ? tie_.fixed() : bc_fixed(); }

const std::vector<char> &NlSolidProblem::bc_fixed() const
{
    if (cur_step_ < (int)m_.step_data.size() && m_.step_data[cur_step_].has_step_bc)
        return m_.step_data[cur_step_].fixed;
    return m_.fixed;
}

// The value every fixed dof has at load_factor: held where only removed elements use it (it stays where the last step left
// it), by its amplitude, or a ramp from the end of the last step
auto NlSolidProblem::prescribed(double load_factor) const
{
    const Model::StepData *sd = (cur_step_ < (int)m_.step_data.size()) ? &m_.step_data[cur_step_] : nullptr;
    const Vec *ubc = (sd && !sd->u_bc.empty()) ? &sd->u_bc : nullptr;
    const std::vector<int> *uamp = (sd && !sd->u_bc_amp.empty()) ? &sd->u_bc_amp : nullptr;
    const double t_step = load_factor * ((sd && sd->t_end > 0.0) ? sd->t_end : 1.0);
    const double t0 = sd ? sd->t0 : 0.0;
    const std::vector<char> *hold = step_hold();
    return [=](size_t i) -> double {
        const double u0 = has_prev_step_ ? q_prev_step_end_[i] : 0.0;
        if (hold && (*hold)[i]) return u0;
        const double u1 = ubc ? (*ubc)[i] : 0.0;
        const int ai = uamp ? (*uamp)[i] : -1;
        return ai >= 0 ? u1 * m_.amplitudes[(size_t)ai].eval(t_step, t0) : u0 + load_factor * (u1 - u0);
    };
}

void NlSolidProblem::apply_dirichlet(double load_factor, Vec &q_total) const
{
    const auto &sfix = bc_fixed();
    const int n = m_.nq();
    const auto value = prescribed(load_factor);
    auto apply_bc = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++)
            if (sfix[(size_t)i]) q_total[(size_t)i] = value((size_t)i);
    };
    if (use_spin_ && n >= 8192) fsspin::prange(n, apply_bc);
    else apply_bc(0, n);
    if (tie_on_) tie_.expand<3>(q_total.data());
}

double NlSolidProblem::dirichlet_gap(double load_factor, const Vec &q_total, Vec &du_bc) const
{
    const auto &sfix = bc_fixed();
    const int n = m_.nq();
    du_bc.assign((size_t)n, 0.0);
    if (!has_prev_step_ && (cur_step_ >= (int)m_.step_data.size() || m_.step_data[cur_step_].u_bc.empty())) return 0.0;
    const auto value = prescribed(load_factor);
    auto gap_range = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) -> double {
        double lm = 0.0;
        for (std::ptrdiff_t i = lo; i < hi; i++) {
            if (!sfix[(size_t)i]) continue;
            const double gap = value((size_t)i) - q_total[(size_t)i];
            du_bc[(size_t)i] = gap;
            lm = std::max(lm, std::fabs(gap));
        }
        return lm;
    };
    if (use_spin_ && n >= 8192) {
        double lmax[64] = {0};
        auto g = [&](int t) {
            lmax[t] = gap_range((std::ptrdiff_t)n * t / nt_, (std::ptrdiff_t)n * (t + 1) / nt_);
        };
        fsspin::pfor(nt_, g);
        double gmax = 0.0;
        for (int t = 0; t < nt_; t++) gmax = std::max(gmax, lmax[t]);
        if (gmax > 0.0) complete_increment(q_total, du_bc);
        return gmax;
    }
    const double gmax = gap_range(0, n);
    if (gmax > 0.0) complete_increment(q_total, du_bc);
    return gmax;
}

bool NlSolidProblem::rest_is_symmetric() const
{
    if ((m_.has_plastic && cur_nlgeom_ && !cur_perturbation_) || rigid_moment_) return false;
    for (const auto &c : contributors_)
        if (!c->is_symmetric()) return false;
    return true;
}

bool NlSolidProblem::sym_loads_apply() const
{
    return sym_loads_ && cur_nlgeom_ && !cur_perturbation_ && !m_.has_hyperelastic && !m_.has_contact && !is_dynamic_step(cur_step_) &&
           rest_is_symmetric();
}

bool NlSolidProblem::tangent_is_symmetric() const
{
    if (sym_loads_apply()) return true;
    if (!rest_is_symmetric()) return false;
    if (cur_perturbation_) {
        const bool modes = cur_step_ < (int)m_.step_data.size() && (m_.step_data[cur_step_].is_frequency || m_.step_data[cur_step_].is_buckle); // made symmetric there
        if (cur_nlgeom_ && !modes && has_prev_step_ && !prev_face_loads_.empty()) return false;
    } else {
        if (cur_nlgeom_ && cur_step_ < (int)m_.step_data.size() && !m_.step_data[cur_step_].face_loads.empty())
            return false;
        if (cur_nlgeom_ && has_prev_step_ && !prev_face_loads_.empty())
            return false;
    }
    return true;
}

bool NlSolidProblem::supports_f32_tangent() const
{
#ifdef FS_NL_HAVE_SIMD
    if (!reduced_f32_ && (reduced() || !m_.pilot_eq.empty())) return false;
    if (exact_scalar_tangent()) return false; // the FP32 SVK kernels carry the total (F, S), not the eigenstrain tangent
    for (const auto &c : contributors_)
        if (!c->supports_f32_tangent()) return false;
    return true;
#else
    return false;
#endif
}

void NlSolidProblem::eval_face_loads_force(const Vec &u_nodes, const std::vector<Model::FaceLoad> &loads,
                                           double scale, bool follower, Vec &f_ext_nodes,
                                           bool use_amp, double t_step, double t0) const
{
    if (loads.empty() || (!use_amp && scale == 0.0)) return;
    const double *Xp = m_.X.data();
    const double *up = follower ? u_nodes.data() : nullptr;
    double *fp = f_ext_nodes.data();
    for (const auto &fl : loads) {
        if (!elem_on(fl.elem)) continue; // removed by *MODEL CHANGE
        const double sc = (use_amp && fl.amp >= 0) ? m_.amplitudes[(size_t)fl.amp].eval(t_step, t0) : scale;
        if (sc == 0.0) continue;
        const int *c = &m_.tets[10 * (size_t)fl.elem];
        const int *fn = FS_TET10_FACE[fl.face];
        double xf[18];
        int nds[6];
        for (int a = 0; a < 6; a++) {
            const int nd = c[fn[a]];
            nds[a] = nd;
            const double *x0 = Xp + 3 * (size_t)nd;
            if (up) {
                const double *u0 = up + 3 * (size_t)nd;
                xf[3 * a + 0] = x0[0] + u0[0]; xf[3 * a + 1] = x0[1] + u0[1]; xf[3 * a + 2] = x0[2] + u0[2];
            } else {
                xf[3 * a + 0] = x0[0]; xf[3 * a + 1] = x0[1]; xf[3 * a + 2] = x0[2];
            }
        }
        const double p = sc * fl.p;
        double fe[18] = {0};
        for (int gp = 0; gp < FACE_NGP; gp++) {
            const double *N = tri7_N_[gp], *dNx = tri7_dNx_[gp], *dNe = tri7_dNe_[gp];
            double gx0 = 0, gx1 = 0, gx2 = 0, ge0 = 0, ge1 = 0, ge2 = 0;
            for (int a = 0; a < 6; a++) {
                const double dx = dNx[a], de = dNe[a];
                gx0 += dx * xf[3 * a + 0]; gx1 += dx * xf[3 * a + 1]; gx2 += dx * xf[3 * a + 2];
                ge0 += de * xf[3 * a + 0]; ge1 += de * xf[3 * a + 1]; ge2 += de * xf[3 * a + 2];
            }
            const double n0 = gx1 * ge2 - gx2 * ge1;
            const double n1 = gx2 * ge0 - gx0 * ge2;
            const double n2 = gx0 * ge1 - gx1 * ge0;
            const double pw = p * tri7_w_[gp];
            for (int a = 0; a < 6; a++) {
                const double wna = pw * N[a];
                fe[3 * a + 0] += wna * n0; fe[3 * a + 1] += wna * n1; fe[3 * a + 2] += wna * n2;
            }
        }
        for (int a = 0; a < 6; a++) {
            double *dst = fp + 3 * (size_t)nds[a];
            dst[0] += fe[3 * a + 0]; dst[1] += fe[3 * a + 1]; dst[2] += fe[3 * a + 2];
        }
    }
}

// The symmetric part of the pressure's stiffness: the block of nodes a, b acts as v x du, so its transpose is that of b, a with
// -v. skew: takes the rest.
void NlSolidProblem::split_face_tan(std::vector<FaceTanEntry> &list, std::vector<FaceTanEntry> *skew)
{
    if (skew) *skew = list;
    for (size_t k = 0; k < list.size(); k++)
        for (int a = 0; a < 6; a++)
            for (int b = 0; b <= a; b++)
                for (int i = 0; i < 3; i++) {
                    float &p = list[k].v[6 * a + b][i], &q = list[k].v[6 * b + a][i];
                    const float h = 0.5f * (p - q), rest = 0.5f * (p + q);
                    p = h;
                    q = -h;
                    if (skew) (*skew)[k].v[6 * a + b][i] = (*skew)[k].v[6 * b + a][i] = rest;
                }
}

double NlSolidProblem::load_skew(const Vec &dq) const
{
    if (face_skew_.empty()) return 0.0;
    m_.expand(dq, du_nodes_);
    y_nodes_.assign(3 * (size_t)m_.n_nodes, 0.0);
    apply_face_tan(face_skew_, du_nodes_.data(), nullptr, y_nodes_.data());
    m_.restrict(y_nodes_, y_red_);
    const std::vector<char> &fixed = step_fixed();
    double s = 0.0;
    for (size_t i = 0; i < fixed.size(); i++) if (!fixed[i]) s += y_red_[i] * y_red_[i];
    return std::sqrt(s);
}

void NlSolidProblem::rebuild_face_tan_cache()
{
    face_tan_cache_.clear();
    face_edges_.edge.clear();
    face_skew_.clear();
    const Model::StepData *sd = (cur_step_ < (int)m_.step_data.size()) ? &m_.step_data[cur_step_] : nullptr;
    if (!cur_nlgeom_) return;
    const double t_step = cur_lambda_ * ((sd && sd->t_end > 0.0) ? sd->t_end : 1.0);
    const double t0 = sd ? sd->t0 : 0.0;
    const double lw = sd && sd->dynamic ? 1.0 : cur_lambda_; // see eval_residual
    auto append_loads = [&](const std::vector<Model::FaceLoad> &loads, double scale, bool use_amp) {
        if (loads.empty() || (!use_amp && scale == 0.0)) return;
        const size_t base = face_tan_cache_.size();
        face_tan_cache_.resize(base + loads.size());
        const double *Xp = m_.X.data(), *up = u_cur_nodes_.data();
        const int nf = (int)loads.size();
        auto build_range = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t idx = lo; idx < hi; idx++) {
                const auto &fl = loads[(size_t)idx];
                FaceTanEntry &ent = face_tan_cache_[base + (size_t)idx];
                if (!elem_on(fl.elem)) { ent = FaceTanEntry{}; continue; } // removed: a zero entry on node 0
                const int *c = &m_.tets[10 * (size_t)fl.elem];
                const int *fn = FS_TET10_FACE[fl.face];
                double xf[18];
                for (int a = 0; a < 6; a++) {
                    const int nd = c[fn[a]];
                    ent.nd[a] = nd;
                    const double *x0 = Xp + 3 * (size_t)nd, *u0 = up + 3 * (size_t)nd;
                    xf[3 * a + 0] = x0[0] + u0[0]; xf[3 * a + 1] = x0[1] + u0[1]; xf[3 * a + 2] = x0[2] + u0[2];
                }
                std::memset(ent.v, 0, sizeof(ent.v));
                double v[36][3] = {};
                const double sc = (use_amp && fl.amp >= 0) ? m_.amplitudes[(size_t)fl.amp].eval(t_step, t0) : scale;
                const double p = sc * fl.p;
                if (p == 0.0) continue;
                for (int gp = 0; gp < FACE_NGP; gp++) {
                    const double *N = tri7_N_[gp], *dNx = tri7_dNx_[gp], *dNe = tri7_dNe_[gp];
                    double gx0 = 0, gx1 = 0, gx2 = 0, ge0 = 0, ge1 = 0, ge2 = 0;
                    for (int a = 0; a < 6; a++) {
                        const double dx = dNx[a], de = dNe[a];
                        gx0 += dx * xf[3 * a + 0]; gx1 += dx * xf[3 * a + 1]; gx2 += dx * xf[3 * a + 2];
                        ge0 += de * xf[3 * a + 0]; ge1 += de * xf[3 * a + 1]; ge2 += de * xf[3 * a + 2];
                    }
                    const double mw = -p * tri7_w_[gp];
                    // v_{ab} = sum_gp (-p*w*N_a) * (dNe_b * gx - dNx_b * ge), so ye_a = sum_b (v_{ab} x du_b)
                    double wb[6][3];
                    for (int b = 0; b < 6; b++) {
                        const double dx = dNx[b], de = dNe[b];
                        wb[b][0] = de * gx0 - dx * ge0;
                        wb[b][1] = de * gx1 - dx * ge1;
                        wb[b][2] = de * gx2 - dx * ge2;
                    }
                    for (int a = 0; a < 6; a++) {
                        const double mna = mw * N[a];
                        for (int b = 0; b < 6; b++) {
                            double *dst = v[6 * a + b];
                            dst[0] += mna * wb[b][0];
                            dst[1] += mna * wb[b][1];
                            dst[2] += mna * wb[b][2];
                        }
                    }
                }
                for (int k = 0; k < 36; k++)
                    for (int i = 0; i < 3; i++) ent.v[k][i] = (float)v[k][i];
            }
        };
        if (use_spin_ && nf >= 128) fsspin::prange(nf, build_range);
        else build_range(0, nf);
    };
    if (cur_perturbation_) {
        if (has_prev_step_ && !prev_face_loads_.empty())
            append_loads(prev_face_loads_, 1.0, false);
        if (sd && (sd->is_frequency || sd->is_buckle)) split_face_tan(face_tan_cache_, nullptr); // modes need a symmetric stiffness
        if (sd && sd->is_buckle && !face_tan_cache_.empty()) { // as in the buckling step itself
            std::vector<Model::FaceLoad> on;
            for (const auto &fl : prev_face_loads_) if (elem_on(fl.elem)) on.push_back(fl);
            face_edges_ = FreeEdges(m_, std::move(on), u_cur_nodes_.data(), bc_fixed().data());
            if (face_edges_.unclear) {
                face_tan_cache_.clear();
                std::fprintf(stderr, "the edge of the faces under pressure has no clear direction: the pressure of the preload keeps its direction everywhere, as if it did not turn with the wall\n");
            }
        }
    } else {
        if (has_prev_step_ && lw < 1.0 && !prev_face_loads_.empty())
            append_loads(prev_face_loads_, 1.0 - lw, false);
        if (sd && !sd->face_loads.empty())
            append_loads(sd->face_loads, lw, true);
        if (sym_loads_apply()) split_face_tan(face_tan_cache_, &face_skew_);
    }
}

void NlSolidProblem::apply_face_tan(const std::vector<FaceTanEntry> &list, const double *dup, const char *pf, double *yp) const
{
    for (const auto &ent : list) {
        double duf[18];
        for (int b = 0; b < 6; b++) {
            const int b3 = 3 * ent.nd[b];
            if (pf) {
                duf[3 * b + 0] = pf[b3 + 0] ? 0.0 : dup[b3 + 0];
                duf[3 * b + 1] = pf[b3 + 1] ? 0.0 : dup[b3 + 1];
                duf[3 * b + 2] = pf[b3 + 2] ? 0.0 : dup[b3 + 2];
            } else {
                duf[3 * b + 0] = dup[b3 + 0];
                duf[3 * b + 1] = dup[b3 + 1];
                duf[3 * b + 2] = dup[b3 + 2];
            }
        }
        for (int a = 0; a < 6; a++) {
            double y0 = 0.0, y1 = 0.0, y2 = 0.0;
            const float (*va)[3] = &ent.v[6 * a];
            for (int b = 0; b < 6; b++) {
                const float *v = va[b];
                const double u0 = duf[3 * b + 0], u1 = duf[3 * b + 1], u2 = duf[3 * b + 2];
                y0 += v[1] * u2 - v[2] * u1;
                y1 += v[2] * u0 - v[0] * u2;
                y2 += v[0] * u1 - v[1] * u0;
            }
            const int a3 = 3 * ent.nd[a];
            if (pf) {
                if (!pf[a3 + 0]) yp[a3 + 0] += y0;
                if (!pf[a3 + 1]) yp[a3 + 1] += y1;
                if (!pf[a3 + 2]) yp[a3 + 2] += y2;
            } else {
                yp[a3 + 0] += y0; yp[a3 + 1] += y1; yp[a3 + 2] += y2;
            }
        }
    }
}

void NlSolidProblem::eval_grav_loads_force(const std::vector<Model::GravLoad> &loads, double scale, Vec &f_ext_nodes) const
{
    if (loads.empty() || scale == 0.0) return;
    // Every thread adds to its own nodes only, in the order of the loads: the same sums with any number of threads
    auto part = [&](int t) {
        const int lo = nlo_[(size_t)t], hi = nlo_[(size_t)t + 1];
        for (const auto &gl : loads) {
            if (elem_owner_[(size_t)gl.elem] > t || !elem_on(gl.elem)) continue; // the owner is the first thread with a node of the element
            const int *c = &m_.tets[10 * (size_t)gl.elem];
            bool mine = false;
            for (int a = 0; a < 10; a++) mine |= c[a] >= lo && c[a] < hi;
            if (!mine) continue;
            const double *wd = &m_.wdet[4 * (size_t)gl.elem];
            if (gl.rot >= 0) { // CENTRIF: outward from the axis, in proportion to the distance
                const auto &ax = m_.rot_axes[(size_t)gl.rot];
                for (int g = 0; g < 4; g++) {
                    const double *Ng = N4_ + 10 * g;
                    double r[3] = {-ax.org[0], -ax.org[1], -ax.org[2]};
                    for (int a = 0; a < 10; a++)
                        for (int i = 0; i < 3; i++) r[i] += Ng[a] * m_.X[3 * (size_t)c[a] + (size_t)i];
                    const double along = r[0] * ax.dir[0] + r[1] * ax.dir[1] + r[2] * ax.dir[2], wb = scale * gl.b[0] * wd[g];
                    for (int i = 0; i < 3; i++) r[i] -= along * ax.dir[i];
                    for (int a = 0; a < 10; a++)
                        if (c[a] >= lo && c[a] < hi)
                            for (int i = 0; i < 3; i++) f_ext_nodes[3 * (size_t)c[a] + (size_t)i] += wb * Ng[a] * r[i];
                }
                continue;
            }
            const double b0 = scale * gl.b[0], b1 = scale * gl.b[1], b2 = scale * gl.b[2];
            double wsum[10] = {0};
            for (int g = 0; g < 4; g++) {
                const double wg = wd[g];
                const double *Ng = N4_ + 10 * g;
                for (int a = 0; a < 10; a++) wsum[a] += wg * Ng[a];
            }
            for (int a = 0; a < 10; a++) {
                const int nd = c[a];
                if (nd < lo || nd >= hi) continue;
                f_ext_nodes[3 * (size_t)nd + 0] += wsum[a] * b0;
                f_ext_nodes[3 * (size_t)nd + 1] += wsum[a] * b1;
                f_ext_nodes[3 * (size_t)nd + 2] += wsum[a] * b2;
            }
        }
    };
#pragma omp parallel for schedule(static, 1) num_threads(nt_)
    for (int t = 0; t < nt_; t++) part(t);
}

bool NlSolidProblem::eval_residual(const Vec &q_total, double load_factor, Vec &f_int, Vec &f_ext)
{
    const int nq_ = m_.nq();
    const int E = m_.n_elems;
    const bool direct_q = m_.slaves.empty() && m_.nq_nodes == m_.n_nodes && !m_.has_transform;
    const double *up = nullptr;
    if (direct_q) {
        up = q_total.data();
    } else {
        m_.expand(q_total, u_scratch_);
        if (!rigid_.empty()) {
            rigid_pose(u_scratch_, rigid_trial_);
            expand_pose(rigid_trial_, u_scratch_);
            set_levers(rigid_trial_);
        }
        up = u_scratch_.data();
    }

    // Fused 1-pass AVX2 4-wide FP64 residual: GP kinematics + constitutive law + compact st8/st8_sm/elem_avg (or state_trial_) + pushforward scatter!
    if (direct_q && contributors_.empty()) f_int.resize((size_t)nq_);
    else f_int_nodes_.resize(3 * (size_t)m_.n_nodes);
    double *fin = (direct_q && contributors_.empty()) ? f_int.data() : f_int_nodes_.data();
    long long bad = 0;
    ensure_simd_layout();
    if (!sf_pending_.empty() && !cur_perturbation_) capture_birth_offsets(load_factor);
    // Eigenstrain models keep the scalar per-Gauss-point path only without compact state; compact runs them on the
    // SIMD layout below (FP64 eigen_svk_stress per element, FP32 tangent pack).
    const bool eig_scalar = has_eig_ && !compact_state_;
    // Non-compact NLGEOM eigenstrain: per-Gauss-point tangent F scale of the state written below (tan_gp).
    const bool nc_fs = eig_scalar && cur_nlgeom_ && !m_.has_plastic;
    if (nc_fs) {
        if (nc_tan_fs_.size() != 4 * (size_t)E) nc_tan_fs_.assign(4 * (size_t)E, 1.0);
    } else if (!nc_tan_fs_.empty()) {
        nc_tan_fs_.clear();
    }
    Vec kept; // forces of the contributors, called already before the card failed: only the elements are missing
    kept.swap(lost_f_);
    const bool on_card = kept.empty() && dev_ && device_residual(up);
    if (!on_card) own_history();
    if (on_card) {
        st8_from_res_ = false;
        if (!contributors_.empty()) { // they go first
            auto none = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::fill(fin + 3 * lo, fin + 3 * hi, 0.0); };
            fsspin::prange(m_.n_nodes, none);
        }
    } else if (m_.has_plastic || eig_scalar) {
        auto eval_gp_range = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) -> double {
            long long lbad = 0;
            for (std::ptrdiff_t e = lo; e < hi; e++) {
                if (!elem_on((int)e)) continue; // removed by *MODEL CHANGE: state stays frozen
                const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
                const auto &mp = m_.materials[(size_t)mi];
                double Hg[4][9];
                nl_elem_gp_H(m_, up, (int)e, elem_is_curv_[(size_t)e] != 0, Hg);
                for (int g = 0; g < 4; g++) {
                    double *H = Hg[g];
                    const size_t gid = 4 * (size_t)e + g;
                    const GpState &st_c = state_committed_[gid];
                    GpState &st = state_trial_[gid];
                    if (cur_nlgeom_ || mp.is_hyperelastic) {
                        for (int k = 0; k < 9; k++) st.F[k] = H[k];
                        st.F[0] += 1.0; st.F[4] += 1.0; st.F[8] += 1.0;
                        st.J = det3(st.F);
                        if (!(st.J > 1e-12) || !std::isfinite(st.J)) { lbad++; break; }
                    } else {
                        st.F[0] = 1.0; st.F[1] = 0.0; st.F[2] = 0.0;
                        st.F[3] = 0.0; st.F[4] = 1.0; st.F[5] = 0.0;
                        st.F[6] = 0.0; st.F[7] = 0.0; st.F[8] = 1.0;
                        st.J = 1.0;
                    }
                    double e0[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    bool with_e0 = false;
                    if (has_eig_ && !mp.is_hyperelastic) {
                        gp_eigenstrain(gid, load_factor, mp, e0);
                        with_e0 = e0[0] != 0.0 || e0[1] != 0.0 || e0[2] != 0.0 || e0[3] != 0.0 || e0[4] != 0.0 || e0[5] != 0.0;
                    }
                    if (nc_fs) nc_tan_fs_[gid] = (with_e0 && !mp.is_hyperelastic && !mp.has_plastic) ? eig_tan_f_scale(e0) : 1.0;
                    if (with_e0 && !cur_nlgeom_) {
                        // Small strain: the stress laws see only sym(H), so remove e0 from it.
                        H[0] -= e0[0]; H[4] -= e0[1]; H[8] -= e0[2];
                        H[1] -= e0[3]; H[3] -= e0[3];
                        H[5] -= e0[4]; H[7] -= e0[4];
                        H[2] -= e0[5]; H[6] -= e0[5];
                    }
                    const bool sf_e = sf_on((int)e);
                    const double *s0 = sf_e ? &sf_s0_[24 * (size_t)e + 6 * (size_t)g] : nullptr;
                    EigSvkGpCache *ec = eig_svk_.empty() ? nullptr : &eig_svk_[gid];
                    if (ec) ec->active = false;
                    if (mp.has_plastic) {
                        const double *Am = nullptr;
                        double A[9];
                        const double *D0 = nullptr;
                        if (!cur_nlgeom_ && sf_e) {
                            const double *ep0 = &sf_eps0_[6 * gid];
                            H[0] -= ep0[0]; H[4] -= ep0[1]; H[8] -= ep0[2];
                            H[1] -= ep0[3]; H[3] -= ep0[3];
                            H[5] -= ep0[4]; H[7] -= ep0[4];
                            H[2] -= ep0[5]; H[6] -= ep0[5];
                        } else if (cur_nlgeom_ && (with_e0 || sf_e)) {
                            // A = Fth^-1 (Fth = I + e0 symmetric); a point born strain-free also takes off D0
                            const double a00 = 1.0 + e0[0], a11 = 1.0 + e0[1], a22 = 1.0 + e0[2];
                            const double a01 = e0[3], a12 = e0[4], a02 = e0[5];
                            const double c00 = a11 * a22 - a12 * a12, c01 = a02 * a12 - a01 * a22, c02 = a01 * a12 - a02 * a11;
                            const double jt = a00 * c00 + a01 * c01 + a02 * c02;
                            if (!(jt > 1e-12) || !std::isfinite(jt)) { lbad++; break; }
                            const double ij = 1.0 / jt;
                            const double Ti[9] = {c00 * ij, c01 * ij, c02 * ij,
                                                  c01 * ij, (a00 * a22 - a02 * a02) * ij, (a01 * a02 - a00 * a12) * ij,
                                                  c02 * ij, (a01 * a02 - a00 * a12) * ij, (a00 * a11 - a01 * a01) * ij};
                            for (int k = 0; k < 9; k++) A[k] = Ti[k];
                            if (sf_e) D0 = &sf_D0_[6 * gid];
                            Am = A;
                        }
                        if (!eval_plastic_stress(mp, cur_nlgeom_, H, st_c, st, plastic_cache_[gid], Am, D0)) { lbad++; break; }
                    } else if ((with_e0 || s0) && cur_nlgeom_) {
                        if (!eigen_svk_stress(mp, st.F, e0, s0, st.S, nullptr, ec)) { lbad++; break; }
                    } else if (mp.is_hyperelastic) {
                        NhGpCache &nhc = nh_cache_[gid];
                        nh_prepare_gp(mp, st.F, st.J, nhc);
                        st.S[0] = nhc.c_iso + nhc.k3 * nhc.Ci[0];
                        st.S[1] = nhc.c_iso + nhc.k3 * nhc.Ci[1];
                        st.S[2] = nhc.c_iso + nhc.k3 * nhc.Ci[2];
                        st.S[3] = nhc.k3 * nhc.Ci[3];
                        st.S[4] = nhc.k3 * nhc.Ci[4];
                        st.S[5] = nhc.k3 * nhc.Ci[5];
                    } else {
                        eval_constitutive_stress(mp, cur_nlgeom_, H, st.F, st.J, st.S);
                        if (s0) for (int k = 0; k < 6; k++) st.S[k] -= s0[k]; // small-strain step after the birth
                    }
                }
            }
            return (double)lbad;
        };
        // Lean models evaluate each element right where its forces are added up.
        std::vector<long long> lean_bad(lean_ ? (size_t)nt_ : 0, 0);
        if (!lean_) {
            bad = use_spin_ ? (long long)fsspin::preduce_sum(E, eval_gp_range) : (long long)eval_gp_range(0, E);
            if (bad > 0) { nh_cache_valid_ = false; st8_from_res_ = false; return false; }
        }
        nh_cache_valid_ = m_.has_hyperelastic && !lean_;

        auto scatter_fint = [&](int t) {
            const int lo = nlo_[(size_t)t], hi = nlo_[(size_t)t + 1];
            std::memset(fin + 3 * (size_t)lo, 0, 3 * (size_t)(hi - lo) * sizeof(double));
            ElemGp loc;
            long long my_bad = 0;
            auto do_elem = [&](int e, bool boundary) {
                if (lean_ && !lean_elem(e, up, hist_.data(), loc)) { my_bad++; return; }
                const GpState *est = lean_ ? loc.st : &state_trial_[4 * (size_t)e];
                const int *c = &m_.tets[10 * (size_t)e];
                double fe[30];
                nl_elem_fint(m_, e, elem_is_curv_[(size_t)e] != 0, est, fe);
                for (int a = 0; a < 10; a++) {
                    if (!boundary || (c[a] >= lo && c[a] < hi)) {
                        double *dst = fin + 3 * (size_t)c[a];
                        dst[0] += fe[3 * a + 0]; dst[1] += fe[3 * a + 1]; dst[2] += fe[3 * a + 2];
                    }
                }
            };
            auto do_list = [&](const std::vector<int> &list, bool boundary) {
#ifdef FS_NL_HAVE_SIMD
                if (lean_ && !cur_nlgeom_) {
                    int el[4], n = 0;
                    for (int e : list) {
                        if (elem_is_curv_[(size_t)e] || m_.materials[m_.single_material ? 0 : (size_t)m_.elem_mat[(size_t)e]].is_hyperelastic) {
                            do_elem(e, boundary);
                            continue;
                        }
                        el[n++] = e;
                        if (n < 4) continue;
                        n = 0;
                        LeanSmall4 o;
                        if (!nl_lean_small4(m_, el, up, path_start(), hist_.data(), cur_perturbation_, tan_load_, o)) { my_bad++; continue; }
                        j2_v4 fe[30];
                        nl_small_force4(o, fe);
                        for (int a = 0; a < 10; a++)
                            for (int l = 0; l < 4; l++) {
                                const int nd = m_.tets[10 * (size_t)el[l] + (size_t)a];
                                if (boundary && (nd < lo || nd >= hi)) continue;
                                for (int i = 0; i < 3; i++) fin[3 * (size_t)nd + i] += fe[3 * a + i][l];
                            }
                    }
                    for (int l = 0; l < n; l++) do_elem(el[l], boundary);
                    return;
                }
#endif
                for (int e : list) do_elem(e, boundary);
            };
            do_list(el_in_[(size_t)t], false);
            do_list(el_bd_[(size_t)t], true);
            if (lean_) lean_bad[(size_t)t] = my_bad;
        };
        if (use_spin_) fsspin::pfor(nt_, scatter_fint);
        else {
#pragma omp parallel num_threads(nt_)
            scatter_fint(omp_get_thread_num());
        }
        if (lean_) {
            for (const long long b : lean_bad) bad += b;
            if (bad > 0) { st8_from_res_ = false; return false; }
            auto keep_u = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::copy(up + 3 * lo, up + 3 * hi, u_state_.data() + 3 * lo); };
            fsspin::prange(m_.n_nodes, keep_u);
            state_new_ = true;
            tan_load_ = false;
        }
    } else
#ifdef FS_NL_HAVE_SIMD
    {
    std::vector<long long> bad_t((size_t)nt_, 0);
    const bool compact = compact_state_;
    if (compact) st8_is_tangent_ = false; // packed below for q_total
    // The packed state is that of the next tangent, should Newton accept this q
    const int mip_mode = mip() ? mip_next_ : 0;
    const double *mip_ref = mip_mode == 2 ? u_com_.data() : u_cur_nodes_.data();
    float *avg_svk = (compact && !elem_avg_svk_.empty()) ? elem_avg_svk_.data() : nullptr;
    float *avg_nh = (compact && !elem_avg_nh_.empty()) ? elem_avg_nh_.data() : nullptr;
    const int *eown = elem_owner_.data();
    const bool eig_compact = has_eig_ && compact; // only SVK groups
    auto fused_res_t = [&](int t) {
        ThreadSlice &sl = slices_[t];
        const int lo3 = 3 * sl.lo, hi3 = 3 * sl.hi;
        std::memset(fin + (size_t)lo3, 0, (size_t)(hi3 - lo3) * sizeof(double));
        long long lbad = 0;
        for (int gid = 0; gid < 12 && lbad == 0; gid++) {
            SimdGroup &gr = sl.groups[gid];
            if (gr.nb4 == 0 || gr.is_pl) continue;

            for (int b = 0; b < gr.nb4; b++) {
                Block4 g4;
                load_block4(gr, b, g4);
                const int *cb = g4.conn;
                const int nl = (b + 1 < gr.nb4) ? 4 : (gr.n_el - 4 * b);
                if (eig_compact && !gr.is_nh) {
                    // FP64 Gauss-point law of the scalar path (F = Fe Fth, eigen_svk_stress; small strain
                    // C:(sym H - e0) - s0), 4 elements wide in one pass: H, the diagonal-Fth / small-strain law and the
                    // internal force per lane in the scalar path's operation order (geometry of the Block4), so the
                    // residual matches the per-element scalar evaluation to round-off. A shear eigenstrain under
                    // NLGEOM takes the scalar eigen_svk_stress for that lane. FP32 tangent pack as before.
                    const double GB4 = 4.0 * 0.1381966011250105;
                    const double CB4 = GB4 - 1.0;
                    const double S4 = 4.0 * (0.5854101966249685 - 0.1381966011250105);
                    auto bc = [](double x) { return fs_v4{x, x, x, x}; };
                    auto lane = [](fs_v4 &v, int l) -> double & { return reinterpret_cast<double *>(&v)[l]; };
                    const fs_v4 vGB4 = bc(GB4), vCB4 = bc(CB4), vS4 = bc(S4), one = bc(1.0), half = bc(0.5), two = bc(2.0);
                    int el[4];
                    const Model::MatProps *mpl[4];
                    for (int l = 0; l < 4; l++) {
                        el[l] = gr.elems[(size_t)(4 * b + std::min(l, nl - 1))];
                        const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)el[l]];
                        mpl[l] = &m_.materials[(size_t)mi];
                    }
                    fs_v4 ue[30];
                    {
                        const int *c0 = &m_.tets[10 * (size_t)el[0]], *c1 = &m_.tets[10 * (size_t)el[1]];
                        const int *c2 = &m_.tets[10 * (size_t)el[2]], *c3 = &m_.tets[10 * (size_t)el[3]];
                        for (int a = 0; a < 10; a++) {
                            const double *u0 = up + 3 * (size_t)c0[a], *u1 = up + 3 * (size_t)c1[a];
                            const double *u2 = up + 3 * (size_t)c2[a], *u3 = up + 3 * (size_t)c3[a];
                            for (int i = 0; i < 3; i++) ue[3 * a + i] = fs_v4{u0[i], u1[i], u2[i], u3[i]};
                        }
                    }
                    fs_v4 rb[9];
                    for (int i = 0; i < 3; i++) {
                        const fs_v4 b0 = vCB4 * ue[0 + i] + vGB4 * (ue[12 + i] + ue[18 + i] + ue[21 + i]);
                        rb[3 * i + 0] = (vCB4 * ue[3 + i] + vGB4 * (ue[12 + i] + ue[15 + i] + ue[24 + i])) - b0;
                        rb[3 * i + 1] = (vCB4 * ue[6 + i] + vGB4 * (ue[15 + i] + ue[18 + i] + ue[27 + i])) - b0;
                        rb[3 * i + 2] = (vCB4 * ue[9 + i] + vGB4 * (ue[21 + i] + ue[24 + i] + ue[27 + i])) - b0;
                    }
                    const fs_v4 lamv = {mpl[0]->lam, mpl[1]->lam, mpl[2]->lam, mpl[3]->lam};
                    const fs_v4 muv = {mpl[0]->mu, mpl[1]->mu, mpl[2]->mu, mpl[3]->mu};
                    const fs_v4 mu2 = two * muv;
                    const double *s0l[4] = {nullptr, nullptr, nullptr, nullptr};
                    for (int l = 0; l < nl; l++) s0l[l] = sf_on(el[l]) ? &sf_s0_[24 * (size_t)el[l]] : nullptr;
                    fs_v4 fe[30], ps[9];
                    for (int k = 0; k < 9; k++) ps[k] = bc(0.0);
                    fs_v4 F_out[4][9], S_out[4][6];
                    for (int g = 0; g < 4 && lbad == 0; g++) {
                        // Per-lane eigenstrain e0 and birth offset s0 of this Gauss point (zero on padded lanes).
                        double e0l[4][6];
                        bool shear[4] = {false, false, false, false}, plain[4] = {true, true, true, true};
                        fs_v4 e0v[6], s0v[6];
                        for (int k = 0; k < 6; k++) { e0v[k] = bc(0.0); s0v[k] = bc(0.0); }
                        for (int l = 0; l < nl; l++) {
                            gp_eigenstrain(4 * (size_t)el[l] + g, load_factor, *mpl[l], e0l[l]);
                            const bool we0 = e0l[l][0] != 0.0 || e0l[l][1] != 0.0 || e0l[l][2] != 0.0 ||
                                             e0l[l][3] != 0.0 || e0l[l][4] != 0.0 || e0l[l][5] != 0.0;
                            shear[l] = e0l[l][3] != 0.0 || e0l[l][4] != 0.0 || e0l[l][5] != 0.0;
                            plain[l] = !we0 && !s0l[l];
                            for (int k = 0; k < 6; k++) {
                                lane(e0v[k], l) = e0l[l][k];
                                if (s0l[l]) lane(s0v[k], l) = s0l[l][6 * g + k];
                            }
                        }
                        // Packed FP64 geometry of the 4 lanes (as the plain SVK residual kernels read
                        // it): affine groups hold one jinv / wdet per element, curved groups one per Gauss point;
                        // padded lanes have wd = 0.
                        const fs_v4 *ji = g4.ji + (gr.is_curv ? 9 * g : 0);
                        const fs_v4 wv = g4.wd[gr.is_curv ? g : 0];
                        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21;
                        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24;
                        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27;
                        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9;
                        fs_v4 H[9];
                        for (int i = 0; i < 3; i++) {
                            const fs_v4 r0 = rb[3 * i + 0] + vS4 * (ue[ib + i] - ue[ia + i]);
                            const fs_v4 r1 = rb[3 * i + 1] + vS4 * (ue[ic + i] - ue[ia + i]);
                            const fs_v4 r2 = rb[3 * i + 2] + vS4 * (ue[id + i] - ue[ia + i]);
                            H[3 * i + 0] = r0 * ji[0] + r1 * ji[3] + r2 * ji[6];
                            H[3 * i + 1] = r0 * ji[1] + r1 * ji[4] + r2 * ji[7];
                            H[3 * i + 2] = r0 * ji[2] + r1 * ji[5] + r2 * ji[8];
                        }
                        fs_v4 F[9], S[6];
                        if (!cur_nlgeom_) {
                            for (int k = 0; k < 9; k++) F[k] = (k == 0 || k == 4 || k == 8) ? one : bc(0.0);
                            H[0] -= e0v[0]; H[4] -= e0v[1]; H[8] -= e0v[2];
                            H[1] -= e0v[3]; H[3] -= e0v[3];
                            H[5] -= e0v[4]; H[7] -= e0v[4];
                            H[2] -= e0v[5]; H[6] -= e0v[5];
                            const fs_v4 tr = lamv * (H[0] + H[4] + H[8]);
                            S[0] = tr + mu2 * H[0];
                            S[1] = tr + mu2 * H[4];
                            S[2] = tr + mu2 * H[8];
                            S[3] = muv * (H[1] + H[3]);
                            S[4] = muv * (H[5] + H[7]);
                            S[5] = muv * (H[2] + H[6]);
                            for (int k = 0; k < 6; k++) S[k] -= s0v[k];
                        } else {
                            for (int k = 0; k < 9; k++) F[k] = H[k];
                            F[0] += one; F[4] += one; F[8] += one;
                            fs_v4 J = F[0] * (F[4] * F[8] - F[5] * F[7]) - F[1] * (F[3] * F[8] - F[5] * F[6]) +
                                            F[2] * (F[3] * F[7] - F[4] * F[6]);
                            for (int l = 0; l < nl; l++) {
                                const double jl = lane(J, l);
                                if (!(jl > 1e-12) || !std::isfinite(jl)) lbad++;
                            }
                            if (lbad) break;
                            // Diagonal Fth law on every lane (plain lanes: a = 1, i = 1, He = H exactly).
                            const fs_v4 a0 = one + e0v[0], a1 = one + e0v[1], a2 = one + e0v[2];
                            fs_v4 jt = a0 * a1 * a2;
                            for (int l = 0; l < nl; l++) {
                                if (shear[l]) continue;
                                const double jtl = lane(jt, l);
                                if (!(jtl > 1e-12) || !std::isfinite(jtl)) lbad++;
                            }
                            if (lbad) break;
                            const fs_v4 i0 = one / a0, i1 = one / a1, i2 = one / a2;
                            fs_v4 He[9];
                            for (int i = 0; i < 3; i++) {
                                He[3 * i + 0] = F[3 * i + 0] * i0;
                                He[3 * i + 1] = F[3 * i + 1] * i1;
                                He[3 * i + 2] = F[3 * i + 2] * i2;
                            }
                            He[0] -= one; He[4] -= one; He[8] -= one;
                            for (int l = 0; l < nl; l++)
                                if (plain[l]) for (int k = 0; k < 9; k++) lane(He[k], l) = lane(H[k], l);
                            const fs_v4 E0 = He[0] + half * (He[0] * He[0] + He[3] * He[3] + He[6] * He[6]);
                            const fs_v4 E1 = He[4] + half * (He[1] * He[1] + He[4] * He[4] + He[7] * He[7]);
                            const fs_v4 E2 = He[8] + half * (He[2] * He[2] + He[5] * He[5] + He[8] * He[8]);
                            const fs_v4 E3 = half * (He[1] + He[3] + He[0] * He[1] + He[3] * He[4] + He[6] * He[7]);
                            const fs_v4 E4 = half * (He[5] + He[7] + He[1] * He[2] + He[4] * He[5] + He[7] * He[8]);
                            const fs_v4 E5 = half * (He[2] + He[6] + He[0] * He[2] + He[3] * He[5] + He[6] * He[8]);
                            const fs_v4 tr = lamv * (E0 + E1 + E2);
                            fs_v4 Se[6];
                            Se[0] = tr + mu2 * E0;
                            Se[1] = tr + mu2 * E1;
                            Se[2] = tr + mu2 * E2;
                            Se[3] = mu2 * E3;
                            Se[4] = mu2 * E4;
                            Se[5] = mu2 * E5;
                            for (int k = 0; k < 6; k++) Se[k] -= s0v[k];
                            S[0] = jt * i0 * i0 * Se[0];
                            S[1] = jt * i1 * i1 * Se[1];
                            S[2] = jt * i2 * i2 * Se[2];
                            S[3] = jt * i0 * i1 * Se[3];
                            S[4] = jt * i1 * i2 * Se[4];
                            S[5] = jt * i0 * i2 * Se[5];
                            for (int l = 0; l < nl; l++) {
                                if (!shear[l]) continue;
                                double Fl[9], Sl[6];
                                for (int k = 0; k < 9; k++) Fl[k] = lane(F[k], l);
                                if (!eigen_svk_stress(*mpl[l], Fl, e0l[l], s0l[l] ? s0l[l] + 6 * g : nullptr, Sl)) {
                                    lbad++;
                                    break;
                                }
                                for (int k = 0; k < 6; k++) lane(S[k], l) = Sl[k];
                            }
                            if (lbad) break;
                        }
                        for (int k = 0; k < 9; k++) F_out[g][k] = F[k];
                        for (int k = 0; k < 6; k++) S_out[g][k] = S[k];
                        if (cur_nlgeom_) {
                            // Tangent F only (eig_tan_f_scale): fe below uses the unscaled F; S_out is kept.
                            fs_v4 fsc = one;
                            bool any = false;
                            for (int l = 0; l < nl; l++) {
                                if (plain[l]) continue;
                                const double *el0 = e0l[l];
                                const double a0 = 1.0 + el0[0];
                                const double c = (!shear[l] && el0[1] == el0[0] && el0[2] == el0[0])
                                                     ? ((a0 > 1e-12) ? 1.0 / std::sqrt(a0) : 1.0)
                                                     : eig_tan_f_scale(el0);
                                lane(fsc, l) = c;
                                any = any || c != 1.0;
                            }
                            if (any) for (int k = 0; k < 9; k++) F_out[g][k] = F[k] * fsc;
                        }
                        // Internal force: P = F S w, the scalar nl_elem_fint math per lane.
                        for (int i = 0; i < 3; i++) {
                            const fs_v4 f0 = F[3 * i + 0], f1 = F[3 * i + 1], f2 = F[3 * i + 2];
                            const fs_v4 P0 = (f0 * S[0] + f1 * S[3] + f2 * S[5]) * wv;
                            const fs_v4 P1 = (f0 * S[3] + f1 * S[1] + f2 * S[4]) * wv;
                            const fs_v4 P2 = (f0 * S[5] + f1 * S[4] + f2 * S[2]) * wv;
                            const fs_v4 q1 = P0 * ji[0] + P1 * ji[1] + P2 * ji[2];
                            const fs_v4 q2 = P0 * ji[3] + P1 * ji[4] + P2 * ji[5];
                            const fs_v4 q3 = P0 * ji[6] + P1 * ji[7] + P2 * ji[8];
                            const fs_v4 q0 = -(q1 + q2 + q3);
                            ps[3 * i + 0] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3;
                            const fs_v4 sq0 = vS4 * q0, sq1 = vS4 * q1, sq2 = vS4 * q2, sq3 = vS4 * q3;
                            if (g == 0) { fe[0 + i] = sq0; fe[12 + i] = sq1; fe[18 + i] = sq2; fe[21 + i] = sq3; }
                            else if (g == 1) { fe[12 + i] += sq0; fe[3 + i] = sq1; fe[15 + i] = sq2; fe[24 + i] = sq3; }
                            else if (g == 2) { fe[18 + i] += sq0; fe[15 + i] += sq1; fe[6 + i] = sq2; fe[27 + i] = sq3; }
                            else { fe[21 + i] += sq0; fe[24 + i] += sq1; fe[27 + i] += sq2; fe[9 + i] = sq3; }
                        }
                    }
                    if (lbad) break;
                    for (int i = 0; i < 3; i++) {
                        const fs_v4 q1 = ps[3 * i + 0], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2];
                        const fs_v4 q0 = -(q1 + q2 + q3);
                        fe[0 + i] += vCB4 * q0; fe[3 + i] += vCB4 * q1; fe[6 + i] += vCB4 * q2; fe[9 + i] += vCB4 * q3;
                        const fs_v4 t01 = vGB4 * (q0 + q1), t12 = vGB4 * (q1 + q2), t20 = vGB4 * (q2 + q0);
                        fe[12 + i] += t01; fe[27 + i] -= t01;
                        fe[15 + i] += t12; fe[21 + i] -= t12;
                        fe[18 + i] += t20; fe[24 + i] -= t20;
                    }
                    for (int l = 0; l < nl; l++) {
                        for (int a = 0; a < 10; a++) {
                            const int n = cb[4 * a + l];
                            if (gr.is_bd && (n < lo3 || n >= hi3)) continue;
                            fin[n + 0] += lane(fe[3 * a + 0], l);
                            fin[n + 1] += lane(fe[3 * a + 1], l);
                            fin[n + 2] += lane(fe[3 * a + 2], l);
                        }
                    }
                    if (cur_nlgeom_)
                        nl_pack_svk_b4_to_f32(gr.is_curv, gr.is_bd, t, b, nl,
                                              gr.elems.data(), eown, g4.wd, F_out, S_out,
                                              gr.st8.data(), gr.st8_sm.data(), avg_svk);
                    continue;
                }
                fs_v4 ue[30], fe[30];
                for (int a = 0; a < 10; a++) {
                    const int n0 = cb[4 * a + 0], n1 = cb[4 * a + 1], n2 = cb[4 * a + 2], n3 = cb[4 * a + 3];
                    ue[3 * a + 0] = fs_v4{up[n0 + 0], up[n1 + 0], up[n2 + 0], up[n3 + 0]};
                    ue[3 * a + 1] = fs_v4{up[n0 + 1], up[n1 + 1], up[n2 + 1], up[n3 + 1]};
                    ue[3 * a + 2] = fs_v4{up[n0 + 2], up[n1 + 2], up[n2 + 2], up[n3 + 2]};
                }
                if (!gr.is_nh && !cur_nlgeom_) {
                    fs_v4 S_out[4][6];
                    if (!gr.is_curv) fs_nl_lin_res_b4_aff(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe, S_out);
                    else fs_nl_lin_res_b4_curv(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe, S_out);
                    if (!compact) {
                        for (int l = 0; l < nl; l++) {
                            const int e = gr.elems[(size_t)(4 * b + l)];
                            if (gr.is_bd && elem_owner_[(size_t)e] != t) continue;
                            for (int g = 0; g < 4; g++) {
                                GpState &st = state_trial_[4 * (size_t)e + g];
                                st.F[0] = 1.0; st.F[1] = 0.0; st.F[2] = 0.0;
                                st.F[3] = 0.0; st.F[4] = 1.0; st.F[5] = 0.0;
                                st.F[6] = 0.0; st.F[7] = 0.0; st.F[8] = 1.0;
                                st.J = 1.0;
                                for (int k = 0; k < 6; k++) st.S[k] = reinterpret_cast<const double *>(&S_out[g][k])[l];
                            }
                        }
                    }
                } else if (!gr.is_nh) {
                    fs_v4 F_out[4][9], S_out[4][6], J_out[4];
                    if (!gr.is_curv) fs_nl_svk_res_b4_aff(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe, F_out, S_out, J_out);
                    else fs_nl_svk_res_b4_curv(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe, F_out, S_out, J_out);
                    if (nl_inverted_v4(J_out, nl)) lbad++;
                    if (lbad) break;
                    if (compact) {
                        if (mip_mode) nl_mip_stress_b4(mip_mode, cb, mip_ref, g4.ji, gr.is_curv, g4.m1, g4.m2, F_out, S_out);
                        nl_pack_svk_b4_to_f32(gr.is_curv, gr.is_bd, t, b, nl,
                                              gr.elems.data(), eown, g4.wd, F_out, S_out,
                                              gr.st8.data(), gr.st8_sm.data(), avg_svk);
                    } else {
                        for (int l = 0; l < nl; l++) {
                            const int e = gr.elems[(size_t)(4 * b + l)];
                            if (gr.is_bd && elem_owner_[(size_t)e] != t) continue;
                            for (int g = 0; g < 4; g++) {
                                GpState &st = state_trial_[4 * (size_t)e + g];
                                for (int k = 0; k < 9; k++) st.F[k] = reinterpret_cast<const double *>(&F_out[g][k])[l];
                                for (int k = 0; k < 6; k++) st.S[k] = reinterpret_cast<const double *>(&S_out[g][k])[l];
                                st.J = reinterpret_cast<const double *>(&J_out[g])[l];
                            }
                        }
                    }
                } else {
                    fs_v4 F_out[4][9], S_out[4][6], J_out[4], Ci_out[4][6], c_iso_out[4], k1_out[4], k2_out[4], k3_out[4];
                    if (!gr.is_curv) fs_nl_nh_res_b4_aff(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe,
                                                         F_out, S_out, J_out, Ci_out, c_iso_out, k1_out, k2_out, k3_out);
                    else fs_nl_nh_res_b4_curv(g4.ji, g4.wd, &g4.m1, &g4.m2, ue, fe,
                                              F_out, S_out, J_out, Ci_out, c_iso_out, k1_out, k2_out, k3_out);
                    if (nl_inverted_v4(J_out, nl)) lbad++;
                    if (lbad) break;
                    if (compact) {
                        nl_pack_nh_b4_to_f32(gr.is_curv, gr.is_bd, t, b, nl,
                                             gr.elems.data(), eown, g4.ji, g4.wd,
                                             F_out, J_out, c_iso_out, k1_out, k2_out, k3_out,
                                             gr.st8.data(), gr.st8_sm.data(), avg_nh);
                    } else {
                        for (int l = 0; l < nl; l++) {
                            const int e = gr.elems[(size_t)(4 * b + l)];
                            if (gr.is_bd && elem_owner_[(size_t)e] != t) continue;
                            for (int g = 0; g < 4; g++) {
                                const size_t id = 4 * (size_t)e + g;
                                GpState &st = state_trial_[id];
                                for (int k = 0; k < 9; k++) st.F[k] = reinterpret_cast<const double *>(&F_out[g][k])[l];
                                for (int k = 0; k < 6; k++) st.S[k] = reinterpret_cast<const double *>(&S_out[g][k])[l];
                                st.J = reinterpret_cast<const double *>(&J_out[g])[l];
                                NhGpCache &nhc = nh_cache_[id];
                                for (int k = 0; k < 6; k++) nhc.Ci[k] = reinterpret_cast<const double *>(&Ci_out[g][k])[l];
                                nhc.c_iso = reinterpret_cast<const double *>(&c_iso_out[g])[l];
                                nhc.k1 = reinterpret_cast<const double *>(&k1_out[g])[l];
                                nhc.k2 = reinterpret_cast<const double *>(&k2_out[g])[l];
                                nhc.k3 = reinterpret_cast<const double *>(&k3_out[g])[l];
                            }
                        }
                    }
                }
                nl_scatter_v4(gr.is_bd, cb, nl, lo3, hi3, fe, fin);
            }
            if (compact && lbad == 0) nl_zero_odd_tail_f32(gr.is_nh, gr.nb4, gr.nb8, gr.st8.data(), gr.st8_sm.data());
        }
        bad_t[(size_t)t] = lbad;
    };
    if (use_spin_) fsspin::pfor(nt_, fused_res_t);
    else {
#pragma omp parallel num_threads(nt_)
        fused_res_t(omp_get_thread_num());
    }
    for (int t = 0; t < nt_; t++) bad += bad_t[(size_t)t];
    if (bad > 0) { nh_cache_valid_ = false; st8_from_res_ = false; return false; }
    if (compact) {
        st8_from_res_ = true;
        res_nlgeom_ = cur_nlgeom_;
        res_q_ptr_ = q_total.data();
        res_q_size_ = (int)q_total.size();
        fill_q_fp(q_total, res_q_fp_);
        res_lambda_ = load_factor;
        res_active_ver_ = active_ver_;
        res_step_ = cur_step_;
        res_tan_committed_ = false;
        if (has_eig_) {
            // The committed-state first tangent (update_tangent) needs the u of the residual a commit accepts.
            u_last_res_.resize(3 * (size_t)m_.n_nodes);
            std::memcpy(u_last_res_.data(), up, 3 * (size_t)m_.n_nodes * sizeof(double));
            last_res_lambda_ = load_factor;
            last_res_nlgeom_ = cur_nlgeom_;
        }
    } else {
        nh_cache_valid_ = m_.has_hyperelastic;
    }
    }
#endif

    enum { TAKEN, BAD, LOST };
    const auto take_card = [&]() { // the forces of the elements
        bool out = false;
        const bool come = dev_->forces(fin, !contributors_.empty(), out);
        if (!own_history() || !come) {
            if (!contributors_.empty()) lost_f_.swap(f_int_nodes_);
            return LOST;
        }
        if (out) { nh_cache_valid_ = false; return BAD; }
        if (lean_) {
            auto keep_u = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::copy(up + 3 * lo, up + 3 * hi, u_state_.data() + 3 * lo); };
            fsspin::prange(m_.n_nodes, keep_u);
            state_new_ = true;
            tan_load_ = false;
        }
        return TAKEN;
    };
    const Model::StepData *sd = (cur_step_ < (int)m_.step_data.size()) ? &m_.step_data[cur_step_] : nullptr;
    const double t_step = load_factor * ((sd && sd->t_end > 0.0) ? sd->t_end : 1.0);
    const double t0 = sd ? sd->t0 : 0.0;
    // A load without an amplitude grows over a static step from its value in the step before; in a *DYNAMIC step it acts
    // in full from the start.
    const double lw = sd && sd->dynamic ? 1.0 : load_factor;
    const bool has_faces = (sd && !sd->face_loads.empty()) || (has_prev_step_ && !prev_face_loads_.empty());
    const bool has_nodal_ext = (!contributors_.empty()) || has_faces || has_grav_cur_ || has_grav_prev_ || !grav_f_cur_amp_.empty();
    if (!kept.empty()) { // f_ext_nodes_ is that of the first call
        auto add = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = 3 * lo; i < 3 * hi; i++) fin[i] += kept[(size_t)i]; };
        fsspin::prange(m_.n_nodes, add);
        m_.restrict(f_int_nodes_, f_int);
        m_.restrict(f_ext_nodes_, f_ext);
    } else if (has_nodal_ext) {
        const Vec &u_ref = direct_q ? q_total : u_scratch_;
        const size_t n3 = 3 * (size_t)m_.n_nodes;
        const bool direct_fext = direct_q && contributors_.empty();
        if (direct_fext) f_ext.resize((size_t)nq_);
        else f_ext_nodes_.resize(n3);
        double *fep = direct_fext ? f_ext.data() : f_ext_nodes_.data();
        const double *g_prev = (has_grav_prev_ && lw < 1.0) ? grav_f_prev_.data() : nullptr;
        const double *g_cur = has_grav_cur_ ? grav_f_cur_.data() : nullptr;
        const double w_prev = 1.0 - lw, w_cur = lw;
        auto init_fext = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            if (g_cur && g_prev) {
                for (std::ptrdiff_t i = lo; i < hi; i++) fep[i] = w_prev * g_prev[i] + w_cur * g_cur[i];
            } else if (g_cur) {
                for (std::ptrdiff_t i = lo; i < hi; i++) fep[i] = w_cur * g_cur[i];
            } else if (g_prev) {
                for (std::ptrdiff_t i = lo; i < hi; i++) fep[i] = w_prev * g_prev[i];
            } else {
                std::memset(fep + lo, 0, (size_t)(hi - lo) * sizeof(double));
            }
        };
        if (use_spin_ && n3 >= 8192) fsspin::prange((long long)n3, init_fext);
        else init_fext(0, (std::ptrdiff_t)n3);

        for (const auto &kv : grav_f_cur_amp_) {
            const double av = m_.amplitudes[(size_t)kv.first].eval(t_step, t0);
            if (av == 0.0) continue;
            const double *gp = kv.second.data();
            auto add_ag = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t i = lo; i < hi; i++) fep[i] += av * gp[i];
            };
            if (use_spin_ && n3 >= 8192) fsspin::prange((long long)n3, add_ag);
            else add_ag(0, (std::ptrdiff_t)n3);
        }

        Vec &fext_target = direct_fext ? f_ext : f_ext_nodes_;
        if (has_prev_step_ && lw < 1.0 && !prev_face_loads_.empty())
            eval_face_loads_force(u_ref, prev_face_loads_, 1.0 - lw, cur_nlgeom_, fext_target, false, t_step, t0);
        if (sd && !sd->face_loads.empty())
            eval_face_loads_force(u_ref, sd->face_loads, lw, cur_nlgeom_, fext_target, true, t_step, t0);
        for (auto &c : contributors_) {
            if (!c->eval_force(u_ref, load_factor, f_int_nodes_, f_ext_nodes_)) return false;
        }
        if (const int got = on_card ? take_card() : TAKEN; got != TAKEN) return got == LOST && eval_residual(q_total, load_factor, f_int, f_ext);
        if (!(direct_q && contributors_.empty())) m_.restrict(f_int_nodes_, f_int);
        if (!direct_fext) m_.restrict(f_ext_nodes_, f_ext);
    } else {
        if (const int got = on_card ? take_card() : TAKEN; got != TAKEN) return got == LOST && eval_residual(q_total, load_factor, f_int, f_ext);
        if (!(direct_q && contributors_.empty())) m_.restrict(f_int_nodes_, f_int);
        f_ext.assign((size_t)nq_, 0.0);
    }

    if (!rigid_.empty()) {
        rigid_moment_tangent(f_int_nodes_, has_nodal_ext ? &f_ext_nodes_ : nullptr);
        if (!prev_slave_loads_.empty() || (sd && !sd->slave_loads.empty())) add_slave_loads(lw, t_step, t0, cur_nlgeom_ ? &rigid_trial_ : nullptr, f_ext);
    }
    const Vec *F_cur = (cur_step_ < (int)m_.F.size() && !m_.F[cur_step_].empty()) ? &m_.F[cur_step_] : nullptr;
    const auto &sfix = bc_fixed();
    const bool has_amp_cload = (sd && !sd->amp_cloads.empty());
    const double *F_prev = (has_prev_step_ && F_prev_ && !F_prev_->empty()) ? F_prev_->data() : nullptr;
    if (!has_amp_cload) {
        auto add_cload = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                const double f0 = F_prev ? F_prev[i] : 0.0;
                const double f1 = F_cur ? (*F_cur)[i] : 0.0;
                f_ext[i] += f0 + lw * (f1 - f0);
                if (sfix[i]) f_ext[i] = 0.0;
            }
        };
        if (use_spin_ && nq_ >= 8192) fsspin::prange(nq_, add_cload);
        else add_cload(0, nq_);
    } else {
        const size_t n_ac = sd->amp_cloads.size();
        std::vector<double> amp_vals(n_ac);
        std::vector<const double *> amp_ptrs(n_ac);
        for (size_t k = 0; k < n_ac; k++) {
            amp_vals[k] = m_.amplitudes[(size_t)sd->amp_cloads[k].first].eval(t_step, t0);
            amp_ptrs[k] = sd->amp_cloads[k].second.data();
        }
        const char *has_a = sd->cload_has_amp.data();
        auto add_cload_amp = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                if (sfix[i]) { f_ext[i] = 0.0; continue; }
                if (has_a[i]) {
                    double fa = F_cur ? lw * (*F_cur)[i] : 0.0;
                    for (size_t k = 0; k < n_ac; k++) fa += amp_vals[k] * amp_ptrs[k][i];
                    f_ext[i] += fa;
                } else {
                    const double f0 = F_prev ? F_prev[i] : 0.0;
                    const double f1 = F_cur ? (*F_cur)[i] : 0.0;
                    f_ext[i] += f0 + lw * (f1 - f0);
                }
            }
        };
        if (use_spin_ && nq_ >= 8192) fsspin::prange(nq_, add_cload_amp);
        else add_cload_amp(0, nq_);
    }
    // *MODEL CHANGE, REMOVE: ramp out the removed elements' force over the step (capture_removal_release).
    if (rel_ramp_on_ && rel_step_ == cur_step_ && !cur_perturbation_ && load_factor < 1.0 &&
        rel_q_.size() == (size_t)nq_) {
        const double w = 1.0 - load_factor;
        const double *rq = rel_q_.data();
        for (int i = 0; i < nq_; i++)
            if (!sfix[(size_t)i]) f_ext[(size_t)i] -= w * rq[i];
    }
    if (tie_on_) { // f_int_nodes_ keeps the forces of the elements
        tie_.restrict_<3>(f_int.data());
        tie_.restrict_<3>(f_ext.data());
        for (int i = 0; i < nq_; i++) if (sfix[(size_t)i]) f_ext[(size_t)i] = 0.0;
    }

    return true;
}

// Contributor and tie parts of the exact 3x3 diagonal, turned to the axes of *TRANSFORM, and its diagonal into diag_q_.
// added: the device has put those parts in already.
void NlSolidProblem::finish_diag3(double load_factor, bool added)
{
    if (!contributors_.empty() && !added) {
        for (const auto &c : contributors_) c->add_diag3(u_cur_nodes_, load_factor, diag3_q_);
        if (tie_on_) tie_.add_diag3(diag3_q_);
    }
    if (m_.has_transform) {
        const NodeAxes::Ptr Qp = m_.node_Q.data();
        double *d3p = diag3_q_.data();
        double *dp = diag_q_.data();
        auto rot_diag = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t nd = lo; nd < hi; nd++) {
                double rot6[6];
                rot_sym6_nl(Qp + 9 * (size_t)nd, d3p + 6 * (size_t)nd, rot6);
                for (int k = 0; k < 6; k++) d3p[6 * (size_t)nd + (size_t)k] = rot6[k];
                dp[3 * (size_t)nd + 0] = rot6[0];
                dp[3 * (size_t)nd + 1] = rot6[1];
                dp[3 * (size_t)nd + 2] = rot6[2];
            }
        };
        if (use_spin_ && m_.nq_nodes >= 2048) fsspin::prange(m_.nq_nodes, rot_diag);
        else rot_diag(0, m_.nq_nodes);
    } else if (!contributors_.empty()) {
        const double *d3p = diag3_q_.data();
        double *dp = diag_q_.data();
        auto sync_diag = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t nd = lo; nd < hi; nd++) {
                dp[3 * (size_t)nd + 0] = d3p[6 * (size_t)nd + 0];
                dp[3 * (size_t)nd + 1] = d3p[6 * (size_t)nd + 1];
                dp[3 * (size_t)nd + 2] = d3p[6 * (size_t)nd + 2];
            }
        };
        if (use_spin_ && m_.nq_nodes >= 4096) fsspin::prange(m_.nq_nodes, sync_diag);
        else sync_diag(0, m_.nq_nodes);
    }
}

const LinOp &NlSolidProblem::update_tangent(const Vec &q_total, double load_factor)
{
    const char *tr_env = std::getenv("FS_NL_TRACE");
    const bool trace = (tr_env && std::atoi(tr_env) >= 2);
    auto clk = []() { return std::chrono::steady_clock::now(); };
    auto ms_of = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return 1e3 * std::chrono::duration<double>(b - a).count();
    };
    const auto t0 = trace ? clk() : std::chrono::steady_clock::time_point{};
    cur_lambda_ = load_factor;
    if (is_linear_step(cur_step_) && !is_dynamic_step(cur_step_)) // one solve follows; each residual sizes and fills them anew
        for (Vec *v : {&u_scratch_, &f_int_nodes_, &f_ext_nodes_}) Vec().swap(*v);
    bool want_committed_tan = false;
    if (eig_first_tan_) {
        // Eigenstrain under NLGEOM: an increment that starts from the committed displacement (no extrapolated
        // predictor) holds the new eigenstrain fully constrained. That stress can sit far past buckling and make
        // K_T indefinite. As ccx does, build this first tangent from the converged state at the start of the
        // increment; the next residual evaluation rewrites state_trial_.
        eig_first_tan_ = false;
        bool same_q = cur_nlgeom_ && !compact_state_ && !m_.has_plastic && state_trial_.size() == state_committed_.size();
        for (size_t i = 0; same_q && i < state_trial_.size(); i++)
            same_q = std::memcmp(state_trial_[i].F, state_committed_[i].F, sizeof state_trial_[i].F) == 0;
        if (same_q) {
            copy_records(state_trial_, state_committed_);
            if (!eig_svk_.empty()) eig_svk_ = eig_svk_committed_;
            // The committed state's stress came from the committed eigenstrain: its tangent F scale too.
            if (!nc_tan_fs_.empty()) {
                const int E = m_.n_elems;
                auto fs_range = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    double e0[6];
                    for (std::ptrdiff_t e = lo; e < hi; e++) {
                        const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
                        const auto &mp = m_.materials[(size_t)mi];
                        for (int g = 0; g < 4; g++) {
                            const size_t gid = 4 * (size_t)e + g;
                            double fs = 1.0;
                            if (commit_nlgeom_ && !mp.is_hyperelastic && !mp.has_plastic) {
                                committed_eigenstrain(gid, mp, e0);
                                fs = eig_tan_f_scale(e0);
                            }
                            nc_tan_fs_[gid] = fs;
                        }
                    }
                };
                if (use_spin_ && E >= 1024) fsspin::prange(E, fs_range);
                else fs_range(0, E);
            }
        }
        // Compact state keeps no Gauss-point arrays: the same test runs on the displacements below.
        want_committed_tan = cur_nlgeom_ && !cur_pert_lin_buckle_ && compact_state_ && !m_.has_plastic;
    }
    mip_tan_mode_ = mip() ? mip_next_ : 0;
    if (mip_tan_mode_ == 1) mip_tan_ref_.swap(u_cur_nodes_); // u_cur_nodes_ is written anew below
    else if (mip_tan_mode_ == 2) mip_tan_ref_ = u_com_;
    const bool direct_q = m_.slaves.empty() && m_.nq_nodes == m_.n_nodes && !m_.has_transform;
    if (direct_q) {
        const size_t nq_sz = q_total.size();
        u_cur_nodes_.resize(nq_sz);
        if (use_spin_ && nq_sz >= 8192) {
            const double *src = q_total.data();
            double *dst = u_cur_nodes_.data();
            auto copy_u = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                std::memcpy(dst + lo, src + lo, (size_t)(hi - lo) * sizeof(double));
            };
            fsspin::prange((std::ptrdiff_t)nq_sz, copy_u);
        } else {
            std::memcpy(u_cur_nodes_.data(), q_total.data(), nq_sz * sizeof(double));
        }
    } else {
        if (!own_dofs()) q_cur_ = q_total;
        m_.expand(q_total, u_cur_nodes_);
        if (!rigid_.empty()) {
            std::vector<RigidPose> p;
            rigid_pose(u_cur_nodes_, p);
            expand_pose(p, u_cur_nodes_);
            set_levers(p);
        }
    }
    ensure_simd_layout();
    bool on_card = device_tangent(load_factor);
    if (!on_card) own_history();
    for (auto &c : contributors_) { c->on_card = on_card; c->update_tangent(u_cur_nodes_, load_factor); }
    if (on_card && !contributors_.empty()) dev_->contact(*this);
    law_state_dirty_ = law_ != nullptr;
    const auto t1 = trace ? clk() : std::chrono::steady_clock::time_point{};

    // 0. Ensure compact st8/elem_avg (or legacy nh_cache_) matches q_total
    bool reuse_hit = false;
    last_tan_reuse_ = false;
    if (on_card) {
    } else if (compact_state_) {
        const bool use_committed = want_committed_tan && compact_first_tan_same_q(u_cur_nodes_.data());
        tan_lambda_ = load_factor;
        tan_use_committed_eig_ = use_committed;
        double fp[4];
        fill_q_fp(q_total, fp);
        const bool reuse_ok = !use_committed && st8_from_res_ && (res_nlgeom_ == cur_nlgeom_) &&
                              (res_q_ptr_ == q_total.data()) && (res_q_size_ == (int)q_total.size()) &&
                              (fp[0] == res_q_fp_[0] && fp[1] == res_q_fp_[1] &&
                               fp[2] == res_q_fp_[2] && fp[3] == res_q_fp_[3]) &&
                              res_active_ver_ == active_ver_ && res_step_ == cur_step_ && !res_tan_committed_ &&
                              (!has_eig_ || res_lambda_ == load_factor);
        reuse_hit = reuse_ok;
        last_tan_reuse_ = reuse_ok;
        if (!reuse_ok) {
            recompute_compact_state_from_u(u_cur_nodes_.data(), load_factor, use_committed);
            // The committed-state tangent does not match q_total: never reuse it.
            st8_from_res_ = !use_committed;
            res_nlgeom_ = cur_nlgeom_;
            res_q_ptr_ = q_total.data();
            res_q_size_ = (int)q_total.size();
            for (int k = 0; k < 4; k++) res_q_fp_[k] = fp[k];
            res_lambda_ = load_factor;
            res_active_ver_ = active_ver_;
            res_step_ = cur_step_;
            res_tan_committed_ = use_committed;
        }
        // The next tangent refers to this one, so what is packed here does not serve a second time.
        if (mip()) { mip_next_ = 1; st8_from_res_ = false; }
    } else if (cur_pert_lin_buckle_) {
        const double *ubp = u_cur_nodes_.data();
        const int E = m_.n_elems;
        tan_lambda_ = load_factor;
        tan_use_committed_eig_ = false;
        auto fill_plb = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t e = lo; e < hi; e++) {
                if (has_eig_) { eig_tan_elem_state((int)e, ubp, &state_trial_[4 * (size_t)e]); continue; }
                const int *c = &m_.tets[10 * (size_t)e];
                const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
                const auto &mp = m_.materials[(size_t)mi];
                double ue[30];
                for (int a = 0; a < 10; a++) {
                    const double *u = ubp + 3 * (size_t)c[a];
                    ue[3 * a] = u[0]; ue[3 * a + 1] = u[1]; ue[3 * a + 2] = u[2];
                }
                const double *ji_e = &m_.jinv[36 * (size_t)e];
                for (int g = 0; g < 4; g++) {
                    double G[30], H[9] = {0};
                    gp::grads(dN4_ + 30 * g, ji_e + 9 * g, G);
                    for (int a = 0; a < 10; a++) {
                        const double g0 = G[3 * a], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
                        for (int i = 0; i < 3; i++) {
                            const double uai = ue[3 * a + i];
                            H[3 * i + 0] += uai * g0;
                            H[3 * i + 1] += uai * g1;
                            H[3 * i + 2] += uai * g2;
                        }
                    }
                    GpState &st = state_trial_[4 * (size_t)e + g];
                    for (int k = 0; k < 9; k++) st.F[k] = H[k];
                    st.F[0] += 1.0; st.F[4] += 1.0; st.F[8] += 1.0;
                    st.J = det3(st.F);
                    const double e00 = H[0], e11 = H[4], e22 = H[8];
                    const double ltr = mp.lam * (e00 + e11 + e22);
                    st.S[0] = ltr + 2.0 * mp.mu * e00;
                    st.S[1] = ltr + 2.0 * mp.mu * e11;
                    st.S[2] = ltr + 2.0 * mp.mu * e22;
                    st.S[3] = mp.mu * (H[1] + H[3]);
                    st.S[4] = mp.mu * (H[5] + H[7]);
                    st.S[5] = mp.mu * (H[2] + H[6]);
                }
            }
        };
        if (use_spin_ && E >= 1024) fsspin::prange(E, fill_plb);
        else fill_plb(0, E);
    } else if (m_.has_hyperelastic && !nh_cache_valid_) {
        const int E = m_.n_elems;
        auto fill_nh = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t e = lo; e < hi; e++) {
                const int mi = m_.single_material ? 0 : m_.elem_mat[e];
                const auto &mp = m_.materials[mi];
                if (!mp.is_hyperelastic || !elem_on((int)e)) continue;
                if (lean_) { ElemGp loc; lean_elem((int)e, u_state_.data(), hist_.data(), loc, &nh_cache_[4 * (size_t)e]); continue; }
                for (int g = 0; g < 4; g++) {
                    const size_t id = 4 * (size_t)e + g;
                    nh_prepare_gp(mp, state_trial_[id].F, state_trial_[id].J, nh_cache_[id]);
                }
            }
        };
        if (use_spin_) fsspin::prange(E, fill_nh);
        else fill_nh(0, E);
        nh_cache_valid_ = true;
    }

    const auto t2 = trace ? clk() : std::chrono::steady_clock::time_point{};
    // 1. Pack 8-wide FP32 tangent state eagerly AND fuse exact 4-wide AVX2 FP64 3x3 block diagonal in 1 pass!
    st4_dirty_ = true;
    const int nq_ = m_.nq();
    const int E = m_.n_elems;
    const auto &sfix = step_fixed();

#ifdef FS_NL_HAVE_SIMD
    // The fused FP32 packing computes the diagonal from the SIMD SVK state (total F, S), not exact for the
    // eigenstrained SVK points under NLGEOM: those take the scalar path below.
    const bool fused_diag = !reduced() && !exact_scalar_tangent();
    const bool fast_reduced = reduced() && reduced_f32_ && !exact_scalar_tangent();
#else
    const bool fused_diag = false, fast_reduced = false;
#endif
    if (fast_reduced) {
        reduced_diag(load_factor);
    } else if (fused_diag) {
        diag_q_.resize((size_t)nq_);
        diag3_q_.resize(6 * (size_t)m_.nq_nodes);
        if (on_card) {
            const bool more = !contributors_.empty();
            if (more) {
                auto none = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::fill(diag3_q_.data() + 6 * lo, diag3_q_.data() + 6 * hi, 0.0); };
                fsspin::prange(m_.nq_nodes, none);
                for (const auto &c : contributors_) c->add_diag3(u_cur_nodes_, load_factor, diag3_q_);
            }
            if (!dev_->diagonal(diag3_q_.data(), diag_q_.data(), more)) { // the host after all
                on_card = dev_tan_ = host_tan_old_ = false;
                dev_->forget();
                own_history();
                if (compact_state_) recompute_compact_state_from_u(u_cur_nodes_.data(), load_factor, false);
            }
        }
        if (!on_card) {
            pack_tangent_state_f32(true);
            rebuild_face_tan_cache();
        }
        finish_diag3(load_factor, on_card);
    } else {
        pack_tangent_state_f32(false);
        rebuild_face_tan_cache();
        if (m_.slaves.empty()) {
            diag_q_.resize((size_t)nq_);
            diag3_q_.resize(6 * (size_t)m_.nq_nodes);
            double *d3p = diag3_q_.data();
            double *dp = diag_q_.data();
            auto diag_t = [&](int t) {
                const int lo = nlo_[t], hi = nlo_[t + 1];
                std::memset(d3p + 6 * (size_t)lo, 0, 6 * (size_t)(hi - lo) * sizeof(double));
                ElemGp loc;
                auto do_elem = [&](int e, bool boundary) {
                    const PlasticGpCache *epc;
                    const GpState *est = elem_gp(e, loc, &epc);
                    const int *c = &m_.tets[10 * (size_t)e];
                    const int mi = m_.single_material ? 0 : m_.elem_mat[e];
                    const auto &mp = m_.materials[mi];
                    const double *ji_e = &m_.jinv[36 * (size_t)e];
                    const double *wd_e = &m_.wdet[4 * (size_t)e];
                    const bool is_curv = elem_is_curv_[e] != 0;
                    double d3e[60] = {0};
                    for (int g = 0; g < 4; g++) {
                        const size_t gid = 4 * (size_t)e + g;
                        const GpState &st = est[g];
                        double G[30];
                        gp::grads(dN4_ + 30 * g, is_curv ? (ji_e + 9 * g) : ji_e, G);
                        double w = wd_e[g];
                        const double *F = st.F, *S = st.S;
                        if (mp.has_plastic) {
                            const PlasticGpCache &pc = epc[g];
                            if (!cur_nlgeom_) {
                                const double lam_e = pc.active ? pc.lam_eff : mp.lam;
                                const double mu_e = pc.active ? pc.mu_eff : mp.mu;
                                const double wlm = w * (lam_e + mu_e), wm = w * mu_e, wcn = pc.active ? (w * pc.cn) : 0.0;
                                for (int a = 0; a < 10; a++) {
                                    if (boundary && (c[a] < lo || c[a] >= hi)) continue;
                                    const double g0 = G[3 * a], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
                                    const double gg = wm * (g0 * g0 + g1 * g1 + g2 * g2);
                                    double *da = d3e + 6 * a;
                                    da[0] += wlm * g0 * g0 + gg; da[1] += wlm * g1 * g1 + gg; da[2] += wlm * g2 * g2 + gg;
                                    da[3] += wlm * g0 * g1; da[4] += wlm * g1 * g2; da[5] += wlm * g0 * g2;
                                    if (pc.active) {
                                        const double v0 = pc.n[0] * g0 + pc.n[3] * g1 + pc.n[5] * g2;
                                        const double v1 = pc.n[3] * g0 + pc.n[1] * g1 + pc.n[4] * g2;
                                        const double v2 = pc.n[5] * g0 + pc.n[4] * g1 + pc.n[2] * g2;
                                        da[0] -= wcn * v0 * v0; da[1] -= wcn * v1 * v1; da[2] -= wcn * v2 * v2;
                                        da[3] -= wcn * v0 * v1; da[4] -= wcn * v1 * v2; da[5] -= wcn * v0 * v2;
                                    }
                                }
                            } else if (pc.born) {
                                // Point born strain-free (NLGEOM): the diagonal blocks of the exact scalar tangent
                                for (int a = 0; a < 10; a++) {
                                    if (boundary && (c[a] < lo || c[a] >= hi)) continue;
                                    const double *ga = &G[3 * a];
                                    double K3[9];
                                    for (int i = 0; i < 3; i++) {
                                        double dFa[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, dPa[9];
                                        dFa[3 * i] = ga[0]; dFa[3 * i + 1] = ga[1]; dFa[3 * i + 2] = ga[2];
                                        eval_plastic_dP(mp, true, true, false, pc, dFa, dPa);
                                        for (int j = 0; j < 3; j++)
                                            K3[3 * j + i] = w * (dPa[3 * j] * ga[0] + dPa[3 * j + 1] * ga[1] + dPa[3 * j + 2] * ga[2]);
                                    }
                                    double *da = d3e + 6 * a;
                                    da[0] += K3[0]; da[1] += K3[4]; da[2] += K3[8];
                                    da[3] += 0.5 * (K3[1] + K3[3]);
                                    da[4] += 0.5 * (K3[5] + K3[7]);
                                    da[5] += 0.5 * (K3[2] + K3[6]);
                                }
                            } else {
                                double sp[29];
                                plastic_gp_spatial(mp, true, is_curv ? (ji_e + 9 * g) : ji_e, w, pc, sp);
                                const double J00 = sp[0], J01 = sp[1], J02 = sp[2];
                                const double J10 = sp[3], J11 = sp[4], J12 = sp[5];
                                const double J20 = sp[6], J21 = sp[7], J22 = sp[8];
                                const double b00 = sp[9], b11 = sp[10], b22 = sp[11], b01 = sp[12], b12 = sp[13], b02 = sp[14];
                                const double c1m3 = sp[15] + sp[16];
                                const double *dN = dN4_ + 30 * g;
                                for (int a = 0; a < 10; a++) {
                                    if (boundary && (c[a] < lo || c[a] >= hi)) continue;
                                    const double d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
                                    const double h0 = d0 * J00 + d1 * J10 + d2 * J20;
                                    const double h1 = d0 * J01 + d1 * J11 + d2 * J21;
                                    const double h2 = d0 * J02 + d1 * J12 + d2 * J22;
                                    const double bh0 = b00 * h0 + b01 * h1 + b02 * h2;
                                    const double bh1 = b01 * h0 + b11 * h1 + b12 * h2;
                                    const double bh2 = b02 * h0 + b12 * h1 + b22 * h2;
                                    const double hbh = h0 * bh0 + h1 * bh1 + h2 * bh2;
                                    const double t0 = (-2.0 / 3.0) * bh0, t1 = (-2.0 / 3.0) * bh1, t2 = (-2.0 / 3.0) * bh2;
                                    const double ch0 = c1m3 * h0, ch1 = c1m3 * h1, ch2 = c1m3 * h2;
                                    double *da = d3e + 6 * a;
                                    da[0] += ch0 * h0 + 2.0 * h0 * t0 + hbh;
                                    da[1] += ch1 * h1 + 2.0 * h1 * t1 + hbh;
                                    da[2] += ch2 * h2 + 2.0 * h2 * t2 + hbh;
                                    da[3] += ch0 * h1 + h0 * t1 + t0 * h1;
                                    da[4] += ch1 * h2 + h1 * t2 + t1 * h2;
                                    da[5] += ch0 * h2 + h0 * t2 + t0 * h2;
                                    if (pc.active) {
                                        const double mh0 = sp[17] * h0 + sp[20] * h1 + sp[22] * h2;
                                        const double mh1 = sp[20] * h0 + sp[18] * h1 + sp[21] * h2;
                                        const double mh2 = sp[22] * h0 + sp[21] * h1 + sp[19] * h2;
                                        const double nh0 = sp[23] * h0 + sp[26] * h1 + sp[28] * h2;
                                        const double nh1 = sp[26] * h0 + sp[24] * h1 + sp[27] * h2;
                                        const double nh2 = sp[28] * h0 + sp[27] * h1 + sp[25] * h2;
                                        da[0] += nh0 * mh0;
                                        da[1] += nh1 * mh1;
                                        da[2] += nh2 * mh2;
                                        da[3] += 0.5 * (nh0 * mh1 + nh1 * mh0);
                                        da[4] += 0.5 * (nh1 * mh2 + nh2 * mh1);
                                        da[5] += 0.5 * (nh0 * mh2 + nh2 * mh0);
                                    }
                                }
                            }
                        } else if (!cur_nlgeom_ && !mp.is_hyperelastic) {
                            const double wl = w * mp.lam, wm = w * mp.mu, wlm = wl + wm;
                            for (int a = 0; a < 10; a++) {
                                if (boundary && (c[a] < lo || c[a] >= hi)) continue;
                                const double g0 = G[3 * a], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
                                const double gg = wm * (g0 * g0 + g1 * g1 + g2 * g2);
                                double *da = d3e + 6 * a;
                                da[0] += wlm * g0 * g0 + gg; da[1] += wlm * g1 * g1 + gg; da[2] += wlm * g2 * g2 + gg;
                                da[3] += wlm * g0 * g1; da[4] += wlm * g1 * g2; da[5] += wlm * g0 * g2;
                            }
                        } else if (!mp.is_hyperelastic) {
                            // Eigenstrained SVK point: the same SVK form at (Fe, Se) with weight jt w and the
                            // gradients Fi G (dFe = dF Fi).
                            const EigSvkGpCache *ec = eig_svk_.empty() ? nullptr : &eig_svk_[gid];
                            if (ec && ec->active) {
                                F = ec->Fe;
                                S = ec->Se;
                                w *= ec->jt;
                                const double *Fi = ec->Fi;
                                for (int a = 0; a < 10; a++) {
                                    const double g0 = G[3 * a], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
                                    G[3 * a + 0] = Fi[0] * g0 + Fi[1] * g1 + Fi[2] * g2;
                                    G[3 * a + 1] = Fi[3] * g0 + Fi[4] * g1 + Fi[5] * g2;
                                    G[3 * a + 2] = Fi[6] * g0 + Fi[7] * g1 + Fi[8] * g2;
                                }
                            }
                            const double wlm = w * (mp.lam + mp.mu), wm = w * mp.mu;
                            const double B00 = F[0] * F[0] + F[1] * F[1] + F[2] * F[2];
                            const double B11 = F[3] * F[3] + F[4] * F[4] + F[5] * F[5];
                            const double B22 = F[6] * F[6] + F[7] * F[7] + F[8] * F[8];
                            const double B01 = F[0] * F[3] + F[1] * F[4] + F[2] * F[5];
                            const double B12 = F[3] * F[6] + F[4] * F[7] + F[5] * F[8];
                            const double B02 = F[0] * F[6] + F[1] * F[7] + F[2] * F[8];
                            for (int a = 0; a < 10; a++) {
                                if (boundary && (c[a] < lo || c[a] >= hi)) continue;
                                const double g0 = G[3 * a], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
                                const double p0 = F[0] * g0 + F[1] * g1 + F[2] * g2;
                                const double p1 = F[3] * g0 + F[4] * g1 + F[5] * g2;
                                const double p2 = F[6] * g0 + F[7] * g1 + F[8] * g2;
                                const double gSg = w * (g0 * (S[0] * g0 + S[3] * g1 + S[5] * g2)
                                                      + g1 * (S[3] * g0 + S[1] * g1 + S[4] * g2)
                                                      + g2 * (S[5] * g0 + S[4] * g1 + S[2] * g2));
                                const double wmg = wm * (g0 * g0 + g1 * g1 + g2 * g2);
                                double *da = d3e + 6 * a;
                                da[0] += wlm * p0 * p0 + wmg * B00 + gSg;
                                da[1] += wlm * p1 * p1 + wmg * B11 + gSg;
                                da[2] += wlm * p2 * p2 + wmg * B22 + gSg;
                                da[3] += wlm * p0 * p1 + wmg * B01;
                                da[4] += wlm * p1 * p2 + wmg * B12;
                                da[5] += wlm * p0 * p2 + wmg * B02;
                            }
                        } else {
                            const NhGpCache &nhc = nh_cache_[4 * (size_t)e + g];
                            const double *Ci = nhc.Ci;
                            const double c_rr = w * (2.0 * nhc.k2 + (2.0 / 3.0) * nhc.c_iso * nhc.k1 - nhc.k3);
                            const double c_pr = -w * ((2.0 / 3.0) * nhc.c_iso);
                            const double c_k3 = -w * nhc.k3;
                            for (int a = 0; a < 10; a++) {
                                if (boundary && (c[a] < lo || c[a] >= hi)) continue;
                                const double g0 = G[3 * a], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
                                const double p0 = F[0] * g0 + F[1] * g1 + F[2] * g2;
                                const double p1 = F[3] * g0 + F[4] * g1 + F[5] * g2;
                                const double p2 = F[6] * g0 + F[7] * g1 + F[8] * g2;
                                const double q0 = Ci[0] * g0 + Ci[3] * g1 + Ci[5] * g2;
                                const double q1 = Ci[3] * g0 + Ci[1] * g1 + Ci[4] * g2;
                                const double q2 = Ci[5] * g0 + Ci[4] * g1 + Ci[2] * g2;
                                const double r0 = F[0] * q0 + F[1] * q1 + F[2] * q2;
                                const double r1 = F[3] * q0 + F[4] * q1 + F[5] * q2;
                                const double r2 = F[6] * q0 + F[7] * q1 + F[8] * q2;
                                const double gSg = w * (g0 * (S[0] * g0 + S[3] * g1 + S[5] * g2)
                                                      + g1 * (S[3] * g0 + S[1] * g1 + S[4] * g2)
                                                      + g2 * (S[5] * g0 + S[4] * g1 + S[2] * g2));
                                const double iso = gSg + c_k3 * (r0 * r0 + r1 * r1 + r2 * r2);
                                double *da = d3e + 6 * a;
                                da[0] += c_rr * r0 * r0 + 2.0 * c_pr * p0 * r0 + iso;
                                da[1] += c_rr * r1 * r1 + 2.0 * c_pr * p1 * r1 + iso;
                                da[2] += c_rr * r2 * r2 + 2.0 * c_pr * p2 * r2 + iso;
                                da[3] += c_rr * r0 * r1 + c_pr * (p0 * r1 + r0 * p1);
                                da[4] += c_rr * r1 * r2 + c_pr * (p1 * r2 + r1 * p2);
                                da[5] += c_rr * r0 * r2 + c_pr * (p0 * r2 + r0 * p2);
                            }
                        }
                    }
                    for (int a = 0; a < 10; a++) {
                        if (!boundary || (c[a] >= lo && c[a] < hi)) {
                            double *dst = d3p + 6 * (size_t)c[a];
                            const double *src = d3e + 6 * a;
                            for (int k = 0; k < 6; k++) dst[k] += src[k];
                        }
                    }
                };
                for (int e : el_in_[t]) do_elem(e, false);
                for (int e : el_bd_[t]) do_elem(e, true);
                for (int nd = lo; nd < hi; nd++) {
                    dp[3 * (size_t)nd + 0] = d3p[6 * (size_t)nd + 0];
                    dp[3 * (size_t)nd + 1] = d3p[6 * (size_t)nd + 1];
                    dp[3 * (size_t)nd + 2] = d3p[6 * (size_t)nd + 2];
                }
            };
            if (use_spin_) fsspin::pfor(nt_, diag_t);
            else {
#pragma omp parallel num_threads(nt_)
                diag_t(omp_get_thread_num());
            }
            finish_diag3(load_factor);
        } else {
            diag3_q_.clear();
            diag_q_.assign((size_t)nq_, 0.0);
            ElemGp loc;
            for (int e = 0; e < E; e++) {
                if (!elem_on(e)) continue;
                const PlasticGpCache *epc;
                const GpState *est = elem_gp(e, loc, &epc);
                const int *c = &m_.tets[10 * (size_t)e];
                const int mi = m_.single_material ? 0 : m_.elem_mat[e];
                const auto &mp = m_.materials[mi];
                const double *ji_e = &m_.jinv[36 * (size_t)e];
                const double *wd_e = &m_.wdet[4 * (size_t)e];
                double ke[900] = {0};
                for (int g = 0; g < 4; g++) {
                    const GpState &st = est[g];
                    double G[30];
                    gp::grads(dN4_ + 30 * g, ji_e + 9 * g, G);
                    const double w = wd_e[g];
                    for (int b = 0; b < 10; b++) {
                        const double gb0 = G[3 * b], gb1 = G[3 * b + 1], gb2 = G[3 * b + 2];
                        for (int j = 0; j < 3; j++) {
                            double dF[9] = {0}, dP[9];
                            dF[3 * j + 0] = gb0; dF[3 * j + 1] = gb1; dF[3 * j + 2] = gb2;
                            eval_gp_dP(mp, cur_nlgeom_, cur_nlgeom_, false, st,
                                       nh_cache_valid_ ? &nh_cache_[4 * (size_t)e + g] : nullptr,
                                       epc ? epc + g : nullptr, dF, dP,
                                       eig_svk_.empty() ? nullptr : &eig_svk_[4 * (size_t)e + g]);
                            const int col = 3 * b + j;
                            for (int a = 0; a < 10; a++) {
                                const double ga0 = G[3 * a], ga1 = G[3 * a + 1], ga2 = G[3 * a + 2];
                                ke[30 * (3 * a + 0) + col] += w * (dP[0] * ga0 + dP[1] * ga1 + dP[2] * ga2);
                                ke[30 * (3 * a + 1) + col] += w * (dP[3] * ga0 + dP[4] * ga1 + dP[5] * ga2);
                                ke[30 * (3 * a + 2) + col] += w * (dP[6] * ga0 + dP[7] * ga1 + dP[8] * ga2);
                            }
                        }
                    }
                }
                Term tm[10][2];
                int ntm[10];
                for (int a = 0; a < 10; a++) ntm[a] = terms_of(m_, c[a], tm[a]);
                double blk[9];
                for (int a = 0; a < 10; a++)
                    for (int ta = 0; ta < ntm[a]; ta++) {
                        const int pa = tm[a][ta].q;
                        for (int b = 0; b < 10; b++)
                            for (int tb = 0; tb < ntm[b]; tb++) {
                                if (tm[b][tb].q != pa) continue;
                                term_block_nl(m_, ke, 30, a, tm[a][ta], b, tm[b][tb], blk);
                                for (int i = 0; i < 3; i++) diag_q_[3 * (size_t)pa + i] += blk[4 * i];
                            }
                    }
            }
            if (!contributors_.empty()) {
                // The points that carry a rigid body: what the contributors give the whole body, not node by node. Unit
                // motions of all bodies at once, their couplings with each other are left out.
                std::vector<char> carries((size_t)m_.nq_nodes, 0);
                for (const auto &s : m_.slaves) { carries[(size_t)s.ref_q] = 1; carries[(size_t)s.rot_q] = 2; }
                Vec uq((size_t)nq_), un, fn, fq;
                for (int k = 0; k < 6; k++) {
                    std::fill(uq.begin(), uq.end(), 0.0);
                    for (int p = 0; p < m_.nq_nodes; p++) if (carries[(size_t)p] == 1 + k / 3) uq[3 * (size_t)p + (size_t)(k % 3)] = 1.0;
                    m_.expand(uq, un);
                    fn.assign(3 * (size_t)m_.n_nodes, 0.0);
                    for (const auto &c : contributors_) c->apply_tangent(u_cur_nodes_, load_factor, un, fn);
                    m_.restrict(fn, fq);
                    for (int i = 0; i < nq_; i++) if (uq[(size_t)i] != 0.0) diag_q_[(size_t)i] += fq[(size_t)i];
                }
                if (m_.has_transform) {
                    Vec cd3(6 * (size_t)m_.n_nodes, 0.0);
                    for (const auto &c : contributors_) c->add_diag3(u_cur_nodes_, load_factor, cd3);
                    for (int k = 0; k < m_.n_nodes; k++) {
                        const int qk = m_.qn[k];
                        if (qk >= 0 && !carries[(size_t)qk]) {
                            double rot6[6];
                            rot_sym6_nl(&m_.node_Q[9 * (size_t)qk], &cd3[6 * (size_t)k], rot6);
                            for (int i = 0; i < 3; i++) diag_q_[3 * (size_t)qk + i] += rot6[i];
                        }
                    }
                } else {
                    Vec cd(3 * (size_t)m_.n_nodes, 0.0);
                    for (const auto &c : contributors_) c->add_diag(u_cur_nodes_, load_factor, cd);
                    for (int k = 0; k < m_.n_nodes; k++) {
                        const int qk = m_.qn[k];
                        if (qk >= 0 && !carries[(size_t)qk]) {
                            for (int i = 0; i < 3; i++) diag_q_[3 * (size_t)qk + i] += cd[3 * (size_t)k + i];
                        }
                    }
                }
            }
        }
    }

    const auto t3 = trace ? clk() : std::chrono::steady_clock::time_point{};
    double sum_d = 0.0, free_cnt = 0.0;
    const char *pf = sfix.data();
    double *dp = diag_q_.data();
    if (use_spin_ && nq_ >= 8192) {
        double sm[2] = {0.0, 0.0};
        fsspin::preduce_sum_k<2>(nq_, sm, [=](std::ptrdiff_t lo, std::ptrdiff_t hi, double *o) {
            double s0 = 0.0, s1 = 0.0;
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                if (!pf[i]) { s0 += std::fabs(dp[i]); s1 += 1.0; }
            }
            o[0] = s0; o[1] = s1;
        });
        sum_d = sm[0]; free_cnt = sm[1];
    } else {
        for (int i = 0; i < nq_; i++)
            if (!pf[i]) { sum_d += std::fabs(dp[i]); free_cnt += 1.0; }
    }
    mean_diag_ = (free_cnt > 0.0 && sum_d > 0.0) ? (sum_d / free_cnt) : 1.0;
    const double md = mean_diag_;
    auto fix_diag = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++)
            if (pf[i] || dp[i] == 0.0) dp[i] = md;
    };
    if (use_spin_ && nq_ >= 8192) fsspin::prange(nq_, fix_diag);
    else fix_diag(0, nq_);

    if (trace) {
        const auto t4 = clk();
        std::fprintf(stderr, "    [TAN] cp=%.3f recomp=%.3f(hit=%d) diag=%.3f mean=%.3f tot=%.3fms (compact=%d)\n",
                     ms_of(t0, t1), ms_of(t1, t2), (int)reuse_hit, ms_of(t2, t3), ms_of(t3, t4), ms_of(t0, t4), (int)compact_state_);
    }
    return tangent_op_;
}

void NlSolidProblem::apply_tangent_nodes_f64(const double *dup, double *yp) const
{
    ensure_host_tangent();
    // Eigenstrained SVK points under NLGEOM need the exact tangent dP = jt dPe(dF Fi) Fi, which the SIMD SVK
    // kernels (total F, S) do not carry: that case runs the scalar per-Gauss-point path for every element.
    const bool scalar_path = exact_scalar_tangent();
    ensure_simd_layout();
#ifdef FS_NL_HAVE_SIMD
    // The state of the tangent is there in single precision: the strains and forces of the product are in double all the
    // same, so the operator is as linear and symmetric as one from a state in double, and that second copy is not held.
    const bool from8 = st8_is_tangent_ && st4_dirty_ && !f64_state_;
    if (st4_dirty_ && !from8 && !scalar_path) ensure_tangent_state_f64();
    law_scalar_ = scalar_path;
    if (!scalar_path) ensure_law_state();
#endif
    auto do_elem_scalar = [&](int e, bool boundary, int lo3, int hi3) {
        const int *c = &m_.tets[10 * (size_t)e];
        const int mi = m_.single_material ? 0 : m_.elem_mat[e];
        const auto &mp = m_.materials[mi];
        double due[30], ye[30] = {0};
        for (int a = 0; a < 10; a++) {
            const double *du = dup + 3 * (size_t)c[a];
            due[3 * a + 0] = du[0]; due[3 * a + 1] = du[1]; due[3 * a + 2] = du[2];
        }
        const double *ji_e = &m_.jinv[36 * (size_t)e];
        const double *wd_e = &m_.wdet[4 * (size_t)e];
        ElemGp loc; // eig_svk_ carries the eigenstrain here, so the stored F is used as it is
        const PlasticGpCache *epc = plastic_cache_.empty() ? nullptr : &plastic_cache_[4 * (size_t)e];
        const GpState *est = lean_ ? elem_gp(e, loc, &epc) : &state_trial_[4 * (size_t)e];
        for (int g = 0; g < 4; g++) {
            const GpState &st = est[g];
            double G[30], dF[9] = {0}, dP[9];
            gp::grads(dN4_ + 30 * g, ji_e + 9 * g, G);
            for (int a = 0; a < 10; a++) {
                const double g0 = G[3 * a], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
                for (int i = 0; i < 3; i++) {
                    const double dui = due[3 * a + i];
                    dF[3 * i + 0] += dui * g0; dF[3 * i + 1] += dui * g1; dF[3 * i + 2] += dui * g2;
                }
            }
            eval_gp_dP(mp, cur_nlgeom_, cur_nlgeom_, false, st,
                       nh_cache_valid_ ? &nh_cache_[4 * (size_t)e + g] : nullptr,
                       epc ? epc + g : nullptr, dF, dP,
                       eig_svk_.empty() ? nullptr : &eig_svk_[4 * (size_t)e + g]);
            const double w = wd_e[g];
            for (int k = 0; k < 9; k++) dP[k] *= w;
            for (int a = 0; a < 10; a++) {
                const double g0 = G[3 * a], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
                ye[3 * a + 0] += dP[0] * g0 + dP[1] * g1 + dP[2] * g2;
                ye[3 * a + 1] += dP[3] * g0 + dP[4] * g1 + dP[5] * g2;
                ye[3 * a + 2] += dP[6] * g0 + dP[7] * g1 + dP[8] * g2;
            }
        }
        for (int a = 0; a < 10; a++) {
            const int n = 3 * c[a];
            if (!boundary || (n >= lo3 && n < hi3)) {
                yp[n + 0] += ye[3 * a + 0]; yp[n + 1] += ye[3 * a + 1]; yp[n + 2] += ye[3 * a + 2];
            }
        }
    };
    auto slice_fn = [&](int t) {
        const ThreadSlice &sl = slices_[t];
        const int lo3 = 3 * sl.lo, hi3 = 3 * sl.hi;
        std::memset(yp + (size_t)lo3, 0, (size_t)(hi3 - lo3) * sizeof(double));
        if (scalar_path) {
            for (int e : el_in_[t]) do_elem_scalar(e, false, lo3, hi3);
            for (int e : el_bd_[t]) do_elem_scalar(e, true, lo3, hi3);
            return;
        }
#ifdef FS_NL_HAVE_SIMD
        for (int gid = 0; gid < 12; gid++) {
            const SimdGroup &gr = sl.groups[gid];
            if (gr.nb4 == 0) continue;
            const bool is_svk = !gr.is_nh && !gr.is_pl;
            const int st_n = gr.is_pl ? 116 : (gr.is_nh ? 68 : 60);
            typedef float half8 __attribute__((vector_size(16)));
            const bool unit = is_svk && !cur_nlgeom_; // F = I and no stress in the tangent
            const fs_v4 *stp = from8 || unit ? nullptr : reinterpret_cast<const fs_v4 *>(gr.st4.data());
            fs_v4 loc[116];
            if (unit) for (int k = 0; k < 60; k++) loc[k] = fs_v4{} + (k % 15 == 0 || k % 15 == 4 || k % 15 == 8 ? 1.0 : 0.0);

            for (int b = 0; b < gr.nb4; b++) {
                Block4 g4;
                load_block4(gr, b, g4);
                const int *cb = g4.conn;
                const fs_v4 *st = loc;
                if (stp) st = stp + (size_t)b * st_n;
                else if (!unit) {
                    const int n8 = gr.pl_small ? 54 : st_n;
                    const half8 *sf = reinterpret_cast<const half8 *>(gr.st8.data() + (size_t)(b >> 1) * n8 * 8) + (b & 1);
                    if (gr.pl_small) {
                        fs_v4 v[54];
                        for (int k = 0; k < 54; k++) v[k] = __builtin_convertvector(sf[2 * k], fs_v4);
                        for (int g = 0; g < 4; g++) nl_plastic_small_to_spatial(v, g, loc + 29 * g);
                    } else for (int k = 0; k < st_n; k++) loc[k] = __builtin_convertvector(sf[2 * k], fs_v4);
                }
                fs_v4 ue[30], fe[30];
                for (int a = 0; a < 10; a++) {
                    const int n0 = cb[4 * a + 0], n1 = cb[4 * a + 1], n2 = cb[4 * a + 2], n3 = cb[4 * a + 3];
                    ue[3 * a + 0] = fs_v4{dup[n0 + 0], dup[n1 + 0], dup[n2 + 0], dup[n3 + 0]};
                    ue[3 * a + 1] = fs_v4{dup[n0 + 1], dup[n1 + 1], dup[n2 + 1], dup[n3 + 1]};
                    ue[3 * a + 2] = fs_v4{dup[n0 + 2], dup[n1 + 2], dup[n2 + 2], dup[n3 + 2]};
                }
                if (is_svk) {
                    if (!gr.is_curv)
                        fs_nl_svk_apply_b4_aff(g4.ji, g4.wl, g4.wm, st, ue, fe);
                    else
                        fs_nl_svk_apply_b4_curv(g4.ji, g4.wl, g4.wm, st, ue, fe);
                } else if (gr.is_nh) {
                    fs_nl_nh_apply_b4(st, ue, fe);
                } else {
                    fs_nl_pl_apply_b4(st, ue, fe);
                }
                const int nl = (b + 1 < gr.nb4) ? 4 : (gr.n_el - 4 * b);
                nl_scatter_v4(gr.is_bd, cb, nl, lo3, hi3, fe, yp);
            }
        }
        typedef float half8 __attribute__((vector_size(16)));
        for (int bd = 0; bd < 2 && law_; bd++) {
            const SimdGroup &gr = sl.law[bd];
            for (int h = 0; h < 2 * gr.nb8; h++) { // four elements at a time
                const int nl = std::min(4, gr.n_el - 4 * h), l0 = 4 * (h & 1);
                if (nl <= 0) break;
                fs_v8f buf[144];
                const half8 *sf = reinterpret_cast<const half8 *>(law_->tangent_block(gr.law_at + (size_t)(h / 2), buf)) + (h & 1);
                const int *cb = &gr.conn8[(size_t)(h / 2) * 80];
                fs_v4 st[144], ue[30], fe[30];
                for (int k = 0; k < 144; k++) st[k] = __builtin_convertvector(sf[2 * k], fs_v4);
                for (int a = 0; a < 10; a++) {
                    const double *d[4];
                    for (int l = 0; l < 4; l++) d[l] = dup + 3 * (size_t)(cb[8 * a + l0 + l] / 4);
                    for (int i = 0; i < 3; i++) ue[3 * a + i] = fs_v4{d[0][i], d[1][i], d[2][i], d[3][i]};
                }
                fs_nl_gen_apply_b4(st, ue, fe);
                for (int a = 0; a < 10; a++)
                    for (int l = 0; l < nl; l++) {
                        const int n = 3 * (cb[8 * a + l0 + l] / 4);
                        if (bd && (n < lo3 || n >= hi3)) continue;
                        yp[n + 0] += fe[3 * a + 0][l]; yp[n + 1] += fe[3 * a + 1][l]; yp[n + 2] += fe[3 * a + 2][l];
                    }
            }
        }
#else
        for (int e : el_in_[t]) do_elem_scalar(e, false, lo3, hi3);
        for (int e : el_bd_[t]) do_elem_scalar(e, true, lo3, hi3);
#endif
    };
    if (use_spin_) fsspin::pfor(nt_, slice_fn);
    else {
#pragma omp parallel num_threads(nt_)
        slice_fn(omp_get_thread_num());
    }
}

#ifdef FS_NL_HAVE_SIMD
namespace {

#ifndef __AVX2__
inline void nl_gath_f8(const float *u4, const int *cn, fs_v8f &x, fs_v8f &y, fs_v8f &z)
{
    for (int l = 0; l < 8; l++) { x[l] = u4[cn[l]]; y[l] = u4[cn[l] + 1]; z[l] = u4[cn[l] + 2]; }
}
#endif
#ifdef __AVX2__
inline __attribute__((always_inline)) void nl_gath_f8(const float *u4, const int *cn, fs_v8f &x, fs_v8f &y, fs_v8f &z)
{
    __m256 a[4];
    for (int l = 0; l < 4; l++)
        a[l] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(u4 + cn[l])), _mm_loadu_ps(u4 + cn[l + 4]), 1);
    const __m256 t0 = _mm256_unpacklo_ps(a[0], a[1]), t1 = _mm256_unpacklo_ps(a[2], a[3]);
    const __m256 t2 = _mm256_unpackhi_ps(a[0], a[1]), t3 = _mm256_unpackhi_ps(a[2], a[3]);
    x = (fs_v8f)_mm256_shuffle_ps(t0, t1, 0x44);
    y = (fs_v8f)_mm256_shuffle_ps(t0, t1, 0xEE);
    z = (fs_v8f)_mm256_shuffle_ps(t2, t3, 0x44);
}

// The passes over the nodes, one node with three free dofs at a time. They read and write one number past it: the last node
// of a slice goes the plain way. Fourth number of u4: zero.
inline __attribute__((always_inline)) bool nl_free3(const char *pf)
{
    std::uint32_t v;
    std::memcpy(&v, pf, 4);
    return (v & 0x00ffffffu) == 0;
}
inline __attribute__((always_inline)) __m128 nl_sym3_mul(const float *m, __m128 x)
{
    const __m128 a = _mm_loadu_ps(m), b = _mm_loadu_ps(m + 2); // xx yy zz xy | zz xy yz xz
    const __m128 c0 = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 3, 3, 0)), c1 = _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 2, 1, 3));
    const __m128 c2 = _mm_shuffle_ps(b, a, _MM_SHUFFLE(2, 2, 2, 3));
    return _mm_fmadd_ps(c2, _mm_shuffle_ps(x, x, 0xAA), _mm_fmadd_ps(c1, _mm_shuffle_ps(x, x, 0x55), _mm_mul_ps(c0, _mm_shuffle_ps(x, x, 0x00))));
}
inline __attribute__((always_inline)) __m128 nl_no4(__m128 v) { return _mm_blend_ps(v, _mm_setzero_ps(), 8); }
inline __attribute__((always_inline)) void nl_node_pre(const double *r, const float *d3, float w1, float *u)
{
    _mm_storeu_ps(u, nl_no4(_mm_mul_ps(_mm_set1_ps(w1), nl_sym3_mul(d3, _mm256_cvtpd_ps(_mm256_loadu_pd(r))))));
}
inline __attribute__((always_inline)) void nl_node_res(const double *r, const float *f, float *res)
{
    _mm_storeu_ps(res, _mm_sub_ps(_mm256_cvtpd_ps(_mm256_loadu_pd(r)), _mm_loadu_ps(f)));
}
inline __attribute__((always_inline)) void nl_node_prol(const double *a, const double *b, float *u) // u += (a + b) / 2
{
    const __m256i three = _mm256_setr_epi64x(-1, -1, -1, 0);
    const __m128 v = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_maskload_pd(a, three), _mm256_maskload_pd(b, three)));
    _mm_storeu_ps(u, _mm_fmadd_ps(_mm_set1_ps(0.5f), v, _mm_loadu_ps(u)));
}
inline __attribute__((always_inline)) void nl_node_post(const double *r, const float *f, const float *d3, float w1, const float *u, double *z)
{
    const __m128 d = nl_sym3_mul(d3, _mm_sub_ps(_mm256_cvtpd_ps(_mm256_loadu_pd(r)), _mm_loadu_ps(f)));
    _mm256_storeu_pd(z, _mm256_cvtps_pd(_mm_fmadd_ps(_mm_set1_ps(w1), d, _mm_loadu_ps(u))));
}
inline __attribute__((always_inline)) void nl_node_in(const double *x, float *u) { _mm_storeu_ps(u, nl_no4(_mm256_cvtpd_ps(_mm256_loadu_pd(x)))); }
inline __attribute__((always_inline)) void nl_node_in(const double *x, double *u) { _mm256_storeu_pd(u, _mm256_blend_pd(_mm256_loadu_pd(x), _mm256_setzero_pd(), 8)); }
inline __attribute__((always_inline)) void nl_node_out(const float *f, double *y) { _mm256_storeu_pd(y, _mm256_cvtps_pd(_mm_loadu_ps(f))); }
inline __attribute__((always_inline)) void nl_node_out(const double *f, double *y) { _mm256_storeu_pd(y, _mm256_loadu_pd(f)); }
#endif

template <int MK, bool IS_CURV, bool IS_BD, bool IS_SM, typename GroupT>
static void nl_run_group_f8(const GroupT &gr, int lo4, int hi4, const float *u4, float *f4, bool nlgeom)
{
    if (gr.nb8 == 0) return;
    constexpr int n_ji = IS_CURV ? 36 : 9;
    constexpr int n_wd = IS_CURV ? 4 : 1;
    constexpr int st_n = (MK == 3) ? (IS_SM ? 36 : 144) : (MK == 2) ? (IS_SM ? 29 : 116) : (MK == 1) ? (IS_SM ? 17 : 68) : (IS_SM ? 9 : 60);
    const int *cp = gr.conn8.data();
    const fs_v8f *jip = (MK == 0) ? reinterpret_cast<const fs_v8f *>(gr.ji8.data()) : nullptr;
    const fs_v8f *wlp = (MK == 0) ? reinterpret_cast<const fs_v8f *>(gr.wl8.data()) : nullptr;
    const fs_v8f *wmp = (MK == 0) ? reinterpret_cast<const fs_v8f *>(gr.wm8.data()) : nullptr;
    const bool pls = MK == 2 && !IS_CURV && gr.pl_small;
    const fs_v8f *stp = reinterpret_cast<const fs_v8f *>(IS_SM && !pls ? gr.st8_sm.data() : gr.st8.data());
    const int nfull = gr.n_el / 8;
    const bool use_fbar = (MK == 0 && IS_SM && nlgeom);
#ifdef __AVX2__
    const __m256 zero = _mm256_setzero_ps();
#endif
    fs_v8f ue[30], fe[30];
    for (int b = 0; b < gr.nb8; b++) {
        const int *cb = cp + (size_t)b * 80;
        constexpr bool OF_LAW = MK == 3 && !IS_SM;
        fs_v8f buf[OF_LAW ? 144 : 1];
        const fs_v8f *sb;
        if constexpr (OF_LAW) sb = gr.law->tangent_block(gr.law_at + (size_t)b, buf);
        else if constexpr (MK == 2 && !IS_CURV) sb = stp + (size_t)b * (pls ? 54 : st_n);
        else sb = stp + (size_t)b * st_n;
        if constexpr (MK == 0 && IS_SM) {
            if (use_fbar) {
                const fs_v8f F00 = sb[0], F01 = sb[1], F02 = sb[2];
                const fs_v8f F10 = sb[3], F11 = sb[4], F12 = sb[5];
                const fs_v8f F20 = sb[6], F21 = sb[7], F22 = sb[8];
                for (int a = 0; a < 10; a++) {
                    fs_v8f ux, uy, uz;
                    nl_gath_f8(u4, cb + 8 * a, ux, uy, uz);
                    ue[3 * a + 0] = F00 * ux + F10 * uy + F20 * uz;
                    ue[3 * a + 1] = F01 * ux + F11 * uy + F21 * uz;
                    ue[3 * a + 2] = F02 * ux + F12 * uy + F22 * uz;
                }
            } else {
                for (int a = 0; a < 10; a++) {
                    nl_gath_f8(u4, cb + 8 * a, ue[3 * a], ue[3 * a + 1], ue[3 * a + 2]);
                }
            }
            if constexpr (!IS_CURV) fs_nl_lin_apply_b8f_aff(jip + (size_t)b * n_ji, wlp + (size_t)b * n_wd, wmp + (size_t)b * n_wd, ue, fe);
            else fs_nl_lin_apply_b8f_curv(jip + (size_t)b * n_ji, wlp + (size_t)b * n_wd, wmp + (size_t)b * n_wd, ue, fe);
        } else {
            for (int a = 0; a < 10; a++) nl_gath_f8(u4, cb + 8 * a, ue[3 * a], ue[3 * a + 1], ue[3 * a + 2]);
            if constexpr (MK == 0) {
                if constexpr (!IS_CURV) fs_nl_svk_apply_b8f_aff(jip + (size_t)b * n_ji, wlp + (size_t)b * n_wd, wmp + (size_t)b * n_wd, sb, ue, fe);
                else fs_nl_svk_apply_b8f_curv(jip + (size_t)b * n_ji, wlp + (size_t)b * n_wd, wmp + (size_t)b * n_wd, sb, ue, fe);
            } else if constexpr (MK == 1) {
                if constexpr (IS_SM) fs_nl_nh_apply_b8f_sm(sb, ue, fe);
                else fs_nl_nh_apply_b8f(sb, ue, fe);
            } else if constexpr (MK == 3) {
                if constexpr (IS_SM) fs_nl_gen_apply_b8f_sm(sb, ue, fe);
                else fs_nl_gen_apply_b8f(sb, ue, fe);
            } else if (pls) {
                if (!gr.pl_on[(size_t)b]) fs_nl_lin_apply_b8f_aff(sb, sb + 9, sb + 10, ue, fe);
                else fs_nl_pls_apply_b8f(sb, sb + (IS_SM ? 9 : 18), IS_SM ? 0 : 9, ue, fe);
            } else {
                if constexpr (IS_SM) fs_nl_pl_apply_b8f_sm(sb, ue, fe);
                else fs_nl_pl_apply_b8f(sb, ue, fe);
            }
        }
        if constexpr (MK == 0 && IS_SM) {
            if (use_fbar) {
                const fs_v8f F00 = sb[0], F01 = sb[1], F02 = sb[2];
                const fs_v8f F10 = sb[3], F11 = sb[4], F12 = sb[5];
                const fs_v8f F20 = sb[6], F21 = sb[7], F22 = sb[8];
                for (int a = 0; a < 10; a++) {
                    const fs_v8f tx = fe[3 * a], ty = fe[3 * a + 1], tz = fe[3 * a + 2];
                    fe[3 * a + 0] = F00 * tx + F01 * ty + F02 * tz;
                    fe[3 * a + 1] = F10 * tx + F11 * ty + F12 * tz;
                    fe[3 * a + 2] = F20 * tx + F21 * ty + F22 * tz;
                }
            }
        }
#ifdef __AVX2__
        if constexpr (!IS_BD) {
            if (b < nfull) {
                for (int a = 0; a < 10; a++) {
                    const __m256 fx = (__m256)fe[3 * a], fy = (__m256)fe[3 * a + 1], fz = (__m256)fe[3 * a + 2];
                    const __m256 t0 = _mm256_unpacklo_ps(fx, fy), t1 = _mm256_unpackhi_ps(fx, fy);
                    const __m256 t2 = _mm256_unpacklo_ps(fz, zero), t3 = _mm256_unpackhi_ps(fz, zero);
                    const __m256 r0 = _mm256_shuffle_ps(t0, t2, 0x44), r1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                    const __m256 r2 = _mm256_shuffle_ps(t1, t3, 0x44), r3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                    const int *cna = cb + 8 * a;
                    int p = cna[0]; _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), _mm256_castps256_ps128(r0)));
                    p = cna[4]; _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), _mm256_extractf128_ps(r0, 1)));
                    p = cna[1]; _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), _mm256_castps256_ps128(r1)));
                    p = cna[5]; _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), _mm256_extractf128_ps(r1, 1)));
                    p = cna[2]; _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), _mm256_castps256_ps128(r2)));
                    p = cna[6]; _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), _mm256_extractf128_ps(r2, 1)));
                    p = cna[3]; _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), _mm256_castps256_ps128(r3)));
                    p = cna[7]; _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), _mm256_extractf128_ps(r3, 1)));
                }
                continue;
            }
        }
        const int nv = std::min(8, gr.n_el - 8 * b);
        for (int a = 0; a < 10; a++) {
            const __m256 fx = (__m256)fe[3 * a], fy = (__m256)fe[3 * a + 1], fz = (__m256)fe[3 * a + 2];
            const __m256 t0 = _mm256_unpacklo_ps(fx, fy), t1 = _mm256_unpackhi_ps(fx, fy);
            const __m256 t2 = _mm256_unpacklo_ps(fz, zero), t3 = _mm256_unpackhi_ps(fz, zero);
            const __m256 r[4] = {_mm256_shuffle_ps(t0, t2, 0x44), _mm256_shuffle_ps(t0, t2, 0xEE),
                                 _mm256_shuffle_ps(t1, t3, 0x44), _mm256_shuffle_ps(t1, t3, 0xEE)};
            for (int l = 0; l < 4; l++) {
                int p = cb[8 * a + l];
                if (l < nv && (!IS_BD || (p >= lo4 && p < hi4)))
                    _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), _mm256_castps256_ps128(r[l])));
                p = cb[8 * a + l + 4];
                if (l + 4 < nv && (!IS_BD || (p >= lo4 && p < hi4)))
                    _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), _mm256_extractf128_ps(r[l], 1)));
            }
        }
#else
        (void)nfull;
        const int nv = std::min(8, gr.n_el - 8 * b);
        for (int a = 0; a < 10; a++) {
            const float *fx = reinterpret_cast<const float *>(&fe[3 * a + 0]);
            const float *fy = reinterpret_cast<const float *>(&fe[3 * a + 1]);
            const float *fz = reinterpret_cast<const float *>(&fe[3 * a + 2]);
            for (int l = 0; l < nv; l++) {
                const int p = cb[8 * a + l];
                if (!IS_BD || (p >= lo4 && p < hi4)) { f4[p + 0] += fx[l]; f4[p + 1] += fy[l]; f4[p + 2] += fz[l]; }
            }
        }
#endif
    }
}

// Small-strain elastic elements, u4 and f4 in 4 numbers per node, FP32 element arithmetic. With T = double the element's
// first node is subtracted before the rounding: the displacement of a part as a whole then costs no digits of its strain.
template <bool IS_CURV, bool IS_BD, typename T, typename GroupT>
static void nl_run_group_lin(const GroupT &gr, int lo4, int hi4, const T *u4, T *f4, bool ani)
{
    if (gr.nb8 == 0) return;
    ani = ani && gr.is_ani;
    constexpr int n_ji = IS_CURV ? 36 : 9, n_wd = IS_CURV ? 4 : 1;
    const int *cp = gr.conn8.data();
    const fs_v8f *jip = reinterpret_cast<const fs_v8f *>(gr.ji8.data());
    const fs_v8f *wlp = reinterpret_cast<const fs_v8f *>(gr.wl8.data());
    const fs_v8f *wmp = reinterpret_cast<const fs_v8f *>(gr.wm8.data());
    const fs_v8f *wdp = ani ? reinterpret_cast<const fs_v8f *>(gr.wd8.data()) : nullptr;
    const fs_v8f *cmp = ani ? reinterpret_cast<const fs_v8f *>(gr.ani8.data()) : nullptr;
    fs_v8f ue[30], fe[30];
    for (int b = 0; b < gr.nb8; b++) {
        const int *cb = cp + (size_t)b * 80;
#ifdef __AVX2__
        if constexpr (std::is_same_v<T, double>) {
            __m256d base[8];
            for (int l = 0; l < 8; l++) base[l] = _mm256_loadu_pd(u4 + cb[l]);
            ue[0] = ue[1] = ue[2] = (fs_v8f)_mm256_setzero_ps();
            for (int a = 1; a < 10; a++) {
                const int *cn = cb + 8 * a;
                __m256 r[4];
                for (int l = 0; l < 4; l++)
                    r[l] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(_mm256_sub_pd(_mm256_loadu_pd(u4 + cn[l]), base[l]))),
                                                _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_loadu_pd(u4 + cn[l + 4]), base[l + 4])), 1);
                const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpacklo_ps(r[2], r[3]);
                const __m256 t2 = _mm256_unpackhi_ps(r[0], r[1]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
                ue[3 * a] = (fs_v8f)_mm256_shuffle_ps(t0, t1, 0x44);
                ue[3 * a + 1] = (fs_v8f)_mm256_shuffle_ps(t0, t1, 0xEE);
                ue[3 * a + 2] = (fs_v8f)_mm256_shuffle_ps(t2, t3, 0x44);
            }
        } else {
            for (int a = 0; a < 10; a++) nl_gath_f8(u4, cb + 8 * a, ue[3 * a], ue[3 * a + 1], ue[3 * a + 2]);
        }
#else
        for (int a = 0; a < 10; a++)
            for (int k = 0; k < 3; k++) {
                float v[8];
                for (int l = 0; l < 8; l++) v[l] = (float)(u4[cb[8 * a + l] + k] - (std::is_same_v<T, double> ? u4[cb[l] + k] : (T)0));
                std::memcpy(&ue[3 * a + k], v, sizeof v);
            }
#endif
        const fs_v8f *jb = jip + (size_t)b * n_ji;
        if (ani) {
            const fs_v8f *cm = cmp + gr.ani_at[(size_t)b];
            if constexpr (!IS_CURV) fs_nl_ani_apply_b8f_aff(jb, wdp + (size_t)b * n_wd, cm, gr.ani_step[(size_t)b], ue, fe);
            else fs_nl_ani_apply_b8f_curv(jb, wdp + (size_t)b * n_wd, cm, gr.ani_step[(size_t)b], ue, fe);
        } else {
            if constexpr (!IS_CURV) fs_nl_lin_apply_b8f_aff(jb, wlp + (size_t)b * n_wd, wmp + (size_t)b * n_wd, ue, fe);
            else fs_nl_lin_apply_b8f_curv(jb, wlp + (size_t)b * n_wd, wmp + (size_t)b * n_wd, ue, fe);
        }
        const int nv = std::min(8, gr.n_el - 8 * b);
#ifdef __AVX2__
        const __m256 zero = _mm256_setzero_ps();
        auto add = [&](int p, __m128 v) {
            if constexpr (std::is_same_v<T, double>) _mm256_storeu_pd(f4 + p, _mm256_add_pd(_mm256_loadu_pd(f4 + p), _mm256_cvtps_pd(v)));
            else _mm_storeu_ps(f4 + p, _mm_add_ps(_mm_loadu_ps(f4 + p), v));
        };
        for (int a = 0; a < 10; a++) {
            const __m256 fx = (__m256)fe[3 * a], fy = (__m256)fe[3 * a + 1], fz = (__m256)fe[3 * a + 2];
            const __m256 t0 = _mm256_unpacklo_ps(fx, fy), t1 = _mm256_unpackhi_ps(fx, fy);
            const __m256 t2 = _mm256_unpacklo_ps(fz, zero), t3 = _mm256_unpackhi_ps(fz, zero);
            const __m256 r[4] = {_mm256_shuffle_ps(t0, t2, 0x44), _mm256_shuffle_ps(t0, t2, 0xEE),
                                 _mm256_shuffle_ps(t1, t3, 0x44), _mm256_shuffle_ps(t1, t3, 0xEE)};
            const int *cn = cb + 8 * a;
            if (!IS_BD && nv == 8) {
                for (int l = 0; l < 4; l++) {
                    add(cn[l], _mm256_castps256_ps128(r[l]));
                    add(cn[l + 4], _mm256_extractf128_ps(r[l], 1));
                }
            } else {
                for (int l = 0; l < nv; l++) {
                    const int p = cn[l];
                    if (!IS_BD || (p >= lo4 && p < hi4)) add(p, l < 4 ? _mm256_castps256_ps128(r[l]) : _mm256_extractf128_ps(r[l - 4], 1));
                }
            }
        }
#else
        for (int a = 0; a < 10; a++)
            for (int k = 0; k < 3; k++) {
                const float *v = reinterpret_cast<const float *>(&fe[3 * a + k]);
                for (int l = 0; l < nv; l++) {
                    const int p = cb[8 * a + l];
                    if (!IS_BD || (p >= lo4 && p < hi4)) f4[p + k] += (T)v[l];
                }
            }
#endif
    }
}

// All elements of a slice that has only small-strain elastic ones
template <typename T, typename SliceT>
static void nl_run_slice_lin(const SliceT &sl, const T *u4, T *f4, bool ani)
{
    const int lo4 = 4 * sl.lo, hi4 = 4 * sl.hi;
    std::memset(f4 + (size_t)lo4, 0, (size_t)(hi4 - lo4) * sizeof(T));
    nl_run_group_lin<false, false>(sl.groups[0], lo4, hi4, u4, f4, ani);
    nl_run_group_lin<true, false>(sl.groups[1], lo4, hi4, u4, f4, ani);
    nl_run_group_lin<false, true>(sl.groups[6], lo4, hi4, u4, f4, ani);
    nl_run_group_lin<true, true>(sl.groups[7], lo4, hi4, u4, f4, ani);
}

template <bool IS_SM, typename SliceT>
static void nl_run_slice_f32_4(const SliceT &sl, const float *u4, float *f4, bool nlgeom, bool ani)
{
    const int lo4 = 4 * sl.lo, hi4 = 4 * sl.hi;
    if (!nlgeom) nl_run_slice_lin(sl, u4, f4, ani); // F = I and no stress in the tangent: st8 is not needed
    else {
        std::memset(f4 + (size_t)lo4, 0, (size_t)(hi4 - lo4) * sizeof(float));
        nl_run_group_f8<0, false, false, IS_SM>(sl.groups[0], lo4, hi4, u4, f4, nlgeom);
        nl_run_group_f8<0, true,  false, IS_SM>(sl.groups[1], lo4, hi4, u4, f4, nlgeom);
        nl_run_group_f8<0, false, true,  IS_SM>(sl.groups[6], lo4, hi4, u4, f4, nlgeom);
        nl_run_group_f8<0, true,  true,  IS_SM>(sl.groups[7], lo4, hi4, u4, f4, nlgeom);
    }
    nl_run_group_f8<1, false, false, IS_SM>(sl.groups[2],  lo4, hi4, u4, f4, nlgeom);
    nl_run_group_f8<1, true,  false, IS_SM>(sl.groups[3],  lo4, hi4, u4, f4, nlgeom);
    nl_run_group_f8<2, false, false, IS_SM>(sl.groups[4],  lo4, hi4, u4, f4, nlgeom);
    nl_run_group_f8<2, true,  false, IS_SM>(sl.groups[5],  lo4, hi4, u4, f4, nlgeom);
    nl_run_group_f8<1, false, true,  IS_SM>(sl.groups[8],  lo4, hi4, u4, f4, nlgeom);
    nl_run_group_f8<1, true,  true,  IS_SM>(sl.groups[9],  lo4, hi4, u4, f4, nlgeom);
    nl_run_group_f8<2, false, true,  IS_SM>(sl.groups[10], lo4, hi4, u4, f4, nlgeom);
    nl_run_group_f8<2, true,  true,  IS_SM>(sl.groups[11], lo4, hi4, u4, f4, nlgeom);
    nl_run_group_f8<3, false, false, IS_SM>(sl.law[0],     lo4, hi4, u4, f4, nlgeom);
    nl_run_group_f8<3, false, true,  IS_SM>(sl.law[1],     lo4, hi4, u4, f4, nlgeom);
}

} // namespace
#endif

// fn(t) on each thread
template <class Fn> void NlSolidProblem::run_par(Fn &&fn) const
{
    if (use_spin_) fsspin::pfor(nt_, fn);
    else {
#pragma omp parallel num_threads(nt_)
        fn(omp_get_thread_num());
    }
}

bool NlSolidProblem::apply_tangent_f32(const float *x, float *y) const
{
    if (host_tan_old_ && dev_) { // fixed dofs take no part
        const char *pf = step_fixed().data();
        x32_.resize((size_t)m_.nq());
        auto in = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) x32_[(size_t)i] = pf[i] ? 0.0f : x[i]; };
        fsspin::prange(m_.nq(), in);
        if (dev_->apply(*this, x32_.data(), y)) {
            auto out = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) if (pf[i]) y[i] = 0.0f; };
            fsspin::prange(m_.nq(), out);
            return true;
        }
    }
    ensure_host_tangent();
    ensure_simd_layout();
    ensure_law_state(true);
#ifdef FS_NL_HAVE_SIMD
    if (!supports_f32_tangent()) return false;
    if (reduced()) return apply_tangent_f32_reduced(nullptr, x, nullptr, y);
    const char *pf = step_fixed().data();
    const bool has_tf = m_.has_transform;
    const bool ani = aniso_ != nullptr; // its part is in the element kernels
    const bool has_ct = contributors_outside_kernels();
    const NodeAxes::Ptr Qp = has_tf ? m_.node_Q.data() : nullptr;
    float *u4 = u4_f32_.data(), *f4 = f4_f32_.data();
    auto pack_in = [&](int t) {
        const ThreadSlice &sl = slices_[t];
        if (!has_tf) {
            for (int p = sl.lo; p < sl.hi; p++) {
                u4[4 * p + 0] = pf[3 * p + 0] ? 0.0f : x[3 * p + 0];
                u4[4 * p + 1] = pf[3 * p + 1] ? 0.0f : x[3 * p + 1];
                u4[4 * p + 2] = pf[3 * p + 2] ? 0.0f : x[3 * p + 2];
                u4[4 * p + 3] = 0.0f;
            }
        } else {
            for (int p = sl.lo; p < sl.hi; p++) {
                const float x0 = pf[3 * p + 0] ? 0.0f : x[3 * p + 0];
                const float x1 = pf[3 * p + 1] ? 0.0f : x[3 * p + 1];
                const float x2 = pf[3 * p + 2] ? 0.0f : x[3 * p + 2];
                q_to_u_f32(Qp + 9 * (size_t)p, x0, x1, x2, u4 + 4 * p);
                u4[4 * p + 3] = 0.0f;
            }
        }
    };
    run_par(pack_in);
    if (tie_on_) tie_.expand<4>(u4);
    auto apply_out = [&](int t) {
        const ThreadSlice &sl = slices_[t];
        if (!has_ct) nl_run_slice_f32_4<true>(sl, u4, f4, cur_nlgeom_, ani); // no contributor adds to f4 in between
        if (!has_tf) {
            for (int p = sl.lo; p < sl.hi; p++) {
                y[3 * p + 0] = pf[3 * p + 0] ? 0.0f : f4[4 * p + 0];
                y[3 * p + 1] = pf[3 * p + 1] ? 0.0f : f4[4 * p + 1];
                y[3 * p + 2] = pf[3 * p + 2] ? 0.0f : f4[4 * p + 2];
            }
        } else {
            for (int p = sl.lo; p < sl.hi; p++) {
                float fl[3];
                u_to_q_f32(Qp + 9 * (size_t)p, f4[4 * p + 0], f4[4 * p + 1], f4[4 * p + 2], fl);
                y[3 * p + 0] = pf[3 * p + 0] ? 0.0f : fl[0];
                y[3 * p + 1] = pf[3 * p + 1] ? 0.0f : fl[1];
                y[3 * p + 2] = pf[3 * p + 2] ? 0.0f : fl[2];
            }
        }
    };
    if (has_ct) {
        auto run_bulk = [&](int t) {
            nl_run_slice_f32_4<true>(slices_[t], u4, f4, cur_nlgeom_, ani);
        };
        run_par(run_bulk);
        for (const auto &c : contributors_) if (c.get() != aniso_) c->apply_tangent_f32_4(u4, f4);
        if (tie_on_) tie_.restrict_<4>(f4);
    }
    run_par(apply_out);
    return true;
#else
    (void)x; (void)y; return false;
#endif
}

bool NlSolidProblem::apply_tangent_f32_outer(const Vec &x, Vec &y) const
{
    ensure_host_tangent();
    ensure_simd_layout();
    ensure_law_state();
#ifdef FS_NL_HAVE_SIMD
    if (!supports_f32_tangent()) return false;
    if (&x == &y) throw std::logic_error("apply_tangent_f32_outer: x and y are the same vector"); // a node writes one number into the next
    const int nq_ = m_.nq();
    if ((int)y.size() != nq_) y.resize((size_t)nq_);
    if (reduced()) return apply_tangent_f32_reduced(x.data(), nullptr, y.data(), nullptr);
    const char *pf = step_fixed().data();
    const bool has_tf = m_.has_transform;
    const bool ani = aniso_ != nullptr; // its part is in the element kernels
    const bool has_ct = contributors_outside_kernels();
    const bool has_ft = !face_tan_cache_.empty();
    // Small strain without other elements: the vectors stay in FP64, only the element arithmetic is FP32.
    const bool mixed = !cur_nlgeom_ && !m_.has_hyperelastic && !m_.has_plastic && !law_; // the law has only FP32 kernels in the slices
    // Contact, mass and springs in FP32 too, where the elements are: no pass over FP64 vectors of the nodes for them
    const bool ct_f32 = has_ct && !has_ft && !mixed;
    const bool need_extra = (has_ct && !ct_f32) || has_ft;
    const NodeAxes::Ptr Qp = has_tf ? m_.node_Q.data() : nullptr;
    const double *xp = x.data();
    double *yp = y.data();
    if (!has_tf) dq_free_.resize((size_t)nq_);
    double *dfp = dq_free_.data();
    if (has_tf && need_extra) { // the node-layout pass below only runs then
        du_nodes_.resize(3 * (size_t)m_.n_nodes);
        y_nodes_.resize(3 * (size_t)m_.n_nodes);
    }
    double *dup = du_nodes_.data();
    double *ynp = y_nodes_.data();
    if (mixed && u4_f64_.empty()) {
        u4_f64_.resize(4 * (size_t)m_.n_nodes);
        f4_f64_.resize(4 * (size_t)m_.n_nodes);
    }
    const double md = mean_diag_;

    // Barrier 1: cast & mask FP64 x -> padded 4-float/node u4 (and FP64 global du when contributors/follower exist)
    auto cast_in = [&](int t, auto *u4) {
        using R = std::remove_pointer_t<decltype(u4)>;
        const ThreadSlice &sl = slices_[t];
        if (!has_tf && (!has_ct || ct_f32)) {
            for (int p = sl.lo; p < sl.hi; p++) {
#ifdef __AVX2__
                if (p + 1 < sl.hi && nl_free3(pf + 3 * (size_t)p)) { nl_node_in(xp + 3 * (size_t)p, u4 + 4 * (size_t)p); continue; }
#endif
                u4[4 * p + 0] = pf[3 * p + 0] ? (R)0 : (R)xp[3 * p + 0];
                u4[4 * p + 1] = pf[3 * p + 1] ? (R)0 : (R)xp[3 * p + 1];
                u4[4 * p + 2] = pf[3 * p + 2] ? (R)0 : (R)xp[3 * p + 2];
                u4[4 * p + 3] = (R)0;
            }
        } else if (!has_tf) {
            for (int p = sl.lo; p < sl.hi; p++) {
                const double x0 = pf[3 * p + 0] ? 0.0 : xp[3 * p + 0];
                const double x1 = pf[3 * p + 1] ? 0.0 : xp[3 * p + 1];
                const double x2 = pf[3 * p + 2] ? 0.0 : xp[3 * p + 2];
                dfp[3 * p + 0] = x0; dfp[3 * p + 1] = x1; dfp[3 * p + 2] = x2;
                u4[4 * p + 0] = (R)x0; u4[4 * p + 1] = (R)x1; u4[4 * p + 2] = (R)x2; u4[4 * p + 3] = (R)0;
            }
        } else {
            for (int p = sl.lo; p < sl.hi; p++) {
                const double q0 = pf[3 * p + 0] ? 0.0 : xp[3 * p + 0];
                const double q1 = pf[3 * p + 1] ? 0.0 : xp[3 * p + 1];
                const double q2 = pf[3 * p + 2] ? 0.0 : xp[3 * p + 2];
                double ug[3];
                q_to_u_nl(Qp + 9 * (size_t)p, q0, q1, q2, ug);
                if (need_extra) {
                    dup[3 * p + 0] = ug[0]; dup[3 * p + 1] = ug[1]; dup[3 * p + 2] = ug[2];
                }
                u4[4 * p + 0] = (R)ug[0]; u4[4 * p + 1] = (R)ug[1]; u4[4 * p + 2] = (R)ug[2]; u4[4 * p + 3] = (R)0;
            }
        }
    };
    if (mixed) run_par([&](int t) { cast_in(t, u4_f64_.data()); });
    else run_par([&](int t) { cast_in(t, u4_f32_.data()); });
    if (tie_on_) {
        if (need_extra) tie_.expand<3>(dfp);
        if (mixed) tie_.expand<4>(u4_f64_.data()); else tie_.expand<4>(u4_f32_.data());
    }

    // Barrier 2 (fused!): AVX2 8-wide FP32 exact 4-GP tangent apply into f4 + in-cache cast to FP64
    auto fused_apply_out = [&](int t, const auto *f4) {
        const ThreadSlice &sl = slices_[t];
        if (!has_tf) {
            for (int p = sl.lo; p < sl.hi; p++) {
#ifdef __AVX2__
                if (p + 1 < sl.hi && nl_free3(pf + 3 * (size_t)p)) { nl_node_out(f4 + 4 * (size_t)p, yp + 3 * (size_t)p); continue; }
#endif
                yp[3 * p + 0] = pf[3 * p + 0] ? (md * xp[3 * p + 0]) : (double)f4[4 * p + 0];
                yp[3 * p + 1] = pf[3 * p + 1] ? (md * xp[3 * p + 1]) : (double)f4[4 * p + 1];
                yp[3 * p + 2] = pf[3 * p + 2] ? (md * xp[3 * p + 2]) : (double)f4[4 * p + 2];
            }
        } else if (!need_extra) {
            for (int p = sl.lo; p < sl.hi; p++) {
                double fl[3];
                u_to_q_nl(Qp + 9 * (size_t)p, (double)f4[4 * p + 0], (double)f4[4 * p + 1], (double)f4[4 * p + 2], fl);
                yp[3 * p + 0] = pf[3 * p + 0] ? (md * xp[3 * p + 0]) : fl[0];
                yp[3 * p + 1] = pf[3 * p + 1] ? (md * xp[3 * p + 1]) : fl[1];
                yp[3 * p + 2] = pf[3 * p + 2] ? (md * xp[3 * p + 2]) : fl[2];
            }
        } else {
            for (int p = sl.lo; p < sl.hi; p++) {
                ynp[3 * p + 0] = (double)f4[4 * p + 0];
                ynp[3 * p + 1] = (double)f4[4 * p + 1];
                ynp[3 * p + 2] = (double)f4[4 * p + 2];
            }
        }
    };
    if (mixed) run_par([&](int t) {
        nl_run_slice_lin(slices_[t], u4_f64_.data(), f4_f64_.data(), ani);
        fused_apply_out(t, f4_f64_.data());
    });
    else if (ct_f32) {
        run_par([&](int t) { nl_run_slice_f32_4<false>(slices_[t], u4_f32_.data(), f4_f32_.data(), cur_nlgeom_, ani); });
        for (const auto &c : contributors_) if (c.get() != aniso_) c->apply_tangent_f32_4(u4_f32_.data(), f4_f32_.data());
        if (tie_on_) tie_.restrict_<4>(f4_f32_.data());
        run_par([&](int t) { fused_apply_out(t, f4_f32_.data()); });
    }
    else run_par([&](int t) {
        nl_run_slice_f32_4<false>(slices_[t], u4_f32_.data(), f4_f32_.data(), cur_nlgeom_, ani);
        fused_apply_out(t, f4_f32_.data());
    });

    if (!need_extra) return true;
    law_scalar_ = false;

    if (!has_tf) {
        if (has_ft) apply_face_tan_cached(xp, pf, yp);
        if (has_ct) {
            if (tie_on_) { if (mixed) tie_.copy_slaves(f4_f64_.data(), yp); else tie_.copy_slaves(f4_f32_.data(), yp); }
            add_contributor_tangent(dq_free_, y, true);
            if (tie_on_) tie_.restrict_<3>(yp);
            auto fix_out = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t i = lo; i < hi; i++) if (pf[i]) yp[i] = md * xp[i];
            };
            if (use_spin_ && nq_ >= 8192) fsspin::prange(nq_, fix_out);
            else fix_out(0, nq_);
        }
    } else {
        if (has_ft) apply_face_tan_cached(dup, nullptr, ynp);
        add_contributor_tangent(du_nodes_, y_nodes_, true);
        auto rot_out = [&](int t) {
            const ThreadSlice &sl = slices_[t];
            for (int p = sl.lo; p < sl.hi; p++) {
                double fl[3];
                u_to_q_nl(Qp + 9 * (size_t)p, ynp[3 * p + 0], ynp[3 * p + 1], ynp[3 * p + 2], fl);
                yp[3 * p + 0] = pf[3 * p + 0] ? (md * xp[3 * p + 0]) : fl[0];
                yp[3 * p + 1] = pf[3 * p + 1] ? (md * xp[3 * p + 1]) : fl[1];
                yp[3 * p + 2] = pf[3 * p + 2] ? (md * xp[3 * p + 2]) : fl[2];
            }
        };
        run_par(rot_out);
    }
    return true;
#else
    (void)x; (void)y; return false;
#endif
}

// The FP32 element kernels for models with rigid bodies: unknowns -> nodes, elements, nodes -> unknowns, as apply_tangent_q
// does in FP64. Outer operator (xd, yd: exact 4-point tangent, fixed rows scaled) or smoother (xf, yf: averaged element).
bool NlSolidProblem::apply_tangent_f32_reduced(const double *xd, const float *xf, double *yd, float *yf) const
{
#ifdef FS_NL_HAVE_SIMD
    const bool outer = xd != nullptr;
    const std::ptrdiff_t nq_ = m_.nq();
    const char *pf = step_fixed().data();
    const double md = mean_diag_;
    dq_free_.resize((size_t)nq_);
    double *dfp = dq_free_.data();
    float *u4 = u4_f32_.data(), *f4 = f4_f32_.data();
    auto q_range = [&](auto &&fn) {
        if (use_spin_ && nq_ >= 8192) fsspin::prange(nq_, fn);
        else fn(0, nq_);
    };
    q_range([&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        if (outer) for (std::ptrdiff_t i = lo; i < hi; i++) dfp[i] = pf[i] ? 0.0 : xd[i];
        else for (std::ptrdiff_t i = lo; i < hi; i++) dfp[i] = pf[i] ? 0.0 : (double)xf[i];
    });
    m_.expand(dq_free_, du_nodes_);
    y_nodes_.resize(3 * (size_t)m_.n_nodes);
    const double *dup = du_nodes_.data();
    double *ynp = y_nodes_.data();
    const bool ani = aniso_ != nullptr; // its part is in the element kernels
    const bool ct_f32 = !outer && contributors_outside_kernels();
    run_par([&](int t) {
        const ThreadSlice &sl = slices_[t];
        for (size_t p = (size_t)sl.lo; p < (size_t)sl.hi; p++) {
            for (size_t i = 0; i < 3; i++) u4[4 * p + i] = (float)dup[3 * p + i];
            u4[4 * p + 3] = 0.0f;
        }
    });
    auto to_nodes = [&](const ThreadSlice &sl) {
        for (size_t p = (size_t)sl.lo; p < (size_t)sl.hi; p++)
            for (size_t i = 0; i < 3; i++) ynp[3 * p + i] = (double)f4[4 * p + i];
    };
    run_par([&](int t) {
        const ThreadSlice &sl = slices_[t];
        if (outer) nl_run_slice_f32_4<false>(sl, u4, f4, cur_nlgeom_, ani);
        else nl_run_slice_f32_4<true>(sl, u4, f4, cur_nlgeom_, ani);
        if (!ct_f32) to_nodes(sl);
    });
    if (ct_f32) {
        for (const auto &c : contributors_) if (c.get() != aniso_) c->apply_tangent_f32_4(u4, f4);
        run_par([&](int t) { to_nodes(slices_[t]); });
    }
    if (outer) {
        if (!face_tan_cache_.empty()) apply_face_tan_cached(dup, nullptr, ynp);
        law_scalar_ = false;
        add_contributor_tangent(du_nodes_, y_nodes_, true);
    }
    m_.restrict(y_nodes_, y_red_);
    add_rigid_tangent(dq_free_, y_red_);
    const double *yr = y_red_.data();
    q_range([&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        if (outer) for (std::ptrdiff_t i = lo; i < hi; i++) yd[i] = pf[i] ? md * xd[i] : yr[i];
        else for (std::ptrdiff_t i = lo; i < hi; i++) yf[i] = pf[i] ? 0.0f : (float)yr[i];
    });
    return true;
#else
    (void)xd; (void)xf; (void)yd; (void)yf; return false;
#endif
}

// Diagonal blocks for models with rigid bodies: the SIMD kernels give those of the nodes, only the points that carry a
// body need element matrices, of the elements that touch it.
void NlSolidProblem::reduced_diag(double load_factor)
{
    const size_t nn = (size_t)m_.n_nodes, nqn = (size_t)m_.nq_nodes;
    diag3_q_.resize(6 * nn);
    diag_q_.resize(3 * nn);
    pack_tangent_state_f32(true);
    rebuild_face_tan_cache();
    std::vector<int> carry(nqn, -1); // number of the point among those that carry a body
    std::vector<char> is_rot;
    std::vector<int> cq;
    for (const auto &s : m_.slaves)
        for (const int p : {s.ref_q, s.rot_q})
            if (carry[(size_t)p] < 0) {
                carry[(size_t)p] = (int)cq.size();
                cq.push_back(p);
                is_rot.push_back(p == s.rot_q);
            }
    if (!contributors_.empty()) {
        Vec cd3(6 * nn, 0.0);
        for (const auto &c : contributors_) c->add_diag3(u_cur_nodes_, load_factor, cd3);
        for (size_t k = 0; k < nn; k++) {
            const int qk = m_.qn[k];
            if (qk >= 0 && carry[(size_t)qk] < 0) for (size_t i = 0; i < 6; i++) diag3_q_[6 * k + i] += cd3[6 * k + i];
        }
    }
    Vec d3(6 * nqn, 0.0);
    for (size_t k = 0; k < nn; k++) {
        const int qk = m_.qn[k];
        if (qk < 0) continue;
        if (m_.has_transform) rot_sym6_nl(&m_.node_Q[9 * (size_t)qk], &diag3_q_[6 * k], &d3[6 * (size_t)qk]);
        else std::copy_n(&diag3_q_[6 * k], 6, &d3[6 * (size_t)qk]);
    }
    if (!m_.slaves.empty()) {
        if (slave_elems_.empty())
            for (int e = 0; e < m_.n_elems; e++)
                for (int a = 0; a < 10; a++)
                    if (m_.qn[m_.tets[10 * (size_t)e + (size_t)a]] < 0) { slave_elems_.push_back(e); break; }
        const size_t ns = slave_elems_.size(), nc = cq.size();
        std::vector<Vec> acc((size_t)nt_);
        auto elems_t = [&](int t) {
            Vec &ac = acc[(size_t)t];
            ac.assign(6 * nc, 0.0);
            for (size_t ie = ns * (size_t)t / (size_t)nt_; ie < ns * (size_t)(t + 1) / (size_t)nt_; ie++) {
                const int e = slave_elems_[ie];
                if (!elem_on(e) || law_only(e)) continue; // law_ gives its part below
                const int *c = &m_.tets[10 * (size_t)e];
                double ke[900];
                bulk_tangent(e, ke);
                Term tm[10][2];
                int ntm[10];
                for (int a = 0; a < 10; a++) ntm[a] = terms_of(m_, c[a], tm[a]);
                double blk[9];
                for (int a = 0; a < 10; a++)
                    for (int ta = 0; ta < ntm[a]; ta++) {
                        const int ci = carry[(size_t)tm[a][ta].q];
                        if (ci < 0) continue;
                        double *d = &ac[6 * (size_t)ci];
                        for (int b = 0; b < 10; b++)
                            for (int tb = 0; tb < ntm[b]; tb++) {
                                if (tm[b][tb].q != tm[a][ta].q || (a == b && ntm[a] == 1)) continue; // a node's own block is in already
                                term_block_nl(m_, ke, 30, a, tm[a][ta], b, tm[b][tb], blk);
                                d[0] += blk[0]; d[1] += blk[4]; d[2] += blk[8];
                                d[3] += 0.5 * (blk[1] + blk[3]);
                                d[4] += 0.5 * (blk[5] + blk[7]);
                                d[5] += 0.5 * (blk[2] + blk[6]);
                            }
                    }
            }
        };
        if (use_spin_) fsspin::pfor(nt_, elems_t);
        else for (int t = 0; t < nt_; t++) elems_t(t);
        for (const Vec &ac : acc)
            for (size_t j = 0; j < nc; j++)
                for (size_t i = 0; i < 6; i++) d3[6 * (size_t)cq[j] + i] += ac[6 * j + i];
        if (!contributors_.empty()) {
            // What the contributors give the whole body. Unit motions of all bodies at once, their couplings left out.
            Vec uq((size_t)m_.nq()), un, fn, fq;
            for (size_t k = 0; k < 6; k++) {
                std::fill(uq.begin(), uq.end(), 0.0);
                for (size_t j = 0; j < nc; j++) if ((size_t)is_rot[j] == k / 3) uq[3 * (size_t)cq[j] + k % 3] = 1.0;
                m_.expand(uq, un);
                fn.assign(3 * nn, 0.0);
                for (const auto &c : contributors_) c->apply_tangent(u_cur_nodes_, load_factor, un, fn);
                m_.restrict(fn, fq);
                for (size_t j = 0; j < nc; j++) if ((size_t)is_rot[j] == k / 3) d3[6 * (size_t)cq[j] + k % 3] += fq[3 * (size_t)cq[j] + k % 3];
            }
        }
    }
    diag3_q_.swap(d3);
    diag_q_.resize(3 * nqn);
    for (size_t p = 0; p < nqn; p++)
        for (size_t i = 0; i < 3; i++) diag_q_[3 * p + i] = diag3_q_[6 * p + i];
}

void NlSolidProblem::add_extra_tangent(const Vec &dq, Vec &y) const
{
    if (m_.has_transform || !m_.slaves.empty() || m_.nq_nodes != m_.n_nodes) return;
    const char *pf = step_fixed().data();
    if (!face_tan_cache_.empty()) apply_face_tan_cached(dq.data(), pf, y.data());
}

bool NlSolidProblem::apply_pre1_f32(const double *r, const float *dinv3_f32, float w1, float *z32, float *res32) const
{
    ensure_host_tangent();
    ensure_simd_layout();
    ensure_law_state(true);
#ifdef FS_NL_HAVE_SIMD
    if (!dinv3_f32 || reduced() || !supports_f32_tangent()) return false;
    const char *pf = step_fixed().data();
    const bool has_tf = m_.has_transform;
    const bool ani = aniso_ != nullptr; // its part is in the element kernels
    const bool has_ct = contributors_outside_kernels();
    const NodeAxes::Ptr Qp = has_tf ? m_.node_Q.data() : nullptr;
    float *u4 = u4_f32_.data();
    float *f4 = f4_f32_.data();

    // Pass 1: u4 = w1 * D3^{-1} * r in 4-float/node layout (retained in u4_f32_, or z32 when has_transform)
    auto pre_scale = [&](int t) {
        const ThreadSlice &sl = slices_[t];
        if (!has_tf) {
            for (int p = sl.lo; p < sl.hi; p++) {
#ifdef __AVX2__
                if (p + 1 < sl.hi && nl_free3(pf + 3 * (size_t)p)) { nl_node_pre(r + 3 * (size_t)p, dinv3_f32 + 6 * (size_t)p, w1, u4 + 4 * (size_t)p); continue; }
#endif
                const float x0 = pf[3 * p + 0] ? 0.0f : (float)r[3 * p + 0];
                const float x1 = pf[3 * p + 1] ? 0.0f : (float)r[3 * p + 1];
                const float x2 = pf[3 * p + 2] ? 0.0f : (float)r[3 * p + 2];
                const float *m3 = dinv3_f32 + 6 * (size_t)p;
                u4[4 * p + 0] = pf[3 * p + 0] ? 0.0f : w1 * (m3[0] * x0 + m3[3] * x1 + m3[5] * x2);
                u4[4 * p + 1] = pf[3 * p + 1] ? 0.0f : w1 * (m3[3] * x0 + m3[1] * x1 + m3[4] * x2);
                u4[4 * p + 2] = pf[3 * p + 2] ? 0.0f : w1 * (m3[5] * x0 + m3[4] * x1 + m3[2] * x2);
                u4[4 * p + 3] = 0.0f;
            }
        } else {
            for (int p = sl.lo; p < sl.hi; p++) {
                const float x0 = pf[3 * p + 0] ? 0.0f : (float)r[3 * p + 0];
                const float x1 = pf[3 * p + 1] ? 0.0f : (float)r[3 * p + 1];
                const float x2 = pf[3 * p + 2] ? 0.0f : (float)r[3 * p + 2];
                const float *m3 = dinv3_f32 + 6 * (size_t)p;
                const float z0 = pf[3 * p + 0] ? 0.0f : w1 * (m3[0] * x0 + m3[3] * x1 + m3[5] * x2);
                const float z1 = pf[3 * p + 1] ? 0.0f : w1 * (m3[3] * x0 + m3[1] * x1 + m3[4] * x2);
                const float z2 = pf[3 * p + 2] ? 0.0f : w1 * (m3[5] * x0 + m3[4] * x1 + m3[2] * x2);
                z32[3 * p + 0] = z0; z32[3 * p + 1] = z1; z32[3 * p + 2] = z2;
                q_to_u_f32(Qp + 9 * (size_t)p, z0, z1, z2, u4 + 4 * p);
                u4[4 * p + 3] = 0.0f;
            }
        }
    };
    run_par(pre_scale);
    if (tie_on_) tie_.expand<4>(u4);

    // Pass 2: AVX2 8-wide 1-GP smoother A_sm*u4 (+ optional contributors) + res32 = fm * (r - f4)
    auto fused_apply_res = [&](int t) {
        const ThreadSlice &sl = slices_[t];
        if (!has_ct) nl_run_slice_f32_4<true>(sl, u4, f4, cur_nlgeom_, ani); // no contributor adds to f4 in between
        if (!has_tf) {
            for (int p = sl.lo; p < sl.hi; p++) {
#ifdef __AVX2__
                if (p + 1 < sl.hi && nl_free3(pf + 3 * (size_t)p)) { nl_node_res(r + 3 * (size_t)p, f4 + 4 * (size_t)p, res32 + 3 * (size_t)p); continue; }
#endif
                res32[3 * p + 0] = pf[3 * p + 0] ? 0.0f : ((float)r[3 * p + 0] - f4[4 * p + 0]);
                res32[3 * p + 1] = pf[3 * p + 1] ? 0.0f : ((float)r[3 * p + 1] - f4[4 * p + 1]);
                res32[3 * p + 2] = pf[3 * p + 2] ? 0.0f : ((float)r[3 * p + 2] - f4[4 * p + 2]);
            }
        } else {
            for (int p = sl.lo; p < sl.hi; p++) {
                float fl[3];
                u_to_q_f32(Qp + 9 * (size_t)p, f4[4 * p + 0], f4[4 * p + 1], f4[4 * p + 2], fl);
                res32[3 * p + 0] = pf[3 * p + 0] ? 0.0f : ((float)r[3 * p + 0] - fl[0]);
                res32[3 * p + 1] = pf[3 * p + 1] ? 0.0f : ((float)r[3 * p + 1] - fl[1]);
                res32[3 * p + 2] = pf[3 * p + 2] ? 0.0f : ((float)r[3 * p + 2] - fl[2]);
            }
        }
    };
    if (has_ct) {
        auto run_bulk = [&](int t) {
            nl_run_slice_f32_4<true>(slices_[t], u4, f4, cur_nlgeom_, ani);
        };
        run_par(run_bulk);
        for (const auto &c : contributors_) if (c.get() != aniso_) c->apply_tangent_f32_4(u4, f4);
        if (tie_on_) tie_.restrict_<4>(f4);
    }
    run_par(fused_apply_res);
    return true;
#else
    (void)r; (void)dinv3_f32; (void)w1; (void)z32; (void)res32; return false;
#endif
}

bool NlSolidProblem::apply_post1_f32(const double *r, const float *dinv3_f32, float w1, const Coarse &co, const Vec &ec,
                                     float *z32, double *z_out) const
{
    ensure_host_tangent();
    ensure_simd_layout();
    ensure_law_state(true);
#ifdef FS_NL_HAVE_SIMD
    if (!dinv3_f32 || reduced() || !supports_f32_tangent()) return false;
    if (r == z_out) throw std::logic_error("apply_post1_f32: r and z are the same array"); // a node writes one number into the next
    const char *pf = step_fixed().data();
    const bool has_tf = m_.has_transform;
    const bool ani = aniso_ != nullptr; // its part is in the element kernels
    const bool has_ct = contributors_outside_kernels();
    const NodeAxes::Ptr Qp = has_tf ? m_.node_Q.data() : nullptr;
    const int *p1 = co.c1.data(), *p2 = co.c2.data();
    const double *ecp = nullptr;
    if (co.mc.slaves.empty() && co.mc.nq_nodes == co.mc.n_nodes && !co.mc.has_transform) ecp = ec.data();
    else { co.mc.expand(ec, co.uc); ecp = co.uc.data(); }
    const double inv_md = 1.0 / mean_diag_;
    float *u4 = u4_f32_.data();
    float *f4 = f4_f32_.data();

    // Pass 1: prolong coarse correction into padded u4 (and local z32 when has_transform)
    auto prol_pass = [&](int t) {
        const ThreadSlice &sl = slices_[t];
        if (!has_tf) {
            for (int p = sl.lo; p < sl.hi; p++) {
                const int i1 = p1[p];
                if (i1 < 0) continue;
#ifdef __AVX2__
                if (p + 1 < sl.hi && nl_free3(pf + 3 * (size_t)p)) { nl_node_prol(ecp + 3 * (size_t)i1, ecp + 3 * (size_t)(p2[p] < 0 ? i1 : p2[p]), u4 + 4 * (size_t)p); continue; }
#endif
                const double *a = ecp + 3 * (size_t)i1;
                const int i2 = p2[p];
                if (i2 < 0) {
                    if (!pf[3 * p + 0]) u4[4 * p + 0] += (float)a[0];
                    if (!pf[3 * p + 1]) u4[4 * p + 1] += (float)a[1];
                    if (!pf[3 * p + 2]) u4[4 * p + 2] += (float)a[2];
                } else {
                    const double *b = ecp + 3 * (size_t)i2;
                    if (!pf[3 * p + 0]) u4[4 * p + 0] += 0.5f * (float)(a[0] + b[0]);
                    if (!pf[3 * p + 1]) u4[4 * p + 1] += 0.5f * (float)(a[1] + b[1]);
                    if (!pf[3 * p + 2]) u4[4 * p + 2] += 0.5f * (float)(a[2] + b[2]);
                }
            }
        } else {
            for (int p = sl.lo; p < sl.hi; p++) {
                const int i1 = p1[p];
                if (i1 < 0) continue;
                const double *a = ecp + 3 * (size_t)i1;
                const int i2 = p2[p];
                double ug[3];
                if (i2 < 0) {
                    ug[0] = a[0]; ug[1] = a[1]; ug[2] = a[2];
                } else {
                    const double *b = ecp + 3 * (size_t)i2;
                    ug[0] = 0.5 * (a[0] + b[0]); ug[1] = 0.5 * (a[1] + b[1]); ug[2] = 0.5 * (a[2] + b[2]);
                }
                double ql[3];
                u_to_q_nl(Qp + 9 * (size_t)p, ug[0], ug[1], ug[2], ql);
                if (!pf[3 * p + 0]) z32[3 * p + 0] += (float)ql[0];
                if (!pf[3 * p + 1]) z32[3 * p + 1] += (float)ql[1];
                if (!pf[3 * p + 2]) z32[3 * p + 2] += (float)ql[2];
                q_to_u_f32(Qp + 9 * (size_t)p, z32[3 * p + 0], z32[3 * p + 1], z32[3 * p + 2], u4 + 4 * p);
                u4[4 * p + 3] = 0.0f;
            }
        }
    };
    run_par(prol_pass);
    if (tie_on_) tie_.expand<4>(u4);

    // Pass 2: AVX2 8-wide 1-GP smoother A_sm*u4 (+ optional contributors) + post-smooth into z_out
    auto fused_post = [&](int t) {
        const ThreadSlice &sl = slices_[t];
        if (!has_ct) nl_run_slice_f32_4<true>(sl, u4, f4, cur_nlgeom_, ani); // no contributor adds to f4 in between
        if (!has_tf) {
            for (int p = sl.lo; p < sl.hi; p++) {
#ifdef __AVX2__
                if (p + 1 < sl.hi && nl_free3(pf + 3 * (size_t)p)) { nl_node_post(r + 3 * (size_t)p, f4 + 4 * (size_t)p, dinv3_f32 + 6 * (size_t)p, w1, u4 + 4 * (size_t)p, z_out + 3 * (size_t)p); continue; }
#endif
                const float r0 = pf[3 * p + 0] ? 0.0f : ((float)r[3 * p + 0] - f4[4 * p + 0]);
                const float r1 = pf[3 * p + 1] ? 0.0f : ((float)r[3 * p + 1] - f4[4 * p + 1]);
                const float r2 = pf[3 * p + 2] ? 0.0f : ((float)r[3 * p + 2] - f4[4 * p + 2]);
                const float *m3 = dinv3_f32 + 6 * (size_t)p;
                z_out[3 * p + 0] = pf[3 * p + 0] ? (inv_md * r[3 * p + 0]) : (double)(u4[4 * p + 0] + w1 * (m3[0] * r0 + m3[3] * r1 + m3[5] * r2));
                z_out[3 * p + 1] = pf[3 * p + 1] ? (inv_md * r[3 * p + 1]) : (double)(u4[4 * p + 1] + w1 * (m3[3] * r0 + m3[1] * r1 + m3[4] * r2));
                z_out[3 * p + 2] = pf[3 * p + 2] ? (inv_md * r[3 * p + 2]) : (double)(u4[4 * p + 2] + w1 * (m3[5] * r0 + m3[4] * r1 + m3[2] * r2));
            }
        } else {
            for (int p = sl.lo; p < sl.hi; p++) {
                float fl[3];
                u_to_q_f32(Qp + 9 * (size_t)p, f4[4 * p + 0], f4[4 * p + 1], f4[4 * p + 2], fl);
                const float r0 = pf[3 * p + 0] ? 0.0f : ((float)r[3 * p + 0] - fl[0]);
                const float r1 = pf[3 * p + 1] ? 0.0f : ((float)r[3 * p + 1] - fl[1]);
                const float r2 = pf[3 * p + 2] ? 0.0f : ((float)r[3 * p + 2] - fl[2]);
                const float *m3 = dinv3_f32 + 6 * (size_t)p;
                z_out[3 * p + 0] = pf[3 * p + 0] ? (inv_md * r[3 * p + 0]) : (double)(z32[3 * p + 0] + w1 * (m3[0] * r0 + m3[3] * r1 + m3[5] * r2));
                z_out[3 * p + 1] = pf[3 * p + 1] ? (inv_md * r[3 * p + 1]) : (double)(z32[3 * p + 1] + w1 * (m3[3] * r0 + m3[1] * r1 + m3[4] * r2));
                z_out[3 * p + 2] = pf[3 * p + 2] ? (inv_md * r[3 * p + 2]) : (double)(z32[3 * p + 2] + w1 * (m3[5] * r0 + m3[4] * r1 + m3[2] * r2));
            }
        }
    };
    if (has_ct) {
        auto run_bulk = [&](int t) {
            nl_run_slice_f32_4<true>(slices_[t], u4, f4, cur_nlgeom_, ani);
        };
        run_par(run_bulk);
        for (const auto &c : contributors_) if (c.get() != aniso_) c->apply_tangent_f32_4(u4, f4);
        if (tie_on_) tie_.restrict_<4>(f4);
    }
    run_par(fused_post);
    return true;
#else
    (void)r; (void)dinv3_f32; (void)w1; (void)co; (void)ec; (void)z32; (void)z_out; return false;
#endif
}

void NlSolidProblem::apply_tangent_unmasked(const Vec &dq_full, Vec &y_free) const
{
    ensure_host_tangent();
    const int nq_ = m_.nq();
    const auto &sfix = step_fixed();
    y_free.resize((size_t)nq_);
    const bool direct_q = m_.slaves.empty() && m_.nq_nodes == m_.n_nodes && !m_.has_transform;
    if (direct_q) {
        apply_tangent_nodes_f64(dq_full.data(), y_free.data());
        if (!face_tan_cache_.empty()) apply_face_tan_cached(dq_full.data(), nullptr, y_free.data());
        add_contributor_tangent(dq_full, y_free);
        if (tie_on_) tie_.restrict_<3>(y_free.data()); // dirichlet_gap has set the tied dofs of dq_full
    } else {
        m_.expand(dq_full, du_nodes_);
        y_nodes_.resize(3 * (size_t)m_.n_nodes);
        apply_tangent_nodes_f64(du_nodes_.data(), y_nodes_.data());
        if (!face_tan_cache_.empty()) apply_face_tan_cached(du_nodes_.data(), nullptr, y_nodes_.data());
        add_contributor_tangent(du_nodes_, y_nodes_);
        m_.restrict(y_nodes_, y_free);
        add_rigid_tangent(dq_full, y_free);
    }
    lift_energy_ = blas::dot(dq_full, y_free);
    for (int i = 0; i < nq_; i++) if (sfix[i]) y_free[i] = 0.0;
}

double NlSolidProblem::untimely_friction(bool since_touch) const
{
    double s = 0.0;
    for (const auto &c : contributors_) s = std::max(s, c->untimely_friction(since_touch));
    return s;
}

void NlSolidProblem::friction_starts_here(bool on)
{
    for (const auto &c : contributors_) c->friction_starts_here(on);
}

bool NlSolidProblem::friction_lands() const
{
    for (const auto &c : contributors_)
        if (c->friction_lands()) return true;
    return false;
}

bool NlSolidProblem::friction_holds(bool on)
{
    bool over = false;
    for (const auto &c : contributors_) over = c->friction_holds(on) || over;
    return over;
}

double NlSolidProblem::friction_along() const
{
    double s = 0.0;
    for (const auto &c : contributors_) s += c->friction_along();
    return s;
}

double NlSolidProblem::friction_turn() const
{
    double s = 0.0;
    for (const auto &c : contributors_) s = std::max(s, c->friction_turn());
    return s;
}

void NlSolidProblem::friction_paths(std::vector<FrictionPath> &out) const
{
    out.clear();
    for (const auto &c : contributors_) c->friction_paths(out);
}

ContactPart *NlSolidProblem::contact_part()
{
    // Large displacements: the rest is the tangent of the elements at one point then. What pressure adds that turns with
    // its face is left to the true residuals, as is the turning of the elements from there on.
    if (cur_perturbation_ || is_dynamic_step(cur_step_) || m_.has_hyperelastic || m_.has_plastic || has_eig_ ||
        law_ || pressures_ || !rigid_.empty() || (!cur_nlgeom_ && !face_tan_cache_.empty()) || (aniso_ && aniso_->stiffness_varies()))
        return nullptr;
    ContactPart *ct = nullptr;
    for (const auto &c : contributors_) {
        if (c->is_linear()) continue;
        ContactPart *p = dynamic_cast<ContactPart *>(c.get());
        if (!p || ct) return nullptr;
        ct = p;
    }
    return ct;
}

bool NlSolidProblem::contact_motion(const double *dq, std::vector<float> &u) const
{
#ifdef FS_NL_HAVE_SIMD
    u.clear();
    if (!m_.has_contact || reduced() || !supports_f32_tangent()) return false;
    ensure_simd_layout();
    const NodeAxes::Ptr Qp = m_.has_transform ? m_.node_Q.data() : nullptr;
    float *u4 = u4_f32_.data();
    auto node = [&](size_t p) {
        double g[3] = {dq[3 * p], dq[3 * p + 1], dq[3 * p + 2]};
        if (Qp) q_to_u_nl(Qp + 9 * p, dq[3 * p], dq[3 * p + 1], dq[3 * p + 2], g);
        for (int k = 0; k < 3; k++) u4[4 * p + (size_t)k] = (float)g[k];
        u4[4 * p + 3] = 0.0f;
    };
    if (tie_on_) { // contact nodes that a tie holds follow nodes of the other surface
        for (size_t p = 0; p < (size_t)m_.n_nodes; p++) node(p);
        tie_.expand<4>(u4);
    }
    for (const auto &c : contributors_) {
        const ContactPart *ct = dynamic_cast<const ContactPart *>(c.get());
        if (!ct) continue;
        for (int p : ct->contact_nodes()) {
            if (!tie_on_) node((size_t)p);
            u.insert(u.end(), u4 + 4 * (size_t)p, u4 + 4 * (size_t)p + 3);
        }
    }
    return !u.empty();
#else
    (void)dq; (void)u; return false;
#endif
}

void NlSolidProblem::contact_product(const std::vector<float> &u, std::vector<float> &f) const
{
#ifdef FS_NL_HAVE_SIMD
    f.resize(u.size());
    float *u4 = u4_f32_.data(), *f4 = f4_f32_.data();
    size_t at = 0;
    for (const auto &c : contributors_) {
        const ContactPart *ct = dynamic_cast<const ContactPart *>(c.get());
        if (!ct) continue;
        const std::vector<int> &nodes = ct->contact_nodes();
        for (size_t i = 0; i < nodes.size(); i++)
            for (size_t k = 0; k < 3; k++) { u4[4 * (size_t)nodes[i] + k] = u[at + 3 * i + k]; f4[4 * (size_t)nodes[i] + k] = 0.0f; }
        c->apply_tangent_f32_4(u4, f4);
        for (size_t i = 0; i < nodes.size(); i++)
            for (size_t k = 0; k < 3; k++) f[at + 3 * i + k] = f4[4 * (size_t)nodes[i] + k];
        at += 3 * nodes.size();
    }
#else
    (void)u; (void)f;
#endif
}

void NlSolidProblem::gather_forces(Vec &f_nodes, Vec &f) const
{
    if (tie_on_) tie_.restrict_<3>(f_nodes.data());
    m_.restrict(f_nodes, f);
}

void NlSolidProblem::linear_nodes(const Vec &dq, Vec &u_nodes) const
{
    m_.expand(dq, u_nodes);
    if (tie_on_) tie_.expand<3>(u_nodes.data());
}

void NlSolidProblem::restore_tangent()
{
    if (!compact_state_ || !cur_nlgeom_ || st8_is_tangent_ || host_tan_old_) return;
    recompute_compact_state_from_u(u_cur_nodes_.data(), tan_lambda_, tan_use_committed_eig_);
    st8_from_res_ = false;
    st8_is_tangent_ = true;
}

void NlSolidProblem::apply_linear_part(const Vec &dq, Vec &y, Vec &u_nodes) const
{
    linear_nodes(dq, u_nodes);
    y_nodes_.resize(3 * (size_t)m_.n_nodes);
    apply_tangent_nodes_f64(u_nodes.data(), y_nodes_.data());
    for (const auto &c : contributors_)
        if (c->is_linear()) c->apply_tangent(u_cur_nodes_, cur_lambda_, u_nodes, y_nodes_);
    gather_forces(y_nodes_, y);
    const auto &sfix = step_fixed();
    for (size_t i = 0; i < y.size(); i++) if (sfix[i]) y[i] = 0.0;
}

void NlSolidProblem::apply_tangent_q(const Vec &dq, Vec &y) const
{
    ensure_host_tangent();
    const int nq_ = m_.nq();
    const auto &sfix = step_fixed();
    const char *pf = sfix.data();
    y.resize((size_t)nq_);

    const double *dqp = dq.data();
    dq_free_.resize((size_t)nq_);
    double *dfp = dq_free_.data();
    auto mask_in = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++) dfp[i] = pf[i] ? 0.0 : dqp[i];
    };
    if (use_spin_ && nq_ >= 8192) fsspin::prange(nq_, mask_in);
    else mask_in(0, nq_);

    const bool direct_q = m_.slaves.empty() && m_.nq_nodes == m_.n_nodes && !m_.has_transform;

    if (direct_q) {
        if (tie_on_) tie_.expand<3>(dfp);
        apply_tangent_nodes_f64(dfp, y.data());
        if (!face_tan_cache_.empty()) apply_face_tan_cached(dfp, nullptr, y.data());
        add_contributor_tangent(dq_free_, y);
        if (tie_on_) tie_.restrict_<3>(y.data());
    } else {
        m_.expand(dq_free_, du_nodes_);
        y_nodes_.resize(3 * (size_t)m_.n_nodes);
        apply_tangent_nodes_f64(du_nodes_.data(), y_nodes_.data());
        if (!face_tan_cache_.empty()) apply_face_tan_cached(du_nodes_.data(), nullptr, y_nodes_.data());
        add_contributor_tangent(du_nodes_, y_nodes_);
        m_.restrict(y_nodes_, y);
        add_rigid_tangent(dq_free_, y);
    }

    const double md = mean_diag_;
    double *yp = y.data();
    auto fix_out = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++) if (pf[i]) yp[i] = md * dqp[i];
    };
    if (use_spin_ && nq_ >= 8192) fsspin::prange(nq_, fix_out);
    else fix_out(0, nq_);
}

void NlSolidProblem::init_coarse_pattern(const Coarse &co) const
{
    uint64_t cur_ver = 0;
    for (const auto &c : contributors_) {
        cur_ver = cur_ver * 1315423911ULL + c->coarse_pattern_version() + 1ULL;
    }
    if (coarse_pat_ready_ && coarse_nq_ == co.mc.nq() && cur_ver == coarse_pat_ver_ && coarse_active_ver_ == active_ver_) return;
    coarse_pat_ver_ = cur_ver;
    coarse_active_ver_ = active_ver_;
    const char *tr_env = std::getenv("FS_NL_TRACE");
    const bool trace = (tr_env && std::atoi(tr_env) != 0);
    const auto t0 = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    coarse_csr_ready_ = false;
    const Model &mc = co.mc;
    const int nqn = mc.nq_nodes, E = mc.n_elems;
    auto qs_of = [&](int e, int *qs) {
        int cnt = 0;
        if (!elem_on(e)) return cnt; // coarse element e is fine element e; a removed one couples nothing
        Term t[2];
        for (int a = 0; a < 4; a++) {
            const int nt = terms_of(mc, mc.tets[4 * (size_t)e + a], t);
            for (int k = 0; k < nt; k++) {
                bool seen = false;
                for (int z = 0; z < cnt; z++) seen |= (qs[z] == t[k].q);
                if (!seen) qs[cnt++] = t[k].q;
            }
        }
        return cnt;
    };
    c_eptr_.assign((size_t)E + 1, 0);
    for (int e = 0; e < E; e++) { int qs[8]; c_eptr_[e + 1] = qs_of(e, qs); }
    for (int e = 0; e < E; e++) c_eptr_[e + 1] += c_eptr_[e];
    c_elist_.resize((size_t)c_eptr_[E]);
    for (int e = 0; e < E; e++) {
        int qs[8];
        const int cnt = qs_of(e, qs);
        for (int z = 0; z < cnt; z++) c_elist_[c_eptr_[e] + z] = qs[z];
    }
    std::vector<int> iptr((size_t)nqn + 1, 0);
    for (int v : c_elist_) iptr[v + 1]++;
    for (int p = 0; p < nqn; p++) iptr[p + 1] += iptr[p];
    std::vector<int> ielem(c_elist_.size()), fill(iptr.begin(), iptr.end() - 1);
    for (int e = 0; e < E; e++)
        for (int k = c_eptr_[e]; k < c_eptr_[e + 1]; k++) ielem[fill[c_elist_[k]]++] = e;

    c_rows_.assign((size_t)nqn, {});
    std::atomic<int> next_p{0};
    auto build_rows = [&](int) {
        std::vector<int> tmp, stamp((size_t)nqn, -1);
        for (;;) {
            const int p0 = next_p.fetch_add(256, std::memory_order_relaxed);
            if (p0 >= nqn) break;
            const int p1 = std::min(nqn, p0 + 256);
            for (int p = p0; p < p1; p++) {
                tmp.clear();
                tmp.push_back(p);
                stamp[p] = p;
                for (int k = iptr[p]; k < iptr[p + 1]; k++) {
                    const int e = ielem[k];
                    for (int z = c_eptr_[e]; z < c_eptr_[e + 1]; z++) {
                        const int q = c_elist_[z];
                        if (stamp[q] != p) { stamp[q] = p; tmp.push_back(q); }
                    }
                }
                std::sort(tmp.begin(), tmp.end());
                c_rows_[p] = tmp;
            }
        }
    };
    if (use_spin_ && nqn >= 512) fsspin::pfor(nt_, build_rows);
    else build_rows(0);

    // Augment coarse sparsity graph with contributor coupling edges (e.g. *TIE, contact, springs)
    if (!contributors_.empty()) {
        std::vector<std::pair<int, int>> extra_pairs;
        for (const auto &c : contributors_) {
            if (c->has_coarse_coupling()) c->collect_coarse_pairs(co, extra_pairs);
        }
        if (!extra_pairs.empty()) {
            std::vector<char> dirty((size_t)nqn, 0);
            for (const auto &pr : extra_pairs) {
                const int ci = pr.first, cj = pr.second;
                if (ci < 0 || ci >= nqn || cj < 0 || cj >= nqn) continue;
                c_rows_[(size_t)ci].push_back(cj);
                dirty[(size_t)ci] = 1;
                if (ci != cj) {
                    c_rows_[(size_t)cj].push_back(ci);
                    dirty[(size_t)cj] = 1;
                }
            }
            for (int p = 0; p < nqn; p++) {
                if (!dirty[(size_t)p]) continue;
                auto &row = c_rows_[(size_t)p];
                std::sort(row.begin(), row.end());
                row.erase(std::unique(row.begin(), row.end()), row.end());
            }
        }
    }

    if (tie_on_) { // the blocks that coarse_tie_galerkin fills
        tie_.build_coarse(co);
        const std::vector<int> &sl = tie_.coarse_slaves();
        std::vector<std::vector<int>> rows(sl.size());
        for (size_t s = 0; s < sl.size(); s++) rows[s] = c_rows_[(size_t)sl[s]];
        std::vector<char> dirty((size_t)nqn, 0);
        auto put = [&](int i, int j) { c_rows_[(size_t)i].push_back(j); dirty[(size_t)i] = 1; };
        for (size_t s = 0; s < sl.size(); s++)
            for (int j : rows[s])
                for (const auto &a : *tie_.coarse_terms(sl[s])) {
                    const auto *tj = tie_.coarse_terms(j);
                    if (!tj) { put(a.q, j); put(j, a.q); }
                    else for (const auto &b : *tj) { put(a.q, b.q); put(b.q, a.q); }
                }
        for (int p = 0; p < nqn; p++) {
            if (!dirty[(size_t)p]) continue;
            auto &row = c_rows_[(size_t)p];
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
        }
    }

    c_nptr_.assign((size_t)nqn + 1, 0);
    c_bptr_.resize((size_t)nqn + 1);
    c_bptr_[0] = 0;
    for (int p = 0; p < nqn; p++) {
        c_nptr_[p + 1] = c_nptr_[p] + (long long)c_rows_[p].size();
        c_bptr_[p + 1] = (std::ptrdiff_t)c_nptr_[p + 1];
    }
    const long long nblk = c_nptr_[nqn];
    coarse_nq_ = 3 * nqn;
    c_bcol_.resize((size_t)nblk);
    auto fill_bcol = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t p = lo; p < hi; p++) {
            const int len = (int)c_rows_[(size_t)p].size();
            const int *rw = c_rows_[(size_t)p].data();
            const std::ptrdiff_t bo = c_bptr_[(size_t)p];
            for (int k = 0; k < len; k++) c_bcol_[(size_t)(bo + k)] = rw[k];
        }
    };
    if (use_spin_ && nqn >= 2048) fsspin::prange(nqn, fill_bcol);
    else fill_bcol(0, nqn);

    c_qlo_.resize((size_t)E);
    c_qhi_.resize((size_t)E);
    auto fill_qbounds = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t e = lo; e < hi; e++) {
            int a0 = nqn, a1 = -1;
            for (int k = c_eptr_[(size_t)e]; k < c_eptr_[(size_t)e + 1]; k++) {
                a0 = std::min(a0, c_elist_[(size_t)k]);
                a1 = std::max(a1, c_elist_[(size_t)k]);
            }
            c_qlo_[(size_t)e] = a0; c_qhi_[(size_t)e] = a1;
        }
    };
    if (use_spin_ && E >= 4096) fsspin::prange(E, fill_qbounds);
    else fill_qbounds(0, E);

    // Precompute per-thread coarse element lists, diagonal block index, and direct element-to-BSR block map!
    c_tlo_.resize((size_t)nt_ + 1);
    for (int t = 0; t <= nt_; t++) c_tlo_[(size_t)t] = (int)((long long)nqn * t / nt_);
    c_t_elems_.assign((size_t)nt_, {});
    auto fill_telems = [&](int t) {
        const int lo = c_tlo_[(size_t)t], hi = c_tlo_[(size_t)t + 1];
        auto &el = c_t_elems_[(size_t)t];
        el.reserve((size_t)(E / std::max(nt_, 1) + 256));
        for (int e = 0; e < E; e++) {
            const int a0 = c_qlo_[(size_t)e], a1 = c_qhi_[(size_t)e];
            if (a1 < lo || a0 >= hi || a1 < a0) continue;
            bool mine = false;
            for (int k = c_eptr_[(size_t)e]; k < c_eptr_[(size_t)e + 1]; k++) {
                if (c_elist_[(size_t)k] >= lo && c_elist_[(size_t)k] < hi) { mine = true; break; }
            }
            if (mine) el.push_back(e);
        }
    };
    if (use_spin_ && E >= 2048) fsspin::pfor(nt_, fill_telems);
    else for (int t = 0; t < nt_; t++) fill_telems(t);

    c_diag_b_.resize((size_t)nqn);
    auto fill_diagb = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t p = lo; p < hi; p++) {
            const auto &row = c_rows_[(size_t)p];
            const int dk = (int)(std::lower_bound(row.begin(), row.end(), (int)p) - row.begin());
            c_diag_b_[(size_t)p] = (int)(c_bptr_[(size_t)p] + dk);
        }
    };
    if (use_spin_ && nqn >= 2048) fsspin::prange(nqn, fill_diagb);
    else fill_diagb(0, nqn);

    c_plain_ = mc.slaves.empty() && !mc.has_transform;
    if (c_plain_) {
        c_e2b_.resize(16 * (size_t)E);
        auto fill_e2b = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t e = lo; e < hi; e++) {
                int qn4[4];
                for (int a = 0; a < 4; a++) qn4[a] = mc.qn[mc.tets[4 * (size_t)e + a]];
                int *dst = &c_e2b_[16 * (size_t)e];
                for (int a = 0; a < 4; a++) {
                    const int pa = qn4[a];
                    const auto &row = c_rows_[(size_t)pa];
                    const int len = (int)row.size(), *rw = row.data();
                    const int rbase = (int)c_bptr_[(size_t)pa];
                    for (int b = 0; b < 4; b++) {
                        const int qb = qn4[b];
                        int k = 0;
                        if (len <= 64) for (int z = 0; z < len; z++) k += (rw[z] < qb);
                        else k = (int)(std::lower_bound(row.begin(), row.end(), qb) - row.begin());
                        dst[4 * a + b] = rbase + k;
                    }
                }
            }
        };
        if (use_spin_ && E >= 2048) fsspin::prange(E, fill_e2b);
        else fill_e2b(0, E);
    } else {
        c_e2b_.clear();
    }
    coarse_pat_ready_ = true;
    c_grp_ready_ = false;
    if (trace) {
        const double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "  [PRE] init_coarse_pattern=%.2fms (nqn=%d E=%d nblk=%lld)\n", ms, nqn, E, nblk);
    }
}

void NlSolidProblem::build_coarse_groups(const std::vector<char> &sfix) const
{
    if (c_grp_ready_ && c_grp_step_ == cur_step_ && c_grp_sfix_ptr_ == sfix.data() && c_grp_sfix_sz_ == sfix.size())
        return;
    c_t_fast_svk_.assign((size_t)nt_, {});
    c_t_fast_nh_.assign((size_t)nt_, {});
    c_t_law_.assign((size_t)nt_, {});
    c_t_gen_.assign((size_t)nt_, {});
    c_t_ani_.assign((size_t)nt_, {});
    c_t_pl_.assign((size_t)nt_, {});
    c_t_pl_at_.assign((size_t)nt_, {});
    std::vector<const float *> pl_at; // an element on the edge of two slices is in both, either will do
    if (m_.has_plastic && !simd_layout_dirty_)
        for (const ThreadSlice &sl : slices_)
            for (const SimdGroup &gr : sl.groups) {
                if (!gr.is_pl || gr.is_curv || gr.n_el == 0) continue;
                pl_at.resize((size_t)m_.n_elems, nullptr);
                for (int i = 0; i < gr.n_el; i++)
                    pl_at[(size_t)gr.elems[(size_t)i]] = gr.st8.data() + (size_t)(i / 8) * (gr.pl_small ? 54 : 116) * 8 + (size_t)(i % 8);
            }
    const int *e2b_all = c_e2b_.data();
    auto build_t = [&](int t) {
        const int lo = c_tlo_[(size_t)t], hi = c_tlo_[(size_t)t + 1];
        const std::ptrdiff_t b_lo = c_bptr_[(size_t)lo], b_hi = c_bptr_[(size_t)hi];
        CoarseSvkGroup &svk = c_t_fast_svk_[(size_t)t];
        CoarseNhGroup &nh = c_t_fast_nh_[(size_t)t], &law = c_t_law_[(size_t)t], &pl = c_t_pl_[(size_t)t];
        std::vector<int> &gen = c_t_gen_[(size_t)t];
        const auto &elist = c_t_elems_[(size_t)t];
        for (int e : elist) {
            const bool ani_e = aniso_ && aniso_->row_of(e, 0) >= 0;
            if (law_ && law_->index_of(e) >= 0) law.elems.push_back(e);
            if (law_only(e)) continue;
            if (elem_is_curv_[(size_t)e] != 0 && !ani_e) { gen.push_back(e); continue; }
            const int *t10 = &m_.tets[10 * (size_t)e];
            // After fix_bsr overwrites fixed coarse DOFs, straight tet4 is mathematically identical to exact
            // P_free^T K_10 P_free whenever no fixed mid-side DOF touches a free corner endpoint in that component.
            bool exact_tet4_ok = true;
            for (int q = 0; q < 6 && exact_tet4_ok; q++) {
                const int pm = m_.qn[t10[4 + q]];
                if (pm < 0) continue;
                const char *fm = &sfix[3 * (size_t)pm];
                if (!(fm[0] | fm[1] | fm[2])) continue;
                const int pa = m_.qn[t10[EDGE_I[q]]], pb = m_.qn[t10[EDGE_J[q]]];
                const char *fa = (pa >= 0) ? &sfix[3 * (size_t)pa] : nullptr;
                const char *fb = (pb >= 0) ? &sfix[3 * (size_t)pb] : nullptr;
                for (int i = 0; i < 3; i++) {
                    if (fm[i] && ((fa && !fa[i]) || (fb && !fb[i]))) { exact_tet4_ok = false; break; }
                }
            }
            if (!exact_tet4_ok) { gen.push_back(e); continue; }
            if (ani_e) { c_t_ani_[(size_t)t].push_back(e); continue; }
            const int mi = m_.single_material ? 0 : m_.elem_mat[e];
            if (m_.materials[mi].has_plastic && !pl_at.empty() && pl_at[(size_t)e]) {
                pl.elems.push_back(e);
                c_t_pl_at_[(size_t)t].push_back(pl_at[(size_t)e]);
                continue;
            }
            if (m_.materials[mi].has_plastic || (!m_.materials[mi].is_hyperelastic && cur_nlgeom_ && has_eig_ && !eig_svk_.empty())) {
                gen.push_back(e); continue;
            }
            if (!m_.materials[mi].is_hyperelastic) svk.elems.push_back(e);
            else nh.elems.push_back(e);
        }
        svk.n_el = (int)svk.elems.size();
        svk.nb8 = (svk.n_el + 7) / 8;
        if (svk.n_el > 0) {
            svk.ji8.resize((size_t)svk.nb8 * 9 * 8);
            svk.wl8.resize((size_t)svk.nb8 * 8);
            svk.wm8.resize((size_t)svk.nb8 * 8);
            svk.e2b.resize((size_t)svk.n_el * 16);
            svk.rmask.resize((size_t)svk.n_el);
            for (int b = 0; b < svk.nb8; b++) {
                const int e_pad = svk.elems[(size_t)(8 * b)];
                for (int l = 0; l < 8; l++) {
                    const int idx = 8 * b + l;
                    const bool valid = idx < svk.n_el;
                    const int e = valid ? svk.elems[(size_t)idx] : e_pad;
                    const double *ji = &m_.jinv[36 * (size_t)e];
                    for (int k = 0; k < 9; k++)
                        svk.ji8[((size_t)b * 9 + k) * 8 + l] = (float)(0.25 * (ji[k] + ji[9 + k] + ji[18 + k] + ji[27 + k]));
                    const double *wd = &m_.wdet[4 * (size_t)e];
                    const double wtot = wd[0] + wd[1] + wd[2] + wd[3];
                    double lam, mu;
                    m_.elem_lame(e, lam, mu);
                    svk.wl8[(size_t)b * 8 + l] = valid ? (float)(wtot * lam) : 0.0f;
                    svk.wm8[(size_t)b * 8 + l] = valid ? (float)(wtot * mu) : 0.0f;
                    if (valid) {
                        const int *eb = e2b_all + 16 * (size_t)e;
                        std::memcpy(&svk.e2b[16 * (size_t)idx], eb, 16 * sizeof(int));
                        uint8_t rm = 0;
                        for (int a = 0; a < 4; a++)
                            if (eb[4 * a] >= b_lo && eb[4 * a] < b_hi) rm |= (uint8_t)(1u << a);
                        svk.rmask[(size_t)idx] = rm;
                    }
                }
            }
        }
        for (CoarseNhGroup *gr : {&nh, &law, &pl}) {
            gr->n_el = (int)gr->elems.size();
            gr->nb8 = (gr->n_el + 7) / 8;
            gr->e2b.resize((size_t)gr->n_el * 16);
            gr->rmask.resize((size_t)gr->n_el);
            for (int idx = 0; idx < gr->n_el; idx++) {
                const int e = gr->elems[(size_t)idx];
                const int *eb = e2b_all + 16 * (size_t)e;
                std::memcpy(&gr->e2b[16 * (size_t)idx], eb, 16 * sizeof(int));
                uint8_t rm = 0;
                for (int a = 0; a < 4; a++)
                    if (eb[4 * a] >= b_lo && eb[4 * a] < b_hi) rm |= (uint8_t)(1u << a);
                gr->rmask[(size_t)idx] = rm;
            }
        }
        for (int &e : law.elems) e = law_->index_of(e);
    };
    if (use_spin_) fsspin::pfor(nt_, build_t);
    else {
#pragma omp parallel num_threads(nt_)
        build_t(omp_get_thread_num());
    }
    c_grp_ready_ = true;
    c_grp_ver_++;
    c_grp_step_ = cur_step_;
    c_grp_sfix_ptr_ = sfix.data();
    c_grp_sfix_sz_ = sfix.size();
}

// K_c <- T'K_c T on the assembled coarse matrix. get(p, k, b) takes block k of row p out, add(p, k, b) adds to it.
template <class Get, class Add> void NlSolidProblem::coarse_tie_galerkin(Get &&get, Add &&add) const
{
    struct Blk { int i, j; double v[9]; };
    std::vector<Blk> moved;
    auto find = [&](int i, int j) {
        const auto &row = c_rows_[(size_t)i];
        return (int)(std::lower_bound(row.begin(), row.end(), j) - row.begin());
    };
    auto take = [&](int i, int j, int k) {
        Blk b;
        b.i = i; b.j = j;
        get(i, k, b.v);
        for (double v : b.v) if (v != 0.0) { moved.push_back(b); return; }
    };
    for (int s : tie_.coarse_slaves()) {
        const auto &row = c_rows_[(size_t)s];
        for (int k = 0; k < (int)row.size(); k++) {
            const int j = row[(size_t)k];
            take(s, j, k);
            if (!tie_.coarse_terms(j)) take(j, s, find(j, s));
        }
    }
    TieExact::Term one;
    one.w[0] = one.w[1] = one.w[2] = 1.0;
    for (const Blk &b : moved) {
        const auto *ti = tie_.coarse_terms(b.i), *tj = tie_.coarse_terms(b.j);
        one.q = ti ? b.j : b.i; // at most one of the two is no slave
        const TieExact::Term *pi = ti ? ti->data() : &one, *pj = tj ? tj->data() : &one;
        const size_t ni = ti ? ti->size() : 1, nj = tj ? tj->size() : 1;
        for (size_t x = 0; x < ni; x++)
            for (size_t y = 0; y < nj; y++) {
                double v[9];
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) v[3 * r + c] = pi[x].w[r] * b.v[3 * r + c] * pj[y].w[c];
                add(pi[x].q, find(pi[x].q, pj[y].q), v);
            }
    }
}

void NlSolidProblem::ensure_coarse_csr() const
{
    if (coarse_csr_ready_) return;
    const int nqn = coarse_nq_ / 3;
    const long long nz = 9 * c_nptr_[(size_t)nqn];
    c_ptr_.resize((size_t)coarse_nq_ + 1);
    c_col_.resize((size_t)nz);
    auto fill_csr = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t p = lo; p < hi; p++) {
            const int len = (int)c_rows_[(size_t)p].size();
            const int *rw = c_rows_[(size_t)p].data();
            const long long base0 = 9 * c_nptr_[(size_t)p];
            for (int i = 0; i < 3; i++) {
                const int base = (int)base0 + i * 3 * len;
                c_ptr_[(size_t)(3 * p + i)] = base;
                int *cp = &c_col_[(size_t)base];
                for (int k = 0; k < len; k++) {
                    const int c3 = 3 * rw[k];
                    cp[3 * k] = c3; cp[3 * k + 1] = c3 + 1; cp[3 * k + 2] = c3 + 2;
                }
            }
        }
    };
    if (use_spin_ && nqn >= 2048) fsspin::prange(nqn, fill_csr);
    else fill_csr(0, nqn);
    c_ptr_[(size_t)coarse_nq_] = (int)nz;
    coarse_csr_ready_ = true;
}

void NlSolidProblem::coarse_ke12(int e, const std::vector<char> &sfix, bool include_geo, bool spd_fallback, bool fast_1gp, double kc[144]) const
{
    if (compact_state_) {
        GpState loc_st[4];
        NhGpCache loc_nh[4];
        if (has_eig_ && !m_.materials[(size_t)gp::mat_of(m_, e)].is_hyperelastic) eig_tan_elem_state(e, u_cur_nodes_.data(), loc_st);
        else {
            eval_elem_gp_state(m_, u_cur_nodes_.data(), e, cur_nlgeom_, elem_is_curv_[e] != 0, loc_st, loc_nh, cur_pert_lin_buckle_);
            mip_elem(e, loc_st);
        }
        const int mi = m_.single_material ? 0 : m_.elem_mat[e];
        compute_coarse_ke12(m_, dN4_, loc_st, m_.materials[mi].is_hyperelastic ? loc_nh : nullptr, nullptr, nullptr, sfix, e,
                            cur_nlgeom_, include_geo, spd_fallback, kc, fast_1gp);
    } else {
        ElemGp loc;
        const PlasticGpCache *epc;
        const GpState *est = elem_gp(e, loc, &epc);
        compute_coarse_ke12(m_, dN4_, est,
                            nh_cache_valid_ ? &nh_cache_[4 * (size_t)e] : nullptr,
                            epc,
                            eig_svk_.empty() ? nullptr : &eig_svk_[4 * (size_t)e],
                            sfix, e, cur_nlgeom_, include_geo, spd_fallback, kc, fast_1gp);
    }
}

Csr NlSolidProblem::assemble_coarse_tangent(const Coarse &co, bool spd_fallback) const
{
    ensure_host_tangent();
    set_coarse_levers(co);
    init_coarse_pattern(co);
    ensure_coarse_csr();
    const Model &mc = co.mc;
    const int nqn = mc.nq_nodes, E = mc.n_elems;
    const auto &sfix = bc_fixed();
    const bool include_geo = cur_nlgeom_ && !spd_fallback;

    Csr K;
    K.n = coarse_nq_;
    K.ptr = c_ptr_;
    K.col = c_col_;
    K.val.assign(c_col_.size(), 0.0);

    auto scatter_t = [&](int me, int nt) {
        const int lo = (int)((long long)nqn * me / nt), hi = (int)((long long)nqn * (me + 1) / nt);
        double kc[144], blk[9];
        Term tm[4][2];
        int ntm[4];
        for (int e = 0; e < E; e++) {
            if (c_qhi_[e] < lo || c_qlo_[e] >= hi) continue;
            bool mine = false;
            for (int k = c_eptr_[e]; k < c_eptr_[e + 1]; k++)
                mine |= (c_elist_[k] >= lo && c_elist_[k] < hi);
            if (!mine || (!spd_fallback && law_only(e))) continue; // law_ assembles its own

            coarse_ke12(e, sfix, include_geo, spd_fallback, false, kc);

            bool plain = !mc.has_transform;
            for (int a = 0; a < 4; a++) {
                ntm[a] = terms_of(mc, mc.tets[4 * (size_t)e + a], tm[a]);
                plain &= (ntm[a] == 1);
            }
            if (plain) {
                for (int a = 0; a < 4; a++) {
                    const int pa = tm[a][0].q;
                    if (pa < lo || pa >= hi) continue;
                    const std::vector<int> &row = c_rows_[pa];
                    const int len = (int)row.size(), *rw = row.data();
                    double *v0 = &K.val[9 * (size_t)c_nptr_[pa]];
                    const double *ka0 = &kc[12 * (3 * a)], *ka1 = ka0 + 12, *ka2 = ka1 + 12;
                    for (int b = 0; b < 4; b++) {
                        const int qb = tm[b][0].q;
                        int k = 0;
                        if (len <= 64) for (int z = 0; z < len; z++) k += (rw[z] < qb);
                        else k = (int)(std::lower_bound(row.begin(), row.end(), qb) - row.begin());
                        const int b3 = 3 * b, k3 = 3 * k;
                        v0[k3] += ka0[b3]; v0[k3 + 1] += ka0[b3 + 1]; v0[k3 + 2] += ka0[b3 + 2];
                        v0[3 * len + k3] += ka1[b3]; v0[3 * len + k3 + 1] += ka1[b3 + 1]; v0[3 * len + k3 + 2] += ka1[b3 + 2];
                        v0[6 * len + k3] += ka2[b3]; v0[6 * len + k3 + 1] += ka2[b3 + 1]; v0[6 * len + k3 + 2] += ka2[b3 + 2];
                    }
                }
            } else {
                for (int a = 0; a < 4; a++)
                    for (int ta = 0; ta < ntm[a]; ta++) {
                        const int pa = tm[a][ta].q;
                        if (pa < lo || pa >= hi) continue;
                        const std::vector<int> &row = c_rows_[pa];
                        const int len = (int)row.size(), *rw = row.data();
                        double *v0 = &K.val[9 * (size_t)c_nptr_[pa]];
                        for (int b = 0; b < 4; b++)
                            for (int tb = 0; tb < ntm[b]; tb++) {
                                term_block_nl(mc, kc, 12, a, tm[a][ta], b, tm[b][tb], blk);
                                const int qb = tm[b][tb].q;
                                int k = 0;
                                if (len <= 64) for (int z = 0; z < len; z++) k += (rw[z] < qb);
                                else k = (int)(std::lower_bound(row.begin(), row.end(), qb) - row.begin());
                                for (int i = 0; i < 3; i++)
                                    for (int j = 0; j < 3; j++) v0[i * 3 * len + 3 * k + j] += blk[3 * i + j];
                            }
                    }
            }
        }
    };
    if (use_spin_) {
        auto g = [&](int me) { scatter_t(me, nt_); };
        fsspin::pfor(nt_, g);
    } else {
#pragma omp parallel num_threads(nt_)
        scatter_t(omp_get_thread_num(), omp_get_num_threads());
    }

    // Scatter contributor coarse Galerkin blocks (P^T K_c P) into CSR
    if (!contributors_.empty()) {
        auto add_csr_blk = [&](int ci, int cj, const double *blk_in) {
            if (ci < 0 || ci >= nqn || cj < 0 || cj >= nqn) return;
            const auto &row = c_rows_[(size_t)ci];
            auto it = std::lower_bound(row.begin(), row.end(), cj);
            if (it == row.end() || *it != cj) return;
            double rot[9];
            const double *blk = blk_in;
            if (mc.has_transform) {
                rot_blk_nl(&mc.node_Q[9 * (size_t)ci], blk_in, &mc.node_Q[9 * (size_t)cj], rot);
                blk = rot;
            }
            const int len = (int)row.size();
            const int k = (int)(it - row.begin());
            double *v0 = &K.val[9 * (size_t)c_nptr_[(size_t)ci]];
            const int k3 = 3 * k;
            v0[k3] += blk[0]; v0[k3 + 1] += blk[1]; v0[k3 + 2] += blk[2];
            v0[3 * len + k3] += blk[3]; v0[3 * len + k3 + 1] += blk[4]; v0[3 * len + k3 + 2] += blk[5];
            v0[6 * len + k3] += blk[6]; v0[6 * len + k3 + 1] += blk[7]; v0[6 * len + k3 + 2] += blk[8];
        };
        for (const auto &c : contributors_) {
            if (c->has_coarse_coupling()) c->assemble_coarse(co, spd_fallback, add_csr_blk);
        }
    }
    if (tie_on_) {
        auto at = [&](int p, int k, int i) { return &K.val[9 * (size_t)c_nptr_[(size_t)p] + 3 * ((size_t)i * c_rows_[(size_t)p].size() + (size_t)k)]; };
        coarse_tie_galerkin(
            [&](int p, int k, double *b) { for (int i = 0; i < 3; i++) { double *v = at(p, k, i); for (int j = 0; j < 3; j++) { b[3 * i + j] = v[j]; v[j] = 0.0; } } },
            [&](int p, int k, const double *b) { for (int i = 0; i < 3; i++) { double *v = at(p, k, i); for (int j = 0; j < 3; j++) v[j] += b[3 * i + j]; } });
    }

    Vec dg((size_t)K.n, 0.0);
    auto calc_dg = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) -> double {
        double s = 0.0;
        for (std::ptrdiff_t r = lo; r < hi; r++) {
            const int p = (int)(r / 3), i = (int)(r % 3);
            const int dk = c_diag_b_[(size_t)p] - (int)c_bptr_[(size_t)p];
            dg[(size_t)r] = K.val[(size_t)(K.ptr[(size_t)r] + 3 * dk + i)];
            s += std::fabs(dg[(size_t)r]);
        }
        return s;
    };
    double mean = (use_spin_ && K.n >= 4096) ? fsspin::preduce_sum(K.n, calc_dg) : calc_dg(0, K.n);
    mean = (K.n > 0 && mean > 0.0) ? (mean / K.n) : 1.0;
    std::vector<char> off((size_t)K.n, 0);
    auto fill_off = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t r = lo; r < hi; r++) off[(size_t)r] = mc.fixed[(size_t)r] || dg[(size_t)r] == 0.0;
    };
    if (use_spin_ && K.n >= 4096) fsspin::prange(K.n, fill_off);
    else fill_off(0, K.n);
    auto fix_csr = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t r = lo; r < hi; r++) {
            for (int k = K.ptr[(size_t)r]; k < K.ptr[(size_t)r + 1]; k++) {
                if (off[(size_t)r]) K.val[(size_t)k] = (K.col[(size_t)k] == (int)r) ? mean : 0.0;
                else if (off[(size_t)K.col[(size_t)k]]) K.val[(size_t)k] = 0.0;
            }
            if (spd_fallback && !off[(size_t)r]) {
                const int p = (int)(r / 3), i = (int)(r % 3);
                const int dk = c_diag_b_[(size_t)p] - (int)c_bptr_[(size_t)p];
                const int diag_idx = K.ptr[(size_t)r] + 3 * dk + i;
                if (K.val[(size_t)diag_idx] < 1e-6 * mean) K.val[(size_t)diag_idx] = 1e-6 * mean;
            }
        }
    };
    if (use_spin_ && K.n >= 4096) fsspin::prange(K.n, fix_csr);
    else fix_csr(0, K.n);
    return K;
}

bool NlSolidProblem::assemble_coarse_bsr_tangent(const Coarse &co, bool spd_fallback, Bsr3 &B) const
{
    set_coarse_levers(co);
    const char *tr_env = std::getenv("FS_NL_TRACE");
    const bool trace = (tr_env && std::atoi(tr_env) >= 2);
    auto clk = []() { return std::chrono::steady_clock::now(); };
    auto ms_of = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return 1e3 * std::chrono::duration<double>(b - a).count();
    };
    const auto ta0 = trace ? clk() : std::chrono::steady_clock::time_point{};
    init_coarse_pattern(co);
    const auto ta1 = trace ? clk() : std::chrono::steady_clock::time_point{};
    const Model &mc = co.mc;
    const int nqn = mc.nq_nodes;
    const auto &sfix = bc_fixed();
    const bool include_geo = cur_nlgeom_ && !spd_fallback;

    B.n = 3 * nqn;
    B.nb = nqn;
    B.bptr = c_bptr_;
    B.bcol = c_bcol_;
    const std::ptrdiff_t nblk = B.bptr[nqn];
    B.bval.reset(new float[9 * (size_t)nblk]);
    B.dinv.resize((size_t)B.n);
    const auto ta2 = trace ? clk() : std::chrono::steady_clock::time_point{};

    // Accumulate directly into B.bval per thread row range
    Vec dg((size_t)B.n, 0.0);
    float *bval = B.bval.get();
    const int *e2b_all = c_plain_ ? c_e2b_.data() : nullptr;
    const int *diag_b = c_diag_b_.data();
    bool on_card = false; // the elements of the fast lists are in bval
#ifdef FS_NL_HAVE_SIMD
    if (e2b_all) build_coarse_groups(sfix);
    if (e2b_all && dev_ && dev_tan_ && !spd_fallback) {
        std::vector<const std::vector<int> *> fast;
        bool all = true;
        for (size_t t = 0; t < (size_t)nt_; t++) {
            all = all && c_t_law_[t].elems.empty() && c_t_ani_[t].empty();
            fast.push_back(&c_t_fast_svk_[t].elems);
            fast.push_back(&c_t_fast_nh_[t].elems);
            fast.push_back(&c_t_pl_[t].elems);
        }
        on_card = all && dev_->coarse(fast, c_e2b_.data(), c_grp_ver_, (size_t)nblk, bval);
    }
#endif
    if (!on_card) ensure_host_tangent();
    const auto ta3 = trace ? clk() : std::chrono::steady_clock::time_point{};
    const float *avg_svk = (compact_state_ && !elem_avg_svk_.empty()) ? elem_avg_svk_.data() : nullptr;
    const float *avg_nh = (compact_state_ && !elem_avg_nh_.empty()) ? elem_avg_nh_.data() : nullptr;
    double mean_acc = 0.0;
    std::vector<double> tm_mem((size_t)nt_, 0.0), tm_svk((size_t)nt_, 0.0), tm_nh((size_t)nt_, 0.0), tm_gen((size_t)nt_, 0.0);
    auto scatter_bsr = [&](int me) -> double {
        const auto ts0 = trace ? clk() : std::chrono::steady_clock::time_point{};
        const int lo = c_tlo_[(size_t)me], hi = c_tlo_[(size_t)me + 1];
        const std::ptrdiff_t b_lo = B.bptr[(size_t)lo], b_hi = B.bptr[(size_t)hi];
        if (!on_card) std::memset(bval + 9 * (size_t)b_lo, 0, 9 * (size_t)(b_hi - b_lo) * sizeof(float));
        const auto ts1 = trace ? clk() : std::chrono::steady_clock::time_point{};
        if (trace) tm_mem[(size_t)me] = ms_of(ts0, ts1);
        double kc[144], blk_sc[9];
        Term tm[4][2];
        int ntm[4];
        auto add_plain = [&](int e) { // kc -> this thread's rows
            const int *eb_e = e2b_all + 16 * (size_t)e;
            for (int a = 0; a < 4; a++) {
                const int *eb = eb_e + 4 * a;
                if (eb[0] < b_lo || eb[0] >= b_hi) continue;
                const double *ka0 = &kc[12 * (3 * a)], *ka1 = ka0 + 12, *ka2 = ka1 + 12;
                for (int b = 0; b < 4; b++) {
                    float *dst = bval + 9 * (size_t)eb[b];
                    const int b3 = 3 * b;
                    dst[0] += (float)ka0[b3];     dst[1] += (float)ka0[b3 + 1]; dst[2] += (float)ka0[b3 + 2];
                    dst[3] += (float)ka1[b3];     dst[4] += (float)ka1[b3 + 1]; dst[5] += (float)ka1[b3 + 2];
                    dst[6] += (float)ka2[b3];     dst[7] += (float)ka2[b3 + 1]; dst[8] += (float)ka2[b3 + 2];
                }
            }
        };
        auto scatter_plain_scalar = [&](int e) {
            coarse_ke12(e, sfix, include_geo, spd_fallback, elem_is_curv_[e] == 0, kc);
            double kd[144];
            if (aniso_ && aniso_->coarse_ke12(e, false, elem_is_curv_[e] == 0, kd))
                for (int k = 0; k < 144; k++) kc[k] += kd[k];
            add_plain(e);
        };
        if (e2b_all) {
#ifdef FS_NL_HAVE_SIMD
            // 1. Vectorized 8-wide AVX2 FP32 affine all-free SVK / linear elements
            const CoarseSvkGroup &gsvk = c_t_fast_svk_[(size_t)me];
            if (gsvk.nb8 > 0 && !on_card) {
                const fs_v8f *jip = reinterpret_cast<const fs_v8f *>(gsvk.ji8.data());
                const fs_v8f *wlp = reinterpret_cast<const fs_v8f *>(gsvk.wl8.data());
                const fs_v8f *wmp = reinterpret_cast<const fs_v8f *>(gsvk.wm8.data());
                const int *el = gsvk.elems.data();
                const int *e2b = gsvk.e2b.data();
                const uint8_t *rmask = gsvk.rmask.data();
                fs_v8f blk[10][9];
                for (int b8 = 0; b8 < gsvk.nb8; b8++) {
                    const int nv = (b8 + 1 < gsvk.nb8) ? 8 : (gsvk.n_el - 8 * b8);
                    fs_v8f Fv[9], wSv[6];
                    if (cur_nlgeom_) {
                        if (avg_svk) {
                            const float *sp[8];
                            for (int l = 0; l < 8; l++) sp[l] = avg_svk + 15 * (size_t)el[(l < nv) ? (8 * b8 + l) : (8 * b8)];
                            for (int k = 0; k < 9; k++)
                                Fv[k] = fs_v8f{sp[0][k], sp[1][k], sp[2][k], sp[3][k], sp[4][k], sp[5][k], sp[6][k], sp[7][k]};
                            if (include_geo) {
                                for (int k = 0; k < 6; k++)
                                    wSv[k] = fs_v8f{sp[0][9+k], sp[1][9+k], sp[2][9+k], sp[3][9+k], sp[4][9+k], sp[5][9+k], sp[6][9+k], sp[7][9+k]};
                            }
                        } else {
                            float fa[9][8], wsa[6][8];
                            for (int l = 0; l < 8; l++) {
                                const int e = el[(l < nv) ? (8 * b8 + l) : (8 * b8)];
                                const double *wd = &m_.wdet[4 * (size_t)e];
                                double fm[9] = {0}, wsm[6] = {0};
                                ElemGp loc;
                                const GpState *est = elem_gp(e, loc);
                                for (int q = 0; q < 4; q++) {
                                    const GpState &st = est[q];
                                    for (int k = 0; k < 9; k++) fm[k] += 0.25 * st.F[k];
                                    if (include_geo) for (int k = 0; k < 6; k++) wsm[k] += wd[q] * st.S[k];
                                }
                                for (int k = 0; k < 9; k++) fa[k][l] = (float)fm[k];
                                if (include_geo) for (int k = 0; k < 6; k++) wsa[k][l] = (float)wsm[k];
                            }
                            for (int k = 0; k < 9; k++) Fv[k] = *reinterpret_cast<const fs_v8f *>(fa[k]);
                            if (include_geo) for (int k = 0; k < 6; k++) wSv[k] = *reinterpret_cast<const fs_v8f *>(wsa[k]);
                        }
                    }
                    fs_nl_coarse_svk_b8f(jip + (size_t)b8 * 9, wlp[b8], wmp[b8], Fv, wSv,
                                         cur_nlgeom_ ? 1 : 0, include_geo ? 1 : 0, blk);
                    nl_scatter_coarse_blk10_f32(blk, nv, e2b + 16 * (size_t)(8 * b8), rmask + (size_t)(8 * b8), bval);
                }
            }
            const auto ts2 = trace ? clk() : std::chrono::steady_clock::time_point{};
            if (trace) tm_svk[(size_t)me] = ms_of(ts1, ts2);
            // 2. Vectorized 8-wide AVX2 FP32 spatial affine all-free Neo-Hookean elements
            const CoarseNhGroup &gnh = c_t_fast_nh_[(size_t)me];
            if (gnh.nb8 > 0 && !on_card) {
                if (!spd_fallback && avg_nh) {
                    const int *el = gnh.elems.data();
                    const int *e2b = gnh.e2b.data();
                    const uint8_t *rmask = gnh.rmask.data();
                    fs_v8f blk[10][9];
                    for (int b8 = 0; b8 < gnh.nb8; b8++) {
                        const int nv = (b8 + 1 < gnh.nb8) ? 8 : (gnh.n_el - 8 * b8);
                        const float *sp[8];
                        for (int l = 0; l < 8; l++) sp[l] = avg_nh + 17 * (size_t)el[(l < nv) ? (8 * b8 + l) : (8 * b8)];
                        fs_v8f stv[17];
                        for (int k = 0; k < 17; k++)
                            stv[k] = fs_v8f{sp[0][k], sp[1][k], sp[2][k], sp[3][k], sp[4][k], sp[5][k], sp[6][k], sp[7][k]};
                        fs_nl_coarse_nh_b8f(stv, blk);
                        nl_scatter_coarse_blk10_f32(blk, nv, e2b + 16 * (size_t)(8 * b8), rmask + (size_t)(8 * b8), bval);
                    }
                } else {
                    for (int e : gnh.elems) scatter_plain_scalar(e);
                }
            }
            const auto ts3 = trace ? clk() : std::chrono::steady_clock::time_point{};
            if (trace) tm_nh[(size_t)me] = ms_of(ts2, ts3);
            // What the general laws add to the kernel part of their elements, or all of it. The kernel part alone is positive definite.
            const CoarseNhGroup &glaw = c_t_law_[(size_t)me];
            if (spd_fallback && law_ && law_->full()) for (int i : glaw.elems) scatter_plain_scalar(law_->element(i));
            for (int b8 = 0; b8 < (spd_fallback ? 0 : glaw.nb8); b8++) {
                const int *el = &glaw.elems[(size_t)(8 * b8)], nv = std::min(8, glaw.n_el - 8 * b8);
                fs_v8f blk[10][9] = {}, all[144] = {}, b[4][3] = {}, kv = {};
                bool vol = false;
                for (int l = 0; l < nv; l++) {
                    const float k = law_->coarse_volume(el[l]);
                    reinterpret_cast<float *>(&kv)[l] = k;
                    vol |= k != 0.0f;
                    law_->tangent_of(el[l], reinterpret_cast<float *>(all) + l, 8);
                }
                for (int g = 0; g < 4; g++) {
                    const fs_v8f *st = all + 36 * g;
                    fs_nl_coarse_gen_b8f(st, blk);
                    if (!vol) continue;
                    fs_v8f h[4][3], w = {}; // the volume change of the element, a point weighs 1/24 of the reference tetrahedron
                    fs_nl_coarse_grads_b8f(st, h);
                    const fs_v8f det = st[0] * (st[4] * st[8] - st[5] * st[7]) - st[1] * (st[3] * st[8] - st[5] * st[6]) +
                                       st[2] * (st[3] * st[7] - st[4] * st[6]);
                    for (int l = 0; l < nv; l++)
                        reinterpret_cast<float *>(&w)[l] = 1.0f / (24.0f * reinterpret_cast<const float *>(&det)[l]);
                    for (int a = 0; a < 4; a++) for (int i = 0; i < 3; i++) b[a][i] += w * h[a][i];
                }
                if (vol) {
                    int idx = 0;
                    for (int a = 0; a < 4; a++)
                        for (int q = a; q < 4; q++, idx++)
                            for (int i = 0; i < 3; i++)
                                for (int j = 0; j < 3; j++) blk[idx][3 * i + j] += kv * b[a][i] * b[q][j];
                }
                nl_scatter_coarse_blk10_f32(blk, nv, &glaw.e2b[16 * (size_t)(8 * b8)], &glaw.rmask[(size_t)(8 * b8)], bval);
            }
            // Isotropic plasticity: the tangent of the four points as the operator reads it
            const CoarseNhGroup &gpl = c_t_pl_[(size_t)me];
            const bool pl_packed = st8_is_tangent_ && !spd_fallback && !exact_scalar_tangent();
            if (!pl_packed && !on_card) for (int e : gpl.elems) scatter_plain_scalar(e);
            for (int b8 = 0; b8 < (pl_packed && !on_card ? gpl.nb8 : 0); b8++) {
                const float *const *at = &c_t_pl_at_[(size_t)me][(size_t)(8 * b8)];
                const int nv = std::min(8, gpl.n_el - 8 * b8);
                fs_v8f sp[4][29], blk[10][9];
                if (!cur_nlgeom_) {
                    fs_v8f v[54];
                    for (int l = 0; l < 8; l++) {
                        const float *s8 = at[l < nv ? l : 0];
                        for (int k = 0; k < 54; k++) reinterpret_cast<float *>(v + k)[l] = s8[8 * k];
                    }
                    for (int g = 0; g < 4; g++) nl_plastic_small_to_spatial(v, g, sp[g]);
                } else
                    for (int g = 0; g < 4; g++)
                        for (int k = 0; k < 29; k++) {
                            float *d = reinterpret_cast<float *>(&sp[g][k]);
                            for (int l = 0; l < 8; l++) d[l] = at[l < nv ? l : 0][8 * (29 * g + k)];
                        }
                if (!cur_nlgeom_) { // the gradients are those of the first point, the rest adds up
                    fs_v8f sum[17];
                    for (int k = 0; k < 17; k++) sum[k] = k < 9 ? sp[0][k] : sp[0][k] + sp[1][k] + sp[2][k] + sp[3][k];
                    fs_nl_coarse_nh_b8f(sum, blk);
                } else {
                    fs_nl_coarse_nh_b8f(sp[0], blk);
                    for (int g = 1; g < 4; g++) {
                        fs_v8f add[10][9];
                        fs_nl_coarse_nh_b8f(sp[g], add);
                        for (int i = 0; i < 10; i++) for (int k = 0; k < 9; k++) blk[i][k] += add[i][k];
                    }
                }
                for (int g = 0; g < 4; g++) fs_nl_coarse_plastic_b8f(sp[g], blk);
                nl_scatter_coarse_blk10_f32(blk, nv, &gpl.e2b[16 * (size_t)(8 * b8)], &gpl.rmask[(size_t)(8 * b8)], bval);
            }
            // 3. General fallback (curved elements or elements touching fixed DOFs)
            for (int e : c_t_gen_[(size_t)me]) scatter_plain_scalar(e);
            for (int e : c_t_ani_[(size_t)me]) {
                aniso_->coarse_ke12(e, true, elem_is_curv_[e] == 0, kc);
                add_plain(e);
            }
            const auto ts4 = trace ? clk() : std::chrono::steady_clock::time_point{};
            if (trace) tm_gen[(size_t)me] = ms_of(ts3, ts4);
#else
            for (int e : c_t_elems_[(size_t)me]) scatter_plain_scalar(e);
#endif
        } else {
            const auto &elist = c_t_elems_[(size_t)me];
            for (int e : elist) {
                if (!spd_fallback && law_only(e)) continue; // law_ assembles it
                coarse_ke12(e, sfix, include_geo, spd_fallback, elem_is_curv_[e] == 0, kc);
                for (int a = 0; a < 4; a++) ntm[a] = terms_of(mc, mc.tets[4 * (size_t)e + a], tm[a]);
                for (int a = 0; a < 4; a++)
                    for (int ta = 0; ta < ntm[a]; ta++) {
                        const int pa = tm[a][ta].q;
                        if (pa < lo || pa >= hi) continue;
                        const std::vector<int> &row = c_rows_[(size_t)pa];
                        const int len = (int)row.size(), *rw = row.data();
                        const std::ptrdiff_t rbase = B.bptr[(size_t)pa];
                        for (int b = 0; b < 4; b++)
                            for (int tb = 0; tb < ntm[b]; tb++) {
                                term_block_nl(mc, kc, 12, a, tm[a][ta], b, tm[b][tb], blk_sc);
                                const int qb = tm[b][tb].q;
                                int k = 0;
                                if (len <= 64) for (int z = 0; z < len; z++) k += (rw[z] < qb);
                                else k = (int)(std::lower_bound(row.begin(), row.end(), qb) - row.begin());
                                float *dst = bval + 9 * (size_t)(rbase + k);
                                for (int z = 0; z < 9; z++) dst[z] += (float)blk_sc[z];
                            }
                    }
            }
        }
        double lmean = 0.0;
        for (int p = lo; p < hi; p++) {
            const float *dk = bval + 9 * (size_t)diag_b[(size_t)p];
            dg[3 * p + 0] = (double)dk[0]; dg[3 * p + 1] = (double)dk[4]; dg[3 * p + 2] = (double)dk[8];
            lmean += std::fabs((double)dk[0]) + std::fabs((double)dk[4]) + std::fabs((double)dk[8]);
        }
        return lmean;
    };
    if (use_spin_) {
        std::vector<double> lm((size_t)nt_, 0.0);
        auto g = [&](int me) { lm[(size_t)me] = scatter_bsr(me); };
        fsspin::pfor(nt_, g);
        for (int t = 0; t < nt_; t++) mean_acc += lm[(size_t)t];
    } else {
        std::vector<double> lm((size_t)nt_, 0.0);
#pragma omp parallel num_threads(nt_)
        {
            const int me = omp_get_thread_num();
            lm[(size_t)me] = scatter_bsr(me);
        }
        for (int t = 0; t < nt_; t++) mean_acc += lm[(size_t)t];
    }

    // Scatter contributor coarse Galerkin blocks (P^T K_c P) into BSR3 and refresh touched diagonal entries
    if (!contributors_.empty()) {
        auto add_bsr_blk = [&](int ci, int cj, const double *blk_in) {
            if (ci < 0 || ci >= nqn || cj < 0 || cj >= nqn) return;
            const auto &row = c_rows_[(size_t)ci];
            auto it = std::lower_bound(row.begin(), row.end(), cj);
            if (it == row.end() || *it != cj) return;
            double rot[9];
            const double *blk = blk_in;
            if (mc.has_transform) {
                rot_blk_nl(&mc.node_Q[9 * (size_t)ci], blk_in, &mc.node_Q[9 * (size_t)cj], rot);
                blk = rot;
            }
            const std::ptrdiff_t pos = B.bptr[(size_t)ci] + (it - row.begin());
            float *dst = bval + 9 * (size_t)pos;
            for (int z = 0; z < 9; z++) dst[z] += (float)blk[z];
            if (ci == cj) {
                for (int i = 0; i < 3; i++) {
                    const double old_v = dg[3 * (size_t)ci + (size_t)i];
                    const double new_v = (double)dst[4 * i];
                    dg[3 * (size_t)ci + (size_t)i] = new_v;
                    mean_acc += std::fabs(new_v) - std::fabs(old_v);
                }
            }
        };
        for (const auto &c : contributors_) {
            if (e2b_all && c.get() == aniso_) continue; // is in the element matrices above
#ifdef FS_NL_HAVE_SIMD
            if (e2b_all && c.get() == law_) continue;
#endif
            if (!c->has_coarse_coupling()) continue;
            const int parts = c->coarse_parts();
            if (!use_spin_ || parts < 1024) { c->assemble_coarse(co, spd_fallback, add_bsr_blk); continue; }
            // Many parts: their blocks are made in parallel, a batch at a time, and added by the owners of the rows. Each
            // number is summed in the order of the parts, so the result is that of the loop above to the last bit.
            struct Blk { std::ptrdiff_t pos; int row, diag; float v[9]; };
            struct Chunk { std::vector<Blk> b; std::vector<double> d; };
            // With the card the last bits are its own anyway, and neighbouring parts are summed before they come here.
            const bool sums = dev_ != nullptr;
            const int size = sums ? 128 : 32, many = 4 * nt_;
            std::vector<Chunk> ch((size_t)many);
            for (int p0 = 0; p0 < parts; p0 += size * many) {
                std::atomic<int> next{0};
                auto make = [&](int) {
                    for (int k; (k = next.fetch_add(1)) < many;) {
                        Chunk &h = ch[(size_t)k];
                        h.b.clear();
                        h.d.clear();
                        const int lo = std::min(parts, p0 + k * size), hi = std::min(parts, lo + size);
                        if (lo >= hi) continue;
                        const auto put = [&](int ci, int cj, const double *blk) {
                            if (ci < 0 || ci >= nqn || cj < 0 || cj >= nqn) return;
                            const auto &row = c_rows_[(size_t)ci];
                            const auto it = std::lower_bound(row.begin(), row.end(), cj);
                            if (it == row.end() || *it != cj) return;
                            double rot[9];
                            if (mc.has_transform) {
                                rot_blk_nl(&mc.node_Q[9 * (size_t)ci], blk, &mc.node_Q[9 * (size_t)cj], rot);
                                blk = rot;
                            }
                            Blk b;
                            b.pos = B.bptr[(size_t)ci] + (it - row.begin());
                            b.row = ci;
                            b.diag = ci == cj ? (int)h.d.size() : -1;
                            if (ci == cj) h.d.resize(h.d.size() + 3);
                            for (int z = 0; z < 9; z++) b.v[z] = (float)blk[z];
                            h.b.push_back(b);
                        };
                        if (sums) c->assemble_coarse_sums(co, spd_fallback, lo, hi, put);
                        else c->assemble_coarse_part(co, spd_fallback, lo, hi, put);
                    }
                };
                fsspin::pfor(nt_, make);
                auto add = [&](int me) {
                    for (Chunk &h : ch)
                        for (const Blk &b : h.b) {
                            if ((b.row >> 4) % nt_ != me) continue;
                            float *dst = bval + 9 * (size_t)b.pos;
                            for (int z = 0; z < 9; z++) dst[z] += b.v[z];
                            if (b.diag < 0) continue;
                            for (int i = 0; i < 3; i++) {
                                double &at = dg[3 * (size_t)b.row + (size_t)i];
                                h.d[(size_t)(b.diag + i)] = std::fabs((double)dst[4 * i]) - std::fabs(at);
                                at = (double)dst[4 * i];
                            }
                        }
                };
                fsspin::pfor(nt_, add);
                for (const Chunk &h : ch) for (double d : h.d) mean_acc += d;
            }
        }
    }
    if (tie_on_) {
        auto at = [&](int p, int k) { return bval + 9 * (size_t)(B.bptr[(size_t)p] + k); };
        coarse_tie_galerkin(
            [&](int p, int k, double *b) { float *v = at(p, k); for (int z = 0; z < 9; z++) { b[z] = v[z]; v[z] = 0.0f; } },
            [&](int p, int k, const double *b) { float *v = at(p, k); for (int z = 0; z < 9; z++) v[z] += (float)b[z]; });
        mean_acc = 0.0;
        for (int p = 0; p < nqn; p++)
            for (int i = 0; i < 3; i++) {
                dg[3 * (size_t)p + (size_t)i] = bval[9 * (size_t)diag_b[p] + 4 * (size_t)i];
                mean_acc += std::fabs(dg[3 * (size_t)p + (size_t)i]);
            }
    }

    const auto ta4 = trace ? clk() : std::chrono::steady_clock::time_point{};
    const double mean = (B.n > 0 && mean_acc > 0.0) ? (mean_acc / B.n) : 1.0;
    const float meanf = (float)mean;
    std::vector<uint8_t> node_off((size_t)nqn, 0);
    auto build_off = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t p = lo; p < hi; p++) {
            uint8_t m3 = 0;
            for (int i = 0; i < 3; i++) {
                const int r = (int)(3 * p + i);
                const bool o = mc.fixed[(size_t)r] || dg[(size_t)r] == 0.0;
                if (o) m3 |= (uint8_t)(1u << i);
                double d = o ? mean : dg[(size_t)r];
                if (spd_fallback && !o && d < 1e-6 * mean) d = 1e-6 * mean;
                B.dinv[(size_t)r] = (d != 0.0) ? (1.0 / d) : 1.0;
            }
            node_off[(size_t)p] = m3;
        }
    };
    if (use_spin_ && nqn >= 2048) fsspin::prange(nqn, build_off);
    else build_off(0, nqn);

    auto fix_bsr = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t I = lo; I < hi; I++) {
            const uint8_t mi = node_off[(size_t)I];
            const std::ptrdiff_t o0 = B.bptr[(size_t)I], o1 = B.bptr[(size_t)I + 1];
            for (std::ptrdiff_t q = o0; q < o1; q++) {
                const int J = B.bcol[(size_t)q];
                const uint8_t mj = node_off[(size_t)J];
                if ((mi | mj) == 0) {
                    if (spd_fallback && J == I) {
                        float *v = bval + 9 * (size_t)q;
                        for (int i = 0; i < 3; i++)
                            if (v[4 * i] < 1e-6f * meanf) v[4 * i] = 1e-6f * meanf;
                    }
                    continue;
                }
                float *v = bval + 9 * (size_t)q;
                for (int i = 0; i < 3; i++) {
                    if (mi & (1u << i)) {
                        v[3 * i] = v[3 * i + 1] = v[3 * i + 2] = 0.0f;
                        if (J == I) v[3 * i + i] = meanf;
                    } else if (mj) {
                        if (mj & 1u) v[3 * i] = 0.0f;
                        if (mj & 2u) v[3 * i + 1] = 0.0f;
                        if (mj & 4u) v[3 * i + 2] = 0.0f;
                    }
                }
            }
        }
    };
    if (use_spin_ && nqn >= 2048) fsspin::prange(nqn, fix_bsr);
    else fix_bsr(0, nqn);
    if (trace) {
        const auto ta5 = clk();
        double mm = 0, ms = 0, mn = 0, mg = 0;
        int nsvk = 0, nnh = 0, ngen = 0;
        for (int t = 0; t < nt_; t++) {
            mm = std::max(mm, tm_mem[(size_t)t]);
            ms = std::max(ms, tm_svk[(size_t)t]);
            mn = std::max(mn, tm_nh[(size_t)t]);
            mg = std::max(mg, tm_gen[(size_t)t]);
            if (e2b_all) {
                nsvk += c_t_fast_svk_[(size_t)t].n_el;
                nnh += c_t_fast_nh_[(size_t)t].n_el;
                ngen += (int)c_t_gen_[(size_t)t].size() + c_t_law_[(size_t)t].n_el;
            }
        }
        std::fprintf(stderr, "    [ASM] init=%.2f alloc=%.2f grp=%.2f scat=%.2f(mem=%.2f svk=%.2f[%d] nh=%.2f[%d] gen=%.2f[%d]) fix=%.2f tot=%.2fms\n",
                     ms_of(ta0, ta1), ms_of(ta1, ta2), ms_of(ta2, ta3), ms_of(ta3, ta4),
                     mm, ms, nsvk, mn, nnh, mg, ngen, ms_of(ta4, ta5), ms_of(ta0, ta5));
    }
    return true;
}

void NlSolidProblem::interp_gp_temp(const Vec &T_nodes, Vec &Tgp) const
{
    const int E = m_.n_elems;
    Tgp.resize(4 * (size_t)E);
    auto rng = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t e = lo; e < hi; e++) {
            const int *c = &m_.tets[10 * (size_t)e];
            for (int g = 0; g < 4; g++) {
                double t = 0.0;
                for (int a = 0; a < 10; a++) t += N4_[10 * g + a] * T_nodes[(size_t)c[a]];
                Tgp[4 * (size_t)e + g] = t;
            }
        }
    };
    if (use_spin_ && E >= 4096) fsspin::prange(E, rng);
    else rng(0, E);
}

void NlSolidProblem::gp_eigenstrain(size_t gid, double lambda, const Model::MatProps &mp, double e0[6]) const
{
    for (int k = 0; k < 6; k++) e0[k] = 0.0;
    if (!eig_end_.empty()) {
        const double *a = &eig_start_[6 * (gid / 4)], *b = &eig_end_[6 * (gid / 4)];
        for (int k = 0; k < 6; k++) e0[k] = a[k] + lambda * (b[k] - a[k]);
    }
    if (mp.has_expansion && !Tgp_end_.empty()) {
        const double T = Tgp_start_[gid] + lambda * (Tgp_end_[gid] - Tgp_start_[gid]);
        double eth[6];
        mp.eval_eth(T, Tgp0_[gid], eth);
        if (mp.exp_type != 0) strain_to_global(m_, (int)(gid / 4), (int)(gid % 4), eth);
        for (int k = 0; k < 6; k++) e0[k] += eth[k];
    }
}

// Eigenstrain of the last commit's Gauss point: the commit's load factor when it is in this step, else the previous
// step's end values (eig_prev_end_ when a !ramp target overwrote eig_start_ this step).
void NlSolidProblem::committed_eigenstrain(size_t gid, const Model::MatProps &mp, double e0[6]) const
{
    if (commit_step_ == cur_step_) { gp_eigenstrain(gid, commit_lambda_, mp, e0); return; }
    for (int k = 0; k < 6; k++) e0[k] = 0.0;
    if (!eig_end_.empty()) {
        const Vec &src = eig_prev_end_valid_ ? eig_prev_end_ : eig_start_;
        const double *a = &src[6 * (gid / 4)];
        for (int k = 0; k < 6; k++) e0[k] = a[k];
    }
    if (mp.has_expansion && !Tgp_end_.empty()) {
        double eth[6];
        mp.eval_eth(Tgp_start_[gid], Tgp0_[gid], eth);
        if (mp.exp_type != 0) strain_to_global(m_, (int)(gid / 4), (int)(gid % 4), eth);
        for (int k = 0; k < 6; k++) e0[k] += eth[k];
    }
}

// Tangent Gauss-point states of eigenstrain element e under compact state: the current u at tan_lambda_, or (for
// the first tangent of an increment, tan_use_committed_eig_) the last commit's u, eigenstrain and strain-free offset.
// A failed state gets S = 0 (the residual flags the increment); returns false then.
bool NlSolidProblem::eig_tan_elem_state(int e, const double *up, GpState st[4]) const
{
    const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
    const auto &mp = m_.materials[(size_t)mi];
    const bool is_curv = elem_is_curv_[(size_t)e] != 0;
    for (int g = 0; g < 4; g++) st[g] = GpState{};
    double Hg[4][9], e0[6];
    bool ok = true;
    if (tan_use_committed_eig_) {
        const bool was_on = commit_valid_ && (commit_elem_on_.empty() || commit_elem_on_[(size_t)e] != 0);
        if (!was_on) return true;
        nl_elem_gp_H(m_, u_commit_.data(), e, is_curv, Hg);
        const double *s0 = sf_offset_for_step(e, commit_step_);
        for (int g = 0; g < 4 && ok; g++) {
            committed_eigenstrain(4 * (size_t)e + g, mp, e0);
            ok = nl_eig_gp_state(mp, Hg[g], commit_nlgeom_, e0, s0 ? s0 + 6 * g : nullptr, st[g]);
            if (ok && commit_nlgeom_) { // exact NLGEOM eigenstrain tangent (eig_tan_f_scale); S stays as computed
                const double fs = eig_tan_f_scale(e0);
                if (fs != 1.0) for (int k = 0; k < 9; k++) st[g].F[k] *= fs;
            }
        }
    } else {
        nl_elem_gp_H(m_, up, e, is_curv, Hg);
        const double *s0 = sf_on(e) ? &sf_s0_[24 * (size_t)e] : nullptr;
        for (int g = 0; g < 4 && ok; g++) {
            gp_eigenstrain(4 * (size_t)e + g, tan_lambda_, mp, e0);
            if (cur_pert_lin_buckle_) {
                double Hs[9];
                std::copy(Hg[g], Hg[g] + 9, Hs);
                nl_eig_gp_state(mp, Hs, false, e0, s0 ? s0 + 6 * g : nullptr, st[g]);
                for (int k = 0; k < 9; k++) st[g].F[k] += Hg[g][k];
                st[g].J = det3(st[g].F);
                continue;
            }
            ok = nl_eig_gp_state(mp, Hg[g], cur_nlgeom_, e0, s0 ? s0 + 6 * g : nullptr, st[g]);
            if (ok && cur_nlgeom_) {
                const double fs = eig_tan_f_scale(e0);
                if (fs != 1.0) for (int k = 0; k < 9; k++) st[g].F[k] *= fs;
            }
        }
    }
    if (!ok) for (int g = 0; g < 4; g++) for (int k = 0; k < 6; k++) st[g].S[k] = 0.0;
    return ok;
}

// Compact-state twin of eig_first_tan_'s test "every trial F equals its committed F bitwise": on the active
// elements, F = I + H(u) against the committed F (I + H(u_commit_) under NLGEOM, I under small strain, I for an
// element never active at a commit). A reactivated element keeps no committed F, so it fails the test.
bool NlSolidProblem::compact_first_tan_same_q(const double *up) const
{
    if (!cur_nlgeom_) return false;
    auto test_elem = [&](int e) -> bool {
        const bool is_curv = elem_is_curv_[(size_t)e] != 0;
        double Hc[4][9], Hk[4][9];
        nl_elem_gp_H(m_, up, e, is_curv, Hc);
        const bool was_on = commit_valid_ && (commit_elem_on_.empty() || commit_elem_on_[(size_t)e] != 0);
        bool ref_I = true;
        if (was_on) {
            if (commit_nlgeom_) { nl_elem_gp_H(m_, u_commit_.data(), e, is_curv, Hk); ref_I = false; }
        } else if (commit_valid_ && !elem_ever_on_.empty() && elem_ever_on_[(size_t)e]) {
            return false;
        }
        for (int g = 0; g < 4; g++) {
            double Fc[9], Fk[9];
            for (int k = 0; k < 9; k++) { Fc[k] = Hc[g][k]; Fk[k] = ref_I ? 0.0 : Hk[g][k]; }
            Fc[0] += 1.0; Fc[4] += 1.0; Fc[8] += 1.0;
            Fk[0] += 1.0; Fk[4] += 1.0; Fk[8] += 1.0;
            if (std::memcmp(Fc, Fk, sizeof Fc) != 0) return false;
        }
        return true;
    };
    for (int e = 0; e < m_.n_elems; e++)
        if (elem_on(e) && !test_elem(e)) return false;
    return true;
}

void NlSolidProblem::set_elem_eigenstrain(int e, const double e6[6], bool ramp)
{
    if (!has_eig_) fail("set_elem_eigenstrain: the model has no eigenstrain (Model::has_eigenstrain is false)");
    if (e < 0 || e >= m_.n_elems) fail("set_elem_eigenstrain: element index out of range");
    if (eig_end_.empty()) {
        eig_start_.assign(6 * (size_t)m_.n_elems, 0.0);
        eig_end_.assign(6 * (size_t)m_.n_elems, 0.0);
    }
    for (int k = 0; k < 6; k++) {
        if (!std::isfinite(e6[k])) fail("set_elem_eigenstrain: eigenstrain is not finite");
        eig_end_[6 * (size_t)e + k] = e6[k];
    }
    if (!ramp) {
        save_eig_prev_end();
        for (int k = 0; k < 6; k++) eig_start_[6 * (size_t)e + k] = e6[k];
    }
    eig_fref_dirty_ = true;
}

void NlSolidProblem::eigenstrain_at(int e, int g, double lambda, double e6[6]) const
{
    for (int k = 0; k < 6; k++) e6[k] = 0.0;
    if (!has_eig_ || e < 0 || e >= m_.n_elems || g < 0 || g > 3) return;
    const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
    gp_eigenstrain(4 * (size_t)e + g, lambda, m_.materials[(size_t)mi], e6);
}

void NlSolidProblem::start_load_stress(const double *ub, const double *u) const
{
    if (!law_) return;
    const Vec rest(ub ? 0 : 3 * (size_t)m_.n_nodes, 0.0);
    law_->start_load_stress(ub ? ub : rest.data(), u);
}

void NlSolidProblem::load_stress(int e, const double *ub, const double *u, double gp_s[24]) const
{
    const int *c = &m_.tets[10 * (size_t)e];
    const auto &mp = m_.materials[m_.single_material ? 0 : (size_t)m_.elem_mat[(size_t)e]];
    if (law_ && (mp.law == Model::MatProps::RUBBER || (ub && mp.law == Model::MatProps::PLASTIC))) return law_->load_stress(e, ub, u, gp_s);
    if (mp.law == Model::MatProps::KERNEL && (mp.is_hyperelastic || (ub && mp.has_plastic))) {
        ElemGp loc;
        const PlasticGpCache *pc = nullptr;
        const GpState *st = mp.has_plastic ? elem_gp(e, loc, &pc) : loc.st;
        const bool fin = cur_nlgeom_ || mp.is_hyperelastic;
        for (int g = 0; g < 4; g++) {
            double G[30], H[9], dP[9], dS[9];
            gp::grads(dN4_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
            gp::disp_grad(G, c, u, 3, H);
            if (mp.has_plastic) {
                eval_plastic_dP(mp, cur_nlgeom_, false, false, pc[g], H, dP);
            } else {
                GpState &s = loc.st[g];
                NhGpCache nh;
                std::fill(s.F, s.F + 9, 0.0);
                if (ub) gp::disp_grad(G, c, ub, 3, s.F);
                for (int k = 0; k < 9; k += 4) s.F[k] += 1.0;
                s.J = det3(s.F);
                nh_prepare_gp(mp, s.F, s.J, nh);
                for (int k = 0; k < 6; k++) s.S[k] = nh.k3 * nh.Ci[k] + (k < 3 ? nh.c_iso : 0.0);
                nh_dP_cached(nh, false, s.F, s.S, H, dP);
            }
            if (fin) { // F dS -> dS
                double Fi[9];
                inv3(st[g].F, st[g].J, Fi);
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) dS[3 * i + j] = Fi[3 * i] * dP[j] + Fi[3 * i + 1] * dP[3 + j] + Fi[3 * i + 2] * dP[6 + j];
            } else std::copy(dP, dP + 9, dS);
            for (int k = 0; k < 6; k++) gp_s[6 * g + k] = 0.5 * (dS[3 * gp::VI[k] + gp::VJ[k]] + dS[3 * gp::VJ[k] + gp::VI[k]]);
        }
        return;
    }
    for (int g = 0; g < 4; g++) {
        double G[30], H[9], F[9], ep[6], C[36];
        gp::grads(dN4_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
        gp::disp_grad(G, c, u, 3, H);
        if (ub) {
            gp::disp_grad(G, c, ub, 3, F);
            F[0] += 1.0; F[4] += 1.0; F[8] += 1.0;
            gp::green_change(F, H, ep);
        } else {
            double e0[6];
            gp::small_strain(H, ep);
            eigenstrain_at(e, g, 1.0, e0);
            for (int k = 0; k < 6; k++) ep[k] -= k < 3 ? e0[k] : 2.0 * e0[k];
        }
        global_stiffness(m_, e, g, temperature_at(4 * (size_t)e + (size_t)g, 1.0), C);
        for (int r = 0; r < 6; r++) {
            double s = 0.0;
            for (int k = 0; k < 6; k++) s += C[6 * r + k] * ep[k];
            gp_s[6 * g + r] = s;
        }
    }
}

// Norm of the nodal forces of the eigenstrain stress C:e0 at the step end and of its change over the step, so free
// (self-equilibrated) expansion has a residual scale although it has no f_ext and no reactions.
double NlSolidProblem::force_ref_norm() const
{
    const double inertia = dyn_ ? dyn_->force_scale() : 0.0; // a part that swings without a load
    if (!has_eig_ || !m_.has_eigenstrain) return inertia;
    if (!eig_fref_dirty_) return std::max(inertia, eig_fref_);
    Vec f1(3 * (size_t)m_.n_nodes, 0.0), fd(3 * (size_t)m_.n_nodes, 0.0);
    auto fref_t = [&](int t) {
        const int lo = nlo_[(size_t)t], hi = nlo_[(size_t)t + 1];
        auto do_elem = [&](int e, bool boundary) {
            const int *c = &m_.tets[10 * (size_t)e];
            const int mi = m_.single_material ? 0 : m_.elem_mat[(size_t)e];
            const auto &mp = m_.materials[(size_t)mi];
            const double *ji_e = &m_.jinv[36 * (size_t)e];
            const double *wd_e = &m_.wdet[4 * (size_t)e];
            double fe1[30] = {0.0}, fed[30] = {0.0};
            bool any = false;
            for (int g = 0; g < 4; g++) {
                double ea[6], eb[6];
                gp_eigenstrain(4 * (size_t)e + g, 0.0, mp, ea);
                gp_eigenstrain(4 * (size_t)e + g, 1.0, mp, eb);
                bool nz = false;
                for (int k = 0; k < 6; k++) nz = nz || eb[k] != 0.0 || ea[k] != 0.0;
                if (!nz) continue;
                any = true;
                double s1[6], sd[6];
                const double tr1 = mp.lam * (eb[0] + eb[1] + eb[2]);
                const double trd = mp.lam * (eb[0] - ea[0] + eb[1] - ea[1] + eb[2] - ea[2]);
                for (int k = 0; k < 3; k++) {
                    s1[k] = tr1 + 2.0 * mp.mu * eb[k];
                    sd[k] = trd + 2.0 * mp.mu * (eb[k] - ea[k]);
                }
                for (int k = 3; k < 6; k++) {
                    s1[k] = 2.0 * mp.mu * eb[k];
                    sd[k] = 2.0 * mp.mu * (eb[k] - ea[k]);
                }
                double G[30];
                gp::grads(dN4_ + 30 * g, ji_e + 9 * g, G);
                const double w = wd_e[g];
                for (int a = 0; a < 10; a++) {
                    const double g0 = G[3 * a], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
                    fe1[3 * a + 0] += w * (s1[0] * g0 + s1[3] * g1 + s1[5] * g2);
                    fe1[3 * a + 1] += w * (s1[3] * g0 + s1[1] * g1 + s1[4] * g2);
                    fe1[3 * a + 2] += w * (s1[5] * g0 + s1[4] * g1 + s1[2] * g2);
                    fed[3 * a + 0] += w * (sd[0] * g0 + sd[3] * g1 + sd[5] * g2);
                    fed[3 * a + 1] += w * (sd[3] * g0 + sd[1] * g1 + sd[4] * g2);
                    fed[3 * a + 2] += w * (sd[5] * g0 + sd[4] * g1 + sd[2] * g2);
                }
            }
            if (!any) return;
            for (int a = 0; a < 10; a++) {
                if (!boundary || (c[a] >= lo && c[a] < hi)) {
                    for (int i = 0; i < 3; i++) {
                        f1[3 * (size_t)c[a] + i] += fe1[3 * a + i];
                        fd[3 * (size_t)c[a] + i] += fed[3 * a + i];
                    }
                }
            }
        };
        for (int e : el_in_[(size_t)t]) do_elem(e, false);
        for (int e : el_bd_[(size_t)t]) do_elem(e, true);
    };
    if (use_spin_) fsspin::pfor(nt_, fref_t);
    else for (int t = 0; t < nt_; t++) fref_t(t);
    double n1 = 0.0, nd = 0.0;
    for (size_t i = 0; i < f1.size(); i++) { n1 += f1[i] * f1[i]; nd += fd[i] * fd[i]; }
    eig_fref_ = std::sqrt(std::max(n1, nd));
    eig_fref_dirty_ = false;
    return std::max(inertia, eig_fref_);
}

// *MODEL CHANGE, REMOVE fallback. By default the removed elements' force is released at once (as ccx does). If the
// first increment of the removal step fails, the retry ramps that release out over the step instead (rel_q_ in
// eval_residual): every later cutback would otherwise replay the same instant release and fail the same way.
bool NlSolidProblem::on_increment_cutback()
{
    if (rel_ramp_on_ || rel_committed_ || rel_step_ != cur_step_ || rel_q_.size() != (size_t)m_.nq()) return false;
    rel_ramp_on_ = true;
    return true;
}

// The Gauss points of element e at the displacements up, with the residual's law and a given history.
bool NlSolidProblem::lean_elem(int e, const double *up, const GpHist *hist, ElemGp &o, NhGpCache *nh) const
{
    const auto &mp = m_.materials[m_.single_material ? 0 : (size_t)m_.elem_mat[(size_t)e]];
    double H[4][9], H0[4][9];
    nl_elem_gp_H(m_, up, e, elem_is_curv_[(size_t)e] != 0, H);
    const double *start = mp.has_plastic && up != u_base_.data() ? path_start() : nullptr;
    if (start) nl_elem_gp_H(m_, start, e, elem_is_curv_[(size_t)e] != 0, H0);
    GpState from;
    for (int g = 0; g < 4; g++) {
        GpState &st = o.st[g];
        if (cur_nlgeom_ || mp.is_hyperelastic) {
            for (int k = 0; k < 9; k++) st.F[k] = H[g][k];
            st.F[0] += 1.0; st.F[4] += 1.0; st.F[8] += 1.0;
            st.J = det3(st.F);
            if (!(st.J > 1e-12) || !std::isfinite(st.J)) return false;
        } else {
            for (int k = 0; k < 9; k++) st.F[k] = (k % 4 == 0) ? 1.0 : 0.0;
            st.J = 1.0;
        }
        if (mp.has_plastic) {
            const GpHist &hg = hist[4 * (size_t)e + (size_t)g];
            double *t = hist_nl_ ? from.Cp_inv : from.eps_p;
            for (int k = 0; k < 6; k++) t[k] = (hist_nl_ && k < 3 ? 1.0 : 0.0) + (double)hg.t[k];
            from.eq_p = hg.eq_p;
            if (!eval_plastic_stress(mp, cur_nlgeom_, H[g], from, st, o.pc[g], nullptr, nullptr, cur_perturbation_, tan_load_, start ? H0[g] : nullptr)) return false;
            continue;
        }
        for (int k = 0; k < 6; k++) { st.eps_p[k] = from.eps_p[k]; st.Cp_inv[k] = from.Cp_inv[k]; }
        st.eq_p = 0.0;
        o.pc[g].active = false;
        if (mp.is_hyperelastic) {
            NhGpCache tmp, &c = nh ? nh[g] : tmp;
            nh_prepare_gp(mp, st.F, st.J, c);
            for (int k = 0; k < 6; k++) st.S[k] = k < 3 ? c.c_iso + c.k3 * c.Ci[k] : c.k3 * c.Ci[k];
        } else {
            eval_constitutive_stress(mp, cur_nlgeom_, H[g], st.F, st.J, st.S);
        }
    }
    return true;
}

// The Gauss points as records, for the tests
const RecordVec<GpState> &NlSolidProblem::lean_view(bool committed) const
{
    own_history();
    auto &v = view_[committed ? 1 : 0];
    fill_records(v, 4 * (size_t)m_.n_elems);
    ElemGp loc;
    for (int e = 0; e < m_.n_elems; e++) {
        const GpState *st = loc.st;
        if (committed) lean_elem(e, u_base_.data(), hist_.data(), loc);
        else st = elem_gp(e, loc);
        std::copy(st, st + 4, v.data() + 4 * (size_t)e);
    }
    return v;
}

// The history tensors change with the formulation of the step; each formulation goes on from its own.
void NlSolidProblem::set_history_form(bool nlgeom)
{
    own_history();
    if (!lean_ || hist_nl_ == nlgeom) return;
    hist_nl_ = nlgeom;
    hist_ver_++;
    if (!hist_used_) return; // all zero in both
    if (hist_alt_.empty()) hist_alt_.assign(hist_.size(), {});
    auto turn = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++)
            for (int k = 0; k < 6; k++) std::swap(hist_[(size_t)i].t[k], hist_alt_[(size_t)i][(size_t)k]);
    };
    fsspin::prange((long long)hist_.size(), turn);
}

// The error of one radial return, as in Krieg and Krieg, J. Pressure Vessel Technology 99 (1977) 510: while strain goes on
// in one direction, the angle between it and the stress decays as exp(-x), x the new strain in strains at first yield;
// the return at the end of the increment leaves 1 / (1 + x) of it. Of the turn from n0 to n1 a part of
// (1 - (1 + x) exp(-x)) / x is then too little, x / 2 where the increment is small. In the yield stress of the point.
// S0, S1: second Piola-Kirchhoff stress before and after, in the frame of the body, so that a rotation is no turn.
static double return_error(const Model::MatProps &mp, const double S0[6], const double S1[6], double eq0, double eq1, double *stress2)
{
    auto deviator = [](const double S[6], double n[6]) {
        const double p = (S[0] + S[1] + S[2]) / 3.0;
        for (int k = 0; k < 6; k++) n[k] = S[k] - (k < 3 ? p : 0.0);
        const double s2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + 2.0 * (n[3] * n[3] + n[4] * n[4] + n[5] * n[5]);
        const double f = s2 > 0.0 ? 1.0 / std::sqrt(s2) : 0.0;
        for (int k = 0; k < 6; k++) n[k] *= f;
        return s2;
    };
    double n0[6], n1[6];
    const double s1 = deviator(S1, n1);
    stress2[0] += 1.5 * s1;
    if (eq1 > 0.0) stress2[1] += 1.5 * s1;
    if (!(eq1 > eq0)) return 0.0;
    const double s0 = deviator(S0, n0);
    if (!(s0 > 0.0) || !(s1 > 0.0)) return 0.0;
    const double sy = eval_hardening_sy(mp.plastic, eq1);
    if (!(sy > 0.0)) return 0.0;
    double turn2 = 0.0;
    for (int k = 0; k < 6; k++) turn2 += (k < 3 ? 1.0 : 2.0) * (n1[k] - n0[k]) * (n1[k] - n0[k]);
    const double x = 3.0 * mp.mu * (eq1 - eq0) / sy;
    const double part = x < 1e-3 ? 0.5 * x : (1.0 - (1.0 + x) * std::exp(-x)) / x;
    return part * part * turn2 * sy * sy;
}

void NlSolidProblem::start_loading()
{
    tan_load_ = lean_ && !cur_perturbation_;
}

void NlSolidProblem::forget_yielding()
{
    own_history();
    if (lean_) {
        std::fill(hist_.begin(), hist_.end(), GpHist{});
        hist_ver_++;
        std::fill(u_base_.begin(), u_base_.end(), 0.0);
        u_state_ = u_base_;
        hist_alt_.clear();
        hist_used_ = state_new_ = false;
    } else {
        for (auto *v : {&state_committed_, &state_trial_}) fill_records(*v, 4 * (size_t)m_.n_elems);
        for (auto *v : {&plastic_cache_, &plastic_cache_committed_}) fill_records(*v, 4 * (size_t)m_.n_elems);
    }
}

static constexpr int BLOCK = 256; // elements whose errors are added up one after the other

// hist_ moves on from u_base_ to the displacements u. sums: of return_error over each block
void NlSolidProblem::commit_history(const Vec &u, std::vector<std::array<double, 3>> &sums)
{
    auto take = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        ElemGp loc, was;
        for (std::ptrdiff_t e = lo * BLOCK; e < std::min<std::ptrdiff_t>(hi * BLOCK, m_.n_elems); e++) {
            const Model::MatProps &mp = m_.materials[m_.single_material ? 0 : (size_t)m_.elem_mat[(size_t)e]];
            if (!mp.has_plastic) continue;
            lean_elem((int)e, u.data(), hist_.data(), loc);
            bool yields = false;
            for (int g = 0; g < 4; g++) yields = yields || loc.st[g].eq_p > hist_[4 * (size_t)e + (size_t)g].eq_p;
            if (yields) lean_elem((int)e, u_base_.data(), hist_.data(), was);
            auto &sum = sums[(size_t)(e / BLOCK)];
            for (int g = 0; g < 4; g++) {
                GpHist &hg = hist_[4 * (size_t)e + (size_t)g];
                const double *t = hist_nl_ ? loc.st[g].Cp_inv : loc.st[g].eps_p;
                for (int k = 0; k < 6; k++) hg.t[k] = (float)(t[k] - (hist_nl_ && k < 3 ? 1.0 : 0.0));
                sum[0] += return_error(mp, yields ? was.st[g].S : loc.st[g].S, loc.st[g].S, hg.eq_p, loc.st[g].eq_p, &sum[1]);
                hg.eq_p = (float)loc.st[g].eq_p;
            }
        }
    };
    fsspin::prange((std::ptrdiff_t)sums.size(), take);
}

bool NlSolidProblem::own_history() const
{
    if (!hist_coming_) return true;
    return const_cast<NlSolidProblem *>(this)->take_history();
}
bool NlSolidProblem::take_history()
{
    hist_coming_ = false;
    hist_new_.resize(hist_.size());
    if (dev_ && dev_->history(hist_new_[0].t)) { hist_.swap(hist_new_); return true; }
    std::vector<std::array<double, 3>> sums((size_t)((m_.n_elems + BLOCK - 1) / BLOCK), {0.0, 0.0, 0.0});
    u_base_.swap(u_before_);
    commit_history(u_before_, sums);
    u_base_.swap(u_before_);
    hist_ver_++;
    return false;
}

// err2 over the stress of all points, or of ten times those that have yielded: a large elastic part around a small plastic
// one does not hide its error. Below a thousandth of the whole the yielded ones count as that thousandth, so that the first
// few points of a yield zone do not shorten the increments
static double plastic_share(const std::vector<std::array<double, 3>> &sums)
{
    double err2 = 0.0, all2 = 0.0, yield2 = 0.0;
    for (const auto &v : sums) { err2 += v[0]; all2 += v[1]; yield2 += v[2]; }
    return all2 > 0.0 ? std::sqrt(err2 / std::min(all2, 10.0 * std::max(yield2, 1e-3 * all2))) : 0.0;
}

// The sums of commit_state for the last residual, nothing is written
double NlSolidProblem::trial_plastic_error() const
{
    own_history();
    if (!m_.has_plastic || (lean_ ? !state_new_ : compact_state_)) return 0.0;
    std::vector<std::array<double, 3>> sums((size_t)((m_.n_elems + BLOCK - 1) / BLOCK), {0.0, 0.0, 0.0});
    auto look = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        ElemGp loc, was;
        for (std::ptrdiff_t e = lo * BLOCK; e < std::min<std::ptrdiff_t>(hi * BLOCK, m_.n_elems); e++) {
            const Model::MatProps &mp = m_.materials[m_.single_material ? 0 : (size_t)m_.elem_mat[(size_t)e]];
            if (!mp.has_plastic) continue;
            auto &sum = sums[(size_t)(e / BLOCK)];
            const size_t g0 = 4 * (size_t)e;
            if (!lean_) {
                for (size_t g = g0; g < g0 + 4; g++)
                    sum[0] += return_error(mp, state_committed_[g].S, state_trial_[g].S, state_committed_[g].eq_p, state_trial_[g].eq_p, &sum[1]);
                continue;
            }
            lean_elem((int)e, u_state_.data(), hist_.data(), loc);
            bool yields = false;
            for (int g = 0; g < 4; g++) yields = yields || loc.st[g].eq_p > hist_[g0 + (size_t)g].eq_p;
            if (yields) lean_elem((int)e, u_base_.data(), hist_.data(), was);
            for (int g = 0; g < 4; g++)
                sum[0] += return_error(mp, yields ? was.st[g].S : loc.st[g].S, loc.st[g].S, hist_[g0 + (size_t)g].eq_p, loc.st[g].eq_p, &sum[1]);
        }
    };
    fsspin::prange((std::ptrdiff_t)sums.size(), look);
    return plastic_share(sums);
}

void NlSolidProblem::commit_state()
{
    own_history();
    if (rel_step_ == cur_step_) rel_committed_ = true;
    // Sums over blocks of elements, added up in their order: the same for every number of threads
    const int blocks = m_.has_plastic ? (m_.n_elems + BLOCK - 1) / BLOCK : 0;
    std::vector<std::array<double, 3>> sums((size_t)blocks, {0.0, 0.0, 0.0});
    if (lean_) {
        if (state_new_) {
            NlElems e;
            // Only where all that reads the tangent on the host asks for it first (ensure_host_tangent)
            if (!wants_plastic_error && dev_tan_ && host_tan_old_ && device_elems(e) && dev_->commit(*this, e, u_state_.data(), hist_ver_ + 1)) hist_coming_ = true;
            else commit_history(u_state_, sums);
            hist_ver_++;
            if (hist_coming_) u_before_.swap(u_base_);
            u_base_ = u_state_;
            hist_used_ = true;
            state_new_ = false;
        }
    } else {
        if (!compact_state_) {
            auto look = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t e = lo * BLOCK; e < std::min<std::ptrdiff_t>(hi * BLOCK, m_.n_elems); e++) {
                    const Model::MatProps &mp = m_.materials[m_.single_material ? 0 : (size_t)m_.elem_mat[(size_t)e]];
                    if (!mp.has_plastic) continue;
                    auto &sum = sums[(size_t)(e / BLOCK)];
                    for (size_t g = 4 * (size_t)e; g < 4 * (size_t)e + 4; g++)
                        sum[0] += return_error(mp, state_committed_[g].S, state_trial_[g].S, state_committed_[g].eq_p, state_trial_[g].eq_p, &sum[1]);
                }
            };
            if (blocks > 0) fsspin::prange(blocks, look);
            copy_records(state_committed_, state_trial_);
        }
        if (m_.has_plastic) copy_records(plastic_cache_committed_, plastic_cache_);
    }
    double err2 = 0.0, yield2 = 0.0;
    for (const auto &v : sums) { err2 += v[0]; yield2 += v[2]; }
    plastic_error_ = plastic_share(sums);
    yield_error_ = yield2 > 0.0 ? std::sqrt(err2 / yield2) : 0.0;
    if (!eig_svk_.empty()) eig_svk_committed_ = eig_svk_;
    rigid_ = rigid_trial_;
    if (has_eig_) eig_first_tan_ = true;
    if (has_eig_ && compact_state_ && !u_last_res_.empty()) {
        // Compact eigenstrain: the committed state is the last residual's displacement, load factor and active set.
        u_commit_ = u_last_res_;
        commit_nlgeom_ = last_res_nlgeom_;
        commit_lambda_ = last_res_lambda_;
        commit_step_ = cur_step_;
        commit_elem_on_ = elem_on_;
        if (elem_ever_on_.empty()) elem_ever_on_.assign((size_t)m_.n_elems, 0);
        for (int e = 0; e < m_.n_elems; e++) if (elem_on(e)) elem_ever_on_[(size_t)e] = 1;
        commit_valid_ = true;
    }
    mip_next_ = 0; // until set_tangent_ref
    if (mip()) st8_from_res_ = false;
    for (auto &c : contributors_) c->commit();
}

void NlSolidProblem::enable_mixed_tangent(bool on)
{
    // FS_NL_MIP=2: the first tangent of an increment takes the stress of its start instead of the converged one
    const char *e = std::getenv("FS_NL_MIP");
    mip_first_ = (e && std::atoi(e) == 2) ? 0 : 2;
    mip_on_ = on;
    // Laws and rubber keep the plain tangent
    mip_elems_ = std::any_of(m_.materials.begin(), m_.materials.end(), [](const auto &mp) { return !mp.is_hyperelastic && !mp.law; });
    mip_next_ = mip_tan_mode_ = 0;
    st8_from_res_ = false;
}

void NlSolidProblem::set_tangent_ref(const Vec &q_committed)
{
    if (!mip()) return;
    expand_total(q_committed, u_com_);
    mip_next_ = mip_first_;
    st8_from_res_ = false;
}

void NlSolidProblem::mip_elem(int e, GpState st[4]) const
{
    const int mode = mip() ? mip_tan_mode_ : 0;
    const auto &mp = m_.materials[m_.single_material ? 0 : (size_t)m_.elem_mat[(size_t)e]];
    if (mode == 0 || mp.is_hyperelastic) return;
    double H[4][9];
    nl_elem_gp_H(m_, mip_tan_ref_.data(), e, elem_is_curv_[(size_t)e] != 0, H);
    for (int g = 0; g < 4; g++) {
        double *h = H[g], *S = st[g].S;
        h[0] += 1.0; h[4] += 1.0; h[8] += 1.0;
        if (mode == 1) for (int k = 0; k < 9; k++) h[k] = st[g].F[k] - h[k];
        auto D = [&](int i, int j) { return h[i] * h[j] + h[3 + i] * h[3 + j] + h[6 + i] * h[6 + j]; };
        const double one = mode == 1 ? 0.0 : 1.0;
        const double D0 = D(0, 0) - one, D1 = D(1, 1) - one, D2 = D(2, 2) - one, ltr = 0.5 * mp.lam * (D0 + D1 + D2);
        const double C[6] = {ltr + mp.mu * D0, ltr + mp.mu * D1, ltr + mp.mu * D2, mp.mu * D(0, 1), mp.mu * D(1, 2), mp.mu * D(0, 2)};
        for (int k = 0; k < 6; k++) S[k] = mode == 1 ? S[k] - C[k] : C[k];
    }
}

void NlSolidProblem::rollback_state()
{
    own_history();
    if (lean_) {
        u_state_ = u_base_;
        state_new_ = false;
    } else {
        if (!compact_state_) copy_records(state_trial_, state_committed_);
        if (m_.has_plastic) copy_records(plastic_cache_, plastic_cache_committed_);
    }
    if (!eig_svk_.empty()) eig_svk_ = eig_svk_committed_;
    mip_next_ = (mip() && mip_next_ != 0 && u_com_.size() == 3 * (size_t)m_.n_nodes) ? mip_first_ : 0;
    rigid_trial_ = rigid_;
    if (has_eig_) eig_first_tan_ = true;
    nh_cache_valid_ = false;
    st8_from_res_ = false;
    st8_is_tangent_ = false;
    st4_dirty_ = true;
    for (auto &c : contributors_) c->rollback();
}

// A tie is a constraint, as a coupling is: the force it carries is part of the reactions at the tied nodes.
// Springs and contact are elements, so their forces belong to the sum at the node.
void NlSolidProblem::nodal_forces(const Vec &q_total, Vec &F_nodes)
{
    auto is_tie = [](const std::unique_ptr<ForceContributor> &c) { return dynamic_cast<const TieContributor *>(c.get()) != nullptr; };
    if (cur_perturbation_) { // linear about the base state: the tangent times the step's own displacement
        m_.expand(q_total, du_nodes_);
        F_nodes.resize(3 * (size_t)m_.n_nodes);
        apply_tangent_nodes_f64(du_nodes_.data(), F_nodes.data());
        for (const auto &c : contributors_)
            if (!is_tie(c)) c->apply_tangent(u_cur_nodes_, cur_lambda_, du_nodes_, F_nodes);
        m_.gather_bodies(F_nodes);
        for (size_t b = 0; b < rigid_trial_.size(); b++) { // the forces of the base state on levers that turn
            const size_t n = 3 * (size_t)m_.keep[(size_t)rigid_rot_[b]];
            const double *v = &du_nodes_[n], *M = rigid_trial_[b].M; // the moment at a held turn needs the whole tangent
            for (size_t i = 0; i < 3; i++) F_nodes[n + i] += M[(i + 1) % 3] * v[(i + 2) % 3] - M[(i + 2) % 3] * v[(i + 1) % 3];
            for (size_t i = 0; i < 3; i++)
                for (size_t j = 0; j < 3; j++) F_nodes[n + i] += rigid_trial_[b].K[3 * i + j] * du_nodes_[n + j];
        }
        return;
    }
    Vec fi, fe;
    if (dyn_) dyn_->plain(true);
    const bool good = eval_residual(q_total, post_lambda_, fi, fe);
    if (dyn_) dyn_->plain(false);
    if (!good) fail("the nodal forces of step " + std::to_string(cur_step_ + 1) + " cannot be evaluated");
    const bool direct_q = m_.slaves.empty() && m_.nq_nodes == m_.n_nodes && !m_.has_transform;
    F_nodes = direct_q && contributors_.empty() ? std::move(fi) : f_int_nodes_;
    bool ties = false;
    for (const auto &c : contributors_) ties = ties || is_tie(c);
    if (direct_q && !ties && !dyn_ && m_.pilot_eq.empty() && m_.pilot_lock.empty() && is_linear_step(cur_step_)) { // a free dof is in equilibrium: its force is the load on it
        std::vector<char> own = step_fixed(); // a dof in an equation carries the force of the equation as well: its element force stays
        for (const auto &row : m_.C)
            for (const auto &t : row) own[(size_t)t.first] = 1;
        for (size_t i = 0; i < F_nodes.size(); i++)
            if (!own[i]) F_nodes[i] = fe[i];
    }
    Vec u, ft, unused;
    for (auto &c : contributors_) {
        if (!is_tie(c)) continue;
        expand_total(q_total, u);
        ft.assign(F_nodes.size(), 0.0); unused.assign(F_nodes.size(), 0.0);
        c->eval_force(u, post_lambda_, ft, unused);
        for (size_t i = 0; i < ft.size(); i++) F_nodes[i] -= ft[i];
    }
    m_.gather_bodies(F_nodes); // with the levers of eval_residual
}

void NlSolidProblem::contact_values(const Vec &q_total, std::vector<ContactValues> &out)
{
    Vec u;
    expand_step(q_total, u);
    out.clear();
    for (auto &c : contributors_) c->contact_values(u, out);
}

void NlSolidProblem::heat_links(const Vec *q_total, std::vector<HeatLink> &out)
{
    Vec u(3 * (size_t)m_.n_nodes, 0.0);
    if (q_total) expand_step(*q_total, u);
    out.clear();
    for (auto &c : contributors_) c->heat_links(u, out);
}

void NlSolidProblem::compute_nodal_strain(const Vec &q_total, Vec &E_nodes) const
{
    Vec u;
    expand_step(q_total, u);
    const Model &m = m_;
    const bool nl = cur_nlgeom_ && !cur_perturbation_;
    nodal_strain(m, u, nl, E_nodes);
}

double NlSolidProblem::eq_plastic(int e, int g) const
{
    const size_t k = 4 * (size_t)e + (size_t)g;
    return (lean_ ? hist_[k].eq_p : m_.has_plastic ? state_committed_[k].eq_p : 0.0) + (law_ ? law_->eq_plastic(e, g) : 0.0);
}

void NlSolidProblem::compute_nodal_plastic_strain(Vec &e_nodes) const
{
    own_history();
    gp::to_nodes(m_, 1, e_nodes, [&](int e, double *v) {
        for (int g = 0; g < 4; g++) v[g] = eq_plastic(e, g);
        return true;
    });
}

void NlSolidProblem::compute_nodal_stress(const Vec &q_total, Vec &S_nodes, Points *pts) const
{
    own_history();
    const size_t n_bodies = m_.bodies.size();
    if (!n_bodies) pts = nullptr;
    std::vector<Points::Peak> peaks(pts ? 2 * n_bodies * (size_t)nt_ : 0); // of each thread: stress, strain
    if (pts && pts->nodes) {
        pts->stress.assign(6 * (size_t)m_.n_nodes, 0.0);
        pts->strain.assign((size_t)m_.n_nodes, 0.0);
    }
    const double GA = 0.5854101966249685, GB = 0.1381966011250105;
    S_nodes.assign(6 * (size_t)m_.n_nodes, 0.0);
    std::vector<int> cnt((size_t)m_.n_nodes, 0);
    const Vec *snap = (!cur_perturbation_ && m_.has_plastic && cur_step_ >= 0 && cur_step_ < (int)step_gp_cauchy_.size() && !step_gp_cauchy_[(size_t)cur_step_].empty())
                      ? &step_gp_cauchy_[(size_t)cur_step_] : nullptr;
    Vec u_nodes;
    if (cur_perturbation_ || !m_.has_plastic || aniso_ || law_) expand_step(q_total, u_nodes);
    const double *up = u_nodes.data();
    if (law_ && !cur_perturbation_) law_->start_stress(up, post_lambda_);
    if (cur_perturbation_) start_load_stress(u_cur_nodes_.data(), up);

    auto stress_t = [&](int t) {
        const int lo = nlo_[(size_t)t], hi = nlo_[(size_t)t + 1];
        double gp[24], nv[60];
        std::vector<Points::Peak> top(pts ? 2 * n_bodies : 0);
        auto points = [&](int e, bool boundary) { // gp and nv hold the element
            const int *c = &m_.tets[10 * (size_t)e];
            const size_t b = m_.elem_body.empty() ? 0 : (size_t)m_.elem_body[(size_t)e];
            auto raise = [&](Points::Peak &p, double v, int g) { if (v > p.v || (v == p.v && v > 0.0 && e < p.e)) p = {v, e, g}; };
            double ep[4];
            bool yields = false;
            for (int g = 0; g < 4; g++) {
                const double *s = gp + 6 * g, a = s[0] - s[1], b2 = s[1] - s[2], d = s[2] - s[0];
                ep[g] = eq_plastic(e, g);
                yields = yields || ep[g] > 0.0;
                raise(top[2 * b], std::sqrt(0.5 * (a * a + b2 * b2 + d * d) + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])), g);
                raise(top[2 * b + 1], ep[g], g);
            }
            if (!pts->nodes) return;
            for (int a = 0; a < 10; a++) {
                if (boundary && (c[a] < lo || c[a] >= hi)) continue;
                const int i = a < 4 ? a : EDGE_I[a - 4], j = a < 4 ? a : EDGE_J[a - 4];
                double *s = &pts->stress[6 * (size_t)c[a]], &p = pts->strain[(size_t)c[a]];
                for (int k = 0; k < 6; k++) s[k] += yields ? 0.5 * (gp[6 * i + k] + gp[6 * j + k]) : nv[6 * a + k];
                p = std::max(p, std::max(ep[i], ep[j]));
            }
        };
        auto do_elem = [&](int e, bool boundary) {
            const int *c = &m_.tets[10 * (size_t)e];
            const int mi = m_.single_material ? 0 : m_.elem_mat[e];
            const auto &mp = m_.materials[mi];
            // About the state of the last tangent, whose stiffness is not that of the start
            const bool changed = cur_perturbation_ && (mp.is_hyperelastic || mp.has_plastic || mp.law == Model::MatProps::PLASTIC);
            if (changed) {
                load_stress(e, u_cur_nodes_.data(), up, gp);
            } else if (cur_perturbation_) {
                const double *ji_e = &m_.jinv[36 * (size_t)e];
                for (int g = 0; g < 4; g++) {
                    double G[30], H[9];
                    gp::grads(dN4_ + 30 * g, ji_e + 9 * g, G);
                    gp::disp_grad(G, c, up, 3, H);
                    const double e00 = H[0], e11 = H[4], e22 = H[8];
                    const double e01 = 0.5 * (H[1] + H[3]);
                    const double e12 = 0.5 * (H[5] + H[7]);
                    const double e02 = 0.5 * (H[2] + H[6]);
                    const double tr = e00 + e11 + e22;
                    gp[6 * g + 0] = mp.lam * tr + 2.0 * mp.mu * e00;
                    gp[6 * g + 1] = mp.lam * tr + 2.0 * mp.mu * e11;
                    gp[6 * g + 2] = mp.lam * tr + 2.0 * mp.mu * e22;
                    gp[6 * g + 3] = 2.0 * mp.mu * e01;
                    gp[6 * g + 4] = 2.0 * mp.mu * e12;
                    gp[6 * g + 5] = 2.0 * mp.mu * e02;
                }
            } else if (snap) {
                std::memcpy(gp, &(*snap)[24 * (size_t)e], 24 * sizeof(double));
            } else if (m_.has_plastic) {
                const bool fin = cur_nlgeom_ || mp.is_hyperelastic;
                ElemGp loc;
                if (lean_) lean_elem(e, u_base_.data(), hist_.data(), loc);
                const GpState *est = lean_ ? loc.st : &state_committed_[4 * (size_t)e];
                for (int g = 0; g < 4; g++) {
                    const GpState &st = est[g];
                    nl_cauchy(st.F, st.S, st.J, fin, gp + 6 * g);
                }
            } else if (has_eig_ && !mp.is_hyperelastic) {
                // Eigenstrain / strain-free stress recomputed in FP64 from q_total at the step end (lambda = 1),
                // with the strain-free offset this step had: no per-step Gauss-point snapshot is kept.
                double Hg[4][9], e0[6];
                nl_elem_gp_H(m_, up, e, elem_is_curv_[(size_t)e] != 0, Hg);
                const double *s0 = sf_offset_for_step(e, cur_step_);
                for (int g = 0; g < 4; g++) {
                    GpState st;
                    gp_eigenstrain(4 * (size_t)e + g, post_lambda_, mp, e0);
                    nl_eig_gp_state(mp, Hg[g], cur_nlgeom_, e0, s0 ? s0 + 6 * g : nullptr, st);
                    nl_cauchy(st.F, st.S, st.J, cur_nlgeom_, gp + 6 * g);
                }
            } else {
                const double *ji_e = &m_.jinv[36 * (size_t)e];
                for (int g = 0; g < 4; g++) {
                    double G[30], H[9], F[9], S[6];
                    gp::grads(dN4_ + 30 * g, ji_e + 9 * g, G);
                    gp::disp_grad(G, c, up, 3, H);
                    double J = 1.0;
                    if (cur_nlgeom_ || mp.is_hyperelastic) {
                        for (int k = 0; k < 9; k++) F[k] = H[k];
                        F[0] += 1.0; F[4] += 1.0; F[8] += 1.0;
                        J = det3(F);
                    } else {
                        F[0] = 1.0; F[1] = 0.0; F[2] = 0.0;
                        F[3] = 0.0; F[4] = 1.0; F[5] = 0.0;
                        F[6] = 0.0; F[7] = 0.0; F[8] = 1.0;
                    }
                    eval_constitutive_stress(mp, cur_nlgeom_, H, F, J, S);
                    nl_cauchy(F, S, J, cur_nlgeom_ || mp.is_hyperelastic, gp + 6 * g);
                }
            }
            if (aniso_) aniso_->add_stress(e, up, cur_perturbation_, gp, post_lambda_);
            if (law_ && !changed) law_->add_stress(e, up, cur_perturbation_, gp, post_lambda_);
            for (int k = 0; k < 6; k++) {
                const double sum = gp[k] + gp[6 + k] + gp[12 + k] + gp[18 + k];
                for (int i = 0; i < 4; i++) nv[6 * i + k] = (gp[6 * i + k] - GB * sum) / (GA - GB);
                for (int q = 0; q < 6; q++) nv[6 * (4 + q) + k] = 0.5 * (nv[6 * EDGE_I[q] + k] + nv[6 * EDGE_J[q] + k]);
            }
            for (int a = 0; a < 10; a++) {
                if (!boundary || (c[a] >= lo && c[a] < hi)) {
                    for (int k = 0; k < 6; k++) S_nodes[6 * (size_t)c[a] + k] += nv[6 * a + k];
                    cnt[(size_t)c[a]]++;
                }
            }
            if (pts) points(e, boundary);
        };
        for (int e : el_in_[(size_t)t]) do_elem(e, false);
        for (int e : el_bd_[(size_t)t]) do_elem(e, true);
        std::copy(top.begin(), top.end(), peaks.begin() + (std::ptrdiff_t)(top.size() * (size_t)t));
    };
    if (use_spin_) fsspin::pfor(nt_, stress_t);
    else for (int t = 0; t < nt_; t++) stress_t(t);

    auto norm_stress = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t k = lo; k < hi; k++)
            if (cnt[(size_t)k]) {
                const double inv = 1.0 / cnt[(size_t)k];
                for (int i = 0; i < 6; i++) S_nodes[6 * (size_t)k + i] *= inv;
                if (pts && pts->nodes) for (int i = 0; i < 6; i++) pts->stress[6 * (size_t)k + i] *= inv;
            }
    };
    if (use_spin_ && m_.n_nodes >= 4096) fsspin::prange(m_.n_nodes, norm_stress);
    else norm_stress(0, m_.n_nodes);
    if (!pts) return;
    pts->vm.assign(n_bodies, {});
    pts->pe.assign(n_bodies, {});
    for (size_t k = 0; k < peaks.size(); k++) {
        const Points::Peak &p = peaks[k];
        Points::Peak &o = (k % 2 ? pts->pe : pts->vm)[k % (2 * n_bodies) / 2];
        if (p.v > o.v || (p.v == o.v && p.e >= 0 && p.e < o.e)) o = p;
    }
}

// ---- the fine tangent as a sparse matrix (nl_direct.hpp) ----

bool NlSolidProblem::fine_tangent_ready() const
{
    if (f_too_big_ && f_active_ver_ == active_ver_) return false;
    for (const auto &c : contributors_)
        if (!c->fine_tangent_ready()) return false;
    return true;
}

bool NlSolidProblem::packed_tangent(PackedTangent &t) const
{
#ifdef FS_NL_HAVE_SIMD
    ensure_simd_layout();
    const bool held = std::exchange(t.held, false) && dev_tan_;
    // Eliminated ties (tied_nodes) and springs come beside the elements: who reads this applies them
    if (!supports_f32_tangent() || reduced() || m_.has_transform || aniso_ || law_ || !m_.pilot_eq.empty() || !face_tan_cache_.empty()) return false;
    t.points = 0;
    t.springs.clear();
    t.friction = false;
    for (const auto &c : contributors_)
        if (!c->packed_points(t)) { dev_no_tan_ = true; return false; }
    if (!held) ensure_host_tangent();
    packed_elements(t);
    t.held = held;
    for (const PackedTangent::Group &g : t.groups) if (!held && !g.st) return false;
    return true;
#else
    (void)t; return false;
#endif
}

bool NlSolidProblem::packed_elements(PackedTangent &t) const
{
#ifdef FS_NL_HAVE_SIMD
    t.groups.clear();
    t.layout = simd_layout_ver_;
    for (const ThreadSlice &sl : slices_)
        for (const SimdGroup &gr : sl.groups) {
            if (!gr.nb8) continue;
            PackedTangent::Group g;
            g.kind = gr.is_pl ? (gr.pl_small ? PackedTangent::PLS : PackedTangent::PL) : gr.is_nh ? PackedTangent::NH : cur_nlgeom_ ? PackedTangent::SVK : PackedTangent::LIN;
            g.curved = gr.is_curv;
            g.n_el = gr.n_el; g.blocks = gr.nb8;
            g.elems = gr.elems.data(); g.conn = gr.conn8.data();
            g.ji = gr.ji8.data(); g.wl = gr.wl8.data(); g.wm = gr.wm8.data();
            const size_t ns = (size_t)PackedTangent::vectors(g.kind, false), nsm = (size_t)PackedTangent::vectors(g.kind, true);
            if (gr.st8.size() >= 8 * ns * (size_t)gr.nb8 && gr.st8_sm.size() >= 8 * nsm * (size_t)gr.nb8) { g.st = gr.st8.data(); g.st_sm = gr.st8_sm.data(); g.yields = gr.pl_on.data(); }
            t.groups.push_back(g);
        }
    return true;
#else
    (void)t; return false;
#endif
}

void NlSolidProblem::use_device(NlElemDevice *d)
{
    own_history();
    dev_ = d;
    for (const auto &c : contributors_) c->allow_rounding(d != nullptr);
    if (!d) dev_tan_ = false; // the next one to read it packs it here
}

// Whether the card has a kernel for all elements, and what it takes
bool NlSolidProblem::device_elems(NlElems &e) const
{
#ifdef FS_NL_HAVE_SIMD
    if (!dev_ || !supports_f32_tangent() || reduced() || m_.has_transform || tie_on_ || aniso_ || law_ || !m_.pilot_eq.empty() || !rigid_.empty() || has_eig_ || has_sf_ ||
        m_.has_model_change || mip() || cur_perturbation_ || cur_pert_lin_buckle_ || is_linear_step(cur_step_) || is_dynamic_step(cur_step_) ||
        !m_.slaves.empty() || m_.nq_nodes != m_.n_nodes || !(lean_ || compact_state_) || (lean_ && hist_nl_ != cur_nlgeom_)) return false;
    static_assert(sizeof(GpHist) == 7 * sizeof(float));
    e.m = &m_;
    e.hist = lean_ ? hist_[0].t : nullptr;
    e.hist_ver = hist_ver_;
    e.nlgeom = cur_nlgeom_;
    e.loading = tan_load_;
    e.start = path_start();
    return true;
#else
    (void)e; return false;
#endif
}

bool NlSolidProblem::device_residual(const double *u)
{
    NlElems e;
    return device_elems(e) && dev_->residual(*this, e, u);
}

// The tangent at u_cur_nodes_ on the card
bool NlSolidProblem::device_tangent(double load_factor)
{
    dev_tan_ = host_tan_old_ = false;
    if (!dev_) return false;
#ifdef FS_NL_HAVE_SIMD
    NlElems e;
    bool ok = !dev_no_tan_ && !exact_scalar_tangent() && device_elems(e);
    if (ok) { rebuild_face_tan_cache(); ok = face_tan_cache_.empty(); }
    if (ok && lean_) { // the state belongs to the last residual
        std::atomic<bool> same{u_state_.size() == u_cur_nodes_.size()};
        auto look = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            if (same && std::memcmp(&u_state_[3 * (size_t)lo], &u_cur_nodes_[3 * (size_t)lo], 24 * (size_t)(hi - lo))) same = false;
        };
        if (same) fsspin::prange(m_.n_nodes, look);
        ok = same;
    }
    if (ok) {
        for (ThreadSlice &sl : slices_)
            for (SimdGroup &gr : sl.groups)
                if (gr.is_pl && gr.n_el > 0 && gr.pl_small != (!gr.is_curv && !cur_nlgeom_)) { set_plastic_form(gr); c_grp_ready_ = false; }
        if (dev_->tangent(*this, e, u_cur_nodes_.data())) {
            tan_lambda_ = load_factor;
            tan_use_committed_eig_ = false;
            st8_from_res_ = false;
            dev_tan_load_ = tan_load_;
            return dev_tan_ = host_tan_old_ = true;
        }
    }
#else
    (void)load_factor;
#endif
    dev_->forget();
    return false;
}

// After a commit it is the tangent of points that go on yielding
void NlSolidProblem::pack_device_tangent()
{
    own_history();
    host_tan_old_ = false;
    if (const char *e = std::getenv("FS_NL_TRACE"); e && std::atoi(e) != 0) std::fprintf(stderr, "  [G] the tangent of the card made on the host as well\n");
    if (compact_state_) {
        recompute_compact_state_from_u(u_cur_nodes_.data(), tan_lambda_, false);
        st8_is_tangent_ = true;
    } else {
        const bool load = tan_load_;
        if (state_new_ || !lean_) tan_load_ = dev_tan_load_;
        else tan_load_ = true;
        u_state_.swap(u_cur_nodes_);
        pack_tangent_state_f32(false);
        u_state_.swap(u_cur_nodes_);
        tan_load_ = load;
    }
    st4_dirty_ = true;
}

bool NlSolidProblem::pattern_holds() const
{
    bool all = true;
    for (const auto &c : contributors_) {
        if (!c->node_blocks_move()) continue;
        c->node_blocks([&](int i, int j, const double *) {
            if (!all) return;
            Term ti[2], tj[2];
            const int ni = terms_of(m_, i, ti), nj = terms_of(m_, j, tj);
            for (int x = 0; x < ni; x++) {
                const int *r0 = f_bcol_.data() + f_bptr_[(size_t)ti[x].q], *r1 = f_bcol_.data() + f_bptr_[(size_t)ti[x].q + 1];
                for (int y = 0; y < nj; y++) all = all && std::binary_search(r0, r1, tj[y].q);
            }
        });
    }
    return all;
}

void NlSolidProblem::init_fine_pattern() const
{
    if (f_pattern_ && f_active_ver_ == active_ver_ && f_contrib_ == contributors_.size() && (f_too_big_ || pattern_holds())) return;
    f_active_ver_ = active_ver_;
    f_contrib_ = contributors_.size();
    f_pattern_++;
    f_too_big_ = false;
    f_slave_els_.clear();
    NoInitVec<int>().swap(f_e2b_);
    const int nqn = m_.nq_nodes, E = m_.n_elems;
    auto qs_of = [&](int e, int *qs) {
        int cnt = 0;
        if (!elem_on(e)) return cnt;
        Term t[2];
        for (int a = 0; a < 10; a++)
            for (int k = 0, nt = terms_of(m_, m_.tets[10 * (size_t)e + (size_t)a], t); k < nt; k++)
                if (std::find(qs, qs + cnt, t[k].q) == qs + cnt) qs[cnt++] = t[k].q;
        return cnt;
    };
    std::vector<int> eptr((size_t)E + 1, 0), elist;
    elist.reserve(10 * (size_t)E);
    for (int e = 0; e < E; e++) {
        int qs[20];
        const int cnt = qs_of(e, qs);
        elist.insert(elist.end(), qs, qs + cnt);
        eptr[(size_t)e + 1] = (int)elist.size();
        const int *c = &m_.tets[10 * (size_t)e];
        if (cnt && std::any_of(c, c + 10, [&](int nd) { return m_.qn[(size_t)nd] < 0; })) f_slave_els_.push_back(e);
    }
    auto &iptr = f_nptr_, &ielem = f_nel_;
    iptr.assign((size_t)nqn + 1, 0);
    ielem.resize(elist.size());
    for (int q : elist) iptr[(size_t)q + 1]++;
    for (int p = 0; p < nqn; p++) iptr[(size_t)p + 1] += iptr[(size_t)p];
    {
        std::vector<int> at(iptr.begin(), iptr.end() - 1);
        for (int e = 0; e < E; e++)
            for (int k = eptr[(size_t)e]; k < eptr[(size_t)e + 1]; k++) ielem[(size_t)at[(size_t)elist[(size_t)k]]++] = e;
    }
    // Couplings that do not come from an element
    std::vector<std::pair<int, int>> xp;
    for (const auto &c : contributors_)
        c->node_blocks([&](int i, int j, const double *) {
            Term ti[2], tj[2];
            const int ni = terms_of(m_, i, ti), nj = terms_of(m_, j, tj);
            for (int x = 0; x < ni; x++)
                for (int y = 0; y < nj; y++) {
                    xp.emplace_back(ti[x].q, tj[y].q);
                    xp.emplace_back(tj[y].q, ti[x].q);
                }
        });
    std::vector<int> xptr((size_t)nqn + 1, 0), xcol(xp.size());
    for (const auto &v : xp) xptr[(size_t)v.first + 1]++;
    for (int p = 0; p < nqn; p++) xptr[(size_t)p + 1] += xptr[(size_t)p];
    {
        std::vector<int> at(xptr.begin(), xptr.end() - 1);
        for (const auto &v : xp) xcol[(size_t)at[(size_t)v.first]++] = v.second;
    }

    const int chunk = 512, n_chunk = (nqn + chunk - 1) / chunk;
    std::vector<std::vector<int>> cols((size_t)n_chunk);
    f_bptr_.assign((size_t)nqn + 1, 0);
    std::atomic<int> next{0};
    auto rows = [&](int) {
        std::vector<int> stamp((size_t)nqn, -1), row;
        for (int k; (k = next.fetch_add(1, std::memory_order_relaxed)) < n_chunk;)
            for (int p = k * chunk; p < std::min(nqn, (k + 1) * chunk); p++) {
                row.assign(1, p);
                stamp[(size_t)p] = p;
                auto take = [&](int q) { if (stamp[(size_t)q] != p) { stamp[(size_t)q] = p; row.push_back(q); } };
                for (int i = iptr[(size_t)p]; i < iptr[(size_t)p + 1]; i++) {
                    const size_t e = (size_t)ielem[(size_t)i];
                    for (int z = eptr[e]; z < eptr[e + 1]; z++) take(elist[(size_t)z]);
                }
                for (int i = xptr[(size_t)p]; i < xptr[(size_t)p + 1]; i++) take(xcol[(size_t)i]);
                std::sort(row.begin(), row.end());
                f_bptr_[(size_t)p + 1] = (int)row.size();
                cols[(size_t)k].insert(cols[(size_t)k].end(), row.begin(), row.end());
            }
    };
    if (use_spin_) fsspin::pfor(nt_, rows);
    else rows(0);
    long long nb = 0;
    for (const auto &c : cols) nb += (long long)c.size();
    if (9 * nb > 2147483647LL) { f_too_big_ = true; f_bptr_.clear(); return; }
    for (int p = 0; p < nqn; p++) f_bptr_[(size_t)p + 1] += f_bptr_[(size_t)p];
    f_bcol_.resize((size_t)nb);
    for (int k = 0; k < n_chunk; k++)
        std::copy(cols[(size_t)k].begin(), cols[(size_t)k].end(), f_bcol_.begin() + f_bptr_[(size_t)(k * chunk)]);
}

void NlSolidProblem::bulk_tangent(int e, double *ke) const
{
    const auto &mp = m_.materials[m_.single_material ? 0 : (size_t)m_.elem_mat[(size_t)e]];
    ElemGp loc;
    const GpState *est = loc.st;
    const PlasticGpCache *epc = nullptr;
    NhGpCache loc_nh[4];
    if (compact_state_) {
        eval_elem_gp_state(m_, u_cur_nodes_.data(), e, cur_nlgeom_, elem_is_curv_[(size_t)e] != 0, loc.st, loc_nh, cur_pert_lin_buckle_);
        mip_elem(e, loc.st);
    } else est = elem_gp(e, loc, &epc);
    std::fill(ke, ke + 900, 0.0);
    for (int g = 0; g < 4; g++) {
        const size_t gid = 4 * (size_t)e + (size_t)g;
        const GpState &st = est[g];
        const NhGpCache *nh = !mp.is_hyperelastic ? nullptr : compact_state_ ? &loc_nh[g] : nh_cache_valid_ ? &nh_cache_[gid] : nullptr;
        double G[30];
        gp::grads(dN4_ + 30 * g, &m_.jinv[9 * gid], G);
        const double w = m_.wdet[gid];
        for (int col = 0; col < 30; col++) {
            double dF[9] = {0}, dP[9];
            for (int i = 0; i < 3; i++) dF[3 * (col % 3) + i] = G[3 * (col / 3) + i];
            eval_gp_dP(mp, cur_nlgeom_, cur_nlgeom_, false, st, nh, epc ? epc + g : nullptr, dF, dP,
                       eig_svk_.empty() ? nullptr : &eig_svk_[gid]);
            for (int a = 0; a < 10; a++)
                for (int i = 0; i < 3; i++)
                    ke[30 * (3 * a + i) + col] += w * (dP[3 * i] * G[3 * a] + dP[3 * i + 1] * G[3 * a + 1] + dP[3 * i + 2] * G[3 * a + 2]);
        }
    }
}

void NlSolidProblem::elem_tangent(int e, double *ke) const
{
    if (law_only(e)) {
        std::fill(ke, ke + 900, 0.0);
        for (const auto &c : contributors_) c->add_elem_tangent(e, ke);
        return;
    }
    bulk_tangent(e, ke);
    for (const auto &c : contributors_) c->add_elem_tangent(e, ke);
}

#ifdef FS_NL_HAVE_SIMD
void NlSolidProblem::elem_tangent8(const SimdGroup &gr, int b, double ke[8][900]) const
{
    // The columns are the forces of unit displacements, eight elements at a time
    const size_t mk = gr.is_pl ? 2 : gr.is_nh ? 1 : 0, nj = gr.is_curv ? 36 : 9, nw = gr.is_curv ? 4 : 1, ns = mk == 2 ? (gr.pl_small ? 54 : 116) : mk == 1 ? 68 : 60;
    const size_t at = (size_t)b;
    const fs_v8f *st = reinterpret_cast<const fs_v8f *>(gr.st8.data()) + at * ns;
    const fs_v8f *ji = mk ? nullptr : reinterpret_cast<const fs_v8f *>(gr.ji8.data()) + at * nj;
    const fs_v8f *wl = mk ? nullptr : reinterpret_cast<const fs_v8f *>(gr.wl8.data()) + at * nw;
    const fs_v8f *wm = mk ? nullptr : reinterpret_cast<const fs_v8f *>(gr.wm8.data()) + at * nw;
    const int nv = std::min(8, gr.n_el - 8 * b);
    fs_v8f ue[30], fe[30];
    std::memset(ue, 0, sizeof ue);
    for (int col = 0; col < 30; col++) {
        ue[col] = fs_v8f{1, 1, 1, 1, 1, 1, 1, 1};
        if (mk == 1) fs_nl_nh_apply_b8f(st, ue, fe);
        else if (mk == 2 && gr.pl_small) fs_nl_pls_apply_b8f(st, st + 18, 9, ue, fe);
        else if (mk == 2) fs_nl_pl_apply_b8f(st, ue, fe);
        else if (!cur_nlgeom_) { // F = I and no stress in the tangent: st8 is not kept up to date
            if (gr.is_curv) fs_nl_lin_apply_b8f_curv(ji, wl, wm, ue, fe);
            else fs_nl_lin_apply_b8f_aff(ji, wl, wm, ue, fe);
        }
        else if (gr.is_curv) fs_nl_svk_apply_b8f_curv(ji, wl, wm, st, ue, fe);
        else fs_nl_svk_apply_b8f_aff(ji, wl, wm, st, ue, fe);
        ue[col] = fs_v8f{0, 0, 0, 0, 0, 0, 0, 0};
        const float *f = reinterpret_cast<const float *>(fe);
        for (int l = 0; l < nv; l++)
            for (int r = 0; r < 30; r++) ke[l][30 * r + col] = (double)f[8 * r + l];
    }
    for (int l = 0; l < nv; l++)
        for (const auto &c : contributors_) c->add_elem_tangent(gr.elems[(size_t)(8 * b + l)], ke[l]);
}
#endif

template <class Add> void NlSolidProblem::fine_couplings(const Add &add_blk, bool exact) const
{
    // Couplings with rigid bodies, u = u_ref + theta x r
    if (!f_slave_els_.empty()) {
        const size_t ns = f_slave_els_.size(), batch = 256;
        std::vector<double> kes(900 * std::min(ns, batch));
        for (size_t s0 = 0; s0 < ns; s0 += batch) {
            const size_t s1 = std::min(ns, s0 + batch);
            auto part = [&](int t) {
                for (size_t i = s0 + (s1 - s0) * (size_t)t / (size_t)nt_; i < s0 + (s1 - s0) * (size_t)(t + 1) / (size_t)nt_; i++)
                    elem_tangent(f_slave_els_[i], &kes[900 * (i - s0)]);
            };
            if (use_spin_) fsspin::pfor(nt_, part);
            else for (int t = 0; t < nt_; t++) part(t);
            for (size_t i = s0; i < s1; i++) {
                const int *c = &m_.tets[10 * (size_t)f_slave_els_[i]];
                Term tm[10][2];
                int nt[10];
                for (int a = 0; a < 10; a++) nt[a] = terms_of(m_, c[a], tm[a]);
                double K[9];
                for (int a = 0; a < 10; a++)
                    for (int b = 0; b < 10; b++) {
                        if (nt[a] == 1 && nt[b] == 1) continue;
                        for (int x = 0; x < nt[a]; x++)
                            for (int y = 0; y < nt[b]; y++) {
                                term_block_nl(m_, &kes[900 * (i - s0)], 30, a, tm[a][x], b, tm[b][y], K);
                                add_blk(tm[a][x].q, tm[b][y].q, K);
                            }
                    }
            }
        }
    }
    for (size_t b = 0; b < rigid_trial_.size(); b++) {
        const int p = rigid_rot_[b];
        double K[9];
        if (m_.has_transform) rot_blk_nl(&m_.node_Q[9 * (size_t)p], rigid_trial_[b].K, &m_.node_Q[9 * (size_t)p], K);
        else std::copy_n(rigid_trial_[b].K, 9, K);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < i; j++) K[3 * i + j] = K[3 * j + i] = 0.5 * (K[3 * i + j] + K[3 * j + i]);
        add_blk(p, p, K);
    }
    for (const auto &c : contributors_) {
        const double gain = dynamic_cast<const TieContributor *>(c.get()) ? 1.0 + tie_gain_ : 1.0;
        auto add = [&](int i, int j, const double *k0) {
            double k[9];
            for (int x = 0; x < 9; x++) k[x] = gain * k0[x];
            Term ti[2], tj[2];
            const int ni = terms_of(m_, i, ti), nj = terms_of(m_, j, tj);
            double K[9];
            for (int x = 0; x < ni; x++)
                for (int y = 0; y < nj; y++) {
                    term_block_nl(m_, k, 3, 0, ti[x], 0, tj[y], K);
                    add_blk(ti[x].q, tj[y].q, K);
                }
        };
        if (exact) c->tangent_blocks(add);
        else c->node_blocks(add);
    }
}

bool NlSolidProblem::fine_rows(SpChol<float>::Rows &rows) const
{
    if (!law_ || !law_->full() || dyn_ || aniso_) return false;
    for (int e = 0; e < m_.n_elems; e++) if (elem_on(e) && !law_only(e)) return false;
    struct Block { int p, q; double K[9]; };
    struct More { std::vector<int> ptr; std::vector<Block> of; };
    auto more = std::make_shared<More>();
    fine_couplings([&](int p, int q, const double *K) {
        more->of.push_back({p, q, {}});
        std::copy_n(K, 9, more->of.back().K);
    });
    if (sizeof(Block) * more->of.size() > sizeof(float) * f_bcol_.size()) return false; // no longer small against the values
    std::stable_sort(more->of.begin(), more->of.end(), [](const Block &a, const Block &b) { return a.p < b.p; });
    if (!more->of.empty()) {
        more->ptr.assign((size_t)m_.nq_nodes + 1, 0);
        for (const Block &b : more->of) more->ptr[(size_t)b.p + 1]++;
        for (int p = 0; p < m_.nq_nodes; p++) more->ptr[(size_t)p + 1] += more->ptr[(size_t)p];
    }
    rows = [this, more](int p, double *v, int *place) {
        const int k0 = f_bptr_[(size_t)p], k1 = f_bptr_[(size_t)p + 1];
        const size_t w = 3 * (size_t)(k1 - k0);
        std::fill(v, v + 3 * w, 0.0);
        for (int k = k0; k < k1; k++) place[f_bcol_[(size_t)k]] = k - k0;
        auto add = [&](int q, const double *K) {
            const int k = place[q];
            if (k < 0 || k >= k1 - k0 || f_bcol_[(size_t)(k0 + k)] != q) return; // not in the pattern
            double *to = v + 3 * (size_t)k;
            for (size_t i = 0; i < 3; i++)
                for (size_t j = 0; j < 3; j++) to[i * w + j] += K[3 * i + j];
        };
        for (int x = f_nptr_[(size_t)p]; x < f_nptr_[(size_t)p + 1]; x++) {
            const int e = f_nel_[(size_t)x], *c = &m_.tets[10 * (size_t)e];
            int a = 0;
            while (a < 10 && m_.qn[(size_t)c[a]] != p) a++;
            if (a == 10) continue; // the reference node of a rigid body that holds a node of e
            double K[10][9], R[9];
            law_->node_tangent(e, a, K);
            for (int b = 0; b < 10; b++) {
                const int q = m_.qn[(size_t)c[b]];
                if (q < 0) continue;
                if (m_.has_transform) {
                    rot_blk_nl(&m_.node_Q[9 * (size_t)p], K[b], &m_.node_Q[9 * (size_t)q], R);
                    add(q, R);
                } else add(q, K[b]);
            }
        }
        if (!more->of.empty())
            for (int x = more->ptr[(size_t)p]; x < more->ptr[(size_t)p + 1]; x++) add(more->of[(size_t)x].q, more->of[(size_t)x].K);
        const char *pf = step_fixed().data();
        for (int i = 0; i < 3; i++)
            for (int k = k0; k < k1; k++)
                for (int j = 0; j < 3; j++, v++) {
                    const int c = 3 * f_bcol_[(size_t)k] + j;
                    if (pf[3 * p + i] || pf[c]) *v = 0.0;
                    if (c == 3 * p + i && *v == 0.0) *v = mean_diag_;
                }
    };
    return true;
}

void NlSolidProblem::drop_fine_pattern() const
{
    f_contrib_ = (size_t)-1; // the next one builds it again
    NoInitVec<int>().swap(f_e2b_);
    NoInitVec<int>().swap(f_bcol_);
    for (std::vector<int> *v : {&f_bptr_, &f_nptr_, &f_nel_, &f_slave_els_}) std::vector<int>().swap(*v);
}

bool NlSolidProblem::assemble_fine_tangent(FineMatrix &A, bool values) const
{
    ensure_host_tangent();
    init_fine_pattern();
    if (f_too_big_) return false;
    const int nqn = m_.nq_nodes;
    if (A.pattern != f_pattern_) {
        A.n = 3 * nqn;
        A.first.resize((size_t)nqn + 1);
        for (int p = 0; p <= nqn; p++) A.first[(size_t)p] = 3 * p;
        A.ptr.clear();
        A.col.clear();
        if (!A.on_demand) {
            A.ptr = f_bptr_;
            A.col.assign(f_bcol_.begin(), f_bcol_.end());
        }
        A.pattern = f_pattern_;
    }
    A.of_ptr = f_bptr_.data();
    A.of_col = f_bcol_.data();
    A.rows = nullptr;
    if (!values) return true;
    if (A.on_demand && fine_rows(A.rows)) {
        NoInitVec<float>().swap(A.val);
        NoInitVec<double>().swap(A.val2);
        return true;
    }
    const size_t nnz = 9 * f_bcol_.size();
    if (A.twice) { NoInitVec<float>().swap(A.val); A.val2.resize(nnz); fine_values(A.val2.data(), A.exact_couplings); }
    else { NoInitVec<double>().swap(A.val2); A.val.resize(nnz); fine_values(A.val.data(), A.exact_couplings); }
    return true;
}

template <class V> void NlSolidProblem::fine_values(V *val, bool exact) const
{
    const int nqn = m_.nq_nodes;
    auto over = [&](std::ptrdiff_t n, auto &&fn) {
        if (use_spin_ && n >= 512) fsspin::prange(n, fn);
        else fn(0, n);
    };
    auto zero = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        std::fill(val + 9 * (size_t)f_bptr_[(size_t)lo], val + 9 * (size_t)f_bptr_[(size_t)hi], V(0));
    };
    over(nqn, zero);
    if (f_e2b_.empty()) {
        f_e2b_.resize(100 * (size_t)m_.n_elems);
        auto map = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t e = lo; e < hi; e++) {
                const int *c = &m_.tets[10 * (size_t)e];
                int *to = &f_e2b_[100 * (size_t)e];
                std::fill(to, to + 100, -1);
                if (!elem_on((int)e)) continue;
                for (int a = 0; a < 10; a++) {
                    const int p = m_.qn[(size_t)c[a]];
                    if (p < 0) continue;
                    const int *r0 = f_bcol_.data() + f_bptr_[(size_t)p], *r1 = f_bcol_.data() + f_bptr_[(size_t)p + 1];
                    for (int b = 0; b < 10; b++) {
                        const int q = m_.qn[(size_t)c[b]];
                        if (q >= 0) to[10 * a + b] = (int)(std::lower_bound(r0, r1, q) - f_bcol_.data());
                    }
                }
            }
        };
        if (use_spin_) fsspin::prange(m_.n_elems, map);
        else map(0, m_.n_elems);
    }
    // Adds a 3 x 3 block; k: its place among the blocks of row p
    auto add_at = [&](int p, int k, const double *K) {
        const size_t b0 = (size_t)f_bptr_[(size_t)p], w = 3 * ((size_t)f_bptr_[(size_t)p + 1] - b0);
        V *to = val + 9 * b0 + 3 * ((size_t)k - b0);
        for (size_t i = 0; i < 3; i++)
            for (size_t j = 0; j < 3; j++) to[i * w + j] += (V)K[3 * i + j];
    };
    auto add_blk = [&](int p, int q, const double *K) {
        const int *r0 = f_bcol_.data() + f_bptr_[(size_t)p], *r1 = f_bcol_.data() + f_bptr_[(size_t)p + 1], *r = std::lower_bound(r0, r1, q);
        if (r != r1 && *r == q) add_at(p, (int)(r - f_bcol_.data()), K);
    };
    // The rows of the nodes [lo, hi), from the couplings between nodes that are unknowns themselves
    auto scatter = [&](int e, const double *ke, int lo, int hi) {
        const int *c = &m_.tets[10 * (size_t)e], *to = &f_e2b_[100 * (size_t)e];
        double K[9], R[9];
        for (int a = 0; a < 10; a++) {
            if (c[a] < lo || c[a] >= hi) continue;
            for (int b = 0; b < 10; b++) {
                if (to[10 * a + b] < 0) continue;
                const int p = m_.qn[(size_t)c[a]];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) K[3 * i + j] = ke[30 * (3 * a + i) + 3 * b + j];
                if (m_.has_transform) {
                    rot_blk_nl(&m_.node_Q[9 * (size_t)p], K, &m_.node_Q[9 * (size_t)m_.qn[(size_t)c[b]]], R);
                    add_at(p, to[10 * a + b], R);
                } else {
                    add_at(p, to[10 * a + b], K);
                }
            }
        }
    };
    bool simd = false;
#ifdef FS_NL_HAVE_SIMD
    ensure_simd_layout();
    simd = supports_f32_tangent();
#endif
    auto elems = [&](int t) {
        alignas(32) double ke[8][900];
#ifdef FS_NL_HAVE_SIMD
        if (simd) {
            const ThreadSlice &sl = slices_[(size_t)t];
            for (const SimdGroup &gr : sl.groups)
                for (int b = 0; b < gr.nb8; b++) {
                    if constexpr (std::is_same_v<V, double>) { // elem_tangent8 has the digits of single precision only
                        for (int l = 0; l < std::min(8, gr.n_el - 8 * b); l++) {
                            elem_tangent(gr.elems[(size_t)(8 * b + l)], ke[0]);
                            scatter(gr.elems[(size_t)(8 * b + l)], ke[0], sl.lo, sl.hi);
                        }
                        continue;
                    }
                    elem_tangent8(gr, b, ke);
                    for (int l = 0; l < std::min(8, gr.n_el - 8 * b); l++) scatter(gr.elems[(size_t)(8 * b + l)], ke[l], sl.lo, sl.hi);
                }
            if (law_ && law_->full())
                for (const SimdGroup &gr : sl.law)
                    for (int i : gr.elems) {
                        elem_tangent(law_->element(i), ke[0]);
                        scatter(law_->element(i), ke[0], sl.lo, sl.hi);
                    }
            return;
        }
#endif
        for (const auto *list : {&el_in_[(size_t)t], &el_bd_[(size_t)t]})
            for (int e : *list) {
                elem_tangent(e, ke[0]);
                scatter(e, ke[0], nlo_[(size_t)t], nlo_[(size_t)t + 1]);
            }
    };
    if (use_spin_) fsspin::pfor(nt_, elems);
    else for (int t = 0; t < nt_; t++) elems(t);

    fine_couplings(add_blk, exact);

    const char *pf = step_fixed().data();
    const double md = mean_diag_;
    auto finish = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t p = lo; p < hi; p++) {
            V *v = val + 9 * (size_t)f_bptr_[(size_t)p];
            for (int i = 0; i < 3; i++) {
                const int r = 3 * (int)p + i;
                for (int k = f_bptr_[(size_t)p]; k < f_bptr_[(size_t)p + 1]; k++)
                    for (int j = 0; j < 3; j++, v++) {
                        const int c = 3 * f_bcol_[(size_t)k] + j;
                        if (pf[r] || pf[c]) *v = V(0);
                        if (c == r && *v == V(0)) *v = (V)md;
                    }
            }
        }
    };
    over(nqn, finish);
}

} // namespace fs
