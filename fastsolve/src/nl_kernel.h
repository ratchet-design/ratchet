/* High-throughput batched AVX2/FMA C3D10 nonlinear kernels (Total Lagrangian SVK & Neo-Hookean).
 *
 * Uses the exact factored GB4 / CB4 / S4 reference pullback and pushforward from tet10_kernel.h
 * generalized to non-symmetric 3x3 first Piola-Kirchhoff stress P and incremental tangent dP.
 *
 * Pre-packed per-Newton-step SoA layout:
 *   SVK state per GP (15 vectors): F[9], wS[6]  (where wS = wdet * S)
 *     plus per-batch wlam, wmu (1 each for affine, 4 each for curved).
 *   Neo-Hookean state per GP (17 vectors): J^{-1} F^{-1}[9], k0 F F^T[6], c1, m3 (see FS_NL_NH_SPATIAL_APPLY_BODY)
 *     where k0 = w * 2*C10*J^{-2/3}, k1 = I1/3, k2 = (w/D1)*J*(2J-1),
 *           k3 = w*(2/D1*J*(J-1) - 2*C10*J^{-2/3}*I1/3).
 *   Zero pow() calls and zero matrix inversions inside the Krylov inner loop!
 */
#ifndef FS_NL_KERNEL_H
#define FS_NL_KERNEL_H

#include "tet10_kernel.h"

#if defined(__GNUC__) && !defined(__OPENCL_VERSION__) && !defined(FS_NO_BATCH4)
#define FS_NL_HAVE_SIMD 1
#include <math.h>

/* Generic macro for SVK tangent apply: fe = K_{T,e} ue
 * VEC = fs_v4 (double x 4) or fs_v8f (float x 8), REAL = double or float
 * STEP = 0 (affine reference geometry: 1 jinv[9] + 1 wlam/wmu) or 1 (curved: 4 jinv[36] + 4 wlam/wmu)
 */
#define FS_NL_SVK_APPLY_BODY(VEC, REAL, STEP) do { \
    const REAL GB4 = (REAL)4.0 * (REAL)0.1381966011250105; \
    const REAL CB4 = GB4 - (REAL)1.0; \
    const REAL S4  = (REAL)4.0 * ((REAL)0.5854101966249685 - (REAL)0.1381966011250105); \
    VEC rb[9], ps[9]; \
    int i, g; \
    _Pragma("GCC unroll 3") \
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
    VEC wl = wlam[0], wm = wmu[0], two_wm = (REAL)2.0 * wm; \
    _Pragma("GCC unroll 4") \
    for (g = 0; g < 4; g++) { \
        if (STEP && g > 0) { \
            const VEC *ji = jinv + 9 * g; \
            J00 = ji[0]; J01 = ji[1]; J02 = ji[2]; \
            J10 = ji[3]; J11 = ji[4]; J12 = ji[5]; \
            J20 = ji[6]; J21 = ji[7]; J22 = ji[8]; \
            wl = wlam[g]; wm = wmu[g]; two_wm = (REAL)2.0 * wm; \
        } \
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21; \
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24; \
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27; \
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9; \
        VEC dF00, dF01, dF02, dF10, dF11, dF12, dF20, dF21, dF22; \
        { \
            const VEC r0 = rb[0] + S4 * (ue[ib + 0] - ue[ia + 0]); \
            const VEC r1 = rb[1] + S4 * (ue[ic + 0] - ue[ia + 0]); \
            const VEC r2 = rb[2] + S4 * (ue[id + 0] - ue[ia + 0]); \
            dF00 = r0*J00 + r1*J10 + r2*J20; dF01 = r0*J01 + r1*J11 + r2*J21; dF02 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const VEC r0 = rb[3] + S4 * (ue[ib + 1] - ue[ia + 1]); \
            const VEC r1 = rb[4] + S4 * (ue[ic + 1] - ue[ia + 1]); \
            const VEC r2 = rb[5] + S4 * (ue[id + 1] - ue[ia + 1]); \
            dF10 = r0*J00 + r1*J10 + r2*J20; dF11 = r0*J01 + r1*J11 + r2*J21; dF12 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const VEC r0 = rb[6] + S4 * (ue[ib + 2] - ue[ia + 2]); \
            const VEC r1 = rb[7] + S4 * (ue[ic + 2] - ue[ia + 2]); \
            const VEC r2 = rb[8] + S4 * (ue[id + 2] - ue[ia + 2]); \
            dF20 = r0*J00 + r1*J10 + r2*J20; dF21 = r0*J01 + r1*J11 + r2*J21; dF22 = r0*J02 + r1*J12 + r2*J22; \
        } \
        const VEC *st = gp_state + 15 * g; \
        const VEC F00 = st[0], F01 = st[1], F02 = st[2]; \
        const VEC F10 = st[3], F11 = st[4], F12 = st[5]; \
        const VEC F20 = st[6], F21 = st[7], F22 = st[8]; \
        const VEC s00 = st[9], s11 = st[10], s22 = st[11], s01 = st[12], s12 = st[13], s02 = st[14]; \
        /* dE = 0.5*(F^T dF + dF^T F) */ \
        const VEC e00 = F00*dF00 + F10*dF10 + F20*dF20; \
        const VEC e11 = F01*dF01 + F11*dF11 + F21*dF21; \
        const VEC e22 = F02*dF02 + F12*dF12 + F22*dF22; \
        const VEC e01 = F00*dF01 + F10*dF11 + F20*dF21 + dF00*F01 + dF10*F11 + dF20*F21; /* 2 * dE01 */ \
        const VEC e12 = F01*dF02 + F11*dF12 + F21*dF22 + dF01*F02 + dF11*F12 + dF21*F22; /* 2 * dE12 */ \
        const VEC e02 = F00*dF02 + F10*dF12 + F20*dF22 + dF00*F02 + dF10*F12 + dF20*F22; /* 2 * dE02 */ \
        const VEC tr = wl * (e00 + e11 + e22); \
        const VEC ds00 = tr + two_wm * e00; \
        const VEC ds11 = tr + two_wm * e11; \
        const VEC ds22 = tr + two_wm * e22; \
        const VEC ds01 = wm * e01; \
        const VEC ds12 = wm * e12; \
        const VEC ds02 = wm * e02; \
        /* w * dP = F * (w*dS) + dF * (w*S) -> row by row pushforward */ \
        _Pragma("GCC unroll 3") \
        for (i = 0; i < 3; i++) { \
            const VEC Fi0 = (i == 0) ? F00 : (i == 1) ? F10 : F20; \
            const VEC Fi1 = (i == 0) ? F01 : (i == 1) ? F11 : F21; \
            const VEC Fi2 = (i == 0) ? F02 : (i == 1) ? F12 : F22; \
            const VEC di0 = (i == 0) ? dF00 : (i == 1) ? dF10 : dF20; \
            const VEC di1 = (i == 0) ? dF01 : (i == 1) ? dF11 : dF21; \
            const VEC di2 = (i == 0) ? dF02 : (i == 1) ? dF12 : dF22; \
            const VEC pi0 = (Fi0*ds00 + Fi1*ds01 + Fi2*ds02) + (di0*s00 + di1*s01 + di2*s02); \
            const VEC pi1 = (Fi0*ds01 + Fi1*ds11 + Fi2*ds12) + (di0*s01 + di1*s11 + di2*s12); \
            const VEC pi2 = (Fi0*ds02 + Fi1*ds12 + Fi2*ds22) + (di0*s02 + di1*s12 + di2*s22); \
            const VEC q1 = pi0*J00 + pi1*J01 + pi2*J02; \
            const VEC q2 = pi0*J10 + pi1*J11 + pi2*J12; \
            const VEC q3 = pi0*J20 + pi1*J21 + pi2*J22; \
            const VEC q0 = -(q1 + q2 + q3); \
            ps[3 * i + 0] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3; \
            const VEC sq0 = S4 * q0, sq1 = S4 * q1, sq2 = S4 * q2, sq3 = S4 * q3; \
            if (g == 0) { fe[0 + i] = sq0; fe[12 + i] = sq1; fe[18 + i] = sq2; fe[21 + i] = sq3; } \
            else if (g == 1) { fe[12 + i] += sq0; fe[3 + i] = sq1; fe[15 + i] = sq2; fe[24 + i] = sq3; } \
            else if (g == 2) { fe[18 + i] += sq0; fe[15 + i] += sq1; fe[6 + i] = sq2; fe[27 + i] = sq3; } \
            else { fe[21 + i] += sq0; fe[24 + i] += sq1; fe[27 + i] += sq2; fe[9 + i] = sq3; } \
        } \
    } \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const VEC q1 = ps[3 * i + 0], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2]; \
        const VEC q0 = -(q1 + q2 + q3); \
        fe[0 + i] += CB4 * q0; fe[3 + i] += CB4 * q1; fe[6 + i] += CB4 * q2; fe[9 + i] += CB4 * q3; \
        const VEC t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0); \
        fe[12 + i] += t01; fe[27 + i] -= t01; \
        fe[15 + i] += t12; fe[21 + i] -= t12; \
        fe[18 + i] += t20; fe[24 + i] -= t20; \
    } \
} while (0)

/* Neo-Hookean exact spatial tangent apply (17 vectors per GP, or 17 vectors/elem for SM_1GP=1):
 *   st[0..8]  = J_cur   = J^{-1} * F^{-1}  (3x3 row-major)
 *   st[9..14] = b_tilde = k0 * (F * F^T)   (sym: 00, 11, 22, 01, 12, 02)
 *   st[15]    = c1      = (2/3)*k0*k1 + 2*w*k2
 *   st[16]    = m3      = -w*k3
 * Exact pushforward of w*dP*F^T = (l - (2/3)*tr(l)*I)*b_tilde + (c1*tr(l) - (2/3)*(b_tilde:l))*I + m3*l^T
 * with l = r * J_cur and q = (w*dP*F^T) * J_cur^T. Exact for both affine and curved elements (zero jinv loads).
 */
#define FS_NL_NH_SPATIAL_APPLY_BODY(VEC, REAL, SM_1GP) do { \
    const REAL GB4 = (REAL)4.0 * (REAL)0.1381966011250105; \
    const REAL CB4 = GB4 - (REAL)1.0; \
    const REAL S4  = (REAL)4.0 * ((REAL)0.5854101966249685 - (REAL)0.1381966011250105); \
    const REAL M23 = (REAL)(-2.0 / 3.0); \
    VEC rb[9], ps[9]; \
    int i, g; \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const VEC u0 = ue[0 + i], u1 = ue[3 + i], u2 = ue[6 + i], u3 = ue[9 + i]; \
        const VEC u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i], u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const VEC b0 = CB4 * u0 + GB4 * (u4 + u6 + u7); \
        rb[3 * i + 0] = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0; \
        rb[3 * i + 1] = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0; \
        rb[3 * i + 2] = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0; \
        ps[3 * i + 0] = ps[3 * i + 1] = ps[3 * i + 2] = u0 - u0; \
    } \
    VEC J00 = gp_state[0], J01 = gp_state[1], J02 = gp_state[2]; \
    VEC J10 = gp_state[3], J11 = gp_state[4], J12 = gp_state[5]; \
    VEC J20 = gp_state[6], J21 = gp_state[7], J22 = gp_state[8]; \
    VEC b00 = gp_state[9], b11 = gp_state[10], b22 = gp_state[11]; \
    VEC b01 = gp_state[12], b12 = gp_state[13], b02 = gp_state[14]; \
    VEC c1  = gp_state[15], m3  = gp_state[16]; \
    _Pragma("GCC unroll 4") \
    for (g = 0; g < 4; g++) { \
        if (!SM_1GP && g > 0) { \
            const VEC *st = gp_state + 17 * g; \
            J00 = st[0]; J01 = st[1]; J02 = st[2]; \
            J10 = st[3]; J11 = st[4]; J12 = st[5]; \
            J20 = st[6]; J21 = st[7]; J22 = st[8]; \
            b00 = st[9]; b11 = st[10]; b22 = st[11]; \
            b01 = st[12]; b12 = st[13]; b02 = st[14]; \
            c1  = st[15]; m3  = st[16]; \
        } \
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21; \
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24; \
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27; \
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9; \
        VEC l00, l01, l02, l10, l11, l12, l20, l21, l22; \
        { \
            const VEC r0 = rb[0] + S4 * (ue[ib + 0] - ue[ia + 0]); \
            const VEC r1 = rb[1] + S4 * (ue[ic + 0] - ue[ia + 0]); \
            const VEC r2 = rb[2] + S4 * (ue[id + 0] - ue[ia + 0]); \
            l00 = r0*J00 + r1*J10 + r2*J20; l01 = r0*J01 + r1*J11 + r2*J21; l02 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const VEC r0 = rb[3] + S4 * (ue[ib + 1] - ue[ia + 1]); \
            const VEC r1 = rb[4] + S4 * (ue[ic + 1] - ue[ia + 1]); \
            const VEC r2 = rb[5] + S4 * (ue[id + 1] - ue[ia + 1]); \
            l10 = r0*J00 + r1*J10 + r2*J20; l11 = r0*J01 + r1*J11 + r2*J21; l12 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const VEC r0 = rb[6] + S4 * (ue[ib + 2] - ue[ia + 2]); \
            const VEC r1 = rb[7] + S4 * (ue[ic + 2] - ue[ia + 2]); \
            const VEC r2 = rb[8] + S4 * (ue[id + 2] - ue[ia + 2]); \
            l20 = r0*J00 + r1*J10 + r2*J20; l21 = r0*J01 + r1*J11 + r2*J21; l22 = r0*J02 + r1*J12 + r2*J22; \
        } \
        const VEC tr = l00 + l11 + l22; \
        const VEC bl = b00*l00 + b11*l11 + b22*l22 + b01*(l01 + l10) + b12*(l12 + l21) + b02*(l02 + l20); \
        const VEC a_b = M23 * tr; \
        const VEC a_I = c1 * tr + M23 * bl; \
        const VEC ld00 = l00 + a_b, ld11 = l11 + a_b, ld22 = l22 + a_b; \
        _Pragma("GCC unroll 3") \
        for (i = 0; i < 3; i++) { \
            const VEC li0 = (i == 0) ? ld00 : (i == 1) ? l10  : l20; \
            const VEC li1 = (i == 0) ? l01  : (i == 1) ? ld11 : l21; \
            const VEC li2 = (i == 0) ? l02  : (i == 1) ? l12  : ld22; \
            const VEC lt0 = (i == 0) ? l00  : (i == 1) ? l01  : l02; \
            const VEC lt1 = (i == 0) ? l10  : (i == 1) ? l11  : l12; \
            const VEC lt2 = (i == 0) ? l20  : (i == 1) ? l21  : l22; \
            VEC t0 = (li0*b00 + li1*b01 + li2*b02) + m3*lt0; \
            VEC t1 = (li0*b01 + li1*b11 + li2*b12) + m3*lt1; \
            VEC t2 = (li0*b02 + li1*b12 + li2*b22) + m3*lt2; \
            if (i == 0) t0 += a_I; \
            else if (i == 1) t1 += a_I; \
            else t2 += a_I; \
            const VEC q1 = t0*J00 + t1*J01 + t2*J02; \
            const VEC q2 = t0*J10 + t1*J11 + t2*J12; \
            const VEC q3 = t0*J20 + t1*J21 + t2*J22; \
            const VEC q0 = -(q1 + q2 + q3); \
            ps[3 * i + 0] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3; \
            const VEC sq0 = S4 * q0, sq1 = S4 * q1, sq2 = S4 * q2, sq3 = S4 * q3; \
            if (g == 0) { fe[0 + i] = sq0; fe[12 + i] = sq1; fe[18 + i] = sq2; fe[21 + i] = sq3; } \
            else if (g == 1) { fe[12 + i] += sq0; fe[3 + i] = sq1; fe[15 + i] = sq2; fe[24 + i] = sq3; } \
            else if (g == 2) { fe[18 + i] += sq0; fe[15 + i] += sq1; fe[6 + i] = sq2; fe[27 + i] = sq3; } \
            else { fe[21 + i] += sq0; fe[24 + i] += sq1; fe[27 + i] += sq2; fe[9 + i] = sq3; } \
        } \
    } \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const VEC q1 = ps[3 * i + 0], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2]; \
        const VEC q0 = -(q1 + q2 + q3); \
        fe[0 + i] += CB4 * q0; fe[3 + i] += CB4 * q1; fe[6 + i] += CB4 * q2; fe[9 + i] += CB4 * q3; \
        const VEC t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0); \
        fe[12 + i] += t01; fe[27 + i] -= t01; \
        fe[15 + i] += t12; fe[21 + i] -= t12; \
        fe[18 + i] += t20; fe[24 + i] -= t20; \
    } \
} while (0)

/* J2 plasticity (small-strain & Simo-1988 finite-strain) exact spatial tangent apply (29 vectors/GP, or 29/elem for SM_1GP=1):
 *   st[0..8]   = J_cur   = J^{-1} * F^{-1}  (or J^{-1} for small-strain)
 *   st[9..14]  = b_tilde (sym: 00, 11, 22, 01, 12, 02)
 *   st[15]     = c1,  st[16] = m3
 *   st[17..22] = m_tilde (sym: 00, 11, 22, 01, 12, 02; zero if elastic GP)
 *   st[23..28] = n       (sym: 00, 11, 22, 01, 12, 02; zero if elastic GP)
 * Exact pushforward:
 *   w*M = (l - (2/3)*tr(l)*I)*b_tilde + (c1*tr(l) - (2/3)*(b_tilde:l))*I + m3*l^T + (m_tilde:l)*n.
 */
#define FS_NL_PL_SPATIAL_APPLY_BODY(VEC, REAL, SM_1GP) do { \
    const REAL GB4 = (REAL)4.0 * (REAL)0.1381966011250105; \
    const REAL CB4 = GB4 - (REAL)1.0; \
    const REAL S4  = (REAL)4.0 * ((REAL)0.5854101966249685 - (REAL)0.1381966011250105); \
    const REAL M23 = (REAL)(-2.0 / 3.0); \
    VEC rb[9], ps[9]; \
    int i, g; \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const VEC u0 = ue[0 + i], u1 = ue[3 + i], u2 = ue[6 + i], u3 = ue[9 + i]; \
        const VEC u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i], u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const VEC b0 = CB4 * u0 + GB4 * (u4 + u6 + u7); \
        rb[3 * i + 0] = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0; \
        rb[3 * i + 1] = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0; \
        rb[3 * i + 2] = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0; \
        ps[3 * i + 0] = ps[3 * i + 1] = ps[3 * i + 2] = u0 - u0; \
    } \
    VEC J00 = gp_state[0], J01 = gp_state[1], J02 = gp_state[2]; \
    VEC J10 = gp_state[3], J11 = gp_state[4], J12 = gp_state[5]; \
    VEC J20 = gp_state[6], J21 = gp_state[7], J22 = gp_state[8]; \
    VEC b00 = gp_state[9], b11 = gp_state[10], b22 = gp_state[11]; \
    VEC b01 = gp_state[12], b12 = gp_state[13], b02 = gp_state[14]; \
    VEC c1  = gp_state[15], m3  = gp_state[16]; \
    _Pragma("GCC unroll 4") \
    for (g = 0; g < 4; g++) { \
        const VEC *st = gp_state + (SM_1GP ? 0 : 29 * g); \
        if (!SM_1GP && g > 0) { \
            J00 = st[0]; J01 = st[1]; J02 = st[2]; \
            J10 = st[3]; J11 = st[4]; J12 = st[5]; \
            J20 = st[6]; J21 = st[7]; J22 = st[8]; \
            b00 = st[9]; b11 = st[10]; b22 = st[11]; \
            b01 = st[12]; b12 = st[13]; b02 = st[14]; \
            c1  = st[15]; m3  = st[16]; \
        } \
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21; \
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24; \
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27; \
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9; \
        VEC l00, l01, l02, l10, l11, l12, l20, l21, l22; \
        { \
            const VEC r0 = rb[0] + S4 * (ue[ib + 0] - ue[ia + 0]); \
            const VEC r1 = rb[1] + S4 * (ue[ic + 0] - ue[ia + 0]); \
            const VEC r2 = rb[2] + S4 * (ue[id + 0] - ue[ia + 0]); \
            l00 = r0*J00 + r1*J10 + r2*J20; l01 = r0*J01 + r1*J11 + r2*J21; l02 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const VEC r0 = rb[3] + S4 * (ue[ib + 1] - ue[ia + 1]); \
            const VEC r1 = rb[4] + S4 * (ue[ic + 1] - ue[ia + 1]); \
            const VEC r2 = rb[5] + S4 * (ue[id + 1] - ue[ia + 1]); \
            l10 = r0*J00 + r1*J10 + r2*J20; l11 = r0*J01 + r1*J11 + r2*J21; l12 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const VEC r0 = rb[6] + S4 * (ue[ib + 2] - ue[ia + 2]); \
            const VEC r1 = rb[7] + S4 * (ue[ic + 2] - ue[ia + 2]); \
            const VEC r2 = rb[8] + S4 * (ue[id + 2] - ue[ia + 2]); \
            l20 = r0*J00 + r1*J10 + r2*J20; l21 = r0*J01 + r1*J11 + r2*J21; l22 = r0*J02 + r1*J12 + r2*J22; \
        } \
        const VEC s01 = l01 + l10, s12 = l12 + l21, s02 = l02 + l20; \
        const VEC tr = l00 + l11 + l22; \
        const VEC bl = b00*l00 + b11*l11 + b22*l22 + b01*s01 + b12*s12 + b02*s02; \
        const VEC ml = st[17]*l00 + st[18]*l11 + st[19]*l22 + st[20]*s01 + st[21]*s12 + st[22]*s02; \
        const VEC a_b = M23 * tr; \
        const VEC a_I = c1 * tr + M23 * bl; \
        const VEC ld00 = l00 + a_b, ld11 = l11 + a_b, ld22 = l22 + a_b; \
        _Pragma("GCC unroll 3") \
        for (i = 0; i < 3; i++) { \
            const VEC li0 = (i == 0) ? ld00 : (i == 1) ? l10  : l20; \
            const VEC li1 = (i == 0) ? l01  : (i == 1) ? ld11 : l21; \
            const VEC li2 = (i == 0) ? l02  : (i == 1) ? l12  : ld22; \
            const VEC lt0 = (i == 0) ? l00  : (i == 1) ? l01  : l02; \
            const VEC lt1 = (i == 0) ? l10  : (i == 1) ? l11  : l12; \
            const VEC lt2 = (i == 0) ? l20  : (i == 1) ? l21  : l22; \
            VEC t0 = (li0*b00 + li1*b01 + li2*b02) + m3*lt0; \
            VEC t1 = (li0*b01 + li1*b11 + li2*b12) + m3*lt1; \
            VEC t2 = (li0*b02 + li1*b12 + li2*b22) + m3*lt2; \
            if (i == 0) { t0 += a_I + ml*st[23]; t1 += ml*st[26]; t2 += ml*st[28]; } \
            else if (i == 1) { t0 += ml*st[26]; t1 += a_I + ml*st[24]; t2 += ml*st[27]; } \
            else { t0 += ml*st[28]; t1 += ml*st[27]; t2 += a_I + ml*st[25]; } \
            const VEC q1 = t0*J00 + t1*J01 + t2*J02; \
            const VEC q2 = t0*J10 + t1*J11 + t2*J12; \
            const VEC q3 = t0*J20 + t1*J21 + t2*J22; \
            const VEC q0 = -(q1 + q2 + q3); \
            ps[3 * i + 0] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3; \
            const VEC sq0 = S4 * q0, sq1 = S4 * q1, sq2 = S4 * q2, sq3 = S4 * q3; \
            if (g == 0) { fe[0 + i] = sq0; fe[12 + i] = sq1; fe[18 + i] = sq2; fe[21 + i] = sq3; } \
            else if (g == 1) { fe[12 + i] += sq0; fe[3 + i] = sq1; fe[15 + i] = sq2; fe[24 + i] = sq3; } \
            else if (g == 2) { fe[18 + i] += sq0; fe[15 + i] += sq1; fe[6 + i] = sq2; fe[27 + i] = sq3; } \
            else { fe[21 + i] += sq0; fe[24 + i] += sq1; fe[27 + i] += sq2; fe[9 + i] = sq3; } \
        } \
    } \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const VEC q1 = ps[3 * i + 0], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2]; \
        const VEC q0 = -(q1 + q2 + q3); \
        fe[0 + i] += CB4 * q0; fe[3 + i] += CB4 * q1; fe[6 + i] += CB4 * q2; fe[9 + i] += CB4 * q3; \
        const VEC t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0); \
        fe[12 + i] += t01; fe[27 + i] -= t01; \
        fe[15 + i] += t12; fe[21 + i] -= t12; \
        fe[18 + i] += t20; fe[24 + i] -= t20; \
    } \
} while (0)
/* Any material (user laws, anisotropic elasticity): exact spatial tangent apply, 36 vectors/GP (36/elem for SM_1GP=1):
 *   st[0..8]   = J_cur = J^{-1} * F^{-1}  (J^{-1} for small strain)
 *   st[9..29]  = w * c, upper triangle by rows, order 00 11 22 01 12 02, engineering shear
 *   st[30..35] = w * tau (Kirchhoff stress, same order; zero for small strain)
 *   w*M = c : sym(l) + l * tau.
 */
#define FS_NL_GEN_SPATIAL_APPLY_BODY(VEC, REAL, SM_1GP) do { \
    const REAL GB4 = (REAL)4.0 * (REAL)0.1381966011250105; \
    const REAL CB4 = GB4 - (REAL)1.0; \
    const REAL S4  = (REAL)4.0 * ((REAL)0.5854101966249685 - (REAL)0.1381966011250105); \
    VEC rb[9], ps[9]; \
    int i, g; \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const VEC u0 = ue[0 + i], u1 = ue[3 + i], u2 = ue[6 + i], u3 = ue[9 + i]; \
        const VEC u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i], u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const VEC b0 = CB4 * u0 + GB4 * (u4 + u6 + u7); \
        rb[3 * i + 0] = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0; \
        rb[3 * i + 1] = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0; \
        rb[3 * i + 2] = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0; \
        ps[3 * i + 0] = ps[3 * i + 1] = ps[3 * i + 2] = u0 - u0; \
    } \
    VEC J00 = gp_state[0], J01 = gp_state[1], J02 = gp_state[2]; \
    VEC J10 = gp_state[3], J11 = gp_state[4], J12 = gp_state[5]; \
    VEC J20 = gp_state[6], J21 = gp_state[7], J22 = gp_state[8]; \
    _Pragma("GCC unroll 4") \
    for (g = 0; g < 4; g++) { \
        const VEC *st = gp_state + (SM_1GP ? 0 : 36 * g); \
        if (!SM_1GP && g > 0) { \
            J00 = st[0]; J01 = st[1]; J02 = st[2]; \
            J10 = st[3]; J11 = st[4]; J12 = st[5]; \
            J20 = st[6]; J21 = st[7]; J22 = st[8]; \
        } \
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21; \
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24; \
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27; \
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9; \
        VEC l00, l01, l02, l10, l11, l12, l20, l21, l22; \
        { \
            const VEC r0 = rb[0] + S4 * (ue[ib + 0] - ue[ia + 0]); \
            const VEC r1 = rb[1] + S4 * (ue[ic + 0] - ue[ia + 0]); \
            const VEC r2 = rb[2] + S4 * (ue[id + 0] - ue[ia + 0]); \
            l00 = r0*J00 + r1*J10 + r2*J20; l01 = r0*J01 + r1*J11 + r2*J21; l02 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const VEC r0 = rb[3] + S4 * (ue[ib + 1] - ue[ia + 1]); \
            const VEC r1 = rb[4] + S4 * (ue[ic + 1] - ue[ia + 1]); \
            const VEC r2 = rb[5] + S4 * (ue[id + 1] - ue[ia + 1]); \
            l10 = r0*J00 + r1*J10 + r2*J20; l11 = r0*J01 + r1*J11 + r2*J21; l12 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const VEC r0 = rb[6] + S4 * (ue[ib + 2] - ue[ia + 2]); \
            const VEC r1 = rb[7] + S4 * (ue[ic + 2] - ue[ia + 2]); \
            const VEC r2 = rb[8] + S4 * (ue[id + 2] - ue[ia + 2]); \
            l20 = r0*J00 + r1*J10 + r2*J20; l21 = r0*J01 + r1*J11 + r2*J21; l22 = r0*J02 + r1*J12 + r2*J22; \
        } \
        const VEC s01 = l01 + l10, s12 = l12 + l21, s02 = l02 + l20; \
        const VEC m0 = st[9]*l00 + st[10]*l11 + st[11]*l22 + st[12]*s01 + st[13]*s12 + st[14]*s02; \
        const VEC m1 = st[10]*l00 + st[15]*l11 + st[16]*l22 + st[17]*s01 + st[18]*s12 + st[19]*s02; \
        const VEC m2 = st[11]*l00 + st[16]*l11 + st[20]*l22 + st[21]*s01 + st[22]*s12 + st[23]*s02; \
        const VEC m3 = st[12]*l00 + st[17]*l11 + st[21]*l22 + st[24]*s01 + st[25]*s12 + st[26]*s02; \
        const VEC m4 = st[13]*l00 + st[18]*l11 + st[22]*l22 + st[25]*s01 + st[27]*s12 + st[28]*s02; \
        const VEC m5 = st[14]*l00 + st[19]*l11 + st[23]*l22 + st[26]*s01 + st[28]*s12 + st[29]*s02; \
        const VEC b00 = st[30], b11 = st[31], b22 = st[32], b01 = st[33], b12 = st[34], b02 = st[35]; \
        _Pragma("GCC unroll 3") \
        for (i = 0; i < 3; i++) { \
            const VEC li0 = (i == 0) ? l00 : (i == 1) ? l10 : l20; \
            const VEC li1 = (i == 0) ? l01 : (i == 1) ? l11 : l21; \
            const VEC li2 = (i == 0) ? l02 : (i == 1) ? l12 : l22; \
            const VEC t0 = ((i == 0) ? m0 : (i == 1) ? m3 : m5) + li0*b00 + li1*b01 + li2*b02; \
            const VEC t1 = ((i == 0) ? m3 : (i == 1) ? m1 : m4) + li0*b01 + li1*b11 + li2*b12; \
            const VEC t2 = ((i == 0) ? m5 : (i == 1) ? m4 : m2) + li0*b02 + li1*b12 + li2*b22; \
            const VEC q1 = t0*J00 + t1*J01 + t2*J02; \
            const VEC q2 = t0*J10 + t1*J11 + t2*J12; \
            const VEC q3 = t0*J20 + t1*J21 + t2*J22; \
            const VEC q0 = -(q1 + q2 + q3); \
            ps[3 * i + 0] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3; \
            const VEC sq0 = S4 * q0, sq1 = S4 * q1, sq2 = S4 * q2, sq3 = S4 * q3; \
            if (g == 0) { fe[0 + i] = sq0; fe[12 + i] = sq1; fe[18 + i] = sq2; fe[21 + i] = sq3; } \
            else if (g == 1) { fe[12 + i] += sq0; fe[3 + i] = sq1; fe[15 + i] = sq2; fe[24 + i] = sq3; } \
            else if (g == 2) { fe[18 + i] += sq0; fe[15 + i] += sq1; fe[6 + i] = sq2; fe[27 + i] = sq3; } \
            else { fe[21 + i] += sq0; fe[24 + i] += sq1; fe[27 + i] += sq2; fe[9 + i] = sq3; } \
        } \
    } \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const VEC q1 = ps[3 * i + 0], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2]; \
        const VEC q0 = -(q1 + q2 + q3); \
        fe[0 + i] += CB4 * q0; fe[3 + i] += CB4 * q1; fe[6 + i] += CB4 * q2; fe[9 + i] += CB4 * q3; \
        const VEC t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0); \
        fe[12 + i] += t01; fe[27 + i] -= t01; \
        fe[15 + i] += t12; fe[21 + i] -= t12; \
        fe[18 + i] += t20; fe[24 + i] -= t20; \
    } \
} while (0)
/* Small-strain linear elasticity. ANI 0: wlam, wmu = weight x (lam, mu). ANI 1: any symmetric stiffness; wlam = weight, cm = 21
   vectors (upper triangle by rows, order xx yy zz xy yz zx, engineering shear) per Gauss point, cstep apart (0: one for all).
   ANI 2: isotropic plasticity, cm = 9 vectors per point: weight x (lam, mu, c), then n; stress lam tr(e) + 2 mu e - c n (n:e). */
#define FS_NL_LIN_APPLY_B8F_BODY(STEP, ANI) do { \
    const float GB4 = 4.0f * 0.1381966011250105f; \
    const float CB4 = GB4 - 1.0f; \
    const float S4  = 4.0f * (0.5854101966249685f - 0.1381966011250105f); \
    fs_v8f rb[9], ps[9]; \
    int i, g; \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const fs_v8f u0 = ue[0 + i], u1 = ue[3 + i], u2 = ue[6 + i], u3 = ue[9 + i]; \
        const fs_v8f u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i], u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const fs_v8f b0 = CB4 * u0 + GB4 * (u4 + u6 + u7); \
        rb[3 * i + 0] = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0; \
        rb[3 * i + 1] = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0; \
        rb[3 * i + 2] = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0; \
        ps[3 * i + 0] = ps[3 * i + 1] = ps[3 * i + 2] = u0 - u0; \
    } \
    fs_v8f J00 = jinv[0], J01 = jinv[1], J02 = jinv[2]; \
    fs_v8f J10 = jinv[3], J11 = jinv[4], J12 = jinv[5]; \
    fs_v8f J20 = jinv[6], J21 = jinv[7], J22 = jinv[8]; \
    fs_v8f wl = wlam[0], wm = wmu[0], two_wm = 2.0f * wm; \
    _Pragma("GCC unroll 4") \
    for (g = 0; g < 4; g++) { \
        if (STEP && g > 0) { \
            const fs_v8f *ji = jinv + 9 * g; \
            J00 = ji[0]; J01 = ji[1]; J02 = ji[2]; \
            J10 = ji[3]; J11 = ji[4]; J12 = ji[5]; \
            J20 = ji[6]; J21 = ji[7]; J22 = ji[8]; \
            wl = wlam[g]; wm = wmu[g]; two_wm = 2.0f * wm; \
        } \
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21; \
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24; \
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27; \
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9; \
        fs_v8f h00, h01, h02, h10, h11, h12, h20, h21, h22; \
        { \
            const fs_v8f r0 = rb[0] + S4 * (ue[ib + 0] - ue[ia + 0]); \
            const fs_v8f r1 = rb[1] + S4 * (ue[ic + 0] - ue[ia + 0]); \
            const fs_v8f r2 = rb[2] + S4 * (ue[id + 0] - ue[ia + 0]); \
            h00 = r0*J00 + r1*J10 + r2*J20; h01 = r0*J01 + r1*J11 + r2*J21; h02 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const fs_v8f r0 = rb[3] + S4 * (ue[ib + 1] - ue[ia + 1]); \
            const fs_v8f r1 = rb[4] + S4 * (ue[ic + 1] - ue[ia + 1]); \
            const fs_v8f r2 = rb[5] + S4 * (ue[id + 1] - ue[ia + 1]); \
            h10 = r0*J00 + r1*J10 + r2*J20; h11 = r0*J01 + r1*J11 + r2*J21; h12 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const fs_v8f r0 = rb[6] + S4 * (ue[ib + 2] - ue[ia + 2]); \
            const fs_v8f r1 = rb[7] + S4 * (ue[ic + 2] - ue[ia + 2]); \
            const fs_v8f r2 = rb[8] + S4 * (ue[id + 2] - ue[ia + 2]); \
            h20 = r0*J00 + r1*J10 + r2*J20; h21 = r0*J01 + r1*J11 + r2*J21; h22 = r0*J02 + r1*J12 + r2*J22; \
        } \
        fs_v8f s00, s11, s22, s01, s12, s02; \
        if (!(ANI)) { \
            const fs_v8f tr = wl * (h00 + h11 + h22); \
            s00 = tr + two_wm * h00; s11 = tr + two_wm * h11; s22 = tr + two_wm * h22; \
            s01 = wm * (h01 + h10); s12 = wm * (h12 + h21); s02 = wm * (h02 + h20); \
        } else if ((ANI) == 2) { \
            const fs_v8f *cg = cm + cstep * g; \
            const fs_v8f g01 = h01 + h10, g12 = h12 + h21, g02 = h02 + h20; \
            const fs_v8f ne = cg[2] * (cg[3]*h00 + cg[4]*h11 + cg[5]*h22 + cg[6]*g01 + cg[7]*g12 + cg[8]*g02); \
            const fs_v8f tr = cg[0] * (h00 + h11 + h22), tm = 2.0f * cg[1]; \
            s00 = tr + tm * h00 - ne * cg[3]; s11 = tr + tm * h11 - ne * cg[4]; s22 = tr + tm * h22 - ne * cg[5]; \
            s01 = cg[1] * g01 - ne * cg[6]; s12 = cg[1] * g12 - ne * cg[7]; s02 = cg[1] * g02 - ne * cg[8]; \
        } else { \
            const fs_v8f *cg = cm + cstep * g; \
            const fs_v8f e0 = wl * h00, e1 = wl * h11, e2 = wl * h22; \
            const fs_v8f e3 = wl * (h01 + h10), e4 = wl * (h12 + h21), e5 = wl * (h02 + h20); \
            s00 = cg[0]*e0 + cg[1]*e1 + cg[2]*e2 + cg[3]*e3 + cg[4]*e4 + cg[5]*e5; \
            s11 = cg[1]*e0 + cg[6]*e1 + cg[7]*e2 + cg[8]*e3 + cg[9]*e4 + cg[10]*e5; \
            s22 = cg[2]*e0 + cg[7]*e1 + cg[11]*e2 + cg[12]*e3 + cg[13]*e4 + cg[14]*e5; \
            s01 = cg[3]*e0 + cg[8]*e1 + cg[12]*e2 + cg[15]*e3 + cg[16]*e4 + cg[17]*e5; \
            s12 = cg[4]*e0 + cg[9]*e1 + cg[13]*e2 + cg[16]*e3 + cg[18]*e4 + cg[19]*e5; \
            s02 = cg[5]*e0 + cg[10]*e1 + cg[14]*e2 + cg[17]*e3 + cg[19]*e4 + cg[20]*e5; \
        } \
        _Pragma("GCC unroll 3") \
        for (i = 0; i < 3; i++) { \
            const fs_v8f si0 = (i == 0) ? s00 : (i == 1) ? s01 : s02; \
            const fs_v8f si1 = (i == 0) ? s01 : (i == 1) ? s11 : s12; \
            const fs_v8f si2 = (i == 0) ? s02 : (i == 1) ? s12 : s22; \
            const fs_v8f q1 = si0*J00 + si1*J01 + si2*J02; \
            const fs_v8f q2 = si0*J10 + si1*J11 + si2*J12; \
            const fs_v8f q3 = si0*J20 + si1*J21 + si2*J22; \
            const fs_v8f q0 = -(q1 + q2 + q3); \
            ps[3 * i + 0] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3; \
            const fs_v8f sq0 = S4 * q0, sq1 = S4 * q1, sq2 = S4 * q2, sq3 = S4 * q3; \
            if (g == 0) { fe[0 + i] = sq0; fe[12 + i] = sq1; fe[18 + i] = sq2; fe[21 + i] = sq3; } \
            else if (g == 1) { fe[12 + i] += sq0; fe[3 + i] = sq1; fe[15 + i] = sq2; fe[24 + i] = sq3; } \
            else if (g == 2) { fe[18 + i] += sq0; fe[15 + i] += sq1; fe[6 + i] = sq2; fe[27 + i] = sq3; } \
            else { fe[21 + i] += sq0; fe[24 + i] += sq1; fe[27 + i] += sq2; fe[9 + i] = sq3; } \
        } \
    } \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const fs_v8f q1 = ps[3 * i + 0], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2]; \
        const fs_v8f q0 = -(q1 + q2 + q3); \
        fe[0 + i] += CB4 * q0; fe[3 + i] += CB4 * q1; fe[6 + i] += CB4 * q2; fe[9 + i] += CB4 * q3; \
        const fs_v8f t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0); \
        fe[12 + i] += t01; fe[27 + i] -= t01; \
        fe[15 + i] += t12; fe[21 + i] -= t12; \
        fe[18 + i] += t20; fe[24 + i] -= t20; \
    } \
} while (0)

FS_INLINE void fs_nl_svk_apply_b4_aff(const fs_v4 *jinv, const fs_v4 *wlam, const fs_v4 *wmu, const fs_v4 *gp_state, const fs_v4 *ue, fs_v4 *fe)
{ FS_NL_SVK_APPLY_BODY(fs_v4, double, 0); }

FS_INLINE void fs_nl_svk_apply_b4_curv(const fs_v4 *jinv, const fs_v4 *wlam, const fs_v4 *wmu, const fs_v4 *gp_state, const fs_v4 *ue, fs_v4 *fe)
{ FS_NL_SVK_APPLY_BODY(fs_v4, double, 1); }

FS_INLINE void fs_nl_svk_apply_b8f_aff(const fs_v8f *jinv, const fs_v8f *wlam, const fs_v8f *wmu, const fs_v8f *gp_state, const fs_v8f *ue, fs_v8f *fe)
{ FS_NL_SVK_APPLY_BODY(fs_v8f, float, 0); }

FS_INLINE void fs_nl_svk_apply_b8f_curv(const fs_v8f *jinv, const fs_v8f *wlam, const fs_v8f *wmu, const fs_v8f *gp_state, const fs_v8f *ue, fs_v8f *fe)
{ FS_NL_SVK_APPLY_BODY(fs_v8f, float, 1); }

FS_INLINE void fs_nl_lin_apply_b8f_aff(const fs_v8f *jinv, const fs_v8f *wlam, const fs_v8f *wmu, const fs_v8f *ue, fs_v8f *fe)
{ const fs_v8f *cm = 0; const int cstep = 0; (void)cm; (void)cstep; FS_NL_LIN_APPLY_B8F_BODY(0, 0); }

FS_INLINE void fs_nl_lin_apply_b8f_curv(const fs_v8f *jinv, const fs_v8f *wlam, const fs_v8f *wmu, const fs_v8f *ue, fs_v8f *fe)
{ const fs_v8f *cm = 0; const int cstep = 0; (void)cm; (void)cstep; FS_NL_LIN_APPLY_B8F_BODY(1, 0); }

FS_INLINE void fs_nl_ani_apply_b8f_aff(const fs_v8f *jinv, const fs_v8f *wdet, const fs_v8f *cm, int cstep, const fs_v8f *ue, fs_v8f *fe)
{ const fs_v8f *wlam = wdet, *wmu = wdet; FS_NL_LIN_APPLY_B8F_BODY(0, 1); }

FS_INLINE void fs_nl_ani_apply_b8f_curv(const fs_v8f *jinv, const fs_v8f *wdet, const fs_v8f *cm, int cstep, const fs_v8f *ue, fs_v8f *fe)
{ const fs_v8f *wlam = wdet, *wmu = wdet; FS_NL_LIN_APPLY_B8F_BODY(1, 1); }

/* Straight elements with isotropic plasticity and small deflection. cstep 9: the four points; 0: one state for all of them */
FS_INLINE void fs_nl_pls_apply_b8f(const fs_v8f *jinv, const fs_v8f *cm, int cstep, const fs_v8f *ue, fs_v8f *fe)
{ const fs_v8f *wlam = cm, *wmu = cm; FS_NL_LIN_APPLY_B8F_BODY(0, 2); }

FS_INLINE void fs_nl_nh_apply_b4(const fs_v4 *gp_state, const fs_v4 *ue, fs_v4 *fe)
{ FS_NL_NH_SPATIAL_APPLY_BODY(fs_v4, double, 0); }

FS_INLINE void fs_nl_nh_apply_b8f(const fs_v8f *gp_state, const fs_v8f *ue, fs_v8f *fe)
{ FS_NL_NH_SPATIAL_APPLY_BODY(fs_v8f, float, 0); }

FS_INLINE void fs_nl_nh_apply_b8f_sm(const fs_v8f *gp_state, const fs_v8f *ue, fs_v8f *fe)
{ FS_NL_NH_SPATIAL_APPLY_BODY(fs_v8f, float, 1); }

FS_INLINE void fs_nl_pl_apply_b4(const fs_v4 *gp_state, const fs_v4 *ue, fs_v4 *fe)
{ FS_NL_PL_SPATIAL_APPLY_BODY(fs_v4, double, 0); }

FS_INLINE void fs_nl_pl_apply_b8f(const fs_v8f *gp_state, const fs_v8f *ue, fs_v8f *fe)
{ FS_NL_PL_SPATIAL_APPLY_BODY(fs_v8f, float, 0); }

FS_INLINE void fs_nl_pl_apply_b8f_sm(const fs_v8f *gp_state, const fs_v8f *ue, fs_v8f *fe)
{ FS_NL_PL_SPATIAL_APPLY_BODY(fs_v8f, float, 1); }

FS_INLINE void fs_nl_gen_apply_b4(const fs_v4 *gp_state, const fs_v4 *ue, fs_v4 *fe)
{ FS_NL_GEN_SPATIAL_APPLY_BODY(fs_v4, double, 0); }

FS_INLINE void fs_nl_gen_apply_b8f(const fs_v8f *gp_state, const fs_v8f *ue, fs_v8f *fe)
{ FS_NL_GEN_SPATIAL_APPLY_BODY(fs_v8f, float, 0); }

FS_INLINE void fs_nl_gen_apply_b8f_sm(const fs_v8f *gp_state, const fs_v8f *ue, fs_v8f *fe)
{ FS_NL_GEN_SPATIAL_APPLY_BODY(fs_v8f, float, 1); }

/* 4-wide FP64 linear elasticity residual: fe = K_e ue, outputs S_out[4][6] */
#define FS_NL_LIN_RES_BODY(STEP) do { \
    const double GB4 = 4.0 * 0.1381966011250105; \
    const double CB4 = GB4 - 1.0; \
    const double S4  = 4.0 * (0.5854101966249685 - 0.1381966011250105); \
    const fs_v4 lam_v = *lam, mu_v = *mu, two_mu = 2.0 * mu_v; \
    fs_v4 rb[9], ps[9]; \
    int i, g; \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const fs_v4 u0 = ue[0 + i], u1 = ue[3 + i], u2 = ue[6 + i], u3 = ue[9 + i]; \
        const fs_v4 u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i], u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const fs_v4 b0 = CB4 * u0 + GB4 * (u4 + u6 + u7); \
        rb[3 * i + 0] = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0; \
        rb[3 * i + 1] = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0; \
        rb[3 * i + 2] = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0; \
        ps[3 * i + 0] = ps[3 * i + 1] = ps[3 * i + 2] = u0 - u0; \
    } \
    fs_v4 J00 = jinv[0], J01 = jinv[1], J02 = jinv[2]; \
    fs_v4 J10 = jinv[3], J11 = jinv[4], J12 = jinv[5]; \
    fs_v4 J20 = jinv[6], J21 = jinv[7], J22 = jinv[8]; \
    fs_v4 w = wdet[0]; \
    _Pragma("GCC unroll 4") \
    for (g = 0; g < 4; g++) { \
        if (STEP && g > 0) { \
            const fs_v4 *ji = jinv + 9 * g; \
            J00 = ji[0]; J01 = ji[1]; J02 = ji[2]; \
            J10 = ji[3]; J11 = ji[4]; J12 = ji[5]; \
            J20 = ji[6]; J21 = ji[7]; J22 = ji[8]; \
            w = wdet[g]; \
        } \
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21; \
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24; \
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27; \
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9; \
        fs_v4 H00, H01, H02, H10, H11, H12, H20, H21, H22; \
        { \
            const fs_v4 r0 = rb[0] + S4 * (ue[ib + 0] - ue[ia + 0]); \
            const fs_v4 r1 = rb[1] + S4 * (ue[ic + 0] - ue[ia + 0]); \
            const fs_v4 r2 = rb[2] + S4 * (ue[id + 0] - ue[ia + 0]); \
            H00 = r0*J00 + r1*J10 + r2*J20; H01 = r0*J01 + r1*J11 + r2*J21; H02 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const fs_v4 r0 = rb[3] + S4 * (ue[ib + 1] - ue[ia + 1]); \
            const fs_v4 r1 = rb[4] + S4 * (ue[ic + 1] - ue[ia + 1]); \
            const fs_v4 r2 = rb[5] + S4 * (ue[id + 1] - ue[ia + 1]); \
            H10 = r0*J00 + r1*J10 + r2*J20; H11 = r0*J01 + r1*J11 + r2*J21; H12 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const fs_v4 r0 = rb[6] + S4 * (ue[ib + 2] - ue[ia + 2]); \
            const fs_v4 r1 = rb[7] + S4 * (ue[ic + 2] - ue[ia + 2]); \
            const fs_v4 r2 = rb[8] + S4 * (ue[id + 2] - ue[ia + 2]); \
            H20 = r0*J00 + r1*J10 + r2*J20; H21 = r0*J01 + r1*J11 + r2*J21; H22 = r0*J02 + r1*J12 + r2*J22; \
        } \
        const fs_v4 tr = lam_v * (H00 + H11 + H22); \
        const fs_v4 s00 = tr + two_mu * H00, s11 = tr + two_mu * H11, s22 = tr + two_mu * H22; \
        const fs_v4 s01 = mu_v * (H01 + H10), s12 = mu_v * (H12 + H21), s02 = mu_v * (H02 + H20); \
        S_out[g][0] = s00; S_out[g][1] = s11; S_out[g][2] = s22; \
        S_out[g][3] = s01; S_out[g][4] = s12; S_out[g][5] = s02; \
        const fs_v4 ws00 = w * s00, ws11 = w * s11, ws22 = w * s22; \
        const fs_v4 ws01 = w * s01, ws12 = w * s12, ws02 = w * s02; \
        _Pragma("GCC unroll 3") \
        for (i = 0; i < 3; i++) { \
            const fs_v4 pi0 = (i == 0) ? ws00 : (i == 1) ? ws01 : ws02; \
            const fs_v4 pi1 = (i == 0) ? ws01 : (i == 1) ? ws11 : ws12; \
            const fs_v4 pi2 = (i == 0) ? ws02 : (i == 1) ? ws12 : ws22; \
            const fs_v4 q1 = pi0*J00 + pi1*J01 + pi2*J02; \
            const fs_v4 q2 = pi0*J10 + pi1*J11 + pi2*J12; \
            const fs_v4 q3 = pi0*J20 + pi1*J21 + pi2*J22; \
            const fs_v4 q0 = -(q1 + q2 + q3); \
            ps[3 * i + 0] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3; \
            const fs_v4 sq0 = S4 * q0, sq1 = S4 * q1, sq2 = S4 * q2, sq3 = S4 * q3; \
            if (g == 0) { fe[0 + i] = sq0; fe[12 + i] = sq1; fe[18 + i] = sq2; fe[21 + i] = sq3; } \
            else if (g == 1) { fe[12 + i] += sq0; fe[3 + i] = sq1; fe[15 + i] = sq2; fe[24 + i] = sq3; } \
            else if (g == 2) { fe[18 + i] += sq0; fe[15 + i] += sq1; fe[6 + i] = sq2; fe[27 + i] = sq3; } \
            else { fe[21 + i] += sq0; fe[24 + i] += sq1; fe[27 + i] += sq2; fe[9 + i] = sq3; } \
        } \
    } \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const fs_v4 q1 = ps[3 * i + 0], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2]; \
        const fs_v4 q0 = -(q1 + q2 + q3); \
        fe[0 + i] += CB4 * q0; fe[3 + i] += CB4 * q1; fe[6 + i] += CB4 * q2; fe[9 + i] += CB4 * q3; \
        const fs_v4 t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0); \
        fe[12 + i] += t01; fe[27 + i] -= t01; \
        fe[15 + i] += t12; fe[21 + i] -= t12; \
        fe[18 + i] += t20; fe[24 + i] -= t20; \
    } \
} while (0)

/* 4-wide FP64 SVK Total Lagrangian residual: fused GP eval + pushforward */
#define FS_NL_SVK_RES_BODY(STEP) do { \
    const double GB4 = 4.0 * 0.1381966011250105; \
    const double CB4 = GB4 - 1.0; \
    const double S4  = 4.0 * (0.5854101966249685 - 0.1381966011250105); \
    const fs_v4 lam_v = *lam, mu_v = *mu, two_mu = 2.0 * mu_v; \
    const fs_v4 one_v = {1.0, 1.0, 1.0, 1.0}; \
    fs_v4 rb[9], ps[9]; \
    int i, g; \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const fs_v4 u0 = ue[0 + i], u1 = ue[3 + i], u2 = ue[6 + i], u3 = ue[9 + i]; \
        const fs_v4 u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i], u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const fs_v4 b0 = CB4 * u0 + GB4 * (u4 + u6 + u7); \
        rb[3 * i + 0] = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0; \
        rb[3 * i + 1] = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0; \
        rb[3 * i + 2] = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0; \
        ps[3 * i + 0] = ps[3 * i + 1] = ps[3 * i + 2] = u0 - u0; \
    } \
    fs_v4 J00 = jinv[0], J01 = jinv[1], J02 = jinv[2]; \
    fs_v4 J10 = jinv[3], J11 = jinv[4], J12 = jinv[5]; \
    fs_v4 J20 = jinv[6], J21 = jinv[7], J22 = jinv[8]; \
    fs_v4 w = wdet[0]; \
    _Pragma("GCC unroll 4") \
    for (g = 0; g < 4; g++) { \
        if (STEP && g > 0) { \
            const fs_v4 *ji = jinv + 9 * g; \
            J00 = ji[0]; J01 = ji[1]; J02 = ji[2]; \
            J10 = ji[3]; J11 = ji[4]; J12 = ji[5]; \
            J20 = ji[6]; J21 = ji[7]; J22 = ji[8]; \
            w = wdet[g]; \
        } \
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21; \
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24; \
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27; \
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9; \
        fs_v4 H00, H01, H02, H10, H11, H12, H20, H21, H22; \
        { \
            const fs_v4 r0 = rb[0] + S4 * (ue[ib + 0] - ue[ia + 0]); \
            const fs_v4 r1 = rb[1] + S4 * (ue[ic + 0] - ue[ia + 0]); \
            const fs_v4 r2 = rb[2] + S4 * (ue[id + 0] - ue[ia + 0]); \
            H00 = r0*J00 + r1*J10 + r2*J20; H01 = r0*J01 + r1*J11 + r2*J21; H02 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const fs_v4 r0 = rb[3] + S4 * (ue[ib + 1] - ue[ia + 1]); \
            const fs_v4 r1 = rb[4] + S4 * (ue[ic + 1] - ue[ia + 1]); \
            const fs_v4 r2 = rb[5] + S4 * (ue[id + 1] - ue[ia + 1]); \
            H10 = r0*J00 + r1*J10 + r2*J20; H11 = r0*J01 + r1*J11 + r2*J21; H12 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const fs_v4 r0 = rb[6] + S4 * (ue[ib + 2] - ue[ia + 2]); \
            const fs_v4 r1 = rb[7] + S4 * (ue[ic + 2] - ue[ia + 2]); \
            const fs_v4 r2 = rb[8] + S4 * (ue[id + 2] - ue[ia + 2]); \
            H20 = r0*J00 + r1*J10 + r2*J20; H21 = r0*J01 + r1*J11 + r2*J21; H22 = r0*J02 + r1*J12 + r2*J22; \
        } \
        const fs_v4 F00 = H00 + one_v, F01 = H01, F02 = H02; \
        const fs_v4 F10 = H10, F11 = H11 + one_v, F12 = H12; \
        const fs_v4 F20 = H20, F21 = H21, F22 = H22 + one_v; \
        const fs_v4 J = F00*(F11*F22 - F12*F21) - F01*(F10*F22 - F12*F20) + F02*(F10*F21 - F11*F20); \
        F_out[g][0] = F00; F_out[g][1] = F01; F_out[g][2] = F02; \
        F_out[g][3] = F10; F_out[g][4] = F11; F_out[g][5] = F12; \
        F_out[g][6] = F20; F_out[g][7] = F21; F_out[g][8] = F22; \
        J_out[g] = J; \
        const fs_v4 e00 = H00 + 0.5 * (H00*H00 + H10*H10 + H20*H20); \
        const fs_v4 e11 = H11 + 0.5 * (H01*H01 + H11*H11 + H21*H21); \
        const fs_v4 e22 = H22 + 0.5 * (H02*H02 + H12*H12 + H22*H22); \
        const fs_v4 e01 = 0.5 * (H01 + H10 + H00*H01 + H10*H11 + H20*H21); \
        const fs_v4 e12 = 0.5 * (H12 + H21 + H01*H02 + H11*H12 + H21*H22); \
        const fs_v4 e02 = 0.5 * (H02 + H20 + H00*H02 + H10*H12 + H20*H22); \
        const fs_v4 tr = lam_v * (e00 + e11 + e22); \
        const fs_v4 s00 = tr + two_mu * e00, s11 = tr + two_mu * e11, s22 = tr + two_mu * e22; \
        const fs_v4 s01 = two_mu * e01, s12 = two_mu * e12, s02 = two_mu * e02; \
        S_out[g][0] = s00; S_out[g][1] = s11; S_out[g][2] = s22; \
        S_out[g][3] = s01; S_out[g][4] = s12; S_out[g][5] = s02; \
        const fs_v4 ws00 = w * s00, ws11 = w * s11, ws22 = w * s22; \
        const fs_v4 ws01 = w * s01, ws12 = w * s12, ws02 = w * s02; \
        _Pragma("GCC unroll 3") \
        for (i = 0; i < 3; i++) { \
            const fs_v4 Fi0 = (i == 0) ? F00 : (i == 1) ? F10 : F20; \
            const fs_v4 Fi1 = (i == 0) ? F01 : (i == 1) ? F11 : F21; \
            const fs_v4 Fi2 = (i == 0) ? F02 : (i == 1) ? F12 : F22; \
            const fs_v4 pi0 = Fi0*ws00 + Fi1*ws01 + Fi2*ws02; \
            const fs_v4 pi1 = Fi0*ws01 + Fi1*ws11 + Fi2*ws12; \
            const fs_v4 pi2 = Fi0*ws02 + Fi1*ws12 + Fi2*ws22; \
            const fs_v4 q1 = pi0*J00 + pi1*J01 + pi2*J02; \
            const fs_v4 q2 = pi0*J10 + pi1*J11 + pi2*J12; \
            const fs_v4 q3 = pi0*J20 + pi1*J21 + pi2*J22; \
            const fs_v4 q0 = -(q1 + q2 + q3); \
            ps[3 * i + 0] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3; \
            const fs_v4 sq0 = S4 * q0, sq1 = S4 * q1, sq2 = S4 * q2, sq3 = S4 * q3; \
            if (g == 0) { fe[0 + i] = sq0; fe[12 + i] = sq1; fe[18 + i] = sq2; fe[21 + i] = sq3; } \
            else if (g == 1) { fe[12 + i] += sq0; fe[3 + i] = sq1; fe[15 + i] = sq2; fe[24 + i] = sq3; } \
            else if (g == 2) { fe[18 + i] += sq0; fe[15 + i] += sq1; fe[6 + i] = sq2; fe[27 + i] = sq3; } \
            else { fe[21 + i] += sq0; fe[24 + i] += sq1; fe[27 + i] += sq2; fe[9 + i] = sq3; } \
        } \
    } \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const fs_v4 q1 = ps[3 * i + 0], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2]; \
        const fs_v4 q0 = -(q1 + q2 + q3); \
        fe[0 + i] += CB4 * q0; fe[3 + i] += CB4 * q1; fe[6 + i] += CB4 * q2; fe[9 + i] += CB4 * q3; \
        const fs_v4 t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0); \
        fe[12 + i] += t01; fe[27 + i] -= t01; \
        fe[15 + i] += t12; fe[21 + i] -= t12; \
        fe[18 + i] += t20; fe[24 + i] -= t20; \
    } \
} while (0)

/* 4-wide FP64 compressible Neo-Hookean residual: fused GP eval + NhGpCache + pushforward */
#define FS_NL_NH_RES_BODY(STEP) do { \
    const double GB4 = 4.0 * 0.1381966011250105; \
    const double CB4 = GB4 - 1.0; \
    const double S4  = 4.0 * (0.5854101966249685 - 0.1381966011250105); \
    const fs_v4 c10_v = *c10, inv_d1_v = *inv_d1; \
    const fs_v4 one_v = {1.0, 1.0, 1.0, 1.0}; \
    fs_v4 rb[9], ps[9]; \
    int i, g; \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const fs_v4 u0 = ue[0 + i], u1 = ue[3 + i], u2 = ue[6 + i], u3 = ue[9 + i]; \
        const fs_v4 u4 = ue[12 + i], u5 = ue[15 + i], u6 = ue[18 + i], u7 = ue[21 + i], u8 = ue[24 + i], u9 = ue[27 + i]; \
        const fs_v4 b0 = CB4 * u0 + GB4 * (u4 + u6 + u7); \
        rb[3 * i + 0] = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0; \
        rb[3 * i + 1] = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0; \
        rb[3 * i + 2] = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0; \
        ps[3 * i + 0] = ps[3 * i + 1] = ps[3 * i + 2] = u0 - u0; \
    } \
    fs_v4 J00 = jinv[0], J01 = jinv[1], J02 = jinv[2]; \
    fs_v4 J10 = jinv[3], J11 = jinv[4], J12 = jinv[5]; \
    fs_v4 J20 = jinv[6], J21 = jinv[7], J22 = jinv[8]; \
    fs_v4 w = wdet[0]; \
    _Pragma("GCC unroll 4") \
    for (g = 0; g < 4; g++) { \
        if (STEP && g > 0) { \
            const fs_v4 *ji = jinv + 9 * g; \
            J00 = ji[0]; J01 = ji[1]; J02 = ji[2]; \
            J10 = ji[3]; J11 = ji[4]; J12 = ji[5]; \
            J20 = ji[6]; J21 = ji[7]; J22 = ji[8]; \
            w = wdet[g]; \
        } \
        const int ia = (g == 0) ? 0 : (g == 1) ? 12 : (g == 2) ? 18 : 21; \
        const int ib = (g == 0) ? 12 : (g == 1) ? 3 : (g == 2) ? 15 : 24; \
        const int ic = (g == 0) ? 18 : (g == 1) ? 15 : (g == 2) ? 6 : 27; \
        const int id = (g == 0) ? 21 : (g == 1) ? 24 : (g == 2) ? 27 : 9; \
        fs_v4 H00, H01, H02, H10, H11, H12, H20, H21, H22; \
        { \
            const fs_v4 r0 = rb[0] + S4 * (ue[ib + 0] - ue[ia + 0]); \
            const fs_v4 r1 = rb[1] + S4 * (ue[ic + 0] - ue[ia + 0]); \
            const fs_v4 r2 = rb[2] + S4 * (ue[id + 0] - ue[ia + 0]); \
            H00 = r0*J00 + r1*J10 + r2*J20; H01 = r0*J01 + r1*J11 + r2*J21; H02 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const fs_v4 r0 = rb[3] + S4 * (ue[ib + 1] - ue[ia + 1]); \
            const fs_v4 r1 = rb[4] + S4 * (ue[ic + 1] - ue[ia + 1]); \
            const fs_v4 r2 = rb[5] + S4 * (ue[id + 1] - ue[ia + 1]); \
            H10 = r0*J00 + r1*J10 + r2*J20; H11 = r0*J01 + r1*J11 + r2*J21; H12 = r0*J02 + r1*J12 + r2*J22; \
        } \
        { \
            const fs_v4 r0 = rb[6] + S4 * (ue[ib + 2] - ue[ia + 2]); \
            const fs_v4 r1 = rb[7] + S4 * (ue[ic + 2] - ue[ia + 2]); \
            const fs_v4 r2 = rb[8] + S4 * (ue[id + 2] - ue[ia + 2]); \
            H20 = r0*J00 + r1*J10 + r2*J20; H21 = r0*J01 + r1*J11 + r2*J21; H22 = r0*J02 + r1*J12 + r2*J22; \
        } \
        const fs_v4 F00 = H00 + one_v, F01 = H01, F02 = H02; \
        const fs_v4 F10 = H10, F11 = H11 + one_v, F12 = H12; \
        const fs_v4 F20 = H20, F21 = H21, F22 = H22 + one_v; \
        const fs_v4 J = F00*(F11*F22 - F12*F21) - F01*(F10*F22 - F12*F20) + F02*(F10*F21 - F11*F20); \
        F_out[g][0] = F00; F_out[g][1] = F01; F_out[g][2] = F02; \
        F_out[g][3] = F10; F_out[g][4] = F11; F_out[g][5] = F12; \
        F_out[g][6] = F20; F_out[g][7] = F21; F_out[g][8] = F22; \
        J_out[g] = J; \
        double inv_j2_s[4], jm23_s[4]; \
        const double *jp = (const double *)&J; \
        for (int l = 0; l < 4; l++) { \
            const double jv = jp[l]; \
            if (jv > 1e-12 && isfinite(jv)) { \
                const double j2 = jv * jv; \
                inv_j2_s[l] = 1.0 / j2; \
                jm23_s[l] = 1.0 / cbrt(j2); \
            } else { \
                inv_j2_s[l] = 0.0; jm23_s[l] = 0.0; \
            } \
        } \
        const fs_v4 inv_det = {inv_j2_s[0], inv_j2_s[1], inv_j2_s[2], inv_j2_s[3]}; \
        const fs_v4 j_m23   = {jm23_s[0], jm23_s[1], jm23_s[2], jm23_s[3]}; \
        const fs_v4 C0 = F00*F00 + F10*F10 + F20*F20; \
        const fs_v4 C1 = F01*F01 + F11*F11 + F21*F21; \
        const fs_v4 C2 = F02*F02 + F12*F12 + F22*F22; \
        const fs_v4 C3 = F00*F01 + F10*F11 + F20*F21; \
        const fs_v4 C4 = F01*F02 + F11*F12 + F21*F22; \
        const fs_v4 C5 = F00*F02 + F10*F12 + F20*F22; \
        const fs_v4 Ci0 = (C1*C2 - C4*C4) * inv_det; \
        const fs_v4 Ci1 = (C0*C2 - C5*C5) * inv_det; \
        const fs_v4 Ci2 = (C0*C1 - C3*C3) * inv_det; \
        const fs_v4 Ci3 = (C4*C5 - C3*C2) * inv_det; \
        const fs_v4 Ci4 = (C3*C5 - C0*C4) * inv_det; \
        const fs_v4 Ci5 = (C3*C4 - C1*C5) * inv_det; \
        const fs_v4 c_iso = 2.0 * c10_v * j_m23; \
        const fs_v4 k1 = (C0 + C1 + C2) * (1.0 / 3.0); \
        const fs_v4 k2 = inv_d1_v * J * (2.0 * J - one_v); \
        const fs_v4 k3 = (2.0 * inv_d1_v) * J * (J - one_v) - c_iso * k1; \
        Ci_out[g][0] = Ci0; Ci_out[g][1] = Ci1; Ci_out[g][2] = Ci2; \
        Ci_out[g][3] = Ci3; Ci_out[g][4] = Ci4; Ci_out[g][5] = Ci5; \
        c_iso_out[g] = c_iso; k1_out[g] = k1; k2_out[g] = k2; k3_out[g] = k3; \
        const fs_v4 s00 = c_iso + k3 * Ci0, s11 = c_iso + k3 * Ci1, s22 = c_iso + k3 * Ci2; \
        const fs_v4 s01 = k3 * Ci3, s12 = k3 * Ci4, s02 = k3 * Ci5; \
        S_out[g][0] = s00; S_out[g][1] = s11; S_out[g][2] = s22; \
        S_out[g][3] = s01; S_out[g][4] = s12; S_out[g][5] = s02; \
        const fs_v4 ws00 = w * s00, ws11 = w * s11, ws22 = w * s22; \
        const fs_v4 ws01 = w * s01, ws12 = w * s12, ws02 = w * s02; \
        _Pragma("GCC unroll 3") \
        for (i = 0; i < 3; i++) { \
            const fs_v4 Fi0 = (i == 0) ? F00 : (i == 1) ? F10 : F20; \
            const fs_v4 Fi1 = (i == 0) ? F01 : (i == 1) ? F11 : F21; \
            const fs_v4 Fi2 = (i == 0) ? F02 : (i == 1) ? F12 : F22; \
            const fs_v4 pi0 = Fi0*ws00 + Fi1*ws01 + Fi2*ws02; \
            const fs_v4 pi1 = Fi0*ws01 + Fi1*ws11 + Fi2*ws12; \
            const fs_v4 pi2 = Fi0*ws02 + Fi1*ws12 + Fi2*ws22; \
            const fs_v4 q1 = pi0*J00 + pi1*J01 + pi2*J02; \
            const fs_v4 q2 = pi0*J10 + pi1*J11 + pi2*J12; \
            const fs_v4 q3 = pi0*J20 + pi1*J21 + pi2*J22; \
            const fs_v4 q0 = -(q1 + q2 + q3); \
            ps[3 * i + 0] += q1; ps[3 * i + 1] += q2; ps[3 * i + 2] += q3; \
            const fs_v4 sq0 = S4 * q0, sq1 = S4 * q1, sq2 = S4 * q2, sq3 = S4 * q3; \
            if (g == 0) { fe[0 + i] = sq0; fe[12 + i] = sq1; fe[18 + i] = sq2; fe[21 + i] = sq3; } \
            else if (g == 1) { fe[12 + i] += sq0; fe[3 + i] = sq1; fe[15 + i] = sq2; fe[24 + i] = sq3; } \
            else if (g == 2) { fe[18 + i] += sq0; fe[15 + i] += sq1; fe[6 + i] = sq2; fe[27 + i] = sq3; } \
            else { fe[21 + i] += sq0; fe[24 + i] += sq1; fe[27 + i] += sq2; fe[9 + i] = sq3; } \
        } \
    } \
    _Pragma("GCC unroll 3") \
    for (i = 0; i < 3; i++) { \
        const fs_v4 q1 = ps[3 * i + 0], q2 = ps[3 * i + 1], q3 = ps[3 * i + 2]; \
        const fs_v4 q0 = -(q1 + q2 + q3); \
        fe[0 + i] += CB4 * q0; fe[3 + i] += CB4 * q1; fe[6 + i] += CB4 * q2; fe[9 + i] += CB4 * q3; \
        const fs_v4 t01 = GB4 * (q0 + q1), t12 = GB4 * (q1 + q2), t20 = GB4 * (q2 + q0); \
        fe[12 + i] += t01; fe[27 + i] -= t01; \
        fe[15 + i] += t12; fe[21 + i] -= t12; \
        fe[18 + i] += t20; fe[24 + i] -= t20; \
    } \
} while (0)

FS_INLINE void fs_nl_lin_res_b4_aff(const fs_v4 *jinv, const fs_v4 *wdet, const fs_v4 *lam, const fs_v4 *mu,
                                    const fs_v4 *ue, fs_v4 *fe, fs_v4 S_out[4][6])
{ FS_NL_LIN_RES_BODY(0); }

FS_INLINE void fs_nl_lin_res_b4_curv(const fs_v4 *jinv, const fs_v4 *wdet, const fs_v4 *lam, const fs_v4 *mu,
                                     const fs_v4 *ue, fs_v4 *fe, fs_v4 S_out[4][6])
{ FS_NL_LIN_RES_BODY(1); }

FS_INLINE void fs_nl_svk_res_b4_aff(const fs_v4 *jinv, const fs_v4 *wdet, const fs_v4 *lam, const fs_v4 *mu,
                                    const fs_v4 *ue, fs_v4 *fe, fs_v4 F_out[4][9], fs_v4 S_out[4][6], fs_v4 J_out[4])
{ FS_NL_SVK_RES_BODY(0); }

FS_INLINE void fs_nl_svk_res_b4_curv(const fs_v4 *jinv, const fs_v4 *wdet, const fs_v4 *lam, const fs_v4 *mu,
                                     const fs_v4 *ue, fs_v4 *fe, fs_v4 F_out[4][9], fs_v4 S_out[4][6], fs_v4 J_out[4])
{ FS_NL_SVK_RES_BODY(1); }

FS_INLINE void fs_nl_nh_res_b4_aff(const fs_v4 *jinv, const fs_v4 *wdet, const fs_v4 *c10, const fs_v4 *inv_d1,
                                   const fs_v4 *ue, fs_v4 *fe, fs_v4 F_out[4][9], fs_v4 S_out[4][6], fs_v4 J_out[4],
                                   fs_v4 Ci_out[4][6], fs_v4 c_iso_out[4], fs_v4 k1_out[4], fs_v4 k2_out[4], fs_v4 k3_out[4])
{ FS_NL_NH_RES_BODY(0); }

FS_INLINE void fs_nl_nh_res_b4_curv(const fs_v4 *jinv, const fs_v4 *wdet, const fs_v4 *c10, const fs_v4 *inv_d1,
                                    const fs_v4 *ue, fs_v4 *fe, fs_v4 F_out[4][9], fs_v4 S_out[4][6], fs_v4 J_out[4],
                                    fs_v4 Ci_out[4][6], fs_v4 c_iso_out[4], fs_v4 k1_out[4], fs_v4 k2_out[4], fs_v4 k3_out[4])
{ FS_NL_NH_RES_BODY(1); }

/* Exact 4-wide FP64 3x3 diagonal blocks (6 symmetric entries per node a=0..9) for SVK / linear */
FS_INLINE void fs_nl_diag3_svk_b4(const double *dN4, const fs_v4 *jinv, int step, const fs_v4 *wlam, const fs_v4 *wmu,
                                  const fs_v4 F[4][9], const fs_v4 wS[4][6], int nlgeom, fs_v4 d3e[60])
{
    const fs_v4 z = {0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 60; k++) d3e[k] = z;
    fs_v4 J00 = jinv[0], J01 = jinv[1], J02 = jinv[2];
    fs_v4 J10 = jinv[3], J11 = jinv[4], J12 = jinv[5];
    fs_v4 J20 = jinv[6], J21 = jinv[7], J22 = jinv[8];
    fs_v4 wl = wlam[0], wm = wmu[0], wlm = wl + wm;
    for (int g = 0; g < 4; g++) {
        if (step && g > 0) {
            const fs_v4 *ji = jinv + 9 * g;
            J00 = ji[0]; J01 = ji[1]; J02 = ji[2];
            J10 = ji[3]; J11 = ji[4]; J12 = ji[5];
            J20 = ji[6]; J21 = ji[7]; J22 = ji[8];
            wl = wlam[g]; wm = wmu[g]; wlm = wl + wm;
        }
        const double *dN = dN4 + 30 * g;
        if (!nlgeom) {
            for (int a = 0; a < 10; a++) {
                const double d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
                const fs_v4 g0 = d0 * J00 + d1 * J10 + d2 * J20;
                const fs_v4 g1 = d0 * J01 + d1 * J11 + d2 * J21;
                const fs_v4 g2 = d0 * J02 + d1 * J12 + d2 * J22;
                const fs_v4 gg = wm * (g0 * g0 + g1 * g1 + g2 * g2);
                fs_v4 *da = d3e + 6 * a;
                da[0] += wlm * g0 * g0 + gg;
                da[1] += wlm * g1 * g1 + gg;
                da[2] += wlm * g2 * g2 + gg;
                da[3] += wlm * g0 * g1;
                da[4] += wlm * g1 * g2;
                da[5] += wlm * g0 * g2;
            }
        } else {
            const fs_v4 F00 = F[g][0], F01 = F[g][1], F02 = F[g][2];
            const fs_v4 F10 = F[g][3], F11 = F[g][4], F12 = F[g][5];
            const fs_v4 F20 = F[g][6], F21 = F[g][7], F22 = F[g][8];
            const fs_v4 s00 = wS[g][0], s11 = wS[g][1], s22 = wS[g][2];
            const fs_v4 s01 = wS[g][3], s12 = wS[g][4], s02 = wS[g][5];
            const fs_v4 B00 = F00*F00 + F01*F01 + F02*F02;
            const fs_v4 B11 = F10*F10 + F11*F11 + F12*F12;
            const fs_v4 B22 = F20*F20 + F21*F21 + F22*F22;
            const fs_v4 B01 = F00*F10 + F01*F11 + F02*F12;
            const fs_v4 B12 = F10*F20 + F11*F21 + F12*F22;
            const fs_v4 B02 = F00*F20 + F01*F21 + F02*F22;
            for (int a = 0; a < 10; a++) {
                const double d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
                const fs_v4 g0 = d0 * J00 + d1 * J10 + d2 * J20;
                const fs_v4 g1 = d0 * J01 + d1 * J11 + d2 * J21;
                const fs_v4 g2 = d0 * J02 + d1 * J12 + d2 * J22;
                const fs_v4 p0 = F00 * g0 + F01 * g1 + F02 * g2;
                const fs_v4 p1 = F10 * g0 + F11 * g1 + F12 * g2;
                const fs_v4 p2 = F20 * g0 + F21 * g1 + F22 * g2;
                const fs_v4 gSg = g0 * (s00 * g0 + s01 * g1 + s02 * g2)
                                + g1 * (s01 * g0 + s11 * g1 + s12 * g2)
                                + g2 * (s02 * g0 + s12 * g1 + s22 * g2);
                const fs_v4 wmg = wm * (g0 * g0 + g1 * g1 + g2 * g2);
                fs_v4 *da = d3e + 6 * a;
                da[0] += wlm * p0 * p0 + wmg * B00 + gSg;
                da[1] += wlm * p1 * p1 + wmg * B11 + gSg;
                da[2] += wlm * p2 * p2 + wmg * B22 + gSg;
                da[3] += wlm * p0 * p1 + wmg * B01;
                da[4] += wlm * p1 * p2 + wmg * B12;
                da[5] += wlm * p0 * p2 + wmg * B02;
            }
        }
    }
}

/* Exact 4-wide FP64 3x3 diagonal blocks for compressible Neo-Hookean */
FS_INLINE void fs_nl_diag3_nh_b4(const double *dN4, const fs_v4 *jinv, int step,
                                 const fs_v4 F[4][9], const fs_v4 wS[4][6], const fs_v4 Ci[4][6],
                                 const fs_v4 k0[4], const fs_v4 k1[4], const fs_v4 wk2[4], const fs_v4 wk3[4],
                                 fs_v4 d3e[60])
{
    const fs_v4 z = {0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 60; k++) d3e[k] = z;
    fs_v4 J00 = jinv[0], J01 = jinv[1], J02 = jinv[2];
    fs_v4 J10 = jinv[3], J11 = jinv[4], J12 = jinv[5];
    fs_v4 J20 = jinv[6], J21 = jinv[7], J22 = jinv[8];
    for (int g = 0; g < 4; g++) {
        if (step && g > 0) {
            const fs_v4 *ji = jinv + 9 * g;
            J00 = ji[0]; J01 = ji[1]; J02 = ji[2];
            J10 = ji[3]; J11 = ji[4]; J12 = ji[5];
            J20 = ji[6]; J21 = ji[7]; J22 = ji[8];
        }
        const double *dN = dN4 + 30 * g;
        const fs_v4 F00 = F[g][0], F01 = F[g][1], F02 = F[g][2];
        const fs_v4 F10 = F[g][3], F11 = F[g][4], F12 = F[g][5];
        const fs_v4 F20 = F[g][6], F21 = F[g][7], F22 = F[g][8];
        const fs_v4 s00 = wS[g][0], s11 = wS[g][1], s22 = wS[g][2];
        const fs_v4 s01 = wS[g][3], s12 = wS[g][4], s02 = wS[g][5];
        const fs_v4 c00 = Ci[g][0], c11 = Ci[g][1], c22 = Ci[g][2];
        const fs_v4 c01 = Ci[g][3], c12 = Ci[g][4], c02 = Ci[g][5];
        const fs_v4 c_rr = 2.0 * wk2[g] + (2.0 / 3.0) * k0[g] * k1[g] - wk3[g];
        const fs_v4 c_pr = -(2.0 / 3.0) * k0[g];
        const fs_v4 c_k3 = -wk3[g];
        for (int a = 0; a < 10; a++) {
            const double d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
            const fs_v4 g0 = d0 * J00 + d1 * J10 + d2 * J20;
            const fs_v4 g1 = d0 * J01 + d1 * J11 + d2 * J21;
            const fs_v4 g2 = d0 * J02 + d1 * J12 + d2 * J22;
            const fs_v4 p0 = F00 * g0 + F01 * g1 + F02 * g2;
            const fs_v4 p1 = F10 * g0 + F11 * g1 + F12 * g2;
            const fs_v4 p2 = F20 * g0 + F21 * g1 + F22 * g2;
            const fs_v4 q0 = c00 * g0 + c01 * g1 + c02 * g2;
            const fs_v4 q1 = c01 * g0 + c11 * g1 + c12 * g2;
            const fs_v4 q2 = c02 * g0 + c12 * g1 + c22 * g2;
            const fs_v4 r0 = F00 * q0 + F01 * q1 + F02 * q2;
            const fs_v4 r1 = F10 * q0 + F11 * q1 + F12 * q2;
            const fs_v4 r2 = F20 * q0 + F21 * q1 + F22 * q2;
            const fs_v4 gSg = g0 * (s00 * g0 + s01 * g1 + s02 * g2)
                            + g1 * (s01 * g0 + s11 * g1 + s12 * g2)
                            + g2 * (s02 * g0 + s12 * g1 + s22 * g2);
            const fs_v4 iso = gSg + c_k3 * (r0 * r0 + r1 * r1 + r2 * r2);
            fs_v4 *da = d3e + 6 * a;
            da[0] += c_rr * r0 * r0 + 2.0 * c_pr * p0 * r0 + iso;
            da[1] += c_rr * r1 * r1 + 2.0 * c_pr * p1 * r1 + iso;
            da[2] += c_rr * r2 * r2 + 2.0 * c_pr * p2 * r2 + iso;
            da[3] += c_rr * r0 * r1 + c_pr * (p0 * r1 + r0 * p1);
            da[4] += c_rr * r1 * r2 + c_pr * (p1 * r2 + r1 * p2);
            da[5] += c_rr * r0 * r2 + c_pr * (p0 * r2 + r0 * p2);
        }
    }
}

/* 8-wide AVX2 FP32 3x3 diagonal blocks (6 symmetric entries per node a=0..9) for SVK / linear.
 * Reads directly from packed gr.st8 (15 fs_v8f per GP: F[9], wS[6]). */
FS_INLINE void fs_nl_diag3_svk_b8f(const float *dN4, const fs_v8f *jinv, int step,
                                   const fs_v8f *wlam, const fs_v8f *wmu,
                                   const fs_v8f *gp_state, int nlgeom, fs_v8f d3e[60])
{
    fs_v8f J00 = jinv[0], J01 = jinv[1], J02 = jinv[2];
    fs_v8f J10 = jinv[3], J11 = jinv[4], J12 = jinv[5];
    fs_v8f J20 = jinv[6], J21 = jinv[7], J22 = jinv[8];
    fs_v8f wl = wlam[0], wm = wmu[0], wlm = wl + wm;
    fs_v8f wJJ00 = wm * (J00 * J00 + J01 * J01 + J02 * J02);
    fs_v8f wJJ11 = wm * (J10 * J10 + J11 * J11 + J12 * J12);
    fs_v8f wJJ22 = wm * (J20 * J20 + J21 * J21 + J22 * J22);
    fs_v8f wJJ01 = wm * (J00 * J10 + J01 * J11 + J02 * J12);
    fs_v8f wJJ12 = wm * (J10 * J20 + J11 * J21 + J12 * J22);
    fs_v8f wJJ02 = wm * (J00 * J20 + J01 * J21 + J02 * J22);
    for (int g = 0; g < 4; g++) {
        if (step && g > 0) {
            const fs_v8f *ji = jinv + 9 * g;
            J00 = ji[0]; J01 = ji[1]; J02 = ji[2];
            J10 = ji[3]; J11 = ji[4]; J12 = ji[5];
            J20 = ji[6]; J21 = ji[7]; J22 = ji[8];
            wl = wlam[g]; wm = wmu[g]; wlm = wl + wm;
            wJJ00 = wm * (J00 * J00 + J01 * J01 + J02 * J02);
            wJJ11 = wm * (J10 * J10 + J11 * J11 + J12 * J12);
            wJJ22 = wm * (J20 * J20 + J21 * J21 + J22 * J22);
            wJJ01 = wm * (J00 * J10 + J01 * J11 + J02 * J12);
            wJJ12 = wm * (J10 * J20 + J11 * J21 + J12 * J22);
            wJJ02 = wm * (J00 * J20 + J01 * J21 + J02 * J22);
        }
        const float *dN = dN4 + 30 * g;
        if (!nlgeom) {
            for (int a = 0; a < 10; a++) {
                const float d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
                const fs_v8f g0 = d0 * J00 + d1 * J10 + d2 * J20;
                const fs_v8f g1 = d0 * J01 + d1 * J11 + d2 * J21;
                const fs_v8f g2 = d0 * J02 + d1 * J12 + d2 * J22;
                const fs_v8f gg = (d0 * d0) * wJJ00 + (d1 * d1) * wJJ11 + (d2 * d2) * wJJ22
                                + (2.0f * d0 * d1) * wJJ01 + (2.0f * d1 * d2) * wJJ12 + (2.0f * d0 * d2) * wJJ02;
                const fs_v8f wg0 = wlm * g0, wg1 = wlm * g1, wg2 = wlm * g2;
                fs_v8f *da = d3e + 6 * a;
                if (g == 0) {
                    da[0] = wg0 * g0 + gg; da[1] = wg1 * g1 + gg; da[2] = wg2 * g2 + gg;
                    da[3] = wg0 * g1; da[4] = wg1 * g2; da[5] = wg0 * g2;
                } else {
                    da[0] += wg0 * g0 + gg; da[1] += wg1 * g1 + gg; da[2] += wg2 * g2 + gg;
                    da[3] += wg0 * g1; da[4] += wg1 * g2; da[5] += wg0 * g2;
                }
            }
        } else {
            const fs_v8f *st = gp_state + 15 * g;
            const fs_v8f F00 = st[0], F01 = st[1], F02 = st[2];
            const fs_v8f F10 = st[3], F11 = st[4], F12 = st[5];
            const fs_v8f F20 = st[6], F21 = st[7], F22 = st[8];
            const fs_v8f s00 = st[9], s11 = st[10], s22 = st[11];
            const fs_v8f s01 = st[12], s12 = st[13], s02 = st[14];
            const fs_v8f B00 = F00 * F00 + F01 * F01 + F02 * F02;
            const fs_v8f B11 = F10 * F10 + F11 * F11 + F12 * F12;
            const fs_v8f B22 = F20 * F20 + F21 * F21 + F22 * F22;
            const fs_v8f B01 = F00 * F10 + F01 * F11 + F02 * F12;
            const fs_v8f B12 = F10 * F20 + F11 * F21 + F12 * F22;
            const fs_v8f B02 = F00 * F20 + F01 * F21 + F02 * F22;
            // Pre-contract FJ = F * J^T and JSJ = J * (wS) * J^T once per GP (eliminates g=J^T*dN inside a=0..9 loop)
            const fs_v8f FJ00 = F00 * J00 + F01 * J01 + F02 * J02;
            const fs_v8f FJ01 = F00 * J10 + F01 * J11 + F02 * J12;
            const fs_v8f FJ02 = F00 * J20 + F01 * J21 + F02 * J22;
            const fs_v8f FJ10 = F10 * J00 + F11 * J01 + F12 * J02;
            const fs_v8f FJ11 = F10 * J10 + F11 * J11 + F12 * J12;
            const fs_v8f FJ12 = F10 * J20 + F11 * J21 + F12 * J22;
            const fs_v8f FJ20 = F20 * J00 + F21 * J01 + F22 * J02;
            const fs_v8f FJ21 = F20 * J10 + F21 * J11 + F22 * J12;
            const fs_v8f FJ22 = F20 * J20 + F21 * J21 + F22 * J22;
            const fs_v8f M00 = s00 * J00 + s01 * J01 + s02 * J02;
            const fs_v8f M01 = s01 * J00 + s11 * J01 + s12 * J02;
            const fs_v8f M02 = s02 * J00 + s12 * J01 + s22 * J02;
            const fs_v8f M10 = s00 * J10 + s01 * J11 + s02 * J12;
            const fs_v8f M11 = s01 * J10 + s11 * J11 + s12 * J12;
            const fs_v8f M12 = s02 * J10 + s12 * J11 + s22 * J12;
            const fs_v8f M20 = s00 * J20 + s01 * J21 + s02 * J22;
            const fs_v8f M21 = s01 * J20 + s11 * J21 + s12 * J22;
            const fs_v8f M22 = s02 * J20 + s12 * J21 + s22 * J22;
            const fs_v8f JSJ00 = M00 * J00 + M01 * J01 + M02 * J02;
            const fs_v8f JSJ11 = M10 * J10 + M11 * J11 + M12 * J12;
            const fs_v8f JSJ22 = M20 * J20 + M21 * J21 + M22 * J22;
            const fs_v8f JSJ01 = M00 * J10 + M01 * J11 + M02 * J12;
            const fs_v8f JSJ12 = M10 * J20 + M11 * J21 + M12 * J22;
            const fs_v8f JSJ02 = M00 * J20 + M01 * J21 + M02 * J22;
            for (int a = 0; a < 10; a++) {
                const float d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
                const float c00 = d0 * d0, c11 = d1 * d1, c22 = d2 * d2;
                const float c01 = 2.0f * d0 * d1, c12 = 2.0f * d1 * d2, c02 = 2.0f * d0 * d2;
                const fs_v8f p0 = d0 * FJ00 + d1 * FJ01 + d2 * FJ02;
                const fs_v8f p1 = d0 * FJ10 + d1 * FJ11 + d2 * FJ12;
                const fs_v8f p2 = d0 * FJ20 + d1 * FJ21 + d2 * FJ22;
                const fs_v8f gSg = c00 * JSJ00 + c11 * JSJ11 + c22 * JSJ22 + c01 * JSJ01 + c12 * JSJ12 + c02 * JSJ02;
                const fs_v8f wmg = c00 * wJJ00 + c11 * wJJ11 + c22 * wJJ22 + c01 * wJJ01 + c12 * wJJ12 + c02 * wJJ02;
                const fs_v8f wp0 = wlm * p0, wp1 = wlm * p1, wp2 = wlm * p2;
                fs_v8f *da = d3e + 6 * a;
                if (g == 0) {
                    da[0] = wp0 * p0 + wmg * B00 + gSg;
                    da[1] = wp1 * p1 + wmg * B11 + gSg;
                    da[2] = wp2 * p2 + wmg * B22 + gSg;
                    da[3] = wp0 * p1 + wmg * B01;
                    da[4] = wp1 * p2 + wmg * B12;
                    da[5] = wp0 * p2 + wmg * B02;
                } else {
                    da[0] += wp0 * p0 + wmg * B00 + gSg;
                    da[1] += wp1 * p1 + wmg * B11 + gSg;
                    da[2] += wp2 * p2 + wmg * B22 + gSg;
                    da[3] += wp0 * p1 + wmg * B01;
                    da[4] += wp1 * p2 + wmg * B12;
                    da[5] += wp0 * p2 + wmg * B02;
                }
            }
        }
    }
}

/* Exact 8-wide AVX2 FP32 spatial 3x3 diagonal blocks for compressible Neo-Hookean.
 * Reads ONLY gr.st8 (17 fs_v8f/GP: J_cur[9], b_tilde[6], c1, m3) — zero F/wS/Ci/jinv loads!
 * (K_aa)_{ij} = (c1 + m3)*h_i*h_j - (2/3)*(bh_i*h_j + h_i*bh_j) + (h.bh)*delta_ij. */
FS_INLINE void fs_nl_diag3_nh_b8f(const float *dN4, const fs_v8f *gp_state, fs_v8f d3e[60])
{
    const float M23 = -2.0f / 3.0f;
    for (int g = 0; g < 4; g++) {
        const fs_v8f *st = gp_state + 17 * g;
        const fs_v8f J00 = st[0], J01 = st[1], J02 = st[2];
        const fs_v8f J10 = st[3], J11 = st[4], J12 = st[5];
        const fs_v8f J20 = st[6], J21 = st[7], J22 = st[8];
        const fs_v8f b00 = st[9], b11 = st[10], b22 = st[11];
        const fs_v8f b01 = st[12], b12 = st[13], b02 = st[14];
        const fs_v8f c1m3 = st[15] + st[16];
        const float *dN = dN4 + 30 * g;
        for (int a = 0; a < 10; a++) {
            const float d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
            const fs_v8f h0 = d0 * J00 + d1 * J10 + d2 * J20;
            const fs_v8f h1 = d0 * J01 + d1 * J11 + d2 * J21;
            const fs_v8f h2 = d0 * J02 + d1 * J12 + d2 * J22;
            const fs_v8f bh0 = b00 * h0 + b01 * h1 + b02 * h2;
            const fs_v8f bh1 = b01 * h0 + b11 * h1 + b12 * h2;
            const fs_v8f bh2 = b02 * h0 + b12 * h1 + b22 * h2;
            const fs_v8f hbh = h0 * bh0 + h1 * bh1 + h2 * bh2;
            const fs_v8f t0 = M23 * bh0, t1 = M23 * bh1, t2 = M23 * bh2;
            const fs_v8f ch0 = c1m3 * h0, ch1 = c1m3 * h1, ch2 = c1m3 * h2;
            fs_v8f *da = d3e + 6 * a;
            if (g == 0) {
                da[0] = ch0 * h0 + 2.0f * h0 * t0 + hbh;
                da[1] = ch1 * h1 + 2.0f * h1 * t1 + hbh;
                da[2] = ch2 * h2 + 2.0f * h2 * t2 + hbh;
                da[3] = ch0 * h1 + h0 * t1 + t0 * h1;
                da[4] = ch1 * h2 + h1 * t2 + t1 * h2;
                da[5] = ch0 * h2 + h0 * t2 + t0 * h2;
            } else {
                da[0] += ch0 * h0 + 2.0f * h0 * t0 + hbh;
                da[1] += ch1 * h1 + 2.0f * h1 * t1 + hbh;
                da[2] += ch2 * h2 + 2.0f * h2 * t2 + hbh;
                da[3] += ch0 * h1 + h0 * t1 + t0 * h1;
                da[4] += ch1 * h2 + h1 * t2 + t1 * h2;
                da[5] += ch0 * h2 + h0 * t2 + t0 * h2;
            }
        }
    }
}

/* Diagonal blocks of straight elements with isotropic plasticity and small deflection: cm as in fs_nl_pls_apply_b8f, cstep 9;
   any = 0: no point yields and all four have the state of the first. */
FS_INLINE void fs_nl_diag3_pls_b4(const double *dN4, const fs_v4 *J, const fs_v4 *cm, int any, fs_v4 d3e[60])
{
    for (int g = 0; g < 4; g++) {
        const fs_v4 *cg = cm + (any ? 9 * g : 0);
        const fs_v4 mu = cg[1], lm = cg[0] + cg[1], c = cg[2];
        const double *dN = dN4 + 30 * g;
        for (int a = 0; a < 10; a++) {
            const double d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
            const fs_v4 h0 = d0 * J[0] + d1 * J[3] + d2 * J[6];
            const fs_v4 h1 = d0 * J[1] + d1 * J[4] + d2 * J[7];
            const fs_v4 h2 = d0 * J[2] + d1 * J[5] + d2 * J[8];
            const fs_v4 hh = mu * (h0 * h0 + h1 * h1 + h2 * h2);
            fs_v4 v[6] = {lm * h0 * h0 + hh, lm * h1 * h1 + hh, lm * h2 * h2 + hh, lm * h0 * h1, lm * h1 * h2, lm * h0 * h2};
            if (any) {
                const fs_v4 n0 = cg[3] * h0 + cg[6] * h1 + cg[8] * h2;
                const fs_v4 n1 = cg[6] * h0 + cg[4] * h1 + cg[7] * h2;
                const fs_v4 n2 = cg[8] * h0 + cg[7] * h1 + cg[5] * h2;
                const fs_v4 c0 = c * n0, c1 = c * n1, c2 = c * n2;
                v[0] -= c0 * n0; v[1] -= c1 * n1; v[2] -= c2 * n2;
                v[3] -= c0 * n1; v[4] -= c1 * n2; v[5] -= c0 * n2;
            }
            for (int k = 0; k < 6; k++) d3e[6 * a + k] = g == 0 ? v[k] : d3e[6 * a + k] + v[k];
        }
    }
}

/* Exact 4-wide AVX2 FP64 spatial 3x3 symmetrized diagonal blocks for J2 plasticity (small-strain & Simo-1988).
 * Reads 29 fs_v4/GP: J_cur[9], b_tilde[6], c1, m3, m_tilde[6], n[6].
 * sym(K_aa)_{ij} = (c1 + m3)*h_i*h_j - (2/3)*(bh_i*h_j + h_i*bh_j) + (h.bh)*delta_ij + 0.5*(nh_i*mh_j + mh_i*nh_j). */
FS_INLINE void fs_nl_diag3_pl_b4(const double *dN4, const fs_v4 gp_state[4][29], fs_v4 d3e[60])
{
    const double M23 = -2.0 / 3.0;
    for (int g = 0; g < 4; g++) {
        const fs_v4 *st = gp_state[g];
        const fs_v4 J00 = st[0], J01 = st[1], J02 = st[2];
        const fs_v4 J10 = st[3], J11 = st[4], J12 = st[5];
        const fs_v4 J20 = st[6], J21 = st[7], J22 = st[8];
        const fs_v4 b00 = st[9], b11 = st[10], b22 = st[11];
        const fs_v4 b01 = st[12], b12 = st[13], b02 = st[14];
        const fs_v4 c1m3 = st[15] + st[16];
        const fs_v4 m00 = st[17], m11 = st[18], m22 = st[19], m01 = st[20], m12 = st[21], m02 = st[22];
        const fs_v4 n00 = st[23], n11 = st[24], n22 = st[25], n01 = st[26], n12 = st[27], n02 = st[28];
        const double *dN = dN4 + 30 * g;
        for (int a = 0; a < 10; a++) {
            const double d0 = dN[3 * a], d1 = dN[3 * a + 1], d2 = dN[3 * a + 2];
            const fs_v4 h0 = d0 * J00 + d1 * J10 + d2 * J20;
            const fs_v4 h1 = d0 * J01 + d1 * J11 + d2 * J21;
            const fs_v4 h2 = d0 * J02 + d1 * J12 + d2 * J22;
            const fs_v4 bh0 = b00 * h0 + b01 * h1 + b02 * h2;
            const fs_v4 bh1 = b01 * h0 + b11 * h1 + b12 * h2;
            const fs_v4 bh2 = b02 * h0 + b12 * h1 + b22 * h2;
            const fs_v4 mh0 = m00 * h0 + m01 * h1 + m02 * h2;
            const fs_v4 mh1 = m01 * h0 + m11 * h1 + m12 * h2;
            const fs_v4 mh2 = m02 * h0 + m12 * h1 + m22 * h2;
            const fs_v4 nh0 = n00 * h0 + n01 * h1 + n02 * h2;
            const fs_v4 nh1 = n01 * h0 + n11 * h1 + n12 * h2;
            const fs_v4 nh2 = n02 * h0 + n12 * h1 + n22 * h2;
            const fs_v4 hbh = h0 * bh0 + h1 * bh1 + h2 * bh2;
            const fs_v4 t0 = M23 * bh0, t1 = M23 * bh1, t2 = M23 * bh2;
            const fs_v4 ch0 = c1m3 * h0, ch1 = c1m3 * h1, ch2 = c1m3 * h2;
            const fs_v4 d00 = ch0 * h0 + 2.0 * h0 * t0 + hbh + nh0 * mh0;
            const fs_v4 d11 = ch1 * h1 + 2.0 * h1 * t1 + hbh + nh1 * mh1;
            const fs_v4 d22 = ch2 * h2 + 2.0 * h2 * t2 + hbh + nh2 * mh2;
            const fs_v4 d01 = ch0 * h1 + h0 * t1 + t0 * h1 + 0.5 * (nh0 * mh1 + nh1 * mh0);
            const fs_v4 d12 = ch1 * h2 + h1 * t2 + t1 * h2 + 0.5 * (nh1 * mh2 + nh2 * mh1);
            const fs_v4 d02 = ch0 * h2 + h0 * t2 + t0 * h2 + 0.5 * (nh0 * mh2 + nh2 * mh0);
            fs_v4 *da = d3e + 6 * a;
            if (g == 0) {
                da[0] = d00; da[1] = d11; da[2] = d22; da[3] = d01; da[4] = d12; da[5] = d02;
            } else {
                da[0] += d00; da[1] += d11; da[2] += d22; da[3] += d01; da[4] += d12; da[5] += d02;
            }
        }
    }
}

/* 8-wide AVX2 FP32 1-GP coarse tet4 upper-triangle 3x3 blocks (10 blocks: (0,0)..(3,3)) for affine all-free SVK/linear.
 * wl = w_tot * lam, wm = w_tot * mu; F[9] = F_bar, wS[6] = sum_g (w_g * S_g). */
FS_INLINE void fs_nl_coarse_svk_b8f(const fs_v8f *jinv, fs_v8f wl, fs_v8f wm,
                                    const fs_v8f *F, const fs_v8f *wS,
                                    int nlgeom, int include_geo, fs_v8f blk[10][9])
{
    const fs_v8f J00 = jinv[0], J01 = jinv[1], J02 = jinv[2];
    const fs_v8f J10 = jinv[3], J11 = jinv[4], J12 = jinv[5];
    const fs_v8f J20 = jinv[6], J21 = jinv[7], J22 = jinv[8];
    const fs_v8f g[4][3] = {
        {-(J00 + J10 + J20), -(J01 + J11 + J21), -(J02 + J12 + J22)},
        {J00, J01, J02},
        {J10, J11, J12},
        {J20, J21, J22}
    };
    if (!nlgeom) {
        fs_v8f wg[4][3], mg[4][3];
        for (int a = 0; a < 4; a++) {
            for (int i = 0; i < 3; i++) {
                wg[a][i] = wl * g[a][i];
                mg[a][i] = wm * g[a][i];
            }
        }
        int idx = 0;
        for (int a = 0; a < 4; a++) {
            for (int b = a; b < 4; b++, idx++) {
                const fs_v8f dd = wm * (g[a][0] * g[b][0] + g[a][1] * g[b][1] + g[a][2] * g[b][2]);
                for (int i = 0; i < 3; i++) {
                    for (int j = 0; j < 3; j++) {
                        fs_v8f v = wg[a][i] * g[b][j] + mg[b][i] * g[a][j];
                        if (i == j) v += dd;
                        blk[idx][3 * i + j] = v;
                    }
                }
            }
        }
        return;
    }
    const fs_v8f F00 = F[0], F01 = F[1], F02 = F[2];
    const fs_v8f F10 = F[3], F11 = F[4], F12 = F[5];
    const fs_v8f F20 = F[6], F21 = F[7], F22 = F[8];
    fs_v8f p[4][3], wp[4][3], mp[4][3];
    for (int a = 0; a < 4; a++) {
        p[a][0] = F00 * g[a][0] + F01 * g[a][1] + F02 * g[a][2];
        p[a][1] = F10 * g[a][0] + F11 * g[a][1] + F12 * g[a][2];
        p[a][2] = F20 * g[a][0] + F21 * g[a][1] + F22 * g[a][2];
        for (int i = 0; i < 3; i++) {
            wp[a][i] = wl * p[a][i];
            mp[a][i] = wm * p[a][i];
        }
    }
    const fs_v8f B00 = F00 * F00 + F01 * F01 + F02 * F02;
    const fs_v8f B11 = F10 * F10 + F11 * F11 + F12 * F12;
    const fs_v8f B22 = F20 * F20 + F21 * F21 + F22 * F22;
    const fs_v8f B01 = F00 * F10 + F01 * F11 + F02 * F12;
    const fs_v8f B12 = F10 * F20 + F11 * F21 + F12 * F22;
    const fs_v8f B02 = F00 * F20 + F01 * F21 + F02 * F22;
    const fs_v8f B[9] = {B00, B01, B02, B01, B11, B12, B02, B12, B22};
    fs_v8f Sg[4][3];
    if (include_geo) {
        const fs_v8f s00 = wS[0], s11 = wS[1], s22 = wS[2];
        const fs_v8f s01 = wS[3], s12 = wS[4], s02 = wS[5];
        for (int a = 0; a < 4; a++) {
            Sg[a][0] = s00 * g[a][0] + s01 * g[a][1] + s02 * g[a][2];
            Sg[a][1] = s01 * g[a][0] + s11 * g[a][1] + s12 * g[a][2];
            Sg[a][2] = s02 * g[a][0] + s12 * g[a][1] + s22 * g[a][2];
        }
    }
    int idx = 0;
    for (int a = 0; a < 4; a++) {
        for (int b = a; b < 4; b++, idx++) {
            const fs_v8f wmg = wm * (g[a][0] * g[b][0] + g[a][1] * g[b][1] + g[a][2] * g[b][2]);
            const fs_v8f ws = include_geo
                ? (Sg[a][0] * g[b][0] + Sg[a][1] * g[b][1] + Sg[a][2] * g[b][2])
                : (fs_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    fs_v8f v = wp[a][i] * p[b][j] + mp[b][i] * p[a][j] + wmg * B[3 * i + j];
                    if (i == j) v += ws;
                    blk[idx][3 * i + j] = v;
                }
            }
        }
    }
}

/* 8-wide AVX2 FP32 1-GP spatial coarse tet4 upper-triangle 3x3 blocks for affine all-free Neo-Hookean.
 * st[0..8] = avg J_cur[9], st[9..14] = sum_g b_tilde[6], st[15] = sum_g c1, st[16] = sum_g m3.
 * (K_ab)_{ij} = c1*ha_i*hb_j + m3*hb_i*ha_j - (2/3)*(bha_i*hb_j + ha_i*bhb_j) + (ha.bhb)*delta_ij. */
FS_INLINE void fs_nl_coarse_nh_b8f(const fs_v8f st[17], fs_v8f blk[10][9])
{
    const float M23 = -2.0f / 3.0f;
    const fs_v8f J00 = st[0], J01 = st[1], J02 = st[2];
    const fs_v8f J10 = st[3], J11 = st[4], J12 = st[5];
    const fs_v8f J20 = st[6], J21 = st[7], J22 = st[8];
    const fs_v8f b00 = st[9], b11 = st[10], b22 = st[11];
    const fs_v8f b01 = st[12], b12 = st[13], b02 = st[14];
    const fs_v8f c1 = st[15], m3 = st[16];
    const fs_v8f h[4][3] = {
        {-(J00 + J10 + J20), -(J01 + J11 + J21), -(J02 + J12 + J22)},
        {J00, J01, J02},
        {J10, J11, J12},
        {J20, J21, J22}
    };
    fs_v8f bh[4][3], t[4][3], q[4][3], mh[4][3];
    for (int a = 0; a < 4; a++) {
        bh[a][0] = b00 * h[a][0] + b01 * h[a][1] + b02 * h[a][2];
        bh[a][1] = b01 * h[a][0] + b11 * h[a][1] + b12 * h[a][2];
        bh[a][2] = b02 * h[a][0] + b12 * h[a][1] + b22 * h[a][2];
        for (int i = 0; i < 3; i++) {
            t[a][i] = M23 * bh[a][i];
            q[a][i] = c1 * h[a][i] + t[a][i];
            mh[a][i] = m3 * h[a][i];
        }
    }
    int idx = 0;
    for (int a = 0; a < 4; a++) {
        for (int b = a; b < 4; b++, idx++) {
            const fs_v8f hbh = h[a][0] * bh[b][0] + h[a][1] * bh[b][1] + h[a][2] * bh[b][2];
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    fs_v8f v = q[a][i] * h[b][j] + mh[b][i] * h[a][j] + h[a][i] * t[b][j];
                    if (i == j) v += hbh;
                    blk[idx][3 * i + j] = v;
                }
            }
        }
    }
}

/* Gradients of the four corner functions at a point with the inverse Jacobian J (9) */
FS_INLINE void fs_nl_coarse_grads_b8f(const fs_v8f *J, fs_v8f h[4][3])
{
    for (int k = 0; k < 3; k++) {
        h[1][k] = J[k];
        h[2][k] = J[3 + k];
        h[3][k] = J[6 + k];
        h[0][k] = -(J[k] + J[3 + k] + J[6 + k]);
    }
}

/* Adds one Gauss point of eight elements with a general law to the upper-triangle 3x3 blocks of the coarse tet4:
 * st[0..8] = inverse Jacobian, st[9..29] = w c (upper triangle by rows, order xx yy zz xy yz zx),
 * st[30..35] = w tau. */
FS_INLINE void fs_nl_coarse_gen_b8f(const fs_v8f st[36], fs_v8f blk[10][9])
{
    static const int U[6][6] = {{0, 1, 2, 3, 4, 5}, {1, 6, 7, 8, 9, 10}, {2, 7, 11, 12, 13, 14},
                                {3, 8, 12, 15, 16, 17}, {4, 9, 13, 16, 18, 19}, {5, 10, 14, 17, 19, 20}};
    const fs_v8f *c = st + 9, *s = st + 30;
    fs_v8f h[4][3];
    fs_nl_coarse_grads_b8f(st, h);
    for (int b = 0; b < 4; b++) {
        const fs_v8f g0 = h[b][0], g1 = h[b][1], g2 = h[b][2];
        fs_v8f S[3][6];
        for (int k = 0; k < 6; k++) {
            const int *u = U[k];
            S[0][k] = c[u[0]] * g0 + c[u[3]] * g1 + c[u[5]] * g2;
            S[1][k] = c[u[3]] * g0 + c[u[1]] * g1 + c[u[4]] * g2;
            S[2][k] = c[u[5]] * g0 + c[u[4]] * g1 + c[u[2]] * g2;
        }
        const fs_v8f v0 = s[0] * g0 + s[3] * g1 + s[5] * g2;
        const fs_v8f v1 = s[3] * g0 + s[1] * g1 + s[4] * g2;
        const fs_v8f v2 = s[5] * g0 + s[4] * g1 + s[2] * g2;
        for (int a = 0; a <= b; a++) {
            const fs_v8f a0 = h[a][0], a1 = h[a][1], a2 = h[a][2];
            const fs_v8f geo = a0 * v0 + a1 * v1 + a2 * v2;
            fs_v8f *k = blk[a * (9 - a) / 2 + (b - a)];
            for (int j = 0; j < 3; j++) {
                k[j] += a0 * S[j][0] + a1 * S[j][3] + a2 * S[j][5];
                k[3 + j] += a0 * S[j][3] + a1 * S[j][1] + a2 * S[j][4];
                k[6 + j] += a0 * S[j][5] + a1 * S[j][4] + a2 * S[j][2];
                k[4 * j] += geo;
            }
        }
    }
}

/* Adds the plastic part of one Gauss point of eight J2 elements, symmetrized, to the same blocks:
 * sp[0..8] = J^-1, sp[17..22] = m, sp[23..28] = n (xx yy zz xy yz zx). The rest of sp is that of fs_nl_coarse_nh_b8f. */
FS_INLINE void fs_nl_coarse_plastic_b8f(const fs_v8f *sp, fs_v8f blk[10][9])
{
    const fs_v8f *m = sp + 17, *n = sp + 23;
    fs_v8f h[4][3], mh[4][3], nh[4][3];
    fs_nl_coarse_grads_b8f(sp, h);
    for (int a = 0; a < 4; a++) {
        const fs_v8f h0 = 0.5f * h[a][0], h1 = 0.5f * h[a][1], h2 = 0.5f * h[a][2];
        mh[a][0] = m[0] * h0 + m[3] * h1 + m[5] * h2;
        mh[a][1] = m[3] * h0 + m[1] * h1 + m[4] * h2;
        mh[a][2] = m[5] * h0 + m[4] * h1 + m[2] * h2;
        nh[a][0] = n[0] * h[a][0] + n[3] * h[a][1] + n[5] * h[a][2];
        nh[a][1] = n[3] * h[a][0] + n[1] * h[a][1] + n[4] * h[a][2];
        nh[a][2] = n[5] * h[a][0] + n[4] * h[a][1] + n[2] * h[a][2];
    }
    for (int a = 0, idx = 0; a < 4; a++)
        for (int b = a; b < 4; b++, idx++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) blk[idx][3 * i + j] += nh[a][i] * mh[b][j] + mh[a][i] * nh[b][j];
}

#endif /* GCC AVX2 vector extensions */
#endif /* FS_NL_KERNEL_H */
