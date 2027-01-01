// Thermal solver: residual, tangent and its products, nodal heat flux
#include "thermal_parts.hpp"

namespace fs {
namespace thermal_parts {

#if defined(FS_TH_HAVE_SIMD) && defined(__AVX__)
// Uniform-material isotropic affine residual with compile-time k(T)/cp(T) segment counts (KM, CM in {0,1,2}):
// all PWL broadcasts hoisted out of the batch loop, no per-batch material branches.
template <bool INTERIOR, bool HAS_CAP, bool COMPUTE_TPG, int KM, int CM>
FS_TH_NOINLINE void ThermalProblem::eval_res_iso4_fast(Pack4 &pk, double inv_dt,
                                                       const double * __restrict__ Tp,
                                                       const double * __restrict__ Tpp,
                                                       double * __restrict__ fi, int lo, int hi,
                                                       const MatFast * __restrict__ umf) const
{
    static_assert(KM >= 0 && KM <= 2 && CM >= 0 && CM <= 2 && (HAS_CAP || CM == 0), "unsupported PWL table");
    const int nb = pk.nb;
    const int * __restrict__ ndp = pk.nd.data();
    const double * __restrict__ Gp = pk.M.data();
    const double * __restrict__ wrp = HAS_CAP ? pk.w_rho.data() : nullptr;
    double * __restrict__ tpgp = HAS_CAP ? pk.Tpg.data() : nullptr;
    const unsigned ulen = (unsigned)(hi - lo);

    ThPwlV4<KM> kp;
    kp.load(umf->k0[0], umf->k_T.data(), umf->k_val.data(), umf->k_slope.data());
    ThPwlV4<CM> cp;
    if constexpr (HAS_CAP) cp.load(umf->cp0, umf->cp_T.data(), umf->cp_val.data(), umf->cp_slope.data());

    for (int b = 0; b < nb; b++) {
        const int * __restrict__ nd = ndp + 40 * (size_t)b;
        if constexpr (HAS_CAP && COMPUTE_TPG) {
            fs_th_v4 Tpe[10], Tpg_tmp[4];
            th_gather10_v4(Tpp, nd, Tpe);
            th_tet10_eval_gp_T_vec<fs_th_v4, double>(Tpe, Tpg_tmp);
            fs_th_v4 *Tpg_dst = reinterpret_cast<fs_th_v4 *>(tpgp + 16 * (size_t)b);
            Tpg_dst[0] = Tpg_tmp[0]; Tpg_dst[1] = Tpg_tmp[1];
            Tpg_dst[2] = Tpg_tmp[2]; Tpg_dst[3] = Tpg_tmp[3];
        }

        fs_th_v4 Te[10], Tg[4];
        th_gather10_v4(Tp, nd, Te);
        th_tet10_eval_gp_T_vec<fs_th_v4, double>(Te, Tg);

        fs_th_v4 Kv[4];
        Kv[0] = kp.eval(Tg[0]); Kv[1] = kp.eval(Tg[1]);
        Kv[2] = kp.eval(Tg[2]); Kv[3] = kp.eval(Tg[3]);

        fs_th_v4 cap_v[4];
        if constexpr (HAS_CAP) {
            const fs_th_v4 *Tpg_src = reinterpret_cast<const fs_th_v4 *>(tpgp + 16 * (size_t)b);
            const fs_th_v4 wr_idt = (*reinterpret_cast<const fs_th_v4 *>(wrp + 4 * (size_t)b)) * inv_dt;
            if constexpr (CM == 0) {
                const fs_th_v4 c_sc = wr_idt * cp.y0;
                for (int g = 0; g < 4; g++) cap_v[g] = c_sc * (Tg[g] - Tpg_src[g]);
            } else {
                for (int g = 0; g < 4; g++) cap_v[g] = wr_idt * cp.eval(Tg[g]) * (Tg[g] - Tpg_src[g]);
            }
        }

        const fs_th_v4 *Gv = reinterpret_cast<const fs_th_v4 *>(Gp + 24 * (size_t)b);
        fs_th_v4 fe[10];
        th_tet10_apply_vec<fs_th_v4, double, 2, HAS_CAP, false, false, false, true>(
            Gv, Kv, HAS_CAP ? cap_v : nullptr, nullptr, 0.0, Te, nullptr, fe);
        th_scatter10_v4<INTERIOR>(fi, nd, fe, lo, ulen);
    }
}
#endif

#if defined(FS_TH_HAVE_SIMD) && defined(__AVX__)
template <bool INTERIOR, bool HAS_CAP, bool COMPUTE_TPG, int KM>
FS_TH_FORCE_INLINE void ThermalProblem::eval_res_iso4_fast_cm(int cm, Pack4 &pk, double inv_dt, const double *Tp, const double *Tpp,
                                                              double *fi, int lo, int hi, const MatFast *umf) const
{
    if constexpr (!HAS_CAP) {
        (void)cm;
        eval_res_iso4_fast<INTERIOR, false, COMPUTE_TPG, KM, 0>(pk, inv_dt, Tp, Tpp, fi, lo, hi, umf);
    } else {
        switch (cm) {
        case 0:  eval_res_iso4_fast<INTERIOR, true, COMPUTE_TPG, KM, 0>(pk, inv_dt, Tp, Tpp, fi, lo, hi, umf); break;
        case 1:  eval_res_iso4_fast<INTERIOR, true, COMPUTE_TPG, KM, 1>(pk, inv_dt, Tp, Tpp, fi, lo, hi, umf); break;
        default: eval_res_iso4_fast<INTERIOR, true, COMPUTE_TPG, KM, 2>(pk, inv_dt, Tp, Tpp, fi, lo, hi, umf); break;
        }
    }
}
#endif

template <bool INTERIOR, bool HAS_CAP, bool COMPUTE_TPG>
FS_TH_NOINLINE void ThermalProblem::eval_res_iso4_slow(Pack4 &pk, double inv_dt,
                                                       const double * __restrict__ Tp,
                                                       const double * __restrict__ Tpp,
                                                       double * __restrict__ fi, int lo, int hi) const
{
    const int nb = pk.nb;
    const int * __restrict__ ndp = pk.nd.data();
    const double * __restrict__ Gp = pk.M.data();
    const double * __restrict__ wrp = HAS_CAP ? pk.w_rho.data() : nullptr;
    double * __restrict__ tpgp = HAS_CAP ? pk.Tpg.data() : nullptr;
    const int * __restrict__ bmat = pk.batch_mat.data();
    const int * __restrict__ lmat = pk.lane_mat.data();
    const unsigned ulen = (unsigned)(hi - lo);

#if defined(FS_TH_HAVE_SIMD)
    const MatFast *umf = (pk.uniform_mat >= 0) ? &mat_fast[(size_t)pk.uniform_mat] : nullptr;
    for (int b = 0; b < nb; b++) {
        const int * __restrict__ nd = ndp + 40 * (size_t)b;
        if constexpr (HAS_CAP && COMPUTE_TPG) {
            fs_th_v4 Tpe[10], Tpg_tmp[4];
            th_gather10_v4(Tpp, nd, Tpe);
            th_tet10_eval_gp_T_vec<fs_th_v4, double>(Tpe, Tpg_tmp);
            fs_th_v4 *Tpg_dst = reinterpret_cast<fs_th_v4 *>(tpgp + 16 * (size_t)b);
            Tpg_dst[0] = Tpg_tmp[0]; Tpg_dst[1] = Tpg_tmp[1];
            Tpg_dst[2] = Tpg_tmp[2]; Tpg_dst[3] = Tpg_tmp[3];
        }
        fs_th_v4 Te[10], Tg[4];
        th_gather10_v4(Tp, nd, Te);
        th_tet10_eval_gp_T_vec<fs_th_v4, double>(Te, Tg);

        fs_th_v4 Kv[4];
        if (umf) {
            for (int g = 0; g < 4; g++) { fs_th_v4 d; umf->eval_k_v4<false>(Tg[g], Kv[g], d); }
        } else {
            const int bm = bmat[b];
            if (bm >= 0) {
                const MatFast &mf = mat_fast[(size_t)bm];
                for (int g = 0; g < 4; g++) { fs_th_v4 d; mf.eval_k_v4<false>(Tg[g], Kv[g], d); }
            } else {
                const int *lm = lmat + 4 * (size_t)b;
                for (int g = 0; g < 4; g++) {
                    alignas(32) double tgb[4], kb[4];
                    std::memcpy(tgb, &Tg[g], sizeof(tgb));
                    for (int l = 0; l < 4; l++) { double dk = 0.0; mat_fast[(size_t)lm[l]].eval_k_iso(tgb[l], kb[l], dk); }
                    std::memcpy(&Kv[g], kb, sizeof(kb));
                }
            }
        }

        fs_th_v4 cap_v[4];
        if constexpr (HAS_CAP) {
            const fs_th_v4 *Tpg_src = reinterpret_cast<const fs_th_v4 *>(tpgp + 16 * (size_t)b);
            const fs_th_v4 wr_idt = (*reinterpret_cast<const fs_th_v4 *>(wrp + 4 * (size_t)b)) * inv_dt;
            if (umf) {
                for (int g = 0; g < 4; g++) {
                    fs_th_v4 cpg, d; umf->eval_cp_v4<false>(Tg[g], cpg, d);
                    cap_v[g] = wr_idt * cpg * (Tg[g] - Tpg_src[g]);
                }
            } else {
                const int bm = bmat[b];
                if (bm >= 0) {
                    const MatFast &mf = mat_fast[(size_t)bm];
                    for (int g = 0; g < 4; g++) {
                        fs_th_v4 cpg, d; mf.eval_cp_v4<false>(Tg[g], cpg, d);
                        cap_v[g] = wr_idt * cpg * (Tg[g] - Tpg_src[g]);
                    }
                } else {
                    const int *lm = lmat + 4 * (size_t)b;
                    for (int g = 0; g < 4; g++) {
                        alignas(32) double tgb[4], cpb[4];
                        std::memcpy(tgb, &Tg[g], sizeof(tgb));
                        for (int l = 0; l < 4; l++) { double dcp = 0.0; mat_fast[(size_t)lm[l]].eval_cp(tgb[l], cpb[l], dcp); }
                        fs_th_v4 cpg; std::memcpy(&cpg, cpb, sizeof(cpb));
                        cap_v[g] = wr_idt * cpg * (Tg[g] - Tpg_src[g]);
                    }
                }
            }
        }

        const fs_th_v4 *Gv = reinterpret_cast<const fs_th_v4 *>(Gp + 24 * (size_t)b);
        fs_th_v4 fe[10];
        th_tet10_apply_vec<fs_th_v4, double, 2, HAS_CAP, false, false, false, true>(
            Gv, Kv, HAS_CAP ? cap_v : nullptr, nullptr, 0.0, Te, nullptr, fe);
        th_scatter10_v4<INTERIOR>(fi, nd, fe, lo, ulen);
    }
#else
    (void)bmat;
    for (int b = 0; b < nb; b++) {
        const int * __restrict__ nd = ndp + 40 * (size_t)b;
        for (int l = 0; l < 4; l++) {
            const int e = pk.elems[(size_t)(4 * b + l)];
            if (e < 0) continue;
            const auto &mf = mat_fast[(size_t)lmat[4 * b + l]];
            double Te[10], Tpe[10], Tg[4], gr[12], Tpg[4], q[12], cap_v[4], fe[10], G[6];
            for (int a = 0; a < 10; a++) Te[a] = Tp[nd[4 * a + l]];
            th_tet10_eval_gp_vals(Te, Tg, gr);
            if constexpr (HAS_CAP) {
                if constexpr (COMPUTE_TPG) {
                    for (int a = 0; a < 10; a++) Tpe[a] = Tpp[nd[4 * a + l]];
                    th_tet10_eval_gp_T(Tpe, Tpg);
                    for (int g = 0; g < 4; g++) tpgp[16 * (size_t)b + 4 * g + l] = Tpg[g];
                } else {
                    for (int g = 0; g < 4; g++) Tpg[g] = tpgp[16 * (size_t)b + 4 * g + l];
                }
            }
            for (int k = 0; k < 6; k++) G[k] = Gp[24 * (size_t)b + 4 * k + l];
            const double wr_idt = HAS_CAP ? (wrp[4 * (size_t)b + l] * inv_dt) : 0.0;
            for (int g = 0; g < 4; g++) {
                double kg = 0.0, dk = 0.0;
                mf.eval_k_iso(Tg[g], kg, dk);
                const double r0 = gr[3 * g + 0], r1 = gr[3 * g + 1], r2 = gr[3 * g + 2];
                q[3 * g + 0] = kg * (G[0] * r0 + G[1] * r1 + G[2] * r2);
                q[3 * g + 1] = kg * (G[1] * r0 + G[3] * r1 + G[4] * r2);
                q[3 * g + 2] = kg * (G[2] * r0 + G[4] * r1 + G[5] * r2);
                if constexpr (HAS_CAP) {
                    double cp = 0.0, dcp = 0.0;
                    mf.eval_cp(Tg[g], cp, dcp);
                    cap_v[g] = wr_idt * cp * (Tg[g] - Tpg[g]);
                }
            }
            th_tet10_push_gp_vals_vec<double, double, HAS_CAP>(q, cap_v, fe);
            for (int a = 0; a < 10; a++) {
                const int id = nd[4 * a + l];
                if constexpr (INTERIOR) fi[id] += fe[a];
                else if ((unsigned)(id - lo) < ulen) fi[id] += fe[a];
            }
        }
    }
#endif
}

template <bool INTERIOR, bool HAS_CAP, bool COMPUTE_TPG>
void ThermalProblem::eval_res_iso4_tpl(Pack4 &pk, double inv_dt,
                                       const double * __restrict__ Tp,
                                       const double * __restrict__ Tpp,
                                       double * __restrict__ fi, int lo, int hi) const
{
    if (pk.nb == 0) return;
#if defined(FS_TH_HAVE_SIMD) && defined(__AVX__)
    const MatFast *umf = (pk.uniform_mat >= 0) ? &mat_fast[(size_t)pk.uniform_mat] : nullptr;
    const int km = !umf ? -1 : (umf->k_const ? 0 : (umf->k_strict_inc && umf->n_k == 2 ? 1 : (umf->k_strict_inc && umf->n_k == 3 ? 2 : 3)));
    const int cm = (!HAS_CAP || !umf) ? -1 : (umf->cp_const ? 0 : (umf->cp_strict_inc && umf->n_cp == 2 ? 1 : (umf->cp_strict_inc && umf->n_cp == 3 ? 2 : 3)));
    if (umf && km >= 0 && km <= 2 && (!HAS_CAP || (cm >= 0 && cm <= 2))) {
        switch (km) {
        case 0:  eval_res_iso4_fast_cm<INTERIOR, HAS_CAP, COMPUTE_TPG, 0>(cm, pk, inv_dt, Tp, Tpp, fi, lo, hi, umf); break;
        case 1:  eval_res_iso4_fast_cm<INTERIOR, HAS_CAP, COMPUTE_TPG, 1>(cm, pk, inv_dt, Tp, Tpp, fi, lo, hi, umf); break;
        default: eval_res_iso4_fast_cm<INTERIOR, HAS_CAP, COMPUTE_TPG, 2>(cm, pk, inv_dt, Tp, Tpp, fi, lo, hi, umf); break;
        }
        return;
    }
#endif
    eval_res_iso4_slow<INTERIOR, HAS_CAP, COMPUTE_TPG>(pk, inv_dt, Tp, Tpp, fi, lo, hi);
}

template <bool INTERIOR, bool HAS_CAP>
void ThermalProblem::accum_diag_aff4_tpl(const Pack4 &pk, double * __restrict__ dpK, double * __restrict__ dpM, int lo, int hi,
                                         double *mass_diag_out) const
{
    const int nb = pk.nb;
    if (nb == 0) return;
    const int * __restrict__ ndp = pk.nd.data();
    const double * __restrict__ Mp = pk.M.data();
    const double * __restrict__ Cp = HAS_CAP ? pk.C.data() : nullptr;
    const unsigned ulen = (unsigned)(hi - lo);
    double msum = 0.0;
    constexpr double GA = FS_TH_GA, GB = FS_TH_GB;
    constexpr double NCA  = GA * (2.0 * GA - 1.0);
    constexpr double NCB  = GB * (2.0 * GB - 1.0);
    constexpr double NMA  = 4.0 * GA * GB;
    constexpr double NMB  = 4.0 * GB * GB;
    constexpr double C_CC = NCA * NCA + 3.0 * NCB * NCB;
    constexpr double C_MC = 2.0 * (NMA * NMA + NMB * NMB);
    for (int b = 0; b < nb; b++) {
        const int * __restrict__ nd = ndp + 40 * (size_t)b;
#if defined(FS_TH_HAVE_SIMD)
        const fs_th_v4 *Mv = reinterpret_cast<const fs_th_v4 *>(Mp + 24 * (size_t)b);
        fs_th_v4 de[10];
        th_tet10_diag_aff_vec<fs_th_v4, double>(Mv, de);
        for (int a = 0; a < 10; a++) {
            const int *na = nd + 4 * a;
            alignas(32) double db[4];
            std::memcpy(db, &de[a], sizeof(db));
            if constexpr (INTERIOR) {
                dpK[na[0]] += db[0]; dpK[na[1]] += db[1]; dpK[na[2]] += db[2]; dpK[na[3]] += db[3];
            } else {
                if ((unsigned)(na[0] - lo) < ulen) dpK[na[0]] += db[0];
                if ((unsigned)(na[1] - lo) < ulen) dpK[na[1]] += db[1];
                if ((unsigned)(na[2] - lo) < ulen) dpK[na[2]] += db[2];
                if ((unsigned)(na[3] - lo) < ulen) dpK[na[3]] += db[3];
            }
        }
        if constexpr (HAS_CAP) {
            const fs_th_v4 c0 = th_vmax0(*reinterpret_cast<const fs_th_v4 *>(Cp + 4 * (size_t)b));
            alignas(32) double cb[4];
            std::memcpy(cb, &c0, sizeof(cb));
            if (mass_diag_out) {
                if constexpr (INTERIOR) {
                    msum += cb[0] + cb[1] + cb[2] + cb[3];
                } else {
                    if ((unsigned)(nd[0] - lo) < ulen) msum += cb[0];
                    if ((unsigned)(nd[1] - lo) < ulen) msum += cb[1];
                    if ((unsigned)(nd[2] - lo) < ulen) msum += cb[2];
                    if ((unsigned)(nd[3] - lo) < ulen) msum += cb[3];
                }
            }
            for (int a = 0; a < 4; a++) {
                const int *na = nd + 4 * a;
                const double v0 = C_CC * cb[0], v1 = C_CC * cb[1], v2 = C_CC * cb[2], v3 = C_CC * cb[3];
                if constexpr (INTERIOR) {
                    dpM[na[0]] += v0; dpM[na[1]] += v1; dpM[na[2]] += v2; dpM[na[3]] += v3;
                } else {
                    if ((unsigned)(na[0] - lo) < ulen) dpM[na[0]] += v0;
                    if ((unsigned)(na[1] - lo) < ulen) dpM[na[1]] += v1;
                    if ((unsigned)(na[2] - lo) < ulen) dpM[na[2]] += v2;
                    if ((unsigned)(na[3] - lo) < ulen) dpM[na[3]] += v3;
                }
            }
            for (int a = 4; a < 10; a++) {
                const int *na = nd + 4 * a;
                const double v0 = C_MC * cb[0], v1 = C_MC * cb[1], v2 = C_MC * cb[2], v3 = C_MC * cb[3];
                if constexpr (INTERIOR) {
                    dpM[na[0]] += v0; dpM[na[1]] += v1; dpM[na[2]] += v2; dpM[na[3]] += v3;
                } else {
                    if ((unsigned)(na[0] - lo) < ulen) dpM[na[0]] += v0;
                    if ((unsigned)(na[1] - lo) < ulen) dpM[na[1]] += v1;
                    if ((unsigned)(na[2] - lo) < ulen) dpM[na[2]] += v2;
                    if ((unsigned)(na[3] - lo) < ulen) dpM[na[3]] += v3;
                }
            }
        }
#else
        for (int l = 0; l < 4; l++) {
            if (pk.elems[(size_t)(4 * b + l)] < 0) continue;
            double Ml[6], de[10];
            for (int k = 0; k < 6; k++) Ml[k] = Mp[24 * (size_t)b + 4 * k + l];
            th_tet10_diag_aff_vec<double, double>(Ml, de);
            for (int a = 0; a < 10; a++) {
                const int id = nd[4 * a + l];
                if constexpr (INTERIOR) dpK[id] += de[a];
                else if ((unsigned)(id - lo) < ulen) dpK[id] += de[a];
            }
            if constexpr (HAS_CAP) {
                const double c0 = std::max(0.0, Cp[4 * (size_t)b + l]);
                if (mass_diag_out && (INTERIOR || (unsigned)(nd[l] - lo) < ulen)) msum += c0;
                const double cc = C_CC * c0, cm = C_MC * c0;
                for (int a = 0; a < 10; a++) {
                    const int id = nd[4 * a + l];
                    const double v = (a < 4) ? cc : cm;
                    if constexpr (INTERIOR) dpM[id] += v;
                    else if ((unsigned)(id - lo) < ulen) dpM[id] += v;
                }
            }
        }
#endif
    }
    if constexpr (HAS_CAP) {
        if (mass_diag_out) *mass_diag_out += 1.486687370811675 * msum; // 4 * sum_a N_a(g)^2 (unscaled by 1/dt)
    }
}

#if defined(FS_TH_HAVE_SIMD)
// S = (dk/dT) * M * grad T at the four points of a block of four elements, from the 10 nodal temperatures Te.
static FS_TH_FORCE_INLINE void store_s_tangent(const fs_th_v4 *Te, const fs_th_v4 *Gv, const fs_th_v4 *dKv, double *S4d, float *S8f)
{
    constexpr double GB4 = 4.0 * FS_TH_GB, CB4 = GB4 - 1.0, DG4 = 4.0 * (FS_TH_GA - FS_TH_GB);
    fs_th_v4 *Sv_dst = reinterpret_cast<fs_th_v4 *>(S4d);
    const fs_th_v4 u0 = Te[0], u1 = Te[1], u2 = Te[2], u3 = Te[3];
    const fs_th_v4 u4 = Te[4], u5 = Te[5], u6 = Te[6], u7 = Te[7], u8 = Te[8], u9 = Te[9];
    const fs_th_v4 b0  = CB4 * u0 + GB4 * (u4 + u6 + u7);
    const fs_th_v4 rb0 = (CB4 * u1 + GB4 * (u4 + u5 + u8)) - b0;
    const fs_th_v4 rb1 = (CB4 * u2 + GB4 * (u5 + u6 + u9)) - b0;
    const fs_th_v4 rb2 = (CB4 * u3 + GB4 * (u7 + u8 + u9)) - b0;
    auto do_s = [&](int g, const fs_th_v4 &ua, const fs_th_v4 &ub, const fs_th_v4 &uc, const fs_th_v4 &ud) {
        const fs_th_v4 r0 = rb0 + DG4 * (ub - ua);
        const fs_th_v4 r1 = rb1 + DG4 * (uc - ua);
        const fs_th_v4 r2 = rb2 + DG4 * (ud - ua);
        const fs_th_v4 dkg = dKv[g];
        const fs_th_v4 s0 = dkg * (Gv[0] * r0 + Gv[1] * r1 + Gv[2] * r2);
        const fs_th_v4 s1 = dkg * (Gv[1] * r0 + Gv[3] * r1 + Gv[4] * r2);
        const fs_th_v4 s2 = dkg * (Gv[2] * r0 + Gv[4] * r1 + Gv[5] * r2);
        Sv_dst[3 * g + 0] = s0; Sv_dst[3 * g + 1] = s1; Sv_dst[3 * g + 2] = s2;
        store_v4_to_f32(S8f + 8 * (3 * g + 0), s0);
        store_v4_to_f32(S8f + 8 * (3 * g + 1), s1);
        store_v4_to_f32(S8f + 8 * (3 * g + 2), s2);
    };
    do_s(0, u0, u4, u6, u7);
    do_s(1, u4, u1, u5, u8);
    do_s(2, u6, u5, u2, u9);
    do_s(3, u7, u8, u9, u3);
}
#endif

#if defined(FS_TH_HAVE_SIMD) && defined(__AVX__)
template <bool INTERIOR, bool TEMP_COND, bool HAS_CAP, bool NEED_S, bool COMPUTE_TPG>
FS_TH_NOINLINE void ThermalProblem::update_iso_tan_diag_fast(Pack4 &p4, Pack8 &p8,
                                                             const double * __restrict__ Tp,
                                                             const double * __restrict__ Tpp,
                                                             double * __restrict__ dpK, double * __restrict__ dpM, int lo, int hi,
                                                             double *mass_diag_out,
                                                             const MatFast * __restrict__ umf, int km, int cm) const
{
    const int nb = p4.nb;
    const int * __restrict__ ndp = p4.nd.data();
    const double * __restrict__ Gp = p4.M.data();
    const double * __restrict__ wrp = HAS_CAP ? p4.w_rho.data() : nullptr;
    const double * __restrict__ tpgp = (HAS_CAP && !COMPUTE_TPG) ? p4.Tpg.data() : nullptr;
    double * __restrict__ p4K = p4.K.data();
    double * __restrict__ p4C = HAS_CAP ? p4.C.data() : nullptr;
    double * __restrict__ p4S = (TEMP_COND && NEED_S) ? p4.S.data() : nullptr;
    float * __restrict__ p8K = TEMP_COND ? p8.K.data() : nullptr;
    float * __restrict__ p8C = HAS_CAP ? p8.C.data() : nullptr;
    float * __restrict__ p8S = (TEMP_COND && NEED_S) ? p8.S.data() : nullptr;
    const unsigned ulen = (unsigned)(hi - lo);
    double msum = 0.0;
    fs_th_v4 msum_v = {0.0, 0.0, 0.0, 0.0};

    const double k0s = (TEMP_COND && umf) ? umf->k0[0] : 0.0;
    const double kt0 = (TEMP_COND && km >= 1) ? umf->k_T[0] : 0.0;
    const double kt1 = (TEMP_COND && km >= 1) ? umf->k_T[1] : 0.0;
    const double kt2 = (TEMP_COND && km == 2) ? umf->k_T[2] : 0.0;
    const double ky0 = (TEMP_COND && km >= 1) ? umf->k_val[0] : 0.0;
    const double ks0 = (TEMP_COND && km >= 1) ? umf->k_slope[0] : 0.0;
    const double ks1 = (TEMP_COND && km == 2) ? umf->k_slope[1] : 0.0;
    const double cp0s = (HAS_CAP && umf) ? umf->cp0 : 0.0;
    const double ct0 = (HAS_CAP && cm >= 1) ? umf->cp_T[0] : 0.0;
    const double ct1 = (HAS_CAP && cm >= 1) ? umf->cp_T[1] : 0.0;
    const double ct2 = (HAS_CAP && cm == 2) ? umf->cp_T[2] : 0.0;
    const double cy0 = (HAS_CAP && cm >= 1) ? umf->cp_val[0] : 0.0;
    const double cs0 = (HAS_CAP && cm >= 1) ? umf->cp_slope[0] : 0.0;
    const double cs1 = (HAS_CAP && cm == 2) ? umf->cp_slope[1] : 0.0;

    for (int b = 0; b < nb; b++) {
        const int * __restrict__ nd = ndp + 40 * (size_t)b;
        const int b8 = b >> 1;
        const int l8_off = (b & 1) << 2;
        const fs_th_v4 *Gv = reinterpret_cast<const fs_th_v4 *>(Gp + 24 * (size_t)b);
        fs_th_v4 Kv[4], Cpos[4];
        if constexpr (TEMP_COND || HAS_CAP) {
            fs_th_v4 Tpg_loc[4];
            const fs_th_v4 *Tpg_src = nullptr;
            if constexpr (HAS_CAP) {
                if constexpr (COMPUTE_TPG) {
                    fs_th_v4 Tpe[10];
                    th_gather10_v4(Tpp, nd, Tpe);
                    th_tet10_eval_gp_T_vec<fs_th_v4, double>(Tpe, Tpg_loc);
                    Tpg_src = Tpg_loc;
                } else {
                    Tpg_src = reinterpret_cast<const fs_th_v4 *>(tpgp + 16 * (size_t)b);
                }
            }

            fs_th_v4 Te[10], Tg[4];
            th_gather10_v4(Tp, nd, Te);
            th_tet10_eval_gp_T_vec<fs_th_v4, double>(Te, Tg);

            if constexpr (TEMP_COND) {
                fs_th_v4 dKv[4];
                if (km == 0) {
                    const fs_th_v4 k0 = {k0s, k0s, k0s, k0s};
                    const fs_th_v4 z0 = {0.0, 0.0, 0.0, 0.0};
                    for (int g = 0; g < 4; g++) { Kv[g] = k0; if constexpr (NEED_S) dKv[g] = z0; }
                } else if (km == 1) {
                    const __m256d t0 = _mm256_set1_pd(kt0), t1 = _mm256_set1_pd(kt1);
                    const __m256d y0 = _mm256_set1_pd(ky0), s0 = _mm256_set1_pd(ks0);
                    for (int g = 0; g < 4; g++) {
                        __m256d T; std::memcpy(&T, &Tg[g], sizeof(T));
                        const __m256d tc = _mm256_min_pd(_mm256_max_pd(T, t0), t1);
                        const __m256d v = _mm256_add_pd(y0, _mm256_mul_pd(_mm256_sub_pd(tc, t0), s0));
                        std::memcpy(&Kv[g], &v, sizeof(v));
                        if constexpr (NEED_S) {
                            const __m256d dv = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(T, t0, _CMP_GT_OQ),
                                                                           _mm256_cmp_pd(T, t1, _CMP_LT_OQ)), s0);
                            std::memcpy(&dKv[g], &dv, sizeof(dv));
                        }
                    }
                } else {
                    const __m256d t0 = _mm256_set1_pd(kt0), t1 = _mm256_set1_pd(kt1), t2 = _mm256_set1_pd(kt2);
                    const __m256d y0 = _mm256_set1_pd(ky0), s0 = _mm256_set1_pd(ks0), s1 = _mm256_set1_pd(ks1);
                    for (int g = 0; g < 4; g++) {
                        __m256d T; std::memcpy(&T, &Tg[g], sizeof(T));
                        const __m256d c0 = _mm256_min_pd(_mm256_max_pd(T, t0), t1);
                        const __m256d c1 = _mm256_min_pd(_mm256_max_pd(T, t1), t2);
                        const __m256d v = _mm256_add_pd(_mm256_add_pd(y0, _mm256_mul_pd(_mm256_sub_pd(c0, t0), s0)),
                                                        _mm256_mul_pd(_mm256_sub_pd(c1, t1), s1));
                        std::memcpy(&Kv[g], &v, sizeof(v));
                        if constexpr (NEED_S) {
                            const __m256d m0 = _mm256_and_pd(_mm256_cmp_pd(T, t0, _CMP_GT_OQ), _mm256_cmp_pd(T, t1, _CMP_LE_OQ));
                            const __m256d m1 = _mm256_and_pd(_mm256_cmp_pd(T, t1, _CMP_GT_OQ), _mm256_cmp_pd(T, t2, _CMP_LT_OQ));
                            const __m256d dv = _mm256_or_pd(_mm256_and_pd(m0, s0), _mm256_and_pd(m1, s1));
                            std::memcpy(&dKv[g], &dv, sizeof(dv));
                        }
                    }
                }
                fs_th_v4 *Kv_dst = reinterpret_cast<fs_th_v4 *>(p4K + 16 * (size_t)b);
                for (int g = 0; g < 4; g++) {
                    Kv_dst[g] = Kv[g];
                    store_v4_to_f32(p8K + 32 * (size_t)b8 + 8 * g + l8_off, Kv[g]);
                }
                if constexpr (NEED_S) store_s_tangent(Te, Gv, dKv, p4S + 48 * (size_t)b, p8S + 96 * (size_t)b8 + l8_off);
            } else {
                const fs_th_v4 *Kv_src = reinterpret_cast<const fs_th_v4 *>(p4K + 16 * (size_t)b);
                Kv[0] = Kv_src[0]; Kv[1] = Kv_src[1]; Kv[2] = Kv_src[2]; Kv[3] = Kv_src[3];
            }

            if constexpr (HAS_CAP) {
                fs_th_v4 *Cv_dst = reinterpret_cast<fs_th_v4 *>(p4C + 16 * (size_t)b);
                const fs_th_v4 wr_v = *reinterpret_cast<const fs_th_v4 *>(wrp + 4 * (size_t)b);
                fs_th_v4 cpv[4], dcpv[4];
                if (cm == 0) {
                    const fs_th_v4 c0 = {cp0s, cp0s, cp0s, cp0s};
                    const fs_th_v4 z0 = {0.0, 0.0, 0.0, 0.0};
                    for (int g = 0; g < 4; g++) { cpv[g] = c0; dcpv[g] = z0; }
                } else if (cm == 1) {
                    const __m256d t0 = _mm256_set1_pd(ct0), t1 = _mm256_set1_pd(ct1);
                    const __m256d y0 = _mm256_set1_pd(cy0), s0 = _mm256_set1_pd(cs0);
                    for (int g = 0; g < 4; g++) {
                        __m256d T; std::memcpy(&T, &Tg[g], sizeof(T));
                        const __m256d tc = _mm256_min_pd(_mm256_max_pd(T, t0), t1);
                        const __m256d v = _mm256_add_pd(y0, _mm256_mul_pd(_mm256_sub_pd(tc, t0), s0));
                        const __m256d dv = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(T, t0, _CMP_GT_OQ),
                                                                       _mm256_cmp_pd(T, t1, _CMP_LT_OQ)), s0);
                        std::memcpy(&cpv[g], &v, sizeof(v));
                        std::memcpy(&dcpv[g], &dv, sizeof(dv));
                    }
                } else {
                    const __m256d t0 = _mm256_set1_pd(ct0), t1 = _mm256_set1_pd(ct1), t2 = _mm256_set1_pd(ct2);
                    const __m256d y0 = _mm256_set1_pd(cy0), s0 = _mm256_set1_pd(cs0), s1 = _mm256_set1_pd(cs1);
                    for (int g = 0; g < 4; g++) {
                        __m256d T; std::memcpy(&T, &Tg[g], sizeof(T));
                        const __m256d c0 = _mm256_min_pd(_mm256_max_pd(T, t0), t1);
                        const __m256d c1 = _mm256_min_pd(_mm256_max_pd(T, t1), t2);
                        const __m256d v = _mm256_add_pd(_mm256_add_pd(y0, _mm256_mul_pd(_mm256_sub_pd(c0, t0), s0)),
                                                        _mm256_mul_pd(_mm256_sub_pd(c1, t1), s1));
                        const __m256d m0 = _mm256_and_pd(_mm256_cmp_pd(T, t0, _CMP_GT_OQ), _mm256_cmp_pd(T, t1, _CMP_LE_OQ));
                        const __m256d m1 = _mm256_and_pd(_mm256_cmp_pd(T, t1, _CMP_GT_OQ), _mm256_cmp_pd(T, t2, _CMP_LT_OQ));
                        const __m256d dv = _mm256_or_pd(_mm256_and_pd(m0, s0), _mm256_and_pd(m1, s1));
                        std::memcpy(&cpv[g], &v, sizeof(v));
                        std::memcpy(&dcpv[g], &dv, sizeof(dv));
                    }
                }
                for (int g = 0; g < 4; g++) {
                    const fs_th_v4 cg = wr_v * (cpv[g] + dcpv[g] * (Tg[g] - Tpg_src[g]));
                    Cv_dst[g] = cg;
                    const fs_th_v4 cpg = th_vmax0(cg);
                    Cpos[g] = cpg;
                    store_v4_to_f32(p8C + 32 * (size_t)b8 + 8 * g + l8_off, cpg);
                }
                if (mass_diag_out) {
                    const fs_th_v4 cs = (Cpos[0] + Cpos[1]) + (Cpos[2] + Cpos[3]);
                    if constexpr (INTERIOR) {
                        msum_v = msum_v + cs;
                    } else {
                        alignas(32) double cb[4];
                        std::memcpy(cb, &cs, sizeof(cb));
                        if ((unsigned)(nd[0] - lo) < ulen) msum += cb[0];
                        if ((unsigned)(nd[1] - lo) < ulen) msum += cb[1];
                        if ((unsigned)(nd[2] - lo) < ulen) msum += cb[2];
                        if ((unsigned)(nd[3] - lo) < ulen) msum += cb[3];
                    }
                }
            }
        } else {
            const fs_th_v4 *Kv_src = reinterpret_cast<const fs_th_v4 *>(p4K + 16 * (size_t)b);
            Kv[0] = Kv_src[0]; Kv[1] = Kv_src[1]; Kv[2] = Kv_src[2]; Kv[3] = Kv_src[3];
        }

        fs_th_v4 de[10];
        th_tet10_diag_iso_aff_vec<fs_th_v4, double>(Gv, Kv, de);
        th_scatter10_v4<INTERIOR>(dpK, nd, de, lo, ulen);
        if constexpr (HAS_CAP) {
            fs_th_v4 dc[10];
            th_tet10_diag_cap_vec<fs_th_v4, double>(Cpos, dc);
            th_scatter10_v4<INTERIOR>(dpM, nd, dc, lo, ulen);
        }
    }
    if constexpr (HAS_CAP) {
        if (mass_diag_out) {
            if constexpr (INTERIOR) {
                alignas(32) double mb[4];
                std::memcpy(mb, &msum_v, sizeof(mb));
                msum += mb[0] + mb[1] + mb[2] + mb[3];
            }
            *mass_diag_out += 0.3716718427029188 * msum; // sum_a N_a(g)^2 (unscaled by 1/dt)
        }
    }
}
#endif

template <bool INTERIOR, bool TEMP_COND, bool HAS_CAP, bool NEED_S, bool COMPUTE_TPG>
FS_TH_NOINLINE void ThermalProblem::update_iso_tan_diag_slow(Pack4 &p4, Pack8 &p8,
                                                             const double * __restrict__ Tp,
                                                             const double * __restrict__ Tpp,
                                                             double * __restrict__ dpK, double * __restrict__ dpM, int lo, int hi,
                                                             double *mass_diag_out) const
{
    const int nb = p4.nb;
    const int * __restrict__ ndp = p4.nd.data();
    const double * __restrict__ Gp = p4.M.data();
    const double * __restrict__ wrp = HAS_CAP ? p4.w_rho.data() : nullptr;
    const double * __restrict__ tpgp = (HAS_CAP && !COMPUTE_TPG) ? p4.Tpg.data() : nullptr;
    double * __restrict__ p4K = p4.K.data();
    double * __restrict__ p4C = HAS_CAP ? p4.C.data() : nullptr;
    double * __restrict__ p4S = (TEMP_COND && NEED_S) ? p4.S.data() : nullptr;
    float * __restrict__ p8K = TEMP_COND ? p8.K.data() : nullptr;
    float * __restrict__ p8C = HAS_CAP ? p8.C.data() : nullptr;
    float * __restrict__ p8S = (TEMP_COND && NEED_S) ? p8.S.data() : nullptr;
    const int * __restrict__ bmat = p4.batch_mat.data();
    const int * __restrict__ lmat = p4.lane_mat.data();
    const unsigned ulen = (unsigned)(hi - lo);
    double msum = 0.0;

#if defined(FS_TH_HAVE_SIMD)
    const MatFast *umf = (p4.uniform_mat >= 0) ? &mat_fast[(size_t)p4.uniform_mat] : nullptr;

    for (int b = 0; b < nb; b++) {
        const int * __restrict__ nd = ndp + 40 * (size_t)b;
        const int b8 = b >> 1;
        const int l8_off = (b & 1) << 2;
        const fs_th_v4 *Gv = reinterpret_cast<const fs_th_v4 *>(Gp + 24 * (size_t)b);
        fs_th_v4 Kv[4], Cpos[4];
        if constexpr (TEMP_COND || HAS_CAP) {
            fs_th_v4 Tpg_loc[4];
            const fs_th_v4 *Tpg_src = nullptr;
            if constexpr (HAS_CAP) {
                if constexpr (COMPUTE_TPG) {
                    fs_th_v4 Tpe[10];
                    th_gather10_v4(Tpp, nd, Tpe);
                    th_tet10_eval_gp_T_vec<fs_th_v4, double>(Tpe, Tpg_loc);
                    Tpg_src = Tpg_loc;
                } else {
                    Tpg_src = reinterpret_cast<const fs_th_v4 *>(tpgp + 16 * (size_t)b);
                }
            }
            fs_th_v4 Te[10], Tg[4];
            th_gather10_v4(Tp, nd, Te);
            th_tet10_eval_gp_T_vec<fs_th_v4, double>(Te, Tg);

            if constexpr (TEMP_COND) {
                fs_th_v4 dKv[4];
                if (umf) {
                    for (int g = 0; g < 4; g++) umf->eval_k_v4<NEED_S>(Tg[g], Kv[g], dKv[g]);
                } else {
                    const int bm = bmat[b];
                    if (bm >= 0) {
                        const MatFast &mf = mat_fast[(size_t)bm];
                        for (int g = 0; g < 4; g++) mf.eval_k_v4<NEED_S>(Tg[g], Kv[g], dKv[g]);
                    } else {
                        const int *lm = lmat + 4 * (size_t)b;
                        for (int g = 0; g < 4; g++) {
                            alignas(32) double tgb[4], kb[4], dkb[4];
                            std::memcpy(tgb, &Tg[g], sizeof(tgb));
                            for (int l = 0; l < 4; l++) mat_fast[(size_t)lm[l]].eval_k_iso(tgb[l], kb[l], dkb[l]);
                            std::memcpy(&Kv[g], kb, sizeof(kb));
                            if constexpr (NEED_S) std::memcpy(&dKv[g], dkb, sizeof(dkb));
                        }
                    }
                }
                fs_th_v4 *Kv_dst = reinterpret_cast<fs_th_v4 *>(p4K + 16 * (size_t)b);
                for (int g = 0; g < 4; g++) {
                    Kv_dst[g] = Kv[g];
                    store_v4_to_f32(p8K + 32 * (size_t)b8 + 8 * g + l8_off, Kv[g]);
                }
                if constexpr (NEED_S) store_s_tangent(Te, Gv, dKv, p4S + 48 * (size_t)b, p8S + 96 * (size_t)b8 + l8_off);
            } else {
                const fs_th_v4 *Kv_src = reinterpret_cast<const fs_th_v4 *>(p4K + 16 * (size_t)b);
                Kv[0] = Kv_src[0]; Kv[1] = Kv_src[1]; Kv[2] = Kv_src[2]; Kv[3] = Kv_src[3];
            }

            if constexpr (HAS_CAP) {
                fs_th_v4 *Cv_dst = reinterpret_cast<fs_th_v4 *>(p4C + 16 * (size_t)b);
                const fs_th_v4 wr_v = *reinterpret_cast<const fs_th_v4 *>(wrp + 4 * (size_t)b);
                fs_th_v4 cpv[4], dcpv[4];
                if (umf) {
                    for (int g = 0; g < 4; g++) umf->eval_cp_v4<true>(Tg[g], cpv[g], dcpv[g]);
                } else {
                    const int bm = bmat[b];
                    if (bm >= 0) {
                        const MatFast &mf = mat_fast[(size_t)bm];
                        for (int g = 0; g < 4; g++) mf.eval_cp_v4<true>(Tg[g], cpv[g], dcpv[g]);
                    } else {
                        const int *lm = lmat + 4 * (size_t)b;
                        for (int g = 0; g < 4; g++) {
                            alignas(32) double tgb[4], cpb[4], dcpb[4];
                            std::memcpy(tgb, &Tg[g], sizeof(tgb));
                            for (int l = 0; l < 4; l++) mat_fast[(size_t)lm[l]].eval_cp(tgb[l], cpb[l], dcpb[l]);
                            std::memcpy(&cpv[g], cpb, sizeof(cpb));
                            std::memcpy(&dcpv[g], dcpb, sizeof(dcpb));
                        }
                    }
                }
                for (int g = 0; g < 4; g++) {
                    const fs_th_v4 cg = wr_v * (cpv[g] + dcpv[g] * (Tg[g] - Tpg_src[g]));
                    Cv_dst[g] = cg;
                    const fs_th_v4 cpg = th_vmax0(cg);
                    Cpos[g] = cpg;
                    store_v4_to_f32(p8C + 32 * (size_t)b8 + 8 * g + l8_off, cpg);
                }
                if (mass_diag_out) {
                    const fs_th_v4 cs = (Cpos[0] + Cpos[1]) + (Cpos[2] + Cpos[3]);
                    alignas(32) double cb[4];
                    std::memcpy(cb, &cs, sizeof(cb));
                    if constexpr (INTERIOR) {
                        msum += cb[0] + cb[1] + cb[2] + cb[3];
                    } else {
                        if ((unsigned)(nd[0] - lo) < ulen) msum += cb[0];
                        if ((unsigned)(nd[1] - lo) < ulen) msum += cb[1];
                        if ((unsigned)(nd[2] - lo) < ulen) msum += cb[2];
                        if ((unsigned)(nd[3] - lo) < ulen) msum += cb[3];
                    }
                }
            }
        } else {
            const fs_th_v4 *Kv_src = reinterpret_cast<const fs_th_v4 *>(p4K + 16 * (size_t)b);
            Kv[0] = Kv_src[0]; Kv[1] = Kv_src[1]; Kv[2] = Kv_src[2]; Kv[3] = Kv_src[3];
        }

        fs_th_v4 de[10];
        th_tet10_diag_iso_aff_vec<fs_th_v4, double>(Gv, Kv, de);
        th_scatter10_v4<INTERIOR>(dpK, nd, de, lo, ulen);
        if constexpr (HAS_CAP) {
            fs_th_v4 dc[10];
            th_tet10_diag_cap_vec<fs_th_v4, double>(Cpos, dc);
            th_scatter10_v4<INTERIOR>(dpM, nd, dc, lo, ulen);
        }
    }
#else
    (void)bmat;
    for (int b = 0; b < nb; b++) {
        const int * __restrict__ nd = ndp + 40 * (size_t)b;
        const int b8 = b >> 1;
        const int l8_off = (b & 1) << 2;
        for (int l = 0; l < 4; l++) {
            const int e = p4.elems[(size_t)(4 * b + l)];
            if (e < 0) continue;
            const auto &mf = mat_fast[(size_t)lmat[4 * b + l]];
            double G[6], Kl[4], Cpos[4], de[10], dc[10];
            for (int k = 0; k < 6; k++) G[k] = Gp[24 * (size_t)b + 4 * k + l];
            if constexpr (TEMP_COND || HAS_CAP) {
                double Te[10], Tpe[10], Tg[4], gr[12], Tpg[4];
                for (int a = 0; a < 10; a++) Te[a] = Tp[nd[4 * a + l]];
                if constexpr (TEMP_COND && NEED_S) th_tet10_eval_gp_vals(Te, Tg, gr);
                else th_tet10_eval_gp_T(Te, Tg);
                if constexpr (HAS_CAP) {
                    if constexpr (COMPUTE_TPG) {
                        for (int a = 0; a < 10; a++) Tpe[a] = Tpp[nd[4 * a + l]];
                        th_tet10_eval_gp_T(Tpe, Tpg);
                    } else {
                        for (int g = 0; g < 4; g++) Tpg[g] = tpgp[16 * (size_t)b + 4 * g + l];
                    }
                }
                const double wr_v = HAS_CAP ? wrp[4 * (size_t)b + l] : 0.0;
                for (int g = 0; g < 4; g++) {
                    if constexpr (TEMP_COND) {
                        double dk = 0.0;
                        mf.eval_k_iso(Tg[g], Kl[g], dk);
                        p4K[16 * (size_t)b + 4 * g + l] = Kl[g];
                        p8K[32 * (size_t)b8 + 8 * g + l8_off + l] = (float)Kl[g];
                        if constexpr (NEED_S) {
                            const double r0 = gr[3 * g + 0], r1 = gr[3 * g + 1], r2 = gr[3 * g + 2];
                            const double s0 = dk * (G[0] * r0 + G[1] * r1 + G[2] * r2);
                            const double s1 = dk * (G[1] * r0 + G[3] * r1 + G[4] * r2);
                            const double s2 = dk * (G[2] * r0 + G[4] * r1 + G[5] * r2);
                            p4S[48 * (size_t)b + 4 * (3 * g + 0) + l] = s0;
                            p4S[48 * (size_t)b + 4 * (3 * g + 1) + l] = s1;
                            p4S[48 * (size_t)b + 4 * (3 * g + 2) + l] = s2;
                            p8S[96 * (size_t)b8 + 8 * (3 * g + 0) + l8_off + l] = (float)s0;
                            p8S[96 * (size_t)b8 + 8 * (3 * g + 1) + l8_off + l] = (float)s1;
                            p8S[96 * (size_t)b8 + 8 * (3 * g + 2) + l8_off + l] = (float)s2;
                        }
                    } else {
                        Kl[g] = p4K[16 * (size_t)b + 4 * g + l];
                    }
                    if constexpr (HAS_CAP) {
                        double cp = 0.0, dcp = 0.0;
                        mf.eval_cp(Tg[g], cp, dcp);
                        const double cg = wr_v * (cp + dcp * (Tg[g] - Tpg[g]));
                        p4C[16 * (size_t)b + 4 * g + l] = cg;
                        Cpos[g] = std::max(0.0, cg);
                        p8C[32 * (size_t)b8 + 8 * g + l8_off + l] = (float)Cpos[g];
                        if (mass_diag_out && (INTERIOR || (unsigned)(nd[l] - lo) < ulen)) msum += Cpos[g];
                    }
                }
            } else {
                for (int g = 0; g < 4; g++) Kl[g] = p4K[16 * (size_t)b + 4 * g + l];
            }
            th_tet10_diag_iso_aff_vec<double, double>(G, Kl, de);
            for (int a = 0; a < 10; a++) {
                const int id = nd[4 * a + l];
                if constexpr (INTERIOR) dpK[id] += de[a];
                else if ((unsigned)(id - lo) < ulen) dpK[id] += de[a];
            }
            if constexpr (HAS_CAP) {
                th_tet10_diag_cap_vec<double, double>(Cpos, dc);
                for (int a = 0; a < 10; a++) {
                    const int id = nd[4 * a + l];
                    if constexpr (INTERIOR) dpM[id] += dc[a];
                    else if ((unsigned)(id - lo) < ulen) dpM[id] += dc[a];
                }
            }
        }
    }
#endif
    if constexpr (HAS_CAP) {
        if (mass_diag_out) *mass_diag_out += 0.3716718427029188 * msum; // sum_a N_a(g)^2 (unscaled by 1/dt)
    }
}

template <bool INTERIOR, bool TEMP_COND, bool HAS_CAP, bool NEED_S, bool COMPUTE_TPG>
void ThermalProblem::update_iso_tan_diag_tpl(Pack4 &p4, Pack8 &p8,
                                             const double * __restrict__ Tp,
                                             const double * __restrict__ Tpp,
                                             double * __restrict__ dpK, double * __restrict__ dpM, int lo, int hi,
                                             double *mass_diag_out) const
{
    if (p4.nb == 0) return;
#if defined(FS_TH_HAVE_SIMD) && defined(__AVX__)
    const MatFast *umf = (p4.uniform_mat >= 0) ? &mat_fast[(size_t)p4.uniform_mat] : nullptr;
    const int km = (!TEMP_COND || !umf) ? -1 : (umf->k_const ? 0 : (umf->k_strict_inc && umf->n_k == 2 ? 1 : (umf->k_strict_inc && umf->n_k == 3 ? 2 : 3)));
    const int cm = (!HAS_CAP || !umf) ? -1 : (umf->cp_const ? 0 : (umf->cp_strict_inc && umf->n_cp == 2 ? 1 : (umf->cp_strict_inc && umf->n_cp == 3 ? 2 : 3)));
    const bool fast_ok = (!TEMP_COND || (umf && km >= 0 && km <= 2)) &&
                         (!HAS_CAP   || (umf && cm >= 0 && cm <= 2));
    if (fast_ok) {
        update_iso_tan_diag_fast<INTERIOR, TEMP_COND, HAS_CAP, NEED_S, COMPUTE_TPG>(
            p4, p8, Tp, Tpp, dpK, dpM, lo, hi, mass_diag_out, umf, km, cm);
        return;
    }
#endif
    update_iso_tan_diag_slow<INTERIOR, TEMP_COND, HAS_CAP, NEED_S, COMPUTE_TPG>(
        p4, p8, Tp, Tpp, dpK, dpM, lo, hi, mass_diag_out);
}

template <bool INTERIOR>
void ThermalProblem::update_gen_tan_diag_tpl(Pack4 &p4, Pack8 &p8, bool has_cap,
                                             const double * __restrict__ Tp,
                                             const double * __restrict__ Tpp,
                                             double * __restrict__ dpK, double * __restrict__ dpM, int lo, int hi,
                                             double *mass_diag_out) const
{
    const int nb = p4.nb;
    if (nb == 0) return;
    const unsigned ulen = (unsigned)(hi - lo);
    double msum = 0.0;
    for (int b = 0; b < nb; b++) {
        const int b8 = b >> 1;
        const int l8_off = (b & 1) << 2;
        for (int l = 0; l < 4; l++) {
            const int e = p4.elems[(size_t)(4 * b + l)];
            if (e < 0) continue;
            const int *c = &m.tets[10 * (size_t)e];
            double Te[10], Tpe[10], Tg[4], gr[12], Tpg[4];
            for (int a = 0; a < 10; a++) Te[a] = Tp[c[a]];
            if (any_temp_cond) th_tet10_eval_gp_vals(Te, Tg, gr);
            else th_tet10_eval_gp_T(Te, Tg);
            if (has_cap) {
                for (int a = 0; a < 10; a++) Tpe[a] = Tpp[c[a]];
                th_tet10_eval_gp_T(Tpe, Tpg);
            }
            const auto &mp = elem_mat(m, e);
            const double *ji = ji_of(e);
            const double *wd = &m.wdet[4 * (size_t)e];
            double Me[24], Cpos[4];
            for (int g = 0; g < 4; g++) {
                const double *J = ji + ji_step(e) * g;
                if (any_temp_cond) {
                    double kv[3], dk[3];
                    mp.eval_k(Tg[g], kv, dk);
                    th_tet10_gp_metric(J, wd[g], kv, Me + 6 * g);
                    for (int k = 0; k < 6; k++) {
                        const double mv = Me[6 * g + k];
                        p4.M[96 * (size_t)b + 4 * (6 * g + k) + l] = mv;
                        p8.M[192 * (size_t)b8 + 8 * (6 * g + k) + l8_off + l] = (float)mv;
                    }
                    if (dk[0] != 0.0 || dk[1] != 0.0 || dk[2] != 0.0) {
                        const double gr0 = gr[3 * g + 0], gr1 = gr[3 * g + 1], gr2 = gr[3 * g + 2];
                        const double gx = gr0 * J[0] + gr1 * J[3] + gr2 * J[6];
                        const double gy = gr0 * J[1] + gr1 * J[4] + gr2 * J[7];
                        const double gz = gr0 * J[2] + gr1 * J[5] + gr2 * J[8];
                        const double v0 = wd[g] * dk[0] * gx;
                        const double v1 = wd[g] * dk[1] * gy;
                        const double v2 = wd[g] * dk[2] * gz;
                        const double s0 = v0 * J[0] + v1 * J[1] + v2 * J[2];
                        const double s1 = v0 * J[3] + v1 * J[4] + v2 * J[5];
                        const double s2 = v0 * J[6] + v1 * J[7] + v2 * J[8];
                        p4.S[48 * (size_t)b + 4 * (3 * g + 0) + l] = s0;
                        p4.S[48 * (size_t)b + 4 * (3 * g + 1) + l] = s1;
                        p4.S[48 * (size_t)b + 4 * (3 * g + 2) + l] = s2;
                        p8.S[96 * (size_t)b8 + 8 * (3 * g + 0) + l8_off + l] = (float)s0;
                        p8.S[96 * (size_t)b8 + 8 * (3 * g + 1) + l8_off + l] = (float)s1;
                        p8.S[96 * (size_t)b8 + 8 * (3 * g + 2) + l8_off + l] = (float)s2;
                    } else {
                        p4.S[48 * (size_t)b + 4 * (3 * g + 0) + l] = 0.0;
                        p4.S[48 * (size_t)b + 4 * (3 * g + 1) + l] = 0.0;
                        p4.S[48 * (size_t)b + 4 * (3 * g + 2) + l] = 0.0;
                        p8.S[96 * (size_t)b8 + 8 * (3 * g + 0) + l8_off + l] = 0.0f;
                        p8.S[96 * (size_t)b8 + 8 * (3 * g + 1) + l8_off + l] = 0.0f;
                        p8.S[96 * (size_t)b8 + 8 * (3 * g + 2) + l8_off + l] = 0.0f;
                    }
                } else {
                    for (int k = 0; k < 6; k++) Me[6 * g + k] = p4.M[96 * (size_t)b + 4 * (6 * g + k) + l];
                }
                if (has_cap) {
                    double cp = 0.0, dcp = 0.0;
                    mp.eval_cp(Tg[g], cp, dcp);
                    const double cg = wd[g] * mp.density * (cp + dcp * (Tg[g] - Tpg[g]));
                    p4.C[16 * (size_t)b + 4 * g + l] = cg;
                    Cpos[g] = std::max(0.0, cg);
                    p8.C[32 * (size_t)b8 + 8 * g + l8_off + l] = (float)Cpos[g];
                    if (mass_diag_out && (INTERIOR || (unsigned)(c[0] - lo) < ulen)) msum += Cpos[g];
                } else {
                    Cpos[g] = 0.0;
                }
            }
            double de[10], zeroC[4] = {0.0, 0.0, 0.0, 0.0};
            th_tet10_diag_fast(diag_tbl, Me, zeroC, de);
            if constexpr (INTERIOR) {
                for (int a = 0; a < 10; a++) dpK[c[a]] += de[a];
            } else {
                for (int a = 0; a < 10; a++) if ((unsigned)(c[a] - lo) < ulen) dpK[c[a]] += de[a];
            }
            if (has_cap) {
                double dc[10];
                th_tet10_diag_cap_vec<double, double>(Cpos, dc);
                if constexpr (INTERIOR) {
                    for (int a = 0; a < 10; a++) dpM[c[a]] += dc[a];
                } else {
                    for (int a = 0; a < 10; a++) if ((unsigned)(c[a] - lo) < ulen) dpM[c[a]] += dc[a];
                }
            }
        }
    }
    if (mass_diag_out && has_cap) *mass_diag_out += 0.3716718427029188 * msum;
}

// Residual rp = fsrc - fi (0 on the fixed DOFs) on [lo, hi) and the sums of fsrc^2, fi^2, reaction^2 and rp^2 in o.
static inline void residual_norms(std::ptrdiff_t lo, std::ptrdiff_t hi, const double * __restrict__ fsrc, const double *fi,
                                  const char *fx, double *rp, double o[4])
{
    double e2 = 0.0, i2 = 0.0, r2 = 0.0, rn2 = 0.0;
    for (std::ptrdiff_t i = lo; i < hi; i++) {
        const double fe = fsrc[i], fn = fi[i];
        if (fx[i]) {
            rp[i] = 0.0;
            const double rc = fn - fe;
            r2 += rc * rc;
        } else {
            const double rv = fe - fn;
            rp[i] = rv;
            e2 += fe * fe;
            i2 += fn * fn;
            rn2 += rv * rv;
        }
    }
    o[0] = e2; o[1] = i2; o[2] = r2; o[3] = rn2;
}

// Evaluate internal & external nodal thermal loads at (T, T_prev_eff, t_step, dt).
// Returns free-DOF residual r = f_ext - f_int (0 on fixed DOFs), reference norm, and optionally ||r||_2.
void ThermalProblem::eval_residual(const Vec &T, const Vec &T_prev_eff, double t_step, double dt,
                                   Vec &f_int, Vec &f_ext, Vec &res, double &f_ref_out, double *res_norm_out)
{
    const double t0_clk = th_now();
    const double inv_dt = (!step_steady && dt > 0.0) ? (1.0 / dt) : 0.0;
    f_int.resize((size_t)N);
    f_ext.resize((size_t)N);
    res.resize((size_t)N);
    double *fi = f_int.data();
    double *fe_p = f_ext.data();
    double *rp_out = res.data();
    const double *fc_p = f_ext_const.data();
    const double *Tp = T.data();
    const double *Tpp = T_prev_eff.data();
    const char *fx = ts->fixed.data();
    const bool lin_solid = has_linear_M4 && (inv_dt == 0.0 || has_linear_C4);
    const bool tpg_valid = (!lin_solid && inv_dt > 0.0 && tpp_epoch > 0 &&
                            cached_tpg_epoch == tpp_epoch && cached_tpg_ptr == Tpp);
    const bool fuse_res = dyn_cflux.empty() && dyn_body_flux.empty() && dyn_surf_flux.empty();
    const bool skip_fext_copy = fuse_res && !has_dyn_rad_abs && !has_dyn_film_sink;
    const double sigma = m.stefan_boltzmann;
    const double t_abs = m.abs_zero;
    fsspin::RedSlot red_acc[64] = {};

    auto elem_worker = [&](int tid) {
        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
        const unsigned ulen = (unsigned)(hi - lo);
        std::memset(fi + lo, 0, (size_t)(hi - lo) * sizeof(double));
        if (!skip_fext_copy) std::memcpy(fe_p + lo, fc_p + lo, (size_t)(hi - lo) * sizeof(double));

        if (lin_solid) {
            if (inv_dt > 0.0) {
                apply_pack4_tpl<1, true,  true,  false, false, true>(aff_in4[(size_t)tid], inv_dt, Tp, Tpp, fi, lo, hi);
                apply_pack4_tpl<1, false, true,  false, false, true>(aff_bd4[(size_t)tid], inv_dt, Tp, Tpp, fi, lo, hi);
                apply_pack4_tpl<0, true,  true,  false, false, true>(gen_in4[(size_t)tid], inv_dt, Tp, Tpp, fi, lo, hi);
                apply_pack4_tpl<0, false, true,  false, false, true>(gen_bd4[(size_t)tid], inv_dt, Tp, Tpp, fi, lo, hi);
            } else {
                apply_pack4_tpl<1, true,  false, false, false, false>(aff_in4[(size_t)tid], 0.0, Tp, nullptr, fi, lo, hi);
                apply_pack4_tpl<1, false, false, false, false, false>(aff_bd4[(size_t)tid], 0.0, Tp, nullptr, fi, lo, hi);
                apply_pack4_tpl<2, true,  false, false, false, false>(iso_in4[(size_t)tid], 0.0, Tp, nullptr, fi, lo, hi);
                apply_pack4_tpl<2, false, false, false, false, false>(iso_bd4[(size_t)tid], 0.0, Tp, nullptr, fi, lo, hi);
                apply_pack4_tpl<0, true,  false, false, false, false>(gen_in4[(size_t)tid], 0.0, Tp, nullptr, fi, lo, hi);
                apply_pack4_tpl<0, false, false, false, false, false>(gen_bd4[(size_t)tid], 0.0, Tp, nullptr, fi, lo, hi);
            }
        } else {
            if (inv_dt > 0.0) {
                apply_pack4_tpl<1, true,  true,  false, false, true>(aff_in4[(size_t)tid], inv_dt, Tp, Tpp, fi, lo, hi);
                apply_pack4_tpl<1, false, true,  false, false, true>(aff_bd4[(size_t)tid], inv_dt, Tp, Tpp, fi, lo, hi);
                if (tpg_valid) {
                    eval_res_iso4_tpl<true,  true, false>(iso_in4[(size_t)tid], inv_dt, Tp, Tpp, fi, lo, hi);
                    eval_res_iso4_tpl<false, true, false>(iso_bd4[(size_t)tid], inv_dt, Tp, Tpp, fi, lo, hi);
                } else {
                    eval_res_iso4_tpl<true,  true, true>(iso_in4[(size_t)tid], inv_dt, Tp, Tpp, fi, lo, hi);
                    eval_res_iso4_tpl<false, true, true>(iso_bd4[(size_t)tid], inv_dt, Tp, Tpp, fi, lo, hi);
                }
            } else {
                apply_pack4_tpl<1, true,  false, false, false, false>(aff_in4[(size_t)tid], 0.0, Tp, nullptr, fi, lo, hi);
                apply_pack4_tpl<1, false, false, false, false, false>(aff_bd4[(size_t)tid], 0.0, Tp, nullptr, fi, lo, hi);
                eval_res_iso4_tpl<true,  false, false>(iso_in4[(size_t)tid], 0.0, Tp, nullptr, fi, lo, hi);
                eval_res_iso4_tpl<false, false, false>(iso_bd4[(size_t)tid], 0.0, Tp, nullptr, fi, lo, hi);
            }
            auto do_nl_gen = [&](const Pack4 &pk, bool interior) {
                for (int e : pk.elems) {
                    if (e < 0) continue;
                    const int *c = &m.tets[10 * (size_t)e];
                    double Te[10], Tpe[10], fe[10];
                    for (int a = 0; a < 10; a++) Te[a] = Tp[c[a]];
                    double Tg[4], gr[12], Tpg[4];
                    th_tet10_eval_gp_vals(Te, Tg, gr);
                    if (inv_dt > 0.0) {
                        for (int a = 0; a < 10; a++) Tpe[a] = Tpp[c[a]];
                        th_tet10_eval_gp_T(Tpe, Tpg);
                    }
                    const auto &mp = elem_mat(m, e);
                    const double *ji = ji_of(e);
                    const double *wd = &m.wdet[4 * (size_t)e];
                    double q[12], cap_v[4];
                    for (int g = 0; g < 4; g++) {
                        double kv[3], dk[3], M[6];
                        mp.eval_k(Tg[g], kv, dk);
                        th_tet10_gp_metric(ji + ji_step(e) * g, wd[g], kv, M);
                        const double gr0 = gr[3 * g + 0], gr1 = gr[3 * g + 1], gr2 = gr[3 * g + 2];
                        q[3 * g + 0] = M[0] * gr0 + M[1] * gr1 + M[2] * gr2;
                        q[3 * g + 1] = M[1] * gr0 + M[3] * gr1 + M[4] * gr2;
                        q[3 * g + 2] = M[2] * gr0 + M[4] * gr1 + M[5] * gr2;
                        if (inv_dt > 0.0) {
                            double cp = 0.0, dcp = 0.0;
                            mp.eval_cp(Tg[g], cp, dcp);
                            cap_v[g] = wd[g] * mp.density * cp * inv_dt * (Tg[g] - Tpg[g]);
                        }
                    }
                    th_tet10_push_gp_vals(q, cap_v, inv_dt > 0.0, fe);
                    if (interior) {
                        for (int a = 0; a < 10; a++) fi[c[a]] += fe[a];
                    } else {
                        for (int a = 0; a < 10; a++) if ((unsigned)(c[a] - lo) < ulen) fi[c[a]] += fe[a];
                    }
                }
            };
            if (gen_in4[(size_t)tid].nb > 0) do_nl_gen(gen_in4[(size_t)tid], true);
            if (gen_bd4[(size_t)tid].nb > 0) do_nl_gen(gen_bd4[(size_t)tid], false);
        }

        // Partitioned *FILM
        for (int idx : film_thr[(size_t)tid]) {
            const auto &pf = films[(size_t)idx];
            const double h = (pf.film_amp < 0) ? pf.h0 : (pf.h0 * eval_amp(m, pf.film_amp, t_step, ts->t0));
            const bool dyn_sink = (pf.amp >= 0 || pf.film_amp >= 0);
            const double ht_sink = dyn_sink ? (h * pf.t_sink0 * eval_amp(m, pf.amp, t_step, ts->t0)) : 0.0;
            double Tf[6];
            for (int a = 0; a < 6; a++) Tf[a] = Tp[pf.nd[a]];
            for (int a = 0; a < 6; a++) {
                const int nd = pf.nd[a];
                if ((unsigned)(nd - lo) >= ulen) continue;
                double s = 0.0;
                for (int b = 0; b < 6; b++) s += pf.M6[6 * a + b] * Tf[b];
                fi[nd] += h * s;
                if (dyn_sink) fe_p[nd] += ht_sink * pf.wN[a];
            }
        }

        // Partitioned *RADIATE
        for (int idx : rad_thr[(size_t)tid]) {
            const auto &pr = rads[(size_t)idx];
            const double eps = (pr.rad_amp < 0) ? pr.eps0 : (pr.eps0 * eval_amp(m, pr.rad_amp, t_step, ts->t0));
            const bool dyn_abs = (pr.amp >= 0 || pr.rad_amp >= 0);
            const double cr = sigma * eps;
            double th_s4 = 0.0;
            if (dyn_abs) {
                const double t_sink = pr.t_sink0 * eval_amp(m, pr.amp, t_step, ts->t0);
                const double th_s = t_sink - t_abs;
                th_s4 = th_s * th_s * th_s * th_s;
            }
            double Tf[6];
            for (int a = 0; a < 6; a++) Tf[a] = Tp[pr.nd[a]];
            for (int p = 0; p < 3; p++) {
                const double *Np = Ntri + 6 * p;
                double Tgp = 0.0;
                for (int a = 0; a < 6; a++) Tgp += Np[a] * Tf[a];
                const double th = Tgp - t_abs;
                const double th4 = th * th * th * th;
                const double q_emit = pr.w3[p] * cr * th4;
                const double q_abs  = dyn_abs ? (pr.w3[p] * cr * th_s4) : 0.0;
                for (int a = 0; a < 6; a++) {
                    const int nd = pr.nd[a];
                    if ((unsigned)(nd - lo) < ulen) {
                        fi[nd] += q_emit * Np[a];
                        if (dyn_abs) fe_p[nd] += q_abs * Np[a];
                    }
                }
            }
        }

        // Partitioned *TIE (Augmented Lagrangian)
        for (int idx : tie_thr[(size_t)tid]) {
            const auto &tt = ties[(size_t)idx];
            double Tm = 0.0;
            for (int a = 0; a < 6; a++) if (tt.w[a] != 0.0) Tm += tt.w[a] * Tp[tt.master[a]];
            const double f = tie_lam[(size_t)idx] + tt.kappa * (Tp[tt.slave] - Tm);
            if ((unsigned)(tt.slave - lo) < ulen) fi[tt.slave] += f;
            for (int a = 0; a < 6; a++) {
                if (tt.w[a] != 0.0 && (unsigned)(tt.master[a] - lo) < ulen) fi[tt.master[a]] -= tt.w[a] * f;
            }
        }

        // Partitioned *GAP CONDUCTANCE
        for (int idx : gap_thr[(size_t)tid]) {
            const auto &gp = gaps[(size_t)idx];
            double Ts = 0.0, Tm = 0.0;
            for (int a = 0; a < gp.ns; a++) Ts += gp.Ns[a] * Tp[gp.s_nd[a]];
            for (int b = 0; b < 6; b++) Tm += gp.Nm[b] * Tp[gp.m_nd[b]];
            double h = 0.0, dh = 0.0;
            gap_curves[(size_t)gp.curve_idx].eval(0.5 * (Ts + Tm), h, dh);
            const double q = gp.w0 * h * (Ts - Tm);
            for (int a = 0; a < gp.ns; a++) if ((unsigned)(gp.s_nd[a] - lo) < ulen) fi[gp.s_nd[a]] += q * gp.Ns[a];
            for (int b = 0; b < 6; b++) if ((unsigned)(gp.m_nd[b] - lo) < ulen) fi[gp.m_nd[b]] -= q * gp.Nm[b];
        }

        // Fused free-DOF residual & reference norm when no dynamic fluxes remain
        if (fuse_res) {
            residual_norms(lo, hi, skip_fext_copy ? fc_p : fe_p, fi, fx, rp_out, red_acc[tid].v);
        }
    };

    if (nt > 1) {
        if (fsspin::threads() >= nt) fsspin::pfor(nt, elem_worker);
        else {
#pragma omp parallel num_threads(nt)
            elem_worker(omp_get_thread_num());
        }
    } else {
        elem_worker(0);
    }

    if (!lin_solid && inv_dt > 0.0 && tpp_epoch > 0 && !tpg_valid) {
        cached_tpg_epoch = tpp_epoch;
        cached_tpg_ptr = Tpp;
    }

    double norms[4] = {0.0, 0.0, 0.0, 0.0};
    if (fuse_res) {
        for (int t = 0; t < nt; t++) {
            norms[0] += red_acc[t].v[0];
            norms[1] += red_acc[t].v[1];
            norms[2] += red_acc[t].v[2];
            norms[3] += red_acc[t].v[3];
        }
    } else {
        for (const auto &cf : dyn_cflux) {
            fe_p[(size_t)cf.node] += cf.q * eval_amp(m, cf.amp, t_step, ts->t0);
        }
        for (const auto &bf : dyn_body_flux) {
            const double q = bf.q0 * eval_amp(m, bf.amp, t_step, ts->t0);
            const int *c = &m.tets[10 * (size_t)bf.elem];
            for (int a = 0; a < 10; a++) fe_p[(size_t)c[a]] += q * bf.wN[a];
        }
        for (const auto &sf : dyn_surf_flux) {
            const double q = sf.q0 * eval_amp(m, sf.amp, t_step, ts->t0);
            for (int a = 0; a < 6; a++) fe_p[(size_t)sf.nd[a]] += q * sf.wN[a];
        }
        auto res_red = [&](std::ptrdiff_t lo, std::ptrdiff_t hi, double *o) {
            residual_norms(lo, hi, fe_p, fi, fx, rp_out, o);
        };
        if (nt > 1 && fsspin::threads() >= 2 && N >= 4096) fsspin::preduce_sum_k<4>(N, norms, res_red);
        else res_red(0, N, norms);
    }
    f_ref_out = std::max({std::sqrt(norms[0]), std::sqrt(norms[2]), std::sqrt(norms[1]), 1e-30});
    if (res_norm_out) *res_norm_out = std::sqrt(norms[3]);
    t_residual += th_now() - t0_clk;
}

// Fast O(N) diagonal refresh when reusing K & unscaled M packs across a dt change!
void ThermalProblem::finalize_diag_from_KM(bool has_cap)
{
    ver.diag++;
    sym_diag.resize((size_t)N);
    dinv.resize((size_t)N);
    dinvf.resize((size_t)N);
    double *dp = sym_diag.data();
    const double *dpK = sym_diag_K.data();
    const double *dpM = has_cap ? sym_diag_M.data() : nullptr;
    const char *fx = ts->fixed.data();
    const double idt = has_cap ? cur_inv_dt : 0.0;

    double acc[2] = {0.0, 0.0};
    auto comb_fn = [=](std::ptrdiff_t lo, std::ptrdiff_t hi, double *o) {
        double ds = 0.0;
        double nf = 0.0;
        if (has_cap) {
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                const double d = dpK[i] + idt * dpM[i];
                dp[i] = d;
                if (!fx[i]) { ds += d; nf += 1.0; }
            }
        } else {
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                const double d = dpK[i];
                dp[i] = d;
                if (!fx[i]) { ds += d; nf += 1.0; }
            }
        }
        o[0] = ds; o[1] = nf;
    };
    if (nt > 1 && fsspin::threads() >= 2 && N >= 4096) fsspin::preduce_sum_k<2>(N, acc, comb_fn);
    else comb_fn(0, N, acc);

    const double dsum = acc[0];
    const double nfree = acc[1];
    mass_diag_ratio = (has_cap && dsum > 0.0) ? ((idt * sym_msum_base) / dsum) : 0.0;
    mean_diag = (nfree > 0.0 && dsum > 0.0) ? (dsum / nfree) : 1.0;
    double *dip = dinv.data();
    float *difp = dinvf.data();
    const double md = mean_diag;
    const double dmin = 1e-30 * md;
    auto fin_diag = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++) {
            if (fx[i]) {
                dp[i] = md;
                dip[i] = 0.0;
                difp[i] = 0.0f;
            } else {
                const double d = (dp[i] > dmin) ? dp[i] : dmin;
                dp[i] = d;
                const double inv = 1.0 / d;
                dip[i] = inv;
                difp[i] = (float)inv;
            }
        }
    };
    if (nt > 1 && fsspin::threads() >= 2 && N >= 4096) fsspin::prange(N, fin_diag);
    else fin_diag(0, N);
}

void ThermalProblem::refresh_dt_diag(const Vec &T, const Vec &T_prev_eff, double t_step, double dt)
{
    const double t0_clk = th_now();
    const double new_inv_dt = (!step_steady && dt > 0.0) ? (1.0 / dt) : 0.0;
    cur_t_step = t_step;
    cur_inv_dt = new_inv_dt;
    last_Tp = T.data();
    last_Tpp = T_prev_eff.data();
    const bool has_cap = (new_inv_dt > 0.0);
    if (std::fabs(cached_tangent_inv_dt - new_inv_dt) > 1e-13 * std::max(1.0, new_inv_dt)) {
        finalize_diag_from_KM(has_cap);
        cached_tangent_inv_dt = new_inv_dt;
    }
    t_tangent += th_now() - t0_clk;
}

// Update packed tangent state (film h, rad ht3, gap wh/dh), dynamic SIMD packs (FP64 + FP32), and symmetric diagonal.
void ThermalProblem::update_tangent(const Vec &T, const Vec &T_prev_eff, double t_step, double dt, bool need_S)
{
    const double t0_clk = th_now();
    const double new_inv_dt = (!step_steady && dt > 0.0) ? (1.0 / dt) : 0.0;
    cur_t_step = t_step;
    cur_inv_dt = new_inv_dt;
    last_Tp = T.data();
    last_Tpp = T_prev_eff.data();
    if (step_linear && !step_has_film_amp && cached_tangent_step == cur_step) {
        tangent_has_S = true;
        if (std::fabs(cached_tangent_inv_dt - new_inv_dt) > 1e-13 * std::max(1.0, new_inv_dt) &&
            sym_diag_has_M == (new_inv_dt > 0.0)) {
            finalize_diag_from_KM(new_inv_dt > 0.0);
            cached_tangent_inv_dt = new_inv_dt;
        }
        if (std::fabs(cached_tangent_inv_dt - new_inv_dt) <= 1e-13 * std::max(1.0, new_inv_dt)) {
            t_tangent += th_now() - t0_clk;
            return;
        }
    }
    const double *Tp = T.data();
    const double *Tpp = T_prev_eff.data();
    const bool lin_solid = has_linear_M4 && (cur_inv_dt == 0.0 || has_linear_C4);
    const bool tpg_valid = (!lin_solid && cur_inv_dt > 0.0 && tpp_epoch > 0 &&
                            cached_tpg_epoch == tpp_epoch && cached_tpg_ptr == Tpp);
    tangent_has_S = need_S || !any_temp_cond;
    ver.tangent++;

    // 1. Update *FILM h(t)
    for (size_t i = 0; i < films.size(); i++) {
        const double h = films[i].h0 * eval_amp(m, films[i].film_amp, t_step, ts->t0);
        cur_film_h[i] = h;
        cur_film_hf[i] = (float)std::max(0.0, h);
    }

    // 2. Update *RADIATE ht3
    if (!rads.empty()) {
        const double sigma = m.stefan_boltzmann;
        const double t_abs = m.abs_zero;
        for (auto &pr : rads) {
            const double eps = (pr.rad_amp < 0) ? pr.eps0 : (pr.eps0 * eval_amp(m, pr.rad_amp, t_step, ts->t0));
            const double c4 = 4.0 * sigma * eps;
            double Tf[6];
            for (int a = 0; a < 6; a++) Tf[a] = Tp[pr.nd[a]];
            for (int p = 0; p < 3; p++) {
                const double *Np = Ntri + 6 * p;
                double Tgp = 0.0;
                for (int a = 0; a < 6; a++) Tgp += Np[a] * Tf[a];
                const double th = Tgp - t_abs;
                const double ht = pr.w3[p] * c4 * (th * th * th);
                pr.ht3[p] = ht;
                pr.ht3f[p] = (float)std::max(0.0, ht);
            }
        }
    }

    // 3. Update *GAP CONDUCTANCE tangent weights
    for (auto &gp : gaps) {
        double Ts = 0.0, Tm = 0.0;
        for (int a = 0; a < gp.ns; a++) Ts += gp.Ns[a] * Tp[gp.s_nd[a]];
        for (int b = 0; b < 6; b++) Tm += gp.Nm[b] * Tp[gp.m_nd[b]];
        double h = 0.0, dh = 0.0;
        gap_curves[(size_t)gp.curve_idx].eval(0.5 * (Ts + Tm), h, dh);
        gp.wh = gp.w0 * h;
        gp.whf = (float)std::max(0.0, gp.wh);
        gp.w_half_hp_dT = gp.w0 * 0.5 * dh * (Ts - Tm);
        gp.w_half_hp_dTf = (float)gp.w_half_hp_dT;
    }

    // 4. Single fused per-thread pass: update ISO_AFF/GEN SIMD packs (unscaled by 1/dt) & assemble split K/M diagonals!
    const bool has_cap = (cur_inv_dt > 0.0);
    sym_diag_K.resize((size_t)N);
    if (has_cap) sym_diag_M.resize((size_t)N);
    sym_diag_has_M = has_cap;
    double *dpK = sym_diag_K.data();
    double *dpM = has_cap ? sym_diag_M.data() : nullptr;
    fsspin::RedSlot diag_acc[64] = {};

    auto diag_worker = [&](int tid) {
        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
        const unsigned ulen = (unsigned)(hi - lo);
        std::memset(dpK + lo, 0, (size_t)(hi - lo) * sizeof(double));
        if (has_cap) std::memset(dpM + lo, 0, (size_t)(hi - lo) * sizeof(double));
        double msum_loc = 0.0;
        double *mptr = has_cap ? &msum_loc : nullptr;

        if (has_cap) {
            accum_diag_aff4_tpl<true,  true>(aff_in4[(size_t)tid], dpK, dpM, lo, hi, mptr);
            accum_diag_aff4_tpl<false, true>(aff_bd4[(size_t)tid], dpK, dpM, lo, hi, mptr);
        } else {
            accum_diag_aff4_tpl<true,  false>(aff_in4[(size_t)tid], dpK, nullptr, lo, hi);
            accum_diag_aff4_tpl<false, false>(aff_bd4[(size_t)tid], dpK, nullptr, lo, hi);
        }

        if (lin_solid) {
            if (iso_in4[(size_t)tid].nb > 0)
                update_iso_tan_diag_tpl<true,  false, false, false, false>(iso_in4[(size_t)tid], iso_in8[(size_t)tid], Tp, Tpp, dpK, nullptr, lo, hi);
            if (iso_bd4[(size_t)tid].nb > 0)
                update_iso_tan_diag_tpl<false, false, false, false, false>(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid], Tp, Tpp, dpK, nullptr, lo, hi);
            auto do_lin_gen = [&](const Pack4 &pk, bool interior) {
                for (int b = 0; b < pk.nb; b++) {
                    for (int l = 0; l < 4; l++) {
                        const int e = pk.elems[(size_t)(4 * b + l)];
                        if (e < 0) continue;
                        const int *c = &m.tets[10 * (size_t)e];
                        double Cpos[4] = {0.0, 0.0, 0.0, 0.0};
                        if (has_cap && has_linear_C4) {
                            const bool own_m = interior || ((unsigned)(c[0] - lo) < ulen);
                            for (int g = 0; g < 4; g++) {
                                Cpos[g] = std::max(0.0, C4_base[4 * (size_t)e + (size_t)g]);
                                if (own_m) msum_loc += 0.3716718427029188 * Cpos[g];
                            }
                        }
                        double Me[24], de[10], zeroC[4] = {0.0, 0.0, 0.0, 0.0};
                        for (int k = 0; k < 24; k++) Me[k] = pk.M[96 * (size_t)b + 4 * k + l];
                        th_tet10_diag_fast(diag_tbl, Me, zeroC, de);
                        if (interior) {
                            for (int a = 0; a < 10; a++) dpK[c[a]] += de[a];
                        } else {
                            for (int a = 0; a < 10; a++) if ((unsigned)(c[a] - lo) < ulen) dpK[c[a]] += de[a];
                        }
                        if (has_cap && has_linear_C4) {
                            double dc[10];
                            th_tet10_diag_cap_vec<double, double>(Cpos, dc);
                            if (interior) {
                                for (int a = 0; a < 10; a++) dpM[c[a]] += dc[a];
                            } else {
                                for (int a = 0; a < 10; a++) if ((unsigned)(c[a] - lo) < ulen) dpM[c[a]] += dc[a];
                            }
                        }
                    }
                }
            };
            if (gen_in4[(size_t)tid].nb > 0) do_lin_gen(gen_in4[(size_t)tid], true);
            if (gen_bd4[(size_t)tid].nb > 0) do_lin_gen(gen_bd4[(size_t)tid], false);
        } else {
            if (any_temp_cond) {
                if (has_cap) {
                    if (need_S) {
                        if (tpg_valid) {
                            update_iso_tan_diag_tpl<true,  true, true, true, false>(iso_in4[(size_t)tid], iso_in8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                            update_iso_tan_diag_tpl<false, true, true, true, false>(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                        } else {
                            update_iso_tan_diag_tpl<true,  true, true, true, true>(iso_in4[(size_t)tid], iso_in8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                            update_iso_tan_diag_tpl<false, true, true, true, true>(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                        }
                    } else {
                        if (tpg_valid) {
                            update_iso_tan_diag_tpl<true,  true, true, false, false>(iso_in4[(size_t)tid], iso_in8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                            update_iso_tan_diag_tpl<false, true, true, false, false>(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                        } else {
                            update_iso_tan_diag_tpl<true,  true, true, false, true>(iso_in4[(size_t)tid], iso_in8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                            update_iso_tan_diag_tpl<false, true, true, false, true>(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                        }
                    }
                } else {
                    if (need_S) {
                        update_iso_tan_diag_tpl<true,  true, false, true, false>(iso_in4[(size_t)tid], iso_in8[(size_t)tid], Tp, Tpp, dpK, nullptr, lo, hi);
                        update_iso_tan_diag_tpl<false, true, false, true, false>(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid], Tp, Tpp, dpK, nullptr, lo, hi);
                    } else {
                        update_iso_tan_diag_tpl<true,  true, false, false, false>(iso_in4[(size_t)tid], iso_in8[(size_t)tid], Tp, Tpp, dpK, nullptr, lo, hi);
                        update_iso_tan_diag_tpl<false, true, false, false, false>(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid], Tp, Tpp, dpK, nullptr, lo, hi);
                    }
                }
            } else {
                if (has_cap) {
                    if (tpg_valid) {
                        update_iso_tan_diag_tpl<true,  false, true, false, false>(iso_in4[(size_t)tid], iso_in8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                        update_iso_tan_diag_tpl<false, false, true, false, false>(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                    } else {
                        update_iso_tan_diag_tpl<true,  false, true, false, true>(iso_in4[(size_t)tid], iso_in8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                        update_iso_tan_diag_tpl<false, false, true, false, true>(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid], Tp, Tpp, dpK, dpM, lo, hi, mptr);
                    }
                } else {
                    update_iso_tan_diag_tpl<true,  false, false, false, false>(iso_in4[(size_t)tid], iso_in8[(size_t)tid], Tp, Tpp, dpK, nullptr, lo, hi);
                    update_iso_tan_diag_tpl<false, false, false, false, false>(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid], Tp, Tpp, dpK, nullptr, lo, hi);
                }
            }
            if (gen_in4[(size_t)tid].nb > 0)
                update_gen_tan_diag_tpl<true>(gen_in4[(size_t)tid], gen_in8[(size_t)tid], has_cap, Tp, Tpp, dpK, dpM, lo, hi, mptr);
            if (gen_bd4[(size_t)tid].nb > 0)
                update_gen_tan_diag_tpl<false>(gen_bd4[(size_t)tid], gen_bd8[(size_t)tid], has_cap, Tp, Tpp, dpK, dpM, lo, hi, mptr);
        }

        for (int idx : film_thr[(size_t)tid]) {
            const double h = std::max(0.0, cur_film_h[(size_t)idx]);
            if (h == 0.0) continue;
            const auto &pf = films[(size_t)idx];
            for (int a = 0; a < 6; a++) {
                if ((unsigned)(pf.nd[a] - lo) < ulen) dpK[pf.nd[a]] += h * pf.M6[6 * a + a];
            }
        }
        for (int idx : rad_thr[(size_t)tid]) {
            const auto &pr = rads[(size_t)idx];
            for (int p = 0; p < 3; p++) {
                const double ht = std::max(0.0, pr.ht3[p]);
                if (ht == 0.0) continue;
                const double *Np = Ntri + 6 * p;
                for (int a = 0; a < 6; a++) {
                    if ((unsigned)(pr.nd[a] - lo) < ulen) dpK[pr.nd[a]] += ht * Np[a] * Np[a];
                }
            }
        }
        for (int idx : tie_thr[(size_t)tid]) {
            const auto &tt = ties[(size_t)idx];
            if ((unsigned)(tt.slave - lo) < ulen) dpK[tt.slave] += tt.kappa;
            for (int a = 0; a < 6; a++) {
                if ((unsigned)(tt.master[a] - lo) < ulen) dpK[tt.master[a]] += tt.kappa * tt.w[a] * tt.w[a];
            }
        }
        for (int idx : gap_thr[(size_t)tid]) {
            const auto &gp = gaps[(size_t)idx];
            const double wh = std::max(0.0, gp.wh);
            if (wh == 0.0) continue;
            for (int a = 0; a < gp.ns; a++) if ((unsigned)(gp.s_nd[a] - lo) < ulen) dpK[gp.s_nd[a]] += wh * gp.Ns[a] * gp.Ns[a];
            for (int b = 0; b < 6; b++) if ((unsigned)(gp.m_nd[b] - lo) < ulen) dpK[gp.m_nd[b]] += wh * gp.Nm[b] * gp.Nm[b];
        }

        diag_acc[tid].v[0] = msum_loc;
    };
    if (nt > 1) {
        if (fsspin::threads() >= nt) fsspin::pfor(nt, diag_worker);
        else {
#pragma omp parallel num_threads(nt)
            diag_worker(omp_get_thread_num());
        }
    } else {
        diag_worker(0);
    }

    double msum_base = 0.0;
    for (int t = 0; t < nt; t++) msum_base += diag_acc[t].v[0];
    sym_msum_base = msum_base;
    finalize_diag_from_KM(has_cap);

    cached_tangent_step = cur_step;
    cached_tangent_inv_dt = cur_inv_dt;
    t_tangent += th_now() - t0_clk;
}

// Apply tangent operator y = J * x (symmetric_only=true drops nonsymmetric k'(T)/dh_gap(T) terms & clamps C>=0, ht3>=0 for SPD preconditioner).
void ThermalProblem::apply_tangent_impl(const Vec &x, Vec &y, bool symmetric_only) const
{
    y.resize((size_t)N);
    const double *xp = x.data();
    double *yp = y.data();
    const bool use_S4 = (!symmetric_only && any_temp_cond);
    const bool has_cap = (cur_inv_dt > 0.0);
    const double cscale = cur_inv_dt;
    const bool clamp_gen_c = symmetric_only && gen_dynamic;

    // Zero-copy fast path when x is already 0 on all fixed DOFs (99.9% of calls)
    bool any_fixed_nz = false;
    for (int i : fixed_nodes) {
        if (xp[i] != 0.0) { any_fixed_nz = true; break; }
    }
    const double *xm = xp;
    if (any_fixed_nz) {
        x_mask.resize((size_t)N);
        std::memcpy(x_mask.data(), xp, (size_t)N * sizeof(double));
        for (int i : fixed_nodes) x_mask[(size_t)i] = 0.0;
        xm = x_mask.data();
    }

    auto worker = [&](int tid) {
        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
        const unsigned ulen = (unsigned)(hi - lo);
        std::memset(yp + lo, 0, (size_t)(hi - lo) * sizeof(double));

        if (has_cap) {
            apply_pack4_tpl<1, true,  true, false, false, false>(aff_in4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
            apply_pack4_tpl<1, false, true, false, false, false>(aff_bd4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
            if (use_S4) {
                apply_pack4_tpl<2, true,  true, true,  false, false>(iso_in4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<2, false, true, true,  false, false>(iso_bd4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<0, true,  true, true,  false, false>(gen_in4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<0, false, true, true,  false, false>(gen_bd4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
            } else if (clamp_gen_c) {
                apply_pack4_tpl<2, true,  true, false, true,  false>(iso_in4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<2, false, true, false, true,  false>(iso_bd4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<0, true,  true, false, true,  false>(gen_in4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<0, false, true, false, true,  false>(gen_bd4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
            } else {
                apply_pack4_tpl<2, true,  true, false, false, false>(iso_in4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<2, false, true, false, false, false>(iso_bd4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<0, true,  true, false, false, false>(gen_in4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<0, false, true, false, false, false>(gen_bd4[(size_t)tid], cscale, xm, nullptr, yp, lo, hi);
            }
        } else {
            apply_pack4_tpl<1, true,  false, false, false, false>(aff_in4[(size_t)tid], 0.0, xm, nullptr, yp, lo, hi);
            apply_pack4_tpl<1, false, false, false, false, false>(aff_bd4[(size_t)tid], 0.0, xm, nullptr, yp, lo, hi);
            if (use_S4) {
                apply_pack4_tpl<2, true,  false, true,  false, false>(iso_in4[(size_t)tid], 0.0, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<2, false, false, true,  false, false>(iso_bd4[(size_t)tid], 0.0, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<0, true,  false, true,  false, false>(gen_in4[(size_t)tid], 0.0, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<0, false, false, true,  false, false>(gen_bd4[(size_t)tid], 0.0, xm, nullptr, yp, lo, hi);
            } else {
                apply_pack4_tpl<2, true,  false, false, false, false>(iso_in4[(size_t)tid], 0.0, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<2, false, false, false, false, false>(iso_bd4[(size_t)tid], 0.0, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<0, true,  false, false, false, false>(gen_in4[(size_t)tid], 0.0, xm, nullptr, yp, lo, hi);
                apply_pack4_tpl<0, false, false, false, false, false>(gen_bd4[(size_t)tid], 0.0, xm, nullptr, yp, lo, hi);
            }
        }

        // Partitioned *FILM
        for (int idx : film_thr[(size_t)tid]) {
            const double h = symmetric_only ? std::max(0.0, cur_film_h[(size_t)idx]) : cur_film_h[(size_t)idx];
            if (h == 0.0) continue;
            const auto &pf = films[(size_t)idx];
            double xf[6];
            for (int a = 0; a < 6; a++) xf[a] = xm[pf.nd[a]];
            for (int a = 0; a < 6; a++) {
                const int nd = pf.nd[a];
                if ((unsigned)(nd - lo) >= ulen) continue;
                double s = 0.0;
                for (int b = 0; b < 6; b++) s += pf.M6[6 * a + b] * xf[b];
                yp[nd] += h * s;
            }
        }

        // Partitioned *RADIATE
        for (int idx : rad_thr[(size_t)tid]) {
            const auto &pr = rads[(size_t)idx];
            double xf[6];
            for (int a = 0; a < 6; a++) xf[a] = xm[pr.nd[a]];
            for (int p = 0; p < 3; p++) {
                const double ht = symmetric_only ? std::max(0.0, pr.ht3[p]) : pr.ht3[p];
                if (ht == 0.0) continue;
                const double *Np = Ntri + 6 * p;
                double xgp = 0.0;
                for (int a = 0; a < 6; a++) xgp += Np[a] * xf[a];
                const double q = ht * xgp;
                for (int a = 0; a < 6; a++) if ((unsigned)(pr.nd[a] - lo) < ulen) yp[pr.nd[a]] += q * Np[a];
            }
        }

        // Partitioned *TIE
        for (int idx : tie_thr[(size_t)tid]) {
            const auto &tt = ties[(size_t)idx];
            double xm_v = 0.0;
            for (int a = 0; a < 6; a++) if (tt.w[a] != 0.0) xm_v += tt.w[a] * xm[tt.master[a]];
            const double df = tt.kappa * (xm[tt.slave] - xm_v);
            if ((unsigned)(tt.slave - lo) < ulen) yp[tt.slave] += df;
            for (int a = 0; a < 6; a++) {
                if (tt.w[a] != 0.0 && (unsigned)(tt.master[a] - lo) < ulen) yp[tt.master[a]] -= tt.w[a] * df;
            }
        }

        // Partitioned *GAP CONDUCTANCE
        for (int idx : gap_thr[(size_t)tid]) {
            const auto &gp = gaps[(size_t)idx];
            double xs = 0.0, xm_v = 0.0;
            for (int a = 0; a < gp.ns; a++) xs += gp.Ns[a] * xm[gp.s_nd[a]];
            for (int b = 0; b < 6; b++) xm_v += gp.Nm[b] * xm[gp.m_nd[b]];
            double dq = (symmetric_only ? std::max(0.0, gp.wh) : gp.wh) * (xs - xm_v);
            if (!symmetric_only && gp.w_half_hp_dT != 0.0) dq += gp.w_half_hp_dT * (xs + xm_v);
            for (int a = 0; a < gp.ns; a++) if ((unsigned)(gp.s_nd[a] - lo) < ulen) yp[gp.s_nd[a]] += dq * gp.Ns[a];
            for (int b = 0; b < 6; b++) if ((unsigned)(gp.m_nd[b] - lo) < ulen) yp[gp.m_nd[b]] -= dq * gp.Nm[b];
        }

        // Identity scaling on fixed DOFs inside this slab
        for (int i : fixed_thr[(size_t)tid]) yp[i] = mean_diag * xp[i];
    };

    if (nt > 1) {
        if (fsspin::threads() >= nt) fsspin::pfor(nt, worker);
        else {
#pragma omp parallel num_threads(nt)
            worker(omp_get_thread_num());
        }
    } else {
        worker(0);
    }
}

// Fast slab-partitioned nodal HFL recovery using SIMD Pack4 factored GP gradients + 3x3 J^-T
void ThermalProblem::compute_nodal_hfl_fast(const Vec &T_nodes, Vec &hfl_nodes) const
{
    hfl_nodes.resize(3 * (size_t)N);
    if ((int)hfl_cnt.size() < N) hfl_cnt.resize((size_t)N);
    const double * __restrict__ Tp = T_nodes.data();
    double * __restrict__ hp = hfl_nodes.data();
    int * __restrict__ cnt_all = hfl_cnt.data();
    constexpr double INV_AB = 1.0 / (FS_TH_GA - FS_TH_GB);
    const bool single_mat = m.single_material;
    const double sm_mk0 = single_mat ? -mat_fast[0].k0[0] : 0.0;
    const double sm_mk1 = single_mat ? -mat_fast[0].k0[1] : 0.0;
    const double sm_mk2 = single_mat ? -mat_fast[0].k0[2] : 0.0;

    auto slab_w = [&](int tid) {
        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
        const int len = hi - lo;
        const unsigned ulen = (unsigned)len;
        if (len <= 0) return;
        std::memset(hp + 3 * (size_t)lo, 0, 3 * (size_t)len * sizeof(double));
        std::memset(cnt_all + lo, 0, (size_t)len * sizeof(int));

        auto accum_aff4 = [&](const Pack4 &pk, bool interior) {
            const int nb = pk.nb;
            if (nb == 0) return;
            const int * __restrict__ ndp = pk.nd.data();
            const int * __restrict__ elp = pk.elems.data();
            const int * __restrict__ emat = single_mat ? nullptr : m.elem_mat.data();
            for (int b = 0; b < nb; b++) {
                const int * __restrict__ nd = ndp + 40 * (size_t)b;
                const int e0 = elp[4 * b + 0], e1 = elp[4 * b + 1];
                const int e2 = elp[4 * b + 2], e3 = elp[4 * b + 3];
                const bool all_valid = (e3 >= 0);
#if defined(FS_TH_HAVE_SIMD)
                if (all_valid) {
                    fs_th_v4 Te[10], Tg[4], gr[12];
                    th_gather10_v4(Tp, nd, Te);
                    th_tet10_eval_gp_vals_vec<fs_th_v4, double>(Te, Tg, gr);
                    const double *ji0 = ji_of(e0);
                    const double *ji1 = ji_of(e1);
                    const double *ji2 = ji_of(e2);
                    const double *ji3 = ji_of(e3);
                    fs_th_v4 mk0, mk1, mk2;
                    if (single_mat) {
                        mk0 = fs_th_v4{sm_mk0, sm_mk0, sm_mk0, sm_mk0};
                        mk1 = fs_th_v4{sm_mk1, sm_mk1, sm_mk1, sm_mk1};
                        mk2 = fs_th_v4{sm_mk2, sm_mk2, sm_mk2, sm_mk2};
                    } else {
                        const auto &m0 = mat_fast[(size_t)emat[e0]];
                        const auto &m1 = mat_fast[(size_t)emat[e1]];
                        const auto &m2 = mat_fast[(size_t)emat[e2]];
                        const auto &m3 = mat_fast[(size_t)emat[e3]];
                        mk0 = fs_th_v4{-m0.k0[0], -m1.k0[0], -m2.k0[0], -m3.k0[0]};
                        mk1 = fs_th_v4{-m0.k0[1], -m1.k0[1], -m2.k0[1], -m3.k0[1]};
                        mk2 = fs_th_v4{-m0.k0[2], -m1.k0[2], -m2.k0[2], -m3.k0[2]};
                    }
                    const fs_th_v4 j0{ji0[0], ji1[0], ji2[0], ji3[0]};
                    const fs_th_v4 j1{ji0[1], ji1[1], ji2[1], ji3[1]};
                    const fs_th_v4 j2{ji0[2], ji1[2], ji2[2], ji3[2]};
                    const fs_th_v4 j3{ji0[3], ji1[3], ji2[3], ji3[3]};
                    const fs_th_v4 j4{ji0[4], ji1[4], ji2[4], ji3[4]};
                    const fs_th_v4 j5{ji0[5], ji1[5], ji2[5], ji3[5]};
                    const fs_th_v4 j6{ji0[6], ji1[6], ji2[6], ji3[6]};
                    const fs_th_v4 j7{ji0[7], ji1[7], ji2[7], ji3[7]};
                    const fs_th_v4 j8{ji0[8], ji1[8], ji2[8], ji3[8]};
                    fs_th_v4 qgp[12];
                    for (int g = 0; g < 4; g++) {
                        const fs_th_v4 r0 = gr[3 * g + 0], r1 = gr[3 * g + 1], r2 = gr[3 * g + 2];
                        qgp[3 * g + 0] = mk0 * (r0 * j0 + r1 * j3 + r2 * j6);
                        qgp[3 * g + 1] = mk1 * (r0 * j1 + r1 * j4 + r2 * j7);
                        qgp[3 * g + 2] = mk2 * (r0 * j2 + r1 * j5 + r2 * j8);
                    }
                    fs_th_v4 qn[30];
                    for (int comp = 0; comp < 3; comp++) {
                        const fs_th_v4 sum = (qgp[comp] + qgp[3 + comp]) + (qgp[6 + comp] + qgp[9 + comp]);
                        const fs_th_v4 gbs = FS_TH_GB * sum;
                        for (int a = 0; a < 4; a++)
                            qn[3 * a + comp] = (qgp[3 * a + comp] - gbs) * INV_AB;
                        for (int edge = 0; edge < 6; edge++)
                            qn[3 * (4 + edge) + comp] = 0.5 * (qn[3 * FS_TH_EDGE_I[edge] + comp] + qn[3 * FS_TH_EDGE_J[edge] + comp]);
                    }
                    for (int a = 0; a < 10; a++) {
                        const int *na = nd + 4 * a;
                        alignas(32) double qx[4], qy[4], qz[4];
                        std::memcpy(qx, &qn[3 * a + 0], sizeof(qx));
                        std::memcpy(qy, &qn[3 * a + 1], sizeof(qy));
                        std::memcpy(qz, &qn[3 * a + 2], sizeof(qz));
                        if (interior) {
                            for (int l = 0; l < 4; l++) {
                                const int id = na[l];
                                hp[3 * (size_t)id + 0] += qx[l];
                                hp[3 * (size_t)id + 1] += qy[l];
                                hp[3 * (size_t)id + 2] += qz[l];
                                cnt_all[id]++;
                            }
                        } else {
                            for (int l = 0; l < 4; l++) {
                                const int id = na[l];
                                if ((unsigned)(id - lo) < ulen) {
                                    hp[3 * (size_t)id + 0] += qx[l];
                                    hp[3 * (size_t)id + 1] += qy[l];
                                    hp[3 * (size_t)id + 2] += qz[l];
                                    cnt_all[id]++;
                                }
                            }
                        }
                    }
                    continue;
                }
#endif
                const int es[4] = {e0, e1, e2, e3};
                double Te[10], Tg[4], gr[12], qgp[12], qn[30];
                for (int l = 0; l < 4; l++) {
                    const int e = es[l];
                    if (e < 0) continue;
                    const int *c = &m.tets[10 * (size_t)e];
                    for (int a = 0; a < 10; a++) Te[a] = Tp[c[a]];
                    th_tet10_eval_gp_vals(Te, Tg, gr);
                    const double *ji = ji_of(e);
                    const auto &mf = mat_fast[(size_t)(single_mat ? 0 : emat[e])];
                    const double mk0 = -mf.k0[0], mk1 = -mf.k0[1], mk2 = -mf.k0[2];
                    const double j0 = ji[0], j1 = ji[1], j2 = ji[2];
                    const double j3 = ji[3], j4 = ji[4], j5 = ji[5];
                    const double j6 = ji[6], j7 = ji[7], j8 = ji[8];
                    for (int g = 0; g < 4; g++) {
                        const double r0 = gr[3 * g + 0], r1 = gr[3 * g + 1], r2 = gr[3 * g + 2];
                        qgp[3 * g + 0] = mk0 * (r0 * j0 + r1 * j3 + r2 * j6);
                        qgp[3 * g + 1] = mk1 * (r0 * j1 + r1 * j4 + r2 * j7);
                        qgp[3 * g + 2] = mk2 * (r0 * j2 + r1 * j5 + r2 * j8);
                    }
                    gp_flux_to_nodes(qgp, qn);
                    for (int a = 0; a < 10; a++) {
                        const int id = c[a];
                        if (interior || (unsigned)(id - lo) < ulen) {
                            hp[3 * (size_t)id + 0] += qn[3 * a + 0];
                            hp[3 * (size_t)id + 1] += qn[3 * a + 1];
                            hp[3 * (size_t)id + 2] += qn[3 * a + 2];
                            cnt_all[id]++;
                        }
                    }
                }
            }
        };

        auto accum_pack = [&](const Pack4 &pk, bool interior, bool is_iso_aff) {
            const int n_el = (int)pk.elems.size();
            if (n_el == 0) return;
            double Te[10], Tg[4], gr[12], qgp[12], qn[30];
            for (int idx = 0; idx < n_el; idx++) {
                const int e = pk.elems[(size_t)idx];
                if (e < 0) continue;
                const int *c = &m.tets[10 * (size_t)e];
                for (int a = 0; a < 10; a++) Te[a] = Tp[c[a]];
                th_tet10_eval_gp_vals(Te, Tg, gr);
                const double *ji = ji_of(e);
                if (is_iso_aff) {
                    const int mid = single_mat ? 0 : m.elem_mat[(size_t)e];
                    const auto &mf = mat_fast[(size_t)mid];
                    const double j0 = ji[0], j1 = ji[1], j2 = ji[2];
                    const double j3 = ji[3], j4 = ji[4], j5 = ji[5];
                    const double j6 = ji[6], j7 = ji[7], j8 = ji[8];
                    for (int g = 0; g < 4; g++) {
                        double k = 0.0, dk = 0.0;
                        mf.eval_k_iso(Tg[g], k, dk);
                        const double mk = -k;
                        const double r0 = gr[3 * g + 0], r1 = gr[3 * g + 1], r2 = gr[3 * g + 2];
                        qgp[3 * g + 0] = mk * (r0 * j0 + r1 * j3 + r2 * j6);
                        qgp[3 * g + 1] = mk * (r0 * j1 + r1 * j4 + r2 * j7);
                        qgp[3 * g + 2] = mk * (r0 * j2 + r1 * j5 + r2 * j8);
                    }
                } else {
                    const auto &mp = elem_mat(m, e);
                    for (int g = 0; g < 4; g++) {
                        const double *J = ji + ji_step(e) * g;
                        const double r0 = gr[3 * g + 0], r1 = gr[3 * g + 1], r2 = gr[3 * g + 2];
                        const double gx = r0 * J[0] + r1 * J[3] + r2 * J[6];
                        const double gy = r0 * J[1] + r1 * J[4] + r2 * J[7];
                        const double gz = r0 * J[2] + r1 * J[5] + r2 * J[8];
                        double kv[3], dk[3];
                        mp.eval_k(Tg[g], kv, dk);
                        qgp[3 * g + 0] = -kv[0] * gx;
                        qgp[3 * g + 1] = -kv[1] * gy;
                        qgp[3 * g + 2] = -kv[2] * gz;
                    }
                }
                gp_flux_to_nodes(qgp, qn);
                if (interior) {
                    for (int a = 0; a < 10; a++) {
                        const int nd = c[a];
                        hp[3 * (size_t)nd + 0] += qn[3 * a + 0];
                        hp[3 * (size_t)nd + 1] += qn[3 * a + 1];
                        hp[3 * (size_t)nd + 2] += qn[3 * a + 2];
                        cnt_all[nd]++;
                    }
                } else {
                    for (int a = 0; a < 10; a++) {
                        const int nd = c[a];
                        if ((unsigned)(nd - lo) < ulen) {
                            hp[3 * (size_t)nd + 0] += qn[3 * a + 0];
                            hp[3 * (size_t)nd + 1] += qn[3 * a + 1];
                            hp[3 * (size_t)nd + 2] += qn[3 * a + 2];
                            cnt_all[nd]++;
                        }
                    }
                }
            }
        };
        accum_aff4(aff_in4[(size_t)tid], true);
        accum_aff4(aff_bd4[(size_t)tid], false);
        accum_pack(iso_in4[(size_t)tid], true,  true);
        accum_pack(iso_bd4[(size_t)tid], false, true);
        accum_pack(gen_in4[(size_t)tid], true,  false);
        accum_pack(gen_bd4[(size_t)tid], false, false);

        for (int id = lo; id < hi; id++) {
            const int cc = cnt_all[id];
            if (cc > 0) {
                const double inv = 1.0 / (double)cc;
                const size_t base = 3 * (size_t)id;
                hp[base + 0] *= inv;
                hp[base + 1] *= inv;
                hp[base + 2] *= inv;
            }
        }
    };
    if (nt > 1) {
        if (fsspin::threads() >= nt) fsspin::pfor(nt, slab_w);
        else {
#pragma omp parallel num_threads(nt)
            slab_w(omp_get_thread_num());
        }
    } else {
        slab_w(0);
    }
}

} // namespace thermal_parts
} // namespace fs
