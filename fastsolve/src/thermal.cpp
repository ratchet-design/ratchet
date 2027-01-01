// Dedicated 1-DOF steady-state and transient thermal FEA solver for CalculiX C3D10 decks.
// Implements:
// - Matrix-free C3D10 conduction (ISO/ORTHO, constant & k(T)) and consistent capacitance (constant & cp(T))
// - Backward Euler (theta = 1) with exact CalculiX T_prev_eff[fixed] = T_bc(t_new)
// - *CFLUX, *DFLUX (BF, S1..S4, S), *FILM (F1..F4, F), *RADIATE (R1..R4, R) with 3-pt interior tri6 face rule
// - Augmented Lagrangian *TIE and STS mortar / NTS *GAP CONDUCTANCE with exact Galerkin coarse coupling
// - Scalar p-multigrid preconditioner (C3D10 -> C3D4 -> sparse Cholesky)
// - FCG (SPD) / FGMRES (nonsymmetric k(T) or h_gap(T)) + Eisenstat-Walker + line search + DELTMX adaptive stepping
// - CalculiX C3D10 nodal heat flux recovery (HFL)
#include "thermal_parts.hpp"
#include "gpu_size.hpp"

namespace fs {
namespace thermal_parts {

void ThermalProblem::init_pack4(Pack4 &pk, const std::vector<int> &ids, int mode, int dummy_nd, bool alloc_S) const
{
    pk.uniform_mat = -1;
    const int n = (int)ids.size();
    pk.nb = (n + 3) / 4;
    if (pk.nb == 0) return;
    pk.elems.assign(4 * (size_t)pk.nb, -1);
    pk.nd.resize(40 * (size_t)pk.nb);
    pk.M.assign((size_t)(mode == 0 ? 96 : 24) * (size_t)pk.nb, 0.0);
    pk.C.assign((size_t)(mode == 1 ? 4 : 16) * (size_t)pk.nb, 0.0);
    if (mode == 2) {
        pk.w_rho.assign(4 * (size_t)pk.nb, 0.0);
        pk.K.assign(16 * (size_t)pk.nb, 0.0);
        pk.Tpg.assign(16 * (size_t)pk.nb, 0.0);
        pk.batch_mat.assign((size_t)pk.nb, 0);
        pk.lane_mat.assign(4 * (size_t)pk.nb, 0);
    }
    if (mode != 1 && alloc_S) pk.S.assign(48 * (size_t)pk.nb, 0.0);
    int pack_mat = -2;
    for (int b = 0; b < pk.nb; b++) {
        int bm = -2;
        for (int l = 0; l < 4; l++) {
            const int idx = 4 * b + l;
            if (idx < n) {
                const int e = ids[(size_t)idx];
                pk.elems[(size_t)idx] = e;
                const int *c = &m.tets[10 * (size_t)e];
                for (int a = 0; a < 10; a++) pk.nd[40 * (size_t)b + 4 * a + l] = c[a];
                if (mode == 2) {
                    const int mid = m.single_material ? 0 : m.elem_mat[(size_t)e];
                    pk.lane_mat[(size_t)idx] = mid;
                    if (bm == -2) bm = mid;
                    else if (bm != mid) bm = -1;
                    if (pack_mat == -2) pack_mat = mid;
                    else if (pack_mat != mid) pack_mat = -1;
                }
            } else {
                for (int a = 0; a < 10; a++) pk.nd[40 * (size_t)b + 4 * a + l] = dummy_nd;
            }
        }
        if (mode == 2) pk.batch_mat[(size_t)b] = (bm == -2) ? 0 : bm;
    }
    if (mode == 2) pk.uniform_mat = (pack_mat >= 0) ? pack_mat : -1;
}

void ThermalProblem::init_pack8(Pack8 &pk, const std::vector<int> &ids, int mode, int dummy_nd, bool alloc_S) const
{
    const int n = (int)ids.size();
    pk.nb = (n + 7) / 8;
    if (pk.nb == 0) return;
    pk.elems.assign(8 * (size_t)pk.nb, -1);
    pk.nd.resize(80 * (size_t)pk.nb);
    pk.M.assign((size_t)(mode == 0 ? 192 : 48) * (size_t)pk.nb, 0.0f);
    if (mode == 2) pk.K.assign(32 * (size_t)pk.nb, 0.0f);
    pk.C.assign((size_t)(mode == 1 ? 8 : 32) * (size_t)pk.nb, 0.0f);
    if (mode != 1 && alloc_S) pk.S.assign(96 * (size_t)pk.nb, 0.0f);
    for (int b = 0; b < pk.nb; b++) {
        for (int l = 0; l < 8; l++) {
            const int idx = 8 * b + l;
            if (idx < n) {
                const int e = ids[(size_t)idx];
                pk.elems[(size_t)idx] = e;
                const int *c = &m.tets[10 * (size_t)e];
                for (int a = 0; a < 10; a++) pk.nd[80 * (size_t)b + 8 * a + l] = c[a];
            } else {
                for (int a = 0; a < 10; a++) pk.nd[80 * (size_t)b + 8 * a + l] = dummy_nd;
            }
        }
    }
}

void ThermalProblem::fill_aff_pack(Pack4 &p4, Pack8 &p8) const
{
    for (int b = 0; b < p4.nb; b++) {
        const int b8 = b >> 1;
        const int l8_off = (b & 1) << 2;
        for (int l = 0; l < 4; l++) {
            const int e = p4.elems[(size_t)(4 * b + l)];
            if (e < 0) continue;
            const auto &mp = elem_mat(m, e);
            double kv[3], dk[3], m6[6];
            mp.eval_k(0.0, kv, dk);
            th_tet10_gp_metric(ji_of(e), m.wdet[4 * (size_t)e], kv, m6);
            const double c0 = m.wdet[4 * (size_t)e] * mp.density *
                              (mp.specific_heat.empty() ? 0.0 : mp.specific_heat[0].first);
            for (int k = 0; k < 6; k++) {
                p4.M[24 * (size_t)b + 4 * k + l] = m6[k];
                p8.M[48 * (size_t)b8 + 8 * k + l8_off + l] = (float)m6[k];
            }
            p4.C[4 * (size_t)b + l] = c0;
            p8.C[8 * (size_t)b8 + l8_off + l] = (float)std::max(0.0, c0);
        }
    }
}

void ThermalProblem::fill_iso_pack_static(Pack4 &p4, Pack8 &p8) const
{
    static constexpr double ONE3[3] = {1.0, 1.0, 1.0};
    for (int b = 0; b < p4.nb; b++) {
        const int b8 = b >> 1;
        const int l8_off = (b & 1) << 2;
        for (int l = 0; l < 4; l++) {
            const int e = p4.elems[(size_t)(4 * b + l)];
            if (e < 0) continue;
            const int mid = m.single_material ? 0 : m.elem_mat[(size_t)e];
            const auto &mf = mat_fast[(size_t)mid];
            const double w0 = m.wdet[4 * (size_t)e];
            double g6[6];
            th_tet10_gp_metric(ji_of(e), w0, ONE3, g6);
            for (int k = 0; k < 6; k++) {
                p4.M[24 * (size_t)b + 4 * k + l] = g6[k];
                p8.M[48 * (size_t)b8 + 8 * k + l8_off + l] = (float)g6[k];
            }
            p4.w_rho[4 * (size_t)b + l] = w0 * mf.rho;
            if (mf.k_const) {
                const double k0 = mf.k0[0];
                const float k0f = (float)k0;
                for (int g = 0; g < 4; g++) {
                    p4.K[16 * (size_t)b + 4 * g + l] = k0;
                    p8.K[32 * (size_t)b8 + 8 * g + l8_off + l] = k0f;
                }
            }
        }
    }
}

void ThermalProblem::fill_gen_pack_static(Pack4 &p4, Pack8 &p8, bool fill_M, const double *Csrc) const
{
    for (int b = 0; b < p4.nb; b++) {
        const int b8 = b >> 1;
        const int l8_off = (b & 1) << 2;
        for (int l = 0; l < 4; l++) {
            const int e = p4.elems[(size_t)(4 * b + l)];
            if (e < 0) continue;
            if (fill_M) {
                const int mid = m.single_material ? 0 : m.elem_mat[(size_t)e];
                const double *kv = mat_fast[(size_t)mid].k0;
                const double *ji = ji_of(e);
                const double *wd = &m.wdet[4 * (size_t)e];
                double Me[24];
                if (geom_aff[(size_t)e]) {
                    th_tet10_gp_metric(ji, wd[0], kv, Me);
                    std::memcpy(Me + 6,  Me, 6 * sizeof(double));
                    std::memcpy(Me + 12, Me, 6 * sizeof(double));
                    std::memcpy(Me + 18, Me, 6 * sizeof(double));
                } else {
                    for (int g = 0; g < 4; g++) th_tet10_gp_metric(ji + ji_step(e) * g, wd[g], kv, Me + 6 * g);
                }
                for (int k = 0; k < 24; k++) {
                    p4.M[96 * (size_t)b + 4 * k + l] = Me[k];
                    p8.M[192 * (size_t)b8 + 8 * k + l8_off + l] = (float)Me[k];
                }
            }
            if (Csrc) {
                const double *Ce = &Csrc[4 * (size_t)e];
                for (int g = 0; g < 4; g++) {
                    p4.C[16 * (size_t)b + 4 * g + l] = Ce[g];
                    p8.C[32 * (size_t)b8 + 8 * g + l8_off + l] = (float)std::max(0.0, Ce[g]);
                }
            }
        }
    }
}

ThermalProblem::ThermalProblem(const Model &model, bool free_geometry) : m(model), N(model.n_nodes), E(model.n_elems)
{
    th_tet10_tables(N4, dN4);
    th_tri6_gp3_table(Ntri);
    for (int i = 0; i < 18; i++) Ntrif[i] = (float)Ntri[i];
    th_tet10_diag_tables(N4, dN4, diag_tbl);

    const char *env_prof = std::getenv("FS_TH_PROF");
    prof_en = (env_prof && *env_prof && *env_prof != '0');

    const char *env_deg = std::getenv("FS_TH_CHEB_DEG");
    if (env_deg && *env_deg) cheb_deg = std::max(1, std::min(4, std::atoi(env_deg)));

    const char *env_f32 = std::getenv("FS_TH_F32");
    if (env_f32 && *env_f32 && *env_f32 == '0') allow_f32 = false;

    const char *env_f32ir = std::getenv("FS_TH_F32_IR");
    if (env_f32ir && *env_f32ir && *env_f32ir == '0') allow_f32_ir = false;

    const char *env_sqn = std::getenv("FS_TH_SYM_QN");
    if (env_sqn && *env_sqn) allow_sym_qn = (*env_sqn != '0');

    const char *env_mtie = std::getenv("FS_TH_MASS_TIE");
    if (env_mtie && *env_mtie) mass_allow_ties = (*env_mtie != '0');

    const char *env_fcgm = std::getenv("FS_TH_FCG_M");
    if (env_fcgm && *env_fcgm) fcg_m_trunc = std::max(1, std::min(4, std::atoi(env_fcgm)));

    const char *env_mth = std::getenv("FS_TH_MASS_THRESH");
    if (env_mth && *env_mth) mass_thresh = std::atof(env_mth);

    const char *env_mdeg = std::getenv("FS_TH_MASS_DEG");
    if (env_mdeg && *env_mdeg) mass_cheb_deg = std::max(1, std::min(7, std::atoi(env_mdeg)));

    mat_fast.resize(m.materials.size());
    for (size_t i = 0; i < m.materials.size(); i++) {
        const auto &mp = m.materials[i];
        mat_fast[i].init(mp);
        if (mp.has_temp_cond()) any_temp_cond = true;
        if (mp.has_temp_cp()) any_temp_cp = true;
    }
    gen_dynamic = any_temp_cond || any_temp_cp;

    // Start spin pool on multi-threaded thermal solves (also when --threads N was passed!)
    int want_nt = (fsspin::threads() >= 2) ? fsspin::threads() : omp_get_max_threads();
    if (N < 1024) want_nt = 1;
    if (want_nt >= 2 && fsspin::threads() == 0) {
        const char *env_spin = std::getenv("FS_TH_SPIN");
        int spin_nt = want_nt;
        if (env_spin && *env_spin) {
            const int v = std::atoi(env_spin);
            spin_nt = (v <= 0) ? 0 : (v == 1 ? want_nt : std::min(want_nt, v));
        }
        if (spin_nt >= 2) fsspin::start(spin_nt);
    }
    nt = (want_nt >= 2 && fsspin::threads() >= 2) ? std::min(want_nt, fsspin::threads()) : want_nt;
    nlo.resize((size_t)nt + 1);
    for (int t = 0; t <= nt; t++) nlo[(size_t)t] = (int)((long long)N * t / nt);
    // Parallel element slab partitioning fused with affine-element detection
    geom_aff.assign((size_t)E, 0);
    elem_aff.assign((size_t)E, 0);
    elem_iso_aff.assign((size_t)E, 0);
    const int part_nt = (nt > 1 && fsspin::threads() >= nt && E > 2048) ? nt : 1;
    std::vector<std::vector<std::vector<int>>> loc_in((size_t)part_nt, std::vector<std::vector<int>>((size_t)nt));
    std::vector<std::vector<std::vector<int>>> loc_bd((size_t)part_nt, std::vector<std::vector<int>>((size_t)nt));
    auto classify_and_part = [&](int ptid) {
        const int elo = (int)((long long)E * ptid / part_nt);
        const int ehi = (int)((long long)E * (ptid + 1) / part_nt);
        auto &my_in = loc_in[(size_t)ptid];
        auto &my_bd = loc_bd[(size_t)ptid];
        for (int t = 0; t < nt; t++) my_in[(size_t)t].reserve((size_t)((ehi - elo) / nt + 64));
        for (int e = elo; e < ehi; e++) {
            const int *c = &m.tets[10 * (size_t)e];
            int mn = c[0], mx = c[0];
            for (int a = 1; a < 10; a++) {
                if (c[a] < mn) mn = c[a];
                if (c[a] > mx) mx = c[a];
            }
            int t0 = 0;
            while (t0 + 1 < nt && nlo[(size_t)t0 + 1] <= mn) t0++;
            int t1 = t0;
            while (t1 + 1 < nt && nlo[(size_t)t1 + 1] <= mx) t1++;
            if (t0 == t1) {
                my_in[(size_t)t0].push_back(e);
            } else {
                for (int t = t0; t <= t1; t++) {
                    bool hit = false;
                    const int lo = nlo[(size_t)t], hi = nlo[(size_t)t + 1];
                    for (int a = 0; a < 10; a++) if (c[a] >= lo && c[a] < hi) { hit = true; break; }
                    if (hit) my_bd[(size_t)t].push_back(e);
                }
            }
            const double *ji = &m.jinv[36 * (size_t)e];
            const double *wd = &m.wdet[4 * (size_t)e];
            double jmax = 1e-30;
            for (int k = 0; k < 9; k++) jmax = std::max(jmax, std::fabs(ji[k]));
            const double w0 = wd[0];
            // Relative 1e-6: decks written with ~9 significant digits put straight-sided midside nodes off the exact
            // midpoint by round-off, which makes the Gauss-point Jacobians differ by ~1e-8..5e-7. Those elements are
            // affine to input precision; a tighter test sends them to the per-GP general path for no accuracy gain.
            const double wtol = 1e-6 * std::max(std::fabs(w0), 1e-30);
            const double jtol = 1e-6 * jmax;
            bool ok = true;
            for (int g = 1; g < 4 && ok; g++) {
                if (std::fabs(wd[g] - w0) > wtol) { ok = false; break; }
                const double *jg = ji + 9 * g;
                for (int k = 0; k < 9; k++) {
                    if (std::fabs(jg[k] - ji[k]) > jtol) { ok = false; break; }
                }
            }
            if (!ok) continue;
            geom_aff[(size_t)e] = 1;
            const auto &mp = elem_mat(m, e);
            if (!mp.has_temp_cond() && !mp.has_temp_cp()) {
                elem_aff[(size_t)e] = 1;
            } else if (!mp.cond_ortho) {
                elem_iso_aff[(size_t)e] = 1;
            }
        }
    };
    if (part_nt > 1) fsspin::pfor(part_nt, classify_and_part);
    else classify_and_part(0);

    if (free_geometry && E > 0 && !m.jinv.empty()) {
        ji_off.resize((size_t)E);
        int no = 0;
        for (int e = 0; e < E; e++) { ji_off[(size_t)e] = no; no += geom_aff[(size_t)e] ? 1 : 4; }
        ji_pool.resize(9 * (size_t)no);
        auto pack_ji = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t e = lo; e < hi; e++)
                std::memcpy(&ji_pool[9 * (size_t)ji_off[(size_t)e]], &m.jinv[36 * (size_t)e],
                            (geom_aff[(size_t)e] ? 9 : 36) * sizeof(double));
        };
        if (nt > 1 && fsspin::threads() >= 2 && E > 2048) fsspin::prange(E, pack_ji);
        else pack_ji(0, E);
        const_cast<Model &>(m).jinv.release();
    }

    // Linear conductivity flag (AFF/GEN packs store metrics directly)
    has_linear_M4 = !any_temp_cond;
    // Precompute static C4_base if cp is temperature-independent and any step is transient
    bool any_trans = false;
    for (const auto &s : m.thermal_steps) if (!s.steady_state) any_trans = true;
    if (any_trans && !any_temp_cp) {
        C4_base.resize(4 * (size_t)E);
        auto fill_c4 = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t e_i = lo; e_i < hi; e_i++) {
                const int e = (int)e_i;
                const auto &mp = elem_mat(m, e);
                const double rcp = mp.density * (mp.specific_heat.empty() ? 0.0 : mp.specific_heat[0].first);
                const double *wd = &m.wdet[4 * (size_t)e];
                for (int g = 0; g < 4; g++) C4_base[4 * (size_t)e + (size_t)g] = wd[g] * rcp;
            }
        };
        if (nt > 1 && fsspin::threads() >= 2 && E > 2048) {
            fsspin::prange(E, fill_c4);
        } else {
#pragma omp parallel for schedule(static) if (E > 2048 && nt > 1)
            for (int e = 0; e < E; e++) fill_c4(e, e + 1);
        }
        has_linear_C4 = true;
    }

    // Build per-thread SIMD packs (Pack4 FP64 & Pack8 FP32) in parallel for core-local first-touch
    aff_in4.resize((size_t)nt); aff_bd4.resize((size_t)nt);
    iso_in4.resize((size_t)nt); iso_bd4.resize((size_t)nt);
    gen_in4.resize((size_t)nt); gen_bd4.resize((size_t)nt);
    aff_in8.resize((size_t)nt); aff_bd8.resize((size_t)nt);
    iso_in8.resize((size_t)nt); iso_bd8.resize((size_t)nt);
    gen_in8.resize((size_t)nt); gen_bd8.resize((size_t)nt);
    auto build_packs = [&](int tid) {
        const int dummy_nd = (nlo[(size_t)tid] < nlo[(size_t)tid + 1]) ? nlo[(size_t)tid] : 0;
        size_t nin = 0, nbd = 0;
        for (int p = 0; p < part_nt; p++) {
            nin += loc_in[(size_t)p][(size_t)tid].size();
            nbd += loc_bd[(size_t)p][(size_t)tid].size();
        }
        std::vector<int> a_in, i_in, g_in, a_bd, i_bd, g_bd;
        a_in.reserve(nin);
        a_bd.reserve(nbd);
        for (int p = 0; p < part_nt; p++) {
            for (int e : loc_in[(size_t)p][(size_t)tid]) {
                if (elem_aff[(size_t)e]) a_in.push_back(e);
                else if (elem_iso_aff[(size_t)e]) i_in.push_back(e);
                else g_in.push_back(e);
            }
            for (int e : loc_bd[(size_t)p][(size_t)tid]) {
                if (elem_aff[(size_t)e]) a_bd.push_back(e);
                else if (elem_iso_aff[(size_t)e]) i_bd.push_back(e);
                else g_bd.push_back(e);
            }
        }
        if (!m.single_material) {
            auto by_mat = [&](int a, int b) { return m.elem_mat[(size_t)a] < m.elem_mat[(size_t)b]; };
            std::stable_sort(i_in.begin(), i_in.end(), by_mat);
            std::stable_sort(i_bd.begin(), i_bd.end(), by_mat);
        }
        init_pack4(aff_in4[(size_t)tid], a_in, 1, dummy_nd, false);
        init_pack4(aff_bd4[(size_t)tid], a_bd, 1, dummy_nd, false);
        init_pack4(iso_in4[(size_t)tid], i_in, 2, dummy_nd, any_temp_cond);
        init_pack4(iso_bd4[(size_t)tid], i_bd, 2, dummy_nd, any_temp_cond);
        init_pack4(gen_in4[(size_t)tid], g_in, 0, dummy_nd, any_temp_cond);
        init_pack4(gen_bd4[(size_t)tid], g_bd, 0, dummy_nd, any_temp_cond);
        init_pack8(aff_in8[(size_t)tid], a_in, 1, dummy_nd, false);
        init_pack8(aff_bd8[(size_t)tid], a_bd, 1, dummy_nd, false);
        init_pack8(iso_in8[(size_t)tid], i_in, 2, dummy_nd, any_temp_cond);
        init_pack8(iso_bd8[(size_t)tid], i_bd, 2, dummy_nd, any_temp_cond);
        init_pack8(gen_in8[(size_t)tid], g_in, 0, dummy_nd, any_temp_cond);
        init_pack8(gen_bd8[(size_t)tid], g_bd, 0, dummy_nd, any_temp_cond);
        fill_aff_pack(aff_in4[(size_t)tid], aff_in8[(size_t)tid]);
        fill_aff_pack(aff_bd4[(size_t)tid], aff_bd8[(size_t)tid]);
        fill_iso_pack_static(iso_in4[(size_t)tid], iso_in8[(size_t)tid]);
        fill_iso_pack_static(iso_bd4[(size_t)tid], iso_bd8[(size_t)tid]);
        if (has_linear_M4 || has_linear_C4) {
            const double *csrc = has_linear_C4 ? C4_base.data() : nullptr;
            fill_gen_pack_static(gen_in4[(size_t)tid], gen_in8[(size_t)tid], has_linear_M4, csrc);
            fill_gen_pack_static(gen_bd4[(size_t)tid], gen_bd8[(size_t)tid], has_linear_M4, csrc);
        }
    };
    if (nt > 1 && fsspin::threads() >= nt) fsspin::pfor(nt, build_packs);
    else for (int t = 0; t < nt; t++) build_packs(t);

    // Build *TIE thermal pairs & penalty stiffnesses
    build_thermal_ties();

    // Build *GAP CONDUCTANCE static geometry pairs & partition by thread slab
    build_thermal_gaps();
    split_gaps();

    // Coarse tet4 topology & CSC sparsity pattern are built lazily in ensure_coarse_built()
    // so mass-dominated transient solves skip coarse setup completely!
}

void ThermalProblem::build_thermal_ties()
{
    if (m.ties.empty()) return;
    std::vector<char> need((size_t)N, 0);
    for (const auto &tp : m.ties) {
        if (tp.back) continue; // a tie holds with a set temperature, too
        need[(size_t)tp.slave] = 1;
        for (int a = 0; a < 6; a++) need[(size_t)tp.master[a]] = 1;
    }
    // Compute reference conductance diagonal at T_init
    Vec nd_k((size_t)N, 0.0);
    double k_ref = 1.0;
    if (!m.materials.empty() && !m.materials[0].conductivity.empty())
        k_ref = std::max(m.materials[0].conductivity[0].k[0], 1e-12);
    for (int e = 0; e < E; e++) {
        const int *c = &m.tets[10 * (size_t)e];
        bool hit = false;
        for (int a = 0; a < 10; a++) if (need[(size_t)c[a]]) { hit = true; break; }
        if (!hit) continue;
        const auto &mp = elem_mat(m, e);
        const double *ji = ji_of(e);
        const double *wd = &m.wdet[4 * (size_t)e];
        double Te[10];
        for (int a = 0; a < 10; a++) Te[a] = m.T_init[(size_t)c[a]];
        double Me[24], Ce[4] = {0, 0, 0, 0}, de[10];
        for (int g = 0; g < 4; g++) {
            double Tg = 0.0;
            for (int a = 0; a < 10; a++) Tg += N4[10 * g + a] * Te[a];
            double kv[3], dk[3];
            mp.eval_k(Tg, kv, dk);
            th_tet10_gp_metric(ji + ji_step(e) * g, wd[g], kv, Me + 6 * g);
        }
        th_tet10_diag_packed(N4, dN4, Me, Ce, de);
        for (int a = 0; a < 10; a++) if (need[(size_t)c[a]]) nd_k[(size_t)c[a]] += de[a];
    }
    const char *env_a = std::getenv("FS_TH_TIE_ALPHA");
    const double alpha = (env_a && *env_a) ? std::max(1.0, std::atof(env_a)) : 20.0;
    ties.reserve(m.ties.size());
    for (const auto &tp : m.ties) {
        if (tp.back) continue;
        ThermalTie tt;
        tt.slave = tp.slave;
        for (int a = 0; a < 6; a++) { tt.master[a] = tp.master[a]; tt.w[a] = tp.w[a]; tt.wf[a] = (float)tp.w[a]; }
        const double ds = nd_k[(size_t)tp.slave];
        double dm_num = 0.0, dm_den = 0.0;
        for (int a = 0; a < 6; a++) {
            const double aw = std::fabs(tp.w[a]);
            if (aw > 0.0) { dm_num += aw * nd_k[(size_t)tp.master[a]]; dm_den += aw; }
        }
        const double dm = (dm_den > 0.0) ? (dm_num / dm_den) : ds;
        const double kh = (ds > 0.0 && dm > 0.0) ? (2.0 * ds * dm / (ds + dm)) : std::max(ds, dm);
        tt.kappa = alpha * std::max(kh, 1e-12 * k_ref);
        tt.kappaf = (float)tt.kappa;
        ties.push_back(tt);
    }
    tie_lam.assign(ties.size(), 0.0);
    tie_lam_committed.assign(ties.size(), 0.0);
}

void ThermalProblem::build_thermal_gaps()
{
    gap_area.assign(m.contacts.size(), Vec());
    pair_curve.assign(m.contacts.size(), -1);
    for (const auto &cp : m.contacts) {
        if (!cp.has_gap_conductance || cp.gap_conductance.empty()) continue;

        // Extract p = 0 conductance curve (smallest pressure branch in table)
        double min_p = cp.gap_conductance[0].p;
        for (const auto &r : cp.gap_conductance) min_p = std::min(min_p, r.p);
        GapCurve gc;
        for (const auto &r : cp.gap_conductance) {
            if (std::fabs(r.p - min_p) <= 1e-12 * std::max(std::fabs(min_p), 1.0)) {
                gc.pts.push_back({r.temp, r.h});
            }
        }
        std::sort(gc.pts.begin(), gc.pts.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        if (gc.pts.size() > 1) {
            for (size_t i = 1; i < gc.pts.size(); i++)
                if (std::fabs(gc.pts[i].second - gc.pts[0].second) > 1e-15) gc.has_temp_dep = true;
        }
        if (gc.has_temp_dep) any_temp_gap = true;
        const int curve_idx = (int)gap_curves.size();
        const size_t first_pt = gaps.size();
        pair_curve[(size_t)(&cp - m.contacts.data())] = curve_idx;
        gap_curves.push_back(std::move(gc));

        const auto &ssurf = m.surfaces[(size_t)cp.slave_surf];
        const auto &msurf = m.surfaces[(size_t)cp.master_surf];
        const double mean_edge = compute_mean_edge(msurf.faces, m.X.data());
        const double edge_tol = 0.01 * mean_edge;
        const double gap_tol = std::max({0.025 * mean_edge, cp.c0_lin, cp.c0_exp, 1e-6});
        const double neg_tol = -0.25 * mean_edge;
        std::vector<uint8_t> free_mask = compute_free_edge_mask(msurf.faces);

        SurfaceBvh bvh;
        bvh.build(msurf.faces, m.X.data());

        if (cp.surface_to_surface && !ssurf.is_node && !ssurf.faces.empty()) {
            double Xsf[18], Xmf[18];
            const double margin = std::max(gap_tol, 0.05 * mean_edge);
            for (const auto &sf : ssurf.faces) {
                gather_face_coords(sf, m.X.data(), Xsf);
                double slo[3], shi[3];
                tri6_bezier_aabb(Xsf, slo, shi);
                for (int d = 0; d < 3; d++) { slo[d] -= margin; shi[d] += margin; }
                double ns_avg[3], a2;
                face_corner_normal(Xsf, ns_avg, a2);

                bvh.query_aabb(slo, shi, [&](int mfi) {
                    const auto &mf = msurf.faces[(size_t)mfi];
                    gather_face_coords(mf, m.X.data(), Xmf);
                    double nm_avg[3];
                    face_corner_normal(Xmf, nm_avg, a2);
                    if (dot3(ns_avg, nm_avg) >= -0.1) return;

                    Pt2 poly[8];
                    double area_poly = 0.0;
                    const int nv = clip_master_on_slave(Xsf, Xmf, poly, area_poly);
                    if (nv < 3) return;

                    auto emit_gp = [&](double xi_s, double eta_s, double w_ref) {
                        double Ns[6], dNx[6], dNe[6];
                        tri6_shape(xi_s, eta_s, Ns, dNx, dNe);
                        double xs[3], tx[3], te[3], ns0[3], cr[3];
                        tri6_eval(Xsf, xi_s, eta_s, xs, tx, te, ns0);
                        cross3(te, tx, cr);
                        const double w0 = w_ref * std::sqrt(dot3(cr, cr));
                        if (!(w0 > 0.0)) return;
                        Tri6Proj pr = tri6_closest_point(Xmf, xs);
                        if (dot3(ns0, pr.n_out) >= -0.1) return;
                        if (pr.signed_gap > gap_tol || pr.signed_gap < neg_tol) return;
                        if (!passes_free_edge_filter(pr, xs, free_mask[(size_t)mfi], edge_tol)) return;
                        ThermalGapPt gp;
                        gp.ns = 6;
                        for (int a = 0; a < 6; a++) { gp.s_nd[a] = sf.nd[a]; gp.Ns[a] = Ns[a]; gp.Nsf[a] = (float)Ns[a]; }
                        double Nm[6], dm0[6], dm1[6];
                        tri6_shape(pr.xi, pr.eta, Nm, dm0, dm1);
                        for (int b = 0; b < 6; b++) { gp.m_nd[b] = mf.nd[b]; gp.Nm[b] = Nm[b]; gp.Nmf[b] = (float)Nm[b]; }
                        gp.w0 = w0;
                        gp.curve_idx = curve_idx;
                        gaps.push_back(gp);
                    };

                    for_each_clip_gp(poly, nv, area_poly, emit_gp);
                });
            }
        } else {
            // NODE TO SURFACE thermal gap conductance
            add_free_corners(msurf.faces, free_mask);
            std::unordered_map<int, double> node_area;
            node_area.reserve(ssurf.nodes.size() * 2 + 1);
            if (!ssurf.is_node && !ssurf.faces.empty()) {
                double Xf[18];
                for (const auto &sf : ssurf.faces) {
                    gather_face_coords(sf, m.X.data(), Xf);
                    const double af = tri6_face_area(Xf);
                    for (int a = 0; a < 6; a++) node_area[sf.nd[a]] += TH_NTS_W[a] * af;
                }
            } else {
                for (size_t i = 0; i < ssurf.nodes.size(); i++) {
                    double w = (i < ssurf.node_weights.size() && ssurf.node_weights[i] > 0.0)
                                   ? ssurf.node_weights[i] : 1.0;
                    node_area[ssurf.nodes[i]] = w;
                }
            }
            std::unordered_set<int> master_set(msurf.nodes.begin(), msurf.nodes.end());
            const double search_r = std::max(gap_tol, 0.05 * mean_edge) * (1.0 + 1e-9);
            for (int snode : ssurf.nodes) {
                if (master_set.count(snode)) continue;
                const double w0 = node_area[snode];
                if (!(w0 > 0.0)) continue;
                const double *p = &m.X[3 * (size_t)snode];
                Tri6Proj pr = bvh.closest_point_if(msurf.faces, m.X.data(), p, search_r,
                                                   [&](int fi, const Tri6Proj &cand) {
                                                       return passes_free_edge_filter(cand, p, free_mask[(size_t)fi], edge_tol);
                                                   });
                if (pr.face_idx < 0 || pr.signed_gap > gap_tol || pr.signed_gap < neg_tol) continue;
                const auto &mf = msurf.faces[(size_t)pr.face_idx];
                ThermalGapPt gp;
                gp.ns = 1;
                gp.s_nd[0] = snode;
                gp.Ns[0] = 1.0;
                gp.Nsf[0] = 1.0f;
                double Nm[6], dm0[6], dm1[6];
                tri6_shape(pr.xi, pr.eta, Nm, dm0, dm1);
                for (int b = 0; b < 6; b++) { gp.m_nd[b] = mf.nd[b]; gp.Nm[b] = Nm[b]; gp.Nmf[b] = (float)Nm[b]; }
                gp.w0 = w0;
                gp.curve_idx = curve_idx;
                gaps.push_back(gp);
            }
        }
        Vec &area = gap_area[(size_t)(&cp - m.contacts.data())];
        area.assign((size_t)N, 0.0);
        for (size_t i = first_pt; i < gaps.size(); i++)
            for (int a = 0; a < gaps[i].ns; a++) area[(size_t)gaps[i].s_nd[a]] += gaps[i].w0 * gaps[i].Ns[a];
    }
}

void ThermalProblem::split_gaps()
{
    gap_thr.assign((size_t)nt, {});
    for (size_t i = 0; i < gaps.size(); i++) {
        const auto &gp = gaps[i];
        int nds[12], k = 0;
        for (int a = 0; a < gp.ns; a++) nds[k++] = gp.s_nd[a];
        for (int b = 0; b < 6; b++) nds[k++] = gp.m_nd[b];
        partition_item((int)i, nds, k, gap_thr);
    }
}

ThermalDevMaker thermal_dev_maker = nullptr;

// FS_THERMAL_OCL=0 never uses the device, 1 at any size; without it: when it was asked for and the part is large enough
void ThermalProblem::want_device(bool asked)
{
    if (!thermal_dev_maker) return;
    dev_wanted = gpu_size::heat(N, asked);
}

void ThermalProblem::forget_tangent()
{
    linear_coarse_cached = false;
    cached_tangent_step = -1;
    cached_tangent_inv_dt = -1.0;
    cached_precond_step = -1;
    cached_precond_inv_dt = -1.0;
    cheb_lmax_step = -1;
    cheb_lmax_inv_dt = -1.0;
}

bool ThermalProblem::set_links(const HeatLinksAt &l)
{
    const bool other = l.a != links_now.a || l.b != links_now.b, one = l.a == l.b;
    if (!other && l.x == links_now.x) return false;
    links_now = l;
    if (other) {
        gaps.clear();
        auto add = [&](const std::vector<HeatLink> &set) {
            for (const HeatLink &k : set) {
                ThermalGapPt gp;
                gp.curve_idx = pair_curve[(size_t)k.pair];
                gp.ns = k.ns;
                for (int a = 0; a < k.ns; a++) { gp.s_nd[a] = k.s[a]; gp.Ns[a] = k.Ns[a]; gp.Nsf[a] = (float)k.Ns[a]; }
                for (int b = 0; b < 6; b++) { gp.m_nd[b] = k.m[b]; gp.Nm[b] = k.Nm[b]; gp.Nmf[b] = (float)k.Nm[b]; }
                gaps.push_back(gp);
            }
        };
        add(*l.a);
        if (!one) add(*l.b);
        split_gaps();
        coarse_built = false; // its pattern holds the gaps
        ver.step++;
    }
    const size_t na = l.a->size();
    for (size_t i = 0; i < gaps.size(); i++) gaps[i].w0 = i < na ? (one ? 1.0 : 1.0 - l.x) * (*l.a)[i].w : l.x * (*l.b)[i - na].w;
    forget_tangent();
    return true;
}

void ThermalProblem::begin_step(int step_idx)
{
    cur_step = step_idx;
    ver.step++;
    ts = &m.thermal_steps[(size_t)step_idx];
    step_steady = ts->steady_state;

    // Precompute body flux weights
    body_flux.clear();
    body_flux.reserve(ts->body_flux.size());
    for (const auto &bf : ts->body_flux) {
        PreBodyFlux pb;
        pb.elem = bf.elem;
        pb.amp = bf.amp;
        pb.q0 = bf.q;
        const double *wd = &m.wdet[4 * (size_t)bf.elem];
        for (int a = 0; a < 10; a++) {
            double s = 0.0;
            for (int g = 0; g < 4; g++) s += wd[g] * N4[10 * g + a];
            pb.wN[a] = s;
        }
        body_flux.push_back(pb);
    }

    // Precompute surface flux face weights
    surf_flux.clear();
    surf_flux.reserve(ts->surf_flux.size());
    for (const auto &sf : ts->surf_flux) {
        PreSurfFlux ps;
        const int *fn = FS_TET10_FACE[sf.face];
        const int *t10 = &m.tets[10 * (size_t)sf.elem];
        for (int a = 0; a < 6; a++) ps.nd[a] = t10[fn[a]];
        ps.amp = sf.amp;
        ps.q0 = sf.q;
        double w3[3];
        compute_tri6_gp3_weights(m.X.data(), ps.nd, w3);
        for (int a = 0; a < 6; a++) {
            double s = 0.0;
            for (int p = 0; p < 3; p++) s += w3[p] * Ntri[6 * p + a];
            ps.wN[a] = s;
        }
        surf_flux.push_back(ps);
    }

    // Precompute *FILM face 6x6 mass and load weights
    films.clear();
    films.reserve(ts->film.size());
    step_has_film_amp = false;
    // An amplitude of one value (a table 0, 1, T, 1) is a factor: the film does not change, nor does the matrix
    auto fold = [&](int &amp, double &v) {
        if (amp < 0) return;
        const auto &p = m.amplitudes[(size_t)amp].pts;
        for (const auto &q : p) if (q.second != p[0].second) return;
        v *= eval_amp(m, amp, 0.0, ts->t0);
        amp = -1;
    };
    for (const auto &fl : ts->film) {
        PreFilmFace pf;
        const int *fn = FS_TET10_FACE[fl.face];
        const int *t10 = &m.tets[10 * (size_t)fl.elem];
        for (int a = 0; a < 6; a++) pf.nd[a] = t10[fn[a]];
        pf.amp = fl.amp;
        pf.film_amp = fl.film_amp;
        pf.t_sink0 = fl.t_sink;
        pf.h0 = fl.h;
        fold(pf.amp, pf.t_sink0);
        fold(pf.film_amp, pf.h0);
        if (pf.film_amp >= 0) step_has_film_amp = true;
        compute_tri6_gp3_weights(m.X.data(), pf.nd, pf.w3);
        for (int a = 0; a < 6; a++) {
            double wn = 0.0;
            for (int p = 0; p < 3; p++) wn += pf.w3[p] * Ntri[6 * p + a];
            pf.wN[a] = wn;
            for (int b = 0; b < 6; b++) {
                double m_ab = 0.0;
                for (int p = 0; p < 3; p++) m_ab += pf.w3[p] * Ntri[6 * p + a] * Ntri[6 * p + b];
                pf.M6[6 * a + b] = m_ab;
                pf.M6f[6 * a + b] = (float)m_ab;
            }
        }
        films.push_back(pf);
    }
    cur_film_h.assign(films.size(), 0.0);
    cur_film_hf.assign(films.size(), 0.0f);

    // Precompute *RADIATE face weights
    rads.clear();
    rads.reserve(ts->rad.size());
    for (const auto &rd : ts->rad) {
        PreRadFace pr;
        const int *fn = FS_TET10_FACE[rd.face];
        const int *t10 = &m.tets[10 * (size_t)rd.elem];
        for (int a = 0; a < 6; a++) pr.nd[a] = t10[fn[a]];
        pr.amp = rd.amp;
        pr.rad_amp = rd.rad_amp;
        pr.t_sink0 = rd.t_sink;
        pr.eps0 = rd.eps;
        compute_tri6_gp3_weights(m.X.data(), pr.nd, pr.w3);
        rads.push_back(pr);
    }

    // Update *TIE active mask for this step's fixed DOFs and partition surfaces & fixed DOFs by thread slab
    fixed_nodes.clear();
    fixed_thr.assign((size_t)nt, {});
    for (int t = 0; t < nt; t++) {
        const int lo = nlo[(size_t)t], hi = nlo[(size_t)t + 1];
        for (int i = lo; i < hi; i++) {
            if (ts->fixed[(size_t)i]) {
                fixed_nodes.push_back(i);
                fixed_thr[(size_t)t].push_back(i);
            }
        }
    }
    film_thr.assign((size_t)nt, {});
    for (size_t i = 0; i < films.size(); i++) partition_item((int)i, films[i].nd, 6, film_thr);
    rad_thr.assign((size_t)nt, {});
    for (size_t i = 0; i < rads.size(); i++) partition_item((int)i, rads[i].nd, 6, rad_thr);
    tie_thr.assign((size_t)nt, {});
    for (size_t i = 0; i < ties.size(); i++) {
        auto &tt = ties[i];
        bool any_free = !ts->fixed[(size_t)tt.slave];
        for (int a = 0; a < 6 && !any_free; a++) {
            if (std::fabs(tt.w[a]) > 1e-15 && !ts->fixed[(size_t)tt.master[a]]) any_free = true;
        }
        tt.active = any_free;
        if (tt.active) {
            int nds[7], k = 0;
            nds[k++] = tt.slave;
            for (int a = 0; a < 6; a++) if (tt.w[a] != 0.0) nds[k++] = tt.master[a];
            partition_item((int)i, nds, k, tie_thr);
        }
    }

    step_linear = !any_temp_cond && !(any_temp_cp && !step_steady) && rads.empty() && !any_temp_gap;
    step_symmetric = !any_temp_cond && !any_temp_gap;
    forget_tangent();

    // Precompute constant external load vector (all amp < 0 *CFLUX, *DFLUX BF/S, and constant *FILM sinks)
    f_ext_const.assign((size_t)N, 0.0);
    dyn_cflux.clear();
    for (const auto &cf : ts->cflux) {
        if (cf.amp < 0) f_ext_const[(size_t)cf.node] += cf.q;
        else dyn_cflux.push_back(cf);
    }
    dyn_body_flux.clear();
    for (const auto &bf : body_flux) {
        if (bf.amp < 0) {
            const int *c = &m.tets[10 * (size_t)bf.elem];
            for (int a = 0; a < 10; a++) f_ext_const[(size_t)c[a]] += bf.q0 * bf.wN[a];
        } else {
            dyn_body_flux.push_back(bf);
        }
    }
    dyn_surf_flux.clear();
    for (const auto &sf : surf_flux) {
        if (sf.amp < 0) {
            for (int a = 0; a < 6; a++) f_ext_const[(size_t)sf.nd[a]] += sf.q0 * sf.wN[a];
        } else {
            dyn_surf_flux.push_back(sf);
        }
    }
    has_dyn_film_sink = false;
    for (const auto &pf : films) {
        if (pf.amp < 0 && pf.film_amp < 0) {
            const double ht = pf.h0 * pf.t_sink0;
            for (int a = 0; a < 6; a++) f_ext_const[(size_t)pf.nd[a]] += ht * pf.wN[a];
        } else {
            has_dyn_film_sink = true;
        }
    }
    has_dyn_rad_abs = false;
    has_dyn_rad_eps = false;
    {
        const double sigma = m.stefan_boltzmann;
        const double t_abs = m.abs_zero;
        for (const auto &pr : rads) {
            if (pr.rad_amp >= 0) has_dyn_rad_eps = true;
            if (pr.amp < 0 && pr.rad_amp < 0) {
                const double cr = sigma * pr.eps0;
                const double th_s = pr.t_sink0 - t_abs;
                const double th_s4 = th_s * th_s * th_s * th_s;
                for (int p = 0; p < 3; p++) {
                    const double *Np = Ntri + 6 * p;
                    const double q_abs = pr.w3[p] * cr * th_s4;
                    for (int a = 0; a < 6; a++) f_ext_const[(size_t)pr.nd[a]] += q_abs * Np[a];
                }
            } else {
                has_dyn_rad_abs = true;
            }
        }
    }
}

} // namespace thermal_parts

using namespace thermal_parts;
namespace {

static double vec_norm_free(const Vec &v, const std::vector<char> &fixed)
{
    const size_t n = v.size();
    const double *vp = v.data();
    const char *fx = fixed.data();
    if (fsspin::threads() >= 2 && n >= 8192) {
        const double s = fsspin::preduce_sum((std::ptrdiff_t)n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            double ls = 0.0;
            for (std::ptrdiff_t i = lo; i < hi; i++) if (!fx[i]) ls += vp[i] * vp[i];
            return ls;
        });
        return std::sqrt(s);
    }
    double s = 0.0;
    for (size_t i = 0; i < n; i++) if (!fx[i]) s += vp[i] * vp[i];
    return std::sqrt(s);
}

static bool has_nonfinite(const Vec &v)
{
    for (double x : v) if (!std::isfinite(x)) return true;
    return false;
}

// Shortens dt to the next amplitude breakpoint or result time.
static double snap_to_amplitude_breakpoint(const Model &m, const Model::ThermalStepData &ts,
                                           double t_step, double dt, double dt_min)
{
    if (ts.direct) return dt;
    const double t_end_cand = t_step + dt;
    double best_t = t_end_cand;
    for (const auto &amp : m.amplitudes) {
        for (const auto &pt : amp.pts) {
            const double ts_pt = amp.total_time ? (pt.first - ts.t0) : pt.first;
            if (ts_pt > t_step + std::max(dt_min, 1e-12 * dt) && ts_pt < best_t - 1e-12 * dt) {
                best_t = ts_pt;
            }
        }
    }
    for (double t : ts.out_times)
        if (t > t_step + 1e-12 * ts.t_end && t < best_t - 1e-12 * dt) best_t = t;
    return best_t - t_step;
}

} // namespace

// ---------------------------------------------------------------- A-orthonormal POD subspace warm-start

static inline double pod_dot_tile(const double * __restrict__ a, const double * __restrict__ b, int len)
{
    double s = 0.0;
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 8 <= len; i += 8) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i),     _mm256_loadu_pd(b + i),     acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), acc1);
    }
    __m256d sum = _mm256_add_pd(acc0, acc1);
    __m128d lo = _mm256_castpd256_pd128(sum);
    __m128d hi = _mm256_extractf128_pd(sum, 1);
    lo = _mm_add_pd(lo, hi);
    lo = _mm_add_sd(lo, _mm_unpackhi_pd(lo, lo));
    s = _mm_cvtsd_f64(lo);
#endif
    for (; i < len; i++) s += a[i] * b[i];
    return s;
}

static inline void pod_sub_pair_tile(double a, const double * __restrict__ q, const double * __restrict__ aq,
                                     double * __restrict__ vt, double * __restrict__ avt, int len)
{
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d vna = _mm256_set1_pd(-a);
    for (; i + 8 <= len; i += 8) {
        __m256d v0 = _mm256_loadu_pd(vt + i),  v1 = _mm256_loadu_pd(vt + i + 4);
        __m256d a0 = _mm256_loadu_pd(avt + i), a1 = _mm256_loadu_pd(avt + i + 4);
        v0 = _mm256_fmadd_pd(vna, _mm256_loadu_pd(q + i),      v0);
        v1 = _mm256_fmadd_pd(vna, _mm256_loadu_pd(q + i + 4),  v1);
        a0 = _mm256_fmadd_pd(vna, _mm256_loadu_pd(aq + i),     a0);
        a1 = _mm256_fmadd_pd(vna, _mm256_loadu_pd(aq + i + 4), a1);
        _mm256_storeu_pd(vt + i, v0);  _mm256_storeu_pd(vt + i + 4, v1);
        _mm256_storeu_pd(avt + i, a0); _mm256_storeu_pd(avt + i + 4, a1);
    }
#endif
    for (; i < len; i++) {
        vt[i]  -= a * q[i];
        avt[i] -= a * aq[i];
    }
}

static inline void pod_axpy_tile(double c, const double * __restrict__ src, double * __restrict__ dst, int len)
{
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d vc = _mm256_set1_pd(c);
    for (; i + 8 <= len; i += 8) {
        __m256d d0 = _mm256_loadu_pd(dst + i),     d1 = _mm256_loadu_pd(dst + i + 4);
        d0 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(src + i),     d0);
        d1 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(src + i + 4), d1);
        _mm256_storeu_pd(dst + i, d0); _mm256_storeu_pd(dst + i + 4, d1);
    }
#endif
    for (; i < len; i++) dst[i] += c * src[i];
}

static inline void pod_dot4_tile(const double * __restrict__ q0, const double * __restrict__ q1,
                                 const double * __restrict__ q2, const double * __restrict__ q3,
                                 const double * __restrict__ r, int len, double out[4])
{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
    for (; i + 4 <= len; i += 4) {
        __m256d rv = _mm256_loadu_pd(r + i);
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(q0 + i), rv, a0);
        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(q1 + i), rv, a1);
        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(q2 + i), rv, a2);
        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(q3 + i), rv, a3);
    }
    auto hsum = [](__m256d v) -> double {
        __m128d lo = _mm256_castpd256_pd128(v), hi = _mm256_extractf128_pd(v, 1);
        lo = _mm_add_pd(lo, hi);
        lo = _mm_add_sd(lo, _mm_unpackhi_pd(lo, lo));
        return _mm_cvtsd_f64(lo);
    };
    s0 = hsum(a0); s1 = hsum(a1); s2 = hsum(a2); s3 = hsum(a3);
#endif
    for (; i < len; i++) {
        const double ri = r[i];
        s0 += q0[i] * ri; s1 += q1[i] * ri; s2 += q2[i] * ri; s3 += q3[i] * ri;
    }
    out[0] += s0; out[1] += s1; out[2] += s2; out[3] += s3;
}

static inline void pod_axpy4_tile(double c0, double c1, double c2, double c3,
                                  const double * __restrict__ s0, const double * __restrict__ s1,
                                  const double * __restrict__ s2, const double * __restrict__ s3,
                                  double * __restrict__ dst, int len)
{
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d vc0 = _mm256_set1_pd(c0), vc1 = _mm256_set1_pd(c1), vc2 = _mm256_set1_pd(c2), vc3 = _mm256_set1_pd(c3);
    for (; i + 4 <= len; i += 4) {
        __m256d d = _mm256_loadu_pd(dst + i);
        d = _mm256_fmadd_pd(vc0, _mm256_loadu_pd(s0 + i), d);
        d = _mm256_fmadd_pd(vc1, _mm256_loadu_pd(s1 + i), d);
        d = _mm256_fmadd_pd(vc2, _mm256_loadu_pd(s2 + i), d);
        d = _mm256_fmadd_pd(vc3, _mm256_loadu_pd(s3 + i), d);
        _mm256_storeu_pd(dst + i, d);
    }
#endif
    for (; i < len; i++) dst[i] += c0 * s0[i] + c1 * s1[i] + c2 * s2[i] + c3 * s3[i];
}

struct ThermalPodSubspace {
    static constexpr int MAX_CAP = 16;
    static constexpr int BLK = 512;
    int max_dim = 8;
    bool max_dim_from_env = false;
    int step = -1;
    double inv_dt = -1.0;
    int n = 0;
    int count = 0;
    int bad_streak = 0;
    int resets = 0;
    std::vector<Vec> Q, AQ;
    Vec r_proj, delta, v_tmp, Av_tmp;

    void init_from_env()
    {
        if (const char *e = std::getenv("FS_TH_POD_M")) {
            if (*e) {
                max_dim = std::max(0, std::min(MAX_CAP, std::atoi(e)));
                max_dim_from_env = true;
            }
        }
    }

    void clear()
    {
        step = -1;
        inv_dt = -1.0;
        count = 0;
        bad_streak = 0;
    }

    void ensure_valid(int cur_step, double cur_inv_dt, int N)
    {
        if (step != cur_step || n != N ||
            std::fabs(inv_dt - cur_inv_dt) > 1e-13 * std::max(1.0, cur_inv_dt)) {
            clear();
            step = cur_step;
            inv_dt = cur_inv_dt;
            n = N;
        }
    }

    // L1-blocked AVX2 FMA A-orthogonal RHS projection (reads Q once, reads AQ once):
    // c_out[j] = Q_j^T r_in, r_out = r_in - sum_j c_out[j] AQ_j.
    bool project_rhs(const Vec &r_in, Vec &r_out, double &rn_out, double c_out[MAX_CAP], int nt) const
    {
        if (count <= 0 || max_dim <= 0) return false;
        const int k = count;
        const double *rp = r_in.data();
        const double *qptrs[MAX_CAP], *aqptrs[MAX_CAP];
        for (int j = 0; j < k; j++) {
            qptrs[j] = Q[(size_t)j].data();
            aqptrs[j] = AQ[(size_t)j].data();
            c_out[j] = 0.0;
        }
        r_out.resize((size_t)n);
        double *rop = r_out.data();

        const bool par = (nt > 1 && fsspin::threads() >= nt && n >= 4096);
        auto dot_range = [&](int lo, int hi, double *dst) {
            for (int j = 0; j < k; j++) dst[j] = 0.0;
            for (int b = lo; b < hi; b += BLK) {
                const int len = std::min(BLK, hi - b);
                const double *rb = rp + b;
                int j = 0;
                for (; j + 4 <= k; j += 4)
                    pod_dot4_tile(qptrs[j] + b, qptrs[j + 1] + b, qptrs[j + 2] + b, qptrs[j + 3] + b, rb, len, dst + j);
                for (; j < k; j++) dst[j] += pod_dot_tile(qptrs[j] + b, rb, len);
            }
        };
        if (par) {
            alignas(64) double tacc[64][MAX_CAP] = {};
            auto dot_w = [&](int tid) {
                const int lo = (int)((long long)n * tid / nt);
                const int hi = (int)((long long)n * (tid + 1) / nt);
                dot_range(lo, hi, tacc[tid]);
            };
            fsspin::pfor(nt, dot_w);
            for (int t = 0; t < nt; t++)
                for (int j = 0; j < k; j++) c_out[j] += tacc[t][j];
        } else {
            dot_range(0, n, c_out);
        }

        auto upd_range = [&](int lo, int hi) -> double {
            double s = 0.0;
            for (int b = lo; b < hi; b += BLK) {
                const int len = std::min(BLK, hi - b);
                double *rob = rop + b;
                std::memcpy(rob, rp + b, (size_t)len * sizeof(double));
                int j = 0;
                for (; j + 4 <= k; j += 4)
                    pod_axpy4_tile(-c_out[j], -c_out[j + 1], -c_out[j + 2], -c_out[j + 3],
                                   aqptrs[j] + b, aqptrs[j + 1] + b, aqptrs[j + 2] + b, aqptrs[j + 3] + b, rob, len);
                for (; j < k; j++) {
                    if (c_out[j] != 0.0) pod_axpy_tile(-c_out[j], aqptrs[j] + b, rob, len);
                }
                s += pod_dot_tile(rob, rob, len);
            }
            return s;
        };
        double rr = 0.0;
        if (par) {
            fsspin::RedSlot racc[64] = {};
            auto upd_w = [&](int tid) {
                const int lo = (int)((long long)n * tid / nt);
                const int hi = (int)((long long)n * (tid + 1) / nt);
                racc[tid].v[0] = upd_range(lo, hi);
            };
            fsspin::pfor(nt, upd_w);
            for (int t = 0; t < nt; t++) rr += racc[t].v[0];
        } else {
            rr = upd_range(0, n);
        }
        rn_out = std::sqrt(rr);
        return true;
    }

    // Fused reconstruction: v = (sol ? *sol : 0) + sum_j c[j] Q_j. Without fx, dst = v; with fx, dst += v on the DOFs that are not fixed.
    void reconstruct(const double c[MAX_CAP], int k, const Vec *sol_opt, Vec &dst, const char *fx, int nt) const
    {
        dst.resize((size_t)n);
        double *dp = dst.data();
        const double *sp = sol_opt ? sol_opt->data() : nullptr;
        const double *qptrs[MAX_CAP];
        for (int j = 0; j < k; j++) qptrs[j] = Q[(size_t)j].data();

        auto rec_range = [&](int lo, int hi) {
            alignas(32) double tmp[BLK];
            for (int b = lo; b < hi; b += BLK) {
                const int len = std::min(BLK, hi - b);
                double *buf = fx ? tmp : (dp + b);
                if (sp) std::memcpy(buf, sp + b, (size_t)len * sizeof(double));
                else    std::memset(buf, 0, (size_t)len * sizeof(double));
                int j = 0;
                for (; j + 4 <= k; j += 4)
                    pod_axpy4_tile(c[j], c[j + 1], c[j + 2], c[j + 3],
                                   qptrs[j] + b, qptrs[j + 1] + b, qptrs[j + 2] + b, qptrs[j + 3] + b, buf, len);
                for (; j < k; j++) {
                    if (c[j] != 0.0) pod_axpy_tile(c[j], qptrs[j] + b, buf, len);
                }
                if (fx) {
                    double *db = dp + b;
                    const char *fxb = fx + b;
                    for (int i = 0; i < len; i++) if (!fxb[i]) db[i] += buf[i];
                }
            }
        };
        const bool par = (nt > 1 && fsspin::threads() >= nt && n >= 4096);
        if (par) {
            auto rec_w = [&](int tid) {
                const int lo = (int)((long long)n * tid / nt);
                const int hi = (int)((long long)n * (tid + 1) / nt);
                rec_range(lo, hi);
            };
            fsspin::pfor(nt, rec_w);
        } else {
            rec_range(0, n);
        }
    }

    // Add v with A*v = rhs - r_final to A-orthonormal basis (frozen once count == max_dim).
    void add_from_residual(const Vec &v, const Vec &rhs, const Vec &r_final, int nt)
    {
        if (max_dim <= 0 || count >= max_dim || (int)v.size() != n) return;
        v_tmp.resize((size_t)n);
        Av_tmp.resize((size_t)n);
        const double *vp = v.data(), *rhsp = rhs.data(), *rfp = r_final.data();
        double *vt = v_tmp.data(), *avt = Av_tmp.data();
        const bool par = (nt > 1 && fsspin::threads() >= nt && n >= 4096);

        const double *qptrs[MAX_CAP], *aqptrs[MAX_CAP];
        int na = 0;
        for (int j = 0; j < count; j++) {
            qptrs[na] = Q[(size_t)j].data();
            aqptrs[na] = AQ[(size_t)j].data();
            na++;
        }

        // Fused init (vt = v, avt = rhs - r_final, raw_nrm2 = v^T Av) + pass-0 dots a[j] = Q_j^T avt in 1 pfor!
        double raw_nrm2 = 0.0;
        double a[MAX_CAP] = {};
        auto init_dot_range = [&](int lo, int hi, double *dst_a) -> double {
            for (int j = 0; j < na; j++) dst_a[j] = 0.0;
            double rs = 0.0;
            for (int b = lo; b < hi; b += BLK) {
                const int len = std::min(BLK, hi - b);
                double *vb = vt + b, *avb = avt + b;
                const double *vpb = vp + b, *rhb = rhsp + b, *rfb = rfp + b;
                for (int i = 0; i < len; i++) {
                    const double vi = vpb[i];
                    const double avi = rhb[i] - rfb[i];
                    vb[i] = vi;
                    avb[i] = avi;
                    rs += vi * avi;
                }
                for (int j = 0; j < na; j++) dst_a[j] += pod_dot_tile(qptrs[j] + b, avb, len);
            }
            return rs;
        };
        if (par) {
            alignas(64) double tacc[64][MAX_CAP + 1] = {};
            auto init_w = [&](int tid) {
                const int lo = (int)((long long)n * tid / nt);
                const int hi = (int)((long long)n * (tid + 1) / nt);
                tacc[tid][MAX_CAP] = init_dot_range(lo, hi, tacc[tid]);
            };
            fsspin::pfor(nt, init_w);
            for (int t = 0; t < nt; t++) {
                raw_nrm2 += tacc[t][MAX_CAP];
                for (int j = 0; j < na; j++) a[j] += tacc[t][j];
            }
        } else {
            raw_nrm2 = init_dot_range(0, n, a);
        }
        if (!(raw_nrm2 > 1e-30) || !std::isfinite(raw_nrm2)) return;

        double nrm2 = raw_nrm2;
        if (na > 0) {
            for (int pass = 0; pass < 2; pass++) {
                if (pass > 0) {
                    for (int j = 0; j < na; j++) a[j] = 0.0;
                    auto dot_range = [&](int lo, int hi, double *dst) {
                        for (int j = 0; j < na; j++) dst[j] = 0.0;
                        for (int b = lo; b < hi; b += BLK) {
                            const int len = std::min(BLK, hi - b);
                            const double *avb = avt + b;
                            for (int j = 0; j < na; j++) dst[j] += pod_dot_tile(qptrs[j] + b, avb, len);
                        }
                    };
                    if (par) {
                        alignas(64) double tacc[64][MAX_CAP] = {};
                        auto dot_w = [&](int tid) {
                            const int lo = (int)((long long)n * tid / nt);
                            const int hi = (int)((long long)n * (tid + 1) / nt);
                            dot_range(lo, hi, tacc[tid]);
                        };
                        fsspin::pfor(nt, dot_w);
                        for (int t = 0; t < nt; t++)
                            for (int j = 0; j < na; j++) a[j] += tacc[t][j];
                    } else {
                        dot_range(0, n, a);
                    }
                }
                const double prev_nrm2 = nrm2;
                auto sub_range = [&](int lo, int hi) -> double {
                    double s = 0.0;
                    for (int b = lo; b < hi; b += BLK) {
                        const int len = std::min(BLK, hi - b);
                        double *vb = vt + b, *avb = avt + b;
                        for (int j = 0; j < na; j++) {
                            if (a[j] != 0.0) pod_sub_pair_tile(a[j], qptrs[j] + b, aqptrs[j] + b, vb, avb, len);
                        }
                        s += pod_dot_tile(vb, avb, len);
                    }
                    return s;
                };
                nrm2 = 0.0;
                if (par) {
                    fsspin::RedSlot racc[64] = {};
                    auto sub_w = [&](int tid) {
                        const int lo = (int)((long long)n * tid / nt);
                        const int hi = (int)((long long)n * (tid + 1) / nt);
                        racc[tid].v[0] = sub_range(lo, hi);
                    };
                    fsspin::pfor(nt, sub_w);
                    for (int t = 0; t < nt; t++) nrm2 += racc[t].v[0];
                } else {
                    nrm2 = sub_range(0, n);
                }
                if (!(nrm2 > 1e-8 * raw_nrm2) || !(nrm2 > 1e-30) || !std::isfinite(nrm2)) return;
                if (nrm2 >= 0.25 * prev_nrm2) break; // Kahan-Parlett: already well-orthogonalized
            }
        }

        const int slot = count++;
        if ((int)Q.size() < count) { Q.resize((size_t)count); AQ.resize((size_t)count); }
        Q[(size_t)slot].resize((size_t)n);
        AQ[(size_t)slot].resize((size_t)n);
        double *qs = Q[(size_t)slot].data(), *aqs = AQ[(size_t)slot].data();
        const double inv_n = 1.0 / std::sqrt(nrm2);
        if (par) {
            auto norm_w = [&](int tid) {
                const int lo = (int)((long long)n * tid / nt);
                const int hi = (int)((long long)n * (tid + 1) / nt);
                for (int i = lo; i < hi; i++) {
                    qs[i] = inv_n * vt[i];
                    aqs[i] = inv_n * avt[i];
                }
            };
            fsspin::pfor(nt, norm_w);
        } else {
            for (int i = 0; i < n; i++) {
                qs[i] = inv_n * vt[i];
                aqs[i] = inv_n * avt[i];
            }
        }
    }
};

// ---------------------------------------------------------------- solve_thermal

ThermalSolveOut solve_thermal(const Model &m, const ThermalSolveOpts &opt)
{
    const double t_all0 = th_now();
    ThermalSolveOut out;
    const size_t ns = m.thermal_steps.size();
    if (opt.keep_steps) {
        out.T.resize(ns);
        out.hfl.resize(ns);
    }
    Vec hfl_s; // the step's HFL when the steps are streamed (opt.keep_steps == false)
    out.rel_res.assign(ns, 0.0);
    out.incs_per_step.assign(ns, 0);
    out.cutbacks_per_step.assign(ns, 0);
    out.newton_per_step.assign(ns, 0);
    out.krylov_per_step.assign(ns, 0);
    if (ns == 0) { out.t_total = th_now() - t_all0; return out; }

    ThermalProblem prob(m, opt.free_geometry);
    prob.want_device(opt.device);
    out.gap_area = prob.gap_area;
    KrylovWorkspace kws;
    kws.profile = prob.prof_en;
    ThermalPodSubspace pod;
    ThermalFactor own;
    bool alone = false; // a solve stood still and the factor was no help
    pod.init_from_env();
    int pred_order = 4; // 0 = const, 1 = linear, 2 = quadratic, 3 = cubic variable-dt, 4 = quartic const-dt
    if (const char *ep = std::getenv("FS_TH_PRED")) if (*ep) pred_order = std::max(0, std::min(4, std::atoi(ep)));
    int kry_mode = 0; // 0 = auto (PCG when linear SPD precond, else FCG), 1 = force PCG, 2 = force FCG
    if (const char *ek = std::getenv("FS_TH_KRYLOV")) {
        if (*ek == 'p' || *ek == 'P' || *ek == '1') kry_mode = 1;
        else if (*ek == 'f' || *ek == 'F' || *ek == '2') kry_mode = 2;
    }

    Vec T_prev = m.T_init;
    // The older temperatures feed only the transient predictor: an all-steady run never reads them, so it keeps none
    bool any_transient = false;
    for (const auto &st : m.thermal_steps) any_transient |= !st.steady_state;
    Vec T_prev_prev = any_transient ? T_prev : Vec();
    Vec T_prev3 = any_transient ? T_prev : Vec();
    Vec T_prev4 = any_transient ? T_prev : Vec();
    Vec T_prev5 = any_transient ? T_prev : Vec();
    double dt_prev = 0.0;
    double dt_prev2 = 0.0;
    double dt_prev3 = 0.0;
    double dt_prev4 = 0.0;
    bool has_prev_step_vel = false;
    bool has_prev2_step = false;
    bool has_prev3_step = false;
    bool has_prev4_step = false;

    Vec T_cur((size_t)m.n_nodes, 0.0);
    Vec T_trial((size_t)m.n_nodes, 0.0);
    Vec T_prev_eff((size_t)m.n_nodes, 0.0);
    Vec T_bc_vec((size_t)m.n_nodes, 0.0);
    Vec f_int, f_ext, res, dT;

    for (size_t s = 0; s < ns; s++) {
        prob.begin_step((int)s);
        T_bc_vec.assign((size_t)m.n_nodes, 0.0);
        pod.clear();
        pod.resets = 0;
        if (!pod.max_dim_from_env) pod.max_dim = 4;
        const auto &ts = m.thermal_steps[s];
        if (!prob.step_linear) out.any_nonlinear = true;
        if (!ts.steady_state) out.all_steady = false;

        // If steady-state with *RADIATE and T_prev sits at absolute zero (e.g., no *INITIAL CONDITIONS),
        // seed free nodes to an average sink/BC temperature so initial radiation tangent is positive.
        if (ts.steady_state && !prob.rads.empty() && s == 0 && !m.has_init_temp) {
            double tsum = 0.0;
            int tcnt = 0;
            for (const auto &pr : prob.rads) { tsum += pr.t_sink0; tcnt++; }
            for (int i = 0; i < m.n_nodes; i++) if (ts.fixed[(size_t)i]) { tsum += ts.T_bc[(size_t)i]; tcnt++; }
            const double seed = (tcnt > 0) ? (tsum / tcnt) : (m.abs_zero + 300.0);
            if (seed > m.abs_zero + 1e-6) {
                for (int i = 0; i < m.n_nodes; i++) if (!ts.fixed[(size_t)i]) T_prev[(size_t)i] = seed;
            }
        }

        const double t_end = (ts.t_end > 0.0) ? ts.t_end : 1.0;
        const double dt_min = (ts.dt_min > 0.0) ? ts.dt_min : (1e-5 * t_end);
        const double dt_max = (ts.dt_max > 0.0) ? ts.dt_max : t_end;
        double t_step = 0.0;
        double dt = ts.steady_state ? t_end : std::min(ts.dt0 > 0.0 ? ts.dt0 : t_end, t_end);
        double step_rel_res = 0.0;
        int inc = 0, n_out = 0; // result times passed
        int last_inc_krylov = 0;
        int last_inc_newton = 0;
        int last_al_iters = 1;
        bool had_cutback = false;
        bool step_qn_tan_valid = false;
        double qn_cum_dT = 0.0;
        has_prev_step_vel = false;
        has_prev2_step = false;
        has_prev3_step = false;
        has_prev4_step = false;
        dt_prev = 0.0;
        dt_prev2 = 0.0;
        dt_prev3 = 0.0;
        dt_prev4 = 0.0;

        ThermalTangentOp Aop(prob, false);
        ThermalTangentOp Aop_sym(prob, true);
        ThermalPmgOp Mop(prob);

        // When the hierarchy stands still, the factor takes over for this solve and the ones after it. It is made again when the
        // tangent has moved too far from it. false: no factor, or it did not get there; x then holds what there is.
        const int most_its = 200;
        auto by_factor = [&](const LinOp &A, bool sym, const Vec &b, Vec &x, KrylovOpts k, KrylovResult &r) -> bool {
            const int before = r.iters;
            for (int go = 0; go < 2 && !own.refused; go++) {
                if (go || !own.on()) {
                    const double t0 = th_now();
                    if (!own.make(prob)) break;
                    if (opt.verbose) std::fprintf(stderr, "  [heat] %d iterations did not do: factor of %d unknowns, %.1f M entries, %.3f s\n", before, own.n, 1e-6 * (double)own.L.nnz(), th_now() - t0);
                    go = 1;
                }
                k.maxiter = 30;
                k.use_initial_guess = x.size() == (size_t)m.n_nodes && !has_nonfinite(x);
                if (!k.use_initial_guess) x.assign((size_t)m.n_nodes, 0.0);
                const int it0 = r.iters;
                r = sym ? fcg(A, &own, b, x, k, prob.fcg_m_trunc) : fgmres(A, &own, b, x, k);
                r.iters += it0;
                if (r.converged) return true;
            }
            alone = true;
            return false;
        };

        // At flat elements a small residual can hide a wrong temperature: once a solve has stood still, every solve and every step after it
        // has to get a hundred times lower, with the factor or without.
        auto need = [&] { return alone || own.on() ? 0.01 * opt.tol : opt.tol; };

        // No factor, or it did not do: the solve goes on by itself. Each round starts from the true residual, and only a round with nothing
        // left to do counts. If that is not reached the step ends with an error, never with these temperatures.
        auto by_itself = [&](const LinOp &A, const LinOp &M, bool cg, const Vec &b, Vec &x, KrylovOpts k, KrylovResult &r) {
            const int before = r.iters;
            if (r.breakdown) cg = false;
            k.tol = std::min(k.tol, need());
            k.maxiter = opt.max_krylov;
            for (int go = 0; go < 5; go++) {
                k.use_initial_guess = x.size() == (size_t)m.n_nodes && !has_nonfinite(x);
                if (!k.use_initial_guess) x.assign((size_t)m.n_nodes, 0.0);
                const int it0 = r.iters;
                r = cg ? fcg(A, &M, b, x, k, prob.fcg_m_trunc) : fgmres(A, &M, b, x, k);
                const bool done = r.converged && r.iters == 0;
                if (r.breakdown) cg = false;
                r.iters += it0;
                r.converged = done;
                if (done) break;
            }
            if (opt.verbose) std::fprintf(stderr, "  [heat] no factor: %d iterations more, residual %.1e of %.1e wanted: %s\n", r.iters - before, r.rel_res, k.tol, r.converged ? "reached" : "NOT reached");
        };

        const bool step_can_pod = (!ts.steady_state || !prob.ties.empty()) &&
            prob.step_linear && prob.step_symmetric && !prob.step_has_film_amp && pod.max_dim > 0;

        // Solve A * dT = res_in for linear symmetric SPD systems with optional POD warm-start + PCG/FCG + FGMRES fallback.
        // If T_upd != nullptr, fuses T_upd += dT (skipping fixed DOFs) directly into POD reconstruction!
        auto solve_linear_spd = [&](const Vec &res_in, double r_in_norm, double tol, double ref_norm,
                                    bool allow_precond_rebuild, bool &precond_rebuilt_this_inc,
                                    Vec *T_upd = nullptr, const char *fx_upd = nullptr) -> KrylovResult {
            const double tk0 = th_now();
            const bool use_pcg = (kry_mode == 1) || (kry_mode == 0 && prob.is_precond_linear_spd());
            if (alone || own.on()) tol = std::min(tol, need());
            bool used_proj = false;
            int proj_k = 0;
            double proj_c[ThermalPodSubspace::MAX_CAP] = {};
            // Pure FP32 Jacobi-PCG (mass-dominated, no coarse level) converges in a few cheap iterations, so FP64 POD
            // projection/reconstruction plus the FP64 outer-residual fill checks cost more than they save.
            // Keep POD for PMG-preconditioned solves, and honour an explicit FS_TH_POD_M override.
            const bool jacobi_only = prob.allow_f32_ir && prob.use_f32_pmg() && kry_mode == 0 &&
                                     prob.mass_skip_coarse && prob.mass_cheb_deg <= 1;
            const bool pod_on = step_can_pod && (pod.max_dim_from_env || !jacobi_only);
            if (pod_on) {
                if (pod.bad_streak >= 2 && pod.resets < 4) {
                    pod.clear();
                    pod.resets++;
                }
                if (pod.bad_streak < 3) {
                pod.ensure_valid(prob.cur_step, prob.cur_inv_dt, m.n_nodes);
                if (pod.count > 0) {
                    double rn_proj = 0.0;
                    proj_k = pod.count;
                    if (pod.project_rhs(res_in, pod.r_proj, rn_proj, proj_c, prob.nt) &&
                        std::isfinite(rn_proj) && rn_proj <= 1e6 * std::max(r_in_norm, 1e-30)) {
                        used_proj = true;
                        if (rn_proj > 0.80 * r_in_norm) pod.bad_streak++;
                        else pod.bad_streak = 0;
                        const double rel_proj = (rn_proj == 0.0) ? 0.0 : (rn_proj / ref_norm);
                        if (rel_proj <= tol) {
                            if (T_upd) pod.reconstruct(proj_c, proj_k, nullptr, *T_upd, fx_upd, prob.nt);
                            else       pod.reconstruct(proj_c, proj_k, nullptr, dT, nullptr, prob.nt);
                            KrylovResult kr;
                            kr.iters = 0;
                            kr.final_res = rn_proj;
                            kr.rel_res = rel_proj;
                            kr.converged = true;
                            prob.t_krylov += th_now() - tk0;
                            return kr;
                        }
                    } else {
                        pod.clear();
                    }
                }
                }
            }

            const Vec &rhs = used_proj ? pod.r_proj : res_in;
            Vec &sol = used_proj ? pod.delta : dT;

            KrylovOpts ko;
            ko.tol = tol;
            ko.ref_norm = ref_norm;
            ko.maxiter = opt.max_krylov;
            ko.restart = opt.fgmres_restart;
            ko.ws = &kws;

            KrylovResult kr;
            bool cg_clean = true, done = false;
            if (own.on()) { sol.assign((size_t)m.n_nodes, 0.0); done = by_factor(Aop, true, rhs, sol, ko, kr); }
            else if (!own.refused) ko.maxiter = std::min(ko.maxiter, most_its);
            if (done) {
            } else if (prob.allow_f32_ir && prob.use_f32_pmg() && kry_mode == 0) {
                const bool skip_outer = (!pod_on || pod.count >= pod.max_dim || pod.bad_streak >= 3);
                kr = prob.solve_sym_f32_ir(rhs, sol, ko.tol, ko.ref_norm, ko.maxiter, false, &kws, skip_outer);
                if (kr.breakdown || (!kr.converged && (own.refused || kr.iters < most_its))) {
                    const int it0 = kr.iters;
                    ko.use_initial_guess = !has_nonfinite(sol);
                    if (!ko.use_initial_guess) sol.assign((size_t)m.n_nodes, 0.0);
                    kr = fcg(Aop, &Mop, rhs, sol, ko, prob.fcg_m_trunc);
                    kr.iters += it0;
                }
            } else if (use_pcg) {
                sol.assign((size_t)m.n_nodes, 0.0);
                kr = pcg(Aop, &Mop, rhs, sol, ko);
                if (kr.breakdown || !kr.converged) {
                    const int it0 = kr.iters;
                    ko.use_initial_guess = !has_nonfinite(sol);
                    if (!ko.use_initial_guess) sol.assign((size_t)m.n_nodes, 0.0);
                    kr = fcg(Aop, &Mop, rhs, sol, ko, prob.fcg_m_trunc);
                    kr.iters += it0;
                }
            } else {
                sol.assign((size_t)m.n_nodes, 0.0);
                kr = fcg(Aop, &Mop, rhs, sol, ko, prob.fcg_m_trunc);
            }
            if (!kr.converged) { ko.tol = std::min(ko.tol, 0.01 * opt.tol); by_factor(Aop, true, rhs, sol, ko, kr); }
            ko.maxiter = opt.max_krylov;
            if (kr.breakdown || (!kr.converged && kr.rel_res > 0.5) || (!kr.converged && !allow_precond_rebuild)) {
                if (allow_precond_rebuild && !precond_rebuilt_this_inc) {
                    prob.build_or_refresh_precond(true, true);
                    precond_rebuilt_this_inc = true;
                }
                const int it0 = kr.iters;
                ko.use_initial_guess = !has_nonfinite(sol);
                if (!ko.use_initial_guess) sol.assign((size_t)m.n_nodes, 0.0);
                kr = fgmres(Aop, &Mop, rhs, sol, ko);
                kr.iters += it0;
                cg_clean = false;
            }
            if (!kr.converged) { by_itself(Aop, Mop, true, rhs, sol, ko, kr); cg_clean = false; }
            if (used_proj) {
                if (T_upd) pod.reconstruct(proj_c, proj_k, &sol, *T_upd, fx_upd, prob.nt);
                else       pod.reconstruct(proj_c, proj_k, &sol, dT, nullptr, prob.nt);
            } else if (T_upd) {
                double *tp = T_upd->data();
                const double *sp = sol.data();
                auto upd = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t i = lo; i < hi; i++) if (!fx_upd[i]) tp[i] += sp[i];
                };
                if (prob.nt > 1 && fsspin::threads() >= prob.nt && m.n_nodes >= 8192) fsspin::prange(m.n_nodes, upd);
                else upd(0, m.n_nodes);
            }
            if (pod_on && cg_clean && kr.iters >= 1 && pod.count < pod.max_dim && pod.bad_streak < 3 && !has_nonfinite(sol)) {
                pod.add_from_residual(sol, rhs, kws.r, prob.nt);
            }
            prob.t_krylov += th_now() - tk0;
            return kr;
        };

        while (t_step < t_end - 1e-12 * t_end) {
            if (inc >= ts.max_inc && !ts.steady_state)
                fail("thermal step " + std::to_string(s + 1) + ": exceeded INC=" + std::to_string(ts.max_inc) + ": raise INC on *STEP, or allow longer time steps");

            double dt_try = std::min(dt, t_end - t_step);
            bool snapped = false;
            if (!ts.steady_state && !ts.direct) {
                const double dt_snap = snap_to_amplitude_breakpoint(m, ts, t_step, dt_try, dt_min);
                if (dt_snap < dt_try - 1e-12 * dt_try) { dt_try = dt_snap; snapped = true; }
            }
            const double t_new = std::min(t_end, t_step + dt_try);
            const double dt_eff = ts.steady_state ? 0.0 : (t_new - t_step);

            if (opt.links && prob.set_links(heat_links_at(*opt.links, s, t_new, ts.steady_state))) {
                pod.clear();
                step_qn_tan_valid = false;
            }

            // Evaluate prescribed BCs at t_new and construct T_prev_eff + initial predictor (parallelized)
            prob.eval_T_bc(t_new, T_bc_vec);
            const bool par_vec = (prob.nt > 1 && fsspin::threads() >= 2 && m.n_nodes >= 8192);
            const char *fxp = ts.fixed.data();
            const double *Tbcp = T_bc_vec.data();
            const double *Tpp = T_prev.data();
            double *Tpep = T_prev_eff.data();
            double *Tcurp = T_cur.data();
            // Largest change of the temperature of a free node in this increment
            auto max_dT_free = [&]() {
                double mx = 0.0;
                if (par_vec) {
                    fsspin::RedSlot macc[64] = {};
                    const int nt_m = prob.nt;
                    auto m_w = [&](int tid) {
                        const int lo = prob.nlo[(size_t)tid], hi = prob.nlo[(size_t)tid + 1];
                        double lm = 0.0;
                        for (int i = lo; i < hi; i++) {
                            if (!fxp[i]) {
                                const double d = std::fabs(Tcurp[i] - Tpp[i]);
                                if (d > lm) lm = d;
                            }
                        }
                        macc[tid].v[0] = lm;
                    };
                    fsspin::pfor(nt_m, m_w);
                    for (int t = 0; t < nt_m; t++) if (macc[t].v[0] > mx) mx = macc[t].v[0];
                } else {
                    for (int i = 0; i < m.n_nodes; i++) {
                        if (!fxp[i]) mx = std::max(mx, std::fabs(Tcurp[i] - Tpp[i]));
                    }
                }
                return mx;
            };
            // Detect amplitude slope kink right at t_step so higher-order predictor doesn't overshoot a breakpoint
            bool amp_kink_here = false;
            if (!ts.steady_state && m.has_amplitude && t_step > 0.0) {
                const double ktol = 1e-9 * std::max(t_end, 1.0);
                for (const auto &amp : m.amplitudes) {
                    for (size_t pi = 1; pi + 1 < amp.pts.size(); pi++) {
                        const double ts_pt = amp.total_time ? (amp.pts[pi].first - ts.t0) : amp.pts[pi].first;
                        if (std::fabs(ts_pt - t_step) <= ktol) { amp_kink_here = true; break; }
                    }
                    if (amp_kink_here) break;
                }
            }
            if (amp_kink_here) {
                has_prev_step_vel = false;
                has_prev2_step = false;
                has_prev3_step = false;
                has_prev4_step = false;
                pod.clear();
            }
            const bool const_dt4 = (has_prev4_step && dt_eff > 0.0 &&
                std::fabs(dt_eff - dt_prev) <= 1e-9 * dt_eff &&
                std::fabs(dt_prev - dt_prev2) <= 1e-9 * dt_eff &&
                std::fabs(dt_prev2 - dt_prev3) <= 1e-9 * dt_eff &&
                std::fabs(dt_prev3 - dt_prev4) <= 1e-9 * dt_eff);
            // Predictor: tp(i) on the free nodes, the old temperature where tp falls to t_floor, the prescribed one on the fixed nodes
            const double t_floor = prob.rads.empty() ? -1e300 : (m.abs_zero + 1.0);
            auto predict = [&](auto tp_of) {
                auto fn = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t i = lo; i < hi; i++) {
                        if (fxp[i]) {
                            Tpep[i] = Tbcp[i];
                            Tcurp[i] = Tbcp[i];
                        } else {
                            Tpep[i] = Tpp[i];
                            const double tp = tp_of(i);
                            Tcurp[i] = (tp > t_floor) ? tp : Tpp[i];
                        }
                    }
                };
                if (par_vec) fsspin::prange(m.n_nodes, fn); else fn(0, m.n_nodes);
            };
            if (!ts.steady_state && pred_order >= 4 && const_dt4) {
                const double *Tp2 = T_prev_prev.data(), *Tp3 = T_prev3.data(), *Tp4 = T_prev4.data(), *Tp5 = T_prev5.data();
                predict([=](std::ptrdiff_t i) { return 5.0 * Tpp[i] - 10.0 * Tp2[i] + 10.0 * Tp3[i] - 5.0 * Tp4[i] + Tp5[i]; });
            } else if (!ts.steady_state && pred_order >= 3 && has_prev3_step && dt_prev > 0.0 && dt_prev2 > 0.0 && dt_prev3 > 0.0 &&
                dt_eff <= 1.5 * dt_prev && dt_prev <= 1.5 * dt_prev2 && dt_prev2 <= 1.5 * dt_prev3) {
                const double h0 = dt_eff, h1 = dt_prev, h2 = dt_prev2, h3 = dt_prev3;
                const double h01 = h0 + h1, h12 = h1 + h2, h23 = h2 + h3;
                const double h012 = h01 + h2, h123 = h12 + h3, h0123 = h012 + h3;
                const double w0 =  (h01 * h012 * h0123) / (h1 * h12 * h123);
                const double w1 = -(h0  * h012 * h0123) / (h1 * h2  * h23);
                const double w2 =  (h0  * h01  * h0123) / (h12 * h2 * h3);
                const double w3 = -(h0  * h01  * h012)  / (h123 * h23 * h3);
                const double *Tp2 = T_prev_prev.data(), *Tp3 = T_prev3.data(), *Tp4 = T_prev4.data();
                predict([=](std::ptrdiff_t i) { return w0 * Tpp[i] + w1 * Tp2[i] + w2 * Tp3[i] + w3 * Tp4[i]; });
            } else if (!ts.steady_state && pred_order >= 2 && has_prev2_step && dt_prev > 0.0 && dt_prev2 > 0.0 &&
                dt_eff <= 2.5 * dt_prev && dt_prev <= 2.5 * dt_prev2) {
                const double h0 = dt_eff, h1 = dt_prev, h2 = dt_prev2;
                const double w0 = (h0 + h1) * (h0 + h1 + h2) / (h1 * (h1 + h2));
                const double w1 = -h0 * (h0 + h1 + h2) / (h1 * h2);
                const double w2 = h0 * (h0 + h1) / (h2 * (h1 + h2));
                const double *Tp2 = T_prev_prev.data(), *Tp3 = T_prev3.data();
                predict([=](std::ptrdiff_t i) { return w0 * Tpp[i] + w1 * Tp2[i] + w2 * Tp3[i]; });
            } else if (!ts.steady_state && pred_order >= 1 && has_prev_step_vel && dt_prev > 0.0) {
                const double rdt = std::min(2.0, dt_eff / dt_prev);
                const double *Tp2 = T_prev_prev.data();
                predict([=](std::ptrdiff_t i) { return Tpp[i] + rdt * (Tpp[i] - Tp2[i]); });
            } else {
                auto fn = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t i = lo; i < hi; i++) {
                        const double v = fxp[i] ? Tbcp[i] : Tpp[i];
                        Tpep[i] = v;
                        Tcurp[i] = v;
                    }
                };
                if (par_vec) fsspin::prange(m.n_nodes, fn); else fn(0, m.n_nodes);
            }

            prob.bump_tpp_epoch();
            prob.tie_lam = prob.tie_lam_committed;
            bool converged = false;
            bool early_deltmx = false;
            double early_max_dT = 0.0;
            int inc_newton = 0;
            double inc_rel_res = 0.0;

            if (prob.step_linear && prob.ties.empty()) {
                // Fast linear single-solve path (exact 1 Newton step, with POD warm-start for repeated solves!)
                double f_ref = 1.0, r0 = 0.0;
                prob.eval_residual(T_cur, T_prev_eff, t_new, dt_eff, f_int, f_ext, res, f_ref, &r0);
                inc_rel_res = (r0 == 0.0) ? 0.0 : (r0 / f_ref);
                if (inc_rel_res > need()) {
                    prob.update_tangent(T_cur, T_prev_eff, t_new, dt_eff);
                    prob.build_or_refresh_precond();

                    bool dummy_pre = true;
                    KrylovResult kr = solve_linear_spd(res, r0, opt.tol, f_ref, false, dummy_pre, &T_cur, fxp);
                    out.krylov_per_step[s] += kr.iters;
                    out.total_krylov += kr.iters;
                    inc_newton = 1;
                    out.newton_per_step[s] += 1;
                    out.total_newton += 1;
                    inc_rel_res = kr.rel_res;
                    converged = kr.converged;
                } else {
                    converged = true;
                }
            } else {
                // General nonlinear / AL-*TIE Newton-Raphson loop
                const int max_al = prob.ties.empty() ? 1 : 40;
                double T_scale = 1.0;
                for (double tv : T_cur) T_scale = std::max(T_scale, std::fabs(tv));
                for (int i : prob.fixed_nodes) T_scale = std::max(T_scale, std::fabs(T_bc_vec[(size_t)i]));

                double f_ref_inc = 0.0;
                double prev_mg = 1e300;
                bool tight = false; // the gap does not halve from pass to pass: loose solves would never close it
                for (int al = 0; al < max_al; al++) {
                    bool newton_ok = false;
                    // Inexact AL-*TIE: loose linear solve on early steady AL iterations, tightening to opt.tol as gap shrinks
                    double al_lin_tol = opt.tol;
                    if (prob.step_linear && !prob.ties.empty() && ts.steady_state) {
                        if (al == 0) al_lin_tol = (inc == 0 || last_al_iters > 1) ? std::max(opt.tol, 1e-3) : opt.tol;
                        else al_lin_tol = std::clamp(0.05 * prev_mg / std::max(T_scale, 1.0), opt.tol, 1e-3);
                    }
                    if (alone || own.on() || tight) al_lin_tol = need();
                    EisenstatWalker ew;
                    ew.eta_max = prob.step_linear ? al_lin_tol : std::max(opt.tol, 0.05);
                    ew.reset(prob.step_linear ? al_lin_tol : std::max(opt.tol, 0.01));
                    bool precond_rebuilt_this_inc = false;
                    bool tangent_fresh = false;
                    int last_krylov_iters = 0;
                    double prev_rn = 1e300;
                    double prev_alpha = 1.0;
                    bool have_res = false;
                    double cached_f_ref = 1.0;
                    double cached_rn = 0.0;

                    for (int it = 0; it < opt.max_newton; it++) {
                        double f_ref = cached_f_ref;
                        double rn = cached_rn;
                        if (!have_res) {
                            prob.eval_residual(T_cur, T_prev_eff, t_new, dt_eff, f_int, f_ext, res, f_ref, &rn);
                            f_ref_inc = std::max(f_ref_inc, f_ref);
                        } else {
                            f_ref_inc = std::max(f_ref_inc, f_ref);
                            have_res = false;
                        }
                        inc_rel_res = (rn == 0.0) ? 0.0 : (rn / std::max(f_ref_inc, 1e-30));
                        const double nwt_stop = prob.step_linear ? al_lin_tol : need();
                        if (inc_rel_res <= nwt_stop && (it > 0 || prob.step_linear || inc_rel_res <= 1e-12)) {
                            newton_ok = true;
                            break;
                        }

                        // On nonlinear transient steps (where K'(T) is small vs K + (1/dt)M),
                        // symmetric quasi-Newton tangent + FP32 PCG/FCG preserves exact residual convergence
                        // while avoiding FGMRES orth & S4 matvec/assembly overhead!
                        const bool want_sym_qn = (prob.allow_sym_qn && !prob.step_linear && !prob.step_symmetric &&
                                                  !ts.steady_state && prob.gaps.empty() && it < 4);

                        // Refresh tangent (reuse QN tangent across increments while T drift & Newton/Krylov stay healthy!)
                        const bool can_reuse_qn_inc = (!prob.step_linear && it == 0 && want_sym_qn && step_qn_tan_valid &&
                                                       !had_cutback && !prob.step_has_film_amp && !prob.has_dyn_rad_eps &&
                                                       prob.sym_diag_has_M == (!prob.step_steady && dt_eff > 0.0) &&
                                                       qn_cum_dT <= 30.0 && last_inc_newton <= 3 && last_inc_krylov <= 18);
                        const bool can_lag = !prob.step_linear && it > 0 && tangent_fresh && prev_alpha == 1.0 &&
                                             (want_sym_qn || prob.tangent_has_S) &&
                                             (want_sym_qn
                                                 ? (rn < 0.25 * prev_rn && last_krylov_iters <= 16)
                                                 : (inc_rel_res > 0.05 && rn < 0.15 * prev_rn && last_krylov_iters <= 8));
                        // The preconditioner is of this step and its dt within a factor of 2
                        const double new_inv_dt = (!prob.step_steady && dt_eff > 0.0) ? (1.0 / dt_eff) : 0.0;
                        const bool dt_close = prob.cached_precond_step == prob.cur_step &&
                            ((new_inv_dt == 0.0 && prob.cached_precond_inv_dt == 0.0) ||
                             (new_inv_dt > 0.0 && prob.cached_precond_inv_dt > 0.0 &&
                              new_inv_dt <= 2.0 * prob.cached_precond_inv_dt &&
                              prob.cached_precond_inv_dt <= 2.0 * new_inv_dt));
                        if (can_reuse_qn_inc) {
                            prob.refresh_dt_diag(T_cur, T_prev_eff, t_new, dt_eff);
                            tangent_fresh = true;
                            if (!dt_close || last_inc_krylov > 14) {
                                prob.build_or_refresh_precond(true, false);
                                precond_rebuilt_this_inc = true;
                            }
                        } else if ((!prob.step_linear && !can_lag) || !tangent_fresh) {
                            prob.update_tangent(T_cur, T_prev_eff, t_new, dt_eff, !want_sym_qn);
                            tangent_fresh = true;
                            if (want_sym_qn && !prob.step_linear) {
                                step_qn_tan_valid = true;
                                qn_cum_dT = 0.0;
                            } else {
                                step_qn_tan_valid = false;
                            }
                            if (prob.step_linear) {
                                prob.build_or_refresh_precond(false);
                                precond_rebuilt_this_inc = true;
                            } else {
                                // Smart nonlinear preconditioner reuse across increments when dt & Krylov count stay healthy!
                                const bool need_pre = !dt_close || had_cutback ||
                                    (it == 0 && last_inc_krylov > 12) ||
                                    (!precond_rebuilt_this_inc && last_krylov_iters > 10) ||
                                    (last_krylov_iters > 18);
                                if (need_pre) {
                                    prob.build_or_refresh_precond(true, had_cutback);
                                    precond_rebuilt_this_inc = true;
                                    had_cutback = false;
                                }
                            }
                        }

                        KrylovOpts ko;
                        if (prob.step_linear) {
                            ko.tol = al_lin_tol;
                            ko.ref_norm = std::max(f_ref_inc, 1e-30);
                        } else {
                            const double eta = ew.next(rn, need() * std::max(f_ref_inc, 1e-30));
                            const double cap = (it == 0) ? 0.01 : 0.05;
                            double ktol = std::max(0.1 * opt.tol, std::min(cap, eta));
                            if (want_sym_qn) {
                                if (inc_rel_res > 1e-2) {
                                    ktol = std::max(ktol, 1e-2);
                                } else if (inc_rel_res > 1e-3) {
                                    ktol = std::max(ktol, 4e-3);
                                } else if (inc_rel_res > 1e-4) {
                                    ktol = std::max(ktol, 1.5e-3);
                                } else {
                                    const double exact_need = 0.10 * need() / std::max(inc_rel_res, 1e-30);
                                    ktol = std::max(ktol, std::min(0.02, exact_need));
                                }
                            }
                            ko.tol = ktol;
                            ko.ref_norm = rn;
                        }
                        ko.maxiter = own.refused ? opt.max_krylov : std::min(opt.max_krylov, most_its);
                        ko.restart = opt.fgmres_restart;
                        ko.ws = &kws;

                        KrylovResult kr;
                        if (prob.step_linear && prob.step_symmetric) {
                            kr = solve_linear_spd(res, rn, ko.tol, ko.ref_norm, true, precond_rebuilt_this_inc);
                        } else {
                            const double tk0 = th_now();
                            const bool use_sym_qn = want_sym_qn;
                            if (prob.step_symmetric || use_sym_qn) {
                                const ThermalTangentOp &Ause = use_sym_qn ? Aop_sym : Aop;
                                if (own.on() && (dT.assign((size_t)m.n_nodes, 0.0), by_factor(Ause, true, res, dT, ko, kr))) {
                                } else if (prob.allow_f32_ir && prob.use_f32_pmg() && kry_mode == 0) {
                                    kr = prob.solve_sym_f32_ir(res, dT, ko.tol, ko.ref_norm, ko.maxiter, use_sym_qn, &kws, !prob.step_linear);
                                } else {
                                    dT.assign((size_t)m.n_nodes, 0.0);
                                    const bool use_pcg = (kry_mode == 1) || (kry_mode == 0 && prob.is_precond_linear_spd());
                                    kr = use_pcg ? pcg(Ause, &Mop, res, dT, ko)
                                                 : fcg(Ause, &Mop, res, dT, ko, prob.fcg_m_trunc);
                                }
                                if (!kr.converged) by_factor(Ause, true, res, dT, ko, kr);
                                if (kr.breakdown || (!kr.converged && kr.rel_res > 0.5)) {
                                    if (!precond_rebuilt_this_inc || !prob.tangent_has_S) {
                                        if (can_lag || !prob.tangent_has_S) prob.update_tangent(T_cur, T_prev_eff, t_new, dt_eff, true);
                                        if (!precond_rebuilt_this_inc) {
                                            prob.build_or_refresh_precond(true, true);
                                            precond_rebuilt_this_inc = true;
                                        }
                                    }
                                    const int it0 = kr.iters;
                                    ko.use_initial_guess = !has_nonfinite(dT);
                                    if (!ko.use_initial_guess) dT.assign((size_t)m.n_nodes, 0.0);
                                    kr = fgmres(Aop, &Mop, res, dT, ko);
                                    kr.iters += it0;
                                }
                            } else {
                                if (own.on() && (dT.assign((size_t)m.n_nodes, 0.0), by_factor(Aop, false, res, dT, ko, kr))) {
                                } else if (prob.allow_f32_ir && prob.use_f32_pmg() && kry_mode == 0) {
                                    kr = prob.solve_fgmres_f32_ir(res, dT, ko.tol, ko.ref_norm, ko.maxiter, ko.restart, &kws, !prob.step_linear);
                                    if (!kr.converged && kr.iters >= most_its) by_factor(Aop, false, res, dT, ko, kr);
                                    if (kr.breakdown || !kr.converged) {
                                        const int it0 = kr.iters;
                                        ko.use_initial_guess = !has_nonfinite(dT);
                                        if (!ko.use_initial_guess) dT.assign((size_t)m.n_nodes, 0.0);
                                        kr = fgmres(Aop, &Mop, res, dT, ko);
                                        kr.iters += it0;
                                    }
                                } else {
                                    dT.assign((size_t)m.n_nodes, 0.0);
                                    kr = fgmres(Aop, &Mop, res, dT, ko);
                                    if (!kr.converged) by_factor(Aop, false, res, dT, ko, kr);
                                }
                            }
                            if (prob.step_linear && alone && !(kr.converged && ko.tol <= need())) by_itself(Aop, Mop, prob.step_symmetric, res, dT, ko, kr);
                            prob.t_krylov += th_now() - tk0;
                        }
                        last_krylov_iters = kr.iters;
                        last_inc_krylov = kr.iters;
                        out.krylov_per_step[s] += kr.iters;
                        out.total_krylov += kr.iters;
                        inc_newton++;
                        out.newton_per_step[s] += 1;
                        out.total_newton += 1;

                        if (has_nonfinite(dT)) break;

                        // Backtracking line search for nonlinear steps (reuse evaluated residual for next Newton iter!)
                        double alpha = 1.0;
                        if (!prob.step_linear) {
                            double best_alpha = 1.0, best_rn = 1e300;
                            double last_alpha = 1.0, last_f_ref = 1.0, last_rn = 1e300;
                            double *Ttrp = T_trial.data();
                            const double *dTp = dT.data();
                            for (int ls = 0; ls <= opt.max_ls; ls++) {
                                const double al_ls = alpha;
                                auto mk_tr = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                                    for (std::ptrdiff_t i = lo; i < hi; i++)
                                        Ttrp[i] = fxp[i] ? Tbcp[i] : (Tcurp[i] + al_ls * dTp[i]);
                                };
                                if (par_vec) fsspin::prange(m.n_nodes, mk_tr); else mk_tr(0, m.n_nodes);
                                double f_ref_t = 1.0, rn_t = 0.0;
                                prob.eval_residual(T_trial, T_prev_eff, t_new, dt_eff, f_int, f_ext, res, f_ref_t, &rn_t);
                                const double ref_t = std::max({f_ref_t, f_ref_inc, 1e-30});
                                last_alpha = alpha; last_f_ref = f_ref_t; last_rn = rn_t;
                                if (std::isfinite(rn_t) && rn_t < best_rn) { best_rn = rn_t; best_alpha = alpha; }
                                if (std::isfinite(rn_t) && (rn_t <= (1.0 - 1e-4 * alpha) * rn || rn_t <= need() * ref_t)) {
                                    best_alpha = alpha;
                                    break;
                                }
                                alpha *= 0.5;
                            }
                            alpha = best_alpha;
                            if (alpha == last_alpha && std::isfinite(last_rn)) {
                                have_res = true;
                                cached_f_ref = last_f_ref;
                                cached_rn = last_rn;
                            }
                        }

                        double dn = 0.0, tn = 0.0;
                        {
                            const double *dTp = dT.data();
                            const double al_u = alpha;
                            double dt_norms[2] = {0.0, 0.0};
                            auto upd_fn = [=](std::ptrdiff_t lo, std::ptrdiff_t hi, double *o) {
                                double ld = 0.0, lt = 0.0;
                                for (std::ptrdiff_t i = lo; i < hi; i++) {
                                    if (!fxp[i]) {
                                        const double inc_i = al_u * dTp[i];
                                        const double tv = Tcurp[i] + inc_i;
                                        Tcurp[i] = tv;
                                        ld += inc_i * inc_i;
                                        lt += tv * tv;
                                    }
                                }
                                o[0] = ld; o[1] = lt;
                            };
                            if (par_vec) fsspin::preduce_sum_k<2>(m.n_nodes, dt_norms, upd_fn);
                            else upd_fn(0, m.n_nodes, dt_norms);
                            dn = dt_norms[0];
                            tn = dt_norms[1];
                        }
                        prev_rn = rn;
                        prev_alpha = alpha;
                        if (opt.verbose) {
                            std::fprintf(stderr, "  [newt %d] rel_res=%.3e kr_it=%d kr_ok=%d kr_bd=%d kr_rr=%.3e alpha=%.3g dn=%.3e\n",
                                         it, inc_rel_res, kr.iters, (int)kr.converged, (int)kr.breakdown, kr.rel_res, alpha, std::sqrt(dn));
                            std::fflush(stderr);
                        }

                        // Early DELTMX cutback when temperature jump clearly exceeds DELTMX
                        if (it <= 1 && alpha == 1.0 && !ts.steady_state && !ts.direct &&
                            ts.deltmx > 0.0 && dt_try > dt_min * (1.0 + 1e-9)) {
                            const double mdT = max_dT_free();
                            const double dmx_fac = (it == 0) ? 1.15 : 1.03;
                            if (mdT > dmx_fac * ts.deltmx) {
                                early_deltmx = true;
                                early_max_dT = mdT;
                                newton_ok = false;
                                break;
                            }
                        }

                        if (prob.step_linear) {
                            if (kr.converged) {
                                inc_rel_res = kr.rel_res;
                                newton_ok = true;
                            } else {
                                double f_ref_f = 1.0;
                                prob.eval_residual(T_cur, T_prev_eff, t_new, dt_eff, f_int, f_ext, res, f_ref_f);
                                f_ref_inc = std::max(f_ref_inc, f_ref_f);
                                const double rn_f = vec_norm_free(res, ts.fixed);
                                inc_rel_res = (rn_f == 0.0) ? 0.0 : (rn_f / std::max(f_ref_inc, 1e-30));
                                newton_ok = false;
                            }
                            break;
                        }
                        if (std::sqrt(dn) <= opt.tol_T * std::max(std::sqrt(tn), 1.0)) {
                            double f_ref_f = cached_f_ref;
                            double rn_f = cached_rn;
                            if (!have_res) {
                                prob.eval_residual(T_cur, T_prev_eff, t_new, dt_eff, f_int, f_ext, res, f_ref_f);
                                rn_f = vec_norm_free(res, ts.fixed);
                                have_res = true;
                                cached_f_ref = f_ref_f;
                                cached_rn = rn_f;
                            }
                            f_ref_inc = std::max(f_ref_inc, f_ref_f);
                            inc_rel_res = (rn_f == 0.0) ? 0.0 : (rn_f / std::max(f_ref_inc, 1e-30));
                            if (inc_rel_res <= 2.0 * need()) { newton_ok = true; break; }
                        }
                    }

                    if (!newton_ok) { converged = false; break; }
                    if (prob.ties.empty()) { converged = true; break; }

                    for (double tv : T_cur) T_scale = std::max(T_scale, std::fabs(tv));
                    const double mg = prob.max_tie_gap(T_cur);
                    const double tie_tol = std::max(opt.tol, 1e-6) * std::max(T_scale, 1.0);
                    // From the 12th pass on ten times the gap will do (0.001 % of the temperature), but only once it no longer halves:
                    // a gap still closing goes on to the tolerance. The heat balance is held to the tolerance asked either way.
                    // A gap that stays open is an error
                    const bool stalled = al >= 11 && mg > 0.5 * prev_mg;
                    if (mg <= (stalled ? 10.0 : 1.0) * tie_tol && (al_lin_tol <= opt.tol || inc_rel_res <= opt.tol)) {
                        if (opt.verbose && mg > tie_tol) std::fprintf(stderr, "  [tie] pass %d: the gap stands at %.2e, %.1f times the %.2e wanted: accepted\n", al + 1, mg, mg / tie_tol, tie_tol);
                        converged = true;
                        last_al_iters = al + 1;
                        break;
                    }
                    if (mg > 0.5 * prev_mg) tight = true;
                    if (opt.verbose) std::fprintf(stderr, "  [tie] pass %d: gap %.2e of %.2e wanted, solved to %.0e\n", al + 1, mg, tie_tol, al_lin_tol);
                    prev_mg = (mg <= tie_tol) ? 0.0 : mg;
                    if (mg > tie_tol) prob.augment_ties(T_cur);
                }
            }

            if (early_deltmx) {
                out.cutbacks_per_step[s]++;
                out.total_cutbacks++;
                had_cutback = true;
                const double shrink = std::max(0.25, std::min(0.75, 0.85 * ts.deltmx / early_max_dT));
                dt = std::max(dt_min, dt_try * shrink);
                continue;
            }

            // Check DELTMX criterion on transient adaptive increments
            const double max_dT = ts.steady_state ? 0.0 : max_dT_free();
            const bool deltmx_violated = converged && !ts.steady_state && !ts.direct && ts.deltmx > 0.0 &&
                                         max_dT > ts.deltmx * (1.0 + 1e-6) && dt_try > dt_min * (1.0 + 1e-9);

            if (!converged || deltmx_violated) {
                if (ts.steady_state || ts.direct || dt_try <= dt_min * (1.0 + 1e-9)) {
                    if (!converged) {
                        fail("thermal step " + std::to_string(s + 1) + " did not converge at t=" + std::to_string(t_new) +
                             " (rel_res=" + std::to_string(inc_rel_res) + (alone ? "): the solve stands still, which very flat elements do: use a finer or more even mesh" :
                             ts.steady_state ? "): check the heat loads, the radiation and the conductivity" : "): use shorter time steps, or check the heat loads, the radiation and the conductivity"));
                    }
                } else {
                    out.cutbacks_per_step[s]++;
                    out.total_cutbacks++;
                    had_cutback = true;
                    if (deltmx_violated) {
                        const double shrink = std::max(0.25, std::min(0.75, 0.85 * ts.deltmx / max_dT));
                        dt = std::max(dt_min, dt_try * shrink);
                    } else {
                        dt = std::max(dt_min, dt_try * 0.25);
                    }
                    continue;
                }
            }

            // Commit increment (O(1) buffer rotation — zero full-vector copies!)
            if (has_prev3_step) {
                dt_prev4 = dt_prev3;
                has_prev4_step = !ts.steady_state;
            }
            if (has_prev2_step) {
                dt_prev3 = dt_prev2;
                has_prev3_step = !ts.steady_state;
            }
            if (has_prev_step_vel) {
                dt_prev2 = dt_prev;
                has_prev2_step = !ts.steady_state;
            }
            if (any_transient) {
                T_prev5.swap(T_prev4);
                T_prev4.swap(T_prev3);
                T_prev3.swap(T_prev_prev);
                T_prev_prev.swap(T_prev);
                T_prev.swap(T_cur);
            } else {
                T_prev.swap(T_cur); // T_cur takes the old T_prev's storage, as the full rotation leaves it a full-size vector
            }
            dt_prev = dt_eff;
            has_prev_step_vel = !ts.steady_state;
            last_inc_newton = inc_newton;
            if (step_qn_tan_valid) qn_cum_dT += max_dT;
            prob.tie_lam_committed = prob.tie_lam;
            t_step = t_new;
            step_rel_res = inc_rel_res;
            inc++;
            had_cutback = false;
            out.incs_per_step[s]++;
            out.total_incs++;

            if (opt.verbose) {
                std::fprintf(stderr, "[thermal] step %zu inc %d t=%.6g dt=%.6g newt=%d rel_res=%.3e max_dT=%.4g\n",
                             s + 1, inc, t_step, dt_eff, inc_newton, inc_rel_res, max_dT);
            }
            if (opt.on_increment) {
                const bool end = t_step >= t_end - 1e-12 * t_end;
                int index = -1;
                if (ts.steady_state) index = end ? 0 : -1;
                else if (ts.out_times.empty()) index = end ? 1 : -1;
                else if (n_out < (int)ts.out_times.size() && t_step >= ts.out_times[(size_t)n_out] - 1e-9 * t_end) index = ++n_out;
                if (index >= 0) prob.compute_nodal_hfl_fast(T_prev, hfl_s);
                opt.on_increment((int)s, t_step, index, T_prev, hfl_s);
            }

            // Adaptive dt growth (don't overwrite dt if this increment was truncated to hit t_end or a breakpoint)
            if (!ts.steady_state && !ts.direct && !snapped && t_step < t_end - 1e-12 * t_end) {
                if (ts.deltmx > 0.0) {
                    if (max_dT < 0.5 * ts.deltmx && inc_newton <= 4) {
                        const double grow = std::min(1.5, 0.85 * ts.deltmx / std::max(max_dT, 1e-30));
                        dt = std::min(dt_max, dt_try * grow);
                    } else {
                        dt = std::min(dt_max, dt_try);
                    }
                } else if (inc_newton <= 4) {
                    dt = std::min(dt_max, dt_try * 1.5);
                }
            }
        }

        out.rel_res[s] = step_rel_res;
        const double th0 = th_now();
        if (opt.keep_steps) {
            out.T[s] = T_prev;
            prob.compute_nodal_hfl_fast(out.T[s], out.hfl[s]);
        } else if (opt.on_step_end) {
            prob.compute_nodal_hfl_fast(T_prev, hfl_s);
        }
        out.t_hfl += th_now() - th0;
        if (opt.on_step_end) opt.on_step_end((int)s, opt.keep_steps ? out.T[s] : T_prev, opt.keep_steps ? out.hfl[s] : hfl_s);
    }

    out.precond_builds = prob.precond_builds;
    out.precond_refreshes = prob.precond_refreshes;
    out.precond_rebuilds = prob.precond_rebuilds;
    out.t_residual = prob.t_residual;
    out.t_tangent = prob.t_tangent;
    out.t_precond = prob.t_precond;
    out.t_krylov = prob.t_krylov;
    out.t_total = th_now() - t_all0;
    out.precond_info = "thermal pmg: coarse_nodes=" + std::to_string(prob.coarse_built ? prob.coarse.nc : 0) +
                       " cheb_deg=" + std::to_string(prob.cheb_deg) +
                       " coarse=" + (prob.coarse_built ? prob.direct.info() : std::string("skipped(mass)")) + "\n";
    if (prob.dev) out.precond_info += prob.dev->info() + "\n";
    if (prob.prof_en) {
        std::fprintf(stderr,
            "[th_prof] N=%d E=%d nc=%d nnzc=%zu nt=%d spin=%d f32=%d calls=%d | "
            "pre(asm=%.1f fac=%.1f lmax=%.1f) | "
            "kry(M=%.1f A=%.1f orth=%.1f) | "
            "pmg(fine=%.1f vec=%.1f xfer=%.1f coarse=%.1f) ms\n",
            prob.N, prob.E, prob.coarse.nc, prob.coarse.ci.size(), prob.nt, fsspin::threads(), (int)prob.use_f32_pmg(), prob.n_pmg_calls,
            prob.t_pre_asm * 1e3, prob.t_pre_fac * 1e3, prob.t_pre_lmax * 1e3,
            kws.t_M * 1e3, kws.t_A * 1e3, kws.t_orth * 1e3,
            prob.t_pmg_fine * 1e3, prob.t_pmg_vec * 1e3, prob.t_pmg_xfer * 1e3, prob.t_pmg_coarse * 1e3);
    }
    return out;
}

// ---------------------------------------------------------------- thermal_debug_eval

void thermal_debug_eval(const Model &m, int step_idx, const Vec &T, const Vec &T_prev,
                        double t_step, double dt, Vec &res_out, const Vec *v_in,
                        Vec *Jv_out, double *galerkin_max_err)
{
    ThermalProblem prob(m);
    prob.begin_step(step_idx);
    const auto &ts = m.thermal_steps[(size_t)step_idx];
    Vec T_bc, T_eff = T, Tp_eff = T_prev;
    prob.eval_T_bc(t_step, T_bc);
    for (int i = 0; i < m.n_nodes; i++) {
        if (ts.fixed[(size_t)i]) {
            T_eff[(size_t)i] = T_bc[(size_t)i];
            Tp_eff[(size_t)i] = T_bc[(size_t)i];
        }
    }
    Vec f_int, f_ext, res_neg;
    double f_ref = 1.0;
    prob.eval_residual(T_eff, Tp_eff, t_step, dt, f_int, f_ext, res_neg, f_ref);
    // Return r = f_int - f_ext on free DOFs so dr/dT == +J!
    res_out.resize((size_t)m.n_nodes);
    for (int i = 0; i < m.n_nodes; i++) res_out[(size_t)i] = ts.fixed[(size_t)i] ? 0.0 : -res_neg[(size_t)i];

    if (v_in && Jv_out) {
        prob.update_tangent(T_eff, Tp_eff, t_step, dt);
        Vec v_masked = *v_in;
        for (int i = 0; i < m.n_nodes; i++) if (ts.fixed[(size_t)i]) v_masked[(size_t)i] = 0.0;
        prob.apply_tangent_impl(v_masked, *Jv_out, false);
        for (int i = 0; i < m.n_nodes; i++) if (ts.fixed[(size_t)i]) (*Jv_out)[(size_t)i] = 0.0;
    }

    if (galerkin_max_err) {
        prob.update_tangent(T_eff, Tp_eff, t_step, dt);
        prob.mass_thresh = 0.0;
        prob.build_or_refresh_precond(true);
        const int nc = prob.coarse.nc;
        // Reconstruct dense symmetric Ac from CSC lower triangle
        std::vector<double> Ac((size_t)nc * (size_t)nc, 0.0);
        for (int j = 0; j < nc; j++) {
            for (int k = prob.coarse.cp[(size_t)j]; k < prob.coarse.cp[(size_t)j + 1]; k++) {
                const int i = prob.coarse.ci[(size_t)k];
                const double v = prob.coarse_Ac[(size_t)k];
                Ac[(size_t)i * (size_t)nc + (size_t)j] = v;
                Ac[(size_t)j * (size_t)nc + (size_t)i] = v;
            }
        }
        double max_err = 0.0;
        Vec ec((size_t)nc, 0.0), pf((size_t)m.n_nodes, 0.0), Apf((size_t)m.n_nodes, 0.0), col_c((size_t)nc, 0.0);
        for (int j = 0; j < nc; j++) {
            ec.assign((size_t)nc, 0.0);
            ec[(size_t)j] = 1.0;
            pf.assign((size_t)m.n_nodes, 0.0);
            prob.coarse.prolong_add(ec, ts.fixed, pf);
            // Skip zero-column coarse nodes (all touching fine nodes fixed -> identity guard in Ac)
            bool any_nz = false;
            for (double v : pf) if (v != 0.0) { any_nz = true; break; }
            if (!any_nz) continue;
            prob.apply_tangent_impl(pf, Apf, true);
            prob.coarse.restrict_to(Apf, ts.fixed, col_c);
            for (int i = 0; i < nc; i++) {
                max_err = std::max(max_err, std::fabs(col_c[(size_t)i] - Ac[(size_t)i * (size_t)nc + (size_t)j]));
            }
        }
        *galerkin_max_err = max_err;
    }
}

} // namespace fs
