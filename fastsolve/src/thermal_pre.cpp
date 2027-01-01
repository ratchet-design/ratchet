// Thermal solver: coarse levels, p-multigrid preconditioner and the inner iterations in single precision
#include "thermal_parts.hpp"

namespace fs {
namespace thermal_parts {

#if defined(__AVX2__) && defined(__FMA__)
static inline double hsum4(__m256d v)
{
    __m128d lo2 = _mm256_castpd256_pd128(v);
    __m128d hi2 = _mm256_extractf128_pd(v, 1);
    lo2 = _mm_add_pd(lo2, hi2);
    lo2 = _mm_add_sd(lo2, _mm_unpackhi_pd(lo2, lo2));
    return _mm_cvtsd_f64(lo2);
}
#endif

static CholTeam th_team() { return fsspin::threads() > 1 ? CholTeam::spin : CholTeam::omp; }
static int th_threads(int n) { return n < 3000 ? 1 : fsspin::threads() > 1 ? fsspin::threads() : omp_get_max_threads(); }

bool ScalarDirect::factor(const std::vector<double> &cx, double shift, bool force_f64)
{
    if (n <= 0) { ok = true; return true; }
    const char *env_f32 = std::getenv("FS_TH_CHOL_F32");
    const bool want_f32 = !force_f64 && !(env_f32 && *env_f32 == '0');
    if (use_f32 != want_f32) has_symbolic = false;
    use_f32 = want_f32;
    const CholTeam team = th_team();
    const int nt = th_threads(n);
    if (!has_symbolic) {
        if (use_f32) L32.analyze(n, ap.data(), ac.data(), team, nt);
        else L64.analyze(n, ap.data(), ac.data(), team, nt);
        has_symbolic = true;
    }
    ax.resize(ak.size());
    for (size_t k = 0; k < ak.size(); k++) ax[k] = cx[(size_t)ak[k]];
    ok = use_f32 ? L32.factor(ap.data(), ac.data(), ax.data(), shift, team, nt) : L64.factor(ap.data(), ac.data(), ax.data(), shift, team, nt);
    if (ok) return true;
    // If f32 factor failed, fall back to f64 cleanly before adding diagonal regularization
    if (use_f32) return factor(cx, shift, true);
    // Retry once with small diagonal regularization if singular/near-singular
    if (shift == 0.0) {
        double dsum = 0.0;
        for (int j = 0; j < n; j++) {
            const int k0 = cp[(size_t)j];
            if (k0 < cp[(size_t)j + 1] && ci[(size_t)k0] == j) dsum += std::fabs(cx[(size_t)k0]);
        }
        const double reg = std::max(1e-10 * (dsum / std::max(n, 1)), 1e-14);
        return factor(cx, reg, true);
    }
    return false;
}

void ScalarCoarseSolver::split_csc_to_lu_pattern(int n, const std::vector<int> &cp, const std::vector<int> &ci, Level &L)
{
    L.n = n;
    L.uptr.assign((size_t)n + 1, 0);
    std::vector<int> lcnt((size_t)n, 0);
    for (int j = 0; j < n; j++) {
        int cnt = 0;
        for (int k = cp[(size_t)j]; k < cp[(size_t)j + 1]; k++) {
            const int i = ci[(size_t)k];
            if (i > j) { cnt++; lcnt[(size_t)i]++; }
        }
        L.uptr[(size_t)j + 1] = L.uptr[(size_t)j] + cnt;
    }
    const size_t nu = (size_t)L.uptr[(size_t)n];
    L.ucol.resize(nu);
    L.uval.resize(nu);
    L.lptr.assign((size_t)n + 1, 0);
    for (int i = 0; i < n; i++) L.lptr[(size_t)i + 1] = L.lptr[(size_t)i] + lcnt[(size_t)i];
    L.lcol.resize(nu);
    L.l_to_u.resize(nu);
    L.lval.resize(nu);
    std::vector<int> lcur = L.lptr;
    int up = 0;
    for (int j = 0; j < n; j++) {
        for (int k = cp[(size_t)j]; k < cp[(size_t)j + 1]; k++) {
            const int i = ci[(size_t)k];
            if (i > j) {
                const int lpos = lcur[(size_t)i]++;
                L.ucol[(size_t)up] = i;
                L.lcol[(size_t)lpos] = j;
                L.l_to_u[(size_t)lpos] = up;
                up++;
            }
        }
    }
    L.diag.resize((size_t)n);
    L.dinv.resize((size_t)n);
}

void ScalarCoarseSolver::setup_level_slabs(Level &L, int par_min, int par_slab)
{
    const int n = L.n;
    const int sp = fsspin::threads();
    int nt_c = (n >= par_min && sp >= 2) ? std::min(sp, std::max(1, n / par_slab)) : 1;
    L.nt_c = nt_c;
    L.slab_lo.clear();
    L.l_split.clear();
    L.u_split.clear();
    L.delta.clear();
    L.tdinv.clear();
    L.x2buf.clear();
    if (nt_c <= 1) return;

    L.slab_lo.resize((size_t)nt_c + 1);
    for (int t = 0; t <= nt_c; t++) L.slab_lo[(size_t)t] = (int)((long long)n * t / nt_c);
    L.l_split.resize((size_t)n);
    L.u_split.resize((size_t)n);
    L.delta.resize((size_t)n);
    L.tdinv.resize((size_t)n);
    L.x2buf.resize((size_t)n);

    auto build_splits = [&](int tid) {
        const int lo = L.slab_lo[(size_t)tid], hi = L.slab_lo[(size_t)tid + 1];
        for (int i = lo; i < hi; i++) {
            int ls = L.lptr[(size_t)i];
            const int le = L.lptr[(size_t)i + 1];
            while (ls < le && L.lcol[(size_t)ls] < lo) ls++;
            L.l_split[(size_t)i] = ls;
            int us = L.uptr[(size_t)i];
            const int ue = L.uptr[(size_t)i + 1];
            while (us < ue && L.ucol[(size_t)us] < hi) us++;
            L.u_split[(size_t)i] = us;
        }
    };
    fsspin::pfor(nt_c, build_splits);
}

void ScalarCoarseSolver::fill_lu_values(int n, const std::vector<int> &cp, const std::vector<int> &ci,
                                        const std::vector<double> &cx, Level &L, std::vector<double> &D_dbl,
                                        std::vector<double> &U_dbl)
{
    D_dbl.resize((size_t)n);
    U_dbl.resize(L.ucol.size());
    const int * __restrict__ cpp = cp.data();
    const int * __restrict__ cip = ci.data();
    const double * __restrict__ cxp = cx.data();
    const int * __restrict__ upp = L.uptr.data();
    double * __restrict__ dp = D_dbl.data();
    double * __restrict__ up_d = U_dbl.data();
    float * __restrict__ uvp = L.uval.data();
    float * __restrict__ dgp = L.diag.data();
    float * __restrict__ dip = L.dinv.data();

    auto fill_u = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t j = lo; j < hi; j++) {
            double d = 0.0;
            int up = upp[j];
            for (int k = cpp[j]; k < cpp[j + 1]; k++) {
                const int i = cip[k];
                const double v = cxp[k];
                if (i == (int)j) {
                    d = v;
                } else if (i > (int)j) {
                    up_d[up] = v;
                    uvp[up] = (float)v;
                    up++;
                }
            }
            dp[j] = d;
            dgp[j] = (float)d;
            dip[j] = (d > 1e-30) ? (float)(1.0 / d) : 0.0f;
        }
    };
    if (n >= 2048 && fsspin::threads() >= 2) fsspin::prange(n, fill_u);
    else fill_u(0, n);

    const int * __restrict__ lp = L.lptr.data();
    const int * __restrict__ l2u = L.l_to_u.data();
    float * __restrict__ lvp = L.lval.data();
    if (L.nt_c > 1 && fsspin::threads() >= L.nt_c) {
        auto fill_l_and_l1 = [&](int tid) {
            const int lo = L.slab_lo[(size_t)tid], hi = L.slab_lo[(size_t)tid + 1];
            const int *ls = L.l_split.data(), *us = L.u_split.data();
            float *dl = L.delta.data(), *tdi = L.tdinv.data();
            for (int i = lo; i < hi; i++) {
                const int lb = lp[i], lmid = ls[i], le = lp[i + 1];
                float off = 0.0f;
                for (int k = lb; k < lmid; k++) {
                    const float v = uvp[l2u[k]];
                    lvp[k] = v;
                    off += std::fabs(v);
                }
                for (int k = lmid; k < le; k++) lvp[k] = uvp[l2u[k]];
                for (int k = us[i]; k < upp[i + 1]; k++) off += std::fabs(uvp[k]);
                const float d_off = 0.5f * off;
                dl[i] = d_off;
                const float dt = dgp[i] + d_off;
                tdi[i] = (dt > 1e-30f) ? (1.0f / dt) : 0.0f;
            }
        };
        fsspin::pfor(L.nt_c, fill_l_and_l1);
    } else if (n >= 2048 && fsspin::threads() >= 2) {
        auto fill_l = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                for (int k = lp[i]; k < lp[i + 1]; k++) lvp[k] = uvp[l2u[k]];
            }
        };
        fsspin::prange(n, fill_l);
    } else {
        const size_t nu = L.l_to_u.size();
        for (size_t k = 0; k < nu; k++) lvp[k] = uvp[l2u[k]];
    }
}

int ScalarCoarseSolver::build_agg(const Level &L, const std::vector<double> &D_dbl, const std::vector<double> &U_dbl,
                                  std::vector<int> &agg) const
{
    const int n = L.n;
    std::vector<double> max_neg((size_t)n, 0.0), max_abs((size_t)n, 0.0);
    double sum_neg = 0.0, sum_pos = 0.0;
    for (int i = 0; i < n; i++) {
        for (int k = L.uptr[(size_t)i]; k < L.uptr[(size_t)i + 1]; k++) {
            const int j = L.ucol[(size_t)k];
            const double v = U_dbl[(size_t)k];
            if (v < 0.0) sum_neg += -v;
            else sum_pos += v;
            const double wn = -v;
            const double wa = std::fabs(v);
            if (wn > max_neg[(size_t)i]) max_neg[(size_t)i] = wn;
            if (wn > max_neg[(size_t)j]) max_neg[(size_t)j] = wn;
            if (wa > max_abs[(size_t)i]) max_abs[(size_t)i] = wa;
            if (wa > max_abs[(size_t)j]) max_abs[(size_t)j] = wa;
        }
    }

    std::vector<char> abs_mode((size_t)n, 0);
    std::vector<double> max_w((size_t)n, 0.0);
    std::vector<int> agg_sz;
    std::vector<std::pair<double, int>> cands;
    cands.reserve(32);

    auto run_agg = [&](bool force_abs, double th_eff, bool unweighted) -> int {
        for (int i = 0; i < n; i++) {
            if (unweighted) {
                abs_mode[(size_t)i] = 1;
                max_w[(size_t)i] = 1.0;
            } else if (force_abs || max_neg[(size_t)i] < 0.25 * max_abs[(size_t)i]) {
                abs_mode[(size_t)i] = 1;
                max_w[(size_t)i] = max_abs[(size_t)i];
            } else {
                abs_mode[(size_t)i] = 0;
                max_w[(size_t)i] = max_neg[(size_t)i];
            }
        }
        auto edge_w = [&](int i, int j, double v) -> double {
            if (unweighted) return (v != 0.0) ? 1.0 : 0.0;
            if (v < 0.0) return -v;
            return (abs_mode[(size_t)i] || abs_mode[(size_t)j]) ? v : 0.0;
        };

        agg.assign((size_t)n, -1);
        agg_sz.clear();
        agg_sz.reserve((size_t)n / 4 + 16);

        // Phase 1: seed independent strong-neighbor balls
        for (int i = 0; i < n; i++) {
            if (agg[(size_t)i] >= 0) continue;
            const double mwi = max_w[(size_t)i];
            if (!unweighted && !(mwi > 1e-12 * D_dbl[(size_t)i])) continue;
            const double ti = th_eff * mwi;
            cands.clear();
            bool blocked = false;
            for (int k = L.lptr[(size_t)i]; k < L.lptr[(size_t)i + 1]; k++) {
                const int j = L.lcol[(size_t)k];
                const double w = edge_w(i, j, (double)L.lval[(size_t)k]);
                if (w >= ti && w >= th_eff * max_w[(size_t)j]) {
                    if (agg[(size_t)j] >= 0) { blocked = true; break; }
                    cands.push_back({w, j});
                }
            }
            if (blocked) continue;
            for (int k = L.uptr[(size_t)i]; k < L.uptr[(size_t)i + 1]; k++) {
                const int j = L.ucol[(size_t)k];
                const double w = edge_w(i, j, U_dbl[(size_t)k]);
                if (w >= ti && w >= th_eff * max_w[(size_t)j]) {
                    if (agg[(size_t)j] >= 0) { blocked = true; break; }
                    cands.push_back({w, j});
                }
            }
            if (blocked || cands.empty()) continue;
            if ((int)cands.size() > max_agg - 1) {
                std::partial_sort(cands.begin(), cands.begin() + (max_agg - 1), cands.end(),
                                  [](const auto &a, const auto &b) { return a.first > b.first; });
                cands.resize((size_t)(max_agg - 1));
            }
            const int cid = (int)agg_sz.size();
            agg[(size_t)i] = cid;
            int sz = 1;
            for (const auto &p : cands) { agg[(size_t)p.second] = cid; sz++; }
            agg_sz.push_back(sz);
        }

        // Phase 2: attach unassigned nodes to their strongest existing neighbor aggregate
        const int cap2 = max_agg + 4;
        for (int i = 0; i < n; i++) {
            if (agg[(size_t)i] >= 0) continue;
            const double mwi = max_w[(size_t)i];
            if (!unweighted && !(mwi > 1e-12 * D_dbl[(size_t)i])) continue;
            const double ti = unweighted ? 0.5 : (0.1 * mwi);
            int best_cid = -1;
            double best_w = 0.0;
            for (int k = L.lptr[(size_t)i]; k < L.lptr[(size_t)i + 1]; k++) {
                const int j = L.lcol[(size_t)k];
                const int cid = agg[(size_t)j];
                if (cid < 0 || agg_sz[(size_t)cid] >= cap2) continue;
                const double w = edge_w(i, j, (double)L.lval[(size_t)k]);
                if (w >= ti && w > best_w) { best_w = w; best_cid = cid; }
            }
            for (int k = L.uptr[(size_t)i]; k < L.uptr[(size_t)i + 1]; k++) {
                const int j = L.ucol[(size_t)k];
                const int cid = agg[(size_t)j];
                if (cid < 0 || agg_sz[(size_t)cid] >= cap2) continue;
                const double w = edge_w(i, j, U_dbl[(size_t)k]);
                if (w >= ti && w > best_w) { best_w = w; best_cid = cid; }
            }
            if (best_cid >= 0) {
                agg[(size_t)i] = best_cid;
                agg_sz[(size_t)best_cid]++;
            }
        }

        // Phase 3: form aggregates from remaining unassigned nodes
        for (int i = 0; i < n; i++) {
            if (agg[(size_t)i] >= 0) continue;
            const int cid = (int)agg_sz.size();
            agg[(size_t)i] = cid;
            int sz = 1;
            const double mwi = max_w[(size_t)i];
            if (unweighted || mwi > 1e-12 * D_dbl[(size_t)i]) {
                const double ti = unweighted ? 0.5 : (0.1 * mwi);
                cands.clear();
                for (int k = L.lptr[(size_t)i]; k < L.lptr[(size_t)i + 1]; k++) {
                    const int j = L.lcol[(size_t)k];
                    const double w = edge_w(i, j, (double)L.lval[(size_t)k]);
                    if (agg[(size_t)j] < 0 && w >= ti) cands.push_back({w, j});
                }
                for (int k = L.uptr[(size_t)i]; k < L.uptr[(size_t)i + 1]; k++) {
                    const int j = L.ucol[(size_t)k];
                    const double w = edge_w(i, j, U_dbl[(size_t)k]);
                    if (agg[(size_t)j] < 0 && w >= ti) cands.push_back({w, j});
                }
                if ((int)cands.size() > max_agg - 1) {
                    std::partial_sort(cands.begin(), cands.begin() + (max_agg - 1), cands.end(),
                                      [](const auto &a, const auto &b) { return a.first > b.first; });
                    cands.resize((size_t)(max_agg - 1));
                }
                for (const auto &p : cands) { agg[(size_t)p.second] = cid; sz++; }
            }
            agg_sz.push_back(sz);
        }
        return (int)agg_sz.size();
    };

    // On transient K+(1/dt)M matrices with consistent mass, positive off-diagonals compete with
    // negative diffusion off-diagonals; switch globally to |a_ij| strength and guard against cancellation.
    const bool mass_mixed = (sum_pos > 0.10 * sum_neg);
    int nc = run_agg(mass_mixed, theta, false);
    if (nc > (int)(0.25 * n)) {
        std::vector<int> agg_alt;
        std::swap(agg, agg_alt);
        int nc2 = run_agg(true, 0.05, false);
        if (nc2 > (int)(0.30 * n)) {
            int nc3 = run_agg(true, 0.5, true);
            if (nc3 < nc2) nc2 = nc3;
            else nc2 = run_agg(true, 0.05, false);
        }
        if (nc2 < nc) nc = nc2;
        else std::swap(agg, agg_alt);
    }
    return nc;
}

// Sort every column of raw (ptr, ci), drop the repeats and pack them into cp, ci.
static void sort_unique_columns(int nc, const std::vector<int> &raw_ptr, std::vector<int> &raw_ci, bool par, std::vector<int> &cp,
                                std::vector<int> &ci)
{
    par = par && nc >= 1024 && fsspin::threads() >= 2;
    std::vector<int> uniq_cnt((size_t)nc, 0);
    auto sort_cols = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        int *rci = raw_ci.data();
        for (std::ptrdiff_t j = lo; j < hi; j++) {
            int *b = rci + raw_ptr[(size_t)j];
            int *e = rci + raw_ptr[(size_t)j + 1];
            std::sort(b, e);
            int *u = std::unique(b, e);
            uniq_cnt[(size_t)j] = (int)(u - b);
        }
    };
    if (par) fsspin::prange(nc, sort_cols);
    else sort_cols(0, nc);

    cp.assign((size_t)nc + 1, 0);
    for (int j = 0; j < nc; j++) cp[(size_t)j + 1] = cp[(size_t)j] + uniq_cnt[(size_t)j];
    ci.resize((size_t)cp[(size_t)nc]);
    auto copy_ci = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t j = lo; j < hi; j++) {
            std::memcpy(&ci[(size_t)cp[(size_t)j]], &raw_ci[(size_t)raw_ptr[(size_t)j]],
                        (size_t)uniq_cnt[(size_t)j] * sizeof(int));
        }
    };
    if (par) fsspin::prange(nc, copy_ci);
    else copy_ci(0, nc);
}

void ScalarCoarseSolver::build_galerkin_pattern(Level &L, std::vector<int> &cp_c, std::vector<int> &ci_c)
{
    const int n = L.n, nc = L.nc;
    // 2-pass flat CSR (zero per-column heap vectors)
    std::vector<int> raw_cnt((size_t)nc, 1); // +1 for diagonal
    const int *aggp = L.agg.data(), *upp = L.uptr.data(), *ucp = L.ucol.data();
    for (int i = 0; i < n; i++) {
        const int ai = aggp[i];
        for (int k = upp[i]; k < upp[i + 1]; k++) {
            const int aj = aggp[ucp[k]];
            if (ai != aj) raw_cnt[(size_t)std::min(ai, aj)]++;
        }
    }
    std::vector<int> raw_ptr((size_t)nc + 1, 0);
    for (int a = 0; a < nc; a++) raw_ptr[(size_t)a + 1] = raw_ptr[(size_t)a] + raw_cnt[(size_t)a];
    std::vector<int> raw_ci((size_t)raw_ptr[(size_t)nc]);
    std::vector<int> raw_cur = raw_ptr;
    for (int a = 0; a < nc; a++) raw_ci[(size_t)raw_cur[(size_t)a]++] = a;
    for (int i = 0; i < n; i++) {
        const int ai = aggp[i];
        for (int k = upp[i]; k < upp[i + 1]; k++) {
            const int aj = aggp[ucp[k]];
            if (ai != aj) {
                const int lo = std::min(ai, aj), hi = std::max(ai, aj);
                raw_ci[(size_t)raw_cur[(size_t)lo]++] = hi;
            }
        }
    }
    sort_unique_columns(nc, raw_ptr, raw_ci, true, cp_c, ci_c);
    L.diag_pos.resize((size_t)n);
    for (int i = 0; i < n; i++) L.diag_pos[(size_t)i] = cp_c[(size_t)aggp[i]];
    L.u_pos.resize(L.ucol.size());
    auto fill_upos = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++) {
            const int ai = aggp[i];
            for (int k = upp[i]; k < upp[i + 1]; k++) {
                const int aj = aggp[ucp[k]];
                if (ai == aj) {
                    L.u_pos[(size_t)k] = ~cp_c[(size_t)ai];
                } else {
                    const int lo_a = std::min(ai, aj), hi_a = std::max(ai, aj);
                    const int *it = std::lower_bound(ci_c.data() + cp_c[(size_t)lo_a],
                                                     ci_c.data() + cp_c[(size_t)lo_a + 1], hi_a);
                    L.u_pos[(size_t)k] = (int)(it - ci_c.data());
                }
            }
        }
    };
    if (n >= 2048 && fsspin::threads() >= 2) fsspin::prange(n, fill_upos);
    else fill_upos(0, n);
    if (L.nt_c > 1) {
        L.agg_ptr.assign((size_t)nc + 1, 0);
        for (int i = 0; i < n; i++) L.agg_ptr[(size_t)aggp[i] + 1]++;
        for (int a = 0; a < nc; a++) L.agg_ptr[(size_t)a + 1] += L.agg_ptr[(size_t)a];
        L.agg_nodes.resize((size_t)n);
        std::vector<int> acur = L.agg_ptr;
        for (int i = 0; i < n; i++) L.agg_nodes[(size_t)acur[(size_t)aggp[i]]++] = i;
    }
}

bool ScalarCoarseSolver::factor(const std::vector<double> &cx_in, bool rebuild_hierarchy)
{
    if (!use_amg) return direct.factor(cx_in);
    if (rebuild_hierarchy) has_hierarchy = false;

    std::vector<double> &D_dbl = D_dbl_buf;
    std::vector<double> &U_dbl = U_dbl_buf;
    if (!has_hierarchy) {
        lvls.clear();
        c_cp.clear();
        c_ci.clear();
        c_cx.clear();
        int cur_n = n0;
        const std::vector<int> *cur_cp = &cp0;
        const std::vector<int> *cur_ci = &ci0;
        const std::vector<double> *cur_cx = &cx_in;
        while (cur_n > coarsest_max && (int)lvls.size() < 4) {
            Level L;
            split_csc_to_lu_pattern(cur_n, *cur_cp, *cur_ci, L);
            if (lvls.empty()) setup_level_slabs(L, par_min, par_slab);
            else L.nt_c = 1;
            fill_lu_values(cur_n, *cur_cp, *cur_ci, *cur_cx, L, D_dbl, U_dbl);
            const int nc = build_agg(L, D_dbl, U_dbl, L.agg);
            if (nc <= 0 || nc >= (int)(0.75 * cur_n)) break;
            L.nc = nc;
            std::vector<int> cp_c, ci_c;
            build_galerkin_pattern(L, cp_c, ci_c);
            std::vector<double> cx_c;
            scatter_galerkin_values(L, D_dbl, U_dbl, nc, cp_c, cx_c);
            L.rc.resize((size_t)nc);
            L.ec.resize((size_t)nc);
            lvls.push_back(std::move(L));
            c_cp.push_back(std::move(cp_c));
            c_ci.push_back(std::move(ci_c));
            c_cx.push_back(std::move(cx_c));
            cur_n = nc;
            cur_cp = &c_cp.back();
            cur_ci = &c_ci.back();
            cur_cx = &c_cx.back();
        }
        if (lvls.empty()) {
            use_amg = false;
            direct.set_pattern(n0, cp0, ci0);
            return direct.factor(cx_in);
        }
        direct.set_pattern(cur_n, *cur_cp, *cur_ci);
        has_hierarchy = true;
        bf0.resize((size_t)n0);
        xf0.resize((size_t)n0);
        return direct.factor(*cur_cx);
    } else {
        // Fast O(nnz) refactor reusing aggregation & coarse CSC patterns + symbolic factor!
        const std::vector<int> *cur_cp = &cp0;
        const std::vector<int> *cur_ci = &ci0;
        const std::vector<double> *cur_cx = &cx_in;
        for (size_t l = 0; l < lvls.size(); l++) {
            Level &L = lvls[l];
            fill_lu_values(L.n, *cur_cp, *cur_ci, *cur_cx, L, D_dbl, U_dbl);
            scatter_galerkin_values(L, D_dbl, U_dbl, L.nc, c_cp[l], c_cx[l]);
            cur_cp = &c_cp[l];
            cur_ci = &c_ci[l];
            cur_cx = &c_cx[l];
        }
        return direct.factor(*cur_cx);
    }
}

void ScalarCoarseSolver::cycle_f32(int lvl, const float *b, float *x) const
{
    const Level &L = lvls[(size_t)lvl];
    const int n = L.n, nc = L.nc;
    const int *lp = L.lptr.data(), *lc = L.lcol.data();
    const float *lv = L.lval.data();
    const int *up = L.uptr.data(), *uc = L.ucol.data();
    const float *uv = L.uval.data(), *di = L.dinv.data();
    const int *ag = L.agg.data();
    float *rc = L.rc.data();
    float *ec = L.ec.data();
    const bool par_lvl = (L.nt_c > 1 && fsspin::threads() >= L.nt_c);

    // 1. Pre-smooth (serial Eisenstat SGS or parallel L1-Block-SGS) + residual restriction
    if (par_lvl) {
        const int nt_c = L.nt_c;
        const int *slo = L.slab_lo.data();
        const int *ls = L.l_split.data();
        const float *dl = L.delta.data(), *tdi = L.tdinv.data();
        const int *ap = L.agg_ptr.data(), *an = L.agg_nodes.data();
        auto fwd_w = [&](int tid) {
            const int lo = slo[tid], hi = slo[tid + 1];
            for (int i = lo; i < hi; i++) {
                float s = b[i];
                for (int k = ls[i]; k < lp[i + 1]; k++) s -= lv[k] * x[lc[k]];
                x[i] = tdi[i] * s;
            }
        };
        fsspin::pfor(nt_c, fwd_w);
        // Fused exact L1-Eisenstat residual + race-free restriction
        auto res_rest_w = [&](int tid) {
            const int clo = (int)((long long)nc * tid / nt_c);
            const int chi = (int)((long long)nc * (tid + 1) / nt_c);
            for (int a = clo; a < chi; a++) {
                float sum = 0.0f;
                for (int kk = ap[a]; kk < ap[a + 1]; kk++) {
                    const int i = an[kk];
                    float s = dl[i] * x[i];
                    for (int k = lp[i]; k < ls[i]; k++) s -= lv[k] * x[lc[k]];
                    for (int k = up[i]; k < up[i + 1]; k++) s -= uv[k] * x[uc[k]];
                    sum += s;
                }
                rc[a] = sum;
            }
        };
        fsspin::pfor(nt_c, res_rest_w);
    } else {
        std::memset(rc, 0, (size_t)nc * sizeof(float));
        for (int i = 0; i < n; i++) {
            float s = b[i];
            for (int k = lp[i]; k < lp[i + 1]; k++) s -= lv[k] * x[lc[k]];
            x[i] = di[i] * s;
        }
        // Exact Eisenstat identity: since (D + L) x == b, r = b - A x == -U x!
        for (int i = 0; i < n; i++) {
            float s = 0.0f;
            for (int k = up[i]; k < up[i + 1]; k++) s += uv[k] * x[uc[k]];
            rc[ag[i]] -= s;
        }
    }

    // 2. Coarse-grid solve
    if (lvl + 1 == (int)lvls.size()) {
        direct.solve_f32(rc, ec);
    } else {
        cycle_f32(lvl + 1, rc, ec);
    }

    // 3. Prolong + Post-smooth (exact adjoint of pre-smooth -> exact symmetric SPD smoother!)
    const float om = omega_p;
    if (par_lvl) {
        const int nt_c = L.nt_c;
        const int *slo = L.slab_lo.data();
        const int *us = L.u_split.data();
        const float *dl = L.delta.data(), *tdi = L.tdinv.data();
        float *x2 = L.x2buf.data();
        auto prol_w = [&](int tid) {
            const int lo = slo[tid], hi = slo[tid + 1];
            if (om == 1.0f) {
                for (int i = lo; i < hi; i++) x2[i] = x[i] + ec[ag[i]];
            } else {
                for (int i = lo; i < hi; i++) x2[i] = x[i] + om * ec[ag[i]];
            }
        };
        fsspin::pfor(nt_c, prol_w);
        // Exact adjoint backward L1-Block-GS: (D + Delta + U_in) x = b + Delta x2 - L x2 - U_out x2
        auto bwd_w = [&](int tid) {
            const int lo = slo[tid], hi = slo[tid + 1];
            for (int i = hi - 1; i >= lo; i--) {
                float s = b[i] + dl[i] * x2[i];
                for (int k = lp[i]; k < lp[i + 1]; k++) s -= lv[k] * x2[lc[k]];
                for (int k = us[i]; k < up[i + 1]; k++) s -= uv[k] * x2[uc[k]];
                for (int k = up[i]; k < us[i]; k++) s -= uv[k] * x[uc[k]];
                x[i] = tdi[i] * s;
            }
        };
        fsspin::pfor(nt_c, bwd_w);
    } else {
        if (om == 1.0f) {
            for (int i = 0; i < n; i++) x[i] += ec[ag[i]];
        } else {
            for (int i = 0; i < n; i++) x[i] += om * ec[ag[i]];
        }
        for (int i = n - 1; i >= 0; i--) {
            float s = b[i];
            for (int k = lp[i]; k < lp[i + 1]; k++) s -= lv[k] * x[lc[k]];
            for (int k = up[i]; k < up[i + 1]; k++) s -= uv[k] * x[uc[k]];
            x[i] = di[i] * s;
        }
    }
}

void ScalarCoarseSolver::solve_f32(const float *bp, float *xp) const
{
    if (!use_amg) { direct.solve_f32(bp, xp); return; }
    if (top_iters <= 1) {
        cycle_f32(0, bp, xp);
    } else {
        // 2-step FCG on top coarse level A_c
        const Level &L0 = lvls[0];
        if ((int)sc1.size() != n0) {
            sc1.resize((size_t)n0); sv1.resize((size_t)n0);
            sc2.resize((size_t)n0);
            stv.resize((size_t)n0);
        }
        float *c1 = sc1.data(), *v1 = sv1.data(), *c2 = sc2.data(), *tv = stv.data();
        const bool par0 = (L0.nt_c > 1 && fsspin::threads() >= L0.nt_c);
        cycle_f32(0, bp, c1);
        double rho1 = 0.0, alpha1 = 0.0;
        if (par0) {
            const int nt_c = L0.nt_c;
            const int *slo = L0.slab_lo.data();
            const int *lp = L0.lptr.data(), *lc = L0.lcol.data();
            const float *lv = L0.lval.data();
            const int *up = L0.uptr.data(), *uc = L0.ucol.data();
            const float *uv = L0.uval.data(), *dg = L0.diag.data();
            fsspin::RedSlot acc[64] = {};
            auto sp1 = [&](int tid) {
                const int lo = slo[tid], hi = slo[tid + 1];
                double r1 = 0.0, a1 = 0.0;
                for (int i = lo; i < hi; i++) {
                    float s = dg[i] * c1[i];
                    for (int k = lp[i]; k < lp[i + 1]; k++) s += lv[k] * c1[lc[k]];
                    for (int k = up[i]; k < up[i + 1]; k++) s += uv[k] * c1[uc[k]];
                    v1[i] = s;
                    const double ci = (double)c1[i];
                    r1 += ci * (double)s;
                    a1 += ci * (double)bp[i];
                }
                acc[tid].v[0] = r1; acc[tid].v[1] = a1;
            };
            fsspin::pfor(nt_c, sp1);
            for (int t = 0; t < nt_c; t++) { rho1 += acc[t].v[0]; alpha1 += acc[t].v[1]; }
        } else {
            const int *lp = L0.lptr.data(), *lc = L0.lcol.data();
            const float *lv = L0.lval.data();
            const int *up = L0.uptr.data(), *uc = L0.ucol.data();
            const float *uv = L0.uval.data(), *dg = L0.diag.data();
            double r1 = 0.0, a1 = 0.0;
            for (int i = 0; i < n0; i++) {
                float s = dg[i] * c1[i];
                for (int k = lp[i]; k < lp[i + 1]; k++) s += lv[k] * c1[lc[k]];
                for (int k = up[i]; k < up[i + 1]; k++) s += uv[k] * c1[uc[k]];
                v1[i] = s;
                const double ci = (double)c1[i];
                r1 += ci * (double)s;
                a1 += ci * (double)bp[i];
            }
            rho1 = r1; alpha1 = a1;
        }
        if (!(rho1 > 1e-30)) {
            std::memcpy(xp, c1, (size_t)n0 * sizeof(float));
        } else {
            const double s1 = alpha1 / rho1;
            const float fs1 = (float)s1;
            auto scaled_c1 = [&] {
                if (par0) {
                    const int *slo = L0.slab_lo.data();
                    auto sc_w = [&](int tid) {
                        const int lo = slo[tid], hi = slo[tid + 1];
                        for (int i = lo; i < hi; i++) xp[i] = fs1 * c1[i];
                    };
                    fsspin::pfor(L0.nt_c, sc_w);
                } else {
                    for (int i = 0; i < n0; i++) xp[i] = fs1 * c1[i];
                }
            };
            double rn2 = 0.0, tn2 = 0.0;
            if (par0) {
                const int nt_c = L0.nt_c;
                const int *slo = L0.slab_lo.data();
                fsspin::RedSlot acc[64] = {};
                auto tv_w = [&](int tid) {
                    const int lo = slo[tid], hi = slo[tid + 1];
                    double r2 = 0.0, t2 = 0.0;
                    for (int i = lo; i < hi; i++) {
                        const float ri = bp[i], ti = ri - fs1 * v1[i];
                        tv[i] = ti;
                        r2 += (double)ri * (double)ri;
                        t2 += (double)ti * (double)ti;
                    }
                    acc[tid].v[0] = r2; acc[tid].v[1] = t2;
                };
                fsspin::pfor(nt_c, tv_w);
                for (int t = 0; t < nt_c; t++) { rn2 += acc[t].v[0]; tn2 += acc[t].v[1]; }
            } else {
                for (int i = 0; i < n0; i++) {
                    const float ri = bp[i], ti = ri - fs1 * v1[i];
                    tv[i] = ti;
                    rn2 += (double)ri * (double)ri;
                    tn2 += (double)ti * (double)ti;
                }
            }
            if (tn2 <= top_early * rn2) {
                scaled_c1();
            } else {
                cycle_f32(0, tv, c2);
                double gamma = 0.0, beta = 0.0, alpha2 = 0.0;
                if (par0) {
                    const int nt_c = L0.nt_c;
                    const int *slo = L0.slab_lo.data();
                    const int *lp = L0.lptr.data(), *lc = L0.lcol.data();
                    const float *lv = L0.lval.data();
                    const int *up = L0.uptr.data(), *uc = L0.ucol.data();
                    const float *uv = L0.uval.data(), *dg = L0.diag.data();
                    fsspin::RedSlot acc[64] = {};
                    auto sp2 = [&](int tid) {
                        const int lo = slo[tid], hi = slo[tid + 1];
                        double g = 0.0, b = 0.0, a2 = 0.0;
                        for (int i = lo; i < hi; i++) {
                            float s = dg[i] * c2[i];
                            for (int k = lp[i]; k < lp[i + 1]; k++) s += lv[k] * c2[lc[k]];
                            for (int k = up[i]; k < up[i + 1]; k++) s += uv[k] * c2[uc[k]];
                            const double ci = (double)c2[i];
                            g += ci * (double)v1[i];
                            b += ci * (double)s;
                            a2 += ci * (double)tv[i];
                        }
                        acc[tid].v[0] = g; acc[tid].v[1] = b; acc[tid].v[2] = a2;
                    };
                    fsspin::pfor(nt_c, sp2);
                    for (int t = 0; t < nt_c; t++) {
                        gamma += acc[t].v[0]; beta += acc[t].v[1]; alpha2 += acc[t].v[2];
                    }
                } else {
                    const int *lp = L0.lptr.data(), *lc = L0.lcol.data();
                    const float *lv = L0.lval.data();
                    const int *up = L0.uptr.data(), *uc = L0.ucol.data();
                    const float *uv = L0.uval.data(), *dg = L0.diag.data();
                    double g = 0.0, b = 0.0, a2 = 0.0;
                    for (int i = 0; i < n0; i++) {
                        float s = dg[i] * c2[i];
                        for (int k = lp[i]; k < lp[i + 1]; k++) s += lv[k] * c2[lc[k]];
                        for (int k = up[i]; k < up[i + 1]; k++) s += uv[k] * c2[uc[k]];
                        const double ci = (double)c2[i];
                        g += ci * (double)v1[i];
                        b += ci * (double)s;
                        a2 += ci * (double)tv[i];
                    }
                    gamma = g; beta = b; alpha2 = a2;
                }
                const double denom = beta - (gamma * gamma) / rho1;
                if (denom > 1e-30) {
                    const double tau2 = alpha2 / denom;
                    const double tau1 = (alpha1 - tau2 * gamma) / rho1;
                    const float ft1 = (float)tau1, ft2 = (float)tau2;
                    if (par0) {
                        const int nt_c = L0.nt_c;
                        const int *slo = L0.slab_lo.data();
                        auto comb_w = [&](int tid) {
                            const int lo = slo[tid], hi = slo[tid + 1];
                            for (int i = lo; i < hi; i++) xp[i] = ft1 * c1[i] + ft2 * c2[i];
                        };
                        fsspin::pfor(nt_c, comb_w);
                    } else {
                        for (int i = 0; i < n0; i++) xp[i] = ft1 * c1[i] + ft2 * c2[i];
                    }
                } else {
                    scaled_c1();
                }
            }
        }
    }
}

void ScalarCoarse::build(const Model &m, const std::vector<ThermalTie> &ties, const std::vector<ThermalGapPt> &gaps, int nt_hint)
{
    n_fine = m.n_nodes;
    c1.assign((size_t)n_fine, -1);
    c2.assign((size_t)n_fine, -1);
    nc = 0;
    const int E = m.n_elems;
    for (int e = 0; e < E; e++) {
        const int *t = &m.tets[10 * (size_t)e];
        for (int a = 0; a < 4; a++) {
            const int v = t[a];
            if (c1[(size_t)v] < 0) c1[(size_t)v] = nc++;
        }
    }
    for (int e = 0; e < E; e++) {
        const int *t = &m.tets[10 * (size_t)e];
        for (int edge = 0; edge < 6; edge++) {
            const int vm = t[4 + edge];
            if (c1[(size_t)vm] < 0) {
                c1[(size_t)vm] = c1[(size_t)t[FS_TH_EDGE_I[edge]]];
                c2[(size_t)vm] = c1[(size_t)t[FS_TH_EDGE_J[edge]]];
            }
        }
    }
    // Build restriction CSR: coarse node -> incident fine nodes
    std::vector<int> cnt((size_t)nc, 0);
    for (int v = 0; v < n_fine; v++) {
        if (c1[(size_t)v] >= 0) cnt[(size_t)c1[(size_t)v]]++;
        if (c2[(size_t)v] >= 0) cnt[(size_t)c2[(size_t)v]]++;
    }
    rptr.assign((size_t)nc + 1, 0);
    for (int c = 0; c < nc; c++) rptr[(size_t)c + 1] = rptr[(size_t)c] + cnt[(size_t)c];
    rcol.resize((size_t)rptr[(size_t)nc]);
    rw.resize((size_t)rptr[(size_t)nc]);
    rwf.resize((size_t)rptr[(size_t)nc]);
    c1_b.resize((size_t)n_fine);
    c2_b.resize((size_t)n_fine);
    has_orphans = false;
    std::vector<int> cur = rptr;
    for (int v = 0; v < n_fine; v++) {
        if (c1[(size_t)v] >= 0) {
            if (c2[(size_t)v] < 0) {
                const int p = cur[(size_t)c1[(size_t)v]]++;
                rcol[(size_t)p] = v;
                rw[(size_t)p] = 1.0;
                rwf[(size_t)p] = 1.0f;
                c1_b[(size_t)v] = c1[(size_t)v];
                c2_b[(size_t)v] = c1[(size_t)v];
            } else {
                const int p1 = cur[(size_t)c1[(size_t)v]]++;
                rcol[(size_t)p1] = v;
                rw[(size_t)p1] = 0.5;
                rwf[(size_t)p1] = 0.5f;
                const int p2 = cur[(size_t)c2[(size_t)v]]++;
                rcol[(size_t)p2] = v;
                rw[(size_t)p2] = 0.5;
                rwf[(size_t)p2] = 0.5f;
                c1_b[(size_t)v] = c1[(size_t)v];
                c2_b[(size_t)v] = c2[(size_t)v];
            }
        } else {
            has_orphans = true;
            c1_b[(size_t)v] = 0;
            c2_b[(size_t)v] = 0;
        }
    }

    // Collect lower-triangle CSC sparsity pattern via 2-pass flat CSR (zero per-column heap vectors!)
    std::vector<int> raw_cnt((size_t)nc, 1); // +1 for diagonal
    auto count_pair = [&](int a, int b) {
        if (a < 0 || b < 0) return;
        raw_cnt[(size_t)std::min(a, b)]++;
    };
    auto for_each_fine_group_pair = [&](const int *nds, int k, auto &&fn) {
        int clist[24];
        int ncl = 0;
        auto push_c = [&](int c) {
            if (c < 0) return;
            for (int q = 0; q < ncl; q++) if (clist[q] == c) return;
            if (ncl < 24) clist[ncl++] = c;
        };
        for (int i = 0; i < k; i++) {
            const int v = nds[i];
            if (v < 0) continue;
            push_c(c1[(size_t)v]);
            push_c(c2[(size_t)v]);
        }
        for (int i = 0; i < ncl; i++)
            for (int j = i + 1; j < ncl; j++) fn(clist[i], clist[j]);
    };
    // Every pair of coarse nodes that an element, a tie or a gap couples. The scatter relies on seeing the pairs of the count.
    auto for_each_pair = [&](auto &&fn) {
        for (int e = 0; e < E; e++) {
            const int *t = &m.tets[10 * (size_t)e];
            const int cc[4] = {c1[(size_t)t[0]], c1[(size_t)t[1]], c1[(size_t)t[2]], c1[(size_t)t[3]]};
            for (int a = 0; a < 4; a++)
                for (int b = a + 1; b < 4; b++) fn(cc[a], cc[b]);
        }
        for (const auto &tp : ties) {
            int nds[7];
            nds[0] = tp.slave;
            for (int a = 0; a < 6; a++) nds[1 + a] = tp.master[a];
            for_each_fine_group_pair(nds, 7, fn);
        }
        for (size_t gi = 0; gi < gaps.size(); gi++) {
            const auto &gp = gaps[gi];
            if (gi > 0 && gp.ns == gaps[gi - 1].ns &&
                std::memcmp(gp.s_nd, gaps[gi - 1].s_nd, (size_t)gp.ns * sizeof(int)) == 0 &&
                std::memcmp(gp.m_nd, gaps[gi - 1].m_nd, 6 * sizeof(int)) == 0) continue;
            int nds[12];
            int k = 0;
            for (int a = 0; a < gp.ns; a++) nds[k++] = gp.s_nd[a];
            for (int b = 0; b < 6; b++) nds[k++] = gp.m_nd[b];
            for_each_fine_group_pair(nds, k, fn);
        }
    };
    for_each_pair(count_pair);
    std::vector<int> raw_ptr((size_t)nc + 1, 0);
    for (int j = 0; j < nc; j++) raw_ptr[(size_t)j + 1] = raw_ptr[(size_t)j] + raw_cnt[(size_t)j];
    std::vector<int> raw_ci((size_t)raw_ptr[(size_t)nc]);
    std::vector<int> raw_cur = raw_ptr;
    for (int j = 0; j < nc; j++) raw_ci[(size_t)raw_cur[(size_t)j]++] = j;
    auto scatter_pair = [&](int a, int b) {
        if (a < 0 || b < 0) return;
        const int j = std::min(a, b), i = std::max(a, b);
        raw_ci[(size_t)raw_cur[(size_t)j]++] = i;
    };
    for_each_pair(scatter_pair);

    sort_unique_columns(nc, raw_ptr, raw_ci, nt_hint >= 2, cp, ci);

    // Precompute CSC offsets for all elements (10 upper-tri entries per element: (a,b) with 0<=a<=b<4)
    elem_pos.resize(10 * (size_t)E);
    auto fill_epos = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t e_i = lo; e_i < hi; e_i++) {
            const int e = (int)e_i;
            const int *t = &m.tets[10 * (size_t)e];
            const int cc[4] = {c1[(size_t)t[0]], c1[(size_t)t[1]], c1[(size_t)t[2]], c1[(size_t)t[3]]};
            int idx = 0;
            for (int a = 0; a < 4; a++) {
                for (int b = a; b < 4; b++) {
                    elem_pos[10 * (size_t)e + (size_t)idx++] = find_pos(cc[a], cc[b]);
                }
            }
        }
    };
    if (nt_hint >= 2 && fsspin::threads() >= 2 && E >= 1024) fsspin::prange(E, fill_epos);
    else fill_epos(0, E);

    // Partition CSC positions across threads for race-free parallel coarse Galerkin assembly
    c_nt = (nt_hint >= 2 && E >= 1024 && !ci.empty()) ? nt_hint : 1;
    cpos_lo.resize((size_t)c_nt + 1);
    const int nnz_all = (int)ci.size();
    for (int t = 0; t <= c_nt; t++) cpos_lo[(size_t)t] = (int)((long long)nnz_all * t / c_nt);
    cel_in.assign((size_t)c_nt, {});
    cel_bd.assign((size_t)c_nt, {});
        // An element whose entries all lie in the range of one thread goes to in, else to bd of every thread it touches
        auto classify = [&](int e, std::vector<std::vector<int>> &in, std::vector<std::vector<int>> &bd) {
            const int *pos = &elem_pos[10 * (size_t)e];
            int mn = pos[0], mx = pos[0];
            for (int k = 1; k < 10; k++) {
                if (pos[k] < mn) mn = pos[k];
                if (pos[k] > mx) mx = pos[k];
            }
            int t0 = 0;
            while (t0 + 1 < c_nt && cpos_lo[(size_t)t0 + 1] <= mn) t0++;
            int t1 = t0;
            while (t1 + 1 < c_nt && cpos_lo[(size_t)t1 + 1] <= mx) t1++;
            if (t0 == t1) {
                in[(size_t)t0].push_back(e);
            } else {
                for (int t = t0; t <= t1; t++) {
                    const int lo = cpos_lo[(size_t)t], hi = cpos_lo[(size_t)t + 1];
                    bool hit = false;
                    for (int k = 0; k < 10; k++) if (pos[k] >= lo && pos[k] < hi) { hit = true; break; }
                    if (hit) bd[(size_t)t].push_back(e);
                }
            }
        };
    if (c_nt > 1) {
        if (fsspin::threads() >= c_nt && E >= 4096) {
            std::vector<std::vector<std::vector<int>>> lin((size_t)c_nt, std::vector<std::vector<int>>((size_t)c_nt));
            std::vector<std::vector<std::vector<int>>> lbd((size_t)c_nt, std::vector<std::vector<int>>((size_t)c_nt));
            auto part_c = [&](int ptid) {
                const int elo = (int)((long long)E * ptid / c_nt);
                const int ehi = (int)((long long)E * (ptid + 1) / c_nt);
                auto &mi = lin[(size_t)ptid];
                auto &mb = lbd[(size_t)ptid];
                for (int t = 0; t < c_nt; t++) mi[(size_t)t].reserve((size_t)((ehi - elo) / c_nt + 32));
                for (int e = elo; e < ehi; e++) classify(e, mi, mb);
            };
            fsspin::pfor(c_nt, part_c);
            auto merge_c = [&](int tid) {
                size_t ni = 0, nb = 0;
                for (int p = 0; p < c_nt; p++) { ni += lin[(size_t)p][(size_t)tid].size(); nb += lbd[(size_t)p][(size_t)tid].size(); }
                cel_in[(size_t)tid].reserve(ni);
                cel_bd[(size_t)tid].reserve(nb);
                for (int p = 0; p < c_nt; p++) {
                    cel_in[(size_t)tid].insert(cel_in[(size_t)tid].end(), lin[(size_t)p][(size_t)tid].begin(), lin[(size_t)p][(size_t)tid].end());
                    cel_bd[(size_t)tid].insert(cel_bd[(size_t)tid].end(), lbd[(size_t)p][(size_t)tid].begin(), lbd[(size_t)p][(size_t)tid].end());
                }
            };
            fsspin::pfor(c_nt, merge_c);
        } else {
            for (int t = 0; t < c_nt; t++) cel_in[(size_t)t].reserve((size_t)(E / c_nt + 64));
            for (int e = 0; e < E; e++) classify(e, cel_in, cel_bd);
        }
    }
}

// Add symmetric rank-1 outer product coef * v_c v_c^T into CSC lower-triangle values cx
void ScalarCoarse::add_rank1_fine(const int *nds, const double *vals, int count, double scale,
                                  const std::vector<char> &fixed, std::vector<double> &cx) const
{
    if (scale == 0.0) return;
    int cid[24];
    double cw[24];
    int m = 0;
    auto push = [&](int c, double w) {
        if (c < 0 || w == 0.0) return;
        for (int i = 0; i < m; i++) {
            if (cid[i] == c) { cw[i] += w; return; }
        }
        if (m < 24) { cid[m] = c; cw[m] = w; m++; }
    };
    for (int i = 0; i < count; i++) {
        const int v = nds[i];
        if (v < 0 || fixed[(size_t)v]) continue;
        const double w = vals[i];
        if (w == 0.0) continue;
        const int a = c1[(size_t)v], b = c2[(size_t)v];
        if (b < 0) push(a, w);
        else { push(a, 0.5 * w); push(b, 0.5 * w); }
    }
    for (int i = 0; i < m; i++) {
        const double si = scale * cw[i];
        if (si == 0.0) continue;
        for (int j = i; j < m; j++) {
            const double v = si * cw[j];
            if (v != 0.0) cx[(size_t)find_pos(cid[i], cid[j])] += v;
        }
    }
}

void ScalarCoarse::restrict_to(const Vec &rf, const std::vector<char> &fixed, Vec &rc) const
{
    rc.resize((size_t)nc);
    const double *rp = rf.data();
    double *cp_out = rc.data();
    const char *fx = fixed.data();
    auto body = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t c = lo; c < hi; c++) {
            double s = 0.0;
            for (int k = rptr[(size_t)c]; k < rptr[(size_t)c + 1]; k++) {
                const int v = rcol[(size_t)k];
                if (!fx[v]) s += rw[(size_t)k] * rp[v];
            }
            cp_out[c] = s;
        }
    };
    if (fsspin::threads() >= 2 && nc > 256) {
        fsspin::prange(nc, body);
    } else {
#pragma omp parallel for schedule(static) if (nc > 4096)
        for (int c = 0; c < nc; c++) body(c, c + 1);
    }
}

void ScalarCoarse::prolong_add_f32(const float *ep, const std::vector<char> &fixed,
                                   const std::vector<int> &nlo_ref,
                                   const std::vector<std::vector<int>> &fixed_thr,
                                   float *zp, int nt_use) const
{
    const int * __restrict__ a1 = c1_b.data();
    const int * __restrict__ a2 = c2_b.data();
    if (!has_orphans) {
        auto worker = [&](int tid) {
            const int lo = nlo_ref[(size_t)tid], hi = nlo_ref[(size_t)tid + 1];
            for (int v = lo; v < hi; v++) zp[v] += 0.5f * (ep[a1[v]] + ep[a2[v]]);
            for (int i : fixed_thr[(size_t)tid]) zp[i] = 0.0f;
        };
        if (nt_use > 1 && fsspin::threads() >= nt_use) {
            fsspin::pfor(nt_use, worker);
        } else if (nt_use > 1) {
#pragma omp parallel num_threads(nt_use)
            worker(omp_get_thread_num());
        } else {
            worker(0);
        }
    } else {
        const char *fx = fixed.data();
        const int *c1p = c1.data();
        auto worker = [&](int tid) {
            const int lo = nlo_ref[(size_t)tid], hi = nlo_ref[(size_t)tid + 1];
            for (int v = lo; v < hi; v++) {
                if (!fx[v] && c1p[v] >= 0) zp[v] += 0.5f * (ep[a1[v]] + ep[a2[v]]);
            }
        };
        if (nt_use > 1 && fsspin::threads() >= nt_use) {
            fsspin::pfor(nt_use, worker);
        } else if (nt_use > 1) {
#pragma omp parallel num_threads(nt_use)
            worker(omp_get_thread_num());
        } else {
            worker(0);
        }
    }
}

// Assemble symmetric coarse Galerkin matrix A_c = P^T A_sym P and factor it
void ThermalProblem::build_or_refresh_precond(bool force_rebuild, bool force_lmax)
{
    const double t0_clk = th_now();
    // Fast skip if linear step, constant film h, same step & same inv_dt!
    if (!force_rebuild && step_linear && !step_has_film_amp &&
        cached_precond_step == cur_step &&
        std::fabs(cached_precond_inv_dt - cur_inv_dt) <= 1e-13 * std::max(1.0, cur_inv_dt)) {
        t_precond += th_now() - t0_clk;
        return;
    }

    // Mass-dominated transient fast path: A = K + (1/dt)M has O(1) condition number with no low-freq 1/h^2 modes;
    // pure Jacobi (deg=1) or Chebyshev skips coarse assembly/factor/solve completely and stays strictly SPD!
    const bool want_mass_skip = (cur_inv_dt > 0.0 && mass_thresh > 0.0 && mass_thresh < 1.0 &&
                                 mass_diag_ratio >= mass_thresh &&
                                 (ties.empty() || mass_allow_ties) && gaps.empty());
    mass_skip_coarse = want_mass_skip;
    if (mass_skip_coarse) {
        if (mass_cheb_deg > 1) {
            const bool need_lmax = force_lmax || (cheb_lmax_step != cur_step) ||
                ((cheb_lmax_inv_dt > 0.0) != (cur_inv_dt > 0.0)) ||
                (cur_inv_dt > 0.0 && (cur_inv_dt > 1.5 * cheb_lmax_inv_dt || cheb_lmax_inv_dt > 1.5 * cur_inv_dt));
            if (need_lmax) {
                const double t_l0 = prof_en ? th_now() : 0.0;
                estimate_cheb_lmax();
                cheb_lmax_step = cur_step;
                cheb_lmax_inv_dt = cur_inv_dt;
                if (prof_en) t_pre_lmax += th_now() - t_l0;
                if (cached_precond_step != cur_step) precond_builds++;
                else precond_refreshes++;
            }
        }
        cached_precond_step = cur_step;
        cached_precond_inv_dt = cur_inv_dt;
        t_precond += th_now() - t0_clk;
        return;
    }

    ensure_coarse_built();
    const size_t nnz = coarse.ci.size();
    const bool can_cache_linear_km = (step_linear && !step_has_film_amp);

    if (can_cache_linear_km && linear_coarse_cached) {
        // Fast O(nnz) AXPY: Ac = Kc + inv_dt * Mc
        double *ac = coarse_Ac.data();
        const double *kc = coarse_Kc.data(), *mc = coarse_Mc.data();
        const double idt = cur_inv_dt;
        if (nt > 1 && fsspin::threads() >= 2 && nnz > 8192) {
            auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t k = lo; k < hi; k++) ac[k] = kc[k] + idt * mc[k];
            };
            fsspin::prange((long long)nnz, g);
        } else {
            for (size_t k = 0; k < nnz; k++) ac[k] = kc[k] + idt * mc[k];
        }
    } else {
        const bool split_km = can_cache_linear_km && !step_steady;
        if (split_km) {
            coarse_Kc.assign(nnz, 0.0);
            coarse_Mc.assign(nnz, 0.0);
        } else {
            coarse_Ac.assign(nnz, 0.0);
        }
        const char *fx = ts->fixed.data();

        const bool use_static_mc = has_linear_M4 && (cur_inv_dt == 0.0 || has_linear_C4);
        // Element 4x4 Galerkin assembly (parallelized race-free across CSC position slabs!)
        auto assemble_range = [&](int tid, int lo_p, int hi_p, bool all_elems) {
            static constexpr double ONE3[3] = {1.0, 1.0, 1.0};
            auto do_elem = [&](int e, bool interior) {
                const int *c = &m.tets[10 * (size_t)e];
                char free10[10];
                for (int a = 0; a < 10; a++) free10[a] = fx[c[a]] ? 0 : 1;
                double Cpos[4], kc10[10], mc10[10];
                if (use_static_mc) {
                    if (split_km) {
                        for (int g = 0; g < 4; g++) Cpos[g] = has_linear_C4 ? C4_base[4 * (size_t)e + (size_t)g] : 0.0;
                    } else {
                        for (int g = 0; g < 4; g++) Cpos[g] = (cur_inv_dt > 0.0 && has_linear_C4) ? std::max(0.0, cur_inv_dt * C4_base[4 * (size_t)e + (size_t)g]) : 0.0;
                    }
                    const int mid = m.single_material ? 0 : m.elem_mat[(size_t)e];
                    const double *kv = mat_fast[(size_t)mid].k0;
                    const double *ji = ji_of(e);
                    const double *wd = &m.wdet[4 * (size_t)e];
                    if (geom_aff[(size_t)e]) {
                        double m6[6];
                        th_tet10_gp_metric(ji, wd[0], kv, m6);
                        if (free10[0] && free10[1] && free10[2] && free10[3] && free10[4] &&
                            free10[5] && free10[6] && free10[7] && free10[8] && free10[9]) {
                            free_coarse_u10(4.0 * m6[0], 4.0 * m6[1], 4.0 * m6[2], 4.0 * m6[3], 4.0 * m6[4], 4.0 * m6[5], Cpos, kc10, mc10);
                        } else {
                            double Me[24];
                            std::memcpy(Me,      m6, 6 * sizeof(double));
                            std::memcpy(Me + 6,  m6, 6 * sizeof(double));
                            std::memcpy(Me + 12, m6, 6 * sizeof(double));
                            std::memcpy(Me + 18, m6, 6 * sizeof(double));
                            th_tet10_coarse_ke_ce_u10(N4, dN4, Me, Cpos, free10, kc10, mc10);
                        }
                    } else {
                        double Me[24];
                        for (int g = 0; g < 4; g++) th_tet10_gp_metric(ji + ji_step(e) * g, wd[g], kv, Me + 6 * g);
                        th_tet10_coarse_ke_ce_u10(N4, dN4, Me, Cpos, free10, kc10, mc10);
                    }
                } else {
                    // On-the-fly evaluation from last_Tp/last_Tpp (avoids writing global M4/C4_cur on every Newton iter!)
                    double Te[10], Tpe[10], Tg[4], Tpg[4];
                    for (int a = 0; a < 10; a++) Te[a] = last_Tp[c[a]];
                    th_tet10_eval_gp_T(Te, Tg);
                    if (cur_inv_dt > 0.0) {
                        for (int a = 0; a < 10; a++) Tpe[a] = last_Tpp[c[a]];
                        th_tet10_eval_gp_T(Tpe, Tpg);
                    }
                    const int mid = m.single_material ? 0 : m.elem_mat[(size_t)e];
                    const auto &mf = mat_fast[(size_t)mid];
                    const double *ji = ji_of(e);
                    const double *wd = &m.wdet[4 * (size_t)e];
                    if (cur_inv_dt > 0.0) {
                        for (int g = 0; g < 4; g++) {
                            double cp = 0.0, dcp = 0.0;
                            mf.eval_cp(Tg[g], cp, dcp);
                            Cpos[g] = std::max(0.0, wd[g] * mf.rho * cur_inv_dt * (cp + dcp * (Tg[g] - Tpg[g])));
                        }
                    } else {
                        Cpos[0] = Cpos[1] = Cpos[2] = Cpos[3] = 0.0;
                    }
                    if (geom_aff[(size_t)e] && mf.iso) {
                        double g6[6], kl[4], dk_u = 0.0;
                        th_tet10_gp_metric(ji, wd[0], ONE3, g6);
                        for (int g = 0; g < 4; g++) mf.eval_k_iso(Tg[g], kl[g], dk_u);
                        if (free10[0] && free10[1] && free10[2] && free10[3] && free10[4] &&
                            free10[5] && free10[6] && free10[7] && free10[8] && free10[9]) {
                            const double ksum = kl[0] + kl[1] + kl[2] + kl[3];
                            free_coarse_u10(ksum * g6[0], ksum * g6[1], ksum * g6[2], ksum * g6[3], ksum * g6[4], ksum * g6[5], Cpos, kc10, mc10);
                        } else {
                            double Me[24];
                            for (int g = 0; g < 4; g++)
                                for (int k = 0; k < 6; k++) Me[6 * g + k] = kl[g] * g6[k];
                            th_tet10_coarse_ke_ce_u10(N4, dN4, Me, Cpos, free10, kc10, mc10);
                        }
                    } else {
                        const auto &mp = elem_mat(m, e);
                        double Me[24];
                        for (int g = 0; g < 4; g++) {
                            double kv[3], dk[3];
                            mp.eval_k(Tg[g], kv, dk);
                            th_tet10_gp_metric(ji + ji_step(e) * g, wd[g], kv, Me + 6 * g);
                        }
                        th_tet10_coarse_ke_ce_u10(N4, dN4, Me, Cpos, free10, kc10, mc10);
                    }
                }
                const int *pos = &coarse.elem_pos[10 * (size_t)e];
                if (split_km) {
                    if (interior) {
                        for (int k = 0; k < 10; k++) {
                            const size_t p = (size_t)pos[k];
                            coarse_Kc[p] += kc10[k];
                            coarse_Mc[p] += mc10[k];
                        }
                    } else {
                        for (int k = 0; k < 10; k++) {
                            const int p = pos[k];
                            if (p >= lo_p && p < hi_p) {
                                coarse_Kc[(size_t)p] += kc10[k];
                                coarse_Mc[(size_t)p] += mc10[k];
                            }
                        }
                    }
                } else {
                    if (interior) {
                        for (int k = 0; k < 10; k++) coarse_Ac[(size_t)pos[k]] += kc10[k] + mc10[k];
                    } else {
                        for (int k = 0; k < 10; k++) {
                            const int p = pos[k];
                            if (p >= lo_p && p < hi_p) coarse_Ac[(size_t)p] += kc10[k] + mc10[k];
                        }
                    }
                }
            };
            if (all_elems) {
                for (int e = 0; e < E; e++) do_elem(e, true);
            } else {
                for (int e : coarse.cel_in[(size_t)tid]) do_elem(e, true);
                for (int e : coarse.cel_bd[(size_t)tid]) do_elem(e, false);
            }
        };
        if (coarse.c_nt > 1 && fsspin::threads() >= coarse.c_nt) {
            auto cw = [&](int tid) {
                assemble_range(tid, coarse.cpos_lo[(size_t)tid], coarse.cpos_lo[(size_t)tid + 1], false);
            };
            fsspin::pfor(coarse.c_nt, cw);
        } else {
            assemble_range(0, 0, (int)nnz, true);
        }

        std::vector<double> &Kdst = split_km ? coarse_Kc : coarse_Ac;

        // *FILM coarse Galerkin
        for (size_t i = 0; i < films.size(); i++) {
            const double h = std::max(0.0, cur_film_h[i]);
            if (h == 0.0) continue;
            const auto &pf = films[i];
            for (int p = 0; p < 3; p++) {
                coarse.add_rank1_fine(pf.nd, Ntri + 6 * p, 6, h * pf.w3[p], ts->fixed, Kdst);
            }
        }

        // *RADIATE coarse Galerkin
        for (const auto &pr : rads) {
            for (int p = 0; p < 3; p++) {
                const double ht = std::max(0.0, pr.ht3[p]);
                if (ht > 0.0) coarse.add_rank1_fine(pr.nd, Ntri + 6 * p, 6, ht, ts->fixed, Kdst);
            }
        }

        // *TIE coarse Galerkin
        for (const auto &tt : ties) {
            if (!tt.active) continue;
            int nds[7];
            double vals[7];
            nds[0] = tt.slave; vals[0] = 1.0;
            for (int a = 0; a < 6; a++) { nds[1 + a] = tt.master[a]; vals[1 + a] = -tt.w[a]; }
            coarse.add_rank1_fine(nds, vals, 7, tt.kappa, ts->fixed, Kdst);
        }

        // *GAP CONDUCTANCE coarse Galerkin
        for (const auto &gp : gaps) {
            const double wh = std::max(0.0, gp.wh);
            if (wh <= 0.0) continue;
            int nds[12];
            double vals[12];
            int k = 0;
            for (int a = 0; a < gp.ns; a++) { nds[k] = gp.s_nd[a]; vals[k] = gp.Ns[a]; k++; }
            for (int b = 0; b < 6; b++) { nds[k] = gp.m_nd[b]; vals[k] = -gp.Nm[b]; k++; }
            coarse.add_rank1_fine(nds, vals, k, wh, ts->fixed, Kdst);
        }

        if (split_km) {
            linear_coarse_cached = true;
            for (size_t k = 0; k < nnz; k++) coarse_Ac[k] = coarse_Kc[k] + cur_inv_dt * coarse_Mc[k];
        }
    }

    // Guard zero-diagonal coarse nodes (e.g., all fine nodes touching a corner are fixed)
    for (int j = 0; j < coarse.nc; j++) {
        const int dpos = coarse.cp[(size_t)j]; // lower-tri sorted: diagonal is first entry in column j!
        if (dpos < coarse.cp[(size_t)j + 1] && coarse.ci[(size_t)dpos] == j) {
            if (!(coarse_Ac[(size_t)dpos] > 0.0)) coarse_Ac[(size_t)dpos] = 1.0;
        }
    }

    const double t_asm_end = prof_en ? th_now() : 0.0;
    if (prof_en) t_pre_asm += t_asm_end - t0_clk;

    const bool had_sym = direct.use_amg ? direct.has_hierarchy : direct.direct.has_symbolic;
    const bool rebuild_hier = force_rebuild && (cached_precond_step != cur_step);
    direct.factor(coarse_Ac, rebuild_hier);
    if (!had_sym) precond_builds++;
    else precond_refreshes++;
    const double t_fac_end = prof_en ? th_now() : 0.0;
    if (prof_en) t_pre_fac += t_fac_end - t_asm_end;

    // Estimate max eigenvalue of D^{-1/2} A_sym D^{-1/2} (reuse within step unless inv_dt jumped >1.5x)
    const bool need_lmax = force_lmax || (cheb_lmax_step != cur_step) ||
        ((cheb_lmax_inv_dt > 0.0) != (cur_inv_dt > 0.0)) ||
        (cur_inv_dt > 0.0 && (cur_inv_dt > 1.5 * cheb_lmax_inv_dt || cheb_lmax_inv_dt > 1.5 * cur_inv_dt));
    if (need_lmax) {
        estimate_cheb_lmax();
        cheb_lmax_step = cur_step;
        cheb_lmax_inv_dt = cur_inv_dt;
        if (prof_en) t_pre_lmax += th_now() - t_fac_end;
    }

    cached_precond_step = cur_step;
    cached_precond_inv_dt = cur_inv_dt;
    t_precond += th_now() - t0_clk;
}

void ThermalProblem::estimate_cheb_lmax()
{
    int K = 3;
    if (const char *ek = std::getenv("FS_TH_LANCZOS_K")) {
        if (*ek) K = std::max(3, std::min(16, std::atoi(ek)));
    }
    double alpha[16] = {}, beta[16] = {};
    int m_steps = 0;
    const char *fx = ts->fixed.data();

    if (use_f32_pmg()) {
        lanc_qf.resize((size_t)N);
        lanc_qpf.resize((size_t)N);
        lanc_wf.resize((size_t)N);
        lanc_dsf.resize((size_t)N);
        zf_a.resize((size_t)N);
        wf_s.resize((size_t)N);
        float *qp = lanc_qf.data(), *qpp = lanc_qpf.data(), *wp = lanc_wf.data();
        float *ds = lanc_dsf.data(), *up = zf_a.data(), *sp = wf_s.data();
        const float *dif = dinvf.data();
        fsspin::RedSlot acc[64] = {};

        auto init_w = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            double s = 0.0;
            for (int i = lo; i < hi; i++) {
                qpp[i] = 0.0f;
                if (fx[i]) {
                    qp[i] = 0.0f;
                    ds[i] = 0.0f;
                } else {
                    ds[i] = std::sqrt(dif[i]);
                    uint32_t h = (uint32_t)(i + 1) * 2654435761u;
                    h ^= h >> 13;
                    const float v = (float)(int32_t)h * (1.0f / 2147483648.0f);
                    qp[i] = v;
                    s += (double)v * (double)v;
                }
            }
            acc[tid].v[0] = s;
        };
        run_slabs(init_w);
        double nrm2 = 0.0;
        for (int t = 0; t < nt; t++) nrm2 += acc[t].v[0];
        if (!(nrm2 > 0.0)) { cheb_lmax = 1.0; return; }
        const float inv0 = (float)(1.0 / std::sqrt(nrm2));
        auto prep0 = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            for (int i = lo; i < hi; i++) {
                const float qi = qp[i] * inv0;
                qp[i] = qi;
                up[i] = qi * ds[i];
            }
        };
        run_slabs(prep0);

        for (int k = 0; k < K; k++) {
            auto step_a = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                apply_sym_f32_slab(tid, up, sp);
                double s = 0.0;
                for (int i = lo; i < hi; i++) {
                    const float wi = sp[i] * ds[i];
                    wp[i] = wi;
                    s += (double)qp[i] * (double)wi;
                }
                acc[tid].v[0] = s;
            };
            run_slabs(step_a);
            double a = 0.0;
            for (int t = 0; t < nt; t++) a += acc[t].v[0];
            alpha[k] = a;
            m_steps = k + 1;
            const float fa = (float)a;
            const float fbm1 = (k > 0) ? (float)beta[k - 1] : 0.0f;
            auto step_b = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                double s = 0.0;
                for (int i = lo; i < hi; i++) {
                    const float r = wp[i] - fa * qp[i] - fbm1 * qpp[i];
                    wp[i] = r;
                    s += (double)r * (double)r;
                }
                acc[tid].v[0] = s;
            };
            run_slabs(step_b);
            double b2 = 0.0;
            for (int t = 0; t < nt; t++) b2 += acc[t].v[0];
            const double b = std::sqrt(b2);
            beta[k] = b;
            if (b < 1e-12 || k + 1 == K) break;
            lanc_qpf.swap(lanc_qf);
            qp = lanc_qf.data();
            qpp = lanc_qpf.data();
            const float invb = (float)(1.0 / b);
            auto norm_u = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                for (int i = lo; i < hi; i++) {
                    const float qi = wp[i] * invb;
                    qp[i] = qi;
                    up[i] = qi * ds[i];
                }
            };
            run_slabs(norm_u);
        }
    } else {
        lanc_q.resize((size_t)N);
        lanc_qp.resize((size_t)N);
        lanc_w.resize((size_t)N);
        lanc_u.resize((size_t)N);
        lanc_dsqrt.resize((size_t)N);
        const double *di = dinv.data();
        double *qp = lanc_q.data(), *qpp = lanc_qp.data(), *wp = lanc_w.data();
        double *up = lanc_u.data(), *ds = lanc_dsqrt.data();
        const bool use_spin = (nt > 1 && fsspin::threads() >= 2 && N >= 4096);

        auto init_fn = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) -> double {
            double s = 0.0;
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                qpp[i] = 0.0;
                if (fx[i]) {
                    qp[i] = 0.0;
                    ds[i] = 0.0;
                } else {
                    ds[i] = std::sqrt(di[i]);
                    uint32_t h = (uint32_t)(i + 1) * 2654435761u;
                    h ^= h >> 13;
                    const double v = (double)(int32_t)h * (1.0 / 2147483648.0);
                    qp[i] = v;
                    s += v * v;
                }
            }
            return s;
        };
        const double nrm2 = use_spin ? fsspin::preduce_sum(N, init_fn) : init_fn(0, N);
        if (!(nrm2 > 0.0)) { cheb_lmax = 1.0; return; }
        const double inv0 = 1.0 / std::sqrt(nrm2);
        auto scale_q = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t i = lo; i < hi; i++) qp[i] *= inv0;
        };
        if (use_spin) fsspin::prange(N, scale_q); else scale_q(0, N);

        for (int k = 0; k < K; k++) {
            auto prep_u = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t i = lo; i < hi; i++) up[i] = qp[i] * ds[i];
            };
            if (use_spin) fsspin::prange(N, prep_u); else prep_u(0, N);

            apply_tangent_impl(lanc_u, lanc_w, true);

            auto dot_a = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) -> double {
                double s = 0.0;
                for (std::ptrdiff_t i = lo; i < hi; i++) {
                    const double wi = wp[i] * ds[i];
                    wp[i] = wi;
                    s += qp[i] * wi;
                }
                return s;
            };
            const double a = use_spin ? fsspin::preduce_sum(N, dot_a) : dot_a(0, N);
            alpha[k] = a;
            m_steps = k + 1;
            const double bm1 = (k > 0) ? beta[k - 1] : 0.0;
            auto orth_b = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) -> double {
                double s = 0.0;
                for (std::ptrdiff_t i = lo; i < hi; i++) {
                    const double r = wp[i] - a * qp[i] - bm1 * qpp[i];
                    wp[i] = r;
                    s += r * r;
                }
                return s;
            };
            const double b = std::sqrt(use_spin ? fsspin::preduce_sum(N, orth_b) : orth_b(0, N));
            beta[k] = b;
            if (b < 1e-12 || k + 1 == K) break;
            lanc_qp.swap(lanc_q);
            qp = lanc_q.data();
            qpp = lanc_qp.data();
            const double invb = 1.0 / b;
            auto norm_q = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t i = lo; i < hi; i++) qp[i] = wp[i] * invb;
            };
            if (use_spin) fsspin::prange(N, norm_q); else norm_q(0, N);
        }
    }
    // Compute max eigenvalue of small tridiagonal T via Eigen SelfAdjointEigenSolver
    Eigen::MatrixXd Tmat = Eigen::MatrixXd::Zero(m_steps, m_steps);
    for (int k = 0; k < m_steps; k++) {
        Tmat(k, k) = alpha[k];
        if (k + 1 < m_steps) Tmat(k, k + 1) = Tmat(k + 1, k) = beta[k];
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Tmat, Eigen::EigenvaluesOnly);
    double lmax = (es.info() == Eigen::Success) ? es.eigenvalues().maxCoeff() : 2.5;
    double lmin = (es.info() == Eigen::Success) ? es.eigenvalues().minCoeff() : 0.15;
    cheb_lmax = std::max(lmax, 1.0);
    cheb_lmin = std::clamp(lmin, 0.05 * cheb_lmax, 0.35 * cheb_lmax);
}

// Pure FP32 PMG/Chebyshev apply: z_out = M_f32 * rfp (caller guarantees rfp[fixed] == 0.0f; produces z_out[fixed] == 0.0f).
void ThermalProblem::apply_pmg_f32(const float * __restrict__ rfp, float * __restrict__ z_out) const
{
    const bool skip_c = mass_skip_coarse;
    const int deg = skip_c ? mass_cheb_deg : cheb_deg;
    const double lmax = (skip_c ? 1.05 : 1.08) * cheb_lmax;
    const double lmin = skip_c ? std::max(0.06 * cheb_lmax, 0.85 * cheb_lmin) : (0.20 * cheb_lmax);
    const double c = 0.5 * (lmax + lmin);
    const double d = 0.5 * (lmax - lmin);
    float omf[8] = {};
    constexpr double PI = 3.14159265358979323846;
    for (int j = 0; j < deg; j++) {
        const double root = c + d * std::cos(PI * (2 * j + 1) / (2.0 * deg));
        omf[j] = (float)(1.0 / std::max(root, 1e-12));
    }

    if (prof_en) n_pmg_calls++;
    double tp = prof_en ? th_now() : 0.0;

    zf_a.resize((size_t)N);
    zf_b.resize((size_t)N);
    wf_s.resize((size_t)N);
    if (!skip_c) {
        rcf.resize((size_t)coarse.nc);
        ecf.resize((size_t)coarse.nc);
    }
    float *z_cur = zf_a.data();
    float *z_nxt = zf_b.data();
    float *wsp = wf_s.data();
    const float *dif = dinvf.data();
    const float w0 = omf[0];

    if (skip_c && deg <= 1) {
        auto j_w = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            for (int i = lo; i < hi; i++) z_out[i] = dif[i] * rfp[i];
        };
        run_slabs(j_w);
        if (prof_en) t_pmg_vec += th_now() - tp;
        return;
    }

    auto init0 = [&](int tid) {
        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
        for (int i = lo; i < hi; i++) z_cur[i] = w0 * dif[i] * rfp[i];
    };
    run_slabs(init0);
    if (prof_en) { double t1 = th_now(); t_pmg_vec += t1 - tp; tp = t1; }

    if (skip_c) {
        for (int j = 1; j < deg - 1; j++) {
            const float wj = omf[j];
            auto mid_w = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                apply_sym_f32_slab(tid, z_cur, wsp);
                for (int i = lo; i < hi; i++) z_nxt[i] = z_cur[i] + wj * dif[i] * (rfp[i] - wsp[i]);
            };
            run_slabs(mid_w);
            std::swap(z_cur, z_nxt);
        }
        const float wlast = omf[deg - 1];
        auto last_w = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            apply_sym_f32_slab(tid, z_cur, wsp);
            for (int i = lo; i < hi; i++) z_out[i] = z_cur[i] + wlast * dif[i] * (rfp[i] - wsp[i]);
        };
        run_slabs(last_w);
        if (prof_en) t_pmg_fine += th_now() - tp;
        return;
    }

    for (int j = 1; j < deg; j++) {
        const float wj = omf[j];
        auto pre_w = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            apply_sym_f32_slab(tid, z_cur, wsp);
            for (int i = lo; i < hi; i++) z_nxt[i] = z_cur[i] + wj * dif[i] * (rfp[i] - wsp[i]);
        };
        run_slabs(pre_w);
        std::swap(z_cur, z_nxt);
    }

    auto cres_w = [&](int tid) {
        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
        apply_sym_f32_slab(tid, z_cur, wsp);
        for (int i = lo; i < hi; i++) wsp[i] = rfp[i] - wsp[i];
        for (int i : fixed_thr[(size_t)tid]) wsp[i] = 0.0f;
    };
    run_slabs(cres_w);
    if (prof_en) { double t1 = th_now(); t_pmg_fine += t1 - tp; tp = t1; }

    coarse.restrict_to_f32(wsp, rcf.data());
    if (prof_en) { double t1 = th_now(); t_pmg_xfer += t1 - tp; tp = t1; }
    direct.solve_f32(rcf.data(), ecf.data());
    if (prof_en) { double t1 = th_now(); t_pmg_coarse += t1 - tp; tp = t1; }
    coarse.prolong_add_f32(ecf.data(), ts->fixed, nlo, fixed_thr, z_cur, nt);
    if (prof_en) { double t1 = th_now(); t_pmg_xfer += t1 - tp; tp = t1; }

    for (int j = deg - 1; j >= 1; j--) {
        const float wj = omf[j];
        auto post_w = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            apply_sym_f32_slab(tid, z_cur, wsp);
            for (int i = lo; i < hi; i++) z_nxt[i] = z_cur[i] + wj * dif[i] * (rfp[i] - wsp[i]);
        };
        run_slabs(post_w);
        std::swap(z_cur, z_nxt);
    }

    auto post0_w = [&](int tid) {
        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
        apply_sym_f32_slab(tid, z_cur, wsp);
        for (int i = lo; i < hi; i++) z_out[i] = z_cur[i] + w0 * dif[i] * (rfp[i] - wsp[i]);
    };
    run_slabs(post0_w);
    if (prof_en) t_pmg_fine += th_now() - tp;
}

// Residual norms of an inner solve that starts at x = 0, and its early exits. True: the solve is over and kr is complete.
bool ThermalProblem::ir_start(KrylovResult &kr, double r2_init, double b2_init, double r_max, double tol, double ref_norm,
                              const double *bp, double *xp, double *rop, double &rn, double &bn) const
{
    const char *fx = ts->fixed.data();
    const double inv_md = 1.0 / mean_diag;
    rn = std::sqrt(r2_init);
    const double bn_raw = std::sqrt(b2_init);
    kr.final_res = rn;
    if (!std::isfinite(rn)) {
        kr.breakdown = true;
        kr.note = "non-finite initial residual";
        return true;
    }
    bn = (ref_norm > 0.0) ? ref_norm : bn_raw;
    if (bn == 0.0) {
        if (rn == 0.0) {
            auto zero_xr = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                for (int i = lo; i < hi; i++) { xp[i] = fx[i] ? (inv_md * bp[i]) : 0.0; rop[i] = 0.0; }
            };
            run_slabs(zero_xr);
            kr.converged = true; kr.rel_res = 0.0; return true;
        }
        bn = rn;
    }
    kr.rel_res = rn / bn;
    if (kr.rel_res <= tol || r_max == 0.0) {
        auto trivial_xr = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            for (int i = lo; i < hi; i++) {
                xp[i] = fx[i] ? (inv_md * bp[i]) : 0.0;
                rop[i] = fx[i] ? 0.0 : bp[i];
            }
        };
        run_slabs(trivial_xr);
        kr.converged = true;
        return true;
    }
    return false;
}

// Pure FP32 inner Krylov (slab-fused Jacobi-PCG or PMG-PCG/FCG(1)) wrapped in FP64 Iterative Refinement.
// Leaves exact FP64 residual r = rhs - A * x in kws->r (when kws != nullptr) so POD updates stay exact!
KrylovResult ThermalProblem::solve_sym_f32_ir(const Vec &rhs, Vec &x, double tol, double ref_norm, int maxiter,
                                              bool sym_only_A, KrylovWorkspace *kws, bool skip_outer_check) const
{
    KrylovResult kr;
    if (dev_wanted) { dev_wanted = false; dev = thermal_dev_maker(*this); }
    if (dev && dev->solve(*this, rhs, x, tol, ref_norm, maxiter, sym_only_A, kws, skip_outer_check, kr)) return kr;
    const char *fx = ts->fixed.data();
    const double *bp = rhs.data();
    const float *dif = dinvf.data();
    const double inv_md = 1.0 / mean_diag;
    x.resize((size_t)N);
    double *xp = x.data();
    Vec &r_out = kws ? kws->r : tmp_r;
    Vec &w_out = kws ? kws->w : tmp_w;
    r_out.resize((size_t)N);
    w_out.resize((size_t)N);
    double *rop = r_out.data();

    const bool use_jacobi_pcg = (mass_skip_coarse && mass_cheb_deg <= 1);
    const bool use_pmg_pcg = !use_jacobi_pcg && is_precond_linear_spd();
    const int maxit = std::max(1, maxiter);

    kxf.resize((size_t)N);
    krf.resize((size_t)N);
    kdf.resize((size_t)N);
    kwf.resize((size_t)N);
    if (!use_jacobi_pcg) {
        kzf.resize((size_t)N);
        if (!use_pmg_pcg) {
            kd1f.resize((size_t)N);
            kad1f.resize((size_t)N);
        }
    }
    float *xfp = kxf.data();
    float *rfp = krf.data();
    float *dfp = kdf.data();
    float *wfp = kwf.data();

    // Fused pass 0: compute outer norms + populate unscaled FP32 inner state in ONE sweep (zero initial xp/rop writes!)
    struct alignas(64) RedSlot6 { double v[6]; };
    RedSlot6 red[64] = {};
    const double t_i00 = (kws && kws->profile) ? th_now() : 0.0;
    double rz_init0 = 0.0, rr_init0 = 0.0, z_max0 = 0.0;
    if (use_jacobi_pcg) {
        auto init_j0 = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            double s_r2 = 0.0, s_b2 = 0.0, s_rm = 0.0, s_rz = 0.0, s_rr = 0.0, s_zm = 0.0;
            for (int i = lo; i < hi; i++) {
                const double bi = bp[i];
                s_b2 += bi * bi;
                xfp[i] = 0.0f;
                if (fx[i]) {
                    rfp[i] = 0.0f;
                    dfp[i] = 0.0f;
                } else {
                    s_r2 += bi * bi;
                    const double ab = std::fabs(bi);
                    if (ab > s_rm) s_rm = ab;
                    const float ri = (float)bi;
                    const float zi = dif[i] * ri;
                    rfp[i] = ri;
                    dfp[i] = zi;
                    s_rz += (double)ri * (double)zi;
                    s_rr += (double)ri * (double)ri;
                    const double az = std::fabs((double)zi);
                    if (az > s_zm) s_zm = az;
                }
            }
            red[tid].v[0] = s_r2;
            red[tid].v[1] = s_b2;
            red[tid].v[2] = s_rm;
            red[tid].v[3] = s_rz;
            red[tid].v[4] = s_rr;
            red[tid].v[5] = s_zm;
        };
        run_slabs(init_j0);
    } else {
        auto init_p0 = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            double s_r2 = 0.0, s_b2 = 0.0, s_rm = 0.0, s_rr = 0.0;
            for (int i = lo; i < hi; i++) {
                const double bi = bp[i];
                s_b2 += bi * bi;
                xfp[i] = 0.0f;
                if (fx[i]) {
                    rfp[i] = 0.0f;
                } else {
                    s_r2 += bi * bi;
                    const double ab = std::fabs(bi);
                    if (ab > s_rm) s_rm = ab;
                    const float ri = (float)bi;
                    rfp[i] = ri;
                    s_rr += (double)ri * (double)ri;
                }
            }
            red[tid].v[0] = s_r2;
            red[tid].v[1] = s_b2;
            red[tid].v[2] = s_rm;
            red[tid].v[3] = 0.0;
            red[tid].v[4] = s_rr;
            red[tid].v[5] = 0.0;
        };
        run_slabs(init_p0);
    }
    double r2_init = 0.0, b2_init = 0.0, r_max = 0.0;
    for (int t = 0; t < nt; t++) {
        r2_init += red[t].v[0];
        b2_init += red[t].v[1];
        if (red[t].v[2] > r_max) r_max = red[t].v[2];
        rz_init0 += red[t].v[3];
        rr_init0 += red[t].v[4];
        if (red[t].v[5] > z_max0) z_max0 = red[t].v[5];
    }
    if (kws && kws->profile) kws->t_orth += th_now() - t_i00;

    double rn, bn;
    if (ir_start(kr, r2_init, b2_init, r_max, tol, ref_norm, bp, xp, rop, rn, bn)) return kr;

    const bool unscaled_ok0 = (r_max >= 1e-18 && r_max <= 1e18 &&
                               rr_init0 > 0.0 && std::isfinite(rr_init0) &&
                               std::fabs(rr_init0 - r2_init) <= 1e-4 * r2_init &&
                               (!use_jacobi_pcg || (z_max0 >= 1e-18 && z_max0 <= 1e18 &&
                                                    rz_init0 > 0.0 && std::isfinite(rz_init0))));

    int total_iters = 0;
    for (int ir = 0; ir < 3 && total_iters < maxit; ir++) {
        if (!(r_max > 0.0) || !std::isfinite(r_max)) break;
        const bool use_fused0 = (ir == 0 && unscaled_ok0);
        const double sc = use_fused0 ? 1.0 : r_max;
        const double inv_sc = 1.0 / sc;
        const double req_rel = (tol * bn) / std::max(rn, 1e-300);
        const bool tight_skip_j = (skip_outer_check && ir == 0 && use_jacobi_pcg && req_rel >= 1e-6);
        const double j_fac = tight_skip_j ? ((req_rel >= 1e-4) ? 0.90 : 0.80) : 0.88;
        const double inner_tol = use_jacobi_pcg
            ? std::max(j_fac * req_rel, tight_skip_j ? 4e-7 : 6e-7)
            : std::max(((skip_outer_check && ir == 0 && req_rel >= 1e-4) ? 0.90 : 0.80) * req_rel, 3e-7);
        const int rem_it = maxit - total_iters;

        bool inner_bd = false;
        bool inner_conv = false;
        double inner_rr_ratio = 1.0;

        if (use_jacobi_pcg) {
            // 2-barrier Chronopoulos-Gear Jacobi PCG in FP32, the dot products summed in FP64
            double rz = rz_init0, rr0 = rr_init0;
            if (!use_fused0) {
                const double t_i0 = (kws && kws->profile) ? th_now() : 0.0;
                const double *rsrc = (ir == 0) ? bp : rop;
                auto j_init = [&](int tid) {
                    const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                    double s_rz = 0.0, s_rr = 0.0;
                    for (int i = lo; i < hi; i++) {
                        xfp[i] = 0.0f;
                        if (fx[i]) {
                            rfp[i] = 0.0f;
                            dfp[i] = 0.0f;
                        } else {
                            const float ri = (float)(rsrc[i] * inv_sc);
                            const float zi = dif[i] * ri;
                            rfp[i] = ri;
                            dfp[i] = zi;
                            s_rz += (double)ri * (double)zi;
                            s_rr += (double)ri * (double)ri;
                        }
                    }
                    red[tid].v[0] = s_rz;
                    red[tid].v[1] = s_rr;
                };
                run_slabs(j_init);
                rz = 0.0; rr0 = 0.0;
                for (int t = 0; t < nt; t++) { rz += red[t].v[0]; rr0 += red[t].v[1]; }
                if (kws && kws->profile) kws->t_orth += th_now() - t_i0;
            }
            if (!(rz > 0.0) || !(rr0 > 0.0)) { inner_bd = true; }
            else {
                const double rr_stop = inner_tol * inner_tol * rr0;
                double rr_prev = rr0;
                int stag = 0;
                for (int it = 1; it <= rem_it; it++) {
                    const double t0 = (kws && kws->profile) ? th_now() : 0.0;
                    auto step_a = [&](int tid) {
                        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                        apply_sym_f32_slab(tid, dfp, wfp);
                        for (int i : fixed_thr[(size_t)tid]) wfp[i] = 0.0f;
                        double s_pap = 0.0, s_zw = 0.0, s_wdw = 0.0;
                        int i = lo;
#if defined(__AVX2__) && defined(__FMA__)
                        __m256d vp = _mm256_setzero_pd(), vz = _mm256_setzero_pd(), vw = _mm256_setzero_pd();
                        for (; i + 8 <= hi; i += 8) {
                            __m256 w8 = _mm256_loadu_ps(wfp + i);
                            __m256 d8 = _mm256_loadu_ps(dif + i);
                            __m256 p8 = _mm256_loadu_ps(dfp + i);
                            __m256 r8 = _mm256_loadu_ps(rfp + i);
                            __m256d wl = _mm256_cvtps_pd(_mm256_castps256_ps128(w8));
                            __m256d wh = _mm256_cvtps_pd(_mm256_extractf128_ps(w8, 1));
                            __m256d dl = _mm256_cvtps_pd(_mm256_castps256_ps128(d8));
                            __m256d dh = _mm256_cvtps_pd(_mm256_extractf128_ps(d8, 1));
                            __m256d dwl = _mm256_mul_pd(dl, wl);
                            __m256d dwh = _mm256_mul_pd(dh, wh);
                            vp = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(p8)), wl, vp);
                            vp = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(p8, 1)), wh, vp);
                            vz = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(r8)), dwl, vz);
                            vz = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(r8, 1)), dwh, vz);
                            vw = _mm256_fmadd_pd(wl, dwl, vw);
                            vw = _mm256_fmadd_pd(wh, dwh, vw);
                        }
                        s_pap = hsum4(vp); s_zw = hsum4(vz); s_wdw = hsum4(vw);
#endif
                        for (; i < hi; i++) {
                            const double wi = (double)wfp[i];
                            const double dwi = (double)dif[i] * wi;
                            s_pap += (double)dfp[i] * wi;
                            s_zw  += (double)rfp[i] * dwi;
                            s_wdw += wi * dwi;
                        }
                        red[tid].v[0] = s_pap;
                        red[tid].v[1] = s_zw;
                        red[tid].v[2] = s_wdw;
                    };
                    run_slabs(step_a);
                    double pAp = 0.0, zw = 0.0, wdw = 0.0;
                    for (int t = 0; t < nt; t++) {
                        pAp += red[t].v[0];
                        zw  += red[t].v[1];
                        wdw += red[t].v[2];
                    }
                    const double t1 = (kws && kws->profile) ? th_now() : 0.0;
                    if (kws && kws->profile) kws->t_A += t1 - t0;
                    if (!(pAp > 0.0) || !std::isfinite(pAp)) { inner_bd = true; break; }

                    const double da = rz / pAp;
                    const float fa = (float)da;
                    const float fna = -fa;
                    const double rz_pred = rz - 2.0 * da * zw + da * da * wdw;
                    const bool fuse_p = (it < rem_it) && (rz_pred > 1e-4 * rz) && std::isfinite(rz_pred);
                    const float fb_pred = fuse_p ? (float)(rz_pred / rz) : 0.0f;

                    if (fuse_p) {
                        auto step_u_fused = [&](int tid) {
                            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                            double s_rz = 0.0, s_rr = 0.0;
                            int i = lo;
#if defined(__AVX2__) && defined(__FMA__)
                            __m256 vfa = _mm256_set1_ps(fa), vfna = _mm256_set1_ps(fna), vfb = _mm256_set1_ps(fb_pred);
                            __m256d vrz = _mm256_setzero_pd(), vrr = _mm256_setzero_pd();
                            for (; i + 8 <= hi; i += 8) {
                                __m256 d8 = _mm256_loadu_ps(dfp + i);
                                __m256 x8 = _mm256_fmadd_ps(vfa, d8, _mm256_loadu_ps(xfp + i));
                                __m256 r8 = _mm256_fmadd_ps(vfna, _mm256_loadu_ps(wfp + i), _mm256_loadu_ps(rfp + i));
                                __m256 z8 = _mm256_mul_ps(_mm256_loadu_ps(dif + i), r8);
                                __m256 dn8 = _mm256_fmadd_ps(vfb, d8, z8);
                                _mm256_storeu_ps(xfp + i, x8);
                                _mm256_storeu_ps(rfp + i, r8);
                                _mm256_storeu_ps(dfp + i, dn8);
                                __m256d rl = _mm256_cvtps_pd(_mm256_castps256_ps128(r8));
                                __m256d rh = _mm256_cvtps_pd(_mm256_extractf128_ps(r8, 1));
                                __m256d zl = _mm256_cvtps_pd(_mm256_castps256_ps128(z8));
                                __m256d zh = _mm256_cvtps_pd(_mm256_extractf128_ps(z8, 1));
                                vrz = _mm256_fmadd_pd(rl, zl, vrz);
                                vrz = _mm256_fmadd_pd(rh, zh, vrz);
                                vrr = _mm256_fmadd_pd(rl, rl, vrr);
                                vrr = _mm256_fmadd_pd(rh, rh, vrr);
                            }
                            s_rz = hsum4(vrz); s_rr = hsum4(vrr);
#endif
                            for (; i < hi; i++) {
                                const float di = dfp[i];
                                xfp[i] += fa * di;
                                const float ri = rfp[i] + fna * wfp[i];
                                rfp[i] = ri;
                                const float zi = dif[i] * ri;
                                dfp[i] = zi + fb_pred * di;
                                s_rz += (double)ri * (double)zi;
                                s_rr += (double)ri * (double)ri;
                            }
                            red[tid].v[0] = s_rz;
                            red[tid].v[1] = s_rr;
                        };
                        run_slabs(step_u_fused);
                    } else {
                        auto step_u = [&](int tid) {
                            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                            double s_rz = 0.0, s_rr = 0.0;
                            for (int i = lo; i < hi; i++) {
                                xfp[i] += fa * dfp[i];
                                const float ri = rfp[i] + fna * wfp[i];
                                rfp[i] = ri;
                                const float zi = dif[i] * ri;
                                s_rz += (double)ri * (double)zi;
                                s_rr += (double)ri * (double)ri;
                            }
                            red[tid].v[0] = s_rz;
                            red[tid].v[1] = s_rr;
                        };
                        run_slabs(step_u);
                    }
                    double rz_new = 0.0, rr_new = 0.0;
                    for (int t = 0; t < nt; t++) { rz_new += red[t].v[0]; rr_new += red[t].v[1]; }
                    total_iters++;
                    if (kws && kws->profile) kws->t_orth += th_now() - t1;
                    if (!std::isfinite(rr_new) || !(rz_new >= 0.0)) { inner_bd = true; break; }
                    if (rr_new <= rr_stop) { inner_conv = true; inner_rr_ratio = rr_new / rr0; break; }
                    if (rr_new < 4e-10 * rr0 && rr_new >= 0.98 * rr_prev) {
                        if (++stag >= 2) break;
                    } else {
                        stag = 0;
                    }
                    rr_prev = rr_new;
                    if (it == rem_it || !(rz_new > 0.0)) break;
                    const double fb_true = rz_new / rz;
                    rz = rz_new;
                    if (!fuse_p) {
                        const float fb = (float)fb_true;
                        const double t2 = (kws && kws->profile) ? th_now() : 0.0;
                        auto step_p = [&](int tid) {
                            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                            for (int i = lo; i < hi; i++) dfp[i] = dif[i] * rfp[i] + fb * dfp[i];
                        };
                        run_slabs(step_p);
                        if (kws && kws->profile) kws->t_orth += th_now() - t2;
                    } else if (std::fabs(rz_new - rz_pred) > 0.02 * rz_new) {
                        // Rare cancellation mismatch: correct fused search direction exactly
                        const float ratio = (float)(fb_true / (double)fb_pred);
                        const double t2 = (kws && kws->profile) ? th_now() : 0.0;
                        auto fix_p = [&](int tid) {
                            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                            for (int i = lo; i < hi; i++) {
                                const float zi = dif[i] * rfp[i];
                                dfp[i] = zi + ratio * (dfp[i] - zi);
                            }
                        };
                        run_slabs(fix_p);
                        if (kws && kws->profile) kws->t_orth += th_now() - t2;
                    }
                }
            }
        } else {
            // Pure FP32 inner PMG-PCG or PMG-FCG(1)
            double rr0 = rr_init0;
            if (!use_fused0) {
                const double t_i0 = (kws && kws->profile) ? th_now() : 0.0;
                const double *rsrc = (ir == 0) ? bp : rop;
                auto p_init = [&](int tid) {
                    const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                    double s_rr = 0.0;
                    for (int i = lo; i < hi; i++) {
                        xfp[i] = 0.0f;
                        if (fx[i]) {
                            rfp[i] = 0.0f;
                        } else {
                            const float ri = (float)(rsrc[i] * inv_sc);
                            rfp[i] = ri;
                            s_rr += (double)ri * (double)ri;
                        }
                    }
                    red[tid].v[0] = s_rr;
                };
                run_slabs(p_init);
                rr0 = 0.0;
                for (int t = 0; t < nt; t++) rr0 += red[t].v[0];
                if (kws && kws->profile) kws->t_orth += th_now() - t_i0;
            }
            if (!(rr0 > 0.0)) { inner_bd = true; }
            else {
                const double rr_stop = inner_tol * inner_tol * rr0;
                float *zfp = kzf.data();
                float *d1p = use_pmg_pcg ? nullptr : kd1f.data();
                float *ad1p = use_pmg_pcg ? nullptr : kad1f.data();
                double rz_prev = 0.0, dAd_prev = 0.0, rr_prev = rr0;
                int stag = 0;
                for (int it = 1; it <= rem_it; it++) {
                    const double tm0 = (kws && kws->profile) ? th_now() : 0.0;
                    apply_pmg_f32(rfp, zfp);
                    const double tm1 = (kws && kws->profile) ? th_now() : 0.0;
                    if (kws && kws->profile) kws->t_M += tm1 - tm0;

                    double dr = 0.0;
                    if (use_pmg_pcg) {
                        auto dot_rz = [&](int tid) {
                            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                            double s = 0.0;
                            for (int i = lo; i < hi; i++) s += (double)rfp[i] * (double)zfp[i];
                            red[tid].v[0] = s;
                        };
                        run_slabs(dot_rz);
                        for (int t = 0; t < nt; t++) dr += red[t].v[0];
                        if (!(dr > 0.0) || !std::isfinite(dr)) { inner_bd = true; break; }
                        if (it == 1) {
                            auto cp_d = [&](int tid) {
                                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                                std::memcpy(dfp + lo, zfp + lo, (size_t)(hi - lo) * sizeof(float));
                            };
                            run_slabs(cp_d);
                        } else {
                            const float fb = (float)(dr / rz_prev);
                            auto upd_d = [&](int tid) {
                                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                                for (int i = lo; i < hi; i++) dfp[i] = zfp[i] + fb * dfp[i];
                            };
                            run_slabs(upd_d);
                        }
                        rz_prev = dr;
                    } else {
                        // Notay FCG(1) in pure FP32 with FP64 dot products
                        if (it == 1) {
                            auto init_d = [&](int tid) {
                                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                                double s = 0.0;
                                for (int i = lo; i < hi; i++) {
                                    const float zi = zfp[i];
                                    dfp[i] = zi;
                                    s += (double)zi * (double)rfp[i];
                                }
                                red[tid].v[0] = s;
                            };
                            run_slabs(init_d);
                            for (int t = 0; t < nt; t++) dr += red[t].v[0];
                        } else {
                            auto dot_g = [&](int tid) {
                                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                                double s = 0.0;
                                for (int i = lo; i < hi; i++) s += (double)zfp[i] * (double)ad1p[i];
                                red[tid].v[0] = s;
                            };
                            run_slabs(dot_g);
                            double gam = 0.0;
                            for (int t = 0; t < nt; t++) gam += red[t].v[0];
                            const float fc = (float)(-(gam / dAd_prev));
                            auto orth_d = [&](int tid) {
                                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                                double s = 0.0;
                                for (int i = lo; i < hi; i++) {
                                    const float di = zfp[i] + fc * d1p[i];
                                    dfp[i] = di;
                                    s += (double)di * (double)rfp[i];
                                }
                                red[tid].v[0] = s;
                            };
                            run_slabs(orth_d);
                            for (int t = 0; t < nt; t++) dr += red[t].v[0];
                        }
                    }
                    const double ta0 = (kws && kws->profile) ? th_now() : 0.0;
                    if (kws && kws->profile) kws->t_orth += ta0 - tm1;

                    auto step_a = [&](int tid) {
                        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                        apply_sym_f32_slab(tid, dfp, wfp);
                        for (int i : fixed_thr[(size_t)tid]) wfp[i] = 0.0f;
                        double s = 0.0;
                        for (int i = lo; i < hi; i++) s += (double)dfp[i] * (double)wfp[i];
                        red[tid].v[0] = s;
                    };
                    run_slabs(step_a);
                    double dAd = 0.0;
                    for (int t = 0; t < nt; t++) dAd += red[t].v[0];
                    const double ta1 = (kws && kws->profile) ? th_now() : 0.0;
                    if (kws && kws->profile) kws->t_A += ta1 - ta0;
                    if (!(dAd > 0.0) || !std::isfinite(dAd)) { inner_bd = true; break; }

                    const float fa = (float)(dr / dAd);
                    const float fna = -fa;
                    auto step_u = [&](int tid) {
                        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                        double s_rr = 0.0;
                        for (int i = lo; i < hi; i++) {
                            xfp[i] += fa * dfp[i];
                            const float ri = rfp[i] + fna * wfp[i];
                            rfp[i] = ri;
                            s_rr += (double)ri * (double)ri;
                        }
                        red[tid].v[0] = s_rr;
                    };
                    run_slabs(step_u);
                    double rr_new = 0.0;
                    for (int t = 0; t < nt; t++) rr_new += red[t].v[0];
                    total_iters++;
                    if (kws && kws->profile) kws->t_orth += th_now() - ta1;
                    if (!std::isfinite(rr_new)) { inner_bd = true; break; }

                    if (!use_pmg_pcg) {
                        std::swap(dfp, d1p);
                        std::swap(wfp, ad1p);
                        dAd_prev = dAd;
                    }
                    if (rr_new <= rr_stop) { inner_conv = true; inner_rr_ratio = rr_new / rr0; break; }
                    if (rr_new < 4e-10 * rr0 && rr_new >= 0.98 * rr_prev) {
                        if (++stag >= 2) break;
                    } else {
                        stag = 0;
                    }
                    rr_prev = rr_new;
                }
            }
        }

        // Outer FP64 solution update + exact FP64 residual check
        if (ir == 0) {
            auto upd_x64_0 = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                for (int i = lo; i < hi; i++) xp[i] = fx[i] ? (inv_md * bp[i]) : (sc * (double)xfp[i]);
            };
            run_slabs(upd_x64_0);
        } else {
            auto upd_x64 = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                for (int i = lo; i < hi; i++) if (!fx[i]) xp[i] += sc * (double)xfp[i];
            };
            run_slabs(upd_x64);
        }

        if (skip_outer_check && ir == 0 && !inner_bd && inner_conv &&
            (tol >= 2e-5 || (use_jacobi_pcg && total_iters <= 16 && req_rel >= 1e-6))) {
            kr.iters = total_iters;
            kr.final_res = rn * std::sqrt(std::max(0.0, inner_rr_ratio));
            kr.rel_res = kr.final_res / bn;
            kr.converged = true;
            return kr;
        }

        const double t_a64 = (kws && kws->profile) ? th_now() : 0.0;
        apply_tangent_impl(x, w_out, sym_only_A);
        if (kws && kws->profile) kws->t_A += th_now() - t_a64;

        const double *wp64 = w_out.data();
        auto chk_r64 = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            double s_r2 = 0.0, s_rm = 0.0;
            for (int i = lo; i < hi; i++) {
                const double ri = bp[i] - wp64[i];
                rop[i] = ri;
                s_r2 += ri * ri;
                if (!fx[i]) {
                    const double ar = std::fabs(ri);
                    if (ar > s_rm) s_rm = ar;
                }
            }
            red[tid].v[0] = s_r2;
            red[tid].v[1] = s_rm;
        };
        run_slabs(chk_r64);
        double r2_new = 0.0;
        r_max = 0.0;
        for (int t = 0; t < nt; t++) {
            r2_new += red[t].v[0];
            if (red[t].v[1] > r_max) r_max = red[t].v[1];
        }
        const double prev_rn = rn;
        rn = std::sqrt(r2_new);
        kr.iters = total_iters;
        kr.final_res = rn;
        kr.rel_res = rn / bn;
        if (!std::isfinite(rn)) {
            kr.breakdown = true;
            kr.note = "non-finite residual in f32 IR";
            return kr;
        }
        if (kr.rel_res <= tol) {
            kr.converged = true;
            return kr;
        }
        if (inner_bd || (ir >= 1 && rn >= 0.5 * prev_rn)) break;
    }
    return kr;
}

// Pure FP32 inner FGMRES (CGS2 + FP64 Givens/Hessenberg, slab-fused Jacobi or FP32 PMG) wrapped in FP64 Iterative Refinement.
KrylovResult ThermalProblem::solve_fgmres_f32_ir(const Vec &rhs, Vec &x, double tol, double ref_norm,
                                                 int maxiter, int restart, KrylovWorkspace *kws,
                                                 bool skip_outer_check) const
{
    KrylovResult kr;
    const char *fx = ts->fixed.data();
    const double *bp = rhs.data();
    const float *dif = dinvf.data();
    const double inv_md = 1.0 / mean_diag;
    x.resize((size_t)N);
    double *xp = x.data();
    Vec &r_out = kws ? kws->r : tmp_r;
    Vec &w_out = kws ? kws->w : tmp_w;
    r_out.resize((size_t)N);
    w_out.resize((size_t)N);
    double *rop = r_out.data();

    const bool use_jacobi = (mass_skip_coarse && mass_cheb_deg <= 1);
    const int maxit = std::max(1, maxiter);
    const int m_cap = std::max(1, std::min(restart, maxit));

    struct alignas(64) RedSlot4 { double v[4]; };
    RedSlot4 red0[64] = {};
    const double t_i00 = (kws && kws->profile) ? th_now() : 0.0;
    auto scan_b = [&](int tid) {
        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
        double s_r2 = 0.0, s_b2 = 0.0, s_rm = 0.0;
        for (int i = lo; i < hi; i++) {
            const double bi = bp[i];
            s_b2 += bi * bi;
            if (!fx[i]) {
                s_r2 += bi * bi;
                const double ab = std::fabs(bi);
                if (ab > s_rm) s_rm = ab;
            }
        }
        red0[tid].v[0] = s_r2;
        red0[tid].v[1] = s_b2;
        red0[tid].v[2] = s_rm;
    };
    run_slabs(scan_b);
    double r2_init = 0.0, b2_init = 0.0, r_max = 0.0;
    for (int t = 0; t < nt; t++) {
        r2_init += red0[t].v[0];
        b2_init += red0[t].v[1];
        if (red0[t].v[2] > r_max) r_max = red0[t].v[2];
    }
    if (kws && kws->profile) kws->t_orth += th_now() - t_i00;

    double rn, bn;
    if (ir_start(kr, r2_init, b2_init, r_max, tol, ref_norm, bp, xp, rop, rn, bn)) return kr;

    kwf.resize((size_t)N);
    float *wfp = kwf.data();
    const size_t need_V = (size_t)(m_cap + 1) * (size_t)N;
    const size_t need_Z = (size_t)m_cap * (size_t)N;
    if (fg_V.size() < need_V) fg_V.resize(need_V);
    if (fg_Z.size() < need_Z) fg_Z.resize(need_Z);
    float *Vbase = fg_V.data();
    float *Zbase = fg_Z.data();

    const int rstride = ((m_cap + 2) + 7) & ~7;
    std::vector<double> red_buf((size_t)nt * (size_t)rstride, 0.0);
    std::vector<double> H((size_t)(m_cap + 1) * (size_t)m_cap, 0.0);
    std::vector<double> cs((size_t)m_cap, 0.0), sn((size_t)m_cap, 0.0), g((size_t)m_cap + 1, 0.0);
    std::vector<double> y_sol((size_t)m_cap, 0.0), y_scaled((size_t)m_cap, 0.0);
    std::vector<float> h_col_f((size_t)m_cap, 0.0f);

    const int max_ir = std::max(3, (maxit + m_cap - 1) / m_cap + 2);
    int total_iters = 0;
    for (int ir = 0; ir < max_ir && total_iters < maxit; ir++) {
        if (!(rn > 0.0) || !std::isfinite(rn)) break;
        const int rem_it = maxit - total_iters;
        const int m = std::min(m_cap, rem_it);
        const double sc = rn;
        const double inv_beta = 1.0 / rn;
        const double req_rel = (tol * bn) / std::max(rn, 1e-300);
        const double fg_fac = (skip_outer_check && ir == 0 && req_rel >= 1e-4) ? 0.95 : 0.90;
        const double inner_tol = std::max(fg_fac * req_rel, 3e-7);

        const double *rsrc = (ir == 0) ? bp : rop;
        const double t_init = (kws && kws->profile) ? th_now() : 0.0;
        auto init_v0 = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            double s_v2 = 0.0;
            if (use_jacobi) {
                for (int i = lo; i < hi; i++) {
                    const float vi = fx[i] ? 0.0f : (float)(rsrc[i] * inv_beta);
                    Vbase[i] = vi;
                    Zbase[i] = dif[i] * vi;
                    s_v2 += (double)vi * (double)vi;
                }
            } else {
                for (int i = lo; i < hi; i++) {
                    const float vi = fx[i] ? 0.0f : (float)(rsrc[i] * inv_beta);
                    Vbase[i] = vi;
                    s_v2 += (double)vi * (double)vi;
                }
            }
            red0[tid].v[0] = s_v2;
        };
        run_slabs(init_v0);
        double v0_n2 = 0.0;
        for (int t = 0; t < nt; t++) v0_n2 += red0[t].v[0];
        if (kws && kws->profile) kws->t_orth += th_now() - t_init;
        if (!(v0_n2 > 0.0) || !std::isfinite(v0_n2)) {
            kr.breakdown = true;
            break;
        }

        std::fill(g.begin(), g.begin() + m + 1, 0.0);
        g[0] = 1.0;
        bool inner_bd = false;
        bool inner_conv = false;
        double inner_rr_ratio = 1.0;
        int k_used = 0;

        for (int j = 0; j < m; j++) {
            float *vj = Vbase + (size_t)j * (size_t)N;
            float *zj = Zbase + (size_t)j * (size_t)N;

            if (!use_jacobi) {
                const double tm0 = (kws && kws->profile) ? th_now() : 0.0;
                apply_pmg_f32(vj, zj);
                if (kws && kws->profile) kws->t_M += th_now() - tm0;
            }

            // Fused nonsymmetric FP32 matvec + CGS dot products h[0..j] = <w, V[0..j]> + <w, w>
            const double ta0 = (kws && kws->profile) ? th_now() : 0.0;
            auto step_a = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                apply_f32_slab<true>(tid, zj, wfp);
                for (int i : fixed_thr[(size_t)tid]) wfp[i] = 0.0f;
                double *rb = red_buf.data() + (size_t)tid * (size_t)rstride;
                double s_w2 = 0.0;
                for (int i = lo; i < hi; i++) {
                    const double wi = (double)wfp[i];
                    s_w2 += wi * wi;
                }
                rb[j + 1] = s_w2;
                for (int k = 0; k <= j; k++) {
                    const float *vk = Vbase + (size_t)k * (size_t)N;
                    double sk = 0.0;
                    for (int i = lo; i < hi; i++) sk += (double)wfp[i] * (double)vk[i];
                    rb[k] = sk;
                }
            };
            run_slabs(step_a);
            double w2_0 = 0.0;
            for (int t = 0; t < nt; t++) w2_0 += red_buf[(size_t)t * (size_t)rstride + (size_t)(j + 1)];
            for (int k = 0; k <= j; k++) {
                double sk = 0.0;
                for (int t = 0; t < nt; t++) sk += red_buf[(size_t)t * (size_t)rstride + (size_t)k];
                H[(size_t)k * (size_t)m + (size_t)j] = sk;
                h_col_f[(size_t)k] = (float)sk;
            }
            const double ta1 = (kws && kws->profile) ? th_now() : 0.0;
            if (kws && kws->profile) kws->t_A += ta1 - ta0;
            if (!std::isfinite(w2_0)) { inner_bd = true; break; }

            // Subtract projection & compute residual norm in one slab pass
            auto step_sub = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                for (int k = 0; k <= j; k++) {
                    const float hk = -h_col_f[(size_t)k];
                    if (hk == 0.0f) continue;
                    const float *vk = Vbase + (size_t)k * (size_t)N;
                    for (int i = lo; i < hi; i++) wfp[i] += hk * vk[i];
                }
                double s_w2 = 0.0;
                for (int i = lo; i < hi; i++) {
                    const double wi = (double)wfp[i];
                    s_w2 += wi * wi;
                }
                red_buf[(size_t)tid * (size_t)rstride] = s_w2;
            };
            run_slabs(step_sub);
            double w2_1 = 0.0;
            for (int t = 0; t < nt; t++) w2_1 += red_buf[(size_t)t * (size_t)rstride];

            // DGKS reorthogonalization on cancellation
            if (w2_1 < 0.5 * w2_0 && w2_1 > 0.0 && std::isfinite(w2_1)) {
                auto reorth_dot = [&](int tid) {
                    const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                    double *rb = red_buf.data() + (size_t)tid * (size_t)rstride;
                    for (int k = 0; k <= j; k++) {
                        const float *vk = Vbase + (size_t)k * (size_t)N;
                        double sk = 0.0;
                        for (int i = lo; i < hi; i++) sk += (double)wfp[i] * (double)vk[i];
                        rb[k] = sk;
                    }
                };
                run_slabs(reorth_dot);
                for (int k = 0; k <= j; k++) {
                    double sk = 0.0;
                    for (int t = 0; t < nt; t++) sk += red_buf[(size_t)t * (size_t)rstride + (size_t)k];
                    H[(size_t)k * (size_t)m + (size_t)j] += sk;
                    h_col_f[(size_t)k] = (float)sk;
                }
                run_slabs(step_sub);
                w2_1 = 0.0;
                for (int t = 0; t < nt; t++) w2_1 += red_buf[(size_t)t * (size_t)rstride];
            }
            if (kws && kws->profile) kws->t_orth += th_now() - ta1;
            if (!std::isfinite(w2_1)) { inner_bd = true; break; }

            const double h_next = std::sqrt(std::max(0.0, w2_1));
            H[(size_t)(j + 1) * (size_t)m + (size_t)j] = h_next;

            for (int k = 0; k < j; k++) {
                const double a = H[(size_t)k * (size_t)m + (size_t)j];
                const double b = H[(size_t)(k + 1) * (size_t)m + (size_t)j];
                H[(size_t)k * (size_t)m + (size_t)j]       =  cs[(size_t)k] * a + sn[(size_t)k] * b;
                H[(size_t)(k + 1) * (size_t)m + (size_t)j] = -sn[(size_t)k] * a + cs[(size_t)k] * b;
            }
            const double a = H[(size_t)j * (size_t)m + (size_t)j];
            const double b = H[(size_t)(j + 1) * (size_t)m + (size_t)j];
            const double r = std::hypot(a, b);
            if (!(r > 0.0) || !std::isfinite(r)) { inner_bd = true; break; }
            cs[(size_t)j] = a / r;
            sn[(size_t)j] = b / r;
            H[(size_t)j * (size_t)m + (size_t)j] = r;
            H[(size_t)(j + 1) * (size_t)m + (size_t)j] = 0.0;
            g[(size_t)j + 1] = -sn[(size_t)j] * g[(size_t)j];
            g[(size_t)j]     =  cs[(size_t)j] * g[(size_t)j];

            k_used = j + 1;
            total_iters++;
            const double rel_est = std::fabs(g[(size_t)j + 1]);
            if (rel_est <= inner_tol) {
                inner_conv = true;
                inner_rr_ratio = rel_est * rel_est;
                break;
            }
            if (h_next <= 1e-14 * std::sqrt(std::max(w2_0, 1e-300))) {
                inner_conv = (rel_est <= inner_tol * 10.0);
                inner_rr_ratio = rel_est * rel_est;
                break;
            }
            if (j + 1 < m) {
                const double tn0 = (kws && kws->profile) ? th_now() : 0.0;
                const float inv_h = (float)(1.0 / h_next);
                float *v_next = Vbase + (size_t)(j + 1) * (size_t)N;
                float *z_next = use_jacobi ? (Zbase + (size_t)(j + 1) * (size_t)N) : nullptr;
                auto norm_v = [&](int tid) {
                    const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                    if (use_jacobi) {
                        for (int i = lo; i < hi; i++) {
                            const float vi = inv_h * wfp[i];
                            v_next[i] = vi;
                            z_next[i] = dif[i] * vi;
                        }
                    } else {
                        for (int i = lo; i < hi; i++) v_next[i] = inv_h * wfp[i];
                    }
                };
                run_slabs(norm_v);
                if (kws && kws->profile) kws->t_orth += th_now() - tn0;
            }
        }

        if (!inner_bd && k_used > 0) {
            for (int i = k_used - 1; i >= 0; i--) {
                double s = g[(size_t)i];
                for (int k = i + 1; k < k_used; k++) s -= H[(size_t)i * (size_t)m + (size_t)k] * y_sol[(size_t)k];
                const double diag = H[(size_t)i * (size_t)m + (size_t)i];
                if (!(std::fabs(diag) > 0.0) || !std::isfinite(diag)) { inner_bd = true; break; }
                y_sol[(size_t)i] = s / diag;
            }
        }

        if (inner_bd || k_used == 0) {
            if (ir == 0) {
                auto zero_x = [&](int tid) {
                    const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                    for (int i = lo; i < hi; i++) xp[i] = fx[i] ? (inv_md * bp[i]) : 0.0;
                };
                run_slabs(zero_x);
            }
            kr.iters = total_iters;
            kr.breakdown = true;
            break;
        }

        for (int k = 0; k < k_used; k++) y_scaled[(size_t)k] = sc * y_sol[(size_t)k];
        if (ir == 0) {
            auto upd_x0 = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                const double y0 = y_scaled[0];
                const float *z0 = Zbase;
                for (int i = lo; i < hi; i++) xp[i] = fx[i] ? (inv_md * bp[i]) : (y0 * (double)z0[i]);
                for (int k = 1; k < k_used; k++) {
                    const double yk = y_scaled[(size_t)k];
                    const float *zk = Zbase + (size_t)k * (size_t)N;
                    for (int i = lo; i < hi; i++) xp[i] += yk * (double)zk[i];
                }
            };
            run_slabs(upd_x0);
        } else {
            auto upd_x = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                for (int k = 0; k < k_used; k++) {
                    const double yk = y_scaled[(size_t)k];
                    const float *zk = Zbase + (size_t)k * (size_t)N;
                    for (int i = lo; i < hi; i++) xp[i] += yk * (double)zk[i];
                }
            };
            run_slabs(upd_x);
        }

        if (skip_outer_check && ir == 0 && inner_conv &&
            (tol >= 2e-5 || (use_jacobi && total_iters <= 16 && req_rel >= 1e-6))) {
            kr.iters = total_iters;
            kr.final_res = rn * std::sqrt(std::max(0.0, inner_rr_ratio));
            kr.rel_res = kr.final_res / bn;
            kr.converged = true;
            return kr;
        }

        const double t_a64 = (kws && kws->profile) ? th_now() : 0.0;
        apply_tangent_impl(x, w_out, false);
        if (kws && kws->profile) kws->t_A += th_now() - t_a64;

        const double *wp64 = w_out.data();
        auto chk_r64 = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            double s_r2 = 0.0;
            for (int i = lo; i < hi; i++) {
                const double ri = bp[i] - wp64[i];
                rop[i] = ri;
                s_r2 += ri * ri;
            }
            red0[tid].v[0] = s_r2;
        };
        run_slabs(chk_r64);
        double r2_new = 0.0;
        for (int t = 0; t < nt; t++) r2_new += red0[t].v[0];
        const double prev_rn = rn;
        rn = std::sqrt(r2_new);
        kr.iters = total_iters;
        kr.final_res = rn;
        kr.rel_res = rn / bn;
        if (!std::isfinite(rn)) {
            kr.breakdown = true;
            kr.note = "non-finite residual in fgmres f32 IR";
            return kr;
        }
        if (kr.rel_res <= tol) {
            kr.converged = true;
            return kr;
        }
        if ((inner_conv && ir >= 1 && rn >= 0.5 * prev_rn) || (!inner_conv && rn >= 0.99 * prev_rn)) break;
    }
    return kr;
}

// Apply symmetric p-multigrid V-cycle preconditioner (or pure Chebyshev when mass_skip_coarse): z = M * r
void ThermalProblem::apply_pmg(const Vec &r, Vec &z) const
{
    z.resize((size_t)N);
    const char *fx = ts->fixed.data();
    const double *rp = r.data();
    double *zp = z.data();

    // Chebyshev-Jacobi weights from roots of T_m on [lmin, lmax]
    const bool skip_c = mass_skip_coarse;
    const int deg = skip_c ? mass_cheb_deg : cheb_deg;
    const double lmax = (skip_c ? 1.05 : 1.08) * cheb_lmax;
    const double lmin = skip_c ? std::max(0.06 * cheb_lmax, 0.85 * cheb_lmin) : (0.20 * cheb_lmax);
    const double c = 0.5 * (lmax + lmin);
    const double d = 0.5 * (lmax - lmin);
    double om[8] = {};
    constexpr double PI = 3.14159265358979323846;
    for (int j = 0; j < deg; j++) {
        const double root = c + d * std::cos(PI * (2 * j + 1) / (2.0 * deg));
        om[j] = 1.0 / std::max(root, 1e-12);
    }
    const double inv_md = 1.0 / mean_diag;

    if (prof_en) n_pmg_calls++;
    double tp = prof_en ? th_now() : 0.0;

    if (use_f32_pmg()) {
        rf.resize((size_t)N);
        zf_a.resize((size_t)N);
        zf_b.resize((size_t)N);
        wf_s.resize((size_t)N);
        if (!skip_c) {
            rcf.resize((size_t)coarse.nc);
            ecf.resize((size_t)coarse.nc);
        }
        float *rfp = rf.data();
        float *z_cur = zf_a.data();
        float *z_nxt = zf_b.data();
        float *wsp = wf_s.data();
        const float *dif = dinvf.data();
        float omf[8];
        for (int j = 0; j < deg; j++) omf[j] = (float)om[j];

        auto run_slabs = [&](auto &fn) {
            if (nt > 1) {
                if (fsspin::threads() >= nt) fsspin::pfor(nt, fn);
                else {
#pragma omp parallel num_threads(nt)
                    fn(omp_get_thread_num());
                }
            } else {
                fn(0);
            }
        };

        // Step 0: convert r -> rf (0 on fixed) and pre-smooth j=0 (z_cur = om[0]*D^{-1}*rf), tracking max|r|
        fsspin::RedSlot max_acc[64] = {};
        const float w0 = omf[0];
        auto init_w = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            double lm = 0.0;
            for (int i = lo; i < hi; i++) {
                if (fx[i]) {
                    rfp[i] = 0.0f;
                    z_cur[i] = 0.0f;
                } else {
                    const double ri = rp[i];
                    const double ar = std::fabs(ri);
                    if (ar > lm) lm = ar;
                    const float rfi = (float)ri;
                    rfp[i] = rfi;
                    z_cur[i] = w0 * dif[i] * rfi;
                }
            }
            max_acc[tid].v[0] = lm;
        };
        run_slabs(init_w);
        double r_max = 0.0;
        for (int t = 0; t < nt; t++) if (max_acc[t].v[0] > r_max) r_max = max_acc[t].v[0];
        if (r_max == 0.0) {
            auto z_zero = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                std::memset(zp + lo, 0, (size_t)(hi - lo) * sizeof(double));
                for (int i : fixed_thr[(size_t)tid]) zp[i] = inv_md * rp[i];
            };
            run_slabs(z_zero);
            if (prof_en) t_pmg_vec += th_now() - tp;
            return;
        }
        double out_scale = 1.0;
        if (r_max < 1e-9 || r_max > 1e9) {
            out_scale = r_max;
            const double inv_s = 1.0 / r_max;
            auto rescale_w = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                for (int i = lo; i < hi; i++) {
                    if (!fx[i]) {
                        const float rfi = (float)(rp[i] * inv_s);
                        rfp[i] = rfi;
                        z_cur[i] = w0 * dif[i] * rfi;
                    }
                }
            };
            run_slabs(rescale_w);
        }
        if (prof_en) { double t1 = th_now(); t_pmg_vec += t1 - tp; tp = t1; }

        if (skip_c) {
            if (deg <= 1) {
                auto out1_w = [&](int tid) {
                    const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                    if (out_scale == 1.0) {
                        for (int i = lo; i < hi; i++) zp[i] = (double)z_cur[i];
                    } else {
                        for (int i = lo; i < hi; i++) zp[i] = out_scale * (double)z_cur[i];
                    }
                    for (int i : fixed_thr[(size_t)tid]) zp[i] = inv_md * rp[i];
                };
                run_slabs(out1_w);
                if (prof_en) t_pmg_vec += th_now() - tp;
                return;
            }
            for (int j = 1; j < deg - 1; j++) {
                const float wj = omf[j];
                auto mid_w = [&](int tid) {
                    const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                    apply_sym_f32_slab(tid, z_cur, wsp);
                    for (int i = lo; i < hi; i++) z_nxt[i] = z_cur[i] + wj * dif[i] * (rfp[i] - wsp[i]);
                };
                run_slabs(mid_w);
                std::swap(z_cur, z_nxt);
            }
            const float wlast = omf[deg - 1];
            auto last_w = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                apply_sym_f32_slab(tid, z_cur, wsp);
                if (out_scale == 1.0) {
                    for (int i = lo; i < hi; i++) zp[i] = (double)(z_cur[i] + wlast * dif[i] * (rfp[i] - wsp[i]));
                } else {
                    for (int i = lo; i < hi; i++) zp[i] = out_scale * (double)(z_cur[i] + wlast * dif[i] * (rfp[i] - wsp[i]));
                }
                for (int i : fixed_thr[(size_t)tid]) zp[i] = inv_md * rp[i];
            };
            run_slabs(last_w);
            if (prof_en) t_pmg_fine += th_now() - tp;
            return;
        }

        // Pre-smooth steps j = 1..deg-1 (fused slab apply + double-buffered Chebyshev update)
        for (int j = 1; j < deg; j++) {
            const float wj = omf[j];
            auto pre_w = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                apply_sym_f32_slab(tid, z_cur, wsp);
                for (int i = lo; i < hi; i++) z_nxt[i] = z_cur[i] + wj * dif[i] * (rfp[i] - wsp[i]);
            };
            run_slabs(pre_w);
            std::swap(z_cur, z_nxt);
        }

        // Coarse residual: wsp = mask(rf - A_sym * z_cur)
        auto cres_w = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            apply_sym_f32_slab(tid, z_cur, wsp);
            for (int i = lo; i < hi; i++) wsp[i] = rfp[i] - wsp[i];
            for (int i : fixed_thr[(size_t)tid]) wsp[i] = 0.0f;
        };
        run_slabs(cres_w);
        if (prof_en) { double t1 = th_now(); t_pmg_fine += t1 - tp; tp = t1; }

        // Coarse transfer & solve in float32
        coarse.restrict_to_f32(wsp, rcf.data());
        if (prof_en) { double t1 = th_now(); t_pmg_xfer += t1 - tp; tp = t1; }
        direct.solve_f32(rcf.data(), ecf.data());
        if (prof_en) { double t1 = th_now(); t_pmg_coarse += t1 - tp; tp = t1; }
        coarse.prolong_add_f32(ecf.data(), ts->fixed, nlo, fixed_thr, z_cur, nt);
        if (prof_en) { double t1 = th_now(); t_pmg_xfer += t1 - tp; tp = t1; }

        // Post-smooth steps j = deg-1..1 (double-buffered)
        for (int j = deg - 1; j >= 1; j--) {
            const float wj = omf[j];
            auto post_w = [&](int tid) {
                const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
                apply_sym_f32_slab(tid, z_cur, wsp);
                for (int i = lo; i < hi; i++) z_nxt[i] = z_cur[i] + wj * dif[i] * (rfp[i] - wsp[i]);
            };
            run_slabs(post_w);
            std::swap(z_cur, z_nxt);
        }

        // Final post-smooth j = 0 fused with FP32->FP64 output + fixed-DOF scaling
        auto post0_w = [&](int tid) {
            const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
            apply_sym_f32_slab(tid, z_cur, wsp);
            if (out_scale == 1.0) {
                for (int i = lo; i < hi; i++) zp[i] = (double)(z_cur[i] + w0 * dif[i] * (rfp[i] - wsp[i]));
            } else {
                for (int i = lo; i < hi; i++) zp[i] = out_scale * (double)(z_cur[i] + w0 * dif[i] * (rfp[i] - wsp[i]));
            }
            for (int i : fixed_thr[(size_t)tid]) zp[i] = inv_md * rp[i];
        };
        run_slabs(post0_w);
        if (prof_en) t_pmg_fine += th_now() - tp;
        return;
    }

    // FP64 fallback path (extreme mean_diag outside (1e-18, 1e18) or FS_TH_F32=0)
    tmp_w.resize((size_t)N);
    tmp_r.resize((size_t)N);
    const double *di = dinv.data();
    {
        const double w0 = om[0];
        for (int i = 0; i < N; i++) zp[i] = fx[i] ? 0.0 : (w0 * di[i] * rp[i]);
    }
    if (prof_en) { double t1 = th_now(); t_pmg_vec += t1 - tp; tp = t1; }
    for (int j = 1; j < deg; j++) {
        apply_tangent_impl(z, tmp_w, true);
        if (prof_en) { double t1 = th_now(); t_pmg_fine += t1 - tp; tp = t1; }
        const double wj = om[j];
        const double *wp = tmp_w.data();
        for (int i = 0; i < N; i++) {
            if (!fx[i]) zp[i] += wj * di[i] * (rp[i] - wp[i]);
        }
        if (prof_en) { double t1 = th_now(); t_pmg_vec += t1 - tp; tp = t1; }
    }
    if (skip_c) {
        for (int i : fixed_nodes) zp[i] = inv_md * rp[i];
        if (prof_en) t_pmg_vec += th_now() - tp;
        return;
    }

    apply_tangent_impl(z, tmp_w, true);
    if (prof_en) { double t1 = th_now(); t_pmg_fine += t1 - tp; tp = t1; }
    {
        const double *wp = tmp_w.data();
        double *trp = tmp_r.data();
        for (int i = 0; i < N; i++) trp[i] = fx[i] ? 0.0 : (rp[i] - wp[i]);
    }
    if (prof_en) { double t1 = th_now(); t_pmg_vec += t1 - tp; tp = t1; }
    coarse.restrict_to(tmp_r, ts->fixed, tmp_rc);
    if (prof_en) { double t1 = th_now(); t_pmg_xfer += t1 - tp; tp = t1; }
    direct.solve(tmp_rc, tmp_ec);
    if (prof_en) { double t1 = th_now(); t_pmg_coarse += t1 - tp; tp = t1; }
    coarse.prolong_add(tmp_ec, ts->fixed, z);
    if (prof_en) { double t1 = th_now(); t_pmg_xfer += t1 - tp; tp = t1; }

    for (int j = deg - 1; j >= 0; j--) {
        apply_tangent_impl(z, tmp_w, true);
        if (prof_en) { double t1 = th_now(); t_pmg_fine += t1 - tp; tp = t1; }
        const double wj = om[j];
        const double *wp = tmp_w.data();
        for (int i = 0; i < N; i++) {
            if (!fx[i]) zp[i] += wj * di[i] * (rp[i] - wp[i]);
        }
        if (prof_en) { double t1 = th_now(); t_pmg_vec += t1 - tp; tp = t1; }
    }
    for (int i : fixed_nodes) zp[i] = inv_md * rp[i];
    if (prof_en) t_pmg_vec += th_now() - tp;
}

void ThermalFactor::apply(const Vec &r, Vec &z) const
{
    z.resize(r.size());
    L.solve(1, r.data(), n, z.data(), n, w, th_team(), th_threads(n));
}

// The matrix is read off its products: nodes that no row holds together share one product, so every term of the tangent is in it.
bool ThermalFactor::make(const ThermalProblem &p)
{
    n = 0;
    if (refused) return false;
    const int N = p.N;
    std::vector<std::vector<int>> group; // nodes that are coupled with each other, beside the elements
    for (const auto &t : p.ties) {
        if (!t.active) continue;
        std::vector<int> g{t.slave};
        for (int a = 0; a < 6; a++) if (t.w[a] != 0.0) g.push_back(t.master[a]);
        group.push_back(std::move(g));
    }
    for (const auto &c : p.gaps) {
        std::vector<int> g(c.s_nd, c.s_nd + c.ns);
        g.insert(g.end(), c.m_nd, c.m_nd + 6);
        group.push_back(std::move(g));
    }
    const int ne = p.E, ng = (int)group.size();
    auto nodes = [&](int k, const int *&v, int &len) {
        if (k < ne) { v = &p.m.tets[10 * (size_t)k]; len = 10; }
        else { v = group[(size_t)(k - ne)].data(); len = (int)group[(size_t)(k - ne)].size(); }
    };
    std::vector<int> at((size_t)N + 1, 0), in, ptr((size_t)N + 1, 0), col, seen((size_t)N, -1);
    const int *v = nullptr;
    int len = 0;
    for (int k = 0; k < ne + ng; k++) { nodes(k, v, len); for (int a = 0; a < len; a++) at[(size_t)v[a] + 1]++; }
    for (int i = 0; i < N; i++) at[(size_t)i + 1] += at[(size_t)i];
    in.resize((size_t)at[(size_t)N]);
    std::vector<int> next(at.begin(), at.end() - 1);
    for (int k = 0; k < ne + ng; k++) { nodes(k, v, len); for (int a = 0; a < len; a++) in[(size_t)next[(size_t)v[a]]++] = k; }
    for (int i = 0; i < N; i++) {
        const size_t from = col.size();
        seen[(size_t)i] = i;
        col.push_back(i);
        for (int q = at[(size_t)i]; q < at[(size_t)i + 1]; q++) {
            nodes(in[(size_t)q], v, len);
            for (int a = 0; a < len; a++) if (seen[(size_t)v[a]] != i) { seen[(size_t)v[a]] = i; col.push_back(v[a]); }
        }
        std::sort(col.begin() + (std::ptrdiff_t)from, col.end());
        ptr[(size_t)i + 1] = (int)col.size();
    }
    L.analyze(N, ptr.data(), col.data(), th_team(), th_threads(N));
    const char *mb = std::getenv("FS_TH_FACTOR_MB");
    if ((double)L.nnz() * sizeof(double) > (mb && *mb ? 1e6 * std::atof(mb) : max_bytes)) { refused = true; L = SpChol<double>(); return false; }
    std::vector<int> color((size_t)N, -1), taken;
    int colors = 0;
    for (int i = 0; i < N; i++) {
        for (int q = ptr[(size_t)i]; q < ptr[(size_t)i + 1]; q++) {
            const int j = col[(size_t)q];
            for (int r = ptr[(size_t)j]; r < ptr[(size_t)j + 1]; r++) if (const int c = color[(size_t)col[(size_t)r]]; c >= 0) taken[(size_t)c] = i;
        }
        int c = 0;
        while (c < colors && taken[(size_t)c] == i) c++;
        if (c == colors) { colors++; taken.push_back(-1); }
        color[(size_t)i] = c;
    }
    std::vector<double> val(col.size(), 0.0);
    Vec x((size_t)N), y;
    for (int c = 0; c < colors; c++) {
        for (int i = 0; i < N; i++) x[(size_t)i] = color[(size_t)i] == c ? 1.0 : 0.0;
        p.apply_tangent_impl(x, y, true);
        for (int i = 0; i < N; i++)
            for (int q = ptr[(size_t)i]; q < ptr[(size_t)i + 1]; q++)
                if (color[(size_t)col[(size_t)q]] == c) { val[(size_t)q] = y[(size_t)i]; break; }
    }
    if (!L.factor(ptr.data(), col.data(), val.data(), 0.0, th_team(), th_threads(N))) { refused = true; return false; }
    n = N;
    return true;
}

} // namespace thermal_parts
} // namespace fs
