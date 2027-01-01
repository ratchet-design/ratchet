#pragma once
// What the parts of the thermal solver share: thermal.cpp (setup of a problem, time steps, Newton), thermal_ops.cpp (residual,
// tangent, heat flux), thermal_pre.cpp (coarse levels, preconditioner, inner iterations). Each compiles in a part of the time of one file.
#include "thermal.hpp"
#include "thermal_dev.hpp"
#include "memtrack.hpp"
#include "thermal_kernel.h"
#include "krylov.hpp"
#include "nl_mortar.hpp"
#include "nl_surface.hpp"
#include "spchol.hpp"
#include "spin.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/SparseCore>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <omp.h>
#include <unordered_map>
#include <unordered_set>

namespace fs {
namespace thermal_parts {

static inline double th_now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline double eval_amp(const Model &m, int amp_idx, double t_step, double t0)
{
    if (amp_idx < 0) return 1.0; // CalculiX *HEAT TRANSFER default is STEP (1.0)
    return m.amplitudes[(size_t)amp_idx].eval(t_step, t0);
}

// Heat flux at the nodes of a tet10 from its four Gauss points: linear to the corners, their mean at the middle of an edge
inline void gp_flux_to_nodes(const double qgp[12], double qn[30])
{
    constexpr double INV_AB = 1.0 / (FS_TH_GA - FS_TH_GB);
    for (int comp = 0; comp < 3; comp++) {
        const double sum = qgp[comp] + qgp[3 + comp] + qgp[6 + comp] + qgp[9 + comp];
        const double gbs = FS_TH_GB * sum;
        for (int a = 0; a < 4; a++)
            qn[3 * a + comp] = (qgp[3 * a + comp] - gbs) * INV_AB;
        for (int edge = 0; edge < 6; edge++)
            qn[3 * (4 + edge) + comp] = 0.5 * (qn[3 * FS_TH_EDGE_I[edge] + comp] + qn[3 * FS_TH_EDGE_J[edge] + comp]);
    }
}

inline const Model::MatProps &elem_mat(const Model &m, int e)
{
    return m.single_material ? m.materials[0] : m.materials[(size_t)m.elem_mat[(size_t)e]];
}

// ---------------------------------------------------------------- Surface weights
static constexpr double TH_NTS_W[6] = {
    0.001, 0.001, 0.001, 997.0 / 3000.0, 997.0 / 3000.0, 997.0 / 3000.0
};

// Compute 3-pt interior face GP weights w3[3] = (1/6) * ||t_eta x t_xi|| on a tri6 face.
inline void compute_tri6_gp3_weights(const double *X, const int nd[6], double w3[3])
{
    double Xf[18];
    for (int a = 0; a < 6; a++) {
        const double *p = X + 3 * (size_t)nd[a];
        Xf[3 * a + 0] = p[0]; Xf[3 * a + 1] = p[1]; Xf[3 * a + 2] = p[2];
    }
    for (int p = 0; p < 3; p++) {
        double x[3], tx[3], te[3], n[3], cr[3];
        tri6_eval(Xf, FS_TH_TRI3_XI[p], FS_TH_TRI3_ETA[p], x, tx, te, n);
        cross3(te, tx, cr);
        w3[p] = FS_TH_TRI3_W * std::sqrt(dot3(cr, cr));
    }
}

// ---------------------------------------------------------------- ScalarDirect (sparse Cholesky, spchol.hpp)

struct ScalarDirect {
    int n = 0;
    bool ok = false;
    bool use_f32 = false;
    bool has_symbolic = false;
    std::vector<int> cp, ci; // lower-triangle CSC pattern (col j has rows i >= j)
    std::vector<int> ap, ac, ak; // the rows of the whole matrix: columns and the entry of ci with the value
    std::vector<double> ax;
    SpChol<float> L32;
    SpChol<double> L64;
    mutable SpChol<float>::Work w32;
    mutable SpChol<double>::Work w64;

    void clear()
    {
        L32 = SpChol<float>();
        L64 = SpChol<double>();
        use_f32 = has_symbolic = ok = false;
        n = 0;
    }

    void set_pattern(int n_, std::vector<int> cp_, std::vector<int> ci_)
    {
        clear();
        n = n_;
        cp = std::move(cp_);
        ci = std::move(ci_);
        ap.assign((size_t)n + 1, 0);
        for (int j = 0; j < n; j++)
            for (int k = cp[(size_t)j]; k < cp[(size_t)j + 1]; k++) {
                ap[(size_t)j + 1]++;
                if (ci[(size_t)k] != j) ap[(size_t)ci[(size_t)k] + 1]++;
            }
        for (int i = 0; i < n; i++) ap[(size_t)i + 1] += ap[(size_t)i];
        ac.resize((size_t)ap[(size_t)n]);
        ak.resize(ac.size());
        std::vector<int> at(ap.begin(), ap.end() - 1);
        auto put = [&](int i, int j, int k) { ac[(size_t)at[(size_t)i]] = j; ak[(size_t)at[(size_t)i]++] = k; };
        for (int j = 0; j < n; j++) // rows come out ascending: row i gets its columns j < i before its own column
            for (int k = cp[(size_t)j]; k < cp[(size_t)j + 1]; k++) {
                put(j, ci[(size_t)k], k);
                if (ci[(size_t)k] != j) put(ci[(size_t)k], j, k);
            }
    }

    bool factor(const std::vector<double> &cx, double shift = 0.0, bool force_f64 = false);

    void solve(const Vec &r, Vec &z) const
    {
        z.resize((size_t)n);
        if (n <= 0) return;
        if (!ok) { z.assign((size_t)n, 0.0); return; }
        if (use_f32) L32.solve(1, r.data(), n, z.data(), n, w32);
        else L64.solve(1, r.data(), n, z.data(), n, w64);
    }

    void solve_f32(const float *rp, float *zp) const
    {
        if (n <= 0) return;
        if (!ok) { std::memset(zp, 0, (size_t)n * sizeof(float)); return; }
        if (use_f32) L32.solve(1, rp, n, zp, n, w32);
        else L64.solve(1, rp, n, zp, n, w64);
    }
};

// ---------------------------------------------------------------- ScalarCoarseSolver (UA-AMG + Eisenstat SGS + K-cycle)

struct ScalarCoarseSolver {
    struct Level {
        int n = 0, nc = 0;
        // Strict lower (cols < i) and strict upper (cols > i) float32 CSR + diagonal for fast Eisenstat SGS
        std::vector<int> lptr, lcol, l_to_u;
        std::vector<float> lval;
        std::vector<int> uptr, ucol;
        std::vector<float> uval;
        std::vector<float> diag, dinv;
        // Parallel L1-Block-SGS partition (active when nt_c > 1)
        int nt_c = 1;
        std::vector<int> slab_lo;        // size nt_c + 1
        std::vector<int> l_split, u_split; // per-row split: lcol<lo -> L_out, lcol>=lo -> L_in; ucol<hi -> U_in, ucol>=hi -> U_out
        std::vector<float> delta, tdinv; // delta[i] = 0.5*sum_{off-slab}|A_ij|, tdinv[i] = 1/(D_i + delta_i)
        std::vector<int> agg_ptr, agg_nodes; // coarse->fine CSR for race-free parallel restriction
        mutable std::vector<float> x2buf;
        // Aggregation & fast Galerkin value scatter maps (for O(nnz) refactor!)
        std::vector<int> agg;
        std::vector<int> diag_pos; // size n -> CSC index in coarse level
        std::vector<int> u_pos;    // size ucol.size() -> >=0: add 1x to u_pos; <0: add 2x to ~u_pos
        // Reusable float32 scratch per level
        mutable std::vector<float> rc, ec;
    };

    int n0 = 0;
    bool use_amg = false;
    bool has_hierarchy = false;
    int top_iters = 2;   // 1 = single cycle on A_c, 2 = 2-step FCG on A_c
    double top_early = 0.04;
    int coarse_min = 1200;
    int coarsest_max = 750;
    int max_agg = 10;
    double theta = 0.25;
    float omega_p = 1.0f;
    int par_min = 3000;
    int par_slab = 1500;

    std::vector<int> cp0, ci0;
    std::vector<Level> lvls;
    std::vector<std::vector<int>> c_cp, c_ci;
    std::vector<std::vector<double>> c_cx;
    ScalarDirect direct;
    std::vector<double> D_dbl_buf, U_dbl_buf;
    mutable std::vector<float> bf0, xf0, sc1, sv1, sc2, stv;

    bool is_linear_spd() const
    {
        return !use_amg || top_iters <= 1;
    }

    void init_opts()
    {
        if (const char *e = std::getenv("FS_TH_CAMG_TOP")) if (*e) top_iters = std::max(1, std::min(2, std::atoi(e)));
        if (const char *e = std::getenv("FS_TH_CAMG_EARLY")) if (*e) top_early = std::max(0.0, std::atof(e));
        if (const char *e = std::getenv("FS_TH_COARSE_MIN")) if (*e) coarse_min = std::max(64, std::atoi(e));
        if (const char *e = std::getenv("FS_TH_CAMG_MAX")) if (*e) coarsest_max = std::max(64, std::atoi(e));
        if (const char *e = std::getenv("FS_TH_CAMG_AGG")) if (*e) max_agg = std::max(3, std::atoi(e));
        if (const char *e = std::getenv("FS_TH_CAMG_THETA")) if (*e) theta = std::atof(e);
        if (const char *e = std::getenv("FS_TH_CAMG_OMEGA")) if (*e) omega_p = (float)std::atof(e);
        if (const char *e = std::getenv("FS_TH_CAMG_PAR")) {
            if (*e && *e == '0') par_min = 1 << 30;
        }
        if (const char *e = std::getenv("FS_TH_CAMG_PAR_MIN")) if (*e) par_min = std::max(512, std::atoi(e));
        if (const char *e = std::getenv("FS_TH_CAMG_SLAB")) if (*e) par_slab = std::max(256, std::atoi(e));
    }

    void set_pattern(int n_, std::vector<int> cp_, std::vector<int> ci_)
    {
        init_opts();
        n0 = n_;
        cp0 = std::move(cp_);
        ci0 = std::move(ci_);
        lvls.clear();
        c_cp.clear();
        c_ci.clear();
        c_cx.clear();
        has_hierarchy = false;
        const char *env_amg = std::getenv("FS_TH_COARSE_AMG");
        use_amg = (n0 > coarse_min) && !(env_amg && *env_amg == '0');
        if (!use_amg) {
            direct.set_pattern(n0, cp0, ci0);
        } else {
            direct.clear();
        }
    }

    static void split_csc_to_lu_pattern(int n, const std::vector<int> &cp, const std::vector<int> &ci, Level &L);

    static void setup_level_slabs(Level &L, int par_min, int par_slab);

    static void fill_lu_values(int n, const std::vector<int> &cp, const std::vector<int> &ci,
                               const std::vector<double> &cx, Level &L, std::vector<double> &D_dbl,
                               std::vector<double> &U_dbl);

    int build_agg(const Level &L, const std::vector<double> &D_dbl, const std::vector<double> &U_dbl,
                  std::vector<int> &agg) const;

    static void build_galerkin_pattern(Level &L, std::vector<int> &cp_c, std::vector<int> &ci_c);

    static void scatter_galerkin_values(const Level &L, const std::vector<double> &D_dbl,
                                        const std::vector<double> &U_dbl, int nc,
                                        const std::vector<int> &cp_c, std::vector<double> &cx_c)
    {
        const size_t nnz_c = (size_t)cp_c[(size_t)nc];
        cx_c.assign(nnz_c, 0.0);
        double * __restrict__ cxp = cx_c.data();
        const int * __restrict__ dp_idx = L.diag_pos.data();
        const double * __restrict__ Dp = D_dbl.data();
        const int n = L.n;
        for (int i = 0; i < n; i++) cxp[dp_idx[i]] += Dp[i];
        const size_t nu = U_dbl.size();
        const int * __restrict__ up_idx = L.u_pos.data();
        const double * __restrict__ Up = U_dbl.data();
        for (size_t k = 0; k < nu; k++) {
            const int p = up_idx[k];
            if (p >= 0) cxp[p] += Up[k];
            else cxp[~p] += 2.0 * Up[k];
        }
        const int * __restrict__ cpc = cp_c.data();
        for (int a = 0; a < nc; a++) {
            const int dpos = cpc[a];
            if (!(cxp[dpos] > 0.0)) cxp[dpos] = 1.0;
        }
    }

    bool factor(const std::vector<double> &cx_in, bool rebuild_hierarchy = false);

    void cycle_f32(int lvl, const float *b, float *x) const;

    void solve_f32(const float *bp, float *xp) const;

    void solve(const Vec &r, Vec &z) const
    {
        if (!use_amg) { direct.solve(r, z); return; }
        z.resize((size_t)n0);
        const double *rp = r.data();
        float *bp = bf0.data();
        float *xp = xf0.data();
        for (int i = 0; i < n0; i++) bp[i] = (float)rp[i];
        solve_f32(bp, xp);
        double *zp = z.data();
        for (int i = 0; i < n0; i++) zp[i] = (double)xp[i];
    }

    std::string info() const
    {
        if (!use_amg) return std::string("direct(sparse Cholesky)");
        std::string s = "ua_amg(";
        for (size_t l = 0; l < lvls.size(); l++) s += std::to_string(lvls[l].n) + "->";
        s += std::to_string(direct.n) + ")";
        return s;
    }
};

// ---------------------------------------------------------------- Precomputed thermal structures

struct PreBodyFlux {
    int elem = -1;
    int amp = -1;
    double q0 = 0.0;
    double wN[10] = {};
};

struct PreSurfFlux {
    int nd[6] = {};
    int amp = -1;
    double q0 = 0.0;
    double wN[6] = {};
};

struct PreFilmFace {
    int nd[6] = {};
    int amp = -1;
    int film_amp = -1;
    double t_sink0 = 0.0;
    double h0 = 0.0;
    double wN[6] = {};
    double w3[3] = {};
    double M6[36] = {}; // sum_{p=0}^2 w_p N_a(p) N_b(p)
    float M6f[36] = {};
};

struct PreRadFace {
    int nd[6] = {};
    int amp = -1;
    int rad_amp = -1;
    double t_sink0 = 0.0;
    double eps0 = 0.0;
    double w3[3] = {};
    double ht3[3] = {}; // cached w_p * 4 * sigma * eps(t) * theta_p^3 (tangent)
    float ht3f[3] = {};
};

struct ThermalTie {
    int slave = -1;
    int master[6] = {};
    double w[6] = {};
    float wf[6] = {};
    double kappa = 0.0;
    float kappaf = 0.0f;
    bool active = true;
};

struct GapCurve {
    std::vector<std::pair<double, double>> pts; // sorted (temp, h) at p = 0
    bool has_temp_dep = false;
    void eval(double T, double &h_out, double &dh_out) const
    {
        if (pts.empty()) { h_out = 0.0; dh_out = 0.0; return; }
        if (pts.size() == 1 || T <= pts.front().first) { h_out = pts.front().second; dh_out = 0.0; return; }
        if (T >= pts.back().first) { h_out = pts.back().second; dh_out = 0.0; return; }
        for (size_t i = 0; i + 1 < pts.size(); i++) {
            if (T <= pts[i + 1].first) {
                const double dt = pts[i + 1].first - pts[i].first;
                if (dt <= 0.0) { h_out = pts[i + 1].second; dh_out = 0.0; return; }
                dh_out = (pts[i + 1].second - pts[i].second) / dt;
                h_out = pts[i].second + (T - pts[i].first) * dh_out;
                return;
            }
        }
        h_out = pts.back().second;
        dh_out = 0.0;
    }
};

struct ThermalGapPt {
    int ns = 6;
    int s_nd[6] = {};
    double Ns[6] = {};
    float Nsf[6] = {};
    int m_nd[6] = {};
    double Nm[6] = {};
    float Nmf[6] = {};
    double w0 = 0.0;
    int curve_idx = 0;
    // Cached tangent quantities at current T:
    double wh = 0.0;           // w0 * h
    float whf = 0.0f;          // max(0, wh) in float32
    double w_half_hp_dT = 0.0; // w0 * 0.5 * dh/dT * (Ts - Tm)
    float w_half_hp_dTf = 0.0f;
};

// ---------------------------------------------------------------- ScalarCoarse (C3D10 -> C3D4 Galerkin)

struct ScalarCoarse {
    int n_fine = 0;
    int nc = 0;
    std::vector<int> c1, c2;     // fine node -> coarse node(s); corner: c1>=0, c2=-1; midside: c1>=0, c2>=0
    std::vector<int> c1_b, c2_b; // branchless prolongation pairs (c2_b = c1 for corners)
    bool has_orphans = false;
    std::vector<int> rptr, rcol;
    std::vector<double> rw;
    std::vector<float> rwf;
    // CSC lower-triangle pattern & fast scatter
    std::vector<int> cp, ci;
    std::vector<int> elem_pos; // 10 * E CSC offsets for element 4x4 upper triangle (0<=a<=b<4)
    // Race-free thread partition of CSC positions [cpos_lo[t], cpos_lo[t+1]) for parallel Galerkin assembly
    int c_nt = 1;
    std::vector<int> cpos_lo;
    std::vector<std::vector<int>> cel_in, cel_bd;

    void build(const Model &m, const std::vector<ThermalTie> &ties, const std::vector<ThermalGapPt> &gaps, int nt_hint = 1);

    int find_pos(int a, int b) const
    {
        const int j = std::min(a, b), i = std::max(a, b);
        const int lo = cp[(size_t)j], hi = cp[(size_t)j + 1];
        const int *it = std::lower_bound(ci.data() + lo, ci.data() + hi, i);
        return (int)(it - ci.data());
    }

    void add_rank1_fine(const int *nds, const double *vals, int count, double scale,
                        const std::vector<char> &fixed, std::vector<double> &cx) const;

    void restrict_to(const Vec &rf, const std::vector<char> &fixed, Vec &rc) const;

    void prolong_add(const Vec &ec, const std::vector<char> &fixed, Vec &z) const
    {
        const double *ep = ec.data();
        double *zp = z.data();
        const char *fx = fixed.data();
        auto body = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t v = lo; v < hi; v++) {
                if (fx[v]) continue;
                const int a = c1[(size_t)v];
                if (a < 0) continue;
                const int b = c2[(size_t)v];
                zp[v] += (b < 0) ? ep[a] : 0.5 * (ep[a] + ep[b]);
            }
        };
        if (fsspin::threads() >= 2 && n_fine > 1024) {
            fsspin::prange(n_fine, body);
        } else {
#pragma omp parallel for schedule(static) if (n_fine > 8192)
            for (int v = 0; v < n_fine; v++) {
                if (fx[v]) continue;
                const int a = c1[(size_t)v];
                if (a < 0) continue;
                const int b = c2[(size_t)v];
                zp[v] += (b < 0) ? ep[a] : 0.5 * (ep[a] + ep[b]);
            }
        }
    }

    // Caller guarantees rp[fixed] == 0.0f so inner loop is branchless.
    void restrict_to_f32(const float *rp, float *cp_out) const
    {
        const int * __restrict__ ptr = rptr.data();
        const int * __restrict__ col = rcol.data();
        const float * __restrict__ wf = rwf.data();
        auto body = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t c = lo; c < hi; c++) {
                float s = 0.0f;
                for (int k = ptr[c]; k < ptr[c + 1]; k++) s += wf[k] * rp[col[k]];
                cp_out[c] = s;
            }
        };
        if (fsspin::threads() >= 2 && nc > 256) {
            fsspin::prange(nc, body);
        } else {
#pragma omp parallel for schedule(static) if (nc > 4096)
            for (int c = 0; c < nc; c++) {
                float s = 0.0f;
                for (int k = ptr[c]; k < ptr[c + 1]; k++) s += wf[k] * rp[col[k]];
                cp_out[c] = s;
            }
        }
    }

    void prolong_add_f32(const float *ep, const std::vector<char> &fixed,
                         const std::vector<int> &nlo_ref,
                         const std::vector<std::vector<int>> &fixed_thr,
                         float *zp, int nt_use) const;
};

// ---------------------------------------------------------------- Precomputed material slopes (division-free scalar & AVX2)

#if defined(FS_TH_HAVE_SIMD)
static FS_TH_FORCE_INLINE void store_v4_to_f32(float *dst, fs_th_v4 v)
{
#ifdef __AVX__
    __m256d dv;
    std::memcpy(&dv, &v, sizeof(dv));
    _mm_storeu_ps(dst, _mm256_cvtpd_ps(dv));
#else
    alignas(32) double tmp[4];
    std::memcpy(tmp, &v, sizeof(tmp));
    dst[0] = (float)tmp[0]; dst[1] = (float)tmp[1];
    dst[2] = (float)tmp[2]; dst[3] = (float)tmp[3];
#endif
}

template <bool NEED_DERIV>
static inline void eval_pwl_v4(fs_th_v4 Tv, int n, const double * __restrict__ xs,
                               const double * __restrict__ ys, const double * __restrict__ sl,
                               bool strict_inc, fs_th_v4 &val_out, fs_th_v4 &dval_out)
{
    if (n <= 1) {
        const double y0 = (n == 1) ? ys[0] : 0.0;
        val_out = fs_th_v4{y0, y0, y0, y0};
        if constexpr (NEED_DERIV) dval_out = fs_th_v4{0.0, 0.0, 0.0, 0.0};
        return;
    }
#ifdef __AVX__
    if (strict_inc && n == 2) {
        __m256d T;
        std::memcpy(&T, &Tv, sizeof(T));
        const __m256d t0 = _mm256_set1_pd(xs[0]);
        const __m256d t1 = _mm256_set1_pd(xs[1]);
        const __m256d tc = _mm256_min_pd(_mm256_max_pd(T, t0), t1);
        const __m256d s0 = _mm256_set1_pd(sl[0]);
        const __m256d val = _mm256_add_pd(_mm256_set1_pd(ys[0]), _mm256_mul_pd(_mm256_sub_pd(tc, t0), s0));
        std::memcpy(&val_out, &val, sizeof(val_out));
        if constexpr (NEED_DERIV) {
            const __m256d in_lo = _mm256_cmp_pd(T, t0, _CMP_GT_OQ);
            const __m256d in_hi = _mm256_cmp_pd(T, t1, _CMP_LT_OQ);
            const __m256d dv = _mm256_and_pd(_mm256_and_pd(in_lo, in_hi), s0);
            std::memcpy(&dval_out, &dv, sizeof(dval_out));
        }
        return;
    }
    if (strict_inc && n <= 16) {
        __m256d T;
        std::memcpy(&T, &Tv, sizeof(T));
        __m256d val = _mm256_set1_pd(ys[n - 1]);
        __m256d dv  = _mm256_setzero_pd();
        for (int i = n - 2; i >= 0; i--) {
            const __m256d t_hi = _mm256_set1_pd(xs[i + 1]);
            const __m256d mask = (i == n - 2)
                ? _mm256_cmp_pd(T, t_hi, _CMP_LT_OQ)
                : _mm256_cmp_pd(T, t_hi, _CMP_LE_OQ);
            const __m256d t_lo = _mm256_set1_pd(xs[i]);
            const __m256d y_lo = _mm256_set1_pd(ys[i]);
            const __m256d s_i  = _mm256_set1_pd(sl[i]);
            const __m256d cand = _mm256_add_pd(y_lo, _mm256_mul_pd(_mm256_sub_pd(T, t_lo), s_i));
            val = _mm256_blendv_pd(val, cand, mask);
            if constexpr (NEED_DERIV) dv = _mm256_blendv_pd(dv, s_i, mask);
        }
        const __m256d mask_lo = _mm256_cmp_pd(T, _mm256_set1_pd(xs[0]), _CMP_LE_OQ);
        val = _mm256_blendv_pd(val, _mm256_set1_pd(ys[0]), mask_lo);
        if constexpr (NEED_DERIV) dv = _mm256_blendv_pd(dv, _mm256_setzero_pd(), mask_lo);
        std::memcpy(&val_out, &val, sizeof(val_out));
        if constexpr (NEED_DERIV) std::memcpy(&dval_out, &dv, sizeof(dval_out));
        return;
    }
#endif
    (void)strict_inc;
    alignas(32) double tb[4], vb[4], db[4];
    std::memcpy(tb, &Tv, sizeof(tb));
    for (int l = 0; l < 4; l++) {
        const double T = tb[l];
        if (T <= xs[0]) { vb[l] = ys[0]; db[l] = 0.0; }
        else if (T >= xs[n - 1]) { vb[l] = ys[n - 1]; db[l] = 0.0; }
        else {
            vb[l] = ys[n - 1]; db[l] = 0.0;
            for (int i = 0; i + 1 < n; i++) {
                if (T <= xs[i + 1]) {
                    if (xs[i + 1] <= xs[i]) { vb[l] = ys[i + 1]; db[l] = 0.0; }
                    else { vb[l] = ys[i] + (T - xs[i]) * sl[i]; db[l] = sl[i]; }
                    break;
                }
            }
        }
    }
    std::memcpy(&val_out, vb, sizeof(val_out));
    if constexpr (NEED_DERIV) std::memcpy(&dval_out, db, sizeof(dval_out));
}
#endif

struct MatFast {
    bool iso = true;
    bool k_const = true;
    bool cp_const = true;
    bool k_strict_inc = true;
    bool cp_strict_inc = true;
    double rho = 0.0;
    double k0[3] = {0.0, 0.0, 0.0};
    double cp0 = 0.0;
    int n_k = 0;
    std::vector<double> k_T, k_val, k_slope;
    int n_cp = 0;
    std::vector<double> cp_T, cp_val, cp_slope;

    void init(const Model::MatProps &mp)
    {
        iso = !mp.cond_ortho;
        rho = mp.density;
        n_k = (int)mp.conductivity.size();
        k_const = (n_k <= 1);
        if (n_k >= 1) {
            for (int c = 0; c < 3; c++) k0[c] = mp.conductivity[0].k[c];
        }
        k_T.resize((size_t)n_k);
        k_val.resize((size_t)n_k);
        k_slope.assign((size_t)std::max(0, n_k - 1), 0.0);
        k_strict_inc = true;
        for (int i = 0; i < n_k; i++) {
            k_T[(size_t)i] = mp.conductivity[(size_t)i].temp;
            k_val[(size_t)i] = mp.conductivity[(size_t)i].k[0];
        }
        for (int i = 0; i + 1 < n_k; i++) {
            const double dt = k_T[(size_t)i + 1] - k_T[(size_t)i];
            if (dt > 0.0) k_slope[(size_t)i] = (k_val[(size_t)i + 1] - k_val[(size_t)i]) / dt;
            else k_strict_inc = false;
        }

        n_cp = (int)mp.specific_heat.size();
        cp_const = (n_cp <= 1);
        cp0 = (n_cp >= 1) ? mp.specific_heat[0].first : 0.0;
        cp_T.resize((size_t)n_cp);
        cp_val.resize((size_t)n_cp);
        cp_slope.assign((size_t)std::max(0, n_cp - 1), 0.0);
        cp_strict_inc = true;
        for (int i = 0; i < n_cp; i++) {
            cp_val[(size_t)i] = mp.specific_heat[(size_t)i].first;
            cp_T[(size_t)i] = mp.specific_heat[(size_t)i].second;
        }
        for (int i = 0; i + 1 < n_cp; i++) {
            const double dt = cp_T[(size_t)i + 1] - cp_T[(size_t)i];
            if (dt > 0.0) cp_slope[(size_t)i] = (cp_val[(size_t)i + 1] - cp_val[(size_t)i]) / dt;
            else cp_strict_inc = false;
        }
    }

    inline void eval_k_iso(double T, double &k_out, double &dk_out) const
    {
        if (k_const) { k_out = k0[0]; dk_out = 0.0; return; }
        if (T <= k_T[0]) { k_out = k_val[0]; dk_out = 0.0; return; }
        if (T >= k_T[(size_t)n_k - 1]) { k_out = k_val[(size_t)n_k - 1]; dk_out = 0.0; return; }
        for (int i = 0; i + 1 < n_k; i++) {
            if (T <= k_T[(size_t)i + 1]) {
                if (k_T[(size_t)i + 1] <= k_T[(size_t)i]) { k_out = k_val[(size_t)i + 1]; dk_out = 0.0; return; }
                const double sl = k_slope[(size_t)i];
                k_out = k_val[(size_t)i] + (T - k_T[(size_t)i]) * sl;
                dk_out = sl;
                return;
            }
        }
        k_out = k_val[(size_t)n_k - 1]; dk_out = 0.0;
    }

    inline void eval_cp(double T, double &cp_out, double &dcp_out) const
    {
        if (cp_const) { cp_out = cp0; dcp_out = 0.0; return; }
        if (T <= cp_T[0]) { cp_out = cp_val[0]; dcp_out = 0.0; return; }
        if (T >= cp_T[(size_t)n_cp - 1]) { cp_out = cp_val[(size_t)n_cp - 1]; dcp_out = 0.0; return; }
        for (int i = 0; i + 1 < n_cp; i++) {
            if (T <= cp_T[(size_t)i + 1]) {
                if (cp_T[(size_t)i + 1] <= cp_T[(size_t)i]) { cp_out = cp_val[(size_t)i + 1]; dcp_out = 0.0; return; }
                const double sl = cp_slope[(size_t)i];
                cp_out = cp_val[(size_t)i] + (T - cp_T[(size_t)i]) * sl;
                dcp_out = sl;
                return;
            }
        }
        cp_out = cp_val[(size_t)n_cp - 1]; dcp_out = 0.0;
    }

#if defined(FS_TH_HAVE_SIMD)
    template <bool NEED_DERIV>
    inline void eval_k_v4(fs_th_v4 T, fs_th_v4 &k_out, fs_th_v4 &dk_out) const
    {
        eval_pwl_v4<NEED_DERIV>(T, n_k, k_T.data(), k_val.data(), k_slope.data(), k_strict_inc, k_out, dk_out);
    }
    template <bool NEED_DERIV>
    inline void eval_cp_v4(fs_th_v4 T, fs_th_v4 &cp_out, fs_th_v4 &dcp_out) const
    {
        eval_pwl_v4<NEED_DERIV>(T, n_cp, cp_T.data(), cp_val.data(), cp_slope.data(), cp_strict_inc, cp_out, dcp_out);
    }
#endif
};

// ---------------------------------------------------------------- Packed SIMD element batches (FP64 width-4 & FP32 width-8)

struct Pack4 {
    int nb = 0;
    int uniform_mat = -1; // ISO_AFF: >=0 if ALL valid elements in pack share one material, else -1
    std::vector<int> elems;     // size 4 * nb (-1 for padded lanes)
    std::vector<int> batch_mat; // ISO_AFF: size nb (>=0 if all valid lanes share mat, else -1)
    std::vector<int> lane_mat;  // ISO_AFF: size 4 * nb
    NoInitVec<int> nd;          // size 40 * nb: 40*b + 4*a + l
    NoInitVec<double> M;        // AFF/ISO_AFF: 24 * nb (G_iso for ISO_AFF); GEN: 96 * nb
    NoInitVec<double> w_rho;    // ISO_AFF: 4 * nb (w0 * rho, 0 on padded lanes)
    NoInitVec<double> K;        // ISO_AFF: 16 * nb (4 GPs * 4 lanes)
    NoInitVec<double> Tpg;      // ISO_AFF: 16 * nb cached T_prev_eff at GPs per increment
    NoInitVec<double> C;        // AFF: 4 * nb; ISO_AFF/GEN: 16 * nb
    NoInitVec<double> S;        // ISO_AFF/GEN + any_temp_cond only: 48 * nb
};

struct Pack8 {
    int nb = 0;
    std::vector<int> elems;     // size 8 * nb (-1 for padded lanes)
    NoInitVec<int> nd;          // size 80 * nb: 80*b + 8*a + l
    NoInitVec<float> M;         // AFF/ISO_AFF: 48 * nb (G_iso for ISO_AFF); GEN: 192 * nb
    NoInitVec<float> K;         // ISO_AFF: 32 * nb (4 GPs * 8 lanes)
    NoInitVec<float> C;         // AFF: 8 * nb; ISO_AFF/GEN: 32 * nb (clamped >= 0)
    NoInitVec<float> S;         // ISO_AFF/GEN + any_temp_cond only: 96 * nb
};

template <int MODE, bool INTERIOR, bool HAS_CAP, bool HAS_S, bool CLAMP_C, bool DIFF_CAP>
static inline void apply_pack4_tpl(const Pack4 &pk, double cap_scale,
                                   const double * __restrict__ xp,
                                   const double * __restrict__ xpp,
                                   double * __restrict__ yp,
                                   int lo, int hi)
{
    const int nb = pk.nb;
    if (nb == 0) return;
    const int * __restrict__ ndp = pk.nd.data();
    const double * __restrict__ Mp = pk.M.data();
    const double * __restrict__ Kp = (MODE == 2) ? pk.K.data() : nullptr;
    const double * __restrict__ Cp = HAS_CAP ? pk.C.data() : nullptr;
    const double * __restrict__ Sp = HAS_S ? pk.S.data() : nullptr;
    const unsigned ulen = (unsigned)(hi - lo);
    constexpr int M_STRIDE = (MODE == 0) ? 96 : 24;
    constexpr int C_STRIDE = (MODE == 1) ? 4 : 16;

    for (int b = 0; b < nb; b++) {
        const int * __restrict__ nd = ndp + 40 * (size_t)b;
#if defined(FS_TH_HAVE_SIMD)
        fs_th_v4 Tpg[4];
        if constexpr (HAS_CAP && DIFF_CAP) {
            fs_th_v4 Tpe[10];
            th_gather10_v4(xpp, nd, Tpe);
            th_tet10_eval_gp_T_vec<fs_th_v4, double>(Tpe, Tpg);
        }
        fs_th_v4 Te[10], fe[10];
        th_gather10_v4(xp, nd, Te);
        const fs_th_v4 *Mv = reinterpret_cast<const fs_th_v4 *>(Mp + (size_t)M_STRIDE * (size_t)b);
        const fs_th_v4 *Kv = (MODE == 2) ? reinterpret_cast<const fs_th_v4 *>(Kp + 16 * (size_t)b) : nullptr;
        const fs_th_v4 *Cv = HAS_CAP ? reinterpret_cast<const fs_th_v4 *>(Cp + (size_t)C_STRIDE * (size_t)b) : nullptr;
        const fs_th_v4 *Sv = HAS_S ? reinterpret_cast<const fs_th_v4 *>(Sp + 48 * (size_t)b) : nullptr;
        th_tet10_apply_vec<fs_th_v4, double, MODE, HAS_CAP, HAS_S, CLAMP_C, DIFF_CAP>(
            Mv, Kv, Cv, Sv, cap_scale, Te, (HAS_CAP && DIFF_CAP) ? Tpg : nullptr, fe);
        th_scatter10_v4<INTERIOR>(yp, nd, fe, lo, ulen);
#else
        for (int l = 0; l < 4; l++) {
            double Te[10], Tpe[10], Tpg[4], fe[10], Ml[(MODE == 0) ? 24 : 6], Kl[4], Cl[(MODE == 1) ? 1 : 4], Sl[12];
            for (int a = 0; a < 10; a++) Te[a] = xp[nd[4 * a + l]];
            if constexpr (HAS_CAP && DIFF_CAP) {
                for (int a = 0; a < 10; a++) Tpe[a] = xpp[nd[4 * a + l]];
                th_tet10_eval_gp_T(Tpe, Tpg);
            }
            constexpr int MC = (MODE == 0) ? 24 : 6, CC = (MODE == 1) ? 1 : 4;
            for (int k = 0; k < MC; k++) Ml[k] = Mp[(size_t)M_STRIDE * (size_t)b + 4 * k + l];
            if constexpr (MODE == 2) for (int k = 0; k < 4; k++) Kl[k] = Kp[16 * (size_t)b + 4 * k + l];
            if constexpr (HAS_CAP) for (int k = 0; k < CC; k++) Cl[k] = Cp[(size_t)C_STRIDE * (size_t)b + 4 * k + l];
            if constexpr (HAS_S) for (int k = 0; k < 12; k++) Sl[k] = Sp[48 * (size_t)b + 4 * k + l];
            th_tet10_apply_vec<double, double, MODE, HAS_CAP, HAS_S, CLAMP_C, DIFF_CAP>(
                Ml, (MODE == 2) ? Kl : nullptr, HAS_CAP ? Cl : nullptr, HAS_S ? Sl : nullptr,
                cap_scale, Te, (HAS_CAP && DIFF_CAP) ? Tpg : nullptr, fe);
            for (int a = 0; a < 10; a++) {
                const int id = nd[4 * a + l];
                if constexpr (INTERIOR) yp[id] += fe[a];
                else if ((unsigned)(id - lo) < ulen) yp[id] += fe[a];
            }
        }
#endif
    }
}

template <int MODE, bool INTERIOR, bool HAS_CAP, bool HAS_S = false>
static inline void apply_pack8_tpl(const Pack8 &pk, float cap_scale,
                                   const float * __restrict__ xp,
                                   float * __restrict__ yp,
                                   int lo, int hi)
{
    const int nb = pk.nb;
    if (nb == 0) return;
    const int * __restrict__ ndp = pk.nd.data();
    const float * __restrict__ Mp = pk.M.data();
    const float * __restrict__ Kp = (MODE == 2) ? pk.K.data() : nullptr;
    const float * __restrict__ Cp = HAS_CAP ? pk.C.data() : nullptr;
    const float * __restrict__ Sp = HAS_S ? pk.S.data() : nullptr;
    const unsigned ulen = (unsigned)(hi - lo);
    constexpr int M_STRIDE = (MODE == 0) ? 192 : 48;
    constexpr int C_STRIDE = (MODE == 1) ? 8 : 32;

    for (int b = 0; b < nb; b++) {
        const int * __restrict__ nd = ndp + 80 * (size_t)b;
#if defined(FS_TH_HAVE_SIMD)
        fs_th_v8f Te[10], fe[10];
        th_gather10_v8f(xp, nd, Te);
        const fs_th_v8f *Mv = reinterpret_cast<const fs_th_v8f *>(Mp + (size_t)M_STRIDE * (size_t)b);
        const fs_th_v8f *Kv = (MODE == 2) ? reinterpret_cast<const fs_th_v8f *>(Kp + 32 * (size_t)b) : nullptr;
        const fs_th_v8f *Cv = HAS_CAP ? reinterpret_cast<const fs_th_v8f *>(Cp + (size_t)C_STRIDE * (size_t)b) : nullptr;
        const fs_th_v8f *Sv = HAS_S ? reinterpret_cast<const fs_th_v8f *>(Sp + 96 * (size_t)b) : nullptr;
        th_tet10_apply_vec<fs_th_v8f, float, MODE, HAS_CAP, HAS_S, false, false>(
            Mv, Kv, Cv, Sv, cap_scale, Te, nullptr, fe);
        th_scatter10_v8f<INTERIOR>(yp, nd, fe, lo, ulen);
#else
        for (int l = 0; l < 8; l++) {
            float Te[10], fe[10], Ml[(MODE == 0) ? 24 : 6], Kl[4], Cl[(MODE == 1) ? 1 : 4], Sl[12];
            for (int a = 0; a < 10; a++) Te[a] = xp[nd[8 * a + l]];
            constexpr int MC = (MODE == 0) ? 24 : 6, CC = (MODE == 1) ? 1 : 4;
            for (int k = 0; k < MC; k++) Ml[k] = Mp[(size_t)M_STRIDE * (size_t)b + 8 * k + l];
            if constexpr (MODE == 2) for (int k = 0; k < 4; k++) Kl[k] = Kp[32 * (size_t)b + 8 * k + l];
            if constexpr (HAS_CAP) for (int k = 0; k < CC; k++) Cl[k] = Cp[(size_t)C_STRIDE * (size_t)b + 8 * k + l];
            if constexpr (HAS_S) for (int k = 0; k < 12; k++) Sl[k] = Sp[96 * (size_t)b + 8 * k + l];
            th_tet10_apply_vec<float, float, MODE, HAS_CAP, HAS_S, false, false>(
                Ml, (MODE == 2) ? Kl : nullptr, HAS_CAP ? Cl : nullptr, HAS_S ? Sl : nullptr, cap_scale, Te, nullptr, fe);
            for (int a = 0; a < 10; a++) {
                const int id = nd[8 * a + l];
                if constexpr (INTERIOR) yp[id] += fe[a];
                else if ((unsigned)(id - lo) < ulen) yp[id] += fe[a];
            }
        }
#endif
    }
}

// ---------------------------------------------------------------- ThermalProblem (full solver engine)

struct ThermalProblem {
    const Model &m;
    int N = 0, E = 0;
    double N4[40] = {};
    double dN4[120] = {};
    double Ntri[18] = {};
    float Ntrif[18] = {};
    ThDiagTables diag_tbl;

    // Model-wide capabilities
    bool any_temp_cond = false;
    bool any_temp_cp = false;
    bool any_temp_gap = false;
    bool gen_dynamic = false;
    bool allow_f32 = true;
    bool allow_f32_ir = true;
    bool allow_sym_qn = true;
    bool mass_allow_ties = true;
    int fcg_m_trunc = 1;

    // Thread node-range partition for race-free matrix-free element apply
    int nt = 1;
    std::vector<int> nlo;
    std::vector<char> geom_aff;     // 1 iff affine geometry (constant jinv/wdet across 4 GPs)
    // Compact inverse Jacobians (free_geometry): 9 doubles per affine element, 36 per curved one, from ji_off[e]; they
    // replace Model::jinv, which holds four equal copies for an affine element. Empty: the model's array is read.
    NoInitVec<double> ji_pool;
    std::vector<int> ji_off; // in units of 9 doubles
    inline const double *ji_of(int e) const
    {
        return ji_off.empty() ? &m.jinv[36 * (size_t)e] : &ji_pool[9 * (size_t)ji_off[(size_t)e]];
    }
    inline int ji_step(int e) const { return (ji_off.empty() || !geom_aff[(size_t)e]) ? 9 : 0; } // Gauss point stride
    std::vector<char> elem_aff;     // 1 iff geom_aff && linear k && linear cp
    std::vector<char> elem_iso_aff; // 1 iff !elem_aff && geom_aff && isotropic k
    std::vector<MatFast> mat_fast;
    std::vector<Pack4> aff_in4, aff_bd4, iso_in4, iso_bd4, gen_in4, gen_bd4;
    std::vector<Pack8> aff_in8, aff_bd8, iso_in8, iso_bd8, gen_in8, gen_bd8;

    // Partitioned fixed DOFs & surfaces per thread slab [nlo[t], nlo[t+1])
    std::vector<int> fixed_nodes;
    std::vector<std::vector<int>> fixed_thr, film_thr, rad_thr, tie_thr, gap_thr;

    // Static packed per-element data (allocated only when needed)
    NoInitVec<double> C4_base; // 4 * E static capacitance w * rho * cp (allocated iff any_trans && !any_temp_cp)
    bool has_linear_M4 = false; // true iff !any_temp_cond (static conductance metrics stored in packs / computed on fly for coarse)
    bool has_linear_C4 = false;
    mutable std::vector<int> hfl_cnt; // reusable nodal averaging count buffer for compute_nodal_hfl_fast
    bool tangent_has_S = true;
    uint64_t tpp_epoch = 0;
    uint64_t cached_tpg_epoch = 0;
    const double *cached_tpg_ptr = nullptr;
    const double *last_Tp = nullptr;
    const double *last_Tpp = nullptr;

    void bump_tpp_epoch() { ++tpp_epoch; }

    // Static model-level interfaces
    std::vector<ThermalTie> ties;
    Vec tie_lam;
    Vec tie_lam_committed;
    std::vector<GapCurve> gap_curves;
    std::vector<ThermalGapPt> gaps;
    std::vector<int> pair_curve; // contact pair -> gap_curves, -1: no heat
    HeatLinksAt links_now;       // those gaps are made of, with ThermalSolveOpts::links
    std::vector<Vec> gap_area; // ThermalSolveOut::gap_area

    // Step-level caches (set in begin_step)
    int cur_step = -1;
    const Model::ThermalStepData *ts = nullptr;
    bool step_steady = true;
    bool step_linear = true;
    bool step_symmetric = true;
    bool step_has_film_amp = false;
    std::vector<PreBodyFlux> body_flux;
    std::vector<PreSurfFlux> surf_flux;
    std::vector<PreFilmFace> films;
    std::vector<PreRadFace> rads;
    // Constant external load cache (amp < 0 cflux/dflux/film sink) + dynamic subsets
    Vec f_ext_const;
    decltype(Model::ThermalStepData::cflux) dyn_cflux;
    std::vector<PreBodyFlux> dyn_body_flux;
    std::vector<PreSurfFlux> dyn_surf_flux;
    bool has_dyn_film_sink = false;
    bool has_dyn_rad_abs = false;
    bool has_dyn_rad_eps = false;

    // Current evaluation state
    double cur_t_step = 0.0;
    double cur_inv_dt = 0.0;
    int cached_tangent_step = -1;
    double cached_tangent_inv_dt = -1.0;
    std::vector<double> cur_film_h; // per PreFilmFace: h(t_step)
    std::vector<float> cur_film_hf; // per PreFilmFace: max(0, h) in float32
    Vec sym_diag;                   // symmetric SPD diagonal (fixed DOFs = mean_diag)
    Vec sym_diag_K;                 // conductance + surface + tie + gap diagonal (independent of 1/dt)
    Vec sym_diag_M;                 // unscaled capacitance diagonal (without 1/dt)
    double sym_msum_base = 0.0;     // unscaled mass diagonal sum
    bool sym_diag_has_M = false;
    Vec dinv;                       // 1 / sym_diag (0 on fixed DOFs)
    NoInitVec<float> dinvf;         // float32 1 / sym_diag (0 on fixed DOFs)
    double mean_diag = 1.0;

    // Coarse level & multilevel/direct solver (built lazily on first non-mass-skip precond build)
    bool coarse_built = false;
    ScalarCoarse coarse;
    ScalarCoarseSolver direct;
    std::vector<double> coarse_Kc;  // cached linear coarse K + film + tie + gap (when linear & const film h)
    std::vector<double> coarse_Mc;  // cached linear coarse M (without 1/dt)
    std::vector<double> coarse_Ac;  // assembled coarse A
    bool linear_coarse_cached = false;
    double cached_precond_inv_dt = -1.0;
    int cached_precond_step = -1;
    double cheb_lmax = 1.0;
    double cheb_lmin = 0.2;
    int cheb_lmax_step = -1;
    double cheb_lmax_inv_dt = -1.0;
    int cheb_deg = 2;
    double mass_diag_ratio = 0.0;
    double mass_thresh = 0.06;
    int mass_cheb_deg = 1;
    bool mass_skip_coarse = false;

    bool is_precond_linear_spd() const
    {
        return mass_skip_coarse || direct.is_linear_spd();
    }

    // Scratch vectors
    mutable Vec tmp_r, tmp_w, tmp_rc, tmp_ec, x_mask;
    mutable Vec lanc_q, lanc_qp, lanc_w, lanc_u, lanc_dsqrt;
    mutable NoInitVec<float> rf, zf_a, zf_b, wf_s, rcf, ecf;
    mutable NoInitVec<float> lanc_qf, lanc_qpf, lanc_wf, lanc_dsf;
    mutable NoInitVec<float> kxf, krf, kzf, kdf, kwf, kd1f, kad1f;
    mutable NoInitVec<float> fg_V, fg_Z;

    // The device of the symmetric solves; null: the CPU. The first of them opens it, which takes about a second: a run without one is spared that
    ThermalVersions ver;
    mutable std::unique_ptr<ThermalDev> dev;
    mutable bool dev_wanted = false;
    void want_device(bool asked); // asked: the GPU was asked for

    // Timing counters
    bool prof_en = false;
    double t_residual = 0.0;
    double t_tangent = 0.0;
    double t_precond = 0.0;
    double t_krylov = 0.0;
    mutable double t_pre_asm = 0.0, t_pre_fac = 0.0, t_pre_lmax = 0.0;
    mutable double t_pmg_fine = 0.0, t_pmg_vec = 0.0, t_pmg_xfer = 0.0, t_pmg_coarse = 0.0;
    mutable int n_pmg_calls = 0;
    int precond_builds = 0;
    int precond_refreshes = 0;
    int precond_rebuilds = 0;

    bool use_f32_pmg() const
    {
        return allow_f32 && mean_diag > 1e-18 && mean_diag < 1e18;
    }

    void partition_item(int idx, const int *nds, int k, std::vector<std::vector<int>> &dst) const
    {
        if (k <= 0) return;
        if (nt <= 1) { dst[0].push_back(idx); return; }
        int mn = nds[0], mx = nds[0];
        for (int a = 1; a < k; a++) {
            if (nds[a] < mn) mn = nds[a];
            if (nds[a] > mx) mx = nds[a];
        }
        int t0 = 0;
        while (t0 + 1 < nt && nlo[(size_t)t0 + 1] <= mn) t0++;
        int t1 = t0;
        while (t1 + 1 < nt && nlo[(size_t)t1 + 1] <= mx) t1++;
        if (t0 == t1) {
            dst[(size_t)t0].push_back(idx);
        } else {
            for (int t = t0; t <= t1; t++) {
                const int lo = nlo[(size_t)t], hi = nlo[(size_t)t + 1];
                for (int a = 0; a < k; a++) {
                    if (nds[a] >= lo && nds[a] < hi) { dst[(size_t)t].push_back(idx); break; }
                }
            }
        }
    }

    // mode: 0 = GEN, 1 = AFF, 2 = ISO_AFF
    void init_pack4(Pack4 &pk, const std::vector<int> &ids, int mode, int dummy_nd, bool alloc_S) const;

    void init_pack8(Pack8 &pk, const std::vector<int> &ids, int mode, int dummy_nd, bool alloc_S) const;

    void fill_aff_pack(Pack4 &p4, Pack8 &p8) const;

    void fill_iso_pack_static(Pack4 &p4, Pack8 &p8) const;

    void fill_gen_pack_static(Pack4 &p4, Pack8 &p8, bool fill_M, const double *Csrc) const;

    explicit ThermalProblem(const Model &model, bool free_geometry = false);

    void ensure_coarse_built()
    {
        if (coarse_built) return;
        ver.coarse++;
        coarse.build(m, ties, gaps, nt);
        direct.set_pattern(coarse.nc, coarse.cp, coarse.ci);
        coarse_Ac.assign(coarse.ci.size(), 0.0);
        coarse_built = true;
    }

    void build_thermal_ties();

    void build_thermal_gaps();

    void split_gaps(); // among the threads

    bool set_links(const HeatLinksAt &l); // true when the tangent changed

    void forget_tangent();

    void begin_step(int step_idx);

    void eval_T_bc(double t_step, Vec &T_bc_out) const
    {
        if ((int)T_bc_out.size() != N) T_bc_out.assign((size_t)N, 0.0);
        for (int i : fixed_nodes) {
            const int ai = ts->T_bc_amp[(size_t)i];
            T_bc_out[(size_t)i] = ts->T_bc[(size_t)i] * eval_amp(m, ai, t_step, ts->t0);
        }
    }

#if defined(FS_TH_HAVE_SIMD) && defined(__AVX__)
    static FS_TH_FORCE_INLINE fs_th_v4 th_v4_clamp(fs_th_v4 x, __m256d lo, __m256d hi)
    {
        __m256d v;
        std::memcpy(&v, &x, sizeof(v));
        v = _mm256_min_pd(_mm256_max_pd(v, lo), hi);
        fs_th_v4 r;
        std::memcpy(&r, &v, sizeof(r));
        return r;
    }

    // Broadcast PWL table (up to 3 points, strictly increasing) for an isotropic k(T) or cp(T): value(T) =
    // y0 + (clamp(T, t0, t1) - t0) * s0 [+ (clamp(T, t1, t2) - t1) * s1]; constant when NSEG == 0.
    template <int NSEG>
    struct ThPwlV4 {
        fs_th_v4 y0, t0v, t1v, s0, s1;
        __m256d t0, t1, t2;
        void load(double c0, const double *T, const double *Y, const double *S)
        {
            if constexpr (NSEG == 0) {
                y0 = fs_th_v4{c0, c0, c0, c0};
            } else {
                y0 = fs_th_v4{Y[0], Y[0], Y[0], Y[0]};
                s0 = fs_th_v4{S[0], S[0], S[0], S[0]};
                t0v = fs_th_v4{T[0], T[0], T[0], T[0]};
                t1v = fs_th_v4{T[1], T[1], T[1], T[1]};
                t0 = _mm256_set1_pd(T[0]);
                t1 = _mm256_set1_pd(T[1]);
                if constexpr (NSEG == 2) {
                    s1 = fs_th_v4{S[1], S[1], S[1], S[1]};
                    t2 = _mm256_set1_pd(T[2]);
                }
            }
        }
        FS_TH_FORCE_INLINE fs_th_v4 eval(fs_th_v4 T) const
        {
            if constexpr (NSEG == 0) {
                return y0;
            } else if constexpr (NSEG == 1) {
                return y0 + (th_v4_clamp(T, t0, t1) - t0v) * s0;
            } else {
                return (y0 + (th_v4_clamp(T, t0, t1) - t0v) * s0) + (th_v4_clamp(T, t1, t2) - t1v) * s1;
            }
        }
    };

    template <bool INTERIOR, bool HAS_CAP, bool COMPUTE_TPG, int KM, int CM>
    void eval_res_iso4_fast(Pack4 &pk, double inv_dt,
                            const double * __restrict__ Tp,
                            const double * __restrict__ Tpp,
                            double * __restrict__ fi, int lo, int hi,
                            const MatFast * __restrict__ umf) const;

    template <bool INTERIOR, bool HAS_CAP, bool COMPUTE_TPG, int KM>
    void eval_res_iso4_fast_cm(int cm, Pack4 &pk, double inv_dt, const double *Tp, const double *Tpp,
                               double *fi, int lo, int hi, const MatFast *umf) const;
#endif

    template <bool INTERIOR, bool HAS_CAP, bool COMPUTE_TPG>
    void eval_res_iso4_slow(Pack4 &pk, double inv_dt,
                            const double * __restrict__ Tp,
                            const double * __restrict__ Tpp,
                            double * __restrict__ fi, int lo, int hi) const;

    template <bool INTERIOR, bool HAS_CAP, bool COMPUTE_TPG>
    void eval_res_iso4_tpl(Pack4 &pk, double inv_dt,
                           const double * __restrict__ Tp,
                           const double * __restrict__ Tpp,
                           double * __restrict__ fi, int lo, int hi) const;

    template <bool INTERIOR, bool HAS_CAP>
    void accum_diag_aff4_tpl(const Pack4 &pk, double * __restrict__ dpK, double * __restrict__ dpM, int lo, int hi,
                             double *mass_diag_out = nullptr) const;

#if defined(FS_TH_HAVE_SIMD) && defined(__AVX__)
    template <bool INTERIOR, bool TEMP_COND, bool HAS_CAP, bool NEED_S, bool COMPUTE_TPG>
    void update_iso_tan_diag_fast(Pack4 &p4, Pack8 &p8,
                                  const double * __restrict__ Tp,
                                  const double * __restrict__ Tpp,
                                  double * __restrict__ dpK, double * __restrict__ dpM, int lo, int hi,
                                  double *mass_diag_out,
                                  const MatFast * __restrict__ umf, int km, int cm) const;
#endif

    template <bool INTERIOR, bool TEMP_COND, bool HAS_CAP, bool NEED_S, bool COMPUTE_TPG>
    void update_iso_tan_diag_slow(Pack4 &p4, Pack8 &p8,
                                  const double * __restrict__ Tp,
                                  const double * __restrict__ Tpp,
                                  double * __restrict__ dpK, double * __restrict__ dpM, int lo, int hi,
                                  double *mass_diag_out) const;

    template <bool INTERIOR, bool TEMP_COND, bool HAS_CAP, bool NEED_S, bool COMPUTE_TPG>
    void update_iso_tan_diag_tpl(Pack4 &p4, Pack8 &p8,
                                 const double * __restrict__ Tp,
                                 const double * __restrict__ Tpp,
                                 double * __restrict__ dpK, double * __restrict__ dpM, int lo, int hi,
                                 double *mass_diag_out = nullptr) const;

    template <bool INTERIOR>
    void update_gen_tan_diag_tpl(Pack4 &p4, Pack8 &p8, bool has_cap,
                                 const double * __restrict__ Tp,
                                 const double * __restrict__ Tpp,
                                 double * __restrict__ dpK, double * __restrict__ dpM, int lo, int hi,
                                 double *mass_diag_out = nullptr) const;

    void eval_residual(const Vec &T, const Vec &T_prev_eff, double t_step, double dt,
                       Vec &f_int, Vec &f_ext, Vec &res, double &f_ref_out, double *res_norm_out = nullptr);

    void finalize_diag_from_KM(bool has_cap);

    void refresh_dt_diag(const Vec &T, const Vec &T_prev_eff, double t_step, double dt);

    void update_tangent(const Vec &T, const Vec &T_prev_eff, double t_step, double dt, bool need_S = true);

    void apply_tangent_impl(const Vec &x, Vec &y, bool symmetric_only) const;

    // Apply symmetric SPD (NONSYM=false) or full nonsymmetric tangent (NONSYM=true) on thread slab [nlo[tid], nlo[tid+1]) in float32 (caller guarantees xp[fixed] == 0.0f).
    template <bool NONSYM>
    inline void apply_f32_slab(int tid, const float * __restrict__ xp, float * __restrict__ yp) const
    {
        const int lo = nlo[(size_t)tid], hi = nlo[(size_t)tid + 1];
        const unsigned ulen = (unsigned)(hi - lo);
        std::memset(yp + lo, 0, (size_t)(hi - lo) * sizeof(float));

        if (cur_inv_dt > 0.0) {
            const float cs = (float)cur_inv_dt;
            apply_pack8_tpl<1, true,  true, false>(aff_in8[(size_t)tid], cs, xp, yp, lo, hi);
            apply_pack8_tpl<1, false, true, false>(aff_bd8[(size_t)tid], cs, xp, yp, lo, hi);
            if (NONSYM && any_temp_cond) {
                apply_pack8_tpl<2, true,  true, NONSYM>(iso_in8[(size_t)tid], cs, xp, yp, lo, hi);
                apply_pack8_tpl<2, false, true, NONSYM>(iso_bd8[(size_t)tid], cs, xp, yp, lo, hi);
                apply_pack8_tpl<0, true,  true, NONSYM>(gen_in8[(size_t)tid], cs, xp, yp, lo, hi);
                apply_pack8_tpl<0, false, true, NONSYM>(gen_bd8[(size_t)tid], cs, xp, yp, lo, hi);
            } else {
                apply_pack8_tpl<2, true,  true, false>(iso_in8[(size_t)tid], cs, xp, yp, lo, hi);
                apply_pack8_tpl<2, false, true, false>(iso_bd8[(size_t)tid], cs, xp, yp, lo, hi);
                apply_pack8_tpl<0, true,  true, false>(gen_in8[(size_t)tid], cs, xp, yp, lo, hi);
                apply_pack8_tpl<0, false, true, false>(gen_bd8[(size_t)tid], cs, xp, yp, lo, hi);
            }
        } else {
            apply_pack8_tpl<1, true,  false, false>(aff_in8[(size_t)tid], 0.0f, xp, yp, lo, hi);
            apply_pack8_tpl<1, false, false, false>(aff_bd8[(size_t)tid], 0.0f, xp, yp, lo, hi);
            if (NONSYM && any_temp_cond) {
                apply_pack8_tpl<2, true,  false, NONSYM>(iso_in8[(size_t)tid], 0.0f, xp, yp, lo, hi);
                apply_pack8_tpl<2, false, false, NONSYM>(iso_bd8[(size_t)tid], 0.0f, xp, yp, lo, hi);
                apply_pack8_tpl<0, true,  false, NONSYM>(gen_in8[(size_t)tid], 0.0f, xp, yp, lo, hi);
                apply_pack8_tpl<0, false, false, NONSYM>(gen_bd8[(size_t)tid], 0.0f, xp, yp, lo, hi);
            } else {
                apply_pack8_tpl<2, true,  false, false>(iso_in8[(size_t)tid], 0.0f, xp, yp, lo, hi);
                apply_pack8_tpl<2, false, false, false>(iso_bd8[(size_t)tid], 0.0f, xp, yp, lo, hi);
                apply_pack8_tpl<0, true,  false, false>(gen_in8[(size_t)tid], 0.0f, xp, yp, lo, hi);
                apply_pack8_tpl<0, false, false, false>(gen_bd8[(size_t)tid], 0.0f, xp, yp, lo, hi);
            }
        }

        // Partitioned *FILM (float32)
        for (int idx : film_thr[(size_t)tid]) {
            const float h = cur_film_hf[(size_t)idx];
            if (h == 0.0f) continue;
            const auto &pf = films[(size_t)idx];
            float xf[6];
            for (int a = 0; a < 6; a++) xf[a] = xp[pf.nd[a]];
            for (int a = 0; a < 6; a++) {
                const int nd = pf.nd[a];
                if ((unsigned)(nd - lo) >= ulen) continue;
                float s = 0.0f;
                for (int b = 0; b < 6; b++) s += pf.M6f[6 * a + b] * xf[b];
                yp[nd] += h * s;
            }
        }

        // Partitioned *RADIATE (float32)
        for (int idx : rad_thr[(size_t)tid]) {
            const auto &pr = rads[(size_t)idx];
            float xf[6];
            for (int a = 0; a < 6; a++) xf[a] = xp[pr.nd[a]];
            for (int p = 0; p < 3; p++) {
                const float ht = pr.ht3f[p];
                if (ht == 0.0f) continue;
                const float *Np = Ntrif + 6 * p;
                float xgp = 0.0f;
                for (int a = 0; a < 6; a++) xgp += Np[a] * xf[a];
                const float q = ht * xgp;
                for (int a = 0; a < 6; a++) if ((unsigned)(pr.nd[a] - lo) < ulen) yp[pr.nd[a]] += q * Np[a];
            }
        }

        // Partitioned *TIE (float32)
        for (int idx : tie_thr[(size_t)tid]) {
            const auto &tt = ties[(size_t)idx];
            float xm_v = 0.0f;
            for (int a = 0; a < 6; a++) if (tt.wf[a] != 0.0f) xm_v += tt.wf[a] * xp[tt.master[a]];
            const float df = tt.kappaf * (xp[tt.slave] - xm_v);
            if ((unsigned)(tt.slave - lo) < ulen) yp[tt.slave] += df;
            for (int a = 0; a < 6; a++) {
                if (tt.wf[a] != 0.0f && (unsigned)(tt.master[a] - lo) < ulen) yp[tt.master[a]] -= tt.wf[a] * df;
            }
        }

        // Partitioned *GAP CONDUCTANCE (float32)
        for (int idx : gap_thr[(size_t)tid]) {
            const auto &gp = gaps[(size_t)idx];
            const float wh = gp.whf;
            const float whd = NONSYM ? gp.w_half_hp_dTf : 0.0f;
            if (wh == 0.0f && whd == 0.0f) continue;
            float xs = 0.0f, xm_v = 0.0f;
            for (int a = 0; a < gp.ns; a++) xs += gp.Nsf[a] * xp[gp.s_nd[a]];
            for (int b = 0; b < 6; b++) xm_v += gp.Nmf[b] * xp[gp.m_nd[b]];
            float dq = wh * (xs - xm_v);
            if constexpr (NONSYM) {
                if (whd != 0.0f) dq += whd * (xs + xm_v);
            }
            for (int a = 0; a < gp.ns; a++) if ((unsigned)(gp.s_nd[a] - lo) < ulen) yp[gp.s_nd[a]] += dq * gp.Nsf[a];
            for (int b = 0; b < 6; b++) if ((unsigned)(gp.m_nd[b] - lo) < ulen) yp[gp.m_nd[b]] -= dq * gp.Nmf[b];
        }
    }

    inline void apply_sym_f32_slab(int tid, const float * __restrict__ xp, float * __restrict__ yp) const
    {
        apply_f32_slab<false>(tid, xp, yp);
    }

    void build_or_refresh_precond(bool force_rebuild = false, bool force_lmax = false);

    void estimate_cheb_lmax();

    void apply_pmg_f32(const float * __restrict__ rfp, float * __restrict__ z_out) const;

    // fn(tid) on every one of the nt slabs, in the running team when it is large enough
    template <class Fn> void run_slabs(Fn &fn) const
    {
        if (nt > 1) {
            if (fsspin::threads() >= nt) fsspin::pfor(nt, fn);
            else {
#pragma omp parallel num_threads(nt)
                fn(omp_get_thread_num());
            }
        } else {
            fn(0);
        }
    }

    bool ir_start(KrylovResult &kr, double r2_init, double b2_init, double r_max, double tol, double ref_norm,
                  const double *bp, double *xp, double *rop, double &rn, double &bn) const;

    KrylovResult solve_sym_f32_ir(const Vec &rhs, Vec &x, double tol, double ref_norm, int maxiter,
                                  bool sym_only_A, KrylovWorkspace *kws, bool skip_outer_check = false) const;

    KrylovResult solve_fgmres_f32_ir(const Vec &rhs, Vec &x, double tol, double ref_norm,
                                     int maxiter, int restart, KrylovWorkspace *kws,
                                     bool skip_outer_check = false) const;

    void apply_pmg(const Vec &r, Vec &z) const;

    double max_tie_gap(const Vec &T) const
    {
        double mg = 0.0;
        for (const auto &tt : ties) {
            if (!tt.active) continue;
            double Tm = 0.0;
            for (int a = 0; a < 6; a++) if (tt.w[a] != 0.0) Tm += tt.w[a] * T[(size_t)tt.master[a]];
            mg = std::max(mg, std::fabs(T[(size_t)tt.slave] - Tm));
        }
        return mg;
    }

    void augment_ties(const Vec &T)
    {
        for (size_t i = 0; i < ties.size(); i++) {
            const auto &tt = ties[i];
            if (!tt.active) continue;
            double Tm = 0.0;
            for (int a = 0; a < 6; a++) if (tt.w[a] != 0.0) Tm += tt.w[a] * T[(size_t)tt.master[a]];
            tie_lam[i] += tt.kappa * (T[(size_t)tt.slave] - Tm);
        }
    }

    void compute_nodal_hfl_fast(const Vec &T_nodes, Vec &hfl_nodes) const;
};

struct ThermalTangentOp : LinOp {
    const ThermalProblem &p;
    bool sym_only = false;
    ThermalTangentOp(const ThermalProblem &prob, bool sym = false) : p(prob), sym_only(sym) {}
    int size() const override { return p.N; }
    void apply(const Vec &x, Vec &y) const override { p.apply_tangent_impl(x, y, sym_only); }
};

struct ThermalPmgOp : LinOp {
    const ThermalProblem &p;
    explicit ThermalPmgOp(const ThermalProblem &prob) : p(prob) {}
    int size() const override { return p.N; }
    void apply(const Vec &r, Vec &z) const override { p.apply_pmg(r, z); }
};

// The factor of the symmetric tangent, for meshes where the hierarchy stands still (nearly flat elements at a bond). It is
// a preconditioner, so it may be older than the tangent.
struct ThermalFactor : LinOp {
    static constexpr double max_bytes = 3e9;
    SpChol<double> L;
    mutable SpChol<double>::Work w;
    int n = 0;
    bool refused = false; // too large, or not positive definite
    bool on() const { return n > 0; }
    bool make(const ThermalProblem &p);
    int size() const override { return n; }
    void apply(const Vec &r, Vec &z) const override;
};

} // namespace thermal_parts
} // namespace fs
