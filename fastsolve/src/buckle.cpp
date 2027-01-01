// Matrix-free Linear Buckling (*BUCKLE) solver implementation.
#include "buckle.hpp"
#include "buckle_dev.hpp"
#include "buckle_kernel.h"
#include "elem_lanes.hpp"
#include "free_edges.hpp"
#include "gpu_size.hpp"
#include "loose.hpp"
#include "nl_surface.hpp"
#include "nodemat.hpp"
#include "spchol.hpp"
#include "spin.hpp"
#ifdef FS_HAS_NONLINEAR
#include "nonlinear.hpp"
#include "nl_solid.hpp"
#include "krylov.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <tuple>
#include <omp.h>

#include <Eigen/Dense>
#include <Eigen/SparseCholesky>

namespace fs {
std::unique_ptr<BuckleDev> (*buckle_dev_maker)(const BuckleDevIn &in) = nullptr;
std::unique_ptr<Pmg> (*buckle_dev_pmg)(const MfOp &A, bool singular, double tol) = nullptr;
bool (*buckle_dev_cg)(const MfOp &A, const Pmg &M, const Vec &b, Vec &x, double tol, int maxiter, bool verbose, CgResult &res) = nullptr;

namespace {

inline double now_sec()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline double env_num(const char *name, double dflt)
{
    const char *s = std::getenv(name);
    return (s && *s) ? std::atof(s) : dflt;
}

struct SpinScope {
    int prev = 0;
    bool active = false;
    explicit SpinScope(bool enable) : prev(omp_get_max_threads()), active(enable && fsspin::threads() > 1)
    {
        if (active) omp_set_num_threads(1);
    }
    ~SpinScope()
    {
        if (active) omp_set_num_threads(prev);
    }
};

inline void prep_vec(Vec &v, int n)
{
    v.assign((size_t)n + 1, 0.0);
    v.resize((size_t)n);
}

inline void ensure_pad(Vec &v, int n)
{
    if (v.capacity() <= (size_t)n || v.size() != (size_t)n) {
        v.resize((size_t)n + 1, 0.0);
        v[(size_t)n] = 0.0;
        v.resize((size_t)n);
    }
}

#if defined(__AVX2__)
inline __m256d fs_fmadd(__m256d a, __m256d b, __m256d c)
{
#if defined(__FMA__)
    return _mm256_fmadd_pd(a, b, c);
#else
    return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
}

inline __m256d fs_fnmadd(__m256d a, __m256d b, __m256d c)
{
#if defined(__FMA__)
    return _mm256_fnmadd_pd(a, b, c);
#else
    return _mm256_sub_pd(c, _mm256_mul_pd(a, b));
#endif
}

inline double fs_hsum256(__m256d v)
{
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s = _mm_add_pd(lo, hi);
    const __m128d shuf = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}
#endif

template <class F> inline void bk_vfor(std::ptrdiff_t n, F &&f)
{
    if (fsspin::threads() > 1 && n >= 4096) {
        auto g = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) f(i); };
        fsspin::prange(n, g);
        return;
    }
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++) f(i);
}

// ---------------------------------------------------------------- equation & rigid-mode helpers
#ifdef FS_HAS_NONLINEAR
// The displacement of every tied node minus that of its master face, one row per tied direction, on the free q dofs.
void add_tie_rows(const Model &m, const std::vector<char> &fixed, Rows &C)
{
    std::vector<std::pair<int, double>> row;
    auto add_q = [&](int q, const double g[3]) { // g . (displacement or rotation of q-node q)
        for (int d = 0; d < 3; d++) {
            const double *ax = m.has_transform ? &m.node_Q[9 * (size_t)q + 3 * (size_t)d] : nullptr;
            const double c = ax ? ax[0] * g[0] + ax[1] * g[1] + ax[2] * g[2] : g[d];
            if (c != 0.0 && !fixed[3 * (size_t)q + (size_t)d]) row.push_back({3 * q + d, c});
        }
    };
    auto add_node = [&](int k, int dir, double c) {
        double g[3] = {0.0, 0.0, 0.0};
        g[dir] = c;
        if (m.qn[k] >= 0) { add_q(m.qn[k], g); return; }
        const Model::Slave &s = m.slaves[(size_t)m.slave_of[k]];
        const double t[3] = {s.r[1] * g[2] - s.r[2] * g[1], s.r[2] * g[0] - s.r[0] * g[2], s.r[0] * g[1] - s.r[1] * g[0]};
        add_q(s.ref_q, g);
        add_q(s.rot_q, t);
    };
    for (const auto &tp : m.ties) {
        const uint8_t dirs = tie_directions(m, tp, fixed);
        for (int d = 0; d < 3; d++) {
            if (!(dirs >> d & 1)) continue;
            row.clear();
            add_node(tp.slave, d, 1.0);
            for (int a = 0; a < 6; a++) if (tp.w[a] != 0.0) add_node(tp.master[a], d, -tp.w[a]);
            C.push_back(row);
        }
    }
}
#endif

void rigid_bt_team(const Model &m, const double *v, double out6[6])
{
    const int np = m.nq_nodes;
    auto range_sum = [&](std::ptrdiff_t lo, std::ptrdiff_t hi, double s[6]) {
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
        for (std::ptrdiff_t p = lo; p < hi; p++) rigid_bt_node(m, v, p, s0, s1, s2, s3, s4, s5);
        s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3; s[4] = s4; s[5] = s5;
    };
    if (fsspin::threads() > 1 && np >= 2048) {
        struct alignas(64) Red6 { double v[6]; };
        Red6 acc[64];
        const int T = fsspin::threads();
        auto fn = [&](int t) {
            const std::ptrdiff_t lo = (std::ptrdiff_t)np * t / T;
            const std::ptrdiff_t hi = (std::ptrdiff_t)np * (t + 1) / T;
            range_sum(lo, hi, acc[t].v);
        };
        fsspin::pfor(T, fn);
        for (int c = 0; c < 6; c++) {
            double s = 0.0;
            for (int t = 0; t < T; t++) s += acc[t].v[c];
            out6[c] = s;
        }
        return;
    }
    rigid_bt(m, v, out6);
}

void rigid_sub_by(const Model &m, const double y[6], double *q)
{
    const int np = m.nq_nodes;
    const double y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3], y4 = y[4], y5 = y[5];
    auto work = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t p = lo; p < hi; p++) {
            const size_t d = 3 * (size_t)p;
            if (m.is_rot[(size_t)p]) {
                if (!m.fixed[d])     q[d]     -= y3;
                if (!m.fixed[d + 1]) q[d + 1] -= y4;
                if (!m.fixed[d + 2]) q[d + 2] -= y5;
            } else {
                const double *x = &m.X[3 * (size_t)m.keep[(size_t)p]];
                if (!m.fixed[d])     q[d]     -= y0 + y4 * x[2] - y5 * x[1];
                if (!m.fixed[d + 1]) q[d + 1] -= y1 + y5 * x[0] - y3 * x[2];
                if (!m.fixed[d + 2]) q[d + 2] -= y2 + y3 * x[1] - y4 * x[0];
            }
        }
    };
    if (fsspin::threads() > 1 && np >= 2048) {
        fsspin::prange(np, work);
        return;
    }
#pragma omp parallel for schedule(static) if (np > FS_PAR_MIN / 3)
    for (int p = 0; p < np; p++) work(p, p + 1);
}

// Unified constraint projector for LOBPCG (handles plain, orthogonal projected *EQUATION, and rigid-mode oblique Pi).
struct ConstraintProj {
    enum Mode { Plain = 0, Ortho = 1, Rigid = 2 } mode = Plain;
    const Model *m = nullptr;
    Rows C;
    Eigen::MatrixXd Linv; // (C C^T)^{-1} for Ortho, or (C B)^{-1} for Rigid
    std::shared_ptr<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>> ldlt; // Ortho with many rows: factor of C C^T
    std::vector<char> fixed;
    std::vector<int> fix_dofs;

    void build_fix_dofs()
    {
        fix_dofs.clear();
        for (int i = 0; i < (int)fixed.size(); i++)
            if (fixed[(size_t)i]) fix_dofs.push_back(i);
    }

    void init_plain(const std::vector<char> &fix)
    {
        mode = Plain;
        fixed = fix;
        build_fix_dofs();
    }

    bool init_ortho(const Rows &C_, int n, const std::vector<char> &fix)
    {
        fixed = fix;
        build_fix_dofs();
        C = C_;
        const Eigen::Index mr = (Eigen::Index)C.size();
        if (mr == 0) { mode = Plain; return true; }
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(mr, mr);
        Vec row((size_t)n, 0.0);
        for (Eigen::Index i = 0; i < mr; i++) {
            for (const auto &t : C[(size_t)i]) if (!fixed[t.first]) row[t.first] = t.second;
            for (Eigen::Index j = 0; j < mr; j++) {
                double s = 0.0;
                for (const auto &t : C[(size_t)j]) if (!fixed[t.first]) s += t.second * row[t.first];
                G(i, j) = s;
            }
            for (const auto &t : C[(size_t)i]) row[t.first] = 0.0;
        }
        Eigen::FullPivLU<Eigen::MatrixXd> lu(G);
        if (!lu.isInvertible()) return false;
        Linv = lu.inverse();
        mode = Ortho;
        return true;
    }

    // Ortho for the many short rows of a *TIE (no term on a fixed dof). The 1e-12 lets rows depend on each other.
    void init_sparse(Rows &&rows, int n, const std::vector<char> &fix)
    {
        fixed = fix;
        build_fix_dofs();
        C = std::move(rows);
        std::vector<Eigen::Triplet<double>> t;
        for (size_t i = 0; i < C.size(); i++) for (const auto &e : C[i]) t.push_back({(int)i, e.first, e.second});
        Eigen::SparseMatrix<double> S((Eigen::Index)C.size(), n);
        S.setFromTriplets(t.begin(), t.end());
        Eigen::SparseMatrix<double> G = S * S.transpose();
        for (Eigen::Index i = 0; i < G.rows(); i++) G.coeffRef(i, i) += 1e-12 * G.coeff(i, i) + 1e-300;
        ldlt = std::make_shared<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>>(G);
        if (ldlt->info() != Eigen::Success) fail("the equations of *TIE cannot be solved: tie each face only once");
        mode = Ortho;
    }

    void solve_rows(Eigen::VectorXd &y) const { y = ldlt ? Eigen::VectorXd(ldlt->solve(y)) : Eigen::VectorXd(Linv * y); }

    bool init_rigid(const Model &mod, const Rows &C_, const std::vector<char> &fix)
    {
        m = &mod;
        C = C_;
        fixed = fix;
        build_fix_dofs();
        if (C.size() != 6) return false;
        Eigen::MatrixXd CB = rigid_cb(mod, C);
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(CB);
        const auto &sv = svd.singularValues();
        if (!(sv(5) > 0.0 && sv(0) / sv(5) < 1e12)) return false;
        Linv = CB.inverse();
        mode = Rigid;
        return true;
    }

    void mask_fixed(Vec &x) const { mask_fixed(x.data()); }
    void mask_fixed(double *x) const { for (int i : fix_dofs) x[i] = 0.0; }

    // Primal projector onto feasible space ker(C) with fixed DOFs zeroed: P_C x (Ortho) or Pi x = x - B G C x (Rigid).
    void project_primal(Vec &x) const { project_primal(x.data()); }
    void project_primal(double *x) const
    {
        mask_fixed(x);
        if (mode == Plain) return;
        Eigen::VectorXd y;
        rows_apply(C, x, y);
        solve_rows(y);
        if (mode == Ortho) {
            rows_add_t(C, y, -1.0, x);
            mask_fixed(x);
        } else {
            rigid_sub_by(*m, y.data(), x);
            mask_fixed(x);
        }
    }

    // Dual projector for residuals: P_C r (Ortho) or Pi^T r = r - C^T G^T B^T r (Rigid).
    void project_dual(Vec &r) const { project_dual(r.data()); }
    void project_dual(double *r) const
    {
        mask_fixed(r);
        if (mode == Plain) return;
        if (mode == Ortho) {
            Eigen::VectorXd y;
            rows_apply(C, r, y);
            solve_rows(y);
            rows_add_t(C, y, -1.0, r);
            mask_fixed(r);
        } else {
            double bt6[6];
            rigid_bt_team(*m, r, bt6);
            Eigen::VectorXd bt(6);
            for (int c = 0; c < 6; c++) bt[c] = bt6[c];
            Eigen::VectorXd y = Linv.transpose() * bt;
            rows_add_t(C, y, -1.0, r);
            mask_fixed(r);
        }
    }
};

// ---------------------------------------------------------------- KgOp AVX2 block-batched runner
#ifdef FS_HAVE_BATCH4
// The three components at 4 nodes (n[l]: first dof of a node). Reads one value behind the last dof.
static inline void gather_nodes_b4(const double *u, const int *n, fs_v4 &x, fs_v4 &y, fs_v4 &z)
{
    const fs_v4 r0 = *(const fs_v4 *)(u + n[0]), r1 = *(const fs_v4 *)(u + n[1]), r2 = *(const fs_v4 *)(u + n[2]), r3 = *(const fs_v4 *)(u + n[3]);
    const fs_v4 t0 = FS_PICK4(r0, r1, 0, 4, 2, 6), t1 = FS_PICK4(r0, r1, 1, 5, 3, 7);
    const fs_v4 t2 = FS_PICK4(r2, r3, 0, 4, 2, 6), t3 = FS_PICK4(r2, r3, 1, 5, 3, 7);
    x = FS_PICK4(t0, t2, 0, 1, 4, 5);
    y = FS_PICK4(t1, t3, 0, 1, 4, 5);
    z = FS_PICK4(t0, t2, 2, 3, 6, 7);
}

// Adds x, y, z at the first `lanes` of 4 nodes; BD: only at nodes with their dofs in [lo3, hi3).
template <bool BD>
static inline void add_nodes_b4(double *f, const int *n, int lanes, int lo3, int hi3, fs_v4 x, fs_v4 y, fs_v4 z)
{
    const __m256d a = _mm256_unpacklo_pd((__m256d)x, (__m256d)y), b = _mm256_unpackhi_pd((__m256d)x, (__m256d)y); // xy of nodes 0, 2 and 1, 3
    const __m128d xy[4] = {_mm256_castpd256_pd128(a), _mm256_castpd256_pd128(b), _mm256_extractf128_pd(a, 1), _mm256_extractf128_pd(b, 1)};
    for (int l = 0; l < lanes; l++) {
        const int p = n[l];
        if constexpr (BD) { if (p < lo3 || p >= hi3) continue; }
        _mm_storeu_pd(f + p, _mm_add_pd(_mm_loadu_pd(f + p), xy[l]));
        f[p + 2] += z[l];
    }
}

template <bool BD>
static void run_kg_cat_block_t(const KgOp::KgCat &c, int lo3, int hi3, int nv, const double *const *ud, double *const *fd)
{
    fs_v4 ux[10], uy[10], uz[10], fx[10], fy[10], fz[10];
    for (int b = 0; b < c.nb; b++) {
        const int *cn = &c.cn[40 * (size_t)b];
        const fs_v4 *M24 = (const fs_v4 *)&c.M[96 * (size_t)b];
        const int lanes = std::min(4, c.n - 4 * b);
        for (int v = 0; v < nv; v++) {
            for (int a = 0; a < 10; a++) gather_nodes_b4(ud[v], cn + 4 * a, ux[a], uy[a], uz[a]);
            fs_tet10_kg_scalar_b4(M24, ux, fx);
            fs_tet10_kg_scalar_b4(M24, uy, fy);
            fs_tet10_kg_scalar_b4(M24, uz, fz);
            for (int a = 0; a < 10; a++) add_nodes_b4<BD>(fd[v], cn + 4 * a, lanes, lo3, hi3, fx[a], fy[a], fz[a]);
        }
    }
}

// K u and K_G u of 4 elements from one set of gradients. u, k, g: 10 nodes of each component. Geometry: J^-1 (9), then the weight
// times lambda and times mu, once for straight elements (AFF), else at every Gauss point (36, 4, 4).
template <bool AFF>
static inline void k_kg_element_b4(const fs_v4 *M24, const fs_v4 *geo, const fs_v4 (*u)[10], fs_v4 (*k)[10], fs_v4 (*g)[10])
{
    fs_v4 r[3][12], pk[3][12], pg[3][12]; // gradients in reference coordinates and what the stresses make of them
    for (int i = 0; i < 3; i++) fs_tet10_ref_grad_b4(u[i], r[i]);
    for (int q = 0; q < 4; q++) {
        const fs_v4 *ji = geo + (AFF ? 0 : 9 * q), *M = M24 + 6 * q;
        const fs_v4 wl = geo[AFF ? 9 : 36 + q], wm = geo[AFF ? 10 : 40 + q];
        fs_v4 H[3][3];
#pragma GCC unroll 3
        for (int i = 0; i < 3; i++) {
            const fs_v4 a = r[i][3 * q], b = r[i][3 * q + 1], c = r[i][3 * q + 2];
#pragma GCC unroll 3
            for (int j = 0; j < 3; j++) H[i][j] = a * ji[j] + b * ji[3 + j] + c * ji[6 + j];
            pg[i][3 * q]     = M[0] * a + M[3] * b + M[5] * c;
            pg[i][3 * q + 1] = M[3] * a + M[1] * b + M[4] * c;
            pg[i][3 * q + 2] = M[5] * a + M[4] * b + M[2] * c;
        }
        const fs_v4 tr = wl * (H[0][0] + H[1][1] + H[2][2]), m2 = wm + wm;
        const fs_v4 s01 = wm * (H[0][1] + H[1][0]), s02 = wm * (H[0][2] + H[2][0]), s12 = wm * (H[1][2] + H[2][1]);
        const fs_v4 S[3][3] = {{tr + m2 * H[0][0], s01, s02}, {s01, tr + m2 * H[1][1], s12}, {s02, s12, tr + m2 * H[2][2]}};
#pragma GCC unroll 3
        for (int i = 0; i < 3; i++)
#pragma GCC unroll 3
            for (int d = 0; d < 3; d++) pk[i][3 * q + d] = S[i][0] * ji[3 * d] + S[i][1] * ji[3 * d + 1] + S[i][2] * ji[3 * d + 2];
    }
    for (int i = 0; i < 3; i++) { fs_tet10_ref_grad_t_b4(pk[i], k[i]); fs_tet10_ref_grad_t_b4(pg[i], g[i]); }
}

template <bool BD>
static void run_k_kg_cat_block_t(const KgOp::KgCat &c, int lo3, int hi3, int nv, const double *const *ud, double *const *kd, double *const *gd)
{
    fs_v4 u[3][10], k[3][10], g[3][10];
    const fs_v4 *geo = (const fs_v4 *)c.geo.data();
    for (int b = 0; b < c.nb; b++) {
        const int *cn = &c.cn[40 * (size_t)b];
        const fs_v4 *M24 = (const fs_v4 *)&c.M[96 * (size_t)b];
        const int lanes = std::min(4, c.n - 4 * b);
        const bool straight = b < c.nb_straight;
        for (int v = 0; v < nv; v++) {
            for (int a = 0; a < 10; a++) gather_nodes_b4(ud[v], cn + 4 * a, u[0][a], u[1][a], u[2][a]);
            if (straight) k_kg_element_b4<true>(M24, geo, u, k, g);
            else k_kg_element_b4<false>(M24, geo, u, k, g);
            for (int a = 0; a < 10; a++) {
                add_nodes_b4<BD>(kd[v], cn + 4 * a, lanes, lo3, hi3, k[0][a], k[1][a], k[2][a]);
                add_nodes_b4<BD>(gd[v], cn + 4 * a, lanes, lo3, hi3, g[0][a], g[1][a], g[2][a]);
            }
        }
        geo += straight ? KgOp::geo_straight : KgOp::geo_curved;
    }
}
#endif

// ---------------------------------------------------------------- Coarse Tet4 Operators for Warm-Start
struct CoarseKgOp : LinOp {
    const Model &mc;
    const NoInitVec<double> &Mbar; // [6 * n_elems], always +sigma_0
    double sign = -1.0;            // -1.0 for (-K_G), +1.0 for (+K_G)
    int nt = 1;
    std::vector<int> nlo;
    std::vector<std::vector<int>> el_in, el_bd;
    std::vector<int> fix_dofs;
    bool direct = false;
    mutable Vec uc, fc;

    CoarseKgOp(const Model &mc_, const NoInitVec<double> &Mbar_, double sign_)
        : mc(mc_), Mbar(Mbar_), sign(sign_)
    {
        const int N = mc.n_nodes, E = mc.n_elems, n = mc.nq();
        for (int i = 0; i < n; i++) if (mc.fixed[i]) fix_dofs.push_back(i);
        direct = mc.slaves.empty() && !mc.has_transform && mc.nq_nodes == N;
        if (direct) {
            for (int k = 0; k < N; k++) if (mc.qn[k] != k) { direct = false; break; }
        }
        nt = (E >= 1024) ? std::max(1, fsspin::threads() ? fsspin::threads() : omp_get_max_threads()) : 1;
        if (nt > 1) split_elements(mc.tets, 4, N, E, nt, nlo, el_in, el_bd);
        else nlo = {0, N};
    }

    int size() const override { return mc.nq(); }

    // fp[v] = sign K_G up[v] over all elements, for nv node vectors
    void elements(int nv, const double *const *up, double *const *fp) const
    {
        const double *Mb = Mbar.data();
        const int *tets = mc.tets.data();
        auto element = [&](int e, const bool *mine) { // mine: which of its four nodes to write (null: all)
            const int *c = tets + 4 * (size_t)e;
            const double *m6 = Mb + 6 * (size_t)e;
            const double m0 = sign * m6[0], m1 = sign * m6[1], m2 = sign * m6[2];
            const double m3 = sign * m6[3], m4 = sign * m6[4], m5 = sign * m6[5];
            const size_t p0 = 3 * (size_t)c[0], p1 = 3 * (size_t)c[1];
            const size_t p2 = 3 * (size_t)c[2], p3 = 3 * (size_t)c[3];
            for (int v = 0; v < nv; v++) {
                const double *uv = up[v];
                double *fv = fp[v];
                for (int i = 0; i < 3; i++) {
                    const double u0 = uv[p0 + i];
                    const double d0 = uv[p1 + i] - u0, d1 = uv[p2 + i] - u0, d2 = uv[p3 + i] - u0;
                    const double q1 = m0 * d0 + m3 * d1 + m5 * d2;
                    const double q2 = m3 * d0 + m1 * d1 + m4 * d2;
                    const double q3 = m5 * d0 + m4 * d1 + m2 * d2;
                    if (!mine || mine[0]) fv[p0 + i] -= (q1 + q2 + q3);
                    if (!mine || mine[1]) fv[p1 + i] += q1;
                    if (!mine || mine[2]) fv[p2 + i] += q2;
                    if (!mine || mine[3]) fv[p3 + i] += q3;
                }
            }
        };
        auto run_r = [&](int r) {
            const int lo = nlo[r], hi = nlo[r + 1];
            for (int v = 0; v < nv; v++) std::fill(fp[v] + 3 * (size_t)lo, fp[v] + 3 * (size_t)hi, 0.0);
            if (nt == 1) {
                for (int e = 0; e < mc.n_elems; e++) element(e, nullptr);
                return;
            }
            for (int e : el_in[r]) element(e, nullptr);
            for (int e : el_bd[r]) {
                bool mine[4];
                for (int k = 0; k < 4; k++) { const int c = tets[4 * (size_t)e + k]; mine[k] = c >= lo && c < hi; }
                element(e, mine);
            }
        };
        if (nt == 1) run_r(0);
        else if (fsspin::threads() > 1 && nt <= fsspin::threads()) fsspin::pfor(nt, run_r);
        else {
#pragma omp parallel for schedule(static, 1)
            for (int r = 0; r < nt; r++) run_r(r);
        }
    }

    void apply(const Vec &x, Vec &y) const override { apply_block(1, &x, &y); }

    void apply_block(int nv, const Vec *X, Vec *Y) const
    {
        if (nv <= 0) return;
        const int n = mc.nq(), N = mc.n_nodes;
        for (int v = 0; v < nv; v++) Y[v].resize((size_t)n);

        bool use_direct = direct;
        if (use_direct) {
            for (int v = 0; v < nv && use_direct; v++)
                for (int i : fix_dofs)
                    if (X[v][i] != 0.0) { use_direct = false; break; }
        }

        if (use_direct) {
            std::vector<const double *> up_vec((size_t)nv);
            std::vector<double *> fp_vec((size_t)nv);
            const double **up = up_vec.data();
            double **fp = fp_vec.data();
            for (int v = 0; v < nv; v++) { up[v] = X[v].data(); fp[v] = Y[v].data(); }

            elements(nv, up, fp);
            for (int v = 0; v < nv; v++)
                for (int i : fix_dofs) Y[v][i] = 0.0;
            return;
        }

        // General path (slaves, *TRANSFORM, or non-zero fixed DOFs)
        Vec xm((size_t)n);
        for (int v = 0; v < nv; v++) {
            std::memcpy(xm.data(), X[v].data(), (size_t)n * sizeof(double));
            for (int i : fix_dofs) xm[i] = 0.0;
            mc.expand(xm, uc);
            fc.resize(3 * (size_t)N);
            const double *up = uc.data();
            double *fp = fc.data();
            elements(1, &up, &fp);
            mc.restrict(fc, Y[v]);
            for (int i : fix_dofs) Y[v][i] = 0.0;
        }
    }
};

// ---------------------------------------------------------------- Cache-blocked AVX2+FMA dense-block LA for LOBPCG
#if defined(__AVX2__)
// Columns may be stored in single precision; all arithmetic is in double.
static inline __m256d load4(const double *p) { return _mm256_loadu_pd(p); }
static inline __m256d load4(const float *p) { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
static inline void store4(double *p, __m256d v) { _mm256_storeu_pd(p, v); }
static inline void store4(float *p, __m256d v) { _mm_storeu_ps(p, _mm256_cvtpd_ps(v)); }

template <int NJ, class TA>
static inline void dot_panel_j_avx2(const TA *const *pa, int ra,
                                    const double *const *pb,
                                    std::ptrdiff_t k0, std::ptrdiff_t k1,
                                    double *out, int cb)
{
    const double *const b0 = pb[0];
    const double *const b1 = (NJ > 1) ? pb[1] : nullptr;
    const double *const b2 = (NJ > 2) ? pb[2] : nullptr;
    const double *const b3 = (NJ > 3) ? pb[3] : nullptr;
    const double *const b4 = (NJ > 4) ? pb[4] : nullptr;
    const double *const b5 = (NJ > 5) ? pb[5] : nullptr;

    int i = 0;
    for (; i + 2 <= ra; i += 2) {
        const TA *const a0 = pa[i];
        const TA *const a1 = pa[i + 1];
        __m256d c00 = _mm256_setzero_pd(), c10 = _mm256_setzero_pd();
        __m256d c01 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
        __m256d c02 = _mm256_setzero_pd(), c12 = _mm256_setzero_pd();
        __m256d c03 = _mm256_setzero_pd(), c13 = _mm256_setzero_pd();
        __m256d c04 = _mm256_setzero_pd(), c14 = _mm256_setzero_pd();
        __m256d c05 = _mm256_setzero_pd(), c15 = _mm256_setzero_pd();
        std::ptrdiff_t k = k0;
        for (; k + 4 <= k1; k += 4) {
            const __m256d va0 = load4(a0 + k);
            const __m256d va1 = load4(a1 + k);
            { const __m256d vb = _mm256_loadu_pd(b0 + k); c00 = fs_fmadd(va0, vb, c00); c10 = fs_fmadd(va1, vb, c10); }
            if constexpr (NJ > 1) { const __m256d vb = _mm256_loadu_pd(b1 + k); c01 = fs_fmadd(va0, vb, c01); c11 = fs_fmadd(va1, vb, c11); }
            if constexpr (NJ > 2) { const __m256d vb = _mm256_loadu_pd(b2 + k); c02 = fs_fmadd(va0, vb, c02); c12 = fs_fmadd(va1, vb, c12); }
            if constexpr (NJ > 3) { const __m256d vb = _mm256_loadu_pd(b3 + k); c03 = fs_fmadd(va0, vb, c03); c13 = fs_fmadd(va1, vb, c13); }
            if constexpr (NJ > 4) { const __m256d vb = _mm256_loadu_pd(b4 + k); c04 = fs_fmadd(va0, vb, c04); c14 = fs_fmadd(va1, vb, c14); }
            if constexpr (NJ > 5) { const __m256d vb = _mm256_loadu_pd(b5 + k); c05 = fs_fmadd(va0, vb, c05); c15 = fs_fmadd(va1, vb, c15); }
        }
        double s00 = fs_hsum256(c00), s10 = fs_hsum256(c10);
        double s01 = 0.0, s11 = 0.0, s02 = 0.0, s12 = 0.0;
        double s03 = 0.0, s13 = 0.0, s04 = 0.0, s14 = 0.0, s05 = 0.0, s15 = 0.0;
        if constexpr (NJ > 1) { s01 = fs_hsum256(c01); s11 = fs_hsum256(c11); }
        if constexpr (NJ > 2) { s02 = fs_hsum256(c02); s12 = fs_hsum256(c12); }
        if constexpr (NJ > 3) { s03 = fs_hsum256(c03); s13 = fs_hsum256(c13); }
        if constexpr (NJ > 4) { s04 = fs_hsum256(c04); s14 = fs_hsum256(c14); }
        if constexpr (NJ > 5) { s05 = fs_hsum256(c05); s15 = fs_hsum256(c15); }
        for (; k < k1; k++) {
            const double va0 = a0[k], va1 = a1[k];
            { const double vb = b0[k]; s00 += va0 * vb; s10 += va1 * vb; }
            if constexpr (NJ > 1) { const double vb = b1[k]; s01 += va0 * vb; s11 += va1 * vb; }
            if constexpr (NJ > 2) { const double vb = b2[k]; s02 += va0 * vb; s12 += va1 * vb; }
            if constexpr (NJ > 3) { const double vb = b3[k]; s03 += va0 * vb; s13 += va1 * vb; }
            if constexpr (NJ > 4) { const double vb = b4[k]; s04 += va0 * vb; s14 += va1 * vb; }
            if constexpr (NJ > 5) { const double vb = b5[k]; s05 += va0 * vb; s15 += va1 * vb; }
        }
        double *r0 = out + (size_t)i * (size_t)cb;
        double *r1 = r0 + cb;
        r0[0] += s00; r1[0] += s10;
        if constexpr (NJ > 1) { r0[1] += s01; r1[1] += s11; }
        if constexpr (NJ > 2) { r0[2] += s02; r1[2] += s12; }
        if constexpr (NJ > 3) { r0[3] += s03; r1[3] += s13; }
        if constexpr (NJ > 4) { r0[4] += s04; r1[4] += s14; }
        if constexpr (NJ > 5) { r0[5] += s05; r1[5] += s15; }
    }
    if (i < ra) {
        const TA *const a0 = pa[i];
        __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd(), c02 = _mm256_setzero_pd();
        __m256d c03 = _mm256_setzero_pd(), c04 = _mm256_setzero_pd(), c05 = _mm256_setzero_pd();
        std::ptrdiff_t k = k0;
        for (; k + 4 <= k1; k += 4) {
            const __m256d va0 = load4(a0 + k);
            c00 = fs_fmadd(va0, _mm256_loadu_pd(b0 + k), c00);
            if constexpr (NJ > 1) c01 = fs_fmadd(va0, _mm256_loadu_pd(b1 + k), c01);
            if constexpr (NJ > 2) c02 = fs_fmadd(va0, _mm256_loadu_pd(b2 + k), c02);
            if constexpr (NJ > 3) c03 = fs_fmadd(va0, _mm256_loadu_pd(b3 + k), c03);
            if constexpr (NJ > 4) c04 = fs_fmadd(va0, _mm256_loadu_pd(b4 + k), c04);
            if constexpr (NJ > 5) c05 = fs_fmadd(va0, _mm256_loadu_pd(b5 + k), c05);
        }
        double s00 = fs_hsum256(c00);
        double s01 = 0.0, s02 = 0.0, s03 = 0.0, s04 = 0.0, s05 = 0.0;
        if constexpr (NJ > 1) s01 = fs_hsum256(c01);
        if constexpr (NJ > 2) s02 = fs_hsum256(c02);
        if constexpr (NJ > 3) s03 = fs_hsum256(c03);
        if constexpr (NJ > 4) s04 = fs_hsum256(c04);
        if constexpr (NJ > 5) s05 = fs_hsum256(c05);
        for (; k < k1; k++) {
            const double va0 = a0[k];
            s00 += va0 * b0[k];
            if constexpr (NJ > 1) s01 += va0 * b1[k];
            if constexpr (NJ > 2) s02 += va0 * b2[k];
            if constexpr (NJ > 3) s03 += va0 * b3[k];
            if constexpr (NJ > 4) s04 += va0 * b4[k];
            if constexpr (NJ > 5) s05 += va0 * b5[k];
        }
        double *r0 = out + (size_t)i * (size_t)cb;
        r0[0] += s00;
        if constexpr (NJ > 1) r0[1] += s01;
        if constexpr (NJ > 2) r0[2] += s02;
        if constexpr (NJ > 3) r0[3] += s03;
        if constexpr (NJ > 4) r0[4] += s04;
        if constexpr (NJ > 5) r0[5] += s05;
    }
}

template <class TA>
static inline void dot_panels_avx2(const TA *const *pa, int ra, const double *const *pb, int cb, std::ptrdiff_t k0, std::ptrdiff_t k1, double *out)
{
    for (int j = 0; j < cb; ) {
        const int nj = std::min(6, cb - j);
        switch (nj) {
        case 6: dot_panel_j_avx2<6>(pa, ra, pb + j, k0, k1, out + j, cb); break;
        case 5: dot_panel_j_avx2<5>(pa, ra, pb + j, k0, k1, out + j, cb); break;
        case 4: dot_panel_j_avx2<4>(pa, ra, pb + j, k0, k1, out + j, cb); break;
        case 3: dot_panel_j_avx2<3>(pa, ra, pb + j, k0, k1, out + j, cb); break;
        case 2: dot_panel_j_avx2<2>(pa, ra, pb + j, k0, k1, out + j, cb); break;
        default: dot_panel_j_avx2<1>(pa, ra, pb + j, k0, k1, out + j, cb); break;
        }
        j += nj;
    }
}
#endif

// Brings rows k0 .. k1 of many columns into the cache, one column after the other: a kernel that reads a row of all of them at
// once has more streams than the processor's own prefetch follows.
template <class T>
static inline void fetch_rows(const T *const *p, int k, std::ptrdiff_t k0, std::ptrdiff_t k1)
{
    if (k < 12) return;
    for (int i = 0; i < k; i++)
        for (std::ptrdiff_t q = k0; q < k1; q += 64 / (std::ptrdiff_t)sizeof(T)) __builtin_prefetch(p[i] + q);
}

// Compute Gram matrix G(i, j) = pa[i]^T pb[j] for i in [0, ra), j in [0, cb).
// When sym == true (ra == cb), computes only the upper triangle and mirrors G(j, i) = G(i, j).
Eigen::MatrixXd block_dot_ptr(const double *const *pa, int ra,
                              const double *const *pb, int cb,
                              int n, bool sym, std::vector<double> &tbuf)
{
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(ra, cb);
    if (ra == 0 || cb == 0 || n == 0) return G;
    const size_t n_entries = (size_t)ra * (size_t)cb;
    const size_t stride = (n_entries + 7u) & ~7u; // 64B cache-line padded per thread
    const bool use_spin = (fsspin::threads() > 1 && n >= 2048);
    const bool use_omp = (!use_spin && n > FS_PAR_MIN && omp_get_max_threads() > 1);
    const int T = use_spin ? fsspin::threads() : (use_omp ? omp_get_max_threads() : 1);
    if (tbuf.size() < (size_t)T * stride) tbuf.resize((size_t)T * stride);

    auto run_t = [&](int t) {
        const std::ptrdiff_t lo = (std::ptrdiff_t)n * t / T;
        const std::ptrdiff_t hi = (std::ptrdiff_t)n * (t + 1) / T;
        double *out = tbuf.data() + (size_t)t * stride;
        std::memset(out, 0, n_entries * sizeof(double));
        constexpr std::ptrdiff_t KC = 128;
        for (std::ptrdiff_t k0 = lo; k0 < hi; k0 += KC) {
            const std::ptrdiff_t k1 = std::min(hi, k0 + KC);
            fetch_rows(pa, ra, k0, k1);
#if defined(__AVX2__)
            if (!sym) {
                fetch_rows(pb, cb, k0, k1);
                dot_panels_avx2(pa, ra, pb, cb, k0, k1, out);
                continue;
            }
#endif
            for (int i = 0; i < ra; i += 3) {
                const int ni = std::min(3, ra - i);
                const int j_start = sym ? i : 0;
                for (int j = j_start; j < cb; j += 3) {
                    const int nj = std::min(3, cb - j);
                    if (ni == 3 && nj == 3) {
                        const double *a0 = pa[i], *a1 = pa[i + 1], *a2 = pa[i + 2];
                        const double *b0 = pb[j], *b1 = pb[j + 1], *b2 = pb[j + 2];
#if defined(__AVX2__)
                        __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd(), c02 = _mm256_setzero_pd();
                        __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd(), c12 = _mm256_setzero_pd();
                        __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd(), c22 = _mm256_setzero_pd();
                        std::ptrdiff_t k = k0;
                        for (; k + 4 <= k1; k += 4) {
                            const __m256d va0 = _mm256_loadu_pd(a0 + k);
                            const __m256d va1 = _mm256_loadu_pd(a1 + k);
                            const __m256d va2 = _mm256_loadu_pd(a2 + k);
                            __m256d vb = _mm256_loadu_pd(b0 + k);
                            c00 = fs_fmadd(va0, vb, c00);
                            c10 = fs_fmadd(va1, vb, c10);
                            c20 = fs_fmadd(va2, vb, c20);
                            vb = _mm256_loadu_pd(b1 + k);
                            c01 = fs_fmadd(va0, vb, c01);
                            c11 = fs_fmadd(va1, vb, c11);
                            c21 = fs_fmadd(va2, vb, c21);
                            vb = _mm256_loadu_pd(b2 + k);
                            c02 = fs_fmadd(va0, vb, c02);
                            c12 = fs_fmadd(va1, vb, c12);
                            c22 = fs_fmadd(va2, vb, c22);
                        }
                        double s00 = fs_hsum256(c00), s01 = fs_hsum256(c01), s02 = fs_hsum256(c02);
                        double s10 = fs_hsum256(c10), s11 = fs_hsum256(c11), s12 = fs_hsum256(c12);
                        double s20 = fs_hsum256(c20), s21 = fs_hsum256(c21), s22 = fs_hsum256(c22);
                        for (; k < k1; k++) {
                            const double va0 = a0[k], va1 = a1[k], va2 = a2[k];
                            const double vb0 = b0[k], vb1 = b1[k], vb2 = b2[k];
                            s00 += va0 * vb0; s01 += va0 * vb1; s02 += va0 * vb2;
                            s10 += va1 * vb0; s11 += va1 * vb1; s12 += va1 * vb2;
                            s20 += va2 * vb0; s21 += va2 * vb1; s22 += va2 * vb2;
                        }
#else
                        double s00 = 0, s01 = 0, s02 = 0;
                        double s10 = 0, s11 = 0, s12 = 0;
                        double s20 = 0, s21 = 0, s22 = 0;
                        for (std::ptrdiff_t k = k0; k < k1; k++) {
                            const double va0 = a0[k], va1 = a1[k], va2 = a2[k];
                            const double vb0 = b0[k], vb1 = b1[k], vb2 = b2[k];
                            s00 += va0 * vb0; s01 += va0 * vb1; s02 += va0 * vb2;
                            s10 += va1 * vb0; s11 += va1 * vb1; s12 += va1 * vb2;
                            s20 += va2 * vb0; s21 += va2 * vb1; s22 += va2 * vb2;
                        }
#endif
                        double *r0 = out + (size_t)i * (size_t)cb + (size_t)j;
                        r0[0] += s00; r0[1] += s01; r0[2] += s02;
                        r0 += cb;
                        r0[0] += s10; r0[1] += s11; r0[2] += s12;
                        r0 += cb;
                        r0[0] += s20; r0[1] += s21; r0[2] += s22;
                    } else {
                        for (int di = 0; di < ni; di++) {
                            const double *ai = pa[i + di];
                            for (int dj = 0; dj < nj; dj++) {
                                if (sym && (i + di > j + dj)) continue;
                                const double *bj = pb[j + dj];
#if defined(__AVX2__)
                                __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
                                std::ptrdiff_t k = k0;
                                for (; k + 8 <= k1; k += 8) {
                                    acc0 = fs_fmadd(_mm256_loadu_pd(ai + k), _mm256_loadu_pd(bj + k), acc0);
                                    acc1 = fs_fmadd(_mm256_loadu_pd(ai + k + 4), _mm256_loadu_pd(bj + k + 4), acc1);
                                }
                                double s = fs_hsum256(_mm256_add_pd(acc0, acc1));
                                for (; k < k1; k++) s += ai[k] * bj[k];
#else
                                double s = 0.0;
                                for (std::ptrdiff_t k = k0; k < k1; k++) s += ai[k] * bj[k];
#endif
                                out[(size_t)(i + di) * (size_t)cb + (size_t)(j + dj)] += s;
                            }
                        }
                    }
                }
            }
        }
    };

    if (use_spin) {
        fsspin::pfor(T, run_t);
    } else if (use_omp) {
#pragma omp parallel num_threads(T)
        {
            run_t(omp_get_thread_num());
        }
    } else {
        run_t(0);
    }

    for (int i = 0; i < ra; i++) {
        for (int j = sym ? i : 0; j < cb; j++) {
            double s = 0.0;
            const size_t idx = (size_t)i * (size_t)cb + (size_t)j;
            for (int t = 0; t < T; t++) s += tbuf[(size_t)t * stride + idx];
            G(i, j) = s;
            if (sym) G(j, i) = s;
        }
    }
    return G;
}

// The same for two sets on the left, G = [V U]' W, in one trip: V, the space, may be in single precision.
template <class T>
Eigen::MatrixXd space_dot(const T *const *pv, int m, const double *const *pu, int k, const double *const *pw, int cb, int n, std::vector<double> &tbuf)
{
    const bool use_spin = fsspin::threads() > 1 && n >= 2048, use_omp = !use_spin && n > FS_PAR_MIN && omp_get_max_threads() > 1;
    const int nt = use_spin ? fsspin::threads() : use_omp ? omp_get_max_threads() : 1;
    const size_t entries = (size_t)(m + k) * (size_t)cb, stride = (entries + 15u) & ~(size_t)7;
    if (tbuf.size() < (size_t)nt * stride) tbuf.resize((size_t)nt * stride);
    auto run_t = [&](int t) {
        const std::ptrdiff_t lo = (std::ptrdiff_t)n * t / nt, hi = (std::ptrdiff_t)n * (t + 1) / nt;
        double *out = tbuf.data() + (size_t)t * stride, *low = out + (size_t)m * (size_t)cb;
        std::memset(out, 0, entries * sizeof(double));
        for (std::ptrdiff_t k0 = lo; k0 < hi; k0 += 128) {
            const std::ptrdiff_t k1 = std::min(hi, k0 + 128);
            fetch_rows(pv, m, k0, k1);
            fetch_rows(pw, cb, k0, k1);
#if defined(__AVX2__)
            dot_panels_avx2(pv, m, pw, cb, k0, k1, out);
            dot_panels_avx2(pu, k, pw, cb, k0, k1, low);
#else
            for (int j = 0; j < cb; j++) {
                for (int i = 0; i < m; i++) for (std::ptrdiff_t q = k0; q < k1; q++) out[(size_t)i * (size_t)cb + (size_t)j] += pv[i][q] * pw[j][q];
                for (int i = 0; i < k; i++) for (std::ptrdiff_t q = k0; q < k1; q++) low[(size_t)i * (size_t)cb + (size_t)j] += pu[i][q] * pw[j][q];
            }
#endif
        }
    };
    if (use_spin) {
        fsspin::pfor(nt, run_t);
    } else {
#pragma omp parallel for schedule(static, 1) num_threads(nt) if (use_omp)
        for (int t = 0; t < nt; t++) run_t(t);
    }
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(m + k, cb);
    for (int t = 0; t < nt; t++)
        for (int i = 0; i < m + k; i++)
            for (int j = 0; j < cb; j++) G(i, j) += tbuf[(size_t)t * stride + (size_t)i * (size_t)cb + (size_t)j];
    return G;
}

template <bool SUB, int M, class TI, class TO>
static inline void lincomb_tile_k(const TI *const *pv, int nr,
                                  const double *crow,
                                  TO *const *po,
                                  std::ptrdiff_t k0, std::ptrdiff_t k1)
{
    if (nr == 0) {
        if constexpr (!SUB) {
            for (int m = 0; m < M; m++)
                std::memset(po[m] + k0, 0, (size_t)(k1 - k0) * sizeof(TO));
        }
        return;
    }
    TO *const o0  = po[0];
    TO *const o1  = (M > 1)  ? po[1]  : nullptr;
    TO *const o2  = (M > 2)  ? po[2]  : nullptr;
    TO *const o3  = (M > 3)  ? po[3]  : nullptr;
    TO *const o4  = (M > 4)  ? po[4]  : nullptr;
    TO *const o5  = (M > 5)  ? po[5]  : nullptr;
    TO *const o6  = (M > 6)  ? po[6]  : nullptr;
    TO *const o7  = (M > 7)  ? po[7]  : nullptr;
    TO *const o8  = (M > 8)  ? po[8]  : nullptr;
    TO *const o9  = (M > 9)  ? po[9]  : nullptr;
    TO *const o10 = (M > 10) ? po[10] : nullptr;
    TO *const o11 = (M > 11) ? po[11] : nullptr;

    std::ptrdiff_t k = k0;
#if defined(__AVX2__)
    if constexpr (M <= 4) {
        for (; k + 8 <= k1; k += 8) {
            __m256d a00 = SUB ? load4(o0 + k) : _mm256_setzero_pd();
            __m256d a01 = SUB ? load4(o0 + k + 4) : _mm256_setzero_pd();
            __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
            __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd();
            __m256d a30 = _mm256_setzero_pd(), a31 = _mm256_setzero_pd();
            if constexpr (SUB && M > 1) { a10 = load4(o1 + k); a11 = load4(o1 + k + 4); }
            if constexpr (SUB && M > 2) { a20 = load4(o2 + k); a21 = load4(o2 + k + 4); }
            if constexpr (SUB && M > 3) { a30 = load4(o3 + k); a31 = load4(o3 + k + 4); }
            const double *cp = crow;
            for (int i = 0; i < nr; i++, cp += M) {
                const __m256d v0 = load4(pv[i] + k);
                const __m256d v1 = load4(pv[i] + k + 4);
                { const __m256d vc = _mm256_set1_pd(cp[0]); a00 = SUB ? fs_fnmadd(vc, v0, a00) : fs_fmadd(vc, v0, a00); a01 = SUB ? fs_fnmadd(vc, v1, a01) : fs_fmadd(vc, v1, a01); }
                if constexpr (M > 1) { const __m256d vc = _mm256_set1_pd(cp[1]); a10 = SUB ? fs_fnmadd(vc, v0, a10) : fs_fmadd(vc, v0, a10); a11 = SUB ? fs_fnmadd(vc, v1, a11) : fs_fmadd(vc, v1, a11); }
                if constexpr (M > 2) { const __m256d vc = _mm256_set1_pd(cp[2]); a20 = SUB ? fs_fnmadd(vc, v0, a20) : fs_fmadd(vc, v0, a20); a21 = SUB ? fs_fnmadd(vc, v1, a21) : fs_fmadd(vc, v1, a21); }
                if constexpr (M > 3) { const __m256d vc = _mm256_set1_pd(cp[3]); a30 = SUB ? fs_fnmadd(vc, v0, a30) : fs_fmadd(vc, v0, a30); a31 = SUB ? fs_fnmadd(vc, v1, a31) : fs_fmadd(vc, v1, a31); }
            }
            store4(o0 + k, a00); store4(o0 + k + 4, a01);
            if constexpr (M > 1) { store4(o1 + k, a10); store4(o1 + k + 4, a11); }
            if constexpr (M > 2) { store4(o2 + k, a20); store4(o2 + k + 4, a21); }
            if constexpr (M > 3) { store4(o3 + k, a30); store4(o3 + k + 4, a31); }
        }
    }
    for (; k + 4 <= k1; k += 4) {
        __m256d a0  = SUB ? load4(o0 + k) : _mm256_setzero_pd();
        __m256d a1  = _mm256_setzero_pd(), a2  = _mm256_setzero_pd(), a3  = _mm256_setzero_pd();
        __m256d a4  = _mm256_setzero_pd(), a5  = _mm256_setzero_pd(), a6  = _mm256_setzero_pd();
        __m256d a7  = _mm256_setzero_pd(), a8  = _mm256_setzero_pd(), a9  = _mm256_setzero_pd();
        __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
        if constexpr (SUB && M > 1)  a1  = load4(o1 + k);
        if constexpr (SUB && M > 2)  a2  = load4(o2 + k);
        if constexpr (SUB && M > 3)  a3  = load4(o3 + k);
        if constexpr (SUB && M > 4)  a4  = load4(o4 + k);
        if constexpr (SUB && M > 5)  a5  = load4(o5 + k);
        if constexpr (SUB && M > 6)  a6  = load4(o6 + k);
        if constexpr (SUB && M > 7)  a7  = load4(o7 + k);
        if constexpr (SUB && M > 8)  a8  = load4(o8 + k);
        if constexpr (SUB && M > 9)  a9  = load4(o9 + k);
        if constexpr (SUB && M > 10) a10 = load4(o10 + k);
        if constexpr (SUB && M > 11) a11 = load4(o11 + k);
        const double *cp = crow;
        for (int i = 0; i < nr; i++, cp += M) {
            const __m256d v = load4(pv[i] + k);
            { const __m256d vc = _mm256_set1_pd(cp[0]); a0 = SUB ? fs_fnmadd(vc, v, a0) : fs_fmadd(vc, v, a0); }
            if constexpr (M > 1)  { const __m256d vc = _mm256_set1_pd(cp[1]);  a1  = SUB ? fs_fnmadd(vc, v, a1)  : fs_fmadd(vc, v, a1); }
            if constexpr (M > 2)  { const __m256d vc = _mm256_set1_pd(cp[2]);  a2  = SUB ? fs_fnmadd(vc, v, a2)  : fs_fmadd(vc, v, a2); }
            if constexpr (M > 3)  { const __m256d vc = _mm256_set1_pd(cp[3]);  a3  = SUB ? fs_fnmadd(vc, v, a3)  : fs_fmadd(vc, v, a3); }
            if constexpr (M > 4)  { const __m256d vc = _mm256_set1_pd(cp[4]);  a4  = SUB ? fs_fnmadd(vc, v, a4)  : fs_fmadd(vc, v, a4); }
            if constexpr (M > 5)  { const __m256d vc = _mm256_set1_pd(cp[5]);  a5  = SUB ? fs_fnmadd(vc, v, a5)  : fs_fmadd(vc, v, a5); }
            if constexpr (M > 6)  { const __m256d vc = _mm256_set1_pd(cp[6]);  a6  = SUB ? fs_fnmadd(vc, v, a6)  : fs_fmadd(vc, v, a6); }
            if constexpr (M > 7)  { const __m256d vc = _mm256_set1_pd(cp[7]);  a7  = SUB ? fs_fnmadd(vc, v, a7)  : fs_fmadd(vc, v, a7); }
            if constexpr (M > 8)  { const __m256d vc = _mm256_set1_pd(cp[8]);  a8  = SUB ? fs_fnmadd(vc, v, a8)  : fs_fmadd(vc, v, a8); }
            if constexpr (M > 9)  { const __m256d vc = _mm256_set1_pd(cp[9]);  a9  = SUB ? fs_fnmadd(vc, v, a9)  : fs_fmadd(vc, v, a9); }
            if constexpr (M > 10) { const __m256d vc = _mm256_set1_pd(cp[10]); a10 = SUB ? fs_fnmadd(vc, v, a10) : fs_fmadd(vc, v, a10); }
            if constexpr (M > 11) { const __m256d vc = _mm256_set1_pd(cp[11]); a11 = SUB ? fs_fnmadd(vc, v, a11) : fs_fmadd(vc, v, a11); }
        }
        store4(o0 + k, a0);
        if constexpr (M > 1)  store4(o1 + k, a1);
        if constexpr (M > 2)  store4(o2 + k, a2);
        if constexpr (M > 3)  store4(o3 + k, a3);
        if constexpr (M > 4)  store4(o4 + k, a4);
        if constexpr (M > 5)  store4(o5 + k, a5);
        if constexpr (M > 6)  store4(o6 + k, a6);
        if constexpr (M > 7)  store4(o7 + k, a7);
        if constexpr (M > 8)  store4(o8 + k, a8);
        if constexpr (M > 9)  store4(o9 + k, a9);
        if constexpr (M > 10) store4(o10 + k, a10);
        if constexpr (M > 11) store4(o11 + k, a11);
    }
#endif
    for (; k < k1; k++) {
        double s[M];
        for (int m = 0; m < M; m++) s[m] = SUB ? po[m][k] : 0.0;
        const double *cp = crow;
        for (int i = 0; i < nr; i++, cp += M) {
            const double v = pv[i][k];
            for (int m = 0; m < M; m++) {
                if constexpr (SUB) s[m] -= cp[m] * v;
                else               s[m] += cp[m] * v;
            }
        }
        for (int m = 0; m < M; m++) po[m][k] = (TO)s[m];
    }
}

template <bool SUB, class TI, class TO>
static inline void lincomb_dispatch_m(int M, const TI *const *pv, int nr,
                                      const double *crow, TO *const *po,
                                      std::ptrdiff_t k0, std::ptrdiff_t k1)
{
    switch (M) {
    case 12: lincomb_tile_k<SUB, 12>(pv, nr, crow, po, k0, k1); break;
    case 11: lincomb_tile_k<SUB, 11>(pv, nr, crow, po, k0, k1); break;
    case 10: lincomb_tile_k<SUB, 10>(pv, nr, crow, po, k0, k1); break;
    case 9:  lincomb_tile_k<SUB, 9>(pv, nr, crow, po, k0, k1); break;
    case 8:  lincomb_tile_k<SUB, 8>(pv, nr, crow, po, k0, k1); break;
    case 7:  lincomb_tile_k<SUB, 7>(pv, nr, crow, po, k0, k1); break;
    case 6:  lincomb_tile_k<SUB, 6>(pv, nr, crow, po, k0, k1); break;
    case 5:  lincomb_tile_k<SUB, 5>(pv, nr, crow, po, k0, k1); break;
    case 4:  lincomb_tile_k<SUB, 4>(pv, nr, crow, po, k0, k1); break;
    case 3:  lincomb_tile_k<SUB, 3>(pv, nr, crow, po, k0, k1); break;
    case 2:  lincomb_tile_k<SUB, 2>(pv, nr, crow, po, k0, k1); break;
    default: lincomb_tile_k<SUB, 1>(pv, nr, crow, po, k0, k1); break;
    }
}

// Compute po[j] = sum_i pv[i] * C(i, j) (subtract == false) or po[j] -= sum_i pv[i] * C(i, j) (subtract == true).
// Reads pv[0..nr) ONCE per up-to-12 output columns using compile-time-tiled AVX2+FMA and row-major packed C.
// inplace: po[j] may alias any pv[i]. Each 128-row chunk of every pv[i] is copied to a thread-local buffer
// before that chunk of po is written (a row of po depends only on the same row of pv), so no n x nc output
// pool is needed. Same arithmetic order as the out-of-place path.
template <class TI, class TO>
void block_lincomb(const TI *const *pv, int nr, const Eigen::MatrixXd &C, int nc, TO *const *po, int n, bool subtract, bool inplace = false)
{
    if (nc == 0 || n == 0) return;
    if (nr == 0) {
        if (subtract) return;
        auto zwork = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (int j = 0; j < nc; j++)
                std::memset(po[j] + lo, 0, (size_t)(hi - lo) * sizeof(TO));
        };
        if (fsspin::threads() > 1 && n >= 2048) fsspin::prange(n, zwork);
        else zwork(0, n);
        return;
    }

    const double *cd = C.data();
    const Eigen::Index ld = C.outerStride();

    // Pre-pack row-major non-zero rows per <=12-col tile ONCE before parallel dispatch
    struct Tile {
        int j0, m, nr_nz;
        size_t pv_off, c_off;
    };
    const int ntiles = (nc + 11) / 12;
    Tile tiles_s[8];
    std::vector<Tile> tiles_v;
    Tile *tiles = tiles_s;
    if (ntiles > 8) { tiles_v.resize((size_t)ntiles); tiles = tiles_v.data(); }

    const size_t max_pv = (size_t)ntiles * (size_t)nr;
    const size_t max_c  = (size_t)nr * (size_t)nc;
    const TI *pv_s[128];
    double c_s[1536];
    std::vector<const TI *> pv_v;
    std::vector<double> c_v;
    const TI **pv_buf = pv_s;
    double *c_buf = c_s;
    if (max_pv > 128) { pv_v.resize(max_pv); pv_buf = pv_v.data(); }
    if (max_c > 1536) { c_v.resize(max_c); c_buf = c_v.data(); }

    int pvi_s[128];
    std::vector<int> pvi_v;
    int *pv_idx = pvi_s; // input index of each pv_buf entry (inplace remaps them to the chunk buffer)
    if (max_pv > 128) { pvi_v.resize(max_pv); pv_idx = pvi_v.data(); }

    size_t pv_pos = 0, c_pos = 0;
    for (int t = 0; t < ntiles; t++) {
        const int j0 = t * 12;
        const int m = std::min(12, nc - j0);
        tiles[t].j0 = j0;
        tiles[t].m = m;
        tiles[t].pv_off = pv_pos;
        tiles[t].c_off = c_pos;
        int nr_nz = 0;
        for (int i = 0; i < nr; i++) {
            bool any = false;
            for (int q = 0; q < m; q++) {
                const double v = cd[(Eigen::Index)(j0 + q) * ld + i];
                c_buf[c_pos + (size_t)q] = v;
                if (v != 0.0) any = true;
            }
            if (any) {
                pv_idx[pv_pos] = i;
                pv_buf[pv_pos++] = pv[i];
                c_pos += (size_t)m;
                nr_nz++;
            }
        }
        tiles[t].nr_nz = nr_nz;
    }

    auto run_all = [&](auto sub_tag) {
        constexpr bool SUB = decltype(sub_tag)::value;
        auto work = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            constexpr std::ptrdiff_t KC = 128;
            if (inplace) {
                std::vector<double> cbuf((size_t)nr * KC);
                std::vector<const double *> lp(pv_pos);
                for (size_t q = 0; q < pv_pos; q++) lp[q] = cbuf.data() + (size_t)pv_idx[q] * KC;
                for (std::ptrdiff_t k0 = lo; k0 < hi; k0 += KC) {
                    const std::ptrdiff_t k1 = std::min(hi, k0 + KC);
                    for (int i = 0; i < nr; i++)
                        std::copy(pv[i] + k0, pv[i] + k1, cbuf.data() + (size_t)i * KC);
                    for (size_t q = 0; q < pv_pos; q++) lp[q] = cbuf.data() + (size_t)pv_idx[q] * KC - k0;
                    for (int t = 0; t < ntiles; t++) {
                        const Tile &tl = tiles[t];
                        lincomb_dispatch_m<SUB>(tl.m, lp.data() + tl.pv_off, tl.nr_nz,
                                                c_buf + tl.c_off, po + tl.j0, k0, k1);
                    }
                }
                return;
            }
            for (std::ptrdiff_t k0 = lo; k0 < hi; k0 += KC) {
                const std::ptrdiff_t k1 = std::min(hi, k0 + KC);
                fetch_rows(pv, nr, k0, k1);
                for (int t = 0; t < ntiles; t++) {
                    const Tile &tl = tiles[t];
                    lincomb_dispatch_m<SUB>(tl.m, pv_buf + tl.pv_off, tl.nr_nz,
                                            c_buf + tl.c_off, po + tl.j0, k0, k1);
                }
            }
        };
        if (fsspin::threads() > 1 && n >= 2048) {
            fsspin::prange(n, work);
        } else if (n > FS_PAR_MIN && omp_get_max_threads() > 1) {
            const int nblk = (n + 1023) / 1024;
#pragma omp parallel for schedule(static)
            for (int blk = 0; blk < nblk; blk++) {
                const std::ptrdiff_t lo = (std::ptrdiff_t)blk * 1024;
                const std::ptrdiff_t hi = std::min<std::ptrdiff_t>(n, lo + 1024);
                work(lo, hi);
            }
        } else {
            work(0, n);
        }
    };

    if (subtract) run_all(std::true_type{});
    else          run_all(std::false_type{});
}

inline void fill_cptr(const std::vector<Vec> &V, int k, const double **out)
{
    for (int i = 0; i < k; i++) out[i] = V[(size_t)i].data();
}

inline void fill_mptr(std::vector<Vec> &V, int k, double **out)
{
    for (int i = 0; i < k; i++) out[i] = V[(size_t)i].data();
}

// (U, KU, GU) <- (U, KU, GU) T in place, from their first T.rows() columns
void rotate3(std::vector<Vec> &U, std::vector<Vec> &KU, std::vector<Vec> &GU, const Eigen::MatrixXd &T, int n)
{
    const int k = (int)T.rows(), nk = (int)T.cols();
    std::vector<const double *> pIn((size_t)k);
    std::vector<double *> pOut((size_t)nk);
    for (std::vector<Vec> *A : {&U, &KU, &GU}) {
        fill_cptr(*A, k, pIn.data());
        fill_mptr(*A, nk, pOut.data());
        block_lincomb(pIn.data(), k, T, nk, pOut.data(), n, false, /*inplace=*/true);
    }
}

// d = 1 / sqrt(diagonal of the Gram matrix G), 0 for a column that is nothing beside the largest. Returns the other columns.
std::vector<int> gram_scale(const Eigen::MatrixXd &G, Eigen::VectorXd &d)
{
    const int k = (int)G.rows();
    double dmax = 0.0;
    for (int i = 0; i < k; i++) dmax = std::max(dmax, G(i, i));
    std::vector<int> alive;
    d = Eigen::VectorXd::Zero(k);
    if (dmax > 0.0)
        for (int i = 0; i < k; i++)
            if (G(i, i) > 1e-28 * dmax) { d(i) = 1.0 / std::sqrt(G(i, i)); alive.push_back(i); }
    return alive;
}

// diag(d) G diag(d) on the columns `alive`, symmetric to the last bit
Eigen::MatrixXd scaled_gram(const Eigen::MatrixXd &G, const Eigen::VectorXd &d, const std::vector<int> &alive)
{
    const int ka = (int)alive.size();
    Eigen::MatrixXd Gs(ka, ka);
    for (int i = 0; i < ka; i++)
        for (int j = 0; j < ka; j++)
            Gs(i, j) = d(alive[(size_t)i]) * G(alive[(size_t)i], alive[(size_t)j]) * d(alive[(size_t)j]);
    Gs = 0.5 * (Gs + Gs.transpose());
    return Gs;
}

// K-orthonormalize first k columns of (U, KU, GU) via SVQB, in place (no output pool).
// Reuses G_in = U^T KU if provided; optionally returns kept subspace condition number sqrt(lmax / ev_min_keep).
int svqb_k_ortho_pool(std::vector<Vec> &U, std::vector<Vec> &KU, std::vector<Vec> &GU,
                      int k, int n, double drop_tol,
                      std::vector<double> &tbuf,
                      const Eigen::MatrixXd *G_in = nullptr, double *cond_out = nullptr)
{
    if (cond_out) *cond_out = 1.0;
    if (k <= 0) return 0;

    std::vector<const double *> pIn((size_t)k), pKIn((size_t)k);
    fill_cptr(U, k, pIn.data());

    Eigen::MatrixXd G;
    if (G_in) {
        G = *G_in;
    } else {
        fill_cptr(KU, k, pKIn.data());
        G = block_dot_ptr(pIn.data(), k, pKIn.data(), k, n, /*sym=*/true, tbuf);
    }
    G = 0.5 * (G + G.transpose());

    Eigen::VectorXd d;
    const std::vector<int> alive = gram_scale(G, d);
    const int ka = (int)alive.size();
    if (ka == 0) return 0;

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(scaled_gram(G, d, alive));
    if (es.info() != Eigen::Success) return 0;
    const Eigen::VectorXd &ev = es.eigenvalues();
    const Eigen::MatrixXd &Q = es.eigenvectors();
    const double lmax = ev(ka - 1);
    if (!(lmax > 0.0)) return 0;

    std::vector<int> keep;
    keep.reserve((size_t)ka);
    for (int i = 0; i < ka; i++)
        if (ev(i) > drop_tol * lmax) keep.push_back(i);
    const int nk = (int)keep.size();
    if (nk == 0) return 0;

    if (cond_out) {
        const double ev_min = ev(keep.front());
        *cond_out = (ev_min > 0.0) ? std::sqrt(lmax / ev_min) : 1e30;
    }

    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(k, nk);
    for (int j = 0; j < nk; j++) {
        const int idx = keep[(size_t)j];
        const double invs = 1.0 / std::sqrt(ev(idx));
        for (int i = 0; i < ka; i++) T(alive[(size_t)i], j) = d(alive[(size_t)i]) * Q(i, idx) * invs;
    }

    rotate3(U, KU, GU, T, n);
    return nk;
}

// K-orthogonalize first nu columns of (U, KU, GU) against K-orthonormal basis (pB, pKB, pGB) (nb cols)
// using DGKS selective 2nd pass; outputs post-orthogonalization Gram matrix G_out = U^T KU for direct SVQB reuse.
void dgks_k_ortho_against(const double *const *pB, const double *const *pKB, const double *const *pGB, int nb,
                          std::vector<Vec> &U, std::vector<Vec> &KU, std::vector<Vec> &GU, int nu,
                          int n, std::vector<double> &tbuf, Eigen::MatrixXd &G_out)
{
    if (nu <= 0) { G_out.resize(0, 0); return; }
    std::vector<const double *> pU_c((size_t)nu), pKU_c((size_t)nu);
    std::vector<double *> pU_m((size_t)nu), pKU_m((size_t)nu), pGU_m((size_t)nu);
    const double **pUc = pU_c.data(), **pKUc = pKU_c.data();
    double **pUm = pU_m.data(), **pKUm = pKU_m.data(), **pGUm = pGU_m.data();
    fill_cptr(U, nu, pUc);
    fill_cptr(KU, nu, pKUc);
    fill_mptr(U, nu, pUm);
    fill_mptr(KU, nu, pKUm);
    fill_mptr(GU, nu, pGUm);

    if (nb <= 0) {
        G_out = block_dot_ptr(pUc, nu, pKUc, nu, n, /*sym=*/true, tbuf);
        return;
    }

    // Pass 1
    Eigen::MatrixXd C1 = block_dot_ptr(pKB, nb, pUc, nu, n, /*sym=*/false, tbuf);
    block_lincomb(pB,  nb, C1, nu, pUm,  n, /*subtract=*/true);
    block_lincomb(pKB, nb, C1, nu, pKUm, n, /*subtract=*/true);
    block_lincomb(pGB, nb, C1, nu, pGUm, n, /*subtract=*/true);

    // Post-pass-1 Gram matrix (reused by SVQB if Pass 2 is skipped)
    G_out = block_dot_ptr(pUc, nu, pKUc, nu, n, /*sym=*/true, tbuf);

    // Selective DGKS 2nd pass: run only if any column lost > 1/3 of its K-norm^2
    bool need2 = false;
    for (int j = 0; j < nu; j++) {
        const double c2 = C1.col(j).squaredNorm();
        if (c2 > 0.0 && c2 > 0.5 * std::max(G_out(j, j), 0.0)) {
            need2 = true;
            break;
        }
    }
    if (need2) {
        Eigen::MatrixXd C2 = block_dot_ptr(pKB, nb, pUc, nu, n, /*sym=*/false, tbuf);
        block_lincomb(pB,  nb, C2, nu, pUm,  n, /*subtract=*/true);
        block_lincomb(pKB, nb, C2, nu, pKUm, n, /*subtract=*/true);
        block_lincomb(pGB, nb, C2, nu, pGUm, n, /*subtract=*/true);
        G_out = block_dot_ptr(pUc, nu, pKUc, nu, n, /*sym=*/true, tbuf);
    }
}

// Deterministic pseudo-random feasible starting vector (index-hashed, reproducible across runs/thread counts).
void fill_random_vec(double *pv, int n, uint64_t seed_id, const ConstraintProj &proj)
{
    const char *pf = proj.fixed.data();
    const uint64_t salt = (seed_id + 1ULL) * 0x9E3779B97F4A7C15ULL;
    bk_vfor(n, [=](std::ptrdiff_t i) {
        if (pf[i]) { pv[i] = 0.0; return; }
        uint64_t z = ((uint64_t)i + 1ULL) * 0xBF58476D1CE4E5B9ULL ^ salt;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        pv[i] = (double)(z >> 11) * (1.0 / 9007199254740992.0) - 0.5;
    });
    proj.project_primal(pv);
}
void fill_random_vec(Vec &v, uint64_t seed_id, const ConstraintProj &proj) { fill_random_vec(v.data(), (int)v.size(), seed_id, proj); }

// Where a part that K alone does not hold (only its equations do) gets springs for the factor: three nodes far apart, for each body
// with a rigid motion that no held dof stops. The factor is a preconditioner in the space of the equations, so all that the
// springs cost is a few more iterations; without them the pivots of the free motions are nothing but rounding.
std::vector<char> spring_nodes(const Model &m)
{
    const int nq = m.nq_nodes;
    std::vector<char> on;
    std::vector<int> up((size_t)nq);
    for (int p = 0; p < nq; p++) up[(size_t)p] = p;
    auto root = [&](int p) {
        while (up[(size_t)p] != p) p = up[(size_t)p] = up[(size_t)up[(size_t)p]];
        return p;
    };
    for (size_t e = 0; e < m.tets.size(); e += 10) {
        int a = -1;
        auto join = [&](int p) {
            const int b = root(p);
            if (a < 0) a = b;
            else if (a != b) up[(size_t)b] = a;
        };
        for (size_t k = e; k < e + 10; k++) {
            const int node = m.tets[k], p = m.qn[(size_t)node];
            if (p >= 0) { join(p); continue; }
            const Model::Slave &s = m.slaves[(size_t)m.slave_of[(size_t)node]];
            join(s.ref_q);
            join(s.rot_q);
        }
    }
    std::map<int, std::vector<int>> bodies;
    for (int p = 0; p < nq; p++) if (m.unused_q.empty() || !m.unused_q[(size_t)p]) bodies[root(p)].push_back(p);
    typedef Eigen::Vector3d V3;
    auto X = [&](int p) { return V3(Eigen::Map<const V3>(&m.X[3 * (size_t)m.keep[(size_t)p]])); };
    auto farthest = [&](const std::vector<int> &nd, auto &&d2) {
        int best = nd[0];
        double most = -1.0;
        for (int p : nd) if (const double d = d2(X(p)); d > most) { most = d; best = p; }
        return best;
    };
    for (const auto &kv : bodies) {
        std::vector<int> nd;
        for (int p : kv.second)
            if (!m.is_rot[(size_t)p] && !(m.fixed[3 * (size_t)p] && m.fixed[3 * (size_t)p + 1] && m.fixed[3 * (size_t)p + 2])) nd.push_back(p);
        if (nd.empty()) continue;
        V3 mid = V3::Zero();
        for (int p : nd) mid += X(p) / (double)nd.size();
        const V3 xa = X(farthest(nd, [&](const V3 &x) { return (x - mid).squaredNorm(); }));
        const double size = (xa - mid).norm();
        if (!(size > 0.0)) continue;
        Eigen::Matrix<double, 6, 6> G = Eigen::Matrix<double, 6, 6>::Zero(); // of the rigid motions at the held dofs
        for (int p : kv.second)
            for (int i = 0; i < 3; i++) {
                if (!m.fixed[3 * (size_t)p + (size_t)i]) continue;
                Eigen::Matrix<double, 6, 1> r = Eigen::Matrix<double, 6, 1>::Zero();
                if (m.is_rot[(size_t)p]) r[3 + i] = 1.0;
                else {
                    r[i] = 1.0;
                    r.tail<3>() = ((X(p) - mid) / size).cross(V3::Unit(i));
                }
                G += r * r.transpose();
            }
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(G);
        if (es.eigenvalues()[0] > 1e-8 * es.eigenvalues()[5]) continue;
        const int b = farthest(nd, [&](const V3 &x) { return (x - xa).squaredNorm(); });
        const V3 u = X(b) - xa;
        on.resize((size_t)nq, 0);
        on[(size_t)farthest(nd, [&](const V3 &x) { return (x - mid).squaredNorm(); })] = 1;
        on[(size_t)b] = 1;
        on[(size_t)farthest(nd, [&](const V3 &x) { return (x - xa).cross(u).squaredNorm(); })] = 1;
    }
    return on;
}

// The stiffness itself, assembled and factored: for a part whose factor is cheap (thin or slender, where the hierarchy is a
// bad one: hundreds of iterations for the preload, and modes that are still far off at the iteration limit). In single
// precision where that works out: half the memory to read per solve, and the iteration around it is in double anyway.
struct StiffChol : LinOp {
    static int max_dofs() { return (int)env_num("FS_BUCKLE_CHOL_DOFS", 600000); }
    static constexpr double max_bytes = 3e9;
    SpChol<float> Lf;
    SpChol<double> Ld;
    bool single = true;
    mutable SpChol<float>::Work wf;
    mutable SpChol<double>::Work wd;
    std::string note;
    std::vector<char> springs; // see spring_nodes; empty: K is regular
    // With springs every solve meets the equations: x = M (b - C' l), M the inverse of the factor, l = S^-1 C M b, S = C M C'. A
    // spring k at a dof is a row as well, which takes its force out again: 1 / k comes off the diagonal of S.
    // With more rows than this S is too large: then the iteration around the factor has to undo the springs.
    static int max_rows() { return (int)env_num("FS_BUCKLE_CHOL_ROWS", 3000); }
    Rows C;
    Eigen::MatrixXd Sinv;

    static CholTeam team() { return fsspin::threads() > 1 ? CholTeam::spin : CholTeam::omp; }
    static int threads() { return fsspin::threads() > 1 ? fsspin::threads() : omp_get_max_threads(); }

    // The symbolic part: what the factor costs is known after it. Null: too large.
    static std::unique_ptr<StiffChol> plan(const Model &m)
    {
        if (m.nq() > max_dofs()) return nullptr;
        const double t0 = now_sec();
        auto c = std::make_unique<StiffChol>();
        if (!m.C.empty()) c->springs = spring_nodes(m);
        c->K.pattern(m, team(), threads());
        const double t1 = now_sec();
        c->single = env_num("FS_BUCKLE_CHOL_DOUBLE", 0) == 0;
        c->analyze(c->Lf);
        const double nnz = (double)c->Lf.nnz();
        if (env_num("FS_BUCKLE_PROF", 0) != 0)
            std::fprintf(stderr, "bprof[factor]: n=%d nnz(L)=%.1fM flops=%.1fG, factor way %.2f s of %d threads | pattern=%.1f analyze=%.1f ms\n", m.nq(), 1e-6 * nnz, 1e-9 * c->Lf.flops(), c->cost() / threads(), threads(), 1e3 * (t1 - t0), 1e3 * (now_sec() - t1));
        if (nnz * sizeof(double) > max_bytes) return nullptr;
        return c;
    }
    // Seconds of one thread for the factor and a run with it, from counts alone, so that a part goes the same way in every run:
    // the factor, the preload and about 70 solves, and what the modes do with vectors. Fitted on four parts of 150,000 nodes
    // (within 10 %). Assembly and analysis are not in it: they are done when this is known.
    double cost() const { return Lf.flops() / 55e9 + 24e-9 * (double)Lf.nnz() + 11e-6 * size(); }
    // false: K is singular, also with the springs of a part that only its equations hold.
    bool factor(const Model &m)
    {
        const double t0 = now_sec(), fl = Lf.flops(), nnz = (double)Lf.nnz();
        // The rows of K are made when their front is assembled: held at once they would take about half the memory of the factor.
        const NodeMat::Rows of(K, m, team(), threads());
        const double one = m.mu > 0.0 ? m.mu : 1.0; // the rows of held dofs stand alone, any value will do
        std::vector<double> k_of(springs.empty() ? 0 : (size_t)m.nq(), 0.0); // of the springs
        const std::function<void(int, double *, int *)> rows = [&](int b, double *v, int *room) {
            of.row(b, v, room, one);
            if (springs.empty() || !springs[(size_t)b]) return;
            const size_t wide = 3 * (size_t)(K.bp[(size_t)b + 1] - K.bp[(size_t)b]); // the node itself comes first
            for (size_t i = 0; i < 3; i++) {
                if (m.fixed[3 * (size_t)b + i]) continue;
                k_of[3 * (size_t)b + i] = v[wide * i + i];
                v[wide * i + i] *= 2.0;
            }
        };
        const double t1 = now_sec();
        // Rounding can hide that K is singular: a pivot that should be zero comes out as a small positive number
        const auto loose = [&](const auto &L, double least) {
            if (m.C.empty()) return false;
            for (float v : L.pivots()) if (!(v > least)) return true;
            return false;
        };
        if (single && (!factor(Lf, rows) || loose(Lf, 1e-5))) single = false;
        if (!single) {
            Lf = SpChol<float>();
            analyze(Ld);
            if (!factor(Ld, rows) || loose(Ld, 1e-12)) return false;
        }
        K = NodeMat();
        if (!springs.empty()) meet_rows(m, k_of);
        if (env_num("FS_BUCKLE_PROF", 0) != 0) std::fprintf(stderr, "bprof[factor]: %s, values=%.1f factor=%.1f ms\n", single ? "single" : "double", 1e3 * (t1 - t0), 1e3 * (now_sec() - t1));
        char b[160];
        std::snprintf(b, sizeof(b), "direct factor: %d dofs, %.1f M entries, %.1f Gflop, %s\n", m.nq(), 1e-6 * nnz, 1e-9 * fl, single ? "single" : "double");
        note = b;
        return true;
    }
    void meet_rows(const Model &m, const std::vector<double> &k_of)
    {
        std::vector<double> less;
        for (const auto &r : m.C) {
            C.emplace_back();
            for (const auto &t : r) if (!m.fixed[(size_t)t.first]) C.back().push_back(t);
            less.push_back(0.0);
        }
        for (int i = 0; i < m.nq(); i++) if (k_of[(size_t)i] > 0.0) { C.push_back({{i, 1.0}}); less.push_back(1.0 / k_of[(size_t)i]); }
        const int nr = (int)C.size(), n = m.nq();
        if (nr > max_rows()) { C.clear(); return; }
        Eigen::MatrixXd S(nr, nr);
        std::vector<Vec> b(16, Vec((size_t)n + 8, 0.0)), x(16, Vec((size_t)n + 8, 0.0));
        for (int j0 = 0; j0 < nr; j0 += 16) {
            const int k = std::min(16, nr - j0);
            const double *pb[16];
            double *px[16];
            for (int j = 0; j < k; j++) {
                for (const auto &t : C[(size_t)(j0 + j)]) b[(size_t)j][(size_t)t.first] += t.second;
                pb[j] = b[(size_t)j].data();
                px[j] = x[(size_t)j].data();
            }
            plain(k, pb, px);
            for (int j = 0; j < k; j++) {
                Eigen::VectorXd y;
                rows_apply(C, px[j], y);
                S.col(j0 + j) = y;
                for (const auto &t : C[(size_t)(j0 + j)]) b[(size_t)j][(size_t)t.first] = 0.0;
            }
        }
        S = (0.5 * (S + S.transpose())).eval();
        for (int i = 0; i < nr; i++) S(i, i) -= less[(size_t)i];
        Sinv = S.partialPivLu().inverse();
        if (!Sinv.allFinite()) C.clear();
    }
    // Null: too large or singular.
    static std::unique_ptr<StiffChol> make(const Model &m)
    {
        auto c = plan(m);
        if (c && !c->factor(m)) c.reset();
        return c;
    }
    NodeMat K; // empty once it is factored
    template <class T> void analyze(SpChol<T> &L) { L.analyze(K.nb, K.first.data(), K.bp.data(), K.bc.data(), team(), threads()); }
    template <class T> bool factor(SpChol<T> &L, const typename SpChol<T>::Rows &rows) { return L.factor(K.first.data(), K.bp.data(), K.bc.data(), rows, 0.0, team(), threads()); }
    int size() const override { return single ? Lf.size() : Ld.size(); }
    void apply(const Vec &x, Vec &y) const override
    {
        y.resize(x.size());
        const double *px = x.data();
        double *py = y.data();
        solve_columns(1, &px, &py);
    }
    typedef std::function<bool(int, int, const double *)> Look; // see SpChol::solve_columns
    void solve_columns(int nv, const double *const *x, double *const *y, const Look &look = {}) const
    {
        if (C.empty()) { plain(nv, x, y, look); return; }
        std::vector<Vec> b((size_t)nv);
        std::vector<const double *> pb((size_t)nv);
        std::vector<double *> pt((size_t)nv);
        for (int v = 0; v < nv; v++) {
            b[(size_t)v].assign(x[v], x[v] + size());
            pb[(size_t)v] = pt[(size_t)v] = b[(size_t)v].data();
        }
        std::vector<Vec> t((size_t)nv, Vec((size_t)size()));
        for (int v = 0; v < nv; v++) pt[(size_t)v] = t[(size_t)v].data();
        plain(nv, pb.data(), pt.data());
        for (int v = 0; v < nv; v++) {
            Eigen::VectorXd g;
            rows_apply(C, pt[(size_t)v], g);
            rows_add_t(C, Sinv * g, -1.0, b[(size_t)v].data());
        }
        plain(nv, pb.data(), y, look);
    }
    void plain(int nv, const double *const *x, double *const *y, const Look &look = {}) const // without the rows
    {
        if (single) Lf.solve_columns(nv, x, y, wf, team(), threads(), look);
        else Ld.solve_columns(nv, x, y, wd, team(), threads(), look);
    }
    void apply_block(int nv, const Vec *X, Vec *Y) const // up to 16 columns share a pass over the factor
    {
        std::vector<const double *> x((size_t)nv);
        std::vector<double *> y((size_t)nv);
        for (int v = 0; v < nv; v++) { x[(size_t)v] = X[v].data(); y[(size_t)v] = Y[v].data(); }
        solve_columns(nv, x.data(), y.data());
    }
};

// Does every body only move in u, without a strain? Such a mode is no buckling: its factor is what rounding leaves of the stiffness.
bool only_moves(const Model &m, const Vec &u)
{
    typedef Eigen::Matrix<double, 6, 1> V6;
    typedef Eigen::Matrix<double, 6, 6> M6;
    const int nn = m.n_nodes;
    std::vector<int> up((size_t)nn);
    std::iota(up.begin(), up.end(), 0);
    auto root = [&](int a) { while (up[(size_t)a] != a) a = up[(size_t)a] = up[(size_t)up[(size_t)a]]; return a; };
    std::vector<char> used((size_t)nn, 0);
    for (size_t k = 0; k < m.tets.size(); k++) {
        const int a = root(m.tets[k - k % 10]), b = root(m.tets[k]);
        if (a != b) up[(size_t)std::max(a, b)] = std::min(a, b);
        used[(size_t)m.tets[k]] = 1;
    }
    struct Body { Eigen::Vector3d mid = Eigen::Vector3d::Zero(); double n = 0, far = 0; M6 G = M6::Zero(); V6 g = V6::Zero(); };
    std::map<int, Body> bodies;
    const auto X = [&](int p) { return Eigen::Map<const Eigen::Vector3d>(&m.X[3 * (size_t)p]); };
    const auto each = [&](auto &&f) { for (int p = 0; p < nn; p++) if (used[(size_t)p]) f(p, bodies[root(p)]); };
    each([&](int p, Body &b) { b.mid += X(p); b.n++; });
    for (auto &b : bodies) b.second.mid /= b.second.n;
    each([&](int p, Body &b) { b.far = std::max(b.far, (X(p) - b.mid).norm()); });
    const auto row = [&](int p, const Body &b, int i) {
        V6 r;
        r << Eigen::Vector3d::Unit(i), ((X(p) - b.mid) / b.far).cross(Eigen::Vector3d::Unit(i));
        return r;
    };
    each([&](int p, Body &b) { for (int i = 0; i < 3; i++) { const V6 r = row(p, b, i); b.G += r * r.transpose(); b.g += u[3 * (size_t)p + (size_t)i] * r; } });
    for (auto &b : bodies) b.second.g = b.second.G.ldlt().solve(b.second.g).eval();
    double all = 0.0, rest = 0.0;
    each([&](int p, Body &b) {
        for (int i = 0; i < 3; i++) {
            const double v = u[3 * (size_t)p + (size_t)i], d = v - row(p, b, i).dot(b.g);
            all += v * v;
            rest += d * d;
        }
    });
    return rest <= 1e-10 * all;
}

// Without its factor nothing puts springs on a part that only its equations hold, and the iteration does not get through: say why.
void fail_unsprung(const Model &m, bool factored)
{
    if (!factored && !m.C.empty() && !spring_nodes(m).empty())
        fail("only equations hold the part, and it is too large to buckle that way (" + std::to_string(m.nq()) + " unknowns, up to " + std::to_string(StiffChol::max_dofs())
             + " work): add a support that holds it in every direction, or mesh it coarser");
}

// Generic block-batched K-orthonormal LOBPCG solving:
//   G_op * phi = theta * K_op * phi   (largest algebraic positive theta > 0; G_op is typically -K_G or +K_G).
struct LobpcgOut {
    std::vector<double> theta;     // converged largest positive theta (descending)
    std::vector<Vec> X;            // K-orthonormal eigenvectors (size = m_block, top nev converged)
    std::vector<double> res;       // scale-invariant residual sqrt(r' M r) / |theta| for each mode
    std::vector<double> stop;      // direct path: the residual at which each mode counts as found
    int iters = 0;
    bool stalled = false;          // stopped: nothing came closer for `patience` iterations
};

// The modes a device found, in the best combination: X'K X = 1, X'G X = diag(theta). Returns how far off its thetas were.
// norm2(r): r' M r with the preconditioner of the CPU. The errors of the first nev modes are measured again with it: the device
// measures with its own preconditioner, and a bad one hides what it cannot correct.
template <class ApplyKBlock, class ApplyGBlock, class Norm2>
double weigh(BuckleDevOut &d, LobpcgOut &f, int n, int nev, ApplyKBlock &&apply_K_block, ApplyGBlock &&apply_G_block, Norm2 &&norm2)
{
    const int k = (int)d.X.size();
    std::vector<Vec> KX((size_t)k), GX((size_t)k);
    for (int j = 0; j < k; j++) { ensure_pad(d.X[(size_t)j], n); prep_vec(KX[(size_t)j], n); prep_vec(GX[(size_t)j], n); }
    apply_K_block(k, d.X.data(), KX.data());
    apply_G_block(k, d.X.data(), GX.data());
    std::vector<const double *> px((size_t)k), pk((size_t)k), pg((size_t)k);
    fill_cptr(d.X, k, px.data()); fill_cptr(KX, k, pk.data()); fill_cptr(GX, k, pg.data());
    std::vector<double> buf;
    Eigen::MatrixXd B = block_dot_ptr(px.data(), k, pk.data(), k, n, true, buf), H = block_dot_ptr(px.data(), k, pg.data(), k, n, true, buf);
    f.iters = d.iters;
    f.stalled = d.stalled;
    f.res = d.res;
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (H + H.transpose()), 0.5 * (B + B.transpose()));
    if (es.info() != Eigen::Success || !es.eigenvectors().allFinite()) { f.X = std::move(d.X); f.theta = d.theta; return 1e300; }
    const Eigen::MatrixXd U = es.eigenvectors().rowwise().reverse();
    double off = 0.0;
    for (int j = 0; j < k; j++) {
        f.theta.push_back(es.eigenvalues()(k - 1 - j));
        if (j < nev && d.res[(size_t)j] < 0.1) off = std::max(off, std::fabs(f.theta.back() - d.theta[(size_t)j]) / std::max(std::fabs(f.theta.back()), 1e-30));
    }
    for (int j = 0; j < k; j++) {
        Vec v;
        prep_vec(v, n);
        double *o = v.data();
        bk_vfor(n, [&, o](std::ptrdiff_t i) { double s = 0.0; for (int c = 0; c < k; c++) s += U(c, j) * px[(size_t)c][i]; o[i] = s; });
        f.X.push_back(std::move(v));
    }
    Vec r;
    prep_vec(r, n);
    for (int j = 0; j < std::min(nev, k); j++) {
        const double t = f.theta[(size_t)j];
        double *o = r.data();
        bk_vfor(n, [&, o, t](std::ptrdiff_t i) { double s = 0.0; for (int c = 0; c < k; c++) s += U(c, j) * (pg[(size_t)c][i] - t * pk[(size_t)c][i]); o[i] = s; });
        const double e = norm2(r);
        f.res[(size_t)j] = std::isfinite(e) ? std::sqrt(std::fabs(e)) / std::max(std::fabs(t), 1e-30) : 1e300;
    }
    return off;
}

template <class ApplyKBlock, class ApplyGBlock>
LobpcgOut run_lobpcg(int n, int nev, int m_block,
                     ApplyKBlock &&apply_K_block,
                     ApplyGBlock &&apply_G_block,
                     const LinOp &M_precond,
                     const ConstraintProj &proj,
                     std::vector<Vec> X0,
                     double tol, int max_iters, bool verbose, const char *label,
                     double floor = 0.0) // a mode that stays below this theta even with its error is not wanted: it need not converge
{
    LobpcgOut out;
    if (nev <= 0 || n <= 0) return out;
    const bool prof = (env_num("FS_BUCKLE_PROF", 0) != 0);
    double tp_init = 0, tp_pre = 0, tp_K = 0, tp_G = 0, tp_oW = 0, tp_rrH = 0, tp_rrU = 0;
    int cnt_reW = 0, cnt_M = 0, cnt_fb = 0;
    double tp0 = prof ? now_sec() : 0.0;
    int n_free = 0;
    for (char c : proj.fixed) if (!c) n_free++;
    const int max_dim = std::max(1, n_free - (int)proj.C.size());
    m_block = std::min(m_block, max_dim);
    nev = std::min(nev, m_block);

    // Prepare initial block X (pad with deterministic random vectors if needed; ensure capacity > n for AVX2 gathers)
    std::vector<Vec> X = std::move(X0);
    if ((int)X.size() > m_block) X.resize((size_t)m_block);
    for (auto &v : X) {
        ensure_pad(v, n);
        proj.project_primal(v);
    }
    uint64_t rng_id = 0;
    while ((int)X.size() < m_block) {
        Vec v;
        prep_vec(v, n);
        fill_random_vec(v, rng_id++, proj);
        X.push_back(std::move(v));
    }

    // No Tmp pool: the block transforms run in place (block_lincomb inplace) and the residuals live in KW.
    std::vector<Vec> KX((size_t)m_block), GX((size_t)m_block);
    for (int j = 0; j < m_block; j++) {
        prep_vec(KX[(size_t)j], n);
        prep_vec(GX[(size_t)j], n);
    }
    std::vector<double> dot_tbuf;

    apply_K_block(m_block, X.data(), KX.data());
    apply_G_block(m_block, X.data(), GX.data());

    // Initial K-orthonormalization + Rayleigh-Ritz (fused single vector transform when full-rank on first try)
    Eigen::VectorXd theta;
    int mb = 0;
    {
        std::vector<const double *> pIn((size_t)m_block), pKIn((size_t)m_block), pGIn((size_t)m_block);
        fill_cptr(X, m_block, pIn.data());
        fill_cptr(KX, m_block, pKIn.data());
        fill_cptr(GX, m_block, pGIn.data());
        Eigen::MatrixXd B0 = block_dot_ptr(pIn.data(), m_block, pKIn.data(), m_block, n, /*sym=*/true, dot_tbuf);
        B0 = 0.5 * (B0 + B0.transpose());
        Eigen::VectorXd d;
        const std::vector<int> alive = gram_scale(B0, d);
        bool fused_ok = false;
        if ((int)alive.size() == m_block) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esB(scaled_gram(B0, d, alive));
            if (esB.info() == Eigen::Success) {
                const auto &ev = esB.eigenvalues();
                const double lmax = ev(m_block - 1);
                if (lmax > 0.0 && ev(0) > 1e-6 * lmax) {
                    Eigen::MatrixXd T(m_block, m_block);
                    for (int j = 0; j < m_block; j++) {
                        const double invs = 1.0 / std::sqrt(ev(j));
                        for (int i = 0; i < m_block; i++) T(i, j) = d(i) * esB.eigenvectors()(i, j) * invs;
                    }
                    Eigen::MatrixXd H0 = block_dot_ptr(pIn.data(), m_block, pGIn.data(), m_block, n, /*sym=*/true, dot_tbuf);
                    H0 = 0.5 * (H0 + H0.transpose());
                    Eigen::MatrixXd Ht = T.transpose() * H0 * T;
                    Ht = 0.5 * (Ht + Ht.transpose());
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esH(Ht);
                    if (esH.info() == Eigen::Success) {
                        mb = m_block;
                        theta.resize(mb);
                        Eigen::MatrixXd V(mb, mb);
                        for (int j = 0; j < mb; j++) {
                            const int src = mb - 1 - j;
                            theta(j) = esH.eigenvalues()(src);
                            V.col(j) = esH.eigenvectors().col(src);
                        }
                        rotate3(X, KX, GX, T * V, n);
                        fused_ok = true;
                    }
                }
            }
        }
        if (!fused_ok) {
            mb = svqb_k_ortho_pool(X, KX, GX, m_block, n, 1e-12, dot_tbuf, &B0);
            for (int tries = 0; mb < m_block && tries < 3; tries++) {
                const int need = m_block - mb;
                std::vector<Vec> add((size_t)need), Kadd((size_t)need), Gadd((size_t)need);
                for (int j = 0; j < need; j++) {
                    prep_vec(add[(size_t)j], n);
                    prep_vec(Kadd[(size_t)j], n);
                    prep_vec(Gadd[(size_t)j], n);
                    fill_random_vec(add[(size_t)j], 1000ULL + rng_id++, proj);
                }
                apply_K_block(need, add.data(), Kadd.data());
                apply_G_block(need, add.data(), Gadd.data());
                std::vector<const double *> pX0((size_t)mb), pKX0((size_t)mb), pGX0((size_t)mb);
                fill_cptr(X, mb, pX0.data());
                fill_cptr(KX, mb, pKX0.data());
                fill_cptr(GX, mb, pGX0.data());
                Eigen::MatrixXd Gadd_gram;
                dgks_k_ortho_against(pX0.data(), pKX0.data(), pGX0.data(), mb, add, Kadd, Gadd, need, n, dot_tbuf, Gadd_gram);
                int nadd = svqb_k_ortho_pool(add, Kadd, Gadd, need, n, 1e-12, dot_tbuf, &Gadd_gram);
                for (int j = 0; j < nadd; j++) {
                    X[(size_t)(mb + j)].swap(add[(size_t)j]);
                    KX[(size_t)(mb + j)].swap(Kadd[(size_t)j]);
                    GX[(size_t)(mb + j)].swap(Gadd[(size_t)j]);
                }
                mb += nadd;
            }
            if (mb == 0) return out;
            fill_cptr(X, mb, pIn.data());
            fill_cptr(GX, mb, pGIn.data());
            Eigen::MatrixXd H = block_dot_ptr(pIn.data(), mb, pGIn.data(), mb, n, /*sym=*/true, dot_tbuf);
            H = 0.5 * (H + H.transpose());
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
            theta.resize(mb);
            Eigen::MatrixXd Y(mb, mb);
            for (int j = 0; j < mb; j++) {
                const int src = mb - 1 - j;
                theta(j) = es.eigenvalues()(src);
                Y.col(j) = es.eigenvectors().col(src);
            }
            rotate3(X, KX, GX, Y, n);
        }
    }
    if (mb == 0) return out;
    X.resize((size_t)mb);
    KX.resize((size_t)mb);
    GX.resize((size_t)mb);
    nev = std::min(nev, mb);

    // Preallocate ALL work pools ONCE (zero inside-loop heap allocs, capacity > n for gather-safe AVX2)
    std::vector<Vec> W((size_t)mb), KW((size_t)mb), GW((size_t)mb);
    std::vector<Vec> P((size_t)mb), KP((size_t)mb), GP((size_t)mb);
    for (int j = 0; j < mb; j++) {
        prep_vec(W[(size_t)j], n);  prep_vec(KW[(size_t)j], n); prep_vec(GW[(size_t)j], n);
        prep_vec(P[(size_t)j], n);  prep_vec(KP[(size_t)j], n); prep_vec(GP[(size_t)j], n);
    }
    Vec r_buf;
    prep_vec(r_buf, n);
    std::vector<const double *> pS((size_t)(3 * mb)), pKS((size_t)(3 * mb)), pGS((size_t)(3 * mb));
    std::vector<const double *> pAll((size_t)(6 * mb)), pWptr((size_t)mb);
    std::vector<double *> pTmp((size_t)(2 * mb));

    // Tracked tiny Gram blocks for Skip-Ortho: [X, P] is kept K-orthonormal (B_XX=I, B_XP=0, B_PP=I)
    Eigen::MatrixXd H_XX = Eigen::MatrixXd::Zero(mb, mb);
    for (int j = 0; j < mb; j++) H_XX(j, j) = theta(j);
    Eigen::MatrixXd H_XP(mb, 0), H_PP(0, 0);

    int nP = 0;
    std::vector<double> eta((size_t)mb, 1e30);
    int n_lock = 0;
    const Pmg *pmg_m = dynamic_cast<const Pmg *>(&M_precond);
    const OrderedAmg *oamg_m = dynamic_cast<const OrderedAmg *>(&M_precond);
    const Amg *amg_m = dynamic_cast<const Amg *>(&M_precond);
    const StiffChol *chol_m = dynamic_cast<const StiffChol *>(&M_precond);
    std::vector<double> rMr_vec((size_t)mb, 0.0);
    if (prof) tp_init = now_sec() - tp0;
    constexpr int look_back = 4; // iterations over which the growth of a Ritz value is watched
    std::vector<Eigen::VectorXd> theta_was;
    constexpr int patience = 60; // iterations in which a pair must lock or the largest error must halve
    double best_eta = 1e300;
    int best_it = 0, best_lock = 0;

    for (int it = 0; it < max_iters; it++) {
        // 1. Evaluate residuals and apply block-batched preconditioner M on active columns [n_lock .. mb)
        double t1 = prof ? now_sec() : 0.0;
        const int na = mb - n_lock;
        if (na > 0) {
            // Compute all active residuals into KW[0..na) in ONE parallel pass (KW is free until K*W below)
            std::vector<Vec> &Rr = KW;
            std::vector<const double *> gx_p((size_t)na), kx_p((size_t)na);
            std::vector<double *> rb_p((size_t)na);
            std::vector<double> th_v((size_t)na);
            const double **gxp = gx_p.data(), **kxp = kx_p.data();
            double **rbp = rb_p.data(), *thp = th_v.data();
            for (int a = 0; a < na; a++) {
                const int j = n_lock + a;
                gxp[a] = GX[(size_t)j].data();
                kxp[a] = KX[(size_t)j].data();
                rbp[a] = Rr[(size_t)a].data();
                thp[a] = theta(j);
            }
            auto rwork = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (int a = 0; a < na; a++) {
                    const double *gx = gxp[a], *kx = kxp[a];
                    double *rb = rbp[a];
                    const double th = thp[a];
                    for (std::ptrdiff_t i = lo; i < hi; i++) rb[i] = gx[i] - th * kx[i];
                }
            };
            if (fsspin::threads() > 1 && n >= 2048) fsspin::prange(n, rwork);
            else if (n > FS_PAR_MIN && omp_get_max_threads() > 1) {
#pragma omp parallel for schedule(static)
                for (int a = 0; a < na; a++) {
                    const double *gx = gxp[a], *kx = kxp[a];
                    double *rb = rbp[a];
                    const double th = thp[a];
                    for (int i = 0; i < n; i++) rb[i] = gx[i] - th * kx[i];
                }
            } else {
                rwork(0, n);
            }
            for (int a = 0; a < na; a++) proj.project_dual(Rr[(size_t)a]);

            bool got_rMr = false;
            if (pmg_m) {
                if (proj.mode == ConstraintProj::Plain) {
                    pmg_m->apply_block(na, Rr.data(), W.data(), rMr_vec.data());
                    for (int a = 0; a < na; a++) proj.mask_fixed(W[(size_t)a]);
                    got_rMr = true;
                } else {
                    pmg_m->apply_block(na, Rr.data(), W.data(), nullptr);
                    for (int a = 0; a < na; a++) proj.project_primal(W[(size_t)a]);
                }
            } else {
                if (oamg_m) oamg_m->apply_block(na, Rr.data(), W.data());
                else if (amg_m) amg_m->apply_block(na, Rr.data(), W.data());
                else if (chol_m) chol_m->apply_block(na, Rr.data(), W.data());
                else for (int a = 0; a < na; a++) M_precond.apply(Rr[(size_t)a], W[(size_t)a]);
                for (int a = 0; a < na; a++) proj.project_primal(W[(size_t)a]);
            }

            if (!got_rMr) {
                for (int a = 0; a < na; a++) rMr_vec[(size_t)a] = blas::dot(Rr[(size_t)a], W[(size_t)a]);
            }

            // Scale-invariant residual norm sqrt(r^T M r) / |theta|.
            // Never clamp non-positive/non-finite r^T M r on a nonzero residual to 0 (prevents false convergence/locking).
            for (int a = 0; a < na; a++) {
                const int j = n_lock + a;
                double rMr = rMr_vec[(size_t)a];
                if (!(rMr > 0.0) || !std::isfinite(rMr)) {
                    const double rr = blas::dot(Rr[(size_t)a], Rr[(size_t)a]);
                    if (rr == 0.0) {
                        rMr = 0.0;
                    } else {
                        const double ww = blas::dot(W[(size_t)a], W[(size_t)a]);
                        rMr = (std::isfinite(rr) && std::isfinite(ww) && ww > 0.0)
                                  ? std::sqrt(rr * ww)
                                  : (std::isfinite(rr) ? rr : 1e60);
                    }
                }
                const double denom = std::max(std::fabs(theta(j)), 1e-30);
                eta[(size_t)j] = std::sqrt(rMr) / denom;
            }
        }
        if (prof) tp_pre += now_sec() - t1;

        // Check convergence on target modes [0..nev) (note: locked modes already converged)
        bool all_conv = true;
        double max_eta = 0.0;
        // Below the floor: neither the error bound of the Ritz value nor its growth reaches it (theta grows from step to step).
        auto below_floor = [&](int j) {
            if (!(floor > 0.0) || it < look_back) return false;
            const double th = theta(j), up = th - theta_was[(size_t)(it - look_back)](j);
            return th + std::max(3.0 * eta[(size_t)j] * std::max(std::fabs(th), 1e-30), 10.0 * std::fabs(up)) < floor;
        };
        if (floor > 0.0) theta_was.push_back(theta);
        for (int j = 0; j < nev; j++) {
            if (below_floor(j)) continue;
            if (!(theta(j) <= 0.0)) max_eta = std::max(max_eta, eta[(size_t)j]);
            if (eta[(size_t)j] > tol) all_conv = false;
        }
        if (verbose) {
            std::fprintf(stderr, "  [%s] it=%2d lock=%d/%d max_eta=%.2e th0=%.6e",
                         label, it, n_lock, nev, max_eta, theta(0));
            if (nev > 1) std::fprintf(stderr, " th%d=%.6e", nev - 1, theta(nev - 1));
            std::fprintf(stderr, "\n");
        }
        if (all_conv) {
            out.iters = it;
            break;
        }
        if (n_lock > best_lock || max_eta < 0.5 * best_eta) {
            best_lock = n_lock;
            best_eta = max_eta;
            best_it = it;
        } else if (it - best_it >= patience) {
            out.iters = it;
            out.stalled = true;
            break;
        }

        // Arbitrary-column hard/soft locking: any target mode j in [n_lock .. nev) with eta <= lock_thresh
        // (once Ritz ordering is settled, or at prefix) swaps into the locked prefix [0 .. n_lock) in O(1).
        const double lock_thresh = 0.25 * tol;
        bool order_settled = true;
        for (int k = n_lock; k < nev; k++) {
            if (!(theta(k) > 0.0) || eta[(size_t)k] > 5e-2) { order_settled = false; break; }
        }
        int new_lock = n_lock;
        for (int j = n_lock; j < nev; j++) {
            if (theta(j) > 0.0 && eta[(size_t)j] <= lock_thresh && (j == new_lock || order_settled)) {
                if (j != new_lock) {
                    X[(size_t)j].swap(X[(size_t)new_lock]);
                    KX[(size_t)j].swap(KX[(size_t)new_lock]);
                    GX[(size_t)j].swap(GX[(size_t)new_lock]);
                    std::swap(theta(j), theta(new_lock));
                    std::swap(eta[(size_t)j], eta[(size_t)new_lock]);
                    H_XX.row(j).swap(H_XX.row(new_lock));
                    H_XX.col(j).swap(H_XX.col(new_lock));
                    if (nP > 0) H_XP.row(j).swap(H_XP.row(new_lock));
                    W[(size_t)(j - n_lock)].swap(W[(size_t)(new_lock - n_lock)]);
                }
                new_lock++;
            }
        }
        int nW_raw = na;
        if (new_lock > n_lock) {
            const int drop = new_lock - n_lock;
            std::rotate(W.begin(), W.begin() + drop, W.begin() + na);
            n_lock = new_lock;
            nW_raw = na - drop;
        }
        const int nA = mb - n_lock;
        if (nW_raw == 0 || nA == 0) { out.iters = it; break; }

        // 2. Block-batched K*W and G*W
        if (prof) t1 = now_sec();
        apply_K_block(nW_raw, W.data(), KW.data());
        if (prof) { double t2 = now_sec(); tp_K += t2 - t1; t1 = t2; }
        apply_G_block(nW_raw, W.data(), GW.data());
        if (prof) { double t2 = now_sec(); tp_G += t2 - t1; t1 = t2; }

        // 3. Skip-Ortho (Duersch-Shao-Yang-Gu 2018): single fused dot pass of [KX,KP,KW,GX,GP,GW]^T * W (zero vector writes!)
        const int n_xp = mb + nP;
        const int n_all_half = n_xp + nW_raw;
        fill_cptr(KX, mb, pAll.data());
        fill_cptr(KP, nP, pAll.data() + mb);
        fill_cptr(KW, nW_raw, pAll.data() + n_xp);
        fill_cptr(GX, mb, pAll.data() + n_all_half);
        fill_cptr(GP, nP, pAll.data() + n_all_half + mb);
        fill_cptr(GW, nW_raw, pAll.data() + n_all_half + n_xp);
        fill_cptr(W, nW_raw, pWptr.data());

        Eigen::MatrixXd D = block_dot_ptr(pAll.data(), 2 * n_all_half, pWptr.data(), nW_raw, n, /*sym=*/false, dot_tbuf);
        Eigen::MatrixXd B_XW = D.block(0, 0, mb, nW_raw);
        Eigen::MatrixXd B_PW = D.block(mb, 0, nP, nW_raw);
        Eigen::MatrixXd B_WW = D.block(n_xp, 0, nW_raw, nW_raw);
        B_WW = 0.5 * (B_WW + B_WW.transpose());
        Eigen::MatrixXd H_XW = D.block(n_all_half, 0, mb, nW_raw);
        Eigen::MatrixXd H_PW = D.block(n_all_half + mb, 0, nP, nW_raw);
        Eigen::MatrixXd H_WW = D.block(n_all_half + n_xp, 0, nW_raw, nW_raw);
        H_WW = 0.5 * (H_WW + H_WW.transpose());

        // Check Schur-complement conditioning B_{W_perp} = B_WW - B_XW^T B_XW - B_PW^T B_PW
        Eigen::MatrixXd B_Wp = B_WW - B_XW.transpose() * B_XW;
        if (nP > 0) B_Wp.noalias() -= B_PW.transpose() * B_PW;
        B_Wp = 0.5 * (B_Wp + B_Wp.transpose());

        Eigen::VectorXd dw;
        const std::vector<int> alive_w = gram_scale(B_WW, dw);

        bool fast_schur_ok = false;
        int rW = 0;
        int nW_cur = nW_raw;
        Eigen::MatrixXd TW;
        if ((int)alive_w.size() == nW_raw && nW_raw > 0) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esW(scaled_gram(B_Wp, dw, alive_w));
            if (esW.info() == Eigen::Success) {
                const auto &ev = esW.eigenvalues();
                if (ev(nW_raw - 1) > 0.0 && ev(0) >= 1e-4) {
                    rW = nW_raw;
                    TW.resize(nW_raw, rW);
                    for (int j = 0; j < rW; j++) {
                        const double invs = 1.0 / std::sqrt(ev(j));
                        for (int i = 0; i < nW_raw; i++) TW(i, j) = dw(i) * esW.eigenvectors()(i, j) * invs;
                    }
                    fast_schur_ok = true;
                }
            }
        }

        if (prof) { double t2 = now_sec(); tp_rrH += t2 - t1; t1 = t2; }

        if (!fast_schur_ok) {
            // Fallback: vector-space DGKS + SVQB on W against K-orthonormal [X, P]
            cnt_fb++;
            fill_cptr(X, mb, pS.data());
            fill_cptr(P, nP, pS.data() + mb);
            fill_cptr(KX, mb, pKS.data());
            fill_cptr(KP, nP, pKS.data() + mb);
            fill_cptr(GX, mb, pGS.data());
            fill_cptr(GP, nP, pGS.data() + mb);
            Eigen::MatrixXd Gw;
            dgks_k_ortho_against(pS.data(), pKS.data(), pGS.data(), n_xp, W, KW, GW, nW_raw, n, dot_tbuf, Gw);
            double condW = 1.0;
            nW_cur = svqb_k_ortho_pool(W, KW, GW, nW_raw, n, 1e-12, dot_tbuf, &Gw, &condW);
            if (nW_cur > 0 && condW > 1e4) {
                fill_cptr(W, nW_cur, pWptr.data());
                Eigen::MatrixXd chk = block_dot_ptr(pKS.data(), n_xp, pWptr.data(), nW_cur, n, /*sym=*/false, dot_tbuf);
                if (chk.cwiseAbs().maxCoeff() > 1e-10) {
                    cnt_reW++;
                    dgks_k_ortho_against(pS.data(), pKS.data(), pGS.data(), n_xp, W, KW, GW, nW_cur, n, dot_tbuf, Gw);
                    nW_cur = svqb_k_ortho_pool(W, KW, GW, nW_cur, n, 1e-12, dot_tbuf, &Gw);
                }
            }
            rW = nW_cur;
            if (rW > 0) {
                fill_cptr(GX, mb, pAll.data());
                fill_cptr(GP, nP, pAll.data() + mb);
                fill_cptr(GW, rW, pAll.data() + n_xp);
                fill_cptr(W, rW, pWptr.data());
                Eigen::MatrixXd Dh = block_dot_ptr(pAll.data(), n_xp + rW, pWptr.data(), rW, n, /*sym=*/false, dot_tbuf);
                H_XW = Dh.block(0, 0, mb, rW);
                H_PW = Dh.block(mb, 0, nP, rW);
                H_WW = Dh.block(n_xp, 0, rW, rW);
                H_WW = 0.5 * (H_WW + H_WW.transpose());
            } else {
                H_XW.resize(mb, 0);
                H_PW.resize(nP, 0);
                H_WW.resize(0, 0);
            }
            B_XW = Eigen::MatrixXd::Zero(mb, rW);
            B_PW = Eigen::MatrixXd::Zero(nP, rW);
            TW = Eigen::MatrixXd::Identity(rW, rW);
            if (prof) { double t2 = now_sec(); tp_oW += t2 - t1; t1 = t2; }
        }

        const int r_act = nA + rW + nP;
        if (r_act == nA) {
            out.iters = it + 1;
            break;
        }

        // Build exact ns x r_act orthonormalizing transform Q_act in basis S = [X(0..mb), W(0..nW_cur), P(0..nP)]
        const int ns = mb + nW_cur + nP;
        Eigen::MatrixXd Q_act = Eigen::MatrixXd::Zero(ns, r_act);
        Q_act.block(n_lock, 0, nA, nA).setIdentity();
        if (rW > 0) {
            if (fast_schur_ok) {
                Q_act.block(0, nA, mb, rW).noalias() = -B_XW * TW;
                Q_act.block(mb, nA, nW_cur, rW) = TW;
                if (nP > 0) Q_act.block(mb + nW_cur, nA, nP, rW).noalias() = -B_PW * TW;
            } else {
                Q_act.block(mb, nA, nW_cur, rW).setIdentity();
            }
        }
        if (nP > 0) Q_act.block(mb + nW_cur, nA + rW, nP, nP).setIdentity();

        // Assemble tiny ns x ns symmetric H_S and reduce H_tilde = Q_act^T H_S Q_act
        Eigen::MatrixXd H_S = Eigen::MatrixXd::Zero(ns, ns);
        H_S.block(0, 0, mb, mb) = H_XX;
        if (nW_cur > 0) {
            H_S.block(0, mb, mb, nW_cur) = H_XW;
            H_S.block(mb, 0, nW_cur, mb) = H_XW.transpose();
            H_S.block(mb, mb, nW_cur, nW_cur) = H_WW;
        }
        if (nP > 0) {
            H_S.block(0, mb + nW_cur, mb, nP) = H_XP;
            H_S.block(mb + nW_cur, 0, nP, mb) = H_XP.transpose();
            if (nW_cur > 0) {
                H_S.block(mb, mb + nW_cur, nW_cur, nP) = H_PW.transpose();
                H_S.block(mb + nW_cur, mb, nP, nW_cur) = H_PW;
            }
            H_S.block(mb + nW_cur, mb + nW_cur, nP, nP) = H_PP;
        }
        Eigen::MatrixXd H_tilde = Q_act.transpose() * H_S * Q_act;
        H_tilde = 0.5 * (H_tilde + H_tilde.transpose());

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H_tilde);
        if (es.info() != Eigen::Success) fail("the buckling modes could not be computed: check the material values, their units and the loads, then mesh the part again without very thin or flat elements");

        Eigen::MatrixXd V_X(r_act, nA);
        for (int a = 0; a < nA; a++) {
            const int src = r_act - 1 - a; // descending theta
            theta(n_lock + a) = es.eigenvalues()(src);
            V_X.col(a) = es.eigenvectors().col(src);
        }

        // Build K-orthonormal search directions P_new directly in tiny Q_act coordinates (V_P perp V_X, V_P^T V_P = I)
        const int nwp_r = rW + nP;
        Eigen::MatrixXd V_P(r_act, 0);
        int nP_new = 0;
        if (nwp_r > 0) {
            Eigen::MatrixXd V_Pr = Eigen::MatrixXd::Zero(r_act, nA);
            V_Pr.bottomRows(nwp_r) = V_X.bottomRows(nwp_r);
            // 2-pass CGS in tiny r_act-dim Euclidean space (exact K-orthogonality to X_act_new, zero cancellation!)
            V_Pr.noalias() -= V_X * (V_X.transpose() * V_Pr);
            V_Pr.noalias() -= V_X * (V_X.transpose() * V_Pr);

            Eigen::MatrixXd Gp = V_Pr.transpose() * V_Pr;
            Gp = 0.5 * (Gp + Gp.transpose());
            Eigen::VectorXd dp;
            const std::vector<int> alive_p = gram_scale(Gp, dp);
            const int kap = (int)alive_p.size();
            if (kap > 0) {
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esP(scaled_gram(Gp, dp, alive_p));
                if (esP.info() == Eigen::Success) {
                    const auto &evp = esP.eigenvalues();
                    const double lmaxp = evp(kap - 1);
                    if (lmaxp > 0.0) {
                        std::vector<int> keep_p;
                        for (int i = 0; i < kap; i++) if (evp(i) > 1e-10 * lmaxp) keep_p.push_back(i);
                        nP_new = (int)keep_p.size();
                        if (nP_new > 0) {
                            Eigen::MatrixXd Tp = Eigen::MatrixXd::Zero(nA, nP_new);
                            for (int j = 0; j < nP_new; j++) {
                                const int idx = keep_p[(size_t)j];
                                const double invs = 1.0 / std::sqrt(evp(idx));
                                for (int i = 0; i < kap; i++) Tp(alive_p[(size_t)i], j) = dp(alive_p[(size_t)i]) * esP.eigenvectors()(i, idx) * invs;
                            }
                            V_P = V_Pr * Tp;
                            // Polish V_P orthogonality against V_X in tiny space
                            V_P.noalias() -= V_X * (V_X.transpose() * V_P);
                        }
                    }
                }
            }
        }

        // Combine C_XP = Q_act * [V_X, V_P] -> ONE fused block_lincomb per triplet
        const int n_out = nA + nP_new;
        Eigen::MatrixXd C_XP(ns, n_out);
        C_XP.leftCols(nA).noalias() = Q_act * V_X;
        if (nP_new > 0) C_XP.rightCols(nP_new).noalias() = Q_act * V_P;

        // Update tracked tiny H blocks for next iteration
        Eigen::MatrixXd H_XX_new = Eigen::MatrixXd::Zero(mb, mb);
        if (n_lock > 0) {
            H_XX_new.topLeftCorner(n_lock, n_lock) = H_XX.topLeftCorner(n_lock, n_lock);
            Eigen::MatrixXd H_LA = H_S.topRows(n_lock) * C_XP.leftCols(nA);
            H_XX_new.block(0, n_lock, n_lock, nA) = H_LA;
            H_XX_new.block(n_lock, 0, nA, n_lock) = H_LA.transpose();
        }
        for (int a = 0; a < nA; a++) H_XX_new(n_lock + a, n_lock + a) = theta(n_lock + a);
        H_XX = std::move(H_XX_new);

        if (nP_new > 0) {
            H_XP.resize(mb, nP_new);
            if (n_lock > 0) H_XP.topRows(n_lock).noalias() = H_S.topRows(n_lock) * C_XP.rightCols(nP_new);
            H_XP.bottomRows(nA).noalias() = V_X.transpose() * (H_tilde * V_P);
            H_PP.noalias() = V_P.transpose() * (H_tilde * V_P);
            H_PP = 0.5 * (H_PP + H_PP.transpose());
        } else {
            H_XP.resize(mb, 0);
            H_PP.resize(0, 0);
        }

        if (prof) { double t2 = now_sec(); tp_rrH += t2 - t1; t1 = t2; }

        // Fused rrU: update X[n_lock..mb) and P[0..nP_new) in 3 total passes over S (locked X untouched!)
        fill_cptr(X, mb, pS.data());
        fill_cptr(W, nW_cur, pS.data() + mb);
        fill_cptr(P, nP, pS.data() + mb + nW_cur);

        fill_cptr(KX, mb, pKS.data());
        fill_cptr(KW, nW_cur, pKS.data() + mb);
        fill_cptr(KP, nP, pKS.data() + mb + nW_cur);

        fill_cptr(GX, mb, pGS.data());
        fill_cptr(GW, nW_cur, pGS.data() + mb);
        fill_cptr(GP, nP, pGS.data() + mb + nW_cur);

        for (int a = 0; a < nA; a++) pTmp[(size_t)a] = X[(size_t)(n_lock + a)].data();
        for (int j = 0; j < nP_new; j++) pTmp[(size_t)(nA + j)] = P[(size_t)j].data();
        block_lincomb(pS.data(), ns, C_XP, n_out, pTmp.data(), n, false, /*inplace=*/true);

        for (int a = 0; a < nA; a++) pTmp[(size_t)a] = KX[(size_t)(n_lock + a)].data();
        for (int j = 0; j < nP_new; j++) pTmp[(size_t)(nA + j)] = KP[(size_t)j].data();
        block_lincomb(pKS.data(), ns, C_XP, n_out, pTmp.data(), n, false, /*inplace=*/true);

        for (int a = 0; a < nA; a++) pTmp[(size_t)a] = GX[(size_t)(n_lock + a)].data();
        for (int j = 0; j < nP_new; j++) pTmp[(size_t)(nA + j)] = GP[(size_t)j].data();
        block_lincomb(pGS.data(), ns, C_XP, n_out, pTmp.data(), n, false, /*inplace=*/true);

        nP = nP_new;
        if (prof) tp_rrU += now_sec() - t1;

        // Periodic exact operator + Gram refresh every 30 iterations to prevent any floating-point drift
        if ((it + 1) % 30 == 0) {
            for (int j = 0; j < mb; j++) proj.project_primal(X[(size_t)j]);
            apply_K_block(mb, X.data(), KX.data());
            apply_G_block(mb, X.data(), GX.data());
            if (nP > 0) {
                for (int j = 0; j < nP; j++) proj.project_primal(P[(size_t)j]);
                apply_K_block(nP, P.data(), KP.data());
                apply_G_block(nP, P.data(), GP.data());
                fill_cptr(X, mb, pS.data());
                fill_cptr(KX, mb, pKS.data());
                fill_cptr(GX, mb, pGS.data());
                Eigen::MatrixXd Gpr;
                dgks_k_ortho_against(pS.data(), pKS.data(), pGS.data(), mb, P, KP, GP, nP, n, dot_tbuf, Gpr);
                nP = svqb_k_ortho_pool(P, KP, GP, nP, n, 1e-10, dot_tbuf, &Gpr);
            }
            fill_cptr(X, mb, pS.data());
            fill_cptr(GX, mb, pGS.data());
            H_XX = block_dot_ptr(pS.data(), mb, pGS.data(), mb, n, /*sym=*/true, dot_tbuf);
            H_XX = 0.5 * (H_XX + H_XX.transpose());
            if (nP > 0) {
                fill_cptr(P, nP, pWptr.data());
                fill_cptr(GP, nP, pAll.data());
                H_XP = block_dot_ptr(pGS.data(), mb, pWptr.data(), nP, n, /*sym=*/false, dot_tbuf);
                H_PP = block_dot_ptr(pWptr.data(), nP, pAll.data(), nP, n, /*sym=*/true, dot_tbuf);
                H_PP = 0.5 * (H_PP + H_PP.transpose());
            } else {
                H_XP.resize(mb, 0);
                H_PP.resize(0, 0);
            }
        }
        out.iters = it + 1;
    }

    // Sort modes in descending theta order (in case arbitrary-column locking locked modes out of order)
    if (n_lock > 0) {
        std::vector<int> ord((size_t)mb);
        for (int j = 0; j < mb; j++) ord[(size_t)j] = j;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return theta(a) > theta(b); });
        std::vector<Vec> X_s((size_t)mb);
        Eigen::VectorXd th_s(mb);
        std::vector<double> eta_s((size_t)mb);
        for (int j = 0; j < mb; j++) {
            const int src = ord[(size_t)j];
            X_s[(size_t)j] = std::move(X[(size_t)src]);
            th_s(j) = theta(src);
            eta_s[(size_t)j] = eta[(size_t)src];
        }
        X = std::move(X_s);
        theta = std::move(th_s);
        eta = std::move(eta_s);
    }

    if (prof) {
        std::fprintf(stderr,
            "bprof[%s]: n=%d it=%d M=%d fb=%d reW=%d | init=%.1f pre=%.1f K=%.1f G=%.1f oW=%.1f rrH=%.1f rrU=%.1f ms\n",
            label, n, out.iters, cnt_M, cnt_fb, cnt_reW,
            1e3 * tp_init, 1e3 * tp_pre, 1e3 * tp_K, 1e3 * tp_G,
            1e3 * tp_oW, 1e3 * tp_rrH, 1e3 * tp_rrU);
    }
    out.theta.resize((size_t)mb);
    out.res.resize((size_t)mb);
    for (int j = 0; j < mb; j++) {
        out.theta[(size_t)j] = theta(j);
        out.res[(size_t)j] = eta[(size_t)j];
    }
    out.X = std::move(X);
    return out;
}

// Block Davidson with a factor of K as preconditioner: G phi = theta K phi, the nev largest |theta| (both_signs) or the nev
// largest theta. The whole space is kept, so with M = K^-1 it is a block Krylov space of K^-1 G: both ends of the spectrum
// come out of one run, in a few steps. Rayleigh-Ritz uses the true K, so the error of M (single precision) costs speed only.
//   Y. Saad, Numerical Methods for Large Eigenvalue Problems, SIAM 2011, ch. 8; A. Stathopoulos, K. Wu, thick restart, 1998.
//   products(k, x, kx, gx): K x and G x of k columns, kx null: G x alone. A zero follows the last value of each x.
typedef std::function<void(int, double *const *, bool)> StartFields;
template <class Real, class Products>
LobpcgOut run_davidson(int n, int nev, bool both_signs, Products &&products, const StiffChol &M, const ConstraintProj &proj,
                       const StartFields &smooth, std::vector<Vec> &soft, double tol, int max_steps, bool verbose)
{
    LobpcgOut out;
    const bool prof = env_num("FS_BUCKLE_PROF", 0) != 0;
    double tp[5] = {0, 0, 0, 0, 0}, tl = now_sec(); // start, products, dot products, Ritz, solves
    auto lap = [&](int k) { const double t = now_sec(); tp[k] += t - tl; tl = t; };
    int n_free = 0;
    for (char c : proj.fixed) n_free += !c;
    const int max_dim = std::max(1, n_free - (int)proj.C.size());
    nev = std::min(nev, max_dim);
    const int b = std::min(max_dim, (nev + 7) / 8 * 8); // whole vectors of the solve
    const int cap = std::min(max_dim, (int)std::max(4.0 * b, std::min(12.0 * b, 1e9 / ((double)sizeof(Real) * n)))); // columns of the space

    // Of the space only its vectors V are kept, in single precision unless the caller wants more: the residual comes from products
    // of the Ritz vectors themselves, so it is a true one whatever V was rounded to, and the next correction takes the rounding
    // out with the rest of the error. The starts of the columns are spread over the sets of the caches, a kernel reads a row of
    // all of them at once.
    typedef std::vector<double *> Cols;
    const size_t pitch = (size_t)n + 1 + (8192 + 5048 - ((size_t)n + 1) % 8192) % 8192;
    NoInitVec<double> blocks(pitch * (size_t)(3 * b));
    Cols U, KU, GU;
    for (Cols *A : {&U, &KU, &GU}) for (int j = 0; j < b; j++) A->push_back(blocks.data() + pitch * (size_t)((A == &U ? 0 : A == &KU ? b : 2 * b) + j));
    std::vector<NoInitVec<Real>> store;
    std::vector<Real *> V;
    auto widen = [&](int k) { // V: room for k columns
        while ((int)V.size() < k) {
            store.emplace_back(pitch * (size_t)b);
            for (int j = 0; j < b; j++) V.push_back(store.back().data() + pitch * (size_t)j);
        }
    };
    std::vector<double> tbuf;
    auto apply = [&](int k, const Cols &x, double *const *kx, double *const *gx) {
        for (int j = 0; j < k; j++) x[(size_t)j][n] = 0.0;
        products(k, x.data(), kx, gx);
    };
    auto join = [](const Cols &A, const Cols &B, int k) { // the first k columns of both side by side
        std::vector<const double *> all(A.begin(), A.begin() + k);
        all.insert(all.end(), B.begin(), B.begin() + k);
        return all;
    };
    auto precond = [&](int k, const StiffChol::Look &look = {}) { // GU -> U
        for (int j = 0; j < k; j++) proj.project_dual(GU[(size_t)j]);
        M.solve_columns(k, GU.data(), U.data(), look);
        for (int j = 0; j < k; j++) proj.project_primal(U[(size_t)j]);
    };
    // Start: K^-1 G on smooth fields, already rich in the modes that count: the answers of K to smooth loads where the preload has
    // left them (`soft`, a power step ahead of the polynomials), with a little of a cubic so that no symmetry of the part keeps a
    // kind of mode out. On random vectors G answers with the noise of the places under high stress first.
    auto fresh = [&](const StartFields &field, uint64_t seed) {
        const int given = field ? std::min((int)soft.size(), b) : 0;
        for (int j = 0; j < given; j++) bk_vfor(n, [from = soft[(size_t)j].data(), to = KU[(size_t)j]](std::ptrdiff_t i) { to[i] = from[i]; });
        if (given > 0) field(given, KU.data(), true);
        if (field && b > given) field(b - given, KU.data() + given, false);
        for (int j = 0; j < b; j++) {
            if (field) proj.project_primal(KU[(size_t)j]);
            else fill_random_vec(KU[(size_t)j], n, seed + (uint64_t)j, proj);
        }
        apply(b, KU, nullptr, GU.data());
        precond(b);
    };
    fresh(smooth, 0);
    std::vector<Vec>().swap(soft); // needed no more
    lap(0);

    Eigen::MatrixXd H(0, 0), S(0, 0), Y; // V' G V, V' K V, Ritz vectors
    Eigen::VectorXd theta;
    std::vector<double> res;
    struct Settled { double theta, res; };
    std::vector<Settled> settled; // Ritz pairs that need no correction any more
    int nu = b, m = 0, n_again = 0, n_close = 0, n_fresh = 0, n_solves = 0;
    bool whole = false; // KU holds K times the first Ritz vectors, GU their residuals, U their corrections
    uint64_t seed = 5000;
    for (int step = 0; step < max_steps; step++) {
        // 1. The new vectors stay as they are, neither orthogonal nor of norm 1: the dense problem holds their Gram matrix. One
        // trip over the space gives all their products. Only what lies in the space for a good part is taken out of them.
        Eigen::MatrixXd C, gram, VG, UG; // V' K U, U' K U, V' G U, U' G U
        auto measure = [&](int k) {
            const Eigen::MatrixXd D = space_dot<Real>(V.data(), m, U.data(), k, join(KU, GU, k).data(), 2 * k, n, tbuf);
            C = D.topLeftCorner(m, k);
            VG = D.topRightCorner(m, k);
            gram = 0.5 * (D.bottomLeftCorner(k, k) + D.bottomLeftCorner(k, k).transpose());
            UG = 0.5 * (D.bottomRightCorner(k, k) + D.bottomRightCorner(k, k).transpose());
        };
        // H and S must belong to the vectors that V keeps: with the products of the vectors before their rounding, the Ritz values
        // are off by it and the search does not come below a residual near 1e-5.
        auto as_kept = [&](int k) {
            if (sizeof(Real) < sizeof(double)) bk_vfor((std::ptrdiff_t)n, [k, u = U.data()](std::ptrdiff_t i) { for (int j = 0; j < k; j++) u[j][i] = (double)(Real)u[j][i]; });
            apply(k, U, KU.data(), GU.data());
        };
        as_kept(nu);
        lap(1);
        measure(nu);
        const Eigen::LLT<Eigen::MatrixXd> Sf(S);
        Eigen::VectorXd lost = Eigen::VectorXd::Zero(nu); // the squared K-norm that was taken out
        if (m > 0) {
            const Eigen::MatrixXd X = Sf.solve(C);
            bool take = false;
            for (int j = 0; j < nu; j++) {
                lost(j) = C.col(j).dot(X.col(j));
                take |= !(lost(j) <= 0.05 * gram(j, j));
            }
            if (take) {
                n_again++;
                block_lincomb<Real, double>(V.data(), m, X, nu, U.data(), n, /*subtract=*/true);
                as_kept(nu);
                measure(nu);
            } else {
                lost.setZero();
            }
        }
        int k = 0;
        for (int j = 0; j < nu; j++) { // what is left of a vector that lay in the space is rounding noise
            if (!(gram(j, j) > 1e-11 * (gram(j, j) + lost(j)))) continue;
            for (Cols *A : {&U, &KU, &GU}) std::swap((*A)[(size_t)k], (*A)[(size_t)j]);
            k++;
        }
        if (k > 0 && k < nu) measure(k);
        // Too close to each other or to the space for the dense problem: the part of them that is not, K-orthogonal and of norm 1.
        if (k > 0) {
            Eigen::MatrixXd rest = gram;
            if (m > 0) rest -= C.transpose() * Sf.solve(C);
            const Eigen::VectorXd d = gram.diagonal().cwiseSqrt().cwiseInverse();
            rest = (d.asDiagonal() * rest * d.asDiagonal()).eval();
            rest = (0.5 * (rest + rest.transpose())).eval();
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(rest);
            const bool ok = es.info() == Eigen::Success;
            if (!ok || !(es.eigenvalues()(0) > 1e-5)) {
                n_close++;
                int bad = 0;
                while (ok && bad < k && !(es.eigenvalues()(bad) > 1e-9)) bad++;
                const int left = ok ? k - bad : 0;
                if (left > 0) {
                    Eigen::MatrixXd W = d.asDiagonal() * es.eigenvectors().rightCols(left);
                    for (int j = 0; j < left; j++) W.col(j) /= std::sqrt(es.eigenvalues()(bad + j));
                    block_lincomb(U.data(), k, W, left, U.data(), n, false, /*inplace=*/true);
                    as_kept(left);
                    measure(left);
                }
                k = left;
            }
        }
        if (k == 0) {
            if (++n_fresh > 3) break;
            fresh({}, seed += (uint64_t)b);
            nu = b;
            lap(4);
            continue;
        }
        widen(m + k);
        bk_vfor((std::ptrdiff_t)n, [&, u = U.data(), v = V.data() + m](std::ptrdiff_t i) { for (int j = 0; j < k; j++) v[j][i] = (Real)u[j][i]; });
        Eigen::MatrixXd H2 = Eigen::MatrixXd::Zero(m + k, m + k), S2 = Eigen::MatrixXd::Identity(m + k, m + k);
        H2.topLeftCorner(m, m) = H;
        H2.topRightCorner(m, k) = VG;
        H2.bottomLeftCorner(k, m) = VG.transpose();
        H2.bottomRightCorner(k, k) = UG;
        S2.topLeftCorner(m, m) = S;
        S2.topRightCorner(m, k) = C;
        S2.bottomLeftCorner(k, m) = C.transpose();
        S2.bottomRightCorner(k, k) = gram;
        H = std::move(H2);
        S = std::move(S2);
        m += k;
        lap(2);

        // 2. Rayleigh-Ritz, the wanted values first
        Eigen::LLT<Eigen::MatrixXd> llt(S);
        if (llt.info() != Eigen::Success) fail("the buckling modes could not be computed: check the material values, their units and the loads, then mesh the part again without very thin or flat elements");
        Eigen::MatrixXd A = llt.matrixL().solve(H);
        A = llt.matrixL().solve(A.transpose()).eval();
        A = 0.5 * (A + A.transpose()).eval();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(A);
        if (es.info() != Eigen::Success) fail("the buckling modes could not be computed: check the material values, their units and the loads, then mesh the part again without very thin or flat elements");
        std::vector<int> ord((size_t)m);
        std::iota(ord.begin(), ord.end(), 0);
        const auto &ev = es.eigenvalues();
        std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return both_signs ? std::fabs(ev(x)) > std::fabs(ev(y)) : ev(x) > ev(y); });
        const int keep = std::min(m, 2 * b);
        theta.resize(keep);
        Y.resize(m, keep);
        for (int j = 0; j < keep; j++) { theta(j) = ev(ord[(size_t)j]); Y.col(j) = es.eigenvectors().col(ord[(size_t)j]); }
        llt.matrixU().solveInPlace(Y);

        // 3. The residuals, and with the factor the corrections, of the first b pairs that have not settled: the correction of a
        // settled one is rounding noise that points back into the space.
        res.assign((size_t)keep, 1e30);
        std::vector<int> sel;
        std::vector<char> used(settled.size(), 0);
        bool kept = false; // a wanted pair stands on an older residual
        for (int j = 0; j < keep && (int)sel.size() < b; j++) {
            size_t q = 0;
            while (q < settled.size() && (used[q] || std::fabs(settled[q].theta - theta(j)) > 1e-6 * std::fabs(theta(j)))) q++;
            if (q < settled.size()) {
                used[q] = 1;
                res[(size_t)j] = settled[q].res;
                kept |= j < nev;
            } else {
                sel.push_back(j);
            }
        }
        // An eigenvalue is off by the square of its residual, its shape by the residual over the gap to the next one: a mode that
        // stands alone may stop earlier, a close one goes on. With the correction at the end 0.01 of the gap keeps the stress of a shape within 0.03 %.
        // Values within 1e-5 count as one: any mixture of their shapes is right.
        std::vector<double> stop((size_t)std::min(nev, keep), tol);
        for (int j = 0; j < (int)stop.size(); j++) {
            double gap = 1.0;
            for (int i = 0; i < keep; i++) {
                const double d = std::fabs(theta(i) - theta(j)) / std::max(std::fabs(theta(j)), 1e-300);
                if (d > 1e-5) gap = std::min(gap, d);
            }
            stop[(size_t)j] = std::max(std::min(tol, 1e-6), std::min(10.0 * tol, 0.01 * gap));
        }
        auto at_rest = [&](int j) { return res[(size_t)j] <= 0.5 * (j < (int)stop.size() ? std::min(tol, stop[(size_t)j]) : tol); };
        int open = 0;
        double worst = 0.0;
        // GU and U take the residuals of the pairs in sel and their corrections. The norm of a residual is known when its solve is
        // half done: if it says that all are found and some stand on older residuals, the end below solves for them anew.
        auto count = [&]() {
            open = 0;
            worst = 0.0;
            for (int j = 0; j < std::min(nev, keep); j++) { open += !(res[(size_t)j] <= stop[(size_t)j]); worst = std::max(worst, res[(size_t)j]); }
            return ((open > 0 || step < 2) && m < max_dim) || !kept; // go on; the last step needs its corrections too
        };
        auto residuals = [&]() {
            nu = (int)sel.size();
            if (nu == 0) { count(); return; }
            Eigen::MatrixXd W(m, nu);
            for (int i = 0; i < nu; i++) W.col(i) = Y.col(sel[(size_t)i]);
            block_lincomb<Real, double>(V.data(), m, W, nu, U.data(), n, false);
            lap(3);
            apply(nu, U, KU.data(), GU.data());
            for (int i = 0; i < nu; i++)
                bk_vfor(n, [g = GU[(size_t)i], k = KU[(size_t)i], t = theta(sel[(size_t)i])](std::ptrdiff_t q) { g[q] -= t * k[q]; });
            lap(1);
            precond(nu, [&](int first, int k, const double *norm2) {
                for (int i = first; i < first + k; i++) {
                    const int j = sel[(size_t)i];
                    const double r2 = norm2[i - first];
                    res[(size_t)j] = std::isfinite(r2) ? std::sqrt(r2) / std::max(std::fabs(theta(j)), 1e-30) : 1e30;
                }
                return first + k < nu || count();
            });
            n_solves += nu;
            lap(4);
        };
        residuals();
        if (!open && step >= 2 && kept) { // the end only on residuals of this space
            sel.clear();
            for (int j = 0; j < std::min(nev, keep); j++) sel.push_back(j);
            kept = false;
            residuals();
        }
        settled.clear();
        for (int j = 0; j < keep; j++) if (at_rest(j)) settled.push_back({theta(j), res[(size_t)j]});
        out.iters = step + 1;
        out.stop = stop;
        if (prof) std::fprintf(stderr, "bprof[step] %d dim=%d solved=%d open=%d res=%.1e\n", step, m, nu, open, worst);
        if (verbose) std::fprintf(stderr, "  [direct] step=%2d dim=%d open=%d/%d res=%.2e th0=%.6e th%d=%.6e\n", step, m, open, nev, worst, theta(0), nev - 1, theta(std::min(nev, m) - 1));
        if ((!open && step >= 2) || m >= max_dim) {
            const int k = std::min(nev, keep);
            whole = (int)sel.size() >= k && sel[(size_t)k - 1] == k - 1;
            break;
        }

        // 4. thick restart
        if (m + nu > cap) {
            block_lincomb<Real, Real>(V.data(), m, Y, keep, V.data(), n, false, /*inplace=*/true);
            m = keep;
            H = theta.asDiagonal();
            S = Eigen::MatrixXd::Identity(m, m);
            Y = Eigen::MatrixXd::Identity(m, m);
        }
        int left = 0;
        for (int j = 0; j < nu; j++)
            if (!at_rest(sel[(size_t)j])) {
                std::swap(U[(size_t)left], U[(size_t)j]);
                left++;
            }
        if (left > 0) nu = left;
        if (step == 0 || nu == 0) { // a direction the start may lack
            if (nu < b) nu++;
            fill_random_vec(U[(size_t)nu - 1], n, seed++, proj);
        }
        lap(3);
    }
    if (m > 0) {
        const int k = std::min(nev, (int)Y.cols());
        out.X.resize((size_t)k);
        Cols to((size_t)k);
        for (Vec &x : out.X) prep_vec(x, n);
        fill_mptr(out.X, k, to.data());
        block_lincomb<Real, double>(V.data(), m, Y.leftCols(k), k, to.data(), n, false);
        // V in single precision leaves its rounding in the modes: small in the K-norm but rough, after a restart 12 % of the stress at
        // one point of a plate. The last corrections take it out, x + u with u = K^-1 (G x - theta K x) / theta is K^-1 G x / theta.
        Eigen::VectorXd t = Eigen::VectorXd::Zero(k);
        if (whole) for (int j = 0; j < k; j++) t(j) = res[(size_t)j] < 0.01 ? 1.0 / theta(j) : 0.0;
        else apply(k, to, KU.data(), GU.data());
        // K-orthonormal in double precision. K u is only known as the residual, as good as the factor is; it enters with u' K u.
        const Eigen::MatrixXd D = space_dot<Real>(V.data(), 0, join(to, U, k).data(), 2 * k, join(KU, GU, k).data(), 2 * k, n, tbuf);
        const Eigen::MatrixXd low = t.asDiagonal() * D.bottomLeftCorner(k, k);
        Eigen::MatrixXd gram = D.topLeftCorner(k, k) + low + low.transpose() + t.asDiagonal() * D.bottomRightCorner(k, k) * t.asDiagonal();
        gram = (0.5 * (gram + gram.transpose())).eval();
        const Eigen::LLT<Eigen::MatrixXd> llt(gram);
        if (llt.info() != Eigen::Success) fail("the buckling modes could not be told apart: ask for fewer modes, or mesh the part again without very thin or flat elements");
        Eigen::MatrixXd T(2 * k, k);
        T.topRows(k) = llt.matrixU().solve(Eigen::MatrixXd::Identity(k, k));
        T.bottomRows(k) = t.asDiagonal() * T.topRows(k);
        block_lincomb(join(to, U, k).data(), 2 * k, T, k, to.data(), n, false, /*inplace=*/true);
        for (int j = 0; j < k; j++) { out.theta.push_back(theta(j)); out.res.push_back(res[(size_t)j]); }
    }
    lap(3);
    if (prof)
        std::fprintf(stderr, "bprof[direct]: n=%d steps=%d dim=%d b=%d again=%d close=%d fresh=%d solves=%d | start=%.1f products=%.1f dots=%.1f ritz=%.1f solve=%.1f ms\n",
                     n, out.iters, m, b, n_again, n_close, n_fresh, n_solves, 1e3 * tp[0], 1e3 * tp[1], 1e3 * tp[2], 1e3 * tp[3], 1e3 * tp[4]);
    return out;
}

#ifdef FS_HAS_NONLINEAR
struct ProjOp : LinOp {
    const LinOp &A;
    const ConstraintProj &P;
    mutable Vec t;
    ProjOp(const LinOp &A_, const ConstraintProj &P_) : A(A_), P(P_) {}
    int size() const override { return A.size(); }
    void apply(const Vec &x, Vec &y) const override
    {
        t = x;
        P.project_primal(t);
        A.apply(t, y);
        P.project_dual(y);
    }
};

// The preload q was found with the ties as stiff springs, which leaves gaps. Adds the smallest step that closes them (the
// first n_eq rows, *EQUATION, stay as they are) and what K makes of that step with the ties shut. Returns the iterations.
int close_ties(const Model &m, const LinOp &K, const LinOp &M, const ConstraintProj &P, size_t n_eq, double tol, Vec &q)
{
    Vec u, step(q.size(), 0.0), rhs, z(q.size(), 0.0);
    m.expand(q, u);
    Eigen::VectorXd y = Eigen::VectorXd::Zero((Eigen::Index)P.C.size());
    Eigen::Index r = (Eigen::Index)n_eq;
    for (const auto &tp : m.ties) {
        const uint8_t dirs = tie_directions(m, tp, P.fixed);
        for (int d = 0; d < 3; d++) {
            if (!(dirs >> d & 1)) continue;
            y[r] = u[3 * (size_t)tp.slave + (size_t)d];
            for (int a = 0; a < 6; a++) if (tp.w[a] != 0.0) y[r] -= tp.w[a] * u[3 * (size_t)tp.master[a] + (size_t)d];
            r++;
        }
    }
    if (y.squaredNorm() == 0.0) return 0;
    P.solve_rows(y);
    rows_add_t(P.C, y, -1.0, step.data());
    K.apply(step, rhs);
    P.project_dual(rhs);
    for (double &v : rhs) v = -v;
    KrylovOpts ko;
    ko.tol = tol;
    ko.maxiter = 1000;
    const ProjOp A(K, P), B(M, P);
    KrylovResult kr = fcg(A, &B, rhs, z, ko, 1);
    if (!kr.converged) kr = fgmres(A, &B, rhs, z, ko);
    if (!kr.converged) fail("the load of *BUCKLE with *TIE did not converge: check that every tied part is held and that the tied faces touch");
    P.project_primal(z);
    for (size_t i = 0; i < q.size(); i++) q[i] += step[i] + z[i];
    return kr.iters;
}
#endif

// Restrict fine constraint matrix C to coarse tet4 space: C_c = C * P (row by row via co.restrict_to).
bool build_coarse_proj(const Model &m, const Coarse &co, const ConstraintProj &fine_proj, ConstraintProj &cproj)
{
    if (fine_proj.mode == ConstraintProj::Plain) {
        cproj.init_plain(co.mc.fixed);
        return true;
    }
    const int ne = (int)fine_proj.C.size();
    if (ne > 64) return false;
    const int nf = m.nq(), nc = co.mc.nq();
    Rows Cc((size_t)ne);
    Vec rf((size_t)nf, 0.0), rc((size_t)nc, 0.0);
    for (int r = 0; r < ne; r++) {
        for (const auto &t : fine_proj.C[(size_t)r]) rf[t.first] = t.second;
        co.restrict_to(rf, rc);
        for (const auto &t : fine_proj.C[(size_t)r]) rf[t.first] = 0.0;
        for (int j = 0; j < nc; j++)
            if (!co.mc.fixed[j] && std::fabs(rc[j]) > 1e-14) Cc[(size_t)r].push_back({j, rc[j]});
    }
    if (fine_proj.mode == ConstraintProj::Rigid) return cproj.init_rigid(co.mc, Cc, co.mc.fixed);
    return cproj.init_ortho(Cc, nc, co.mc.fixed);
}

// The eigenvectors of the coarse tet4 problem on the fine mesh, the start of the fine iteration; empty without a coarse stiffness.
// Kc: the assembled one, or null: assembled here when `assemble` is set (linear path only).
template <class ApplyGBlock>
std::vector<Vec> coarse_guess(const Model &m, const Coarse &co, const OrderedAmg &amg, const Csr *Kc, bool assemble,
                              const ConstraintProj &proj, const ConstraintProj &fine_proj, ApplyGBlock &&apply_Gc,
                              int nev, int m_block, double tol, int max_iters, bool verbose, int &iters, std::vector<double> *theta = nullptr)
{
    std::vector<Vec> X0;
    ConstraintProj cproj;
    if (!build_coarse_proj(m, co, proj, cproj)) return X0;
    std::unique_ptr<Csr> owned;
    // In float64: the float32 blocks of the preconditioner gave the rigid motions of the elements some energy, and that made the
    // long bending modes of a slender part 11 % too stiff
    if (!Kc && assemble) {
        owned = std::make_unique<Csr>(assemble_coarse(m, co));
        Kc = owned.get();
    }
    if (!Kc) return X0;
    auto apply_Kc = [&](int nv, const Vec *Xi, Vec *Yi) {
        for (int v = 0; v < nv; v++) static_cast<const LinOp *>(Kc)->apply(Xi[v], Yi[v]);
    };
    LobpcgOut c = run_lobpcg(co.mc.nq(), nev, m_block, apply_Kc, apply_Gc, amg, cproj, {}, tol, max_iters, verbose, "coarse");
    iters += c.iters;
    if (theta) *theta = c.theta;
    X0.resize(c.X.size());
    for (size_t j = 0; j < c.X.size(); j++) {
        co.prolong(c.X[j], X0[j]);
        fine_proj.project_primal(X0[j]);
    }
    return X0;
}

#ifdef FS_HAS_NONLINEAR
// The constraints of step `step` of the general path. proj: *EQUATION rows and bolt locks; ties: those and the tie rows (the
// tangent holds a tie as stiff springs, the eigenproblem holds it exactly). Returns how many rows of `ties` come before the tie rows.
size_t step_constraints(const Model &m, int step, const NlBuckleContext &ctx, ConstraintProj &proj, ConstraintProj &ties)
{
    const int n = m.nq();
    const std::vector<char> &fixed = ctx.fixed();
    if (ctx.has_equations()) proj.init_ortho(m.step_rows(step), n, fixed);
    else proj.init_plain(fixed);
    if (!m.has_tie) return 0;
    Rows C;
    for (const auto &r : proj.C) {
        C.push_back({});
        for (const auto &t : r) if (!fixed[(size_t)t.first]) C.back().push_back(t);
    }
    const size_t n_eq = C.size();
    add_tie_rows(m, fixed, C);
    ties.init_sparse(std::move(C), n, fixed);
    return n_eq;
}
#endif

// The loads of the *BUCKLE step itself act on the undeformed shape (that a pressure turns is a term of the eigenproblem): with
// constant ones alone the preload stays the linear problem of the fast path.
bool dead_loads_only(const Model &m, int step)
{
    if (!m.has_dload || m.needs_general_beyond_dload() || m.step_data.size() != 1) return false;
    const auto &sd = m.step_data[(size_t)step];
    if (sd.perturbation || !sd.elem_active.empty()) return false;
    for (const auto &p : sd.face_loads) if (p.amp >= 0) return false;
    for (const auto &g : sd.grav_loads) if (g.rot >= 0 || g.amp >= 0) return false;
    return true;
}

Vec with_dead_loads(const Model &m, int step)
{
    Vec fu, f;
    dead_loads(m, m.step_data[(size_t)step], fu);
    m.restrict(fu, f);
    const Vec &F = m.F[(size_t)step];
    for (size_t i = 0; i < f.size() && i < F.size(); i++) f[i] += F[i];
    return f;
}

struct FastPreloadState {
    std::unique_ptr<MfOp> mf;
    std::unique_ptr<Pmg> pmg;
    std::unique_ptr<LinOp> cycle; // the cycle of a hierarchy on the device for the loops of the CPU, which would call that of Pmg itself
    const LinOp &precond() const { return chol ? (const LinOp &)*chol : cycle ? *cycle : (const LinOp &)*pmg; }
    std::unique_ptr<StiffChol> chol; // set when the hierarchy was too slow
    ConstraintProj proj;
    std::vector<Vec> soft; // with chol: K^-1 of the load and of smooth loads, the start vectors of the search
    Vec q_preload;
    int iters = 0;
    double rel_res = 0.0;
    double t_setup = 0.0;
    double t_preload = 0.0;
    std::string equations = "plain";
    std::string precond_info;
};

// Smooth loads: a force on every free dof that is constant, linear (a turn about the middle of the part) or quadratic over it.
void smooth_load(const Model &m, int kind, const double mid[3], double size, Vec &f)
{
    bk_vfor(m.nq_nodes, [&, p = f.data()](std::ptrdiff_t q) {
        double v[3] = {0.0, 0.0, 0.0};
        if (m.is_rot[(size_t)q]) {
            if (kind >= 3 && kind < 6) v[kind - 3] = 1.0;
        } else {
            double x[3];
            for (int d = 0; d < 3; d++) x[d] = (m.X[3 * (size_t)m.keep[(size_t)q] + (size_t)d] - mid[d]) / size;
            if (kind < 3) v[kind] = 1.0;
            else if (kind < 6) {
                const int i = (kind - 2) % 3, j = (kind - 1) % 3;
                v[j] = x[i];
                v[i] = -x[j];
            } else for (int d = 0; d < 3; d++) v[d] = x[(d + 1) % 3] * x[(d + 2) % 3] + x[d] * x[d];
        }
        for (int d = 0; d < 3; d++) p[3 * q + d] = m.fixed[3 * (size_t)q + (size_t)d] ? 0.0 : v[d];
    });
}

// K x = b with the factor F of K, whose error lies in the softest shapes of the part: there a stiffness of 1e-7 of the largest
// one is left of a single precision factor's last digits. One pass over the factor gives the answers to b and to 7 smooth
// loads, which hold those shapes; the best x of their space W is the start, and conjugate gradients (Polak-Ribiere: M is
// single precision) run on what is K-orthogonal to W.
//   R. A. Nicolaides, Deflation of conjugate gradients with applications to boundary value problems, SIAM J. Numer. Anal. 24 (1987)
// r' M r is the error of x in the norm of the energy, and that is the relative error it brings into the stresses and so into
// the factors.
CgResult factor_cg(const Model &m, const MfOp &K, const StiffChol &F, const ConstraintProj &proj, const LinOp &A, const LinOp &M,
                   const Vec &b, double tol, Vec &x, std::vector<Vec> &W)
{
    CgResult cr;
    const int n = (int)b.size(), nw = 8;
    x.assign((size_t)n + 8, 0.0);
    x.resize((size_t)n);
    if (blas::dot(b, b) == 0.0) { cr.converged = true; return cr; }
    std::vector<double> tbuf;
    W.resize((size_t)nw);
    std::vector<Vec> KW((size_t)nw);
    for (Vec &v : W) prep_vec(v, n);
    for (Vec &v : KW) prep_vec(v, n);
    std::copy(b.begin(), b.end(), KW[0].begin());
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300}, mid[3], size = 0.0;
    for (int k = 0; k < m.n_nodes; k++)
        for (int d = 0; d < 3; d++) { lo[d] = std::min(lo[d], m.X[3 * (size_t)k + (size_t)d]); hi[d] = std::max(hi[d], m.X[3 * (size_t)k + (size_t)d]); }
    for (int d = 0; d < 3; d++) { mid[d] = 0.5 * (lo[d] + hi[d]); size = std::max(size, 0.5 * (hi[d] - lo[d])); }
    for (int j = 1; j < std::min(nw, 8); j++) { smooth_load(m, j - 1, mid, size, KW[(size_t)j]); proj.project_dual(KW[(size_t)j]); }
    F.apply_block(nw, KW.data(), W.data());
    for (Vec &v : W) proj.project_primal(v);
    K.apply_block(nw, W.data(), KW.data());
    for (Vec &v : KW) proj.project_dual(v);

    std::vector<const double *> pW((size_t)nw), pK((size_t)nw);
    fill_cptr(W, nw, pW.data());
    fill_cptr(KW, nw, pK.data());
    Eigen::MatrixXd G = block_dot_ptr(pW.data(), nw, pK.data(), nw, n, /*sym=*/true, tbuf);
    // Z Z' = (W' K W)^-1 without what the loads have in common
    Eigen::VectorXd d(nw);
    for (int j = 0; j < nw; j++) d(j) = G(j, j) > 0.0 ? 1.0 / std::sqrt(G(j, j)) : 0.0;
    G = (d.asDiagonal() * (0.5 * (G + G.transpose())) * d.asDiagonal()).eval();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
    if (es.info() != Eigen::Success) return cr;
    Eigen::MatrixXd Z(nw, nw);
    int nz = 0;
    for (int j = 0; j < nw; j++)
        if (es.eigenvalues()(j) > 1e-10 * es.eigenvalues()(nw - 1)) Z.col(nz++) = d.asDiagonal() * es.eigenvectors().col(j) / std::sqrt(es.eigenvalues()(j));
    if (nz == 0) return cr;
    Z.conservativeResize(nw, nz);
    // y -= P Z Z' (Q' v)
    auto take = [&](const std::vector<const double *> &P, const std::vector<const double *> &Q, const Vec &v, Vec &y) {
        const double *pv = v.data();
        double *py = y.data();
        const Eigen::MatrixXd c = Z * (Z.transpose() * block_dot_ptr(Q.data(), nw, &pv, 1, n, false, tbuf));
        block_lincomb(P.data(), nw, c, 1, &py, n, /*subtract=*/true);
        return c;
    };
    Vec r, z, p, Kp;
    prep_vec(r, n); prep_vec(z, n); prep_vec(p, n); prep_vec(Kp, n);
    std::copy(b.begin(), b.end(), r.begin());
    const Eigen::MatrixXd c0 = -take(pK, pW, b, r);
    double *px = x.data();
    block_lincomb(pW.data(), nw, c0, 1, &px, n, /*subtract=*/true);
    const double energy = blas::dot(b, x);
    std::string log;
    double rz_old = 0.0, al = 0.0;
    while (energy > 0.0 && cr.iters < 60) {
        M.apply(r, z);
        cr.iters++;
        const double rz = blas::dot(r, z);
        cr.rel_res = std::sqrt(std::fabs(rz) / energy);
        char t[24];
        std::snprintf(t, sizeof(t), " %.1e", cr.rel_res);
        log += t;
        if (cr.rel_res <= tol) { cr.converged = true; break; }
        if (!(rz > 0.0)) break;
        const double be = rz_old > 0.0 ? -al * blas::dot(Kp, z) / rz_old : 0.0; // z' (r - r_old) / rz_old
        take(pW, pK, z, z);
        bk_vfor(n, [&](std::ptrdiff_t i) { p[(size_t)i] = z[(size_t)i] + be * p[(size_t)i]; });
        A.apply(p, Kp);
        const double pKp = blas::dot(p, Kp);
        if (!(pKp > 0.0)) break;
        al = rz / pKp;
        rz_old = rz;
        bk_vfor(n, [&](std::ptrdiff_t i) { px[i] += al * p[(size_t)i]; r[(size_t)i] -= al * Kp[(size_t)i]; });
    }
    if (env_num("FS_BUCKLE_PROF", 0) != 0) std::fprintf(stderr, "bprof[preload]: %d smooth loads, %d of their space kept, error%s\n", nw - 1, nz, log.c_str());
    return cr;
}

// Whether the device takes this part (buckle_dev.hpp). A small one is done on the CPU before the device has started.
bool device_part(const Model &m, const BuckleOpts &bo)
{
    if (!bo.device || !buckle_dev_maker) return false;
    if (!gpu_size::buckle(m.nq())) return false;
    if (!m.slaves.empty() || m.has_transform || m.has_tie || m.has_aniso || m.has_law || m.has_hyperelastic || m.has_plastic || m.nq_nodes != m.n_nodes) return false;
    for (int k = 0; k < m.n_nodes; k++) if (m.qn[(size_t)k] != k) return false;
    return true;
}

// The conditions of `p` as the device needs them
BuckleDevRows device_rows(const Model &m, const ConstraintProj &p, int n)
{
    BuckleDevRows R;
    if (p.mode == ConstraintProj::Plain) return R;
    std::map<int, int> at;
    for (const auto &row : p.C) for (const auto &t : row) if (!p.fixed[(size_t)t.first]) at[t.first] = 0;
    for (auto &a : at) { a.second = (int)R.dof.size(); R.dof.push_back(a.first); }
    auto C = std::make_shared<Rows>();
    for (const auto &row : p.C) {
        C->emplace_back();
        for (const auto &t : row) if (!p.fixed[(size_t)t.first]) C->back().push_back({at[t.first], t.second});
    }
    const size_t nd = R.dof.size();
    const auto times = [C](int nc, const double *S, int c) { // C S(:, c)
        Eigen::VectorXd y = Eigen::VectorXd::Zero((Eigen::Index)C->size());
        for (size_t r = 0; r < C->size(); r++) for (const auto &t : (*C)[r]) y((Eigen::Index)r) += t.second * S[(size_t)t.first * (size_t)nc + (size_t)c];
        return y;
    };
    const auto back = [C](const Eigen::VectorXd &y, int nc, double *D, int c) { // D(:, c) -= C' y
        for (size_t r = 0; r < C->size(); r++) for (const auto &t : (*C)[r]) D[(size_t)t.first * (size_t)nc + (size_t)c] -= t.second * y((Eigen::Index)r);
    };
    if (p.mode == ConstraintProj::Ortho) {
        R.kind = BuckleDevRows::Ortho;
        R.ortho = [=, &p](int nc, double *S) {
            Eigen::MatrixXd Y((Eigen::Index)C->size(), nc);
            for (int c = 0; c < nc; c++) { Eigen::VectorXd y = times(nc, S, c); p.solve_rows(y); Y.col(c) = y; }
            std::fill(S, S + nd * (size_t)nc, 0.0);
            for (int c = 0; c < nc; c++) back(Y.col(c), nc, S, c);
        };
        return R;
    }
    R.kind = BuckleDevRows::Rigid;
    const Eigen::MatrixXd L = p.Linv;
    for (int c = 0; c < 6; c++) {
        double y[6] = {};
        y[c] = -1.0;
        R.B.emplace_back((size_t)n, 0.0);
        rigid_sub_by(m, y, R.B.back().data());
        p.mask_fixed(R.B.back());
    }
    R.primal = [=](int nc, const double *S, double *y) {
        for (int c = 0; c < nc; c++) { const Eigen::VectorXd v = L * times(nc, S, c); for (int i = 0; i < 6; i++) y[i * nc + c] = v(i); }
    };
    R.dual = [=](int nc, const double *y, double *D) {
        std::fill(D, D + nd * (size_t)nc, 0.0);
        for (int c = 0; c < nc; c++) {
            Eigen::VectorXd v(6);
            for (int i = 0; i < 6; i++) v(i) = y[i * nc + c];
            back(L.transpose() * v, nc, D, c);
        }
    };
    return R;
}

// Fast-path preload solve (reusing MfOp + Pmg and handling plain / ortho-projected / rigid-mode *EQUATION).
FastPreloadState solve_fast_preload(const Model &m, const Vec &F_load, const SolveOpts &so, double preload_tol, bool compact = false, bool device = false, bool verbose = false)
{
    FastPreloadState st;
    const int n = m.nq();
    double t0 = now_sec();

    set_mfop_compact(compact); // the operator keeps its own compact geometry, so the model's can be freed after K_G is built
    st.mf = std::make_unique<MfOp>(m);
    set_mfop_compact(false);
    const int ne = (int)m.C.size();
    bool rigid_mode = false;
    if (ne == 6) {
        bool ok_null = no_used_fixed(m);
        if (!ok_null) {
            static const double wt[6] = {1.0, -0.83, 0.71, 0.93, -0.77, 0.61};
            double kmax = 0, bmax = 0, rmax = 0;
            Vec b((size_t)n), kb;
            for (int i = 0; i < n; i++) {
                double bi[6];
                rigid_row(m, i, bi);
                double sum = 0;
                for (int c = 0; c < 6; c++) { sum += wt[c] * bi[c]; bmax = std::max(bmax, std::fabs(bi[c])); }
                b[i] = sum;
            }
            st.mf->apply(b, kb);
            for (int i = 0; i < n; i++) if (!m.fixed[i]) rmax = std::max(rmax, std::fabs(kb[i]));
            for (double v : st.mf->diag) kmax = std::max(kmax, std::fabs(v));
            ok_null = (kmax > 0.0 && rmax <= 1e-7 * kmax * bmax);
        }
        if (ok_null && st.proj.init_rigid(m, m.C, m.fixed)) rigid_mode = true;
    }
    if (!rigid_mode) {
        if (ne > 0) {
            if (!st.proj.init_ortho(m.C, n, m.fixed))
                fail("*EQUATION: two equations say the same, or one acts only on directions that are held: remove that equation");
        } else {
            st.proj.init_plain(m.fixed);
        }
    }
    st.equations = rigid_mode ? "rigid-mode equations" : (ne > 0 ? "projected" : "plain");

    if (supports_leave_free(m)) { // as before a static solve: a free motion has no stiffness, so its factor would be about zero
        LooseAsk ask;
        if (!m.C.empty()) ask.project = [&](Vec &v) { st.proj.project_primal(v); };
        for (const bool any : {false, true}) {
            ask.any = any;
            const std::string why = loose_part(m, m.fixed, *st.mf, F_load, ask);
            if (!why.empty()) fail("the load of *BUCKLE: " + why);
        }
    }

    // Held by its equations alone, but not by six: only the factor with its springs copes with that, no hierarchy
    if (device && !rigid_mode && !m.C.empty() && !spring_nodes(m).empty()) device = false;

    // A cheap factor beats the hierarchy: the preload in a few iterations, the modes in a few steps.
    // A larger one waits until the first steps of the preload have shown how well the hierarchy works on this part.
    std::unique_ptr<StiffChol> later;
    // The iteration (preload, start and modes of both signs) took 64 to 115 microseconds of one thread per unknown on the parts
    // cost() was fitted on, 1.0 per step of the preload: below `least` the factor wins without a look.
    // The device takes these steps faster: at 39 microseconds the two take the same time, at 48 it needs two thirds of that of the factor.
    const double least = 1e-6 * env_num("FS_BUCKLE_DIRECT", device ? 40.0 : 50.0) * n; // 0: never a factor
    if (!rigid_mode && least > 0.0 && !(device && env_num("FS_BUCKLE_OCL", -1.0) == 1.0)) {
        later = StiffChol::plan(m);
        if (later && (later->cost() <= least || !later->springs.empty())) { // the hierarchy has no springs
            if (later->factor(m)) st.chol = std::move(later);
            else later.reset();
        }
    }
    if (!st.chol && device) st.pmg = buckle_dev_pmg(*st.mf, rigid_mode, preload_tol);
    struct DevCycle : LinOp {
        const LinOp &M;
        explicit DevCycle(const LinOp &p) : M(p) {}
        int size() const override { return M.size(); }
        void apply(const Vec &x, Vec &y) const override { M.apply(x, y); }
    };
    if (st.pmg) st.cycle = std::make_unique<DevCycle>(*st.pmg);
    if (!st.chol && !st.pmg) st.pmg = std::make_unique<Pmg>(*st.mf, rigid_mode, nullptr, 0, preload_tol);
    st.precond_info = st.chol ? st.chol->note : st.pmg->info();
    st.t_setup = now_sec() - t0;

    t0 = now_sec();
    Vec b = F_load;
    st.proj.project_dual(b);

    const LinOp *Aop = st.mf.get(), *Mop = &st.precond();
    std::unique_ptr<ProjOp> pA, pM, pL;
    if (st.proj.mode == ConstraintProj::Ortho) {
        pA = std::make_unique<ProjOp>(*st.mf, st.proj);
        pM = std::make_unique<ProjOp>(*Mop, st.proj);
        Aop = pA.get();
        Mop = pM.get();
    }
    std::unique_ptr<LinOp> no_rigid; // without it a --tol of 1e-11 gave a factor 1.3 % off
    if (rigid_mode && (no_rigid = without_rigid(*st.mf, m, b))) Aop = no_rigid.get();
    const auto iterate_to = [&](int most) {
        CgResult r;
        if (st.cycle && Aop == st.mf.get() && Mop == st.cycle.get() && buckle_dev_cg(*st.mf, *st.pmg, b, st.q_preload, preload_tol, most, verbose, r)) return r;
        return pcg(*Aop, *Mop, b, st.q_preload, preload_tol, most);
    };
    int first = 300; // a good hierarchy needs 10 to 60; past this the factor is cheaper, for the modes even more so
    CgResult cr;
    if (st.chol && b.size() == (size_t)st.chol->size()) {
        cr = factor_cg(m, *st.mf, *st.chol, st.proj, *Aop, *Mop, b, std::min(1e-5, 100.0 * preload_tol), st.q_preload, st.soft); // 1e-5 of the energy as set, less for a tighter --tol
    }
    if (!cr.converged && later) {
        const int look = 40;
        const double tp = now_sec();
        cr = iterate_to(std::min(so.maxiter, look));
        const double step = (now_sec() - tp) / std::max(cr.iters, 1);
        const double fall = std::log(std::min(cr.rel_res, 0.99)); // of `iters` steps
        const double all = cr.converged ? cr.iters : cr.iters * std::log(preload_tol) / fall;
        const double iterate = std::max(least, 1.0e-6 * all * n), factor = later->cost();
        if (env_num("FS_BUCKLE_PROF", 0) != 0)
            std::fprintf(stderr, "bprof[choose]: %d steps to %.1e, %.1f ms each, %.0f expected | iterate %.2f s, factor %.2f s of %d threads\n", cr.iters, cr.rel_res, 1e3 * step, all, iterate / StiffChol::threads(), factor / StiffChol::threads(), StiffChol::threads());
        first = (int)std::min(300.0, std::max(2.0 * all, 60.0)); // slower than that: the forecast was wrong, take the factor
        if (factor < iterate) {
            if (later->factor(m)) {
                st.chol = std::move(later);
                if (pM) { pL = std::make_unique<ProjOp>(*st.chol, st.proj); Mop = pL.get(); }
                else Mop = st.chol.get();
                st.precond_info = st.chol->note;
            }
        }
    }
    if (!cr.converged) {
        const int before = cr.iters;
        cr = iterate_to(std::min(so.maxiter, first));
        cr.iters += before;
    }
    if (!cr.converged && !rigid_mode && !st.chol && (st.chol = StiffChol::make(m))) {
        if (pM) { pL = std::make_unique<ProjOp>(*st.chol, st.proj); Mop = pL.get(); }
        else Mop = st.chol.get();
    }
    if (!cr.converged && so.maxiter > first) {
        const int before = cr.iters;
        cr = iterate_to(so.maxiter);
        cr.iters += before;
    }
    if (!cr.converged) {
        fail_unsprung(m, (bool)st.chol);
        fail("the load of *BUCKLE did not converge: check that the part is held in every direction, or mesh the part again without very thin or flat elements (" + std::to_string(cr.iters) + " iterations, relative residual " + std::to_string(cr.rel_res) + ")");
    }
    st.proj.project_primal(st.q_preload);
    st.iters = cr.iters;
    st.rel_res = cr.rel_res;
    st.t_preload = now_sec() - t0;
    return st;
}

} // namespace

std::unique_ptr<LinOp> stiffness_factor(const Model &m, std::string *note)
{
    auto c = StiffChol::make(m);
    if (c && note) *note = c->note;
    return c;
}

// ---------------------------------------------------------------- PressureTerm implementation
PressureTerm::PressureTerm(const Model &m, const Model::StepData &sd, const Vec *base, const std::vector<char> *fixed)
{
    // 7 points, exact to degree 5 (Radon 1948); the integrand has degree 4
    static const double A = 0.470142064105115, B = 0.101286507323456, WA = 0.132394152788506 / 2, WB = 0.125939180544827 / 2;
    static const double P[7][3] = {{1.0 / 3, 1.0 / 3, 0.1125}, {A, A, WA}, {1 - 2 * A, A, WA}, {A, 1 - 2 * A, WA}, {B, B, WB}, {1 - 2 * B, B, WB}, {B, 1 - 2 * B, WB}};
    double N[7][6], dx[7][6], de[7][6];
    for (int g = 0; g < 7; g++) tri6_shape(P[g][0], P[g][1], N[g], dx[g], de[g]);

    struct Face { int nd[6]; double p; };
    std::vector<Face> faces;
    std::vector<Model::FaceLoad> loads;
    const double t_end = sd.t_end > 0.0 ? sd.t_end : 1.0;
    for (const auto &fl : sd.face_loads) {
        if (!sd.elem_active.empty() && !sd.elem_active[(size_t)fl.elem]) continue;
        Face f;
        f.p = fl.amp >= 0 ? fl.p * m.amplitudes[(size_t)fl.amp].eval(t_end, sd.t0) : fl.p;
        if (f.p == 0.0) continue;
        for (int a = 0; a < 6; a++) f.nd[a] = m.tets[10 * (size_t)fl.elem + (size_t)FS_TET10_FACE[fl.face][a]];
        faces.push_back(f);
        loads.push_back({fl.elem, fl.face, f.p});
    }
    auto place = [&](const Face &f, double x[6][3]) {
        for (int a = 0; a < 6; a++)
            for (int i = 0; i < 3; i++) x[a][i] = m.X[3 * (size_t)f.nd[a] + (size_t)i] + (base ? (*base)[3 * (size_t)f.nd[a] + (size_t)i] : 0.0);
    };

    // The faces of every loaded node, then the blocks row by row
    std::vector<int> at((size_t)m.n_nodes, -1), first, list;
    for (const Face &f : faces) for (int v : f.nd) at[(size_t)v] = 0;
    for (int v = 0; v < m.n_nodes; v++) if (at[(size_t)v] == 0) { at[(size_t)v] = (int)node.size(); node.push_back(v); }
    first.assign(node.size() + 1, 0);
    for (const Face &f : faces) for (int v : f.nd) first[(size_t)at[(size_t)v] + 1]++;
    for (size_t i = 0; i < node.size(); i++) first[i + 1] += first[i];
    list.resize((size_t)first.back());
    std::vector<int> next(first.begin(), first.end() - 1);
    for (size_t k = 0; k < faces.size(); k++) for (int a = 0; a < 6; a++) list[(size_t)next[(size_t)at[(size_t)faces[k].nd[a]]]++] = 6 * (int)k + a;
    row.assign(1, 0);
    std::vector<std::pair<int, std::array<double, 3>>> line;
    for (size_t r = 0; r < node.size(); r++) {
        line.clear();
        for (int q = first[r]; q < first[r + 1]; q++) {
            const Face &f = faces[(size_t)list[(size_t)q] / 6];
            const int a = list[(size_t)q] % 6;
            double x[6][3];
            place(f, x);
            std::array<double, 3> s[6] = {};
            for (int g = 0; g < 7; g++) {
                double gx[3] = {}, ge[3] = {};
                for (int b = 0; b < 6; b++) for (int i = 0; i < 3; i++) { gx[i] += dx[g][b] * x[b][i]; ge[i] += de[g][b] * x[b][i]; }
                // The load p N_a (x,xi x x,eta) changes by p N_a (dNe_b gx - dNx_b ge) x u_b; half of it and half of its transpose
                for (int b = 0; b < 6; b++)
                    for (int i = 0; i < 3; i++)
                        s[b][(size_t)i] += 0.5 * f.p * P[g][2] * (N[g][a] * (de[g][b] * gx[i] - dx[g][b] * ge[i]) - N[g][b] * (de[g][a] * gx[i] - dx[g][a] * ge[i]));
            }
            for (int b = 0; b < 6; b++) {
                size_t j = 0;
                while (j < line.size() && line[j].first != f.nd[b]) j++;
                if (j == line.size()) line.push_back({f.nd[b], {}});
                for (size_t i = 0; i < 3; i++) line[j].second[i] += s[b][i];
            }
        }
        for (const auto &c : line) {
            col.push_back(c.first);
            for (double w : c.second) v.push_back((float)w);
        }
        row.push_back((int)col.size());
    }

    edges = FreeEdges(m, loads, base ? base->data() : nullptr, (fixed ? *fixed : m.fixed).data());
    if (edges.unclear) {
        node.clear(); col.clear(); v.clear();
        row.assign(1, 0);
        std::fprintf(stderr, "the edge of the faces under pressure has no clear direction: the pressure of the buckling step keeps its direction everywhere, as if it did not turn with the wall\n");
    }
}

void PressureTerm::add(const double *u, double *y, double scale) const
{
#pragma omp parallel for schedule(static) if (node.size() > 2000)
    for (std::ptrdiff_t r = 0; r < (std::ptrdiff_t)node.size(); r++) {
        double s[3] = {0, 0, 0};
        for (int k = row[(size_t)r]; k < row[(size_t)r + 1]; k++) {
            const float *a = &v[3 * (size_t)k];
            const double *b = u + 3 * (size_t)col[(size_t)k];
            s[0] += a[1] * b[2] - a[2] * b[1];
            s[1] += a[2] * b[0] - a[0] * b[2];
            s[2] += a[0] * b[1] - a[1] * b[0];
        }
        for (int i = 0; i < 3; i++) y[3 * (size_t)node[(size_t)r] + (size_t)i] += scale * s[i];
    }
    edges.add(u, y, scale);
}

// ---------------------------------------------------------------- KgOp implementation
KgOp::KgOp(const Model &m_, const Vec &u_preload, const std::vector<char> &step_fixed,
           const MfOp *mf_ref, bool negate_, const Vec *u_base, const std::function<void(int, double *)> &stress, bool with_k, bool keep_elem)
    : m(m_), fixed(step_fixed), negate(negate_)
{
    const int N = m.n_nodes, E = m.n_elems, n = m.nq();
    for (int i = 0; i < n; i++) if (fixed[i]) fix_dofs.push_back(i);

    direct = m.slaves.empty() && !m.has_transform && m.nq_nodes == N;
    if (direct) {
        for (int k = 0; k < N; k++) if (m.qn[k] != k) { direct = false; break; }
    }

    // Reuse MfOp thread node-range partitioning when available; otherwise build it.
    if (mf_ref && !mf_ref->el_in.empty()) {
        nt = mf_ref->nt;
        nlo = mf_ref->nlo;
        el_in = mf_ref->el_in;
        el_bd = mf_ref->el_bd;
    } else {
        nt = std::max(1, fsspin::threads() ? fsspin::threads() : omp_get_max_threads());
        split_elements(m.tets, 10, N, E, nt, nlo, el_in, el_bd);
    }

    // Stage 2: compute per-element pulled-back M_{e,g} (24 doubles/elem) and exact tet4 coarse Mbar_e (6 doubles/elem)
    M_elem.resize(24 * (size_t)E);
    Mbar.resize(6 * (size_t)E);
    const double sign = negate ? -1.0 : 1.0;
    const bool has_ji = !m.jinv.empty();
    double dN4[120];
    if (!has_ji) fs_tet10_ref_grads4(dN4);

    const double *ub_ptr = (u_base && u_base->size() >= 3 * (size_t)N) ? u_base->data() : nullptr;
    const int n_slots = std::max(1, std::max(fsspin::threads(), omp_get_max_threads()));
    std::vector<double> slot_f2_all((size_t)n_slots, 0.0), slot_f2_comp((size_t)n_slots, 0.0), slot_f2_tens((size_t)n_slots, 0.0);
    auto build_elem_range_id = [&](int slot, std::ptrdiff_t lo, std::ptrdiff_t hi) {
        double ue[30], ube[30], xe[30], ji_loc[36], wd_loc[4], gp[24], Mpos[6];
        double lf2_all = 0.0, lf2_comp = 0.0, lf2_tens = 0.0;
        for (std::ptrdiff_t e = lo; e < hi; e++) {
            const int *c = &m.tets[10 * (size_t)e];
            for (int a = 0; a < 10; a++) {
                const double *up = &u_preload[3 * (size_t)c[a]];
                ue[3 * a + 0] = up[0]; ue[3 * a + 1] = up[1]; ue[3 * a + 2] = up[2];
                if (ub_ptr) {
                    const double *ub = ub_ptr + 3 * (size_t)c[a];
                    ube[3 * a + 0] = ub[0]; ube[3 * a + 1] = ub[1]; ube[3 * a + 2] = ub[2];
                }
                if (!has_ji) {
                    const double *xp = &m.X[3 * (size_t)c[a]];
                    xe[3 * a + 0] = xp[0]; xe[3 * a + 1] = xp[1]; xe[3 * a + 2] = xp[2];
                }
            }
            const double *ji = has_ji ? &m.jinv[36 * (size_t)e] : ji_loc;
            const double *wd = has_ji ? &m.wdet[4 * (size_t)e] : wd_loc;
            if (!has_ji) fs_tet10_geom_t(dN4, xe, ji_loc, wd_loc);
            double elam, emu;
            m.elem_lame((int)e, elam, emu);
            if (stress) stress((int)e, gp);
            else if (ub_ptr) fs_tet10_gp_stress_tl(ji, elam, emu, ube, ue, gp);
            else fs_tet10_gp_stress(ji, elam, emu, ue, gp);

            double mb[6] = {0, 0, 0, 0, 0, 0};
            double *me = &M_elem[24 * (size_t)e];
            for (int g = 0; g < 4; g++) {
                const double *sg = gp + 6 * g;
                const double f2 = sg[0] * sg[0] + sg[1] * sg[1] + sg[2] * sg[2]
                                + 2.0 * (sg[3] * sg[3] + sg[4] * sg[4] + sg[5] * sg[5]);
                if (f2 > lf2_all) lf2_all = f2;
                if (f2 > lf2_comp && fs_stress_has_compression(sg, 1e-5)) lf2_comp = f2;
                if (f2 > lf2_tens && fs_stress_has_tension(sg, 1e-5)) lf2_tens = f2;
                fs_buckle_pullback_gp(ji + 9 * g, wd[g], sg, Mpos);
                for (int k = 0; k < 6; k++) {
                    mb[k] += Mpos[k];
                    me[6 * g + k] = sign * Mpos[k];
                }
            }
            double *mbo = &Mbar[6 * (size_t)e];
            for (int k = 0; k < 6; k++) mbo[k] = mb[k];
        }
        slot_f2_all[(size_t)slot] = lf2_all;
        slot_f2_comp[(size_t)slot] = lf2_comp;
        slot_f2_tens[(size_t)slot] = lf2_tens;
    };

    if (fsspin::threads() > 1 && E >= 1024) {
        const int T = fsspin::threads();
        auto spin_fn = [&](int t) {
            const std::ptrdiff_t lo = (std::ptrdiff_t)E * t / T;
            const std::ptrdiff_t hi = (std::ptrdiff_t)E * (t + 1) / T;
            build_elem_range_id(t, lo, hi);
        };
        fsspin::pfor(T, spin_fn);
    } else {
#pragma omp parallel if (E > 1024)
        {
            const int np = omp_get_num_threads(), me = omp_get_thread_num();
            const std::ptrdiff_t lo = (std::ptrdiff_t)E * me / np;
            const std::ptrdiff_t hi = (std::ptrdiff_t)E * (me + 1) / np;
            build_elem_range_id(me, lo, hi);
        }
    }
    double max_f2_all = 0.0, max_f2_comp = 0.0, max_f2_tens = 0.0;
    for (int s = 0; s < n_slots; s++) {
        max_f2_all  = std::max(max_f2_all,  slot_f2_all[(size_t)s]);
        max_f2_comp = std::max(max_f2_comp, slot_f2_comp[(size_t)s]);
        max_f2_tens = std::max(max_f2_tens, slot_f2_tens[(size_t)s]);
    }
    has_compression = (max_f2_all > 0.0 && max_f2_comp > 1e-12 * max_f2_all);
    has_tension     = (max_f2_all > 0.0 && max_f2_tens > 1e-12 * max_f2_all);

    // Pack 4-element AVX2 batches per thread range (2 cats per range: inside, boundary)
#ifdef FS_HAVE_BATCH4
    cat.resize(2 * (size_t)nt);
    has_k = with_k && direct && m.slip.empty();
    auto geometry = [&](int e, double *ji, double *wd) { // true: a straight element, the same at all Gauss points
        if (has_ji) {
            std::memcpy(ji, &m.jinv[36 * (size_t)e], 36 * sizeof(double));
            std::memcpy(wd, &m.wdet[4 * (size_t)e], 4 * sizeof(double));
        } else {
            double xe[30];
            for (int a = 0; a < 10; a++) std::memcpy(xe + 3 * a, &m.X[3 * (size_t)m.tets[10 * (size_t)e + (size_t)a]], 3 * sizeof(double));
            fs_tet10_geom_t(dN4, xe, ji, wd);
        }
        double size = 0.0, off = 0.0, woff = 0.0;
        for (int k = 0; k < 9; k++) size = std::max(size, std::fabs(ji[k]));
        for (int g = 1; g < 4; g++) {
            woff = std::max(woff, std::fabs(wd[g] - wd[0]));
            for (int k = 0; k < 9; k++) off = std::max(off, std::fabs(ji[9 * g + k] - ji[k]));
        }
        return off <= 1e-7 * size && woff <= 1e-7 * std::fabs(wd[0]);
    };
    auto pack_range = [&](int r) {
        for (int side = 0; side < 2; side++) {
            std::vector<int> &el = side ? el_bd[r] : el_in[r];
            KgCat &kc = cat[2 * (size_t)r + (size_t)side];
            if (has_k) {
                double ji[36], wd[4];
                const auto curved = std::stable_partition(el.begin(), el.end(), [&](int e) { return geometry(e, ji, wd); });
                kc.nb_straight = curved == el.end() ? ((int)el.size() + 3) / 4 : (int)(curved - el.begin()) / 4;
                kc.geo.resize(4 * ((size_t)geo_straight * (size_t)kc.nb_straight + (size_t)geo_curved * (size_t)(((int)el.size() + 3) / 4 - kc.nb_straight)));
                double *to = kc.geo.data();
                for (int b = 0; b < ((int)el.size() + 3) / 4; b++) {
                    const bool straight = b < kc.nb_straight;
                    const int ng = straight ? 1 : 4;
                    for (int l = 0; l < 4; l++) {
                        const int e = el[(size_t)std::min(4 * b + l, (int)el.size() - 1)];
                        double lam, mu;
                        geometry(e, ji, wd);
                        m.elem_lame(e, lam, mu);
                        for (int k = 0; k < 9 * ng; k++) to[4 * k + l] = ji[k];
                        for (int g = 0; g < ng; g++) { to[4 * (9 * ng + g) + l] = wd[g] * lam; to[4 * (10 * ng + g) + l] = wd[g] * mu; }
                    }
                    to += 4 * (straight ? geo_straight : geo_curved);
                }
            }
            kc.n = (int)el.size();
            kc.nb = (kc.n + 3) / 4;
            kc.cn.resize(40 * (size_t)kc.nb);
            kc.M.resize(96 * (size_t)kc.nb);
            for (int b = 0; b < kc.nb; b++) {
                int *cn = &kc.cn[40 * (size_t)b];
                double *Mb = &kc.M[96 * (size_t)b];
                for (int l = 0; l < 4; l++) {
                    const int e = el[std::min(4 * b + l, kc.n - 1)];
                    const int *c = &m.tets[10 * (size_t)e];
                    for (int a = 0; a < 10; a++) cn[4 * a + l] = 3 * c[a];
                    const double *me = &M_elem[24 * (size_t)e];
                    for (int k = 0; k < 24; k++) Mb[4 * k + l] = me[k];
                }
            }
        }
    };
    if (fsspin::threads() > 1 && nt <= fsspin::threads() && E >= 1024) fsspin::pfor(nt, pack_range);
    else {
#pragma omp parallel for schedule(static, 1) if (E >= 1024)
        for (int r = 0; r < nt; r++) pack_range(r);
    }
    // With the batch-4 kernels the apply reads cat[].M only, so M_elem was just a staging buffer.
    if (!keep_elem) { M_elem.clear(); M_elem.shrink_to_fit(); }
#endif
    if (!direct) {
        u_tmp.resize(3 * (size_t)N + 1);
        u_tmp[3 * (size_t)N] = 0.0;
        f_tmp.resize(3 * (size_t)N);
    }
}

void KgOp::apply_columns(int nv, const double *const *x, double *const *kx, double *const *gx) const
{
#ifdef FS_HAVE_BATCH4
    if (!direct || (kx && !has_k)) fail("K_G: this operator has no direct product");
    auto run_r = [&](int r) {
        const int lo3 = 3 * nlo[r], hi3 = 3 * nlo[r + 1];
        for (int v = 0; v < nv; v++) {
            if (kx) std::fill(kx[v] + lo3, kx[v] + hi3, 0.0);
            std::fill(gx[v] + lo3, gx[v] + hi3, 0.0);
        }
        const KgCat &in = cat[2 * (size_t)r], &bd = cat[2 * (size_t)r + 1];
        if (kx) {
            run_k_kg_cat_block_t<false>(in, lo3, hi3, nv, x, kx, gx);
            run_k_kg_cat_block_t<true>(bd, lo3, hi3, nv, x, kx, gx);
        } else {
            run_kg_cat_block_t<false>(in, lo3, hi3, nv, x, gx);
            run_kg_cat_block_t<true>(bd, lo3, hi3, nv, x, gx);
        }
    };
    if (fsspin::threads() > 1 && nt <= fsspin::threads() && m.n_nodes >= 512) fsspin::pfor(nt, run_r);
    else {
#pragma omp parallel for schedule(static, 1) if (m.n_nodes > FS_PAR_MIN / 8)
        for (int r = 0; r < nt; r++) run_r(r);
    }
    if (pressure) for (int v = 0; v < nv; v++) pressure->add(x[v], gx[v], negate ? 1.0 : -1.0);
    for (int v = 0; v < nv; v++)
        for (int i : fix_dofs) { gx[v][i] = 0.0; if (kx) kx[v][i] = 0.0; }
#else
    (void)nv; (void)x; (void)kx; (void)gx;
    fail("K_G: this operator has no direct product");
#endif
}

void KgOp::apply(const Vec &x, Vec &y) const
{
    apply_block(1, &x, &y);
}

void KgOp::apply_block(int nv, const Vec *X, Vec *Y) const
{
    if (nv <= 0) return;
    const int n = m.nq(), N = m.n_nodes;
    for (int v = 0; v < nv; v++) Y[v].resize((size_t)n);

    // Direct fast path: no slaves, no transform, qn[k] == k, X[v] zero on fixed DOFs
    bool use_direct = direct;
    if (use_direct) {
        for (int v = 0; v < nv && use_direct; v++)
            for (int i : fix_dofs)
                if (X[v][i] != 0.0) { use_direct = false; break; }
    }

    auto elements = [&](int nv, const double *const *up, double *const *fp) { // fp = the sum of the element products with up
        auto run_r = [&](int r) {
            const int lo = nlo[r], hi = nlo[r + 1];
            const int lo3 = 3 * lo, hi3 = 3 * hi;
            for (int v = 0; v < nv; v++) std::fill(fp[v] + lo3, fp[v] + hi3, 0.0);
#ifdef FS_HAVE_BATCH4
            run_kg_cat_block_t<false>(cat[2 * (size_t)r],     lo3, hi3, nv, up, fp);
            run_kg_cat_block_t<true>( cat[2 * (size_t)r + 1], lo3, hi3, nv, up, fp);
#else
            double ue[30], fe[30];
            for (int side = 0; side < 2; side++) {
                const auto &el = side ? el_bd[r] : el_in[r];
                for (int e : el) {
                    const int *c = &m.tets[10 * (size_t)e];
                    const double *me = &M_elem[24 * (size_t)e];
                    for (int v = 0; v < nv; v++) {
                        for (int a = 0; a < 10; a++) {
                            const double *s = up[v] + 3 * (size_t)c[a];
                            ue[3 * a] = s[0]; ue[3 * a + 1] = s[1]; ue[3 * a + 2] = s[2];
                        }
                        fs_tet10_kg_apply(me, ue, fe);
                        for (int a = 0; a < 10; a++) {
                            const int p = 3 * c[a];
                            if (side && (p < lo3 || p >= hi3)) continue;
                            fp[v][p] += fe[3 * a]; fp[v][p + 1] += fe[3 * a + 1]; fp[v][p + 2] += fe[3 * a + 2];
                        }
                    }
                }
            }
#endif
        };
        if (fsspin::threads() > 1 && nt <= fsspin::threads() && N >= 512) fsspin::pfor(nt, run_r);
        else {
#pragma omp parallel for schedule(static, 1) if (N > FS_PAR_MIN / 8)
            for (int r = 0; r < nt; r++) run_r(r);
        }
    };

    if (use_direct) {
        // Ensure every input vector has 1 spare double at the end for 4-wide unaligned gather (or use padded copy only if needed)
        const double *up_stk[64];
        double *fp_stk[64];
        std::vector<const double *> up_vec;
        std::vector<double *> fp_vec;
        const double **up = up_stk;
        double **fp = fp_stk;
        if (nv > 64) {
            up_vec.resize((size_t)nv);
            fp_vec.resize((size_t)nv);
            up = up_vec.data();
            fp = fp_vec.data();
        }
        std::vector<Vec> padded;
        for (int v = 0; v < nv; v++) {
            // Note: AVX2 gather loads 4 doubles at cn[a] = 3*node; for the very last node (N-1), 3*(N-1)+3 == 3*N.
            // To avoid reading 1 double past Vec end, check capacity or use safe scalar last-node / padded copy.
            if (X[v].capacity() > (size_t)n) {
                up[v] = X[v].data();
            } else {
                if (padded.empty()) padded.resize((size_t)nv);
                padded[(size_t)v].resize((size_t)n + 1);
                std::memcpy(padded[(size_t)v].data(), X[v].data(), (size_t)n * sizeof(double));
                padded[(size_t)v][(size_t)n] = 0.0;
                up[v] = padded[(size_t)v].data();
            }
            fp[v] = Y[v].data();
        }
        elements(nv, up, fp);
        if (pressure) for (int v = 0; v < nv; v++) pressure->add(up[v], fp[v], negate ? 1.0 : -1.0);
        for (int v = 0; v < nv; v++)
            for (int i : fix_dofs) Y[v][i] = 0.0;
        return;
    }

    // General path (rigid-body slaves, *TRANSFORM, or non-zero fixed entries in X)
    Vec xm((size_t)n);
    for (int v = 0; v < nv; v++) {
        for (int i = 0; i < n; i++) xm[i] = fixed[i] ? 0.0 : X[v][i];
        m.expand(xm, u_tmp);
        if (u_tmp.size() < 3 * (size_t)N + 1) u_tmp.resize(3 * (size_t)N + 1, 0.0);
        u_tmp[3 * (size_t)N] = 0.0;
        f_tmp.resize(3 * (size_t)N);
        const double *up1 = u_tmp.data();
        double *fp1 = f_tmp.data();
        elements(1, &up1, &fp1);
        if (pressure) pressure->add(up1, fp1, negate ? 1.0 : -1.0);
        m.restrict(f_tmp, Y[v]);
        for (int i : fix_dofs) Y[v][i] = 0.0;
    }
}

// ---------------------------------------------------------------- Top-level Buckling Solver
BuckleOut solve_buckle(const Model &m, const SolveOpts &so, const BuckleOpts &bo)
{
    BuckleOut out;
    // Locate the *BUCKLE step (last buckle step if multiple)
    int buckle_step = -1;
    for (int s = 0; s < (int)m.step_data.size(); s++)
        if (m.step_data[(size_t)s].is_buckle) buckle_step = s;
    if (buckle_step < 0) fail("solve_buckle called on a model with no *BUCKLE step");

    const auto &bsd = m.step_data[(size_t)buckle_step];
    const int nev = std::max(1, bsd.buckle_nev);
    out.nev_requested = nev;
    const double eig_tol = (env_num("FS_BUCKLE_TOL", 0.0) > 0.0) ? env_num("FS_BUCKLE_TOL", 1e-6) : bo.eig_tol;
    // The error of a factor goes with the square of its residual: 1e-4 is far below what a result shows. It follows a tighter eig_tol.
    const double shown_tol = std::max(eig_tol, std::min(1e-4, 10.0 * eig_tol));
    const double preload_tol = std::min(so.tol, bo.preload_tol);
    const int n = m.nq();

    // Stage 1: Linear preload solve retaining K and p-multigrid preconditioner M
    const bool dead = dead_loads_only(m, buckle_step);
    const bool use_general = (m.needs_general_solver() && !dead) || (bo.on_step && buckle_step > 0); // the fast path solves only the *BUCKLE step
    std::unique_ptr<FastPreloadState> fast_st;
#ifdef FS_HAS_NONLINEAR
    std::unique_ptr<NlSolidProblem> nl_prob;
    std::unique_ptr<NlBucklePreloadOut> gen_st;
#endif

    const LinOp *K_op = nullptr;
    const LinOp *M_op = nullptr;
    const MfOp *mf_ptr = nullptr;
    const Coarse *co_ptr = nullptr;
    const OrderedAmg *co_amg = nullptr;
    const Csr *co_Kc_ptr = nullptr;
    std::vector<char> step_fixed = m.fixed;
    ConstraintProj proj, proj_ties; // proj_ties: proj and the ties, exact in the eigenproblem (K holds them as stiff springs)

    // On the device: a part of the fast path, and one that is with the general solver only for its several linear materials
    bool device = (!use_general || !m.needs_general_beyond_materials()) && device_part(m, bo);
    if (!use_general) {
        fast_st = std::make_unique<FastPreloadState>(solve_fast_preload(m, dead ? with_dead_loads(m, buckle_step) : m.F[(size_t)buckle_step], so, preload_tol, bo.free_geometry, device, bo.verbose));
        device = device && fast_st->cycle && !fast_st->chol; // it decides
        out.q_preload = fast_st->q_preload;
        out.preload_iters = fast_st->iters;
        out.preload_rel_res = fast_st->rel_res;
        out.t_setup = fast_st->t_setup;
        out.t_preload = fast_st->t_preload;
        out.equations = fast_st->equations;
        out.precond_info = fast_st->precond_info;
        K_op = fast_st->mf.get();
        M_op = &fast_st->precond();
        mf_ptr = fast_st->mf.get();
        if (fast_st->pmg) {
            co_ptr = &fast_st->pmg->co;
            co_amg = fast_st->pmg->amg.get();
            co_Kc_ptr = fast_st->pmg->Kc.get();
        }
        proj = fast_st->proj;
    } else {
#ifdef FS_HAS_NONLINEAR
        device = device && (m.C.empty() || spring_nodes(m).empty()); // see solve_fast_preload
        nl_prob = std::make_unique<NlSolidProblem>(m);
        gen_st = std::make_unique<NlBucklePreloadOut>(
            solve_buckle_preload_general(*nl_prob, buckle_step, preload_tol, std::min(so.maxiter, 1000), bo.verbose || so.verbose,
                                         bo.on_step ? [&](int s, const Vec &q) { bo.on_step(*nl_prob, s, q); } : std::function<void(int, const Vec &)>()));
        out.q_preload = gen_st->q_preload;
        out.preload_iters = gen_st->preload_iters;
        out.preload_rel_res = gen_st->preload_rel_res;
        out.t_setup = gen_st->t_setup;
        out.t_preload = gen_st->t_preload;
        out.equations = gen_st->ctx.equations_label();
        step_fixed = gen_st->ctx.fixed();
        K_op = &gen_st->ctx.K();
        M_op = &gen_st->ctx.M();
        co_ptr = &gen_st->ctx.coarse();
        co_amg = gen_st->ctx.coarse_amg();
        co_Kc_ptr = gen_st->ctx.coarse_K();
        const size_t n_eq = step_constraints(m, buckle_step, gen_st->ctx, proj, proj_ties);
        if (m.has_tie) out.preload_iters += close_ties(m, *K_op, *M_op, proj_ties, n_eq, preload_tol, out.q_preload);
#else
        fail("general solver is not enabled in this build");
#endif
    }

    const ConstraintProj &fine_proj = m.has_tie ? proj_ties : proj; // the coarse start leaves the ties to its stiffness

    // Expand preload displacement and compute nodal preload stress
    m.expand(out.q_preload, out.u_preload);
#ifdef FS_HAS_NONLINEAR
    if (use_general && nl_prob) {
        nl_prob->compute_nodal_stress(out.q_preload, out.s_preload);
    } else
#endif
    {
        nodal_stress(m, out.u_preload, out.s_preload);
    }

    // Stage 2: Build pulled-back K_G(sigma_0) (negate=true so apply() directly computes (-K_G) x) + exact tet4 Mbar
    double t0 = now_sec();
    Vec u_base;
    const Vec *u_base_ptr = nullptr;
#ifdef FS_HAS_NONLINEAR
    if (use_general && gen_st && gen_st->is_perturbation && !gen_st->q_base.empty()) {
        nl_prob->expand_total(gen_st->q_base, u_base);
        u_base_ptr = &u_base;
    }
#endif
    std::function<void(int, double *)> stress;
#ifdef FS_HAS_NONLINEAR
    if (nl_prob && (m.has_aniso || m.has_law || m.has_eigenstrain || m.has_hyperelastic || m.has_plastic)) {
        nl_prob->start_load_stress(u_base_ptr ? u_base.data() : nullptr, out.u_preload.data());
        stress = [&](int e, double *gp) { nl_prob->load_stress(e, u_base_ptr ? u_base.data() : nullptr, out.u_preload.data(), gp); };
    }
#endif
    KgOp neg_kg(m, out.u_preload, step_fixed, mf_ptr, /*negate=*/true, u_base_ptr, stress, /*with_k=*/fast_st && fast_st->chol, /*keep_elem=*/device);
    bool rim_unclear = false;
    if (!bsd.face_loads.empty()) {
        neg_kg.pressure = std::make_unique<PressureTerm>(m, bsd, u_base_ptr, &step_fixed);
        rim_unclear = neg_kg.pressure->edges.unclear;
        if (neg_kg.pressure->node.empty()) neg_kg.pressure.reset();
    }
    out.pressure_turns = (bool)neg_kg.pressure;
#ifdef FS_HAS_NONLINEAR
    if (gen_st && gen_st->is_perturbation) // the pressure of the preload is in K
        for (int s = 0; s < buckle_step; s++) out.pressure_turns |= !m.step_data[(size_t)s].face_loads.empty();
    rim_unclear |= nl_prob && nl_prob->pressure_edge_unclear();
#endif
    if (rim_unclear) out.pressure_turns = false;
    out.pressure_unclear = rim_unclear;
    out.t_kg_build = now_sec() - t0;
    const bool may_factor = fast_st && !fast_st->chol && fast_st->proj.mode != ConstraintProj::Rigid && n <= StiffChol::max_dofs();
    std::unique_ptr<BuckleDev> dev;
    if (device && neg_kg.direct && !neg_kg.M_elem.empty() && (neg_kg.has_compression || (bo.include_negative && neg_kg.has_tension))) {
        const double td = now_sec();
        const int cols = nev + std::min(std::max(2, nev / 4), 4); // as the coarse start finds
        if (n - (int)std::count(step_fixed.begin(), step_fixed.end(), 1) - (int)fine_proj.C.size() > 4 * cols) try {
            dev = buckle_dev_maker(BuckleDevIn{m, step_fixed, neg_kg.M_elem, neg_kg.pressure.get(), device_rows(m, fine_proj, n), cols, eig_tol, bo.verbose});
            out.precond_info += "modes on " + dev->name() + "\n";
        } catch (const BuckleDevError &e) {
            if (bo.verbose) std::fprintf(stderr, "  the modes stay on the CPU: %s\n", e.what());
        }
        out.t_setup += now_sec() - td;
    }
#ifdef FS_HAVE_BATCH4
    NoInitVec<double>().swap(neg_kg.M_elem);
#endif
    if (bo.free_geometry && mf_ptr && !may_factor && mfop_release_geometry(*mf_ptr)) {
        // K holds its own compact geometry, K_G its pulled-back M_elem and the preload stress is done: nothing reads m's
        Model &mw = const_cast<Model &>(m);
        mw.jinv.release();
        NoInitVec<double>().swap(mw.wdet);
    }

    // Fast pure-tension check. Without compression a pressure alone buckles nothing: its factors are near E / p.
    if (!neg_kg.has_compression && (!bo.include_negative || !neg_kg.has_tension)) {
        out.pure_tension = true;
        return out;
    }

    // Stage 3: Prevent OpenMP oversubscription while fsspin team is active on the fast path
    SpinScope spin_scope(!use_general);

    // Stage 3a: Exact tet4 coarse warm-start
    auto coarse_pass = [&](double sign_dir, int want_nev, std::vector<double> &theta) -> std::vector<Vec> {
        const int m_block = want_nev + std::min(std::max(2, want_nev / 4), 4);
        std::vector<Vec> X0;
        const bool want_coarse = co_ptr && co_amg && (env_num("FS_BUCKLE_COARSE", 1) != 0) && (m.n_elems >= 32);
        if (want_coarse) {
            double tc0 = now_sec();
            double c_tol = std::max(1e-2, 100.0 * eig_tol);
            if (const char *s = std::getenv("FS_BUCKLE_CTOL")) {
                double v = std::strtod(s, nullptr);
                if (v > 0.0) c_tol = v;
            }
            const CoarseKgOp c_kg(co_ptr->mc, neg_kg.Mbar, -sign_dir);
            X0 = coarse_guess(m, *co_ptr, *co_amg, co_Kc_ptr, !use_general, proj, fine_proj,
                              [&](int nv, const Vec *Xi, Vec *Yi) { c_kg.apply_block(nv, Xi, Yi); },
                              want_nev, m_block, c_tol, bo.coarse_max_iters, bo.verbose, out.coarse_iters, &theta);
            out.t_coarse_eig += now_sec() - tc0;
        }
        return X0;
    };
    // Helper to run one LOBPCG sign pass: sign_dir = +1 finds positive buckling factors (largest theta of (-K_G) = theta K);
    // sign_dir = -1 finds negative buckling factors (largest theta of (+K_G) = theta K, giving lambda = -1/theta).
    // X0: the start vectors (coarse start, or those of an earlier pass); floor: see run_lobpcg.
    auto solve_sign_pass = [&](double sign_dir, int want_nev, const char *tag, std::vector<Vec> X0, int limit, double floor) -> LobpcgOut {
        int m_block_fine = want_nev + std::min(std::max(2, want_nev / 4), 4);
        std::vector<Vec> X_all;
        if (dev) X_all.swap(X0); // a block has room for the guards
        if (!X0.empty() || !X_all.empty()) {
            const int default_fg = std::min(std::max(1, want_nev / 8), 3);
            const int fg = env_num("FS_BUCKLE_FINE_GUARD", default_fg);
            if (fg >= 0) {
                m_block_fine = want_nev + fg;
                if ((int)X0.size() > m_block_fine) X0.resize((size_t)m_block_fine);
            }
        }

        // Stage 3b: Fine tet10 block-batched LOBPCG
        double tf0 = now_sec();
        auto apply_Kf_blk = [&](int nv, const Vec *Xi, Vec *Yi) {
            if (mf_ptr && K_op == mf_ptr) {
                mf_ptr->apply_block(nv, Xi, Yi);
            } else {
                for (int v = 0; v < nv; v++) K_op->apply(Xi[v], Yi[v]);
            }
        };
        auto apply_Gf_blk = [&](int nv, const Vec *Xi, Vec *Yi) {
            neg_kg.apply_block(nv, Xi, Yi);
            if (sign_dir < 0.0) {
                for (int v = 0; v < nv; v++) {
                    double *yv = Yi[v].data();
                    bk_vfor(n, [=](std::ptrdiff_t i) { yv[i] = -yv[i]; });
                }
            }
        };

        // The device takes the steps; what it finds is weighed here, with the exact products. The steps go on here if it stalls or errs.
        if (dev) {
            std::vector<Vec> Xd = std::move(X_all);
            for (size_t v = 0; v < Xd.size(); v++) { ensure_pad(Xd[v], n); fine_proj.project_primal(Xd[v]); }
            for (uint64_t id = 0; (int)Xd.size() < want_nev + std::min(std::max(2, want_nev / 4), 4); id++) {
                Xd.emplace_back();
                prep_vec(Xd.back(), n);
                fill_random_vec(Xd.back(), id, fine_proj);
            }
            try {
                BuckleDevOut d = dev->solve(sign_dir, want_nev, Xd, eig_tol, limit, floor, tag);
                out.fine_iters += d.iters;
                LobpcgOut f;
                Vec Mr;
                const double off = weigh(d, f, n, want_nev, apply_Kf_blk, apply_Gf_blk, [&](Vec &r) {
                    fine_proj.mask_fixed(r);
                    if (fine_proj.mode != ConstraintProj::Plain) fine_proj.project_dual(r);
                    M_op->apply(r, Mr);
                    fine_proj.project_primal(Mr);
                    return blas::dot(r, Mr);
                });
                double worst = 0.0; // a mode below the floor even with its error is not wanted, see run_lobpcg
                for (int j = 0; j < want_nev; j++)
                    if (const double t = f.theta[(size_t)j], e = f.res[(size_t)j]; !(floor > 0.0 && t + 3.0 * e * std::max(std::fabs(t), 1e-30) < floor)) worst = std::max(worst, e);
                if (bo.verbose) std::fprintf(stderr, "  [%s] %d steps on the device%s, its thetas are off by %.1e, largest error %.1e\n", tag, d.iters, d.stalled ? ", stalled" : "", off, worst);
                if (!d.stalled && off <= 1e-4 && worst <= shown_tol) {
                    out.t_fine_eig += now_sec() - tf0;
                    return f;
                }
                X0 = std::move(f.X);
            } catch (const BuckleDevError &e) {
                if (bo.verbose) std::fprintf(stderr, "  [%s] goes on on the CPU: %s\n", tag, e.what());
                X0 = std::move(Xd);
                dev.reset();
            }
            if ((int)X0.size() > m_block_fine) X0.resize((size_t)m_block_fine);
        }

        LobpcgOut fin = run_lobpcg(n, want_nev, m_block_fine, apply_Kf_blk, apply_Gf_blk,
                                   *M_op, fine_proj, std::move(X0), eig_tol, limit, bo.verbose, tag, floor);
        out.fine_iters += fin.iters;
        out.t_fine_eig += now_sec() - tf0;
        return fin;
    };

    struct ModeItem { double factor; int pass, j; double res; double stop = 0.0; };
    std::vector<ModeItem> items;
    struct Pass { double dir; const char *tag; LobpcgOut fin; std::vector<Vec> X0; std::vector<double> theta0; };
    std::vector<Pass> passes;
    if (neg_kg.has_compression) passes.push_back({+1.0, "fine+", {}, {}, {}});
    if (bo.include_negative && neg_kg.has_tension) passes.push_back({-1.0, "fine-", {}, {}, {}});

    // The nev modes nearest to zero of all passes.
    auto rank_modes = [&]() {
        items.clear();
        for (int p = 0; p < (int)passes.size(); p++) {
            const LobpcgOut &f = passes[(size_t)p].fin;
            for (int j = 0, k = 0; j < (int)f.theta.size() && k < nev; j++)
                if (f.theta[(size_t)j] > 1e-18) { items.push_back({passes[(size_t)p].dir / f.theta[(size_t)j], p, j, f.res[(size_t)j]}); k++; }
        }
        if (bo.include_negative)
            std::sort(items.begin(), items.end(), [](const ModeItem &a, const ModeItem &b) { return std::fabs(a.factor) < std::fabs(b.factor); });
    };
    // Modes of pass p that are still moving and count: a true factor lies within the residual of the one found, so a
    // mode that stays behind the nev nearest ones even then never reaches the result (small spots at a clamped end
    // under tension have such modes, at a hundred times the factor of the part).
    auto open_modes = [&](int p) {
        const double last = (int)items.size() > nev ? std::fabs(items[(size_t)nev - 1].factor) : 1e300;
        int k = 0;
        for (const ModeItem &it : items)
            k += it.pass == p && !(it.res <= std::max(shown_tol, it.stop)) && !(std::fabs(it.factor) > last * (1.0 + 3.0 * it.res));
        return k;
    };
    const int long_limit = 4 * bo.max_eig_iters; // with the factor each iteration counts
    // Only the nev largest |theta| of both signs count. The tet4 space lies in the tet10 space, so the nev-th coarse Ritz value
    // is a lower bound of the nev-th fine one: a floor for both passes (not with a pressure, which the coarse start leaves out). The sign with the larger values goes first, and what
    // it finds raises the floor of the other.
    double floor = 0.0;
    bool direct = fast_st && fast_st->chol;
    if (direct) {
        const double tf0 = now_sec();
        // Smooth fields for the start: products of Chebyshev polynomials over the box of the part, with random factors.
        double lo[3], hi[3];
        for (int d = 0; d < 3; d++) {
            lo[d] = 1e300; hi[d] = -1e300;
            for (int k = 0; k < m.n_nodes; k++) { lo[d] = std::min(lo[d], m.X[3 * (size_t)k + d]); hi[d] = std::max(hi[d], m.X[3 * (size_t)k + d]); }
        }
        const StartFields smooth = [&](int nb, double *const *v, bool add) {
            constexpr int most = 6, terms = (most + 1) * (most + 2) * (most + 3) / 6, wide = 16;
            const int deg = add ? 3 : most;
            std::vector<double> tbuf;
            for (int j0 = 0; j0 < nb; j0 += wide) {
                const int w = std::min(wide, nb - j0);
                double c[terms][3 * wide] = {};
                for (int j = 0; j < w; j++) {
                    double *x = v[j0 + j];
                    double size = 1.0;
                    if (add) {
                        size = 1e-2 * std::sqrt(block_dot_ptr(&x, 1, &x, 1, n, false, tbuf)(0, 0) / std::max(n, 1));
                    } else {
                        fill_random_vec(x, n, (uint64_t)(j0 + j), fine_proj);
                        bk_vfor(n, [p = x](std::ptrdiff_t i) { p[i] *= 1e-3; }); // no mode is left out
                    }
                    uint64_t z = 0x9E3779B97F4A7C15ULL * (uint64_t)(j0 + j + 1);
                    for (int d = 0; d < 3; d++) {
                        int t = 0;
                        for (int a = 0; a <= deg; a++)
                            for (int b = 0; a + b <= deg; b++)
                                for (int e = 0; a + b + e <= deg; e++) {
                                    z ^= z << 13; z ^= z >> 7; z ^= z << 17;
                                    c[t++][3 * j + d] = size * ((double)(z >> 11) * (1.0 / 9007199254740992.0) - 0.5) / (1.0 + a + b + e);
                                }
                    }
                }
                bk_vfor(m.n_nodes, [&](std::ptrdiff_t k) {
                    const int q = m.qn[(size_t)k];
                    if (q < 0) return;
                    double T[3][most + 1], y[3 * wide] = {};
                    for (int d = 0; d < 3; d++) {
                        const double x = hi[d] > lo[d] ? 2.0 * (m.X[3 * (size_t)k + d] - lo[d]) / (hi[d] - lo[d]) - 1.0 : 0.0;
                        T[d][0] = 1.0;
                        T[d][1] = x;
                        for (int a = 2; a <= deg; a++) T[d][a] = 2.0 * x * T[d][a - 1] - T[d][a - 2];
                    }
                    int t = 0;
                    for (int a = 0; a <= deg; a++)
                        for (int b = 0; a + b <= deg; b++) {
                            const double ab = T[0][a] * T[1][b];
                            for (int e = 0; a + b + e <= deg; e++, t++) {
                                const double f = ab * T[2][e];
                                for (int i = 0; i < 3 * w; i++) y[i] += f * c[t][i];
                            }
                        }
                    for (int d = 0; d < 3; d++)
                        if (!fine_proj.fixed[3 * (size_t)q + d])
                            for (int j = 0; j < w; j++) v[j0 + j][3 * (size_t)q + d] += y[3 * j + d];
                });
            }
        };
        std::vector<Vec> copy_x, copy_k, copy_g;
        const auto products = [&](int nv, const double *const *x, double *const *kx, double *const *gx) { // K x (if asked for) and -K_G x
            if (neg_kg.has_k) { neg_kg.apply_columns(nv, x, kx, gx); return; }
            for (std::vector<Vec> *A : {&copy_x, &copy_k, &copy_g})
                for (size_t v = A->size(); v < (size_t)nv; v++) { A->emplace_back(); prep_vec(A->back(), n); }
            auto copy = [n](const double *from, double *to) { bk_vfor(n, [=](std::ptrdiff_t i) { to[i] = from[i]; }); };
            for (int v = 0; v < nv; v++) copy(x[v], copy_x[(size_t)v].data());
            if (kx) mf_ptr->apply_block(nv, copy_x.data(), copy_k.data());
            neg_kg.apply_block(nv, copy_x.data(), copy_g.data());
            for (int v = 0; v < nv; v++) { if (kx) copy(copy_k[(size_t)v].data(), kx[v]); copy(copy_g[(size_t)v].data(), gx[v]); }
        };
        auto search = [&](auto real) {
            return run_davidson<decltype(real)>(n, nev, bo.include_negative, products, *fast_st->chol, fine_proj, smooth,
                                                fast_st->soft, shown_tol, bo.max_eig_iters, bo.verbose);
        };
        LobpcgOut f = fast_st->chol->single && shown_tol >= 1e-6 ? search(0.0f) : search(0.0);
        out.fine_iters = f.iters;
        out.t_fine_eig += now_sec() - tf0;
        for (int j = 0; j < (int)f.theta.size(); j++)
            if (bo.include_negative ? std::fabs(f.theta[(size_t)j]) > 1e-18 : f.theta[(size_t)j] > 1e-18)
                items.push_back({1.0 / f.theta[(size_t)j], 0, j, f.res[(size_t)j], f.stop[(size_t)j]});
        std::vector<Pass> each;
        each.swap(passes);
        passes.push_back({+1.0, "direct", std::move(f), {}, {}});
        if (open_modes(0)) { // one sign at a time, from the best vectors and still with the factor
            direct = false;
            items.clear();
            LobpcgOut &g = passes[0].fin;
            for (Pass &p : each)
                for (size_t j = 0; j < g.X.size(); j++)
                    if (g.theta[j] * p.dir > 0.0) p.X0.push_back(std::move(g.X[j]));
            passes.swap(each);
        }
    }
    if (!direct) for (Pass &p : passes) if (p.X0.empty()) p.X0 = coarse_pass(p.dir, nev, p.theta0);
    if (passes.size() == 2) {
        std::vector<double> t = passes[0].theta0;
        t.insert(t.end(), passes[1].theta0.begin(), passes[1].theta0.end());
        std::sort(t.begin(), t.end(), std::greater<double>());
        if (!neg_kg.pressure && (int)t.size() >= nev && t[(size_t)nev - 1] > 0.0) floor = 0.9 * t[(size_t)nev - 1]; // 0.9: curved elements
        auto sum = [&](const Pass &p) { double s = 0.0; for (int j = 0; j < nev && j < (int)p.theta0.size(); j++) s += std::max(p.theta0[(size_t)j], 0.0); return s; };
        if (sum(passes[1]) > sum(passes[0])) std::swap(passes[0], passes[1]);
    }
    if (!direct) for (Pass &p : passes) {
        p.fin = solve_sign_pass(p.dir, nev, p.tag, std::move(p.X0), bo.max_eig_iters, floor);
        rank_modes();
        // A Ritz value is a lower bound whether it has converged or not.
        if (passes.size() == 2 && (int)items.size() >= nev) floor = std::max(floor, (1.0 - 1e-6) / std::fabs(items[(size_t)nev - 1].factor));
    }
    for (int p = 0; p < (int)passes.size(); p++) {
        if (direct || !open_modes(p)) continue;
        if (may_factor && !fast_st->chol && (fast_st->chol = StiffChol::make(m))) M_op = fast_st->chol.get();
        Pass &P = passes[(size_t)p];
        P.fin = solve_sign_pass(P.dir, nev, P.tag, std::move(P.fin.X), long_limit, floor);
        rank_modes();
    }
    for (int p = 0; p < (int)passes.size(); p++)
        if (const int k = open_modes(p)) {
            if (fast_st) fail_unsprung(m, (bool)fast_st->chol);
            fail("the buckling modes did not converge: " + std::to_string(k) + " of " + std::to_string(nev) + " after "
                 + std::to_string(out.fine_iters) + " iterations; ask for fewer modes, or mesh the part again without very thin or flat elements");
        }
    if (!bo.include_negative && items.empty()) out.pure_tension = true;
    if ((int)items.size() > nev) items.resize((size_t)nev);

    double te0 = now_sec();
    out.factors.reserve(items.size());
    out.modes_q.reserve(items.size());
    out.modes_u.reserve(items.size());
    out.mode_res.reserve(items.size());
    for (auto &it : items) {
        Vec u;
        Vec &q = passes[(size_t)it.pass].fin.X[(size_t)it.j];
        m.expand(q, u);
        out.factors.push_back(it.factor);
        out.modes_q.push_back(std::move(q));
        out.modes_u.push_back(std::move(u));
        out.mode_res.push_back(it.res);
        if (!m.C.empty() && fast_st && only_moves(m, out.modes_u.back()))
            fail("buckling mode " + std::to_string(out.modes_u.size()) + " moves the part without bending it, so its factor means nothing: the equations of the part do not hold it well enough; add a support, or check the equations");
    }
    if (neg_kg.pressure && !neg_kg.pressure->edges.edge.empty() && !out.factors.empty()) {
        // phi' K phi = 1 = factor x phi' G phi, so this is the share of the edges in the first factor
        const Vec &u = out.modes_u[0];
        Vec y(3 * (size_t)m.n_nodes, 0.0);
        neg_kg.pressure->edges.add(u.data(), y.data(), 1.0);
        double share = 0.0;
        for (size_t i = 0; i < y.size(); i++) share += out.factors[0] * u[i] * y[i];
        share = std::fabs(share);
        if (share > 1e-6)
            std::fprintf(stderr, "a face under pressure has a free edge, or a neighbour with another pressure: there the pressure keeps its direction, elsewhere it turns with the wall (that edge: %.2g %% of factor 1)\n", 100.0 * share);
    }
    out.t_fine_eig += now_sec() - te0;
    return out;
}

#ifdef FS_HAS_NONLINEAR
namespace {

// The rigid motions that K resists by less than soft G. `has`: the multiple of G that K contains and that does not count.
struct FreeMotions {
    std::vector<Vec> R, GR; // R' G R = 1, R' (K - has G) R = diag(k)
    std::vector<double> k;
    double has = 0.0;
    double shift = 0.0;     // K + shift G is positive on them; 0 where K contains enough of G
    bool slight = true;     // the load hardly acts on any rigid motion

    FreeMotions(const std::vector<Vec> &rigid, const LinOp &K, const BlockOp &G, const ConstraintProj &P, double soft, double has_)
        : has(has_)
    {
        const int c = (int)rigid.size();
        if (!c || !(soft > 0.0)) return;
        std::vector<Vec> V = rigid, KV((size_t)c), GV((size_t)c);
        for (Vec &v : V) P.project_primal(v);
        for (int j = 0; j < c; j++) K.apply(V[(size_t)j], KV[(size_t)j]);
        G(c, V.data(), GV.data());
        Eigen::MatrixXd N(c, c), E(c, c);
        for (int i = 0; i < c; i++)
            for (int j = 0; j < c; j++) {
                N(i, j) = blas::dot(V[(size_t)i], GV[(size_t)j]);
                E(i, j) = blas::dot(V[(size_t)i], KV[(size_t)j]);
            }
        // An orthonormal basis; what the supports or rows have taken away whole has no mass and drops out
        Eigen::VectorXd d(c);
        for (int i = 0; i < c; i++) d(i) = N(i, i) > 0.0 ? 1.0 / std::sqrt(N(i, i)) : 0.0;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> en(d.asDiagonal() * (0.5 * (N + N.transpose())) * d.asDiagonal());
        if (en.info() != Eigen::Success) return;
        Eigen::MatrixXd B(c, c);
        int nb = 0;
        for (int i = 0; i < c; i++)
            if (en.eigenvalues()(i) > 1e-10) B.col(nb++) = d.asDiagonal() * en.eigenvectors().col(i) / std::sqrt(en.eigenvalues()(i));
        if (!nb) return;
        B.conservativeResize(c, nb);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ek(B.transpose() * (0.5 * (E + E.transpose())) * B);
        if (ek.info() != Eigen::Success) return;
        const Eigen::MatrixXd T = B * ek.eigenvectors();
        for (int j = 0; j < nb; j++) slight = slight && std::fabs(ek.eigenvalues()(j) - has) < 0.1 * soft;
        if (!(has > 0.0)) shift = soft;
        for (int j = 0; j < nb && ek.eigenvalues()(j) - has < soft; j++) {
            Vec r(rigid[0].size(), 0.0), g(r.size(), 0.0);
            for (int i = 0; i < c; i++) {
                blas::axpy(T(i, j), V[(size_t)i], r);
                blas::axpy(T(i, j), GV[(size_t)i], g);
            }
            R.push_back(std::move(r));
            GR.push_back(std::move(g));
            k.push_back(ek.eigenvalues()(j) - has);
            if (!(has > 0.0)) shift = std::max(shift, 10.0 * std::fabs(k.back()));
        }
        held_by = soft;
        if (R.empty()) shift = 0.0;
    }
    bool unheld() const // all six are free and at least the three translations meet nothing (a load may resist or help the turning)
    {
        return k.size() == 6 && std::count_if(k.begin(), k.end(), [&](double v) { return std::fabs(v) < 1e-7 * held_by; }) >= 3;
    }
private:
    double held_by = 0.0;
};

struct ShiftedOp : LinOp { // K + s G
    const LinOp &K;
    const BlockOp &G;
    double s;
    mutable Vec g;
    ShiftedOp(const LinOp &K_, const BlockOp &G_, double s_) : K(K_), G(G_), s(s_) {}
    int size() const override { return K.size(); }
    void apply(const Vec &x, Vec &y) const override
    {
        K.apply(x, y);
        if (!(s > 0.0)) return;
        G(1, &x, &g);
        for (int i = 0; i < K.size(); i++) y[(size_t)i] += s * g[(size_t)i];
    }
};

// M that keeps the rows C x = 0: M - M C' (C M C')^-1 C M, the inverse on their kernel where M is that of the matrix alone
// (constraint preconditioner: C. Keller, N.I.M. Gould, A.J. Wathen, SIAM J. Matrix Anal. Appl. 21, 2000). The orthogonal
// projection of M instead lets a part that only the rows hold swing as if nothing held it.
struct RowPrecond : LinOp {
    const LinOp &M;
    std::vector<std::vector<std::pair<int, double>>> C;
    std::vector<Vec> MC;
    Eigen::LDLT<Eigen::MatrixXd> S;
    RowPrecond(const LinOp &M_, const ConstraintProj &P, const std::vector<char> &fixed) : M(M_)
    {
        for (const auto &r : P.C) {
            std::vector<std::pair<int, double>> f;
            double c2 = 0.0;
            for (const auto &t : r) if (!fixed[(size_t)t.first]) { f.push_back(t); c2 += t.second * t.second; }
            if (!(c2 > 0.0)) continue;
            for (auto &t : f) t.second /= std::sqrt(c2);
            C.push_back(std::move(f));
        }
        const int k = (int)C.size();
        if (k > 60) C.clear(); // each costs a vector and an application
        if (C.empty()) return;
        MC.resize((size_t)k);
        Eigen::MatrixXd A(k, k);
        Vec b((size_t)M.size());
        for (int j = 0; j < k; j++) {
            std::fill(b.begin(), b.end(), 0.0);
            for (const auto &t : C[(size_t)j]) b[(size_t)t.first] += t.second;
            MC[(size_t)j].assign(b.size(), 0.0);
            M.apply(b, MC[(size_t)j]);
        }
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) A(i, j) = row(i, MC[(size_t)j]);
        S.compute(0.5 * (A + A.transpose()));
        if (S.info() != Eigen::Success || !S.isPositive() || !(S.rcond() > 1e-14)) { C.clear(); MC.clear(); }
    }
    double row(int i, const Vec &x) const
    {
        double s = 0.0;
        for (const auto &t : C[(size_t)i]) s += t.second * x[(size_t)t.first];
        return s;
    }
    int size() const override { return M.size(); }
    void apply(const Vec &r, Vec &z) const override
    {
        M.apply(r, z);
        if (C.empty()) return;
        Eigen::VectorXd y((Eigen::Index)C.size());
        for (int i = 0; i < (int)C.size(); i++) y[i] = row(i, z);
        y = S.solve(y).eval();
        for (size_t i = 0; i < C.size(); i++) blas::axpy(-y[(Eigen::Index)i], MC[i], z);
    }
};

struct FreePrecond : LinOp { // M, and with a shift that M does not know the exact inverse on the free motions
    const LinOp &M;
    std::shared_ptr<const FreeMotions> f;
    mutable Vec t;
    FreePrecond(const LinOp &M_, std::shared_ptr<const FreeMotions> f_) : M(M_), f(std::move(f_)) {}
    int size() const override { return M.size(); }
    void apply(const Vec &r, Vec &z) const override
    {
        if (!(f->shift > 0.0)) { M.apply(r, z); return; }
        std::vector<double> c(f->R.size());
        t = r;
        for (size_t j = 0; j < c.size(); j++) c[j] = blas::dot(f->R[j], r);
        for (size_t j = 0; j < c.size(); j++) blas::axpy(-c[j], f->GR[j], t);
        M.apply(t, z);
        for (size_t j = 0; j < c.size(); j++) blas::axpy(c[j] / (f->k[j] + f->has + f->shift) - blas::dot(f->GR[j], z), f->R[j], z);
    }
};

} // namespace

int free_motions(const Model &m, int step, const NlBuckleContext &ctx, const LinOp &K, const BlockOp &G, const std::vector<Vec> &rigid, double soft, bool &slight)
{
    ConstraintProj proj, ties;
    step_constraints(m, step, ctx, proj, ties);
    const FreeMotions f(rigid, K, G, m.has_tie ? ties : proj, soft, 0.0);
    slight = f.slight;
    return (int)f.R.size();
}

PencilModes solve_pencil(const Model &m, int step, const NlBuckleContext &ctx, const LinOp &K0, const BlockOp &G, int nev, double tol, int max_iters, bool verbose,
                         const std::vector<Vec> &rigid, double soft, double has)
{
    PencilModes out;
    const int n = m.nq();
    ConstraintProj proj, ties;
    step_constraints(m, step, ctx, proj, ties);
    const ConstraintProj &P = m.has_tie ? ties : proj;

    const auto loose = std::make_shared<const FreeMotions>(rigid, K0, G, P, soft, has);
    const ShiftedOp K(K0, G, loose->shift);
    out.shift = loose->shift;
    std::shared_ptr<const RowPrecond> held;
    std::unique_ptr<const FreePrecond> free;
    auto precond = [&](bool rows) -> const LinOp & { // rows: ctx.M() does not know them
        held = std::make_shared<const RowPrecond>(ctx.M(), rows ? proj : ConstraintProj(), ctx.fixed());
        const LinOp &Mh = held->C.empty() ? ctx.M() : (const LinOp &)*held; // the plain one takes blocks
        if (!(out.shift > 0.0)) return Mh;
        free = std::make_unique<const FreePrecond>(Mh, loose);
        return *free;
    };
    const LinOp *Mp = &precond(true);
    if (verbose && !loose->R.empty()) std::fprintf(stderr, "  [modes] %zu free rigid motions, K + %.3e M\n", loose->R.size(), has + out.shift);

    const int m_block = nev + std::min(std::max(2, nev / 4), 8);
    // Conjugate gradients stop at the first direction with p'Kp <= 0: a random right side finds a negative one of K.
    auto check = [&] {
        Vec b((size_t)n, 0.0), x((size_t)n, 0.0);
        fill_random_vec(b, 77, P);
        P.project_dual(b);
        KrylovOpts ko;
        ko.tol = 1e-8;
        ko.maxiter = 1000;
        const ProjOp A(K, P), B(*Mp, P);
        KrylovResult kr = fcg(A, &B, b, x, ko, 1);
        // A stop without a clearly negative p'Kp (a step that does not descend, a p'Kp of rounding size) may be lost
        // orthogonality of an SPD K: CG starts again from where it got to. One that stays unexplained counts as indefinite.
        for (int again = 0; again < 3 && kr.breakdown && !kr.converged && !kr.negative; again++) {
            if (verbose) std::fprintf(stderr, "  [modes] the CG check stopped without a negative direction (%s): again from its x\n", kr.note.c_str());
            ko.use_initial_guess = true;
            kr = fcg(A, &B, b, x, ko, 1);
        }
        if (verbose) std::fprintf(stderr, "  [modes] %d iterations to solve with K once\n", kr.iters);
        return kr;
    };
    const KrylovResult kr = check();
    if (kr.breakdown && !kr.converged) { out.indefinite = true; return out; }
    // Where M needs hundreds of iterations (stiff friction over a small contact, thin parts), the modes come in ever smaller
    // steps, or stop short of their end. The solves of one block of modes to come pay for the factor of K then.
    if (kr.iters > 100 && ctx.use_factor(0.5 * m_block * kr.iters)) {
        Mp = &precond(false);
        const KrylovResult with = check();
        if (!with.converged || with.iters >= kr.iters) {
            ctx.use_factor(0.0);
            Mp = &precond(true);
        }
    }
    const LinOp &M = *Mp;

    std::vector<Vec> X0;
    if (out.shift > 0.0) X0 = loose->R; // the coarse stiffness is as singular as K
    const Coarse &co = ctx.coarse();
    if (X0.empty() && ctx.coarse_amg() && m.n_elems >= 32) {
        Vec xf, yf;
        auto apply_Gc = [&](int nv, const Vec *Xi, Vec *Yi) { // P' G P
            for (int v = 0; v < nv; v++) {
                co.prolong(Xi[v], xf);
                G(1, &xf, &yf);
                co.restrict_to(yf, Yi[v]);
                for (size_t i = 0; i < Yi[v].size(); i++) if (co.mc.fixed[i]) Yi[v][i] = 0.0;
            }
        };
        X0 = coarse_guess(m, co, *ctx.coarse_amg(), ctx.coarse_K(), false, proj, P, apply_Gc, nev, m_block, std::max(1e-2, 100.0 * tol), 20, verbose, out.iters);
    }
    auto apply_K = [&](int nv, const Vec *Xi, Vec *Yi) { for (int v = 0; v < nv; v++) K.apply(Xi[v], Yi[v]); };
    LobpcgOut fin = run_lobpcg(n, nev, m_block, apply_K, G, M, P, std::move(X0), tol, max_iters, verbose, "modes");
    out.iters += fin.iters;
    out.stalled = fin.stalled;
    out.energy = [&ctx, P, loose, held](Vec r) {
        Vec z(r.size(), 0.0);
        P.project_dual(r);
        FreePrecond(held->C.empty() ? ctx.M() : (const LinOp &)*held, loose).apply(r, z);
        return blas::dot(r, z);
    };
    for (size_t j = 0; j < fin.theta.size() && (int)out.q.size() < nev; j++) {
        out.theta.push_back(fin.theta[j]);
        out.res.push_back(j < fin.res.size() ? fin.res[j] : 1.0);
        if (loose->unheld()) {
            double part = 0.0;
            for (const Vec &g : loose->GR) { const double c = blas::dot(g, fin.X[j]); part += c * c; }
            out.rigid.push_back(part / std::max(fin.theta[j], 1e-300));
        }
        out.q.push_back(std::move(fin.X[j]));
    }
    return out;
}
#endif

// ---------------------------------------------------------------- .dat and .frd writers
void write_buckle_dat(const std::string &path, const BuckleOut &out)
{
    std::ofstream f(path, std::ios::binary);
    if (!f) fail("cannot write " + path);
    f << "     B U C K L I N G   F A C T O R   O U T P U T\n\n";
    f << " MODE NO       BUCKLING\n";
    f << "               FACTOR\n\n";
    char buf[64];
    for (size_t i = 0; i < out.factors.size(); i++) {
        std::snprintf(buf, sizeof(buf), "%7zu %15.7E\n", i + 1, out.factors[i]);
        // Normalize 3-digit exponent if any
        char *ep = std::strchr(buf, 'E');
        if (ep && (ep[1] == '+' || ep[1] == '-') && ep[2] == '0' && ep[3] >= '0' && ep[4] >= '0' && ep[5] == '\n') {
            ep[2] = ep[3]; ep[3] = ep[4]; ep[4] = '\n'; ep[5] = '\0';
        }
        f << buf;
    }
}

void write_buckle_frd(const std::string &path, const Model &m, const BuckleOut &out)
{
    std::ofstream f(path, std::ios::binary);
    if (!f) fail("cannot write " + path);

    const int N = m.n_nodes, E = m.n_elems;
    // Build deck-order maps: deck_pos -> solver node, elem_order -> solver elem
    std::vector<int> deck_to_node((size_t)N, 0);
    for (int k = 0; k < N; k++) deck_to_node[(size_t)m.deck_pos[k]] = k;
    std::vector<int> deck_to_elem((size_t)E, 0);
    if ((int)m.elem_order.size() == E) {
        for (int e = 0; e < E; e++) deck_to_elem[(size_t)m.elem_order[e]] = e;
    } else {
        for (int e = 0; e < E; e++) deck_to_elem[(size_t)e] = e;
    }

    char line[160], e0[13], e1[13], e2[13], e3[13], e4[13], e5[13];
    // Header
    f << "    1Cfastsolve                                                                 \n";

    // Nodes (2C)
    std::snprintf(line, sizeof(line), "    2C                  %12d                                     1\n", N);
    f << line;
    for (int dp = 0; dp < N; dp++) {
        const int k = deck_to_node[(size_t)dp];
        fmt_frd_e12(m.X[3 * (size_t)k + 0], e0);
        fmt_frd_e12(m.X[3 * (size_t)k + 1], e1);
        fmt_frd_e12(m.X[3 * (size_t)k + 2], e2);
        std::snprintf(line, sizeof(line), " -1%10lld%s%s%s\n", (long long)m.nid[(size_t)k], e0, e1, e2);
        f << line;
    }
    f << " -3\n";

    // Elements (3C, C3D10 type = 6 in CalculiX FRD)
    std::snprintf(line, sizeof(line), "    3C                  %12d                                     1\n", E);
    f << line;
    for (int de = 0; de < E; de++) {
        const int e = deck_to_elem[(size_t)de];
        const int *c = &m.tets[10 * (size_t)e];
        std::snprintf(line, sizeof(line), " -1%10d%5d%5d%5d\n", de + 1, 6, 0, 1);
        f << line;
        std::snprintf(line, sizeof(line), " -2%10lld%10lld%10lld%10lld%10lld%10lld%10lld%10lld%10lld%10lld\n",
                      (long long)m.nid[(size_t)c[0]], (long long)m.nid[(size_t)c[1]],
                      (long long)m.nid[(size_t)c[2]], (long long)m.nid[(size_t)c[3]],
                      (long long)m.nid[(size_t)c[4]], (long long)m.nid[(size_t)c[5]],
                      (long long)m.nid[(size_t)c[6]], (long long)m.nid[(size_t)c[7]],
                      (long long)m.nid[(size_t)c[8]], (long long)m.nid[(size_t)c[9]]);
        f << line;
    }
    f << " -3\n";

    auto write_disp_block = [&](int code, double val, const Vec &u_solver) {
        fmt_frd_e12(val, e0);
        std::snprintf(line, sizeof(line), "  100CL%5d%s%10d                     0    1           1\n", code, e0, N);
        f << line;
        f << " -4  DISP        4    1\n";
        f << " -5  D1          1    2    1    0\n";
        f << " -5  D2          1    2    2    0\n";
        f << " -5  D3          1    2    3    0\n";
        f << " -5  ALL         1    2    0    0    1ALL\n";
        for (int dp = 0; dp < N; dp++) {
            const int k = deck_to_node[(size_t)dp];
            fmt_frd_e12(u_solver[3 * (size_t)k + 0], e0);
            fmt_frd_e12(u_solver[3 * (size_t)k + 1], e1);
            fmt_frd_e12(u_solver[3 * (size_t)k + 2], e2);
            std::snprintf(line, sizeof(line), " -1%10lld%s%s%s\n", (long long)m.nid[(size_t)k], e0, e1, e2);
            f << line;
        }
        f << " -3\n";
    };

    auto write_stress_block = [&](int code, double val, const Vec &s_solver, bool write_100cl) {
        if (write_100cl) {
            fmt_frd_e12(val, e0);
            std::snprintf(line, sizeof(line), "  100CL%5d%s%10d                     0    1           1\n", code, e0, N);
            f << line;
        }
        f << " -4  STRESS      6    1\n";
        f << " -5  SXX         1    4    1    1\n";
        f << " -5  SYY         1    4    2    2\n";
        f << " -5  SZZ         1    4    3    3\n";
        f << " -5  SXY         1    4    1    2\n";
        f << " -5  SYZ         1    4    2    3\n";
        f << " -5  SZX         1    4    3    1\n";
        for (int dp = 0; dp < N; dp++) {
            const int k = deck_to_node[(size_t)dp];
            const double *s = &s_solver[6 * (size_t)k];
            fmt_frd_e12(s[0], e0); fmt_frd_e12(s[1], e1); fmt_frd_e12(s[2], e2);
            fmt_frd_e12(s[3], e3); fmt_frd_e12(s[4], e4); fmt_frd_e12(s[5], e5);
            std::snprintf(line, sizeof(line), " -1%10lld%s%s%s%s%s%s\n", (long long)m.nid[(size_t)k], e0, e1, e2, e3, e4, e5);
            f << line;
        }
        f << " -3\n";
    };

    // Preload block (factor 0.0, code 101): emit one 100CL header shared by DISP and STRESS
    // so app/viz.py (which expects one 100CL per DISP block) and fastsolve::read_frd both parse factors cleanly.
    if (!out.u_preload.empty()) write_disp_block(101, 0.0, out.u_preload);
    if (!out.s_preload.empty()) write_stress_block(101, 0.0, out.s_preload, out.u_preload.empty());

    // Mode blocks (code 102, 103, ... with buckling factor)
    for (size_t i = 0; i < out.factors.size(); i++) {
        write_disp_block(102 + (int)i, out.factors[i], out.modes_u[i]);
    }
    f << " 9999\n";
}

} // namespace fs
