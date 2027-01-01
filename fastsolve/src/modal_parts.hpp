#pragma once
// What the parts of the modal solver share: modal.cpp (the iteration), modal_ops.cpp (fine and coarse operator), modal_pre.cpp
// (preconditioner), modal_direct.cpp (dense and direct ways, loaded parts). Each compiles in a fraction of the time of one file.
#include "modal_dense.hpp"
#include "elem_lanes.hpp"
#include "modal_kernel.h"
#include "nl_surface.hpp"
#include "preload_kernel.h"
#include "spchol.hpp"
#include "direct_cost.hpp"
#include "nodemat.hpp"
#include "thin_core.hpp"

namespace fs {
namespace modal_parts {

// ---------------------------------------------------------------- exact *TIE elimination
struct TieElim {
    bool active = false;
    struct Entry {
        int slave = -1;
        int n_master = 0;
        int master[6] = {-1, -1, -1, -1, -1, -1};
        double w[6] = {0, 0, 0, 0, 0, 0};
        char dof_on[3] = {0, 0, 0};
        bool turned = false;     // held in one or two directions of a *TRANSFORM: u_slave = A (sum w u_master)
        double A[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    };
    std::vector<Entry> order;        // topological order: master before slave
    std::vector<int> node_entry;     // mesh node -> index in order (-1 if not tie-eliminated)
    std::vector<char> q_dof_elim;    // per q dof: 1 if eliminated by tie

    void build(const Model &m, const std::vector<char> &step_fixed);

    template <class T> static void turn(const Entry &e, T &a, T &b, T &c, bool transposed)
    {
        const double x = a, y = b, z = c, *A = e.A;
        if (transposed) { a = (T)(A[0] * x + A[3] * y + A[6] * z); b = (T)(A[1] * x + A[4] * y + A[7] * z); c = (T)(A[2] * x + A[5] * y + A[8] * z); }
        else            { a = (T)(A[0] * x + A[1] * y + A[2] * z); b = (T)(A[3] * x + A[4] * y + A[5] * z); c = (T)(A[6] * x + A[7] * y + A[8] * z); }
    }

    // u, f: S numbers a node
    template <int S, class T> void apply_expand(T *u) const
    {
        if (!active) return;
        for (const auto &e : order) {
            T *us = u + S * (size_t)e.slave;
            T v0 = 0, v1 = 0, v2 = 0;
            for (int a = 0; a < e.n_master; a++) {
                const T *um = u + S * (size_t)e.master[a];
                const T w = (T)e.w[a];
                v0 += w * um[0]; v1 += w * um[1]; v2 += w * um[2];
            }
            if (e.turned) turn(e, v0, v1, v2, false);
            if (e.dof_on[0]) us[0] = v0;
            if (e.dof_on[1]) us[1] = v1;
            if (e.dof_on[2]) us[2] = v2;
        }
    }

    template <int S, class T> void apply_restrict(T *f) const
    {
        if (!active) return;
        for (size_t i = order.size(); i-- > 0;) {
            const auto &e = order[i];
            T *fs = f + S * (size_t)e.slave;
            T g0 = e.dof_on[0] ? fs[0] : T(0);
            T g1 = e.dof_on[1] ? fs[1] : T(0);
            T g2 = e.dof_on[2] ? fs[2] : T(0);
            if (e.turned) turn(e, g0, g1, g2, true);
            if (e.dof_on[0]) fs[0] = 0;
            if (e.dof_on[1]) fs[1] = 0;
            if (e.dof_on[2]) fs[2] = 0;
            for (int a = 0; a < e.n_master; a++) {
                T *fm = f + S * (size_t)e.master[a];
                const T w = (T)e.w[a];
                fm[0] += w * g0; fm[1] += w * g1; fm[2] += w * g2;
            }
        }
    }
};

// ---------------------------------------------------------------- *SPRING linear helper
struct LinearSprings {
    bool active = false;
    struct Item {
        Deck::SpringType type;
        int n1, n2, d1, d2;
        double k;
        double n0[3];
    };
    std::vector<Item> items;

    void build(const Model &m);

    // u, f: S numbers a node
    template <int S, class T> void apply(const T *u, T *f) const
    {
        if (!active) return;
        for (const auto &it : items) {
            const T k = (T)it.k;
            if (it.type == Deck::SpringType::Spring1) {
                f[S * (size_t)it.n1 + (size_t)it.d1] += k * u[S * (size_t)it.n1 + (size_t)it.d1];
            } else if (it.type == Deck::SpringType::Spring2) {
                const T v = k * (u[S * (size_t)it.n1 + (size_t)it.d1] - u[S * (size_t)it.n2 + (size_t)it.d2]);
                f[S * (size_t)it.n1 + (size_t)it.d1] += v;
                f[S * (size_t)it.n2 + (size_t)it.d2] -= v;
            } else {
                const T *u1 = u + S * (size_t)it.n1, *u2 = u + S * (size_t)it.n2;
                const T n0 = (T)it.n0[0], n1 = (T)it.n0[1], n2 = (T)it.n0[2];
                const T d = (u2[0] - u1[0]) * n0 + (u2[1] - u1[1]) * n1 + (u2[2] - u1[2]) * n2;
                const T F = k * d;
                T *f1 = f + S * (size_t)it.n1, *f2 = f + S * (size_t)it.n2;
                f1[0] -= F * n0; f1[1] -= F * n1; f1[2] -= F * n2;
                f2[0] += F * n0; f2[1] += F * n1; f2[2] += F * n2;
            }
        }
    }

    void add_diag_u(double *diag_u) const
    {
        if (!active) return;
        for (const auto &it : items) {
            if (it.type == Deck::SpringType::Spring1) {
                diag_u[3 * (size_t)it.n1 + (size_t)it.d1] += it.k;
            } else if (it.type == Deck::SpringType::Spring2) {
                diag_u[3 * (size_t)it.n1 + (size_t)it.d1] += it.k;
                diag_u[3 * (size_t)it.n2 + (size_t)it.d2] += it.k;
            } else {
                for (int i = 0; i < 3; i++) {
                    const double v = it.k * it.n0[i] * it.n0[i];
                    diag_u[3 * (size_t)it.n1 + (size_t)i] += v;
                    diag_u[3 * (size_t)it.n2 + (size_t)i] += v;
                }
            }
        }
    }
};

// ---------------------------------------------------------------- *EQUATION orthogonal projector
struct EqProj {
    bool active = false;
    std::vector<std::vector<std::pair<int, double>>> C;
    Eigen::MatrixXd Ginv; // pseudo-inverse / inverse of C * C^T
    int rank = 0;

    void build(const Model &m, const std::vector<char> &fixed_eff);

    template <typename Mat>
    void project_block(Mat &V) const
    {
        if (!active) return;
        const int r = (int)C.size();
        const int cols = (int)V.cols();
        Eigen::MatrixXd Y(r, cols);
        for (int c = 0; c < cols; c++) {
            const double *xc = mat_col(V, c);
            for (int i = 0; i < r; i++) {
                double s = 0.0;
                for (const auto &t : C[i]) s += t.second * xc[t.first];
                Y(i, c) = s;
            }
        }
        Eigen::MatrixXd Z = Ginv * Y;
        for (int c = 0; c < cols; c++) {
            double *xc = mat_col(V, c);
            for (int i = 0; i < r; i++) {
                const double zi = Z(i, c);
                for (const auto &t : C[i]) xc[t.first] -= zi * t.second;
            }
        }
    }
};

// ---------------------------------------------------------------- multi-RHS direct solver of the coarse level
// Sparse Cholesky (spchol.hpp) in float32, in float64 when that breaks down. While L fits in the L3 cache a block of
// right-hand sides is split over the spin team; a larger L is read from memory once, by all threads together.
struct CoarseChol {
    bool ok = false;
    bool is_f32 = false;
    int n = 0;
    double most = 1e300;  // operations of a factorization that is still worth it
    bool too_big = false; // the last one had more and was not made
    std::unique_ptr<CholHelp> (*helper)() = nullptr; // asked before each factorization in float32; may return null
    SpChol<float> L32;
    SpChol<double> L64;
    static constexpr int MAX_SLOTS = 8;
    mutable SpChol<float>::Work w32[MAX_SLOTS];
    mutable SpChol<double>::Work w64[MAX_SLOTS];

    static CholTeam team() { return fsspin::threads() > 1 ? CholTeam::spin : CholTeam::omp; }
    int threads() const { return n < 3000 ? 1 : fsspin::threads() > 1 ? fsspin::threads() : omp_get_max_threads(); }

    template <class T> bool factor_typed(SpChol<T> &L, const Csr &A)
    {
        const int nt = threads();
        L.analyze(n, A.ptr.data(), A.col.data(), team(), nt);
        too_big = L.flops() > most;
        return !too_big && L.factor(A.ptr.data(), A.col.data(), A.val.data(), 0.0, team(), nt);
    }
    // false: A is not positive definite
    bool factor(const Csr &A);

    // Solve A * X = B for column-major matrices B, X (n x k)
    void solve_block(const Eigen::MatrixXd &B, Eigen::MatrixXd &X) const;
    void solve_cols(int k, const double *B, double *X) const; // k columns of n
};

// ---------------------------------------------------------------- Matrix-free fine modal operator
// Packs tet10 batches with pre-multiplied lw=lam*wdet, mw=mu*wdet, rhow=rho*wdet for both
// single- and multi-material meshes, with block-batched FP64 K*V, M*V, and fused K*V+M*V,
// plus FP32 8-wide (K + sigma*M)*V for p-MG smoothing.
struct ModalFineOp {
    const Model &m;
    const std::vector<char> &step_fixed;
    const TieElim &tie;
    const LinearSprings &spr;
    const EqProj &eq;

    int n = 0, N = 0, E = 0, nt = 1;
    std::vector<char> fixed_eff;  // step_fixed || tie-eliminated || zero-diag
    std::vector<int> fix_dofs;
    Vec diag_k, diag_m;
    double k_mean = 1.0, m_mean = 1.0;

    std::vector<int> nlo;
    std::vector<std::vector<int>> el_in, el_bd;
    bool fast_direct = false; // no slaves, no transform, no tie, nq == 3*N, qn[k]==k

    // No turned axes between q and u: a copy, then u = u_ref + t x r for the nodes of rigid bodies and the masters' mean for the
    // tied ones. Only those need arithmetic. Springs act on u.
    bool linked = false;
    int Nq = 0;                                   // nodes of q
    struct RigidSlave { int k, ref, rot; double r[3]; };
    std::vector<RigidSlave> rigid;

    double dN4[120];
    double sigma = 0.0;

    // With a preload (add_preload) K is the tangent of the loaded state. The smoother and its diagonals stay those of the unloaded part.
    bool preloaded = false;
    Vec pre_u;                    // its displacements, 3 per node
    std::vector<double> pre_soft; // spin softening: density tensor times omega^2 of each element (xx yy zz xy yz zx), or empty

#ifdef FS_HAVE_BATCH4
    struct Cat4 {
        int n = 0, nb = 0;
        NoInitVec<int> cn;     // 40 ints per batch: 3*node
        // Affine (AFF=1): 12 * 4 = 48 doubles/batch: jinv[9], lw[1], mw[1], rhow[1]
        // Curved (AFF=0): 48 * 4 = 192 doubles/batch: jinv[36], lw[4], mw[4], rhow[4]
        NoInitVec<double> geo;
        NoInitVec<double> soft; // 6 * 4 per batch: pre_soft over the density, where the preload has it
    };
    std::vector<Cat4> cat4; // 4 per thread range: in-aff, in-curv, bd-aff, bd-curv
#ifdef __AVX__
    struct Cat8 {
        int n = 0, nb = 0;
        NoInitVec<int> cn;     // 80 ints per batch: 4*node
        // Affine: 12 * 8 = 96 floats/batch: jinv[9], lw[1], mw[1], srhow[1]
        // Curved: 48 * 8 = 384 floats/batch: jinv[36], lw[4], mw[4], srhow[4]
        NoInitVec<float> geo;
    };
    std::vector<Cat8> cat8;
    int n_f32 = 0;
    mutable std::vector<NoInitVec<float>> uf_pool, ff_pool; // up to MAX_BS_F32 concurrent work buffers
    mutable std::vector<NoInitVec<float>> un_pool, fn_pool; // the same on the nodes of the mesh (linked)
#endif
#endif
    static constexpr int MAX_BS_F64 = 8;
    static constexpr int MAX_BS_F32 = 8;
    int bs_f64 = 4; // vectors per block batch in FP64 (tunable via FS_MODAL_BS_F64)
    int bs_f32 = 8; // vectors per block batch in FP32 (tunable via FS_MODAL_BS_F32)
    mutable std::vector<NoInitVec<double>> u_pool, fk_pool, fm_pool;

    ModalFineOp(const Model &m_, const std::vector<char> &sfix_, const TieElim &tie_,
                const LinearSprings &spr_, const EqProj &eq_);

    // The work buffers in single precision, when somebody needs them
    void need_f32() const;

    // One master carries several nodes of an element of the other face: the terms between them belong to its diagonal too
    void add_tie_cross(Vec &diag_ku, Vec &diag_mu) const;

    void compute_rb_exact_diag();

#ifdef FS_HAVE_BATCH4
    void pack_cat4(const std::vector<int> &el, bool affine, Cat4 &c) const;

#ifdef __AVX__
    void pack_cat8(const std::vector<int> &el, bool affine, Cat8 &c) const;
#endif
#endif

    void add_preload(const Vec &u, std::vector<double> soft);

    // Displacements of the preload and softening of one element, for the kernels of preload_kernel.h
    const double *preload_of(int e, double *ub) const
    {
        for (int a = 0; a < 10; a++)
            for (int i = 0; i < 3; i++) ub[3 * a + i] = pre_u[3 * (size_t)m.tets[10 * (size_t)e + (size_t)a] + (size_t)i];
        return pre_soft.empty() ? nullptr : &pre_soft[6 * (size_t)e];
    }

#ifdef FS_HAVE_BATCH4
    void pack_soft(const std::vector<int> &el, Cat4 &c) const;
#endif

    void set_sigma(double sig);

    // Expand q -> u (with fixed_eff zeroed, transform, rigid body, tie)
    // team: false where the caller is a job of the team itself
    void expand_one(const double *q, double *u, bool team = true) const;

    // Restrict f (nodal global) -> y (q, masked on fixed_eff)
    void restrict_one(double *f, double *y) const;

#ifdef FS_HAVE_BATCH4
    template <bool AFF, bool BD, bool DO_K, bool DO_M>
    static void run_cat4_block(const Cat4 &c, int lo3, int hi3, int bs,
                               const double *const *us, double *const *fks, double *const *fms);
#endif

#ifdef FS_HAVE_BATCH4
    template <bool AFF, bool BD, bool DO_M>
    static void run_pre_block(const Cat4 &c, const double *u_pre, int lo3, int hi3, int bs, bool soft, const double *const *us, double *const *fks, double *const *fms);
#endif

    // Block-batched apply: computes YK = K*X (if YK != nullptr) and/or YM = M*X (if YM != nullptr).
    // X, YK, YM are column-major (AlignedMat or Eigen::MatrixXd, n x k).
    template <bool DO_K, bool DO_M, typename Mat>
    void apply_block_impl(const Mat &X, NoDedT<Mat> *YK, NoDedT<Mat> *YM, bool bc_clean = false) const;

    template <typename Mat> void apply_K_block(const Mat &X, Mat &YK, bool bc_clean = false) const { apply_block_impl<true, false>(X, &YK, nullptr, bc_clean); }
    template <typename Mat> void apply_M_block(const Mat &X, Mat &YM, bool bc_clean = false) const { apply_block_impl<false, true>(X, nullptr, &YM, bc_clean); }
    template <typename Mat> void apply_KM_block(const Mat &X, Mat &YK, Mat &YM, bool bc_clean = false) const { apply_block_impl<true, true>(X, &YK, &YM, bc_clean); }

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    template <bool AFF, bool BD, bool WITH_M>
    static void run_cat8_block(const Cat8 &c, int lo4, int hi4, int bs,
                               const float *const *us, float *const *fs);
    // Direct FP32 4-floats/node apply (K + (with_m ? sigma*M : 0))*us -> fs for bs <= BS_F64 columns
    void apply_f32_u4_block(int bs, const float *const *us, float *const *fs, bool with_m) const;
#endif

    // The same from q to q, 4 floats a node of q (fast_direct or linked). qs must be zero where q is held; ys is not masked.
    void apply_f32_q4_block(int bs, const float *const *qs, float *const *ys, bool with_m) const;

    // FP32 shifted operator apply (K + sigma*M)*X for smoother (block of bs <= MAX_BS_F32 columns)
    void apply_shifted_f32_block(int bs, const double *const *qin, double *const *yout) const;
};

// ---------------------------------------------------------------- Coarse tet4 modal assembly
// Assembles exact Galerkin coarse K_c and M_c (same CSR sparsity pattern!) supporting
// multi-material, rigid bodies, transforms, springs, and exact tie elimination.
struct CoarseModalData {
    Coarse co;
    std::vector<char> fixed_c;  // fixed || tie-eliminated || zero-diag on coarse q
    Csr Kc;                     // pure stiffness (fixed rows = scaled identity, off-diags zero)
    Csr Mc;                     // pure mass (fixed rows = 0)
    double kc_mean = 1.0;

    // Coarse-space linear map for every fine mesh node -> list of (coarse_q_node, weight, is_rot, slave_idx_in_mc)
    // Used cleanly for springs & ties on the coarse level.
    struct CTerm { int q; double w; bool rot; int sl; uint8_t dirs = 7; }; // dirs: the directions of the fine node it counts for
    std::vector<std::vector<CTerm>> fine_to_cq;
    // Corners on a tied face: a tied direction is no unknown of the coarse mesh, it follows the coarse nodes of the masters. The
    // middle nodes of the edges that end there take half of it, so the transfers need its value: a row of weights for each.
    std::vector<int> tie_dof, tie_ptr, tie_col;
    std::vector<double> tie_w;

    void build(const Model &m, const std::vector<char> &step_fixed, const TieElim &tie, const LinearSprings &spr);

    // Block of the element matrix ke12 (12 x 12) between the terms ta of corner a and tb of corner b
    void term_block(const double *ke12, int a, const CTerm &ta, int b, const CTerm &tb, double blk[9]) const;

    // Kc += P' D P, D what the preload of `fine` adds to its stiffness (preload_kernel.h)
    void add_preload(const ModalFineOp &fine);

    // Form Ac = Kc + sig * Mc (same CSR pattern, keeping fixed rows as kc_mean identity!)
    Csr make_shifted(double sig) const
    {
        Csr A = Kc;
        if (sig > 0.0) {
            const size_t nz = A.val.size();
#pragma omp parallel for schedule(static) if (nz > FS_PAR_MIN)
            for (long long k = 0; k < (long long)nz; k++) A.val[(size_t)k] += sig * Mc.val[(size_t)k];
        }
        return A;
    }

    // Apply CSR matrix to a dense block B (n x k) -> Y (n x k)
    static void csr_apply_block(const Csr &A, const Eigen::MatrixXd &B, Eigen::MatrixXd &Y);

    bool is_direct_transfer() const
    {
        return co.mc.slaves.empty() && co.mc.nq_nodes == co.mc.n_nodes &&
               !co.mc.has_transform && co.fine_Q_at.empty();
    }

    // The tied corners take their values from their masters
    void fill_tied(double *x) const
    {
        for (size_t i = 0; i < tie_dof.size(); i++) {
            double v = 0.0;
            for (int k = tie_ptr[i]; k < tie_ptr[i + 1]; k++) if (!fixed_c[(size_t)tie_col[(size_t)k]]) v += tie_w[(size_t)k] * x[tie_col[(size_t)k]];
            x[tie_dof[i]] = v;
        }
    }
    // Its transpose. What is held is left for the caller to zero.
    void fold_tied(double *r) const
    {
        for (size_t i = 0; i < tie_dof.size(); i++)
            for (int k = tie_ptr[i]; k < tie_ptr[i + 1]; k++) r[tie_col[(size_t)k]] += tie_w[(size_t)k] * r[tie_dof[i]];
    }
    void fold_tied(Eigen::MatrixXd &Rc) const
    {
        for (int c = 0; c < (int)Rc.cols(); c++) {
            double *r = Rc.col(c).data();
            fold_tied(r);
            for (int i = 0; i < (int)Rc.rows(); i++) if (fixed_c[(size_t)i]) r[i] = 0.0;
        }
    }

    // Prolong coarse block Xc (nc_q x k) -> fine block Xf (nf_q x k), zeroing fixed_eff
    template <typename MatOut>
    void prolong_block(const Eigen::MatrixXd &Xc_in, const std::vector<int> &fix_fine, MatOut &Xf) const;

    void restrict_block(const Eigen::MatrixXd &Rf, Eigen::MatrixXd &Rc) const;
};

struct ModalProf {
    bool on = false;
    double fine_build = 0, coarse_build = 0, factor = 0, coarse_init = 0, smooth_init = 0;
    double x0_init = 0, res = 0, pre_smooth = 0, pre_res = 0, pre_restrict = 0, pre_coarse = 0, pre_prolong = 0;
    double km = 0, svqb_w_pre = 0, svqb_w_orth = 0, svqb_p_fpb = 0, svqb_p_cgs = 0;
    double rr_gram = 0, rr_upd = 0, refresh = 0, polish = 0;
    long pre_cols = 0, km_cols = 0, n_svqb_p_fpb = 0, n_svqb_p_cgs = 0, n_imp_gram = 0, n_imp_fb = 0;
    void dump(int n, int nc, int iters) const
    {
        if (!on) return;
        std::fprintf(stderr,
            "FS_MODAL_PROF (n=%d nc=%d iters=%d pre_cols=%ld km_cols=%ld imp=%ld fb=%ld):\n"
            "  setup : fine=%.1fms coarse=%.1fms factor=%.1fms c_init=%.1fms sm_init=%.1fms\n"
            "  solve : x0=%.1fms res=%.1fms pre(sm=%.1f res=%.1f R=%.1f c=%.1f P=%.1f)=%.1fms\n"
            "          km=%.1fms svqb_w(pre=%.1f orth=%.1f)=%.1fms svqb_p(fpb=%.1f[%ld] cgs=%.1f[%ld])=%.1fms\n"
            "          rr(gram=%.1f upd=%.1f)=%.1fms refr=%.1fms polish=%.1fms\n",
            n, nc, iters, pre_cols, km_cols, n_imp_gram, n_imp_fb,
            1e3 * fine_build, 1e3 * coarse_build, 1e3 * factor, 1e3 * coarse_init, 1e3 * smooth_init,
            1e3 * x0_init, 1e3 * res,
            1e3 * pre_smooth, 1e3 * pre_res, 1e3 * pre_restrict, 1e3 * pre_coarse, 1e3 * pre_prolong,
            1e3 * (pre_smooth + pre_res + pre_restrict + pre_coarse + pre_prolong),
            1e3 * km, 1e3 * svqb_w_pre, 1e3 * svqb_w_orth, 1e3 * (svqb_w_pre + svqb_w_orth),
            1e3 * svqb_p_fpb, n_svqb_p_fpb, 1e3 * svqb_p_cgs, n_svqb_p_cgs, 1e3 * (svqb_p_fpb + svqb_p_cgs),
            1e3 * rr_gram, 1e3 * rr_upd, 1e3 * (rr_gram + rr_upd), 1e3 * refresh, 1e3 * polish);
    }
};

#include "modal_lanes.hpp"
#include "modal_gs.hpp"

// ---------------------------------------------------------------- The nodes a glued face hangs on
// Where the glued side is the stiffer one, its stiffness lands on the few nodes of the other side that it follows, through weights
// that belong to no mesh. Neither the smoother nor the linear shapes of the coarse mesh reach that error. These nodes are solved
// for exactly, before and after the V-cycle (symmetric multiplicative Schwarz).
struct FaceSolve {
    bool on = false;
    std::vector<int> dof;             // row -> unknown
    std::vector<int> ptr, col;        // those rows of K + sigma M over the free unknowns
    std::vector<double> val;
    CoarseChol chol;                  // the block of these unknowns

    void build(const ModalFineOp &fine, double sigma);

    // The same solve around a V-cycle on eight vectors in single precision: before it, r loses what Y takes; after it, z gets Y and
    // the solve of what is left. G: the residual on these unknowns
    void before(const Eigen::MatrixXd &G, Eigen::MatrixXd &Y, float *r) const;
    void after(Eigen::MatrixXd &G, Eigen::MatrixXd &Y, float *z) const;

    // Y = (block)^-1 (B - rows * X) on these unknowns; B or X may be missing
    template <typename MB, typename MX> void solve(const MB *B, const MX *X, int k, Eigen::MatrixXd &Y, std::vector<double> *energy = nullptr) const
    {
        const int g = (int)dof.size();
        Eigen::MatrixXd G(g, k);
        for (int c = 0; c < k; c++) {
            const double *b = B ? mat_col(*B, c) : nullptr, *x = X ? mat_col(*X, c) : nullptr;
            for (int r = 0; r < g; r++) {
                double v = b ? b[dof[(size_t)r]] : 0.0;
                if (x) for (int q = ptr[(size_t)r]; q < ptr[(size_t)r + 1]; q++) v -= val[(size_t)q] * x[col[(size_t)q]];
                G(r, c) = v;
            }
        }
        chol.solve_block(G, Y);
        if (energy) for (int c = 0; c < k; c++) energy->push_back(Y.col(c).dot(G.col(c)));
    }
};

// ---------------------------------------------------------------- Coarse-grid p-MG preconditioner
struct ModalPrecond {
    const ModalFineOp &fine;
    const CoarseModalData &cm;
    const EqProj &eq;
    ModalProf *prof = nullptr;

    bool use_chol = false;
    CoarseChol chol;
    std::unique_ptr<OrderedAmg> amg;

    Vec dinv;
    std::vector<float> dinv4;  // 4 floats/node (0 on fixed_eff), for fused FP32 V-cycle
    bool fast_pmg = false;     // no turned axes between q and u -> fused FP32 V-cycle
    bool linked = false;       // rigid bodies, tied faces or springs
    bool dinv4_exact_mask = false;
    double lmax = 2.0;
    static constexpr double CHEB_RANGE = 16.0; // the smoother works on [lmax / 16, lmax]: 8 takes 50 steps instead of 42 on a thin plate, the same elsewhere
    int smooth_deg = 3; // Chebyshev degree on fine tet10 (default 3)
    int pre_deg = 3, post_deg = 3;

    // Reusable FP32 V-cycle & coarse work buffers (zero per-iter heap churn)
    mutable std::vector<NoInitVec<float>> z4_pool;
    mutable std::vector<NoInitVec<float>> r4_pool;
    mutable std::vector<NoInitVec<float>> p4_pool;
    mutable Eigen::MatrixXd Rc_ws, Ec_ws, node_ws; // node_ws: on the nodes of the coarse mesh (linked)
    std::vector<char> none_c;                      // no node of the coarse mesh held (linked: that is done on q)

    // Optional exact *EQUATION Schur complement on preconditioner when 0 < r_eq <= 16
    bool exact_eq_schur = false;
    Eigen::MatrixXd Zc_eq;     // n x r_eq: B^-1 C^T
    Eigen::MatrixXd Hc_inv;    // r_eq x r_eq: (C B^-1 C^T)^-1

    FaceSolve face;            // the nodes a glued face hangs on, solved for exactly around the V-cycle

    ModalPrecond(const ModalFineOp &fine_, const CoarseModalData &cm_, const EqProj &eq_)
        : fine(fine_), cm(cm_), eq(eq_) {}

    // With rigid bodies, tied faces or springs: a load on the nodes of the coarse mesh to its unknowns (y), and x on them to the nodes (u)
    void coarse_down(const double *f, double *y) const
    {
        const Model &mc = cm.co.mc;
        const int nc = mc.nq();
        std::fill(y, y + nc, 0.0);
        for (int cn = 0; cn < mc.n_nodes; cn++) {
            const double *fk = f + 3 * (size_t)cn;
            const int q = mc.qn[(size_t)cn];
            if (q >= 0) {
                for (int i = 0; i < 3; i++) y[3 * (size_t)q + (size_t)i] += fk[i];
                continue;
            }
            const Model::Slave &s = mc.slaves[(size_t)mc.slave_of[(size_t)cn]];
            double *a = y + 3 * (size_t)s.ref_q, *t = y + 3 * (size_t)s.rot_q;
            a[0] += fk[0]; a[1] += fk[1]; a[2] += fk[2];
            t[0] += s.r[1] * fk[2] - s.r[2] * fk[1];
            t[1] += s.r[2] * fk[0] - s.r[0] * fk[2];
            t[2] += s.r[0] * fk[1] - s.r[1] * fk[0];
        }
        cm.fold_tied(y);
        for (int i = 0; i < nc; i++) if (cm.fixed_c[(size_t)i]) y[i] = 0.0;
    }
    void coarse_up(double *x, double *u) const
    {
        const Model &mc = cm.co.mc;
        cm.fill_tied(x);
        for (int cn = 0; cn < mc.n_nodes; cn++) {
            double *o = u + 3 * (size_t)cn;
            const int q = mc.qn[(size_t)cn];
            if (q >= 0) {
                for (int i = 0; i < 3; i++) o[i] = x[3 * (size_t)q + (size_t)i];
                continue;
            }
            const Model::Slave &s = mc.slaves[(size_t)mc.slave_of[(size_t)cn]];
            const double *a = x + 3 * (size_t)s.ref_q, *t = x + 3 * (size_t)s.rot_q;
            o[0] = a[0] + t[1] * s.r[2] - t[2] * s.r[1];
            o[1] = a[1] + t[2] * s.r[0] - t[0] * s.r[2];
            o[2] = a[2] + t[0] * s.r[1] - t[1] * s.r[0];
        }
    }

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    // Parts without equations, turned axes and a stiff glued face: the V-cycle on eight vectors side by side (modal_lanes.hpp)
    NodeLanes ln;
    NodeGs gs;

    void coarse_solve(int k, int c0 = 0) const; // Ec_ws = the coarse solution of k columns of Rc_ws from c0 on

    // A buffer of eight vectors: z of the group g, or r when its number is odd (2 g + 1)
    float *lane_block(int i) const
    {
        const size_t g = (size_t)i / 2;
        fs::mem::Scope ms("modal_lanes");
        while (ln.z.size() <= g) {
            ln.z.emplace_back(); ln.z.back().resize(24 * (size_t)fine.Nq);
            ln.r.emplace_back(); ln.r.back().resize(24 * (size_t)fine.Nq);
        }
        return i % 2 ? ln.r[g].data() : ln.z[g].data();
    }
    // Up to eight columns side by side, zero in held directions and where x[v] is null
    template <class P> void to_lanes(P *const *x, float *z) const
    {
        ln.team([&](int t) {
            int i = 3 * ln.nlo[(size_t)t];
            const int lo = i, hi = 3 * ln.nlo[(size_t)t + 1];
            for (; i + 4 <= hi; i += 4) {
                __m256d q[8];
                for (int v = 0; v < 8; v++) q[v] = x[v] ? _mm256_loadu_pd(x[v] + i) : _mm256_setzero_pd();
                NodeLanes::put4(q, z + 8 * (size_t)i);
            }
            for (; i < hi; i++) for (int v = 0; v < 8; v++) z[8 * (size_t)i + (size_t)v] = x[v] ? (float)x[v][i] : 0.0f;
            for (int k = lo / 3; k < hi / 3; k++)
                if (const int h = ln.held[(size_t)k])
                    for (int d = 0; d < 3; d++) if (h >> d & 1) NodeLanes::st(z + 24 * (size_t)k + 8 * (size_t)d, NodeLanes::all(0.0f));
        });
    }
    // The largest stress of up to eight columns, in a unit of its own: only their ratios count
    void stress_peaks(const Model &m, const double *const *x, double *top) const
    {
        float *z = lane_block(0);
        to_lanes(x, z);
        ln.stress_peaks(m, z, gs.t.data(), lane_block(1), top);
    }

    template <typename Mat>
    void apply_lanes(const Mat &KX, const Mat &MX, const int *act, const double *lam, int k, Mat &Z, std::vector<double> *out_nrm2) const;
#endif

    bool lanes_on() const
    {
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
        return ln.ok;
#else
        return false;
#endif
    }

    // Gauss-Seidel on the node blocks has taken over: what only the scalar smoother reads can go. false: it has not
    bool drop_scalar()
    {
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
        if (!gs.ok) return false;
        Vec().swap(dinv);
        std::vector<float>().swap(dinv4);
        return true;
#else
        return false;
#endif
    }

    // Before the geometry of the model is given away
    void init_lanes(double sigma);

    void init_smoother(double sigma, bool lanes = false);

    void coarse_solve(const Eigen::MatrixXd &Rc, Eigen::MatrixXd &Ec) const; // Cholesky, else AMG a column, else 0

    // Harmonic static condensation of mid-side nodes on prolonged coarse modes X[:, 0:ncols_use]:
    // Solves K_mm u_m = -K_mc u_c via `steps` FP32 Chebyshev steps keeping corners & fixed DOFs exact.
    // Exact zero effect on rigid-body modes (pure K, no sigma*M) and cuts initial residual ~10-30x!
    template <typename Mat>
    void smooth_x0_midside(Mat &X, int ncols_use, int steps) const;

    void setup_eq_schur();

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    // Three numbers a node (f0 f1 f2) to four, the last one 0
    static inline __attribute__((always_inline)) void join_4nodes(__m128 f0, __m128 f1, __m128 f2, __m256 &r01, __m256 &r23)
    {
        const __m128 z0 = _mm_setzero_ps();
        const __m128 n0 = _mm_blend_ps(f0, z0, 0x8);
        const __m128 n1 = _mm_blend_ps(_mm_castsi128_ps(_mm_alignr_epi8(_mm_castps_si128(f1), _mm_castps_si128(f0), 12)), z0, 0x8);
        const __m128 n2 = _mm_blend_ps(_mm_castsi128_ps(_mm_alignr_epi8(_mm_castps_si128(f2), _mm_castps_si128(f1), 8)), z0, 0x8);
        const __m128 n3 = _mm_castsi128_ps(_mm_srli_si128(_mm_castps_si128(f2), 4));
        r01 = _mm256_insertf128_ps(_mm256_castps128_ps256(n0), n1, 1);
        r23 = _mm256_insertf128_ps(_mm256_castps128_ps256(n2), n3, 1);
    }

    // The way back
    static inline __attribute__((always_inline)) void split_4nodes(__m256 v01, __m256 v23, __m128 &g0, __m128 &g1, __m128 &g2)
    {
        const __m128 n0 = _mm256_castps256_ps128(v01);
        const __m128 n1 = _mm256_extractf128_ps(v01, 1);
        const __m128 n2 = _mm256_castps256_ps128(v23);
        const __m128 n3 = _mm256_extractf128_ps(v23, 1);
        g0 = _mm_insert_ps(n0, n1, 0x30);
        g1 = _mm_shuffle_ps(n1, n2, _MM_SHUFFLE(1, 0, 2, 1));
        const __m128 s3 = _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(n3), 4));
        g2 = _mm_insert_ps(s3, n2, 0x80);
    }

    // Pack 4 nodes (12 consecutive FP64 -> 16 padded FP32 with lane 3=0)
    static inline void pack_4nodes_f64_to_f32(const double *src, __m256 &r01, __m256 &r23)
    {
        const __m128 f0 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + 0));
        const __m128 f1 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + 4));
        const __m128 f2 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + 8));
        join_4nodes(f0, f1, f2, r01, r23);
    }

    static inline void pack_4nodes_res_f64_to_f32(const double *kp, const double *mp, __m256d vev, __m256 &r01, __m256 &r23)
    {
#ifdef __FMA__
        const __m256d d0 = _mm256_fnmadd_pd(vev, _mm256_loadu_pd(mp + 0), _mm256_loadu_pd(kp + 0));
        const __m256d d1 = _mm256_fnmadd_pd(vev, _mm256_loadu_pd(mp + 4), _mm256_loadu_pd(kp + 4));
        const __m256d d2 = _mm256_fnmadd_pd(vev, _mm256_loadu_pd(mp + 8), _mm256_loadu_pd(kp + 8));
#else
        const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(kp + 0), _mm256_mul_pd(vev, _mm256_loadu_pd(mp + 0)));
        const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(kp + 4), _mm256_mul_pd(vev, _mm256_loadu_pd(mp + 4)));
        const __m256d d2 = _mm256_sub_pd(_mm256_loadu_pd(kp + 8), _mm256_mul_pd(vev, _mm256_loadu_pd(mp + 8)));
#endif
        const __m128 f0 = _mm256_cvtpd_ps(d0), f1 = _mm256_cvtpd_ps(d1), f2 = _mm256_cvtpd_ps(d2);
        join_4nodes(f0, f1, f2, r01, r23);
    }

    // Unpack 4 nodes (16 padded FP32 -> 12 consecutive FP64)
    static inline void unpack_4nodes_f32_to_f64(__m256 v01, __m256 v23, double *dst)
    {
        __m128 g0, g1, g2;
        split_4nodes(v01, v23, g0, g1, g2);
        _mm256_storeu_pd(dst + 0, _mm256_cvtps_pd(g0));
        _mm256_storeu_pd(dst + 4, _mm256_cvtps_pd(g1));
        _mm256_storeu_pd(dst + 8, _mm256_cvtps_pd(g2));
    }

    static inline void unpack_4nodes_f32_to_f64_nrm(__m256 v01, __m256 v23, double *dst, __m256d &acc)
    {
        __m128 g0, g1, g2;
        split_4nodes(v01, v23, g0, g1, g2);
        const __m256d d0 = _mm256_cvtps_pd(g0);
        const __m256d d1 = _mm256_cvtps_pd(g1);
        const __m256d d2 = _mm256_cvtps_pd(g2);
        _mm256_storeu_pd(dst + 0, d0);
        _mm256_storeu_pd(dst + 4, d1);
        _mm256_storeu_pd(dst + 8, d2);
#ifdef __FMA__
        acc = _mm256_fmadd_pd(d0, d0, acc);
        acc = _mm256_fmadd_pd(d1, d1, acc);
        acc = _mm256_fmadd_pd(d2, d2, acc);
#else
        acc = _mm256_add_pd(acc, _mm256_mul_pd(d0, d0));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(d1, d1));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(d2, d2));
#endif
    }

    // Fused FP32 V-cycle core: keeps R (r4_pool) and Z (z4_pool) in 4-floats/node across the entire V-cycle!
    // When FROM_RES == true, builds r4 directly from KX[:,act] - lam*MX[:,act] (eliminates FP64 Ract completely!).
    template <bool FROM_RES, typename Mat>
    void apply_fast_pmg_core(const NoDedT<Mat> *R_in, const NoDedT<Mat> *KX_in, const NoDedT<Mat> *MX_in,
                             const int *act, const double *lam, int k, Mat &Z,
                             std::vector<double> *out_nrm2 = nullptr) const;
#endif

    // Apply raw symmetric p-MG V-cycle (Chebyshev pre -> coarse solve -> Chebyshev post) to block R (n x k) -> Z (n x k)
    template <typename Mat>
    void apply_raw_block(const Mat &R, Mat &Z) const;

    template <typename Mat>
    void apply_vcycle(const Mat &R, Mat &Z) const;

    template <typename Mat>
    void apply_block(const Mat &R, Mat &Z) const;

    // Fused LOBPCG preconditioner directly from (KX, MX, act, lam) -> Z (skips FP64 Ract completely!)
    template <typename Mat>
    bool apply_block_from_res(const Mat &KX, const Mat &MX, const int *act, const double *lam, int k, Mat &Z,
                              std::vector<double> *out_nrm2 = nullptr) const;
};

// ---------------------------------------------------------------- Direct shift-invert for flat elements
// The iteration below is preconditioned by the tet4 mesh of the corners. A flat tet4 is far too stiff in bending (shear locking,
// by about (length / thickness)^2), so for a plate with one or two thin elements over its thickness the preconditioner says nothing
// about the bending modes and the residual stands still. There the stiffness of the C3D10 elements themselves is factored:
// (K + shift M) x = 1 / theta M x, omega^2 = 1 / theta - shift, by block Lanczos (thin_core.hpp) or block Davidson.
struct TetSystem {
    const ModalFineOp &fine;
    bool nodal = false;              // the unloaded stiffness of a plain part, straight into node blocks (nodemat.hpp): the
    NodeMat nodes;                   // unknowns are q itself, held ones as identity rows, and only `K` and `chol` are used
    int n = 0;                       // the unknowns: q, and the three displacements of each node that is not simply a part of q
    std::vector<int> at;             // node -> its first unknown
    thin::Conditions c{0};
    thin::Elements el;
    thin::ElementMatrix stiffness, mass; // stiffness: K0, or K0 + D once `fine` has a preload
    thin::Sym K, M;                  // pattern() and values
    thin::Direct chol;
    double gb = 0;                   // of the factor
    double flops = 0, entries = 0;   // to make it, and in it
    double t_pattern = 0, t_order = 0;

    explicit TetSystem(const ModalFineOp &fine_) : fine(fine_) {}
    // false: the factor would need more memory than FS_MODAL_DIRECT_GB. Does its work once. unloaded: for unloaded_values()
    // only, in node blocks where the part allows it; a later call without it starts again with all matrices
    bool pattern(bool verbose, bool unloaded = false);
    void unloaded_values();
    // the factor of the unloaded stiffness, in single precision while chol.single; its values go as soon as it stands
    bool unloaded_factor();
    void drop_matrix() { const int size = K.n; K = thin::Sym(); K.n = size; nodes = NodeMat(); } // solve_rough() needs the factor alone
    int unknowns() const { return nodal ? fine.n : c.nq; }
    bool fits() const { return K.n && gb <= env_num("FS_MODAL_DIRECT_GB", 3.0); }
    void masses();

private:
    void build(); // conditions, elements and their matrices
};

// The static steps before the modes, one after the other. A solver that gives up leaves its step to the next one.
struct PreloadSteps {
    const ModalFineOp &fine;
    ModalPreload &pl;
    AlignedMat b, x;
    Vec q, load, u;
    bool first = true, open = false;
    PreloadSteps(const ModalFineOp &fine_, ModalPreload &pl_) : fine(fine_), pl(pl_), b(fine_.n, 1), x(fine_.n, 1), u(3 * (size_t)fine_.N, 0.0)
    {
        std::fill(x.col_ptr(0), x.col_ptr(0) + fine.n, 0.0);
        // The energy of what is left against that of the state: the inner forces come from other code than the operator that found it
        pl.settled = [this](const Vec &rest) {
            AlignedMat r(fine.n, 1);
            right_side(rest, r);
            double left = 0.0, all = 0.0;
            for (int i = 0; i < fine.n; i++) {
                all += x.col_ptr(0)[i] * b.col_ptr(0)[i];
                if (fine.diag_k[(size_t)i] > 0.0) left += r.col_ptr(0)[i] * r.col_ptr(0)[i] / fine.diag_k[(size_t)i];
            }
            return left <= 1e-8 * std::fabs(all);
        };
    }
    ~PreloadSteps() { pl.settled = nullptr; }
    PreloadSteps(const PreloadSteps &) = delete;
    // openmp(true) .. openmp(false) around what needs the threads of OpenMP. False: the solver gave up.
    template <class Solve, class OpenMP> bool run(const Solve &solve, const OpenMP &openmp)
    {
        const Model &m = fine.m;
        for (;;) {
            if (!open) {
                openmp(true);
                const bool more = pl.next(first ? nullptr : &q, load);
                openmp(false);
                first = false;
                if (!more) return true;
                right_side(load, b);
                open = true;
            }
            if (!solve(b, x)) return false;
            open = false;
            q.assign(x.col_ptr(0), x.col_ptr(0) + fine.n);
            fine.expand_one(q.data(), u.data());
            for (const auto &t : fine.tie.order) {
                if (m.qn[(size_t)t.slave] < 0) continue;
                const size_t p = (size_t)m.qn[(size_t)t.slave];
                const double *v = &u[3 * (size_t)t.slave];
                if (m.has_transform) u_to_q(&m.node_Q[9 * p], v, &q[3 * p]);
                else std::copy(v, v + 3, &q[3 * p]);
            }
        }
    }
private:
    void right_side(const Vec &load, AlignedMat &b) const
    {
        const Model &m = fine.m;
        double *bp = b.col_ptr(0);
        if (fine.tie.active) { // the force on a tied node goes to its masters
            Vec f(3 * (size_t)fine.N, 0.0);
            for (int p = 0; p < m.nq_nodes; p++) {
                double *fp = &f[3 * (size_t)m.keep[(size_t)p]];
                if (m.has_transform) q_to_u(&m.node_Q[9 * (size_t)p], &load[3 * (size_t)p], fp);
                else std::copy(&load[3 * (size_t)p], &load[3 * (size_t)p] + 3, fp);
            }
            fine.restrict_one(f.data(), bp);
        } else {
            for (int i = 0; i < fine.n; i++) bp[i] = fine.fixed_eff[(size_t)i] ? 0.0 : load[(size_t)i];
        }
        if (fine.eq.active) fine.eq.project_block(b);
    }
};

enum class Preloaded { No, Yes, WithModes }; // No: the caller needs another way

// modal_direct.cpp
// elsewhere: the solves with the factor on another processor; false: not this one, the CPU does it
bool coarse_eigen_init(const CoarseModalData &cm, const CoarseChol *chol,
                       const OrderedAmg *amg, double sigma_c, int nb_want,
                       Eigen::MatrixXd &Xc_out, std::vector<double> &lam_c_out, int more = 0,
                       const std::function<bool(const Eigen::MatrixXd &, Eigen::MatrixXd &)> &elsewhere = {});
bool solve_modal_dense(const ModalFineOp &fine, int nev_want,
                       std::vector<double> &evals, Eigen::MatrixXd &X_out);
double lanczos_columns(int nev);
double lanczos_cost(const TetSystem &sys, int elements, int nev);
bool solve_modal_direct(const ModalFineOp &fine, bool supported, double lam_first, int nev, double fmin, double fmax, bool verbose, ModalOut &out,
                        double budget, double asked, std::unique_ptr<TetSystem> &plan, const std::function<void(bool)> &openmp, double trust);
constexpr double RIGID_SHARE = 1e-3; // of the shift, which is small beside the first real mode: a motion of a loose part lies below
int seed_rigid_modes(const Model &m, const ModalFineOp &fine, const EqProj &eq, double sigma, AlignedMat &X, bool verbose, std::vector<int> *put_in = nullptr);
void compute_modal_postproc(const Model &m, const ModalFineOp &fine, ModalOut &out);
int count_slivers(const Model &m, double least);
double steps_by_shape(const Model &m);
double loaded_cost(const TetSystem &sys, int elements, int nev);
double loaded_slivers(int n, int nev);
double loaded_general(int n);
Preloaded solve_preload_direct(ModalFineOp &fine, TetSystem &sys, PreloadSteps &steps, const std::function<void(bool)> &openmp, double tol, int nev, double fmin, double fmax, bool verbose, ModalOut &out);
Preloaded solve_preload(ModalFineOp &fine, std::unique_ptr<CoarseModalData> &cm_, std::unique_ptr<ModalPrecond> &pre_, ModalPreload &pl, std::unique_ptr<TetSystem> &sys, int threads, double tol, int nev, double fmin, double fmax, bool verbose, ModalOut &out);

} // namespace modal_parts
} // namespace fs
