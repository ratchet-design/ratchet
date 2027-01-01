// Shared quadratic tri6 surface geometry, BVH broad-phase, closest-point projection,
// and Augmented Lagrangian *TIE constraint contributor with exact Galerkin coarse-grid coupling.
#pragma once
#include "fastsolve.hpp"
#include "nonlinear.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

namespace fs {

inline double dot3(const double a[3], const double b[3])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline void cross3(const double a[3], const double b[3], double c[3])
{
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

inline void gather_face_coords(const Model::SurfFace &f, const double *X, double Xf[18])
{
    for (int a = 0; a < 6; a++) {
        const double *p = X + 3 * (size_t)f.nd[a];
        Xf[3 * a + 0] = p[0];
        Xf[3 * a + 1] = p[1];
        Xf[3 * a + 2] = p[2];
    }
}

// Scales v to length 1, or to zero below 1e-30. Returns the length it had.
inline double unit_or_zero(double v[3])
{
    const double l = std::sqrt(dot3(v, v));
    if (l > 1e-30) {
        const double inv = 1.0 / l;
        v[0] *= inv; v[1] *= inv; v[2] *= inv;
    } else {
        v[0] = v[1] = v[2] = 0.0;
    }
    return l;
}

// C3D10 face node indices (corners 0..2 + midsides 3..5) matching CalculiX S1..S4 / P1..P4.
// Ordered so (x1 - x0) x (x2 - x0) points INWARD; outward normal is (t_eta x t_xi) / ||...||.
static constexpr int FS_TET10_FACE[4][6] = {
    {0, 1, 2, 4, 5, 6}, // S1 / P1: corners 1-2-3
    {0, 3, 1, 7, 8, 4}, // S2 / P2: corners 1-4-2
    {1, 3, 2, 8, 9, 5}, // S3 / P3: corners 2-4-3
    {2, 3, 0, 9, 7, 6}  // S4 / P4: corners 3-4-1
};

// Evaluate quadratic tri6 shape functions and first derivatives at (xi, eta) in reference triangle.
inline void tri6_shape(double xi, double eta, double N[6], double dN_xi[6], double dN_eta[6])
{
    const double z = 1.0 - xi - eta;
    N[0] = z * (2.0 * z - 1.0);
    N[1] = xi * (2.0 * xi - 1.0);
    N[2] = eta * (2.0 * eta - 1.0);
    N[3] = 4.0 * z * xi;
    N[4] = 4.0 * xi * eta;
    N[5] = 4.0 * eta * z;

    dN_xi[0] = 1.0 - 4.0 * z;      dN_eta[0] = 1.0 - 4.0 * z;
    dN_xi[1] = 4.0 * xi - 1.0;     dN_eta[1] = 0.0;
    dN_xi[2] = 0.0;                dN_eta[2] = 4.0 * eta - 1.0;
    dN_xi[3] = 4.0 * (z - xi);     dN_eta[3] = -4.0 * xi;
    dN_xi[4] = 4.0 * eta;          dN_eta[4] = 4.0 * xi;
    dN_xi[5] = -4.0 * eta;         dN_eta[5] = 4.0 * (z - eta);
}

// Evaluate position x(xi, eta), tangent vectors t_xi, t_eta, and outward unit normal n_out on a tri6 face.
// Xf holds 6*3 coordinates (row-major: node a at Xf[3*a..3*a+2]).
void tri6_eval(const double Xf[18], double xi, double eta, double x[3], double t_xi[3], double t_eta[3], double n_out[3]);

// Conservative Bezier-hull AABB for a (possibly curved) quadratic tri6 face.
void tri6_bezier_aabb(const double Xf[18], double lo[3], double hi[3]);

struct Tri6Proj {
    int face_idx = -1;
    double xi = 0.0, eta = 0.0;
    double x[3] = {0.0, 0.0, 0.0};
    double n_out[3] = {0.0, 0.0, 0.0}; // outward unit normal at (xi, eta)
    double dist = 1e300;               // unsigned Euclidean distance ||p - x||
    double signed_gap = 1e300;         // (p - x) . n_out (> 0 outside, < 0 penetrating)
    bool on_boundary = false;
};

// Exact closest-point projection of 3D point p onto a (possibly curved) tri6 face Xf[18].
Tri6Proj tri6_closest_point(const double Xf[18], const double p[3]);

// Flat-array binary AABB BVH over a list of tri6 surface faces (reused by *TIE and *CONTACT PAIR).
class SurfaceBvh {
public:
    void build(const std::vector<Model::SurfFace> &faces, const double *X_cur);
    void refit(const std::vector<Model::SurfFace> &faces, const double *X_cur);
    bool empty() const { return nodes_.empty(); }

    // Exact closest point across all faces within max_dist (returns face_idx >= 0 if found). seed: a face likely to be
    // the one, such as that of the last call; it only shortens the search.
    Tri6Proj closest_point(const std::vector<Model::SurfFace> &faces, const double *X_cur,
                           const double p[3], double max_dist, int seed = -1) const;

    // Exact closest point across faces satisfying accept(face_idx, pr) within max_dist.
    Tri6Proj closest_point_if(const std::vector<Model::SurfFace> &faces, const double *X_cur,
                              const double p[3], double max_dist,
                              const std::function<bool(int, const Tri6Proj &)> &accept, int seed = -1) const;

    // The nearest face p lies over: its projection satisfies accept, which has to refuse one that is off the normal of the
    // face by more than tol. After keep_normals whole branches are left out by their normals; without, only by distance.
    Tri6Proj closest_point_over(const std::vector<Model::SurfFace> &faces, const double *X_cur, const double p[3], double max_dist,
                                double tol, const std::function<bool(int, const Tri6Proj &)> &accept) const;
    void keep_normals(const std::vector<Model::SurfFace> &faces, const double *X_cur); // from now on, also in refit

    // Visit every face index whose conservative AABB overlaps [qlo, qhi].
    void query_aabb(const double qlo[3], const double qhi[3], const std::function<void(int)> &cb) const;

private:
    template <class Accept, class Skip>
    Tri6Proj search(const std::vector<Model::SurfFace> &faces, const double *X_cur, const double p[3], double max_dist,
                    int seed, const Accept &accept, const Skip &skip) const;

    struct Node {
        double lo[3], hi[3];
        int left = -1;   // >= 0 internal left child; < 0 leaf
        int right = -1;  // >= 0 internal right child
        int start = 0;   // leaf range into order_
        int count = 0;
    };
    std::vector<Node> nodes_;
    std::vector<int> order_;
    struct Cone { double n[3], angle, tan; }; // holds the normals of all faces of a node; tan < 0: no bound
    std::vector<Cone> cones_;
    int build_rec(const std::vector<double> &flos, const std::vector<double> &fhis,
                  const std::vector<double> &fcen, int start, int count);
};

// Resolve *TIE pairs from Deck onto Model (building BVHs on master surfaces, computing tri6 projections,
// and adjusting slave node coordinates in m.X when ADJUST=YES). Called in build_model() before jinv/wdet!
void build_model_ties(Model &m, const Deck &d);

// Global directions (bit 0 = x) in which the tied node follows its master face. A direction that a support, a rigid body
// or the first term of an *EQUATION sets already is not tied as well (CalculiX: "no tied constraint is generated"). A dof
// turned by *TRANSFORM stands for the free direction it has its largest part in. A tie the other way round (TiePair::back)
// holds where supports hold all it follows in every direction: the ties of those nodes are off, and nothing else would hold the master.
uint8_t tie_directions(const Model &m, const Model::TiePair &tp, const std::vector<char> &fixed);

// Augmented Lagrangian *TIE constraint ForceContributor with exact 3x3 diagonal and exact Galerkin coarse coupling.
class TieContributor : public ForceContributor {
public:
    explicit TieContributor(const Model &m);

    void begin_step(int step_idx, bool nlgeom, const std::vector<char> &step_fixed) override;
    bool eval_force(const Vec &u_nodes, double load_factor, Vec &f_int_nodes, Vec &f_ext_nodes) override;
    void apply_tangent(const Vec &u_nodes, double load_factor, const Vec &du_nodes, Vec &y_nodes) const override;
    bool supports_f32_tangent() const override { return true; }
    bool apply_tangent_f32_4(const float *u4, float *f4) const override;
    void add_diag(const Vec &, double, Vec &diag_nodes) const override { add_diag_stride(3, diag_nodes.data()); }
    void add_diag3(const Vec &, double, Vec &diag3_nodes) const override { add_diag_stride(6, diag3_nodes.data()); }
    bool is_symmetric() const override { return true; }
    bool is_linear() const override { return true; }
    bool is_path_dependent() const override { return false; }
    bool augment(const Vec &u_nodes, double u_ref, double tol) override;
    void commit() override;
    void rollback() override;

    // The stiffness of a pair is ten times that of its nodes, and in a *DYNAMIC step the inertia over a short increment is
    // part of theirs: with less, each sweep would close a small share of the gap only. diag3: what motion adds to the
    // diagonal, 6 per node. Null: the material alone.
    void set_added_stiffness(const Vec *diag3);

    // The problem eliminates the ties of this step itself (TieExact): no force, no stiffness. ver: number of the
    // coarse pattern, which changes with the ties that hold.
    void set_exact(bool on, uint64_t ver) { exact_ = on; ver_ = ver; }
    uint64_t coarse_pattern_version() const override { return ver_; }

    bool has_coarse_coupling() const override { return !exact_ && !pairs_.empty(); }
    void collect_coarse_pairs(const Coarse &co, std::vector<std::pair<int, int>> &pairs) const override;
    void assemble_coarse(const Coarse &co, bool spd_fallback,
                         const std::function<void(int, int, const double *)> &add_block) const override;
    // The assembled fine tangent is K. Exact ties need T'KT, which it does not form, so it stays off with them.
    bool fine_tangent_ready() const override { return !exact_; }
    bool packed_points(PackedTangent &) const override { return exact_ || pairs_.empty(); }
    void node_blocks(const std::function<void(int, int, const double *)> &add) const override;

    // Diagnostics / unit-test inspection
    int num_pairs() const { return (int)pairs_.size(); }
    double max_gap(const Vec &u_nodes) const;

private:
    struct Pair {
        int slave = -1;
        int master[6] = {-1, -1, -1, -1, -1, -1};
        double w[6] = {0, 0, 0, 0, 0, 0};
        double k = 0.0, k0 = 0.0; // now, and from the material alone
        uint8_t active_dof = 7; // tie_directions() of the step
    };
    // sum of w * u over the master nodes, component d; u has STRIDE numbers per node
    template <int STRIDE, class T> static T master_value(const Pair &p, const T *u, int d)
    {
        T s = 0;
        for (int a = 0; a < 6; a++)
            if (p.w[a] != 0.0) s += (T)p.w[a] * u[STRIDE * (size_t)p.master[a] + (size_t)d];
        return s;
    }
    void add_diag_stride(size_t stride, double *dp) const; // of add_diag (3) and add_diag3 (6 per node)
    const Model &m_;
    std::vector<Pair> pairs_;
    const std::vector<char> *sfix_ = nullptr;
    void look_for_unheld(int step_idx, const std::vector<char> &step_fixed);
    bool said_ = false;  // the note that a part follows the held side
    Vec lam_trial_;      // 3 per pair
    Vec lam_committed_;  // 3 per pair
    double alpha_ = 10.0;
    bool exact_ = false;
    uint64_t ver_ = 0;
};

// Exact elimination of *TIE: the tied directions of a slave node follow its masters, u = T q, so the solver works with
// T'KT and no penalty is needed. For models without *TRANSFORM, where every node has its own dofs.
class TieExact {
public:
    using Term = TieTerm;

    // The ties that hold with the step's fixed dofs. False: they follow each other in a circle, or there are none.
    bool build(const Model &m, const std::vector<char> &bc);
    // The coarse dofs of the slave corners follow the coarse dofs of the masters.
    void build_coarse(const Coarse &co);

    template <int S, class T> void expand(T *u) const
    {
        for (const Entry &e : order_) {
            T v[3] = {0, 0, 0};
            for (int a = 0; a < e.n; a++) {
                const T *um = u + S * (size_t)e.master[a], w = (T)e.w[a];
                for (int d = 0; d < 3; d++) v[d] += w * um[d];
            }
            for (int d = 0; d < 3; d++) if (e.on[d]) u[S * (size_t)e.slave + (size_t)d] = v[d];
        }
    }
    template <int S, class T> void restrict_(T *f) const
    {
        for (size_t i = order_.size(); i-- > 0;) {
            const Entry &e = order_[i];
            T *fs = f + S * (size_t)e.slave, g[3];
            for (int d = 0; d < 3; d++) { g[d] = e.on[d] ? fs[d] : (T)0; if (e.on[d]) fs[d] = 0; }
            for (int a = 0; a < e.n; a++) {
                T *fm = f + S * (size_t)e.master[a];
                const T w = (T)e.w[a];
                for (int d = 0; d < 3; d++) fm[d] += w * g[d];
            }
        }
    }
    // dst[tied dof] = src[tied dof], src with 4 values per node
    template <class T> void copy_slaves(const T *src4, double *dst) const
    {
        for (const Entry &e : order_)
            for (int d = 0; d < 3; d++) if (e.on[d]) dst[3 * (size_t)e.slave + (size_t)d] = src4[4 * (size_t)e.slave + (size_t)d];
    }
    void add_diag3(Vec &diag3) const // what T'KT has more than K in the 3x3 blocks of the masters (elastic)
    {
        for (size_t i = 0; i < diag_node_.size(); i++)
            for (int k = 0; k < 6; k++) diag3[6 * (size_t)diag_node_[i] + (size_t)k] += diag6_[6 * i + (size_t)k];
    }

    void coarse_expand(double *ec) const;
    void coarse_restrict(double *rc) const;
    const std::vector<int> &coarse_slaves() const { return c_slaves_; }
    // The coarse dofs that coarse node p follows; null for a node that is not tied
    const std::vector<Term> *coarse_terms(int p) const { return c_id_[(size_t)p] < 0 ? nullptr : &c_terms_[(size_t)c_id_[(size_t)p]]; }

    const std::vector<char> &fixed() const { return fixed_; } // the step's fixed dofs and the tied ones
    void set_fixed(const std::vector<char> &bc); // of a step with the same ties
    bool same_ties(const TieExact &o) const;
    int size() const { return (int)order_.size(); }
    void nodes(TiedNodes &t) const { t.id = id_; t.terms = terms(); }
    void coarse_nodes(TiedNodes &t) const { t.id = c_id_; t.terms = c_terms_; }

private:
    struct Entry {
        int slave = -1, n = 0;
        int master[6];
        double w[6];
        bool on[3] = {false, false, false};
    };
    void build_diag(const Model &m);
    std::vector<std::vector<Term>> terms() const; // every slave in terms of nodes that follow no other in that direction

    std::vector<Entry> order_;  // a master that is a slave itself comes before its slaves
    std::vector<int> id_;       // node -> index in order_, -1 without a tie
    std::vector<char> fixed_;
    std::vector<int> diag_node_;
    Vec diag6_;
    std::vector<int> c_slaves_, c_id_;
    std::vector<std::vector<Term>> c_terms_;
    std::vector<std::array<bool, 3>> c_on_;
};

} // namespace fs
