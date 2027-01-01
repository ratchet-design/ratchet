// Contact ForceContributor for *CONTACT PAIR / *SURFACE INTERACTION / *SURFACE BEHAVIOR
// Supports SURFACE TO SURFACE & NODE TO SURFACE, SMALL SLIDING & finite sliding,
// HARD / LINEAR / EXPONENTIAL pressure-overclosure laws, ADJUST=<tol|nset>,
// exact symmetric finite-sliding tangent (5x5 local form with Coulomb friction),
// exact 3x3 diagonal blocks, and monotonic Galerkin coarse-grid coupling.
#pragma once
#include "fastsolve.hpp"
#include "nl_mortar.hpp"
#include "nl_seen_pairs.hpp"
#include "nl_surface.hpp"
#include "nonlinear.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace fs {

// Resolve *CONTACT PAIR / *SURFACE INTERACTION from Deck onto Model and apply ADJUST=<tol|nset>
// directly to m.X prior to element jinv/wdet computation (matching CalculiX).
void build_model_contacts(Model &m, const Deck &d);

class ContactContributor : public ForceContributor, public ContactPart {
public:
    explicit ContactContributor(const Model &m);

    void begin_step(int step_idx, bool nlgeom, const std::vector<char> &step_fixed) override;
    bool eval_force(const Vec &u_nodes, double load_factor, Vec &f_int_nodes, Vec &f_ext_nodes) override;
    void update_tangent(const Vec &u_nodes, double load_factor) override;
    void apply_tangent(const Vec &u_nodes, double load_factor, const Vec &du_nodes, Vec &y_nodes) const override;
    bool supports_f32_tangent() const override { return true; }
    bool apply_tangent_f32_4(const float *u4, float *f4) const override;
    void add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const override;
    void add_diag3(const Vec &u_nodes, double load_factor, Vec &diag3_nodes) const override;
    bool is_symmetric() const override { return !any_friction_ || frozen_; }
    bool is_linear() const override { return false; }
    bool is_path_dependent() const override { return any_friction_; }
    bool hold_pairing(const Vec &u_nodes) override;
    bool renew_pairing(const Vec &u_nodes) override;
    int kept_at_rim() const override;
    void passed_through(const Vec &u_nodes, ContactPassed &out) override;
    void count_touching(std::vector<int> &n) const override;
    void friction_pairs(std::vector<char> &p) const override;
    bool friction_touches() override;
    void contact_sums(ContactSums &c) const override;
    void save_pairing(PairingSave &p) const override;
    void load_pairing(const PairingSave &p) override;
    void reset_warm_contact_pairing() override;
    void commit() override;
    void rollback() override;
    void contact_values(const Vec &u_nodes, std::vector<ContactValues> &out) override;
    void heat_links(const Vec &u_nodes, std::vector<HeatLink> &out) override;

    // ContactPart
    const std::vector<int> &contact_nodes() const override { return contact_nodes_; }
    void record_planes(bool on) override { planes_on_ = on; planes_valid_ = false; }
    int planes(const Vec &u) override;
    void plane_rows(const double *U, int wide, int cap, int j0, int j1, double *B) const override;
    void plane_force(const double *v, double *t) override;
    void plane_scatter(const double *t, Vec &f) const override;
    void plane_tangent(const double *B, int cap, int m, double *J, bool secant) const override;
    void plane_state(std::vector<uint64_t> &s) const override;
    bool hold(const Vec &u) override { return hold_pairing(u); }
    void pairing(Pairing &p) const override;
    void set_pairing(const Pairing &p) override;
    double untimely_friction(bool since_touch) const override;
    void friction_starts_here(bool on) override;
    void friction_follows(bool on) override;
    bool friction_holds(bool on) override;
    bool friction_lands() const override;
    double friction_along() const override;
    double friction_turn() const override;
    void friction_paths(std::vector<FrictionPath> &out) const override;
    void keep_smoother(bool on) override { smoother_kept_ = on; f32_cache_valid_ = on; }

    // The symmetric part of the tangent, for a preconditioner: without the coupling of friction to the contact force
    bool fine_tangent_ready() const override { return true; }
    void node_blocks(const std::function<void(int, int, const double *)> &add) const override;
    void tangent_blocks(const std::function<void(int, int, const double *)> &add) const override; // with that coupling
    bool node_blocks_move() const override { return true; }
    bool packed_points(PackedTangent &t) const override;
    bool has_coarse_coupling() const override { return !pairs_.empty(); }
    uint64_t coarse_pattern_version() const override { return coarse_pattern_version_; }
    void collect_coarse_pairs(const Coarse &co, std::vector<std::pair<int, int>> &pairs) const override;
    void assemble_coarse(const Coarse &co, bool spd_fallback,
                         const std::function<void(int, int, const double *)> &add_block) const override;
    void allow_rounding(bool on) override { fast_ = on; }
    int coarse_parts() const override { return (int)active_pts_.size(); }
    void assemble_coarse_part(const Coarse &co, bool spd_fallback, int from, int to,
                              const std::function<void(int, int, const double *)> &add_block) const override;
    void assemble_coarse_sums(const Coarse &co, bool spd_fallback, int from, int to,
                              const std::function<void(int, int, const double *)> &add_block) const override;

    // Diagnostics / unit-test inspection
    int num_active() const { return (int)active_pts_.size(); }
    double max_penetration() const;
    double total_normal_force() const;

private:
    struct FricState {
        double tau[3] = {0.0, 0.0, 0.0};
        double slip[3] = {0.0, 0.0, 0.0}; // finite sliding: the part of the slip that stays when the load goes
        bool in_contact = false;
    };

    // Friction of finite-sliding surface to surface contact at the end of the last increment: the stress of every contact
    // point as the law left it, by its place on the slave face. A field fitted through them would not be the limited stress,
    // and each increment would lose friction where nothing moves.
    struct FaceFric {
        struct Pt { double xi, eta, tau[3]; };
        std::vector<int> off; // per slave face: its first point; one more entry for the end
        std::vector<Pt> pts;
        // the stress a point at (xi, eta) starts from; false: the face carried nothing
        bool at(int face, double xi, double eta, double tau[3]) const;
    };

    struct SlavePt {
        int entity_idx = 0;        // STS: slave face idx; NTS: slave solver node idx
        int n_nodes = 1;           // 6 for STS, 1 for NTS
        int nd[6] = {-1, -1, -1, -1, -1, -1};
        double Ns[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double w0 = 0.0;           // reference area weight
        double xi_s = 0.0, eta_s = 0.0;
        // Frozen reference projection for SMALL SLIDING
        int ref_mf = -1;
        double ref_n[3] = {0.0, 0.0, 0.0};
        double ref_Nm[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double ref_g0 = 1e300;
        // Node to surface: master face and clearance state, both fixed after PAIRING_UPDATES tangents of an increment
        int cur_mf = -1;
        bool in_range = false;
        bool past_rim = false;     // holds its partner although it lies past the rim, until the partners are renewed
        int rim_moves = 0;         // how often a renewal in this increment gave or took its partner
        bool in_range_committed = false; // in_range at the end of the last increment
        bool holds_range = false;  // was in range when the increment began, and no renewal has let it go since
        int left_mf = -1;          // the face a renewal in this increment took it from
        bool between = false;      // pressed on the edge of two faces that send it to each other: both carry it
        double past_range = 0.0;   // carries although its clearance is past the range, by this share of it; 0: it is not
        // Coulomb friction history (committed vs trial)
        FricState fric_committed;
        FricState fric_trial;
    };

    struct PairData {
        int cp_idx = 0;
        int slave_surf = -1;
        int master_surf = -1;
        Deck::PressureOverclosure po_type = Deck::PressureOverclosure::Hard;
        double k_lin = 0.0;
        double sigma_inf = 0.0;              // LINEAR, node to surface: tension at large clearance (0: no smooth law)
        double c0_lin = 0.0;                 // LINEAR, node to surface: contact up to a clearance of c0_lin * sqrt(area)
        double c0_exp = 0.0;
        double p0_exp = 0.0;
        bool surface_to_surface = false;
        bool small_sliding = false;
        bool has_friction = false;
        double mu_fric = 0.0;
        double k_tan = 0.0;
        double mean_edge = 1.0;
        double edge_tol = 1e-2;
        bool has_interior_edges = false;
        std::vector<SlavePt> slave_pts;
        FaceFric face_fric_committed;        // finite sliding, surface to surface
        // Finite sliding, surface to surface: the parts of a slave face that lie over master faces, kept like the partners
        struct Clip { int mf; int nv; double area; Pt2 poly[8]; };
        static bool differ(const std::vector<Clip> &a, const std::vector<Clip> &b); // by more than 1e-4 of the face
        std::vector<std::vector<Clip>> clips; // per slave face
        bool clips_known = false;
        Vec touch_u;                         // contact nodes where the pair touches first (friction_touches); empty: the increment starts there
        std::vector<uint8_t> free_edge_mask; // per master face: bits 0..2 edge is a free edge, 3..5 corner lies on one
        std::vector<double> master_E;        // per master face element Young's modulus
        // Master node-to-face adjacency for C0-continuous averaged master nodal normals (NTS multi-face)
        std::vector<int> mf_local_nd;        // 6 * n_mfaces: local master node index
        std::vector<int> mnode_face_off;     // n_mnodes + 1: CSR offsets into mnode_face_idx
        std::vector<int> mnode_face_idx;     // incident master faces per local master node
        std::vector<double> mf_nodal_n;      // 18 * n_mfaces: smoothed outward normal per master face node
        std::vector<int> flat_adj;           // 12 * n_mfaces: flat_neighbors
        SurfaceBvh bvh;
        // Node to surface with smooth normals: where a node was looked up last and how far off the master it was. No point
        // of the master has come closer than its nodes moved since, so most nodes need no look at it (evaluate_active_state).
        struct Far { double x[3]; double d; double way; int mf; };
        std::vector<Far> far;                // per slave point; d <= 0: unknown
        std::vector<double> master_x;        // master nodes of the last evaluation
        double master_way = 0.0;             // sum over the evaluations of the largest move of a master node
        size_t plane_off = 0;                // first slot of its points in plane_slot_

        // How far from each other faces are still looked at: factor edge lengths, or the reach of an exponential law
        double halo(double factor) const
        {
            return std::max(factor * mean_edge, po_type == Deck::PressureOverclosure::Exponential ? 8.0 * c0_exp : 0.0);
        }
    };

    // Cached active integration point for tangent, diagonal, and coarse Galerkin assembly.
    // Tangent is represented as z(du)^T M5 z(dv) where z = [D, A0, A1, B0, B1]^T.
    struct ActivePt {
        int pair_idx = 0;
        int slave_pt_idx = 0;
        int entity_idx = 0;
        int mf_idx = -1;
        int ns = 1;
        int s_nd[6] = {-1, -1, -1, -1, -1, -1};
        int s_cidx[6] = {-1, -1, -1, -1, -1, -1};
        double Ns[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        int m_nd[6] = {-1, -1, -1, -1, -1, -1};
        int m_cidx[6] = {-1, -1, -1, -1, -1, -1};
        double Nm[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double dNm0[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double dNm1[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double n[3] = {0.0, 0.0, 0.0};
        double t0[3] = {0.0, 0.0, 0.0};
        double t1[3] = {0.0, 0.0, 0.0};
        double g = 0.0;
        double p = 0.0;
        double w0 = 0.0;
        double kn = 0.0;
        double xi_s = 0.0, eta_s = 0.0;
        bool has_geom = false;
        double M5[5][5] = {};
        double Hi00 = 0.0, Hi01 = 0.0, Hi11 = 0.0;
        double mi00 = 0.0, mi01 = 0.0, mi11 = 0.0;
        double k00 = 0.0, k01 = 0.0, k11 = 0.0;
        // Coulomb friction tangent state
        bool has_fric = false;
        bool fric_slip = false;    // slides at the end of the increment
        bool fric_bent = false;    // slid on the way, or touched on it
        double kt_w = 0.0;
        double kt_w_raw = 0.0;
        double fric_slip_scale = 1.0;
        double fric_mu_kn = 0.0;
        double fric_dir[3] = {0.0, 0.0, 0.0};
        double fric_off[3] = {0.0, 0.0, 0.0}; // fric_dir times the root of the share of the stiffness that sliding takes along it
        double fric_tau_w[3] = {0.0, 0.0, 0.0};
        double fric_wV[3] = {0.0, 0.0, 0.0};
        double fric_wVn = 0.0;
        double fric_dum0[3] = {0.0, 0.0, 0.0};
        double fric_dum1[3] = {0.0, 0.0, 0.0};
    };

    // All of them in their order. They stay where the threads have written them, in tls_ (they are large, a copy takes longer
    // than what is done with them).
    bool fast_ = false; // allow_rounding
    class ActivePts {
        std::vector<const ActivePt *> at_;
    public:
        ActivePts() = default;
        ActivePts(const ActivePts &) = delete;
        ActivePts &operator=(const ActivePts &) = delete;
        struct It {
            const ActivePt *const *p;
            const ActivePt &operator*() const { return **p; }
            It &operator++() { ++p; return *this; }
            bool operator!=(const It &o) const { return p != o.p; }
        };
        It begin() const { return {at_.data()}; }
        It end() const { return {at_.data() + at_.size()}; }
        size_t size() const { return at_.size(); }
        const ActivePt &operator[](size_t i) const { return *at_[i]; }
        void clear() { at_.clear(); }
        void add(const std::vector<ActivePt> &v, size_t lo, size_t hi) { for (size_t i = lo; i < hi; i++) at_.push_back(&v[i]); }
    };

    // Compact float32 active point cache for inner V-cycle smoother & Lanczos (reduces memory traffic ~3x)
    struct ActivePtF32 {
        int s_cidx[6];
        int m_cidx[6];
        float Ns[6];
        float Nm[6];
        float dNm0[6];
        float dNm1[6];
        float n[3];
        float t0[3];
        float t1[3];
        float m00, m11, m12, m22, m13, m14, m24, g;
        int fric_idx;
        uint8_t ns;
        uint8_t flags; // bit0=has_geom, bit1=has_fric, bit2=fric_bent
    };

    struct ActiveFricF32 {
        float Hi00, Hi01, Hi11;
        float mi00, mi01, mi11;
        float k00, k01, k11;
        float kt_w_raw, slip_scale, mu_kn, wVn;
        float dir[3], off[3];
        float tau_w[3];
        float wV[3];
        float dum0[3];
        float dum1[3];
    };

    // A contact point on its tangent plane, and the state plane_force left it in
    struct PlanePt {
        uint64_t key = 0;
        int pair_idx = -1;
        int ns = 1;
        int s_cidx[6] = {-1, -1, -1, -1, -1, -1};
        int m_cidx[6] = {-1, -1, -1, -1, -1, -1};
        double Ns[6] = {}, Nm[6] = {};
        double n[3] = {};
        double g0 = 0.0, w0 = 0.0, k_pen = 0.0, k_t = 0.0;
        double V0[3] = {};             // trial friction stress at the evaluation
        double range = 1e300;          // LINEAR, node to surface: nothing acts beyond this clearance
        bool in_range = true, fric = false;
    };
    struct PlaneState {
        bool on = false, slip = false;
        double C[3][3] = {}, Cs[3][3] = {}; // tangent, and the secant one of a sliding point
    };

    struct alignas(64) ContactTls {
        std::vector<ActivePt> pts;
        std::vector<double> f64;
        std::vector<float> f32;
        std::vector<double> d3;
    };

    void evaluate_active_state(const Vec &u_nodes, Vec *f_int_nodes);
    void forget_rim_moves(); // and what the renewals of this increment let go
    void forget_clips();     // surface to surface: cut the slave faces anew at the next evaluation
    // point of the master surface that carries a slave node of area w0 at x; no face when the node is not over the surface.
    // keep: up to 1 % past the rim it still has one; past: it needed that
    static Tri6Proj node_projection(const PairData &pd, const std::vector<Model::SurfFace> &faces, const double *X,
                                    const double x[3], double w0, int seed = -1, bool keep = false, bool *past = nullptr);
    bool contact_u_matches(const Vec &u_nodes) const;
    void record_contact_u(const Vec &u_nodes);
    void register_seen_pair(int pair_idx, int entity_idx, int mf_idx);
    void seed_active_halo_cur();
    void ensure_tls(int nt) const;
    void build_f32_cache() const;
    template <int N, int STRIDE, class T> void reduce_tls(std::vector<T> ContactTls::*buf, int nt, T *out) const;
    void push_coarse(int fnode, int *arr, int &cnt) const;
    int slave_coarse_nodes(const PairData &pd, int entity, int arr[8]) const; // their number, at most 8
    static void apply_point(const ActivePt &ap, const double *uc, double *lf);
    void apply_tangent_f64_range(size_t lo, size_t hi, const double *uc, double *lf) const;
    void apply_tangent_f32_range(size_t lo, size_t hi, const float *uc, float *lf) const;
    void add_diag3_range(size_t lo, size_t hi, double *ld3) const;

    const Model &m_;
    const std::vector<char> *sfix_ = nullptr;
    bool any_friction_ = false;
    bool nlgeom_ = false;
    bool frozen_ = false;            // *FREQUENCY step: the contacts stay as the preload left them, friction holds
    bool renewing_ = false;          // renew_pairing looks the partners up
    double let_go_ = 1.0;            // and lets go the points in range whose clearance is past this multiple of the range
    int range_renewals_ = 0;         // renewals of this increment that found such points
    int tangents_ = 0;               // tangents built in this increment
    int committed_ = -1;             // tangents_ at the last commit, until the next increment moves the nodes
    std::vector<PairData> pairs_;
    std::vector<int> contact_nodes_; // sorted deduplicated solver node indices touched by contact surfaces
    std::vector<int> node_to_cidx_;  // solver node -> index in contact_nodes_, -1 otherwise
    Vec X_cur_;                      // 3 * m_.n_nodes (updated only on contact_nodes_)
    Vec cached_u_contact_;           // 3 * contact_nodes_.size()
    Vec u_committed_contact_;        // 3 * contact_nodes_.size() (committed displacement at start of increment)
    bool cache_valid_ = false;
    // Finite sliding: a point that was open when the increment began starts without friction and without the slip it left with
    bool late_from_here_ = false;
    bool starts_here(const SlavePt &sp) const { return late_from_here_ && !sp.fric_committed.in_contact; }
    bool follows_way_ = false; // friction follows the slip and the pressure through the increment (FrictionWay)
    bool late_holds_ = false; // for now such a point does not slide, whatever its friction can carry
    ActivePts active_pts_;

    // Persistent scratch & float32 tangent cache (zero per-iteration heap allocations)
    mutable bool f32_cache_valid_ = false;
    bool smoother_kept_ = false;     // keep_smoother: new contact states leave the float32 tangent alone
    mutable std::vector<ActivePtF32> active_f32_;
    mutable std::vector<ActiveFricF32> active_fric_f32_;
    mutable std::vector<ContactTls> tls_;
    mutable std::vector<float> u_c_f32_;
    mutable std::vector<double> u_c_f64_;
    std::vector<double> f_nrm_scratch_;
    std::vector<double> f_w_scratch_;
    bool planes_on_ = false, planes_valid_ = false;
    std::vector<PlanePt> planes_, plane_slot_; // slot: one per slave point, written by the threads without a lock
    std::vector<PlaneState> plane_state_;

    // Monotonic set of (pair_idx, slave_entity_idx, master_face_idx) & tracked coarse-grid pairs
    SeenPairs seen_;
    uint64_t coarse_pattern_version_ = 0;
    mutable bool coarse_seeded_ = false;
    mutable std::vector<int> cnode_cq_;          // 2 * contact_nodes_.size(): (cq1, cq2) per contact node
    mutable std::vector<uint64_t> seeded_cq_pairs_; // sorted deduplicated packed (lo < hi) coarse q-node pairs
};

} // namespace fs
