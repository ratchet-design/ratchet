// Matrix-free C3D10 Total Lagrangian NLGEOM solid mechanics (St. Venant-Kirchhoff *ELASTIC and
// compressible Neo-Hookean *HYPERELASTIC), AVX2 4-wide FP64 & 8-wide FP32 batched kernels,
// 3x3 node-block diagonal, direct BSR3 coarse tangent assembly, follower *DLOAD P1..P4 + GRAV,
// per-Gauss-point state storage, and Cauchy nodal stress extrapolation.
#pragma once
#include "nonlinear.hpp"
#include "nl_surface.hpp"
#include "free_edges.hpp"
#include <array>
#include <memory>
#include <type_traits>
#include <vector>

namespace fs {

// Per-Gauss-point state (4 * n_elems total), for NLGEOM and J2 plasticity.
// Records of the Gauss points, hundreds of bytes each. resize() leaves them as they are, for the threads to fill.
template <class T> struct RecordAlloc : NoInitAlloc<T> {
    static_assert(std::is_trivially_copyable<T>::value && std::is_trivially_destructible<T>::value, "plain records only");
    template <class U> struct rebind { using other = RecordAlloc<U>; };
    using NoInitAlloc<T>::NoInitAlloc;
    using NoInitAlloc<T>::construct;
    template <class U> void construct(U *) noexcept {}
};
template <class T> using RecordVec = std::vector<T, RecordAlloc<T>>;

struct GpState {
    double F[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}; // deformation gradient F_{iK}
    double S[6] = {0, 0, 0, 0, 0, 0};          // 2nd Piola-Kirchhoff stress (xx, yy, zz, xy, yz, zx)
    double J = 1.0;                            // det(F)
    // J2 plasticity internal variables (committed/rolled back with state)
    double eps_p[6] = {0, 0, 0, 0, 0, 0};      // small-strain plastic strain tensor (xx, yy, zz, xy, yz, zx)
    double Cp_inv[6] = {1, 1, 1, 0, 0, 0};     // finite-strain Simo-1988 C_p^{-1} (xx, yy, zz, xy, yz, zx)
    double eq_p = 0.0;                         // accumulated equivalent plastic strain
};

// Per-Gauss-point cached Neo-Hookean tangent scalars (avoids redundant pow() & 3x3 inversions)
struct NhGpCache {
    double Ci[6] = {1, 1, 1, 0, 0, 0};
    double c_iso = 0.0, k1 = 1.0, k2 = 0.0, k3 = 0.0;
};

// Per-Gauss-point cached J2 plasticity consistent-tangent scalars (avoids pow()/inv3/table lookup in Krylov)
struct PlasticGpCache {
    bool active = false;
    // Small-strain J2 tangent
    double lam_eff = 0.0, mu_eff = 0.0, cn = 0.0;
    double n[6] = {0, 0, 0, 0, 0, 0};
    // Finite-strain Simo (1988) CMAME 66 tangent
    double F_inv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double bbar_tr[6] = {1, 1, 1, 0, 0, 0};
    double tau[6] = {0, 0, 0, 0, 0, 0};
    double I_bbar = 3.0;
    double dg = 0.0, mu_bar = 0.0, beta = 0.0;
    double denom_inv = 0.0;
    double J_sy = 0.0;
    // Eigenstrain under NLGEOM: the return mapping runs on the mechanical F_m = F A (A = Fth^-1); tau above is the
    // mechanical Kirchhoff stress, J_e = det(F_m), j_eig = 1 / det(A).
    double J_e = 1.0;
    double j_eig = 1.0;
    // Strain-free birth under NLGEOM (born): F_m is a factor of C_m = A^T C A - D0, not F A. Then N = A F_m^-1 and
    // Q = F N replace F^-1 and I in the tangent (S = j_eig N tau N^T); only the scalar per-point path handles it.
    bool born = false;
    double N[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double Q[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
};

// The path-dependent part of a Gauss point: the plastic strain eps_p of a small-strain step, C_p^-1 - I of a finite-strain
// one (without the I, single precision keeps the strains to 1e-9). Stress and tangent follow from it and the displacements.
struct GpHist {
    float t[6];
    float eq_p;
};

// The four Gauss points of an element
struct ElemGp {
    GpState st[4];
    PlasticGpCache pc[4];
};

// Exact NLGEOM tangent of an eigenstrained St. Venant-Kirchhoff Gauss point, S = jt Fi Se(Fe) Fi with Fe = F Fi,
// Fi = (I + e0)^-1 (symmetric) and jt = det(I + e0): dP = jt dPe(dF Fi) Fi, dPe the SVK tangent at (Fe, Se), Se the
// birth-offset stress S_svk(Fe) - s0. Inactive (plain SVK tangent) when the point has no eigenstrain and no offset.
struct EigSvkGpCache {
    double Fi[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double Fe[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double Se[6] = {0, 0, 0, 0, 0, 0};
    double jt = 1.0;
    bool active = false;
};

class AnisoContributor;
class DynamicsContributor;
class LawContributor;

class NlSolidProblem : public NonlinearProblem {
public:
    explicit NlSolidProblem(const Model &m);
    ~NlSolidProblem() override;

    // Attach optional external/surface force contributors (contact pairs, springs, ties)
    void add_contributor(std::unique_ptr<ForceContributor> c);
    PressureUnknowns *pressures() override { return pressures_.get(); }
    ContactPart *contact_part() override;
    double untimely_friction(bool since_touch) const override;
    void friction_starts_here(bool on) override;
    bool friction_holds(bool on) override;
    bool friction_lands() const override;
    double friction_along() const override;
    double friction_turn() const override;
    void friction_paths(std::vector<FrictionPath> &out) const override;
    double plastic_error() const override { return plastic_error_; }
    double trial_plastic_error() const override;
    double yield_error() const override { return yield_error_; }
    bool follows_strain() const override { return path_start() != nullptr; }
    void start_loading() override;
    void gather_forces(Vec &f_nodes, Vec &f) const override;
    bool contact_motion(const double *dq, std::vector<float> &u) const override;
    void contact_product(const std::vector<float> &u, std::vector<float> &f) const override;
    void apply_linear_part(const Vec &dq, Vec &y, Vec &u_nodes) const override;
    void restore_tangent() override;
    void linear_nodes(const Vec &dq, Vec &u_nodes) const override;
    void drop_operator_vectors() override;

    // NonlinearProblem interface
    int nq() const override { return m_.nq(); }
    const Model &model() const override { return m_; }
    void begin_step(int step_idx) override;
    void end_step(int step_idx) override;
    void set_step_end_q(int step_idx, const Vec &q) override;
    void release_solve() override;
    void release_coarse() override;
    void step_time_breakpoints(int step_idx, std::vector<double> &ts) const override;
    bool is_linear_step(int step_idx) const override;
    bool is_perturbation_step(int step_idx) const override;
    bool dynamic_shapes(const Vec &q0, std::vector<std::pair<int, Vec>> &loads, std::vector<std::pair<int, Vec>> &supports) override;
    void dynamic_apply(int part, const Vec &x, Vec &y) const override;
    int dynamic_damping(double &alpha) const override;
    bool dynamic_mass_diag(Vec &d) const override;
    void set_dynamic_state(const Vec &q, const Vec &v, const Vec &a, const Vec &ties, double load_factor, Vec &f_int) override;
    bool dynamic_mass(int q, const double *const *x, double *const *y) const override;
    void stiffen_ties(double gain) override { tie_gain_ = gain; }
    bool dynamic_ties() const override;
    double tie_gain_ = 0.0;
    bool is_dynamic_step(int step_idx) const override;
    void begin_increment(double dt, bool start, bool whole) override;
    void eval_perturbation_rhs(Vec &f_ext_pert, Vec &du_bc_pert) const override;
    bool is_path_dependent() const override;
    double force_ref_norm() const override;
    bool augment_constraints(const Vec &q_total, double tol) override;
    bool renew_contact_pairing(const Vec &q_total) override;
    int contact_kept_at_rim() const override;
    ContactPassed contact_passed(const Vec &q_total) override;
    bool hold_contact_pairing(const Vec &q_total) override;
    void contact_touching(std::vector<int> &n) const override;
    void friction_pairs(std::vector<char> &p) const override;
    bool friction_touches() override { bool any = false; for (const auto &c : contributors_) any = c->friction_touches() || any; return any; }
    ContactSums contact_sums() const override;
    void save_pairing(std::vector<PairingSave> &p) const override;
    void load_pairing(const std::vector<PairingSave> &p) override;
    void reset_warm_contact_pairing() override;
    // Equivalent plastic strain of the Gauss points at the last commit: how many yielded, the largest, the root of the sum of squares
    void plastic_sums(int &yielded, double &most, double &l2) const override;
    bool coarse_pattern_changed() const override;
    uint64_t active_mask_version() const override { return active_ver_; }
    bool is_zero_load_birth_step() const override { return step_zero_load_birth_; }
    bool on_increment_cutback() override;
    bool cutback_has_fallback() const override
    {
        return !rel_ramp_on_ && !rel_committed_ && rel_step_ == cur_step_ && rel_q_.size() == (size_t)m_.nq();
    }
    bool is_elastic_eigenstrain() const override {
        return has_eig_ && !m_.has_plastic && !m_.has_hyperelastic && !m_.has_contact && !m_.has_law;
    }
    void apply_dirichlet(double load_factor, Vec &q_total) const override;
    const std::vector<char> &step_fixed() const override; // with the dofs that eliminated ties set
    const std::vector<char> &supports() const override { return bc_fixed(); }
    // Eliminate *TIE exactly instead of by a penalty, where the model allows it. Call before the first begin_step.
    bool eliminate_ties();
    void complete_increment(const Vec &q, Vec &dq) const override;
    void turn_increment(const Vec &q, const std::vector<char> &fixed, Vec &dq) const override;
    void coarse_tie_restrict(Vec &rc) const override { if (tie_on_) tie_.coarse_restrict(rc.data()); }
    void coarse_tie_prolong(Vec &ec) const override { if (tie_on_) tie_.coarse_expand(ec.data()); }
    bool tied_nodes(TiedNodes &t) const override { if (tie_on_) tie_.nodes(t); return tie_on_; }
    uint64_t tied_version() const override { return tie_on_ ? tie_ver_ : 0; }
    bool coarse_tied_nodes(TiedNodes &t) const override { if (tie_on_) tie_.coarse_nodes(t); return tie_on_; }
    double lift_energy() const override { return lift_energy_; }
    double dirichlet_gap(double load_factor, const Vec &q_total, Vec &du_bc) const override;
    void apply_tangent_unmasked(const Vec &dq_full, Vec &y_free) const override;
    bool eval_residual(const Vec &q_total, double load_factor, Vec &f_int, Vec &f_ext) override;
    const LinOp &update_tangent(const Vec &q_total, double load_factor) override;
    void enable_mixed_tangent(bool on) override;
    bool mixed_tangent() const override { return mip_allowed(); }
    void set_tangent_ref(const Vec &q_committed) override;
    const Vec &fine_diag() const override { return diag_q_; }
    const Vec *fine_diag3() const override { return diag3_q_.empty() ? nullptr : &diag3_q_; }
    const Vec *tangent_nodes() const override { return cur_nlgeom_ && !cur_perturbation_ ? &u_cur_nodes_ : nullptr; }
    double mean_diag() const override { return mean_diag_; }
    bool tangent_is_symmetric() const override;
    void symmetric_loads(bool on) override { sym_loads_ = on; }
    double load_skew(const Vec &dq) const override;
    bool has_extra_tangent() const override { return !face_tan_cache_.empty(); }
    // *DLOAD, GRAV and CENTRIF of the steps before the current one, as they stand at its start
    const std::vector<Model::GravLoad> &base_body_loads() const { return prev_grav_loads_; }
    bool elem_curved(int e) const { return elem_is_curv_[(size_t)e] != 0; } // its Gauss points have different gradients
    bool elem_on(int e) const { return elem_on_.empty() || elem_on_[(size_t)e] != 0; } // not removed by *MODEL CHANGE
    bool supports_f32_tangent() const override;
    bool apply_tangent_f32(const float *x, float *y) const override;
    bool apply_tangent_f32_outer(const Vec &x, Vec &y) const override;
    void add_extra_tangent(const Vec &dq, Vec &y) const override;
    bool apply_pre1_f32(const double *r, const float *dinv3_f32, float w1, float *z32, float *res32) const override;
    bool apply_post1_f32(const double *r, const float *dinv3_f32, float w1, const Coarse &co, const Vec &ec,
                         float *z32, double *z_out) const override;
    Csr assemble_coarse_tangent(const Coarse &co, bool spd_fallback = false) const override;
    bool assemble_coarse_bsr_tangent(const Coarse &co, bool spd_fallback, Bsr3 &out) const override;
    bool fine_tangent_ready() const override;
    bool assemble_fine_tangent(FineMatrix &A, bool values) const override;
    bool packed_tangent(PackedTangent &t) const override;
    bool packed_elements(PackedTangent &t) const override;
    void use_device(NlElemDevice *d) override;
    void drop_fine_pattern() const override;
    bool pattern_holds() const; // the pattern has a place for the couplings of now
    template <class V> void fine_values(V *val, bool exact) const; // its values, in the order of f_bcol_
    template <class Add> void fine_couplings(const Add &add_blk, bool exact = false) const; // those that no two nodes of an element give
    bool fine_rows(SpChol<float>::Rows &rows) const;   // the same values node by node. false: not for these elements
    void commit_state() override;
    void rollback_state() override;
    // The displacement of every node for the dofs q of the whole deformation: rigid bodies turn by finite rotations.
    void expand_total(const Vec &q, Vec &u) const;
    // The same for the q of the current step, which in a perturbation step is a small motion about the base state.
    void expand_step(const Vec &q, Vec &u) const { if (cur_perturbation_) m_.expand(q, u); else expand_total(q, u); }
    void compute_nodal_stress(const Vec &q_total, Vec &S_nodes) const override { compute_nodal_stress(q_total, S_nodes, nullptr); }
    // What the Gauss points of a model with *PLASTIC hold. An extrapolated stress goes past the yield curve and an extrapolated
    // plastic strain past what the material has; so an element that yields gives its corners the values of their own Gauss point.
    struct Points {
        struct Peak { double v = 0.0; int e = -1, g = 0; };
        std::vector<Peak> vm, pe; // of each of Model::bodies: the largest von Mises stress and equivalent plastic strain
        bool nodes = false;       // also the two fields:
        Vec stress;               // 6 per node: the mean of its elements, those that yield by the rule above
        Vec strain;               // 1 per node: the largest of the Gauss points next to it, so its peak is that of the body
    };
    void compute_nodal_stress(const Vec &q_total, Vec &S_nodes, Points *pts) const;
    double eq_plastic(int e, int g) const; // equivalent plastic strain at a Gauss point
    void compute_nodal_strain(const Vec &q_total, Vec &E_nodes) const; // 6 per node, as nodal_strain in nl_elem.hpp
    void compute_nodal_plastic_strain(Vec &e_nodes) const;             // equivalent plastic strain, 1 per node
    // Results output, in the converged state right after end_step (NlSolveOpts::on_step_end): the force of the
    // elements, springs and contacts at every node (CalculiX's RF), and the values of the contact pairs.
    // Within a *DYNAMIC step the reactions hold the inertia and damping forces too (load_factor: set_result_time).
    void nodal_forces(const Vec &q_total, Vec &F_nodes);
    // The share of the step at which nodal_forces and compute_nodal_stress stand; begin_step puts it back to 1, its end.
    void set_result_time(double load_factor) { post_lambda_ = load_factor; }
    const Vec *velocity() const; // 3 per node at the last committed time, null in a model without *DYNAMIC
    void contact_values(const Vec &q_total, std::vector<ContactValues> &out);
    void heat_links(const Vec *q_total, std::vector<HeatLink> &out); // null: the undeformed parts

    // Direct accessors for unit testing & verification
    const RecordVec<GpState> &committed_state() const { return lean_ ? lean_view(true) : state_committed_; }
    const RecordVec<GpState> &trial_state() const { return lean_ ? lean_view(false) : state_trial_; }
    bool compact_state() const { return compact_state_; }
    size_t n_stress_snapshots() const { return step_gp_cauchy_.size(); }
    // false: end_step keeps no per-step Gauss-point stress snapshot. Only for a caller that takes each step's nodal
    // stress right after end_step (NlSolveOpts::on_step_end), when state_committed_ still holds that step.
    void set_keep_stress_snapshots(bool on) { keep_stress_snapshots_ = on; if (!on) std::vector<Vec>().swap(step_gp_cauchy_); }
    // True when the last update_tangent could reuse the FP32 tangent state the last eval_residual packed.
    bool last_tangent_reused_residual() const { return last_tan_reuse_; }
    // Birth stress offset (24 doubles) element e used in step step_idx (ADD=STRAIN FREE), or null when it had none.
    const double *sf_offset_for_step(int e, int step_idx) const;
    // One-solve AM build (am_onesolve.cpp). am_birth_offset: the strain-free birth offset (24 doubles) of elastic element e
    // at the nodal displacements u (3 per node) with the eigenstrain e0b at birth, as capture_birth_offsets takes it.
    // am_set_births: the offsets of all elements at once, s0 (24 per element; null keeps the stored values) with the step of
    // each birth (-1: none). It freezes them: later strain-free additions keep these offsets, also in a begin_step replay.
    void am_birth_offset(int e, const double *u, const double e0b[6], bool nlgeom, double s0[24]) const;
    // NLGEOM internal force of element e (3 per node, its 10 nodes) at u with eigenstrain e0 and birth offset s0 (24 or null)
    void am_elem_force(int e, const double *u, const double e0[6], const double *s0, double fe[30]) const;
    void am_set_births(const Vec *s0, const std::vector<int> &birth_step);
    bool has_strain_free_births() const { return has_sf_; }

    // Inherent (non-thermal) eigenstrain of solver element e (xx yy zz xy yz zx, tensor shear), active from the current
    // step on; call after begin_step. ramp=true ramps it from the step-start value over the step, ramp=false applies it in
    // full from the start of the step. Model::StepData::elem_eigen does the same from the model. Requires
    // Model::has_eigenstrain (the per-Gauss-point state path that eigenstrain needs is only built then).
    void set_elem_eigenstrain(int e, const double e6[6], bool ramp);
    // Total eigenstrain (inherent + thermal) of Gauss point g of element e at step fraction lambda in [0, 1].
    void eigenstrain_at(int e, int g, double lambda, double e6[6]) const;
    // Temperature of Gauss point gid = 4 e + g at step fraction lambda; 0 in a model without temperatures.
    double temperature_at(size_t gid, double lambda) const
    {
        return Tgp_end_.empty() ? 0.0 : Tgp_start_[gid] + lambda * (Tgp_end_[gid] - Tgp_start_[gid]);
    }
    // The step finds modes or buckling factors about a base without NLGEOM: F = I + grad u, but the stress of the small strain
    bool small_strain_base() const { return cur_pert_lin_buckle_; }
    bool pressure_edge_unclear() const { return face_edges_.unclear; } // the pressures of the preload do not turn then
    // Stress at the four Gauss points of element e from the nodal displacements u of a *BUCKLE step's load, linear in them:
    // with the eigenstrain of the step, or, with ub, the change about the base displacements ub (second Piola-Kirchhoff).
    // Rubber and yielded metal take their stiffness at ub, in the state of the step. start_load_stress: before the first element
    void start_load_stress(const double *ub, const double *u) const;
    void load_stress(int e, const double *ub, const double *u, double gp[24]) const;
    bool from_start() const { return from_start_; } // the step finds modes or buckling factors of the undeformed part
    // Adds s x the mass matrix to the tangent of the *FREQUENCY step, which makes it positive definite for a free part
    void add_mass(double s, bool in_step = false);

private:
    struct TangentOp : LinOp {
        const NlSolidProblem &owner;
        explicit TangentOp(const NlSolidProblem &o) : owner(o) {}
        int size() const override { return owner.nq(); }
        void apply(const Vec &x, Vec &y) const override { owner.apply_tangent_q(x, y); }
    };

    // Per-thread packed SIMD batches (4-wide FP64 + 8-wide FP32) for one element subgroup (in/bd x svk/nh/pl x aff/curv)
    struct SimdGroup {
        bool is_nh = false;
        bool is_pl = false;
        bool is_curv = false;
        bool is_bd = false;
        int n_el = 0;
        std::vector<int> elems;       // solver element indices in this subgroup
        // 4-wide FP64 packed data (nb4 = (n_el + 3) / 4)
        int nb4 = 0;
        NoInitVec<double> st4;        // [nb4 * 4 * (is_nh ? 17 : 15) * 4] (updated each Newton step)
        // 8-wide FP32 packed data (nb8 = (n_el + 7) / 8)
        int nb8 = 0;
        NoInitVec<int> conn8;         // [nb8 * 80] (node_idx * 4, padded 4-float/node for AVX2 gather/scatter)
        NoInitVec<float> ji8;         // [nb8 * (curv ? 36 : 9) * 8] (SVK only)
        NoInitVec<float> wl8, wm8;    // [nb8 * (curv ? 4 : 1) * 8] (SVK only)
        NoInitVec<float> st8;         // [nb8 * 4 * (is_nh ? 17 : 15) * 8] (exact 4-GP outer A); SVK: only with svk_state_
        // Straight elements with isotropic plasticity in a step with small deflection: 54 vectors per block in st8 and none in
        // st8_sm. The inverse Jacobian (9), then 9 for the smoother and 9 for each point: weight x (lam, mu, c), n.
        // pl_on[nb8]: some point of the block yields; without it the first 9 + 2 say everything.
        bool pl_small = false;
        std::vector<unsigned char> pl_on;
        size_t law_at = 0;            // groups of the law: LawContributor holds their blocks in place of st8, from this one on
        const LawContributor *law = nullptr;
        NoInitVec<float> st8_sm;      // [nb8 * (is_nh ? 17 : 9) * 8] (1-GP element-averaged smoother)
        // Some element is anisotropic (AnisoContributor): the stiffness of every element of the group, 21 vectors for a
        // whole block (ani_step 0) or for each of its Gauss points (ani_step 21), and the weights without a stiffness.
        bool is_ani = false;
        NoInitVec<float> ani8, wd8;   // wd8: [nb8 * (curv ? 4 : 1) * 8]
        std::vector<int> ani_at, ani_step; // [nb8]: first vector of the block in ani8; 0 or 21
    };

    struct Block4; // four elements of a group (block b of nb4) side by side in double precision
    void load_block4(const SimdGroup &gr, int b, Block4 &k) const;
    void set_plastic_form(SimdGroup &gr) const; // arrays of a plastic group for the deflection of this step

    // Precomputed per-face follower pressure tangent: ye_a = sum_b (v[6*a+b] x du_b)
    struct FaceTanEntry {
        int nd[6];
        float v[36][3];
    };

    struct ThreadSlice {
        int lo = 0, hi = 0;
        SimdGroup groups[12]; // (bd in 0..1) * 6 + (mk in 0..2: 0=svk, 1=nh, 2=pl) * 2 + (curv in 0..1)
        SimdGroup law[2];     // inside, boundary: what LawContributor adds to its elements (elems: its own indices)
    };

    // Per-thread pre-packed affine all-free coarse element batches for 8-wide AVX2 FP32 BSR3 assembly
    struct CoarseSvkGroup {
        int n_el = 0, nb8 = 0;
        std::vector<int> elems;
        NoInitVec<float> ji8;       // [nb8 * 9 * 8]
        NoInitVec<float> wl8, wm8;  // [nb8 * 8] (w_tot * lam, w_tot * mu)
        NoInitVec<int> e2b;         // [n_el * 16]
        NoInitVec<uint8_t> rmask;   // [n_el] bit a set iff eb[4*a] in [b_lo, b_hi)
    };
    struct CoarseNhGroup {
        int n_el = 0, nb8 = 0;
        std::vector<int> elems;
        NoInitVec<int> e2b;         // [n_el * 16]
        NoInitVec<uint8_t> rmask;   // [n_el]
    };

    void build_simd_layout();
    void ensure_simd_layout() const;
    void pack_aniso(); // stiffness of the groups with anisotropic elements
    void recompute_compact_state_from_u(const double *u_nodes, double lambda, bool use_committed_eig = false);
    bool eig_tan_elem_state(int e, const double *up, GpState st[4]) const;
    void committed_eigenstrain(size_t gid, const Model::MatProps &mp, double e0[6]) const;
    // Tangent view of state_trial_ (non-compact NLGEOM eigenstrain): F scaled by nc_tan_fs_ into tmp, else the
    // stored state itself. state_trial_ is never changed.
    const GpState *tan_gp(size_t id, GpState &tmp) const
    {
        const GpState *st = &state_trial_[id];
        if (nc_tan_fs_.empty() || nc_tan_fs_[id] == 1.0) return st;
        tmp = *st;
        const double c = nc_tan_fs_[id];
        for (int k = 0; k < 9; k++) tmp.F[k] *= c;
        return &tmp;
    }
    // All four points of an element, with their plasticity tangent (null without plasticity). Lean models evaluate them
    // into loc; there loc.st is always filled.
    const GpState *elem_gp(int e, ElemGp &loc, const PlasticGpCache **pc = nullptr) const
    {
        if (lean_) {
            lean_elem(e, u_state_.data(), hist_.data(), loc);
            if (pc) *pc = loc.pc;
            return loc.st;
        }
        if (pc) *pc = plastic_cache_.empty() ? nullptr : &plastic_cache_[4 * (size_t)e];
        return tan_gp4(e, loc.st);
    }
    bool lean_elem(int e, const double *up, const GpHist *hist, ElemGp &o, NhGpCache *nh = nullptr) const;
    const RecordVec<GpState> &lean_view(bool committed) const;
    void set_history_form(bool nlgeom);
    void forget_yielding();
    const GpState *tan_gp4(int e, GpState tmp[4]) const
    {
        const size_t id0 = 4 * (size_t)e;
        if (nc_tan_fs_.empty() || (nc_tan_fs_[id0] == 1.0 && nc_tan_fs_[id0 + 1] == 1.0 &&
                                   nc_tan_fs_[id0 + 2] == 1.0 && nc_tan_fs_[id0 + 3] == 1.0))
            return &state_trial_[id0];
        for (int g = 0; g < 4; g++) {
            const GpState *p = tan_gp(id0 + g, tmp[g]);
            if (p != &tmp[g]) tmp[g] = *p;
        }
        return tmp;
    }
    bool compact_first_tan_same_q(const double *up) const;
    void save_eig_prev_end()
    {
        if (compact_state_ && !eig_prev_end_valid_) { eig_prev_end_ = eig_start_; eig_prev_end_valid_ = true; }
    }
    void pack_tangent_state_f32(bool compute_diag3 = false);
    void ensure_tangent_state_f64() const;
    void apply_tangent_nodes_f64(const double *dup, double *yp) const;
    void apply_tangent_q(const Vec &dq, Vec &y) const;
    void init_coarse_pattern(const Coarse &co) const;
    void init_fine_pattern() const;
    // 30 x 30 by rows, contributors included: of one element, and of the up to eight of a batch (ke[lane])
    void elem_tangent(int e, double *ke) const;
    void bulk_tangent(int e, double *ke) const; // the same without the contributors
    // The 12 x 12 coarse block of element e at the last tangent state. fast_1gp: one averaged point (straight elements).
    void coarse_ke12(int e, const std::vector<char> &sfix, bool include_geo, bool spd_fallback, bool fast_1gp, double kc[144]) const;
    void finish_diag3(double load_factor, bool added = false);
    auto prescribed(double load_factor) const;
    template <class Fn> void run_par(Fn &&fn) const;
    size_t avg_size(bool nh) const; // of elem_avg_nh_ or elem_avg_svk_
    void set_nlgeom(bool on);
    bool law_only(int e) const; // the kernels leave element e to law_
public:
    bool has_element_tangent() const override { return true; }
    void element_tangent(int e, double *ke) const override
    {
        if (elem_on(e)) elem_tangent(e, ke);
        else std::fill(ke, ke + 900, 0.0);
    }
private:
    void elem_tangent8(const SimdGroup &gr, int b, double ke[8][900]) const;
    void build_coarse_groups(const std::vector<char> &sfix) const;
    void ensure_coarse_csr() const;
    void rebuild_face_tan_cache();
    void apply_face_tan_cached(const double *dup, const char *pf, double *yp) const
    {
        apply_face_tan(face_tan_cache_, dup, pf, yp);
        if (!face_edges_.edge.empty()) face_edges_.add(dup, yp, -1.0, pf);
    }
    void apply_face_tan(const std::vector<FaceTanEntry> &list, const double *dup, const char *pf, double *yp) const;
    static void split_face_tan(std::vector<FaceTanEntry> &list, std::vector<FaceTanEntry> *skew);
    bool rest_is_symmetric() const;           // the tangent without the stiffness of the pressure
    bool sym_loads_apply() const;             // the symmetric part of that stiffness is in use
    void eval_face_loads_force(const Vec &u_nodes, const std::vector<Model::FaceLoad> &loads, double scale, bool follower, Vec &f_ext_nodes,
                               bool use_amp = false, double t_step = 0.0, double t0 = 0.0) const;
    void eval_grav_loads_force(const std::vector<Model::GravLoad> &loads, double scale, Vec &f_ext_nodes) const;
    void gp_eigenstrain(size_t gid, double lambda, const Model::MatProps &mp, double e0[6]) const;
    void interp_gp_temp(const Vec &T_nodes, Vec &Tgp) const;

    const Model &m_;
    double dN4_[120];
    float dN4_f32_[120];
    double N4_[40];
    double tri7_N_[7][6], tri7_dNx_[7][6], tri7_dNe_[7][6], tri7_w_[7];

    // Node-range partitioning + SIMD batches
    int nt_ = 1;
    bool use_spin_ = false;
    bool compact_state_ = false;
    std::vector<int> nlo_;
    std::vector<std::vector<int>> el_in_, el_bd_;
    std::vector<int> elem_owner_;
    std::vector<char> elem_is_curv_;           // computed once in the constructor
    std::vector<ThreadSlice> slices_;          // only valid after ensure_simd_layout()
    mutable bool simd_layout_dirty_ = true;
    uint64_t simd_layout_ver_ = 0; // counted up with every layout built
    mutable bool law_scalar_ = false;          // the last FP64 pass left the law to law_ itself
    mutable bool law_state_dirty_ = false;     // the law groups of slices_ do not hold the last tangent of law_
    mutable bool law_mean_dirty_ = false;      // nor their means over an element, which only the smoother reads

    // *MODEL CHANGE, TYPE=ELEMENT. el_in_/el_bd_ (and so the SIMD groups) list only the active elements; the
    // *_all_ lists keep the full partition. A removed element is in no loop, so its state stays frozen.
    std::vector<std::vector<int>> el_in_all_, el_bd_all_;
    std::vector<char> elem_on_;               // per element: 1 active (empty = all active)
    uint64_t active_ver_ = 0;                 // bumped whenever elem_on_ changes
    mutable uint64_t coarse_active_ver_ = 0;  // active_ver_ the coarse pattern was built for
    bool step_zero_load_birth_ = false;       // this step only births strain-free elements, loads and BCs unchanged
    bool detect_zero_load_birth(int step_idx) const;
    bool loads_repeat() const;
    int hook_step_done_ = -1;                 // last step whose on_elements_added() calls ran
    const std::vector<char> *step_hold() const;
    void apply_element_mask(int step_idx);
    void on_elements_added(const std::vector<int> &elems); // strain-free ones

    double plastic_error_ = 0.0; // plastic_error()
    // Forces and tangent on the graphics card. The host packs the tangent of the card anew when something here reads it.
    NlElemDevice *dev_ = nullptr;
    bool dev_tan_ = false, dev_tan_load_ = false; // the card has the last tangent; its tan_load_
    mutable bool host_tan_old_ = false;           // the state here is older
    mutable bool dev_no_tan_ = false;             // the card cannot use a tangent of its own: there is more to it than elements and contact
    mutable NoInitVec<float> x32_;                // a product's vector for it
    uint64_t hist_ver_ = 1;                       // of hist_
    mutable uint64_t c_grp_ver_ = 0;              // of the lists of build_coarse_groups
    bool device_elems(NlElems &e) const;
    bool device_residual(const double *u); // both only begin
    Vec lost_f_; // [3 per node] the contributors' forces of an eval_residual() whose element forces the card has lost
    bool device_tangent(double load_factor);
    void ensure_host_tangent() const { if (host_tan_old_) const_cast<NlSolidProblem *>(this)->pack_device_tangent(); }
    void pack_device_tangent();
    double yield_error_ = 0.0;   // yield_error()
    // Lean plasticity (no eigenstrain, no *MODEL CHANGE): a Gauss point stores its committed history only. The state of
    // the last residual is that history with u_state_, the committed one that history with u_base_.
    bool lean_ = false;
    RecordVec<GpHist> hist_;
    // The card has made the history of the last commit and it is on its way to hist_new_; hist_ is still that before, and with
    // u_base_ it gives the same. Whoever reads hist_ on the host calls own_history() first.
    RecordVec<GpHist> hist_new_;
    bool hist_coming_ = false;
    bool own_history() const;       // false: the card has failed, what it has made of that history does not count
    bool take_history();
    void commit_history(const Vec &u, std::vector<std::array<double, 3>> &sums);
    bool tan_load_ = false;         // points on their yield surface have the tangent of loading
    bool hist_nl_ = false;          // GpHist::t is C_p^-1 - I
    bool hist_used_ = false;        // something was committed
    std::vector<std::array<float, 6>> hist_alt_;  // tensors of the other formulation, once the steps have used both
    Vec u_state_, u_base_;
    Vec u_before_;                  // u_base_ of the commit before, while the card has the history (hist_coming_)
    bool state_new_ = false;        // a residual since the last commit or rollback
    // Loads that repeat, and contact: each small-strain return follows the strain through the increment (j2_return_path). One
    // return per increment is off by a share that adds up from cycle to cycle, and with every turn that contact gives the stress.
    bool follow_ = false;
    const double *path_start() const { return follow_ && !cur_nlgeom_ && !cur_perturbation_ ? u_base_.data() : nullptr; }
    mutable RecordVec<GpState> view_[2];

    // Per-Gauss-point state (4 * n_elems when !compact_state_) or compact per-element FP32 averages
    RecordVec<GpState> state_committed_;
    RecordVec<GpState> state_trial_;
    // [4E] NLGEOM eigenstrain tangent F scale (eig_tan_f_scale) of each state_trial_ Gauss point, non-compact only:
    // the residual's eigenstrain, or the committed one after eig_first_tan_ swaps in state_committed_. Empty = 1.
    std::vector<double> nc_tan_fs_;
    std::vector<NhGpCache> nh_cache_;          // populated in eval_residual / update_tangent when !compact_state_ && m_.has_hyperelastic
    RecordVec<PlasticGpCache> plastic_cache_;// populated in eval_residual when m_.has_plastic
    RecordVec<PlasticGpCache> plastic_cache_committed_; // committed plasticity tangent cache (for *STEP, PERTURBATION)
    std::vector<Vec> step_gp_cauchy_;          // per-step converged GP Cauchy stress snapshot (24 * E doubles) when m_.has_plastic
    bool keep_stress_snapshots_ = true;
    bool nh_cache_valid_ = false;
    mutable bool st4_dirty_ = true;      // lazy FP64 SIMD packing (skipped on F32 outer Newton steps!)
    mutable bool st8_is_tangent_ = false; // gr.st8 holds the state of the current tangent, not of a later residual
    bool st8_from_res_ = false;          // true when gr.st8 / gr.st8_sm / elem_avg_* were packed directly by eval_residual
    bool res_nlgeom_ = false;
    const double *res_q_ptr_ = nullptr;
    int res_q_size_ = 0;
    double res_q_fp_[4] = {0.0, 0.0, 0.0, 0.0};
    double res_lambda_ = 0.0;            // load factor, active set, step of the state st8 was packed for
    uint64_t res_active_ver_ = 0;
    int res_step_ = -1;
    bool res_tan_committed_ = false;     // packed from the committed state (eig_first_tan_): never reused
    bool last_tan_reuse_ = false;
    double tan_lambda_ = 0.0;            // eigenstrain load factor of the tangent state (compact eigenstrain path)
    bool tan_use_committed_eig_ = false; // tangent state is the last committed one (eig_first_tan_, compact)
    NoInitVec<float> elem_avg_svk_;      // [15 * E]: F_bar[9], sum_g wS[6] (when compact_state_)
    NoInitVec<float> elem_avg_nh_;       // [17 * E]: avg J_cur[9], sum_g b_tilde[6], sum_g c1, sum_g m3 (when compact_state_)

    // Eigenstrain e0 (Model::has_eigenstrain): removed from the strain before the stress law (small strain: eps - e0;
    // NLGEOM: F = Fe (I + e0), S = det(I + e0) (I + e0)^-1 S(Fe) (I + e0)^-1). Per Gauss point,
    // e0(lambda) = inherent(lambda) + eth(T(lambda), T0), both ramped linearly over the step from their step-start values.
    bool has_eig_ = false;
    Vec eig_start_, eig_end_;          // [6 * E] inherent eigenstrain at step start / end (empty until one is set)
    Vec Tgp0_, Tgp_start_, Tgp_end_;   // [4 * E] Gauss-point temperature: initial / step start / step end (empty: none)
    mutable double eig_fref_ = 0.0;    // force scale of the eigenstrain load for the relative residual
    mutable bool eig_fref_dirty_ = true;
    bool eig_first_tan_ = false;       // the next update_tangent is the first one of an increment (see update_tangent)
    // Compact eigenstrain path: no per-Gauss-point state is kept, so the legacy first-tangent test (trial F == committed
    // F) runs on the displacements instead. u_last_res_ is the u of the last residual, u_commit_ that of the last commit.
    Vec u_last_res_, u_commit_;
    bool last_res_nlgeom_ = false;
    double last_res_lambda_ = 0.0;
    bool commit_valid_ = false;
    bool commit_nlgeom_ = false;
    double commit_lambda_ = 0.0;
    int commit_step_ = -1;
    std::vector<char> commit_elem_on_;  // elem_on_ at the last commit (empty: all active)
    std::vector<char> elem_ever_on_;    // per element: active at some commit
    Vec eig_prev_end_;                  // previous step's end inherent eigenstrain, when eig_start_ was overwritten
    bool eig_prev_end_valid_ = false;

    // Strain-free birth (*MODEL CHANGE, ADD=STRAIN FREE, ccx's default for ADD): an element added that way takes its
    // mechanical Green-Lagrange strain E0 at that moment as a pre-strain (ccx prestr), so its stress is C:(E - E0)
    // from then on, with E the strain of Fe above. Kept per Gauss point as the stress s0 = C:E0 until the element is
    // added strain-free again; ADD=WITH STRAIN keeps it, as in ccx. Runs on the eigenstrain path (has_eig_ is set).
    bool has_sf_ = false;              // some step adds elements strain-free
    Vec sf_s0_;                        // [24 * E] birth stress offset per Gauss point (xx yy zz xy yz zx)
    std::vector<char> sf_on_;          // per element: 1 once its offset is set
    std::vector<int> sf_pending_;      // added strain-free this step; taken at the step's first residual
    std::vector<int> sf_birth_step_;   // per element: step of its current strain-free birth (-1: none)
    struct SfArchive {
        int step_lo = 0, step_hi = 0, elem = -1; // offset of element elem for steps [step_lo, step_hi)
        std::array<double, 24> s0{};
    };
    std::vector<SfArchive> sf_s0_archive_;  // offsets of earlier lives of re-born elements
    bool sf_on(int e) const { return has_sf_ && sf_on_[(size_t)e] != 0; }
    bool sf_frozen_ = false;           // am_set_births: the offsets stay as given
    void capture_birth_offsets(double lambda);
    // *MODEL CHANGE, REMOVE: the internal force the removed elements exerted on the rest of the model at the step
    // start (q space). eval_residual adds -(1 - lambda) of it to f_ext, so the release ramps out over the step (as
    // Abaqus does) instead of acting in full on the first increment: a cutback then shrinks the load it has to carry.
    Vec rel_q_;
    int rel_step_ = -1;      // step rel_q_ belongs to (-1: none)
    int rel_step_done_ = -1; // last step whose release was captured (begin_step replays for output skip it)
    bool rel_ramp_on_ = false;   // ramp the release over the step (switched on by a cutback before any commit)
    bool rel_committed_ = false; // an increment of the removal step has converged with the instant release
    void capture_removal_release(const std::vector<char> &prev_on);
    // Plastic elements born strain-free (ccx keeps their plastic state; only the mechanical strain is offset):
    // small strain subtracts the birth mechanical strain sf_eps0_ (tensor shear) before the return mapping; NLGEOM
    // subtracts the birth Green strain as ccx does, C_m = Fth^-1 C Fth^-1 - D0 with D0 = (Fth^-1 C Fth^-1 - I) at
    // birth (xx yy zz xy yz zx), and runs the return mapping on a factor of C_m.
    Vec sf_eps0_;                      // [24 * E] (only when m_.has_plastic)
    Vec sf_D0_;                        // [24 * E] (only when m_.has_plastic)
    bool pl_born_ = false;             // some plastic element was born strain-free

    // Exact eigenstrain SVK NLGEOM tangent (see EigSvkGpCache); [4 * E] when has_eig_ and some material is SVK.
    std::vector<EigSvkGpCache> eig_svk_, eig_svk_committed_;
    void ensure_law_state(bool smoother = false) const;
    bool contributors_outside_kernels() const; // some contributor adds to the tangent what the groups do not hold
    // After apply_tangent_nodes_f64 or the FP32 kernels; aniso_done: those kernels held the anisotropic stiffness
    void add_contributor_tangent(const Vec &du, Vec &y, bool aniso_done = false) const;
    // The SIMD / FP32 tangent kernels carry the total (F, S) or the plain Simo spatial form: eigenstrained SVK points
    // and plastic points born strain-free under NLGEOM need the scalar per-Gauss-point tangent instead.
    bool exact_scalar_tangent() const { return cur_nlgeom_ && !compact_state_ && ((has_eig_ && !eig_svk_.empty()) || pl_born_); }

    // Finite rotation of the rigid bodies, in models with a large-deflection step (else empty). A node of body b with the
    // undeformed lever r0 has the lever R r0 and moves by u_ref + C r0. The dofs of the rotation node add up the rotation
    // vectors of the increments, so R takes the turn since the last committed state only.
    struct RigidPose {
        double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, C[9] = {0};
        double t[3] = {0, 0, 0}; // rotation dofs, in global directions
        double K[9] = {0};       // tangent of the moments of the nodal forces as the levers turn
        double M[3] = {0};       // half the moment that K leaves out: K v + M x v is the whole tangent
    };
    std::vector<int> rigid_rot_;                    // rotation q-node of each body
    std::vector<int> rigid_of_;                     // Model::slaves -> body
    std::vector<RigidPose> rigid_, rigid_trial_;    // committed, and that of the last residual
    // A moment from outside acts on a body. It keeps its direction in space, so its work depends on the path and the
    // tangent is not symmetric: half of the moment couples the turns about the other two axes.
    bool rigid_moment_ = false;
    void rigid_pose(const Vec &u, std::vector<RigidPose> &p) const;
    void expand_pose(const std::vector<RigidPose> &p, Vec &u) const;
    void set_levers(const std::vector<RigidPose> &p) const;
    void set_coarse_levers(const Coarse &co) const;
    void rigid_moment_tangent(const Vec &f_int, const Vec *f_ext);
    void add_slave_loads(double lw, double t_step, double t0, std::vector<RigidPose> *tangent, Vec &f_ext) const; // *CLOAD on nodes of rigid bodies
    void add_rigid_tangent(const Vec &dq, Vec &y) const;

    // Mixed integration points: Newton's method with the stress of each Gauss point as an unknown of its own, eliminated
    // there (Magisano, Leonetti, Garcea, "How to improve efficiency and robustness of the Newton method in geometrically
    // non-linear structural problem discretized via displacement-based finite elements", CMAME 313, 2017). The stress in
    // the stress stiffness is that of the linearized strain, S(u) - C : (dH' dH) / 2 with dH the change of the
    // displacement gradient since the last tangent; residual and stresses stay exact. A bending part then converges in
    // a few full steps, where the plain tangent sees the false membrane stress of every straight step of a turning part.
    // Mode 0: plain, 1: relative to the last tangent, 2 (start of an increment): the stress of the converged state u_com_.
    bool mip_on_ = false;
    int mip_first_ = 2;
    int mip_next_ = 0, mip_tan_mode_ = 0; // mode of the next tangent (and of the residuals before it), of the current one
    Vec mip_tan_ref_, u_com_;             // node displacements the current tangent refers to; the converged ones
    bool mip_elems_ = true;               // some element uses it
    bool mip() const { return mip_elems_ && mip_allowed(); }
    bool mip_allowed() const { return mip_on_ && compact_state_ && cur_nlgeom_ && !cur_perturbation_ && !has_eig_; }
    void mip_elem(int e, GpState st[4]) const;

    // Rigid bodies and other models whose nodes are not the unknowns one to one
    bool reduced() const { return !m_.slaves.empty() || m_.nq_nodes != m_.n_nodes; }
    // q holds the three dofs of every node, at most turned into its axes: q_of_nodes gives it back from the displacements
    bool own_dofs() const { return !reduced() && (!m_.has_transform || m_.pilot_eq.empty()); }
    void q_of_nodes(const Vec &u, Vec &q) const;
    bool reduced_f32_ = true;
    bool f64_state_ = false; // FS_NL_F64_STATE
    mutable Vec y_red_;
    std::vector<int> slave_elems_; // elements with a node on a rigid body
    bool apply_tangent_f32_reduced(const double *xd, const float *xf, double *yd, float *yf) const;
    void reduced_diag(double load_factor);

    // Active step configuration
    int cur_step_ = 0;
    int last_general_step_ = -1;
    bool cur_nlgeom_ = false;
    bool svk_state_ = false; // a step with nlgeom came: the SVK groups hold a tangent state (st8, st8_sm); without it F = I, S = 0
    bool base_nlgeom_ = false;
    bool from_start_ = false;
    bool cur_perturbation_ = false;
    bool cur_pert_lin_buckle_ = false;    // modes or buckling about a base without NLGEOM: its stress is the one of the small strain
    double cur_lambda_ = 1.0;
    Vec q_cur_;
    Vec u_cur_nodes_;
    Vec q_prev_step_end_;
    Vec q_step_end_;              // the solver's committed q at the end of the last general step (set_step_end_q)
    bool q_step_end_valid_ = false;
    const Vec *F_prev_ = nullptr; // the load at the end of the last general step: the model's own vector, or F_prev_step_ with amplitudes
    Vec F_prev_step_;
    std::vector<Model::StepData::SlaveLoad> prev_slave_loads_; // at the end of the last general step
    std::vector<Model::FaceLoad> prev_face_loads_;
    std::vector<Model::GravLoad> prev_grav_loads_;
    Vec grav_f_cur_, grav_f_prev_; // precomputed constant gravity nodal forces for cur/prev step
    std::vector<std::pair<int, Vec>> grav_f_cur_amp_; // precomputed amplitude-driven gravity nodal forces for cur step
    bool has_grav_cur_ = false, has_grav_prev_ = false;
    std::vector<FaceTanEntry> face_tan_cache_; // precomputed per-Newton follower tangent
    FreeEdges face_edges_;                     // of the preload of a buckling step, beside face_tan_cache_
    std::vector<FaceTanEntry> face_skew_;      // what symmetric_loads() took out of it
    bool sym_loads_ = false;
    bool has_prev_step_ = false;

    // Fine tangent diagonal & 3x3 block diagonal
    Vec diag_q_;
    Vec diag3_q_; // 6 doubles per q-node: (00, 11, 22, 01, 12, 02)
    double mean_diag_ = 1.0;
    TangentOp tangent_op_;

    // Composable force/tangent contributors
    std::vector<std::unique_ptr<ForceContributor>> contributors_;
    double post_lambda_ = 1.0;
    const std::vector<char> &bc_fixed() const; // the step's *BOUNDARY dofs alone
    template <class Get, class Add> void coarse_tie_galerkin(Get &&get, Add &&add) const;
    bool tie_want_ = false, tie_on_ = false;
    uint64_t tie_ver_ = 0;
    double tie_dt_ = 0.0;                     // the increment the stiffness of the ties was made for, < 0 the first one
    TieContributor *tie_c_ = nullptr;         // the one of contributors_ for *TIE
    mutable TieExact tie_;                    // its coarse part follows the coarse pattern
    mutable Vec tie_tmp_;
    mutable double lift_energy_ = -1.0;
    DynamicsContributor *dyn_ = nullptr;      // the one of contributors_ for *DYNAMIC steps
    std::unique_ptr<PressureUnknowns> pressures_; // those of law_
    LawContributor *law_ = nullptr;           // the one of contributors_ for the other materials with a MatProps::law
    const AnisoContributor *aniso_ = nullptr; // the one of contributors_ for orthotropic and temperature-dependent *ELASTIC

    // Block pattern of the fine tangent (assemble_fine_tangent); the blocks have the size 3 x 3
    mutable uint64_t f_pattern_ = 0;      // number of the pattern, 0: none yet
    mutable uint64_t f_active_ver_ = 0;   // active_ver_ and number of contributors it was built for
    mutable size_t f_contrib_ = 0;
    mutable bool f_too_big_ = false;      // more entries than an int counts
    mutable std::vector<int> f_bptr_;
    mutable NoInitVec<int> f_bcol_;
    mutable std::vector<int> f_nptr_, f_nel_; // active elements of a node of the pattern
    mutable NoInitVec<int> f_e2b_;        // [100 E] block of the nodes (a, b) of an element, -1 with a node of a rigid body; for fine_values
    mutable std::vector<int> f_slave_els_; // active elements with a node on a rigid body
    // Cached coarse tet4 CSR & BSR3 sparsity pattern
    mutable bool coarse_pat_ready_ = false;
    mutable bool coarse_csr_ready_ = false;
    mutable uint64_t coarse_pat_ver_ = 0;
    mutable bool c_plain_ = false;
    mutable int coarse_nq_ = 0;
    mutable std::vector<int> c_ptr_;
    mutable NoInitVec<int> c_col_;
    mutable std::vector<std::ptrdiff_t> c_bptr_;
    mutable NoInitVec<int> c_bcol_;
    mutable std::vector<std::vector<int>> c_rows_;
    mutable std::vector<long long> c_nptr_;
    mutable std::vector<int> c_eptr_, c_elist_, c_qlo_, c_qhi_;
    mutable std::vector<int> c_tlo_;
    mutable std::vector<std::vector<int>> c_t_elems_;
    mutable NoInitVec<int> c_e2b_;    // [16 * E] direct BSR block index for plain coarse meshes
    mutable NoInitVec<int> c_diag_b_; // [nqn] direct BSR diagonal block index
    mutable bool c_grp_ready_ = false;
    mutable const char *c_grp_sfix_ptr_ = nullptr;
    mutable size_t c_grp_sfix_sz_ = 0;
    mutable int c_grp_step_ = -1;
    mutable std::vector<CoarseSvkGroup> c_t_fast_svk_;
    mutable std::vector<CoarseNhGroup> c_t_fast_nh_;
    mutable std::vector<CoarseNhGroup> c_t_law_; // elements of law_ (elems: its own indices), on top of their kernel part
    mutable std::vector<CoarseNhGroup> c_t_pl_; // straight elements with isotropic plasticity
    mutable std::vector<std::vector<const float *>> c_t_pl_at_; // [n_el] where st8 of slices_ holds the element
    mutable std::vector<std::vector<int>> c_t_gen_;
    mutable std::vector<std::vector<int>> c_t_ani_; // anisotropic elements whose tet4 matrix is the exact coarse one

    // Pre-allocated scratch buffers (zero heap allocs inside Krylov loop)
    mutable Vec u_scratch_, f_int_nodes_, f_ext_nodes_, dq_free_, du_nodes_, y_nodes_;
    mutable NoInitVec<float> u4_f32_, f4_f32_;
    mutable NoInitVec<double> u4_f64_, f4_f64_; // the same for the operator with FP64 vectors and FP32 elements
    uint64_t ani_ver_ = 0;                      // AnisoContributor::version() of the packed stiffness (0: not packed)
};

} // namespace fs
