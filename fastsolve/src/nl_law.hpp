// Stress laws beyond those of the solid kernels: rubber (Mooney-Rivlin, Ogden, Yeoh, and nearly incompressible
// Neo-Hookean), plasticity with kinematic, combined or temperature-dependent hardening, and orthotropic or
// temperature-dependent *ELASTIC with large deflection. The kernels keep a simple law of the same initial stiffness for
// these elements; LawContributor adds the rest, (law - kernel law), so the sum is the full law and its exact tangent.
#pragma once
#include "fastsolve.hpp"
#include "nl_elem.hpp"
#include "nl_kernel.h"
#include "nonlinear.hpp"
#include <cstdint>
#include <cstring>
#include <vector>

namespace fs {

class NlSolidProblem;

class LawContributor : public ForceContributor {
public:
    LawContributor(const Model &m, const NlSolidProblem &p);

    void begin_step(int step_idx, bool nlgeom, const std::vector<char> &step_fixed) override;
    bool eval_force(const Vec &u_nodes, double load_factor, Vec &f_int_nodes, Vec &f_ext_nodes) override;
    void update_tangent(const Vec &u_nodes, double load_factor) override;
    void apply_tangent(const Vec &u_nodes, double load_factor, const Vec &du_nodes, Vec &y_nodes) const override;
    bool supports_f32_tangent() const override { return true; }
    bool apply_tangent_f32_4(const float *u4, float *f4) const override;
    // The solid's kernels read this tangent in blocks of eight elements (tangent_block). Its groups (indices in els_) say
    // which elements make a block; returned: the first block of each group.
    std::vector<size_t> lay_out(const std::vector<const std::vector<int> *> &groups);
#ifdef FS_NL_HAVE_SIMD
    // Block b as FS_NL_GEN_SPATIAL_APPLY_BODY reads it, 144 vectors: in place, or unpacked into buf
    const fs_v8f *tangent_block(size_t b, fs_v8f *buf) const
    {
        if (!tan_.empty()) return reinterpret_cast<const fs_v8f *>(&tan_[1152 * b]);
        typedef int16_t short8 __attribute__((vector_size(16), aligned(2), may_alias));
        const int16_t *q = &tan16_[PACKED * b];
        fs_v8f s[SCALES];
        std::memcpy(s, q, sizeof(s));
        const short8 *x = reinterpret_cast<const short8 *>(q + HEAD);
        for (int g = 0; g < 4; g++) {
            fs_v8f *d = buf + 36 * g;
            for (int k = 0; k < 9; k++) d[k] = s[0] * __builtin_convertvector(x[36 * g + k], fs_v8f);
            for (int k = 9; k < 30; k++) d[k] = s[2 + g] * __builtin_convertvector(x[36 * g + k], fs_v8f);
            for (int k = 30; k < 36; k++) d[k] = s[1] * __builtin_convertvector(x[36 * g + k], fs_v8f);
        }
        return buf;
    }
#endif
    void share_tangent() const; // an element in two groups: its second place gets the values of the first
    int index_of(int e) const { return slot_[(size_t)e]; }
    void tangent_of(int i, float *t, size_t step) const // its 4 x 36 numbers, step apart
    {
        for (size_t g = 0; g < 4; g++) read(at_place_[(size_t)i], g, t + 36 * step * g, step);
    }
    float coarse_volume(int i) const { return vol_.empty() ? 0.0f : k_el_[(size_t)i]; }
    bool has_volume_part() const { return !vol_.empty() && !held_; }
    void apply_rest(const double *x, double *y) const;
    void add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const override;
    void add_diag3(const Vec &u_nodes, double load_factor, Vec &diag3_nodes) const override;
    bool is_linear() const override { return false; }
    bool is_path_dependent() const override { return !plastic_.empty(); }
    void commit() override;
    void rollback() override { new_ = false; }
    // The couplings are those of the elements, which the coarse pattern holds already: no extra pairs.
    bool has_coarse_coupling() const override { return true; }
    uint64_t coarse_pattern_version() const override { return 1ULL; }
    void assemble_coarse(const Coarse &co, bool spd_fallback,
                         const std::function<void(int, int, const double *)> &add_block) const override;
    bool fine_tangent_ready() const override { return vol_.empty() || held_; }
    void add_elem_tangent(int e, double *ke) const override;
    void node_tangent(int e, int a, double K[10][9]) const; // the rows of node a of the same matrix, a block per node
    // Adds this part of the Cauchy stress to the 4 x 6 Gauss-point stresses of element e
    void add_stress(int e, const double *u_nodes, bool perturbation, double gp[24], double load_factor) const;
    void start_stress(const double *u_nodes, double load_factor) const { if (!vol_.empty()) node_pressures(u_nodes, load_factor, p_stress_, nullptr); } // before the first add_stress in these displacements
    // Of rubber and plastic elements: the change of the second Piola-Kirchhoff stress with the displacements u about the
    // state ub. start_load_stress: before the first element
    void start_load_stress(const double *ub, const double *u);
    void load_stress(int e, const double *ub, const double *u, double gp[24]) const;
    double eq_plastic(int e, int g) const; // equivalent, accumulated

    // The pressures as unknowns of the linear systems (PressureUnknowns), on nodal vectors
    int n_pressures() const { return (int)vol_.size(); }
    // The whole law of its elements comes from here and the solid's kernels leave them out; otherwise law minus kernel law
    bool full() const { return full_; }
    void set_full(bool on) { full_ = on; }
    int element(int i) const { return els_[(size_t)i]; }
    int n_elements() const { return (int)els_.size(); }
    void hold_pressures(bool on);
    void start_pressures() { press_ = p_old_; }
    void volume(const double *u_nodes, Vec &v) const;
    void pressure_force(const double *p, Vec &f_nodes, bool residual_b, bool exact = false) const;
    void set_pressure_step(const double *du_nodes, const Vec &p);
    double pressure_mismatch(double alpha, Vec &gap) const;
    void take_pressures(double alpha) { for (size_t j = 0; j < press_.size(); j++) press_[j] += alpha * dp_[j]; }
    const Vec &pressure_stiffness() const { return k_rest_; }
    const Vec &pressure_row_norm() const { return b_norm_; }
    const Vec &pressure_schur() const { return schur_; }
    const Vec &pressure_gap() const { return gap_; }

private:
    template <class T> struct PlasticOf {
        T ep[6] = {0}, back[6] = {0}, p = 0; // plastic strain and back stress (tensor shear), accumulated strain
        PlasticOf() = default;
        template <class U> explicit PlasticOf(const PlasticOf<U> &o) : p((T)o.p) { for (int k = 0; k < 6; k++) { ep[k] = (T)o.ep[k]; back[k] = (T)o.back[k]; } }
    };
    using Plastic = PlasticOf<float>; // as it is kept: rounded once per increment, to 6e-8 of itself
    struct Out { double F[4][9], S[4][6], D[4][36]; };
    // Law of element els_[i] in the displacements u, without full less the kernel's law. D only with tangent; false: not computable.
    // p: the pressures at the nodes (nearly incompressible rubber)
    bool eval(int i, const double *u, double load_factor, bool tangent, const Plastic *old, Plastic *now, Out &o, const Vec &p, bool full) const;
#ifdef FS_NL_HAVE_SIMD
    bool four_points(int i) const; // rubber_points or elastic_points has its law
    bool small_plastic(int i) const; // plastic_points has its law
    template <class S> void plastic_points(int i, const S &sh, const double *u, double load_factor, Plastic *now, fs_v4 *Jc, fs_v4 *tau, fs_v4 *C) const;
    template <class S> bool elastic_points(int i, const S &sh, const double *u, double load_factor, fs_v4 *Jc, fs_v4 *tau, fs_v4 *C) const;
    template <class S> bool rubber_points(int i, const S &sh, const double *u, double load_factor, const Vec &pn, fs_v4 *Jc, fs_v4 *tau, fs_v4 *C) const;
#endif
    void build_pressures();
    double thermal_volume(int e, int g, double load_factor) const; // stress-free volume over the undeformed one
    bool node_pressures(const double *u, double load_factor, Vec &p, Vec *k) const; // of the displacements, and dp/dv; false: an element is turned inside out
    void rows(const double *u, std::vector<float> &b) const;    // B in the displacements u, as entries of col_p_
    template <class F> void sum_rows(Vec &v, const F &fn) const;
    void row_squares(const std::vector<float> &b, Vec &v) const;
    template <class T> void add_rows(const std::vector<float> &b, const double *p, T *y, int stride, bool exact) const; // y += B'p; exact: summed in double
    template <class T> void volume_of(const T *x, int stride, Vec &v) const;                                 // v = B x
    template <class T> void apply(const T *x, T *y, int stride) const;
    template <class T> void apply_volume(const T *x, T *y, int stride) const;

    const Model &m_;
    const NlSolidProblem &p_;
    std::vector<int> els_, slot_;              // the elements with such a law; element -> index in els_, -1 for the others
    std::vector<int> plastic_;                 // index in els_ -> first of its four states, -1 (empty: no plastic law)
    std::vector<Plastic> state_;               // committed; commit() computes the next ones from the last residual's
    Vec u_new_;                                // displacements (with a plastic law) and load factor
    double load_new_ = 0.0;
    bool new_ = false;                         // since the last commit there was a residual
    gp::ElemLoop loop_;
    bool nlgeom_ = false;                      // F is not the identity in this step
    bool full_ = false;
    bool small_ = false;                       // ... but the stress is the one of the small strain
    bool elastic_ = false;                     // no more yielding: small changes about the state of the last step
    // Per Gauss point J^-1 F^-1 (9), w c (21: upper triangle), w tau (6): 144 numbers per element, eight elements side by
    // side, empty places zero. Kept in 16 bits: a block is its scales as floats, six for each of its eight elements (the
    // first part, the third, and the second of each Gauss point: one may yield while the next does not), and its 1152
    // numbers. The error, 1.5e-5 of the largest number under the scale, is one of the slope of Newton's method and not of
    // its result: the forces come from the displacements. The products stay symmetric, and an element still has no force
    // from a translation. Kept as floats where a result comes from the tangent alone (perturbation and buckling steps), and
    // with FS_NL_F64_STATE=1 (reference path for tests).
    static constexpr size_t SCALES = 6, HEAD = 2 * 8 * SCALES, PACKED = HEAD + 1152;
    static size_t scale_of(size_t g, size_t k) { return k < 9 ? 0 : k < 30 ? 2 + g : 1; } // of number k at Gauss point g
    mutable std::vector<int16_t> tan16_;
    mutable std::vector<float> tan_;
    size_t n_blocks_ = 0;
    std::vector<size_t> at_place_;             // element -> 8 x its block + its place there
    std::vector<std::pair<size_t, int>> twin_; // the second places of elements in two groups
    void read(size_t at, size_t g, float *t, size_t step) const;
    void write(size_t at, const float t[144]) const;
    void point(int i, int g, float t[36]) const { read(at_place_[(size_t)i], (size_t)g, t, 1); }
    std::vector<int> shared_, shared_at_;      // elements with nodes of two threads; element -> index in shared_, -1
    // Pressure unknowns of nearly incompressible rubber: one per corner node, linear in between
    std::vector<int> pel_, pslot_;             // the elements with them (index in els_) and back (-1: none)
    std::vector<int> pnode_;                   // per such element its four pressures
    std::vector<int> at_ptr_, at_;             // pressure -> its elements, as 4 x index in pel_ + corner
    Vec vol_, schur_;                          // integral of its shape function; the same over the stiffness of A against a change of volume
    std::vector<int> pmat_;                    // its material
    std::vector<int> col_ptr_, col_p_;         // B: node -> its entries, and their pressures in order
    std::vector<float> b_, b_u_;               // the entries (3 each), of the last tangent and of the last residual
    mutable Vec row_sums_;                     // of every thread, see sum_rows
    Vec u_res_;                                // the displacements of residual_rows()
    const std::vector<float> &residual_rows() const { return b_u_.empty() ? b_ : b_u_; }
    std::vector<float> k_el_;                  // per element of els_: dp/dv with one volume change, for the coarse matrix
    bool hold_ = false, held_ = false;         // leave the volume stiffness out of the next tangent; it is out of the last one
    Vec press_, p_old_, dp_;                   // the unknowns, those of the last accepted increment, the step
    Vec k_rest_, b_norm_, gap_;                // of the last tangent, as in PressureUnknowns
    Vec p_u_, k_u_;                            // of the last residual: pressure of the displacements, dp/dv
    mutable Vec p_stress_;                     // at the displacements of start_stress
    Vec p_load_, dp_load_;                     // of start_load_stress: the pressures at ub and their change
    double dN_[120];
};

} // namespace fs
