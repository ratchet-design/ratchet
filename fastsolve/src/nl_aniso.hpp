// Orthotropic and temperature-dependent *ELASTIC (elastic.hpp) in the general solver. The solid kernels keep one
// isotropic (lam, mu) per material; AnisoContributor adds the rest, (C(T, axes) - C_iso) : (strain - eigenstrain), so
// the sum is the full law. Small strain only.
#pragma once
#include "fastsolve.hpp"
#include "nl_elem.hpp"
#include "nonlinear.hpp"
#include <vector>

namespace fs {

class NlSolidProblem;

class AnisoContributor : public ForceContributor {
public:
    AnisoContributor(const Model &m, const NlSolidProblem &p);

    void begin_step(int step_idx, bool nlgeom, const std::vector<char> &step_fixed) override;
    bool eval_force(const Vec &u_nodes, double load_factor, Vec &f_int_nodes, Vec &f_ext_nodes) override;
    void update_tangent(const Vec &u_nodes, double load_factor) override;
    void apply_tangent(const Vec &u_nodes, double load_factor, const Vec &du_nodes, Vec &y_nodes) const override;
    bool supports_f32_tangent() const override { return true; }
    bool apply_tangent_f32_4(const float *u4, float *f4) const override;
    void add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const override;
    void add_diag3(const Vec &u_nodes, double load_factor, Vec &diag3_nodes) const override;
    bool is_linear() const override { return true; }
    // The couplings are those of the elements, which the coarse pattern holds already: no extra pairs.
    bool has_coarse_coupling() const override { return true; }
    uint64_t coarse_pattern_version() const override { return 1ULL; }
    void assemble_coarse(const Coarse &co, bool spd_fallback,
                         const std::function<void(int, int, const double *)> &add_block) const override;
    bool fine_tangent_ready() const override { return true; }
    void add_elem_tangent(int e, double *ke) const override;
    // Adds this part of the stress to the 4 x 6 Gauss-point stresses of element e at the step end; with
    // perturbation the displacements are increments, which carry no eigenstrain.
    void add_stress(int e, const double *u_nodes, bool perturbation, double gp[24], double load_factor = 1.0) const;
    bool stiffness_varies() const { return by_temperature_; } // the stiffness changes within a step
    // For kernels that take the whole law themselves: the row of the table of stiffness differences at Gauss point g of
    // element e (-1: isotropic), its 21 numbers (upper triangle by rows, order xx yy zz xy yz zx) and a number that
    // changes with the table.
    int row_of(int e, int g) const { return slot_[(size_t)e] < 0 ? -1 : row_[4 * (size_t)slot_[(size_t)e] + (size_t)g]; }
    const float *row_data(int row) const { return &tab_[21 * (size_t)row]; }
    uint64_t version() const { return version_; }
    // K (12 x 12, by rows) of the tet4 on the corners of element e, with the whole law or only with the difference to the
    // isotropic one; straight: the element has one gradient. False if e is isotropic (K is then not set).
    bool coarse_ke12(int e, bool whole, bool straight, double K[144]) const;

private:
    void delta(int e, int g, double load_factor, double D[36]) const; // C(T, axes) - C_iso, global axes
    void stress(int i, int g, double load_factor, const double ep[6], double s[6]) const; // of els_[i]: that difference : ep
    void build_table(double load_factor);
    // fn(i, lo, hi) on every thread for the elements els_[i] that touch its nodes; it may write only to nodes lo..hi-1
    template <class F> void each_elem(const F &fn) const;
    template <class T> void apply(const T *x, T *y, int stride) const;

    const Model &m_;
    const NlSolidProblem &p_;
    std::vector<int> els_;                       // the elements this part acts on
    std::vector<int> slot_;                      // element -> index in els_, -1 for the others
    std::vector<int> row_;                       // Gauss point 4 i + g -> row of tab_
    std::vector<int> rep_;                       // row of tab_ -> one Gauss point 4 i + g that uses it
    std::vector<float> tab_;                     // 21 per row: upper triangle of the stiffness difference
    bool by_temperature_ = false;
    double tab_lambda_ = -1.0;
    uint64_t version_ = 0;
    gp::ElemLoop loop_;                          // over els_
    double dN_[120];
};

} // namespace fs
