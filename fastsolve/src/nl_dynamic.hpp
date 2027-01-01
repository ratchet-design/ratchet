// Inertia and damping of a *DYNAMIC step in the general solver. The step is integrated with the implicit
// Hilber-Hughes-Taylor (HHT-alpha) method: Newmark's rule for displacement and velocity, and the balance
//   M a1 + (1 + alpha) (C v1 + Fint1 - Fext1) - alpha (C v0 + Fint0 - Fext0) = 0,
// divided by 1 + alpha, so that Fint1 - Fext1 stays the residual of the solver and this contributor adds the rest.
// H. M. Hilber, T. J. R. Hughes, R. L. Taylor, Earthquake Eng. Struct. Dyn. 5 (1977) 283-292;
// T. J. R. Hughes, "The Finite Element Method", ch. 9.
#pragma once
#include "fastsolve.hpp"
#include "nl_elem.hpp"
#include "nonlinear.hpp"
#include <vector>

namespace fs {

class NlSolidProblem;

// Newmark's rule with the numerical damping of HHT-alpha for a time step dt: da = ca du, dv = cv du. start: the short
// first increment, without damping.
struct HhtRule {
    double alpha, beta, gamma, ca, cv;
    HhtRule(double dt, bool start)
        : alpha(start ? 0.0 : -0.05), beta(0.25 * (1.0 - alpha) * (1.0 - alpha)), gamma(0.5 - alpha),
          ca(1.0 / (beta * dt * dt)), cv(gamma * dt * ca) {} // alpha as CalculiX and Abaqus set it
};

class DynamicsContributor : public ForceContributor {
public:
    // shift > 0: for a *FREQUENCY step instead of a *DYNAMIC one. The tangent gets shift x the mass matrix, the forces nothing.
    DynamicsContributor(const Model &m, const NlSolidProblem &p, double shift = 0.0);

    void begin_step(int step_idx, bool nlgeom, const std::vector<char> &step_fixed) override;
    // The next increment is dt long. start: the first one of the step, so short that the balance at its end gives the
    // accelerations the step starts with (they jump when a load or a support changes at once).
    void begin_increment(double dt, bool start);
    bool eval_force(const Vec &u_nodes, double load_factor, Vec &f_int_nodes, Vec &f_ext_nodes) override;
    void update_tangent(const Vec &u_nodes, double load_factor) override;
    void apply_tangent(const Vec &u_nodes, double load_factor, const Vec &du_nodes, Vec &y_nodes) const override;
    bool supports_f32_tangent() const override { return true; }
    bool apply_tangent_f32_4(const float *u4, float *f4) const override;
    void add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const override;
    void add_diag3(const Vec &u_nodes, double load_factor, Vec &diag3_nodes) const override;
    bool is_linear() const override { return true; }
    bool is_path_dependent() const override { return active_; } // every increment to the full tolerance
    bool has_coarse_coupling() const override { return true; }  // couplings inside the elements: no extra pairs
    uint64_t coarse_pattern_version() const override { return 1ULL; }
    void assemble_coarse(const Coarse &co, bool spd_fallback,
                         const std::function<void(int, int, const double *)> &add_block) const override;
    bool fine_tangent_ready() const override { return true; }
    void add_elem_tangent(int e, double *ke) const override;
    void node_blocks(const std::function<void(int, int, const double *)> &add) const override;
    void commit() override;

    bool active() const { return active_; }
    const Vec &velocity() const { return v_; }                 // at the last committed time, 3 per node
    double force_scale() const { return scale_; }              // the largest |M a| so far in this step
    // While on, eval_force gives inertia and damping of the committed time alone (support forces for the results)
    void plain(bool on) { plain_ = on; }

    // For a linear step solved as a whole (nl_timebasis.hpp), on nodal vectors
    void apply_part(bool damping, const double *x, double *y) const; // y += M x, or C x
    void mass_columns(int q, const double *const *x, double *const *y) const; // y = M x, at most 8 columns
    template <int W> void mass_of(int q, const double *const *x, double *const *y) const;
    int damping(double &alpha) const;                                // 0: none, 1: C = alpha M, 2: any other
    void mass_diag(Vec &d) const;                                    // 3 per node
    void set_state(const Vec &u, const Vec &v, const Vec &a);        // the state now; the next commit() keeps it
    void skip_tangent(bool on) { skip_ = on; }                       // apply_tangent adds nothing: K alone

private:
    template <class T> void mass(double wm, double wa, const T *x, T *y, int stride) const;      // y += (wm mass_ + wa amass_) x
    double mass_share() const { return shifted_ ? shift_ : ca_ / (1.0 + alpha_); }               // of mass_ in the tangent, beside cv_ amass_
    template <class T> void damp_tangent(const T *x, T *y, int stride) const;
    void damp_force(const double *u, const double *v, double w, double *f) const;                // f += w beta K v
    // Newmark's rule: the acceleration of dof i at displacement u, and the velocity that goes with acceleration a. From the
    // committed state each time they are needed: kept vectors would stay in memory through every solve.
    double accel(size_t i, double u) const
    {
        const double a0 = start_ ? 0.0 : 1.0; // the accelerations before a jump say nothing about those after it
        if (done_) return a_[i] + ca_ * (u - u_[i]);
        return ca_ * (u - (u_[i] + dt_ * v_[i] + a0 * dt_ * dt_ * (0.5 - beta_) * a_[i]));
    }
    double speed(size_t i, double u, double a) const
    {
        const double a0 = start_ ? 0.0 : 1.0;
        if (done_) return v_[i] + cv_ * (u - u_[i]);
        return v_[i] + a0 * dt_ * (1.0 - gamma_) * a_[i] + gamma_ * dt_ * a;
    }

    const Model &m_;
    const NlSolidProblem &p_;
    bool active_ = false, nlgeom_ = false, start_ = false, plain_ = false, skip_ = false, given_ = false;
    bool done_ = false;                     // the increment is committed: u_, v_, a_ are its end, no longer its start
    const double shift_;
    bool shifted_ = false;                  // in a *FREQUENCY step with a shift
    std::vector<int> ptr_, col_;            // node pattern of the mass matrix
    // M and the mass-proportional part of C (empty without ALPHA). Single precision is a density that is off by 1e-7 from
    // place to place; everything uses these same symmetric matrices, so nothing has to cancel against exact ones.
    std::vector<float> mass_, amass_;
    std::vector<int> rows_;                 // node range of each thread
    std::vector<int> els_;                  // elements with a stiffness-proportional damping
    gp::ElemLoop loop_;
    std::vector<int> row_;                  // Gauss point 4 i + g -> row of tab_
    std::vector<float> tab_;                // 21 per row: beta x elastic stiffness, upper triangle, global axes
    std::vector<float> F_;                  // 9 per Gauss point of els_ with large deflection
    double dN_[120];
    double alpha_ = 0, beta_ = 0.25, gamma_ = 0.5, dt_ = 1.0, ca_ = 0, cv_ = 0; // da/du, dv/du
    double scale_ = 0;
    Vec u_, v_, a_, G_;                     // committed; G = C v + Fint - Fext
    Vec ut_;                                // trial
};

// *DLOAD, CENTRIF in a step with large deflection: a point that has moved by u is at another distance from the axis,
// which adds rho omega^2 (1 - d d') u to the load of the undeformed part (R. D. Cook et al., "Concepts and
// Applications of Finite Element Analysis", 4th ed., 18.4, spin softening).
class SpinContributor : public ForceContributor {
public:
    SpinContributor(const Model &m, const NlSolidProblem &p) : m_(m), p_(p) {}

    void begin_step(int step_idx, bool nlgeom, const std::vector<char> &step_fixed) override;
    bool eval_force(const Vec &u_nodes, double load_factor, Vec &f_int_nodes, Vec &f_ext_nodes) override;
    void update_tangent(const Vec &u_nodes, double load_factor) override;
    void apply_tangent(const Vec &u_nodes, double load_factor, const Vec &du_nodes, Vec &y_nodes) const override;
    bool supports_f32_tangent() const override { return true; }
    bool apply_tangent_f32_4(const float *u4, float *f4) const override;
    void add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const override;
    bool is_linear() const override { return true; }

private:
    struct Load { int at; int amp; bool before; double T[6]; }; // place in els_; density tensor rho omega^2 (1 - d d')
    void density(double load_factor, std::vector<double> &D) const;
    template <class T> void apply(const std::vector<double> &D, T sign, const T *x, T *y, int stride) const;

    const Model &m_;
    const NlSolidProblem &p_;
    const Model::StepData *sd_ = nullptr;
    std::vector<Load> loads_;
    std::vector<int> els_;
    gp::ElemLoop loop_;
    std::vector<double> D_, D_tan_; // 6 per element of els_: at the last residual, in the tangent
};

} // namespace fs
