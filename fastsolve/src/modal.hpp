// Native matrix-free Modal (*FREQUENCY) solver: coarse-grid eigen-init + p-MG preconditioned Block LOBPCG.
#pragma once
#include "fastsolve.hpp"

#include <Eigen/Dense>

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fs {

struct ModalOpts {
    double tol = 1e-6;         // relative eigenpair residual tolerance
    int maxiter = 200;         // max fine LOBPCG iterations
    std::string method = "pmg";
    bool verbose = false;
    bool shapes = false;       // each mode shape is a result itself, not only their sum: close modes are told apart
    bool device = false;       // the GPU was asked for: a large part's iteration runs there where the program is built with one
    bool free_geometry = false; // free Model::jinv once the fine operator and the coarse space are packed (main, single run)
};

struct ModalOut {
    int nev_requested = 0;
    int n_converged = 0;
    int n_dof = 0;             // active free DOFs of the frequency step
    int iters = 0;
    double shift = 0.0;        // preconditioner shift sigma (K + sigma*M)
    std::vector<double> eigenvalues;           // omega^2
    std::vector<double> freq_rad;              // omega (rad/time)
    std::vector<double> freq_hz;               // f = omega / (2*pi)
    std::vector<double> rel_res;               // per-mode relative residual
    std::vector<Vec> modes_q;                  // mass-normalized mode shapes on q
    std::vector<Vec> modes_u;                  // expanded global mode shapes (3*n_nodes, solver node order)
    Vec u_base;                                // displacements of the preloaded state the modes swing about (empty: none)
    std::vector<std::array<double, 6>> participation_factors;
    std::vector<std::array<double, 6>> effective_mass;
    std::array<double, 6> total_effective_mass = {0, 0, 0, 0, 0, 0};
    double t_setup = 0.0;
    double t_coarse_init = 0.0;
    double t_solve = 0.0;
    double t_post = 0.0;
    std::string info;
    std::string way = "iteration"; // that gave the modes: iteration, factor, dense or general (the nonlinear solver's state and matrix)
    std::string fallback;          // why a faster way was given up; empty: it was not
};

// Do the modes solve K x = omega^2 M x? Asked of the finished shapes with fresh products, before they are given out. Two weighted sums of
// all modes stand for them, and every mode is multiplied with both products, so it takes two columns however many modes there are:
// a fault in one mode shows in the sums (Freivalds' check of a matrix product).
struct ModesCheck {
    double mass = 0.0;  // x_j' M x_k against 1 and 0
    double value = 0.0; // x_j' K x_k against omega_j^2 and 0, relative to omega_j omega_k
    double rest = 0.0;  // what K x - omega^2 M x is worth in energy, relative to that of the modes
    bool ok(double most) const { return mass <= 1e-4 && value <= 1e-4 && rest <= most; } // not for a NaN
};
// products: K V and M V of two columns. energy: of a residual (about r' K^-1 r)
ModesCheck check_modes(const ModalOut &out, double shift, const std::function<void(const Eigen::MatrixXd &, Eigen::MatrixXd &, Eigen::MatrixXd &)> &products,
                       const std::function<double(const Eigen::MatrixXd &)> &energy);

// Static linear steps before the modes, solved with the operator and the preconditioner of the modes.
struct ModalPreload {
    // Called with the solution of the step before (nullptr at first). Fills the whole load of the next step on q, or returns false when
    // there is none left; then `soft` must be set.
    std::function<bool(const Vec *q, Vec &load)> next;
    // Set by the solver: do the forces a state leaves over (load minus inner forces, on q) say that it is in balance? Ask before it is kept
    std::function<bool(const Vec &rest)> settled;
    std::vector<double> soft; // spin softening: density tensor times omega^2 per element (xx, yy, zz, xy, yz, xz); empty without
    Vec u_base;               // result: displacements of the loaded state
    bool done = false;        // result: false when the part is not held or the loaded state is not stable; the modes are then missing
    bool iterate = false;     // no factor of the unloaded part: it cannot hold the part, or did not settle
};

ModalOut solve_modal(const Model &m, const ModalOpts &opts, ModalPreload *preload = nullptr);

// Stress at the nodes of the modes, as nodal_stress gives it, several modes at a time. Ask for them in ascending order.
class ModalStress {
public:
    // base: the displacements of a preload; the stress is then the change of the second Piola-Kirchhoff stress about that state
    ModalStress(const Model &m, const std::vector<Vec> &modes_u, const Vec *base = nullptr);
    void get(size_t k, Vec &S);
    double peak(size_t k); // the largest von Mises stress of mode k
    void renew() { count = 0; tops.clear(); } // the shapes have changed
    void drop() { renew(); sum.reset(); }     // nothing is asked for a while: the large array goes

private:
    const Model &m;
    const std::vector<Vec> &u;
    const Vec *base;
    std::vector<std::vector<int>> mine; // of each thread: the elements that touch its nodes
    std::vector<double> share;          // one over the number of elements at a node
    std::unique_ptr<float[]> sum;       // node, component, mode
    size_t first = 0, count = 0;        // the modes in sum
    std::vector<double> tops;           // their peaks, once asked for
    void batch(size_t k0);
    template <class F> void team(F &&f) const;
};

void write_modal_dat(const std::string &path, const ModalOut &out);
void write_modal_frd(const std::string &path, const Model &m, const ModalOut &out);

} // namespace fs
