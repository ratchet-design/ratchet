// The fields of a static, modal or buckling run in the app's result file (app/CONTRACT.md, "Solvers"; job.hpp has the file format).
#pragma once
#include "buckle.hpp"
#include "job.hpp"
#include "modal.hpp"
#include "nonlinear.hpp"

#include <memory>
#include <vector>

namespace fs {

// Writes the fields that job.json names, step by step.
class StaticResults {
public:
    // coupled: m has the temperatures of a run whose stresses go_on() with another model of the same mesh
    StaticResults(const Job &job, const Model &m, bool coupled = false);
    // Where the result of each solver step stands: step of the deck, index and time; write: false for a state on the way
    struct Slot { int step, index; double t; bool write; };
    void go_on(const Model &m, std::vector<Slot> slots);
    bool stress() const { return stress_ || principal_ || judged_stress_ || judged_plastic_; }
    bool judged() const { return judged_stress_ || judged_plastic_; }
    bool forces() const { return forces_; }
    bool contact() const { return contact_; }
    bool strain() const { return strain_; }
    bool eq_plastic() const { return plastic_; }
    bool velocity() const { return velocity_; }
    bool sides() const { return sides_; }
    // One result: step from 1; index: 0, or the number of the result time from 1 in a step over time, at t s of total time.
    // u, stress, f: 3, 6 and 3 per solver node; strain and plastic strain 6 and 1, velocity 3 (empty when not asked for).
    // The contact fields have the pair as their index; over time the value of a record says to which time it belongs.
    // judged_stress, judged_plastic (6, 1): NlSolidProblem::Points
    // sides: the stress of a sheet, bottom then top, 12 for each entry of side_node; where the sheet has a fold its node has several entries
    struct Fields { Vec u, stress, f, strain, eq_plastic, velocity; std::vector<ContactValues> contact; Vec judged_stress, judged_plastic; std::vector<int> side_node; std::vector<double> sides; };
    void step(int s, const Fields &x, int index = 0, double t = 0.0);
    void heat(int s, int index, double t, const Vec &T, const Vec &hfl); // 1 and 3 per node
    // The natural frequencies and modes of step s (modal mass 1), and what the app needs to superpose them.
    // stress(k, S): the stress S of mode k, 6 per node
    void modes(int s, const ModalOut &r, const std::function<void(size_t, Vec &)> &stress);
    // The buckling factors and shapes of step s, the largest displacement of a shape 1.
    void buckling(int s, const BuckleOut &r);
    // How each step was solved: increments, iterations, cutbacks and the share of the load reached (a run that stops before writes no file)
    void increments(const NlSolveOut &r);
    void close() { file_->close(); }

private:
    void contacts(const Job &job, const Model &m);
    const Job &job_;
    int n_nodes_;
    std::vector<Slot> slots_;
    bool disp_ = false, stress_ = false, principal_ = false, forces_ = false, contact_ = false, factors_ = false, masses_ = false,
         strain_ = false, plastic_ = false, judged_stress_ = false, judged_plastic_ = false, velocity_ = false, sides_ = false, temp_ = false, flux_ = false;
    std::unique_ptr<ResultFile> file_;
};

// job.json "factors": the deck is read once and solved again for every line on stdin (series.cpp).
int solve_series(Model &m, const Job &job, SolveOpts so);
// Principal values of a symmetric tensor (xx yy zz xy yz zx), smallest first.
void principal_values(const double s[6], double p[3]);

} // namespace fs
