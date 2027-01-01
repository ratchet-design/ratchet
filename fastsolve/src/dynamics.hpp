// Natural frequencies of a preloaded part: static steps, then *STEP, PERTURBATION with *FREQUENCY.
//   K_T phi = omega^2 M phi, K_T the tangent stiffness at the end of the static steps: elastic stiffness, stress stiffness, the
//   contacts in the state they end in, locked bolts, follower pressure, and the spin softening of a rotating part.
#pragma once
#include "modal.hpp"
#include "nl_solid.hpp"

#include <functional>
#include <vector>

namespace fs {

// Consistent mass matrix on the q dofs, matrix-free: the element mass of modal_kernel.h between Model::expand and restrict.
// With `density` (xx, yy, zz, xy, yz, xz per element) each element has this density tensor instead of its *DENSITY.
class MassOp {
public:
    MassOp(const Model &m, const std::vector<char> &fixed, std::vector<double> density = {});
    void apply_block(int nv, const Vec *X, Vec *Y) const; // Y = M X with the fixed dofs left out on both sides

private:
    const Model &m_;
    std::vector<char> fixed_;
    std::vector<double> density_;
    std::vector<int> lo_;                 // node range of each thread
    std::vector<std::vector<int>> elems_; // the elements with a node in it
    mutable Vec q_, u_, f_;
};

// True when the modes belong to the preloaded state: the *FREQUENCY step is a perturbation and a static step comes before it.
bool has_modal_preload(const Model &m);

// The static steps (on_step after each: prob in its converged state, the step from 0, its q), then the modes.
ModalOut solve_modal_preloaded(NlSolidProblem &prob, const ModalOpts &opts, const std::function<void(int, const Vec &)> &on_step);

// Nodal stress of a mode u of the *FREQUENCY step that prob stands in: C : sym(F' grad u), F = I + grad u_base (empty: 0), with
// the stiffness C of each material in its axes and at the temperature of that state. This is what CalculiX writes.
void swing_stress(const NlSolidProblem &prob, const Vec &u_base, const Vec &u, Vec &S);

} // namespace fs
