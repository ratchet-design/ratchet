// AM build in one solve: an inherent-strain build of layers born strain-free (*MODEL CHANGE, ADD=STRAIN FREE) on an
// elastic part, with or without NLGEOM, solved without stepping through the layers.
//
// The birth offset of a layer is the stress its elements would have in the shape the part had when it was added. In the
// linear theory that shape is a sum of offsets o_s, one per step that strains a layer: K_s o_s = f_s on the part built up
// to step s, with the load f_s of that step's eigenstrain alone. The offsets do not depend on each other, so they are
// solved at the same time; the shape at a birth is the sum of those before it. Each offset solves the newest layers in
// full (a band of am_fine_layers) and the rest of the part as linear tets (a mid-edge node no element of the band uses
// follows its edge): what is far below the band moves little and stiffly. One nonlinear solve then gives the built part
// with all these offsets and all the eigenstrain, and one more the cut-off after it if the deck ends with one.
//
// A deck qualifies when every step before an optional last one only adds elements strain-free and sets each element's
// eigenstrain once, with the same supports, no load and no other law; anything else runs step by step (solve_nonlinear)
// as before. Without NLGEOM the band covers the whole part and the result is that of the steps, to rounding. The steps
// between are written from the linear sums of the offsets.
//
// With NLGEOM the error of the default band of 8 layers grows with the number of layers: in the block of
// tests/test_am_onesolve.py 0.4 % of the peak stress with 12 layers, 1.1 % with 24, and 1.9 % of the displacement.
// A band of all layers (--am-fine-layers) leaves 6e-6 there, for twice the memory.
#pragma once
#include <string>
#include "nonlinear.hpp"

namespace fs {

class NlSolidProblem;
struct Model;

// On when opt.am_onesolve or FS_NL_AM_ONESOLVE=1 and the deck qualifies, else solve_nonlinear(prob, opt) unchanged.
// m is the model prob was made from: its steps are swapped for the two of the final solve while it runs.
NlSolveOut solve_nonlinear_am(NlSolidProblem &prob, const Model &m, const NlSolveOpts &opt);
// Whether the deck qualifies; why: the first reason it does not.
bool am_onesolve_eligible(const NlSolidProblem &prob, const Model &m, std::string *why = nullptr);

} // namespace fs
