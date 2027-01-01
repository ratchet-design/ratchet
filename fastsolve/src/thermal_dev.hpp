#pragma once
// A processor other than the CPU that carries the symmetric solves of the heat solver (ThermalProblem::solve_sym_f32_ir in
// thermal_pre.cpp). The plain build knows none: the maker stays null.
#include "krylov.hpp"
#include <memory>
#include <string>

namespace fs {
namespace thermal_parts {

struct ThermalProblem;

struct ThermalDev {
    virtual ~ThermalDev() {}
    // The arguments and the result of ThermalProblem::solve_sym_f32_ir. false: the device failed or has no use for this one, nothing is
    // written that the CPU does not write again, and the CPU solves
    virtual bool solve(const ThermalProblem &p, const Vec &rhs, Vec &x, double tol, double ref_norm, int maxiter, bool sym_only_A,
                       KrylovWorkspace *kws, bool skip_outer_check, KrylovResult &kr) = 0;
    virtual std::string info() const = 0; // one line on what it did
};

// What of the problem changed since the device read it: each counts up
struct ThermalVersions {
    int step = 0;    // films, radiating faces, ties, gaps and held nodes
    int tangent = 0; // values of the elements and of those faces
    int diag = 0;    // dinvf
    int coarse = 0;  // the corner nodes and the transfer to them
};

typedef std::unique_ptr<ThermalDev> (*ThermalDevMaker)(const ThermalProblem &p); // null: no device
extern ThermalDevMaker thermal_dev_maker;

} // namespace thermal_parts
} // namespace fs
