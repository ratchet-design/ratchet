// The linear systems of a nonlinear solve on a graphics card: Krylov loop and multigrid cycle stay on the device, and the
// host only sends the tangent when it changes, the right side, and takes the solution. Behind an interface without OpenCL:
// a program that has a device solver (ocl/ocl_nl.cpp) sets nl_gpu_factory, the others leave it null and compute as before.
#pragma once
#include "krylov.hpp"
#include "nonlinear.hpp"

namespace fs {

struct NlGpuSystem {
    const NonlinearProblem *prob = nullptr;   // assembles the fine tangent
    const Coarse *co = nullptr;               // tet10 <-> tet4
    const Amg *amg = nullptr;                 // the tet4 level and below
    const float *dinv3 = nullptr;             // [6 per node] inverse diagonal blocks of the smoother: 00, 11, 22, 01, 12, 02
    const std::vector<char> *fixed = nullptr; // fine dofs without an equation
    const std::vector<char> *cfixed = nullptr; // coarse ones
    float w1 = 0.0f;                          // weight of the smoother
    bool stiff = false;                       // neither springs nor contact hold a part: the residual by the recurrence will do
    uint64_t fine = 0, coarse = 0;            // change with the values of the tangent and of the hierarchy
    uint64_t aggregates = 0;                  // changes with everything in the hierarchy but the matrix values
};

struct NlGpuSolver {
    virtual ~NlGpuSolver() = default;
    // Sends what changed. false: this system is not for the device, or the device failed.
    virtual bool prepare(const NlGpuSystem &s) = 0;
    // A x = b from x = 0, by conjugate gradients (sym) or FGMRES, with the stops of fcg() and fgmres(). false: the device
    // failed and x says nothing; otherwise kr as from the host solvers, also after a breakdown.
    virtual bool solve(bool sym, const Vec &b, Vec &x, const KrylovOpts &ko, KrylovResult &kr) = 0;
    virtual NlElemDevice *elements() { return nullptr; } // null: the host makes forces and tangent
};
extern std::unique_ptr<NlGpuSolver> (*nl_gpu_factory)();
extern bool (*nl_gpu_ready)(bool wait); // false: the device is still starting, and the factory would wait for it

} // namespace fs
