#pragma once
// A processor other than the CPU that carries *BUCKLE (buckle.cpp): the load before the modes, and the steps of the modes. The plain
// build knows none: the hooks stay null, and the CPU does all of it.
#include "buckle.hpp"
#include <stdexcept>

namespace fs {

struct BuckleDevError : std::runtime_error { using std::runtime_error::runtime_error; };

// The conditions C x = 0 on the unknowns, as sums over a few rows of a block. S: the rows `dof` of the block, nc numbers each
struct BuckleDevRows {
    enum Kind { None, Ortho, Rigid } kind = None;
    std::vector<int> dof; // none of them held
    std::function<void(int nc, double *S)> ortho;               // in: S; out: what the projection x - C' (C C')^-1 C x adds to it
    // Rigid: C holds the six rigid motions B (as columns, zero where held) and nothing else does
    std::vector<Vec> B;
    std::function<void(int nc, const double *S, double *y)> primal; // x -= B y, y: 6 rows of nc
    std::function<void(int nc, const double *y, double *D)> dual;   // y = B' r in; r += D
};

struct BuckleDevIn {
    const Model &m;                  // jinv and wdet have to be there
    const std::vector<char> &fixed;  // the held dofs of the step
    const NoInitVec<double> &M_elem; // of -K_G: KgOp::M_elem
    const PressureTerm *pressure;    // or null
    BuckleDevRows rows;
    int cols;                        // the widest block of vectors
    double tol;
    bool verbose;
};

struct BuckleDevOut {
    std::vector<double> theta, res; // descending; res as LobpcgOut::res
    std::vector<Vec> X;
    int iters = 0;
    bool stalled = false;
};

// G x = theta K x, G = dir * (-K_G + pressure)
struct BuckleDev {
    virtual ~BuckleDev() {}
    // As run_lobpcg(): the nev largest theta, from the vectors X0, which meet the conditions. Throws BuckleDevError
    virtual BuckleDevOut solve(double dir, int nev, const std::vector<Vec> &X0, double tol, int limit, double floor, const char *tag) = 0;
    virtual std::string name() const = 0;
};

// Copies what it needs of `in` before it returns. Throws BuckleDevError where the device cannot do it
extern std::unique_ptr<BuckleDev> (*buckle_dev_maker)(const BuckleDevIn &in);
// The hierarchy for K on the device, or null (not switched on); its vcycle also serves the CPU
extern std::unique_ptr<Pmg> (*buckle_dev_pmg)(const MfOp &A, bool singular, double tol);
// K x = b with it, as pcg(). false: not done, x is as it was
extern bool (*buckle_dev_cg)(const MfOp &A, const Pmg &M, const Vec &b, Vec &x, double tol, int maxiter, bool verbose, CgResult &res);

} // namespace fs
