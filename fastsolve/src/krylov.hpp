// General Krylov linear solvers (Right-Preconditioned FGMRES(m), Preconditioned MINRES)
// and Eisenstat-Walker inexact Newton forcing terms on top of fs::LinOp and fs::blas.
#pragma once
#include "fastsolve.hpp"
#include <cstdint>
#include <string>

namespace fs {

// A vector of the FGMRES basis: floats, or 16 bit numbers with one scale for every BLOCK of them, which is off by about
// 3e-5 of the vector. (Aliaga, Anzt, Gruetzmacher, Quintana-Orti, Tomas: Compressed basis GMRES, 2022.)
struct KeptVec {
    static constexpr std::ptrdiff_t BLOCK = 64;
    NoInitVec<float> f, scale;
    NoInitVec<int16_t> q;
    size_t bytes() const { return (f.size() + scale.size()) * sizeof(float) + q.size() * sizeof(int16_t); }
    bool small() const { return !q.empty(); }
    void size(std::ptrdiff_t n, bool small);
    void put(const double *v, std::ptrdiff_t lo, std::ptrdiff_t hi);                      // lo: a multiple of BLOCK
    const float *get(std::ptrdiff_t lo, std::ptrdiff_t hi, float *buf) const;             // entries lo .. hi - 1, in place or in buf
};

struct KrylovWorkspace {
    Vec r, w, z;
    std::vector<KeptVec> V, Z; // fgmres
    std::vector<Vec> D, AD;
    std::vector<double> thr_dots;
    bool profile = false;
    double t_M = 0.0, t_A = 0.0, t_orth = 0.0;
    double rel = -1.0, aim = 0.0;  // fgmres, fcg: relative residual now and the one wanted, for a preconditioner that looks;
                                   // cg_recycle with may_quit: the energy error where that is what ends the solve
    // cg_recycle: the preconditioner may set `quit` instead of writing its result, and the solve ends without a solution
    bool may_quit = false, quit = false;
    // fgmres: iterations whose vectors are alive now. A preconditioner about to take a lot of memory can set `close` instead
    // of writing its result: the solution so far is added up, the vectors are freed, and it is called again with the residual.
    int held = 0;
    bool close = false;
    bool adding = false;           // fgmres adds up its solution: the preconditioner has to be the one of the last iterations
    bool fine = false;             // fgmres: no basis vector in 16 bits, set by a solve in which their rounding showed
    void drop_basis() { std::vector<KeptVec>().swap(V); std::vector<KeptVec>().swap(Z); } // outside of a solve
};

struct KrylovOpts {
    double tol = 1e-6;             // target relative residual ||b - A x|| / ref_norm
    double etol = 0.0;             // optional Hestenes-Stiefel relative energy-error stop for FCG (0 = off)
    double energy0 = 0.0;          // energy the solution has already, for a solve that only corrects it (FCG, cg_recycle)
    double lift2 = -1.0;           // cg_recycle, >= 0: x corrects a start g with g'Ag = lift2, b = lift_f - A g, and the etol
    const Vec *lift_f = nullptr;   // stop measures the error against the energy of g + x, not of x
    double ref_norm = 0.0;         // if > 0, denominator for relative residual; else ||b||
    int maxiter = 500;             // maximum matrix-vector products
    int restart = 30;              // Krylov subspace size m for FGMRES(m)
    bool use_initial_guess = false;// true: start from caller's x instead of zero
    bool fixed_M = false;          // fgmres: M is linear and changes only after `close`, so few of its results need to be kept
    bool fine_basis = false;       // fgmres: no basis vector in 16 bits, for a system that is close to singular in places
    bool may_quit = false;         // cg_recycle: see KrylovWorkspace::quit
    bool verbose = false;
    KrylovWorkspace *ws = nullptr; // optional reusable workspace (avoids per-solve heap allocs)
};

struct KrylovResult {
    int iters = 0;
    double rel_res = 0.0;
    double final_res = 0.0;
    bool converged = false;
    bool breakdown = false;
    bool negative = false;         // fcg: the breakdown met d'A d below zero by more than rounding, so A is not positive
    bool quit = false;             // cg_recycle: ended by the preconditioner, which knows a cheaper way
    double energy = 0.0;           // cg_recycle: x'A x, with KrylovOpts::lift2 the energy of g + x (without energy0)
    std::string note;
};

// Search directions of a conjugate gradient solve and their p'A p, kept for the next right-hand sides on the same operator.
struct CgRecycle {
    std::vector<NoInitVec<float>> P;
    std::vector<double> pAp;
    double rel_res = 0.0;          // the relative residual at which that solve was accepted
    bool last = false;             // no solve after the next one: it frees them once it has started from them
    void clear() { P.clear(); pAp.clear(); rel_res = 0.0; }
};

// Right-preconditioned FGMRES(m): handles non-symmetric, indefinite, and flexible/lagged preconditioners M.
// M may be nullptr (unpreconditioned GMRES).
KrylovResult fgmres(const LinOp &A, const LinOp *M, const Vec &b, Vec &x, const KrylovOpts &opt = KrylovOpts{});

// Preconditioned MINRES (Paige-Saunders): handles symmetric indefinite A with SPD preconditioner M.
// M may be nullptr (unpreconditioned MINRES). Sets breakdown=true if M fails positive-definiteness.
KrylovResult minres(const LinOp &A, const LinOp *M, const Vec &b, Vec &x, const KrylovOpts &opt = KrylovOpts{});

// Notay's Truncated Flexible CG (FCG(m_trunc)): O(1) memory/BLAS, handles symmetric SPD A with
// flexible/float32 preconditioners M. Sets breakdown=true if p'Ap <= 0 (indefinite) leaving best x for FGMRES fallback.
KrylovResult fcg(const LinOp &A, const LinOp *M, const Vec &b, Vec &x, const KrylovOpts &opt = KrylovOpts{}, int m_trunc = 2);

// Standard Preconditioned Conjugate Gradient (PCG) for symmetric SPD A with fixed linear SPD preconditioner M.
// Fewer BLAS passes than FCG(m_trunc); sets breakdown=true if r'z <= 0 or p'Ap <= 0 (caller falls back to FCG/FGMRES).
KrylovResult pcg(const LinOp &A, const LinOp *M, const Vec &b, Vec &x, const KrylovOpts &opt = KrylovOpts{});

// Conjugate gradients for a linear step: starts from the Galerkin solution in the directions rec holds (none: from zero) and,
// with keep, adds its own to them. Stops at opt.tol, or at the energy error opt.etol relative to the energy of x: the sum of
// the last two terms alpha r'z (Hestenes and Stiefel 1952; Strakos and Tichy, ETNA 13, 2002) bounds the error two
// iterations back from below, and it counts only at a new lowest residual, since those terms are also small while a soft
// mode is still coming in. A may be of mixed precision: the residual is the recurrence's, the caller checks the real one.
// breakdown: A or M is not positive definite; x is the last good iterate.
KrylovResult cg_recycle(const LinOp &A, const LinOp &M, const Vec &b, Vec &x, const KrylovOpts &opt, CgRecycle *rec, bool keep);

// Eisenstat-Walker (1996) Choice 2 forcing term for inexact Newton methods.
struct EisenstatWalker {
    double eta_max = 1e-2;
    double eta_min = 1e-8;
    double gamma = 0.9;
    double alpha = 2.0;
    double eta_prev = 1e-2;
    double res_prev = 0.0;
    bool has_prev = false;

    void reset(double init_eta = 1e-2);
    // Compute linear tolerance eta_k given current Newton residual norm and absolute Newton target norm.
    double next(double res_curr, double newton_tol_abs);
};

} // namespace fs
