// A sparse Cholesky factor of the whole fine tangent as preconditioner of the general solver, for the systems on which
// multigrid needs hundreds of iterations: thin parts under membrane stress, strong anisotropy, nearly incompressible flow.
//
// When to factor is the ski rental problem: iterate until that has cost as much as a factorization, then factor. The
// total is at most twice that of the better choice, without knowing beforehand which one it is: A. R. Karlin,
// M. S. Manasse, L. Rudolph, D. D. Sleator, Competitive snoopy caching, Algorithmica 3 (1988) 79-119. The same rule
// decides when the factor of an earlier tangent is too old. The change happens within a running Krylov solve, which has
// to be a flexible one. The rate of its residual tells how many iterations are still to come, but a solve can stall for
// a while and then go fast: never more than twice those already done. The factor has to pay for its own solutions too.
// Where a solve with it costs more than the last one without, it is dropped, and the bar for the next one doubles.
// Everything is counted in iterations, with no clock: two runs decide alike.
//
// A conjugate gradient solve cannot change its preconditioner, so what it has done is lost when the factor takes over. It ends
// early only where twice the cost of the factor is still to come, which also means that as much as that cost is spent.
//
// The cost has a say only where both ways lead to the solution: a solve that fails without the factor gets it, and from
// then on it stays.
//
// Equations between the unknowns (*EQUATION, the couplings of a load or a support to a face) keep the factor from starting by
// itself, but not from saving a solve that failed: the caller projects onto the equations, and the factor is that of the
// matrix with stiff springs along the short ones. The long ones, each over a whole face, would fill the matrix. They are met
// exactly instead, with a small dense system (the Schur complement of the multipliers). What only they hold is loose in the
// matrix: there every body they touch stands on six springs, just enough to hold it, and the dense system takes them away again
// (G. H. Golub, C. F. Van Loan, Matrix Computations, 4th ed. 2013, 2.1.4: the formula of Sherman, Morrison and Woodbury).
#pragma once
#include "krylov.hpp"
#include "nonlinear.hpp"
#include "spchol.hpp"

#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace fs {

typedef std::vector<std::vector<std::pair<int, double>>> EquationRows; // sum of factor times unknown = 0, per row

// Adds a stiff spring along each row C_i x = 0 to a matrix, so that its inverse nearly keeps the rows (the penalty method);
// left: the rows with too many terms for that.
void add_row_springs(FineMatrix &A, const EquationRows &C, bool values, std::vector<int> &left);

class NlDirect {
public:
    explicit NlDirect(bool trace);
    ~NlDirect();

    // Before a Krylov solve with the tangent of p at the displacements q. can: false when the factor cannot serve it at all;
    // allowed: false when it may only serve after a solve has failed without it; rows: the equations the caller projects onto, or null;
    // may_change: false for a method whose preconditioner has to stay the same during the solve; correction: a short solve
    // after a whole one with the same matrix, no reason to factor before its first iteration; run: where the solver says
    // how far it is; keep: with may_change, a factor that is there stays as it is.
    void begin_solve(const NonlinearProblem &p, const std::vector<char> &fixed, const Vec &q, bool can, bool allowed, const EquationRows *rows, bool may_change, bool correction,
                     KrylovWorkspace &run, bool keep = false);
    // z = K^-1 r with the factor, factoring first when it is time to. false: the caller uses its own preconditioner.
    bool apply(const Vec &r, Vec &z);
    void end_solve(bool compare = true); // compare: false for one whose length says nothing about the next, so the factor is not judged by it
    // After a solve that failed or was left: factors the tangent it was for, whatever that costs. true: repeat the solve.
    bool rescue();
    // The workspace, displacements and rows of the last begin_solve() go: until the next one, apply() leaves all to the caller's own.
    void release() { ok_ = can_ = false; run_ = nullptr; q_ = nullptr; rows_ = nullptr; }
    bool in_use() const { return have_ && ok_; }
    bool worth(double iterations) { return can_ && least_cost(iterations) <= iterations; } // would a factor cost less than so many without one

    // Called when the matrix is there, right before the factorization: the caller frees what it needs only without a factor
    std::function<void()> room;

    int n_factor = 0;
    double t_factor = 0.0;

private:
    template <class T> bool analyze(SpChol<T> &c, bool &ready);
    bool factor();
    bool matrix(bool twice);                  // the values of the tangent, with the springs of the equations
    void hold_bodies();                       // six springs under each body that a long row touches; without rows weak ones where it is loose
    bool meet_long_rows();                    // the dense system of both, once there is a factor
    void solve(const Vec &r, Vec &z);
    bool order(double length, double credit);
    bool leave();                             // a method that cannot change now: end it, the factor is cheaper than the rest
    double least_cost(double may);            // in iterations, before there is an ordering; with the solutions of a solve. Once above may it is only a lower bound
    double to_come();                         // iterations of this solve, judged by the rate of its residual
    double per_solution() const;              // one solution with the factor, in iterations
    void judge();                             // the factor by the solve that ends
    template <class T> bool factor_as(SpChol<T> &c, bool &ready);
    double factor_cost() const;               // in iterations

    const NonlinearProblem *prob_ = nullptr;
    const std::vector<char> *fixed_ = nullptr;
    FineMatrix A_;
    SpChol<float> f_;
    SpChol<double> d_;
    SpChol<float>::Work wf_;
    SpChol<double>::Work wd_;
    bool f_ready_ = false, d_ready_ = false; // symbolic part done for the pattern of A_
    bool dbl_ = false;                       // single precision was not enough for this part
    bool in_double_ = false;                 // the factor there is
    bool ok_ = false, have_ = false;         // allowed in this solve; there is a factor
    bool fresh_ = false;                     // ... of the current tangent
    bool can_ = false;                       // rescue() may factor the tangent of the last solve
    bool must_ = false;                      // a solve has failed without the factor
    bool again_ = false;                     // rescue() has just made it: the next solve is of the same tangent
    bool steady_ = false;                    // no change during this solve
    bool keep_ = false;                      // it may begin with a factor late, but one that is there stays
    bool correction_ = false;                // it only corrects the one before
    bool failed_ = false;                    // the current tangent is not positive definite
    bool given_up_ = false;                  // one that started by itself was not: only a solve that fails gets another
    const EquationRows *rows_ = nullptr;     // of this solve
    EquationRows rows_of_;                   // those of the factor
    EquationRows ordered_;                   // those of the ordering
    uint64_t bare_ = 0;                      // the pattern it was made from, without the springs
    EquationRows long_;                      // the long ones among them, then the directions of the springs under the bodies
    std::vector<double> spring_;             // stiffness of those, 0 for an equation
    std::vector<double> long_inv_;           // inverse of their dense system
    Vec long_r_;
    int fails_ = 0, off_ = 0;                // failures in a row; solves to leave out after them
    uint64_t pattern_ = 0;                   // the one that was analyzed
    std::vector<char> fixed_of_;             // supports of the factor
    double flops_ = 0.0;                     // of the factorization
    double entries_ = 0.0;                   // in it
    double least_ = -1.0;                    // least_cost(), once known in full
    struct Look;
    std::unique_ptr<Look> look_;             // until then: as far as it has got
    bool left_ = false;                      // leave() ended the last solve
    bool stay_ = false;                      // there was no factor after that: never again
    int spent_ = 0, longest_ = 0;            // iterations without a factor in earlier solves, all and the longest
    int n_apply_ = 0, n_other_ = 0;          // iterations of this solve with the factor, and without
    const Vec *q_ = nullptr;                // displacements of the tangent, the caller's
    Vec q_of_;                              // and those of the factor
    double far_ = 1e300;                     // the distance between them at which a factor was no use any more
    double distance() const;
    KrylovWorkspace *run_ = nullptr;
    bool now_ = false;                       // factor at the next call, the vectors of the solver are gone
    bool make_room();
    double rel0_ = 0.0, rel_min_ = 0.0;      // of this solve: first and smallest residual
    int last_ = 0;                           // iterations of the last solve without the factor, or up to it
    int solutions_ = 8;                      // with the factor in the last solve that began with one
    int n_solve_ = 0, n_new_ = 0;            // of this solve: solutions with the factor, and factorizations
    bool whole_ = false;                     // this solve began with a factor
    double balance_ = 0.0;                   // iterations lost with the factor since it last paid
    double bar_ = 0.0;                       // no factor before a solve has taken this many iterations without one
    double wrong_ = 1.0;                     // FS_NL_DIRECT_FORECAST: times the iterations to come, to try a wrong forecast
    double limit_ = 1.0;                     // FS_NL_DIRECT_AT: share of the factor's cost to iterate for
    bool on_ = true, force_ = false, trace_ = false;
};

} // namespace fs
