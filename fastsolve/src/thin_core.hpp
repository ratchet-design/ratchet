// What the thin elements (shells, beams) share: linear conditions between unknowns, the reduced matrix of a list of small
// element matrices, its direct solution, and the lowest eigenpairs of a matrix pencil.
#pragma once
#include "fastsolve.hpp"
#include "spchol.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace fs::thin {

// With FS_THIN_TIMES set: prints the milliseconds since the last lap under this name, and the current and peak memory in MB.
void lap(const char *what);

using Row = std::vector<std::pair<int, double>>; // sum of coefficient * unknown

// Linear conditions sum a_i u_i = b on n unknowns, eliminated one after the other: u = T q + u0 with free unknowns q.
class Conditions {
public:
    explicit Conditions(int n_) : n(n_), made_(n_, -1) {}
    void define(int i, Row r, double b = 0); // u_i = r + b; u_i and the unknowns of r are free
    // prefer: the unknown to express by the others when its coefficient allows it, -1 = the largest.
    // what: the words of the error for a condition that contradicts the ones before it.
    void add(const Row &r, double b, int prefer, const std::string &what);
    void finish();

    bool free(int i) const { return made_[(size_t)i] < 0; }
    Row reduce(const Row &r, double &b) const; // the same sum in free unknowns, b moves by the known part
    void expand(const double *q, double *u, bool offset = true) const; // u = T q (+ u0)
    void gather(const double *f, double *fq) const;                    // fq = T' f

    int n = 0, nq = 0;
    // after finish(): the terms of u_i are ptr[i] .. ptr[i + 1] of (col, val)
    std::vector<int> ptr, col, free_of; // free_of: free unknown -> its place in u
    Vec val, u0;
    bool same_matrix(const Conditions &o) const { return n == o.n && nq == o.nq && ptr == o.ptr && col == o.col && val == o.val; }

private:
    struct Made { int i; Row r; double b; };
    std::vector<int> made_; // -1 = free, else its place in list_
    std::vector<Made> list_;
};

// Elements as lists of unknowns; matrix(e, K) fills the square matrix of element e, row by row, which is zero before.
// Only the part on and above the diagonal counts.
struct Elements {
    std::vector<int> ptr{0}, dof;
    int count() const { return (int)ptr.size() - 1; }
    int size(int e) const { return ptr[(size_t)e + 1] - ptr[(size_t)e]; }
    const int *dofs(int e) const { return dof.data() + ptr[(size_t)e]; }
    void add(const int *d, int nd) { dof.insert(dof.end(), d, d + nd); ptr.push_back((int)dof.size()); }
};
using ElementMatrix = std::function<void(int, double *)>;
// f += K_e x without the matrix, for one vector or for 8 whose values of an unknown lie side by side; false: not for this element
using ElementTimes = std::function<bool(int, const double *, double *, int)>;
void add_times(double *K, int nd, const double *x, double *f, int k); // the same with K, known on and above its diagonal and filled below it

// Sparse symmetric matrix, both triangles, columns sorted. In blocks (first, bp, bc below) `col` stays empty.
struct Sym {
    int n = 0;
    std::vector<int> ptr;
    size_t nnz() const { return ptr.empty() ? 0 : (size_t)ptr.back(); }
    NoInitVec<int> col;
    NoInitVec<double> val;
    // From reduced_pattern(): blocks of unknowns that follow each other and have the same columns, first[b] .. first[b + 1];
    // the blocks bc in the columns of block b, bp[b] .. bp[b + 1], and where each begins in a row; the blocks of element e;
    // the block of an unknown; the order in which the elements are added; the elements re of block b, rp[b] .. rp[b + 1].
    std::vector<int> first, bp, bc, bo, ep, eb, block, order, rp, re;
    bool half = false; // the rows of a block begin with the block itself: what comes before it is only in the other block's rows
    void apply(const double *x, double *y) const;
    void apply(const double *x, double *y, int k) const; // k vectors, one after the other in memory
};
// The matrix of these values on the pattern of A without its zeros. A mass or a geometric stiffness couples each direction
// with itself only, all three with the same numbers: such rows x, y, z are kept as one, a ninth of the entries of A.
struct Slim {
    int n = 0;
    std::vector<int> row;       // where the groups of rows begin, n at the end: three rows with the entries of one, or one row
    std::vector<int> ptr;       // the entries of a group
    NoInitVec<int> col;         // of its first row; the next rows have the columns that follow
    NoInitVec<double> val;
    void apply(const double *x, double *y, int k) const; // k vectors, one after the other in memory
};

void reduced_pattern(const Elements &el, const Conditions &c, Sym &A);
void reduced_values(const Elements &el, const Conditions &c, const ElementMatrix &matrix, const Sym &pattern, NoInitVec<double> &val);
// The same values block by block, for whoever needs them once and one after the other. An element's matrix is made when the first
// of its blocks is asked for and let go after the last one: in the order of a factorization few are held at a time. Several
// threads may ask at once.
class ElementRows {
public:
    ElementRows(const Elements &el, const Conditions &c, const ElementMatrix &matrix, const Sym &pattern);
    void row(int b, double *v); // the rows of block b, as reduced_values() would put them
private:
    enum { LOCKS = 256 };
    struct Held { std::unique_ptr<double[]> P; int left = 0; }; // the lower triangle in the order of the blocks; blocks still to come
    static size_t packed(int i, int j) { return (size_t)i * (size_t)(i + 1) / 2 + (size_t)j; } // place of row i, column j <= i
    void make(int e, double *P) const;
    const Elements &el;
    const Conditions &c;
    const ElementMatrix &matrix;
    const Sym &A;
    std::vector<Held> held;
    std::unique_ptr<std::mutex[]> locks;
};
// Its matrix without zeros, and its product with k vectors, y = T' K T x, neither with the whole matrix in memory
Slim element_slim(const Elements &el, const Conditions &c, const ElementMatrix &matrix, const Sym &pattern);
void element_times(const Elements &el, const Conditions &c, const ElementMatrix &matrix, const ElementTimes &quick, const double *x, double *y, int k);
// f = sum over the elements (or some of them) of K_e u, all unknowns
void element_forces(const Elements &el, const ElementMatrix &matrix, const Vec &u, Vec &f, const std::vector<int> *some = nullptr);

// Half of the matrix, the blocks on and above the diagonal: small beside a factor, and a product by elements takes ten times as long
struct HalfMatrix {
    explicit HalfMatrix(const Sym &A); // the pattern; reduced_values(.., A, K) gives the values
    void times(const double *x, double *y, int k) const; // Y = A X for k columns, one call at a time
    void row(const Sym &whole, int b, double *v) const;  // block row b of all of it, as SpChol::Rows wants it
    Sym A;
    NoInitVec<double> K;
private:
    mutable std::vector<Vec> sums_; // times(): what every thread adds
};

// Direct solution of A x = b with refinement. Errors are measured in the unknowns that make the diagonal of A one ("the
// scaled matrix").
class Direct {
public:
    bool single = false; // the factor in single precision, for solve_rough() in an iteration that works in double. Set before analyze()
    size_t analyze(const Sym &A); // the number of values its factor will hold. factor() does it when nobody did
    // false: A is not positive definite. A and val must stay where they are as long as solve() is called
    bool factor(const Sym &A, const NoInitVec<double> &val);
    // A in blocks, its values asked for block by block and never held (SpChol::Rows): solve_rough() and weakest() alone work then
    bool factor(const Sym &A, const SpChol<double>::Rows &rows);
    // A in blocks from the elements, never held as a whole: each product with A goes through the elements again. el, c and what
    // matrix looks at must stay where they are as long as solve() is called. quick: the same products where an element has
    // a shorter way than its matrix
    bool factor(const Sym &A, const Elements &el, const Conditions &c, const ElementMatrix &matrix, const ElementTimes &quick = {});
    // for solve_low(): the factor of A with `more` on its diagonal, and half of A, kept for the products
    bool factor_low(const Sym &A, const Elements &el, const Conditions &c, const ElementMatrix &matrix, const Vec &more);
    // with refinement until a correction is smaller than `enough` times the solution, or no longer shrinks; weak: gives
    // weakest() too, for little more than one solve when it is not small
    void solve(const double *b, double *x, int nrhs = 1, double enough = 1e-9, double *weak = nullptr);
    // for the many solves of an eigenvalue search: no refinement once a solve has shown that this factor does without
    void solve_quick(const double *b, double *x, int nrhs);
    // once through the factor, for a caller that refines with an operator of its own; weak as in solve()
    void solve_rough(const double *b, double *x, int nrhs, double *weak = nullptr);
    double last_error = 0; // the last correction of the last solve, relative to the solution. The residual says little here:
                           // of a thin shell bending gives a load many digits below the size of K x
    double flops() const { return single ? low_.flops() : chol_.flops(); }
    size_t entries() const { return single ? low_.nnz() : chol_.nnz(); }
    // what the first refinement would still change of a solution, relative to it: how far the factor alone is off
    double slack();
    // A x = b for one column with a rough factor, or that of a matrix near A, as preconditioner of conjugate gradients with A, until
    // the error is smaller than `enough` times the solution, both in the energy norm. false: too many steps, or a motion without
    // stiffness. enough_left(r), when given, must agree to the residual r it ends with
    bool solve_low(const double *b, double *x, double enough, const std::function<bool(const double *)> &enough_left = {});
    int low_steps = 0; // of the last solve_low()
    void times(const double *x, double *y, int k = 1) const; // Y = A X for k columns
    double weakest(); // the smallest eigenvalue of the scaled matrix, estimated: about 1e-16 when a motion has no stiffness
    double stretch(const double *b, const double *x, int nrhs) const; // x = A^-1 b: 1 / this is no less than weakest()
    void signs(double *b) const;            // the right side of random signs that weakest() and slack() ask with
    double length(const double *x) const;   // the size of a solution in the unknowns of the scaled matrix

private:
    void back(int nrhs, const double *b, double *x); // with the factor alone
    bool mixed_ = false; // solve_quick() has tried a combination of the columns
    void back_with_signs(int nrhs, const double *b, Vec &y, double &weak); // y: a column more than b
    const Sym *a_ = nullptr;
    const NoInitVec<double> *v_ = nullptr; // null: times_ has the products
    std::function<void(const double *, double *, int)> times_;
    Vec d_;           // 1 / root of the diagonal
    double gain_ = 0; // how much longer the solution for a random vector is than the vector, 0: not known yet
    SpChol<double> chol_;
    SpChol<double>::Work w_;
    SpChol<float> low_; // used instead when `single`
    SpChol<float>::Work wl_;
    double proved_ = 1.0; // the first correction of an earlier solve with this factor
    bool analyzed_ = false, low_done_ = false; // low_done_: the analysis was for low_
    int an_ = 0;
};

// A sparse matrix by rows
struct SparseRows {
    std::vector<int> ptr{0}, col;
    NoInitVec<float> val;
};
// T' K T x = b by conjugate gradients, for thin parts whose elements are about as wide as they are thick. The preconditioner is
// one symmetric cycle: the blocks of the matrix, a direct solution on the unknowns that stay when some are interpolated from
// the others, the blocks again. The coarse matrix is made of the same element matrices, its factor is in single precision.
//   W. L. Briggs, V. E. Henson, S. F. McCormick, A Multigrid Tutorial, 2nd ed., SIAM (2000)
class TwoLevel {
public:
    // from(i, row): the unknown i of c as a sum over those that stay; empty when it stays itself. Several threads ask at once.
    TwoLevel(const Elements &el, const Conditions &c, const Sym &A, const ElementMatrix &matrix, const std::function<void(int, Row &)> &from);
    TwoLevel(const TwoLevel &) = delete;
    bool good = false; // both the blocks and the coarse matrix are positive definite
    // Until the error is smaller than `enough` times the solution, both in the energy norm. The first call also solves for a
    // vector of random signs: a motion without stiffness would not let that one converge. false: too many steps, or such a motion
    // enough_left(r), when given, must agree to the residual r it ends with
    bool solve(const double *b, double *x, double enough, const std::function<bool(const double *)> &enough_left = {});
    double last_error = 0;
    int steps = 0; // of the last solve
    size_t entries() const { return coarse_.entries(); }
    int coarse() const { return Ac_.n; }

private:
    enum { MOST = 25 };
    void cycle(const double *r, double *z, int k);
    void smooth(const double *r, double *z, int k) const; // z += 0.5 * inverse blocks * r: the blocks alone have eigenvalues up to about 3
    HalfMatrix H_;           // T' K T
    SparseRows P_, R_;            // free unknowns from coarse ones, and transposed
    Elements few_;           // the elements on the coarse unknowns
    Conditions all_{0};      // which are all free
    Sym Ac_;
    Direct coarse_;
    std::vector<size_t> at_; // of the inverse of a block
    NoInitVec<float> inv_;
    Vec signs_;              // roots of the diagonal with random signs
    Vec f_, rc_, xc_;
};

// The eigenpairs G x = theta A x with the largest theta (both_signs: the largest |theta|), A positive definite: block
// Lanczos in the inner product of A with full orthogonalization.
//   G. H. Golub, R. Underwood, The block Lanczos method for computing eigenvalues, Mathematical Software III (1977)
//   R. G. Grimes, J. G. Lewis, H. D. Simon, A shifted block Lanczos algorithm for solving sparse symmetric generalized
//     eigenproblems, SIAM J. Matrix Anal. Appl. 15 (1994)
struct Pencil {
    int n = 0;
    std::function<void(const double *, double *, int)> G;       // Y = G X for some columns
    std::function<void(const double *, double *, int)> solve_A; // X = A^-1 B for some columns
    std::function<void(const double *, double *, int)> solve_fine; // the same with more care, for the last step; empty: solve_A
    // Y = A X. Set: solve_A may be rough (a factor in single precision), and the pairs of the search are corrected at the end
    // until what is left of the errors of the shapes is about `tol`
    std::function<void(const double *, double *, int)> A;
    std::function<void(const double *)> soft; // told once, early, of a first vector whose theta is far above all others; may throw
    bool definite = false; // x' G x is never negative, as with a mass: the basis is then kept once, not also its product with A
    int block = 0;                                             // columns of a step, 0 = by the number of pairs
};
struct Pairs {
    Vec theta;             // sorted, the largest (in size) first
    std::vector<Vec> x;    // x' A x = 1
    Vec res;               // |A^-1 G x / theta - x| / |x|
    int steps = 0;
    int polish = 0;        // steps of inverse iteration at the end
    double noise = 0;      // error of the solves, relative to the largest theta
    bool complete = false; // all that were asked for have converged
};
Pairs largest_pairs(const Pencil &p, int count, bool both_signs, double tol, int max_dim);

} // namespace fs::thin
