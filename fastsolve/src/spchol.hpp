// Multifrontal sparse Cholesky factorization A + shift I = L L^T of a symmetric positive definite matrix, for every system
// the solver factors itself. One factor object keeps its symbolic part: factor() again with new values on the same pattern
// costs the numeric part only. Ordering, factorization and solve run on a team of threads; the result does not depend on
// the number of threads.
//
// Written from the literature:
//   J. W. H. Liu, The role of elimination trees in sparse factorization, SIAM J. Matrix Anal. Appl. 11 (1990)
//   J. R. Gilbert, E. G. Ng, B. W. Peyton, An efficient algorithm to compute row and column counts for sparse
//     Cholesky factorization, SIAM J. Matrix Anal. Appl. 15 (1994)
//   E. G. Ng, B. W. Peyton, Block sparse Cholesky algorithms on advanced uniprocessor computers, SIAM J. Sci. Comput. 14 (1993)
//   C. Ashcraft, R. Grimes, The influence of relaxed supernode partitions on the multifrontal method, ACM TOMS 15 (1989)
//   I. S. Duff, J. K. Reid, The multifrontal solution of indefinite sparse symmetric linear equations, ACM TOMS 9 (1983)
//   A. Buttari, J. Langou, J. Kurzak, J. Dongarra, A class of parallel tiled linear algebra algorithms for multicore
//     architectures, Parallel Computing 35 (2009)
//   K. Goto, R. van de Geijn, Anatomy of high-performance matrix multiplication, ACM TOMS 34 (2008)
// The ordering is the nested dissection of spchol_order.hpp on the graph of the nodes.
#pragma once
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>
#include "fastsolve.hpp"
#include "spchol_team.hpp"

namespace fs {

// Columns of a lower triangle, or of a trapezoid, without the part above the diagonal: slabs of nb columns, each a column-major
// rectangle from the row of its first column on.
struct CholSlabs {
    int nb;
    std::ptrdiff_t l0; // leading dimension of the first slab
    std::ptrdiff_t ld(int j) const { return l0 - j / nb * nb; }
    std::ptrdiff_t at(int j) const // row 0 of column j; only rows from j / nb * nb on are there
    {
        const std::ptrdiff_t b = j / nb, h = b * nb;
        return h * l0 - h * (h - nb) / 2 + (j - h) * (l0 - h) - h;
    }
    size_t size(int k) const { return k ? (size_t)(at(k - 1) + l0) : 0; } // of k columns
};

// A processor beside the CPU that forms the update matrices of the large fronts of an SpChol<float>: -A A', A the rows of L below the
// front's own. Any thread may call; whatever fails throws a CholHelpError, which then comes out of factor().
struct CholHelpError : std::runtime_error { using std::runtime_error::runtime_error; };
struct CholHelp {
    int split = 0;    // analyze(): a front with many more columns than this becomes a chain of fronts, so that updates take the place of solves; 0: never
    double least = 0; // operations of an update that are worth it: w columns, m rows below, w m^2
    double enough = 0; // and of all these together: below, the helper is not asked at all
    virtual ~CholHelp() {}
    // A front of w columns with m rows below starts. The place of its work, -1: the CPU does it. next: the columns of the front that
    // takes over all its rows, 0: none. after: the place of the front before in such a chain if drop() kept it, or -1
    virtual int begin(int m, int w, const CholSlabs &own, int next, int after) = 0;
    // Its columns [c, c + k) of A are there, in slivers of mr rows, column after column; a stays until end()
    virtual void columns(int job, int c, int k, int mr, const float *a) = 0;
    // After all columns: waits. True: C = -A A' is there, in the slabs of begin(), the lower triangle. Else block by block with fetch()
    virtual bool end(int job, float *C) = 0;
    // The columns [c0, c1), rows [r0, r1) of it; 0 where the helper keeps them for the C of the next front of a chain
    virtual void fetch(int job, int c0, int c1, int r0, int r1, float *C) = 0;
    virtual bool drop(int job) = 0;          // C is taken. True: the job stays for the next front of the chain, which has to begin with it
    virtual void quiet() = 0;                // waits until no memory of the CPU is in use, and drops what has begun
};

template <class T> class SpChol {
public:
    SpChol() = default;
    SpChol(SpChol &&) = default;
    SpChol &operator=(SpChol &&) = default;

    // The pattern of the whole symmetric matrix (both triangles, diagonal included). Rows that follow each other with the
    // same columns (the unknowns of a node, up to 16) are ordered as one node. nnz() and flops() are known afterwards.
    void analyze(int n, const int *ptr, const int *col, CholTeam team = CholTeam::one, int nt = 1);
    // Values on that pattern. false: a pivot is not positive (or not a number), the matrix is not positive definite; or
    // an entry lies outside the pattern.
    bool factor(const int *ptr, const int *col, const double *val, double shift = 0, CholTeam team = CholTeam::one, int nt = 1);
    // The same for a matrix in blocks: nb nodes, node b with the rows first[b] .. first[b + 1] of any number, coupled with
    // the nodes bc[bp[b]] .. bc[bp[b + 1]]. Values: node by node, row by row, in the order of bc.
    void analyze(int nb, const int *first, const int *bp, const int *bc, CholTeam team = CholTeam::one, int nt = 1);
    bool factor(const int *first, const int *bp, const int *bc, const double *val, double shift = 0, CholTeam team = CholTeam::one, int nt = 1);
    bool factor(const int *first, const int *bp, const int *bc, const float *val, double shift = 0, CholTeam team = CholTeam::one, int nt = 1);
    // The same for values that are made when they are needed: rows(b, v, room) writes those of node b into v. Several threads
    // call it at once, each with its own room of nb ints. Usually once per node, never more often than twice per row.
    typedef std::function<void(int, double *, int *)> Rows;
    bool factor(const int *first, const int *bp, const int *bc, const Rows &rows, double shift = 0, CholTeam team = CholTeam::one, int nt = 1);

    // x = (A + shift I)^-1 b for nrhs columns, ldb and ldx entries apart (x may be b), U = float or double. The work space
    // belongs to the caller: solves with separate work spaces can run at the same time, each on one thread. A team works
    // inside one solve; up to 16 columns share one pass over L.
    typedef NoInitVec<T> Work;
    template <class U> void solve(int nrhs, const U *b, std::ptrdiff_t ldb, U *x, std::ptrdiff_t ldx, Work &w,
                                  CholTeam team = CholTeam::one, int nt = 1) const;
    // The same for columns that lie anywhere. look(first, k, norm2), if given, is called when the solve of the columns first ..
    // first + k is half done, with b' (A + shift I)^-1 b of each; false ends everything there, their x stay as they were.
    typedef std::function<bool(int first, int k, const double *norm2)> Look;
    template <class U> void solve_columns(int nrhs, const U *const *b, U *const *x, Work &w,
                                          CholTeam team = CholTeam::one, int nt = 1, const Look &look = {}) const;

    // The factor as it lies in memory, for a solve elsewhere: see the members of the same names below. x: L, nx numbers
    struct Fronts { int n, np, slab; const int *perm, *first, *rows, *ld, *par, *kp, *kids, *rel; const int64_t *rp, *xp; const T *x; size_t nx; };
    Fronts fronts() const { return {n, np, slab, perm.data(), first.data(), rows.data(), ld.data(), par.data(), kp.data(), kids.data(), rel.data(), rp.data(), xp.data(), lx(), (size_t)xp[(size_t)np]}; }
    int size() const { return n; }
    void helper(CholHelp *h) { help = h; } // for the calls of analyze() and factor() to come, until helper(nullptr); only for T = float
    size_t nnz() const { return (size_t)nnz_l; }    // entries of L
    size_t bytes() const;                           // values and index arrays
    double flops() const { return flops_l; }
    size_t peak() const { return xs.size() * sizeof(T) + peak_cb; } // bytes of L and of what the last factor() needed beside it

    // Per unknown (row of A) its pivot over its diagonal entry of A, after factor(): in (0, 1], close to 0 where the rest
    // of the structure hardly holds the unknown. After a failed factor() the pivot that was not positive is <= 0 and
    // bad_row() names its row; what was not reached holds 1.
    const std::vector<float> &pivots() const { return piv; }
    int bad_row() const { return bad_piv; }

    // The matrix is a part of a larger one: row i belongs to entry at[i] of the vectors of solve(), which leaves the other
    // entries alone. Holds until the next analyze().
    void embed(const std::vector<int> &at)
    {
        outside.resize(perm.size());
        for (size_t i = 0; i < perm.size(); i++) outside[i] = at[(size_t)perm[i]];
    }

private:
    int n = 0, np = 0;                // rows, fronts
    int64_t nnz_l = 0;
    double flops_l = 0;
    int max_rows = 0;
    int slab = 0;                     // columns of a slab
    std::vector<int> perm, iperm;     // column of L -> row of A and back
    std::vector<int> outside;         // column of L -> entry of the vectors of solve(); empty: perm
    // A front is a supernode with its w columns and m rows below them; fronts are numbered in postorder.
    std::vector<int> first;           // [np + 1] first column
    std::vector<int64_t> rp;          // [np + 1] a front's rows in `rows`: its own columns, then the rows below
    NoInitVec<int> rows;
    std::vector<int64_t> xp;          // [np + 1] a front's columns of L in x, in slabs()
    std::vector<int> ld;              // [np] leading dimension of the first slab: a few rows of zeros behind the last one
    std::vector<int> par;             // [np] parent, -1: a root
    std::vector<int> kp, kids;        // children of a front: kids[kp[s], kp[s + 1])
    std::vector<int> rel;             // row k below front s is row rel[rp[s] - first[s] + k] of the parent's front
    std::vector<double> prio;         // [np] work from the front up to its root
    std::vector<int> tree_lo, tree_hi; // independent subtrees (ranges of fronts); a thread factors one alone
    std::vector<int> top;              // the fronts above them, ascending
    std::vector<int64_t> cb_at;        // [np] place of a front's update matrix in the work space of its subtree
    std::vector<int64_t> arena_of;     // size of the work space of each subtree
    std::vector<int> seq, rank;        // [np] the order of the fronts that needs the least room, and a front's place in it
    size_t peak_cb = 0;
    std::vector<int> by_size;          // solves: the subtrees, the largest first
    std::vector<int64_t> zp;           // [np] solves: place of what a front adds to the rows below it; -1 - place: in the room of the thread
    int64_t z_shared = 0, z_own = 0;   // rows of the common room and of a thread's
    NoInitVec<T> xs;                   // L from the first aligned entry on, lx(); the diagonal holds 1 / L(j, j)
    std::vector<float> piv;
    int bad_piv = -1;
    CholHelp *help = nullptr;
    bool helped = false;               // analyze() found enough work for it
    std::vector<char> goes_on;         // [fronts] 1: the next one is a piece of the same front, split for the helper; or empty

    std::vector<int64_t> vb;           // matrix in blocks: [blocks + 1] first value of a block row
    std::vector<int> block_of;         // [n] the block of a row; empty: the matrix comes in single entries

    struct Local;
    struct Tiles;
    struct Values { const int *bs, *ptr, *col; const double *val; double shift; const float *single; const Rows *rows; }; // bs: null for single entries; single, rows: values in blocks, instead of val
    void symbolic(int nb, const int *bs, const int *bp, const int *bc, CholTeam team, int nt);
    bool numeric(const Values &A, CholTeam team, int nt);
    void schedule();
    void plan_solve();
    T *lx() const { return (T *)(((uintptr_t)xs.data() + 63) & ~(uintptr_t)63); }
    CholSlabs slabs(int s) const { return {slab, ld[(size_t)s]}; }
    int width(int s) const { return first[(size_t)s + 1] - first[(size_t)s]; }
    int height(int s) const { return (int)(rp[(size_t)s + 1] - rp[(size_t)s]); }
    const int *rel_of(int s) const { return rel.data() + (rp[(size_t)s] - first[(size_t)s]); }
    void clear(int s, int c0, int c1) const;
    bool assemble(int s, int c0, int c1, const Values &A, Local &w);
    void extend_add(int q, int s, int c0, int c1, int r0, int r1, const T *from, T *cb, Local &w, bool shared = false) const;
    int triangle(int s, int c0, int w, bool shared, Local &t);
    int front(int s, Local &w);
    template <class Kid> void update_matrix(int s, T *cb, Local &w, Kid &&kid) const;
    void pivots_of(int s, int c0, int c1);
    template <class O, class Half> bool sweep(T *y, T *zc, T *zt, std::ptrdiff_t lzt, std::ptrdiff_t la, int me, int nt, SpinBarrier &bar, std::atomic<int> &next, Half &&half) const;
};

// A = A^-1 for a dense symmetric positive definite matrix (n x n, both triangles filled on return, the lower one read).
// false: not positive definite, A is destroyed.
template <class T> bool spd_invert(int n, T *A);

} // namespace fs
