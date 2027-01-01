// Direct solver for the coarsest level of the multigrid: A = L D U without pivoting, in the envelope of A (row i of L and
// column i of U are full from the first entry of row or column i on). The rows are put in reverse Cuthill-McKee order
// first, which keeps the envelope small. A may be unsymmetric or indefinite; a zero pivot throws.
//
// Written from the literature:
//   A. George, J. W. H. Liu, Computer Solution of Large Sparse Positive Definite Systems, Prentice-Hall (1981), ch. 4
//   E. Cuthill, J. McKee, Reducing the bandwidth of sparse symmetric matrices, Proc. 24th ACM National Conference (1969)
#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace fs {

template <class T> class CoarseLu {
public:
    static size_t coarse_enough() { return 3000; }

    // A: nrows, ptr, col, val (rows in compressed form)
    template <class M> explicit CoarseLu(const M &A) : n((int)A.nrows), row(order(A)), at((size_t)n + 1, 0), d((size_t)n), y((size_t)n)
    {
        std::vector<int> pos((size_t)n), lo((size_t)n); // new place of a row; first entry of row and column i
        for (int i = 0; i < n; i++) pos[(size_t)row[i]] = lo[i] = i;
        each(A, pos, [&](int i, int j, T) { int &l = lo[std::max(i, j)]; l = std::min(l, std::min(i, j)); });
        for (int i = 0; i < n; i++) at[i + 1] = at[i] + (i - lo[i]);
        L.assign((size_t)at[n], T(0));
        U.assign((size_t)at[n], T(0));
        each(A, pos, [&](int i, int j, T v) {
            if (i == j) d[i] += v;
            else if (i > j) L[at[i] + j - lo[i]] += v;
            else U[at[j] + i - lo[j]] += v;
        });
        for (int i = 0; i < n; i++) {
            T *l = L.data() + at[i], *u = U.data() + at[i];
            for (int j = lo[i]; j < i; j++) {
                const int k = std::max(lo[i], lo[j]); // both envelopes have the entries k .. j
                l[j - lo[i]] -= dot(l + (k - lo[i]), U.data() + at[j] + (k - lo[j]), j - k);
                u[j - lo[i]] -= dot(u + (k - lo[i]), L.data() + at[j] + (k - lo[j]), j - k);
                l[j - lo[i]] *= d[j];
            }
            d[i] -= dot(l, u, i - lo[i]);
            if (!(d[i] < 0 || d[i] > 0)) throw std::runtime_error("the coarse matrix has a zero pivot");
            d[i] = T(1) / d[i];
        }
    }

    template <class B, class X> void operator()(const B &b, X &x) const // x = A^-1 b; one call at a time
    {
        for (int i = 0; i < n; i++) {
            const int w = (int)(at[i + 1] - at[i]);
            y[i] = b[row[i]] - dot(L.data() + at[i], y.data() + (i - w), w);
        }
        for (int i = n - 1; i >= 0; i--) {
            const int w = (int)(at[i + 1] - at[i]);
            const T v = y[i] *= d[i], *u = U.data() + at[i];
            T *z = y.data() + (i - w);
            for (int k = 0; k < w; k++) z[k] -= u[k] * v;
        }
        for (int i = 0; i < n; i++) x[row[i]] = y[i];
    }

    size_t bytes() const { return (L.size() + U.size() + d.size() + y.size()) * sizeof(T) + at.size() * sizeof(at[0]) + row.size() * sizeof(int); }

private:
    int n;
    std::vector<int> row;           // the row of A in place i
    std::vector<std::ptrdiff_t> at; // [n + 1] start of row i of L and of column i of U
    std::vector<T> L, U, d;         // L with ones on its diagonal; d: 1 / pivot
    mutable std::vector<T> y;

    static T dot(const T *a, const T *b, int k)
    {
        T s = 0;
#pragma omp simd reduction(+ : s)
        for (int i = 0; i < k; i++) s += a[i] * b[i];
        return s;
    }

    template <class M, class F> void each(const M &A, const std::vector<int> &pos, F &&f) const
    {
        for (int r = 0; r < n; r++)
            for (auto p = A.ptr[r]; p < A.ptr[r + 1]; p++) f(pos[(size_t)r], pos[(size_t)A.col[p]], (T)A.val[p]);
    }

    template <class M> static std::vector<int> order(const M &A)
    {
        const int n = (int)A.nrows;
        auto degree = [&](int r) { return A.ptr[r + 1] - A.ptr[r]; };
        std::vector<int> out, near, mark((size_t)n, 0), by((size_t)n);
        out.reserve((size_t)n);
        int pass = 0;
        // Appends the rows that hang together with r to out, level by level, rows of low degree first. The start of the last level
        auto walk = [&](int r, int &levels) {
            pass++;
            size_t from = out.size(), last = from;
            out.push_back(r);
            mark[(size_t)r] = pass;
            for (levels = 0; from < out.size(); levels++) {
                const size_t to = out.size();
                last = from;
                for (; from < to; from++) {
                    near.clear();
                    for (auto p = A.ptr[out[from]]; p < A.ptr[out[from] + 1]; p++) {
                        const int c = (int)A.col[p];
                        if (mark[(size_t)c] != pass && mark[(size_t)c] >= 0) { mark[(size_t)c] = pass; near.push_back(c); }
                    }
                    std::stable_sort(near.begin(), near.end(), [&](int a, int b) { return degree(a) < degree(b); });
                    out.insert(out.end(), near.begin(), near.end());
                }
            }
            return last;
        };
        for (int i = 0; i < n; i++) by[(size_t)i] = i;
        std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return degree(a) < degree(b); });
        for (int r : by) while (mark[(size_t)r] >= 0) { // once, if the pattern is symmetric
            const size_t start = out.size();
            int levels = 0, more = 0;
            size_t last = walk(r, levels);
            for (;;) { // a start farther out gives more and smaller levels
                const int far = *std::min_element(out.begin() + (std::ptrdiff_t)last, out.end(), [&](int a, int b) { return degree(a) < degree(b); });
                out.resize(start);
                last = walk(far, more);
                if (more <= levels) break;
                levels = more;
            }
            for (size_t k = start; k < out.size(); k++) mark[(size_t)out[k]] = -1;
        }
        std::reverse(out.begin(), out.end());
        return out;
    }
};

} // namespace fs
