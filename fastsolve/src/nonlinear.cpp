// Outer Newton-Raphson + adaptive load-stepping engine with:
// - Exact linearized Dirichlet lifting (-K_{T,fb} * du_bc on RHS, zero boundary-layer distortion)
// - Fast NlPmg preconditioner: 3x3 node-block Jacobi + float32 8-wide AVX2 V-cycle smoother +
//   direct BSR3 coarse tangent with OrderedAmg::refresh_bsr() (and CSR refresh fallback)
// - Zero-latency spin-team parallel vector loops
#include "nonlinear.hpp"
#include "nl_reduced.hpp"
#include "nl_coarse_factor.hpp"
#include "nl_direct.hpp"
#include "nl_gpu.hpp"
#include "gpu_size.hpp"
#include "nl_timebasis.hpp"
#include "loose.hpp"
#include "memtrack.hpp"
#include "spchol.hpp"
#include "spin.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <omp.h>

#include <Eigen/Dense>

namespace fs {
std::unique_ptr<NlGpuSolver> (*nl_gpu_factory)() = nullptr;
bool (*nl_gpu_ready)(bool wait) = nullptr;
namespace {

inline double now_sec()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class F> inline void nl_vfor(std::ptrdiff_t n, F &&f)
{
    if (fsspin::threads() > 1 && n >= 4096) {
        auto g = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) f(i); };
        fsspin::prange(n, g);
        return;
    }
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++) f(i);
}

// Solves (C C^T) y = g for sparse rows C, each row scaled to length 1. A dof that many rows share (the reference node of a
// plane that stays plane) would fill C C^T, so the few of those go into a low-rank part S and only the rest is factored:
// C C^T = G0 + S S^T, (G0 + S S^T)^-1 = G0^-1 - W (I + S^T W)^-1 W^T with W = G0^-1 S (Sherman-Morrison-Woodbury).
struct NlGram {
    typedef std::vector<std::vector<std::pair<int, double>>> Rows;
    int m = 0, k = 0;
    Vec scale;                 // 1 / length of a row, 0 for a row without a free term
    SpChol<double> G0;
    mutable SpChol<double>::Work work;
    std::vector<int> inv_ptr, inv_col;  // G0^-1, scaled, when G0 falls apart into small blocks (rows without common dofs)
    Vec inv;
    mutable Eigen::VectorXd by;
    Eigen::MatrixXd S, W;
    Eigen::LLT<Eigen::MatrixXd> cap;
    std::vector<int> ptr, cols;         // G0, scaled
    Vec val;
    Eigen::MatrixXd G;                  // the whole matrix, scaled, when it is not split
    Eigen::LLT<Eigen::MatrixXd> dense;
    // Rows that repeat or add up to each other make the matrix singular, but the systems stay solvable: g = C r. Then
    // (G + shift I) y = g with two corrections by the remaining residual (the proximal point iteration) gives C^T y to
    // rounding: what is left of y in the kernel of G is in the kernel of C^T.
    double shift = 0.0;
    bool sparse = false;

    void solve(Eigen::VectorXd &y) const // g in, y out
    {
        for (int i = 0; i < m; i++) y[i] *= scale[(size_t)i];
        solve_scaled(y);
        for (int i = 0; i < m; i++) y[i] *= scale[(size_t)i];
    }
    void solve_scaled(Eigen::VectorXd &y) const
    {
        if (shift == 0.0) { solve_once(y); return; }
        const Eigen::VectorXd g = y;
        solve_once(y);
        for (int it = 0; it < 2; it++) {
            Eigen::VectorXd r = g - times(y);
            solve_once(r);
            y += r;
        }
    }
    void solve_once(Eigen::VectorXd &y) const // with the shift
    {
        if (!sparse) { y = dense.solve(y).eval(); return; }
        if (!inv_ptr.empty()) {
            by.resize(m);
            nl_vfor(m, [&](std::ptrdiff_t i) {
                double s = 0.0;
                for (int p = inv_ptr[(size_t)i]; p < inv_ptr[(size_t)i + 1]; p++) s += inv[(size_t)p] * y[inv_col[(size_t)p]];
                by[i] = s;
            });
            y.swap(by);
        } else {
            G0.solve(1, y.data(), m, y.data(), m, work);
        }
        if (k > 0) y.noalias() -= W * cap.solve(S.transpose() * y).eval();
    }
    Eigen::VectorXd times(const Eigen::VectorXd &y) const // without it
    {
        if (!sparse) return G * y;
        Eigen::VectorXd r = Eigen::VectorXd::Zero(m);
        for (int i = 0; i < m; i++)
            for (int p = ptr[(size_t)i]; p < ptr[(size_t)i + 1]; p++) r[i] += val[(size_t)p] * y[cols[(size_t)p]];
        if (k > 0) r += S * (S.transpose() * y);
        return r;
    }

    bool compute(const Rows &C, size_t n)
    {
        m = (int)C.size();
        sparse = false;
        if (m == 0) return false;
        shift = 0.0;
        G.resize(0, 0);
        sparse = true;
        sparse = factor_sparse(C, n);
        if (const char *e = std::getenv("FS_NL_TRACE"); e && std::atoi(e) > 0)
            std::fprintf(stderr, "  [EQ] %d rows, %s, %d shared dofs, shift %.0e\n", m, !sparse ? "dense" : inv_ptr.empty() ? "sparse" : "blocks", k, shift);
        if (sparse) return true;
        G = Eigen::MatrixXd::Zero(m, m);
        Vec w(n, 0.0);
        for (int i = 0; i < m; i++) {
            for (const auto &t : C[(size_t)i]) w[(size_t)t.first] += t.second;
            for (int j = i; j < m; j++) {
                double s = 0.0;
                for (const auto &t : C[(size_t)j]) s += t.second * w[(size_t)t.first];
                G(i, j) = G(j, i) = s * scale[(size_t)i] * scale[(size_t)j];
            }
            for (const auto &t : C[(size_t)i]) w[(size_t)t.first] = 0.0;
        }
        shift = tiny;
        dense.compute(G + shift * Eigen::MatrixXd::Identity(m, m));
        return dense.info() == Eigen::Success;
    }

private:
    static constexpr double tiny = 1e-10; // of a row's length squared
    bool factor_sparse(const Rows &C, size_t n)
    {
        scale.assign((size_t)m, 0.0);
        std::vector<std::vector<std::pair<int, double>>> R((size_t)m); // scaled, one term per dof
        std::vector<int> count(n, 0);
        for (size_t i = 0; i < (size_t)m; i++) {
            auto &r = R[i];
            r = C[i];
            std::sort(r.begin(), r.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            size_t w = 0;
            for (size_t j = 0; j < r.size(); j++) {
                if (w > 0 && r[w - 1].first == r[j].first) r[w - 1].second += r[j].second;
                else r[w++] = r[j];
            }
            r.resize(w);
            double s = 0.0;
            for (const auto &t : r) s += t.second * t.second;
            if (s > 0.0) scale[i] = 1.0 / std::sqrt(s);
            for (auto &t : r) { t.second *= scale[i]; count[(size_t)t.first]++; }
        }
        std::vector<std::pair<int, int>> many; // (rows that hold it, dof)
        for (size_t d = 0; d < n; d++) if (count[d] > 16) many.emplace_back(count[d], (int)d);
        std::sort(many.begin(), many.end(), std::greater<>());
        if (many.size() > 64) many.resize(64);
        k = (int)many.size();
        std::vector<int> &col = count; // from here on: -1 - column of S, or the place in `of`
        std::fill(col.begin(), col.end(), 0);
        for (int j = 0; j < k; j++) col[(size_t)many[(size_t)j].second] = -1 - j;
        S = Eigen::MatrixXd::Zero(m, k);
        std::vector<std::vector<std::pair<int, double>>> of(1); // dof -> rows
        for (int i = 0; i < m; i++)
            for (const auto &t : R[(size_t)i]) {
                int &c = col[(size_t)t.first];
                if (c < 0) { S(i, -1 - c) = t.second; continue; }
                if (c == 0) { c = (int)of.size(); of.emplace_back(); }
                of[(size_t)c].emplace_back(i, t.second);
            }
        ptr.assign(1, 0); cols.clear(); val.clear();
        Vec w((size_t)m, 0.0);
        std::vector<int> seen((size_t)m, -1), row;
        bool lone = false; // then G0 alone is singular
        for (int i = 0; i < m; i++) {
            row.assign(1, i);
            seen[(size_t)i] = i;
            if (scale[(size_t)i] == 0.0) w[(size_t)i] = 1.0; // nothing of it is free: y = 0 by the scale
            for (const auto &t : R[(size_t)i]) {
                const int c = col[(size_t)t.first];
                if (c <= 0) continue;
                for (const auto &[j, v] : of[(size_t)c]) {
                    if (seen[(size_t)j] != i) { seen[(size_t)j] = i; row.push_back(j); }
                    w[(size_t)j] += t.second * v;
                }
            }
            if (scale[(size_t)i] != 0.0 && !(w[(size_t)i] > 1e-6)) lone = true; // only shared dofs in this row
            std::sort(row.begin(), row.end());
            for (int j : row) { cols.push_back(j); val.push_back(w[(size_t)j]); w[(size_t)j] = 0.0; }
            ptr.push_back((int)cols.size());
        }
        if (!small_blocks()) G0.analyze(m, ptr.data(), cols.data());
        if (!lone && factor_shifted(0.0)) return true;
        return factor_shifted(tiny);
    }

    // The blocks of G0, when none has more than BLOCK rows: the pattern of the inverse. For blocks of a few rows a product
    // with the inverse takes a small part of the time of the two triangular solves.
    static constexpr int BLOCK = 12;
    bool small_blocks()
    {
        inv_ptr.clear(); inv_col.clear();
        std::vector<int> block((size_t)m, -1), rows;
        std::vector<std::pair<int, int>> range((size_t)m); // of a row's block in `rows`
        for (int i = 0; i < m; i++) {
            if (block[(size_t)i] >= 0) continue;
            const int from = (int)rows.size();
            rows.push_back(i); block[(size_t)i] = i;
            for (size_t a = (size_t)from; a < rows.size(); a++)
                for (int p = ptr[(size_t)rows[a]]; p < ptr[(size_t)rows[a] + 1]; p++) {
                    const int j = cols[(size_t)p];
                    if (block[(size_t)j] < 0) { block[(size_t)j] = i; rows.push_back(j); }
                }
            const int to = (int)rows.size();
            if (to - from > BLOCK) return false;
            std::sort(rows.begin() + from, rows.end());
            for (int a = from; a < to; a++) range[(size_t)rows[(size_t)a]] = {from, to};
        }
        inv_ptr.assign(1, 0);
        for (int i = 0; i < m; i++) {
            const auto [from, to] = range[(size_t)i];
            inv_col.insert(inv_col.end(), rows.begin() + from, rows.begin() + to);
            inv_ptr.push_back((int)inv_col.size());
        }
        return true;
    }

    bool invert_blocks()
    {
        inv.assign(inv_col.size(), 0.0);
        for (int i = 0; i < m; i++) {
            const int from = inv_ptr[(size_t)i], b = inv_ptr[(size_t)i + 1] - from;
            const int *id = inv_col.data() + from;
            if (id[0] != i) continue; // done with the first row of the block
            Eigen::MatrixXd B = Eigen::MatrixXd::Zero(b, b);
            for (int r = 0; r < b; r++) {
                for (int p = ptr[(size_t)id[r]]; p < ptr[(size_t)id[r] + 1]; p++)
                    B(r, std::lower_bound(id, id + b, cols[(size_t)p]) - id) = val[(size_t)p];
                B(r, r) += shift;
            }
            const Eigen::LLT<Eigen::MatrixXd> f(B);
            if (f.info() != Eigen::Success) return false;
            B = f.solve(Eigen::MatrixXd::Identity(b, b));
            for (int r = 0; r < b; r++)
                for (int c = 0; c < b; c++) inv[(size_t)(inv_ptr[(size_t)id[r]] + c)] = 0.5 * (B(r, c) + B(c, r));
        }
        return true;
    }

    bool factor_shifted(double add)
    {
        shift = add;
        const bool blocks = !inv_ptr.empty();
        if (!(blocks ? invert_blocks() : G0.factor(ptr.data(), cols.data(), val.data(), shift))) return false;
        if (k > 0) {
            W = S;
            if (blocks) {
                for (int i = 0; i < m; i++) {
                    W.row(i).setZero();
                    for (int p = inv_ptr[(size_t)i]; p < inv_ptr[(size_t)i + 1]; p++) W.row(i) += inv[(size_t)p] * S.row(inv_col[(size_t)p]);
                }
            } else {
                G0.solve(k, W.data(), m, W.data(), m, work);
            }
            Eigen::MatrixXd T = Eigen::MatrixXd::Identity(k, k) + S.transpose() * W;
            cap.compute(T);
            if (cap.info() != Eigen::Success) return false;
        }
        // Rows that depend on each other give tiny pivots without a shift: then the answer does not meet the system.
        Eigen::VectorXd g(m), y;
        for (int i = 0; i < m; i++) g[i] = scale[(size_t)i] == 0.0 ? 0.0 : (i % 3 == 0 ? 1.0 : -0.37 - (i % 7) * 0.1);
        if (shift > 0.0) g = times(g); // one that dependent rows can meet
        y = g;
        solve_scaled(y);
        return (times(y) - g).norm() <= 1e-9 * g.norm() && y.norm() <= 1e8 * g.norm();
    }
};

// *EQUATION rows and locked bolts (Model::pilot_lock) with the terms split by the fixed dofs of the current step: the
// orthogonal projector onto the kernel of the free part, and the shift of the free dofs that a prescribed displacement
// in a row asks for.
struct NlProj {
    typedef std::vector<std::vector<std::pair<int, double>>> Rows;
    Rows all, C, Cb; // whole rows; their free terms; their fixed terms
    Vec sum;         // what a row adds up to: zero, for a locked bolt what keep() found
    std::vector<char> fixed;
    NlGram gram;
    bool valid = false;
    // C by rows and by the dofs it touches
    std::vector<int> rp, rc, dof, dp, dr;
    Vec rv, dv;
    mutable Eigen::VectorXd y;

    NlProj(const Model &m, const std::vector<int> &lock) : all(m.C)
    {
        for (size_t i = 0; i < all.size(); i++) all[i].insert(all[i].end(), m.C_bc[i].begin(), m.C_bc[i].end());
        for (int i : lock) all.push_back(m.pilot_lock[(size_t)i].terms);
        sum.assign(all.size(), 0.0);
        set_fixed(m.fixed);
    }

    // Locked bolts stay where q has them; n_eq is the number of *EQUATION rows.
    void keep(size_t n_eq, const Vec &q)
    {
        for (size_t i = n_eq; i < all.size(); i++) {
            sum[i] = 0.0;
            for (const auto &t : all[i]) sum[i] += t.second * q[(size_t)t.first];
        }
    }

    void set_fixed(const std::vector<char> &fx)
    {
        if (valid && fx == fixed) return;
        fixed = fx;
        const int m = (int)all.size();
        C.assign((size_t)m, {});
        Cb.assign((size_t)m, {});
        for (int i = 0; i < m; i++)
            for (const auto &t : all[i]) (fixed[(size_t)t.first] ? Cb : C)[i].push_back(t);
        valid = gram.compute(C, fixed.size());
        rp.assign(1, 0); rc.clear(); rv.clear();
        std::vector<int> at(fixed.size(), -1);
        dof.clear();
        for (const auto &r : C) {
            for (const auto &t : r) {
                rc.push_back(t.first); rv.push_back(t.second);
                if (at[(size_t)t.first] < 0) { at[(size_t)t.first] = 0; dof.push_back(t.first); }
            }
            rp.push_back((int)rc.size());
        }
        std::sort(dof.begin(), dof.end());
        for (size_t d = 0; d < dof.size(); d++) at[(size_t)dof[d]] = (int)d;
        dp.assign(dof.size() + 1, 0); dr.resize(rc.size()); dv.resize(rc.size());
        for (int d : rc) dp[(size_t)at[(size_t)d] + 1]++;
        for (size_t d = 0; d < dof.size(); d++) dp[d + 1] += dp[d];
        std::vector<int> next(dp.begin(), dp.end() - 1);
        for (int i = 0; i < m; i++)
            for (int p = rp[(size_t)i]; p < rp[(size_t)i + 1]; p++) {
                const int q = next[(size_t)at[(size_t)rc[(size_t)p]]]++;
                dr[(size_t)q] = i; dv[(size_t)q] = rv[(size_t)p];
            }
    }

    // v += f C^T y
    void add_rows(double f, Vec &v) const
    {
        nl_vfor((std::ptrdiff_t)dof.size(), [&](std::ptrdiff_t d) {
            double s = 0.0;
            for (int p = dp[(size_t)d]; p < dp[(size_t)d + 1]; p++) s += dv[(size_t)p] * y[dr[(size_t)p]];
            v[(size_t)dof[(size_t)d]] += f * s;
        });
    }

    void project(Vec &v) const
    {
        if (!valid) return;
        const int m = (int)C.size();
        y.resize(m);
        nl_vfor(m, [&](std::ptrdiff_t i) {
            double s = 0.0;
            for (int p = rp[(size_t)i]; p < rp[(size_t)i + 1]; p++) s += rv[(size_t)p] * v[(size_t)rc[(size_t)p]];
            y[i] = s;
        });
        gram.solve(y);
        add_rows(-1.0, v);
    }

    // du: a motion of the fixed dofs, zero on free dofs. Adds the smallest one of the free dofs that keeps the rows as they are.
    void follow(Vec &du) const
    {
        if (!valid) return;
        y.resize((Eigen::Index)Cb.size());
        for (size_t i = 0; i < Cb.size(); i++) {
            double s = 0.0;
            for (const auto &t : Cb[i]) s -= t.second * du[t.first];
            y[(Eigen::Index)i] = s;
        }
        gram.solve(y);
        add_rows(1.0, du);
    }

    // du holds the change of the fixed dofs, zero on free dofs. Adds the smallest change of the free dofs that makes
    // q + du meet the rows, and returns its largest entry (0 when q + du already meets them).
    double lift(const Vec &q, Vec &du) const
    {
        if (!valid) return 0.0;
        const int m = (int)C.size();
        y.resize(m);
        bool open = false;
        for (int i = 0; i < m; i++) {
            double s = -sum[(size_t)i], c2 = 0.0;
            for (const auto &t : all[i]) { s += t.second * (q[t.first] + du[t.first]); c2 += t.second * t.second; }
            y[i] = -s;
            if (s * s > 1e-24 * c2) open = true;
        }
        if (!open) return 0.0;
        gram.solve(y);
        add_rows(1.0, du);
        double big = 0.0;
        for (int i = 0; i < m; i++)
            for (const auto &t : C[i]) big = std::max(big, std::fabs(du[t.first]));
        return big;
    }
};

struct NlProjOp : LinOp {
    const LinOp &A;
    const NlProj &P;
    bool inside; // every x meets the rows already
    mutable Vec t;
    NlProjOp(const LinOp &A_, const NlProj &P_, bool inside_ = false) : A(A_), P(P_), inside(inside_) {}
    int size() const override { return A.size(); }
    void apply(const Vec &x, Vec &y) const override
    {
        if (inside) {
            A.apply(x, y);
            P.project(y);
            return;
        }
        t.resize(x.size());
        nl_vfor((std::ptrdiff_t)x.size(), [&](std::ptrdiff_t i) { t[(size_t)i] = x[(size_t)i]; });
        P.project(t);
        A.apply(t, y);
        P.project(y);
    }
};

// The six rigid body motions of the free dofs as a small Galerkin space, for linear steps whose support forces are read.
// What the iteration leaves at the free dofs is missing in those forces, and tiny residuals of one sign add up. One step in
// this space (the coarse space of a deflated CG: Nicolaides, SIAM J. Numer. Anal. 24, 1987) takes out their net force and
// moment and can only lower the energy error; solve.cpp has the same for the plain linear equations.
struct RigidBalance {
    std::vector<Vec> B;     // the motions, zero at the fixed dofs
    Eigen::MatrixXd Gi;     // pseudo inverse of B'AB
    std::vector<char> fix;  // the supports they belong to

    void build(const Model &m, const std::vector<char> &fixed, const LinOp &A, const NlProj *P)
    {
        const size_t n = fixed.size();
        fix = fixed;
        double x0[3] = {0, 0, 0}, h = 0.0;
        for (int p = 0; p < m.nq_nodes; p++)
            for (int k = 0; k < 3; k++) x0[k] += m.X[3 * (size_t)m.keep[(size_t)p] + (size_t)k] / m.nq_nodes;
        for (int p = 0; p < m.nq_nodes; p++)
            for (int k = 0; k < 3; k++) h = std::max(h, std::fabs(m.X[3 * (size_t)m.keep[(size_t)p] + (size_t)k] - x0[k]));
        if (!(h > 0.0)) h = 1.0;
        B.resize(6);
        Eigen::MatrixXd G(6, 6);
        Vec w;
        for (int c = 0; c < 6; c++) {
            Vec &b = B[(size_t)c];
            b.assign(n, 0.0);
            nl_vfor(m.nq_nodes, [&](std::ptrdiff_t p) {
                double u[3] = {0, 0, 0};
                if (m.is_rot[(size_t)p]) { if (c > 2) u[c - 3] = 1.0 / h; }
                else if (c < 3) u[c] = 1.0;
                else {
                    const int j = (c - 2) % 3, k = (c - 1) % 3; // e_c x (x - x0)
                    const double *x = &m.X[3 * (size_t)m.keep[(size_t)p]];
                    u[j] = -(x[k] - x0[k]) / h;
                    u[k] = (x[j] - x0[j]) / h;
                }
                const double *Q = m.has_transform ? &m.node_Q[9 * (size_t)p] : nullptr;
                for (int k = 0; k < 3; k++)
                    if (!fixed[3 * (size_t)p + (size_t)k])
                        b[3 * (size_t)p + (size_t)k] = Q ? Q[3 * k] * u[0] + Q[3 * k + 1] * u[1] + Q[3 * k + 2] * u[2] : u[k];
            });
            if (P) P->project(b);
            A.apply(b, w);
            for (int a = 0; a <= c; a++) G(a, c) = G(c, a) = blas::dot(B[(size_t)a], w);
        }
        Eigen::VectorXd d(6);
        const double top = G.diagonal().maxCoeff();
        for (int c = 0; c < 6; c++) d[c] = G(c, c) > 1e-14 * top ? 1.0 / std::sqrt(G(c, c)) : 0.0;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(d.asDiagonal() * G * d.asDiagonal());
        Eigen::VectorXd l = es.eigenvalues();
        for (int c = 0; c < 6; c++) l[c] = l[c] > 1e-6 ? 1.0 / l[c] : 0.0; // a motion that nothing resists stays as it is
        Gi = d.asDiagonal() * (es.eigenvectors() * l.asDiagonal() * es.eigenvectors().transpose()) * d.asDiagonal();
    }
    void step(const Vec &r, Vec &x) const // x += B (B'AB)^-1 B'r with the residual r of x
    {
        Eigen::VectorXd b(6);
        for (int c = 0; c < 6; c++) b[c] = blas::dot(B[(size_t)c], r);
        const Eigen::VectorXd y = Gi * b;
        double *xp = x.data();
        const double *b0 = B[0].data(), *b1 = B[1].data(), *b2 = B[2].data(), *b3 = B[3].data(), *b4 = B[4].data(), *b5 = B[5].data();
        const double y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3], y4 = y[4], y5 = y[5];
        nl_vfor((std::ptrdiff_t)x.size(), [=](std::ptrdiff_t i) {
            xp[i] += y0 * b0[i] + y1 * b1[i] + y2 * b2[i] + y3 * b3[i] + y4 * b4[i] + y5 * b5[i];
        });
    }
};

// High-speed nonlinear p-multigrid preconditioner:
// - 3x3 node-block Jacobi (with safeguarded scalar fallback on indefinite blocks)
// - Degree-1 fused float32 8-wide AVX2 pre/post smoothing (2 FP32 applies per V-cycle!)
// - Direct BSR3 coarse tangent + OrderedAmg::refresh_bsr() on FastGeo meshes (> FS_DIRECT_MAX),
//   or CSR + OrderedAmg::refresh() on small direct-factored coarse meshes.
struct NlPmg : LinOp {
    const Model &m;
    const NonlinearProblem *prob = nullptr;
    const LinOp *A = nullptr;
    Coarse co;
    std::vector<char> fixed;
    std::vector<int> fix_dofs;
    // Nodes of *EQUATION rows and locked bolts that no solid element has (the ends of a bolt spring). Only the rows hold
    // them: K alone lets them float, its inverse is unbounded there, and the projection onto the rows spreads that over
    // the nodes of the bolt faces. The preconditioner gives them the mean stiffness of the part.
    std::vector<int> loose;
    std::unique_ptr<OrderedAmg> amg;
    // Nearly flat elements: chosen once by their shape, their matrices renewed by the first V cycle on a new tangent
    mutable BadElements bad;
    mutable BadElements::Work bad_w_;
    mutable bool bad_dirty = false;
    mutable uint64_t bad_ties = 0; // tied_version() the patches were chosen with
    CoarseFactor exact; // in place of amg from the solve on that has earned it
    std::unique_ptr<NlDirect> direct; // takes over within a solve on which the hierarchy is slow
    bool parked = false;              // it has: amg is freed, and built anew by the first solve that needs it
    Vec dinv;
    NoInitVec<float> dinv3_f32; // 6 floats per q-node: symmetric 3x3 block inverse (00,11,22,01,12,02)
    Vec dinv3_f64;              // 6 doubles per q-node; empty while the FP32 smoother runs (see apply_dinv_f64)
    bool has_block3 = false;
    bool use_f32_smooth = false;
    Vec diag_at_refresh;
    double lmax_drift = 0.0; // diag_drift() where lmax was estimated
    double mean_diag = 1.0;
    double lmax = 2.0, lmin = 0.5;
    double w1_fac = 1.50;
    int degree = 1;
    int age = 0;
    uint64_t fine_ver = 0, coarse_ver = 0; // counted up with new values of the smoother and tangent, of the hierarchy
    uint64_t agg_ver = 0;                  // counted up with new aggregates or rigid modes
    bool built = false;
    bool lmax_valid = false;
    // The coarse and fine fixed masks the AMG was last built or refreshed with.
    std::vector<char> amg_fixed, amg_fine_fixed;
    mutable Vec r_, d_, t_; // FP64 V-cycle only: sized by f64_work() when a path first needs them
    mutable Vec rc_, ec_;
    mutable NoInitVec<float> z32_, t32_, res32_;
    mutable double t_pre1 = 0, t_rest = 0, t_amg = 0, t_post1 = 0;
    mutable int n_apply = 0;
    double t_bco = 0, t_asm = 0, t_amg_b = 0, t_amg_r = 0, t_upf = 0, t_lmax = 0;
    bool trace = false;

    explicit NlPmg(const Model &m_, const Coarse *pre = nullptr) : m(m_), co(pre ? Coarse(*pre) : build_coarse(m_))
    {
        const int n = m.nq();
        dinv.resize((size_t)n, 1.0);
        z32_.resize((size_t)n);
        t32_.resize((size_t)n);
        res32_.resize((size_t)n);
        std::vector<char> row_node((size_t)m.nq_nodes, 0);
        for (const auto &r : m.C) for (const auto &t : r) row_node[(size_t)(t.first / 3)] = 1;
        for (const auto &r : m.pilot_lock) for (const auto &t : r.terms) row_node[(size_t)(t.first / 3)] = 1;
        for (int nd : m.tets) if (m.qn[(size_t)nd] >= 0) row_node[(size_t)m.qn[(size_t)nd]] = 0;
        for (const auto &r : m.slaves) row_node[(size_t)r.ref_q] = row_node[(size_t)r.rot_q] = 0;
        for (int p = 0; p < m.nq_nodes; p++) if (row_node[(size_t)p]) loose.push_back(p);
        const int nc = co.mc.nq();
        rc_.resize((size_t)nc);
        ec_.resize((size_t)nc);
        const char *deg_env = std::getenv("FS_NL_PMG_DEGREE");
        degree = deg_env ? std::max(1, std::atoi(deg_env)) : 1;
        const char *w1_env = std::getenv("FS_NL_W1_FAC");
        if (w1_env && *w1_env) w1_fac = std::clamp(std::atof(w1_env), 0.5, 1.95);
        const char *tr_env = std::getenv("FS_NL_TRACE");
        trace = (tr_env && std::atoi(tr_env) != 0);
        new_direct();
        exact.trace = trace;
    }

    int size() const override { return m.nq(); }

    void new_direct()
    {
        direct = std::make_unique<NlDirect>(trace);
        direct->room = [this] {
            if (!amg) return;
            if (trace) std::fprintf(stderr, "  [D] multigrid freed: %.1f MB\n", 1e-6 * (double)amg->amg->bytes());
            amg.reset();
            if (prob) const_cast<NonlinearProblem &>(*prob).release_coarse(); // built again with the multigrid
            parked = true;
            age = 0;
        };
    }
    // The factor does the work: no refresh of a hierarchy
    bool at_rest() const { return parked && !amg; }
    void wake()
    {
        parked = false;
        if (amg || !prob || !A) return;
        if (trace) std::fprintf(stderr, "  [D] multigrid built again\n");
        build_or_refresh_coarse(const_cast<NonlinearProblem &>(*prob), true);
        update_fine(*prob, *A, prob->fine_diag(), prob->mean_diag(), true);
    }

    void sync_fixed(const std::vector<char> &step_fix, bool &fixed_changed)
    {
        fixed_changed = (fixed != step_fix);
        if (!fixed_changed) return;
        lmax_valid = false;
        fixed = step_fix;
        fix_dofs.clear();
        for (int i = 0; i < (int)fixed.size(); i++)
            if (fixed[i]) fix_dofs.push_back(i);
        const int nc_nodes = co.mc.nq_nodes;
        co.mc.fixed.assign((size_t)(3 * nc_nodes), 0);
        for (int p = 0; p < m.nq_nodes; p++) {
            if (co.c1[p] >= 0 && co.c2[p] < 0) {
                const int cn = co.c1[p];
                const int cqp = co.mc.qn[cn];
                if (cqp >= 0) {
                    for (int i = 0; i < 3; i++)
                        if (fixed[3 * (size_t)p + i]) co.mc.fixed[3 * (size_t)cqp + i] = 1;
                }
            }
        }
    }

    // The fixed masks differ from those the AMG was built with (a refresh would reuse a stale structure).
    bool amg_fixed_stale() const { return built && (amg_fine_fixed != fixed || amg_fixed != co.mc.fixed); }

    // Fold the tied coarse dofs, then mask the AMG's fixed dofs.
    void coarse_restrict_ext(Vec &rc) const
    {
        if (prob) prob->coarse_tie_restrict(rc);
        const auto &cfix = amg_fixed.empty() ? co.mc.fixed : amg_fixed;
        for (size_t i = 0; i < rc.size(); i++) if (cfix[i]) rc[i] = 0.0;
    }
    // Mask the AMG's fixed dofs, then fill the tied coarse dofs.
    void coarse_prolong_ext(Vec &ec) const
    {
        const auto &cfix = amg_fixed.empty() ? co.mc.fixed : amg_fixed;
        for (size_t i = 0; i < ec.size(); i++) if (cfix[i]) ec[i] = 0.0;
        if (prob) prob->coarse_tie_prolong(ec);
    }

    void update_fine(const NonlinearProblem &problem, const LinOp &A_new, const Vec &diag, double mean_d, bool reestimate_lmax)
    {
        const double t_u0 = trace ? now_sec() : 0.0;
        prob = &problem;
        A = &A_new;
        bad_dirty = true;
        fine_ver++;
        mean_diag = (mean_d > 0.0 && std::isfinite(mean_d)) ? mean_d : 1.0;
        const int n = m.nq();
        const int nqn = m.nq_nodes;
        const double floor_d = std::max(1e-6 * mean_diag, 1e-30);

        nl_vfor(n, [&](std::ptrdiff_t i) {
            const double di = fixed[i] ? mean_diag : std::max(std::fabs(diag[i]), floor_d);
            dinv[i] = 1.0 / di;
        });

        // Probe float32 smoother availability once
        const char *f32_env = std::getenv("FS_NL_F32_SMOOTH");
        use_f32_smooth = !(f32_env && std::atoi(f32_env) == 0) && problem.supports_f32_tangent();

        // Build safeguarded 3x3 symmetric block-Jacobi inverse per q-node. The FP64 copy is only stored when the
        // FP64 smoother is the one in use.
        const Vec *d3 = problem.fine_diag3();
        const char *b3_env = std::getenv("FS_NL_BLOCK3");
        const bool want_b3 = !(b3_env && std::atoi(b3_env) == 0);
        if (want_b3 && d3 && (int)d3->size() == 6 * nqn) {
            has_block3 = true;
            const bool keep64 = !(use_f32_smooth && degree == 1);
            if (keep64) dinv3_f64.resize(6 * (size_t)nqn);
            else Vec().swap(dinv3_f64);
            dinv3_f32.resize(6 * (size_t)nqn);
            const double *src = d3->data();
            double *dst64 = keep64 ? dinv3_f64.data() : nullptr;
            float *dst32 = dinv3_f32.data();
            const char *pf = fixed.data();
            nl_vfor(nqn, [&](std::ptrdiff_t p) {
                const bool f0 = pf[3 * p + 0] != 0, f1 = pf[3 * p + 1] != 0, f2 = pf[3 * p + 2] != 0;
                const double *s = src + 6 * p;
                const double a = f0 ? mean_diag : s[0];
                const double b = f1 ? mean_diag : s[1];
                const double c = f2 ? mean_diag : s[2];
                const double d = (f0 || f1) ? 0.0 : s[3];
                const double e = (f1 || f2) ? 0.0 : s[4];
                const double f = (f0 || f2) ? 0.0 : s[5];
                const double c00 = b * c - e * e;
                const double c11 = a * c - f * f;
                const double c22 = a * b - d * d;
                const double c01 = e * f - d * c;
                const double c12 = d * f - a * e;
                const double c02 = d * e - b * f;
                const double det = a * c00 + d * c01 + f * c02;
                double o64[6];
                float *o32 = dst32 + 6 * p;
                if (a > floor_d && c22 > floor_d * floor_d && det > floor_d * floor_d * floor_d) {
                    const double inv = 1.0 / det;
                    o64[0] = c00 * inv; o64[1] = c11 * inv; o64[2] = c22 * inv;
                    o64[3] = c01 * inv; o64[4] = c12 * inv; o64[5] = c02 * inv;
                } else {
                    o64[0] = dinv[3 * p + 0]; o64[1] = dinv[3 * p + 1]; o64[2] = dinv[3 * p + 2];
                    o64[3] = 0.0; o64[4] = 0.0; o64[5] = 0.0;
                }
                for (int k = 0; k < 6; k++) o32[k] = (float)o64[k];
                if (dst64) for (int k = 0; k < 6; k++) dst64[6 * p + k] = o64[k];
            });
        } else {
            has_block3 = false;
        }
        for (int p : loose) {
            for (int i = 0; i < 3; i++) dinv[3 * (size_t)p + i] = 1.0 / (1.0 / dinv[3 * (size_t)p + i] + mean_diag);
            if (!has_block3) continue;
            for (int k = 0; k < 6; k++) {
                const double v = k < 3 ? dinv[3 * (size_t)p + k] : 0.0;
                dinv3_f32[6 * (size_t)p + k] = (float)v;
                if (!dinv3_f64.empty()) dinv3_f64[6 * (size_t)p + k] = v;
            }
        }

        if (trace) t_upf += now_sec() - t_u0;
        if (reestimate_lmax) {
            const double t_l0 = trace ? now_sec() : 0.0;
            estimate_lmax();
            if (trace) t_lmax += now_sec() - t_l0;
        }
    }

    double diag_drift(const Vec &diag) const
    {
        if (diag_at_refresh.size() != diag.size() || diag.empty()) return 1.0;
        const int n = (int)diag.size();
        const double *d0p = diag_at_refresh.data(), *dp = diag.data();
        const char *pf = fixed.data();
        if (fsspin::threads() > 1 && n >= 4096) {
            double sm[2] = {0.0, 0.0};
            fsspin::preduce_sum_k<2>(n, sm, [=](std::ptrdiff_t lo, std::ptrdiff_t hi, double *o) {
                double s = 0.0, c = 0.0;
                for (std::ptrdiff_t i = lo; i < hi; i++) {
                    if (pf[i]) continue;
                    const double d0 = std::fabs(d0p[i]);
                    if (d0 > 0.0) { s += std::fabs(dp[i] - d0p[i]) / d0; c += 1.0; }
                }
                o[0] = s; o[1] = c;
            });
            return sm[1] > 0.0 ? (sm[0] / sm[1]) : 0.0;
        }
        double sum = 0.0;
        int cnt = 0;
#pragma omp parallel for reduction(+ : sum, cnt) schedule(static) if (n > FS_PAR_MIN)
        for (int i = 0; i < n; i++) {
            if (pf[i]) continue;
            const double d0 = std::fabs(d0p[i]);
            if (d0 > 0.0) {
                sum += std::fabs(dp[i] - d0p[i]) / d0;
                cnt++;
            }
        }
        return cnt > 0 ? (sum / cnt) : 0.0;
    }

    inline void apply_dinv_f64(const double *in, double *out, double scale) const
    {
        const int nqn = m.nq_nodes;
        const char *pf = fixed.data();
        const auto blocks = [&](const auto *d3) {
            nl_vfor(nqn, [&](std::ptrdiff_t p) {
                const double x0 = pf[3 * p + 0] ? 0.0 : in[3 * p + 0];
                const double x1 = pf[3 * p + 1] ? 0.0 : in[3 * p + 1];
                const double x2 = pf[3 * p + 2] ? 0.0 : in[3 * p + 2];
                const auto *m3 = d3 + 6 * p;
                out[3 * p + 0] = scale * (m3[0] * x0 + m3[3] * x1 + m3[5] * x2);
                out[3 * p + 1] = scale * (m3[3] * x0 + m3[1] * x1 + m3[4] * x2);
                out[3 * p + 2] = scale * (m3[5] * x0 + m3[4] * x1 + m3[2] * x2);
            });
        };
        if (has_block3 && dinv3_f64.empty()) {
            // FP64 fallback of a run set up for the FP32 smoother (its FP32 tangent refused an apply)
            blocks(dinv3_f32.data());
        } else if (has_block3) {
            blocks(dinv3_f64.data());
        } else {
            const double *di = dinv.data();
            nl_vfor((std::ptrdiff_t)m.nq(), [&](std::ptrdiff_t i) {
                out[i] = pf[i] ? 0.0 : (scale * di[i] * in[i]);
            });
        }
    }

    // Lanczos steps at most. The CG of linear steps needs a V-cycle that is positive definite and asks for more; the
    // Newton steps have FGMRES behind them, and five steps do.
    int lz_max = 5;

    void estimate_lmax()
    {
        const int n = m.nq();
        const int nqn = m.nq_nodes;
        const char *pf = fixed.data();

        auto ritz_top = [](const std::vector<double> &al, const std::vector<double> &be) {
            return al.empty() ? 2.0 : tridiag_lmax(al.data(), be.data(), (int)al.size(), 60);
        };

        if (use_f32_smooth && prob) {
            // Lanczos for D3^{-1} A in the D3 inner product (maintains q = D3*v so zero D3 multiplies!). The largest Ritz value
            // approaches lmax from below: five steps are enough for a bulky part, a thin one needs more of them. An
            // estimate too low makes the smoother diverge on the highest modes and the V-cycle indefinite.
            const int n_lz = 5, n_lz_max = std::max(n_lz, lz_max);
            double ritz = 0.0;
            // res32_ holds one Lanczos vector: no V-cycle runs in here
            NoInitVec<float> lz_qp((size_t)n);
            float *v = z32_.data(), *q = res32_.data(), *qp = lz_qp.data(), *w = t32_.data();
            const float *d3 = has_block3 ? dinv3_f32.data() : nullptr;
            const double *di = dinv.data();
            nl_vfor(n, [&](std::ptrdiff_t i) {
                uint64_t x = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
                x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
                x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
                x ^= (x >> 31);
                q[i] = pf[i] ? 0.0f : ((float)(x >> 40) * (1.0f / 16777216.0f) - 0.5f);
                qp[i] = 0.0f;
            });
            auto apply_m_inv_dot = [&](const float *qin, float *vout) -> double {
                if (d3) {
                    auto fn = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) -> double {
                        double acc = 0.0;
                        for (std::ptrdiff_t p = lo; p < hi; p++) {
                            const float x0 = pf[3 * p + 0] ? 0.0f : qin[3 * p + 0];
                            const float x1 = pf[3 * p + 1] ? 0.0f : qin[3 * p + 1];
                            const float x2 = pf[3 * p + 2] ? 0.0f : qin[3 * p + 2];
                            const float *m3 = d3 + 6 * p;
                            const float y0 = m3[0] * x0 + m3[3] * x1 + m3[5] * x2;
                            const float y1 = m3[3] * x0 + m3[1] * x1 + m3[4] * x2;
                            const float y2 = m3[5] * x0 + m3[4] * x1 + m3[2] * x2;
                            vout[3 * p + 0] = y0; vout[3 * p + 1] = y1; vout[3 * p + 2] = y2;
                            acc += (double)x0 * y0 + (double)x1 * y1 + (double)x2 * y2;
                        }
                        return acc;
                    };
                    return (fsspin::threads() > 1 && nqn >= 2048) ? fsspin::preduce_sum(nqn, fn) : fn(0, nqn);
                }
                double acc = 0.0;
                for (int i = 0; i < n; i++) {
                    const float qi = pf[i] ? 0.0f : qin[i];
                    const float vi = (float)(di[i] * (double)qi);
                    vout[i] = vi;
                    acc += (double)qi * vi;
                }
                return acc;
            };

            double beta = std::sqrt(std::max(0.0, apply_m_inv_dot(q, v)));
            if (!(beta > 0.0)) { lmax = 2.0; lmin = 0.5; lmax_valid = true; return; }
            std::vector<double> al, be;
            for (int k = 0; k < n_lz_max; k++) {
                const float invb = (float)(1.0 / beta);
                nl_vfor(n, [&](std::ptrdiff_t i) { v[i] *= invb; q[i] *= invb; });
                if (!prob->apply_tangent_f32(v, w)) { use_f32_smooth = false; break; }
                auto dot_vw = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) -> double {
                    double s = 0.0;
                    for (std::ptrdiff_t i = lo; i < hi; i++) s += (double)v[i] * (double)w[i];
                    return s;
                };
                const double alpha = (fsspin::threads() > 1 && n >= 8192) ? fsspin::preduce_sum(n, dot_vw) : dot_vw(0, n);
                al.push_back(alpha);
                if (k > 0) be.push_back(beta);
                if (k + 2 >= n_lz) {
                    const double last = ritz;
                    ritz = ritz_top(al, be);
                    if (k + 1 >= n_lz && ritz <= 1.015 * last) break;
                }
                const float af = (float)alpha, bf = (k > 0) ? (float)beta : 0.0f;
                nl_vfor(n, [&](std::ptrdiff_t i) {
                    const float qi = q[i];
                    const float qn = pf[i] ? 0.0f : (w[i] - af * qi - bf * qp[i]);
                    qp[i] = qi; q[i] = qn;
                });
                const double b2 = apply_m_inv_dot(q, v);
                beta = (b2 > 0.0) ? std::sqrt(b2) : 0.0;
                if (!(beta > 1e-12 * std::fabs(alpha))) break;
            }
            if (use_f32_smooth && !al.empty()) {
                const double lam = ritz_top(al, be);
                lmax = std::max(1.0, 1.05 * lam);
                lmin = 0.25 * lmax;
                lmax_valid = true;
                if (trace) std::fprintf(stderr, "  [LZ] lmax %.3f after %d steps\n", lam, (int)al.size());
                return;
            }
        }

        // FP64 Lanczos fallback
        const int n_lz64 = 5, n_lz64_max = std::max(n_lz64, lz_max);
        double ritz = 0.0;
        Vec v((size_t)n, 0.0), q((size_t)n, 0.0), qp((size_t)n, 0.0), w((size_t)n, 0.0);
        nl_vfor(n, [&](std::ptrdiff_t i) {
            uint64_t x = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            x ^= (x >> 31);
            q[i] = pf[i] ? 0.0 : ((double)(x >> 11) * (1.0 / 9007199254740992.0) - 0.5);
        });
        apply_dinv_f64(q.data(), v.data(), 1.0);
        double beta = std::sqrt(std::max(0.0, blas::dot(q, v)));
        if (!(beta > 0.0)) { lmax = 2.0; lmin = 0.5; lmax_valid = true; return; }
        std::vector<double> al, be;
        for (int k = 0; k < n_lz64_max; k++) {
            const double invb = 1.0 / beta;
            nl_vfor(n, [&](std::ptrdiff_t i) { v[i] *= invb; q[i] *= invb; });
            A->apply(v, w);
            const double alpha = blas::dot(v, w);
            al.push_back(alpha);
            if (k > 0) be.push_back(beta);
            if (k + 2 >= n_lz64) {
                const double last = ritz;
                ritz = ritz_top(al, be);
                if (k + 1 >= n_lz64 && ritz <= 1.015 * last) break;
            }
            const double bprev = (k > 0) ? beta : 0.0;
            nl_vfor(n, [&](std::ptrdiff_t i) {
                const double qi = q[i];
                const double qn = pf[i] ? 0.0 : (w[i] - alpha * qi - bprev * qp[i]);
                qp[i] = qi; q[i] = qn;
            });
            apply_dinv_f64(q.data(), v.data(), 1.0);
            const double b2 = blas::dot(q, v);
            beta = (b2 > 0.0) ? std::sqrt(b2) : 0.0;
            if (!(beta > 1e-12 * std::fabs(alpha))) break;
        }
        const double lam = ritz_top(al, be);
        lmax = std::max(1.0, 1.05 * lam);
        lmin = 0.25 * lmax;
        lmax_valid = true;
    }

    // The coarse matrix with the stiffness of the loose nodes (a spring's end is its own coarse node).
    Csr coarse_csr(const NonlinearProblem &problem, bool spd) const
    {
        Csr K = problem.assemble_coarse_tangent(co, spd);
        for (int p : loose) {
            if (co.c1[(size_t)p] < 0) continue;
            const int c = co.mc.qn[(size_t)co.c1[(size_t)p]];
            for (int r = 3 * c; r < 3 * c + 3; r++)
                for (auto k = K.ptr[(size_t)r]; k < K.ptr[(size_t)r + 1]; k++)
                    if (K.col[(size_t)k] == r) K.val[(size_t)k] += problem.mean_diag();
        }
        return K;
    }
    bool coarse_bsr(const NonlinearProblem &problem, bool spd, Bsr3 &B) const
    {
        if (!problem.assemble_coarse_bsr_tangent(co, spd, B)) return false;
        for (int p : loose) {
            if (co.c1[(size_t)p] < 0) continue;
            const int c = co.mc.qn[(size_t)co.c1[(size_t)p]];
            for (auto k = B.bptr[(size_t)c]; k < B.bptr[(size_t)c + 1]; k++) {
                if (B.bcol[(size_t)k] != c) continue;
                for (int i = 0; i < 3; i++) {
                    float &d = B.bval[9 * (size_t)k + 4 * i];
                    d += (float)problem.mean_diag();
                    B.dinv[3 * (size_t)c + i] = 1.0 / d;
                }
            }
        }
        return true;
    }

    // The rigid modes of the tangent are those of the deformed part. An AMG whose interpolation holds the modes of another
    // shape loses the bending of slender parts, whatever its matrix values are.
    bool follow_shape = true;
    bool large_def = false;  // a static step with large deformation
    bool for_card = false;   // the solves are to run on a graphics card: rounding may differ from that of a run without one
    bool card_solves = false; // and the model has solves that can (no equations, no pressure unknowns, not only linear or time steps)
    bool many_solves = true; // false in a step that one linear solve finishes
    Vec X0, u_built; // reference coordinates of the coarse model, coarse node displacements the AMG was built at
    double size_ = 0.0;
    void coarse_nodes(const Vec &u, Vec &uc) const
    {
        uc.assign(co.mc.X.size(), 0.0);
        nl_vfor(m.nq_nodes, [&](std::ptrdiff_t p) {
            if (co.c1[(size_t)p] < 0 || co.c2[(size_t)p] >= 0) return;
            for (size_t i = 0; i < 3; i++) uc[3 * (size_t)co.c1[(size_t)p] + i] = u[3 * (size_t)m.keep[(size_t)p] + i];
        });
    }
    // How far the shape has turned since the AMG was built: largest difference of the displacements over half the size
    double turned(const NonlinearProblem &problem)
    {
        const Vec *u = problem.tangent_nodes();
        if (!u || !built || u->size() != 3 * (size_t)m.n_nodes) return 0.0;
        if (size_ == 0.0) {
            for (int i = 0; i < 3; i++) {
                double lo = 1e300, hi = -1e300;
                for (size_t k = (size_t)i; k < 3 * (size_t)m.n_nodes; k += 3) { lo = std::min(lo, m.X[k]); hi = std::max(hi, m.X[k]); }
                size_ = std::max(size_, hi - lo);
            }
        }
        Vec uc;
        coarse_nodes(*u, uc);
        double w = 0.0;
        for (size_t i = 0; i < 3; i++) {
            double lo = 0.0, hi = 0.0;
            bool first = true;
            for (size_t k = i; k < uc.size(); k += 3) {
                const double d = uc[k] - (u_built.empty() ? 0.0 : u_built[k]);
                if (first) { lo = hi = d; first = false; }
                lo = std::min(lo, d); hi = std::max(hi, d);
            }
            w = std::max(w, hi - lo);
        }
        return size_ > 0.0 ? w / size_ : 0.0;
    }

    // The model is one that a device can take. Known before the first tangent
    bool device_model() const
    {
        const Model &c = co.mc;
        return degree == 1 && c.slaves.empty() && !c.has_transform && co.fine_Q_at.empty() && c.nq_nodes == c.n_nodes;
    }

    // The system and this cycle as a device takes them. false: something in them that only the host knows (nearly flat
    // elements are not among it: the device goes without their patches).
    bool for_device(const NonlinearProblem &problem, NlGpuSystem &g) const
    {
        const Model &c = co.mc;
        if (!device_model() || !use_f32_smooth || !has_block3 || exact.have || exact.on || direct->in_use() || !amg || !amg->is_bsr()) return false;
        g.prob = &problem;
        g.co = &co;
        g.amg = amg->amg.get();
        g.dinv3 = dinv3_f32.data();
        g.fixed = &fixed;
        g.cfixed = amg_fixed.empty() ? &c.fixed : &amg_fixed;
        g.w1 = (float)(w1_fac / lmax);
        g.fine = fine_ver;
        g.coarse = coarse_ver;
        g.aggregates = agg_ver;
        return true;
    }

    // After a whole solve with this preconditioner. true: the next build changes the coarse solver, and it comes before the
    // next solve; until then the present one stays.
    bool solved(int iters, double rel_res)
    {
        if (amg && !amg->is_bsr()) return false; // factored already
        if (direct->in_use()) return false;
        if (!exact.solved(iters, rel_res, co.mc.nq(), m.nq())) return false;
        built = false;
        return true;
    }
    // The exact factor of the current coarse tangent, or of its positive definite part. false: neither can be factored,
    // or there is no room
    bool refresh_exact(const NonlinearProblem &problem)
    {
        if (const Vec *u = problem.tangent_nodes(); u && u->size() == 3 * (size_t)m.n_nodes && follow_shape) coarse_nodes(*u, u_built);
        for (bool spd : {false, true}) {
            const double ta = trace ? now_sec() : 0.0;
            const Csr K = coarse_csr(problem, spd);
            const double tb = trace ? now_sec() : 0.0;
            if (!exact.plan(K)) return false;
            if (trace && amg) std::fprintf(stderr, "  [C] memory of the AMG freed: %.1f MB\n", 1e-6 * (double)amg->amg->bytes());
            amg.reset(); // before the factor takes its memory: where that fails the AMG is built anew
            const bool ok = exact.factor(K);
            if (trace) { t_asm += tb - ta; t_amg_r += now_sec() - tb; }
            if (ok) return true;
        }
        return false;
    }

    // The diagonal that diag_drift() is measured from
    void keep_diag(const NonlinearProblem &problem)
    {
        diag_at_refresh = problem.fine_diag();
        // Dofs fixed now are left out of diag_drift (d0 = 0) also once a later birth frees them.
        for (size_t i = 0; i < diag_at_refresh.size() && i < fixed.size(); i++)
            if (fixed[i]) diag_at_refresh[i] = 0.0;
    }

    // Build or refresh coarse OrderedAmg. Returns: 0 = built, 1 = refreshed (aggregates and symbolic factor kept), 2 = rebuilt.
    // same_mesh: a rebuild asked for only because the shape has turned; aggregates and symbolic factor are kept.
    int build_or_refresh_coarse(NonlinearProblem &problem, bool force_rebuild, bool same_mesh = false)
    {
        const char *dm_env = std::getenv("FS_DIRECT_MAX");
        // The card has only the hierarchy: a coarse matrix factored whole would keep the solves here, whatever the size rule says
        const int direct_max = dm_env ? std::atoi(dm_env) : card_solves && device_model() ? 0 : 4000;
        const char *bsr_env = std::getenv("FS_NL_BSR");
        const bool want_bsr = !(bsr_env && std::atoi(bsr_env) == 0) && (co.mc.nq() > direct_max);
        // A coarse matrix that is factored whole has no rigid modes to turn: new values are all a turned shape needs
        const bool factored = co.mc.nq() <= direct_max;
        if (factored && same_mesh) force_rebuild = false;
        coarse_ver++;

        auto build_fresh_csr = [&](const Csr &Kc) -> bool {
            try {
                const double tb = trace ? now_sec() : 0.0;
                auto tmp = std::make_unique<OrderedAmg>(Kc, co.mc, false, nullptr, true);
                if (trace) t_amg_b += now_sec() - tb;
                if (tmp->ok()) { amg = std::move(tmp); agg_ver++; return true; }
            } catch (...) {}
            return false;
        };
        bool too_many = false; // the setup below does not suit the mesh
        auto build_fresh_bsr = [&](bool spd) -> bool {
            try {
                Bsr3 B;
                const double ta = trace ? now_sec() : 0.0;
                const bool aok = coarse_bsr(problem, spd, B);
                if (trace) t_asm += now_sec() - ta;
                if (!aok) return false;
                const double tb = trace ? now_sec() : 0.0;
                // Smoothed aggregation at every size where one hierarchy serves several solves, which pays for its setup.
                AmgSetup setup;
                setup.long_rule = true;
                if (m.has_contact) {
                    // Contact changes the matrix often, so the hierarchy has to be cheap to build. At 19000 rows the smoothed one
                    // takes 70 ms, the unsmoothed one 5 ms plus its coarsest factor: 25 ms as a dense inverse, 3 ms sparse.
                    // Applied they cost the same.
                    // Large deformation keeps the smoothed one: a rough first step there pushes points far through, and the
                    // solves that follow cost more than the setup. The mass of a time step prevents that.
                    setup.umin = large_def ? 1e300 : 4000;
                    setup.dense_max = 500;
                } else if (many_solves) {
                    if (B.n >= setup.umin) setup.degree = 2;
                    setup.umin = 1e300;
                }
                setup.or_default = for_card;
                auto tmp = std::make_unique<OrderedAmg>(std::move(B), co.mc, false, nullptr, setup);
                if (trace) t_amg_b += now_sec() - tb;
                too_many = tmp->amg && tmp->amg->too_many;
                if (tmp->ok()) { amg = std::move(tmp); agg_ver++; return true; }
            } catch (...) {}
            return false;
        };

        lmax_drift -= diag_drift(problem.fine_diag());
        keep_diag(problem);
        age = 0;
        amg_fixed = co.mc.fixed;
        amg_fine_fixed = fixed;

        if (exact.on != exact.have) new_direct(); // it has counted with the other coarse solver
        if (exact.on) {
            const bool first = !exact.have;
            if (refresh_exact(problem)) {
                built = true;
                return first ? 2 : 1;
            }
            exact.drop("not positive definite, too large, or the solves too short for it"), built = amg && !follow_shape;
        } else if (exact.have) exact.drop("its solves cost more than those of the cycle");
        if (!built || !amg || force_rebuild) {
            bool ok = false;
            if (const Vec *u = problem.tangent_nodes(); u && u->size() == 3 * (size_t)m.n_nodes && follow_shape) {
                X0 = co.mc.X;
                coarse_nodes(*u, u_built);
                for (size_t k = 0; k < X0.size(); k++) co.mc.X[k] += u_built[k];
            } else u_built.clear();
            struct Restore { // the shape is only for the AMG
                Vec &X, &X0;
                ~Restore() { if (!X0.empty()) { X.swap(X0); Vec().swap(X0); } }
            } restore{co.mc.X, X0};
            if (same_mesh && built && amg && amg->is_bsr() && want_bsr && !u_built.empty()) {
                try {
                    Bsr3 B;
                    const double ta = trace ? now_sec() : 0.0;
                    const bool aok = coarse_bsr(problem, false, B);
                    if (trace) t_asm += now_sec() - ta;
                    const double tb = trace ? now_sec() : 0.0;
                    agg_ver++;
                    ok = aok && amg->reshape_bsr(std::move(B), co.mc);
                    if (trace) t_amg_b += now_sec() - tb;
                } catch (...) { ok = false; }
                if (ok) return 1;
            }
            if (!ok && want_bsr) {
                ok = build_fresh_bsr(false);
                if (!ok && !too_many) ok = build_fresh_bsr(true);
            }
            if (!ok) {
                const double ta = trace ? now_sec() : 0.0;
                Csr Kc = coarse_csr(problem, false);
                if (trace) t_asm += now_sec() - ta;
                ok = build_fresh_csr(Kc);
                if (!ok) {
                    const double ta2 = trace ? now_sec() : 0.0;
                    Csr Kc_spd = coarse_csr(problem, true);
                    if (trace) t_asm += now_sec() - ta2;
                    ok = build_fresh_csr(Kc_spd);
                }
            }
            if (!ok) fail("nonlinear preconditioner: failed to build coarse OrderedAmg");
            const int ret = built ? 2 : 0;
            built = true;
            return ret;
        }

        // Warm refresh path (reuses aggregates, prolongators, and the symbolic factor)
        if (const Vec *u = problem.tangent_nodes(); factored && follow_shape && u && u->size() == 3 * (size_t)m.n_nodes)
            coarse_nodes(*u, u_built);
        bool ok = false;
        if (amg->is_bsr()) {
            for (bool spd : {false, true}) {
                try {
                    Bsr3 B;
                    const double ta = trace ? now_sec() : 0.0;
                    const bool aok = coarse_bsr(problem, spd, B);
                    if (trace) t_asm += now_sec() - ta;
                    if (aok) {
                        const double tr = trace ? now_sec() : 0.0;
                        ok = amg->refresh_bsr(std::move(B));
                        if (trace) t_amg_r += now_sec() - tr;
                    }
                } catch (...) { ok = false; }
                if (ok) break;
            }
            if (ok) return 1;
            if (build_fresh_bsr(true)) return 2;
        }

        for (bool spd : {false, true}) {
            try {
                const double ta = trace ? now_sec() : 0.0;
                Csr Kc = coarse_csr(problem, spd);
                if (trace) t_asm += now_sec() - ta;
                const double tr = trace ? now_sec() : 0.0;
                ok = amg->refresh(Kc);
                if (trace) t_amg_r += now_sec() - tr;
            } catch (...) { ok = false; }
            if (ok) return 1;
        }

        const double ta = trace ? now_sec() : 0.0;
        Csr Kc_spd = coarse_csr(problem, true);
        if (trace) t_asm += now_sec() - ta;
        if (!build_fresh_csr(Kc_spd)) fail("nonlinear preconditioner: fallback rebuild failed");
        return 2;
    }

    void f64_work() const
    {
        const size_t n = (size_t)m.nq();
        if (t_.size() != n) { r_.resize(n); d_.resize(n); t_.resize(n); }
    }

    void cheb_f64(const Vec &b, Vec &x, bool zero_start) const
    {
        const int n = m.nq();
        f64_work();
        const double theta = 0.5 * (lmax + lmin);
        const double delta = 0.5 * (lmax - lmin);
        const double sigma = theta / std::max(delta, 1e-12);
        double rho = 1.0 / sigma;
        const double w1 = 1.0 / theta;
        const char *pf = fixed.data();

        if (degree == 1) {
            const double w1_d = w1_fac / lmax;
            if (zero_start) {
                apply_dinv_f64(b.data(), x.data(), w1_d);
            } else {
                A->apply(x, t_);
                nl_vfor(n, [&](std::ptrdiff_t i) { r_[i] = pf[i] ? 0.0 : (b[i] - t_[i]); });
                apply_dinv_f64(r_.data(), d_.data(), w1_d);
                nl_vfor(n, [&](std::ptrdiff_t i) { x[i] += d_[i]; });
            }
            return;
        }

        if (zero_start) {
            nl_vfor(n, [&](std::ptrdiff_t i) { r_[i] = pf[i] ? 0.0 : b[i]; });
            apply_dinv_f64(r_.data(), d_.data(), w1);
            nl_vfor(n, [&](std::ptrdiff_t i) { x[i] = d_[i]; });
        } else {
            A->apply(x, t_);
            nl_vfor(n, [&](std::ptrdiff_t i) { r_[i] = pf[i] ? 0.0 : (b[i] - t_[i]); });
            apply_dinv_f64(r_.data(), d_.data(), w1);
            nl_vfor(n, [&](std::ptrdiff_t i) { x[i] += d_[i]; });
        }
        for (int k = 1; k < degree; k++) {
            A->apply(d_, t_);
            const double rn = 1.0 / (2.0 * sigma - rho);
            const double c1 = rn * rho, c2 = 2.0 * rn / std::max(delta, 1e-12);
            nl_vfor(n, [&](std::ptrdiff_t i) { r_[i] = pf[i] ? 0.0 : (r_[i] - t_[i]); });
            apply_dinv_f64(r_.data(), t_.data(), c2);
            nl_vfor(n, [&](std::ptrdiff_t i) {
                if (pf[i]) return;
                d_[i] = c1 * d_[i] + t_[i];
                x[i] += d_[i];
            });
            rho = rn;
        }
    }

    void apply(const Vec &r, Vec &z) const override
    {
        const int n = m.nq(), nqn = m.nq_nodes;
        if ((int)z.size() != n) z.resize((size_t)n);
        if (direct->apply(r, z)) return;
        if (parked) const_cast<NlPmg *>(this)->wake();
        if (!amg && !exact.have) {
            apply_dinv_f64(r.data(), z.data(), 1.0);
            for (int i : fix_dofs) z[i] = dinv[i] * r[i];
            return;
        }
        if (bad_dirty && prob) {
            const double t0 = trace ? now_sec() : 0.0;
            bad_dirty = false;
            if (bad_ties != prob->tied_version()) bad.chosen = false;
            if (!bad.chosen && prob->has_element_tangent()) {
                TiedNodes ties;
                bad.choose(m, prob->tied_nodes(ties) ? &ties : nullptr);
                bad_ties = prob->tied_version();
            }
            const Vec *d3 = prob->fine_diag3();
            bad.build(m, fixed.data(), [&](int e, double *ke) { prob->element_tangent(e, ke); },
                      d3 && d3->size() == 6 * (size_t)nqn ? d3->data() : nullptr);
            if (trace && bad.n_bad)
                std::fprintf(stderr, "[nlpmg] %d flat elements, %d patches, %.1f ms\n", bad.n_bad, (int)bad.patches.size(), 1e3 * (now_sec() - t0));
        }
        if (bad.empty()) { vcycle(r, z); return; }
        Vec &rw = const_cast<Vec &>(r); // changed near the patches while the V cycle runs, put back bit by bit after it
        bad.before(rw, bad_w_);
        vcycle(r, z);
        bad.after(rw, z, bad_w_);
    }

    void coarse_solve() const { exact.have ? exact.apply(rc_, ec_) : amg->apply(rc_, ec_); }
    void vcycle(const Vec &r, Vec &z) const
    {
        const int n = m.nq(), nqn = m.nq_nodes;

        // Fast fused float32 degree-1 V-cycle (only 4 fine spin barriers total + FastGeo coarse cycle!)
        if (degree == 1 && use_f32_smooth && prob && has_block3) {
            const float w1 = (float)(w1_fac / lmax);
            double ta = trace ? now_sec() : 0.0;
            if (prob->apply_pre1_f32(r.data(), dinv3_f32.data(), w1, z32_.data(), res32_.data())) {
                double tb = trace ? now_sec() : 0.0;
                co.restrict_to_f(res32_.data(), rc_);
                coarse_restrict_ext(rc_);
                double tc = trace ? now_sec() : 0.0;
                coarse_solve();
                coarse_prolong_ext(ec_);
                double td = trace ? now_sec() : 0.0;
                if (prob->apply_post1_f32(r.data(), dinv3_f32.data(), w1, co, ec_, z32_.data(), z.data())) {
                    if (trace) {
                        double te = now_sec();
                        t_pre1 += tb - ta; t_rest += tc - tb; t_amg += td - tc; t_post1 += te - td; n_apply++;
                    }
                    return;
                }
            }
        }
        if (degree == 1 && use_f32_smooth && prob) {
            const float w1 = (float)(w1_fac / lmax);
            const double *rp = r.data();
            const char *pf = fixed.data();
            float *z32 = z32_.data(), *t32 = t32_.data(), *res32 = res32_.data();

            // 1. Pre-smooth: z32 = w1 * D3^{-1} * r
            if (has_block3) {
                const float *d3 = dinv3_f32.data();
                nl_vfor(nqn, [&](std::ptrdiff_t p) {
                    const float x0 = pf[3 * p + 0] ? 0.0f : (float)rp[3 * p + 0];
                    const float x1 = pf[3 * p + 1] ? 0.0f : (float)rp[3 * p + 1];
                    const float x2 = pf[3 * p + 2] ? 0.0f : (float)rp[3 * p + 2];
                    const float *m3 = d3 + 6 * p;
                    z32[3 * p + 0] = w1 * (m3[0] * x0 + m3[3] * x1 + m3[5] * x2);
                    z32[3 * p + 1] = w1 * (m3[3] * x0 + m3[1] * x1 + m3[4] * x2);
                    z32[3 * p + 2] = w1 * (m3[5] * x0 + m3[4] * x1 + m3[2] * x2);
                });
            } else {
                const double *di = dinv.data();
                nl_vfor(n, [&](std::ptrdiff_t i) {
                    z32[i] = pf[i] ? 0.0f : (w1 * (float)(di[i] * rp[i]));
                });
            }

            // 2. Fine residual in FP32 (1st FP32 apply) + restrict directly from float32
            if (prob->apply_tangent_f32(z32, t32)) {
                nl_vfor(n, [&](std::ptrdiff_t i) {
                    res32[i] = pf[i] ? 0.0f : ((float)rp[i] - t32[i]);
                });
                co.restrict_to_f(res32, rc_);
                coarse_restrict_ext(rc_);

                // 3. Coarse AMG V-cycle (FastGeo FP16 or the direct factor)
                coarse_solve();
                coarse_prolong_ext(ec_);

                // 4. Prolong into z32 in place (no separate vector copy!)
                const int *p1 = co.c1.data(), *p2 = co.c2.data();
                const bool bodies = !co.mc.slaves.empty(); // then coarse nodes are not the coarse unknowns
                if (bodies) co.mc.expand(ec_, co.uc);
                const double *ecp = bodies ? co.uc.data() : ec_.data();
                nl_vfor(nqn, [&](std::ptrdiff_t p) {
                    const int i1 = p1[p];
                    if (i1 < 0) return;
                    const double *a = ecp + 3 * (size_t)i1;
                    const int i2 = p2[p];
                    if (i2 < 0) {
                        if (!pf[3 * p + 0]) z32[3 * p + 0] += (float)a[0];
                        if (!pf[3 * p + 1]) z32[3 * p + 1] += (float)a[1];
                        if (!pf[3 * p + 2]) z32[3 * p + 2] += (float)a[2];
                    } else {
                        const double *b = ecp + 3 * (size_t)i2;
                        if (!pf[3 * p + 0]) z32[3 * p + 0] += 0.5f * (float)(a[0] + b[0]);
                        if (!pf[3 * p + 1]) z32[3 * p + 1] += 0.5f * (float)(a[1] + b[1]);
                        if (!pf[3 * p + 2]) z32[3 * p + 2] += 0.5f * (float)(a[2] + b[2]);
                    }
                });

                // 5. Post-smooth (2nd FP32 apply) + write FP64 z
                prob->apply_tangent_f32(z32, t32);
                double *zp = z.data();
                if (has_block3) {
                    const float *d3 = dinv3_f32.data();
                    nl_vfor(nqn, [&](std::ptrdiff_t p) {
                        const float r0 = pf[3 * p + 0] ? 0.0f : ((float)rp[3 * p + 0] - t32[3 * p + 0]);
                        const float r1 = pf[3 * p + 1] ? 0.0f : ((float)rp[3 * p + 1] - t32[3 * p + 1]);
                        const float r2 = pf[3 * p + 2] ? 0.0f : ((float)rp[3 * p + 2] - t32[3 * p + 2]);
                        const float *m3 = d3 + 6 * p;
                        zp[3 * p + 0] = (double)(z32[3 * p + 0] + w1 * (m3[0] * r0 + m3[3] * r1 + m3[5] * r2));
                        zp[3 * p + 1] = (double)(z32[3 * p + 1] + w1 * (m3[3] * r0 + m3[1] * r1 + m3[4] * r2));
                        zp[3 * p + 2] = (double)(z32[3 * p + 2] + w1 * (m3[5] * r0 + m3[4] * r1 + m3[2] * r2));
                    });
                } else {
                    const double *di = dinv.data();
                    nl_vfor(n, [&](std::ptrdiff_t i) {
                        zp[i] = pf[i] ? 0.0 : ((double)z32[i] + (double)w1 * di[i] * (rp[i] - (double)t32[i]));
                    });
                }
                for (int i : fix_dofs) zp[i] = dinv[i] * rp[i];
                return;
            }
        }

        // General FP64 V-cycle fallback (rigid-body slaves or degree > 1)
        cheb_f64(r, z, true);
        A->apply(z, t_);
        const char *pf = fixed.data();
        nl_vfor(n, [&](std::ptrdiff_t i) { t_[i] = pf[i] ? 0.0 : (r[i] - t_[i]); });
        co.restrict_to(t_, rc_);
        coarse_restrict_ext(rc_);
        coarse_solve();
        coarse_prolong_ext(ec_);
        co.prolong_add(ec_, fix_dofs, z);
        cheb_f64(r, z, false);
        for (int i : fix_dofs) z[i] = dinv[i] * r[i];
    }
};

inline double free_norm(const Vec &v, const std::vector<char> &fixed)
{
    const std::ptrdiff_t n = (std::ptrdiff_t)v.size();
    const double *pv = v.data();
    const char *pf = fixed.data();
    if (fsspin::threads() > 1 && n >= 8192) {
        return std::sqrt(fsspin::preduce_sum(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            double s = 0.0;
            for (std::ptrdiff_t i = lo; i < hi; i++) if (!pf[i]) s += pv[i] * pv[i];
            return s;
        }));
    }
    double s = 0.0;
#pragma omp parallel for reduction(+ : s) schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++)
        if (!pf[i]) s += pv[i] * pv[i];
    return std::sqrt(s);
}

inline void build_free_residual(const Vec &f_ext, const Vec &f_int, const std::vector<char> &fixed, Vec &r, double &rn)
{
    const std::ptrdiff_t n = (std::ptrdiff_t)f_ext.size();
    r.resize((size_t)n);
    const double *fe = f_ext.data(), *fi = f_int.data();
    const char *pf = fixed.data();
    double *pr = r.data();
    if (fsspin::threads() > 1 && n >= 8192) {
        rn = std::sqrt(fsspin::preduce_sum(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            double s = 0.0;
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                const double v = pf[i] ? 0.0 : (fe[i] - fi[i]);
                pr[i] = v;
                s += v * v;
            }
            return s;
        }));
        return;
    }
    double s = 0.0;
#pragma omp parallel for reduction(+ : s) schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++) {
        const double v = pf[i] ? 0.0 : (fe[i] - fi[i]);
        pr[i] = v;
        s += v * v;
    }
    rn = std::sqrt(s);
}

// Lightweight float32 outer operator wrapper for inexact early Newton iterations (lin_tol >= 2e-4).
// Outer Newton residual (f_ext - f_int) remains 100% strict FP64; final Newton steps switch back to FP64 KT!
struct F32OuterOp : LinOp {
    const NonlinearProblem &prob;
    const std::vector<char> *sfix = nullptr;
    double md = 1.0;
    int n = 0;
    mutable NoInitVec<float> x32, y32;
    explicit F32OuterOp(const NonlinearProblem &p) : prob(p), n(p.nq()) {}
    int size() const override { return n; }
    void apply(const Vec &x, Vec &y) const override
    {
        if (prob.apply_tangent_f32_outer(x, y)) return;
        y.resize((size_t)n);
        x32.resize((size_t)n);
        y32.resize((size_t)n);
        const double *xp = x.data();
        const char *pf = sfix->data();
        float *x3 = x32.data(), *y3 = y32.data();
        nl_vfor(n, [&](std::ptrdiff_t i) { x3[i] = pf[i] ? 0.0f : (float)xp[i]; });
        prob.apply_tangent_f32(x3, y3);
        double *yp = y.data();
        nl_vfor(n, [&](std::ptrdiff_t i) { yp[i] = pf[i] ? (md * xp[i]) : (double)y3[i]; });
        if (prob.has_extra_tangent()) {
            prob.add_extra_tangent(x, y);
            nl_vfor(n, [&](std::ptrdiff_t i) { if (pf[i]) yp[i] = md * xp[i]; });
        }
    }
};

// The linear system with the pressures of nearly incompressible elements (see PressureUnknowns): the displacements first,
// then the pressures. The rows of the pressures are volume errors, turned into forces with the stiffness of A (soft) or
// with the real one, so that the norm of the residual is that of the forces the solution leaves.
struct PressureSystem : LinOp {
    const LinOp &A;
    const LinOp &M;
    const PressureUnknowns &pr;
    const NlProj *proj;
    const bool soft;
    int n, ne;
    Vec &x; // lent by the caller
    mutable Vec pi, v;
    PressureSystem(const LinOp &A_, const LinOp &M_, const PressureUnknowns &p, const NlProj *pj, bool soft_, Vec &x_)
        : A(A_), M(M_), pr(p), proj(pj), soft(soft_), n(A_.size()), ne(p.count()), x(x_), pi((size_t)p.count()) { x.resize((size_t)n); }
    int size() const override { return n + ne; }
    double scale(size_t j) const { return pr.row_norm()[j] / (soft ? pr.schur()[j] * pr.stiffness()[j] : 1.0); }
    void split(const Vec &z) const
    {
        const double *zp = z.data();
        double *xp = x.data();
        nl_vfor(n, [=](std::ptrdiff_t i) { xp[i] = zp[i]; });
        std::copy(z.begin() + n, z.end(), pi.begin());
    }
    void apply(const Vec &z, Vec &r) const override
    {
        split(z);
        if (proj) proj->project(x);
        r.resize((size_t)n); // the displacements first, the pressures behind them
        A.apply(x, r);
        pr.force(pi, r);
        if (proj) proj->project(r);
        pr.volume(x, v);
        r.resize((size_t)size());
        for (size_t j = 0; j < (size_t)ne; j++) r[(size_t)n + j] = scale(j) * (pr.stiffness()[j] * v[j] - pi[j]);
    }
    // Block triangular, with the Schur complement of the pressures as a diagonal
    void precondition(const Vec &r, Vec &z) const
    {
        split(r);
        for (size_t j = 0; j < (size_t)ne; j++)
            pi[j] = pi[j] == 0.0 ? 0.0 : -pi[j] / (scale(j) * (1.0 + pr.stiffness()[j] * pr.schur()[j]));
        v = pi;
        for (double &p : v) p = -p;
        pr.force(v, x);
        if (proj) proj->project(x);
        z.resize((size_t)n);
        M.apply(x, z);
        if (proj) proj->project(z);
        z.resize((size_t)size());
        std::copy(pi.begin(), pi.end(), z.begin() + n);
    }
};
struct PressurePrecond : LinOp {
    const PressureSystem &s;
    explicit PressurePrecond(const PressureSystem &s_) : s(s_) {}
    int size() const override { return s.size(); }
    void apply(const Vec &r, Vec &z) const override { s.precondition(r, z); }
};

// K = A + B'k B, and an approximate inverse of it from PressureSystem, for solvers that know displacements only. The
// preconditioner of A alone is far from the inverse of K where the volume is stiff: an eigensolver does not settle with it.
struct VolumeTangent : LinOp {
    const LinOp &A;
    const PressureUnknowns &pr;
    mutable Vec v;
    VolumeTangent(const LinOp &A_, const PressureUnknowns &p) : A(A_), pr(p) {}
    int size() const override { return A.size(); }
    void add(const Vec &x, Vec &y) const // y += B'k B x
    {
        pr.volume(x, v);
        for (size_t j = 0; j < v.size(); j++) v[j] *= pr.stiffness()[j];
        pr.force(v, y, true); // in 32 bits K is not symmetric enough for the last digits of a mode
    }
    void apply(const Vec &x, Vec &y) const override { A.apply(x, y); add(x, y); }
};
struct VolumeInverse : LinOp {
    static constexpr double tol = 1e-3;
    mutable Vec lent, b, sol;
    PressureSystem S;
    PressurePrecond P;
    VolumeInverse(const LinOp &A, const LinOp &M, const PressureUnknowns &p, const NlProj *pj) : S(A, M, p, pj, true, lent), P(S) {}
    int size() const override { return S.n; }
    void apply(const Vec &r, Vec &z) const override
    {
        b.assign((size_t)S.size(), 0.0);
        std::copy(r.begin(), r.begin() + S.n, b.begin());
        KrylovOpts ko;
        ko.tol = tol;
        ko.maxiter = 200;
        ko.restart = 40;
        ko.fine_basis = true;
        sol.assign((size_t)S.size(), 0.0);
        fgmres(S, &P, b, sol, ko);
        z.assign(sol.begin(), sol.begin() + S.n);
    }
};

} // namespace

std::vector<int> FineMatrix::drop_fixed(const std::vector<char> &fixed)
{
    const int nn = (int)first.size() - 1;
    std::vector<int> id((size_t)nn, -1), from, start(1, 0), p1(1, 0);
    for (int p = 0; p < nn; p++) {
        const size_t had = from.size();
        for (int r = first[(size_t)p]; r < first[(size_t)p + 1]; r++) if (!fixed[(size_t)r]) from.push_back(r);
        if (from.size() == had) continue;
        id[(size_t)p] = (int)start.size() - 1;
        start.push_back((int)from.size());
    }
    // The new matrix grows in the place of the old one: it never overtakes the rows still to be read
    std::vector<int> col1;
    size_t to = 0, at = 0;
    for (int p = 0; p < nn; p++) {
        const int j0 = ptr[(size_t)p], j1 = ptr[(size_t)p + 1];
        if (!val.empty())
            for (int r = first[(size_t)p]; r < first[(size_t)p + 1]; r++)
                for (int j = j0; j < j1; j++)
                    for (int c = first[(size_t)col[(size_t)j]]; c < first[(size_t)col[(size_t)j] + 1]; c++, at++)
                        if (!fixed[(size_t)r] && !fixed[(size_t)c]) val[to++] = val[at];
        if (id[(size_t)p] < 0) continue;
        for (int j = j0; j < j1; j++) if (id[(size_t)col[(size_t)j]] >= 0) col1.push_back(id[(size_t)col[(size_t)j]]);
        p1.push_back((int)col1.size());
    }
    if (!val.empty()) NoInitVec<float>(val.begin(), val.begin() + (std::ptrdiff_t)to).swap(val); // gives the rest back
    n = (int)from.size();
    first.swap(start);
    ptr.swap(p1);
    col.swap(col1);
    pattern = 0;
    return from;
}

// Where the next solve of a *DYNAMIC step starts: the solution of its system in the space of the last solutions (deflated
// start: Y. Saad, M. Yeung, J. Erhel, F. Guyomarc'h, A deflated version of the conjugate gradient algorithm, SIAM J. Sci.
// Comput. 21 (2000) 1909-1926). Between two solves nearly all of the change of the tangent is points that open or close, so
// G = P'A P is kept without the contact, and that of now is added. What else has changed makes the start only less good: the
// caller takes the residual of it with the tangent of now.
struct PastSpace {
    static constexpr int k = 12;
    std::vector<NoInitVec<float>> p;   // the solutions, a ring
    std::vector<std::vector<float>> u; // their motion at the contact
    Eigen::MatrixXd G;
    int done = 0;                      // so many added
    std::vector<char> fixed;
    std::vector<float> f;
    void clear() { p.clear(); u.clear(); done = 0; }

    // p_i'v for each kept solution. fill(l, len, b) gives v from l on, before the products of that block are taken
    template <class F> Eigen::VectorXd dots(std::ptrdiff_t n, F &&fill) const
    {
        const int nt = std::max(1, fsspin::threads());
        std::vector<Eigen::VectorXd> sum((size_t)nt);
        auto part = [&](int t) {
            Eigen::VectorXd o = Eigen::VectorXd::Zero(k);
            Eigen::VectorXf b(1024);
            const std::ptrdiff_t hi = n * (t + 1) / nt;
            for (std::ptrdiff_t l = n * t / nt; l < hi; l += 1024) {
                const std::ptrdiff_t len = std::min<std::ptrdiff_t>(1024, hi - l);
                fill(l, len, b);
                for (int i = 0; i < k; i++)
                    if (!p[(size_t)i].empty()) o[i] += (double)Eigen::Map<const Eigen::VectorXf>(p[(size_t)i].data() + l, len).dot(b.head(len));
            }
            sum[(size_t)t] = o;
        };
        fsspin::pfor(nt, part);
        for (int t = 1; t < nt; t++) sum[0] += sum[(size_t)t];
        return sum[0];
    }
    // y(i) = A d
    template <class F> void add(const NonlinearProblem &prob, const Vec &d, F &&y)
    {
        if (p.empty()) { p.resize((size_t)k); u.resize((size_t)k); G.setZero(k, k); }
        const int s = done++ % k;
        const std::ptrdiff_t n = (std::ptrdiff_t)d.size();
        p[(size_t)s].resize((size_t)n);
        float *ps = p[(size_t)s].data();
        Eigen::VectorXd g = dots(n, [&](std::ptrdiff_t l, std::ptrdiff_t len, Eigen::VectorXf &b) {
            for (std::ptrdiff_t i = 0; i < len; i++) { ps[l + i] = (float)d[(size_t)(l + i)]; b[i] = (float)y(l + i); }
        });
        if (prob.contact_motion(d.data(), u[(size_t)s])) {
            prob.contact_product(u[(size_t)s], f);
            g -= contact_row();
        }
        G.row(s) = g.transpose();
        G.col(s) = g;
    }
    Eigen::VectorXd contact_row() const // u_i'f
    {
        Eigen::VectorXd o = Eigen::VectorXd::Zero(k);
        for (int i = 0; i < k; i++)
            if (u[(size_t)i].size() == f.size())
                o[i] = (double)Eigen::Map<const Eigen::VectorXf>(u[(size_t)i].data(), (Eigen::Index)f.size()).dot(Eigen::Map<const Eigen::VectorXf>(f.data(), (Eigen::Index)f.size()));
        return o;
    }
    bool start(const NonlinearProblem &prob, const Vec &b, Vec &x)
    {
        if (p.empty()) return false;
        Eigen::MatrixXd A = G;
        for (int i = 0; i < k; i++)
            if (!u[(size_t)i].empty()) { prob.contact_product(u[(size_t)i], f); A.col(i) += contact_row(); }
        const Eigen::VectorXd g = dots((std::ptrdiff_t)b.size(), [&](std::ptrdiff_t l, std::ptrdiff_t len, Eigen::VectorXf &c) {
            for (std::ptrdiff_t i = 0; i < len; i++) c[i] = (float)b[(size_t)(l + i)];
        });
        // The vectors are far from independent: only what single precision can tell apart takes part
        Eigen::VectorXd e(k);
        for (int i = 0; i < k; i++) e[i] = A(i, i) > 0.0 ? 1.0 / std::sqrt(A(i, i)) : 0.0;
        const Eigen::MatrixXd E = e.asDiagonal() * (0.5 * (A + A.transpose())).eval() * e.asDiagonal();
        if (!E.allFinite()) return false;
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(E);
        const double cut = 1e-6 * es.eigenvalues()[k - 1];
        Eigen::VectorXd c = es.eigenvectors().transpose() * (e.asDiagonal() * g);
        for (int i = 0; i < k; i++) c[i] = es.eigenvalues()[i] > cut ? c[i] / es.eigenvalues()[i] : 0.0;
        c = (e.asDiagonal() * (es.eigenvectors() * c)).eval();
        if (!c.allFinite()) return false;
        x.resize(b.size());
        const std::ptrdiff_t n = (std::ptrdiff_t)b.size();
        const int nt = std::max(1, fsspin::threads());
        auto combine = [&](int t) {
            Eigen::VectorXd o(1024);
            const std::ptrdiff_t hi = n * (t + 1) / nt;
            for (std::ptrdiff_t l = n * t / nt; l < hi; l += 1024) {
                const std::ptrdiff_t len = std::min<std::ptrdiff_t>(1024, hi - l);
                o.setZero();
                for (int i = 0; i < k; i++)
                    if (c[i] != 0.0) o.head(len) += c[i] * Eigen::Map<const Eigen::VectorXf>(p[(size_t)i].data() + l, len).cast<double>();
                std::copy(o.data(), o.data() + len, x.data() + l);
            }
        };
        fsspin::pfor(nt, combine);
        return true;
    }
};

// Whether the loads or the supports turn back against the stretch of loading before this one: the step before, or the part
// of the step up to the last bend of an amplitude. For a free dof the force on it counts, for a held one its displacement.
struct LoadTurn {
    std::vector<float> from, last; // at the start of this stretch; the last change of it in the stretches before
    std::vector<char> held;
    bool before = false; // there is a stretch before this one

    void start(const Vec &q, const Vec &f, const std::vector<char> &fixed)
    {
        const size_t n = q.size();
        if (last.size() != n) { last.assign(n, 0.0f); from.resize(n); held = fixed; before = false; }
        for (size_t i = 0; i < n; i++) {
            if (!held[i] != !fixed[i]) last[i] = 0.0f;
            held[i] = fixed[i];
            from[i] = (float)(fixed[i] ? q[i] : f[i]);
        }
    }
    // Share of the change so far, of the forces or of the displacements, that goes against the last one
    double back(const Vec &q, const Vec &f) const
    {
        double all[2] = {0.0, 0.0}, against[2] = {0.0, 0.0};
        const double tiny[2] = {small(q, f, 0), small(q, f, 1)};
        for (size_t i = 0; i < from.size(); i++) {
            const int k = held[i] ? 1 : 0;
            const double d = (k ? q[i] : f[i]) - (double)from[i];
            if (std::fabs(d) <= tiny[k]) continue;
            all[k] += std::fabs(d);
            if (d * last[i] < 0.0) against[k] += std::fabs(d);
        }
        return std::max(all[0] > 0.0 ? against[0] / all[0] : 0.0, all[1] > 0.0 ? against[1] / all[1] : 0.0);
    }
    void end(const Vec &q, const Vec &f)
    {
        const double tiny[2] = {small(q, f, 0), small(q, f, 1)};
        for (size_t i = 0; i < from.size(); i++) {
            const double v = held[i] ? q[i] : f[i], d = v - (double)from[i];
            if (std::fabs(d) > tiny[held[i] ? 1 : 0]) last[i] = (float)d;
            from[i] = (float)v;
        }
        before = true;
    }

private:
    double small(const Vec &q, const Vec &f, int k) const // the rounding of what is kept as float
    {
        double top = 0.0;
        for (size_t i = 0; i < from.size(); i++)
            if ((held[i] ? 1 : 0) == k) top = std::max({top, std::fabs(k ? q[i] : f[i]), std::fabs((double)from[i])});
        return 1e-6 * top;
    }
};

NlSolveOut solve_nonlinear_steps(NonlinearProblem &problem, const NlSolveOpts &opt, int step_limit,
                                 NlPmg *ext_precond, Vec *out_q_committed)
{
    const double t_all0 = now_sec();
    NlSolveOut out;
    const Model &m = problem.model();
    const int n = problem.nq();
    const int n_steps_all = std::max(1, (int)m.step_data.size());
    const int n_steps = (step_limit >= 0) ? std::min(step_limit, n_steps_all) : n_steps_all;

    // Optional *EQUATION projector, rebuilt at a step that locks or frees a bolt
    std::unique_ptr<NlProj> proj;
    std::vector<int> proj_lock;
    auto step_proj = [&](int s) {
        const std::vector<int> lock = s < (int)m.step_data.size() ? m.step_data[(size_t)s].lock : std::vector<int>();
        if (s > 0 && lock == proj_lock) return;
        proj_lock = lock;
        proj.reset();
        if (m.C.empty() && lock.empty()) return;
        proj = std::make_unique<NlProj>(m, lock);
        out.equations = "projected";
    };

    double t0 = now_sec();
    std::unique_ptr<NlPmg> owned_precond;
    if (!ext_precond) owned_precond = std::make_unique<NlPmg>(m, opt.coarse);
    NlPmg &precond = ext_precond ? *ext_precond : *owned_precond;
    precond.exact.memory_left = opt.memory_left;
    // Its short solves lead to long increments, and plastic_error() does not see the plastic strain of a general law
    for (const auto &mp : m.materials)
        if (mp.law == Model::MatProps::PLASTIC) precond.exact.never();
    if (m.has_contact && m.has_plastic) precond.exact.not_unasked();
    const double dt_bco = now_sec() - t0;
    precond.t_bco = dt_bco;
    out.t_precond += dt_bco;

    const auto count_build = [&](int st_code) { // what build_or_refresh_coarse did
        if (st_code == 0) {
            out.precond_builds++;
            if (precond.amg) out.precond_info = precond.amg->info();
        } else if (st_code == 1) {
            out.precond_refreshes++;
        } else {
            out.precond_rebuilds++;
        }
    };

    Vec q_committed((size_t)n, 0.0);
    std::vector<float> dq_prev1, dq_prev2; // predictor: the last increment and the one before, kept when it leaves the step unfinished
    std::vector<float> stretch_f, stretch_stiff; // predictor under loads that turn: forces of the last state; the stiffest increment
    std::vector<float> f_limit;                  // f_ext of the last answer, see watch_stiffness
    double stretch_w = 0.0, stiff_w = 0.0;       // work of the forces' change along dq_prev1 and along stretch_stiff
    Vec q((size_t)n, 0.0), dq((size_t)n, 0.0);
    Vec du_bc((size_t)n, 0.0), rhs; // rhs: sized by the first solve that lifts a Dirichlet jump
    Vec f_int((size_t)n, 0.0), f_ext((size_t)n, 0.0);
    Vec r((size_t)n, 0.0);
    // The trial point of a line search and the vectors of a Krylov solve are never needed at the same time: they share
    // their memory. A solve destroys the trial point, and size_trial() comes before each new one.
    KrylovWorkspace kr_ws;
    kr_ws.D.reserve(4); // fcg grows the list up to this size: q_try stays where it is
    kr_ws.D.resize(1);
    Vec &q_try = kr_ws.D[0], &f_int_try = kr_ws.w, &f_ext_try = kr_ws.z, &r_try = kr_ws.r;
    Vec &k_du_bc = kr_ws.w; // needed only until the right side of the solve is built
    struct Release { // the caller of a preload goes on with this preconditioner: it must not look at kr_ws any more
        NlPmg *pre;
        ~Release() { if (pre) pre->direct->release(); }
    } release{ext_precond}; // an own one may be gone before kr_ws
    auto size_trial = [&]() {
        for (Vec *v : {&q_try, &f_int_try, &f_ext_try, &r_try}) v->resize((size_t)n);
    };
    auto eval_residual = [&](const Vec &u, double lambda, Vec &fi, Vec &fe) {
        const double t = now_sec();
        const bool ok = problem.eval_residual(u, lambda, fi, fe);
        out.t_residual += now_sec() - t;
        return ok;
    };

    int base_krylov = 0;
    const char *env_rf = std::getenv("FS_NL_REFRESH_EVERY");
    const int refresh_every_base = env_rf ? std::max(1, std::atoi(env_rf)) : opt.refresh_max_age;
    // Elastic eigenstrain (inherent strain): near-linear Newton map, so the AMG ages slowly.
    const int refresh_every = (!env_rf && problem.is_elastic_eigenstrain()) ? std::max(refresh_every_base, 24)
                                                                           : refresh_every_base;
    int last_kr_global = 0; // Krylov iterations of the last linear solve (any step / increment)
    const char *env_kr = std::getenv("FS_NL_KRYLOV");
    // Default: "auto" -> Notay FCG(1) on symmetric tangents (with seamless FGMRES fallback on indefinite),
    // FGMRES on non-symmetric tangents (follower loads / friction).
    const std::string krylov_choice = (env_kr && *env_kr) ? std::string(env_kr) : std::string("auto");
    const char *env_fcgm = std::getenv("FS_NL_FCG_M");
    const int fcg_m = (env_fcgm && *env_fcgm) ? std::clamp(std::atoi(env_fcgm), 1, 4) : 1;
    const char *env_f32o = std::getenv("FS_NL_F32_OUTER");
    const bool allow_f32_outer = !(env_f32o && std::atoi(env_f32o) == 0);
    const char *env_soft = std::getenv("FS_NL_SOFT_RATIO"); // stiff bodies held only by material this many times softer: see CoarseFactor
    const double soft_ratio = (env_soft && *env_soft) ? std::atof(env_soft) : 500.0;
    bool soft_held = false;
    const char *env_etol = std::getenv("FS_NL_ETOL_FAC");
    const double etol_fac = (env_etol && *env_etol) ? std::max(0.0, std::atof(env_etol)) : 1.0;
    // Energy error of a linear step, as in solve(); 0: down to the residual tolerance
    const char *env_letol = std::getenv("FS_NL_LIN_ETOL");
    const double lin_etol = (env_letol && *env_letol) ? std::max(0.0, std::atof(env_letol)) : 10.0 * opt.tol_f;
    const char *env_strict = std::getenv("FS_NL_STRICT_INC");
    const bool strict_inc = (env_strict && std::atoi(env_strict) != 0);
    const char *env_rfinc = std::getenv("FS_NL_RF_INC");
    const bool rf_inc = !(env_rfinc && std::atoi(env_rfinc) == 0);
    const char *env_fit0 = std::getenv("FS_NL_FULL_IT0");
    const bool full_it0 = !(env_fit0 && std::atoi(env_fit0) == 0);
    const char *env_fit0f = std::getenv("FS_NL_FULL_IT0_FAC");
    const double full_it0_fac = (env_fit0f && *env_fit0f) ? std::atof(env_fit0f) : 1e4;
    const char *env_ap = std::getenv("FS_NL_ACCEPT_PRED");
    const bool accept_pred = !(env_ap && std::atoi(env_ap) == 0);
    const char *env_rd = std::getenv("FS_NL_REFRESH_DRIFT");
    const double refresh_drift = (env_rd && *env_rd) ? std::atof(env_rd) : 0.2;
    const char *env_bm = std::getenv("FS_NL_BREAKDOWN_MAX");
    const int breakdown_max = (env_bm && *env_bm) ? std::max(1, std::atoi(env_bm)) : 40;
    // Turn (rad, about) of the shape after which the AMG is built anew on it. FS_NL_REBUILD_TURN=0: never
    const char *env_rt = std::getenv("FS_NL_REBUILD_TURN");
    const double rebuild_turn = (env_rt && *env_rt) ? std::atof(env_rt) : 0.02;
    precond.follow_shape = rebuild_turn > 0.0;
    // Measured on large rotations: residual that ends an increment the load goes on from, and the loosest linear solve after
    // the first one of an increment with the mixed tangent (looser ones leave a bending error that costs Newton iterations).
    constexpr double loose_f = 3e-2, lin_cap = 1e-3;
    constexpr int most_renewals = 6; // of the contact partners after convergence, in one try of an increment
    const char *env_mip = std::getenv("FS_NL_MIP");
    const bool allow_mip = !(env_mip && std::atoi(env_mip) == 0);
    const char *env_sl = std::getenv("FS_NL_SYM_LOADS"); // 0: the whole stiffness of a pressure that turns with its surface
    bool allow_sym = !(env_sl && std::atoi(env_sl) == 0) && krylov_choice == "auto";
    // The error of the plastic strain that an increment may add (plastic_error), and what is done with one far beyond it
    const char *env_pl = std::getenv("FS_PLASTIC_LIMIT");
    const double plastic_limit = env_pl && std::atof(env_pl) > 0.0 ? std::atof(env_pl) : 2e-3;
    const char *env_pj = std::getenv("FS_PLASTIC_REJECT"); // 0: it stays, only the next one is shorter
    const bool plastic_reject = !(env_pj && std::atoi(env_pj) == 0);
    const char *env_pe = std::getenv("FS_PLASTIC_EARLY"); // 0: only once Newton has closed it
    const bool plastic_early = !(env_pe && std::atoi(env_pe) == 0);
    F32OuterOp f32_op(problem);
    kr_ws.profile = precond.trace;
    // A FGMRES fallback (after an FCG / MINRES breakdown) grows the basis V, Z up to restart+1 vectors of nq;
    // fallbacks are rare, so the basis is freed again instead of staying live for the rest of the run.
    auto drop_fgmres_basis = [&kr_ws]() {
        std::vector<KeptVec>().swap(kr_ws.V);
        std::vector<KeptVec>().swap(kr_ws.Z);
    };
    // The vectors of the solver and of the trial point: nothing reads them between two solves, and each user sizes them
    // itself. They are given back before the results of a step, which need room of their own.
    auto drop_solver_vectors = [&]() {
        drop_fgmres_basis();
        for (std::vector<Vec> *l : {&kr_ws.D, &kr_ws.AD}) for (Vec &v : *l) Vec().swap(v);
        for (Vec *v : {&kr_ws.w, &kr_ws.z, &kr_ws.r}) Vec().swap(*v);
    };
    // Pressure that turns with the surface and friction make the tangent unsymmetric. FGMRES forgets its basis at every
    // restart and stands still where that costs hundreds of iterations: a thin plate that bends. There the unsymmetric
    // part is small, and conjugate gradients with their short recurrence get through; their residual is the real one.
    int cg_unsym = 0; // 1: they solved the last such system, -1: they failed once
    // A solve on a multigrid coarse level of an earlier tangent gets a number of iterations measured by the last whole solve
    // on a level of its own tangent. Where they do not do, the level is renewed and the solve goes on from there. This is not
    // the choice of nl_coarse_factor.hpp between the cycle and an exact factor.
    bool own_level = false;  // the coarse level is of the present tangent
    int own_iters = 0;        // iterations of the last converged solve that had such a level from its start
    bool has_yielded = false; // in an increment so far
    auto solve_unsym = [&](const LinOp &A, const LinOp *M, const Vec &b, Vec &x, KrylovOpts ko) {
        KrylovResult kr, kc;
        const int maxiter = ko.maxiter;
        int done = 0;
        if (cg_unsym <= 0) {
            ko.maxiter = std::min(maxiter, 2 * ko.restart);
            kr = fgmres(A, M, b, x, ko);
            done = kr.iters;
            const bool slow = !(kr.rel_res < 1.0) || done * std::log(ko.tol) / std::log(kr.rel_res) > 0.5 * maxiter;
            ko.maxiter = maxiter - done;
            if (kr.converged || ko.maxiter <= 0) return kr;
            ko.use_initial_guess = true;
            if (!slow || cg_unsym < 0) { kr = fgmres(A, M, b, x, ko); kr.iters += done; return kr; }
        }
        Vec x0 = x;
        ko.maxiter = maxiter;
        ko.use_initial_guess = false;
        kc = fcg(A, M, b, x, ko, 1);
        kc.iters += done;
        cg_unsym = kc.converged ? 1 : -1;
        if (kc.converged) return kc;
        if (done > 0) { x.swap(x0); ko.maxiter = maxiter - done; ko.use_initial_guess = true; }
        kr = fgmres(A, M, b, x, ko);
        kr.iters += kc.iters;
        return kr;
    };
    // FS_NL_GPU=1: large systems go to the graphics card, where the program has a solver for one (from which size: gpu_size.hpp)
    // The device takes some tenths of a second to start. Where that takes long the solves stay here until it is up.
    std::unique_ptr<NlGpuSolver> gpu;
    bool want_gpu = false;
    int gpu_lost = 0; // solves it gave back
    struct Lend { // the elements of the card to the problem, for as long as there is one
        NonlinearProblem &p;
        ~Lend() { p.use_device(nullptr); }
    } lend{problem};
    if (nl_gpu_factory && gpu_size::nonlinear(m.nq(), m.has_contact, m.has_plastic, m.has_temperature)) want_gpu = true;
    precond.for_card = want_gpu;
    // Equations, locked bolts, pressure unknowns, linear and time steps are solved here whatever the size: those keep the
    // coarse factor that is best for the CPU
    precond.card_solves = want_gpu && m.C.empty() && m.pilot_lock.empty() && !problem.pressures();
    if (precond.card_solves) {
        bool any = false;
        for (int s = 0; s < n_steps && !any; s++) any = !problem.is_linear_step(s) && !problem.is_dynamic_step(s);
        precond.card_solves = any;
    }
    // Iterations are cheap on the card and a new hierarchy is made on the CPU. With contact that takes as long as many
    // iterations: the old one stays until it has cost this many more than at its best (FS_NL_GPU_LAG, 0: renewed as on the CPU).
    const char *env_lag = std::getenv("FS_NL_GPU_LAG");
    const double gpu_lag = (env_lag && *env_lag) ? std::atof(env_lag) : 32.0;
    struct { bool on = false; double rate = 0.0, extra = 0.0; } worn; // of the solves on the card
    const auto gpu_here = [&](bool wait) { // the solves wait for it, the elements take it when it is up
        if (want_gpu && !gpu && (!nl_gpu_ready || nl_gpu_ready(wait))) {
            want_gpu = (gpu = nl_gpu_factory()) != nullptr;
            if (gpu) problem.use_device(gpu->elements());
        }
        return want_gpu && gpu;
    };
    // A x = b there. The device ends on b - A x with x in double precision and A in single, which will do for the usual
    // goals; below them the residual is taken here after each solve. What is left over goes to the device as a right side of
    // its own. false: the host has to solve, from the start.
    auto solve_gpu = [&](const LinOp &A, bool sym, bool brief, const Vec &b, Vec &x, const KrylovOpts &ko, KrylovResult &out_kr, bool &stale) {
        NlGpuSystem g;
        if (!precond.for_device(problem, g)) return false;
        g.stiff = m.springs.empty() && !m.has_contact;
        const auto lost = [&](const char *why) {
            if (precond.trace) std::fprintf(stderr, "  [G] back to the host: %s\n", why);
            if (++gpu_lost >= 3) { problem.use_device(nullptr); gpu.reset(); want_gpu = false; }
            return false;
        };
        if (!gpu->prepare(g)) return lost("the system");
        KrylovOpts kg = ko;
        kg.ref_norm = ko.ref_norm > 0.0 ? ko.ref_norm : blas::norm(b);
        if (!(kg.ref_norm > 0.0)) return false;
        const size_t nn = b.size();
        Vec &res = kr_ws.r, e;
        KrylovResult sum;
        double rel = blas::norm(b) / kg.ref_norm; // of the residual of x
        bool res_here = false;
        const auto residual = [&] {
            res.resize(nn);
            A.apply(x, res);
            nl_vfor((std::ptrdiff_t)nn, [&](std::ptrdiff_t i) { res[(size_t)i] = b[(size_t)i] - res[(size_t)i]; });
            res_here = true;
        };
        const auto solve = [&](bool cg, KrylovOpts &k, KrylovResult &kr) { // x += A^-1 (b - A x), and the new residual
            const bool first = sum.iters == 0;
            if (!first && !res_here) residual();
            if (!gpu->solve(cg, first ? b : res, first ? x : e, k, kr)) return false;
            res_here = false;
            sum.iters += kr.iters;
            if (!first) nl_vfor((std::ptrdiff_t)nn, [&](std::ptrdiff_t i) { x[(size_t)i] += e[(size_t)i]; });
            rel = kr.rel_res;
            if (ko.tol < 1e-6) { residual(); rel = blas::norm(res) / kg.ref_norm; }
            return std::isfinite(rel);
        };
        bool cg = sym || cg_unsym == 1;
        double goal = ko.tol; // what the stop on the energy left stands
        for (int round = 0; round < 6; round++) {
            const double before = rel;
            KrylovResult kr;
            const int left = ko.maxiter - sum.iters;
            if (left <= 0) return lost("too many iterations");
            kg.maxiter = !sym && !cg && cg_unsym == 0 ? std::min(left, 2 * ko.restart) : left;
            if (!solve(cg, kg, kr)) return lost("no result");
            kg.etol = 0.0;
            if (cg && kr.converged) goal = std::max(goal, std::min(kr.rel_res, 0.3));
            if (precond.trace) std::fprintf(stderr, "  [G] residual %.2e, from the device %.2e\n", rel, kr.rel_res);
            if (rel <= 1.5 * goal) {
                if (!sym && cg) cg_unsym = 1;
                sum.converged = true;
                break;
            }
            if (cg && kr.breakdown) {
                if (sym && !brief) return lost("not positive definite");
                if (!sym) cg_unsym = -1;
                cg = false;
                if (sym) { // as on the host: a step good to a digit is enough here
                    kg.maxiter = std::min(ko.maxiter, breakdown_max);
                    if (!m.has_contact) { kg.restart = std::min(ko.restart, 10); kg.tol = goal = std::max(ko.tol, 0.3); }
                    if (rel > goal && !solve(false, kg, kr)) return lost("no result");
                    if (rel > std::max(1.5 * goal, 0.3)) return lost("indefinite");
                    if (rel > 1.5 * goal) stale = precond.age > 0;
                    sum.converged = true;
                    break;
                }
                continue;
            }
            if (!sym && !cg && cg_unsym == 0 && !kr.converged) { // the forecast of solve_unsym
                if (!(rel < 1.0) || sum.iters * std::log(ko.tol) / std::log(rel) > 0.5 * ko.maxiter) cg = true;
                else cg_unsym = -1;
                continue;
            }
            if (!(rel < 0.5 * before)) return lost("no gain");
        }
        if (!sum.converged) return lost("not converged");
        sum.rel_res = rel;
        sum.final_res = rel * kg.ref_norm;
        out_kr = sum;
        return true;
    };
    const char *env_rc = std::getenv("FS_NL_REDUCED");
    const bool use_reduced = !(env_rc && std::atoi(env_rc) == 0);
    const char *env_rs = std::getenv("FS_RC_SYM_IT");
    const int reduced_sym_it = env_rs && *env_rs ? std::atoi(env_rs) : 2;
    const char *env_through = std::getenv("FS_NL_THROUGH"); // 1: bodies may go through each other (for tests)
    const bool hold_passed = !(env_through && std::atoi(env_through) != 0);
    ContactPassed went; // through a contact partner, in the tries of the increment being solved
    bool unsettled = false; // the last try ended on contact partners that change for ever
    std::vector<int> pressed; // points under pressure, of each contact pair, at the end of this increment
    const double held = std::numeric_limits<double>::infinity();
    std::vector<double> parted; // of each pair: held, or where in the step it was found without pressure, -1 if it never had any
    std::vector<char> came_off; // pairs without any at the end of every try of the increment being solved
    int reduced_cuts = 0; // cutbacks in a row after the reduced space did not get through
    bool reduced_off = false; // it did not get through in this step
    LoadTurn load_turn;
    std::vector<FrictionPath> paths;
    struct PathOff { double moved = 0.0, off = 0.0, turn = 0.0, held = 0.0; };
    std::vector<char> carried; // friction_pairs at the end of the last increment
    std::vector<PathOff> path_off; // of each contact pair; the last three count from the start of the step
    bool path_cut = false;    // an increment of this step was too large for the path of the friction
    double late_share = 0.125; // what is left of an increment cut for late contact: an eighth the first time in a step, then half
    bool path_free = false;   // the smaller increments did not get through: the rest of the step goes without them
    Vec q_reduced; // Newton's point when the reduced space took over
    ReducedContact reduced; // its directions serve all increments and steps with the same supports
    reduced.memory_left = opt.memory_left;
    CgRecycle lin_rec; // directions of the first linear step, for the steps after it with the same tangent and supports
    std::vector<char> lin_fixed;
    RigidBalance rigid; // of the current tangent and supports; empty: to be built
    // The results of a step need memory of their own, at the end of it: the vectors of the solves are free by then, and
    // after the last step so is all that led to the solution.
    auto make_room = [&](int s) {
        if (!opt.on_step_end) return;
        Vec().swap(rhs);
        if (s + 1 < n_steps) { // a linear step starts from q_committed alone and sizes these itself
            if (problem.is_linear_step(s + 1) && !problem.is_perturbation_step(s) && !problem.is_perturbation_step(s + 1) && !problem.is_dynamic_step(s + 1))
                for (Vec *v : {&q, &dq, &f_int, &f_ext, &r}) Vec().swap(*v);
            return;
        }
        if (ext_precond) return;
        for (Vec *v : {&q, &du_bc, &f_int, &f_ext, &r, &q_reduced}) Vec().swap(*v);
        for (auto *v : {&dq_prev1, &dq_prev2, &stretch_f, &stretch_stiff}) std::vector<float>().swap(*v);
        if (!problem.is_perturbation_step(s)) Vec().swap(dq); // there it is the solution
        lin_rec.clear();
        if (!precond.trace) owned_precond.reset();
        if (opt.last_use) problem.release_solve();
    };
    PressureUnknowns *const pr_all = problem.pressures();
    Vec r_mix, r_mix_try; // the residual with the pressure unknowns, and right side of PressureSystem
    Vec dp_mix;                  // the pressures of its solution
    if (pr_all) // vectors that change places with those of the solver get its length
        for (Vec *v : {&dq, &f_int, &f_ext, &r, &kr_ws.w, &kr_ws.z, &kr_ws.r, &r_mix}) v->reserve((size_t)n + (size_t)pr_all->count());

    // Largest nodal force of the accepted increments so far. A part unloaded to nothing keeps only the rounding of its
    // stresses as force, so a residual is never measured against less than a thousandth of what the part has carried.
    double f_top = 0.0;

    Vec v_committed;       // velocity at the end of a *DYNAMIC step that was solved as a whole
    bool v_known = true;   // false: the last step was a *DYNAMIC one solved time step by time step
    const char *env_tb = std::getenv("FS_NL_TIME_BASIS"); // 0: every time step for itself
    const bool time_basis = !(env_tb && std::atoi(env_tb) == 0);

    const Model::StepData *seen_supports = nullptr; // the step whose supports were last asked whether they hold the model

    int du_bad = 0; // starts from path_du in a row that were refused or did not converge
    Vec q_path;     // such a start, or the normal one while it is tried
    std::vector<PairingSave> pairing_begin, pairing_norm;
    // Two that fail in a row are followed by increments without one, first 2 and then 4: where the coarse mesh is off, contact that
    // closes or a part that yields through, says nothing of the rest of the path. One more after the second pause ends them
    int du_wait = 0, du_pause = 0;
    bool just_cut = false; // the increment at hand is the rest of one that did not converge
    auto du_failed = [&]() {
        if (++du_bad < 2) return;
        if (du_pause == 4) { out.du_dropped = true; return; }
        du_bad = 1;
        du_wait = du_pause = du_pause ? 4 : 2;
        out.du_pauses++;
    };

    for (int s = 0; s < n_steps; s++) {
        problem.begin_step(s);
        reduced_off = false;
        path_cut = path_free = false;
        late_share = 0.125;
        double f_ref_step = std::max(problem.force_ref_norm(), 1e-3 * f_top);
        const bool pert_step = problem.is_perturbation_step(s);
        const bool dyn = problem.is_dynamic_step(s);
        const bool lin_sys = problem.is_linear_step(s); // the equations of an increment are linear
        const bool lin_step = lin_sys && !dyn;          // one increment solves the step
        precond.many_solves = !lin_step && !dyn; // the mass keeps the solves of a time step short: smoothing made them longer
        precond.lz_max = lin_step ? 24 : 5;
        const auto &sd = (s < (int)m.step_data.size()) ? m.step_data[s] : Model::StepData{};
        if (s == 0 && lin_step && !precond.built) {
            bool all = true; // a tangent that changes would need the factor anew
            for (int z = 1; z < n_steps && all; z++) all = problem.is_linear_step(z);
            double gap = 1.0;
            const double t_soft = now_sec();
            soft_held = all && hangs_on_soft(m, problem.supports(), m.step_data.empty() ? nullptr : &m.step_data[0], soft_ratio, gap);
            if (precond.trace && all) std::fprintf(stderr, "  [C] stiffnesses %.3g apart%s, asked in %.3f ms\n", gap, soft_held ? ", stiff bodies hang on soft ones" : "", 1e3 * (now_sec() - t_soft));
            if (soft_held) precond.exact.at_once(m.nq());
        }
        precond.large_def = !dyn && (s < (int)m.step_data.size() ? (bool)sd.nlgeom : m.has_nlgeom);
        const auto &sfix = problem.step_fixed();
        PressureUnknowns *const pr = pert_step || lin_sys ? nullptr : pr_all;
        problem.enable_mixed_tangent(allow_mip && !dyn && !lin_sys && !pert_step && !m.has_contact);
        problem.symmetric_loads(allow_sym && !lin_sys && !pert_step);
        // With the mixed tangent the residual may rise far on the way to the solution: full steps, no line search on it.
        const bool mip_full = problem.mixed_tangent() && !m.has_hyperelastic && !pr;
        if (pr_all) pr_all->hold(pr != nullptr);
        // Norm of the residual rc (that of the pressures the displacements give) after the share a of the last step, with
        // the pressure unknowns instead, and of the volume errors; rm: the forces of it.
        auto mixed = [&](double a, const Vec &rc, Vec &rm) {
            rm = rc;
            const double v = pr->mismatch(a, rm);
            if (proj) proj->project(rm);
            return std::hypot(free_norm(rm, sfix), v);
        };
        step_proj(s);

        bool fix_changed = false;
        precond.sync_fixed(sfix, fix_changed);
        if (proj) proj->set_fixed(sfix);
        if (proj) proj->keep(m.C.size(), pert_step ? Vec(q_committed.size(), 0.0) : q_committed); // a perturbation counts from the end of the last step
        // Change of the fixed dofs (and of the free dofs that *EQUATION ties to them) that brings v to load factor lam.
        auto gap_to = [&](double lam, const Vec &v) {
            const double g = problem.dirichlet_gap(lam, v, du_bc);
            return proj ? std::max(g, proj->lift(v, du_bc)) : g;
        };
        // The residual on the free dofs, projected; returns its norm
        auto free_residual = [&](const Vec &fe, const Vec &fi, Vec &res) {
            double rn = 0.0;
            build_free_residual(fe, fi, sfix, res, rn);
            if (proj) { proj->project(res); rn = free_norm(res, sfix); }
            return rn;
        };

        if (pert_step) {
            // *STEP, PERTURBATION: single linear solve on frozen K_T(q_committed); does NOT mutate q_committed or commit state.
            t0 = now_sec();
            const LinOp &KT = problem.update_tangent(q_committed, 1.0);
            out.t_tangent += now_sec() - t0;

            t0 = now_sec();
            const bool pat_changed = problem.coarse_pattern_changed();
            const double drift = precond.diag_drift(problem.fine_diag());
            if (!precond.built || fix_changed || pat_changed || drift >= 0.05) {
                const int st_code = precond.build_or_refresh_coarse(problem, fix_changed || pat_changed || precond.amg_fixed_stale());
                fix_changed = false;
                count_build(st_code);
            }
            precond.update_fine(problem, KT, problem.fine_diag(), problem.mean_diag(), true);
            out.t_precond += now_sec() - t0;

            t0 = now_sec();
            problem.eval_perturbation_rhs(f_ext, du_bc);
            out.t_residual += now_sec() - t0;

            double bc_gap = 0.0;
            for (int i = 0; i < n; i++)
                if (sfix[i]) bc_gap = std::max(bc_gap, std::fabs(du_bc[i]));
            if (proj) bc_gap = std::max(bc_gap, proj->lift(Vec((size_t)n, 0.0), du_bc));
            rhs.resize((size_t)n);
            if (bc_gap > 1e-12) {
                k_du_bc.resize((size_t)n);
                problem.apply_tangent_unmasked(du_bc, k_du_bc);
                nl_vfor(n, [&](std::ptrdiff_t i) { rhs[i] = sfix[i] ? 0.0 : (f_ext[i] - k_du_bc[i]); });
            } else {
                nl_vfor(n, [&](std::ptrdiff_t i) { rhs[i] = sfix[i] ? 0.0 : f_ext[i]; });
            }
            if (proj && proj->valid) proj->project(rhs);

            std::unique_ptr<NlProjOp> pKT, pM;
            const LinOp *Aop = &KT, *Mop = &precond;
            if (proj && proj->valid) {
                pKT = std::make_unique<NlProjOp>(KT, *proj);
                pM = std::make_unique<NlProjOp>(precond, *proj);
                Aop = pKT.get();
                Mop = pM.get();
            }

            KrylovOpts ko;
            ko.tol = std::min(0.2 * opt.tol_f, 1e-8);
            ko.etol = 0.0;
            ko.maxiter = opt.max_krylov;
            ko.restart = opt.fgmres_restart;
            ko.fixed_M = true;
            ko.use_initial_guess = false;
            ko.verbose = false;
            ko.ws = &kr_ws;

            const bool use_fcg_p = (krylov_choice == "auto" || krylov_choice == "fcg") && problem.tangent_is_symmetric();
            t0 = now_sec();
            auto run = [&] {
                KrylovResult k1;
                ko.use_initial_guess = false;
                if (krylov_choice == "minres" && problem.tangent_is_symmetric()) {
                    k1 = minres(*Aop, Mop, rhs, dq, ko);
                    if (k1.breakdown && !k1.converged) {
                        ko.use_initial_guess = false;
                        KrylovResult k2 = fgmres(*Aop, Mop, rhs, dq, ko);
                        drop_fgmres_basis();
                        k2.iters += k1.iters;
                        k1 = k2;
                    }
                } else if (use_fcg_p) {
                    k1 = fcg(*Aop, Mop, rhs, dq, ko, fcg_m);
                    if (k1.breakdown && !k1.converged) {
                        ko.use_initial_guess = (k1.iters > 1);
                        KrylovResult k2 = fgmres(*Aop, Mop, rhs, dq, ko);
                        drop_fgmres_basis();
                        k2.iters += k1.iters;
                        k1 = k2;
                    }
                } else {
                    k1 = fgmres(*Aop, Mop, rhs, dq, ko);
                }
                return k1;
            };
            KrylovResult kr = run();
            if (!kr.converged) { // once more with the factor, as in the Newton loop: thin parts, nearly incompressible ones
                auto begin = [&] {
                    const bool rows = proj && proj->valid;
                    precond.direct->begin_solve(problem, sfix, q_committed, true, false, rows ? &proj->C : nullptr, false, false, kr_ws);
                };
                ko.maxiter = std::max(opt.max_krylov, 200);
                begin();
                precond.direct->end_solve(false);
                while (!kr.converged && precond.direct->rescue()) {
                    begin();
                    const int before = kr.iters;
                    kr = run();
                    kr.iters += before;
                    precond.direct->end_solve(false);
                }
            }
            out.t_krylov += now_sec() - t0;
            if (!kr.converged && !(kr.rel_res <= 0.2 * opt.tol_f))
                fail("perturbation step " + std::to_string(s + 1) + ": its linear equations did not converge: " + std::to_string(kr.iters) + " iterations, relative residual " + std::to_string(kr.rel_res));

            if (proj && proj->valid) proj->project(dq);
            nl_vfor(n, [&](std::ptrdiff_t i) { dq[i] = sfix[i] ? du_bc[i] : dq[i] + du_bc[i]; });

            problem.end_step(s);
            drop_solver_vectors();
            make_room(s);
            if (opt.on_step_end) opt.on_step_end(s, dq);
            if (opt.keep_q) out.q.push_back(dq);
            out.rel_res.push_back(kr.rel_res);
            out.incs_per_step.push_back(1);
            out.cutbacks_per_step.push_back(0);
            out.newton_per_step.push_back(1);
            out.krylov_per_step.push_back(kr.iters);
            out.total_incs += 1;
            out.total_newton += 1;
            out.total_krylov += kr.iters;
            continue;
        }

        const double t_end = sd.t_end > 0.0 ? sd.t_end : 1.0;
        double dt = lin_step ? t_end : std::min(sd.dt0 > 0.0 ? sd.dt0 : t_end, t_end);
        const LinOp *K_dyn = nullptr; // linear *DYNAMIC step: the operator of the time step dt_K, kept while that holds
        double dt_K = 0.0;
        const double dt_min = std::min(sd.dt_min > 0.0 ? sd.dt_min : 1e-5 * t_end, dt);
        const double dt_max = std::min(sd.dt_max > 0.0 ? sd.dt_max : t_end, t_end);
        const int max_inc = std::max(1, sd.max_inc);
        // First increment = largest increment, shorter than the step: the deck sets the length, not the solver
        const bool set_length = sd.direct || (dt_max < t_end * (1.0 - 1e-9) && dt >= dt_max * (1.0 - 1e-9));
        precond.exact.set_increments = set_length ? t_end / dt : 0.0;
        // Returns that follow the strain: the lengths come from the error of the returns, the same in every increment, and not
        // from the iterations. Where contact grows most of the error arises in the first few increments, so the step starts short
        const bool by_error = problem.follows_strain() && !lin_step && !set_length;
        const double err_goal = m.has_contact ? 0.012 : 0.1;

        // Friction remembers the way from the first touch on, and where a part yields the stress keeps what that way was: an
        // increment in which a pair with friction carries for the first time in this step is solved again in four equal parts.
        // Its mark is set by increments that were taken, not by those tried. A length that the deck sets stays
        const bool touch_place = m.has_contact && m.has_plastic && !lin_step && !lin_sys && !dyn && !pert_step;
        const bool touch_watch = touch_place && !set_length;
        bool placed = false; // such a pair knows where it touches in the increment at hand, which stays in one part
        std::vector<char> touch_mark = s == 0 ? std::vector<char>() : carried, touch_pairs;
        struct { bool open = false; double t0 = 0.0, end = 0.0, dt = 0.0; std::vector<size_t> pairs; } split; // dt: the length planned before
        const auto part_end = [&](int k) { return k == 4 ? split.end : split.t0 + 0.25 * k * (split.end - split.t0); };
        // The four parts are that short start already: only a pair without friction, which is never split, needs both
        bool short_start = by_error && m.has_contact && !touch_watch;
        for (const auto &cp : m.contacts) short_start = short_start || (by_error && !(cp.has_friction && cp.mu_fric > 0.0));
        if (short_start) dt = std::max(dt_min, 0.25 * dt);

        double t_cur = 0.0;
        for (double &x : parted) if (x != held) x = std::min(x, 0.0); // parted before this step
        double dt_prev = 0.0;
        // Where a part yields, longer increments are another answer; without it the lengths of contact follow the effort alone
        const bool contact_free = m.has_contact && !m.has_plastic && !m.has_law;
        // The guard against a first step that slams into the partner changes the way to the balance only: yielding parts have it too
        const bool slam_guard = m.has_contact && !m.has_law;
        // A part that nothing touches or holds has no stiffness against its own motion: the solve throws it 1e13 mm away.
        double model_size = 0.0;
        if (m.has_contact) {
            double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
            for (size_t i = 0; i < m.X.size(); i++) { lo[i % 3] = std::min(lo[i % 3], (double)m.X[i]); hi[i % 3] = std::max(hi[i % 3], (double)m.X[i]); }
            model_size = std::hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
        }
        auto flies = [&](const Vec &v, const Vec *from) {
            const double most = 1e3 * model_size;
            for (int i = 0; i < n; i++) if (!(std::fabs(v[(size_t)i] - (from ? (*from)[(size_t)i] : 0.0)) <= most)) return true;
            return false;
        };
        double dt_full = dt; // the longest length that has converged, or the deck's
        double t_hist1 = 0.0, t_hist2 = 0.0;
        double err_cur = 0.0, err_hist1 = 0.0, err_hist2 = 0.0;
        int inc_done = 0, cutbacks = 0, step_newton = 0, step_krylov = 0;
        double last_rel_res = 0.0;
        bool looked = dyn; // for a loose part, once in a step that gets into trouble; its mass holds a moving part
        std::string loose_why;
        bool lin_failed = false; // the last solve of a linear step, with the factor too: no other way is left
        std::vector<double> step_bps;
        if (!lin_step && !dyn) problem.step_time_breakpoints(s, step_bps);
        // Where the load turns back is only looked at with friction, and only where a stretch of loading comes before another
        const bool watch_turn = !dyn && !lin_sys && !pert_step && m.has_contact && problem.is_path_dependent() && (n_steps > 1 || !step_bps.empty());
        bool turned = false;
        bool du_retry = false; // this increment found no balance from path_du
        // Two increments of a step that began from path_du and were cut: the rest of the step begins from the normal start
        int du_cuts = 0;
        auto du_cut = [&](bool from_path) { if (from_path && ++du_cuts == 2) out.du_dropped_steps++; };
        // Where the sliding turns to the side, the turn within an increment sets its length (friction_turn). A direction that
        // jumps at once stays as wrong in a shorter increment: then it is taken, and the length before the cuts comes back.
        constexpr double turn_most = 0.02; // the error it leaves is of the size of the turn: under 0.6 % of the movement, 0.2 % of the stress in a turn by 90 degrees
        // Once the load has turned back, a point that lifted is not held by where it left the ground: when it touches again its
        // friction starts from nothing and follows its motion from there (friction_starts_here), for the rest of the step.
        // Over time that holds from the start: a time step is short, and a part comes back with its speed, from wherever it went.
        // CalculiX keeps the slip of the place where the point left the ground, in a step over time too: there we differ from it.
        bool late_here = dyn;
        bool hold_next = false; // the next try of an increment starts with points that do not slide
        Vec q_again; // the answer with the other friction: the increment starts from it when it is solved again, with the contact in place
        double turn_was = 0.0, turn_ratio = 1.0, turn_dt = 0.0; // the turn of the last try of this increment, the length of this one against it, the length of the first
        // Once a contact slides as a whole, the error of its friction moves the part as far as the load of this step does:
        // by the slip for the whole load at the rate of the increment, times the share of the friction that is off. Over the
        // largest displacement of the two faces against each other. A sign that the result is not proven
        // because the path matters, not an estimate of its error. Blocks that turn by 90 degrees, with their springs beside the
        // middle, displacement off / this number: own increments 17 % / 0.64, 1.6 % / 0.05, 1.1 % / 0.08, 0.5 % / 0.13,
        // 0.01 % / 0.74; 4 fixed increments 7.7 % / 0.15, 5.4 % / 0.23, 3.9 % / 0.30. A straight way back in 10 fixed
        // increments is exact and gives 0.43.
        const bool watch_path = !dyn && !lin_sys && !pert_step && m.has_contact && problem.is_path_dependent();
        constexpr double off_most = 0.12;
        for (PathOff &o : path_off) o.off = o.turn = o.held = 0.0;
        int late_its = 0; // Newton steps after the point where a renewal of the partners would have ended the increment
        if (watch_turn) load_turn.start(q_committed, f_ext, sfix);
        else load_turn = {};
        auto turned_back = [&]() {
            if (!turned && watch_turn && load_turn.before) turned = load_turn.back(q, f_ext) > 0.01 || problem.friction_along() < 0.0;
            return turned;
        };

        if (!dyn) { v_committed.clear(); v_known = true; }
        // A linear *DYNAMIC step as a whole (nl_timebasis.hpp); true when the step is done.
        auto solve_as_a_whole = [&]() -> bool {
            // The time steps, as the loop below takes them
            std::vector<TimeBasis::Inc> inc;
            double t = 0.0, d = dt;
            std::map<double, int> lengths;
            while (t < t_end - 1e-12 * t_end) {
                if ((int)inc.size() >= std::min(max_inc, 50000)) return false;
                const bool start = inc.empty();
                double dt_try = start ? 1e-3 * d : inc.size() == 1 ? d - t : d;
                bool hit = false;
                for (double tp : sd.out_times)
                    if (tp > t + 1e-6 * d && tp < t_end) {
                        if (t + dt_try >= tp - 1e-6 * d) { hit = std::fabs(tp - t - dt_try) > 1e-6 * d; dt_try = tp - t; }
                        break;
                    }
                if (t + dt_try > t_end - 1e-6 * d) dt_try = t_end - t;
                if (t + dt_try > t_end - 1e-12 * t_end) { dt_try = t_end - t; hit = false; }
                t = (t + dt_try >= t_end - 1e-12 * t_end) ? t_end : t + dt_try;
                // Lengths that differ by rounding alone share one small factorization
                if (!start) {
                    auto it = lengths.lower_bound(dt_try * (1.0 - 1e-9));
                    if (it != lengths.end() && it->first <= dt_try * (1.0 + 1e-9)) dt_try = it->first;
                    lengths[dt_try]++;
                }
                inc.push_back({t, dt_try, start});
                if (!sd.direct && !hit) d = std::min(dt_max, d * 1.5);
            }
            if (inc.size() < 4) return false;
            double dtA = 0.0;
            int most = 0;
            for (const auto &kv : lengths) if (kv.second >= most) { most = kv.second; dtA = kv.first; }

            TimeBasis::Shapes loads, supports;
            t0 = now_sec();
            const bool fits = problem.dynamic_shapes(q_committed, loads, supports);
            out.t_residual += now_sec() - t0;
            if (!fits) return false;
            if (proj) {
                Vec none((size_t)n, 0.0);
                if (proj->lift(q_committed, none) > 1e-9 * blas::norm(q_committed)) return false;
                for (auto &sh : supports) proj->follow(sh.second);
            }

            problem.begin_increment(dtA, false, true);
            t0 = now_sec();
            const LinOp &KT = problem.update_tangent(q_committed, 0.0);
            out.t_tangent += now_sec() - t0;
            if (!problem.tangent_is_symmetric()) return false;

            // About a hundred solves with one matrix: a factor pays unless it is very large. Then no hierarchy is needed.
            t0 = now_sec();
            SpChol<float> chol;
            SpChol<float>::Work chol_work;
            FineMatrix F;
            bool factored = false;
            double given_back = 0.0; // bytes of the matrix, which goes once it is factored
            std::vector<int> long_rows;
            const char *tg = std::getenv("FS_NL_TB_GAIN");
            const double tie_gain = tg ? std::atof(tg) : 1000.0;
            const char *tb_direct = std::getenv("FS_NL_TB_DIRECT");
            if (problem.fine_tangent_ready() && !(tb_direct && std::atoi(tb_direct) == 0)) {
                if (problem.assemble_fine_tangent(F, false)) {
                    if (proj && proj->valid) add_row_springs(F, proj->C, false, long_rows);
                    const std::vector<int> rows = F.drop_fixed(sfix);
                    F.analyze(chol, CholTeam::spin, std::max(1, fsspin::threads()));
                    chol.embed(rows);
                    const double iterate = 4e-4 * n / std::max(1, fsspin::threads()); // seconds, at the least
                    const double factor = chol.flops() / (20e9 * std::max(1, fsspin::threads()));
                    const double t1 = now_sec();
                    if (4.0 * (double)chol.nnz() < 3e9 && factor < iterate && long_rows.size() <= 128) {
                        F = FineMatrix();
                        problem.stiffen_ties(tie_gain);
                        problem.assemble_fine_tangent(F, true);
                        problem.stiffen_ties(0.0);
                        problem.drop_fine_pattern();
                        if (proj && proj->valid) add_row_springs(F, proj->C, true, long_rows);
                        F.drop_fixed(sfix);
                        const double t2 = now_sec();
                        const mem::Proc m1 = opt.verbose ? mem::proc() : mem::Proc();
                        factored = F.factor(chol, CholTeam::spin, std::max(1, fsspin::threads()));
                        if (opt.verbose)
                            std::fprintf(stderr, "  time basis: factor of %d unknowns, %.1f M entries, %.1f Gflop: ordering %.2f s, matrix %.2f s, factor %.2f s%s\n",
                                         F.n, 1e-6 * (double)chol.nnz(), 1e-9 * chol.flops(), t1 - t0, t2 - t1, now_sec() - t2, factored ? "" : " (failed)");
                        if (opt.verbose) {
                            const mem::Proc m2 = mem::proc();
                            std::fprintf(stderr, "  time basis: memory %.0f MB with the matrix, %.0f after the factorization, peak %.0f before it and %.0f after\n",
                                         m1.ws, m2.ws, m1.peak_ws, m2.peak_ws);
                        }
                    }
                }
            }
            given_back = (double)((F.ptr.capacity() + F.col.capacity()) * sizeof(int) + F.val.capacity() * sizeof(float));
            F = FineMatrix();
            out.t_precond += now_sec() - t0;
            if (factored) out.precond_builds++;
            t0 = now_sec();
            if (!factored) {
            const int st_code = precond.build_or_refresh_coarse(problem, fix_changed || problem.coarse_pattern_changed() ||
                                                                          precond.amg_fixed_stale());
            fix_changed = false;
            count_build(st_code);
            precond.update_fine(problem, KT, problem.fine_diag(), problem.mean_diag(), true);
            }
            out.t_precond += now_sec() - t0;

            t0 = now_sec();
            struct CholOp : LinOp {
                const SpChol<float> &c;
                SpChol<float>::Work &w;
                CholOp(const SpChol<float> &c_, SpChol<float>::Work &w_, int n_, const std::vector<char> &fix_, double md_)
                    : c(c_), w(w_), n(n_), fix(fix_), md(md_) {}
                int n;
                const std::vector<char> &fix; // not in the factor
                double md;
                int size() const override { return n; }
                void apply(const Vec &x, Vec &y) const override {
                    y.resize(x.size());
                    c.solve(1, x.data(), n, y.data(), n, w);
                    for (size_t i = 0; i < fix.size(); i++) if (fix[i]) y[i] = x[i] / md;
                }
            } chol_op(chol, chol_work, n, sfix, problem.mean_diag());
            const LinOp *A = &KT;
            if (!factored && allow_f32_outer && precond.use_f32_smooth) { // the solves are loose
                f32_op.sfix = &sfix;
                f32_op.md = problem.mean_diag();
                A = &f32_op;
            }
            const NlProj none(m, {});
            const NlProj &pj = proj ? *proj : none;
            auto onto = [&](Vec &x) {
                nl_vfor(n, [&](std::ptrdiff_t i) { if (sfix[i]) x[i] = 0.0; });
                if (proj) proj->project(x);
            };
            const NlProjOp Ap(*A, pj), Pp(factored ? (const LinOp &)chol_op : (const LinOp &)precond, pj);

            struct MassOp : LinOp {
                const NonlinearProblem &p;
                explicit MassOp(const NonlinearProblem &p_) : p(p_) {}
                int size() const override { return p.nq(); }
                void apply(const Vec &x, Vec &y) const override { p.dynamic_apply(1, x, y); }
            } mass(problem);
            struct DiagOp : LinOp {
                Vec d;
                int size() const override { return (int)d.size(); }
                void apply(const Vec &x, Vec &y) const override { y.resize(x.size()); for (size_t i = 0; i < x.size(); i++) y[i] = x[i] / d[i]; }
            } diag;
            if (!problem.dynamic_mass_diag(diag.d)) return false;
            const NlProjOp Mp(mass, pj), Dp(diag, pj);
            auto solve_start = [&](const LinOp *S0, double k_share, const Vec &b, Vec &x, double to) {
                KrylovOpts ko;
                ko.tol = to;
                ko.maxiter = 300;
                ko.ws = &kr_ws;
                DiagOp with_k;
                if (S0) { // the stiffness of a spring or a tie is far above the mass, even within the first increment
                    const Vec &kd = problem.fine_diag();
                    with_k.d.resize(diag.d.size());
                    for (size_t i = 0; i < diag.d.size(); i++) with_k.d[i] = diag.d[i] + k_share * kd[i];
                }
                const NlProjOp Wp(with_k, pj);
                const KrylovResult kr = fcg(S0 ? *S0 : (const LinOp &)Mp, S0 ? &Wp : &Dp, b, x, ko, 1);
                if (opt.verbose && !kr.converged) std::fprintf(stderr, "  time basis: accelerations of the first increment open after %d iterations, residual %.1e\n", kr.iters, kr.rel_res);
                onto(x);
                if (factored) drop_solver_vectors(); // the basis needs the room
                return kr.converged;
            };

            TimeBasis tb(problem, onto);
            tb.set_tol(opt.tol_f);
            if (const char *e = std::getenv("FS_NL_TB_ITOL")) tb.itol = std::atof(e);
            // All threads work at one pass over the factor, for up to 16 columns
            const int chol_nt = std::max(1, fsspin::threads());
            auto chol_solve = [&](int k, const double *const *b, double *const *x) {
                // The fixed dofs are not in the factor: the mean diagonal alone, as in KT
                const double md = problem.mean_diag();
                for (int j = 0; j < k; j++) {
                    const double *bj = b[j];
                    double *xj = x[j];
                    nl_vfor(n, [&](std::ptrdiff_t i) { if (sfix[(size_t)i]) xj[i] = bj[i] / md; });
                }
                chol.solve_columns(k, b, x, chol_work, CholTeam::spin, chol_nt);
            };
            // With the long rows C x = 0: x = y - Y (C Y)^-1 C y, y = A^-1 b, Y = A^-1 C'
            const int nr = (int)long_rows.size();
            NoInitVec<double> Yr;
            Eigen::LDLT<Eigen::MatrixXd> Sr;
            auto rows_of = [&](int k, const double *const *x) {
                Eigen::MatrixXd g(nr, k);
                for (int j = 0; j < k; j++)
                    for (int i = 0; i < nr; i++) {
                        double s_ = 0.0;
                        for (const auto &t_ : pj.C[(size_t)long_rows[(size_t)i]]) s_ += t_.second * x[j][(size_t)t_.first];
                        g(i, j) = s_;
                    }
                return g;
            };
            bool all_direct = factored;
            if (all_direct && nr > 0) {
                Vec Ct((size_t)nr * (size_t)n, 0.0);
                for (int i = 0; i < nr; i++) for (const auto &t_ : pj.C[(size_t)long_rows[(size_t)i]]) Ct[(size_t)i * (size_t)n + (size_t)t_.first] += t_.second;
                Yr.resize(Ct.size());
                std::vector<const double *> from;
                std::vector<double *> to;
                for (int i = 0; i < nr; i++) { from.push_back(Ct.data() + (size_t)i * (size_t)n); to.push_back(Yr.data() + (size_t)i * (size_t)n); }
                chol_solve(nr, from.data(), to.data());
                const Eigen::MatrixXd S_ = rows_of(nr, to.data());
                Sr.compute(0.5 * (S_ + S_.transpose()));
                all_direct = Sr.info() == Eigen::Success && S_.allFinite();
            }
            if (opt.verbose && factored) std::fprintf(stderr, "  time basis: %d equation rows, %d of them long, %.2f s\n", pj.valid ? (int)pj.C.size() : 0, nr, now_sec() - t0);
            if (all_direct && problem.dynamic_ties()) tb.tie_gain = tie_gain;
            tb.room = std::max(given_back, 256e6); // kept products save about a tenth of the time: not worth less memory than that
            if (const char *e = std::getenv("FS_NL_TB_ROOM")) tb.room = std::atof(e); // bytes
            if (all_direct)
                tb.direct = [&](int k, const double *const *b, double *const *x) {
                    chol_solve(k, b, x);
                    if (nr == 0) return;
                    const Eigen::MatrixXd y = Sr.solve(rows_of(k, x));
                    auto part = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                        for (std::ptrdiff_t l = lo; l < hi; l += 1024) {
                            const std::ptrdiff_t len = std::min<std::ptrdiff_t>(1024, hi - l);
                            for (int j = 0; j < k; j++)
                                for (int i = 0; i < nr; i++)
                                    Eigen::Map<Eigen::VectorXd>(x[j] + l, len) -=
                                        y(i, j) * Eigen::Map<const Eigen::VectorXd>(Yr.data() + (size_t)i * (size_t)n + l, len);
                        }
                    };
                    fsspin::prange(n, part);
                };
            const bool ok = tb.run(inc, q_committed, v_committed, loads, supports, t_end, sd.t0, Ap, Pp, solve_start, &kr_ws,
                                   opt.max_krylov, opt.verbose);
            out.t_krylov += now_sec() - t0;
            step_krylov += tb.krylov;
            if (!ok) {
                if (opt.verbose) std::fprintf(stderr, "  step %d: no small basis for its time steps, each is solved for itself\n", s + 1);
                return false;
            }
            step_newton += tb.size();
            last_rel_res = tb.res;
            Vec a_q, mu, mu_new;
            mu.assign((size_t)n, 0.0);
            for (size_t i = 1; i < inc.size(); i++) {
                const bool last = i + 1 == inc.size();
                if (last || (opt.on_increment && (!opt.wants_increment || opt.wants_increment(s, inc[i].t, last)))) {
                    tb.state((int)i, q_committed, v_committed, a_q, mu_new);
                    nl_vfor(n, [&](std::ptrdiff_t j) { mu[j] = mu_new[j] - mu[j]; });
                    problem.apply_dirichlet(inc[i].t / t_end, q_committed);
                    t0 = now_sec();
                    problem.set_dynamic_state(q_committed, v_committed, a_q, mu, inc[i].t / t_end, f_int);
                    mu.swap(mu_new);
                    out.t_residual += now_sec() - t0;
                    f_top = std::max(f_top, blas::norm(f_int));
                }
                if (opt.on_increment) opt.on_increment(s, inc[i].t, last, q_committed);
            }
            t_cur = t_end;
            inc_done = (int)inc.size();
            return true;
        };
        if (dyn) v_known = lin_sys && v_known && time_basis && solve_as_a_whole();
        if (dyn && !v_known) v_committed.clear();

        // Time steps of one length differ little: each solve starts from the ones before
        PastSpace past;
        double past_dt = 0.0;
        // An increment that does not get through that way is repeated without it before it is cut: the length of the time
        // steps, and with it the answer after an impact, must not depend on what the solves start from.
        bool past_used = false, past_off = false;
        double bend = 1.0; // how far the last residual was off the one the tangent promised, relative to the one before it
        // Largest q'f of the step so far. While the tangent holds, a time step ends when the error of its solve is small
        // against this energy, not when the residual meets the tolerance (as the linear steps, see lin_etol).
        double dyn_energy = 0.0;
        const char *env_detol = std::getenv("FS_NL_DYN_ETOL");
        const double dyn_etol = (env_detol && *env_detol) ? std::max(0.0, std::atof(env_detol)) : 10.0 * opt.tol_f;
        Vec x_start, b_start;

        // gap_to of a start made from dq_prev1 and dq_prev2. Those are in single precision: what their rounding leaves open in
        // the constraints is closed here, or the start would be refused for it.
        auto predicted_gap = [&](double lam) {
            const double g = gap_to(lam, q);
            if (!(g > 0.0)) return g;
            double most = 0.0;
            for (std::ptrdiff_t i = 0; i < n; i++) most = std::max(most, std::fabs(q[(size_t)i] - q_committed[(size_t)i]));
            if (g > 1e-6 * most) return g;
            nl_vfor(n, [&](std::ptrdiff_t i) { q[i] += du_bc[i]; });
            return 0.0;
        };
        // Where the load of a path-dependent part changes its rate or turns back, time says nothing about the next increment.
        // It starts from an earlier one, scaled to the new load (Galerkin: the scale that leaves no residual along it): from
        // the last one while the load goes on, from the stiffest so far when it turns back, for then all points unload
        // elastically. It counts only when it takes most of the residual away.
        const bool large_disp = s < (int)m.step_data.size() && m.step_data[(size_t)s].nlgeom;
        const bool keep_stretch = !lin_step && !dyn && !lin_sys && problem.is_path_dependent() && (n_steps > 1 || !step_bps.empty());
        if (!keep_stretch) { stretch_f.clear(); stretch_stiff.clear(); stretch_w = stiff_w = 0.0; }
        // The state is evaluated at q = q_committed; true: at the start it found, now in q, f_int and f_ext. Tried in place:
        // a trial point of its own would hold the memory of four vectors while the systems are solved.
        auto scale_stretch = [&](double lambda, double gap0) -> bool {
            if (!(stretch_w > 0.0) && !(stiff_w > 0.0)) return false;
            const double r0 = free_residual(f_ext, f_int, r);
            if (!(r0 > 0.0)) return false;
            if (gap0 > 0.0) gap_to(lambda, q_committed); // du_bc: how far the supports have to go
            double scale[2] = {0.0, 0.0};
            for (int k = 0; k < 2; k++) {
                const std::vector<float> &d = k ? stretch_stiff : dq_prev1;
                const double w = k ? stiff_w : stretch_w;
                if (!(w > 0.0) || d.size() != (size_t)n) continue;
                double top = 0.0, low = w;
                if (gap0 > 0.0) {
                    low = 0.0;
                    for (std::ptrdiff_t i = 0; i < n; i++)
                        if (sfix[(size_t)i]) { top += du_bc[(size_t)i] * d[(size_t)i]; low += (double)d[(size_t)i] * d[(size_t)i]; }
                } else
                    for (std::ptrdiff_t i = 0; i < n; i++) top += r[(size_t)i] * d[(size_t)i];
                const double a = low > 0.0 ? top / low : 0.0;
                if (std::fabs(a) <= 20.0 && (a > 0.0 || k)) scale[k] = a;
            }
            bool moved = false;
            for (int k = 0; k < 2; k++) {
                const double a = scale[k];
                const std::vector<float> &d = k ? stretch_stiff : dq_prev1;
                if (a == 0.0) continue;
                moved = true;
                nl_vfor(n, [&](std::ptrdiff_t i) { q[i] = q_committed[i] + a * d[i]; });
                const double gap = gap_to(lambda, q);
                if (gap0 > 0.0 && gap > 0.1 * gap0) continue;
                if (gap > 0.0) nl_vfor(n, [&](std::ptrdiff_t i) { q[i] += du_bc[i]; });
                problem.apply_dirichlet(lambda, q);
                gpu_here(false);
                const bool ok = eval_residual(q, lambda, f_int, f_ext);
                double r1 = 1e300;
                if (ok) {
                    r1 = free_residual(f_ext, f_int, r);
                } else problem.rollback_state();
                if (precond.trace) std::fprintf(stderr, "  [S] inc %d %s x %.3f: residual %.2e of the one without\n", inc_done + 1, k ? "stiffest" : "last", a, r1 / r0);
                if (r1 <= 0.3 * r0) return true;
                if (a < 0.0) stiff_w = 0.0; // serves no longer: the next increment takes its place
            }
            if (moved) {
                q = q_committed;
                if (gap0 == 0.0) problem.apply_dirichlet(lambda, q);
                eval_residual(q, lambda, f_int, f_ext);
            }
            return false;
        };
        // How stiff the part still is: the forces an increment added, against the way they went (the current stiffness parameter:
        // P.G. Bergan et al., Int. J. Numer. Methods Eng. 12, 1978). Where whole sections yield, or a joint slides as a whole, the
        // way grows without end while the load hardly rises: the limit load. Forces only: supports that move have no such limit.
        const bool watch_limit = !lin_step && !dyn && !lin_sys && !pert_step && problem.is_path_dependent();
        if (!watch_limit) f_limit.clear();
        double soft_least = 0.0, stiff_now = 1.0; // the least compliance of the step so far; the stiffness of the last increment as a share of the stiffest
        std::vector<std::pair<double, double>> stiff_was; // the time and stiff_now of every increment
        int in_vain = 0; // tries without a balance since the last increment
        auto watch_stiffness = [&]() {
            double w = 0.0, ff = 0.0;
            const bool known = f_limit.size() == (size_t)n || (s == 0 && inc_done == 0); // or the load it started from
            f_limit.resize((size_t)n, 0.0f);
            for (std::ptrdiff_t i = 0; known && i < n; i++) {
                if (sfix[(size_t)i]) continue;
                const double df = f_ext[(size_t)i] - f_limit[(size_t)i];
                w += df * (q[(size_t)i] - q_committed[(size_t)i]);
                ff += df * df;
            }
            f_limit.assign(f_ext.begin(), f_ext.end());
            const double soft = ff > 0.0 ? w / ff : 0.0;
            if (!(soft > 0.0)) { stiff_now = 1.0; return; } // the load rests, or goes against the way: says nothing
            if (soft_least <= 0.0 || soft < soft_least) soft_least = soft;
            stiff_now = soft_least / soft;
        };
        // Nearly nothing is left of the stiffness, and it has halved over the last hundredth of the load. Its square falls to
        // zero in a straight line at a limit load, so that is a third of a hundredth away. A part that yields but hardens, or
        // stretches tight, comes to a level instead and carries on.
        auto near_limit = [&]() {
            return watch_limit && stiff_now < 0.1 && std::any_of(stiff_was.begin(), stiff_was.end(), [&](const std::pair<double, double> &w) {
                return w.first >= 0.99 * t_cur && w.second >= 2.0 * stiff_now; });
        };
        // After an increment, before q_committed moves on
        auto keep_stretch_of = [&]() {
            dq_prev1.resize((size_t)n);
            nl_vfor(n, [&](std::ptrdiff_t i) { dq_prev1[i] = (float)(q[i] - q_committed[i]); });
            stretch_f.resize((size_t)n, 0.0f);
            const bool have = stiff_w > 0.0 && stretch_stiff.size() == (size_t)n;
            double w = 0.0, c = 0.0;
            for (std::ptrdiff_t i = 0; i < n; i++) {
                const double df = f_int[(size_t)i] - stretch_f[(size_t)i];
                stretch_f[(size_t)i] = (float)f_int[(size_t)i];
                if (sfix[(size_t)i]) continue;
                w += df * dq_prev1[(size_t)i];
                if (have) c += df * stretch_stiff[(size_t)i];
            }
            stretch_w = std::max(w, 0.0);
            // Under the same load an elastic increment takes the least work
            if (w > 0.0 && (!have || w * stiff_w < 0.999 * c * c)) { stretch_stiff = dq_prev1; stiff_w = w; }
        };

        std::vector<float> dq_disc; // the way of an increment that was thrown away (step_reject), until the repeat has started
        double dt_disc = 0.0;       // and its length
        const auto du_open = [&]() { return du_wait == 0 && !lin_step && !dyn && !lin_sys && !out.du_dropped && du_cuts < 2 && !du_retry; };
        while (t_cur < t_end - 1e-12 * t_end) {
            if (inc_done >= max_inc) {
                fail("nonlinear step " + std::to_string(s + 1) + ": exceeded INC=" + std::to_string(max_inc) +
                     " at t=" + std::to_string(t_cur) + "/" + std::to_string(t_end));
            }
            double dt_try = dt;
            bool hit_bp = false;
            const bool dyn_start = dyn && inc_done == 0;
            if (dyn) {
                // A *DYNAMIC step starts with an increment so short that nothing moves in it: it gives the accelerations
                // right after the loads act. The next one ends on the grid of time steps. Result times are met exactly.
                if (dyn_start) dt_try = 1e-3 * dt;
                else if (inc_done == 1) dt_try = dt - t_cur;
                for (double tp : sd.out_times)
                    if (tp > t_cur + 1e-6 * dt && tp < t_end) {
                        if (t_cur + dt_try >= tp - 1e-6 * dt) { hit_bp = std::fabs(tp - t_cur - dt_try) > 1e-6 * dt; dt_try = tp - t_cur; }
                        break;
                    }
                if (t_cur + dt_try > t_end - 1e-6 * dt) dt_try = t_end - t_cur;
            } else if (!sd.direct) {
                // Between two increments of the path it is a line, and a part that yields or slides does not follow one: the
                // increment ends on the last time that the path knows within the length at hand. Without one it goes on to the
                // next, a way that the other mesh made in one increment too; the length at hand stays what it was
                // path_every: on the first one instead. Without a start from the path it only shortens the increment
                if (const bool open = du_open(); opt.path_du && opt.path_knows && (open || (opt.path_every && !lin_step && !lin_sys)))
                    if (const double t = opt.path_knows(s, t_cur, t_cur + dt, just_cut || !open ? t_cur + dt : t_cur + dt_max, t_end); t > 0.0) dt_try = t - t_cur;
                for (double bp : step_bps) {
                    if (bp > t_cur + 1e-9 * t_end && bp < t_cur + dt_try - 1e-9 * t_end) {
                        dt_try = bp - t_cur;
                        hit_bp = true;
                        break;
                    }
                }
            }
            double part_to = 0.0; // the end of a part of the split increment, where this one reaches it
            if (split.open) {
                int k = 1;
                while (k < 4 && part_end(k) <= t_cur + 1e-9 * (split.end - split.t0)) k++;
                dt_try = part_end(k) - t_cur;
                if (dt < dt_try * (1.0 - 1e-9)) dt_try = dt;
                else part_to = part_end(k);
                hit_bp = false;
            }
            if (t_cur + dt_try > t_end - 1e-12 * t_end) { dt_try = t_end - t_cur; hit_bp = false; }
            precond.exact.progress((s + t_cur / t_end) / n_steps, (t_end - t_cur) / dt_try);
            const double t_trial = (t_cur + dt_try >= t_end - 1e-12 * t_end) ? t_end : part_to > 0.0 ? part_to : (t_cur + dt_try);
            const double lambda = t_trial / t_end;
            if (dyn) problem.begin_increment(dt_try, dyn_start, false);
            problem.friction_starts_here(late_here);
            // A part that lands and finds no balance: Newton first looks for the place where it touches with points that do not
            // slide, and only then lets go those whose friction cannot hold. A point that slides from the first step on is
            // pushed back past the place where it sticks, by friction of the other sign the next time, and that place is no
            // wider than the elastic slip.
            const bool held_first = hold_next;
            bool holding = held_first;
            hold_next = false;
            problem.friction_holds(holding);
            if (dyn && std::fabs(dt_try - past_dt) > 1e-9 * dt_try) { past.clear(); past_dt = dt_try; bend = 1.0; }
            past_used = false;
            if (pr) pr->start();

            // Detect amplitude/load breakpoint at t_cur (whether hit by clipping or exact step landing)
            bool at_bp = false;
            for (double bp : step_bps) {
                if (std::fabs(bp - t_cur) <= 1e-9 * t_end) { at_bp = true; break; }
            }

            // Predictor: quadratic Lagrange extrapolation for inc >= 2 when previous increments converged tightly
            // (avoids +1,-3,+3 amplification of loose intermediate rel_dq into spurious axial compression),
            // linear extrapolation otherwise, guarded against BC kinks and path-dependent reversals/breakpoints,
            // falling back safely to q_committed + harmonic Dirichlet lifting.
            bool pred_ok = false;
            char pred_kind = '0';
            const bool path_dep = problem.is_path_dependent();
            const double gap_comm = (!lin_step && inc_done >= 1) ? gap_to(lambda, q_committed) : 0.0;
            const bool allow_extrap = !lin_step && !(path_dep && at_bp) && !(dyn && inc_done < 2); // nothing moves in the start increment
            const bool quad_clean = dyn ? inc_done >= 3 && !problem.is_path_dependent() && !m.has_contact
                                        : allow_extrap && !path_dep && !at_bp && std::max({err_hist2, err_hist1, err_cur}) <= 2e-3;
            // A start from a known path (NlSolveOpts::path_du): its way over this increment, added to the last solution of this
            // mesh. Only the start: plastic strain and the slip of the friction stay those of this mesh.
            // The repeat of an increment that was thrown away begins from its way in the same manner, cut to the length at hand
            const bool from_disc = !dq_disc.empty() && q_again.empty() && !held_first;
            bool du_on = from_disc || (opt.path_du && du_open() && q_again.empty() && !held_first);
            struct { ContactPassed went; std::string loose_why; bool unsettled, lin_failed, reduced_off, path_cut, path_free, late_here, turned, looked;
                     int reduced_cuts; double late_share, turn_was, turn_ratio, turn_dt, dt; } was{};
            if (du_on) {
                was = {went, loose_why, unsettled, lin_failed, reduced_off, path_cut, path_free, late_here, turned, looked,
                       reduced_cuts, late_share, turn_was, turn_ratio, turn_dt, dt};
                problem.save_pairing(pairing_begin);
                if (from_disc) {
                    const double part = dt_try / dt_disc;
                    q_path.resize((size_t)n);
                    nl_vfor(n, [&](std::ptrdiff_t i) { q_path[i] = part * dq_disc[i]; });
                } else du_on = opt.path_du(s, t_cur, t_trial, t_end, q_path) && (int)q_path.size() == n;
                if (du_on) {
                    nl_vfor(n, [&](std::ptrdiff_t i) { q_path[i] += q_committed[i]; });
                    if (gap_to(lambda, q_path) > 0.0) nl_vfor(n, [&](std::ptrdiff_t i) { q_path[i] += du_bc[i]; });
                    problem.apply_dirichlet(lambda, q_path);
                }
            }
            std::vector<float>().swap(dq_disc);
            if (!q_again.empty()) {
                q.swap(q_again);
                Vec().swap(q_again);
                gpu_here(false);
                pred_ok = eval_residual(q, lambda, f_int, f_ext);
                if (pred_ok) pred_kind = 'A';
                else problem.rollback_state();
            }
            if (!pred_ok && quad_clean && inc_done >= 2 && (t_cur - t_hist1) > 0.0 && (t_hist1 - t_hist2) > 0.0) {
                const double t0_ = t_hist2, t1_ = t_hist1, t2_ = t_cur;
                const double L0 = (t_trial - t1_) * (t_trial - t2_) / ((t0_ - t1_) * (t0_ - t2_));
                const double L1 = (t_trial - t0_) * (t_trial - t2_) / ((t1_ - t0_) * (t1_ - t2_));
                nl_vfor(n, [&](std::ptrdiff_t i) { q[i] = q_committed[i] - (L0 + L1) * dq_prev1[i] - L0 * dq_prev2[i]; }); // L0 + L1 + L2 = 1
                const double gap_pred = predicted_gap(lambda);
                if (gap_pred <= 1e-9 || gap_pred <= 0.1 * std::max(gap_comm, 1e-12)) {
                    problem.apply_dirichlet(lambda, q);
                    pred_ok = eval_residual(q, lambda, f_int, f_ext);
                    if (pred_ok) pred_kind = 'Q';
                    else problem.rollback_state();
                }
            }
            if (!pred_ok && allow_extrap && inc_done >= 1 && dt_prev > 0.0) {
                const double fac = dt_try / dt_prev;
                nl_vfor(n, [&](std::ptrdiff_t i) { q[i] = q_committed[i] + fac * dq_prev1[i]; });
                const double gap_pred = predicted_gap(lambda);
                if (gap_pred <= 1e-9 || gap_pred <= 0.1 * std::max(gap_comm, 1e-12)) {
                    problem.apply_dirichlet(lambda, q);
                    pred_ok = eval_residual(q, lambda, f_int, f_ext);
                    if (pred_ok && path_dep) {
                        const double r_pred_n = free_residual(f_ext, f_int, r);
                        const double f_ref_p = std::max({free_norm(f_ext, sfix), blas::norm(f_int), f_ref_step, 1e-12});
                        // With large displacements this residual is mostly the stretch of parts that turned, and the first
                        // Newton step takes it away: there the extrapolation stands until an increment had to be cut.
                        const bool turns = large_disp && cutbacks == 0;
                        if (r_pred_n > 0.5 * f_ref_p && !turns) {
                            // Suspiciously large predictor residual on path-dependent physics (e.g. reversal/kink):
                            // compare against q_committed and reject extrapolation if it makes the residual worse.
                            size_trial();
                            q_try = q_committed;
                            if (gap_comm == 0.0) problem.apply_dirichlet(lambda, q_try);
                            const bool comm_ok = eval_residual(q_try, lambda, f_int_try, f_ext_try);
                            if (comm_ok && r_pred_n > 1.05 * free_residual(f_ext_try, f_int_try, r_try)) {
                                q.swap(q_try);
                                f_int.swap(f_int_try);
                                f_ext.swap(f_ext_try);
                                pred_kind = '0';
                            } else {
                                if (!comm_ok) problem.rollback_state();
                                // Restore trial state for accepted linear predictor
                                pred_ok = eval_residual(q, lambda, f_int, f_ext);
                                if (pred_ok) pred_kind = 'L';
                                else problem.rollback_state();
                            }
                        } else {
                            pred_kind = 'L';
                        }
                    } else if (pred_ok) {
                        pred_kind = 'L';
                    } else {
                        problem.rollback_state();
                    }
                }
            }
            if (!pred_ok) {
                q = q_committed;
                const double gap0 = gap_to(lambda, q);
                if (gap0 == 0.0) problem.apply_dirichlet(lambda, q);
                pred_ok = eval_residual(q, lambda, f_int, f_ext);
                if (pred_ok && keep_stretch && scale_stretch(lambda, gap0)) pred_kind = 'S';
            }

            if (du_on) {
                const double inf = std::numeric_limits<double>::infinity();
                problem.save_pairing(pairing_norm);
                // Residual of the free dofs and the size of the forces at a start; infinite where an element turned inside out
                auto look = [&](const Vec &at, Vec &fi, Vec &fe, Vec &rr, double &size) {
                    double e = inf;
                    t0 = now_sec();
                    const bool ok = problem.eval_residual(at, lambda, fi, fe);
                    out.t_residual += now_sec() - t0;
                    if (!ok) return inf;
                    build_free_residual(fe, fi, sfix, rr, e);
                    if (proj) { proj->project(rr); e = free_norm(rr, sfix); }
                    size = std::max({free_norm(fe, sfix), blas::norm(fi), f_ref_step, 1e-12});
                    return std::isfinite(e) ? e : inf;
                };
                double base = inf, size = 1e-12;
                if (pred_ok) { // a start that leaves the supports where they were has no residual to compare with: they are moved first
                    size_trial();
                    q_try = q;
                    if (gap_to(lambda, q_try) > 0.0) {
                        nl_vfor(n, [&](std::ptrdiff_t i) { q_try[i] += du_bc[i]; });
                        problem.apply_dirichlet(lambda, q_try);
                    }
                    base = look(q_try, f_int_try, f_ext_try, r_try, size);
                }
                problem.rollback_state();
                problem.load_pairing(pairing_begin);
                problem.reset_warm_contact_pairing();
                q.swap(q_path); // q_path holds the normal start now
                double unused = 0.0;
                const double cand = look(q, f_int, f_ext, r, unused);
                // The stiff contact makes forces out of what little the other mesh is off, and Newton takes them away in a step:
                // there only a start far out of hand is refused. Elsewhere it has to be as good as the normal one, or it may
                // lead to another branch of the solution.
                // Where the last increments carry on well, their extrapolation leaves far less than the other mesh is off
                const bool goes_on = pred_kind == 'L' || pred_kind == 'Q';
                const double most = !m.has_contact ? 1.05 * base : goes_on ? 3.0 * base : 1e3 * std::max(base, size);
                const bool take = std::isfinite(cand) && cand <= most;
                if (opt.verbose)
                    std::fprintf(stderr, "  step %d inc %d (t=%.4g): start from the %s, residual %.3e, normal start '%c' %.3e: %s\n", s + 1, inc_done + 1, t_trial,
                                 from_disc ? "increment thrown away" : "path", cand, pred_kind, base, take ? "taken" : "refused");
                if (take) {
                    pred_ok = true;
                    pred_kind = from_disc ? 'R' : 'C';
                    (from_disc ? out.reject_starts : out.du_used_incs)++;
                } else {
                    problem.rollback_state();
                    problem.load_pairing(pairing_norm);
                    q.swap(q_path);
                    if (pred_ok) {
                        t0 = now_sec();
                        pred_ok = problem.eval_residual(q, lambda, f_int, f_ext);
                        out.t_residual += now_sec() - t0;
                    }
                    if (!from_disc) {
                        out.du_rejected_res++;
                        du_failed();
                    }
                }
            }

            if (!pred_ok) {
                problem.rollback_state();
                q = q_committed;
                cutbacks++;
                just_cut = true;
                problem.on_increment_cutback();
                du_cut(du_retry);
                du_retry = false;
                dt = (dyn_start ? dt : dt_try) * 0.25;
                if (opt.verbose)
                    std::fprintf(stderr, "  step %d inc %d: predictor inverted, cutback #%d -> dt=%.4g\n",
                                 s + 1, inc_done + 1, cutbacks, dt);
                if (dt < dt_min)
                    fail("nonlinear step " + std::to_string(s + 1) + ": step size dt=" + std::to_string(dt) +
                         " below dt_min=" + std::to_string(dt_min) + " after predictor inversion");
                continue;
            }

            double res_norm = free_residual(f_ext, f_int, r);

            const bool is_final_inc = (t_trial >= t_end - 1e-12 * t_end);
            const bool loose_inc = !lin_step && !is_final_inc && !problem.is_path_dependent() && !strict_inc;
            // What a middle increment leaves open is balanced by the next one; a history of plastic strain only keeps the small
            // error of the state it was written from. That error follows the accuracy asked for (--tol). Not for sliding alone:
            // the next increments start from what is open, and take more and shorter steps than the last iterations cost.
            const double path_f = std::min(1e-4, 100.0 * opt.tol_f);
            const bool path_loose = m.has_plastic && !lin_step && !is_final_inc && !dyn && !loose_inc && !strict_inc;
            const double inc_tol_f = loose_inc ? std::max(opt.tol_f, loose_f) : path_loose ? std::max(opt.tol_f, path_f) : opt.tol_f;
            const double inc_tol_u = loose_inc ? std::max(opt.tol_u, 2.0 * loose_f) : opt.tol_u;

            EisenstatWalker ew;
            const bool is_sym_step = (krylov_choice == "auto" || krylov_choice == "fcg") && problem.tangent_is_symmetric();
            // 5e-3 where the tangent is not symmetric is measured: contact-plastic-large took 15.8 s with it, 18.9 s with 1e-2 / 2e-2,
            // 21.8 s with 2e-2 / 5e-2 and 20.2 s with 5e-2 / 1e-1 (means of three starts), all three with cutbacks that 5e-3 has not.
            // A traced run with 2e-2 / 5e-2 never got the coarse factor, so that time is not the tolerance alone
            ew.eta_max = (is_sym_step && !m.has_hyperelastic) ? (is_final_inc ? 1e-2 : 2e-2) : 5e-3;
            ew.eta_min = std::min(1e-8, 0.01 * inc_tol_f);
            ew.reset(ew.eta_max);
            const bool kinks = m.has_contact || problem.is_path_dependent();

            bool inc_converged = false;
            bool inc_inverted = false;
            // An increment that is thrown away although nothing failed: it is too long for what it is measured by. It takes the
            // way of a cutback back to the last committed state and is no cutback: the counts of those say that Newton
            // struggles, and paths, loads and starts are changed for them. dt_new: the length of the repeat, shorter than this one
            double reject_to = 0.0; // 0: not thrown away
            auto step_reject = [&](double dt_new, const char *why, double e, double limit) {
                reject_to = dt_new;
                inc_converged = false;
                if (!dyn) {
                    dq_disc.resize((size_t)n);
                    nl_vfor(n, [&](std::ptrdiff_t i) { dq_disc[i] = (float)(q[i] - q_committed[i]); });
                    dt_disc = dt_try;
                }
                if (opt.verbose || precond.trace)
                    std::fprintf(stderr, "  step %d inc %d (t=%.4g): thrown away, %s %.3g of %.3g allowed -> dt=%.4g (from %.4g)\n", s + 1, inc_done + 1, t_trial, why, e, limit, dt_new, dt_try);
            };
            // The first touch: whether a pair without a mark carries at Newton's iterate (at_start: or touches where the run starts)
            bool touched = false, place_only = false;
            const bool parts = touch_watch && 0.25 * dt_try >= dt_min && inc_done + 4 + std::ceil((t_end - t_trial) / dt - 1e-9) <= max_inc;
            auto first_touch = [&](bool at_start) {
                problem.friction_pairs(touch_pairs);
                touch_mark.resize(touch_pairs.size(), 0);
                split.pairs.clear();
                for (size_t i = 0; i < touch_pairs.size(); i++) if (touch_mark[i] < 2 && touch_pairs[i] >= (at_start ? 1 : 2)) split.pairs.push_back(i);
                return !split.pairs.empty();
            };
            // Plastic strain: the length of the repeat for the error e, 0 where the increment stays. The error goes with the
            // square of the length. A length that the deck sets stays, and the step has to end within its number of increments
            // Returns that follow the strain in ten pieces leave about a tenth of the error that is estimated for one return
            const bool plastic_watch = m.has_plastic && !lin_sys && !pert_step && !set_length && !dyn_start;
            const double plastic_most = (problem.follows_strain() ? 10.0 : 1.0) * plastic_limit;
            auto plastic_shorter = [&](double e, double times) {
                if (!plastic_watch || !plastic_reject || !(e > times * plastic_most) || dt_try <= dt_min * (1.0 + 1e-9)) return 0.0;
                const double least = std::max(dt_min, 2.0 * (t_end - t_cur) / std::max(1, max_inc - inc_done));
                const double to = std::max({least, dt_try / 10.0, 0.9 * dt_try * std::sqrt(plastic_most / e)});
                return to < 0.9 * dt_try ? to : 0.0;
            };
            std::vector<double> e_rounds; // traced: the error after each Newton step from the second on
            bool coarse_stale = false;
            double res_best = 1e300;
            double res_best_all = 1e300;
            bool late_run = false;
            int it_renewed = 0; // Newton starts again with new contact partners, and so does the count that lets it diverge
            double prev_rel_r = 0.0;
            double floor1 = 1e300, floor2 = 1e300; // residuals of the last two iterates, for a tolerance below the rounding
            double dq_norm_last = 0.0;
            double last_rel_dq = 0.0;
            double last_rel_dq_est = 0.0;
            double res_prev_it = 0.0;
            int newton_it = 0;
            double f32_polish_from = 0.0; // residual before the last polish in single precision, 0: none yet
            int last_kr_it = 0;
            int al_sweeps = 0;
            int glue_it = 0, glue_from = -1; // iterations that only closed the glue; where those at hand began, -1: they are for the balance
            double open_share = 0.0; // force left open by contact points that change partners for ever
            int renewals = 0;
            unsettled = false;
            int max_it = opt.max_newton;
            double rel_r_hist[64] = {0.0};
            double last_alpha = 1.0;
            // A full step on trial (the watchdog of Chamberlain, Powell, Lemarechal and Pedersen 1982), see the line search
            Vec q_trial;
            // The last point at which each pair that has come apart since still touched, and the points of each pair there
            Vec q_touch;
            std::vector<int> touch_had, touch_was, touch_now;
            bool wild = false; // the full first step was refused
            double trial_res = 0.0; // residual at q_trial, where the trial began; 0: none runs
            double trial_last = 0.0; // residual after its last step
            int trials_left = m.has_contact && !lin_sys && !dyn && !pr ? 1 : 0;
            double bent = 0.0; // what the last step left beyond its linear solve, as a share of the residual before it; 0: not known
            // Linear step: conjugate gradients to an energy error, then the real residual decides (lin_ok). A second solve
            // corrects what the operator's single precision left; lin_energy is the energy of the step so far.
            bool lin_ok = false;
            bool dyn_ok = false; // the energy stop of a *DYNAMIC step
            double lin_energy = 0.0;
            int lin_solves = 0; // since the loads or the multipliers of the bonded faces changed

            // Contact as the only nonlinearity: solved in the space of the search directions, which outlive its changes.
            // Where that does not get through, the Newton iteration below goes on from where it came to.
            bool reduced_ok = false;
            // Small increments change the contact little, Newton needs a few iterations each and the space does not pay: it
            // serves an increment that carries the whole step, and the smaller ones after it did not get through.
            // With friction it takes the same increment as Newton would, and its answer counts only where the friction of the
            // points that came to touch follows their motion (untimely_friction).
            const bool whole_step = t_cur <= 0.0 && t_trial >= t_end;
            // With large displacements it is a start that Newton has to confirm, for friction that Newton alone does not get
            // through: without friction, and in the smaller increments after a halved one, it costs about what it saves. It
            // counts only where the friction fits the motion after each point touched, or increments that have to be halved
            // for the friction to follow its path would go through whole: another answer.
            ContactPart *const ct = use_reduced && !reduced_off && (large_disp ? whole_step && path_dep : whole_step || reduced_cuts > 0 || path_cut) && !dyn && !pr && !lin_sys
                                        ? problem.contact_part() : nullptr;
            bool reduced_done = false;
            // Where the load or the sliding has turned back against the stretch of loading before (turned_back), and late
            // contact has friction that belongs to another path than the one the points took: the increment is solved again with
            // late_here. What is left after that halves it, down to 1/64 of the step and as long as the increments allowed
            // reach the end of it, and ends the run where it cannot be halved: never an answer with friction from another path.
            const bool may_halve = path_dep && !path_free && !dyn && !sd.direct && 0.5 * dt_try >= std::max(dt_min, t_end / 64.0) &&
                                   inc_done + std::ceil((t_end - t_cur) / (0.5 * dt_try) - 1e-9) <= max_inc;
            const double untimely_max = 1e-3;
            bool late_cut = false; // this increment is cut for the path of the friction
            bool again = false;    // the same increment once more, with late_here
            const bool frictionless = m.has_contact && !path_dep && !dyn && !pr && !lin_sys && !m.has_hyperelastic &&
                                      s < (int)m.step_data.size() && !large_disp; // the rest is linear
            // With friction the space starts over: points that Newton's steps made slip to and fro take longer to settle than
            // those that never moved, and the preconditioner made for them serves badly.
            const bool start_over = ct && !problem.tangent_is_symmetric();
            // With large displacements it finds the contact for one tangent of the rest: a start, which Newton has to confirm.
            const bool reduced_starts = ct && large_disp;
            Vec q_begin;
            if (start_over) q_begin = q;
            int full_steps = 0, idle_steps = 0; // Newton steps with the supports in place, and those of them that brought nothing
            bool new_multipliers = false;
            bool from_here = false;             // the last residual is one the next can be measured against
            bool reduced_flew = false;          // the reduced space ended with a part far away: Newton goes on from its own point
            auto run_reduced = [&]() {
                reduced_done = true;
                reduced.trace = precond.trace;
                reduced.project = [&](Vec &v) {
                    double *vp = v.data();
                    const char *fx = sfix.data();
                    nl_vfor(n, [=](std::ptrdiff_t i) { if (fx[i]) vp[i] = 0.0; });
                    if (proj) proj->project(v);
                };
                reduced.f_ref = [&](const Vec &fe, const Vec &fi) {
                    return std::max({free_norm(fe, sfix), blas::norm(fi), f_ref_step, 1e-12});
                };
                reduced.progress = [&](double rel, double aim) { kr_ws.rel = rel; kr_ws.aim = aim; };
                // The directions are iterations like those of a Newton solve: the factor serves them and is paid by them. One that
                // belongs to another state of contact stays good, so it is asked again only where the space sets up anew.
                auto ask_direct = [&](const Vec &at) {
                    kr_ws.held = 0;
                    const bool rows = proj && proj->valid;
                    precond.direct->end_solve(false);
                    precond.direct->begin_solve(problem, sfix, at, true, !rows, rows ? &proj->C : nullptr, true, false, kr_ws, true);
                };
                reduced.rebuild = [&](const Vec &at) {
                    const LinOp &KT = problem.update_tangent(at, lambda);
                    if (!precond.at_rest()) {
                        const int st_code = precond.build_or_refresh_coarse(problem, fix_changed || problem.coarse_pattern_changed() ||
                                                                                         precond.amg_fixed_stale());
                        count_build(st_code);
                    }
                    fix_changed = false;
                    precond.update_fine(problem, KT, problem.fine_diag(), problem.mean_diag(), true);
                    ask_direct(at);
                };
                reduced.settle = [&](Vec &v) {
                    if (gap_to(lambda, v) > 0.0) nl_vfor(n, [&](std::ptrdiff_t i) { v[i] += du_bc[i]; });
                    problem.apply_dirichlet(lambda, v);
                };
                reduced.match(sfix, proj_lock, problem.active_mask_version());
                const bool build_first = start_over || !precond.built || fix_changed || problem.coarse_pattern_changed() || precond.amg_fixed_stale();
                bool tried = false, too_large = false;
                bool ok = true;
                auto measure = [&]() {
                    ok = eval_residual(q, lambda, f_int, f_ext);
                    res_norm = free_residual(f_ext, f_int, r);
                };
                drop_solver_vectors(); // the space has vectors of its own
                problem.drop_operator_vectors();
                if (!pr) Vec().swap(dq);
                if (path_dep || reduced_starts) q_reduced = q;
                ContactPart::Pairing partners;
                std::vector<float> q_before; // in single precision: a point to go on from, not an answer
                if (!path_dep && !reduced_starts) q_before.assign(q.begin(), q.end());
                if (reduced_starts || !q_before.empty()) ct->pairing(partners);
                if (start_over) { q.swap(q_begin); Vec().swap(q_begin); } // this runs once an increment
                const bool lift = gap_to(lambda, q) > 0.0;
                if (lift) {
                    nl_vfor(n, [&](std::ptrdiff_t i) { q[i] += du_bc[i]; });
                    problem.apply_dirichlet(lambda, q);
                }
                if (lift || start_over) measure();
                reduced.moves = reduced_starts;
                if (reduced_starts && !ok) { // supports moved all at once turn elements inside out: Newton goes on
                    tried = true;
                    q = q_reduced;
                    problem.rollback_state();
                    ct->set_pairing(partners);
                    measure();
                } else if (ok) {
                    if (reduced_starts) { reduced.forget(); problem.update_tangent(q, lambda); }
                    if (!build_first) ask_direct(q);
                    const ReducedContact::Result rr = reduced.solve(problem, *ct, precond, build_first, lambda, opt.tol_f, q, f_int, f_ext, r);
                    precond.direct->end_solve(false);
                    if (reduced_starts) { // the next one has another tangent, and Newton's vectors do not fit into its pieces
                        reduced.release();
                        pool::pool().tidy();
                    }
                    const double untimely = rr.ok && path_dep ? problem.untimely_friction(reduced_starts) : 0.0;
                    const bool taken = rr.ok && untimely <= untimely_max;
                    reduced_ok = taken;
                    too_large = rr.ok && !taken;
                    tried = rr.tried;
                    out.t_krylov += rr.t_krylov;
                    out.t_precond += rr.t_precond;
                    step_krylov += rr.directions;
                    step_newton += rr.inner;
                    if (opt.verbose || precond.trace)
                        std::fprintf(stderr, "  step %d inc %d (t=%.4g) reduced contact: %s, %d directions (%d kept), %d inner, "
                                     "%d rebases, rel_r=%.3e\n", s + 1, inc_done + 1, t_trial, rr.ok ? "solved" : "not solved",
                                     rr.directions, reduced.size(), rr.inner, rr.rebases, rr.rel_r);
                    if (opt.verbose && path_dep && rr.ok)
                        std::fprintf(stderr, "  step %d inc %d: friction of late contact %.2e of all%s\n", s + 1, inc_done + 1, untimely,
                                     taken ? "" : ", smaller increments needed");
                    if (taken) {
                        res_norm = free_norm(r, sfix);
                        if (reduced_starts) dq_norm_last = blas::norm(q); // no step of Newton's says yet how far this is off
                    } else {
                        // With friction the answer depends on the load steps: they stay as they are, and Newton goes on
                        // from the point it had reached
                        if (too_large && !late_here && turned_back()) q_again = q;
                        reduced_flew = !rr.ok && !q_before.empty() && flies(q, &q_committed);
                        if (path_dep || reduced_starts) { q = q_reduced; problem.rollback_state(); }
                        else if (reduced_flew) {
                            q.assign(q_before.begin(), q_before.end());
                            problem.apply_dirichlet(lambda, q);
                            problem.rollback_state();
                        }
                        if (reduced_starts || reduced_flew) ct->set_pairing(partners);
                        measure();
                    }
                }
                if (!pr) dq.assign((size_t)n, 0.0);
                if (!ok) { inc_inverted = true; max_it = 0; }
                // Not solved: a smaller load step with the directions found, before the Newton iteration is asked
                else if (tried && !reduced_ok && !path_dep && !reduced_starts && !reduced_flew && !sd.direct && reduced_cuts < 3 && 0.5 * dt_try >= dt_min) { reduced_cuts++; max_it = 0; }
                else if (too_large && !late_here && turned_back()) { late_here = again = true; max_it = 0; }
                else if (too_large && may_halve && turned_back()) { path_cut = late_cut = true; max_it = 0; }
                else if (tried && !reduced_ok) reduced_off = true; // Newton alone for the rest of the step
            };
            // Friction of late contact at Newton's iterate shows already that a start would be thrown away
            auto in_time = [&]() {
                if (!reduced_starts) return true;
                const double e = problem.untimely_friction(true);
                if (precond.trace) std::fprintf(stderr, "  [RC] before the start: friction of late contact %.2e\n", e);
                return e <= untimely_max;
            };
            // Returns whether a point held more than its friction can: the forces are new then
            auto let_go = [&]() {
                holding = false;
                if (!problem.friction_holds(false)) return false;
                const bool ok = eval_residual(q, lambda, f_int, f_ext);
                if (!ok) { inc_inverted = true; max_it = 0; }
                res_norm = free_residual(f_ext, f_int, r);
                if (precond.trace) std::fprintf(stderr, "    [HOLD] inc=%d points let go, residual %.2e\n", inc_done + 1, res_norm);
                return true;
            };
            // Newton starts, since most contacts settle in a few steps of it. The space takes over once Newton struggles.
            if (ct && (reduced_sym_it <= 0 || reduced_cuts > 0 || path_cut)) {
                if (holding) let_go(); // it has a way of its own to find what slides
                if (!inc_inverted) run_reduced();
            }

            for (int it = 0; it < max_it; it++) {
                if (holding && (it >= 8 || res_norm <= (it > 0 ? 1e-2 : inc_tol_f) * std::max({free_norm(f_ext, sfix), blas::norm(f_int), f_ref_step, 1e-12}))) {
                    if (let_go()) { // Newton starts here
                        it_renewed = it;
                        max_it = std::max(max_it, it + opt.max_newton);
                        res_best = res_best_all = 1e300;
                        prev_rel_r = 0.0;
                        floor1 = floor2 = 1e300;
                        last_alpha = 1.0;
                        trial_res = bent = 0.0;
                        from_here = false;
                    }
                    if (inc_inverted) break;
                }
                const double bc_gap = gap_to(lambda, q);
                if (touch_place && !split.open && (parts || !placed)) {
                    const bool at_start = s == 0 && inc_done == 0 && it == 0 && pred_kind == '0';
                    if ((at_start || bc_gap <= 1e-12) && first_touch(at_start)) {
                        // From here on friction knows where the pair touched. An increment that stays whole starts over with that
                        const bool knows = !at_start && problem.friction_touches();
                        if (parts) {
                            split.open = touched = true;
                            split.t0 = t_cur;
                            split.end = t_trial;
                            split.dt = dt;
                            reject_to = 0.25 * (t_trial - t_cur);
                            if (opt.verbose || precond.trace)
                                std::fprintf(stderr, "  step %d inc %d (t=%.4g) it %d: contact pair %d with friction carries for the first time -> four parts of %.4g\n", s + 1, inc_done + 1, t_trial, it, (int)split.pairs[0] + 1, reject_to);
                            break;
                        }
                        if (knows) {
                            placed = place_only = true;
                            reject_to = dt_try;
                            break;
                        }
                    }
                }
                const double f_ext_n = free_norm(f_ext, sfix);
                const double f_int_all = blas::norm(f_int);
                const double f_ref = std::max({f_ext_n, f_int_all, f_ref_step, 1e-12});
                const double rel_r = res_norm / f_ref;
                last_rel_res = rel_r;
                const double res_prev = res_prev_it;
                res_prev_it = res_norm;
                // What the Newton iteration brings down: with pressure unknowns not the forces of their volume errors
                double merit = pr ? mixed(0.0, r, r_mix) : res_norm;
                const double rel_m = merit / f_ref;

                // Convergence check (never converge while a Dirichlet boundary gap remains)
                if (bc_gap <= 1e-12) {
                    bool eq_conv = false;
                    if (it == 0) {
                        // A zero-load strain-free birth starts at the previous equilibrium: accept it at inc_tol_f.
                        // So does a breakpoint sliver (the 1e-7 birth increment of a one-step-per-layer AM deck): its
                        // load change is <= 1e-6 of the step, and the residual already meets the tolerance.
                        const bool bp_sliver = hit_bp && dt_try <= 1e-6 * t_end;
                        const double it0_tol = (dyn || (reduced_ok && !reduced_starts) || (pred_kind == '0' && (problem.is_zero_load_birth_step() || bp_sliver)))
                                                   ? inc_tol_f : std::min(inc_tol_f, 1e-12);
                        if (rel_r <= it0_tol) eq_conv = true;
                        // An extrapolated start that already meets the tolerance of every other iterate is the solution. In the
                        // middle of a path that is the looser one: what it leaves open grows with the next start and is solved then.
                        const double pred_tol = path_loose ? inc_tol_f : opt.tol_f;
                        // The partners of a contact are still renewed below: a start from path_du may be the solution there too
                        if (((accept_pred && pred_kind != '0' && !dyn && !m.has_contact) || pred_kind == 'C') && rel_r <= pred_tol) {
                            eq_conv = true;
                        }
                    } else {
                        double du_inc2 = 0.0, u_tot2 = 0.0;
                        if (fsspin::threads() > 1 && n >= 8192) {
                            double sm[2] = {0, 0};
                            const double *qp = q.data(), *qcp = q_committed.data();
                            fsspin::preduce_sum_k<2>(n, sm, [=](std::ptrdiff_t lo, std::ptrdiff_t hi, double *o) {
                                double s0 = 0.0, s1 = 0.0;
                                for (std::ptrdiff_t i = lo; i < hi; i++) {
                                    const double d = qp[i] - qcp[i];
                                    s0 += d * d; s1 += qp[i] * qp[i];
                                }
                                o[0] = s0; o[1] = s1;
                            });
                            du_inc2 = sm[0]; u_tot2 = sm[1];
                        } else {
                            for (int i = 0; i < n; i++) {
                                const double d = q[i] - q_committed[i];
                                du_inc2 += d * d; u_tot2 += q[i] * q[i];
                            }
                        }
                        const double u_ref = std::max({std::sqrt(du_inc2), std::sqrt(u_tot2), 1e-12});
                        const double rel_dq = dq_norm_last / u_ref;
                        last_rel_dq = rel_dq;
                        if (opt.verbose)
                            std::fprintf(stderr, "  step %d inc %d (t=%.4g) it %d: rel_r=%.3e, rel_dq=%.3e\n",
                                         s + 1, inc_done + 1, t_trial, it, rel_r, rel_dq);
                        const double rel_dq_est = (prev_rel_r > 0.0) ? (rel_dq * (rel_r / prev_rel_r)) : rel_dq;
                        last_rel_dq_est = rel_dq_est;
                        const bool conv_f = (rel_r <= inc_tol_f) || lin_ok || dyn_ok;
                        const double est_dq_cap = loose_inc ? 0.1 : 1e-2;
                        const bool conv_u = lin_sys || (rel_dq <= inc_tol_u) || (rel_r <= 0.05 * inc_tol_f) ||
                                            (conv_f && rel_dq <= est_dq_cap && rel_dq_est <= inc_tol_u) ||
                                            (conv_f && dyn && bend <= 1e-2); // the tangent holds: the residual is the error
                        if (conv_f && (conv_u || (reduced_ok && !reduced_starts))) eq_conv = true;
                        // A part that ends up without any force (moved or turned by its supports alone) has nothing to
                        // measure the residual against: it is done once the residual is down to the rounding of the
                        // element forces, about 1e-16 x stiffness x displacement.
                        if (!eq_conv && rel_dq <= inc_tol_u) {
                            const Vec &kd = problem.fine_diag();
                            double ku2 = 0.0;
                            // no further than the model is large: a part far away would make every force look like rounding
                            const double reach = m.has_contact ? model_size : 1e300;
                            for (int i = 0; i < n; i++) { const double f = kd[(size_t)i] * std::min(std::fabs(q[(size_t)i]), reach); ku2 += f * f; }
                            if (res_norm <= 1e-14 * std::sqrt(ku2)) eq_conv = true;
                        }
                        // A tolerance below the rounding of the forces: every step solves for its residual to 5 % or better,
                        // so one that two steps have not halved is that rounding. Smaller increments would not lower it.
                        if (!eq_conv && rel_r <= 1e-8 && rel_r > inc_tol_f && rel_r > 0.5 * floor1 && floor1 > 0.5 * floor2 && floor1 <= 1e-8 && rel_dq <= 1e-6) eq_conv = true;
                        floor2 = floor1;
                        floor1 = rel_r;
                    }
                    if (eq_conv) {
                        if (glue_from >= 0) glue_it += newton_it - glue_from;
                        glue_from = -1;
                        const double al_tol = loose_inc ? std::max(opt.tol_f, 1e-3) : std::min(opt.tol_f, 1e-6);
                        const bool swept = al_sweeps < 12 && problem.augment_constraints(q, al_tol);
                        // The contact partners were fixed on the way here: the answer has to hold with those it has now.
                        // Partners that change for ever end the try (below), never with an answer that ignores them.
                        const bool renewed = !swept && problem.renew_contact_pairing(q);
                        if (swept || renewed) {
                            if (renewed) {
                                renewals++;
                                if (turned_back()) it_renewed = it;
                                if (opt.verbose) std::fprintf(stderr, "  step %d inc %d: contact partners renewed (%d), %d points kept at the rim\n", s + 1, inc_done + 1, renewals,
                                                              problem.contact_kept_at_rim());
                            } else {
                                al_sweeps++;
                                glue_from = newton_it;
                            }
                            max_it = std::max(max_it, it + (renewed ? 20 : 8));
                            const bool aok = eval_residual(q, lambda, f_int, f_ext);
                            if (!aok) break;
                            res_norm = free_residual(f_ext, f_int, r);
                            merit = pr ? mixed(0.0, r, r_mix) : res_norm;
                            // Points on the edge of two faces change partners with every step and move next to no force:
                            // the new partners stay then, and where the balance holds with them this is the answer.
                            if (renewed && res_norm <= 1e-3 * f_ref) {
                                problem.hold_contact_pairing(q);
                                // A point on the edge of two faces may go to and fro for ever: with the partners it has now
                                // every point that is pressed in carries, and that little force is all that is left open.
                                if (res_norm > inc_tol_f * f_ref && renewals >= most_renewals) open_share = res_norm / f_ref;
                                if (res_norm <= inc_tol_f * f_ref || open_share > 0.0) { inc_converged = true; break; }
                            }
                            if (renewed && renewals >= most_renewals) { unsettled = true; break; }
                            lin_ok = dyn_ok = false;
                            lin_solves = 0;
                            res_best = 1e300;
                            prev_rel_r = 0.0;
                            floor1 = floor2 = 1e300;
                            new_multipliers = true;
                            if (opt.verbose)
                                std::fprintf(stderr, "  step %d inc %d (t=%.4g) AL sweep %d: rel_r=%.3e\n",
                                             s + 1, inc_done + 1, t_trial, al_sweeps, res_norm / f_ref);
                            // Proceed immediately to linear/Newton polish with updated multipliers
                        } else {
                            if (inc_tol_f < 1e-8 && rel_r > inc_tol_f && rel_r > out.floor_res) {
                                out.floor_res = rel_r;
                                std::fprintf(stderr, "step %d: the residual falls no further than %.2e of the forces, the rounding of the numbers; the tolerance asks for %.2e\n",
                                             s + 1, rel_r, inc_tol_f);
                            }
                            inc_converged = true;
                            break;
                        }
                    }
                }
                // The error of the plastic strain shows before Newton has closed the increment
                if (it >= 2 && plastic_watch && (precond.trace || (plastic_reject && plastic_early)) && bc_gap <= 1e-12 && !holding && trial_res == 0.0) {
                    const double e = problem.trial_plastic_error();
                    if (precond.trace) e_rounds.push_back(e);
                    if (const double to = plastic_early ? plastic_shorter(e, 4.0) : 0.0; to > 0.0) {
                        out.rejects_early++;
                        step_reject(to, "error of the plastic strain on the way", e, plastic_most);
                        break;
                    }
                }
                // Newton struggles when its steps leave much of a large residual, or bring nothing again and again. Without
                // friction its solves are cheap and it gets two of them. Residuals that moved supports or new multipliers of
                // a tie raise say nothing about it.
                bool struggles = false;
                if (from_here && !new_multipliers && bc_gap <= 1e-12) {
                    full_steps++;
                    if (rel_r > 0.9 * prev_rel_r) idle_steps++;
                    struggles = !holding && rel_r > inc_tol_f && ((rel_r > 0.1 && ((start_over && rel_r > 0.25 * prev_rel_r) || full_steps >= reduced_sym_it)) ||
                                                      (rel_r > 1e-2 && idle_steps >= 1) || (rel_r > 1e-8 && idle_steps >= 3)) && // below 1e-8 it is the rounding
                                trial_res == 0.0;
                }
                from_here = bc_gap <= 1e-12 && !new_multipliers;
                new_multipliers = false;
                prev_rel_r = rel_r;

                if (ct && !reduced_done && reduced_sym_it < 90 && struggles && in_time()) {
                    const int builds = out.precond_builds + out.precond_refreshes + out.precond_rebuilds;
                    run_reduced();
                    // A start that failed leaves Newton where it was: it takes the step it would have taken in this iteration
                    const bool back = (reduced_starts || reduced_flew) && !reduced_ok && max_it > 0;
                    if (!back) {
                        if (max_it > 0) max_it = std::max(max_it, it + 2);
                        continue;
                    }
                    if (out.precond_builds + out.precond_refreshes + out.precond_rebuilds != builds) coarse_stale = true;
                }

                if (it_renewed > 0 && it >= (mip_full ? 10 : 6) && (late_run || merit > (mip_full ? 1e3 : 20.0) * std::max(res_best_all, 1e-12 * f_ref))) {
                    late_run = true;
                    late_its++;
                }
                if (it >= 2 && bc_gap <= 1e-12) res_best_all = std::min(res_best_all, merit);
                if (newton_not_finite(res_norm, merit) || (trial_res <= 0.0 && !holding && it - it_renewed >= (mip_full ? 10 : 6) && bc_gap <= 1e-12 && merit > (mip_full ? 1e3 : 20.0) * std::max(res_best, 1e-12 * f_ref))) {
                    if (opt.verbose)
                        std::fprintf(stderr, "  step %d inc %d: Newton diverging (res=%.3e vs best=%.3e)\n",
                                     s + 1, inc_done + 1, merit, res_best);
                    break;
                }
                if (it - it_renewed >= 2 && bc_gap <= 1e-12) res_best = std::min(res_best, merit);
                // A stalling damped Newton iteration (residual down < 2x over 3 iterations) on an increment whose
                // cutback switches to a gentler load path (the *MODEL CHANGE, REMOVE release ramp): cut back now.
                if (it < 64) rel_r_hist[it] = rel_m;
                // A start from path_du has another to fall back on: where its contact does not settle, each further iteration is
                // one of the dearest, and a start that is any good has the residual well down by now
                if (pred_kind == 'C' && it_renewed == 0 && it < 64 && trial_res == 0.0 &&
                    ((it >= 2 && rel_r > 0.9 && rel_r_hist[it - 1] > 0.9) ||
                     (it >= 4 && rel_r > 1e-2 && rel_m > 0.5 * *std::min_element(rel_r_hist, rel_r_hist + it - 1)))) break;
                // Contact and friction still settling (a part held by nothing but its contact and bolt): while the best
                // residual of the last 4 iterations is under half the best one before them, a cutback would only repeat
                // the same iterations, so go on past max_newton.
                if (m.has_contact && it + 1 >= max_it && it >= 8 && it < 60)
                    if (*std::min_element(rel_r_hist + it - 3, rel_r_hist + it + 1) <
                        0.5 * *std::min_element(rel_r_hist, rel_r_hist + it - 3)) max_it = it + 2;
                // No progress at all since the start of an increment whose Newton steps are taken in full: too long a step
                if (mip_full && it >= 6 && it < 64 && bc_gap <= 1e-12 && dt_try > 2.0 * dt_min && inc_done > 0 &&
                    *std::min_element(rel_r_hist + 1, rel_r_hist + it + 1) > 0.9) break;
                // The forces out of balance as large as all inner forces, iterate after iterate: Newton has lost the path.
                // Half the increment then, before more solves with a tangent that says nothing.
                if (!mip_full && !pr && !m.has_contact && !dyn && it >= 6 && it < 64 && bc_gap <= 1e-12 && dt_try > 2.0 * dt_min &&
                    *std::min_element(rel_r_hist + it - 4, rel_r_hist + it + 1) > 0.9) break;
                if (it >= 5 && it < 64 && bc_gap <= 1e-12 && last_alpha < 1.0 && rel_m > 0.5 * rel_r_hist[it - 3] &&
                    rel_r > 10.0 * inc_tol_f && problem.cutback_has_fallback()) {
                    if (opt.verbose || precond.trace)
                        std::fprintf(stderr, "  step %d inc %d it %d: Newton stalling (rel_r=%.3e), cutback to the "
                                     "fallback load path\n", s + 1, inc_done + 1, it, rel_r);
                    break;
                }

                // Update tangent (packs SIMD state & computes 3x3 block diagonal)
                const bool same_K = K_dyn && std::fabs(dt_try - dt_K) <= 1e-9 * dt_try;
                // The load goes on from the last solution: points that lie on their yield surface go on yielding
                if (it == 0 && pred_kind == '0' && inc_done >= 1 && path_dep && !at_bp) {
                    problem.start_loading();
                }
                t0 = now_sec();
                gpu_here(false);
                const LinOp &KT = same_K ? *K_dyn : problem.update_tangent(q, lambda);
                if (dyn && lin_sys) { K_dyn = &KT; dt_K = dt_try; }
                out.t_tangent += now_sec() - t0;

                // Build or refresh coarse preconditioner.
                // On finite-rotation non-hyperelastic structures (where scalar diag_drift is blind to rigid rotation),
                // refresh after the initial elastic step (inc=0, it=1) and on alternating increments plus the final
                // increment. On hyperelastic stretch/shear blocks, rely on diag_drift and Krylov-growth triggers.
                t0 = now_sec();
                const double drift = same_K ? 0.0 : precond.diag_drift(problem.fine_diag());
                const bool pat_changed = !same_K && problem.coarse_pattern_changed();
                if (lin_step && it == 0 && !lin_rec.P.empty() &&
                    (drift > 1e-9 || fix_changed || pat_changed || lin_fixed != sfix)) lin_rec.clear();
                if (drift > 1e-9 || pat_changed || rigid.fix != sfix) rigid.B.clear();
                const bool elastic_eig = problem.is_elastic_eigenstrain() && !dyn;
                bool want_rf_inc = !lin_sys && rf_inc && !m.has_hyperelastic &&
                                   ((inc_done == 0 && it == 1) ||
                                    (inc_done >= 1 && it == 0 && ((inc_done % 2 == 1) || is_final_inc)));
                // Elastic eigenstrain: no finite rotation the diagonal drift cannot see, so skip the rotation refresh
                // while the diagonal holds and the last solve was cheap.
                if (want_rf_inc && elastic_eig && drift < 0.01 && last_kr_it < 25) want_rf_inc = false;
                // The mass keeps the solves of a *DYNAMIC step short: only when they get long
                const bool dyn_same = dyn && !past_off && drift < 0.02 && last_kr_global < 25;
                past_used = past_used || dyn_same;
                if (dyn_same) want_rf_inc = false;
                const bool fix_stale = precond.amg_fixed_stale();
                // Small displacements turn nothing, and where the matrix is the one the hierarchy was made from (contact,
                // plasticity before it yields and after it unloads), a new one is the same again.
                const bool same_matrix = (m.has_contact || path_dep) && !dyn && !lin_sys && !m.has_hyperelastic && precond.built && !pat_changed && !fix_changed &&
                                         !fix_stale && !large_disp && drift < 1e-3;
                if (same_matrix) want_rf_inc = coarse_stale = false;
                const bool lagged = worn.on && m.has_contact && gpu_lag > 0.0 && precond.built && worn.extra < gpu_lag && drift < 0.5;
                if (lagged) want_rf_inc = false;
                const bool shape_stale = !same_K && !lin_sys && precond.follow_shape &&
                                         precond.turned(problem) >= (lagged ? 5.0 : 1.0) * rebuild_turn;
                bool need_coarse = !precond.built || (same_K ? coarse_stale : shape_stale || fix_changed || pat_changed || fix_stale || coarse_stale ||
                                         want_rf_inc ||
                                         (m.has_contact && drift >= 0.15 && !lagged) ||
                                         (!m.has_contact && !dyn && !elastic_eig && precond.age > 0 && drift >= refresh_drift && !lagged) ||
                                         (it == 0 && ((drift >= opt.refresh_diag_drift && !lagged) || (precond.age >= refresh_every && !dyn_same))) ||
                                         (precond.age >= refresh_every && drift >= 0.02));
                bool need_lmax = !precond.lmax_valid;
                // Yielding spreads the spectrum of the blocks the smoother divides by. A bound from before that makes the
                // smoother overshoot, the cycle indefinite and the solve break down. A patch of contact on a yielding part does
                // so too, and it is too small for the mean drift to show: once points have yielded, every new tangent has its own bound.
                if (path_dep && !dyn && !same_K && (m.has_contact ? problem.plastic_error() > 0.0 : drift - precond.lmax_drift >= 0.05)) need_lmax = true;
                if (lagged && drift - precond.lmax_drift >= 0.15) need_lmax = true;
                // An exact factor is renewed when its own iterations say so, not by how far the diagonal has moved
                if (precond.exact.have && precond.exact.on && precond.built && !fix_changed && !pat_changed && !fix_stale && !coarse_stale && !shape_stale) {
                    const bool worn = !same_K && precond.exact.worn();
                    if (need_coarse && !worn && drift >= 0.15) { // the smoother still follows it
                        precond.keep_diag(problem);
                        need_lmax = true;
                    }
                    need_coarse = worn;
                }
                if (precond.at_rest()) {
                    fix_changed = coarse_stale = need_lmax = false;
                } else if (need_coarse) {
                    const int st_code = precond.build_or_refresh_coarse(problem, fix_changed || pat_changed || fix_stale || shape_stale,
                                                                     !(fix_changed || pat_changed || fix_stale));
                    fix_changed = false;
                    if (st_code == 0 || st_code == 2 || shape_stale || coarse_stale || drift >= 0.30 || (m.has_contact && drift >= 0.15)) need_lmax = true;
                    coarse_stale = false;
                    count_build(st_code);
                } else {
                    precond.age++;
                }
                if (need_coarse && lin_step) { // one tangent for all steps to come: the hierarchy is not refreshed
                    bool all = true;
                    for (int z = s + 1; z < n_steps && all; z++) all = problem.is_linear_step(z);
                    if (all) {
                        problem.release_coarse();
                        if (precond.amg) precond.amg->release_build();
                    }
                }
                if (!same_K || need_coarse) {
                    precond.update_fine(problem, KT, problem.fine_diag(), problem.mean_diag(), need_lmax);
                    if (need_lmax) precond.lmax_drift = precond.age == 0 ? 0.0 : drift;
                }
                own_level = precond.age == 0 || (same_K && own_level);
                has_yielded = has_yielded || problem.plastic_error() > 0.0;
                out.t_precond += now_sec() - t0;

                // Build linear RHS with exact Dirichlet lifting: rhs_f = r_f - K_{T,fb} * du_bc
                const Vec *rhs_ptr = &r;
                double rhs_norm = res_norm;
                if (bc_gap > 1e-12) {
                    k_du_bc.resize((size_t)n);
                    rhs.resize((size_t)n);
                    problem.apply_tangent_unmasked(du_bc, k_du_bc);
                    nl_vfor(n, [&](std::ptrdiff_t i) { rhs[i] = sfix[i] ? 0.0 : (r[i] - k_du_bc[i]); });
                    if (proj && proj->valid) proj->project(rhs);
                    rhs_norm = free_norm(rhs, sfix);
                    rhs_ptr = &rhs;
                } else Vec().swap(rhs);

                // Linear solve: KT * dq_f = rhs
                // Pass normalized (rel_r, inc_tol_f) to Eisenstat-Walker so f_ref collapse after predictor
                // axial-tension relief does not falsely trigger superlinear damping to 1e-5.
                const bool use_fcg = (krylov_choice == "auto" || krylov_choice == "fcg") && problem.tangent_is_symmetric();
                double lin_tol = lin_step
                    ? std::min(0.2 * opt.tol_f, 1e-8)
                    : ((bc_gap > 1e-12) ? 1e-3
                       : ew.next(rel_m, inc_tol_f));
                // Elastic eigenstrain, final increment: the Newton map is near-linear, so solve the first correction
                // tighter and polish straight to opt.tol_f in the second (2 Newton iterations per layer step).
                const bool full_inc = is_final_inc || dyn; // an increment that has to meet opt.tol_f
                const bool ew_tight = !lin_step && elastic_eig && is_sym_step && is_final_inc && bc_gap <= 1e-12;
                if (ew_tight && it == 0) {
                    // 1e-3 floor: fewest Krylov iterations on the AM tiers at tol 1e-8 and 1e-5 (3e-4 over-solves it 0;
                    // 1.5e-3 / 2e-3 add Newton iterations on the many-layer tier).
                    lin_tol = std::clamp(std::max(1e-3, 0.5 * opt.tol_f), 1e-3, 5e-3);
                } else if (!lin_step && bc_gap <= 1e-12 && it == 0 && rel_m > 0.5 && (use_fcg || inc_done == 0)) {
                    // Cheaply relieve predictor-induced axial tension before tightening on the relaxed tangent
                    lin_tol = std::max(lin_tol, 5e-2);
                }
                if (!lin_step && bc_gap <= 1e-12 && it >= 1 && rel_m > 50.0 * inc_tol_f && last_rel_dq > 0.0 &&
                    !(ew_tight && rel_r < 5e-3)) {
                    // Do not over-solve far below the O(rel_dq^2) quadratic Newton remainder
                    lin_tol = std::max(lin_tol, std::min(ew.eta_max, 0.15 * last_rel_dq));
                }
                // Points that begin to yield or change their contact leave a share of the residual that hardly falls from one
                // step to the next: what the linear solve removes far below it comes back.
                constexpr double bent_share = 0.5;
                if (kinks && !lin_step && !dyn && !ew_tight && !pr && bc_gap <= 1e-12 && it >= 1 && bent > 0.0) {
                    lin_tol = std::max(lin_tol, std::min(2e-2, bent_share * bent));
                    if (!full_inc) lin_tol = std::max(lin_tol, std::min(5e-2, 0.4 * inc_tol_f / rel_m));
                }
                const bool ew_polish = ew_tight && it >= 1 && res_norm <= 1e-2 * f_ref && res_norm < 0.05 * res_prev;
                const bool final_polish = ew_polish ||
                                          (!lin_step && !pr && full_inc && bc_gap <= 1e-12 &&
                                           ((res_norm <= 100.0 * opt.tol_f * f_ref) ||
                                            (use_fcg && res_norm <= 1000.0 * opt.tol_f * f_ref && last_rel_dq > 0.0 && last_rel_dq <= 5e-3)));
                if (final_polish) {
                    // Solve just tight enough to cross opt.tol_f with a 2.5x safety margin in 1 final step
                    const double need_eta = 0.4 * (opt.tol_f * f_ref) / std::max(res_norm, 1e-30);
                    lin_tol = std::clamp(need_eta, ew_polish ? 1e-8 : 1e-5, 5e-2);
                }
                else if (mip_full && it >= 1) lin_tol = std::min(lin_tol, lin_cap);
                // The last step made the forces out of balance grow: the plastic zone is not found yet, and a tangent that
                // was wrong by that much deserves no digits.
                const bool lost = path_dep && !m.has_contact && !dyn && !mip_full && !final_polish && it >= 1 && it < 64 &&
                                  bc_gap <= 1e-12 && rel_r_hist[it] > rel_r_hist[it - 1];
                if (lost) lin_tol = std::max(lin_tol, 0.3);
                // Contact that still changes leaves about 2e-3 of the residual, however far the linear solve goes
                if (frictionless && !final_polish && !mip_full && bc_gap <= 1e-12 && it >= 1) lin_tol = std::max(lin_tol, 2e-3);
                // One solve ends the increment
                if (lin_sys && dyn) lin_tol = std::clamp(0.3 * opt.tol_f * f_ref / std::max(rhs_norm, 1e-30), 1e-10, 0.1);

                // *DYNAMIC: as far as the tangent has been true, one solve goes all the way
                const bool use_past = dyn && !past_off && !lin_sys && !pr && use_fcg && bc_gap <= 1e-12;
                past_used = past_used || use_past;
                if (use_past && past.fixed != sfix) { past.clear(); past.fixed = sfix; }
                const bool straight = use_past && bend <= 1e-2;
                if (straight) lin_tol = std::clamp(std::max(0.4 * inc_tol_f * f_ref / std::max(res_norm, 1e-30), 0.5 * bend), 1e-6, 5e-2);
                double start_gain = 1.0; // residual of the start vector, relative
                bool from_past = false;
                if (use_past && past.start(problem, r, x_start)) {
                    t0 = now_sec();
                    KT.apply(x_start, b_start);
                    nl_vfor(n, [&](std::ptrdiff_t i) { b_start[i] = sfix[i] ? 0.0 : r[i] - b_start[i]; });
                    if (proj && proj->valid) proj->project(b_start);
                    start_gain = free_norm(b_start, sfix) / std::max(res_norm, 1e-300);
                    from_past = start_gain < 0.7;
                    if (from_past) {
                        rhs_ptr = &b_start;
                        lin_tol = std::min(lin_tol / std::max(start_gain, 1e-12), 0.5);
                    } else {
                        start_gain = 1.0;
                    }
                    out.t_krylov += now_sec() - t0;
                }

                const LinOp *base_A = &KT;
                // Use F32OuterOp on inexact Newton steps, including the final polish while it gets on, when lin_tol >= 2e-4
                // (non-symmetric FGMRES final_polish uses exact FP64 KT when lin_tol < 2e-3; loose polish <=1e-4 stays fast in FP32).
                // Without soft springs or contact the residual in single precision is one to trust: no product in double.
                const bool all_stiff = m.springs.empty() && !m.has_contact && !dyn;
                const bool f32_tol_ok = final_polish && !straight
                    ? ((f32_polish_from == 0.0 || res_norm <= 0.2 * f32_polish_from) && ((use_fcg && lin_tol >= 2e-4) || (!use_fcg && krylov_choice != "minres" && lin_tol >= (all_stiff ? 5e-4 : 2e-3))))
                    : ((use_fcg && lin_tol >= 2e-4) || (!use_fcg && krylov_choice != "minres" && lin_tol >= 5e-4));
                // The first two solves of a linear step: energy stop, operator in mixed precision
                const bool lin_cg = lin_step && use_fcg && lin_etol > 0.0 && lin_solves < 2;
                const bool want_f32_outer = allow_f32_outer && !soft_held && precond.use_f32_smooth && (lin_step ? lin_cg : f32_tol_ok);
                if (want_f32_outer) {
                    if (final_polish) f32_polish_from = res_norm;
                    f32_op.sfix = &sfix;
                    f32_op.md = problem.mean_diag();
                    base_A = &f32_op;
                }

                std::unique_ptr<NlProjOp> pKT, pKT64, pM;
                const LinOp *Aop = base_A, *A64 = &KT, *Mop = &precond; // A64: the operator in double precision
                if (proj && proj->valid) {
                    // The right side and every result are projected, so the vectors of a Krylov space that starts from zero
                    // stay in the kernel. The space kept from another solve and the mixed system bring vectors of their own.
                    const bool inside = use_fcg && !lin_cg && !pr;
                    pKT = std::make_unique<NlProjOp>(*base_A, *proj, inside);
                    pKT64 = std::make_unique<NlProjOp>(KT, *proj, inside);
                    pM = std::make_unique<NlProjOp>(precond, *proj, inside);
                    Aop = pKT.get();
                    A64 = pKT64.get();
                    Mop = pM.get();
                }

                bool fell_back = false; // the last residual of the solve is not in kr_ws.r
                bool on_gpu = false;    // the last solve ran on the graphics card

                // A part that nothing holds fails at every step length: say so instead of cutting back to the end. Contact may
                // still have to close: with it only what no contact can hold, the model as a whole, ends the step here. With
                // springs nothing does: one with a curve may stiffen, and a very soft one that steadies a balanced part lies under
                // the limit in loose_part. A single body is looked for before the last cutback and named if that fails too.
                auto look_for_loose = [&](bool last) {
                    if ((looked && !last) || pred_kind == 'C') return; // the normal start has the say
                    looked = true;
                    LooseAsk ask;
                    ask.step = &sd;
                    ask.q = &q;
                    ask.trace = precond.trace;
                    const bool sprung = !m.springs.empty();
                    ask.bodies = last || !m.has_contact;
                    if (proj && proj->valid) ask.project = [&](Vec &v) { proj->project(v); };
                    if (sprung && !last) return;
                    loose_why = loose_part(m, sfix, KT, *rhs_ptr, ask);
                    if (!loose_why.empty() && !last) fail("nonlinear step " + std::to_string(s + 1) + ": " + loose_why);
                };
                if (it == 0 && cutbacks > 0 && !dyn) look_for_loose(0.5 * dt_try < dt_min);

                // A motion the supports leave free is free for every load, also for one that does not push it: that solve converges.
                // Asked at the start of a step with small displacements: with large ones the stress may hold the part. So may
                // a preload that a later perturbation step keeps: there only a load that pushes along the motion is refused.
                // Contact may hold one body at another, and a removed element may leave an island in balance: there only the
                // model as a whole.
                const Model::StepData *const now = s < (int)m.step_data.size() ? &m.step_data[(size_t)s] : nullptr;
                if (it == 0 && inc_done == 0 && cutbacks == 0 && !dyn && !pert_step && !(now ? now->nlgeom : m.has_nlgeom) &&
                    !(seen_supports && (!now || (seen_supports->fixed.same_block(now->fixed) && seen_supports->elem_active.same_block(now->elem_active))))) {
                    const double t_look = now_sec();
                    seen_supports = now;
                    const bool whole = m.has_contact || m.has_model_change;
                    if (supports_leave_free(m, &problem.supports(), now, whole)) {
                        LooseAsk ask;
                        ask.step = now;
                        ask.trace = precond.trace;
                        ask.bodies = !whole;
                        if (proj && proj->valid) ask.project = [&](Vec &v) { proj->project(v); };
                        for (const bool any : {false, true}) { // first as one that the load pushes
                            if (any && m.has_perturbation) break;
                            ask.any = any;
                            const std::string why = loose_part(m, sfix, KT, *rhs_ptr, ask);
                            if (!why.empty()) fail("nonlinear step " + std::to_string(s + 1) + ": " + why);
                        }
                    }
                    if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: supports %.2f ms\n", 1e3 * (now_sec() - t_look));
                }

                bool short_solve = false; // on an old coarse level: ko.maxiter bounds all parts of the solve together
                bool lifted = false; // r_mix has the forces of du_bc: k_du_bc does not outlive the first solve
                auto run_krylov = [&](KrylovOpts &ko) -> KrylovResult {
                    if (pr) {
                        // Close to the end the forces of the volume errors have to meet the tolerance too; before that
                        // their real size says nothing about the displacements.
                        const bool soft = bc_gap > 1e-12 || rel_m > std::max(0.3 * std::sqrt(inc_tol_f), inc_tol_f);
                        // Single precision for the operator while the solve is not tight: the soft share of the volume
                        // stiffness in A leaves it well conditioned, and the next Newton residual is in double precision.
                        const double pr_tol = soft ? ko.tol : std::clamp(0.3 * inc_tol_f * f_ref / std::max(blas::norm(r_mix), 1e-300), 1e-10, 0.1);
                        const bool pr_f32 = allow_f32_outer && !lin_step && precond.use_f32_smooth && pr_tol >= 1e-4;
                        if (pr_f32) { f32_op.sfix = &sfix; f32_op.md = problem.mean_diag(); }
                        PressureSystem S(pr_f32 ? static_cast<const LinOp &>(f32_op) : KT, precond, *pr, proj && proj->valid ? proj.get() : nullptr, soft, kr_ws.D[0]);
                        PressurePrecond P(S);
                        const size_t nq = (size_t)n, ne = (size_t)S.ne;
                        Vec v(ne, 0.0);
                        if (bc_gap > 1e-12) {
                            if (!lifted) {
                                for (size_t i = 0; i < nq; i++) r_mix[i] = sfix[i] ? 0.0 : r_mix[i] - k_du_bc[i];
                                if (S.proj) proj->project(r_mix);
                                lifted = true;
                            }
                            pr->volume(du_bc, v);
                        }
                        r_mix.resize(nq + ne); // the pressures behind the displacements, while the solve lasts
                        for (size_t j = 0; j < ne; j++) r_mix[nq + j] = -S.scale(j) * (pr->gap()[j] + pr->stiffness()[j] * v[j]);
                        ko.etol = 0.0;
                        ko.fine_basis = true;
                        if (ko.use_initial_guess && dq.size() == nq && dp_mix.size() == ne) dq.insert(dq.end(), dp_mix.begin(), dp_mix.end());
                        if (!soft) ko.tol = std::clamp(0.3 * inc_tol_f * f_ref / std::max(blas::norm(r_mix), 1e-300), 1e-10, 0.1);
                        KrylovResult kr = fgmres(S, &P, r_mix, dq, ko);
                        r_mix.resize(nq);
                        dp_mix.assign(dq.begin() + n, dq.end());
                        dq.resize((size_t)n);
                        return kr;
                    }
                    if (krylov_choice == "minres" && problem.tangent_is_symmetric()) {
                        KrylovResult kr = minres(*Aop, Mop, *rhs_ptr, dq, ko);
                        if (kr.breakdown && !kr.converged) {
                            ko.use_initial_guess = false;
                            KrylovResult kr2 = fgmres(*Aop, Mop, *rhs_ptr, dq, ko);
                            drop_fgmres_basis();
                            kr2.iters += kr.iters;
                            return kr2;
                        }
                        return kr;
                    }
                    if (lin_cg) {
                        const bool more = it == 0 && s + 1 < n_steps && problem.is_linear_step(s + 1) && lin_rec.P.empty();
                        ko.tol = std::clamp(opt.tol_f * f_ref / std::max(rhs_norm, 1e-300), 1e-10, 0.1);
                        ko.etol = lin_etol;
                        ko.energy0 = lin_energy;
                        if (bc_gap > 1e-12) { // dq corrects the moved supports: the energy is that of both
                            ko.lift2 = problem.lift_energy();
                            ko.lift_f = &r;
                        }
                        if (more) lin_fixed = sfix;
                        lin_rec.last = s + 1 >= n_steps;
                        auto done = [&](KrylovResult &k) {
                            if (!opt.balance || !k.converged || k.iters == 0) return;
                            if (rigid.B.empty()) rigid.build(m, sfix, *Aop, proj && proj->valid ? proj.get() : nullptr);
                            rigid.step(kr_ws.r, dq);
                        };
                        KrylovResult kr = cg_recycle(*Aop, *Mop, *rhs_ptr, dq, ko, &lin_rec, more);
                        if (!kr.breakdown) { done(kr); return kr; }
                        // The V-cycle is indefinite when its smoother overshoots: once more with a safe weight
                        if (precond.trace) std::fprintf(stderr, "  [T] %s after %d iterations\n", kr.note.c_str(), kr.iters);
                        look_for_loose(false);
                        lin_rec.clear();
                        precond.lmax *= 1.5;
                        if (precond.amg) precond.amg->amg->safe_smoother();
                        KrylovResult kr1 = cg_recycle(*Aop, *Mop, *rhs_ptr, dq, ko, &lin_rec, more);
                        kr1.iters += kr.iters;
                        if (!kr1.breakdown) { done(kr1); return kr1; }
                        lin_rec.clear();
                        ko.tol = lin_tol;
                        ko.etol = 0.0;
                        KrylovResult kr2 = fcg(*A64, Mop, *rhs_ptr, dq, ko, fcg_m);
                        if (kr2.breakdown && !kr2.converged) {
                            ko.use_initial_guess = (kr2.iters > 1);
                            KrylovResult kr3 = fgmres(*A64, Mop, *rhs_ptr, dq, ko);
                            drop_fgmres_basis();
                            kr3.iters += kr2.iters;
                            kr2 = kr3;
                        }
                        kr2.iters += kr1.iters;
                        return kr2;
                    }
                    on_gpu = false;
                    if (!lin_step && !dyn && !(proj && proj->valid) && !ko.use_initial_guess && gpu_here(true)) {
                        KrylovResult kr;
                        on_gpu = solve_gpu(*A64, use_fcg, !m.has_contact || precond.large_def, *rhs_ptr, dq, ko, kr, coarse_stale);
                        if (on_gpu) return kr;
                    }
                    if (use_fcg) {
                        KrylovResult kr = fcg(*Aop, Mop, *rhs_ptr, dq, ko, fcg_m);
                        fell_back = kr.breakdown && !kr.converged;
                        if (fell_back) {
                            // Indefinite tangent or float32 rounding breakdown: continue seamlessly in FP64 FGMRES!
                            // A step good to a digit is worth more to Newton than many iterations on a tangent that just
                            // turned indefinite: a short run first, the long one only when that is no use as a step.
                            ko.use_initial_guess = (kr.iters > 1);
                            // That short run keeps the precision of the solve that broke down; the long one is in double.
                            const int kmax = short_solve ? std::max(1, ko.maxiter - kr.iters) : ko.maxiter;
                            ko.maxiter = kmax;
                            const bool brief = !lin_step && !dyn && (!m.has_contact || precond.large_def);
                            if (brief) ko.maxiter = std::min(kmax, breakdown_max);
                            else look_for_loose(false);
                            for (std::vector<Vec> *l : {&kr_ws.D, &kr_ws.AD}) for (Vec &v : *l) Vec().swap(v); // not needed any more
                            // The short run stops where its result counts as a step, so a small basis is enough. With contact
                            // it goes for the full tolerance: rough steps keep opening and closing points.
                            KrylovOpts kb = ko;
                            if (brief && !m.has_contact) { kb.restart = std::min(ko.restart, 10); kb.tol = std::max(ko.tol, 0.3); }
                            KrylovResult kr2 = fgmres(brief ? *Aop : *A64, Mop, *rhs_ptr, dq, kb);
                            if (!kr2.converged && ko.maxiter < kmax) {
                                if (kr2.rel_res <= 0.3) {
                                    kr2.converged = true;
                                    coarse_stale = precond.age > 0;
                                } else {
                                    look_for_loose(false);
                                    const int it2 = kr2.iters;
                                    ko.use_initial_guess = true;
                                    // A few restarts at a time. On a tangent that is really indefinite the residual
                                    // stands still: stop as soon as the last ones forecast that the limit comes first.
                                    const int part = 4 * std::max(1, ko.restart);
                                    int used = it2;
                                    for (double before = kr2.rel_res; used < kmax; before = kr2.rel_res) {
                                        ko.maxiter = std::min(part, kmax - used);
                                        kr2 = fgmres(*A64, Mop, *rhs_ptr, dq, ko);
                                        used += std::max(kr2.iters, 1);
                                        if (kr2.converged || kr2.breakdown || !(kr2.rel_res > 0.0)) break;
                                        const double parts_left = (double)(kmax - used) / part;
                                        if (!(kr2.rel_res * std::pow(kr2.rel_res / std::max(before, 1e-300), parts_left) <= ko.tol)) break;
                                    }
                                    if (!kr2.converged && kr2.rel_res <= 0.3) kr2.converged = true; // of use as a step, as above
                                    kr2.iters = used;
                                }
                            }
                            ko.maxiter = kmax;
                            drop_fgmres_basis();
                            kr2.iters += kr.iters;
                            return kr2;
                        }
                        return kr;
                    }
                    if (base_A == &f32_op) {
                        KrylovOpts ko1 = ko;
                        ko1.maxiter = std::min(ko.maxiter, ko.restart);
                        KrylovResult kr = fgmres(*Aop, Mop, *rhs_ptr, dq, ko1);
                        // The residual in single precision says nothing about a part that only a soft spring holds in
                        // the direction it slides: the forces of that motion are smaller than the rounding. Look at the
                        // real one, and go on in double precision when it is too large.
                        if (kr.converged && all_stiff) return kr;
                        if (kr.converged) ko.tol *= 2.0;
                        ko.use_initial_guess = kr.converged || kr.iters > 1;
                        if (short_solve) {
                            ko.maxiter -= kr.iters;
                            if (ko.maxiter <= 0) { kr.converged = false; return kr; }
                        }
                        KrylovResult kr2 = solve_unsym(*A64, Mop, *rhs_ptr, dq, ko);
                        kr2.iters += kr.iters;
                        return kr2;
                    }
                    return solve_unsym(*Aop, Mop, *rhs_ptr, dq, ko);
                };

                KrylovOpts ko;
                ko.tol = lin_tol;
                ko.etol = (use_fcg && !lin_step && !final_polish && !lost && !straight && !from_past && bc_gap <= 1e-12 && etol_fac > 0.0)
                    ? std::min(0.02, etol_fac * lin_tol) : 0.0;
                if (straight && dyn_etol > 0.0) {
                    dyn_energy = std::max(dyn_energy, std::fabs(blas::dot(q, f_int)));
                    if (dyn_energy > 0.0) { ko.etol = dyn_etol; ko.energy0 = dyn_energy; }
                }
                ko.maxiter = opt.max_krylov;
                ko.restart = opt.fgmres_restart;
                ko.fixed_M = true;
                // Slender parts that turn far leave a tangent near singular: rounding to 16 bits cost a bent beam a fifth more iterations.
                ko.fine_basis = large_disp && !m.has_contact;
                ko.use_initial_guess = false;
                ko.verbose = false;
                ko.ws = &kr_ws;

                // Nobody reads the forces of q any more: the residual r has them. Their room serves the solver, then the
                // line search, whose accepted state comes back into f_int and f_ext.
                if (pr && bc_gap > 1e-12) Vec().swap(f_int); // k_du_bc is still read in the solve
                else { Vec().swap(kr_ws.w); kr_ws.w.swap(f_int); }
                Vec().swap(kr_ws.z);
                kr_ws.z.swap(f_ext);
                if (pr) { // the system with the pressures has a residual of its own
                    Vec().swap(kr_ws.r);
                    kr_ws.r.swap(r);
                    Vec().swap(rhs);
                    Vec().swap(r_mix_try);
                    rhs_ptr = &r_mix;
                }

                t0 = now_sec();
                // MINRES and the CG of a linear step need a preconditioner that stays as it is
                auto begin_direct = [&] {
                    const bool rows = proj && proj->valid, cg = lin_cg || krylov_choice == "minres";
                    precond.direct->begin_solve(problem, sfix, q, true, !rows, rows ? &proj->C : nullptr, !cg, lin_step && lin_solves > 0, kr_ws);
                };
                ko.may_quit = lin_step;
                begin_direct();
                const int old_level_max = std::max(40, 4 * own_iters);
                short_solve = (m.has_contact || has_yielded) && !lin_step && !own_level && !precond.at_rest() && !precond.direct->in_use() &&
                              old_level_max < ko.maxiter;
                const KrylovOpts ko_whole = ko;
                const int cg_unsym_was = cg_unsym;
                if (short_solve) ko.maxiter = old_level_max;
                KrylovResult kr = run_krylov(ko);
                precond.direct->end_solve(!short_solve || kr.converged);
                const double t_kr_this = now_sec() - t0;
                out.t_krylov += t_kr_this;
                if (precond.trace) {
                    std::fprintf(stderr, "  [T] inc=%d(%c) it=%d rel_r=%.2e start=%.2e lin=%.2e etol=%.2e f32=%d kr=%d(r=%.2e,%.1fms) d=%.3f rf=%d\n",
                                 inc_done + 1, pred_kind, it, rel_r, start_gain, lin_tol, ko.etol, (int)(base_A == &f32_op), kr.iters, kr.rel_res,
                                 t_kr_this * 1e3, drift, (int)need_coarse);
                }
                step_krylov += kr.iters;
                last_kr_it = kr.iters;
                last_kr_global = kr.iters;
                newton_it++;
                step_newton++;
                worn.on = on_gpu && kr.converged;
                if (worn.on) {
                    const double digits = std::max(0.5, -std::log10(std::max(kr.rel_res, 1e-16)));
                    if (precond.age == 0 || worn.rate == 0.0) { worn.rate = 1e300; worn.extra = 0.0; }
                    worn.rate = std::min(worn.rate, kr.iters / digits);
                    worn.extra += kr.iters - worn.rate * digits;
                }

                bool whole = true;     // kr is a solve from its start
                double rel_from = 1.0;     // the residual that kr started from
                if (short_solve && !kr.converged) {
                    short_solve = whole = false;
                    cg_unsym = cg_unsym_was; // too few iterations to judge them by
                    t0 = now_sec();
                    const int st_code = precond.build_or_refresh_coarse(problem, precond.amg_fixed_stale() ||
                                                                              problem.coarse_pattern_changed());
                    if (st_code == 1) out.precond_refreshes++;
                    else if (st_code == 2) out.precond_rebuilds++;
                    precond.update_fine(problem, KT, problem.fine_diag(), problem.mean_diag(), true);
                    precond.lmax_drift = 0.0;
                    own_level = true;
                    coarse_stale = false;
                    const double t_new = now_sec() - t0;
                    out.t_precond += t_new;
                    ko = ko_whole;
                    ko.use_initial_guess = std::isfinite(kr.rel_res);
                    if (ko.use_initial_guess && kr.rel_res > 0.0) rel_from = kr.rel_res;
                    t0 = now_sec();
                    begin_direct();
                    KrylovResult kr2 = run_krylov(ko);
                    precond.direct->end_solve();
                    out.t_krylov += now_sec() - t0;
                    if (precond.trace)
                        std::fprintf(stderr, "  [T]   coarse level renewed after %d iterations (r=%.2e, bound %d), %.1f ms; went on: kr=%d(r=%.2e,%.1fms)\n", kr.iters,
                                     kr.rel_res, old_level_max, t_new * 1e3, kr2.iters, kr2.rel_res, (now_sec() - t0) * 1e3);
                    step_krylov += kr2.iters;
                    kr = kr2;
                    if (!kr.converged && !kr.quit && kr.rel_res > 0.5) look_for_loose(false);
                } else if (!kr.converged && !kr.quit && kr.rel_res > 0.5) look_for_loose(false);
                if (!kr.converged && !kr.quit && precond.age > 0) {
                    t0 = now_sec();
                    const int st_code = precond.build_or_refresh_coarse(problem, precond.amg_fixed_stale() ||
                                                                              problem.coarse_pattern_changed());
                    if (st_code == 1) out.precond_refreshes++;
                    else if (st_code == 2) out.precond_rebuilds++;
                    precond.update_fine(problem, KT, problem.fine_diag(), problem.mean_diag(), true);
                    out.t_precond += now_sec() - t0;
                    ko.use_initial_guess = false;
                    t0 = now_sec();
                    begin_direct();
                    KrylovResult kr2 = run_krylov(ko);
                    precond.direct->end_solve();
                    out.t_krylov += now_sec() - t0;
                    step_krylov += kr2.iters;
                    kr = kr2;
                    own_level = true;
                } else if (whole && !precond.exact.have && kr.iters > std::max(opt.refresh_krylov_thresh, 2 * std::max(base_krylov, 8)) && precond.age > 0 &&
                           (precond.age > 1 || !elastic_eig)) {
                    // (Elastic eigenstrain: an AMG built one Newton iteration ago is not stale; a rebuild there only
                    // repeats the same hierarchy.)
                    // Defer refresh until the next Newton iteration (avoid wasting a refresh if this increment just converged!)
                    coarse_stale = true;
                }
                // once more with the factor in double precision if need be; without one where a solve was left for it in vain
                while (!kr.converged && (precond.direct->rescue() || kr.quit)) {
                    if (lin_cg) lin_rec.clear();
                    ko.use_initial_guess = false;
                    ko.maxiter = std::max(opt.max_krylov, 200);
                    t0 = now_sec();
                    begin_direct();
                    kr = run_krylov(ko);
                    precond.direct->end_solve();
                    out.t_krylov += now_sec() - t0;
                    if (precond.trace) std::fprintf(stderr, "  [T]   again with the factor: kr=%d(r=%.2e,%.1fms)\n", kr.iters, kr.rel_res, (now_sec() - t0) * 1e3);
                    step_krylov += kr.iters;
                }
                lin_failed = lin_step && !kr.converged;
                if (own_level && whole && !lin_step && kr.converged && kr.iters > 0) own_iters = kr.iters;
                if (base_krylov == 0 && whole && kr.converged && kr.iters > 0) base_krylov = kr.iters;
                if (!lin_sys && !dyn && !on_gpu && precond.solved(kr.iters, kr.rel_res / rel_from)) {
                    base_krylov = 0;
                    if (precond.trace) {
                        size_t b = 0;
                        for (const auto *vs : {&kr_ws.V, &kr_ws.Z})
                            for (const auto &v : *vs) b += v.bytes();
                        std::fprintf(stderr, "  [C] memory of the FGMRES basis freed: %.1f MB\n", 1e-6 * (double)b);
                    }
                    drop_fgmres_basis(); // as long as the solves so far: the next ones need less
                }

                if (!kr.converged && kr.rel_res > 0.5 && rhs_norm > 0.0) {
                    if (opt.verbose)
                        std::fprintf(stderr, "  step %d inc %d it %d: Krylov failed (iters=%d, rel=%.3e)\n",
                                     s + 1, inc_done + 1, it, kr.iters, kr.rel_res);
                    if (lin_step) look_for_loose(true);
                    break;
                }

                if (from_past) nl_vfor(n, [&](std::ptrdiff_t i) { dq[i] += x_start[i]; });
                if (proj && proj->valid) proj->project(dq);
                if (use_past && !fell_back) past.add(problem, dq, [&](std::ptrdiff_t i) { return r[(size_t)i] - kr_ws.r[(size_t)i]; });
                // Combine free increment dq_f with lifted Dirichlet increment du_bc (zero on free DOFs without *EQUATION)
                nl_vfor(n, [&](std::ptrdiff_t i) {
                    const double g = (bc_gap > 1e-12) ? du_bc[i] : 0.0;
                    dq[i] = sfix[i] ? g : dq[i] + g;
                });
                // What the symmetric part of the pressure's stiffness leaves out comes back as residual. Where that is more
                // than a small part of what the step removes, the rest of the run takes the whole.
                if (const double skew = problem.load_skew(dq); skew > 0.0) {
                    if (precond.trace) std::fprintf(stderr, "  [T] unsymmetric part of the pressure's stiffness: %.1e of the residual\n", skew / std::max(res_norm, 1e-300));
                    if (skew > 0.05 * res_norm) {
                        allow_sym = false;
                        problem.symmetric_loads(false);
                    }
                }
                problem.complete_increment(q, dq);
                problem.turn_increment(q, sfix, dq);
                // A part has come off its partner and flies away. Back towards the last point where they touched, half the way
                // each time, until they do again; where they never did in this increment it is cut.
                if (m.has_contact && !lin_sys && !dyn && flies(dq, nullptr)) {
                    bool back = false;
                    for (int k = 0; k < 10 && !back && !q_touch.empty(); k++) {
                        nl_vfor(n, [&](std::ptrdiff_t i) { q[i] = 0.5 * (q[i] + q_touch[i]); });
                        const bool ok = eval_residual(q, lambda, f_int, f_ext);
                        if (!ok) continue;
                        problem.contact_touching(touch_now);
                        back = true;
                        for (size_t i = 0; i < touch_now.size() && i < touch_had.size(); i++) back = back && (touch_had[i] == 0 || touch_now[i] > 0);
                    }
                    if (opt.verbose || precond.trace)
                        std::fprintf(stderr, "  step %d inc %d it %d: a part came off and nothing holds it, %s\n", s + 1, inc_done + 1, it,
                                     back ? "back to where it touches" : "it did not touch before either");
                    if (!back) break;
                    res_norm = free_residual(f_ext, f_int, r);
                    double way = 0.0;
                    for (int i = 0; i < n; i++) { const double d = q[(size_t)i] - q_touch[(size_t)i]; way += d * d; }
                    dq_norm_last = std::sqrt(way);
                    last_alpha = 1.0;
                    bent = 0.0;
                    touch_was = touch_now;
                    Vec().swap(q_touch);
                    from_here = false;
                    continue;
                }
                if (m.has_contact && !lin_sys && it == 0) problem.contact_touching(touch_was);
                // The forces at the trial point need room of their own: they get that of the search directions
                drop_fgmres_basis();
                for (std::vector<Vec> *l : {&kr_ws.D, &kr_ws.AD})
                    for (size_t i = l == &kr_ws.D ? 1 : 0; i < l->size(); i++) Vec().swap((*l)[i]);
                if (pr) pr->set_step(dq, dp_mix);

                // Crisfield directional energy + residual line search
                // When lifting a Dirichlet jump (bc_gap > 1e-12), accept alpha = 1.0 as soon as det(F) > 0
                // so the smooth elastic harmonic displacement lands directly on u_bc(lambda).
                const double g0 = (bc_gap > 1e-12) ? 0.0 : -blas::dot(dq, pr ? r_mix : r);
                const bool energy_descent = (bc_gap <= 1e-12) && (g0 < 0.0);
                double alpha = 1.0;
                double a_lo = 0.0, g_lo = g0;
                double a_hi = 1.0, g_hi = 0.0;
                bool has_bracket = false;
                bool accepted = false;
                bool any_valid = false;
                double best_alpha = 0.0, best_score = 1e300;
                int max_ls_eff = lin_sys ? 1 : (opt.max_ls + 2);
                // A first step of a yielding part that slams into its partner: the point of least energy along the same step is
                // searched with forces alone, a few hundredths of a second each, where short steps would cost a linear solve each
                const bool may_seek = slam_guard && !contact_free && !lin_sys && !dyn && !pr && energy_descent && it == 0;
                bool seek = false, found = false;
                int seeks = 0;
                double s_lo = 0.0, s_hi = 1.0, sg_lo = g0, sg_hi = 0.0;
                auto seek_next = [&] {
                    double a = 0.5 * (s_lo + s_hi);
                    if (seeks % 2 == 0 && sg_hi > 0.0) { // secant step and bisection in turn
                        const double w = s_hi - s_lo;
                        a = std::clamp(s_lo - sg_lo * w / (sg_hi - sg_lo), s_lo + 0.02 * w, s_hi - 0.02 * w);
                    }
                    seeks++;
                    return a;
                };
                bool trial_now = false;
                double full_res = 0.0; // of a full step that waits for the secant step, 0: none does
                size_trial();
                for (int ls = 0; ls < max_ls_eff; ls++) {
                    nl_vfor(n, [&](std::ptrdiff_t i) { q_try[i] = q[i] + alpha * dq[i]; });
                    gpu_here(false);
                    const bool ok = eval_residual(q_try, lambda, f_int_try, f_ext_try);
                    if (ok) {
                        any_valid = true;
                        const double rtry_n = free_residual(f_ext_try, f_int_try, r_try);
                        const double mtry = pr ? mixed(alpha, r_try, r_mix_try) : rtry_n;
                        if (std::isfinite(mtry)) {
                            const double ga = -blas::dot(dq, pr ? r_mix_try : r_try);
                            const double score = energy_descent ? std::fabs(ga) : mtry;
                            if (may_seek && ls == 0 && ga > std::fabs(g0) && mtry > 2.0 * std::max(merit, f_ref)) {
                                seek = true;
                                wild = true;
                                max_ls_eff = 40;
                                sg_hi = ga;
                                alpha = seek_next();
                                continue;
                            }
                            if (seek) {
                                if (ga > 0.0) { s_hi = alpha; sg_hi = ga; } else { s_lo = alpha; sg_lo = ga; }
                                found = std::fabs(ga) <= 0.1 * std::fabs(g0) || seeks >= 30 || s_hi - s_lo <= 1e-3 * s_hi;
                                if (!found) { alpha = seek_next(); continue; }
                            }
                            if (score < best_score) {
                                best_score = score;
                                best_alpha = alpha;
                            }
                            const bool res_good = (mtry <= (1.0 - 1e-4 * alpha) * merit) ||
                                                  (rtry_n <= opt.tol_f * f_ref);
                            const bool energy_good = energy_descent &&
                                                     ((std::fabs(ga) <= 0.8 * std::fabs(g0)) ||
                                                      (alpha == 1.0 && ga < 0.0 && ga > g0));
                            // The first step of an increment is taken in full, unless contact pushes back harder than the step
                            // started with and the forces are further off than before: a dozen short steps would follow
                            if (slam_guard && it == 0 && alpha == 1.0)
                                wild = energy_descent && ga > std::fabs(g0) && mtry > 2.0 * std::max(merit, f_ref);
                            const bool full_first = ((full_it0 && it == 0 && alpha == 1.0) || (mip_full && it < 10)) && (mtry <= full_it0_fac * std::max(merit, f_ref)) && !wild;
                            // Contact points that open and close in turn: the full step runs past the least energy and leaves
                            // most of the residual, though the linear solve brought its own far down. It waits for the secant
                            // step below, which ends that where full steps repeat it with a Krylov solve each, and is taken
                            // after all where the secant step leaves more.
                            if (frictionless && ls == 0 && it >= 2 && energy_descent && (res_good || energy_good) &&
                                kr.converged && kr.rel_res <= 0.25 && rtry_n > 0.5 * res_norm && rtry_n > opt.tol_f * f_ref &&
                                ga > 0.25 * std::fabs(g0)) {
                                full_res = rtry_n;
                                alpha = g0 / (g0 - ga);
                                continue;
                            }
                            if (full_res > 0.0 && ls == 1 && !(rtry_n < full_res)) { alpha = 1.0; continue; }
                            // Points that hold are springs once they touch: a full step runs into the partner and the next one
                            // comes back to the balance, where short steps would creep up to it and find no partner on the way.
                            // Contact points that close along the step push back so hard that the line search cuts it to a
                            // tenth, and the next step, nearly the same one, again: many solves for one step. After such a
                            // short step the full one is taken on trial. It stays if the step after it gets below the
                            // residual the trial began with, and goes on while each step leaves a tenth of the one before;
                            // if not, Newton goes back. Not right after a refused first step: that is the same one.
                            const bool trial = !holding && trials_left > 0 && trial_res == 0.0 && ls == 0 && it >= 1 && !(it == 1 && wild) && last_alpha <= 0.2 &&
                                               bc_gap <= 1e-12 && energy_descent && !res_good && !energy_good && kr.converged &&
                                               rtry_n <= 1e4 * res_norm;
                            if (trial) {
                                trials_left--;
                                q_trial = q;
                                trial_res = res_norm;
                                trial_last = rtry_n;
                                trial_now = true;
                                if (precond.trace) std::fprintf(stderr, "    [LS] inc=%d it=%d full step on trial (rtry=%.2e)\n", inc_done + 1, it, rtry_n / f_ref);
                            }
                            if (lin_sys || found || holding || (bc_gap > 1e-12) || full_first || res_good || energy_good || full_res > 0.0 || trial) {
                                if (precond.trace && alpha < 1.0)
                                    std::fprintf(stderr, "    [LS] inc=%d it=%d accepted alpha=%.3f (ls=%d, rtry=%.2e)\n",
                                                 inc_done + 1, it, alpha, ls, rtry_n / f_ref);
                                q.swap(q_try);
                                f_int.swap(f_int_try);
                                f_ext.swap(f_ext_try);
                                r.swap(r_try);
                                if (m.has_contact && !lin_sys && !dyn) {
                                    problem.contact_touching(touch_now);
                                    bool off = false, on = true;
                                    for (size_t i = 0; i < touch_now.size() && i < touch_was.size(); i++) off = off || (touch_was[i] > 0 && touch_now[i] == 0);
                                    if (q_touch.empty()) {
                                        if (off) { q_touch = q_try; touch_had = touch_was; } // q_try has the point before this step
                                    } else {
                                        for (size_t i = 0; i < touch_now.size() && i < touch_had.size(); i++) on = on && (touch_had[i] == 0 || touch_now[i] > 0);
                                        if (on) Vec().swap(q_touch);
                                    }
                                    touch_was = touch_now;
                                }
                                if (use_past && alpha == 1.0) {
                                    bend = std::fabs(rtry_n / std::max(res_norm, 1e-300) - kr.rel_res * start_gain);
                                } else if (dyn && !lin_sys) {
                                    bend = 1.0;
                                }
                                const double lin_left = kr.rel_res * rhs_norm;
                                bent = alpha == 1.0 && kr.converged && !trial_now ? std::sqrt(std::max(0.0, rtry_n * rtry_n - lin_left * lin_left)) / std::max(res_norm, 1e-300) : 0.0;
                                res_norm = rtry_n;
                                dyn_ok = ko.energy0 > 0.0 && alpha == 1.0 && kr.converged && bend <= 1e-2 && rtry_n <= 1e-3 * f_ref;
                                lin_solves++;
                                if (lin_cg) {
                                    lin_energy += kr.energy;
                                    lin_ok = kr.converged && rtry_n <= std::max(opt.tol_f * f_ref, 2.0 * kr.final_res);
                                    // More than the solve left: the balance of the rigid motions, and the rounding of the operator.
                                    // One V-cycle gives the energy of that, which counts as much as the error the solve may leave.
                                    if (!lin_ok && kr.converged && !(proj && proj->valid) && lin_energy > 0.0) {
                                        precond.apply(r, q_try);
                                        const double e2 = blas::dot(r, q_try);
                                        if (precond.trace) std::fprintf(stderr, "  [E] residual %.2e (solve %.2e), energy part %.2e, limit %.2e\n", rtry_n / f_ref, kr.final_res / f_ref, std::sqrt(std::fabs(e2) / lin_energy), lin_etol);
                                        lin_ok = e2 >= 0.0 && e2 <= lin_etol * lin_etol * lin_energy;
                                    }
                                }
                                dq_norm_last = alpha * blas::norm(dq);
                                last_alpha = alpha;
                                if (pr) pr->take(alpha);
                                accepted = true;
                                break;
                            }
                            if (energy_descent && ga > 0.0) {
                                a_hi = alpha; g_hi = ga; has_bracket = true;
                                const double sec = a_lo - g_lo * (a_hi - a_lo) / (g_hi - g_lo);
                                alpha = std::clamp(sec, a_lo + 0.1 * (a_hi - a_lo), a_lo + 0.9 * (a_hi - a_lo));
                                continue;
                            } else if (energy_descent && has_bracket && ga < 0.0) {
                                a_lo = alpha; g_lo = ga;
                                const double sec = a_lo - g_lo * (a_hi - a_lo) / (g_hi - g_lo);
                                alpha = std::clamp(sec, a_lo + 0.1 * (a_hi - a_lo), a_lo + 0.9 * (a_hi - a_lo));
                                continue;
                            }
                        }
                    }
                    if (seek) { s_hi = alpha; sg_hi = 0.0; alpha = seek_next(); continue; } // no forces: too far
                    if (may_seek && ls == 0 && !ok) { seek = true; wild = true; max_ls_eff = 40; alpha = seek_next(); continue; }
                    if (full_res > 0.0) { alpha = 1.0; continue; } // the secant step has no forces: the full one had
                    if (ls + 1 >= opt.max_ls && any_valid) break;
                    alpha *= 0.5;
                }

                // The step after the trial decides
                if (trial_res > 0.0 && !trial_now && accepted && res_norm >= trial_res && res_norm <= 0.1 * trial_last) {
                    if (precond.trace) std::fprintf(stderr, "    [LS] inc=%d it=%d trial goes on (%.2e, from %.2e)\n", inc_done + 1, it, res_norm / f_ref, trial_res / f_ref);
                    trial_last = res_norm;
                } else if (trial_res > 0.0 && !trial_now) {
                    const bool better = accepted && res_norm < trial_res;
                    if (precond.trace) std::fprintf(stderr, "    [LS] inc=%d it=%d trial %s (%.2e, from %.2e)\n", inc_done + 1, it, better ? "stays" : "taken back", res_norm / f_ref, trial_res / f_ref);
                    trial_res = 0.0;
                    if (!better) {
                        trials_left = 0;
                        q.swap(q_trial);
                        accepted = eval_residual(q, lambda, f_int, f_ext);
                        if (!accepted) { inc_inverted = true; break; }
                        res_norm = free_residual(f_ext, f_int, r);
                        bent = 0.0;
                        last_alpha = 1.0;
                    }
                    Vec().swap(q_trial);
                }
                if (!accepted) {
                    if (any_valid && best_alpha > 0.0 && (energy_descent ? (best_score <= 2.0 * std::fabs(g0)) : (best_score <= 2.5 * merit)) && it < 4) {
                        nl_vfor(n, [&](std::ptrdiff_t i) { q[i] += best_alpha * dq[i]; });
                        if (pr) pr->take(best_alpha);
                        const bool ok = eval_residual(q, lambda, f_int, f_ext);
                        if (!ok) { inc_inverted = true; break; }
                        res_norm = free_residual(f_ext, f_int, r);
                        dq_norm_last = best_alpha * blas::norm(dq);
                        last_alpha = best_alpha;
                    } else if (any_valid && problem.hold_contact_pairing(q)) {
                        // Contact points that change faces back and forth: go on with the faces they have at q
                        const bool ok = eval_residual(q, lambda, f_int, f_ext);
                        if (!ok) { inc_inverted = true; break; }
                        res_norm = free_residual(f_ext, f_int, r);
                    } else {
                        inc_inverted = !any_valid;
                        if (opt.verbose)
                            std::fprintf(stderr, "  step %d inc %d it %d: line search failed (any_valid=%d, best_score=%.3e)\n",
                                         s + 1, inc_done + 1, it, (int)any_valid, best_score);
                        break;
                    }
                }
                // Close to the end only points that change partners shorten a step: from here on they keep the ones they have
                else if (m.has_contact && !lin_sys && last_alpha < 1.0 && bc_gap <= 1e-12 &&
                         res_norm <= std::max(inc_tol_f, std::min(100.0 * inc_tol_f, 1e-3)) * f_ref)
                    problem.hold_contact_pairing(q);
            } // Newton loop

            if (inc_converged && m.has_contact && !lin_sys) {
                ContactPassed passed;
                const auto t_ct = std::chrono::steady_clock::now();
                passed = problem.contact_passed(q);
                if (precond.trace)
                    std::fprintf(stderr, "  [CT] step %d inc %d (t=%.4g): %d points touch, force %.4g, %d went through (%.3g deep), %.2f ms\n", s + 1,
                                 inc_done + 1, t_trial, passed.touching, passed.force, passed.points, passed.depth,
                                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ct).count());
                if (passed.points > 0) {
                    if (opt.verbose)
                        std::fprintf(stderr, "  step %d inc %d (t=%.4g): %d points went through their contact partner, up to %.3g behind it\n",
                                     s + 1, inc_done + 1, t_trial, passed.points, passed.depth);
                    if (hold_passed) { inc_converged = false; went = passed; }
                }
                pressed.swap(passed.pressed);
            }

            // No balance from the start of the path: the same increment once more from the normal one, with all as it was
            if (!inc_converged && reject_to <= 0.0 && (pred_kind == 'C' || pred_kind == 'R')) {
                if (opt.verbose) std::fprintf(stderr, "  step %d inc %d: no balance from the start of the %s, again from the normal one\n", s + 1, inc_done + 1, pred_kind == 'C' ? "path" : "increment thrown away");
                problem.rollback_state();
                problem.load_pairing(pairing_begin);
                q = q_committed;
                went = was.went; loose_why = was.loose_why; unsettled = was.unsettled; lin_failed = was.lin_failed; reduced_off = was.reduced_off;
                path_cut = was.path_cut; path_free = was.path_free; late_here = was.late_here; turned = was.turned; looked = was.looked;
                reduced_cuts = was.reduced_cuts; late_share = was.late_share; turn_was = was.turn_was; turn_ratio = was.turn_ratio; turn_dt = was.turn_dt; dt = was.dt;
                if (pred_kind == 'R') continue;
                out.du_rejected_div++;
                du_failed();
                du_retry = true;
                continue;
            }

            if (inc_converged && path_dep && !dyn && !lin_sys && !reduced_ok) {
                const double untimely = problem.untimely_friction();
                if (untimely > untimely_max && turned_back()) {
                    if (opt.verbose)
                        std::fprintf(stderr, "  step %d inc %d: friction of late contact %.2e of all, %s\n", s + 1, inc_done + 1, untimely,
                                     late_here ? "smaller increments needed" : "again with friction that starts where the points touch");
                    if (late_here && !may_halve)
                        fail("nonlinear step " + std::to_string(s + 1) + ": at t=" + std::to_string(t_cur) + "/" + std::to_string(t_end) +
                             " parts that had come apart touch again after the load turned back, and their friction does not follow the way they "
                             "moved. Use more and shorter load increments in this step");
                    if (late_here) path_cut = late_cut = true;
                    else late_here = again = true;
                    inc_converged = false;
                }
            }

            if (inc_converged && plastic_watch && (plastic_reject || precond.trace)) {
                const double e = problem.trial_plastic_error();
                if (precond.trace && e > 0.0) {
                    std::fprintf(stderr, "  [PE] %d.%d t %.5f dt %.5f start %c its %d end %.4g rounds", s + 1, inc_done + 1, t_trial, dt_try, pred_kind, newton_it, e);
                    for (double x : e_rounds) std::fprintf(stderr, " %.4g", x);
                    std::fprintf(stderr, "\n");
                }
                if (const double to = plastic_shorter(e, 2.0); to > 0.0) step_reject(to, "error of the plastic strain", e, plastic_most);
            }

            const bool inc_solved = again && q_again.empty() && max_it > 0; // by Newton, for its friction only it is solved again
            // A part that lands after the load turned back, and no balance: first the friction of its points is changed, then the
            // increment is cut. With friction that counts from the start of the run an answer would not have been taken anyway,
            // and a shorter increment ends where the points only just touch, the worst place to find which of them slide.
            // A line search that failed leaves the forces and the points of its last trial point: they are asked for at q.
            const bool land_again = !inc_converged && reject_to <= 0.0 && !again && !late_cut && !inc_inverted && !lin_failed && went.points == 0 && !held_first && path_dep &&
                                    !dyn && !lin_sys && dt_try >= dt_min && (turned || (watch_turn && load_turn.before)) &&
                                    problem.eval_residual(q, lambda, f_int, f_ext) && problem.friction_lands() && turned_back();
            if (land_again) {
                if (opt.verbose)
                    std::fprintf(stderr, "  step %d inc %d: no balance where parts touch again, once more with friction that %s\n", s + 1, inc_done + 1,
                                 late_here ? "holds at first" : "starts where the points touch");
                hold_next = late_here;
                late_here = true;
            }
            double cut_to = again || land_again ? 1.0 : 0.5, turn_next = 0.0; // the length of the next try, as a share of this one; the longest next increment, 0: any
            if (inc_converged && watch_turn && load_turn.before && !set_length) {
                const double e = problem.friction_turn();
                const bool jumps = turn_was > 0.0 && e > turn_was * std::sqrt(turn_ratio);
                if (e > 1.5 * turn_most && may_halve && !jumps) {
                    cut_to = std::max(0.8 * turn_most / e, t_end / 64.0 / dt_try);
                    if (turn_was <= 0.0) turn_dt = dt_try;
                    turn_was = e;
                    turn_ratio = cut_to;
                    if (opt.verbose)
                        std::fprintf(stderr, "  step %d inc %d: the sliding turns, %.2e of the friction is off, smaller increments needed\n", s + 1, inc_done + 1, e);
                    turned = path_cut = true;
                    inc_converged = false;
                } else {
                    turn_next = jumps ? turn_dt : e > 0.0 ? std::max(0.8 * dt_try * turn_most / e, t_end / 64.0) : 0.0;
                    if (jumps) dt = std::max(dt, turn_dt);
                    turn_was = turn_dt = 0.0;
                }
            }

            if (inc_converged && watch_path) {
                problem.friction_paths(paths);
                path_off.resize(paths.size());
                for (size_t i = 0; i < paths.size(); i++) {
                    const FrictionPath &p = paths[i];
                    PathOff &o = path_off[i];
                    const double turn = p.limit > 0.0 ? p.off / p.limit : 0.0;
                    o.moved = std::max(o.moved, p.moved);
                    if (p.slides > 0.95 * p.limit && o.moved > 0.0) {
                        o.off = std::max(o.off, p.way / p.limit * t_end / dt_try / o.moved);
                        if (turn > o.turn) { o.turn = turn; o.held = std::min(1.0, p.used / p.limit); }
                    }
                }
            }

            if (inc_converged) {
                placed = false;
                if (m.has_contact && m.has_plastic) {
                    problem.friction_pairs(carried);
                    touch_mark.resize(carried.size(), 0);
                    for (size_t i = 0; i < carried.size(); i++) touch_mark[i] = std::max(touch_mark[i], carried[i]);
                }
                just_cut = false;
                if (pred_kind == 'C') du_bad = du_pause = 0;
                else if (du_wait > 0 && !du_retry) du_wait--;
                du_retry = false;
                reduced_cuts = 0;
                went = {};
                parted.resize(pressed.size(), -1.0);
                for (size_t i = 0; i < pressed.size(); i++) parted[i] = pressed[i] > 0 ? held : std::min(parted[i], t_trial);
                came_off.clear();
                const bool step_goes_on = t_trial < t_end - 1e-12 * t_end;
                in_vain = 0;
                if (watch_limit) {
                    watch_stiffness();
                    stiff_was.push_back({t_trial, stiff_now});
                    if (opt.verbose) std::fprintf(stderr, "  step %d inc %d (t=%.6g): stiffness %.3g of the stiffest\n", s + 1, inc_done + 1, t_trial, stiff_now);
                }
                if (keep_stretch) keep_stretch_of();
                else if (step_goes_on) {
                    if (inc_done >= 1 && !path_dep) dq_prev2.swap(dq_prev1); // a path-dependent law takes the last one only
                    dq_prev1.resize((size_t)n);
                    nl_vfor(n, [&](std::ptrdiff_t i) { dq_prev1[i] = (float)(q[i] - q_committed[i]); });
                }
                if (inc_done >= 1) {
                    t_hist2 = t_hist1;
                    err_hist2 = err_hist1;
                }
                t_hist1 = t_cur;
                err_hist1 = err_cur;
                // Use post-step residual-estimated rel_dq on hyperelastic blocks to unlock quadratic Lagrange
                // extrapolation; keep actual last_rel_dq on slender beams to guard against compressive overshoot.
                err_cur = m.has_hyperelastic ? last_rel_dq_est : last_rel_dq;
                dt_prev = dt_try;
                q_committed = q;
                problem.wants_plastic_error = m.has_contact || !set_length || precond.exact.have || opt.on_path;
                problem.commit_state();
                if (opt.on_path && !dyn) {
                    PathRec p;
                    p.step = s; p.inc = inc_done + 1;
                    p.t = t_trial; p.t_end = t_end; p.lambda = lambda;
                    problem.plastic_sums(p.n_yielded, p.peeq_max, p.peeq_l2);
                    p.plastic_err = problem.plastic_error();
                    p.contact = problem.contact_sums();
                    opt.on_path(p, q_committed);
                }
                if (problem.mixed_tangent()) problem.set_tangent_ref(q_committed);
                f_top = std::max(f_top, blas::norm(f_int));
                f_ref_step = std::max(f_ref_step, 1e-3 * f_top);
                t_cur = t_trial;
                inc_done++;
                if (open_share > 0.0) {
                    out.open_incs++;
                    out.open_res = std::max(out.open_res, open_share);
                    std::fprintf(stderr, "step %d inc %d: contact points at the edge of their partner never settle; %.2e of the forces stay open\n", s + 1, inc_done, open_share);
                }
                past_off = false;
                if (watch_turn) {
                    bool ends = t_cur >= t_end - 1e-12 * t_end;
                    for (double bp : step_bps) ends = ends || std::fabs(bp - t_cur) <= 1e-9 * t_end;
                    if (ends) { load_turn.end(q_committed, f_ext); turned = false; }
                }
                if (dyn) {
                    f_ref_step = std::max(f_ref_step, problem.force_ref_norm()); // forces of inertia count from now on
                    if (!dyn_start && opt.on_increment) opt.on_increment(s, t_cur, !step_goes_on, q_committed);
                }

                if (split.open) { // its parts are not lengthened; after the last one the length planned before comes back
                    if (t_cur >= split.end) {
                        split.open = false;
                        dt = split.dt;
                        bool off = false;
                        for (size_t i : split.pairs) off = off || touch_mark[i] < 2;
                        if (off) out.touch_false++;
                        if (off && (opt.verbose || precond.trace)) std::fprintf(stderr, "  step %d inc %d (t=%.4g): false alarm, the pair that carried in Newton's steps does not carry here\n", s + 1, inc_done, t_cur);
                    } else dt = std::min(0.25 * (split.end - split.t0), dt * 1.5);
                } else if (!lin_step && !sd.direct && !hit_bp) {
                    // Only iterations that were taken count, not a guess of those that a looser stop or a better start saved. Those
                    // that glue takes to close do not: it takes them at any length, and shorter increments would only be more of them
                    const int its = newton_it - glue_it;
                    dt_full = std::max(dt_full, dt);
                    // The few iterations after a start from path_du tell of the start, not of the path: with friction or
                    // plastic strain longer increments would follow it worse. Only a length that a cutback left comes back
                    const bool by_path = (pred_kind == 'C' || pred_kind == 'R') && path_dep;
                    if (by_error) dt = std::min(dt_max, dt * (m.has_contact || cutbacks > 0 ? 1.5 : 5.0));
                    else if (!by_path && its <= (mip_full ? 6 : 4)) dt = std::min(dt_max, dt * 1.5);
                    // Contact takes its ten iterations at any length: shorter increments would only be more of them. A length
                    // that a cutback left comes back
                    else if (contact_free) { if (dt < dt_full && newton_it < 10) dt = std::min(dt_full, dt * 1.5); }
                    else if (its >= 10) dt = std::max(dt_min, dt * 0.75);
                    else if (by_path && dt < dt_full) dt = std::min(dt_full, dt * 1.5);
                    // What a cutback left would last to the end of the number of increments, not of the step: try longer ones
                    const double enough = (t_end - t_cur) / std::max(1, max_inc - inc_done);
                    if (dt < enough && its < 10) dt = std::max(dt, std::min({dt_max, enough, dt_try * 1.5}));
                }
                // Newton closes long increments too, and the plastic strain would pay for them. This holds however the linear
                // systems are solved. The error of an increment goes with the square of its length; only the next one is cut.
                // A length that the deck sets stays, and the step has to end within its number of increments: half of those
                // left are kept for cutbacks
                if (by_error) {
                    const double e = problem.yield_error();
                    const double least = std::max(dt_min, 2.0 * (t_end - t_cur) / std::max(1, max_inc - inc_done));
                    if (precond.exact.trace) std::fprintf(stderr, "  [P] %d t %.5f dt %.5f its %d e %.4g\n", inc_done, t_cur, dt_try, newton_it, e);
                    if (e > 0.0) dt = std::min(dt, std::max({least, 0.25 * dt_try, dt_try * std::sqrt(err_goal / e)}));
                    precond.exact.set_increments = inc_done + (t_end - t_cur) / dt;
                } else if (const double e = problem.plastic_error(); e > 0.0 && !lin_step && !set_length) {
                    if (precond.exact.trace) std::fprintf(stderr, "  [P] %d t %.5f dt %.5f its %d e %.4g\n", inc_done, t_cur, dt_try, newton_it, e);
                    const double least = std::max(dt_min, 2.0 * (t_end - t_cur) / std::max(1, max_inc - inc_done));
                    dt = std::min(dt, std::max(least, dt_try * std::sqrt(plastic_limit / e)));
                }
                if (turn_next > 0.0) dt = std::min(dt, std::max(turn_next, 2.0 * (t_end - t_cur) / std::max(1, max_inc - inc_done)));
            } else if (past_used && reject_to <= 0.0) {
                problem.rollback_state();
                q = q_committed;
                past_off = true;
                past.clear();
                bend = 1.0;
                if (opt.verbose) std::fprintf(stderr, "  step %d inc %d: again, with solves that start from nothing\n", s + 1, inc_done + 1);
            } else {
                if (m.has_contact && !lin_sys && !inc_inverted && reject_to <= 0.0) {
                    const ContactPassed now = problem.contact_passed(q);
                    came_off.resize(now.pressed.size(), 1);
                    for (size_t i = 0; i < came_off.size(); i++) came_off[i] = came_off[i] && now.pressed[i] == 0;
                    if (opt.verbose && now.touching == 0) std::fprintf(stderr, "  step %d inc %d: nothing touches at the end of this try\n", s + 1, inc_done + 1);
                }
                if (again && inc_solved && reject_to <= 0.0) q_again = q;
                if (!again) Vec().swap(q_again);
                problem.rollback_state();
                q = q_committed;
                // Linear equations are the same at half the load
                if (lin_failed)
                    fail("nonlinear step " + std::to_string(s + 1) + ": " + (loose_why.empty() ? "its linear equations did not converge" : loose_why));
                just_cut = true;
                if (place_only) { // the same increment again
                    du_retry = false;
                    continue;
                }
                if (reject_to > 0.0) {
                    (touched ? out.touch_splits : out.rejects)++;
                    du_retry = false;
                    dt = reject_to;
                    continue;
                }
                cutbacks++;
                problem.on_increment_cutback();
                du_cut(du_retry || pred_kind == 'C');
                du_retry = false;
                dt = (dyn_start ? dt : dt_try) * (inc_inverted ? 0.25 : cut_to);
                // Friction of late contact: half the increment is nearly always cut again, and what it took is lost. The first
                // cut of a step goes to an eighth, as far as the smallest increment and their number allow (as may_halve).
                if (late_cut) {
                    dt = late_share * dt_try;
                    while (dt < 0.5 * dt_try && (dt < std::max(dt_min, t_end / 64.0) || inc_done + std::ceil((t_end - t_cur) / dt - 1e-9) > max_inc)) dt *= 2.0;
                    late_share = 0.5;
                }
                if (opt.verbose)
                    std::fprintf(stderr, "  step %d inc %d: cutback #%d (inverted=%d) -> dt=%.4g\n",
                                 s + 1, inc_done + 1, cutbacks, (int)inc_inverted, dt);
                // Halving did not help either, and the limit load lies between the last balance and this try: still shorter
                // increments only find it more closely
                in_vain++;
                const bool falls = near_limit(), at_limit = falls && in_vain >= 2 && t_trial - t_cur <= 0.002 * t_cur, over = dt < dt_min || at_limit;
                if (dt < dt_min && !falls && path_cut && !path_free) {
                    path_free = true;
                    dt = std::min(dt_max, t_end - t_cur);
                    if (opt.verbose)
                        std::fprintf(stderr, "  step %d inc %d: the rest of the step without increments cut for the friction\n", s + 1, inc_done + 1);
                } else if (over && went.points > 0)
                    fail("nonlinear step " + std::to_string(s + 1) + ": at t=" + std::to_string(t_cur) + "/" + std::to_string(t_end) + " " +
                         std::to_string(went.points) + " points of contact pair " + std::to_string(went.pair + 1) +
                         " go through the surface they press against, however small the increment. The parts slip past each other or "
                         "one gives way there: load less far, or refine the contact surfaces");
                else if (dt < dt_min && !falls && unsettled)
                    fail("nonlinear step " + std::to_string(s + 1) + ": at t=" + std::to_string(t_cur) + "/" + std::to_string(t_end) +
                         " points of the contact surfaces come and go without end, however small the increment, and the forces do not "
                         "balance with either. Refine the contact surfaces, or let the pressed surface reach past the edge of the other");
                else if (over) {
                    // A contact that carried load up to here and is open at the end of every try, however small: no balance without it
                    int lost = -1;
                    bool none = !came_off.empty();
                    parted.resize(came_off.size(), -1.0);
                    for (size_t i = 0; i < came_off.size(); i++) none = none && came_off[i];
                    for (size_t i = 0; i < came_off.size(); i++) // with every pair open it is the one that parted last
                        if (came_off[i] && (parted[i] == held || (none && parted[i] >= 0.0)) && (lost < 0 || parted[i] > parted[(size_t)lost])) lost = (int)i;
                    char at[32];
                    std::snprintf(at, sizeof at, "%.3g %% of the load", 100.0 * (lost < 0 ? t_cur : std::min(parted[(size_t)lost], t_cur)) / t_end);
                    if (lost >= 0)
                        fail("nonlinear step " + std::to_string(s + 1) + ": the parts of contact pair " + std::to_string(lost + 1) + " lost contact at " + at +
                             ", and nothing else holds them against it. Load less far, or support the part that comes off" + (loose_why.empty() ? "" : ". " + loose_why));
                    if (none && loose_why.empty())
                        fail("nonlinear step " + std::to_string(s + 1) + ": no contact pair touches at " + at +
                             ", and nothing else holds the parts against it. Support the part that is loose, or let the parts touch at the start");
                    if (falls) {
                        char mark[160];
                        std::snprintf(mark, sizeof mark, " at t=%.6g/%.6g: balanced at %.5g %% of the load, not at %.5g %%, and the stiffness is down to %.2g %%. ",
                                      t_cur, t_end, 100.0 * t_cur / t_end, 100.0 * t_trial / t_end, 100.0 * stiff_now);
                        fail("nonlinear step " + std::to_string(s + 1) + ": no balance above the limit load" + mark +
                             (!m.has_contact ? "Whole sections yield there" : m.has_plastic ? "Whole sections yield there, or the parts slide past each other" : "The parts slide past each other there") +
                             ", and more load only moves them on. Load less far, or make stronger what gives way");
                    }
                    fail("nonlinear step " + std::to_string(s + 1) + ": did not converge (dt=" + std::to_string(dt) +
                         " < dt_min=" + std::to_string(dt_min) + ", cutbacks=" + std::to_string(cutbacks) +
                         ", last_rel_res=" + std::to_string(last_rel_res) + ")" + (loose_why.empty() ? "" : ". " + loose_why));
                }
            }
        } // increment loop

        if (opt.verbose && late_its > 0) std::fprintf(stderr, "  step %d: %d Newton steps after contact partners were renewed late\n", s + 1, late_its);
        problem.enable_mixed_tangent(false);
        problem.set_step_end_q(s, q_committed);
        problem.end_step(s);
        drop_solver_vectors();
        make_room(s);
        const bool last = s + 1 == n_steps;
        // Before the last step: a static step without contact starts from q_committed alone, as the results do, so the
        // vectors of Newton's method lend their room to the results.
        const bool lend = !last && !dyn && !m.has_contact && opt.on_step_end;
        if (last || lend)
            for (Vec *v : {&q, &dq, &r, &f_int, &f_ext, &du_bc, &rhs}) Vec().swap(*v);
        if (opt.on_step_end) opt.on_step_end(s, q_committed);
        if (lend) {
            for (Vec *v : {&dq, &f_int, &f_ext, &r}) {
                if (pr_all) v->reserve((size_t)n + (size_t)pr_all->count());
                v->assign((size_t)n, 0.0);
            }
            du_bc.assign((size_t)n, 0.0);
            q = q_committed;
        }
        if (opt.keep_q) out.q.push_back(q_committed);
        out.rel_res.push_back(last_rel_res);
        const PathOff *worst = nullptr;
        for (const PathOff &o : path_off) if (!worst || o.off > worst->off) worst = &o;
        if (worst && worst->off > off_most) {
            out.friction_notes.push_back({s + 1, worst->turn, worst->held});
            if (opt.verbose)
                std::fprintf(stderr, "step %d: the friction is close to its limit and the way of the sliding matters; more load increments are needed\n", s + 1);
        }
        out.incs_per_step.push_back(inc_done);
        out.cutbacks_per_step.push_back(cutbacks);
        out.newton_per_step.push_back(step_newton);
        out.krylov_per_step.push_back(step_krylov);
        out.total_incs += inc_done;
        out.total_cutbacks += cutbacks;
        out.total_newton += step_newton;
        out.total_krylov += step_krylov;
    }

    if ((ext_precond || owned_precond) && precond.trace && precond.n_apply > 0) {
        const double inv = 1e3 / precond.n_apply;
        std::fprintf(stderr, "  [PMG] n=%d total=%.1fms (pre1=%.2f rest=%.2f amg=%.2f post1=%.2f ms/apply) info=%s\n",
                     precond.n_apply, (precond.t_pre1 + precond.t_rest + precond.t_amg + precond.t_post1) * 1e3,
                     precond.t_pre1 * inv, precond.t_rest * inv, precond.t_amg * inv, precond.t_post1 * inv,
                     out.precond_info.c_str());
        std::fprintf(stderr, "  [KRY] M=%.1fms A=%.1fms orth=%.1fms (sum=%.1fms vs t_kry=%.1fms)\n",
                     kr_ws.t_M * 1e3, kr_ws.t_A * 1e3, kr_ws.t_orth * 1e3,
                     (kr_ws.t_M + kr_ws.t_A + kr_ws.t_orth) * 1e3, out.t_krylov * 1e3);
    }
    if ((ext_precond || owned_precond) && precond.trace)
        std::fprintf(stderr, "  [PRE] total=%.1fms (bco=%.1f asm=%.1f amg_b=%.1f amg_r=%.1f upf=%.1f lmax=%.1f)\n",
                     out.t_precond * 1e3, precond.t_bco * 1e3, precond.t_asm * 1e3,
                     precond.t_amg_b * 1e3, precond.t_amg_r * 1e3, precond.t_upf * 1e3, precond.t_lmax * 1e3);
    if (out_q_committed) *out_q_committed = q_committed;
    out.t_total = now_sec() - t_all0;
    return out;
}

NlSolveOut solve_nonlinear(NonlinearProblem &problem, const NlSolveOpts &opt)
{
    return solve_nonlinear_steps(problem, opt, -1, nullptr, nullptr);
}

struct NlBuckleContext::Impl {
    const LinOp *K = nullptr;
    std::unique_ptr<NlPmg> precond;
    std::unique_ptr<NlProj> proj;
    std::unique_ptr<VolumeTangent> stiff; // nearly incompressible rubber: K with the stiffness of the volume, and its inverse
    std::unique_ptr<VolumeInverse> inverse;
    std::unique_ptr<Csr> kc_csr;
    std::vector<char> fixed;
    std::string eq_label = "plain";
    const NonlinearProblem *problem = nullptr; // and the displacements of K, for use_factor()
    Vec q;
    KrylovWorkspace run;
};

NlBuckleContext::NlBuckleContext() : impl(std::make_unique<Impl>()) {}
NlBuckleContext::~NlBuckleContext() = default;
NlBuckleContext::NlBuckleContext(NlBuckleContext &&) noexcept = default;
NlBuckleContext &NlBuckleContext::operator=(NlBuckleContext &&) noexcept = default;

const LinOp &NlBuckleContext::K() const { return *impl->K; }
const LinOp &NlBuckleContext::M() const { return impl->inverse ? (const LinOp &)*impl->inverse : *impl->precond; }
const std::vector<char> &NlBuckleContext::fixed() const { return impl->fixed; }
bool NlBuckleContext::has_equations() const { return impl->proj && impl->proj->valid; }
const Coarse &NlBuckleContext::coarse() const { return impl->precond->co; }
const OrderedAmg *NlBuckleContext::coarse_amg() const { return impl->precond->amg.get(); }
const Csr *NlBuckleContext::coarse_K() const { return impl->kc_csr.get(); }
std::string NlBuckleContext::equations_label() const { return impl->eq_label; }
bool NlBuckleContext::use_factor(double instead_of) const
{
    NlPmg &p = *impl->precond;
    p.direct->end_solve(false);
    if (impl->inverse || !(instead_of > 0.0)) return false;
    p.direct->room = nullptr; // the coarse stiffness still gives the first modes
    auto begin = [&] {
        p.direct->begin_solve(*impl->problem, impl->fixed, impl->q, true, false, has_equations() ? &impl->proj->C : nullptr, false, false, impl->run);
    };
    begin();
    const bool worth = p.direct->worth(instead_of);
    p.direct->end_solve(false);
    if (!worth || !p.direct->rescue()) return false;
    begin();
    return p.direct->in_use();
}

NlBucklePreloadOut solve_buckle_preload_general(NonlinearProblem &problem, int buckle_step, double tol, int max_krylov, bool verbose,
                                                const std::function<void(int, const Vec &)> &on_step,
                                                const std::function<bool(const NlBuckleContext &)> &amend)
{
    NlBucklePreloadOut out;
    const Model &m = problem.model();
    const int n = problem.nq();
    const auto &bsd = m.step_data[(size_t)buckle_step];
    out.is_perturbation = bsd.perturbation;

    double t0 = now_sec();
    out.ctx.impl->precond = std::make_unique<NlPmg>(m);
    if (const auto &lock = bsd.lock; !m.C.empty() || !lock.empty()) {
        out.ctx.impl->proj = std::make_unique<NlProj>(m, lock);
        out.ctx.impl->eq_label = "projected";
    }
    NlPmg &precond = *out.ctx.impl->precond;
    NlProj *proj = out.ctx.impl->proj.get();
    out.t_setup += now_sec() - t0;

    Vec q_committed((size_t)n, 0.0);
    if (buckle_step > 0) {
        NlSolveOpts nlo;
        nlo.tol_f = std::min(tol, 1e-6);
        nlo.tol_u = std::max(10.0 * nlo.tol_f, 1e-6);
        nlo.max_krylov = max_krylov;
        nlo.verbose = verbose;
        nlo.on_step_end = on_step;
        nlo.keep_q = false;
        NlSolveOut prev = solve_nonlinear_steps(problem, nlo, buckle_step, &precond, &q_committed);
        out.t_setup += prev.t_precond;
        out.t_preload += prev.t_residual + prev.t_tangent + prev.t_krylov;
        out.preload_iters += prev.total_krylov;
        if (out.is_perturbation) out.q_base = q_committed;
    }

    // Begin the *BUCKLE step, assemble linear tangent K and refresh/build NlPmg
    t0 = now_sec();
    problem.begin_step(buckle_step);
    // The pressures as unknowns inside M (VolumeInverse), at those of the preload
    PressureUnknowns *const pr = buckle_step == 0 || out.is_perturbation ? problem.pressures() : nullptr;
    if (PressureUnknowns *p = problem.pressures()) p->hold(pr != nullptr);
    if (pr) pr->start();
    const auto &sfix = problem.step_fixed();
    out.ctx.impl->fixed = sfix;
    bool fix_changed = false;
    precond.sync_fixed(sfix, fix_changed);
    if (proj) proj->set_fixed(sfix);

    Vec q_ref = out.is_perturbation ? q_committed : Vec((size_t)n, 0.0);
    const LinOp &KT = problem.update_tangent(q_ref, 1.0);
    out.ctx.impl->K = &KT;
    out.ctx.impl->problem = &problem;
    out.ctx.impl->q = q_ref;
    if (pr) {
        out.ctx.impl->stiff = std::make_unique<VolumeTangent>(KT, *pr);
        out.ctx.impl->inverse = std::make_unique<VolumeInverse>(KT, precond, *pr, proj && proj->valid ? proj : nullptr);
        out.ctx.impl->K = out.ctx.impl->stiff.get();
    }
    const bool amended = amend && amend(out.ctx);
    if (amended) problem.update_tangent(q_ref, 1.0);

    const bool pat_changed = amended || problem.coarse_pattern_changed();
    const double drift = precond.diag_drift(problem.fine_diag());
    if (!precond.built || fix_changed || pat_changed || drift >= 0.05) {
        precond.build_or_refresh_coarse(problem, fix_changed || pat_changed);
    }
    precond.update_fine(problem, KT, problem.fine_diag(), problem.mean_diag(), true);
    if (precond.amg && !precond.amg->is_bsr()) {
        out.ctx.impl->kc_csr = std::make_unique<Csr>(problem.assemble_coarse_tangent(precond.co, true));
    }
    out.t_setup += now_sec() - t0;

    if (bsd.is_frequency) return out;

    // Linear preload solve for *BUCKLE step
    t0 = now_sec();
    Vec f_ext((size_t)n, 0.0), f_int((size_t)n, 0.0), du_bc((size_t)n, 0.0), k_du_bc((size_t)n, 0.0), rhs((size_t)n, 0.0);
    double bc_gap = 0.0;
    if (out.is_perturbation) {
        problem.eval_perturbation_rhs(f_ext, du_bc);
        for (int i = 0; i < n; i++) if (sfix[i]) bc_gap = std::max(bc_gap, std::fabs(du_bc[i]));
    } else {
        problem.eval_residual(q_ref, 1.0, f_int, f_ext);
        bc_gap = problem.dirichlet_gap(1.0, q_ref, du_bc);
    }
    if (proj) bc_gap = std::max(bc_gap, proj->lift(out.is_perturbation ? Vec((size_t)n, 0.0) : q_ref, du_bc));
    if (bc_gap > 1e-12) {
        problem.apply_tangent_unmasked(du_bc, k_du_bc);
        if (pr) out.ctx.impl->stiff->add(du_bc, k_du_bc);
        nl_vfor(n, [&](std::ptrdiff_t i) { rhs[i] = sfix[i] ? 0.0 : (f_ext[i] - f_int[i] - k_du_bc[i]); });
    } else {
        nl_vfor(n, [&](std::ptrdiff_t i) { rhs[i] = sfix[i] ? 0.0 : (f_ext[i] - f_int[i]); });
    }
    if (proj && proj->valid) proj->project(rhs);

    std::unique_ptr<NlProjOp> pKT, pM;
    const LinOp *Aop = &out.ctx.K(), *Mop = &out.ctx.M();
    if (proj && proj->valid) {
        pKT = std::make_unique<NlProjOp>(*Aop, *proj);
        pM = std::make_unique<NlProjOp>(*Mop, *proj);
        Aop = pKT.get();
        Mop = pM.get();
    }

    KrylovOpts ko;
    ko.tol = std::min(tol, 1e-7);
    ko.etol = 0.0;
    ko.maxiter = max_krylov;
    ko.restart = 40;
    ko.use_initial_guess = false;
    ko.verbose = false;
    Vec dq((size_t)n, 0.0);
    KrylovResult kr;
    if (problem.tangent_is_symmetric()) {
        kr = fcg(*Aop, Mop, rhs, dq, ko, 1);
        if (kr.breakdown && !kr.converged) {
            ko.use_initial_guess = (kr.iters > 1);
            KrylovResult kr2 = fgmres(*Aop, Mop, rhs, dq, ko);
            kr2.iters += kr.iters;
            kr = kr2;
        }
    } else {
        kr = fgmres(*Aop, Mop, rhs, dq, ko);
    }
    if (!kr.converged)
        fail("general buckle preload Krylov did not converge: " + std::to_string(kr.iters) + " iters, rel_res=" + std::to_string(kr.rel_res));

    if (proj && proj->valid) proj->project(dq);
    nl_vfor(n, [&](std::ptrdiff_t i) {
        const double g = (bc_gap > 1e-12) ? du_bc[i] : 0.0;
        dq[i] = sfix[i] ? g : dq[i] + g;
    });
    out.q_preload = std::move(dq);
    out.preload_iters += kr.iters;
    out.preload_rel_res = kr.rel_res;
    out.t_preload += now_sec() - t0;
    return out;
}

} // namespace fs
