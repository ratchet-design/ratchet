// A part that nothing holds: why a solve failed, or what the supports of a linear model show before it.
#pragma once
#include "fastsolve.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>

namespace fs {

// Equation rows: sum of factor times unknown = 0, per row
typedef std::vector<std::vector<std::pair<int, double>>> Rows;

inline void rows_apply(const Rows &C, const double *x, Eigen::VectorXd &y) // y = C x
{
    y.resize((Eigen::Index)C.size());
    for (size_t i = 0; i < C.size(); i++) {
        double s = 0;
        for (const auto &t : C[i]) s += t.second * x[t.first];
        y[(Eigen::Index)i] = s;
    }
}

inline void rows_add_t(const Rows &C, const Eigen::VectorXd &y, double al, double *x) // x += al C' y
{
    for (size_t i = 0; i < C.size(); i++)
        for (const auto &t : C[i]) x[t.first] += al * t.second * y[(Eigen::Index)i];
}

// Row idx of the rigid body modes B (n x 6), on the fly: B itself is ~32 MB on fine meshes
inline void rigid_row(const Model &m, int idx, double r6[6])
{
    r6[0] = r6[1] = r6[2] = r6[3] = r6[4] = r6[5] = 0.0;
    if (m.fixed[idx]) return;
    const int p = idx / 3, a = idx - 3 * p;
    if (m.is_rot[p]) { r6[3 + a] = 1.0; return; }
    const double *x = &m.X[3 * (size_t)m.keep[p]];
    r6[a] = 1.0;
    const int j = (a + 1) % 3, k = (a + 2) % 3;
    r6[3 + j] = x[k];
    r6[3 + k] = -x[j];
}

inline void rigid_bt_node(const Model &m, const double *v, std::ptrdiff_t p, double &s0, double &s1, double &s2, double &s3, double &s4, double &s5)
{
    const size_t d = 3 * (size_t)p;
    const double f0 = m.fixed[d]     ? 0.0 : v[d];
    const double f1 = m.fixed[d + 1] ? 0.0 : v[d + 1];
    const double f2 = m.fixed[d + 2] ? 0.0 : v[d + 2];
    if (m.is_rot[(size_t)p]) {
        s3 += f0; s4 += f1; s5 += f2;
    } else {
        const double *x = &m.X[3 * (size_t)m.keep[(size_t)p]];
        s0 += f0; s1 += f1; s2 += f2;
        s3 += x[1] * f2 - x[2] * f1;
        s4 += x[2] * f0 - x[0] * f2;
        s5 += x[0] * f1 - x[1] * f0;
    }
}

inline void rigid_bt(const Model &m, const double *v, double out6[6]) // B' v
{
    const int np = m.nq_nodes;
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
#pragma omp parallel for reduction(+ : s0, s1, s2, s3, s4, s5) schedule(static) if (np > FS_PAR_MIN / 3)
    for (int p = 0; p < np; p++) rigid_bt_node(m, v, p, s0, s1, s2, s3, s4, s5);
    out6[0] = s0; out6[1] = s1; out6[2] = s2; out6[3] = s3; out6[4] = s4; out6[5] = s5;
}

// Is no node that an element uses held?
inline bool no_used_fixed(const Model &m)
{
    if (m.unused_q.empty()) return m.n_free() == m.nq();
    for (int p = 0; p < m.nq_nodes; p++)
        if (!m.unused_q[p] && (m.fixed[3 * (size_t)p] || m.fixed[3 * (size_t)p + 1] || m.fixed[3 * (size_t)p + 2]))
            return false;
    return true;
}

inline Eigen::MatrixXd rigid_cb(const Model &m, const Rows &C) // C B, for six rows
{
    Eigen::MatrixXd CB = Eigen::MatrixXd::Zero(6, 6);
    for (int r = 0; r < 6; r++)
        for (const auto &t : C[r]) {
            double r6[6];
            rigid_row(m, t.first, r6);
            for (int c = 0; c < 6; c++) CB(r, c) += t.second * r6[c];
        }
    return CB;
}

uint8_t tie_directions(const Model &m, const Model::TiePair &tp, const std::vector<char> &fixed); // nl_surface.hpp

// The rigid motions spanned by the columns of Z (a shift, and h times a turn about c) in words: along which direction, about which axis.
inline std::string free_ways(Eigen::Matrix<double, 6, Eigen::Dynamic> Z, const double *c, double h)
{
    using V3 = Eigen::Vector3d;
    const int n = (int)Z.cols();
    if (n == 6) return "move and turn in every direction";
    // Gauss-Jordan on the columns, first by their turns: what is left without a turn is a shift. Axes of the model come out as such.
    int done = 0;
    auto reduce = [&](int row0) {
        for (const int from = done; done < n;) {
            Eigen::Index r = 0, k = 0;
            const double top = Z.block(row0, done, 3, n - done).cwiseAbs().maxCoeff(&r, &k);
            if (!(top > 1e-6)) break;
            Z.col(done).swap(Z.col(done + k));
            Z.col(done) /= Z(row0 + r, done);
            for (int i = from; i < n; i++) if (i != done) Z.col(i) -= Z(row0 + r, i) * Z.col(done).eval();
            done++;
        }
    };
    for (int k = 0; k < n; k++) Z.col(k) /= Z.col(k).norm();
    reduce(3);
    const int turns = done;
    reduce(0);
    auto num = [](double v, double size) { char b[32]; std::snprintf(b, sizeof b, "%.4g", std::fabs(v) < 1e-5 * size ? 0.0 : v); return std::string(b); };
    auto three = [&](const V3 &v, double size) { return "(" + num(v[0], size) + ", " + num(v[1], size) + ", " + num(v[2], size) + ")"; };
    auto way = [&](V3 d) { // x, y, z or the direction
        Eigen::Index k;
        d.cwiseAbs().maxCoeff(&k);
        d /= d[k];
        for (int i = 0; i < 3; i++) if (i != k && std::fabs(d[i]) > 1e-5) return "the direction " + three(d.normalized(), 1.0);
        return std::string(1, "xyz"[k]);
    };
    const V3 mid(c[0], c[1], c[2]);
    const double size = std::max(h, mid.cwiseAbs().maxCoeff());
    std::vector<std::string> ways;
    if (n - turns == 3) ways.push_back("move in every direction");
    else for (int k = turns; k < n; k++) ways.push_back("move along " + way(Z.col(k).head<3>()));
    std::vector<V3> at, ax;
    std::vector<double> pitch;
    for (int k = 0; k < turns; k++) {
        V3 w = Z.col(k).tail<3>() / h, t = Z.col(k).head<3>();
        for (int i = turns; i < n; i++) { // a free shift says nothing about where the axis is
            V3 d = Z.col(i).head<3>();
            for (int j = turns; j < i; j++) { const V3 b = Z.col(j).head<3>(); d -= d.dot(b) / b.squaredNorm() * b; }
            Z.col(i).head<3>() = d;
            t -= t.dot(d) / d.squaredNorm() * d;
        }
        pitch.push_back(t.dot(w) / w.squaredNorm());
        at.push_back(mid + w.cross(t) / w.squaredNorm()); // the point of the axis nearest to c
        ax.push_back(w);
    }
    // Three turns about one point: x of the three axes nearest to all of them
    if (turns == 3) {
        Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
        V3 r = V3::Zero();
        double off = 0.0;
        for (int k = 0; k < 3; k++) { const V3 a = ax[(size_t)k].normalized(); const Eigen::Matrix3d Q = Eigen::Matrix3d::Identity() - a * a.transpose(); S += Q; r += Q * at[(size_t)k]; }
        const V3 p = S.ldlt().solve(r);
        for (int k = 0; k < 3; k++) off = std::max({off, (p - at[(size_t)k]).cross(ax[(size_t)k].normalized()).norm(), std::fabs(pitch[(size_t)k])});
        if (off < 1e-4 * size) { ways.push_back(n > 3 ? "turn in every direction" : "turn in every direction about the point " + three(p, size)); at.clear(); }
    }
    for (size_t k = 0; k < at.size(); k++)
        ways.push_back((std::fabs(pitch[k]) > 1e-4 * size ? "turn and slide like a screw about an axis along " : "turn about an axis along ") + way(ax[k]) + " through the point " + three(at[k], size));
    std::string s;
    for (size_t k = 0; k < ways.size(); k++) s += (k == 0 ? "" : k + 1 == ways.size() ? " and " : ", ") + ways[k];
    return s;
}

// Looks for a rigid body motion that neither the stiffness K, nor the fixed dofs, nor the rows behind project() resist while the
// load f pushes along it: of each body by itself, of the bodies that *EQUATION rows join, and of the whole model. Returns what is
// loose, in words for the user, or nothing. K may be any tangent.
struct LooseAsk {
    std::function<void(Vec &)> project;      // onto the motions the rows allow; empty: no rows
    const Model::StepData *step = nullptr;   // its removed elements join nothing and what is held for them is no support
    const Vec *q = nullptr;                  // the displacement, for the motions of the deformed shape
    bool bodies = true;                      // false: only the whole model, which no contact inside it can hold
    bool any = false;                        // name a free motion that the load does not push along, too
    bool trace = false;
};

// Do the fixed dofs, the nodes held along an axis, the rows and the springs leave some connected piece of the model a rigid motion?
// Read from the geometry alone, in about a millisecond: the stiffness resists no rigid motion, and a factor in single precision does
// not notice a free turn, which costs it a little rounding. Pieces that rows, ties or springs join count as one, so a hinge between
// two is not seen. step: with its supports `fixed` and its elements instead of the model's. whole: the model as one piece.
// only: as if there were no other elements than these.
inline bool supports_leave_free(const Model &m, const std::vector<char> *step_fixed = nullptr, const Model::StepData *step = nullptr, bool whole = false,
                                const std::vector<char> *only = nullptr)
{
    const std::vector<char> none_c, &fixed = step_fixed ? *step_fixed : m.fixed;
    const std::vector<char> &on = only ? *only : step ? step->elem_active.get() : none_c, &kept = step ? step->hold.get() : none_c;
    const int nn = m.nq_nodes;
    if (fixed.size() != 3 * (size_t)nn) return false;
    std::vector<int> up((size_t)nn);
    std::iota(up.begin(), up.end(), 0);
    auto root = [&](int a) { while (up[(size_t)a] != a) a = up[(size_t)a] = up[(size_t)up[(size_t)a]]; return a; };
    auto join = [&](int a, int b) { a = root(a); b = root(b); if (a != b) up[(size_t)std::max(a, b)] = std::min(a, b); };
    std::vector<char> meshed((size_t)nn, 0);
    for (int e = 0; e < m.n_elems; e++) {
        if (!on.empty() && !on[(size_t)e]) continue;
        int r = -1; // the root of the element's nodes so far: almost every node has it already
        auto add = [&](int p) {
            if (p < 0 || up[(size_t)p] == r) return;
            const int q = root(p);
            if (r >= 0 && q != r) up[(size_t)std::max(q, r)] = std::min(q, r);
            r = r < 0 ? q : std::min(q, r);
        };
        for (int k = 0; k < m.npe; k++) {
            const int nd = m.tets[(size_t)m.npe * (size_t)e + (size_t)k], p = m.qn[(size_t)nd];
            if (p >= 0) { add(p); continue; }
            const int s = m.slave_of.empty() ? -1 : m.slave_of[(size_t)nd];
            if (s >= 0) { add(m.slaves[(size_t)s].ref_q); add(m.slaves[(size_t)s].rot_q); }
        }
        if (r >= 0) meshed[(size_t)r] = 1;
    }
    for (const auto &r : m.C) for (const auto &t : r) join(r[0].first / 3, t.first / 3);
    auto q_of = [&](int nd) { return m.qn[(size_t)nd] >= 0 || m.slave_of.empty() || m.slave_of[(size_t)nd] < 0 ? m.qn[(size_t)nd] : m.slaves[(size_t)m.slave_of[(size_t)nd]].ref_q; };
    auto join_nodes = [&](int a, int b) { if (a >= 0 && b >= 0 && (a = q_of(a)) >= 0 && (b = q_of(b)) >= 0) join(a, b); };
    for (const auto &t : m.ties) if (tie_directions(m, t, fixed)) for (int k = 0; k < 6; k++) if (t.w[k] != 0.0) join_nodes(t.slave, t.master[k]);
    for (const auto &s : m.springs) join_nodes(s.n1, s.n2);
    if (whole) for (int p = 1; p < nn; p++) join(0, p);

    struct Piece { bool solid = false; double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300}; Eigen::Matrix<double, 6, 6> S = Eigen::Matrix<double, 6, 6>::Zero(); };
    std::vector<int> at((size_t)nn, -1);
    std::vector<Piece> pieces;
    auto X = [&](int p) { return &m.X[3 * (size_t)m.keep[(size_t)p]]; };
    for (int p = 0; p < nn; p++) {
        const int r = root(p);
        if (at[(size_t)r] < 0) { at[(size_t)r] = (int)pieces.size(); pieces.emplace_back(); }
        Piece &c = pieces[(size_t)(at[(size_t)p] = at[(size_t)r])];
        c.solid |= meshed[(size_t)p] != 0;
        if (!m.is_rot[(size_t)p]) for (int k = 0; k < 3; k++) { c.lo[k] = std::min(c.lo[k], X(p)[k]); c.hi[k] = std::max(c.hi[k], X(p)[k]); }
    }
    using Row = Eigen::Matrix<double, 6, 1>;
    auto shift = [&](int p, const double *x, int a, double w, Row &r) { // r += w times how the point x of p's piece (null: its turn) goes along axis a
        const Piece &c = pieces[(size_t)at[(size_t)p]];
        const double h = std::max({c.hi[0] - c.lo[0], c.hi[1] - c.lo[1], c.hi[2] - c.lo[2], 1e-300});
        if (!x) { r[3 + a] += w / h; return; }
        const int j = (a + 1) % 3, k = (a + 2) % 3;
        r[a] += w;
        r[3 + j] += w * (x[k] - 0.5 * (c.lo[k] + c.hi[k])) / h;
        r[3 + k] -= w * (x[j] - 0.5 * (c.lo[j] + c.hi[j])) / h;
    };
    auto motion = [&](int p, int a, double w, Row &r) { // of dof a of q-node p, along an axis of its own system if it has one
        const double *x = m.is_rot[(size_t)p] ? nullptr : X(p);
        if (!m.has_transform) { shift(p, x, a, w, r); return; }
        const double *Q = &m.node_Q[9 * (size_t)p];
        for (int k = 0; k < 3; k++) if (Q[3 * a + k] != 0.0) shift(p, x, k, w * Q[3 * a + k], r);
    };
    auto hold = [&](int p, const Row &r) { pieces[(size_t)at[(size_t)p]].S += r * r.transpose(); };
    auto unused = [&](int p) { return !m.unused_q.empty() && m.unused_q[(size_t)p]; };
    for (int p = 0; p < nn; p++)
        for (int a = 0; a < 3; a++)
            if (fixed[3 * (size_t)p + (size_t)a] && !unused(p) && (kept.empty() || !kept[3 * (size_t)p + (size_t)a])) { Row r = Row::Zero(); motion(p, a, 1.0, r); hold(p, r); }
    for (const auto &s : m.slip)
        for (int i = 0; i < 3; i++)
            if (s.fix >> i & 1) { Row r = Row::Zero(); for (int a = 0; a < 3; a++) shift(s.q, X(s.q), a, s.Q[3 * i + a], r); hold(s.q, r); }
    for (const auto &row : m.C) {
        Row r = Row::Zero();
        double w = 0.0;
        bool known = !row.empty();
        for (const auto &t : row) { w = std::max(w, std::fabs(t.second)); known = known && (fixed[(size_t)t.first] || !unused(t.first / 3)); }
        if (!known || !(w > 0.0)) continue; // a row that only defines a node of no element holds nothing
        for (const auto &t : row) if (!fixed[(size_t)t.first]) motion(t.first / 3, t.first % 3, t.second / w, r);
        hold(row[0].first / 3, r);
    }
    for (const auto &s : m.springs) { // stiff or soft: it holds
        const int a = s.n1 >= 0 ? q_of(s.n1) : -1, b = s.n2 >= 0 ? q_of(s.n2) : -1;
        if (a < 0) continue;
        const double *xa = &m.X[3 * (size_t)s.n1], *xb = b >= 0 ? &m.X[3 * (size_t)s.n2] : nullptr;
        Row r = Row::Zero();
        if (s.type != Deck::SpringType::SpringA) {
            shift(a, xa, s.d1, 1.0, r);
            if (xb) shift(b, xb, s.d2, -1.0, r);
        } else if (xb) {
            Eigen::Vector3d d(s.along[0], s.along[1], s.along[2]);
            if (!s.kept()) d = Eigen::Vector3d(xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]).normalized();
            for (int k = 0; k < 3; k++) { shift(a, xa, k, d[k], r); shift(b, xb, k, -d[k], r); }
        }
        hold(a, r);
    }
    for (const Piece &c : pieces) {
        if (!c.solid) continue;
        const auto ev = Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>>(c.S, Eigen::EigenvaluesOnly).eigenvalues();
        if (!(ev[0] > 1e-12 * ev[5])) return true;
    }
    return false;
}

// Would a body of the stiff elements be free if those at least `ratio` times softer were not there? The two are told apart by the
// widest gap between the stiffnesses of the materials in use, which is given back in `gap`.
inline bool hangs_on_soft(const Model &m, const std::vector<char> &step_fixed, const Model::StepData *step, double ratio, double &gap)
{
    gap = 1.0;
    if (m.single_material || m.elem_mat.size() < (size_t)m.n_elems) return false;
    const std::vector<char> none_c, &on = step ? step->elem_active.get() : none_c;
    std::vector<char> used(m.materials.size(), 0);
    for (int e = 0; e < m.n_elems; e++) if (on.empty() || on[(size_t)e]) used[(size_t)m.elem_mat[(size_t)e]] = 1;
    std::vector<double> G;
    for (size_t k = 0; k < used.size(); k++) if (used[k] && m.materials[k].mu > 0.0) G.push_back(m.materials[k].mu);
    std::sort(G.begin(), G.end());
    double least = 0.0;
    for (size_t k = 1; k < G.size(); k++) if (G[k] > gap * G[k - 1]) { gap = G[k] / G[k - 1]; least = G[k]; }
    if (!(gap >= ratio)) return false;
    std::vector<char> stiff((size_t)m.n_elems);
    for (int e = 0; e < m.n_elems; e++) stiff[(size_t)e] = (on.empty() || on[(size_t)e]) && m.materials[(size_t)m.elem_mat[(size_t)e]].mu >= least;
    return supports_leave_free(m, &step_fixed, step, false, &stiff);
}

inline std::string loose_part(const Model &m, const std::vector<char> &fixed, const LinOp &K, const Vec &f, const LooseAsk &ask)
{
    const auto &project = ask.project;
    const std::vector<char> none_c;
    const std::vector<char> &on = ask.step ? ask.step->elem_active.get() : none_c, &hold = ask.step ? ask.step->hold.get() : none_c;
    const int nn = m.nq_nodes;
    const size_t n = 3 * (size_t)nn;
    if (n == 0 || fixed.size() != n || f.size() != n || (size_t)K.size() != n) return "";
    auto held = [&](Vec &v) {
        for (size_t i = 0; i < n; i++) if (fixed[i]) v[i] = 0.0;
        m.slip_project(v.data());
        if (project) project(v);
    };

    // The bodies: nodes joined by elements and rigid bodies
    std::vector<int> up((size_t)nn);
    std::iota(up.begin(), up.end(), 0);
    auto root = [&](int a) { while (up[(size_t)a] != a) a = up[(size_t)a] = up[(size_t)up[(size_t)a]]; return a; };
    auto join = [&](int a, int b) { a = root(a); b = root(b); if (a != b) up[(size_t)std::max(a, b)] = std::min(a, b); };
    std::vector<char> meshed((size_t)nn, 0);
    for (int e = 0; e < m.n_elems; e++) {
        if (!on.empty() && !on[(size_t)e]) continue;
        int first = -1;
        auto add = [&](int p) {
            if (p < 0) return;
            meshed[(size_t)p] = 1;
            if (first < 0) first = p; else join(first, p);
        };
        for (int k = 0; k < m.npe; k++) {
            const int nd = m.tets[(size_t)m.npe * (size_t)e + (size_t)k], p = m.qn[(size_t)nd];
            if (p >= 0) { add(p); continue; }
            const int s = m.slave_of.empty() ? -1 : m.slave_of[(size_t)nd];
            if (s >= 0) { add(m.slaves[(size_t)s].ref_q); add(m.slaves[(size_t)s].rot_q); }
        }
    }
    std::vector<std::vector<int>> sets;
    size_t bodies = 0;
    auto collect = [&]() {
        std::vector<int> at((size_t)nn, -1);
        std::vector<std::vector<int>> now;
        std::vector<char> solid;
        for (int p = 0; p < nn; p++) {
            const int r = root(p);
            if (at[(size_t)r] < 0) { at[(size_t)r] = (int)now.size(); now.emplace_back(); solid.push_back(0); }
            now[(size_t)at[(size_t)r]].push_back(p);
            if (meshed[(size_t)p]) solid[(size_t)at[(size_t)r]] = 1;
        }
        size_t k = 0;
        for (size_t i = 0; i < now.size(); i++) k += solid[i] != 0;
        bodies = std::max(bodies, k);
        if (k > 40) return; // too many to try one by one
        for (size_t i = 0; i < now.size(); i++)
            if (solid[i] && std::find(sets.begin(), sets.end(), now[i]) == sets.end()) sets.push_back(std::move(now[i]));
    };
    if (ask.bodies) collect();
    if (ask.bodies && !m.C.empty()) {
        for (const auto &r : m.C) for (const auto &t : r) join(r[0].first / 3, t.first / 3);
        collect();
    }
    std::vector<int> all((size_t)nn);
    std::iota(all.begin(), all.end(), 0);
    if (std::find(sets.begin(), sets.end(), all) == sets.end()) sets.push_back(all);

    // The size of the stiffness: that of a vector without any order
    Vec w((size_t)n), x((size_t)n);
    uint32_t seed = 1;
    for (double &v : x) { seed = seed * 1664525u + 1013904223u; v = (double)seed / 4294967296.0 - 0.5; }
    held(x);
    K.apply(x, w);
    const double mu = std::fabs(blas::dot(x, w)) / std::max(blas::dot(x, x), 1e-300);
    const double fn = blas::norm(f);
    if (!(mu > 0.0) || !std::isfinite(mu) || (!(fn > 0.0) && !ask.any)) return "";

    // The nodes where they are now
    Vec at((size_t)n);
    for (int p = 0; p < nn; p++)
        for (int k = 0; k < 3; k++) {
            double u = 0.0;
            if (ask.q && !m.is_rot[(size_t)p]) {
                const double *v = &(*ask.q)[3 * (size_t)p], *Q = m.has_transform ? &m.node_Q[9 * (size_t)p] : nullptr;
                u = Q ? Q[k] * v[0] + Q[3 + k] * v[1] + Q[6 + k] * v[2] : v[k];
            }
            at[3 * (size_t)p + (size_t)k] = m.X[3 * (size_t)m.keep[(size_t)p] + (size_t)k] + u;
        }

    for (const std::vector<int> &set : sets) {
        double c[3] = {0, 0, 0}, h = 0.0;
        for (int p : set) for (int k = 0; k < 3; k++) c[k] += at[3 * (size_t)p + (size_t)k] / (double)set.size();
        for (int p : set) for (int k = 0; k < 3; k++) h = std::max(h, std::fabs(at[3 * (size_t)p + (size_t)k] - c[k]));
        if (!(h > 0.0)) continue;
        std::vector<Vec> V0(6, Vec(n, 0.0)), V(6), W(6);
        for (int p : set) {
            if (!m.unused_q.empty() && m.unused_q[(size_t)p]) continue;
            const double *X = &at[3 * (size_t)p];
            for (int i = 0; i < 6; i++) {
                double u[3] = {0, 0, 0};
                if (m.is_rot[(size_t)p]) { if (i > 2) u[i - 3] = 1.0 / h; }
                else if (i < 3) u[i] = 1.0;
                else {
                    const int j = (i - 2) % 3, k = (i - 1) % 3; // e_i x (X - c)
                    u[j] = -(X[k] - c[k]) / h;
                    u[k] = (X[j] - c[j]) / h;
                }
                double *b = &V0[(size_t)i][3 * (size_t)p];
                const double *Q = m.has_transform ? &m.node_Q[9 * (size_t)p] : nullptr;
                if (Q) for (int k = 0; k < 3; k++) b[k] = Q[3 * k] * u[0] + Q[3 * k + 1] * u[1] + Q[3 * k + 2] * u[2];
                else for (int k = 0; k < 3; k++) b[k] = u[k];
                if (!hold.empty()) for (int k = 0; k < 3; k++) if (hold[3 * (size_t)p + (size_t)k]) b[k] = 0.0;
            }
        }
        for (const auto &e : m.pilot_eq) for (Vec &v : V0) v[(size_t)e.q_dof] = 0.0; // recovered from the others, held by nothing
        for (int i = 0; i < 6; i++) {
            V[(size_t)i] = V0[(size_t)i];
            held(V[(size_t)i]);
            K.apply(V[(size_t)i], W[(size_t)i]);
        }
        // What resists: the energy, and what the supports and rows take off the motion
        Eigen::Matrix<double, 6, 6> N, E;
        for (int a = 0; a < 6; a++)
            for (int b = 0; b < 6; b++) {
                N(a, b) = blas::dot(V0[(size_t)a], V0[(size_t)b]);
                E(a, b) = 0.5 * (blas::dot(V[(size_t)a], W[(size_t)b]) + blas::dot(V[(size_t)b], W[(size_t)a])) / mu +
                          N(a, b) - blas::dot(V[(size_t)a], V[(size_t)b]);
            }
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(E, N);
        if (es.info() != Eigen::Success) continue;
        if (ask.trace)
            std::fprintf(stderr, "  [loose] %zu of %d nodes: %.1e %.1e %.1e %.1e %.1e %.1e\n", set.size(), nn, es.eigenvalues()[0],
                         es.eigenvalues()[1], es.eigenvalues()[2], es.eigenvalues()[3], es.eigenvalues()[4], es.eigenvalues()[5]);
        const double none = 1e-12; // a support of one node in a million leaves 1e-6
        bool pushed = false;
        int free = 0;
        Eigen::Matrix<double, 6, Eigen::Dynamic> Z(6, 0); // the free motions: a shift, and a turn about c in units of 1 / h
        for (int k = 0; k < 6; k++) {
            if (!(std::fabs(es.eigenvalues()[k]) < none)) continue;
            Z.conservativeResize(6, ++free);
            Z.col(free - 1) = es.eigenvectors().col(k);
            double fv = 0.0;
            for (int i = 0; i < 6; i++) fv += es.eigenvectors()(i, k) * blas::dot(V[(size_t)i], f); // the vectors have length 1
            if (std::fabs(fv) > 1e-6 * fn) pushed = true;
        }
        if (!pushed && !(ask.any && free > 0)) continue;
        std::string s = set.size() == all.size() || bodies == 1 ? "The part is not held" : "A part of the model is not held (the one with node " +
                        std::to_string(m.nid[(size_t)m.keep[(size_t)set[0]]]) + ")";
        s += ": it can still " + free_ways(Z, c, h);
        return s + (pushed ? ", and the load pushes it that way" : "") + ". Add a support, or a contact, tie or spring that holds it." +
               (m.has_contact ? " A contact that is still open does not hold it." : "");
    }
    return "";
}

} // namespace fs
