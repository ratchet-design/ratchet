// Pairs of triangles of one body that cut or touch each other without sharing the place.
#pragma once

#include "fm_surf_pool.hpp"
#include "fm_surf_size.hpp"

namespace fms {

struct Crossing { int t, u; V3 p; double h; };  // two triangles, the place, the longest edge of the larger one

struct BoxTree {
    struct Node { V3 lo, hi; int a, b; };       // leaf: o[a..b); inner: b < 0, children a and a + 1
    std::vector<Node> nd; std::vector<int> o;
    static bool apart(const V3& al, const V3& ah, const V3& bl, const V3& bh) {
        return (al.x > bh.x) | (bl.x > ah.x) | (al.y > bh.y) | (bl.y > ah.y) | (al.z > bh.z) | (bl.z > ah.z);
    }
    void build(const std::vector<V3>& lo, const std::vector<V3>& hi) {  // over the boxes o
        nd.clear(); nd.reserve(o.size() + 1); nd.emplace_back(); build(lo, hi, 0, 0, (int)o.size());
    }
    void build(const std::vector<V3>& lo, const std::vector<V3>& hi, int k, int a, int b) {
        V3 l{1e300, 1e300, 1e300}, h{-1e300, -1e300, -1e300};
        for (int i = a; i < b; ++i) { l = TriTree::lower(l, lo[o[i]]); h = TriTree::upper(h, hi[o[i]]); }
        nd[k] = {l, h, a, b};
        if (b - a <= 4) return;
        const V3 d = h - l; const int ax = d.x >= d.y && d.x >= d.z ? 0 : d.y >= d.z ? 1 : 2, m = (a + b) / 2;
        auto key = [&](int t) { return ax == 0 ? lo[t].x + hi[t].x : ax == 1 ? lo[t].y + hi[t].y : lo[t].z + hi[t].z; };
        std::nth_element(o.begin() + a, o.begin() + m, o.begin() + b, [&](int x, int y) { double p = key(x), q = key(y); return p != q ? p < q : x < y; });
        const int c = (int)nd.size(); nd.emplace_back(); nd.emplace_back();
        nd[k].a = c; nd[k].b = -1;
        build(lo, hi, c, a, m); build(lo, hi, c + 1, m, b);
    }
    // fn(x, y) for the pairs of boxes, one of A and one of B (A = B: each pair once), whose leaves touch. False: more than `most` steps.
    template <class Fn> static bool pairs(const BoxTree& A, const BoxTree& B, const Fn& fn, int64_t most = INT64_MAX) {
        const bool self = &A == &B;
        std::vector<std::pair<int, int>> st{{0, 0}};
        while (!st.empty()) {
            if (--most < 0) return false;
            const auto [i, j] = st.back(); st.pop_back();
            const Node &a = A.nd[i], &b = B.nd[j];
            const bool one = self && i == j;
            if (!one && apart(a.lo, a.hi, b.lo, b.hi)) continue;
            if (a.b >= 0 && b.b >= 0) { for (int x = a.a; x < a.b; ++x) for (int y = one ? x + 1 : b.a; y < b.b; ++y) fn(A.o[x], B.o[y]); }
            else if (one) { st.push_back({a.a, a.a}); st.push_back({a.a + 1, a.a + 1}); st.push_back({a.a, a.a + 1}); }
            else if (b.b >= 0 || (a.b < 0 && norm2(a.hi - a.lo) >= norm2(b.hi - b.lo))) { st.push_back({a.a, j}); st.push_back({a.a + 1, j}); }
            else { st.push_back({i, b.a}); st.push_back({i, b.a + 1}); }
        }
        return true;
    }
};

struct CrossFinder {
    const std::vector<V3>& P; const std::vector<int>& T;
    std::vector<V3> lo, hi, un;                 // per triangle: its box, its unit normal
    std::vector<std::pair<int, int>> dense;     // faces with too many triangles on one spot to compare them all
    CrossFinder(const std::vector<V3>& p, const std::vector<int>& t) : P(p), T(t) {}

    // Does the segment pq meet the triangle abc (n: its normal, not scaled)? x: where.
    static bool meets(V3 p, V3 q, V3 a, V3 b, V3 c, V3 n, V3& x) {
        const V3 d = q - p; const double nn = norm(n), l = norm(d);
        if (!(nn > 0) || !(l > 0)) return false;
        const double sp = dot(p - a, n) / nn, sq = dot(q - a, n) / nn, eps = 1e-10 * std::sqrt(nn);
        if ((sp > eps && sq > eps) || (sp < -eps && sq < -eps)) return false;
        if (std::fabs(sp) <= eps && std::fabs(sq) <= eps) {  // in one plane: the part of pq inside the three edges
            double t0 = 0, t1 = 1;
            const V3 w[3] = {a, b, c};
            for (int i = 0; i < 3; ++i) {
                const V3 in = cross(n, w[(i + 1) % 3] - w[i]);
                const double s = norm(in), g0 = dot(p - w[i], in) / s - 1e-6 * std::sqrt(nn), gd = dot(d, in) / s;
                if (std::fabs(gd) < 1e-12 * l) { if (g0 < 0) return false; continue; }
                if (gd > 0) t0 = std::max(t0, -g0 / gd); else t1 = std::min(t1, -g0 / gd);
            }
            if (t1 - t0 < 1e-6) return false;
            x = p + 0.5 * (t0 + t1) * d;
            return true;
        }
        x = p + clampd(sp / (sp - sq), 0, 1) * d;
        const double tol = 1e-10 * nn;
        return dot(cross(b - a, x - a), n) >= -tol * nn && dot(cross(c - b, x - b), n) >= -tol * nn && dot(cross(a - c, x - c), n) >= -tol * nn;
    }
    // Are the corners of the triangle B, a corner shared with A left out, all on one side of the plane of A?
    bool aside(int t, int u, int shared) const {
        const V3 n = un[t], a = P[T[3 * t]];
        const double eps = 1e-10 * norm(hi[t] - lo[t]);
        bool over = true, under = true;
        for (int k = 0; k < 3; ++k) if (k != shared) { const double s = dot(P[T[3 * u + k]] - a, n); over &= s > eps; under &= s < -eps; }
        return over || under;
    }
    bool pair(int t, int u, bool one_face, V3& x) const {
        const int *A = &T[3 * t], *B = &T[3 * u];
        int sh = 0, ia = -1, ib = -1;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) if (A[i] == B[j]) { ++sh; ia = i; ib = j; }
        if (sh > 1) return false;
        if (sh && one_face && dot(un[t], un[u]) > 0.3) return false;  // two of the fan round a corner
        if (aside(t, u, ib) || aside(u, t, ia)) return false;
        const V3 a[3] = {P[A[0]], P[A[1]], P[A[2]]}, b[3] = {P[B[0]], P[B[1]], P[B[2]]};
        const V3 na = cross(a[1] - a[0], a[2] - a[0]), nb = cross(b[1] - b[0], b[2] - b[0]);
        for (int i = 0; i < 3; ++i) if ((sh == 0 || i == ia) && meets(a[(i + 1) % 3], a[(i + 2) % 3], b[0], b[1], b[2], nb, x)) return true;
        for (int i = 0; i < 3; ++i) if ((sh == 0 || i == ib) && meets(b[(i + 1) % 3], b[(i + 2) % 3], a[0], a[1], a[2], na, x)) return true;
        return false;
    }
    static constexpr size_t many = 10000;  // more do not come from the size of the elements; the search in a pair of faces ends there
    // TF: the face of each triangle, of nf; same(f, g): both faces bound one body; plane(f): face f lies in a plane.
    template <class Same, class Plane> std::vector<Crossing> find(const std::vector<int>& TF, int nf, Same same, Plane plane) {
        const int n = (int)T.size() / 3;
        lo.resize(n); hi.resize(n); un.resize(n);
        std::vector<BoxTree> tree(nf);
        for (int t = 0; t < n; ++t) tree[TF[t]].o.push_back(t);
        std::vector<V3> fl(nf), fh(nf); std::vector<char> even(nf, 0);
        BoxTree top; for (int f = 0; f < nf; ++f) if (!tree[f].o.empty()) top.o.push_back(f);
        std::vector<Crossing> r;
        if (top.o.empty()) return r;
        const std::vector<int> all = top.o;
        Pool::get().each((int)all.size(), [&](int i) {
            const int f = all[i]; V3 s{0, 0, 0}, l{1e300, 1e300, 1e300}, h{-1e300, -1e300, -1e300};
            for (int t : tree[f].o) {
                const V3 a = P[T[3 * t]], b = P[T[3 * t + 1]], c = P[T[3 * t + 2]];
                lo[t] = TriTree::lower(a, TriTree::lower(b, c)); hi[t] = TriTree::upper(a, TriTree::upper(b, c));
                un[t] = unit(cross(b - a, c - a)); s = s + un[t];
                l = TriTree::lower(l, lo[t]); h = TriTree::upper(h, hi[t]);
            }
            even[f] = plane(f); s = unit(s);
            if (even[f]) for (int t : tree[f].o) if (!(dot(un[t], s) > 0.99)) { even[f] = 0; break; }
            fl[f] = l; fh[f] = h;
        });
        top.build(fl, fh);
        std::vector<std::pair<int, int>> job;
        std::vector<std::vector<int>> by(nf);
        for (int f : all) if (!even[f]) job.push_back({f, f});
        BoxTree::pairs(top, top, [&](int f, int g) {
            if (BoxTree::apart(fl[f], fh[f], fl[g], fh[g]) || !same(f, g)) return;
            job.push_back({std::min(f, g), std::max(f, g)}); by[f].push_back(g); by[g].push_back(f);
        });
        Pool::get().each((int)all.size(), [&](int i) {
            const int f = all[i]; auto& o = tree[f].o;
            if (even[f] && by[f].size() < 24)  // only what lies in the box of another face
                o.erase(std::remove_if(o.begin(), o.end(), [&](int t) { for (int g : by[f]) if (!BoxTree::apart(lo[t], hi[t], fl[g], fh[g])) return false; return true; }), o.end());
            tree[f].build(lo, hi);
        });
        std::vector<std::vector<Crossing>> found(job.size()); std::vector<char> full(job.size(), 1);
        Pool::get().each((int)job.size(), [&](int i) {
            const auto [f, g] = job[i];
            full[i] = BoxTree::pairs(tree[f], tree[g], [&](int x, int y) {
                if (found[i].size() > many || BoxTree::apart(lo[x], hi[x], lo[y], hi[y])) return;
                const int t = std::min(x, y), u = std::max(x, y);
                V3 p;
                if (!pair(t, u, f == g, p)) return;
                double h = 0;
                for (int w : {t, u}) for (int k = 0; k < 3; ++k) h = std::max(h, dist(P[T[3 * w + k]], P[T[3 * w + (k + 1) % 3]]));
                found[i].push_back({t, u, p, h});
            }, 1000000 + 100 * (int64_t)(tree[f].o.size() + tree[g].o.size()));
        });
        for (size_t i = 0; i < job.size(); ++i) if (!full[i]) dense.push_back(job[i]);
        for (auto& l : found) r.insert(r.end(), l.begin(), l.end());
        std::sort(r.begin(), r.end(), [](const Crossing& a, const Crossing& b) { return a.t != b.t ? a.t < b.t : a.u < b.u; });
        return r;
    }
};

}  // namespace fms
