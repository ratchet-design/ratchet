// Wanted element size at a point: the smallest of all local sizes (boxes, grids, distance to faces) and the overall size.
#pragma once

#include "fm_surf_geom.hpp"

namespace fms {

// Nearest distance to a set of triangles: boxes halved at the median of the longest side.
struct TriTree {
    struct Node { V3 lo, hi; int a, b; };    // leaf: triangles a..b; inner: b < 0, children a and a + 1
    std::vector<std::array<V3, 3>> t;
    std::vector<Node> nd;
    explicit TriTree(std::vector<std::array<V3, 3>> tr) : t(std::move(tr)) { nd.emplace_back(); build(0, 0, (int)t.size()); }
    static V3 lower(V3 a, V3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
    static V3 upper(V3 a, V3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
    void build(int k, int a, int b) {
        V3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
        for (int i = a; i < b; ++i) for (V3 p : t[i]) { lo = lower(lo, p); hi = upper(hi, p); }
        nd[k] = {lo, hi, a, b};
        if (b - a <= 4) return;
        V3 d = hi - lo; int ax = d.x >= d.y && d.x >= d.z ? 0 : d.y >= d.z ? 1 : 2, m = (a + b) / 2;
        auto key = [ax](const std::array<V3, 3>& w) { V3 s = w[0] + w[1] + w[2]; return ax == 0 ? s.x : ax == 1 ? s.y : s.z; };
        std::nth_element(t.begin() + a, t.begin() + m, t.begin() + b, [&](const auto& x, const auto& y) { return key(x) < key(y); });
        int c = (int)nd.size(); nd.emplace_back(); nd.emplace_back();
        nd[k].a = c; nd[k].b = -1;
        build(c, a, m); build(c + 1, m, b);
    }
    static double far2(const Node& n, V3 p) {
        double x = std::max({n.lo.x - p.x, 0.0, p.x - n.hi.x}), y = std::max({n.lo.y - p.y, 0.0, p.y - n.hi.y}), z = std::max({n.lo.z - p.z, 0.0, p.z - n.hi.z});
        return x * x + y * y + z * z;
    }
    static double far2(const std::array<V3, 3>& w, V3 p) {
        V3 n = cross(w[1] - w[0], w[2] - w[0]); double nn = norm2(n), best = 1e300;
        bool in = nn > 0;
        for (int i = 0; i < 3; ++i) {
            V3 a = w[i], e = w[(i + 1) % 3] - a; double l = norm2(e), s = l > 0 ? clampd(dot(p - a, e) / l, 0, 1) : 0;
            best = std::min(best, norm2(p - (a + s * e)));
            if (in && dot(cross(e, p - a), n) < 0) in = false;
        }
        if (in) { double d = dot(p - w[0], n); best = d * d / nn; }
        return best;
    }
    double distance(V3 p, double most) const {  // `most` when nothing is nearer
        double best = most * most; int st[64], n = 0; st[n++] = 0;
        while (n) {
            const Node& q = nd[st[--n]];
            if (far2(q, p) >= best) continue;
            if (q.b >= 0) { for (int i = q.a; i < q.b; ++i) best = std::min(best, far2(t[i], p)); continue; }
            bool left = far2(nd[q.a], p) <= far2(nd[q.a + 1], p);
            st[n++] = left ? q.a + 1 : q.a; st[n++] = left ? q.a : q.a + 1;
        }
        return std::sqrt(best);
    }
};

// Finer sizes around single points: size s up to the distance r from c, then growing by 0.34 per length.
struct Spots {
    struct Spot { V3 c; double r, s; };
    struct Node { V3 lo, hi; double r, s; int a, b; };  // largest r and smallest s below it; a and b as in TriTree
    std::vector<Spot> t; std::vector<Node> nd;
    void build() { nd.clear(); if (!t.empty()) { nd.emplace_back(); build(0, 0, (int)t.size()); } }  // after a change of t
    void build(int k, int a, int b) {
        Node q{t[a].c, t[a].c, 0, 1e300, a, b};
        for (int i = a; i < b; ++i) { q.lo = TriTree::lower(q.lo, t[i].c); q.hi = TriTree::upper(q.hi, t[i].c); q.r = std::max(q.r, t[i].r); q.s = std::min(q.s, t[i].s); }
        nd[k] = q;
        if (b - a <= 4) return;
        V3 d = q.hi - q.lo; int ax = d.x >= d.y && d.x >= d.z ? 0 : d.y >= d.z ? 1 : 2, m = (a + b) / 2;
        std::nth_element(t.begin() + a, t.begin() + m, t.begin() + b, [ax](const Spot& x, const Spot& y) { return ax == 0 ? x.c.x < y.c.x : ax == 1 ? x.c.y < y.c.y : x.c.z < y.c.z; });
        int c = (int)nd.size(); nd.emplace_back(); nd.emplace_back();
        nd[k].a = c; nd[k].b = -1;
        build(c, a, m); build(c + 1, m, b);
    }
    double at(V3 p, double h) const {  // h when no spot asks for less
        if (nd.empty()) return h;
        int st[64], n = 0; st[n++] = 0;
        while (n) {
            const Node& q = nd[st[--n]];
            double x = std::max({q.lo.x - p.x, 0.0, p.x - q.hi.x}), y = std::max({q.lo.y - p.y, 0.0, p.y - q.hi.y}), z = std::max({q.lo.z - p.z, 0.0, p.z - q.hi.z});
            double far = (h - q.s) / 0.34 + q.r;
            if (h <= q.s || x * x + y * y + z * z >= far * far) continue;
            if (q.b < 0) { st[n++] = q.a; st[n++] = q.a + 1; continue; }
            for (int i = q.a; i < q.b; ++i) h = std::min(h, t[i].s + 0.34 * std::max(0.0, dist(p, t[i].c) - t[i].r));
        }
        return h;
    }
};

struct SizeField {
    double size = 1, hmin = 1, curv = 0;  // largest and smallest size, elements per full circle (0: no curvature sizing)
    struct Box { V3 lo, hi; double s; };                         // size s inside, back to `size` at 2 size from the box
    struct Grid { V3 lo; double d; int n[3]; std::vector<double> v; };  // values at the points of a regular grid, linear between them
    struct Near { double s; std::shared_ptr<TriTree> tree; };    // size s on some faces, `size` at 2 size from them
    std::vector<Box> box; std::vector<Grid> grid; std::vector<Near> near; Spots spot;  // spots go below hmin too
    bool local() const { return !box.empty() || !grid.empty() || !near.empty() || !spot.t.empty(); }
    double least() const { double h = hmin; for (auto& s : spot.t) h = std::min(h, s.s); return h; }
    double curvature(double k) const {  // size for the largest curvature k at a point
        return curv > 0 && k > 1e-12 ? clampd(2 * PI / (curv * k), hmin, size) : size;
    }
    double at(V3 p) const {
        double h = size;
        for (auto& b : box) {
            double x = std::max({b.lo.x - p.x, 0.0, p.x - b.hi.x}), y = std::max({b.lo.y - p.y, 0.0, p.y - b.hi.y}), z = std::max({b.lo.z - p.z, 0.0, p.z - b.hi.z});
            h = std::min(h, b.s + (size - b.s) * std::min(1.0, std::sqrt(x * x + y * y + z * z) / (2 * size)));
        }
        for (auto& g : grid) {
            int i[3]; double w[3]; const double q[3] = {(p.x - g.lo.x) / g.d, (p.y - g.lo.y) / g.d, (p.z - g.lo.z) / g.d};
            for (int k = 0; k < 3; ++k) { double c = clampd(q[k], 0, g.n[k] - 1); i[k] = std::max(0, std::min((int)c, g.n[k] - 2)); w[k] = c - i[k]; }
            double s = 0;
            for (int c = 0; c < 8; ++c) {
                double f = 1; int id = 0;
                for (int k = 0; k < 3; ++k) { int up = (c >> k) & 1; f *= up ? w[k] : 1 - w[k]; id = id * g.n[k] + std::min(i[k] + up, g.n[k] - 1); }
                if (f > 0) s += f * g.v[id];
            }
            h = std::min(h, s);
        }
        for (auto& f : near) h = std::min(h, f.s + (size - f.s) * std::min(1.0, f.tree->distance(p, 2 * size) / (2 * size)));
        return spot.at(p, std::max(h, hmin));
    }
};

}  // namespace fms
