// After the volume is filled: a tet between two curved skins, one element apart, turns over when the middle nodes of its sides on
// the skins move to the CAD while its other sides stay straight. Here the other sides bend with the skins.
//
// A tet10 is valid when the determinant of its map is positive everywhere; it is never under the smallest of its 20 Bernstein
// coefficients (A. Johnen, J.-F. Remacle, C. Geuzaine, "Geometrical validity of curvilinear finite elements", J. Comput. Phys. 233,
// 2013). The middle nodes inside go, one after the other, to the least sum over the coefficients around them of a logarithm that
// rises without end just under the smallest one, after T. Toulorge, C. Geuzaine, J.-F. Remacle, J. Lambrechts, "Robust untangling
// of curvilinear meshes", J. Comput. Phys. 254, 2013. Both written from the formulas. Where that is not enough, the nodes on the
// skin go back towards the middle of their side step by step, and to the middle at last: straight tets are always valid.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "fm_surf_geom.hpp"

namespace fms {

struct Bend {
    int64_t n, m, ns, nm;                 // points, tets, points of the surface (the first ones), its sides
    const double* X; const int32_t *C, *ab; double* mid;
    static constexpr double START = 0.05, GOAL = 0.25, LEAST = 0.02;  // smallest coefficient over the one of the straight tet: worked on under START, up to GOAL, kept from LEAST on

    struct Edge { int32_t a, b, j; double t; V3 full, o; std::vector<std::pair<int32_t, int8_t>> ring; bool open = false, look = true; };  // j: its row in ab or -1; t: share of the way to the CAD; o: middle node minus middle of the side
    struct Tet { int32_t t, e[6]; double least; };  // sides 01 02 03 12 13 23
    std::vector<Edge> E;
    std::vector<Tet> L;
    int64_t stat[4] = {0, 0, 0, 0};       // tets that turn over, those left when only the inside bends, sides taken back, sides made straight

    Bend(int64_t n_, int64_t m_, int64_t ns_, int64_t nm_, const double* X_, const int32_t* C_, const int32_t* ab_, double* mid_) : n(n_), m(m_), ns(ns_), nm(nm_), X(X_), C(C_), ab(ab_), mid(mid_) {}
    V3 at(int64_t i) const { return {X[3 * i], X[3 * i + 1], X[3 * i + 2]}; }

    // The middle nodes inside that moved are the sides in `E` with j < 0 and o not 0.
    void run() {
        first.assign(ns + 1, 0); std::vector<char> bent(ns, 0);
        off.resize(nm);
        for (int64_t j = 0; j < nm; ++j) {
            const V3 a = at(ab[2 * j]), b = at(ab[2 * j + 1]);
            off[j] = V3{mid[3 * j], mid[3 * j + 1], mid[3 * j + 2]} - 0.5 * (a + b);
            ++first[ab[2 * j] + 1];
            if (norm2(off[j]) > 1e-16 * norm2(b - a)) bent[ab[2 * j]] = bent[ab[2 * j + 1]] = 1; else off[j] = {0, 0, 0};
        }
        for (int64_t i = 0; i < ns; ++i) first[i + 1] += first[i];
        std::vector<int32_t> bad;
        for (int64_t t = 0; t < m; ++t) {
            const int32_t* c = C + 4 * t; int k = 0;
            for (int i = 0; i < 4; ++i) k += c[i] < ns && bent[c[i]];
            if (k < 2) continue;
            Loc q; double s = 0;
            for (int i = 0; i < 4; ++i) q.p[i] = at(c[i]);
            for (int i = 0; i < 6; ++i) { const int32_t j = side(c[I[i]], c[J[i]]); const V3 o = j < 0 ? V3{0, 0, 0} : off[j]; q.o[I[i]][J[i]] = q.o[J[i]][I[i]] = o; s += norm(o); }
            if (s == 0 || !q.straight_ok()) continue;  // a flat or turned straight tet: no bending of its sides measures or mends it
            const V3 u = q.p[1] - q.p[0], v = q.p[2] - q.p[0], w = q.p[3] - q.p[0];  // near to straight against its height: fine
            const double a = std::max({norm2(cross(u, v)), norm2(cross(v, w)), norm2(cross(w, u)), norm2(cross(v - u, w - u))});
            if (8 * s * std::sqrt(a) < dot(cross(u, v), w)) continue;
            if (q.least() < START) bad.push_back((int32_t)t);
        }
        stat[0] = (int64_t)bad.size();
        if (bad.empty()) return;
        in.assign(n + 1, 0); of.resize(4 * m); el.assign(m, -1);
        for (int64_t i = 0; i < 4 * m; ++i) ++in[C[i] + 1];
        for (int64_t i = 0; i < n; ++i) in[i + 1] += in[i];
        { std::vector<int32_t> cur(in.begin(), in.end() - 1); for (int64_t i = 0; i < 4 * m; ++i) of[cur[C[i]]++] = (int32_t)(i / 4); }
        for (int32_t t : bad) tet(t);
        relax(40);
        for (auto& l : L) stat[1] += l.least < LEAST;
        for (int k = 0; k < 40; ++k) {
            std::vector<int32_t> w;
            for (size_t i = 0; i < L.size(); ++i) if (L[i].least < LEAST) w.push_back((int32_t)i);
            if (w.empty()) break;
            std::vector<int32_t> touched;
            for (int32_t i : w) for (int32_t e : L[i].e) if (E[e].j >= 0 && E[e].t > 0) touched.push_back(e);
            std::sort(touched.begin(), touched.end()); touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
            if (touched.empty() || k > 30) for (int32_t i : w) for (int32_t e : L[i].e) { E[e].t = 0; E[e].o = {0, 0, 0}; touched.push_back(e); }  // all straight
            else for (int32_t e : touched) { E[e].t = E[e].t > 0.15 ? E[e].t - 0.1 : 0; E[e].o = E[e].t * E[e].full; }
            for (int32_t e : touched) { around(e); for (auto& r : E[e].ring) { L[r.first].least = load(r.first, 0).least(); wake(r.first); } }
            if (k <= 30) relax(6);
        }
        for (auto& e : E) if (e.j >= 0 && e.t < 1) {
            ++stat[e.t > 0 ? 2 : 3];
            const V3 c = 0.5 * (at(e.a) + at(e.b)) + e.o;
            mid[3 * e.j] = c.x; mid[3 * e.j + 1] = c.y; mid[3 * e.j + 2] = c.z;
        }
    }

private:
    static constexpr int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {1, 2, 3, 2, 3, 3};
    std::vector<int32_t> first, in, of, el;
    std::vector<V3> off;
    std::unordered_map<uint64_t, int32_t> num;

    struct Loc {  // corners and offsets of the middle nodes
        V3 p[4], o[4][4];
        double six() const { return dot(cross(p[1] - p[0], p[2] - p[0]), p[3] - p[0]); }
        bool straight_ok() const { const double v = six(); return v > 0 && std::isfinite(v); }
        // The derivatives along side k at corner j, all that the coefficients are made of.
        void rows(V3 (*e)[3]) const {
            for (int j = 0; j < 4; ++j) for (int k = 1; k < 4; ++k) {
                V3 d = p[k] - p[0];
                if (j != k) d = d + 4. * o[j][k];
                if (j) d = d - 4. * o[j][0];
                e[j][k - 1] = d;
            }
        }
        // The coefficients over that of the straight tet, and what a step of the middle node of side 01 changes in them.
        void coefs(double* B, V3* G) const {
            V3 e[4][3], c[4][4], g[4][4][4]; double V[4][4][4];
            const double v6 = six();
            if (!(v6 > 0) || !std::isfinite(v6)) {  // flat or turned: no ratio to the straight tet; invalid, and no step changes it
                for (int i = 0; i < 20; ++i) { B[i] = -1.0; if (G) G[i] = {0, 0, 0}; }
                return;
            }
            rows(e);
            const double w = 1 / v6;
            for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) c[a][b] = w * cross(e[a][0], e[b][1]);
            for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) for (int d = 0; d < 4; ++d) V[a][b][d] = dot(c[a][b], e[d][2]);
            if (G) {
                V3 c12[4][4], c20[4][4];
                for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) { c12[a][b] = 4 * w * cross(e[a][1], e[b][2]); c20[a][b] = 4 * w * cross(e[a][2], e[b][0]); }
                for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) for (int d = 0; d < 4; ++d) {
                    V3 x{0, 0, 0};
                    if (a == 0) x = c12[b][d];
                    if (a == 1) x = x - c12[b][d];
                    if (b == 1) x = x - c20[d][a];
                    if (d == 1) x = x - 4. * c[a][b];
                    g[a][b][d] = x;
                }
            }
            int n = 0;
            auto put = [&](int k, const int (*q)[3]) {
                double s = 0; for (int i = 0; i < k; ++i) s += V[q[i][0]][q[i][1]][q[i][2]];
                B[n] = s / k;
                if (G) { V3 x{0, 0, 0}; for (int i = 0; i < k; ++i) x = x + g[q[i][0]][q[i][1]][q[i][2]]; G[n] = (1. / k) * x; }
                ++n;
            };
            for (int i = 0; i < 4; ++i) { const int q[1][3] = {{i, i, i}}; put(1, q); }
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) if (i != j) { const int q[3][3] = {{i, i, j}, {i, j, i}, {j, i, i}}; put(3, q); }
            for (int i = 0; i < 4; ++i) {
                const int a = (i + 1) & 3, b = (i + 2) & 3, d = (i + 3) & 3;
                const int q[6][3] = {{a, b, d}, {b, d, a}, {d, a, b}, {a, d, b}, {d, b, a}, {b, a, d}}; put(6, q);
            }
        }
        double least() const { double B[20]; coefs(B, nullptr); return *std::min_element(B, B + 20); }
    };

    int32_t side(int32_t a, int32_t b) const {
        if (a > b) std::swap(a, b);
        if (b >= ns) return -1;
        for (int32_t j = first[a]; j < first[a + 1]; ++j) if (ab[2 * j + 1] == b) return j;
        return -1;
    }
    int32_t edge(int32_t a, int32_t b) {
        if (a > b) std::swap(a, b);
        auto r = num.emplace((uint64_t)a << 32 | (uint32_t)b, (int32_t)E.size());
        if (r.second) {
            Edge e; e.a = a; e.b = b; e.j = side(a, b); e.t = 1; e.full = e.o = e.j < 0 ? V3{0, 0, 0} : off[e.j];
            E.push_back(std::move(e));
        }
        return r.first->second;
    }
    int32_t tet(int32_t t) {
        if (el[t] < 0) {
            Tet l; l.t = t;
            for (int i = 0; i < 6; ++i) l.e[i] = edge(C[4 * t + I[i]], C[4 * t + J[i]]);
            el[t] = (int32_t)L.size(); L.push_back(l);
            L.back().least = load(el[t], 0).least();
        }
        return el[t];
    }
    // The tet with its corners in an order that starts with side k and leaves it positive.
    Loc load(int32_t l, int k) const {
        static constexpr int W[6][4] = {{0, 1, 2, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {1, 2, 0, 3}, {1, 3, 2, 0}, {2, 3, 0, 1}};
        static constexpr int N[4][4] = {{-1, 0, 1, 2}, {0, -1, 3, 4}, {1, 3, -1, 5}, {2, 4, 5, -1}};
        const int* w = W[k]; Loc q;
        for (int i = 0; i < 4; ++i) {
            q.p[i] = at(C[4 * (int64_t)L[l].t + w[i]]);
            q.o[i][i] = {0, 0, 0};
            for (int j = i + 1; j < 4; ++j) q.o[i][j] = q.o[j][i] = E[L[l].e[N[w[i]][w[j]]]].o;
        }
        return q;
    }
    void around(int32_t e) {  // the tets around a side
        if (E[e].open) return;
        E[e].open = true;
        const int32_t a = E[e].a, b = E[e].b;
        std::vector<std::pair<int32_t, int8_t>> r;
        for (int32_t i = in[a]; i < in[a + 1]; ++i) {
            const int32_t* c = C + 4 * (int64_t)of[i];
            if (c[0] != b && c[1] != b && c[2] != b && c[3] != b) continue;
            const int32_t l = tet(of[i]);
            for (int8_t k = 0; k < 6; ++k) if (L[l].e[k] == e) r.push_back({l, k});
        }
        E[e].ring = std::move(r);
    }
    void wake(int32_t l) { for (int32_t e : L[l].e) E[e].look = true; }
    void relax(int rounds) {
        for (int r = 0; r < rounds; ++r) {
            bool any = false;
            for (size_t i = 0; i < L.size(); ++i) if (L[i].least < GOAL) for (int k = 0; k < 6; ++k) {
                const int32_t e = L[i].e[k];
                if (E[e].j >= 0 || !E[e].look) continue;
                around(e);
                E[e].look = false;
                any |= step(e);
            }
            if (!any) return;
        }
    }
    // One step of a Gauss-Newton method on the middle node of a side inside.
    bool step(int32_t e) {
        const auto& ring = E[e].ring;
        std::vector<Loc> q(ring.size()); std::vector<double> B(20 * ring.size()); std::vector<V3> G(B.size());
        double low = 1e300;
        for (size_t i = 0; i < ring.size(); ++i) { q[i] = load(ring[i].first, ring[i].second); q[i].coefs(&B[20 * i], &G[20 * i]); }
        for (double b : B) low = std::min(low, b);
        if (low >= GOAL) return false;
        const double z = low - 0.1 * (1 - low), lz = std::log(1 - z);
        double cost = 0, H[6] = {0, 0, 0, 0, 0, 0}; V3 g{0, 0, 0};
        for (size_t i = 0; i < B.size(); ++i) {
            const double b = B[i], x = 1 / (b - z), l = std::log(b - z) - lz, w = x * x + 1; const V3 d = G[i];
            cost += l * l + (b - 1) * (b - 1);
            g = g + (l * x + b - 1) * d;
            H[0] += w * d.x * d.x; H[1] += w * d.x * d.y; H[2] += w * d.x * d.z; H[3] += w * d.y * d.y; H[4] += w * d.y * d.z; H[5] += w * d.z * d.z;
        }
        const double s = 1e-9 * (H[0] + H[3] + H[5]);
        H[0] += s; H[3] += s; H[5] += s;
        const double c0 = H[3] * H[5] - H[4] * H[4], c1 = H[2] * H[4] - H[1] * H[5], c2 = H[1] * H[4] - H[2] * H[3], det = H[0] * c0 + H[1] * c1 + H[2] * c2;
        if (!(det > 0)) return false;
        const V3 d = (-1 / det) * V3{c0 * g.x + c1 * g.y + c2 * g.z, c1 * g.x + (H[0] * H[5] - H[2] * H[2]) * g.y + (H[1] * H[2] - H[0] * H[4]) * g.z,
                                    c2 * g.x + (H[1] * H[2] - H[0] * H[4]) * g.y + (H[0] * H[3] - H[1] * H[1]) * g.z};
        std::vector<double> least(ring.size());
        for (double a = 1; a > 0.05; a *= 0.5) {
            const V3 o = E[e].o + a * d; double now = 0;
            for (size_t i = 0; i < ring.size() && now < cost; ++i) {
                Loc p = q[i]; p.o[0][1] = p.o[1][0] = o;
                double b[20]; p.coefs(b, nullptr);
                least[i] = *std::min_element(b, b + 20);
                if (least[i] <= z) { now = 1e300; break; }
                for (double y : b) { const double l = std::log(y - z) - lz; now += l * l + (y - 1) * (y - 1); }
            }
            if (!(now < 0.999 * cost)) continue;
            E[e].o = o;
            for (size_t i = 0; i < ring.size(); ++i) { L[ring[i].first].least = least[i]; wake(ring[i].first); }
            return true;
        }
        return false;
    }
};

}  // namespace fms
