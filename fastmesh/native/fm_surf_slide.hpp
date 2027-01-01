// After the volume is filled: the worst tets often stand on points inside flat faces, which the volume mesher may not move. Those
// points slide in their plane, points of straight edges between two flat faces along the edge, and the inner points of the same
// tets follow, each by a pattern search on the sum of 1 / quality^2 of the tets around it, none of which may get worse than the
// worst was. No triangle changes its corners and no point leaves its face.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "fm_surf_geom.hpp"

namespace fms {

struct Slide {
    int64_t n, m, nt, ns, nm;  // points, tets, triangles; the first ns points are the surface's; midside nodes
    double* X; const int32_t *C, *T, *dim, *ab; double* mid;
    V3 at(int64_t i) const { return {X[3 * i], X[3 * i + 1], X[3 * i + 2]}; }
    // 1 / quality^2 of a tet, with quality 1 for the regular one and 0 for a flat one; 1e300 when flat or turned over
    static double badness(const V3& a, const V3& b, const V3& c, const V3& d) {
        const V3 u = b - a, v = c - a, w = d - a, r = c - b, s = d - b, t = d - c;
        const double x = dot(cross(u, v), w), l = (dot(u, u) + dot(v, v) + dot(w, w) + dot(r, r) + dot(s, s) + dot(t, t)) / 6;
        return x > 1e-9 * l * std::sqrt(l) ? l * l * l / (2 * x * x) : 1e300;
    }
    double badness(int64_t e) const { return badness(at(C[4 * e]), at(C[4 * e + 1]), at(C[4 * e + 2]), at(C[4 * e + 3])); }

    // Goes through the points of the tets under `lim` and returns how many steps were made; the midside nodes follow.
    int64_t run(double lim, int rounds) {
        const double most = 1 / (lim * lim);
        std::vector<int32_t> id(n, -1), pt;
        std::vector<char> bent(ns, 0), moved(ns, 0);  // bent: a side that is not straight, so the face or edge is not either
        for (int64_t j = 0; j < nm; ++j) {
            const V3 a = at(ab[2 * j]), b = at(ab[2 * j + 1]), c{mid[3 * j], mid[3 * j + 1], mid[3 * j + 2]};
            if (dist(c, 0.5 * (a + b)) > 1e-8 * dist(a, b)) bent[ab[2 * j]] = bent[ab[2 * j + 1]] = 1;
        }
        for (int64_t e = 0; e < m; ++e) if (badness(e) > most) for (int k = 0; k < 4; ++k) {
            const int32_t i = C[4 * e + k];
            if (id[i] < 0 && (i >= ns || (dim[i] > 0 && !bent[i]))) { id[i] = 0; pt.push_back(i); }
        }
        std::sort(pt.begin(), pt.end());
        for (size_t k = 0; k < pt.size(); ++k) id[pt[k]] = (int32_t)k;
        std::vector<std::vector<V3>> way(pt.size());
        ways(pt, id, way);
        std::vector<int32_t> off(pt.size() + 1, 0), use;
        for (int64_t j = 0; j < 4 * m; ++j) if (id[C[j]] >= 0) ++off[id[C[j]] + 1];
        for (size_t k = 0; k < pt.size(); ++k) off[k + 1] += off[k];
        use.resize(off.back());
        { std::vector<int32_t> cur(off.begin(), off.end() - 1); for (int64_t j = 0; j < 4 * m; ++j) if (id[C[j]] >= 0) use[cur[id[C[j]]]++] = (int32_t)j; }
        int64_t count = 0;
        std::vector<char> look(pt.size(), 1);  // only again where a point around went elsewhere
        for (int r = 0; r < rounds; ++r) for (size_t k = 0; k < pt.size(); ++k) if (look[k]) {
            look[k] = 0;
            if (way[k].empty() || !step(pt[k], way[k], &use[off[k]], off[k + 1] - off[k], most)) continue;
            ++count;
            if (pt[k] < ns) moved[pt[k]] = 1;
            for (int32_t j = off[k]; j < off[k + 1]; ++j) for (int a = 0; a < 4; ++a) if (const int32_t i = id[C[(use[j] & ~3) + a]]; i >= 0) look[i] = 1;
        }
        for (int64_t j = 0; j < nm; ++j) if (moved[ab[2 * j]] || moved[ab[2 * j + 1]]) {
            const V3 c = 0.5 * (at(ab[2 * j]) + at(ab[2 * j + 1]));
            mid[3 * j] = c.x; mid[3 * j + 1] = c.y; mid[3 * j + 2] = c.z;
        }
        return count;
    }

private:
    // The directions a point may go: any inside, those of the plane in a flat face, those of the line between two flat faces.
    void ways(const std::vector<int32_t>& pt, const std::vector<int32_t>& id, std::vector<std::vector<V3>>& way) const {
        std::vector<std::array<V3, 2>> nor(pt.size());
        std::vector<int> cnt(pt.size(), 0);
        for (int64_t t = 0; t < nt; ++t) {
            V3 u{0, 0, 0}; bool have = false;
            for (int k = 0; k < 3; ++k) {
                const int32_t i = id[T[3 * t + k]];
                if (i < 0 || cnt[i] > 2) continue;
                if (!have) { u = cross(at(T[3 * t + 1]) - at(T[3 * t]), at(T[3 * t + 2]) - at(T[3 * t])); u = unit(u); have = true; }
                bool old = false;
                for (int j = 0; j < cnt[i] && !old; ++j) old = norm(cross(nor[i][j], u)) < 1e-7;
                if (old) continue;
                if (cnt[i] < 2) nor[i][cnt[i]] = u;
                ++cnt[i];
            }
        }
        for (size_t k = 0; k < pt.size(); ++k) {
            auto& w = way[k];
            if (pt[k] >= ns) {
                for (int a = -1; a <= 1; ++a) for (int b = -1; b <= 1; ++b) for (int c = -1; c <= 1; ++c) if (a || b || c) w.push_back(unit({(double)a, (double)b, (double)c}));
            } else if (dim[pt[k]] == 2 && cnt[k] == 1) {
                const V3 z = nor[k][0], e = std::fabs(z.x) < 0.6 ? V3{1, 0, 0} : V3{0, 1, 0};
                const V3 x = unit(cross(z, e)), y = cross(z, x);
                for (int a = 0; a < 8; ++a) w.push_back(std::cos(a * PI / 4) * x + std::sin(a * PI / 4) * y);
            } else if (dim[pt[k]] == 1 && cnt[k] == 2) {
                const V3 x = unit(cross(nor[k][0], nor[k][1]));
                w = {x, -1. * x};
            }
        }
    }
    // How bad the tets around a point are when it stands at p, as a sum, so that the worst counts most but the others are not
    // given away for it; stops as soon as it is not under `best` or one tet gets worse than `most`.
    double cost(const V3& p, const int32_t* use, int n, double best, double most) const {
        double s = 0;
        for (int j = 0; j < n && s < best; ++j) {
            const int32_t* c = C + (use[j] & ~3);
            V3 v[4];
            for (int k = 0; k < 4; ++k) v[k] = k == (use[j] & 3) ? p : at(c[k]);
            const double b = badness(v[0], v[1], v[2], v[3]);
            if (b > most) return 1e300;
            s += b;
        }
        return s;
    }
    bool step(int32_t i, const std::vector<V3>& way, const int32_t* use, int n, double most) {
        V3 p = at(i);
        double worst = 0, l = 0, best = 0;
        for (int j = 0; j < n; ++j) {
            const double b = badness(use[j] / 4);
            worst = std::max(worst, b); best += b;
            for (int k = 0; k < 4; ++k) l = std::max(l, dist(p, at(C[(use[j] & ~3) + k])));
        }
        if (worst <= most || worst >= 1e300) return false;
        const double old = best;
        for (double s = 0.25 * l; s > 0.01 * l; s *= 0.5) for (int again = 0; again < 3; ++again) {
            V3 to = p;
            const double was = best;
            for (auto& d : way) { const V3 q = p + s * d; const double w = cost(q, use, n, best, worst); if (w < best) { best = w; to = q; } }
            if (best == was) break;
            p = to;
        }
        if (best > 0.99 * old) return false;
        X[3 * i] = p.x; X[3 * i + 1] = p.y; X[3 * i + 2] = p.z;
        return true;
    }
};

}  // namespace fms
