// Fast native 2D planar constrained Delaunay mesher + conformal 3-tet prism sweeper.
// Zero external dependencies (C++17 standard library only), Windows + Linux, 100% repeatable.
// Built with -ffp-contract=off (build.py): the mesh does not depend on what the compiler puts inline.

#include "fm_export.h"
#include "fm_surf_pool.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#define FM_API __declspec(dllexport)
#else
#define FM_API __attribute__((visibility("default")))
#endif

namespace {

static constexpr double SQRT3 = 1.7320508075688772935274463415059;

template <typename Fn>
inline void sw_parallel_for(int64_t n, int64_t min_par, const Fn& fn) {
    if (n <= 0) return;
    fms::Pool& pool = fms::Pool::get();
    const int nt = (n >= min_par) ? pool.threads() : 1;
    pool.each(nt, [&](int t) {
        const int64_t lo = (n * t) / nt;
        const int64_t hi = (n * (t + 1)) / nt;
        if (lo < hi) fn(lo, hi);
    });
}

struct Pt2 {
    double x, y;
};

struct Tri2 {
    int32_t v[3];
    int32_t nb[3];          // neighbor across edge opposite v[e], i.e. (v[(e+1)%3], v[(e+2)%3])
    uint8_t con[3];         // 1 if edge e is a constrained boundary segment
    uint8_t alive;
    uint32_t gen;
};

// Filtered orient2d: double, with a long double fallback near zero (80-bit with g++, not exact)
inline double orient2d(const Pt2& a, const Pt2& b, const Pt2& c) {
    const double bx = b.x - a.x, by = b.y - a.y;
    const double cx = c.x - a.x, cy = c.y - a.y;
    const double p1 = bx * cy, p2 = by * cx;
    const double det = p1 - p2;
    const double err = 1e-12 * (std::abs(p1) + std::abs(p2)) + 1e-18;
    if (det > err || det < -err) return det;
    const long double lbx = static_cast<long double>(b.x) - static_cast<long double>(a.x);
    const long double lby = static_cast<long double>(b.y) - static_cast<long double>(a.y);
    const long double lcx = static_cast<long double>(c.x) - static_cast<long double>(a.x);
    const long double lcy = static_cast<long double>(c.y) - static_cast<long double>(a.y);
    return static_cast<double>(lbx * lcy - lby * lcx);
}

// Double-filtered incircle: positive if d lies strictly inside circumcircle of CCW (a, b, c)
inline double incircle(const Pt2& a, const Pt2& b, const Pt2& c, const Pt2& d) {
    const double adx = a.x - d.x, ady = a.y - d.y;
    const double bdx = b.x - d.x, bdy = b.y - d.y;
    const double cdx = c.x - d.x, cdy = c.y - d.y;
    const double ab1 = adx * bdy, ab2 = bdx * ady;
    const double bc1 = bdx * cdy, bc2 = cdx * bdy;
    const double ca1 = cdx * ady, ca2 = adx * cdy;
    const double alift = adx * adx + ady * ady;
    const double blift = bdx * bdx + bdy * bdy;
    const double clift = cdx * cdx + cdy * cdy;
    const double det = alift * (bc1 - bc2) + blift * (ca1 - ca2) + clift * (ab1 - ab2);
    const double err = 1e-11 * (
        alift * (std::abs(bc1) + std::abs(bc2)) +
        blift * (std::abs(ca1) + std::abs(ca2)) +
        clift * (std::abs(ab1) + std::abs(ab2))
    ) + 1e-18;
    if (det > err || det < -err) return det;
    const long double ladx = static_cast<long double>(a.x) - static_cast<long double>(d.x);
    const long double lady = static_cast<long double>(a.y) - static_cast<long double>(d.y);
    const long double lbdx = static_cast<long double>(b.x) - static_cast<long double>(d.x);
    const long double lbdy = static_cast<long double>(b.y) - static_cast<long double>(d.y);
    const long double lcdx = static_cast<long double>(c.x) - static_cast<long double>(d.x);
    const long double lcdy = static_cast<long double>(c.y) - static_cast<long double>(d.y);
    const long double lab = ladx * lbdy - lbdx * lady;
    const long double lbc = lbdx * lcdy - lcdx * lbdy;
    const long double lca = lcdx * lady - ladx * lcdy;
    const long double lal = ladx * ladx + lady * lady;
    const long double lbl = lbdx * lbdx + lbdy * lbdy;
    const long double lcl = lcdx * lcdx + lcdy * lcdy;
    return static_cast<double>(lal * lbc + lbl * lca + lcl * lab);
}

inline double tri_quality_2d(const Pt2& a, const Pt2& b, const Pt2& c) {
    const double abx = b.x - a.x, aby = b.y - a.y;
    const double bcx = c.x - b.x, bcy = c.y - b.y;
    const double cax = a.x - c.x, cay = a.y - c.y;
    const double area2 = abx * (c.y - a.y) - aby * (c.x - a.x);
    const double s2 = (abx * abx + aby * aby) + (bcx * bcx + bcy * bcy) + (cax * cax + cay * cay);
    return (s2 > 1e-30) ? (2.0 * SQRT3 * area2 / s2) : 0.0;
}

inline uint64_t edge_key_dir(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

inline uint64_t edge_key_undir(int32_t a, int32_t b) {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

struct Mesher2D {
    std::vector<Pt2> pts;      // normalized coordinates (0,1,2 = super-triangle)
    std::vector<double> hv;    // normalized target spacing per vertex
    std::vector<Tri2> tris;
    std::vector<int32_t> vtri; // one alive triangle containing vertex v
    int32_t n_bnd = 0;
    double cx = 0.0, cy = 0.0, scale = 1.0, inv_scale = 1.0;
    double h_max = 0.1, h_min = 0.005;
    int32_t last_tri = 0;
    std::vector<std::pair<int32_t, int>> stk_buf;
    std::vector<int32_t> fan_q;

    int32_t add_tri(int32_t v0, int32_t v1, int32_t v2) {
        const int32_t id = static_cast<int32_t>(tris.size());
        tris.push_back({{v0, v1, v2}, {-1, -1, -1}, {0, 0, 0}, 1, 1});
        vtri[v0] = id;
        vtri[v1] = id;
        vtri[v2] = id;
        return id;
    }

    int find_opp_edge(int32_t t, int32_t nb_t) const {
        const auto& T = tris[t];
        for (int e = 0; e < 3; ++e) {
            if (T.nb[e] == nb_t) return e;
        }
        return -1;
    }

    void replace_nb(int32_t t, int32_t old_nb, int32_t new_nb) {
        if (t < 0) return;
        auto& T = tris[t];
        for (int e = 0; e < 3; ++e) {
            if (T.nb[e] == old_nb) {
                T.nb[e] = new_nb;
                return;
            }
        }
    }

    void link(int32_t t1, int e1, int32_t t2, int e2, uint8_t con_flag) {
        tris[t1].nb[e1] = t2;
        tris[t1].con[e1] = con_flag;
        if (t2 >= 0) {
            tris[t2].nb[e2] = t1;
            tris[t2].con[e2] = con_flag;
        }
    }

    // Walk from start_t toward p. If stop_at_con=true, never cross a constrained edge.
    // Returns (t_hit, on_edge_idx_or_-1), or (-1, -1) if blocked/outside.
    std::pair<int32_t, int> locate(const Pt2& p, int32_t start_t, bool stop_at_con) {
        int32_t cur = start_t;
        if (cur < 0 || cur >= static_cast<int32_t>(tris.size()) || !tris[cur].alive) {
            cur = -1;
            for (int32_t i = static_cast<int32_t>(tris.size()) - 1; i >= 0; --i) {
                if (tris[i].alive) { cur = i; break; }
            }
            if (cur < 0) return {-1, -1};
        }
        const int max_steps = static_cast<int>(tris.size()) + 16;
        for (int step = 0; step < max_steps; ++step) {
            const auto& T = tris[cur];
            double o[3];
            o[0] = orient2d(pts[T.v[1]], pts[T.v[2]], p);
            o[1] = orient2d(pts[T.v[2]], pts[T.v[0]], p);
            o[2] = orient2d(pts[T.v[0]], pts[T.v[1]], p);

            // Find most negative orientation
            int neg_e = -1;
            double min_o = -1e-16;
            for (int e = 0; e < 3; ++e) {
                if (o[e] < min_o) {
                    min_o = o[e];
                    neg_e = e;
                }
            }
            if (neg_e >= 0) {
                if (stop_at_con && T.con[neg_e]) return {-1, -1};
                int32_t nxt = T.nb[neg_e];
                if (nxt < 0 || !tris[nxt].alive) return {-1, -1};
                cur = nxt;
                continue;
            }
            // Inside or on an edge
            int on_e = -1;
            double abs_min = 1e-14;
            for (int e = 0; e < 3; ++e) {
                const double ao = o[e] < 0.0 ? -o[e] : o[e];
                if (ao <= abs_min) {
                    abs_min = ao;
                    on_e = e;
                }
            }
            last_tri = cur;
            return {cur, on_e};
        }
        // Fallback linear scan (only if walk looped due to tiny numerical tie)
        for (int32_t i = 0; i < static_cast<int32_t>(tris.size()); ++i) {
            if (!tris[i].alive) continue;
            const auto& T = tris[i];
            const double o0 = orient2d(pts[T.v[1]], pts[T.v[2]], p);
            const double o1 = orient2d(pts[T.v[2]], pts[T.v[0]], p);
            const double o2 = orient2d(pts[T.v[0]], pts[T.v[1]], p);
            if (o0 >= -1e-15 && o1 >= -1e-15 && o2 >= -1e-15) {
                int on_e = -1;
                if (std::abs(o0) <= 1e-14) on_e = 0;
                else if (std::abs(o1) <= 1e-14) on_e = 1;
                else if (std::abs(o2) <= 1e-14) on_e = 2;
                last_tri = i;
                return {i, on_e};
            }
        }
        return {-1, -1};
    }

    // Flip non-constrained edge e1 of t1 with neighbor t2 = tris[t1].nb[e1].
    // Returns true if flipped. Does NOT check incircle; caller checks convexity/incircle.
    bool flip_edge(int32_t t1, int e1, std::vector<int32_t>* touched = nullptr) {
        if (t1 < 0 || !tris[t1].alive || tris[t1].con[e1]) return false;
        const int32_t t2 = tris[t1].nb[e1];
        if (t2 < 0 || !tris[t2].alive) return false;
        const int e2 = find_opp_edge(t2, t1);
        if (e2 < 0 || tris[t2].con[e2]) return false;

        // Shared edge is (a, b) in t1's CCW order, (b, a) in t2's CCW order
        const int32_t c = tris[t1].v[e1];
        const int32_t a = tris[t1].v[(e1 + 1) % 3];
        const int32_t b = tris[t1].v[(e1 + 2) % 3];
        const int32_t d = tris[t2].v[e2];

        // Strict convexity check for new triangles (c, a, d) and (d, b, c)
        if (orient2d(pts[c], pts[a], pts[d]) <= 1e-18) return false;
        if (orient2d(pts[d], pts[b], pts[c]) <= 1e-18) return false;

        // Outer neighbors and constraint flags before modifying
        const int32_t n_bc = tris[t1].nb[(e1 + 1) % 3];
        const uint8_t c_bc = tris[t1].con[(e1 + 1) % 3];
        const int32_t n_ca = tris[t1].nb[(e1 + 2) % 3];
        const uint8_t c_ca = tris[t1].con[(e1 + 2) % 3];

        const int32_t n_ad = tris[t2].nb[(e2 + 1) % 3];
        const uint8_t c_ad = tris[t2].con[(e2 + 1) % 3];
        const int32_t n_db = tris[t2].nb[(e2 + 2) % 3];
        const uint8_t c_db = tris[t2].con[(e2 + 2) % 3];

        // New t1 = (c, a, d): edge 0=(a,d) nb n_ad, edge 1=(d,c) nb t2, edge 2=(c,a) nb n_ca
        tris[t1].v[0] = c; tris[t1].v[1] = a; tris[t1].v[2] = d;
        tris[t1].nb[0] = n_ad; tris[t1].con[0] = c_ad;
        tris[t1].nb[1] = t2;   tris[t1].con[1] = 0;
        tris[t1].nb[2] = n_ca; tris[t1].con[2] = c_ca;
        ++tris[t1].gen;

        // New t2 = (d, b, c): edge 0=(b,c) nb n_bc, edge 1=(c,d) nb t1, edge 2=(d,b) nb n_db
        tris[t2].v[0] = d; tris[t2].v[1] = b; tris[t2].v[2] = c;
        tris[t2].nb[0] = n_bc; tris[t2].con[0] = c_bc;
        tris[t2].nb[1] = t1;   tris[t2].con[1] = 0;
        tris[t2].nb[2] = n_db; tris[t2].con[2] = c_db;
        ++tris[t2].gen;

        replace_nb(n_ad, t2, t1);
        replace_nb(n_bc, t1, t2);
        vtri[a] = t1; vtri[b] = t2; vtri[c] = t1; vtri[d] = t2;
        if (touched) {
            touched->push_back(t1);
            touched->push_back(t2);
        }
        return true;
    }

    // Legalize edges on stack (each entry is (t, e) where opposite vertex is new point or recently flipped)
    void legalize_stack(std::vector<std::pair<int32_t, int>>& stk, std::vector<int32_t>* touched = nullptr) {
        int iter = 0;
        const int max_iter = 2000;
        while (!stk.empty() && iter++ < max_iter) {
            auto [t1, e1] = stk.back();
            stk.pop_back();
            if (t1 < 0 || !tris[t1].alive || tris[t1].con[e1]) continue;
            const int32_t t2 = tris[t1].nb[e1];
            if (t2 < 0 || !tris[t2].alive) continue;
            const int e2 = find_opp_edge(t2, t1);
            if (e2 < 0 || tris[t2].con[e2]) continue;
            const int32_t d = tris[t2].v[e2];
            if (incircle(pts[tris[t1].v[0]], pts[tris[t1].v[1]], pts[tris[t1].v[2]], pts[d]) > 1e-18) {
                if (flip_edge(t1, e1, touched)) {
                    // In new t1=(c,a,d), edge 0=(a,d) opposite c; in new t2=(d,b,c), edge 2=(d,b) opposite c
                    stk.push_back({t1, 0});
                    stk.push_back({t2, 2});
                }
            }
        }
    }

    // Insert vertex vid (already in pts/hv/vtri) into t_hit (strictly inside if on_e < 0, else on edge on_e)
    bool insert_vertex(int32_t vid, int32_t t_hit, int on_e, std::vector<int32_t>* touched = nullptr) {
        auto& stk = stk_buf;
        stk.clear();

        if (on_e >= 0 && !tris[t_hit].con[on_e] && tris[t_hit].nb[on_e] >= 0 && tris[tris[t_hit].nb[on_e]].alive) {
            // Split 2 triangles sharing edge on_e into 4 triangles
            const int32_t t1 = t_hit;
            const int e1 = on_e;
            const int32_t t2 = tris[t1].nb[e1];
            const int e2 = find_opp_edge(t2, t1);
            if (e2 < 0) return false;

            const int32_t c = tris[t1].v[e1];
            const int32_t a = tris[t1].v[(e1 + 1) % 3];
            const int32_t b = tris[t1].v[(e1 + 2) % 3];
            const int32_t d = tris[t2].v[e2];

            if (orient2d(pts[vid], pts[b], pts[c]) <= 1e-18 ||
                orient2d(pts[vid], pts[c], pts[a]) <= 1e-18 ||
                orient2d(pts[vid], pts[a], pts[d]) <= 1e-18 ||
                orient2d(pts[vid], pts[d], pts[b]) <= 1e-18) {
                return false;
            }

            const int32_t n_bc = tris[t1].nb[(e1 + 1) % 3]; const uint8_t c_bc = tris[t1].con[(e1 + 1) % 3];
            const int32_t n_ca = tris[t1].nb[(e1 + 2) % 3]; const uint8_t c_ca = tris[t1].con[(e1 + 2) % 3];
            const int32_t n_ad = tris[t2].nb[(e2 + 1) % 3]; const uint8_t c_ad = tris[t2].con[(e2 + 1) % 3];
            const int32_t n_db = tris[t2].nb[(e2 + 2) % 3]; const uint8_t c_db = tris[t2].con[(e2 + 2) % 3];

            const int32_t t3 = add_tri(vid, c, a);
            const int32_t t4 = add_tri(vid, d, b);

            // Reuse t1 = (vid, b, c), t2 = (vid, a, d)
            tris[t1].v[0] = vid; tris[t1].v[1] = b; tris[t1].v[2] = c; ++tris[t1].gen;
            tris[t2].v[0] = vid; tris[t2].v[1] = a; tris[t2].v[2] = d; ++tris[t2].gen;

            // External links (edge 0 is always opposite vid!)
            tris[t1].nb[0] = n_bc; tris[t1].con[0] = c_bc;
            tris[t3].nb[0] = n_ca; tris[t3].con[0] = c_ca;
            tris[t2].nb[0] = n_ad; tris[t2].con[0] = c_ad;
            tris[t4].nb[0] = n_db; tris[t4].con[0] = c_db;
            replace_nb(n_ca, t1, t3);
            replace_nb(n_db, t2, t4);

            // Internal spokes around vid: t1=(vid,b,c), t3=(vid,c,a), t2=(vid,a,d), t4=(vid,d,b)
            tris[t1].nb[1] = t3; tris[t1].con[1] = 0;  // edge (c, vid)
            tris[t1].nb[2] = t4; tris[t1].con[2] = 0;  // edge (vid, b)
            tris[t3].nb[1] = t2; tris[t3].con[1] = 0;  // edge (a, vid)
            tris[t3].nb[2] = t1; tris[t3].con[2] = 0;  // edge (vid, c)
            tris[t2].nb[1] = t4; tris[t2].con[1] = 0;  // edge (d, vid)
            tris[t2].nb[2] = t3; tris[t2].con[2] = 0;  // edge (vid, a)
            tris[t4].nb[1] = t1; tris[t4].con[1] = 0;  // edge (b, vid)
            tris[t4].nb[2] = t2; tris[t4].con[2] = 0;  // edge (vid, d)

            vtri[vid] = t1; vtri[b] = t1; vtri[c] = t1; vtri[a] = t3; vtri[d] = t2;
            if (touched) {
                touched->push_back(t1); touched->push_back(t2);
                touched->push_back(t3); touched->push_back(t4);
            }
            stk.push_back({t1, 0}); stk.push_back({t2, 0});
            stk.push_back({t3, 0}); stk.push_back({t4, 0});
            legalize_stack(stk, touched);
            return true;
        }

        // Split 1 triangle t_hit into 3 triangles
        const int32_t v0 = tris[t_hit].v[0];
        const int32_t v1 = tris[t_hit].v[1];
        const int32_t v2 = tris[t_hit].v[2];
        if (orient2d(pts[vid], pts[v1], pts[v2]) <= 1e-18 ||
            orient2d(pts[vid], pts[v2], pts[v0]) <= 1e-18 ||
            orient2d(pts[vid], pts[v0], pts[v1]) <= 1e-18) {
            return false;
        }

        const int32_t n0 = tris[t_hit].nb[0]; const uint8_t c0 = tris[t_hit].con[0];
        const int32_t n1 = tris[t_hit].nb[1]; const uint8_t c1 = tris[t_hit].con[1];
        const int32_t n2 = tris[t_hit].nb[2]; const uint8_t c2 = tris[t_hit].con[2];

        const int32_t t1 = add_tri(vid, v2, v0);
        const int32_t t2 = add_tri(vid, v0, v1);

        // Reuse t_hit = (vid, v1, v2)
        tris[t_hit].v[0] = vid; tris[t_hit].v[1] = v1; tris[t_hit].v[2] = v2; ++tris[t_hit].gen;

        tris[t_hit].nb[0] = n0; tris[t_hit].con[0] = c0;
        tris[t1].nb[0] = n1;    tris[t1].con[0] = c1;
        tris[t2].nb[0] = n2;    tris[t2].con[0] = c2;
        replace_nb(n1, t_hit, t1);
        replace_nb(n2, t_hit, t2);

        tris[t_hit].nb[1] = t1; tris[t_hit].con[1] = 0;
        tris[t_hit].nb[2] = t2; tris[t_hit].con[2] = 0;
        tris[t1].nb[1] = t2;    tris[t1].con[1] = 0;
        tris[t1].nb[2] = t_hit; tris[t1].con[2] = 0;
        tris[t2].nb[1] = t_hit; tris[t2].con[1] = 0;
        tris[t2].nb[2] = t1;    tris[t2].con[2] = 0;

        vtri[vid] = t_hit; vtri[v1] = t_hit; vtri[v2] = t_hit; vtri[v0] = t1;
        if (touched) {
            touched->push_back(t_hit); touched->push_back(t1); touched->push_back(t2);
        }
        stk.push_back({t_hit, 0}); stk.push_back({t1, 0}); stk.push_back({t2, 0});
        legalize_stack(stk, touched);
        return true;
    }

    // Check if directed/undirected edge (a, b) exists in triangulation; if so return (t, e) with (a,b) or (b,a)
    std::pair<int32_t, int> find_edge_any(int32_t a, int32_t b) {
        int32_t start = vtri[a];
        if (start >= 0 && tris[start].alive) {
            // Fan around a (BFS over triangles containing a)
            auto& q = fan_q;
            q.clear();
            q.push_back(start);
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int32_t t = q[qi];
                const auto& T = tris[t];
                for (int e = 0; e < 3; ++e) {
                    const int32_t u = T.v[(e + 1) % 3], w = T.v[(e + 2) % 3];
                    if ((u == a && w == b) || (u == b && w == a)) return {t, e};
                }
                for (int e = 0; e < 3; ++e) {
                    if (T.v[e] == a) continue;
                    int32_t nb = T.nb[e];
                    if (nb >= 0 && tris[nb].alive && std::find(q.begin(), q.end(), nb) == q.end()) {
                        q.push_back(nb);
                    }
                }
            }
        }
        // Fallback linear scan
        for (int32_t t = 0; t < static_cast<int32_t>(tris.size()); ++t) {
            if (!tris[t].alive) continue;
            const auto& T = tris[t];
            for (int e = 0; e < 3; ++e) {
                const int32_t u = T.v[(e + 1) % 3], w = T.v[(e + 2) % 3];
                if ((u == a && w == b) || (u == b && w == a)) return {t, e};
            }
        }
        return {-1, -1};
    }

    static bool segs_strictly_cross(const Pt2& a, const Pt2& b, const Pt2& c, const Pt2& d) {
        const double o1 = orient2d(a, b, c);
        const double o2 = orient2d(a, b, d);
        if ((o1 >= -1e-18 && o2 >= -1e-18) || (o1 <= 1e-18 && o2 <= 1e-18)) return false;
        const double o3 = orient2d(c, d, a);
        const double o4 = orient2d(c, d, b);
        if ((o3 >= -1e-18 && o4 >= -1e-18) || (o3 <= 1e-18 && o4 <= 1e-18)) return false;
        return true;
    }

    // Sloan constraint recovery for segment (va, vb)
    bool recover_segment(int32_t va, int32_t vb) {
        auto hit = find_edge_any(va, vb);
        if (hit.first >= 0) {
            tris[hit.first].con[hit.second] = 1;
            const int32_t nb = tris[hit.first].nb[hit.second];
            if (nb >= 0) {
                const int en = find_opp_edge(nb, hit.first);
                if (en >= 0) tris[nb].con[en] = 1;
            }
            return true;
        }

        // Collect crossing edges by walking from va toward vb
        std::vector<std::pair<int32_t, int32_t>> cross_q;
        int32_t cur_t = -1;
        int cur_e = -1;
        // Find triangle touching va whose opposite edge crosses (va, vb)
        for (int32_t t = 0; t < static_cast<int32_t>(tris.size()); ++t) {
            if (!tris[t].alive) continue;
            const auto& T = tris[t];
            for (int e = 0; e < 3; ++e) {
                if (T.v[e] == va) {
                    const int32_t u = T.v[(e + 1) % 3], w = T.v[(e + 2) % 3];
                    if (u != vb && w != vb && segs_strictly_cross(pts[va], pts[vb], pts[u], pts[w])) {
                        cur_t = t;
                        cur_e = e;
                        cross_q.push_back({u, w});
                        break;
                    }
                }
            }
            if (cur_t >= 0) break;
        }
        if (cur_t < 0) return false;

        int guard = 0;
        while (guard++ < static_cast<int>(tris.size()) + 16) {
            const int32_t nxt = tris[cur_t].nb[cur_e];
            if (nxt < 0 || !tris[nxt].alive) break;
            const int en = find_opp_edge(nxt, cur_t);
            if (en < 0) break;
            const int32_t opp_v = tris[nxt].v[en];
            if (opp_v == vb) break;
            // Check which of the other 2 edges of nxt crosses (va, vb)
            int next_e = -1;
            for (int k = 1; k <= 2; ++k) {
                const int ek = (en + k) % 3;
                const int32_t u = tris[nxt].v[(ek + 1) % 3], w = tris[nxt].v[(ek + 2) % 3];
                if (segs_strictly_cross(pts[va], pts[vb], pts[u], pts[w])) {
                    next_e = ek;
                    cross_q.push_back({u, w});
                    break;
                }
            }
            if (next_e < 0) break;
            cur_t = nxt;
            cur_e = next_e;
        }

        std::vector<std::pair<int32_t, int32_t>> created;
        size_t q_head = 0;
        int flip_guard = static_cast<int>(cross_q.size()) * 16 + 64;
        while (q_head < cross_q.size() && flip_guard-- > 0) {
            auto [u, w] = cross_q[q_head++];
            auto he = find_edge_any(u, w);
            if (he.first < 0) continue;
            const int32_t t1 = he.first;
            const int e1 = he.second;
            const int32_t t2 = tris[t1].nb[e1];
            if (t2 < 0 || tris[t1].con[e1]) continue;
            const int e2 = find_opp_edge(t2, t1);
            if (e2 < 0) continue;
            const int32_t c = tris[t1].v[e1];
            const int32_t d = tris[t2].v[e2];
            if (!flip_edge(t1, e1)) {
                cross_q.push_back({u, w});  // not convex yet, retry after other flips
                continue;
            }
            if (c != va && c != vb && d != va && d != vb && segs_strictly_cross(pts[va], pts[vb], pts[c], pts[d])) {
                cross_q.push_back({c, d});
            } else {
                created.push_back({c, d});
            }
        }

        // Mark (va, vb) constrained
        hit = find_edge_any(va, vb);
        if (hit.first < 0) return false;
        tris[hit.first].con[hit.second] = 1;
        const int32_t nb = tris[hit.first].nb[hit.second];
        if (nb >= 0) {
            const int en = find_opp_edge(nb, hit.first);
            if (en >= 0) tris[nb].con[en] = 1;
        }

        // Restore Delaunay on newly flipped non-constrained edges
        std::vector<std::pair<int32_t, int>> stk;
        for (auto [c, d] : created) {
            if ((c == va && d == vb) || (c == vb && d == va)) continue;
            auto he = find_edge_any(c, d);
            if (he.first >= 0 && !tris[he.first].con[he.second]) {
                stk.push_back(he);
            }
        }
        legalize_stack(stk);
        return true;
    }

    double tri_bad_score(int32_t t, double& out_R, double& out_Lmin, double& out_htri, int& out_short_e) const {
        const auto& T = tris[t];
        const Pt2& p0 = pts[T.v[0]];
        const Pt2& p1 = pts[T.v[1]];
        const Pt2& p2 = pts[T.v[2]];
        const double d0x = p2.x - p1.x, d0y = p2.y - p1.y;
        const double d1x = p0.x - p2.x, d1y = p0.y - p2.y;
        const double d2x = p1.x - p0.x, d2y = p1.y - p0.y;
        const double l0_2 = d0x * d0x + d0y * d0y;
        const double l1_2 = d1x * d1x + d1y * d1y;
        const double l2_2 = d2x * d2x + d2y * d2y;
        const double area2 = d2x * (-d1y) - d2y * (-d1x);
        if (area2 <= 1e-24) {
            out_R = 1e9; out_Lmin = 1e-12; out_htri = h_min; out_short_e = 0;
            return 0.0;
        }
        double lmin2 = l0_2; out_short_e = 0;
        if (l1_2 < lmin2) { lmin2 = l1_2; out_short_e = 1; }
        if (l2_2 < lmin2) { lmin2 = l2_2; out_short_e = 2; }
        const double R2 = (l0_2 * l1_2 * l2_2) / (4.0 * area2 * area2);
        out_htri = std::min(h_max, (hv[T.v[0]] + hv[T.v[1]] + hv[T.v[2]]) * (1.0 / 3.0));
        const double rh_lim = 0.79 * out_htri;
        const bool size_bad = (R2 > rh_lim * rh_lim);
        const bool shape_bad = (R2 > (1.38 * 1.38) * lmin2) &&
                               (R2 > (0.55 * 0.55) * out_htri * out_htri) &&
                               (lmin2 > (0.50 * 0.50) * h_min * h_min);
        if (!size_bad && !shape_bad) return 0.0;
        out_R = std::sqrt(R2);
        out_Lmin = std::sqrt(lmin2);
        double sc = out_R / rh_lim;
        if (shape_bad) {
            const double rl = out_R / std::max(out_Lmin, 1e-15);
            if (rl > sc) sc = rl;
        }
        return sc;
    }

    static bool circumcenter(const Pt2& a, const Pt2& b, const Pt2& c, Pt2& cc) {
        const double ax = b.x - a.x, ay = b.y - a.y;
        const double bx = c.x - a.x, by = c.y - a.y;
        const double d = 2.0 * (ax * by - ay * bx);
        if (std::abs(d) < 1e-24) return false;
        const double a2 = ax * ax + ay * ay;
        const double b2 = bx * bx + by * by;
        cc.x = a.x + (by * a2 - ay * b2) / d;
        cc.y = a.y + (ax * b2 - bx * a2) / d;
        return true;
    }

    // Distance from point p to segment (a, b)
    static double pt_seg_dist2(const Pt2& p, const Pt2& a, const Pt2& b) {
        const double dx = b.x - a.x, dy = b.y - a.y;
        const double l2 = dx * dx + dy * dy;
        if (l2 <= 1e-30) return (p.x - a.x) * (p.x - a.x) + (p.y - a.y) * (p.y - a.y);
        double t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / l2;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
        const double qx = a.x + t * dx - p.x;
        const double qy = a.y + t * dy - p.y;
        return qx * qx + qy * qy;
    }

    bool too_close_to_boundary_or_vert(const Pt2& p, int32_t t_hit, double min_v_d) const {
        const auto& T = tris[t_hit];
        const double mv2 = min_v_d * min_v_d;
        for (int k = 0; k < 3; ++k) {
            const Pt2& vk = pts[T.v[k]];
            const double dx = p.x - vk.x, dy = p.y - vk.y;
            if (dx * dx + dy * dy < mv2) return true;
            if (T.con[k]) {
                const Pt2& ea = pts[T.v[(k + 1) % 3]];
                const Pt2& eb = pts[T.v[(k + 2) % 3]];
                const double sl2 = (eb.x - ea.x) * (eb.x - ea.x) + (eb.y - ea.y) * (eb.y - ea.y);
                if (pt_seg_dist2(p, ea, eb) < 0.14 * sl2) return true;
            }
            // Check 1-ring neighbor's constrained edges too
            const int32_t nb = T.nb[k];
            if (nb >= 0 && tris[nb].alive) {
                const auto& TN = tris[nb];
                for (int j = 0; j < 3; ++j) {
                    if (TN.con[j]) {
                        const Pt2& ea = pts[TN.v[(j + 1) % 3]];
                        const Pt2& eb = pts[TN.v[(j + 2) % 3]];
                        const double sl2 = (eb.x - ea.x) * (eb.x - ea.x) + (eb.y - ea.y) * (eb.y - ea.y);
                        if (pt_seg_dist2(p, ea, eb) < 0.10 * sl2) return true;
                    }
                }
            }
        }
        return false;
    }

    bool run(
        const double* pts_uv,
        int32_t nb,
        const int32_t* loop_ptr,
        int32_t n_loops,
        double size_mm,
        double min_size_mm,
        double grade_in,
        int32_t max_verts
    ) {
        if (nb < 3 || n_loops < 1) return false;
        n_bnd = nb;

        // Compute bounding box & normalize to [-1, 1]
        double x0 = pts_uv[0], x1 = x0, y0 = pts_uv[1], y1 = y0;
        for (int32_t i = 1; i < nb; ++i) {
            const double x = pts_uv[2 * i], y = pts_uv[2 * i + 1];
            if (x < x0) x0 = x; if (x > x1) x1 = x;
            if (y < y0) y0 = y; if (y > y1) y1 = y;
        }
        cx = 0.5 * (x0 + x1);
        cy = 0.5 * (y0 + y1);
        scale = std::max(std::max(x1 - x0, y1 - y0) * 0.5, 1e-6);
        inv_scale = 1.0 / scale;
        h_max = size_mm * inv_scale;
        h_min = std::max(min_size_mm * inv_scale, 1e-6);

        pts.reserve(static_cast<size_t>(nb) + 64);
        hv.reserve(static_cast<size_t>(nb) + 64);
        vtri.reserve(static_cast<size_t>(nb) + 64);
        stk_buf.reserve(64);
        fan_q.reserve(32);

        // Super-triangle vertices 0, 1, 2
        pts.push_back({-20.0, -20.0}); hv.push_back(h_max); vtri.push_back(0);
        pts.push_back({ 40.0, -20.0}); hv.push_back(h_max); vtri.push_back(0);
        pts.push_back({-20.0,  40.0}); hv.push_back(h_max); vtri.push_back(0);

        for (int32_t i = 0; i < nb; ++i) {
            pts.push_back({(pts_uv[2 * i] - cx) * inv_scale, (pts_uv[2 * i + 1] - cy) * inv_scale});
            hv.push_back(h_max);
            vtri.push_back(-1);
        }

        // Build directed boundary segments (outer loop CCW, inner holes CW)
        std::vector<std::pair<int32_t, int32_t>> segs;
        segs.reserve(static_cast<size_t>(nb));
        double net_area2 = 0.0;
        for (int32_t l = 0; l < n_loops; ++l) {
            const int32_t a0 = loop_ptr[l], a1 = loop_ptr[l + 1];
            const int32_t len = a1 - a0;
            if (len < 3) return false;
            double area2 = 0.0;
            for (int32_t k = 0; k < len; ++k) {
                const Pt2& p = pts[3 + a0 + k];
                const Pt2& q = pts[3 + a0 + ((k + 1) % len)];
                area2 += p.x * q.y - p.y * q.x;
            }
            if (l == 0) net_area2 += std::abs(area2);
            else        net_area2 -= std::abs(area2);
            const bool want_ccw = (l == 0);
            const bool is_ccw = (area2 > 0.0);
            const bool rev = (want_ccw != is_ccw);
            for (int32_t k = 0; k < len; ++k) {
                int32_t u = 3 + a0 + k;
                int32_t v = 3 + a0 + ((k + 1) % len);
                if (rev) std::swap(u, v);
                segs.push_back({u, v});
                const double sdx = pts[v].x - pts[u].x, sdy = pts[v].y - pts[u].y;
                const double sl = std::sqrt(sdx * sdx + sdy * sdy);
                const double hc = std::min(h_max, std::max(h_min, sl));
                if (hc < hv[u]) hv[u] = hc;
                if (hc < hv[v]) hv[v] = hc;
            }
        }

        // Exact polygon-area-based reservation (few wasted pages on rings/holes, few reallocations)
        const double est_int_d = (net_area2 > 0.0) ? (0.5 * net_area2 / std::max(0.866 * h_max * h_max, 1e-12)) : 0.0;
        const size_t est_v = static_cast<size_t>(std::min<int32_t>(max_verts, nb + static_cast<int32_t>(est_int_d * 1.15))) + 64;
        if (est_v > pts.capacity()) {
            pts.reserve(est_v);
            hv.reserve(est_v);
            vtri.reserve(est_v);
        }

        // 1. Initial triangulation: super-triangle
        tris.reserve(est_v * 2 + 128);
        add_tri(0, 1, 2);
        last_tri = 0;

        // Deterministic permutation of boundary vertices (avoids worst-case collinear chains)
        std::vector<int32_t> order(static_cast<size_t>(nb));
        for (int32_t i = 0; i < nb; ++i) order[static_cast<size_t>(i)] = 3 + i;
        uint64_t rng = 0x9e3779b97f4a7c15ULL;
        for (int32_t i = nb - 1; i > 0; --i) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const int32_t j = static_cast<int32_t>((rng * 2685821657736338717ULL) % static_cast<uint64_t>(i + 1));
            std::swap(order[static_cast<size_t>(i)], order[static_cast<size_t>(j)]);
        }

        for (int32_t vid : order) {
            auto [t_hit, on_e] = locate(pts[vid], last_tri, false);
            if (t_hit < 0) return false;
            if (!insert_vertex(vid, t_hit, on_e)) return false;
        }

        // 2. Recover all constrained boundary segments
        std::unordered_map<uint64_t, int8_t> dir_map;
        dir_map.reserve(segs.size() * 2);
        for (auto [u, v] : segs) {
            if (!recover_segment(u, v)) return false;
            dir_map[edge_key_dir(u, v)] = 1;
            dir_map[edge_key_dir(v, u)] = -1;
        }

        // 3. Domain interior classification: seed from left side of directed constrained segments
        const int32_t nt0 = static_cast<int32_t>(tris.size());
        std::vector<int8_t> state(static_cast<size_t>(nt0), 0);  // 1=inside, -1=outside
        std::vector<int32_t> bfs;
        bfs.reserve(static_cast<size_t>(nt0));
        for (int32_t t = 0; t < nt0; ++t) {
            if (!tris[t].alive) continue;
            const auto& T = tris[t];
            if (T.v[0] < 3 || T.v[1] < 3 || T.v[2] < 3) {
                state[static_cast<size_t>(t)] = -1;
                continue;
            }
            for (int e = 0; e < 3; ++e) {
                if (!T.con[e]) continue;
                const int32_t u = T.v[(e + 1) % 3], v = T.v[(e + 2) % 3];
                auto it = dir_map.find(edge_key_dir(u, v));
                if (it != dir_map.end()) {
                    if (it->second == 1) {
                        if (state[static_cast<size_t>(t)] == 0) {
                            state[static_cast<size_t>(t)] = 1;
                            bfs.push_back(t);
                        }
                    } else {
                        state[static_cast<size_t>(t)] = -1;
                    }
                }
            }
        }
        for (size_t qi = 0; qi < bfs.size(); ++qi) {
            const int32_t t = bfs[qi];
            const auto& T = tris[t];
            for (int e = 0; e < 3; ++e) {
                if (T.con[e]) continue;
                const int32_t nb_t = T.nb[e];
                if (nb_t >= 0 && tris[nb_t].alive && state[static_cast<size_t>(nb_t)] == 0) {
                    state[static_cast<size_t>(nb_t)] = 1;
                    bfs.push_back(nb_t);
                }
            }
        }
        int32_t n_alive = 0;
        for (int32_t t = 0; t < nt0; ++t) {
            if (state[static_cast<size_t>(t)] != 1) {
                tris[t].alive = 0;
            } else {
                ++n_alive;
                for (int e = 0; e < 3; ++e) {
                    if (tris[t].con[e]) tris[t].nb[e] = -1;
                    else if (tris[t].nb[e] >= 0 && state[static_cast<size_t>(tris[t].nb[e])] != 1) {
                        tris[t].nb[e] = -1;
                    }
                }
                vtri[tris[t].v[0]] = t; vtri[tris[t].v[1]] = t; vtri[tris[t].v[2]] = t;
            }
        }
        if (n_alive == 0) return false;

        // 4. Graded Ruppert/Chew interior refinement with Ungor off-centers
        struct QItem {
            double sc;
            int32_t t;
            uint32_t gen;
            bool operator<(const QItem& o) const { return sc < o.sc; }
        };
        std::priority_queue<QItem> pq;
        auto push_if_bad = [&](int32_t t) {
            if (t < 0 || !tris[t].alive) return;
            double R, Lmin, htri; int se;
            const double sc = tri_bad_score(t, R, Lmin, htri, se);
            if (sc > 1.0) pq.push({sc, t, tris[t].gen});
        };
        for (int32_t t = 0; t < nt0; ++t) {
            if (tris[t].alive) push_if_bad(t);
        }

        std::vector<int32_t> touched;
        touched.reserve(32);
        const double grade = (grade_in > 0.02 && grade_in < 1.0) ? grade_in : 0.20;
        while (!pq.empty() && static_cast<int32_t>(pts.size()) - 3 < max_verts) {
            auto item = pq.top();
            pq.pop();
            if (!tris[item.t].alive || tris[item.t].gen != item.gen) continue;

            double R, Lmin, htri; int se;
            const double sc = tri_bad_score(item.t, R, Lmin, htri, se);
            if (sc <= 1.0) continue;

            const auto& T = tris[item.t];
            const Pt2& p0 = pts[T.v[0]];
            const Pt2& p1 = pts[T.v[1]];
            const Pt2& p2 = pts[T.v[2]];
            const Pt2 cen{(p0.x + p1.x + p2.x) * (1.0 / 3.0), (p0.y + p1.y + p2.y) * (1.0 / 3.0)};

            Pt2 cand = cen;
            Pt2 cc;
            if (circumcenter(p0, p1, p2, cc)) {
                cand = cc;
                // Ungor off-center for skinny triangles: place along perpendicular bisector of shortest edge
                if (R > 1.35 * Lmin) {
                    const Pt2& ea = pts[T.v[(se + 1) % 3]];
                    const Pt2& eb = pts[T.v[(se + 2) % 3]];
                    const Pt2 mid{0.5 * (ea.x + eb.x), 0.5 * (ea.y + eb.y)};
                    const double dx = cc.x - mid.x, dy = cc.y - mid.y;
                    const double d = std::sqrt(dx * dx + dy * dy);
                    if (d > 1e-15) {
                        const double step = std::min(d, std::max(0.85 * Lmin, 0.50 * htri));
                        cand = {mid.x + (dx / d) * step, mid.y + (dy / d) * step};
                    }
                }
            }

            const double min_vd = std::max(0.45 * h_min, 0.35 * std::min(htri, Lmin));
            auto loc = locate(cand, item.t, true);
            if (loc.first < 0 || too_close_to_boundary_or_vert(cand, loc.first, min_vd)) {
                // Fall back to centroid of the bad triangle
                cand = cen;
                loc = {item.t, -1};
                if (too_close_to_boundary_or_vert(cand, item.t, std::max(0.35 * h_min, 0.28 * std::min(htri, Lmin)))) continue;
            }

            const int32_t new_v = static_cast<int32_t>(pts.size());
            pts.push_back(cand);
            hv.push_back(h_max);
            vtri.push_back(-1);

            touched.clear();
            if (!insert_vertex(new_v, loc.first, loc.second, &touched)) {
                pts.pop_back(); hv.pop_back(); vtri.pop_back();
                continue;
            }

            // Smooth grading of hv[new_v] from 1-ring neighbors
            double h_new = h_max;
            for (int32_t tt : touched) {
                if (!tris[tt].alive) continue;
                const auto& TT = tris[tt];
                if (TT.v[0] != new_v && TT.v[1] != new_v && TT.v[2] != new_v) continue;
                for (int k = 0; k < 3; ++k) {
                    const int32_t u = TT.v[k];
                    if (u == new_v) continue;
                    const double ux_ = pts[u].x - cand.x, uy_ = pts[u].y - cand.y;
                    const double d = std::sqrt(ux_ * ux_ + uy_ * uy_);
                    const double hu = hv[u] + grade * d;
                    if (hu < h_new) h_new = hu;
                }
            }
            hv[new_v] = std::max(h_min, std::min(h_max, h_new));

            for (int32_t tt : touched) push_if_bad(tt);
        }

        // 5. Smart Laplacian smoothing + Lawson flips on interior vertices (up to 4 passes, CSR reused when no flips)
        const int32_t nv_tot = static_cast<int32_t>(pts.size());
        const int32_t first_int = 3 + n_bnd;
        if (nv_tot > first_int) {
            std::vector<int32_t> ptr(static_cast<size_t>(nv_tot) + 1);
            std::vector<int32_t> cur(static_cast<size_t>(nv_tot));
            std::vector<int32_t> v_tris;
            bool need_csr = true;
            const int32_t nt_cur = static_cast<int32_t>(tris.size());
            for (int pass = 0; pass < 4; ++pass) {
                if (need_csr) {
                    std::fill(ptr.begin(), ptr.end(), 0);
                    for (int32_t t = 0; t < nt_cur; ++t) {
                        if (!tris[t].alive) continue;
                        ++ptr[static_cast<size_t>(tris[t].v[0]) + 1];
                        ++ptr[static_cast<size_t>(tris[t].v[1]) + 1];
                        ++ptr[static_cast<size_t>(tris[t].v[2]) + 1];
                    }
                    for (int32_t i = 0; i < nv_tot; ++i) ptr[static_cast<size_t>(i) + 1] += ptr[static_cast<size_t>(i)];
                    v_tris.resize(static_cast<size_t>(ptr[static_cast<size_t>(nv_tot)]));
                    std::memcpy(cur.data(), ptr.data(), static_cast<size_t>(nv_tot) * sizeof(int32_t));
                    for (int32_t t = 0; t < nt_cur; ++t) {
                        if (!tris[t].alive) continue;
                        v_tris[static_cast<size_t>(cur[static_cast<size_t>(tris[t].v[0])]++)] = t;
                        v_tris[static_cast<size_t>(cur[static_cast<size_t>(tris[t].v[1])]++)] = t;
                        v_tris[static_cast<size_t>(cur[static_cast<size_t>(tris[t].v[2])]++)] = t;
                    }
                }

                int32_t n_moved = 0;
                for (int32_t v = first_int; v < nv_tot; ++v) {
                    const int32_t p0 = ptr[static_cast<size_t>(v)];
                    const int32_t p1 = ptr[static_cast<size_t>(v) + 1];
                    if (p1 - p0 < 3) continue;
                    double sx = 0.0, sy = 0.0;
                    int cnt = 0;
                    double q_old = 1e9;
                    for (int32_t pi = p0; pi < p1; ++pi) {
                        const auto& T = tris[v_tris[static_cast<size_t>(pi)]];
                        const double qt = tri_quality_2d(pts[T.v[0]], pts[T.v[1]], pts[T.v[2]]);
                        if (qt < q_old) q_old = qt;
                        for (int k = 0; k < 3; ++k) {
                            if (T.v[k] != v) {
                                sx += pts[T.v[k]].x;
                                sy += pts[T.v[k]].y;
                                ++cnt;
                            }
                        }
                    }
                    if (cnt == 0) continue;
                    const Pt2 orig = pts[v];
                    const double dx_m = sx / cnt - orig.x;
                    const double dy_m = sy / cnt - orig.y;
                    if (dx_m * dx_m + dy_m * dy_m <= 1e-10 * h_min * h_min) continue;
                    static constexpr double ALPHAS[2] = {0.7, 0.35};
                    for (double al : ALPHAS) {
                        pts[v] = {orig.x + al * dx_m, orig.y + al * dy_m};
                        double q_new = 1e9;
                        bool ok = true;
                        for (int32_t pi = p0; pi < p1; ++pi) {
                            const auto& T = tris[v_tris[static_cast<size_t>(pi)]];
                            const Pt2& a = pts[T.v[0]], &b = pts[T.v[1]], &c = pts[T.v[2]];
                            const double abx = b.x - a.x, aby = b.y - a.y;
                            const double acx = c.x - a.x, acy = c.y - a.y;
                            const double area2 = abx * acy - aby * acx;
                            if (area2 <= 1e-18) { ok = false; break; }
                            const double bcx = c.x - b.x, bcy = c.y - b.y;
                            const double s2 = (abx * abx + aby * aby) + (bcx * bcx + bcy * bcy) + (acx * acx + acy * acy);
                            const double qt = (s2 > 1e-30) ? (2.0 * SQRT3 * area2 / s2) : 0.0;
                            if (qt < q_new) q_new = qt;
                        }
                        if (ok && (q_new >= q_old - 1e-4 || q_new >= 0.72)) {
                            ++n_moved;
                            break;
                        }
                        pts[v] = orig;
                    }
                }

                // Lawson flip cleanup pass
                int32_t n_flips = 0;
                for (int32_t t = 0; t < nt_cur; ++t) {
                    if (!tris[t].alive) continue;
                    for (int e = 0; e < 3; ++e) {
                        if (tris[t].con[e]) continue;
                        const int32_t nb = tris[t].nb[e];
                        if (nb < t || !tris[nb].alive) continue;
                        const int en = find_opp_edge(nb, t);
                        if (en < 0 || tris[nb].con[en]) continue;
                        if (incircle(pts[tris[t].v[0]], pts[tris[t].v[1]], pts[tris[t].v[2]], pts[tris[nb].v[en]]) > 1e-14) {
                            if (flip_edge(t, e)) ++n_flips;
                            break;
                        }
                    }
                }
                need_csr = (n_flips > 0);
                if (n_moved == 0 && n_flips == 0) break;
            }
        }
        return true;
    }
};

struct Mesh2DState : FmState {
    std::vector<double> uv;   // 2 * n2
    std::vector<int64_t> tri; // 3 * m2
    int64_t n2 = 0;
    int64_t m2 = 0;
};

}  // namespace

extern "C" {

FM_LAST_ERROR_EXPORT
FM_STATE_FREE_EXPORT

FM_API int fm_mesh_2d_phase1(
    const double* pts_uv,
    int32_t n_bnd,
    const int32_t* loop_ptr,
    int32_t n_loops,
    double size_mm,
    double min_size_mm,
    double grade,
    int32_t max_verts,
    int64_t* out_n2,
    int64_t* out_m2,
    void** out_state
) {
    FM_TRY
    *out_n2 = 0;
    *out_m2 = 0;
    *out_state = nullptr;

    Mesher2D m;
    if (!m.run(pts_uv, n_bnd, loop_ptr, n_loops, size_mm, min_size_mm, grade, max_verts)) {
        return 0;
    }

    auto* st = new Mesh2DState();

    FmOwn own_(st);
    const int32_t n2 = static_cast<int32_t>(m.pts.size()) - 3;
    st->n2 = n2;
    st->uv.resize(static_cast<size_t>(n2) * 2);
    // Keep exact input boundary coordinates for 0..n_bnd-1 (zero rounding drift!)
    for (int32_t i = 0; i < n_bnd; ++i) {
        st->uv[2 * i + 0] = pts_uv[2 * i + 0];
        st->uv[2 * i + 1] = pts_uv[2 * i + 1];
    }
    for (int32_t i = n_bnd; i < n2; ++i) {
        st->uv[2 * i + 0] = m.cx + m.pts[static_cast<size_t>(i + 3)].x * m.scale;
        st->uv[2 * i + 1] = m.cy + m.pts[static_cast<size_t>(i + 3)].y * m.scale;
    }
    st->tri.reserve(m.tris.size() * 3);
    for (const auto& T : m.tris) {
        if (!T.alive) continue;
        if (T.v[0] < 3 || T.v[1] < 3 || T.v[2] < 3) continue;
        st->tri.push_back(static_cast<int64_t>(T.v[0] - 3));
        st->tri.push_back(static_cast<int64_t>(T.v[1] - 3));
        st->tri.push_back(static_cast<int64_t>(T.v[2] - 3));
    }
    st->m2 = static_cast<int64_t>(st->tri.size() / 3);
    if (st->m2 <= 0) {
        return 0;
    }
    *out_n2 = st->n2;
    *out_m2 = st->m2;
    *out_state = own_.release();
    return 1;
    FM_CATCH(-1)
}

FM_API void fm_mesh_2d_phase2(void* state_ptr, double* uv_out, int64_t* tri_out) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<Mesh2DState*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    if (!st->uv.empty()) std::memcpy(uv_out, st->uv.data(), st->uv.size() * sizeof(double));
    if (!st->tri.empty()) std::memcpy(tri_out, st->tri.data(), st->tri.size() * sizeof(int64_t));
    FM_CATCH()
}

namespace {

struct PrismT10State : FmState {
    int64_t n2 = 0, m2 = 0, nb = 0, e2 = 0;
    int32_t K = 1, fid_bot = 0, fid_top = 0;
    std::vector<int32_t> e2_u;
    std::vector<int32_t> e2_v;
    std::vector<int32_t> tri_e2;   // m2 * 3: (0-1, 1-2, 2-0)
    std::vector<int32_t> bnd_eid;  // nb
    std::vector<int32_t> bnd_tri;  // nb
};

struct HE2Item {
    uint64_t key;
    int32_t tri;
    int8_t le;
};

static constexpr int SW_FACE_V[4][3] = {{0, 1, 2}, {0, 3, 1}, {1, 3, 2}, {2, 3, 0}};
static constexpr int SW_FMID_G[4][3] = {{4, 5, 6}, {7, 9, 4}, {9, 8, 5}, {8, 7, 6}};

inline double tet_q_fast(const double* p0, const double* p1, const double* p2, const double* p3) {
    const double e01x = p1[0] - p0[0], e01y = p1[1] - p0[1], e01z = p1[2] - p0[2];
    const double e02x = p2[0] - p0[0], e02y = p2[1] - p0[1], e02z = p2[2] - p0[2];
    const double e03x = p3[0] - p0[0], e03y = p3[1] - p0[1], e03z = p3[2] - p0[2];
    const double e12x = p2[0] - p1[0], e12y = p2[1] - p1[1], e12z = p2[2] - p1[2];
    const double e13x = p3[0] - p1[0], e13y = p3[1] - p1[1], e13z = p3[2] - p1[2];
    const double e23x = p3[0] - p2[0], e23y = p3[1] - p2[1], e23z = p3[2] - p2[2];
    const double cx = e01y * e02z - e01z * e02y;
    const double cy = e01z * e02x - e01x * e02z;
    const double cz = e01x * e02y - e01y * e02x;
    const double vol6 = cx * e03x + cy * e03y + cz * e03z;
    const double sl6 = (e01x * e01x + e01y * e01y + e01z * e01z) +
                       (e02x * e02x + e02y * e02y + e02z * e02z) +
                       (e03x * e03x + e03y * e03y + e03z * e03z) +
                       (e12x * e12x + e12y * e12y + e12z * e12z) +
                       (e13x * e13x + e13y * e13y + e13z * e13z) +
                       (e23x * e23x + e23y * e23y + e23z * e23z);
    const double s = std::sqrt(sl6 * (1.0 / 6.0));
    const double den = s * s * s;
    return (den > 1e-300) ? ((1.4142135623730950488016887242097 * vol6) / den) : 0.0;
}

// One prism layer: node offsets of its bottom and top corners, horizontal mid-sides, vertical and diagonal mid-sides
struct PrismLayer {
    int64_t off_b, off_t, h_b, h_t, v_l, d_l;
    bool odd, calc_q;
};

// The outputs of both tet10 extrusions and the steps they share
struct T10Out {
    double* X10;
    int64_t* conn_gmsh;
    int64_t* conn_ccx;
    double* qual;
    int64_t* bf_el;
    int64_t* bf_k;
    int64_t* bf_c3;
    int64_t* bf_m3;
    int32_t* bf_fid;
    uint8_t* moved_u8;
    const int32_t* cyl_fids;
    const double* cyl_params;
    int32_t n_cyl;
    int64_t bpos = 0;

    // Axis point, axis direction and radius of the cylinder with this face id, or nullptr
    const double* cyl_of(int32_t f) const {
        if (cyl_fids == nullptr || cyl_params == nullptr) return nullptr;
        for (int32_t j = 0; j < n_cyl; ++j) {
            if (cyl_fids[j] == f) return cyl_params + static_cast<size_t>(j) * 7;
        }
        return nullptr;
    }

    void proj_cyl(int64_t nid, const double* cp) const {
        double* p = X10 + nid * 3;
        const double dx = p[0] - cp[0], dy = p[1] - cp[1], dz = p[2] - cp[2];
        const double t = dx * cp[3] + dy * cp[4] + dz * cp[5];
        const double vx_ = dx - t * cp[3], vy_ = dy - t * cp[4], vz_ = dz - t * cp[5];
        const double r = std::sqrt(vx_ * vx_ + vy_ * vy_ + vz_ * vz_);
        if (r > 1e-12) {
            const double sc = cp[6] / r;
            p[0] = cp[0] + t * cp[3] + sc * vx_;
            p[1] = cp[1] + t * cp[4] + sc * vy_;
            p[2] = cp[2] + t * cp[5] + sc * vz_;
            moved_u8[nid] = 1;
        }
    }

    // The three tets of one prism: corners and edge ids of its cap triangle, first element el_idx
    void emit_prism(const PrismLayer& L, const int64_t* tri, const int32_t* te, int64_t el_idx) const {
        const int64_t a = tri[0], b = tri[1], c = tri[2];
        const int32_t e_ab = te[0], e_bc = te[1], e_ca = te[2];
        int64_t v0, v1, v2;
        int32_t e01, e12, e20;
        if (!L.odd) {
            if (a < b && a < c) { v0 = a; v1 = b; v2 = c; e01 = e_ab; e12 = e_bc; e20 = e_ca; }
            else if (b < c)     { v0 = b; v1 = c; v2 = a; e01 = e_bc; e12 = e_ca; e20 = e_ab; }
            else                { v0 = c; v1 = a; v2 = b; e01 = e_ca; e12 = e_ab; e20 = e_bc; }
        } else {
            if (a > b && a > c) { v0 = a; v1 = b; v2 = c; e01 = e_ab; e12 = e_bc; e20 = e_ca; }
            else if (b > c)     { v0 = b; v1 = c; v2 = a; e01 = e_bc; e12 = e_ca; e20 = e_ab; }
            else                { v0 = c; v1 = a; v2 = b; e01 = e_ca; e12 = e_ab; e20 = e_bc; }
        }
        const int64_t v_arr[3] = {v0, v1, v2};
        const int64_t pc[6] = {L.off_b + v0, L.off_b + v1, L.off_b + v2, L.off_t + v0, L.off_t + v1, L.off_t + v2};
        auto pmid = [&](int p, int q) -> int64_t {
            const int lp = p >= 3 ? 1 : 0, lq = q >= 3 ? 1 : 0;
            const int ip = p >= 3 ? p - 3 : p, iq = q >= 3 ? q - 3 : q;
            if (ip == iq) return L.v_l + v_arr[ip];
            const int s = ip + iq;
            const int32_t eid = (s == 1) ? e01 : ((s == 3) ? e12 : e20);
            if (lp == 0 && lq == 0) return L.h_b + eid;
            if (lp == 1 && lq == 1) return L.h_t + eid;
            return L.d_l + eid;
        };
        auto emit_tet = [&](int p0, int p1, int p2, int p3) {
            int64_t* cg = conn_gmsh + el_idx * 10;
            int64_t* cx = conn_ccx + el_idx * 10;
            const int64_t c0 = pc[p0], c1 = pc[p1], c2 = pc[p2], c3 = pc[p3];
            const int64_t m4_ = pmid(p0, p1), m5_ = pmid(p1, p2), m6_ = pmid(p0, p2);
            const int64_t m7_ = pmid(p0, p3), m8_ = pmid(p2, p3), m9_ = pmid(p1, p3);
            cg[0] = c0; cg[1] = c1; cg[2] = c2; cg[3] = c3;
            cg[4] = m4_; cg[5] = m5_; cg[6] = m6_; cg[7] = m7_; cg[8] = m8_; cg[9] = m9_;
            cx[0] = c0; cx[1] = c1; cx[2] = c2; cx[3] = c3;
            cx[4] = m4_; cx[5] = m5_; cx[6] = m6_; cx[7] = m7_; cx[8] = m9_; cx[9] = m8_;
            if (L.calc_q) qual[el_idx] = tet_q_fast(X10 + 3 * c0, X10 + 3 * c1, X10 + 3 * c2, X10 + 3 * c3);
            ++el_idx;
        };
        const bool case_a = (!L.odd) ? (v1 < v2) : (v1 > v2);
        if (case_a) {
            emit_tet(0, 1, 2, 5);
            emit_tet(0, 1, 5, 4);
            emit_tet(0, 4, 5, 3);
        } else {
            emit_tet(0, 1, 2, 4);
            emit_tet(0, 4, 2, 5);
            emit_tet(0, 4, 5, 3);
        }
    }

    void emit_bf(int64_t el, int k, int32_t fid) {
        const int64_t* cg = conn_gmsh + el * 10;
        bf_el[bpos] = el;
        bf_k[bpos] = k;
        bf_fid[bpos] = fid;
        bf_c3[3 * bpos + 0] = cg[SW_FACE_V[k][0]];
        bf_c3[3 * bpos + 1] = cg[SW_FACE_V[k][1]];
        bf_c3[3 * bpos + 2] = cg[SW_FACE_V[k][2]];
        bf_m3[3 * bpos + 0] = cg[SW_FMID_G[k][0]];
        bf_m3[3 * bpos + 1] = cg[SW_FMID_G[k][1]];
        bf_m3[3 * bpos + 2] = cg[SW_FMID_G[k][2]];
        ++bpos;
    }

    // Match a wall triangle against the 3 tets of its owning prism
    void emit_wall_tri(int64_t base_el, int64_t w0, int64_t w1, int64_t w2, int32_t fid) {
        for (int ts = 0; ts < 3; ++ts) {
            const int64_t el = base_el + ts;
            const int64_t* cg = conn_gmsh + el * 10;
            for (int k = 0; k < 4; ++k) {
                const int64_t f0 = cg[SW_FACE_V[k][0]];
                const int64_t f1 = cg[SW_FACE_V[k][1]];
                const int64_t f2 = cg[SW_FACE_V[k][2]];
                if ((f0 == w0 || f0 == w1 || f0 == w2) &&
                    (f1 == w0 || f1 == w1 || f1 == w2) &&
                    (f2 == w0 || f2 == w1 || f2 == w2)) {
                    emit_bf(el, k, fid);
                    return;
                }
            }
        }
    }

    // The two wall triangles over one boundary segment, seg = (u, v)
    void emit_wall(int64_t base_el, const int64_t* seg, int64_t off_b, int64_t off_t, bool odd, int32_t fid) {
        const int64_t u = seg[0], v = seg[1];
        const int64_t ub = off_b + u, vb = off_b + v, ut = off_t + u, vt = off_t + v;
        const bool diag_ub_vt = (!odd) ? (u < v) : (u > v);
        if (diag_ub_vt) {
            emit_wall_tri(base_el, ub, vb, vt, fid);
            emit_wall_tri(base_el, ub, vt, ut, fid);
        } else {
            emit_wall_tri(base_el, ub, vb, ut, fid);
            emit_wall_tri(base_el, vb, vt, ut, fid);
        }
    }
};

}  // namespace

// Direct closed-form structured tet10 prism extrusion:
// Zero 3D edge hashing/sorting, zero 3D boundary-face hashing/sorting, simultaneous Gmsh + CCX
// connectivity, analytic cylinder midside projection, and exact (bf_el, bf_k, bf_c3, bf_m3, bf_fid).
FM_API int fm_extrude_prism_tet10_phase1(
    int64_t n2,
    const int64_t* tri2,
    int64_t m2,
    const int64_t* bnd_seg,
    int64_t nb,
    int32_t K,
    int32_t fid_bot,
    int32_t fid_top,
    int64_t* out_n10,
    int64_t* out_m4,
    int64_t* out_n_bf,
    int64_t* out_e2,
    void** out_state
) {
    FM_TRY
    *out_state = nullptr;
    if (n2 <= 0 || m2 <= 0 || K <= 0) return 0;
    auto* st = new PrismT10State();
    FmOwn own_(st);
    st->n2 = n2; st->m2 = m2; st->nb = nb; st->K = K;
    st->fid_bot = fid_bot; st->fid_top = fid_top;

    std::vector<HE2Item> he(static_cast<size_t>(m2) * 3);
    for (int64_t i = 0; i < m2; ++i) {
        const int32_t a = static_cast<int32_t>(tri2[3 * i + 0]);
        const int32_t b = static_cast<int32_t>(tri2[3 * i + 1]);
        const int32_t c = static_cast<int32_t>(tri2[3 * i + 2]);
        he[static_cast<size_t>(3 * i + 0)] = {edge_key_undir(a, b), static_cast<int32_t>(i), 0};
        he[static_cast<size_t>(3 * i + 1)] = {edge_key_undir(b, c), static_cast<int32_t>(i), 1};
        he[static_cast<size_t>(3 * i + 2)] = {edge_key_undir(c, a), static_cast<int32_t>(i), 2};
    }
    std::sort(he.begin(), he.end(), [](const HE2Item& x, const HE2Item& y) { return x.key < y.key; });

    st->tri_e2.resize(static_cast<size_t>(m2) * 3);
    std::vector<uint64_t> e2_keys;
    std::vector<int32_t> e2_tri;
    e2_keys.reserve(static_cast<size_t>(m2) * 2);
    st->e2_u.reserve(static_cast<size_t>(m2) * 2);
    st->e2_v.reserve(static_cast<size_t>(m2) * 2);
    e2_tri.reserve(static_cast<size_t>(m2) * 2);

    int32_t eid = -1;
    uint64_t prev_k = UINT64_MAX;
    for (const auto& h : he) {
        if (h.key != prev_k) {
            prev_k = h.key;
            ++eid;
            e2_keys.push_back(h.key);
            st->e2_u.push_back(static_cast<int32_t>(h.key >> 32));
            st->e2_v.push_back(static_cast<int32_t>(h.key & 0xffffffffULL));
            e2_tri.push_back(h.tri);
        }
        st->tri_e2[static_cast<size_t>(h.tri) * 3 + static_cast<size_t>(h.le)] = eid;
    }
    st->e2 = static_cast<int64_t>(e2_keys.size());

    st->bnd_eid.resize(static_cast<size_t>(nb));
    st->bnd_tri.resize(static_cast<size_t>(nb));
    for (int64_t s = 0; s < nb; ++s) {
        const uint64_t key = edge_key_undir(static_cast<int32_t>(bnd_seg[2 * s + 0]), static_cast<int32_t>(bnd_seg[2 * s + 1]));
        auto it = std::lower_bound(e2_keys.begin(), e2_keys.end(), key);
        if (it == e2_keys.end() || *it != key) {
            return 0;
        }
        const int32_t id = static_cast<int32_t>(it - e2_keys.begin());
        st->bnd_eid[static_cast<size_t>(s)] = id;
        st->bnd_tri[static_cast<size_t>(s)] = e2_tri[static_cast<size_t>(id)];
    }

    const int64_t n4 = static_cast<int64_t>(K + 1) * n2;
    const int64_t ne = static_cast<int64_t>(2 * K + 1) * st->e2 + static_cast<int64_t>(K) * n2;
    *out_n10 = n4 + ne;
    *out_m4 = static_cast<int64_t>(3) * K * m2;
    *out_n_bf = 2 * m2 + static_cast<int64_t>(2) * K * nb;
    *out_e2 = st->e2;
    *out_state = own_.release();
    return 1;
    FM_CATCH(-1)
}

FM_API void fm_extrude_prism_tet10_phase2(
    void* state_ptr,
    const double* uv,
    const int64_t* tri2,
    const int64_t* bnd_seg,
    const int32_t* bnd_fid,
    const double* frame,
    double H,
    const int32_t* cyl_fids,
    const double* cyl_params,
    int32_t n_cyl,
    double* X10,
    int64_t* conn_gmsh,
    int64_t* conn_ccx,
    double* qual,
    int64_t* bf_el,
    int64_t* bf_k,
    int64_t* bf_c3,
    int64_t* bf_m3,
    int32_t* bf_fid,
    uint8_t* moved_u8
) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<PrismT10State*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    T10Out out{X10, conn_gmsh, conn_ccx, qual, bf_el, bf_k, bf_c3, bf_m3, bf_fid, moved_u8, cyl_fids, cyl_params, n_cyl};
    const int64_t n2 = st->n2, m2 = st->m2, nb = st->nb, e2 = st->e2;
    const int32_t K = st->K;
    const int64_t n4 = static_cast<int64_t>(K + 1) * n2;
    const int64_t off_horiz = n4;
    const int64_t off_vert = n4 + static_cast<int64_t>(K + 1) * e2;
    const int64_t off_diag = off_vert + static_cast<int64_t>(K) * n2;

    const double ox = frame[0], oy = frame[1], oz = frame[2];
    const double ux = frame[3], uy = frame[4], uz = frame[5];
    const double vx = frame[6], vy = frame[7], vz = frame[8];
    const double nx = frame[9], ny = frame[10], nz = frame[11];

    // 1. Corner coordinates X10[0..n4-1] (parallelized over layers*verts when large)
    sw_parallel_for(static_cast<int64_t>(K + 1) * n2, 16384, [&](int64_t lo, int64_t hi) {
        int32_t l = static_cast<int32_t>(lo / n2);
        int64_t i = lo - static_cast<int64_t>(l) * n2;
        double z = (H * static_cast<double>(l)) / static_cast<double>(K);
        double bx = ox + z * nx, by = oy + z * ny, bz = oz + z * nz;
        for (int64_t idx = lo; idx < hi; ++idx) {
            const double u = uv[2 * i + 0], v = uv[2 * i + 1];
            double* dst = X10 + idx * 3;
            dst[0] = bx + u * ux + v * vx;
            dst[1] = by + u * uy + v * vy;
            dst[2] = bz + u * uz + v * vz;
            if (++i == n2) {
                i = 0; ++l;
                z = (H * static_cast<double>(l)) / static_cast<double>(K);
                bx = ox + z * nx; by = oy + z * ny; bz = oz + z * nz;
            }
        }
    });

    // 2. Straight edge midpoints: horizontal, vertical, quad diagonals (parallelized)
    const int32_t* __restrict e2u = st->e2_u.data();
    const int32_t* __restrict e2v = st->e2_v.data();
    sw_parallel_for(static_cast<int64_t>(K + 1) * e2, 16384, [&](int64_t lo, int64_t hi) {
        int32_t l = static_cast<int32_t>(lo / e2);
        int64_t ei = lo - static_cast<int64_t>(l) * e2;
        const double* Xl = X10 + static_cast<int64_t>(l) * n2 * 3;
        for (int64_t idx = lo; idx < hi; ++idx) {
            const double* pa = Xl + static_cast<int64_t>(e2u[ei]) * 3;
            const double* pb = Xl + static_cast<int64_t>(e2v[ei]) * 3;
            double* dst = X10 + (off_horiz + idx) * 3;
            dst[0] = 0.5 * (pa[0] + pb[0]);
            dst[1] = 0.5 * (pa[1] + pb[1]);
            dst[2] = 0.5 * (pa[2] + pb[2]);
            if (++ei == e2) { ei = 0; ++l; Xl = X10 + static_cast<int64_t>(l) * n2 * 3; }
        }
    });
    sw_parallel_for(static_cast<int64_t>(K) * n2 * 3, 49152, [&](int64_t lo, int64_t hi) {
        const double* Xb = X10;
        const double* Xt = X10 + n2 * 3;
        double* dst = X10 + off_vert * 3;
        for (int64_t j = lo; j < hi; ++j) dst[j] = 0.5 * (Xb[j] + Xt[j]);
    });
    sw_parallel_for(static_cast<int64_t>(K) * e2, 16384, [&](int64_t lo, int64_t hi) {
        int32_t l = static_cast<int32_t>(lo / e2);
        int64_t ei = lo - static_cast<int64_t>(l) * e2;
        const double* Xb = X10 + static_cast<int64_t>(l) * n2 * 3;
        const double* Xt = X10 + static_cast<int64_t>(l + 1) * n2 * 3;
        bool odd = (l & 1) != 0;
        for (int64_t idx = lo; idx < hi; ++idx) {
            const int32_t ub = odd ? e2v[ei] : e2u[ei];
            const int32_t vt = odd ? e2u[ei] : e2v[ei];
            const double* pa = Xb + static_cast<int64_t>(ub) * 3;
            const double* pb = Xt + static_cast<int64_t>(vt) * 3;
            double* dst = X10 + (off_diag + idx) * 3;
            dst[0] = 0.5 * (pa[0] + pb[0]);
            dst[1] = 0.5 * (pa[1] + pb[1]);
            dst[2] = 0.5 * (pa[2] + pb[2]);
            if (++ei == e2) {
                ei = 0; ++l;
                Xb = X10 + static_cast<int64_t>(l) * n2 * 3;
                Xt = X10 + static_cast<int64_t>(l + 1) * n2 * 3;
                odd = (l & 1) != 0;
            }
        }
    });

    // 3. Analytic projection of cylindrical wall midsides (horizontal + diagonal; verticals are straight generators)
    for (int64_t s = 0; s < nb; ++s) {
        const double* cp = out.cyl_of(bnd_fid[s]);
        if (!cp) continue;
        const int64_t eid = st->bnd_eid[static_cast<size_t>(s)];
        for (int32_t l = 0; l <= K; ++l) out.proj_cyl(off_horiz + static_cast<int64_t>(l) * e2 + eid, cp);
        for (int32_t l = 0; l < K; ++l) out.proj_cyl(off_diag + static_cast<int64_t>(l) * e2 + eid, cp);
    }

    // 4. Emit conn_gmsh, conn_ccx, and tet4 quality in parallel (compute tet_q_fast only on layers 0 & 1, memcpy rest!)
    const int32_t* __restrict te2 = st->tri_e2.data();
    const int64_t total_prisms = static_cast<int64_t>(K) * m2;
    auto layer = [&](int64_t l) {
        return PrismLayer{l * n2, (l + 1) * n2, off_horiz + l * e2, off_horiz + (l + 1) * e2, off_vert + l * n2, off_diag + l * e2, (l & 1) != 0, l < 2};
    };
    sw_parallel_for(total_prisms, 4096, [&](int64_t lo, int64_t hi) {
        int64_t l = lo / m2, i = lo - l * m2;
        PrismLayer L = layer(l);
        for (int64_t pidx = lo; pidx < hi; ++pidx) {
            out.emit_prism(L, tri2 + 3 * i, te2 + 3 * i, pidx * 3);
            if (++i == m2) {
                i = 0;
                L = layer(++l);
            }
        }
    });
    for (int32_t l = 2; l < K; ++l) {
        std::memcpy(qual + static_cast<int64_t>(l) * m2 * 3,
                    qual + static_cast<int64_t>(l & 1) * m2 * 3,
                    static_cast<size_t>(m2) * 3 * sizeof(double));
    }

    // 5. Emit exact boundary faces (bf_el, bf_k, bf_c3, bf_m3, bf_fid)
    // Bottom cap (l = 0): tet 0 of prism (0, i), local face k = 0
    for (int64_t i = 0; i < m2; ++i) out.emit_bf(3 * i, 0, st->fid_bot);
    // Top cap (l = K - 1): tet 2 of prism (K - 1, i), local face k = 2
    const int64_t top_base = static_cast<int64_t>(K - 1) * m2 * 3;
    for (int64_t i = 0; i < m2; ++i) out.emit_bf(top_base + 3 * i + 2, 2, st->fid_top);
    // Side walls: match each of the 2 wall triangles against the 3 tets of its owning prism
    for (int32_t l = 0; l < K; ++l) {
        const int64_t off_b = static_cast<int64_t>(l) * n2;
        const int64_t off_t = static_cast<int64_t>(l + 1) * n2;
        const int64_t l_el = static_cast<int64_t>(l) * m2 * 3;
        const bool odd = (l & 1) != 0;
        for (int64_t s = 0; s < nb; ++s) {
            const int64_t base_el = l_el + static_cast<int64_t>(st->bnd_tri[static_cast<size_t>(s)]) * 3;
            out.emit_wall(base_el, bnd_seg + 2 * s, off_b, off_t, odd, bnd_fid[s]);
        }
    }
    FM_CATCH()
}

namespace {

struct SteppedT10State : FmState {
    int64_t n2 = 0, n2A = 0, mA = 0, mB = 0;
    int64_t n_full = 0, n_step = 0, n_bot = 0;
    int64_t eA = 0, e2 = 0;
    int32_t K0 = 1, K1 = 1, fid_bot = 0, fid_mid = 0, fid_top = 0;
    std::vector<int32_t> e2_u;
    std::vector<int32_t> e2_v;
    std::vector<int32_t> triA_e2;  // mA * 3 (all < eA)
    std::vector<int32_t> triB_e2;  // mB * 3 (all < e2)
    std::vector<int32_t> full_eid, full_triA;
    std::vector<int32_t> step_eid, step_triA;
    std::vector<int32_t> bot_eid, bot_triB;
};

struct StepHE2 {
    uint64_t key;
    int32_t tri;
    int8_t le;
    int8_t reg;  // 0 = triA, 1 = triB
};

}  // namespace

// Direct closed-form structured tet10 2-slab stepped prism extrusion:
// Zero 3D edge hashing/sorting, zero 3D boundary-face hashing/sorting, simultaneous Gmsh + CCX
// connectivity, analytic cylinder midside projection, and exact (bf_el, bf_k, bf_c3, bf_m3, bf_fid).
FM_API int fm_extrude_stepped_tet10_phase1(
    int64_t n2,
    int64_t n2A,
    const int64_t* triA,
    int64_t mA,
    const int64_t* triB,
    int64_t mB,
    const int64_t* full_seg,
    int64_t n_full,
    const int64_t* step_seg,
    int64_t n_step,
    const int64_t* bot_seg,
    int64_t n_bot,
    int32_t K0,
    int32_t K1,
    int32_t fid_bot,
    int32_t fid_mid,
    int32_t fid_top,
    int64_t* out_n10,
    int64_t* out_m4,
    int64_t* out_n_bf,
    int64_t* out_eA,
    int64_t* out_e2,
    void** out_state
) {
    FM_TRY
    *out_state = nullptr;
    if (n2 <= 0 || n2A <= 0 || mA <= 0 || mB <= 0 || K0 <= 0 || K1 <= 0) return 0;
    auto* st = new SteppedT10State();
    FmOwn own_(st);
    st->n2 = n2; st->n2A = n2A; st->mA = mA; st->mB = mB;
    st->n_full = n_full; st->n_step = n_step; st->n_bot = n_bot;
    st->K0 = K0; st->K1 = K1;
    st->fid_bot = fid_bot; st->fid_mid = fid_mid; st->fid_top = fid_top;

    std::vector<StepHE2> he(static_cast<size_t>(mA + mB) * 3);
    size_t p = 0;
    for (int64_t i = 0; i < mA; ++i) {
        const int32_t a = static_cast<int32_t>(triA[3 * i + 0]);
        const int32_t b = static_cast<int32_t>(triA[3 * i + 1]);
        const int32_t c = static_cast<int32_t>(triA[3 * i + 2]);
        he[p++] = {edge_key_undir(a, b), static_cast<int32_t>(i), 0, 0};
        he[p++] = {edge_key_undir(b, c), static_cast<int32_t>(i), 1, 0};
        he[p++] = {edge_key_undir(c, a), static_cast<int32_t>(i), 2, 0};
    }
    for (int64_t i = 0; i < mB; ++i) {
        const int32_t a = static_cast<int32_t>(triB[3 * i + 0]);
        const int32_t b = static_cast<int32_t>(triB[3 * i + 1]);
        const int32_t c = static_cast<int32_t>(triB[3 * i + 2]);
        he[p++] = {edge_key_undir(a, b), static_cast<int32_t>(i), 0, 1};
        he[p++] = {edge_key_undir(b, c), static_cast<int32_t>(i), 1, 1};
        he[p++] = {edge_key_undir(c, a), static_cast<int32_t>(i), 2, 1};
    }
    std::sort(he.begin(), he.end(), [](const StepHE2& x, const StepHE2& y) {
        return (x.key != y.key) ? (x.key < y.key) : (x.reg < y.reg);
    });

    std::vector<uint64_t> keysA, keysB;
    std::vector<int32_t> triA_own, triB_own;
    keysA.reserve(static_cast<size_t>(mA) * 2);
    keysB.reserve(static_cast<size_t>(mB) * 2);
    triA_own.reserve(static_cast<size_t>(mA) * 2);
    triB_own.reserve(static_cast<size_t>(mB) * 2);

    const size_t nh = he.size();
    size_t idx = 0;
    while (idx < nh) {
        size_t end = idx + 1;
        while (end < nh && he[end].key == he[idx].key) ++end;
        if (he[idx].reg == 0) {
            keysA.push_back(he[idx].key);
            triA_own.push_back(he[idx].tri);
        } else {
            keysB.push_back(he[idx].key);
            triB_own.push_back(he[idx].tri);
        }
        idx = end;
    }
    const int64_t eA = static_cast<int64_t>(keysA.size());
    const int64_t eB_only = static_cast<int64_t>(keysB.size());
    const int64_t e2 = eA + eB_only;
    st->eA = eA; st->e2 = e2;

    st->e2_u.resize(static_cast<size_t>(e2));
    st->e2_v.resize(static_cast<size_t>(e2));
    for (int64_t i = 0; i < eA; ++i) {
        st->e2_u[static_cast<size_t>(i)] = static_cast<int32_t>(keysA[static_cast<size_t>(i)] >> 32);
        st->e2_v[static_cast<size_t>(i)] = static_cast<int32_t>(keysA[static_cast<size_t>(i)] & 0xffffffffULL);
    }
    for (int64_t i = 0; i < eB_only; ++i) {
        st->e2_u[static_cast<size_t>(eA + i)] = static_cast<int32_t>(keysB[static_cast<size_t>(i)] >> 32);
        st->e2_v[static_cast<size_t>(eA + i)] = static_cast<int32_t>(keysB[static_cast<size_t>(i)] & 0xffffffffULL);
    }

    st->triA_e2.resize(static_cast<size_t>(mA) * 3);
    st->triB_e2.resize(static_cast<size_t>(mB) * 3);
    int32_t curA = 0, curB = 0;
    idx = 0;
    while (idx < nh) {
        size_t end = idx + 1;
        while (end < nh && he[end].key == he[idx].key) ++end;
        const int32_t eid = (he[idx].reg == 0) ? (curA++) : (static_cast<int32_t>(eA) + (curB++));
        for (size_t j = idx; j < end; ++j) {
            if (he[j].reg == 0) st->triA_e2[static_cast<size_t>(he[j].tri) * 3 + static_cast<size_t>(he[j].le)] = eid;
            else                st->triB_e2[static_cast<size_t>(he[j].tri) * 3 + static_cast<size_t>(he[j].le)] = eid;
        }
        idx = end;
    }

    auto map_segs = [&](const int64_t* seg, int64_t ns, bool in_A,
                        std::vector<int32_t>& out_eid, std::vector<int32_t>& out_tri) -> bool {
        out_eid.resize(static_cast<size_t>(ns));
        out_tri.resize(static_cast<size_t>(ns));
        const auto& ks = in_A ? keysA : keysB;
        const auto& ow = in_A ? triA_own : triB_own;
        const int32_t off = in_A ? 0 : static_cast<int32_t>(eA);
        for (int64_t s = 0; s < ns; ++s) {
            const uint64_t key = edge_key_undir(static_cast<int32_t>(seg[2 * s + 0]), static_cast<int32_t>(seg[2 * s + 1]));
            auto it = std::lower_bound(ks.begin(), ks.end(), key);
            if (it == ks.end() || *it != key) return false;
            const int32_t id = static_cast<int32_t>(it - ks.begin());
            out_eid[static_cast<size_t>(s)] = off + id;
            out_tri[static_cast<size_t>(s)] = ow[static_cast<size_t>(id)];
        }
        return true;
    };
    if (!map_segs(full_seg, n_full, true, st->full_eid, st->full_triA) ||
        !map_segs(step_seg, n_step, true, st->step_eid, st->step_triA) ||
        !map_segs(bot_seg, n_bot, false, st->bot_eid, st->bot_triB)) {
        return 0;
    }

    const int64_t n4 = static_cast<int64_t>(K0 + 1) * n2 + static_cast<int64_t>(K1) * n2A;
    const int64_t n_horiz = static_cast<int64_t>(K0 + 1) * e2 + static_cast<int64_t>(K1) * eA;
    const int64_t n_vert = static_cast<int64_t>(K0) * n2 + static_cast<int64_t>(K1) * n2A;
    const int64_t n_diag = static_cast<int64_t>(K0) * e2 + static_cast<int64_t>(K1) * eA;
    *out_n10 = n4 + n_horiz + n_vert + n_diag;
    *out_m4 = static_cast<int64_t>(3) * K0 * (mA + mB) + static_cast<int64_t>(3) * K1 * mA;
    *out_n_bf = 2 * (mA + mB) + static_cast<int64_t>(2) * (K0 + K1) * n_full
                + static_cast<int64_t>(2) * K1 * n_step + static_cast<int64_t>(2) * K0 * n_bot;
    *out_eA = eA;
    *out_e2 = e2;
    *out_state = own_.release();
    return 1;
    FM_CATCH(-1)
}

FM_API void fm_extrude_stepped_tet10_phase2(
    void* state_ptr,
    const double* uv,
    const int64_t* triA,
    const int64_t* triB,
    const int64_t* full_seg,
    const int32_t* full_fid,
    const int64_t* step_seg,
    const int32_t* step_fid,
    const int64_t* bot_seg,
    const int32_t* bot_fid,
    const double* frame,
    double H0,
    double H1,
    const int32_t* cyl_fids,
    const double* cyl_params,
    int32_t n_cyl,
    double* X10,
    int64_t* conn_gmsh,
    int64_t* conn_ccx,
    double* qual,
    int64_t* bf_el,
    int64_t* bf_k,
    int64_t* bf_c3,
    int64_t* bf_m3,
    int32_t* bf_fid,
    uint8_t* moved_u8
) {
    FM_TRY
    if (!state_ptr) return;
    auto* st = static_cast<SteppedT10State*>(static_cast<FmState*>(state_ptr));
    FmOwn own_(st);
    T10Out out{X10, conn_gmsh, conn_ccx, qual, bf_el, bf_k, bf_c3, bf_m3, bf_fid, moved_u8, cyl_fids, cyl_params, n_cyl};
    const int64_t n2 = st->n2, n2A = st->n2A, mA = st->mA, mB = st->mB;
    const int64_t eA = st->eA, e2 = st->e2;
    const int32_t K0 = st->K0, K1 = st->K1;

    const int64_t n4 = static_cast<int64_t>(K0 + 1) * n2 + static_cast<int64_t>(K1) * n2A;
    const int64_t n_horiz = static_cast<int64_t>(K0 + 1) * e2 + static_cast<int64_t>(K1) * eA;
    const int64_t n_vert = static_cast<int64_t>(K0) * n2 + static_cast<int64_t>(K1) * n2A;
    const int64_t off_h0 = n4;
    const int64_t off_v0 = n4 + n_horiz;
    const int64_t off_d0 = off_v0 + n_vert;

    auto layer_off = [&](int32_t l) -> int64_t {
        return (l <= K0) ? (static_cast<int64_t>(l) * n2)
                         : (static_cast<int64_t>(K0 + 1) * n2 + static_cast<int64_t>(l - K0 - 1) * n2A);
    };
    auto horiz_off = [&](int32_t l) -> int64_t {
        return off_h0 + ((l <= K0) ? (static_cast<int64_t>(l) * e2)
                                   : (static_cast<int64_t>(K0 + 1) * e2 + static_cast<int64_t>(l - K0 - 1) * eA));
    };
    auto vert_off = [&](int32_t l) -> int64_t {
        return off_v0 + ((l < K0) ? (static_cast<int64_t>(l) * n2)
                                  : (static_cast<int64_t>(K0) * n2 + static_cast<int64_t>(l - K0) * n2A));
    };
    auto diag_off = [&](int32_t l) -> int64_t {
        return off_d0 + ((l < K0) ? (static_cast<int64_t>(l) * e2)
                                  : (static_cast<int64_t>(K0) * e2 + static_cast<int64_t>(l - K0) * eA));
    };

    const double ox = frame[0], oy = frame[1], oz = frame[2];
    const double ux = frame[3], uy = frame[4], uz = frame[5];
    const double vx = frame[6], vy = frame[7], vz = frame[8];
    const double nx = frame[9], ny = frame[10], nz = frame[11];

    // 1. Corner coordinates X10[0..n4-1] (parallelized)
    for (int32_t l = 0; l <= K0 + K1; ++l) {
        const double z = (l <= K0) ? ((H0 * static_cast<double>(l)) / static_cast<double>(K0))
                                   : (H0 + (H1 * static_cast<double>(l - K0)) / static_cast<double>(K1));
        const double bx = ox + z * nx, by = oy + z * ny, bz = oz + z * nz;
        const int64_t nl = (l <= K0) ? n2 : n2A;
        double* dst = X10 + layer_off(l) * 3;
        sw_parallel_for(nl, 16384, [&](int64_t lo, int64_t hi) {
            for (int64_t i = lo; i < hi; ++i) {
                const double u = uv[2 * i + 0], v = uv[2 * i + 1];
                dst[3 * i + 0] = bx + u * ux + v * vx;
                dst[3 * i + 1] = by + u * uy + v * vy;
                dst[3 * i + 2] = bz + u * uz + v * vz;
            }
        });
    }

    // 2. Straight edge midpoints: horizontal, vertical, quad diagonals (parallelized)
    const int32_t* __restrict e2u = st->e2_u.data();
    const int32_t* __restrict e2v = st->e2_v.data();
    for (int32_t l = 0; l <= K0 + K1; ++l) {
        const double* Xl = X10 + layer_off(l) * 3;
        double* dst = X10 + horiz_off(l) * 3;
        const int64_t ne_l = (l <= K0) ? e2 : eA;
        sw_parallel_for(ne_l, 16384, [&](int64_t lo, int64_t hi) {
            for (int64_t ei = lo; ei < hi; ++ei) {
                const double* pa = Xl + static_cast<int64_t>(e2u[ei]) * 3;
                const double* pb = Xl + static_cast<int64_t>(e2v[ei]) * 3;
                dst[3 * ei + 0] = 0.5 * (pa[0] + pb[0]);
                dst[3 * ei + 1] = 0.5 * (pa[1] + pb[1]);
                dst[3 * ei + 2] = 0.5 * (pa[2] + pb[2]);
            }
        });
    }
    for (int32_t l = 0; l < K0 + K1; ++l) {
        const double* Xb = X10 + layer_off(l) * 3;
        const double* Xt = X10 + layer_off(l + 1) * 3;
        double* dst = X10 + vert_off(l) * 3;
        const int64_t n3 = ((l < K0) ? n2 : n2A) * 3;
        sw_parallel_for(n3, 49152, [&](int64_t lo, int64_t hi) {
            for (int64_t j = lo; j < hi; ++j) dst[j] = 0.5 * (Xb[j] + Xt[j]);
        });
    }
    for (int32_t l = 0; l < K0 + K1; ++l) {
        const double* Xb = X10 + layer_off(l) * 3;
        const double* Xt = X10 + layer_off(l + 1) * 3;
        double* dst = X10 + diag_off(l) * 3;
        const int64_t ne_l = (l < K0) ? e2 : eA;
        const bool odd = (l & 1) != 0;
        sw_parallel_for(ne_l, 16384, [&](int64_t lo, int64_t hi) {
            for (int64_t ei = lo; ei < hi; ++ei) {
                const int32_t ub = odd ? e2v[ei] : e2u[ei];
                const int32_t vt = odd ? e2u[ei] : e2v[ei];
                const double* pa = Xb + static_cast<int64_t>(ub) * 3;
                const double* pb = Xt + static_cast<int64_t>(vt) * 3;
                dst[3 * ei + 0] = 0.5 * (pa[0] + pb[0]);
                dst[3 * ei + 1] = 0.5 * (pa[1] + pb[1]);
                dst[3 * ei + 2] = 0.5 * (pa[2] + pb[2]);
            }
        });
    }

    // 3. Analytic projection of cylindrical wall midsides
    auto proj_wall_group = [&](const std::vector<int32_t>& eids, const int32_t* fids, int64_t ns, int32_t l_lo, int32_t l_hi) {
        for (int64_t s = 0; s < ns; ++s) {
            const double* cp = out.cyl_of(fids[s]);
            if (!cp) continue;
            const int64_t eid = eids[static_cast<size_t>(s)];
            for (int32_t l = l_lo; l <= l_hi; ++l) out.proj_cyl(horiz_off(l) + eid, cp);
            for (int32_t l = l_lo; l < l_hi; ++l) out.proj_cyl(diag_off(l) + eid, cp);
        }
    };
    proj_wall_group(st->full_eid, full_fid, st->n_full, 0, K0 + K1);
    proj_wall_group(st->step_eid, step_fid, st->n_step, K0, K0 + K1);
    proj_wall_group(st->bot_eid, bot_fid, st->n_bot, 0, K0);

    // 4. Emit conn_gmsh, conn_ccx, and tet4 quality in parallel (compute tet_q_fast only on first 2 layers per slab!)
    auto extrude_slab_par = [&](const int64_t* tris, const int32_t* te2, int64_t m_t, int32_t l, int64_t el_base, bool calc_q) {
        const PrismLayer L{layer_off(l), layer_off(l + 1), horiz_off(l), horiz_off(l + 1), vert_off(l), diag_off(l), (l & 1) != 0, calc_q};
        sw_parallel_for(m_t, 4096, [&](int64_t lo, int64_t hi) {
            for (int64_t i = lo; i < hi; ++i) out.emit_prism(L, tris + 3 * i, te2 + 3 * i, el_base + i * 3);
        });
    };
    const int64_t slab0_stride = (mA + mB) * 3;
    for (int32_t l = 0; l < K0; ++l) {
        const int64_t eb = static_cast<int64_t>(l) * slab0_stride;
        const bool calc_q = (l < 2);
        extrude_slab_par(triA, st->triA_e2.data(), mA, l, eb, calc_q);
        extrude_slab_par(triB, st->triB_e2.data(), mB, l, eb + mA * 3, calc_q);
        if (!calc_q) {
            std::memcpy(qual + eb, qual + static_cast<int64_t>(l & 1) * slab0_stride,
                        static_cast<size_t>(slab0_stride) * sizeof(double));
        }
    }
    const int64_t slab1_off = static_cast<int64_t>(K0) * slab0_stride;
    for (int32_t j = 0; j < K1; ++j) {
        const int32_t l = K0 + j;
        const int64_t eb = slab1_off + static_cast<int64_t>(j) * mA * 3;
        const bool calc_q = (j < 2);
        extrude_slab_par(triA, st->triA_e2.data(), mA, l, eb, calc_q);
        if (!calc_q) {
            std::memcpy(qual + eb, qual + slab1_off + static_cast<int64_t>(j & 1) * mA * 3,
                        static_cast<size_t>(mA) * 3 * sizeof(double));
        }
    }

    // 5. Emit exact boundary faces (caps first: bot, mid, top; then walls)
    for (int64_t i = 0; i < mA; ++i) out.emit_bf(3 * i, 0, st->fid_bot);
    for (int64_t j = 0; j < mB; ++j) out.emit_bf(3 * (mA + j), 0, st->fid_bot);
    const int64_t mid_base = static_cast<int64_t>(K0 - 1) * (mA + mB) * 3 + mA * 3;
    for (int64_t j = 0; j < mB; ++j) out.emit_bf(mid_base + 3 * j + 2, 2, st->fid_mid);
    const int64_t top_base = (static_cast<int64_t>(K0) * (mA + mB) + static_cast<int64_t>(K1 - 1) * mA) * 3;
    for (int64_t i = 0; i < mA; ++i) out.emit_bf(top_base + 3 * i + 2, 2, st->fid_top);

    auto emit_wall_group = [&](const int64_t* seg, const int32_t* fids, const std::vector<int32_t>& tri_own,
                               int64_t ns, int32_t l_lo, int32_t l_hi, bool is_B) {
        for (int32_t l = l_lo; l < l_hi; ++l) {
            const int64_t off_b = layer_off(l);
            const int64_t off_t = layer_off(l + 1);
            const int64_t slab_el = (l < K0)
                ? (static_cast<int64_t>(l) * (mA + mB) * 3 + (is_B ? mA * 3 : 0))
                : ((static_cast<int64_t>(K0) * (mA + mB) + static_cast<int64_t>(l - K0) * mA) * 3);
            const bool odd = (l & 1) != 0;
            for (int64_t s = 0; s < ns; ++s) {
                const int64_t base_el = slab_el + static_cast<int64_t>(tri_own[static_cast<size_t>(s)]) * 3;
                out.emit_wall(base_el, seg + 2 * s, off_b, off_t, odd, fids[s]);
            }
        }
    };
    emit_wall_group(full_seg, full_fid, st->full_triA, st->n_full, 0, K0 + K1, false);
    emit_wall_group(step_seg, step_fid, st->step_triA, st->n_step, K0, K0 + K1, false);
    emit_wall_group(bot_seg, bot_fid, st->bot_triB, st->n_bot, 0, K0, true);
    FM_CATCH()
}

// Zero-allocation exact 2-layer quality check for a uniform K-layer herringbone prism extrusion
// starting at layer parity l0. Mathematically identical to extruding all K layers and checking quality.
FM_API void fm_prism_layer_qual(
    const double* uv,
    const int64_t* tri2,
    int64_t m2,
    double dz,
    int32_t l0,
    int32_t K,
    double q_thresh,
    double* out_qmin,
    double* out_qmean,
    int64_t* out_nbad
) {
    FM_TRY
    if (m2 <= 0 || K <= 0 || dz <= 0.0) {
        *out_qmin = 0.0; *out_qmean = 0.0; *out_nbad = 1;
        return;
    }
    const int32_t n_even = ((l0 & 1) == 0) ? ((K + 1) / 2) : (K / 2);
    const int32_t n_odd  = K - n_even;
    auto eval_parity = [&](bool odd, double& qmin, double& qsum, int64_t& nbad) {
        qmin = 1e30; qsum = 0.0; nbad = 0;
        fms::Pool& pool = fms::Pool::get();
        const int nt = (m2 >= 8192) ? pool.threads() : 1;
        double t_min[8], t_sum[8];
        int64_t t_bad[8];
        pool.each(nt, [&](int t) {
            const int64_t lo = (m2 * t) / nt;
            const int64_t hi = (m2 * (t + 1)) / nt;
            double qm = 1e30, qs = 0.0;
            int64_t nb = 0;
            for (int64_t i = lo; i < hi; ++i) {
                const int64_t a = tri2[3 * i + 0], b = tri2[3 * i + 1], c = tri2[3 * i + 2];
                int64_t v0, v1, v2;
                if (!odd) {
                    if (a < b && a < c) { v0 = a; v1 = b; v2 = c; }
                    else if (b < c)     { v0 = b; v1 = c; v2 = a; }
                    else                { v0 = c; v1 = a; v2 = b; }
                } else {
                    if (a > b && a > c) { v0 = a; v1 = b; v2 = c; }
                    else if (b > c)     { v0 = b; v1 = c; v2 = a; }
                    else                { v0 = c; v1 = a; v2 = b; }
                }
                const double pc[6][3] = {
                    {uv[2 * v0], uv[2 * v0 + 1], 0.0},
                    {uv[2 * v1], uv[2 * v1 + 1], 0.0},
                    {uv[2 * v2], uv[2 * v2 + 1], 0.0},
                    {uv[2 * v0], uv[2 * v0 + 1], dz},
                    {uv[2 * v1], uv[2 * v1 + 1], dz},
                    {uv[2 * v2], uv[2 * v2 + 1], dz},
                };
                double q0, q1, q2;
                const bool case_a = (!odd) ? (v1 < v2) : (v1 > v2);
                if (case_a) {
                    q0 = tet_q_fast(pc[0], pc[1], pc[2], pc[5]);
                    q1 = tet_q_fast(pc[0], pc[1], pc[5], pc[4]);
                    q2 = tet_q_fast(pc[0], pc[4], pc[5], pc[3]);
                } else {
                    q0 = tet_q_fast(pc[0], pc[1], pc[2], pc[4]);
                    q1 = tet_q_fast(pc[0], pc[4], pc[2], pc[5]);
                    q2 = tet_q_fast(pc[0], pc[4], pc[5], pc[3]);
                }
                if (q0 < qm) qm = q0; if (q1 < qm) qm = q1; if (q2 < qm) qm = q2;
                qs += q0 + q1 + q2;
                if (!(q0 >= q_thresh)) ++nb;
                if (!(q1 >= q_thresh)) ++nb;
                if (!(q2 >= q_thresh)) ++nb;
            }
            t_min[t] = qm; t_sum[t] = qs; t_bad[t] = nb;
        });
        for (int t = 0; t < nt; ++t) {
            if (t_min[t] < qmin) qmin = t_min[t];
            qsum += t_sum[t];
            nbad += t_bad[t];
        }
    };

    double qmin = 1e30, qsum = 0.0;
    int64_t nbad = 0;
    if (n_even > 0) {
        double qm, qs; int64_t nb;
        eval_parity(false, qm, qs, nb);
        if (qm < qmin) qmin = qm;
        qsum += qs * static_cast<double>(n_even);
        nbad += nb * static_cast<int64_t>(n_even);
    }
    if (n_odd > 0) {
        double qm, qs; int64_t nb;
        eval_parity(true, qm, qs, nb);
        if (qm < qmin) qmin = qm;
        qsum += qs * static_cast<double>(n_odd);
        nbad += nb * static_cast<int64_t>(n_odd);
    }
    *out_qmin = qmin;
    *out_qmean = qsum / static_cast<double>(static_cast<int64_t>(K) * m2 * 3);
    *out_nbad = nbad;
    FM_CATCH()
}

// Parallel 1-pass uniform axial stretch X_out = X0 + ((d0_new + (s - d0_old)*ratio) - s) * n_hat
FM_API void fm_axial_scale(
    const double* X0,
    int64_t n,
    const double* n_hat,
    double d0_old,
    double H_old,
    double d0_new,
    double H_new,
    double* X_out
) {
    FM_TRY
    if (n <= 0) return;
    const double nx = n_hat[0], ny = n_hat[1], nz = n_hat[2];
    const double ratio_m1 = (H_new / H_old) - 1.0;
    const double shift = d0_new - d0_old * (H_new / H_old);
    sw_parallel_for(n, 16384, [&](int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) {
            const double x = X0[3 * i + 0], y = X0[3 * i + 1], z = X0[3 * i + 2];
            const double s = x * nx + y * ny + z * nz;
            const double ds = shift + s * ratio_m1;
            X_out[3 * i + 0] = x + ds * nx;
            X_out[3 * i + 1] = y + ds * ny;
            X_out[3 * i + 2] = z + ds * nz;
        }
    });
    FM_CATCH()
}

// Parallel 1-pass piecewise-linear 2-slab axial stretch
FM_API void fm_stepped_axial_scale(
    const double* X0,
    int64_t n,
    const double* n_hat,
    double z0,
    double z1,
    double H0,
    double H1,
    double z0n,
    double z1n,
    double H0n,
    double H1n,
    double* X_out
) {
    FM_TRY
    if (n <= 0) return;
    const double nx = n_hat[0], ny = n_hat[1], nz = n_hat[2];
    const double r0 = H0n / H0, r1 = H1n / H1;
    const double r0m1 = r0 - 1.0, r1m1 = r1 - 1.0;
    const double sh0 = z0n - z0 * r0, sh1 = z1n - z1 * r1;
    const double z1_cut = z1 + 1e-9;
    sw_parallel_for(n, 16384, [&](int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) {
            const double x = X0[3 * i + 0], y = X0[3 * i + 1], z = X0[3 * i + 2];
            const double s = x * nx + y * ny + z * nz;
            const double ds = (s <= z1_cut) ? (sh0 + s * r0m1) : (sh1 + s * r1m1);
            X_out[3 * i + 0] = x + ds * nx;
            X_out[3 * i + 1] = y + ds * ny;
            X_out[3 * i + 2] = z + ds * nz;
        }
    });
    FM_CATCH()
}

}  // extern "C"
