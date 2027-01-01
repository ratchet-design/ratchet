// Mesher of one CAD face.
//
// 1. The boundary points of the face are placed in a chart: a plane that carries topology only (exact orientation on an
//    integer grid) and a metric (first fundamental form) that carries lengths.
// 2. Constrained Delaunay triangulation of the boundary, segments recovered by flips (Sloan 1993), inside by parity.
// 3. Frontal-Delaunay refinement: Rebay, J. Comput. Phys. 106 (1993) 125-138, with the size-optimal points of Engwirda &
//    Ivers, Off-centre Steiner points for Delaunay-refinement on curved surfaces, arXiv:1501.04002, sections 3-4.
//    Lengths and the Delaunay test use the averaged vertex metric (Borouchaki, George, Hecht, Laug, Saltel 1997).
// 4. Optimisation in space: flips, and vertices moved by Newton steps on the sum of squared inverse mean ratios, which is
//    convex over the star (quadratic over linear terms); validity by the angle to the true surface normal.
#pragma once

#include <atomic>
#include <array>
#include <numeric>

#include "fm_surf_brep.hpp"
#include "fm_surf_size.hpp"

namespace fms {

// --- chart ------------------------------------------------------------------------------------------------------------

enum ChartKind { K_RAW, K_CONE, K_STEREO };


struct Chart {
    int kind = K_RAW;
    const Surface* s = nullptr;
    double su = 1, sv = 1;      // raw: chart = (su u, sv v)
    bool iso = false;           // lengths in the chart are lengths on the surface
    double sg = 1, as = 1, th0 = 0;  // cone: sign and size of the sine, middle angle
    V3 e1{}, e2{}, n{}; double R = 1;  // sphere from the far point of the middle direction n
    int hint[2] = {-1, -1};

    V2 map(double u, double v) const {
        if (kind == K_CONE) {
            double rho = (s->r1 + v * s->sa) / as, th = as * u - th0;
            return {sg * rho * std::sin(th), rho * std::cos(th)};
        }
        return {su * u, sv * v};
    }
    void unmap(V2 a, double& u, double& v) const {
        if (kind == K_CONE) {
            u = (std::atan2(sg * a.x, a.y) + th0) / as;
            v = (norm(a) * as - s->r1) / s->sa;
            return;
        }
        u = a.x / su; v = a.y / sv;
    }
    V2 from3(V3 p) const {  // plane and stereographic sphere: straight from the point
        if (kind == K_STEREO) {
            V3 d = p - s->o; d = (R / std::max(norm(d), 1e-300)) * d;
            double k = 2 * R / std::max(R + dot(d, n), 1e-9 * R);
            return {k * dot(d, e1), k * dot(d, e2)};
        }
        V3 d = p - s->o;
        return {dot(d, s->x) / su, dot(d, s->y) / sv};
    }
    // Position and first derivatives with respect to the chart; k (if asked) the largest curvature.
    void eval(V2 a, V3& p, V3& pa, V3& pb, double* k = nullptr) {
        if (kind == K_STEREO) {
            double q = 1 / (4 * R * R), kk = q * dot(a, a), il = 1 / (1 + kk);
            V3 N = a.x * e1 + a.y * e2 + (R * (1 - kk)) * n;
            p = s->o + il * N;
            double kx = 2 * q * a.x, ky = 2 * q * a.y;
            pa = il * (e1 - (R * kx) * n) - (il * il * kx) * N;
            pb = il * (e2 - (R * ky) * n) - (il * il * ky) * N;
            if (k) *k = 1 / R;
            return;
        }
        double u, v; unmap(a, u, v);
        SurfPt q; s->eval(u, v, k ? 2 : 1, q, hint);
        p = q.p;
        if (k) *k = Surface::kmax(q);
        if (kind == K_CONE) {
            double rho = std::max(norm(a), 1e-300), sn = sg * a.x / rho, cs = a.y / rho;
            V3 d = sg * q.v;
            double cu = std::cos(u), su_ = std::sin(u);
            V3 f = cu * s->y - su_ * s->x;
            pa = (sg * sn) * d + (sg * cs) * f;
            pb = cs * d - sn * f;
            return;
        }
        pa = (1 / su) * q.u; pb = (1 / sv) * q.v;
    }
};

static inline double kmax_at(const Surface& s, double u, double v, int* hint) {
    switch (s.type) {
    case S_PLANE: return 0;
    case S_CYLINDER: case S_SPHERE: return 1 / s.r1;
    case S_CONE: { double r = std::fabs(s.r1 + v * s.sa); return r > 0 ? std::fabs(s.ca) / r : 0; }
    case S_TORUS: { double c = std::cos(v), r = std::fabs(s.r1 + s.r2 * c); return std::max(1 / s.r2, r > 0 ? std::fabs(c) / r : 0); }
    }
    SurfPt q; s.eval(u, v, 2, q, hint);
    return Surface::kmax(q);
}

// --- triangulation ----------------------------------------------------------------------------------------------------

static inline int orient(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy) {
    int64_t x1 = bx - ax, y1 = by - ay, x2 = cx - ax, y2 = cy - ay;
    double l = (double)x1 * (double)y2, r = (double)y1 * (double)x2, d = l - r, e = 4.5e-16 * (std::fabs(l) + std::fabs(r));
    if (d > e) return 1;
    if (d < -e) return -1;
    __int128 q = (__int128)x1 * y2 - (__int128)y1 * x2;
    return (q > 0) - (q < 0);
}

struct Tri {
    int v[3], n[3];     // corners; neighbour across the edge opposite to corner i, or -1
    uint8_t c = 0;      // bit i: edge i is on the boundary or a slit
    uint8_t odd = 0;    // bit i: edge i separates inside from outside
    uint8_t st = 0;     // refinement: 0 too large, 1 fine, 2 cannot be improved
    uint8_t del = 0;
};

static inline double mean_ratio(V3 a, V3 b, V3 c, V3 n) {  // 1 equilateral, <= 0 turned against the surface normal n
    V3 u = b - a, v = c - a, w = c - b;
    double l = norm2(u) + norm2(v) + norm2(w);
    return l > 0 ? 3.4641016151377544 * dot(n, cross(u, v)) / l : 0.0;
}

struct FaceMesher {
    const SizeField* sf = nullptr;
    Chart ch;
    bool flat = false;       // plane: one normal

    // vertices: chart point (also on the integer grid), metric, size, point, normal, node (>= 0: boundary, -1: ours)
    std::vector<int64_t> X, Y;
    std::vector<V2> q;
    std::vector<V3> p, nr;
    std::vector<double> E, F, G, h;
    std::vector<double> hb;               // size from the boundary alone, before curvature and local sizes cut it
    std::vector<int> id, vt;
    std::vector<Tri> T;
    std::vector<int> freeT;
    double gx = 0, gy = 0, gs = 1;  // grid: chart = (gx, gy) + gs (X, Y)

    struct Seg { int a, b, e, k; };       // boundary piece between chart vertices, inside to the left; CAD edge, piece
    std::vector<Seg> seg;
    struct Conflict { int e, k; };
    std::vector<Conflict> bad;            // boundary pieces that cross or touch another one
    std::string note;
    bool turned = false;                  // the outer loop runs clockwise in the chart
    std::shared_ptr<Surface> own;         // a surface made for this face only
    int nbnd = 0;                         // boundary vertices come first
    std::vector<char> pole;               // per boundary vertex: it lies on an edge without length
    // Two copies of one node with nothing between them (a pole). On a seam the surface runs from one copy round to the other.
    bool folded(int a, int b) const { return id[a] >= 0 && id[a] == id[b] && pole[a] && pole[b]; }

    static int nx(int i) { return i == 2 ? 0 : i + 1; }
    static int pv(int i) { return i == 0 ? 2 : i - 1; }

    // -- input
    int add_vertex(V2 a, int node, double size, V3 pos) {
        q.push_back(a); id.push_back(node); h.push_back(size); p.push_back(pos);
        return (int)q.size() - 1;
    }
    void metric(int v, bool with_pos) {  // metric and normal at a vertex; the position is taken over only for our own points
        V3 P, a, b;
        ch.eval(q[v], P, a, b);
        if (with_pos) p[v] = P;
        E[v] = dot(a, a); F[v] = dot(a, b); G[v] = dot(b, b);
        V3 n = cross(a, b); double l = norm(n), s = std::sqrt(E[v] * G[v]);
        if (l > 1e-9 * s && l > 0 && std::min(E[v], G[v]) > 1e-10 * std::max({E[v], G[v], 1.0})) nr[v] = (1 / l) * n;
        else nr[v] = {0, 0, 0};  // pole, apex
        double lo = 1e-10 * (E[v] + G[v]) + 1e-300;
        if (E[v] < lo) E[v] = lo;
        if (G[v] < lo) G[v] = lo;
        if (F[v] * F[v] > 0.9999 * E[v] * G[v]) F[v] = (F[v] < 0 ? -0.9999 : 0.9999) * std::sqrt(E[v] * G[v]);
    }
    int orv(int a, int b, int c) const { return orient(X[a], Y[a], X[b], Y[b], X[c], Y[c]); }
    int orp(int a, int b, int64_t x, int64_t y) const { return orient(X[a], Y[a], X[b], Y[b], x, y); }

    // -- mesh surgery
    int new_tri() {
        if (!freeT.empty()) { int t = freeT.back(); freeT.pop_back(); T[t] = Tri{}; return t; }
        T.push_back(Tri{}); return (int)T.size() - 1;
    }
    void link(int t, int i, int u, int old) {  // u's edge that pointed to `old` now points to t
        T[t].n[i] = u;
        if (u < 0) return;
        for (int j = 0; j < 3; ++j) if (T[u].n[j] == old) { T[u].n[j] = t; return; }
    }
    static void put(Tri& t, int i, uint8_t c, uint8_t odd) {
        t.c = (uint8_t)((t.c & ~(1 << i)) | (c << i)); t.odd = (uint8_t)((t.odd & ~(1 << i)) | (odd << i));
    }
    // Edge i of t = (a, b, c) with a opposite; the neighbour is (d, c, b). Afterwards t = (a, b, d), u = (a, d, c).
    int flip_edge(int t, int i) {
        Tri& A = T[t]; int u = A.n[i]; Tri& B = T[u];
        int j = B.n[0] == t ? 0 : (B.n[1] == t ? 1 : 2);
        int a = A.v[i], b = A.v[nx(i)], c = A.v[pv(i)], d = B.v[j];
        // edges: ab = A.pv(i), ca = A.nx(i); B: v[j] = d, v[nx] = c, v[pv] = b; edge db = B.nx(j), dc = B.pv(j)
        int nab = A.n[pv(i)], nca = A.n[nx(i)], ndb = B.n[nx(j)], ncd = B.n[pv(j)];
        uint8_t cab = (A.c >> pv(i)) & 1, cca = (A.c >> nx(i)) & 1, cdb = (B.c >> nx(j)) & 1, ccd = (B.c >> pv(j)) & 1;
        uint8_t oab = (A.odd >> pv(i)) & 1, oca = (A.odd >> nx(i)) & 1, odb = (B.odd >> nx(j)) & 1, ocd = (B.odd >> pv(j)) & 1;
        A.v[0] = a; A.v[1] = b; A.v[2] = d;
        B.v[0] = a; B.v[1] = d; B.v[2] = c;
        A.c = A.odd = B.c = B.odd = 0;
        // A = (a, b, d): edge 0 = bd, 1 = da, 2 = ab.  B = (a, d, c): edge 0 = dc, 1 = ca, 2 = ad
        link(t, 0, ndb, u); put(A, 0, cdb, odb);
        A.n[1] = u;
        A.n[2] = nab; put(A, 2, cab, oab);
        B.n[0] = ncd; put(B, 0, ccd, ocd);
        link(u, 1, nca, t); put(B, 1, cca, oca);
        B.n[2] = t;
        vt[a] = t; vt[b] = t; vt[d] = t; vt[c] = u;
        return u;
    }
    bool convex(int t, int i, int d) const {  // may edge i be flipped (chart)
        const Tri& A = T[t];
        int a = A.v[i], b = A.v[nx(i)], c = A.v[pv(i)];
        return orv(a, b, d) > 0 && orv(a, d, c) > 0;
    }
    int opposite(int t, int i) const {
        int u = T[t].n[i];
        const Tri& B = T[u];
        return B.v[B.n[0] == t ? 0 : (B.n[1] == t ? 1 : 2)];
    }
    // Delaunay test in the averaged metric of the four corners: does edge bc give way to ad
    bool not_delaunay(int a, int b, int c, int d) const {
        double e = 1, f = 0, g = 1;
        if (!ch.iso && refining) { e = E[a] + E[b] + E[c] + E[d]; f = F[a] + F[b] + F[c] + F[d]; g = G[a] + G[b] + G[c] + G[d]; }
        V2 ab = q[b] - q[a], ac = q[c] - q[a], dc = q[c] - q[d], db = q[b] - q[d];
        auto in = [&](V2 x, V2 y) { return e * x.x * y.x + f * (x.x * y.y + x.y * y.x) + g * x.y * y.y; };
        double c1 = cross(ab, ac), c2 = cross(dc, db), d1 = in(ab, ac), d2 = in(dc, db);
        double s1 = c1 * d2, s2 = c2 * d1;
        return s1 + s2 < -1e-9 * (std::fabs(s1) + std::fabs(s2) + (c1 + c2) * (std::fabs(d1) + std::fabs(d2)) * 1e-3);
    }
    std::vector<int> stk;
    void legalize(int v) {  // triangles on the stack have v as a corner
        int guard = 0;
        while (!stk.empty()) {
            int t = stk.back(); stk.pop_back();
            int i = T[t].v[0] == v ? 0 : (T[t].v[1] == v ? 1 : 2);
            if (T[t].v[i] != v || T[t].n[i] < 0 || ((T[t].c >> i) & 1)) continue;
            int d = opposite(t, i);
            if (!not_delaunay(v, T[t].v[nx(i)], T[t].v[pv(i)], d) || !convex(t, i, d)) continue;
            if (++guard > 4000) { stk.clear(); return; }
            int u = flip_edge(t, i);
            stk.push_back(u); stk.push_back(t);
        }
    }
    // Triangle with the grid point (x, y); on: the edge it lies on, or -1, or 4 + corner. -1: not reached.
    int locate(int64_t x, int64_t y, int t, bool stop, int& on) const {
        int prev = -1;
        const int cap = 64 + 4 * (int)std::sqrt((double)T.size()) + (int)T.size() / 2;
        for (int step = 0; step < cap; ++step) {
            const Tri& A = T[t];
            int s[3], go = -1, blocked = 0;
            for (int k = 0; k < 3; ++k) {
                int i = (k + step) % 3;
                s[i] = orp(A.v[nx(i)], A.v[pv(i)], x, y);
                if (s[i] < 0) {
                    if (A.n[i] < 0 || (stop && ((A.c >> i) & 1))) { blocked = 1; continue; }
                    if (go < 0 || A.n[go] == prev) go = i;
                    if (A.n[go] != prev) break;
                }
            }
            if (go < 0) {
                if (blocked) return -1;
                on = -1;
                int z = (s[0] == 0) + (s[1] == 0) + (s[2] == 0);
                if (z == 1) on = s[0] == 0 ? 0 : (s[1] == 0 ? 1 : 2);
                if (z >= 2) on = 4 + (s[0] != 0 ? 0 : (s[1] != 0 ? 1 : 2));
                return t;
            }
            prev = t; t = A.n[go];
        }
        return -1;
    }
    void insert(int v, int t, int on) {
        stk.clear();
        if (on < 0) {
            Tri A = T[t];
            int t1 = new_tri(), t2 = new_tri();
            int a = A.v[0], b = A.v[1], c = A.v[2];
            T[t] = Tri{}; T[t].v[0] = v; T[t].v[1] = b; T[t].v[2] = c;
            T[t1].v[0] = v; T[t1].v[1] = c; T[t1].v[2] = a;
            T[t2].v[0] = v; T[t2].v[1] = a; T[t2].v[2] = b;
            T[t].n[0] = A.n[0]; put(T[t], 0, A.c & 1, A.odd & 1);
            link(t1, 0, A.n[1], t); put(T[t1], 0, (A.c >> 1) & 1, (A.odd >> 1) & 1);
            link(t2, 0, A.n[2], t); put(T[t2], 0, (A.c >> 2) & 1, (A.odd >> 2) & 1);
            T[t].n[1] = t1; T[t].n[2] = t2; T[t1].n[1] = t2; T[t1].n[2] = t; T[t2].n[1] = t; T[t2].n[2] = t1;
            vt[v] = t; vt[a] = t1; vt[b] = t; vt[c] = t;
            stk.push_back(t2); stk.push_back(t1); stk.push_back(t);
        } else {  // on edge `on`: (a, b, c) with a opposite, neighbour (d, c, b)
            Tri A = T[t]; int i = on, u = A.n[i];
            int a = A.v[i], b = A.v[nx(i)], c = A.v[pv(i)];
            uint8_t cc = (A.c >> i) & 1, oo = (A.odd >> i) & 1;
            int t1 = new_tri();
            // t = (v, a, b), t1 = (v, c, a)
            T[t] = Tri{}; T[t].v[0] = v; T[t].v[1] = a; T[t].v[2] = b;
            T[t1].v[0] = v; T[t1].v[1] = c; T[t1].v[2] = a;
            T[t].n[0] = A.n[pv(i)]; put(T[t], 0, (A.c >> pv(i)) & 1, (A.odd >> pv(i)) & 1);
            link(t1, 0, A.n[nx(i)], t); put(T[t1], 0, (A.c >> nx(i)) & 1, (A.odd >> nx(i)) & 1);
            T[t].n[2] = t1; T[t1].n[1] = t;
            put(T[t], 1, cc, oo); put(T[t1], 2, cc, oo);
            T[t].n[1] = T[t1].n[2] = -1;
            vt[v] = t; vt[a] = t; vt[b] = t; vt[c] = t1;
            stk.push_back(t1); stk.push_back(t);
            if (u >= 0) {
                Tri B = T[u]; int j = B.n[0] == t ? 0 : (B.n[1] == t ? 1 : 2);
                int d = B.v[j], u1 = new_tri();
                // u = (v, b, d), u1 = (v, d, c)
                T[u] = Tri{}; T[u].v[0] = v; T[u].v[1] = b; T[u].v[2] = d;
                T[u1].v[0] = v; T[u1].v[1] = d; T[u1].v[2] = c;
                T[u].n[0] = B.n[nx(j)]; put(T[u], 0, (B.c >> nx(j)) & 1, (B.odd >> nx(j)) & 1);
                link(u1, 0, B.n[pv(j)], u); put(T[u1], 0, (B.c >> pv(j)) & 1, (B.odd >> pv(j)) & 1);
                T[u].n[1] = u1; T[u1].n[2] = u;
                T[u].n[2] = t; T[t].n[1] = u; put(T[u], 2, cc, oo);
                T[u1].n[1] = t1; T[t1].n[2] = u1; put(T[u1], 1, cc, oo);
                vt[d] = u; vt[c] = t1;
                stk.push_back(u1); stk.push_back(u);
            }
        }
        if (legal) legalize(v);
    }
    bool legal = true;       // restore the Delaunay property after an insertion
    template <class Fn> void star(int v, Fn fn) const {  // fn(triangle, index of v), counter-clockwise, all of them
        int t0 = vt[v], t = t0, guard = 0;
        do {
            int i = T[t].v[0] == v ? 0 : (T[t].v[1] == v ? 1 : 2);
            fn(t, i);
            t = T[t].n[nx(i)];
        } while (t >= 0 && t != t0 && ++guard < 100000);
        if (t >= 0) return;
        t = t0;
        for (;;) {
            int i = T[t].v[0] == v ? 0 : (T[t].v[1] == v ? 1 : 2);
            t = T[t].n[pv(i)];
            if (t < 0 || ++guard > 100000) return;
            fn(t, T[t].v[0] == v ? 0 : (T[t].v[1] == v ? 1 : 2));
        }
    }
    mutable int64_t walked = 0;  // triangles find_edge has looked at
    bool find_edge(int a, int b, int& t, int& i) const {
        int ft = -1, fi = 0;
        star(a, [&](int s, int k) {
            ++walked;
            if (T[s].v[nx(k)] == b) { ft = s; fi = pv(k); }
            else if (T[s].v[pv(k)] == b) { if (ft < 0) { ft = s; fi = nx(k); } }
        });
        t = ft; i = fi;
        return ft >= 0;
    }
    void mark(int t, int i, bool toggle) {
        auto one = [&](int s, int k) { T[s].c |= (uint8_t)(1 << k); if (toggle) T[s].odd ^= (uint8_t)(1 << k); };
        one(t, i);
        int u = T[t].n[i];
        if (u >= 0) one(u, T[u].n[0] == t ? 0 : (T[u].n[1] == t ? 1 : 2));
    }

    bool refining = false;

    // Constrained Delaunay triangulation of the boundary. False: `bad` names the pieces to split, or `note` says why not.
    bool triangulate() {
        bad.clear();
        nbnd = (int)q.size();
        if (nbnd < 3) { note = "fewer than three boundary points"; return false; }
        double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
        for (auto& a : q) { x0 = std::min(x0, a.x); x1 = std::max(x1, a.x); y0 = std::min(y0, a.y); y1 = std::max(y1, a.y); }
        double w = std::max(x1 - x0, y1 - y0);
        if (!(w > 0) || !std::isfinite(w)) { note = "the boundary has no extent"; return false; }
        gs = w / 549755813888.0;  // 2^39
        gx = 0.5 * (x0 + x1); gy = 0.5 * (y0 + y1);
        X.resize(nbnd); Y.resize(nbnd);
        for (int i = 0; i < nbnd; ++i) {
            X[i] = std::llround((q[i].x - gx) / gs); Y[i] = std::llround((q[i].y - gy) / gs);
        }
        vt.assign(nbnd, -1);
        T.clear(); freeT.clear();
        T.reserve(2 * nbnd + 16);
        // enclosing square
        const int64_t B = (int64_t)1 << 41;
        int s0 = nbnd;
        for (int k = 0; k < 4; ++k) {
            X.push_back(k == 0 || k == 3 ? -B : B); Y.push_back(k < 2 ? -B : B);
            q.push_back({gx + gs * (double)X.back(), gy + gs * (double)Y.back()});
            vt.push_back(-1);
        }
        T.resize(2);
        T[0].v[0] = s0; T[0].v[1] = s0 + 1; T[0].v[2] = s0 + 2; T[0].n[0] = -1; T[0].n[1] = 1; T[0].n[2] = -1;
        T[1].v[0] = s0; T[1].v[1] = s0 + 2; T[1].v[2] = s0 + 3; T[1].n[0] = -1; T[1].n[1] = -1; T[1].n[2] = 0;
        vt[s0] = 0; vt[s0 + 1] = 0; vt[s0 + 2] = 0; vt[s0 + 3] = 1;
        refining = false;
        // coarse to fine along the loops: every point starts its search at a neighbour that is already in
        std::vector<int> twin(nbnd, -1);
        int top = 1; while (top < nbnd) top <<= 1;
        for (int step = top; step >= 1; step >>= 1)
            for (int i = step == top ? 0 : step; i < nbnd; i += step == top ? top : 2 * step) {
                int from = step == top ? 0 : vt[i - step >= 0 && vt[i - step] >= 0 ? i - step : (twin[i - step] >= 0 ? twin[i - step] : s0)];
                int on, t = locate(X[i], Y[i], from, false, on);
                if (t < 0) { note = "a boundary point was not found in the triangulation"; return cut(s0); }
                if (on >= 4) { twin[i] = T[t].v[on - 4]; continue; }
                insert(i, t, on);
            }
        // two boundary points on one spot: the pieces around them must be split, or the face is pinched there
        std::vector<char> two(nbnd, 0); bool any = false;
        for (int i = 0; i < nbnd; ++i) if (twin[i] >= 0) two[i] = two[twin[i]] = any = true;
        if (any) for (auto& s : seg) if (two[s.a] || two[s.b]) bad.push_back({s.e, s.k});
        if (!bad.empty()) return cut(s0);
        for (size_t k = 0; k < seg.size(); ++k) recover(seg[k].a, seg[k].b, (int)k);
        if (!bad.empty()) return cut(s0);
        // inside by parity from the outer square
        std::vector<int8_t> in(T.size(), -1);
        std::vector<int> st{vt[s0]}; in[vt[s0]] = 0;
        while (!st.empty()) {
            int t = st.back(); st.pop_back();
            for (int i = 0; i < 3; ++i) {
                int u = T[t].n[i];
                if (u < 0 || in[u] >= 0) continue;
                in[u] = (int8_t)(in[t] ^ ((T[t].odd >> i) & 1)); st.push_back(u);
            }
        }
        // compact: only the inside stays
        std::vector<int> nw(T.size(), -1); int k = 0;
        for (size_t t = 0; t < T.size(); ++t) if (in[t] == 1) nw[t] = k++;
        if (!k) { note = "the boundary encloses nothing"; return cut(s0); }
        for (size_t t = 0; t < T.size(); ++t) {
            if (nw[t] < 0) continue;
            Tri A = T[t];
            for (int i = 0; i < 3; ++i) A.n[i] = A.n[i] >= 0 ? nw[A.n[i]] : -1;
            T[nw[t]] = A;
        }
        T.resize(k);
        cut(s0);
        std::fill(vt.begin(), vt.end(), -1);
        for (int t = 0; t < k; ++t) for (int i = 0; i < 3; ++i) vt[T[t].v[i]] = t;
        return true;
    }
    bool cut(int n) { X.resize(n); Y.resize(n); q.resize(n); vt.resize(n); return false; }

    void pieces_at(int a) { for (auto& s : seg) if (s.a == a || s.b == a) bad.push_back({s.e, s.k}); }
    std::vector<std::vector<int>> onseg;
    void clash(int k, int t, int i) {  // piece k crosses the constrained edge i of t
        bad.push_back({seg[k].e, seg[k].k});
        int a = T[t].v[nx(i)], b = T[t].v[pv(i)];
        for (auto& s : seg) if ((s.a == a && s.b == b) || (s.a == b && s.b == a)) { bad.push_back({s.e, s.k}); return; }
    }
    void recover(int a, int b, int k) {
        int t, i;
        if (a == b) return;
        if (find_edge(a, b, t, i)) { mark(t, i, true); return; }
        // triangles crossed on the way from a to b
        std::vector<std::pair<int, int>> cr;
        int ft = -1, fi = 0, through = -1;
        star(a, [&](int s, int c) {
            int r = T[s].v[nx(c)], l = T[s].v[pv(c)];
            int o1 = orv(a, b, r), o2 = orv(a, b, l);
            if (o1 < 0 && o2 > 0 && orv(r, l, b) <= 0) { ft = s; fi = c; }
            if (o1 == 0 && ahead(a, b, r)) through = r;
            if (o2 == 0 && ahead(a, b, l)) through = l;
        });
        if (through >= 0) { pieces_at(through); bad.push_back({seg[k].e, seg[k].k}); return; }
        if (ft < 0) { bad.push_back({seg[k].e, seg[k].k}); return; }
        t = ft; i = fi;
        for (int guard = 0; guard < 1000000; ++guard) {
            if ((T[t].c >> i) & 1) { clash(k, t, i); return; }
            int r = T[t].v[nx(i)], l = T[t].v[pv(i)];
            cr.push_back({r, l});
            int u = T[t].n[i], d = opposite(t, i);
            if (d == b) break;
            int o = orv(a, b, d);
            if (o == 0) { pieces_at(d); bad.push_back({seg[k].e, seg[k].k}); return; }
            int j = T[u].v[0] == d ? 0 : (T[u].v[1] == d ? 1 : 2);
            // u = (d, l, r): leave through l-d when d is right of ab, through d-r when it is left
            t = u; i = o < 0 ? (T[u].v[nx(j)] == r ? nx(j) : pv(j)) : (T[u].v[nx(j)] == l ? nx(j) : pv(j));
        }
        std::vector<std::pair<int, int>> made;
        // Folded boundaries: one piece may cross 20000 edges between fans of 20000 triangles. Halving it is quicker than flipping on.
        const int64_t most = 20000000;
        size_t head = 0, cap = 50 * cr.size() + 10 * cr.size() * cr.size() + 100, n = 0;
        while (head < cr.size()) {
            if (++n > cap || walked > most) { bad.push_back({seg[k].e, seg[k].k}); return; }
            auto e = cr[head++];
            if (!find_edge(e.first, e.second, t, i)) continue;
            int d = opposite(t, i), c = T[t].v[i];
            if (!convex(t, i, d)) { cr.push_back(e); continue; }
            flip_edge(t, i);
            if (c != a && c != b && d != a && d != b && orv(a, b, c) * orv(a, b, d) < 0) cr.push_back({c, d});
            else made.push_back({c, d});
        }
        if (!find_edge(a, b, t, i)) { bad.push_back({seg[k].e, seg[k].k}); return; }
        mark(t, i, true);
        for (int round = 0; round < 8; ++round) {
            bool any = false;
            for (auto& e : made) {
                if (walked > most) return;
                if ((e.first == a && e.second == b) || (e.first == b && e.second == a)) continue;
                if (!find_edge(e.first, e.second, t, i) || T[t].n[i] < 0 || ((T[t].c >> i) & 1)) continue;
                int d = opposite(t, i), c = T[t].v[i];
                if (not_delaunay(c, T[t].v[nx(i)], T[t].v[pv(i)], d) && convex(t, i, d)) { flip_edge(t, i); e = {c, d}; any = true; }
            }
            if (!any) break;
        }
    }
    bool ahead(int a, int b, int c) const {
        return (double)(X[c] - X[a]) * (double)(X[b] - X[a]) + (double)(Y[c] - Y[a]) * (double)(Y[b] - Y[a]) > 0;
    }

    // -- refinement
    double dist_m(int a, int b) const {  // length of ab in the averaged metric
        V2 d = q[b] - q[a];
        if (ch.iso) return norm(d);
        double e = 0.5 * (E[a] + E[b]), f = 0.5 * (F[a] + F[b]), g = 0.5 * (G[a] + G[b]);
        return std::sqrt(std::max(0.0, e * d.x * d.x + 2 * f * d.x * d.y + g * d.y * d.y));
    }
    struct Frame { double a, b, c; };  // (x, y) -> (a x + b y, c y): chart to a local plane with true lengths
    Frame frame(int i, int j, int k) const {
        if (ch.iso) return {1, 0, 1};
        double e = (E[i] + E[j] + E[k]) / 3, f = (F[i] + F[j] + F[k]) / 3, g = (G[i] + G[j] + G[k]) / 3;
        double a = std::sqrt(e), b = f / a;
        return {a, b, std::sqrt(std::max(g - b * b, 1e-12 * g))};
    }
    static V2 to(const Frame& f, V2 d) { return {f.a * d.x + f.b * d.y, f.c * d.y}; }
    static V2 back(const Frame& f, V2 d) { double y = d.y / f.c; return {(d.x - f.b * y) / f.a, y}; }

    double okr = 1.2;  // a triangle is fine up to this times the radius of the wanted equilateral one
    void grade(int t) {
        Tri& A = T[t];
        int a = A.v[0], b = A.v[1], c = A.v[2];
        if (folded(a, b) || folded(b, c) || folded(c, a)) { A.st = 1; return; }
        Frame f = frame(a, b, c);
        V2 u = to(f, q[b] - q[a]), v = to(f, q[c] - q[a]), w = v - u;
        double ar = cross(u, v), hh = (h[a] + h[b] + h[c]) / 3;
        double r2 = dot(u, u) * dot(v, v) * dot(w, w) / (4 * ar * ar);
        A.st = r2 * 3 <= okr * okr * hh * hh ? 1 : 0;
    }
    std::vector<int> que; size_t qh = 0;
    void push_active(int t) {
        if (T[t].st) return;
        for (int i = 0; i < 3; ++i) if (((T[t].c >> i) & 1) || T[t].n[i] < 0 || T[T[t].n[i]].st) { que.push_back(t); return; }
    }
    // Size-optimal point over edge i of t, in the chart. False: none on this side.
    bool front_point(int t, int i, V2& x, double& hx) {
        const Tri& A = T[t];
        int c = A.v[i], a = A.v[nx(i)], b = A.v[pv(i)];
        Frame f = frame(a, b, c);
        V2 B = to(f, q[b] - q[a]), C = to(f, q[c] - q[a]), m = 0.5 * B;
        double l = norm(B), pp = 0.5 * l;
        if (!(l > 0)) return false;
        V2 e{-B.y / l, B.x / l};  // to the side of c
        double hc = dot(C - m, e);
        double qd = (dot(C - m, C - m) - pp * pp) / (2 * hc);  // distance of the circumcentre
        if (!(qd > 0.3 * pp)) return false;
        double hab = 0.5 * (h[a] + h[b]), ht = 0.5 * (hab + hx);
        double d = pp < ht ? std::min(std::sqrt(ht * ht - pp * pp), 0.8660254037844386 * ht) : pp;
        d = std::max(d, 0.5 * pp);
        if (d > qd) d = qd;
        V2 dq = back(f, m + d * e);
        x = q[a] + dq;
        if (!ch.iso) {  // the metric changes on the way: put the point at the wanted distance in space
            double want = std::sqrt(d * d + pp * pp);
            V3 P, Pa, Pb; ch.eval(x, P, Pa, Pb);
            V3 ra = P - p[a], rb = P - p[b];
            double la = norm(ra), lb = norm(rb);
            if (la > 0.2 * want && lb > 0.2 * want) {
                double j00 = dot(ra, Pa) / la, j01 = dot(ra, Pb) / la, j10 = dot(rb, Pa) / lb, j11 = dot(rb, Pb) / lb;
                double det = j00 * j11 - j01 * j10, r0 = want - la, r1 = want - lb;
                double sc = std::fabs(j00 * j11) + std::fabs(j01 * j10);
                if (std::fabs(det) > 0.1 * sc) {
                    V2 s{(r0 * j11 - r1 * j01) / det, (j00 * r1 - j10 * r0) / det};
                    double sl = norm(to(f, s));
                    if (sl > 0.3 * want) s = (0.3 * want / sl) * s;
                    x = x + s;
                }
            }
        }
        return true;
    }
    double seg_height(int r, int s, V2 x, const Frame& f) const {  // distance of x to edge rs (huge beside it)
        V2 u = to(f, q[s] - q[r]), w = to(f, x - q[r]);
        double l2 = dot(u, u), t = dot(u, w);
        if (!(l2 > 0) || t < 0 || t > l2) return 1e300;
        return std::fabs(cross(u, w)) / std::sqrt(l2);
    }
    // Puts a new vertex at x unless it is too close to what is there.
    bool try_insert(int t, V2 x, double hguess) {
        int64_t ix = std::llround((x.x - gx) / gs), iy = std::llround((x.y - gy) / gs);
        const int64_t lim = (int64_t)1 << 41;
        if (ix <= -lim || ix >= lim || iy <= -lim || iy >= lim) return false;
        int on, s = locate(ix, iy, t, true, on);
        if (s < 0 || on >= 4) return false;
        if (on >= 0 && (((T[s].c >> on) & 1) || T[s].n[on] < 0)) return false;
        x = {gx + gs * (double)ix, gy + gs * (double)iy};
        const Tri& A = T[s];
        // size: linear between the corners, cut by curvature and local sizes
        double ar = cross(q[A.v[1]] - q[A.v[0]], q[A.v[2]] - q[A.v[0]]);
        double w1 = cross(x - q[A.v[0]], q[A.v[2]] - q[A.v[0]]) / ar, w2 = cross(q[A.v[1]] - q[A.v[0]], x - q[A.v[0]]) / ar;
        if (!(ar > 0)) w1 = w2 = 1. / 3;
        const double from = (1 - w1 - w2) * hb[A.v[0]] + w1 * hb[A.v[1]] + w2 * hb[A.v[2]];
        double hh = from;
        V3 P, Pa, Pb; double k = 0;
        ch.eval(x, P, Pa, Pb, sf->curv > 0 && !flat ? &k : nullptr);
        if (!(norm2(P - mid) < far2)) { away = true; return false; }
        if (k > 0) hh = std::min(hh, sf->curvature(k));
        if (sf->local()) hh = std::min(hh, sf->at(P));
        for (int v : A.v) if (h[v] < hb[v] && h[v] < hh) hh = std::min(hh, h[v] + grow * dist(P, p[v]));
        // too close
        double e = dot(Pa, Pa), ff = dot(Pa, Pb), g = dot(Pb, Pb), a = std::sqrt(std::max(e, 1e-300)), b = ff / a;
        Frame f{a, b, std::sqrt(std::max(g - b * b, 1e-12 * g + 1e-300))};
        if (ch.iso) f = {1, 0, 1};
        double lo = 0.6 * std::min(hh, hguess);
        auto close_v = [&](int v) { return norm2(P - p[v]) < lo * lo; };
        for (int i = 0; i < 3; ++i) {
            if (close_v(A.v[i])) return false;
            if (((A.c >> i) & 1) || A.n[i] < 0) { if (seg_height(A.v[nx(i)], A.v[pv(i)], x, f) < clear * hh) return false; continue; }
            int u = A.n[i];
            const Tri& B = T[u]; int j = B.n[0] == s ? 0 : (B.n[1] == s ? 1 : 2);
            if (close_v(B.v[j])) return false;
            for (int m = nx(j), z = 0; z < 2; ++z, m = nx(m))
                if ((((B.c >> m) & 1) || B.n[m] < 0) && seg_height(B.v[nx(m)], B.v[pv(m)], x, f) < clear * hh) return false;
        }
        int v = add_vertex(x, -1, hh, P);
        hb.resize(q.size()); hb[v] = from;
        X.push_back(ix); Y.push_back(iy); vt.push_back(-1);
        E.push_back(e); F.push_back(ff); G.push_back(g);
        V3 n = cross(Pa, Pb); double l = norm(n);
        nr.push_back(l > 0 ? (1 / l) * n : V3{0, 0, 0});
        if (!(l > 1e-9 * std::sqrt(e * g))) metric(v, false);
        insert(v, s, on);
        count(256);
        return true;
    }
    V3 mid{0, 0, 0}; double far2 = 1e300;  // no point of the part is farther than this (squared) from mid ...
    bool away = false;                     // ... but one of this face would be: its surface is damaged
    struct Budget { std::atomic<int64_t> used{0}; int64_t most = 0; bool spent() const { return used > most; } };
    Budget* budget = nullptr;              // inner points of all faces together
    int fresh = 0;                         // not yet in used
    void count(int every) { if (budget && ++fresh >= every) { budget->used += fresh; fresh = 0; } }
    double grow = 0.5;   // largest slope of the size
    double clear = 0.4;  // least height over a boundary edge, times the size

    struct Mid { V2 x; int64_t ix, iy; V3 P; double w; };
    // Point on the surface over the middle of the inner edge i of t. False: no room on the grid.
    bool middle(int t, int i, Mid& o) {
        int a = T[t].v[nx(i)], b = T[t].v[pv(i)], c = T[t].v[i], d = opposite(t, i);
        V2 m = 0.5 * (q[a] + q[b]);
        V3 P, Pa, Pb;
        double w = 0.5;
        for (int k = 0; k < 4; ++k) {  // equal distance to both ends in space
            ch.eval(m, P, Pa, Pb);
            double la = dist(P, p[a]), lb = dist(P, p[b]);
            if (!(la + lb > 0)) break;
            w = clampd(w + 0.5 * (lb - la) / (la + lb), 0.2, 0.8);
            m = q[a] + w * (q[b] - q[a]);
        }
        const V2 g0 = m;
        for (int k = 0; k < 8; ++k) {  // the rounded point may leave the edge a little: it must stay inside both triangles
            int64_t ix = std::llround((m.x - gx) / gs), iy = std::llround((m.y - gy) / gs);
            int s1 = orp(c, a, ix, iy), s2 = orp(b, c, ix, iy), s3 = orp(a, d, ix, iy), s4 = orp(d, b, ix, iy);
            if (s1 <= 0 || s2 <= 0 || s3 <= 0 || s4 <= 0) { m = g0 + (k % 2 ? -1.0 : 1.0) * 0.05 * (k / 2 + 1) * (q[b] - q[a]); continue; }
            o.x = {gx + gs * (double)ix, gy + gs * (double)iy}; o.ix = ix; o.iy = iy; o.w = w;
            ch.eval(o.x, o.P, Pa, Pb);
            return true;
        }
        return false;
    }
    // Midside node between vertices a and b: the point of the surface nearest to the middle of the chord.
    V3 midside(int a, int b) {
        const V3 c = 0.5 * (p[a] + p[b]);
        if (flat) return c;
        const double l2 = norm2(p[a] - p[b]);
        V2 m = 0.5 * (q[a] + q[b]);
        V3 P, Pa, Pb;
        for (int k = 0; k < 12; ++k) {
            ch.eval(m, P, Pa, Pb);
            V3 r = c - P;
            double e = dot(Pa, Pa), f = dot(Pa, Pb), g = dot(Pb, Pb), w = e * g - f * f, r0 = dot(r, Pa), r1 = dot(r, Pb);
            if (!(w > 1e-14 * e * g)) break;
            V2 d{(r0 * g - r1 * f) / w, (e * r1 - f * r0) / w};
            if (e * d.x * d.x + 2 * f * d.x * d.y + g * d.y * d.y < 1e-12 * l2) break;
            m = m + d;
        }
        return norm2(P - c) < 0.16 * l2 ? P : c;
    }
    int put_middle(int t, int i, const Mid& o) {
        int a = T[t].v[nx(i)], b = T[t].v[pv(i)];
        int v = add_vertex(o.x, -1, (1 - o.w) * h[a] + o.w * h[b], o.P);
        hb.resize(q.size()); hb[v] = (1 - o.w) * hb[a] + o.w * hb[b];
        X.push_back(o.ix); Y.push_back(o.iy); vt.push_back(-1);
        E.push_back(1); F.push_back(0); G.push_back(1); nr.push_back({0, 0, 0});
        metric(v, false);
        insert(v, t, i);
        count(256);
        return v;
    }
    bool split_edge(int t, int i) { Mid o; if (!middle(t, i, o)) return false; put_middle(t, i, o); return true; }
    double dist2(int a, int b) const { return norm2(p[a] - p[b]); }
    std::vector<char> tips;  // boundary vertices without a normal of their own
    bool tip(int v) const { return v < (int)tips.size() && tips[v]; }
    double turn_max = std::cos(100 * PI / 180);  // an edge joins points whose normals differ by less than this
    double turn_long = std::cos(65 * PI / 180), bend = 1.2;  // the limit for edges longer than this times the size
    void bends(size_t cap) {
        if (flat) return;
        for (int round = 0; round < 12; ++round) {
            std::vector<std::pair<int, int>> l;
            for (int t = 0; t < (int)T.size(); ++t) for (int i = 0; i < 3; ++i) {
                int u = T[t].n[i];
                if (u < t || ((T[t].c >> i) & 1)) continue;
                int a = T[t].v[nx(i)], b = T[t].v[pv(i)];
                if (id[a] >= 0 && id[a] == id[b]) continue;
                const double d = dot(nr[a], nr[b]);
                if ((d < turn_max || (d < turn_long && dist2(a, b) > bend * bend * h[a] * h[b])) && !tip(a) && !tip(b)) l.push_back({std::min(a, b), std::max(a, b)});
            }
            if (l.empty()) return;
            for (auto& e : l) {
                int t, i;
                if (budget && budget->used + fresh > budget->most) return;
                if (q.size() > cap) { note = "refinement stopped at its limit"; return; }
                if (!find_edge(e.first, e.second, t, i) || T[t].n[i] < 0 || ((T[t].c >> i) & 1)) continue;
                Mid o;
                if (!middle(t, i, o)) continue;
                double l = 0.09 * dist2(e.first, e.second); bool room = true;  // near a tip the turn never ends
                for (int v : {T[t].v[0], T[t].v[1], T[t].v[2], opposite(t, i)}) room = room && norm2(o.P - p[v]) > l;
                if (room) put_middle(t, i, o);
            }
        }
    }

    void seams() {  // an edge between the two copies of a point on a seam has no length in space: it gets a point
        const int n = (int)T.size();
        legal = false;
        for (int t = 0; t < n; ++t) for (int i = 0; i < 3; ++i) {
            const int a = T[t].v[nx(i)], b = T[t].v[pv(i)];
            if (T[t].n[i] >= 0 && !((T[t].c >> i) & 1) && id[a] >= 0 && id[a] == id[b] && !folded(a, b)) split_edge(t, i);
        }
        legal = true;
    }
    void refine(size_t cap) {
        hb = h;
        const int n = (int)q.size();
        E.assign(n, 1); F.assign(n, 0); G.assign(n, 1); nr.assign(n, V3{0, 0, 0});
        for (int v = 0; v < n; ++v) metric(v, false);
        for (int v = 0; v < n; ++v) if (norm2(nr[v]) == 0 && vt[v] >= 0) {  // at a pole: the normal a little inside the face
            const Tri& A = T[vt[v]]; V3 P, Pa, Pb;
            ch.eval(q[v] + 1e-3 * ((1. / 3) * (q[A.v[0]] + q[A.v[1]] + q[A.v[2]]) - q[v]), P, Pa, Pb);
            nr[v] = unit(cross(Pa, Pb)); tips.resize(n, 0); tips[v] = 1;
        }
        refining = true;
        if (!ch.iso) {  // Delaunay in the metric
            for (int round = 0; round < 6; ++round) {
                int nf = 0;
                for (int t = 0; t < (int)T.size(); ++t)
                    for (int i = 0; i < 3; ++i) {
                        if (T[t].n[i] < 0 || ((T[t].c >> i) & 1)) continue;
                        int d = opposite(t, i);
                        if (not_delaunay(T[t].v[i], T[t].v[nx(i)], T[t].v[pv(i)], d) && convex(t, i, d)) { flip_edge(t, i); ++nf; break; }
                    }
                if (!nf) break;
            }
        }
        que.clear(); qh = 0;
        for (int t = 0; t < (int)T.size(); ++t) grade(t);
        for (int t = 0; t < (int)T.size(); ++t) push_active(t);
        while (qh < que.size()) {
            int t = que[qh++];
            if (qh > 65536 && qh * 2 > que.size()) { que.erase(que.begin(), que.begin() + (long)qh); qh = 0; }
            if (T[t].st) continue;
            if (away || (fresh == 0 && budget && budget->spent())) return;
            if (q.size() > cap) { note = "refinement stopped at its limit"; break; }
            // front edges, shortest first
            int c[3], nc = 0; double l[3];
            for (int i = 0; i < 3; ++i)
                if (((T[t].c >> i) & 1) || T[t].n[i] < 0 || T[T[t].n[i]].st) { c[nc] = i; l[nc++] = dist_m(T[t].v[nx(i)], T[t].v[pv(i)]); }
            for (int i = 1; i < nc; ++i) for (int j = i; j > 0 && l[j] < l[j - 1]; --j) { std::swap(l[j], l[j - 1]); std::swap(c[j], c[j - 1]); }
            bool done = false;
            double hh = (h[T[t].v[0]] + h[T[t].v[1]] + h[T[t].v[2]]) / 3;
            for (int k = 0; k < nc && !done; ++k) {
                V2 x; double hx = hh;
                if (!front_point(t, c[k], x, hx)) continue;
                if (sf->local() || (sf->curv > 0 && !flat && !uniform)) {  // the size at the new point may be much smaller
                    V3 P, a, b; double kk = 0;
                    ch.eval(x, P, a, b, flat ? nullptr : &kk);
                    double hn = std::min(hx, sf->curvature(kk));
                    if (sf->local()) hn = std::min(hn, sf->at(P));
                    if (hn < 0.8 * hx) { hx = hn; if (!front_point(t, c[k], x, hx)) continue; }
                }
                done = try_insert(t, x, hh);
            }
            if (!done) {
                T[t].st = 2;
                for (int i = 0; i < 3; ++i) if (T[t].n[i] >= 0 && !((T[t].c >> i) & 1)) push_active(T[t].n[i]);
                continue;
            }
            int v = (int)q.size() - 1;
            star(v, [&](int s, int) { grade(s); });
            star(v, [&](int s, int i) {
                push_active(s);
                if (T[s].n[i] >= 0) push_active(T[s].n[i]);
            });
        }
        que.clear(); que.shrink_to_fit();
        bends(cap);
        seams();
    }
    bool uniform = false;  // one curvature all over the face

    // -- optimisation in space
    V3 tri_normal(int a, int b, int c) const {
        if (flat) return nr[a];
        return unit(nr[a] + nr[b] + nr[c]);
    }
    // A boundary piece this short leaves the finished surface: the shape of the triangle on it does not count, only its side.
    double tiny = 0;
    std::vector<char> dust;   // per boundary vertex: an end of such a piece; empty when there is none
    bool dusty(int a, int b) const { return a < nbnd && b < nbnd && dust[a] && dust[b] && norm2(p[a] - p[b]) < tiny * tiny; }
    bool dusty(int a, int b, int c) const { return !dust.empty() && (dusty(a, b) || dusty(b, c) || dusty(c, a)); }
    double qual(int a, int b, int c) const {
        const double r = mean_ratio(p[a], p[b], p[c], tri_normal(a, b, c));
        return r > 0 && dusty(a, b, c) ? 1 : r;
    }
    static double cost(double r) { return r > 1e-3 ? 1 / (r * r) : 1e6 * (2 - 1000 * r); }

    void drop_folded() {  // triangles between two copies of a pole have no area: close the gap they leave
        for (int t = 0; t < (int)T.size(); ++t) {
            Tri& A = T[t];
            if (A.del) continue;
            for (int i = 0; i < 3; ++i) {
                int b = A.v[nx(i)], c = A.v[pv(i)];
                if (!folded(b, c)) continue;
                int u = A.n[nx(i)], w = A.n[pv(i)];  // across c-a and a-b
                uint8_t cu = (A.c >> nx(i)) & 1, cw = (A.c >> pv(i)) & 1;
                if (u >= 0) for (int j = 0; j < 3; ++j) if (T[u].n[j] == t) { T[u].n[j] = w; if (cw || w < 0) T[u].c |= (uint8_t)(1 << j); }
                if (w >= 0) for (int j = 0; j < 3; ++j) if (T[w].n[j] == t) { T[w].n[j] = u; if (cu || u < 0) T[w].c |= (uint8_t)(1 << j); }
                A.del = 1;
                break;
            }
        }
        for (int t = 0; t < (int)T.size(); ++t) if (!T[t].del) for (int i = 0; i < 3; ++i) vt[T[t].v[i]] = t;
    }
    bool settled = false;     // edges between two boundary points have been checked against the other faces
    bool linked(int a, int d) const {  // is there an edge between the nodes of a and d already
        int w = id[a] < 0 ? a : (id[d] < 0 ? d : -1);
        if (w < 0) return settled;
        int o = w == a ? d : a; bool hit = false;
        star(w, [&](int s, int k) {
            int r = T[s].v[nx(k)], l = T[s].v[pv(k)];
            if (r == o || l == o || (id[o] >= 0 && (id[r] == id[o] || id[l] == id[o]))) hit = true;
        });
        return hit;
    }
    // Vertices to look at again because something around them changed, for the flips, the smoothing and the search for the worst.
    enum { FLIP, SMOOTH, WORST };
    struct Due { std::vector<char> in; std::vector<int> l; bool all = false; } due[3];
    double moved = 0.05;  // a step longer than this times the size is seen by the neighbours
    void touch(int v) { for (Due& d : due) if (!d.in[v]) { d.in[v] = 1; if (!d.all) d.l.push_back(v); } }
    void touch_all() { for (Due& d : due) { d.in.assign(q.size(), 1); d.l.clear(); d.all = true; } }
    // The triangles round the vertices that are due, in order; nothing is due then.
    std::vector<int> due_triangles(Due& d) {
        std::vector<int> l;
        if (d.all || d.l.size() * 8 > q.size()) {
            for (int t = 0; t < (int)T.size(); ++t) if (!T[t].del && (d.in[T[t].v[0]] | d.in[T[t].v[1]] | d.in[T[t].v[2]])) l.push_back(t);
            std::fill(d.in.begin(), d.in.end(), 0);
        } else {
            for (int v : d.l) if (d.in[v]) { d.in[v] = 0; if (vt[v] >= 0) star(v, [&](int s, int) { l.push_back(s); }); }
            std::sort(l.begin(), l.end()); l.erase(std::unique(l.begin(), l.end()), l.end());
        }
        d.l.clear(); d.all = false;
        return l;
    }
    struct Known { int due = 0, now = 0; double q = 0; };  // passes in which a triangle was due, and its quality is known
    std::vector<Known> tq;
    int pass = 0;
    int flips() {
        int nf = 0;
        const std::vector<int> l = due_triangles(due[FLIP]);
        if (l.empty()) return 0;
        ++pass; tq.resize(T.size());
        for (int t : l) tq[t].due = pass;
        auto of = [&](int t) { Known& k = tq[t]; if (k.now != pass) { k.now = pass; k.q = qual(T[t].v[0], T[t].v[1], T[t].v[2]); } return cost(k.q); };
        for (int t : l) {
            for (int i = 0; i < 3; ++i) {
                int u = T[t].n[i];
                if (u < 0 || ((T[t].c >> i) & 1)) continue;
                int a = T[t].v[i], b = T[t].v[nx(i)], c = T[t].v[pv(i)], d = opposite(t, i);
                if (u < t && tq[u].due == pass) continue;  // looked at from the other side
                if (id[a] >= 0 && id[a] == id[d]) continue;
                double q1 = qual(a, b, d), q2 = qual(a, d, c);
                if (q1 < 0.02 || q2 < 0.02) continue;
                double o = of(t) + of(u), n = cost(q1) + cost(q2);
                if (n < o * (1 - 1e-6) && !linked(a, d)) { flip_edge(t, i); for (int v : {a, b, c, d}) touch(v); tq[t].now = tq[u].now = 0; ++nf; break; }
            }
        }
        return nf;
    }
    // One Newton step per free vertex on the sum of squared inverse mean ratios of its star, in the tangent plane.
    std::vector<V3> du, dv;  // derivatives of the surface at the vertices, once needed
    double smooth() {
        double gain = 0;
        std::vector<int> ring;
        du.resize(q.size()); dv.resize(q.size());
        std::vector<int> l; Due& d = due[SMOOTH];
        if (d.all) { l.resize(q.size() - nbnd); std::iota(l.begin(), l.end(), nbnd); d.all = false; } else { l.swap(d.l); std::sort(l.begin(), l.end()); }
        for (int v : l) {
            d.in[v] = 0;
            if (vt[v] < 0 || v < nbnd) continue;
            ring.clear();
            bool open = false;
            star(v, [&](int s, int k) { ring.push_back(T[s].v[nx(k)]); ring.push_back(T[s].v[pv(k)]); if (T[s].n[nx(k)] < 0) open = true; });
            if (open) continue;
            const int m = (int)ring.size() / 2;
            V3 n = nr[v], t1, t2;
            t1 = std::fabs(n.x) < 0.8 ? V3{1, 0, 0} : V3{0, 1, 0};
            t1 = unit(t1 - dot(t1, n) * n); t2 = cross(n, t1);
            double g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0, old = 0;
            for (int k = 0; k < m; ++k) {
                int a = ring[2 * k], b = ring[2 * k + 1];
                V3 A = p[a] - p[v], B = p[b] - p[v];
                old += cost(qual(v, a, b));
                if (dusty(v, a, b)) continue;
                double ax = dot(A, t1), ay = dot(A, t2), bx = dot(B, t1), by = dot(B, t2);
                double N = ax * ax + ay * ay + bx * bx + by * by + (ax - bx) * (ax - bx) + (ay - by) * (ay - by);
                double D = ax * by - ay * bx;
                double Df = std::max(D, 0.02 * N);  // a turned triangle pulls as if it were nearly flat
                double f = N / Df;
                double nx_ = -2 * (ax + bx), ny_ = -2 * (ay + by), gx_ = ay - by, gy_ = bx - ax;
                double fx = (nx_ - f * gx_) / Df, fy = (ny_ - f * gy_) / Df;
                double hxx = (4 - 2 * nx_ * gx_ / Df + 2 * f * gx_ * gx_ / Df) / Df;
                double hyy = (4 - 2 * ny_ * gy_ / Df + 2 * f * gy_ * gy_ / Df) / Df;
                double hxy = (-(nx_ * gy_ + ny_ * gx_) / Df + 2 * f * gx_ * gy_ / Df) / Df;
                g0 += 2 * f * fx; g1 += 2 * f * fy;
                h00 += 2 * (fx * fx + f * hxx); h11 += 2 * (fy * fy + f * hyy); h01 += 2 * (fx * fy + f * hxy);
            }
            double det = h00 * h11 - h01 * h01;
            if (!(det > 1e-12 * h00 * h11) || !(h00 > 0)) continue;
            double dx = -(h11 * g0 - h01 * g1) / det, dy = -(h00 * g1 - h01 * g0) / det;
            if (dx * dx + dy * dy < 1e-5 * h[v] * h[v]) continue;
            const V3 step = dx * t1 + dy * t2;
            V2 dq;
            if (norm2(du[v]) == 0) { V3 P; ch.eval(q[v], P, du[v], dv[v]); }
            {
                const V3 &Pa = du[v], &Pb = dv[v];
                double e = dot(Pa, Pa), f = dot(Pa, Pb), g = dot(Pb, Pb), w = e * g - f * f, r0 = dot(step, Pa), r1 = dot(step, Pb);
                if (!(w > 1e-14 * e * g)) continue;
                dq = {(r0 * g - r1 * f) / w, (e * r1 - f * r0) / w};
            }
            const V3 sp = p[v], sn = nr[v]; const V2 sq = q[v];
            bool ok = false;
            for (int tr = 0; tr < 3 && !ok; ++tr) {
                V2 x = sq + (tr == 0 ? 1.0 : (tr == 1 ? 0.5 : 0.2)) * dq;
                V3 P, a, b; ch.eval(x, P, a, b);
                V3 nn = cross(a, b); double l = norm(nn);
                if (!(l > 0)) continue;
                p[v] = P; nr[v] = flat ? sn : (1 / l) * nn; q[v] = x;
                double now = 0;
                for (int k = 0; k < m; ++k) now += cost(qual(v, ring[2 * k], ring[2 * k + 1]));
                if (now < old) {
                    ok = true; gain += old - now; du[v] = a; dv[v] = b;
                    X[v] = std::llround((x.x - gx) / gs); Y[v] = std::llround((x.y - gy) / gs);
                    if (norm2(P - sp) > moved * moved * h[v] * h[v]) { touch(v); for (int c : ring) touch(c); }
                }
            }
            if (!ok) { p[v] = sp; nr[v] = sn; q[v] = sq; }
        }
        return gain;
    }
    // Interior vertices with three or four neighbours cost quality: take them out where the edges left stay short.
    int remove_low() {
        int nr_ = 0;
        std::vector<int> ts, ks;
        for (int v = nbnd; v < (int)q.size(); ++v) {
            if (vt[v] < 0) continue;
            ts.clear(); ks.clear(); bool open = false;
            star(v, [&](int s, int k) { ts.push_back(s); ks.push_back(k); if (T[s].n[nx(k)] < 0) open = true; });
            if (open || ts.size() > 4 || ts.size() < 3) continue;
            if (ts.size() == 4) {  // turn one of the two diagonals into an edge of the quad
                int r[4]; for (int k = 0; k < 4; ++k) r[k] = T[ts[k]].v[nx(ks[k])];
                double now = 1e300; for (int k = 0; k < 4; ++k) now = std::min(now, qual(v, r[k], r[(k + 1) % 4]));
                int best = -1; double bq = 0;
                for (int k = 0; k < 2; ++k) {  // edge v-r[k] goes, r[k-1]-r[k+1] comes: left are (r1 r2 r3), (r3 r0 r1)
                    int a = r[k], b = r[k + 1], c = r[k + 2 > 3 ? k - 2 : k + 2], d = r[k == 0 ? 3 : 0];
                    // diagonal b-d
                    if (norm(p[b] - p[d]) > 1.45 * 0.5 * (h[b] + h[d])) continue;
                    if (id[b] >= 0 && id[d] >= 0) continue;
                    double w = std::min(qual(a, b, d), qual(b, c, d));
                    if (w > bq) { bq = w; best = k; }
                }
                if (best < 0 || bq < 0.98 * now || bq < 0.3) continue;
                int t = ts[best], i = -1;  // triangle (v, r[k], r[k+1]); edge v-r[k] is opposite to r[k+1]
                for (int k = 0; k < 3; ++k) if (T[t].v[k] == r[best + 1]) i = k;
                if (i < 0 || T[t].n[i] < 0 || linked(T[t].v[i], opposite(t, i))) continue;
                flip_edge(t, i);
                for (int k = 0; k < 4; ++k) touch(r[k]);
                ts.clear(); ks.clear();
                star(v, [&](int s, int k) { ts.push_back(s); ks.push_back(k); });
                if (ts.size() != 3) continue;
            }
            int a = T[ts[0]].v[nx(ks[0])], b = T[ts[1]].v[nx(ks[1])], c = T[ts[2]].v[nx(ks[2])];
            if (qual(a, b, c) < 0.02) continue;
            int o[3]; uint8_t cc[3];
            for (int k = 0; k < 3; ++k) { o[k] = T[ts[k]].n[ks[k]]; cc[k] = (T[ts[k]].c >> ks[k]) & 1; }
            // ts[k] = (v, r[k], r[k+1]): outer edges ab, bc, ca
            int t = ts[0];
            T[t] = Tri{}; T[t].v[0] = a; T[t].v[1] = b; T[t].v[2] = c;
            T[t].n[2] = o[0]; put(T[t], 2, cc[0], 0);
            link(t, 0, o[1], ts[1]); put(T[t], 0, cc[1], 0);
            link(t, 1, o[2], ts[2]); put(T[t], 1, cc[2], 0);
            T[ts[1]].del = T[ts[2]].del = 1;
            vt[a] = vt[b] = vt[c] = t; vt[v] = -1;
            touch(a); touch(b); touch(c);
            ++nr_;
        }
        return nr_;
    }
    // The worst triangles: an own vertex is pulled into a neighbour, or an edge gets a point, where the least quality of the
    // triangles concerned rises (local operations as in Frey and Borouchaki, Geometric surface mesh optimization, Comput.
    // Visual. Sci. 1 (1998) 113-121).
    int worst(double limit) {
        struct Bad { double q; int t, v[3]; };
        std::vector<Bad> l;
        for (int t : due_triangles(due[WORST])) {
            double w = qual(T[t].v[0], T[t].v[1], T[t].v[2]);
            if (w < limit) l.push_back({w, t, {T[t].v[0], T[t].v[1], T[t].v[2]}});
        }
        std::sort(l.begin(), l.end(), [](const Bad& a, const Bad& b) { return a.q != b.q ? a.q < b.q : a.t < b.t; });
        int n = 0;
        std::vector<int> ts, r, bt, br;
        for (auto& B : l) {
            const int t = B.t;
            if (T[t].del || T[t].v[0] != B.v[0] || T[t].v[1] != B.v[1] || T[t].v[2] != B.v[2]) continue;
            // pull corner k into a neighbour
            double best = 0; int bj = -1, bv = -1;
            for (int k = 0; k < 3; ++k) {
                const int v = T[t].v[k];
                if (v < nbnd) continue;
                ts.clear(); r.clear(); bool open = false; double now = 1e300;
                star(v, [&](int s, int c) { ts.push_back(s); r.push_back(T[s].v[nx(c)]); if (T[s].n[nx(c)] < 0) open = true; });
                const int m = (int)ts.size();
                if (open || m < 3 || m > 24) continue;  // every pair of neighbours is looked at below
                for (int j = 0; j < m; ++j) now = std::min(now, qual(v, r[j], r[(j + 1) % m]));
                for (int j = 0; j < m; ++j) {
                    double w = 1e300;
                    for (int z = 1; z + 1 < m && w > best; ++z) {
                        int a = r[(j + z) % m], b = r[(j + z + 1) % m];
                        w = std::min(w, qual(r[j], a, b));
                        if (z > 1 && dist2(r[j], a) > 2.2 * h[r[j]] * h[a]) w = 0;
                    }
                    if (w < 1.05 * now + 0.01 || w <= best) continue;
                    bool ok = true;
                    for (int z = 2; z + 1 < m && ok; ++z) ok = !(id[r[j]] >= 0 && id[r[j]] == id[r[(j + z) % m]]) && !linked(r[j], r[(j + z) % m]);
                    if (ok) { best = w; bj = j; bv = v; bt = ts; br = r; }
                }
            }
            // or a point on one of its edges
            int bi = -1; Mid bm{};
            for (int i = 0; i < 3; ++i) {
                if (T[t].n[i] < 0 || ((T[t].c >> i) & 1)) continue;
                int c = T[t].v[i], a = T[t].v[nx(i)], b = T[t].v[pv(i)], d = opposite(t, i);
                if (id[a] >= 0 && id[a] == id[b]) continue;
                double now = std::min(B.q, qual(a, d, b));
                if (dist2(a, b) < 0.8 * h[a] * h[b]) continue;
                Mid o;
                if (!middle(t, i, o)) continue;
                double w = std::min({mean_ratio(p[c], p[a], o.P, tri_normal(c, a, b)), mean_ratio(p[c], o.P, p[b], tri_normal(c, a, b)),
                                     mean_ratio(p[d], o.P, p[a], tri_normal(d, b, a)), mean_ratio(p[d], p[b], o.P, tri_normal(d, b, a))});
                if (w > 1.05 * now + 0.01 && w > best) { best = w; bi = i; bm = o; }
            }
            if (bi >= 0) {
                legal = false;
                int v = put_middle(t, bi, bm);
                legal = true;
                for (Due& d : due) d.in.push_back(0);
                star(v, [&](int s, int) { for (int c : T[s].v) touch(c); });
                ++n;
            } else if (bj >= 0) {
                pull(bv, bj, bt, br);
                for (int c : br) touch(c);
                ++n;
            }
        }
        return n;
    }
    // Vertex v with the closed star ts = (v, r[k], r[k+1]) moves into r[j].
    void pull(int v, int j, const std::vector<int>& ts, const std::vector<int>& r) {
        const int m = (int)ts.size(), w = r[j], t1 = ts[j], t0 = ts[(j + m - 1) % m], a1 = ts[(j + 1) % m], a0 = ts[(j + m - 2) % m];
        auto at = [&](int t, int c) { return T[t].v[0] == c ? 0 : (T[t].v[1] == c ? 1 : 2); };
        // the outer edges of the two triangles that go become edges of their neighbours in the star
        const int k1 = at(t1, v), k0 = at(t0, v), o1 = T[t1].n[k1], o0 = T[t0].n[k0];
        const uint8_t c1 = (T[t1].c >> k1) & 1, c0 = (T[t0].c >> k0) & 1;
        const int i1 = pv(at(a1, v)), i0 = nx(at(a0, v));  // edge v-r[j+1] of a1 is opposite to r[j+2]; edge r[j-1]-v of a0 opposite to r[j-2]
        link(a1, i1, o1, t1); put(T[a1], i1, c1, 0);
        link(a0, i0, o0, t0); put(T[a0], i0, c0, 0);
        for (int z = 1; z + 1 < m; ++z) { int s = ts[(j + z) % m]; T[s].v[at(s, v)] = w; }
        T[t0].del = T[t1].del = 1;
        for (int z = 1; z + 1 < m; ++z) { int s = ts[(j + z) % m]; for (int c : T[s].v) vt[c] = s; }
        vt[v] = -1;
    }
    void optimize(int rounds) {
        touch_all();
        for (int r = 0; r < rounds; ++r) {
            int nf = 0;
            for (int k = 0; k < 3; ++k) { int f = flips(); nf += f; if (!f) break; }
            int rm = r < 3 ? remove_low() : 0;
            double g = smooth();
            if (!nf && !rm && g < 1e-3 * (double)T.size()) break;
        }
        for (int k = 0; k < 4; ++k) if (!flips()) break;
        for (int r = 0; r < 6; ++r) {
            const int w = worst(0.7);
            if (!w) break;
            for (int k = 0; k < 3; ++k) { flips(); smooth(); }
            flips();
        }
    }
};

}  // namespace fms
