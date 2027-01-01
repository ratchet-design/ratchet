// fastmesh/native/fm_tet_bnd.h - brings the given surface into the tet mesh (a part of fm_tet.cpp).
//
// Own code, written from these papers:
//  - Taking crossing edges out by local reconnection: P. L. George, F. Hecht and E. Saltel, "Automatic mesh generator
//    with specified boundary", Computer Methods in Applied Mechanics and Engineering 92 (1991).
//  - The best refill of the ring around an edge by dynamic programming: G. T. Klincsek, "Minimal triangulations of
//    polygonal domains", Annals of Discrete Mathematics 9 (1980); J. R. Shewchuk, "Two discrete optimization algorithms
//    for the topological improvement of tetrahedral meshes" (2002).
//  - Helper points held as exact formulas, so that every sign stays exact: M. Attene (see fm_tet_pred.h); L. Diazzi,
//    D. Panozzo, A. Vaxman and M. Attene, "Constrained Delaunay Tetrahedrization: A Robust and Practical Approach",
//    ACM Transactions on Graphics 42 (2023).
//  - Helper points on the surface move to the inside afterwards: P. L. George, H. Borouchaki and E. Saltel, "'Ultimate'
//    robustness in meshing an arbitrary polyhedron", Int. J. for Numerical Methods in Engineering 58 (2003).
//
// Order of work: mark the triangles that are faces already; then every missing edge, then every missing triangle, first
// by reconnection that takes crossings away, and where that gets stuck by a helper point at a crossing. Each helper point
// lowers the number of crossings, and nothing recovered is ever taken out again, so this ends on every surface that does
// not cut itself; a surface that does is found on the way, because then one of its parts blocks another one.

// The given triangles with fast look-up by corners.
struct Surface {
    struct Key { int32_t b, c, id; };  // the two higher corners of a triangle
    int32_t n = 0, nt = 0;
    const int32_t* T = nullptr;
    const int32_t* shell = nullptr;    // shell number of every triangle, not decreasing
    Buf<int32_t> toff, eoff, eto;      // triangles and edges, listed at their lowest corner
    Buf<Key> key;
    static void sort3(int32_t& a, int32_t& b, int32_t& c) { if (a > b) std::swap(a, b); if (b > c) std::swap(b, c); if (a > b) std::swap(a, b); }
    int32_t edge(int32_t a, int32_t b) const {
        if (a > b) std::swap(a, b);
        if (b >= n) return -1;
        for (int32_t i = eoff[a]; i < eoff[a + 1]; ++i) if (eto[i] == b) return i;
        return -1;
    }
    int32_t lowest(int32_t t) const { return std::min(T[3 * t], std::min(T[3 * t + 1], T[3 * t + 2])); }
    int32_t tri(int32_t a, int32_t b, int32_t c) const {  // index into key of the first match
        sort3(a, b, c);
        if (c >= n) return -1;
        for (int32_t i = toff[a]; i < toff[a + 1]; ++i) if (key[i].b == b && key[i].c == c) return i;
        return -1;
    }
};

// Checks and indexes the triangles. The mesh already holds the points and the four far points n..n+3.
static void index_surface(Surface& s, const Mesh& m, Work& w) {
    const int32_t n = s.n, nt = s.nt;
    const int32_t* T = s.T;
    s.toff.fill(size_t(n) + 1, 0);
    s.eoff.fill(size_t(n) + 1, 0);
    for (int32_t t = 0; t < nt; ++t) {
        const int32_t a = T[3 * t], b = T[3 * t + 1], c = T[3 * t + 2];
        const double *A = m.pt(a), *B = m.pt(b), *C = m.pt(c);
        if (a == b || b == c || c == a) throw fail(F_INPUT, A, "triangle %d has two corners at the same place", t);
        double u[3], v[3], g = 0, h = 0;
        for (int k = 0; k < 3; ++k) { u[k] = B[k] - A[k]; v[k] = C[k] - A[k]; }
        for (int k = 0; k < 3; ++k) { int i = (k + 1) % 3, j = (k + 2) % 3; double x = u[i] * v[j] - u[j] * v[i]; g += x * x; h += (fabs(u[i] * v[j]) + fabs(u[j] * v[i])) * (fabs(u[i] * v[j]) + fabs(u[j] * v[i])); }
        if (!(g > 1e-28 * h)) {  // the corners look as if they lie on one line: look exactly, from four sides
            bool flat = true;
            for (int k = 0; k < 4 && flat; ++k) flat = orient(w.ar, A, B, C, m.pt(n + k)) == 0;
            if (flat) throw fail(F_INPUT, A, "triangle %d has no area", t);
        }
        ++s.toff[std::min(a, std::min(b, c))];
        ++s.eoff[std::min(a, b)]; ++s.eoff[std::min(b, c)]; ++s.eoff[std::min(c, a)];
    }
    int32_t x = 0, y = 0;
    for (int32_t i = 0; i <= n; ++i) { x += s.toff[i]; s.toff[i] = x; y += s.eoff[i]; s.eoff[i] = y; }
    s.key.resize(nt);
    s.eto.resize(3 * size_t(nt));
    for (int32_t t = nt; t-- > 0;) {
        int32_t a = T[3 * t], b = T[3 * t + 1], c = T[3 * t + 2];
        Surface::sort3(a, b, c);
        s.key[--s.toff[a]] = {b, c, t};
        s.eto[--s.eoff[a]] = b; s.eto[--s.eoff[a]] = c; s.eto[--s.eoff[b]] = c;
    }
    int32_t ne = 0;  // every edge once
    for (int32_t i = 0, lo = 0; i < n; ++i) {
        int32_t hi = s.eoff[i + 1];
        std::sort(s.eto.p + lo, s.eto.p + hi);
        s.eoff[i] = ne;
        for (int32_t k = lo; k < hi; ++k) if (k == lo || s.eto[k] != s.eto[k - 1]) s.eto[ne++] = s.eto[k];
        lo = hi;
        std::sort(s.key.p + s.toff[i], s.key.p + s.toff[i + 1], [](const Surface::Key& p, const Surface::Key& q) { return p.b != q.b ? p.b < q.b : p.c != q.c ? p.c < q.c : p.id < q.id; });
    }
    s.eoff[n] = ne;
    s.eto.n = ne;
    // each shell is closed when every edge is used as often in one direction as in the other
    Buf<int32_t> sum;
    sum.fill(ne, 0);
    for (int32_t t0 = 0, t1; t0 < nt; t0 = t1) {
        for (t1 = t0; t1 < nt && s.shell[t1] == s.shell[t0]; ++t1)
            for (int k = 0; k < 3; ++k) { int32_t a = T[3 * t1 + k], b = T[3 * t1 + (k + 1) % 3]; sum[s.edge(a, b)] += a < b ? 1 : -1; }
        for (int32_t t = t0; t < t1; ++t) for (int k = 0; k < 3; ++k) {
            int32_t a = T[3 * t + k], b = T[3 * t + (k + 1) % 3];
            if (!sum[s.edge(a, b)]) continue;
            const double *A = m.pt(a), *B = m.pt(b), M[3] = {(A[0] + B[0]) / 2, (A[1] + B[1]) / 2, (A[2] + B[2]) / 2};
            throw fail(F_OPEN, M, "the surface is open or not oriented alike at the edge between points %d and %d", a, b);
        }
    }
    for (int32_t i = 0; i < n; ++i) for (int32_t k = s.toff[i]; k + 1 < s.toff[i + 1]; ++k) {
        const Surface::Key &p = s.key[k], &q = s.key[k + 1];
        if (p.b != q.b || p.c != q.c || s.shell[p.id] != s.shell[q.id]) continue;
        int r = 0;
        while (T[3 * q.id + r] != T[3 * p.id]) ++r;
        if (T[3 * q.id + (r + 1) % 3] == T[3 * p.id + 1]) throw fail(F_INPUT, m.pt(i), "triangles %d and %d are the same", p.id, q.id);
    }
}

// Shape of a tet for choosing between refills: 1 for a regular one, larger for worse ones, capped.
static inline double badness(const double* a, const double* b, const double* c, const double* d) {
    double u[3], v[3], x[3], s = 0;
    for (int k = 0; k < 3; ++k) {
        u[k] = b[k] - a[k]; v[k] = c[k] - a[k]; x[k] = d[k] - a[k];
        double p = c[k] - b[k], q = d[k] - b[k], r = d[k] - c[k];
        s += u[k] * u[k] + v[k] * v[k] + x[k] * x[k] + p * p + q * q + r * r;
    }
    double V = u[0] * (v[1] * x[2] - v[2] * x[1]) + u[1] * (v[2] * x[0] - v[0] * x[2]) + u[2] * (v[0] * x[1] - v[1] * x[0]);
    s /= 6;
    return V > 0 ? std::min(1e4, s * sqrt(s) / (1.4142135623730951 * V)) : 1e4;
}

struct Recover {
    struct Helper { int32_t c[3], off[4]; };  // corners of the edge (c[2] = -1) or triangle that carries it, and its exact coordinates in ex
    struct Edge2 { int32_t x, y; };
    Mesh& m;
    Work& w;
    const Surface& s;
    Pool& pool;
    int32_t h0;                               // id of the first helper point
    double big = 0;                           // largest coordinate of the given points
    std::vector<Helper> hp;
    std::vector<double> ex;
    Buf<int32_t> chain;                       // per edge: index into chains, -1 without helper points
    std::vector<std::vector<int32_t>> chains; // helper points of an edge from its lower end to its higher end
    std::vector<std::vector<int32_t>> around; // the tets of every helper point, while they leave the surface
    Buf<int32_t> body;                        // body number of every tet
    Buf<int32_t> que, hit, es, sec;
    std::vector<Edge2> tried, open, pierce;

    Recover(Mesh& m_, Work& w_, const Surface& s_, Pool& p) : m(m_), w(w_), s(s_), pool(p), h0(int32_t(m_.vt.n)) {
        for (int32_t i = 0; i < s.n; ++i) for (int k = 0; k < 3; ++k) big = std::max(big, fabs(m.pt(i)[k]));
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Points and signs
    // -----------------------------------------------------------------------------------------------------------------
    bool helper(int32_t v) const { return v >= h0 && size_t(v - h0) < hp.size(); }
    Pex at(int32_t v) const {
        if (!helper(v)) return pex(m.pt(v));
        const Helper& h = hp[v - h0];
        Pex p;
        for (int k = 0; k < 3; ++k) p.c[k] = {ex.data() + h.off[k], h.off[k + 1] - h.off[k]};
        return p;
    }
    // orient of four points of the mesh, exact for helper points too
    double vol(int32_t a, int32_t b, int32_t c, int32_t d) {
        const double *A = m.pt(a), *B = m.pt(b), *C = m.pt(c), *D = m.pt(d);
        if (a < h0 && b < h0 && c < h0 && d < h0) return orient(w.ar, A, B, C, D);
        double bx = B[0] - A[0], by = B[1] - A[1], bz = B[2] - A[2], cx = C[0] - A[0], cy = C[1] - A[1], cz = C[2] - A[2];
        double dx = D[0] - A[0], dy = D[1] - A[1], dz = D[2] - A[2];
        double p1 = cy * dz, p2 = cz * dy, p3 = cz * dx, p4 = cx * dz, p5 = cx * dy, p6 = cy * dx;
        double det = bx * (p1 - p2) + by * (p3 - p4) + bz * (p5 - p6);
        double e = 4 * EPS53 * big, BX = fabs(bx) + e, BY = fabs(by) + e, BZ = fabs(bz) + e, CX = fabs(cx) + e, CY = fabs(cy) + e, CZ = fabs(cz) + e, DX = fabs(dx) + e, DY = fabs(dy) + e, DZ = fabs(dz) + e;
        double per = BX * (CY * DZ + CZ * DY) + BY * (CZ * DX + CX * DZ) + BZ * (CX * DY + CY * DX);
        // the rounded coordinates of helper points shift every difference by up to e
        double sh = e * (CY * DZ + CZ * DY + CZ * DX + CX * DZ + CX * DY + CY * DX + BX * (CY + CZ + DY + DZ) + BY * (CX + CZ + DX + DZ) + BZ * (CX + CY + DX + DY));
        double bound = 12 * EPS53 * per + 1.1 * sh;
        if (det > bound || -det > bound) return det;
        w.ar.reset();
        return ex_sign(orient_ex(w.ar, at(a), at(b), at(c), at(d)));
    }
    static double value(Ex a) { double v = 0; for (int i = 0; i < a.n; ++i) v += a.e[i]; return v; }
    Ex one(double v) { double* p = w.ar.get(1); *p = v; return {p, 1}; }
    // num / den to k pieces of 53 bits
    Ex ratio(Ex num, Ex den, int k) {
        double d = value(den);
        Ex t = one(value(num) / d);
        for (int i = 1; i < k; ++i) {
            double r = value(ex_sub(w.ar, num, ex_mul(w.ar, t, den))) / d;
            if (r == 0) break;
            t = ex_add(w.ar, t, one(r));
        }
        return t;
    }
    // The point a + u (b - a) + v (c - a), exactly. Without c it lies on the edge a-b.
    int32_t add_helper(int32_t a, int32_t b, int32_t c, Ex u, Ex v) {
        Helper h = {{a, b, c}, {0, 0, 0, 0}};
        double x[4];
        const double *A = m.pt(a), *B = m.pt(b), *C = c < 0 ? nullptr : m.pt(c);
        for (int k = 0; k < 3; ++k) {
            Ex p = ex_add(w.ar, {A + k, 1}, ex_mul(w.ar, ex_sub(w.ar, {B + k, 1}, {A + k, 1}), u));
            if (C) p = ex_add(w.ar, p, ex_mul(w.ar, ex_sub(w.ar, {C + k, 1}, {A + k, 1}), v));
            p = ex_compress(w.ar, p);
            h.off[k] = int32_t(ex.size());
            ex.insert(ex.end(), p.e, p.e + p.n);
            x[k] = value(p);
        }
        h.off[3] = int32_t(ex.size());
        x[3] = A[3] + value(u) * (B[3] - A[3]) + (C ? value(v) * (C[3] - A[3]) : 0);
        hp.push_back(h);
        int32_t id = m.add_point(x[0], x[1], x[2], x[3]);
        w.points(m.vt.n);
        return id;
    }
    void drop_helper() { ex.resize(hp.back().off[0]); hp.pop_back(); --m.vt.n; m.x.n -= 4; }

    // The given corners that carry the points v[0..nv-1] together: their number, 0 for points off the surface, 4 for more
    // than one triangle can have.
    int carrier(const int32_t* v, int nv, int32_t* c) const {
        int n = 0;
        for (int i = 0; i < nv; ++i) {
            const int32_t* q = v + i;
            int k = 1;
            if (helper(v[i])) { q = hp[v[i] - h0].c; k = q[2] < 0 ? 2 : 3; } else if (v[i] >= s.n) return 0;
            for (int j = 0; j < k; ++j) {
                int u = 0;
                while (u < n && c[u] != q[j]) ++u;
                if (u < n) continue;
                if (n == 3) return 4;
                c[n++] = q[j];
            }
        }
        return n;
    }
    int32_t edge_of(int32_t x, int32_t y) const {  // the given edge that x-y is a part of
        int32_t v[2] = {x, y}, c[3];
        return carrier(v, 2, c) == 2 ? s.edge(c[0], c[1]) : -1;
    }
    int32_t face_of(int32_t x, int32_t y, int32_t z) const {  // the given triangle that x-y-z is a part of, as an index into s.key
        int32_t v[3] = {x, y, z}, c[3];
        return carrier(v, 3, c) == 3 ? s.tri(c[0], c[1], c[2]) : -1;
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Neighbourhoods
    // -----------------------------------------------------------------------------------------------------------------
    int32_t edge_tet(int32_t a, int32_t b) {
        star(m, a, m.vt[a], que);
        for (size_t i = 0; i < que.n; ++i) if (where(m.t[que[i]], b) >= 0) return que[i];
        return -1;
    }
    void edge_star(int32_t a, int32_t b, Buf<int32_t>& out) {
        star(m, a, m.vt[a], que);
        out.n = 0;
        for (size_t i = 0; i < que.n; ++i) if (where(m.t[que[i]], b) >= 0) out.push(que[i]);
    }
    int32_t off_plane(int32_t p, int32_t q, int32_t r, double& sign) {  // a far point beside the plane of p, q, r; -1 when they lie on one line
        for (int k = 0; k < 4; ++k) { sign = vol(p, q, r, s.n + k); if (sign != 0) return s.n + k; }
        return -1;
    }
    // Does the open segment a-b touch the closed triangle p-q-r? Triangles that have a-b as an edge do not count.
    bool touch(int32_t a, int32_t b, int32_t p, int32_t q, int32_t r) {
        const bool ha = p == a || q == a || r == a, hb = p == b || q == b || r == b;
        if (ha && hb) return false;
        double sa = ha ? 0 : vol(p, q, r, a), sb = hb ? 0 : vol(p, q, r, b);
        if (sa != 0 || sb != 0) {
            if ((sa >= 0 && sb >= 0) || (sa <= 0 && sb <= 0)) return false;  // apart, or touching in a or b only
            double u = vol(a, b, p, q), v = vol(a, b, q, r), t = vol(a, b, r, p);
            return (u >= 0 && v >= 0 && t >= 0) || (u <= 0 && v <= 0 && t <= 0);
        }
        double g;
        const int32_t o = off_plane(p, q, r, g);
        if (o < 0) return false;  // no tet can stand on it
        auto turn = [&](int32_t x, int32_t y, int32_t z) { double v = vol(x, y, z, o); return g > 0 ? v : -v; };
        if (turn(p, q, a) <= 0 && turn(p, q, b) <= 0) return false;
        if (turn(q, r, a) <= 0 && turn(q, r, b) <= 0) return false;
        if (turn(r, p, a) <= 0 && turn(r, p, b) <= 0) return false;
        double u = turn(a, b, p), v = turn(a, b, q), t = turn(a, b, r);
        return !((u >= 0 && v >= 0 && t >= 0) || (u <= 0 && v <= 0 && t <= 0));
    }
    // All faces that the open segment a-b touches, each once, as 4 * tet + face. None are left when a-b is an edge.
    void pipe(int32_t a, int32_t b) {
        star(m, a, m.vt[a], que);
        hit.n = 0;
        for (size_t i = 0; i < que.n; ++i) m.fl[que[i]] |= SEEN;
        for (size_t i = 0; i < que.n; ++i) {
            const int32_t t = que[i];
            const Tet& T = m.t[t];
            for (int f = 0; f < 4; ++f) {
                const int32_t n = T.n[f], u = n >> 2;
                if (n < 0 || (m.fl[u] & CAV) || !touch(a, b, T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]])) continue;
                hit.push(4 * t + f);
                if (!(m.fl[u] & SEEN)) { m.fl[u] |= SEEN; que.push(u); }
            }
            m.fl[t] |= CAV;  // all its faces are done
        }
        for (size_t i = 0; i < que.n; ++i) m.fl[que[i]] &= uint8_t(~(CAV | SEEN));
    }
    // Cheapest refill of a ring without its edge x-y. tri(i,j,k) and diag(i,j) give the cost of a polygon triangle and of a
    // diagonal; valid tets are looked after here. Returns the cost, or -1 when there is no way.
    enum { RMAX = 14 };
    template <class A, class B> double refill(const Ring& r, A tri, B diag, int32_t (*out)[4]) {
        const int n = r.n;
        double C[RMAX][RMAX], D[RMAX][RMAX];
        int K[RMAX][RMAX];
        for (int i = 0; i < n; ++i) for (int j = i + 2; j < n; ++j) D[i][j] = i == 0 && j == n - 1 ? 0 : diag(i, j);
        for (int i = 0; i + 1 < n; ++i) C[i][i + 1] = D[i][i + 1] = 0;
        for (int len = 2; len < n; ++len) for (int i = 0; i + len < n; ++i) {
            const int j = i + len;
            double best = 1e300;
            for (int k = i + 1; k < j; ++k) {
                double c = C[i][k] + C[k][j] + D[i][k] + D[k][j];
                if (c >= best) continue;
                if (vol(r.p[i], r.p[k], r.p[j], r.y) <= 0 || vol(r.p[i], r.p[j], r.p[k], r.x) <= 0) continue;
                c += tri(i, k, j) + 1e-6 * (badness(m.pt(r.p[i]), m.pt(r.p[k]), m.pt(r.p[j]), m.pt(r.y)) + badness(m.pt(r.p[i]), m.pt(r.p[j]), m.pt(r.p[k]), m.pt(r.x)));
                if (c < best) { best = c; K[i][j] = k; }
            }
            C[i][j] = best;
        }
        if (C[0][n - 1] >= 1e300) return -1;
        int st[RMAX][2], ns = 1, no = 0;
        st[0][0] = 0; st[0][1] = n - 1;
        while (ns) {
            const int i = st[--ns][0], j = st[ns][1], k = K[i][j];
            const int32_t a = r.p[i], b = r.p[k], c = r.p[j];
            out[no][0] = a; out[no][1] = b; out[no][2] = c; out[no++][3] = r.y;
            out[no][0] = a; out[no][1] = c; out[no][2] = b; out[no++][3] = r.x;
            if (k > i + 1) { st[ns][0] = i; st[ns++][1] = k; }
            if (j > k + 1) { st[ns][0] = k; st[ns++][1] = j; }
        }
        return C[0][n - 1];
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Edges
    // -----------------------------------------------------------------------------------------------------------------
    std::vector<int32_t> line;  // the edge at work: its lower end, the helper points on it so far, its higher end
    size_t part = 0;            // line[part] - line[part + 1] is the first piece still missing
    int touches(int32_t p, int32_t q, int32_t r) { int c = 0; for (size_t k = part; k + 1 < line.size(); ++k) c += touch(line[k], line[k + 1], p, q, r); return c; }
    // One reconnection that lowers the number of faces that the missing pieces touch. pipe has listed those of the first one.
    bool unblock_edge() {
        int32_t nw[2 * RMAX][4];
        tried.clear();
        for (size_t i = 0; i < hit.n; ++i) {
            const int32_t t = hit[i] >> 2, f = hit[i] & 3;
            const Tet& T = m.t[t];
            const int32_t n = T.n[f], v[3] = {T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]]}, d = T.v[f], e = m.t[n >> 2].v[n & 3];
            if (!(m.fl[t] >> f & 1) && vol(v[0], v[1], e, d) > 0 && vol(v[1], v[2], e, d) > 0 && vol(v[2], v[0], e, d) > 0 &&
                touches(d, e, v[0]) + touches(d, e, v[1]) + touches(d, e, v[2]) < touches(v[0], v[1], v[2])) {
                for (int k = 0; k < 3; ++k) { nw[k][0] = v[k]; nw[k][1] = v[(k + 1) % 3]; nw[k][2] = e; nw[k][3] = d; }
                const int32_t old[2] = {t, n >> 2};
                exchange(m, w, old, 2, nw, 3);
                return true;
            }
            for (int k = 0; k < 3; ++k) {
                const int32_t x = std::min(v[k], v[(k + 1) % 3]), y = std::max(v[k], v[(k + 1) % 3]);
                bool done = false;
                for (const Edge2& q : tried) done |= q.x == x && q.y == y;
                if (done) continue;
                tried.push_back({x, y});
                Ring r;
                if (edge_of(x, y) >= 0 || !ring(m, t, x, y, r) || r.n > RMAX) continue;
                int old = 0;
                for (int j = 0; j < r.n; ++j) old += touches(x, y, r.p[j]);
                const double c = refill(r, [&](int i1, int j1, int k1) { return double(touches(r.p[i1], r.p[j1], r.p[k1])); },
                                        [&](int i1, int j1) { return double(touches(r.p[i1], r.p[j1], x) + touches(r.p[i1], r.p[j1], y)); }, nw);
                if (c < 0 || c > old - 0.5) continue;
                exchange(m, w, r.t, r.n, nw, 2 * (r.n - 2));
                return true;
            }
        }
        return false;
    }
    bool connect() {
        for (;;) {
            pipe(line[part], line[part + 1]);
            if (!hit.n) return true;
            if (!unblock_edge()) return false;
        }
    }
    void name_edge(int32_t e, char* out, size_t len) const {
        int32_t a = 0;
        while (s.eoff[a + 1] <= e) ++a;
        snprintf(out, len, "%d-%d", a, s.eto[e]);
    }
    Fail crossing(int32_t A, int32_t B, int32_t x, int32_t y, const double* at) const {  // the given edge A-B meets the edge or triangle that holds x-y
        char u[40];
        int32_t e = edge_of(x, y);
        if (e >= 0) { name_edge(e, u, sizeof u); return fail(F_CROSS, at, "the surface cuts itself: edges %d-%d and %s cross", A, B, u); }
        return fail(F_CROSS, at, "the surface cuts itself: edge %d-%d passes through another triangle", A, B);
    }
    // Lists the tets around x-y as a cavity. False when a face of the surface runs into the edge.
    bool edge_cavity(int32_t x, int32_t y) {
        edge_star(x, y, w.cav);
        w.bnd.n = 0;
        bool free = true;
        for (size_t i = 0; i < w.cav.n; ++i) {
            const Tet& T = m.t[w.cav[i]];
            for (int f = 0; f < 4; ++f) {
                const bool c = m.fl[w.cav[i]] >> f & 1;
                if (T.v[f] == x || T.v[f] == y) w.bnd.push({T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]], T.n[f], c}); else free &= !c;
            }
        }
        return free;
    }
    bool sees(int32_t p) { for (size_t i = 0; i < w.bnd.n; ++i) if (vol(w.bnd[i].a, w.bnd[i].b, w.bnd[i].c, p) <= 0) return false; return true; }

    // A helper point on a-b, a piece of the given edge A-B, where the mesh crosses it nearest to its middle. Crossings with
    // edges of the mesh go first: they take at least one touched face away for good, and so do the others once there is no
    // edge left.
    int32_t split_edge(int32_t A, int32_t B, int32_t a, int32_t b) {
        const double *PA = m.pt(A), *PB = m.pt(B);
        int ax = 0;
        for (int k = 1; k < 3; ++k) if (fabs(PB[k] - PA[k]) > fabs(PB[ax] - PA[ax])) ax = k;
        const double mid = (0.5 * (m.pt(a)[ax] + m.pt(b)[ax]) - PA[ax]) / (PB[ax] - PA[ax]);
        double best = 1e300, place[3] = {0, 0, 0};
        int32_t face[3] = {-1, -1, -1}, x = -1, y = -1, bt = -1;
        for (size_t i = 0; i < hit.n; ++i) {
            const int32_t t = hit[i] >> 2, f = hit[i] & 3;
            const Tet& T = m.t[t];
            const int32_t p = T.v[FV[f][0]], q = T.v[FV[f][1]], r = T.v[FV[f][2]];
            const double da = vol(p, q, r, A), db = vol(p, q, r, B);
            if (da == 0 && db == 0) continue;  // it runs inside the plane of this face; its edges show up in other faces
            const double u = da / (da - db), at[3] = {PA[0] + u * (PB[0] - PA[0]), PA[1] + u * (PB[1] - PA[1]), PA[2] + u * (PB[2] - PA[2])};
            const bool z0 = vol(A, B, p, q) == 0, z1 = vol(A, B, q, r) == 0, z2 = vol(A, B, r, p) == 0;
            if (z0 + z1 + z2 > 1) {
                const int32_t v = z0 && z1 ? q : z1 && z2 ? r : p;
                if (v < s.n) throw fail(F_CROSS, m.pt(v), "the surface cuts itself: point %d lies on the edge %d-%d", v, A, B);
                throw fail(F_CROSS, at, "the surface cuts itself at the edge %d-%d", A, B);
            }
            const int32_t ex0 = z0 ? p : z1 ? q : z2 ? r : -1, ey0 = z0 ? q : z1 ? r : z2 ? p : -1;
            if (ex0 < 0 && (m.fl[t] >> f & 1)) {
                const int32_t g = face_of(p, q, r);
                throw fail(F_CROSS, at, "the surface cuts itself: edge %d-%d passes through triangle %d", A, B, g < 0 ? -1 : s.key[g].id);
            }
            if (ex0 >= 0 && edge_of(ex0, ey0) >= 0) throw crossing(A, B, ex0, ey0, at);
            const double far = fabs(u - mid) + (ex0 < 0 ? 10 : 0);
            if (far < best) { best = far; face[0] = p; face[1] = q; face[2] = r; x = ex0; y = ey0; bt = hit[i]; memcpy(place, at, sizeof place); }
        }
        if (bt < 0) throw fail(F_INTERNAL, PA, "the edge %d-%d is missing and nothing crosses it", A, B);
        if (x >= 0) {
            if (!edge_cavity(x, y)) throw crossing(A, B, x, y, place);
        } else {
            const int32_t t[2] = {bt >> 2, m.t[bt >> 2].n[bt & 3]}, skip[2] = {bt & 3, t[1] & 3};
            w.cav.n = w.bnd.n = 0;
            for (int i = 0; i < 2; ++i) {
                const int32_t c = i ? t[1] >> 2 : t[0];
                w.cav.push(c);
                for (int f = 0; f < 4; ++f) if (f != skip[i]) { const Tet& T = m.t[c]; w.bnd.push({T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]], T.n[f], uint8_t(m.fl[c] >> f & 1)}); }
            }
        }
        for (int k = 1; k < 9; ++k) {
            w.ar.reset();
            const Pex P = at(face[0]), Q = at(face[1]), R = at(face[2]);
            Ex da = orient_ex(w.ar, P, Q, R, at(A)), db = orient_ex(w.ar, P, Q, R, at(B));
            Ex u = ratio(da, ex_sub(w.ar, da, db), k);
            const int32_t v = add_helper(A, B, -1, u, one(0));
            if (sees(v)) { ::fill(m, w, v); return v; }
            drop_helper();
        }
        throw fail(F_INTERNAL, m.pt(a), "no place for a helper point on the edge %d-%d", A, B);
    }
    void recover_edges(const std::vector<int32_t>& miss) {
        std::vector<Edge2> todo;
        std::vector<int32_t> id, left;
        Buf<uint8_t> known;
        known.fill(s.eto.n, 0);
        for (int32_t f : miss) for (int k = 0; k < 3; ++k) {
            int32_t a = s.T[3 * f + k], b = s.T[3 * f + (k + 1) % 3], e = s.edge(a, b);
            if (known[e]) continue;
            known[e] = 1;
            if (edge_tet(a, b) < 0) { todo.push_back({std::min(a, b), std::max(a, b)}); id.push_back(e); }
        }
        chain.fill(s.eto.n, -1);
        for (size_t i = 0; i < todo.size(); ++i) left.push_back(int32_t(i));
        for (size_t before = left.size() + 1; !left.empty() && left.size() < before;) {
            before = left.size();
            size_t k = 0;
            for (int32_t i : left) { line = {todo[i].x, todo[i].y}; part = 0; if (!connect()) left[k++] = i; }
            left.resize(k);
        }
        for (int32_t i : left) {
            line = {todo[i].x, todo[i].y};
            for (part = 0; part + 1 < line.size();) {
                if (connect()) { ++part; continue; }
                const int32_t v = split_edge(todo[i].x, todo[i].y, line[part], line[part + 1]);
                line.insert(line.begin() + part + 1, v);
            }
            if (line.size() == 2) continue;
            chain[id[i]] = int32_t(chains.size());
            chains.emplace_back(line.begin() + 1, line.end() - 1);
        }
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Triangles
    // -----------------------------------------------------------------------------------------------------------------
    int32_t fa = 0, fb = 0, fc = 0, fid = 0;  // the triangle at work
    int side(int32_t v) {  // of the plane of the triangle: 1 above, 0 in it, -1 below
        if (v == fa || v == fb || v == fc) return 0;
        if (on_facet(v)) return 0;
        const double d = vol(fa, fb, fc, v);
        return (d > 0) - (d < 0);
    }
    bool on_facet(int32_t v) const {
        if (v == fa || v == fb || v == fc) return true;
        if (!helper(v)) return false;
        for (int32_t c : hp[v - h0].c) if (c >= 0 && c != fa && c != fb && c != fc) return false;
        return true;
    }
    Fail in_facet(int32_t v) const {
        if (v < s.n) return fail(F_CROSS, m.pt(v), "the surface cuts itself: point %d lies on triangle %d", v, fid);
        return fail(F_CROSS, m.pt(v), "the surface cuts itself: another part of it passes through triangle %d", fid);
    }
    void start_facet(int32_t f) {
        fid = f; fa = s.T[3 * f]; fb = s.T[3 * f + 1]; fc = s.T[3 * f + 2];
        std::vector<int32_t> rim;  // its corners and the helper points on its edges, in turning order
        for (int k = 0; k < 3; ++k) {
            const int32_t a = s.T[3 * f + k], b = s.T[3 * f + (k + 1) % 3], c = chain[s.edge(a, b)];
            rim.push_back(a);
            if (c < 0) continue;
            if (a < b) rim.insert(rim.end(), chains[c].begin(), chains[c].end()); else rim.insert(rim.end(), chains[c].rbegin(), chains[c].rend());
        }
        open.clear();
        for (size_t i = 0; i < rim.size(); ++i) open.push_back({rim[i], rim[(i + 1) % rim.size()]});
    }
    // Marks the faces of the mesh that lie in the triangle, inwards from its rim. open keeps the directed edges with a part
    // of the triangle on their left that is not a face yet. Around such an edge x-y the tets (x, y, z1, z2) turn to the left,
    // so a face x-y-z1 lies in the triangle when z1 is in its plane and z2 above it.
    static bool take(std::vector<Edge2>& l, const Edge2& q) {
        for (Edge2& e : l) if (e.x == q.x && e.y == q.y) { e = l.back(); l.pop_back(); return true; }
        return false;
    }
    void cover() {
        std::vector<Edge2> todo;
        todo.swap(open);
        while (!todo.empty()) {
            const Edge2 e = todo.back();
            todo.pop_back();
            edge_star(e.x, e.y, es);
            int32_t t = -1, z = -1;
            for (size_t k = 0; k < es.n && t < 0; ++k) {
                const Tet& T = m.t[es[k]];
                const int a = where(T, e.x), b = where(T, e.y), c = EV[a][b][0], d = EV[a][b][1];
                if (side(T.v[c]) == 0 && side(T.v[d]) > 0) { t = 4 * es[k] + d; z = T.v[c]; }
            }
            if (t < 0) { open.push_back(e); continue; }
            if (!on_facet(z)) throw in_facet(z);
            mark(t >> 2, t & 3);
            const Edge2 more[2] = {{e.y, z}, {z, e.x}};
            for (const Edge2& q : more) if (!take(todo, q) && !take(open, q)) todo.push_back({q.y, q.x});
        }
    }
    // Edges of the mesh that pass through the part of the triangle without faces: from the tets (x, y, z1, z2) at its open
    // edges with z1 below and z2 above on through every face that has points on both sides.
    void find_piercing() {
        pierce.clear();
        sec.n = 0;
        for (const Edge2& e : open) {
            const int32_t x = e.x, y = e.y;
            edge_star(x, y, es);
            for (size_t k = 0; k < es.n; ++k) {
                const Tet& T = m.t[es[k]];
                const int a = where(T, x), b = where(T, y);
                if ((m.fl[es[k]] & SEEN) || side(T.v[EV[a][b][0]]) >= 0 || side(T.v[EV[a][b][1]]) <= 0) continue;
                m.fl[es[k]] |= SEEN;
                sec.push(es[k]);
            }
        }
        for (size_t i = 0; i < sec.n; ++i) {
            const Tet& T = m.t[sec[i]];
            int g[4];
            for (int k = 0; k < 4; ++k) {
                g[k] = side(T.v[k]);
                if (g[k] == 0 && !on_facet(T.v[k])) { unsee(); throw in_facet(T.v[k]); }
            }
            for (int a = 0; a < 4; ++a) for (int b = a + 1; b < 4; ++b) if (g[a] * g[b] < 0) {
                Edge2 e = {std::min(T.v[a], T.v[b]), std::max(T.v[a], T.v[b])};
                bool known = false;
                for (const Edge2& q : pierce) known |= q.x == e.x && q.y == e.y;
                if (!known) pierce.push_back(e);
            }
            for (int f = 0; f < 4; ++f) {
                const int a = g[FV[f][0]], b = g[FV[f][1]], c = g[FV[f][2]], n = T.n[f];
                if (std::min(a, std::min(b, c)) >= 0 || std::max(a, std::max(b, c)) <= 0 || n < 0 || (m.fl[n >> 2] & SEEN)) continue;
                m.fl[n >> 2] |= SEEN;
                sec.push(n >> 2);
            }
        }
        unsee();
    }
    void unsee() { for (size_t i = 0; i < sec.n; ++i) m.fl[sec[i]] &= uint8_t(~SEEN); }
    // Shares of the corners a, b, c in the point where x-y meets the plane.
    void shares(int32_t x, int32_t y, double* g) {
        g[0] = vol(x, y, fb, fc); g[1] = vol(x, y, fc, fa); g[2] = vol(x, y, fa, fb);
        const double q = g[0] + g[1] + g[2];
        for (int k = 0; k < 3; ++k) g[k] = q != 0 ? g[k] / q : 1.0 / 3;
    }
    void split_piercing() {
        double best = -1e300, at[3] = {0, 0, 0};
        Edge2 e = pierce[0];
        for (const Edge2& q : pierce) {
            double g[3];
            shares(q.x, q.y, g);
            const double* P[3] = {m.pt(fa), m.pt(fb), m.pt(fc)};
            const double c[3] = {g[0] * P[0][0] + g[1] * P[1][0] + g[2] * P[2][0], g[0] * P[0][1] + g[1] * P[1][1] + g[2] * P[2][1], g[0] * P[0][2] + g[1] * P[1][2] + g[2] * P[2][2]};
            const int32_t o = edge_of(q.x, q.y);
            if (o >= 0) { char u[40]; name_edge(o, u, sizeof u); throw fail(F_CROSS, c, "the surface cuts itself: edge %s passes through triangle %d", u, fid); }
            const double d = std::min(g[0], std::min(g[1], g[2]));
            if (d > best) { best = d; e = q; memcpy(at, c, sizeof at); }
        }
        if (!edge_cavity(e.x, e.y)) throw fail(F_CROSS, at, "the surface cuts itself: another triangle passes through triangle %d", fid);
        for (int k = 1; k < 9; ++k) {
            w.ar.reset();
            const Pex X = this->at(e.x), Y = this->at(e.y), A = this->at(fa), B = this->at(fb), C = this->at(fc);
            Ex wa = orient_ex(w.ar, X, Y, B, C), wb = orient_ex(w.ar, X, Y, C, A), wc = orient_ex(w.ar, X, Y, A, B);
            Ex sum = ex_add(w.ar, ex_add(w.ar, wa, wb), wc), u = ratio(wb, sum, k), v = ratio(wc, sum, k);
            if (ex_sign(u) <= 0 || ex_sign(v) <= 0 || ex_sign(ex_sub(w.ar, ex_add(w.ar, u, v), one(1))) >= 0) continue;
            const int32_t p = add_helper(fa, fb, fc, u, v);
            if (sees(p)) { ::fill(m, w, p); return; }
            drop_helper();
        }
        throw fail(F_INTERNAL, at, "no place for a helper point on triangle %d", fid);
    }
    bool unblock_face() {
        int32_t nw[2 * RMAX][4];
        bool any = false;
        for (const Edge2& e : pierce) {
            const int32_t t = edge_tet(e.x, e.y);
            Ring r;
            if (edge_of(e.x, e.y) >= 0 || !ring(m, t, e.x, e.y, r) || r.n > RMAX) continue;
            int g[RMAX];
            for (int k = 0; k < r.n; ++k) g[k] = side(r.p[k]);
            const double c = refill(r, [](int, int, int) { return 0.0; }, [&](int i, int j) { return g[i] * g[j] < 0 ? 1.0 : 0.0; }, nw);
            if (c < 0 || c > 0.5) continue;
            exchange(m, w, r.t, r.n, nw, 2 * (r.n - 2));
            any = true;
        }
        return any;
    }
    void recover_face(int32_t f) {
        start_facet(f);
        for (;;) {
            cover();
            if (open.empty()) return;
            find_piercing();
            if (pierce.empty()) throw fail(F_INTERNAL, m.pt(fa), "triangle %d is missing and nothing passes through it", f);
            if (!unblock_face()) split_piercing();
        }
    }
    void mark(int32_t t, int f) {
        m.fl[t] |= uint8_t(1 << f);
        const int32_t n = m.t[t].n[f];
        if (n >= 0) m.fl[n >> 2] |= uint8_t(1 << (n & 3));
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Helper points leave the surface
    // -----------------------------------------------------------------------------------------------------------------
    // Fills the polygon p (turning order as seen from the point o, whose side is g) with triangles, best shapes first.
    void fill_polygon(std::vector<int32_t> p, int32_t o, double g, std::vector<int32_t>& out) {
        auto turn = [&](int32_t x, int32_t y, int32_t z) { double v = vol(x, y, z, o); return g > 0 ? v : -v; };
        while (p.size() > 3) {
            const int n = int(p.size());
            int bi = -1;
            double bq = -1;
            for (int i = 0; i < n; ++i) {
                const int32_t a = p[(i + n - 1) % n], b = p[i], c = p[(i + 1) % n];
                if (turn(a, b, c) <= 0) continue;
                bool ear = true;
                for (int k = 0; k < n && ear; ++k) {
                    const int32_t v = p[k];
                    if (v != a && v != b && v != c) ear = !(turn(a, b, v) >= 0 && turn(b, c, v) >= 0 && turn(c, a, v) >= 0);
                }
                if (!ear) continue;
                const double *A = m.pt(a), *B = m.pt(b), *C = m.pt(c);
                double l = 0, u[3], v[3], ar2 = 0;
                for (int k = 0; k < 3; ++k) { u[k] = B[k] - A[k]; v[k] = C[k] - A[k]; l += u[k] * u[k] + v[k] * v[k] + (C[k] - B[k]) * (C[k] - B[k]); }
                for (int k = 0; k < 3; ++k) { const double x = u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3]; ar2 += x * x; }
                const double q = ar2 / (l * l);
                if (q > bq) { bq = q; bi = i; }
            }
            if (bi < 0) throw fail(F_INTERNAL, m.pt(p[0]), "a part of a triangle could not be filled again");
            out.push_back(p[(bi + n - 1) % n]); out.push_back(p[bi]); out.push_back(p[(bi + 1) % n]);
            p.erase(p.begin() + bi);
        }
        out.insert(out.end(), p.begin(), p.end());
    }
    struct Fan { int32_t f, o; int side; double g, nrm[3]; std::vector<Edge2> rays; std::vector<int32_t> tri, face; };  // one given triangle around the point
    struct Side { int sector, fan; bool up; };
    Buf<int32_t> mine;  // tet -> its place in the list at hand
    // Takes the helper point v off the surface: the given triangles around it are filled again without it, and in every
    // sector of the body between them a free point takes its place. That point stands well inside, because flat parts of a
    // surface leave pockets as thin as the rounding of their points; its cavity starts with the tets around v and grows
    // until it sees all sides. False when there is no place for it.
    bool lift(int32_t v) {
        const std::vector<int32_t> st = around[v - h0];
        const int ns = int(st.size());
        std::vector<int> sector(ns, -1), stack;
        for (size_t i = mine.n; i < m.t.n; ++i) mine.push(-1);
        for (int i = 0; i < ns; ++i) mine[st[i]] = i;
        int nsec = 0;
        for (int i = 0; i < ns; ++i) {
            if (sector[i] >= 0) continue;
            sector[i] = nsec;
            stack.push_back(i);
            while (!stack.empty()) {
                const int k = stack.back();
                stack.pop_back();
                const Tet& T = m.t[st[k]];
                for (int f = 0; f < 4; ++f) {
                    if (T.v[f] == v || (m.fl[st[k]] >> f & 1)) continue;
                    const int j = mine[T.n[f] >> 2];
                    if (sector[j] < 0) { sector[j] = nsec; stack.push_back(j); }
                }
            }
            ++nsec;
        }
        for (int i = 0; i < ns; ++i) mine[st[i]] = -1;
        // the faces of the surface at v by given triangle, and the sides of these that belong to the body
        std::vector<Fan> fan;
        std::vector<Side> sides;
        for (int i = 0; i < ns; ++i) {
            const Tet& T = m.t[st[i]];
            for (int f = 0; f < 4; ++f) {
                if (T.v[f] == v || !(m.fl[st[i]] >> f & 1)) continue;
                const int32_t x = T.v[FV[f][0]], y = T.v[FV[f][1]], z = T.v[FV[f][2]], k = face_of(x, y, z);
                if (k < 0) throw fail(F_INTERNAL, m.pt(v), "a face of the surface has no triangle");
                const int32_t id = s.key[k].id, a = s.T[3 * id], b = s.T[3 * id + 1], c = s.T[3 * id + 2];
                size_t j = 0, q = 0;
                while (j < fan.size() && fan[j].f != id) ++j;
                if (j == fan.size()) {
                    fan.push_back({});
                    Fan& F = fan.back();
                    F.f = id;
                    F.side = -1;
                    F.o = off_plane(a, b, c, F.g);
                    const double *A = m.pt(a), *B = m.pt(b), *C = m.pt(c);
                    double l = 0;
                    for (int d = 0; d < 3; ++d) { const int u = (d + 1) % 3, r = (d + 2) % 3; F.nrm[d] = (B[u] - A[u]) * (C[r] - A[r]) - (B[r] - A[r]) * (C[u] - A[u]); l += F.nrm[d] * F.nrm[d]; }
                    for (int d = 0; d < 3; ++d) F.nrm[d] /= sqrt(l);
                }
                const bool up = vol(a, b, c, T.v[f]) > 0;
                while (q < sides.size() && !(sides[q].sector == sector[i] && sides[q].fan == int(j) && sides[q].up == up)) ++q;
                if (q == sides.size()) sides.push_back({sector[i], int(j), up});
                if (fan[j].side < 0) fan[j].side = int(q);
                if (fan[j].side != int(q)) continue;
                const int32_t p0 = x == v ? y : y == v ? z : x, p1 = x == v ? z : y == v ? x : y;  // (v, p0, p1) turns like (x, y, z)
                fan[j].rays.push_back({up ? p0 : p1, up ? p1 : p0});
            }
        }
        for (Fan& F : fan) {  // the polygon around v, then its triangles
            size_t i0 = 0;
            for (size_t i = 0; i < F.rays.size(); ++i) {
                bool first = true;
                for (const Edge2& e : F.rays) first &= e.y != F.rays[i].x;
                if (first) { i0 = i; break; }
                if (F.rays[i].x < F.rays[i0].x) i0 = i;
            }
            std::vector<int32_t> p;
            const int32_t at0 = F.rays[i0].x;
            int32_t now = at0;
            do {
                p.push_back(now);
                size_t i = 0;
                while (i < F.rays.size() && F.rays[i].x != now) ++i;
                now = i < F.rays.size() ? F.rays[i].y : -1;
            } while (now >= 0 && now != at0);
            if (p.size() < 3) throw fail(F_INTERNAL, m.pt(v), "a helper point has too few faces around it");
            fill_polygon(p, F.o, F.g, F.tri);
            F.face.assign(F.tri.size() / 3, -1);
        }
        // a place and a cavity in every sector
        const int32_t np = int32_t(m.vt.n);
        const double P[4] = {m.pt(v)[0], m.pt(v)[1], m.pt(v)[2], m.pt(v)[3]};
        std::vector<std::vector<int32_t>> room(nsec);
        std::vector<int32_t> cav;
        for (int32_t t : st) m.fl[t] |= CAV;
        bool ok = true;
        for (int c = 0; c < nsec && ok; ++c) {
            const int32_t u = m.add_point(P[0], P[1], P[2], P[3]);
            w.points(m.vt.n);
            double d[3] = {0, 0, 0}, l = 0, len = 0, best = 1e300, bx[3] = {0, 0, 0};
            int nl = 0;
            for (const Side& S : sides) if (S.sector == c) {
                const Fan& F = fan[S.fan];
                for (int q = 0; q < 3; ++q) d[q] += S.up ? F.nrm[q] : -F.nrm[q];
                for (size_t i = 0; i < F.tri.size(); ++i, ++nl) {
                    const double *A = m.pt(F.tri[i]), *B = m.pt(F.tri[i % 3 == 2 ? i - 2 : i + 1]);
                    len += sqrt((A[0] - B[0]) * (A[0] - B[0]) + (A[1] - B[1]) * (A[1] - B[1]) + (A[2] - B[2]) * (A[2] - B[2]));
                }
            }
            for (int q = 0; q < 3; ++q) l += d[q] * d[q];
            double step = l > 0 ? 0.5 * len / nl / sqrt(l) : 0;
            for (int it = 0; it < 64 && step > 0 && best > 10 && !(it > 8 && best < 1e300); ++it, step *= 0.5) {
                double *X = m.x.p + 4 * size_t(u), worst = 0;
                for (int q = 0; q < 3; ++q) X[q] = P[q] + step * d[q];
                bool sees = true;
                for (const Side& S : sides) if (S.sector == c) {
                    const std::vector<int32_t>& t = fan[S.fan].tri;
                    for (size_t i = 0; i < t.size() && sees; i += 3) {
                        const int32_t p = t[i], q = t[i + (S.up ? 1 : 2)], r = t[i + (S.up ? 2 : 1)];
                        sees = vol(p, q, r, u) > 0;
                        worst = std::max(worst, badness(m.pt(p), m.pt(q), m.pt(r), X));
                    }
                }
                cav.clear();
                for (int i = 0; i < ns; ++i) if (sector[i] == c) cav.push_back(st[i]);
                const size_t own = cav.size();
                for (size_t i = 0; i < cav.size() && sees; ++i) {
                    const Tet& T = m.t[cav[i]];
                    const int at = where(T, v);
                    for (int f = 0; f < 4 && sees; ++f) {
                        if (at >= 0 && f != at) continue;
                        const int32_t n = T.n[f];
                        const bool con = m.fl[cav[i]] >> f & 1;
                        if (!con && (m.fl[n >> 2] & CAV)) { sees = std::find(cav.begin(), cav.end(), n >> 2) != cav.end(); continue; }
                        if (vol(T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]], u) > 0) { worst = std::max(worst, badness(m.pt(T.v[FV[f][0]]), m.pt(T.v[FV[f][1]]), m.pt(T.v[FV[f][2]]), X)); continue; }
                        if (con) { sees = false; break; }
                        m.fl[n >> 2] |= CAV;
                        cav.push_back(n >> 2);
                    }
                }
                for (size_t i = own; i < cav.size(); ++i) m.fl[cav[i]] &= uint8_t(~CAV);
                if (sees && worst < best) { best = worst; room[c] = cav; memcpy(bx, X, sizeof bx); }
            }
            ok = best < 1e300;
            memcpy(m.x.p + 4 * size_t(u), bx, sizeof bx);
            for (int32_t t : room[c]) m.fl[t] |= CAV;
        }
        for (int32_t t : st) m.fl[t] &= uint8_t(~CAV);
        for (const std::vector<int32_t>& r : room) for (int32_t t : r) m.fl[t] &= uint8_t(~CAV);
        if (!ok) { m.vt.n = np; m.x.n = 4 * size_t(np); return false; }
        for (int c = 0; c < nsec; ++c) {
            const int32_t label = body[room[c][0]];
            w.cav.n = w.bnd.n = 0;
            for (int32_t t : room[c]) { w.cav.push(t); m.fl[t] |= CAV; }
            for (int32_t t : room[c]) {
                const Tet& T = m.t[t];
                const int at = where(T, v);
                for (int f = 0; f < 4; ++f) {
                    const bool con = m.fl[t] >> f & 1;
                    if ((at < 0 || f == at) && (con || !(m.fl[T.n[f] >> 2] & CAV))) w.bnd.push({T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]], T.n[f], con});
                    m.vt[T.v[f]] = -1;  // stays so for free points that the cavity swallows
                    if (!helper(T.v[f])) continue;
                    std::vector<int32_t>& l = around[T.v[f] - h0];
                    l.erase(std::find(l.begin(), l.end(), t));
                }
            }
            for (const Side& S : sides) if (S.sector == c) {
                Fan& F = fan[S.fan];
                for (size_t i = 0; i < F.tri.size(); i += 3) {
                    w.bnd.push({F.tri[i], F.tri[i + (S.up ? 1 : 2)], F.tri[i + (S.up ? 2 : 1)], F.face[i / 3], 1});
                    F.face[i / 3] = -2 - int32_t(w.bnd.n);  // its place in the list, until the tet has a number
                }
            }
            ::fill(m, w, np + c);
            body.resize(m.t.n);
            for (Fan& F : fan) for (int32_t& f : F.face) if (f < -1) f = 4 * w.nw[-3 - f] + 3;
            for (size_t i = 0; i < w.nw.n; ++i) {
                body[w.nw[i]] = label;
                for (int k = 0; k < 3; ++k) if (helper(m.t[w.nw[i]].v[k])) around[m.t[w.nw[i]].v[k] - h0].push_back(w.nw[i]);
            }
        }
        m.vt[v] = -1;
        return true;
    }
    void lift_all() {
        around.assign(hp.size(), {});
        for (size_t t = 0; t < m.t.n; ++t) if (!(m.fl[t] & DEAD)) for (int k = 0; k < 4; ++k) if (helper(m.t[t].v[k])) around[m.t[t].v[k] - h0].push_back(int32_t(t));
        std::vector<int32_t> todo;
        for (size_t i = 0; i < hp.size(); ++i) todo.push_back(h0 + int32_t(i));
        for (size_t before = todo.size() + 1; !todo.empty() && todo.size() < before;) {
            before = todo.size();
            size_t k = 0;
            for (int32_t v : todo) if (!lift(v)) todo[k++] = v;
            todo.resize(k);
        }
        if (!todo.empty()) throw fail(F_INTERNAL, m.pt(todo[0]), "the surface leaves no room for a point beside it");
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Inside and outside
    // -----------------------------------------------------------------------------------------------------------------
    // Is d on the outer side of triangle id, of which x-y-z is a part, seen so that (x, y, z, d) is positive?
    bool outer(int32_t id, int32_t x, int32_t y, int32_t z, int32_t d) {
        const int32_t* t = s.T + 3 * size_t(id);
        if (helper(x) || helper(y) || helper(z)) return vol(t[0], t[1], t[2], d) > 0;
        return t[0] == x ? t[1] == y : t[0] == y ? t[1] == z : t[1] == x;
    }
    // f(part, first tet, tet after the last) for even parts of the mesh. The parts do not depend on the number of threads.
    int parts() const { return int(std::max<size_t>(1, std::min<size_t>(64, m.t.n / 8192))); }
    template <class F> void split(const F& f) {
        const int nc = parts();
        pool.run(nc, [&](int c, int) { f(c, int32_t(m.t.n * c / nc), int32_t(m.t.n * (c + 1) / nc)); });
    }
    // f(triangle) for all given triangles with the corners of key k.
    template <class F> void alike(int32_t k, const F& f) const {
        for (size_t j = k; j < s.key.n && s.key[j].b == s.key[k].b && s.key[j].c == s.key[k].c && s.lowest(s.key[j].id) == s.lowest(s.key[k].id); ++j) f(s.key[j].id);
    }
    // Body number of every tet. Tets that are not parted by a face of the surface form a group; it belongs to the last shell
    // that it is inside of, and to none (-1) when it is outside of all.
    // To find the groups every tet points to one with a lower number or to itself. Many threads can join groups at the same
    // time in this way (J. Jaiganesh and M. Burtscher, "A high-performance connected components implementation for GPUs",
    // HPDC 2018), and the root is the lowest number of the group in the end, whatever the order was.
    void regions() {
        body.resize(m.t.n);
        int32_t* up = body.p;
        auto get = [&](int32_t t) { return __atomic_load_n(up + t, __ATOMIC_RELAXED); };
        auto root = [&](int32_t t) {
            for (;;) {
                const int32_t p = get(t), g = get(p);
                if (g == p) return p;
                __atomic_store_n(up + t, g, __ATOMIC_RELAXED);
                t = g;
            }
        };
        split([&](int, int32_t a, int32_t e) { for (int32_t t = a; t < e; ++t) up[t] = t; });
        split([&](int, int32_t a, int32_t e) {
            for (int32_t t = a; t < e; ++t) {
                if (m.fl[t] & DEAD) continue;
                for (int f = 0; f < 4; ++f) {
                    const int32_t u = m.t[t].n[f] >> 2;
                    if (u < 0 || u > t || (m.fl[t] >> f & 1)) continue;
                    for (int32_t x = root(t), y = root(u); x != y; x = root(x), y = root(y)) {
                        if (x < y) std::swap(x, y);
                        int32_t was = x;
                        if (__atomic_compare_exchange_n(up + x, &was, y, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) break;
                    }
                }
            }
        });
        // the sides that each group has of the shells: 1 for the inner side, 2 for the outer one
        struct Met { int32_t root, shell, side, id; };
        struct Part { std::vector<Met> met; std::vector<int32_t> late; Met last[64]; };
        std::vector<Part> part(parts());
        auto meet = [&](Part& P, int32_t t, int f) {
            const Tet& T = m.t[t];
            const int32_t x = T.v[FV[f][0]], y = T.v[FV[f][1]], z = T.v[FV[f][2]], k = face_of(x, y, z), r = root(t);
            if (k < 0) throw fail(F_INTERNAL, m.pt(x), "a face of the surface has no triangle");
            alike(k, [&](int32_t id) {
                const Met q = {r, s.shell[id], outer(id, x, y, z, T.v[f]) ? 2 : 1, id};
                Met& l = P.last[(r * 5u + q.shell * 2u + q.side) & 63];
                if (l.root == q.root && l.shell == q.shell && l.side == q.side) return;
                l = q;
                P.met.push_back(q);
            });
        };
        split([&](int c, int32_t a, int32_t e) {
            Part& P = part[c];
            for (Met& l : P.last) l.root = -1;
            for (int32_t t = a; t < e; ++t) {
                if ((m.fl[t] & DEAD) || !(m.fl[t] & CON)) continue;
                const int32_t* v = m.t[t].v;
                const bool one = helper(v[0]) || helper(v[1]) || helper(v[2]) || helper(v[3]);  // its exact signs are for one thread
                for (int f = 0; f < 4; ++f) if (m.fl[t] >> f & 1) { if (one) P.late.push_back(4 * t + f); else meet(P, t, f); }
            }
        });
        std::vector<Met> met;
        for (Part& P : part) {
            for (int32_t e : P.late) meet(P, e >> 2, e & 3);
            met.insert(met.end(), P.met.begin(), P.met.end());
        }
        std::sort(met.begin(), met.end(), [](const Met& p, const Met& q) { return p.root != q.root ? p.root < q.root : p.shell != q.shell ? p.shell < q.shell : p.side != q.side ? p.side < q.side : p.id < q.id; });
        for (size_t i = 0; i + 1 < met.size(); ++i) {
            const Met &p = met[i], &q = met[i + 1];
            if (p.root == q.root && p.shell == q.shell && p.side != q.side) throw fail(F_INPUT, m.pt(s.T[3 * size_t(q.id)]), "the surface is not oriented alike everywhere, or it touches itself, at triangle %d", q.id);
        }
        std::vector<Edge2> in;  // the groups inside of a shell, and the last one of their shells
        for (const Met& q : met) if (q.side == 1) { if (in.empty() || in.back().x != q.root) in.push_back({q.root, q.shell}); else in.back().y = q.shell; }
        auto shell_of = [&](int32_t r) {
            auto i = std::lower_bound(in.begin(), in.end(), r, [](const Edge2& p, int32_t r) { return p.x < r; });
            return i == in.end() || i->x != r ? -1 : i->y;
        };
        for (int32_t v = s.n; v < s.n + 4; ++v) if (m.vt[v] >= 0) {
            const int32_t b = shell_of(root(m.vt[v]));
            if (b >= 0) throw fail(F_INPUT, nullptr, "the triangles of shell %d are oriented inwards", b);
        }
        split([&](int, int32_t a, int32_t e) {
            for (int32_t t = a; t < e; ++t) { int32_t r = t; for (int32_t p; (p = get(r)) != r;) r = p; __atomic_store_n(up + t, r, __ATOMIC_RELAXED); }
        });
        split([&](int, int32_t a, int32_t e) {
            for (int32_t t = a, r = -1, b = -1; t < e; ++t) { if (up[t] != r) { r = up[t]; b = shell_of(r); } up[t] = b; }
        });
    }
    void carve() {
        regions();
        split([&](int, int32_t a, int32_t e) {
            for (int32_t t = a; t < e; ++t) if (!(m.fl[t] & DEAD) && (m.fl[t] & CON) && body[t] >= 0) for (int32_t& n : m.t[t].n) if (n >= 0 && body[n >> 2] < 0) n = -1;
        });
        m.vt.fill(m.vt.n, -1);
        for (size_t t = m.t.n; t-- > 0;) {
            if (m.fl[t] & DEAD) continue;
            if (body[t] < 0) m.kill(int32_t(t)); else for (int k = 0; k < 4; ++k) m.vt[m.t[t].v[k]] = int32_t(t);
        }
    }

    // The whole way from the Delaunay mesh of the points to the mesh of the bodies.
    void run() {
        Buf<uint8_t> have;
        have.fill(s.nt, 0);
        split([&](int, int32_t a, int32_t e) {
            for (int32_t t = a; t < e; ++t) {
                if (__atomic_load_n(&m.fl[t], __ATOMIC_RELAXED) & DEAD) continue;
                const Tet& T = m.t[t];
                for (int f = 0; f < 4; ++f) {
                    const int32_t o = T.n[f];
                    if (o < 4 * t) continue;
                    const int32_t k = s.tri(T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]]);
                    if (k < 0) continue;
                    __atomic_fetch_or(&m.fl[t], uint8_t(1 << f), __ATOMIC_RELAXED);
                    __atomic_fetch_or(&m.fl[o >> 2], uint8_t(1 << (o & 3)), __ATOMIC_RELAXED);
                    alike(k, [&](int32_t id) { __atomic_store_n(&have[id], uint8_t(1), __ATOMIC_RELAXED); });
                }
            }
        });
        std::vector<int32_t> miss;
        for (int32_t f = 0; f < s.nt; ++f) if (!have[f]) miss.push_back(f);
        recover_edges(miss);
        for (int32_t f : miss) recover_face(f);
        carve();
        lift_all();
    }
};
