// fastmesh/native/fm_tet_mesh.h - the tet mesh and its basic operations (a part of fm_tet.cpp).
//
// Own code, written from these papers:
//  - Incremental Delaunay insertion by cavities: A. Bowyer (1981) and D. F. Watson (1981), The Computer Journal 24.
//  - Insertion in random rounds, each along a space-filling curve: N. Amenta, S. Choi and G. Rote, "Incremental
//    constructions con BRIO", SoCG 2003. Hilbert curve by state tables: C. Hamilton, "Compact Hilbert Indices",
//    Dalhousie University, report CS-2006-07.
//
// Conventions: a tet (v0,v1,v2,v3) has orient > 0. Face f lies opposite vertex f; FV[f] lists it so that
// (FV[f][0], FV[f][1], FV[f][2], v[f]) is again a valid tet. n[f] = 4 * tet + face on the other side, or -1.

// Growing array without initialisation, aligned for SIMD loads.
template <class T> struct Buf {
    T* p = nullptr;
    size_t n = 0, cap = 0;
    Buf() {}
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { fm_aligned_free(p); }
    void reserve(size_t m) {
        if (m <= cap) return;
        size_t c = std::max(m, cap + cap / 2 + 64);
        T* q = (T*)fm_aligned(c * sizeof(T));
        if (!q) throw std::bad_alloc();
        if (n) memcpy((void*)q, (const void*)p, n * sizeof(T));
        fm_aligned_free(p);
        p = q; cap = c;
    }
    void resize(size_t m) { reserve(m); n = m; }
    void push(const T& v) { if (n == cap) { T c = v; reserve(n + 1); p[n++] = c; } else p[n++] = v; }
    void fill(size_t m, T v) { resize(m); for (size_t i = 0; i < m; ++i) p[i] = v; }
    void swap(Buf& o) { std::swap(p, o.p); std::swap(n, o.n); std::swap(cap, o.cap); }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};

// What the caller sees when the input cannot be meshed: a sentence with the place in it.
struct Fail { int code; char msg[400]; double at[3]; };
enum { F_INPUT = 1, F_OPEN = 2, F_CROSS = 3, F_INTERNAL = 9 };
static Fail fail(int code, const double* at, const char* fmt, ...) {
    Fail f;
    f.code = code;
    for (int k = 0; k < 3; ++k) f.at[k] = at ? at[k] : 0.0;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(f.msg, sizeof f.msg, fmt, ap);
    va_end(ap);
    if (at && n >= 0 && n < (int)sizeof f.msg) snprintf(f.msg + n, sizeof f.msg - n, " near x %.6g, y %.6g, z %.6g", at[0], at[1], at[2]);
    return f;
}

struct alignas(32) Tet { int32_t v[4], n[4]; };
static const int FV[4][3] = {{1, 3, 2}, {0, 2, 3}, {0, 3, 1}, {0, 1, 2}};
// (i, j, EV[i][j][0], EV[i][j][1]) is an even order of 0..3
static const int8_t EV[4][4][2] = {{{-1, -1}, {2, 3}, {3, 1}, {1, 2}}, {{3, 2}, {-1, -1}, {0, 3}, {2, 0}}, {{1, 3}, {3, 0}, {-1, -1}, {0, 1}}, {{2, 1}, {0, 2}, {1, 0}, {-1, -1}}};

static inline int where(const Tet& T, int32_t v) { return T.v[0] == v ? 0 : T.v[1] == v ? 1 : T.v[2] == v ? 2 : T.v[3] == v ? 3 : -1; }

enum : uint8_t { CON = 15, DEAD = 16, CAV = 32, SEEN = 64, WAIT = 128 };  // tet flags: bits 0-3 a face of the given surface

struct Mesh {
    Buf<double> x;      // x, y, z and wanted size per point
    Buf<Tet> t;
    Buf<uint8_t> fl;
    Buf<int32_t> vt;    // one tet of every point
    Buf<int32_t> fre;   // dead tets, ready for use
    const double* pt(int32_t v) const { return x.p + 4 * size_t(v); }
    int32_t slot() {
        if (fre.n) return fre[--fre.n];
        t.resize(t.n + 1);
        fl.resize(t.n);
        return int32_t(t.n - 1);
    }
    void kill(int32_t i) { fl[i] = DEAD; fre.push(i); }
    int32_t add_point(double a, double b, double c, double h) {
        size_t n = vt.n;
        x.resize(4 * n + 4);
        x[4 * n] = a; x[4 * n + 1] = b; x[4 * n + 2] = c; x[4 * n + 3] = h;
        vt.push(-1);
        return int32_t(n);
    }
};

struct Bface { int32_t a, b, c, ext; uint8_t con; };  // a face of a cavity seen from inside, and what lies behind it
struct Slot3 { int32_t a, b, c, n; };

// Scratch memory of one thread.
struct Work {
    Arena ar;
    Buf<int32_t> cav, seen, nw, loc, lv, tab, st, st2;
    Buf<Bface> bnd;
    Buf<uint64_t> hkey;
    Buf<int32_t> hval;
    Buf<Slot3> face;
    uint32_t rnd = 12345;
    uint32_t next() { rnd ^= rnd << 13; rnd ^= rnd >> 17; rnd ^= rnd << 5; return rnd; }
    void points(size_t n) { size_t o = loc.n; if (n > o) { loc.resize(n); for (size_t i = o; i < n; ++i) loc[i] = -1; } }
};

// ---------------------------------------------------------------------------------------------------------------------
// Order of insertion
// ---------------------------------------------------------------------------------------------------------------------
struct Hilbert {
    uint8_t nxt[24][8], idx[24][8];
    Hilbert() {
        auto gc = [](int i) { return i ^ (i >> 1); };
        auto tsb = [](int i) { int k = 0; while (i & 1) { i >>= 1; ++k; } return k; };
        auto rol = [](int b, int k) { k %= 3; return ((b << k) | (b >> (3 - k))) & 7; };
        auto ror = [&](int b, int k) { return rol(b, 3 - k % 3); };
        int inv[8];
        for (int i = 0; i < 8; ++i) inv[gc(i)] = i;
        for (int e = 0; e < 8; ++e) for (int d = 0; d < 3; ++d) for (int b = 0; b < 8; ++b) {
            int w = inv[ror(b ^ e, d + 1)];
            int ew = w ? gc(2 * ((w - 1) / 2)) : 0, dw = w == 0 ? 0 : (w & 1) ? tsb(w) % 3 : tsb(w - 1) % 3;
            idx[3 * e + d][b] = uint8_t(w);
            nxt[3 * e + d][b] = uint8_t(3 * (e ^ rol(ew, d + 1)) + (d + dw + 1) % 3);
        }
    }
    uint64_t key(uint32_t x, uint32_t y, uint32_t z, int bits) const {
        uint64_t h = 0;
        int s = 0;
        for (int i = bits - 1; i >= 0; --i) {
            int b = int((x >> i) & 1) | int((y >> i) & 1) << 1 | int((z >> i) & 1) << 2;
            h = h << 3 | idx[s][b];
            s = nxt[s][b];
        }
        return h;
    }
};
static const Hilbert HIL;

struct Grid {  // maps a point to integer cells of its bounding box
    double lo[3], f;
    int bits;
    Grid(const double* x, size_t n, int bits_) : bits(bits_) {
        double hi[3] = {-1e300, -1e300, -1e300};
        for (int k = 0; k < 3; ++k) lo[k] = 1e300;
        for (size_t i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], x[4 * i + k]); hi[k] = std::max(hi[k], x[4 * i + k]); }
        double w = std::max(hi[0] - lo[0], std::max(hi[1] - lo[1], hi[2] - lo[2]));
        f = w > 0 ? (double(1u << bits) - 0.5) / w : 0;
    }
    uint64_t key(const double* p) const { return HIL.key(uint32_t((p[0] - lo[0]) * f), uint32_t((p[1] - lo[1]) * f), uint32_t((p[2] - lo[2]) * f), bits); }
};
static inline uint64_t mix64(uint64_t h) {  // splitmix64, S. Vigna, public domain
    h += 0x9e3779b97f4a7c15ull;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
    return h ^ (h >> 31);
}
struct KeyId { uint64_t k; int32_t i; };
static inline bool operator<(const KeyId& a, const KeyId& b) { return a.k != b.k ? a.k < b.k : a.i < b.i; }

// Random rounds, each eight times as large as the one before it, and the Hilbert curve inside a round. Points with a zero
// in used are left out.
static void brio_order(const double* x, int32_t n, const uint8_t* used, Buf<KeyId>& o) {
    o.reserve(n);
    o.n = 0;
    if (!n) return;
    Grid g(x, n, 16);
    int top = 0;
    while ((int64_t(n) >> (3 * top)) > 60) ++top;
    for (int32_t i = 0; i < n; ++i) if (!used || used[i]) {
        int r = std::min(top, __builtin_ctzll(mix64(uint64_t(i)) | (1ull << 60)) / 3);
        o.push({uint64_t(top - r) << 48 | g.key(x + 4 * size_t(i)), i});
    }
    std::sort(o.p, o.p + o.n);
}

// ---------------------------------------------------------------------------------------------------------------------
// Point location and insertion
// ---------------------------------------------------------------------------------------------------------------------
// The tet that holds p (or has it on its boundary), found by walking from t through faces that separate them. The quick
// form takes p for inside of a face when rounding could turn the sign, so it may end next to that tet.
template <bool QUICK = false> static int32_t locate(const Mesh& m, Work& w, const double* p, int32_t t) {
    __m256d P = _mm256_load_pd(p);
    int from = -1;
    for (;;) {
        const Tet& T = m.t[t];
        Four q = four(m.x.p, T.v, P);
        int neg = _mm256_movemask_pd(_mm256_cmp_pd(q.s, _mm256_set1_pd(-q.bo), _CMP_LT_OQ));
        int amb = _mm256_movemask_pd(_mm256_cmp_pd(q.s, _mm256_set1_pd(q.bo), _CMP_LE_OQ)) & ~neg;
        if (from >= 0) { neg &= ~(1 << from); amb &= ~(1 << from); }
        for (int f = 0; amb && !QUICK; ++f, amb >>= 1) if (amb & 1) {
            const double* c[4] = {m.pt(T.v[0]), m.pt(T.v[1]), m.pt(T.v[2]), m.pt(T.v[3])};
            c[f] = p;
            if (orient(w.ar, c[0], c[1], c[2], c[3]) < 0) neg |= 1 << f;
        }
        if (!neg) return t;
        int f = __builtin_ctz(neg);
        if (neg & (neg - 1)) {  // more than one way: take a pseudo-random one, so that no cycle can hold the walk
            int k = int(w.next() % unsigned(__builtin_popcount(neg)));
            for (int g = neg; k--;) { g &= g - 1; f = __builtin_ctz(g); }
        }
        int32_t n = T.n[f];
        if (n < 0) return -1;
        t = n >> 2; from = n & 3;
    }
}

// Conflict of p with a tet: inside its circumsphere, ties by the symbolic perturbation.
static inline bool conflict(const Mesh& m, Work& w, int32_t t, int32_t p, __m256d P) {
    Four q = four<true>(m.x.p, m.t[t].v, P);
    double s = hsum(_mm256_mul_pd(q.s, q.l));
    if (s > q.bi) return true;
    if (-s > q.bi) return false;
    return insphere_sos(w.ar, m.x.p, m.t[t].v, p) > 0;
}

// The cavity of p in a Delaunay mesh, from the tet that holds it: fills w.cav and w.bnd.
static void dig(Mesh& m, Work& w, int32_t p, int32_t t0) {
    __m256d P = _mm256_load_pd(m.pt(p));
    w.cav.n = w.seen.n = w.bnd.n = 0;
    w.cav.push(t0);
    m.fl[t0] |= CAV;
    for (size_t i = 0; i < w.cav.n; ++i) {
        int32_t t = w.cav[i];
        const Tet& T = m.t[t];
        for (int f = 0; f < 4; ++f) {
            int32_t n = T.n[f], u = n >> 2;
            if (n >= 0) {
                if (m.fl[u] & CAV) continue;
                if (!(m.fl[u] & SEEN)) {
                    if (conflict(m, w, u, p, P)) { m.fl[u] |= CAV; w.cav.push(u); continue; }
                    m.fl[u] |= SEEN;
                    w.seen.push(u);
                }
            }
            w.bnd.push({T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]], n, uint8_t(m.fl[t] >> f & 1)});
        }
    }
    for (size_t i = 0; i < w.seen.n; ++i) m.fl[w.seen[i]] &= uint8_t(~SEEN);
}

// Tets from every face of w.bnd to p in place of w.cav. Returns one of them.
static int32_t fill(Mesh& m, Work& w, int32_t p) {
    size_t nb = w.bnd.n, nc = w.cav.n;
    w.nw.resize(nb);
    for (size_t i = 0; i < nb; ++i) w.nw[i] = i < nc ? w.cav[i] : m.slot();
    for (size_t i = nb; i < nc; ++i) m.kill(w.cav[i]);
    w.lv.n = 0;
    w.st2.resize(3 * nb);
    int k = 0;
    for (size_t i = 0; i < nb; ++i) {
        const Bface& b = w.bnd[i];
        int32_t t = w.nw[i];
        const int32_t c[3] = {b.a, b.b, b.c};
        for (int j = 0; j < 3; ++j) {
            int32_t l = w.loc[c[j]];
            if (l < 0) { w.loc[c[j]] = l = k++; w.lv.push(c[j]); m.vt[c[j]] = t; }
            w.st2[3 * i + j] = l;
        }
        Tet& T = m.t[t];
        T.v[0] = b.a; T.v[1] = b.b; T.v[2] = b.c; T.v[3] = p;
        T.n[3] = b.ext;
        if (b.ext >= 0) m.t[b.ext >> 2].n[b.ext & 3] = 4 * t + 3;
        m.fl[t] = uint8_t(b.con << 3);
    }
    for (int i = 0; i < k; ++i) w.loc[w.lv[i]] = -1;
    m.vt[p] = w.nw[0];
    // every directed edge of the cavity surface belongs to one face, the reversed edge to its neighbour
    if (k <= 64) {
        w.tab.resize(4096);
        for (size_t i = 0; i < nb; ++i) {
            int a = w.st2[3 * i], b = w.st2[3 * i + 1], c = w.st2[3 * i + 2];
            int32_t e = 4 * w.nw[i];
            w.tab[a << 6 | b] = e + 2; w.tab[b << 6 | c] = e; w.tab[c << 6 | a] = e + 1;
        }
        for (size_t i = 0; i < nb; ++i) {
            int a = w.st2[3 * i], b = w.st2[3 * i + 1], c = w.st2[3 * i + 2];
            Tet& T = m.t[w.nw[i]];
            T.n[2] = w.tab[b << 6 | a]; T.n[0] = w.tab[c << 6 | b]; T.n[1] = w.tab[a << 6 | c];
        }
    } else {
        size_t cap = 64;
        while (cap < 6 * nb) cap *= 2;
        w.hkey.fill(cap, ~0ull);
        w.hval.resize(cap);
        auto at = [&](int a, int b) { uint64_t key = uint64_t(uint32_t(a)) << 32 | uint32_t(b); size_t h = mix64(key) & (cap - 1); while (w.hkey[h] != ~0ull && w.hkey[h] != key) h = (h + 1) & (cap - 1); w.hkey[h] = key; return h; };
        for (size_t i = 0; i < nb; ++i) {
            int a = w.st2[3 * i], b = w.st2[3 * i + 1], c = w.st2[3 * i + 2];
            int32_t e = 4 * w.nw[i];
            w.hval[at(a, b)] = e + 2; w.hval[at(b, c)] = e; w.hval[at(c, a)] = e + 1;
        }
        for (size_t i = 0; i < nb; ++i) {
            int a = w.st2[3 * i], b = w.st2[3 * i + 1], c = w.st2[3 * i + 2];
            Tet& T = m.t[w.nw[i]];
            T.n[2] = w.hval[at(b, a)]; T.n[0] = w.hval[at(c, b)]; T.n[1] = w.hval[at(a, c)];
        }
    }
    return w.nw[0];
}

// Four far points around everything. They take the ids n..n+3, right after the n given points.
static void far_tet(Mesh& m, int32_t n) {
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300}, c[3], r = 0;
    for (int32_t i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], m.pt(i)[k]); hi[k] = std::max(hi[k], m.pt(i)[k]); }
    for (int k = 0; k < 3; ++k) { c[k] = 0.5 * (lo[k] + hi[k]); r = std::max(r, hi[k] - lo[k]); }
    r *= 40;
    m.add_point(c[0] + r, c[1] + r, c[2] + r, 0);
    m.add_point(c[0] - r, c[1] - r, c[2] + r, 0);
    m.add_point(c[0] - r, c[1] + r, c[2] - r, 0);
    m.add_point(c[0] + r, c[1] - r, c[2] - r, 0);
    int32_t t = m.slot();
    m.t[t] = {{n, n + 1, n + 2, n + 3}, {-1, -1, -1, -1}};
    Arena ar;
    if (orient(ar, m.pt(n), m.pt(n + 1), m.pt(n + 2), m.pt(n + 3)) < 0) std::swap(m.t[t].v[0], m.t[t].v[1]);
    m.fl[t] = 0;
    for (int k = 0; k < 4; ++k) m.vt[n + k] = t;
}

static inline void cross(const double* a, const double* b, double* c) { c[0] = a[1] * b[2] - a[2] * b[1]; c[1] = a[2] * b[0] - a[0] * b[2]; c[2] = a[0] * b[1] - a[1] * b[0]; }
static inline double dot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
// Circumcentre of a tet relative to its first corner; returns the squared radius.
static double ball(const Mesh& m, const Tet& T, double* c) {
    const double* a = m.pt(T.v[0]);
    double e[3][3], x[3][3], l[3];
    for (int i = 0; i < 3; ++i) { const double* b = m.pt(T.v[i + 1]); for (int k = 0; k < 3; ++k) e[i][k] = b[k] - a[k]; l[i] = dot(e[i], e[i]); }
    cross(e[1], e[2], x[0]); cross(e[2], e[0], x[1]); cross(e[0], e[1], x[2]);
    const double d = 0.5 / dot(e[0], x[0]);
    for (int k = 0; k < 3; ++k) c[k] = d * (l[0] * x[0][k] + l[1] * x[1][k] + l[2] * x[2][k]);
    return dot(c, c);
}

// Points of CAD surfaces lie on common spheres again and again, and every such tie asks for exact arithmetic. So each
// point gets a weight in the Delaunay step, a random one far below the square of its distance to the others. That gives
// another triangulation of the same points, unique as well and a Delaunay one up to the size of the weights.
static inline double weight(double h, int32_t i) { return 1e-8 * h * h * double((mix64(uint64_t(i) + 77) >> 44) + 1) / double(1 << 20); }

// The surface while its points go in. A large one leaves a hollow with long tets from wall to wall, which every new point
// has to dig through. So a part of the points goes first, spread evenly, then a few free points fill the hollow.
struct Skin {
    size_t first = ~size_t(0);  // so many points go in before the free ones
    Buf<double> h, side, out;   // of every point: wanted size, longest side there, outward normal
};
// Brings to the front of the order points that are not next to each other, so many that all others are next to one.
static void spread(const Mesh& m, int32_t n, int32_t nt, const int32_t* tri, const Buf<int32_t>& same, Buf<KeyId>& o, Skin& k) {
    Buf<int32_t> off, to;
    Buf<uint8_t> next;
    Buf<KeyId> rest;
    k.side.fill(n, 0);
    k.out.fill(3 * size_t(n), 0);
    off.fill(size_t(n) + 1, 0);
    for (int32_t t = 0; t < nt; ++t) {
        const int32_t v[3] = {same[tri[3 * size_t(t)]], same[tri[3 * size_t(t) + 1]], same[tri[3 * size_t(t) + 2]]};
        double e[3][3], g[3];
        for (int i = 0; i < 3; ++i) for (int d = 0; d < 3; ++d) e[i][d] = m.pt(v[(i + 1) % 3])[d] - m.pt(v[i])[d];
        cross(e[0], e[1], g);
        for (int i = 0; i < 3; ++i) {
            const double l = dot(e[i], e[i]);
            double &a = k.side[v[i]], &b = k.side[v[(i + 1) % 3]];
            a = std::max(a, l); b = std::max(b, l);
            for (int d = 0; d < 3; ++d) k.out[3 * size_t(v[i]) + d] += g[d];
            ++off[v[i]];
        }
    }
    for (int32_t i = 0; i < n; ++i) k.side[i] = sqrt(k.side[i]);
    for (int32_t i = 0, x = 0; i <= n; ++i) { x += off[i]; off[i] = x; }
    to.resize(off[n]);
    for (int32_t t = 0; t < nt; ++t) for (int i = 0; i < 3; ++i) to[--off[same[tri[3 * size_t(t) + i]]]] = same[tri[3 * size_t(t) + (i + 1) % 3]];
    next.fill(n, 0);
    size_t c = 0;
    for (size_t i = 0; i < o.n; ++i) {
        const int32_t p = o[i].i;
        if (next[p]) { rest.push(o[i]); continue; }
        for (int32_t j = off[p]; j < off[p + 1]; ++j) next[to[j]] = 1;
        o[c++] = o[i];
    }
    if (rest.n) memcpy((void*)(o.p + c), (const void*)rest.p, rest.n * sizeof(KeyId));
    k.first = c;
}

// The tet that a new point p of the Delaunay mesh lies in, looked for from t on; -1 when there is none or the point would
// not be in the mesh for its weight.
template <bool WEIGHTS> static int32_t home(const Mesh& m, Work& w, int32_t p, int32_t t) {
    const double* P = m.pt(p);
    t = locate<WEIGHTS>(m, w, P, t);
    if (!WEIGHTS || (t >= 0 && conflict(m, w, t, p, _mm256_load_pd(P)))) return t;
    if (t >= 0) t = locate(m, w, P, t);
    return t >= 0 && conflict(m, w, t, p, _mm256_load_pd(P)) ? t : -1;
}

// Free points at the centres of the balls that are large for the sides of the surface near them. The given points are the
// first n, then come the far ones.
static void sow(Mesh& m, Work& w, int32_t n, Skin& k) {
    const double wide = 2;
    std::vector<int32_t> act, nxt;
    k.h.resize(size_t(n) + 4); k.side.resize(size_t(n) + 4);
    auto large = [&](int32_t t, double* c) {
        const Tet& T = m.t[t];
        double g = 0, up = 0;
        for (int32_t v : T.v) { if (v >= n && v < n + 4) return false; g += k.side[v]; }
        const double r2 = ball(m, T, c);
        if (!(r2 > g * g * (wide * wide / 16)) || !(r2 < 1e300)) return false;
        for (int d = 0; d < 3; ++d) c[d] += m.pt(T.v[0])[d];
        for (int32_t v : T.v) if (v < n) for (int d = 0; d < 3; ++d) up += (c[d] - m.pt(v)[d]) * k.out[3 * size_t(v) + d];
        return up <= 0;  // the side of the surface where the body is
    };
    double c[3];
    for (size_t t = 0; t < m.t.n; ++t) if (!(m.fl[t] & DEAD) && large(int32_t(t), c)) act.push_back(int32_t(t));
    for (; !act.empty(); act.swap(nxt)) {
        nxt.clear();
        for (int32_t t : act) {
            if ((m.fl[t] & DEAD) || !large(t, c)) continue;
            const double* A = m.pt(m.t[t].v[0]);
            const double r2 = (c[0] - A[0]) * (c[0] - A[0]) + (c[1] - A[1]) * (c[1] - A[1]) + (c[2] - A[2]) * (c[2] - A[2]);
            const int32_t p = m.add_point(c[0], c[1], c[2], 0), u = locate(m, w, m.pt(p), t);
            double h = 0, g = 0, sum = 0;
            if (u >= 0) {
                alignas(32) double s[4];
                _mm256_store_pd(s, _mm256_max_pd(four(m.x.p, m.t[u].v, _mm256_load_pd(m.pt(p))).s, _mm256_setzero_pd()));
                for (int i = 0; i < 4; ++i) { const int32_t v = m.t[u].v[i]; if (v >= n && v < n + 4) { sum = 0; break; } sum += s[i]; h += s[i] * k.h[v]; g += s[i] * k.side[v]; }
            }
            if (!(sum > 0) || r2 * sum * sum < 0.81 * wide * wide * g * g) { --m.vt.n; m.x.n -= 4; continue; }
            m.x[4 * size_t(p) + 3] = weight(h / sum, p);
            if (!conflict(m, w, u, p, _mm256_load_pd(m.pt(p)))) { --m.vt.n; m.x.n -= 4; continue; }
            k.h.push(h / sum); k.side.push(g / sum);
            w.points(m.vt.n);
            dig(m, w, p, u);
            fill(m, w, p);
            for (size_t i = 0; i < w.nw.n; ++i) nxt.push_back(w.nw[i]);
        }
    }
}

// Delaunay mesh of the n points of m in the order o, but for those with a same[i] != i. False when a point would not be
// in the mesh for its weight.
template <bool WEIGHTS> static bool delaunay(Mesh& m, Work& w, int32_t n, const Buf<KeyId>& o, const Buf<int32_t>& same, Skin& k) {
    m.t.n = m.fl.n = m.fre.n = 0;
    m.x.n = 4 * size_t(n);
    m.vt.fill(n, -1);
    far_tet(m, n);
    m.t.reserve(size_t(n) * 8 + 64);
    m.fl.reserve(size_t(n) * 8 + 64);
    w.points(m.vt.n);
    int32_t t = 0, last = n;
    for (size_t i = 0; i < o.n; ++i) {
        const int32_t p = o[i].i;
        if (same[p] != p) continue;
        if (WEIGHTS && i >= k.first) { k.first = o.n; sow(m, w, n, k); t = m.vt[last]; }
        t = home<WEIGHTS>(m, w, p, t);
        if (t < 0) return false;
        dig(m, w, p, t);
        t = fill(m, w, p);
        last = p;
    }
    for (int32_t p = 0; p < int32_t(m.vt.n) && WEIGHTS; ++p) if (m.vt[p] >= 0 && where(m.t[m.vt[p]], p) < 0) { if (p < n) return false; m.vt[p] = -1; }
    return true;
}

// The same without the points that have a zero in used. same[i] becomes the point that i coincides with, itself normally.
// With the nt triangles tri of a large surface, free points of the inside come into the mesh too, after the far ones.
static void delaunay(Mesh& m, Work& w, int32_t n, const uint8_t* used, Buf<int32_t>& same, int32_t nt = 0, const int32_t* tri = nullptr) {
    Buf<KeyId> o;
    Skin s;
    brio_order(m.x.p, n, used, o);
    same.resize(n);
    for (int32_t i = 0; i < n; ++i) same[i] = i;
    size_t cap = 64;
    while (cap < 2 * o.n) cap *= 2;
    w.tab.fill(cap, -1);
    for (size_t i = 0; i < o.n; ++i) {  // points at the same place, by a hash table
        const int32_t p = o[i].i;
        const double* P = m.pt(p);
        uint64_t b[3];
        for (int k = 0; k < 3; ++k) { const double x = P[k] + 0.0; memcpy(b + k, &x, 8); }
        for (size_t g = mix64(b[0] ^ mix64(b[1] ^ mix64(b[2]))) & (cap - 1);; g = (g + 1) & (cap - 1)) {
            const int32_t q = w.tab[g];
            if (q < 0) { w.tab[g] = p; break; }
            if (m.pt(q)[0] == P[0] && m.pt(q)[1] == P[1] && m.pt(q)[2] == P[2]) { same[p] = q; break; }
        }
    }
    if (tri) spread(m, n, nt, tri, same, o, s);
    s.h.resize(n);
    for (int32_t i = 0; i < n; ++i) { double& g = m.x[4 * size_t(i) + 3]; s.h[i] = g; g = weight(g, i); }
    if (!delaunay<true>(m, w, n, o, same, s)) {
        for (int32_t i = 0; i < n; ++i) m.x[4 * size_t(i) + 3] = 0;
        delaunay<false>(m, w, n, o, same, s);
    }
    for (size_t i = 0; i < m.vt.n; ++i) m.x[4 * i + 3] = i >= size_t(n) && i < size_t(n) + 4 ? 0 : s.h[i];
}

// ---------------------------------------------------------------------------------------------------------------------
// Neighbourhoods
// ---------------------------------------------------------------------------------------------------------------------
// All tets around a point.
static void star(Mesh& m, int32_t v, int32_t t0, Buf<int32_t>& s) {
    s.n = 0;
    s.push(t0);
    m.fl[t0] |= CAV;
    for (size_t i = 0; i < s.n; ++i) {
        int32_t t = s[i];
        const Tet& T = m.t[t];
        for (int f = 0; f < 4; ++f) {
            if (T.v[f] == v || T.n[f] < 0) continue;
            int32_t u = T.n[f] >> 2;
            if (!(m.fl[u] & CAV)) { m.fl[u] |= CAV; s.push(u); }
        }
    }
    for (size_t i = 0; i < s.n; ++i) m.fl[s[i]] &= uint8_t(~CAV);
}

// The tets (x, y, p[i], p[i+1]) around the edge x-y, in turning order.
enum { MAXR = 40 };
struct Ring { int n; int32_t x, y, t[MAXR], p[MAXR + 1]; };
// False when the ring meets a face of the given surface, the outside, or more than MAXR tets.
static bool ring(const Mesh& m, int32_t t0, int32_t x, int32_t y, Ring& r) {
    r.x = x; r.y = y; r.n = 0;
    const Tet* T = &m.t[t0];
    int i = where(*T, x), j = where(*T, y);
    r.p[0] = T->v[EV[i][j][0]];
    for (int32_t t = t0;;) {
        int k = EV[i][j][0], l = EV[i][j][1];
        if (r.n == MAXR) return false;
        r.t[r.n++] = t;
        r.p[r.n] = T->v[l];
        int32_t n = T->n[k];
        if (n < 0 || (m.fl[t] >> k & 1)) return false;
        t = n >> 2;
        if (t == t0) return true;
        T = &m.t[t];
        i = where(*T, x); j = where(*T, y);
    }
}

// Put the tets nw in place of the tets old. Both fill the same region; the faces on its surface keep their neighbours
// and their marks. The new tets are left in w.nw.
static void exchange(Mesh& m, Work& w, const int32_t* old, int no, const int32_t (*nw)[4], int nn) {
    size_t cap = 64;
    while (cap < size_t(8 * (no + nn))) cap *= 2;
    w.face.resize(cap);
    for (size_t i = 0; i < cap; ++i) w.face[i].a = -1;
    auto at = [&](int32_t a, int32_t b, int32_t c) -> Slot3& {
        if (a > b) std::swap(a, b);
        if (b > c) std::swap(b, c);
        if (a > b) std::swap(a, b);
        size_t h = (uint32_t(a) * 0x9e3779b1u ^ uint32_t(b) * 0x85ebca77u ^ uint32_t(c) * 0xc2b2ae3du) >> 7 & (cap - 1);
        for (;; h = (h + 1) & (cap - 1)) {
            Slot3& s = w.face[h];
            if (s.a == -1) { s.b = b; s.c = c; s.n = a; return s; }  // n carries a until the caller claims the slot
            if (s.a == a && s.b == b && s.c == c) return s;
        }
    };
    int open = 0;
    for (int i = 0; i < no; ++i) m.fl[old[i]] |= CAV;
    w.st2.n = 0;
    for (int i = 0; i < no; ++i) {
        const Tet& T = m.t[old[i]];
        for (int f = 0; f < 4; ++f) {
            int32_t n = T.n[f];
            if (n >= 0 && (m.fl[n >> 2] & CAV)) continue;
            Slot3& s = at(T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]]);
            s.a = s.n;
            s.n = int32_t(w.st2.n);  // outside faces: index into st2, which holds the neighbour and the mark
            w.st2.push(n);
            w.st2.push(m.fl[old[i]] >> f & 1);
            ++open;
        }
    }
    int next = int(w.st2.n);
    w.nw.resize(nn);
    for (int i = 0; i < nn; ++i) w.nw[i] = i < no ? old[i] : m.slot();
    for (int i = nn; i < no; ++i) m.kill(old[i]);
    for (int i = 0; i < nn; ++i) {
        int32_t t = w.nw[i];
        Tet& T = m.t[t];
        m.fl[t] = 0;
        for (int k = 0; k < 4; ++k) { T.v[k] = nw[i][k]; m.vt[nw[i][k]] = t; }
        for (int f = 0; f < 4; ++f) {
            Slot3& s = at(T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]]);
            if (s.a == -1) { s.a = s.n; s.n = next + 4 * t + f; ++open; continue; }
            int32_t n;
            if (s.n < next) { n = w.st2[s.n]; if (w.st2[s.n + 1]) m.fl[t] |= uint8_t(1 << f); } else n = s.n - next;
            T.n[f] = n;
            if (n >= 0) m.t[n >> 2].n[n & 3] = 4 * t + f;
            s.a = -2;
            --open;
        }
    }
    if (open) throw fail(F_INTERNAL, m.pt(nw[0][0]), "an exchange of tets left a gap");
}
