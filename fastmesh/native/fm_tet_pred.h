// fastmesh/native/fm_tet_pred.h - exact signs for the volume mesher (a part of fm_tet.cpp).
//
// Own code, written from these papers:
//  - Filters and expansion arithmetic: J. R. Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust
//    Geometric Predicates", Discrete and Computational Geometry 18 (1997).
//  - Ties of the in-sphere test: O. Devillers and M. Teillaud, "Perturbations for Delaunay and weighted Delaunay 3D
//    triangulations", Computational Geometry 44 (2011).
//  - Points held as exact formulas (helper points on an edge or a face of the given surface): M. Attene, "Indirect
//    Predicates for Geometric Constructions", Computer-Aided Design 126 (2020).
//
// Signs: orient(a,b,c,d) = det(b-a, c-a, d-a) is positive for a valid tet (a,b,c,d); insphere(a,b,c,d,p) is positive
// when p lies inside the circumsphere of a valid tet. The code must be built without -ffast-math and with
// -ffp-contract=off; fma is used by name where it is wanted.

static const double EPS53 = 1.1102230246251565e-16;  // 2^-53

static inline void two_sum(double a, double b, double& x, double& y) {
    x = a + b;
    double bv = x - a, av = x - bv;
    y = (a - av) + (b - bv);
}
static inline void fast_two_sum(double a, double b, double& x, double& y) { x = a + b; y = b - (x - a); }
static inline void two_prod(double a, double b, double& x, double& y) { x = a * b; y = __builtin_fma(a, b, -x); }

// An expansion: n components in increasing order of magnitude whose exact sum is the value.
struct Ex { const double* e; int n; };

// Scratch memory of the exact arithmetic (one per thread); every predicate starts at the bottom of it again.
struct Arena {
    double* b = nullptr;
    size_t cap = 0, top = 0;
    ~Arena() { free(b); }
    void reset() {
        if (!b) { cap = size_t(1) << 20; b = (double*)malloc(cap * sizeof(double)); if (!b) throw std::bad_alloc(); }
        top = 0;
    }
    double* get(size_t n) { double* p = b + top; top += n; if (top > cap) throw std::bad_alloc(); return p; }
};

// Sum of two expansions (Shewchuk's fast_expansion_sum with zero elimination).
static Ex ex_add(Arena& ar, Ex a, Ex b, double sb = 1.0) {
    double* h = ar.get(a.n + b.n);
    int i = 0, j = 0, n = 0;
    double Q, q, en = a.e[0], fn = sb * b.e[0];
    auto small_a = [&]() { return (fn > en) == (fn > -en); };
    auto next_a = [&]() { if (++i < a.n) en = a.e[i]; };
    auto next_b = [&]() { if (++j < b.n) fn = sb * b.e[j]; };
    if (small_a()) { Q = en; next_a(); } else { Q = fn; next_b(); }
    if (i < a.n && j < b.n) {
        double x;
        if (small_a()) { fast_two_sum(en, Q, x, q); next_a(); } else { fast_two_sum(fn, Q, x, q); next_b(); }
        Q = x;
        if (q != 0.0) h[n++] = q;
        while (i < a.n && j < b.n) {
            if (small_a()) { two_sum(Q, en, x, q); next_a(); } else { two_sum(Q, fn, x, q); next_b(); }
            Q = x;
            if (q != 0.0) h[n++] = q;
        }
    }
    while (i < a.n) { double x; two_sum(Q, en, x, q); next_a(); Q = x; if (q != 0.0) h[n++] = q; }
    while (j < b.n) { double x; two_sum(Q, fn, x, q); next_b(); Q = x; if (q != 0.0) h[n++] = q; }
    if (Q != 0.0 || n == 0) h[n++] = Q;
    return {h, n};
}

// Expansion times a double (scale_expansion with zero elimination).
static Ex ex_scale(Arena& ar, Ex a, double b) {
    double* h = ar.get(2 * a.n);
    int n = 0;
    double Q, q;
    two_prod(a.e[0], b, Q, q);
    if (q != 0.0) h[n++] = q;
    for (int i = 1; i < a.n; ++i) {
        double p1, p0, s, x;
        two_prod(a.e[i], b, p1, p0);
        two_sum(Q, p0, s, q);
        if (q != 0.0) h[n++] = q;
        fast_two_sum(p1, s, x, q);
        Q = x;
        if (q != 0.0) h[n++] = q;
    }
    if (Q != 0.0 || n == 0) h[n++] = Q;
    return {h, n};
}

// The same value in as few components as possible (Shewchuk's compress).
static Ex ex_compress(Arena& ar, Ex a) {
    if (a.n < 3) return a;
    double* g = ar.get(a.n);
    int bot = a.n - 1, top = 0;
    double Q = a.e[bot], q, x;
    for (int i = a.n - 2; i >= 0; --i) {
        fast_two_sum(Q, a.e[i], x, q);
        if (q != 0.0) { g[bot--] = x; Q = q; } else Q = x;
    }
    for (int i = bot + 1; i < a.n; ++i) {
        fast_two_sum(g[i], Q, x, q);
        if (q != 0.0) g[top++] = q;
        Q = x;
    }
    g[top++] = Q;
    return {g, top};
}

static Ex ex_mul(Arena& ar, Ex a, Ex b) {
    if (a.n < b.n) std::swap(a, b);
    Ex s = ex_scale(ar, a, b.e[0]);
    for (int i = 1; i < b.n; ++i) s = ex_add(ar, s, ex_scale(ar, a, b.e[i]));
    return ex_compress(ar, s);
}
static inline Ex ex_sub(Arena& ar, Ex a, Ex b) { return ex_add(ar, a, b, -1.0); }
static inline double ex_sign(Ex a) { return a.e[a.n - 1]; }

// A point for the exact stage: three expansions.
struct Pex { Ex c[3]; };
static inline Pex pex(const double* p) { return {{{p, 1}, {p + 1, 1}, {p + 2, 1}}}; }

static Ex orient_ex(Arena& ar, const Pex& a, const Pex& b, const Pex& c, const Pex& d) {
    Ex m[3][3];
    const Pex* q[3] = {&b, &c, &d};
    for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) m[i][k] = ex_sub(ar, q[i]->c[k], a.c[k]);
    Ex s{nullptr, 0};
    for (int k = 0; k < 3; ++k) {
        int u = (k + 1) % 3, w = (k + 2) % 3;
        Ex mi = ex_compress(ar, ex_sub(ar, ex_mul(ar, m[1][u], m[2][w]), ex_mul(ar, m[1][w], m[2][u])));
        Ex t = ex_mul(ar, m[0][k], mi);
        s = k ? ex_add(ar, s, t) : t;
    }
    return ex_compress(ar, s);
}

// det(b-a, c-a, d-a): filter, then exact.
static double orient(Arena& ar, const double* a, const double* b, const double* c, const double* d) {
    double bx = b[0] - a[0], by = b[1] - a[1], bz = b[2] - a[2];
    double cx = c[0] - a[0], cy = c[1] - a[1], cz = c[2] - a[2];
    double dx = d[0] - a[0], dy = d[1] - a[1], dz = d[2] - a[2];
    double p1 = cy * dz, p2 = cz * dy, p3 = cz * dx, p4 = cx * dz, p5 = cx * dy, p6 = cy * dx;
    double det = bx * (p1 - p2) + by * (p3 - p4) + bz * (p5 - p6);
    double per = fabs(bx) * (fabs(p1) + fabs(p2)) + fabs(by) * (fabs(p3) + fabs(p4)) + fabs(bz) * (fabs(p5) + fabs(p6));
    double bound = 9.0 * EPS53 * per;  // Shewchuk's bound is (7 + 56 eps) eps
    if (det > bound || -det > bound) return det;
    ar.reset();
    return ex_sign(orient_ex(ar, pex(a), pex(b), pex(c), pex(d)));
}

// The fourth number of every point is its weight here.
static double insphere_exact(Arena& ar, const double* const q[4], const double* p) {
    ar.reset();
    Ex d[4][4], l[4];
    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 4; ++k) {
            double* h = ar.get(2);
            double x, y;
            two_sum(q[i][k], -p[k], x, y);
            if (y != 0.0) { h[0] = y; h[1] = x; d[i][k] = {h, 2}; } else { h[0] = x; d[i][k] = {h, 1}; }
        }
        l[i] = ex_compress(ar, ex_add(ar, ex_add(ar, ex_mul(ar, d[i][0], d[i][0]), ex_mul(ar, d[i][1], d[i][1])), ex_add(ar, ex_mul(ar, d[i][2], d[i][2]), d[i][3])));
    }
    auto m2 = [&](int i, int j) { return ex_compress(ar, ex_sub(ar, ex_mul(ar, d[i][0], d[j][1]), ex_mul(ar, d[j][0], d[i][1]))); };
    Ex ab = m2(0, 1), bc = m2(1, 2), cd = m2(2, 3), da = m2(3, 0), ac = m2(0, 2), bd = m2(1, 3);
    auto m3 = [&](Ex z0, Ex m0, Ex z1, Ex m1, double s1, Ex z2, Ex mm2) {
        return ex_compress(ar, ex_add(ar, ex_add(ar, ex_mul(ar, z0, m0), ex_mul(ar, z1, m1), s1), ex_mul(ar, z2, mm2)));
    };
    Ex abc = m3(d[0][2], bc, d[1][2], ac, -1.0, d[2][2], ab);
    Ex bcd = m3(d[1][2], cd, d[2][2], bd, -1.0, d[3][2], bc);
    Ex cda = m3(d[2][2], da, d[3][2], ac, 1.0, d[0][2], cd);
    Ex dab = m3(d[3][2], ab, d[0][2], bd, 1.0, d[1][2], da);
    Ex s = ex_add(ar, ex_add(ar, ex_mul(ar, l[0], bcd), ex_mul(ar, l[3], abc), -1.0), ex_add(ar, ex_mul(ar, l[2], dab), ex_mul(ar, l[1], cda), -1.0));
    return ex_sign(s);
}

// In-sphere test of p against the valid tet q[0..3]: filter, then exact. 0 when the five points lie on one sphere.
// The fourth number of a point is a weight that is added to its squared distance. The bound takes the size of each
// lift's parts (squares plus |weight|), not the lift itself: a negative weight that cancels the squares leaves the
// rounding error of the squares, and a negative lift must never shrink the bound.
static double insphere(Arena& ar, const double* const q[4], const double* p) {
    double d[4][3], l[4], lp[4];
    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 3; ++k) d[i][k] = q[i][k] - p[k];
        const double sq = d[i][0] * d[i][0] + d[i][1] * d[i][1] + d[i][2] * d[i][2], w = q[i][3] - p[3];
        l[i] = sq + w;
        lp[i] = sq + fabs(w);
    }
    double det = 0, per = 0;
    static const int R[4][3] = {{1, 2, 3}, {2, 0, 3}, {0, 1, 3}, {1, 0, 2}};  // lift of i times the volume with p in its place
    for (int i = 0; i < 4; ++i) {
        const double *a = d[R[i][0]], *b = d[R[i][1]], *c = d[R[i][2]];
        double p1 = b[1] * c[2], p2 = b[2] * c[1], p3 = b[2] * c[0], p4 = b[0] * c[2], p5 = b[0] * c[1], p6 = b[1] * c[0];
        det += l[i] * (a[0] * (p1 - p2) + a[1] * (p3 - p4) + a[2] * (p5 - p6));
        per += lp[i] * (fabs(a[0]) * (fabs(p1) + fabs(p2)) + fabs(a[1]) * (fabs(p3) + fabs(p4)) + fabs(a[2]) * (fabs(p5) + fabs(p6)));
    }
    double bound = 24.0 * EPS53 * per;  // Shewchuk's bound is (16 + 224 eps) eps without weights
    if (det > bound || -det > bound) return det;
    return insphere_exact(ar, q, p);
}

// The same with ties broken by lifting every point by an infinitesimal amount, the higher index by far more than the
// lower one. The Delaunay triangulation under this rule is unique and has no flat tets.
static double insphere_sos(Arena& ar, const double* X, const int32_t v[4], int32_t p) {
    const double* q[4] = {X + 4 * size_t(v[0]), X + 4 * size_t(v[1]), X + 4 * size_t(v[2]), X + 4 * size_t(v[3])};
    const double* P = X + 4 * size_t(p);
    double s = insphere(ar, q, P);
    if (s != 0.0) return s;
    int o[5] = {0, 1, 2, 3, 4};
    auto id = [&](int k) { return k < 4 ? v[k] : p; };
    std::sort(o, o + 5, [&](int a, int b) { return id(a) > id(b); });
    for (int k = 0; k < 5; ++k) {
        if (o[k] == 4) return -1.0;  // p itself is lifted most: it leaves the sphere
        const double* r[4] = {q[0], q[1], q[2], q[3]};
        r[o[k]] = P;
        s = orient(ar, r[0], r[1], r[2], r[3]);
        if (s != 0.0) return s;
    }
    return -1.0;
}

// Four signed volumes and the in-sphere value of one tet against p in one go. s[i] is the volume (times 6) of the tet
// with its vertex i replaced by p: positive when p is on the inner side of the face opposite i. insphere = sum(l * s).
// Error bounds from the largest coordinate differences: |err s| <= bo, |err insphere| <= bi (a rounding count of the
// formulas below gives 46 eps and 376 eps; the factors here are larger). With W, l has the weights in it, and bi counts
// the largest |weight difference| as part of the size of l.
struct Four { __m256d s, l; double bo, bi; };
template <bool W = false> static inline Four four(const double* X, const int32_t* v, __m256d p) {
    const __m256d sg = _mm256_set1_pd(-0.0);
    __m256d a = _mm256_sub_pd(_mm256_load_pd(X + 4 * size_t(v[0])), p), b = _mm256_sub_pd(_mm256_load_pd(X + 4 * size_t(v[1])), p);
    __m256d c = _mm256_sub_pd(_mm256_load_pd(X + 4 * size_t(v[2])), p), d = _mm256_sub_pd(_mm256_load_pd(X + 4 * size_t(v[3])), p);
    __m256d m = _mm256_max_pd(_mm256_max_pd(_mm256_andnot_pd(sg, a), _mm256_andnot_pd(sg, b)), _mm256_max_pd(_mm256_andnot_pd(sg, c), _mm256_andnot_pd(sg, d)));
    __m256d t0 = _mm256_unpacklo_pd(a, b), t1 = _mm256_unpackhi_pd(a, b), t2 = _mm256_unpacklo_pd(c, d), t3 = _mm256_unpackhi_pd(c, d);
    __m256d x = _mm256_permute2f128_pd(t0, t2, 0x20), z = _mm256_permute2f128_pd(t0, t2, 0x31), y = _mm256_permute2f128_pd(t1, t3, 0x20);
    const int r1 = _MM_SHUFFLE(0, 3, 2, 1), r2 = _MM_SHUFFLE(1, 0, 3, 2);
    __m256d m1 = _mm256_fmsub_pd(x, _mm256_permute4x64_pd(y, r1), _mm256_mul_pd(_mm256_permute4x64_pd(x, r1), y));  // ab bc cd da
    __m256d m2 = _mm256_fmsub_pd(x, _mm256_permute4x64_pd(y, r2), _mm256_mul_pd(_mm256_permute4x64_pd(x, r2), y));  // ac bd ca db
    __m256d t = _mm256_fmadd_pd(_mm256_permute4x64_pd(z, r2), m1, _mm256_fmsub_pd(z, _mm256_permute4x64_pd(m1, r1), _mm256_mul_pd(_mm256_permute4x64_pd(z, r1), m2)));
    Four r;
    r.s = _mm256_xor_pd(_mm256_permute4x64_pd(t, r1), _mm256_set_pd(-0.0, 0.0, -0.0, 0.0));
    r.l = _mm256_mul_pd(z, z);
    if (W) r.l = _mm256_add_pd(r.l, _mm256_permute2f128_pd(t1, t3, 0x31));
    r.l = _mm256_fmadd_pd(x, x, _mm256_fmadd_pd(y, y, r.l));
    __m128d lo = _mm256_castpd256_pd128(m), hi = _mm256_extractf128_pd(m, 1);
    double mx = _mm_cvtsd_f64(lo), my = _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo)), mz = _mm_cvtsd_f64(hi);
    double mw = W ? _mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi)) : 0.0;
    double vol = mx * my * mz;
    r.bo = 6e-15 * vol;
    r.bi = 5e-14 * vol * (mx * mx + my * my + mz * mz + mw);
    return r;
}
static inline double hsum(__m256d a) {
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1));
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}
