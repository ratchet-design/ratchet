// fastmesh/native/fm_tet_opt.h - better tets by swaps, moved points, new points and merged points (a part of fm_tet.cpp).
//
// Own code, written from these papers:
//  - Edge removal by dynamic programming over the ring, after G. T. Klincsek, "Minimal triangulations of polygonal
//    domains", Annals of Discrete Mathematics 9 (1980), and J. R. Shewchuk, "Two discrete optimization algorithms for
//    the topological improvement of tetrahedral meshes" (2002).
//  - Which operations to use and in which order: L. A. Freitag and C. Ollivier-Gooch, "Tetrahedral mesh improvement
//    using swapping and smoothing", IJNME 40 (1997); B. M. Klingner and J. R. Shewchuk, "Aggressive tetrahedral mesh
//    improvement", 16th International Meshing Roundtable (2007).
//  - The mean ratio as a smooth measure that Newton's method can improve: P. M. Knupp, "Algebraic mesh quality metrics",
//    SIAM J. Sci. Comput. 23 (2001).
//
// The quality of a tet is q = 6 sqrt(2) V / (mean squared edge length)^1.5: 1 for the regular tet, 0 for a flat one.
// All code here works with Q = q |q|, which needs no square root: Q = 432 d |d| / S^3 with d = 6 V and S = the sum of the
// six squared edge lengths.

struct Optimize {
    Mesh& m;
    Work& w;
    int32_t first;        // points from here on may move and leave,
    const Buf<uint8_t>* fix = nullptr;  // but not those that are marked here
    double goal = 0.5;    // tets below this quality are worked on by swaps
    double hard = 0.35;   // tets below this one also by new points and merged points
    double worth = 10;    // a new point that adds to what bad tets lack has to raise the worst Q by this factor
    bool sum = false;     // swaps and merges make what bad tets lack smaller in total, instead of the worst tet better,
    double worst = 0;     // but no tet comes in that is not better than this one
    double mark = 0;      // of tets with a Q below this one,
    int left = 0;         // new points may add so many more,
    int cost = 0;         // and the last one tried adds so many
    int64_t room = 0;     // so many more points than there were
    double slack = 3;     // a bent tet counts as if its volume were this many times its smallest coefficient, if that is less
    double low = 0;       // straight tets with a Q below this one do not come in while bent tets are repaired
    double cap = 1;       // while this is below 1, no tet comes in with an angle over it between two faces: minus its cosine
    Bend* bend = nullptr;
    Buf<double> Q;
    Buf<int32_t> when;    // the round of repairs that last changed something at a point
    int32_t now_ = 0;
    std::vector<int32_t> act, nxt;
    int64_t n_in = 0, n_out = 0;

    Optimize(Mesh& m_, Work& w_, int32_t first_) : m(m_), w(w_), first(first_) {}

    static constexpr double WIDE = 0.9063077870366499, WIDE_Q = 0.09;  // 155 degrees, and the Q that such a tet does not exceed
    static constexpr double WIDER = 0.9396926207859084;                // 160 degrees
    double wide = WIDE;  // what repair() lets in, if the tet it repairs is not wider
    static constexpr double FLAT = 1e-10;  // Q of a flat tet: which way round it is would be a matter of rounding
    static double qual(const double* a, const double* b, const double* c, const double* d) {
        const __m256d A = _mm256_load_pd(a), u = _mm256_sub_pd(_mm256_load_pd(b), A), v = _mm256_sub_pd(_mm256_load_pd(c), A), z = _mm256_sub_pd(_mm256_load_pd(d), A);
        const __m256d x = _mm256_fmsub_pd(u, _mm256_permute4x64_pd(v, 0xC9), _mm256_mul_pd(_mm256_permute4x64_pd(u, 0xC9), v));  // u x v, turned by one
        const __m256d s = _mm256_add_pd(u, _mm256_add_pd(v, z));
        __m256d e = _mm256_fmadd_pd(u, u, _mm256_fmadd_pd(v, v, _mm256_mul_pd(z, z)));
        e = _mm256_fnmadd_pd(s, s, _mm256_mul_pd(_mm256_set1_pd(4.0), e));
        const __m256d f = _mm256_mul_pd(x, _mm256_permute4x64_pd(z, 0xD2));
        const double D = lane3(f), S = lane3(e);
        return 432.0 * D * fabs(D) / (S * S * S);
    }
    static double lane3(__m256d x) { const __m128d l = _mm256_castpd256_pd128(x); return _mm_cvtsd_f64(_mm_add_sd(_mm_add_sd(l, _mm_unpackhi_pd(l, l)), _mm256_extractf128_pd(x, 1))); }
    double qual(int32_t a, int32_t b, int32_t c, int32_t d) const {
        const double q = qual(m.pt(a), m.pt(b), m.pt(c), m.pt(d));
        if (q < FLAT) return -1;
        if (cap < 1 && q < WIDE_Q && widest(m.pt(a), m.pt(b), m.pt(c), m.pt(d)) > cap) return -1;
        if (!bend) return q;
        if (q < low) return -1;
        if (bend->on[a] + bend->on[b] + bend->on[c] + bend->on[d] < 2) return q;
        const int32_t v[4] = {a, b, c, d};
        const double* P[4] = {m.pt(a), m.pt(b), m.pt(c), m.pt(d)};
        return bent(v, P, q);
    }
    double qual(int32_t t) const { const int32_t* v = m.t[t].v; return qual(v[0], v[1], v[2], v[3]); }
    // Q of a tet whose straight form has the value q > 0: below 0, but over -1, when it may turn over. Corner numbers
    // below 0 are free points.
    double bent(const int32_t* v, const double* const* P, double q) const {
        const double* D[4][4];
        if (!bend->edges(v, D)) return q;
        const double r = slack * Bend::least(P, D) / six(P[0], P[1], P[2], P[3]);
        return r < 1 ? std::max(q * r * fabs(r), -0.99) : q;
    }
    static double six(const double* a, const double* b, const double* c, const double* d) {
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]}, z[3] = {d[0] - a[0], d[1] - a[1], d[2] - a[2]};
        return (u[1] * v[2] - u[2] * v[1]) * z[0] + (u[2] * v[0] - u[0] * v[2]) * z[1] + (u[0] * v[1] - u[1] * v[0]) * z[2];
    }

    // The largest angle between two faces of a tet, as minus its cosine. With the angle w it has at most the quality
    // 5.657 sin w / (4 + 4 sin^2(w / 2)).
    static double widest(const double* a, const double* b, const double* c, const double* d) {
        const double* P[4] = {a, b, c, d};
        double N[4][3], h = -1;
        for (int i = 0; i < 4; ++i) {
            const double *o = P[FV[i][0]], *p = P[FV[i][1]], *r = P[FV[i][2]], u[3] = {p[0] - o[0], p[1] - o[1], p[2] - o[2]}, v[3] = {r[0] - o[0], r[1] - o[1], r[2] - o[2]};
            for (int k = 0; k < 3; ++k) N[i][k] = u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3];
            const double s = 1 / sqrt(N[i][0] * N[i][0] + N[i][1] * N[i][1] + N[i][2] * N[i][2]);
            for (int k = 0; k < 3; ++k) N[i][k] *= s;
            for (int j = 0; j < i; ++j) h = std::max(h, N[i][0] * N[j][0] + N[i][1] * N[j][1] + N[i][2] * N[j][2]);
        }
        return h;
    }
    double widest(int32_t t) const { const int32_t* v = m.t[t].v; return widest(m.pt(v[0]), m.pt(v[1]), m.pt(v[2]), m.pt(v[3])); }

    double lack(double q) const { return q >= hard * hard ? 0 : hard - (q > 0 ? sqrt(q) : 0); }
    // What new tets must beat to take the place of tets with the worst value old. Tets that are flat or turned over never do.
    static double over(double old) { return std::max(old + 1e-4 * fabs(old) + 1e-9, -0.995); }

    // The same while the total counts.
    double under(double old) const { return std::max(std::max(0.5 * old, worst), 1e-6); }

    void touch(int32_t t) { for (int32_t v : m.t[t].v) when[v] = now_; }
    // The qualities of the tets in w.nw. Those below the goal are looked at again.
    void enter() {
        if (Q.n < m.t.n) Q.resize(m.t.n);
        while (when.n < m.vt.n) { when.push(0); if (bend) bend->on.push(0); }
        for (size_t i = 0; i < w.nw.n; ++i) { const int32_t t = w.nw[i]; Q[t] = qual(t); if (Q[t] < goal * goal) nxt.push_back(t); touch(t); }
    }

    // ------------------------------------------------------------------------------------------------------------------
    // Swaps
    // ------------------------------------------------------------------------------------------------------------------
    enum { RMAX = 9 };
    struct Plan { double q; int n; int8_t k[RMAX][RMAX]; };
    // The best way to fill the ring r without the edge in its middle: every new tet must be better than least.
    void plan(const Ring& r, double least, Plan& P) const {
        const int n = r.n;
        double D[RMAX][RMAX];
        P.n = n;
        for (int i = 0; i + 1 < n; ++i) D[i][i + 1] = 1e300;
        for (int s = 2; s < n; ++s) for (int i = 0; i + s < n; ++i) {
            const int j = i + s;
            double best = least;
            int kb = -1;
            for (int k = i + 1; k < j; ++k) {
                double q = std::min(D[i][k], D[k][j]);
                if (q <= best) continue;
                const int32_t a = r.p[i], b = r.p[k], c = r.p[j];
                q = std::min(q, qual(a, b, c, r.y));
                if (q <= best) continue;
                q = std::min(q, qual(a, c, b, r.x));
                if (q <= best) continue;
                best = q; kb = k;
            }
            D[i][j] = kb < 0 ? -1e300 : best;
            P.k[i][j] = int8_t(kb);
        }
        P.q = D[0][n - 1];
    }
    // The same for the smallest total lack; P.q is that total, 1e300 when there is no such way.
    void plan_sum(const Ring& r, double least, Plan& P) const {
        const int n = r.n;
        double D[RMAX][RMAX];
        P.n = n;
        for (int i = 0; i + 1 < n; ++i) D[i][i + 1] = 0;
        for (int s = 2; s < n; ++s) for (int i = 0; i + s < n; ++i) {
            const int j = i + s;
            double best = 1e300;
            int kb = -1;
            for (int k = i + 1; k < j; ++k) {
                double c = D[i][k] + D[k][j];
                if (c >= best) continue;
                const double q = qual(r.p[i], r.p[k], r.p[j], r.y);
                if (q <= least || (c += lack(q)) >= best) continue;
                const double u = qual(r.p[i], r.p[j], r.p[k], r.x);
                if (u <= least || (c += lack(u)) >= best) continue;
                best = c; kb = k;
            }
            D[i][j] = best;
            P.k[i][j] = int8_t(kb);
        }
        P.q = D[0][n - 1];
    }
    int unroll(const Ring& r, const Plan& P, int32_t (*nw)[4]) const {
        int st[2 * RMAX][2], ns = 0, nn = 0;
        st[ns][0] = 0; st[ns++][1] = r.n - 1;
        while (ns) {
            const int i = st[--ns][0], j = st[ns][1];
            if (j < i + 2) continue;
            const int k = P.k[i][j];
            const int32_t a = r.p[i], b = r.p[k], c = r.p[j], A[4] = {a, b, c, r.y}, B[4] = {a, c, b, r.x};
            memcpy(nw[nn++], A, sizeof A); memcpy(nw[nn++], B, sizeof B);
            st[ns][0] = i; st[ns++][1] = k; st[ns][0] = k; st[ns++][1] = j;
        }
        return nn;
    }
    // The best swap that takes the tet t away.
    bool swap(int32_t t) {
        const Tet T = m.t[t];
        Ring r, rb;
        Plan P, Pb;
        double gain = 0;
        int face = -1;
        for (int i = 0; i < 3; ++i) for (int j = i + 1; j < 4; ++j) {
            const int e0 = EV[i][j][0], e1 = EV[i][j][1];
            if (m.fl[t] & (1 << e0 | 1 << e1)) continue;  // an edge of the surface
            if (!ring(m, t, T.v[i], T.v[j], r) || r.n > RMAX || r.n < 3) continue;
            double old = 1e300, had = 0;
            for (int k = 0; k < r.n; ++k) { old = std::min(old, Q[r.t[k]]); had += lack(Q[r.t[k]]); }
            if (sum) {
                plan_sum(r, under(old), P);
                if (had - P.q > std::max(gain, 0.02 * hard)) { gain = had - P.q; rb = r; Pb = P; face = 4; }
                continue;
            }
            plan(r, over(old) + gain, P);
            if (P.q > -1) { gain = P.q - old; rb = r; Pb = P; face = 4; }
        }
        for (int f = 0; f < 4 && face != 4; ++f) {
            if (m.fl[t] >> f & 1) continue;
            const int32_t u = T.n[f] >> 2, a = T.v[f], b = m.t[u].v[T.n[f] & 3];
            const double old = std::min(Q[t], Q[u]), least = sum ? under(old) : over(old) + gain;
            double q = 1e300, had = lack(Q[t]) + lack(Q[u]);
            for (int k = 0; k < 3 && q > least; ++k) { const double x = qual(b, a, T.v[FV[f][k]], T.v[FV[f][(k + 1) % 3]]); q = std::min(q, x); had -= lack(x); }
            if (sum) { if (q > least && had > std::max(gain, 0.02 * hard)) { gain = had; face = f; } continue; }
            if (q > least) { gain = q - old; face = f; }
        }
        if (face < 0) return false;
        int32_t nw[2 * RMAX][4];
        if (face == 4) {
            const int nn = unroll(rb, Pb, nw);
            exchange(m, w, rb.t, rb.n, nw, nn);
        } else {
            const int32_t u = T.n[face] >> 2, a = T.v[face], b = m.t[u].v[T.n[face] & 3], old[2] = {t, u};
            for (int k = 0; k < 3; ++k) { const int32_t A[4] = {b, a, T.v[FV[face][k]], T.v[FV[face][(k + 1) % 3]]}; memcpy(nw[k], A, sizeof A); }
            exchange(m, w, old, 2, nw, 3);
        }
        enter();
        return true;
    }

    // ------------------------------------------------------------------------------------------------------------------
    // Moved points
    // ------------------------------------------------------------------------------------------------------------------
    // The tets from one point x to a set of triangles, as functions of x: d = N x - D, S = 3 |x - g|^2 + K.
    enum { FAN = 160 };
    struct Fan {
        int n, n4;
        int32_t v[FAN][3];
        double o[3];  // all coordinates are relative to this
        alignas(32) double N[3][FAN], D[FAN], g[3][FAN], K[FAN], q[FAN];
        void open(const double* p) { n = 0; for (int k = 0; k < 3; ++k) o[k] = p[k]; }
        void add(const Mesh& m, int32_t ia, int32_t ib, int32_t ic) {
            const double *a = m.pt(ia), *b = m.pt(ib), *c = m.pt(ic);
            double u[3], w[3], A[3], L = 0;
            v[n][0] = ia; v[n][1] = ib; v[n][2] = ic;
            for (int k = 0; k < 3; ++k) { A[k] = a[k] - o[k]; u[k] = b[k] - a[k]; w[k] = c[k] - a[k]; L += u[k] * u[k] + w[k] * w[k] + (u[k] - w[k]) * (u[k] - w[k]); g[k][n] = A[k] + (u[k] + w[k]) / 3; }
            N[0][n] = u[1] * w[2] - u[2] * w[1]; N[1][n] = u[2] * w[0] - u[0] * w[2]; N[2][n] = u[0] * w[1] - u[1] * w[0];
            D[n] = N[0][n] * A[0] + N[1][n] * A[1] + N[2][n] * A[2];
            K[n++] = 4 * L / 3;
        }
        void drop(int i) { --n; for (int k = 0; k < 3; ++k) { N[k][i] = N[k][n]; g[k][i] = g[k][n]; v[i][k] = v[n][k]; } D[i] = D[n]; K[i] = K[n]; q[i] = q[n]; }
        double one(int i, const double* x) const {
            double d = -D[i], r = 0;
            for (int k = 0; k < 3; ++k) { d += N[k][i] * x[k]; r += (x[k] - g[k][i]) * (x[k] - g[k][i]); }
            const double S = 3 * r + K[i];
            return 432.0 * d * fabs(d) / (S * S * S);
        }
        void close() { n4 = (n + 3) & ~3; for (int i = n; i < n4; ++i) { for (int k = 0; k < 3; ++k) { N[k][i] = N[k][0]; g[k][i] = g[k][0]; } D[i] = D[0]; K[i] = K[0]; } }
        // Smallest Q of the tets for the point at x; the sum F of (1/Q)^k with k = 2^e; its slope and curvature when H is given.
        double at(const double* x, int e, double& F, double* G, double* H) {
            const __m256d X = _mm256_set1_pd(x[0]), Y = _mm256_set1_pd(x[1]), Z = _mm256_set1_pd(x[2]), c432 = _mm256_set1_pd(432.0), top = _mm256_set1_pd(1e-15), kk = _mm256_set1_pd(double(1 << e));
            __m256d mn = _mm256_set1_pd(1e300), sF = _mm256_setzero_pd(), G0 = sF, G1 = sF, G2 = sF, H0 = sF, H1 = sF, H2 = sF, H3 = sF, H4 = sF, H5 = sF;
            for (int i = 0; i < n4; i += 4) {
                const __m256d n0 = _mm256_load_pd(N[0] + i), n1 = _mm256_load_pd(N[1] + i), n2 = _mm256_load_pd(N[2] + i);
                const __m256d d = _mm256_fmadd_pd(n0, X, _mm256_fmadd_pd(n1, Y, _mm256_fmsub_pd(n2, Z, _mm256_load_pd(D + i))));
                const __m256d a = _mm256_sub_pd(X, _mm256_load_pd(g[0] + i)), b = _mm256_sub_pd(Y, _mm256_load_pd(g[1] + i)), c = _mm256_sub_pd(Z, _mm256_load_pd(g[2] + i));
                const __m256d S = _mm256_fmadd_pd(_mm256_set1_pd(3.0), _mm256_fmadd_pd(a, a, _mm256_fmadd_pd(b, b, _mm256_mul_pd(c, c))), _mm256_load_pd(K + i));
                const __m256d ab = _mm256_andnot_pd(_mm256_set1_pd(-0.0), d);
                const __m256d Qi = _mm256_div_pd(_mm256_mul_pd(c432, _mm256_mul_pd(d, ab)), _mm256_mul_pd(S, _mm256_mul_pd(S, S)));
                _mm256_store_pd(q + i, Qi);
                mn = _mm256_min_pd(mn, Qi);
                __m256d W = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_max_pd(Qi, top));
                for (int j = 0; j < e; ++j) W = _mm256_mul_pd(W, W);
                if (i + 4 > n) W = _mm256_and_pd(W, _mm256_castsi256_pd(_mm256_cmpgt_epi64(_mm256_set1_epi64x(n - i), _mm256_setr_epi64x(0, 1, 2, 3))));
                sF = _mm256_add_pd(sF, W);
                if (!H) continue;
                const __m256d id = _mm256_div_pd(_mm256_set1_pd(1.0), d), iS = _mm256_div_pd(_mm256_set1_pd(18.0), S);
                const __m256d v0 = _mm256_mul_pd(n0, id), v1 = _mm256_mul_pd(n1, id), v2 = _mm256_mul_pd(n2, id);
                const __m256d g0 = _mm256_fnmadd_pd(a, iS, _mm256_add_pd(v0, v0)), g1 = _mm256_fnmadd_pd(b, iS, _mm256_add_pd(v1, v1)), g2 = _mm256_fnmadd_pd(c, iS, _mm256_add_pd(v2, v2));
                G0 = _mm256_fmadd_pd(W, g0, G0); G1 = _mm256_fmadd_pd(W, g1, G1); G2 = _mm256_fmadd_pd(W, g2, G2);
                const __m256d Wk = _mm256_mul_pd(W, kk), W2 = _mm256_add_pd(W, W), Wi = _mm256_mul_pd(W, iS);
                H0 = _mm256_add_pd(H0, _mm256_add_pd(Wi, _mm256_fmadd_pd(Wk, _mm256_mul_pd(g0, g0), _mm256_mul_pd(W2, _mm256_mul_pd(v0, v0)))));
                H1 = _mm256_add_pd(H1, _mm256_fmadd_pd(Wk, _mm256_mul_pd(g0, g1), _mm256_mul_pd(W2, _mm256_mul_pd(v0, v1))));
                H2 = _mm256_add_pd(H2, _mm256_fmadd_pd(Wk, _mm256_mul_pd(g0, g2), _mm256_mul_pd(W2, _mm256_mul_pd(v0, v2))));
                H3 = _mm256_add_pd(H3, _mm256_add_pd(Wi, _mm256_fmadd_pd(Wk, _mm256_mul_pd(g1, g1), _mm256_mul_pd(W2, _mm256_mul_pd(v1, v1)))));
                H4 = _mm256_add_pd(H4, _mm256_fmadd_pd(Wk, _mm256_mul_pd(g1, g2), _mm256_mul_pd(W2, _mm256_mul_pd(v1, v2))));
                H5 = _mm256_add_pd(H5, _mm256_add_pd(Wi, _mm256_fmadd_pd(Wk, _mm256_mul_pd(g2, g2), _mm256_mul_pd(W2, _mm256_mul_pd(v2, v2)))));
            }
            F = hsum(sF);
            if (H) { G[0] = hsum(G0); G[1] = hsum(G1); G[2] = hsum(G2); H[0] = hsum(H0); H[1] = hsum(H1); H[2] = hsum(H2); H[3] = hsum(H3); H[4] = hsum(H4); H[5] = hsum(H5); }
            const __m128d l = _mm_min_pd(_mm256_castpd256_pd128(mn), _mm256_extractf128_pd(mn, 1));
            return std::min(_mm_cvtsd_f64(l), _mm_cvtsd_f64(_mm_unpackhi_pd(l, l)));
        }
        // Moves x to the inner side of all triangles, if it finds such a place: again and again away from the one it is
        // most behind of, over it by a margin that gets smaller when that does not end (the relaxation of S. Agmon and of
        // T. S. Motzkin and I. J. Schoenberg, Canadian J. Math. 6, 1954).
        void enter(double* x) const {
            double r[FAN], far = 0;
            for (int i = 0; i < n; ++i) { r[i] = 1 / std::max(sqrt(N[0][i] * N[0][i] + N[1][i] * N[1][i] + N[2][i] * N[2][i]), 1e-300); far = std::max(far, K[i]); }
            double gap = 0.1 * sqrt(far);
            for (int s = 0; s < 6; ++s, gap *= 0.3) {
                double y[3] = {x[0], x[1], x[2]};
                for (int k = 0; k < 24; ++k) {
                    double low = 1e300;
                    int j = 0;
                    for (int i = 0; i < n; ++i) { const double d = (N[0][i] * y[0] + N[1][i] * y[1] + N[2][i] * y[2] - D[i]) * r[i]; if (d < low) { low = d; j = i; } }
                    if (low >= 0.5 * gap) { for (int c = 0; c < 3; ++c) x[c] = y[c]; return; }
                    for (int c = 0; c < 3; ++c) y[c] += N[c][j] * r[j] * (gap - low);
                }
            }
        }
        // Newton's method for the smallest F, from x. Returns the smallest Q at the end; x stays valid if it was.
        double best(double* x, int e, int steps) {
            double F, G[3], H[6], qm = at(x, e, F, G, H);
            if (qm < FLAT) { enter(x); qm = at(x, e, F, G, H); }
            for (int s = 0; s < steps && qm > 0; ++s) {
                const double c0 = H[3] * H[5] - H[4] * H[4], c1 = H[2] * H[4] - H[1] * H[5], c2 = H[1] * H[4] - H[2] * H[3], det = H[0] * c0 + H[1] * c1 + H[2] * c2;
                if (!(det > 0)) break;
                const double y[3] = {(c0 * G[0] + c1 * G[1] + c2 * G[2]) / det, (c1 * G[0] + (H[0] * H[5] - H[2] * H[2]) * G[1] + (H[1] * H[2] - H[0] * H[4]) * G[2]) / det, (c2 * G[0] + (H[1] * H[2] - H[0] * H[4]) * G[1] + (H[0] * H[3] - H[1] * H[1]) * G[2]) / det};
                double f = 1, F1 = 0, z[3], q1 = -1, G1[3], H1[6];
                for (int k = 0; k < 5; ++k, f *= 0.4) {
                    for (int d = 0; d < 3; ++d) z[d] = x[d] + f * y[d];
                    q1 = at(z, e, F1, G1, H1);
                    if (q1 > 0 && F1 < F) break;
                    q1 = -1;
                }
                if (q1 < 0) { at(x, e, F1, nullptr, nullptr); break; }  // q belongs to x again
                const bool end = F1 > 0.999 * F;
                for (int d = 0; d < 3; ++d) { x[d] = z[d]; G[d] = G1[d]; }
                memcpy(H, H1, sizeof H);
                F = F1; qm = q1;
                if (end) break;
            }
            return qm;
        }
    };
    Fan fan;
    // Bent tets in the fan. The coefficients of the determinant are linear in the place of the top as well (each one is a
    // mean of tets over shifted triangles), so the lowest ones join the fan as triangles of their own while a place is
    // looked for. press() adds them for a top at x and returns how many real triangles there are; exact() takes them off
    // again and puts the true values of the bent tets into q.
    int press(const double* x) {
        const int n0 = fan.n;
        if (bend) for (int i = 0; i < n0 && fan.n < FAN - 8; ++i) {
            const int32_t* f = fan.v[i];
            const double* o[4][4];
            const int32_t v[4] = {-1, f[0], f[1], f[2]};
            if (bend->on[f[0]] + bend->on[f[1]] + bend->on[f[2]] < 2 || !bend->edges(v, o)) continue;
            double A[4][3][3];  // A[j][k]: corner k of the triangle, shifted by its edge to corner j
            for (int j = 0; j < 4; ++j) for (int k = 0; k < 3; ++k) for (int c = 0; c < 3; ++c) A[j][k][c] = m.pt(f[k])[c] - fan.o[c] + 4 * (o[j][k + 1] ? o[j][k + 1][c] : 0);
            struct Low { double N[3], D, at; } low[4];
            int nl = 0;
            for (int a = 0; a < 4; ++a) for (int b = a; b < 4; ++b) for (int c = b; c < 4; ++c) {
                if (c == 0) continue;
                static const int8_t O[6][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}};
                const int id[3] = {a, b, c}, no = a < b && b < c ? 6 : 3;
                Low L = {{0, 0, 0}, 0, 0};
                for (int s = 0; s < no; ++s) {
                    const double *p = A[id[O[s][0]]][0], *q = A[id[O[s][1]]][1], *r = A[id[O[s][2]]][2];
                    const double u[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]}, w[3] = {r[0] - p[0], r[1] - p[1], r[2] - p[2]};
                    const double N[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
                    for (int k = 0; k < 3; ++k) { L.N[k] += N[k] * slack / no; L.D += N[k] * p[k] * slack / no; }
                }
                L.at = L.N[0] * x[0] + L.N[1] * x[1] + L.N[2] * x[2] - L.D;
                int k = nl < 4 ? nl++ : 4;
                if (k == 4) { k = 0; for (int s = 1; s < 4; ++s) if (low[s].at > low[k].at) k = s; if (low[k].at <= L.at) continue; }
                low[k] = L;
            }
            const double d = fan.N[0][i] * x[0] + fan.N[1][i] * x[1] + fan.N[2][i] * x[2] - fan.D[i];
            // One that is not positive here is lifted for now, so that the way to a better place starts inside.
            for (int s = 0; s < nl; ++s) if (d > 0 && low[s].at < 1.5 * d) {
                const int e = fan.n++;
                if (low[s].at < 0.1 * d) low[s].D += low[s].at - 0.1 * d;
                for (int k = 0; k < 3; ++k) { fan.N[k][e] = low[s].N[k]; fan.g[k][e] = fan.g[k][i]; }
                fan.D[e] = low[s].D; fan.K[e] = fan.K[i];
            }
        }
        fan.close();
        return n0;
    }
    double real(int i, double q, const double* x) const {  // Q of the tet from triangle i to x, when its straight form has q
        const int32_t* f = fan.v[i];
        if (q <= 0 || !bend) return q;
        if (q < low) return -1;
        if (bend->on[f[0]] + bend->on[f[1]] + bend->on[f[2]] < 2) return q;
        const int32_t v[4] = {f[0], f[1], f[2], -1};
        const double X[3] = {fan.o[0] + x[0], fan.o[1] + x[1], fan.o[2] + x[2]}, *P[4] = {m.pt(f[0]), m.pt(f[1]), m.pt(f[2]), X};
        return bent(v, P, q);
    }
    double fit(int i, double q, const double* x) const {  // the same, and below 0 when the tet is too wide
        const int32_t* f = fan.v[i];
        const double X[3] = {fan.o[0] + x[0], fan.o[1] + x[1], fan.o[2] + x[2]};
        return cap < 1 && q < WIDE_Q && widest(m.pt(f[0]), m.pt(f[1]), m.pt(f[2]), X) > cap ? -1 : real(i, q, x);
    }
    double exact(int n0, const double* x, double q) {
        fan.n = n0;
        if (!bend && cap >= 1) return q < FLAT ? -1 : q;
        q = 1e300;
        for (int i = 0; i < n0; ++i) { fan.q[i] = fan.q[i] < FLAT ? -1 : fit(i, fan.q[i], x); q = std::min(q, fan.q[i]); }
        return q;
    }
    double best(double* x, int e, int steps) { const int n0 = press(x); return exact(n0, x, fan.best(x, e, steps)); }
    bool star_of(int32_t v) {
        star(m, v, m.vt[v], w.st);
        if (w.st.n > FAN) return false;
        fan.open(m.pt(v));
        for (size_t i = 0; i < w.st.n; ++i) { const Tet& T = m.t[w.st[i]]; const int k = where(T, v); fan.add(m, T.v[FV[k][0]], T.v[FV[k][1]], T.v[FV[k][2]]); }
        return true;
    }
    // Moves a free point. With tight, only the worst tet around it counts.
    bool move(int32_t v, bool tight) {
        if (!star_of(v)) return false;
        double x[3] = {0, 0, 0}, old = 1e300, q;
        for (size_t i = 0; i < w.st.n; ++i) old = std::min(old, Q[w.st[i]]);
        if (tight) { best(x, 2, 3); q = best(x, 4, 6); if (q < 0) q = best(x, 4, 6); if (!(q > old + 1e-3 * fabs(old))) return false; }
        else { q = best(x, 0, 2); if (!(q > std::min(old, goal * goal)) || x[0] * x[0] + x[1] * x[1] + x[2] * x[2] == 0) return false; }
        double* X = m.x.p + 4 * size_t(v);
        for (int k = 0; k < 3; ++k) X[k] += x[k];
        for (size_t i = 0; i < w.st.n; ++i) { Q[w.st[i]] = fan.q[i]; if (tight) touch(w.st[i]); }
        return true;
    }
    // Moves a free point so that the tets around it lack less in total. Each one is measured by the best that its triangle
    // opposite the point allows, or a needle at a short side of the surface would hold the point where others are flat: over
    // the centre of a triangle Q is largest at the height sqrt(K / 6), 64 |N|^2 / (3 K^2).
    bool ease(int32_t v) {
        if (!star_of(v)) return false;
        double had = 0, r[FAN], x[3] = {0, 0, 0};
        for (size_t i = 0; i < w.st.n; ++i) had += lack(Q[w.st[i]]);
        for (int i = 0; i < fan.n; ++i) {
            const double s = sqrt(3.0 / 64) * fan.K[i] / std::max(sqrt(fan.N[0][i] * fan.N[0][i] + fan.N[1][i] * fan.N[1][i] + fan.N[2][i] * fan.N[2][i]), 1e-300);
            for (int k = 0; k < 3; ++k) fan.N[k][i] *= s;
            fan.D[i] *= s;
            r[i] = 1 / (s * s);
        }
        fan.close();
        double most = had - 0.02 * hard, to[3];  // the best of a few steps on the way to two places
        bool ok = false;
        for (int e = 1; e < 3; ++e) {
            if (fan.best(x, e, 6) <= 0) continue;
            for (double f = 1; f > 0.2; f *= 0.7) {
                const double y[3] = {f * x[0], f * x[1], f * x[2]};
                double c = 0;
                for (int i = 0; i < fan.n && c < most; ++i) { const double q = fit(i, fan.one(i, y) * r[i], y); c += q < worst ? 1e300 : lack(q); }
                if (c < most) { most = c; ok = true; for (int k = 0; k < 3; ++k) to[k] = y[k]; }
            }
        }
        if (!ok) return false;
        for (int i = 0; i < fan.n; ++i) fan.q[i] = fan.one(i, to) * r[i];
        double* X = m.x.p + 4 * size_t(v);
        for (int k = 0; k < 3; ++k) X[k] += to[k];
        for (size_t i = 0; i < w.st.n; ++i) { Q[w.st[i]] = fan.q[i]; touch(w.st[i]); }
        return true;
    }

    // ------------------------------------------------------------------------------------------------------------------
    // New points and merged points
    // ------------------------------------------------------------------------------------------------------------------
    std::vector<int32_t> side;  // tet and face, 4 * t + f, of every triangle in fan
    void add_side(int32_t t, int f) { const Tet& T = m.t[t]; fan.add(m, T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]]); side.push_back(4 * t + f); }
    // Takes the tet behind a bad triangle of the fan into the cavity for as long as its other faces are better or not
    // much worse, the worst triangle first. With all, every tet that hides a triangle from the point.
    void grow(const double* x, bool all = false) {
        bool shut[FAN] = {};  // triangles that the last try could not improve
        for (int i = 0; i < fan.n; ++i) fan.q[i] = sum ? fan.one(i, x) : fit(i, fan.one(i, x), x);
        while (fan.n < FAN - 4) {
            int i = -1;
            for (int k = 0; k < fan.n; ++k) if (!shut[k] && (i < 0 || fan.q[k] < fan.q[i])) i = k;
            if (i < 0 || fan.q[i] >= hard * hard) return;
            const int32_t t = side[i] >> 2, f = side[i] & 3;
            if (m.fl[t] >> f & 1) { shut[i] = true; continue; }
            const double least = fan.q[i] > 0 ? 0.5 * fan.q[i] : all ? -2 : fan.q[i];  // a step back may open the way past a diagonal
            const int32_t u = m.t[t].n[f] >> 2, uf = m.t[t].n[f] & 3;
            const int n0 = fan.n;
            bool ok = true;
            for (int g = 0; g < 4 && ok; ++g) {
                if (g == uf || (!(m.fl[u] >> g & 1) && (m.fl[m.t[u].n[g] >> 2] & CAV))) continue;
                add_side(u, g);
                fan.q[fan.n - 1] = sum ? fan.one(fan.n - 1, x) : fit(fan.n - 1, fan.one(fan.n - 1, x), x);
                ok = fan.q[fan.n - 1] > least;
            }
            if (!ok) { fan.n = n0; side.resize(n0); shut[i] = true; continue; }
            m.fl[u] |= CAV;
            w.cav.push(u);
            for (int g = 0; g < 4; ++g) {
                if (g != uf && ((m.fl[u] >> g & 1) || !(m.fl[m.t[u].n[g] >> 2] & CAV))) continue;
                const int k = int(std::find(side.begin(), side.end(), m.t[u].n[g]) - side.begin());
                fan.drop(k);
                side[k] = side.back();
                side.pop_back();
            }
            memset(shut, 0, sizeof shut);
        }
    }
    // The cavity and the place that suit a new point best, from a start: the tet t alone, all tets around its edge i-j, or
    // with i < 0 a place over the surface triangle that is opposite the corner j.
    // Returns the quality it would have, 0 when it brings nothing. The cavity stays marked.
    double hollow(int32_t t, int i, int j, double* c, double* x) {
        const Tet T = m.t[t];
        for (int k = 0; k < 3; ++k) x[k] = 0;
        // off the middle, because the diagonals of a flat tet may cross there
        for (int d = 0; d < 4; ++d) c[d] = i < 0 ? 0.31 * m.pt(T.v[0])[d] + 0.27 * m.pt(T.v[1])[d] + 0.23 * m.pt(T.v[2])[d] + 0.19 * m.pt(T.v[3])[d] : 0.5 * (m.pt(T.v[i])[d] + m.pt(T.v[j])[d]);
        fan.open(c);
        side.clear();
        w.cav.n = 0;
        const bool over = i < 0 && j >= 0;
        if (over) {
            if (!(m.fl[t] >> j & 1)) return 0;
            const double *a = m.pt(T.v[FV[j][0]]), *b = m.pt(T.v[FV[j][1]]), *e = m.pt(T.v[FV[j][2]]);
            const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v[3] = {e[0] - a[0], e[1] - a[1], e[2] - a[2]};
            const double N[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]}, A = N[0] * N[0] + N[1] * N[1] + N[2] * N[2];
            const double h = 0.6 / sqrt(sqrt(A));
            for (int k = 0; k < 3; ++k) c[k] = (a[k] + b[k] + e[k]) / 3 + h * N[k];
            fan.open(c);
        }
        if (i < 0) w.cav.push(t);
        else {
            Ring r;
            if ((m.fl[t] & (1 << EV[i][j][0] | 1 << EV[i][j][1])) || !ring(m, t, T.v[i], T.v[j], r)) return 0;
            for (int k = 0; k < r.n; ++k) w.cav.push(r.t[k]);
        }
        for (size_t k = 0; k < w.cav.n; ++k) m.fl[w.cav[k]] |= CAV;
        for (size_t k = 0; k < w.cav.n; ++k) for (int f = 0; f < 4; ++f) if ((m.fl[w.cav[k]] >> f & 1) || !(m.fl[m.t[w.cav[k]].n[f] >> 2] & CAV)) add_side(w.cav[k], f);
        double q = 0, old = 1e300;
        for (int s = 0; s < 3; ++s) { grow(x, over); best(x, 2, 3); q = best(x, 4, 4); }
        double more = 0;  // how much it adds to what the bad tets lack
        for (size_t k = 0; k < w.cav.n; ++k) { old = std::min(old, Q[w.cav[k]]); more -= lack(Q[w.cav[k]]); }
        for (int k = 0; k < fan.n; ++k) more += lack(fan.q[k]);
        if (mark > 0) {
            cost = 0;
            for (size_t k = 0; k < w.cav.n; ++k) cost -= Q[w.cav[k]] < mark;
            for (int k = 0; k < fan.n; ++k) cost += fan.q[k] < mark;
            if (cost > left) return 0;
        }
        return q > 1e-6 && q > old * (more > -0.2 * hard ? worth : 1.1) ? q : 0;
    }
    void leave() { for (size_t k = 0; k < w.cav.n; ++k) m.fl[w.cav[k]] &= uint8_t(~CAV); }
    // A new point that takes the tet t away.
    bool insert(int32_t t) {
        if (n_in - n_out >= room) return false;
        alignas(32) double c[4];
        double x[3], best = 0, q = 0;
        int bi = -2, bj = -1;
        for (int s = -1; s < 10 && best < hard * hard; ++s) {
            const int i = s < 0 || s > 5 ? -1 : s < 3 ? 0 : s < 5 ? 1 : 2, j = s < 0 ? -1 : s > 5 ? s - 6 : s < 3 ? s + 1 : s < 5 ? s - 1 : 3;
            q = hollow(t, i, j, c, x);
            if (q > best) { best = q; bi = i; bj = j; }
            if (q < hard * hard) leave();
        }
        if (bi == -2) return false;
        if (best < hard * hard) hollow(t, bi, bj, c, x);
        leave();
        w.bnd.n = 0;
        for (int32_t sf : side) { const Tet& T = m.t[sf >> 2]; const int f = sf & 3; w.bnd.push({T.v[FV[f][0]], T.v[FV[f][1]], T.v[FV[f][2]], T.n[f], uint8_t(m.fl[sf >> 2] >> f & 1)}); }
        for (size_t i = 0; i < w.cav.n; ++i) for (int k = 0; k < 4; ++k) m.vt[m.t[w.cav[i]].v[k]] = -1;
        const int32_t p = m.add_point(c[0] + x[0], c[1] + x[1], c[2] + x[2], c[3]);
        w.points(m.vt.n);
        fill(m, w, p);
        enter();
        left -= cost;
        ++n_in;
        return true;
    }
    // Merges a free point with the neighbour that suits best.
    std::vector<int32_t> link, news;
    bool merge(int32_t v) {
        star(m, v, m.vt[v], w.st);
        double old = 1e300, had = 0;
        link.clear();
        for (size_t i = 0; i < w.st.n; ++i) { old = std::min(old, Q[w.st[i]]); had += lack(Q[w.st[i]]); for (int k = 0; k < 4; ++k) if (m.t[w.st[i]].v[k] != v) link.push_back(m.t[w.st[i]].v[k]); }
        std::sort(link.begin(), link.end());
        link.erase(std::unique(link.begin(), link.end()), link.end());
        double best = sum ? under(old) : std::max(old * 1.05, 1e-6);
        had = sum ? had - 0.02 * hard : 1e300;
        int32_t to = -1;
        for (int32_t u : link) {
            double q = 1e300, c = 0;
            for (size_t i = 0; i < w.st.n && q > best && c < had; ++i) {
                const Tet& T = m.t[w.st[i]];
                if (where(T, u) >= 0) continue;
                const int k = where(T, v);
                const double x = qual(T.v[FV[k][0]], T.v[FV[k][1]], T.v[FV[k][2]], u);
                q = std::min(q, x);
                if (sum) c += lack(x);
            }
            if (sum) { if (q > best && c < had) { had = c; to = u; } }
            else if (q > best) { best = q; to = u; }
        }
        if (to < 0) return false;
        news.clear();
        for (size_t i = 0; i < w.st.n; ++i) {
            const Tet& T = m.t[w.st[i]];
            if (where(T, to) >= 0) continue;
            const int k = where(T, v);
            for (int j = 0; j < 3; ++j) news.push_back(T.v[FV[k][j]]);
            news.push_back(to);
        }
        exchange(m, w, w.st.p, int(w.st.n), (const int32_t (*)[4])news.data(), int(news.size() / 4));
        m.vt[v] = -1;
        enter();
        ++n_out;
        return true;
    }
    bool free_point(int32_t v) const { return v >= first && !(fix && size_t(v) < fix->n && (*fix)[v]); }
    // Everything that may help a bad tet. With a cap, new tets may not be wider than this one, or than `wide`.
    bool repair(int32_t t) {
        if (cap < 1) cap = std::max(wide, widest(t));
        if (swap(t)) return true;
        const Tet T = m.t[t];
        bool did = false;
        for (int k = 0; k < 4; ++k) if (free_point(T.v[k])) did |= sum ? ease(T.v[k]) : move(T.v[k], true);
        if (Q[t] >= hard * hard) return true;
        for (int k = 0; k < 4; ++k) if (free_point(T.v[k]) && merge(T.v[k])) return true;
        return insert(t) || did;
    }

    double hundredth() const {  // the Q that a hundredth of the tets does not reach
        std::vector<double> q;
        for (size_t t = 0; t < m.t.n; ++t) if (!(m.fl[t] & DEAD)) q.push_back(Q[t]);
        if (q.empty()) return 0;
        std::nth_element(q.begin(), q.begin() + q.size() / 100, q.end());
        return q[q.size() / 100];
    }
    void repairs(int rounds) {
        for (now_ = 1; now_ <= rounds; ++now_) {
            act.clear();
            for (size_t t = 0; t < m.t.n; ++t) {
                if ((m.fl[t] & DEAD) || Q[t] >= hard * hard) continue;
                const int32_t* v = m.t[t].v;
                if (std::max(std::max(when[v[0]], when[v[1]]), std::max(when[v[2]], when[v[3]])) >= now_ - 1) act.push_back(int32_t(t));  // else it was tried like this before
            }
            std::sort(act.begin(), act.end(), [&](int32_t a, int32_t b) { return Q[a] != Q[b] ? Q[a] < Q[b] : a < b; });
            bool any = false;
            for (int32_t t : act) if (!(m.fl[t] & DEAD) && Q[t] < hard * hard) any |= repair(t);
            if (!any) break;
        }
    }
    void open() {
        Q.resize(m.t.n);
        when.fill(m.vt.n, 0);
        for (size_t t = 0; t < m.t.n; ++t) Q[t] = m.fl[t] & DEAD ? 1 : qual(int32_t(t));
    }
    // Every free point with a tet below quality 1 to a better place, then swaps.
    void pass() {
        for (int32_t v = first; v < int32_t(m.vt.n); ++v) when[v] = m.vt[v] < 0 || !free_point(v);
        for (size_t t = 0; t < m.t.n; ++t) if (!(m.fl[t] & DEAD) && Q[t] < 1) for (int32_t v : m.t[t].v) when[v] |= 2;
        for (int32_t v = first; v < int32_t(m.vt.n); ++v) if (when[v] == 2) move(v, false);
        when.fill(m.vt.n, 0);
        nxt.clear();
        for (size_t t = 0; t < m.t.n; ++t) if (!(m.fl[t] & DEAD) && Q[t] < goal * goal) nxt.push_back(int32_t(t));
        for (int s = 0; s < 4 && !nxt.empty(); ++s) {
            act.swap(nxt);
            nxt.clear();
            for (int32_t t : act) if (!(m.fl[t] & DEAD) && Q[t] < goal * goal) swap(t);
        }
    }
    // Repairs that better the worst tet do not see one next to a tet that the surface keeps bad: again with the total. Where
    // bad triangles leave many bad tets, those of the worst hundredth, measured by its own standard.
    double standard() const { return std::min(hard, std::max(1.5 * sqrt(std::max(hundredth(), 0.0)), 1e-3)); }
    void total(double least) {
        const double h = hard;
        hard = standard();
        worst = least;
        worth = 1e300;
        when.fill(m.vt.n, 0);
        sum = true;
        repairs(4);
        sum = false;
        hard = h;
    }
    void finish() {
        cap = WIDE;
        if (standard() < hard) total(0);
        // The very worst tets may cost a few bad ones more, but not so many that the worst hundredth gets much worse.
        worth = 1.1;
        mark = 0.8 * hundredth();
        size_t live = 0, poor = 0;
        for (size_t t = 0; t < m.t.n; ++t) if (!(m.fl[t] & DEAD)) { ++live; poor += Q[t] < mark; }
        left = int(live / 100) - int(poor);
        room = n_in - n_out + 20;
        size_t t = 0;
        for (int k = 0; k < 40; ++k) {
            t = 0;
            for (size_t u = 1; u < m.t.n; ++u) if (!(m.fl[u] & DEAD) && ((m.fl[t] & DEAD) || Q[u] < Q[t])) t = u;
            if (Q[t] >= hard * hard) break;
            bool ok = repair(int32_t(t));
            if (!ok) {  // a little wider rather than worse
                wide = WIDER;
                ok = repair(int32_t(t));
                wide = WIDE;
            }
            if (!ok) break;
        }
        for (int k = 0; k < 40; ++k) {  // and the widest ones
            int32_t b = -1;
            double h = WIDE;
            for (size_t u = 0; u < m.t.n; ++u) if (!(m.fl[u] & DEAD) && Q[u] < WIDE_Q) { const double x = widest(int32_t(u)); if (x > h) { h = x; b = int32_t(u); } }
            if (b < 0 || !repair(b)) break;
        }
        mark = 0;
        total(Q[t]);
        cap = 1;
    }
    // Then the tets that turn over when their edges bend. A new tet is better than the worst hundredth of the mesh, or at
    // least q = 0.25, so that the straight quality stays.
    void straighten(Bend& b, int rounds) {
        low = std::max(0.0, std::min(hundredth(), 0.0625));
        bend = &b;
        while (b.on.n < m.vt.n) b.on.push(0);
        for (size_t t = 0; t < m.t.n; ++t) {
            if (m.fl[t] & DEAD) continue;
            const int32_t* v = m.t[t].v;
            if (b.on[v[0]] + b.on[v[1]] + b.on[v[2]] + b.on[v[3]] < 2) continue;
            const double* P[4] = {m.pt(v[0]), m.pt(v[1]), m.pt(v[2]), m.pt(v[3])};
            Q[t] = bent(v, P, Q[t]);
        }
        goal = hard = 1e-3;
        when.fill(m.vt.n, 0);
        cap = WIDE;
        repairs(rounds);
        cap = 1;
        bend = nullptr;
    }
};
