// fastmesh/native/fm_tet_curve.h - tets whose edges on the surface bend with it (a part of fm_tet.cpp).
//
// The result is later used with a node in the middle of every edge, and on the surface that node lies on the CAD surface.
// Such a tet is valid when the determinant of its map is positive everywhere. That determinant is a cubic, and it is
// never smaller than the smallest of its 20 coefficients in Bernstein form: A. Johnen, J.-F. Remacle and C. Geuzaine,
// "Geometrical validity of curvilinear finite elements", Journal of Computational Physics 233 (2013).
//
// With P the corners and o(i,j) the offset of a middle node from the middle of its straight edge, the derivative along
// corner k is linear, with the value P[k] - P[0] + 4 (o(j,k) - o(j,0)) at corner j. A coefficient is the mean of the
// determinants of three such vectors over the orders of its three corners. All are 6 V when the edges are straight.

struct Bend {
    const Surface& s;
    Buf<double> o;     // offset of the middle node and 1 when there is one, per edge of the surface
    Buf<uint8_t> on;   // points with an edge that bends
    explicit Bend(const Surface& s_) : s(s_) {}

    // ne edges E with the places M of their middle nodes; same as in delaunay()
    void open(int32_t ne, const int32_t* E, const double* M, const Buf<int32_t>& same, const Mesh& m) {
        o.fill(4 * s.eto.n, 0);
        on.fill(m.vt.n, 0);
        for (int32_t i = 0; i < ne; ++i) {
            if (E[2 * i] < 0 || E[2 * i] >= s.n || E[2 * i + 1] < 0 || E[2 * i + 1] >= s.n) throw fail(F_INPUT, nullptr, "edge %d with a middle node names a point that does not exist", i);
            const int32_t a = same[E[2 * i]], b = same[E[2 * i + 1]], e = s.edge(a, b);
            if (e < 0) continue;
            double l = 0, d = 0, v[3];
            for (int k = 0; k < 3; ++k) { v[k] = M[3 * size_t(i) + k] - 0.5 * (m.pt(a)[k] + m.pt(b)[k]); d += v[k] * v[k]; l += (m.pt(a)[k] - m.pt(b)[k]) * (m.pt(a)[k] - m.pt(b)[k]); }
            if (!(d > 1e-16 * l)) continue;
            for (int k = 0; k < 3; ++k) o[4 * size_t(e) + k] = v[k];
            o[4 * size_t(e) + 3] = 1;
            on[a] = on[b] = 1;
        }
    }
    const double* of(int32_t a, int32_t b) const {
        if (!on[a] || !on[b]) return nullptr;
        const int32_t e = s.edge(a, b);
        return e < 0 || o[4 * size_t(e) + 3] == 0 ? nullptr : o.p + 4 * size_t(e);
    }
    // Offsets of the edges of a tet. False when all are straight.
    bool edges(const int32_t* v, const double* (*D)[4]) const {
        bool any = false;
        for (int i = 0; i < 4; ++i) for (int j = i; j < 4; ++j) { D[i][j] = D[j][i] = i == j || v[i] < 0 || v[j] < 0 ? nullptr : of(v[i], v[j]); any |= D[i][j] != nullptr; }
        return any;
    }
    // The 20 coefficients: corners i i i, then i i j for i != j, then those without corner 0, 1, 2, 3.
    static void coefs(const double* const* P, const double* const (*D)[4], double* B) {
        double e[4][3][3], V[4][4][4];  // e[j][k - 1]: the derivative along k at corner j
        for (int j = 0; j < 4; ++j) for (int k = 1; k < 4; ++k) for (int c = 0; c < 3; ++c)
            e[j][k - 1][c] = P[k][c] - P[0][c] + 4 * ((D[j][k] ? D[j][k][c] : 0) - (D[j][0] ? D[j][0][c] : 0));
        const __m256d x = _mm256_setr_pd(e[0][2][0], e[1][2][0], e[2][2][0], e[3][2][0]), y = _mm256_setr_pd(e[0][2][1], e[1][2][1], e[2][2][1], e[3][2][1]), z = _mm256_setr_pd(e[0][2][2], e[1][2][2], e[2][2][2], e[3][2][2]);
        for (int j = 0; j < 4; ++j) for (int k = 0; k < 4; ++k) {
            const double *a = e[j][0], *b = e[k][1];
            _mm256_storeu_pd(V[j][k], _mm256_fmadd_pd(_mm256_set1_pd(a[1] * b[2] - a[2] * b[1]), x, _mm256_fmadd_pd(_mm256_set1_pd(a[2] * b[0] - a[0] * b[2]), y, _mm256_mul_pd(_mm256_set1_pd(a[0] * b[1] - a[1] * b[0]), z))));
        }
        int n = 0;
        for (int i = 0; i < 4; ++i) B[n++] = V[i][i][i];
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) if (i != j) B[n++] = (V[i][i][j] + V[i][j][i] + V[j][i][i]) / 3;
        for (int i = 0; i < 4; ++i) {
            const int a = (i + 1) & 3, b = (i + 2) & 3, c = (i + 3) & 3;
            B[n++] = (V[a][b][c] + V[b][c][a] + V[c][a][b] + V[a][c][b] + V[c][b][a] + V[b][a][c]) / 6;
        }
    }
    static double least(const double* const* P, const double* const (*D)[4]) {
        double B[20], b = 1e300;
        coefs(P, D, B);
        for (double x : B) b = std::min(b, x);
        return b;
    }
};
