#include "thin_shell.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstring>
#include "simd.hpp"

namespace fs::thin {

static const double GZ = std::sqrt(0.6);
const double SHELL_LINE3[3][2] = {{-GZ, 5.0 / 9.0}, {0.0, 8.0 / 9.0}, {GZ, 5.0 / 9.0}};
static const double TRI3[3][2] = {{1.0 / 6, 1.0 / 6}, {2.0 / 3, 1.0 / 6}, {1.0 / 6, 2.0 / 3}};
static const double qa = .445948490915965, qb = .108103018168070, qw = .223381589678011 / 2, ra = .091576213509771, rb = .816847572980459, rw = .109951743655322 / 2;
const double SHELL_TRI6[6][3] = {{qa, qa, qw}, {qb, qa, qw}, {qa, qb, qw}, {ra, ra, rw}, {rb, ra, rw}, {ra, rb, rw}};
static const int VO[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {1, 2}, {0, 2}};

void shell_field(double r, double s, double z, double N[15], double dN[15][3])
{
    const double L[3] = {1 - r - s, r, s}, D[3][2] = {{-1, -1}, {1, 0}, {0, 1}};
    double P[6], G[6][2];
    for (int i = 0; i < 3; i++) {
        const int j = (i + 1) % 3;
        P[i] = L[i] * (2 * L[i] - 1);
        P[3 + i] = 4 * L[i] * L[j];
        for (int a = 0; a < 2; a++) {
            G[i][a] = (4 * L[i] - 1) * D[i][a];
            G[3 + i][a] = 4 * (L[i] * D[j][a] + L[j] * D[i][a]);
        }
    }
    for (int k = 0; k < 6; k++) {
        N[k] = P[k];
        N[6 + k] = z * P[k];
        for (int a = 0; a < 2; a++) { dN[k][a] = G[k][a]; dN[6 + k][a] = z * G[k][a]; }
        dN[k][2] = 0;
        dN[6 + k][2] = P[k];
    }
    for (int i = 0; i < 3; i++) {
        N[12 + i] = L[i] * (1 - z * z);
        for (int a = 0; a < 2; a++) dN[12 + i][a] = (1 - z * z) * D[i][a];
        dN[12 + i][2] = -2 * z * L[i];
    }
}

double shell_blend(double edge, double t)
{
    const double b = std::clamp((edge / t - 5.0) / 5.0, 0.0, 1.0);
    return b * b * (3 - 2 * b);
}

// base vectors g_a = dx / d(r, s, z)
static void base(const ShellShape &S, const double dN[15][3], double g[3][3], const double *u = nullptr)
{
    std::memset(g, 0, 9 * sizeof(double));
    for (int n = 0; u && n < 15; n++)
        for (int a = 0; a < 3; a++)
            for (int x = 0; x < 3; x++) g[a][x] += dN[n][a] * u[3 * n + x];
    for (int k = 0; k < 6; k++)
        for (int a = 0; a < 3; a++)
            for (int x = 0; x < 3; x++) g[a][x] += dN[k][a] * S.m[k][x] + dN[6 + k][a] * S.d[k][x];
}

namespace {
// The points where the assumed fields take the strains of the displacements, and how much of each goes into the strains
// at the three integration points of a level.
struct Tying {
    static constexpr int N = 10;
    double at[N][2];
    double zz[3][6]; // of the strain along z at the six nodes
    // rr at 0 1 7, ss at 2 3 8, rr + ss - rs at 4 5 9 [point][which][tying point], less the mean over the three points,
    // which the strain of the displacements gives; rz at 0 1, sz at 2 3, sz - rz at 4 5, rz and sz at 6 for [point][0: rz, 1: sz]
    double in[3][3][3], sh[3][2][8];
    Tying()
    {
        std::memset(static_cast<void *>(this), 0, sizeof *this);
        const double r3 = 1 / std::sqrt(3.0), p1 = 0.5 - r3 / 2, p2 = 0.5 + r3 / 2;
        const double x[N][2] = {{p1, 0}, {p2, 0}, {0, p1}, {0, p2}, {p2, p1}, {p1, p2}, {1.0 / 3, 1.0 / 3}, {p1, r3}, {r3, p1}, {p1, p1}};
        std::memcpy(at, x, sizeof at);
        // e_rz = a1 + b1 r + c1 s - e2 r s + f1 s^2, e_sz = a2 + b2 r + c2 s + e2 r^2 - f1 r s; the shear along each edge
        // at its two points, both strains in the middle
        auto Fr = [](double r, double s) { Eigen::Matrix<double, 1, 8> v; v << 1, r, s, 0, 0, 0, -r * s, s * s; return v; };
        auto Fs = [](double r, double s) { Eigen::Matrix<double, 1, 8> v; v << 0, 0, 0, 1, r, s, r * r, -r * s; return v; };
        Eigen::Matrix<double, 8, 8> A;
        for (int k = 0; k < 2; k++) {
            A.row(k) = Fr(x[k][0], x[k][1]);
            A.row(2 + k) = Fs(x[2 + k][0], x[2 + k][1]);
            A.row(4 + k) = Fs(x[4 + k][0], x[4 + k][1]) - Fr(x[4 + k][0], x[4 + k][1]);
        }
        A.row(6) = Fr(x[6][0], x[6][1]);
        A.row(7) = Fs(x[6][0], x[6][1]);
        const Eigen::Matrix<double, 8, 8> I = A.inverse();
        // linear through the values at three points
        auto linear = [&](const int p[3], double r, double s, double w[3]) {
            Eigen::Matrix3d M;
            for (int k = 0; k < 3; k++) M.col(k) << 1, x[p[k]][0], x[p[k]][1];
            const Eigen::Vector3d v = M.inverse() * Eigen::Vector3d(1, r, s);
            for (int k = 0; k < 3; k++) w[k] = v[k];
        };
        const int R[3] = {0, 1, 7}, S[3] = {2, 3, 8}, Q[3] = {4, 5, 9};
        for (int p = 0; p < 3; p++) {
            const double r = TRI3[p][0], s = TRI3[p][1];
            for (int f = 0; f < 2; f++) {
                const Eigen::Matrix<double, 1, 8> w = (f ? Fs(r, s) : Fr(r, s)) * I;
                for (int k = 0; k < 8; k++) sh[p][f][k] = w[k];
            }
            linear(R, r, s, in[p][0]);
            linear(S, r, s, in[p][1]);
            linear(Q, r, s, in[p][2]); // along the third edge: rs = rr + ss - 2 q with q = (rr + ss - rs) / 2
            double P[15], dP[15][3];
            shell_field(r, s, 0, P, dP);
            std::copy(P, P + 6, zz[p]);
        }
        for (int f = 0; f < 3; f++)
            for (int k = 0; k < 3; k++) {
                const double mean = (in[0][f][k] + in[1][f][k] + in[2][f][k]) / 3;
                for (int p = 0; p < 3; p++) in[p][f][k] -= mean;
            }
    }
};
const Tying TY;
struct Fields { // the shape functions at the integration and tying points
    double N[9][15], dN[9][15][3], tN[3][Tying::N][15], tdN[3][Tying::N][15][3];
    alignas(32) double wide[9][3][SHELL_PAD], twide[3][Tying::N][3][SHELL_PAD]; // dN of every unknown, by direction
    Fields()
    {
        for (int l = 0; l < 3; l++) {
            for (int p = 0; p < 3; p++) shell_field(TRI3[p][0], TRI3[p][1], SHELL_LINE3[l][0], N[3 * l + p], dN[3 * l + p]);
            for (int t = 0; t < Tying::N; t++) shell_field(TY.at[t][0], TY.at[t][1], SHELL_LINE3[l][0], tN[l][t], tdN[l][t]);
        }
        auto spread = [](const double d[15][3], double o[3][SHELL_PAD]) {
            for (int a = 0; a < 3; a++)
                for (int j = 0; j < SHELL_PAD; j++) o[a][j] = j < SHELL_DOF ? d[j / 3][a] : 0;
        };
        for (int k = 0; k < 9; k++) spread(dN[k], wide[k]);
        for (int l = 0; l < 3; l++)
            for (int t = 0; t < Tying::N; t++) spread(tdN[l][t], twide[l][t]);
    }
};
const Fields FD;
} // namespace

static double invert(const double g[3][3], double gi[3][3]) // gi[x][a] = d xi_a / dx
{
    double c[3][3];
    for (int a = 0; a < 3; a++) {
        const double *u = g[(a + 1) % 3], *v = g[(a + 2) % 3];
        c[a][0] = u[1] * v[2] - u[2] * v[1];
        c[a][1] = u[2] * v[0] - u[0] * v[2];
        c[a][2] = u[0] * v[1] - u[1] * v[0];
    }
    const double det = g[0][0] * c[0][0] + g[0][1] * c[0][1] + g[0][2] * c[0][2];
    // flat, turned inside out or not a number: no volume and no inverse (shell_volumes refuses such a shell up front)
    const bool ok = det > 0 && std::isfinite(det) && std::isfinite(1 / det);
    for (int a = 0; a < 3; a++)
        for (int x = 0; x < 3; x++) gi[x][a] = ok ? c[a][x] / det : 0.0;
    return ok ? det : 0.0;
}

// The strains as rows of W numbers: W = SHELL_PAD, one for every unknown, or W = 1, their sum for given displacements.
template <int W> struct Rows;
template <> struct Rows<SHELL_PAD> {
    typedef double Row[SHELL_PAD];
    const double (*d)[SHELL_PAD];
    __m256d g[3][3]; // a base vector, repeated over 12 unknowns
    void at(const double b[3][3], const double[15][3], const double wide[3][SHELL_PAD], const double *)
    {
        d = wide;
        for (int a = 0; a < 3; a++) {
            const __m256d v = _mm256_set_pd(0, b[a][2], b[a][1], b[a][0]);
            g[a][0] = _mm256_permute4x64_pd(v, _MM_SHUFFLE(0, 2, 1, 0));
            g[a][1] = _mm256_permute4x64_pd(v, _MM_SHUFFLE(1, 0, 2, 1));
            g[a][2] = _mm256_permute4x64_pd(v, _MM_SHUFFLE(2, 1, 0, 2));
        }
    }
    void strain(int q, Row &o) const // covariant: rr ss zz, 2 rs, 2 sz, 2 rz
    {
        const int a = VO[q][0], b = VO[q][1];
        for (int j = 0; j < SHELL_PAD; j += 12)
            for (int v = 0; v < 3; v++) {
                __m256d s = _mm256_mul_pd(g[a][v], _mm256_load_pd(d[b] + j + 4 * v));
                if (a != b) s = _mm256_fmadd_pd(g[b][v], _mm256_load_pd(d[a] + j + 4 * v), s);
                _mm256_store_pd(o + j + 4 * v, s);
            }
    }
    static void put(Row &o, int j, double v, const double *) { o[j] += v; }
    template <int N> static void sum(Row &o, const double *const (&r)[N], const double (&w)[N]) // o = sum of w * r
    {
        __m256d f[N];
        for (int i = 0; i < N; i++) f[i] = _mm256_set1_pd(w[i]);
        for (int j = 0; j < SHELL_PAD; j += 8) {
            __m256d x = _mm256_mul_pd(f[0], _mm256_load_pd(r[0] + j)), y = _mm256_mul_pd(f[0], _mm256_load_pd(r[0] + j + 4));
            for (int i = 1; i < N; i++) {
                x = _mm256_fmadd_pd(f[i], _mm256_load_pd(r[i] + j), x);
                y = _mm256_fmadd_pd(f[i], _mm256_load_pd(r[i] + j + 4), y);
            }
            _mm256_store_pd(o + j, x);
            _mm256_store_pd(o + j + 4, y);
        }
    }
};
template <> struct Rows<1> {
    typedef double Row[1];
    double g[3][3], t[3][3];
    void at(const double b[3][3], const double dN[15][3], const double[3][SHELL_PAD], const double *v)
    {
        std::memcpy(g, b, sizeof g);
        std::memset(t, 0, sizeof t);
        for (int n = 0; n < 15; n++)
            for (int a = 0; a < 3; a++)
                for (int x = 0; x < 3; x++) t[a][x] += dN[n][a] * v[3 * n + x];
    }
    static double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
    void strain(int q, Row &o) const
    {
        const int a = VO[q][0], b = VO[q][1];
        o[0] = a == b ? dot(g[a], t[a]) : dot(g[a], t[b]) + dot(g[b], t[a]);
    }
    static void put(Row &o, int j, double x, const double *v) { o[0] += x * v[j]; }
    template <int N> static void sum(Row &o, const double *const (&r)[N], const double (&w)[N])
    {
        double s = 0;
        for (int i = 0; i < N; i++) s += w[i] * r[i][0];
        o[0] = s;
    }
};

// Takes the mean over a level out of the change dC that the assumed fields make to the strains rr ss rs, and subtracts it
// from the strains C. The mean is the one of the strains in length and angle, not of rr ss rs, whose base vectors change
// from point to point. G: base vectors at the three points, M: in the middle. The axes at a point are those of the middle,
// turned the shortest way to the normal there.
template <int W> static void balance(const double G[3][3][3], const double M[3][3], const double dC[3][3][W], double C[3][6][W])
{
    double e[2][3], m[3], len = 0, dot = 0, sum = 0, T[3][3][3], V[3][3][3], w[3];
    for (int x = 0; x < 3; x++) {
        m[x] = M[0][(x + 1) % 3] * M[1][(x + 2) % 3] - M[0][(x + 2) % 3] * M[1][(x + 1) % 3];
        len += m[x] * m[x];
        dot += M[0][x] * M[0][x];
    }
    // A flat or collapsed shell has no axes to take the mean in: its strains stay as they are. The volumes refuse it
    // up front (shell_volumes); this keeps a NaN out of K for a caller that has not asked
    if (!(len > 0 && dot > 0 && std::isfinite(len) && std::isfinite(dot))) return;
    const double il = 1 / std::sqrt(len), id = 1 / std::sqrt(dot);
    for (int x = 0; x < 3; x++) { m[x] *= il; e[0][x] = M[0][x] * id; }
    for (int x = 0; x < 3; x++) e[1][x] = m[(x + 1) % 3] * e[0][(x + 2) % 3] - m[(x + 2) % 3] * e[0][(x + 1) % 3];
    for (int p = 0; p < 3; p++) {
        double n[3], a[2][2] = {}, c = 1; // a[i][k] = g_i . axis k
        len = 0;
        for (int x = 0; x < 3; x++) {
            n[x] = G[p][0][(x + 1) % 3] * G[p][1][(x + 2) % 3] - G[p][0][(x + 2) % 3] * G[p][1][(x + 1) % 3];
            len += n[x] * n[x];
        }
        len = std::sqrt(len);
        for (int x = 0; x < 3; x++) { n[x] /= len; c += n[x] * m[x]; }
        for (int k = 0; k < 2; k++) {
            double q = 0;
            for (int x = 0; x < 3; x++) q += e[k][x] * n[x];
            q /= c;
            for (int x = 0; x < 3; x++)
                for (int i = 0; i < 2; i++) a[i][k] += G[p][i][x] * (e[k][x] - q * (n[x] + m[x]));
        }
        const double area = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        if (!(std::fabs(area) > 0 && std::isfinite(1 / area) && c > 0 && len > 0)) return; // as above, nothing is changed yet
        const double det = 1 / area, h[2][2] = {{a[1][1] * det, -a[0][1] * det}, {-a[1][0] * det, a[0][0] * det}}; // h[k][i]
        auto law = [](const double (&r)[2], const double (&s)[2], double (&o)[3][3]) { // (11 22 12) from (rr ss rs) or back
            const double v[3][3] = {{r[0] * r[0], s[0] * s[0], r[0] * s[0]}, {r[1] * r[1], s[1] * s[1], r[1] * s[1]}, {2 * r[0] * r[1], 2 * s[0] * s[1], r[0] * s[1] + r[1] * s[0]}};
            std::memcpy(o, v, sizeof v);
        };
        const double hr[2] = {h[0][0], h[1][0]}, hs[2] = {h[0][1], h[1][1]}, a1[2] = {a[0][0], a[1][0]}, a2[2] = {a[0][1], a[1][1]};
        law(hr, hs, T[p]);
        law(a1, a2, V[p]);
        w[p] = (G[p][2][0] * n[0] + G[p][2][1] * n[1] + G[p][2][2] * n[2]) * len;
        sum += w[p];
    }
    if (!(std::fabs(sum) > 0 && std::isfinite(1 / sum))) return;
    alignas(32) double D[3][W];
    const double *const r[9] = {dC[0][0], dC[0][1], dC[0][2], dC[1][0], dC[1][1], dC[1][2], dC[2][0], dC[2][1], dC[2][2]};
    for (int i = 0; i < 3; i++) {
        double f[9];
        for (int k = 0; k < 9; k++) f[k] = w[k / 3] / sum * T[k / 3][i][k % 3];
        Rows<W>::sum(D[i], r, f);
    }
    static const int at[3] = {0, 1, 3};
    for (int p = 0; p < 3; p++)
        for (int q = 0; q < 3; q++) {
            double *c = C[p][at[q]];
            Rows<W>::sum(C[p][at[q]], {c, D[0], D[1], D[2]}, {1.0, -V[p][q][0], -V[p][q][1], -V[p][q][2]});
        }
}

namespace {
template <int W> struct Strains { // covariant ones at the nine points, dx_a / dx and the volume of every point
    alignas(32) double C[9][6][W];
    double gi[9][3][3], dv[9];
};
} // namespace

// moved: displacements the shell already has. v: for W = 1, the displacements whose strains are wanted
template <int W> static void shell_strains(const ShellShape &S, const double *moved, const double *v, Strains<W> &P)
{
    typedef Rows<W> R;
    const double b = S.blend;
    alignas(32) double T[17][W], change[3][3][W]; // T: rr at 3 points, ss, rr + ss - rs, then the 8 rows of the shear
    for (int l = 0; l < 3; l++) {
        auto *C = &P.C[3 * l];
        double G[3][3][3];
        R at;
        for (int p = 0; p < 3; p++) {
            base(S, FD.dN[3 * l + p], G[p]);
            double g[3][3];
            if (moved) base(S, FD.dN[3 * l + p], g, moved);
            at.at(moved ? g : G[p], FD.dN[3 * l + p], FD.wide[3 * l + p], v);
            for (int q = 0; q < 6; q++)
                if (b < 1 || q < 2 || q == 3) at.strain(q, C[p][q]);
            P.dv[3 * l + p] = invert(G[p], P.gi[3 * l + p]) * (1.0 / 6) * SHELL_LINE3[l][1];
        }
        if (!(b > 0)) continue;
        for (int t = 0; t < Tying::N; t++) {
            double g[3][3];
            base(S, FD.tdN[l][t], g, moved);
            at.at(g, FD.tdN[l][t], FD.twide[l][t], v);
            alignas(32) double x[W], y[W], z[W];
            const int k = t < 2 ? t : t < 4 ? t - 2 : t < 6 ? t - 4 : 2; // its place among the three of its kind
            if (t < 2 || t == 7) at.strain(0, T[k]);
            else if (t < 4 || t == 8) at.strain(1, T[3 + k]);
            else if (t != 6) {
                at.strain(0, x);
                at.strain(1, y);
                at.strain(3, z);
                R::sum(T[6 + k], {x, y, z}, {1.0, 1.0, -1.0});
            }
            if (t < 2) at.strain(5, T[9 + t]);
            else if (t < 4) at.strain(4, T[9 + t]);
            else if (t < 6) {
                at.strain(4, x);
                at.strain(5, y);
                R::sum(T[9 + t], {x, y}, {1.0, -1.0});
            } else if (t == 6) {
                at.strain(5, T[15]);
                at.strain(4, T[16]);
            }
        }
        alignas(32) double old[3][3][W];
        for (int p = 0; p < 3; p++)
            for (int q = 0; q < 3; q++) std::memcpy(old[p][q], C[p][q < 2 ? q : 3], sizeof old[p][q]);
        for (int p = 0; p < 3; p++) {
            const double m = b / 3;
            const double (&w)[3][3] = TY.in[p];
            double k[3] = {m, m, m};
            k[p] += 1 - b;
            R::sum(C[p][0], {old[0][0], old[1][0], old[2][0], T[0], T[1], T[2]}, {k[0], k[1], k[2], b * w[0][0], b * w[0][1], b * w[0][2]});
            R::sum(C[p][1], {old[0][1], old[1][1], old[2][1], T[3], T[4], T[5]}, {k[0], k[1], k[2], b * w[1][0], b * w[1][1], b * w[1][2]});
            R::sum(C[p][3], {old[0][2], old[1][2], old[2][2], T[0], T[1], T[2], T[3], T[4], T[5], T[6], T[7], T[8]},
                   {k[0], k[1], k[2], b * w[0][0], b * w[0][1], b * w[0][2], b * w[1][0], b * w[1][1], b * w[1][2], -b * w[2][0], -b * w[2][1], -b * w[2][2]});
            for (int q = 0; q < 3; q++) R::sum(change[p][q], {C[p][q < 2 ? q : 3], old[p][q]}, {1.0, -1.0});
            for (int f = 0; f < 2; f++) { // sz, rz
                const double *s = TY.sh[p][1 - f];
                alignas(32) double x[W];
                R::sum(x, {T[9], T[10], T[11], T[12], T[13], T[14], T[15], T[16]}, {b * s[0], b * s[1], b * s[2], b * s[3], b * s[4], b * s[5], b * s[6], b * s[7]});
                if (b < 1) R::sum(C[p][4 + f], {C[p][4 + f], x}, {1 - b, 1.0});
                else std::memcpy(C[p][4 + f], x, sizeof x);
            }
            // zz at node k is d_k . (difference of the displacements), with -2 z times the deviation of the middle there
            const double z = SHELL_LINE3[l][0];
            for (int j = 0; j < W; j++) C[p][2][j] = b < 1 ? (1 - b) * C[p][2][j] : 0.0;
            for (int k = 0; k < 6; k++)
                for (int x = 0; x < 3; x++) {
                    double d = S.d[k][x];
                    if (moved) d += moved[18 + 3 * k + x] - z * (k < 3 ? 2 * moved[36 + 3 * k + x] : moved[36 + 3 * (k - 3) + x] + moved[36 + 3 * ((k - 2) % 3) + x]);
                    const double a = b * TY.zz[p][k] * d;
                    R::put(C[p][2], 18 + 3 * k + x, a, v);
                    if (k < 3) R::put(C[p][2], 36 + 3 * k + x, -2 * z * a, v);
                    else for (int i : {k - 3, (k - 2) % 3}) R::put(C[p][2], 36 + 3 * i + x, -z * a, v);
                }
        }
        double M[3][3];
        base(S, FD.tdN[l][6], M);
        balance<W>(G, M, change, C);
    }
}

// The engineering strains in space from the covariant ones: rows xx yy zz xy yz zx.
static void to_space(const double gi[3][3], double T[6][6])
{
    for (int o = 0; o < 6; o++) {
        const int i = VO[o][0], j = VO[o][1];
        for (int q = 0; q < 6; q++) {
            const int a = VO[q][0], c = VO[q][1];
            const double w = a == c ? gi[i][a] * gi[j][a] : 0.5 * (gi[i][a] * gi[j][c] + gi[i][c] * gi[j][a]);
            T[o][q] = i != j ? 2 * w : w;
        }
    }
}

bool shell_volumes(const ShellShape &S, double dv[9])
{
    bool ok = true;
    for (int k = 0; k < 9; k++) {
        double g[3][3], gi[3][3];
        base(S, FD.dN[k], g);
        const double det = invert(g, gi);
        ok &= det > 0 && std::isfinite(det); // a volume that overflows is not one either
        dv[k] = det * (1.0 / 6) * SHELL_LINE3[k / 3][1];
    }
    return ok;
}

void shell_places(const ShellShape &S, double x[9][3], double n[9][3])
{
    for (int k = 0; k < 9; k++) {
        double g[2][3] = {}; // along the middle of the sheet
        for (int c = 0; c < 3; c++) {
            x[k][c] = 0;
            for (int i = 0; i < 6; i++) {
                x[k][c] += FD.N[k][i] * S.m[i][c] + FD.N[k][6 + i] * S.d[i][c];
                for (int a = 0; a < 2; a++) g[a][c] += FD.dN[k][i][a] * S.m[i][c];
            }
        }
        double s = 0;
        for (int c = 0; c < 3; c++) {
            n[k][c] = g[0][(c + 1) % 3] * g[1][(c + 2) % 3] - g[0][(c + 2) % 3] * g[1][(c + 1) % 3];
            s += n[k][c] * n[k][c];
        }
        for (int c = 0; c < 3; c++) n[k][c] /= std::sqrt(s);
    }
}

static void lame(double E, double nu, double &la, double &mu)
{
    la = E * nu / ((1 + nu) * (1 - 2 * nu));
    mu = E / (2 * (1 + nu));
}

// a += C' H for 18 rows, only j >= i up to the next multiple of 12
static void add_product(const double (*C)[SHELL_PAD], const double (*H)[SHELL_PAD], double (*A)[SHELL_PAD])
{
    for (int i = 0; i < SHELL_PAD; i += 4)
        for (int j = i / 12 * 12; j < SHELL_PAD; j += 12) {
            __m256d s[4][3];
            for (int r = 0; r < 4; r++)
                for (int v = 0; v < 3; v++) s[r][v] = _mm256_load_pd(A[i + r] + j + 4 * v);
            for (int k = 0; k < 18; k++) {
                const __m256d h0 = _mm256_load_pd(H[k] + j), h1 = _mm256_load_pd(H[k] + j + 4), h2 = _mm256_load_pd(H[k] + j + 8);
#define FS_ROW(r) \
    { \
        const __m256d c = _mm256_broadcast_sd(C[k] + i + r); \
        s[r][0] = _mm256_fmadd_pd(c, h0, s[r][0]); \
        s[r][1] = _mm256_fmadd_pd(c, h1, s[r][1]); \
        s[r][2] = _mm256_fmadd_pd(c, h2, s[r][2]); \
    }
                FS_ROW(0) FS_ROW(1) FS_ROW(2) FS_ROW(3)
#undef FS_ROW
            }
            for (int r = 0; r < 4; r++)
                for (int v = 0; v < 3; v++) _mm256_store_pd(A[i + r] + j + 4 * v, s[r][v]);
        }
}

// The law between the covariant strains at point k and their stresses
static void covariant_law(const ShellLaw &law, double la, double mu, int k, const double gi[3][3], double D[6][6])
{
    if (law.C) {
        double T[6][6], CT[6][6];
        to_space(gi, T);
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++) {
                CT[i][j] = 0;
                for (int m = 0; m < 6; m++) CT[i][j] += law.C[k][6 * i + m] * T[m][j];
            }
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++) {
                D[i][j] = 0;
                for (int m = 0; m < 6; m++) D[i][j] += T[m][i] * CT[m][j];
            }
    } else {
        double g[3][3];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) g[a][b] = gi[0][a] * gi[0][b] + gi[1][a] * gi[1][b] + gi[2][a] * gi[2][b];
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++) {
                const int a = VO[i][0], b = VO[i][1], c = VO[j][0], d = VO[j][1];
                D[i][j] = la * g[a][b] * g[c][d] + mu * (g[a][c] * g[b][d] + g[a][d] * g[b][c]);
            }
    }
}

void shell_stiffness(const ShellShape &S, const ShellLaw &law, double *K, const double *u)
{
    Strains<SHELL_PAD> P;
    shell_strains<SHELL_PAD>(S, u, nullptr, P);
    double la, mu;
    lame(law.E, law.nu, la, mu);
    alignas(32) double A[SHELL_PAD][SHELL_PAD] = {}, H[18][SHELL_PAD];
    for (int l = 0; l < 3; l++) {
        for (int p = 0; p < 3; p++) {
            const int k = 3 * l + p;
            double D[6][6];
            covariant_law(law, la, mu, k, P.gi[k], D);
            const auto &C = P.C[k];
            const double w = P.dv[k];
            for (int q = 0; q < 6; q++)
                Rows<SHELL_PAD>::sum(H[6 * p + q], {C[0], C[1], C[2], C[3], C[4], C[5]}, {w * D[q][0], w * D[q][1], w * D[q][2], w * D[q][3], w * D[q][4], w * D[q][5]});
        }
        add_product(P.C[3 * l], H, A);
    }
    for (int i = 0; i < SHELL_DOF; i++) std::memcpy(K + i * SHELL_DOF + i, A[i] + i, sizeof(double) * (size_t)(SHELL_DOF - i));
}

void shell_times(const ShellShape &S, const ShellLaw &law, const double *v, double *f, const double *u)
{
    Strains<SHELL_PAD> P;
    shell_strains<SHELL_PAD>(S, u, nullptr, P);
    double la, mu;
    lame(law.E, law.nu, la, mu);
    alignas(32) double x[SHELL_PAD] = {}, y[SHELL_PAD] = {};
    std::memcpy(x, v, sizeof(double) * SHELL_DOF);
    for (int k = 0; k < 9; k++) {
        double D[6][6], e[6], s[6];
        covariant_law(law, la, mu, k, P.gi[k], D);
        const auto &C = P.C[k];
        for (int q = 0; q < 6; q++) {
            __m256d a = _mm256_setzero_pd(), b = a, c = a;
            for (int j = 0; j < SHELL_PAD; j += 12) {
                a = _mm256_fmadd_pd(_mm256_load_pd(C[q] + j), _mm256_load_pd(x + j), a);
                b = _mm256_fmadd_pd(_mm256_load_pd(C[q] + j + 4), _mm256_load_pd(x + j + 4), b);
                c = _mm256_fmadd_pd(_mm256_load_pd(C[q] + j + 8), _mm256_load_pd(x + j + 8), c);
            }
            alignas(32) double t[4];
            _mm256_store_pd(t, _mm256_add_pd(_mm256_add_pd(a, b), c));
            e[q] = t[0] + t[1] + t[2] + t[3];
        }
        for (int q = 0; q < 6; q++) s[q] = P.dv[k] * (D[q][0] * e[0] + D[q][1] * e[1] + D[q][2] * e[2] + D[q][3] * e[3] + D[q][4] * e[4] + D[q][5] * e[5]);
        for (int j = 0; j < SHELL_PAD; j += 4) {
            __m256d a = _mm256_load_pd(y + j);
            for (int q = 0; q < 6; q++) a = _mm256_fmadd_pd(_mm256_set1_pd(s[q]), _mm256_load_pd(C[q] + j), a);
            _mm256_store_pd(y + j, a);
        }
    }
    for (int i = 0; i < SHELL_DOF; i++) f[i] += y[i];
}

void shell_times8(const ShellShape &S, const ShellLaw &law, const double *v, double *f, const double *u)
{
    Strains<SHELL_PAD> P;
    shell_strains<SHELL_PAD>(S, u, nullptr, P);
    double la, mu;
    lame(law.E, law.nu, la, mu);
    for (int k = 0; k < 9; k++) {
        double D[6][6];
        covariant_law(law, la, mu, k, P.gi[k], D);
        const auto &C = P.C[k];
        __m256d e[6][2], s[6];
        for (int q0 = 0; q0 < 6; q0 += 3) { // three strains at a time: they fit the registers
            __m256d a[3][2];
            for (auto &r : a) r[0] = r[1] = _mm256_setzero_pd();
            for (int j = 0; j < SHELL_DOF; j++) {
                const __m256d x0 = _mm256_loadu_pd(v + 8 * j), x1 = _mm256_loadu_pd(v + 8 * j + 4);
                for (int q = 0; q < 3; q++) {
                    const __m256d c = _mm256_broadcast_sd(C[q0 + q] + j);
                    a[q][0] = _mm256_fmadd_pd(c, x0, a[q][0]);
                    a[q][1] = _mm256_fmadd_pd(c, x1, a[q][1]);
                }
            }
            for (int q = 0; q < 3; q++) { e[q0 + q][0] = a[q][0]; e[q0 + q][1] = a[q][1]; }
        }
        for (int h = 0; h < 2; h++) {
            for (int q = 0; q < 6; q++) {
                s[q] = _mm256_setzero_pd();
                for (int r = 0; r < 6; r++) s[q] = _mm256_fmadd_pd(_mm256_set1_pd(P.dv[k] * D[q][r]), e[r][h], s[q]);
            }
            for (int j = 0; j < SHELL_DOF; j++) {
                __m256d y = _mm256_loadu_pd(f + 8 * j + 4 * h);
                for (int q = 0; q < 6; q++) y = _mm256_fmadd_pd(_mm256_broadcast_sd(C[q] + j), s[q], y);
                _mm256_storeu_pd(f + 8 * j + 4 * h, y);
            }
        }
    }
}

void shell_stress(const ShellShape &S, const ShellLaw &law, const double *u, double out[9][6], const double *moved)
{
    Strains<1> P;
    shell_strains<1>(S, moved, u, P);
    double la, mu;
    lame(law.E, law.nu, la, mu);
    for (int k = 0; k < 9; k++) {
        double T[6][6], e[6];
        to_space(P.gi[k], T);
        for (int q = 0; q < 6; q++) {
            double s = 0;
            for (int j = 0; j < 6; j++) s += T[q][j] * P.C[k][j][0];
            e[q] = s;
        }
        const double tr = la * (e[0] + e[1] + e[2]);
        for (int q = 0; q < 6; q++) {
            out[k][q] = q < 3 ? tr + 2 * mu * e[q] : mu * e[q];
            if (!law.C) continue;
            const double *c = law.C[k] + 6 * q;
            out[k][q] = c[0] * e[0] + c[1] * e[1] + c[2] * e[2] + c[3] * e[3] + c[4] * e[4] + c[5] * e[5];
        }
    }
}

static void spread(const double G[15][15], double *K) // the same scalar matrix for the three components
{
    std::memset(K, 0, sizeof(double) * SHELL_DOF * SHELL_DOF);
    for (int a = 0; a < 15; a++)
        for (int b = 0; b < 15; b++)
            for (int x = 0; x < 3; x++) K[(3 * a + x) * SHELL_DOF + 3 * b + x] = a <= b ? G[a][b] : G[b][a];
}

void shell_mass(const ShellShape &S, double rho, double *M)
{
    double G[15][15] = {};
    for (const auto &q : SHELL_TRI6)
        for (const auto &z : SHELL_LINE3) {
            double N[15], dN[15][3], g[3][3], gi[3][3];
            shell_field(q[0], q[1], z[0], N, dN);
            base(S, dN, g);
            const double w = rho * invert(g, gi) * q[2] * z[1];
            for (int a = 0; a < 15; a++)
                for (int b = a; b < 15; b++) G[a][b] += w * N[a] * N[b];
        }
    spread(G, M);
}

void shell_geometric(const ShellShape &S, const double T[9][6], double *K)
{
    double G[15][15] = {};
    for (int k = 0; k < 9; k++) {
        double g[3][3], gi[3][3], D[15][3], TD[15][3];
        base(S, FD.dN[k], g);
        const double w = invert(g, gi) * (1.0 / 6) * SHELL_LINE3[k / 3][1];
        const double *t = T[k];
        const double s[3][3] = {{t[0], t[3], t[5]}, {t[3], t[1], t[4]}, {t[5], t[4], t[2]}};
        for (int n = 0; n < 15; n++)
            for (int x = 0; x < 3; x++) D[n][x] = gi[x][0] * FD.dN[k][n][0] + gi[x][1] * FD.dN[k][n][1] + gi[x][2] * FD.dN[k][n][2];
        for (int n = 0; n < 15; n++)
            for (int x = 0; x < 3; x++) TD[n][x] = s[x][0] * D[n][0] + s[x][1] * D[n][1] + s[x][2] * D[n][2];
        for (int a = 0; a < 15; a++)
            for (int b = a; b < 15; b++) G[a][b] += w * (D[a][0] * TD[b][0] + D[a][1] * TD[b][1] + D[a][2] * TD[b][2]);
    }
    spread(G, K);
}

void shell_follower(const ShellShape &S, double z, double pressure, const double *u, double *K)
{
    // the force on dr ds is -z p N_i (a x b): its change with u_j is -z p N_i (dN_j/dr x b + a x dN_j/ds)
    std::memset(K, 0, sizeof(double) * SHELL_DOF * SHELL_DOF);
    for (const auto &q : SHELL_TRI6) {
        double N[15], dN[15][3], g[3][3];
        shell_field(q[0], q[1], z, N, dN);
        base(S, dN, g, u);
        const double w = z * pressure * q[2] / 2;
        for (int i = 0; i < 12; i++)
            for (int j = 0; j < 12; j++) {
                double v[3];
                for (int x = 0; x < 3; x++) v[x] = w * N[i] * (dN[j][0] * g[1][x] - dN[j][1] * g[0][x]);
                const double X[3][3] = {{0, v[2], -v[1]}, {-v[2], 0, v[0]}, {v[1], -v[0], 0}}; // X e = e x v
                for (int x = 0; x < 3; x++)
                    for (int y = 0; y < 3; y++) {
                        K[(3 * i + x) * SHELL_DOF + 3 * j + y] += X[x][y];
                        K[(3 * j + y) * SHELL_DOF + 3 * i + x] += X[x][y];
                    }
            }
    }
}

void shell_follower_edge(int side, double z, const double N[3][3], const float s[3][6], double *K)
{
    static const int M[3][3] = {{0, 1, 3}, {1, 2, 4}, {2, 0, 5}}, AT[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}}; // u = m + z d on the face; c is zero there
    for (int g = 0; g < 3; g++)
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++) {
                const double w = N[g][i % 3] * N[g][j % 3] * (i < 3 ? 1 : z) * (j < 3 ? 1 : z);
                const int a = 3 * (M[side][i % 3] + (i < 3 ? 0 : 6)), b = 3 * (M[side][j % 3] + (j < 3 ? 0 : 6));
                for (int x = 0; x < 3; x++)
                    for (int y = 0; y < 3; y++) K[(a + x) * SHELL_DOF + b + y] -= w * s[g][AT[x][y]];
            }
}

} // namespace fs::thin
