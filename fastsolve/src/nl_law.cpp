// Stress laws beyond those of the solid kernels (see nl_law.hpp)
#include "nl_law.hpp"
#include "elastic.hpp"
#include "nl_solid.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <numeric>
#ifdef FS_NL_HAVE_SIMD
#include "simd.hpp"
#endif

namespace fs {
namespace {

using gp::det3;
using gp::UP;
using gp::VI;
using gp::VJ;
using MatProps = Model::MatProps;

inline void cof3(const double F[9], double A[9]) // J F^-T
{
    A[0] = F[4] * F[8] - F[5] * F[7]; A[1] = F[5] * F[6] - F[3] * F[8]; A[2] = F[3] * F[7] - F[4] * F[6];
    A[3] = F[2] * F[7] - F[1] * F[8]; A[4] = F[0] * F[8] - F[2] * F[6]; A[5] = F[1] * F[6] - F[0] * F[7];
    A[6] = F[1] * F[5] - F[2] * F[4]; A[7] = F[2] * F[3] - F[0] * F[5]; A[8] = F[0] * F[4] - F[1] * F[3];
}

// R a R' of a symmetric tensor (tensor shear)
inline void turn(const double R[9], const double a[6], double b[6])
{
    const double A[9] = {a[0], a[3], a[5], a[3], a[1], a[4], a[5], a[4], a[2]};
    double T[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) T[3 * i + j] = R[3 * i] * A[j] + R[3 * i + 1] * A[3 + j] + R[3 * i + 2] * A[6 + j];
    for (int k = 0; k < 6; k++) {
        const double *t = T + 3 * VI[k], *r = R + 3 * VJ[k];
        b[k] = t[0] * r[0] + t[1] * r[1] + t[2] * r[2];
    }
}

inline void turn_back(const double R[9], const double a[6], double b[6]) // R' a R
{
    const double Rt[9] = {R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]};
    turn(Rt, a, b);
}

// Eigenvalues c and axes (rows of R) of C = F'F, by Jacobi rotations
void principal(const double F[9], double c[3], double R[9])
{
    double A[3][3], V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) A[i][j] = F[i] * F[j] + F[3 + i] * F[3 + j] + F[6 + i] * F[6 + j];
    for (int sweep = 0; sweep < 30; sweep++) {
        const double off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
        if (off <= 1e-34 * (A[0][0] * A[0][0] + A[1][1] * A[1][1] + A[2][2] * A[2][2])) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                if (A[p][q] == 0.0) continue;
                const double th = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
                const double t = (th >= 0.0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th * th + 1.0));
                const double cs = 1.0 / std::sqrt(t * t + 1.0), sn = t * cs;
                for (int k = 0; k < 3; k++) { const double x = A[k][p], y = A[k][q]; A[k][p] = cs * x - sn * y; A[k][q] = sn * x + cs * y; }
                for (int k = 0; k < 3; k++) { const double x = A[p][k], y = A[q][k]; A[p][k] = cs * x - sn * y; A[q][k] = sn * x + cs * y; }
                for (int k = 0; k < 3; k++) { const double x = V[k][p], y = V[k][q]; V[k][p] = cs * x - sn * y; V[k][q] = sn * x + cs * y; }
            }
    }
    for (int i = 0; i < 3; i++) {
        c[i] = A[i][i];
        for (int k = 0; k < 3; k++) R[3 * i + k] = V[k][i];
    }
}

// ---------------------------------------------------------------- rubber
// Ogden's form of an isotropic law in the principal stretches; R. W. Ogden, Non-linear Elastic Deformations, ch. 6-7.
// First and second derivatives of the isochoric energy by the logarithms of the isochoric stretches lb.
void energy_slopes(const MatProps &mp, const double lb[3], double w1[3], double w2[3][3])
{
    for (int i = 0; i < 3; i++) { w1[i] = 0.0; for (int j = 0; j < 3; j++) w2[i][j] = 0.0; }
    const Vec &h = mp.hyp;
    if (mp.hyper_law == Deck::Material::OGDEN) {
        for (size_t n = 0; n + 1 < h.size(); n += 2)
            for (int i = 0; i < 3; i++) {
                const double x = 2.0 * h[n] * std::pow(lb[i], h[n + 1]);
                w1[i] += x / h[n + 1];
                w2[i][i] += x;
            }
        return;
    }
    double x[3], I1 = 0.0, W1 = h[0], W11 = 0.0, W2 = 0.0;
    for (int i = 0; i < 3; i++) { x[i] = lb[i] * lb[i]; I1 += x[i]; }
    if (mp.hyper_law == Deck::Material::YEOH) { W1 = h[0] + (I1 - 3.0) * (2.0 * h[1] + 3.0 * h[2] * (I1 - 3.0)); W11 = 2.0 * h[1] + 6.0 * h[2] * (I1 - 3.0); }
    if (mp.hyper_law == Deck::Material::MOONEY_RIVLIN) W2 = h[1];
    for (int i = 0; i < 3; i++) {
        w1[i] = 2.0 * (W1 * x[i] - W2 / x[i]);
        for (int j = 0; j < 3; j++) w2[i][j] = 4.0 * W11 * x[i] * x[j];
        w2[i][i] += 4.0 * (W1 * x[i] + W2 / x[i]);
    }
}

// First and second derivative of the volumetric energy sum (J - 1)^2i / D_i; a D_i of 0 leaves its term out
void rubber_volume(const Vec &D, double J, double &p, double &dp)
{
    p = dp = 0.0;
    double x = 1.0; // (J - 1)^(2i - 2)
    for (size_t i = 1; i <= D.size(); i++, x *= (J - 1.0) * (J - 1.0)) {
        if (!(D[i - 1] > 0.0)) continue;
        p += 2.0 * (double)i / D[i - 1] * x * (J - 1.0);
        dp += 2.0 * (double)i * (2.0 * (double)i - 1.0) / D[i - 1] * x;
    }
}

// Second Piola-Kirchhoff stress and dS/dE (global axes) from the principal Kirchhoff stresses tau and a = d tau / d ln stretch
void from_principal(const double c[3], const double R[9], const double tau[3], const double a[3][3], double S[6], double *D)
{
    double s[6] = {tau[0] / c[0], tau[1] / c[1], tau[2] / c[2], 0.0, 0.0, 0.0};
    turn_back(R, s, S);
    if (!D) return;
    std::fill(D, D + 36, 0.0);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) D[6 * i + j] = a[i][j] / (c[i] * c[j]) - (i == j ? 2.0 * tau[i] / (c[i] * c[i]) : 0.0);
    for (int k = 3; k < 6; k++) {
        const int i = VI[k], j = VJ[k];
        const double d = c[i] - c[j];
        D[7 * k] = std::fabs(d) > 1e-6 * (c[i] + c[j]) ? (s[i] - s[j]) / d
                                                        : 0.25 * (D[7 * i] + D[7 * j] - D[6 * i + j] - D[6 * j + i]);
    }
    turn_stiffness(R, D);
}

// ---------------------------------------------------------------- rubber, the four Gauss points of an element at once
#ifdef FS_NL_HAVE_SIMD
typedef long long v4i __attribute__((vector_size(32)));
inline fs_v4 all4(double x) { return fs_v4{x, x, x, x}; }
inline fs_v4 pick(v4i m, fs_v4 a, fs_v4 b) { return (fs_v4)((m & (v4i)a) | (~m & (v4i)b)); }
inline bool every(v4i m) { return (m[0] & m[1] & m[2] & m[3]) != 0; }
inline fs_v4 root(fs_v4 x) { return (fs_v4)_mm256_sqrt_pd((__m256d)x); }

// Natural logarithm of a positive normal number: x = m 2^e, log m = 2 atanh((m - 1) / (m + 1))
inline fs_v4 log4(fs_v4 x)
{
    const v4i bits = (v4i)x, e = (bits - 0x3FE6A09E667F3BCDLL) >> 52;
    const fs_v4 m = (fs_v4)(bits - (e << 52)), n = (fs_v4)(e + 0x4338000000000000LL) - 6755399441055744.0;
    const fs_v4 s = (m - 1.0) / (m + 1.0), z = s * s;
    fs_v4 p = all4(1.0 / 23.0);
    for (int k = 21; k > 0; k -= 2) p = p * z + 1.0 / k;
    return n * 0.6931471805599453 + 2.0 * s * p;
}

inline fs_v4 exp4(fs_v4 x) // |x| < 700
{
    const fs_v4 t = x * 1.4426950408889634 + 6755399441055744.0, n = t - 6755399441055744.0;
    const fs_v4 r = (x - n * 0.693147180369123816490) - n * 1.90821492927058770002e-10;
    fs_v4 p = all4(1.0 / 6227020800.0);
    double f = 6227020800.0;
    for (int k = 13; k > 0; k--) { f /= k; p = p * r + 1.0 / f; }
    return p * (fs_v4)(((v4i)t + 1023) << 52);
}

// Eigenvalues c and axes (rows of N) of b = F F', by Jacobi rotations
inline void principal4(const fs_v4 F[9], fs_v4 c[3], fs_v4 N[9])
{
    fs_v4 A[3][3], V[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            A[i][j] = F[3 * i] * F[3 * j] + F[3 * i + 1] * F[3 * j + 1] + F[3 * i + 2] * F[3 * j + 2];
            V[i][j] = all4(i == j);
        }
    for (int sweep = 0; sweep < 30; sweep++) {
        const fs_v4 off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
        if (every((v4i)(off <= 1e-34 * (A[0][0] * A[0][0] + A[1][1] * A[1][1] + A[2][2] * A[2][2])))) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                const v4i none = (v4i)(A[p][q] == 0.0);
                const fs_v4 th = (A[q][q] - A[p][p]) / (2.0 * pick(none, all4(1.0), A[p][q]));
                const fs_v4 ab = pick((v4i)(th >= 0.0), th, -th);
                const fs_v4 t1 = 1.0 / (ab + root(th * th + 1.0));
                const fs_v4 t = pick(none, all4(0.0), pick((v4i)(th >= 0.0), t1, -t1));
                const fs_v4 cs = 1.0 / root(t * t + 1.0), sn = t * cs;
                for (int k = 0; k < 3; k++) { const fs_v4 x = A[k][p], y = A[k][q]; A[k][p] = cs * x - sn * y; A[k][q] = sn * x + cs * y; }
                for (int k = 0; k < 3; k++) { const fs_v4 x = A[p][k], y = A[q][k]; A[p][k] = cs * x - sn * y; A[q][k] = sn * x + cs * y; }
                for (int k = 0; k < 3; k++) { const fs_v4 x = V[k][p], y = V[k][q]; V[k][p] = cs * x - sn * y; V[k][q] = sn * x + cs * y; }
            }
    }
    for (int i = 0; i < 3; i++) {
        c[i] = A[i][i];
        for (int k = 0; k < 3; k++) N[3 * i + k] = V[k][i];
    }
}

// energy_slopes, with the logarithms l of the stretches lb
inline void energy_slopes4(const MatProps &mp, const fs_v4 l[3], fs_v4 w1[3], fs_v4 w2[3][3])
{
    for (int i = 0; i < 3; i++) { w1[i] = all4(0.0); for (int j = 0; j < 3; j++) w2[i][j] = all4(0.0); }
    const Vec &h = mp.hyp;
    if (mp.hyper_law == Deck::Material::OGDEN) {
        for (size_t n = 0; n + 1 < h.size(); n += 2)
            for (int i = 0; i < 3; i++) {
                const fs_v4 x = 2.0 * h[n] * exp4(h[n + 1] * l[i]);
                w1[i] += x * (1.0 / h[n + 1]);
                w2[i][i] += x;
            }
        return;
    }
    fs_v4 x[3], I3 = all4(-3.0), W1 = all4(h[0]), W11 = all4(0.0);
    double W2 = 0.0;
    for (int i = 0; i < 3; i++) { x[i] = exp4(2.0 * l[i]); I3 += x[i]; }
    if (mp.hyper_law == Deck::Material::YEOH) { W1 = h[0] + I3 * (2.0 * h[1] + 3.0 * h[2] * I3); W11 = 2.0 * h[1] + 6.0 * h[2] * I3; }
    if (mp.hyper_law == Deck::Material::MOONEY_RIVLIN) W2 = h[1];
    for (int i = 0; i < 3; i++) {
        const fs_v4 y = W2 / x[i];
        w1[i] = 2.0 * (W1 * x[i] - y);
        for (int j = 0; j < 3; j++) w2[i][j] = 4.0 * W11 * x[i] * x[j];
        w2[i][i] += 4.0 * (W1 * x[i] + y);
    }
}

inline void rubber_volume4(const Vec &D, fs_v4 J, fs_v4 &p, fs_v4 &dp)
{
    p = dp = all4(0.0);
    fs_v4 x = all4(1.0);
    for (size_t i = 1; i <= D.size(); i++, x *= (J - 1.0) * (J - 1.0)) {
        if (!(D[i - 1] > 0.0)) continue;
        p += 2.0 * (double)i / D[i - 1] * x * (J - 1.0);
        dp += 2.0 * (double)i * (2.0 * (double)i - 1.0) / D[i - 1] * x;
    }
}

inline void turn4(const fs_v4 R[9], const fs_v4 a[6], fs_v4 b[6]) // turn
{
    const fs_v4 A[9] = {a[0], a[3], a[5], a[3], a[1], a[4], a[5], a[4], a[2]};
    fs_v4 T[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) T[3 * i + j] = R[3 * i] * A[j] + R[3 * i + 1] * A[3 + j] + R[3 * i + 2] * A[6 + j];
    for (int k = 0; k < 6; k++) {
        const fs_v4 *t = T + 3 * VI[k], *r = R + 3 * VJ[k];
        b[k] = t[0] * r[0] + t[1] * r[1] + t[2] * r[2];
    }
}

// The four Gauss points of an element: J^-1 F^-1, det F, F; false: turned inside out
struct Shape4 {
    fs_v4 dN[30];
    explicit Shape4(const double *d) { for (int k = 0; k < 30; k++) dN[k] = fs_v4{d[k], d[30 + k], d[60 + k], d[90 + k]}; }
    // J^-1 and the small strain (tensor shear)
    void strain(const double *jinv, const int *c, const double *u, fs_v4 ji[9], fs_v4 e[6]) const
    {
        fs_v4 R[9], H[9];
        for (int k = 0; k < 9; k++) { R[k] = all4(0.0); ji[k] = fs_v4{jinv[k], jinv[9 + k], jinv[18 + k], jinv[27 + k]}; }
        for (int a = 0; a < 10; a++) {
            const double *x = u + 3 * (size_t)c[a];
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 3; k++) R[3 * i + k] += x[i] * dN[3 * a + k];
        }
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 3; k++) H[3 * i + k] = R[3 * i] * ji[k] + R[3 * i + 1] * ji[3 + k] + R[3 * i + 2] * ji[6 + k];
        for (int k = 0; k < 6; k++) e[k] = 0.5 * (H[3 * VI[k] + VJ[k]] + H[3 * VJ[k] + VI[k]]);
    }
    // Forces at the ten nodes from J^-1 (deformed: J^-1 F^-1) and the stress times the weights
    void force(const fs_v4 Jc[9], const fs_v4 tau[6], double f[30]) const
    {
        fs_v4 q[9];
        for (int k = 0; k < 3; k++) {
            q[3 * k] = Jc[3 * k] * tau[0] + Jc[3 * k + 1] * tau[3] + Jc[3 * k + 2] * tau[5];
            q[3 * k + 1] = Jc[3 * k] * tau[3] + Jc[3 * k + 1] * tau[1] + Jc[3 * k + 2] * tau[4];
            q[3 * k + 2] = Jc[3 * k] * tau[5] + Jc[3 * k + 1] * tau[4] + Jc[3 * k + 2] * tau[2];
        }
        for (int a = 0; a < 10; a++) {
            const fs_v4 *d = dN + 3 * a;
            fs_v4 v[3];
            for (int j = 0; j < 3; j++) v[j] = d[0] * q[j] + d[1] * q[3 + j] + d[2] * q[6 + j];
            const __m256d xy = _mm256_hadd_pd((__m256d)v[0], (__m256d)v[1]);
            _mm_storeu_pd(f + 3 * a, _mm_add_pd(_mm256_castpd256_pd128(xy), _mm256_extractf128_pd(xy, 1)));
            f[3 * a + 2] = v[2][0] + v[2][1] + v[2][2] + v[2][3];
        }
    }
    bool at(const double *jinv, const int *c, const double *u, fs_v4 Jc[9], fs_v4 &J, fs_v4 F[9]) const
    {
        fs_v4 R[9], ji[9];
        for (int k = 0; k < 9; k++) { R[k] = all4(0.0); ji[k] = fs_v4{jinv[k], jinv[9 + k], jinv[18 + k], jinv[27 + k]}; }
        for (int a = 0; a < 10; a++) {
            const double *x = u + 3 * (size_t)c[a];
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 3; k++) R[3 * i + k] += x[i] * dN[3 * a + k];
        }
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 3; k++) F[3 * i + k] = R[3 * i] * ji[k] + R[3 * i + 1] * ji[3 + k] + R[3 * i + 2] * ji[6 + k] + (i == k ? 1.0 : 0.0);
        const fs_v4 A[9] = {F[4] * F[8] - F[5] * F[7], F[5] * F[6] - F[3] * F[8], F[3] * F[7] - F[4] * F[6],
                            F[2] * F[7] - F[1] * F[8], F[0] * F[8] - F[2] * F[6], F[1] * F[6] - F[0] * F[7],
                            F[1] * F[5] - F[2] * F[4], F[2] * F[3] - F[0] * F[5], F[0] * F[4] - F[1] * F[3]};
        J = F[0] * A[0] + F[1] * A[1] + F[2] * A[2];
        if (!every((v4i)(J > 1e-12) & (v4i)(J < 1e100))) return false;
        const fs_v4 Ji = 1.0 / J;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) Jc[3 * i + j] = Ji * (ji[3 * i] * A[3 * j] + ji[3 * i + 1] * A[3 * j + 1] + ji[3 * i + 2] * A[3 * j + 2]);
        return true;
    }
};

// Kirchhoff stress and, with C, the 21 stiffnesses on the deformed geometry (the law, without full less the kernel's), from F, det F and the
// pressure p with its slope dp by J. Jth: the stress-free volume, whose shape change is none, so it only scales the
// isochoric part. The spatial form of from_principal. False: an eigenvalue of b = F F' is not a positive normal number
// (sheared so far that it drowns in the rounding), whose log4 would be a finite but wrong number.
inline bool rubber4(const MatProps &mp, const fs_v4 F[9], fs_v4 J, fs_v4 Jth, fs_v4 p, fs_v4 dp, bool full, fs_v4 tau[6], fs_v4 *C)
{
    fs_v4 c[3], N[9], l[3], w1[3], w2[3][3], t[3], a[3][3];
    principal4(F, c, N);
    for (int k = 0; k < 3; k++)
        if (!every((v4i)(c[k] > 2.2250738585072014e-308) & (v4i)(c[k] < 1e300))) return false; // NaN fails both
    for (int k = 0; k < 3; k++) l[k] = 0.5 * log4(c[k]);
    const fs_v4 lm = (l[0] + l[1] + l[2]) * (1.0 / 3.0);
    for (int k = 0; k < 3; k++) l[k] -= lm;
    energy_slopes4(mp, l, w1, w2);
    for (int k = 0; k < 3; k++) { w1[k] *= Jth; for (int x = 0; x < 3; x++) w2[k][x] *= Jth; }
    const fs_v4 q = exp4(-2.0 * lm);
    if (!full) for (int k = 0; k < 3; k++) { const fs_v4 x = 2.0 * mp.C10 * q * c[k]; w1[k] -= x; w2[k][k] -= 2.0 * x; } // the kernel's law
    const double K0 = full ? 0.0 : 2.0 / mp.D1;
    const fs_v4 pt = J * (p - K0 * (J - 1.0)), dpt = J * J * (dp - K0);
    const fs_v4 m1 = (w1[0] + w1[1] + w1[2]) * (1.0 / 3.0);
    for (int x = 0; x < 3; x++) t[x] = w1[x] - m1 + pt;
    for (int k = 0; k < 6; k++) {
        const int i = VI[k], j = VJ[k];
        tau[k] = t[0] * N[i] * N[j] + t[1] * N[3 + i] * N[3 + j] + t[2] * N[6 + i] * N[6 + j];
    }
    if (!C) return true;
    fs_v4 r[3], all = all4(0.0), T[6][6], G[3];
    for (int x = 0; x < 3; x++) { r[x] = (w2[x][0] + w2[x][1] + w2[x][2]) * (1.0 / 3.0); all += r[x] * (1.0 / 3.0); }
    for (int x = 0; x < 3; x++) {
        for (int y = 0; y < 3; y++) a[x][y] = w2[x][y] - r[x] - r[y] + all + pt + dpt;
        a[x][x] -= 2.0 * t[x];
    }
    for (int k = 0; k < 3; k++) {
        const int i = VI[3 + k], j = VJ[3 + k];
        const fs_v4 d = c[i] - c[j], ad = pick((v4i)(d >= 0.0), d, -d);
        const v4i far = (v4i)(ad > 1e-6 * (c[i] + c[j]));
        G[k] = pick(far, (t[i] * c[j] - t[j] * c[i]) / pick(far, d, all4(1.0)), 0.25 * (a[i][i] + a[j][j] - a[i][j] - a[j][i]));
    }
    for (int k = 0; k < 6; k++) {
        const fs_v4 *n = N + 3 * VI[k], *m = N + 3 * VJ[k];
        for (int s = 0; s < 6; s++) {
            const int i = VI[s], j = VJ[s];
            T[k][s] = k < 3 ? n[i] * n[j] : (s < 3 ? 2.0 * n[i] * m[i] : n[i] * m[j] + n[j] * m[i]);
        }
    }
    for (int s = 0; s < 6; s++) {
        fs_v4 v[6];
        for (int x = 0; x < 3; x++) { v[x] = a[x][0] * T[0][s] + a[x][1] * T[1][s] + a[x][2] * T[2][s]; v[3 + x] = G[x] * T[3 + x][s]; }
        for (int z = 0; z <= s; z++) {
            fs_v4 x = all4(0.0);
            for (int k = 0; k < 6; k++) x += T[k][z] * v[k];
            C[UP[z][s]] = x;
        }
    }
    return true;
}
#endif

// ---------------------------------------------------------------- plasticity
// Stress and slope of hardening curves at the plastic strain p and temperature T: linear between points and between
// temperatures, held outside them
void yield_curve_value(const std::vector<Deck::Material::Curve> &cs, double p, double T, double &s, double &h)
{
    auto one = [p](const Deck::Material::Curve &c, double &s, double &h) {
        const auto &q = c.pts; // (stress, strain)
        h = 0.0;
        if (p < q.front().second) { s = q.front().first; return; }
        if (p >= q.back().second) { s = q.back().first; return; }
        size_t i = 1;
        while (p >= q[i].second) i++;
        h = (q[i].first - q[i - 1].first) / (q[i].second - q[i - 1].second);
        s = q[i - 1].first + h * (p - q[i - 1].second);
    };
    if (cs.size() == 1 || T <= cs.front().temp) { one(cs.front(), s, h); return; }
    if (T >= cs.back().temp) { one(cs.back(), s, h); return; }
    size_t i = 1;
    while (T > cs[i].temp) i++;
    const double w = (T - cs[i - 1].temp) / (cs[i].temp - cs[i - 1].temp);
    double s0, h0, s1, h1;
    one(cs[i - 1], s0, h0);
    one(cs[i], s1, h1);
    s = (1.0 - w) * s0 + w * s1;
    h = (1.0 - w) * h0 + w * h1;
}

// Radius r(p) of the yield surface and size of the back stress h(p), with their slopes
void harden(const MatProps &mp, double T, double p, double &r, double &dr, double &h, double &dh)
{
    r = dr = h = dh = 0.0;
    double s0, d;
    if (mp.hardening != Deck::Material::ISOTROPIC) {
        yield_curve_value(mp.curve, 0.0, T, s0, d);
        yield_curve_value(mp.curve, p, T, h, dh);
        h -= s0;
        r = s0;
    } else yield_curve_value(mp.curve, p, T, r, dr);
    if (mp.hardening == Deck::Material::COMBINED) yield_curve_value(mp.cyclic, p, T, r, dr);
}

// The plastic strain dp that brings the trial stress q at the accumulated strain p back to the surface; h0 = h(p).
// r, dr, h, dh: at p + dp
double return_length(const MatProps &mp, double T, double G, double q, double p, double h0, double &r, double &dr, double &h, double &dh)
{
    double dp = 0.0, lo = 0.0, hi = q / (3.0 * G);
    for (int it = 0; it < 100; it++) {
        harden(mp, T, p + dp, r, dr, h, dh);
        const double f = q - 3.0 * G * dp - (h - h0) - r;
        if (std::fabs(f) <= 1e-13 * q) break;
        (f > 0.0 ? lo : hi) = dp;
        const double slope = 3.0 * G + dr + dh, x = slope > 0.0 ? dp + f / slope : -1.0;
        const double next = x > lo && x < hi ? x : 0.5 * (lo + hi);
        if (next == dp) break;
        dp = next;
    }
    return dp;
}

// Radial return with back stress; J. C. Simo, T. J. R. Hughes, Computational Inelasticity, 3.3. e: strain less eigenstrain
// (tensor shear); ep, back, p: plastic state, updated in place. sig in tensor components, D by engineering shear strain.
// elastic: no more yielding.
void radial_return(const MatProps &mp, double T, const double e[6], double ep[6], double back[6], double &p, double sig[6], double *D, bool elastic)
{
    double C[36];
    material_matrix(mp, T, C);
    const double G = C[21], K = C[1] + 2.0 / 3.0 * G, q32 = std::sqrt(1.5);
    double xi[6], tr = 0.0, el[6], n2 = 0.0;
    for (int k = 0; k < 6; k++) el[k] = e[k] - ep[k];
    for (int k = 0; k < 3; k++) tr += el[k];
    for (int k = 0; k < 6; k++) {
        const double s = 2.0 * G * (el[k] - (k < 3 ? tr / 3.0 : 0.0));
        sig[k] = s + (k < 3 ? K * tr : 0.0);
        xi[k] = s - back[k];
        n2 += (k < 3 ? 1.0 : 2.0) * xi[k] * xi[k];
    }
    const double nrm = std::sqrt(n2), q = q32 * nrm;
    double r, dr, h0, dh;
    harden(mp, T, p, r, dr, h0, dh);
    // The band keeps a point on its surface from deciding by rounding (nl_solid.cpp): the state is kept in single precision
    double ne = 0.0, nb = 0.0;
    for (int k = 0; k < 6; k++) { ne += (k < 3 ? 1.0 : 2.0) * ep[k] * ep[k]; nb += (k < 3 ? 1.0 : 2.0) * back[k] * back[k]; }
    const double band = 1e-9 * r + 6e-8 * (q32 * (2.0 * G * std::sqrt(ne) + std::sqrt(nb)) + dr * p);
    double th = 1.0, thb = 0.0, dp = 0.0;
    if (!elastic && q > r + band) {
        double h;
        dp = return_length(mp, T, G, q, p, h0, r, dr, h, dh);
        const double db = h - h0;
        th = 1.0 - 3.0 * G * dp / q;
        thb = 1.0 / (1.0 + (dr + dh) / (3.0 * G)) - (1.0 - th);
        p += dp;
        for (int k = 0; k < 6; k++) {
            const double n = xi[k] / nrm;
            sig[k] -= 2.0 * G * q32 * dp * n;
            ep[k] += q32 * dp * n;
            back[k] += db / q32 * n;
        }
    }
    if (!D) return;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            double v = dp > 0.0 ? -2.0 * G * thb * xi[i] / nrm * xi[j] / nrm : 0.0;
            if (i < 3 && j < 3) v += K - 2.0 / 3.0 * G * th;
            if (i == j) v += i < 3 ? 2.0 * G * th : G * th;
            D[6 * i + j] = v;
        }
}

// Divided differences of 1/2 ln x at two and three points; near equal points by series
double log_dd2(double a, double b)
{
    const double r = (a - b) / (a + b), r2 = r * r;
    return (std::fabs(r) < 1e-3 ? 1.0 + r2 * (1.0 / 3.0 + r2 / 5.0) : std::atanh(r) / r) / (a + b);
}

double log_dd3(double a, double b, double c)
{
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    const double m = (a + b + c) / 3.0;
    if (c - a > 2e-3 * m) return (log_dd2(b, c) - log_dd2(a, b)) / (c - a);
    const double x = a / m - 1.0, y = b / m - 1.0, z = c / m - 1.0;
    return (-0.25 - 0.125 * 0.5 * (x * x + y * y + z * z) + 0.1 * (x * x * x + y * y * y + z * z * z) / 3.0) / (m * m);
}

// Plasticity with large deflection: the small-strain law in the logarithmic strain 1/2 ln C, with the plastic strain
// subtracted there; C. Miehe, N. Apel, M. Lambrecht, Comput. Methods Appl. Mech. Engrg. 191 (2002) 5383-5425. The
// derivatives of ln C are divided differences on the principal axes (Daleckii-Krein). e0: eigenstrain; the energy belongs to
// the stress-free volume J0 = det(I + e0), as in linear_law.
bool log_plastic(const MatProps &mp, double T, const double F[9], const double e0[6], double ep[6], double back[6], double &p, double S[6], double *D, bool elastic)
{
    double c[3], R[9], e[6] = {0}, f0[6], fe[6], fb[6], t[6], th[6];
    principal(F, c, R);
    if (!(c[0] > 0.0 && c[1] > 0.0 && c[2] > 0.0)) return false;
    double el[6];
    for (int k = 0; k < 6; k++) el[k] = k < 3 ? std::log1p(e0[k]) : e0[k] / std::sqrt((1.0 + e0[VI[k]]) * (1.0 + e0[VJ[k]]));
    turn(R, el, f0);
    turn(R, ep, fe);
    turn(R, back, fb);
    for (int k = 0; k < 3; k++) e[k] = 0.5 * std::log(c[k]);
    for (int k = 0; k < 6; k++) e[k] -= f0[k];
    double P[6], Dl[36];
    radial_return(mp, T, e, fe, fb, p, t, D ? Dl : nullptr, elastic);
    turn_back(R, fe, ep);
    turn_back(R, fb, back);
    const double A0[9] = {1.0 + e0[0], e0[3], e0[5], e0[3], 1.0 + e0[1], e0[4], e0[5], e0[4], 1.0 + e0[2]}, J0 = det3(A0);
    for (double &v : t) v *= J0;
    for (int k = 0; k < 6; k++) { P[k] = 2.0 * log_dd2(c[VI[k]], c[VJ[k]]); th[k] = P[k] * t[k]; }
    turn_back(R, th, S);
    if (!D) return true;
    double f[3][3][3];
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++)
            for (int j = i; j < 3; j++) f[i][k][j] = f[j][k][i] = log_dd3(c[i], c[k], c[j]);
    const double M[3][3] = {{t[0], t[3], t[5]}, {t[3], t[1], t[4]}, {t[5], t[4], t[2]}};
    for (int r = 0; r < 6; r++)
        for (int s = r; s < 6; s++) {
            double A[3][3] = {{0}}, B[3][3] = {{0}}, v = 0.0;
            A[VI[r]][VJ[r]] = A[VJ[r]][VI[r]] = r < 3 ? 1.0 : 0.5;
            B[VI[s]][VJ[s]] = B[VJ[s]][VI[s]] = s < 3 ? 1.0 : 0.5;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 3; k++) v += M[i][j] * f[i][k][j] * (A[i][k] * B[k][j] + B[i][k] * A[k][j]);
            D[6 * r + s] = D[6 * s + r] = J0 * P[r] * Dl[6 * r + s] * P[s] + 4.0 * v; // t has J0 already
        }
    turn_stiffness(R, D);
    return true;
}

// ---------------------------------------------------------------- linear stiffness C
// S and dS/dE of C : (strain - e0). Large deflection: S = J0 Fi [C : Ee] Fi with Fi = (I + e0)^-1, J0 = det(I + e0) and
// Ee the Green strain of F Fi, as the solid kernels have it. C is changed in place to dS/dE.
void linear_law(double C[36], bool nlgeom, const double F[9], const double H[9], const double e0[6], double S[6])
{
    double E[6];
    if (!nlgeom) {
        gp::small_strain(H, E);
        for (int k = 0; k < 6; k++) E[k] -= k < 3 ? e0[k] : 2.0 * e0[k];
    } else {
        double g[6]; // Green strain, tensor shear
        for (int k = 0; k < 6; k++) {
            const int i = VI[k], j = VJ[k];
            g[k] = 0.5 * (H[3 * i + j] + H[3 * j + i] + H[i] * H[j] + H[3 + i] * H[3 + j] + H[6 + i] * H[6 + j]);
        }
        if (std::any_of(e0, e0 + 6, [](double v) { return v != 0.0; })) {
            const double A[9] = {1.0 + e0[0], e0[3], e0[5], e0[3], 1.0 + e0[1], e0[4], e0[5], e0[4], 1.0 + e0[2]};
            const double J0 = det3(A), I[6] = {1, 1, 1, 0, 0, 0};
            double Fi[9], a[6], b[6];
            cof3(A, Fi); // A is symmetric
            for (double &v : Fi) v /= J0;
            turn(Fi, g, a);
            turn(Fi, I, b);
            for (int k = 0; k < 6; k++) E[k] = (k < 3 ? 1.0 : 2.0) * (a[k] + 0.5 * (b[k] - (k < 3 ? 1.0 : 0.0)));
            double s[6];
            for (int r = 0; r < 6; r++) { s[r] = 0.0; for (int k = 0; k < 6; k++) s[r] += J0 * C[6 * r + k] * E[k]; }
            turn(Fi, s, S);
            turn_stiffness(Fi, C);
            for (int k = 0; k < 36; k++) C[k] *= J0;
            return;
        }
        for (int k = 0; k < 6; k++) E[k] = k < 3 ? g[k] : 2.0 * g[k];
    }
    for (int r = 0; r < 6; r++) { S[r] = 0.0; for (int k = 0; k < 6; k++) S[r] += C[6 * r + k] * E[k]; }
}

inline void iso_matrix(double lam, double mu, double C[36])
{
    std::fill(C, C + 36, 0.0);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) C[6 * i + j] = lam + (i == j ? 2.0 * mu : 0.0);
        C[7 * (i + 3)] = mu;
    }
}

} // namespace

// Nearly incompressible rubber takes its pressure as a continuous field, linear between the corner nodes, with quadratic
// displacements: C. Taylor, P. Hood, Computers & Fluids 1 (1973). One pressure per element does not lock either, but its
// error only halves with the element size: a bar with two elements over its height bends 8 % too far. The pressure at a
// node follows from the volume change around it, weighted with its shape function, so it can be eliminated.
// A share of the volume stiffness, over the shear modulus, is taken at the Gauss points and stays in A: A is then a
// material like steel, which its multigrid solves best.
static constexpr double PRESSURE_SOFT = 2.0;

LawContributor::LawContributor(const Model &m, const NlSolidProblem &p) : m_(m), p_(p)
{
    fs_tet10_ref_grads4(dN_);
    slot_.assign((size_t)m.n_elems, -1);
    int n_plastic = 0;
    for (int e = 0; e < m.n_elems; e++) {
        const auto &mp = m.materials[(size_t)gp::mat_of(m, e)];
        if (mp.law == MatProps::KERNEL) continue;
        slot_[(size_t)e] = (int)els_.size();
        els_.push_back(e);
        plastic_.push_back(mp.law == MatProps::PLASTIC ? 4 * n_plastic++ : -1);
        const bool one = mp.law == MatProps::RUBBER && mp.one_pressure;
        pslot_.push_back(one ? (int)pel_.size() : -1);
        if (one) pel_.push_back((int)els_.size() - 1);
    }
    if (!n_plastic) plastic_.clear();
    state_.resize(4 * (size_t)n_plastic);
    loop_.build(m, els_);
    shared_at_.assign(els_.size(), -1);
    for (const auto &bd : loop_.bd)
        for (int i : bd)
            if (shared_at_[(size_t)i] < 0) { shared_at_[(size_t)i] = (int)shared_.size(); shared_.push_back(i); }
    if (!pel_.empty()) build_pressures();
}

// fn(i) for i in 0..n-1, on all threads when there are enough elements
template <class F> static void each_of(bool threads, size_t n, const F &fn)
{
    auto part = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) fn((size_t)i); };
    if (threads) fsspin::prange((long long)n, part);
    else part(0, (std::ptrdiff_t)n);
}

std::vector<size_t> LawContributor::lay_out(const std::vector<const std::vector<int> *> &groups)
{
    constexpr size_t NONE = (size_t)-1;
    std::vector<size_t> first, to(els_.size(), NONE);
    std::vector<int> rest;
    twin_.clear();
    size_t n = 0;
    const auto place = [&](const std::vector<int> &els) {
        for (size_t j = 0; j < els.size(); j++) {
            const size_t at = 8 * n + j;
            if (to[(size_t)els[j]] == NONE) to[(size_t)els[j]] = at;
            else twin_.push_back({at, els[j]});
        }
        n += (els.size() + 7) / 8;
    };
    for (const auto *g : groups) { first.push_back(n); place(*g); }
    for (size_t i = 0; i < to.size(); i++) if (to[i] == NONE) rest.push_back((int)i);
    place(rest);
    std::vector<float> old;
    if (n_blocks_ > 0) {
        old.resize(144 * els_.size());
        for (size_t i = 0; i < els_.size(); i++) tangent_of((int)i, &old[144 * i], 1);
    }
    std::vector<float>().swap(tan_);
    std::vector<int16_t>().swap(tan16_);
    n_blocks_ = n;
#ifdef FS_NL_HAVE_SIMD
    const char *exact = std::getenv("FS_NL_F64_STATE");
    if ((exact && exact[0] == '1') || m_.has_perturbation || m_.has_buckle) tan_.assign(1152 * n, 0.0f);
    else tan16_.assign(PACKED * n, 0);
#else
    tan_.assign(1152 * n, 0.0f);
#endif
    at_place_.swap(to);
    if (!old.empty())
        for (size_t i = 0; i < els_.size(); i++) write(at_place_[i], &old[144 * i]);
    return first;
}

void LawContributor::read(size_t at, size_t g, float *t, size_t step) const
{
    const size_t b = at / 8, l = at % 8;
    if (!tan_.empty()) {
        const float *s = &tan_[1152 * b + 288 * g + l];
        for (size_t k = 0; k < 36; k++) t[step * k] = s[8 * k];
        return;
    }
    const int16_t *q = &tan16_[PACKED * b], *x = q + HEAD + 288 * g + l;
    float s[8 * SCALES];
    std::memcpy(s, q, sizeof(s));
    for (size_t k = 0; k < 36; k++) t[step * k] = s[8 * scale_of(g, k) + l] * (float)x[8 * k];
}

void LawContributor::write(size_t at, const float t[144]) const
{
    const size_t b = at / 8, l = at % 8;
    if (!tan_.empty()) {
        float *d = &tan_[1152 * b + l];
        for (size_t k = 0; k < 144; k++) d[8 * k] = t[k];
        return;
    }
    int16_t *q = &tan16_[PACKED * b], *x = q + HEAD + l;
    float r[SCALES] = {0.0f};
#ifdef FS_NL_HAVE_SIMD
    auto abs8 = [](const float *v) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(v)); };
    auto top8 = [](__m256 v) {
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        return _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)));
    };
    __m256 first = _mm256_setzero_ps(), last = first;
    for (size_t g = 0; g < 4; g++) { // the three parts, with vectors that overlap at their ends
        const float *v = t + 36 * g;
        first = _mm256_max_ps(first, _mm256_max_ps(abs8(v), abs8(v + 1)));
        r[2 + g] = top8(_mm256_max_ps(abs8(v + 9), _mm256_max_ps(abs8(v + 17), abs8(v + 22))));
        last = _mm256_max_ps(last, _mm256_blend_ps(abs8(v + 28), _mm256_setzero_ps(), 3));
    }
    r[0] = top8(first);
    r[1] = top8(last);
#else
    for (size_t g = 0; g < 4; g++)
        for (size_t k = 0; k < 36; k++) { float &top = r[scale_of(g, k)]; top = std::max(top, std::fabs(t[36 * g + k])); }
#endif
    for (size_t p = 0; p < SCALES; p++) {
        const float s = r[p] / 32767.0f;
        std::memcpy(q + 2 * (8 * p + l), &s, sizeof(s));
        r[p] = r[p] > 1e-30f ? 32767.0f / r[p] : 0.0f;
    }
#ifdef FS_NL_HAVE_SIMD
    for (size_t g = 0; g < 4; g++) {
        alignas(32) float f[36];
        alignas(32) int32_t n[40];
        for (size_t k = 0; k < 36; k++) f[k] = r[scale_of(g, k)];
        for (size_t k : {(size_t)0, (size_t)8, (size_t)16, (size_t)24, (size_t)28}) // rounded to the nearest
            _mm256_storeu_si256((__m256i *)(n + k), _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(t + 36 * g + k), _mm256_loadu_ps(f + k))));
        for (size_t k = 0; k < 36; k++) x[288 * g + 8 * k] = (int16_t)n[k];
    }
#else
    for (size_t g = 0; g < 4; g++)
        for (size_t k = 0; k < 36; k++) {
            const float v = std::clamp(t[36 * g + k] * r[scale_of(g, k)], -32767.0f, 32767.0f);
            x[288 * g + 8 * k] = (int16_t)(v < 0.0f ? v - 0.5f : v + 0.5f);
        }
#endif
}

void LawContributor::share_tangent() const
{
    each_of(loop_.nt > 1, twin_.size(), [&](size_t j) {
        float t[144];
        tangent_of(twin_[j].second, t, 1);
        write(twin_[j].first, t);
    });
}

static inline double corner_shape(int a, int g) { return a == g ? 0.5854101966249685 : 0.1381966011250105; } // at Gauss point g

void LawContributor::build_pressures()
{
    std::map<int, std::vector<int>> number; // material -> node -> pressure
    pnode_.resize(4 * pel_.size());
    for (size_t j = 0; j < pel_.size(); j++) {
        const int e = els_[(size_t)pel_[j]], mat = gp::mat_of(m_, e);
        std::vector<int> &of = number[mat];
        if (of.empty()) of.assign((size_t)m_.n_nodes, -1);
        for (int a = 0; a < 4; a++) {
            int &q = of[(size_t)m_.tets[10 * (size_t)e + (size_t)a]];
            if (q < 0) { q = (int)vol_.size(); pmat_.push_back(mat); vol_.push_back(0.0); }
            pnode_[4 * j + (size_t)a] = q;
            for (int g = 0; g < 4; g++) vol_[(size_t)q] += corner_shape(a, g) * m_.wdet[4 * (size_t)e + (size_t)g];
        }
    }
    const size_t n = vol_.size();
    at_ptr_.assign(n + 1, 0);
    for (int q : pnode_) at_ptr_[(size_t)q + 1]++;
    for (size_t q = 0; q < n; q++) at_ptr_[q + 1] += at_ptr_[q];
    at_.resize(pnode_.size());
    std::vector<int> fill(at_ptr_.begin(), at_ptr_.end() - 1);
    for (size_t x = 0; x < pnode_.size(); x++) at_[(size_t)fill[(size_t)pnode_[x]]++] = (int)x;

    // The nodes around every pressure, found with a mark per node; blocks of pressures on their own
    const size_t blocks = std::min<size_t>(n, 4 * (size_t)std::max(1, loop_.nt));
    std::vector<std::vector<int>> part(blocks);
    std::vector<int> count(n);
    each_of(loop_.nt > 1, blocks, [&](size_t b) {
        std::vector<int> &out = part[b], seen((size_t)m_.n_nodes, -1);
        for (size_t q = n * b / blocks; q < n * (b + 1) / blocks; q++) {
            const size_t first = out.size();
            for (int x = at_ptr_[q]; x < at_ptr_[q + 1]; x++) {
                const int *c = &m_.tets[10 * (size_t)els_[(size_t)pel_[(size_t)at_[(size_t)x] / 4]]];
                for (int a = 0; a < 10; a++)
                    if (seen[(size_t)c[a]] != (int)q) { seen[(size_t)c[a]] = (int)q; out.push_back(c[a]); }
            }
            count[q] = (int)(out.size() - first);
        }
    });
    for (size_t q = 0; q < n; q++) schur_.push_back(vol_[q] / ((PRESSURE_SOFT + 4.0 / 3.0) * m_.materials[(size_t)pmat_[q]].mu));
    col_ptr_.assign((size_t)m_.n_nodes + 1, 0);
    for (const auto &p : part) for (int c : p) col_ptr_[(size_t)c + 1]++;
    for (int c = 0; c < m_.n_nodes; c++) col_ptr_[(size_t)c + 1] += col_ptr_[(size_t)c];
    col_p_.resize((size_t)col_ptr_.back());
    fill.assign(col_ptr_.begin(), col_ptr_.end() - 1);
    size_t q = 0;
    for (const auto &p : part)
        for (size_t i = 0; i < p.size(); q++)
            for (const size_t end = i + (size_t)count[q]; i < end; i++) col_p_[(size_t)fill[(size_t)p[i]]++] = (int)q; // in order at every node
    for (Vec *v : {&press_, &p_old_, &dp_, &k_rest_, &b_norm_, &gap_, &p_u_, &k_u_}) v->assign(n, 0.0);
    b_.assign(3 * col_p_.size(), 0.0f);
    k_el_.assign(els_.size(), 0.0f);
}

double LawContributor::thermal_volume(int e, int g, double load_factor) const
{
    double e0[6];
    p_.eigenstrain_at(e, g, load_factor, e0);
    return (1.0 + e0[0]) * (1.0 + e0[1]) * (1.0 + e0[2]); // rubber expands the same in all directions (model.cpp)
}

// p at a node: that of the volume v around it over the stress-free one, without the share at the Gauss points
bool LawContributor::node_pressures(const double *u, double load_factor, Vec &p, Vec *k) const
{
    const bool heat = m_.has_eigenstrain;
    Vec v(4 * pel_.size()), v0(heat ? 4 * pel_.size() : 0); // v0: stress-free
    std::atomic<bool> ok{true};
#ifdef FS_NL_HAVE_SIMD
    const Shape4 sh(dN_);
#endif
    each_of(loop_.nt > 1, pel_.size(), [&](size_t j) {
        const int e = els_[(size_t)pel_[j]];
        double wJ[4] = {0};
        for (int g = 0; heat && g < 4; g++) {
            const double w = thermal_volume(e, g, load_factor) * m_.wdet[4 * (size_t)e + (size_t)g];
            for (int a = 0; a < 4; a++) v0[4 * j + (size_t)a] += corner_shape(a, g) * w;
        }
#ifdef FS_NL_HAVE_SIMD
        if (nlgeom_) {
            fs_v4 Jc[9], J, F[9];
            if (!sh.at(&m_.jinv[36 * (size_t)e], &m_.tets[10 * (size_t)e], u, Jc, J, F)) { ok = false; return; }
            for (int g = 0; g < 4; g++) wJ[g] = J[g] * m_.wdet[4 * (size_t)e + (size_t)g];
        } else
#endif
        for (int g = 0; g < 4; g++) {
            double G[30], F[9];
            gp::grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
            gp::disp_grad(G, &m_.tets[10 * (size_t)e], u, 3, F);
            for (int q = 0; q < 9; q++) F[q] = (nlgeom_ ? F[q] : 0.0) + (q % 4 == 0 ? 1.0 : 0.0);
            const double J = det3(F);
            if (!(J > 1e-12) || !std::isfinite(J)) ok = false;
            wJ[g] = J * m_.wdet[4 * (size_t)e + (size_t)g];
        }
        for (int a = 0; a < 4; a++) {
            double s = 0.0;
            for (int g = 0; g < 4; g++) s += corner_shape(a, g) * wJ[g];
            v[4 * j + (size_t)a] = s;
        }
    });
    if (!ok) return false;
    p.resize(vol_.size());
    if (k) k->resize(vol_.size());
    each_of(loop_.nt > 1, vol_.size(), [&](size_t q) {
        const auto &mp = m_.materials[(size_t)pmat_[q]];
        double s = 0.0, s0 = heat ? 0.0 : vol_[q], x = 0.0, dx = 0.0;
        for (int i = at_ptr_[q]; i < at_ptr_[q + 1]; i++) {
            s += v[(size_t)at_[(size_t)i]];
            if (heat) s0 += v0[(size_t)at_[(size_t)i]];
        }
        rubber_volume(mp.hyp_D, s / s0, x, dx);
        p[q] = x - PRESSURE_SOFT * mp.mu * (s / s0 - 1.0);
        if (k) (*k)[q] = (dx - PRESSURE_SOFT * mp.mu) / s0;
    });
    return true;
}

void LawContributor::rows(const double *u, std::vector<float> &b) const
{
    // Per element J F^-T J0^-T times the weight at its four points; an entry sums that over the elements around its pressure
    NoInitVec<float> cw(36 * pel_.size());
#ifdef FS_NL_HAVE_SIMD
    const Shape4 sh(dN_);
#endif
    each_of(loop_.nt > 1, pel_.size(), [&](size_t j) {
        const size_t e = (size_t)els_[(size_t)pel_[j]];
        const int *c = &m_.tets[10 * e];
        const double *wd = &m_.wdet[4 * e];
        float *o = &cw[36 * j];
#ifdef FS_NL_HAVE_SIMD
        if (nlgeom_) {
            fs_v4 Jc[9], J, F[9];
            if (!sh.at(&m_.jinv[36 * e], c, u, Jc, J, F)) { std::fill(o, o + 36, 0.0f); return; }
            const fs_v4 w = J * fs_v4{wd[0], wd[1], wd[2], wd[3]};
            for (int k = 0; k < 9; k++) {
                const fs_v4 x = Jc[k] * w;
                for (int g = 0; g < 4; g++) o[4 * k + g] = (float)x[g];
            }
            return;
        }
#endif
        for (int g = 0; g < 4; g++) {
            const double *ji = &m_.jinv[36 * e + 9 * (size_t)g];
            double G[30], F[9], A[9];
            gp::grads(dN_ + 30 * g, ji, G);
            gp::disp_grad(G, c, u, 3, F);
            for (int k = 0; k < 9; k++) F[k] = (nlgeom_ ? F[k] : 0.0) + (k % 4 == 0 ? 1.0 : 0.0);
            cof3(F, A);
            for (int m = 0; m < 3; m++)
                for (int i = 0; i < 3; i++)
                    o[4 * (3 * m + i) + g] = (float)(wd[g] * (ji[3 * m] * A[3 * i] + ji[3 * m + 1] * A[3 * i + 1] + ji[3 * m + 2] * A[3 * i + 2]));
        }
    });
    // Shape function of a corner times the derivatives of the ten nodes, at the four points
    alignas(32) double sd[4][30][4];
    for (int x = 0; x < 4; x++)
        for (int k = 0; k < 30; k++)
            for (int g = 0; g < 4; g++) sd[x][k][g] = corner_shape(x, g) * dN_[30 * g + k];
    each_of(loop_.nt > 1, vol_.size(), [&](size_t q) {
        static thread_local std::vector<double> r;
        static thread_local std::vector<int> nodes, where; // where: node -> its place in nodes, -1
        r.clear();
        nodes.clear();
        if (where.size() < (size_t)m_.n_nodes) where.assign((size_t)m_.n_nodes, -1);
        for (int i = at_ptr_[q]; i < at_ptr_[q + 1]; i++) {
            const size_t x = (size_t)at_[(size_t)i];
            const float *f = &cw[36 * (x / 4)];
            const double (*d)[4] = sd[x % 4];
            const int *c = &m_.tets[10 * (size_t)els_[(size_t)pel_[x / 4]]];
#ifdef FS_NL_HAVE_SIMD
            fs_v4 w[9];
            for (int k = 0; k < 9; k++) w[k] = fs_v4{f[4 * k], f[4 * k + 1], f[4 * k + 2], f[4 * k + 3]};
#endif
            for (size_t a = 0; a < 10; a++) {
                int &at = where[(size_t)c[a]];
                if (at < 0) { at = (int)nodes.size(); nodes.push_back(c[a]); r.resize(r.size() + 3, 0.0); }
                double *y = &r[3 * (size_t)at];
                for (size_t k = 0; k < 3; k++) {
#ifdef FS_NL_HAVE_SIMD
                    const fs_v4 *da = reinterpret_cast<const fs_v4 *>(d[3 * a]);
                    const fs_v4 s = da[0] * w[k] + da[1] * w[3 + k] + da[2] * w[6 + k];
                    y[k] += s[0] + s[1] + s[2] + s[3];
#else
                    for (size_t m = 0; m < 3; m++)
                        for (size_t g = 0; g < 4; g++) y[k] += d[3 * a + m][g] * (double)f[4 * (3 * m + k) + g];
#endif
                }
            }
        }
        for (size_t i = 0; i < nodes.size(); i++) {
            const size_t c = (size_t)nodes[i];
            const int *p = col_p_.data(), *at = std::lower_bound(p + col_ptr_[c], p + col_ptr_[c + 1], (int)q);
            for (size_t k = 0; k < 3; k++) b[3 * (size_t)(at - p) + k] = (float)r[3 * i + k];
            where[c] = -1;
        }
    });
}

// v[q] = sum of fn(entry, node) over the entries of pressure q: every thread takes a part of the nodes and sums on its own
template <class F> void LawContributor::sum_rows(Vec &v, const F &fn) const
{
    const size_t n = vol_.size(), nt = (size_t)std::max(1, loop_.nt), stride = n + 8, nn = (size_t)m_.n_nodes;
    v.assign(n, 0.0);
    if (row_sums_.size() < nt * stride) row_sums_.resize(nt * stride);
    const auto part = [&](size_t t) {
        double *s = nt > 1 ? &row_sums_[t * stride] : v.data();
        if (nt > 1) std::fill(s, s + n, 0.0);
        for (size_t c = nn * t / nt; c < nn * (t + 1) / nt; c++)
            for (size_t i = (size_t)col_ptr_[c]; i < (size_t)col_ptr_[c + 1]; i++) s[col_p_[i]] += fn(i, c);
    };
    each_of(nt > 1, nt, part);
    if (nt > 1)
        for (size_t t = 0; t < nt; t++)
            for (size_t q = 0; q < n; q++) v[q] += row_sums_[t * stride + q];
}

void LawContributor::row_squares(const std::vector<float> &b, Vec &v) const
{
    sum_rows(v, [&](size_t i, size_t) { return (double)b[3 * i] * b[3 * i] + (double)b[3 * i + 1] * b[3 * i + 1] + (double)b[3 * i + 2] * b[3 * i + 2]; });
}

template <class T> void LawContributor::volume_of(const T *x, int stride, Vec &v) const
{
    sum_rows(v, [&](size_t i, size_t c) {
        const T *u = x + (size_t)stride * c;
        return (double)b_[3 * i] * u[0] + (double)b_[3 * i + 1] * u[1] + (double)b_[3 * i + 2] * u[2];
    });
}

template <class T> void LawContributor::add_rows(const std::vector<float> &b, const double *p, T *y, int stride, bool exact) const
{
    const auto add = [&](auto zero) {
        using S = decltype(zero);
        each_of(loop_.nt > 1, (size_t)m_.n_nodes, [&](size_t c) {
            S f[3] = {0};
            for (size_t i = (size_t)col_ptr_[c]; i < (size_t)col_ptr_[c + 1]; i++) {
                const S x = (S)p[col_p_[i]];
                for (size_t k = 0; k < 3; k++) f[k] += x * (S)b[3 * i + k];
            }
            for (size_t k = 0; k < 3; k++) y[(size_t)stride * c + k] += (T)f[k];
        });
    };
    if (exact) add(0.0);
    else add(0.0f); // the one of the linear solves
}

void LawContributor::begin_step(int step_idx, bool nlgeom, const std::vector<char> & /*step_fixed*/)
{
    nlgeom_ = nlgeom;
    small_ = p_.small_strain_base();
    elastic_ = p_.is_perturbation_step(step_idx);
    if (p_.from_start()) std::fill(state_.begin(), state_.end(), Plastic());
}

bool LawContributor::eval(int i, const double *u, double load_factor, bool tangent, const Plastic *old, Plastic *now, Out &o,
                          const Vec &pn, bool full) const
{
    const int e = els_[(size_t)i], *c = &m_.tets[10 * (size_t)e];
    const auto &mp = m_.materials[(size_t)gp::mat_of(m_, e)];
    double G[4][30], H[4][9], J[4] = {1, 1, 1, 1};
    for (int g = 0; g < 4; g++) {
        gp::grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G[g]);
        gp::disp_grad(G[g], c, u, 3, H[g]);
        for (int k = 0; k < 9; k++) o.F[g][k] = (nlgeom_ ? H[g][k] : 0.0) + (k % 4 == 0 ? 1.0 : 0.0);
        if (nlgeom_) J[g] = det3(o.F[g]);
        if (!(J[g] > 1e-12) || !std::isfinite(J[g])) return false;
    }
    if (mp.law == MatProps::RUBBER) {
        const int *q = mp.one_pressure ? &pnode_[4 * (size_t)pslot_[(size_t)i]] : nullptr;
        for (int g = 0; g < 4; g++) {
            double cc[3], R[9], lb[3], w1[3], w2[3][3], tau[3], a[3][3];
            principal(o.F[g], cc, R);
            // C = F'F so far sheared that an eigenvalue drowns in the rounding may come out negative: no stretch then
            for (int k = 0; k < 3; k++)
                if (!(cc[k] > 0.0) || !std::isfinite(cc[k])) return false;
            const double Ji = std::pow(J[g], -1.0 / 3.0);
            for (int k = 0; k < 3; k++) lb[k] = Ji * std::sqrt(cc[k]);
            energy_slopes(mp, lb, w1, w2);
            // The energy belongs to the elastic part of F, whose volume is J / Jth, and to the stress-free volume Jth;
            // S. C. H. Lu, K. S. Pister, Int. J. Solids Structures 11 (1975) 927-934
            const double Jth = m_.has_eigenstrain ? thermal_volume(e, g, load_factor) : 1.0, Je = J[g] / Jth;
            for (int k = 0; k < 3; k++) { w1[k] *= Jth; for (int x = 0; x < 3; x++) w2[k][x] *= Jth; }
            if (!full) for (int k = 0; k < 3; k++) { const double x = 2.0 * mp.C10 * lb[k] * lb[k]; w1[k] -= x; w2[k][k] -= 2.0 * x; } // the kernel's law
            double p = 0.0, dp = 0.0;
            if (q) {
                for (int a = 0; a < 4; a++) p += corner_shape(a, g) * pn[(size_t)q[a]];
                p += PRESSURE_SOFT * mp.mu * (Je - 1.0);
                dp = PRESSURE_SOFT * mp.mu;
            } else {
                rubber_volume(mp.hyp_D, Je, p, dp);
            }
            dp /= Jth; // by J
            double pt = J[g] * p, dpt = J[g] * J[g] * dp;
            if (!full) {
                pt -= J[g] * 2.0 / mp.D1 * (J[g] - 1.0);
                dpt -= J[g] * J[g] * 2.0 / mp.D1;
            }
            const double m1 = (w1[0] + w1[1] + w1[2]) / 3.0;
            double r[3], all = 0.0;
            for (int x = 0; x < 3; x++) { r[x] = (w2[x][0] + w2[x][1] + w2[x][2]) / 3.0; all += r[x] / 3.0; }
            for (int x = 0; x < 3; x++) {
                tau[x] = w1[x] - m1 + pt;
                for (int y = 0; y < 3; y++) a[x][y] = w2[x][y] - r[x] - r[y] + all + pt + dpt;
            }
            from_principal(cc, R, tau, a, o.S[g], tangent ? o.D[g] : nullptr);
        }
        return true;
    }
    for (int g = 0; g < 4; g++) {
        double e0[6], C[36], sb[6];
        p_.eigenstrain_at(e, g, load_factor, e0);
        const double T = p_.temperature_at(4 * (size_t)e + (size_t)g, load_factor);
        if (mp.law == MatProps::ELASTIC) {
            double Ci[36];
            global_stiffness(m_, e, g, T, C);
            iso_matrix(mp.lam, mp.mu, Ci);
            if (!full) for (int k = 0; k < 36; k++) C[k] -= Ci[k];
            linear_law(C, nlgeom_ && !small_, o.F[g], H[g], e0, o.S[g]);
            if (tangent) std::copy(C, C + 36, o.D[g]);
            continue;
        }
        PlasticOf<double> s(old[g]);
        if (nlgeom_ && !small_) {
            if (!log_plastic(mp, T, o.F[g], e0, s.ep, s.back, s.p, o.S[g], tangent ? o.D[g] : nullptr, elastic_)) return false;
        } else {
            double x[6];
            for (int k = 0; k < 6; k++) x[k] = 0.5 * (H[g][3 * VI[k] + VJ[k]] + H[g][3 * VJ[k] + VI[k]]) - e0[k];
            radial_return(mp, T, x, s.ep, s.back, s.p, o.S[g], tangent ? o.D[g] : nullptr, elastic_);
        }
        if (now) now[g] = Plastic(s);
        if (full) continue;
        iso_matrix(mp.lam, mp.mu, C);
        linear_law(C, nlgeom_ && !small_, o.F[g], H[g], e0, sb);
        for (int k = 0; k < 6; k++) o.S[g][k] -= sb[k];
        if (tangent) for (int k = 0; k < 36; k++) o.D[g][k] -= C[k];
    }
    return true;
}

#ifdef FS_NL_HAVE_SIMD
bool LawContributor::four_points(int i) const
{
    const auto law = m_.materials[(size_t)gp::mat_of(m_, els_[(size_t)i])].law;
    return nlgeom_ && (law == MatProps::RUBBER || (law == MatProps::ELASTIC && !small_));
}

bool LawContributor::small_plastic(int i) const { return !nlgeom_ && !plastic_.empty() && plastic_[(size_t)i] >= 0; }

// eval for plasticity with small deflection: J^-1, and stress and stiffness times the weights; radial_return of four
// points, with the hardening curves read point by point. now: the plastic states after it
template <class S> void LawContributor::plastic_points(int i, const S &sh, const double *u, double load_factor, Plastic *now, fs_v4 *Jc, fs_v4 *tau, fs_v4 *C) const
{
    const size_t e = (size_t)els_[(size_t)i];
    const auto &mp = m_.materials[(size_t)gp::mat_of(m_, (int)e)];
    const Plastic *old = &state_[(size_t)plastic_[(size_t)i]];
    fs_v4 x[6], ep[6], back[6], p;
    sh.strain(&m_.jinv[36 * e], &m_.tets[10 * e], u, Jc, x);
    if (m_.has_eigenstrain)
        for (int g = 0; g < 4; g++) {
            double e0[6];
            p_.eigenstrain_at((int)e, g, load_factor, e0);
            for (int k = 0; k < 6; k++) x[k][g] -= e0[k];
        }
    for (int k = 0; k < 6; k++) {
        ep[k] = fs_v4{old[0].ep[k], old[1].ep[k], old[2].ep[k], old[3].ep[k]};
        back[k] = fs_v4{old[0].back[k], old[1].back[k], old[2].back[k], old[3].back[k]};
    }
    p = fs_v4{old[0].p, old[1].p, old[2].p, old[3].p};
    double T[4];
    fs_v4 G, K, r, dr, h0, dh;
    for (int g = 0; g < 4; g++) {
        T[g] = p_.temperature_at(4 * e + (size_t)g, load_factor);
        if (g == 0 || (mp.elastic.size() > 1 && T[g] != T[g - 1])) {
            double c[36];
            material_matrix(mp, T[g], c);
            G[g] = c[21];
            K[g] = c[1] + 2.0 / 3.0 * c[21];
        } else { G[g] = G[g - 1]; K[g] = K[g - 1]; }
        double a[4];
        harden(mp, T[g], p[g], a[0], a[1], a[2], a[3]);
        r[g] = a[0]; dr[g] = a[1]; h0[g] = a[2]; dh[g] = a[3];
    }
    const double q32 = std::sqrt(1.5);
    fs_v4 el[6], xi[6], s[6];
    for (int k = 0; k < 6; k++) el[k] = x[k] - ep[k];
    const fs_v4 tr = el[0] + el[1] + el[2], G2 = 2.0 * G;
    fs_v4 n2 = all4(0.0), ne = n2, nb = n2;
    for (int k = 0; k < 6; k++) {
        const double w = k < 3 ? 1.0 : 2.0;
        s[k] = G2 * (k < 3 ? el[k] - tr * (1.0 / 3.0) : el[k]);
        xi[k] = s[k] - back[k];
        if (k < 3) s[k] += K * tr;
        n2 += w * xi[k] * xi[k];
        ne += w * ep[k] * ep[k];
        nb += w * back[k] * back[k];
    }
    const fs_v4 nrm = root(n2), q = q32 * nrm;
    const fs_v4 band = 1e-9 * r + 6e-8 * (q32 * (G2 * root(ne) + root(nb)) + dr * p); // see radial_return
    const v4i over = (v4i)(q > r + band);
    fs_v4 th = all4(1.0), nn = all4(0.0); // nn: 2 G thb / |xi|^2
    if (!elastic_ && (over[0] | over[1] | over[2] | over[3])) {
        fs_v4 a = nn, db = nn, dp = nn; // a: length of the plastic strain over |xi|
        for (int g = 0; g < 4; g++) {
            if (!over[g]) continue;
            double a0, a1, a2, a3;
            const double G3 = 3.0 * G[g], d = return_length(mp, T[g], G[g], q[g], p[g], h0[g], a0, a1, a2, a3);
            dp[g] = d;
            th[g] = 1.0 - G3 * d / q[g];
            a[g] = q32 * d / nrm[g];
            db[g] = (a2 - h0[g]) / (q32 * nrm[g]);
            if (d > 0.0) nn[g] = 2.0 * G[g] * (1.0 / (1.0 + (a1 + a3) / G3) - (1.0 - th[g])) / n2[g];
        }
        for (int k = 0; k < 6; k++) s[k] -= G2 * a * xi[k];
        if (now) {
            p += dp;
            for (int k = 0; k < 6; k++) { ep[k] += a * xi[k]; back[k] += db * xi[k]; }
        }
    }
    if (now)
        for (int g = 0; g < 4; g++) {
            for (int k = 0; k < 6; k++) { now[g].ep[k] = (float)ep[k][g]; now[g].back[k] = (float)back[k][g]; }
            now[g].p = (float)p[g];
        }
    if (!tau) return;
    const double lam = full_ ? 0.0 : mp.lam, mu = full_ ? 0.0 : mp.mu; // the kernel's law
    const fs_v4 w = {m_.wdet[4 * e], m_.wdet[4 * e + 1], m_.wdet[4 * e + 2], m_.wdet[4 * e + 3]}, tx = lam * (x[0] + x[1] + x[2]);
    for (int k = 0; k < 6; k++) tau[k] = w * (s[k] - 2.0 * mu * x[k] - (k < 3 ? tx : all4(0.0)));
    if (!C) return;
    const fs_v4 off = w * (K - 2.0 / 3.0 * G * th - lam), shear = w * (G * th - mu);
    nn *= w;
    for (int j = 0; j < 6; j++)
        for (int k = j; k < 6; k++) {
            fs_v4 v = -nn * xi[j] * xi[k];
            if (k < 3) v += off;
            if (j == k) v += j < 3 ? 2.0 * shear : shear;
            C[UP[j][k]] = v;
        }
}

// eval for *ELASTIC with large deflection, returned as from rubber_points. With the material axes R, N = R Fi and M = N F'
// (Fi: see linear_law) the strain in the material axes is (N C N' - I) / 2, and both turns of the stiffness, to the
// global axes and to the deformed geometry, are one with M.
template <class S> bool LawContributor::elastic_points(int i, const S &sh, const double *u, double load_factor, fs_v4 *Jc, fs_v4 *tau, fs_v4 *C) const
{
    const int e = els_[(size_t)i];
    const auto &mp = m_.materials[(size_t)gp::mat_of(m_, e)];
    fs_v4 J, F[9], N[9], C0[36], e0[6];
    if (!sh.at(&m_.jinv[36 * (size_t)e], &m_.tets[10 * (size_t)e], u, Jc, J, F)) return false;
    const int oi = m_.elem_orient.empty() ? -1 : m_.elem_orient[(size_t)e];
    const bool turning = oi >= 0 && m_.orientations[(size_t)oi].cylindrical;
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, c[36];
    bool strained = false;
    for (int g = 0; g < 4; g++) {
        if (g == 0 || turning) material_axes(m_, e, g, R);
        for (int k = 0; k < 9; k++) N[k][g] = R[k];
        if (g == 0 || mp.elastic.size() > 1) {
            material_matrix(mp, p_.temperature_at(4 * (size_t)e + (size_t)g, load_factor), c);
            if (!full_) {
                double ci[36];
                iso_matrix(mp.lam, mp.mu, ci); // the same in all axes
                for (int k = 0; k < 36; k++) c[k] -= ci[k];
            }
        }
        for (int k = 0; k < 36; k++) C0[k][g] = c[k];
        double x[6];
        p_.eigenstrain_at(e, g, load_factor, x);
        for (int k = 0; k < 6; k++) { e0[k][g] = x[k]; strained = strained || x[k] != 0.0; }
    }
    fs_v4 G[6], E[6], s[6], M[9], Mt[9], w = {m_.wdet[4 * (size_t)e], m_.wdet[4 * (size_t)e + 1], m_.wdet[4 * (size_t)e + 2], m_.wdet[4 * (size_t)e + 3]};
    fs_v4 H[9];
    for (int k = 0; k < 9; k++) H[k] = F[k] - (k % 4 == 0 ? 1.0 : 0.0);
    for (int k = 0; k < 6; k++) {
        const int a = VI[k], b = VJ[k];
        G[k] = 0.5 * (H[3 * a + b] + H[3 * b + a] + H[a] * H[b] + H[3 + a] * H[3 + b] + H[6 + a] * H[6 + b]);
    }
    if (strained) {
        const fs_v4 a = 1.0 + e0[0], b = 1.0 + e0[1], d = 1.0 + e0[2], x = e0[3], y = e0[4], z = e0[5];
        const fs_v4 A[6] = {b * d - y * y, a * d - z * z, a * b - x * x, y * z - x * d, x * z - a * y, x * y - b * z}; // cofactors
        const fs_v4 J0 = a * A[0] + x * A[3] + z * A[5], q = 1.0 / J0;
        const fs_v4 Fi[9] = {q * A[0], q * A[3], q * A[5], q * A[3], q * A[1], q * A[4], q * A[5], q * A[4], q * A[2]};
        fs_v4 T[9];
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 3; k++) T[3 * r + k] = N[3 * r] * Fi[k] + N[3 * r + 1] * Fi[3 + k] + N[3 * r + 2] * Fi[6 + k];
        for (int k = 0; k < 9; k++) N[k] = T[k];
        w *= J0;
    }
    turn4(N, G, E);
    if (strained)
        for (int k = 0; k < 6; k++) {
            const fs_v4 *n = N + 3 * VI[k], *m = N + 3 * VJ[k];
            E[k] += 0.5 * (n[0] * m[0] + n[1] * m[1] + n[2] * m[2] - (k < 3 ? 1.0 : 0.0));
        }
    for (int r = 0; r < 6; r++)
        s[r] = w * (C0[6 * r] * E[0] + C0[6 * r + 1] * E[1] + C0[6 * r + 2] * E[2] +
                    2.0 * (C0[6 * r + 3] * E[3] + C0[6 * r + 4] * E[4] + C0[6 * r + 5] * E[5]));
    for (int r = 0; r < 3; r++)
        for (int k = 0; k < 3; k++) Mt[3 * k + r] = M[3 * r + k] = N[3 * r] * F[3 * k] + N[3 * r + 1] * F[3 * k + 1] + N[3 * r + 2] * F[3 * k + 2];
    turn4(Mt, s, tau);
    if (!C) return true;
    fs_v4 Q[6][6], CQ[6][6]; // as turn_stiffness
    for (int r = 0; r < 6; r++) {
        const fs_v4 *n = M + 3 * VI[r], *m = M + 3 * VJ[r];
        for (int k = 0; k < 3; k++) {
            const int a = VI[3 + k], b = VJ[3 + k];
            Q[r][k] = r < 3 ? n[k] * m[k] : 2.0 * n[k] * m[k];
            Q[r][3 + k] = r < 3 ? n[a] * m[b] : n[a] * m[b] + n[b] * m[a];
        }
    }
    for (int r = 0; r < 6; r++)
        for (int k = 0; k < 6; k++) {
            fs_v4 v = C0[6 * r] * Q[0][k];
            for (int j = 1; j < 6; j++) v += C0[6 * r + j] * Q[j][k];
            CQ[r][k] = w * v;
        }
    for (int r = 0; r < 6; r++)
        for (int k = r; k < 6; k++) {
            fs_v4 v = Q[0][r] * CQ[0][k];
            for (int j = 1; j < 6; j++) v += Q[j][r] * CQ[j][k];
            C[UP[r][k]] = v;
        }
    return true;
}

// eval for rubber with large deflection, on the deformed geometry: J^-1 F^-1, and stress and stiffness times the weights
template <class S> bool LawContributor::rubber_points(int i, const S &sh, const double *u, double load_factor, const Vec &pn, fs_v4 *Jc, fs_v4 *tau, fs_v4 *C) const
{
    const size_t e = (size_t)els_[(size_t)i];
    const auto &mp = m_.materials[(size_t)gp::mat_of(m_, (int)e)];
    fs_v4 J, F[9], p, dp;
    if (!sh.at(&m_.jinv[36 * e], &m_.tets[10 * e], u, Jc, J, F)) return false;
    fs_v4 Jth = all4(1.0);
    if (m_.has_eigenstrain) for (int g = 0; g < 4; g++) Jth[g] = thermal_volume((int)e, g, load_factor);
    const fs_v4 Je = J / Jth;
    if (mp.one_pressure) {
        const int *q = &pnode_[4 * (size_t)pslot_[(size_t)i]];
        const double x[4] = {pn[(size_t)q[0]], pn[(size_t)q[1]], pn[(size_t)q[2]], pn[(size_t)q[3]]};
        const double s = 0.1381966011250105 * (x[0] + x[1] + x[2] + x[3]), d = 0.5854101966249685 - 0.1381966011250105;
        p = fs_v4{s + d * x[0], s + d * x[1], s + d * x[2], s + d * x[3]} + PRESSURE_SOFT * mp.mu * (Je - 1.0);
        dp = all4(PRESSURE_SOFT * mp.mu);
    } else {
        rubber_volume4(mp.hyp_D, Je, p, dp);
    }
    if (!rubber4(mp, F, J, Jth, p, dp / Jth, full_, tau, C)) return false;
    const double *wd = &m_.wdet[4 * e];
    const fs_v4 w = {wd[0], wd[1], wd[2], wd[3]};
    for (int k = 0; k < 6; k++) tau[k] *= w;
    if (C) for (int k = 0; k < 21; k++) C[k] *= w;
    return true;
}
#endif

bool LawContributor::eval_force(const Vec &u_nodes, double load_factor, Vec &f_int_nodes, Vec & /*f_ext_nodes*/)
{
    std::atomic<bool> ok{true};
    if (!vol_.empty() && !node_pressures(u_nodes.data(), load_factor, p_u_, &k_u_)) return false;
    u_res_.clear();
    if (hold_) { b_u_.resize(b_.size()); rows(u_nodes.data(), b_u_); u_res_ = u_nodes; }
#ifdef FS_NL_HAVE_SIMD
    const Shape4 sh(dN_);
#endif
    const auto force = [&](int i, double *f) { // of element els_[i]
            const int k = plastic_.empty() ? -1 : plastic_[(size_t)i], e = els_[(size_t)i];
#ifdef FS_NL_HAVE_SIMD
            if (small_plastic(i)) {
                fs_v4 Jc[9], tau[6];
                plastic_points(i, sh, u_nodes.data(), load_factor, nullptr, Jc, tau, nullptr);
                sh.force(Jc, tau, f);
                double all = 0.0;
                for (int j = 0; j < 30; j++) all += f[j];
                if (!std::isfinite(all)) ok = false;
                return;
            }
            if (four_points(i)) {
                fs_v4 Jc[9], tau[6];
                const bool rubber = m_.materials[(size_t)gp::mat_of(m_, e)].law == MatProps::RUBBER;
                if (!(rubber ? rubber_points(i, sh, u_nodes.data(), load_factor, p_u_, Jc, tau, nullptr)
                             : elastic_points(i, sh, u_nodes.data(), load_factor, Jc, tau, nullptr))) { ok = false; return; }
                for (int k = 0; k < 3; k++) {
                    const fs_v4 q[3] = {Jc[3 * k] * tau[0] + Jc[3 * k + 1] * tau[3] + Jc[3 * k + 2] * tau[5],
                                        Jc[3 * k] * tau[3] + Jc[3 * k + 1] * tau[1] + Jc[3 * k + 2] * tau[4],
                                        Jc[3 * k] * tau[5] + Jc[3 * k + 1] * tau[4] + Jc[3 * k + 2] * tau[2]};
                    for (int a = 0; a < 10; a++)
                        for (int j = 0; j < 3; j++) {
                            const fs_v4 x = sh.dN[3 * a + k] * q[j];
                            f[3 * a + j] = (k ? f[3 * a + j] : 0.0) + x[0] + x[1] + x[2] + x[3];
                        }
                }
                return;
            }
#endif
            Out o;
            std::fill(f, f + 30, 0.0);
            if (!eval(i, u_nodes.data(), load_factor, false, k < 0 ? nullptr : &state_[(size_t)k], nullptr, o, p_u_, full_)) { ok = false; return; }
            for (int g = 0; g < 4; g++) {
                double G[30], P[9] = {0};
                gp::grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
                gp::add_AS(o.F[g], o.S[g], P);
                gp::add_force_P(G, m_.wdet[4 * (size_t)e + (size_t)g], P, f);
            }
    };
    // An element with nodes of two threads is computed once, before; its forces wait until both have added them
    NoInitVec<double> fe(30 * shared_.size());
    each_of(loop_.nt > 1, shared_.size(), [&](size_t j) { force(shared_[j], &fe[30 * j]); });
    if (!ok) return false;
    double *y = f_int_nodes.data();
    loop_.each([&](int i, int lo, int hi) {
        const int j = shared_at_[(size_t)i];
        double f[30];
        if (j < 0) { force(i, f); if (!ok.load(std::memory_order_relaxed)) return; }
        gp::scatter(&m_.tets[10 * (size_t)els_[(size_t)i]], lo, hi, j < 0 ? f : &fe[30 * (size_t)j], 3, y);
    });
    if (ok && !plastic_.empty()) { u_new_ = u_nodes; load_new_ = load_factor; new_ = true; }
    return ok;
}

void LawContributor::commit()
{
    if (hold_) p_old_ = p_u_;
    if (!new_) return;
    new_ = false;
#ifdef FS_NL_HAVE_SIMD
    const Shape4 sh(dN_);
#endif
    each_of(loop_.nt > 1, els_.size(), [&](size_t i) {
        if (plastic_[i] < 0) return;
        Plastic now[4], *st = &state_[(size_t)plastic_[i]];
#ifdef FS_NL_HAVE_SIMD
        if (small_plastic((int)i)) {
            fs_v4 Jc[9];
            plastic_points((int)i, sh, u_new_.data(), load_new_, now, Jc, nullptr, nullptr);
            std::copy(now, now + 4, st);
            return;
        }
#endif
        Out o;
        if (eval((int)i, u_new_.data(), load_new_, false, st, now, o, p_u_, true)) std::copy(now, now + 4, st);
    });
}

// The tangent on the deformed geometry, as FS_NL_GEN_SPATIAL_APPLY_BODY reads it: J^-1 F^-1, w B'DB, w F S F', with
// E = B e from the strain e on the deformed geometry (engineering shear) to the Green strain
static void spatial_tangent(bool nlgeom, const double *F, const double *S, const double *D, const double *ji, double w, float *t)
{
    double Ds[6][6];
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) Ds[r][c] = 0.5 * w * (D[6 * r + c] + D[6 * c + r]);
    if (!nlgeom) {
        for (int k = 0; k < 9; k++) t[k] = (float)ji[k];
        for (int r = 0; r < 6; r++)
            for (int c = r; c < 6; c++) t[9 + UP[r][c]] = (float)Ds[r][c];
        for (int k = 0; k < 6; k++) t[30 + k] = 0.0f;
        return;
    }
    double A[9], B[6][6], DB[6][6];
    cof3(F, A);
    const double Ji = 1.0 / det3(F);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) t[3 * i + j] = (float)(Ji * (ji[3 * i] * A[3 * j] + ji[3 * i + 1] * A[3 * j + 1] + ji[3 * i + 2] * A[3 * j + 2]));
    for (int r = 0; r < 6; r++) {
        const int i = VI[r], j = VJ[r];
        const double f = r < 3 ? 1.0 : 2.0;
        for (int s = 0; s < 6; s++) {
            const int k = 3 * VI[s], l = 3 * VJ[s];
            B[r][s] = f * (s < 3 ? F[k + i] * F[k + j] : 0.5 * (F[k + i] * F[l + j] + F[l + i] * F[k + j]));
        }
    }
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) {
            double v = 0.0;
            for (int k = 0; k < 6; k++) v += Ds[r][k] * B[k][c];
            DB[r][c] = v;
        }
    for (int r = 0; r < 6; r++) {
        double tau = 0.0;
        for (int k = 0; k < 6; k++) tau += B[k][r] * S[k];
        t[30 + r] = (float)(w * tau);
        for (int c = r; c < 6; c++) {
            double v = 0.0;
            for (int k = 0; k < 6; k++) v += B[k][r] * DB[k][c];
            t[9 + UP[r][c]] = (float)v;
        }
    }
}

void LawContributor::update_tangent(const Vec &u_nodes, double load_factor)
{
    if (n_blocks_ == 0) lay_out({}); // no kernel reads it in groups
    Vec p, k_p;
    if (!vol_.empty() && node_pressures(u_nodes.data(), load_factor, p, &k_p)) {
        if (hold_ && u_res_ == u_nodes) { // those of the last residual: one copy serves both until the next residual
            if (!b_u_.empty()) { b_.swap(b_u_); std::vector<float>().swap(b_u_); }
        } else {
            if (b_u_.empty() && !u_res_.empty()) { b_u_.resize(b_.size()); b_.swap(b_u_); }
            rows(u_nodes.data(), b_);
        }
        held_ = hold_;
        row_squares(b_, b_norm_);
        each_of(loop_.nt > 1, vol_.size(), [&](size_t q) {
            k_rest_[q] = std::max(k_p[q], 1e-6 / schur_[q]);
            gap_[q] = p[q] - press_[q];
            b_norm_[q] = std::sqrt(b_norm_[q]);
        });
        for (size_t j = 0; j < pel_.size(); j++) {
            const double *w = &m_.wdet[4 * (size_t)els_[(size_t)pel_[j]]];
            double k = 0.0;
            for (size_t a = 0; a < 4; a++) { const size_t q = (size_t)pnode_[4 * j + a]; k += 0.25 * k_rest_[q] * vol_[q]; }
            k_el_[(size_t)pel_[j]] = held_ ? 0.0f : (float)(k / (w[0] + w[1] + w[2] + w[3]));
        }
        if (hold_) p = press_;
    }
#ifdef FS_NL_HAVE_SIMD
    const Shape4 sh(dN_);
#endif
    auto part = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t i = lo; i < hi; i++) {
            const int k = plastic_.empty() ? -1 : plastic_[(size_t)i];
            Out o;
            if (pslot_[(size_t)i] >= 0 && p.empty()) continue;
#ifdef FS_NL_HAVE_SIMD
            if (small_plastic((int)i)) {
                fs_v4 v[36], tau[6];
                plastic_points((int)i, sh, u_nodes.data(), load_factor, nullptr, v, tau, v + 9);
                for (int j = 30; j < 36; j++) v[j] = all4(0.0); // no stress stiffness
                float t[144];
                for (int j = 0; j < 36; j += 4) {
                    __m128 a[4];
                    for (int l = 0; l < 4; l++) a[l] = _mm256_cvtpd_ps((__m256d)v[j + l]);
                    _MM_TRANSPOSE4_PS(a[0], a[1], a[2], a[3]);
                    for (int g = 0; g < 4; g++) _mm_storeu_ps(t + 36 * g + j, a[g]);
                }
                write(at_place_[(size_t)i], t);
                continue;
            }
            if (four_points((int)i)) {
                fs_v4 Jc[9], tau[6], C[21];
                const bool rubber = m_.materials[(size_t)gp::mat_of(m_, els_[(size_t)i])].law == MatProps::RUBBER;
                if (!(rubber ? rubber_points((int)i, sh, u_nodes.data(), load_factor, p, Jc, tau, C)
                             : elastic_points((int)i, sh, u_nodes.data(), load_factor, Jc, tau, C))) continue;
                float t[144];
                for (int g = 0; g < 4; g++) {
                    float *d = t + 36 * g;
                    for (int j = 0; j < 9; j++) d[j] = (float)Jc[j][g];
                    for (int j = 0; j < 21; j++) d[9 + j] = (float)C[j][g];
                    for (int j = 0; j < 6; j++) d[30 + j] = (float)tau[j][g];
                }
                write(at_place_[(size_t)i], t);
                continue;
            }
#endif
            if (!eval((int)i, u_nodes.data(), load_factor, true, k < 0 ? nullptr : &state_[(size_t)k], nullptr, o, p, full_)) continue; // keeps the last one
            const size_t e = (size_t)els_[(size_t)i];
            float t[144];
            for (size_t g = 0; g < 4; g++) spatial_tangent(nlgeom_, o.F[g], o.S[g], o.D[g], &m_.jinv[36 * e + 9 * g], m_.wdet[4 * e + g], t + 36 * g);
            write(at_place_[(size_t)i], t);
        }
    };
    if (loop_.nt > 1) fsspin::prange((long long)els_.size(), part);
    else part(0, (std::ptrdiff_t)els_.size());
}

void LawContributor::volume(const double *u, Vec &v) const { volume_of(u, 3, v); }

// f += B'p with B of the last tangent, or of the last residual; that one and exact in 64 bits
void LawContributor::pressure_force(const double *p, Vec &f_nodes, bool residual_b, bool exact) const
{
    add_rows(residual_b ? residual_rows() : b_, p, f_nodes.data(), 3, residual_b || exact);
}

void LawContributor::set_pressure_step(const double * /*du*/, const Vec &p) { dp_ = p; }

double LawContributor::pressure_mismatch(double alpha, Vec &gap) const
{
    gap.resize(press_.size());
    Vec part;
    row_squares(residual_rows(), part);
    each_of(loop_.nt > 1, press_.size(), [&](size_t j) {
        gap[j] = p_u_[j] - press_[j] - alpha * dp_[j];
        const double e = gap[j] / (std::max(k_u_[j], 1.0 / schur_[j]) * schur_[j]); // the pressure this volume error makes in A
        part[j] *= e * e;
    });
    return std::sqrt(std::accumulate(part.begin(), part.end(), 0.0));
}

void LawContributor::hold_pressures(bool on) { hold_ = on; }

template <class T> void LawContributor::apply(const T *x, T *y, int stride) const
{
    loop_.each([&](int i, int lo, int hi) {
        const int e = els_[(size_t)i], *c = &m_.tets[10 * (size_t)e];
        T f[30] = {0};
        for (int g = 0; g < 4; g++) {
            float t[36];
            point(i, g, t);
            double ji[9];
            for (int k = 0; k < 9; k++) ji[k] = t[k];
            T G[30], H[9], ep[6], s[6], tau[6], P[9] = {0};
            gp::grads(dN_ + 30 * g, ji, G);
            gp::disp_grad(G, c, x, stride, H);
            gp::small_strain(H, ep);
            gp::mul_sym(t + 9, ep, s);
            for (int k = 0; k < 6; k++) tau[k] = (T)t[30 + k];
            gp::add_AS(H, tau, P);
            for (int k = 0; k < 6; k++) { P[3 * VI[k] + VJ[k]] += s[k]; if (k > 2) P[3 * VJ[k] + VI[k]] += s[k]; }
            gp::add_force_P(G, (T)1, P, f);
        }
        gp::scatter(c, lo, hi, f, stride, y);
    });
    apply_volume(x, y, stride);
}

template <class T> void LawContributor::apply_volume(const T *x, T *y, int stride) const
{
    if (!has_volume_part()) return;
    Vec v;
    volume_of(x, stride, v);
    for (size_t q = 0; q < v.size(); q++) v[q] *= k_rest_[q];
    add_rows(b_, v.data(), y, stride, false);
}

void LawContributor::apply_tangent(const Vec & /*u_nodes*/, double /*load_factor*/, const Vec &du_nodes, Vec &y_nodes) const
{
    apply(du_nodes.data(), y_nodes.data(), 3);
}

void LawContributor::apply_rest(const double *x, double *y) const { apply_volume(x, y, 3); }

bool LawContributor::apply_tangent_f32_4(const float *u4, float *f4) const
{
#ifdef FS_NL_HAVE_SIMD
    apply_volume(u4, f4, 4); // the rest is in the groups of the solid's kernels
#else
    apply(u4, f4, 4);
#endif
    return true;
}

void LawContributor::add_diag3(const Vec & /*u_nodes*/, double /*load_factor*/, Vec &diag3_nodes) const
{
#ifdef FS_NL_HAVE_SIMD
    const Shape4 sh(dN_);
    loop_.each([&](int i, int lo, int hi) {
        const int *n = &m_.tets[10 * (size_t)els_[(size_t)i]];
        float t[144];
        tangent_of(i, t, 1);
        fs_v4 q[36];
        for (int k = 0; k < 36; k++) q[k] = fs_v4{t[k], t[36 + k], t[72 + k], t[108 + k]};
        const fs_v4 *c = q + 9, *s = q + 30;
        for (int a = 0; a < 10; a++) {
            if (n[a] < lo || n[a] >= hi) continue;
            const fs_v4 *dN = sh.dN + 3 * a;
            fs_v4 g[3], S[3][6]; // S: w c B of the three directions, which add_block3 multiplies with B'
            for (int k = 0; k < 3; k++) g[k] = dN[0] * q[k] + dN[1] * q[3 + k] + dN[2] * q[6 + k];
            for (int k = 0; k < 6; k++) {
                const int *u = UP[k];
                S[0][k] = c[u[0]] * g[0] + c[u[3]] * g[1] + c[u[5]] * g[2];
                S[1][k] = c[u[3]] * g[0] + c[u[1]] * g[1] + c[u[4]] * g[2];
                S[2][k] = c[u[5]] * g[0] + c[u[4]] * g[1] + c[u[2]] * g[2];
            }
            const fs_v4 geo = g[0] * (s[0] * g[0] + s[3] * g[1] + s[5] * g[2]) + g[1] * (s[3] * g[0] + s[1] * g[1] + s[4] * g[2]) +
                              g[2] * (s[5] * g[0] + s[4] * g[1] + s[2] * g[2]);
            const fs_v4 k6[6] = {g[0] * S[0][0] + g[1] * S[0][3] + g[2] * S[0][5] + geo, g[0] * S[1][3] + g[1] * S[1][1] + g[2] * S[1][4] + geo,
                                 g[0] * S[2][5] + g[1] * S[2][4] + g[2] * S[2][2] + geo, g[0] * S[1][0] + g[1] * S[1][3] + g[2] * S[1][5],
                                 g[0] * S[2][3] + g[1] * S[2][1] + g[2] * S[2][4], g[0] * S[2][0] + g[1] * S[2][3] + g[2] * S[2][5]};
            double *d = &diag3_nodes[6 * (size_t)n[a]];
            for (int k = 0; k < 6; k++) d[k] += k6[k][0] + k6[k][1] + k6[k][2] + k6[k][3];
        }
    });
#else
    loop_.each([&](int i, int lo, int hi) {
        const int e = els_[(size_t)i], *c = &m_.tets[10 * (size_t)e];
        double K[10][9] = {{0}};
        for (int g = 0; g < 4; g++) {
            float t[36];
            point(i, g, t);
            double G[30], ji[9], tau[6];
            for (int k = 0; k < 9; k++) ji[k] = t[k];
            for (int k = 0; k < 6; k++) tau[k] = t[30 + k];
            gp::grads(dN_ + 30 * g, ji, G);
            for (int a = 0; a < 10; a++)
                if (c[a] >= lo && c[a] < hi)
                    gp::add_block3(t + 9, nullptr, tau, G + 3 * a, G + 3 * a, 1.0, K[a]);
        }
        for (int a = 0; a < 10; a++) {
            if (c[a] < lo || c[a] >= hi) continue;
            double *d = &diag3_nodes[6 * (size_t)c[a]];
            d[0] += K[a][0]; d[1] += K[a][4]; d[2] += K[a][8]; d[3] += K[a][1]; d[4] += K[a][5]; d[5] += K[a][2];
        }
    });
#endif
    if (vol_.empty() || held_) return;
    each_of(loop_.nt > 1, (size_t)m_.n_nodes, [&](size_t c) {
        double *d = &diag3_nodes[6 * c];
        for (size_t i = (size_t)col_ptr_[c]; i < (size_t)col_ptr_[c + 1]; i++) {
            const float *b = &b_[3 * i];
            const double k = k_rest_[(size_t)col_p_[i]];
            d[0] += k * b[0] * b[0]; d[1] += k * b[1] * b[1]; d[2] += k * b[2] * b[2];
            d[3] += k * b[0] * b[1]; d[4] += k * b[1] * b[2]; d[5] += k * b[0] * b[2];
        }
    });
}

void LawContributor::add_diag(const Vec &u_nodes, double load_factor, Vec &diag_nodes) const
{
    Vec d(2 * diag_nodes.size(), 0.0);
    add_diag3(u_nodes, load_factor, d);
    for (size_t k = 0; k < diag_nodes.size(); k++) diag_nodes[k] += d[6 * (k / 3) + k % 3];
}

void LawContributor::assemble_coarse(const Coarse &co, bool spd_fallback, const std::function<void(int, int, const double *)> &add_block) const
{
    if (spd_fallback) return; // the kernel's part alone is positive definite, with this part it need not be
    const Model &mc = co.mc;
    // The volume stiffness between nodes of different elements is not in the pattern: one volume change per element instead
    NoInitVec<double> Ks(std::min<size_t>(els_.size(), 4096) * 144);
    for (size_t i0 = 0; i0 < els_.size(); i0 += 4096) {
        const size_t nb = std::min<size_t>(4096, els_.size() - i0);
        each_of(loop_.nt > 1, nb, [&](size_t at) {
            const size_t i = i0 + at;
            double K[16][9] = {{0}}, b[12] = {0};
            for (size_t g = 0; g < 4; g++) {
                float t[36];
                point((int)i, (int)g, t);
                double G[12], ji[9], c[21];
                for (int k = 0; k < 9; k++) ji[k] = t[k];
                for (int k = 0; k < 21; k++) c[k] = t[9 + k];
                const double t0 = t[30], t1 = t[31], t2 = t[32], t3 = t[33], t4 = t[34], t5 = t[35];
                gp::grads4(ji, G);
                for (int q = 0; q < 4; q++) {
                    const double *gq = G + 3 * q;
                    double s[3][6];
                    for (int k = 0; k < 6; k++) {
                        const double cx = c[UP[k][0]], cy = c[UP[k][1]], cz = c[UP[k][2]], cxy = c[UP[k][3]], cyz = c[UP[k][4]], czx = c[UP[k][5]];
                        s[0][k] = cx * gq[0] + cxy * gq[1] + czx * gq[2];
                        s[1][k] = cxy * gq[0] + cy * gq[1] + cyz * gq[2];
                        s[2][k] = czx * gq[0] + cyz * gq[1] + cz * gq[2];
                    }
                    const double v0 = t0 * gq[0] + t3 * gq[1] + t5 * gq[2], v1 = t3 * gq[0] + t1 * gq[1] + t4 * gq[2], v2 = t5 * gq[0] + t4 * gq[1] + t2 * gq[2];
                    for (int a = 0; a <= q; a++) {
                        const double *ga = G + 3 * a;
                        double *k = K[4 * a + q];
                        const double geo = ga[0] * v0 + ga[1] * v1 + ga[2] * v2;
                        for (int j = 0; j < 3; j++) {
                            k[j] += ga[0] * s[j][0] + ga[1] * s[j][3] + ga[2] * s[j][5];
                            k[3 + j] += ga[0] * s[j][3] + ga[1] * s[j][1] + ga[2] * s[j][4];
                            k[6 + j] += ga[0] * s[j][5] + ga[1] * s[j][4] + ga[2] * s[j][2];
                            k[4 * j] += geo;
                        }
                    }
                }
                if (vol_.empty()) continue;
                const double wJ = 1.0 / (24.0 * det3(ji)); // the four points weigh 1/24 of the reference tetrahedron each
                for (int k = 0; k < 12; k++) b[k] += wJ * G[k];
            }
            for (int a = 0; a < 4; a++)
                for (int q = 0; q < a; q++)
                    for (int k = 0; k < 9; k++) K[4 * a + q][k] = K[4 * q + a][3 * (k % 3) + k / 3];
            if (!vol_.empty() && k_el_[i] != 0.0f)
                for (int a = 0; a < 4; a++)
                    for (int q = 0; q < 4; q++)
                        for (int k = 0; k < 9; k++) K[4 * a + q][k] += (double)k_el_[i] * b[3 * a + k / 3] * b[3 * q + k % 3];
            std::copy(&K[0][0], &K[0][0] + 144, &Ks[144 * at]);
        });
        for (size_t at = 0; at < nb; at++)
            gp::add_coarse(mc, &mc.tets[4 * (size_t)els_[i0 + at]], reinterpret_cast<const double(*)[9]>(&Ks[144 * at]), add_block); // coarse element e is fine element e
    }
}

void LawContributor::add_stress(int e, const double *u_nodes, bool perturbation, double gp_s[24], double load_factor) const
{
    const int i = slot_[(size_t)e];
    if (i < 0) return;
    const int k = plastic_.empty() ? -1 : plastic_[(size_t)i];
    Out o;
    if (perturbation) { // the displacements are increments: the stiffness about the unloaded state, as in the kernels
        const auto &mp = m_.materials[(size_t)gp::mat_of(m_, e)];
        if (mp.elastic.empty()) return;
        for (int g = 0; g < 4; g++) {
            double G[30], H[9], C[36], Ci[36], S[6];
            const double e0[6] = {0}, I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            gp::grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
            gp::disp_grad(G, &m_.tets[10 * (size_t)e], u_nodes, 3, H);
            global_stiffness(m_, e, g, p_.temperature_at(4 * (size_t)e + (size_t)g, load_factor), C);
            iso_matrix(mp.lam, mp.mu, Ci);
            for (int j = 0; j < 36; j++) C[j] -= Ci[j];
            linear_law(C, false, I, H, e0, S);
            for (int j = 0; j < 6; j++) gp_s[6 * g + j] += S[j];
        }
        return;
    }
    if (!eval(i, u_nodes, load_factor, false, k < 0 ? nullptr : &state_[(size_t)k], nullptr, o, p_stress_, false)) return;
    for (int g = 0; g < 4; g++) {
        double s[6];
        turn(o.F[g], o.S[g], s); // F S F'
        const double J = det3(o.F[g]);
        for (int j = 0; j < 6; j++) gp_s[6 * g + j] += s[j] / J;
    }
}

void LawContributor::start_load_stress(const double *ub, const double *u)
{
    if (vol_.empty()) return;
    Vec k;
    if (!node_pressures(ub, 1.0, p_load_, &k)) return;
    dp_load_.assign(vol_.size(), 0.0);
    for (size_t j = 0; j < pel_.size(); j++) {
        const size_t e = (size_t)els_[(size_t)pel_[j]];
        for (int g = 0; g < 4; g++) {
            double G[30], F[9], H[9], A[9], dv = 0.0; // dv = cof F : grad u
            gp::grads(dN_ + 30 * g, &m_.jinv[36 * e + 9 * (size_t)g], G);
            gp::disp_grad(G, &m_.tets[10 * e], ub, 3, F);
            gp::disp_grad(G, &m_.tets[10 * e], u, 3, H);
            for (int q = 0; q < 9; q += 4) F[q] += 1.0;
            cof3(F, A);
            for (int q = 0; q < 9; q++) dv += A[q] * H[q];
            for (int a = 0; a < 4; a++) dp_load_[(size_t)pnode_[4 * j + (size_t)a]] += corner_shape(a, g) * dv * m_.wdet[4 * e + (size_t)g];
        }
    }
    for (size_t q = 0; q < dp_load_.size(); q++) dp_load_[q] *= k[q];
}

void LawContributor::load_stress(int e, const double *ub, const double *u, double gp_s[24]) const
{
    const int i = slot_[(size_t)e], k = plastic_.empty() ? -1 : plastic_[(size_t)i];
    const Vec rest(ub ? 0 : 3 * (size_t)m_.n_nodes, 0.0);
    Out o;
    std::fill(gp_s, gp_s + 24, 0.0);
    if (!eval(i, ub ? ub : rest.data(), 1.0, true, k < 0 ? nullptr : &state_[(size_t)k], nullptr, o, p_load_, true)) return;
    for (int g = 0; g < 4; g++) {
        double G[30], H[9], E[6], *s = gp_s + 6 * g;
        gp::grads(dN_ + 30 * g, &m_.jinv[36 * (size_t)e + 9 * (size_t)g], G);
        gp::disp_grad(G, &m_.tets[10 * (size_t)e], u, 3, H);
        gp::green_change(o.F[g], H, E);
        for (int r = 0; r < 6; r++)
            for (int c = 0; c < 6; c++) s[r] += o.D[g][6 * r + c] * E[c];
        if (pslot_[(size_t)i] < 0) continue;
        // J dp C^-1
        const double *F = o.F[g], J = det3(F);
        const int *q = &pnode_[4 * (size_t)pslot_[(size_t)i]];
        double A[9], dp = 0.0;
        cof3(F, A);
        for (int a = 0; a < 4; a++) dp += corner_shape(a, g) * dp_load_[(size_t)q[a]];
        for (int r = 0; r < 6; r++) {
            const int x = VI[r], y = VJ[r];
            s[r] += dp / J * (A[x] * A[y] + A[3 + x] * A[3 + y] + A[6 + x] * A[6 + y]);
        }
    }
}

double LawContributor::eq_plastic(int e, int g) const
{
    const int i = slot_[(size_t)e];
    return i < 0 || plastic_.empty() || plastic_[(size_t)i] < 0 ? 0.0 : state_[(size_t)(plastic_[(size_t)i] + g)].p;
}

void LawContributor::add_elem_tangent(int e, double *ke) const
{
    const int i = slot_[(size_t)e];
    if (i < 0) return;
    for (int g = 0; g < 4; g++) {
        float t[36]; // spatial, times the weight (spatial_tangent)
        point(i, g, t);
        double ji[9], G[30], tau[6];
        for (int k = 0; k < 9; k++) ji[k] = t[k];
        for (int k = 0; k < 6; k++) tau[k] = t[30 + k];
        gp::grads(dN_ + 30 * g, ji, G);
        gp::add_ke(t + 9, nullptr, tau, G, 1.0, ke);
    }
}

void LawContributor::node_tangent(int e, int a, double K[10][9]) const
{
    const int i = slot_[(size_t)e];
    double x[9][10] = {};
    if (i >= 0)
        for (int g = 0; g < 4; g++) {
            float t[36];
            point(i, g, t);
            double ji[9], G[30], q[3][10], c[21];
            for (int k = 0; k < 9; k++) ji[k] = t[k];
            for (int k = 0; k < 21; k++) c[k] = t[9 + k];
            gp::grads(dN_ + 30 * g, ji, G);
            for (int b = 0; b < 10; b++) for (int k = 0; k < 3; k++) q[k][b] = G[3 * b + k];
            const double g0 = G[3 * a], g1 = G[3 * a + 1], g2 = G[3 * a + 2];
            double s[3][6]; // B_a' C
            for (int k = 0; k < 6; k++) {
                const double cx = c[UP[k][0]], cy = c[UP[k][1]], cz = c[UP[k][2]], cxy = c[UP[k][3]], cyz = c[UP[k][4]], czx = c[UP[k][5]];
                s[0][k] = cx * g0 + cxy * g1 + czx * g2;
                s[1][k] = cxy * g0 + cy * g1 + cyz * g2;
                s[2][k] = czx * g0 + cyz * g1 + cz * g2;
            }
            const double v0 = t[30] * g0 + t[33] * g1 + t[35] * g2, v1 = t[33] * g0 + t[31] * g1 + t[34] * g2, v2 = t[35] * g0 + t[34] * g1 + t[32] * g2;
            for (int r = 0; r < 3; r++) {
                static const int L[3][3] = {{0, 3, 5}, {3, 1, 4}, {5, 4, 2}};
                for (int j = 0; j < 3; j++) {
                    const double geo = r == j ? 1.0 : 0.0;
                    const double p0 = s[r][L[j][0]] + geo * v0, p1 = s[r][L[j][1]] + geo * v1, p2 = s[r][L[j][2]] + geo * v2;
                    double *to = x[3 * r + j];
                    for (int b = 0; b < 10; b++) to[b] += p0 * q[0][b] + p1 * q[1][b] + p2 * q[2][b];
                }
            }
        }
    for (int b = 0; b < 10; b++) for (int k = 0; k < 9; k++) K[b][k] = x[k][b];
}

} // namespace fs
