// J2 plasticity with isotropic hardening: the yield curve, and the return of small-strain points. The return is written once for
// one point (double) and for four at a time (j2_v4), so both have the same formulas. The curve is looked up point by point:
// a point never depends on the three beside it.
#pragma once
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace fs {

using YieldCurve = std::vector<std::pair<double, double>>; // (yield stress, equivalent plastic strain)

inline double eval_hardening_sy(const YieldCurve &tbl, double ep)
{
    const size_t n = tbl.size();
    if (n == 0) return 1e300;
    if (n == 1 || ep <= tbl[0].second) return tbl[0].first;
    if (ep >= tbl[n - 1].second) return tbl[n - 1].first;
    for (size_t k = 0; k + 1 < n; k++) {
        if (ep <= tbl[k + 1].second) {
            const double de = tbl[k + 1].second - tbl[k].second;
            if (de <= 0.0) return tbl[k + 1].first;
            return tbl[k].first + ((ep - tbl[k].second) / de) * (tbl[k + 1].first - tbl[k].first);
        }
    }
    return tbl[n - 1].first;
}

// Exact piecewise-linear J2 radial-return solver for:
//   snorm - 2 * mu_bar * dg - sqrt(2/3) * c_J * sy(ep_n + sqrt(2/3) * dg) = 0
inline bool solve_j2_return(const YieldCurve &tbl, double ep_n,
                            double snorm, double mu_bar, double c_J,
                            double &dg_out, double &sy_out, double &H_out)
{
    static constexpr double SQRT23 = 0.81649658092772603273; // sqrt(2/3)
    static constexpr double SQRT32 = 1.22474487139158904910; // sqrt(3/2)
    const size_t n = tbl.size();
    if (n == 0 || !(mu_bar > 0.0)) return false;
    if (ep_n < tbl[0].second) {
        const double dg_hi = SQRT32 * (tbl[0].second - ep_n);
        if (snorm - 2.0 * mu_bar * dg_hi - SQRT23 * c_J * tbl[0].first <= 0.0) {
            double dg = (snorm - SQRT23 * c_J * tbl[0].first) / (2.0 * mu_bar);
            if (!std::isfinite(dg)) return false;
            dg = std::max(dg, 0.0); // the caller saw f_tr > 0: a negative dg here is round-off on the yield surface
            dg_out = dg; sy_out = tbl[0].first; H_out = 0.0;
            return true;
        }
    }
    for (size_t k = 0; k + 1 < n; k++) {
        const double e0 = tbl[k].second, e1 = tbl[k + 1].second;
        if (ep_n >= e1) continue;
        const double de = e1 - e0;
        if (de <= 0.0) continue;
        const double s0 = tbl[k].first, s1 = tbl[k + 1].first;
        const double dg_hi = SQRT32 * (e1 - ep_n);
        const double g_hi = snorm - 2.0 * mu_bar * dg_hi - SQRT23 * c_J * s1;
        if (g_hi <= 0.0) {
            const double H = (s1 - s0) / de;
            const double denom = 2.0 * mu_bar + (2.0 / 3.0) * c_J * H;
            if (!(denom > 1e-12 * mu_bar)) return false;
            const double sy_at_n = s0 + H * (ep_n - e0);
            double dg = (snorm - SQRT23 * c_J * sy_at_n) / denom;
            if (!std::isfinite(dg)) return false;
            dg = std::max(dg, 0.0); // the caller saw f_tr > 0: a negative dg here is round-off on the yield surface
            dg_out = dg;
            sy_out = sy_at_n + H * SQRT23 * dg;
            H_out = H;
            return true;
        }
    }
    const double s_last = tbl[n - 1].first;
    double dg = (snorm - SQRT23 * c_J * s_last) / (2.0 * mu_bar);
    if (!std::isfinite(dg)) return false;
    dg = std::max(dg, 0.0);
    dg_out = dg;
    sy_out = s_last;
    H_out = 0.0;
    return true;
}

// A point that yielded in the last committed increment sits on its yield surface to rounding. Without a load change its
// trial value is +-1e-13 of the yield stress, and the sign would choose between the elastic and the plastic tangent for
// the first Newton iteration: a coin toss per point that depends on the number of threads. Inside this band the point
// is elastic, so every increment starts from the unloading tangent and yields again only when it is really loaded.
// The history is kept in single precision (GpHist), so the band also takes in what its rounding can do to the trial stress
// and to the yield stress: HIST_EPS of each stored number.
static constexpr double YIELD_BAND = 1e-9;
static constexpr double HIST_EPS = 6e-8;

#ifdef __GNUC__
typedef double j2_v4 __attribute__((vector_size(32)));
typedef decltype(j2_v4{} > j2_v4{}) j2_m4;
inline double j2_get(const j2_v4 &v, int l) { return v[l]; }
inline void j2_set(j2_v4 &v, int l, double x) { v[l] = x; }
inline bool j2_on(const j2_m4 &m, int l) { return m[l] != 0; }
inline j2_v4 j2_sel(const j2_m4 &m, const j2_v4 &a, const j2_v4 &b) { return m ? a : b; }
#ifdef __AVX2__
inline bool j2_any(const j2_m4 &m) { return _mm256_movemask_pd((__m256d)m) != 0; }
inline j2_v4 j2_sqrt(const j2_v4 &v) { return (j2_v4)_mm256_sqrt_pd((__m256d)v); }
#else
inline bool j2_any(const j2_m4 &m) { return m[0] || m[1] || m[2] || m[3]; }
inline j2_v4 j2_sqrt(const j2_v4 &v) { return j2_v4{std::sqrt(v[0]), std::sqrt(v[1]), std::sqrt(v[2]), std::sqrt(v[3])}; }
#endif
#endif
inline double j2_get(double v, int) { return v; }
inline void j2_set(double &v, int, double x) { v = x; }
inline bool j2_on(bool m, int) { return m; }
inline bool j2_any(bool m) { return m; }
inline double j2_sel(bool m, double a, double b) { return m ? a : b; }
inline double j2_sqrt(double v) { return std::sqrt(v); }

template <class V> inline V j2_dot(const V a[6], const V b[6]) // symmetric tensors xx yy zz xy yz zx
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + 2.0 * (a[3] * b[3] + a[4] * b[4] + a[5] * b[5]);
}

// Stress, history and tangent of a small-strain point: C = lam I x I + 2 mu I4 - cn n x n. A point without the plastic tangent
// (active) has the elastic lam and mu, and zeros in cn and n.
template <class V> struct J2Point {
    V S[6], eps_p[6], eq_p;
    V n[6], lam, mu, cn;
    decltype(V{} > V{}) active;
};

// H: displacement gradient by rows. curve: the yield curve of each point, null: elastic.
// elastic: no more yielding, whatever the stress. loading: a point this near its yield stress has the plastic tangent, for dg = 0.
template <class V>
inline bool j2_return_small(const V &lam, const V &mu, const YieldCurve *const *curve, const V H[9], const V eps_p[6], const V &eq_p,
                            bool elastic, bool loading, J2Point<V> &o)
{
    constexpr double SQRT23 = 0.81649658092772603273;
    constexpr double ON_SURFACE = 1e-5;
    constexpr int NL = (int)(sizeof(V) / sizeof(double));
    const V zero = V{}, one = zero + 1.0;
    const V K = lam + (2.0 / 3.0) * mu, mu2 = 2.0 * mu;
    const V ee[6] = {H[0] - eps_p[0], H[4] - eps_p[1], H[8] - eps_p[2],
                     0.5 * (H[1] + H[3]) - eps_p[3], 0.5 * (H[5] + H[7]) - eps_p[4], 0.5 * (H[2] + H[6]) - eps_p[5]};
    const V tr = ee[0] + ee[1] + ee[2], tr3 = tr / 3.0, p = K * tr;
    const V s_tr[6] = {mu2 * (ee[0] - tr3), mu2 * (ee[1] - tr3), mu2 * (ee[2] - tr3), mu2 * ee[3], mu2 * ee[4], mu2 * ee[5]};
    const V snorm = j2_sqrt(j2_dot(s_tr, s_tr));
    V sy_n = zero;
    for (int l = 0; l < NL; l++) j2_set(sy_n, l, curve[l] ? eval_hardening_sy(*curve[l], j2_get(eq_p, l)) : 1e300);
    const V f_tr = snorm - SQRT23 * sy_n;
    const V rounding = HIST_EPS * (mu2 * j2_sqrt(j2_dot(eps_p, eps_p)) + sy_n);
    const auto yields = (f_tr > YIELD_BAND * sy_n) & (snorm > zero) & (f_tr > rounding);
    const auto at_yield = f_tr >= -ON_SURFACE * sy_n;

    V dg = zero, slope = zero, act = zero;
    if ((!elastic && j2_any(yields)) || (loading && j2_any(at_yield))) {
        for (int l = 0; l < NL; l++) {
            const bool y = !elastic && j2_on(yields, l);
            if (!y && !(loading && j2_on(at_yield, l))) continue;
            double d = 0.0, sy = 0.0, h = 0.0;
            const double sn = j2_get(snorm, l);
            if (!curve[l] || !solve_j2_return(*curve[l], j2_get(eq_p, l), y ? sn : std::max(sn, SQRT23 * j2_get(sy_n, l)), j2_get(mu, l), 1.0, d, sy, h)) {
                if (y) return false;
                continue;
            }
            j2_set(act, l, 1.0);
            j2_set(slope, l, h);
            if (y) j2_set(dg, l, d);
        }
    }
    o.active = act > zero;
    const V inv_sn = one / j2_sel(o.active, snorm, one);
    const V beta = mu2 * dg * inv_sn, s_fac = one - beta;
    const V alpha = mu2 / (mu2 + (2.0 / 3.0) * slope);
    for (int k = 0; k < 6; k++) {
        o.n[k] = j2_sel(o.active, s_tr[k] * inv_sn, zero);
        o.S[k] = k < 3 ? p + s_fac * s_tr[k] : s_fac * s_tr[k];
        o.eps_p[k] = eps_p[k] + dg * o.n[k];
    }
    o.eq_p = eq_p + SQRT23 * dg;
    o.mu = mu * s_fac;
    o.lam = j2_sel(o.active, K - (2.0 / 3.0) * o.mu, lam);
    o.cn = j2_sel(o.active, mu2 * (alpha - beta), zero);
    return true;
}

// The same, but the strain goes from H0 to H in a straight line and the return follows it in pieces, so that the plastic
// strain goes with the stress on the way and not only with the one at the end. The tangent is that of the exact path:
// strain added across the stress decays with exp(-x), x = 2 mu dg / |s|; the yielding part of the way is spread over it.
constexpr int J2_PIECES = 10;
template <class V>
inline bool j2_return_path(const V &lam, const V &mu, const YieldCurve *const *curve, const V H[9], const V H0[9], const V eps_p[6],
                           const V &eq_p, bool elastic, bool loading, J2Point<V> &o)
{
    constexpr double SQRT23 = 0.81649658092772603273;
    constexpr int NL = (int)(sizeof(V) / sizeof(double));
    if (!j2_return_small<V>(lam, mu, curve, H, eps_p, eq_p, elastic, loading, o)) return false;
    bool any = false;
    for (int l = 0; l < NL; l++) any = any || j2_get(o.eq_p, l) > j2_get(eq_p, l);
    if (!any) return true; // the way to a point inside the yield surface stays inside
    V ep[6], eq = eq_p, yielding = V{};
    for (int k = 0; k < 6; k++) ep[k] = eps_p[k];
    for (int i = 1; i <= J2_PIECES; i++) {
        const double t = (double)i / J2_PIECES;
        V Hi[9];
        for (int k = 0; k < 9; k++) Hi[k] = i == J2_PIECES ? H[k] : H0[k] + t * (H[k] - H0[k]);
        if (!j2_return_small<V>(lam, mu, curve, Hi, ep, eq, elastic, loading, o)) return false;
        for (int l = 0; l < NL; l++)
            if (j2_get(o.eq_p, l) > j2_get(eq, l)) j2_set(yielding, l, j2_get(yielding, l) + 1.0 / J2_PIECES);
        for (int k = 0; k < 6; k++) ep[k] = o.eps_p[k];
        eq = o.eq_p;
    }
    const V tr3 = (o.S[0] + o.S[1] + o.S[2]) / 3.0;
    const V s[6] = {o.S[0] - tr3, o.S[1] - tr3, o.S[2] - tr3, o.S[3], o.S[4], o.S[5]};
    const V s2 = j2_dot(s, s);
    for (int l = 0; l < NL; l++) {
        const double dg = (j2_get(o.eq_p, l) - j2_get(eq_p, l)) / SQRT23, m = j2_get(mu, l);
        if (!(dg > 0.0) || !j2_on(o.active, l) || !(j2_get(s2, l) > 0.0)) continue;
        const double x = 2.0 * m * dg / std::sqrt(j2_get(s2, l)), decay = std::exp(-x), part = std::min(1.0, j2_get(yielding, l));
        const double along = 2.0 * j2_get(o.mu, l) - j2_get(o.cn, l); // 2 mu (1 - alpha), the stiffness along the stress
        const double across = std::max(m * (part * (x > 1e-6 ? (1.0 - decay) / x : 1.0) + (1.0 - part) * decay), 0.5 * along);
        j2_set(o.mu, l, across);
        j2_set(o.lam, l, j2_get(lam, l) + (2.0 / 3.0) * (m - across));
        j2_set(o.cn, l, 2.0 * across - along);
    }
    return true;
}

} // namespace fs
