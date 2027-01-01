// General Krylov linear solvers: Right-Preconditioned FGMRES(m), Preconditioned MINRES,
// and Eisenstat-Walker inexact Newton forcing terms.
#include "krylov.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <omp.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace fs {
namespace {

#ifdef __AVX2__
inline double hsum256_pd(__m256d v)
{
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}
#endif

inline double k_now_sec()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void vec_scale(Vec &v, double s)
{
    const std::ptrdiff_t n = (std::ptrdiff_t)v.size();
    double *p = v.data();
    if (fsspin::threads() > 1 && n >= 8192) {
        auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) p[i] *= s; };
        fsspin::prange(n, g);
        return;
    }
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++) p[i] *= s;
}

inline void vec_sub(const Vec &a, const Vec &b, Vec &out) // out = a - b
{
    const std::ptrdiff_t n = (std::ptrdiff_t)a.size();
    out.resize((size_t)n);
    const double *pa = a.data(), *pb = b.data();
    double *po = out.data();
    if (fsspin::threads() > 1 && n >= 8192) {
        auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) po[i] = pa[i] - pb[i]; };
        fsspin::prange(n, g);
        return;
    }
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++) po[i] = pa[i] - pb[i];
}

inline void vec_scale_copy(const Vec &src, double s, Vec &dst)
{
    const std::ptrdiff_t n = (std::ptrdiff_t)src.size();
    dst.resize((size_t)n);
    const double *ps = src.data();
    double *pd = dst.data();
    if (fsspin::threads() > 1 && n >= 8192) {
        auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) pd[i] = s * ps[i]; };
        fsspin::prange(n, g);
        return;
    }
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++) pd[i] = s * ps[i];
}

// f(lo, hi, part): [0, n) in slabs that start at multiples of 256 (whole blocks of KeptVec)
template <class F> inline void in_slabs(std::ptrdiff_t n, int parts, F &f)
{
    const std::ptrdiff_t nb = (n + 255) / 256;
    auto g = [&](int t) { f(256 * (nb * t / parts), std::min(n, 256 * (nb * (t + 1) / parts)), t); };
    if (parts > 1) fsspin::pfor(parts, g);
    else g(0);
}

// v *= s, and a copy of the result; back: v = the copy
inline void vec_scale_keep(Vec &v, double s, KeptVec &kept, bool small, bool back, int parts)
{
    const std::ptrdiff_t n = (std::ptrdiff_t)v.size();
    kept.size(n, small);
    double *p = v.data();
    auto g = [&](std::ptrdiff_t lo, std::ptrdiff_t hi, int) {
        float buf[256];
        for (std::ptrdiff_t b0 = lo; b0 < hi; b0 += 256) {
            const std::ptrdiff_t b1 = std::min(b0 + 256, hi);
            if (s != 1.0) for (std::ptrdiff_t i = b0; i < b1; i++) p[i] *= s;
            kept.put(p, b0, b1);
            if (!back) continue;
            const float *k = kept.get(b0, b1, buf);
            for (std::ptrdiff_t i = b0; i < b1; i++) p[i] = k[i - b0];
        }
    };
    in_slabs(n, parts, g);
}

} // namespace

void KeptVec::size(std::ptrdiff_t n, bool small)
{
    if (small) {
        NoInitVec<float>().swap(f);
        q.resize((size_t)n);
        scale.resize((size_t)((n + BLOCK - 1) / BLOCK));
    } else {
        NoInitVec<int16_t>().swap(q);
        NoInitVec<float>().swap(scale);
        f.resize((size_t)n);
    }
}

void KeptVec::put(const double *v, std::ptrdiff_t lo, std::ptrdiff_t hi)
{
    if (q.empty()) {
        for (std::ptrdiff_t i = lo; i < hi; i++) f[(size_t)i] = (float)v[i];
        return;
    }
    for (std::ptrdiff_t b0 = lo; b0 < hi; b0 += BLOCK) {
        const std::ptrdiff_t b1 = std::min(b0 + BLOCK, hi);
        double top = 0.0;
        for (std::ptrdiff_t i = b0; i < b1; i++) { const double a = std::fabs(v[i]); top = a > top ? a : top; }
        const bool some = top > 1e-30;
        const double r = some ? 32767.0 / top : 0.0;
        scale[(size_t)(b0 / BLOCK)] = some ? (float)(top / 32767.0) : 0.0f;
        int16_t *out = &q[(size_t)b0];
        for (std::ptrdiff_t i = 0; i < b1 - b0; i++) {
            const double a = v[b0 + i] * r;
            out[i] = (int16_t)(int)(a < 0.0 ? a - 0.5 : a + 0.5);
        }
    }
}

const float *KeptVec::get(std::ptrdiff_t lo, std::ptrdiff_t hi, float *buf) const
{
    if (q.empty()) return f.data() + lo;
    for (std::ptrdiff_t b0 = lo; b0 < hi; b0 += BLOCK) {
        const std::ptrdiff_t m = std::min(BLOCK, hi - b0);
        const int16_t *in = &q[(size_t)b0];
        float *out = buf + (b0 - lo);
        const float s = scale[(size_t)(b0 / BLOCK)];
        std::ptrdiff_t i = 0;
#ifdef __AVX2__
        const __m256 s8 = _mm256_set1_ps(s);
        for (; i + 7 < m; i += 8)
            _mm256_storeu_ps(out + i, _mm256_mul_ps(s8, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(in + i))))));
#endif
        for (; i < m; i++) out[i] = s * (float)in[i];
    }
    return buf;
}

// The start residual r = b - A x (w: scratch), its norm rn and the norm bn that it is measured against. true: res is final.
static bool start(const LinOp &A, const Vec &b, Vec &x, Vec &r, Vec &w, const KrylovOpts &opt, KrylovWorkspace *ws, KrylovResult &res, double &rn, double &bn)
{
    if (!opt.use_initial_guess || x.size() != b.size()) {
        x.assign(b.size(), 0.0);
        std::copy(b.begin(), b.end(), r.begin());
    } else {
        const bool prof = ws && ws->profile;
        const double t0 = prof ? k_now_sec() : 0.0;
        A.apply(x, w);
        if (prof) ws->t_A += k_now_sec() - t0;
        vec_sub(b, w, r);
    }
    rn = blas::norm(r);
    res.final_res = rn;
    if (!std::isfinite(rn)) {
        res.breakdown = true;
        res.note = "non-finite initial residual";
        return true;
    }
    bn = opt.ref_norm > 0.0 ? opt.ref_norm : blas::norm(b);
    if (bn == 0.0) {
        if (rn == 0.0) { res.converged = true; res.rel_res = 0.0; return true; }
        bn = rn;
    }
    res.rel_res = rn / bn;
    res.converged = res.rel_res <= opt.tol;
    return res.converged;
}

// a'b, on the spinning team with AVX2
static double fast_dot(bool use_spin, const Vec &a, const Vec &b)
{
    if (!use_spin) return blas::dot(a, b);
    return fsspin::preduce_sum((std::ptrdiff_t)a.size(), [ap = a.data(), bp = b.data()](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        double s0 = 0.0;
        std::ptrdiff_t i = lo;
#ifdef __AVX2__
        __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
        for (; i + 7 < hi; i += 8) {
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap + i), _mm256_loadu_pd(bp + i), acc0);
            acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(ap + i + 4), _mm256_loadu_pd(bp + i + 4), acc1);
        }
        s0 = hsum256_pd(_mm256_add_pd(acc0, acc1));
#endif
        for (; i < hi; i++) s0 += ap[i] * bp[i];
        return s0;
    });
}

// x += al * d, r -= al * Ad in one pass; returns r'r
static double xr_update(bool use_spin, std::ptrdiff_t nn, double al, const double *dp, const double *adp, double *xp, double *rp)
{
    double rr = 0.0;
    if (use_spin) {
        rr = fsspin::preduce_sum(nn, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            double s = 0.0;
            std::ptrdiff_t i = lo;
#ifdef __AVX2__
            const __m256d va = _mm256_set1_pd(al);
            const __m256d vna = _mm256_set1_pd(-al);
            __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
            for (; i + 7 < hi; i += 8) {
                const __m256d d0 = _mm256_loadu_pd(dp + i), d1 = _mm256_loadu_pd(dp + i + 4);
                _mm256_storeu_pd(xp + i, _mm256_fmadd_pd(va, d0, _mm256_loadu_pd(xp + i)));
                _mm256_storeu_pd(xp + i + 4, _mm256_fmadd_pd(va, d1, _mm256_loadu_pd(xp + i + 4)));
                const __m256d r0 = _mm256_fmadd_pd(vna, _mm256_loadu_pd(adp + i), _mm256_loadu_pd(rp + i));
                const __m256d r1 = _mm256_fmadd_pd(vna, _mm256_loadu_pd(adp + i + 4), _mm256_loadu_pd(rp + i + 4));
                _mm256_storeu_pd(rp + i, r0);
                _mm256_storeu_pd(rp + i + 4, r1);
                acc0 = _mm256_fmadd_pd(r0, r0, acc0);
                acc1 = _mm256_fmadd_pd(r1, r1, acc1);
            }
            s = hsum256_pd(_mm256_add_pd(acc0, acc1));
#endif
            for (; i < hi; i++) {
                xp[i] += al * dp[i];
                const double rv = rp[i] - al * adp[i];
                rp[i] = rv;
                s += rv * rv;
            }
            return s;
        });
    } else {
#pragma omp parallel for reduction(+ : rr) schedule(static) if (nn > FS_PAR_MIN)
        for (std::ptrdiff_t i = 0; i < nn; i++) {
            xp[i] += al * dp[i];
            const double rv = rp[i] - al * adp[i];
            rp[i] = rv;
            rr += rv * rv;
        }
    }
    return rr;
}

// The basis V and the preconditioned directions Z are kept in single precision, sums and x are double. Z is rounded before the
// operator sees it, so A Z = V H holds up to the rounding of V (about 1e-7 of the residual the cycle started with); below that
// the estimate of the residual means nothing, so a cycle ends at FLOOR and the next one starts from the true residual.
// V[j + 1] goes into the answer in proportion to the residual left after j steps (Simoncini and Szyld, SIAM J. Sci. Comput. 25,
// 2003), so from where that has to fall by less than 1 / ROUGH it is kept in 16 bits, and M sees it as it is kept. Not Z: its
// rounding goes through A, which makes noise of it where the system is badly conditioned, while M takes that of V back.
KrylovResult fgmres(const LinOp &A, const LinOp *M, const Vec &b, Vec &x, const KrylovOpts &opt)
{
    KrylovResult res;
    const int n = A.size();
    if ((int)b.size() != n) fail("fgmres: rhs size mismatch");
    KrylovWorkspace local_ws;
    KrylovWorkspace &ws = opt.ws ? *opt.ws : local_ws;
    Vec &r = ws.r, &w = ws.w;
    r.resize((size_t)n);
    w.resize((size_t)n);
    double rn, bn;
    if (start(A, b, x, r, w, opt, &ws, res, rn, bn)) return res;

    const int maxit = std::max(1, opt.maxiter);
    const int m = std::max(1, std::min(opt.restart, maxit));
    constexpr double FLOOR = 2e-6, ROUGH = 5e-4, ROUND = 2.5e-5; // ROUND: |rounding| of a unit vector in 16 bits
    constexpr int KEEP_Z = 8;
    std::vector<KeptVec> &V = ws.V, &Z = ws.Z;
    Vec &z = ws.z;
    z.resize((size_t)n);
    if ((int)V.size() < m + 1) V.resize((size_t)m + 1);
    // M z for the first directions only. A cycle longer than that forms x = M (sum y_j V_j) at its end and gives them back:
    // one more application of M, for half the memory of a long cycle.
    const int keep = M && opt.fixed_M && m > 2 * KEEP_Z ? KEEP_Z : m;
    if ((int)Z.size() < keep) Z.resize((size_t)keep);
    std::vector<double> H((size_t)(m + 1) * (size_t)m, 0.0);
    std::vector<double> sub((size_t)m, 0.0), cs((size_t)m, 0.0), sn((size_t)m, 0.0), g((size_t)m + 1, 0.0), y((size_t)m, 0.0);
    std::vector<double> h_tmp((size_t)m, 0.0), dh_tmp((size_t)m, 0.0);
    const int sp_nt = (fsspin::threads() > 1 && n >= 8192) ? fsspin::threads() : 1;
    const size_t td_stride = (size_t)m + 1;
    if (ws.thr_dots.size() < (size_t)sp_nt * td_stride) ws.thr_dots.resize((size_t)sp_nt * td_stride, 0.0);
    std::vector<double> &thr_dots = ws.thr_dots;
    auto Hij = [&](int i, int j) -> double & { return H[(size_t)j * (size_t)(m + 1) + (size_t)i]; };

    // One pass of block Gram-Schmidt against V[0 .. k-1] (two trips to the threads), with ||w|| before it if wn0_out;
    // returned: ||w|| after it. In pieces of 256 numbers, so that a basis in 16 bits is unpacked within the first cache.
    auto cgs_pass = [&](int k, double *h_out, double *wn0_out) -> double {
        double *pw = w.data();
        auto dots = [&](std::ptrdiff_t lo, std::ptrdiff_t hi, int t) {
            double *td = thr_dots.data() + (size_t)t * td_stride;
            std::fill(td, td + k, 0.0);
            double s0 = 0.0;
            float buf[4][256];
            for (std::ptrdiff_t b0 = lo; b0 < hi; b0 += 256) {
                const std::ptrdiff_t b1 = std::min(b0 + 256, hi), len = b1 - b0;
                const double *wb = pw + b0;
                if (wn0_out) {
                    std::ptrdiff_t i = 0;
#ifdef __AVX2__
                    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                    for (; i + 7 < len; i += 8) {
                        const __m256d w0 = _mm256_loadu_pd(wb + i), w1 = _mm256_loadu_pd(wb + i + 4);
                        a0 = _mm256_fmadd_pd(w0, w0, a0); a1 = _mm256_fmadd_pd(w1, w1, a1);
                    }
                    s0 += hsum256_pd(_mm256_add_pd(a0, a1));
#endif
                    for (; i < len; i++) s0 += wb[i] * wb[i];
                }
                int c = 0;
                for (; c + 3 < k; c += 4) {
                    const float *v[4];
                    for (int l = 0; l < 4; l++) v[l] = V[(size_t)(c + l)].get(b0, b1, buf[l]);
                    std::ptrdiff_t i = 0;
#ifdef __AVX2__
                    __m256d a[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
                    for (; i + 3 < len; i += 4) {
                        const __m256d wi = _mm256_loadu_pd(wb + i);
                        a[0] = _mm256_fmadd_pd(wi, _mm256_cvtps_pd(_mm_loadu_ps(v[0] + i)), a[0]);
                        a[1] = _mm256_fmadd_pd(wi, _mm256_cvtps_pd(_mm_loadu_ps(v[1] + i)), a[1]);
                        a[2] = _mm256_fmadd_pd(wi, _mm256_cvtps_pd(_mm_loadu_ps(v[2] + i)), a[2]);
                        a[3] = _mm256_fmadd_pd(wi, _mm256_cvtps_pd(_mm_loadu_ps(v[3] + i)), a[3]);
                    }
                    for (int l = 0; l < 4; l++) td[c + l] += hsum256_pd(a[l]);
#endif
                    for (; i < len; i++)
                        for (int l = 0; l < 4; l++) td[c + l] += wb[i] * v[l][i];
                }
                for (; c < k; c++) {
                    const float *v = V[(size_t)c].get(b0, b1, buf[0]);
                    std::ptrdiff_t i = 0;
#ifdef __AVX2__
                    __m256d a0 = _mm256_setzero_pd();
                    for (; i + 3 < len; i += 4) a0 = _mm256_fmadd_pd(_mm256_loadu_pd(wb + i), _mm256_cvtps_pd(_mm_loadu_ps(v + i)), a0);
                    td[c] += hsum256_pd(a0);
#endif
                    for (; i < len; i++) td[c] += wb[i] * v[i];
                }
            }
            td[m] = s0;
        };
        auto total = [&](int c) {
            double s = 0.0;
            for (int t = 0; t < sp_nt; t++) s += thr_dots[(size_t)t * td_stride + (size_t)c];
            return s;
        };
        in_slabs(n, sp_nt, dots);
        if (wn0_out) *wn0_out = std::sqrt(total(m));
        for (int c = 0; c < k; c++) h_out[c] = total(c);
        auto update = [&](std::ptrdiff_t lo, std::ptrdiff_t hi, int t) {
            double n2 = 0.0;
            float buf[4][256];
            for (std::ptrdiff_t b0 = lo; b0 < hi; b0 += 256) {
                const std::ptrdiff_t b1 = std::min(b0 + 256, hi), len = b1 - b0;
                double *wb = pw + b0;
                int c = 0;
                for (; c + 3 < k; c += 4) {
                    const double h0 = h_out[c], h1 = h_out[c + 1], h2 = h_out[c + 2], h3 = h_out[c + 3];
                    const float *v0 = V[(size_t)c].get(b0, b1, buf[0]), *v1 = V[(size_t)c + 1].get(b0, b1, buf[1]);
                    const float *v2 = V[(size_t)c + 2].get(b0, b1, buf[2]), *v3 = V[(size_t)c + 3].get(b0, b1, buf[3]);
                    for (std::ptrdiff_t i = 0; i < len; i++) wb[i] -= h0 * v0[i] + h1 * v1[i] + h2 * v2[i] + h3 * v3[i];
                }
                for (; c < k; c++) {
                    const double hc = h_out[c];
                    const float *v = V[(size_t)c].get(b0, b1, buf[0]);
                    for (std::ptrdiff_t i = 0; i < len; i++) wb[i] -= hc * v[i];
                }
                for (std::ptrdiff_t i = 0; i < len; i++) n2 += wb[i] * wb[i];
            }
            thr_dots[(size_t)t * td_stride + (size_t)m] = n2;
        };
        in_slabs(n, sp_nt, update);
        return std::sqrt(total(m));
    };

    ws.rel = rn / bn;
    ws.aim = opt.tol;
    int total_it = 0;
    while (total_it < maxit) {
        const double beta = rn;
        if (beta <= opt.tol * bn) {
            res.converged = true;
            break;
        }
        std::copy(r.begin(), r.end(), w.begin());
        auto keep_v = [&](double s, int j, double left) { // V[j] = s w; left: the residual before it
            const bool small = M && !ws.fine && !opt.fine_basis && opt.tol * bn >= ROUGH * left;
            vec_scale_keep(w, s, V[(size_t)j], small, small, sp_nt);
        };
        keep_v(1.0 / beta, 0, beta);
        std::fill(g.begin(), g.end(), 0.0);
        g[0] = beta;

        int k_done = 0;
        bool happy = false;
        for (int j = 0; j < m && total_it < maxit; j++) {
            double tp0 = ws.profile ? k_now_sec() : 0.0;
            ws.held = j;
            if (M) M->apply(w, z); // w is V[j] here: in double, or as V[j] is kept in 16 bits
            else std::copy(w.begin(), w.end(), z.begin());
            ws.held = 0;
            if (ws.close && j > 0) break;
            if (j < keep) vec_scale_keep(z, 1.0, Z[j], false, true, sp_nt);
            else if (j == keep) for (KeptVec &d : Z) d = KeptVec{};
            double tp1 = ws.profile ? k_now_sec() : 0.0;
            A.apply(z, w);
            double tp2 = ws.profile ? k_now_sec() : 0.0;
            total_it++;

            // Fused spin-team block CGS2 (computes wn0 in same pass as CGS1 dots!)
            double wn0 = 0.0;
            double wn1 = cgs_pass(j + 1, h_tmp.data(), &wn0);
            if (!std::isfinite(wn0)) {
                res.breakdown = true;
                res.note = "non-finite operator or preconditioner output";
                res.iters = total_it;
                return res;
            }
            for (int i = 0; i <= j; i++) Hij(i, j) = h_tmp[i];
            if (wn1 < 0.7 * wn0) {
                wn1 = cgs_pass(j + 1, dh_tmp.data(), nullptr);
                for (int i = 0; i <= j; i++) Hij(i, j) += dh_tmp[i];
            }
            Hij(j + 1, j) = wn1;
            sub[(size_t)j] = wn1;

            if (wn1 > 1e-15 * std::max(wn0, 1.0)) {
                keep_v(1.0 / wn1, j + 1, std::fabs(g[j]));
            } else {
                happy = true;
            }
            if (ws.profile) {
                double tp3 = k_now_sec();
                ws.t_M += tp1 - tp0; ws.t_A += tp2 - tp1; ws.t_orth += tp3 - tp2;
            }

            // Apply previous Givens rotations to column j
            for (int i = 0; i < j; i++) {
                const double h1 = cs[i] * Hij(i, j) + sn[i] * Hij(i + 1, j);
                const double h2 = -sn[i] * Hij(i, j) + cs[i] * Hij(i + 1, j);
                Hij(i, j) = h1;
                Hij(i + 1, j) = h2;
            }
            // Compute new Givens rotation to zero Hij(j+1, j)
            const double a = Hij(j, j), b_ = Hij(j + 1, j);
            const double hr = std::hypot(a, b_);
            if (hr == 0.0) {
                cs[j] = 1.0;
                sn[j] = 0.0;
                happy = true;
            } else {
                cs[j] = a / hr;
                sn[j] = b_ / hr;
                Hij(j, j) = hr;
                Hij(j + 1, j) = 0.0;
            }
            const double g1 = cs[j] * g[j] + sn[j] * g[j + 1];
            const double g2 = -sn[j] * g[j] + cs[j] * g[j + 1];
            g[j] = g1;
            g[j + 1] = g2;

            k_done = j + 1;
            const double est_rel = std::fabs(g[j + 1]) / bn;
            ws.rel = est_rel;
            if (opt.verbose) std::fprintf(stderr, "    fgmres it %d: est rel res %.3e\n", total_it, est_rel);
            if (est_rel <= opt.tol || happy || std::fabs(g[j + 1]) <= FLOOR * beta) break;
        }

        // Solve upper triangular H(0:k_done, 0:k_done) y = g(0:k_done)
        int k_eff = k_done;
        while (k_eff > 0 && std::fabs(Hij(k_eff - 1, k_eff - 1)) <= 1e-30 * std::max(beta, 1.0)) k_eff--;
        if (k_eff == 0) {
            res.breakdown = true;
            res.note = "singular Hessenberg matrix";
            res.iters = total_it;
            return res;
        }
        for (int i = k_eff - 1; i >= 0; i--) {
            double s = g[i];
            for (int j = i + 1; j < k_eff; j++) s -= Hij(i, j) * y[j];
            y[i] = s / Hij(i, i);
        }
        // A M V_j = sum of h_ij V_i holds up to h_(j+1)j times the rounding of V_(j+1), which enters the residual with y_j.
        // Large where the system is close to singular: the estimate means nothing then, and floats serve from here on.
        double noise = 0.0;
        for (int i = 0; i < k_eff && i + 1 < k_done; i++)
            if (V[(size_t)i + 1].small()) noise += sub[(size_t)i] * sub[(size_t)i] * y[(size_t)i] * y[(size_t)i];
        const bool rough = ROUND * std::sqrt(noise) > 0.3 * opt.tol * bn;
        if (rough) ws.fine = true;
        double tx0 = ws.profile ? k_now_sec() : 0.0;
        // into += sum of y_i B_i, i = first .. last - 1
        auto add_up = [&](const std::vector<KeptVec> &B, int first, int last, Vec &into) {
            double *px = into.data();
            auto add = [&](std::ptrdiff_t lo, std::ptrdiff_t hi, int) {
                float buf[4][256];
                for (std::ptrdiff_t b0 = lo; b0 < hi; b0 += 256) {
                    const std::ptrdiff_t b1 = std::min(b0 + 256, hi), len = b1 - b0;
                    double *xb = px + b0;
                    int c = first;
                    for (; c + 3 < last; c += 4) {
                        const double y0 = y[(size_t)c], y1 = y[(size_t)c + 1], y2 = y[(size_t)c + 2], y3 = y[(size_t)c + 3];
                        const float *z0 = B[(size_t)c].get(b0, b1, buf[0]), *z1 = B[(size_t)c + 1].get(b0, b1, buf[1]);
                        const float *z2 = B[(size_t)c + 2].get(b0, b1, buf[2]), *z3 = B[(size_t)c + 3].get(b0, b1, buf[3]);
                        for (std::ptrdiff_t i = 0; i < len; i++) xb[i] += y0 * z0[i] + y1 * z1[i] + y2 * z2[i] + y3 * z3[i];
                    }
                    for (; c < last; c++) {
                        const double yc = y[(size_t)c];
                        const float *zc = B[(size_t)c].get(b0, b1, buf[0]);
                        for (std::ptrdiff_t i = 0; i < len; i++) xb[i] += yc * zc[i];
                    }
                }
            };
            in_slabs(n, sp_nt, add);
        };
        if (k_done <= keep) add_up(Z, 0, k_eff, x);
        else {
            std::fill(w.begin(), w.end(), 0.0);
            add_up(V, 0, k_eff, w);
            ws.adding = true;
            M->apply(w, z);
            ws.adding = false;
            const double *pz = z.data();
            double *px = x.data();
            auto add_z = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) px[i] += pz[i]; };
            fsspin::prange(n, add_z);
        }
        if (ws.profile) ws.t_orth += k_now_sec() - tx0;
        if (ws.close) {
            ws.close = false;
            ws.drop_basis();
            V.resize((size_t)m + 1);
            Z.resize((size_t)keep);
        }

        const double est_final = std::fabs(g[k_done]);
        if (!happy && !rough && opt.tol >= 1e-4 && opt.tol * bn >= FLOOR * beta && est_final <= opt.tol * bn && k_eff == k_done) {
            // Inexact Newton fast path: above FLOOR the Givens estimate of right-preconditioned FGMRES holds in spite of the rounded basis;
            // skip the extra post-convergence A*x check to save a full matvec per Newton step.
            res.iters = total_it;
            res.final_res = est_final;
            res.rel_res = est_final / bn;
            res.converged = true;
            return res;
        }

        // True unpreconditioned residual
        double tr0 = ws.profile ? k_now_sec() : 0.0;
        A.apply(x, w);
        if (ws.profile) ws.t_A += k_now_sec() - tr0;
        vec_sub(b, w, r);
        rn = blas::norm(r);
        res.iters = total_it;
        res.final_res = rn;
        res.rel_res = rn / bn;
        if (!std::isfinite(rn)) {
            res.breakdown = true;
            res.note = "non-finite residual after update";
            return res;
        }
        if (res.rel_res <= opt.tol) {
            res.converged = true;
            return res;
        }
        if (happy && !rough) {
            // Krylov subspace exhausted before reaching tolerance
            res.breakdown = true;
            res.note = "Krylov breakdown before reaching tolerance";
            return res;
        }
    }
    return res;
}

KrylovResult minres(const LinOp &A, const LinOp *M, const Vec &b, Vec &x, const KrylovOpts &opt)
{
    KrylovResult res;
    const int n = A.size();
    if ((int)b.size() != n) fail("minres: rhs size mismatch");
    Vec v(n), w_tmp(n);
    double rn, bn;
    if (start(A, b, x, v, w_tmp, opt, nullptr, res, rn, bn)) return res;

    Vec y(n);
    if (M) M->apply(v, y);
    else y = v;
    const double vy0 = blas::dot(v, y);
    if (!(vy0 > 0.0) || !std::isfinite(vy0)) {
        res.breakdown = true;
        res.note = "preconditioner is not positive definite";
        return res;
    }
    const double beta1 = std::sqrt(vy0);
    vec_scale(v, 1.0 / beta1);
    vec_scale(y, 1.0 / beta1);

    Vec v_prev(n, 0.0), q(n), z_next(n);
    Vec d_old2(n, 0.0), d_old1(n, 0.0), d_cur(n, 0.0);

    double beta = 0.0; // beta_k (0 for k=1)
    double c_old = 1.0, s_old = 0.0;
    double c_cur = 1.0, s_cur = 0.0;
    double eta = beta1;
    double prec_tol = opt.tol;

    const int maxit = std::max(1, opt.maxiter);
    for (int it = 1; it <= maxit; it++) {
        // Lanczos step: q = A y_k - alpha_k v_k - beta_k v_{k-1}
        A.apply(y, q);
        const double alpha = blas::dot(y, q);
        if (!std::isfinite(alpha)) {
            res.breakdown = true;
            res.note = "non-finite Lanczos alpha";
            res.iters = it;
            return res;
        }
        {
            const std::ptrdiff_t nn = (std::ptrdiff_t)n;
            double *pq = q.data();
            const double *pv = v.data(), *pvp = v_prev.data();
#pragma omp parallel for schedule(static) if (nn > FS_PAR_MIN)
            for (std::ptrdiff_t i = 0; i < nn; i++) pq[i] -= alpha * pv[i] + beta * pvp[i];
        }
        if (M) M->apply(q, z_next);
        else z_next = q;
        const double qz = blas::dot(q, z_next);
        if (!std::isfinite(qz) || qz < -1e-14 * beta1 * beta1) {
            res.breakdown = true;
            res.note = "preconditioner lost positive definiteness in MINRES";
            res.iters = it;
            return res;
        }
        const double beta_next = (qz > 0.0) ? std::sqrt(qz) : 0.0;

        // Apply previous two Givens rotations to column k = [0, beta, alpha, beta_next]'
        const double eps_k = s_old * beta;
        const double delta_bar = c_old * beta;
        const double delta_k = c_cur * delta_bar + s_cur * alpha;
        const double gamma_bar = -s_cur * delta_bar + c_cur * alpha;

        // New Givens rotation eliminating beta_next
        const double gamma_k = std::hypot(gamma_bar, beta_next);
        if (gamma_k <= 1e-30 * std::max(beta1, 1.0)) {
            res.breakdown = true;
            res.note = "singular tridiagonal factor in MINRES";
            res.iters = it;
            break;
        }
        const double c_new = gamma_bar / gamma_k;
        const double s_new = beta_next / gamma_k;
        const double tau_k = c_new * eta;
        const double eta_next = -s_new * eta;

        // Update search direction d_cur and solution x
        const double inv_g = 1.0 / gamma_k;
        {
            const std::ptrdiff_t nn = (std::ptrdiff_t)n;
            double *pd = d_cur.data(), *px = x.data();
            const double *py = y.data(), *pd1 = d_old1.data(), *pd2 = d_old2.data();
#pragma omp parallel for schedule(static) if (nn > FS_PAR_MIN)
            for (std::ptrdiff_t i = 0; i < nn; i++) {
                const double di = (py[i] - delta_k * pd1[i] - eps_k * pd2[i]) * inv_g;
                pd[i] = di;
                px[i] += tau_k * di;
            }
        }

        res.iters = it;
        const double est_prec_rel = std::fabs(eta_next) / beta1;
        if (opt.verbose) std::fprintf(stderr, "    minres it %d: prec rel res %.3e\n", it, est_prec_rel);

        const bool happy = (beta_next <= 1e-15 * std::max(std::fabs(alpha) + beta, 1.0));
        if (est_prec_rel <= prec_tol || happy || it == maxit) {
            A.apply(x, w_tmp);
            vec_sub(b, w_tmp, w_tmp);
            rn = blas::norm(w_tmp);
            res.final_res = rn;
            res.rel_res = rn / bn;
            if (!std::isfinite(rn)) {
                res.breakdown = true;
                res.note = "non-finite residual in MINRES";
                return res;
            }
            if (res.rel_res <= opt.tol) {
                res.converged = true;
                return res;
            }
            if (happy) {
                res.breakdown = true;
                res.note = "Lanczos breakdown before reaching tolerance";
                return res;
            }
            // Preconditioned residual met prec_tol before true residual met opt.tol: tighten prec_tol
            if (est_prec_rel <= prec_tol) prec_tol = std::min(prec_tol * 0.25, est_prec_rel * 0.5);
        }

        // Shift vectors and scalars for next iteration
        v_prev.swap(v);
        vec_scale_copy(q, 1.0 / beta_next, v);
        vec_scale_copy(z_next, 1.0 / beta_next, y);
        d_old2.swap(d_old1);
        d_old1.swap(d_cur);
        beta = beta_next;
        c_old = c_cur; s_old = s_cur;
        c_cur = c_new; s_cur = s_new;
        eta = eta_next;
    }
    return res;
}

KrylovResult fcg(const LinOp &A, const LinOp *M, const Vec &b, Vec &x, const KrylovOpts &opt, int m_trunc)
{
    KrylovResult res;
    const int n = A.size();
    if ((int)b.size() != n) fail("fcg: rhs size mismatch");
    KrylovWorkspace local_ws;
    KrylovWorkspace &ws = opt.ws ? *opt.ws : local_ws;
    Vec &r = ws.r, &w = ws.w, &z = ws.z;
    r.resize((size_t)n); w.resize((size_t)n); z.resize((size_t)n);
    double rn, bn;
    if (start(A, b, x, r, w, opt, &ws, res, rn, bn)) return res;

    const int mt = std::max(1, std::min(m_trunc, 4));
    std::vector<Vec> &D = ws.D, &AD = ws.AD;
    if ((int)D.size() < mt) D.resize((size_t)mt); // pcg and cg_recycle use D[0] alone: each list has its own size
    if ((int)AD.size() < mt) AD.resize((size_t)mt);
    std::vector<double> dAd((size_t)mt, 0.0);
    int hist = 0, head = 0;

    const int maxit = std::max(1, opt.maxiter);
    const std::ptrdiff_t nn = (std::ptrdiff_t)n;
    const bool use_spin = (fsspin::threads() > 1 && n >= 8192);
    std::vector<double> ehist;
    double enorm2 = 0.0;
    const int edelay = 2;
    if (opt.etol > 0.0) ehist.reserve((size_t)std::min(maxit, 64));

    ws.aim = std::max(opt.tol, opt.etol);
    for (int it = 1; it <= maxit; it++) {
        double tp0 = ws.profile ? k_now_sec() : 0.0;
        ws.rel = res.rel_res;
        if (M) M->apply(r, z);
        else std::copy(r.begin(), r.end(), z.begin());
        double tp1 = ws.profile ? k_now_sec() : 0.0;

        // Build new A-conjugate search direction d = z - sum_{k} ((z' A d_k) / (d_k' A d_k)) d_k
        const int slot = head;
        D[slot].resize((size_t)n);
        AD[slot].resize((size_t)n);
        double *dp = D[slot].data();
        const double *zp = z.data();
        if (hist == 0) {
            if (use_spin) {
                auto cp = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) dp[i] = zp[i]; };
                fsspin::prange(nn, cp);
            } else {
                std::copy(zp, zp + nn, dp);
            }
        } else if (hist == 1) {
            const int prev = (head + mt - 1) % mt;
            const double zd0 = fast_dot(use_spin, z, AD[prev]);
            const double be = -zd0 / dAd[prev];
            const double *p0 = D[prev].data();
            if (use_spin) {
                auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    std::ptrdiff_t i = lo;
#ifdef __AVX2__
                    const __m256d vb = _mm256_set1_pd(be);
                    for (; i + 7 < hi; i += 8) {
                        const __m256d d0 = _mm256_fmadd_pd(vb, _mm256_loadu_pd(p0 + i), _mm256_loadu_pd(zp + i));
                        const __m256d d1 = _mm256_fmadd_pd(vb, _mm256_loadu_pd(p0 + i + 4), _mm256_loadu_pd(zp + i + 4));
                        _mm256_storeu_pd(dp + i, d0);
                        _mm256_storeu_pd(dp + i + 4, d1);
                    }
#endif
                    for (; i < hi; i++) dp[i] = zp[i] + be * p0[i];
                };
                fsspin::prange(nn, g);
            } else {
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
                for (std::ptrdiff_t i = 0; i < nn; i++) dp[i] = zp[i] + be * p0[i];
            }
        } else if (hist == 2) {
            const int i0 = (head + mt - 1) % mt, i1 = (head + mt - 2) % mt;
            const double *a0 = AD[i0].data(), *a1 = AD[i1].data();
            double zd[2] = {0.0, 0.0};
            if (use_spin) {
                fsspin::preduce_sum_k<2>(nn, zd, [=](std::ptrdiff_t lo, std::ptrdiff_t hi, double *o) {
                    double s0 = 0.0, s1 = 0.0;
                    std::ptrdiff_t i = lo;
#ifdef __AVX2__
                    __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
                    __m256d c2 = _mm256_setzero_pd(), c3 = _mm256_setzero_pd();
                    for (; i + 7 < hi; i += 8) {
                        const __m256d z0 = _mm256_loadu_pd(zp + i), z1 = _mm256_loadu_pd(zp + i + 4);
                        c0 = _mm256_fmadd_pd(z0, _mm256_loadu_pd(a0 + i), c0);
                        c1 = _mm256_fmadd_pd(z0, _mm256_loadu_pd(a1 + i), c1);
                        c2 = _mm256_fmadd_pd(z1, _mm256_loadu_pd(a0 + i + 4), c2);
                        c3 = _mm256_fmadd_pd(z1, _mm256_loadu_pd(a1 + i + 4), c3);
                    }
                    s0 = hsum256_pd(_mm256_add_pd(c0, c2));
                    s1 = hsum256_pd(_mm256_add_pd(c1, c3));
#endif
                    for (; i < hi; i++) {
                        const double zi = zp[i];
                        s0 += zi * a0[i]; s1 += zi * a1[i];
                    }
                    o[0] = s0; o[1] = s1;
                });
            } else {
                double s0 = 0.0, s1 = 0.0;
#pragma omp parallel for reduction(+ : s0, s1) schedule(static) if (n > FS_PAR_MIN)
                for (std::ptrdiff_t i = 0; i < nn; i++) { const double zi = zp[i]; s0 += zi * a0[i]; s1 += zi * a1[i]; }
                zd[0] = s0; zd[1] = s1;
            }
            const double b0 = -zd[0] / dAd[i0], b1 = -zd[1] / dAd[i1];
            const double *p0 = D[i0].data(), *p1 = D[i1].data();
            if (use_spin) {
                auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    std::ptrdiff_t i = lo;
#ifdef __AVX2__
                    const __m256d vb0 = _mm256_set1_pd(b0), vb1 = _mm256_set1_pd(b1);
                    for (; i + 7 < hi; i += 8) {
                        const __m256d t0 = _mm256_fmadd_pd(vb0, _mm256_loadu_pd(p0 + i), _mm256_loadu_pd(zp + i));
                        const __m256d t1 = _mm256_fmadd_pd(vb0, _mm256_loadu_pd(p0 + i + 4), _mm256_loadu_pd(zp + i + 4));
                        _mm256_storeu_pd(dp + i, _mm256_fmadd_pd(vb1, _mm256_loadu_pd(p1 + i), t0));
                        _mm256_storeu_pd(dp + i + 4, _mm256_fmadd_pd(vb1, _mm256_loadu_pd(p1 + i + 4), t1));
                    }
#endif
                    for (; i < hi; i++) dp[i] = zp[i] + b0 * p0[i] + b1 * p1[i];
                };
                fsspin::prange(nn, g);
            } else {
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
                for (std::ptrdiff_t i = 0; i < nn; i++) dp[i] = zp[i] + b0 * p0[i] + b1 * p1[i];
            }
        } else {
            double beta[4] = {0};
            for (int k = 0; k < hist; k++) {
                const int idx = (head + mt - 1 - k) % mt;
                beta[k] = -blas::dot(z, AD[idx]) / dAd[idx];
            }
            std::copy(zp, zp + nn, dp);
            for (int k = 0; k < hist; k++) blas::axpy(beta[k], D[(head + mt - 1 - k) % mt], D[slot]);
        }

        // Apply operator A * d and compute (d' A d, d' r) in one fused reduction
        double tp2 = ws.profile ? k_now_sec() : 0.0;
        A.apply(D[slot], AD[slot]);
        double tp3 = ws.profile ? k_now_sec() : 0.0;
        const double *adp = AD[slot].data();
        const double *rp_c = r.data();
        double sums[2] = {0.0, 0.0}; // dAd, dr
        if (use_spin) {
            fsspin::preduce_sum_k<2>(nn, sums, [=](std::ptrdiff_t lo, std::ptrdiff_t hi, double *o) {
                double s0 = 0.0, s1 = 0.0;
                std::ptrdiff_t i = lo;
#ifdef __AVX2__
                __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
                __m256d c2 = _mm256_setzero_pd(), c3 = _mm256_setzero_pd();
                for (; i + 7 < hi; i += 8) {
                    const __m256d d0 = _mm256_loadu_pd(dp + i), d1 = _mm256_loadu_pd(dp + i + 4);
                    c0 = _mm256_fmadd_pd(d0, _mm256_loadu_pd(adp + i), c0);
                    c1 = _mm256_fmadd_pd(d0, _mm256_loadu_pd(rp_c + i), c1);
                    c2 = _mm256_fmadd_pd(d1, _mm256_loadu_pd(adp + i + 4), c2);
                    c3 = _mm256_fmadd_pd(d1, _mm256_loadu_pd(rp_c + i + 4), c3);
                }
                s0 = hsum256_pd(_mm256_add_pd(c0, c2));
                s1 = hsum256_pd(_mm256_add_pd(c1, c3));
#endif
                for (; i < hi; i++) {
                    s0 += dp[i] * adp[i];
                    s1 += dp[i] * rp_c[i];
                }
                o[0] = s0; o[1] = s1;
            });
        } else {
            double s0 = 0.0, s1 = 0.0;
#pragma omp parallel for reduction(+ : s0, s1) schedule(static) if (n > FS_PAR_MIN)
            for (std::ptrdiff_t i = 0; i < nn; i++) { s0 += dp[i] * adp[i]; s1 += dp[i] * rp_c[i]; }
            sums[0] = s0; sums[1] = s1;
        }
        const double denom = sums[0];
        const double numer = sums[1];
        if (!(denom > 0.0) || !std::isfinite(denom) || !std::isfinite(numer) || numer <= 0.0) {
            if (ws.profile) {
                double tp4 = k_now_sec();
                ws.t_M += tp1 - tp0; ws.t_A += tp3 - tp2; ws.t_orth += (tp2 - tp1) + (tp4 - tp3);
            }
            res.breakdown = true;
            res.note = "indefinite or non-descent direction in FCG";
            res.iters = it;
            // d'r <= 0 or a d'A d of rounding size says nothing of A: only a clearly negative curvature does
            if (std::isfinite(denom) && denom < 0.0) {
                const double dd = blas::dot(D[slot], D[slot]), aa = blas::dot(AD[slot], AD[slot]);
                res.negative = denom < -1e-12 * std::sqrt(dd * aa);
            }
            return res;
        }
        dAd[slot] = denom;
        const double al = numer / denom;

        // Fused update: x += al * d, r -= al * Ad, rr = ||r||^2
        double *xp = x.data(), *rp = r.data();
        const double rr = xr_update(use_spin, nn, al, dp, adp, xp, rp);
        if (ws.profile) {
            double tp4 = k_now_sec();
            ws.t_M += tp1 - tp0; ws.t_A += tp3 - tp2; ws.t_orth += (tp2 - tp1) + (tp4 - tp3);
        }
        rn = std::sqrt(rr);
        res.iters = it;
        res.final_res = rn;
        res.rel_res = rn / bn;
        if (opt.verbose) std::fprintf(stderr, "    fcg it %d: rel res %.3e\n", it, res.rel_res);
        if (!std::isfinite(rn)) {
            res.breakdown = true;
            res.note = "non-finite residual in FCG";
            return res;
        }
        if (res.rel_res <= opt.tol) {
            res.converged = true;
            return res;
        }
        if (opt.etol > 0.0) {
            const double gj = al * numer;
            ehist.push_back(gj);
            enorm2 += gj;
            if (it > edelay && enorm2 > 0.0) {
                double est2 = 0.0;
                for (int j = it - edelay; j < it; j++) est2 += ehist[(size_t)j];
                if (est2 <= opt.etol * opt.etol * (enorm2 + opt.energy0) &&
                    (opt.energy0 > 0.0 || res.rel_res <= std::max(opt.tol, 15.0 * opt.etol))) {
                    res.converged = true;
                    return res;
                }
            }
        }

        head = (head + 1) % mt;
        if (hist < mt) hist++;
    }
    return res;
}

KrylovResult pcg(const LinOp &A, const LinOp *M, const Vec &b, Vec &x, const KrylovOpts &opt)
{
    KrylovResult res;
    const int n = A.size();
    if ((int)b.size() != n) fail("pcg: rhs size mismatch");
    KrylovWorkspace local_ws;
    KrylovWorkspace &ws = opt.ws ? *opt.ws : local_ws;
    Vec &r = ws.r, &w = ws.w, &z = ws.z;
    r.resize((size_t)n); w.resize((size_t)n); z.resize((size_t)n);
    if (ws.D.empty()) ws.D.resize(1);
    Vec &p = ws.D[0];
    p.resize((size_t)n);

    double rn, bn;
    if (start(A, b, x, r, w, opt, &ws, res, rn, bn)) return res;

    const int maxit = std::max(1, opt.maxiter);
    const std::ptrdiff_t nn = (std::ptrdiff_t)n;
    const bool use_spin = (fsspin::threads() > 1 && n >= 8192);
    double rz_prev = 0.0;

    for (int it = 1; it <= maxit; it++) {
        double tp0 = ws.profile ? k_now_sec() : 0.0;
        if (M) M->apply(r, z);
        else std::copy(r.begin(), r.end(), z.begin());
        double tp1 = ws.profile ? k_now_sec() : 0.0;

        const double *zp = z.data();
        double *pp = p.data();
        const double rz = fast_dot(use_spin, r, z);
        if (!(rz > 0.0) || !std::isfinite(rz)) {
            if (ws.profile) { ws.t_M += tp1 - tp0; ws.t_orth += k_now_sec() - tp1; }
            res.breakdown = true;
            res.note = "non-SPD preconditioner in PCG";
            res.iters = it - 1;
            return res;
        }
        if (it == 1) {
            if (use_spin) {
                auto cp = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) pp[i] = zp[i]; };
                fsspin::prange(nn, cp);
            } else {
                std::copy(zp, zp + nn, pp);
            }
        } else {
            const double be = rz / rz_prev;
            if (use_spin) {
                auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    std::ptrdiff_t i = lo;
#ifdef __AVX2__
                    const __m256d vb = _mm256_set1_pd(be);
                    for (; i + 7 < hi; i += 8) {
                        _mm256_storeu_pd(pp + i, _mm256_fmadd_pd(vb, _mm256_loadu_pd(pp + i), _mm256_loadu_pd(zp + i)));
                        _mm256_storeu_pd(pp + i + 4, _mm256_fmadd_pd(vb, _mm256_loadu_pd(pp + i + 4), _mm256_loadu_pd(zp + i + 4)));
                    }
#endif
                    for (; i < hi; i++) pp[i] = zp[i] + be * pp[i];
                };
                fsspin::prange(nn, g);
            } else {
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
                for (std::ptrdiff_t i = 0; i < nn; i++) pp[i] = zp[i] + be * pp[i];
            }
        }
        rz_prev = rz;

        double tp2 = ws.profile ? k_now_sec() : 0.0;
        A.apply(p, w);
        double tp3 = ws.profile ? k_now_sec() : 0.0;

        const double *wp = w.data();
        const double pAp = fast_dot(use_spin, p, w);
        if (!(pAp > 0.0) || !std::isfinite(pAp)) {
            if (ws.profile) {
                double tp4 = k_now_sec();
                ws.t_M += tp1 - tp0; ws.t_A += tp3 - tp2; ws.t_orth += (tp2 - tp1) + (tp4 - tp3);
            }
            res.breakdown = true;
            res.note = "indefinite operator in PCG";
            res.iters = it;
            return res;
        }
        const double al = rz / pAp;

        double *xp = x.data(), *rp = r.data();
        const double rr = xr_update(use_spin, nn, al, pp, wp, xp, rp);
        if (ws.profile) {
            double tp4 = k_now_sec();
            ws.t_M += tp1 - tp0; ws.t_A += tp3 - tp2; ws.t_orth += (tp2 - tp1) + (tp4 - tp3);
        }
        rn = std::sqrt(rr);
        res.iters = it;
        res.final_res = rn;
        res.rel_res = rn / bn;
        if (opt.verbose) std::fprintf(stderr, "    pcg it %d: rel res %.3e\n", it, res.rel_res);
        if (!std::isfinite(rn)) {
            res.breakdown = true;
            res.note = "non-finite residual in PCG";
            return res;
        }
        if (res.rel_res <= opt.tol) {
            res.converged = true;
            return res;
        }
    }
    return res;
}

namespace {

// fn(lo, hi) on ranges of 0 .. n - 1, on the spinning team when it runs
template <class F> inline void cg_for(std::ptrdiff_t n, const F &fn)
{
    if (fsspin::threads() > 1 && n >= 8192) fsspin::prange(n, fn);
    else fn((std::ptrdiff_t)0, n);
}
template <class F> inline double cg_sum(std::ptrdiff_t n, const F &fn)
{
    return (fsspin::threads() > 1 && n >= 8192) ? fsspin::preduce_sum(n, fn) : fn((std::ptrdiff_t)0, n);
}

} // namespace

KrylovResult cg_recycle(const LinOp &A, const LinOp &M, const Vec &b, Vec &x, const KrylovOpts &opt, CgRecycle *rec, bool keep)
{
    KrylovResult res;
    const std::ptrdiff_t n = A.size();
    if ((std::ptrdiff_t)b.size() != n) fail("cg_recycle: rhs size mismatch");
    KrylovWorkspace local_ws;
    KrylovWorkspace &ws = opt.ws ? *opt.ws : local_ws;
    Vec &r = ws.r, &w = ws.w, &z = ws.z;
    r.resize((size_t)n); w.resize((size_t)n);
    if (ws.D.empty()) ws.D.resize(1);
    Vec &p = ws.D[0];
    x.assign((size_t)n, 0.0);
    r = b;
    const double b_norm = blas::norm(b);
    res.final_res = b_norm;
    if (!std::isfinite(b_norm)) { res.breakdown = true; res.note = "non-finite right-hand side"; return res; }
    if (b_norm == 0.0) { res.converged = true; return res; }
    const double bn = opt.ref_norm > 0.0 ? opt.ref_norm : b_norm;
    res.rel_res = b_norm / bn;

    std::vector<double> g; // energy terms, those of the Galerkin start first
    const bool lifted = opt.lift2 >= 0.0 && opt.lift_f;
    // (g + x)'A (g + x) with b'x = x'A x
    auto all_energy = [&] { return lifted ? std::max(0.0, opt.lift2 + 2.0 * blas::dot(*opt.lift_f, x) - res.energy) : res.energy; };
    double rmin = 1e300;
    double *xp = x.data(), *rp = r.data(), *wp = w.data();
    const double *bp = b.data();
    constexpr std::ptrdiff_t CH = 2048;
    if (rec && !rec->P.empty()) {
        const int k = (int)rec->P.size(), nt = n >= 8192 ? std::max(1, fsspin::threads()) : 1;
        std::vector<double> part((size_t)nt * (size_t)(k + 8), 0.0), c((size_t)k, 0.0);
        auto dots = [&](int t) {
            double *o = &part[(size_t)t * (size_t)(k + 8)];
            for (std::ptrdiff_t a = n * t / nt, e = n * (t + 1) / nt; a < e; a += CH) {
                const std::ptrdiff_t q = std::min(a + CH, e);
                for (int j = 0; j < k; j++) {
                    const float *pj = rec->P[(size_t)j].data();
                    double s = 0.0;
#pragma omp simd reduction(+ : s)
                    for (std::ptrdiff_t i = a; i < q; i++) s += (double)pj[i] * bp[i];
                    o[j] += s;
                }
            }
        };
        auto comb = [&](int t) {
            for (std::ptrdiff_t a = n * t / nt, e = n * (t + 1) / nt; a < e; a += CH) {
                const std::ptrdiff_t q = std::min(a + CH, e);
                for (int j = 0; j < k; j++) {
                    const float *pj = rec->P[(size_t)j].data();
                    const double cj = c[(size_t)j];
                    for (std::ptrdiff_t i = a; i < q; i++) xp[i] += cj * (double)pj[i];
                }
            }
        };
        if (nt > 1) fsspin::pfor(nt, dots); else dots(0);
        for (int j = 0; j < k; j++) {
            double s = 0.0;
            for (int t = 0; t < nt; t++) s += part[(size_t)t * (size_t)(k + 8) + (size_t)j];
            c[(size_t)j] = s / rec->pAp[(size_t)j];
            g.push_back(c[(size_t)j] * s);
        }
        if (nt > 1) fsspin::pfor(nt, comb); else comb(0);
        A.apply(x, w);
        const double rr = cg_sum(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            double s = 0.0;
            for (std::ptrdiff_t i = lo; i < hi; i++) { const double v = bp[i] - wp[i]; rp[i] = v; s += v * v; }
            return s;
        });
        const double rs = std::sqrt(rr), xb = blas::dot(x, b);
        if (!(rs < b_norm) || !(xb > 0.0)) { // nothing of this load lies in the directions kept
            g.clear();
            x.assign((size_t)n, 0.0);
            r = b;
        } else {
            res.energy = xb;
            res.final_res = rs;
            res.rel_res = rs / bn;
            if (opt.verbose) std::fprintf(stderr, "    galerkin start from %d directions: rel res %.3e\n", k, res.rel_res);
            // as converged as the solution the directions come from (a load proportional to that one)
            const double like = lifted ? 0.0 : 1.01 * rec->rel_res * b_norm; // that residual was measured on another start
            if (rs <= std::max(opt.tol * bn, like)) { res.converged = true; res.energy = all_energy(); return res; }
            rmin = res.rel_res;
        }
        if (rec->last) rec->clear();
    }

    z.resize((size_t)n); p.resize((size_t)n);
    double *pp = p.data(), *zp = z.data();
    constexpr size_t REC_MAX = (size_t)512 << 20;
    double rz = 0.0;
    const size_t first = g.size();
    struct Asked { // the preconditioner is asked only while this solve runs
        KrylovWorkspace &ws;
        ~Asked() { ws.may_quit = ws.quit = false; }
    } asked{ws};
    ws.may_quit = opt.may_quit;
    ws.quit = false;
    ws.aim = opt.etol > 0.0 ? opt.etol : opt.tol;
    ws.rel = opt.etol > 0.0 ? 1.0 : res.rel_res;
    for (int it = 1; it <= std::max(1, opt.maxiter); it++) {
        const double t0 = ws.profile ? k_now_sec() : 0.0;
        M.apply(r, z);
        if (ws.quit) { res.quit = true; res.note = "left to the factor"; res.energy = 0.0; return res; }
        const double t1 = ws.profile ? k_now_sec() : 0.0;
        const double rz1 = cg_sum(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            double s = 0.0;
#pragma omp simd reduction(+ : s)
            for (std::ptrdiff_t i = lo; i < hi; i++) s += rp[i] * zp[i];
            return s;
        });
        if (!(rz1 > 0.0) || !std::isfinite(rz1)) { res.breakdown = true; res.note = "preconditioner not positive definite"; return res; }
        const double be = it > 1 ? rz1 / rz : 0.0;
        cg_for(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            if (be == 0.0) for (std::ptrdiff_t i = lo; i < hi; i++) pp[i] = zp[i];
            else for (std::ptrdiff_t i = lo; i < hi; i++) pp[i] = zp[i] + be * pp[i];
        });
        rz = rz1;
        const double t2 = ws.profile ? k_now_sec() : 0.0;
        A.apply(p, w);
        const double t3 = ws.profile ? k_now_sec() : 0.0;
        const double pAp = cg_sum(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            double s = 0.0;
#pragma omp simd reduction(+ : s)
            for (std::ptrdiff_t i = lo; i < hi; i++) s += pp[i] * wp[i];
            return s;
        });
        if (!(pAp > 0.0) || !std::isfinite(pAp)) { res.breakdown = true; res.note = "operator not positive definite"; return res; }
        const double al = rz / pAp;
        if (keep && rec && (rec->P.size() + 1) * (size_t)n * sizeof(float) <= REC_MAX) {
            rec->P.emplace_back((size_t)n);
            rec->pAp.push_back(pAp);
            float *d = rec->P.back().data();
            cg_for(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) d[i] = (float)pp[i]; });
        }
        const double rr = cg_sum(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            double s = 0.0;
#pragma omp simd reduction(+ : s)
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                xp[i] += al * pp[i];
                const double v = rp[i] - al * wp[i];
                rp[i] = v;
                s += v * v;
            }
            return s;
        });
        if (ws.profile) {
            const double t4 = k_now_sec();
            ws.t_M += t1 - t0; ws.t_A += t3 - t2; ws.t_orth += (t2 - t1) + (t4 - t3);
        }
        res.iters = it;
        res.final_res = std::sqrt(rr);
        res.rel_res = res.final_res / bn;
        g.push_back(al * rz);
        res.energy += al * rz;
        if (!std::isfinite(rr)) { res.breakdown = true; res.note = "non-finite residual"; return res; }
        const size_t ng = g.size();
        bool low = false;
        if (ng > 2 && opt.etol > 0.0 && res.rel_res < rmin) {
            // The error is the sum of all terms still to come (Z. Strakos, P. Tichy, On error estimation in the conjugate
            // gradient method, ETNA 13 (2002) 56-80). The last two stand for it while they fall fast. Where they fall
            // slowly, the rate over the last fifth of the iterations tells how much is left.
            const double most = opt.etol * opt.etol * (all_energy() + opt.energy0);
            low = g[ng - 1] + g[ng - 2] <= most;
            const size_t w = std::max<size_t>(2, (ng - first) / 5);
            if (low && ng - first >= 2 * w) {
                double now = 0.0, before = 0.0;
                for (size_t j = 1; j <= w; j++) { now += g[ng - j]; before += g[ng - w - j]; }
                low = now < before && now * now <= most * (before - now);
            }
        }
        if (opt.may_quit) {
            if (opt.etol > 0.0 && ng - first >= 10) { // the sum of the terms still to come, from the last fifth and the one before
                const size_t w = std::max<size_t>(2, (ng - first) / 5);
                double now = 0.0, before = 0.0;
                for (size_t j = 1; j <= w; j++) { now += g[ng - j]; before += g[ng - w - j]; }
                const double left = now < before ? std::max(now, now * now / (before - now)) : before + now;
                ws.rel = std::min(1.0, std::sqrt(left / std::max(all_energy() + opt.energy0, 1e-300)));
            } else if (!(opt.etol > 0.0)) ws.rel = res.rel_res;
        }
        if (opt.verbose) std::fprintf(stderr, "    cg it %d: rel res %.3e, energy term %.3e\n", it, res.rel_res, std::sqrt(g[ng - 1] / res.energy));
        if (res.rel_res <= opt.tol || low) { res.converged = true; break; }
        rmin = std::min(rmin, res.rel_res);
    }
    res.energy = all_energy();
    if (keep && rec && res.converged) rec->rel_res = std::max(rec->rel_res, res.final_res / b_norm);
    return res;
}

void EisenstatWalker::reset(double init_eta)
{
    eta_prev = std::clamp(init_eta, eta_min, eta_max);
    res_prev = 0.0;
    has_prev = false;
}

double EisenstatWalker::next(double res_curr, double newton_tol_abs)
{
    double eta = eta_max;
    if (has_prev && res_prev > 0.0 && res_curr > 0.0) {
        const double ratio = res_curr / res_prev;
        const double eta_a = gamma * std::pow(ratio, alpha);
        const double safeguard = gamma * std::pow(eta_prev, alpha);
        eta = (safeguard > 0.1) ? std::max(eta_a, safeguard) : eta_a;
    }
    // Avoid oversolving once close to the Newton target: allow relaxing up to 0.04 when already near target
    double floor_eta = eta_min;
    if (res_curr > 0.0 && newton_tol_abs > 0.0) {
        floor_eta = std::max(eta_min, std::min(std::max(eta_max, 0.04), 0.25 * newton_tol_abs / res_curr));
    }
    eta = std::clamp(eta, floor_eta, std::max(eta_max, floor_eta));
    eta_prev = eta;
    res_prev = res_curr;
    has_prev = true;
    return eta;
}

double tridiag_lmax(const double *al, const double *be, int m, int halvings)
{
    double lo = 0, hi = 0;
    for (int i = 0; i < m; i++) {
        lo = std::max(lo, al[i]);
        hi = std::max(hi, al[i] + (i ? std::fabs(be[i - 1]) : 0.0) + (i + 1 < m ? std::fabs(be[i]) : 0.0));
    }
    for (int it = 0; it < halvings; it++) {
        const double x = 0.5 * (lo + hi);
        int below = 0; double d = 1.0;
        for (int i = 0; i < m; i++) {
            d = al[i] - x - (i ? be[i - 1] * be[i - 1] / d : 0.0);
            if (d == 0.0) d = 1e-300;
            below += d < 0.0;
        }
        if (below == m) hi = x; else lo = x;
    }
    return 0.5 * (lo + hi);
}

} // namespace fs
