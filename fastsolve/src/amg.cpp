// Smoothed aggregation AMG (AMGCL, MIT licence, vendored in third_party/amgcl) behind the LinOp interface.
// Kept in its own translation unit: the AMGCL templates are slow to compile.
#define AMGCL_NO_BOOST
#include "fastsolve.hpp"
#include "spchol.hpp"
#include "helper.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <memory>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <thread>
#include <tuple>
#include <omp.h>
#if defined(__F16C__) || defined(__AVX__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include <chrono>
#include <cstdio>

#include <Eigen/Dense>

#include <amgcl/adapter/crs_tuple.hpp>
#define private public // FS_AMG_OWN: the own two-level cycle reads the levels of amgcl::amg
#include <amgcl/amg.hpp>
#undef private
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/chebyshev.hpp>

namespace fs {

typedef amgcl::backend::builtin<double> Backend;

#ifdef __F16C__
static inline __m256 fm256(__m256 a, __m256 b, __m256 c)
{
#ifdef __FMA__
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
static inline __m128 fm128(__m128 a, __m128 b, __m128 c)
{
#ifdef __FMA__
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}
#endif

// Chebyshev-Jacobi smoother for the AMG levels: the polynomial of amgcl::relaxation::chebyshev with scale = true
// (same window, same coefficients), but the pre-smoothing pass knows that it starts from x = 0. AMGCL clears x
// before the first pre-smoothing pass of every level, so its residual there is a matvec that returns b: with degree 3
// that is 1 matvec in 7 per level and V cycle. Valid for npre = 1, ncycle = 1, pre_cycles = 1 only (zero_pre says so).
// kind 4: the fourth-kind Chebyshev polynomial on [0, hi] (experiment, FS_AMG_KIND=4).
// dense_below > 0: a level of at most that many rows, which is the coarsest one, is solved in the pre-smoothing pass and its
// post-smoothing pass does nothing: by an explicit inverse up to dense_max rows, by a sparse factor above. A Cholesky factor
// of A + 1e-10 of the mean diagonal is the fallback where the inverse fails. The right hand side of a singular model has no
// nullspace part there beyond rounding, and CG does not see a nullspace part of the correction.
struct AProf { // FS_PROF=1: the smoother and coarsest-solve slices of the tet4-level V cycle, printed at exit
    bool on = std::getenv("FS_PROF") != nullptr;
    double first = 0, blk = 0, csr = 0, axpy = 0, dir = 0; long ns = 0, nd = 0;
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    ~AProf()
    {
        if (on && (ns || nd))
            std::fprintf(stderr, "prof: amg smoother passes %ld: zero-start vmul+copy %.1f ms, float block passes %.1f, csr residual+vmul %.1f, x += p %.1f; coarsest solves %ld, %.1f ms (cycle residual, R, P = coarse minus these)\n",
                         ns, 1e3 * first, 1e3 * blk, 1e3 * csr, 1e3 * axpy, nd, 1e3 * dir);
    }
} g_aprof;
struct GeoState;
template <class T> struct Direct;
template <class T, class V1, class V2> void sn_apply(const Direct<T> &d, const V1 &b, V2 &x);
static bool sn_coarse(const Csr &A, bool re, bool f32, int threads, std::shared_ptr<Direct<float>> &sn32, std::shared_ptr<Direct<double>> &sn64, bool singular, const std::vector<double> *B = nullptr, int ncols = 0);

// The dense inverse of the coarsest level, stored in float. The matrix, its shift and the rank-k null space terms are made
// from the float64 entries; f64: the inverse too, and only the result is rounded (else the error of float32 entries times
// the condition of the level stays in it, whatever precision inverts them). !f64: the factor runs in float32, as fast as before.
// nk > 0: (A + s Q Q')^-1 - (1/s) Q Q', the pseudo-inverse; a failed factor is tried once more in float64 with 1e-6 s added.
template <class P, class C, class V>
static bool coarse_inverse(size_t n, const P *ptr, const C *col, const V *val, const std::vector<double> &nq, int nk, bool singular, bool f64,
                           std::vector<float> &out)
{
    if (n == 0) return false;
    std::vector<double> A(n * n, 0.0);
    double tr = 0;
    for (size_t i = 0; i < n; i++)
        for (auto j = ptr[i]; j < ptr[i + 1]; j++) {
            A[i * n + (size_t)col[j]] = (double)val[j];
            if ((size_t)col[j] == i) tr += (double)val[j];
        }
    for (size_t i = 0; i < n; i++)
        for (size_t j = i + 1; j < n; j++) A[i * n + j] = A[j * n + i] = 0.5 * (A[i * n + j] + A[j * n + i]);
    const double s = tr > 0 ? tr / (double)n : 1.0;
    for (int c = 0; c < nk; c++) {
        const double *q = &nq[(size_t)c * n];
        for (size_t i = 0; i < n; i++) {
            const double si = s * q[i];
            double *row = &A[i * n];
            for (size_t j = 0; j < n; j++) row[j] += si * q[j];
        }
    }
    if (nk == 0 && singular)
        for (size_t i = 0; i < n; i++) A[i * n + i] += (f64 ? 1e-10 : 1e-5) * s;
    auto invert = [&](bool wide) {
        if (wide) {
            std::vector<double> W(A);
            if (!spd_invert((int)n, W.data())) return false;
            for (int c = 0; c < nk; c++) {
                const double *q = &nq[(size_t)c * n];
                for (size_t i = 0; i < n; i++) {
                    const double si = q[i] / s;
                    double *row = &W[i * n];
                    for (size_t j = 0; j < n; j++) row[j] -= si * q[j];
                }
            }
            out.assign(W.begin(), W.end());
            return true;
        }
        out.assign(A.begin(), A.end());
        if (!spd_invert((int)n, out.data())) return false;
        for (int c = 0; c < nk; c++) {
            const double *q = &nq[(size_t)c * n];
            for (size_t i = 0; i < n; i++) {
                const double si = q[i] / s;
                float *row = &out[i * n];
                for (size_t j = 0; j < n; j++) row[j] -= (float)(si * q[j]);
            }
        }
        return true;
    };
    if (invert(f64)) return true;
    if (nk == 0) return false;
    for (size_t i = 0; i < n; i++) A[i * n + i] += 1e-6 * s;
    return invert(true);
}
static void dense_mv_f32(int n, const float *Ainv, const float *x, float *y);
static void geo_get_nullspace(const GeoState *st, size_t n, std::vector<double> &nq, int &nk_null);

// The smoother's coefficients for the largest eigenvalue hi, with room above it.
static void cheb_window(double hi, double lower, double room, unsigned degree, int kind, std::vector<double> &al, std::vector<double> &be)
{
    const double lo = hi * lower;
    hi *= room;
    const double d = 0.5 * (hi + lo), c = 0.5 * (hi - lo);
    al.resize(degree); be.resize(degree);
    for (unsigned k = 0; k < degree; ++k) {
        if (kind == 4) {
            al[k] = k == 0 ? 4.0 / (3.0 * hi) : (8.0 * k + 4.0) / (2.0 * k + 3.0) / hi;
            be[k] = k == 0 ? 0.0 : (2.0 * k - 1.0) / (2.0 * k + 3.0);
        } else if (k == 0) {
            al[k] = 1.0 / d; be[k] = 0.0;
        } else {
            al[k] = k == 1 ? 2 * d / (2 * d * d - c * c) : 1.0 / (d - 0.25 * al[k - 1] * c * c);
            be[k] = al[k] * d - 1.0;
        }
    }
}

template <class B> class ChebZero {
  public:
    typedef typename B::value_type value_type;
    typedef typename B::vector vector;
    struct params {
        unsigned degree = 3;
        float higher = 1.0f, lower = 1.0f / 30;
        int power_iters = 0, kind = 1;
        bool zero_pre = true;
        unsigned dense_below = 0, dense_max = 800;
        bool stats = false;
        int sn = 2, sn_thr = 1; // coarsest sparse factor: 1 float64, 2 float32; its threads
        unsigned bsr32_min = 0; // > 0: levels of at least this many rows smooth with a float32 3x3-block copy of the matrix
        bool singular = false;
        bool dense_inv = true; // explicit dense inverse for coarsest <= dense_max
        std::shared_ptr<GeoState> geo_st;
    } prm;

    template <class Matrix>
    ChebZero(const Matrix &A, const params &prm_, const typename B::params &bprm)
        : prm(prm_), p(B::create_vector(amgcl::backend::rows(A), bprm)), r(B::create_vector(amgcl::backend::rows(A), bprm))
    {
        bp = bprm;
        build(A, false);
    }
    typename B::params bp;
    // re: new values on the pattern of the last build (warm mode 2): the symbolic factor and the block pattern are kept
    template <class Matrix> void build(const Matrix &A, bool re)
    {
        const auto tb0 = std::chrono::steady_clock::now();
        double tbl[4] = {0, 0, 0, 0};
        auto blap = [&](int k) { tbl[k] = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count(); };
        M = B::copy_vector(diagonal(A, /*invert*/ true), bp);
        const size_t n = amgcl::backend::rows(A);
        blap(0);
        M32.resize(n);
        for (size_t i = 0; i < n; i++) M32[i] = (float)(*M)[i];
        if (n > prm.dense_max && n <= prm.dense_below) { // too large for a dense factor: sparse Cholesky, same shift
            const auto t0 = std::chrono::steady_clock::now();
            Csr C;
            C.n = (int)n;
            C.ptr.assign(A.ptr, A.ptr + n + 1);
            C.col.assign(A.col, A.col + A.ptr[n]);
            C.val.assign(A.val, A.val + A.ptr[n]);
            const int snt = prm.sn_thr > 0 ? prm.sn_thr : (n >= 4000 ? 4 : 1);
            dense = sn_coarse(C, re, prm.sn == 2, snt, sn32, sn64, prm.singular);
            if (prm.stats)
                std::fprintf(stderr, "coarsest level: %zu rows, sparse Cholesky (%s) %s, %.2f ms\n", n, sn32 ? "float32" : "float64",
                             dense ? "ok" : "failed", 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        } else if (n > 0 && n <= prm.dense_below) {
            const auto t0 = std::chrono::steady_clock::now();
            dinv_n = (int)n;
            if (!re && prm.singular && prm.geo_st) geo_get_nullspace(prm.geo_st.get(), n, dinv_nq, dinv_nk);
            bool inv_ok = false;
            if (prm.dense_inv) {
                const bool use_f64 = (std::getenv("FS_DENSE_F64") && std::atoi(std::getenv("FS_DENSE_F64")) != 0);
                inv_ok = coarse_inverse(n, A.ptr, A.col, A.val, dinv_nq, dinv_nk, prm.singular, use_f64, dinv_mat);
                if (inv_ok) {
                    dense = true;
                    has_dinv = true;
                    dinv_fb.resize(n);
                    dinv_fx.resize(n);
                } else {
                    dinv_mat.clear();
                    has_dinv = false;
                }
                if (prm.stats || g_aprof.on)
                    std::fprintf(stderr, "coarsest level: %zu rows, dense inverse (%s%s) %s, %.2f ms\n", n,
                                 use_f64 ? "f64" : "f32", dinv_nk > 0 ? "+nullproj" : "", inv_ok ? "ok" : "failed",
                                 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            if (!inv_ok) {
                Eigen::MatrixXd D = Eigen::MatrixXd::Zero(n, n);
                double tr = 0;
                for (size_t i = 0; i < n; i++)
                    for (auto j = A.ptr[i]; j < A.ptr[i + 1]; j++) {
                        D(i, A.col[j]) = A.val[j];
                        if ((size_t)A.col[j] == i) tr += A.val[j];
                    }
                D = (0.5 * (D + D.transpose())).eval();
                D.diagonal().array() += 1e-10 * tr / n;
                llt.compute(D);
                dense = llt.info() == Eigen::Success;
            }
        }
        blap(1);
        if (!dense && prm.bsr32_min > 0 && n >= prm.bsr32_min && n % 3 == 0) { // 2.6 times less memory per residual
            const std::ptrdiff_t nb = (std::ptrdiff_t)(n / 3);
            const std::ptrdiff_t none = std::numeric_limits<std::ptrdiff_t>::max();
            const bool refill = re && bval && (std::ptrdiff_t)bptr.size() == nb + 1;
            if (!refill) bptr.assign(nb + 1, 0);
            for (int pass = refill ? 1 : 0; pass < 2; pass++) {
#pragma omp parallel for schedule(static)
                for (std::ptrdiff_t I = 0; I < nb; I++) {
                    std::ptrdiff_t j[3], e[3], o = pass ? bptr[I] : 0;
                    for (int q = 0; q < 3; q++) { j[q] = A.ptr[3 * I + q]; e[q] = A.ptr[3 * I + q + 1]; }
                    for (;;) { // merge the three rows' block columns (a row out of order only repeats a block)
                        std::ptrdiff_t c = none;
                        for (int q = 0; q < 3; q++)
                            if (j[q] < e[q]) c = std::min(c, (std::ptrdiff_t)(A.col[j[q]] / 3));
                        if (c == none) break;
                        if (pass) {
                            bcol[o] = (int)c;
                            for (int t = 0; t < 9; t++) bval[9 * o + t] = 0.0f;
                        }
                        for (int q = 0; q < 3; q++)
                            for (; j[q] < e[q] && A.col[j[q]] / 3 == c; j[q]++)
                                if (pass) bval[9 * o + 3 * q + A.col[j[q]] % 3] += (float)A.val[j[q]];
                        o++;
                    }
                    if (!pass) bptr[I + 1] = o;
                }
                if (!pass) {
                    for (std::ptrdiff_t I = 0; I < nb; I++) bptr[I + 1] += bptr[I];
                    bcol.resize(bptr[nb]);
                    bval.reset(new float[9 * (size_t)bptr[nb]]); // not zeroed here: first touched by the threads that fill it
                }
            }
        }
        blap(2);
        // Round 18: on a level that has the float32 block copy the power iteration runs on it (2.6 times less memory per
        // product than the float64 CSR, same estimate: the Rayleigh quotient of D^-1 A after power_iters steps).
        // FS_AMG_RHO32=0: AMGCL's iteration on the CSR. A factorized level needs no estimate.
        static const bool rho32 = !(std::getenv("FS_AMG_RHO32") && std::atoi(std::getenv("FS_AMG_RHO32")) == 0);
        double hi = 1.0;
        if (dense) {
        } else if (rho32 && bval && prm.power_iters > 0 && n % 3 == 0 && bptr.size() == n / 3 + 1) {
            const std::ptrdiff_t nb = (std::ptrdiff_t)(n / 3);
            std::unique_ptr<float[]> pb(new float[n]), ps(new float[n]);
            float *b = pb.get(), *sv = ps.get();
            const float *bv = bval.get();
            double nrm = 0;
#pragma omp parallel for schedule(static) reduction(+ : nrm)
            for (std::ptrdiff_t I = 0; I < nb; I++)
                for (int q = 0; q < 3; q++) {
                    uint64_t z = (uint64_t)(3 * I + q) * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull; // fixed start vector
                    z ^= z >> 31; z *= 0xBF58476D1CE4E5B9ull; z ^= z >> 29;
                    const float v = (float)((double)(z >> 11) / 9007199254740992.0 - 0.5);
                    b[3 * I + q] = v; nrm += (double)v * v;
                }
            for (int it = 0; it < prm.power_iters; it++) {
                const float inv = (float)(1.0 / std::sqrt(nrm));
                double num = 0, nn2 = 0;
#pragma omp parallel for schedule(static) reduction(+ : num, nn2)
                for (std::ptrdiff_t I = 0; I < nb; I++) {
                    float y0 = 0, y1 = 0, y2 = 0;
                    for (std::ptrdiff_t j = bptr[I]; j < bptr[I + 1]; j++) {
                        const float *a = bv + 9 * j, *x = b + 3 * (std::ptrdiff_t)bcol[j];
                        y0 += a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
                        y1 += a[3] * x[0] + a[4] * x[1] + a[5] * x[2];
                        y2 += a[6] * x[0] + a[7] * x[1] + a[8] * x[2];
                    }
                    y0 *= inv * (float)(*M)[3 * I]; y1 *= inv * (float)(*M)[3 * I + 1]; y2 *= inv * (float)(*M)[3 * I + 2];
                    sv[3 * I] = y0; sv[3 * I + 1] = y1; sv[3 * I + 2] = y2;
                    num += (double)inv * ((double)y0 * b[3 * I] + (double)y1 * b[3 * I + 1] + (double)y2 * b[3 * I + 2]);
                    nn2 += (double)y0 * y0 + (double)y1 * y1 + (double)y2 * y2;
                }
                hi = std::fabs(num);
                nrm = nn2;
                std::swap(b, sv);
            }
        } else
            hi = amgcl::backend::spectral_radius<true>(A, prm.power_iters);
        if (g_aprof.on) std::fprintf(stderr, "prof: smoother spectral radius estimate %.6g (%zu rows)\n", hi, n);
        blap(3);
        if (g_aprof.on) std::fprintf(stderr, "prof: smoother build %zu rows: diagonal at %.1f ms, factor at %.1f, bsr32 at %.1f, spectral radius at %.1f\n", n, tbl[0], tbl[1], tbl[2], tbl[3]);
        cheb_window(hi, prm.lower, prm.higher, prm.degree, prm.kind, al, be);
    }
    template <class Matrix, class V1, class V2, class V3> void apply_pre(const Matrix &A, const V1 &rhs, V2 &x, V3 &) const
    {
        if (dense) direct(rhs, x);
        else solve(A, rhs, x, prm.zero_pre);
    }
    template <class Matrix, class V1, class V2, class V3> void apply_post(const Matrix &A, const V1 &rhs, V2 &x, V3 &) const
    {
        if (!dense) solve(A, rhs, x, false);
    }
    template <class Matrix, class V1, class V2> void apply(const Matrix &A, const V1 &rhs, V2 &x) const
    {
        if (dense) direct(rhs, x);
        else solve(A, rhs, x, true);
    }
    size_t bytes() const { return amgcl::backend::bytes(*p) + amgcl::backend::bytes(*r) + amgcl::backend::bytes(*M); }

    // public: own_apply (FS_AMG_OWN) reads the block copy and `dense`
    std::shared_ptr<typename B::matrix_diagonal> M;
    mutable std::shared_ptr<vector> p, r;
    std::vector<double> al, be;
    Eigen::LLT<Eigen::MatrixXd> llt;
    std::shared_ptr<Direct<float>> sn32;
    std::shared_ptr<Direct<double>> sn64;
    bool dense = false, has_dinv = false;
    int dinv_n = 0, dinv_nk = 0;
    std::vector<float> dinv_mat;
    std::vector<double> dinv_nq;
    mutable std::vector<float> dinv_fb, dinv_fx;
    std::vector<std::ptrdiff_t> bptr; // float32 3x3-block copy of the level's matrix (empty: not used)
    std::vector<int> bcol;
    std::unique_ptr<float[]> bval;
    std::vector<float> M32; // float32 copy of M (inverse diagonal)

    template <class V1, class V2> void direct(const V1 &b, V2 &x) const
    {
        const double tp0 = g_aprof.on ? AProf::now() : 0;
        struct Tp { double t0; ~Tp() { if (g_aprof.on) { g_aprof.dir += AProf::now() - t0; g_aprof.nd++; } } } tp{tp0};
        if (has_dinv) {
            const int n = dinv_n;
            for (int i = 0; i < n; i++) dinv_fb[i] = (float)b[i];
            dense_mv_f32(n, dinv_mat.data(), dinv_fb.data(), dinv_fx.data());
            for (int i = 0; i < n; i++) x[i] = (typename std::remove_reference<decltype(x[0])>::type)dinv_fx[i];
            return;
        }
        if (sn32) { sn_apply(*sn32, b, x); return; }
        if (sn64) { sn_apply(*sn64, b, x); return; }
        const Eigen::Index n = llt.rows();
        Eigen::VectorXd v(n);
        for (Eigen::Index i = 0; i < n; i++) v[i] = b[i];
        llt.solveInPlace(v);
        for (Eigen::Index i = 0; i < n; i++) x[i] = v[i];
    }
    template <class Matrix, class V1, class V2> void solve(const Matrix &A, const V1 &b, V2 &x, bool zero) const
    {
        namespace bk = amgcl::backend;
        const bool pon = g_aprof.on;
        if (pon) g_aprof.ns++;
        const std::ptrdiff_t n = (std::ptrdiff_t)amgcl::backend::rows(A);
        const bool spin = fsspin::threads() > 1 && n >= 4096;
        for (unsigned k = 0; k < prm.degree; ++k) {
            const double tq0 = pon ? AProf::now() : 0;
            if (k == 0 && zero) { // r = b: p = al0 M b, x = p in one fused pass
                const double a0 = al[0];
                const double *Mv = M->data(), *bv = b.data();
                double *pv = p->data(), *xv = x.data();
                if (spin) {
                    auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                        for (std::ptrdiff_t i = lo; i < hi; i++) { const double v = a0 * Mv[i] * bv[i]; pv[i] = v; xv[i] = v; }
                    };
                    fsspin::prange(n, g);
                } else {
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
                    for (std::ptrdiff_t i = 0; i < n; i++) { const double v = a0 * Mv[i] * bv[i]; pv[i] = v; xv[i] = v; }
                }
                if (pon) g_aprof.first += AProf::now() - tq0;
                continue;
            }
            if (bval) { // p = al M (b - A x) + be p in one pass over the block copy
                const std::ptrdiff_t nb = (std::ptrdiff_t)bptr.size() - 1;
                const double a = al[k], bb = be[k];
                const double *Mv = M->data(), *bv = b.data(), *xv = x.data();
                double *pv = p->data(), *xw = x.data();
                const std::ptrdiff_t *bp = bptr.data();
                const int *bc = bcol.data();
                const float *bvv = bval.get();
                auto body = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t I = lo; I < hi; I++) {
                        double s0 = bv[3 * I], s1 = bv[3 * I + 1], s2 = bv[3 * I + 2];
                        for (std::ptrdiff_t o = bp[I]; o < bp[I + 1]; o++) {
                            const float *v = &bvv[9 * (size_t)o];
                            const std::ptrdiff_t c = 3 * (std::ptrdiff_t)bc[o];
                            const double x0 = xv[c], x1 = xv[c + 1], x2 = xv[c + 2];
                            s0 -= v[0] * x0 + v[1] * x1 + v[2] * x2;
                            s1 -= v[3] * x0 + v[4] * x1 + v[5] * x2;
                            s2 -= v[6] * x0 + v[7] * x1 + v[8] * x2;
                        }
                        pv[3 * I] = a * Mv[3 * I] * s0 + bb * pv[3 * I];
                        pv[3 * I + 1] = a * Mv[3 * I + 1] * s1 + bb * pv[3 * I + 1];
                        pv[3 * I + 2] = a * Mv[3 * I + 2] * s2 + bb * pv[3 * I + 2];
                    }
                };
                if (spin) fsspin::prange(nb, body);
                else {
#pragma omp parallel for schedule(static)
                    for (std::ptrdiff_t I = 0; I < nb; I++) body(I, I + 1);
                }
                const double tq1 = pon ? AProf::now() : 0;
                if (spin) {
                    auto addp = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) xw[i] += pv[i]; };
                    fsspin::prange(n, addp);
                } else {
                    bk::axpby(1.0, *p, 1.0, x);
                }
                if (pon) { g_aprof.blk += tq1 - tq0; g_aprof.axpy += AProf::now() - tq1; }
                continue;
            }
            bk::residual(b, A, x, *r);
            bk::vmul(al[k], *M, *r, be[k], *p);
            const double tq1 = pon ? AProf::now() : 0;
            bk::axpby(1.0, *p, 1.0, x);
            if (pon) { g_aprof.csr += tq1 - tq0; g_aprof.axpy += AProf::now() - tq1; }
        }
    }
};

typedef amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, ChebZero> AmgCheb;

// Geometric rigid-mode aggregation as an AMGCL coarsening: nodes binned
// on a uniform grid (about `target` nodes per occupied bin, edge doubled per level), a bin split into its connected
// pieces, pieces under min_nodes joined to their largest neighbour, the k rigid modes fitted per aggregate (Gram matrix,
// Jacobi eigenvalues, dependent columns dropped), one damped Jacobi step on the prolongator, Galerkin product.
// The solid body of each node of the matrix an OrderedAmg hands to its Amg, null for one body (body_labels)
static thread_local const std::vector<int> *amg_bodies = nullptr;

struct GeoState {
    std::vector<int> body; // node of the current level -> its solid body, empty: one body
    // left by transfer_operators for coarse_operator when the prolongator is the unsmoothed tentative one
    bool g_ok = false; int64_t g_n = 0, g_nc = 0; std::vector<int32_t> g_agg, g_dn, g_nk, g_base;
    std::vector<double> B, X; // candidates (n x k, row-major), node coordinates (3 per node) of the current level
    std::vector<int32_t> dn;  // dof -> node of the current level
    int64_t nn = 0;
    int k = 6, min_nodes = 4, level = 0;
    double h = 0, target = 8;
    bool smooth = true, row1 = true;
    double over = 1, cur_over = 1; // FS_GEO_OVER: scale of the coarse correction (the Galerkin matrix is divided by it)
    double l1_target_rows = 0, l1_over = 1.5; // three levels: the rows aimed at below the first, and their over-correction
    bool l1_smooth = false;
    std::vector<double> level_over; // per-level over-correction saved for warm mode 2 refresh
};

// nq: an orthonormal basis (n values per vector) of the ncols columns of B, dependent ones left out
static void orthonormalize_cols(const std::vector<double> &B, size_t n, int ncols, std::vector<double> &nq, int &nk_null)
{
    nq.clear(); nk_null = 0;
    if (ncols <= 0 || n == 0 || B.size() != n * (size_t)ncols) return;
    std::vector<double> v(n);
    for (int c = 0; c < ncols; c++) {
        for (size_t i = 0; i < n; i++) v[i] = B[i * (size_t)ncols + c];
        for (int j = 0; j < nk_null; j++) {
            const double *qj = &nq[(size_t)j * n];
            double d = 0; for (size_t i = 0; i < n; i++) d += qj[i] * v[i];
            for (size_t i = 0; i < n; i++) v[i] -= d * qj[i];
        }
        double n2 = 0; for (size_t i = 0; i < n; i++) n2 += v[i] * v[i];
        if (n2 > 1e-24) {
            const double inv = 1.0 / std::sqrt(n2);
            const size_t off = nq.size();
            nq.resize(off + n);
            for (size_t i = 0; i < n; i++) nq[off + i] = v[i] * inv;
            nk_null++;
        }
    }
}

static void geo_get_nullspace(const GeoState *st, size_t n, std::vector<double> &nq, int &nk_null)
{
    nq.clear(); nk_null = 0;
    if (st) orthonormalize_cols(st->B, n, st->k, nq, nk_null);
}

static void geo_eig_sym(int k, double *G, double *w, double *V)
{ // cyclic Jacobi: G = V diag(w) V', G is destroyed
    for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) V[i * k + j] = i == j;
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0, dg = 0;
        for (int i = 0; i < k; i++) { dg += G[i * k + i] * G[i * k + i]; for (int j = i + 1; j < k; j++) off += G[i * k + j] * G[i * k + j]; }
        if (off <= 1e-30 * dg) break;
        for (int p = 0; p < k; p++) for (int q = p + 1; q < k; q++) {
            double apq = G[p * k + q]; if (apq == 0.0) continue;
            double th = (G[q * k + q] - G[p * k + p]) / (2 * apq), t = (th >= 0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(t * t + 1), s = t * c;
            for (int i = 0; i < k; i++) { double a = G[i * k + p], b = G[i * k + q]; G[i * k + p] = c * a - s * b; G[i * k + q] = s * a + c * b; }
            for (int i = 0; i < k; i++) { double a = G[p * k + i], b = G[q * k + i]; G[p * k + i] = c * a - s * b; G[q * k + i] = s * a + c * b; }
            for (int i = 0; i < k; i++) { double a = V[i * k + p], b = V[i * k + q]; V[i * k + p] = c * a - s * b; V[i * k + q] = s * a + c * b; }
        }
    }
    for (int i = 0; i < k; i++) w[i] = G[i * k + i];
}

static int64_t geo_keys(const std::vector<double> &X, int64_t nn, const double lo[3], const double hi[3],
                        double h, std::vector<int64_t> &key, std::vector<int64_t> &tab, std::vector<uint32_t> &tag, uint32_t &epoch)
{
    const double invh = 1.0 / h;
    const int64_t s1 = (int64_t)std::floor((hi[1] - lo[1]) * invh) + 2;
    const int64_t s2 = (int64_t)std::floor((hi[2] - lo[2]) * invh) + 2;
    key.resize((size_t)nn);
#pragma omp parallel for schedule(static) if (nn > 8192)
    for (int64_t i = 0; i < nn; i++) {
        const int64_t g0 = (int64_t)std::floor((X[3 * i] - lo[0]) * invh);
        const int64_t g1 = (int64_t)std::floor((X[3 * i + 1] - lo[1]) * invh);
        const int64_t g2 = (int64_t)std::floor((X[3 * i + 2] - lo[2]) * invh);
        key[i] = (g0 * s1 + g1) * s2 + g2;
    }
    // Bins in use: a mark per bin of the box; only a part that fills very little of its box needs the hash table
    const double bins = (std::floor((hi[0] - lo[0]) * invh) + 2) * (double)s1 * (double)s2;
    if (bins <= 4.0 * (double)nn) {
        std::vector<char> mark((size_t)bins, 0);
#pragma omp parallel for schedule(static) if (nn > 8192)
        for (int64_t i = 0; i < nn; i++) {
            char &m = mark[(size_t)key[i]], v;
#pragma omp atomic read
            v = m;
            if (!v) {
#pragma omp atomic write
                m = 1;
            }
        }
        return (int64_t)std::count(mark.begin(), mark.end(), (char)1);
    }
    if (tab.empty()) {
        size_t cap = 64; while (cap < 2 * (size_t)nn) cap <<= 1;
        tab.resize(cap);
        tag.assign(cap, 0);
        epoch = 0;
    }
    const size_t mask = tab.size() - 1;
    int sh = 64; for (size_t c = tab.size(); c > 1; c >>= 1) sh--;
    const uint32_t ep = ++epoch;
    int64_t occ = 0;
    for (int64_t i = 0; i < nn; i++) {
        const int64_t k = key[i];
        size_t hh = (size_t)(((uint64_t)k * 0x9E3779B97F4A7C15ull) >> sh);
        while (tag[hh] == ep && tab[hh] != k) hh = (hh + 1) & mask;
        if (tag[hh] != ep) { tag[hh] = ep; tab[hh] = k; occ++; }
    }
    return occ;
}

template <class Bk> struct GeoAgg {
    struct params { std::shared_ptr<GeoState> st; } prm;
    GeoAgg(const params &p = params()) : prm(p) {}

    template <class Matrix> std::tuple<std::shared_ptr<Matrix>, std::shared_ptr<Matrix>> transfer_operators(const Matrix &A)
    {
        GeoState &S = *prm.st;
        const bool prof = std::getenv("FS_PROF") != nullptr;
        const auto tp0 = std::chrono::steady_clock::now();
        auto lap = [&](const char *what) { if (prof) std::fprintf(stderr, "prof: geo %s at %.1f ms (%lld rows)\n", what, 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count(), (long long)A.nrows); };
        const int k = S.k;
        const int64_t n = (int64_t)A.nrows;
        int64_t nn = S.nn;
        const bool lvl_smooth = (S.level == 0) ? S.smooth : S.l1_smooth;
        S.cur_over = (S.level == 0) ? S.over : S.l1_over;
        S.level_over.push_back(S.cur_over);
        if (S.level >= 1 && S.l1_target_rows > 0) {
            S.h = 0;
            S.target = std::max(2.0, (double)nn * k / (0.85 * S.l1_target_rows));
        }
        std::vector<double> &B = S.B, &X = S.X;
        std::vector<int32_t> &dn = S.dn;
        std::vector<int64_t> key, htab;
        std::vector<uint32_t> htag;
        uint32_t hepoch = 0;
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (int64_t i = 0; i < nn; i++) for (int d = 0; d < 3; d++) { lo[d] = std::min(lo[d], X[3 * i + d]); hi[d] = std::max(hi[d], X[3 * i + d]); }
        if (S.h == 0) {
            double em = std::max(hi[0] - lo[0], std::max(hi[1] - lo[1], hi[2] - lo[2])), vol = 1;
            for (int d = 0; d < 3; d++) vol *= std::max(hi[d] - lo[d], 1e-9 * em);
            S.h = std::cbrt(vol * S.target / (double)nn);
            for (int it = 0; it < 3; it++) { int64_t occ = geo_keys(X, nn, lo, hi, S.h, key, htab, htag, hepoch); S.h *= std::cbrt(S.target * (double)occ / (double)nn); }
        }
        geo_keys(X, nn, lo, hi, S.h, key, htab, htag, hepoch);
        // connected pieces of each bin: union-find, the root of a piece is its lowest node
        std::vector<int32_t> par(nn); for (int64_t i = 0; i < nn; i++) par[i] = (int32_t)i;
        auto find = [&](int32_t x) { while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; } return x; };
        const bool row1 = S.row1; // the rows of one node share their block pattern: its first row gives the node graph
        for (int64_t i = 0; i < n; i++) { int32_t r = dn[i]; if (row1 && i > 0 && dn[i - 1] == r) continue; int32_t cl = -1;
            for (ptrdiff_t j = A.ptr[i]; j < A.ptr[i + 1]; j++) { int32_t c = dn[A.col[j]]; if (c == cl) continue; cl = c; if (r < c && key[r] == key[c] && (S.body.empty() || S.body[r] == S.body[c])) { int32_t a = find(r), b = find(c); if (a < b) par[b] = a; else if (b < a) par[a] = b; } } }
        std::vector<int32_t> agg(nn); int64_t nagg = 0;
        for (int64_t i = 0; i < nn; i++) { int32_t r = find((int32_t)i); agg[i] = r == i ? (int32_t)nagg++ : agg[r]; }
        std::vector<int64_t> size(nagg, 0); for (int64_t i = 0; i < nn; i++) size[agg[i]]++;
        bool any_small = false; for (int64_t a = 0; a < nagg; a++) any_small |= size[a] < S.min_nodes;
        if (any_small) { // a small piece joins its largest neighbouring piece (never a smaller one: no cycles)
            std::vector<int32_t> to(nagg); for (int64_t a = 0; a < nagg; a++) to[a] = (int32_t)a;
            auto rank = [&](int32_t a) { return size[a] * nagg + a; };
            auto offer = [&](int32_t a, int32_t b) { if (size[a] < S.min_nodes && rank(b) > rank(a) && (to[a] == a || rank(b) > rank(to[a]))) to[a] = b; };
            // round 21: one offer per neighbouring node (not per scalar entry), and only where one side is small (same result)
            for (int64_t i = 0; i < n; i++) { int32_t a = agg[dn[i]]; if (row1 && i > 0 && dn[i - 1] == dn[i]) continue;
                const bool sa = size[a] < S.min_nodes; int32_t cl = -1;
                for (ptrdiff_t j = A.ptr[i]; j < A.ptr[i + 1]; j++) { const int32_t c = dn[A.col[j]]; if (c == cl) continue; cl = c;
                    if (!S.body.empty() && S.body[dn[i]] != S.body[c]) continue;
                    const int32_t b = agg[c]; if (a != b && (sa || size[b] < S.min_nodes)) { offer(a, b); offer(b, a); } } }
            std::vector<int32_t> id(nagg, -1); int64_t m = 0;
            for (int64_t a = 0; a < nagg; a++) { int32_t r = (int32_t)a; while (to[r] != r) r = to[r]; to[a] = r; }
            for (int64_t a = 0; a < nagg; a++) if (to[a] == a) id[a] = (int32_t)m++;
            for (int64_t i = 0; i < nn; i++) agg[i] = id[to[agg[i]]];
            nagg = m;
        }
        lap("aggregates");
        if (nagg >= nn) throw amgcl::error::empty_level();
        // tentative prolongator: group rows by aggregate so Gram matrices and unsmoothed R = P' run in parallel
        std::vector<int64_t> arp(nagg + 1, 0);
        for (int64_t i = 0; i < n; i++) arp[agg[dn[i]] + 1]++;
        for (int64_t a = 0; a < nagg; a++) arp[a + 1] += arp[a];
        std::vector<int32_t> arl(n);
        { std::vector<int64_t> cur(arp.begin(), arp.end() - 1); for (int64_t i = 0; i < n; i++) arl[cur[agg[dn[i]]]++] = (int32_t)i; }
        std::vector<double> G((size_t)nagg * k * k, 0.0), W((size_t)nagg * k), V((size_t)nagg * k * k);
        std::vector<int32_t> cid((size_t)nagg * k, -1), nk(nagg, 0);
#pragma omp parallel for schedule(static)
        for (int64_t a = 0; a < nagg; a++) {
            double *g = &G[(size_t)a * k * k];
            for (int64_t t = arp[a]; t < arp[a + 1]; t++) {
                const double *b = &B[(size_t)arl[t] * k];
                for (int p = 0; p < k; p++) for (int q = 0; q < k; q++) g[p * k + q] += b[p] * b[q];
            }
            double *w = &W[a * k]; geo_eig_sym(k, g, w, &V[(size_t)a * k * k]);
            double wm = 0; for (int j = 0; j < k; j++) wm = std::max(wm, w[j]);
            for (int j = 0; j < k; j++) if (w[j] > 1e-9 * wm) { cid[a * k + j] = 0; nk[a]++; }
        }
        int64_t ncoarse = 0;
        for (int64_t a = 0; a < nagg; a++) for (int j = 0; j < k; j++) if (cid[a * k + j] == 0) cid[a * k + j] = (int32_t)ncoarse++;
        if (ncoarse == 0 || ncoarse >= n) throw amgcl::error::empty_level();
        auto P = std::make_shared<Matrix>(); P->set_size(n, ncoarse, false); P->ptr[0] = 0;
        for (int64_t i = 0; i < n; i++) P->ptr[i + 1] = P->ptr[i] + nk[agg[dn[i]]];
        P->set_nonzeros(P->ptr[n]);
        std::vector<double> Bc((size_t)ncoarse * k); std::vector<int32_t> cn(ncoarse);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            int64_t a = agg[dn[i]]; const double *v = &V[(size_t)a * k * k], *w = &W[a * k], *b = &B[i * k]; ptrdiff_t o = P->ptr[i];
            for (int j = 0; j < k; j++) { int32_t c = cid[a * k + j]; if (c < 0) continue;
                double s = 0; for (int p = 0; p < k; p++) s += b[p] * v[p * k + j];
                P->col[o] = c; P->val[o++] = s / std::sqrt(w[j]); }
        }
#pragma omp parallel for schedule(static)
        for (int64_t a = 0; a < nagg; a++) for (int j = 0; j < k; j++) { int32_t c = cid[a * k + j]; if (c < 0) continue;
            cn[c] = (int32_t)a; double s = std::sqrt(W[a * k + j]); for (int p = 0; p < k; p++) Bc[(size_t)c * k + p] = s * V[(size_t)a * k * k + p * k + j]; }
        lap("tentative");
        if (lvl_smooth) { // P <- (I - omega / rho D^-1 A) P, rho from 10 power steps on D^-1 A (fixed start vector, serial norms)
            std::vector<double> dinv(n), v(n), u(n); uint64_t st = 0x9E3779B97F4A7C15ull;
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < n; i++) { dinv[i] = 1.0; for (ptrdiff_t j = A.ptr[i]; j < A.ptr[i + 1]; j++) if ((int64_t)A.col[j] == i) dinv[i] = 1.0 / A.val[j]; }
            for (int64_t i = 0; i < n; i++) { st = st * 6364136223846793005ull + 1442695040888963407ull; v[i] = (double)(st >> 11) / 9007199254740992.0 - 0.5; }
            double rho = 1;
            for (int it = 0; it < 10; it++) {
                double nv2 = 0; for (int64_t i = 0; i < n; i++) nv2 += v[i] * v[i];
                double inv = 1 / std::sqrt(nv2);
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < n; i++) { double s = 0; for (ptrdiff_t j = A.ptr[i]; j < A.ptr[i + 1]; j++) s += A.val[j] * v[A.col[j]]; u[i] = dinv[i] * s * inv; }
                double nu2 = 0; for (int64_t i = 0; i < n; i++) nu2 += u[i] * u[i];
                rho = std::sqrt(nu2); v.swap(u);
            }
            double om = (4.0 / 3.0) / rho;
            // A P by aggregate blocks: the tentative P has the nk columns of one aggregate per row
            std::vector<int32_t> base(nagg, 0);
            for (int64_t a = 0; a < nagg; a++) for (int j = k - 1; j >= 0; j--) if (cid[a * k + j] >= 0) base[a] = cid[a * k + j];
            auto Ps = std::make_shared<Matrix>(); Ps->set_size(n, ncoarse, false); Ps->ptr[0] = 0;
            for (int pass = 0; pass < 2; pass++) {
#pragma omp parallel
                {
                    std::vector<int64_t> mark(nagg, -1); std::vector<int32_t> list; std::vector<double> acc(pass ? (size_t)nagg * k : 0);
#pragma omp for schedule(static)
                    for (int64_t i = 0; i < n; i++) {
                        const int32_t a0 = agg[dn[i]]; mark[a0] = i;
                        if (!pass) {
                            ptrdiff_t c = nk[a0];
                            for (ptrdiff_t j = A.ptr[i]; j < A.ptr[i + 1]; j++) { int32_t a = agg[dn[A.col[j]]]; if (mark[a] != i) { mark[a] = i; c += nk[a]; } }
                            Ps->ptr[i + 1] = c; continue;
                        }
                        list.clear(); list.push_back(a0); for (int t = 0; t < k; t++) acc[(size_t)a0 * k + t] = 0;
                        for (ptrdiff_t j = A.ptr[i]; j < A.ptr[i + 1]; j++) {
                            const ptrdiff_t c = A.col[j]; const int32_t a = agg[dn[c]]; double *ac = &acc[(size_t)a * k];
                            if (mark[a] != i) { mark[a] = i; list.push_back(a); for (int t = 0; t < k; t++) ac[t] = 0; }
                            const double av = A.val[j], *pv = &P->val[P->ptr[c]]; const int m = nk[a];
                            for (int t = 0; t < m; t++) ac[t] += av * pv[t];
                        }
                        std::sort(list.begin(), list.end());
                        ptrdiff_t o = Ps->ptr[i]; const double s = om * dinv[i];
                        for (int32_t a : list) { const double *ac = &acc[(size_t)a * k]; const int m = nk[a];
                            for (int t = 0; t < m; t++) { Ps->col[o] = base[a] + t; Ps->val[o++] = (a == a0 ? P->val[P->ptr[i] + t] : 0.0) - s * ac[t]; } }
                    }
                }
                if (!pass) { for (int64_t i = 0; i < n; i++) Ps->ptr[i + 1] += Ps->ptr[i]; Ps->set_nonzeros(Ps->ptr[n]); }
            }
            P = Ps;
        }
        // next level: aggregates are the nodes, at their centroids
        std::vector<double> Xc(3 * (size_t)nagg, 0.0); std::vector<int64_t> cnt(nagg, 0);
        for (int64_t i = 0; i < nn; i++) { cnt[agg[i]]++; for (int d = 0; d < 3; d++) Xc[3 * (size_t)agg[i] + d] += X[3 * i + d]; }
        for (int64_t a = 0; a < nagg; a++) for (int d = 0; d < 3; d++) Xc[3 * a + d] /= (double)cnt[a];
        if (!S.body.empty()) {
            std::vector<int> bc((size_t)nagg);
            for (int64_t i = 0; i < nn; i++) bc[agg[i]] = S.body[i];
            S.body.swap(bc);
        }
        B.swap(Bc); dn.swap(cn); X.swap(Xc); S.nn = nagg; S.h *= 2; S.level++;
        S.g_ok = !lvl_smooth;
        if (S.g_ok) { // cn is now this level's row -> node map
            S.g_base.assign(nagg, 0);
            for (int64_t a = 0; a < nagg; a++) for (int j = k - 1; j >= 0; j--) if (cid[a * k + j] >= 0) S.g_base[a] = cid[a * k + j];
            S.g_nk = std::move(nk); S.g_agg = std::move(agg); S.g_dn = std::move(cn); S.g_n = n; S.g_nc = ncoarse;
        }
        lap("smoothed");
        std::shared_ptr<Matrix> R;
        if (S.g_ok) { // unsmoothed tentative P: each aggregate a owns contiguous rows [base[a], base[a]+nk[a]) of R = P' with columns arl[arp[a]..arp[a+1])
            R = std::make_shared<Matrix>();
            R->set_size(ncoarse, n, false);
            R->ptr[0] = 0;
            for (int64_t a = 0; a < nagg; a++) {
                const ptrdiff_t len = (ptrdiff_t)(arp[a + 1] - arp[a]);
                for (int q = 0; q < S.g_nk[a]; q++) R->ptr[S.g_base[a] + q + 1] = len;
            }
            for (int64_t r = 0; r < ncoarse; r++) R->ptr[r + 1] += R->ptr[r];
            R->set_nonzeros(R->ptr[ncoarse]);
#pragma omp parallel for schedule(static)
            for (int64_t a = 0; a < nagg; a++) {
                const int ka = S.g_nk[a], ba = S.g_base[a];
                const int64_t t0 = arp[a], t1 = arp[a + 1];
                for (int q = 0; q < ka; q++) {
                    ptrdiff_t o = R->ptr[ba + q];
                    for (int64_t t = t0; t < t1; t++) {
                        const int32_t i = arl[t];
                        R->col[o] = i;
                        R->val[o++] = P->val[P->ptr[i] + q];
                    }
                }
            }
        } else {
            R = amgcl::backend::transpose(*P);
        }
        lap("transposed");
        return std::make_tuple(P, R);
    }
    // Round 18: P' A P for the unsmoothed tentative P, per aggregate: every row of an aggregate has the same nk columns, so
    // the coarse block (a, b) is the sum over rows i in a of P_i' (sum over entries c in b of A_ic P_c). One pass over A,
    // k flops per entry, no A P and no sorted row merges. Same pattern and values (to rounding) as the two products.
    template <class Matrix> static std::shared_ptr<Matrix> galerkin_direct(const Matrix &A, const Matrix &P, const GeoState &S)
    {
        const int k = S.k; const int64_t n = S.g_n, nagg = (int64_t)S.g_nk.size(), nc = S.g_nc;
        const std::vector<int32_t> &agg = S.g_agg, &dn = S.g_dn, &nk = S.g_nk, &base = S.g_base;
        std::vector<int64_t> rp(nagg + 1, 0), len(nagg, 0); std::vector<int32_t> rl(n);
        for (int64_t i = 0; i < n; i++) rp[agg[dn[i]] + 1]++;
        for (int64_t a = 0; a < nagg; a++) rp[a + 1] += rp[a];
        { std::vector<int64_t> cur(rp.begin(), rp.end() - 1); for (int64_t i = 0; i < n; i++) rl[cur[agg[dn[i]]]++] = (int32_t)i; }
        auto Ac = std::make_shared<Matrix>(); Ac->set_size(nc, nc, false); Ac->ptr[0] = 0;
        for (int pass = 0; pass < 2; pass++) {
#pragma omp parallel
            {
                std::vector<int32_t> slot(nagg, -1), nb, rt; std::vector<int64_t> rstamp; std::vector<double> acc, racc;
#pragma omp for schedule(dynamic, 8)
                for (int64_t a = 0; a < nagg; a++) {
                    const int ka = nk[a]; if (ka == 0) continue;
                    nb.clear();
                    for (int64_t t = rp[a]; t < rp[a + 1]; t++) { const int64_t i = rl[t];
                        for (ptrdiff_t j = A.ptr[i]; j < A.ptr[i + 1]; j++) { const int32_t b = agg[dn[A.col[j]]]; if (slot[b] < 0 && nk[b] > 0) { slot[b] = 0; nb.push_back(b); } } }
                    std::sort(nb.begin(), nb.end());
                    if (!pass) { int64_t L = 0; for (int32_t b : nb) { L += nk[b]; slot[b] = -1; } len[a] = L; continue; }
                    const size_t ns = nb.size();
                    for (size_t s = 0; s < ns; s++) slot[nb[s]] = (int32_t)s;
                    acc.assign(ns * (size_t)k * k, 0.0); racc.assign(ns * (size_t)k, 0.0); rstamp.assign(ns, -1);
                    for (int64_t t = rp[a]; t < rp[a + 1]; t++) { const int64_t i = rl[t]; rt.clear();
                        for (ptrdiff_t j = A.ptr[i]; j < A.ptr[i + 1]; j++) {
                            const ptrdiff_t c = A.col[j]; const int32_t b = agg[dn[c]]; const int kb = nk[b]; if (kb == 0) continue;
                            const int32_t s = slot[b]; if (rstamp[s] != i) { rstamp[s] = i; rt.push_back(s); }
                            const double av = A.val[j]; const auto *pc = &P.val[P.ptr[c]]; double *ra = &racc[(size_t)s * k];
                            for (int q = 0; q < kb; q++) ra[q] += av * pc[q];
                        }
                        const auto *pi = &P.val[P.ptr[i]];
                        for (int32_t s : rt) { double *ra = &racc[(size_t)s * k], *ac = &acc[(size_t)s * k * k]; const int kb = nk[nb[s]];
                            for (int p = 0; p < ka; p++) { const double w = pi[p]; for (int q = 0; q < kb; q++) ac[p * k + q] += w * ra[q]; }
                            for (int q = 0; q < kb; q++) ra[q] = 0; }
                    }
                    for (int p = 0; p < ka; p++) { ptrdiff_t o = Ac->ptr[base[a] + p];
                        for (size_t s = 0; s < ns; s++) { const int32_t b = nb[s]; const int kb = nk[b];
                            for (int q = 0; q < kb; q++) { Ac->col[o] = base[b] + q; Ac->val[o++] = acc[s * k * k + (size_t)p * k + q]; } } }
                    for (int32_t b : nb) slot[b] = -1;
                }
            }
            if (!pass) {
                for (int64_t a = 0; a < nagg; a++) for (int p = 0; p < nk[a]; p++) Ac->ptr[base[a] + p + 1] = len[a];
                for (int64_t r = 0; r < nc; r++) Ac->ptr[r + 1] += Ac->ptr[r];
                Ac->set_nonzeros(Ac->ptr[nc]);
            }
        }
        return Ac;
    }
    template <class Matrix> std::shared_ptr<Matrix> coarse_operator(const Matrix &A, const Matrix &P, const Matrix &R) const
    {
        const auto t0 = std::chrono::steady_clock::now();
        GeoState &S = *prm.st;
        static const bool gdirect = !(std::getenv("FS_GEO_GDIRECT") && std::atoi(std::getenv("FS_GEO_GDIRECT")) == 0);
        std::shared_ptr<Matrix> Ac;
        if (gdirect && S.g_ok && (int64_t)A.nrows == S.g_n && (int64_t)P.ncols == S.g_nc) Ac = galerkin_direct(A, P, S);
        else Ac = amgcl::backend::product(R, *amgcl::backend::product(A, P, false), true);
        S.g_ok = false;
        if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: geo Galerkin product %.1f ms (%lld -> %lld rows)\n", 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), (long long)A.nrows, (long long)Ac->nrows);
        if (prm.st->cur_over != 1) { const double s = 1 / prm.st->cur_over; const ptrdiff_t nz = Ac->ptr[Ac->nrows]; for (ptrdiff_t j = 0; j < nz; j++) Ac->val[j] *= s; }
        return Ac;
    }
};

typedef amgcl::amg<Backend, GeoAgg, ChebZero> AmgGeo;

// Ainv = Ainv^-1 (symmetric positive definite), inverted in float64 when use_f64. false: not positive definite.
#ifdef __AVX__
static inline float hsum256_ps(__m256 v)
{
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

static inline __m256 dmm_fmadd(__m256 a, __m256 b, __m256 c)
{
#ifdef __FMA__
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

template <int VB>
static void dense_mm_rows_t(std::ptrdiff_t lo, std::ptrdiff_t hi, int n,
                            const float *Ainv, const float *X, float *Y)
{
    const size_t sn = (size_t)n;
    if constexpr (VB == 1) {
        std::ptrdiff_t i = lo;
        for (; i + 3 < hi; i += 4) {
            const float *r0 = Ainv + (size_t)(i + 0) * sn;
            const float *r1 = Ainv + (size_t)(i + 1) * sn;
            const float *r2 = Ainv + (size_t)(i + 2) * sn;
            const float *r3 = Ainv + (size_t)(i + 3) * sn;
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            int j = 0;
            for (; j + 7 < n; j += 8) {
                const __m256 xv = _mm256_loadu_ps(X + j);
                c0 = dmm_fmadd(_mm256_loadu_ps(r0 + j), xv, c0);
                c1 = dmm_fmadd(_mm256_loadu_ps(r1 + j), xv, c1);
                c2 = dmm_fmadd(_mm256_loadu_ps(r2 + j), xv, c2);
                c3 = dmm_fmadd(_mm256_loadu_ps(r3 + j), xv, c3);
            }
            float s0 = hsum256_ps(c0), s1 = hsum256_ps(c1), s2 = hsum256_ps(c2), s3 = hsum256_ps(c3);
            for (; j < n; j++) {
                const float xj = X[j];
                s0 += r0[j] * xj; s1 += r1[j] * xj; s2 += r2[j] * xj; s3 += r3[j] * xj;
            }
            Y[i + 0] = s0; Y[i + 1] = s1; Y[i + 2] = s2; Y[i + 3] = s3;
        }
        for (; i < hi; i++) {
            const float *r0 = Ainv + (size_t)i * sn;
            __m256 c0 = _mm256_setzero_ps();
            int j = 0;
            for (; j + 7 < n; j += 8) c0 = dmm_fmadd(_mm256_loadu_ps(r0 + j), _mm256_loadu_ps(X + j), c0);
            float s0 = hsum256_ps(c0);
            for (; j < n; j++) s0 += r0[j] * X[j];
            Y[i] = s0;
        }
        return;
    }
    const float *const x0 = X;
    const float *const x1 = (VB > 1) ? X + 1 * sn : nullptr;
    const float *const x2 = (VB > 2) ? X + 2 * sn : nullptr;
    const float *const x3 = (VB > 3) ? X + 3 * sn : nullptr;
    const float *const x4 = (VB > 4) ? X + 4 * sn : nullptr;
    const float *const x5 = (VB > 5) ? X + 5 * sn : nullptr;
    float *const y0 = Y;
    float *const y1 = (VB > 1) ? Y + 1 * sn : nullptr;
    float *const y2 = (VB > 2) ? Y + 2 * sn : nullptr;
    float *const y3 = (VB > 3) ? Y + 3 * sn : nullptr;
    float *const y4 = (VB > 4) ? Y + 4 * sn : nullptr;
    float *const y5 = (VB > 5) ? Y + 5 * sn : nullptr;

    std::ptrdiff_t i = lo;
    for (; i + 1 < hi; i += 2) {
        const float *r0 = Ainv + (size_t)i * sn;
        const float *r1 = r0 + sn;
        __m256 c00 = _mm256_setzero_ps(), c10 = _mm256_setzero_ps();
        __m256 c01 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        __m256 c02 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps();
        __m256 c03 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
        __m256 c04 = _mm256_setzero_ps(), c14 = _mm256_setzero_ps();
        __m256 c05 = _mm256_setzero_ps(), c15 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 7 < n; j += 8) {
            const __m256 a0 = _mm256_loadu_ps(r0 + j);
            const __m256 a1 = _mm256_loadu_ps(r1 + j);
            { const __m256 xv = _mm256_loadu_ps(x0 + j); c00 = dmm_fmadd(a0, xv, c00); c10 = dmm_fmadd(a1, xv, c10); }
            if constexpr (VB > 1) { const __m256 xv = _mm256_loadu_ps(x1 + j); c01 = dmm_fmadd(a0, xv, c01); c11 = dmm_fmadd(a1, xv, c11); }
            if constexpr (VB > 2) { const __m256 xv = _mm256_loadu_ps(x2 + j); c02 = dmm_fmadd(a0, xv, c02); c12 = dmm_fmadd(a1, xv, c12); }
            if constexpr (VB > 3) { const __m256 xv = _mm256_loadu_ps(x3 + j); c03 = dmm_fmadd(a0, xv, c03); c13 = dmm_fmadd(a1, xv, c13); }
            if constexpr (VB > 4) { const __m256 xv = _mm256_loadu_ps(x4 + j); c04 = dmm_fmadd(a0, xv, c04); c14 = dmm_fmadd(a1, xv, c14); }
            if constexpr (VB > 5) { const __m256 xv = _mm256_loadu_ps(x5 + j); c05 = dmm_fmadd(a0, xv, c05); c15 = dmm_fmadd(a1, xv, c15); }
        }
        float s0[6] = {hsum256_ps(c00), 0, 0, 0, 0, 0};
        float s1[6] = {hsum256_ps(c10), 0, 0, 0, 0, 0};
        if constexpr (VB > 1) { s0[1] = hsum256_ps(c01); s1[1] = hsum256_ps(c11); }
        if constexpr (VB > 2) { s0[2] = hsum256_ps(c02); s1[2] = hsum256_ps(c12); }
        if constexpr (VB > 3) { s0[3] = hsum256_ps(c03); s1[3] = hsum256_ps(c13); }
        if constexpr (VB > 4) { s0[4] = hsum256_ps(c04); s1[4] = hsum256_ps(c14); }
        if constexpr (VB > 5) { s0[5] = hsum256_ps(c05); s1[5] = hsum256_ps(c15); }
        for (; j < n; j++) {
            const float a0 = r0[j], a1 = r1[j];
            s0[0] += a0 * x0[j]; s1[0] += a1 * x0[j];
            if constexpr (VB > 1) { s0[1] += a0 * x1[j]; s1[1] += a1 * x1[j]; }
            if constexpr (VB > 2) { s0[2] += a0 * x2[j]; s1[2] += a1 * x2[j]; }
            if constexpr (VB > 3) { s0[3] += a0 * x3[j]; s1[3] += a1 * x3[j]; }
            if constexpr (VB > 4) { s0[4] += a0 * x4[j]; s1[4] += a1 * x4[j]; }
            if constexpr (VB > 5) { s0[5] += a0 * x5[j]; s1[5] += a1 * x5[j]; }
        }
        y0[i] = s0[0]; y0[i + 1] = s1[0];
        if constexpr (VB > 1) { y1[i] = s0[1]; y1[i + 1] = s1[1]; }
        if constexpr (VB > 2) { y2[i] = s0[2]; y2[i + 1] = s1[2]; }
        if constexpr (VB > 3) { y3[i] = s0[3]; y3[i + 1] = s1[3]; }
        if constexpr (VB > 4) { y4[i] = s0[4]; y4[i + 1] = s1[4]; }
        if constexpr (VB > 5) { y5[i] = s0[5]; y5[i + 1] = s1[5]; }
    }
    if (i < hi) {
        const float *r0 = Ainv + (size_t)i * sn;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps();
        __m256 c3 = _mm256_setzero_ps(), c4 = _mm256_setzero_ps(), c5 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 7 < n; j += 8) {
            const __m256 a0 = _mm256_loadu_ps(r0 + j);
            c0 = dmm_fmadd(a0, _mm256_loadu_ps(x0 + j), c0);
            if constexpr (VB > 1) c1 = dmm_fmadd(a0, _mm256_loadu_ps(x1 + j), c1);
            if constexpr (VB > 2) c2 = dmm_fmadd(a0, _mm256_loadu_ps(x2 + j), c2);
            if constexpr (VB > 3) c3 = dmm_fmadd(a0, _mm256_loadu_ps(x3 + j), c3);
            if constexpr (VB > 4) c4 = dmm_fmadd(a0, _mm256_loadu_ps(x4 + j), c4);
            if constexpr (VB > 5) c5 = dmm_fmadd(a0, _mm256_loadu_ps(x5 + j), c5);
        }
        float s[6] = {hsum256_ps(c0), 0, 0, 0, 0, 0};
        if constexpr (VB > 1) s[1] = hsum256_ps(c1);
        if constexpr (VB > 2) s[2] = hsum256_ps(c2);
        if constexpr (VB > 3) s[3] = hsum256_ps(c3);
        if constexpr (VB > 4) s[4] = hsum256_ps(c4);
        if constexpr (VB > 5) s[5] = hsum256_ps(c5);
        for (; j < n; j++) {
            const float a0 = r0[j];
            s[0] += a0 * x0[j];
            if constexpr (VB > 1) s[1] += a0 * x1[j];
            if constexpr (VB > 2) s[2] += a0 * x2[j];
            if constexpr (VB > 3) s[3] += a0 * x3[j];
            if constexpr (VB > 4) s[4] += a0 * x4[j];
            if constexpr (VB > 5) s[5] += a0 * x5[j];
        }
        y0[i] = s[0];
        if constexpr (VB > 1) y1[i] = s[1];
        if constexpr (VB > 2) y2[i] = s[2];
        if constexpr (VB > 3) y3[i] = s[3];
        if constexpr (VB > 4) y4[i] = s[4];
        if constexpr (VB > 5) y5[i] = s[5];
    }
}
#endif

// Column-major Y (n x nv) = Ainv (n x n symmetric) * X (n x nv) using fsspin-parallel AVX2+FMA
static void dense_mm_f32(int n, int nv, const float *Ainv, const float *X, float *Y)
{
    if (nv <= 0 || n <= 0) return;
#ifdef __AVX__
    auto work = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (int v0 = 0; v0 < nv; v0 += 6) {
            const int vb = std::min(6, nv - v0);
            const float *Xv = X + (size_t)v0 * (size_t)n;
            float *Yv = Y + (size_t)v0 * (size_t)n;
            switch (vb) {
            case 6: dense_mm_rows_t<6>(lo, hi, n, Ainv, Xv, Yv); break;
            case 5: dense_mm_rows_t<5>(lo, hi, n, Ainv, Xv, Yv); break;
            case 4: dense_mm_rows_t<4>(lo, hi, n, Ainv, Xv, Yv); break;
            case 3: dense_mm_rows_t<3>(lo, hi, n, Ainv, Xv, Yv); break;
            case 2: dense_mm_rows_t<2>(lo, hi, n, Ainv, Xv, Yv); break;
            default: dense_mm_rows_t<1>(lo, hi, n, Ainv, Xv, Yv); break;
            }
        }
    };
    if (fsspin::threads() > 1 && n >= 128) {
        fsspin::prange(n, work);
    } else if (n >= 256 && omp_get_max_threads() > 1) {
        const int nblk = (n + 31) / 32;
#pragma omp parallel for schedule(static)
        for (int b = 0; b < nblk; b++) {
            const std::ptrdiff_t lo = (std::ptrdiff_t)b * 32;
            work(lo, std::min<std::ptrdiff_t>(n, lo + 32));
        }
    } else {
        work(0, n);
    }
#else
    for (int v = 0; v < nv; v++) {
        const float *xv = X + (size_t)v * (size_t)n;
        float *yv = Y + (size_t)v * (size_t)n;
        for (int i = 0; i < n; i++) {
            const float *row = Ainv + (size_t)i * (size_t)n;
            float s = 0;
            for (int j = 0; j < n; j++) s += row[j] * xv[j];
            yv[i] = s;
        }
    }
#endif
}

static void dense_mv_f32(int n, const float *Ainv, const float *x, float *y)
{
    dense_mm_f32(n, 1, Ainv, x, y);
}

// Direct: a matrix of at most FS_DIRECT_MAX rows is not coarsened at all: one sparse Cholesky factorization (spchol.hpp)
// at setup and the exact solve as the "V cycle". A singular matrix (rigid-mode equation) whose null space is known gets a
// spring on as many well-spread dofs as it has null vectors: they hold the part, and a right-hand side without a null part
// leaves them unloaded, so the answer is that of A itself, up to the null part that project() takes out. Without a known
// null space, or where the plain factorization breaks down, the factor is that of A + shift I, shift 1e-10 of the mean
// diagonal (float32: 1e-5). The shift is seen by the softest modes, so it is the last resort.
// FS_DIRECT_F32 (default 1, round 8: 4 to 9 % faster at 3.2k to 3.7k rows, same iterations but one deck +1) keeps the
// factor in float32; 0 = float64. FS_DIRECT_STATS=1 prints factor and solve times to stderr.
template <class T> struct Direct {
    SpChol<T> L;
    std::vector<double> nq; // column-major orthonormalized coarse nullspace (nk_null x n) for singular systems
    int nk_null = 0;
    std::vector<int> pins;  // the dofs that hold a singular matrix
    bool ok = false;
    double t_order = 0;
    mutable typename SpChol<T>::Work w;
    mutable std::vector<T> bb; // right-hand sides, then solutions

    Direct(const Csr &A, bool singular, int threads = 1, const std::vector<double> *B = nullptr, int ncols = 0)
    {
        if (singular && B) choose_pins(*B, A.n, ncols);
        const auto t0 = std::chrono::steady_clock::now();
        L.analyze(A.n, A.ptr.data(), A.col.data(), threads > 1 ? CholTeam::omp : CholTeam::one, threads);
        t_order = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ok = numeric(A, singular, threads);
    }
    bool refactor(const Csr &A, bool singular, int threads = 1) // same pattern, new values; false: not possible, build a new one
    {
        return ok && A.n == L.size() && (ok = numeric(A, singular, threads));
    }
    // The rows of the null vectors B (n x ncols, by rows) that span the most: Gram-Schmidt on the rows, the longest rest first
    void choose_pins(const std::vector<double> &B, int n, int ncols)
    {
        pins.clear();
        if (ncols <= 0 || ncols > 8 || n < ncols || B.size() != (size_t)n * (size_t)ncols) return;
        std::vector<double> R = B, sc((size_t)ncols, 0.0); // columns of one length: translations and rotations weigh the same
        for (int i = 0; i < n; i++)
            for (int c = 0; c < ncols; c++) sc[(size_t)c] += R[(size_t)i * ncols + c] * R[(size_t)i * ncols + c];
        for (int i = 0; i < n; i++)
            for (int c = 0; c < ncols; c++)
                if (sc[(size_t)c] > 0) R[(size_t)i * ncols + c] /= std::sqrt(sc[(size_t)c]);
        double first = 0;
        for (int k = 0; k < ncols; k++) {
            int best = -1;
            double b2 = 0;
            for (int i = 0; i < n; i++) {
                double s = 0;
                for (int c = 0; c < ncols; c++) s += R[(size_t)i * ncols + c] * R[(size_t)i * ncols + c];
                if (s > b2) { b2 = s; best = i; }
            }
            if (k == 0) first = b2;
            if (best < 0 || !(b2 > 1e-8 * first)) { pins.clear(); return; } // fewer motions than vectors: the shift does it
            double q[8];
            for (int c = 0; c < ncols; c++) q[c] = R[(size_t)best * ncols + c] / std::sqrt(b2);
            for (int i = 0; i < n; i++) {
                double d = 0;
                for (int c = 0; c < ncols; c++) d += R[(size_t)i * ncols + c] * q[c];
                for (int c = 0; c < ncols; c++) R[(size_t)i * ncols + c] -= d * q[c];
            }
            pins.push_back(best);
        }
    }
    bool numeric(const Csr &A, bool singular, int threads)
    {
        const CholTeam team = threads > 1 ? CholTeam::omp : CholTeam::one;
        double tr = 0;
        for (int i = 0; i < A.n; i++)
            for (int k = A.ptr[i]; k < A.ptr[i + 1]; k++)
                if (A.col[k] == i) tr += A.val[k];
        const double mean = tr / A.n;
        if (!singular) {
            if (L.factor(A.ptr.data(), A.col.data(), A.val.data(), 0.0, team, threads)) return true;
        } else if (!pins.empty()) {
            auto val = A.val;
            for (int i : pins)
                for (int k = A.ptr[i]; k < A.ptr[i + 1]; k++)
                    if (A.col[k] == i) val[k] += mean;
            if (L.factor(A.ptr.data(), A.col.data(), val.data(), 0.0, team, threads)) return true;
        }
        return L.factor(A.ptr.data(), A.col.data(), A.val.data(), (sizeof(T) == 4 ? 1e-5 : 1e-10) * mean, team, threads);
    }
    void set_nullspace(const std::vector<double> &B, int ncols)
    {
        const size_t n = (size_t)L.size();
        if (ncols <= 0 || n == 0 || B.size() != n * (size_t)ncols) return;
        orthonormalize_cols(B, n, ncols, nq, nk_null);
    }
    // y = x without its nullspace part
    template <class V1, class V2> void project(const V1 &x, V2 &y) const
    {
        const size_t m = (size_t)L.size();
        double cs[8] = {0};
        for (int c = 0; c < nk_null; c++) {
            const double *qc = &nq[(size_t)c * m];
            double d = 0; for (size_t i = 0; i < m; i++) d += qc[i] * (double)x[i];
            cs[c] = d;
        }
        for (size_t i = 0; i < m; i++) {
            double v = (double)x[i];
            for (int c = 0; c < nk_null; c++) v -= cs[c] * nq[(size_t)c * m + i];
            y[i] = (typename std::remove_reference<decltype(y[0])>::type)v;
        }
    }
    // in(v), out(v): right-hand side and solution v, anything with operator[]
    template <class In, class Out> void solve_columns(int nv, In &&in, Out &&out) const
    {
        const size_t m = (size_t)L.size();
        if (bb.size() < m * (size_t)nv) bb.resize(m * (size_t)nv);
        for (int v = 0; v < nv; v++) {
            T *b = bb.data() + (size_t)v * m;
            project(in(v), b);
        }
        L.solve(nv, bb.data(), (std::ptrdiff_t)m, bb.data(), (std::ptrdiff_t)m, w);
        for (int v = 0; v < nv; v++) {
            const T *b = bb.data() + (size_t)v * m;
            project(b, out(v));
        }
    }
    template <class V1, class V2> void solve(const V1 &r, V2 &z) const
    {
        solve_columns(1, [&](int) -> const V1 & { return r; }, [&](int) -> V2 & { return z; });
    }
    // Multi-RHS block solve on column-major float32 arrays (m x nv)
    void solve_block_f32(int nv, const float *R_cm, float *Z_cm) const
    {
        const std::ptrdiff_t m = L.size();
        if (nk_null == 0) { L.solve(nv, R_cm, m, Z_cm, m, w); return; }
        std::vector<float *> z((size_t)nv);
        for (int v = 0; v < nv; v++) z[(size_t)v] = Z_cm + v * m;
        solve_columns(nv, [&](int v) { return R_cm + v * m; }, [&](int v) -> float *& { return z[(size_t)v]; });
    }
    // Multi-RHS block solve on double Vec arrays
    void solve_block_vec(int nv, const Vec *R, Vec *Z) const
    {
        solve_columns(nv, [&](int v) -> const Vec & { return R[v]; }, [&](int v) -> Vec & { return Z[v]; });
    }
    size_t nnz() const { return L.nnz(); }
    size_t bytes() const { return L.bytes(); }
};

template <class T> std::shared_ptr<Direct<T>> sn_make(const Csr &A, bool singular, int threads, const std::vector<double> *B, int ncols)
{
    auto d = std::make_shared<Direct<T>>(A, singular, threads, B, ncols);
    if (!d->ok) d.reset();
    return d;
}
template <class T, class V1, class V2> void sn_apply(const Direct<T> &d, const V1 &b, V2 &x) { d.solve(b, x); }
// The factor of a coarsest level. re: new values on the pattern of the last one. float32 that breaks down goes to
// float64. false: neither is positive definite. B: the null vectors of a singular matrix, n x ncols by rows.
static bool sn_coarse(const Csr &A, bool re, bool f32, int threads, std::shared_ptr<Direct<float>> &sn32, std::shared_ptr<Direct<double>> &sn64, bool singular, const std::vector<double> *B, int ncols)
{
    if (re && (sn32 ? sn32->refactor(A, singular, threads) : sn64 && sn64->refactor(A, singular, threads))) return true;
    sn32.reset();
    sn64.reset();
    if (f32) sn32 = sn_make<float>(A, singular, threads, B, ncols);
    if (!sn32) sn64 = sn_make<double>(A, singular, threads, B, ncols);
    return sn32 || sn64;
}

// FS_AMG_OWN (default 1; 0 = AMGCL's cycle): own V cycle for a two-level geo hierarchy whose fine level smooths on the
// float32 block copy and whose coarse level is factorized. AMGCL's cycle clears x, takes the residual on the float64 CSR
// (16 bytes per entry) and restricts / prolongs with float64 CSR R and P; here the residual uses the block copy and is
// folded into the restriction per aggregate (rows of R with the same columns), R and P are float32 with int columns.
// Prolongator P, held once: one 3 x k block of values (row by row) per node and aggregate it touches; columns an
// aggregate does not have are zero. The restriction R = P' reads the same blocks through a list per aggregate, so it needs
// no values of its own. Each aggregate is summed by one thread in node order: the sums do not depend on the thread count.
struct BlockP {
    int k = 0;
    std::vector<std::ptrdiff_t> ptr;  // [nodes + 1] blocks of a node, aggregates rising
    NoInitVec<int32_t> agg;           // [blocks]
    NoInitVec<float> val;             // [blocks * 3k + PAD]; the pad lets the 8-wide loads read past the last row
    std::vector<std::ptrdiff_t> tptr; // [aggregates + 1] blocks of an aggregate, nodes rising
    NoInitVec<int32_t> tnode, tblk;   // [blocks]
    std::vector<int32_t> base, nk;    // [aggregates] first coarse row and number of rows
    static constexpr int PAD = 8;

    bool empty() const { return ptr.empty(); }
    std::ptrdiff_t aggs() const { return (std::ptrdiff_t)nk.size(); }

    void transpose()
    {
        const std::ptrdiff_t nb = (std::ptrdiff_t)ptr.size() - 1;
        tptr.assign(nk.size() + 1, 0);
        for (std::ptrdiff_t e = 0; e < ptr[nb]; e++) tptr[(size_t)agg[e] + 1]++;
        for (size_t a = 0; a < nk.size(); a++) tptr[a + 1] += tptr[a];
        tnode.resize((size_t)ptr[nb]);
        tblk.resize((size_t)ptr[nb]);
        std::vector<std::ptrdiff_t> cur(tptr.begin(), tptr.end() - 1);
        for (std::ptrdiff_t I = 0; I < nb; I++)
            for (std::ptrdiff_t e = ptr[I]; e < ptr[I + 1]; e++) {
                const std::ptrdiff_t w = cur[agg[e]]++;
                tnode[w] = (int32_t)I;
                tblk[w] = (int32_t)e;
            }
    }

    // Row of P' x of one aggregate: add() takes entry w of the aggregate's list with the node's three values of x
    struct Sum {
#if defined(__AVX2__) && defined(__FMA__)
        __m256 v = _mm256_setzero_ps(); // k == 6: lanes 6 and 7 hold parts of the next row and are dropped
#endif
        float s[8] = {0};
    };
    inline void add(Sum &c, std::ptrdiff_t w, float x0, float x1, float x2) const
    {
        const float *v = val.data() + (size_t)tblk[w] * 3 * (size_t)k;
#if defined(__AVX2__) && defined(__FMA__)
        if (k == 6) {
            c.v = _mm256_fmadd_ps(_mm256_loadu_ps(v), _mm256_set1_ps(x0), c.v);
            c.v = _mm256_fmadd_ps(_mm256_loadu_ps(v + 6), _mm256_set1_ps(x1), c.v);
            c.v = _mm256_fmadd_ps(_mm256_loadu_ps(v + 12), _mm256_set1_ps(x2), c.v);
            return;
        }
#endif
        for (int t = 0; t < k; t++) c.s[t] += v[t] * x0 + v[k + t] * x1 + v[2 * k + t] * x2;
    }
    inline void store(Sum &c, std::ptrdiff_t a, float *f) const
    {
#if defined(__AVX2__) && defined(__FMA__)
        if (k == 6) _mm256_storeu_ps(c.s, c.v);
#endif
        for (int t = 0; t < nk[a]; t++) f[base[a] + t] = c.s[t];
    }

    // f = P' x for the aggregates [lo, hi)
    void restrict_to(std::ptrdiff_t lo, std::ptrdiff_t hi, const float *x, float *f) const
    {
        for (std::ptrdiff_t a = lo; a < hi; a++) {
            Sum c;
            for (std::ptrdiff_t w = tptr[a]; w < tptr[a + 1]; w++) {
                const float *xi = x + 3 * (size_t)tnode[w];
                add(c, w, xi[0], xi[1], xi[2]);
            }
            store(c, a, f);
        }
    }

    // y = (P u) of node I; u is readable for k values from any aggregate's first row (the cycle's u1 is k longer)
    inline void node(std::ptrdiff_t I, const float *u, float *y) const
    {
        const size_t bs = 3 * (size_t)k;
#if defined(__AVX2__) && defined(__FMA__)
        if (k == 6) {
            const __m256i six = _mm256_setr_epi32(-1, -1, -1, -1, -1, -1, 0, 0);
            __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0;
            for (std::ptrdiff_t e = ptr[I]; e < ptr[I + 1]; e++) {
                const float *v = val.data() + (size_t)e * 18;
                const __m256 ue = _mm256_maskload_ps(u + base[agg[e]], six);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(v), ue, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(v + 6), ue, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(v + 12), ue, s2);
            }
            const __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(s0, s1), _mm256_hadd_ps(s2, s2));
            const __m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
            y[0] = _mm_cvtss_f32(q);
            y[1] = _mm_cvtss_f32(_mm_shuffle_ps(q, q, 1));
            y[2] = _mm_cvtss_f32(_mm_shuffle_ps(q, q, 2));
            return;
        }
#endif
        float s0 = 0, s1 = 0, s2 = 0;
        for (std::ptrdiff_t e = ptr[I]; e < ptr[I + 1]; e++) {
            const float *v = val.data() + (size_t)e * bs, *ue = u + base[agg[e]];
            const int m = nk[agg[e]];
            for (int t = 0; t < m; t++) { s0 += v[t] * ue[t]; s1 += v[k + t] * ue[t]; s2 += v[2 * k + t] * ue[t]; }
        }
        y[0] = s0; y[1] = s1; y[2] = s2;
    }

    size_t bytes() const
    {
        return (ptr.size() + tptr.size()) * sizeof(std::ptrdiff_t) + val.size() * sizeof(float) +
               (agg.size() + tnode.size() + tblk.size() + base.size() + nk.size()) * sizeof(int32_t);
    }
};

// The tet4 cycle runs on the OpenCL device only: the host needs none of its own arrays (FS_OCL_T4DEV=0: host cycle).
static bool device_cycle()
{
    const char *e = std::getenv("FS_OCL_T4DEV");
    return mfop_skip_pack() && !(e && std::atoi(e) == 0);
}

struct OwnCycle {
    bool ok = false, fused = false, has_l1 = false;
    BlockP bp; // FastGeo's prolongator, plain or smoothed; the row arrays below are then filled for the OpenCL backend only
    std::vector<std::ptrdiff_t> rptr, pptr, gptr;
    NoInitVec<int> rcol, pcol;
    NoInitVec<float> rval, pval;
    // Optional Level 1 CSR32 + R1 + P1 (when 3-level hierarchy: L0 -> L1 -> coarsest L2)
    std::vector<std::ptrdiff_t> a1ptr, r1ptr, p1ptr;
    std::vector<int> a1col, r1col, p1col;
    std::vector<float> a1val, r1val, p1val;
    // Float32 work vectors for pure-f32 ping-pong V-cycle on CPU
    mutable NoInitVec<float> rf, xf, x2f, pf, tf;
    mutable NoInitVec<float> f1, u1, u1b, p1, t1;
    mutable NoInitVec<float> f2, u2;
    // Block-batched float32 work arrays (column-major: nv columns of stride nf_pad or n1)
    mutable NoInitVec<float> rf_b, xf_b, x2f_b, pf_b, f1_b, u1_b;
};

struct FastGeo;

struct Amg::Impl {
    OwnCycle own;
    std::unique_ptr<FastGeo> fgeo;
    std::unique_ptr<AmgCheb> cheb;
    std::unique_ptr<AmgGeo> geo;
    std::unique_ptr<Direct<double>> d64;
    std::unique_ptr<Direct<float>> d32;
    double t_factor = 0;
    mutable double t_solve = 0;
    mutable long calls = 0;
    size_t nnz_l = 0;
    int rows = 0;
    bool stats = false;
    bool singular = false;
    double over = 1;
    std::vector<double> level_over;
    ~Impl()
    {
        if (stats && (d64 || d32))
            std::fprintf(stderr, "direct coarse: %d rows, nnz(L) %zu, factor %.2f ms (ordering %.2f ms), %ld solves, %.3f ms per solve\n",
                         rows, nnz_l, 1e3 * t_factor, 1e3 * (d64 ? d64->t_order : d32->t_order), calls, calls ? 1e3 * t_solve / calls : 0.0);
    }
};

// Experiment knobs (environment): FS_AMG_DEGREE, FS_AMG_POWER_ITERS, FS_AMG_EPS,
// FS_AMG_ESR (estimate the spectral radius for the prolongation smoothing), FS_AMG_COARSE, FS_AMG_NPRE.
#ifndef FS_AMG_COARSE_DEFAULT
#define FS_AMG_COARSE_DEFAULT 3000
#endif
#ifndef FS_GEO_DEFAULT
#define FS_GEO_DEFAULT 1
#endif
#ifndef FS_DIRECT_MAX_DEFAULT
#define FS_DIRECT_MAX_DEFAULT 4000
#endif

static double knob(const char *name, double def)
{
    const char *v = std::getenv(name);
    return v && *v ? std::atof(v) : def;
}

template <class A> static void common(typename A::params &prm, const Vec &B, int ncols, bool singular)
{
    prm.coarsening.aggr.block_size = 3;
    prm.coarsening.aggr.eps_strong = (float)knob("FS_AMG_EPS", 0.0);
    prm.coarsening.estimate_spectral_radius = knob("FS_AMG_ESR", 0) != 0;
    prm.coarsening.power_iters = (int)knob("FS_AMG_ESR_ITERS", 0);
    if (ncols > 0) {
        prm.coarsening.nullspace.cols = ncols;
        prm.coarsening.nullspace.B = B;
    }
    prm.coarse_enough = (unsigned)knob("FS_AMG_COARSE", FS_AMG_COARSE_DEFAULT);
    prm.npre = prm.npost = (unsigned)knob("FS_AMG_NPRE", 1);
    prm.direct_coarse = !singular; // a singular coarse matrix cannot be factorized: smooth it instead
}

template <class M, class C, class V> static void copy_f32(const M &A, std::vector<std::ptrdiff_t> &ptr, C &col, V &val)
{
    const std::ptrdiff_t nr = (std::ptrdiff_t)A.nrows, nz = A.ptr[nr];
    ptr.assign(A.ptr, A.ptr + nr + 1);
    col.resize(nz);
    val.resize(nz);
#pragma omp parallel for schedule(static) if (nr > 4096)
    for (std::ptrdiff_t i = 0; i < nr; i++)
        for (std::ptrdiff_t j = ptr[i]; j < ptr[i + 1]; j++) { col[j] = (int)A.col[j]; val[j] = (float)A.val[j]; }
}

template <class G> static void own_build(const G &amg, OwnCycle &o)
{
    if (knob("FS_AMG_OWN", 1) == 0) return;
    const auto &L = amg.levels;
    if ((L.size() != 2 && L.size() != 3) || amg.prm.npre != 1 || amg.prm.npost != 1 || amg.prm.ncycle != 1 || amg.prm.pre_cycles != 1) return;
    auto it0 = L.begin(), it_last = std::prev(L.end());
    const auto &l0 = *it0, &llast = *it_last;
    if (!l0.relax || !llast.relax || !l0.relax->bval || !l0.relax->prm.zero_pre || !llast.relax->dense || llast.solve || !l0.R || !l0.P || !llast.f || !llast.u) return;
    auto cp = [](const auto &M, std::vector<std::ptrdiff_t> &ptr, auto &col, auto &val) { copy_f32(M, ptr, col, val); };
    cp(*l0.R, o.rptr, o.rcol, o.rval);
    cp(*l0.P, o.pptr, o.pcol, o.pval);
    const std::ptrdiff_t nf = (std::ptrdiff_t)o.pptr.size() - 1;
    const std::ptrdiff_t n1 = (std::ptrdiff_t)o.rptr.size() - 1;
    const bool ocl_only = device_cycle();
    if (!ocl_only) {
        o.gptr.assign(1, 0);
        for (std::ptrdiff_t i = 1; i < n1; i++) {
            const std::ptrdiff_t a = o.rptr[i - 1], b = o.rptr[i], e = o.rptr[i + 1];
            if (!(e - b == b - a && i - o.gptr.back() < 16 && std::equal(o.rcol.begin() + a, o.rcol.begin() + b, o.rcol.begin() + b))) o.gptr.push_back(i);
        }
        o.gptr.push_back(n1);
        o.fused = true;
        std::ptrdiff_t visits = 0;
        for (size_t gi = 0; gi + 1 < o.gptr.size() && o.fused; gi++) {
            const std::ptrdiff_t k0 = o.rptr[o.gptr[gi]], k1 = o.rptr[o.gptr[gi] + 1];
            if ((k1 - k0) % 3) { o.fused = false; break; }
            for (std::ptrdiff_t k = k0; k < k1; k += 3)
                if (o.rcol[k] % 3 || o.rcol[k + 1] != o.rcol[k] + 1 || o.rcol[k + 2] != o.rcol[k] + 2) { o.fused = false; break; }
            visits += k1 - k0;
        }
        if (visits > 1.2 * (double)nf) o.fused = false; // overlapping aggregates: the fused pass would repeat residual rows
        o.rf.resize((size_t)nf); o.xf.resize((size_t)nf); o.x2f.resize((size_t)nf); o.pf.resize((size_t)nf);
        if (!o.fused) o.tf.resize((size_t)nf);
        o.f1.resize((size_t)n1); o.u1.resize((size_t)n1);
    } else {
        o.fused = false;
    }
    o.has_l1 = false;
    if (L.size() == 3) {
        const auto &l1 = *std::next(it0);
        if (!l1.A || !l1.relax || !l1.R || !l1.P || l1.relax->dense) return;
        cp(*l1.A, o.a1ptr, o.a1col, o.a1val);
        cp(*l1.R, o.r1ptr, o.r1col, o.r1val);
        cp(*l1.P, o.p1ptr, o.p1col, o.p1val);
        if (!ocl_only) {
            const std::ptrdiff_t n2 = (std::ptrdiff_t)o.r1ptr.size() - 1;
            o.u1b.resize((size_t)n1); o.p1.resize((size_t)n1); o.t1.resize((size_t)n1);
            o.f2.resize((size_t)n2); o.u2.resize((size_t)n2);
        }
        o.has_l1 = true;
    }
    o.ok = true;
    if (std::getenv("FS_PROF")) {
        if (o.has_l1)
            std::fprintf(stderr, "prof: own 3-level tet4 cycle, %s R0, %zu -> %zu -> %zu rows\n",
                         o.fused ? "fused" : "separate", (size_t)nf, (size_t)n1, o.f2.size());
        else
            std::fprintf(stderr, "prof: own tet4 cycle, %s restriction, %zu coarse rows in %zu groups\n",
                         o.fused ? "fused" : "separate", (size_t)n1, o.gptr.size() - 1);
    }
}

// One Chebyshev step on the float32 blocks, all in one pass: p = a D^-1 (rf - A xin) + bb p, then xout (or zout) = xin + p.
// scaled(I, a, s0, s1, s2, ds) gives ds = a D^-1 s for block I.
template <class D> static void bsr32_step(bool spin, std::ptrdiff_t nb, const std::ptrdiff_t *bptr, const int *bcol, const float *bval, const float *rf, float *pf,
                                          D scaled, float a, float bb, const float *xin, float *xout, double *zout)
{
    const bool pon = g_aprof.on;
    const double tq0 = pon ? AProf::now() : 0;
    auto body = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t I = lo; I < hi; I++) {
            const std::ptrdiff_t i3 = 3 * I;
            float s0 = rf[i3], s1 = rf[i3 + 1], s2 = rf[i3 + 2];
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
            const std::ptrdiff_t q0 = bptr[I], q1 = bptr[I + 1];
            std::ptrdiff_t q = q0;
            for (; q + 1 < q1; q += 2) {
                const float *va = &bval[9 * (size_t)q], *vb = va + 9;
                const std::ptrdiff_t ca = 3 * (std::ptrdiff_t)bcol[q], cb = 3 * (std::ptrdiff_t)bcol[q + 1];
                const float xa0 = xin[ca], xa1 = xin[ca + 1], xa2 = xin[ca + 2];
                const float xb0 = xin[cb], xb1 = xin[cb + 1], xb2 = xin[cb + 2];
                s0 -= va[0] * xa0 + va[1] * xa1 + va[2] * xa2;
                s1 -= va[3] * xa0 + va[4] * xa1 + va[5] * xa2;
                s2 -= va[6] * xa0 + va[7] * xa1 + va[8] * xa2;
                t0 += vb[0] * xb0 + vb[1] * xb1 + vb[2] * xb2;
                t1 += vb[3] * xb0 + vb[4] * xb1 + vb[5] * xb2;
                t2 += vb[6] * xb0 + vb[7] * xb1 + vb[8] * xb2;
            }
            if (q < q1) {
                const float *v = &bval[9 * (size_t)q];
                const std::ptrdiff_t c = 3 * (std::ptrdiff_t)bcol[q];
                const float x0 = xin[c], x1 = xin[c + 1], x2 = xin[c + 2];
                s0 -= v[0] * x0 + v[1] * x1 + v[2] * x2;
                s1 -= v[3] * x0 + v[4] * x1 + v[5] * x2;
                s2 -= v[6] * x0 + v[7] * x1 + v[8] * x2;
            }
            s0 -= t0; s1 -= t1; s2 -= t2;
            float ds[3];
            scaled(I, a, s0, s1, s2, ds);
            const float p0 = ds[0] + bb * pf[i3], p1 = ds[1] + bb * pf[i3 + 1], p2 = ds[2] + bb * pf[i3 + 2];
            if (zout) {
                zout[i3]     = (double)(xin[i3]     + p0);
                zout[i3 + 1] = (double)(xin[i3 + 1] + p1);
                zout[i3 + 2] = (double)(xin[i3 + 2] + p2);
            } else {
                pf[i3] = p0; pf[i3 + 1] = p1; pf[i3 + 2] = p2;
                xout[i3] = xin[i3] + p0; xout[i3 + 1] = xin[i3 + 1] + p1; xout[i3 + 2] = xin[i3 + 2] + p2;
            }
        }
    };
    if (spin && nb >= 1024) fsspin::prange(nb, body);
    else {
#pragma omp parallel for schedule(static) if (nb > 2048)
        for (std::ptrdiff_t I = 0; I < nb; I++) body(I, I + 1);
    }
    if (pon) g_aprof.blk += AProf::now() - tq0;
}

template <class G> static void own_apply(const G &amg, const OwnCycle &o, const Vec &r, Vec &z)
{
    auto it0 = amg.levels.begin();
    const auto &l0 = *it0, &llast = *std::prev(amg.levels.end());
    const std::ptrdiff_t nf = (std::ptrdiff_t)o.pptr.size() - 1;
    const std::ptrdiff_t nb = (std::ptrdiff_t)l0.relax->bptr.size() - 1;
    const std::ptrdiff_t n1 = (std::ptrdiff_t)o.rptr.size() - 1;
    const std::ptrdiff_t *bptr = l0.relax->bptr.data();
    const int *bcol = l0.relax->bcol.data();
    const float *bval = l0.relax->bval.get();
    const float *M0 = l0.relax->M32.data();
    const unsigned deg0 = l0.relax->prm.degree;
    const bool spin = fsspin::threads() > 1;
    const bool pon = g_aprof.on;
    if (o.rf.size() != (size_t)nf) {
        o.rf.resize((size_t)nf); o.xf.resize((size_t)nf); o.x2f.resize((size_t)nf); o.pf.resize((size_t)nf);
        if (!o.fused) o.tf.resize((size_t)nf);
        o.f1.resize((size_t)n1); o.u1.resize((size_t)n1);
        if (o.has_l1) {
            const std::ptrdiff_t n2 = (std::ptrdiff_t)o.r1ptr.size() - 1;
            o.u1b.resize((size_t)n1); o.p1.resize((size_t)n1); o.t1.resize((size_t)n1);
            o.f2.resize((size_t)n2); o.u2.resize((size_t)n2);
        }
    }
    float *rf = o.rf.data(), *pf = o.pf.data(), *cur = o.xf.data(), *nxt = o.x2f.data();
    const double *rd = r.data();
    double *zd = z.data();

    // 1. Cast r -> rf + fused zero-start step 0: xf = pf = a0 * M0 * rf
    {
        const double tq0 = pon ? AProf::now() : 0;
        const float a0 = (float)l0.relax->al[0];
        auto b0 = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                const float ri = (float)rd[i], v = a0 * M0[i] * ri;
                rf[i] = ri; pf[i] = v; cur[i] = v;
            }
        };
        if (spin && nf >= 4096) fsspin::prange(nf, b0);
        else {
#pragma omp parallel for schedule(static) if (nf > FS_PAR_MIN)
            for (std::ptrdiff_t i = 0; i < nf; i++) { const float ri = (float)rd[i], v = a0 * M0[i] * ri; rf[i] = ri; pf[i] = v; cur[i] = v; }
        }
        if (pon) { g_aprof.first += AProf::now() - tq0; g_aprof.ns++; }
    }

    const auto scaled = [=](std::ptrdiff_t I, float a, float s0, float s1, float s2, float *p) {
        p[0] = a * M0[3 * I] * s0; p[1] = a * M0[3 * I + 1] * s1; p[2] = a * M0[3 * I + 2] * s2;
    };
    auto bsr_step = [&](float a, float bb, const float *xin, float *xout, double *zout) {
        bsr32_step(spin, nb, bptr, bcol, bval, rf, pf, scaled, a, bb, xin, xout, zout);
    };

    for (unsigned k = 1; k < deg0; k++) {
        bsr_step((float)l0.relax->al[k], (float)l0.relax->be[k], cur, nxt, nullptr);
        std::swap(cur, nxt);
    }

    // 2. Residual + R0 -> f1 (pure float32)
    float *f1 = o.f1.data(), *u1 = o.u1.data();
    if (o.fused) {
        const std::ptrdiff_t ng = (std::ptrdiff_t)o.gptr.size() - 1;
        auto body = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t gi = lo; gi < hi; gi++) {
                const std::ptrdiff_t r0 = o.gptr[gi], nr = o.gptr[gi + 1] - r0, k0 = o.rptr[r0], k1 = o.rptr[r0 + 1];
                float acc[16] = {0};
                for (std::ptrdiff_t k = k0; k < k1; k += 3) {
                    const std::ptrdiff_t I = o.rcol[k] / 3, i3 = 3 * I;
                    float s0 = rf[i3], s1 = rf[i3 + 1], s2 = rf[i3 + 2];
                    for (std::ptrdiff_t q = bptr[I]; q < bptr[I + 1]; q++) {
                        const float *v = &bval[9 * (size_t)q];
                        const std::ptrdiff_t c = 3 * (std::ptrdiff_t)bcol[q];
                        const float x0 = cur[c], x1 = cur[c + 1], x2 = cur[c + 2];
                        s0 -= v[0] * x0 + v[1] * x1 + v[2] * x2;
                        s1 -= v[3] * x0 + v[4] * x1 + v[5] * x2;
                        s2 -= v[6] * x0 + v[7] * x1 + v[8] * x2;
                    }
                    for (std::ptrdiff_t q = 0; q < nr; q++) {
                        const float *w = &o.rval[o.rptr[r0 + q] + (k - k0)];
                        acc[q] += w[0] * s0 + w[1] * s1 + w[2] * s2;
                    }
                }
                for (std::ptrdiff_t q = 0; q < nr; q++) f1[r0 + q] = acc[q];
            }
        };
        if (spin && ng >= 32) fsspin::prange(ng, body);
        else {
#pragma omp parallel for schedule(static) if (ng > 64)
            for (std::ptrdiff_t gi = 0; gi < ng; gi++) body(gi, gi + 1);
        }
    } else {
        float *tf = o.tf.data();
        auto b1 = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t I = lo; I < hi; I++) {
                const std::ptrdiff_t i3 = 3 * I;
                float s0 = rf[i3], s1 = rf[i3 + 1], s2 = rf[i3 + 2];
                for (std::ptrdiff_t q = bptr[I]; q < bptr[I + 1]; q++) {
                    const float *v = &bval[9 * (size_t)q];
                    const std::ptrdiff_t c = 3 * (std::ptrdiff_t)bcol[q];
                    const float x0 = cur[c], x1 = cur[c + 1], x2 = cur[c + 2];
                    s0 -= v[0] * x0 + v[1] * x1 + v[2] * x2;
                    s1 -= v[3] * x0 + v[4] * x1 + v[5] * x2;
                    s2 -= v[6] * x0 + v[7] * x1 + v[8] * x2;
                }
                tf[i3] = s0; tf[i3 + 1] = s1; tf[i3 + 2] = s2;
            }
        };
        auto b2 = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t i = lo; i < hi; i++) {
                float s = 0;
                for (std::ptrdiff_t k = o.rptr[i]; k < o.rptr[i + 1]; k++) s += o.rval[k] * tf[o.rcol[k]];
                f1[i] = s;
            }
        };
        if (spin && nb >= 1024) {
            fsspin::prange(nb, b1);
            if (n1 >= 128) fsspin::prange(n1, b2); else b2(0, n1);
        } else {
#pragma omp parallel for schedule(static) if (nb > 2048)
            for (std::ptrdiff_t I = 0; I < nb; I++) b1(I, I + 1);
#pragma omp parallel for schedule(static) if (n1 > 1024)
            for (std::ptrdiff_t i = 0; i < n1; i++) b2(i, i + 1);
        }
    }

    // 3. Coarse solve: either direct (2-level) or Level 1 CSR32 + Level 2 direct (3-level)
    auto solve_last = [&](const float *rhs, float *sol, std::ptrdiff_t nc) {
        if (llast.relax->has_dinv) {
            const double tp0 = pon ? AProf::now() : 0;
            dense_mv_f32((int)nc, llast.relax->dinv_mat.data(), rhs, sol);
            if (pon) { g_aprof.dir += AProf::now() - tp0; g_aprof.nd++; }
        } else {
            auto &fl = *llast.f, &ul = *llast.u;
            for (std::ptrdiff_t i = 0; i < nc; i++) fl[i] = (double)rhs[i];
            llast.relax->direct(fl, ul);
            for (std::ptrdiff_t i = 0; i < nc; i++) sol[i] = (float)ul[i];
        }
    };

    float *u1_out = u1;
    if (!o.has_l1) {
        solve_last(f1, u1, n1);
    } else {
        const auto &l1 = *std::next(it0);
        const std::ptrdiff_t n2 = (std::ptrdiff_t)o.f2.size();
        const float *M1 = l1.relax->M32.data();
        const unsigned deg1 = l1.relax->prm.degree;
        const std::ptrdiff_t *a1p = o.a1ptr.data();
        const int *a1c = o.a1col.data();
        const float *a1v = o.a1val.data();
        float *c1 = u1, *n1b = o.u1b.data(), *p1 = o.p1.data(), *t1 = o.t1.data();
        static const int l1_cyc = std::max(1, (int)knob("FS_L1_CYCLES", 2));
        auto csr1_step = [&](float a, float bb, const float *xin, float *xout) {
            auto body = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t i = lo; i < hi; i++) {
                    float s = f1[i];
                    for (std::ptrdiff_t k = a1p[i]; k < a1p[i + 1]; k++) s -= a1v[k] * xin[a1c[k]];
                    const float pv = a * M1[i] * s + bb * p1[i];
                    p1[i] = pv; xout[i] = xin[i] + pv;
                }
            };
            if (spin && n1 >= 2048) fsspin::prange(n1, body);
            else body(0, n1);
        };
        for (int cy = 0; cy < l1_cyc; cy++) {
            if (cy == 0) {
                const float a10 = (float)l1.relax->al[0];
                for (std::ptrdiff_t i = 0; i < n1; i++) { const float v = a10 * M1[i] * f1[i]; p1[i] = v; c1[i] = v; }
            }
            for (unsigned k = cy == 0 ? 1 : 0; k < deg1; k++) {
                csr1_step((float)l1.relax->al[k], (float)l1.relax->be[k], c1, n1b);
                std::swap(c1, n1b);
            }
            // Residual t1 = f1 - A1 c1
            {
                auto body = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t i = lo; i < hi; i++) {
                        float s = f1[i];
                        for (std::ptrdiff_t k = a1p[i]; k < a1p[i + 1]; k++) s -= a1v[k] * c1[a1c[k]];
                        t1[i] = s;
                    }
                };
                if (spin && n1 >= 2048) fsspin::prange(n1, body);
                else body(0, n1);
            }
            // Restrict R1 -> f2
            float *f2 = o.f2.data(), *u2 = o.u2.data();
            for (std::ptrdiff_t i = 0; i < n2; i++) {
                float s = 0;
                for (std::ptrdiff_t k = o.r1ptr[i]; k < o.r1ptr[i + 1]; k++) s += o.r1val[k] * t1[o.r1col[k]];
                f2[i] = s;
            }
            // Coarsest L2
            solve_last(f2, u2, n2);
            // Prolong P1: c1 += P1 u2
            for (std::ptrdiff_t i = 0; i < n1; i++) {
                float s = 0;
                for (std::ptrdiff_t k = o.p1ptr[i]; k < o.p1ptr[i + 1]; k++) s += o.p1val[k] * u2[o.p1col[k]];
                c1[i] += s;
            }
            // Post-smooth L1
            for (unsigned k = 0; k < deg1; k++) {
                csr1_step((float)l1.relax->al[k], (float)l1.relax->be[k], c1, n1b);
                std::swap(c1, n1b);
            }
        }
        u1_out = c1;
    }

    // 4. Prolong P0: cur += P0 * u1_out (float32)
    {
        auto bp = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t j = lo; j < hi; j++) {
                float s = 0;
                for (std::ptrdiff_t k = o.pptr[j]; k < o.pptr[j + 1]; k++) s += o.pval[k] * u1_out[o.pcol[k]];
                cur[j] += s;
            }
        };
        if (spin && nf >= 4096) fsspin::prange(nf, bp);
        else {
#pragma omp parallel for schedule(static) if (nf > FS_PAR_MIN)
            for (std::ptrdiff_t j = 0; j < nf; j++) bp(j, j + 1);
        }
    }

    // 5. Post-smooth L0: ping-pong float32; last step writes directly into double z!
    if (pon) g_aprof.ns++;
    for (unsigned k = 0; k < deg0; k++) {
        if (k + 1 == deg0) {
            bsr_step((float)l0.relax->al[k], (float)l0.relax->be[k], cur, nullptr, zd);
        } else {
            bsr_step((float)l0.relax->al[k], (float)l0.relax->be[k], cur, nxt, nullptr);
            std::swap(cur, nxt);
        }
    }
}

// New smoothers, Galerkin products and coarsest factor for new values of the first level's matrix; R and P are kept.
template <class Levels> static bool refresh_levels(Levels &L, const std::vector<double> &level_over, double over)
{
    size_t lvl = 0;
    for (auto it = L.begin(); it != L.end(); ++it, ++lvl) {
        auto &l = *it;
        const auto nx = std::next(it);
        if (!l.A || !l.relax) return false;
        l.relax->build(*l.A, true);
        if (nx == L.end()) break;
        auto &ln = *nx;
        if (!l.R || !l.P || !ln.A) return false;
        const double s = 1.0 / (lvl < level_over.size() ? level_over[lvl] : over);
        auto Ac = amgcl::backend::product(*l.R, *amgcl::backend::product(*l.A, *l.P, false), true);
        const std::ptrdiff_t nzc = Ac->ptr[Ac->nrows];
        if (Ac->nrows != ln.A->nrows || nzc != (std::ptrdiff_t)ln.A->ptr[ln.A->nrows]) return false;
        for (std::ptrdiff_t j = 0; j < nzc; j++) {
            if (Ac->col[j] != ln.A->col[j]) return false;
            ln.A->val[j] = s * Ac->val[j];
        }
    }
    return true;
}

template <class P> static void relax_params(P &prm, bool singular)
{
    prm.relax.degree = (unsigned)knob("FS_AMG_DEGREE", 3);
    prm.relax.power_iters = (int)knob("FS_AMG_POWER_ITERS", 10);
    // 10 power iterations leave the largest eigenvalue of a level short by more than 10 % on the larger models, and
    // a Chebyshev polynomial amplifies what lies above its window: with 1.1 the sprocket at 1.09M dofs took 38
    // iterations and brake-pedal fine 64, with 1.3 they take 22 and 44 (30 power iterations give the same counts
    // but cost setup time); decks whose estimate was already good lose 0 to 1 iteration.
    prm.relax.higher = (float)knob("FS_AMG_HIGHER", 1.3);
    prm.relax.lower = (float)knob("FS_AMG_LOWER", 1.0 / 30);
    prm.relax.kind = (int)knob("FS_AMG_KIND", 1);
    prm.relax.zero_pre = prm.npre == 1 && knob("FS_AMG_ZERO_PRE", 1) != 0;
    // FS_AMG_DENSE: 1 = ChebZero factorizes the coarsest level of a singular model, 2 = of every model (AMGCL's
    // skyline LU takes 400 ms on 2500 rows); above FS_AMG_DENSE_MAX rows the factor is sparse.
    const int dn = (int)knob("FS_AMG_DENSE", 2);
    prm.relax.dense_below = prm.npre == 1 && (dn == 2 || (dn == 1 && singular)) ? prm.coarse_enough : 0;
    prm.relax.dense_max = (unsigned)knob("FS_AMG_DENSE_MAX", 100);
    prm.relax.singular = singular;
    prm.relax.dense_inv = knob("FS_DENSE_INV", 1) != 0;
    prm.relax.stats = knob("FS_DIRECT_STATS", 0) != 0;
    // FS_COARSE_SN: the sparse factor of the coarsest level (above FS_AMG_DENSE_MAX rows): 1 = float64 (shift
    // 1e-10), 2 = float32 (shift 1e-5, float64 if that breaks down). FS_COARSE_THREADS: threads of that factorization.
    // Direct::set_nullspace() projects out the 6 rigid modes before and after the solve, so float32 works on
    // singular models too (saves ~10-19 ms on CT_F factor + solves!).
    prm.relax.sn = (int)knob("FS_COARSE_SN", 2);
    prm.relax.sn_thr = (int)knob("FS_COARSE_THREADS", 1);
    prm.relax.bsr32_min = (unsigned)knob("FS_AMG_BSR32", 1500); // 0: every level smooths with the float64 CSR
    if (prm.relax.dense_below) prm.direct_coarse = false;
}

// Direct zero-copy 2-level geometric AMG: skips amgcl::amg's 70 MB CSR copy, builds exact-3x3 BSR32 + dinv in 1 pass,
// aggregates on the 9x-smaller node block graph, computes block-wise P'AP, overlaps the single-threaded sparse Cholesky / dense inverse
// with 5-step BSR32 Lanczos + OwnCycle R/P + (on CPU) symmetrically-scaled FP16 F16C bval_h and fine Lanczos.
struct FastGeo {
    struct Params {
        unsigned degree = 3, coarse_enough = 11000, dense_max = 1250;
        double target = 8.0, over = 1.5;
        float higher = 1.3f, lower = 1.0f / 30.0f;
        int min_nodes = 4, kind = 1, sn = 2, sn_thr = 1;
        bool singular = false, dense_inv = true, stats = false, smooth = false;
        bool long_rule = false; // a long part gets few, smoothed aggregates
        bool long_grows = false; // and more of them on a finer mesh
        bool device_rows = false; // AmgSetup::device_rows
        bool three = false;      // a third level between the aggregates and the coarsest one (OpenCL device only)
        unsigned dense_rows = 1250; // three levels: most rows of the coarsest one
        const std::vector<int> *body = nullptr; // node -> its solid body during the build, null: one body
    } prm;

    int n = 0, nb = 0, nc = 0, k_null = 6;
    bool use_fp16 = false, use_u16_col = false, use_b3 = false;
    int packed_b3 = -1; // use_b3 when bval_h and its columns were last packed, -1: not yet
    double rho_raw = 1.0;
    NoInitVec<double> dinv;
    NoInitVec<float> M32, s32;
    NoInitVec<float> L_tri, Li_tri; // 6-per-node lower-triangular Cholesky L and L^{-1} of diagonal 3x3 blocks [00,10,11,20,21,22]
    std::vector<std::ptrdiff_t> bptr, bptr_h;
    NoInitVec<int> bcol, bcol_h;
    NoInitVec<uint16_t> bcol16;
    std::unique_ptr<float[]> bval;
    std::unique_ptr<uint16_t[]> bval_h;
    std::vector<double> al, be;

    // Saved aggregation metadata for fast warm mode-2 refresh (galerkin_block / galerkin_smooth directly on BSR3)
    int64_t nagg = 0;
    std::vector<int32_t> g_agg, g_nk, g_base, g_narl;
    std::vector<int64_t> g_narp;
    NoInitVec<double> pval_d; // tentative P, 3 x k per node, only until the smoothed P is made from it; the plain P is own.bp

    // Coarsest solver
    std::shared_ptr<Direct<float>> sn32;
    std::shared_ptr<Direct<double>> sn64;
    Eigen::LLT<Eigen::MatrixXd> llt;
    bool has_dinv = false;
    std::vector<float> dinv_mat;
    std::vector<double> dinv_nq;
    int dinv_nk = 0;
    mutable std::vector<double> cf, cu;
    size_t ac_nnz = 0;
    double elong = 0;

    // Three levels: the aggregates' matrix with its smoother and the coarsest level, and their float32 copies
    std::unique_ptr<AmgGeo> sub;
    std::vector<double> sub_over, sub_X;
    bool released = false; // release_build ran: no warm refresh and no OpenCL export of this hierarchy

    // After a build whose hierarchy is never refreshed nor exported (a single cold solve): free what only the build,
    // a warm refresh and the OpenCL export read. The block-Cholesky fp16 apply reads bptr_h, bcol_h / bcol16, bval_h,
    // L_tri, Li_tri, al, be, the own cycle and the coarsest solver. Returns the bytes freed.
    size_t release_build()
    {
        if (released || !use_b3 || !use_fp16 || !bval_h || L_tri.empty() || Li_tri.empty() || bptr_h.empty() ||
            (use_u16_col ? bcol16.empty() : bcol_h.empty()))
            return 0;
        const size_t b = (bval ? 9 * (size_t)bptr.back() * sizeof(float) : 0) + bcol.size() * sizeof(int) +
                         (dinv.size() * sizeof(double)) + (M32.size() + s32.size()) * sizeof(float) +
                         pval_d.size() * sizeof(double) +
                         (g_agg.size() + g_nk.size() + g_base.size() + g_narl.size()) * sizeof(int32_t) + g_narp.size() * sizeof(int64_t);
        bval.reset();
        NoInitVec<int>().swap(bcol);
        NoInitVec<double>().swap(dinv);
        NoInitVec<float>().swap(M32);
        NoInitVec<float>().swap(s32);
        NoInitVec<double>().swap(pval_d);
        std::vector<int32_t>().swap(g_agg); std::vector<int32_t>().swap(g_nk);
        std::vector<int32_t>().swap(g_base); std::vector<int32_t>().swap(g_narl);
        std::vector<int64_t>().swap(g_narp);
        released = true;
        return b;
    }

    // Extract 3x3 block structure + bval + dinv + M32 + s32 in 1 parallel pass (verifying exact 3x3 alignment).
    bool extract_bsr3(const Csr &A, bool refill)
    {
        if (A.n <= 0 || A.n % 3 != 0) return false;
        const int nb_ = A.n / 3;
        if (!refill) {
            n = A.n; nb = nb_;
            bptr.resize((size_t)nb + 1);
            bptr[0] = 0;
            for (int I = 0; I < nb; I++) {
                const int j0 = A.ptr[3 * I], j1 = A.ptr[3 * I + 1], j2 = A.ptr[3 * I + 2], j3 = A.ptr[3 * I + 3];
                const int L = j1 - j0;
                if (L != j2 - j1 || L != j3 - j2 || (L % 3) != 0) return false;
                bptr[I + 1] = bptr[I] + (std::ptrdiff_t)(L / 3);
            }
            const size_t nnzb = (size_t)bptr[nb];
            bcol.resize(nnzb);
            bval.reset(new float[9 * nnzb]);
            dinv.resize((size_t)n);
            M32.resize((size_t)n);
            s32.resize((size_t)n);
        } else {
            if (A.n != n || (int)bptr.size() != nb + 1) return false;
            for (int I = 0; I < nb; I++) {
                const int L = A.ptr[3 * I + 1] - A.ptr[3 * I];
                if (L != A.ptr[3 * I + 2] - A.ptr[3 * I + 1] || L != A.ptr[3 * I + 3] - A.ptr[3 * I + 2] ||
                    (std::ptrdiff_t)(L / 3) != bptr[I + 1] - bptr[I]) return false;
            }
        }
        int bad = 0;
        const int *ap = A.ptr.data(), *ac = A.col.data();
        const double *av = A.val.data();
        const std::ptrdiff_t *bp = bptr.data();
        int *bc = bcol.data();
        float *bv = bval.get(), *m32 = M32.data(), *sp = s32.data();
        double *di = dinv.data();
#pragma omp parallel for schedule(static) reduction(+ : bad) if (nb > 2048)
        for (int I = 0; I < nb; I++) {
            const int j0 = ap[3 * I], j1 = ap[3 * I + 1], j2 = ap[3 * I + 2];
            const std::ptrdiff_t o0 = bp[I], o1 = bp[I + 1];
            const int len = (int)(o1 - o0);
            double d0 = 1.0, d1 = 1.0, d2 = 1.0;
            for (int k = 0; k < len; k++) {
                const int k3 = 3 * k;
                const int c0 = ac[j0 + k3];
                if (!refill) {
                    if ((c0 % 3) != 0 || ac[j0 + k3 + 1] != c0 + 1 || ac[j0 + k3 + 2] != c0 + 2 ||
                        ac[j1 + k3] != c0 || ac[j2 + k3] != c0) { bad++; break; }
                    bc[o0 + k] = c0 / 3;
                } else {
                    if (c0 != 3 * bc[o0 + k]) { bad++; break; }
                }
                const double *r0 = av + j0 + k3, *r1 = av + j1 + k3, *r2 = av + j2 + k3;
                float *dst = bv + 9 * (size_t)(o0 + k);
                dst[0] = (float)r0[0]; dst[1] = (float)r0[1]; dst[2] = (float)r0[2];
                dst[3] = (float)r1[0]; dst[4] = (float)r1[1]; dst[5] = (float)r1[2];
                dst[6] = (float)r2[0]; dst[7] = (float)r2[1]; dst[8] = (float)r2[2];
                if (c0 == 3 * I) {
                    if (r0[0] != 0.0) d0 = 1.0 / r0[0];
                    if (r1[1] != 0.0) d1 = 1.0 / r1[1];
                    if (r2[2] != 0.0) d2 = 1.0 / r2[2];
                }
            }
            di[3 * I] = d0; di[3 * I + 1] = d1; di[3 * I + 2] = d2;
            const float m0 = (float)d0, m1 = (float)d1, m2 = (float)d2;
            m32[3 * I] = m0; m32[3 * I + 1] = m1; m32[3 * I + 2] = m2;
            sp[3 * I] = m0 > 0.0f ? std::sqrt(m0) : 0.0f;
            sp[3 * I + 1] = m1 > 0.0f ? std::sqrt(m1) : 0.0f;
            sp[3 * I + 2] = m2 > 0.0f ? std::sqrt(m2) : 0.0f;
        }
        return bad == 0;
    }

    // Zero-copy adoption of a directly assembled Bsr3 (or zero-copy value swap on warm mode-2 refill).
    bool adopt_bsr3(Bsr3 &&A, bool refill)
    {
        if (A.n <= 0 || A.n % 3 != 0 || A.nb != A.n / 3 || !A.bval || (int)A.bptr.size() != A.nb + 1) return false;
        if (!refill) {
            n = A.n; nb = A.nb;
            bptr = std::move(A.bptr);
            bcol = std::move(A.bcol);
            bval = std::move(A.bval);
            dinv = std::move(A.dinv);
            M32.resize((size_t)n);
            s32.resize((size_t)n);
        } else {
            if (A.n != n || A.nb != nb || A.bptr != bptr || A.bcol.size() != bcol.size()) return false;
            int bad = 0;
            const size_t nnzb = bcol.size();
            const int *ac = A.bcol.data(), *bc = bcol.data();
#pragma omp parallel for schedule(static) reduction(+ : bad) if (nnzb > 8192)
            for (size_t q = 0; q < nnzb; q++) bad += (ac[q] != bc[q]);
            if (bad) return false;
            bval = std::move(A.bval);
            dinv = std::move(A.dinv);
        }
        const double *di = dinv.data();
        float *m32 = M32.data(), *sp = s32.data();
#pragma omp parallel for schedule(static) if (n > 8192)
        for (int i = 0; i < n; i++) {
            const float m = (float)di[i];
            m32[i] = m;
            sp[i] = m > 0.0f ? std::sqrt(m) : 0.0f;
        }
        return true;
    }

    // Block-wise Galerkin product Ac = (1/over) * P' A P reading contiguous 3x3 float32 bval directly (2x less memory traffic).
    Csr galerkin_block(const BlockP &P) const
    {
        const int k = k_null;
        const int64_t na = nagg;
        const double inv_over = 1.0 / prm.over;
        Csr Ac;
        Ac.n = nc;
        Ac.ptr.assign((size_t)nc + 1, 0);
        std::vector<int> len((size_t)na, 0);
        const std::ptrdiff_t *bp = bptr.data();
        const int *bc = bcol.data();
        const float *bv = bval.get(), *pv = P.val.data();
        const size_t bs = 3 * (size_t)k;
        const int32_t *agg = g_agg.data(), *nk = g_nk.data(), *base = g_base.data(), *narl = g_narl.data();
        const int64_t *narp = g_narp.data();
        for (int pass = 0; pass < 2; pass++) {
#pragma omp parallel
            {
                std::vector<int32_t> slot((size_t)na, -1), nba, rt;
                std::vector<int32_t> rstamp;
                std::vector<double> acc, racc;
#pragma omp for schedule(dynamic, 8)
                for (int64_t a = 0; a < na; a++) {
                    const int ka = nk[a];
                    if (ka == 0) continue;
                    nba.clear();
                    for (int64_t t = narp[a]; t < narp[a + 1]; t++) {
                        const int I = narl[t];
                        for (std::ptrdiff_t q = bp[I]; q < bp[I + 1]; q++) {
                            const int32_t b = agg[bc[q]];
                            if (slot[b] < 0 && nk[b] > 0) { slot[b] = 0; nba.push_back(b); }
                        }
                    }
                    std::sort(nba.begin(), nba.end());
                    if (!pass) {
                        int L = 0;
                        for (int32_t b : nba) { L += nk[b]; slot[b] = -1; }
                        len[a] = L;
                        continue;
                    }
                    const size_t ns = nba.size();
                    for (size_t s = 0; s < ns; s++) slot[nba[s]] = (int32_t)s;
                    acc.assign(ns * (size_t)(k * k), 0.0);
                    racc.assign(ns * (size_t)(3 * k), 0.0);
                    rstamp.assign(ns, -1);
                    for (int64_t t = narp[a]; t < narp[a + 1]; t++) {
                        const int I = narl[t];
                        const std::ptrdiff_t q0 = bp[I], q1 = bp[I + 1];
                        rt.clear();
                        for (std::ptrdiff_t q = q0; q < q1; q++) {
                            const int J = bc[q];
                            const int32_t b = agg[J];
                            const int kb = nk[b];
                            if (kb == 0) continue;
                            const int32_t s = slot[b];
                            if (rstamp[s] != I) { rstamp[s] = I; rt.push_back(s); }
                            const float *v = bv + 9 * (size_t)q;
                            const double r00 = v[0], r01 = v[1], r02 = v[2];
                            const double r10 = v[3], r11 = v[4], r12 = v[5];
                            const double r20 = v[6], r21 = v[7], r22 = v[8];
                            const float *pj0 = pv + (size_t)J * bs, *pj1 = pj0 + k, *pj2 = pj1 + k;
                            double *ra0 = &racc[(size_t)s * 3 * k], *ra1 = ra0 + k, *ra2 = ra1 + k;
                            for (int m = 0; m < kb; m++) {
                                const double p0 = pj0[m], p1 = pj1[m], p2 = pj2[m];
                                ra0[m] += r00 * p0 + r01 * p1 + r02 * p2;
                                ra1[m] += r10 * p0 + r11 * p1 + r12 * p2;
                                ra2[m] += r20 * p0 + r21 * p1 + r22 * p2;
                            }
                        }
                        const float *pi0 = pv + (size_t)I * bs, *pi1 = pi0 + k, *pi2 = pi1 + k;
                        for (int32_t s : rt) {
                            const int kb = nk[nba[s]];
                            double *ra0 = &racc[(size_t)s * 3 * k], *ra1 = ra0 + k, *ra2 = ra1 + k;
                            double *ac = &acc[(size_t)s * k * k];
                            for (int p = 0; p < ka; p++) {
                                const double w0 = pi0[p], w1 = pi1[p], w2 = pi2[p];
                                double *acp = ac + p * k;
                                for (int m = 0; m < kb; m++) acp[m] += w0 * ra0[m] + w1 * ra1[m] + w2 * ra2[m];
                            }
                            for (int m = 0; m < kb; m++) { ra0[m] = 0.0; ra1[m] = 0.0; ra2[m] = 0.0; }
                        }
                    }
                    for (int p = 0; p < ka; p++) {
                        int o = Ac.ptr[base[a] + p];
                        for (size_t s = 0; s < ns; s++) {
                            const int32_t b = nba[s];
                            const int kb = nk[b];
                            const double *ac = &acc[(size_t)s * k * k + (size_t)p * k];
                            for (int m = 0; m < kb; m++) {
                                Ac.col[o] = base[b] + m;
                                Ac.val[o++] = inv_over * ac[m];
                            }
                        }
                    }
                    for (int32_t b : nba) slot[b] = -1;
                }
            }
            if (!pass) {
                for (int64_t a = 0; a < na; a++)
                    for (int p = 0; p < nk[a]; p++) Ac.ptr[base[a] + p + 1] = len[a];
                for (int r = 0; r < nc; r++) Ac.ptr[r + 1] += Ac.ptr[r];
                Ac.col.resize((size_t)Ac.ptr[nc]);
                Ac.val.resize((size_t)Ac.ptr[nc]);
            }
        }
        return Ac;
    }

    // Compute lower-triangular 3x3 block Cholesky factors L_I and L_I^{-1} of each diagonal block A_{II} (CPU + GPU).
    void compute_b3_chol(int work_thr)
    {
        use_b3 = false;
        if (knob("FS_T4_BLOCK_JACOBI", 1) == 0) return;
        const std::ptrdiff_t *bp = bptr.data();
        const int *bc = bcol.data();
        const float *bv = bval.get();
        if (L_tri.size() != 6 * (size_t)nb) { L_tri.resize(6 * (size_t)nb); Li_tri.resize(6 * (size_t)nb); }
        float *Lp = L_tri.data(), *Lip = Li_tri.data();
        int bad = 0;
        auto chol_range = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) -> int {
            int lbad = 0;
            for (std::ptrdiff_t I = lo; I < hi; I++) {
                std::ptrdiff_t dq = -1;
                for (std::ptrdiff_t q = bp[I]; q < bp[I + 1]; q++) if (bc[q] == I) { dq = q; break; }
                if (dq < 0) { lbad++; continue; }
                const float *v = bv + 9 * (size_t)dq;
                const double a00 = v[0], a11 = v[4], a22 = v[8];
                const double a10 = 0.5 * ((double)v[1] + (double)v[3]);
                const double a20 = 0.5 * ((double)v[2] + (double)v[6]);
                const double a21 = 0.5 * ((double)v[5] + (double)v[7]);
                if (!(a00 > 0.0 && a11 > 0.0 && a22 > 0.0)) { lbad++; continue; }
                const double l00 = std::sqrt(a00), l10 = a10 / l00, d11 = a11 - l10 * l10;
                if (!(d11 > 1e-10 * a11)) { lbad++; continue; }
                const double l11 = std::sqrt(d11), l20 = a20 / l00, l21 = (a21 - l20 * l10) / l11, d22 = a22 - l20 * l20 - l21 * l21;
                if (!(d22 > 1e-10 * a22)) { lbad++; continue; }
                const double l22 = std::sqrt(d22);
                const double i00 = 1.0 / l00, i11 = 1.0 / l11, i22 = 1.0 / l22;
                const double i10 = -l10 * i00 * i11, i21 = -l21 * i11 * i22, i20 = -(l20 * i00 + l21 * i10) * i22;
                float *L = Lp + 6 * (size_t)I, *Li = Lip + 6 * (size_t)I;
                L[0] = (float)l00; L[1] = (float)l10; L[2] = (float)l11; L[3] = (float)l20; L[4] = (float)l21; L[5] = (float)l22;
                Li[0] = (float)i00; Li[1] = (float)i10; Li[2] = (float)i11; Li[3] = (float)i20; Li[4] = (float)i21; Li[5] = (float)i22;
            }
            return lbad;
        };
        if (fsspin::threads() > 1 && nb >= 1024) {
            bad = (int)fsspin::preduce_sum(nb, [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { return (double)chol_range(lo, hi); });
        } else {
#pragma omp parallel for schedule(static) reduction(+ : bad) num_threads(work_thr) if (nb > 2048)
            for (int I = 0; I < nb; I++) bad += chol_range(I, I + 1);
        }
        if (bad == 0) use_b3 = true;
    }

    // Build/update symmetrically-scaled FP16 bval_h (column-major per 3x3 block for AVX2+F16C) and uint16 bcol16.
    // When use_b3 is true: uses 3x3 block Cholesky L_I^{-1} A_{IJ} L_J^{-T} and omits the diagonal block (= I_3)!
    void build_bval_h(int work_thr, bool refill)
    {
        use_fp16 = false;
        use_u16_col = false;
#ifdef __F16C__
        if (device_cycle() || knob("FS_CPU_BSR_FP16", 1) == 0) return;
        const std::ptrdiff_t *bp = bptr.data();
        const int *bc = bcol.data();
        const float *bv = bval.get(), *sp = s32.data();
        // A refresh can change use_b3 (a diagonal block that is no longer, or is again, positive definite). The two layouts
        // differ in length and columns, so new values do not fit into the other one's arrays.
        if (packed_b3 != (int)use_b3) refill = false;
        packed_b3 = use_b3;
        if (use_b3) {
            if (!refill || (int)bptr_h.size() != nb + 1) {
                bptr_h.resize((size_t)nb + 1);
                bptr_h[0] = 0;
                for (int I = 0; I < nb; I++) bptr_h[I + 1] = bptr_h[I] + (bp[I + 1] - bp[I] - 1);
                const size_t nnz_off = (size_t)bptr_h[nb];
                bval_h.reset(new uint16_t[9 * nnz_off + 4]);
                for (int t = 0; t < 4; t++) bval_h[9 * nnz_off + (size_t)t] = 0;
                if (nb <= 65535) { bcol16.resize(nnz_off); bcol_h.clear(); use_u16_col = true; }
                else { bcol_h.resize(nnz_off); bcol16.clear(); use_u16_col = false; }
            } else {
                const size_t nnz_off = (size_t)bptr_h[nb];
                use_u16_col = (bcol16.size() == nnz_off && nb <= 65535);
                if (!bval_h) { bval_h.reset(new uint16_t[9 * nnz_off + 4]); for (int t = 0; t < 4; t++) bval_h[9 * nnz_off + (size_t)t] = 0; }
            }
            const std::ptrdiff_t *bph = bptr_h.data();
            const float *Lip = Li_tri.data();
            uint16_t *bh = bval_h.get();
            uint16_t *bc16 = use_u16_col ? bcol16.data() : nullptr;
            int *bch = use_u16_col ? nullptr : bcol_h.data();
            const bool fill_c = !refill;
            auto body_b3 = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t I = lo; I < hi; I++) {
                    const float *Li = Lip + 6 * (size_t)I;
                    const float a00 = Li[0], a10 = Li[1], a11 = Li[2], a20 = Li[3], a21 = Li[4], a22 = Li[5];
                    std::ptrdiff_t dst = bph[I];
                    for (std::ptrdiff_t q = bp[I]; q < bp[I + 1]; q++) {
                        const int J = bc[q];
                        if (J == I) continue;
                        if (fill_c) { if (bc16) bc16[dst] = (uint16_t)J; else bch[dst] = J; }
                        const float *Lj = Lip + 6 * (size_t)J;
                        const float b00 = Lj[0], b10 = Lj[1], b11 = Lj[2], b20 = Lj[3], b21 = Lj[4], b22 = Lj[5];
                        const float *v = bv + 9 * (size_t)q;
                        // T = Li * A
                        const float t00 = a00 * v[0], t01 = a00 * v[1], t02 = a00 * v[2];
                        const float t10 = a10 * v[0] + a11 * v[3], t11 = a10 * v[1] + a11 * v[4], t12 = a10 * v[2] + a11 * v[5];
                        const float t20 = a20 * v[0] + a21 * v[3] + a22 * v[6];
                        const float t21 = a20 * v[1] + a21 * v[4] + a22 * v[7];
                        const float t22 = a20 * v[2] + a21 * v[5] + a22 * v[8];
                        // M = T * Lj^T in column-major order: [col0: m00,m10,m20 | col1: m01,m11,m21 | col2: m02,m12,m22]
                        alignas(32) float sv[8] = {
                            t00 * b00, t10 * b00, t20 * b00,
                            t00 * b10 + t01 * b11, t10 * b10 + t11 * b11, t20 * b10 + t21 * b11,
                            t00 * b20 + t01 * b21 + t02 * b22, t10 * b20 + t11 * b21 + t12 * b22
                        };
                        const float m22 = t20 * b20 + t21 * b21 + t22 * b22;
                        _mm_storeu_si128((__m128i *)(bh + 9 * (size_t)dst), _mm256_cvtps_ph(_mm256_load_ps(sv), _MM_FROUND_TO_NEAREST_INT));
                        bh[9 * (size_t)dst + 8] = (uint16_t)_cvtss_sh(m22, _MM_FROUND_TO_NEAREST_INT);
                        dst++;
                    }
                }
            };
            if (fsspin::threads() > 1 && nb >= 1024) fsspin::prange(nb, body_b3);
            else {
#pragma omp parallel for schedule(static) num_threads(work_thr) if (nb > 2048)
                for (int I = 0; I < nb; I++) body_b3(I, I + 1);
            }
            use_fp16 = true;
            return;
        }
        const size_t nnzb = (size_t)bptr[nb];
        if (!refill) {
            bval_h.reset(new uint16_t[9 * nnzb + 4]);
            for (int t = 0; t < 4; t++) bval_h[9 * nnzb + (size_t)t] = 0;
            if (nb <= 65535) {
                bcol16.resize(nnzb);
                use_u16_col = true;
            }
        } else {
            use_u16_col = (bcol16.size() == nnzb && nb <= 65535);
            if (!bval_h) { bval_h.reset(new uint16_t[9 * nnzb + 4]); for (int t = 0; t < 4; t++) bval_h[9 * nnzb + (size_t)t] = 0; }
        }
        uint16_t *bh = bval_h.get();
        uint16_t *bc16 = use_u16_col ? bcol16.data() : nullptr;
        const bool fill_c16 = !refill && use_u16_col;
        auto body = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t I = lo; I < hi; I++) {
                const float si0 = sp[3 * I], si1 = sp[3 * I + 1], si2 = sp[3 * I + 2];
                for (std::ptrdiff_t q = bp[I]; q < bp[I + 1]; q++) {
                    const int J = bc[q];
                    if (fill_c16) bc16[q] = (uint16_t)J;
                    const float sj0 = sp[3 * J], sj1 = sp[3 * J + 1], sj2 = sp[3 * J + 2];
                    const float *v = bv + 9 * (size_t)q;
                    // Column-major packing: [col0: 0,3,6 | col1: 1,4,7 | col2: 2,5,8]
                    alignas(32) float sv[8] = {
                        v[0] * si0 * sj0, v[3] * si1 * sj0, v[6] * si2 * sj0,
                        v[1] * si0 * sj1, v[4] * si1 * sj1, v[7] * si2 * sj1,
                        v[2] * si0 * sj2, v[5] * si1 * sj2
                    };
                    _mm_storeu_si128((__m128i *)(bh + 9 * (size_t)q), _mm256_cvtps_ph(_mm256_load_ps(sv), _MM_FROUND_TO_NEAREST_INT));
                    bh[9 * (size_t)q + 8] = (uint16_t)_cvtss_sh(v[8] * si2 * sj2, _MM_FROUND_TO_NEAREST_INT);
                }
            }
        };
        if (fsspin::threads() > 1 && nb >= 1024) fsspin::prange(nb, body);
        else {
#pragma omp parallel for schedule(static) num_threads(work_thr) if (nb > 2048)
            for (int I = 0; I < nb; I++) body(I, I + 1);
        }
        use_fp16 = true;
#else
        (void)work_thr; (void)refill;
#endif
    }

    // Largest Ritz value of the first m Lanczos steps and its residual |beta_m y_m|: an eigenvalue lies within the
    // residual of the Ritz value (Parlett, The Symmetric Eigenvalue Problem, ch. 13).
    static void top_ritz(const double *al, const double *be, int m, double beta, double &theta, double &res)
    {
        theta = tridiag_lmax(al, be, m, 50);
        double yp = 0, y = 1, ss = 1;
        for (int i = 0; i + 1 < m; i++) {
            const double yn = ((theta - al[i]) * y - (i ? be[i - 1] * yp : 0.0)) / be[i];
            yp = y; y = yn; ss += y * y;
        }
        res = beta * std::fabs(y) / std::sqrt(ss);
    }

    // The smoother's coefficients for the largest eigenvalue hi, with room above it.
    void cheb_coefficients(double hi, double room)
    {
        cheb_window(hi, prm.lower, room, prm.degree, prm.kind, al, be);
    }

    // Lanczos on Ah = L^{-1} A L^{-T} (use_b3) in the Euclidean inner product, 5 steps or more: vAv() writes w = Ah v and
    // returns v'w. v needs the start vector's room of n values, plus what vAv reads past them.
    // The largest Ritz value comes from below. With one material its residual fits into the 12 % added to it after five
    // steps. A few nodes where stiff meets soft can hold a larger eigenvalue that a random start hardly contains: it shows
    // as a residual that does not fall, and the steps go on. A bound too low makes the smoother grow there and the V-cycle
    // indefinite.
    template <class Mv> void lanczos_b3(int work_thr, bool spin, const char *what, float *v, float *vp, const float *w, Mv &&vAv)
    {
        const int lz = (int)knob("FS_AMG_LANCZOS", 5);
        const double hmul = knob("FS_AMG_LANCZOS_HIGHER", 1.12); // room above the Ritz value
        const bool grow_lz = knob("FS_AMG_LANCZOS_GROW", 1) != 0;
        const double s0 = par_sum(spin, n, 8192, work_thr, [=](std::ptrdiff_t lo, std::ptrdiff_t hi_i) {
            double s = 0;
            for (std::ptrdiff_t i = lo; i < hi_i; i++) {
                const float vi = start_value(i);
                v[i] = vi; vp[i] = 0.0f; s += (double)vi * vi;
            }
            return s;
        });
        double beta = std::sqrt(s0), al_t[32], be_t[32], hi = 1.0;
        int m_lz = 0; double res = 0;
        const int min_lz = std::min(std::max(lz, 5), 30), max_lz = grow_lz ? 30 : min_lz;
        for (int it = 0; it < max_lz && beta > 0.0; it++) {
            const float sc = (float)(1.0 / beta), bprev = it ? (float)beta : 0.0f;
            const double alpha = vAv() * ((double)sc * (double)sc);
            const float af = (float)alpha;
            const double s = par_sum(spin, n, 8192, work_thr, [=](std::ptrdiff_t lo, std::ptrdiff_t hi_i) {
                double acc = 0;
                for (std::ptrdiff_t i = lo; i < hi_i; i++) {
                    const float vi = sc * v[i], t = sc * w[i] - af * vi - bprev * vp[i];
                    vp[i] = vi; v[i] = t; acc += (double)t * t;
                }
                return acc;
            });
            al_t[m_lz] = alpha;
            if (it) be_t[m_lz - 1] = beta;
            m_lz++;
            beta = std::sqrt(s);
            if (!(beta > 1e-10 * std::fabs(alpha))) break;
            if (m_lz >= min_lz) { top_ritz(al_t, be_t, m_lz, beta, hi, res); if (res <= (hmul - 1.0) * hi) break; }
        }
        if (m_lz > 0) top_ritz(al_t, be_t, m_lz, beta, hi, res);
        if (g_aprof.on) std::fprintf(stderr, "prof: fastgeo spectral radius %.6g (%d rows, %s) %d steps residual %.3g\n", hi, n, what, m_lz, res);
        rho_raw = hi;
        cheb_coefficients(hi, hmul);
    }
    // f(lo, hi), a sum over a range, over all of [0, m): on the spinning team, else with OpenMP from omp_min on
    template <class F> static double par_sum(bool spin, std::ptrdiff_t m, std::ptrdiff_t omp_min, int work_thr, F f)
    {
        if (spin) return fsspin::preduce_sum(m, f);
        double s = 0;
#pragma omp parallel for schedule(static) reduction(+ : s) num_threads(work_thr) if (m > omp_min)
        for (std::ptrdiff_t i = 0; i < m; i++) s += f(i, i + 1);
        return s;
    }
    static float start_value(std::ptrdiff_t i)
    {
        uint64_t z = (uint64_t)i * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull;
        z ^= z >> 31; z *= 0xBF58476D1CE4E5B9ull; z ^= z >> 29;
        return (float)((double)(z >> 11) / 9007199254740992.0 - 0.5);
    }

#ifdef __F16C__
    // One block row of column-major 3x3 FP16 blocks times a vector, in registers: 2 blocks at a time, with Four 4 at a time first.
    // Loads four values at a node's three.
    template <bool Four>
    static inline void bsr16_row(std::ptrdiff_t q0, std::ptrdiff_t q1, const uint16_t *bh, const uint16_t *bc16, const int *bc32,
                                 const float *xin, float &y0, float &y1, float &y2)
    {
        __m256 acc0 = _mm256_setzero_ps();
        std::ptrdiff_t q = q0;
        if constexpr (Four) {
            __m256 acc1 = _mm256_setzero_ps();
            for (; q + 3 < q1; q += 4) {
                const std::ptrdiff_t c0 = 3 * (std::ptrdiff_t)(bc16 ? (int)bc16[q]     : bc32[q]);
                const std::ptrdiff_t c1 = 3 * (std::ptrdiff_t)(bc16 ? (int)bc16[q + 1] : bc32[q + 1]);
                const std::ptrdiff_t c2 = 3 * (std::ptrdiff_t)(bc16 ? (int)bc16[q + 2] : bc32[q + 2]);
                const std::ptrdiff_t c3 = 3 * (std::ptrdiff_t)(bc16 ? (int)bc16[q + 3] : bc32[q + 3]);
                const __m256 x01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(xin + c0)), _mm_loadu_ps(xin + c1), 1);
                const __m256 x23 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(xin + c2)), _mm_loadu_ps(xin + c3), 1);
                const uint16_t *h0 = bh + 9 * (size_t)q, *h1 = h0 + 9, *h2 = h0 + 18, *h3 = h0 + 27;
                const __m128i p0 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h0 + 0)), _mm_loadl_epi64((const __m128i *)(h1 + 0)));
                const __m128i p1 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h0 + 3)), _mm_loadl_epi64((const __m128i *)(h1 + 3)));
                const __m128i p2 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h0 + 6)), _mm_loadl_epi64((const __m128i *)(h1 + 6)));
                acc0 = fm256(_mm256_cvtph_ps(p0), _mm256_shuffle_ps(x01, x01, 0x00), acc0);
                acc0 = fm256(_mm256_cvtph_ps(p1), _mm256_shuffle_ps(x01, x01, 0x55), acc0);
                acc0 = fm256(_mm256_cvtph_ps(p2), _mm256_shuffle_ps(x01, x01, 0xAA), acc0);
                const __m128i q0h = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h2 + 0)), _mm_loadl_epi64((const __m128i *)(h3 + 0)));
                const __m128i q1h = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h2 + 3)), _mm_loadl_epi64((const __m128i *)(h3 + 3)));
                const __m128i q2h = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h2 + 6)), _mm_loadl_epi64((const __m128i *)(h3 + 6)));
                acc1 = fm256(_mm256_cvtph_ps(q0h), _mm256_shuffle_ps(x23, x23, 0x00), acc1);
                acc1 = fm256(_mm256_cvtph_ps(q1h), _mm256_shuffle_ps(x23, x23, 0x55), acc1);
                acc1 = fm256(_mm256_cvtph_ps(q2h), _mm256_shuffle_ps(x23, x23, 0xAA), acc1);
            }
            acc0 = _mm256_add_ps(acc0, acc1);
        }
        for (; q + 1 < q1; q += 2) {
            const std::ptrdiff_t c0 = 3 * (std::ptrdiff_t)(bc16 ? (int)bc16[q]     : bc32[q]);
            const std::ptrdiff_t c1 = 3 * (std::ptrdiff_t)(bc16 ? (int)bc16[q + 1] : bc32[q + 1]);
            const __m256 x01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(xin + c0)), _mm_loadu_ps(xin + c1), 1);
            const uint16_t *h0 = bh + 9 * (size_t)q, *h1 = h0 + 9;
            const __m128i p0 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h0 + 0)), _mm_loadl_epi64((const __m128i *)(h1 + 0)));
            const __m128i p1 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h0 + 3)), _mm_loadl_epi64((const __m128i *)(h1 + 3)));
            const __m128i p2 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h0 + 6)), _mm_loadl_epi64((const __m128i *)(h1 + 6)));
            acc0 = fm256(_mm256_cvtph_ps(p0), _mm256_shuffle_ps(x01, x01, 0x00), acc0);
            acc0 = fm256(_mm256_cvtph_ps(p1), _mm256_shuffle_ps(x01, x01, 0x55), acc0);
            acc0 = fm256(_mm256_cvtph_ps(p2), _mm256_shuffle_ps(x01, x01, 0xAA), acc0);
        }
        __m128 sum = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
        if (q < q1) {
            const std::ptrdiff_t c = 3 * (std::ptrdiff_t)(bc16 ? (int)bc16[q] : bc32[q]);
            const __m128 xv = _mm_loadu_ps(xin + c);
            const uint16_t *h = bh + 9 * (size_t)q;
            sum = fm128(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(h + 0))), _mm_shuffle_ps(xv, xv, 0x00), sum);
            sum = fm128(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(h + 3))), _mm_shuffle_ps(xv, xv, 0x55), sum);
            sum = fm128(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(h + 6))), _mm_shuffle_ps(xv, xv, 0xAA), sum);
        }
        alignas(16) float sv[4];
        _mm_store_ps(sv, sum);
        y0 = sv[0]; y1 = sv[1]; y2 = sv[2];
    }
#endif

    // Ah = I + Ah_off from the FP16 blocks, with AVX2 + F16C
    void compute_cheb_b3(int work_thr)
    {
#ifdef __F16C__
        const std::ptrdiff_t *bph = bptr_h.data();
        const uint16_t *bh = bval_h.get();
        const uint16_t *bc16 = use_u16_col ? bcol16.data() : nullptr;
        const int *bc32 = bcol_h.data();
        const bool spin = fsspin::threads() > 1 && nb >= 1024;
        std::unique_ptr<float[]> pv(new float[(size_t)n + 1]), pvp(new float[(size_t)n]), pw(new float[(size_t)n]);
        float *v = pv.get(), *w = pw.get();
        v[n] = 0.0f; // bsr16_row loads four values at a node's three
        lanczos_b3(work_thr, spin, "lanczos+b3", v, pvp.get(), w, [&]() {
            return par_sum(spin, nb, 2048, work_thr, [=](std::ptrdiff_t lo, std::ptrdiff_t hi_i) {
                double s = 0;
                for (std::ptrdiff_t I = lo; I < hi_i; I++) {
                    float y0, y1, y2;
                    bsr16_row<false>(bph[I], bph[I + 1], bh, bc16, bc32, v, y0, y1, y2);
                    const std::ptrdiff_t i3 = 3 * I;
                    y0 += v[i3]; y1 += v[i3 + 1]; y2 += v[i3 + 2];
                    w[i3] = y0; w[i3 + 1] = y1; w[i3 + 2] = y2;
                    s += (double)y0 * v[i3] + (double)y1 * v[i3 + 1] + (double)y2 * v[i3 + 2];
                }
                return s;
            });
        });
#else
        compute_cheb(work_thr);
#endif
    }

    // Ah directly from the float32 blocks (for the GPU path, where the CPU's FP16 bval_h is skipped)
    void compute_cheb_b3_f32(int work_thr)
    {
        const std::ptrdiff_t *bp = bptr.data();
        const int *bc = bcol.data();
        const float *bv = bval.get(), *Lip = Li_tri.data();
        const bool spin = fsspin::threads() > 1 && nb >= 1024;
        std::unique_ptr<float[]> pv(new float[(size_t)n]), pvp(new float[(size_t)n]), pu(new float[(size_t)n]), pw(new float[(size_t)n]);
        float *v = pv.get(), *u = pu.get(), *w = pw.get();
        auto prep_u = [=](std::ptrdiff_t lo, std::ptrdiff_t hi_i) {
            for (std::ptrdiff_t I = lo; I < hi_i; I++) {
                const std::ptrdiff_t i3 = 3 * I;
                const float *Li = Lip + 6 * (size_t)I;
                const float v0 = v[i3], v1 = v[i3 + 1], v2 = v[i3 + 2];
                u[i3]     = Li[0] * v0 + Li[1] * v1 + Li[3] * v2;
                u[i3 + 1] =              Li[2] * v1 + Li[4] * v2;
                u[i3 + 2] =                           Li[5] * v2;
            }
        };
        auto mv_dot = [=](std::ptrdiff_t lo, std::ptrdiff_t hi_i) {
            double s = 0;
            for (std::ptrdiff_t I = lo; I < hi_i; I++) {
                float y0 = 0, y1 = 0, y2 = 0;
                for (std::ptrdiff_t j = bp[I]; j < bp[I + 1]; j++) {
                    const float *a = bv + 9 * (size_t)j, *x = u + 3 * (std::ptrdiff_t)bc[j];
                    y0 += a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
                    y1 += a[3] * x[0] + a[4] * x[1] + a[5] * x[2];
                    y2 += a[6] * x[0] + a[7] * x[1] + a[8] * x[2];
                }
                const std::ptrdiff_t i3 = 3 * I;
                const float *Li = Lip + 6 * (size_t)I;
                const float w0 = Li[0] * y0;
                const float w1 = Li[1] * y0 + Li[2] * y1;
                const float w2 = Li[3] * y0 + Li[4] * y1 + Li[5] * y2;
                w[i3] = w0; w[i3 + 1] = w1; w[i3 + 2] = w2;
                s += (double)w0 * v[i3] + (double)w1 * v[i3 + 1] + (double)w2 * v[i3 + 2];
            }
            return s;
        };
        lanczos_b3(work_thr, spin, "lanczos+b3+f32", v, pvp.get(), w, [&]() {
            if (spin) fsspin::prange(nb, prep_u);
            else {
#pragma omp parallel for schedule(static) num_threads(work_thr) if (nb > 2048)
                for (int I = 0; I < nb; I++) prep_u(I, I + 1);
            }
            return par_sum(spin, nb, 2048, work_thr, mv_dot);
        });
    }

    // Estimate largest eigenvalue of D^{-1} A via 8-step Lanczos in the D inner product on BSR32.
    void compute_cheb(int work_thr)
    {
        const int lz = (int)knob("FS_AMG_LANCZOS", 8);
        const double hmul = knob("FS_AMG_LANCZOS_HIGHER", 1.2);
        const bool grow_lz = knob("FS_AMG_LANCZOS_GROW", 1) != 0;
        const std::ptrdiff_t *bp = bptr.data();
        const int *bc = bcol.data();
        const float *bv = bval.get(), *m32 = M32.data();
        const bool spin = fsspin::threads() > 1 && nb >= 1024;
        double hi = 1.0, res = 0;
        int m_lz = 0;
        std::unique_ptr<float[]> pv(new float[n]), pvp(new float[n]), pw(new float[n]);
        float *v = pv.get(), *vp = pvp.get(), *w = pw.get();
        const double s0 = par_sum(spin, nb, 2048, work_thr, [=](std::ptrdiff_t lo, std::ptrdiff_t hi_i) {
            double s = 0;
            for (std::ptrdiff_t i = 3 * lo; i < 3 * hi_i; i++) {
                const float vi = start_value(i);
                v[i] = vi; vp[i] = 0.0f;
                if (m32[i] > 0.0f) s += (double)vi * vi / (double)m32[i];
            }
            return s;
        });
        double beta = std::sqrt(s0);
        double al_t[32], be_t[32];
        const int min_lz = std::min(std::max(lz, 5), 30), max_lz = grow_lz ? 30 : min_lz;
        for (int it = 0; it < max_lz && beta > 0.0; it++) {
            const float sc = (float)(1.0 / beta), bprev = it ? (float)beta : 0.0f;
            double alpha = par_sum(spin, nb, 2048, work_thr, [=](std::ptrdiff_t lo, std::ptrdiff_t hi_i) {
                double s = 0;
                for (std::ptrdiff_t I = lo; I < hi_i; I++) {
                    float y0 = 0, y1 = 0, y2 = 0;
                    for (std::ptrdiff_t j = bp[I]; j < bp[I + 1]; j++) {
                        const float *a = bv + 9 * (size_t)j, *x = v + 3 * (std::ptrdiff_t)bc[j];
                        y0 += a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
                        y1 += a[3] * x[0] + a[4] * x[1] + a[5] * x[2];
                        y2 += a[6] * x[0] + a[7] * x[1] + a[8] * x[2];
                    }
                    const std::ptrdiff_t i3 = 3 * I;
                    w[i3] = y0; w[i3 + 1] = y1; w[i3 + 2] = y2;
                    s += (double)y0 * v[i3] + (double)y1 * v[i3 + 1] + (double)y2 * v[i3 + 2];
                }
                return s;
            });
            alpha *= (double)sc * (double)sc;
            const float af = (float)alpha;
            const double s = par_sum(spin, n, 8192, work_thr, [=](std::ptrdiff_t lo, std::ptrdiff_t hi_i) {
                double acc = 0;
                for (std::ptrdiff_t i = lo; i < hi_i; i++) {
                    const float vi = sc * v[i], t = sc * m32[i] * w[i] - af * vi - bprev * vp[i];
                    vp[i] = vi; v[i] = t;
                    if (m32[i] > 0.0f) acc += (double)t * t / (double)m32[i];
                }
                return acc;
            });
            al_t[m_lz] = alpha;
            if (it) be_t[m_lz - 1] = beta;
            m_lz++;
            beta = std::sqrt(s);
            if (!(beta > 1e-10 * std::fabs(alpha))) break;
            if (m_lz >= min_lz) { top_ritz(al_t, be_t, m_lz, beta, hi, res); if (res <= (hmul - 1.0) * hi) break; }
        }
        if (m_lz > 0) top_ritz(al_t, be_t, m_lz, beta, hi, res);
        if (g_aprof.on) std::fprintf(stderr, "prof: fastgeo spectral radius %.6g (%d rows, lanczos) %d steps residual %.3g\n", hi, n, m_lz, res);
        rho_raw = hi;
        cheb_coefficients(hi, hmul);
    }

    // The plain prolongator's blocks without values: one block per node, that of its aggregate.
    void plain_pattern(BlockP &P) const
    {
        P.k = k_null;
        P.base = g_base;
        P.nk = g_nk;
        P.ptr.resize((size_t)nb + 1);
        for (int I = 0; I <= nb; I++) P.ptr[I] = I;
        P.agg.resize((size_t)nb);
        std::copy(g_agg.begin(), g_agg.end(), P.agg.begin());
        P.val.resize((size_t)nb * 3 * k_null + BlockP::PAD);
        std::fill(P.val.end() - BlockP::PAD, P.val.end(), 0.0f);
        P.transpose();
    }

    // The cycle around o.bp: its work vectors, or rows of R and P for the OpenCL backend. The device cycle takes the plain
    // P as L'P with the block-Jacobi factor L; the CPU cycle reads P as it is and applies L on the way.
    void build_own(OwnCycle &o, bool refill) const
    {
        const bool ocl_only = device_cycle();
        if (!refill) {
            o.has_l1 = prm.three;
            o.fused = !prm.smooth && !ocl_only;
            if (!ocl_only) cycle_vectors(o);
            o.ok = true;
        }
        if (!ocl_only && !prm.device_rows) return;
        rows_of_blocks(o);
        if (prm.smooth || !use_b3) return;
        const auto scale = [](const float *L, float &p0, float &p1, float &p2) {
            p0 = L[0] * p0 + L[1] * p1 + L[3] * p2;
            p1 = L[2] * p1 + L[4] * p2;
            p2 = L[5] * p2;
        };
#pragma omp parallel for schedule(static)
        for (int I = 0; I < nb; I++) {
            float *p = &o.pval[(size_t)o.pptr[3 * (size_t)I]];
            const int m = (int)(o.pptr[3 * (size_t)I + 1] - o.pptr[3 * (size_t)I]);
            for (int q = 0; q < m; q++) scale(&L_tri[6 * (size_t)I], p[q], p[m + q], p[2 * m + q]);
        }
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t w = 0; w < (std::ptrdiff_t)o.rval.size(); w += 3) scale(&L_tri[2 * (size_t)o.rcol[w]], o.rval[w], o.rval[w + 1], o.rval[w + 2]);
    }

    // Build smoothed prolongator Ps = (I - om D^-1 A) P_tent in parallel, straight into the cycle's blocks.
    void build_smooth_p(double om, BlockP &P)
    {
        const int k = k_null;
        const std::ptrdiff_t *bp = bptr.data();
        const int *bc = bcol.data();
        const float *bv = bval.get();
        const double *pv = pval_d.data(), *di = dinv.data();
        P.k = k;
        P.base = g_base;
        P.nk = g_nk;
        P.ptr.assign((size_t)nb + 1, 0);
        for (int pass = 0; pass < 2; pass++) {
#pragma omp parallel
            {
                std::vector<int64_t> mark((size_t)nagg, -1);
                std::vector<int32_t> list;
                std::vector<double> acc(pass ? (size_t)nagg * (size_t)(3 * k) : 0);
#pragma omp for schedule(static)
                for (int I = 0; I < nb; I++) {
                    const int32_t a0 = g_agg[I];
                    mark[a0] = I;
                    if (!pass) {
                        std::ptrdiff_t c = g_nk[a0] > 0;
                        for (std::ptrdiff_t q = bp[I]; q < bp[I + 1]; q++) {
                            const int32_t a = g_agg[bc[q]];
                            if (mark[a] != I) { mark[a] = I; c += g_nk[a] > 0; }
                        }
                        P.ptr[I + 1] = c;
                        continue;
                    }
                    list.clear();
                    if (g_nk[a0] > 0) {
                        list.push_back(a0);
                        double *ac0 = &acc[(size_t)a0 * 3 * k];
                        for (int t = 0; t < 3 * k; t++) ac0[t] = 0.0;
                    }
                    for (std::ptrdiff_t q = bp[I]; q < bp[I + 1]; q++) {
                        const int J = bc[q];
                        const int32_t a = g_agg[J];
                        const int m = g_nk[a];
                        if (m == 0) continue;
                        double *ac0 = &acc[(size_t)a * 3 * k], *ac1 = ac0 + k, *ac2 = ac1 + k;
                        if (mark[a] != I) {
                            mark[a] = I;
                            list.push_back(a);
                            for (int t = 0; t < m; t++) { ac0[t] = 0.0; ac1[t] = 0.0; ac2[t] = 0.0; }
                        }
                        const float *v = bv + 9 * (size_t)q;
                        const double r00 = v[0], r01 = v[1], r02 = v[2];
                        const double r10 = v[3], r11 = v[4], r12 = v[5];
                        const double r20 = v[6], r21 = v[7], r22 = v[8];
                        const double *pj0 = pv + (size_t)J * 3 * k, *pj1 = pj0 + k, *pj2 = pj1 + k;
                        for (int t = 0; t < m; t++) {
                            const double p0 = pj0[t], p1 = pj1[t], p2 = pj2[t];
                            ac0[t] += r00 * p0 + r01 * p1 + r02 * p2;
                            ac1[t] += r10 * p0 + r11 * p1 + r12 * p2;
                            ac2[t] += r20 * p0 + r21 * p1 + r22 * p2;
                        }
                    }
                    std::sort(list.begin(), list.end());
                    std::ptrdiff_t e = P.ptr[I];
                    for (int32_t a : list) {
                        const double *ac = &acc[(size_t)a * 3 * k];
                        const int m = g_nk[a];
                        float *d = &P.val[(size_t)e * 3 * k];
                        P.agg[e++] = a;
                        for (int r = 0; r < 3; r++) {
                            const double *pi = (a == a0) ? &pv[(3 * (size_t)I + r) * k] : nullptr;
                            const double sc = om * di[3 * (size_t)I + r];
                            for (int t = 0; t < k; t++)
                                d[r * k + t] = t < m ? (float)((pi ? pi[t] : 0.0) - sc * ac[r * k + t]) : 0.0f;
                        }
                    }
                }
            }
            if (!pass) {
                for (int I = 0; I < nb; I++) P.ptr[I + 1] += P.ptr[I];
                P.agg.resize((size_t)P.ptr[nb]);
                P.val.resize((size_t)P.ptr[nb] * 3 * k + BlockP::PAD);
                std::fill(P.val.end() - BlockP::PAD, P.val.end(), 0.0f);
            }
        }
        P.transpose();
        NoInitVec<double>().swap(pval_d); // Ps has it; retentative() writes it anew
    }

    // Ac = (1/over) Ps' A Ps with dense blocks: Ps holds one 3 x k block per node and aggregate (columns an aggregate does not
    // have are zero), so the pattern is worked out once per block and the products run on whole blocks. K = k_null, 0: any.
    template <int K> Csr galerkin_smooth_blocks(const BlockP &P) const
    {
        const int k = K ? K : k_null;
        const size_t bs = 3 * (size_t)k, cs = (size_t)k * k;
        const std::ptrdiff_t *bp = bptr.data();
        const int *bc = bcol.data();
        const float *bv = bval.get();
        // 1. Ps
        const std::vector<std::ptrdiff_t> &pp = P.ptr, &tp = P.tptr;
        const int32_t *pa = P.agg.data(), *ti = P.tnode.data(), *te = P.tblk.data();
        const float *pv = P.val.data();
        std::vector<std::ptrdiff_t> ap((size_t)nb + 1, 0);
        NoInitVec<int32_t> aa;
        NoInitVec<double> av;
        // 2. A Ps
        for (int pass = 0; pass < 2; pass++) {
#pragma omp parallel
            {
                std::vector<int> mark((size_t)nagg, -1);
                std::vector<std::ptrdiff_t> at((size_t)nagg);
#pragma omp for schedule(static)
                for (int I = 0; I < nb; I++) {
                    std::ptrdiff_t c = pass ? ap[I] : 0;
                    for (std::ptrdiff_t q = bp[I]; q < bp[I + 1]; q++) {
                        const int J = bc[q];
                        const float *v = bv + 9 * (size_t)q;
                        for (std::ptrdiff_t e = pp[J]; e < pp[J + 1]; e++) {
                            const int32_t a = pa[e];
                            const bool first = mark[a] != I;
                            if (first) { mark[a] = I; at[a] = c++; }
                            if (!pass) continue;
                            double *d = &av[(size_t)at[a] * bs];
                            if (first) { aa[at[a]] = a; std::fill(d, d + bs, 0.0); }
                            const float *x = pv + (size_t)e * bs;
                            for (int r = 0; r < 3; r++) {
                                const double v0 = v[3 * r], v1 = v[3 * r + 1], v2 = v[3 * r + 2];
                                double *dr = d + r * k;
#pragma omp simd
                                for (int t = 0; t < k; t++) dr[t] += v0 * x[t] + v1 * x[k + t] + v2 * x[2 * k + t];
                            }
                        }
                    }
                    if (!pass) ap[I + 1] = c;
                }
            }
            if (!pass) {
                for (int I = 0; I < nb; I++) ap[I + 1] += ap[I];
                aa.resize((size_t)ap[nb]);
                av.resize((size_t)ap[nb] * bs);
            }
        }
        // 3. Ps' (A Ps), one aggregate's rows at a time
        const double inv_over = 1.0 / prm.over;
        Csr Ac;
        Ac.n = nc;
        Ac.ptr.assign((size_t)nc + 1, 0);
        for (int pass = 0; pass < 2; pass++) {
#pragma omp parallel
            {
                std::vector<int64_t> mark((size_t)nagg, -1);
                std::vector<int32_t> list;
                std::vector<double> acc(pass ? (size_t)nagg * cs : 0);
#pragma omp for schedule(dynamic, 1)
                for (int64_t a = 0; a < nagg; a++) {
                    if (g_nk[a] == 0) continue;
                    list.clear();
                    for (std::ptrdiff_t w = tp[a]; w < tp[a + 1]; w++) {
                        const int I = ti[w];
                        const float *x = pv + (size_t)te[w] * bs;
                        for (std::ptrdiff_t q = ap[I]; q < ap[I + 1]; q++) {
                            const int32_t b = aa[q];
                            if (mark[b] != a) {
                                mark[b] = a;
                                list.push_back(b);
                                if (pass) std::fill_n(&acc[(size_t)b * cs], cs, 0.0);
                            }
                            if (!pass) continue;
                            const double *y = &av[(size_t)q * bs];
                            double *d = &acc[(size_t)b * cs];
                            for (int r = 0; r < k; r++) {
                                const double x0 = x[r], x1 = x[k + r], x2 = x[2 * k + r];
                                double *dr = d + r * k;
#pragma omp simd
                                for (int t = 0; t < k; t++) dr[t] += x0 * y[t] + x1 * y[k + t] + x2 * y[2 * k + t];
                            }
                        }
                    }
                    if (!pass) {
                        int c = 0;
                        for (int32_t b : list) c += g_nk[b];
                        for (int r = 0; r < g_nk[a]; r++) Ac.ptr[(size_t)g_base[a] + r + 1] = c;
                        continue;
                    }
                    std::sort(list.begin(), list.end()); // g_base rises with the aggregate
                    for (int r = 0; r < g_nk[a]; r++) {
                        auto o = Ac.ptr[(size_t)g_base[a] + r];
                        for (int32_t b : list)
                            for (int t = 0; t < g_nk[b]; t++) {
                                Ac.col[o] = g_base[b] + t;
                                Ac.val[o++] = inv_over * acc[(size_t)b * cs + (size_t)(r * k + t)];
                            }
                    }
                }
            }
            if (!pass) {
                for (int r = 0; r < nc; r++) Ac.ptr[r + 1] += Ac.ptr[r];
                Ac.col.resize((size_t)Ac.ptr[nc]);
                Ac.val.resize((size_t)Ac.ptr[nc]);
            }
        }
        return Ac;
    }

    Csr galerkin_smooth(const BlockP &P) const { return k_null == 6 ? galerkin_smooth_blocks<6>(P) : galerkin_smooth_blocks<0>(P); }

    void cycle_vectors(const OwnCycle &o) const
    {
        const size_t nu = (size_t)nc + (size_t)k_null; // BlockP::node reads k values from an aggregate's first row
        o.rf.resize((size_t)n); o.xf.resize((size_t)n + 1); o.x2f.resize((size_t)n + 1); o.pf.resize((size_t)n);
        o.xf[(size_t)n] = 0.0f; o.x2f[(size_t)n] = 0.0f;
        o.f1.resize((size_t)nc); o.u1.resize(nu);
        std::fill(o.u1.begin() + nc, o.u1.end(), 0.0f);
    }

    static void rows_of_blocks(OwnCycle &o)
    {
        const BlockP &P = o.bp;
        const std::ptrdiff_t nn = (std::ptrdiff_t)P.ptr.size() - 1;
        std::ptrdiff_t rows = 0;
        for (int32_t m : P.nk) rows += m;
        o.pptr.assign(3 * (size_t)nn + 1, 0);
        o.rptr.assign((size_t)rows + 1, 0);
        for (std::ptrdiff_t I = 0; I < nn; I++) {
            std::ptrdiff_t c = 0;
            for (std::ptrdiff_t e = P.ptr[I]; e < P.ptr[I + 1]; e++) c += P.nk[P.agg[e]];
            for (int r = 0; r < 3; r++) o.pptr[3 * I + r + 1] = o.pptr[3 * I + r] + c;
        }
        o.pcol.resize((size_t)o.pptr.back()); o.pval.resize((size_t)o.pptr.back());
        o.rcol.resize((size_t)o.pptr.back()); o.rval.resize((size_t)o.pptr.back());
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t I = 0; I < nn; I++)
            for (int r = 0; r < 3; r++) {
                std::ptrdiff_t w = o.pptr[3 * I + r];
                for (std::ptrdiff_t e = P.ptr[I]; e < P.ptr[I + 1]; e++)
                    for (int t = 0; t < P.nk[P.agg[e]]; t++, w++) {
                        o.pcol[w] = P.base[P.agg[e]] + t;
                        o.pval[w] = P.val[(size_t)e * 3 * P.k + r * P.k + t];
                    }
            }
        for (std::ptrdiff_t a = 0, w = 0; a < P.aggs(); a++)
            for (int t = 0; t < P.nk[a]; t++) o.rptr[(size_t)P.base[a] + t + 1] = w += 3 * (P.tptr[a + 1] - P.tptr[a]);
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t a = 0; a < P.aggs(); a++)
            for (int t = 0; t < P.nk[a]; t++) {
                std::ptrdiff_t w = o.rptr[(size_t)P.base[a] + t];
                for (std::ptrdiff_t q = P.tptr[a]; q < P.tptr[a + 1]; q++)
                    for (int r = 0; r < 3; r++, w++) {
                        o.rcol[w] = 3 * P.tnode[q] + r;
                        o.rval[w] = P.val[(size_t)P.tblk[q] * 3 * P.k + r * P.k + t];
                    }
            }
    }

    // The two levels below the aggregates of a three-level hierarchy (runs on the helper thread).
    bool build_sub(const Csr &Ac, const std::vector<double> *Bc, bool re, OwnCycle &o)
    {
        omp_set_num_threads(std::min(3, std::max(1, omp_get_num_procs() / 2))); // of this thread only
        if (re) {
            if (!sub) return false;
            auto &A1 = *sub->levels.front().A;
            if ((size_t)A1.nrows != (size_t)Ac.n || (size_t)A1.ptr[A1.nrows] != Ac.val.size()) return false;
            for (size_t j = 0; j < Ac.val.size(); j++) {
                if ((int)A1.col[j] != Ac.col[j]) return false;
                A1.val[j] = Ac.val[j];
            }
            if (!refresh_levels(sub->levels, sub_over, 1.5)) return false;
        } else {
            AmgGeo::params q;
            q.coarse_enough = prm.dense_rows;
            q.npre = q.npost = 1;
            q.direct_coarse = true;
            auto st = std::make_shared<GeoState>();
            st->B = *Bc; st->X = std::move(sub_X); st->nn = (int)nagg; st->k = k_null;
            st->dn.resize((size_t)nc);
            for (int64_t a = 0; a < nagg; a++)
                for (int t = 0; t < g_nk[a]; t++) st->dn[(size_t)g_base[a] + t] = (int32_t)a;
            st->min_nodes = prm.min_nodes;
            st->row1 = true;
            st->level = 1;
            st->l1_target_rows = knob("FS_GEO_L1_ROWS", 750);
            st->l1_smooth = knob("FS_GEO_L1_SMOOTH", 0) != 0;
            st->l1_over = knob("FS_GEO_L1_OVER", st->l1_smooth ? 1.0 : 1.5);
            q.coarsening.st = st;
            relax_params(q, false);
            q.relax.geo_st = st;
            q.relax.dense_max = std::max(q.relax.dense_max, prm.dense_rows);
            q.relax.dense_below = std::max(q.relax.dense_below, prm.dense_rows);
            sub.reset(new AmgGeo(std::tie(Ac.n, Ac.ptr, Ac.col, Ac.val), q));
            sub_over = st->level_over;
        }
        const auto &L = sub->levels;
        if (L.size() != 2) return false;
        const auto &l1 = L.front(), &l2 = L.back();
        if (!l1.A || !l1.relax || !l1.R || !l1.P || l1.relax->dense || !l2.relax || !l2.relax->dense || l2.solve) return false;
        copy_f32(*l1.A, o.a1ptr, o.a1col, o.a1val);
        copy_f32(*l1.R, o.r1ptr, o.r1col, o.r1val);
        copy_f32(*l1.P, o.p1ptr, o.p1col, o.p1val);
        return true;
    }

    // The levels of build_sub in the OpenCL view
    void view_sub(const OwnCycle &o, OclTet4Level &tl) const
    {
        const auto &l1 = *sub->levels.front().relax, &l2 = *sub->levels.back().relax;
        tl.has_l1 = true;
        tl.nc = (int)o.r1ptr.size() - 1;
        tl.deg1 = (int)l1.prm.degree;
        tl.a1ptr = o.a1ptr.data(); tl.a1col = o.a1col.data(); tl.a1val = o.a1val.data();
        tl.r1ptr = o.r1ptr.data(); tl.r1col = o.r1col.data(); tl.r1val = o.r1val.data();
        tl.p1ptr = o.p1ptr.data(); tl.p1col = o.p1col.data(); tl.p1val = o.p1val.data();
        tl.dinv1 = l1.M->data();
        tl.al1 = l1.al.data();
        tl.be1 = l1.be.data();
        tl.dense_inv = l2.has_dinv ? l2.dinv_mat.data() : nullptr;
    }

    // Factorize or refactorize coarsest matrix Ac (runs on single helper thread, zero OpenMP).
    bool factor_coarse(const Csr &Ac, const std::vector<double> *Bc, bool re, OwnCycle &own)
    {
        if (prm.three) {
            try { return build_sub(Ac, Bc, re, own); }
            catch (const std::exception &) { return false; }
        }
        const auto t0 = std::chrono::steady_clock::now();
        const size_t n_ = (size_t)Ac.n;
        bool ok = false;
        if (n_ > prm.dense_max) {
            ok = sn_coarse(Ac, re, prm.sn == 2, prm.sn_thr > 0 ? prm.sn_thr : 1, sn32, sn64, prm.singular, Bc, k_null);
            if (ok && prm.singular && Bc) {
                if (sn32 && !sn32->nk_null) sn32->set_nullspace(*Bc, k_null);
                if (sn64 && !sn64->nk_null) sn64->set_nullspace(*Bc, k_null);
            }
            if (prm.stats)
                std::fprintf(stderr, "coarsest level: %zu rows, sparse Cholesky (%s) %s, %.2f ms\n", n_, sn32 ? "float32" : "float64",
                             ok ? "ok" : "failed", 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        } else if (n_ > 0) {
            if (!re && prm.singular && Bc) orthonormalize_cols(*Bc, n_, k_null, dinv_nq, dinv_nk);
            bool inv_ok = false;
            if (prm.dense_inv) {
                const bool use_f64 = (std::getenv("FS_DENSE_F64") && std::atoi(std::getenv("FS_DENSE_F64")) != 0);
                inv_ok = coarse_inverse(n_, Ac.ptr.data(), Ac.col.data(), Ac.val.data(), dinv_nq, dinv_nk, prm.singular, use_f64, dinv_mat);
                has_dinv = inv_ok;
                ok = inv_ok;
                if (!inv_ok) dinv_mat.clear();
                if (prm.stats || g_aprof.on)
                    std::fprintf(stderr, "coarsest level: %zu rows, dense inverse (%s%s) %s, %.2f ms\n", n_,
                                 use_f64 ? "f64" : "f32", dinv_nk > 0 ? "+nullproj" : "", inv_ok ? "ok" : "failed",
                                 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            if (!ok) {
                Eigen::MatrixXd D = Eigen::MatrixXd::Zero((Eigen::Index)n_, (Eigen::Index)n_);
                double tr = 0;
                for (size_t i = 0; i < n_; i++)
                    for (int j = Ac.ptr[i]; j < Ac.ptr[i + 1]; j++) {
                        D((Eigen::Index)i, (Eigen::Index)Ac.col[j]) = Ac.val[j];
                        if ((size_t)Ac.col[j] == i) tr += Ac.val[j];
                    }
                D = (0.5 * (D + D.transpose())).eval();
                D.diagonal().array() += 1e-10 * tr / (double)n_;
                llt.compute(D);
                ok = llt.info() == Eigen::Success;
            }
        }
        if (ok) { cf.resize(n_); cu.resize(n_); }
        return ok;
    }

    OclTet4Level make_ocl_view(const OwnCycle &own, bool with_dinv) const
    {
        OclTet4Level tl;
        tl.n = n;
        tl.nb = nb;
        tl.n1 = nc;
        tl.nc = nc;
        tl.bptr = bptr.data();
        tl.bcol = bcol.data();
        tl.bval = bval.get();
        tl.dinv = dinv.data();
        tl.degree = (int)prm.degree;
        tl.al = al.data();
        tl.be = be.data();
        tl.rptr = own.rptr.data();
        tl.rcol = own.rcol.data();
        tl.rval = own.rval.data();
        tl.pptr = own.pptr.data();
        tl.pcol = own.pcol.data();
        tl.pval = own.pval.data();
        if (with_dinv && has_dinv) tl.dense_inv = dinv_mat.data();
        if (use_b3) {
            tl.L_tri = L_tri.data();
            tl.Li_tri = Li_tri.data();
            tl.rp_scaled_b3 = !prm.smooth;
        }
        if (with_dinv && sub) view_sub(own, tl);
        return tl;
    }

    // The mean of the tensor M, M_jl = sum_i C_ijil, that the stiffness of a displacement of any direction sees, taken from
    // the matrix itself: for linear tetrahedra the integral of M is -1/2 sum tr(A_IJ) (x_I - x_J)(x_I - x_J)' over all
    // blocks. Returns coordinates stretched halfway (power 0.5, measured best) to those in which M is the identity, of the
    // same volume, so that nodes the material ties closely lie close together. Empty for a material (nearly) without a preferred direction.
    Vec material_coords(const Vec &X) const
    {
        const double power = knob("FS_GEO_METRIC", 0.5);
        if (power == 0.0) return Vec();
        double M[9] = {0}, w[3], V[9], S[9];
        const float *bv = bval.get();
        const int part = 4096; // rows per partial sum: the sum does not depend on the number of threads
        std::vector<std::array<double, 9>> Mp((size_t)(nb + part - 1) / part);
#pragma omp parallel for schedule(static)
        for (int c = 0; c < (int)Mp.size(); c++) {
            double m[9] = {0};
            for (int I = c * part; I < std::min(nb, (c + 1) * part); I++)
                for (std::ptrdiff_t q = bptr[I]; q < bptr[I + 1]; q++) {
                    const int J = bcol[q];
                    if (J <= I) continue;
                    const double t = -((double)bv[9 * q] + (double)bv[9 * q + 4] + (double)bv[9 * q + 8]);
                    double d[3];
                    for (int k = 0; k < 3; k++) d[k] = X[3 * (size_t)I + k] - X[3 * (size_t)J + k];
                    for (int a = 0; a < 3; a++) for (int b = a; b < 3; b++) m[3 * a + b] += t * d[a] * d[b];
                }
            std::copy(m, m + 9, Mp[c].begin());
        }
        for (const auto &m : Mp) for (int k = 0; k < 9; k++) M[k] += m[k];
        M[3] = M[1]; M[6] = M[2]; M[7] = M[5];
        geo_eig_sym(3, M, w, V);
        const double lo = std::min(w[0], std::min(w[1], w[2])), hi = std::max(w[0], std::max(w[1], w[2]));
        if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: fastgeo material metric %.4g %.4g %.4g\n", w[0], w[1], w[2]);
        if (!(lo > 0.0) || !(hi > knob("FS_GEO_METRIC_MIN", 2.0) * lo)) return Vec();
        const double det = std::cbrt(w[0] * w[1] * w[2]);
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                S[3 * a + b] = 0.0;
                for (int k = 0; k < 3; k++) S[3 * a + b] += V[3 * a + k] * std::pow(w[k] / det, -0.5 * power) * V[3 * b + k];
            }
        Vec Y(X.size());
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)X.size(); i += 3)
            for (size_t a = 0; a < 3; a++) Y[i + a] = S[3 * a] * X[i] + S[3 * a + 1] * X[i + 1] + S[3 * a + 2] * X[i + 2];
        return Y;
    }

    bool build_after_bsr(const Vec &B, int ncols, const Vec &Xo, OwnCycle &own, std::function<void(const OclTet4Level *)> on_coarse,
                         const std::chrono::steady_clock::time_point &tp0)
    {
        const bool prof = std::getenv("FS_PROF") != nullptr;
        auto lap = [&](const char *what) { if (prof) std::fprintf(stderr, "prof: fastgeo %s at %.1f ms\n", what, 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count()); };
        lap("bsr32+dinv");
        const Vec Xm = material_coords(Xo);
        const Vec &Xn = Xm.empty() ? Xo : Xm;
        // Geometric aggregation on the 3x3 block node graph (bptr/bcol: 9x fewer entries than scalar CSR)
        const int64_t nn = nb;
        const int k = ncols;
        std::vector<int64_t> key, htab;
        std::vector<uint32_t> htag;
        uint32_t hepoch = 0;
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
#pragma omp parallel for schedule(static) reduction(min : lo[:3]) reduction(max : hi[:3])
        for (int64_t i = 0; i < nn; i++)
            for (int d = 0; d < 3; d++) { lo[d] = std::min(lo[d], Xn[3 * (size_t)i + d]); hi[d] = std::max(hi[d], Xn[3 * (size_t)i + d]); }
        double em = std::max(hi[0] - lo[0], std::max(hi[1] - lo[1], hi[2] - lo[2])), vol = 1.0;
        for (int d = 0; d < 3; d++) vol *= std::max(hi[d] - lo[d], 1e-9 * em);
        auto fit_bins = [&]() {
            double h = std::cbrt(vol * prm.target / (double)nn);
            for (int it = 0; it < 3; it++) {
                int64_t occ = geo_keys(Xn, nn, lo, hi, h, key, htab, htag, hepoch);
                h *= std::cbrt(prm.target * (double)occ / (double)nn);
            }
            return h;
        };
        double h = fit_bins();
        // Length over the edge of a cube of the same volume. The low modes of a long part are the ones that aggregates
        // without smoothing represent worst: it gets few, smoothed aggregates.
        elong = em / std::max(h * std::cbrt((double)nn / prm.target), 1e-300);
        const double elong_min = knob("FS_GEO_ELONG", 6.5);
        if (prm.long_rule && !prm.smooth && !prm.singular && elong_min > 0 && elong >= elong_min) {
            prm.smooth = true;
            prm.over = 1.0;
            // The rows of the coarse level grow with the cube root of the mesh: a fixed 450 took 16 iterations with 21,000 rows and
            // 21 with 61,000; 700 there and 1000 here take 14 and 15. Two bodies bonded by stiff springs are the exception:
            // 19 iterations with 450, 48 with 700 asked for
            prm.target = std::max(prm.target, (double)nn * k / (0.85 * knob("FS_GEO_ELONG_ROWS", prm.long_grows ? 700 * std::cbrt((double)nn / 6900) : 450)));
            h = fit_bins();
        }
        // Aggregates that follow the material pay off with the smoothed prolongator only (fibre 7:1, 12 positions of the
        // grid: 49 iterations as before, 44 stretched, 41 smoothed, 39 with both; big mesh 42 and 35).
        if (!Xm.empty() && prm.long_rule && !prm.smooth && !prm.singular) {
            prm.smooth = true;
            prm.over = 1.0;
        }
        geo_keys(Xn, nn, lo, hi, h, key, htab, htag, hepoch);
        if (prm.smooth) {
            compute_cheb(omp_get_max_threads());
            lap("cheb_pre");
        }

        // One group of six rigid modes never spans two bodies: they slide on each other, and a group across the gap would
        // resist that with the whole stiffness of the contact. Their coupling is in the coarse matrix.
        const int *body = prm.body ? prm.body->data() : nullptr;
        // Connected pieces of each bin: union-find on all threads. A root is only ever hung below a lower node, so the root of
        // a piece is its lowest node, whatever the order of the edges
        lap("bins");
        std::unique_ptr<std::atomic<int32_t>[]> par(new std::atomic<int32_t>[(size_t)nn]);
        const auto rlx = std::memory_order_relaxed;
        auto find = [&](int32_t x) {
            for (int32_t p; (p = par[x].load(rlx)) != x;) {
                const int32_t pp = par[p].load(rlx);
                if (pp != p) par[x].compare_exchange_weak(p, pp, rlx);
                x = pp;
            }
            return x;
        };
        std::vector<int32_t> agg((size_t)nn);
        int64_t na = 0;
        std::vector<int64_t> sz, at; // nodes of an aggregate; at: those of the threads before (static schedule), per thread
        bool any_small = false;
        std::vector<int32_t> to;
        auto rank = [&](int32_t a) { return sz[a] * na + a; };
#pragma omp parallel
        {
#pragma omp for schedule(static)
            for (int64_t i = 0; i < nn; i++) par[i].store((int32_t)i, rlx);
#pragma omp for schedule(static)
            for (int I = 0; I < nb; I++) {
                const int64_t kI = key[I];
                for (std::ptrdiff_t q = bptr[I]; q < bptr[I + 1]; q++) {
                    const int J = bcol[q];
                    if (I >= J || kI != key[J] || (body && body[I] != body[J])) continue;
                    for (int32_t a = find(I), b = find(J); a != b; a = find(a), b = find(b)) {
                        if (a > b) std::swap(a, b);
                        int32_t was = b;
                        if (par[b].compare_exchange_strong(was, a, rlx)) break;
                    }
                }
            }
#pragma omp for schedule(static)
            for (int64_t i = 0; i < nn; i++) agg[i] = find((int32_t)i);
        }
        for (int64_t i = 0; i < nn; i++) if (agg[i] == i) par[i].store((int32_t)na++, rlx); // the number of the piece, kept at its root
        auto count_nodes = [&]() { // sz and at from agg
            const int nt = omp_get_max_threads();
            at.assign((size_t)(nt + 1) * na, 0);
#pragma omp parallel num_threads(nt)
            {
                int64_t *c = &at[(size_t)(omp_get_thread_num() + 1) * na];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < nn; i++) c[agg[i]]++;
#pragma omp for schedule(static)
                for (int64_t a = 0; a < na; a++)
                    for (int t = 1; t <= nt; t++) at[(size_t)t * na + a] += at[(size_t)(t - 1) * na + a];
            }
            sz.assign(at.end() - na, at.end());
        };
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < nn; i++) agg[i] = par[agg[i]].load(rlx);
        count_nodes();
        for (int64_t a = 0; a < na; a++) any_small |= sz[a] < prm.min_nodes;
        if (any_small) { // a small one joins its largest neighbour
            to.resize((size_t)na);
            for (int64_t a = 0; a < na; a++) to[a] = (int32_t)a;
#pragma omp parallel
            {
                std::vector<int32_t> mine((size_t)na);
                for (int64_t a = 0; a < na; a++) mine[a] = (int32_t)a;
                auto offer = [&](std::vector<int32_t> &t, int32_t a, int32_t b) { if (sz[a] < prm.min_nodes && rank(b) > rank(a) && (t[a] == a || rank(b) > rank(t[a]))) t[a] = b; };
#pragma omp for schedule(static)
                for (int I = 0; I < nb; I++) {
                    const int32_t a = agg[I];
                    const bool sa = sz[a] < prm.min_nodes;
                    for (std::ptrdiff_t q = bptr[I]; q < bptr[I + 1]; q++) {
                        if (body && body[I] != body[bcol[q]]) continue;
                        const int32_t b = agg[bcol[q]];
                        if (a != b && (sa || sz[b] < prm.min_nodes)) { offer(mine, a, b); offer(mine, b, a); }
                    }
                }
#pragma omp critical(geo_offers)
                for (int64_t a = 0; a < na; a++) if (mine[a] != a) offer(to, (int32_t)a, mine[a]);
            }
            std::vector<int32_t> id((size_t)na, -1);
            int64_t m = 0;
            for (int64_t a = 0; a < na; a++) { int32_t r = (int32_t)a; while (to[r] != r) r = to[r]; to[a] = r; }
            for (int64_t a = 0; a < na; a++) if (to[a] == a) id[a] = (int32_t)m++;
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < nn; i++) agg[i] = id[to[agg[i]]];
            na = m;
            count_nodes();
        }
        if (na >= nn || na <= 0) return false;
        lap("aggregates");

        // Group nodes by aggregate (nb entries, 3x smaller than DOF list) and fit rigid-mode Gram matrices in parallel
        g_narp.assign((size_t)na + 1, 0);
        for (int64_t a = 0; a < na; a++) g_narp[a + 1] = g_narp[a] + sz[a];
        g_narl.resize((size_t)nn);
#pragma omp parallel num_threads((int)(at.size() / na) - 1)
        {
            int64_t *cur = &at[(size_t)omp_get_thread_num() * na];
#pragma omp for schedule(static)
            for (int64_t i = 0; i < nn; i++) g_narl[g_narp[agg[i]] + cur[agg[i]]++] = (int32_t)i;
        }
        std::vector<double> G((size_t)na * k * k, 0.0), W((size_t)na * k), V((size_t)na * k * k);
        std::vector<int32_t> cid((size_t)na * k, -1);
        g_nk.assign((size_t)na, 0);
#pragma omp parallel for schedule(static)
        for (int64_t a = 0; a < na; a++) {
            double *g = &G[(size_t)a * k * k];
            for (int64_t t = g_narp[a]; t < g_narp[a + 1]; t++) {
                const int64_t I = g_narl[t];
                for (int r = 0; r < 3; r++) {
                    const double *b = &B[(size_t)(3 * I + r) * k];
                    for (int p = 0; p < k; p++) for (int q = 0; q < k; q++) g[p * k + q] += b[p] * b[q];
                }
            }
            double *w = &W[(size_t)a * k];
            geo_eig_sym(k, g, w, &V[(size_t)a * k * k]);
            double wm = 0;
            for (int j = 0; j < k; j++) wm = std::max(wm, w[j]);
            for (int j = 0; j < k; j++) if (w[j] > 1e-9 * wm) { cid[(size_t)a * k + j] = 0; g_nk[a]++; }
        }
        int64_t ncoarse = 0;
        g_base.assign((size_t)na, 0);
        for (int64_t a = 0; a < na; a++) {
            bool first = true;
            for (int j = 0; j < k; j++)
                if (cid[(size_t)a * k + j] == 0) {
                    if (first) { g_base[a] = (int32_t)ncoarse; first = false; }
                    cid[(size_t)a * k + j] = (int32_t)ncoarse++;
                }
        }
        if (body && !prm.three && (unsigned)ncoarse > prm.coarse_enough) { // more small bodies than the coarse level has room for
            prm.body = nullptr;
            return build_after_bsr(B, ncols, Xo, own, std::move(on_coarse), tp0);
        }
        too_many = ncoarse > 0 && ncoarse < n && !prm.three && (unsigned)ncoarse > prm.coarse_enough;
        if (ncoarse <= 0 || ncoarse >= n || too_many) return false;
        nagg = na;
        nc = (int)ncoarse;
        g_agg = std::move(agg);
        if (prm.three) { // the aggregates are the nodes of the next level
            sub_X.assign(3 * (size_t)na, 0.0);
#pragma omp parallel for schedule(static)
            for (int64_t a = 0; a < na; a++)
                for (int d = 0; d < 3; d++) {
                    double x = 0;
                    for (int64_t t = g_narp[a]; t < g_narp[a + 1]; t++) x += Xn[3 * (size_t)g_narl[t] + d];
                    sub_X[3 * (size_t)a + d] = x / (double)(g_narp[a + 1] - g_narp[a]);
                }
        }

        // Build the tentative P values and the coarse nullspace Bc in parallel
        if (prm.smooth) pval_d.resize((size_t)n * k);
        else plain_pattern(own.bp);
        std::vector<double> Bc((size_t)nc * k);
#pragma omp parallel for schedule(static)
        for (int I = 0; I < nb; I++) {
            const int64_t a = g_agg[I];
            const double *v = &V[(size_t)a * k * k], *w = &W[(size_t)a * k];
            double invw[8];
            for (int j = 0; j < k; j++) invw[j] = cid[(size_t)a * k + j] >= 0 ? (1.0 / std::sqrt(w[j])) : 0.0;
            for (int r = 0; r < 3; r++) {
                const int64_t i = 3 * (int64_t)I + r;
                const double *b = &B[(size_t)i * k];
                size_t o = (size_t)i * k;
                for (int j = 0; j < k; j++) {
                    if (cid[(size_t)a * k + j] < 0) continue;
                    double s = 0;
                    for (int p = 0; p < k; p++) s += b[p] * v[p * k + j];
                    if (prm.smooth) pval_d[o++] = s * invw[j];
                    else own.bp.val[o++] = (float)(s * invw[j]);
                }
                if (!prm.smooth) while (o < ((size_t)i + 1) * k) own.bp.val[o++] = 0.0f;
            }
        }
#pragma omp parallel for schedule(static)
        for (int64_t a = 0; a < na; a++)
            for (int j = 0; j < k; j++) {
                const int32_t c = cid[(size_t)a * k + j];
                if (c < 0) continue;
                const double s = std::sqrt(W[(size_t)a * k + j]);
                for (int p = 0; p < k; p++) Bc[(size_t)c * k + p] = s * V[(size_t)a * k * k + p * k + j];
            }
        lap("tentative");

        Csr Ac;
        if (prm.smooth) {
            const double om = (4.0 / 3.0) / std::max(rho_raw, 1e-12);
            build_smooth_p(om, own.bp);
            lap("smooth_p");
            Ac = galerkin_smooth(own.bp);
            ac_nnz = Ac.val.size();
            lap("galerkin_smooth");
        } else {
            Ac = galerkin_block(own.bp);
            ac_nnz = Ac.val.size();
            lap("galerkin_block");
        }

        // Fork single-threaded coarsest factorization while main thread builds l0 smoother, OwnCycle R/P, and CPU fine Lanczos / GPU upload!
        bool coarse_ok = false;
        const bool par_coarse = (omp_get_max_threads() >= 2) && (knob("FS_FAST_GEO_OVERLAP", 1) != 0);
        const int work_thr = par_coarse ? std::min(std::max(1, omp_get_max_threads() - 2), 8) : std::min(omp_get_max_threads(), 8);
        fs::Helper coarse_th;
        if (par_coarse) {
            coarse_th = fs::Helper([&]() { coarse_ok = factor_coarse(Ac, &Bc, false, own); });
        } else {
            coarse_ok = factor_coarse(Ac, &Bc, false, own);
        }

        compute_b3_chol(work_thr);
        if (!device_cycle()) build_bval_h(work_thr, false);
        if (use_b3 && use_fp16) compute_cheb_b3(work_thr);
        else if (use_b3) compute_cheb_b3_f32(work_thr);
        else if (!prm.smooth) compute_cheb(work_thr);
        build_own(own, false);
        lap("l0_smoother+own_rp");
        if (pmg_single_use() && !device_cycle() && !prm.device_rows) release_build(); // the coarse factor's thread reads Ac and Bc only
        if (on_coarse) {
            OclTet4Level tl;
            if (!released && !own.rptr.empty()) tl = make_ocl_view(own, false);
            if (prm.three) { // the upload of the first level runs while the helper thread builds the others
                tl.has_l1 = true;
                tl.finish = [&](OclTet4Level &t) {
                    if (coarse_th.joinable()) coarse_th.join();
                    lap("lower levels");
                    if (coarse_ok) view_sub(own, t);
                    return coarse_ok;
                };
            }
            on_coarse(&tl);
            lap("on_coarse");
        }
        if (coarse_th.joinable()) coarse_th.join();
        prm.body = nullptr;
        lap("joined_coarse");
        return coarse_ok;
    }

    bool build(const Csr &A, const Vec &B, int ncols, const Vec &Xn, const Params &p_, OwnCycle &own, std::function<void(const OclTet4Level *)> on_coarse)
    {
        prm = p_;
        k_null = ncols;
        const auto tp0 = std::chrono::steady_clock::now();
        if (!extract_bsr3(A, false)) return false;
        return build_after_bsr(B, ncols, Xn, own, std::move(on_coarse), tp0);
    }

    bool build_bsr(Bsr3 &&A, const Vec &B, int ncols, const Vec &Xn, const Params &p_, OwnCycle &own, std::function<void(const OclTet4Level *)> on_coarse)
    {
        prm = p_;
        k_null = ncols;
        const auto tp0 = std::chrono::steady_clock::now();
        if (!adopt_bsr3(std::move(A), false)) return false;
        return build_after_bsr(B, ncols, Xn, own, std::move(on_coarse), tp0);
    }

    bool too_many = false; // build: refused, more coarse rows than coarse_enough
    // The matrix of a refused build
    Bsr3 give_back()
    {
        Bsr3 A;
        A.n = n; A.nb = nb;
        A.bptr = std::move(bptr); A.bcol = std::move(bcol); A.bval = std::move(bval); A.dinv = std::move(dinv);
        return A;
    }

    // Values of the tentative prolongator for other near-nullspace vectors B (the rigid modes of a deformed shape) on the
    // aggregates of the build. false: an aggregate's rank has changed, the hierarchy has to be built anew.
    bool retentative(const Vec &B, BlockP &P)
    {
        const int k = k_null;
        if (prm.singular || B.size() != (size_t)n * (size_t)k || g_agg.size() != (size_t)nb) return false;
        if (prm.smooth) pval_d.resize((size_t)n * k); // every value that is read is written below; the plain P's zeros stay
        int bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad)
        for (int64_t a = 0; a < nagg; a++) {
            double g[64] = {}, w[8], v[64];
            for (int64_t t = g_narp[a]; t < g_narp[a + 1]; t++) {
                const double *b = &B[3 * (size_t)g_narl[t] * k];
                for (int r = 0; r < 3; r++, b += k)
                    for (int p = 0; p < k; p++) for (int q = 0; q < k; q++) g[p * k + q] += b[p] * b[q];
            }
            geo_eig_sym(k, g, w, v);
            double wm = 0;
            for (int j = 0; j < k; j++) wm = std::max(wm, w[j]);
            int id[8], m = 0;
            for (int j = 0; j < k; j++) if (w[j] > 1e-9 * wm) id[m++] = j;
            if (m != g_nk[a]) { bad++; continue; }
            for (int64_t t = g_narp[a]; t < g_narp[a + 1]; t++)
                for (int r = 0; r < 3; r++) {
                    const size_t i = 3 * (size_t)g_narl[t] + r;
                    const double *b = &B[i * k];
                    for (int q = 0; q < m; q++) {
                        double s = 0;
                        for (int p = 0; p < k; p++) s += b[p] * v[p * k + id[q]];
                        s /= std::sqrt(w[id[q]]);
                        if (prm.smooth) pval_d[i * k + q] = s;
                        else P.val[i * k + q] = (float)s;
                    }
                }
        }
        return bad == 0;
    }

    bool refresh_after_bsr(OwnCycle &own, std::function<void(const OclTet4Level *)> on_coarse, const Vec *Bnew = nullptr)
    {
        if (Bnew) {
            if (!retentative(*Bnew, own.bp)) return false;
            if (prm.smooth) {
                compute_cheb(omp_get_max_threads());
                build_smooth_p((4.0 / 3.0) / std::max(rho_raw, 1e-12), own.bp);
            }
        }
        Csr Ac = prm.smooth ? galerkin_smooth(own.bp) : galerkin_block(own.bp);
        bool coarse_ok = false;
        const bool par_coarse = (omp_get_max_threads() >= 2) && (knob("FS_FAST_GEO_OVERLAP", 1) != 0);
        const int work_thr = par_coarse ? std::min(std::max(1, omp_get_max_threads() - 2), 8) : std::min(omp_get_max_threads(), 8);
        fs::Helper coarse_th;
        if (par_coarse) coarse_th = fs::Helper([&]() { coarse_ok = factor_coarse(Ac, nullptr, true, own); });
        else coarse_ok = factor_coarse(Ac, nullptr, true, own);

        compute_b3_chol(work_thr);
        if (!device_cycle()) build_bval_h(work_thr, true);
        if (use_b3 && use_fp16) compute_cheb_b3(work_thr);
        else if (use_b3) compute_cheb_b3_f32(work_thr);
        else compute_cheb(work_thr);
        build_own(own, true);
        if (on_coarse) {
            if (prm.three && coarse_th.joinable()) coarse_th.join();
            if (prm.three && !coarse_ok) return false;
            OclTet4Level tl = make_ocl_view(own, prm.three);
            on_coarse(&tl);
        }
        if (coarse_th.joinable()) coarse_th.join();
        return coarse_ok;
    }

    bool refresh(const Csr &A, OwnCycle &own, std::function<void(const OclTet4Level *)> on_coarse)
    {
        if (released || !extract_bsr3(A, true)) return false;
        return refresh_after_bsr(own, std::move(on_coarse));
    }

    bool refresh_bsr(Bsr3 &&A, OwnCycle &own, std::function<void(const OclTet4Level *)> on_coarse, const Vec *Bnew = nullptr)
    {
        if (released || !adopt_bsr3(std::move(A), true)) return false;
        return refresh_after_bsr(own, std::move(on_coarse), Bnew);
    }

    void solve_coarsest(const float *rhs, float *sol) const
    {
        if (sub) { // the device runs the two finer levels
            const auto &l = sub->levels.back();
            const size_t m = l.f->size();
            if (l.relax->has_dinv) { dense_mv_f32((int)m, l.relax->dinv_mat.data(), rhs, sol); return; }
            for (size_t i = 0; i < m; i++) (*l.f)[i] = (double)rhs[i];
            l.relax->direct(*l.f, *l.u);
            for (size_t i = 0; i < m; i++) sol[i] = (float)(*l.u)[i];
            return;
        }
        const bool pon = g_aprof.on;
        if (has_dinv) {
            const double tp0 = pon ? AProf::now() : 0;
            dense_mv_f32(nc, dinv_mat.data(), rhs, sol);
            if (pon) { g_aprof.dir += AProf::now() - tp0; g_aprof.nd++; }
            return;
        }
        const double tp0 = pon ? AProf::now() : 0;
        for (int i = 0; i < nc; i++) cf[i] = (double)rhs[i];
        if (sn32) sn_apply(*sn32, cf, cu);
        else if (sn64) sn_apply(*sn64, cf, cu);
        else {
            Eigen::Map<const Eigen::VectorXd> bv(cf.data(), nc);
            Eigen::Map<Eigen::VectorXd> xv(cu.data(), nc);
            xv = llt.solve(bv);
        }
        for (int i = 0; i < nc; i++) sol[i] = (float)cu[i];
        if (pon) { g_aprof.dir += AProf::now() - tp0; g_aprof.nd++; }
    }

    // Multi-RHS coarsest solve on column-major float32 (nc x nv) with the dense inverse or the sparse factor
    void solve_coarsest_block(int nv, const float *rhs_cm, float *sol_cm) const
    {
        if (nv <= 0) return;
        if (nv == 1) { solve_coarsest(rhs_cm, sol_cm); return; }
        const bool pon = g_aprof.on;
        const double tp0 = pon ? AProf::now() : 0;
        if (has_dinv) {
            dense_mm_f32(nc, nv, dinv_mat.data(), rhs_cm, sol_cm);
        } else if (sn32) {
            sn32->solve_block_f32(nv, rhs_cm, sol_cm);
        } else if (sn64) {
            sn64->solve_block_f32(nv, rhs_cm, sol_cm);
        } else {
            Eigen::MatrixXd Bm(nc, nv);
            for (int v = 0; v < nv; v++)
                for (int i = 0; i < nc; i++) Bm(i, v) = (double)rhs_cm[(size_t)v * (size_t)nc + (size_t)i];
            Eigen::MatrixXd Xm = llt.solve(Bm);
            for (int v = 0; v < nv; v++)
                for (int i = 0; i < nc; i++) sol_cm[(size_t)v * (size_t)nc + (size_t)i] = (float)Xm(i, v);
        }
        if (pon) { g_aprof.dir += AProf::now() - tp0; g_aprof.nd += nv; }
    }

#ifdef __F16C__
    // Register-tiled AVX2+F16C+FMA BSR3x3 block-row matvec across VB <= 8 vectors simultaneously:
    // decodes FP16 blocks + column indices ONCE and reuses across all VB vectors in YMM registers.
    template <int VB>
    static inline void bsr16_row_block_t(std::ptrdiff_t q0, std::ptrdiff_t q1,
                                         const uint16_t *bh, const uint16_t *bc16, const int *bc32,
                                         const float *xin_base, std::ptrdiff_t x_stride,
                                         float *y0, float *y1, float *y2)
    {
        const float *const x0 = xin_base;
        const float *const x1 = (VB > 1) ? xin_base + 1 * x_stride : nullptr;
        const float *const x2 = (VB > 2) ? xin_base + 2 * x_stride : nullptr;
        const float *const x3 = (VB > 3) ? xin_base + 3 * x_stride : nullptr;
        const float *const x4 = (VB > 4) ? xin_base + 4 * x_stride : nullptr;
        const float *const x5 = (VB > 5) ? xin_base + 5 * x_stride : nullptr;
        const float *const x6 = (VB > 6) ? xin_base + 6 * x_stride : nullptr;
        const float *const x7 = (VB > 7) ? xin_base + 7 * x_stride : nullptr;

        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();

        std::ptrdiff_t q = q0;
        for (; q + 1 < q1; q += 2) {
            const std::ptrdiff_t c0 = 3 * (std::ptrdiff_t)(bc16 ? (int)bc16[q]     : bc32[q]);
            const std::ptrdiff_t c1 = 3 * (std::ptrdiff_t)(bc16 ? (int)bc16[q + 1] : bc32[q + 1]);
            const uint16_t *h0 = bh + 9 * (size_t)q, *h1 = h0 + 9;
            const __m256 m0 = _mm256_cvtph_ps(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h0 + 0)), _mm_loadl_epi64((const __m128i *)(h1 + 0))));
            const __m256 m1 = _mm256_cvtph_ps(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h0 + 3)), _mm_loadl_epi64((const __m128i *)(h1 + 3))));
            const __m256 m2 = _mm256_cvtph_ps(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(h0 + 6)), _mm_loadl_epi64((const __m128i *)(h1 + 6))));
            {
                const __m256 xv = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x0 + c0)), _mm_loadu_ps(x0 + c1), 1);
                a0 = fm256(m0, _mm256_shuffle_ps(xv, xv, 0x00), a0);
                a0 = fm256(m1, _mm256_shuffle_ps(xv, xv, 0x55), a0);
                a0 = fm256(m2, _mm256_shuffle_ps(xv, xv, 0xAA), a0);
            }
            if constexpr (VB > 1) {
                const __m256 xv = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x1 + c0)), _mm_loadu_ps(x1 + c1), 1);
                a1 = fm256(m0, _mm256_shuffle_ps(xv, xv, 0x00), a1);
                a1 = fm256(m1, _mm256_shuffle_ps(xv, xv, 0x55), a1);
                a1 = fm256(m2, _mm256_shuffle_ps(xv, xv, 0xAA), a1);
            }
            if constexpr (VB > 2) {
                const __m256 xv = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x2 + c0)), _mm_loadu_ps(x2 + c1), 1);
                a2 = fm256(m0, _mm256_shuffle_ps(xv, xv, 0x00), a2);
                a2 = fm256(m1, _mm256_shuffle_ps(xv, xv, 0x55), a2);
                a2 = fm256(m2, _mm256_shuffle_ps(xv, xv, 0xAA), a2);
            }
            if constexpr (VB > 3) {
                const __m256 xv = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x3 + c0)), _mm_loadu_ps(x3 + c1), 1);
                a3 = fm256(m0, _mm256_shuffle_ps(xv, xv, 0x00), a3);
                a3 = fm256(m1, _mm256_shuffle_ps(xv, xv, 0x55), a3);
                a3 = fm256(m2, _mm256_shuffle_ps(xv, xv, 0xAA), a3);
            }
            if constexpr (VB > 4) {
                const __m256 xv = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x4 + c0)), _mm_loadu_ps(x4 + c1), 1);
                a4 = fm256(m0, _mm256_shuffle_ps(xv, xv, 0x00), a4);
                a4 = fm256(m1, _mm256_shuffle_ps(xv, xv, 0x55), a4);
                a4 = fm256(m2, _mm256_shuffle_ps(xv, xv, 0xAA), a4);
            }
            if constexpr (VB > 5) {
                const __m256 xv = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x5 + c0)), _mm_loadu_ps(x5 + c1), 1);
                a5 = fm256(m0, _mm256_shuffle_ps(xv, xv, 0x00), a5);
                a5 = fm256(m1, _mm256_shuffle_ps(xv, xv, 0x55), a5);
                a5 = fm256(m2, _mm256_shuffle_ps(xv, xv, 0xAA), a5);
            }
            if constexpr (VB > 6) {
                const __m256 xv = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x6 + c0)), _mm_loadu_ps(x6 + c1), 1);
                a6 = fm256(m0, _mm256_shuffle_ps(xv, xv, 0x00), a6);
                a6 = fm256(m1, _mm256_shuffle_ps(xv, xv, 0x55), a6);
                a6 = fm256(m2, _mm256_shuffle_ps(xv, xv, 0xAA), a6);
            }
            if constexpr (VB > 7) {
                const __m256 xv = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x7 + c0)), _mm_loadu_ps(x7 + c1), 1);
                a7 = fm256(m0, _mm256_shuffle_ps(xv, xv, 0x00), a7);
                a7 = fm256(m1, _mm256_shuffle_ps(xv, xv, 0x55), a7);
                a7 = fm256(m2, _mm256_shuffle_ps(xv, xv, 0xAA), a7);
            }
        }
        __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
        __m128 s1 = _mm_setzero_ps(), s2 = _mm_setzero_ps(), s3 = _mm_setzero_ps();
        __m128 s4 = _mm_setzero_ps(), s5 = _mm_setzero_ps(), s6 = _mm_setzero_ps(), s7 = _mm_setzero_ps();
        if constexpr (VB > 1) s1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
        if constexpr (VB > 2) s2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
        if constexpr (VB > 3) s3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
        if constexpr (VB > 4) s4 = _mm_add_ps(_mm256_castps256_ps128(a4), _mm256_extractf128_ps(a4, 1));
        if constexpr (VB > 5) s5 = _mm_add_ps(_mm256_castps256_ps128(a5), _mm256_extractf128_ps(a5, 1));
        if constexpr (VB > 6) s6 = _mm_add_ps(_mm256_castps256_ps128(a6), _mm256_extractf128_ps(a6, 1));
        if constexpr (VB > 7) s7 = _mm_add_ps(_mm256_castps256_ps128(a7), _mm256_extractf128_ps(a7, 1));

        if (q < q1) {
            const std::ptrdiff_t c = 3 * (std::ptrdiff_t)(bc16 ? (int)bc16[q] : bc32[q]);
            const uint16_t *h = bh + 9 * (size_t)q;
            const __m128 m0 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(h + 0)));
            const __m128 m1 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(h + 3)));
            const __m128 m2 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(h + 6)));
            { const __m128 xv = _mm_loadu_ps(x0 + c); s0 = fm128(m0, _mm_shuffle_ps(xv, xv, 0x00), s0); s0 = fm128(m1, _mm_shuffle_ps(xv, xv, 0x55), s0); s0 = fm128(m2, _mm_shuffle_ps(xv, xv, 0xAA), s0); }
            if constexpr (VB > 1) { const __m128 xv = _mm_loadu_ps(x1 + c); s1 = fm128(m0, _mm_shuffle_ps(xv, xv, 0x00), s1); s1 = fm128(m1, _mm_shuffle_ps(xv, xv, 0x55), s1); s1 = fm128(m2, _mm_shuffle_ps(xv, xv, 0xAA), s1); }
            if constexpr (VB > 2) { const __m128 xv = _mm_loadu_ps(x2 + c); s2 = fm128(m0, _mm_shuffle_ps(xv, xv, 0x00), s2); s2 = fm128(m1, _mm_shuffle_ps(xv, xv, 0x55), s2); s2 = fm128(m2, _mm_shuffle_ps(xv, xv, 0xAA), s2); }
            if constexpr (VB > 3) { const __m128 xv = _mm_loadu_ps(x3 + c); s3 = fm128(m0, _mm_shuffle_ps(xv, xv, 0x00), s3); s3 = fm128(m1, _mm_shuffle_ps(xv, xv, 0x55), s3); s3 = fm128(m2, _mm_shuffle_ps(xv, xv, 0xAA), s3); }
            if constexpr (VB > 4) { const __m128 xv = _mm_loadu_ps(x4 + c); s4 = fm128(m0, _mm_shuffle_ps(xv, xv, 0x00), s4); s4 = fm128(m1, _mm_shuffle_ps(xv, xv, 0x55), s4); s4 = fm128(m2, _mm_shuffle_ps(xv, xv, 0xAA), s4); }
            if constexpr (VB > 5) { const __m128 xv = _mm_loadu_ps(x5 + c); s5 = fm128(m0, _mm_shuffle_ps(xv, xv, 0x00), s5); s5 = fm128(m1, _mm_shuffle_ps(xv, xv, 0x55), s5); s5 = fm128(m2, _mm_shuffle_ps(xv, xv, 0xAA), s5); }
            if constexpr (VB > 6) { const __m128 xv = _mm_loadu_ps(x6 + c); s6 = fm128(m0, _mm_shuffle_ps(xv, xv, 0x00), s6); s6 = fm128(m1, _mm_shuffle_ps(xv, xv, 0x55), s6); s6 = fm128(m2, _mm_shuffle_ps(xv, xv, 0xAA), s6); }
            if constexpr (VB > 7) { const __m128 xv = _mm_loadu_ps(x7 + c); s7 = fm128(m0, _mm_shuffle_ps(xv, xv, 0x00), s7); s7 = fm128(m1, _mm_shuffle_ps(xv, xv, 0x55), s7); s7 = fm128(m2, _mm_shuffle_ps(xv, xv, 0xAA), s7); }
        }
        alignas(16) float sv[4];
        _mm_store_ps(sv, s0); y0[0] = sv[0]; y1[0] = sv[1]; y2[0] = sv[2];
        if constexpr (VB > 1) { _mm_store_ps(sv, s1); y0[1] = sv[0]; y1[1] = sv[1]; y2[1] = sv[2]; }
        if constexpr (VB > 2) { _mm_store_ps(sv, s2); y0[2] = sv[0]; y1[2] = sv[1]; y2[2] = sv[2]; }
        if constexpr (VB > 3) { _mm_store_ps(sv, s3); y0[3] = sv[0]; y1[3] = sv[1]; y2[3] = sv[2]; }
        if constexpr (VB > 4) { _mm_store_ps(sv, s4); y0[4] = sv[0]; y1[4] = sv[1]; y2[4] = sv[2]; }
        if constexpr (VB > 5) { _mm_store_ps(sv, s5); y0[5] = sv[0]; y1[5] = sv[1]; y2[5] = sv[2]; }
        if constexpr (VB > 6) { _mm_store_ps(sv, s6); y0[6] = sv[0]; y1[6] = sv[1]; y2[6] = sv[2]; }
        if constexpr (VB > 7) { _mm_store_ps(sv, s7); y0[7] = sv[0]; y1[7] = sv[1]; y2[7] = sv[2]; }
    }

    static inline void bsr16_row_block_dispatch(int vb, std::ptrdiff_t q0, std::ptrdiff_t q1,
                                                const uint16_t *bh, const uint16_t *bc16, const int *bc32,
                                                const float *xin_base, std::ptrdiff_t x_stride,
                                                float *y0, float *y1, float *y2)
    {
        switch (vb) {
        case 8: bsr16_row_block_t<8>(q0, q1, bh, bc16, bc32, xin_base, x_stride, y0, y1, y2); break;
        case 7: bsr16_row_block_t<7>(q0, q1, bh, bc16, bc32, xin_base, x_stride, y0, y1, y2); break;
        case 6: bsr16_row_block_t<6>(q0, q1, bh, bc16, bc32, xin_base, x_stride, y0, y1, y2); break;
        case 5: bsr16_row_block_t<5>(q0, q1, bh, bc16, bc32, xin_base, x_stride, y0, y1, y2); break;
        case 4: bsr16_row_block_t<4>(q0, q1, bh, bc16, bc32, xin_base, x_stride, y0, y1, y2); break;
        case 3: bsr16_row_block_t<3>(q0, q1, bh, bc16, bc32, xin_base, x_stride, y0, y1, y2); break;
        case 2: bsr16_row_block_t<2>(q0, q1, bh, bc16, bc32, xin_base, x_stride, y0, y1, y2); break;
        default: bsr16_row_block_t<1>(q0, q1, bh, bc16, bc32, xin_base, x_stride, y0, y1, y2); break;
        }
    }
#endif

    void apply_block(const OwnCycle &o, int nv, const Vec *R, Vec *Z) const
    {
        if (nv <= 0) return;
        if (nv == 1) { apply(o, R[0], Z[0]); return; }
        // The batched kernels below read the full-row BSR (bptr/bcol, diagonal block included, scalar s32 scaling).
        // The use_b3 layout (block-Cholesky scaled, off-diagonal rows only in bptr_h/bcol_h/bcol16, diagonal = I_3)
        // is not ported to them, so apply the cycle one vector at a time.
        if (use_b3) { for (int v = 0; v < nv; v++) apply(o, R[v], Z[v]); return; }
#ifdef __F16C__
        if (use_fp16 && bval_h) {
            const std::ptrdiff_t nf = n, nf_pad = nf + 1, nb_ = nb, n1 = nc;
            const std::ptrdiff_t *bp = bptr.data();
            const unsigned deg0 = prm.degree;
            const bool spin = fsspin::threads() > 1;
            const bool pon = g_aprof.on;
            const size_t tot_f = (size_t)nv * (size_t)nf_pad;
            const size_t tot_c = (size_t)nv * (size_t)n1 + (size_t)k_null; // BlockP::node reads k values from an aggregate's first row
            if (o.xf_b.size() < tot_f) {
                o.rf_b.resize(tot_f);
                o.xf_b.resize(tot_f);
                o.x2f_b.resize(tot_f);
                o.pf_b.resize(tot_f);
            }
            if (o.f1_b.size() < tot_c) {
                o.f1_b.resize(tot_c);
                o.u1_b.resize(tot_c);
                std::fill(o.u1_b.begin(), o.u1_b.end(), 0.0f);
            }
            float *rf = o.rf_b.data(), *pf = o.pf_b.data(), *cur = o.xf_b.data(), *nxt = o.x2f_b.data();
            for (int v = 0; v < nv; v++) {
                cur[(size_t)v * (size_t)nf_pad + (size_t)nf] = 0.0f;
                nxt[(size_t)v * (size_t)nf_pad + (size_t)nf] = 0.0f;
            }
            const double *rp_s[64];
            double *zp_s[64];
            std::vector<const double *> rp_v;
            std::vector<double *> zp_v;
            const double **rp = rp_s;
            double **zp = zp_s;
            if (nv > 64) { rp_v.resize((size_t)nv); zp_v.resize((size_t)nv); rp = rp_v.data(); zp = zp_v.data(); }
            for (int v = 0; v < nv; v++) { rp[v] = R[v].data(); zp[v] = Z[v].data(); }

            const float *sp = s32.data();
            auto un = [sp](std::ptrdiff_t i) { return sp[i] > 0.0f ? 1.0f / sp[i] : 1.0f; };
            const uint16_t *bh = bval_h.get();
            const uint16_t *bc16 = use_u16_col ? bcol16.data() : nullptr;
            const int *bc32 = bcol.data();

            // 1. rf = s * r, zero-start step 0: cur = pf = a0 * rf
            {
                const double tq0 = pon ? AProf::now() : 0;
                const float a0 = (float)al[0];
                auto b0 = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t i = lo; i < hi; i++) {
                        const float si = sp[i];
                        for (int v = 0; v < nv; v++) {
                            const size_t off = (size_t)v * (size_t)nf_pad + (size_t)i;
                            const float ri = si * (float)rp[v][i], val = a0 * ri;
                            rf[off] = ri; pf[off] = val; cur[off] = val;
                        }
                    }
                };
                if (spin && nf >= 4096) fsspin::prange(nf, b0);
                else {
#pragma omp parallel for schedule(static) if (nf > FS_PAR_MIN)
                    for (std::ptrdiff_t i = 0; i < nf; i++) b0(i, i + 1);
                }
                if (pon) { g_aprof.first += AProf::now() - tq0; g_aprof.ns += nv; }
            }

            auto bsr16_step_blk = [&](float a, float bb, float *xin, float *xout, double *const *zout) {
                const double tq0 = pon ? AProf::now() : 0;
                auto body = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (int v0 = 0; v0 < nv; v0 += 8) {
                        const int vb = std::min(8, nv - v0);
                        const float *xin_b = xin + (size_t)v0 * (size_t)nf_pad;
                        const float *rf_b0 = rf  + (size_t)v0 * (size_t)nf_pad;
                        float *pf_b0       = pf  + (size_t)v0 * (size_t)nf_pad;
                        float *xout_b0     = xout ? (xout + (size_t)v0 * (size_t)nf_pad) : nullptr;
                        for (std::ptrdiff_t I = lo; I < hi; I++) {
                            const std::ptrdiff_t i3 = 3 * I;
                            float ax0[8], ax1[8], ax2[8];
                            bsr16_row_block_dispatch(vb, bp[I], bp[I + 1], bh, bc16, bc32, xin_b, nf_pad, ax0, ax1, ax2);
                            if (zout) {
                                const float s0 = sp[i3], s1 = sp[i3 + 1], s2 = sp[i3 + 2];
                                for (int m = 0; m < vb; m++) {
                                    const size_t o3 = (size_t)m * (size_t)nf_pad + (size_t)i3;
                                    const float p0 = a * (rf_b0[o3]     - ax0[m]) + bb * pf_b0[o3];
                                    const float p1 = a * (rf_b0[o3 + 1] - ax1[m]) + bb * pf_b0[o3 + 1];
                                    const float p2 = a * (rf_b0[o3 + 2] - ax2[m]) + bb * pf_b0[o3 + 2];
                                    double *zm = zout[v0 + m];
                                    zm[i3]     = (double)(s0 * (xin_b[o3]     + p0));
                                    zm[i3 + 1] = (double)(s1 * (xin_b[o3 + 1] + p1));
                                    zm[i3 + 2] = (double)(s2 * (xin_b[o3 + 2] + p2));
                                }
                            } else {
                                for (int m = 0; m < vb; m++) {
                                    const size_t o3 = (size_t)m * (size_t)nf_pad + (size_t)i3;
                                    const float p0 = a * (rf_b0[o3]     - ax0[m]) + bb * pf_b0[o3];
                                    const float p1 = a * (rf_b0[o3 + 1] - ax1[m]) + bb * pf_b0[o3 + 1];
                                    const float p2 = a * (rf_b0[o3 + 2] - ax2[m]) + bb * pf_b0[o3 + 2];
                                    pf_b0[o3] = p0; pf_b0[o3 + 1] = p1; pf_b0[o3 + 2] = p2;
                                    xout_b0[o3]     = xin_b[o3]     + p0;
                                    xout_b0[o3 + 1] = xin_b[o3 + 1] + p1;
                                    xout_b0[o3 + 2] = xin_b[o3 + 2] + p2;
                                }
                            }
                        }
                    }
                };
                if (spin && nb_ >= 1024) fsspin::prange(nb_, body);
                else {
#pragma omp parallel for schedule(static) if (nb_ > 2048)
                    for (std::ptrdiff_t I = 0; I < nb_; I++) body(I, I + 1);
                }
                if (pon) g_aprof.blk += AProf::now() - tq0;
            };

            for (unsigned k = 1; k < deg0; k++) {
                bsr16_step_blk((float)al[k], (float)be[k], cur, nxt, nullptr);
                std::swap(cur, nxt);
            }

            // 2. Residual + R0 -> f1_b (column-major n1 x nv)
            float *f1 = o.f1_b.data(), *u1 = o.u1_b.data();
            if (o.fused) {
                const std::ptrdiff_t ng = o.bp.aggs();
                const BlockP &P = o.bp;
                auto bres = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (int v0 = 0; v0 < nv; v0 += 8) {
                        const int vb = std::min(8, nv - v0);
                        const float *cur_b = cur + (size_t)v0 * (size_t)nf_pad;
                        const float *rf_b0 = rf  + (size_t)v0 * (size_t)nf_pad;
                        for (std::ptrdiff_t gi = lo; gi < hi; gi++) {
                            const std::ptrdiff_t r0 = P.base[gi], nr = P.nk[gi];
                            if (nr == 0) continue;
                            float acc[8][16];
                            for (int m = 0; m < vb; m++)
                                for (std::ptrdiff_t q = 0; q < nr; q++) acc[m][q] = 0.0f;
                            for (std::ptrdiff_t t = P.tptr[gi]; t < P.tptr[gi + 1]; t++) {
                                const std::ptrdiff_t I = P.tnode[t], i3 = 3 * I;
                                float ax0[8], ax1[8], ax2[8];
                                bsr16_row_block_dispatch(vb, bp[I], bp[I + 1], bh, bc16, bc32, cur_b, nf_pad, ax0, ax1, ax2);
                                float s0[8], s1[8], s2[8];
                                const float u0 = un(i3), u1n = un(i3 + 1), u2 = un(i3 + 2);
                                for (int m = 0; m < vb; m++) {
                                    const size_t o3 = (size_t)m * (size_t)nf_pad + (size_t)i3;
                                    s0[m] = (rf_b0[o3]     - ax0[m]) * u0;
                                    s1[m] = (rf_b0[o3 + 1] - ax1[m]) * u1n;
                                    s2[m] = (rf_b0[o3 + 2] - ax2[m]) * u2;
                                }
                                for (std::ptrdiff_t q = 0; q < nr; q++) {
                                    const float *w = &P.val[(size_t)I * 3 * P.k + q];
                                    const float w0 = w[0], w1 = w[P.k], w2 = w[2 * P.k];
                                    for (int m = 0; m < vb; m++) acc[m][q] += w0 * s0[m] + w1 * s1[m] + w2 * s2[m];
                                }
                            }
                            for (int m = 0; m < vb; m++) {
                                float *f1m = f1 + (size_t)(v0 + m) * (size_t)n1 + r0;
                                for (std::ptrdiff_t q = 0; q < nr; q++) f1m[q] = acc[m][q];
                            }
                        }
                    }
                };
                if (spin && ng >= 32) fsspin::prange(ng, bres);
                else {
#pragma omp parallel for schedule(static) if (ng > 64)
                    for (std::ptrdiff_t gi = 0; gi < ng; gi++) bres(gi, gi + 1);
                }
            } else {
                // The fine level is scaled by s32, P is not: the residual is unscaled here, the correction below
                auto bres_sp = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (int v0 = 0; v0 < nv; v0 += 8) {
                        const int vb = std::min(8, nv - v0);
                        const float *cur_b = cur + (size_t)v0 * (size_t)nf_pad;
                        const float *rf_b0 = rf  + (size_t)v0 * (size_t)nf_pad;
                        float *nxt_b       = nxt + (size_t)v0 * (size_t)nf_pad;
                        for (std::ptrdiff_t I = lo; I < hi; I++) {
                            const std::ptrdiff_t i3 = 3 * I;
                            float ax0[8], ax1[8], ax2[8];
                            bsr16_row_block_dispatch(vb, bp[I], bp[I + 1], bh, bc16, bc32, cur_b, nf_pad, ax0, ax1, ax2);
                            for (int m = 0; m < vb; m++) {
                                const size_t o3 = (size_t)m * (size_t)nf_pad + (size_t)i3;
                                nxt_b[o3]     = (rf_b0[o3]     - ax0[m]) * un(i3);
                                nxt_b[o3 + 1] = (rf_b0[o3 + 1] - ax1[m]) * un(i3 + 1);
                                nxt_b[o3 + 2] = (rf_b0[o3 + 2] - ax2[m]) * un(i3 + 2);
                            }
                        }
                    }
                };
                if (spin && nb_ >= 1024) fsspin::prange(nb_, bres_sp);
                else {
#pragma omp parallel for schedule(static) if (nb_ > 2048)
                    for (std::ptrdiff_t I = 0; I < nb_; I++) bres_sp(I, I + 1);
                }
                auto r_blk = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (int v = 0; v < nv; v++) o.bp.restrict_to(lo, hi, nxt + (size_t)v * (size_t)nf_pad, f1 + (size_t)v * (size_t)n1);
                };
                if (spin && o.bp.aggs() >= 16) fsspin::prange(o.bp.aggs(), r_blk);
                else {
#pragma omp parallel for schedule(static) if (o.bp.aggs() > 32)
                    for (std::ptrdiff_t a = 0; a < o.bp.aggs(); a++) r_blk(a, a + 1);
                }
            }

            // 3. Multi-RHS coarsest solve (dense inverse or sparse factor)
            solve_coarsest_block(nv, f1, u1);

            // 4. Prolong cur += P_s * u1 reading P ONCE
            {
                auto bp_blk = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t I = lo; I < hi; I++)
                        for (int v = 0; v < nv; v++) {
                            float y[3], *c = cur + (size_t)v * (size_t)nf_pad + 3 * (size_t)I;
                            o.bp.node(I, u1 + (size_t)v * (size_t)n1, y);
                            for (int r = 0; r < 3; r++) c[r] += y[r] * un(3 * I + r);
                        }
                };
                if (spin && nb_ >= 1024) fsspin::prange(nb_, bp_blk);
                else {
#pragma omp parallel for schedule(static) if (nb_ > 2048)
                    for (std::ptrdiff_t I = 0; I < nb_; I++) bp_blk(I, I + 1);
                }
            }

            // 5. Post-smooth; last step unscales by s32 into double Z[0..nv-1]
            if (pon) g_aprof.ns += nv;
            for (unsigned k = 0; k < deg0; k++) {
                if (k + 1 == deg0) bsr16_step_blk((float)al[k], (float)be[k], cur, nullptr, zp);
                else { bsr16_step_blk((float)al[k], (float)be[k], cur, nxt, nullptr); std::swap(cur, nxt); }
            }
            return;
        }
#endif
        for (int v = 0; v < nv; v++) apply(o, R[v], Z[v]);
    }

    void apply(const OwnCycle &o, const Vec &r, Vec &z) const
    {
        const std::ptrdiff_t nf = n, nb_ = nb;
        const std::ptrdiff_t *bp = bptr.data();
        const unsigned deg0 = prm.degree;
        const bool spin = fsspin::threads() > 1;
        const bool pon = g_aprof.on;
        if (o.rf.size() != (size_t)nf || o.xf.size() <= (size_t)nf) {
            cycle_vectors(o);
        }
        float *rf = o.rf.data(), *pf = o.pf.data(), *cur = o.xf.data(), *nxt = o.x2f.data();
        const double *rd = r.data();
        double *zd = z.data();

#ifdef __F16C__
        if (use_fp16 && bval_h) {
            const bool b3 = use_b3;
            const std::ptrdiff_t *bph = b3 ? bptr_h.data() : bp;
            const float *sp = s32.data();
            // The fine level is scaled by s32 (or, b3, by the block factors L), Ps is not
            auto un = [sp](std::ptrdiff_t i) { return sp[i] > 0.0f ? 1.0f / sp[i] : 1.0f; };
            const float *Lp = b3 ? L_tri.data() : nullptr;
            const float *Lip = b3 ? Li_tri.data() : nullptr;
            const uint16_t *bh = bval_h.get();
            const uint16_t *bc16 = use_u16_col ? bcol16.data() : nullptr;
            const int *bc32 = b3 ? bcol_h.data() : bcol.data();
            // 1. rf = L^-1 r (or s * r), zero-start step 0: cur = pf = a0 * rf
            {
                const double tq0 = pon ? AProf::now() : 0;
                const float a0 = (float)al[0];
                if (b3) {
                    auto b0 = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                        for (std::ptrdiff_t I = lo; I < hi; I++) {
                            const std::ptrdiff_t i3 = 3 * I;
                            const float *Li = Lip + 6 * (size_t)I;
                            const float r0 = (float)rd[i3], r1 = (float)rd[i3 + 1], r2 = (float)rd[i3 + 2];
                            const float f0 = Li[0] * r0;
                            const float f1_ = Li[1] * r0 + Li[2] * r1;
                            const float f2 = Li[3] * r0 + Li[4] * r1 + Li[5] * r2;
                            rf[i3] = f0; rf[i3 + 1] = f1_; rf[i3 + 2] = f2;
                            pf[i3] = cur[i3] = a0 * f0;
                            pf[i3 + 1] = cur[i3 + 1] = a0 * f1_;
                            pf[i3 + 2] = cur[i3 + 2] = a0 * f2;
                        }
                    };
                    if (spin && nb_ >= 1024) fsspin::prange(nb_, b0);
                    else {
#pragma omp parallel for schedule(static) if (nb_ > 2048)
                        for (std::ptrdiff_t I = 0; I < nb_; I++) b0(I, I + 1);
                    }
                } else {
                    auto b0 = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                        for (std::ptrdiff_t i = lo; i < hi; i++) {
                            const float ri = sp[i] * (float)rd[i], v = a0 * ri;
                            rf[i] = ri; pf[i] = v; cur[i] = v;
                        }
                    };
                    if (spin && nf >= 4096) fsspin::prange(nf, b0);
                    else {
#pragma omp parallel for schedule(static) if (nf > FS_PAR_MIN)
                        for (std::ptrdiff_t i = 0; i < nf; i++) { const float ri = sp[i] * (float)rd[i], v = a0 * ri; rf[i] = ri; pf[i] = v; cur[i] = v; }
                    }
                }
                if (pon) { g_aprof.first += AProf::now() - tq0; g_aprof.ns++; }
            }
            auto bsr16_step = [&](float a, float bb, float *xin, float *xout, double *zout) {
                const double tq0 = pon ? AProf::now() : 0;
                auto body = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t I = lo; I < hi; I++) {
                        const std::ptrdiff_t i3 = 3 * I;
                        float ax0, ax1, ax2;
                        bsr16_row<true>(bph[I], bph[I + 1], bh, bc16, bc32, xin, ax0, ax1, ax2);
                        const float s0 = b3 ? (rf[i3] - xin[i3] - ax0) : (rf[i3] - ax0);
                        const float s1 = b3 ? (rf[i3 + 1] - xin[i3 + 1] - ax1) : (rf[i3 + 1] - ax1);
                        const float s2 = b3 ? (rf[i3 + 2] - xin[i3 + 2] - ax2) : (rf[i3 + 2] - ax2);
                        const float p0 = a * s0 + bb * pf[i3];
                        const float p1 = a * s1 + bb * pf[i3 + 1];
                        const float p2 = a * s2 + bb * pf[i3 + 2];
                        if (zout) {
                            const float y0 = xin[i3] + p0, y1 = xin[i3 + 1] + p1, y2 = xin[i3 + 2] + p2;
                            if (b3) {
                                const float *Li = Lip + 6 * (size_t)I;
                                zout[i3]     = (double)(Li[0] * y0 + Li[1] * y1 + Li[3] * y2);
                                zout[i3 + 1] = (double)(             Li[2] * y1 + Li[4] * y2);
                                zout[i3 + 2] = (double)(                          Li[5] * y2);
                            } else {
                                zout[i3]     = (double)(sp[i3]     * y0);
                                zout[i3 + 1] = (double)(sp[i3 + 1] * y1);
                                zout[i3 + 2] = (double)(sp[i3 + 2] * y2);
                            }
                        } else {
                            pf[i3] = p0; pf[i3 + 1] = p1; pf[i3 + 2] = p2;
                            xout[i3] = xin[i3] + p0; xout[i3 + 1] = xin[i3 + 1] + p1; xout[i3 + 2] = xin[i3 + 2] + p2;
                        }
                    }
                };
                if (spin && nb_ >= 1024) fsspin::prange(nb_, body);
                else {
#pragma omp parallel for schedule(static) if (nb_ > 2048)
                    for (std::ptrdiff_t I = 0; I < nb_; I++) body(I, I + 1);
                }
                if (pon) g_aprof.blk += AProf::now() - tq0;
            };
            for (unsigned k = 1; k < deg0; k++) {
                bsr16_step((float)al[k], (float)be[k], cur, nxt, nullptr);
                std::swap(cur, nxt);
            }
            // 2. Residual + R0 -> f1 (fused when unsmoothed; split res + R0 when smoothed)
            float *f1 = o.f1.data(), *u1 = o.u1.data();
            if (o.fused) {
                const std::ptrdiff_t ng = o.bp.aggs();
                auto bres = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t gi = lo; gi < hi; gi++) {
                        BlockP::Sum acc;
                        for (std::ptrdiff_t t = o.bp.tptr[gi]; t < o.bp.tptr[gi + 1]; t++) {
                            const std::ptrdiff_t I = o.bp.tnode[t], i3 = 3 * I;
                            float ax0, ax1, ax2;
                            bsr16_row<true>(bph[I], bph[I + 1], bh, bc16, bc32, cur, ax0, ax1, ax2);
                            const float s0 = b3 ? (rf[i3] - cur[i3] - ax0) : (rf[i3] - ax0);
                            const float s1 = b3 ? (rf[i3 + 1] - cur[i3 + 1] - ax1) : (rf[i3 + 1] - ax1);
                            const float s2 = b3 ? (rf[i3 + 2] - cur[i3 + 2] - ax2) : (rf[i3 + 2] - ax2);
                            if (b3) {
                                const float *L = Lp + 6 * (size_t)I;
                                o.bp.add(acc, t, L[0] * s0, L[1] * s0 + L[2] * s1, L[3] * s0 + L[4] * s1 + L[5] * s2);
                            } else
                                o.bp.add(acc, t, s0 * un(i3), s1 * un(i3 + 1), s2 * un(i3 + 2));
                        }
                        o.bp.store(acc, gi, f1);
                    }
                };
                if (spin && ng >= 32) fsspin::prange(ng, bres);
                else {
#pragma omp parallel for schedule(static) if (ng > 64)
                    for (std::ptrdiff_t gi = 0; gi < ng; gi++) bres(gi, gi + 1);
                }
            } else {
                auto bres_sp = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t I = lo; I < hi; I++) {
                        const std::ptrdiff_t i3 = 3 * I;
                        float ax0, ax1, ax2;
                        bsr16_row<true>(bph[I], bph[I + 1], bh, bc16, bc32, cur, ax0, ax1, ax2);
                        if (b3) {
                            const float s0 = rf[i3] - cur[i3] - ax0, s1 = rf[i3 + 1] - cur[i3 + 1] - ax1, s2 = rf[i3 + 2] - cur[i3 + 2] - ax2;
                            const float *L = Lp + 6 * (size_t)I;
                            nxt[i3]     = L[0] * s0;
                            nxt[i3 + 1] = L[1] * s0 + L[2] * s1;
                            nxt[i3 + 2] = L[3] * s0 + L[4] * s1 + L[5] * s2;
                        } else {
                            nxt[i3] = (rf[i3] - ax0) * un(i3);
                            nxt[i3 + 1] = (rf[i3 + 1] - ax1) * un(i3 + 1);
                            nxt[i3 + 2] = (rf[i3 + 2] - ax2) * un(i3 + 2);
                        }
                    }
                };
                if (spin && nb_ >= 1024) fsspin::prange(nb_, bres_sp);
                else {
#pragma omp parallel for schedule(static) if (nb_ > 2048)
                    for (std::ptrdiff_t I = 0; I < nb_; I++) bres_sp(I, I + 1);
                }
                auto r_blk = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { o.bp.restrict_to(lo, hi, nxt, f1); };
                if (spin && o.bp.aggs() >= 16) fsspin::prange(o.bp.aggs(), r_blk);
                else {
#pragma omp parallel for schedule(static) if (o.bp.aggs() > 32)
                    for (std::ptrdiff_t a = 0; a < o.bp.aggs(); a++) r_blk(a, a + 1);
                }
            }
            // 3. Coarsest solve
            solve_coarsest(f1, u1);
            // 4. Prolong cur += L' P u1
            {
                auto bp_fn = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                    for (std::ptrdiff_t I = lo; I < hi; I++) {
                        const std::ptrdiff_t i3 = 3 * I;
                        float y[3];
                        o.bp.node(I, u1, y);
                        if (b3) {
                            const float *L = Lp + 6 * (size_t)I;
                            cur[i3]     += L[0] * y[0] + L[1] * y[1] + L[3] * y[2];
                            cur[i3 + 1] +=               L[2] * y[1] + L[4] * y[2];
                            cur[i3 + 2] +=                             L[5] * y[2];
                        } else {
                            cur[i3] += y[0] * un(i3); cur[i3 + 1] += y[1] * un(i3 + 1); cur[i3 + 2] += y[2] * un(i3 + 2);
                        }
                    }
                };
                if (spin && nb_ >= 1024) fsspin::prange(nb_, bp_fn);
                else {
#pragma omp parallel for schedule(static) if (nb_ > 2048)
                    for (std::ptrdiff_t I = 0; I < nb_; I++) bp_fn(I, I + 1);
                }
            }
            // 5. Post-smooth; last step unscales by s32 into double z!
            if (pon) g_aprof.ns++;
            for (unsigned k = 0; k < deg0; k++) {
                if (k + 1 == deg0) bsr16_step((float)al[k], (float)be[k], cur, nullptr, zd);
                else { bsr16_step((float)al[k], (float)be[k], cur, nxt, nullptr); std::swap(cur, nxt); }
            }
            return;
        }
#endif
        // Float32 fallback (when FS_CPU_BSR_FP16=0 or no F16C)
        const int *bc = bcol.data();
        const float *bv = bval.get(), *M0 = M32.data();
        // p = a D^-1 s for block I. al/be belong to the 3x3 blocks when use_b3 is set (compute_cheb_b3_f32), to the diagonal otherwise
        const float *Lb = use_b3 ? Li_tri.data() : nullptr;
        auto scaled = [=](std::ptrdiff_t I, float a, float s0, float s1, float s2, float *p) {
            if (!Lb) { p[0] = a * M0[3 * I] * s0; p[1] = a * M0[3 * I + 1] * s1; p[2] = a * M0[3 * I + 2] * s2; return; }
            const float *Li = Lb + 6 * (size_t)I;
            const float g0 = Li[0] * s0, g1 = Li[1] * s0 + Li[2] * s1, g2 = Li[3] * s0 + Li[4] * s1 + Li[5] * s2;
            p[0] = a * (Li[0] * g0 + Li[1] * g1 + Li[3] * g2); p[1] = a * (Li[2] * g1 + Li[4] * g2); p[2] = a * (Li[5] * g2);
        };
        {
            const double tq0 = pon ? AProf::now() : 0;
            const float a0 = (float)al[0];
            auto b0 = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t I = lo; I < hi; I++) {
                    float p[3];
                    for (int i = 0; i < 3; i++) rf[3 * I + i] = (float)rd[3 * I + i];
                    scaled(I, a0, rf[3 * I], rf[3 * I + 1], rf[3 * I + 2], p);
                    for (int i = 0; i < 3; i++) pf[3 * I + i] = cur[3 * I + i] = p[i];
                }
            };
            if (spin && nb_ >= 1024) fsspin::prange(nb_, b0);
            else {
#pragma omp parallel for schedule(static) if (nb_ > 2048)
                for (std::ptrdiff_t I = 0; I < nb_; I++) b0(I, I + 1);
            }
            if (pon) { g_aprof.first += AProf::now() - tq0; g_aprof.ns++; }
        }
        auto bsr_step = [&](float a, float bb, const float *xin, float *xout, double *zout) {
            bsr32_step(spin, nb_, bp, bc, bv, rf, pf, scaled, a, bb, xin, xout, zout);
        };
        for (unsigned k = 1; k < deg0; k++) { bsr_step((float)al[k], (float)be[k], cur, nxt, nullptr); std::swap(cur, nxt); }
        float *f1 = o.f1.data(), *u1 = o.u1.data();
        auto resid = [=](std::ptrdiff_t I, float *s) {
            const std::ptrdiff_t i3 = 3 * I;
            float s0 = rf[i3], s1 = rf[i3 + 1], s2 = rf[i3 + 2];
            for (std::ptrdiff_t q = bp[I]; q < bp[I + 1]; q++) {
                const float *v = &bv[9 * (size_t)q];
                const std::ptrdiff_t c = 3 * (std::ptrdiff_t)bc[q];
                const float x0 = cur[c], x1 = cur[c + 1], x2 = cur[c + 2];
                s0 -= v[0] * x0 + v[1] * x1 + v[2] * x2;
                s1 -= v[3] * x0 + v[4] * x1 + v[5] * x2;
                s2 -= v[6] * x0 + v[7] * x1 + v[8] * x2;
            }
            s[0] = s0; s[1] = s1; s[2] = s2;
        };
        if (o.fused) {
            const std::ptrdiff_t ng = o.bp.aggs();
            auto bres = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t gi = lo; gi < hi; gi++) {
                    BlockP::Sum acc;
                    for (std::ptrdiff_t t = o.bp.tptr[gi]; t < o.bp.tptr[gi + 1]; t++) {
                        const std::ptrdiff_t I = o.bp.tnode[t];
                        float s[3];
                        resid(I, s);
                        o.bp.add(acc, t, s[0], s[1], s[2]);
                    }
                    o.bp.store(acc, gi, f1);
                }
            };
            if (spin && ng >= 32) fsspin::prange(ng, bres);
            else {
#pragma omp parallel for schedule(static) if (ng > 64)
                for (std::ptrdiff_t gi = 0; gi < ng; gi++) bres(gi, gi + 1);
            }
        } else {
            auto bres_sp = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t I = lo; I < hi; I++) {
                    resid(I, &nxt[3 * I]);
                }
            };
            if (spin && nb_ >= 1024) fsspin::prange(nb_, bres_sp);
            else {
#pragma omp parallel for schedule(static) if (nb_ > 2048)
                for (std::ptrdiff_t I = 0; I < nb_; I++) bres_sp(I, I + 1);
            }
            auto r_blk = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { o.bp.restrict_to(lo, hi, nxt, f1); };
            if (spin && o.bp.aggs() >= 16) fsspin::prange(o.bp.aggs(), r_blk);
            else {
#pragma omp parallel for schedule(static) if (o.bp.aggs() > 32)
                for (std::ptrdiff_t a = 0; a < o.bp.aggs(); a++) r_blk(a, a + 1);
            }
        }
        solve_coarsest(f1, u1);
        {
            auto bp_blk = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t I = lo; I < hi; I++) {
                    float y[3];
                    o.bp.node(I, u1, y);
                    for (int r = 0; r < 3; r++) cur[3 * I + r] += y[r];
                }
            };
            if (spin && nb_ >= 1024) fsspin::prange(nb_, bp_blk);
            else {
#pragma omp parallel for schedule(static) if (nb_ > 2048)
                for (std::ptrdiff_t I = 0; I < nb_; I++) bp_blk(I, I + 1);
            }
        }
        if (pon) g_aprof.ns++;
        for (unsigned k = 0; k < deg0; k++) {
            if (k + 1 == deg0) bsr_step((float)al[k], (float)be[k], cur, nullptr, zd);
            else { bsr_step((float)al[k], (float)be[k], cur, nxt, nullptr); std::swap(cur, nxt); }
        }
    }

    size_t bytes() const
    {
        return bptr.size() * sizeof(std::ptrdiff_t) + bcol.size() * sizeof(int) + (bval ? 9 * (size_t)bptr.back() * sizeof(float) : 0) +
               (bval_h ? 9 * (size_t)(use_b3 ? bptr_h.back() : bptr.back()) * sizeof(uint16_t) : 0) +
               (L_tri.size() + Li_tri.size()) * sizeof(float) + dinv_mat.size() * sizeof(float) +
               (sn32 ? sn32->bytes() : sn64 ? sn64->bytes() : ac_nnz * 12);
    }
};

// FS_GEO_3LEV: 1 = three levels, 0 = never. Else only on the OpenCL device and only where two levels do not fit: when the
// aggregates needed for the row limit of the coarsest level pass FS_GEO_TMAX nodes (about 4.6M dofs), the fallback is a
// hierarchy of four levels on the host, which the device waits for in every cycle. Three levels stay on the device, their
// coarsest one as a dense inverse (sprocket-carrier with 10.2M dofs, NVIDIA A16: solve 5.3 -> 4.6 s, 20 -> 22 iterations).
// FS_GEO_T3: nodes per aggregate then. Sprocket with 10.2M dofs, A16, 4 / 12 / 25 / 50 / 100 nodes: 22 / 21 / 20 / 21 / 21
// iterations, solve 4.6 / 3.7 / 3.3 / 3.2 / 3.1 s, 392,000 to 25,000 rows on the second level.
// RX 6700S, 50 / 100 / 200 nodes: 20 / 20 / 23 iterations, setup and solve 1.74 / 1.61 / 1.77 s.
static constexpr double GEO_T3 = 100;
bool geo_three_on_blocks() { return device_cycle() && knob("FS_GEO_3FAST", 1) != 0; }
bool geo_three_levels(int n, bool singular)
{
    const double want = knob("FS_GEO_3LEV", -1), ufrac = knob("FS_GEO_UFRAC", 0.07);
    if (want >= 0) return want != 0;
    if (!device_cycle() || singular || ufrac <= 0 || n < knob("FS_GEO_UMIN", 20000)) return false;
    const double crows = knob("FS_AMG_COARSE", std::min(std::floor(ufrac * n), knob("FS_GEO_MAX_COARSE", 5500)));
    return 2.0 * n / (0.85 * crows) > knob("FS_GEO_TMAX", 250); // n / 3 nodes, 6 rows per aggregate
}

static FastGeo::Params fast_geo_params(bool singular, bool b3_on)
{
    FastGeo::Params fp;
    fp.higher = (float)knob("FS_AMG_HIGHER", 1.3);
    fp.lower = (float)knob("FS_AMG_LOWER", b3_on ? 0.08 : (1.0 / 30));
    fp.kind = (int)knob("FS_AMG_KIND", 1);
    fp.sn = (int)knob("FS_COARSE_SN", 2);
    fp.sn_thr = (int)knob("FS_COARSE_THREADS", 1);
    fp.singular = singular;
    fp.dense_inv = knob("FS_DENSE_INV", 1) != 0;
    fp.stats = knob("FS_DIRECT_STATS", 0) != 0;
    return fp;
}

Amg::Amg(const Csr &A, const Vec &B, int ncols, bool singular, const Vec *Xn, std::function<void(const OclTet4Level *)> on_coarse, bool long_rule) : p(new Impl), n(A.n)
{
    p->singular = singular;
    if (A.n > 0 && A.n <= (int)knob("FS_DIRECT_MAX", FS_DIRECT_MAX_DEFAULT)) {
        const auto t0 = std::chrono::steady_clock::now();
        if (knob("FS_DIRECT_F32", 1) != 0 && !singular) { // singular (shifted) models keep the float64 factor: float32 stalls CG at ~1.6e-12
            p->d32.reset(new Direct<float>(A, singular));
            if (p->d32->ok) p->nnz_l = p->d32->nnz();
            else p->d32.reset();
        } else {
            p->d64.reset(new Direct<double>(A, singular));
            if (p->d64->ok) p->nnz_l = p->d64->nnz();
            else p->d64.reset();
        }
        p->t_factor = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        p->rows = A.n;
        p->stats = knob("FS_DIRECT_STATS", 0) != 0;
        if (singular && ncols > 0) {
            if (p->d64) p->d64->set_nullspace(B, ncols);
            if (p->d32) p->d32->set_nullspace(B, ncols);
        }
        if (p->d64 || p->d32) return;
    }
    // FS_GEO: 1 (default) = geometric rigid-mode aggregation hierarchy (GeoAgg) when node coordinates are given
    // (the tet4 level of the p-multigrid), 0 = AMGCL smoothed aggregation. FS_GEO_SMOOTH=0 leaves the prolongator
    // unsmoothed (clevis-tab fine: 33 iterations instead of 21). FS_GEO_SINGULAR=0: AMGCL for singular models.
    const bool geo = Xn && ncols > 0 && ncols <= 8 && A.n % 3 == 0 && knob("FS_GEO", FS_GEO_DEFAULT) != 0 &&
                     !(singular && knob("FS_GEO_SINGULAR", 1) == 0);
    if (geo) {
        AmgGeo::params prm;
        const bool g3 = geo_three_levels(A.n, singular);
        const double ufrac = knob("FS_GEO_UFRAC", 0.07);
        const bool urule = ufrac > 0 && A.n >= knob("FS_GEO_UMIN", 20000);
        const double ucap_max = knob("FS_GEO_MAX_COARSE", 5500);
        const double crows = knob("FS_AMG_COARSE", urule ? std::min(std::floor(ufrac * A.n), ucap_max) : FS_AMG_COARSE_DEFAULT);
        const unsigned l2cap = (unsigned)knob("FS_GEO_L2_CAP", 1250);
        prm.coarse_enough = g3 ? l2cap : (unsigned)(urule ? knob("FS_GEO_UCAP", 2) * crows : crows);
        prm.npre = prm.npost = (unsigned)knob("FS_AMG_NPRE", 1);
        prm.direct_coarse = !singular;
        auto st = std::make_shared<GeoState>();
        st->B = B; st->X = *Xn; st->nn = A.n / 3; st->k = ncols;
        st->dn.resize(A.n);
        for (int i = 0; i < A.n; i++) st->dn[i] = i / 3;
        st->target = knob("FS_GEO_TARGET", 0);
        if (st->target <= 0) {
            const double tmin = knob("FS_GEO_TMIN", urule ? 4 : 64);
            const double aim0 = (g3 && !urule) ? std::min(std::max(300.0, 0.12 * A.n), knob("FS_GEO_L1_ROWS", 750)) : crows;
            const double fit = (double)st->nn * ncols / (0.85 * aim0);
            st->target = g3 && fit > knob("FS_GEO_TMAX", 250) ? knob("FS_GEO_T3", GEO_T3) : std::max(fit, tmin); // two levels: no upper limit, see Amg(Bsr3)
        }
        st->min_nodes = (int)knob("FS_GEO_MIN_NODES", 4);
        st->smooth = knob("FS_GEO_SMOOTH", urule ? 0 : 1) != 0;
        st->over = knob("FS_GEO_OVER", urule ? 1.5 : 1);
        p->over = st->over;
        st->row1 = knob("FS_GEO_ROW1", 1) != 0;
        if (g3) {
            st->l1_target_rows = knob("FS_GEO_L1_ROWS", 750);
            st->l1_smooth = knob("FS_GEO_L1_SMOOTH", 0) != 0;
            st->l1_over = knob("FS_GEO_L1_OVER", st->l1_smooth ? 1.0 : 1.5);
        }
        if (!g3 && knob("FS_FAST_GEO", 1) != 0 && knob("FS_AMG_OWN", 1) != 0) {
            const bool b3_on = knob("FS_T4_BLOCK_JACOBI", 1) != 0;
            FastGeo::Params fp = fast_geo_params(singular, b3_on);
            fp.degree = (unsigned)knob("FS_AMG_DEGREE", b3_on ? 4 : 3);
            fp.coarse_enough = prm.coarse_enough;
            fp.dense_max = (unsigned)knob("FS_AMG_DENSE_MAX", 100);
            fp.target = st->target;
            fp.over = st->over;
            fp.min_nodes = st->min_nodes;
            fp.long_rule = long_rule;
            fp.smooth = st->smooth;
            auto fg = std::make_unique<FastGeo>();
            if (fg->build(A, B, ncols, *Xn, fp, p->own, std::move(on_coarse))) {
                p->fgeo = std::move(fg);
                p->over = p->fgeo->prm.over;
                p->level_over = {p->over};
                return;
            }
            p->own = OwnCycle();
        }
        prm.coarsening.st = st;
        relax_params(prm, singular);
        prm.relax.geo_st = st;
        if (g3) {
            prm.relax.dense_max = std::max(prm.relax.dense_max, l2cap);
            prm.relax.dense_below = std::max(prm.relax.dense_below, l2cap);
        }
        const auto tg0 = std::chrono::steady_clock::now();
        p->geo.reset(new AmgGeo(std::tie(A.n, A.ptr, A.col, A.val), prm));
        const auto tg1 = std::chrono::steady_clock::now();
        p->level_over = st->level_over;
        own_build(*p->geo, p->own);
        if (singular && ncols > 0 && !p->geo->levels.empty() && p->geo->levels.back().relax) {
            auto &rx = *p->geo->levels.back().relax;
            if (rx.sn64) rx.sn64->set_nullspace(st->B, ncols);
            if (rx.sn32) rx.sn32->set_nullspace(st->B, ncols);
        }
        if (g_aprof.on) std::fprintf(stderr, "prof: geo hierarchy build %.1f ms, own cycle build %.1f ms\n", 1e3 * std::chrono::duration<double>(tg1 - tg0).count(), 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tg1).count());
        st->B = std::vector<double>(); st->X = std::vector<double>();
        return;
    }
    AmgCheb::params prm;
    common<AmgCheb>(prm, B, ncols, singular);
    relax_params(prm, singular);
    p->cheb.reset(new AmgCheb(std::tie(A.n, A.ptr, A.col, A.val), prm));
}

Amg::Amg(Bsr3 &&A, const Vec &B, int ncols, bool singular, const Vec *Xn, std::function<void(const OclTet4Level *)> on_coarse, AmgSetup setup)
    : p(new Impl), n(A.n)
{
    p->singular = singular;
    if (!Xn || ncols <= 0 || ncols > 8 || A.n <= 0 || A.n % 3 != 0) return;
    const double ufrac = knob("FS_GEO_UFRAC", 0.07);
    const bool urule = ufrac > 0 && A.n >= knob("FS_GEO_UMIN", setup.umin);
    const double ucap_max = knob("FS_GEO_MAX_COARSE", 5500);
    const double crows = knob("FS_AMG_COARSE", urule ? std::min(std::floor(ufrac * A.n), ucap_max) : FS_AMG_COARSE_DEFAULT);
    const bool b3_on = knob("FS_T4_BLOCK_JACOBI", 1) != 0;
    FastGeo::Params fp = fast_geo_params(singular, b3_on);
    fp.three = geo_three_levels(A.n, singular);
    fp.dense_rows = (unsigned)knob("FS_GEO_L2_CAP", 1250);
    fp.degree = (unsigned)knob("FS_AMG_DEGREE", setup.degree > 0 ? setup.degree : b3_on ? 4 : 3);
    fp.coarse_enough = (unsigned)(urule ? knob("FS_GEO_UCAP", 2) * crows : crows);
    fp.dense_max = (unsigned)knob("FS_AMG_DENSE_MAX", setup.dense_max);
    fp.target = knob("FS_GEO_TARGET", 0);
    if (fp.target <= 0) {
        const double tmin = knob("FS_GEO_TMIN", urule ? 4 : 64);
        const double fit = (double)(A.n / 3) * ncols / (0.85 * crows);
        // No upper limit on the group size so large meshes keep one coarse level of ~crows rows instead of falling back to tmin.
        fp.target = fp.three && fit > knob("FS_GEO_TMAX", 250) ? knob("FS_GEO_T3", GEO_T3) : std::max(fit, tmin);
    }
    fp.min_nodes = (int)knob("FS_GEO_MIN_NODES", 4);
    fp.smooth = knob("FS_GEO_SMOOTH", urule ? 0 : 1) != 0;
    fp.over = knob("FS_GEO_OVER", urule ? 1.5 : 1);
    p->over = fp.over;
    fp.long_rule = setup.long_rule && !fp.three;
    fp.body = amg_bodies;
    fp.long_grows = setup.long_grows;
    fp.device_rows = setup.device_rows;
    auto fg = std::make_unique<FastGeo>();
    if (fg->build_bsr(std::move(A), B, ncols, *Xn, fp, p->own, std::move(on_coarse))) {
        p->fgeo = std::move(fg);
        p->over = p->fgeo->prm.over;
        p->level_over = {p->over};
    } else {
        p->own = OwnCycle();
        too_many = fg->too_many;
        if (too_many && setup.or_default) {
            AmgSetup plain;
            plain.long_rule = setup.long_rule;
            plain.device_rows = setup.device_rows;
            Amg other(fg->give_back(), B, ncols, singular, Xn, std::move(on_coarse), plain);
            too_many = other.too_many;
            p = std::move(other.p);
        }
    }
}

Amg::~Amg() {}

bool Amg::refresh_bsr(Bsr3 &&A, std::function<void(const OclTet4Level *)> on_coarse)
{
    if (A.n != n || !p->fgeo) return false;
    return p->fgeo->refresh_bsr(std::move(A), p->own, std::move(on_coarse));
}

bool Amg::reshape_bsr(Bsr3 &&A, const Vec &B)
{
    if (A.n != n || !p->fgeo) return false;
    return p->fgeo->refresh_bsr(std::move(A), p->own, nullptr, &B);
}

bool Amg::is_bsr() const { return p && p->fgeo != nullptr; }
static bool g_single_use = false;
void set_pmg_single_use(bool on) { g_single_use = on; }
bool pmg_single_use() { return g_single_use; }
size_t Amg::release_build() { return p && p->fgeo ? p->fgeo->release_build() : 0; }
void Amg::safe_smoother()
{
    // Of A as a sum over tetrahedra, D^-1 A with 3 x 3 blocks D has no eigenvalue above 4; one material shows 2 to 3.
    if (p && p->fgeo) p->fgeo->cheb_coefficients(p->fgeo->rho_raw, 2.0);
}
bool Amg::ok() const { return p && (p->fgeo || p->geo || p->cheb || p->d64 || p->d32); }
size_t Amg::nnz() const
{
    if (p && p->fgeo && !p->fgeo->bptr.empty()) return 9 * (size_t)p->fgeo->bptr.back();
    return 0;
}

// Warm mode 2: new matrix values on the pattern this hierarchy was built for. Kept: aggregates, R, P (and the float32
// copies of the own cycle), the symbolic factor, the block pattern of the smoother. New: the level matrices' values
// (Galerkin product with the kept R and P), the numeric factor, the smoother's diagonal, block values and eigenvalue.
bool Amg::refresh(const Csr &A, std::function<void(const OclTet4Level *)> on_coarse)
{
    if (A.n != n) return false;
    if (p->d32) return p->d32->refactor(A, p->singular);
    if (p->d64) return p->d64->refactor(A, p->singular);
    if (p->fgeo) return p->fgeo->refresh(A, p->own, std::move(on_coarse));
    if (!p->geo) return false;
    auto &L = p->geo->levels;
    if (L.empty() || !L.front().A || !L.back().relax || L.back().solve) return false;
    {
        auto &l0 = L.front();
        const std::ptrdiff_t nz = l0.A->ptr[l0.A->nrows];
        if ((std::ptrdiff_t)l0.A->nrows != A.n || nz != (std::ptrdiff_t)A.val.size()) return false;
        for (std::ptrdiff_t j = 0; j < nz; j++)
            if ((std::ptrdiff_t)l0.A->col[j] != A.col[j]) return false;
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t j = 0; j < nz; j++) l0.A->val[j] = A.val[j];
    }
    if (!refresh_levels(L, p->level_over, p->over)) return false;
    if (p->own.ok && p->own.has_l1) {
        const auto &A1 = *std::next(L.begin())->A;
        const std::ptrdiff_t nz1 = A1.ptr[A1.nrows];
        if ((size_t)nz1 == p->own.a1val.size())
            for (std::ptrdiff_t j = 0; j < nz1; j++) p->own.a1val[j] = (float)A1.val[j];
    }
    return true;
}

void Amg::apply(const Vec &r, Vec &z) const
{
    z.resize(n);
    if (p->d64 || p->d32) {
        const auto t0 = std::chrono::steady_clock::now();
        if (p->d64) p->d64->solve(r, z);
        else p->d32->solve(r, z);
        p->t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        p->calls++;
        return;
    }
    if (p->fgeo) p->fgeo->apply(p->own, r, z);
    else if (p->geo && p->own.ok) own_apply(*p->geo, p->own, r, z);
    else if (p->geo) p->geo->apply(r, z);
    else p->cheb->apply(r, z);
}

void Amg::apply_block(int nv, const Vec *R, Vec *Z) const
{
    if (nv <= 0) return;
    if (nv == 1) { apply(R[0], Z[0]); return; }
    for (int v = 0; v < nv; v++) if (Z[v].size() != (size_t)n) Z[v].resize((size_t)n);
    if (p->d64 || p->d32) {
        const auto t0 = std::chrono::steady_clock::now();
        if (p->d64) p->d64->solve_block_vec(nv, R, Z);
        else p->d32->solve_block_vec(nv, R, Z);
        p->t_solve += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        p->calls += nv;
        return;
    }
    if (p->fgeo) { p->fgeo->apply_block(p->own, nv, R, Z); return; }
    for (int v = 0; v < nv; v++) apply(R[v], Z[v]);
}

bool Amg::export_ocl(OclTet4Level &out) const
{
    if (p->fgeo && (p->fgeo->released || p->own.rptr.empty())) return false;
    if (p->fgeo && p->own.ok) {
        out = p->fgeo->make_ocl_view(p->own, true);
        return true;
    }
    if (!p->geo || !p->own.ok) return false;
    auto it0 = p->geo->levels.begin();
    const auto &l0 = *it0, &llast = *std::prev(p->geo->levels.end());
    out = OclTet4Level();
    out.n = n;
    out.nb = (int)l0.relax->bptr.size() - 1;
    out.n1 = (int)p->own.rptr.size() - 1;
    out.nc = p->own.has_l1 ? (int)p->own.r1ptr.size() - 1 : out.n1;
    out.bptr = l0.relax->bptr.data();
    out.bcol = l0.relax->bcol.data();
    out.bval = l0.relax->bval.get();
    out.dinv = l0.relax->M->data();
    out.degree = (int)l0.relax->prm.degree;
    out.al = l0.relax->al.data();
    out.be = l0.relax->be.data();
    out.rptr = p->own.rptr.data();
    out.rcol = p->own.rcol.data();
    out.rval = p->own.rval.data();
    out.pptr = p->own.pptr.data();
    out.pcol = p->own.pcol.data();
    out.pval = p->own.pval.data();
    if (p->own.has_l1) {
        const auto &l1 = *std::next(it0);
        out.has_l1 = true;
        out.deg1 = (int)l1.relax->prm.degree;
        out.a1ptr = p->own.a1ptr.data();
        out.a1col = p->own.a1col.data();
        out.a1val = p->own.a1val.data();
        out.dinv1 = l1.relax->M->data();
        out.al1 = l1.relax->al.data();
        out.be1 = l1.relax->be.data();
        out.r1ptr = p->own.r1ptr.data();
        out.r1col = p->own.r1col.data();
        out.r1val = p->own.r1val.data();
        out.p1ptr = p->own.p1ptr.data();
        out.p1col = p->own.p1col.data();
        out.p1val = p->own.p1val.data();
    }
    if (llast.relax && llast.relax->has_dinv)
        out.dense_inv = llast.relax->dinv_mat.data();
    return true;
}

bool Amg::device_view(AmgDeviceView &v) const
{
    if (!p || !p->fgeo) return false;
    const FastGeo &g = *p->fgeo;
    const BlockP &P = p->own.bp;
    if (g.released || !g.bval || g.bptr.empty() || P.empty() || p->own.has_l1 || g.al.empty()) return false;
    if (g.Li_tri.empty() && g.dinv.empty()) return false;
    v.nb = g.nb; v.nc = g.nc; v.aggs = (int)P.aggs(); v.k = P.k; v.degree = (int)g.al.size();
    v.bptr = g.bptr.data(); v.bcol = g.bcol.data(); v.bval = g.bval.get();
    v.Li = g.Li_tri.empty() ? nullptr : g.Li_tri.data();
    v.dinv = g.dinv.data();
    v.al = g.al.data(); v.be = g.be.data();
    v.pptr = P.ptr.data(); v.tptr = P.tptr.data();
    v.agg = P.agg.data(); v.tnode = P.tnode.data(); v.tblk = P.tblk.data(); v.base = P.base.data(); v.nk = P.nk.data();
    v.pval = P.val.data();
    v.dense = g.has_dinv ? g.dinv_mat.data() : nullptr;
    return true;
}

void Amg::solve_coarsest_block(int nv, const float *rhs, float *sol) const { p->fgeo->solve_coarsest_block(nv, rhs, sol); }

void Amg::solve_coarsest(const float *rhs, float *sol) const
{
    if (p->fgeo) { p->fgeo->solve_coarsest(rhs, sol); return; }
    if (!p->geo || !p->own.ok) return;
    const auto &llast = *std::prev(p->geo->levels.end());
    const int nc = p->own.has_l1 ? (int)p->own.r1ptr.size() - 1 : (int)p->own.rptr.size() - 1;
    if (llast.relax->has_dinv) {
        dense_mv_f32(nc, llast.relax->dinv_mat.data(), rhs, sol);
        return;
    }
    auto &f = *llast.f;
    auto &u = *llast.u;
    for (int i = 0; i < nc; i++) f[i] = (double)rhs[i];
    llast.relax->direct(f, u);
    for (int i = 0; i < nc; i++) sol[i] = (float)u[i];
}

std::string Amg::info() const
{
    std::ostringstream ss;
    if (p->d64 || p->d32) {
        ss << "direct sparse Cholesky (" << (p->d64 ? "float64" : "float32") << "): " << n << " rows, nnz(L) " << p->nnz_l
           << ", factor " << 1e3 * p->t_factor << " ms\n";
        return ss.str();
    }
    if (p->fgeo) {
        const auto &fg = *p->fgeo;
        ss << (fg.sub ? "FastGeo 3-level AMG" : "FastGeo 2-level AMG") << (fg.prm.smooth ? " (smooth)" : "") << ": " << fg.n << " -> " << fg.nc << " rows ("
           << (fg.use_fp16 ? "FP16 F16C" : "FP32") << ", "
           << (fg.has_dinv ? "dense inv" : fg.sn32 ? "sparse Cholesky f32" : fg.sn64 ? "sparse Cholesky f64" : "dense Cholesky") << "), length ratio " << fg.elong << "\n";
        return ss.str();
    }
    if (p->geo) ss << *p->geo;
    else ss << *p->cheb;
    return ss.str();
}

// A with its nodes in the order perm (pos is the inverse), each row sorted by column
static Csr permuted(const Csr &A, const std::vector<int> &perm, const std::vector<int> &pos)
{
    const int nqn = (int)perm.size();
    Csr P;
    P.n = A.n;
    P.ptr.resize(A.n + 1);
    P.ptr[0] = 0;
    for (int j = 0; j < nqn; j++)
        for (int i = 0; i < 3; i++) {
            const int ro = 3 * perm[j] + i;
            P.ptr[3 * j + i + 1] = P.ptr[3 * j + i] + (A.ptr[ro + 1] - A.ptr[ro]);
        }
    P.col.resize(A.col.size());
    P.val.resize(A.val.size());
#pragma omp parallel
    {
        std::vector<std::pair<int, double>> row;
#pragma omp for schedule(static)
        for (int j = 0; j < nqn; j++)
            for (int i = 0; i < 3; i++) {
                const int ro = 3 * perm[j] + i;
                row.clear();
                for (int k = A.ptr[ro]; k < A.ptr[ro + 1]; k++) row.push_back({3 * pos[A.col[k] / 3] + A.col[k] % 3, A.val[k]});
                std::sort(row.begin(), row.end());
                int o = P.ptr[3 * j + i];
                for (const auto &t : row) { P.col[o] = t.first; P.val[o++] = t.second; }
            }
    }
    return P;
}

// The solid body of each q-node: the nodes that elements join, with the nodes a rigid body moves counted as one piece.
// Not from the matrix, which also joins bodies that touch. A node of no element is a piece of its own.
// Empty for a model of one body.
static std::vector<int> body_labels(const Model &m)
{
    const int nq = m.nq_nodes;
    std::vector<int> par((size_t)nq);
    for (int i = 0; i < nq; i++) par[i] = i;
    std::vector<char> solid((size_t)nq, 0);
    auto find = [&](int x) { while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; } return x; };
    auto join = [&](int a, int b) { a = find(a); b = find(b); if (a < b) par[b] = a; else par[a] = b; };
    for (int e = 0; e < m.n_elems; e++) {
        int first = -1;
        for (int a = 0; a < m.npe; a++) {
            const int nd = m.tets[(size_t)m.npe * e + a];
            if (nd < 0) continue;
            int q = m.qn[(size_t)nd];
            if (q < 0) {
                const int s = m.slave_of.empty() ? -1 : m.slave_of[(size_t)nd];
                if (s < 0) continue;
                q = m.slaves[(size_t)s].ref_q;
                if (q < 0) continue;
                if (m.slaves[(size_t)s].rot_q >= 0) join(q, m.slaves[(size_t)s].rot_q);
            }
            solid[q] = 1;
            if (first < 0) first = q; else join(first, q);
        }
    }
    std::vector<char> has((size_t)nq, 0);
    int bodies = 0;
    for (int i = 0; i < nq; i++) if (solid[i] && !has[find(i)]) { has[find(i)] = 1; bodies++; }
    if (bodies <= 1) return {};
    for (int i = 0; i < nq; i++) par[i] = find(i);
    return par;
}

// Hands the labels to the Amg built while it lives, in the order of the matrix (perm null: as they are)
struct BodyScope {
    std::vector<int> lab;
    BodyScope(const Model &m, const std::vector<int> *perm) : lab(body_labels(m))
    {
        if (lab.empty()) return;
        if (perm) { const std::vector<int> l = lab; for (size_t j = 0; j < l.size(); j++) lab[j] = l[(size_t)(*perm)[j]]; }
        amg_bodies = &lab;
    }
    ~BodyScope() { amg_bodies = nullptr; }
};

OrderedAmg::OrderedAmg(const Csr &A, const Model &m, bool singular, std::function<void(const OclTet4Level *)> on_coarse, bool long_rule)
{
    const int nqn = m.nq_nodes;
    const char *e = std::getenv("FS_AMG_ORDER");
    // Round 18: a tet4 model (the coarse level of the p-multigrid) keeps the solver's own order (space-filling curve): the
    // geo aggregation bins by coordinates, so the deck order bought nothing and cost a permuted copy. FS_AMG_ORDER=deck: as before.
    order = e && *e ? e : (m.npe == 10 ? "corners" : "solver");
    if (order != "solver" && order != "corners" && order != "deck")
        fail("FS_AMG_ORDER must be solver, deck or corners");
    std::vector<int> pos;
    if (order == "solver") {
        perm.resize(nqn);
        for (int j = 0; j < nqn; j++) perm[j] = j;
        ident = knob("FS_AMG_IDENT", 1) != 0;
        if (!ident) { pos = perm; }
    } else {
        std::vector<std::pair<long long, int>> key(nqn);
        for (int p = 0; p < nqn; p++) key[p] = {0, p};
        if (order == "deck" && !m.deck_pos.empty()) {
            for (int p = 0; p < nqn; p++) key[p].first = m.deck_pos[m.keep[p]];
        } else if (order == "corners" && m.npe == 10) {
            for (int p = 0; p < nqn; p++) key[p].first = 1;
            for (int el = 0; el < m.n_elems; el++)
                for (int a = 0; a < 4; a++) {
                    const int q = m.qn[m.tets[10 * (size_t)el + a]];
                    if (q >= 0) key[q].first = 0;
                }
        }
        std::sort(key.begin(), key.end());
        perm.resize(nqn);
        pos.resize(nqn);
        for (int j = 0; j < nqn; j++) { perm[j] = key[j].second; pos[perm[j]] = j; }
        ident = knob("FS_AMG_IDENT", 1) != 0;
        for (int j = 0; j < nqn && ident; j++) ident = perm[j] == j;
    }
    if (ident) {
        const auto to0 = std::chrono::steady_clock::now();
        Vec Bi = m.rigid_modes(), Xi(3 * (size_t)nqn);
        for (int j = 0; j < nqn; j++)
            for (int d = 0; d < 3; d++) Xi[3 * (size_t)j + d] = m.X[3 * (size_t)m.keep[j] + d];
        if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: ordered amg identity path, rigid modes + coordinates %.1f ms\n", 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - to0).count());
        const BodyScope scope(m, nullptr);
        amg.reset(new Amg(A, Bi, 6, singular, m.npe == 4 ? &Xi : nullptr, std::move(on_coarse), long_rule));
        return;
    }
    Vec B0 = m.rigid_modes(), B(B0.size());
    for (int j = 0; j < nqn; j++)
        for (int i = 0; i < 3; i++)
            for (int c = 0; c < 6; c++) B[6 * (size_t)(3 * j + i) + c] = B0[6 * (size_t)(3 * perm[j] + i) + c];
    Vec().swap(B0);
    const Csr P = permuted(A, perm, pos);
    Vec Xn(3 * (size_t)nqn); // coordinates of the nodes in the AMG's order (geometric aggregation)
    for (int j = 0; j < nqn; j++)
        for (int d = 0; d < 3; d++) Xn[3 * (size_t)j + d] = m.X[3 * (size_t)m.keep[perm[j]] + d];
    const BodyScope scope(m, &perm);
    amg.reset(new Amg(P, B, 6, singular, m.npe == 4 ? &Xn : nullptr, nullptr, long_rule));
    rp.resize(A.n);
    zp.resize(A.n);
}

OrderedAmg::OrderedAmg(Bsr3 &&A, const Model &m, bool singular, std::function<void(const OclTet4Level *)> on_coarse, AmgSetup setup)
{
    const int nqn = m.nq_nodes;
    order = "solver";
    perm.resize(nqn);
    for (int j = 0; j < nqn; j++) perm[j] = j;
    ident = true;
    const auto to0 = std::chrono::steady_clock::now();
    Vec Bi = m.rigid_modes(), Xi(3 * (size_t)nqn);
    for (int j = 0; j < nqn; j++)
        for (int d = 0; d < 3; d++) Xi[3 * (size_t)j + d] = m.X[3 * (size_t)m.keep[j] + d];
    if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: ordered amg bsr identity path, rigid modes + coordinates %.1f ms\n", 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - to0).count());
    const BodyScope scope(m, nullptr);
    amg.reset(new Amg(std::move(A), Bi, 6, singular, &Xi, std::move(on_coarse), setup));
}

bool OrderedAmg::refresh_bsr(Bsr3 &&A, std::function<void(const OclTet4Level *)> on_coarse)
{
    const int nqn = (int)perm.size();
    if (!ident || !amg || A.n != 3 * nqn || A.n != amg->n) return false;
    return amg->refresh_bsr(std::move(A), std::move(on_coarse));
}

bool OrderedAmg::reshape_bsr(Bsr3 &&A, const Model &m)
{
    const int nqn = (int)perm.size();
    if (!ident || !amg || m.nq_nodes != nqn || A.n != 3 * nqn || A.n != amg->n) return false;
    return amg->reshape_bsr(std::move(A), m.rigid_modes());
}

bool OrderedAmg::refresh(const Csr &A, std::function<void(const OclTet4Level *)> on_coarse)
{
    const int nqn = (int)perm.size();
    if (A.n != 3 * nqn || A.n != amg->n) return false;
    if (ident) return amg->refresh(A, std::move(on_coarse));
    std::vector<int> pos(nqn);
    for (int j = 0; j < nqn; j++) pos[perm[j]] = j;
    return amg->refresh(permuted(A, perm, pos));
}

void OrderedAmg::apply(const Vec &r, Vec &z) const
{
    const int nqn = (int)perm.size();
    z.resize(3 * (size_t)nqn);
    if (ident) { amg->apply(r, z); return; }
#pragma omp parallel for schedule(static) if (nqn > FS_PAR_MIN)
    for (int j = 0; j < nqn; j++)
        for (int i = 0; i < 3; i++) rp[3 * (size_t)j + i] = r[3 * (size_t)perm[j] + i];
    amg->apply(rp, zp);
#pragma omp parallel for schedule(static) if (nqn > FS_PAR_MIN)
    for (int j = 0; j < nqn; j++)
        for (int i = 0; i < 3; i++) z[3 * (size_t)perm[j] + i] = zp[3 * (size_t)j + i];
}

void OrderedAmg::apply_block(int nv, const Vec *R, Vec *Z) const
{
    if (nv <= 0) return;
    if (nv == 1) { apply(R[0], Z[0]); return; }
    const int nqn = (int)perm.size();
    const size_t n3 = 3 * (size_t)nqn;
    for (int v = 0; v < nv; v++) if (Z[v].size() != n3) Z[v].resize(n3);
    if (ident) { amg->apply_block(nv, R, Z); return; }
    if ((int)rp_b.size() < nv) { rp_b.resize((size_t)nv); zp_b.resize((size_t)nv); }
    for (int v = 0; v < nv; v++) {
        if (rp_b[(size_t)v].size() != n3) rp_b[(size_t)v].resize(n3);
        if (zp_b[(size_t)v].size() != n3) zp_b[(size_t)v].resize(n3);
    }
    for (int v = 0; v < nv; v++) {
        const double *rv = R[v].data();
        double *rpd = rp_b[(size_t)v].data();
#pragma omp parallel for schedule(static) if (nqn > FS_PAR_MIN)
        for (int j = 0; j < nqn; j++)
            for (int i = 0; i < 3; i++) rpd[3 * (size_t)j + i] = rv[3 * (size_t)perm[(size_t)j] + i];
    }
    amg->apply_block(nv, rp_b.data(), zp_b.data());
    for (int v = 0; v < nv; v++) {
        const double *zpd = zp_b[(size_t)v].data();
        double *zv = Z[v].data();
#pragma omp parallel for schedule(static) if (nqn > FS_PAR_MIN)
        for (int j = 0; j < nqn; j++)
            for (int i = 0; i < 3; i++) zv[3 * (size_t)perm[(size_t)j] + i] = zpd[3 * (size_t)j + i];
    }
}

size_t Amg::bytes() const
{
    if (p->d64) return p->nnz_l * (sizeof(double) + sizeof(int));
    if (p->d32) return p->nnz_l * (sizeof(float) + sizeof(int));
    if (p->fgeo) return p->fgeo->bytes();
    return p->geo ? p->geo->bytes() : p->cheb->bytes();
}

} // namespace fs
