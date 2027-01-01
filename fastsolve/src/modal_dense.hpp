#pragma once
// Blocks of long vectors for the iterations of modal*.cpp: storage, products, M-orthonormal bases.
#include "modal.hpp"
#include "memtrack.hpp"
#include "spin.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __AVX__
#include <immintrin.h>
#endif

#include <Eigen/Dense>

namespace fs {
namespace modal_parts {

static constexpr double FS_TWO_PI = 6.283185307179586476925286766559;

using fs::mem::now_s;

static inline double env_num(const char *name, double dflt)
{
    const char *s = std::getenv(name);
    return (s && *s) ? std::atof(s) : dflt;
}

// 64-byte aligned column-major dense matrix with cache-line-aligned column stride (ld = (nr+7)&~7)
// and capacity-preserving resize() -> zero Windows VirtualAlloc churn on active-set shrinking!
struct AlignedMat {
    void *raw_ = nullptr;
    double *ptr_ = nullptr;
    int nr_ = 0, nc_ = 0, ld_ = 0;
    size_t cap_ = 0;

    AlignedMat() = default;
    AlignedMat(int r, int c) { resize(r, c); }
    ~AlignedMat() { release(); }
    AlignedMat(const AlignedMat &o) { *this = o; }
    AlignedMat &operator=(const AlignedMat &o)
    {
        if (this == &o) return *this;
        resize(o.nr_, o.nc_);
        if (nr_ > 0 && nc_ > 0) {
            if (ld_ == o.ld_) std::memcpy(ptr_, o.ptr_, (size_t)ld_ * (size_t)nc_ * sizeof(double));
            else {
                for (int j = 0; j < nc_; j++)
                    std::memcpy(col_ptr(j), o.col_ptr(j), (size_t)nr_ * sizeof(double));
            }
        }
        return *this;
    }
    AlignedMat(AlignedMat &&o) noexcept
        : raw_(o.raw_), ptr_(o.ptr_), nr_(o.nr_), nc_(o.nc_), ld_(o.ld_), cap_(o.cap_)
    {
        o.raw_ = nullptr; o.ptr_ = nullptr; o.nr_ = o.nc_ = o.ld_ = 0; o.cap_ = 0;
    }
    AlignedMat &operator=(AlignedMat &&o) noexcept
    {
        if (this == &o) return *this;
        release();
        raw_ = o.raw_; ptr_ = o.ptr_; nr_ = o.nr_; nc_ = o.nc_; ld_ = o.ld_; cap_ = o.cap_;
        o.raw_ = nullptr; o.ptr_ = nullptr; o.nr_ = o.nc_ = o.ld_ = 0; o.cap_ = 0;
        return *this;
    }
    // std::malloc bypasses the operator-new ledger: book big blocks by hand (category "modal_mat").
    static size_t bytes_for(size_t cap) { return cap ? (cap + 8) * sizeof(double) + 64u : 0; }
    static int led_cat() { static const int c = fs::mem::cat_id("modal_mat"); return c; }
    static void led_book(size_t cap, bool add)
    {
        const size_t b = bytes_for(cap);
        if (b < fs::mem::kBig) return;
        if (add) fs::mem::led_add(led_cat(), (long long)b); else fs::mem::led_sub(led_cat(), (long long)b);
    }
    void release()
    {
        if (raw_) led_book(cap_, false);
        fs::pool::put(raw_);
        raw_ = nullptr; ptr_ = nullptr; nr_ = nc_ = ld_ = 0; cap_ = 0;
    }
    void resize(int r, int c)
    {
        int new_ld = (r > 0) ? ((r + 7) & ~7) : 0;
        if (new_ld > 0 && (new_ld & 63) == 0) new_ld += 8; // avoid 512B/4KB L1d set-associativity aliasing
        const size_t need = (size_t)new_ld * (size_t)c;
        if (need > cap_) {
            if (raw_) led_book(cap_, false);
            fs::pool::put(raw_);
            const size_t alloc_d = need + 8; // +8 guard doubles for safe 4-double SIMD gather at end
            raw_ = fs::pool::get(alloc_d * sizeof(double) + 64u);
            if (!raw_) fail("not enough memory for the natural frequencies: close other programs or use a coarser mesh");
            led_book(need, true);
            uintptr_t p = ((uintptr_t)raw_ + 63u) & ~(uintptr_t)63u;
            ptr_ = (double *)p;
            for (int g = 0; g < 8; g++) ptr_[need + (size_t)g] = 0.0;
            cap_ = need;
        }
        nr_ = r; nc_ = c; ld_ = new_ld;
    }
    void conservativeResizeCols(int new_c)
    {
        if (new_c <= nc_) { nc_ = new_c; return; }
        const size_t need = (size_t)ld_ * (size_t)new_c;
        if (need <= cap_) { nc_ = new_c; return; }
        AlignedMat tmp(nr_, new_c);
        if (nr_ > 0 && nc_ > 0)
            std::memcpy(tmp.ptr_, ptr_, (size_t)ld_ * (size_t)nc_ * sizeof(double));
        swap(tmp);
    }
    void setZero()
    {
        if (nr_ > 0 && nc_ > 0) std::memset(ptr_, 0, (size_t)ld_ * (size_t)nc_ * sizeof(double));
    }
    void swap(AlignedMat &o) noexcept
    {
        std::swap(raw_, o.raw_); std::swap(ptr_, o.ptr_);
        std::swap(nr_, o.nr_); std::swap(nc_, o.nc_);
        std::swap(ld_, o.ld_); std::swap(cap_, o.cap_);
    }
    int rows() const { return nr_; }
    int cols() const { return nc_; }
    size_t capacity() const { return cap_; }
    int outerStride() const { return ld_; }
    double *data() { return ptr_; }
    const double *data() const { return ptr_; }
    double *col_ptr(int c) { return ptr_ + (size_t)c * (size_t)ld_; }
    const double *col_ptr(int c) const { return ptr_ + (size_t)c * (size_t)ld_; }
    double &operator()(int r, int c) { return ptr_[(size_t)c * (size_t)ld_ + (size_t)r]; }
    double operator()(int r, int c) const { return ptr_[(size_t)c * (size_t)ld_ + (size_t)r]; }
};

template <typename Mat> static inline double *mat_col(Mat &M, int c) { return M.data() + (size_t)c * (size_t)M.outerStride(); }
template <typename Mat> static inline const double *mat_col(const Mat &M, int c) { return M.data() + (size_t)c * (size_t)M.outerStride(); }
template <typename Mat> static inline bool mat_aligned32(const Mat &M)
{
    return M.data() != nullptr && (((uintptr_t)M.data() & 31u) == 0) && ((M.outerStride() & 3) == 0);
}
static inline void mat_col_shrink(AlignedMat &M, int new_c) { M.conservativeResizeCols(new_c); }
static inline void mat_col_shrink(Eigen::MatrixXd &M, int new_c) { M.conservativeResize(M.rows(), new_c); }

static inline void split_range_al8(int n, int t, int T, int &lo, int &hi)
{
    lo = (t == 0) ? 0 : (((int)((long long)n * t / T)) & ~7);
    hi = (t + 1 == T) ? n : (((int)((long long)n * (t + 1) / T)) & ~7);
}

// Pure AVX2+FMA tall-skinny linear algebra kernels (zero OpenBLAS mutex/packing contention!)
static constexpr int NN_K_TILE = 44; // inner size of a packed tile (NN_PACK_STRIDE below): 44 * 576 B = 25.3 KB < 32 KB L1d!
#ifdef __AVX__
static inline double fs_hsum256_pd(__m256d v)
{
    const __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

// Accumulate C += A_ptrs[0:m]^T * B_ptrs[0:k] on rows [lo, hi) using 4x3 AVX2+FMA register blocking
// (12 accs + 3 B regs + 1 A reg = 16 YMM regs, zero spills!).
// SYM_UPPER=true: m==k and computes upper triangle (j >= i) only (2x fewer flops for symmetric Gram!).
// blk_id!=nullptr: skips 4x3 tiles strictly inside the lower triangle of a single diagonal block.
template <bool SYM_UPPER = false>
static void slab_tn_ptrs_accum(const double *const *aptrs, int m,
                               const double *const *bptrs, int k,
                               int lo, int hi, double *C, int ldc,
                               const int *blk_id = nullptr)
{
    const int len = hi - lo;
    if (len <= 0 || m <= 0 || k <= 0) return;
    int i = 0;
    for (; i + 3 < m; i += 4) {
        const double *a0 = aptrs[i + 0] + lo;
        const double *a1 = aptrs[i + 1] + lo;
        const double *a2 = aptrs[i + 2] + lo;
        const double *a3 = aptrs[i + 3] + lo;
        int j = SYM_UPPER ? i : 0;
        const bool same_bi = (blk_id != nullptr) && (blk_id[i] == blk_id[i + 3]);
        const int bi = same_bi ? blk_id[i] : -1;
        for (; j + 2 < k; j += 3) {
            if (same_bi && blk_id[j] == bi && blk_id[j + 2] == bi && i >= j + 3) continue;
            const double *b0 = bptrs[j + 0] + lo;
            const double *b1 = bptrs[j + 1] + lo;
            const double *b2 = bptrs[j + 2] + lo;
            __m256d s00 = _mm256_setzero_pd(), s10 = _mm256_setzero_pd(), s20 = _mm256_setzero_pd(), s30 = _mm256_setzero_pd();
            __m256d s01 = _mm256_setzero_pd(), s11 = _mm256_setzero_pd(), s21 = _mm256_setzero_pd(), s31 = _mm256_setzero_pd();
            __m256d s02 = _mm256_setzero_pd(), s12 = _mm256_setzero_pd(), s22 = _mm256_setzero_pd(), s32 = _mm256_setzero_pd();
            int r = 0;
            for (; r + 3 < len; r += 4) {
                const __m256d vb0 = _mm256_loadu_pd(b0 + r);
                const __m256d vb1 = _mm256_loadu_pd(b1 + r);
                const __m256d vb2 = _mm256_loadu_pd(b2 + r);
#ifdef __FMA__
                { const __m256d va = _mm256_loadu_pd(a0 + r); s00 = _mm256_fmadd_pd(va, vb0, s00); s01 = _mm256_fmadd_pd(va, vb1, s01); s02 = _mm256_fmadd_pd(va, vb2, s02); }
                { const __m256d va = _mm256_loadu_pd(a1 + r); s10 = _mm256_fmadd_pd(va, vb0, s10); s11 = _mm256_fmadd_pd(va, vb1, s11); s12 = _mm256_fmadd_pd(va, vb2, s12); }
                { const __m256d va = _mm256_loadu_pd(a2 + r); s20 = _mm256_fmadd_pd(va, vb0, s20); s21 = _mm256_fmadd_pd(va, vb1, s21); s22 = _mm256_fmadd_pd(va, vb2, s22); }
                { const __m256d va = _mm256_loadu_pd(a3 + r); s30 = _mm256_fmadd_pd(va, vb0, s30); s31 = _mm256_fmadd_pd(va, vb1, s31); s32 = _mm256_fmadd_pd(va, vb2, s32); }
#else
                { const __m256d va = _mm256_loadu_pd(a0 + r); s00 = _mm256_add_pd(s00, _mm256_mul_pd(va, vb0)); s01 = _mm256_add_pd(s01, _mm256_mul_pd(va, vb1)); s02 = _mm256_add_pd(s02, _mm256_mul_pd(va, vb2)); }
                { const __m256d va = _mm256_loadu_pd(a1 + r); s10 = _mm256_add_pd(s10, _mm256_mul_pd(va, vb0)); s11 = _mm256_add_pd(s11, _mm256_mul_pd(va, vb1)); s12 = _mm256_add_pd(s12, _mm256_mul_pd(va, vb2)); }
                { const __m256d va = _mm256_loadu_pd(a2 + r); s20 = _mm256_add_pd(s20, _mm256_mul_pd(va, vb0)); s21 = _mm256_add_pd(s21, _mm256_mul_pd(va, vb1)); s22 = _mm256_add_pd(s22, _mm256_mul_pd(va, vb2)); }
                { const __m256d va = _mm256_loadu_pd(a3 + r); s30 = _mm256_add_pd(s30, _mm256_mul_pd(va, vb0)); s31 = _mm256_add_pd(s31, _mm256_mul_pd(va, vb1)); s32 = _mm256_add_pd(s32, _mm256_mul_pd(va, vb2)); }
#endif
            }
            double d00 = fs_hsum256_pd(s00), d10 = fs_hsum256_pd(s10), d20 = fs_hsum256_pd(s20), d30 = fs_hsum256_pd(s30);
            double d01 = fs_hsum256_pd(s01), d11 = fs_hsum256_pd(s11), d21 = fs_hsum256_pd(s21), d31 = fs_hsum256_pd(s31);
            double d02 = fs_hsum256_pd(s02), d12 = fs_hsum256_pd(s12), d22 = fs_hsum256_pd(s22), d32 = fs_hsum256_pd(s32);
            for (; r < len; r++) {
                const double xb0 = b0[r], xb1 = b1[r], xb2 = b2[r];
                const double xa0 = a0[r], xa1 = a1[r], xa2 = a2[r], xa3 = a3[r];
                d00 += xa0 * xb0; d01 += xa0 * xb1; d02 += xa0 * xb2;
                d10 += xa1 * xb0; d11 += xa1 * xb1; d12 += xa1 * xb2;
                d20 += xa2 * xb0; d21 += xa2 * xb1; d22 += xa2 * xb2;
                d30 += xa3 * xb0; d31 += xa3 * xb1; d32 += xa3 * xb2;
            }
            C[(size_t)(j + 0) * ldc + i + 0] += d00; C[(size_t)(j + 1) * ldc + i + 0] += d01; C[(size_t)(j + 2) * ldc + i + 0] += d02;
            C[(size_t)(j + 0) * ldc + i + 1] += d10; C[(size_t)(j + 1) * ldc + i + 1] += d11; C[(size_t)(j + 2) * ldc + i + 1] += d12;
            C[(size_t)(j + 0) * ldc + i + 2] += d20; C[(size_t)(j + 1) * ldc + i + 2] += d21; C[(size_t)(j + 2) * ldc + i + 2] += d22;
            C[(size_t)(j + 0) * ldc + i + 3] += d30; C[(size_t)(j + 1) * ldc + i + 3] += d31; C[(size_t)(j + 2) * ldc + i + 3] += d32;
        }
        if (j + 1 < k) {
            const double *b0 = bptrs[j + 0] + lo;
            const double *b1 = bptrs[j + 1] + lo;
            __m256d s00 = _mm256_setzero_pd(), s10 = _mm256_setzero_pd(), s20 = _mm256_setzero_pd(), s30 = _mm256_setzero_pd();
            __m256d s01 = _mm256_setzero_pd(), s11 = _mm256_setzero_pd(), s21 = _mm256_setzero_pd(), s31 = _mm256_setzero_pd();
            int r = 0;
            for (; r + 3 < len; r += 4) {
                const __m256d vb0 = _mm256_loadu_pd(b0 + r);
                const __m256d vb1 = _mm256_loadu_pd(b1 + r);
#ifdef __FMA__
                { const __m256d va = _mm256_loadu_pd(a0 + r); s00 = _mm256_fmadd_pd(va, vb0, s00); s01 = _mm256_fmadd_pd(va, vb1, s01); }
                { const __m256d va = _mm256_loadu_pd(a1 + r); s10 = _mm256_fmadd_pd(va, vb0, s10); s11 = _mm256_fmadd_pd(va, vb1, s11); }
                { const __m256d va = _mm256_loadu_pd(a2 + r); s20 = _mm256_fmadd_pd(va, vb0, s20); s21 = _mm256_fmadd_pd(va, vb1, s21); }
                { const __m256d va = _mm256_loadu_pd(a3 + r); s30 = _mm256_fmadd_pd(va, vb0, s30); s31 = _mm256_fmadd_pd(va, vb1, s31); }
#else
                { const __m256d va = _mm256_loadu_pd(a0 + r); s00 = _mm256_add_pd(s00, _mm256_mul_pd(va, vb0)); s01 = _mm256_add_pd(s01, _mm256_mul_pd(va, vb1)); }
                { const __m256d va = _mm256_loadu_pd(a1 + r); s10 = _mm256_add_pd(s10, _mm256_mul_pd(va, vb0)); s11 = _mm256_add_pd(s11, _mm256_mul_pd(va, vb1)); }
                { const __m256d va = _mm256_loadu_pd(a2 + r); s20 = _mm256_add_pd(s20, _mm256_mul_pd(va, vb0)); s21 = _mm256_add_pd(s21, _mm256_mul_pd(va, vb1)); }
                { const __m256d va = _mm256_loadu_pd(a3 + r); s30 = _mm256_add_pd(s30, _mm256_mul_pd(va, vb0)); s31 = _mm256_add_pd(s31, _mm256_mul_pd(va, vb1)); }
#endif
            }
            double d00 = fs_hsum256_pd(s00), d10 = fs_hsum256_pd(s10), d20 = fs_hsum256_pd(s20), d30 = fs_hsum256_pd(s30);
            double d01 = fs_hsum256_pd(s01), d11 = fs_hsum256_pd(s11), d21 = fs_hsum256_pd(s21), d31 = fs_hsum256_pd(s31);
            for (; r < len; r++) {
                const double xb0 = b0[r], xb1 = b1[r];
                d00 += a0[r] * xb0; d01 += a0[r] * xb1;
                d10 += a1[r] * xb0; d11 += a1[r] * xb1;
                d20 += a2[r] * xb0; d21 += a2[r] * xb1;
                d30 += a3[r] * xb0; d31 += a3[r] * xb1;
            }
            C[(size_t)(j + 0) * ldc + i + 0] += d00; C[(size_t)(j + 1) * ldc + i + 0] += d01;
            C[(size_t)(j + 0) * ldc + i + 1] += d10; C[(size_t)(j + 1) * ldc + i + 1] += d11;
            C[(size_t)(j + 0) * ldc + i + 2] += d20; C[(size_t)(j + 1) * ldc + i + 2] += d21;
            C[(size_t)(j + 0) * ldc + i + 3] += d30; C[(size_t)(j + 1) * ldc + i + 3] += d31;
            j += 2;
        }
        if (j < k) {
            const double *b0 = bptrs[j] + lo;
            __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
            int r = 0;
            for (; r + 3 < len; r += 4) {
                const __m256d vb = _mm256_loadu_pd(b0 + r);
#ifdef __FMA__
                s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + r), vb, s0);
                s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + r), vb, s1);
                s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + r), vb, s2);
                s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + r), vb, s3);
#else
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_loadu_pd(a0 + r), vb));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(_mm256_loadu_pd(a1 + r), vb));
                s2 = _mm256_add_pd(s2, _mm256_mul_pd(_mm256_loadu_pd(a2 + r), vb));
                s3 = _mm256_add_pd(s3, _mm256_mul_pd(_mm256_loadu_pd(a3 + r), vb));
#endif
            }
            double d0 = fs_hsum256_pd(s0), d1 = fs_hsum256_pd(s1), d2 = fs_hsum256_pd(s2), d3 = fs_hsum256_pd(s3);
            for (; r < len; r++) {
                const double xb = b0[r];
                d0 += a0[r] * xb; d1 += a1[r] * xb; d2 += a2[r] * xb; d3 += a3[r] * xb;
            }
            C[(size_t)j * ldc + i + 0] += d0; C[(size_t)j * ldc + i + 1] += d1;
            C[(size_t)j * ldc + i + 2] += d2; C[(size_t)j * ldc + i + 3] += d3;
        }
    }
    if (i + 1 < m) {
        const double *a0 = aptrs[i + 0] + lo;
        const double *a1 = aptrs[i + 1] + lo;
        int j = SYM_UPPER ? i : 0;
        for (; j + 2 < k; j += 3) {
            const double *b0 = bptrs[j + 0] + lo, *b1 = bptrs[j + 1] + lo, *b2 = bptrs[j + 2] + lo;
            __m256d s00 = _mm256_setzero_pd(), s01 = _mm256_setzero_pd(), s02 = _mm256_setzero_pd();
            __m256d s10 = _mm256_setzero_pd(), s11 = _mm256_setzero_pd(), s12 = _mm256_setzero_pd();
            int r = 0;
            for (; r + 3 < len; r += 4) {
                const __m256d vb0 = _mm256_loadu_pd(b0 + r), vb1 = _mm256_loadu_pd(b1 + r), vb2 = _mm256_loadu_pd(b2 + r);
                const __m256d va0 = _mm256_loadu_pd(a0 + r), va1 = _mm256_loadu_pd(a1 + r);
#ifdef __FMA__
                s00 = _mm256_fmadd_pd(va0, vb0, s00); s01 = _mm256_fmadd_pd(va0, vb1, s01); s02 = _mm256_fmadd_pd(va0, vb2, s02);
                s10 = _mm256_fmadd_pd(va1, vb0, s10); s11 = _mm256_fmadd_pd(va1, vb1, s11); s12 = _mm256_fmadd_pd(va1, vb2, s12);
#else
                s00 = _mm256_add_pd(s00, _mm256_mul_pd(va0, vb0)); s01 = _mm256_add_pd(s01, _mm256_mul_pd(va0, vb1)); s02 = _mm256_add_pd(s02, _mm256_mul_pd(va0, vb2));
                s10 = _mm256_add_pd(s10, _mm256_mul_pd(va1, vb0)); s11 = _mm256_add_pd(s11, _mm256_mul_pd(va1, vb1)); s12 = _mm256_add_pd(s12, _mm256_mul_pd(va1, vb2));
#endif
            }
            double d00 = fs_hsum256_pd(s00), d01 = fs_hsum256_pd(s01), d02 = fs_hsum256_pd(s02);
            double d10 = fs_hsum256_pd(s10), d11 = fs_hsum256_pd(s11), d12 = fs_hsum256_pd(s12);
            for (; r < len; r++) {
                const double xb0 = b0[r], xb1 = b1[r], xb2 = b2[r], xa0 = a0[r], xa1 = a1[r];
                d00 += xa0 * xb0; d01 += xa0 * xb1; d02 += xa0 * xb2;
                d10 += xa1 * xb0; d11 += xa1 * xb1; d12 += xa1 * xb2;
            }
            C[(size_t)(j + 0) * ldc + i + 0] += d00; C[(size_t)(j + 1) * ldc + i + 0] += d01; C[(size_t)(j + 2) * ldc + i + 0] += d02;
            C[(size_t)(j + 0) * ldc + i + 1] += d10; C[(size_t)(j + 1) * ldc + i + 1] += d11; C[(size_t)(j + 2) * ldc + i + 1] += d12;
        }
        for (; j < k; j++) {
            const double *b0 = bptrs[j] + lo;
            __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
            int r = 0;
            for (; r + 3 < len; r += 4) {
                const __m256d vb = _mm256_loadu_pd(b0 + r);
#ifdef __FMA__
                s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + r), vb, s0);
                s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + r), vb, s1);
#else
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_loadu_pd(a0 + r), vb));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(_mm256_loadu_pd(a1 + r), vb));
#endif
            }
            double d0 = fs_hsum256_pd(s0), d1 = fs_hsum256_pd(s1);
            for (; r < len; r++) { const double xb = b0[r]; d0 += a0[r] * xb; d1 += a1[r] * xb; }
            C[(size_t)j * ldc + i + 0] += d0; C[(size_t)j * ldc + i + 1] += d1;
        }
        i += 2;
    }
    if (i < m) {
        const double *a0 = aptrs[i] + lo;
        int j = SYM_UPPER ? i : 0;
        for (; j + 2 < k; j += 3) {
            const double *b0 = bptrs[j + 0] + lo, *b1 = bptrs[j + 1] + lo, *b2 = bptrs[j + 2] + lo;
            __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd();
            int r = 0;
            for (; r + 3 < len; r += 4) {
                const __m256d va = _mm256_loadu_pd(a0 + r);
#ifdef __FMA__
                s0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b0 + r), s0);
                s1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b1 + r), s1);
                s2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b2 + r), s2);
#else
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(va, _mm256_loadu_pd(b0 + r)));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(va, _mm256_loadu_pd(b1 + r)));
                s2 = _mm256_add_pd(s2, _mm256_mul_pd(va, _mm256_loadu_pd(b2 + r)));
#endif
            }
            double d0 = fs_hsum256_pd(s0), d1 = fs_hsum256_pd(s1), d2 = fs_hsum256_pd(s2);
            for (; r < len; r++) { const double xa = a0[r]; d0 += xa * b0[r]; d1 += xa * b1[r]; d2 += xa * b2[r]; }
            C[(size_t)(j + 0) * ldc + i] += d0; C[(size_t)(j + 1) * ldc + i] += d1; C[(size_t)(j + 2) * ldc + i] += d2;
        }
        for (; j < k; j++) {
            const double *b0 = bptrs[j] + lo;
            __m256d s0 = _mm256_setzero_pd();
            int r = 0;
            for (; r + 3 < len; r += 4) {
#ifdef __FMA__
                s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + r), _mm256_loadu_pd(b0 + r), s0);
#else
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_loadu_pd(a0 + r), _mm256_loadu_pd(b0 + r)));
#endif
            }
            double d = fs_hsum256_pd(s0);
            for (; r < len; r++) d += a0[r] * b0[r];
            C[(size_t)j * ldc + i] += d;
        }
    }
}

template <bool SYM_UPPER = false>
static inline void slab_tn_accum(const double *A, int lda, int m,
                                 const double *B, int ldb, int k,
                                 int lo, int hi, double *C, int ldc)
{
    if (hi <= lo || m <= 0 || k <= 0) return;
    const double *astk[128], *bstk[128];
    std::vector<const double *> av, bv;
    const double **ap = astk, **bp = bstk;
    if (m > 128) { av.resize((size_t)m); ap = av.data(); }
    if (k > 128) { bv.resize((size_t)k); bp = bv.data(); }
    for (int i = 0; i < m; i++) ap[i] = A + (size_t)i * lda;
    for (int j = 0; j < k; j++) bp[j] = B + (size_t)j * ldb;
    slab_tn_ptrs_accum<SYM_UPPER>(ap, m, bp, k, lo, hi, C, ldc);
}

// L1-packed, cache-line-unrolled (r += 8) AVX2+FMA linear combination micro-kernel:
//   Y[lo:hi, j0:j0+JB] = (ADD ? Y : (INIT_P ? P_src*scale : 0)) + pack[0:kb]^T * cb
// PACK_BLK=64, PACK_STRIDE=72 doubles (576 B = 9 cache lines -> 64B-aligned, zero L1d set conflicts!).
// JB=6, r+=8 uses 12 accs + 2 A regs + 1 broadcast = 15 YMM regs (zero spills, 100% FMA-bound!).
static constexpr int NN_PACK_BLK = 64;
static constexpr int NN_PACK_STRIDE = 72;

template <bool ADD, bool NT_STORE, bool ACC_NRM, bool INIT_P, int JB, bool P_LOCAL = false>
static inline void slab_nn_packed_jb(int lo, int len,
                                     const double *pack, int kb, const double *cb,
                                     double *Y, int ldy, int j0, double *y_nrm2,
                                     const double *Psrc = nullptr, int ldp = 0,
                                     const int *p_col = nullptr, const double *p_scale = nullptr,
                                     bool add_when_nop = false)
{
    double *yp[JB];
    __m256d nrmv[JB];
    const double *pp[JB];
    __m256d psv[JB];
    bool use_p[JB];
    bool use_add_u[JB];
    for (int u = 0; u < JB; u++) {
        yp[u] = Y + (size_t)(j0 + u) * ldy + lo;
        if constexpr (ACC_NRM) nrmv[u] = _mm256_setzero_pd();
        if constexpr (INIT_P) {
            const int pc = p_col ? p_col[j0 + u] : -1;
            use_p[u] = (pc >= 0 && Psrc != nullptr);
            use_add_u[u] = (!use_p[u] && add_when_nop);
            pp[u] = use_p[u] ? (Psrc + (size_t)pc * ldp + (P_LOCAL ? 0 : lo)) : nullptr;
            psv[u] = use_p[u] ? _mm256_set1_pd(p_scale[j0 + u]) : _mm256_setzero_pd();
        }
    }
    int r = 0;
    for (; r + 7 < len; r += 8) {
        __m256d v0[JB], v1[JB];
        for (int u = 0; u < JB; u++) {
            if constexpr (ADD) {
                v0[u] = _mm256_loadu_pd(yp[u] + r);
                v1[u] = _mm256_loadu_pd(yp[u] + r + 4);
            } else if constexpr (INIT_P) {
                if (use_p[u]) {
                    v0[u] = _mm256_mul_pd(_mm256_loadu_pd(pp[u] + r), psv[u]);
                    v1[u] = _mm256_mul_pd(_mm256_loadu_pd(pp[u] + r + 4), psv[u]);
                } else if (use_add_u[u]) {
                    v0[u] = _mm256_loadu_pd(yp[u] + r);
                    v1[u] = _mm256_loadu_pd(yp[u] + r + 4);
                } else {
                    v0[u] = _mm256_setzero_pd();
                    v1[u] = _mm256_setzero_pd();
                }
            } else {
                v0[u] = _mm256_setzero_pd();
                v1[u] = _mm256_setzero_pd();
            }
        }
        const double *pc = pack + r;
        const double *cc = cb;
        for (int c = 0; c < kb; c++, pc += NN_PACK_STRIDE, cc += JB) {
            const __m256d a0 = _mm256_load_pd(pc);
            const __m256d a1 = _mm256_load_pd(pc + 4);
            for (int u = 0; u < JB; u++) {
                const __m256d b = _mm256_set1_pd(cc[u]);
#ifdef __FMA__
                v0[u] = _mm256_fmadd_pd(a0, b, v0[u]);
                v1[u] = _mm256_fmadd_pd(a1, b, v1[u]);
#else
                v0[u] = _mm256_add_pd(v0[u], _mm256_mul_pd(a0, b));
                v1[u] = _mm256_add_pd(v1[u], _mm256_mul_pd(a1, b));
#endif
            }
        }
        for (int u = 0; u < JB; u++) {
            if constexpr (NT_STORE && !ADD) {
                _mm256_stream_pd(yp[u] + r, v0[u]);
                _mm256_stream_pd(yp[u] + r + 4, v1[u]);
            } else {
                _mm256_storeu_pd(yp[u] + r, v0[u]);
                _mm256_storeu_pd(yp[u] + r + 4, v1[u]);
            }
            if constexpr (ACC_NRM) {
#ifdef __FMA__
                nrmv[u] = _mm256_fmadd_pd(v0[u], v0[u], nrmv[u]);
                nrmv[u] = _mm256_fmadd_pd(v1[u], v1[u], nrmv[u]);
#else
                nrmv[u] = _mm256_add_pd(nrmv[u], _mm256_mul_pd(v0[u], v0[u]));
                nrmv[u] = _mm256_add_pd(nrmv[u], _mm256_mul_pd(v1[u], v1[u]));
#endif
            }
        }
    }
    if (r + 3 < len) {
        __m256d v0[JB];
        for (int u = 0; u < JB; u++) {
            if constexpr (ADD) v0[u] = _mm256_loadu_pd(yp[u] + r);
            else if constexpr (INIT_P) {
                if (use_p[u]) v0[u] = _mm256_mul_pd(_mm256_loadu_pd(pp[u] + r), psv[u]);
                else if (use_add_u[u]) v0[u] = _mm256_loadu_pd(yp[u] + r);
                else v0[u] = _mm256_setzero_pd();
            } else v0[u] = _mm256_setzero_pd();
        }
        const double *pc = pack + r;
        const double *cc = cb;
        for (int c = 0; c < kb; c++, pc += NN_PACK_STRIDE, cc += JB) {
            const __m256d a0 = _mm256_load_pd(pc);
            for (int u = 0; u < JB; u++) {
                const __m256d b = _mm256_set1_pd(cc[u]);
#ifdef __FMA__
                v0[u] = _mm256_fmadd_pd(a0, b, v0[u]);
#else
                v0[u] = _mm256_add_pd(v0[u], _mm256_mul_pd(a0, b));
#endif
            }
        }
        for (int u = 0; u < JB; u++) {
            if constexpr (NT_STORE && !ADD) _mm256_stream_pd(yp[u] + r, v0[u]);
            else _mm256_storeu_pd(yp[u] + r, v0[u]);
            if constexpr (ACC_NRM) {
#ifdef __FMA__
                nrmv[u] = _mm256_fmadd_pd(v0[u], v0[u], nrmv[u]);
#else
                nrmv[u] = _mm256_add_pd(nrmv[u], _mm256_mul_pd(v0[u], v0[u]));
#endif
            }
        }
        r += 4;
    }
    if constexpr (ACC_NRM) {
        for (int u = 0; u < JB; u++) y_nrm2[j0 + u] += fs_hsum256_pd(nrmv[u]);
    }
    for (; r < len; r++) {
        double s[JB];
        for (int u = 0; u < JB; u++) {
            if constexpr (ADD) s[u] = yp[u][r];
            else if constexpr (INIT_P) s[u] = use_p[u] ? (pp[u][r] * p_scale[j0 + u]) : (use_add_u[u] ? yp[u][r] : 0.0);
            else s[u] = 0.0;
        }
        const double *pc = pack + r;
        const double *cc = cb;
        for (int c = 0; c < kb; c++, pc += NN_PACK_STRIDE, cc += JB) {
            const double a = *pc;
            for (int u = 0; u < JB; u++) s[u] += a * cc[u];
        }
        for (int u = 0; u < JB; u++) {
            yp[u][r] = s[u];
            if constexpr (ACC_NRM) y_nrm2[j0 + u] += s[u] * s[u];
        }
    }
}

// Pack `kb` input columns (at row offset `lo`, length `len <= 64`) into 64B-aligned L1 buffer
static inline void slab_pack_cols(const double *const *aptrs, int k0, int kb, int lo, int len, double *pack)
{
    for (int c = 0; c < kb; c++) {
        const double *src = aptrs[k0 + c] + lo;
        double *dst = pack + (size_t)c * NN_PACK_STRIDE;
        int r = 0;
        for (; r + 7 < len; r += 8) {
            _mm256_store_pd(dst + r, _mm256_loadu_pd(src + r));
            _mm256_store_pd(dst + r + 4, _mm256_loadu_pd(src + r + 4));
        }
        for (; r < len; r++) dst[r] = src[r];
    }
}

// Multiply already-packed slab `pack[kb x len]` by coefficient matrix `C` (row-stride `k_tot`, starting at row `k0`):
//   Y[lo:lo+len, 0:ny] = (ADD ? Y : (INIT_P ? ... : 0)) + pack * C[k0:k0+kb, 0:ny]
template <bool ADD, bool NT_STORE = false, bool ACC_NRM = false, bool INIT_P = false, bool P_LOCAL = false>
static void slab_nn_from_pack(int lo, int len, const double *pack, int k0, int kb,
                              const double *C, int ldc, int ny, double *Y, int ldy,
                              double *y_nrm2 = nullptr,
                              const double *Psrc = nullptr, int ldp = 0,
                              const int *p_col = nullptr, const double *p_scale = nullptr,
                              bool add_when_nop = false)
{
    alignas(64) double cb[NN_K_TILE * 6];
    int j = 0;
    if constexpr (!ACC_NRM) {
        for (; j + 5 < ny; j += 6) {
            for (int c = 0; c < kb; c++) {
                double *d = cb + (size_t)c * 6;
                const int rc = k0 + c;
                d[0] = C[(size_t)(j + 0) * ldc + rc]; d[1] = C[(size_t)(j + 1) * ldc + rc];
                d[2] = C[(size_t)(j + 2) * ldc + rc]; d[3] = C[(size_t)(j + 3) * ldc + rc];
                d[4] = C[(size_t)(j + 4) * ldc + rc]; d[5] = C[(size_t)(j + 5) * ldc + rc];
            }
            slab_nn_packed_jb<ADD, NT_STORE, false, INIT_P, 6, P_LOCAL>(lo, len, pack, kb, cb, Y, ldy, j, nullptr, Psrc, ldp, p_col, p_scale, add_when_nop);
        }
    }
    for (; j + 3 < ny; j += 4) {
        for (int c = 0; c < kb; c++) {
            double *d = cb + (size_t)c * 4;
            const int rc = k0 + c;
            d[0] = C[(size_t)(j + 0) * ldc + rc]; d[1] = C[(size_t)(j + 1) * ldc + rc];
            d[2] = C[(size_t)(j + 2) * ldc + rc]; d[3] = C[(size_t)(j + 3) * ldc + rc];
        }
        slab_nn_packed_jb<ADD, NT_STORE, ACC_NRM, INIT_P, 4, P_LOCAL>(lo, len, pack, kb, cb, Y, ldy, j, y_nrm2, Psrc, ldp, p_col, p_scale, add_when_nop);
    }
    if (j + 1 < ny) {
        for (int c = 0; c < kb; c++) {
            double *d = cb + (size_t)c * 2;
            const int rc = k0 + c;
            d[0] = C[(size_t)(j + 0) * ldc + rc]; d[1] = C[(size_t)(j + 1) * ldc + rc];
        }
        slab_nn_packed_jb<ADD, NT_STORE, ACC_NRM, INIT_P, 2, P_LOCAL>(lo, len, pack, kb, cb, Y, ldy, j, y_nrm2, Psrc, ldp, p_col, p_scale, add_when_nop);
        j += 2;
    }
    if (j < ny) {
        for (int c = 0; c < kb; c++) cb[c] = C[(size_t)j * ldc + (k0 + c)];
        slab_nn_packed_jb<ADD, NT_STORE, ACC_NRM, INIT_P, 1, P_LOCAL>(lo, len, pack, kb, cb, Y, ldy, j, y_nrm2, Psrc, ldp, p_col, p_scale, add_when_nop);
    }
}

// Compute Y[lo:hi, :] = (ADD ? Y[lo:hi, :] : 0) + X[:,x_idx]*Cx + W*Cw + P*Cp using L1-packed r+=8 kernel!
template <bool ADD, bool ACC_NRM = false>
static void slab_nn_3(int lo, int hi,
                      const double *X, int ldx, int nx, const double *Cx, const int *x_idx,
                      const double *W, int ldw, int nw, const double *Cw,
                      const double *P, int ldp, int np, const double *Cp,
                      double *Y, int ldy, int ny, double *y_nrm2 = nullptr)
{
    const int len = hi - lo;
    const int k_tot = nx + nw + np;
    if (len <= 0 || ny <= 0) return;
    if (k_tot == 0) {
        if constexpr (!ADD) {
            for (int j = 0; j < ny; j++) std::memset(Y + (size_t)j * ldy + lo, 0, (size_t)len * sizeof(double));
        } else if constexpr (ACC_NRM) {
            for (int j = 0; j < ny; j++) {
                const double *yp = Y + (size_t)j * ldy + lo;
                double s = 0.0;
                for (int r = 0; r < len; r++) s += yp[r] * yp[r];
                y_nrm2[j] += s;
            }
        }
        return;
    }
    const double *astk[192];
    std::vector<const double *> av;
    const double **ap = astk;
    if (k_tot > 192) { av.resize((size_t)k_tot); ap = av.data(); }
    int pos = 0;
    for (int c = 0; c < nx; c++) ap[pos++] = X + (size_t)(x_idx ? x_idx[c] : c) * ldx;
    for (int c = 0; c < nw; c++) ap[pos++] = W + (size_t)c * ldw;
    for (int c = 0; c < np; c++) ap[pos++] = P + (size_t)c * ldp;

    // Fast path when single input block (no coef stacking needed!)
    const bool single_x = (nw == 0 && np == 0);
    const bool single_w = (nx == 0 && np == 0);
    const bool single_p = (nx == 0 && nw == 0);
    const double *Cuse = single_x ? Cx : (single_w ? Cw : (single_p ? Cp : nullptr));
    std::vector<double> Cstack;
    double cstk[192 * 64];
    if (!Cuse) {
        double *Cd = cstk;
        if ((size_t)k_tot * (size_t)ny > 192u * 64u) {
            Cstack.resize((size_t)k_tot * (size_t)ny);
            Cd = Cstack.data();
        }
        for (int j = 0; j < ny; j++) {
            double *dst = Cd + (size_t)j * k_tot;
            if (nx) std::memcpy(dst, Cx + (size_t)j * nx, (size_t)nx * sizeof(double));
            if (nw) std::memcpy(dst + nx, Cw + (size_t)j * nw, (size_t)nw * sizeof(double));
            if (np) std::memcpy(dst + nx + nw, Cp + (size_t)j * np, (size_t)np * sizeof(double));
        }
        Cuse = Cd;
    }

    alignas(64) double pack[NN_K_TILE * NN_PACK_STRIDE];
    for (int k0 = 0; k0 < k_tot; k0 += NN_K_TILE) {
        const int kb = std::min(NN_K_TILE, k_tot - k0);
        const bool first_k = (k0 == 0);
        const bool last_k = (k0 + kb >= k_tot);
        slab_pack_cols(ap, k0, kb, lo, len, pack);
        if (first_k && !ADD) {
            if (last_k) slab_nn_from_pack<false, false, ACC_NRM>(lo, len, pack, k0, kb, Cuse, k_tot, ny, Y, ldy, y_nrm2);
            else        slab_nn_from_pack<false, false, false>(lo, len, pack, k0, kb, Cuse, k_tot, ny, Y, ldy);
        } else {
            if (last_k) slab_nn_from_pack<true, false, ACC_NRM>(lo, len, pack, k0, kb, Cuse, k_tot, ny, Y, ldy, y_nrm2);
            else        slab_nn_from_pack<true, false, false>(lo, len, pack, k0, kb, Cuse, k_tot, ny, Y, ldy);
        }
    }
}
#endif

// The threads for n rows: one per 512, one alone below 2048.
static inline int row_teams(int n) { return n >= 2048 ? std::max(1, std::min(fsspin::threads(), n / 512)) : 1; }

// f(t, lo, hi) on the team, over n rows split at multiples of 8.
template <typename F>
static void par_rows(int n, F f)
{
    const int T = row_teams(n);
    if (T <= 1) { f(0, 0, n); return; }
    auto work = [&](int t) {
        int lo, hi;
        split_range_al8(n, t, T, lo, hi);
        if (hi > lo) f(t, lo, hi);
    };
    fsspin::pfor(T, work);
}

// The len sums that f(lo, hi, sums) makes over n rows: each thread its own from zero, added in the order of the threads.
template <typename F>
static std::vector<double> par_rows_sum(int n, size_t len, F f)
{
    const int T = row_teams(n);
    std::vector<double> loc((size_t)T * len, 0.0);
    par_rows(n, [&](int t, int lo, int hi) { f(lo, hi, loc.data() + (size_t)t * len); });
    for (int t = 1; t < T; t++)
        for (size_t i = 0; i < len; i++) loc[i] += loc[(size_t)t * len + i];
    return loc;
}

// Tall-skinny C = A^T * B  (A: n x m, B: n x k -> C: m x k, column-major, arbitrary lda/ldb)
template <typename MatA, typename MatB>
static void gemm_tn(const MatA &A, const MatB &B, Eigen::MatrixXd &C)
{
    const int n = (int)A.rows(), m = (int)A.cols(), k = (int)B.cols();
    const int lda = (int)A.outerStride(), ldb = (int)B.outerStride();
    C.resize(m, k);
    if (m == 0 || k == 0) return;
    if (n == 0) { C.setZero(); return; }
#ifdef __AVX__
    const bool blocks = n >= 64;
#else
    const bool blocks = row_teams(n) > 1;
#endif
    if (blocks) {
        const std::vector<double> sum = par_rows_sum(n, (size_t)m * (size_t)k, [&](int lo, int hi, double *Cp) {
#ifdef __AVX__
            const int BLK = 128;
            for (int r0 = lo; r0 < hi; r0 += BLK)
                slab_tn_accum(A.data(), lda, m, B.data(), ldb, k, r0, std::min(hi, r0 + BLK), Cp, m);
#else
            Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Am(A.data() + lo, hi - lo, m, Eigen::OuterStride<>(lda));
            Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Bm(B.data() + lo, hi - lo, k, Eigen::OuterStride<>(ldb));
            Eigen::Map<Eigen::MatrixXd> Cm(Cp, m, k);
            Cm.noalias() = Am.transpose() * Bm;
#endif
        });
        std::memcpy(C.data(), sum.data(), (size_t)m * (size_t)k * sizeof(double));
        return;
    }
    Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Am(A.data(), n, m, Eigen::OuterStride<>(lda));
    Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Bm(B.data(), n, k, Eigen::OuterStride<>(ldb));
    C.noalias() = Am.transpose() * Bm;
}

// Tall-skinny C = alpha * A * B + beta * C with beta 0 or 1  (A: n x k, B: k x m -> C: n x m, arbitrary lda/ldc)
static inline void gemm_nn_raw(int n, int m, int k, double alpha,
                               const double *Ap, int lda, const double *Bp, int ldb,
                               double beta, double *Cp, int ldc)
{
    if (n == 0 || m == 0) return;
    if (k == 0) {
        if (beta == 0.0) {
            for (int c = 0; c < m; c++) std::memset(Cp + (size_t)c * ldc, 0, (size_t)n * sizeof(double));
        }
        return;
    }
#ifdef __AVX__
    if (n >= 64) {
        Eigen::MatrixXd Bs;
        const double *Buse = Bp;
        if (alpha != 1.0 || ldb != k) {
            Bs.resize(k, m);
            for (int j = 0; j < m; j++)
                for (int c = 0; c < k; c++) Bs(c, j) = alpha * Bp[(size_t)j * ldb + c];
            Buse = Bs.data();
        }
        par_rows(n, [&](int, int lo, int hi) {
            const int BLK = NN_PACK_BLK;
            for (int r0 = lo; r0 < hi; r0 += BLK) {
                const int r1 = std::min(hi, r0 + BLK);
                if (beta == 0.0) slab_nn_3<false>(r0, r1, Ap, lda, k, Buse, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0, nullptr, Cp, ldc, m);
                else             slab_nn_3<true>(r0, r1, Ap, lda, k, Buse, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0, nullptr, Cp, ldc, m);
            }
        });
        return;
    }
#endif
    par_rows(n, [&](int, int lo, int hi) {
        const int len = hi - lo;
        Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Am(Ap + lo, len, k, Eigen::OuterStride<>(lda));
        Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Bm(Bp, k, m, Eigen::OuterStride<>(ldb));
        Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> Cm(Cp + lo, len, m, Eigen::OuterStride<>(ldc));
        if (beta == 0.0) Cm.noalias() = alpha * (Am * Bm);
        else Cm.noalias() += alpha * (Am * Bm);
    });
}

template <typename MatA, typename MatC>
static inline void gemm_nn(const MatA &A, const Eigen::MatrixXd &B, MatC &C,
                           double alpha = 1.0, double beta = 0.0)
{
    if (beta == 0.0) C.resize((int)A.rows(), (int)B.cols());
    gemm_nn_raw((int)A.rows(), (int)B.cols(), (int)A.cols(), alpha,
                A.data(), (int)A.outerStride(), B.data(), (int)B.rows(), beta, C.data(), (int)C.outerStride());
}

template <typename T> struct NoDed { using type = T; };
template <typename T> using NoDedT = typename NoDed<T>::type;

// Fused L2-blocked linear combination: Y = (ADD ? Y : 0) + A[:,a_idx]*Ca + B*Cb + C*Cc
template <bool ADD, typename Mat>
static void fused_comb3(const NoDedT<Mat> *A, const Eigen::MatrixXd *Ca,
                        const NoDedT<Mat> *B, const Eigen::MatrixXd *Cb,
                        const NoDedT<Mat> *C, const Eigen::MatrixXd *Cc,
                        Mat &Y, int n, int ny, const int *a_idx = nullptr, int na_override = -1)
{
    if (!ADD) Y.resize(n, ny);
    if (n == 0 || ny == 0) return;
    const int na = (A && Ca && (na_override >= 0 ? na_override : (int)A->cols()) > 0)
                       ? (na_override >= 0 ? na_override : (int)A->cols()) : 0;
    const int nb = (B && Cb && B->cols() > 0) ? (int)B->cols() : 0;
    const int nc = (C && Cc && C->cols() > 0) ? (int)C->cols() : 0;
#ifdef __AVX__
    const double *Ap = na ? A->data() : nullptr, *Cap = na ? Ca->data() : nullptr;
    const int lda = na ? (int)A->outerStride() : 0;
    const double *Bp = nb ? B->data() : nullptr, *Cbp = nb ? Cb->data() : nullptr;
    const int ldb = nb ? (int)B->outerStride() : 0;
    const double *Cp = nc ? C->data() : nullptr, *Ccp = nc ? Cc->data() : nullptr;
    const int ldc = nc ? (int)C->outerStride() : 0;
    double *Yp = Y.data();
    const int ldy = (int)Y.outerStride();
    par_rows(n, [&](int, int lo, int hi) {
        const int BLK = NN_PACK_BLK;
        for (int r0 = lo; r0 < hi; r0 += BLK)
            slab_nn_3<ADD>(r0, std::min(hi, r0 + BLK), Ap, lda, na, Cap, a_idx, Bp, ldb, nb, Cbp, Cp, ldc, nc, Ccp, Yp, ldy, ny);
    });
#else
    bool first = !ADD;
    if (na) {
        if (a_idx) {
            Mat Asub(n, na);
            for (int c = 0; c < na; c++) std::memcpy(mat_col(Asub, c), mat_col(*A, a_idx[c]), (size_t)n * sizeof(double));
            gemm_nn(Asub, *Ca, Y, 1.0, first ? 0.0 : 1.0);
        } else {
            gemm_nn(*A, *Ca, Y, 1.0, first ? 0.0 : 1.0);
        }
        first = false;
    }
    if (nb) { gemm_nn(*B, *Cb, Y, 1.0, first ? 0.0 : 1.0); first = false; }
    if (nc) { gemm_nn(*C, *Cc, Y, 1.0, first ? 0.0 : 1.0); first = false; }
    if (first) Y.setZero();
#endif
}

// Fused L1-packed dual RR update exploiting Xn[:,c] = X*CX_x[:,c] + p_scale[c]*Pn[:,p_col[c]]!
// Supports implicit [W_orth, P_orth]: optional p_cols_in subset of P, L1 wp_tile (zero RFO + full JB=6 nop_cols), plus L1-fused Pn += X*Cx_p!
template <typename Mat>
static void fused_rr_update_pair(const Mat &X, const Eigen::MatrixXd &CX_x,
                                 const NoDedT<Mat> *W, const Eigen::MatrixXd *CX_w, const Eigen::MatrixXd *Cw,
                                 const NoDedT<Mat> *P, const Eigen::MatrixXd *CX_p, const Eigen::MatrixXd *Cp,
                                 Mat &Xn, NoDedT<Mat> *Pn, int n_valid_p,
                                 const int *p_col = nullptr, const double *p_scale = nullptr,
                                 const int *p_cols_in = nullptr, int np_in = -1,
                                 const Eigen::MatrixXd *Cx_p = nullptr, bool nt_store_xn = false, bool nt_store_pn = false)
{
    const int n = (int)X.rows(), nx = (int)X.cols(), ny = (int)CX_x.cols();
    const int nw = (W && W->cols() > 0) ? (int)W->cols() : 0;
    const int np = (P && P->cols() > 0) ? ((np_in >= 0) ? np_in : (int)P->cols()) : 0;
    Xn.resize(n, ny);
    if (Pn && n_valid_p > 0) Pn->resize(n, n_valid_p);
#ifdef __AVX__
    static constexpr int WP_TILE_MAX = 32;
    const double *Xp = X.data(), *Cxx = CX_x.data();
    const int ldx = (int)X.outerStride();
    const double *Wp = nw ? W->data() : nullptr, *Cxw = (nw && CX_w) ? CX_w->data() : nullptr, *Cwp = (nw && Cw) ? Cw->data() : nullptr;
    const int ldw = nw ? (int)W->outerStride() : 0;
    const double *Pp = np ? P->data() : nullptr, *Cxp = (np && CX_p) ? CX_p->data() : nullptr, *Cpp = (np && Cp) ? Cp->data() : nullptr;
    const int ldp = np ? (int)P->outerStride() : 0;
    double *Xnp = Xn.data();
    const int ldxn = (int)Xn.outerStride();
    double *Pnp = (Pn && n_valid_p > 0) ? Pn->data() : nullptr;
    const int ldpn = (Pn && n_valid_p > 0) ? (int)Pn->outerStride() : 0;
    const int k_wp = nw + np;
    const bool reuse_p = (Pnp != nullptr && p_col != nullptr && p_scale != nullptr && k_wp > 0);
    const double *Cxp_x = (reuse_p && Cx_p && Cx_p->rows() == nx && Cx_p->cols() == n_valid_p) ? Cx_p->data() : nullptr;
    std::vector<int> nop_cols, tile_col;
    std::vector<double> tile_scale;
    Eigen::MatrixXd C_wp_p, C_wp_nop, C_wp_all;
    // Column c of the coefficients of W over the same of P; no matrix: zeros
    auto stack = [&](double *dst, const double *cw, const double *cp, int c) {
        if (nw && cw) std::memcpy(dst, cw + (size_t)c * nw, (size_t)nw * sizeof(double));
        else if (nw)  std::memset(dst, 0, (size_t)nw * sizeof(double));
        if (np && cp) std::memcpy(dst + nw, cp + (size_t)c * np, (size_t)np * sizeof(double));
        else if (np)  std::memset(dst + nw, 0, (size_t)np * sizeof(double));
    };
    bool use_wp_tile = false;
    int m_wp = 0;
    if (k_wp > 0) {
        if (reuse_p) {
            for (int c = 0; c < ny; c++) if (p_col[c] < 0) nop_cols.push_back(c);
            m_wp = n_valid_p + (int)nop_cols.size();
            use_wp_tile = (m_wp <= WP_TILE_MAX);
            if (use_wp_tile) {
                C_wp_all.resize(k_wp, m_wp);
                for (int j = 0; j < n_valid_p; j++) stack(C_wp_all.col(j).data(), Cwp, Cpp, j);
                for (size_t q = 0; q < nop_cols.size(); q++) stack(C_wp_all.col(n_valid_p + (int)q).data(), Cxw, Cxp, nop_cols[q]);
                tile_col.resize((size_t)ny);
                tile_scale.resize((size_t)ny);
                int q_nop = 0;
                for (int c = 0; c < ny; c++) {
                    if (p_col[c] >= 0) {
                        tile_col[(size_t)c] = p_col[c];
                        tile_scale[(size_t)c] = p_scale[c];
                    } else {
                        tile_col[(size_t)c] = n_valid_p + q_nop++;
                        tile_scale[(size_t)c] = 1.0;
                    }
                }
            } else {
                C_wp_p.resize(k_wp, n_valid_p);
                for (int j = 0; j < n_valid_p; j++) stack(C_wp_p.col(j).data(), Cwp, Cpp, j);
                if (!nop_cols.empty()) {
                    C_wp_nop.resize(k_wp, (int)nop_cols.size());
                    for (size_t q = 0; q < nop_cols.size(); q++) stack(C_wp_nop.col((int)q).data(), Cxw, Cxp, nop_cols[q]);
                }
            }
        } else {
            C_wp_nop.resize(k_wp, ny);
            for (int c = 0; c < ny; c++) stack(C_wp_nop.col(c).data(), Cxw, Cxp, c);
        }
    }
    std::vector<const double *> x_ptrs((size_t)nx), wp_ptrs((size_t)k_wp);
    for (int c = 0; c < nx; c++) x_ptrs[(size_t)c] = Xp + (size_t)c * ldx;
    for (int c = 0; c < nw; c++) wp_ptrs[(size_t)c] = Wp + (size_t)c * ldw;
    for (int c = 0; c < np; c++) {
        const int pc = p_cols_in ? p_cols_in[c] : c;
        wp_ptrs[(size_t)(nw + c)] = Pp + (size_t)pc * ldp;
    }
    static const size_t nt_min_bytes = (size_t)(std::max(0.0, env_num("FS_MODAL_NT_MIN_MB", 48.0)) * (1024.0 * 1024.0));
    const size_t est_out_bytes = 3u * (size_t)n * (size_t)(ny + n_valid_p) * sizeof(double);
    const bool big_nt = (est_out_bytes >= nt_min_bytes);
    const bool use_nt_xn = nt_store_xn && reuse_p && (use_wp_tile || nop_cols.empty()) && nx <= NN_K_TILE &&
                           mat_aligned32(Xn) && big_nt;
    const bool use_nt_pn = nt_store_pn && use_wp_tile && Pnp != nullptr && mat_aligned32(*Pn) && big_nt;

    auto run_range = [&](int, int lo, int hi) {
        alignas(64) double pack[NN_K_TILE * NN_PACK_STRIDE];
        if (use_wp_tile) {
            alignas(64) double wp_tile[WP_TILE_MAX * NN_PACK_STRIDE];
            auto flush_ptile = [&](int r0, int len) {
                for (int j = 0; j < n_valid_p; j++) {
                    const double *src = wp_tile + (size_t)j * NN_PACK_STRIDE;
                    double *dst = Pnp + (size_t)j * ldpn + r0;
                    int r = 0;
                    if (use_nt_pn) {
                        for (; r + 7 < len; r += 8) {
                            _mm256_stream_pd(dst + r, _mm256_load_pd(src + r));
                            _mm256_stream_pd(dst + r + 4, _mm256_load_pd(src + r + 4));
                        }
                        if (r + 3 < len) {
                            _mm256_stream_pd(dst + r, _mm256_load_pd(src + r));
                            r += 4;
                        }
                    } else {
                        for (; r + 7 < len; r += 8) {
                            _mm256_storeu_pd(dst + r, _mm256_load_pd(src + r));
                            _mm256_storeu_pd(dst + r + 4, _mm256_load_pd(src + r + 4));
                        }
                        if (r + 3 < len) {
                            _mm256_storeu_pd(dst + r, _mm256_load_pd(src + r));
                            r += 4;
                        }
                    }
                    for (; r < len; r++) dst[r] = src[r];
                }
            };
            for (int r0 = lo; r0 < hi; r0 += NN_PACK_BLK) {
                const int len = std::min(hi, r0 + NN_PACK_BLK) - r0;
                // Stage 1: [W, P_sub] -> L1 wp_tile (both Pn and nop_cols at full JB=6!)
                for (int k0 = 0; k0 < k_wp; k0 += NN_K_TILE) {
                    const int kb = std::min(NN_K_TILE, k_wp - k0);
                    slab_pack_cols(wp_ptrs.data(), k0, kb, r0, len, pack);
                    if (k0 == 0) slab_nn_from_pack<false>(0, len, pack, k0, kb, C_wp_all.data(), k_wp, m_wp, wp_tile, NN_PACK_STRIDE);
                    else         slab_nn_from_pack<true>(0, len, pack, k0, kb, C_wp_all.data(), k_wp, m_wp, wp_tile, NN_PACK_STRIDE);
                }
                // Stage 2: optional L1 Pn += X*Cx_p, flush Pn, compute Xn = X*CX_x + scale*wp_tile
                if (nx <= NN_K_TILE) {
                    slab_pack_cols(x_ptrs.data(), 0, nx, r0, len, pack);
                    if (Cxp_x) {
                        slab_nn_from_pack<true>(0, len, pack, 0, nx, Cxp_x, nx, n_valid_p, wp_tile, NN_PACK_STRIDE);
                    }
                    flush_ptile(r0, len);
                    if (use_nt_xn) {
                        slab_nn_from_pack<false, true, false, true, true>(r0, len, pack, 0, nx, Cxx, nx, ny, Xnp, ldxn,
                                                                          nullptr, wp_tile, NN_PACK_STRIDE, tile_col.data(), tile_scale.data(), false);
                    } else {
                        slab_nn_from_pack<false, false, false, true, true>(r0, len, pack, 0, nx, Cxx, nx, ny, Xnp, ldxn,
                                                                           nullptr, wp_tile, NN_PACK_STRIDE, tile_col.data(), tile_scale.data(), false);
                    }
                } else {
                    if (Cxp_x) {
                        for (int k0 = 0; k0 < nx; k0 += NN_K_TILE) {
                            const int kb = std::min(NN_K_TILE, nx - k0);
                            slab_pack_cols(x_ptrs.data(), k0, kb, r0, len, pack);
                            slab_nn_from_pack<true>(0, len, pack, k0, kb, Cxp_x, nx, n_valid_p, wp_tile, NN_PACK_STRIDE);
                        }
                    }
                    flush_ptile(r0, len);
                    for (int k0 = 0; k0 < nx; k0 += NN_K_TILE) {
                        const int kb = std::min(NN_K_TILE, nx - k0);
                        slab_pack_cols(x_ptrs.data(), k0, kb, r0, len, pack);
                        if (k0 == 0) {
                            slab_nn_from_pack<false, false, false, true, true>(r0, len, pack, k0, kb, Cxx, nx, ny, Xnp, ldxn,
                                                                               nullptr, wp_tile, NN_PACK_STRIDE, tile_col.data(), tile_scale.data(), false);
                        } else {
                            slab_nn_from_pack<true>(r0, len, pack, k0, kb, Cxx, nx, ny, Xnp, ldxn);
                        }
                    }
                }
            }
            if (use_nt_xn || use_nt_pn) _mm_sfence();
            return;
        }
        for (int r0 = lo; r0 < hi; r0 += NN_PACK_BLK) {
            const int len = std::min(hi, r0 + NN_PACK_BLK) - r0;
            // Stage 1: [W, P_sub] -> Pn (and any pruned Xn cols) while [W, P_sub] is L1-packed!
            if (k_wp > 0) {
                for (int k0 = 0; k0 < k_wp; k0 += NN_K_TILE) {
                    const int kb = std::min(NN_K_TILE, k_wp - k0);
                    const bool add_k = (k0 > 0);
                    slab_pack_cols(wp_ptrs.data(), k0, kb, r0, len, pack);
                    if (reuse_p) {
                        if (!add_k) slab_nn_from_pack<false>(r0, len, pack, k0, kb, C_wp_p.data(), k_wp, n_valid_p, Pnp, ldpn);
                        else        slab_nn_from_pack<true>(r0, len, pack, k0, kb, C_wp_p.data(), k_wp, n_valid_p, Pnp, ldpn);
                        for (size_t q = 0; q < nop_cols.size(); q++) {
                            const int col = nop_cols[q];
                            const double *cq = C_wp_nop.col((int)q).data() + k0;
                            if (!add_k) slab_nn_packed_jb<false, false, false, false, 1>(r0, len, pack, kb, cq, Xnp, ldxn, col, nullptr);
                            else        slab_nn_packed_jb<true, false, false, false, 1>(r0, len, pack, kb, cq, Xnp, ldxn, col, nullptr);
                        }
                    } else {
                        if (!add_k) slab_nn_from_pack<false>(r0, len, pack, k0, kb, C_wp_nop.data(), k_wp, ny, Xnp, ldxn);
                        else        slab_nn_from_pack<true>(r0, len, pack, k0, kb, C_wp_nop.data(), k_wp, ny, Xnp, ldxn);
                    }
                }
            }
            // Stage 2: optional L1-fused Pn += X*Cx_p, then Xn = X*CX_x + (reuse_p ? p_scale*Pn : Xn)
            if (Cxp_x && nx <= NN_K_TILE) {
                slab_pack_cols(x_ptrs.data(), 0, nx, r0, len, pack);
                slab_nn_from_pack<true>(r0, len, pack, 0, nx, Cxp_x, nx, n_valid_p, Pnp, ldpn);
                if (use_nt_xn) {
                    slab_nn_from_pack<false, true, false, true>(r0, len, pack, 0, nx, Cxx, nx, ny, Xnp, ldxn,
                                                                nullptr, Pnp, ldpn, p_col, p_scale, false);
                } else {
                    slab_nn_from_pack<false, false, false, true>(r0, len, pack, 0, nx, Cxx, nx, ny, Xnp, ldxn,
                                                                 nullptr, Pnp, ldpn, p_col, p_scale, !nop_cols.empty());
                }
            } else {
                if (Cxp_x) {
                    for (int k0 = 0; k0 < nx; k0 += NN_K_TILE) {
                        const int kb = std::min(NN_K_TILE, nx - k0);
                        slab_pack_cols(x_ptrs.data(), k0, kb, r0, len, pack);
                        slab_nn_from_pack<true>(r0, len, pack, k0, kb, Cxp_x, nx, n_valid_p, Pnp, ldpn);
                    }
                }
                for (int k0 = 0; k0 < nx; k0 += NN_K_TILE) {
                    const int kb = std::min(NN_K_TILE, nx - k0);
                    slab_pack_cols(x_ptrs.data(), k0, kb, r0, len, pack);
                    if (k0 == 0) {
                        if (reuse_p) {
                            if (use_nt_xn) {
                                slab_nn_from_pack<false, true, false, true>(r0, len, pack, k0, kb, Cxx, nx, ny, Xnp, ldxn,
                                                                            nullptr, Pnp, ldpn, p_col, p_scale, false);
                            } else {
                                slab_nn_from_pack<false, false, false, true>(r0, len, pack, k0, kb, Cxx, nx, ny, Xnp, ldxn,
                                                                             nullptr, Pnp, ldpn, p_col, p_scale, !nop_cols.empty());
                            }
                        } else if (k_wp > 0) {
                            slab_nn_from_pack<true>(r0, len, pack, k0, kb, Cxx, nx, ny, Xnp, ldxn);
                        } else {
                            slab_nn_from_pack<false>(r0, len, pack, k0, kb, Cxx, nx, ny, Xnp, ldxn);
                        }
                    } else {
                        slab_nn_from_pack<true>(r0, len, pack, k0, kb, Cxx, nx, ny, Xnp, ldxn);
                    }
                }
            }
        }
        if (use_nt_xn) _mm_sfence();
    };
    par_rows(n, run_range);
#else
    (void)nt_store_xn; (void)nt_store_pn;
    Mat Psub;
    const Mat *Puse = P;
    if (np > 0 && p_cols_in) {
        Psub.resize(n, np);
        for (int c = 0; c < np; c++)
            std::memcpy(mat_col(Psub, c), mat_col(*P, p_cols_in[c]), (size_t)n * sizeof(double));
        Puse = &Psub;
    }
    const bool reuse_p = (Pn && n_valid_p > 0 && p_col && p_scale && (nw + np > 0));
    if (Pn && n_valid_p > 0) {
        bool first_p = true;
        if (nw && Cw) { gemm_nn(*W, *Cw, *Pn, 1.0, 0.0); first_p = false; }
        if (np && Cp) { gemm_nn(*Puse, *Cp, *Pn, 1.0, first_p ? 0.0 : 1.0); first_p = false; }
        if (Cx_p && Cx_p->rows() == nx && Cx_p->cols() == n_valid_p) {
            gemm_nn(X, *Cx_p, *Pn, 1.0, first_p ? 0.0 : 1.0);
            first_p = false;
        }
        if (first_p) Pn->setZero();
    }
    gemm_nn(X, CX_x, Xn, 1.0, 0.0);
    if (reuse_p) {
        for (int c = 0; c < ny; c++) {
            const int pc = p_col[c];
            if (pc >= 0) {
                double *dst = mat_col(Xn, c);
                const double *src = mat_col(*Pn, pc);
                const double sc = p_scale[c];
                for (int i = 0; i < n; i++) dst[i] += sc * src[i];
            } else {
                double *dst = mat_col(Xn, c);
                if (nw && CX_w) {
                    for (int k = 0; k < nw; k++) {
                        const double a = (*CX_w)(k, c);
                        const double *wk = mat_col(*W, k);
                        for (int i = 0; i < n; i++) dst[i] += a * wk[i];
                    }
                }
                if (np && CX_p) {
                    for (int k = 0; k < np; k++) {
                        const double a = (*CX_p)(k, c);
                        const double *pk = mat_col(*Puse, k);
                        for (int i = 0; i < n; i++) dst[i] += a * pk[i];
                    }
                }
            }
        }
    } else {
        if (nw && CX_w) gemm_nn(*W, *CX_w, Xn, 1.0, 1.0);
        if (np && CX_p) gemm_nn(*Puse, *CX_p, Xn, 1.0, 1.0);
    }
#endif
}

// The products of the new directions W with everything, in one pass over the rows:
//   A = [X, P_sub]^T [KW, MW],  C = W^T KW,  D = W^T MW   (C and D symmetric)
// All others are known: [X, P] came out of one orthonormal basis with known coefficients.
template <typename Mat>
static void fused_w_gram(const Mat &X, const Mat &W, const Mat &KW, const Mat &MW, const Mat &P, const int *pcols, int np,
                         Eigen::MatrixXd &A, Eigen::MatrixXd &C, Eigen::MatrixXd &D)
{
    const int n = (int)X.rows(), nx = (int)X.cols(), nw = (int)W.cols(), na = nx + np;
    A.setZero(na, 2 * nw); C.setZero(nw, nw); D.setZero(nw, nw);
    if (n == 0 || nw == 0) return;
#ifdef __AVX__
    std::vector<const double *> xp((size_t)na), w((size_t)nw), kmw((size_t)(2 * nw));
    for (int c = 0; c < nx; c++) xp[(size_t)c] = mat_col(X, c);
    for (int c = 0; c < np; c++) xp[(size_t)(nx + c)] = mat_col(P, pcols[c]);
    for (int c = 0; c < nw; c++) { w[(size_t)c] = mat_col(W, c); kmw[(size_t)c] = mat_col(KW, c); kmw[(size_t)(nw + c)] = mat_col(MW, c); }
    const size_t oC = (size_t)na * (size_t)(2 * nw), oD = oC + (size_t)nw * (size_t)nw, tot = oD + (size_t)nw * (size_t)nw;
    static const int blk = std::max(8, (int)env_num("FS_MODAL_GRAM_BLK", 64.0));
    auto slab = [&](int lo, int hi, double *u) {
        for (int r0 = lo; r0 < hi; r0 += blk) {
            const int r1 = std::min(hi, r0 + blk);
            slab_tn_ptrs_accum<false>(xp.data(), na, kmw.data(), 2 * nw, r0, r1, u, na);
            slab_tn_ptrs_accum<true>(w.data(), nw, kmw.data(), nw, r0, r1, u + oC, nw);
            slab_tn_ptrs_accum<true>(w.data(), nw, kmw.data() + nw, nw, r0, r1, u + oD, nw);
        }
    };
    const std::vector<double> loc = par_rows_sum(n, tot, slab);
    std::memcpy(A.data(), loc.data(), oC * sizeof(double));
    std::memcpy(C.data(), loc.data() + oC, (oD - oC) * sizeof(double));
    std::memcpy(D.data(), loc.data() + oD, (tot - oD) * sizeof(double));
    for (int i = 1; i < nw; i++)
        for (int j = 0; j < i; j++) { C(i, j) = C(j, i); D(i, j) = D(j, i); }
#else
    Eigen::MatrixXd t;
    gemm_tn(X, KW, t); A.topLeftCorner(nx, nw) = t;
    gemm_tn(X, MW, t); A.topRightCorner(nx, nw) = t;
    if (np > 0) {
        Mat Ps;
        Ps.resize(n, np);
        for (int c = 0; c < np; c++) std::memcpy(mat_col(Ps, c), mat_col(P, pcols[c]), (size_t)n * sizeof(double));
        gemm_tn(Ps, KW, t); A.bottomLeftCorner(np, nw) = t;
        gemm_tn(Ps, MW, t); A.bottomRightCorner(np, nw) = t;
    }
    gemm_tn(W, KW, C); gemm_tn(W, MW, D);
#endif
}

// Fused L2-blocked Rayleigh-Ritz Gram assembly: H_raw = [X, W, P]^T [KX, KW, KP] (unified 4x3, zero split remainders!)
template <typename Mat>
static void fused_rr_gram(const Mat &X, const Mat &KX,
                          const NoDedT<Mat> *W, const NoDedT<Mat> *KW,
                          const NoDedT<Mat> *P, const NoDedT<Mat> *KP,
                          Eigen::MatrixXd &H_raw)
{
    const int n = (int)X.rows(), nx = (int)X.cols();
    const int nw = (W && W->cols() > 0) ? (int)W->cols() : 0;
    const int np = (P && P->cols() > 0) ? (int)P->cols() : 0;
    const int ns = nx + nw + np;
    H_raw.resize(ns, ns);
    if (n == 0 || ns == 0) { H_raw.setZero(); return; }
#ifdef __AVX__
    std::vector<const double *> aptrs((size_t)ns), bptrs((size_t)ns);
    std::vector<int> blk_id((size_t)ns);
    int pos = 0;
    for (int c = 0; c < nx; c++, pos++) { aptrs[(size_t)pos] = mat_col(X, c);  bptrs[(size_t)pos] = mat_col(KX, c);  blk_id[(size_t)pos] = 0; }
    for (int c = 0; c < nw; c++, pos++) { aptrs[(size_t)pos] = mat_col(*W, c); bptrs[(size_t)pos] = mat_col(*KW, c); blk_id[(size_t)pos] = 1; }
    for (int c = 0; c < np; c++, pos++) { aptrs[(size_t)pos] = mat_col(*P, c); bptrs[(size_t)pos] = mat_col(*KP, c); blk_id[(size_t)pos] = 2; }

    auto mirror_diag_blocks = [&]() {
        auto mir = [&](int o, int sz) {
            for (int i = 1; i < sz; i++)
                for (int j = 0; j < i; j++) H_raw(o + i, o + j) = H_raw(o + j, o + i);
        };
        mir(0, nx);
        if (nw) mir(nx, nw);
        if (np) mir(nx + nw, np);
    };

    auto do_slab = [&](int lo, int hi, double *Hp) {
        const int BLK = 128;
        for (int r0 = lo; r0 < hi; r0 += BLK)
            slab_tn_ptrs_accum<false>(aptrs.data(), ns, bptrs.data(), ns, r0, std::min(hi, r0 + BLK), Hp, ns, blk_id.data());
    };
    const std::vector<double> loc = par_rows_sum(n, (size_t)ns * (size_t)ns, do_slab);
    std::memcpy(H_raw.data(), loc.data(), (size_t)ns * (size_t)ns * sizeof(double));
    mirror_diag_blocks();
#else
    Eigen::MatrixXd Btmp;
    gemm_tn(X, KX, Btmp); H_raw.topLeftCorner(nx, nx) = Btmp;
    if (nw) {
        gemm_tn(X, *KW, Btmp); H_raw.block(0, nx, nx, nw) = Btmp;
        gemm_tn(*W, KX, Btmp); H_raw.block(nx, 0, nw, nx) = Btmp;
        gemm_tn(*W, *KW, Btmp); H_raw.block(nx, nx, nw, nw) = Btmp;
    }
    if (np) {
        const int po = nx + nw;
        gemm_tn(X, *KP, Btmp); H_raw.block(0, po, nx, np) = Btmp;
        gemm_tn(*P, KX, Btmp); H_raw.block(po, 0, np, nx) = Btmp;
        if (nw) {
            gemm_tn(*W, *KP, Btmp); H_raw.block(nx, po, nw, np) = Btmp;
            gemm_tn(*P, *KW, Btmp); H_raw.block(po, nx, np, nw) = Btmp;
        }
        gemm_tn(*P, *KP, Btmp); H_raw.block(po, po, np, np) = Btmp;
    }
#endif
}

// Fused L2-blocked SVQB projection + Gram: C1 = U^T MV[:,v_cols], C2 = U2^T MV[:,v_cols], G = V[:,v_cols]^T MV[:,v_cols]
// Unified [U1, U2] 4x3 pass + upper-triangle-only symmetric Gram G (2x fewer flops on G!)
template <typename Mat>
static void fused_svqb_proj_gram(const Mat &V, const Mat &MV,
                                 const NoDedT<Mat> *U, const NoDedT<Mat> *U2,
                                 Eigen::MatrixXd *C1, Eigen::MatrixXd *C2, Eigen::MatrixXd *G,
                                 const int *v_cols = nullptr, int nv_cols = -1)
{
    const int n = (int)V.rows(), m = (nv_cols >= 0) ? nv_cols : (int)V.cols();
    const int nu1 = (U && C1) ? (int)U->cols() : 0;
    const int nu2 = (U2 && C2) ? (int)U2->cols() : 0;
    const int nu = nu1 + nu2;
    const int ng = G ? m : 0;
    if (C1) C1->resize(nu1, m);
    if (C2) C2->resize(nu2, m);
    if (G) G->resize(m, m);
    if (m == 0) return;
    if (n == 0) {
        if (C1) C1->setZero();
        if (C2) C2->setZero();
        if (G) G->setZero();
        return;
    }
#ifdef __AVX__
    if (nu + ng == 0) return;
    std::vector<const double *> uptrs((size_t)nu), vptrs((size_t)ng), mvptrs((size_t)m);
    for (int c = 0; c < nu1; c++) uptrs[(size_t)c] = mat_col(*U, c);
    for (int c = 0; c < nu2; c++) uptrs[(size_t)(nu1 + c)] = mat_col(*U2, c);
    for (int c = 0; c < m; c++) {
        const int vc = v_cols ? v_cols[c] : c;
        mvptrs[(size_t)c] = mat_col(MV, vc);
        if (ng) vptrs[(size_t)c] = mat_col(V, vc);
    }
    const size_t su = (size_t)nu * m, sg = (size_t)ng * m;
    const size_t stot = su + sg;
    auto do_slab = [&](int lo, int hi, double *buf) {
        double *pu = buf, *pg = buf + su;
        const int BLK = 128;
        for (int r0 = lo; r0 < hi; r0 += BLK) {
            const int r1 = std::min(hi, r0 + BLK);
            if (nu) slab_tn_ptrs_accum<false>(uptrs.data(), nu, mvptrs.data(), m, r0, r1, pu, nu);
            if (ng) slab_tn_ptrs_accum<true>(vptrs.data(), m, mvptrs.data(), m, r0, r1, pg, m);
        }
    };
    const std::vector<double> sums = par_rows_sum(n, stot, do_slab);
    const double *buf = sums.data();
    if (nu1) {
        for (int j = 0; j < m; j++)
            std::memcpy(C1->col(j).data(), buf + (size_t)j * nu, (size_t)nu1 * sizeof(double));
    }
    if (nu2) {
        for (int j = 0; j < m; j++)
            std::memcpy(C2->col(j).data(), buf + (size_t)j * nu + nu1, (size_t)nu2 * sizeof(double));
    }
    if (ng) {
        std::memcpy(G->data(), buf + su, sg * sizeof(double));
        for (int i = 1; i < m; i++)
            for (int j = 0; j < i; j++) (*G)(i, j) = (*G)(j, i);
    }
#else
    if (v_cols) {
        Mat Vs(n, m), MVs(n, m);
        for (int c = 0; c < m; c++) {
            std::memcpy(mat_col(Vs, c), mat_col(V, v_cols[c]), (size_t)n * sizeof(double));
            std::memcpy(mat_col(MVs, c), mat_col(MV, v_cols[c]), (size_t)n * sizeof(double));
        }
        if (nu1) gemm_tn(*U, MVs, *C1);
        if (nu2) gemm_tn(*U2, MVs, *C2);
        if (ng)  gemm_tn(Vs, MVs, *G);
    } else {
        if (nu1) gemm_tn(*U, MV, *C1);
        if (nu2) gemm_tn(*U2, MV, *C2);
        if (ng)  gemm_tn(V, MV, *G);
    }
#endif
}

// Fused L2-blocked dual symmetric Gram: G = X^T MX, H0 = X^T KX in ONE pass (upper triangle only -> 2x fewer flops!)
template <typename Mat>
static void fused_x_gram2(const Mat &X, const Mat &MX, const Mat &KX, Eigen::MatrixXd &G, Eigen::MatrixXd &H0)
{
    const int n = (int)X.rows(), m = (int)X.cols();
    G.resize(m, m); H0.resize(m, m);
    if (m == 0) return;
    if (n == 0) { G.setZero(); H0.setZero(); return; }
#ifdef __AVX__
    const double *Xp = X.data(), *MXp = MX.data(), *KXp = KX.data();
    const int ldx = (int)X.outerStride(), ldmx = (int)MX.outerStride(), ldkx = (int)KX.outerStride();
    const size_t sg = (size_t)m * m, stot = 2 * sg;
    auto do_slab = [&](int lo, int hi, double *buf) {
        const int BLK = 128;
        for (int r0 = lo; r0 < hi; r0 += BLK) {
            const int r1 = std::min(hi, r0 + BLK);
            slab_tn_accum<true>(Xp, ldx, m, MXp, ldmx, m, r0, r1, buf, m);
            slab_tn_accum<true>(Xp, ldx, m, KXp, ldkx, m, r0, r1, buf + sg, m);
        }
    };
    const std::vector<double> buf = par_rows_sum(n, stot, do_slab);
    std::memcpy(G.data(), buf.data(), sg * sizeof(double));
    std::memcpy(H0.data(), buf.data() + sg, sg * sizeof(double));
    for (int i = 1; i < m; i++)
        for (int j = 0; j < i; j++) {
            G(i, j) = G(j, i);
            H0(i, j) = H0(j, i);
        }
#else
    gemm_tn(X, MX, G);
    gemm_tn(X, KX, H0);
#endif
}

// Fused Pass 1 for preproject_W_against_X: C = A^T B AND b_nrm2[c] = ||B[:,c]||^2 in ONE L2-blocked pass!
template <typename Mat>
static void fused_tn_and_bnrm2(const Mat &A, const Mat &B, Eigen::MatrixXd &C, std::vector<double> &b_nrm2)
{
    const int n = (int)A.rows(), m = (int)A.cols(), k = (int)B.cols();
    const int lda = (int)A.outerStride(), ldb = (int)B.outerStride();
    C.resize(m, k);
    b_nrm2.assign((size_t)k, 0.0);
    if (m == 0 || k == 0) return;
    if (n == 0) { C.setZero(); return; }
#ifdef __AVX__
    const double *Ap = A.data(), *Bp = B.data();
    const size_t sc = (size_t)m * k, stot = sc + (size_t)k;
    auto do_slab = [&](int lo, int hi, double *buf) {
        double *cp = buf, *np = buf + sc;
        const int BLK = 128;
        for (int r0 = lo; r0 < hi; r0 += BLK) {
            const int r1 = std::min(hi, r0 + BLK);
            slab_tn_accum(Ap, lda, m, Bp, ldb, k, r0, r1, cp, m);
            for (int c = 0; c < k; c++) {
                const double *bp = Bp + (size_t)c * ldb;
                __m256d sv = _mm256_setzero_pd();
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const __m256d v = _mm256_loadu_pd(bp + r);
#ifdef __FMA__
                    sv = _mm256_fmadd_pd(v, v, sv);
#else
                    sv = _mm256_add_pd(sv, _mm256_mul_pd(v, v));
#endif
                }
                double s = fs_hsum256_pd(sv);
                for (; r < r1; r++) s += bp[r] * bp[r];
                np[c] += s;
            }
        }
    };
    const std::vector<double> buf = par_rows_sum(n, stot, do_slab);
    std::memcpy(C.data(), buf.data(), sc * sizeof(double));
    for (int c = 0; c < k; c++) b_nrm2[(size_t)c] = buf[sc + (size_t)c];
#else
    gemm_tn(A, B, C);
    for (int c = 0; c < k; c++) {
        const double *bp = mat_col(B, c);
        double s = 0.0;
        for (int i = 0; i < n; i++) s += bp[i] * bp[i];
        b_nrm2[(size_t)c] = s;
    }
#endif
}

// Fused Pass 2 for preproject_W_against_X: Y += A * B AND y_nrm2[c] = ||Y_new[:,c]||^2 in ONE pass!
template <typename Mat>
static void fused_nn_add_and_nrm2(const Mat &A, const Eigen::MatrixXd &B, Mat &Y, std::vector<double> &y_nrm2)
{
    const int n = (int)A.rows(), nx = (int)A.cols(), ny = (int)B.cols();
    y_nrm2.assign((size_t)ny, 0.0);
    if (n == 0 || ny == 0) return;
#ifdef __AVX__
    const double *Ap = A.data(), *Bp = B.data();
    const int lda = (int)A.outerStride(), ldy = (int)Y.outerStride();
    double *Yp = Y.data();
    const std::vector<double> sums = par_rows_sum(n, (size_t)ny, [&](int lo, int hi, double *nrm2) {
        const int BLK = NN_PACK_BLK;
        for (int r0 = lo; r0 < hi; r0 += BLK)
            slab_nn_3<true, true>(r0, std::min(hi, r0 + BLK), Ap, lda, nx, Bp, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0, nullptr, Yp, ldy, ny, nrm2);
    });
    std::copy(sums.begin(), sums.begin() + ny, y_nrm2.begin());
#else
    gemm_nn(A, B, Y, 1.0, 1.0);
    for (int c = 0; c < ny; c++) {
        const double *yp = mat_col(Y, c);
        double s = 0.0;
        for (int i = 0; i < n; i++) s += yp[i] * yp[i];
        y_nrm2[(size_t)c] = s;
    }
#endif
}
// Reusable SVQB scratch buffers to avoid Windows VirtualAlloc page faults per iteration
template <typename Mat>
struct SvqbWsT {
    Mat Vn, MVn, KVn;
};

// Columns `alive` of a block with the Gram matrix G, scaled to unit length by inv_s: their Gram matrix
inline Eigen::MatrixXd scaled_gram(const Eigen::MatrixXd &G, const std::vector<int> &alive, Eigen::VectorXd &inv_s)
{
    const int ma = (int)alive.size();
    inv_s.resize(ma);
    Eigen::MatrixXd Gs(ma, ma);
    for (int i = 0; i < ma; i++) inv_s(i) = 1.0 / std::sqrt(G(alive[i], alive[i]));
    for (int i = 0; i < ma; i++)
        for (int j = 0; j < ma; j++) Gs(i, j) = G(alive[i], alive[j]) * inv_s(i) * inv_s(j);
    return 0.5 * (Gs + Gs.transpose());
}

// T (m x keep) that turns those m columns into orthonormal ones, from the `keep` largest eigenvalues of scaled_gram (es has them in rising order)
inline Eigen::MatrixXd gram_basis(const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> &es, const std::vector<int> &alive, const Eigen::VectorXd &inv_s, int m, int keep)
{
    const int ma = (int)alive.size();
    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(m, keep);
    for (int col = 0; col < keep; col++) {
        const int i = ma - keep + col;
        const double s = 1.0 / std::sqrt(es.eigenvalues()(i));
        for (int r = 0; r < ma; r++) T(alive[r], col) = inv_s(r) * es.eigenvectors()(r, i) * s;
    }
    return T;
}

// ---------------------------------------------------------------- SVQB M-orthonormalization
// Orthogonalizes V[:, v_cols] against optional mutually M-orthogonal blocks [U, U2], then M-orthonormalizes
// dropping rank-deficient / zero-mass directions. Extended Fast Path B fuses projection + SVQB + gather!
template <typename Mat>
static int svqb_m_ortho(Mat &V, Mat &MV, NoDedT<Mat> *KV,
                        const NoDedT<Mat> *U = nullptr, const NoDedT<Mat> *MU = nullptr,
                        const NoDedT<Mat> *KU = nullptr, double drop_tol = 1e-10,
                        double proj_tol = 1e-8,
                        const NoDedT<Mat> *U2 = nullptr, const NoDedT<Mat> *MU2 = nullptr,
                        const NoDedT<Mat> *KU2 = nullptr, SvqbWsT<NoDedT<Mat>> *ws = nullptr,
                        const int *v_cols = nullptr, int nv_cols = -1,
                        NoDedT<Mat> *V_out = nullptr, NoDedT<Mat> *MV_out = nullptr, NoDedT<Mat> *KV_out = nullptr,
                        const double *col_scale2 = nullptr, int *path_out = nullptr)
{
    if (path_out) *path_out = 0;
    const int n = (int)V.rows();
    const int m0 = (v_cols && nv_cols >= 0) ? nv_cols : (int)V.cols();
    Mat &Vo = V_out ? *V_out : V;
    Mat &MVo = MV_out ? *MV_out : MV;
    Mat *KVo = KV_out ? KV_out : KV;
    if (m0 == 0) {
        Vo.resize(n, 0); MVo.resize(n, 0); if (KVo) KVo->resize(n, 0);
        return 0;
    }
    const bool has_u = (U && U->cols() > 0);
    const bool has_u2 = (U2 && U2->cols() > 0);
    SvqbWsT<Mat> local_ws;
    SvqbWsT<Mat> &Wbuf = ws ? *ws : local_ws;

    auto ensure_out_gathered = [&]() {
        if (&Vo != &V) {
            Vo.resize(n, m0); MVo.resize(n, m0);
            if (KV && KVo) KVo->resize(n, m0);
            const bool spin = fsspin::threads() > 1 && n >= 4096;
            auto g = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                const size_t bytes = (size_t)(hi - lo) * sizeof(double);
                for (int j = 0; j < m0; j++) {
                    const int src = v_cols ? v_cols[j] : j;
                    std::memcpy(mat_col(Vo, j) + lo, mat_col(V, src) + lo, bytes);
                    std::memcpy(mat_col(MVo, j) + lo, mat_col(MV, src) + lo, bytes);
                    if (KV && KVo) std::memcpy(mat_col(*KVo, j) + lo, mat_col(*KV, src) + lo, bytes);
                }
            };
            if (spin) fsspin::prange(n, g); else g(0, n);
        }
    };

    Eigen::MatrixXd G, C1, C2;
    // Vo, MVo and KVo (nc columns) less their parts C1 along U and C2 along U2
    auto project_out = [&](int nc) {
        Eigen::MatrixXd C1n, C2n;
        if (has_u)  C1n = -C1;
        if (has_u2) C2n = -C2;
        fused_comb3<true>(has_u ? U : nullptr, has_u ? &C1n : nullptr,
                          has_u2 ? U2 : nullptr, has_u2 ? &C2n : nullptr, nullptr, nullptr, Vo, n, nc);
        fused_comb3<true>(has_u ? MU : nullptr, has_u ? &C1n : nullptr,
                          has_u2 ? MU2 : nullptr, has_u2 ? &C2n : nullptr, nullptr, nullptr, MVo, n, nc);
        if (KVo) {
            fused_comb3<true>((has_u && KU) ? KU : nullptr, (has_u && KU) ? &C1n : nullptr,
                              (has_u2 && KU2) ? KU2 : nullptr, (has_u2 && KU2) ? &C2n : nullptr, nullptr, nullptr, *KVo, n, nc);
        }
    };
    Eigen::VectorXd d0;
    bool have_G = false;

    if (has_u || has_u2) {
        // Single fused pass over (U, U2, V[:,v_cols], MV[:,v_cols])
        fused_svqb_proj_gram(V, MV, has_u ? U : nullptr, has_u2 ? U2 : nullptr,
                             has_u ? &C1 : nullptr, has_u2 ? &C2 : nullptr, &G, v_cols, m0);
        G = 0.5 * (G + G.transpose());
        d0.resize(m0);
        for (int i = 0; i < m0; i++) d0(i) = std::max(0.0, G(i, i));

        double c_rel = 0.0;
        for (int j = 0; j < m0; j++) {
            if (!(d0(j) > 0.0)) continue;
            const double inv_n = 1.0 / std::sqrt(d0(j));
            if (has_u)  c_rel = std::max(c_rel, C1.col(j).cwiseAbs().maxCoeff() * inv_n);
            if (has_u2) c_rel = std::max(c_rel, C2.col(j).cwiseAbs().maxCoeff() * inv_n);
        }

        if (c_rel < 1e-11 && &Vo == &V && !v_cols) {
            // Fast Path A: V is already M-orthogonal to [U, U2] (e.g. W right after preproject_W_against_X!)
            have_G = true;
            if (path_out) *path_out = 1;
        } else {
            // Extended Fast Path B: single-pass fused projection + partial-drop SVQB + zero-copy gather!
            // Since [U, U2] are mutually M-orthonormal, Gp = G - C1^T C1 - C2^T C2 is exact.
            const bool can_fuse_kv = (!KV || ((!has_u || KU) && (!has_u2 || KU2)));
            if (can_fuse_kv) {
                Eigen::MatrixXd Gp = G;
                if (has_u)  Gp.noalias() -= C1.transpose() * C1;
                if (has_u2) Gp.noalias() -= C2.transpose() * C2;
                Gp = 0.5 * (Gp + Gp.transpose());
                double dmax_p = 0.0;
                for (int i = 0; i < m0; i++) {
                    const double gn = (col_scale2 && col_scale2[i] > 0.0) ? (Gp(i, i) / col_scale2[i]) : Gp(i, i);
                    dmax_p = std::max(dmax_p, gn);
                }
                if (!(dmax_p > 0.0)) {
                    Vo.resize(n, 0); MVo.resize(n, 0); if (KVo) KVo->resize(n, 0);
                    return 0;
                }
                // For P (proj_tol >= 1e-4), safely drop nearly collinear cols (< 0.02*d0);
                // for W (proj_tol < 1e-4), fall back to CGS if any col lies in the (proj_tol, 0.02) band.
                const double fp_proj_min = std::max(proj_tol, 0.02);
                const double fp_ev_min = std::max(drop_tol, 1e-4);
                const bool strict_keep = (proj_tol < 1e-4);
                std::vector<int> alive;
                alive.reserve((size_t)m0);
                bool any_twilight = false;
                for (int i = 0; i < m0; i++) {
                    const double gn = (col_scale2 && col_scale2[i] > 0.0) ? (Gp(i, i) / col_scale2[i]) : Gp(i, i);
                    if (!(d0(i) > 0.0 && Gp(i, i) > 0.0 && gn > drop_tol * dmax_p)) continue;
                    if (Gp(i, i) >= fp_proj_min * d0(i)) {
                        alive.push_back(i);
                    } else if (strict_keep && Gp(i, i) > proj_tol * d0(i)) {
                        any_twilight = true;
                    }
                }
                if (!any_twilight && alive.empty()) {
                    // All columns have < fp_proj_min residual norm in [U, U2]^perp -> empty!
                    if (!strict_keep) {
                        Vo.resize(n, 0); MVo.resize(n, 0); if (KVo) KVo->resize(n, 0);
                        return 0;
                    }
                }
                if (!any_twilight && !alive.empty()) {
                    const int ma = (int)alive.size();
                    Eigen::VectorXd inv_s;
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(scaled_gram(Gp, alive, inv_s));
                    if (es.info() == Eigen::Success) {
                        const auto &ev = es.eigenvalues();
                        const double emax = ev.maxCoeff();
                        int keep = 0;
                        bool ev_twilight = false;
                        for (int i = 0; i < ma; i++) {
                            if (ev(i) >= fp_ev_min * emax) keep++;
                            else if (strict_keep && ev(i) > drop_tol * emax) ev_twilight = true;
                        }
                        if (!ev_twilight && emax > 0.0 && keep > 0) {
                            Eigen::MatrixXd T = gram_basis(es, alive, inv_s, m0, keep);
                            Eigen::MatrixXd S1, S2;
                            if (has_u)  S1.noalias() = -(C1 * T);
                            if (has_u2) S2.noalias() = -(C2 * T);
                            // In place through the buffer, else straight into the outputs
                            const bool buffered = &Vo == &V;
                            fused_comb3<false>(&V, &T, has_u ? U : nullptr, has_u ? &S1 : nullptr,
                                               has_u2 ? U2 : nullptr, has_u2 ? &S2 : nullptr, buffered ? Wbuf.Vn : Vo, n, keep, v_cols, m0);
                            fused_comb3<false>(&MV, &T, has_u ? MU : nullptr, has_u ? &S1 : nullptr,
                                               has_u2 ? MU2 : nullptr, has_u2 ? &S2 : nullptr, buffered ? Wbuf.MVn : MVo, n, keep, v_cols, m0);
                            if (buffered) { Vo.swap(Wbuf.Vn); MVo.swap(Wbuf.MVn); }
                            if (KV && KVo) {
                                fused_comb3<false>(KV, &T, has_u ? KU : nullptr, has_u ? &S1 : nullptr,
                                                   has_u2 ? KU2 : nullptr, has_u2 ? &S2 : nullptr, buffered ? Wbuf.KVn : *KVo, n, keep, v_cols, m0);
                                if (buffered) KVo->swap(Wbuf.KVn);
                            }
                            if (path_out) *path_out = 2;
                            return keep;
                        }
                    }
                }
            }

            // General / ill-conditioned fallback: gather into Vo/MVo/KVo if needed, then fused CGS
            if (path_out) *path_out = 3;
            ensure_out_gathered();
            project_out(m0);
            // Second pass: fused C1, C2, G after pass 1; update only if residual projection is non-negligible
            fused_svqb_proj_gram(Vo, MVo, has_u ? U : nullptr, has_u2 ? U2 : nullptr,
                                 has_u ? &C1 : nullptr, has_u2 ? &C2 : nullptr, &G);
            G = 0.5 * (G + G.transpose());
            double c2_rel = 0.0;
            for (int j = 0; j < m0; j++) {
                const double dj = std::max(0.0, G(j, j));
                if (!(dj > 0.0)) continue;
                const double inv_n = 1.0 / std::sqrt(dj);
                if (has_u)  c2_rel = std::max(c2_rel, C1.col(j).cwiseAbs().maxCoeff() * inv_n);
                if (has_u2) c2_rel = std::max(c2_rel, C2.col(j).cwiseAbs().maxCoeff() * inv_n);
            }
            if (c2_rel < 1e-11) {
                have_G = true;
            } else {
                project_out(m0);
            }
        }
    } else {
        ensure_out_gathered();
    }

    for (int pass = 0; pass < 2; pass++) {
        const int m = (int)Vo.cols();
        if (m == 0) return 0;
        if (!(pass == 0 && have_G)) {
            gemm_tn(Vo, MVo, G);
            G = 0.5 * (G + G.transpose());
        }

        std::vector<int> alive;
        alive.reserve((size_t)m);
        const bool use_sc = (pass == 0 && col_scale2 != nullptr);
        double dmax = 0.0;
        for (int i = 0; i < m; i++) {
            const double gn = (use_sc && col_scale2[i] > 0.0) ? (G(i, i) / col_scale2[i]) : G(i, i);
            dmax = std::max(dmax, gn);
        }
        if (!(dmax > 0.0)) { Vo.resize(n, 0); MVo.resize(n, 0); if (KVo) KVo->resize(n, 0); return 0; }
        for (int i = 0; i < m; i++) {
            const double gn = (use_sc && col_scale2[i] > 0.0) ? (G(i, i) / col_scale2[i]) : G(i, i);
            if (!(G(i, i) > 0.0 && gn > drop_tol * dmax)) continue;
            if (pass == 0 && (has_u || has_u2) && !(d0(i) > 0.0 && G(i, i) > proj_tol * d0(i))) continue;
            alive.push_back(i);
        }
        if (alive.empty()) { Vo.resize(n, 0); MVo.resize(n, 0); if (KVo) KVo->resize(n, 0); return 0; }

        const int ma = (int)alive.size();
        Eigen::VectorXd inv_s;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(scaled_gram(G, alive, inv_s));
        if (es.info() != Eigen::Success) { Vo.resize(n, 0); MVo.resize(n, 0); if (KVo) KVo->resize(n, 0); return 0; }
        const auto &ev = es.eigenvalues();
        const double emax = ev.maxCoeff();
        int keep = 0;
        double emin_kept = emax;
        for (int i = 0; i < ma; i++) {
            if (ev(i) > drop_tol * emax) {
                keep++;
                emin_kept = std::min(emin_kept, ev(i));
            }
        }
        if (keep == 0) { Vo.resize(n, 0); MVo.resize(n, 0); if (KVo) KVo->resize(n, 0); return 0; }

        Eigen::MatrixXd T = gram_basis(es, alive, inv_s, m, keep);
        gemm_nn(Vo, T, Wbuf.Vn, 1.0, 0.0);
        gemm_nn(MVo, T, Wbuf.MVn, 1.0, 0.0);
        Vo.swap(Wbuf.Vn);
        MVo.swap(Wbuf.MVn);
        if (KVo) {
            gemm_nn(*KVo, T, Wbuf.KVn, 1.0, 0.0);
            KVo->swap(Wbuf.KVn);
        }
        // Well-conditioned SVQB (cond < 1e4): orthogonality error is <= O(100 * eps) < 1e-13 without re-checking!
        if (pass == 0 && emin_kept >= 1e-4 * emax) break;

        // Ill-conditioned SVQB: re-project against [U, U2] and verify orthogonality in a single fused pass
        if (pass == 0) {
            if (has_u || has_u2) {
                fused_svqb_proj_gram(Vo, MVo, has_u ? U : nullptr, has_u2 ? U2 : nullptr,
                                     has_u ? &C1 : nullptr, has_u2 ? &C2 : nullptr, nullptr);
                project_out(keep);
            }
            Eigen::MatrixXd VMV, UtMV, U2tMV;
            fused_svqb_proj_gram(Vo, MVo, has_u ? U : nullptr, has_u2 ? U2 : nullptr,
                                 has_u ? &UtMV : nullptr, has_u2 ? &U2tMV : nullptr, &VMV);
            const double ierr = (VMV - Eigen::MatrixXd::Identity(keep, keep)).cwiseAbs().maxCoeff();
            double uerr = 0.0;
            if (has_u)  uerr = std::max(uerr, UtMV.cwiseAbs().maxCoeff());
            if (has_u2) uerr = std::max(uerr, U2tMV.cwiseAbs().maxCoeff());
            if (ierr < 1e-10 && uerr < 1e-10) break;
        }
    }
    return (int)Vo.cols();
}

// X = X * Q without a second block: a few rows at a time go through a small copy. Q has as many rows as X has columns, and no more columns.
template <typename Mat>
static void rotate_in_place(Mat &X, const Eigen::MatrixXd &Q)
{
    const int n = (int)X.rows(), m = (int)X.cols(), k = (int)Q.cols(), ld = (int)X.outerStride();
    const int BLK = 64, STR = 72; // a stride that is no power of two keeps the columns out of each other's cache sets
    auto part = [&](int, int lo, int hi) {
        std::vector<double> buf((size_t)STR * (size_t)m);
        for (int r0 = lo; r0 < hi; r0 += BLK) {
            const int len = std::min(hi - r0, BLK);
            double *Xr = X.data() + r0;
            for (int c = 0; c < m; c++) std::memcpy(&buf[(size_t)c * STR], Xr + (size_t)c * (size_t)ld, (size_t)len * sizeof(double));
#ifdef __AVX__
            slab_nn_3<false>(0, len, buf.data(), STR, m, Q.data(), nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0, nullptr, Xr, ld, k);
#else
            Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> B(buf.data(), len, m, Eigen::OuterStride<>(STR));
            Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>(Xr, len, k, Eigen::OuterStride<>(ld)).noalias() = B * Q;
#endif
        }
    };
    par_rows(n, part);
    mat_col_shrink(X, k);
}

// Fused SVQB + Rayleigh-Ritz for initial X0, refresh, and polish (3 rotations in place + 1 dual-Gram)
template <typename Mat>
static int svqb_rr_fused(Mat &X, Mat &MX, Mat &KX, Eigen::VectorXd &lam_rr, SvqbWsT<Mat> &ws)
{
    const double drop_tol = 1e-10;
    const int m = (int)X.cols();
    if (m == 0) { lam_rr.resize(0); return 0; }

    Eigen::MatrixXd G, H0;
    fused_x_gram2(X, MX, KX, G, H0);
    G = 0.5 * (G + G.transpose());
    H0 = 0.5 * (H0 + H0.transpose());

    double dmax = 0.0;
    for (int i = 0; i < m; i++) dmax = std::max(dmax, G(i, i));
    if (dmax > 0.0) {
        std::vector<int> alive;
        alive.reserve((size_t)m);
        for (int i = 0; i < m; i++) if (G(i, i) > drop_tol * dmax) alive.push_back(i);
        if (!alive.empty()) {
            const int ma = (int)alive.size();
            Eigen::VectorXd inv_s;
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esg(scaled_gram(G, alive, inv_s));
            if (esg.info() == Eigen::Success) {
                const auto &ev = esg.eigenvalues();
                const double emax = ev.maxCoeff();
                int keep = 0;
                double emin_kept = emax;
                for (int i = 0; i < ma; i++) {
                    if (ev(i) > drop_tol * emax) { keep++; emin_kept = std::min(emin_kept, ev(i)); }
                }
                if (keep > 0 && emin_kept >= 1e-4 * emax) {
                    Eigen::MatrixXd T = gram_basis(esg, alive, inv_s, m, keep);
                    Eigen::MatrixXd H = T.transpose() * (H0 * T);
                    H = 0.5 * (H + H.transpose());
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esh(H);
                    if (esh.info() == Eigen::Success) {
                        Eigen::MatrixXd Q = T * esh.eigenvectors();
                        lam_rr = esh.eigenvalues();
                        rotate_in_place(X, Q);
                        rotate_in_place(KX, Q);
                        rotate_in_place(MX, Q);
                        return keep;
                    }
                }
            }
        }
    }
    // Ill-conditioned fallback: full 2-step SVQB + Rayleigh-Ritz
    const int keep = svqb_m_ortho(X, MX, &KX, nullptr, nullptr, nullptr, drop_tol, 1e-8, nullptr, nullptr, nullptr, &ws);
    if (keep == 0) { lam_rr.resize(0); return 0; }
    Eigen::MatrixXd H;
    gemm_tn(X, KX, H);
    H = 0.5 * (H + H.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esh(H);
    if (esh.info() == Eigen::Success) {
        Eigen::MatrixXd Ev = esh.eigenvectors();
        lam_rr = esh.eigenvalues();
        rotate_in_place(X, Ev);
        rotate_in_place(KX, Ev);
        rotate_in_place(MX, Ev);
    } else {
        lam_rr.resize(0);
    }
    return keep;
}

// Column c of W becomes its column src_col[c] (never below c) times scale_col[c], where 0 stands for "as it is".
template <typename Mat>
static void compact_cols(Mat &W, const std::vector<int> &src_col, const std::vector<double> &scale_col)
{
    const int n = (int)W.rows();
    auto work = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        const size_t bytes = (size_t)(hi - lo) * sizeof(double);
        for (int c = 0; c < (int)src_col.size(); c++) {
            const int j = src_col[(size_t)c];
            const double inv = scale_col[(size_t)c];
            double *dst = mat_col(W, c);
            const double *src = mat_col(W, j);
            if (inv == 0.0) {
                if (c != j) std::memcpy(dst + lo, src + lo, bytes);
            } else if (c == j) {
                for (std::ptrdiff_t i = lo; i < hi; i++) dst[i] *= inv;
            } else {
                for (std::ptrdiff_t i = lo; i < hi; i++) dst[i] = src[i] * inv;
            }
        }
    };
    if (fsspin::threads() > 1 && n >= 4096) fsspin::prange(n, work);
    else work(0, n);
}

// Project X out of W using MX (zero matvecs, prevents KW cancellation) in 2 fused passes!
// When out_nrm2 != nullptr, skips W *= inv_nrm (unless extreme exponent) and returns ||W[:,c]||^2 for svqb_m_ortho!
template <typename Mat>
static int preproject_W_against_X(Mat &W, const Mat &X, const Mat &MX, std::vector<double> *out_nrm2 = nullptr)
{
    const int k = (int)W.cols();
    if (out_nrm2) out_nrm2->clear();
    if (k == 0) return 0;

    std::vector<double> orig_nrm2, new_nrm2;
    Eigen::MatrixXd C;
    // Fused Pass 1: C = MX^T W AND orig_nrm2 = ||W||^2
    fused_tn_and_bnrm2(MX, W, C, orig_nrm2);
    // Fused Pass 2: W -= X*C AND new_nrm2 = ||W_new||^2
    Eigen::MatrixXd Cn = -C;
    fused_nn_add_and_nrm2(X, Cn, W, new_nrm2);

    // Kahan-Parlett: only run pass 2 if any column lost > 30% of its norm (0.7^2 = 0.49)
    bool need_pass2 = false;
    for (int j = 0; j < k; j++) {
        if (orig_nrm2[(size_t)j] > 0.0 && new_nrm2[(size_t)j] < 0.49 * orig_nrm2[(size_t)j]) {
            need_pass2 = true;
            break;
        }
    }
    if (need_pass2) {
        gemm_tn(MX, W, C);
        Cn = -C;
        fused_nn_add_and_nrm2(X, Cn, W, new_nrm2);
    }

    std::vector<int> src_col;
    std::vector<double> scale_col; // 0.0 means no rescaling needed (just keep as-is or copy)
    src_col.reserve((size_t)k);
    scale_col.reserve((size_t)k);
    if (out_nrm2) out_nrm2->reserve((size_t)k);
    bool need_touch = false;
    for (int j = 0; j < k; j++) {
        const double nr2 = new_nrm2[(size_t)j];
        const double nr = std::sqrt(std::max(0.0, nr2));
        const double onr = std::sqrt(std::max(0.0, orig_nrm2[(size_t)j]));
        if (nr > 1e-30 && (onr <= 0.0 || nr > 1e-12 * onr)) {
            const int dst_c = (int)src_col.size();
            src_col.push_back(j);
            const bool extreme = (nr < 1e-100 || nr > 1e100);
            if (!out_nrm2 || extreme) {
                scale_col.push_back(1.0 / nr);
                if (out_nrm2) out_nrm2->push_back(1.0);
                need_touch = true;
            } else {
                scale_col.push_back(0.0);
                out_nrm2->push_back(nr2);
                if (dst_c != j) need_touch = true;
            }
        }
    }
    const int keep = (int)src_col.size();
    if (keep > 0 && need_touch) compact_cols(W, src_col, scale_col);
    if (keep < k) mat_col_shrink(W, keep);
    return keep;
}

} // namespace modal_parts
} // namespace fs
