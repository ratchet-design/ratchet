#pragma once
// Element helpers shared by the matrix-free operators (pmg, modal, buckle).
#include <algorithm>
#include <cmath>
#include <vector>
#include <omp.h>
#include "fastsolve.hpp"
#include "tet10_kernel.h"
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
#include <immintrin.h>
#endif

// How far the inverse Jacobian (ji, 4 x 9) and the weights (wd, 4) of a tet10 change over its Gauss points; straight(tol) when neither does
struct Tet10Spread {
    double s = 0.0, dmax = 0.0, w0, wdmax = 0.0;
    Tet10Spread(const double *ji, const double *wd) : w0(std::fabs(wd[0]))
    {
        for (int k = 0; k < 9; k++) s = std::max(s, std::fabs(ji[k]));
        for (int g = 1; g < 4; g++) {
            wdmax = std::max(wdmax, std::fabs(wd[g] - wd[0]));
            for (int k = 0; k < 9; k++) dmax = std::max(dmax, std::fabs(ji[9 * g + k] - ji[k]));
        }
    }
    bool straight(double tol) const { return dmax <= tol * s && wdmax <= tol * w0; }
};

// Node ranges nlo of nt threads with equal shares of the element corners, and per thread, in element order, the elements with all
// nodes in its range (el_in) and the others that touch it (el_bd). npe nodes an element.
inline void split_elements(const fs::NoInitVec<int> &tets, int npe, int N, int E, int nt,
                           std::vector<int> &nlo, std::vector<std::vector<int>> &el_in, std::vector<std::vector<int>> &el_bd)
{
    std::vector<int> w((size_t)N, 0), owner((size_t)N, 0);
    for (int v : tets) w[v]++;
    nlo.assign((size_t)nt + 1, N);
    nlo[0] = 0;
    long long run = 0, total = (long long)tets.size();
    int t = 1;
    for (int k = 0; k < N && t < nt; k++) {
        run += w[k];
        while (t < nt && run >= total * t / nt) nlo[t++] = k + 1;
    }
    for (int r = 0; r < nt; r++)
        for (int k = nlo[r]; k < nlo[r + 1]; k++) owner[k] = r;

    auto sort_in = [&](int e0, int e1, std::vector<std::vector<int>> &in, std::vector<std::vector<int>> &bd) {
        for (int e = e0; e < e1; e++) {
            const int *c = &tets[(size_t)npe * (size_t)e];
            int ts[10], nts = 0;
            for (int a = 0; a < npe; a++) {
                const int o = owner[c[a]];
                bool seen = false;
                for (int z = 0; z < nts; z++) seen |= (ts[z] == o);
                if (!seen) ts[nts++] = o;
            }
            if (nts == 1) in[ts[0]].push_back(e);
            else for (int z = 0; z < nts; z++) bd[ts[z]].push_back(e);
        }
    };
    el_in.resize((size_t)nt);
    el_bd.resize((size_t)nt);
    if (E <= fs::FS_PAR_MIN || nt <= 1) { sort_in(0, E, el_in, el_bd); return; }
    const int np = omp_get_max_threads();
    std::vector<std::vector<std::vector<int>>> lin((size_t)np, std::vector<std::vector<int>>((size_t)nt)), lbd = lin;
#pragma omp parallel
    {
        const int me = omp_get_thread_num();
        sort_in((int)((long long)E * me / np), (int)((long long)E * (me + 1) / np), lin[me], lbd[me]);
    }
#pragma omp parallel for schedule(static, 1)
    for (int r = 0; r < nt; r++) {
        size_t si = 0, sb = 0;
        for (int p = 0; p < np; p++) { si += lin[p][r].size(); sb += lbd[p][r].size(); }
        el_in[r].reserve(si); el_bd[r].reserve(sb);
        for (int p = 0; p < np; p++) {
            el_in[r].insert(el_in[r].end(), lin[p][r].begin(), lin[p][r].end());
            el_bd[r].insert(el_bd[r].end(), lbd[p][r].begin(), lbd[p][r].end());
        }
    }
}

#if defined(FS_HAVE_BATCH4)
typedef long long fs_m4 __attribute__((vector_size(32)));
#ifdef __clang__ // lanes i, j, k, l of a and b, those of b from 4 on
#define FS_PICK4(a, b, i, j, k, l) __builtin_shufflevector(a, b, i, j, k, l)
#else
#define FS_PICK4(a, b, i, j, k, l) __builtin_shuffle(a, b, (fs_m4){i, j, k, l})
#endif

// Loads ue of four elements
inline __attribute__((always_inline)) void gath_b4(const double *ud, const int *cn, fs_v4 *ue)
{
    for (int a = 0; a < 10; a++) {
        const fs_v4 r0 = *(const fs_v4 *)(ud + cn[4 * a]);
        const fs_v4 r1 = *(const fs_v4 *)(ud + cn[4 * a + 1]);
        const fs_v4 r2 = *(const fs_v4 *)(ud + cn[4 * a + 2]);
        const fs_v4 r3 = *(const fs_v4 *)(ud + cn[4 * a + 3]);
        const fs_v4 t0 = FS_PICK4(r0, r1, 0, 4, 2, 6);
        const fs_v4 t1 = FS_PICK4(r0, r1, 1, 5, 3, 7);
        const fs_v4 t2 = FS_PICK4(r2, r3, 0, 4, 2, 6);
        const fs_v4 t3 = FS_PICK4(r2, r3, 1, 5, 3, 7);
        ue[3 * a]     = FS_PICK4(t0, t2, 0, 1, 4, 5);
        ue[3 * a + 1] = FS_PICK4(t1, t3, 0, 1, 4, 5);
        ue[3 * a + 2] = FS_PICK4(t0, t2, 2, 3, 6, 7);
    }
}

// fd += fe of four elements: nv of them count, with BD only the nodes in [lo3, hi3)
template <bool BD>
inline __attribute__((always_inline)) void scat_b4(const fs_v4 *fe, const int *cn, int nv, int lo3, int hi3, double *fd)
{
    auto add = [&](int n) __attribute__((always_inline)) {
        for (int l = 0; l < n; l++)
            for (int a = 0; a < 10; a++) {
                const int p = cn[4 * a + l];
                if (BD && (p < lo3 || p >= hi3)) continue;
                fd[p] += fe[3 * a][l]; fd[p + 1] += fe[3 * a + 1][l]; fd[p + 2] += fe[3 * a + 2][l];
            }
    };
    if (!BD && nv == 4) add(4); // a constant count is faster
    else add(nv);
}
#endif

#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
inline __attribute__((always_inline)) void gath_f8(const float *u, const int *cn, fs_v8f &x, fs_v8f &y, fs_v8f &z)
{
    __m256 a[4];
    for (int l = 0; l < 4; l++) a[l] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(u + cn[l])), _mm_loadu_ps(u + cn[l + 4]), 1);
    const __m256 t0 = _mm256_unpacklo_ps(a[0], a[1]), t1 = _mm256_unpacklo_ps(a[2], a[3]), t2 = _mm256_unpackhi_ps(a[0], a[1]), t3 = _mm256_unpackhi_ps(a[2], a[3]);
    x = (fs_v8f)_mm256_shuffle_ps(t0, t1, 0x44);
    y = (fs_v8f)_mm256_shuffle_ps(t0, t1, 0xEE);
    z = (fs_v8f)_mm256_shuffle_ps(t2, t3, 0x44);
}

// fd += fe of eight elements: nv of them count, with BD only the nodes in [lo4, hi4)
template <bool BD>
inline __attribute__((always_inline)) void scat_f8(const fs_v8f *fe, const int *cn, int nv, int lo4, int hi4, float *fd)
{
    const __m256 zero = _mm256_setzero_ps();
    if constexpr (!BD) {
        if (nv == 8) {
            for (int a = 0; a < 10; a++) {
                const __m256 fx = (__m256)fe[3 * a], fy = (__m256)fe[3 * a + 1], fz = (__m256)fe[3 * a + 2];
                const __m256 t0 = _mm256_unpacklo_ps(fx, fy), t1 = _mm256_unpackhi_ps(fx, fy), t2 = _mm256_unpacklo_ps(fz, zero), t3 = _mm256_unpackhi_ps(fz, zero);
                const __m256 r0 = _mm256_shuffle_ps(t0, t2, 0x44), r1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                const __m256 r2 = _mm256_shuffle_ps(t1, t3, 0x44), r3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                const int *cna = cn + 8 * a;
                int p = cna[0]; _mm_storeu_ps(fd + p, _mm_add_ps(_mm_loadu_ps(fd + p), _mm256_castps256_ps128(r0)));
                p = cna[4]; _mm_storeu_ps(fd + p, _mm_add_ps(_mm_loadu_ps(fd + p), _mm256_extractf128_ps(r0, 1)));
                p = cna[1]; _mm_storeu_ps(fd + p, _mm_add_ps(_mm_loadu_ps(fd + p), _mm256_castps256_ps128(r1)));
                p = cna[5]; _mm_storeu_ps(fd + p, _mm_add_ps(_mm_loadu_ps(fd + p), _mm256_extractf128_ps(r1, 1)));
                p = cna[2]; _mm_storeu_ps(fd + p, _mm_add_ps(_mm_loadu_ps(fd + p), _mm256_castps256_ps128(r2)));
                p = cna[6]; _mm_storeu_ps(fd + p, _mm_add_ps(_mm_loadu_ps(fd + p), _mm256_extractf128_ps(r2, 1)));
                p = cna[3]; _mm_storeu_ps(fd + p, _mm_add_ps(_mm_loadu_ps(fd + p), _mm256_castps256_ps128(r3)));
                p = cna[7]; _mm_storeu_ps(fd + p, _mm_add_ps(_mm_loadu_ps(fd + p), _mm256_extractf128_ps(r3, 1)));
            }
            return;
        }
    }
    for (int a = 0; a < 10; a++) {
        const __m256 fx = (__m256)fe[3 * a], fy = (__m256)fe[3 * a + 1], fz = (__m256)fe[3 * a + 2];
        const __m256 t0 = _mm256_unpacklo_ps(fx, fy), t1 = _mm256_unpackhi_ps(fx, fy), t2 = _mm256_unpacklo_ps(fz, zero), t3 = _mm256_unpackhi_ps(fz, zero);
        const __m256 r[4] = {_mm256_shuffle_ps(t0, t2, 0x44), _mm256_shuffle_ps(t0, t2, 0xEE), _mm256_shuffle_ps(t1, t3, 0x44), _mm256_shuffle_ps(t1, t3, 0xEE)};
        for (int l = 0; l < 4; l++) {
            int p = cn[8 * a + l];
            if (l < nv && (!BD || (p >= lo4 && p < hi4))) _mm_storeu_ps(fd + p, _mm_add_ps(_mm_loadu_ps(fd + p), _mm256_castps256_ps128(r[l])));
            p = cn[8 * a + l + 4];
            if (l + 4 < nv && (!BD || (p >= lo4 && p < hi4))) _mm_storeu_ps(fd + p, _mm_add_ps(_mm_loadu_ps(fd + p), _mm256_extractf128_ps(r[l], 1)));
        }
    }
}
#endif
