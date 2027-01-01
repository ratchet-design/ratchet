// Compact device storage shared by the OpenCL solvers (host side, no OpenCL in here; the matching kernels are in kernels/q.cl
// and gpu/kernels/tet10_apply.cl):
//   BlockQ8 + plan_/fill_block_q8  a CSR matrix whose rows come in groups of up to 6 with one column pattern (the levels of an
//                               aggregation AMG on rigid modes) as SELL-32 of 6x6 blocks with one half scale per block, in
//                               two byte planes: the high one alone is an int8 matrix (42 bytes per 36 entries instead of
//                               288) for smoothing a correction, both give 16 bits (78 bytes) for residuals. Kernels
//                               q8b6_step and q8b6_update.
//   PatchConn16 + pack_conn16   element connectivity as uint16 offsets from up to four base nodes per 64-element patch:
//                               20 bytes per tet10 instead of 40. Macros CONN_LOAD / CONN_NODE in tet10_apply.cl.
// The 3x3 blocks of the tet4 level are packed on the device, 11 bits per entry (kernels bsr3_to_sell32_q8 and bsr3_to_sell32_q8_b3).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "fastsolve.hpp" // NoInitVec

namespace fs {
namespace qpack {

inline float half_to_float(uint16_t h)
{
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp((float)(m + 1024), e - 25) : std::ldexp((float)m, -24);
    return (h & 0x8000) ? -v : v;
}

// The smallest half that is not below v, for 0 <= v < 65504: a scale rounded this way never lets a code pass 127.
inline uint16_t half_ceil(float v)
{
    if (!(v > 0.0f)) return 0;
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const int e = (int)(u >> 23) - 112; // exponent of the half
    if (e <= 0) return (uint16_t)std::ceil(std::ldexp(v, 24)); // subnormal; a carry into 1024 is the first normal half
    return (uint16_t)(((uint32_t)e << 10) + ((u >> 13) & 1023) + ((u & 8191) != 0));
}

// ---------------------------------------------------------------- 6x6 int8 blocks
struct BlockQ8 {
    static constexpr int K = 6, C = 32, W = 9; // block size, rows per chunk, 32-bit words per block
    size_t n = 0, nbr = 0, nchunk = 0, slots = 0, blocks = 0;
    std::vector<int32_t> group;  // [nbr + 1] first scalar row of every group, in matrix order
    std::vector<int32_t> order;  // [nbr] group held by each packed row
    std::vector<int32_t> rmeta;  // [nbr] first scalar row | rows << 28
    std::vector<int32_t> cptr;   // [nchunk + 1] first slot of each chunk
    NoInitVec<int32_t> col;            // [32 * slots] first scalar column of the block
    NoInitVec<uint16_t> scl;           // [32 * slots] half scale of the block
    NoInitVec<uint32_t> val, lo;       // [32 * 9 * slots] word w of slot s, lane l at (9 s + w) * 32 + l; codes row by row:
                                       // entry = scale * (val + lo / 256), both int8
    void drop_values() { NoInitVec<int32_t>().swap(col); NoInitVec<uint16_t>().swap(scl); NoInitVec<uint32_t>().swap(val); NoInitVec<uint32_t>().swap(lo); }
    size_t bytes() const { return 4 * (rmeta.size() + cptr.size() + col.size() + val.size() + lo.size()) + 2 * scl.size(); }
};

// Groups and block pattern of a CSR matrix. A group is a run of up to 6 rows with one column pattern; the columns are cut at
// the same places as the rows, so the matrix must have a symmetric pattern. Returns false when the blocks would hold less
// than minfill of their 36 entries (not such a matrix): keep the scalar format then.
// Rows are sorted by length inside windows of `window` groups, and those with more than `longrow` blocks go to the end.
template <class P, class I>
bool plan_block_q8(size_t n, const P *ptr, const I *col, BlockQ8 &q, double minfill = 0.5, size_t window = 4096, int longrow = 64)
{
    q.n = n;
    q.group.assign(1, 0);
    if (n >= (size_t)1 << 28) return false;
    for (size_t i = 1; i < n; i++) {
        const P a = ptr[i - 1], b = ptr[i], e = ptr[i + 1];
        if (!(e - b == b - a && i - (size_t)q.group.back() < (size_t)BlockQ8::K && std::equal(col + a, col + b, col + b))) q.group.push_back((int32_t)i);
    }
    if (n) q.group.push_back((int32_t)n);
    const std::ptrdiff_t G = (std::ptrdiff_t)q.group.size() - 1;
    q.nbr = (size_t)G;
    std::vector<int32_t> gof(n), len((size_t)G);
    for (std::ptrdiff_t g = 0; g < G; g++) for (int32_t i = q.group[g]; i < q.group[g + 1]; i++) gof[i] = (int32_t)g;
    long long blocks = 0;
#pragma omp parallel for schedule(static) reduction(+ : blocks)
    for (std::ptrdiff_t g = 0; g < G; g++) {
        std::vector<int32_t> b;
        for (P k = ptr[q.group[g]]; k < ptr[q.group[g] + 1]; k++) if (b.empty() || b.back() != gof[col[k]]) b.push_back(gof[col[k]]);
        std::sort(b.begin(), b.end());
        len[g] = (int32_t)(std::unique(b.begin(), b.end()) - b.begin());
        blocks += len[g];
    }
    q.blocks = (size_t)blocks;
    if (!G || (double)ptr[n] < minfill * 36.0 * (double)blocks) return false;
    q.order.clear();
    q.order.reserve((size_t)G);
    std::vector<int32_t> tail;
    for (std::ptrdiff_t g = 0; g < G; g++) (len[g] > longrow ? tail : q.order).push_back((int32_t)g);
    auto longer = [&](int32_t a, int32_t b) { return len[a] > len[b]; };
    for (size_t a = 0; a < q.order.size(); a += std::max<size_t>(1, window))
        std::stable_sort(q.order.begin() + a, q.order.begin() + std::min(q.order.size(), a + std::max<size_t>(1, window)), longer);
    std::stable_sort(tail.begin(), tail.end(), longer);
    q.order.insert(q.order.end(), tail.begin(), tail.end());
    q.nchunk = ((size_t)G + 31) / 32;
    q.rmeta.resize((size_t)G);
    q.cptr.assign(q.nchunk + 1, 0);
    for (size_t r = 0; r < (size_t)G; r++) {
        const int32_t g = q.order[r];
        q.rmeta[r] = q.group[g] | ((q.group[g + 1] - q.group[g]) << 28);
        q.cptr[r / 32 + 1] = std::max(q.cptr[r / 32 + 1], len[g]);
    }
    for (size_t c = 0; c < q.nchunk; c++) q.cptr[c + 1] += q.cptr[c];
    q.slots = std::max<size_t>(1, (size_t)q.cptr[q.nchunk]);
    return true;
}

// Values of S A S without its diagonal, S = diag(s): s = 1/sqrt(a_ii) makes that diagonal 1, which the kernels apply
// themselves in float32, and bounds the rest by 1. Can be called again for new values on the same pattern (a warm update).
template <class P, class I, class V>
void fill_block_q8(const P *ptr, const I *col, const V *val, const float *s, BlockQ8 &q)
{
    q.col.resize(32 * q.slots);
    q.scl.resize(32 * q.slots);
    q.val.resize(32 * BlockQ8::W * q.slots);
    q.lo.resize(32 * BlockQ8::W * q.slots);
    std::vector<int32_t> gof(q.n);
    for (size_t g = 0; g + 1 < q.group.size(); g++) for (int32_t i = q.group[g]; i < q.group[g + 1]; i++) gof[i] = (int32_t)g;
#pragma omp parallel
    {
        std::vector<int32_t> slot(q.nbr, -1), list;
        std::vector<float> acc;
#pragma omp for schedule(static)
        for (std::ptrdiff_t c = 0; c < (std::ptrdiff_t)q.nchunk; c++) {
            const size_t s0 = (size_t)q.cptr[c], s1 = (size_t)q.cptr[c + 1];
            for (size_t l = 0; l < 32; l++) {
                const size_t r = 32 * (size_t)c + l;
                list.clear();
                int32_t r0 = 0;
                if (r < q.nbr) {
                    const int32_t g = q.order[r];
                    r0 = q.group[g];
                    acc.assign(36 * (s1 - s0), 0.0f);
                    for (int32_t i = r0; i < q.group[g + 1]; i++)
                        for (P k = ptr[i]; k < ptr[i + 1]; k++) {
                            const int32_t j = (int32_t)col[k], b = gof[j];
                            if (slot[b] < 0) { slot[b] = (int32_t)list.size(); list.push_back(b); }
                            if (j != i) acc[36 * (size_t)slot[b] + 6 * (i - r0) + (j - q.group[b])] = (float)val[k] * s[i] * s[j];
                        }
                }
                for (size_t t = s0; t < s1; t++) {
                    const size_t o = 32 * t + l;
                    uint32_t w[9] = {0}, wl[9] = {0};
                    q.scl[o] = 0;
                    q.col[o] = r0; // an empty slot reads valid memory and adds nothing
                    if (t - s0 < list.size()) {
                        const float *a = &acc[36 * (t - s0)];
                        float mx = 0.0f;
                        for (int m = 0; m < 36; m++) mx = std::max(mx, std::fabs(a[m]));
                        const uint16_t h = half_ceil(mx / 127.0f);
                        const float inv = h ? 256.0f / half_to_float(h) : 0.0f;
                        for (int m = 0; m < 36; m++) {
                            const int v = (int)std::lrintf(a[m] * inv), hi = (v + 128) >> 8; // |v| <= 127 * 256
                            w[m >> 2] |= (uint32_t)(uint8_t)(int8_t)hi << (8 * (m & 3));
                            wl[m >> 2] |= (uint32_t)(uint8_t)(int8_t)(v - 256 * hi) << (8 * (m & 3));
                        }
                        q.scl[o] = h;
                        q.col[o] = q.group[list[t - s0]];
                    }
                    for (int m = 0; m < 9; m++) { q.val[(9 * t + m) * 32 + l] = w[m]; q.lo[(9 * t + m) * 32 + l] = wl[m]; }
                }
                for (int32_t b : list) slot[b] = -1;
            }
        }
    }
}

// ---------------------------------------------------------------- uint16 connectivity
// One int32 array, so that a kernel takes it in place of the plain connectivity. A record per patch of 64 elements, a
// multiple of 16 bytes long:
//   words 0 to 3   up to four base nodes; word 0 = -(offset of the patch's int32 numbers in this array) when four windows of
//                  16384 nodes do not hold the patch
//   then 64 * npe  uint16: number of the base << 14 | node - base
// followed by the int32 numbers of the patches that need them. (One base and 16 bits left 27 % of the patches of a mesh with
// 10 million dofs in Morton order with int32 numbers: a patch on a boundary of the curve has nodes from two or three places.
// Four bases leave 0.8 %.)
struct PatchConn16 {
    static constexpr int PE = 64; // elements per patch: one work-group
    size_t npatch = 0, nwide = 0;
    NoInitVec<int32_t> a;
    size_t bytes() const { return 4 * a.size(); }
    static constexpr size_t rec(int npe) { return 4 + (size_t)PE * (size_t)npe / 2; } // words per record
};

// conn: E * npe node numbers (npe even), elements in a local order (neighbours close together). Always succeeds; nwide tells
// how many patches needed full numbers. Elements past E in the last patch repeat the first base node.
// team = false: this thread alone, and it leaves no OpenMP state behind; for threads that end (see helper.hpp).
inline void pack_conn16(size_t E, int npe, const int32_t *conn, PatchConn16 &p, bool team = true)
{
    const size_t step = (size_t)PatchConn16::PE * (size_t)npe, tot = E * (size_t)npe, rec = PatchConn16::rec(npe);
    p.npatch = (E + PatchConn16::PE - 1) / PatchConn16::PE;
    std::vector<int32_t> base(4 * p.npatch); // base[4 k] < 0: wide
    size_t nw = 0;
#pragma omp parallel for schedule(static) reduction(+ : nw) if (team)
    for (std::ptrdiff_t k = 0; k < (std::ptrdiff_t)p.npatch; k++) {
        const int32_t *c = conn + (size_t)k * step;
        const size_t n = std::min(tot, ((size_t)k + 1) * step) - (size_t)k * step;
        int32_t *b = &base[4 * (size_t)k], from = 0;
        int nb = 0;
        for (;; nb++) { // the lowest node that no window holds yet starts the next window
            int32_t lo = INT32_MAX;
            for (size_t i = 0; i < n; i++) lo = std::min(lo, c[i] >= from ? c[i] : INT32_MAX);
            if (lo == INT32_MAX || nb == 4) break;
            b[nb] = lo;
            from = lo + 16384;
        }
        const bool wide = nb == 4 && std::any_of(c, c + n, [&](int32_t v) { return v >= from; });
        for (int i = nb; i < 4; i++) b[i] = b[0];
        if (wide) { b[0] = -1; b[1] = b[2] = b[3] = 0; }
        nw += wide;
    }
    p.nwide = nw;
    p.a.resize(p.npatch * rec + nw * step);
    size_t at = p.npatch * rec;
    for (size_t k = 0; k < p.npatch; k++) if (base[4 * k] < 0) { base[4 * k] = -(int32_t)at; at += step; }
#pragma omp parallel for schedule(static) if (team)
    for (std::ptrdiff_t k = 0; k < (std::ptrdiff_t)p.npatch; k++) {
        const int32_t *c = conn + (size_t)k * step, *b = &base[4 * (size_t)k];
        const size_t n = std::min(tot, ((size_t)k + 1) * step) - (size_t)k * step;
        int32_t *r = p.a.data() + (size_t)k * rec;
        std::copy(b, b + 4, r);
        if (b[0] >= 0) {
            auto code = [&](size_t i) -> uint32_t {
                if (i >= n) return 0;
                const int32_t v = c[i];
                const uint32_t w = (uint32_t)(b[1] > b[0] && v >= b[1]) + (uint32_t)(b[2] > b[0] && v >= b[2]) + (uint32_t)(b[3] > b[0] && v >= b[3]);
                return w << 14 | (uint32_t)(v - b[w]);
            };
            for (size_t i = 0; i < step / 2; i++) r[4 + i] = (int32_t)(code(2 * i) | code(2 * i + 1) << 16);
        } else {
            std::fill(r + 4, r + rec, 0);
            int32_t *w = p.a.data() + (size_t)(-(int64_t)b[0]);
            for (size_t i = 0; i < step; i++) w[i] = c[std::min(i, n - 1)];
        }
    }
}

} // namespace qpack
} // namespace fs
