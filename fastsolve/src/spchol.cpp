// Multifrontal sparse Cholesky: see spchol.hpp for the sources and the interface.
//
// Symbolic part, on the graph of the nodes (rows with the same columns): nested dissection (spchol_order.hpp), elimination
// tree, column counts, supernodes, amalgamation of children into parents where a cost model says it pays, and the row list
// of every supernode, from here on called a front.
//
// Numeric part: a front is a dense lower trapezoid of its w columns, which are the columns of L, and the m x m update
// matrix behind them. It takes the entries of A and the update matrices of its children, factors its columns and leaves
// its update matrix to its parent. All dense work goes through one micro kernel of 2 vectors x 6 columns.
//
// Threads: a subtree of the elimination tree is one task. A large front above the subtrees is cut into square tiles, whose
// tasks (assemble a column of tiles, factor a diagonal tile, solve a tile, update a tile) run as soon as their inputs are
// there. An entry gets its updates in an order that the pattern fixes, so every thread count gives the same bits.
#include "spchol.hpp"

#include <algorithm>
#include <numeric>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <omp.h>
#include "simd.hpp"
#include "spchol_order.hpp"

// Test builds (-DFS_CHOL_TIMES) print where the threads' time goes. FS_LAP(x): the time since the last lap was spent on x.
#ifdef FS_CHOL_TIMES
#include <cstdio>
namespace fs {
enum { L_CLEAR, L_ASSEMBLE, L_ADD, L_POTRF, L_TRSM, L_PACK, L_UPDATE, L_WAIT, L_REST, L_N };
struct CholLaps { double t[3][L_N], flops[3], fronts[3]; unsigned long long last; }; // subtrees, small fronts above, tiles
static thread_local CholLaps chol_laps;
static thread_local int chol_part;
static void chol_lap_at(int x) { const unsigned long long t = fs::ticks(); chol_laps.t[chol_part][x] += (double)(t - chol_laps.last); chol_laps.last = t; }
}
#define FS_LAP(x) chol_lap_at(x)
#define FS_PART(p) chol_part = p
#define FS_FLOPS(w, m) chol_laps.flops[chol_part] += (double)(w) * (w) * (w) / 3 + (double)(m) * (w) * ((w) + (m)), chol_laps.fronts[chol_part]++
#else
#define FS_LAP(x) (void)0
#define FS_PART(p) (void)0
#define FS_FLOPS(w, m) (void)0
#endif

namespace fs {
#ifdef FS_CHOL_TUNE // tests/chol_tune.cpp: other orderings
void chol_order(int n, const int *ptr, const int *adj, const int *vw, std::vector<int> &ord, CholTeam team, int nt,
                std::vector<CholPart> *parts);
#endif
namespace {

constexpr int NR = 6;          // columns of the micro kernel
constexpr int BLOCK = 96;      // columns that one thread factors before it updates the rest of a front
constexpr int TILE = 192;      // side of a tile of a large front, BLOCK in a front of less than 7 tiles; a multiple of NR and of MR
constexpr double TILED = 2e7;  // w (w + m)^2 of a front that is worth tiles
constexpr int SUBTREES = 48;   // a subtree of the parallel part holds at most 1 / SUBTREES of the work
constexpr int PAD = 16;        // free entries behind arrays: a kernel may read or rewrite that far past the last row

// How a kernel leaves the lanes behind the last row: written back as they were, or not even written, because another thread
// may be at work there.
enum { keep, untouched };

template <class T> struct CholKernels { // spchol_kernels.inl for one instruction set
    int W; // numbers in a vector
    int (*potrf)(T *, std::ptrdiff_t, int);
    void (*trsm)(T *, std::ptrdiff_t, int, int, int, const T *);
    int (*potrf_shared)(T *, std::ptrdiff_t, int); // shared: other threads work on the rows behind
    void (*trsm_shared)(T *, std::ptrdiff_t, int, int, int, const T *);
    void (*pack_a)(const T *, std::ptrdiff_t, int, int, T *);
    void (*update_tile)(T *, const CholSlabs &, int, int, int, int, bool, const T *, const T *, int, bool);
    void (*solve_rows)(T *, const CholSlabs &, int, int, int, int, const T *, T *, bool);
    void (*pack_b_of_a)(const T *, int, int, int, int, T *);
    void (*update_block)(T *, std::ptrdiff_t, int, int, int, int, int, const T *, const T *, int, int, int);
};

inline __m256i lane_mask32(int k) // first k of 8 lanes
{
    alignas(32) static const int t[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    return _mm256_loadu_si256((const __m256i *)(t + 8 - k));
}

struct F8 { // 8 floats
    typedef __m256 V, M;
    static constexpr int W = 8;
    static V zero() { return _mm256_setzero_ps(); }
    static V load(const float *p) { return _mm256_loadu_ps(p); }
    static void store(float *p, V a) { _mm256_storeu_ps(p, a); }
    static void store(float *p, V a, V m) { _mm256_maskstore_ps(p, _mm256_castps_si256(m), a); }
    static V bc(const float *p) { return _mm256_broadcast_ss(p); }
    static V fma(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
    static V fnma(V a, V b, V c) { return _mm256_fnmadd_ps(a, b, c); }
    static V mul(V a, V b) { return _mm256_mul_ps(a, b); }
    static V add(V a, V b) { return _mm256_add_ps(a, b); }
    static V sub(V a, V b) { return _mm256_sub_ps(a, b); }
    static V mask(int k) { return _mm256_castsi256_ps(lane_mask32(k)); }
    static V blend(V a, V b, V m) { return _mm256_blendv_ps(a, b, m); } // b where m
    static V band(V a, V m) { return _mm256_and_ps(a, m); }
};
struct F4 { // 4 floats
    typedef __m128 V, M;
    static constexpr int W = 4;
    static V zero() { return _mm_setzero_ps(); }
    static V load(const float *p) { return _mm_loadu_ps(p); }
    static void store(float *p, V a) { _mm_storeu_ps(p, a); }
    static V bc(const float *p) { return _mm_broadcast_ss(p); }
    static V fma(V a, V b, V c) { return _mm_fmadd_ps(a, b, c); }
    static V fnma(V a, V b, V c) { return _mm_fnmadd_ps(a, b, c); }
    static V mul(V a, V b) { return _mm_mul_ps(a, b); }
    static V add(V a, V b) { return _mm_add_ps(a, b); }
    static V sub(V a, V b) { return _mm_sub_ps(a, b); }
    static V mask(int k) { return _mm_castsi128_ps(_mm256_castsi256_si128(lane_mask32(k))); }
    static V band(V a, V m) { return _mm_and_ps(a, m); }
};
struct D4 { // 4 doubles
    typedef __m256d V, M;
    static constexpr int W = 4;
    static V zero() { return _mm256_setzero_pd(); }
    static V load(const double *p) { return _mm256_loadu_pd(p); }
    static void store(double *p, V a) { _mm256_storeu_pd(p, a); }
    static void store(double *p, V a, V m) { _mm256_maskstore_pd(p, _mm256_castpd_si256(m), a); }
    static V bc(const double *p) { return _mm256_broadcast_sd(p); }
    static V fma(V a, V b, V c) { return _mm256_fmadd_pd(a, b, c); }
    static V fnma(V a, V b, V c) { return _mm256_fnmadd_pd(a, b, c); }
    static V mul(V a, V b) { return _mm256_mul_pd(a, b); }
    static V add(V a, V b) { return _mm256_add_pd(a, b); }
    static V sub(V a, V b) { return _mm256_sub_pd(a, b); }
    static V mask(int k) { return _mm256_castsi256_pd(lane_mask32(2 * k)); }
    static V blend(V a, V b, V m) { return _mm256_blendv_pd(a, b, m); }
    static V band(V a, V m) { return _mm256_and_pd(a, m); }
};
namespace k256 {
template <class T> struct Simd;
template <> struct Simd<float> { typedef F8 S; typedef F4 Q; };   // S: the kernels' vector, Q: 4 lanes for scattered rows
template <> struct Simd<double> { typedef D4 S; typedef D4 Q; };

#include "spchol_kernels.inl"
} // namespace k256

// The same with vectors of 64 bytes, for processors that have them.
#if !FS_X86 && !defined(FS_CHOL_NO512)
#define FS_CHOL_NO512
#endif
#ifndef FS_CHOL_NO512
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx512f")
#endif
namespace k512 {
#define FS_OP static inline __attribute__((always_inline))
struct F16 { // 16 floats
    typedef __m512 V;
    typedef __mmask16 M;
    static constexpr int W = 16;
    FS_OP V zero() { return _mm512_setzero_ps(); }
    FS_OP V load(const float *p) { return _mm512_loadu_ps(p); }
    FS_OP void store(float *p, V a) { _mm512_storeu_ps(p, a); }
    FS_OP void store(float *p, V a, M m) { _mm512_mask_storeu_ps(p, m, a); }
    FS_OP V bc(const float *p) { return _mm512_set1_ps(*p); }
    FS_OP V fma(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
    FS_OP V fnma(V a, V b, V c) { return _mm512_fnmadd_ps(a, b, c); }
    FS_OP V mul(V a, V b) { return _mm512_mul_ps(a, b); }
    FS_OP V sub(V a, V b) { return _mm512_sub_ps(a, b); }
    FS_OP M mask(int k) { return (M)((1u << k) - 1); }
    FS_OP V blend(V a, V b, M m) { return _mm512_mask_blend_ps(m, a, b); }
};
struct D8 { // 8 doubles
    typedef __m512d V;
    typedef __mmask8 M;
    static constexpr int W = 8;
    FS_OP V zero() { return _mm512_setzero_pd(); }
    FS_OP V load(const double *p) { return _mm512_loadu_pd(p); }
    FS_OP void store(double *p, V a) { _mm512_storeu_pd(p, a); }
    FS_OP void store(double *p, V a, M m) { _mm512_mask_storeu_pd(p, m, a); }
    FS_OP V bc(const double *p) { return _mm512_set1_pd(*p); }
    FS_OP V fma(V a, V b, V c) { return _mm512_fmadd_pd(a, b, c); }
    FS_OP V fnma(V a, V b, V c) { return _mm512_fnmadd_pd(a, b, c); }
    FS_OP V mul(V a, V b) { return _mm512_mul_pd(a, b); }
    FS_OP V sub(V a, V b) { return _mm512_sub_pd(a, b); }
    FS_OP M mask(int k) { return (M)((1u << k) - 1); }
    FS_OP V blend(V a, V b, M m) { return _mm512_mask_blend_pd(m, a, b); }
};
#undef FS_OP
template <class T> struct Simd;
template <> struct Simd<float> { typedef F16 S; };
template <> struct Simd<double> { typedef D8 S; };
#include "spchol_kernels.inl"
} // namespace k512
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

inline bool has_avx512() // the processor has AVX-512F and the system keeps its registers
{
    auto id = [](unsigned leaf, unsigned r[4]) { __asm__ volatile("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(0)); };
    unsigned r[4], lo, hi;
    id(0, r);
    if (r[0] < 7) return false;
    id(1, r);
    if (!(r[2] >> 27 & 1)) return false;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 0xe6) != 0xe6) return false;
    id(7, r);
    return r[1] >> 16 & 1;
}
#endif

using namespace k256;

template <class T> const CholKernels<T> &kernels() // the widest this processor has; the same for the life of the process
{
#ifndef FS_CHOL_NO512
    static const CholKernels<T> t = has_avx512() ? k512::table<T>() : k256::table<T>();
#else
    static const CholKernels<T> t = k256::table<T>();
#endif
    return t;
}

template <class T> inline int lead(int nr) // leading dimension for nr rows: at least W - 1 rows of padding, whole vectors
{
    const int W = kernels<T>().W;
    const int l = (nr + 2 * W - 2) / W * W;
    return l % 512 ? l : l + W; // columns a multiple of 2 KB apart share cache sets
}

struct Run { int src, len, dst; }; // rows of an update matrix that are contiguous in the parent's front

template <class T> inline void add_run(T *y, const T *z, int len) // y += z; up to a vector behind y is written back
{
    typedef typename Simd<T>::S S;
    typedef typename Simd<T>::Q Q;
    constexpr int W = S::W;
    int i = 0;
    for (; i + W <= len; i += W) S::store(y + i, S::add(S::load(y + i), S::load(z + i)));
    const int r = len - i;
    if (r > Q::W) S::store(y + i, S::add(S::load(y + i), S::band(S::load(z + i), S::mask(r))));
    else if (r > 0) Q::store(y + i, Q::add(Q::load(y + i), Q::band(Q::load(z + i), Q::mask(r))));
}

template <class T> inline T *aligned(NoInitVec<T> &v) { return (T *)(((uintptr_t)v.data() + 63) & ~(uintptr_t)63); }

// The update matrix of a front with m rows below: its lower triangle.
template <class T> struct Lower : CholSlabs {
    explicit Lower(int m) : CholSlabs{m > 6 * TILE ? TILE : m > 256 || kernels<T>().W > 8 ? BLOCK : BLOCK / 2, lead<T>(m)} {}
};

// Memory for the update matrices that leave a subtree, for the work space of the subtrees and for packed tiles. L is there
// from the start, but the columns of a front are not in use before all fronts below it are finished: what is done with
// before front h starts, lies in the columns of h or of a front above it, in the lowest one with room. Only the rest takes
// memory of its own, given back as soon as it is free.
template <class T> class Pool {
    struct Block { T *p; void *raw; size_t n; int kind, host; }; // host: the front in whose columns it lies, or -1
    struct Span { T *a, *b; };
    std::vector<Block> all;
    std::vector<std::vector<Span>> taken; // [fronts] in use in its columns, ascending
    T *l;
    const int64_t *xp;
    const int *par;
    SpinLock mu;
    size_t held = 0, most = 0;
public:
    enum { MATRIX, ARENA, PACKED, KINDS };
    size_t by[KINDS] = {}, at_most[KINDS] = {}, inside = 0; // held outside of L, that at its most, all that went into L
    Pool(T *l_, const std::vector<int64_t> &at, const std::vector<int> &parent) : taken(parent.size()), l(l_), xp(at.data()), par(parent.data()) {}
    T *get(size_t need, int kind, int h) // h: the first front that may hold it, -1: none
    {
        need = (need + 2 * PAD - 1) / PAD * PAD;
        mu.lock();
        for (; h >= 0; h = par[h]) {
            T *at = (T *)(((uintptr_t)(l + xp[h]) + 63) & ~(uintptr_t)63), *const end = l + xp[h + 1];
            if (end - at < (std::ptrdiff_t)need) continue;
            std::vector<Span> &v = taken[(size_t)h];
            size_t i = 0;
            for (; i < v.size() && v[i].a - at < (std::ptrdiff_t)need; i++) at = v[i].b;
            if (i == v.size() && end - at < (std::ptrdiff_t)need) continue;
            v.insert(v.begin() + (std::ptrdiff_t)i, {at, at + need});
            all.push_back({at, nullptr, need, kind, h});
            inside += need;
            mu.unlock();
            return at;
        }
        mu.unlock();
        void *raw = ::operator new(need * sizeof(T) + 64);
        T *p = (T *)(((uintptr_t)raw + 63) & ~(uintptr_t)63);
        mu.lock();
        all.push_back({p, raw, need, kind, -1});
        held += need;
        by[kind] += need;
        if (held > most) { most = held; std::copy(by, by + KINDS, at_most); }
        mu.unlock();
        return p;
    }
    void put(T *p)
    {
        void *raw = nullptr;
        mu.lock();
        for (size_t i = all.size(); i-- > 0;) {
            const Block b = all[i];
            if (b.p != p) continue;
            if (b.host < 0) { raw = b.raw; held -= b.n; by[b.kind] -= b.n; }
            else {
                std::vector<Span> &v = taken[(size_t)b.host];
                for (size_t k = 0; k < v.size(); k++) if (v[k].a == p) { v.erase(v.begin() + (std::ptrdiff_t)k); break; }
            }
            all[i] = all.back();
            all.pop_back();
            break;
        }
        mu.unlock();
        ::operator delete(raw);
    }
    size_t used() { mu.lock(); const size_t h = held; mu.unlock(); return h; } // outside of L
    size_t peak() const { return most; }
    ~Pool() { for (Block &b : all) ::operator delete(b.raw); }
};

} // namespace

// ---------------------------------------------------------------- symbolic part

// Seconds, up to a factor, that a supernode of w columns with m rows below costs: a constant, the scattered update of
// m^2 / 2 entries, the arithmetic, and the entries of L (memory, and two passes per solve).
static inline double node_cost(double w, double m)
{
    return 150 + 0.1 * m * m + 0.012 * (w * w * w / 3 + m * w * (w + m)) + 1.0 * w * (0.5 * w + m);
}

template <class T> void SpChol<T>::analyze(int n_, const int *ptr, const int *col, CholTeam team, int nt)
{
    // nodes: up to 16 consecutive rows with the same columns
    std::vector<int> bs, node((size_t)n_);
    std::vector<char> same((size_t)n_, 0); // as the row before
    const CholTeam few = n_ < 5000 ? CholTeam::one : team;
    chol_team(few, nt, [&](int me, int threads) {
        for (int i = std::max(1, chol_share(ptr, n_, me, threads)), e = chol_share(ptr, n_, me + 1, threads); i < e; i++) {
            const int len = ptr[i + 1] - ptr[i];
            same[(size_t)i] = ptr[i] - ptr[i - 1] == len && !std::memcmp(col + ptr[i - 1], col + ptr[i], (size_t)len * sizeof(int));
        }
    });
    bs.reserve((size_t)n_ / 3 + 2);
    for (int i = 0; i < n_; i++) {
        if (bs.empty() || !same[(size_t)i] || i - bs.back() == 16) bs.push_back(i);
        node[(size_t)i] = (int)bs.size() - 1;
    }
    const int nb = (int)bs.size();
    bs.push_back(n_);
    // graph of the nodes
    std::vector<int> gp((size_t)nb + 1, 0);
    NoInitVec<int> gi;
    std::vector<std::vector<int>> part((size_t)chol_threads(few, nt));
    auto begin = [&](int me, int threads) { const int r = chol_share(ptr, n_, me, threads); return r < n_ ? node[(size_t)r] : nb; };
    chol_team(few, nt, [&](int me, int threads) {
        std::vector<int> mark((size_t)nb, -1), &o = part[(size_t)me];
        o.reserve((size_t)(ptr[n_] / 6 / threads + nb));
        for (int b = begin(me, threads), e = begin(me + 1, threads); b < e; b++) {
            const int r = bs[(size_t)b];
            const size_t was = o.size();
            for (int k = ptr[r], before = -1; k < ptr[r + 1]; k++) {
                const int g = node[(size_t)col[k]];
                if (g == before) continue;
                before = g;
                if (mark[(size_t)g] != b) { mark[(size_t)g] = b; o.push_back(g); }
            }
            gp[(size_t)b + 1] = (int)(o.size() - was);
        }
    });
    for (int b = 0; b < nb; b++) gp[(size_t)b + 1] += gp[(size_t)b];
    gi.resize((size_t)gp[(size_t)nb]);
    chol_team(few, nt, [&](int me, int threads) {
        const std::vector<int> &o = part[(size_t)me];
        std::copy(o.begin(), o.end(), gi.begin() + gp[(size_t)begin(me, threads)]);
    });
    vb.clear();
    block_of.clear();
    symbolic(nb, bs.data(), gp.data(), gi.data(), team, nt);
}

template <class T> void SpChol<T>::analyze(int nb, const int *bs, const int *bp, const int *bc, CholTeam team, int nt)
{
    vb.assign((size_t)nb + 1, 0);
    block_of.resize((size_t)bs[nb]);
    chol_team(nb < 1500 ? CholTeam::one : team, nt, [&](int me, int threads) {
        for (int b = chol_share(bp, nb, me, threads), e = chol_share(bp, nb, me + 1, threads); b < e; b++) {
            int len = 0;
            for (int k = bp[b]; k < bp[b + 1]; k++) len += bs[bc[k] + 1] - bs[bc[k]];
            vb[(size_t)b + 1] = (int64_t)len * (bs[b + 1] - bs[b]);
            for (int r = bs[b]; r < bs[b + 1]; r++) block_of[(size_t)r] = b;
        }
    });
    for (int b = 0; b < nb; b++) vb[(size_t)b + 1] += vb[(size_t)b];
    symbolic(nb, bs, bp, bc, team, nt);
}

// Node b has the rows bs[b] .. bs[b + 1] and is coupled with the nodes bc[bp[b]] .. bc[bp[b + 1]].
template <class T> void SpChol<T>::symbolic(int nb, const int *bs, const int *bp, const int *bc, CholTeam team, int nt)
{
    n = bs[nb];
    xs.clear();
    piv.clear();
    outside.clear();
    bad_piv = -1;
    std::vector<int> nd, vw((size_t)nb); // nd: place in the nested dissection -> node; vw: rows of a node
    const CholTeam few = nb < 1500 ? CholTeam::one : team;
    for (int b = 0; b < nb; b++) vw[(size_t)b] = bs[b + 1] - bs[b];
    std::vector<CholPart> parts;
    chol_lap("graph");
#ifdef FS_CHOL_TUNE
    chol_order(nb, bp, bc, vw.data(), nd, few, nt, &parts);
#else
    nested_dissection(nb, bp, bc, vw.data(), nd, few, nt, nd::Param(), &parts);
#endif
    chol_lap("order");
    // From here on a node goes by its place in the nested dissection, which keeps neighbours close in memory: its graph.
    // Node i has its neighbours before i in gi[gp[i] .. lo[i]) and those behind it in gi[hi[i] .. gp[i + 1]). The orders to
    // come, all postorders of the elimination tree, keep that: a neighbour before i lies below i in the tree.
    std::vector<int> gp((size_t)nb + 1, 0), lo((size_t)nb), hi((size_t)nb), pos((size_t)nb), ord((size_t)nb); // ord: place -> node, pos: node -> place
    NoInitVec<int> gi;
    gi.resize((size_t)bp[nb]);
    for (int i = 0; i < nb; i++) {
        const int b = nd[(size_t)i];
        pos[(size_t)b] = i;
        vw[(size_t)i] = bs[b + 1] - bs[b];
        gp[(size_t)i + 1] = gp[(size_t)i] + bp[b + 1] - bp[b];
    }
    chol_team(few, nt, [&](int me, int threads) {
        for (int i = chol_share(gp.data(), nb, me, threads), e = chol_share(gp.data(), nb, me + 1, threads); i < e; i++) {
            const int b = nd[(size_t)i];
            int *a = gi.data() + gp[(size_t)i], *z = gi.data() + gp[(size_t)i + 1] - 1;
            for (int k = bp[b]; k < bp[b + 1]; k++) { // each side grows from its end, the free places are a .. z
                const int q = pos[(size_t)bc[k]];
                *a = q; *z = q;
                a += q < i; z -= q > i;
            }
            lo[(size_t)i] = (int)(a - gi.data());
            hi[(size_t)i] = (int)(z - gi.data()) + 1;
        }
    });
    for (int i = 0; i < nb; i++) pos[(size_t)i] = ord[(size_t)i] = i;

    // elimination tree (Liu): the parts of the dissection side by side, then the rest; the same tree numbered in postorder
    std::vector<int> par((size_t)nb, -1), anc((size_t)nb, -1);
    auto climb = [&](int j, int from) { // false: a neighbour before from
        for (int k = gp[(size_t)j]; k < lo[(size_t)j]; k++) {
            int i = gi[(size_t)k];
            if (i < from) return false;
            while (i >= 0 && i < j) {
                const int up_ = anc[(size_t)i];
                anc[(size_t)i] = j;
                if (up_ < 0) par[(size_t)i] = j;
                i = up_;
            }
        }
        return true;
    };
    if (!parts.empty()) {
        std::atomic<int> turn{0};
        std::atomic<bool> closed{true};
        chol_team(few, nt, [&](int, int) {
            for (int q; (q = turn.fetch_add(1)) < (int)parts.size();)
                for (int j = parts[(size_t)q].lo; j < parts[(size_t)q].hi; j++)
                    if (!climb(j, parts[(size_t)q].lo)) { closed = false; break; }
        });
        if (!closed) { // a pattern that is not symmetric
            parts.clear();
            std::fill(par.begin(), par.end(), -1);
            std::fill(anc.begin(), anc.end(), -1);
        }
    }
    parts.push_back({nb, nb});
    int from = 0;
    for (const CholPart &q : parts) { for (int j = from; j < q.lo; j++) climb(j, 0); from = q.hi; }
    std::vector<int> head, next, post, stack;
    auto postorder = [&](int m, const std::vector<int> &parent) { // post: place in the new order -> old number
        head.assign((size_t)m + 1, -1); // m: the roots
        next.assign((size_t)m, -1);
        post.clear();
        for (int j = m - 1; j >= 0; j--) {
            const int q = parent[(size_t)j] < 0 ? m : parent[(size_t)j];
            next[(size_t)j] = head[(size_t)q];
            head[(size_t)q] = j;
        }
        stack.clear();
        for (int r = head[(size_t)m]; r >= 0; r = next[(size_t)r]) {
            stack.push_back(r);
            while (!stack.empty()) {
                const int j = stack.back(), c = head[(size_t)j];
                if (c >= 0) { head[(size_t)j] = next[(size_t)c]; stack.push_back(c); }
                else { post.push_back(j); stack.pop_back(); }
            }
        }
    };
    postorder(nb, par);
    {
        std::vector<int> inv((size_t)nb), o2((size_t)nb), p2((size_t)nb);
        for (int i = 0; i < nb; i++) inv[(size_t)post[(size_t)i]] = i;
        for (int i = 0; i < nb; i++) {
            const int o = post[(size_t)i];
            o2[(size_t)i] = ord[(size_t)o];
            p2[(size_t)i] = par[(size_t)o] < 0 ? -1 : inv[(size_t)par[(size_t)o]];
        }
        ord.swap(o2);
        par.swap(p2);
        for (int i = 0; i < nb; i++) pos[(size_t)ord[(size_t)i]] = i;
    }
    std::vector<int> rw((size_t)nb); // rows of A
    for (int j = 0; j < nb; j++) rw[(size_t)j] = vw[(size_t)ord[(size_t)j]];
    auto wt = [&](int j) { return rw[(size_t)j]; };

    // column counts in rows of A (Gilbert, Ng, Peyton): row i's columns are the paths from the leaves of its row subtree to
    // i; a leaf adds the weight of row i, the meeting point of two leaves takes it away again. Whole subtrees are counted side
    // by side, each as if it stood alone. Then the columns above them follow, and a subtree is one leaf there: what row i
    // outside meets in it ends in its root.
    std::vector<int> cc((size_t)nb, 0);
    {
        std::vector<int> fst((size_t)nb, -1), set((size_t)nb);
        for (int j = 0; j < nb; j++) {
            set[(size_t)j] = j;
            if (fst[(size_t)j] < 0) { fst[(size_t)j] = j; cc[(size_t)j] += wt(j); } // a leaf of the tree
            const int p = par[(size_t)j];
            if (p >= 0 && fst[(size_t)p] < 0) fst[(size_t)p] = fst[(size_t)j];
        }
        auto meet = [&](int q) { // the first node above q, or q, that is not done
            int r = q;
            while (r != set[(size_t)r]) r = set[(size_t)r];
            while (q != r) { const int t = set[(size_t)q]; set[(size_t)q] = r; q = t; }
            return r;
        };
        // column j of a subtree that ends in column end; out: the rows it has behind that
        auto column = [&](int j, int end, std::vector<int> &last, std::vector<int> &prev, std::vector<int> &out) {
            const int b = ord[(size_t)j], p = par[(size_t)j], f = fst[(size_t)j];
            if (p >= 0 && p <= end) cc[(size_t)p] -= wt(j);
            for (int k = hi[(size_t)b]; k < gp[(size_t)b + 1]; k++) {
                const int i = pos[(size_t)gi[(size_t)k]];
                if (i <= j || f <= last[(size_t)i]) continue; // not a leaf of row i's subtree
                if (i > end && last[(size_t)i] < 0) out.push_back(i);
                last[(size_t)i] = f;
                cc[(size_t)j] += wt(i);
                if (prev[(size_t)i] >= 0) cc[(size_t)meet(prev[(size_t)i])] -= wt(i);
                prev[(size_t)i] = j;
            }
            if (p >= 0 && p <= end) set[(size_t)j] = p;
        };
        const int threads_ = chol_threads(few, nt), most = threads_ > 1 ? nb / (3 * threads_) : 0;
        auto size = [&](int j) { return j - fst[(size_t)j] + 1; };
        std::vector<int> tops; // the last columns of the subtrees
        for (int j = 0; j < nb && most; j++)
            if (size(j) <= most && size(j) >= 64 && (par[(size_t)j] < 0 || size(par[(size_t)j]) > most)) tops.push_back(j);
        std::vector<std::vector<int>> outs(tops.size());
        std::atomic<int> turn{0};
        if (!tops.empty())
            chol_team(few, nt, [&](int, int) {
                std::vector<int> last((size_t)nb, -1), prev((size_t)nb, -1), out;
                for (int q; (q = turn.fetch_add(1)) < (int)tops.size();) {
                    const int end = tops[(size_t)q];
                    out.clear();
                    for (int j = fst[(size_t)end]; j <= end; j++) column(j, end, last, prev, out);
                    for (int i : out) last[(size_t)i] = prev[(size_t)i] = -1;
                    outs[(size_t)q] = out;
                }
            });
        std::vector<int> last((size_t)nb, -1), prev((size_t)nb, -1), none;
        size_t q = 0;
        for (int j = 0; j < nb; j++) {
            if (q == tops.size() || fst[(size_t)tops[q]] != j) { column(j, nb, last, prev, none); continue; }
            const int end = tops[q], p = par[(size_t)end];
            for (int i : outs[q]) {
                if (prev[(size_t)i] >= 0) cc[(size_t)meet(prev[(size_t)i])] -= wt(i);
                last[(size_t)i] = j;
                prev[(size_t)i] = end;
            }
            if (p >= 0) { cc[(size_t)p] -= wt(end); set[(size_t)end] = p; }
            j = end;
            q++;
        }
        for (int j = 0; j < nb; j++)
            if (par[(size_t)j] >= 0) cc[(size_t)par[(size_t)j]] += cc[(size_t)j];
    }

    chol_lap("tree, counts");

    // supernodes: chains of columns with the same rows
    std::vector<int> sfirst, sw, sm, spar, snode((size_t)nb); // first node, columns, rows below, parent
    for (int j = 0; j < nb; j++) {
        if (j && par[(size_t)j - 1] == j && cc[(size_t)j - 1] == cc[(size_t)j] + wt(j - 1)) sw.back() += wt(j);
        else { sfirst.push_back(j); sw.push_back(wt(j)); }
        snode[(size_t)j] = (int)sfirst.size() - 1;
    }
    const int ns0 = (int)sfirst.size();
    sfirst.push_back(nb);
    sm.resize((size_t)ns0);
    spar.resize((size_t)ns0);
    for (int s = 0; s < ns0; s++) {
        sm[(size_t)s] = cc[(size_t)sfirst[(size_t)s]] - sw[(size_t)s];
        const int p = par[(size_t)sfirst[(size_t)s + 1] - 1];
        spar[(size_t)s] = p < 0 ? -1 : snode[(size_t)p];
    }
    // amalgamation: a child whose merger with its parent costs less than the two of them
    std::vector<int> into((size_t)ns0); // supernode -> the one it was merged into (itself: kept)
    {
        std::vector<std::vector<int>> kids((size_t)ns0);
        for (int s = 0; s < ns0; s++) into[(size_t)s] = s;
        for (int s = 0; s < ns0; s++) if (spar[(size_t)s] >= 0) kids[(size_t)spar[(size_t)s]].push_back(s);
        for (int s = 0; s < ns0; s++) {
            std::vector<int> &k = kids[(size_t)s];
            std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return sw[(size_t)a] + sm[(size_t)a] > sw[(size_t)b] + sm[(size_t)b]; });
            std::vector<int> keep;
            for (size_t i = 0; i < k.size(); i++) {
                const int c = k[i];
                const double w0 = sw[(size_t)s], m0 = sm[(size_t)s], w1 = sw[(size_t)c], m1 = sm[(size_t)c];
                if (node_cost(w0 + w1, m0) < node_cost(w0, m0) + node_cost(w1, m1)) {
                    into[(size_t)c] = s;
                    sw[(size_t)s] += sw[(size_t)c];
                    for (int g : kids[(size_t)c]) { spar[(size_t)g] = s; keep.push_back(g); }
                } else keep.push_back(c);
            }
            k.swap(keep);
        }
        for (int s = ns0 - 1; s >= 0; s--) if (into[(size_t)s] != s) into[(size_t)s] = into[(size_t)into[(size_t)s]];
    }
    // the kept supernodes in postorder of their tree, their nodes in the old order
    std::vector<int> kept, idx((size_t)ns0, -1), kpar;
    for (int s = 0; s < ns0; s++) if (into[(size_t)s] == s) { idx[(size_t)s] = (int)kept.size(); kept.push_back(s); }
    const int ns = (int)kept.size();
    for (int s : kept) kpar.push_back(spar[(size_t)s] < 0 ? -1 : idx[(size_t)into[(size_t)spar[(size_t)s]]]);
    postorder(ns, kpar);
    std::vector<int> place((size_t)ns), sn((size_t)nb), nfirst((size_t)ns + 1, 0), spar2((size_t)ns), below((size_t)ns), width((size_t)ns);
    for (int i = 0; i < ns; i++) place[(size_t)post[(size_t)i]] = i;
    for (int i = 0; i < ns; i++) {
        const int k = post[(size_t)i];
        spar2[(size_t)i] = kpar[(size_t)k] < 0 ? -1 : place[(size_t)kpar[(size_t)k]];
        below[(size_t)i] = sm[(size_t)kept[(size_t)k]];
        width[(size_t)i] = sw[(size_t)kept[(size_t)k]];
    }
    {
        std::vector<int> o2((size_t)nb), at;
        for (int j = 0; j < nb; j++) nfirst[(size_t)place[(size_t)idx[(size_t)into[(size_t)snode[(size_t)j]]]] + 1]++;
        for (int s = 0; s < ns; s++) nfirst[(size_t)s + 1] += nfirst[(size_t)s];
        at.assign(nfirst.begin(), nfirst.end() - 1);
        for (int j = 0; j < nb; j++) {
            const int s = place[(size_t)idx[(size_t)into[(size_t)snode[(size_t)j]]]], i = at[(size_t)s]++;
            o2[(size_t)i] = ord[(size_t)j];
            sn[(size_t)i] = s;
        }
        ord.swap(o2);
        for (int i = 0; i < nb; i++) pos[(size_t)ord[(size_t)i]] = i;
    }
    // rows of A in the order of L
    perm.resize((size_t)n);
    iperm.resize((size_t)n);
    std::vector<int> dof((size_t)nb + 1, 0); // first row of a node in that order
    for (int i = 0, k = 0; i < nb; i++) {
        const int b = nd[(size_t)ord[(size_t)i]];
        for (int r = bs[b]; r < bs[b + 1]; r++, k++) { perm[(size_t)k] = r; iperm[(size_t)r] = k; }
        dof[(size_t)i + 1] = k;
    }
    chol_lap("supernodes");
    // The rows of the fronts: the supernode's own ones, then below them row i for every supernode on the paths from i's
    // neighbours up to its own. The rows come in ascending order, so the lists are sorted. Each thread fills the supernodes
    // of some subtrees, from their own rows and then from those above all subtrees; one of them the supernodes up there too.
    const char *asym = "sparse Cholesky: the pattern of the matrix is not symmetric";
    first.resize((size_t)ns + 1);
    rp.assign((size_t)ns + 1, 0);
    for (int s = 0; s < ns; s++) {
        if (below[(size_t)s] < 0) fail(asym);
        first[(size_t)s] = dof[(size_t)nfirst[(size_t)s]];
        rp[(size_t)s + 1] = rp[(size_t)s] + width[(size_t)s] + below[(size_t)s];
    }
    rows.clear();
    rows.resize((size_t)rp[(size_t)ns]);
    {
        const int tasks = chol_threads(few, nt);
        std::vector<int> who((size_t)ns, -1), up((size_t)ns); // who fills it, -1: above the subtrees; up: the first such one from s on
        std::vector<std::vector<CholPart>> mine((size_t)tasks);
        if (tasks > 1) {
            std::vector<int64_t> cost((size_t)ns), load((size_t)tasks, 0);
            std::vector<int> size((size_t)ns, 1);
            int64_t total = 0;
            for (int s = 0; s < ns; s++) total += cost[(size_t)s] = below[(size_t)s] + 16 * (nfirst[(size_t)s + 1] - nfirst[(size_t)s]);
            load[0] = total;
            struct Tree { int64_t cost; CholPart p; };
            std::vector<Tree> trees;
            for (int s = 0; s < ns; s++)
                if (spar2[(size_t)s] >= 0) { cost[(size_t)spar2[(size_t)s]] += cost[(size_t)s]; size[(size_t)spar2[(size_t)s]] += size[(size_t)s]; }
            for (int s = 0; s < ns; s++) {
                const int64_t most = total / (3 * tasks);
                if (cost[(size_t)s] > most || (spar2[(size_t)s] >= 0 && cost[(size_t)spar2[(size_t)s]] <= most)) continue;
                trees.push_back({cost[(size_t)s], {s - size[(size_t)s] + 1, s + 1}});
                load[0] -= cost[(size_t)s];
            }
            std::stable_sort(trees.begin(), trees.end(), [](const Tree &a, const Tree &b) { return a.cost > b.cost; });
            for (const Tree &q : trees) {
                const size_t t = (size_t)(std::min_element(load.begin(), load.end()) - load.begin());
                load[t] += q.cost;
                mine[t].push_back(q.p);
                std::fill(who.begin() + q.p.lo, who.begin() + q.p.hi, (int)t);
            }
        }
        std::vector<int> high; // nodes above the subtrees
        for (int s = 0; s < ns; s++)
            if (who[(size_t)s] < 0) for (int i = nfirst[(size_t)s]; i < nfirst[(size_t)s + 1]; i++) high.push_back(i);
        for (int s = ns; s-- > 0;) up[(size_t)s] = who[(size_t)s] < 0 ? s : spar2[(size_t)s] < 0 ? -1 : up[(size_t)spar2[(size_t)s]];
        std::vector<int64_t> at((size_t)ns);
        std::vector<int> seen((size_t)ns, -1);
        auto own = [&](int s) {
            int *r = rows.data() + rp[(size_t)s];
            for (int k = 0; k < width[(size_t)s]; k++) r[k] = first[(size_t)s] + k;
            at[(size_t)s] = rp[(size_t)s] + width[(size_t)s];
        };
        auto row = [&](int i, int t) { // node i for the supernodes of t. false: the pattern is not symmetric
            const int b = ord[(size_t)i], si = sn[(size_t)i], len = dof[(size_t)i + 1] - dof[(size_t)i];
            for (int k = gp[(size_t)b]; k < lo[(size_t)b]; k++) {
                const int j = pos[(size_t)gi[(size_t)k]];
                if (j >= i) return false;
                int s = sn[(size_t)j];
                if (t < 0) s = up[(size_t)s];
                else if (who[(size_t)s] != t) { if (who[(size_t)si] == t) return false; continue; }
                for (; s >= 0 && s != si && who[(size_t)s] == t && seen[(size_t)s] != i; s = spar2[(size_t)s]) {
                    seen[(size_t)s] = i;
                    if (at[(size_t)s] + len > rp[(size_t)s + 1]) return false;
                    for (int r = 0; r < len; r++) rows[(size_t)at[(size_t)s]++] = dof[(size_t)i] + r;
                }
                if (who[(size_t)si] == t && (s < 0 || who[(size_t)s] != t)) return false; // past its own
            }
            return true;
        };
        std::atomic<int> turn{0};
        std::atomic<bool> good{true};
        chol_team(few, nt, [&](int, int) {
            for (int t; (t = turn.fetch_add(1)) < tasks;) {
                bool ok = true;
                if (t == 0) {
                    for (int s = 0; s < ns; s++) if (who[(size_t)s] < 0) own(s);
                    for (size_t q = 0; ok && q < high.size(); q++) ok = row(high[q], -1);
                }
                if (mine[(size_t)t].empty()) { if (!ok) good = false; continue; }
                for (const CholPart &p : mine[(size_t)t]) {
                    for (int s = p.lo; s < p.hi; s++) own(s);
                    for (int i = nfirst[(size_t)p.lo]; ok && i < nfirst[(size_t)p.hi]; i++) ok = row(i, t);
                }
                for (size_t q = 0; ok && q < high.size(); q++) ok = row(high[q], t);
                if (!ok) good = false;
            }
        });
        for (int s = 0; s < ns && good; s++) if (at[(size_t)s] != rp[(size_t)s + 1]) good = false;
        if (!good) fail(asym);
    }
    chol_lap("row lists");
    goes_on.clear();
    auto parts_of = [&](int s) {
        const int w = width[(size_t)s], wq = help->split, rest = std::max(0, w + below[(size_t)s] - wq);
        return wq <= 0 || (double)wq * rest * rest < help->least ? 1 : std::max(1, (w + wq / 2) / wq);
    };
    double ops = 0;
    if (help) for (int s = 0; s < ns; s++) {
        const int parts = parts_of(s);
        const double w = (double)width[(size_t)s] / parts;
        for (int q = 0; q < parts; q++) {
            const double m = below[(size_t)s] + (parts - 1 - q) * w;
            if (w * m * m >= help->least) ops += w * m * m;
        }
    }
    helped = help && ops >= help->enough;
    if (helped) { // the columns of wide fronts in pieces of whole nodes, each with the rows of the next ones below it
        std::vector<int> f2, w2, m2;
        std::vector<int64_t> r2(1, 0);
        std::vector<std::pair<int, int>> from; // front, its first row
        for (int s = 0; s < ns; s++) {
            const int w = width[(size_t)s], nr = w + below[(size_t)s], parts = parts_of(s);
            for (int q = 0, c = 0; c < w; q++) {
                int e = w;
                if (q + 1 < parts) {
                    const int to = first[(size_t)s] + (int)((int64_t)w * (q + 1) / parts);
                    e = *std::lower_bound(dof.begin() + nfirst[(size_t)s], dof.begin() + nfirst[(size_t)s + 1], to) - first[(size_t)s];
                }
                f2.push_back(first[(size_t)s] + c);
                w2.push_back(e - c);
                m2.push_back(nr - e);
                r2.push_back(r2.back() + nr - c);
                from.push_back({s, c});
                goes_on.push_back(e < w);
                c = e;
            }
        }
        if ((int)f2.size() > ns) {
            NoInitVec<int> to;
            to.resize((size_t)r2.back());
            for (size_t q = 0; q < from.size(); q++) {
                const int *r = rows.data() + rp[(size_t)from[q].first];
                std::copy(r + from[q].second, r + from[q].second + (r2[q + 1] - r2[q]), to.data() + r2[q]);
            }
            rows.swap(to);
            rp.swap(r2);
            width.swap(w2);
            below.swap(m2);
            f2.push_back(n);
            first.swap(f2);
        }
    }
    // fronts
    ld.clear();
    slab = kernels<T>().W > 8 ? BLOCK : BLOCK / 2; // a multiple of MR: the kernels write whole vectors above the diagonal
    xp.assign(1, 0);
    nnz_l = 0; flops_l = 0;
    max_rows = 0;
    np = (int)width.size();
    for (int s = 0; s < np; s++) {
        const int w = width[(size_t)s], m = below[(size_t)s], l = lead<T>(w + m);
        ld.push_back(l);
        xp.push_back(xp.back() + (((int64_t)CholSlabs{slab, l}.size(w) + 15) & ~(int64_t)15));
        nnz_l += (int64_t)w * (w + m) - (int64_t)w * (w - 1) / 2;
        for (int j = 0; j < w; j++) flops_l += (double)(w + m - j) * (w + m - j);
        max_rows = std::max(max_rows, w + m);
    }
    first[(size_t)np] = n;
    schedule();
    plan_solve();
    chol_lap("fronts");
}

// Parents and children, subtrees and the fronts above them, the subtrees' work space.
template <class T> void SpChol<T>::schedule()
{
    par.assign((size_t)np, -1);
    {
        std::vector<int> fr((size_t)n);
        for (int s = 0; s < np; s++) for (int j = first[(size_t)s]; j < first[(size_t)s + 1]; j++) fr[(size_t)j] = s;
        for (int s = 0; s < np; s++) if (height(s) > width(s)) par[(size_t)s] = fr[(size_t)rows[(size_t)rp[(size_t)s] + (size_t)width(s)]];
    }
    kp.assign((size_t)np + 1, 0);
    for (int s = 0; s < np; s++) if (par[(size_t)s] >= 0) kp[(size_t)par[(size_t)s] + 1]++;
    for (int s = 0; s < np; s++) kp[(size_t)s + 1] += kp[(size_t)s];
    kids.resize((size_t)kp[(size_t)np]);
    {
        std::vector<int> at(kp.begin(), kp.end() - 1);
        for (int s = 0; s < np; s++) if (par[(size_t)s] >= 0) kids[(size_t)at[(size_t)par[(size_t)s]]++] = s;
    }
    rel.resize(rows.size() - (size_t)n);
    {
        std::vector<int> map((size_t)n);
        for (int p = 0; p < np; p++) {
            if (kp[(size_t)p] == kp[(size_t)p + 1]) continue;
            const int *r = rows.data() + rp[(size_t)p];
            for (int i = height(p); i-- > 0;) map[(size_t)r[i]] = i;
            for (int q = kp[(size_t)p]; q < kp[(size_t)p + 1]; q++) {
                const int c = kids[(size_t)q], m = height(c) - width(c);
                const int *rc = rows.data() + rp[(size_t)c] + width(c);
                int *to = rel.data() + (rp[(size_t)c] - first[(size_t)c]);
                for (int i = 0; i < m; i++) to[i] = map[(size_t)rc[i]];
            }
        }
    }
    std::vector<double> sub((size_t)np);
    double total = 0;
    for (int s = 0; s < np; s++) {
        const double w = width(s), m = height(s) - w, f = 2000 + 3 * (w + m) * (w + m) + w * (w * w / 3 + m * (w + m));
        sub[(size_t)s] = f;
        total += f;
    }
    prio = sub;
    for (int s = np - 1; s >= 0; s--) if (par[(size_t)s] >= 0) prio[(size_t)s] += prio[(size_t)par[(size_t)s]];
    for (int s = 0; s < np; s++) if (par[(size_t)s] >= 0) sub[(size_t)par[(size_t)s]] += sub[(size_t)s];
    // subtrees: the largest ones below the limit
    const double limit = std::max(total / SUBTREES, 2e5);
    std::vector<int> size((size_t)np, 1);
    for (int s = 0; s < np; s++) if (par[(size_t)s] >= 0) size[(size_t)par[(size_t)s]] += size[(size_t)s];
    top.clear(); tree_lo.clear(); tree_hi.clear();
    for (int s = 0; s < np; s++) {
        const int p = par[(size_t)s];
        if (sub[(size_t)s] > limit) top.push_back(s);
        else if (p < 0 || sub[(size_t)p] > limit) { tree_lo.push_back(s - size[(size_t)s] + 1); tree_hi.push_back(s + 1); }
    }
    // the order that needs the least room for update matrices: children by their peak minus what they leave behind (J. W. H.
    // Liu, On the storage requirement in the out-of-core multifrontal method, ACM TOMS 12, 1986)
    rank.resize((size_t)np);
    seq.resize((size_t)np);
    {
        std::vector<int64_t> peak((size_t)np), left((size_t)np);
        std::vector<int> ord(kids);
        for (int s = 0; s < np; s++) {
            const int m = height(s) - width(s);
            left[(size_t)s] = (int64_t)Lower<T>(m).size(m);
            std::stable_sort(ord.begin() + kp[(size_t)s], ord.begin() + kp[(size_t)s + 1], [&](int a, int b) {
                return peak[(size_t)a] - left[(size_t)a] > peak[(size_t)b] - left[(size_t)b]; });
            int64_t held = 0, p = 0;
            for (int q = kp[(size_t)s]; q < kp[(size_t)s + 1]; q++) {
                p = std::max(p, held + peak[(size_t)ord[(size_t)q]]);
                held += left[(size_t)ord[(size_t)q]];
            }
            peak[(size_t)s] = std::max(p, held + left[(size_t)s]);
        }
        int e = np;
        for (int s = np - 1; s >= 0; s--) {
            if (par[(size_t)s] < 0) { rank[(size_t)s] = e - 1; e -= size[(size_t)s]; }
            int at = rank[(size_t)s];
            for (int q = kp[(size_t)s + 1]; q-- > kp[(size_t)s];) { rank[(size_t)ord[(size_t)q]] = at - 1; at -= size[(size_t)ord[(size_t)q]]; }
        }
        for (int s = 0; s < np; s++) seq[(size_t)rank[(size_t)s]] = s;
    }
    // a subtree's fronts run in that order: the place of each update matrix is fixed here
    cb_at.assign((size_t)np, 0);
    arena_of.assign(tree_lo.size(), 0);
    struct Live { int s; int64_t a, b; };
    std::vector<Live> live;
    for (size_t t = 0; t < tree_lo.size(); t++) {
        live.clear();
        for (int r = rank[(size_t)tree_hi[t] - 1] - (tree_hi[t] - 1 - tree_lo[t]); r < rank[(size_t)tree_hi[t] - 1]; r++) {
            const int s = seq[(size_t)r];
            const int m = height(s) - width(s);
            const int64_t need = ((int64_t)Lower<T>(m).size(m) + 2 * PAD - 1) & ~(int64_t)(PAD - 1);
            size_t i = 0;
            int64_t at = 0;
            for (; i < live.size() && live[i].a - at < need; i++) at = live[i].b;
            live.insert(live.begin() + (std::ptrdiff_t)i, {s, at, at + need});
            cb_at[(size_t)s] = at;
            arena_of[t] = std::max(arena_of[t], at + need);
            live.erase(std::remove_if(live.begin(), live.end(), [&](const Live &l) { return par[(size_t)l.s] == s; }), live.end());
        }
    }
}

// Order of the subtrees in a solve, and where a front leaves what its columns add to the rows below: the roots of the subtrees
// and the fronts above them in room that all threads see, the fronts inside a subtree in the room of the thread.
template <class T> void SpChol<T>::plan_solve()
{
    const size_t trees = tree_lo.size();
    by_size.resize(trees);
    std::iota(by_size.begin(), by_size.end(), 0);
    std::vector<int64_t> entries(trees);
    for (size_t t = 0; t < trees; t++) entries[t] = xp[(size_t)tree_hi[t]] - xp[(size_t)tree_lo[t]];
    std::stable_sort(by_size.begin(), by_size.end(), [&](int a, int b) { return entries[(size_t)a] > entries[(size_t)b]; });
    zp.assign((size_t)np, 0);
    z_shared = z_own = 0;
    const auto room = [&](int s) { return (int64_t)((height(s) - width(s) + 7) & ~7); };
    const auto share = [&](int s) { zp[(size_t)s] = z_shared; z_shared += room(s); };
    for (int s : top) share(s);
    struct Live { int s; int64_t a, b; };
    std::vector<Live> live;
    for (size_t t = 0; t < trees; t++) {
        live.clear();
        for (int s = tree_lo[t]; s < tree_hi[t] - 1; s++) { // the first gap that is large enough
            size_t i = 0;
            int64_t at = 0;
            for (; i < live.size() && live[i].a - at < room(s); i++) at = live[i].b;
            live.insert(live.begin() + (std::ptrdiff_t)i, {s, at, at + room(s)});
            zp[(size_t)s] = -1 - at;
            z_own = std::max(z_own, at + room(s));
            live.erase(std::remove_if(live.begin(), live.end(), [&](const Live &l) { return par[(size_t)l.s] == s; }), live.end());
        }
        share(tree_hi[t] - 1);
    }
}

template <class T> size_t SpChol<T>::bytes() const
{
    return xs.size() * sizeof(T) + (rp.size() + xp.size() + arena_of.size() + cb_at.size() + zp.size() + prio.size()) * 8 +
           (perm.size() + iperm.size() + outside.size() + first.size() + rows.size() + ld.size() + par.size() + kp.size() + kids.size() + rel.size() + rank.size() + seq.size() +
            tree_lo.size() + tree_hi.size() + by_size.size() + top.size() + piv.size() + block_of.size() + 2 * vb.size()) * sizeof(int);
}

// ---------------------------------------------------------------- numeric part

template <class T> struct SpChol<T>::Local { // one thread's work space
    NoInitVec<int> map;          // row of L -> row of the front `mapped`
    int mapped = -1;
    std::vector<Run> run;        // of the update matrices of the children of `runs_of`
    std::vector<int> run_at;     // [children + 1]
    int runs_of = -1;
    NoInitVec<T> pa, pb, tri;
    T *room(NoInitVec<T> &v, size_t need) { if (v.size() < need + 64 / sizeof(T)) { v.clear(); v.resize(need + need / 4 + 64 / sizeof(T)); } return aligned(v); }
    int row_of = -1;             // the node whose values are in `row`
    std::vector<double> row;
    std::vector<int> place;      // for Rows
};

// A large front in tiles: rows and columns are cut at cut[0..nt], columns [0, K) of tiles are L, the others the update matrix.
// Tile (i, j) gets the updates k = 0 .. min(j, K) - 1, then, for j < K, its own step: factor (i = j) or solve. left[at(i, j) + k]
// counts the results that step k still waits for. A tile of the update matrix is written by its first update, which then adds
// the children's part; its updates come after all other steps of the front, so that they follow each other in the cache.
template <class T> struct SpChol<T>::Tiles {
    int K = 0, nt = 0;
    int job = -1;                            // >= 0: the helper forms the update matrix, the CPU only adds the children's parts
    bool there = false;                      // it is complete, else the CPU still has to fetch it
    T *below = nullptr;                      // then: the rows below the front of all tile columns, packed as A
    std::unique_ptr<std::atomic<int>[]> rest; // and [k] its tiles that column k still waits for, [K] the columns
    std::vector<int> cut;
    std::vector<int> at;                     // of (0, j)
    std::unique_ptr<std::atomic<int>[]> left;
    std::atomic<int> adds{0}, tiles{0};      // columns of L and tiles of the update matrix without the children's part, tiles to finish
    std::vector<NoInitVec<T>> tri;           // pack_tri of the diagonal tiles
    struct Packed { T *a = nullptr; std::atomic<int> uses{0}; };
    std::unique_ptr<Packed[]> packed;        // [i + k nt] tile (i, k) of L as the factors A and, behind it, B of the updates
    int steps(int j) const { return j < K ? j + 1 : job >= 0 ? 1 : K; }
    int place(int i, int j, int k) const { return at[(size_t)j] + (i - j) * steps(j) + k; }
};

template <class T> void SpChol<T>::clear(int s, int c0, int c1) const // columns [c0, c1) of L in a front
{
    const CholSlabs g = slabs(s);
    const std::ptrdiff_t from = g.at(c0) + c0 / g.nb * g.nb, to = g.at(c1 - 1) + g.l0;
    std::memset(lx() + xp[(size_t)s] + from, 0, (size_t)(to - from) * sizeof(T));
}

// The entries of A in the columns [c0, c1) of a front. false: one lies outside the pattern of L, A is not the matrix that
// was analyzed.
template <class T>
bool SpChol<T>::assemble(int s, int c0, int c1, const Values &A, Local &w)
{
    const int f = first[(size_t)s], nr = height(s);
    const CholSlabs g = slabs(s);
    const int *r = rows.data() + rp[(size_t)s];
    T *const at = lx() + xp[(size_t)s];
    if (w.map.empty()) w.map.resize((size_t)n);
    if (w.mapped != s) { for (int i = 0; i < nr; i++) w.map[(size_t)r[i]] = i; w.mapped = s; }
    for (int j = f + c0; j < f + c1; j++) {
        T *const a = at + g.at(j - f);
        const int i = perm[(size_t)j];
        if (A.bs) { // in blocks: the rows of a node follow each other in the front too
            const int b = block_of[(size_t)i], h = A.bs[b + 1] - A.bs[b];
            const int64_t v0 = vb[(size_t)b] + (vb[(size_t)b + 1] - vb[(size_t)b]) / h * (i - A.bs[b]);
            auto add = [&](const auto *v) {
                for (int k = A.ptr[b]; k < A.ptr[b + 1]; k++) {
                    const int g = A.col[k], len = A.bs[g + 1] - A.bs[g];
                    if (len == 0) continue; // a node without rows
                    const int c = iperm[(size_t)A.bs[g]];
                    if (c + len > j) {
                        const int q = w.map[(size_t)c];
                        if ((unsigned)q >= (unsigned)nr || r[q] != c) return false;
                        for (int x = std::max(0, j - c); x < len; x++) a[q + x] += (T)v[x];
                    }
                    v += len;
                }
                return true;
            };
            if (A.rows && w.row_of != b) {
                const size_t size = (size_t)(vb[(size_t)b + 1] - vb[(size_t)b]);
                if (w.row.size() < size) w.row.resize(size + size / 2);
                if (w.place.empty()) w.place.resize(vb.size());
                (*A.rows)(b, w.row.data(), w.place.data());
                w.row_of = b;
            }
            if (!(A.rows ? add((const double *)w.row.data() + (v0 - vb[(size_t)b])) : A.single ? add(A.single + v0) : add(A.val + v0))) return false;
            a[j - f] += (T)A.shift;
        } else {
            for (int k = A.ptr[i]; k < A.ptr[i + 1]; k++) {
                const int c = iperm[(size_t)A.col[k]];
                if (c < j) continue;
                const int q = w.map[(size_t)c]; // rows that are not in this front hold any number
                if ((unsigned)q >= (unsigned)nr || r[q] != c) return false;
                a[q] += (T)(c == j ? A.val[k] + A.shift : A.val[k]);
            }
        }
        piv[(size_t)i] = -std::abs((float)a[j - f]); // until the pivot is known
    }
    return true;
}

// The part of the update matrix `from` of child c, number q of its parent s, that falls into the columns [c0, c1) and the
// rows [r0, r1) of the front of s. Rows behind r1, up to a vector, are written back, unless shared: then another thread may
// be at work there.
template <class T>
void SpChol<T>::extend_add(int q, int s, int c0, int c1, int r0, int r1, const T *from, T *cb, Local &w, bool shared) const
{
    if (w.runs_of != s) {
        w.run.clear();
        w.run_at.assign(1, 0);
        for (int k = kp[(size_t)s]; k < kp[(size_t)s + 1]; k++) {
            const int c = kids[(size_t)k], mc = height(c) - width(c), *r = rel_of(c);
            for (int i = 0; i < mc;) {
                int e = i + 1;
                while (e < mc && r[e] == r[e - 1] + 1) e++;
                w.run.push_back({i, e - i, r[i]});
                i = e;
            }
            w.run_at.push_back((int)w.run.size());
        }
        w.runs_of = s;
    }
    const int c = kids[(size_t)(kp[(size_t)s] + q)], *r = rel_of(c);
    const int mc = height(c) - width(c), ws = width(s);
    const CholSlabs g = slabs(s);
    const Lower<T> own(height(s) - ws), kid(mc);
    const int j0 = c0 ? (int)(std::lower_bound(r, r + mc, c0) - r) : 0, j1 = (int)(std::lower_bound(r + j0, r + mc, c1) - r);
    if (j0 >= j1) return;
    const int i0 = r0 <= c0 ? j0 : (int)(std::lower_bound(r + j0, r + mc, r0) - r), i1 = r1 >= height(s) ? mc : (int)(std::lower_bound(r + i0, r + mc, r1) - r);
    if (i0 >= i1) return;
    T *a = lx() + xp[(size_t)s];
    const Run *all = w.run.data() + w.run_at[(size_t)q], *end = w.run.data() + w.run_at[(size_t)q + 1];
    const Run *u = std::upper_bound(all, end, i0, [](int i, const Run &x) { return i < x.src; }) - 1;
    for (int j = j0; j < j1; j++) {
        const int i = std::max(i0, j);
        if (i >= i1) break;
        while (u->src + u->len <= i) u++;
        const int d = r[j];
        T *y = d < ws ? a + g.at(d) : cb + own.at(d - ws) - ws;
        const T *z = from + kid.at(j);
        auto add = [&](int to, const T *v, int len) {
            if (shared && to + len + PAD > r1) for (int k = 0; k < len; k++) y[to + k] += v[k];
            else add_run(y + to, v, len);
        };
        add(u->dst + (i - u->src), z + i, std::min(i1, u->src + u->len) - i);
        for (const Run *x = u + 1; x < end && x->src < i1; x++) add(x->dst, z + x->src, std::min(i1 - x->src, x->len));
    }
}

template <class T> void SpChol<T>::pivots_of(int s, int c0, int c1) // piv held minus the diagonal of A
{
    const T *a = lx() + xp[(size_t)s];
    const CholSlabs g = slabs(s);
    for (int j = c0; j < c1; j++) {
        const double d = a[g.at(j) + j];
        float &p = piv[(size_t)perm[(size_t)(first[(size_t)s] + j)]];
        p = (float)(-1 / (d * d * p));
    }
}

// L L^T of the triangle in the columns [c0, c0 + w) of a front, slab by slab; c0: a multiple of the slab. shared: other threads
// work on the rows behind it. -1, or the column whose pivot is not positive.
template <class T> int SpChol<T>::triangle(int s, int c0, int w, bool shared, Local &t)
{
    const CholKernels<T> &K = kernels<T>();
    const CholSlabs g = slabs(s);
    const int MR = 2 * K.W;
    T *a = lx() + xp[(size_t)s];
    for (int k = c0; k < c0 + w; k += g.nb) {
        const int kw = std::min(g.nb, c0 + w - k), e = k + kw, rest = c0 + w - e;
        const std::ptrdiff_t l = g.ld(k);
        T *d = a + g.at(k) + k;
        const int bad = (shared ? K.potrf_shared : K.potrf)(d, l, kw);
        if (bad >= 0) return k + bad;
        if (!rest) break;
        T *pa = t.room(t.pa, (size_t)(rest + MR) * (size_t)kw), *pb = t.room(t.pb, (size_t)(std::max(rest, kw) + NR) * (size_t)kw);
        pack_tri(d, l, kw, pb);
        (shared ? K.trsm_shared : K.trsm)(d, l, kw, kw, kw + rest, pb);
        K.pack_a(d + kw, l, rest, kw, pa);
        pack_b(d + kw, l, rest, kw, pb);
        K.update_tile(a, g, e, e, rest, rest, true, pa, pb, kw, false);
    }
    return -1;
}

// Factor the w columns of a front, assembled in L, on this thread. t.pa: the rows below them as factor A. -1, or the column
// whose pivot is not positive.
template <class T> int SpChol<T>::front(int s, Local &t)
{
    const CholKernels<T> &K = kernels<T>();
    const CholSlabs g = slabs(s);
    const int w = width(s), nr = height(s), m = nr - w, MR = 2 * K.W;
    T *a = lx() + xp[(size_t)s];
    const int bad = triangle(s, 0, w, false, t);
    if (bad >= 0) return bad;
    pivots_of(s, 0, w);
    FS_LAP(L_POTRF);
    if (!m) return -1;
    T *tri = t.room(t.tri, (size_t)(w + NR) * (size_t)(w + NR) / 2);
    pack_tri(a, g, 0, w, tri);
    K.solve_rows(a, g, w, 0, w, m, tri, t.room(t.pa, (size_t)(m + MR) * (size_t)w), false);
    FS_LAP(L_TRSM);
    return -1;
}

// The update matrix of a front after front(): minus the product of the rows below its columns, plus what falls there from
// the children, kid(q) of number q. Block by block, so that each is in the cache until it is finished.
template <class T> template <class Kid> void SpChol<T>::update_matrix(int s, T *cb, Local &t, Kid &&kid) const
{
    constexpr int NC = 16 * NR, MC = sizeof(T) == 8 ? 96 : 160, KC = 192;
    const CholKernels<T> &K = kernels<T>();
    const int w = width(s), m = height(s) - w, MR = 2 * K.W, nk = kp[(size_t)s + 1] - kp[(size_t)s];
    const int parts = std::max(1, (w + KC / 2) / KC), step = (w + parts - 1) / parts;
    const Lower<T> own(m);
    const int nc = std::min(NC, own.nb);
    const T *pa = aligned(t.pa);
    T *pb = t.room(t.pb, (size_t)NC * (size_t)w);
    for (int j0 = 0; j0 < m; j0 += nc) {
        const int j1 = std::min(m, j0 + nc);
        const std::ptrdiff_t lc = own.ld(j0);
        T *c = cb + own.at(j0) - j0 * lc;
        K.pack_b_of_a(pa, m, w, j0, j1, pb);
        FS_LAP(L_PACK);
        for (int i0 = j0 / MR * MR, i1; i0 < m; i0 = i1) {
            i1 = m - i0 < MC + MC / 2 ? m : i0 + MC;
            for (int k = 0; k < w; k += step) K.update_block(c, lc, m, i0, i1, j0, j1, pa, pb, w, k, std::min(w, k + step));
            FS_LAP(L_UPDATE);
            for (int q = 0; q < nk; q++) extend_add(q, s, w + j0, w + j1, w + i0, w + i1, kid(q), cb, t);
            FS_LAP(L_ADD);
        }
    }
}

template <class T> bool SpChol<T>::factor(const int *ptr, const int *col, const double *val, double shift, CholTeam team, int nt)
{
    return numeric({nullptr, ptr, col, val, shift, nullptr, nullptr}, team, nt);
}

template <class T>
bool SpChol<T>::factor(const int *bs, const int *bp, const int *bc, const double *val, double shift, CholTeam team, int nt)
{
    if (block_of.empty()) fail("sparse Cholesky: values in blocks need a pattern in blocks");
    return numeric({bs, bp, bc, val, shift, nullptr, nullptr}, team, nt);
}

template <class T>
bool SpChol<T>::factor(const int *bs, const int *bp, const int *bc, const float *val, double shift, CholTeam team, int nt)
{
    if (block_of.empty()) fail("sparse Cholesky: values in blocks need a pattern in blocks");
    return numeric({bs, bp, bc, nullptr, shift, val, nullptr}, team, nt);
}

template <class T>
bool SpChol<T>::factor(const int *bs, const int *bp, const int *bc, const Rows &rows, double shift, CholTeam team, int nt)
{
    if (block_of.empty()) fail("sparse Cholesky: values in blocks need a pattern in blocks");
    return numeric({bs, bp, bc, nullptr, shift, nullptr, &rows}, team, nt);
}

template <class T> bool SpChol<T>::numeric(const Values &A, CholTeam team, int nt)
{
    if (n <= 0) return false;
    nt = chol_threads(team, nt);
    const CholKernels<T> &K = kernels<T>();
    const size_t need = (size_t)xp[(size_t)np] + 2 * PAD + 64 / sizeof(T);
    if (xs.size() != need) { xs.clear(); xs.resize(need); }
    piv.assign((size_t)n, 1);
    bad_piv = -1;

    enum Kind { TREE, FRONT, ASSEMBLE, FACTOR, SOLVE, UPDATE };
    struct Task {
        double p; int64_t q; // larger p first, then smaller q
        int s; Kind kind; int i, j, k;
        bool operator<(const Task &o) const { return p != o.p ? p < o.p : q > o.q; }
    };
    std::vector<Task> heap, jobs;    // steps of tiles; subtrees and fronts, which take memory for an update matrix
    SpinLock mu;
    Bell bell; // rung after new tasks and at the end
    std::atomic<bool> stop{false};
    auto halt = [&] { stop = true; bell.ring(); };
    std::exception_ptr error;
    bool fits = true;                // under mu
    int bad = n;                     // under mu: the first column of L known to have a bad pivot
    Pool<T> pool(lx(), xp, par);
    struct Quiet { CholHelp *h; ~Quiet() { if (h) h->quiet(); } } quiet{help}; // before the pool goes
    auto above = [&](int s) { return par[(size_t)s] < 0 ? -1 : par[(size_t)par[(size_t)s]]; }; // starts after the parent of s is finished
    std::vector<T *> cb((size_t)np, nullptr); // update matrices of the top part and of the subtrees' roots
    std::vector<std::unique_ptr<Tiles>> tiles((size_t)np);
    std::vector<int> job_of((size_t)np, -1); // the helper's job that the next front of a chain goes on with
    std::unique_ptr<std::atomic<int>[]> wait(new std::atomic<int>[(size_t)np]); // children that are not finished
    std::atomic<int> roots{0};
    for (int s : top) wait[(size_t)s] = kp[(size_t)s + 1] - kp[(size_t)s];
    for (int s = 0; s < np; s++) roots += par[(size_t)s] < 0;
    auto push = [&](int s, Kind kind, int i = 0, int j = 0, int k = 0) { // under mu
        const int64_t q = ((int64_t)(kind == ASSEMBLE ? 0 : kind == UPDATE && j >= tiles[(size_t)s]->K ? 1 << 14 : k + 1) << 32) + ((int64_t)kind << 28) + ((int64_t)j << 14) + i;
        std::vector<Task> &h = kind == TREE || kind == FRONT ? jobs : heap;
        h.push_back({prio[(size_t)s], q, s, kind, i, j, k});
        std::push_heap(h.begin(), h.end());
    };
    for (size_t t = 0; t < tree_lo.size(); t++) push(tree_hi[t] - 1, TREE, (int)t);
    for (int s : top) if (wait[(size_t)s] == 0) push(s, FRONT);
    auto failed = [&](int s, int c) {
        const int j = first[(size_t)s] + c;
        const double d = lx()[xp[(size_t)s] + slabs(s).at(c) + c];
        mu.lock();
        if (j < bad) { bad = j; bad_piv = perm[(size_t)j]; }
        float &p = piv[(size_t)perm[(size_t)j]];
        p = d <= 0 && p < 0 ? (float)(-d / p) : -1.f;
        mu.unlock();
        halt();
    };
    auto misfit = [&] { mu.lock(); fits = false; mu.unlock(); halt(); };
    auto finish = [&](int s) { // front s is factored
        const int p = par[(size_t)s];
        if (p < 0) { if (roots.fetch_sub(1) == 1) halt(); return; }
        if (wait[(size_t)p].fetch_sub(1, std::memory_order_acq_rel) == 1) { mu.lock(); push(p, FRONT); mu.unlock(); bell.ring(); }
    };
    auto cb_size = [&](int s) { const int m = height(s) - width(s); return Lower<T>(m).size(m); };
    auto drop_kids = [&](int s) {
        for (int q = kp[(size_t)s]; q < kp[(size_t)s + 1]; q++) if (T *&c = cb[(size_t)kids[(size_t)q]]) { pool.put(c); c = nullptr; }
    };
    // assembly and factorization of a front by one thread; kid(c): the update matrix of child c
    auto whole = [&](int s, T *c, Local &w, auto &&kid) {
        const int nr = height(s);
        FS_FLOPS(width(s), nr - width(s));
        FS_LAP(L_REST);
        clear(s, 0, width(s));
        FS_LAP(L_CLEAR);
        if (!assemble(s, 0, width(s), A, w)) { misfit(); return false; }
        FS_LAP(L_ASSEMBLE);
        const int *ks = kids.data() + kp[(size_t)s];
        for (int q = 0; q < kp[(size_t)s + 1] - kp[(size_t)s]; q++) extend_add(q, s, 0, width(s), 0, nr, kid(ks[q]), c, w);
        FS_LAP(L_ADD);
        const int b = front(s, w);
        if (b >= 0) { failed(s, b); return false; }
        update_matrix(s, c, w, [&](int q) { return kid(ks[q]); });
        return true;
    };
    // The next task: the one on the longest way to the root, as long as the memory outside of L stays small beside it. Beyond that
    // the tiles at hand and then what comes first in the order that needs the least room.
    const size_t room = need / 10;
    auto take = [&](Task &t) { // under mu
        bool job = !jobs.empty() && (heap.empty() || heap.front().p < jobs.front().p);
        size_t at = 0;
        if (job) {
            const int s = jobs.front().s;
            size_t more = cb_size(s), less = 0;
            if (jobs.front().kind == FRONT) for (int q = kp[(size_t)s]; q < kp[(size_t)s + 1]; q++) less += cb_size(kids[(size_t)q]);
            if (more > less && pool.used() + (more - less) > room) {
                if (heap.empty()) { for (size_t i = 1; i < jobs.size(); i++) if (rank[(size_t)jobs[i].s] < rank[(size_t)jobs[at].s]) at = i; }
                else job = false;
            }
        }
        if (!job && heap.empty()) return false;
        std::vector<Task> &h = job ? jobs : heap;
        if (job && at) {
            t = h[at];
            h[at] = h.back();
            h.pop_back();
            std::make_heap(h.begin(), h.end());
        } else {
            std::pop_heap(h.begin(), h.end());
            t = h.back();
            h.pop_back();
        }
        return true;
    };
    auto run = [&](const Task &t, Local &w) {
        const int s = t.s;
        FS_PART(t.kind == TREE ? 0 : t.kind == FRONT ? 1 : 2);
        if (t.kind == TREE) {
            const int lo = tree_lo[(size_t)t.i];
            const size_t space = (size_t)arena_of[(size_t)t.i];
            T *const base = space ? pool.get(space, Pool<T>::ARENA, par[(size_t)s]) : nullptr;
            for (int r = rank[(size_t)s] - (s - lo); r <= rank[(size_t)s] && !stop.load(std::memory_order_relaxed); r++) {
                const int q = seq[(size_t)r];
                T *c = base + cb_at[(size_t)q];
                if (q == s && height(q) > width(q)) c = cb[(size_t)q] = pool.get(cb_size(q), Pool<T>::MATRIX, above(q));
                if (!whole(q, c, w, [&](int k) { return base + cb_at[(size_t)k]; })) return;
            }
            if (base) pool.put(base);
            if (stop.load(std::memory_order_acquire)) return; // perhaps cut short: a thread that did not see stop yet must not get the parent
            finish(s);
            return;
        }
        const int wd = width(s), nr = height(s), m = nr - wd;
        const CholSlabs g = slabs(s);
        const Lower<T> own(m);
        T *const a = lx() + xp[(size_t)s];
        if (t.kind == FRONT) {
            if (m) cb[(size_t)s] = pool.get(cb_size(s), Pool<T>::MATRIX, above(s));
            if ((double)wd * nr * nr < TILED) {
                if (!whole(s, cb[(size_t)s], w, [&](int k) { return cb[(size_t)k]; })) return;
                drop_kids(s);
                finish(s);
                return;
            }
            FS_PART(2);
            FS_FLOPS(wd, m);
            auto z = std::make_unique<Tiles>();
            const int side = nr > 7 * TILE ? TILE : BLOCK;
            for (int c = 0; c < wd; c += side) z->cut.push_back(c);
            z->K = (int)z->cut.size();
            for (int c = wd; c < nr; c += own.nb) z->cut.push_back(c);
            z->nt = (int)z->cut.size();
            z->cut.push_back(nr);
            if constexpr (std::is_same<T, float>::value) if (help && helped && m) {
                const int w2 = !goes_on.empty() && goes_on[(size_t)s] ? width(s + 1) : 0;
                z->job = help->begin(m, wd, own, w2 < m && (double)w2 * m * m >= TILED ? w2 : 0, s ? job_of[(size_t)s - 1] : -1);
            }
            if (z->job >= 0) {
                z->below = pool.get((size_t)((m + 2 * K.W - 1) / (2 * K.W) * (2 * K.W)) * (size_t)wd, Pool<T>::PACKED, par[(size_t)s]);
                z->rest.reset(new std::atomic<int>[(size_t)z->K + 1]);
                for (int k = 0; k < z->K; k++) z->rest[(size_t)k] = z->nt - z->K;
                z->rest[(size_t)z->K] = z->K;
            }
            int total = 0;
            for (int j = 0; j < z->nt; j++) { z->at.push_back(total); total += (z->nt - j) * z->steps(j); }
            z->left.reset(new std::atomic<int>[(size_t)total]);
            for (int j = 0; j < z->nt; j++)
                for (int i = j; i < z->nt; i++)
                    for (int k = 0; k < z->steps(j); k++) // the step before, and the one or two tiles that this one reads
                        z->left[(size_t)z->place(i, j, k)] = j >= z->K && z->job >= 0 ? 1 : (k > 0 || j < z->K) + (k < j ? (i == j ? 1 : 2) : (i == j ? 0 : 1));
            z->adds = z->K + (z->nt - z->K) * (z->nt - z->K + 1) / 2;
            z->tiles = z->nt * (z->nt + 1) / 2;
            z->tri.resize((size_t)z->K);
            z->packed.reset(new typename Tiles::Packed[(size_t)z->K * (size_t)z->nt]);
            mu.lock();
            for (int j = 0; j < z->K; j++) push(s, ASSEMBLE, 0, j);
            tiles[(size_t)s] = std::move(z);
            mu.unlock();
            bell.ring();
            return;
        }
        Tiles &z = *tiles[(size_t)s];
        const int *cut = z.cut.data();
        const int MR = 2 * K.W;
        auto size_a = [&](int i, int k) { return (size_t)((cut[i + 1] - cut[i] + MR - 1) / MR * MR) * (size_t)(cut[k + 1] - cut[k]); }; // packed
        Task ready[64];
        int nready = 0;
        auto flush = [&] {
            if (!nready) return;
            mu.lock();
            for (int q = 0; q < nready; q++) push(s, ready[q].kind, ready[q].i, ready[q].j, ready[q].k);
            mu.unlock();
            bell.ring();
            nready = 0;
        };
        auto arrived = [&](int i, int j, int k) { // a result that step k of tile (i, j) waits for
            if (z.left[(size_t)z.place(i, j, k)].fetch_sub(1, std::memory_order_acq_rel) != 1) return;
            ready[nready++] = {0, 0, s, k < j ? UPDATE : i == j ? FACTOR : SOLVE, i, j, k};
            if (nready == 64) flush();
        };
        auto add_kids = [&](int c0, int c1, int r0, int r1) {
            for (int q = kp[(size_t)s]; q < kp[(size_t)s + 1]; q++)
                extend_add(q - kp[(size_t)s], s, c0, c1, r0, r1, cb[(size_t)kids[(size_t)q]], cb[(size_t)s], w, r1 < nr);
            FS_LAP(L_ADD);
            if (z.adds.fetch_sub(1, std::memory_order_acq_rel) == 1) drop_kids(s);
        };
        int done = 0; // tiles
        if (t.kind == ASSEMBLE) {
            const int c0 = cut[t.j], c1 = cut[t.j + 1], last = z.nt; // z may be gone after the last arrived()
            clear(s, c0, c1);
            FS_LAP(L_CLEAR);
            if (!assemble(s, c0, c1, A, w)) { misfit(); return; }
            FS_LAP(L_ASSEMBLE);
            add_kids(c0, c1, 0, nr);
            for (int i = t.j; i < last; i++) arrived(i, t.j, 0);
        } else if (t.kind == FACTOR) {
            const int k = t.j, kw = cut[k + 1] - cut[k];
            const int b = triangle(s, cut[k], kw, true, w);
            if (b >= 0) { failed(s, b); return; }
            pivots_of(s, cut[k], cut[k + 1]);
            z.tri[(size_t)k].resize((size_t)kw * (size_t)(kw + NR));
            pack_tri(a, g, cut[k], kw, z.tri[(size_t)k].data());
            FS_LAP(L_POTRF);
            done = 1;
            for (int i = k + 1; i < z.nt; i++) arrived(i, k, k);
        } else if (t.kind == SOLVE) {
            const int i = t.i, k = t.j, kw = cut[k + 1] - cut[k], ni = cut[i + 1] - cut[i];
            typename Tiles::Packed &p = z.packed[(size_t)(i + k * z.nt)];
            if (z.job >= 0 && i >= z.K) { // for the helper, and for the tiles of L in this row
                const size_t rows_below = (size_t)((m + MR - 1) / MR * MR);
                T *const col = z.below + rows_below * (size_t)cut[k];
                p.a = col + (size_t)(cut[i] - wd) * (size_t)kw;
                p.uses = z.nt; // never the last one: `below` goes as a whole
                K.solve_rows(a, g, cut[i], cut[k], kw, ni, z.tri[(size_t)k].data(), p.a, true);
                FS_LAP(L_TRSM);
                done = 1;
                for (int j = k + 1; j < z.K; j++) arrived(i, j, k);
                flush();
                if constexpr (std::is_same<T, float>::value) {
                    if (z.rest[(size_t)k].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        help->columns(z.job, cut[k], kw, MR, col);
                        if (z.rest[(size_t)z.K].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            z.there = help->end(z.job, cb[(size_t)s]);
                            pool.put(z.below);
                            for (int j = z.K; j < z.nt; j++) for (int q = j; q < z.nt; q++) arrived(q, j, 0);
                        }
                        FS_LAP(L_WAIT);
                    }
                }
            } else {
                p.a = pool.get(size_a(i, k) + (size_t)((ni + NR - 1) / NR * NR) * (size_t)kw, Pool<T>::PACKED, par[(size_t)s]);
                K.solve_rows(a, g, cut[i], cut[k], kw, ni, z.tri[(size_t)k].data(), p.a, true);
                FS_LAP(L_TRSM);
                K.pack_b_of_a(p.a, ni, kw, 0, ni, p.a + size_a(i, k));
                FS_LAP(L_PACK);
                p.uses = z.nt - k; // A of the tiles (i, k + 1 .. i), B of the tiles (i .. nt - 1, i)
                done = 1;
                for (int j = k + 1; j <= i; j++) arrived(i, j, k);
                for (int j = i + 1; j < z.nt; j++) arrived(j, i, k);
            }
        } else {
            const int i = t.i, j = t.j, ni = cut[i + 1] - cut[i], nj = cut[j + 1] - cut[j];
            if (z.job >= 0 && j >= z.K) {
                if constexpr (std::is_same<T, float>::value) if (!z.there) help->fetch(z.job, cut[j] - wd, cut[j + 1] - wd, cut[i] - wd, cut[i + 1] - wd, cb[(size_t)s]);
                add_kids(cut[j], cut[j + 1], cut[i], cut[i + 1]);
                done = 1;
            }
            else for (int k = t.k;;) { // and the next updates of this tile that wait for nothing else
                const int kw = cut[k + 1] - cut[k];
                const bool fresh = k == 0 && j >= z.K;
                typename Tiles::Packed &p = z.packed[(size_t)(i + k * z.nt)], &q = z.packed[(size_t)(j + k * z.nt)];
                if (j < z.K) K.update_tile(a, g, cut[i], cut[j], ni, nj, i == j, p.a, q.a + size_a(j, k), kw, fresh);
                else K.update_tile(cb[(size_t)s], own, cut[i] - wd, cut[j] - wd, ni, nj, i == j, p.a, q.a + size_a(j, k), kw, fresh);
                FS_LAP(L_UPDATE);
                if (p.uses.fetch_sub(1, std::memory_order_acq_rel) == 1) pool.put(p.a);
                if (q.uses.fetch_sub(1, std::memory_order_acq_rel) == 1) pool.put(q.a);
                if (fresh) add_kids(cut[j], cut[j + 1], cut[i], cut[i + 1]);
                if (++k == z.steps(j)) { done = 1; break; }
                if (k == j) { arrived(i, j, k); break; }
                if (z.left[(size_t)z.place(i, j, k)].fetch_sub(1, std::memory_order_acq_rel) != 1 || stop.load(std::memory_order_relaxed)) break;
            }
        }
        flush();
        if (done && z.tiles.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (z.job >= 0 && help->drop(z.job)) job_of[(size_t)s] = z.job;
            tiles[(size_t)s].reset();
            finish(s);
        }
    };
#ifdef FS_CHOL_TIMES
    std::vector<CholLaps> laps;
    const double at0 = omp_get_wtime();
    const unsigned long long tsc0 = fs::ticks();
#endif
    chol_team(team, nt, [&](int, int) {
#ifdef FS_CHOL_TIMES
        chol_laps = CholLaps();
        chol_part = 0;
        chol_laps.last = fs::ticks();
#endif
        Local w;
        while (!stop.load(std::memory_order_acquire)) {
            Task t;
            const unsigned heard = bell.heard();
            mu.lock();
            const bool got = take(t);
            mu.unlock();
            if (!got) { if (!stop) bell.wait(heard); continue; }
            FS_LAP(L_WAIT);
            try { run(t, w); }
            catch (...) { mu.lock(); error = std::current_exception(); mu.unlock(); halt(); }
            FS_LAP(L_REST);
        }
#ifdef FS_CHOL_TIMES
        FS_LAP(L_WAIT);
        mu.lock(); laps.push_back(chol_laps); mu.unlock();
#endif
    });
    peak_cb = pool.peak() * sizeof(T);
#ifdef FS_CHOL_TIMES
    if (n > 5000) {
        const double wall = 1e3 * (omp_get_wtime() - at0), ms = wall / (double)(fs::ticks() - tsc0); // ms per tick
        printf("  laps %zuT wall %.1f ms %.1f GF/s, ms of all threads: clear assemble add potrf trsm pack update wait rest\n", laps.size(), wall, flops_l / wall / 1e6);
        for (int p = 0; p < 3; p++) {
            double f = 0, k = 0, x[L_N] = {}, sum = 0;
            for (const CholLaps &l : laps) { f += l.flops[p]; k += l.fronts[p]; for (int i = 0; i < L_N; i++) x[i] += l.t[p][i] * ms; }
            printf("   %-8s %6.0f fronts %6.2f Gflop |", p == 0 ? "subtrees" : p == 1 ? "small" : "tiles", k, f / 1e9);
            for (int i = 0; i < L_N; i++) { printf(" %7.1f", x[i]); if (i != L_WAIT) sum += x[i]; }
            printf(" | busy %.1f ms, %.1f GF/s\n", sum, f / sum / 1e6);
        }
        const double mb = sizeof(T) / 1e6;
        printf("   memory MB: L %.1f, at the peak beside it %.1f = update matrices %.1f + subtrees %.1f + packed tiles %.1f; inside L %.1f in all\n", (double)need * mb, (double)pool.peak() * mb,
               (double)pool.at_most[0] * mb, (double)pool.at_most[1] * mb, (double)pool.at_most[2] * mb, (double)pool.inside * mb);
        printf("   waiting per thread:");
        for (const CholLaps &l : laps) printf(" %.1f", (l.t[0][L_WAIT] + l.t[1][L_WAIT] + l.t[2][L_WAIT]) * ms);
        printf(" ms\n");
    }
#endif
    if (error) std::rethrow_exception(error);
    if (fits && bad == n) return true;
    for (int i = 0; i < n; i++) if (piv[(size_t)i] <= 0 && i != bad_piv) piv[(size_t)i] = 1;
    return false;
}

// ---------------------------------------------------------------- solve

#include "spchol_solve.inl"

// One thread's part of a solve. y: the right-hand sides in the order of L, on return the solution; zc: per front what its
// columns add to the rows below, which the parent collects; zt: room of its own for each thread, lzt apart: the rows of one
// front, and from entry la on what the fronts inside a subtree pass on. That is used again at once and stays in the cache.
// half(): called by every thread when y holds L^-1 P b; false ends the solve there, for all of them.
template <class T> template <class O, class Half>
bool SpChol<T>::sweep(T *y, T *zc, T *zt, std::ptrdiff_t lzt, std::ptrdiff_t la, int me, int nt, SpinBarrier &bar, std::atomic<int> &next, Half &&half) const
{
    constexpr int V = O::V;
    const int CH = slab; // columns whose triangle is solved before the rows below follow
    const T *const x = lx();
    T *const own = zt + lzt * me + la;
    const auto below = [&](int s) { const int64_t p = zp[(size_t)s]; return p >= 0 ? zc + (size_t)p * V : own + (size_t)(-1 - p) * V; };
    auto collect = [&](int s) {
        const int w = width(s), m = height(s) - w;
        T *yt = y + (size_t)first[(size_t)s] * V, *z = below(s);
        std::memset(z, 0, (size_t)m * V * sizeof(T));
        for (int q = kp[(size_t)s]; q < kp[(size_t)s + 1]; q++) {
            const int c = kids[(size_t)q], mc = height(c) - width(c), *r = rel_of(c);
            const T *k = below(c);
            int i = 0;
            for (; i < mc && r[i] < w; i++) O::add(yt + (size_t)r[i] * V, k + (size_t)i * V);
            for (; i < mc; i++) O::add(z + (size_t)(r[i] - w) * V, k + (size_t)i * V);
        }
    };
    auto down = [&](int s) {
        collect(s);
        const int w = width(s), m = height(s) - w;
        const CholSlabs g = slabs(s);
        const T *const a = x + xp[(size_t)s];
        T *yt = y + (size_t)first[(size_t)s] * V, *z = below(s);
        for (int j = 0; j < w; j += CH) {
            const int k = std::min(CH, w - j), e = j + k;
            const std::ptrdiff_t l = g.ld(j);
            const T *aj = a + g.at(j);
            tri_n<O>(k, aj + j, l, yt + (size_t)j * V);
            O::n(w - e, aj + e, l, k, yt + (size_t)j * V, yt + (size_t)e * V);
            O::n(m, aj + w, l, k, yt + (size_t)j * V, z);
        }
    };
    auto up = [&](int s) {
        const int w = width(s), m = height(s) - w;
        const CholSlabs g = slabs(s);
        const T *const a = x + xp[(size_t)s];
        const int *r = rows.data() + rp[(size_t)s] + w;
        T *yt = y + (size_t)first[(size_t)s] * V, *z = zt + lzt * me;
        for (int i = 0; i < m; i++) std::memcpy(z + (size_t)i * V, y + (size_t)r[i] * V, V * sizeof(T));
        for (int j = (w - 1) / CH * CH; j >= 0; j -= CH) {
            const int k = std::min(CH, w - j), e = j + k;
            const std::ptrdiff_t l = g.ld(j);
            const T *aj = a + g.at(j);
            O::t(m, aj + w, l, k, z, yt + (size_t)j * V);
            O::t(w - e, aj + e, l, k, yt + (size_t)e * V, yt + (size_t)j * V);
            tri_t<O>(k, aj + j, l, yt + (size_t)j * V);
        }
    };
    const auto big = [&](int s) { return nt > 1 && (double)width(s) * height(s) * V > 60000; };
    auto share = [&](int count, int i) { return (int)((int64_t)((count + 7) / 8) * i / nt) * 8; }; // [share(i), share(i + 1))
    // down: the subtrees, the largest first, then the top part, whose large fronts all threads work at together
    for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < (int)by_size.size();) {
        const size_t t = (size_t)by_size[(size_t)i];
        for (int s = tree_lo[t]; s < tree_hi[t]; s++) down(s);
    }
    size_t q = 0;
    for (;;) {
        size_t e = q;
        while (e < top.size() && !big(top[e])) e++;
        bar.wait([&] {
            for (; q < e; q++) down(top[q]);
            if (e < top.size()) {
                const int s = top[e];
                collect(s);
                tri_n<O>(std::min(CH, width(s)), x + xp[(size_t)s], (std::ptrdiff_t)ld[(size_t)s], y + (size_t)first[(size_t)s] * V);
            }
        });
        if (e == top.size()) break;
        q = e + 1;
        const int s = top[e], w = width(s), m = height(s) - w;
        const CholSlabs g = slabs(s);
        const T *const a = x + xp[(size_t)s];
        T *yt = y + (size_t)first[(size_t)s] * V, *z = below(s);
        for (int j = 0; j < w; j += CH) {
            const int k = std::min(CH, w - j), b = j + k, all = w - b + m;
            const int r0 = std::min(all, share(all, me)), r1 = std::min(all, share(all, me + 1)), t = w - b;
            const std::ptrdiff_t l = g.ld(j);
            const T *aj = a + g.at(j);
            if (r0 < t) O::n(std::min(r1, t) - r0, aj + b + r0, l, k, yt + (size_t)j * V, yt + (size_t)(b + r0) * V);
            if (r1 > t) { const int u = std::max(r0, t) - t; O::n(r1 - t - u, aj + w + u, l, k, yt + (size_t)j * V, z + (size_t)u * V); }
            if (b < w) bar.wait([&] { tri_n<O>(std::min(CH, w - b), a + g.at(b) + b, g.ld(b), yt + (size_t)b * V); });
        }
    }
    if (!half()) return false;
    // up
    for (size_t p = top.size();;) {
        size_t e = p; // [e, p): small fronts
        while (e > 0 && !big(top[e - 1])) e--;
        bar.wait([&] {
            for (size_t i = p; i-- > e;) up(top[i]);
            next = 0;
        });
        if (e == 0) break;
        p = e - 1;
        const int s = top[p], w = width(s), m = height(s) - w;
        const CholSlabs g = slabs(s);
        const T *const a = x + xp[(size_t)s];
        const int *r = rows.data() + rp[(size_t)s] + w;
        T *yt = y + (size_t)first[(size_t)s] * V;
        if (m) {
            for (int i = std::min(m, share(m, me)); i < std::min(m, share(m, me + 1)); i++) std::memcpy(zt + (size_t)i * V, y + (size_t)r[i] * V, V * sizeof(T));
            bar.wait();
            const int c0 = std::min(w, share(w, me)), c1 = std::min(w, share(w, me + 1));
            for (int j = c1, h; j > c0; j = h) { // the last slab first
                h = std::max(c0, (j - 1) / CH * CH);
                O::t(m, a + g.at(h) + w, g.ld(h), j - h, zt, yt + (size_t)h * V);
            }
            bar.wait();
        }
        for (int j = (w - 1) / CH * CH; j >= 0; j -= CH) {
            const int k = std::min(CH, w - j), b = j + k;
            if (b < w) {
                const int c0 = std::min(k, share(k, me)), c1 = std::min(k, share(k, me + 1));
                O::t(w - b, a + g.at(j + c0) + b, g.ld(j), c1 - c0, yt + (size_t)b * V, yt + (size_t)(j + c0) * V);
            }
            bar.wait([&] { tri_t<O>(k, a + g.at(j) + j, g.ld(j), yt + (size_t)j * V); });
        }
    }
    for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < (int)by_size.size();) {
        const size_t t = (size_t)by_size[(size_t)i];
        for (int s = tree_hi[t] - 1; s >= tree_lo[t]; s--) up(s);
    }
    bar.wait();
    return true;
}

template <class T> template <class U>
void SpChol<T>::solve(int nrhs, const U *b, std::ptrdiff_t ldb, U *xo, std::ptrdiff_t ldx, Work &wk, CholTeam team, int nt) const
{
    const U *bc[16];
    U *xc[16];
    for (int c0 = 0; c0 < nrhs; c0 += 16) {
        const int k = std::min(16, nrhs - c0);
        for (int c = 0; c < k; c++) { bc[c] = b + (c0 + c) * ldb; xc[c] = xo + (c0 + c) * ldx; }
        solve_columns(k, bc, xc, wk, team, nt);
    }
}

template <class T> template <class U>
void SpChol<T>::solve_columns(int nrhs, const U *const *b, U *const *xo, Work &wk, CholTeam team, int nt, const Look &look) const
{
    typedef typename Simd<T>::S S;
    typedef typename Simd<T>::Q Q;
    constexpr int W = S::W, MOST = 16;
    if (n <= 0) return;
    nt = chol_threads(team, nt);
    const int *place = outside.empty() ? perm.data() : outside.data();
    for (int c0 = 0; c0 < nrhs; c0 += MOST, b += MOST, xo += MOST) {
        const int k = std::min(MOST, nrhs - c0);
        int v = k == 1 ? 1 : k <= 4 ? 4 : k <= 8 ? 8 : 16; // right-hand sides per row of y
        const size_t ny = ((size_t)n * v + 2 * PAD) & ~(size_t)(PAD - 1), nz = ((size_t)z_shared * v + 2 * PAD) & ~(size_t)(PAD - 1);
        const size_t la = ((size_t)max_rows * v + 4 * PAD) & ~(size_t)(PAD - 1), lt = la + (((size_t)z_own * v + 4 * PAD) & ~(size_t)(PAD - 1)), need = ny + nz + lt * nt + 5 * PAD;
        if (wk.size() < need) wk.resize(need);
        T *y = (T *)(((uintptr_t)wk.data() + 63) & ~(uintptr_t)63), *zc = y + ny, *zt = zc + nz;
        SpinBarrier bar(nt);
        std::atomic<int> next{0};
        double norm2[MOST] = {};
        bool go_on = true;
        chol_team(team, nt, [&](int me, int team_size) {
            const int i0 = (int)((int64_t)n * me / team_size), i1 = (int)((int64_t)n * (me + 1) / team_size);
            for (int i = i0; i < i1; i++) {
                const int r = place[i];
                T *q = y + (size_t)i * v;
                for (int c = 0; c < k; c++) q[c] = (T)b[c][r];
                for (int c = k; c < v; c++) q[c] = 0;
            }
            bar.wait();
            const auto half = [&] {
                if (!look) return true;
                double part[MOST] = {};
                for (int i = i0; i < i1; i++) {
                    const T *q = y + (size_t)i * v;
                    for (int c = 0; c < v; c++) part[c] += (double)q[c] * (double)q[c];
                }
                for (int t = 0; t < team_size; t++) { // in the order of the threads: the same sum in every run
                    if (t == me) for (int c = 0; c < k; c++) norm2[c] += part[c];
                    bar.wait();
                }
                bar.wait([&] { go_on = look(c0, k, norm2); });
                return go_on;
            };
            const std::ptrdiff_t lzt = (std::ptrdiff_t)lt;
            const bool done = v == 1 ? sweep<OneRhs<T>>(y, zc, zt, lzt, (std::ptrdiff_t)la, me, team_size, bar, next, half)
                            : v == 4 ? sweep<WideRhs<T, Q, 1>>(y, zc, zt, lzt, (std::ptrdiff_t)la, me, team_size, bar, next, half)
                            : v == 8 ? sweep<WideRhs<T, S, 8 / W>>(y, zc, zt, lzt, (std::ptrdiff_t)la, me, team_size, bar, next, half)
                                     : sweep<WideRhs<T, S, 16 / W>>(y, zc, zt, lzt, (std::ptrdiff_t)la, me, team_size, bar, next, half);
            if (!done) return;
            for (int i = i0; i < i1; i++) {
                const int r = place[i];
                const T *q = y + (size_t)i * v;
                for (int c = 0; c < k; c++) xo[c][r] = (U)q[c];
            }
        }, &bar);
        if (!go_on) return;
    }
}

// ---------------------------------------------------------------- dense inverse

// Block Gauss-Jordan (the symmetric sweep): for a block K of columns with A(K, K) = L L^T let Y = A(:, K) L^-T outside of K
// and -L^-T in the rows of K; with the rows and columns K of A set to zero A -= Y Y^T is the sweep of K. After the last
// block the matrix holds the negative inverse. The pivots are those of the Cholesky factorization.
template <class T> bool spd_invert(int n, T *A)
{
    typedef typename Simd<T>::S S;
    constexpr int W = S::W, MR = 2 * W, NB = 16 * NR, MC = 256, B = 32;
    const std::ptrdiff_t la = n, ly = (NB + n + PAD) % 512 < PAD ? NB + n + 2 * PAD : NB + n + PAD;
    NoInitVec<T> yv((size_t)ly * NB + PAD), tv((size_t)NB * (NB + NR)), bv((size_t)(n + NR) * NB);
    T *l = yv.data(), *b = bv.data();
    std::vector<std::pair<int, int>> tiles; // rows i0.., columns j0.. of the lower triangle, for the update
    for (int i0 = 0; i0 < n; i0 += MC)
        for (int j0 = 0; j0 < std::min(n, i0 + MC); j0 += NB) tiles.push_back({i0, j0});
    const int nt = n < 256 || omp_in_parallel() ? 1 : omp_get_max_threads(), ntile = (int)tiles.size();
    bool ok = true;
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        T buf[NR * MR], *bc[NR], *cc[NR];
        for (int q = 0; q < NR; q++) bc[q] = buf + q * MR;
        for (int k0 = 0; k0 < n; k0 += NB) {
            const int w = std::min(NB, n - k0), k1 = k0 + w;
            T *y = l + w; // the block's L on top of Y
#pragma omp for schedule(static)
            for (int j = 0; j < w; j++) {
                T *lj = l + j * ly, *yj = y + j * ly, *aj = A + (k0 + j) * la;
                for (int i = 0; i < w; i++) lj[i] = i >= j ? aj[k0 + i] : 0;
                for (int i = 0; i < k0; i++) { yj[i] = A[k0 + j + i * la]; A[k0 + j + i * la] = 0; }
                for (int i = k0; i < k1; i++) yj[i] = i == k0 + j ? -1 : 0;
                for (int i = k1; i < n; i++) yj[i] = aj[i];
                for (int i = n; i < n + PAD - 1 && w + i < ly; i++) yj[i] = 0;
                for (int i = k0 + j; i < n; i++) aj[i] = 0;
            }
#pragma omp single
            {
                ok = potrf_block(l, ly, w) < 0;
                if (ok) pack_tri(l, ly, w, tv.data());
            }
            if (!ok) break;
#pragma omp for schedule(static)
            for (int r = 0; r < n; r += 4 * MR) trsm_rows(l, ly, w, w + r, w + std::min(n, r + 4 * MR), (const T *)tv.data());
#pragma omp for schedule(static)
            for (int j = 0; j < n; j += NR) {
                const int nc = std::min(NR, n - j);
                T *p = b + (size_t)j * w;
                for (int i = 0; i < w; i++, p += NR) for (int q = 0; q < nc; q++) p[q] = y[j + q + i * ly];
            }
#pragma omp for schedule(dynamic, 1)
            for (int t = 0; t < ntile; t++) {
                const int i0 = tiles[(size_t)t].first, i1 = std::min(n, i0 + MC), j0 = tiles[(size_t)t].second;
                for (int j = j0; j < std::min(i1, j0 + NB); j += NR) {
                    const int nc = std::min(NR, n - j);
                    const T *bj = b + (size_t)j * w;
                    for (int i = std::max(i0, j / MR * MR); i < i1; i += MR) {
                        for (int q = 0; q < nc; q++) cc[q] = A + i + (j + q) * la;
                        if (i + MR <= n) { mm_fn<T, 2, true>(nc)(w, y + i, ly, bj, NR, cc); continue; }
                        mm_fn<T, 2, false>(nc)(w, y + i, ly, bj, NR, bc);
                        for (int q = 0; q < nc; q++) for (int r = i; r < n; r++) cc[q][r - i] -= bc[q][r - i];
                    }
                }
            }
        }
        if (ok) {
#pragma omp for schedule(dynamic, 1)
            for (int j0 = 0; j0 < n; j0 += B) // mirror by tiles
                for (int i0 = j0; i0 < n; i0 += B)
                    for (int j = j0; j < std::min(n, j0 + B); j++)
                        for (int i = std::max(i0, j); i < std::min(n, i0 + B); i++) A[j + i * la] = A[i + j * la] = -A[i + j * la];
        }
    }
    return ok;
}

template class SpChol<float>;
template class SpChol<double>;
template void SpChol<float>::solve(int, const float *, std::ptrdiff_t, float *, std::ptrdiff_t, Work &, CholTeam, int) const;
template void SpChol<float>::solve_columns(int, const float *const *, float *const *, Work &, CholTeam, int, const Look &) const;
template void SpChol<float>::solve(int, const double *, std::ptrdiff_t, double *, std::ptrdiff_t, Work &, CholTeam, int) const;
template void SpChol<float>::solve_columns(int, const double *const *, double *const *, Work &, CholTeam, int, const Look &) const;
template void SpChol<double>::solve(int, const float *, std::ptrdiff_t, float *, std::ptrdiff_t, Work &, CholTeam, int) const;
template void SpChol<double>::solve_columns(int, const float *const *, float *const *, Work &, CholTeam, int, const Look &) const;
template void SpChol<double>::solve(int, const double *, std::ptrdiff_t, double *, std::ptrdiff_t, Work &, CholTeam, int) const;
template void SpChol<double>::solve_columns(int, const double *const *, double *const *, Work &, CholTeam, int, const Look &) const;
template bool spd_invert<float>(int, float *);
template bool spd_invert<double>(int, double *);

} // namespace fs
