#include <chrono>
// Matrix-free tet10 operator and the p-multigrid preconditioner: Chebyshev-Jacobi smoothing on tet10, one AMG
// V cycle on the tet4 Galerkin operator.
#include "fastsolve.hpp"
#include "gpu_size.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __AVX__
#include <immintrin.h>
#endif
#include <map>
#include <mutex>
#include <memory>
#include <omp.h>

#include "elem_lanes.hpp"
#include "spin.hpp"

namespace fs {

static double env_num(const char *name, double dflt)
{
    const char *s = std::getenv(name);
    return s && *s ? std::atof(s) : dflt;
}

// the FS_PROF clock: omp_get_wtime of this libgomp ticks in whole milliseconds
static inline double fs_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------- batched apply
// FS_KERN_BATCH (default 1): the apply runs 4 elements per AVX2 register. Per thread range the elements are packed,
// in the order they are visited, into batches with their node offsets and geometry lane by lane; the straight-sided
// (affine) elements, whose inverse Jacobian is the same at the 4 Gauss points, store it once (10 values, not 40).
#ifdef FS_HAVE_BATCH4
namespace {
// start vector of the eigenvalue estimates in [-0.5, 0.5): a hash of the index, so the threads can fill it
static inline double start_hash(std::ptrdiff_t i)
{
    uint64_t z = ((uint64_t)i + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; z ^= z >> 31;
    return (double)(z >> 11) / 9007199254740992.0 - 0.5;
}
struct Cat { // one class of elements of one thread range
    int n = 0, nb = 0;
    std::vector<int> el;   // element ids for direct zero-pack float64 apply (when geo is empty)
    NoInitVec<int> cn;     // per batch 40: 3 * node of element node a, lane l at [4 a + l]
    NoInitVec<double> geo; // per batch 160 (jinv 36 x 4, wdet 4 x 4) or, affine, 40 (9 x 4, 1 x 4)
    // direct path with the model's geometry released (set_mfop_compact): the apply computes jinv and wdet from the node
    // coordinates, 4 elements at a time. A solve runs this float64 apply only a few times.
    bool from_x = false;
};
struct Cat8 { // FS_KERN_F8: single precision, 8 elements per register, 4 values per node
    int n = 0, nb = 0;
    NoInitVec<int> cn;    // per batch 80: 4 * node of element node a, lane l at [8 a + l]
    NoInitVec<float> geo; // per batch 320 (jinv 36 x 8, wdet 4 x 8) or, affine, 80
};
struct Packed {
    std::vector<Cat> cat; // 4 per range: inside affine, inside general, boundary affine, boundary general
    std::vector<Cat8> cat8; // the same classes for the single precision applies of the V cycle; empty: off
    mutable NoInitVec<float> uf, ff; // their work vectors: x y z 0 per node
    long long n_affine = 0, n_all = 0;
};
std::map<const MfOp *, std::unique_ptr<Packed>> g_packed;
// MfOp -> its fixed dofs (fm = 0), kept only when q-node k is mesh node k (no rigid body slaves): apply then reads x
// and writes y in place of the u = T x and y = T' f passes
std::map<const MfOp *, std::vector<int>> g_fixq;
// Models with rigid-body slaves (FS_APPLY_RUNS, default 1): the nodes that are not slaves, as runs {k0, k1, off} with
// q-node = node - off, so u = T x and y = T' f are plain copies / casts by run; fq = the fixed q dofs, fn = their
// place 3 * node + i (or -1)
struct Runs { std::vector<int> pc, fq, fn; };
std::map<const MfOp *, Runs> g_runs;
// The three maps are shared by every MfOp, which may be built, applied and destroyed on several threads at once: each
// look-up, insert and erase holds g_maps_mu. A found entry stays put while others come and go (std::map nodes never move).
std::mutex g_maps_mu;
const Packed *packed_of(const MfOp *k) { std::lock_guard<std::mutex> g(g_maps_mu); const auto it = g_packed.find(k); return it == g_packed.end() ? nullptr : it->second.get(); }
const std::vector<int> *fixq_of(const MfOp *k) { std::lock_guard<std::mutex> g(g_maps_mu); const auto it = g_fixq.find(k); return it == g_fixq.end() ? nullptr : &it->second; }
const Runs *runs_of(const MfOp *k) { std::lock_guard<std::mutex> g(g_maps_mu); const auto it = g_runs.find(k); return it == g_runs.end() ? nullptr : &it->second; }
template <class M> void drop(M &mp, const MfOp *k) { std::lock_guard<std::mutex> g(g_maps_mu); mp.erase(k); }
template <class M> auto &slot(M &mp, const MfOp *k) { std::lock_guard<std::mutex> g(g_maps_mu); return mp[k]; }
thread_local bool g_lowprec = false; // set by Pmg::apply around its own operator applies, per thread; the caller passes it on to its workers
// Sets g_lowprec for a scope and puts back what it was, also when the scope is left by an exception
struct LowPrec {
    bool was;
    explicit LowPrec(bool on) : was(g_lowprec) { g_lowprec = on; }
    ~LowPrec() { g_lowprec = was; }
    void end() const { g_lowprec = was; }
    LowPrec(const LowPrec &) = delete;
    LowPrec &operator=(const LowPrec &) = delete;
};

// f(a, b, off) for the part [a, b) of each run that lies in the nodes [lo, hi)
template <class F> static inline __attribute__((always_inline)) void for_runs(const Runs &rn, int lo, int hi, F &&f)
{
    const int npc = (int)(rn.pc.size() / 3);
    int z = 0, zh = npc;
    while (z < zh) { const int zm = (z + zh) / 2; if (rn.pc[3 * zm + 1] <= lo) z = zm + 1; else zh = zm; }
    for (; z < npc && rn.pc[3 * z] < hi; z++) f(std::max(rn.pc[3 * z], lo), std::min(rn.pc[3 * z + 1], hi), rn.pc[3 * z + 2]);
}

// adds the forces ff on the slave nodes to the force and the moment of their rigid body's reference nodes in tp
static void slave_forces(const MfOp &A, const float *ff, double *tp)
{
    const Model &m = A.m;
    const auto &fm = A.fm;
    for (int k : A.slave_nodes) {
        const Model::Slave &s = m.slaves[m.slave_of[k]];
        const double g[3] = {(double)ff[4 * (size_t)k], (double)ff[4 * (size_t)k + 1], (double)ff[4 * (size_t)k + 2]};
        const size_t pa = 3 * (size_t)s.ref_q, pt = 3 * (size_t)s.rot_q;
        const double mo[3] = {s.r[1] * g[2] - s.r[2] * g[1], s.r[2] * g[0] - s.r[0] * g[2], s.r[0] * g[1] - s.r[1] * g[0]};
        for (int i = 0; i < 3; i++) {
            if (fm[pa + i] != 0) tp[pa + i] += g[i];
            if (fm[pt + i] != 0) tp[pt + i] += mo[i];
        }
    }
}
bool g_f8_ok = true;    // cleared by Pmg for a singular model at tight tolerance
bool g_skip_pack = false;
bool g_compact = false; // set by solve around the MfOp it may release the model geometry of (mfop_release_geometry)

void pack(const Model &m, const std::vector<int> &el, bool affine, Cat &c)
{
    const int nj = affine ? 9 : 36, nw = affine ? 1 : 4, G = 4 * (nj + nw);
    c.n = (int)el.size();
    c.nb = (c.n + 3) / 4;
    c.cn.resize(40 * (size_t)c.nb);
    c.geo.resize((size_t)G * c.nb);
    for (int b = 0; b < c.nb; b++)
        for (int l = 0; l < 4; l++) {
            const int e = el[std::min(4 * b + l, c.n - 1)]; // the last batch repeats its last element
            for (int a = 0; a < 10; a++) c.cn[40 * (size_t)b + 4 * a + l] = 3 * m.tets[10 * (size_t)e + a];
            double *g = &c.geo[(size_t)G * b];
            for (int k = 0; k < nj; k++) g[4 * k + l] = m.jinv[36 * (size_t)e + k];
            for (int k = 0; k < nw; k++) g[4 * (nj + k) + l] = m.wdet[4 * (size_t)e + k];
        }
}

template <bool AFF, bool BD>
static void run_cat_t(const Cat &c, int lo3, int hi3, double lam, double mu, const double *ud, double *fd)
{
    constexpr int nj = AFF ? 9 : 36, G = AFF ? 40 : 160;
    fs_v4 ue[30], fe[30];
    for (int b = 0; b < c.nb; b++) {
        const int *cn = &c.cn[40 * (size_t)b];
        const fs_v4 *geo = (const fs_v4 *)&c.geo[(size_t)G * b];
        gath_b4(ud, cn, ue);
        if constexpr (AFF) fs_tet10_apply_b4_aff(geo, geo + nj, lam, mu, ue, fe);
        else fs_tet10_apply_b4_curv(geo, geo + nj, lam, mu, ue, fe);
        scat_b4<BD>(fe, cn, std::min(4, c.n - 4 * b), lo3, hi3, fd);
    }
}

// jinv (9 per Gauss point) and wdet of 4 tet10 elements at the first NG Gauss points: fs_tet10_geom_t, 4 lanes at once
template <int NG>
static inline void geom_b4(const double *dN4, const fs_v4 *xe, fs_v4 *jinv, fs_v4 *wdet)
{
    for (int g = 0; g < NG; g++) {
        const double *dN = dN4 + 30 * g;
        fs_v4 J[9] = {}, *ji = jinv + 9 * g;
        for (int a = 0; a < 10; a++)
            for (int i = 0; i < 3; i++)
                for (int k = 0; k < 3; k++) J[3 * i + k] += xe[3 * a + i] * dN[3 * a + k];
        const fs_v4 c0 = J[4] * J[8] - J[5] * J[7], c3 = J[5] * J[6] - J[3] * J[8], c6 = J[3] * J[7] - J[4] * J[6];
        const fs_v4 det = J[0] * c0 + J[1] * c3 + J[2] * c6, id = 1.0 / det;
        ji[0] = c0 * id; ji[1] = (J[2] * J[7] - J[1] * J[8]) * id; ji[2] = (J[1] * J[5] - J[2] * J[4]) * id;
        ji[3] = c3 * id; ji[4] = (J[0] * J[8] - J[2] * J[6]) * id; ji[5] = (J[2] * J[3] - J[0] * J[5]) * id;
        ji[6] = c6 * id; ji[7] = (J[1] * J[6] - J[0] * J[7]) * id; ji[8] = (J[0] * J[4] - J[1] * J[3]) * id;
        wdet[g] = det / 24.0;
    }
}

template <bool AFF, bool BD>
static void run_cat_direct_t(const Model &m, const Cat &c, int lo3, int hi3, double lam, double mu, const double *ud, double *fd)
{
    constexpr int nj = AFF ? 9 : 36;
    const int *tets = m.tets.data();
    const ElemJacobians &jinv = m.jinv;
    const double *wdet = m.wdet.data(), *X = m.X.data();
    const bool from_x = c.from_x;
    double dN4[120];
    if (from_x) fs_tet10_ref_grads4(dN4);
    fs_v4 ue[30], fe[30], geo[AFF ? 10 : 40];
    for (int b = 0; b < c.nb; b++) {
        const int e0 = c.el[4 * b];
        const int e1 = c.el[std::min(4 * b + 1, c.n - 1)];
        const int e2 = c.el[std::min(4 * b + 2, c.n - 1)];
        const int e3 = c.el[std::min(4 * b + 3, c.n - 1)];
        const int *t0 = tets + 10 * (size_t)e0, *t1 = tets + 10 * (size_t)e1;
        const int *t2 = tets + 10 * (size_t)e2, *t3 = tets + 10 * (size_t)e3;
        int cn[40];
        for (int a = 0; a < 10; a++) {
            const int p0 = 3 * t0[a], p1 = 3 * t1[a], p2 = 3 * t2[a], p3 = 3 * t3[a];
            cn[4 * a] = p0; cn[4 * a + 1] = p1; cn[4 * a + 2] = p2; cn[4 * a + 3] = p3;
        }
        gath_b4(ud, cn, ue);
        if (from_x) {
            fs_v4 xe[30];
            for (int a = 0; a < 10; a++) {
                const double *x0 = X + cn[4 * a], *x1 = X + cn[4 * a + 1], *x2 = X + cn[4 * a + 2], *x3 = X + cn[4 * a + 3];
                for (int i = 0; i < 3; i++) xe[3 * a + i] = (fs_v4){x0[i], x1[i], x2[i], x3[i]};
            }
            geom_b4<AFF ? 1 : 4>(dN4, xe, geo, geo + nj);
        } else {
            const double *j0 = &jinv[36 * (size_t)e0], *j1 = &jinv[36 * (size_t)e1], *j2 = &jinv[36 * (size_t)e2], *j3 = &jinv[36 * (size_t)e3];
            const double *w0 = wdet + 4 * (size_t)e0, *w1 = wdet + 4 * (size_t)e1, *w2 = wdet + 4 * (size_t)e2, *w3 = wdet + 4 * (size_t)e3;
            for (int k = 0; k < nj; k++) geo[k] = (fs_v4){j0[k], j1[k], j2[k], j3[k]};
            for (int k = 0; k < (AFF ? 1 : 4); k++) geo[nj + k] = (fs_v4){w0[k], w1[k], w2[k], w3[k]};
        }
        if constexpr (AFF) fs_tet10_apply_b4_aff(geo, geo + nj, lam, mu, ue, fe);
        else fs_tet10_apply_b4_curv(geo, geo + nj, lam, mu, ue, fe);
        scat_b4<BD>(fe, cn, std::min(4, c.n - 4 * b), lo3, hi3, fd);
    }
}

void run_cat(const Model &m, const Cat &c, bool affine, bool bd, int lo3, int hi3, double lam, double mu, const double *ud, double *fd)
{
    if (c.nb == 0) return;
    if (c.geo.empty() && !c.el.empty()) {
        if (affine) {
            if (!bd) run_cat_direct_t<true, false>(m, c, lo3, hi3, lam, mu, ud, fd);
            else run_cat_direct_t<true, true>(m, c, lo3, hi3, lam, mu, ud, fd);
        } else {
            if (!bd) run_cat_direct_t<false, false>(m, c, lo3, hi3, lam, mu, ud, fd);
            else run_cat_direct_t<false, true>(m, c, lo3, hi3, lam, mu, ud, fd);
        }
        return;
    }
    if (affine) {
        if (!bd) run_cat_t<true, false>(c, lo3, hi3, lam, mu, ud, fd);
        else run_cat_t<true, true>(c, lo3, hi3, lam, mu, ud, fd);
    } else {
        if (!bd) run_cat_t<false, false>(c, lo3, hi3, lam, mu, ud, fd);
        else run_cat_t<false, true>(c, lo3, hi3, lam, mu, ud, fd);
    }
}

template <bool AFF, bool BD>
static void run_cat_block_t(const Cat &c, int lo3, int hi3, double lam, double mu, int nv, const double *const *ud, double *const *fd)
{
    constexpr int nj = AFF ? 9 : 36, G = AFF ? 40 : 160;
    fs_v4 ue[30], fe[30];
    for (int b = 0; b < c.nb; b++) {
        const int *cn = &c.cn[40 * (size_t)b];
        const fs_v4 *geo = (const fs_v4 *)&c.geo[(size_t)G * b];
        const int nvalid = std::min(4, c.n - 4 * b);
        for (int v = 0; v < nv; v++) {
            gath_b4(ud[v], cn, ue);
            if constexpr (AFF) fs_tet10_apply_b4_aff(geo, geo + nj, lam, mu, ue, fe);
            else fs_tet10_apply_b4_curv(geo, geo + nj, lam, mu, ue, fe);
            scat_b4<BD>(fe, cn, nvalid, lo3, hi3, fd[v]);
        }
    }
}

void run_cat_block(const Model &m, const Cat &c, bool affine, bool bd, int lo3, int hi3, double lam, double mu, int nv, const double *const *ud, double *const *fd)
{
    if (c.nb == 0) return;
    if (c.geo.empty() && !c.el.empty()) { // zero-pack class (no eager float64 packing): one direct apply per vector
        for (int v = 0; v < nv; v++) run_cat(m, c, affine, bd, lo3, hi3, lam, mu, ud[v], fd[v]);
        return;
    }
    if (affine) {
        if (!bd) run_cat_block_t<true, false>(c, lo3, hi3, lam, mu, nv, ud, fd);
        else run_cat_block_t<true, true>(c, lo3, hi3, lam, mu, nv, ud, fd);
    } else {
        if (!bd) run_cat_block_t<false, false>(c, lo3, hi3, lam, mu, nv, ud, fd);
        else run_cat_block_t<false, true>(c, lo3, hi3, lam, mu, nv, ud, fd);
    }
}

#ifdef __AVX__
void pack8(const Model &m, const std::vector<int> &el, bool affine, Cat8 &c)
{
    const int nj = affine ? 9 : 36, nw = affine ? 1 : 4, G = 8 * (nj + nw);
    c.n = (int)el.size();
    c.nb = (c.n + 7) / 8;
    c.cn.resize(80 * (size_t)c.nb);
    c.geo.resize((size_t)G * c.nb);
    for (int b = 0; b < c.nb; b++)
        for (int l = 0; l < 8; l++) {
            const int e = el[std::min(8 * b + l, c.n - 1)]; // the last batch repeats its last element
            for (int a = 0; a < 10; a++) c.cn[80 * (size_t)b + 8 * a + l] = 4 * m.tets[10 * (size_t)e + a];
            float *g = &c.geo[(size_t)G * b];
            for (int k = 0; k < nj; k++) g[8 * k + l] = (float)m.jinv[36 * (size_t)e + k];
            for (int k = 0; k < nw; k++) g[8 * (nj + k) + l] = (float)m.wdet[4 * (size_t)e + k];
        }
}


template <bool AFF, bool BD>
static void run_f8_t(const Cat8 &c, int lo4, int hi4, float lam, float mu, const float *ud, float *fd)
{
    constexpr int nj = AFF ? 9 : 36, G = AFF ? 80 : 320;
    fs_v8f ue[30], fe[30];
    for (int b = 0; b < c.nb; b++) {
        const int *cn = &c.cn[80 * (size_t)b];
        const fs_v8f *geo = (const fs_v8f *)&c.geo[(size_t)G * b];
        for (int a = 0; a < 10; a++) gath_f8(ud, cn + 8 * a, ue[3 * a], ue[3 * a + 1], ue[3 * a + 2]);
        if constexpr (AFF) fs_tet10_apply_b8f_aff(geo, geo + nj, lam, mu, ue, fe);
        else fs_tet10_apply_b8f_curv(geo, geo + nj, lam, mu, ue, fe);
        scat_f8<BD>(fe, cn, std::min(8, c.n - 8 * b), lo4, hi4, fd);
    }
}

void run_f8(const Cat8 &c, bool affine, bool bd, int lo4, int hi4, float lam, float mu, const float *ud, float *fd)
{
    if (c.nb == 0) return;
    if (affine) {
        if (!bd) run_f8_t<true, false>(c, lo4, hi4, lam, mu, ud, fd);
        else run_f8_t<true, true>(c, lo4, hi4, lam, mu, ud, fd);
    } else {
        if (!bd) run_f8_t<false, false>(c, lo4, hi4, lam, mu, ud, fd);
        else run_f8_t<false, true>(c, lo4, hi4, lam, mu, ud, fd);
    }
}
#endif
} // namespace
#endif

// ---------------------------------------------------------------- operator
// Threads never write the same entry: the nodes are cut into one contiguous range per thread, a thread computes
// every element that touches its range and adds only into its own nodes. An element across a cut is computed by
// each range it touches; with the nodes along a space-filling curve those are few.
MfOp::MfOp(const Model &m_, const MfOp *like) : m(m_)
{
    fs_tet10_ref_grads4(dN4);
    const int n = m.nq(), N = m.n_nodes, E = m.n_elems;
    const bool use_spin = fsspin::threads() > 1;
    fm.resize((size_t)n);
    {
        double *fmp = fm.data();
        const char *fxp = m.fixed.data();
        if (use_spin && n >= 8192) {
            auto init_fm = [fmp, fxp](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t i = lo; i < hi; i++) fmp[i] = fxp[i] ? 0.0 : 1.0;
            };
            fsspin::prange(n, init_fm);
        } else {
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
            for (int i = 0; i < n; i++) fmp[i] = fxp[i] ? 0.0 : 1.0;
        }
    }
    if (g_skip_pack) { // OpenCL backend computes diagonal and applies on the device: skip CPU diag, ranges, packing
        nt = 1;
        mean = 1.0;
        drop(g_fixq, this);
        drop(g_runs, this);
#ifdef FS_HAVE_BATCH4
        drop(g_packed, this);
#endif
        return;
    }
    const bool reuse_topo = like && !like->el_in.empty() && like->m.n_nodes == N && like->m.n_elems == E && like->m.nq() == n;
    NoInitVec<int> owner;
    if (reuse_topo) {
        nt = like->nt;
        nlo = like->nlo;
        el_in = like->el_in;
        el_bd = like->el_bd;
        if (!m.slaves.empty()) {
            owner.resize((size_t)N);
            for (int r = 0; r < nt; r++)
                for (int k = nlo[r]; k < nlo[r + 1]; k++) owner[k] = r;
        }
    } else {
    nt = std::max(1, fsspin::threads() ? fsspin::threads() : omp_get_max_threads()); // B3: one range per thread of the spinning team
    owner.resize((size_t)N);
    nlo.resize((size_t)nt + 1);
    for (int t = 0; t <= nt; t++) nlo[t] = (int)((long long)N * t / nt);
    {
        auto fill_own = [&](int r) {
            for (int k = nlo[r]; k < nlo[r + 1]; k++) owner[k] = r;
        };
        if (use_spin && N >= 8192) fsspin::pfor(nt, fill_own);
        else for (int r = 0; r < nt; r++) fill_own(r);
    }
    el_in.resize(nt);
    el_bd.resize(nt);
    // Parallel build of el_in/el_bd: each chunk classifies elements, then merges per owner range
    if (E > FS_PAR_MIN && nt > 1) {
        const int np = use_spin ? fsspin::threads() : omp_get_max_threads();
        std::vector<std::vector<std::vector<int>>> lin(np, std::vector<std::vector<int>>(nt)), lbd(np, std::vector<std::vector<int>>(nt));
        auto cls_chunk = [&](int me) {
            const int e0 = (int)((long long)E * me / np), e1 = (int)((long long)E * (me + 1) / np);
            const int *tp = m.tets.data(), *ow = owner.data();
            for (int e = e0; e < e1; e++) {
                const int *c = tp + 10 * (size_t)e;
                const int o0 = ow[c[0]];
                int ts[10] = {o0}, nts = 1;
                for (int a = 1; a < 10; a++) {
                    const int o = ow[c[a]];
                    if (o == o0) continue;
                    bool seen = false;
                    for (int z = 1; z < nts; z++) seen |= ts[z] == o;
                    if (!seen) ts[nts++] = o;
                }
                if (nts == 1) lin[me][o0].push_back(e);
                else for (int z = 0; z < nts; z++) lbd[me][ts[z]].push_back(e);
            }
        };
        auto mrg_rg = [&](int r) {
            size_t si = 0, sb = 0;
            for (int p = 0; p < np; p++) { si += lin[p][r].size(); sb += lbd[p][r].size(); }
            el_in[r].reserve(si); el_bd[r].reserve(sb);
            for (int p = 0; p < np; p++) {
                el_in[r].insert(el_in[r].end(), lin[p][r].begin(), lin[p][r].end());
                el_bd[r].insert(el_bd[r].end(), lbd[p][r].begin(), lbd[p][r].end());
            }
        };
        if (use_spin) {
            fsspin::pfor(np, cls_chunk);
            fsspin::pfor(nt, mrg_rg);
        } else {
#pragma omp parallel for schedule(static, 1) num_threads(np)
            for (int me = 0; me < np; me++) cls_chunk(me);
#pragma omp parallel for schedule(static, 1)
            for (int r = 0; r < nt; r++) mrg_rg(r);
        }
    } else {
        for (int e = 0; e < E; e++) {
            const int *c = &m.tets[10 * (size_t)e];
            int ts[10], nts = 0;
            for (int a = 0; a < 10; a++) {
                const int o = owner[c[a]];
                bool seen = false;
                for (int z = 0; z < nts; z++) seen |= ts[z] == o;
                if (!seen) ts[nts++] = o;
            }
            if (nts == 1) el_in[ts[0]].push_back(e);
            else for (int z = 0; z < nts; z++) el_bd[ts[z]].push_back(e);
        }
    }
    }
    // Fused single-pass tet10 diagonal + AVX2 batch packing (reads m.jinv/m.tets ONCE per range while L2/L3-hot!):
    // - Non-slave nodes use fast affine 3x3 precomputed C60 when affine (5x fewer flops)
    // - Rigid ref/rot nodes accumulate exact energy density in 1 pass over only slave-touching elements
    {
        double C60[60];
        fs_tet10_diag_cmat(dN4, C60);
        diag.resize((size_t)n);
        {
            double *dp = diag.data();
            if (use_spin && n >= 8192) {
                auto zd = [dp](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::fill(dp + lo, dp + hi, 0.0); };
                fsspin::prange(n, zd);
            } else {
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
                for (int i = 0; i < n; i++) dp[i] = 0.0;
            }
        }
        const bool want_b3 = !g_skip_pack && (env_num("FS_BLOCK_JACOBI", 1) != 0);
        if (want_b3) {
            const std::ptrdiff_t n6 = 6 * (std::ptrdiff_t)m.nq_nodes;
            diag3.resize((size_t)n6);
            double *d3p = diag3.data();
            if (use_spin && m.nq_nodes >= 4096) {
                auto z3 = [d3p](std::ptrdiff_t lo, std::ptrdiff_t hi) { std::fill(d3p + lo, d3p + hi, 0.0); };
                fsspin::prange(n6, z3);
            } else {
#pragma omp parallel for schedule(static) if (m.nq_nodes > FS_PAR_MIN / 6)
                for (std::ptrdiff_t i = 0; i < n6; i++) d3p[i] = 0.0;
            }
        }
        const bool has_sl = !m.slaves.empty();
        std::vector<char> is_rb_q;
        if (has_sl) {
            is_rb_q.assign((size_t)m.nq_nodes, 0);
            for (const auto &sl : m.slaves) { is_rb_q[sl.ref_q] = 1; is_rb_q[sl.rot_q] = 1; }
        }
        std::vector<std::vector<int>> rb_els(has_sl ? nt : 0);
#ifdef FS_HAVE_BATCH4
        drop(g_packed, this);
        const bool do_pack = !g_skip_pack && env_num("FS_KERN_BATCH", 1) != 0;
        const double tol = env_num("FS_KERN_AFFINE_TOL", 1e-7);
        const double tol8 = env_num("FS_KERN_AFFINE_TOL_F32", m.C.empty() ? 1e-4 : 1e-5);
        bool f8 = false;
        std::unique_ptr<Packed> pk;
        if (do_pack) {
            pk.reset(new Packed);
            pk->cat.resize(4 * (size_t)nt);
#ifdef __AVX__
            f8 = env_num("FS_KERN_F8", 1) != 0;
            if (f8) {
                pk->cat8.resize(4 * (size_t)nt);
                pk->uf.resize(4 * (size_t)N);
                pk->ff.resize(4 * (size_t)N);
            }
#endif
        }
        // Skip eager float64 Cat packing when f8 is active (float64 apply runs only 1-3 times per solve -> direct b4 saves ~15 ms & 100 MB!)
        const bool pack_f64 = do_pack && (!f8 || env_num("FS_KERN_PACK_F64", 0) != 0);
        std::vector<long long> na_r((size_t)nt, 0);
#endif
        auto diag_pack_rg = [&](int r) {
            const int lo = nlo[r], hi = nlo[r + 1];
            double de[30], de6[60];
            for (int side = 0; side < 2; side++) {
                const bool check_bd = (side == 1);
                const std::vector<int> &el_ref = check_bd ? el_bd[r] : el_in[r];
#ifdef FS_HAVE_BATCH4
                std::vector<int> aff, gen, aff8, gen8;
                if (do_pack) {
                    aff.reserve(el_ref.size()); gen.reserve(el_ref.size() / 4 + 8);
                    if (f8 && tol8 != tol) { aff8.reserve(el_ref.size()); gen8.reserve(el_ref.size() / 4 + 8); }
                }
#endif
                for (int e : el_ref) {
                    const int *c = &m.tets[10 * (size_t)e];
                    if (has_sl) {
                        bool has_rb = false;
                        for (int a = 0; a < 10; a++) {
                            const int qn = m.qn[c[a]];
                            if (qn < 0 || is_rb_q[qn]) { has_rb = true; break; }
                        }
                        if (has_rb && owner[c[0]] == r) rb_els[r].push_back(e);
                    }
                    const double *ji = &m.jinv[36 * (size_t)e], *wd = &m.wdet[4 * (size_t)e];
                    const Tet10Spread spread(ji, wd);
                    const bool aff_diag = spread.straight(1e-6);
                    if (want_b3) {
                        if (aff_diag) fs_tet10_diag3_aff(C60, ji, wd[0], m.lam, m.mu, de6);
                        else fs_tet10_diag3_t(dN4, ji, wd, m.lam, m.mu, de6);
                        for (int a = 0; a < 10; a++) {
                            const int nd = c[a];
                            if (check_bd && (nd < lo || nd >= hi)) continue;
                            const int qn = m.qn[nd];
                            if (qn < 0 || (has_sl && is_rb_q[qn])) continue;
                            const size_t p3 = 3 * (size_t)qn, p6 = 6 * (size_t)qn;
                            diag[p3]     += de6[6 * a + 0]; diag[p3 + 1] += de6[6 * a + 1]; diag[p3 + 2] += de6[6 * a + 2];
                            diag3[p6]    += de6[6 * a + 0]; diag3[p6 + 1] += de6[6 * a + 1]; diag3[p6 + 2] += de6[6 * a + 2];
                            diag3[p6 + 3] += de6[6 * a + 3]; diag3[p6 + 4] += de6[6 * a + 4]; diag3[p6 + 5] += de6[6 * a + 5];
                        }
                    } else {
                        if (aff_diag) fs_tet10_diag_aff(C60, ji, wd[0], m.lam, m.mu, de);
                        else fs_tet10_diag_t(dN4, ji, wd, m.lam, m.mu, de);
                        for (int a = 0; a < 10; a++) {
                            const int nd = c[a];
                            if (check_bd && (nd < lo || nd >= hi)) continue;
                            const int qn = m.qn[nd];
                            if (qn < 0 || (has_sl && is_rb_q[qn])) continue;
                            const size_t p = 3 * (size_t)qn;
                            diag[p] += de[3 * a]; diag[p + 1] += de[3 * a + 1]; diag[p + 2] += de[3 * a + 2];
                        }
                    }
#ifdef FS_HAVE_BATCH4
                    if (do_pack) {
                        const bool a_d = spread.straight(tol);
                        (a_d ? aff : gen).push_back(e);
                        if (f8 && tol8 != tol) {
                            const bool a_f = spread.straight(tol8);
                            (a_f ? aff8 : gen8).push_back(e);
                        }
                    }
#endif
                }
#ifdef FS_HAVE_BATCH4
                if (do_pack) {
                    na_r[r] += (long long)aff.size();
#ifdef __AVX__
                    if (f8) {
                        if (tol8 != tol) {
                            pack8(m, aff8, true, pk->cat8[4 * (size_t)r + 2 * side]);
                            pack8(m, gen8, false, pk->cat8[4 * (size_t)r + 2 * side + 1]);
                        } else {
                            pack8(m, aff, true, pk->cat8[4 * (size_t)r + 2 * side]);
                            pack8(m, gen, false, pk->cat8[4 * (size_t)r + 2 * side + 1]);
                        }
                    }
#endif
                    if (pack_f64) {
                        pack(m, aff, true, pk->cat[4 * (size_t)r + 2 * side]);
                        pack(m, gen, false, pk->cat[4 * (size_t)r + 2 * side + 1]);
                    } else {
                        auto &ca = pk->cat[4 * (size_t)r + 2 * side];
                        ca.n = (int)aff.size(); ca.nb = (ca.n + 3) / 4; ca.el = std::move(aff);
                        auto &cg = pk->cat[4 * (size_t)r + 2 * side + 1];
                        cg.n = (int)gen.size(); cg.nb = (cg.n + 3) / 4; cg.el = std::move(gen);
                        ca.from_x = cg.from_x = g_compact; // the apply computes the geometry, so the model's can go
                    }
                }
#endif
            }
        };
        if (use_spin && nt > 1) fsspin::pfor(nt, diag_pack_rg);
        else {
#pragma omp parallel for schedule(static, 1)
            for (int r = 0; r < nt; r++) diag_pack_rg(r);
        }
#ifdef FS_HAVE_BATCH4
        if (do_pack) {
            long long na = 0;
            for (int r = 0; r < nt; r++) na += na_r[r];
            pk->n_affine = na;
            slot(g_packed, this).swap(pk);
        }
#endif
        if (has_sl) {
            std::vector<int> rb_all;
            for (int r = 0; r < nt; r++) rb_all.insert(rb_all.end(), rb_els[r].begin(), rb_els[r].end());
            const int nrb = (int)rb_all.size();
            const double lam = m.lam, mu = m.mu, lm = lam + mu;
            // Distinct rigid ref/rot q-nodes touched by slave elements (typically 2-8 nodes total)
            std::vector<int> rb_nodes;
            std::vector<int> q2slot((size_t)m.nq_nodes, -1);
            for (int q = 0; q < m.nq_nodes; q++)
                if (is_rb_q[q]) { q2slot[q] = (int)rb_nodes.size(); rb_nodes.push_back(q); }
            const int nslots = (int)rb_nodes.size();
            std::vector<double> rbd(3 * (size_t)nslots, 0.0);
#pragma omp parallel if (nrb > 256)
            {
                std::vector<double> loc(3 * (size_t)nslots, 0.0);
                double G[30];
#pragma omp for schedule(static) nowait
                for (int idx = 0; idx < nrb; idx++) {
                    const int e = rb_all[idx];
                    const int *c = &m.tets[10 * (size_t)e];
                    int slots[10], nsl = 0;
                    for (int a = 0; a < 10; a++) {
                        const int nd = c[a], qn = m.qn[nd];
                        auto add_sl = [&](int sl) {
                            for (int z = 0; z < nsl; z++) if (slots[z] == sl) return;
                            slots[nsl++] = sl;
                        };
                        if (qn < 0) {
                            const auto &s = m.slaves[m.slave_of[nd]];
                            add_sl(q2slot[s.ref_q]); add_sl(q2slot[s.rot_q]);
                        } else if (is_rb_q[qn]) {
                            add_sl(q2slot[qn]);
                        }
                    }
                    const double *ji_e = &m.jinv[36 * (size_t)e], *wd_e = &m.wdet[4 * (size_t)e];
                    for (int g = 0; g < 4; g++) {
                        const double *dN = dN4 + 30 * g, *ji = ji_e + 9 * g, w = wd_e[g];
                        for (int a = 0; a < 10; a++)
                            for (int i = 0; i < 3; i++)
                                G[3 * a + i] = dN[3 * a] * ji[i] + dN[3 * a + 1] * ji[3 + i] + dN[3 * a + 2] * ji[6 + i];
                        for (int z = 0; z < nsl; z++) {
                            const int sl = slots[z], qnode = rb_nodes[sl];
                            if (!m.is_rot[qnode]) {
                                double S[3] = {0, 0, 0};
                                for (int a = 0; a < 10; a++) {
                                    const int nd = c[a], qn = m.qn[nd];
                                    const bool hit = (qn == qnode) || (qn < 0 && m.slaves[m.slave_of[nd]].ref_q == qnode);
                                    if (hit) { S[0] += G[3 * a]; S[1] += G[3 * a + 1]; S[2] += G[3 * a + 2]; }
                                }
                                const double gg = mu * (S[0] * S[0] + S[1] * S[1] + S[2] * S[2]);
                                loc[3 * sl + 0] += w * (lm * S[0] * S[0] + gg);
                                loc[3 * sl + 1] += w * (lm * S[1] * S[1] + gg);
                                loc[3 * sl + 2] += w * (lm * S[2] * S[2] + gg);
                            } else {
                                // M[c][m] = sum_{a: rot==qnode} r_{a,c} * G_{a,m}
                                double M[3][3] = {{0}};
                                for (int a = 0; a < 10; a++) {
                                    const int nd = c[a];
                                    if (m.qn[nd] >= 0) continue;
                                    const auto &s = m.slaves[m.slave_of[nd]];
                                    if (s.rot_q != qnode) continue;
                                    for (int cc = 0; cc < 3; cc++)
                                        for (int mm = 0; mm < 3; mm++) M[cc][mm] += s.r[cc] * G[3 * a + mm];
                                }
                                auto energy = [&](const double H[3][3]) {
                                    const double tr = H[0][0] + H[1][1] + H[2][2];
                                    const double d2 = H[0][0]*H[0][0] + H[1][1]*H[1][1] + H[2][2]*H[2][2];
                                    const double s01 = H[0][1] + H[1][0], s02 = H[0][2] + H[2][0], s12 = H[1][2] + H[2][1];
                                    return w * (lam * tr * tr + mu * (2.0 * d2 + s01 * s01 + s02 * s02 + s12 * s12));
                                };
                                // axis 0: u = (0, r_z, -r_y) -> H[1]=M[2], H[2]=-M[1]
                                { double H[3][3] = {{0,0,0}, {M[2][0],M[2][1],M[2][2]}, {-M[1][0],-M[1][1],-M[1][2]}}; loc[3 * sl + 0] += energy(H); }
                                // axis 1: u = (-r_z, 0, r_x) -> H[0]=-M[2], H[2]=M[0]
                                { double H[3][3] = {{-M[2][0],-M[2][1],-M[2][2]}, {0,0,0}, {M[0][0],M[0][1],M[0][2]}}; loc[3 * sl + 1] += energy(H); }
                                // axis 2: u = (r_y, -r_x, 0) -> H[0]=M[1], H[1]=-M[0]
                                { double H[3][3] = {{M[1][0],M[1][1],M[1][2]}, {-M[0][0],-M[0][1],-M[0][2]}, {0,0,0}}; loc[3 * sl + 2] += energy(H); }
                            }
                        }
                    }
                }
#pragma omp critical
                for (int k = 0; k < 3 * nslots; k++) rbd[k] += loc[k];
            }
            for (int sl = 0; sl < nslots; sl++) {
                const size_t p = 3 * (size_t)rb_nodes[sl];
                diag[p] += rbd[3 * sl]; diag[p + 1] += rbd[3 * sl + 1]; diag[p + 2] += rbd[3 * sl + 2];
                if (want_b3) {
                    const size_t p6 = 6 * (size_t)rb_nodes[sl];
                    diag3[p6] += rbd[3 * sl]; diag3[p6 + 1] += rbd[3 * sl + 1]; diag3[p6 + 2] += rbd[3 * sl + 2];
                }
            }
        }
    }
    double s = 0;
    for (int i = 0; i < n; i++) s += diag[i];
    mean = n ? s / n : 1.0;
    for (int i = 0; i < n; i++)
        if (m.fixed[i] || diag[i] == 0.0) {
            fm[i] = 0; diag[i] = mean; fix_dofs.push_back(i);
            if (!diag3.empty()) {
                const size_t p6 = 6 * (size_t)(i / 3);
                const int c = i % 3;
                diag3[p6 + (size_t)c] = mean;
                if (c == 0) { diag3[p6 + 3] = 0.0; diag3[p6 + 4] = 0.0; }
                else if (c == 1) { diag3[p6 + 3] = 0.0; diag3[p6 + 5] = 0.0; }
                else { diag3[p6 + 4] = 0.0; diag3[p6 + 5] = 0.0; }
            }
        }
    if (!diag3.empty())
        for (const Model::Slip &t : m.slip) { // P D P + mean (I - P): the block of the free directions, the held ones as fixed dofs
            double *d = &diag3[6 * (size_t)t.q], A[9] = {d[0], d[3], d[4], d[3], d[1], d[5], d[4], d[5], d[2]};
            for (int i = 0; i < 3; i++) t.project(A + 3 * i);
            const double B[9] = {A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]};
            for (int i = 0; i < 9; i++) A[i] = B[i];
            for (int i = 0; i < 3; i++) t.project(A + 3 * i);
            d[0] = A[0] + mean * (1 - t.P[0]); d[1] = A[4] + mean * (1 - t.P[1]); d[2] = A[8] + mean * (1 - t.P[2]);
            d[3] = A[1] - mean * t.P[3]; d[4] = A[2] - mean * t.P[4]; d[5] = A[5] - mean * t.P[5];
            for (int i = 0; i < 3; i++) diag[3 * (size_t)t.q + (size_t)i] = d[i];
        }
    for (int k = 0; k < N; k++)
        if (m.qn[k] < 0) slave_nodes.push_back(k);
    if (!slave_nodes.empty()) {
        is_rb_qnode.assign((size_t)m.nq_nodes, 0);
        for (const auto &s : m.slaves) {
            if (!is_rb_qnode[s.ref_q]) { is_rb_qnode[s.ref_q] = 1; rb_qnodes.push_back(s.ref_q); }
            if (!is_rb_qnode[s.rot_q]) { is_rb_qnode[s.rot_q] = 1; rb_qnodes.push_back(s.rot_q); }
        }
    }
    drop(g_fixq, this);
    if (slave_nodes.empty() && m.nq() == 3 * N && env_num("FS_APPLY_DIRECT", 1) != 0) {
        bool id = true;
        for (int k = 0; k < N && id; k++) id = m.qn[k] == k;
        if (id) {
            std::vector<int> &fx = slot(g_fixq, this);
            for (int i = 0; i < 3 * N; i++)
                if (fm[i] == 0) fx.push_back(i);
        }
    }
    drop(g_runs, this);
    if (!slave_nodes.empty() && env_num("FS_APPLY_RUNS", 1) != 0) {
        Runs &R = slot(g_runs, this);
        std::vector<int> inv((size_t)m.nq() / 3, -1);
        for (int k = 0; k < N;) {
            if (m.qn[k] < 0) { k++; continue; }
            const int off = k - m.qn[k];
            int k1 = k;
            while (k1 < N && m.qn[k1] >= 0 && k1 - m.qn[k1] == off && k1 - k < 4096) { inv[m.qn[k1]] = k1; k1++; }
            R.pc.push_back(k); R.pc.push_back(k1); R.pc.push_back(off);
            k = k1;
        }
        for (int i = 0; i < n; i++)
            if (fm[i] == 0) { R.fq.push_back(i); R.fn.push_back(inv[i / 3] < 0 ? -1 : 3 * inv[i / 3] + i % 3); }
        if (std::getenv("FS_PROF")) std::fprintf(stderr, "prof: apply by runs: %d nodes, %zu runs, %zu slave nodes, %zu fixed dofs\n", N, R.pc.size() / 3, slave_nodes.size(), R.fq.size());
    }
    u.resize(3 * (size_t)N + 1); // one spare entry: the batched gather loads 4 values per node
    u[3 * (size_t)N] = 0.0;
    f.resize(3 * (size_t)N);
}

namespace {
struct Prof { // FS_PROF=1: where the time goes, printed to stderr at exit
    bool on = std::getenv("FS_PROF") != nullptr;
    double fine = 0, vcyc = 0, coarse = 0, transfer = 0, sgl = 0, chk = 0;
    long nfine = 0, nv = 0;
    double sl[2][4] = {{0}}; long nsl[2] = {0, 0}; // per apply kind (double, float): u = T x, ranges, slowest range's elements, slaves
    ~Prof()
    {
        if (on)
            for (int k = 0; k < 2; k++)
                if (nsl[k]) std::fprintf(stderr, "prof: %s applies %ld, each: u = T x %.3f ms, ranges %.3f ms (slowest range's element loop %.3f), slave rows %.3f ms\n",
                                         k ? "float" : "double", nsl[k], 1e3 * sl[k][0] / nsl[k], 1e3 * sl[k][1] / nsl[k], 1e3 * sl[k][2] / nsl[k], 1e3 * sl[k][3] / nsl[k]);
        if (on && sgl + chk > 0) std::fprintf(stderr, "prof: of u = T x, all applies: serial fixed-dof + slave part %.1f ms, zero check of x on the fixed dofs %.1f ms\n", 1e3 * sgl, 1e3 * chk);
        if (on) std::fprintf(stderr, "prof: fine applies %ld, %.1f ms (%.3f ms each); V cycles %ld, %.1f ms: coarse %.1f, restrict+prolong %.1f, fine applies inside + vector work the rest\n",
                             nfine, 1e3 * fine, nfine ? 1e3 * fine / nfine : 0.0, nv, 1e3 * vcyc, 1e3 * coarse, 1e3 * transfer);
    }
} g_prof;
struct ProfT {
    double &acc; double t0;
    explicit ProfT(double &a) : acc(a), t0(g_prof.on ? fs_now() : 0) {}
    ~ProfT() { if (g_prof.on) acc += fs_now() - t0; }
};
} // namespace

void MfOp::apply(const Vec &x, Vec &y) const { apply_impl(x, y, nullptr); }

void MfOp::apply_block(int nv, const Vec *X, Vec *Y) const
{
    if (nv <= 0) return;
    if (nv == 1) { apply(X[0], Y[0]); return; }
#ifdef FS_HAVE_BATCH4
    const Packed *pk = packed_of(this);
    const std::vector<int> *fx = fixq_of(this);
    if (pk && fx && !el_in.empty()) {
        const int n = m.nq(), N = m.n_nodes;
        bool all_zero_fix = true;
        for (int v = 0; v < nv && all_zero_fix; v++)
            for (int i : *fx)
                if (X[v][i] != 0.0) { all_zero_fix = false; break; }
        if (all_zero_fix) {
            std::vector<const double *> up((size_t)nv);
            std::vector<double *> fp((size_t)nv);
            std::vector<Vec> padded;
            for (int v = 0; v < nv; v++) {
                Y[v].resize((size_t)n);
                if (X[v].capacity() > (size_t)n) {
                    up[(size_t)v] = X[v].data();
                } else {
                    if (padded.empty()) padded.resize((size_t)nv);
                    padded[(size_t)v].resize((size_t)n + 1);
                    std::memcpy(padded[(size_t)v].data(), X[v].data(), (size_t)n * sizeof(double));
                    padded[(size_t)v][(size_t)n] = 0.0;
                    up[(size_t)v] = padded[(size_t)v].data();
                }
                fp[(size_t)v] = Y[v].data();
            }
            const double lam = m.lam, mu = m.mu;
            auto run_r = [&](int r) {
                const int lo3 = 3 * nlo[r], hi3 = 3 * nlo[r + 1];
                for (int v = 0; v < nv; v++) std::fill(fp[(size_t)v] + lo3, fp[(size_t)v] + hi3, 0.0);
                for (int q = 0; q < 4; q++)
                    run_cat_block(m, pk->cat[4 * (size_t)r + (size_t)q], q % 2 == 0, q >= 2, lo3, hi3, lam, mu, nv, up.data(), fp.data());
            };
            if (fsspin::threads() > 1 && nt <= fsspin::threads() && N >= 512) fsspin::pfor(nt, run_r);
            else {
#pragma omp parallel for schedule(static, 1) if (N > FS_PAR_MIN / 8)
                for (int r = 0; r < nt; r++) run_r(r);
            }
            for (int v = 0; v < nv; v++)
                for (int i : *fx) Y[v][i] = 0.0;
            if (!m.slip.empty())
                for (int v = 0; v < nv; v++) m.slip_project(Y[v].data());
            return;
        }
    }
#endif
    for (int v = 0; v < nv; v++) apply(X[v], Y[v]);
}

void MfOp::apply_impl(const Vec &x, Vec &y, double *out_dot) const
{
    ProfT prof_t(g_prof.fine);
    g_prof.nfine++;
    const int N = m.n_nodes;
    const double lam = m.lam, mu = m.mu; // of a model with one material: only the lazy path below knows several
    y.resize((size_t)m.nq());
    if (el_in.empty() && m.n_elems > 0) { // lazy fallback when MfOp skipped CPU range setup (e.g. OCL verbose/check)
        Vec ux(3 * (size_t)N, 0.0), fx(3 * (size_t)N, 0.0);
        for (int k = 0; k < N; k++) {
            if (m.qn[k] >= 0) {
                const size_t p = 3 * (size_t)m.qn[k];
                for (int i = 0; i < 3; i++) ux[3 * (size_t)k + i] = fm[p + i] * x[p + i];
            } else {
                const Model::Slave &s = m.slaves[m.slave_of[k]];
                const size_t pa = 3 * (size_t)s.ref_q, pt = 3 * (size_t)s.rot_q;
                const double a[3] = {fm[pa] * x[pa], fm[pa + 1] * x[pa + 1], fm[pa + 2] * x[pa + 2]};
                const double th[3] = {fm[pt] * x[pt], fm[pt + 1] * x[pt + 1], fm[pt + 2] * x[pt + 2]};
                ux[3 * (size_t)k] = a[0] + th[1] * s.r[2] - th[2] * s.r[1];
                ux[3 * (size_t)k + 1] = a[1] + th[2] * s.r[0] - th[0] * s.r[2];
                ux[3 * (size_t)k + 2] = a[2] + th[0] * s.r[1] - th[1] * s.r[0];
            }
        }
        const bool has_ji = !m.jinv.empty();
        for (int e = 0; e < m.n_elems; e++) {
            const int *c = &m.tets[10 * (size_t)e];
            double ue[30], fe[30], xe[30], ji[36], wd[4];
            for (int a = 0; a < 10; a++) {
                const double *s = &ux[3 * (size_t)c[a]];
                ue[3 * a] = s[0]; ue[3 * a + 1] = s[1]; ue[3 * a + 2] = s[2];
                if (!has_ji) { const double *xp = &m.X[3 * (size_t)c[a]]; xe[3 * a] = xp[0]; xe[3 * a + 1] = xp[1]; xe[3 * a + 2] = xp[2]; }
            }
            if (!has_ji) fs_tet10_geom_t(dN4, xe, ji, wd);
            double le, me;
            m.elem_lame(e, le, me);
            fs_tet10_apply_t(dN4, has_ji ? &m.jinv[36 * (size_t)e] : ji, has_ji ? &m.wdet[4 * (size_t)e] : wd, le, me, ue, fe);
            for (int a = 0; a < 10; a++)
                for (int i = 0; i < 3; i++) fx[3 * (size_t)c[a] + i] += fe[3 * a + i];
        }
        m.restrict(fx, y);
        for (int i = 0; i < m.nq(); i++) if (fm[i] == 0) y[i] = mean * x[i];
        m.slip_project(y.data());
        if (out_dot) *out_dot = blas::dot(x, y);
        return;
    }
    const bool lp = g_lowprec; // read on this thread: the workers have their own g_lowprec
#ifdef FS_HAVE_BATCH4
    const Packed *pk = packed_of(this);
    const bool f8 = lp && g_f8_ok && pk && !pk->cat8.empty();
    float *uf = f8 ? pk->uf.data() : nullptr, *ff = f8 ? pk->ff.data() : nullptr;
#else
    const bool f8 = false;
    float *uf = nullptr, *ff = nullptr;
#endif
    // q-node k is node k: the float kernel's input is x cast (fixed dofs zeroed from their list) and its output goes
    // straight to y; the double kernel reads x and writes y themselves when x is zero on the fixed dofs
    const std::vector<int> *fx = fixq_of(this);
    const bool id8 = fx && f8;
    const Runs *rn = runs_of(this);
    const int npc = rn ? (int)(rn->pc.size() / 3) : 0;
    // the batched gather loads 4 values per node, so reading x itself needs one entry past its end (u has it)
    bool direct = fx && !f8 && x.capacity() > x.size();
    if (direct)
        for (int i : *fx)
            if (x[i] != 0) { direct = false; break; }
    const double *up = direct ? x.data() : u.data();
    double *fp = direct ? y.data() : f.data();
    const bool pon = g_prof.on;
    double ps0 = pon ? fs_now() : 0, ps1 = 0, pel = 0;
    if (pon) g_prof.chk += ps0 - prof_t.t0;
    const bool spin = fsspin::threads() > 1; // full spinning team: expansion, ranges, and vector loops
    double pel_t[64] = {0}, dot_t[64] = {0};
    const bool want_dot = (out_dot != nullptr && nt <= 64);
    auto put = [&](int k, const double *o) __attribute__((always_inline)) {
        if (f8) { uf[4 * (size_t)k] = (float)o[0]; uf[4 * (size_t)k + 1] = (float)o[1]; uf[4 * (size_t)k + 2] = (float)o[2]; }
        else { u[3 * (size_t)k] = o[0]; u[3 * (size_t)k + 1] = o[1]; u[3 * (size_t)k + 2] = o[2]; }
    };
    auto slave_u = [&](int k) __attribute__((always_inline)) { // u = T x at a slave node: a + th x r
        const Model::Slave &s = m.slaves[m.slave_of[k]];
        const size_t pa = 3 * (size_t)s.ref_q, pt = 3 * (size_t)s.rot_q;
        const double a[3] = {fm[pa] * x[pa], fm[pa + 1] * x[pa + 1], fm[pa + 2] * x[pa + 2]};
        const double th[3] = {fm[pt] * x[pt], fm[pt + 1] * x[pt + 1], fm[pt + 2] * x[pt + 2]};
        const double o[3] = {a[0] + th[1] * s.r[2] - th[2] * s.r[1], a[1] + th[2] * s.r[0] - th[0] * s.r[2], a[2] + th[0] * s.r[1] - th[1] * s.r[0]};
        put(k, o);
    };
    auto node_u = [&](int k) __attribute__((always_inline)) { // u = T (x on the free dofs) at any node
        if (m.qn[k] < 0) { slave_u(k); return; }
        const size_t p = 3 * (size_t)m.qn[k];
        const double o[3] = {fm[p] * x[p], fm[p + 1] * x[p + 1], fm[p + 2] * x[p + 2]};
        put(k, o);
    };
    auto elem = [&](int r) {
        for (int once_ = 0; once_ < 1; once_++) { // the body leaves by continue
            const int lo = nlo[r], hi = nlo[r + 1];
            double ue[30], fe[30];
            const double pe0 = pon ? fs_now() : 0;
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
            if (f8) {
                std::fill(ff + 4 * (size_t)lo, ff + 4 * (size_t)hi, 0.0f);
                for (int q = 0; q < 4; q++) run_f8(pk->cat8[4 * (size_t)r + q], q % 2 == 0, q >= 2, 4 * lo, 4 * hi, (float)lam, (float)mu, uf, ff);
                if (pon && r < 64) pel_t[r] = fs_now() - pe0;
                if (id8) {
                    double ds = 0;
                    for (int k = lo; k < hi; k++) {
                        const size_t p3 = 3 * (size_t)k, p4 = 4 * (size_t)k;
                        const double y0 = (double)ff[p4], y1 = (double)ff[p4 + 1], y2 = (double)ff[p4 + 2];
                        y[p3] = y0; y[p3 + 1] = y1; y[p3 + 2] = y2;
                        if (want_dot) ds += x[p3] * y0 + x[p3 + 1] * y1 + x[p3 + 2] * y2;
                    }
                    if (want_dot) dot_t[r] = ds;
                    continue;
                }
                if (rn) { // y = T' f by runs; the fixed dofs and the slaves' forces follow after the region
                    double ds = 0;
                    for_runs(*rn, lo, hi, [&](int a, int b, int off) {
                        const size_t q0 = 3 * (size_t)(a - off);
                        double *yo = y.data() + q0; const double *xi = x.data() + q0; const float *fi = ff + 4 * (size_t)a;
                        for (int k = 0; k < b - a; k++) {
                            const double y0 = (double)fi[4 * k], y1 = (double)fi[4 * k + 1], y2 = (double)fi[4 * k + 2];
                            yo[3 * k] = y0; yo[3 * k + 1] = y1; yo[3 * k + 2] = y2;
                            if (want_dot) ds += xi[3 * k] * y0 + xi[3 * k + 1] * y1 + xi[3 * k + 2] * y2;
                        }
                    });
                    if (want_dot) dot_t[r] = ds;
                    continue;
                }
                double ds = 0;
                for (int k = lo; k < hi; k++) { // y = T' f; fixed dofs: mean diagonal times x
                    if (m.qn[k] < 0) continue;
                    const size_t p = 3 * (size_t)m.qn[k];
                    for (int i = 0; i < 3; i++) {
                        const double yi = fm[p + i] != 0 ? (double)ff[4 * (size_t)k + i] : mean * x[p + i];
                        y[p + i] = yi;
                        if (want_dot) ds += x[p + i] * yi;
                    }
                }
                if (want_dot) dot_t[r] = ds;
                continue;
            }
#endif
            std::fill(fp + 3 * (size_t)lo, fp + 3 * (size_t)hi, 0.0);
#ifdef FS_HAVE_BATCH4
            if (pk) {
                for (int q = 0; q < 4; q++) run_cat(m, pk->cat[4 * (size_t)r + q], q % 2 == 0, q >= 2, 3 * lo, 3 * hi, lam, mu, up, fp);
            } else
#endif
            {
            for (int e : el_in[r]) {
                const int *c = &m.tets[10 * (size_t)e];
                for (int a = 0; a < 10; a++) {
                    const double *s = &up[3 * (size_t)c[a]];
                    ue[3 * a] = s[0]; ue[3 * a + 1] = s[1]; ue[3 * a + 2] = s[2];
                }
                fs_tet10_apply_t(dN4, &m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], lam, mu, ue, fe);
                for (int a = 0; a < 10; a++) {
                    double *o = &fp[3 * (size_t)c[a]];
                    o[0] += fe[3 * a]; o[1] += fe[3 * a + 1]; o[2] += fe[3 * a + 2];
                }
            }
            for (int e : el_bd[r]) {
                const int *c = &m.tets[10 * (size_t)e];
                for (int a = 0; a < 10; a++) {
                    const double *s = &up[3 * (size_t)c[a]];
                    ue[3 * a] = s[0]; ue[3 * a + 1] = s[1]; ue[3 * a + 2] = s[2];
                }
                fs_tet10_apply_t(dN4, &m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], lam, mu, ue, fe);
                for (int a = 0; a < 10; a++)
                    if (c[a] >= lo && c[a] < hi) {
                        double *o = &fp[3 * (size_t)c[a]];
                        o[0] += fe[3 * a]; o[1] += fe[3 * a + 1]; o[2] += fe[3 * a + 2];
                    }
            }
            }
            if (pon && r < 64) pel_t[r] = fs_now() - pe0;
            if (direct) {
                if (want_dot) {
                    double ds = 0;
                    for (int k = lo; k < hi; k++) {
                        const size_t p = 3 * (size_t)k;
                        ds += x[p] * y[p] + x[p + 1] * y[p + 1] + x[p + 2] * y[p + 2];
                    }
                    dot_t[r] = ds;
                }
                continue;
            }
            if (rn) { // y = T' f by runs; the fixed dofs and the slaves' forces follow after the region
                double ds = 0;
                for_runs(*rn, lo, hi, [&](int a, int b, int off) {
                    if (b > a) {
                        const size_t q0 = 3 * (size_t)(a - off), cnt = 3 * (size_t)(b - a);
                        const double *fi = f.data() + 3 * (size_t)a, *xi = x.data() + q0;
                        double *yo = y.data() + q0;
                        if (want_dot) {
                            for (size_t j = 0; j < cnt; j++) { const double yi = fi[j]; yo[j] = yi; ds += xi[j] * yi; }
                        } else std::copy(fi, fi + cnt, yo);
                    }
                });
                if (want_dot) dot_t[r] = ds;
                continue;
            }
            double ds = 0;
            for (int k = lo; k < hi; k++) { // y = T' f; fixed dofs: mean diagonal times x
                if (m.qn[k] < 0) continue;
                const size_t p = 3 * (size_t)m.qn[k];
                for (int i = 0; i < 3; i++) {
                    const double yi = fm[p + i] != 0 ? f[3 * (size_t)k + i] : mean * x[p + i];
                    y[p + i] = yi;
                    if (want_dot) ds += x[p + i] * yi;
                }
            }
            if (want_dot) dot_t[r] = ds;
        }
    };
    if (spin) {
        if (id8) {
            auto g = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t k = lo; k < hi; k++) {
                    uf[4 * (size_t)k] = (float)x[3 * (size_t)k]; uf[4 * (size_t)k + 1] = (float)x[3 * (size_t)k + 1]; uf[4 * (size_t)k + 2] = (float)x[3 * (size_t)k + 2];
                }
            };
            if (N >= 2048) fsspin::prange(N, g); else g(0, N);
            for (int i : *fx) uf[4 * (size_t)(i / 3) + i % 3] = 0.0f;
        } else if (rn) {
            // Balanced by node ranges nlo[r]..nlo[r+1] (matching elem(r) core locality!) instead of uneven run counts
            auto gr = [&](int r) {
                const int lo = nlo[r], hi = nlo[r + 1];
                for_runs(*rn, lo, hi, [&](int a, int b, int off) {
                    const double *xs = x.data() + 3 * (size_t)(a - off);
                    if (f8) {
                        float *o = uf + 4 * (size_t)a;
                        for (int k = 0; k < b - a; k++) { o[4 * k] = (float)xs[3 * k]; o[4 * k + 1] = (float)xs[3 * k + 1]; o[4 * k + 2] = (float)xs[3 * k + 2]; }
                    } else std::copy(xs, xs + 3 * (size_t)(b - a), u.data() + 3 * (size_t)a);
                });
            };
            if (N >= 2048) fsspin::pfor(nt, gr); else for (int r = 0; r < nt; r++) gr(r);
            const double pg0 = pon ? fs_now() : 0;
            for (int j : rn->fn)
                if (j >= 0) { if (f8) uf[4 * (size_t)(j / 3) + j % 3] = 0.0f; else u[j] = 0.0; }
            const std::ptrdiff_t nsl = (std::ptrdiff_t)slave_nodes.size();
            auto gsl = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t idx = lo; idx < hi; idx++) slave_u(slave_nodes[idx]);
            };
            if (nsl >= 512) fsspin::prange(nsl, gsl); else gsl(0, nsl);
            if (pon) g_prof.sgl += fs_now() - pg0;
        } else if (!direct) {
            auto g = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                for (std::ptrdiff_t k = lo; k < hi; k++) node_u((int)k);
            };
            if (N >= 2048) fsspin::prange(N, g); else g(0, N);
        }
        if (pon) ps1 = fs_now();
        fsspin::pfor(nt, elem);
    } else {
#pragma omp parallel if (N > FS_PAR_MIN / 8)
    {
        if (id8) {
#pragma omp for schedule(static)
            for (int k = 0; k < N; k++) {
                uf[4 * (size_t)k] = (float)x[3 * (size_t)k]; uf[4 * (size_t)k + 1] = (float)x[3 * (size_t)k + 1]; uf[4 * (size_t)k + 2] = (float)x[3 * (size_t)k + 2];
            }
#pragma omp single
            for (int i : *fx) uf[4 * (size_t)(i / 3) + i % 3] = 0.0f;
        } else if (rn) {
#pragma omp for schedule(static)
            for (int z = 0; z < npc; z++) {
                const int k0 = rn->pc[3 * z], k1 = rn->pc[3 * z + 1], off = rn->pc[3 * z + 2];
                const double *xs = x.data() + 3 * (size_t)(k0 - off);
                if (f8) {
                    float *o = uf + 4 * (size_t)k0;
                    for (int k = 0; k < k1 - k0; k++) { o[4 * k] = (float)xs[3 * k]; o[4 * k + 1] = (float)xs[3 * k + 1]; o[4 * k + 2] = (float)xs[3 * k + 2]; }
                } else std::copy(xs, xs + 3 * (size_t)(k1 - k0), u.data() + 3 * (size_t)k0);
            }
#pragma omp single
            {
                const double pg0 = pon ? fs_now() : 0;
                struct Pg { double t0; bool on; ~Pg() { if (on) g_prof.sgl += fs_now() - t0; } } pg{pg0, pon};
                for (int j : rn->fn)
                    if (j >= 0) { if (f8) uf[4 * (size_t)(j / 3) + j % 3] = 0.0f; else u[j] = 0.0; }
                for (int k : slave_nodes) slave_u(k);
            }
        } else if (!direct) {
#pragma omp for schedule(static)
        for (int k = 0; k < N; k++) node_u(k);
        }
#pragma omp masked
        if (pon) ps1 = fs_now();
#pragma omp for schedule(static, 1)
        for (int r = 0; r < nt; r++) elem(r);
    }
    }
    if (pon) for (int r = 0; r < nt && r < 64; r++) pel = std::max(pel, pel_t[r]);
    double dot_adj = 0;
    if (id8 || direct)
        for (int i : *fx) { const double nv = mean * x[i]; if (want_dot) dot_adj += x[i] * (nv - y[i]); y[i] = nv; }
    if (rn)
        for (int i : rn->fq) { const double nv = mean * x[i]; if (want_dot) dot_adj += x[i] * (nv - y[i]); y[i] = nv; }
    const double ps2 = pon ? fs_now() : 0;
    for (int k : slave_nodes) { // serial: they all add into a few rows
        const Model::Slave &s = m.slaves[m.slave_of[k]];
        const double gf[3] = {f8 ? (double)ff[4 * (size_t)k] : 0.0, f8 ? (double)ff[4 * (size_t)k + 1] : 0.0, f8 ? (double)ff[4 * (size_t)k + 2] : 0.0};
        const double *g = f8 ? gf : &f[3 * (size_t)k];
        const size_t pa = 3 * (size_t)s.ref_q, pt = 3 * (size_t)s.rot_q;
        const double mo[3] = {s.r[1] * g[2] - s.r[2] * g[1], s.r[2] * g[0] - s.r[0] * g[2], s.r[0] * g[1] - s.r[1] * g[0]};
        for (int i = 0; i < 3; i++) {
            if (fm[pa + i] != 0) { y[pa + i] += g[i]; if (want_dot) dot_adj += x[pa + i] * g[i]; }
            if (fm[pt + i] != 0) { y[pt + i] += mo[i]; if (want_dot) dot_adj += x[pt + i] * mo[i]; }
        }
    }
    m.slip_project(y.data()); // x is in the range of P: x'y stays
    if (out_dot) {
        if (want_dot) {
            double ds = dot_adj;
            for (int r = 0; r < nt; r++) ds += dot_t[r];
            *out_dot = ds;
        } else *out_dot = blas::dot(x, y);
    }
    if (pon) {
        double *q = g_prof.sl[f8 ? 1 : 0];
        q[0] += ps1 - ps0; q[1] += ps2 - ps1; q[2] += pel; q[3] += fs_now() - ps2;
        g_prof.nsl[f8 ? 1 : 0]++;
    }
}

bool MfOp::apply_pre1_f8(const Vec &r, const float *dinv32, const float *dinv3, double w1, float *resf, Vec &rb_tmp) const
{
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (!g_f8_ok || el_in.empty()) return false;
    const Packed *pk = packed_of(this);
    if (!pk || pk->cat8.empty()) return false;
    const std::vector<int> *fx = fixq_of(this);
    const Runs *rn = runs_of(this);
    if (!fx && !rn) return false;

    ProfT prof_t(g_prof.fine);
    g_prof.nfine++;
    const int N = m.n_nodes;
    const float lamf = (float)m.lam, muf = (float)m.mu;
    float *uf = pk->uf.data(), *ff = pk->ff.data();
    const double *rp = r.data();
    double *tp = rb_tmp.data();
    const bool spin = fsspin::threads() > 1;
    const char *rbm = is_rb_qnode.empty() ? nullptr : is_rb_qnode.data();
    const bool pon = g_prof.on;
    double ps0 = pon ? fs_now() : 0, ps1 = 0, pel = 0;
    double pel_t[64] = {0};

    // 1. Write uf = (float)(w1 * D^-1 * r) directly (zero writes to double z! Supports scalar or 3x3 block D^-1)
    if (fx) {
        auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            if (dinv3) {
                for (std::ptrdiff_t k = lo; k < hi; k++) {
                    const size_t p3 = 3 * (size_t)k, p4 = 4 * (size_t)k, p6 = 6 * (size_t)k;
                    const double r0 = rp[p3], r1 = rp[p3 + 1], r2 = rp[p3 + 2];
                    const float *d = dinv3 + p6;
                    uf[p4]     = (float)(w1 * ((double)d[0] * r0 + (double)d[3] * r1 + (double)d[4] * r2));
                    uf[p4 + 1] = (float)(w1 * ((double)d[3] * r0 + (double)d[1] * r1 + (double)d[5] * r2));
                    uf[p4 + 2] = (float)(w1 * ((double)d[4] * r0 + (double)d[5] * r1 + (double)d[2] * r2));
                }
            } else {
                for (std::ptrdiff_t k = lo; k < hi; k++) {
                    const size_t p3 = 3 * (size_t)k, p4 = 4 * (size_t)k;
                    uf[p4]     = (float)(w1 * (double)dinv32[p3]     * rp[p3]);
                    uf[p4 + 1] = (float)(w1 * (double)dinv32[p3 + 1] * rp[p3 + 1]);
                    uf[p4 + 2] = (float)(w1 * (double)dinv32[p3 + 2] * rp[p3 + 2]);
                }
            }
        };
        if (spin && N >= 2048) fsspin::prange(N, g);
        else {
#pragma omp parallel for schedule(static) if (N > FS_PAR_MIN / 8)
            for (int k = 0; k < N; k++) g(k, k + 1);
        }
        for (int i : *fx) uf[4 * (size_t)(i / 3) + i % 3] = 0.0f;
    } else {
        auto gr = [&](int rg) {
            const int lo = nlo[rg], hi = nlo[rg + 1];
            for_runs(*rn, lo, hi, [&](int a, int b, int off) {
                const int qbase = a - off;
                float *o = uf + 4 * (size_t)a;
                if (dinv3) {
                    for (int k = 0; k < b - a; k++) {
                        const size_t qn = (size_t)(qbase + k), p = 3 * qn;
                        const double r0 = rp[p], r1 = rp[p + 1], r2 = rp[p + 2];
                        const float *d = dinv3 + 6 * qn;
                        o[4 * k]     = (float)(w1 * ((double)d[0] * r0 + (double)d[3] * r1 + (double)d[4] * r2));
                        o[4 * k + 1] = (float)(w1 * ((double)d[3] * r0 + (double)d[1] * r1 + (double)d[5] * r2));
                        o[4 * k + 2] = (float)(w1 * ((double)d[4] * r0 + (double)d[5] * r1 + (double)d[2] * r2));
                    }
                } else {
                    for (int k = 0; k < b - a; k++) {
                        const size_t p = 3 * (size_t)(qbase + k);
                        o[4 * k]     = (float)(w1 * (double)dinv32[p]     * rp[p]);
                        o[4 * k + 1] = (float)(w1 * (double)dinv32[p + 1] * rp[p + 1]);
                        o[4 * k + 2] = (float)(w1 * (double)dinv32[p + 2] * rp[p + 2]);
                    }
                }
            });
        };
        if (spin && N >= 2048) fsspin::pfor(nt, gr);
        else {
#pragma omp parallel for schedule(static, 1) if (N > FS_PAR_MIN / 8)
            for (int rg = 0; rg < nt; rg++) gr(rg);
        }
        for (int j : rn->fn) if (j >= 0) uf[4 * (size_t)(j / 3) + j % 3] = 0.0f;
        const std::ptrdiff_t nsl = (std::ptrdiff_t)slave_nodes.size();
        auto gsl = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t idx = lo; idx < hi; idx++) {
                const int k = slave_nodes[idx];
                const Model::Slave &s = m.slaves[m.slave_of[k]];
                const size_t pa = 3 * (size_t)s.ref_q, pt = 3 * (size_t)s.rot_q;
                const double a[3] = {
                    fm[pa]     * w1 * (double)dinv32[pa]     * rp[pa],
                    fm[pa + 1] * w1 * (double)dinv32[pa + 1] * rp[pa + 1],
                    fm[pa + 2] * w1 * (double)dinv32[pa + 2] * rp[pa + 2]
                };
                const double th[3] = {
                    fm[pt]     * w1 * (double)dinv32[pt]     * rp[pt],
                    fm[pt + 1] * w1 * (double)dinv32[pt + 1] * rp[pt + 1],
                    fm[pt + 2] * w1 * (double)dinv32[pt + 2] * rp[pt + 2]
                };
                uf[4 * (size_t)k]     = (float)(a[0] + th[1] * s.r[2] - th[2] * s.r[1]);
                uf[4 * (size_t)k + 1] = (float)(a[1] + th[2] * s.r[0] - th[0] * s.r[2]);
                uf[4 * (size_t)k + 2] = (float)(a[2] + th[0] * s.r[1] - th[1] * s.r[0]);
            }
        };
        if (spin && nsl >= 512) fsspin::prange(nsl, gsl); else gsl(0, nsl);
    }
    if (pon) ps1 = fs_now();

    // 2. Element ranges + L1/L2-hot fused float32 resf = (float)(r - ff) (2x smaller write & restrict read!)
    auto elem = [&](int rg) {
        const int lo = nlo[rg], hi = nlo[rg + 1];
        const double pe0 = pon ? fs_now() : 0;
        std::fill(ff + 4 * (size_t)lo, ff + 4 * (size_t)hi, 0.0f);
        for (int q = 0; q < 4; q++) run_f8(pk->cat8[4 * (size_t)rg + q], q % 2 == 0, q >= 2, 4 * lo, 4 * hi, lamf, muf, uf, ff);
        if (pon && rg < 64) pel_t[rg] = fs_now() - pe0;
        if (fx) {
            for (int k = lo; k < hi; k++) {
                const size_t p3 = 3 * (size_t)k, p4 = 4 * (size_t)k;
                resf[p3]     = (float)(rp[p3]     - (double)ff[p4]);
                resf[p3 + 1] = (float)(rp[p3 + 1] - (double)ff[p4 + 1]);
                resf[p3 + 2] = (float)(rp[p3 + 2] - (double)ff[p4 + 2]);
            }
        } else {
            for_runs(*rn, lo, hi, [&](int a, int b, int off) {
                const int qbase = a - off;
                const float *fi = ff + 4 * (size_t)a;
                for (int k = 0; k < b - a; k++) {
                    const int qn = qbase + k;
                    const size_t p = 3 * (size_t)qn;
                    if (rbm && rbm[qn]) {
                        tp[p] = (double)fi[4 * k]; tp[p + 1] = (double)fi[4 * k + 1]; tp[p + 2] = (double)fi[4 * k + 2];
                    } else {
                        resf[p]     = (float)(rp[p]     - (double)fi[4 * k]);
                        resf[p + 1] = (float)(rp[p + 1] - (double)fi[4 * k + 1]);
                        resf[p + 2] = (float)(rp[p + 2] - (double)fi[4 * k + 2]);
                    }
                }
            });
        }
    };
    if (spin) fsspin::pfor(nt, elem);
    else {
#pragma omp parallel for schedule(static, 1) if (N > FS_PAR_MIN / 8)
        for (int rg = 0; rg < nt; rg++) elem(rg);
    }
    if (pon) for (int rg = 0; rg < nt && rg < 64; rg++) pel = std::max(pel, pel_t[rg]);
    const double ps2 = pon ? fs_now() : 0;
    if (!slave_nodes.empty()) {
        slave_forces(*this, ff, tp);
        for (int qn : rb_qnodes) {
            const size_t p = 3 * (size_t)qn;
            for (int i = 0; i < 3; i++) resf[p + i] = fm[p + i] != 0 ? (float)(rp[p + i] - tp[p + i]) : 0.0f;
        }
    }
    for (int i : fix_dofs) resf[i] = 0.0f;
    for (const Model::Slip &t : m.slip) t.project(resf + 3 * (size_t)t.q);
    if (pon) {
        double *q = g_prof.sl[1];
        q[0] += ps1 - ps0; q[1] += ps2 - ps1; q[2] += pel; q[3] += fs_now() - ps2;
        g_prof.nsl[1]++;
    }
    return true;
#else
    (void)r; (void)dinv32; (void)dinv3; (void)w1; (void)resf; (void)rb_tmp;
    return false;
#endif
}

bool MfOp::apply_post1_f8(const Vec &r, const float *dinv32, const float *dinv3, double w1, const Coarse *co, const Vec *ec, Vec &z, Vec &rb_tmp, double *out_rz) const
{
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (!g_f8_ok || el_in.empty()) return false;
    const Packed *pk = packed_of(this);
    if (!pk || pk->cat8.empty()) return false;
    const std::vector<int> *fx = fixq_of(this);
    const Runs *rn = runs_of(this);
    if (!fx && !rn) return false;

    ProfT prof_t(g_prof.fine);
    g_prof.nfine++;
    const int N = m.n_nodes;
    const float lamf = (float)m.lam, muf = (float)m.mu;
    float *uf = pk->uf.data(), *ff = pk->ff.data();
    const double *rp = r.data();
    double *zp = z.data(), *tp = rb_tmp.data();
    const bool spin = fsspin::threads() > 1;
    const char *rbm = is_rb_qnode.empty() ? nullptr : is_rb_qnode.data();
    const bool pon = g_prof.on;
    double ps0 = pon ? fs_now() : 0, ps1 = 0, pel = 0;
    double pel_t[64] = {0}, rz_t[64] = {0};
    const bool want_rz = (out_rz != nullptr && nt <= 64);

    // 1. Fused uf = (float)(w1 * D^-1 * r + P(ec)) directly (zero reads/writes to double z except tiny rb_qnodes!)
    const int *p1 = nullptr, *p2 = nullptr;
    const double *uc = nullptr;
    if (co && ec) {
        if (co->mc.slaves.empty() && co->mc.nq_nodes == co->mc.n_nodes && !co->mc.has_transform) uc = ec->data();
        else { co->mc.expand(*ec, co->uc); uc = co->uc.data(); }
        p1 = co->c1.data(); p2 = co->c2.data();
    }
    auto smooth = [=](size_t qn, double &z0, double &z1, double &z2) __attribute__((always_inline)) { // w1 D^-1 r at q-node qn
        const size_t p = 3 * qn;
        if (dinv3) {
            const float *d = dinv3 + 6 * qn;
            const double r0 = rp[p], r1 = rp[p + 1], r2 = rp[p + 2];
            z0 = w1 * ((double)d[0] * r0 + (double)d[3] * r1 + (double)d[4] * r2);
            z1 = w1 * ((double)d[3] * r0 + (double)d[1] * r1 + (double)d[5] * r2);
            z2 = w1 * ((double)d[4] * r0 + (double)d[5] * r1 + (double)d[2] * r2);
        } else {
            z0 = w1 * (double)dinv32[p]     * rp[p];
            z1 = w1 * (double)dinv32[p + 1] * rp[p + 1];
            z2 = w1 * (double)dinv32[p + 2] * rp[p + 2];
        }
    };
    auto prolong = [=](size_t qn, double &z0, double &z1, double &z2) __attribute__((always_inline)) { // += P(ec) at q-node qn
        if (!p1 || p1[qn] < 0) return;
        const double *a = uc + 3 * (size_t)p1[qn];
        const int i2 = p2[qn];
        if (i2 < 0) { z0 += a[0]; z1 += a[1]; z2 += a[2]; }
        else { const double *b = uc + 3 * (size_t)i2; z0 += 0.5 * (a[0] + b[0]); z1 += 0.5 * (a[1] + b[1]); z2 += 0.5 * (a[2] + b[2]); }
    };
    if (fx) {
        auto g = [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t k = lo; k < hi; k++) {
                const size_t p4 = 4 * (size_t)k;
                double z0, z1, z2;
                smooth((size_t)k, z0, z1, z2);
                prolong((size_t)k, z0, z1, z2);
                uf[p4] = (float)z0; uf[p4 + 1] = (float)z1; uf[p4 + 2] = (float)z2;
            }
        };
        if (spin && N >= 2048) fsspin::prange(N, g);
        else {
#pragma omp parallel for schedule(static) if (N > FS_PAR_MIN / 8)
            for (int k = 0; k < N; k++) g(k, k + 1);
        }
        for (int i : *fx) uf[4 * (size_t)(i / 3) + i % 3] = 0.0f;
        for (const Model::Slip &t : m.slip) t.project(uf + 4 * (size_t)t.q);
    } else {
        auto gr = [&](int rg) {
            const int lo = nlo[rg], hi = nlo[rg + 1];
            for_runs(*rn, lo, hi, [&](int a, int b, int off) {
                const int qbase = a - off;
                float *o = uf + 4 * (size_t)a;
                for (int k = 0; k < b - a; k++) {
                    double z0, z1, z2;
                    smooth((size_t)(qbase + k), z0, z1, z2);
                    prolong((size_t)(qbase + k), z0, z1, z2);
                    o[4 * k] = (float)z0; o[4 * k + 1] = (float)z1; o[4 * k + 2] = (float)z2;
                }
            });
        };
        if (spin && N >= 2048) fsspin::pfor(nt, gr);
        else {
#pragma omp parallel for schedule(static, 1) if (N > FS_PAR_MIN / 8)
            for (int rg = 0; rg < nt; rg++) gr(rg);
        }
        for (int qn : rb_qnodes) { // exact double z1 for tiny set of rigid-body ref/rot nodes
            const size_t p = 3 * (size_t)qn;
            double z0 = w1 * (double)dinv32[p]     * rp[p];
            double z1 = w1 * (double)dinv32[p + 1] * rp[p + 1];
            double z2 = w1 * (double)dinv32[p + 2] * rp[p + 2];
            prolong((size_t)qn, z0, z1, z2);
            zp[p]     = fm[p]     != 0 ? z0 : 0.0;
            zp[p + 1] = fm[p + 1] != 0 ? z1 : 0.0;
            zp[p + 2] = fm[p + 2] != 0 ? z2 : 0.0;
            tp[p] = tp[p + 1] = tp[p + 2] = 0.0;
        }
        for (int j : rn->fn) if (j >= 0) uf[4 * (size_t)(j / 3) + j % 3] = 0.0f;
        for (const Model::Slip &t : m.slip) t.project(uf + 4 * (size_t)m.keep[(size_t)t.q]);
        const std::ptrdiff_t nsl = (std::ptrdiff_t)slave_nodes.size();
        auto gsl = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t idx = lo; idx < hi; idx++) {
                const int k = slave_nodes[idx];
                const Model::Slave &s = m.slaves[m.slave_of[k]];
                const size_t pa = 3 * (size_t)s.ref_q, pt = 3 * (size_t)s.rot_q;
                const double a[3] = {zp[pa], zp[pa + 1], zp[pa + 2]};
                const double th[3] = {zp[pt], zp[pt + 1], zp[pt + 2]};
                uf[4 * (size_t)k]     = (float)(a[0] + th[1] * s.r[2] - th[2] * s.r[1]);
                uf[4 * (size_t)k + 1] = (float)(a[1] + th[2] * s.r[0] - th[0] * s.r[2]);
                uf[4 * (size_t)k + 2] = (float)(a[2] + th[0] * s.r[1] - th[1] * s.r[0]);
            }
        };
        if (spin && nsl >= 512) fsspin::prange(nsl, gsl); else gsl(0, nsl);
    }
    if (pon) ps1 = fs_now();

    // 2. Element ranges + L1/L2-hot fused z = uf + w1 * dinv32 * (r - ff) + dot(r, z) (writes z ONCE in the whole V-cycle!)
    auto elem = [&](int rg) {
        const int lo = nlo[rg], hi = nlo[rg + 1];
        const double pe0 = pon ? fs_now() : 0;
        std::fill(ff + 4 * (size_t)lo, ff + 4 * (size_t)hi, 0.0f);
        for (int q = 0; q < 4; q++) run_f8(pk->cat8[4 * (size_t)rg + q], q % 2 == 0, q >= 2, 4 * lo, 4 * hi, lamf, muf, uf, ff);
        if (pon && rg < 64) pel_t[rg] = fs_now() - pe0;
        if (fx) {
            double ds = 0;
            if (dinv3) {
                for (int k = lo; k < hi; k++) {
                    const size_t p3 = 3 * (size_t)k, p4 = 4 * (size_t)k;
                    const float *d = dinv3 + 6 * (size_t)k;
                    const double s0 = rp[p3] - (double)ff[p4], s1 = rp[p3 + 1] - (double)ff[p4 + 1], s2 = rp[p3 + 2] - (double)ff[p4 + 2];
                    const double z0 = (double)uf[p4]     + w1 * ((double)d[0] * s0 + (double)d[3] * s1 + (double)d[4] * s2);
                    const double z1 = (double)uf[p4 + 1] + w1 * ((double)d[3] * s0 + (double)d[1] * s1 + (double)d[5] * s2);
                    const double z2 = (double)uf[p4 + 2] + w1 * ((double)d[4] * s0 + (double)d[5] * s1 + (double)d[2] * s2);
                    zp[p3] = z0; zp[p3 + 1] = z1; zp[p3 + 2] = z2;
                    if (want_rz) ds += rp[p3] * z0 + rp[p3 + 1] * z1 + rp[p3 + 2] * z2;
                }
            } else {
                for (int k = lo; k < hi; k++) {
                    const size_t p3 = 3 * (size_t)k, p4 = 4 * (size_t)k;
                    const double z0 = (double)uf[p4]     + w1 * (double)dinv32[p3]     * (rp[p3]     - (double)ff[p4]);
                    const double z1 = (double)uf[p4 + 1] + w1 * (double)dinv32[p3 + 1] * (rp[p3 + 1] - (double)ff[p4 + 1]);
                    const double z2 = (double)uf[p4 + 2] + w1 * (double)dinv32[p3 + 2] * (rp[p3 + 2] - (double)ff[p4 + 2]);
                    zp[p3] = z0; zp[p3 + 1] = z1; zp[p3 + 2] = z2;
                    if (want_rz) ds += rp[p3] * z0 + rp[p3 + 1] * z1 + rp[p3 + 2] * z2;
                }
            }
            if (want_rz) rz_t[rg] = ds;
        } else {
            double ds = 0;
            for_runs(*rn, lo, hi, [&](int a, int b, int off) {
                const int qbase = a - off;
                const float *fi = ff + 4 * (size_t)a, *ui = uf + 4 * (size_t)a;
                for (int k = 0; k < b - a; k++) {
                    const int qn = qbase + k;
                    const size_t p = 3 * (size_t)qn;
                    if (rbm && rbm[qn]) {
                        tp[p] = (double)fi[4 * k]; tp[p + 1] = (double)fi[4 * k + 1]; tp[p + 2] = (double)fi[4 * k + 2];
                    } else if (dinv3) {
                        const float *d = dinv3 + 6 * (size_t)qn;
                        const double s0 = rp[p] - (double)fi[4 * k], s1 = rp[p + 1] - (double)fi[4 * k + 1], s2 = rp[p + 2] - (double)fi[4 * k + 2];
                        const double z0 = (double)ui[4 * k]     + w1 * ((double)d[0] * s0 + (double)d[3] * s1 + (double)d[4] * s2);
                        const double z1 = (double)ui[4 * k + 1] + w1 * ((double)d[3] * s0 + (double)d[1] * s1 + (double)d[5] * s2);
                        const double z2 = (double)ui[4 * k + 2] + w1 * ((double)d[4] * s0 + (double)d[5] * s1 + (double)d[2] * s2);
                        zp[p] = z0; zp[p + 1] = z1; zp[p + 2] = z2;
                        if (want_rz) ds += rp[p] * z0 + rp[p + 1] * z1 + rp[p + 2] * z2;
                    } else {
                        const double z0 = (double)ui[4 * k]     + w1 * (double)dinv32[p]     * (rp[p]     - (double)fi[4 * k]);
                        const double z1 = (double)ui[4 * k + 1] + w1 * (double)dinv32[p + 1] * (rp[p + 1] - (double)fi[4 * k + 1]);
                        const double z2 = (double)ui[4 * k + 2] + w1 * (double)dinv32[p + 2] * (rp[p + 2] - (double)fi[4 * k + 2]);
                        zp[p] = z0; zp[p + 1] = z1; zp[p + 2] = z2;
                        if (want_rz) ds += rp[p] * z0 + rp[p + 1] * z1 + rp[p + 2] * z2;
                    }
                }
            });
            if (want_rz) rz_t[rg] = ds;
        }
    };
    if (spin) fsspin::pfor(nt, elem);
    else {
#pragma omp parallel for schedule(static, 1) if (N > FS_PAR_MIN / 8)
        for (int rg = 0; rg < nt; rg++) elem(rg);
    }
    if (pon) for (int rg = 0; rg < nt && rg < 64; rg++) pel = std::max(pel, pel_t[rg]);
    const double ps2 = pon ? fs_now() : 0;
    double rz_adj = 0;
    if (!slave_nodes.empty()) {
        slave_forces(*this, ff, tp);
        for (int qn : rb_qnodes) {
            const size_t p = 3 * (size_t)qn;
            for (int i = 0; i < 3; i++)
                if (fm[p + i] != 0) {
                    zp[p + i] += w1 * (double)dinv32[p + i] * (rp[p + i] - tp[p + i]);
                    if (want_rz) rz_adj += rp[p + i] * zp[p + i];
                }
        }
    }
    for (int i : fix_dofs) {
        const double z0 = w1 * (double)dinv32[i] * rp[i];
        const double nv = z0 + w1 * (double)dinv32[i] * (rp[i] - mean * z0);
        if (want_rz) {
            if (rbm && rbm[i / 3]) rz_adj += rp[i] * nv;
            else rz_adj += rp[i] * (nv - zp[i]);
        }
        zp[i] = nv;
    }
    if (out_rz) {
        if (want_rz) {
            double ds = rz_adj;
            for (int rg = 0; rg < nt; rg++) ds += rz_t[rg];
            *out_rz = ds;
        } else *out_rz = blas::dot(r, z);
    }
    if (pon) {
        double *q = g_prof.sl[1];
        q[0] += ps1 - ps0; q[1] += ps2 - ps1; q[2] += pel; q[3] += fs_now() - ps2;
        g_prof.nsl[1]++;
    }
    return true;
#else
    (void)r; (void)dinv32; (void)dinv3; (void)w1; (void)co; (void)ec; (void)z; (void)rb_tmp; (void)out_rz;
    return false;
#endif
}

// Direct float32 Lanczos on pk->uf/pk->ff: avoids double vector zero-fills and double<->float casts during fine lmax setup.
bool MfOp::estimate_lmax_f8(const float *dinv32, const double *diag_in, const float *dinv3, const double *diag3_in, int lz, double &lam_out) const
{
#if defined(FS_HAVE_BATCH4) && defined(__AVX__)
    if (nt > 64 || !g_f8_ok || env_num("FS_PMG_POWER_F32", 1) == 0) return false;
    const Packed *pk = packed_of(this);
    if (!pk || pk->cat8.empty() || (!m.slip.empty() && !diag3_in)) return false;
    const std::vector<int> *fx = fixq_of(this);
    const Runs *rn = runs_of(this);
    if (!fx && !rn) return false;
    const int n = m.nq(), N = m.n_nodes;
    const float lamf = (float)m.lam, muf = (float)m.mu;
    float *uf = pk->uf.data(), *ff = pk->ff.data();
    NoInitVec<float> v_buf((size_t)n), vp_buf((size_t)n);
    float *vv = v_buf.data(), *vpp = vp_buf.data();
    const char *rbm = is_rb_qnode.empty() ? nullptr : is_rb_qnode.data();
    const double *fmp = fm.data();
    const bool spin = fsspin::threads() > 1 && N >= 2048;
    const bool b3 = (dinv3 != nullptr && diag3_in != nullptr);

    double s0_t[64] = {0};
    auto start = [&](size_t qn, float *o) { // the start vector at one q-node (o: its element input), returns its part of v'Dv
        const size_t p = 3 * qn;
        float v3[3];
        for (int i = 0; i < 3; i++) {
            v3[i] = (float)(fmp[p + i] * start_hash((std::ptrdiff_t)(p + i)));
            vv[p + i] = v3[i]; vpp[p + i] = 0.0f; o[i] = v3[i];
        }
        o[3] = 0.0f;
        if (!b3) return (double)v3[0]*v3[0]*diag_in[p] + (double)v3[1]*v3[1]*diag_in[p + 1] + (double)v3[2]*v3[2]*diag_in[p + 2];
        const double *d = diag3_in + 6 * qn;
        const double v0 = v3[0], v1 = v3[1], v2 = v3[2];
        return d[0]*v0*v0 + d[1]*v1*v1 + d[2]*v2*v2 + 2.0*(d[3]*v0*v1 + d[4]*v0*v2 + d[5]*v1*v2);
    };
    auto init_rg = [&](int rg) {
        const int lo = nlo[rg], hi = nlo[rg + 1];
        double s = 0;
        if (fx) for (int k = lo; k < hi; k++) s += start((size_t)k, uf + 4 * (size_t)k);
        else for_runs(*rn, lo, hi, [&](int a, int b, int off) { for (int k = a; k < b; k++) s += start((size_t)(k - off), uf + 4 * (size_t)k); });
        s0_t[rg] = s;
    };
    if (spin) fsspin::pfor(nt, init_rg);
    else {
#pragma omp parallel for schedule(static, 1) if (N > FS_PAR_MIN / 8)
        for (int rg = 0; rg < nt; rg++) init_rg(rg);
    }
    double s0 = 0;
    for (int rg = 0; rg < nt; rg++) s0 += s0_t[rg];
    for (const Model::Slip &t : m.slip) { // the start vector goes into the range of P (block diagonal only)
        const double *d = diag3_in + 6 * (size_t)t.q;
        float *v = vv + 3 * (size_t)t.q, *o = uf + 4 * (size_t)m.keep[(size_t)t.q];
        auto e = [&]() { return d[0]*v[0]*v[0] + d[1]*v[1]*v[1] + d[2]*v[2]*v[2] + 2.0*(d[3]*v[0]*v[1] + d[4]*v[0]*v[2] + d[5]*v[1]*v[2]); };
        s0 -= e();
        t.project(v);
        s0 += e();
        o[0] = v[0]; o[1] = v[1]; o[2] = v[2];
    }
    double beta = std::sqrt(s0);

    std::vector<double> rb_w(slave_nodes.empty() ? 0 : 3 * rb_qnodes.size(), 0.0);
    std::vector<int> rb_slot;
    if (!slave_nodes.empty()) {
        rb_slot.assign((size_t)m.nq_nodes, -1);
        for (size_t idx = 0; idx < rb_qnodes.size(); idx++) rb_slot[rb_qnodes[idx]] = (int)idx;
    }
    auto expand_slaves = [&]() {
        if (slave_nodes.empty()) return;
        const std::ptrdiff_t nsl = (std::ptrdiff_t)slave_nodes.size();
        auto gsl = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            for (std::ptrdiff_t idx = lo; idx < hi; idx++) {
                const int k = slave_nodes[idx];
                const Model::Slave &s = m.slaves[m.slave_of[k]];
                const size_t pa = 3 * (size_t)s.ref_q, pt = 3 * (size_t)s.rot_q;
                const double a[3] = {fmp[pa] * (double)vv[pa], fmp[pa + 1] * (double)vv[pa + 1], fmp[pa + 2] * (double)vv[pa + 2]};
                const double th[3] = {fmp[pt] * (double)vv[pt], fmp[pt + 1] * (double)vv[pt + 1], fmp[pt + 2] * (double)vv[pt + 2]};
                uf[4 * (size_t)k]     = (float)(a[0] + th[1] * s.r[2] - th[2] * s.r[1]);
                uf[4 * (size_t)k + 1] = (float)(a[1] + th[2] * s.r[0] - th[0] * s.r[2]);
                uf[4 * (size_t)k + 2] = (float)(a[2] + th[0] * s.r[1] - th[1] * s.r[0]);
                uf[4 * (size_t)k + 3] = 0.0f;
            }
        };
        if (spin && nsl >= 512) fsspin::prange(nsl, gsl); else gsl(0, nsl);
    };
    expand_slaves();

    double al[16], be[16];
    int m_lz = 0;
    const int max_lz = std::min(lz, 16);
    double dot_t[64], norm_t[64];
    for (int step = 0; step < max_lz && beta > 0.0; step++) {
        const double sc = 1.0 / beta, bprev = step ? beta : 0.0;
        auto elem_dot = [&](int rg) {
            const int lo = nlo[rg], hi = nlo[rg + 1];
            std::fill(ff + 4 * (size_t)lo, ff + 4 * (size_t)hi, 0.0f);
            for (int q = 0; q < 4; q++) run_f8(pk->cat8[4 * (size_t)rg + q], q % 2 == 0, q >= 2, 4 * lo, 4 * hi, lamf, muf, uf, ff);
            double ds = 0;
            if (fx) {
                for (int k = lo; k < hi; k++) {
                    const size_t p3 = 3 * (size_t)k, p4 = 4 * (size_t)k;
                    ds += (double)vv[p3] * (double)ff[p4] + (double)vv[p3 + 1] * (double)ff[p4 + 1] + (double)vv[p3 + 2] * (double)ff[p4 + 2];
                }
            } else {
                for_runs(*rn, lo, hi, [&](int a, int b, int off) {
                    const int qbase = a - off;
                    const float *fi = ff + 4 * (size_t)a;
                    for (int k = 0; k < b - a; k++) {
                        const int qn = qbase + k;
                        const size_t p = 3 * (size_t)qn;
                        if (rbm && rbm[qn]) {
                            const int sl = rb_slot[qn];
                            rb_w[3 * sl] = (double)fi[4 * k]; rb_w[3 * sl + 1] = (double)fi[4 * k + 1]; rb_w[3 * sl + 2] = (double)fi[4 * k + 2];
                        } else {
                            ds += (double)vv[p] * (double)fi[4 * k] + (double)vv[p + 1] * (double)fi[4 * k + 1] + (double)vv[p + 2] * (double)fi[4 * k + 2];
                        }
                    }
                });
            }
            dot_t[rg] = ds;
        };
        if (spin) fsspin::pfor(nt, elem_dot);
        else {
#pragma omp parallel for schedule(static, 1) if (N > FS_PAR_MIN / 8)
            for (int rg = 0; rg < nt; rg++) elem_dot(rg);
        }
        double vAv = 0;
        for (int rg = 0; rg < nt; rg++) vAv += dot_t[rg];
        if (!slave_nodes.empty()) {
            for (int k : slave_nodes) {
                const Model::Slave &s = m.slaves[m.slave_of[k]];
                const double g[3] = {(double)ff[4 * (size_t)k], (double)ff[4 * (size_t)k + 1], (double)ff[4 * (size_t)k + 2]};
                const int sla = rb_slot[s.ref_q], slt = rb_slot[s.rot_q];
                const double mo[3] = {s.r[1] * g[2] - s.r[2] * g[1], s.r[2] * g[0] - s.r[0] * g[2], s.r[0] * g[1] - s.r[1] * g[0]};
                for (int i = 0; i < 3; i++) {
                    rb_w[3 * sla + i] += g[i];
                    rb_w[3 * slt + i] += mo[i];
                }
            }
            for (size_t sl = 0; sl < rb_qnodes.size(); sl++) {
                const size_t p = 3 * (size_t)rb_qnodes[sl];
                for (int i = 0; i < 3; i++)
                    if (fmp[p + i] != 0.0) vAv += (double)vv[p + i] * rb_w[3 * sl + i];
            }
        }
        const double alpha = vAv * sc * sc;
        al[m_lz] = alpha;
        if (step) be[m_lz - 1] = bprev;
        m_lz++;
        if (step + 1 >= max_lz) break;
        const float scf = (float)sc, af = (float)alpha, bpf = (float)bprev;
        auto upd_rg = [&](int rg) {
            const int lo = nlo[rg], hi = nlo[rg + 1];
            double s = 0;
            if (fx) {
                for (int k = lo; k < hi; k++) {
                    const size_t p3 = 3 * (size_t)k, p4 = 4 * (size_t)k;
                    if (b3) {
                        const float *di = dinv3 + 6 * (size_t)k;
                        const double *dg = diag3_in + 6 * (size_t)k;
                        const float w0 = ff[p4], w1_ = ff[p4 + 1], w2 = ff[p4 + 2];
                        const float dw[3] = {di[0]*w0 + di[3]*w1_ + di[4]*w2, di[3]*w0 + di[1]*w1_ + di[5]*w2, di[4]*w0 + di[5]*w1_ + di[2]*w2};
                        float t3[3];
                        for (int i = 0; i < 3; i++) {
                            const size_t idx = p3 + i;
                            const float vi = scf * vv[idx];
                            const float t = (fmp[idx] != 0.0) ? (scf * dw[i] - af * vi - (step ? bpf * vpp[idx] : 0.0f)) : 0.0f;
                            vpp[idx] = vi; vv[idx] = t; uf[p4 + i] = t; t3[i] = t;
                        }
                        const double t0 = t3[0], t1 = t3[1], t2 = t3[2];
                        s += dg[0]*t0*t0 + dg[1]*t1*t1 + dg[2]*t2*t2 + 2.0*(dg[3]*t0*t1 + dg[4]*t0*t2 + dg[5]*t1*t2);
                    } else {
                        for (int i = 0; i < 3; i++) {
                            const size_t idx = p3 + i;
                            const float vi = scf * vv[idx];
                            const float t = (fmp[idx] != 0.0) ? (scf * dinv32[idx] * ff[p4 + i] - af * vi - (step ? bpf * vpp[idx] : 0.0f)) : 0.0f;
                            vpp[idx] = vi; vv[idx] = t; uf[p4 + i] = t;
                            s += (double)t * (double)t * diag_in[idx];
                        }
                    }
                }
            } else {
                for_runs(*rn, lo, hi, [&](int a, int b, int off) {
                    const int qbase = a - off;
                    const float *fi = ff + 4 * (size_t)a;
                    float *uo = uf + 4 * (size_t)a;
                    for (int k = 0; k < b - a; k++) {
                        const int qn = qbase + k;
                        const size_t p = 3 * (size_t)qn;
                        const bool isrb = (rbm && rbm[qn]);
                        const int sl = isrb ? rb_slot[qn] : -1;
                        if (b3) {
                            const float *di = dinv3 + 6 * (size_t)qn;
                            const double *dg = diag3_in + 6 * (size_t)qn;
                            const float w0 = isrb ? (float)rb_w[3 * sl] : fi[4 * k];
                            const float w1_ = isrb ? (float)rb_w[3 * sl + 1] : fi[4 * k + 1];
                            const float w2 = isrb ? (float)rb_w[3 * sl + 2] : fi[4 * k + 2];
                            const float dw[3] = {di[0]*w0 + di[3]*w1_ + di[4]*w2, di[3]*w0 + di[1]*w1_ + di[5]*w2, di[4]*w0 + di[5]*w1_ + di[2]*w2};
                            float t3[3];
                            for (int i = 0; i < 3; i++) {
                                const size_t idx = p + i;
                                const float vi = scf * vv[idx];
                                const float t = (fmp[idx] != 0.0) ? (scf * dw[i] - af * vi - (step ? bpf * vpp[idx] : 0.0f)) : 0.0f;
                                vpp[idx] = vi; vv[idx] = t; uo[4 * k + i] = t; t3[i] = t;
                            }
                            const double t0 = t3[0], t1 = t3[1], t2 = t3[2];
                            s += dg[0]*t0*t0 + dg[1]*t1*t1 + dg[2]*t2*t2 + 2.0*(dg[3]*t0*t1 + dg[4]*t0*t2 + dg[5]*t1*t2);
                        } else {
                            for (int i = 0; i < 3; i++) {
                                const size_t idx = p + i;
                                const float vi = scf * vv[idx];
                                const float wi = isrb ? (float)rb_w[3 * sl + i] : fi[4 * k + i];
                                const float t = (fmp[idx] != 0.0) ? (scf * dinv32[idx] * wi - af * vi - (step ? bpf * vpp[idx] : 0.0f)) : 0.0f;
                                vpp[idx] = vi; vv[idx] = t; uo[4 * k + i] = t;
                                s += (double)t * (double)t * diag_in[idx];
                            }
                        }
                    }
                });
            }
            norm_t[rg] = s;
        };
        if (spin) fsspin::pfor(nt, upd_rg);
        else {
#pragma omp parallel for schedule(static, 1) if (N > FS_PAR_MIN / 8)
            for (int rg = 0; rg < nt; rg++) upd_rg(rg);
        }
        double s = 0;
        for (int rg = 0; rg < nt; rg++) s += norm_t[rg];
        beta = std::sqrt(s);
        if (!(beta > 1e-12 * std::fabs(alpha))) break;
        expand_slaves();
    }
    lam_out = m_lz > 0 ? tridiag_lmax(al, be, m_lz, 60) : 1.0;
    return true;
#else
    (void)dinv32; (void)diag_in; (void)dinv3; (void)diag3_in; (void)lz; (void)lam_out;
    return false;
#endif
}

// ---------------------------------------------------------------- p-multigrid
static inline void invert_sym3_f(const double *d, float *o, double f0, double f1, double f2)
{
    const double d00 = d[0], d11 = d[1], d22 = d[2], d01 = d[3], d02 = d[4], d12 = d[5];
    const double c00 = d11 * d22 - d12 * d12;
    const double c11 = d00 * d22 - d02 * d02;
    const double c22 = d00 * d11 - d01 * d01;
    const double c01 = d02 * d12 - d01 * d22;
    const double c02 = d01 * d12 - d02 * d11;
    const double c12 = d01 * d02 - d00 * d12;
    const double det = d00 * c00 + d01 * c01 + d02 * c02;
    if (d00 > 0 && d11 > 0 && d22 > 0 && det > 1e-12 * d00 * d11 * d22) {
        const double inv = 1.0 / det;
        o[0] = (float)(c00 * inv); o[1] = (float)(c11 * inv); o[2] = (float)(c22 * inv);
        o[3] = (float)(c01 * inv); o[4] = (float)(c02 * inv); o[5] = (float)(c12 * inv);
    } else {
        o[0] = (float)f0; o[1] = (float)f1; o[2] = (float)f2;
        o[3] = 0.0f; o[4] = 0.0f; o[5] = 0.0f;
    }
}
// ---------------------------------------------------------------- nearly flat elements
void BadElements::choose(const Model &m, const TiedNodes *ties)
{
    chosen = true;
    clear();
    n_bad = 0;
    if (env_num("FS_PATCH_TIES", 1) == 0) ties = nullptr;
    const double lim = env_num("FS_PATCH_Q", 0.1);
    const int E = m.n_elems, max_nodes = 60;
    if (!(lim > 0) || E == 0 || m.tets.size() != 10 * (size_t)E) return;
    // shape = 6 V sqrt(2) / (longest edge)^3, 1 for the regular tetrahedron
    const int nc = E < 4096 ? 1 : std::max(1, fsspin::threads());
    std::vector<std::vector<std::pair<double, int>>> found((size_t)nc);
    auto look = [&](int t) {
        for (int e = (int)((long long)E * t / nc); e < (int)((long long)E * (t + 1) / nc); e++) {
            const int *c = &m.tets[10 * (size_t)e];
            double p[4][3], l2 = 0;
            for (int a = 0; a < 4; a++) for (int i = 0; i < 3; i++) p[a][i] = m.X[3 * (size_t)c[a] + (size_t)i];
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < a; b++) {
                    const double x = p[a][0] - p[b][0], y = p[a][1] - p[b][1], z = p[a][2] - p[b][2];
                    l2 = std::max(l2, x * x + y * y + z * z);
                }
            double d[3][3];
            for (int a = 0; a < 3; a++) for (int i = 0; i < 3; i++) d[a][i] = p[a + 1][i] - p[0][i];
            const double det = d[0][0] * (d[1][1] * d[2][2] - d[1][2] * d[2][1]) - d[0][1] * (d[1][0] * d[2][2] - d[1][2] * d[2][0]) +
                               d[0][2] * (d[1][0] * d[2][1] - d[1][1] * d[2][0]);
            const double q = std::sqrt(2.0) * std::fabs(det) / std::max(l2 * std::sqrt(l2), 1e-300);
            if (q < lim) found[(size_t)t].push_back({q, e});
        }
    };
    if (nc > 1) fsspin::pfor(nc, look);
    else look(0);
    std::vector<std::pair<double, int>> bad;
    for (const auto &f : found) bad.insert(bad.end(), f.begin(), f.end());
    n_bad = (int)bad.size();
    if (bad.empty()) return;
    std::sort(bad.begin(), bad.end());
    // The work allowed: the element matrices of a twentieth of the mesh, a few numbers (float) per node
    const size_t max_els = 64 + (size_t)E / 20, max_num = 40000 + (size_t)env_num("FS_PATCH_NUM", 6) * (size_t)m.nq_nodes;
    if (bad.size() > max_els) bad.resize(max_els);

    std::vector<char> no((size_t)m.n_nodes, 0); // rigid-body slaves and nodes held in a slanted direction stay out
    std::vector<char> slip((size_t)m.nq_nodes, 0);
    for (const auto &s : m.slip) slip[(size_t)s.q] = 1;
    for (int k = 0; k < m.n_nodes; k++) no[(size_t)k] = m.qn[(size_t)k] < 0 || slip[(size_t)m.qn[(size_t)k]];
    // f(node) for every node that moves mesh node nd. Ties are eliminated only where nodes and q-nodes have one numbering.
    auto movers = [&](int nd, auto &&f) {
        if (ties && ties->id[(size_t)nd] >= 0) for (const TieTerm &t : ties->terms[(size_t)ties->id[(size_t)nd]]) f(t.q);
        else f(nd);
    };
    std::vector<int> in((size_t)m.n_nodes, -1), of_el; // node -> patch; the nodes of an element
    for (const auto &b : bad) {
        of_el.clear();
        for (int a = 0; a < 10; a++)
            movers(m.tets[10 * (size_t)b.second + (size_t)a], [&](int nd) { if (!no[(size_t)nd]) of_el.push_back(nd); });
        std::sort(of_el.begin(), of_el.end());
        of_el.erase(std::unique(of_el.begin(), of_el.end()), of_el.end());
        if (of_el.size() > (size_t)max_nodes) continue;
        std::vector<int> add, join;
        for (int nd : of_el) {
            const int p = in[(size_t)nd];
            if (p < 0) add.push_back(nd);
            else if (std::find(join.begin(), join.end(), p) == join.end()) join.push_back(p);
        }
        if (add.empty() && join.size() < 2) continue;
        std::sort(join.begin(), join.end());
        size_t total = add.size();
        for (int p : join) total += patches[(size_t)p].nodes.size();
        int to;
        if (total <= (size_t)max_nodes && !join.empty()) {
            to = join[0];
            for (size_t k = 1; k < join.size(); k++) {
                auto &o = patches[(size_t)join[k]].nodes;
                for (int nd : o) in[(size_t)nd] = to;
                patches[(size_t)to].nodes.insert(patches[(size_t)to].nodes.end(), o.begin(), o.end());
                o.clear();
            }
        } else { // on its own, over the full neighbours: with all its nodes, or the element would not be solved exactly
            to = (int)patches.size();
            patches.emplace_back();
            if (!join.empty()) add = of_el;
        }
        for (int nd : add) {
            patches[(size_t)to].nodes.push_back(nd);
            if (in[(size_t)nd] < 0) in[(size_t)nd] = to;
        }
    }
    for (Patch &p : patches) { // a patch that joined an overlapping one has nodes twice
        std::sort(p.nodes.begin(), p.nodes.end());
        p.nodes.erase(std::unique(p.nodes.begin(), p.nodes.end()), p.nodes.end());
    }
    patches.erase(std::remove_if(patches.begin(), patches.end(), [](const Patch &p) { return p.nodes.empty(); }), patches.end());
    // node -> elements, of the nodes of the patches
    std::vector<int> num((size_t)m.n_nodes, -1);
    std::vector<std::vector<int>> of;
    for (const Patch &p : patches)
        for (int nd : p.nodes) if (num[(size_t)nd] < 0) { num[(size_t)nd] = (int)of.size(); of.emplace_back(); }
    for (int e = 0; e < E; e++)
        for (int a = 0; a < 10; a++) {
            movers(m.tets[10 * (size_t)e + (size_t)a], [&](int nd) {
                const int k = num[(size_t)nd];
                if (k >= 0 && (of[(size_t)k].empty() || of[(size_t)k].back() != e)) of[(size_t)k].push_back(e);
            });
        }
    size_t els = 0, nums = 0, keep = 0;
    for (size_t k = 0; k < patches.size(); k++) { // one that does not fit is left out, the ones after it may be smaller
        Patch &p = patches[k];
        for (int nd : p.nodes) p.els.insert(p.els.end(), of[(size_t)num[(size_t)nd]].begin(), of[(size_t)num[(size_t)nd]].end());
        std::sort(p.els.begin(), p.els.end());
        p.els.erase(std::unique(p.els.begin(), p.els.end()), p.els.end());
        std::vector<int> ring;
        for (int e : p.els) for (int a = 0; a < 10; a++) movers(m.tets[10 * (size_t)e + (size_t)a], [&](int nd) { ring.push_back(nd); });
        std::sort(ring.begin(), ring.end());
        const size_t no = p.nodes.size(), nr = (size_t)(std::unique(ring.begin(), ring.end()) - ring.begin());
        const size_t want = 9 * no * (nr - no) + 9 * no * no / 2;
        if (els + p.els.size() > max_els || nums + want > max_num) continue;
        els += p.els.size();
        nums += want;
        if (keep != k) patches[keep] = std::move(p);
        keep++;
    }
    patches.resize(keep);
    if (!ties) return;
    for (const Patch &p : patches)
        for (int e : p.els)
            for (int a = 0; a < 10; a++) if (const int nd = m.tets[10 * (size_t)e + (size_t)a]; ties->id[(size_t)nd] >= 0) tied.push_back(nd);
    std::sort(tied.begin(), tied.end());
    tied.erase(std::unique(tied.begin(), tied.end()), tied.end());
    for (int nd : tied) tied_terms.push_back(ties->terms[(size_t)ties->id[(size_t)nd]]);
}

void BadElements::build(const Model &m, const char *fixed, const std::function<void(int, double *)> &ke, const double *diag3)
{
    const double strong = env_num("FS_PATCH_SPRING", 0.1); // a node whose springs reach this part of its stiffness leaves its patch
    rows.clear();
    if (patches.empty()) return;
    const std::vector<Model::Slip> &sl = m.slip;
    // u of mesh node nd = sum of C q over its q-nodes
    struct T { int q; double C[9]; };
    size_t most = 2;
    for (const auto &v : tied_terms) most = std::max(most, v.size());
    auto terms = [&](int nd, T *t) {
        int n = 1;
        const double I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (const auto at = std::lower_bound(tied.begin(), tied.end(), nd); at != tied.end() && *at == nd) {
            const std::vector<TieTerm> &v = tied_terms[(size_t)(at - tied.begin())];
            for (size_t k = 0; k < v.size(); k++) {
                const double W[9] = {v[k].w[0], 0, 0, 0, v[k].w[1], 0, 0, 0, v[k].w[2]};
                t[k].q = v[k].q;
                std::copy_n(W, 9, t[k].C);
                for (const Model::Slip &s : sl)
                    if (s.q == t[k].q) {
                        const double P[9] = {s.P[0], s.P[3], s.P[4], s.P[3], s.P[1], s.P[5], s.P[4], s.P[5], s.P[2]};
                        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) t[k].C[3 * i + j] = W[4 * i] * P[3 * i + j];
                    }
            }
            return (int)v.size();
        }
        std::copy_n(I, 9, t[0].C);
        if (m.qn[(size_t)nd] >= 0) t[0].q = m.qn[(size_t)nd];
        else {
            const Model::Slave &s = m.slaves[(size_t)m.slave_of[(size_t)nd]];
            t[0].q = s.ref_q;
            t[1].q = s.rot_q;
            const double W[9] = {0, s.r[2], -s.r[1], -s.r[2], 0, s.r[0], s.r[1], -s.r[0], 0};
            std::copy_n(W, 9, t[1].C);
            n = 2;
        }
        for (int k = 0; k < n; k++) {
            if (m.has_transform) { // u = Q q, Q by columns
                const double *Q = &m.node_Q[9 * (size_t)t[k].q];
                double D[9];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) D[3 * i + j] = t[k].C[3 * i] * Q[3 * j] + t[k].C[3 * i + 1] * Q[3 * j + 1] + t[k].C[3 * i + 2] * Q[3 * j + 2];
                std::copy_n(D, 9, t[k].C);
            }
            for (const Model::Slip &s : sl)
                if (s.q == t[k].q && t[k].q == m.qn[(size_t)nd]) {
                    const double P[9] = {s.P[0], s.P[3], s.P[4], s.P[3], s.P[1], s.P[5], s.P[4], s.P[5], s.P[2]};
                    std::copy_n(P, 9, t[k].C);
                }
        }
        return n;
    };
    auto one = [&](Patch &p) {
        p.dof.clear();
        p.np = 0;
        std::vector<int> qs, own;
        for (int nd : p.nodes) own.push_back(m.qn[(size_t)nd]);
        std::sort(own.begin(), own.end());
        std::vector<T> tv(10 * most);
        T *t[10];
        for (int a = 0; a < 10; a++) t[a] = &tv[(size_t)a * most];
        int nt[10];
        for (int e : p.els)
            for (int a = 0; a < 10; a++) {
                const int n = terms(m.tets[10 * (size_t)e + (size_t)a], t[0]);
                for (int k = 0; k < n; k++) if (!std::binary_search(own.begin(), own.end(), t[0][k].q)) qs.push_back(t[0][k].q);
            }
        std::sort(qs.begin(), qs.end());
        qs.erase(std::unique(qs.begin(), qs.end()), qs.end());
        const int no = (int)own.size();
        // all rows, fixed ones included, then the free ones
        auto place = [&](int q) {
            const auto i = std::lower_bound(own.begin(), own.end(), q);
            if (i != own.end() && *i == q) return (int)(i - own.begin());
            return no + (int)(std::lower_bound(qs.begin(), qs.end(), q) - qs.begin());
        };
        const size_t nr = 3 * (own.size() + qs.size()), w = 3 * (size_t)no;
        std::vector<double> F(nr * w, 0.0), K(900);
        for (int e : p.els) {
            ke(e, K.data());
            const int *c = &m.tets[10 * (size_t)e];
            for (int a = 0; a < 10; a++) nt[a] = terms(c[a], t[a]);
            for (int b = 0; b < 10; b++)
                for (int y = 0; y < nt[b]; y++) {
                    const int pb = place(t[b][y].q);
                    if (pb >= no) continue;
                    for (int a = 0; a < 10; a++) {
                        double KC[9];
                        for (int i = 0; i < 3; i++)
                            for (int j = 0; j < 3; j++) {
                                const double *k = &K[(size_t)(30 * (3 * a + i) + 3 * b)];
                                KC[3 * i + j] = k[0] * t[b][y].C[j] + k[1] * t[b][y].C[3 + j] + k[2] * t[b][y].C[6 + j];
                            }
                        for (int x = 0; x < nt[a]; x++) {
                            const size_t pa = (size_t)place(t[a][x].q);
                            const double *C = t[a][x].C;
                            for (int i = 0; i < 3; i++)
                                for (int j = 0; j < 3; j++)
                                    F[(3 * pa + (size_t)i) * w + 3 * (size_t)pb + (size_t)j] += C[i] * KC[j] + C[3 + i] * KC[3 + j] + C[6 + i] * KC[6 + j];
                        }
                    }
                }
        }
        std::vector<char> out((size_t)no, 0);
        if (diag3)
            for (int k = 0; k < no; k++) {
                const double *d = diag3 + 6 * (size_t)own[(size_t)k];
                const double D[9] = {d[0], d[3], d[5], d[3], d[1], d[4], d[5], d[4], d[2]};
                double M[9], more = 0, all = 0;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        const size_t at = (3 * (size_t)k + (size_t)i) * w + 3 * (size_t)k + (size_t)j;
                        M[3 * i + j] = D[3 * i + j] - F[at];
                        if (i == j) { more += M[3 * i + j]; all += std::fabs(F[at]); }
                    }
                if (more > strong * all) out[(size_t)k] = 1;
                else if (more > 1e-3 * all)
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++) F[(3 * (size_t)k + (size_t)i) * w + 3 * (size_t)k + (size_t)j] += M[3 * i + j];
            }
        std::vector<int> from;
        for (int pass = 0; pass < 2; pass++) // those of the patch, then the others
            for (size_t i = 0; i < nr; i++) {
                const bool mine = i < w && !out[i / 3];
                const int q = i < w ? own[i / 3] : qs[i / 3 - (size_t)no], d = 3 * q + (int)(i % 3);
                if (mine != (pass == 0) || fixed[d]) continue;
                p.dof.push_back(d);
                from.push_back((int)i);
                if (mine) p.np++;
            }
        const size_t np = (size_t)p.np, n = p.dof.size();
        p.B.resize((n - np) * np);
        for (size_t i = np; i < n; i++)
            for (size_t j = 0; j < np; j++) p.B[(i - np) * np + j] = (float)F[(size_t)from[i] * w + (size_t)from[j]];
        // the Cholesky factor of A_pp in double; a tangent that is not positive definite there: no patch
        std::vector<double> L(np * np), G(np * np, 0.0);
        for (size_t i = 0; i < np; i++)
            for (size_t j = 0; j < np; j++)
                L[i * np + j] = 0.5 * (F[(size_t)from[i] * w + (size_t)from[j]] + F[(size_t)from[j] * w + (size_t)from[i]]);
        bool ok = np > 0;
        for (size_t j = 0; j < np && ok; j++) {
            double d = L[j * np + j];
            const double d0 = d;
            for (size_t k = 0; k < j; k++) d -= L[j * np + k] * L[j * np + k];
            if (!(d > 1e-13 * d0) || !std::isfinite(d)) { ok = false; break; }
            d = std::sqrt(d);
            L[j * np + j] = d;
            for (size_t i = j + 1; i < np; i++) {
                double s = L[i * np + j];
                const double *li = &L[i * np], *lj = &L[j * np];
#pragma omp simd reduction(- : s)
                for (size_t k = 0; k < j; k++) s -= li[k] * lj[k];
                L[i * np + j] = s / d;
            }
        }
        if (!ok) { p.dof.clear(); p.B.clear(); p.G.clear(); p.np = 0; return; }
        for (size_t i = 0; i < np; i++) { // G = L^-1 by rows
            double *g = &G[i * np];
            g[i] = 1.0;
            for (size_t k = 0; k < i; k++) {
                const double l = L[i * np + k], *gk = &G[k * np];
                for (size_t j = 0; j <= k; j++) g[j] -= l * gk[j];
            }
            for (size_t j = 0; j <= i; j++) g[j] /= L[i * np + i];
        }
        p.G.clear();
        p.G.reserve(np * (np + 1) / 2);
        for (size_t i = 0; i < np; i++)
            for (size_t j = 0; j <= i; j++) p.G.push_back((float)G[i * np + j]);
    };
    const int n = (int)patches.size(), team = std::min(n, std::max(1, fsspin::threads()));
    auto part = [&](int t) { for (int i = t; i < n; i += team) one(patches[(size_t)i]); };
    if (team > 1) fsspin::pfor(team, part);
    else part(0);
    for (const Patch &p : patches) rows.insert(rows.end(), p.dof.begin(), p.dof.end());
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    size_t keep = 0;
    for (Patch &p : patches) {
        p.keep = keep;
        keep += (size_t)p.np;
        p.at.resize(p.dof.size());
        for (size_t i = 0; i < p.dof.size(); i++) p.at[i] = (int)(std::lower_bound(rows.begin(), rows.end(), p.dof[i]) - rows.begin());
    }
}

// d = G'G t, t gathered by the caller
static inline void patch_solve(const BadElements::Patch &p, const double *t, double *d)
{
    const size_t np = (size_t)p.np;
    const float *g = p.G.data();
    for (size_t k = 0; k < np; g += ++k) {
        double s = 0;
#pragma omp simd reduction(+ : s)
        for (size_t j = 0; j <= k; j++) s += (double)g[j] * t[j];
        d[k] = 0;
        for (size_t j = 0; j <= k; j++) d[j] += (double)g[j] * s;
    }
}

// Down through the patches: x_p = S r_p, then r_p = 0 and r_n -= A_np x_p. Back up: z_p = S (r_p of the way down
// - A_pn z_n), which replaces z_p. Each step is S + E M E' with M what comes from below, so symmetric and positive
// definite with any rounding of S and A_np.
void BadElements::before(Vec &r, Work &w) const
{
    const size_t n = rows.size();
    w.r0.resize(n); w.r1.resize(n); w.y.resize(n); w.z.resize(n); w.t.resize(360);
    w.own.resize(patches.empty() ? 0 : patches.back().keep + (size_t)patches.back().np);
    for (size_t i = 0; i < n; i++) w.r0[i] = w.r1[i] = r[(size_t)rows[i]];
    double *d = w.t.data();
    for (const Patch &p : patches) {
        const size_t np = (size_t)p.np;
        if (!np) continue;
        double *t = w.own.data() + p.keep;
        for (size_t k = 0; k < np; k++) {
            t[k] = w.r1[(size_t)p.at[k]];
            w.r1[(size_t)p.at[k]] = 0;
        }
        patch_solve(p, t, d);
        const float *b = p.B.data();
        for (size_t i = np; i < p.dof.size(); i++, b += np) {
            double s = 0;
#pragma omp simd reduction(+ : s)
            for (size_t k = 0; k < np; k++) s += (double)b[k] * d[k];
            w.r1[(size_t)p.at[i]] -= s;
        }
    }
    for (size_t i = 0; i < n; i++) r[(size_t)rows[i]] = w.r1[i];
}

double BadElements::after(Vec &r, Vec &z, Work &w) const
{
    const size_t n = rows.size();
    for (size_t i = 0; i < n; i++) {
        const size_t k = (size_t)rows[i];
        r[k] = w.r0[i];
        w.y[i] = w.z[i] = z[k];
    }
    double *t = w.t.data(), *d = t + 180;
    for (size_t q = patches.size(); q-- > 0;) {
        const Patch &p = patches[q];
        const size_t np = (size_t)p.np;
        if (!np) continue;
        std::copy_n(w.own.data() + p.keep, np, t);
        const float *b = p.B.data();
        for (size_t i = np; i < p.dof.size(); i++, b += np) {
            const double x = w.z[(size_t)p.at[i]];
            for (size_t k = 0; k < np; k++) t[k] -= x * (double)b[k];
        }
        patch_solve(p, t, d);
        for (size_t k = 0; k < np; k++) w.z[(size_t)p.at[k]] = d[k];
    }
    double more = 0;
    for (size_t i = 0; i < n; i++) {
        more += w.r0[i] * w.z[i] - w.r1[i] * w.y[i];
        z[(size_t)rows[i]] = w.z[i];
    }
    return more;
}

Pmg::Pmg(const MfOp &A_, bool singular, Pmg *from, int keep, double tol,
         std::function<void(const Coarse &, const OclTet4Level *)> on_t4)
    : A(A_), co(from && (((keep & 1) && from->amg) || &from->A.m == &A_.m) ? std::move(from->co) : build_coarse(A_.m)) // new tet4 values of another Model: at its nodes
{
    const std::ptrdiff_t n = A.size();
    // Smoother degree by size. Degree d costs 2 d fine applies per V cycle. From 127k dofs up the fine applies are
    // most of an iteration and degree 1 (damped Jacobi) is fastest on all five fine decks (5 to 60 % more iterations
    // than degree 3, less than half the cost each). On small models the fixed costs per iteration (coarse solve,
    // region starts) weigh more and degree 1 can need 80 % more iterations: degree 2 there.
    // Between the direct factor and the big meshes (4000 to 20000 tet4 rows) degree 1 with unsmoothed aggregates wins on
    // small models too. FS_HL_DISPATCH=0: as before. Not measured without supports, with slip or on a GPU: as before.
    const bool mid = env_num("FS_HL_DISPATCH", 1) != 0 && !singular && !on_t4 && A.m.slip.empty() && co.mc.nq() > 4000 && co.mc.nq() < 20000;
    degree = std::max(1, (int)env_num("FS_PMG_DEGREE", n < 60000 && !mid ? 2 : 1));
#ifdef FS_HAVE_BATCH4
    g_f8_ok = !singular || (tol >= 1e-8 && env_num("FS_F8_SINGULAR", 1) != 0);
#endif
    coarse_cycles = std::max(1, (int)env_num("FS_PMG_COARSE_CYCLES", 1));
    // The tet4 branch (assembly, hierarchy, factor) and the fine branch (diagonal, Lanczos estimate) share nothing, but side by side
    // they measured slower (clevis-tab fine 177 -> 221 ms, sprocket 1m 293 -> 341 ms): the inner teams fight for the cores.
    const bool overlap_coarse = !from && !(keep & 4) && env_num("FS_COARSE_OVERLAP", 1) != 0;
    bool fine_done = false; // the fine part runs once: a second run (hierarchy built again after a failed factor) would find diag3 freed
    struct FreeDiag3 { // single use: the block diagonal is in dinv3 once the fine part is done
        const MfOp &A;
        ~FreeDiag3() { if (pmg_single_use()) NoInitVec<double>().swap(const_cast<MfOp &>(A).diag3); }
    };
    auto fine_part = [&]() {
    FreeDiag3 free_diag3{A};
    if (from && (keep & 2) && from->lmax > 0) { lmax = from->lmax; lmin = from->lmin; }
    if (keep & 4) return; // OCL backend computes dinv and lmax on the device
    double tp = fs_now();
    bad.choose(A.m);
    if (!bad.patches.empty()) {
        const Model &m = A.m;
        double dN4[120];
        fs_tet10_ref_grads4(dN4);
        bad.build(m, m.fixed.data(), [&](int e, double *ke) {
            double xe[30], ji[36], wd[4];
            const bool has = !m.jinv.empty();
            if (!has) {
                for (int a = 0; a < 10; a++)
                    for (int i = 0; i < 3; i++) xe[3 * a + i] = m.X[3 * (size_t)m.tets[10 * (size_t)e + (size_t)a] + (size_t)i];
                fs_tet10_geom_t(dN4, xe, ji, wd);
            }
            double lam, mu;
            m.elem_lame(e, lam, mu);
            fs_tet10_ke(has ? &m.jinv[36 * (size_t)e] : ji, has ? &m.wdet[4 * (size_t)e] : wd, lam, mu, ke);
        }, nullptr);
    }
    if (g_prof.on) std::fprintf(stderr, "prof: %d flat elements, %d patches, %.1f ms\n", bad.n_bad, (int)bad.patches.size(), 1e3 * (fs_now() - tp));
    tp = fs_now();
    dinv.resize(n);
    dinv32.resize(n);
    const bool use_b3 = !A.diag3.empty() && (env_num("FS_BLOCK_JACOBI", 1) != 0 || !A.m.slip.empty());
    const std::ptrdiff_t nqn = (std::ptrdiff_t)A.m.nq_nodes;
    if (use_b3) dinv3.resize(6 * (size_t)nqn);
    // Lanczos steps on D^-1 A in the D inner product; the largest eigenvalue of the small tridiagonal matrix is the estimate
    const int lz = 6;
    const bool use_spin = fsspin::threads() > 1 && n >= 8192;
    auto build_di = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) {
        for (std::ptrdiff_t q = lo; q < hi; q++) {
            const size_t p3 = 3 * (size_t)q;
            const double i0 = 1.0 / A.diag[p3], i1 = 1.0 / A.diag[p3 + 1], i2 = 1.0 / A.diag[p3 + 2];
            dinv[p3] = i0; dinv[p3 + 1] = i1; dinv[p3 + 2] = i2;
            dinv32[p3] = (float)i0; dinv32[p3 + 1] = (float)i1; dinv32[p3 + 2] = (float)i2;
            if (use_b3) invert_sym3_f(&A.diag3[6 * (size_t)q], &dinv3[6 * (size_t)q], i0, i1, i2);
        }
    };
    if (use_spin) fsspin::prange(nqn, build_di);
    else {
#pragma omp parallel for schedule(static) if (nqn > FS_PAR_MIN / 3)
        for (std::ptrdiff_t q = 0; q < nqn; q++) build_di(q, q + 1);
    }
    if (use_b3)
        for (const Model::Slip &t : A.m.slip) { // the held directions out of the inverse block
            float *o = &dinv3[6 * (size_t)t.q];
            const double im = 1.0 / A.mean;
            for (int i = 0; i < 3; i++) { o[i] -= (float)(im * (1 - t.P[i])); o[3 + i] += (float)(im * t.P[3 + i]); }
        }
    if (from && (keep & 2) && from->lmax > 0) { lmax = from->lmax; lmin = from->lmin; return; } // warm: A's eigenvalue bound (same mesh, near shapes)
    if (keep & 4) return; // OCL backend estimates lmax on the device
    double lam = 1;
    if (A.estimate_lmax_f8(dinv32.data(), A.diag.data(), use_b3 ? dinv3.data() : nullptr, use_b3 ? A.diag3.data() : nullptr, lz, lam)) {
        if (g_prof.on) std::fprintf(stderr, "prof: fine power iteration %.1f ms (lmax estimate %.6g, f8%s)\n", 1e3 * (fs_now() - tp), lam, use_b3 ? "+b3" : "");
        lmax = env_num("FS_PMG_HIGHER", 1.15) * lam;
        lmin = env_num("FS_PMG_LOWER", 0.1) * lmax;
        return;
    }
    if (!A.m.slip.empty()) { // the scalar smoother below knows no slip nodes: keep the block one with the bound of D^-1 A, the nodes of an element
        lmax = 10;
        lmin = env_num("FS_PMG_LOWER", 0.1) * lmax;
        return;
    }
    // largest eigenvalue of D^-1 A (reuse t_, e_ to avoid extra 2*n allocations + zero-fills)
    dinv3.clear();
    t_.resize(n);
    e_.resize(n);
    Vec &v = t_, &w = e_;
    auto fillv = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) v[i] = A.fm[i] * start_hash(i); };
    if (use_spin) fsspin::prange(n, fillv);
    else {
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
        for (std::ptrdiff_t i = 0; i < n; i++) fillv(i, i + 1);
    }
    lam = 1;
#ifdef FS_HAVE_BATCH4
    LowPrec lowprec(env_num("FS_PMG_POWER_F32", 1) != 0); // the estimate does not need a double apply
#endif
    const double *dg = A.diag.data(), *di = dinv.data();
    std::unique_ptr<double[]> vp(new double[(size_t)n]); // uninitialized: parallel first-touch on k == 0!
    Vec al, be;
    double *vv = v.data(), *vpp = vp.get();
    double s0 = 0;
    if (use_spin) {
        s0 = fsspin::preduce_sum(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
            double s = 0; for (std::ptrdiff_t i = lo; i < hi; i++) s += vv[i] * vv[i] * dg[i]; return s;
        });
    } else {
#pragma omp parallel for reduction(+ : s0) schedule(static) if (n > FS_PAR_MIN)
        for (std::ptrdiff_t i = 0; i < n; i++) s0 += vv[i] * vv[i] * dg[i];
    }
    double beta = std::sqrt(s0);
    for (int k = 0; k < lz && beta > 0; k++) { // v is kept unscaled: its D norm is beta
        const double sc = 1.0 / beta, bprev = k ? beta : 0.0;
        double alpha = A.apply_dot(v, w) * sc * sc;
        const double *ww = w.data();
        double s = 0;
        if (use_spin) {
            s = fsspin::preduce_sum(n, [=](std::ptrdiff_t lo, std::ptrdiff_t hi) {
                double acc = 0;
                for (std::ptrdiff_t i = lo; i < hi; i++) {
                    const double vi = sc * vv[i], t = sc * di[i] * ww[i] - alpha * vi - (k ? bprev * vpp[i] : 0.0);
                    vpp[i] = vi; vv[i] = t; acc += t * t * dg[i];
                }
                return acc;
            });
        } else {
#pragma omp parallel for reduction(+ : s) schedule(static) if (n > FS_PAR_MIN)
            for (std::ptrdiff_t i = 0; i < n; i++) {
                const double vi = sc * vv[i], t = sc * di[i] * ww[i] - alpha * vi - (k ? bprev * vpp[i] : 0.0);
                vpp[i] = vi; vv[i] = t; s += t * t * dg[i];
            }
        }
        al.push_back(alpha);
        if (k) be.push_back(bprev);
        beta = std::sqrt(s);
        if (!(beta > 1e-12 * std::fabs(alpha))) break;
    }
    if (!al.empty()) lam = tridiag_lmax(al.data(), be.data(), (int)al.size(), 60);
#ifdef FS_HAVE_BATCH4
    lowprec.end();
#endif
    if (g_prof.on) std::fprintf(stderr, "prof: fine power iteration %.1f ms (lmax estimate %.6g)\n", 1e3 * (fs_now() - tp), lam);
    lmax = env_num("FS_PMG_HIGHER", 1.15) * lam; // a Ritz value from 6 steps is a lower bound: a little more margin
    lmin = env_num("FS_PMG_LOWER", 0.1) * lmax;
    };
    auto coarse_part = [&]() {
    if (from && (keep & 1) && from->amg) { // warm light: A's tet4 matrix, hierarchy and factor as they are
        Kc = std::move(from->Kc);
        amg = std::move(from->amg);
        return;
    }
    const int nc_t4 = co.mc.nq();
    const char *ao = std::getenv("FS_AMG_ORDER");
    const bool bsr_elig = nc_t4 > (int)env_num("FS_DIRECT_MAX", 4000) && coarse_cycles == 1 &&
                          env_num("FS_TET4_BSR", 1) != 0 && env_num("FS_GEO", 1) != 0 &&
                          (!geo_three_levels(3 * nc_t4, singular) || geo_three_on_blocks()) && env_num("FS_FAST_GEO", 1) != 0 &&
                          env_num("FS_AMG_OWN", 1) != 0 && env_num("FS_AMG_IDENT", 1) != 0 &&
                          (!ao || !*ao || std::string(ao) == "solver") &&
                          !(singular && env_num("FS_GEO_SINGULAR", 1) == 0);
    double tp = fs_now();
    if (bsr_elig && (!from || !from->amg || from->amg->is_bsr())) {
        Bsr3 B = assemble_coarse_bsr(A.m, co);
        if (g_prof.on) std::fprintf(stderr, "prof: tet4 assembly %.1f ms (bsr3)\n", 1e3 * (fs_now() - tp));
        tp = fs_now();
        if (from && from->amg && from->amg->is_bsr()) {
            amg = std::move(from->amg);
            std::function<void(const OclTet4Level *)> rcb;
            if ((keep & 4) && coarse_cycles == 1 && on_t4) rcb = [&](const OclTet4Level *tl) { on_t4(co, tl); };
            refreshed = &from->A.m == &A.m || rcb ? amg->refresh_bsr(std::move(B), std::move(rcb)) : amg->reshape_bsr(std::move(B), co.mc); // moved nodes: their rigid modes too
            if (!refreshed) {
                amg.reset();
                B = assemble_coarse_bsr(A.m, co);
            }
        }
        if (!amg) {
            std::function<void(const OclTet4Level *)> cb;
            if (overlap_coarse) cb = [&](const OclTet4Level *) { if (!fine_done) fine_part(); fine_done = true; };
            else if ((keep & 4) && coarse_cycles == 1 && on_t4) cb = [&](const OclTet4Level *tl) { on_t4(co, tl); };
            AmgSetup setup;
            setup.long_rule = true;
            setup.long_grows = true;
            // Unsmoothed from 4000 rows on, but chunky parts (35 and more entries per row, thin ones have 32) from 13000 rows as before
            if (mid && (nc_t4 < 13000 || 9.0 * (double)B.bptr.back() < 35.0 * nc_t4)) setup.umin = 4000;
            setup.device_rows = (keep & 4) && on_t4;
            amg.reset(new OrderedAmg(std::move(B), co.mc, singular, std::move(cb), setup));
            if (!amg->ok()) amg.reset();
        }
        if (amg) {
            if (g_prof.on) std::fprintf(stderr, "prof: coarse hierarchy (order + aggregation + Galerkin + factor) %.1f ms\n", 1e3 * (fs_now() - tp));
            return;
        }
        tp = fs_now();
    }
    Kc.reset(new Csr(assemble_coarse(A.m, co)));
    if (g_prof.on) std::fprintf(stderr, "prof: tet4 assembly %.1f ms\n", 1e3 * (fs_now() - tp));
    tp = fs_now();
    if (from && from->amg) { // warm mode 2: A's hierarchy with this operator's tet4 values
        amg = std::move(from->amg);
        std::function<void(const OclTet4Level *)> rcb;
        if ((keep & 4) && coarse_cycles == 1 && on_t4) rcb = [&](const OclTet4Level *tl) { on_t4(co, tl); };
        refreshed = amg->refresh(*Kc, std::move(rcb));
        if (!refreshed) amg.reset();
    }
    if (!amg) {
        std::function<void(const OclTet4Level *)> cb;
        if (overlap_coarse) cb = [&](const OclTet4Level *) { if (!fine_done) fine_part(); fine_done = true; };
        else if ((keep & 4) && coarse_cycles == 1 && on_t4) cb = [&](const OclTet4Level *tl) { on_t4(co, tl); };
        amg.reset(new OrderedAmg(*Kc, co.mc, singular, std::move(cb), true));
    }
    if (g_prof.on) std::fprintf(stderr, "prof: coarse hierarchy (order + aggregation + Galerkin + factor) %.1f ms\n", 1e3 * (fs_now() - tp));
    };
    coarse_part();
    if (!fine_done) fine_part();
    if (!(keep & 4)) {
        if (degree > 1) { r_.resize(n); d_.resize(n); t_.resize(n); }
        else {
            res_f_.resize(n);
            if (!A.slave_nodes.empty()) t_.resize(n);
        }
    }
    const int nc_t4 = co.mc.nq();
    rc_.resize(nc_t4); ec_.resize(nc_t4);
}

// A loop over the dofs; on the spinning team (one slab per thread) when it is on and FS_SPIN_VEC is
// not 0 and the vector is long enough (FS_SPIN_VMIN, default 8192), else the OpenMP loop as before
template <class F> static inline void fs_vfor(std::ptrdiff_t n, F f)
{
    static const bool vec = env_num("FS_SPIN_VEC", 1) != 0;
    static const std::ptrdiff_t vmin = (std::ptrdiff_t)env_num("FS_SPIN_VMIN", 8192);
    if (vec && n >= vmin && fsspin::threads() > 1) {
        auto g = [&](std::ptrdiff_t lo, std::ptrdiff_t hi) { for (std::ptrdiff_t i = lo; i < hi; i++) f(i); };
        fsspin::prange(n, g);
        return;
    }
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
    for (std::ptrdiff_t i = 0; i < n; i++) f(i);
}

// degree steps of Chebyshev iteration on D^-1 A for the eigenvalues in [lmin, lmax]
void Pmg::cheb(const Vec &b, Vec &x, bool zero_start) const
{
    const std::ptrdiff_t n = A.size();
    const double theta = 0.5 * (lmax + lmin), delta = 0.5 * (lmax - lmin), sigma = theta / delta;
    double rho = 1.0 / sigma;
    Vec &r = r_, &d = d_, &t = t_;
    const double w1 = 1.0 / theta;
    const float *d3 = dinv3.empty() ? nullptr : dinv3.data();
    const std::ptrdiff_t nqn = n / 3;
    if (degree == 1) { // never reads r and d again: two stored vectors less per pass
        const double it = w1;
        if (zero_start) {
            if (d3) fs_vfor(nqn, [&](std::ptrdiff_t q) {
                const size_t p = 3 * (size_t)q; const float *d = d3 + 6 * (size_t)q;
                const double b0 = b[p], b1 = b[p + 1], b2 = b[p + 2];
                x[p]     = it * ((double)d[0] * b0 + (double)d[3] * b1 + (double)d[4] * b2);
                x[p + 1] = it * ((double)d[3] * b0 + (double)d[1] * b1 + (double)d[5] * b2);
                x[p + 2] = it * ((double)d[4] * b0 + (double)d[5] * b1 + (double)d[2] * b2);
            });
            else fs_vfor(n, [&](std::ptrdiff_t i) { x[i] = dinv[i] * b[i] * it; });
        } else {
            A.apply(x, t);
            if (d3) fs_vfor(nqn, [&](std::ptrdiff_t q) {
                const size_t p = 3 * (size_t)q; const float *d = d3 + 6 * (size_t)q;
                const double s0 = b[p] - t[p], s1 = b[p + 1] - t[p + 1], s2 = b[p + 2] - t[p + 2];
                x[p]     += it * ((double)d[0] * s0 + (double)d[3] * s1 + (double)d[4] * s2);
                x[p + 1] += it * ((double)d[3] * s0 + (double)d[1] * s1 + (double)d[5] * s2);
                x[p + 2] += it * ((double)d[4] * s0 + (double)d[5] * s1 + (double)d[2] * s2);
            });
            else fs_vfor(n, [&](std::ptrdiff_t i) { x[i] += dinv[i] * (b[i] - t[i]) * it; });
        }
        return;
    }
    if (zero_start) {
        if (d3) fs_vfor(nqn, [&](std::ptrdiff_t q) {
            const size_t p = 3 * (size_t)q; const float *dm = d3 + 6 * (size_t)q;
            const double b0 = b[p], b1 = b[p + 1], b2 = b[p + 2];
            r[p] = b0; r[p + 1] = b1; r[p + 2] = b2;
            x[p]     = d[p]     = w1 * ((double)dm[0] * b0 + (double)dm[3] * b1 + (double)dm[4] * b2);
            x[p + 1] = d[p + 1] = w1 * ((double)dm[3] * b0 + (double)dm[1] * b1 + (double)dm[5] * b2);
            x[p + 2] = d[p + 2] = w1 * ((double)dm[4] * b0 + (double)dm[5] * b1 + (double)dm[2] * b2);
        });
        else fs_vfor(n, [&](std::ptrdiff_t i) {
            r[i] = b[i];
            x[i] = d[i] = dinv[i] * b[i] * w1;
        });
    } else {
        A.apply(x, t);
        if (d3) fs_vfor(nqn, [&](std::ptrdiff_t q) {
            const size_t p = 3 * (size_t)q; const float *dm = d3 + 6 * (size_t)q;
            const double r0 = b[p] - t[p], r1 = b[p + 1] - t[p + 1], r2 = b[p + 2] - t[p + 2];
            r[p] = r0; r[p + 1] = r1; r[p + 2] = r2;
            d[p]     = w1 * ((double)dm[0] * r0 + (double)dm[3] * r1 + (double)dm[4] * r2);
            d[p + 1] = w1 * ((double)dm[3] * r0 + (double)dm[1] * r1 + (double)dm[5] * r2);
            d[p + 2] = w1 * ((double)dm[4] * r0 + (double)dm[5] * r1 + (double)dm[2] * r2);
            x[p] += d[p]; x[p + 1] += d[p + 1]; x[p + 2] += d[p + 2];
        });
        else fs_vfor(n, [&](std::ptrdiff_t i) {
            r[i] = b[i] - t[i];
            d[i] = dinv[i] * r[i] * w1;
            x[i] += d[i];
        });
    }
    for (int k = 1; k < degree; k++) {
        A.apply(d, t);
        const double rn = 1.0 / (2 * sigma - rho), c1 = rn * rho, c2 = 2 * rn / delta;
        if (d3) fs_vfor(nqn, [&](std::ptrdiff_t q) {
            const size_t p = 3 * (size_t)q; const float *dm = d3 + 6 * (size_t)q;
            const double r0 = r[p] - t[p], r1 = r[p + 1] - t[p + 1], r2 = r[p + 2] - t[p + 2];
            r[p] = r0; r[p + 1] = r1; r[p + 2] = r2;
            d[p]     = c1 * d[p]     + c2 * ((double)dm[0] * r0 + (double)dm[3] * r1 + (double)dm[4] * r2);
            d[p + 1] = c1 * d[p + 1] + c2 * ((double)dm[3] * r0 + (double)dm[1] * r1 + (double)dm[5] * r2);
            d[p + 2] = c1 * d[p + 2] + c2 * ((double)dm[4] * r0 + (double)dm[5] * r1 + (double)dm[2] * r2);
            x[p] += d[p]; x[p + 1] += d[p + 1]; x[p + 2] += d[p + 2];
        });
        else fs_vfor(n, [&](std::ptrdiff_t i) {
            r[i] -= t[i];
            d[i] = c1 * d[i] + c2 * dinv[i] * r[i];
            x[i] += d[i];
        });
        rho = rn;
    }
}

void Pmg::apply(const Vec &r, Vec &z) const { apply_impl(r, z, nullptr); }

void Pmg::apply_impl(const Vec &r, Vec &z, double *out_rz) const
{
    if (bad.empty()) { vcycle(r, z, out_rz); return; }
    Vec &rw = const_cast<Vec &>(r); // changed near the patches while the V cycle runs, put back bit by bit after it
    if (bad_w_.empty()) bad_w_.resize(1);
    bad.before(rw, bad_w_[0]);
    vcycle(r, z, out_rz);
    const double more = bad.after(rw, z, bad_w_[0]);
    if (out_rz) *out_rz += more;
}

void Pmg::apply_block(int nv, const Vec *R, Vec *Z, double *out_rz) const
{
    if (nv <= 0) return;
    if (bad.empty()) { vcycle_block(nv, R, Z, out_rz); return; }
    if (bad_w_.size() < (size_t)nv) bad_w_.resize((size_t)nv);
    Vec *rw = const_cast<Vec *>(R);
    for (int v = 0; v < nv; v++) bad.before(rw[v], bad_w_[(size_t)v]);
    vcycle_block(nv, R, Z, out_rz);
    for (int v = 0; v < nv; v++) {
        const double more = bad.after(rw[v], Z[v], bad_w_[(size_t)v]);
        if (out_rz) out_rz[v] += more;
    }
}

void Pmg::vcycle(const Vec &r, Vec &z, double *out_rz) const
{
    const std::ptrdiff_t n = A.size(), nc = co.mc.nq();
    const auto &fm = A.fm;
    const std::vector<char> &cfix = co.mc.fixed;
    if (z.size() != (size_t)n) z.resize(n);
    ProfT prof_t(g_prof.vcyc);
    g_prof.nv++;
#ifdef FS_HAVE_BATCH4
    LowPrec lowprec(true); // the V cycle's applies; the outer CG's own applies stay in double
#endif
    const double w1 = 1.0 / (0.5 * (lmax + lmin));
    const float *d3 = dinv3.empty() ? nullptr : dinv3.data();
    const bool fused1 = (degree == 1 && !dinv32.empty() && res_f_.size() == (size_t)n &&
                         A.apply_pre1_f8(r, dinv32.data(), d3, w1, res_f_.data(), t_));
    if (!fused1) {
        cheb(r, z, true);
        A.apply(z, t_);
        fs_vfor(n, [&](std::ptrdiff_t i) { t_[i] = fm[i] * (r[i] - t_[i]); });
    }
    {
        ProfT pt(g_prof.transfer);
        if (fused1) co.restrict_to_f(res_f_.data(), rc_);
        else co.restrict_to(t_, rc_);
    }
    for (std::ptrdiff_t i = 0; i < nc; i++)
        if (cfix[i]) rc_[i] = 0;
    {
        ProfT pt(g_prof.coarse);
        amg->apply(rc_, ec_);
    }
    for (int c = 1; c < coarse_cycles; c++) {
        Vec kc(nc), dc(nc);
        Kc->apply(ec_, kc);
        for (std::ptrdiff_t i = 0; i < nc; i++) kc[i] = rc_[i] - kc[i];
        amg->apply(kc, dc);
        for (std::ptrdiff_t i = 0; i < nc; i++) ec_[i] += dc[i];
    }
    for (std::ptrdiff_t i = 0; i < nc; i++)
        if (cfix[i]) ec_[i] = 0;
    bool rz_done = false;
    if (fused1 && A.apply_post1_f8(r, dinv32.data(), d3, w1, &co, &ec_, z, t_, out_rz)) {
        rz_done = (out_rz != nullptr);
    } else {
        {
            ProfT pt(g_prof.transfer);
            co.prolong_add(ec_, A.fix_dofs, z);
        }
        A.m.slip_project(z.data());
        cheb(r, z, false);
    }
#ifdef FS_HAVE_BATCH4
    lowprec.end();
#endif
    A.m.slip_project(z.data()); // float rounding of the held directions out; r'z stays, r is in the range of P
    if (out_rz && !rz_done) *out_rz = blas::dot(r, z);
}

void Pmg::vcycle_block(int nv, const Vec *R, Vec *Z, double *out_rz) const
{
    if (nv <= 0) return;
    if (nv == 1) { vcycle(R[0], Z[0], out_rz); return; }
    const std::ptrdiff_t n = A.size(), nc = co.mc.nq();
    const std::vector<char> &cfix = co.mc.fixed;
    for (int v = 0; v < nv; v++) if (Z[v].size() != (size_t)n) Z[v].resize((size_t)n);

    const double w1 = 1.0 / (0.5 * (lmax + lmin));
    const float *d3 = dinv3.empty() ? nullptr : dinv3.data();

    if (degree == 1 && !dinv32.empty() && res_f_.size() == (size_t)n) {
        ProfT prof_t(g_prof.vcyc);
        g_prof.nv += nv;
        if ((int)rc_b_.size() < nv) { rc_b_.resize((size_t)nv); ec_b_.resize((size_t)nv); }
        for (int v = 0; v < nv; v++) {
            if (rc_b_[(size_t)v].size() != (size_t)nc) rc_b_[(size_t)v].resize((size_t)nc);
            if (ec_b_[(size_t)v].size() != (size_t)nc) ec_b_[(size_t)v].resize((size_t)nc);
        }

#ifdef FS_HAVE_BATCH4
        LowPrec lowprec(true);
#endif
        // Single-vector L2-hot fine pre-smooth + immediate restrict reuses pre-faulted uf/ff/res_f_ (~260 KB/core)
        // with zero extra fine RSS, then feeds all nv coarse vectors into block-batched AMG.
        bool pre_ok = true;
        for (int v = 0; v < nv; v++) {
            if (!A.apply_pre1_f8(R[v], dinv32.data(), d3, w1, res_f_.data(), t_)) { pre_ok = false; break; }
            {
                ProfT pt(g_prof.transfer);
                co.restrict_to_f(res_f_.data(), rc_b_[(size_t)v]);
            }
            double *rcd = rc_b_[(size_t)v].data();
            for (std::ptrdiff_t i = 0; i < nc; i++) if (cfix[(size_t)i]) rcd[i] = 0.0;
        }

        if (pre_ok) {
            {
                ProfT pt(g_prof.coarse);
                amg->apply_block(nv, rc_b_.data(), ec_b_.data());
            }
            for (int c = 1; c < coarse_cycles; c++) {
                Vec kc((size_t)nc), dc((size_t)nc);
                for (int v = 0; v < nv; v++) {
                    Kc->apply(ec_b_[(size_t)v], kc);
                    for (std::ptrdiff_t i = 0; i < nc; i++) kc[(size_t)i] = rc_b_[(size_t)v][(size_t)i] - kc[(size_t)i];
                    amg->apply(kc, dc);
                    for (std::ptrdiff_t i = 0; i < nc; i++) ec_b_[(size_t)v][(size_t)i] += dc[(size_t)i];
                }
            }
            for (int v = 0; v < nv; v++) {
                double *ecd = ec_b_[(size_t)v].data();
                for (std::ptrdiff_t i = 0; i < nc; i++) if (cfix[(size_t)i]) ecd[i] = 0.0;
            }
            bool post_ok = true;
            for (int v = 0; v < nv; v++) {
                if (!A.apply_post1_f8(R[v], dinv32.data(), d3, w1, &co, &ec_b_[(size_t)v], Z[v], t_, out_rz ? out_rz + v : nullptr)) {
                    post_ok = false;
                    break;
                }
            }
#ifdef FS_HAVE_BATCH4
            lowprec.end();
#endif
            if (post_ok) {
                if (!A.m.slip.empty())
                    for (int v = 0; v < nv; v++) A.m.slip_project(Z[v].data());
                return;
            }
        } else {
#ifdef FS_HAVE_BATCH4
            lowprec.end();
#endif
        }
    }
    for (int v = 0; v < nv; v++) vcycle(R[v], Z[v], out_rz ? out_rz + v : nullptr);
}

std::string Pmg::info() const
{
    char b[256];
    long long bd = 0, in = 0;
    for (const auto &v : A.el_bd) bd += (long long)v.size();
    for (const auto &v : A.el_in) in += (long long)v.size();
    const long long t4_nnz = Kc ? (long long)Kc->val.size() : (amg && amg->amg ? (long long)amg->amg->nnz() : 0LL);
    std::snprintf(b, sizeof b, "p-multigrid: Chebyshev-Jacobi degree %d on [%.4g, %.4g], tet4 space %d dofs, %lld nonzeros; element visits %lld for %d elements\n",
                  degree, lmin, lmax, co.mc.nq(), t4_nnz, bd + in, A.m.n_elems);
    std::string kern;
#ifdef FS_HAVE_BATCH4
    if (const Packed *pk = packed_of(&A)) {
        char kb[192];
        std::snprintf(kb, sizeof kb, "apply kernel: 4 elements per AVX2 register%s, %lld of %lld element visits affine\n", pk->cat8.empty() ? "" : " (V cycle: float, 8 per register)", pk->n_affine, bd + in);
        kern = kb;
    }
#endif
    return std::string(b) + kern + amg->info();
}

void set_mfop_skip_pack(bool on) { g_skip_pack = on; }
bool mfop_skip_pack() { return g_skip_pack; }
void set_mfop_compact(bool on)
{
#ifdef FS_HAVE_BATCH4
    g_compact = on;
#else
    (void)on;
#endif
}
bool mfop_release_geometry(const MfOp &A)
{
#ifdef FS_HAVE_BATCH4
    if (g_skip_pack || A.el_in.empty()) return false; // slave and rigid-body nodes only map dofs: their elements go through run_cat too
    const Packed *pk = packed_of(&A);
    if (!pk) return false;
    for (const Cat &c : pk->cat)
        if (c.n > 0 && c.geo.empty() && !c.from_x) return false; // a class still reads the model's geometry
    return true;
#else
    (void)A;
    return false;
#endif
}
MfOp::~MfOp()
{
#ifdef FS_HAVE_BATCH4
    drop(g_packed, this);
    drop(g_fixq, this);
    drop(g_runs, this);
#endif
}
void mfop_release_apply(const MfOp &A_)
{
    MfOp &A = const_cast<MfOp &>(A_);
#ifdef FS_HAVE_BATCH4
    drop(g_packed, &A_);
    drop(g_fixq, &A_);
    drop(g_runs, &A_);
#endif
    NoInitVec<double>().swap(A.fm);
    NoInitVec<double>().swap(A.diag3);
    NoInitVec<double>().swap(A.u);
    NoInitVec<double>().swap(A.f);
}
void pmg_release_fine(Pmg &P)
{
    NoInitVec<double>().swap(P.dinv);
    NoInitVec<float>().swap(P.dinv32);
    NoInitVec<float>().swap(P.dinv3);
    Vec().swap(P.r_); Vec().swap(P.d_); Vec().swap(P.t_); Vec().swap(P.rc_); Vec().swap(P.ec_); Vec().swap(P.e_);
    NoInitVec<float>().swap(P.res_f_);
    std::vector<Vec>().swap(P.rc_b_); std::vector<Vec>().swap(P.ec_b_);
    P.bad.clear(); std::vector<BadElements::Work>().swap(P.bad_w_);
}
void set_mfop_lowprec(bool on) {
#ifdef FS_HAVE_BATCH4
    g_lowprec = on;
#else
    (void)on;
#endif
}

} // namespace fs
