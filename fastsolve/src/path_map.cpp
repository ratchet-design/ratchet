// Ties between two equally good elements are decided by the last bit, as in numpy: no fused multiply-add in this file.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#include "path_map.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>

#include <omp.h>

#ifdef _WIN32
#include <malloc.h>
#elif defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define PM_SIMD  // needs /openmp:experimental there
#else
#define PM_SIMD _Pragma("omp simd")
#endif

namespace pathmap {

void* raw_memory(size_t bytes) {
#ifdef _WIN32
    void* p = _aligned_malloc(bytes + 1, 64);
#else
    constexpr size_t H = size_t(1) << 21;
    const bool large = bytes >= 2 * H;
    const size_t a = large ? H : 64;
    void* p = std::aligned_alloc(a, (bytes + a) / a * a);
#ifdef MADV_HUGEPAGE
    if (p && large) madvise(p, bytes, MADV_HUGEPAGE);
#endif
#endif
    if (!p) throw std::bad_alloc();
    return p;
}
void raw_free(void* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

namespace {

constexpr double INSIDE = -1e-12;   // taken at once
constexpr double NEARLY = -1e-9;    // still counts as inside
constexpr int INFO_BYTES = 84, HEAD_BYTES = 24;
constexpr int EDGE[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};

inline double dot3(double a, double b, double c) { return (a + c) + b; }  // the order in which numpy adds them
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int team(int threads) { return threads > 0 ? threads : omp_get_max_threads(); }
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error("path_map: " + s); }

// ---------------------------------------------------------------- bodies
struct Box {
    double lo[3], hi[3];
    Box() { for (int d = 0; d < 3; ++d) lo[d] = std::numeric_limits<double>::infinity(), hi[d] = -lo[d]; }
    void add(const double* x) { for (int d = 0; d < 3; ++d) lo[d] = std::min(lo[d], x[d]), hi[d] = std::max(hi[d], x[d]); }
    void add(const Box& b) { for (int d = 0; d < 3; ++d) lo[d] = std::min(lo[d], b.lo[d]), hi[d] = std::max(hi[d], b.hi[d]); }
};

struct Bodies {
    Buf<int32_t> of;           // per node, -1: node without element
    std::vector<Box> box;
};

Bodies find_bodies(const MeshView& m, int nt) {
    const int64_t n = m.n_nodes;
    auto parent = std::make_unique<std::atomic<int32_t>[]>(size_t(n));  // -1: not used by a corner
    Bodies r;
    r.of = Buf<int32_t>(size_t(n));
    constexpr auto R = std::memory_order_relaxed;
    bool bad = false;
#pragma omp parallel num_threads(nt)
    {
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) parent[i].store(-1, R);
#pragma omp for schedule(static) reduction(|| : bad)
        for (int64_t e = 0; e < m.n_elems; ++e)
            for (int j = 0; j < m.npe; ++j) {
                const int32_t v = m.tets[e * m.npe + j];
                if (v < 0 || v >= n) bad = true;
                else if (j < 4) parent[v].store(v, R);
            }
    }
    if (bad) fail("an element names a node that does not exist");
    auto find = [&](int32_t a) {
        for (;;) {
            int32_t p = parent[a].load(R);
            if (p == a) return a;
            const int32_t q = parent[p].load(R);
            if (q != p) parent[a].compare_exchange_weak(p, q, R);
            a = q;
        }
    };
#pragma omp parallel for schedule(static) num_threads(nt)
    for (int64_t e = 0; e < m.n_elems; ++e)
        for (int j = 1; j < 4; ++j) {
            int32_t a = m.tets[e * m.npe], b = m.tets[e * m.npe + j];
            for (;;) {
                a = find(a), b = find(b);
                if (a == b) break;
                if (a < b) std::swap(a, b);  // the smallest node number leads
                int32_t want = a;
                if (parent[a].compare_exchange_strong(want, b, std::memory_order_acq_rel)) break;
            }
        }
    std::vector<int32_t> roots;
#pragma omp parallel num_threads(nt)
    {
        std::vector<int32_t> mine;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const int32_t p = parent[i].load(R);
            r.of[i] = p < 0 ? -1 : find(int32_t(i));
            if (p == i) mine.push_back(p);
        }
#pragma omp critical(path_map_roots)
        roots.insert(roots.end(), mine.begin(), mine.end());
    }
    std::sort(roots.begin(), roots.end());
    r.box.resize(roots.size());
#pragma omp parallel num_threads(nt)
    {
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i)
            if (r.of[i] >= 0) r.of[i] = int32_t(std::lower_bound(roots.begin(), roots.end(), r.of[i]) - roots.begin());
        if (m.npe > 4) {
#pragma omp for schedule(static)
            for (int64_t e = 0; e < m.n_elems; ++e) {
                const int32_t* t = m.tets + e * m.npe;
                const int32_t b = r.of[t[0]];
                for (int j = 4; j < m.npe; ++j) reinterpret_cast<std::atomic<int32_t>*>(&r.of[t[j]])->store(b, R);
            }
        }
        std::vector<Box> mine(roots.size());
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i)
            if (r.of[i] >= 0) mine[r.of[i]].add(m.xyz + 3 * i);
#pragma omp critical(path_map_boxes)
        for (size_t b = 0; b < mine.size(); ++b) r.box[b].add(mine[b]);
    }
    return r;
}

// Coarse body of every fine one: smallest sum of the box differences (Hungarian method).
std::vector<int> match_bodies(const std::vector<Box>& a, const std::vector<Box>& b) {
    const int n = int(b.size());
    if (a.size() != b.size()) fail(std::to_string(a.size()) + " coarse bodies, " + std::to_string(n) + " fine ones");
    auto cost = [&](int i, int j) {
        double s = 0;
        for (int d = 0; d < 3; ++d) s += std::abs(b[i].lo[d] - a[j].lo[d]) + std::abs(b[i].hi[d] - a[j].hi[d]);
        return s;
    };
    std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);
    std::vector<int> row(n + 1, 0), way(n + 1, 0);
    for (int i = 1; i <= n; ++i) {
        row[0] = i;
        int j0 = 0;
        std::vector<double> least(n + 1, std::numeric_limits<double>::infinity());
        std::vector<char> done(n + 1, 0);
        do {
            done[j0] = 1;
            const int i0 = row[j0];
            int j1 = 0;
            double delta = std::numeric_limits<double>::infinity();
            for (int j = 1; j <= n; ++j)
                if (!done[j]) {
                    const double c = cost(i0 - 1, j - 1) - u[i0] - v[j];
                    if (c < least[j]) least[j] = c, way[j] = j0;
                    if (least[j] < delta) delta = least[j], j1 = j;
                }
            for (int j = 0; j <= n; ++j)
                if (done[j]) u[row[j]] += delta, v[j] -= delta;
                else least[j] -= delta;
            j0 = j1;
        } while (row[j0] != 0);
        do {
            const int j1 = way[j0];
            row[j0] = row[j1];
            j0 = j1;
        } while (j0);
    }
    std::vector<int> out(n);
    for (int j = 1; j <= n; ++j) out[row[j] - 1] = j - 1;
    return out;
}

// ---------------------------------------------------------------- search
struct Tet {
    double g[9], p0[3];
    double low(const double* x, double* l) const {
        const double a = x[0] - p0[0], b = x[1] - p0[1], c = x[2] - p0[2];
        l[1] = dot3(g[0] * a, g[1] * b, g[2] * c);
        l[2] = dot3(g[3] * a, g[4] * b, g[5] * c);
        l[3] = dot3(g[6] * a, g[7] * b, g[8] * c);
        l[0] = 1.0 - (l[1] + l[2] + l[3]);
        return std::min(std::min(l[0], l[1]), std::min(l[2], l[3]));
    }
};

struct Grid {                  // cells of one body; entries of cell c: item[ptr[c]..ptr[c + 1]), ascending
    double lo[3], h[3], inv[3];
    int n[3];
    Buf<int32_t> ptr, item;
    int64_t cells() const { return int64_t(n[0]) * n[1] * n[2]; }
    int64_t id(int i, int j, int k) const { return (int64_t(k) * n[1] + j) * n[0] + i; }
    int at(double x, int d) const {
        const double q = (x - lo[d]) * inv[d];
        return q <= 0 ? 0 : q >= n[d] ? n[d] - 1 : int(q);
    }
    void shape(const Box& b, const double* mean_extent, int64_t items) {
        double size[3];
        for (int d = 0; d < 3; ++d) {
            const double w = b.hi[d] - b.lo[d], pad = 1e-9 * w + 1e-300;
            lo[d] = b.lo[d] - pad, size[d] = w + 2 * pad;
            n[d] = int(std::clamp(std::ceil(size[d] / (0.6 * mean_extent[d] + 1e-300)), 1.0, 2000.0));
        }
        while (cells() > 8 * items + 64) for (int d = 0; d < 3; ++d) n[d] = std::max(1, int(n[d] * 0.8));
        for (int d = 0; d < 3; ++d) h[d] = size[d] / n[d], inv[d] = n[d] / size[d];
    }
    // each(item, put) calls put(cell) for every cell of the item
    template <class F> void fill(int64_t items, int nt, F each) {
        const int64_t nc = cells();
        auto next = std::make_unique<std::atomic<int32_t>[]>(size_t(nc));
        ptr = Buf<int32_t>(size_t(nc + 1));
        constexpr auto R = std::memory_order_relaxed;
        int64_t s = 0;
#pragma omp parallel num_threads(nt)
        {
            std::vector<std::pair<int32_t, int32_t>> mine;
            mine.reserve(size_t(12 * (items / omp_get_num_threads() + 1)));
#pragma omp for schedule(static)
            for (int64_t c = 0; c < nc; ++c) next[c].store(0, R);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < items; ++i) each(i, [&](int64_t c) { mine.emplace_back(int32_t(c), int32_t(i)), next[c].fetch_add(1, R); });
#pragma omp single
            {
                for (int64_t c = 0; c < nc; ++c) {
                    ptr[c] = int32_t(s);
                    s += next[c].load(R);
                    next[c].store(ptr[c], R);
                }
                ptr[nc] = int32_t(s);
                item = Buf<int32_t>(size_t(s));
            }
            for (const auto& q : mine) item[next[q.first].fetch_add(1, R)] = q.second;
#pragma omp barrier
#pragma omp for schedule(static)
            for (int64_t c = 0; c < nc; ++c) std::sort(item.data() + ptr[c], item.data() + ptr[c + 1]);
        }
        if (s > std::numeric_limits<int32_t>::max()) fail("search grid too large");
    }
};

struct Searcher {              // one coarse body
    std::vector<int32_t> elems;  // numbers in the mesh
    Box box;
    double extent[3] = {0, 0, 0};
    Grid tets, mids;           // items are positions in elems
    Buf<double> centre;        // x, y, z arrays one after the other, in the order of mids.item
};

// Element with the largest lowest coordinate among the k with the nearest centroids (of equal ones: the nearest).
int32_t best_near(const Searcher& s, const std::vector<int32_t>& elems, const Tet* tet, const double* x, int k, double* lam) {
    struct Cand { double d2, low; int32_t item; };
    thread_local std::vector<double> dist;
    thread_local std::vector<Cand> cand;
    const Grid& g = s.mids;
    const int64_t n = int64_t(elems.size());
    const double *X = s.centre.data(), *Y = X + n, *Z = Y + n;
    int c[3];
    for (int d = 0; d < 3; ++d) c[d] = g.at(x[d], d);
    for (int r = 3;; r += 2) {
        int a[3], b[3];
        double free = std::numeric_limits<double>::infinity();  // everything nearer than this is in the block
        for (int d = 0; d < 3; ++d) {
            a[d] = std::max(0, c[d] - r), b[d] = std::min(g.n[d] - 1, c[d] + r);
            if (a[d] > 0) free = std::min(free, x[d] - (g.lo[d] + a[d] * g.h[d]));
            if (b[d] < g.n[d] - 1) free = std::min(free, g.lo[d] + (b[d] + 1) * g.h[d] - x[d]);
        }
        const bool all = free == std::numeric_limits<double>::infinity();
        const double f2 = free > 0 ? free * free : 0.0;
        cand.clear();
        for (int kz = a[2]; kz <= b[2]; ++kz)
            for (int j = a[1]; j <= b[1]; ++j) {
                const int32_t p = g.ptr[g.id(a[0], j, kz)], m = g.ptr[g.id(b[0], j, kz) + 1] - p;
                if (int(dist.size()) < m) dist.resize(size_t(m));
                double* D = dist.data();
PM_SIMD
                for (int32_t q = 0; q < m; ++q) {
                    const double e0 = x[0] - X[p + q], e1 = x[1] - Y[p + q], e2 = x[2] - Z[p + q];
                    D[q] = e0 * e0 + e1 * e1 + e2 * e2;
                }
                for (int32_t q = 0; q < m; ++q) if (D[q] < f2) cand.push_back({D[q], 0.0, g.item[p + q]});
            }
        if (int(cand.size()) < k && !all) continue;
        auto nearer = [](const Cand& u, const Cand& v) { return u.d2 < v.d2 || (u.d2 == v.d2 && u.item < v.item); };
        if (int(cand.size()) > k) std::nth_element(cand.begin(), cand.begin() + k, cand.end(), nearer), cand.resize(size_t(k));
        const Cand* best = nullptr;
        for (Cand& q : cand) {
            double l[4];
            q.low = tet[elems[q.item]].low(x, l);
            if (!best || q.low > best->low || (q.low == best->low && nearer(q, *best))) best = &q, std::memcpy(lam, l, sizeof l);
        }
        return elems[best->item];
    }
}

void shape10(const double* l, double* N) {
    for (int i = 0; i < 4; ++i) N[i] = l[i] * (2 * l[i] - 1);
    for (int q = 0; q < 6; ++q) N[4 + q] = 4 * l[EDGE[q][0]] * l[EDGE[q][1]];
}

void check(const Weights& w, const MeshView& c, const Path& p) {
    if (w.n_coarse != c.n_nodes || w.n_elems != c.n_elems || w.npe != c.npe) fail("the weights belong to another coarse mesh");
    if (p.n_nodes != c.n_nodes) fail("path with " + std::to_string(p.n_nodes) + " nodes for a mesh with " + std::to_string(c.n_nodes));
}

// Values of the fine nodes a..b; out[k] is the start of increment k for node a
void values(const Weights& w, const MeshView& c, const Path& p, const uint8_t* held, int64_t a, int64_t b, double* const* out) {
    const int K = int(p.n_inc), nc = p.stride;
    std::vector<double> sum(size_t(nc) + 1);
    double* s = sum.data();
    for (int64_t i = a; i < b; ++i) {
        const int32_t e = w.elem[i];
        if (e < 0) std::memcpy(s, p.u.data() + int64_t(-1 - e) * nc, sizeof(double) * nc);
        else {
            const int32_t* t = c.tets + int64_t(e) * c.npe;
            double N[10];
            if (c.npe == 10) shape10(&w.lam[4 * i], N);
            else std::memcpy(N, &w.lam[4 * i], sizeof(double) * 4);
            const double* q[10];
            for (int j = 0; j < c.npe; ++j) q[j] = p.u.data() + int64_t(t[j]) * nc;
            for (int m = 0; m < nc; m += 4) {
                double v[4] = {0, 0, 0, 0};
                for (int j = 0; j < c.npe; ++j)
PM_SIMD
                    for (int r = 0; r < 4; ++r) v[r] += N[j] * q[j][m + r];
                std::memcpy(s + m, v, sizeof v);
            }
        }
        const uint8_t* h = held ? held + 3 * i : nullptr;
        for (int k = 0; k < K; ++k)
            for (int d = 0; d < 3; ++d) out[k][3 * (i - a) + d] = h && h[d] ? 0.0 : s[3 * k + d];
    }
}

}  // namespace

// ---------------------------------------------------------------- weights
Weights build_weights(const MeshView& c, const MeshView& f, int threads, Stats* st) {
    const int nt = team(threads);
    Stats dummy;
    Stats& S = st ? *st : dummy;
    for (const MeshView* m : {&c, &f}) {
        if (m->npe != 4 && m->npe != 10) fail("only tets with 4 or 10 nodes");
        if (m->n_nodes > std::numeric_limits<int32_t>::max() || m->n_elems < 1) fail("mesh size");
    }
    double t0 = now();
    auto lap = [&](double& to) { const double t = now(); to += t - t0, t0 = t; };
    const Bodies cb = find_bodies(c, nt), fb = find_bodies(f, nt);
    const std::vector<int> body = match_bodies(cb.box, fb.box);
    std::vector<int32_t> lone_c, lone_f;
    for (int64_t i = 0; i < c.n_nodes; ++i) if (cb.of[i] < 0) lone_c.push_back(int32_t(i));
    for (int64_t i = 0; i < f.n_nodes; ++i) if (fb.of[i] < 0) lone_f.push_back(int32_t(i));
    auto by_place = [](std::vector<int32_t>& v, const int* place) {
        if (place) std::sort(v.begin(), v.end(), [&](int32_t a, int32_t b) { return place[a] < place[b]; });
    };
    by_place(lone_c, c.place), by_place(lone_f, f.place);
    if (lone_c.size() != lone_f.size()) fail(std::to_string(lone_c.size()) + " coarse nodes without element, " + std::to_string(lone_f.size()) + " fine ones");
    lap(S.bodies);

    Buf<Tet> tet(size_t(c.n_elems));
    std::vector<Searcher> search(cb.box.size());
    struct Part { double w[3] = {0, 0, 0}; std::vector<int32_t> el; };
    std::vector<std::vector<Part>> parts(size_t(nt), std::vector<Part>(search.size()));  // per thread and body
#pragma omp parallel num_threads(nt)
    {
        std::vector<Part>& mine = parts[size_t(omp_get_thread_num())];
#pragma omp for schedule(static)
        for (int64_t e = 0; e < c.n_elems; ++e) {
            const int32_t* t = c.tets + e * c.npe;
            const double *p0 = c.xyz + 3 * int64_t(t[0]), *p1 = c.xyz + 3 * int64_t(t[1]), *p2 = c.xyz + 3 * int64_t(t[2]), *p3 = c.xyz + 3 * int64_t(t[3]);
            double e1[3], e2[3], e3[3];
            Part& b = mine[cb.of[t[0]]];
            b.el.push_back(int32_t(e));
            for (int d = 0; d < 3; ++d) {
                e1[d] = p1[d] - p0[d], e2[d] = p2[d] - p0[d], e3[d] = p3[d] - p0[d];
                b.w[d] += std::max({p0[d], p1[d], p2[d], p3[d]}) - std::min({p0[d], p1[d], p2[d], p3[d]});
                tet[e].p0[d] = p0[d];
            }
            auto cross = [](const double* a, const double* q, double* o) {
                o[0] = a[1] * q[2] - a[2] * q[1], o[1] = a[2] * q[0] - a[0] * q[2], o[2] = a[0] * q[1] - a[1] * q[0];
            };
            double* g = tet[e].g;
            cross(e2, e3, g), cross(e3, e1, g + 3), cross(e1, e2, g + 6);
            const double det = e1[0] * g[0] + e1[1] * g[1] + e1[2] * g[2];
            for (int q = 0; q < 9; ++q) g[q] /= det;
        }
    }
    for (const std::vector<Part>& mine : parts)
        for (size_t b = 0; b < mine.size(); ++b) {
            search[b].elems.insert(search[b].elems.end(), mine[b].el.begin(), mine[b].el.end());
            for (int d = 0; d < 3; ++d) search[b].extent[d] += mine[b].w[d];
        }
    for (size_t b = 0; b < search.size(); ++b) {
        Searcher& s = search[b];
        const int64_t n = int64_t(s.elems.size());
        for (double& w : s.extent) w /= double(n);
        s.box = cb.box[b];
        s.tets.shape(s.box, s.extent, n);
        const Grid& G = s.tets;
        s.tets.fill(n, nt, [&](int64_t i, auto put) {
            const int32_t e = s.elems[i];
            const Tet& T = tet[e];
            const int32_t* t = c.tets + int64_t(e) * c.npe;
            int a[3], z[3];
            for (int d = 0; d < 3; ++d) {
                double lo = c.xyz[3 * int64_t(t[0]) + d], hi = lo;
                for (int j = 1; j < 4; ++j) lo = std::min(lo, c.xyz[3 * int64_t(t[j]) + d]), hi = std::max(hi, c.xyz[3 * int64_t(t[j]) + d]);
                const double pad = 1e-7 * G.h[d];
                a[d] = G.at(lo - pad, d), z[d] = G.at(hi + pad, d);
            }
            double room[4] = {0, 0, 0, 0};  // most that a coordinate gains from the centre of a cell to its corners
            for (int r = 0; r < 3; ++r) for (int d = 0; d < 3; ++d) room[r + 1] += 0.5 * G.h[d] * std::abs(T.g[3 * r + d]);
            for (int d = 0; d < 3; ++d) room[0] += 0.5 * G.h[d] * std::abs(T.g[d] + T.g[3 + d] + T.g[6 + d]);
            for (int kz = a[2]; kz <= z[2]; ++kz) for (int j = a[1]; j <= z[1]; ++j) for (int q = a[0]; q <= z[0]; ++q) {
                const double x[3] = {G.lo[0] + (q + 0.5) * G.h[0], G.lo[1] + (j + 0.5) * G.h[1], G.lo[2] + (kz + 0.5) * G.h[2]};
                double l[4];
                T.low(x, l);
                if (l[0] + room[0] >= -1e-6 && l[1] + room[1] >= -1e-6 && l[2] + room[2] >= -1e-6 && l[3] + room[3] >= -1e-6) put(G.id(q, j, kz));
            }
        });
    }
    lap(S.grid);

    Weights w;
    w.n_coarse = c.n_nodes, w.n_elems = c.n_elems, w.npe = c.npe;
    w.elem = Buf<int32_t>(size_t(f.n_nodes)), w.lam = Buf<double>(size_t(4 * f.n_nodes));
    // both corners of the edge of a midside node in one number, so that the threads may write it in any order
    std::unique_ptr<std::atomic<int64_t>[]> edge(new std::atomic<int64_t>[size_t(f.n_nodes)]);
    constexpr auto R = std::memory_order_relaxed;
    constexpr int32_t OUT = std::numeric_limits<int32_t>::max();
    auto locate = [&](int64_t i, const int32_t* first, int n_first) {  // 2: found in one of the first elements, 1: in the grid, 0: not
        const double* x = f.xyz + 3 * i;
        double l[4], best = NEARLY;
        int32_t in = OUT;
        for (int q = 0; q < n_first; ++q)
            if (first[q] != OUT && tet[first[q]].low(x, l) >= INSIDE) { w.elem[i] = first[q]; std::memcpy(&w.lam[4 * i], l, sizeof l); return 2; }
        const Searcher& s = search[body[fb.of[i]]];
        const int64_t id = s.tets.id(s.tets.at(x[0], 0), s.tets.at(x[1], 1), s.tets.at(x[2], 2));
        for (int32_t q = s.tets.ptr[id]; q < s.tets.ptr[id + 1]; ++q) {
            const int32_t e = s.elems[s.tets.item[q]];
            const double v = tet[e].low(x, l);
            if (v >= best) {
                best = v, in = e;
                std::memcpy(&w.lam[4 * i], l, sizeof l);
                if (v >= INSIDE) break;
            }
        }
        w.elem[i] = in;
        return in == OUT ? 0 : 1;
    };
    std::vector<int32_t> outside;
    int64_t n_corner = 0, n_mid = 0, n_first = 0;
    double t_corner = 0;
#pragma omp parallel num_threads(nt)
    {
        std::vector<int32_t> mine;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < f.n_nodes; ++i) edge[i].store(-1, R);
        if (f.npe == 10) {
#pragma omp for schedule(static)
            for (int64_t e = 0; e < f.n_elems; ++e) {
                const int32_t* t = f.tets + e * 10;
                for (int q = 0; q < 6; ++q) {
                    const int32_t a = t[EDGE[q][0]], b = t[EDGE[q][1]];
                    edge[t[4 + q]].store((int64_t(std::min(a, b)) << 32) | std::max(a, b), R);
                }
            }
        }
#pragma omp for schedule(dynamic, 1024) reduction(+ : n_corner)
        for (int64_t i = 0; i < f.n_nodes; ++i)
            if (edge[i].load(R) < 0 && fb.of[i] >= 0) {
                ++n_corner;
                if (!locate(i, nullptr, 0)) mine.push_back(int32_t(i));
            }
#pragma omp single
        t_corner = now();
#pragma omp for schedule(dynamic, 1024) reduction(+ : n_mid, n_first)
        for (int64_t i = 0; i < f.n_nodes; ++i) {
            const int64_t ab = edge[i].load(R);
            if (ab < 0 || fb.of[i] < 0) continue;
            ++n_mid;
            const int32_t first[2] = {w.elem[ab >> 32], w.elem[ab & 0xffffffff]};
            const int how = locate(i, first, first[0] == first[1] ? 1 : 2);
            n_first += how == 2;
            if (!how) mine.push_back(int32_t(i));
        }
#pragma omp critical(path_map_outside)
        outside.insert(outside.end(), mine.begin(), mine.end());
    }
    S.corners += t_corner - t0, t0 = t_corner;
    lap(S.mids);
    S.n_corners += n_corner, S.n_mids += n_mid, S.n_mid_first += n_first, S.n_outside += int64_t(outside.size());

    if (!outside.empty()) {
        for (Searcher& s : search) {
            const int64_t n = int64_t(s.elems.size());
            auto centre = [&](int64_t i, int d) {
                const int32_t* t = c.tets + int64_t(s.elems[i]) * c.npe;
                return (c.xyz[3 * int64_t(t[0]) + d] + c.xyz[3 * int64_t(t[1]) + d] + c.xyz[3 * int64_t(t[2]) + d] + c.xyz[3 * int64_t(t[3]) + d]) / 4;
            };
            s.mids.shape(s.box, s.extent, n);
            s.mids.fill(n, nt, [&](int64_t i, auto put) { put(s.mids.id(s.mids.at(centre(i, 0), 0), s.mids.at(centre(i, 1), 1), s.mids.at(centre(i, 2), 2))); });
            s.centre = Buf<double>(size_t(3 * n));
#pragma omp parallel for schedule(static) num_threads(nt)
            for (int64_t q = 0; q < n; ++q)
                for (int d = 0; d < 3; ++d) s.centre[d * n + q] = centre(s.mids.item[q], d);
        }
#pragma omp parallel for schedule(dynamic, 64) num_threads(nt)
        for (int64_t q = 0; q < int64_t(outside.size()); ++q) {
            const int64_t i = outside[q];
            const Searcher& s = search[body[fb.of[i]]];
            w.elem[i] = best_near(s, s.elems, tet.data(), f.xyz + 3 * i, 48, &w.lam[4 * i]);
        }
    }
#pragma omp parallel for schedule(static) num_threads(nt)
    for (int64_t i = 0; i < f.n_nodes; ++i) {
        if (fb.of[i] < 0) continue;
        double* l = &w.lam[4 * i];
        double s = 0;
        for (int j = 0; j < 4; ++j) l[j] = std::max(l[j], 0.0), s += l[j];
        for (int j = 0; j < 4; ++j) l[j] /= s;
    }
    for (size_t i = 0; i < lone_f.size(); ++i) {
        w.elem[lone_f[i]] = -1 - lone_c[i];
        for (int j = 0; j < 4; ++j) w.lam[4 * size_t(lone_f[i]) + j] = 0.0;
    }
    lap(S.outside);
    return w;
}

// ---------------------------------------------------------------- paths
namespace {
// The increments, node by node. source() is called by every thread and gives a function get(k, a, m): values of nodes a..a + m in
// increment k, null when they cannot be read.
template <class F> void pack(Path& p, int nt, F source) {
    const int64_t K = p.n_inc, n = p.n_nodes, B = 4096;
    p.stride = int((3 * K + 3) / 4 * 4);
    p.u = Buf<double>(size_t(p.stride * n));
    bool ok = true;
#pragma omp parallel num_threads(nt) reduction(&& : ok)
    {
        auto get = source();
#pragma omp for schedule(static)
        for (int64_t b = 0; b < (n + B - 1) / B; ++b) {
            const int64_t a = b * B, m = std::min(B, n - a);
            for (int64_t k = 0; k < K; ++k) {
                const double* q = get(k, a, m);
                if (!q) { ok = false; continue; }
                for (int64_t i = 0; i < m; ++i) for (int d = 0; d < 3; ++d) p.u[size_t((a + i) * p.stride + 3 * k + d)] = q[3 * i + d];
            }
            for (int64_t i = a; i < a + m; ++i) for (int64_t j = 3 * K; j < p.stride; ++j) p.u[size_t(i * p.stride + j)] = 0.0;
        }
    }
    if (!ok) fail("cannot read the displacements of the path");
}
}  // namespace

Path read_path(const std::string& file, int threads) {
    std::ifstream f(file, std::ios::binary);
    char head[HEAD_BYTES];
    if (!f) fail("cannot open " + file);
    if (!f.read(head, HEAD_BYTES) || std::memcmp(head, "FSPATH01", 8)) fail(file + " is not an FSPATH01 file");
    Path p;
    int32_t h[4];
    std::memcpy(h, head + 8, sizeof h);
    p.n_nodes = h[0], p.n_steps = h[1], p.has_contact = h[2], p.has_plastic = h[3];
    if (p.n_nodes < 1) fail(file + ": no nodes");
    f.seekg(0, std::ios::end);
    const int64_t rec = INFO_BYTES + 24 * int64_t(p.n_nodes), body = int64_t(f.tellg()) - HEAD_BYTES;
    if (body % rec) fail(file + ": the last record is cut off");
    const int64_t K = p.n_inc = body / rec;
    p.info.resize(size_t(INFO_BYTES * K));
    for (int64_t k = 0; k < K; ++k) {
        f.seekg(HEAD_BYTES + rec * k);
        if (!f.read(p.info.data() + INFO_BYTES * k, INFO_BYTES)) fail("cannot read " + file);
    }
    pack(p, team(threads), [&] {
        auto in = std::make_shared<std::ifstream>(file, std::ios::binary);
        return [in, rec, buf = std::vector<double>()](int64_t k, int64_t a, int64_t m) mutable -> const double* {
            buf.resize(size_t(3 * m));
            in->seekg(HEAD_BYTES + rec * k + INFO_BYTES + 24 * a);
            return in->read(reinterpret_cast<char*>(buf.data()), std::streamsize(24 * m)) ? buf.data() : nullptr;
        };
    });
    return p;
}

Path pack_path(const std::vector<char>& info, const std::vector<const double*>& u, int64_t n_nodes, int threads) {
    if (info.size() != INFO_BYTES * u.size()) fail("info of another number of increments");
    Path p;
    p.n_nodes = int32_t(n_nodes), p.n_inc = int64_t(u.size()), p.info = info;
    pack(p, team(threads), [&] { return [&](int64_t k, int64_t a, int64_t) { return u[size_t(k)] + 3 * a; }; });
    return p;
}

void apply(const Weights& w, const MeshView& c, const Path& p, const uint8_t* held, double* out, int threads) {
    check(w, c, p);
    const int64_t n = w.n_fine(), B = 4096;
#pragma omp parallel for schedule(static) num_threads(team(threads))
    for (int64_t b = 0; b < (n + B - 1) / B; ++b) {
        std::vector<double*> to(size_t(p.n_inc));
        for (int64_t k = 0; k < p.n_inc; ++k) to[k] = out + 3 * (k * n + b * B);
        values(w, c, p, held, b * B, std::min(n, (b + 1) * B), to.data());
    }
}

}  // namespace pathmap
