// Fill-reducing ordering for spchol.cpp: multilevel nested dissection of a weighted graph, minimum degree in the leaves.
//
// Written from the literature:
//   A. George, Nested dissection of a regular finite element mesh, SIAM J. Numer. Anal. 10 (1973)
//   G. Karypis, V. Kumar, A fast and high quality multilevel scheme for partitioning irregular graphs, SIAM J. Sci.
//     Comput. 20 (1998): heavy edge matching, growing a part, refinement on the way up
//   B. Hendrickson, E. Rothberg, Improving the run time and quality of nested dissection ordering, SIAM J. Sci. Comput. 20
//     (1998), and C. Ashcraft, J. W. H. Liu, Applications of the Dulmage-Mendelsohn decomposition and network flow to graph
//     bisection improvement, SIAM J. Matrix Anal. Appl. 19 (1998): vertex separators refined at every level
//   C. M. Fiduccia, R. M. Mattheyses, A linear-time heuristic for improving network partitions, DAC 1982
//   F. Pellegrini, J. Roman, P. Amestoy, Hybridizing nested dissection and halo approximate minimum degree, 2000: the
//     separators around a leaf count in its degrees
// The graph is coarsened once. A part of a bisection takes over its share of every coarse graph: a coarse vertex lives on in
// the part that holds some of its fine vertices. An edge between two coarse vertices may outlive the fine edges it stood
// for, which can only make a separator larger than needed on that level, never wrong. Where the separators are heavy, as in
// a compact solid, they decide the work of the factorization: those parts are searched harder.
// The result depends on the graph only, not on the number of threads.
//
// A vertex whose neighbours, itself included, are all neighbours of another vertex, its host, needs no place in that search:
// a cut that separates the hosts separates it too. (v and u on different sides with hosts a and b: u is a neighbour of v,
// so of a, then a one of u and so of b.) In a mesh of quadratic elements the midside nodes are such vertices, with the
// ends of their edge as hosts: six of seven vertices, eleven of twelve edges. The idea of ordering a smaller graph of the
// same structure: C. Ashcraft, Compressed graphs and the minimum degree algorithm, SIAM J. Sci. Comput. 16 (1995); there
// for equal neighbours only.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include "fastsolve.hpp"
#include "spchol_team.hpp"

namespace fs {
#ifdef FS_CHOL_TUNE // tests/chol_tune.cpp: laps of SpChol::analyze()
void chol_lap(const char *what);
#else
static inline void chol_lap(const char *) {}
#endif
namespace nd {

struct Graph {
    int n = 0;
    int64_t tw = 0;                 // weight of all vertices
    std::vector<int> ptr, vw;
    NoInitVec<int> adj, ew;         // no self loops; ew empty: every edge weighs 1
};

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed * 2654435761u + 0x9e3779b9u) { if (!s) s = 1; }
    uint32_t operator()() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    int below(int n) { return (int)(((uint64_t)(*this)() * (uint64_t)n) >> 32); }
};

struct Search {  // how hard a bisection looks for its separator
    int tries;   // starts on the coarsest graph
    int passes;  // refinement passes per level
    int stall;   // moves without a gain that end a pass
};

struct Param {
    int whole = 1500;     // a graph of at most that weight is ordered by minimum degree alone
    int leaf = 160;       // the same for a part of at most that many vertices
    int coarsest = 100;   // vertices of the graph a search starts on, about
    Search light{2, 4, 50}, hard{5, 6, 100};
    double heavy = 3e4;   // a separator of weight s in a graph of n vertices is heavy: s^3 > heavy n
    int runs_top = 2;     // independent bisections of the whole graph
    double balance = 0.4; // weight of the squared imbalance in a separator's cost
    double most = 0.5;    // largest imbalance |p0 - p1| / (p0 + p1)
    bool is_heavy(double s, double n) const { return s * s * s > heavy * n; }
    double hosted = 0.6;  // the search runs on the hosts alone when at least that part of the vertices has one
};

// Heavy edge matching: cmap: vertex -> vertex of the coarse graph c. false: the graph hardly shrinks.
inline bool coarsen(const Graph &g, Graph &c, std::vector<int> &cmap, Rng &rng, int most, CholTeam team, int nt)
{
    const int n = g.n;
    const int *ew = g.ew.empty() ? nullptr : g.ew.data();
    std::vector<int> match((size_t)n, -1), order((size_t)n);
    for (int i = 0; i < n; i++) order[(size_t)i] = i;
    for (int i = n - 1; i > 0; i--) std::swap(order[(size_t)i], order[(size_t)rng.below(i + 1)]);
    for (const int v : order) {
        if (match[(size_t)v] >= 0) continue;
        int best = -1, bw = 0, bv = 0;
        for (int k = g.ptr[(size_t)v]; k < g.ptr[(size_t)v + 1]; k++) {
            const int u = g.adj[(size_t)k], w = ew ? ew[k] : 1;
            if (match[(size_t)u] >= 0 || w < bw || g.vw[(size_t)u] + g.vw[(size_t)v] > most) continue;
            if (w > bw || g.vw[(size_t)u] < bv) { best = u; bw = w; bv = g.vw[(size_t)u]; }
        }
        match[(size_t)v] = best < 0 ? v : best;
        if (best >= 0) match[(size_t)best] = v;
    }
    // two vertices left alone that share a neighbour go together
    std::vector<int> wait; // vertex -> a neighbour left alone
    for (const int u : order) {
        if (match[(size_t)u] != u) continue;
        if (wait.empty()) wait.assign((size_t)n, -1);
        for (int k = g.ptr[(size_t)u]; k < g.ptr[(size_t)u + 1]; k++) {
            int &q = wait[(size_t)g.adj[(size_t)k]];
            if (q >= 0 && q != u && match[(size_t)q] == q && g.vw[(size_t)u] + g.vw[(size_t)q] <= most) {
                match[(size_t)u] = q; match[(size_t)q] = u;
                break;
            }
            q = u;
        }
    }
    cmap.resize((size_t)n);
    std::vector<int> rep; // coarse vertex -> its first fine one
    rep.reserve((size_t)n);
    for (int v = 0; v < n; v++)
        if (match[(size_t)v] >= v) { cmap[(size_t)v] = cmap[(size_t)match[(size_t)v]] = (int)rep.size(); rep.push_back(v); }
    const int cn = (int)rep.size();
    if (cn > 0.95 * n) return false;
    c.n = cn;
    c.tw = g.tw;
    c.ptr.assign((size_t)cn + 1, 0);
    c.vw.assign((size_t)cn, 0);
    if (cn < 1000) team = CholTeam::one;
    struct Part { std::vector<int> adj, ew; };
    std::vector<Part> part((size_t)chol_threads(team, nt));
    chol_team(team, nt, [&](int me, int threads) {
        const int lo = (int)((int64_t)cn * me / threads), hi = (int)((int64_t)cn * (me + 1) / threads);
        Part &o = part[(size_t)me];
        o.adj.reserve(g.adj.size() * 3 / 4 / (size_t)threads + 16);
        o.ew.reserve(g.adj.size() * 3 / 4 / (size_t)threads + 16);
        std::vector<int> at((size_t)cn, -1); // coarse neighbour -> its place in o.adj
        for (int q = lo; q < hi; q++) {
            const int b = (int)o.adj.size(), v = rep[(size_t)q];
            for (int e = 0; e < 2; e++) {
                const int s = e ? match[(size_t)v] : v;
                if (e && s == v) break;
                c.vw[(size_t)q] += g.vw[(size_t)s];
                for (int k = g.ptr[(size_t)s]; k < g.ptr[(size_t)s + 1]; k++) {
                    const int u = cmap[(size_t)g.adj[(size_t)k]], w = ew ? ew[k] : 1;
                    if (u == q) continue;
                    int &p = at[(size_t)u];
                    if (p >= b) o.ew[(size_t)p] += w;
                    else { p = (int)o.adj.size(); o.adj.push_back(u); o.ew.push_back(w); }
                }
            }
            c.ptr[(size_t)q + 1] = (int)o.adj.size() - b;
        }
    });
    for (int q = 0; q < cn; q++) c.ptr[(size_t)q + 1] += c.ptr[(size_t)q];
    c.adj.resize((size_t)c.ptr[(size_t)cn]);
    c.ew.resize((size_t)c.ptr[(size_t)cn]);
    chol_team(team, nt, [&](int me, int threads) {
        const Part &o = part[(size_t)me];
        const int to = c.ptr[(size_t)((int64_t)cn * me / threads)];
        std::copy(o.adj.begin(), o.adj.end(), c.adj.begin() + to);
        std::copy(o.ew.begin(), o.ew.end(), c.ew.begin() + to);
    });
    return true;
}

struct Refiner { // where: 0, 1 = the parts, 2 = the separator
    const Param &par;
    Search how;
    struct Item { int gain, tie, v; bool operator<(const Item &o) const { return gain != o.gain ? gain < o.gain : tie < o.tie; } };
    std::vector<int> ed;        // [2 v + s]: weight of the neighbours of separator vertex v in part s
    std::vector<char> locked;
    std::vector<int> sep, log;  // log: per move the vertex, the part it went to, the number of pulled ones, those
    std::vector<Item> heap[2];
    int64_t pw[3];

    Refiner(const Param &p, const Search &h) : par(p), how(h) {}
    double cost(int64_t a, int64_t b, int64_t s) const
    {
        const double x = (double)std::abs(a - b) / (double)std::max<int64_t>(1, a + b);
        return (double)s * (1 + par.balance * x * x) * (x > par.most ? 1 + 4 * (x - par.most) : 1);
    }
    double cost() const { return cost(pw[0], pw[1], pw[2]); }
    void weigh(const Graph &g, const std::vector<signed char> &wh)
    {
        pw[0] = pw[1] = pw[2] = 0;
        for (int v = 0; v < g.n; v++) pw[(int)wh[(size_t)v]] += g.vw[(size_t)v];
    }
    void put(const Graph &g, int v, int to, Rng &rng)
    {
        heap[to].push_back({g.vw[(size_t)v] - ed[2 * (size_t)v + 1 - (size_t)to], (int)(rng() >> 8), v});
        std::push_heap(heap[to].begin(), heap[to].end());
    }
    void edges(const Graph &g, const std::vector<signed char> &wh, int v)
    {
        int e[3] = {0, 0, 0};
        for (int k = g.ptr[(size_t)v]; k < g.ptr[(size_t)v + 1]; k++) e[(int)wh[(size_t)g.adj[(size_t)k]]] += g.vw[(size_t)g.adj[(size_t)k]];
        ed[2 * (size_t)v] = e[0]; ed[2 * (size_t)v + 1] = e[1];
    }
    void refine(const Graph &g, std::vector<signed char> &wh, Rng &rng, int passes)
    {
        const int n = g.n;
        if (ed.size() < 2 * (size_t)n) ed.resize(2 * (size_t)n);
        locked.assign((size_t)n, 0);
        weigh(g, wh);
        sep.clear();
        for (int v = 0; v < n; v++) if (wh[(size_t)v] == 2) sep.push_back(v);
        for (int pass = 0; pass < passes; pass++) {
            heap[0].clear(); heap[1].clear(); log.clear();
            for (int v : sep) { edges(g, wh, v); put(g, v, 0, rng); put(g, v, 1, rng); }
            const double start = cost();
            double best = start;
            size_t best_log = 0, moved = 0;
            int since = 0;
            const int limit = std::max(how.stall / 4, std::min(how.stall, (int)sep.size()));
            while (since < limit) {
                for (int s = 0; s < 2; s++) // entries of vertices that left the separator or changed
                    while (!heap[s].empty()) {
                        const Item &t = heap[s].front();
                        if (wh[(size_t)t.v] == 2 && !locked[(size_t)t.v] && t.gain == g.vw[(size_t)t.v] - ed[2 * (size_t)t.v + 1 - (size_t)s]) break;
                        std::pop_heap(heap[s].begin(), heap[s].end());
                        heap[s].pop_back();
                    }
                if (heap[0].empty() && heap[1].empty()) break;
                const int64_t room = (int64_t)(0.5 * (1 + par.most) * (double)(pw[0] + pw[1] + pw[2]));
                int to;
                if (heap[0].empty()) to = 1;
                else if (heap[1].empty()) to = 0;
                else {
                    const int g0 = heap[0].front().gain, g1 = heap[1].front().gain;
                    to = pw[0] > room ? 1 : pw[1] > room ? 0 : g0 != g1 ? (g0 > g1 ? 0 : 1) : pw[0] <= pw[1] ? 0 : 1;
                }
                const int v = heap[to].front().v, other = 1 - to, wv = g.vw[(size_t)v];
                std::pop_heap(heap[to].begin(), heap[to].end());
                heap[to].pop_back();
                if (pw[to] + wv > room && pw[to] > pw[other]) { since++; continue; }
                locked[(size_t)v] = 1;
                wh[(size_t)v] = (signed char)to;
                pw[to] += wv; pw[2] -= wv;
                log.push_back(v); log.push_back(to);
                const size_t cnt = log.size();
                log.push_back(0);
                for (int k = g.ptr[(size_t)v]; k < g.ptr[(size_t)v + 1]; k++) {
                    const int u = g.adj[(size_t)k];
                    if (wh[(size_t)u] == 2) {
                        ed[2 * (size_t)u + (size_t)to] += wv;
                        if (!locked[(size_t)u]) put(g, u, other, rng);
                    } else if (wh[(size_t)u] == other) {
                        const int wu = g.vw[(size_t)u];
                        wh[(size_t)u] = 2;
                        pw[other] -= wu; pw[2] += wu;
                        log.push_back(u); log[cnt]++;
                        edges(g, wh, u);
                        for (int q = g.ptr[(size_t)u]; q < g.ptr[(size_t)u + 1]; q++) {
                            const int x = g.adj[(size_t)q];
                            if (wh[(size_t)x] != 2 || x == u) continue;
                            ed[2 * (size_t)x + (size_t)other] -= wu;
                            if (!locked[(size_t)x]) put(g, x, to, rng);
                        }
                        if (!locked[(size_t)u]) { put(g, u, 0, rng); put(g, u, 1, rng); }
                    }
                }
                moved++;
                const double now = cost();
                if (now < best) { best = now; best_log = log.size(); since = 0; }
                else since++;
            }
            // take back the moves behind the best one
            for (size_t i = 0; i < log.size();) {
                const int c = log[i + 2];
                locked[(size_t)log[i]] = 0;
                i += 3 + (size_t)c;
            }
            if (best_log < log.size()) {
                std::vector<size_t> &from = starts;
                from.clear();
                for (size_t i = best_log; i < log.size(); i += 3 + (size_t)log[i + 2]) from.push_back(i);
                for (size_t q = from.size(); q-- > 0;) {
                    const size_t i = from[q];
                    const int v = log[i], to = log[i + 1], c = log[i + 2];
                    for (int e = 0; e < c; e++) {
                        const int u = log[i + 3 + (size_t)e];
                        wh[(size_t)u] = (signed char)(1 - to);
                        pw[1 - to] += g.vw[(size_t)u]; pw[2] -= g.vw[(size_t)u];
                    }
                    wh[(size_t)v] = 2;
                    pw[to] -= g.vw[(size_t)v]; pw[2] += g.vw[(size_t)v];
                }
            }
            // the separator after the pass: the old one and all that was pulled, less what left
            for (size_t i = 0; i < best_log; i += 3 + (size_t)log[i + 2])
                for (int e = 0; e < log[i + 2]; e++) sep.push_back(log[i + 3 + (size_t)e]);
            size_t m = 0;
            for (int v : sep)
                if (wh[(size_t)v] == 2 && !locked[(size_t)v]) { locked[(size_t)v] = 1; sep[m++] = v; }
            sep.resize(m);
            for (int v : sep) locked[(size_t)v] = 0;
            if (!(best < start)) break;
        }
    }
    std::vector<size_t> starts;
};

struct Levels { // a graph and its coarse versions
    double unit = 1, share = 1;         // weight of one row in a separator; vertices of the whole matrix per vertex of g[0]
    std::vector<Graph> g;               // g[0]: the graph itself
    std::vector<std::vector<int>> map;  // [l]: vertex of g[l] -> vertex of g[l + 1]
};

// The coarse versions of h.g[0], down to about `least` vertices.
inline void coarsen(Levels &h, uint32_t seed, int least, CholTeam team, int nt)
{
    Rng rng(seed);
    const int most = (int)std::min<int64_t>(1 << 28, std::max<int64_t>(1, h.g[0].tw * 3 / (2 * least)));
    while (h.g.back().n > least && h.g.size() < 40) {
        Graph c;
        std::vector<int> map;
        if (!coarsen(h.g.back(), c, map, rng, most, team, nt)) break;
        h.g.push_back(std::move(c));
        h.map.push_back(std::move(map));
    }
}

// Vertex separator of h.g[0]: where = 0, 1, 2 (the separator). The cost of the result is returned.
inline double bisect(const Levels &h, std::vector<signed char> &where, uint32_t seed, const Param &par)
{
    Rng rng(seed);
    Search how = par.light;
    Refiner ref(par, how);
    const Graph *g = &h.g.back();
    // grow a part from a random vertex until it holds half of the weight
    std::vector<signed char> wh, best;
    double bc = 1e300;
    std::vector<int> queue;
    for (int t = 0; t < how.tries; t++) {
        wh.assign((size_t)g->n, 1);
        queue.clear();
        int64_t w = 0;
        size_t at = 0;
        while (2 * w < g->tw) {
            if (at == queue.size()) { // the start, or another component
                int v = rng.below(g->n);
                while (wh[(size_t)v] != 1) v = v + 1 < g->n ? v + 1 : 0;
                wh[(size_t)v] = 3;
                queue.push_back(v);
            }
            const int v = queue[at++];
            if (at > 1 && w + g->vw[(size_t)v] > g->tw * 7 / 10) { wh[(size_t)v] = 1; break; }
            wh[(size_t)v] = 0;
            w += g->vw[(size_t)v];
            for (int k = g->ptr[(size_t)v]; k < g->ptr[(size_t)v + 1]; k++)
                if (wh[(size_t)g->adj[(size_t)k]] == 1) { wh[(size_t)g->adj[(size_t)k]] = 3; queue.push_back(g->adj[(size_t)k]); }
        }
        for (auto &x : wh) if (x == 3) x = 1;
        int64_t bw[2] = {0, 0}; // weight of the vertices of a part next to the other one
        auto border = [&](int v) {
            for (int k = g->ptr[(size_t)v]; k < g->ptr[(size_t)v + 1]; k++)
                if (wh[(size_t)g->adj[(size_t)k]] != 2 && wh[(size_t)g->adj[(size_t)k]] != wh[(size_t)v]) return true;
            return false;
        };
        for (int v = 0; v < g->n; v++) if (border(v)) bw[(int)wh[(size_t)v]] += g->vw[(size_t)v];
        const signed char side = bw[0] <= bw[1] ? 0 : 1;
        for (int v = 0; v < g->n; v++) if (wh[(size_t)v] == side && border(v)) wh[(size_t)v] = 2;
        ref.refine(*g, wh, rng, how.passes + 4);
        const double c = ref.cost();
        if (c < bc) { bc = c; best = wh; }
        if (t + 1 == par.light.tries && par.is_heavy(bc / h.unit, h.share * h.g[0].n)) ref.how = how = par.hard;
    }
    wh.swap(best);
    for (size_t l = h.g.size() - 1; l-- > 0;) {
        const Graph &f = h.g[l];
        best.resize((size_t)f.n);
        for (int v = 0; v < f.n; v++) best[(size_t)v] = wh[(size_t)h.map[l][(size_t)v]];
        wh.swap(best);
        ref.refine(f, wh, rng, how.passes);
        bc = ref.cost();
    }
    where.swap(wh);
    return bc;
}

// Minimum (external) degree with whole bit rows. id: the vertices of the leaf in g0; their neighbours outside of it, the
// halo, count in the degrees. at: work space, -1 for every vertex of g0, and left like that. out: the order.
struct LeafOrder {
    std::vector<int> halo, deg;
    std::vector<uint64_t> bits, clique, cls;
    void run(const Graph &g0, const std::vector<int> &id, std::vector<int> &at, int *out)
    {
        const int n = (int)id.size();
        for (int i = 0; i < n; i++) at[(size_t)id[(size_t)i]] = i;
        halo.clear();
        for (int v : id)
            for (int k = g0.ptr[(size_t)v]; k < g0.ptr[(size_t)v + 1]; k++) {
                const int u = g0.adj[(size_t)k];
                if (at[(size_t)u] < 0) { at[(size_t)u] = n + (int)halo.size(); halo.push_back(u); }
            }
        const int all = n + (int)halo.size();
        const size_t W = (size_t)(all + 63) / 64;
        bits.assign(W * (size_t)n, 0);
        for (int i = 0; i < n; i++) {
            uint64_t *b = &bits[W * (size_t)i];
            const int v = id[(size_t)i];
            for (int k = g0.ptr[(size_t)v]; k < g0.ptr[(size_t)v + 1]; k++) {
                const int j = at[(size_t)g0.adj[(size_t)k]];
                if (j != i) b[(size_t)j / 64] |= (uint64_t)1 << (j % 64);
            }
        }
        // the vertices by weight: a degree is a sum over the classes
        int wc[4], nc = 0;
        cls.assign(4 * W, 0);
        for (int i = 0; i < all; i++) {
            const int w = g0.vw[(size_t)(i < n ? id[(size_t)i] : halo[(size_t)(i - n)])];
            int c = 0;
            while (c < nc && wc[c] != w) c++;
            if (c == nc) { if (nc < 4) wc[nc++] = w; else { c = 0; for (int q = 1; q < 4; q++) if (std::abs(wc[q] - w) < std::abs(wc[c] - w)) c = q; } }
            cls[(size_t)c * W + (size_t)i / 64] |= (uint64_t)1 << (i % 64);
        }
        for (int v : id) at[(size_t)v] = -1;
        for (int v : halo) at[(size_t)v] = -1;
        auto degree = [&](const uint64_t *b) {
            int d = 0;
            if (nc == 1) { for (size_t q = 0; q < W; q++) d += __builtin_popcountll(b[q]); return d; }
            for (int c = 0; c < nc; c++) {
                int k = 0;
                const uint64_t *m = &cls[(size_t)c * W];
                for (size_t q = 0; q < W; q++) k += __builtin_popcountll(b[q] & m[q]);
                d += k * wc[c];
            }
            return d;
        };
        deg.resize((size_t)n);
        for (int i = 0; i < n; i++) deg[(size_t)i] = degree(&bits[W * (size_t)i]);
        clique.resize(W);
        const size_t WL = (size_t)(n + 63) / 64;
        gone.assign(WL, 0);
        auto bit = [](int i) { return (uint64_t)1 << (i % 64); };
        for (int k = 0; k < n;) {
            int p = -1, dp = INT32_MAX;
            for (int i = 0; i < n; i++) if (deg[(size_t)i] < dp) { dp = deg[(size_t)i]; p = i; }
            auto take = [&](int i) {
                out[k++] = id[(size_t)i];
                deg[(size_t)i] = INT32_MAX;
                gone[(size_t)i / 64] |= bit(i);
            };
            take(p);
            std::copy(&bits[W * (size_t)p], &bits[W * (size_t)p] + W, clique.begin());
            for (size_t q = 0; q < WL; q++) clique[q] &= ~gone[q]; // nothing, unless the pattern is not symmetric
            clique[(size_t)p / 64] |= bit(p);
            auto each = [&](auto &&f) { // the leaf's vertices in the clique
                for (size_t q = 0; q < WL; q++)
                    for (uint64_t m = clique[q]; m; m &= m - 1) {
                        const int i = (int)(q * 64) + __builtin_ctzll(m);
                        if (i < n && i != p) f(i);
                    }
            };
            // neighbours that see nothing outside of the clique follow at once
            each([&](int i) {
                const uint64_t *b = &bits[W * (size_t)i];
                for (size_t q = 0; q < W; q++) if (b[q] & ~clique[q]) return;
                take(i);
            });
            for (size_t q = 0; q < WL; q++) clique[q] &= ~gone[q];
            each([&](int i) {
                uint64_t *b = &bits[W * (size_t)i];
                for (size_t q = 0; q < W; q++) b[q] |= clique[q];
                for (size_t q = 0; q < WL; q++) b[q] &= ~gone[q];
                b[(size_t)i / 64] &= ~bit(i);
                deg[(size_t)i] = degree(b);
            });
        }
    }
    std::vector<uint64_t> gone;
};

// The vertices v of h.g[0] with where[v] = s, and what is left of the coarse graphs: c. id: those vertices. A part of at
// most `leaf` vertices gets no graph.
inline void take_part(const Levels &h, const std::vector<signed char> &where, int s, int count, const Param &par, Levels &c,
                      std::vector<int> &id, std::vector<int> (&name)[2])
{
    id.clear();
    id.reserve((size_t)count);
    c.unit = h.unit;
    c.share = h.share;
    const int n0 = h.g[0].n;
    for (int v = 0; v < n0; v++) if (where[(size_t)v] == s) id.push_back(v);
    if (count <= par.leaf) return;
    std::vector<int> keep = id, next;
    std::vector<int> *nm = &name[0], *up = &name[1]; // vertex of h.g[l], h.g[l + 1] -> its number in the part, -1: not there
    nm->assign((size_t)n0, -1);
    for (int i = 0; i < count; i++) (*nm)[(size_t)id[(size_t)i]] = i;
    c.g.reserve(h.g.size());
    c.map.reserve(h.map.size());
    std::vector<int> weight((size_t)count);
    for (int i = 0; i < count; i++) weight[(size_t)i] = h.g[0].vw[(size_t)id[(size_t)i]];
    for (size_t l = 0;; l++) {
        const Graph &f = h.g[l];
        c.g.emplace_back();
        Graph &q = c.g.back();
        q.n = (int)keep.size();
        q.ptr.resize((size_t)q.n + 1);
        int64_t most = 0;
        for (int v : keep) most += f.ptr[(size_t)v + 1] - f.ptr[(size_t)v];
        q.adj.resize((size_t)most + 1);
        int *o = q.adj.data();
        for (int i = 0; i < q.n; i++) {
            const int v = keep[(size_t)i];
            q.ptr[(size_t)i] = (int)(o - q.adj.data());
            for (int k = f.ptr[(size_t)v]; k < f.ptr[(size_t)v + 1]; k++) {
                const int u = (*nm)[(size_t)f.adj[(size_t)k]];
                *o = u;
                o += u >= 0;
            }
        }
        q.ptr[(size_t)q.n] = (int)(o - q.adj.data());
        q.adj.resize((size_t)q.ptr[(size_t)q.n]);
        q.vw.swap(weight);
        for (int w : q.vw) q.tw += w;
        if (l + 1 == h.g.size()) break;
        // the next level: its vertices with something left in them, and what they weigh now
        const std::vector<int> &cm = h.map[l];
        up->assign((size_t)h.g[l + 1].n, -1);
        next.clear();
        for (int v : keep) {
            int &x = (*up)[(size_t)cm[(size_t)v]];
            if (x < 0) { x = 0; next.push_back(cm[(size_t)v]); }
        }
        if ((int)next.size() < par.coarsest / 2) break;
        for (size_t i = 0; i < next.size(); i++) (*up)[(size_t)next[i]] = (int)i;
        std::vector<int> m((size_t)q.n);
        weight.assign(next.size(), 0);
        for (int i = 0; i < q.n; i++) {
            m[(size_t)i] = (*up)[(size_t)cm[(size_t)keep[(size_t)i]]];
            weight[(size_t)m[(size_t)i]] += q.vw[(size_t)i];
        }
        c.map.push_back(std::move(m));
        keep.swap(next);
        std::swap(nm, up);
    }
}

struct Job {
    Levels h;             // empty for a leaf
    std::vector<int> id;  // vertex -> vertex of the whole graph
    int lo = 0, level = 0;
    uint32_t seed = 1;
    int runs = 1;
    std::atomic<int> left{0};
    std::vector<std::vector<signed char>> where;
    std::vector<double> cost;
};

constexpr int HOSTS = 4;

// host[HOSTS v ..]: the hosts of v that have none themselves, -1 behind the last one. v is a host itself: all -1. false: too few
// vertices have one. Of two vertices with equal neighbours the first one is the host.
inline bool find_hosts(const Graph &g, std::vector<int> &host, double least, CholTeam team, int nt)
{
    const int n = g.n;
    const int *ptr = g.ptr.data(), *adj = g.adj.data();
    // v and its neighbours as bits: x holds them all only if it has all bits of v
    struct Sign { uint64_t a; uint32_t b; int deg; };
    NoInitVec<Sign> sign;
    sign.resize((size_t)n);
    chol_team(team, nt, [&](int me, int threads) {
        for (int v = chol_share(ptr, n, me, threads), e = chol_share(ptr, n, me + 1, threads); v < e; v++) {
            uint64_t a = 0;
            uint32_t b = 0;
            auto add = [&](int u) { const uint32_t h = (uint32_t)u * 0x9e3779b1u; a |= (uint64_t)1 << (h >> 26); b |= 1u << (h >> 21 & 31); };
            add(v);
            for (int k = ptr[v]; k < ptr[v + 1]; k++) add(adj[k]);
            sign[(size_t)v] = {a, b, ptr[v + 1] - ptr[v]};
        }
    });
    auto may = [&](int v, int x, const Sign &t) { // x, with the bits t, may be a host of v
        const Sign &s = sign[(size_t)v];
        return (s.deg < t.deg || (s.deg == t.deg && x < v)) && !(s.a & ~t.a) && !(s.b & ~t.b);
    };
    {
        int seen = 0, with = 0;
        for (int v = 0; v < n; v += 1 + n / 500, seen++)
            for (int k = ptr[v]; k < ptr[v + 1]; k++) {
                const int x = adj[k], *b = adj + ptr[x], *e = adj + ptr[x + 1];
                if (!may(v, x, sign[(size_t)x])) continue;
                int q = ptr[v];
                while (q < ptr[v + 1] && (adj[q] == x || std::find(b, e, adj[q]) != e)) q++;
                if (q == ptr[v + 1]) { with++; break; }
            }
        if (with < least * seen) return false;
    }
    const int chunks = 16 * chol_threads(team, nt); // corner nodes have most of the work and may come first
    std::vector<std::vector<int>> found((size_t)chunks); // host, vertex
    std::atomic<int> next{0};
    chol_team(team, nt, [&](int, int) {
        std::vector<int> mark((size_t)n, -1);
        for (int c; (c = next.fetch_add(1)) < chunks;) {
            std::vector<int> o;
            for (int x = chol_share(ptr, n, c, chunks), e = chol_share(ptr, n, c + 1, chunks); x < e; x++) {
                const Sign t = sign[(size_t)x];
                bool marked = false;
                for (int k = ptr[x]; k < ptr[x + 1]; k++) {
                    const int v = adj[k];
                    if (!may(v, x, t)) continue;
                    if (!marked) {
                        marked = true;
                        mark[(size_t)x] = x;
                        for (int q = ptr[x]; q < ptr[x + 1]; q++) mark[(size_t)adj[q]] = x;
                    }
                    int q = ptr[v];
                    while (q < ptr[v + 1] && mark[(size_t)adj[q]] == x) q++;
                    if (q == ptr[v + 1]) { o.push_back(x); o.push_back(v); }
                }
            }
            found[(size_t)c].swap(o);
        }
    });
    std::vector<char> has((size_t)n, 0);
    for (const auto &o : found) for (size_t i = 0; i < o.size(); i += 2) has[(size_t)o[i + 1]] = 1;
    int with = 0;
    for (const char q : has) with += q;
    if (with < least * n) return false;
    host.assign((size_t)n * HOSTS, -1);
    for (const auto &o : found)
        for (size_t i = 0; i < o.size(); i += 2) {
            if (has[(size_t)o[i]]) continue;
            int *a = &host[(size_t)o[i + 1] * HOSTS], k = 0;
            while (k < HOSTS && a[k] >= 0) k++;
            if (k < HOSTS) a[k] = o[i];
        }
    return true;
}

// The graph of the hosts in g, h.g[0], and their numbers there. A host weighs its share of the vertices it stands for.
inline void host_graph(const Graph &g, const std::vector<int> &host, Levels &h, std::vector<int> &id, CholTeam team, int nt)
{
    Graph &q = h.g[0];
    std::vector<int> name((size_t)g.n, -1);
    for (int v = 0; v < g.n; v++) if (host[(size_t)v * HOSTS] < 0) { name[(size_t)v] = (int)id.size(); id.push_back(v); }
    q.n = (int)id.size();
    q.ptr.assign((size_t)q.n + 1, 0);
    q.vw.assign((size_t)q.n, 0);
    constexpr int UNIT = 12; // divides by 1 .. HOSTS
    for (int v = 0; v < g.n; v++) {
        const int *a = &host[(size_t)v * HOSTS];
        int k = 0;
        while (k < HOSTS && a[k] >= 0) k++;
        if (!k) q.vw[(size_t)name[(size_t)v]] += UNIT * g.vw[(size_t)v];
        for (int i = 0; i < k; i++) q.vw[(size_t)name[(size_t)a[i]]] += UNIT / k * g.vw[(size_t)v];
    }
    for (int w : q.vw) q.tw += w;
    h.share = (double)g.n / q.n;
    h.unit = 1.8 * UNIT; // a host in a flat separator brings only its vertices in that surface
    for (int pass = 0; pass < 2; pass++) {
        chol_team(team, nt, [&](int me, int threads) {
            for (int i = (int)((int64_t)q.n * me / threads), e = (int)((int64_t)q.n * (me + 1) / threads); i < e; i++) {
                const int v = id[(size_t)i];
                int m = 0, *to = pass ? q.adj.data() + q.ptr[(size_t)i] : nullptr;
                for (int k = g.ptr[(size_t)v]; k < g.ptr[(size_t)v + 1]; k++) {
                    const int u = name[(size_t)g.adj[(size_t)k]];
                    if (u < 0) continue;
                    if (pass) to[m] = u;
                    m++;
                }
                if (!pass) q.ptr[(size_t)i + 1] = m;
            }
        });
        if (pass) break;
        for (int i = 0; i < q.n; i++) q.ptr[(size_t)i + 1] += q.ptr[(size_t)i];
        q.adj.resize((size_t)q.ptr[(size_t)q.n]);
    }
}

} // namespace nd

struct CholPart { int lo, hi; };

// ord[place] = vertex. ptr, adj: the graph, self loops allowed; vw: weights of the vertices (matrix rows). parts: disjoint
// ranges of places, a few per thread: no vertex in one has a neighbour before its range.
inline void nested_dissection(int n, const int *ptr, const int *adj, const int *vw, std::vector<int> &ord, CholTeam team, int nt,
                              const nd::Param &given = nd::Param(), std::vector<CholPart> *parts = nullptr)
{
    using namespace nd;
    ord.resize((size_t)n);
    if (n <= 0) return;
    const auto root = std::make_unique<Job>();
    root->h.g.reserve(40); // references to its graphs stay valid
    root->h.g.emplace_back();
    Graph own;             // the whole graph, when the search runs on that of the hosts
    // a vertex next to a good part of all others only blurs the separators: it goes last
    const double avg = (double)ptr[n] / n, dense = std::max({64.0, 10 * std::sqrt((double)n), 16 * avg});
    std::vector<int> at((size_t)n, -1), global; // vertex of the graph -> of the matrix
    Graph &fine = root->h.g[0];
    int end = n;
    for (int v = 0; v < n; v++) {
        if (ptr[v + 1] - ptr[v] > dense) ord[(size_t)--end] = v;
        else { at[(size_t)v] = (int)global.size(); global.push_back(v); }
    }
    fine.n = end;
    fine.ptr.assign((size_t)fine.n + 1, 0);
    fine.vw.resize((size_t)fine.n);
    const CholTeam few = fine.n < 2000 ? CholTeam::one : team;
    for (int pass = 0; pass < 2; pass++) { // count, fill
        chol_team(few, nt, [&](int me, int threads) {
            if (end == n) { // every vertex under its own number
                for (int v = chol_share(ptr, n, me, threads), e = chol_share(ptr, n, me + 1, threads); v < e; v++) {
                    const int *a = adj + ptr[v], *b = adj + ptr[v + 1];
                    if (!pass) {
                        int self = 0;
                        for (const int *p = a; p < b; p++) self += *p == v;
                        fine.ptr[(size_t)v + 1] = (int)(b - a) - self;
                        fine.vw[(size_t)v] = vw[v];
                        continue;
                    }
                    int *to = fine.adj.data() + fine.ptr[(size_t)v];
                    for (const int *p; a < b; a = p + 1) {
                        p = std::find(a, b, v);
                        to = std::copy(a, p, to);
                        if (p == b) break;
                    }
                }
                return;
            }
            for (int i = (int)((int64_t)fine.n * me / threads), e = (int)((int64_t)fine.n * (me + 1) / threads); i < e; i++) {
                const int v = global[(size_t)i];
                int m = 0, *to = pass ? fine.adj.data() + fine.ptr[(size_t)i] : nullptr;
                for (int k = ptr[v]; k < ptr[v + 1]; k++) {
                    const int u = at[(size_t)adj[k]];
                    if (u < 0 || u == i) continue;
                    if (pass) to[m] = u;
                    m++;
                }
                if (!pass) { fine.ptr[(size_t)i + 1] = m; fine.vw[(size_t)i] = vw[v]; }
            }
        });
        if (pass) break;
        for (int i = 0; i < fine.n; i++) { fine.ptr[(size_t)i + 1] += fine.ptr[(size_t)i]; fine.tw += fine.vw[(size_t)i]; }
        fine.adj.resize((size_t)fine.ptr[(size_t)fine.n]);
    }
    if (fine.n == 0) return;
    std::vector<int> host;
    Param par = given;
    const bool hosts = fine.n > 1000 && fine.tw > par.whole && par.hosted <= 1 && find_hosts(fine, host, par.hosted, few, nt);
    if (hosts) {
        own = std::move(fine);
        root->h.g[0] = Graph();
        host_graph(own, host, root->h, root->id, few, nt);
        par.leaf = std::max(8, (int)(par.leaf / root->h.share));
        chol_lap("hosts");
    } else {
        root->id.resize((size_t)fine.n);
        for (int i = 0; i < fine.n; i++) root->id[(size_t)i] = i;
    }
    const Graph &g = hosts ? own : root->h.g[0], &top = root->h.g[0];
    const int alone = top.tw <= par.whole ? std::max(top.n, par.leaf) : par.leaf; // vertices of a graph that is one leaf
    if (top.n > alone) coarsen(root->h, 1, par.coarsest, team, nt);
    chol_lap("coarsen");

    // The search gives the vertices in cells, separators and leaves, one behind the other; the leaves get their order later.
    struct Cell { int lo, n; bool leaf; };
    std::vector<Cell> cells;
    std::vector<CholPart> wide;            // the parts asked for, in places of top
    const int split = parts && chol_threads(few, nt) > 1 ? top.n / (3 * chol_threads(few, nt)) : 0;
    std::vector<int> found((size_t)top.n); // place -> vertex of g
    struct Todo { Job *j; int run; };
    std::vector<Todo> todo;
    SpinLock mu;
    Bell bell; // rung after new jobs and at the end
    std::atomic<int> open{0};
    auto cell = [&](int lo, int size, bool leaf) {
        if (!size) return;
        mu.lock();
        cells.push_back({lo, size, leaf});
        mu.unlock();
    };
    auto submit = [&](Job *j) { // deleted when it is done, but for the root
        j->runs = j->level == 0 && (int)j->id.size() > 1500 ? par.runs_top : 1;
        j->left = j->runs;
        j->where.resize((size_t)j->runs);
        j->cost.resize((size_t)j->runs);
        open.fetch_add(1);
        mu.lock();
        for (int r = j->runs; r-- > 0;) todo.push_back({j, r});
        mu.unlock();
        bell.ring();
    };
    submit(root.get());
    auto done = [&](Job *j) {
        if (j != root.get()) delete j;
        if (open.fetch_sub(1) == 1) bell.ring();
    };
    chol_team(team, nt, [&](int, int) {
        std::vector<int> name[2];
        while (open.load(std::memory_order_acquire) > 0) {
            Todo t{nullptr, 0};
            const unsigned heard = bell.heard();
            mu.lock();
            if (!todo.empty()) { t = todo.back(); todo.pop_back(); }
            mu.unlock();
            if (!t.j) { if (open > 0) bell.wait(heard); continue; }
            Job &j = *t.j;
            const int size = (int)j.id.size();
            if (size <= (j.level ? par.leaf : alone)) {
                std::copy(j.id.begin(), j.id.end(), found.begin() + j.lo);
                cell(j.lo, size, true);
                done(t.j);
                continue;
            }
            j.cost[(size_t)t.run] = bisect(j.h, j.where[(size_t)t.run], j.seed * 8 + (uint32_t)t.run, par);
            if (j.left.fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            int b = 0;
            for (int r = 1; r < j.runs; r++) if (j.cost[(size_t)r] < j.cost[(size_t)b]) b = r;
            const std::vector<signed char> &wh = j.where[(size_t)b];
            int cnt[3] = {0, 0, 0};
            for (int v = 0; v < size; v++) cnt[(int)wh[(size_t)v]]++;
            if (!cnt[0] || !cnt[1]) { // nothing to cut: close to a full matrix
                std::copy(j.id.begin(), j.id.end(), found.begin() + j.lo);
                cell(j.lo, size, size <= 4000);
                done(t.j);
                continue;
            }
            for (int s = 0; s < 2; s++) {
                auto c = std::make_unique<Job>();
                c->lo = j.lo + (s ? cnt[0] : 0);
                c->level = j.level + 1;
                c->seed = j.seed * 2 + (uint32_t)s;
                take_part(j.h, wh, s, cnt[s], par, c->h, c->id, name);
                for (int &v : c->id) v = j.id[(size_t)v];
                if (cnt[s] <= split && size > split) { mu.lock(); wide.push_back({c->lo, c->lo + cnt[s]}); mu.unlock(); }
                submit(c.release());
            }
            for (int v = 0, k = j.lo + cnt[0] + cnt[1]; v < size; v++) if (wh[(size_t)v] == 2) found[(size_t)k++] = j.id[(size_t)v];
            cell(j.lo + cnt[0] + cnt[1], cnt[2], false);
            done(t.j);
        }
    });
    chol_lap("cuts");
    // the cells in their order, each with the vertices its hosts stand for: the hosts of a vertex see each other, so their
    // cells lie on one way up to the root, and it goes to the first one
    std::sort(cells.begin(), cells.end(), [](const Cell &a, const Cell &b) { return a.lo < b.lo; });
    const int nc = (int)cells.size();
    std::vector<int> begin((size_t)nc + 1, 0), of((size_t)g.n), list((size_t)g.n);
    for (int c = 0; c < nc; c++)
        for (int i = cells[(size_t)c].lo; i < cells[(size_t)c].lo + cells[(size_t)c].n; i++) of[(size_t)found[(size_t)i]] = c;
    if (hosts)
        for (int v = 0; v < g.n; v++) {
            const int *a = &host[(size_t)v * HOSTS];
            if (a[0] < 0) continue;
            int c = of[(size_t)a[0]];
            for (int k = 1; k < HOSTS && a[k] >= 0; k++) c = std::min(c, of[(size_t)a[k]]);
            of[(size_t)v] = c;
        }
    for (int v = 0; v < g.n; v++) begin[(size_t)of[(size_t)v] + 1]++;
    for (int c = 0; c < nc; c++) begin[(size_t)c + 1] += begin[(size_t)c];
    if (parts) {
        std::sort(wide.begin(), wide.end(), [](const CholPart &a, const CholPart &b) { return a.lo < b.lo; });
        auto place = [&](int lo) { return begin[(size_t)(std::lower_bound(cells.begin(), cells.end(), lo, [](const Cell &c, int q) { return c.lo < q; }) - cells.begin())]; };
        for (const CholPart &q : wide) parts->push_back({place(q.lo), place(q.hi)});
    }
    {
        std::vector<int> to(begin.begin(), begin.end() - 1);
        for (int i = 0; i < top.n; i++) { const int v = found[(size_t)i]; list[(size_t)to[(size_t)of[(size_t)v]]++] = v; }
        if (hosts) for (int v = 0; v < g.n; v++) if (host[(size_t)v * HOSTS] >= 0) list[(size_t)to[(size_t)of[(size_t)v]]++] = v;
    }
    std::atomic<int> next{0};
    chol_team(few, nt, [&](int, int) {
        std::vector<int> map((size_t)g.n, -1), id;
        LeafOrder leaf;
        for (int c; (c = next.fetch_add(1)) < nc;) {
            const int lo = begin[(size_t)c], hi = begin[(size_t)c + 1];
            if (cells[(size_t)c].leaf && hi - lo <= 4000) {
                id.assign(list.begin() + lo, list.begin() + hi);
                leaf.run(g, id, map, &ord[(size_t)lo]);
            } else std::copy(list.begin() + lo, list.begin() + hi, ord.begin() + lo);
            for (int i = lo; i < hi; i++) ord[(size_t)i] = global[(size_t)ord[(size_t)i]];
        }
    });
    chol_lap("leaves");
}

} // namespace fs
