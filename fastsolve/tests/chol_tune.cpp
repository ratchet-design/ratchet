// What the ordering costs and how good it is: laps of SpChol::analyze() and the flops of L for several settings of the
// nested dissection, METIS (Apache-2.0, for comparison only) as the reference.
//   g++ -std=c++17 -O3 -march=x86-64-v3 -fopenmp -DFS_CHOL_TUNE -Isrc tests/chol_tune.cpp src/spchol.cpp -lmetis -o chol_tune
#include "chol_bench.cpp"
#include "spchol_order.hpp"
#include <map>
#include <metis.h>

static nd::Param par;
static bool use_metis = false, laps = false;
static double lap0 = 0;
namespace fs {
void chol_lap(const char *what) { const double t = now(); if (laps) printf("  %s %.0f", what, t - lap0); lap0 = now(); }
void chol_order(int n, const int *ptr, const int *adj, const int *vw, std::vector<int> &ord, CholTeam team, int nt,
                std::vector<CholPart> *parts)
{
    if (!use_metis) { nested_dissection(n, ptr, adj, vw, ord, team, nt, par, parts); return; }
    std::vector<idx_t> p(1, 0), a, w(vw, vw + n), perm((size_t)n), inv((size_t)n);
    for (int i = 0; i < n; i++) { for (int k = ptr[i]; k < ptr[i + 1]; k++) if (adj[k] != i) a.push_back(adj[k]); p.push_back((idx_t)a.size()); }
    idx_t m = n;
    METIS_NodeND(&m, p.data(), a.data(), w.data(), nullptr, perm.data(), inv.data());
    ord.assign(perm.begin(), perm.end());
}
}

struct Mean { double flops = 0, nnz = 0, t1 = 0, t4 = 0; int n = 0; };

int main(int argc, char **argv)
{
    std::map<std::string, Mean> mean;
    for (int c = 1; c < argc; c++) {
        const std::string s = argv[c];
        const Mat A = matrix(s);
        struct Set { const char *name; bool metis; nd::Param p; };
        std::vector<Set> sets;
        auto add = [&](const char *name, auto &&f) { Set q{name, false, nd::Param()}; f(q.p); sets.push_back(q); };
        if (getenv("METIS")) sets.push_back({"METIS", true, nd::Param()});
        add("default", [](nd::Param &) {});
        const bool tiny = A.n < 5000;
        if (!tiny) add("whole graph", [](nd::Param &p) { p.hosted = 2; });
        if (!tiny) add("never heavy", [](nd::Param &p) { p.heavy = 1e30; });
        if (!tiny) add("heavy 1e4", [](nd::Param &p) { p.heavy = 1e4; });
        if (!tiny) add("heavy 1e5", [](nd::Param &p) { p.heavy = 1e5; });
        if (!tiny) add("hard as light", [](nd::Param &p) { p.hard = p.light; });
        if (!tiny) add("light tries 3", [](nd::Param &p) { p.light.tries = 3; });
        if (!tiny) add("runs 1", [](nd::Param &p) { p.runs_top = 1; });
        if (!tiny) add("runs 4", [](nd::Param &p) { p.runs_top = 4; });
        if (!tiny) add("leaf 240", [](nd::Param &p) { p.leaf = 240; });
        if (!tiny) add("leaf 100", [](nd::Param &p) { p.leaf = 100; });
        for (const Set &q : sets) {
            par = q.p; use_metis = q.metis;
            SpChol<float> L;
            double t = now();
            lap0 = t;
            laps = false;
            double t1 = 1e9;
            for (int r = 0; r < (tiny ? 50 : 1); r++) { t = now(); L.analyze(A.n, A.ptr.data(), A.col.data(), CholTeam::omp, 1); t1 = std::min(t1, now() - t); }
            double tf = 1e9;
            if (tiny) for (int r = 0; r < 50; r++) { t = now(); L.factor(A.ptr.data(), A.col.data(), A.val.data()); tf = std::min(tf, now() - t); }
            if (tiny) { printf("%-15s %-18s n %d  L %.1f k  %.2f Mflop  1T: analyze %.2f  factor %.2f ms\n", s.c_str(), q.name, A.n, L.nnz() / 1e3, L.flops() / 1e6, t1, tf); continue; }
            printf("%-15s %-18s L %.1f M  %.2f Gflop  analyze 1T %.0f  4T:", s.c_str(), q.name, L.nnz() / 1e6, L.flops() / 1e9, t1);
            laps = true;
            t = lap0 = now();
            L.analyze(A.n, A.ptr.data(), A.col.data(), CholTeam::omp, 4);
            const double t4 = now() - t;
            printf("  = %.0f ms\n", t4);
            Mean &m = mean[q.name];
            m.flops += std::log(L.flops()); m.nnz += std::log((double)L.nnz()); m.t1 += std::log(t1); m.t4 += std::log(t4); m.n++;
            fflush(stdout);
        }
    }
    for (const auto &e : mean) { // geometric means over the cases, against the default
        const Mean &m = e.second, &d = mean["default"];
        auto r = [&](double a, double b) { return std::exp(a / m.n - b / d.n); };
        printf("MEAN %-18s flops %.3f  L %.3f  analyze 1T %.3f  4T %.3f\n", e.first.c_str(), r(m.flops, d.flops), r(m.nnz, d.nnz), r(m.t1, d.t1), r(m.t4, d.t4));
    }
}
