// A series of linear solves of one deck in one process: only the stiffness factor of each element changes in between
// (the app's topology optimization; app/CONTRACT.md, "Solvers"). job.json names the file with the factors; '@ready' on
// stdout says that the model is built, then each line on stdin asks for one solve with the factors the file holds at that
// moment, answered by the result file and '@done'. The end of stdin ends the program.
#include "results.hpp"
#include "tet10_kernel.h"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <omp.h>

namespace fs {

namespace {

Vec read_factors(const std::string &path, const Model &m) // solver order; the file has the deck's element order
{
    std::ifstream f(path, std::ios::binary);
    Vec d((size_t)m.n_elems), v(d.size());
    if (!f.read((char *)d.data(), (std::streamsize)(d.size() * sizeof(double))) || f.peek() != EOF)
        fail(path + ": not one factor for each of the " + std::to_string(m.n_elems) + " elements");
    for (size_t e = 0; e < v.size(); e++) {
        v[e] = d[(size_t)m.elem_order[e]];
        if (!(v[e] > 0) || !std::isfinite(v[e])) fail(path + ": a stiffness factor is not a positive number");
    }
    return v;
}

Vec energy_per_element(const Model &m, const Vec &u) // strain energy of each element, in the deck's element order
{
    Vec w((size_t)m.n_elems);
#pragma omp parallel for schedule(static)
    for (int e = 0; e < m.n_elems; e++) {
        const int *c = &m.tets[10 * (size_t)e];
        double ue[30], fe[30], s = 0;
        for (int a = 0; a < 10; a++)
            for (int i = 0; i < 3; i++) ue[3 * a + i] = u[3 * (size_t)c[a] + i];
        fs_tet10_apply(&m.jinv[36 * (size_t)e], &m.wdet[4 * (size_t)e], m.lam, m.mu, ue, fe);
        for (int k = 0; k < 30; k++) s += ue[k] * fe[k];
        w[(size_t)m.elem_order[e]] = 0.5 * s;
    }
    return w;
}

struct Ask { // one line on stdin: "solve" alone (or any other line) is a converged solve; options "solve key=value ..."
    int cycles = 0;   // cycles=N: N iterations of one V cycle each, no convergence asked (0: converged)
    double tol = 0;   // tol=x: the tolerance of this solve (0: the run's)
    int refresh = 0;  // refresh=auto|ops|full|diag: 0, 2, 3, 4 (solve_warm_step)
    bool disp = true; // disp=0: this result holds the element energies only, no displacements
};

Ask read_ask(const std::string &line)
{
    Ask a;
    std::istringstream in(line);
    std::string w;
    if (!(in >> w) || w != "solve") return a; // as before: every line asks for one solve
    while (in >> w) {
        const size_t eq = w.find('=');
        const std::string k = w.substr(0, eq), v = eq == std::string::npos ? "" : w.substr(eq + 1);
        char *end = nullptr;
        if (k == "cycles") {
            const long c = std::strtol(v.c_str(), &end, 10);
            if (v.empty() || *end || c < 0 || c > 100000) fail("series: cycles must be a whole number from 0, not '" + v + "'");
            a.cycles = (int)c;
        } else if (k == "tol") {
            a.tol = std::strtod(v.c_str(), &end);
            if (v.empty() || *end || !(a.tol > 0) || !std::isfinite(a.tol)) fail("series: tol must be a positive number, not '" + v + "'");
        } else if (k == "refresh") {
            if (v == "auto") a.refresh = 0;
            else if (v == "ops") a.refresh = 2;
            else if (v == "full") a.refresh = 3;
            else if (v == "diag") a.refresh = 4;
            else fail("series: refresh must be auto, ops, full or diag, not '" + v + "'");
        } else if (k == "disp") {
            if (v != "0" && v != "1") fail("series: disp must be 0 or 1, not '" + v + "'");
            a.disp = v == "1";
        } else
            fail("series: unknown option '" + w + "' (cycles, tol, refresh, disp)");
    }
    return a;
}

} // namespace

int solve_series(Model &m, const Job &job, SolveOpts so)
{
    const NoInitVec<double> wdet = m.wdet; // without a factor
    so.free_geometry = false;
    for (const auto &w : job.must)
        if (w != "displacement" && w != "element_energy") fail("the result field '" + w + "' is not written for a series");
    // The first solve keeps its operator and preconditioner, each later one starts from the solution before it and
    // refreshes the kept preconditioner (solve_warm_step). FS_SERIES_COLD=1: every solve cold and converged (comparisons).
    const char *ec = std::getenv("FS_SERIES_COLD");
    const bool cold = ec && std::atoi(ec) == 1;
    WarmKeep keep;
    keep.repeat = true;
    std::vector<Vec> q_prev;
    std::printf("@ready\n");
    std::fflush(stdout);
    for (std::string line; std::getline(std::cin, line);) {
        const double t0 = omp_get_wtime();
        const Ask ask = read_ask(line);
        m.stiff = read_factors(job.factors, m);
#pragma omp parallel for schedule(static)
        for (int e = 0; e < m.n_elems; e++)
            for (int g = 0; g < 4; g++) m.wdet[4 * (size_t)e + g] = wdet[4 * (size_t)e + g] * m.stiff[(size_t)e];
        SolveOpts sk = so;
        if (ask.tol > 0) sk.tol = ask.tol;
        SolveOut r;
        std::string how = "cold";
        if (cold) r = solve(m, sk);
        else if (!keep.filled) {
            r = solve(m, sk, &keep);
            q_prev = r.q;
            for (size_t s = 0; s < m.base.size() && s < q_prev.size(); s++)
                if (!m.base[s].empty()) blas::axpy(-1.0, m.base[s], q_prev[s]);
            how = "built";
        } else
            r = solve_warm_step(m, sk, keep, q_prev, ask.refresh, ask.cycles, true, &how);
        ResultFile f(job.result, m);
        Vec u;
        for (size_t s = 0; s < r.q.size(); s++) {
            m.expand(r.q[s], u);
            if (ask.disp && job.wants("displacement")) f.nodal("displacement", (int)s + 1, 0, 3, u);
            f.table("element_energy", 1, energy_per_element(m, u), (int)s + 1);
        }
        f.close();
        std::fprintf(stderr, "%d iterations, operator %.3f s, preconditioner %.3f s, solution %.3f s, all %.3f s, preconditioner %s\n", r.iters.empty() ? 0 : r.iters[0], r.t_operator, r.t_precond, r.t_cg, omp_get_wtime() - t0, how.c_str());
        std::printf("@done\n");
        std::fflush(stdout);
    }
    return 0;
}

} // namespace fs
