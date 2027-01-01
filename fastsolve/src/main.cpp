// fastsolve command line. See USAGE below.
#define FS_MEMTRACK_DEFINE 1 // this program replaces operator new/delete for the big-buffer ledger (memtrack.hpp)
#include "memtrack.hpp"
#include "fastsolve.hpp"
#include "gpu_size.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <omp.h>
#include <tuple>
#include "spin.hpp"
#include "modal.hpp"
#include "dynamics.hpp"
#include "buckle.hpp"
#include "coupled.hpp"
#include "results.hpp"
#include "thinwall.hpp"
#include "path_map.hpp"
#ifdef FS_HAS_NONLINEAR
#include "nonlinear.hpp"
#include "am_onesolve.hpp"
#include "nl_solid.hpp"
#include "nl_elem.hpp"
#include "nl_spring.hpp"
#endif
#include "thermal.hpp"

#ifdef _WIN32
#include "win.hpp"
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

using namespace fs;

#if defined(__linux__)
// libgomp's threads spin up to 20 ms after a parallel region, on the cores the next one-thread or spin team part needs.
// It reads this before main, in a constructor without a priority, which runs after this one.
__attribute__((constructor(101))) static void short_openmp_waits() { setenv("GOMP_SPINCOUNT", "5000", 0); }
#endif

static const char *USAGE =
    "usage: fastsolve <deck.inp> [--method pmg|amg] [--tol <rel residual>] [--threads N] [--backend cpu|ocl]\n"
    "                 [--frd job.frd] [--ref-u file] [--write-u file] [--write-vm file] [--write-t file] [--write-hfl file]\n"
    "                 [--write-dat file] [--write-frd file] [--write-modes file] [--write-steps spec]\n"
    "                 [--buckle-tol <val>] [--buckle-negative]\n"
    "                 [--json out.json] [--dump dir] [--warm-deck B/job.inp]\n"
    "                 [--write-path file] [--init-du file [--init-du-coarse coarse.inp] [--init-du-force]] [--init-du-every] [--check-init-du]\n"
    "                 [--ladder c0.inp,c1.inp,... [--ladder-tol <rel residual>]]\n"
    "                 [--maxiter N] [--bench N] [--verbose]\n"
    "       fastsolve --batch   (jobs from stdin, see below)\n"
    "       fastsolve --job job.json   (the app's call: app/CONTRACT.md, \"Solvers\")\n"
    "       fastsolve --serve   (the same for many jobs: one JSON object per stdin line, {\"dir\": folder, \"job\": file};\n"
    "                            each job ends with the stdout line '@done <exit code>')\n"
    "  <deck.inp>   CalculiX deck of the engine (job.inp; *INCLUDE files are followed)\n"
    "  --method     default: the fastest one, pmg\n"
    "               amg: assembled tet10 matrix + algebraic multigrid + conjugate gradient\n"
    "               pmg: matrix-free tet10 + p-multigrid to tet4 + algebraic multigrid + conjugate gradient\n"
    "  --tol        relative residual |b - A x| / |b| at which the iteration stops\n"
    "               (default 1e-6: displacement and peak von Mises stress within 1e-4 of the converged answer);\n"
    "               the iteration also stops when the estimated relative energy-norm error is under 30 x tol\n"
    "               (environment: FS_CG_ETOL=<value> sets that bound, 0 turns it off; FS_CG_RECYCLE=0 stops later load\n"
    "               steps from starting at the solutions of the earlier ones)\n"
    "  --backend    cpu (default); ocl is not built yet\n"
    "  --threads    OpenMP threads (default: by the size of the model, at most OMP_NUM_THREADS or all)\n"
    "  --frd        ccx result file to compare displacement and von Mises stress with\n"
    "  --write-u    write the displacements: raw little-endian float64, N x 3 per load step, nodes in deck order\n"
    "  --write-vm   write the nodal von Mises stress (ccx's rule): raw little-endian float64, N per load step, deck order\n"
    "  --write-path  write time, plastic and contact sums and the displacements of every increment of the static nonlinear\n"
    "               steps (FSPATH01, NONLINEAR.md)\n"
    "  --init-du    start every increment from the way of such a path, given at the nodes of this deck;\n"
    "               ignored, with the reason in the JSON, where --check-init-du says that it does not pay\n"
    "  --init-du-coarse  deck of the coarse mesh --init-du was written on: the path is given at its nodes and carried over to\n"
    "               this mesh in memory (tet10, the same bodies in both)\n"
    "  --init-du-force  take the path of --init-du all the same (init_du_if_followed: where the coarse mesh followed its path)\n"
    "  --init-du-every  with --init-du or --ladder: end an increment on every saved time of the path; without it those within\n"
    "               the length at hand are skipped\n"
    "  --ladder     solve these decks of the same part first, coarsest first, each from the path of the one before, then the\n"
    "               deck; all in this process, no path files; taken as asked, without the check of --check-init-du\n"
    "  --ladder-tol  --tol of the coarse decks (default 1e-3)\n"
    "  --check-init-du  only tell, as JSON, whether solving a coarse mesh first for --init-du pays for this deck\n"
    "  --write-steps  load steps that --write-u/--write-vm/--write-t/--write-hfl hold, in step order (default all):\n"
    "               all, last, last2 (the last two), a 1-based step k or range a-b, or a comma list of these (1,3,5-8,last);\n"
    "               nodal stress is only recovered for the steps that need it (--write-vm, --frd/--ref-u, the summary)\n"
    "  --write-dat  write CalculiX-format modal results table (.dat) for *FREQUENCY decks\n"
    "  --write-frd  write CalculiX-format modal mode shapes (.frd) for *FREQUENCY decks\n"
    "  --ref-u      compare displacement and von Mises stress with such a file (used instead of --frd when both are given)\n"
    "  --json       write the numbers of the run to this file (they are also printed)\n"
    "  --warm-deck  solve the positional deck (design A) cold, then design B (same node ids and connectivity, moved nodes)\n"
    "               with what A left in memory; --write-u/--write-vm hold B; JSON adds t_warm, warm_iters, warm_note\n"
    "  --dump       write coords.f64 (N x 3, deck order), tets.i32 (E x 10, 0-based deck positions, ccx node order;\n"
    "               elements in the solver's order) and meta.json to this folder\n"
    "  --maxiter    iteration limit per load step (default 5000)\n"
    "  --bench      also time N operator applies, N preconditioner applies and an empty parallel region\n"
    "               (JSON keys t_apply, t_precond_apply, t_region: seconds each)\n"
    "  --batch      run many jobs in one process: one job per stdin line, its arguments separated by tabs, plus an\n"
    "               optional --cwd<TAB><dir> to run it in that folder; each job ends with the stdout line\n"
    "               '@@FSBATCH rc=<exit code> t=<seconds>'; 'quit' or the end of stdin ends the process. A job on the\n"
    "               same deck path with unchanged deck files reuses the parsed deck and the tet4 coarse space, and the\n"
    "               model too when its *INHERENT STRAIN / *TEMPERATURE FILE= files are unchanged (JSON key batch)\n";

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the "mem" block of the run JSON: closes the last phase first
static std::string mem_json()
{
    fs::mem::mark_if_new("write");
    return fs::mem::json();
}

static void write_bin(const std::string &path, const void *p, size_t bytes)
{
    std::ofstream f(path, std::ios::binary);
    if (!f) fail("cannot write " + path);
    f.write((const char *)p, (std::streamsize)bytes);
}

static std::string jnum(double v)
{
    char b[40];
    std::snprintf(b, sizeof b, "%.9g", v);
    return b;
}

static std::string jint(int v) { return std::to_string(v); }

template <class T, class F> static std::string jarr(const std::vector<T> &v, F f)
{
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + f(v[i]);
    return s + "]";
}

// The displacements and stresses of one step against the reference's displacements ur and their stresses sr:
// the reference's largest displacement, the error over it, both peak von Mises stresses (reference first), their error.
using RefErr = std::tuple<double, double, double, double, double>;
static RefErr against_u(const Model &m, const std::vector<char> &in_elem, const Vec &U, const Vec &S, const Vec &ur, const Vec &sr)
{
    double dmax = 0, umax = 0, vc = 0, vp = 0;
    for (int k = 0; k < m.n_nodes; k++) {
        if (!in_elem[k]) continue;
        for (int i = 0; i < 3; i++) {
            dmax = std::max(dmax, std::fabs(U[3 * (size_t)k + i] - ur[3 * (size_t)k + i]));
            umax = std::max(umax, std::fabs(ur[3 * (size_t)k + i]));
        }
        vc = std::max(vc, mises(&sr[6 * (size_t)k]));
        vp = std::max(vp, mises(&S[6 * (size_t)k]));
    }
    return {umax, dmax / std::max(umax, 1e-30), vc, vp, vc > 0 ? std::fabs(vp / vc - 1) : 0.0};
}

// The same against a step of ccx's .frd file, at the nodes it has.
static RefErr against_frd(const Model &m, const Vec &U, const Vec &S, const FrdStep &f, const std::string &frd)
{
    double dmax = 0, umax = 0, vc = 0, vp = 0;
    for (size_t k = 0; k < f.disp_id.size(); k++) {
        int64_t id = f.disp_id[k];
        if (id < 0 || id >= (int64_t)m.ix.size() || m.ix[id] < 0) fail(frd + ": node " + std::to_string(id) + " is not in the deck");
        for (int i = 0; i < 3; i++) {
            dmax = std::max(dmax, std::fabs(U[3 * (size_t)m.ix[id] + i] - f.disp[3 * k + i]));
            umax = std::max(umax, std::fabs(f.disp[3 * k + i]));
        }
    }
    for (size_t k = 0; k < f.stress_id.size(); k++) {
        int64_t id = f.stress_id[k];
        if (id < 0 || id >= (int64_t)m.ix.size() || m.ix[id] < 0) fail(frd + ": node " + std::to_string(id) + " is not in the deck");
        vc = std::max(vc, mises(&f.stress[6 * k]));
        vp = std::max(vp, mises(&S[6 * (size_t)m.ix[id]]));
    }
    return {umax, dmax / std::max(umax, 1e-30), vc, vp, vc > 0 ? std::fabs(vp / vc - 1) : 0.0};
}

// The .frd step of each of the ns deck steps: ccx may write every increment, so by the end times (empty: not known) of the steps.
static std::vector<size_t> frd_steps(const std::vector<FrdStep> &fr, const Vec &ends, size_t ns)
{
    std::vector<size_t> idx(ns, fr.size() - 1);
    if (ns == 1) return idx;
    for (size_t s = 0; s < ns; s++) {
        idx[s] = fr.size() - ns + s;
        if (fr.size() == ns || ends.empty() || !fr[0].has_time) continue;
        double best_d = 1e300;
        for (size_t k = 0; k < fr.size(); k++) {
            const double d = std::fabs(fr[k].time - ends[s]);
            if (d <= best_d + 1e-12) { best_d = d; idx[s] = k; }
        }
    }
    return idx;
}

// --write-steps: the 0-based steps (sorted, no repeats) of a spec over ns load steps. With resolve false only the
// syntax is checked (the step count is not known yet) and the result is empty.
static std::vector<size_t> parse_write_steps_spec(const std::string &spec, size_t ns, bool resolve)
{
    const std::string what = "--write-steps '" + spec + "': ";
    auto is_num = [](const std::string &s) {
        if (s.empty() || s.size() > 18) return false;
        for (char c : s)
            if (c < '0' || c > '9') return false;
        return true;
    };
    auto trim_ws = [](const std::string &s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t')) a++;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) b--;
        return s.substr(a, b - a);
    };
    if (spec.empty()) fail(what + "empty step list (use all, last, last2, k, a-b or a comma list)");
    std::vector<size_t> out;
    auto add = [&](size_t a, size_t b) { // 1-based inclusive
        if (!resolve) return;
        if (b > ns) fail(what + "step " + std::to_string(b) + " is past the last step (the deck has " + std::to_string(ns) + ")");
        for (size_t k = a; k <= b; k++) out.push_back(k - 1);
    };
    size_t pos = 0;
    while (true) {
        const size_t c = spec.find(',', pos);
        const std::string tok = trim_ws(spec.substr(pos, c == std::string::npos ? std::string::npos : c - pos));
        if (tok.empty()) fail(what + "empty entry in the step list");
        std::string low = tok;
        for (char &ch : low) ch = (char)std::tolower((unsigned char)ch);
        if (low == "all") {
            if (ns) add(1, ns);
        } else if (low == "last") {
            if (ns) add(ns, ns);
        } else if (low == "last2") {
            if (ns) add(ns >= 2 ? ns - 1 : 1, ns);
        } else {
            const size_t dash = tok.find('-');
            if (dash == std::string::npos) {
                if (!is_num(tok)) fail(what + "'" + tok + "' is not a step number, range or all/last/last2");
                const size_t k = (size_t)std::strtoull(tok.c_str(), nullptr, 10);
                if (k < 1) fail(what + "steps count from 1");
                add(k, k);
            } else {
                const std::string sa = trim_ws(tok.substr(0, dash)), sb = trim_ws(tok.substr(dash + 1));
                if (!is_num(sa) || !is_num(sb)) fail(what + "'" + tok + "' is not a range a-b of step numbers");
                const size_t a = (size_t)std::strtoull(sa.c_str(), nullptr, 10), b = (size_t)std::strtoull(sb.c_str(), nullptr, 10);
                if (a < 1) fail(what + "steps count from 1");
                if (a > b) fail(what + "range '" + tok + "' runs backwards");
                add(a, b);
            }
        }
        if (c == std::string::npos) break;
        pos = c + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// ---------------------------------------------------------------- --batch: warm reuse across the jobs of one process
// One cache entry: the last deck read (its parsed Deck), the Model built from it and its tet4 coarse space. A job on the
// same deck path whose deck files (the deck, *INCLUDEs, *MESH BINARY) hash the same reuses the Deck; when the files
// build_model read (*INHERENT STRAIN / *TEMPERATURE FILE=) also hash the same it reuses the Model as is, otherwise it
// rebuilds the Model from the kept Deck in the kept node order. The coarse space only depends on the deck, so it is
// kept while the deck is.
namespace fs { const std::string *peek_input(const std::string &path); // deck.cpp: the bytes --serve holds for path
std::vector<std::string> held_inputs(); }                // deck.cpp: the full paths of the held files
namespace {
struct WarmSrc { std::string path; uint64_t h = 0; };
// --serve, linear path: the last solve's operator, preconditioner and displacements, the start for the same mesh with moved nodes
struct WarmSolve {
    std::shared_ptr<Model> m;  // the Model keep refers to: declared first, so that it goes last
    WarmKeep keep;
    std::vector<Vec> q;        // per step, on the q dofs
    std::string method;
    double tol = 0;
    int threads = 0, spin = 0; // the kept ranges are made for these teams
    int cold_iters = 0;        // of the solve that began the chain, its longest step
};
struct Warm {
    bool on = false;
    bool moving = false;       // --serve: keep a WarmSolve
    std::string deck;
    std::vector<WarmSrc> deck_src, model_src;
    Deck d;
    std::shared_ptr<Model> m;
    std::unique_ptr<Coarse> co;
    std::unique_ptr<WarmSolve> last; // run_pass takes it out: only a linear solve that went well puts one back
    bool card = false, skip = false; // the model was made for a linear solve on the GPU; mfop_skip_pack() after that
};
Warm g_warm;
bool g_stay = false; // --batch, --serve: more jobs follow in this process

// run() has written every output and closed its files: a single run leaves here without freeing its model, operators
// and results (seconds in a large multi-step run). --batch and --serve clean up between their jobs; FS_EXIT_CLEAN=1 too.
static int exit_done(int rc)
{
    if (g_stay) return rc;
    const char *ev = std::getenv("FS_EXIT_CLEAN");
    if (ev && std::atoi(ev) != 0) return rc;
    std::fflush(stdout);
    std::fflush(stderr);
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), (UINT)rc);
#endif
    std::_Exit(rc);
}

std::string full_path(const std::string &p) { return std::filesystem::absolute(p).lexically_normal().string(); }

// FNV-1a over 8-byte words, then the size. Chunks are whole words, so a file hashes the same in one piece or in many.
void hash_more(uint64_t &h, const char *b, size_t got)
{
    size_t i = 0;
    for (; i + 8 <= got; i += 8) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        h = (h ^ w) * 1099511628211ull;
    }
    for (; i < got; i++) h = (h ^ (unsigned char)b[i]) * 1099511628211ull;
}

uint64_t hash_file(const std::string &path) // a missing file hashes 0; --serve: the bytes that came with the job, not the file
{
    uint64_t h = 1469598103934665603ull, n = 0;
    if (const std::string *held = peek_input(path)) {
        hash_more(h, held->data(), held->size());
        n = held->size();
        return ((h ^ n) * 1099511628211ull) | 1;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    std::vector<char> buf((size_t)1 << 20);
    while (f) {
        f.read(buf.data(), (std::streamsize)buf.size());
        const size_t got = (size_t)f.gcount();
        if (!got) break;
        hash_more(h, buf.data(), got);
        n += got;
    }
    return ((h ^ n) * 1099511628211ull) | 1; // never 0
}

// pre: hashes taken before the files were read, by full path
std::vector<WarmSrc> hash_all(const std::vector<std::string> &paths, const std::map<std::string, uint64_t> &pre = {})
{
    std::vector<WarmSrc> o;
    for (const auto &p : paths) {
        const std::string fp = full_path(p);
        const auto it = pre.find(fp);
        o.push_back({fp, it != pre.end() ? it->second : hash_file(fp)});
    }
    return o;
}

std::map<std::string, uint64_t> hash_held() // the files held for this job
{
    std::map<std::string, uint64_t> o;
    for (const auto &p : held_inputs()) o[p] = hash_file(p);
    return o;
}

bool same_src(const std::vector<WarmSrc> &s)
{
    for (const auto &x : s)
        if (hash_file(x.path) != x.h) return false;
    return true;
}

// Two Models whose linear systems differ in the node coordinates and the loads alone, so that the preconditioner of one can
// serve the other. The factors in the rows of *EQUATIONs may differ (averaged supports follow the nodes): no part kept reads them.
bool same_system(const Model &a, const Model &b)
{
    auto plain = [](const Model &m) {
        auto none = [](const std::vector<Vec> &v) { return std::all_of(v.begin(), v.end(), [](const Vec &x) { return x.empty(); }); };
        return !m.needs_general_solver() && !m.is_thermal && !m.has_frequency && !m.has_buckle && m.stiff.empty() && m.pilot_lock.empty() && none(m.base) && m.lift.empty();
    };
    auto same_rows = [](const auto &x, const auto &y, auto &&terms) { // the same dofs in the same places
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); i++) {
            const auto &s = terms(x[i]), &t = terms(y[i]);
            if (s.size() != t.size()) return false;
            for (size_t k = 0; k < s.size(); k++)
                if (s[k].first != t[k].first) return false;
        }
        return true;
    };
    auto same_array = [](const auto &x, const auto &y) { return x.size() == y.size() && std::equal(x.begin(), x.end(), y.begin()); };
    if (!plain(a) || !plain(b)) return false;
    if (a.n_nodes != b.n_nodes || a.n_elems != b.n_elems || a.nq_nodes != b.nq_nodes || a.npe != b.npe || a.E != b.E || a.nu != b.nu) return false;
    if (a.F.size() != b.F.size() || a.fixed != b.fixed || a.unused_q != b.unused_q || a.is_rot != b.is_rot) return false;
    if (a.nid != b.nid || a.qn != b.qn || a.keep != b.keep || a.slave_of != b.slave_of || !same_array(a.tets, b.tets)) return false;
    if (!std::equal(a.slaves.begin(), a.slaves.end(), b.slaves.begin(), b.slaves.end(), [](const auto &s, const auto &t) { return s.ref_q == t.ref_q && s.rot_q == t.rot_q && s.node == t.node; })) return false;
    if (!std::equal(a.slip.begin(), a.slip.end(), b.slip.begin(), b.slip.end(), [](const auto &s, const auto &t) { return s.q == t.q && s.fix == t.fix && std::equal(s.P, s.P + 6, t.P) && std::equal(s.Q, s.Q + 9, t.Q); })) return false;
    if (a.has_transform != b.has_transform) return false;
    if (a.has_transform && a.slip.empty()) // slip: its axes are compared above, node_Q is released
        for (size_t i = 0; i < 9 * (size_t)a.nq_nodes; i++)
            if (a.node_Q[i] != b.node_Q[i]) return false;
    if (!std::equal(a.pilot_eq.begin(), a.pilot_eq.end(), b.pilot_eq.begin(), b.pilot_eq.end(), [](const auto &s, const auto &t) { return s.q_dof == t.q_dof; })) return false;
    return same_rows(a.C, b.C, [](const auto &r) -> const auto & { return r; }) && same_rows(a.pilot_eq, b.pilot_eq, [](const auto &r) -> const auto & { return r.terms; });
}

// The Model of deck for a --batch or --serve job: from the cache when its files are unchanged. note says what was reused.
// 0: a deck of shell elements, which has no Model; 2: a coupled temperature-displacement deck, which is solved without
// the cache (its parsed Deck is moved to fresh); 1: g_warm.m is the Model.
// A changed deck whose nodes (ids and coordinates) and elements are exactly the kept deck's is built in the kept Model's
// node and element order (the order build_model would find anew), so the results are the same to the bit.
// last: the solve before this one, or null. When only the nodes moved since, the Model is built in its order too (model=moved),
// so that its preconditioner fits; when anything else differs as well, the Model is built anew and last is dropped.
int warm_model(const std::string &deck_arg, double &t_read, double &t_model, std::string &note, Deck &fresh, std::unique_ptr<WarmSolve> &last)
{
    double t = now();
    const std::string deck = full_path(deck_arg);
    const bool deck_hit = g_warm.m && g_warm.deck == deck && same_src(g_warm.deck_src);
    std::map<std::string, uint64_t> pre;
    bool like = false, moved = false;
    if (!deck_hit) {
        g_warm.co.reset();
        g_warm.deck.clear();
        g_warm.deck_src.clear();
        g_warm.model_src.clear();
        pre = hash_held();
        Deck nd = read_deck(deck_arg);
        if (nd.thin() || std::any_of(nd.step_opts.begin(), nd.step_opts.end(), [](const auto &x) { return x.coupled; })) {
            const bool thin = nd.thin();
            g_warm.m.reset();
            g_warm.d = Deck();
            fresh = std::move(nd);
            t_read = now() - t;
            note = thin ? "deck=read thin" : "deck=read coupled";
            return thin ? 0 : 2;
        }
        const bool mesh = g_warm.m && nd.nid == g_warm.d.nid && nd.eid == g_warm.d.eid && nd.conn == g_warm.d.conn;
        like = mesh && nd.X == g_warm.d.X;
        moved = mesh && !like && last;
        if (!mesh) last.reset();
        if (!like && !moved) g_warm.m.reset();
        g_warm.d = std::move(nd);
        g_warm.deck_src = hash_all(g_warm.d.sources, pre);
        g_warm.deck = deck;
    }
    t_read = now() - t;
    t = now();
    const bool card = gpu_plan && gpu_plan(g_warm.d); // not the same for every job: more parts pay once the driver is open
    if (last && card != g_warm.card) { // the kept preconditioner belongs to the other processor
        last.reset();
        if (moved) g_warm.m.reset();
        moved = false;
    }
    const bool model_hit = deck_hit && card == g_warm.card && same_src(g_warm.model_src);
    if (model_hit) set_mfop_skip_pack(g_warm.skip);
    else {
        if (pre.empty()) pre = hash_held();
        auto nm = std::make_shared<Model>(build_model(g_warm.d, g_warm.m.get()));
        if (moved && !same_system(*last->m, *nm)) {
            moved = false;
            last.reset();
            set_mfop_skip_pack(card); // the first build may have changed it
            nm = std::make_shared<Model>(build_model(g_warm.d));
        }
        g_warm.m = std::move(nm);
        g_warm.model_src = hash_all(g_warm.m->input_files, pre);
        g_warm.card = card;
        g_warm.skip = mfop_skip_pack();
    }
    t_model = now() - t;
    note = std::string("deck=") + (deck_hit ? "hit" : "read") + " model=" + (model_hit ? "hit" : deck_hit ? "rebuilt" : like ? "same-mesh" : moved ? "moved" : "built");
    return 1;
}

// The linear solve of a --serve job. After a solve of the same mesh, supports, material and options with other node coordinates:
// CG from its displacements with its preconditioner, brought up to date (solve_warm_step). Else, or when that does not converge
// in as many iterations as a cold solve may take, a cold solve that begins a new chain. The same coordinates again (other loads)
// are solved cold: the answer is then the one of a new process to the bit.
SolveOut solve_serve(const std::shared_ptr<Model> &m, const SolveOpts &so, std::unique_ptr<WarmSolve> last, std::string &note)
{
    const char *ev = std::getenv("FS_SERVE_KEEP_DOF"); // above it the memory between the jobs costs more than the time is worth; 0: off
    if (so.method != "pmg" || so.bench > 0 || m->n_free() > (ev ? std::atoi(ev) : 300000)) {
        last.reset();
        return solve(*m, so);
    }
    const int threads = omp_get_max_threads(), spin = fsspin::threads();
    if (last && !(last->method == so.method && last->tol == so.tol && last->threads == threads && last->spin == spin && same_system(*last->m, *m))) last.reset();
    if (last && last->m->X == m->X) {
        SolveOut r = solve(*m, so);
        last->q = r.q;
        g_warm.last = std::move(last);
        note += " pmg=cold";
        return r;
    }
    bool failed = false;
    if (last) {
        SolveOpts sw = so;
        sw.maxiter = std::min(so.maxiter, std::max(25, last->cold_iters));
        try {
            std::string how;
            SolveOut r = solve_warm_step(*m, sw, last->keep, last->q, 0, 0, true, &how);
            last->m = m; // keep has let go of the Model before
            g_warm.last = std::move(last);
            note += " pmg=" + how;
            return r;
        } catch (const std::exception &e) {
            if (so.verbose) std::fprintf(stderr, "warm solve given up: %s\n", e.what());
            last.reset();
            failed = true;
        }
    }
    auto w = std::make_unique<WarmSolve>();
    w->m = m;
    w->keep.repeat = true;
    SolveOut r = solve(*m, so, &w->keep);
    w->q = r.q;
    w->method = so.method;
    w->tol = so.tol;
    w->threads = threads;
    w->spin = spin;
    for (int v : r.iters) w->cold_iters = std::max(w->cold_iters, v);
    g_warm.last = std::move(w);
    note += failed ? " pmg=fallback" : " pmg=cold";
    return r;
}

void warm_reset()
{
    const bool on = g_warm.on;
    const bool moving = g_warm.moving;
    g_warm = Warm();
    g_warm.on = on;
    g_warm.moving = moving;
}
} // namespace

static ThermalSolveOpts heat_opts(const SolveOpts &so, bool device)
{
    ThermalSolveOpts o;
    o.device = device;
    o.tol = so.tol;
    o.tol_T = std::max(10.0 * so.tol, 1e-6);
    o.max_krylov = std::min(so.maxiter, 1000);
    o.verbose = so.verbose;
    return o;
}

// A coarse mesh and the path solved on it (--init-du-coarse, --ladder)
struct CoarsePath {
    Vec X;
    std::vector<int32_t> tets;
    std::vector<int> place;    // node -> place in the deck; empty: in this order
    pathmap::Path path;
    double t_deck = 0, t_read = 0;
    pathmap::MeshView view() const { return {X.data(), (int64_t)(X.size() / 3), tets.data(), (int64_t)(tets.size() / 10), 10, place.empty() ? nullptr : place.data()}; }

    CoarsePath() = default;
    CoarsePath(const std::string &deck, const std::string &file)
    {
        double t = now();
        Deck d = read_deck(deck);
        if (d.thin() || d.conn.empty()) fail("--init-du-coarse " + deck + ": tet10 elements only");
        std::vector<int> ix((size_t)*std::max_element(d.nid.begin(), d.nid.end()) + 1, -1);
        for (size_t i = 0; i < d.nid.size(); i++) ix[(size_t)d.nid[i]] = (int)i;
        tets.resize(d.conn.size());
        for (size_t i = 0; i < d.conn.size(); i++) {
            const int64_t id = d.conn[i];
            if (id < 0 || id >= (int64_t)ix.size() || ix[(size_t)id] < 0) fail(deck + ": *ELEMENT: node " + std::to_string(id) + " is not in the deck");
            tets[i] = ix[(size_t)id];
        }
        X = std::move(d.X);
        t_deck = now() - t;
        t = now();
        path = pathmap::read_path(file);
        if (path.n_nodes != (int64_t)d.nid.size()) fail(file + ": " + std::to_string(path.n_nodes) + " nodes, " + deck + " has " + std::to_string(d.nid.size()));
        t_read = now() - t;
    }
};

// --ladder: the decks of one process, coarsest first, each started from the path of the one before
struct Ladder {
    bool on = false, last = false;
    std::unique_ptr<CoarsePath> from, to;
    std::string levels;        // JSON of the coarse decks
    double t_start = 0, t_map = 0;
};
static Ladder g_ladder;

// The displacements of a path file (--init-du), as dofs of this model; two increments in memory at a time. Or those of a coarse
// mesh, carried over to this one: all increments in memory.
struct PathFile {
    struct Rec { int step; double x; std::streamoff at; }; // x: the share of the step
    static constexpr std::streamoff HEAD = 24, REC = 84;
    const Model &m;
    std::string name;
    std::ifstream f;
    std::vector<Rec> recs;
    Vec have[2];
    int have_i[2] = {-1, -1}, turn = 0;
    pathmap::Buf<double> mapped; // [increment][node of this model][3]
    double t_search = 0, t_apply = 0;

    PathFile(const Model &model, const CoarsePath &c) : m(model), name("the path of the coarse mesh")
    {
        double t = now();
        const pathmap::MeshView from = c.view(), to{m.X.data(), m.n_nodes, m.tets.data(), m.n_elems, m.npe, m.deck_pos.data()};
        const pathmap::Weights w = pathmap::build_weights(from, to);
        t_search = now() - t;
        t = now();
        mapped = pathmap::Buf<double>(3 * (size_t)m.n_nodes * (size_t)c.path.n_inc);
        pathmap::apply(w, from, c.path, nullptr, mapped.data()); // way() feeds only the free dofs of a step: supports keep their values
        t_apply = now() - t;
        for (int64_t i = 0; i < c.path.n_inc; i++) add_rec(&c.path.info[(size_t)(REC * i)], 0);
    }
    PathFile(const Model &model, const std::string &file) : m(model), name(file), f(file, std::ios::binary)
    {
        if (!f) fail("cannot read " + name);
        char h[HEAD];
        int32_t nn = 0;
        if (!f.read(h, HEAD) || std::memcmp(h, "FSPATH01", 8) != 0) fail(name + " is not an FSPATH01 file");
        std::memcpy(&nn, h + 8, 4);
        if (nn != m.n_nodes) fail(name + ": " + std::to_string(nn) + " nodes, the deck has " + std::to_string(m.n_nodes));
        f.seekg(0, std::ios::end);
        const std::streamoff size = f.tellg(), len = REC + 24 * (std::streamoff)m.n_nodes;
        if ((size - HEAD) % len) fail(name + ": the last record is cut off");
        for (std::streamoff at = HEAD; at < size; at += len) {
            char b[24];
            f.seekg(at);
            if (!f.read(b, 24)) fail("cannot read " + name);
            add_rec(b, at + REC);
        }
    }
    void add_rec(const char *b, std::streamoff at)
    {
        int32_t step;
        double t, te;
        std::memcpy(&step, b, 4);
        std::memcpy(&t, b + 8, 8);
        std::memcpy(&te, b + 16, 8);
        const Rec r{step, t / te, at};
        if (!(te > 0.0) || !std::isfinite(r.x) || (!recs.empty() && (r.step < recs.back().step || (r.step == recs.back().step && !(r.x > recs.back().x)))))
            fail(name + ": its increments are not in order of time");
        recs.push_back(r);
    }
    const Vec &q(int i, int other)
    {
        for (int k = 0; k < 2; k++) if (have_i[k] == i) return have[k];
        int k = turn;
        if (have_i[k] == other) k = 1 - k;
        turn = 1 - k;
        have_i[k] = -1;
        const bool in_memory = mapped.n > 0;
        Vec o(in_memory ? 0 : (size_t)m.n_nodes * 3), un((size_t)m.n_nodes * 3);
        if (!in_memory) {
            f.clear();
            f.seekg(recs[(size_t)i].at);
            if (!f.read((char *)o.data(), (std::streamsize)(o.size() * sizeof(double)))) fail("cannot read " + name);
        }
        const double *src = in_memory ? mapped.data() + 3 * (size_t)m.n_nodes * (size_t)i : o.data();
        for (int v = 0; v < m.n_nodes; v++)
            for (size_t d = 0; d < 3; d++) {
                const double x = src[3 * (size_t)(in_memory ? v : m.deck_pos[v]) + d];
                if (!std::isfinite(x)) fail(name + ": a displacement is not a finite number");
                un[3 * (size_t)v + d] = m.qn[v] >= 0 ? x : 0.0; // restrict() adds the rows of a coupled node to its reference node
            }
        m.restrict(un, have[k]);
        have_i[k] = i;
        return have[k];
    }
    // The last record of step s after ta and not after tb, as a time, or else the first one after tb and not after far; 0: none.
    // every: the first one after ta and not after far (the records are in order of time)
    double knows(int s, double ta, double tb, double far, double t_end, bool every) const
    {
        if (every) {
            for (const Rec &r : recs)
                if (r.step == s && r.x > ta / t_end + 1e-9) return r.x <= far / t_end + 1e-9 ? r.x * t_end : 0.0;
            return 0.0;
        }
        double t = 0.0;
        for (const Rec &r : recs)
            if (r.step == s && r.x > ta / t_end + 1e-9 && r.x <= (t > 0.0 ? tb : far) / t_end + 1e-9) t = r.x * t_end;
        return t;
    }
    // Displacement from time ta to tb of step s, linear between the increments; false when the path does not tell
    bool way(int s, double ta, double tb, double t_end, Vec &dq)
    {
        int lo = 0, hi = 0; // records of the step: [lo, hi)
        while (lo < (int)recs.size() && recs[(size_t)lo].step < s) lo++;
        for (hi = lo; hi < (int)recs.size() && recs[(size_t)hi].step == s; hi++) {}
        if (lo == hi) return false;
        const bool start_known = s == 0 || (lo > 0 && recs[(size_t)lo - 1].step == s - 1); // the end of the step before, or rest
        std::map<int, double> w; // record -> weight; -1: rest
        auto add = [&](double t, double sign) {
            const double x = t / t_end;
            int b = lo;
            while (b < hi - 1 && recs[(size_t)b].x < x - 1e-9) b++;
            const double x1 = recs[(size_t)b].x, x0 = b > lo ? recs[(size_t)b - 1].x : 0.0;
            const double c = std::fabs(x - x1) <= 1e-9 ? 1.0 : std::clamp((x - x0) / (x1 - x0), 0.0, 1.0);
            if (b == lo && c < 1.0 && !start_known) return false;
            w[b] += sign * c;
            if (c < 1.0) w[b - 1] += sign * (1.0 - c); // record lo - 1 ends the step before; -1 is rest
            return true;
        };
        if (!add(ta, -1.0) || !add(tb, 1.0)) return false;
        dq.assign((size_t)m.n_free(), 0.0);
        int last = -1;
        for (const auto &[i, c] : w) {
            if (i < 0 || c == 0.0) continue;
            const Vec &v = q(i, last);
            if (dq.size() != v.size()) dq.assign(v.size(), 0.0);
            for (size_t k = 0; k < v.size(); k++) dq[k] += c * v[k];
            last = i;
        }
        return true;
    }
};

// Does it pay to solve a coarse mesh first and start from its path (--init-du)? By what made it pay in the measurements
// (NONLINEAR.md, "Starts from a coarse path"), from the deck alone.
// A part that yields: the deck does not tell. The coarse mesh does, when it starts from the path of a still coarser one itself:
// if_followed is set where that is all that is missing.
static bool init_du_worthy(const Model &m, std::string *reason, bool *if_followed = nullptr)
{
    if (if_followed) *if_followed = false;
    auto no = [&](const std::string &why) { if (reason) *reason = why; return false; };
    if (!std::any_of(m.contacts.begin(), m.contacts.end(), [](const Model::ContactPair &c) { return c.has_friction && c.mu_fric > 0.0; }))
        return no("no contact with friction: the normal start takes few iterations already");
    auto any = [](const Vec &v) { return std::any_of(v.begin(), v.end(), [](double x) { return x != 0.0; }); };
    bool forced = false;
    for (size_t s = 0; s < m.step_data.size() && !forced; s++) {
        const Model::StepData &d = m.step_data[s];
        if (d.dynamic || d.perturbation || d.is_frequency || d.is_buckle) continue;
        forced = (s < m.F.size() && any(m.F[s])) || std::any_of(d.amp_cloads.begin(), d.amp_cloads.end(), [&](const auto &a) { return any(a.second); }) ||
                 std::any_of(d.slave_loads.begin(), d.slave_loads.end(), [](const auto &l) { return l.v != 0.0; }) ||
                 std::any_of(d.face_loads.begin(), d.face_loads.end(), [](const auto &l) { return l.p != 0.0; }) ||
                 std::any_of(d.grav_loads.begin(), d.grav_loads.end(), [](const auto &l) { return l.b[0] != 0.0 || l.b[1] != 0.0 || l.b[2] != 0.0; });
    }
    if (!forced) return no("no static step with a force: the normal start already follows prescribed displacements");
    if (m.n_nodes < 15000) return no("only " + std::to_string(m.n_nodes) + " nodes, fewer than 15000: the coarse solve costs more than it saves");
    if (m.has_plastic || std::any_of(m.materials.begin(), m.materials.end(), [](const Model::MatProps &p) { return p.has_plastic || p.law == Model::MatProps::PLASTIC; })) {
        if (if_followed) *if_followed = true;
        return no("plastic material: pays only if the coarse mesh followed the path of a still coarser one (init_du_followed in its JSON)");
    }
    if (reason) *reason = "force-loaded contact with friction, " + std::to_string(m.n_nodes) + " nodes";
    return true;
}

static int run_pass(int argc, char **argv, Job &job, HeatLoop &loop)
{
    if (!loop.pass) loop.t_start = now();
    const double t_start = loop.t_start;
    if (loop.pass) loop.share(job.from, job.to);
    fs::mem::reset_run();
    fs::mem::mark("start");
    std::string deck, frd, json, dump, write_u, write_vm, write_t, write_hfl, write_dat, write_frd, ref_u, warm_deck, backend = "cpu";
    std::string write_steps_spec = "all";
    bool write_steps_given = false;
    std::string write_modes, write_path, init_du, init_du_coarse;
    bool check_init_du = false, init_du_force = false, init_du_every = false;
    BuckleOpts bo;
    SolveOpts so;
    so.method = "pmg"; // the faster one at every size measured (128k to 10M dofs)
    so.tol = 1e-6;
    int threads = 0, spin_threads = 0;
    bool am_one = false; // --am-onesolve: an AM build in one solve (am_onesolve.hpp)
    int am_fine = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) fail("option " + a + " needs a value\n" + USAGE);
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { std::fputs(USAGE, stdout); return 0; }
        else if (a == "--method") so.method = val();
        else if (a == "--tol") so.tol = std::atof(val().c_str());
        else if (a == "--threads") threads = std::atoi(val().c_str());
        else if (a == "--am-onesolve") am_one = true;
        else if (a == "--am-fine-layers") am_fine = std::atoi(val().c_str());
        else if (a == "--frd") frd = val();
        else if (a == "--json") json = val();
        else if (a == "--write-u") write_u = val();
        else if (a == "--ref-u") ref_u = val();
        else if (a == "--write-path") write_path = val();
        else if (a == "--init-du") init_du = val();
        else if (a == "--init-du-coarse") init_du_coarse = val();
        else if (a == "--init-du-force") init_du_force = true;
        else if (a == "--init-du-every") init_du_every = true;
        else if (a == "--ladder-tol") fail("--ladder-tol needs --ladder");
        else if (a == "--check-init-du") check_init_du = true;
        else if (a == "--write-vm") write_vm = val();
        else if (a == "--write-t") write_t = val();
        else if (a == "--write-hfl") write_hfl = val();
        else if (a == "--write-steps") { write_steps_spec = val(); write_steps_given = true; }
        else if (a == "--write-dat") write_dat = val();
        else if (a == "--write-frd") write_frd = val();
        else if (a == "--write-modes") write_modes = val();
        else if (a == "--buckle-tol") bo.eig_tol = std::atof(val().c_str());
        else if (a == "--buckle-negative") bo.include_negative = true;
        else if (a == "--backend") backend = val();
        else if (a == "--bench") so.bench = std::atoi(val().c_str());
        else if (a == "--dump") dump = val();
        else if (a == "--warm-deck") warm_deck = val();
        else if (a == "--maxiter") so.maxiter = std::atoi(val().c_str());
        else if (a == "--verbose") so.verbose = true;
        else if (a == "--job") { job.read(val()); job.held_mb = fs::mem::proc().ws; deck = job.deck; bo.include_negative = true; }
        else if (a.size() > 1 && a[0] == '-') fail("unknown option " + a + "\n" + USAGE);
        else if (deck.empty()) deck = a;
        else fail("more than one deck given\n" + std::string(USAGE));
    }
    if (deck.empty()) fail(std::string("no deck given\n") + USAGE);
    if (so.method != "pmg" && so.method != "amg") fail(std::string("--method must be pmg or amg\n") + USAGE);
    if (!(so.tol > 0)) fail("--tol must be positive");
    if (backend == "ocl") fail("--backend ocl is not built yet");
    if (backend != "cpu") fail(std::string("--backend must be cpu or ocl\n") + USAGE);
    const bool threads_given = threads > 0;
    if (threads_given) omp_set_num_threads(threads);
    else if (job.threads > 0 && job.threads < omp_get_max_threads()) omp_set_num_threads(job.threads); // the rule below picks within it
    parse_write_steps_spec(write_steps_spec, 0, false); // syntax only: fail before reading the deck

    job.progress(0, "reading the model");
    double t = now();
    const bool warm = !warm_deck.empty();
    bool batch_warm = g_warm.on && !warm; // --batch, --serve: the deck's Model (and coarse space) from the warm cache
    std::string batch_note;
    std::unique_ptr<WarmSolve> last = std::move(g_warm.last); // gone after any job but a linear solve that went well
    Deck db;
    Model m_own;
    double t_read = 0, t_build = 0;
    auto thin = [&](const Deck &d) { // shell and beam elements have a solver of their own
        for (const auto &x : {std::make_pair("--frd", &frd), {"--ref-u", &ref_u}, {"--warm-deck", &warm_deck}, {"--dump", &dump}, {"--write-t", &write_t}, {"--write-hfl", &write_hfl}, {"--write-frd", &write_frd}, {"--write-path", &write_path}, {"--init-du", &init_du}, {"--init-du-coarse", &init_du_coarse}})
            if (!x.second->empty()) fail(std::string(x.first) + " is not supported with shell and beam elements");
        if (check_init_du) fail("--check-init-du is not supported with shell and beam elements");
        if (g_ladder.on) fail("--ladder is not supported with shell and beam elements");
        if (write_steps_given) fail("--write-steps is not supported with shell and beam elements");
        ThinOpts o;
        o.json = json;
        o.write_u = write_u;
        o.write_vm = write_vm;
        o.write_modes = write_modes;
        o.write_dat = write_dat;
        o.negative = bo.include_negative;
        o.set_threads = !threads_given;
        o.t_read = now() - t;
        o.last = !g_stay && !std::getenv("FS_EXIT_CLEAN");
        solve_thin(d, job, o);
        return exit_done(0);
    };
    // Small models: every parallel region costs 40 to 65 us to start, more with more threads, and there are a few
    // dozen regions per iteration. One thread plus one per 8000 dofs (21.5k and 28k dofs: 3 or 4 threads
    // run 11 to 13 % under 7; 5 is slower again; 120k dofs and up keep all 16);
    // --threads overrides, OMP_NUM_THREADS and the job's threads are limits for OpenMP and the team alike,
    // FS_THREAD_DOF sets the dofs per thread (with no offset).
    // Nonlinear models: most of the time goes into the elements, the contact and new matrices, large pieces of work in every
    // increment. They get at least 6 (5k to 29k dofs, 10 models: 6 threads were the quickest or within 5 % of it).
    auto thread_rule = [&](const int n_dof_eff, bool nonlinear) { // once: the spinning threads are started here
        if (!threads_given) {
            const int most = omp_get_max_threads();
            const char *td = std::getenv("FS_THREAD_DOF");
            const int per = td ? std::max(1, std::atoi(td)) : 8000;
            const int want = td ? std::max(1, n_dof_eff / per) : std::max(nonlinear ? 6 : 1, 1 + n_dof_eff / per);
            if (want < most) omp_set_num_threads(want);
            // Under FS_SPIN_DOF dofs (default 60000) a team of FS_SPIN spinning threads (default 4, 0 =
            // off = the rule above alone) runs the fine apply's element ranges (spin.hpp) and the CG's OpenMP loops run
            // on 1 thread (solve.cpp): this libgomp sleeps at every region end, OMP_WAIT_POLICY changes nothing.
            // Larger models: FS_SPIN_BIG threads, by default all up to 12. On 4 cores, 435k dofs: 2 to 11 % under OpenMP alone,
            // 16 % with two other programs running; a team of 3 is 11 % over it, because the CG then has only those 3.
            const char *sd = std::getenv("FS_SPIN_DOF"), *sp = std::getenv("FS_SPIN"), *spb = std::getenv("FS_SPIN_BIG");
            if (!td) {
                const int sdof = sd ? std::atoi(sd) : 60000;
                int ns = 0;
                if (n_dof_eff < sdof) ns = sp ? std::atoi(sp) : std::min(4, 1 + n_dof_eff / 3000);
                else ns = spb ? std::atoi(spb) : 12;
                ns = std::min(ns, most);
                if (ns > 1) { fsspin::start(ns); spin_threads = ns; }
            }
        }
    };
    std::unique_ptr<StaticResults> res; // the fields the app asks for
    std::vector<HeatState> heat;        // of a run with temperatures and stresses
    std::vector<StaticResults::Slot> heat_slots;
    double t_heat = 0;
    Deck fresh; // a deck the warm cache read and handed back: shells and beams, coupled temperature-displacement
    int wm = 1;
    if (batch_warm) {
        wm = warm_model(deck, t_read, t_build, batch_note, fresh, last);
        if (wm != 1 || g_warm.m->needs_general_solver() || g_warm.m->is_thermal || g_warm.m->has_frequency || g_warm.m->has_buckle) last.reset(); // its memory is for this job
        if (so.verbose) std::fprintf(stderr, "warm cache: %s\n", batch_note.c_str());
        if (wm == 0) return thin(fresh);
        if (wm == 2) batch_warm = false, batch_note.clear(); // solved as a single run would
    }
    if (!batch_warm) {
        Deck d;
        if (wm == 2) d = std::move(fresh);
        else {
            fs::mem::Scope ms("deck");
            d = read_deck(deck); // --warm-deck: design B's deck is read after A's solve, so it is not alive with it
        }
        if (d.thin()) return thin(d);
        if (gpu_plan) gpu_plan(d);
        if (wm != 2) t_read = now() - t;
        fs::mem::mark("read");
        t = now();
        if (std::any_of(d.step_opts.begin(), d.step_opts.end(), [](const auto &x) { return x.coupled; })) {
            if (warm) fail("--warm-deck is only supported on the linear structural fast path");
            const Model mh = build_model(heat_deck(d));
            if (job.on) res = std::make_unique<StaticResults>(job, mh, true);
            thread_rule(3 * mh.n_nodes, true);
            job.model = true;
            ThermalSolveOpts tho = heat_opts(so, backend == "ocl");
            ThermalSolveOut tout;
            tho.links = loop.used();
            // With contacts that open and close, the stresses are needed between the result times too: they say when
            heat = solve_heat(mh, tho, res.get(), true, follows_path(d) || loop.pass > 0, [&](double x) { job.progress(5 + (int)(5 * x), "temperatures"); }, &tout);
            loop.begin(mh, heat, tout.gap_area);
            if (loop.on()) loop.share(job.from, job.to);
            d = stress_deck(std::move(d), heat);
            if (gpu_plan) gpu_plan(d);
            if (res) heat_slots = slots(heat, mh);
            job.model = false; // the solver of the stresses still has to accept the model
            t_heat = now() - t;
            t = now();
        }
        {
            fs::mem::Scope ms("model");
            const bool device = mfop_skip_pack(), series = !job.factors.empty();
            if (series) set_mfop_skip_pack(false); // a series scales the host's Gauss weights and takes its energies from them
            m_own = build_model(d); // turns it off by itself for natural frequencies, and it stays off for them
            if (series) set_mfop_skip_pack(device);
        }
        if (!heat.empty()) {
            set_temperatures(m_own, heat);
            if (res) res->go_on(m_own, std::move(heat_slots));
        }
        t_build = now() - t;
    }
    const Model &m = batch_warm ? *g_warm.m : m_own;
    if (init_du_force && init_du.empty()) fail("--init-du-force needs --init-du");
    if (init_du_every && init_du.empty() && !g_ladder.on) fail("--init-du-every needs --init-du or --ladder");
    if (!init_du_coarse.empty() && init_du.empty()) fail("--init-du-coarse needs --init-du");
    if (g_ladder.on && !init_du.empty()) fail("--ladder and --init-du do not go together");
    const bool ladder_keeps = g_ladder.on && !g_ladder.last; // the path of this deck goes to the next one
    const bool have_du = !init_du.empty() || g_ladder.from;
    if (check_init_du) {
        std::string why;
        bool if_followed = false;
        const bool yes = init_du_worthy(m, &why, &if_followed);
        const std::string j = std::string("{\"init_du_worthy\": ") + (yes ? "true" : "false") + ", \"init_du_if_followed\": " + (if_followed ? "true" : "false") + ", \"reason\": \"" + why + "\"}\n";
        std::fputs(j.c_str(), stdout);
        if (!json.empty()) write_bin(json, j.data(), j.size());
        return exit_done(0);
    }
    if ((!write_path.empty() || !init_du.empty() || g_ladder.on) && (m.is_thermal || m.has_frequency || m.has_buckle || !m.needs_general_solver()))
        fail("--write-path, --init-du and --ladder are for nonlinear static steps only");
    if (!job.factors.empty() && g_stay) refuse("a series with stiffness factors needs a process of its own"); // it reads stdin itself
    if (!job.factors.empty() && (m.needs_general_solver() || !m.single_material || !m.base.empty() || m.has_frequency || m.has_buckle || m.is_thermal)) refuse("a series with stiffness factors takes static steps, one linear elastic material, tet10 elements and nodal loads");
    if (job.on && job.factors.empty() && !res) res = std::make_unique<StaticResults>(job, m); // a series writes its own
    const bool preloaded_modes = m.has_frequency && (has_modal_preload(m) || m.has_aniso || m.has_law); // these materials: only there
    job.model = !res || m.has_buckle || m.is_thermal || (m.has_frequency ? !preloaded_modes : !m.needs_general_solver()); // the general solver still has to accept the model
    job.progress(10, "solving");
    auto jopen = [&]() { return batch_note.empty() ? std::string("{\n") : "{\n \"batch\": \"" + batch_note + "\",\n"; };
    t = now() - t_build; // t_model below: the model build plus the thread rule
    if (heat.empty())
        thread_rule(m.is_thermal ? m.n_free_thermal() : m.n_free(),
                    !m.is_thermal && !m.has_frequency && !m.has_buckle && (m.has_contact || m.has_plastic || m.has_hyperelastic || m.has_nlgeom));
    threads = std::max(omp_get_max_threads(), spin_threads);
    const double t_model = now() - t;
    fs::mem::mark("setup");
    { // the step numbers of --write-steps against the deck, before any solve
        const size_t ns_deck = m.is_thermal ? m.thermal_steps.size() : m.needs_general_solver() ? std::max<size_t>(1, m.step_data.size()) : m.F.size();
        parse_write_steps_spec(write_steps_spec, ns_deck, true);
    }
    auto deck_order = [&](const Vec &v) { // 3 values per node, solver order -> deck order
        Vec o(v.size());
        for (int k = 0; k < m.n_nodes; k++)
            for (int i = 0; i < 3; i++) o[3 * (size_t)m.deck_pos[k] + i] = v[3 * (size_t)k + i];
        return o;
    };

    auto write_shapes = [&](const std::string &path, const std::vector<Vec> &shapes) {
        std::ofstream f(path, std::ios::binary);
        if (!f) fail("cannot write " + path);
        for (const Vec &v : shapes) {
            Vec o = deck_order(v);
            f.write((const char *)o.data(), (std::streamsize)(o.size() * sizeof(double)));
        }
    };

    double t_write = 0;
    if (!dump.empty()) {
        t = now();
        Vec xd = deck_order(m.X);
        write_bin(dump + "/coords.f64", xd.data(), xd.size() * sizeof(double));
        std::vector<int32_t> t32(m.tets.size());
        for (size_t i = 0; i < t32.size(); i++) t32[i] = m.deck_pos[m.tets[i]];
        write_bin(dump + "/tets.i32", t32.data(), t32.size() * sizeof(int32_t));
        std::string s = "{\"n_nodes\": " + std::to_string(m.n_nodes) + ", \"n_elems\": " + std::to_string(m.n_elems) + ", \"E\": " + jnum(m.E) + ", \"nu\": " + jnum(m.nu) +
                        ", \"n_dof\": " + std::to_string(m.n_free()) + ", \"n_rigid_slaves\": " + std::to_string(m.slaves.size()) + ", \"n_equations\": " + std::to_string(m.C.size()) +
                        ", \"n_steps\": " + std::to_string(m.F.size()) + "}\n";
        write_bin(dump + "/meta.json", s.data(), s.size());
        t_write += now() - t;
    }

    if (m.is_thermal) {
        if (warm) fail("--warm-deck is only supported on the linear structural fast path");
        if (res) { // the app's run: the result file has it all
            solve_heat(m, heat_opts(so, backend == "ocl"), res.get(), false, false, [&](double x) { job.progress(10 + (int)(85 * x), "temperatures"); });
            res->close();
            return exit_done(0);
        }
        ThermalSolveOpts tho = heat_opts(so, backend == "ocl");
        fs::mem::Scope ms_th("thermal");
        // Stream the per-step output from the solver's step end (ThermalSolveOpts::on_step_end): one step's T and
        // HFL live at a time (flat in the step count).
        const size_t ns = m.thermal_steps.size();
        const std::vector<size_t> selected_steps = parse_write_steps_spec(write_steps_spec, ns, true);
        std::vector<char> write_step(ns, 0);
        for (size_t s : selected_steps) write_step[s] = 1; // sorted and unique: streamed in step order
        t = now();
        std::ofstream f_t, f_hfl;
        if (!write_t.empty()) {
            f_t.open(write_t, std::ios::binary);
            if (!f_t) fail("cannot write " + write_t);
        }
        if (!write_hfl.empty()) {
            f_hfl.open(write_hfl, std::ios::binary);
            if (!f_hfl) fail("cannot write " + write_hfl);
        }
        t_write += now() - t;

        std::vector<char> in_elem((size_t)m.n_nodes, 0);
        for (int v : m.tets) in_elem[(size_t)v] = 1;
        Vec T_min(ns, 0.0), T_max(ns, 0.0), hfl_peak(ns, 0.0);

        const bool cmp = !frd.empty();
        Vec T_err_abs(ns, 0.0), T_err_rel(ns, 0.0), hfl_err_rel(ns, 0.0), hfl_ccx(ns, 0.0), hfl_peak_err(ns, 0.0);
        bool has_frd_flux = false;
        std::vector<FrdStep> fr;
        std::vector<size_t> fr_idx;
        if (cmp) {
            fr = read_frd(frd);
            if (fr.size() < ns) fail(frd + ": " + std::to_string(fr.size()) + " result steps, the deck has " + std::to_string(ns));
            Vec ends;
            for (const auto &st : m.thermal_steps) ends.push_back(st.t0 + (st.t_end > 0.0 ? st.t_end : 1.0));
            fr_idx = frd_steps(fr, ends, ns);
        }

        Vec o_t((size_t)m.n_nodes);
        auto post_step = [&](size_t s, const Vec &T_s, const Vec &hfl_s) {
            fs::mem::Scope ms_po("output");
            t = now();
            if (f_t.is_open() && write_step[s]) {
                for (int k = 0; k < m.n_nodes; k++) o_t[(size_t)m.deck_pos[k]] = T_s[(size_t)k];
                f_t.write((const char *)o_t.data(), (std::streamsize)(o_t.size() * sizeof(double)));
            }
            if (f_hfl.is_open() && write_step[s]) {
                Vec o = deck_order(hfl_s);
                f_hfl.write((const char *)o.data(), (std::streamsize)(o.size() * sizeof(double)));
            }
            t_write += now() - t;

            double lo_t = 1e300, hi_t = -1e300, hp = 0.0;
            for (int k = 0; k < m.n_nodes; k++) {
                if (!in_elem[(size_t)k]) continue;
                const double tv = T_s[(size_t)k];
                lo_t = std::min(lo_t, tv);
                hi_t = std::max(hi_t, tv);
                const double *q = &hfl_s[3 * (size_t)k];
                hp = std::max(hp, std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]));
            }
            T_min[s] = (lo_t < 1e299) ? lo_t : 0.0;
            T_max[s] = (hi_t > -1e299) ? hi_t : 0.0;
            hfl_peak[s] = hp;

            if (cmp) {
                const FrdStep &f = fr[fr_idx[s]];
                double dmax = 0.0, tlo = 1e300, thi = -1e300, tabs = 0.0;
                for (size_t k = 0; k < f.temp_id.size(); k++) {
                    const int64_t id = f.temp_id[k];
                    if (id < 0 || id >= (int64_t)m.ix.size() || m.ix[id] < 0) fail(frd + ": node " + std::to_string(id) + " is not in the deck");
                    const double tc = f.temp[k];
                    const double tf = T_s[(size_t)m.ix[id]];
                    dmax = std::max(dmax, std::fabs(tf - tc));
                    tlo = std::min(tlo, tc);
                    thi = std::max(thi, tc);
                    tabs = std::max(tabs, std::fabs(tc));
                }
                const double tscale = std::max({(thi > tlo ? thi - tlo : 0.0), tabs, 1.0});
                T_err_abs[s] = dmax;
                T_err_rel[s] = dmax / tscale;
                if (!f.flux_id.empty()) {
                    has_frd_flux = true;
                    double qdmax = 0.0, qcmax = 0.0, qpc = 0.0, qpf = 0.0;
                    for (size_t k = 0; k < f.flux_id.size(); k++) {
                        const int64_t id = f.flux_id[k];
                        if (id < 0 || id >= (int64_t)m.ix.size() || m.ix[id] < 0) fail(frd + ": node " + std::to_string(id) + " is not in the deck");
                        const double *qf = &hfl_s[3 * (size_t)m.ix[id]];
                        const double *qc = &f.flux[3 * k];
                        for (int i = 0; i < 3; i++) {
                            qdmax = std::max(qdmax, std::fabs(qf[i] - qc[i]));
                            qcmax = std::max(qcmax, std::fabs(qc[i]));
                        }
                        qpc = std::max(qpc, std::sqrt(qc[0] * qc[0] + qc[1] * qc[1] + qc[2] * qc[2]));
                        qpf = std::max(qpf, std::sqrt(qf[0] * qf[0] + qf[1] * qf[1] + qf[2] * qf[2]));
                    }
                    hfl_err_rel[s] = qdmax / std::max(qcmax, 1e-30);
                    hfl_ccx[s] = qpc;
                    hfl_peak_err[s] = qpc > 0.0 ? std::fabs(qpf / qpc - 1.0) : 0.0;
                }
            }
        };
        tho.on_step_end = [&](int s, const Vec &T_s, const Vec &hfl_s) { if (s >= 0 && (size_t)s < ns) post_step((size_t)s, T_s, hfl_s); };
        tho.keep_steps = false;
        tho.free_geometry = !batch_warm; // m is this run's own Model: only the thermal problem reads its jinv
        ThermalSolveOut tr = solve_thermal(m, tho);
        fs::mem::mark("solve");
        ms_th.set("output");
        if (so.verbose && !tr.precond_info.empty()) std::fputs(tr.precond_info.c_str(), stderr);
        t = now();
        if (f_t.is_open()) f_t.close();
        if (f_hfl.is_open()) f_hfl.close();
        t_write += now() - t;

        double rel_res = 0.0, max_terr_abs = 0.0, max_terr_rel = 0.0, max_qerr = 0.0, max_qperr = 0.0;
        double all_tmin = ns ? T_min[0] : 0.0, all_tmax = ns ? T_max[0] : 0.0, all_hfl = 0.0, all_hfl_ccx = 0.0;
        for (size_t s = 0; s < ns; s++) {
            rel_res = std::max(rel_res, tr.rel_res[s]);
            max_terr_abs = std::max(max_terr_abs, T_err_abs[s]);
            max_terr_rel = std::max(max_terr_rel, T_err_rel[s]);
            max_qerr = std::max(max_qerr, hfl_err_rel[s]);
            max_qperr = std::max(max_qperr, hfl_peak_err[s]);
            all_tmin = std::min(all_tmin, T_min[s]);
            all_tmax = std::max(all_tmax, T_max[s]);
            all_hfl = std::max(all_hfl, hfl_peak[s]);
            all_hfl_ccx = std::max(all_hfl_ccx, hfl_ccx[s]);
        }
        const double t_th_setup = t_model + tr.t_precond;
        const double t_th_solve = tr.t_residual + tr.t_tangent + tr.t_krylov;
        std::string j = jopen();
        j += " \"n_nodes\": " + std::to_string(m.n_nodes) + ",\n \"n_elems\": " + std::to_string(m.n_elems) + ",\n \"n_dof\": " + std::to_string(m.n_free_thermal()) + ",\n";
        j += " \"physics\": \"thermal\",\n \"steady_state\": " + std::string(tr.all_steady ? "true" : "false") + ",\n";
        j += " \"nonlinear\": " + std::string(tr.any_nonlinear ? "true" : "false") + ",\n";
        j += " \"method\": \"pmg\",\n \"backend\": \"" + backend + "\",\n \"threads\": " + std::to_string(threads) + ",\n";
        j += " \"tol\": " + jnum(so.tol) + ",\n \"n_steps\": " + std::to_string(ns) + ",\n";
        j += " \"increments\": " + std::to_string(tr.total_incs) + ",\n \"increments_per_step\": " + jarr(tr.incs_per_step, jint) + ",\n";
        j += " \"cutbacks\": " + std::to_string(tr.total_cutbacks) + ",\n \"cutbacks_per_step\": " + jarr(tr.cutbacks_per_step, jint) + ",\n";
        j += " \"newton_iters\": " + std::to_string(tr.total_newton) + ",\n \"newton_per_step\": " + jarr(tr.newton_per_step, jint) + ",\n";
        j += " \"iters\": " + std::to_string(tr.total_krylov) + ",\n \"iters_per_step\": " + jarr(tr.krylov_per_step, jint) + ",\n";
        j += " \"precond_builds\": " + std::to_string(tr.precond_builds) + ",\n \"precond_refreshes\": " + std::to_string(tr.precond_refreshes) + ",\n \"precond_rebuilds\": " + std::to_string(tr.precond_rebuilds) + ",\n";
        j += " \"rel_res\": " + jnum(rel_res) + ",\n";
        j += " \"t_read\": " + jnum(t_read) + ",\n \"t_model\": " + jnum(t_model) + ",\n \"t_setup\": " + jnum(t_th_setup) + ",\n \"t_solve\": " + jnum(t_th_solve) + ",\n";
        j += " \"t_residual\": " + jnum(tr.t_residual) + ",\n \"t_tangent\": " + jnum(tr.t_tangent) + ",\n \"t_precond\": " + jnum(tr.t_precond) + ",\n \"t_krylov\": " + jnum(tr.t_krylov) + ",\n";
        j += " \"t_hfl\": " + jnum(tr.t_hfl) + ",\n \"t_write\": " + jnum(t_write) + ",\n \"t_total\": " + jnum(now() - t_start) + ",\n";
        j += " \"peak_rss_mb\": " + jnum(fs::mem::proc().peak_ws) + ",\n";
        j += " " + mem_json() + ",\n";
        j += " \"T_min\": " + jnum(all_tmin) + ",\n \"T_max\": " + jnum(all_tmax) + ",\n";
        j += " \"T_min_per_step\": " + jarr(T_min, jnum) + ",\n \"T_max_per_step\": " + jarr(T_max, jnum) + ",\n";
        j += " \"hfl_peak\": " + jnum(all_hfl) + ",\n \"hfl_peak_per_step\": " + jarr(hfl_peak, jnum);
        if (cmp) {
            j += ",\n \"T_err_abs\": " + jnum(max_terr_abs) + ",\n \"T_err_rel\": " + jnum(max_terr_rel) + ",\n";
            j += " \"T_err_rel_per_step\": " + jarr(T_err_rel, jnum);
            if (has_frd_flux) {
                j += ",\n \"hfl_err_rel\": " + jnum(max_qerr) + ",\n \"hfl_peak_ccx\": " + jnum(all_hfl_ccx) + ",\n \"hfl_peak_err_rel\": " + jnum(max_qperr);
            }
        }
        j += "\n}\n";
        std::fputs(j.c_str(), stdout);
        if (!json.empty()) write_bin(json, j.data(), j.size());
        return exit_done(0);
    }

    StaticResults::Fields X;
    auto preload_step = [&](NlSolidProblem &prob, int s, const Vec &q_s) { // a step before the modes or the buckling
        if (!res) return;
        prob.expand_step(q_s, X.u);
        if (res->stress()) {
            NlSolidProblem::Points p;
            p.nodes = res->judged();
            prob.compute_nodal_stress(q_s, X.stress, &p);
            X.judged_stress.swap(p.stress);
            X.judged_plastic.swap(p.strain);
        }
        if (res->forces()) prob.nodal_forces(q_s, X.f);
        if (res->contact()) prob.contact_values(q_s, X.contact);
        if (res->strain()) prob.compute_nodal_strain(q_s, X.strain);
        res->step(s + 1, X);
        job.progress(10 + (int)(60 * (s + 1) / m.step_data.size()), "solving");
    };
    Model mb;       // design B (--warm-deck); declared before keep: keep's operators refer to the models
    WarmKeep keep;
    if (m.has_frequency) {
        if (warm) fail("--warm-deck is not supported for *FREQUENCY modal decks");
        ModalOpts mo;
        mo.tol = so.tol;
        mo.maxiter = std::min(so.maxiter, 500);
        mo.method = so.method;
        mo.verbose = so.verbose;
        mo.shapes = true;
        mo.device = backend == "ocl";
        mo.free_geometry = !batch_warm; // m is this run's own Model: nothing reads its jinv after the modal setup
        fs::mem::Scope ms_mo("modal");
        ModalOut mr;
        std::unique_ptr<NlSolidProblem> state; // of the preload, which the stress of the modes needs
        if (preloaded_modes) {
            state = std::make_unique<NlSolidProblem>(m);
            NlSolidProblem &prob = *state;
            prob.set_keep_stress_snapshots(false);
            job.model = true;
            mr = solve_modal_preloaded(prob, mo, [&](int s, const Vec &q_s) { preload_step(prob, s, q_s); });
        } else {
            mr = solve_modal(m, mo);
        }
        fs::mem::mark("solve");
        ms_mo.set("output");
        if (so.verbose && !mr.info.empty()) std::fputs(mr.info.c_str(), stderr);

        t = now();
        if (res) {
            if (mr.n_converged < mr.nev_requested) fail("only " + std::to_string(mr.n_converged) + " of " + std::to_string(mr.nev_requested) + " modes converged: ask for fewer modes, or mesh the part again without very thin or flat elements");
            size_t s = 0;
            while (s + 1 < m.step_data.size() && !m.step_data[s].is_frequency) s++;
            // Anisotropic and rubber elements about a preload take their stress from the problem itself
            const bool own = state && std::any_of(m.materials.begin(), m.materials.end(), [](const Model::MatProps &p) {
                return !p.elastic.empty() || p.is_hyperelastic; });
            ModalStress plain(m, mr.modes_u, state ? &mr.u_base : nullptr);
            res->modes((int)s + 1, mr, [&](size_t k, Vec &S) {
                if (own) swing_stress(*state, mr.u_base, mr.modes_u[k], S);
                else plain.get(k, S);
            });
            res->close();
        }
        if (!write_dat.empty()) write_modal_dat(write_dat, mr);
        if (!write_frd.empty()) write_modal_frd(write_frd, m, mr);
        if (!write_u.empty()) write_shapes(write_u, mr.modes_u);
        t_write += now() - t;

        auto jarr6 = [&](const std::array<double, 6> &a) {
            std::string s = "[";
            for (int i = 0; i < 6; i++) s += (i ? ", " : "") + jnum(a[i]);
            return s + "]";
        };
        std::string j = "{\n";
        j += " \"n_nodes\": " + std::to_string(m.n_nodes) + ",\n \"n_elems\": " + std::to_string(m.n_elems) + ",\n \"n_dof\": " + std::to_string(mr.n_dof) + ",\n";
        j += " \"analysis\": \"modal\",\n \"method\": \"" + so.method + "\",\n \"threads\": " + std::to_string(threads) + ",\n";
        j += " \"tol\": " + jnum(so.tol) + ",\n \"nev\": " + std::to_string(mr.nev_requested) + ",\n \"n_converged\": " + std::to_string(mr.n_converged) + ",\n";
        j += " \"iters\": " + std::to_string(mr.iters) + ",\n \"shift\": " + jnum(mr.shift) + ",\n";
        j += " \"way\": \"" + mr.way + "\",\n \"fallback\": \"" + mr.fallback + "\",\n";
        j += " \"eigenvalues\": " + jarr(mr.eigenvalues, jnum) + ",\n";
        j += " \"freq_rad\": " + jarr(mr.freq_rad, jnum) + ",\n";
        j += " \"freq_hz\": " + jarr(mr.freq_hz, jnum) + ",\n";
        j += " \"rel_res\": " + jarr(mr.rel_res, jnum) + ",\n";
        j += " \"participation_factors\": " + jarr(mr.participation_factors, jarr6) + ",\n";
        j += " \"effective_mass\": " + jarr(mr.effective_mass, jarr6) + ",\n";
        j += " \"total_effective_mass\": " + jarr6(mr.total_effective_mass) + ",\n";
        j += " \"t_read\": " + jnum(t_read) + ",\n \"t_model\": " + jnum(t_model) + ",\n \"t_setup\": " + jnum(mr.t_setup) + ",\n";
        j += " \"t_solve\": " + jnum(mr.t_solve + mr.t_post) + ",\n \"t_write\": " + jnum(t_write) + ",\n \"t_total\": " + jnum(now() - t_start) + ",\n";
        j += " \"peak_rss_mb\": " + jnum(fs::mem::proc().peak_ws) + ",\n " + mem_json() + "\n}\n";
        std::fputs(j.c_str(), stdout);
        if (!json.empty()) write_bin(json, j.data(), j.size());
        return exit_done(0);
    }
    if (m.has_buckle) {
        if (warm) fail("--warm-deck is not supported with *BUCKLE");
        bo.verbose = so.verbose;
        bo.device = backend == "ocl";
        fs::mem::Scope ms_bu("buckle");
        bo.free_geometry = !batch_warm; // m is this run's own Model: nothing reads its jinv after K_G is built
        if (res) bo.on_step = preload_step;
        BuckleOut br = solve_buckle(m, so, bo);
        if (job.on && br.pressure_turns) std::printf("@note pressure_turns\n");
        if (job.on && br.pressure_unclear) std::printf("@note pressure_turns_unclear\n");
        fs::mem::mark("solve");
        ms_bu.set("output");
        if (so.verbose && !br.precond_info.empty()) std::fputs(br.precond_info.c_str(), stderr);

        t = now();
        if (!write_u.empty() && !br.u_preload.empty()) {
            Vec o = deck_order(br.u_preload);
            write_bin(write_u, o.data(), o.size() * sizeof(double));
        }
        if (!write_vm.empty() && !br.s_preload.empty()) {
            Vec o((size_t)m.n_nodes);
            for (int k = 0; k < m.n_nodes; k++) o[m.deck_pos[k]] = mises(&br.s_preload[6 * (size_t)k]);
            write_bin(write_vm, o.data(), o.size() * sizeof(double));
        }
        if (!write_modes.empty()) write_shapes(write_modes, br.modes_u);
        if (res) {
            size_t s = 0;
            while (s + 1 < m.step_data.size() && !m.step_data[s].is_buckle) s++;
            res->buckling((int)s + 1, br);
            res->close();
        }
        if (!write_dat.empty()) write_buckle_dat(write_dat, br);
        if (!write_frd.empty()) write_buckle_frd(write_frd, m, br);
        t_write += now() - t;

        std::vector<char> in_elem((size_t)m.n_nodes, 0);
        for (int v : m.tets) in_elem[(size_t)v] = 1;
        double u_max_pre = 0.0, vm_peak_pre = 0.0;
        for (int k = 0; k < m.n_nodes; k++) {
            if (!in_elem[(size_t)k]) continue;
            if (!br.u_preload.empty())
                for (int i = 0; i < 3; i++) u_max_pre = std::max(u_max_pre, std::fabs(br.u_preload[3 * (size_t)k + i]));
            if (!br.s_preload.empty())
                vm_peak_pre = std::max(vm_peak_pre, mises(&br.s_preload[6 * (size_t)k]));
        }
        const double t_b_setup = t_model + br.t_setup;
        const double t_b_solve = br.t_preload + br.t_kg_build + br.t_coarse_eig + br.t_fine_eig;
        std::string j = "{\n";
        j += " \"n_nodes\": " + std::to_string(m.n_nodes) + ",\n \"n_elems\": " + std::to_string(m.n_elems) + ",\n \"n_dof\": " + std::to_string(m.n_free()) + ",\n";
        j += " \"method\": \"" + so.method + "\",\n \"backend\": \"" + backend + "\",\n \"threads\": " + std::to_string(threads) + ",\n";
        j += " \"buckle\": true,\n \"tol\": " + jnum(so.tol) + ",\n \"eig_tol\": " + jnum(bo.eig_tol) + ",\n";
        j += " \"equations\": \"" + br.equations + "\",\n";
        j += " \"n_modes_requested\": " + std::to_string(br.nev_requested) + ",\n \"n_modes\": " + std::to_string(br.factors.size()) + ",\n";
        j += " \"pure_tension\": " + std::string(br.pure_tension ? "true" : "false") + ",\n";
        if (br.pressure_turns) j += " \"pressure_turns\": true,\n";
        if (br.pressure_unclear) j += " \"pressure_turns_unclear\": true,\n";
        j += " \"buckling_factors\": " + jarr(br.factors, jnum) + ",\n";
        j += " \"mode_residuals\": " + jarr(br.mode_res, jnum) + ",\n";
        j += " \"preload_iters\": " + std::to_string(br.preload_iters) + ",\n \"preload_rel_res\": " + jnum(br.preload_rel_res) + ",\n";
        j += " \"coarse_iters\": " + std::to_string(br.coarse_iters) + ",\n \"fine_iters\": " + std::to_string(br.fine_iters) + ",\n";
        j += " \"u_max_preload\": " + jnum(u_max_pre) + ",\n \"vm_peak_preload\": " + jnum(vm_peak_pre) + ",\n";
        j += " \"t_read\": " + jnum(t_read) + ",\n \"t_model\": " + jnum(t_model) + ",\n";
        j += " \"t_setup\": " + jnum(t_b_setup) + ",\n \"t_preload\": " + jnum(br.t_preload) + ",\n";
        j += " \"t_kg_build\": " + jnum(br.t_kg_build) + ",\n \"t_coarse_eig\": " + jnum(br.t_coarse_eig) + ",\n \"t_fine_eig\": " + jnum(br.t_fine_eig) + ",\n";
        j += " \"t_solve\": " + jnum(t_b_solve) + ",\n \"t_write\": " + jnum(t_write) + ",\n \"t_total\": " + jnum(now() - t_start) + ",\n";
        j += " \"peak_rss_mb\": " + jnum(fs::mem::proc().peak_ws) + ",\n " + mem_json() + "\n}\n";
        std::fputs(j.c_str(), stdout);
        if (!json.empty()) write_bin(json, j.data(), j.size());
        return exit_done(0);
    }
    if (warm && !m.single_material) fail("--warm-deck is only supported on the linear single-material fast path");
#ifdef FS_HAS_NONLINEAR
    if (m.needs_general_solver()) {
        if (warm) fail("--warm-deck is only supported on the linear single-material fast path");
        // build_model leaves a zero step load empty on this path (the nonlinear solver reads it as no load)
        fs::mem::Scope ms_nlp("nl_problem");
        NlSolidProblem prob(m);
        job.model = true;
        prob.eliminate_ties();
        NlSolveOpts nlo;
        nlo.tol_f = so.tol;
        nlo.tol_u = std::max(10.0 * so.tol, 1e-6);
        nlo.max_krylov = std::min(so.maxiter, 1000);
        nlo.verbose = so.verbose;
        nlo.am_onesolve = am_one;
        nlo.am_fine_layers = am_fine;
        nlo.balance = so.balance;
        if (job.memory_gb > 0) nlo.memory_left = [&job] { return (1024.0 * job.memory_gb - (fs::mem::proc().ws - job.held_mb)) * 1048576.0; };
        double t_co = 0;
        if (batch_warm) { // the tet4 coarse space of the deck, built once per deck
            if (!g_warm.co) {
                const double tc = now();
                g_warm.co = std::make_unique<Coarse>(build_coarse(m));
                t_co = now() - tc;
                batch_note += " coarse=built";
            } else {
                batch_note += " coarse=hit";
            }
            nlo.coarse = g_warm.co.get();
        }
        fs::mem::Scope ms_nl("nonlinear");
        // Stream the per-step post-processing from the solver's step end (NlSolveOpts::on_step_end): one step's
        // U and S live at a time and no per-step q or Gauss-point stress snapshot is kept (flat in the step count).
        const size_t ns = std::max<size_t>(1, m.step_data.size());
        StaticResults::Fields X;
        Vec &U_s = X.u, &S_s = X.stress;
        Vec vm_peak(ns, 0.0), u_max(ns, 0.0);
        double t_expand = 0, t_stress = 0;
        // Everything the result file wants of the state the problem is in, U_s and S_s excepted; one record.
        auto write_state = [&](size_t s, const Vec &q, int index, double time) {
            if (res->forces()) prob.nodal_forces(q, X.f);
            if (res->strain()) prob.compute_nodal_strain(q, X.strain);
            if (res->eq_plastic()) prob.compute_nodal_plastic_strain(X.eq_plastic);
            if (res->velocity() && index > 0) X.velocity = *prob.velocity();
            if (res->contact()) prob.contact_values(q, X.contact);
            res->step((int)s + 1, X, index, time);
            X.velocity.clear();
        };

        const std::vector<size_t> selected_steps = parse_write_steps_spec(write_steps_spec, ns, true);
        // nodal stress only where it is used: a comparison needs every step, --write-vm the written steps, a run
        // that writes only displacements none, a summary-only run all steps (or the --write-steps ones)
        const bool cmp = !frd.empty() || !ref_u.empty();
        std::vector<char> need_stress(ns, 0), write_step(ns, 0);
        if (cmp || (res && res->stress()) || (!res && write_vm.empty() && write_u.empty() && !write_steps_given)) need_stress.assign(ns, 1);
        else if (!write_vm.empty() || write_u.empty())
            for (size_t s : selected_steps) need_stress[s] = 1;
        for (size_t s : selected_steps) write_step[s] = 1; // sorted and unique: streamed in step order

        Vec u_err(ns, 0.0), u_max_ccx(ns, 0.0), vm_ccx(ns, 0.0), vm_err(ns, 0.0);
        const char *ref_name = ref_u.empty() ? "ccx" : "ref";
        std::vector<char> in_elem(m.n_nodes, 0);
        for (int v : m.tets) in_elem[v] = 1;

        t = now();
        std::ofstream f_vm, f_u;
        if (!write_vm.empty()) {
            f_vm.open(write_vm, std::ios::binary);
            if (!f_vm) fail("cannot write " + write_vm);
        }
        if (!write_u.empty()) {
            f_u.open(write_u, std::ios::binary);
            if (!f_u) fail("cannot write " + write_u);
        }
        t_write += now() - t;
        std::ifstream f_ref;
        if (!ref_u.empty()) {
            f_ref.open(ref_u, std::ios::binary);
            if (!f_ref) fail("cannot read " + ref_u);
        }
        std::vector<FrdStep> fr;
        std::vector<size_t> fr_idx;
        if (ref_u.empty() && cmp) {
            fr = read_frd(frd);
            if (fr.size() < ns) fail(frd + ": " + std::to_string(fr.size()) + " result steps, the deck has " + std::to_string(ns));
            Vec ends;
            for (const auto &st : m.step_data) ends.push_back(st.t0 + (st.t_end > 0.0 ? st.t_end : 1.0));
            fr_idx = frd_steps(fr, ends, ns);
        }

        // The Gauss points of a model with *PLASTIC: the largest values of every step and body, and the fields made of them
        std::vector<NlSolidProblem::Points> top(m.bodies.empty() ? 0 : ns);
        if (!top.empty()) need_stress.assign(ns, 1);
        auto stresses = [&](size_t s, const Vec &q) {
            if (top.empty()) return prob.compute_nodal_stress(q, S_s);
            NlSolidProblem::Points p;
            p.nodes = res && res->judged();
            p.stress.swap(X.judged_stress);
            p.strain.swap(X.judged_plastic);
            prob.compute_nodal_stress(q, S_s, &p);
            p.stress.swap(X.judged_stress);
            p.strain.swap(X.judged_plastic);
            auto &o = top[s];
            if (o.vm.empty()) { o.vm = p.vm; o.pe = p.pe; return; }
            for (size_t b = 0; b < p.vm.size(); b++) { // a step over time: the largest of its result times
                if (p.vm[b].v > o.vm[b].v) o.vm[b] = p.vm[b];
                if (p.pe[b].v > o.pe[b].v) o.pe[b] = p.pe[b];
            }
        };
        auto points_json = [&] {
            const double A = 0.5854101966249685, B = 0.1381966011250105;
            auto peak = [&](const char *name, const NlSolidProblem::Points::Peak &p) {
                std::string o = std::string("\"") + name + "\": " + jnum(p.v);
                if (p.e < 0) return o;
                double x[3] = {0, 0, 0};
                const int *c = &m.tets[10 * (size_t)p.e];
                static const int EI[6] = {0, 1, 0, 0, 1, 2}, EJ[6] = {1, 2, 2, 3, 3, 3};
                for (int a = 0; a < 10; a++) {
                    auto L = [&](int i) { return i == p.g ? A : B; };
                    const double w = a < 4 ? L(a) * (2 * L(a) - 1) : 4 * L(EI[a - 4]) * L(EJ[a - 4]);
                    for (int i = 0; i < 3; i++) x[i] += w * m.X[3 * (size_t)c[a] + (size_t)i];
                }
                return o + ", \"" + name + "_element\": " + std::to_string(m.elem_id[(size_t)p.e]) + ", \"" + name + "_at\": [" + jnum(x[0]) + ", " + jnum(x[1]) + ", " + jnum(x[2]) + "]";
            };
            std::string j = " \"gauss_points_per_step\": [";
            for (size_t s = 0; s < top.size(); s++) {
                j += s ? ",\n  {" : "{";
                for (size_t b = 0; b < top[s].vm.size(); b++) j += (b ? ", \"" : "\"") + m.bodies[b] + "\": {" + peak("mises", top[s].vm[b]) + ", " + peak("plastic_strain", top[s].pe[b]) + "}";
                j += "}";
            }
            return j + "],\n";
        };
        auto free_fields = [&] { for (Vec *v : {&U_s, &S_s, &X.f, &X.strain, &X.eq_plastic, &X.judged_stress, &X.judged_plastic}) Vec().swap(*v); }; // the next solve needs the room
        Vec o_vm(m.n_nodes), o_ref(ref_u.empty() ? 0 : 3 * (size_t)m.n_nodes), ur(o_ref.size()), sr, qr;
        std::map<std::string, Vec> spring_force; // SPRINGA sets (bolts), one value per step
        auto post_step = [&](size_t s, const Vec &q_s) {
            fs::mem::Scope ms_po("output");
            t = now();
            prob.expand_step(q_s, U_s);
            t_expand += now() - t;
            for (const auto &[set, f] : springa_set_forces(m, (int)s, U_s)) {
                auto &v = spring_force[set];
                v.resize(ns, 0.0);
                v[s] = f;
            }

            // Called right after the solver's end_step(s): the problem is in its converged step-s state.
            if (loop.on()) {
                std::vector<HeatLink> links;
                prob.heat_links(&q_s, links);
                loop.touches((int)s, std::move(links));
            }
            if (need_stress[s]) {
                t = now();
                stresses(s, q_s);
                t_stress += now() - t;
            }

            t = now();
            if (res) {
                if (m.step_data.empty() || !m.step_data[s].dynamic) write_state(s, q_s, 0, 0.0);
                job.progress(10 + (int)(85 * (s + 1) / ns), "solving");
            }
            if (f_vm.is_open() && write_step[s]) {
                for (int k = 0; k < m.n_nodes; k++) o_vm[m.deck_pos[k]] = mises(&S_s[6 * (size_t)k]);
                f_vm.write((const char *)o_vm.data(), (std::streamsize)(o_vm.size() * sizeof(double)));
            }
            if (f_u.is_open() && write_step[s]) {
                Vec o = deck_order(U_s);
                f_u.write((const char *)o.data(), (std::streamsize)(o.size() * sizeof(double)));
            }
            t_write += now() - t;

            // Compare against ccx / ref-u if requested
            if (!ref_u.empty()) {
                f_ref.read((char *)o_ref.data(), (std::streamsize)(o_ref.size() * sizeof(double)));
                if ((size_t)f_ref.gcount() != o_ref.size() * sizeof(double)) fail(ref_u + ": shorter than expected");
                for (int k = 0; k < m.n_nodes; k++)
                    for (int i = 0; i < 3; i++) ur[3 * (size_t)k + i] = o_ref[3 * (size_t)m.deck_pos[k] + i];
                m.restrict(ur, qr);
                prob.compute_nodal_stress(qr, sr);
                std::tie(u_max_ccx[s], u_err[s], vm_ccx[s], vm_peak[s], vm_err[s]) = against_u(m, in_elem, U_s, S_s, ur, sr);
            } else if (cmp) {
                std::tie(u_max_ccx[s], u_err[s], vm_ccx[s], vm_peak[s], vm_err[s]) = against_frd(m, U_s, S_s, fr[fr_idx[s]], frd);
            }

            double vp = 0, um = 0;
            const bool has_s = need_stress[s] != 0;
            for (int k = 0; k < m.n_nodes; k++) {
                if (!in_elem[k]) continue;
                if (has_s) vp = std::max(vp, mises(&S_s[6 * (size_t)k]));
                for (int i = 0; i < 3; i++) um = std::max(um, std::fabs(U_s[3 * (size_t)k + i]));
            }
            if (!cmp) vm_peak[s] = vp;
            u_max[s] = um;
            if (s + 1 < ns) free_fields();
        };
        nlo.on_step_end = [&](int s, const Vec &q_s) { if (s >= 0 && (size_t)s < ns) post_step((size_t)s, q_s); };
        // A step over time writes a record at each of its result times
        int n_incs = 0, n_times = 0;
        auto is_result = [&](int s, double t_step, bool last, int inc) { // inc: its number in the step, from 1
            const auto &sd = m.step_data[(size_t)s];
            return sd.out_times.empty() ? last || inc % sd.out_freq == 0
                                        : n_times < (int)sd.out_times.size() && t_step >= sd.out_times[(size_t)n_times] - 1e-6 * sd.dt0;
        };
        nlo.wants_increment = [&](int s, double t_step, bool last) { return res && is_result(s, t_step, last, n_incs + 1); };
        nlo.on_increment = [&](int s, double t_step, bool last, const Vec &q) {
            const auto &sd = m.step_data[(size_t)s];
            n_incs++;
            const bool hit = is_result(s, t_step, last, n_incs);
            if (hit) n_times++;
            if (hit && res) {
                fs::mem::Scope ms_po("output");
                t = now();
                prob.set_result_time(t_step / sd.t_end);
                prob.expand_step(q, U_s);
                if (res->stress()) stresses((size_t)s, q);
                write_state((size_t)s, q, n_times, sd.t0 + t_step);
                free_fields();
                prob.set_result_time(1.0);
                t_write += now() - t;
                job.progress(10 + (int)(85 * (s + t_step / sd.t_end) / ns), "solving");
            }
            if (last) n_incs = n_times = 0;
        };
        // The path of the solution, increment by increment, and a known one to start from
        std::ofstream f_path;
        if (!write_path.empty()) {
            f_path.open(write_path, std::ios::binary);
            if (!f_path) fail("cannot write " + write_path);
            const int32_t h[4] = {(int32_t)m.n_nodes, (int32_t)ns, (int32_t)m.has_contact, (int32_t)m.has_plastic};
            f_path.write("FSPATH01", 8);
            f_path.write((const char *)h, sizeof h);
        }
        std::vector<char> kept_info; // --ladder: the same in memory, nodes in the order of this model
        std::vector<Vec> kept_u;
        if (!write_path.empty() || ladder_keeps)
            nlo.on_path = [&](const PathRec &p, const Vec &q) {
                const double tw = now();
                char rec[PathFile::REC], *at = rec;
                auto i4 = [&](int32_t v) { std::memcpy(at, &v, 4); at += 4; };
                auto f8 = [&](double v) { std::memcpy(at, &v, 8); at += 8; };
                const double *ft = p.contact.ft;
                i4(p.step); i4(p.inc);
                f8(p.t); f8(p.t_end); f8(p.lambda);
                i4(p.n_yielded);
                f8(p.peeq_max); f8(p.peeq_l2); f8(p.plastic_err);
                i4(p.contact.active); i4(p.contact.slip);
                f8(p.contact.fn); f8(std::sqrt(ft[0] * ft[0] + ft[1] * ft[1] + ft[2] * ft[2]));
                Vec u;
                prob.expand_step(q, u);
                if (f_path.is_open()) {
                    const Vec o = deck_order(u);
                    f_path.write(rec, sizeof rec);
                    if (!f_path.write((const char *)o.data(), (std::streamsize)(o.size() * sizeof(double)))) fail("cannot write " + write_path);
                }
                if (ladder_keeps) {
                    kept_info.insert(kept_info.end(), rec, rec + sizeof rec);
                    kept_u.push_back(std::move(u));
                }
                t_write += now() - tw;
            };
        std::unique_ptr<PathFile> path_in;
        std::string du_why;
        const bool du_worthy = init_du_worthy(m, &du_why), du_ignored = !init_du.empty() && !du_worthy && !init_du_force;
        double t_map_deck = 0, t_map_read = 0; // of the coarse path
        if (have_du && !du_ignored) {
            if (init_du_coarse.empty() && !g_ladder.from) path_in = std::make_unique<PathFile>(m, init_du);
            else {
                std::unique_ptr<CoarsePath> own;
                if (!g_ladder.from) own = std::make_unique<CoarsePath>(init_du_coarse, init_du);
                const CoarsePath &c = own ? *own : *g_ladder.from;
                path_in = std::make_unique<PathFile>(m, c);
                t_map_deck = c.t_deck, t_map_read = c.t_read;
            }
            nlo.path_du = [&](int s, double ta, double tb, double t_end, Vec &dq) { return path_in->way(s, ta, tb, t_end, dq); };
            nlo.path_knows = [&](int s, double ta, double tb, double far, double t_end) { return path_in->knows(s, ta, tb, far, t_end, init_du_every); };
            nlo.path_every = init_du_every;
        }
        nlo.keep_q = false;
        nlo.last_use = true;
        prob.set_keep_stress_snapshots(false);
        if (loop.on() && !loop.pass) {
            std::vector<HeatLink> links;
            prob.heat_links(nullptr, links);
            loop.touches(-1, std::move(links));
        }
        NlSolveOut nr = solve_nonlinear_am(prob, m, nlo);
        if (!loop.settled(m)) throw HeatAgain();
        fs::mem::mark("solve");
        ms_nl.set("output");
        nr.t_precond += t_co;
        if (so.verbose && !nr.precond_info.empty()) std::fputs(nr.precond_info.c_str(), stderr);
        if (nr.rel_res.size() != ns) fail("nonlinear solver returned " + std::to_string(nr.rel_res.size()) + " steps, the deck has " + std::to_string(ns));
        t = now();
        if (res) {
            res->increments(nr);
            res->close();
        }
        if (f_vm.is_open()) f_vm.close();
        if (f_u.is_open()) f_u.close();
        if (f_path.is_open()) f_path.close();
        t_write += now() - t;
        if (ladder_keeps) {
            t = now();
            auto c = std::make_unique<CoarsePath>();
            c->X = m.X;
            c->tets.assign(m.tets.begin(), m.tets.end());
            c->place.assign(m.deck_pos.begin(), m.deck_pos.end());
            std::vector<const double *> u;
            for (const Vec &v : kept_u) u.push_back(v.data());
            c->path = pathmap::pack_path(kept_info, u, m.n_nodes);
            c->t_read = now() - t;
            g_ladder.to = std::move(c);
        }
        size_t sp = 0;
        for (size_t s = 1; s < ns; s++)
            if ((cmp ? vm_ccx[s] : vm_peak[s]) > (cmp ? vm_ccx[sp] : vm_peak[sp])) sp = s;
        double rel_res = 0, uerr = 0, vmerr = 0;
        for (size_t s = 0; s < ns; s++) {
            rel_res = std::max(rel_res, nr.rel_res[s]);
            uerr = std::max(uerr, u_err[s]);
            vmerr = std::max(vmerr, vm_err[s]);
        }
        const double t_nl_setup = t_model + nr.t_precond;
        const double t_nl_solve = nr.t_residual + nr.t_tangent + nr.t_krylov + t_expand;
        std::string j = jopen();
        j += " \"n_nodes\": " + std::to_string(m.n_nodes) + ",\n \"n_elems\": " + std::to_string(m.n_elems) + ",\n \"n_dof\": " + std::to_string(m.n_free()) + ",\n";
        j += " \"method\": \"" + so.method + "\",\n \"backend\": \"" + backend + "\",\n \"threads\": " + std::to_string(threads) + ",\n";
        j += " \"nonlinear\": " + std::string(m.has_nlgeom || m.has_hyperelastic || m.has_plastic || m.has_law || m.has_contact ? "true" : "false") + ",\n";
        j += " \"tol\": " + jnum(so.tol) + ",\n \"n_steps\": " + std::to_string(ns) + ",\n \"equations\": \"" + nr.equations + "\",\n";
        j += " \"increments\": " + std::to_string(nr.total_incs) + ",\n \"increments_per_step\": " + jarr(nr.incs_per_step, jint) + ",\n";
        j += " \"cutbacks\": " + std::to_string(nr.total_cutbacks) + ",\n \"cutbacks_per_step\": " + jarr(nr.cutbacks_per_step, jint) + ",\n";
        if (m.has_plastic)
            j += " \"step_rejects\": " + std::to_string(nr.rejects) + ",\n \"step_rejects_early\": " + std::to_string(nr.rejects_early) +
                 ",\n \"reject_starts\": " + std::to_string(nr.reject_starts) + ",\n";
        if (m.has_plastic && m.has_contact)
            j += " \"touch_splits\": " + std::to_string(nr.touch_splits) + ",\n \"touch_false\": " + std::to_string(nr.touch_false) + ",\n";
        j += " \"newton_iters\": " + std::to_string(nr.total_newton) + ",\n \"newton_per_step\": " + jarr(nr.newton_per_step, jint) + ",\n";
        j += " \"iters\": " + std::to_string(nr.total_krylov) + ",\n \"iters_per_step\": " + jarr(nr.krylov_per_step, jint) + ",\n";
        j += " \"precond_builds\": " + std::to_string(nr.precond_builds) + ",\n \"precond_refreshes\": " + std::to_string(nr.precond_refreshes) + ",\n \"precond_rebuilds\": " + std::to_string(nr.precond_rebuilds) + ",\n";
        j += " \"rel_res\": " + jnum(rel_res) + ",\n";
        j += std::string(" \"init_du_worthy\": ") + (du_worthy ? "true" : "false") + ",\n";
        if (have_du) {
            j += std::string(" \"init_du_ignored\": ") + (du_ignored ? "true" : "false") + ",\n";
            if (du_ignored) j += " \"init_du_ignore_reason\": \"" + du_why + "\",\n";
            const bool followed = !nr.du_dropped && nr.du_dropped_steps == 0 && nr.du_rejected_div == 0 && 2 * nr.du_used_incs >= nr.total_incs && nr.du_used_incs > 0;
            j += std::string(" \"init_du_followed\": ") + (followed ? "true" : "false") + ",\n";
            j += " \"du_used_incs\": " + std::to_string(nr.du_used_incs) + ",\n \"du_rejected_res\": " + std::to_string(nr.du_rejected_res) +
                 ",\n \"du_rejected_div\": " + std::to_string(nr.du_rejected_div) + ",\n \"du_pauses\": " + std::to_string(nr.du_pauses) + ",\n \"du_dropped_steps\": " + std::to_string(nr.du_dropped_steps) + ",\n \"du_dropped\": " + (nr.du_dropped ? "true" : "false") + ",\n";
        }
        const double t_map = path_in ? t_map_read + path_in->t_search + path_in->t_apply : 0.0;
        if (path_in && path_in->mapped.n > 0) {
            j += " \"t_path_map_deck\": " + jnum(t_map_deck) + ",\n \"t_path_map_read\": " + jnum(t_map_read) + ",\n \"t_path_map_search\": " + jnum(path_in->t_search) +
                 ",\n \"t_path_map_apply\": " + jnum(path_in->t_apply) + ",\n \"t_path_map\": " + jnum(t_map) + ",\n";
        }
        if (g_ladder.on) {
            g_ladder.t_map += t_map;
            if (g_ladder.last)
                j += " \"ladder\": [" + g_ladder.levels + "],\n \"t_ladder\": " + jnum(now() - g_ladder.t_start) + ",\n \"t_ladder_path_map\": " + jnum(g_ladder.t_map) + ",\n";
        }
        if (nr.floor_res > 0) j += " \"residual_floor\": " + jnum(nr.floor_res) + ",\n"; // tol lies below it
        if (nr.open_incs > 0) j += " \"contact_open_share\": " + jnum(nr.open_res) + ",\n \"contact_open_increments\": " + std::to_string(nr.open_incs) + ",\n";
        if (!nr.friction_notes.empty()) {
            j += " \"notes\": [";
            for (const FrictionNote &f : nr.friction_notes) {
                j += std::string(&f == &nr.friction_notes[0] ? "" : ", ") + "{\"code\": \"friction_path\", \"step\": " + std::to_string(f.step) + ", \"turn\": " + jnum(f.turn) + ", \"held\": " + jnum(f.held) + "}";
                if (job.on) std::printf("@note friction_path step=%d turn=%.3f held=%.2f\n", f.step, f.turn, f.held);
            }
            j += "],\n";
        }
        j += " \"t_read\": " + jnum(t_read) + ",\n \"t_setup\": " + jnum(t_nl_setup) + ",\n \"t_solve\": " + jnum(t_nl_solve) + ",\n \"t_stress\": " + jnum(t_stress) + ",\n";
        j += " \"t_residual\": " + jnum(nr.t_residual) + ",\n \"t_tangent\": " + jnum(nr.t_tangent) + ",\n \"t_precond\": " + jnum(nr.t_precond) + ",\n \"t_krylov\": " + jnum(nr.t_krylov) + ",\n";
        if (t_heat > 0) j += " \"t_heat\": " + jnum(t_heat) + ",\n \"heat_passes\": " + std::to_string(loop.pass + 1) + ",\n";
        j += " \"t_model\": " + jnum(t_model) + ",\n \"t_write\": " + jnum(t_write) + ",\n \"t_total\": " + jnum(now() - t_start) + ",\n";
        j += " \"peak_rss_mb\": " + jnum(fs::mem::proc().peak_ws) + ",\n";
        j += " " + mem_json() + ",\n";
        j += " \"u_max\": " + jarr(u_max, jnum) + ",\n";
        if (!top.empty()) j += points_json();
        if (!spring_force.empty()) {
            j += " \"springa_force_per_step\": {";
            for (auto it = spring_force.begin(); it != spring_force.end(); ++it)
                j += std::string(it == spring_force.begin() ? "" : ", ") + "\"" + it->first + "\": " + jarr(it->second, jnum);
            j += "},\n";
        }
        if (cmp) {
            j += " \"u_err_rel\": " + jnum(uerr) + ",\n \"vm_peak\": " + jnum(vm_peak[sp]) + ",\n \"vm_peak_" + ref_name + "\": " + jnum(vm_ccx[sp]) + ",\n \"vm_peak_err_rel\": " + jnum(vmerr) + ",\n";
            j += " \"u_err_rel_per_step\": " + jarr(u_err, jnum) + ",\n \"u_max_" + ref_name + "_per_step\": " + jarr(u_max_ccx, jnum) + ",\n";
            j += std::string(" \"vm_peak_") + ref_name + "_per_step\": " + jarr(vm_ccx, jnum) + ",\n \"vm_peak_err_rel_per_step\": " + jarr(vm_err, jnum) + ",\n";
        } else {
            j += " \"vm_peak\": " + jnum(vm_peak[sp]) + ",\n";
        }
        if (ladder_keeps) { // one JSON per process: this deck is a line in that of the last one
            g_ladder.levels += std::string(g_ladder.levels.empty() ? "" : ", ") + "{\"n_nodes\": " + std::to_string(m.n_nodes) + ", \"increments\": " + std::to_string(nr.total_incs) +
                               ", \"newton_iters\": " + std::to_string(nr.total_newton) + ", \"iters\": " + std::to_string(nr.total_krylov) + ", \"du_used_incs\": " + std::to_string(nr.du_used_incs) +
                               ", \"t_path_map\": " + jnum(t_map) + ", \"t_total\": " + jnum(now() - t_start) + "}";
            return exit_done(0);
        }
        j += " \"vm_peak_per_step\": " + jarr(vm_peak, jnum) + "\n}\n";
        std::fputs(j.c_str(), stdout);
        if (!json.empty()) write_bin(json, j.data(), j.size());
        return exit_done(0);
    }
#else
    if (m.needs_general_solver()) fail("nonlinear / multi-material / *DLOAD / non-zero *BOUNDARY solver is not enabled in this build");
#endif
    if (!job.factors.empty()) return exit_done(solve_series(m_own, job, so));
    so.free_geometry = !warm && !batch_warm; // m is this run's own Model: nothing reads its jinv after the solve setup
    so.balance = job.on && job.wants("reactions");
    SolveOut r = batch_warm && g_warm.moving ? solve_serve(g_warm.m, so, std::move(last), batch_note) : solve(m, so, warm ? &keep : nullptr);
    fs::mem::mark("solve");
    if (so.verbose) std::fputs(r.precond_info.c_str(), stderr);

    t = now();
    const size_t ns = r.q.size();
    std::vector<Vec> U(ns), S(ns);
    Vec vm_peak(ns, 0.0), u_max(ns, 0.0);
    fs::mem::Scope ms_out("output");
    for (size_t s = 0; s < ns; s++) m.expand(r.q[s], U[s]);
    if (!warm) std::vector<Vec>().swap(r.q); // the q-dof solution is in U now (--warm-deck starts design B from it)
    const double t_expand = now() - t; // the displacement vector is part of the solve
    double t_warm = 0;
    int warm_iters = 0;
    std::string warm_note;
    if (warm) { // the clock starts with deck B as the parser returned it and stops with B's displacements of all steps
        t = now();
        {
            fs::mem::Scope ms("deck");
            db = read_deck(warm_deck);
        }
        t_read += now() - t;
        t = now();
        mb = build_model(db, &m);
        db = Deck(); // design B's deck text and arrays are in mb now
        if (mb.needs_general_solver() || !mb.single_material) fail("--warm-deck is only supported on the linear single-material fast path");
        if (mb.n_nodes != m.n_nodes || mb.n_elems != m.n_elems) fail("--warm-deck: design B's mesh differs from design A's");
        if (mb.F.size() != ns) fail("--warm-deck: design B has " + std::to_string(mb.F.size()) + " load steps, design A has " + std::to_string(ns));
        SolveOut rb = solve_warm(mb, so, keep, r.q, warm_note);
        for (size_t s = 0; s < ns; s++) mb.expand(rb.q[s], U[s]);
        t_warm = now() - t;
        for (int v : rb.iters) warm_iters += v;
    }
    const Model &mo = warm ? mb : m; // the results below are B's with --warm-deck
    const std::vector<size_t> selected_steps = parse_write_steps_spec(write_steps_spec, ns, true);
    // nodal stress only where it is used (as on the general path); one step with --write-u alone keeps its stress
    const bool cmp = !frd.empty() || !ref_u.empty();
    std::vector<char> need_stress(ns, 0);
    if (cmp || (res && res->stress()) || (!res && write_vm.empty() && write_u.empty() && !write_steps_given)) need_stress.assign(ns, 1);
    else if (!write_vm.empty() || write_u.empty()) for (size_t s : selected_steps) need_stress[s] = 1;
    else if (ns == 1 && !write_steps_given) need_stress[0] = 1;
    job.progress(90, "stresses");
    t = now();
    std::vector<Vec> R(ns); // the nodal forces, for the reactions
    {
        std::vector<const Vec *> u(ns);
        std::vector<Vec *> st(ns), fo(ns);
        bool any = false;
        for (size_t s = 0; s < ns; s++) {
            u[s] = &U[s];
            st[s] = need_stress[s] ? &S[s] : nullptr;
            fo[s] = res && res->forces() ? &R[s] : nullptr;
            any |= st[s] || fo[s];
        }
        if (any) nodal_fields(mo, u, st, fo);
        for (Vec *f : fo) if (f) mo.gather_bodies(*f);
    }
    const double t_stress = now() - t;
    fs::mem::mark("stress");
    t = now();
    if (res) {
        StaticResults::Fields X;
        for (size_t s = 0; s < ns; s++) {
            X.f.swap(R[s]);
            if (res->strain()) nodal_strain(mo, U[s], false, X.strain);
            X.u.swap(U[s]);
            X.stress.swap(S[s]);
            res->step((int)s + 1, X);
            X.u.swap(U[s]);
            X.stress.swap(S[s]);
        }
        res->close();
    }
    if (!write_vm.empty()) {
        std::ofstream f(write_vm, std::ios::binary);
        if (!f) fail("cannot write " + write_vm);
        Vec o(mo.n_nodes);
        for (size_t s : selected_steps) {
            for (int k = 0; k < mo.n_nodes; k++) o[mo.deck_pos[k]] = mises(&S[s][6 * (size_t)k]);
            f.write((const char *)o.data(), (std::streamsize)(o.size() * sizeof(double)));
        }
    }
    if (!write_u.empty()) {
        std::ofstream f(write_u, std::ios::binary);
        if (!f) fail("cannot write " + write_u);
        for (size_t s : selected_steps) {
            Vec o = deck_order(U[s]);
            f.write((const char *)o.data(), (std::streamsize)(o.size() * sizeof(double)));
        }
    }
    t_write += now() - t;
    fs::mem::mark("write");
    const double t_setup = t_model + r.t_operator + r.t_precond, t_solve = r.t_cg + t_expand;

    // against ccx
    Vec u_err(ns, 0.0), u_max_ccx(ns, 0.0), vm_ccx(ns, 0.0), vm_err(ns, 0.0);
    const char *ref_name = ref_u.empty() ? "ccx" : "ref";
    std::vector<char> in_elem(mo.n_nodes, 0);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)mo.tets.size(); i++) {
#pragma omp atomic write
        in_elem[(size_t)mo.tets[(size_t)i]] = 1;
    }
    if (!ref_u.empty()) {
        std::ifstream f(ref_u, std::ios::binary);
        if (!f) fail("cannot read " + ref_u);
        Vec o(3 * (size_t)mo.n_nodes), ur(o.size()), sr;
        for (size_t s = 0; s < ns; s++) {
            f.read((char *)o.data(), (std::streamsize)(o.size() * sizeof(double)));
            if ((size_t)f.gcount() != o.size() * sizeof(double)) fail(ref_u + ": shorter than " + std::to_string(ns) + " steps of " + std::to_string(mo.n_nodes) + " x 3 float64");
            for (int k = 0; k < mo.n_nodes; k++)
                for (int i = 0; i < 3; i++) ur[3 * (size_t)k + i] = o[3 * (size_t)mo.deck_pos[k] + i];
            nodal_stress(mo, ur, sr);
            std::tie(u_max_ccx[s], u_err[s], vm_ccx[s], vm_peak[s], vm_err[s]) = against_u(mo, in_elem, U[s], S[s], ur, sr);
        }
    } else if (cmp) {
        auto fr = read_frd(frd);
        if (fr.size() < ns) fail(frd + ": " + std::to_string(fr.size()) + " result steps, the deck has " + std::to_string(ns));
        for (size_t s = 0; s < ns; s++) {
            std::tie(u_max_ccx[s], u_err[s], vm_ccx[s], vm_peak[s], vm_err[s]) = against_frd(mo, U[s], S[s], fr[s], frd);
        }
    }
    for (size_t s = 0; s < ns; s++) {
        double vp = 0, um = 0;
        const bool has_s = !S[s].empty();
#pragma omp parallel for schedule(static) reduction(max : vp, um)
        for (int k = 0; k < mo.n_nodes; k++) {
            if (!in_elem[k]) continue;
            if (has_s) vp = std::max(vp, mises(&S[s][6 * (size_t)k]));
            for (int i = 0; i < 3; i++) um = std::max(um, std::fabs(U[s][3 * (size_t)k + i]));
        }
        if (!cmp) vm_peak[s] = vp;
        u_max[s] = um;
    }

    // the step with the largest peak stress gives the scalar stress keys; errors and residual: worst step
    size_t sp = 0;
    for (size_t s = 1; s < ns; s++)
        if ((cmp ? vm_ccx[s] : vm_peak[s]) > (cmp ? vm_ccx[sp] : vm_peak[sp])) sp = s;
    int iters = 0;
    double rel_res = 0, uerr = 0, vmerr = 0;
    for (size_t s = 0; s < ns; s++) {
        iters += r.iters[s];
        rel_res = std::max(rel_res, r.rel_res[s]);
        uerr = std::max(uerr, u_err[s]);
        vmerr = std::max(vmerr, vm_err[s]);
    }
    std::string j = jopen();
    j += " \"n_nodes\": " + std::to_string(mo.n_nodes) + ",\n \"n_elems\": " + std::to_string(mo.n_elems) + ",\n \"n_dof\": " + std::to_string(mo.n_free()) + ",\n";
    j += " \"method\": \"" + so.method + "\",\n \"backend\": \"cpu\",\n \"threads\": " + std::to_string(threads) + ",\n";
    j += " \"tol\": " + jnum(so.tol) + ",\n \"n_steps\": " + std::to_string(ns) + ",\n \"equations\": \"" + r.equations + "\",\n";
    j += " \"iters\": " + std::to_string(iters) + ",\n \"iters_per_step\": " + jarr(r.iters, jint) + ",\n";
    j += " \"rel_res\": " + jnum(rel_res) + ",\n";
    j += " \"t_read\": " + jnum(t_read) + ",\n \"t_setup\": " + jnum(t_setup) + ",\n \"t_solve\": " + jnum(t_solve) + ",\n \"t_stress\": " + jnum(t_stress) + ",\n";
    j += " \"t_init\": 0,\n \"t_write\": " + jnum(t_write) + ",\n \"t_total\": " + jnum(now() - t_start) + ",\n";
    j += " \"t_model\": " + jnum(t_model) + ",\n \"t_operator\": " + jnum(r.t_operator) + ",\n \"t_precond\": " + jnum(r.t_precond) + ",\n";
    j += " \"t_cg_per_iter\": " + jnum(iters ? r.t_cg / iters : 0.0) + ",\n";
    if (warm) j += " \"t_warm\": " + jnum(t_warm) + ",\n \"warm_iters\": " + std::to_string(warm_iters) + ",\n \"warm_note\": \"" + warm_note + "\",\n";
    if (so.bench > 0) j += " \"t_apply\": " + jnum(r.t_apply) + ",\n \"t_precond_apply\": " + jnum(r.t_precond_apply) + ",\n \"t_region\": " + jnum(r.t_region) + ",\n";
    j += " \"peak_rss_mb\": " + jnum(fs::mem::proc().peak_ws) + ",\n";
    j += " " + mem_json() + ",\n";
    j += " \"u_max\": " + jarr(u_max, jnum) + ",\n";
    if (cmp) {
        j += " \"u_err_rel\": " + jnum(uerr) + ",\n \"vm_peak\": " + jnum(vm_peak[sp]) + ",\n \"vm_peak_" + ref_name + "\": " + jnum(vm_ccx[sp]) + ",\n \"vm_peak_err_rel\": " + jnum(vmerr) + ",\n";
        j += " \"u_err_rel_per_step\": " + jarr(u_err, jnum) + ",\n \"u_max_" + ref_name + "_per_step\": " + jarr(u_max_ccx, jnum) + ",\n";
        j += std::string(" \"vm_peak_") + ref_name + "_per_step\": " + jarr(vm_ccx, jnum) + ",\n \"vm_peak_err_rel_per_step\": " + jarr(vm_err, jnum) + ",\n";
    }
    j += " \"vm_peak_per_step\": " + jarr(vm_peak, jnum) + "\n}\n";
    std::fputs(j.c_str(), stdout);
    if (!json.empty()) write_bin(json, j.data(), j.size());
    return exit_done(0);
}

static int run(int argc, char **argv, Job &job) // once, or until heat and contact agree
{
    for (HeatLoop loop;;) {
        try {
            return run_pass(argc, argv, job, loop);
        } catch (const HeatAgain &) {
            job = Job();
        }
    }
}

// --batch: one job per stdin line, the job's arguments (as after the program name) separated by tabs, plus an
// optional "--cwd<TAB><dir>" pair to run the job in that folder. After each job a line "@@FSBATCH rc=<rc> t=<s>" goes
// to stdout (after the job's own output); an empty line is skipped, "quit" or the end of stdin ends the process.
static int batch_main(const char *argv0)
{
    g_warm.on = g_stay = true;
    const int nt0 = omp_get_max_threads();
    std::error_code ec;
    const std::filesystem::path cwd0 = std::filesystem::current_path(ec);
    auto cd = [](const std::string &dir) {
#ifdef _WIN32
        return _chdir(dir.c_str()) == 0;
#else
        return chdir(dir.c_str()) == 0;
#endif
    };
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        if (line == "quit") break;
        const double t0 = now();
        std::vector<std::string> args{argv0};
        std::string dir;
        bool bad = false;
        for (size_t a = 0;;) {
            const size_t b = line.find('\t', a);
            args.push_back(line.substr(a, b == std::string::npos ? std::string::npos : b - a));
            if (b == std::string::npos) break;
            a = b + 1;
        }
        for (size_t i = 1; i < args.size(); i++)
            if (args[i] == "--cwd") {
                if (i + 1 >= args.size()) { bad = true; break; }
                dir = args[i + 1];
                args.erase(args.begin() + (std::ptrdiff_t)i, args.begin() + (std::ptrdiff_t)i + 2);
                break;
            }
        int rc = 1;
        omp_set_num_threads(nt0);
        fsspin::park(false);
        if (bad) std::fprintf(stderr, "fastsolve: error: --cwd needs a folder\n");
        else if (!dir.empty() && !cd(dir)) std::fprintf(stderr, "fastsolve: error: cannot change to the folder %s\n", dir.c_str());
        else {
            std::vector<char *> av;
            for (auto &s : args) av.push_back(&s[0]);
            av.push_back(nullptr);
            try {
                Job job;
                rc = run((int)args.size(), av.data(), job);
            } catch (const std::exception &e) {
                std::fprintf(stderr, "fastsolve: error: %s\n", e.what());
                warm_reset(); // a job that failed part way may have left the cache half built
            }
        }
        fsspin::park(true);
        if (!cwd0.empty()) std::filesystem::current_path(cwd0, ec);
        std::fflush(stderr);
        std::fprintf(stdout, "@@FSBATCH rc=%d t=%.6f\n", rc, now() - t0);
        std::fflush(stdout);
    }
    return 0;
}

static int run_once(int argc, char **argv) // one run and the exit code of its errors
{
    Job job;
    try {
        return run(argc, argv, job);
    } catch (const std::bad_alloc &) {
        std::fprintf(stderr, "fastsolve: error: not enough memory\n");
        if (g_warm.on) warm_reset(); // a job that failed part way may have left the cache half built
        job.model = true;
        return job.on ? job.failed("not enough memory") : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "fastsolve: error: %s\n", e.what());
        if (g_warm.on) warm_reset();
        if (dynamic_cast<const Refusal *>(&e)) job.model = false;
        return job.on ? job.failed(e.what()) : 1;
    }
}

// --ladder: the coarse decks, then the deck of the command line, which gets all its other options
static int ladder_main(int argc, char **argv)
{
    g_ladder.on = g_stay = true;
    g_ladder.t_start = now();
    const int nt0 = omp_get_max_threads();
    std::string list, tol = "1e-3";
    std::vector<char *> fine{argv[0]}, coarse{argv[0]};
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const bool shared = a == "--threads" || a == "--method" || a == "--maxiter" || a == "--backend";
        if (a == "--ladder" || a == "--ladder-tol" || shared) {
            if (i + 1 >= argc) { std::fprintf(stderr, "fastsolve: error: option %s needs a value\n", a.c_str()); return 1; }
            if (a == "--ladder") list = argv[i + 1];
            if (a == "--ladder-tol") tol = argv[i + 1];
            if (shared)
                for (auto *v : {&fine, &coarse}) v->insert(v->end(), {argv[i], argv[i + 1]});
            i++;
            continue;
        }
        if (a == "--job") { std::fprintf(stderr, "fastsolve: error: --ladder and --job do not go together\n"); return 1; }
        if (a == "--verbose" || a == "--init-du-every") coarse.push_back(argv[i]);
        fine.push_back(argv[i]);
    }
    char tol_name[] = "--tol";
    for (size_t a = 0; a <= list.size();) {
        const size_t b = std::min(list.find(',', a), list.size());
        std::string deck = list.substr(a, b - a);
        a = b + 1;
        std::vector<char *> av = coarse;
        av.insert(av.end(), {&deck[0], tol_name, &tol[0], nullptr});
        omp_set_num_threads(nt0);
        fsspin::park(false);
        if (const int rc = run_once((int)av.size() - 1, av.data())) {
            std::fprintf(stderr, "fastsolve: error: --ladder stopped at '%s'\n", deck.c_str());
            return rc;
        }
        g_ladder.from = std::move(g_ladder.to);
    }
    omp_set_num_threads(nt0);
    fsspin::park(false);
    g_ladder.last = true;
    g_stay = false;
    fine.push_back(nullptr);
    return run_once((int)fine.size() - 1, fine.data());
}

// --serve: the app's calls without a new process for each (app/CONTRACT.md, "Solvers"). A stdin line {"dir": folder, "job": file}
// is `--job file` in that folder, with the same output, result file and exit codes; the line "@done <exit code>" ends it.
// With "files": [names], "sizes": [bytes] in the line, these files (their names from the folder) follow it one after the
// other and are not opened: on Windows the virus scanner holds up the first open of every new file.
// Lists of different lengths, a negative size or one over FS_SERVE_MAX_MB (default 2048) end the process after "@reason" and
// "@done 1": where the next job line begins is then unknown, and file bytes must not be read as jobs.
// The end of stdin ends the process.
static int serve_main(int argc, char **argv) // the arguments before --serve go to every job
{
    struct Drop { ~Drop() { g_warm.last.reset(); } } drop; // before the static objects of the other files go
    g_stay = true;
    const char *nw = std::getenv("FS_SERVE_NO_WARM"); // 1: every job reads and builds its model anew (A/B checks of the cache)
    g_warm.on = g_warm.moving = !(nw && std::atoi(nw) != 0);
    const int nt0 = omp_get_max_threads();
    const char *mb = std::getenv("FS_SERVE_MAX_MB");
    const long long max_mb = mb ? std::atoll(mb) : 0, max_size = (max_mb > 0 && max_mb < (1ll << 40) ? max_mb : 2048) << 20; // bytes of one file
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.find('{') == std::string::npos) continue;
        const std::vector<std::string> names = Job::list(line, "files");
        const std::vector<long long> sizes = Job::numbers(line, "sizes");
        std::string wrong;
        if (names.size() != sizes.size()) wrong = std::to_string(names.size()) + " files but " + std::to_string(sizes.size()) + " sizes";
        for (size_t i = 0; wrong.empty() && i < sizes.size(); i++)
            if (sizes[i] < 0 || sizes[i] > max_size) wrong = "size " + std::to_string(sizes[i]) + " of file " + std::to_string(i + 1) + " is not between 0 and " + std::to_string(max_size) + " bytes";
        if (!wrong.empty()) {
            std::printf("@reason bad job line: %s\n@done 1\n", wrong.c_str());
            std::fflush(stdout);
            return 1;
        }
        std::vector<std::string> data(names.size());
        for (size_t i = 0; i < names.size(); i++) { // an empty file has no bytes, the next ones do
            if (sizes[i] == 0) continue;
            data[i].resize((size_t)sizes[i]);
            if (!std::cin.read(&data[i][0], (std::streamsize)sizes[i])) return 0;
        }
        std::string file = Job::text(line, "job"), flag = "--job";
        std::vector<char *> av(argv, argv + argc - 1);
        av.insert(av.end(), {&flag[0], &file[0], nullptr});
        const int ac = (int)av.size() - 1;
        int rc = 1;
        std::error_code ec;
        std::filesystem::current_path(std::filesystem::u8path(Job::text(line, "dir")), ec);
        if (ec) std::printf("@reason cannot open the folder of the job\n");
        else {
            for (size_t i = 0; i < names.size(); i++) hold_input(names[i], std::move(data[i]));
            omp_set_num_threads(nt0);
            fsspin::park(false);
            rc = run_once(ac, av.data());
            fsspin::park(true);
            drop_inputs();
        }
        std::fflush(stderr);
        std::printf("@done %d\n", rc);
        std::fflush(stdout);
    }
    return 0;
}

#ifdef _WIN32
static void fs_full_speed() {  // Windows throttles windowless background trees (Task Scheduler, services)
    if (std::getenv("FS_NO_HQ")) return;
    struct { ULONG Version, ControlMask, StateMask; } s = {1, 0x1, 0};  // execution speed: throttling off
    typedef BOOL (WINAPI *Fn)(HANDLE, int, void*, DWORD);
    if (Fn f = (Fn)(void*)GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetProcessInformation"))
        f(GetCurrentProcess(), 4, &s, sizeof s);  // 4 = ProcessPowerThrottling
}
#endif

int main(int argc, char **argv)
{
#ifdef _WIN32
    fs_full_speed();
#endif
    if (argc == 2 && std::strcmp(argv[1], "--batch") == 0) return batch_main(argv[0]);
    if (argc > 1 && std::strcmp(argv[argc - 1], "--serve") == 0) return serve_main(argc, argv);
    for (int i = 1; i < argc; i++)
        if (std::strcmp(argv[i], "--ladder") == 0) return exit_done(ladder_main(argc, argv));
    return exit_done(run_once(argc, argv)); // an error too: the driver of a GPU can hang when the process takes it down
}
