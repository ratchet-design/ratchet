// AM build in one solve (am_onesolve.hpp).
#include "am_onesolve.hpp"
#include "nl_solid.hpp"
#include "spchol.hpp"
#include "tet10_kernel.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>

namespace fs {
namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

const int EI[6] = {0, 1, 0, 0, 1, 2}, EJ[6] = {1, 2, 2, 3, 3, 3}; // local mid-edge node 4 + k sits on edge (EI[k], EJ[k])

struct Plan {
    int ns = 0, n_build = 0; // steps [0, n_build) build the part; a step n_build (the last) cuts it off
    bool cut = false, nlgeom = false;
    bool total = false;        // small strain: each load step solves its whole state (the element births ADD=WITH STRAIN)
    std::vector<int> born;     // per element: first step it is active (0: from the start), INT_MAX: never
    std::vector<char> sf_born; // per element: added strain-free (has a birth offset)
    std::vector<int> layer;    // per element: place of its birth step among those of all elements (0: from the start)
    std::vector<int> eig_step; // per element: step that sets its eigenstrain, -1: none
    std::vector<std::array<double, 6>> e0; // that eigenstrain (tensor shear, xx yy zz xy yz zx)
    std::vector<double> lam_b; // per element: share of e0 it has at its birth (born in the step that strains it)
    std::vector<int> load_steps; // steps that strain some element, in order
    std::vector<std::vector<int>> loaded; // per load step: its elements
    std::vector<char> bcfix;   // per q dof: held by a support in every build step
};

// The share of the step at its first increment: there the birth offset of an element added in that step is taken.
double first_share(const NlSolidProblem &prob, const Model::StepData &sd, int s)
{
    std::vector<double> ts;
    prob.step_time_breakpoints(s, ts);
    const double t_end = sd.t_end > 0.0 ? sd.t_end : 1.0;
    double t = std::min(sd.dt0 > 0.0 ? sd.dt0 : t_end, sd.dt_max > 0.0 ? sd.dt_max : t_end);
    if (!ts.empty()) t = std::min(t, ts.front());
    return std::min(1.0, t / t_end);
}

bool all_zero(const Vec &v)
{
    for (double x : v) if (x != 0.0) return false;
    return true;
}

bool make_plan(const NlSolidProblem &prob, const Model &m, Plan &P, std::string &why)
{
    auto no = [&](const char *w) { why = w; return false; };
    if (!m.has_model_change) return no("no *MODEL CHANGE");
    if (!m.has_eigenstrain) return no("no *INHERENT STRAIN");
    if (!prob.is_elastic_eigenstrain()) return no("not an elastic eigenstrain model");
    if (m.has_plastic || m.has_hyperelastic || m.has_contact || m.has_law || m.has_tie || m.has_spring || m.has_transform ||
        m.has_perturbation || m.has_dynamic || m.is_thermal || m.has_temperature || m.has_aniso || m.has_nonzero_bc ||
        m.has_spin_large || m.has_dload)
        return no("a law, contact, tie, spring, transform, temperature or prescribed displacement");
    if (m.npe != 10 || !m.slaves.empty() || m.nq_nodes != m.n_nodes || !m.C.empty() || !m.pilot_eq.empty() ||
        !m.pilot_lock.empty() || !m.row_forces.empty())
        return no("rigid bodies, equations or pilot nodes");
    for (int n = 0; n < m.n_nodes; n++) if (m.qn[(size_t)n] < 0) return no("a node without dofs of its own");
    for (const auto &mp : m.materials)
        if (!mp.elastic.empty() || mp.has_plastic || mp.is_hyperelastic || mp.law != Model::MatProps::KERNEL)
            return no("a material that is not isotropic elastic");
    const int ns = (int)m.step_data.size(), E = m.n_elems;
    if (ns < 2) return no("fewer than two steps");
    P = Plan{};
    P.ns = ns;
    P.nlgeom = m.step_data[0].nlgeom;
    static const std::vector<char> none;
    auto mask = [&](int s) -> const std::vector<char> & { return m.step_data[(size_t)s].elem_active.get(); };
    auto on = [&](const std::vector<char> &k, int e) { return k.empty() || k[(size_t)e] != 0; };
    for (int s = 0; s < ns; s++) {
        const auto &sd = m.step_data[(size_t)s];
        if (sd.nlgeom != P.nlgeom) return no("steps with and without NLGEOM");
        if (sd.dynamic || sd.perturbation || sd.is_frequency || sd.is_buckle || !sd.lock.empty()) return no("a step that is not static");
        if (!sd.slave_loads.empty() || !sd.face_loads.empty() || !sd.grav_loads.empty() || !sd.T.empty()) return no("a load");
        if (s < (int)m.F.size() && !all_zero(m.F[(size_t)s])) return no("a load");
        for (const auto &kv : sd.amp_cloads) if (!all_zero(kv.second)) return no("a load");
        if (!sd.u_bc.empty() && !all_zero(sd.u_bc)) return no("a prescribed displacement");
        if (sd.elem_eigen_reset) return no("*INHERENT STRAIN, OP=NEW");
        // NLGEOM: births strain-free only; small strain: with strain only (each step is then a linear solve of its own)
        if (P.nlgeom ? !sd.added_with_strain.empty() : !sd.added_strain_free.empty())
            return no(P.nlgeom ? "ADD=WITH STRAIN with NLGEOM" : "ADD=STRAIN FREE without NLGEOM");
    }
    P.total = !P.nlgeom;
    if (P.nlgeom && !prob.has_strain_free_births()) return no("no strain-free births");
    // The last step is a cut-off when it only takes elements away
    {
        const auto &a = mask(ns - 1), &b = mask(ns - 2);
        bool sub = true, less = false;
        for (int e = 0; e < E && sub; e++) {
            const bool x = on(a, e), y = on(b, e);
            if (x && !y) sub = false;
            if (y && !x) less = true;
        }
        const auto &sd = m.step_data[(size_t)ns - 1];
        P.cut = sub && less && sd.added_strain_free.empty() && sd.added_with_strain.empty() && sd.elem_eigen.empty();
    }
    P.n_build = P.cut ? ns - 1 : ns;
    if (P.n_build < 2) return no("fewer than two build steps");
    P.born.assign((size_t)E, INT_MAX);
    P.sf_born.assign((size_t)E, 0);
    {
        const auto &k0 = mask(0);
        for (int e = 0; e < E; e++) if (on(k0, e)) P.born[(size_t)e] = 0;
    }
    if (!m.step_data[0].added_strain_free.empty() || !m.step_data[0].added_with_strain.empty()) return no("elements added in the first step");
    std::vector<char> in_add((size_t)E, 0);
    for (int s = 1; s < P.n_build; s++) {
        const auto &sd = m.step_data[(size_t)s];
        const auto &k = mask(s);
        const std::vector<int> &added = P.nlgeom ? sd.added_strain_free : sd.added_with_strain;
        for (int e : added) {
            if (e < 0 || e >= E || P.born[(size_t)e] != INT_MAX) return no("an element added twice or while active");
            in_add[(size_t)e] = 1;
        }
        for (int e = 0; e < E; e++) {
            const bool was = P.born[(size_t)e] < s, is = on(k, e);
            if (was && !is) return no("an element removed during the build");
            if (!was && is != (in_add[(size_t)e] != 0)) return no("an element switched on other than by *MODEL CHANGE, ADD");
        }
        for (int e : added) { P.born[(size_t)e] = s; P.sf_born[(size_t)e] = P.nlgeom; in_add[(size_t)e] = 0; }
    }
    // The supports of the build steps: the same in every one (fixed minus the dofs held for removed elements)
    for (int s = 0; s < P.n_build; s++) {
        const auto &sd = m.step_data[(size_t)s];
        const std::vector<char> &fx = sd.fixed.empty() ? m.fixed : sd.fixed.get();
        const std::vector<char> &hd = sd.hold.get();
        std::vector<char> bc(fx.size());
        for (size_t i = 0; i < fx.size(); i++) bc[i] = fx[i] && !(i < hd.size() && hd[i]);
        if (s == 0) P.bcfix = std::move(bc);
        else if (bc != P.bcfix) return no("supports that change during the build");
    }
    // The eigenstrain: set once per element, while it is active, ramped when it is born in the same step
    P.eig_step.assign((size_t)E, -1);
    P.e0.assign((size_t)E, std::array<double, 6>{});
    P.lam_b.assign((size_t)E, 0.0);
    for (int s = 0; s < P.n_build; s++) {
        const auto &sd = m.step_data[(size_t)s];
        if (sd.elem_eigen.empty()) continue;
        double lam = -1.0;
        std::vector<int> els;
        for (const auto &ee : sd.elem_eigen) {
            const int e = ee.elem;
            if (e < 0 || e >= E || P.eig_step[(size_t)e] >= 0) return no("an element strained twice");
            if (P.born[(size_t)e] > s) return no("an element strained while not active");
            bool nz = false;
            for (int c = 0; c < 6; c++) nz |= ee.e[c] != 0.0;
            P.eig_step[(size_t)e] = s;
            for (int c = 0; c < 6; c++) P.e0[(size_t)e][(size_t)c] = ee.e[c];
            if (P.born[(size_t)e] == s && P.sf_born[(size_t)e] && !P.total) {
                if (!ee.ramp) return no("an element born and strained at once without RAMP");
                if (lam < 0.0) lam = first_share(prob, sd, s);
                if (lam > 1e-3) return no("an element born and strained in one step without a short first increment");
                P.lam_b[(size_t)e] = lam;
            }
            if (nz) els.push_back(e);
        }
        if (!P.total && !els.empty()) { P.load_steps.push_back(s); P.loaded.push_back(std::move(els)); }
    }
    if (P.total) {
        // Every build step from the first strain on: its active elements that carry a strain by then, in full
        std::vector<int> els;
        for (int s = 0; s < P.n_build; s++) {
            for (int e = 0; e < E; e++) {
                if (P.eig_step[(size_t)e] != s) continue;
                bool nz = false;
                for (int c = 0; c < 6; c++) nz |= P.e0[(size_t)e][(size_t)c] != 0.0;
                if (nz) els.push_back(e);
            }
            if (!els.empty()) { P.load_steps.push_back(s); P.loaded.push_back(els); }
        }
    }
    if (P.cut) {
        const auto &sd = m.step_data[(size_t)ns - 1];
        if (!sd.elem_eigen.empty() || !sd.added_strain_free.empty() || !sd.added_with_strain.empty()) return no("a last step that does more than cut off");
    }
    if (P.load_steps.empty()) return no("no eigenstrain");
    // Layers: the birth steps in order
    std::vector<int> steps;
    for (int e = 0; e < E; e++) if (P.born[(size_t)e] != INT_MAX) steps.push_back(P.born[(size_t)e]);
    std::sort(steps.begin(), steps.end());
    steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
    P.layer.assign((size_t)E, -1);
    for (int e = 0; e < E; e++)
        if (P.born[(size_t)e] != INT_MAX) P.layer[(size_t)e] = (int)(std::lower_bound(steps.begin(), steps.end(), P.born[(size_t)e]) - steps.begin());
    why.clear();
    return true;
}

// The offset of one load step on the nodes it moves
struct Offset {
    std::vector<int> node;
    Vec u; // 3 per node of `node`
    int dofs = 0;
    double flops = 0.0;
};

// Scratch of one thread, n_nodes long
struct Scratch {
    std::vector<char> used, fine, cand;
    std::vector<int> pa, pb, sys;
    void size(int n)
    {
        used.assign((size_t)n, 0); fine.assign((size_t)n, 0); cand.assign((size_t)n, 0);
        pa.assign((size_t)n, -1); pb.assign((size_t)n, -1); sys.assign((size_t)n, -1);
    }
};

// The system of one load step: the part active then (fine in the band, tet4 below it), its factor, and how its
// unknowns sit on the mesh
struct Sys {
    std::vector<int> els;          // active elements
    std::vector<int> node;         // unknown node b -> mesh node
    std::vector<int> cn, ca, cb;   // mid-edge nodes that follow their edge, and the unknown nodes at its ends
    std::vector<char> fx;          // 3 per unknown node: held
    SpChol<double> L;
    int nb = 0;
    bool ok = false;
};

// Builds and factors the system of load step k (index into P.load_steps); rhs gets its eigenstrain load f_s.
bool make_sys(const Model &m, const Plan &P, int k, int band, const double *dN4, Scratch &W, Sys &S, std::vector<double> &rhs,
              CholTeam team, int nt)
{
    const int s = P.load_steps[(size_t)k], E = m.n_elems;
    const std::vector<int> &ld = P.loaded[(size_t)k];
    int Q = 0;
    for (int e : ld) Q = std::max(Q, P.layer[(size_t)e]);
    std::vector<int> els;
    std::vector<char> efine;
    for (int e = 0; e < E; e++)
        if (P.born[(size_t)e] <= s) {
            els.push_back(e);
            efine.push_back(band <= 0 || P.layer[(size_t)e] > Q - band || P.eig_step[(size_t)e] == s);
        }
    auto held = [&](int n) {
        const char *f = &P.bcfix[3 * (size_t)m.qn[(size_t)n]];
        return f[0] || f[1] || f[2];
    };
    std::vector<int> touched;
    auto touch = [&](int n) { if (!W.used[(size_t)n] && !W.cand[(size_t)n]) touched.push_back(n); };
    for (size_t i = 0; i < els.size(); i++) {
        const int *c = &m.tets[10 * (size_t)els[i]];
        if (efine[i]) for (int a = 0; a < 10; a++) { touch(c[a]); W.used[(size_t)c[a]] = 1; W.fine[(size_t)c[a]] = 1; }
        else for (int a = 0; a < 4; a++) { touch(c[a]); W.used[(size_t)c[a]] = 1; }
    }
    for (size_t i = 0; i < els.size(); i++) {
        if (efine[i]) continue;
        const int *c = &m.tets[10 * (size_t)els[i]];
        for (int j = 0; j < 6; j++) {
            const int n = c[4 + j];
            touch(n);
            if (W.used[(size_t)n]) continue;
            if (W.fine[(size_t)n] || held(n)) { W.used[(size_t)n] = 1; continue; }
            const int a = std::min(c[EI[j]], c[EJ[j]]), b = std::max(c[EI[j]], c[EJ[j]]);
            if (!W.cand[(size_t)n]) { W.cand[(size_t)n] = 1; W.pa[(size_t)n] = a; W.pb[(size_t)n] = b; }
            else if (W.pa[(size_t)n] != a || W.pb[(size_t)n] != b) W.used[(size_t)n] = 1;
        }
    }
    std::sort(touched.begin(), touched.end());
    int nb = 0;
    for (int n : touched) if (W.used[(size_t)n]) W.sys[(size_t)n] = nb++;
    auto cleanup = [&] {
        for (int n : touched) { W.used[(size_t)n] = W.fine[(size_t)n] = W.cand[(size_t)n] = 0; W.pa[(size_t)n] = W.pb[(size_t)n] = W.sys[(size_t)n] = -1; }
    };
    // Effective nodes of an element (system numbers) and their gradients at the 4 Gauss points; a mid-edge node that
    // follows its edge gives half of its gradient to each end.
    auto elem_nodes = [&](size_t i, int *nd) {
        const int *c = &m.tets[10 * (size_t)els[i]];
        int k2 = 0;
        for (int a = 0; a < 10; a++) {
            const int n = c[a];
            if (W.sys[(size_t)n] >= 0) nd[k2++] = W.sys[(size_t)n];
        }
        return k2;
    };
    auto elem_grads = [&](size_t i, int *nd, double G[4][10][3]) {
        const int e = els[i];
        const int *c = &m.tets[10 * (size_t)e];
        int loc[10], k2 = 0;
        for (int a = 0; a < 10; a++) {
            if (W.sys[(size_t)c[a]] >= 0) { loc[a] = k2; nd[k2++] = W.sys[(size_t)c[a]]; }
            else loc[a] = -1;
        }
        for (int g = 0; g < 4; g++) {
            double J[9];
            for (int t = 0; t < 9; t++) J[t] = m.jinv[36 * (size_t)e + 9 * (size_t)g + (size_t)t];
            for (int a = 0; a < k2; a++) G[g][a][0] = G[g][a][1] = G[g][a][2] = 0.0;
            for (int a = 0; a < 10; a++) {
                const double *d = dN4 + 30 * g + 3 * a;
                double x[3];
                for (int ii = 0; ii < 3; ii++) x[ii] = d[0] * J[ii] + d[1] * J[3 + ii] + d[2] * J[6 + ii];
                if (loc[a] >= 0) { for (int ii = 0; ii < 3; ii++) G[g][loc[a]][ii] += x[ii]; continue; }
                const int la = loc[EI[a - 4]], lb = loc[EJ[a - 4]];
                for (int ii = 0; ii < 3; ii++) { G[g][la][ii] += 0.5 * x[ii]; G[g][lb][ii] += 0.5 * x[ii]; }
            }
        }
        return k2;
    };
    // Pattern: node -> elements, then the neighbours of each node (itself included), sorted
    std::vector<int> iptr((size_t)nb + 1, 0), inc;
    int nd[10];
    for (size_t i = 0; i < els.size(); i++) {
        const int k2 = elem_nodes(i, nd);
        for (int a = 0; a < k2; a++) iptr[(size_t)nd[a] + 1]++;
    }
    for (int b = 0; b < nb; b++) iptr[(size_t)b + 1] += iptr[(size_t)b];
    inc.resize((size_t)iptr[(size_t)nb]);
    {
        std::vector<int> at(iptr.begin(), iptr.end() - 1);
        for (size_t i = 0; i < els.size(); i++) {
            const int k2 = elem_nodes(i, nd);
            for (int a = 0; a < k2; a++) inc[(size_t)at[(size_t)nd[a]]++] = (int)i;
        }
    }
    std::vector<int> first((size_t)nb + 1), bp((size_t)nb + 1, 0), bc, stamp((size_t)nb, -1);
    for (int b = 0; b <= nb; b++) first[(size_t)b] = 3 * b;
    bc.reserve((size_t)nb * 30);
    for (int b = 0; b < nb; b++) {
        const size_t start = bc.size();
        for (int q = iptr[(size_t)b]; q < iptr[(size_t)b + 1]; q++) {
            const int k2 = elem_nodes((size_t)inc[(size_t)q], nd);
            for (int a = 0; a < k2; a++) if (stamp[(size_t)nd[a]] != b) { stamp[(size_t)nd[a]] = b; bc.push_back(nd[a]); }
        }
        std::sort(bc.begin() + (std::ptrdiff_t)start, bc.end());
        bp[(size_t)b + 1] = (int)bc.size();
    }
    std::vector<int>().swap(inc);
    std::vector<int>().swap(iptr);
    // Values and load
    std::vector<char> fx((size_t)3 * nb, 0);
    for (int n : touched) if (W.sys[(size_t)n] >= 0) for (int i = 0; i < 3; i++) fx[3 * (size_t)W.sys[(size_t)n] + i] = P.bcfix[3 * (size_t)m.qn[(size_t)n] + i];
    std::vector<double> val((size_t)9 * bp[(size_t)nb], 0.0);
    rhs.assign((size_t)3 * nb, 0.0);
    std::vector<char> is_loaded((size_t)E, 0);
    for (int e : ld) is_loaded[(size_t)e] = 1;
    double G[4][10][3];
    for (size_t i = 0; i < els.size(); i++) {
        const int e = els[i];
        const int k2 = elem_grads(i, nd, G);
        double lam, mu;
        m.elem_lame(e, lam, mu);
        const double *wd = &m.wdet[4 * (size_t)e];
        int pos[10][10];
        for (int a = 0; a < k2; a++) {
            const int *b0 = &bc[(size_t)bp[(size_t)nd[a]]], *b1 = &bc[(size_t)bp[(size_t)nd[a] + 1]];
            for (int b = 0; b < k2; b++) pos[a][b] = (int)(std::lower_bound(b0, b1, nd[b]) - b0);
        }
        for (int a = 0; a < k2; a++) {
            const int ra = nd[a], len = bp[(size_t)ra + 1] - bp[(size_t)ra];
            double *row = &val[(size_t)9 * bp[(size_t)ra]];
            for (int b = 0; b < k2; b++) {
                const int rb = nd[b];
                double K[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                for (int g = 0; g < 4; g++) {
                    const double w = wd[g], *Ga = G[g][a], *Gb = G[g][b];
                    const double dot = Ga[0] * Gb[0] + Ga[1] * Gb[1] + Ga[2] * Gb[2];
                    for (int ii = 0; ii < 3; ii++)
                        for (int jj = 0; jj < 3; jj++)
                            K[3 * ii + jj] += w * (lam * Ga[ii] * Gb[jj] + mu * Ga[jj] * Gb[ii] + (ii == jj ? mu * dot : 0.0));
                }
                for (int ii = 0; ii < 3; ii++) {
                    if (fx[3 * (size_t)ra + ii]) continue;
                    double *r = row + (size_t)3 * len * ii + 3 * (size_t)pos[a][b];
                    for (int jj = 0; jj < 3; jj++) if (!fx[3 * (size_t)rb + jj]) r[jj] += K[3 * ii + jj];
                }
            }
        }
        if (is_loaded[(size_t)e]) {
            const auto &ev = P.e0[(size_t)e];
            const double sc = 1.0 - P.lam_b[(size_t)e];
            const double ex = sc * ev[0], ey = sc * ev[1], ez = sc * ev[2], exy = sc * ev[3], eyz = sc * ev[4], ezx = sc * ev[5];
            const double tr = ex + ey + ez;
            const double S[3][3] = {{lam * tr + 2 * mu * ex, 2 * mu * exy, 2 * mu * ezx},
                                    {2 * mu * exy, lam * tr + 2 * mu * ey, 2 * mu * eyz},
                                    {2 * mu * ezx, 2 * mu * eyz, lam * tr + 2 * mu * ez}};
            for (int g = 0; g < 4; g++)
                for (int a = 0; a < k2; a++)
                    for (int ii = 0; ii < 3; ii++) {
                        const size_t r = 3 * (size_t)nd[a] + ii;
                        if (!fx[r]) rhs[r] += wd[g] * (S[ii][0] * G[g][a][0] + S[ii][1] * G[g][a][1] + S[ii][2] * G[g][a][2]);
                    }
        }
    }
    for (int b = 0; b < nb; b++) {
        const int len = bp[(size_t)b + 1] - bp[(size_t)b];
        const int self = (int)(std::lower_bound(&bc[(size_t)bp[(size_t)b]], &bc[(size_t)bp[(size_t)b + 1]], b) - &bc[(size_t)bp[(size_t)b]]);
        for (int ii = 0; ii < 3; ii++)
            if (fx[3 * (size_t)b + ii]) val[(size_t)9 * bp[(size_t)b] + (size_t)3 * len * ii + 3 * (size_t)self + ii] = 1.0;
    }
    S.L.analyze(nb, first.data(), bp.data(), bc.data(), team, nt);
    const bool ok = S.L.factor(first.data(), bp.data(), bc.data(), val.data(), 0.0, team, nt);
    std::vector<double>().swap(val);
    S.nb = nb;
    S.els.swap(els);
    S.fx.swap(fx);
    S.node.clear();
    S.cn.clear(); S.ca.clear(); S.cb.clear();
    for (int n : touched) {
        if (W.sys[(size_t)n] >= 0) S.node.push_back(n);
        else if (W.cand[(size_t)n]) { S.cn.push_back(n); S.ca.push_back(W.sys[(size_t)W.pa[(size_t)n]]); S.cb.push_back(W.sys[(size_t)W.pb[(size_t)n]]); }
    }
    S.ok = ok;
    cleanup();
    return ok;
}

// x = K^-1 rhs, onto the nodes: the unknowns, and the mid-edge nodes that follow their edge
void sys_solve(const Sys &S, const std::vector<double> &rhs, Offset &out, CholTeam team, int nt)
{
    SpChol<double>::Work w;
    std::vector<double> x((size_t)3 * S.nb, 0.0);
    S.L.solve(1, rhs.data(), 3 * (std::ptrdiff_t)S.nb, x.data(), 3 * (std::ptrdiff_t)S.nb, w, team, nt);
    out.node.clear();
    out.u.clear();
    out.node.reserve(S.node.size() + S.cn.size());
    out.u.reserve(3 * (S.node.size() + S.cn.size()));
    for (int b = 0; b < S.nb; b++) {
        out.node.push_back(S.node[(size_t)b]);
        for (int i = 0; i < 3; i++) out.u.push_back(x[3 * (size_t)b + i]);
    }
    for (size_t c = 0; c < S.cn.size(); c++) {
        out.node.push_back(S.cn[c]);
        for (int i = 0; i < 3; i++) out.u.push_back(0.5 * (x[3 * (size_t)S.ca[c] + i] + x[3 * (size_t)S.cb[c] + i]));
    }
    out.dofs = 3 * S.nb;
    out.flops = S.L.flops();
}

// rhs = -P^T R: minus the NLGEOM residual of the state ust after build step s (births s0, 24 per element) on the unknowns
void sys_residual(const Sys &S, const Model &m, const Plan &P, int s, const NlSolidProblem &prob, const double *ust,
                  const double *s0, std::vector<int> &map, std::vector<double> &fe, std::vector<double> &rhs)
{
    static const double zero6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::ptrdiff_t ne = (std::ptrdiff_t)S.els.size();
    fe.resize((size_t)30 * (size_t)ne);
#pragma omp parallel for schedule(static) if (ne > 512)
    for (std::ptrdiff_t i = 0; i < ne; i++) {
        const int e = S.els[(size_t)i];
        const double *e0 = P.eig_step[(size_t)e] >= 0 && P.eig_step[(size_t)e] <= s ? P.e0[(size_t)e].data() : zero6;
        prob.am_elem_force(e, ust, e0, P.sf_born[(size_t)e] ? s0 + 24 * (size_t)e : nullptr, &fe[30 * (size_t)i]);
    }
    for (int b = 0; b < S.nb; b++) map[(size_t)S.node[(size_t)b]] = b;
    for (size_t c = 0; c < S.cn.size(); c++) map[(size_t)S.cn[c]] = -2 - (int)c;
    rhs.assign((size_t)3 * S.nb, 0.0);
    auto put = [&](int r, int i, double v) { const size_t d = 3 * (size_t)r + (size_t)i; if (!S.fx[d]) rhs[d] -= v; };
    for (std::ptrdiff_t i = 0; i < ne; i++) {
        const int *c = &m.tets[10 * (size_t)S.els[(size_t)i]];
        const double *f = &fe[30 * (size_t)i];
        for (int a = 0; a < 10; a++) {
            const int id = map[(size_t)c[a]];
            for (int j = 0; j < 3; j++) {
                if (id >= 0) put(id, j, f[3 * a + j]);
                else if (id <= -2) { put(S.ca[(size_t)(-2 - id)], j, 0.5 * f[3 * a + j]); put(S.cb[(size_t)(-2 - id)], j, 0.5 * f[3 * a + j]); }
            }
        }
    }
    for (int n : S.node) map[(size_t)n] = -1;
    for (int n : S.cn) map[(size_t)n] = -1;
}

} // namespace

bool am_onesolve_eligible(const NlSolidProblem &prob, const Model &m, std::string *why)
{
    Plan P;
    std::string w;
    const bool ok = make_plan(prob, m, P, w);
    if (why) *why = w;
    return ok;
}

NlSolveOut solve_nonlinear_am(NlSolidProblem &prob, const Model &mc, const NlSolveOpts &opt)
{
    const char *env_on = std::getenv("FS_NL_AM_ONESOLVE");
    const bool want = env_on ? std::atoi(env_on) == 1 : opt.am_onesolve;
    // A written or given path of the solution is that of the steps of the deck, not of the two solved here
    if (!want || opt.on_path || opt.path_du) return solve_nonlinear(prob, opt);
    const double t0 = now_s();
    Plan P;
    std::string why;
    if (!make_plan(prob, mc, P, why)) {
        if (opt.verbose) std::fprintf(stderr, "am-onesolve: step by step (%s)\n", why.c_str());
        return solve_nonlinear(prob, opt);
    }
    // The model the problem was made from: its steps change places with the two of the final solve, and back
    Model &m = const_cast<Model &>(mc);
    int band = opt.am_fine_layers > 0 ? opt.am_fine_layers : 8;
    if (const char *e = std::getenv("FS_NL_AM_FINE_LAYERS")) if (std::atoi(e) > 0) band = std::atoi(e);
    if (P.total) band = 0; // small strain: the whole part in full, each step's own solution to rounding
    const int E = m.n_elems, N = m.n_nodes, nls = (int)P.load_steps.size();

    // 1. The offsets of the load steps, at the same time
    double dN4[120];
    fs_tet10_ref_grads4(dN4);
    std::vector<Offset> off((size_t)nls);
    const int nth = std::max(1, omp_get_max_threads());
    // Large systems one after the other with all threads in each, small ones side by side
    long long biggest = 0;
    {
        // the last load step has the most elements: its size, without the band, bounds them all
        long long act = 0;
        for (int e = 0; e < E; e++) act += P.born[(size_t)e] <= P.load_steps.back();
        biggest = act;
    }
    const bool side_by_side = nth > 1 && (band > 0 ? true : biggest < 20000);
    // NLGEOM: modified Newton passes on each build state, in build order (FS_NL_AM_NEWTON, default 3)
    int newton = P.total ? 0 : 3;
    if (const char *e = std::getenv("FS_NL_AM_NEWTON")) if (!P.total && std::atoi(e) >= 0) newton = std::atoi(e);
    // their factors are kept up to FS_NL_AM_KEEP_MB (default 256) all told; the rest are made again then
    double keep_mb = 256.0;
    if (const char *e = std::getenv("FS_NL_AM_KEEP_MB")) if (std::atof(e) >= 0.0) keep_mb = std::atof(e);
    std::vector<Sys> sys((size_t)nls);
    double kept = 0.0;
    bool ok = true;
    auto first_pass = [&](int k, Scratch &W, CholTeam team, int nt) {
        Sys S;
        std::vector<double> rhs;
        if (!make_sys(m, P, k, band, dN4, W, S, rhs, team, nt)) return false;
        sys_solve(S, rhs, off[(size_t)k], team, nt);
        if (newton > 0) {
            const double mb = (double)S.L.bytes() / 1048576.0;
            bool keep = false;
#pragma omp critical(am1_keep)
            if (kept + mb <= keep_mb) { kept += mb; keep = true; }
            if (keep) sys[(size_t)k] = std::move(S);
        }
        return true;
    };
    if (side_by_side) {
#pragma omp parallel num_threads(nth)
        {
            Scratch W;
            W.size(N);
#pragma omp for schedule(dynamic, 1)
            for (int k = nls - 1; k >= 0; k--)
                if (!first_pass(k, W, CholTeam::one, 1)) {
#pragma omp atomic write
                    ok = false;
                }
        }
    } else {
        Scratch W;
        W.size(N);
        for (int k = 0; k < nls && ok; k++) ok = first_pass(k, W, nth > 1 ? CholTeam::omp : CholTeam::one, nth);
    }
    const double t_off = now_s() - t0;
    if (!ok) {
        if (opt.verbose) std::fprintf(stderr, "am-onesolve: step by step (an offset is not positive definite)\n");
        return solve_nonlinear(prob, opt);
    }
    int max_dofs = 0;
    double flops = 0.0;
    for (const auto &o : off) { max_dofs = std::max(max_dofs, o.dofs); flops += o.flops; }

    // 2. In build order: the births from the state before them, then each load step's state, the sum of the offsets, made
    //    NLGEOM by modified Newton on its own system (the correction joins its offset)
    std::vector<std::vector<int>> born_at((size_t)P.n_build);
    for (int e = 0; e < E; e++) if (P.sf_born[(size_t)e]) born_at[(size_t)P.born[(size_t)e]].push_back(e);
    Vec U((size_t)3 * N, 0.0), s0((size_t)24 * E, 0.0);
    std::vector<int> birth_solve((size_t)E, -1), birth_real((size_t)E, -1);
    auto add_sparse = [](Vec &V, const Offset &o, double sg) {
        for (size_t i = 0; i < o.node.size(); i++)
            for (int c = 0; c < 3; c++) V[3 * (size_t)o.node[i] + c] += sg * o.u[3 * i + c];
    };
    // NLGEOM: U is the sum of the offsets; small strain: each holds its step's whole solution (0 where never active)
    auto add_offset = [&](const Offset &o) {
        if (P.total) std::fill(U.begin(), U.end(), 0.0);
        add_sparse(U, o, 1.0);
    };
    double corr_last = 0.0, t_remake = 0.0;
    int remade = 0;
    {
        std::vector<int> map((size_t)N, -1);
        std::vector<double> fe, rhs;
        Scratch W;
        if (newton > 0) W.size(N);
        size_t k = 0;
        for (int s = 0; s < P.n_build; s++) {
            const auto &bl = born_at[(size_t)s];
#pragma omp parallel for schedule(static) if (bl.size() > 256)
            for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)bl.size(); i++) {
                const int e = bl[(size_t)i];
                double e0b[6];
                for (int c = 0; c < 6; c++) e0b[c] = P.lam_b[(size_t)e] * P.e0[(size_t)e][(size_t)c];
                prob.am_birth_offset(e, U.data(), e0b, P.nlgeom, &s0[24 * (size_t)e]);
            }
            for (int e : bl) { birth_solve[(size_t)e] = 0; birth_real[(size_t)e] = s; }
            if (k >= P.load_steps.size() || P.load_steps[k] != s) continue;
            add_offset(off[k]);
            if (newton > 0) {
                Sys local;
                Sys *S = &sys[k];
                if (!S->ok) {
                    const double tr = now_s();
                    std::vector<double> f0;
                    if (!make_sys(m, P, (int)k, band, dN4, W, local, f0, nth > 1 ? CholTeam::omp : CholTeam::one, nth)) { ok = false; break; }
                    S = &local;
                    t_remake += now_s() - tr;
                    remade++;
                }
                Offset d;
                double dmax = 0.0;
                for (int it = 0; it < newton; it++) {
                    sys_residual(*S, m, P, s, prob, U.data(), s0.data(), map, fe, rhs);
                    sys_solve(*S, rhs, d, nth > 1 ? CholTeam::omp : CholTeam::one, nth);
                    if (d.node != off[k].node) fail("am-onesolve: a Newton correction on other nodes than its offset");
                    add_sparse(U, d, 1.0);
                    for (size_t i = 0; i < d.u.size(); i++) off[k].u[i] += d.u[i];
                    if (it == newton - 1) for (double x : d.u) dmax = std::max(dmax, std::fabs(x));
                }
                double umax = 0.0;
                for (double x : U) umax = std::max(umax, std::fabs(x));
                if (umax > 0.0) corr_last = std::max(corr_last, dmax / umax);
                sys[k] = Sys();  // its factor is done with
            }
            k++;
        }
    }
    if (!ok) {
        if (opt.verbose) std::fprintf(stderr, "am-onesolve: step by step (a Newton system is not positive definite)\n");
        return solve_nonlinear(prob, opt);
    }
    std::vector<Sys>().swap(sys);
    const double t_birth = now_s() - t0;

    // 3. The final solve: the built part with every offset and eigenstrain, then the cut-off
    std::vector<Model::StepData> red;
    {
        Model::StepData b = m.step_data[(size_t)P.n_build - 1];
        b.elem_eigen.clear();
        for (int e = 0; e < E; e++)
            if (P.eig_step[(size_t)e] >= 0) {
                Model::StepData::ElemEigen ee;
                ee.elem = e;
                for (int c = 0; c < 6; c++) ee.e[c] = P.e0[(size_t)e][(size_t)c];
                ee.ramp = true;
                b.elem_eigen.push_back(ee);
            }
        b.added_strain_free.clear();
        b.added_with_strain.clear();
        b.amp_cloads.clear();
        b.cload_has_amp.clear();
        b.u_bc.clear();
        b.u_bc_amp.clear();
        b.out_times.clear();
        b.t0 = 0.0;
        b.dt0 = b.t_end > 0.0 ? b.t_end : 1.0;
        red.push_back(std::move(b));
        if (P.cut) {
            Model::StepData c = m.step_data[(size_t)P.ns - 1];
            c.amp_cloads.clear();
            c.cload_has_amp.clear();
            c.out_times.clear();
            c.t0 = red[0].t0 + (red[0].t_end > 0.0 ? red[0].t_end : 1.0);
            red.push_back(std::move(c));
        }
    }
    std::vector<Vec> F_red(red.size());
    const bool sf = prob.has_strain_free_births();
    if (sf) prob.am_set_births(&s0, birth_solve);
    Vec().swap(s0);
    NlSolveOpts ro = opt;
    std::vector<Vec> q_red(red.size());
    ro.on_step_end = [&](int s, const Vec &q) { if (s >= 0 && (size_t)s < q_red.size()) q_red[(size_t)s] = q; };
    ro.on_increment = nullptr;
    ro.wants_increment = nullptr;
    ro.keep_q = false;
    if (const char *e = std::getenv("FS_NL_AM_TOL")) if (std::atof(e) > 0.0) { ro.tol_f = std::atof(e); ro.tol_u = std::max(10.0 * ro.tol_f, 1e-6); }
    NlSolveOut nr;
    {
        struct Swap {
            Model &m;
            std::vector<Model::StepData> &sd;
            std::vector<Vec> &F;
            Swap(Model &m_, std::vector<Model::StepData> &sd_, std::vector<Vec> &F_) : m(m_), sd(sd_), F(F_) { m.step_data.swap(sd); m.F.swap(F); }
            ~Swap() { m.step_data.swap(sd); m.F.swap(F); }
        } swap(m, red, F_red);
        nr = solve_nonlinear(prob, ro);
    }
    const double t_final = now_s() - t0;
    if (q_red.empty() || q_red[0].empty() || (P.cut && q_red[1].empty())) fail("am-onesolve: the final solve gave no result");

    // 4. The steps for output: the sums of the offsets in the build, the final solve at its end and at the cut-off
    if (sf) prob.am_set_births(nullptr, birth_real);
    NlSolveOut out;
    out.floor_res = nr.floor_res;
    out.open_res = nr.open_res;
    out.open_incs = nr.open_incs;
    out.precond_builds = nr.precond_builds;
    out.precond_refreshes = nr.precond_refreshes;
    out.precond_rebuilds = nr.precond_rebuilds;
    out.t_residual = nr.t_residual;
    out.t_tangent = nr.t_tangent;
    out.t_precond = nr.t_precond;
    out.t_krylov = nr.t_krylov;
    out.equations = nr.equations;
    out.precond_info = nr.precond_info;
    std::fill(U.begin(), U.end(), 0.0);
    Vec q((size_t)m.nq(), 0.0);
    size_t k = 0;
    for (int s = 0; s < P.ns; s++) {
        const int r = s == P.n_build - 1 ? 0 : s == P.n_build ? 1 : -1;
        if (r < 0) {
            while (k < P.load_steps.size() && P.load_steps[k] <= s) add_offset(off[k++]);
            for (int n = 0; n < N; n++)
                for (int c = 0; c < 3; c++) q[3 * (size_t)m.qn[(size_t)n] + c] = U[3 * (size_t)n + c];
        }
        const Vec &qs = r < 0 ? q : q_red[(size_t)r];
        prob.begin_step(s);
        const auto &sd = m.step_data[(size_t)s];
        const double t_end = sd.t_end > 0.0 ? sd.t_end : 1.0;
        if (opt.on_increment && (!opt.wants_increment || opt.wants_increment(s, t_end, true))) opt.on_increment(s, t_end, true, qs);
        prob.set_step_end_q(s, qs);
        prob.end_step(s);
        if (opt.on_step_end) opt.on_step_end(s, qs);
        if (opt.keep_q) out.q.push_back(qs);
        const bool solved = r >= 0 && (size_t)r < nr.rel_res.size();
        out.rel_res.push_back(solved ? nr.rel_res[(size_t)r] : 0.0);
        out.incs_per_step.push_back(solved ? nr.incs_per_step[(size_t)r] : 0);
        out.cutbacks_per_step.push_back(solved ? nr.cutbacks_per_step[(size_t)r] : 0);
        out.newton_per_step.push_back(solved ? nr.newton_per_step[(size_t)r] : 0);
        out.krylov_per_step.push_back(solved ? nr.krylov_per_step[(size_t)r] : 0);
    }
    out.total_incs = nr.total_incs;
    out.total_cutbacks = nr.total_cutbacks;
    out.total_newton = nr.total_newton;
    out.total_krylov = nr.total_krylov;
    out.t_total = now_s() - t0;
    // the callers time a solve by its parts: the offsets' factors count as set-up, their solves, the Newton passes and
    // the output as solving
    out.t_precond += t_off;
    out.t_krylov += (t_birth - t_off) + (out.t_total - t_final);
    if (opt.verbose)
        std::fprintf(stderr, "am-onesolve: %d steps, %d offsets (band %d layers, largest %d dofs, %.2f GFLOP) %.3f s, births %.3f s, "
                             "%d Newton pass(es) per state (factors kept %.0f MB, %d made again %.3f s, last correction %.2e of |u|), "
                             "final solve %.3f s (%d Newton), output %.3f s\n",
                     P.ns, nls, band, max_dofs, flops * 1e-9, t_off, t_birth - t_off, newton, kept, remade, t_remake, corr_last,
                     t_final - t_birth, nr.total_newton, out.t_total - t_final);
    return out;
}

} // namespace fs
