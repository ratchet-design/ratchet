// C++ unit tests for the nonlinear solver: FD tangent checks of the materials, loads and contact, the coarse tangent and its refresh, the
// Krylov solvers, step cutback and rollback, plasticity and the AM build steps. Full list: NONLINEAR.md
#include "fastsolve.hpp"
#include "krylov.hpp"
#include "nonlinear.hpp"
#include "nl_solid.hpp"
#include "am_onesolve.hpp"
#include "nl_contact.hpp"
#include "nl_surface.hpp"
#include "nl_j2.hpp"
#include "tet10_kernel.h"
#include "thin_shell.hpp"
#include "spchol.hpp"
#include "tet10_text.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fs;

namespace {

#ifndef _WIN32
// The Windows call the tests use: "NAME=value" sets, "NAME=" removes.
int _putenv(const char *s)
{
    const std::string t = s;
    const size_t eq = t.find('=');
    const std::string name = t.substr(0, eq), value = t.substr(eq + 1);
    return value.empty() ? unsetenv(name.c_str()) : setenv(name.c_str(), value.c_str(), 1);
}
#endif

void check(bool cond, const std::string &msg)
{
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

// Write a temporary deck file and read it back through read_deck()
Model build_deck_model(const std::string &text)
{
    static int counter = 0;
    const std::string path = "tmp_nl_unit_deck_" + std::to_string(++counter) + ".inp";
    {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + path);
        f << text;
    }
    Deck d = read_deck(path);
    std::remove(path.c_str());
    return build_model(d);
}

// Build a single distorted, curved C3D10 element (mid-side nodes bowed off edge midpoints)
std::string curved_tet_deck(const std::string &mat_card, const std::string &step_extra = "")
{
    std::ostringstream ss;
    ss << "*NODE\n"
       << "1, 0.0, 0.0, 0.0\n"
       << "2, 1.15, 0.12, -0.05\n"
       << "3, 0.08, 1.05, 0.09\n"
       << "4, -0.06, 0.11, 1.18\n"
       // Curved mid-side nodes shifted ~3-4% off exact edge midpoints
       << "5, 0.59, 0.09, -0.01\n"
       << "6, 0.63, 0.61, 0.04\n"
       << "7, 0.02, 0.54, 0.06\n"
       << "8, -0.01, 0.07, 0.61\n"
       << "9, 0.56, 0.14, 0.59\n"
       << "10, 0.03, 0.60, 0.66\n"
       << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n"
       << "1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\n"
       << "*MATERIAL, NAME=MAT1\n"
       << mat_card
       << "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1\n"
       << "*BOUNDARY\n"
       << "1, 1, 3\n"
       << "2, 2, 3\n"
       << "3, 3, 3\n"
       << "*STEP, NLGEOM\n"
       << "*STATIC\n"
       << step_extra
       << "*CLOAD\n"
       << "4, 3, 10.0\n"
       << "*END STEP\n";
    return ss.str();
}

// Construct a large finite deformation + 55-degree rigid rotation + shear field on q (0 on fixed DOFs)
Vec make_large_deform_q(const Model &m)
{
    const double ang = 55.0 * 3.14159265358979323846 / 180.0;
    const double ca = std::cos(ang), sa = std::sin(ang);
    const double cb = std::cos(0.35), sb = std::sin(0.35);
    Vec q((size_t)m.nq(), 0.0);
    for (int p = 0; p < m.nq_nodes; p++) {
        const double *X = &m.X[3 * (size_t)m.keep[p]];
        // Apply deformation gradient F0 = [[1.22, 0.15, -0.08], [0.09, 0.91, 0.14], [-0.06, 0.11, 1.18]]
        double x1 = 1.22 * X[0] + 0.15 * X[1] - 0.08 * X[2] + 0.04 * X[0] * X[1];
        double y1 = 0.09 * X[0] + 0.91 * X[1] + 0.14 * X[2] - 0.03 * X[1] * X[2];
        double z1 = -0.06 * X[0] + 0.11 * X[1] + 1.18 * X[2] + 0.035 * X[0] * X[2];
        // Rotate around z by ang, then around x by 0.35 rad
        double xr = ca * x1 - sa * y1;
        double yr = sa * x1 + ca * y1;
        double zr = z1;
        double yr2 = cb * yr - sb * zr;
        double zr2 = sb * yr + cb * zr;
        double u[3] = {xr - X[0], yr2 - X[1], zr2 - X[2]};
        for (int i = 0; i < 3; i++) {
            const int idx = 3 * p + i;
            q[idx] = m.fixed[idx] ? 0.0 : u[i];
        }
    }
    return q;
}

Vec make_rand_free_vec(const Model &m, uint64_t seed)
{
    Vec v((size_t)m.nq(), 0.0);
    for (int i = 0; i < m.nq(); i++) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        v[i] = m.fixed[i] ? 0.0 : ((double)(seed >> 11) / 9007199254740992.0 - 0.5);
    }
    return v;
}

// Asymmetry of K on two vectors: |w'Kv - v'Kw| / |w'Kv|
double sym_error(const LinOp &K, const Vec &v, const Vec &w)
{
    Vec kv, kw;
    K.apply(v, kv);
    K.apply(w, kw);
    const double wKv = blas::dot(w, kv), vKw = blas::dot(v, kw);
    return std::fabs(wKv - vKw) / std::max(std::fabs(wKv), 1e-30);
}

// K v, the tangent at q, against central differences of f_int along v, on the free dofs. Leaves the problem at q - eps v.
double fd_error(NlSolidProblem &prob, const Model &m, const LinOp &K, const Vec &q, const Vec &v, double lam, const std::string &label)
{
    const double eps = 1e-7;
    Vec kv, qp(q.size()), qm(q.size()), fip, fep, fim, fem;
    K.apply(v, kv);
    for (size_t i = 0; i < q.size(); i++) { qp[i] = q[i] + eps * v[i]; qm[i] = q[i] - eps * v[i]; }
    check(prob.eval_residual(qp, lam, fip, fep), label + ": FD +eps failed");
    check(prob.eval_residual(qm, lam, fim, fem), label + ": FD -eps failed");
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < m.nq(); i++) {
        if (m.fixed[i]) continue;
        const double fd = (fip[i] - fim[i]) / (2.0 * eps);
        err2 += (kv[i] - fd) * (kv[i] - fd);
        ref2 += kv[i] * kv[i];
    }
    return std::sqrt(err2 / std::max(ref2, 1e-30));
}

// The diagonal dg against K e_i, on all dofs; with dg3 also the 3 x 3 blocks of the nodes without a fixed dof, into *d3_err.
double diag_error(const LinOp &K, const Vec &dg, const Model *m = nullptr, const Vec *dg3 = nullptr, double *d3_err = nullptr)
{
    double d_err = 0.0, blk[3][3];
    for (size_t i = 0; i < dg.size(); i++) {
        Vec ei(dg.size(), 0.0), kei;
        ei[i] = 1.0;
        K.apply(ei, kei);
        d_err = std::max(d_err, std::fabs(dg[i] - kei[i]) / std::max(std::fabs(kei[i]), 1e-30));
        if (!dg3) continue;
        const size_t p = 3 * (i / 3);
        for (int r = 0; r < 3; r++) blk[r][i % 3] = kei[p + r];
        if (i % 3 < 2 || m->fixed[p] || m->fixed[p + 1] || m->fixed[p + 2]) continue;
        const double *b3 = &(*dg3)[2 * p];
        const double scale = std::max({std::fabs(blk[0][0]), std::fabs(blk[1][1]), std::fabs(blk[2][2]), 1e-30});
        const double want[6] = {blk[0][0], blk[1][1], blk[2][2], blk[0][1], blk[1][2], blk[0][2]};
        for (int k = 0; k < 6; k++) *d3_err = std::max(*d3_err, std::fabs(b3[k] - want[k]) / scale);
    }
    return d_err;
}

// Coarse Galerkin identity Kc vc == P' K P vc, on the free coarse dofs
double galerkin_error(const Model &m, const Coarse &co, const LinOp &K, const LinOp &Kc, const Vec &vc)
{
    Vec kc_vc, vf, kvf, pt_kvf;
    Kc.apply(vc, kc_vc);
    co.prolong(vc, vf);
    for (int i = 0; i < m.nq(); i++) if (m.fixed[i]) vf[i] = 0.0;
    K.apply(vf, kvf);
    for (int i = 0; i < m.nq(); i++) if (m.fixed[i]) kvf[i] = 0.0;
    co.restrict_to(kvf, pt_kvf);
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < co.mc.nq(); i++) {
        if (co.mc.fixed[i]) continue;
        err2 += (kc_vc[i] - pt_kvf[i]) * (kc_vc[i] - pt_kvf[i]);
        ref2 += pt_kvf[i] * pt_kvf[i];
    }
    return std::sqrt(err2 / std::max(ref2, 1e-30));
}

// The product in double from the tangent state a solve keeps (single precision, 16 bits for a law) against the one from the
// state the other tests check: it may be off by the rounding of what is kept, and it has to be as symmetric.
void test_product_from_kept_state()
{
    const struct { const char *mat; double limit, sym; } cases[] = {
        {"*ELASTIC\n1000.0, 0.3\n", 1e-7, 1e-12},
        {"*HYPERELASTIC, NEO HOOKE\n200.0, 0.001\n", 1e-7, 1e-12},
        {"*HYPERELASTIC, YEOH\n100., -5., 2., 0.002, 1e-5, 1e-8\n", 1e-4, 1e-6},
        {"*HYPERELASTIC, OGDEN, N=3\n150., 1.3, 20., -2., 1., 5., 1e-4, 1e-8\n1e-12\n", 1e-4, 1e-6},
        {"*ELASTIC\n1000.0, 0.3\n*PLASTIC, HARDENING=KINEMATIC\n5., 0.\n25., 0.1\n60., 1.\n", 1e-4, 1e-6}};
    for (const auto &c : cases) {
        Model m = build_deck_model(curved_tet_deck(c.mat));
        const Vec q = make_large_deform_q(m), v = make_rand_free_vec(m, 123456789ULL), w = make_rand_free_vec(m, 987654321ULL);
        Vec kv[2], kw[2];
        for (int exact = 0; exact < 2; exact++) {
            _putenv(exact ? "FS_NL_F64_STATE=1" : "FS_NL_F64_STATE=0");
            NlSolidProblem prob(m);
            prob.begin_step(0);
            Vec fi, fe;
            check(prob.eval_residual(q, 1.0, fi, fe), "eval_residual failed at deformed state");
            const LinOp &KT = prob.update_tangent(q, 1.0);
            KT.apply(v, kv[exact]);
            KT.apply(w, kw[exact]);
        }
        double err2 = 0.0;
        for (size_t i = 0; i < v.size(); i++) err2 += (kv[0][i] - kv[1][i]) * (kv[0][i] - kv[1][i]);
        const double rel = std::sqrt(err2 / blas::dot(kv[1], kv[1]));
        const double wKv = blas::dot(w, kv[0]), vKw = blas::dot(v, kw[0]);
        const double sym = std::fabs(wKv - vKw) / std::max(std::fabs(wKv), 1e-30);
        std::printf("  [PASS] product from the kept state: rel_err = %.3e, sym_err = %.3e\n", rel, sym);
        check(rel < c.limit, "product from the kept state is off by " + std::to_string(rel));
        check(sym < c.sym, "product from the kept state is not symmetric: " + std::to_string(sym));
    }
}

void test_fd_tangent_svk()
{
    Model m = build_deck_model(curved_tet_deck("*ELASTIC\n1000.0, 0.3\n"));
    NlSolidProblem prob(m);
    prob.begin_step(0);

    Vec q = make_large_deform_q(m);
    Vec fi, fe;
    check(prob.eval_residual(q, 1.0, fi, fe), "SVK eval_residual failed at deformed state");
    const LinOp &KT = prob.update_tangent(q, 1.0);
    check(prob.tangent_is_symmetric(), "SVK tangent should be symmetric");

    Vec v = make_rand_free_vec(m, 123456789ULL);
    Vec w = make_rand_free_vec(m, 987654321ULL);

    // Symmetry check: w^T K_T v == v^T K_T w
    const double sym_err = sym_error(KT, v, w);
    check(sym_err < 1e-12, "SVK tangent symmetry error " + std::to_string(sym_err));

    // Central finite difference check on free DOFs
    const double rel_err = fd_error(prob, m, KT, q, v, 1.0, "SVK");
    std::printf("  [PASS] SVK curved C3D10 FD tangent rel_err = %.3e, sym_err = %.3e\n", rel_err, sym_err);
    check(rel_err < 1e-8, "SVK FD tangent error too large: " + std::to_string(rel_err));

    // Exact fine diagonal check
    prob.eval_residual(q, 1.0, fi, fe);
    prob.update_tangent(q, 1.0);
    const double d_err = diag_error(KT, prob.fine_diag());
    check(d_err < 1e-12, "SVK fine_diag mismatch: " + std::to_string(d_err));
}

void test_fd_tangent_neohookean()
{
    Model m = build_deck_model(curved_tet_deck("*HYPERELASTIC, NEO HOOKE\n150.0, 0.002\n"));
    NlSolidProblem prob(m);
    prob.begin_step(0);

    Vec q = make_large_deform_q(m);
    Vec fi, fe;
    check(prob.eval_residual(q, 1.0, fi, fe), "Neo-Hookean eval_residual failed");
    const LinOp &KT = prob.update_tangent(q, 1.0);

    Vec v = make_rand_free_vec(m, 555111222ULL);
    Vec w = make_rand_free_vec(m, 333777999ULL);

    const double sym_err = sym_error(KT, v, w);
    check(sym_err < 1e-12, "Neo-Hookean tangent symmetry error " + std::to_string(sym_err));

    const double rel_err = fd_error(prob, m, KT, q, v, 1.0, "NH");
    std::printf("  [PASS] Neo-Hookean curved C3D10 FD tangent rel_err = %.3e, sym_err = %.3e\n", rel_err, sym_err);
    check(rel_err < 1e-8, "Neo-Hookean FD tangent error too large: " + std::to_string(rel_err));
}

// The laws of nl_law.hpp: tangent against central differences, symmetry and diagonal, in a small and a large strain. The
// plastic ones after a first load that yields the other way, so the back stress and the state are not zero.
void test_fd_tangent_laws()
{
    const std::string iso = "*ELASTIC\n1000.0, 0.3\n", ortho = "*ELASTIC, TYPE=ENGINEERING CONSTANTS\n1000., 400., 250., 0.3, 0.2, 0.35, 300., 150.\n90., 20.\n";
    const std::string kin = "*PLASTIC, HARDENING=KINEMATIC\n5., 0.\n25., 0.1\n60., 1.\n", cyc = "*CYCLIC HARDENING\n5., 0.\n11., 0.2\n14., 2.\n";
    const struct { const char *name; std::string card; bool plastic, small; } laws[] = {
        {"Mooney-Rivlin", "*HYPERELASTIC, MOONEY-RIVLIN\n80., 20., 0.002\n", false, false},
        {"Yeoh", "*HYPERELASTIC, YEOH\n100., -5., 2., 0.002, 1e-5, 1e-8\n", false, false},
        {"Ogden", "*HYPERELASTIC, OGDEN, N=2\n150., 1.8, 20., -2.5, 0.002, 4e-6\n", false, false},
        {"Neo-Hookean, one pressure", "*HYPERELASTIC, NEO HOOKEAN\n100., 1e-4\n", false, false},
        {"Ogden, one pressure", "*HYPERELASTIC, OGDEN, N=3\n150., 1.3, 20., -2., 1., 5., 1e-4, 1e-8\n1e-12\n", false, false},
        {"orthotropic", ortho, false, false},
        {"kinematic", iso + kin, true, false},
        {"kinematic", iso + kin, true, true},
        {"combined", iso + "*PLASTIC, HARDENING=COMBINED\n5., 0.\n25., 0.1\n60., 1.\n" + cyc, true, false},
        {"combined", iso + "*PLASTIC, HARDENING=COMBINED\n5., 0.\n25., 0.1\n60., 1.\n" + cyc, true, true},
    };
    for (const auto &l : laws) {
        std::string deck = curved_tet_deck(l.card);
        if (l.small) deck.replace(deck.find("*STEP, NLGEOM"), 13, "*STEP");
        Model m = build_deck_model(deck);
        check(m.has_law, std::string(l.name) + ": the law is not used");
        NlSolidProblem prob(m);
        prob.begin_step(0);
        Vec q = make_large_deform_q(m), fi, fe;
        if (l.small) { q = make_rand_free_vec(m, 4711ULL); for (double &v : q) v *= 0.05; }
        if (l.plastic) {
            Vec q0 = q;
            for (double &v : q0) v *= -0.3;
            check(prob.eval_residual(q0, 1.0, fi, fe), std::string(l.name) + ": first load");
            prob.commit_state();
        }
        check(prob.eval_residual(q, 1.0, fi, fe), std::string(l.name) + ": eval_residual");
        const LinOp &KT = prob.update_tangent(q, 1.0);
        Vec v = make_rand_free_vec(m, 555111222ULL), w = make_rand_free_vec(m, 333777999ULL), kv, kw;
        KT.apply(v, kv);
        KT.apply(w, kw);
        const double sym = std::fabs(blas::dot(w, kv) - blas::dot(v, kw)) / std::fabs(blas::dot(v, kv));
        const Vec dg = prob.fine_diag();
        double d_err = 0.0;
        for (int i = 0; i < m.nq(); i++) {
            Vec ei((size_t)m.nq(), 0.0), ke;
            ei[(size_t)i] = 1.0;
            KT.apply(ei, ke);
            d_err = std::max(d_err, std::fabs(dg[(size_t)i] - ke[(size_t)i]) / std::fabs(ke[(size_t)i]));
        }
        const double eps = 1e-6;
        Vec qp(q), qm(q), fip, fim;
        for (size_t i = 0; i < q.size(); i++) { qp[i] += eps * v[i]; qm[i] -= eps * v[i]; }
        check(prob.eval_residual(qp, 1.0, fip, fe) && prob.eval_residual(qm, 1.0, fim, fe), std::string(l.name) + ": eval_residual beside the state");
        double err2 = 0.0, ref2 = 0.0;
        for (int i = 0; i < m.nq(); i++) {
            if (m.fixed[(size_t)i]) continue;
            const double fd = (fip[(size_t)i] - fim[(size_t)i]) / (2.0 * eps);
            err2 += (kv[(size_t)i] - fd) * (kv[(size_t)i] - fd);
            ref2 += fd * fd;
        }
        const double err = std::sqrt(err2 / ref2);
        std::printf("  %s%s: tangent %.1e, symmetry %.1e, diagonal %.1e\n", l.name, l.small ? ", small strain" : "", err, sym, d_err);
        check(err < 1e-5 && sym < 1e-6 && d_err < 1e-5, std::string(l.name) + ": tangent");
    }
}

void test_fd_tangent_follower_pressure()
{
    Model m = build_deck_model(curved_tet_deck("*ELASTIC\n1000.0, 0.3\n", "*DLOAD\n1, P3, 120.0\n1, P4, -75.0\n"));
    NlSolidProblem prob(m);
    prob.begin_step(0);
    check(!prob.tangent_is_symmetric(), "Follower pressure tangent must report non-symmetric");

    Vec q = make_large_deform_q(m);
    Vec fi, fe;
    check(prob.eval_residual(q, 0.8, fi, fe), "Follower eval_residual failed");
    const LinOp &KT = prob.update_tangent(q, 0.8);

    Vec v = make_rand_free_vec(m, 42424242ULL);
    Vec kv;
    KT.apply(v, kv);

    // K_T = d(f_int - f_ext)/du
    const double eps = 1e-7;
    Vec qp(q.size()), qm(q.size()), fip, fep, fim, fem;
    for (size_t i = 0; i < q.size(); i++) { qp[i] = q[i] + eps * v[i]; qm[i] = q[i] - eps * v[i]; }
    check(prob.eval_residual(qp, 0.8, fip, fep), "Follower FD +eps failed");
    check(prob.eval_residual(qm, 0.8, fim, fem), "Follower FD -eps failed");

    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < m.nq(); i++) {
        if (m.fixed[i]) continue;
        const double fd = ((fip[i] - fep[i]) - (fim[i] - fem[i])) / (2.0 * eps);
        err2 += (kv[i] - fd) * (kv[i] - fd);
        ref2 += kv[i] * kv[i];
    }
    const double rel_err = std::sqrt(err2 / std::max(ref2, 1e-30));
    std::printf("  [PASS] Follower *DLOAD P3/P4 curved C3D10 FD tangent rel_err = %.3e\n", rel_err);
    check(rel_err < 1e-8, "Follower pressure FD tangent error too large: " + std::to_string(rel_err));

    // The symmetric part of the pressure's stiffness: symmetric, and load_skew is what it leaves out
    prob.symmetric_loads(true);
    check(prob.tangent_is_symmetric(), "Symmetric part of the pressure's stiffness");
    const LinOp &KS = prob.update_tangent(q, 0.8);
    const Vec w = make_rand_free_vec(m, 777ULL);
    Vec sv, sw;
    KS.apply(v, sv);
    KS.apply(w, sw);
    const double skew = prob.load_skew(v);
    double left = 0.0, wv = 0.0, vw = 0.0;
    for (int i = 0; i < m.nq(); i++) {
        if (m.fixed[i]) continue;
        left += (kv[i] - sv[i]) * (kv[i] - sv[i]);
        wv += w[i] * sv[i];
        vw += v[i] * sw[i];
    }
    left = std::sqrt(left);
    std::printf("  [PASS] Follower *DLOAD, symmetric part: symmetry %.1e, left out %.6e and %.6e\n", std::fabs(wv - vw) / std::fabs(wv), left, skew);
    check(std::fabs(wv - vw) <= 1e-6 * std::fabs(wv) && left > 0.0 && std::fabs(left - skew) <= 1e-4 * left, "Symmetric part of the pressure's stiffness is wrong");
}

// Generate a structured nx x ny x nz hex mesh split into 5 C3D10 tets per hex (matching corner/edge sharing)
std::string block_c3d10_mesh(int nx, int ny, int nz, double Lx, double Ly, double Lz)
{
    const int gx = 2 * nx + 1, gy = 2 * ny + 1, gz = 2 * nz + 1;
    auto nid = [&](int i, int j, int k) { return (i * gy + j) * gz + k + 1; };
    std::ostringstream ss;
    ss << "*NODE\n";
    for (int i = 0; i < gx; i++)
        for (int j = 0; j < gy; j++)
            for (int k = 0; k < gz; k++)
                ss << nid(i, j, k) << ", " << (Lx * i / (gx - 1)) << ", " << (Ly * j / (gy - 1)) << ", " << (Lz * k / (gz - 1)) << "\n";
    ss << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n";
    put_block5(ss, nx, ny, nz, nid, [&](int i, int j, int k, double x[3]) {
        x[0] = Lx * i / (gx - 1); x[1] = Ly * j / (gy - 1); x[2] = Lz * k / (gz - 1);
    });
    return ss.str();
}

std::string block_c3d10_deck(int nx, int ny, int nz, double Lx, double Ly, double Lz)
{
    const int gx = 2 * nx + 1, gy = 2 * ny + 1, gz = 2 * nz + 1;
    auto nid = [&](int i, int j, int k) { return (i * gy + j) * gz + k + 1; };
    std::ostringstream ss;
    ss << block_c3d10_mesh(nx, ny, nz, Lx, Ly, Lz)
       << "*NSET, NSET=FIX\n";
    for (int j = 0; j < gy; j++)
        for (int k = 0; k < gz; k++) ss << nid(0, j, k) << "\n";
    ss << "*MATERIAL, NAME=MAT1\n*ELASTIC\n2000.0, 0.3\n"
       << "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1\n"
       << "*BOUNDARY\nFIX, 1, 3\n"
       << "*STEP, NLGEOM\n*STATIC\n*CLOAD\n" << nid(gx - 1, gy - 1, gz - 1) << ", 3, 1.0\n*END STEP\n";
    return ss.str();
}

// Orthotropic *ELASTIC in small strain goes through AnisoContributor, whose tangent is applied four elements at a time:
// K v against central differences of the residual (linear, so they agree to round-off), on more elements than one block
// of four so the left-over lanes are used too.
void test_aniso_tangent_small_strain()
{
    const std::string ortho = "*ELASTIC, TYPE=ENGINEERING CONSTANTS\n1000., 400., 250., 0.3, 0.2, 0.35, 300., 150.\n90., 20.\n";
    std::string deck = block_c3d10_deck(3, 2, 1, 3.0, 2.0, 1.0);
    deck.replace(deck.find("*ELASTIC\n2000.0, 0.3\n"), 21, ortho);
    deck.replace(deck.find("*STEP, NLGEOM"), 13, "*STEP");
    Model m = build_deck_model(deck);
    check(m.n_elems % 4 != 0, "orthotropic small strain: the mesh has to leave lanes over");
    check(m.has_aniso && !m.has_law, "orthotropic small strain: AnisoContributor is not used");
    NlSolidProblem prob(m);
    prob.begin_step(0);
    Vec q = make_rand_free_vec(m, 4711ULL), fi, fe;
    for (double &x : q) x *= 0.05;
    check(prob.eval_residual(q, 1.0, fi, fe), "orthotropic small strain: eval_residual");
    const LinOp &KT = prob.update_tangent(q, 1.0);
    Vec v = make_rand_free_vec(m, 555111222ULL), kv;
    KT.apply(v, kv);
    const double eps = 1e-3;
    Vec qp(q), qm(q), fip, fim;
    for (size_t i = 0; i < q.size(); i++) { qp[i] += eps * v[i]; qm[i] -= eps * v[i]; }
    check(prob.eval_residual(qp, 1.0, fip, fe) && prob.eval_residual(qm, 1.0, fim, fe), "orthotropic small strain: eval_residual beside the state");
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < m.nq(); i++) {
        if (m.fixed[(size_t)i]) continue;
        const double fd = (fip[(size_t)i] - fim[(size_t)i]) / (2.0 * eps);
        err2 += (kv[(size_t)i] - fd) * (kv[(size_t)i] - fd);
        ref2 += fd * fd;
    }
    const double err = std::sqrt(err2 / ref2);
    std::printf("  [PASS] orthotropic small strain tangent (four elements at a time) rel_err = %.1e\n", err);
    check(err < 1e-9, "orthotropic small strain tangent: " + std::to_string(err));
}

void test_coarse_tangent_and_amg_refresh()
{
    Model m = build_deck_model(block_c3d10_deck(3, 2, 2, 3.0, 1.0, 1.0));
    Coarse co = build_coarse(m);
    NlSolidProblem prob(m);
    prob.begin_step(0);

    // Build initial coarse tangent at u = 0
    Vec q0((size_t)m.nq(), 0.0), fi, fe;
    check(prob.eval_residual(q0, 1.0, fi, fe), "coarse test u=0 residual failed");
    prob.update_tangent(q0, 1.0);
    Csr Kc0 = prob.assemble_coarse_tangent(co, false);
    OrderedAmg amg(Kc0, co.mc, false);
    check(amg.ok(), "initial OrderedAmg build failed");

    // Deform mesh with smooth large finite bending + stretch + twist vanishing on x=0 (so J > 0 everywhere)
    Vec q1((size_t)m.nq(), 0.0);
    for (int p = 0; p < m.nq_nodes; p++) {
        const double *X = &m.X[3 * (size_t)m.keep[p]];
        const double s = X[0] / 3.0; // 0 at fixed end, 1 at free end
        const double theta = 0.45 * s;
        const double y0 = X[1] - 0.5, z0 = X[2] - 0.5;
        const double yr = std::cos(theta) * y0 - std::sin(theta) * z0 + 0.5;
        const double zr = std::sin(theta) * y0 + std::cos(theta) * z0 + 0.5;
        const double u[3] = {
            0.12 * X[0] - 0.15 * s * s * z0,
            (yr - X[1]) + 0.08 * s * s,
            (zr - X[2]) + 0.40 * s * s
        };
        for (int i = 0; i < 3; i++) {
            const int idx = 3 * p + i;
            q1[idx] = m.fixed[idx] ? 0.0 : u[i];
        }
    }
    check(prob.eval_residual(q1, 1.0, fi, fe), "coarse test u=q1 residual failed");
    const LinOp &KT = prob.update_tangent(q1, 1.0);
    Csr Kc1 = prob.assemble_coarse_tangent(co, false);

    check(Kc0.ptr == Kc1.ptr && Kc0.col == Kc1.col, "Kc0 and Kc1 sparsity patterns must match identically");

    // Check Galerkin identity: Kc1 * vc == P^T * K_T * P * vc on free coarse DOFs
    const Vec vc = make_rand_free_vec(co.mc, 777888999ULL);
    const double gal_err = galerkin_error(m, co, KT, Kc1, vc);
    check(gal_err < 1e-11, "Coarse Galerkin identity P^T K_T P == Kc failed: " + std::to_string(gal_err));

    const Vec wc = make_rand_free_vec(co.mc, 999888777ULL);
    const double sym_err = sym_error(Kc1, vc, wc);
    check(sym_err < 1e-12, "Kc1 symmetry error: " + std::to_string(sym_err));

    // Check OrderedAmg::refresh() reuses hierarchy & factor seamlessly!
    check(amg.refresh(Kc1), "OrderedAmg::refresh(Kc1) returned false");
    Vec rhs, sol((size_t)co.mc.nq(), 0.0);
    Kc1.apply(vc, rhs);
    KrylovOpts ko;
    ko.tol = 1e-10;
    ko.maxiter = 50;
    KrylovResult kr = fgmres(Kc1, &amg, rhs, sol, ko);
    check(kr.converged && kr.iters <= 10, "Refreshed OrderedAmg solve failed or slow: iters=" + std::to_string(kr.iters));
    std::printf("  [PASS] Coarse tet4 Galerkin err = %.3e, sym = %.3e, Amg::refresh() ok (solve in %d iters)\n",
                gal_err, sym_err, kr.iters);
}

// Synthetic dense operator for FGMRES / MINRES unit tests
struct DenseOp : LinOp {
    int n;
    std::vector<double> A;
    DenseOp(int n_, std::vector<double> A_) : n(n_), A(std::move(A_)) {}
    int size() const override { return n; }
    void apply(const Vec &x, Vec &y) const override
    {
        y.assign((size_t)n, 0.0);
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int j = 0; j < n; j++) s += A[(size_t)i * (size_t)n + j] * x[j];
            y[i] = s;
        }
    }
};

struct DiagPrecond : LinOp {
    Vec d;
    explicit DiagPrecond(Vec d_) : d(std::move(d_)) {}
    int size() const override { return (int)d.size(); }
    void apply(const Vec &x, Vec &y) const override
    {
        y.resize(d.size());
        for (size_t i = 0; i < d.size(); i++) y[i] = d[i] * x[i];
    }
};

// fcg tells a negative curvature of A from a stop that says nothing of A (PHY-08): the buckle check trusts only the first
void test_fcg_negative_curvature()
{
    const int n = 6;
    std::vector<double> spd((size_t)n * n, 0.0), ind((size_t)n * n, 0.0);
    for (int i = 0; i < n; i++) {
        spd[(size_t)i * n + i] = 2.0 + i;
        ind[(size_t)i * n + i] = i == n - 1 ? -1.0 : 1.0 + i;
    }
    Vec b((size_t)n, 1.0), x;
    KrylovOpts ko;
    ko.tol = 1e-10;
    ko.maxiter = 50;
    // SPD A with a preconditioner that is not positive: d'r < 0 at the first step, a stop that is no curvature of A
    const DenseOp A(n, spd);
    const DiagPrecond Mneg(Vec((size_t)n, -1.0));
    KrylovResult kr = fcg(A, &Mneg, b, x, ko, 1);
    check(kr.breakdown && !kr.converged && !kr.negative, "fcg: a non-positive preconditioner on an SPD A was taken for negative curvature");
    // the same A without it converges
    kr = fcg(A, nullptr, b, x, ko, 1);
    check(kr.converged && !kr.breakdown && !kr.negative, "fcg: an SPD diagonal A did not converge");
    // an indefinite A and a load mostly along its negative eigenvector: p'Ap = 0.15 - 1 < 0 at the first step
    const DenseOp B(n, ind);
    Vec bn((size_t)n, 0.1);
    bn[(size_t)n - 1] = 1.0;
    kr = fcg(B, nullptr, bn, x, ko, 1);
    check(kr.breakdown && kr.negative, "fcg: the negative curvature of an indefinite A was not flagged");
    std::printf("  [PASS] fcg: negative curvature told from a stop of the preconditioner\n");
}

void test_fgmres_and_minres()
{
    const int n = 40;
    // 1. Strongly non-symmetric operator for FGMRES(15)
    std::vector<double> Ans((size_t)n * n, 0.0);
    Vec x_true((size_t)n), diag_inv((size_t)n);
    for (int i = 0; i < n; i++) {
        x_true[i] = std::sin(0.3 * (i + 1)) + 0.5;
        const double d = 4.0 + 0.25 * i;
        Ans[(size_t)i * n + i] = d;
        diag_inv[i] = 1.0 / d;
        if (i + 1 < n) Ans[(size_t)i * n + (i + 1)] = -1.7;
        if (i > 0) Ans[(size_t)i * n + (i - 1)] = 0.85;
        if (i + 3 < n) Ans[(size_t)i * n + (i + 3)] = 0.4;
    }
    DenseOp OpNS(n, Ans);
    DiagPrecond Mns(diag_inv);
    Vec bns;
    OpNS.apply(x_true, bns);

    Vec x0((size_t)n, 0.0);
    KrylovOpts ko;
    ko.tol = 1e-11;
    ko.restart = 15;
    ko.maxiter = 200;
    KrylovResult r1 = fgmres(OpNS, &Mns, bns, x0, ko);
    check(r1.converged && r1.rel_res <= 1e-11, "FGMRES non-symmetric failed");
    double xerr = 0.0;
    for (int i = 0; i < n; i++) xerr = std::max(xerr, std::fabs(x0[i] - x_true[i]));
    check(xerr < 1e-9, "FGMRES solution error too large: " + std::to_string(xerr));

    // Test non-zero initial guess (close to solution -> fewer iterations)
    Vec x_warm = x_true;
    for (int i = 0; i < n; i++) x_warm[i] += 1e-4 * ((i % 2) ? 1.0 : -1.0);
    ko.use_initial_guess = true;
    KrylovResult r1w = fgmres(OpNS, &Mns, bns, x_warm, ko);
    check(r1w.converged && r1w.iters < r1.iters, "FGMRES warm initial guess did not save iterations");

    // 2. Symmetric INDEFINITE operator (half negative, half positive eigenvalues) for MINRES + FGMRES
    std::vector<double> Aind((size_t)n * n, 0.0);
    Vec d_spd((size_t)n);
    for (int i = 0; i < n; i++) {
        const double d = (i < n / 2) ? -(3.0 + 0.5 * i) : (3.0 + 0.4 * (i - n / 2));
        Aind[(size_t)i * n + i] = d;
        d_spd[i] = 1.0 / std::fabs(d);
        if (i + 1 < n) {
            Aind[(size_t)i * n + (i + 1)] = 0.6;
            Aind[(size_t)(i + 1) * n + i] = 0.6;
        }
    }
    DenseOp OpInd(n, Aind);
    DiagPrecond Mind(d_spd);
    Vec bind;
    OpInd.apply(x_true, bind);

    Vec xm((size_t)n, 0.0);
    ko.use_initial_guess = false;
    ko.maxiter = 200;
    KrylovResult rm = minres(OpInd, &Mind, bind, xm, ko);
    check(rm.converged && rm.rel_res <= 1e-11, "MINRES indefinite failed: " + rm.note);
    double xmerr = 0.0;
    for (int i = 0; i < n; i++) xmerr = std::max(xmerr, std::fabs(xm[i] - x_true[i]));
    check(xmerr < 1e-9, "MINRES solution error too large: " + std::to_string(xmerr));

    Vec xf((size_t)n, 0.0);
    KrylovResult rf = fgmres(OpInd, &Mind, bind, xf, ko);
    check(rf.converged && rf.rel_res <= 1e-11, "FGMRES indefinite failed");

    // 3. Eisenstat-Walker forcing term check
    EisenstatWalker ew;
    ew.reset(1e-2);
    const double e0 = ew.next(1.0, 1e-6);
    const double e1 = ew.next(1e-1, 1e-6);
    const double e2 = ew.next(1e-3, 1e-6);
    check(e0 == 1e-2 && e1 <= e0 && e2 < e1 && e2 >= ew.eta_min, "Eisenstat-Walker forcing terms did not tighten properly");

    std::printf("  [PASS] FGMRES non-sym (%d it, warm %d it), MINRES indef (%d it, err=%.2e), FGMRES indef (%d it)\n",
                r1.iters, r1w.iters, rm.iters, xmerr, rf.iters);
}

// Wrapper around NlSolidProblem that forces eval_residual failure whenever a single increment jump
// exceeds max_jump, verifying cutback & exact committed/trial state rollback.
class CutbackTestProblem : public NonlinearProblem {
public:
    NlSolidProblem inner;
    double max_lambda_jump;
    double committed_lambda = 0.0;
    double trial_lambda = 0.0;
    int commits = 0, rollbacks = 0;

    CutbackTestProblem(const Model &m, double max_jump) : inner(m), max_lambda_jump(max_jump) {}

    int nq() const override { return inner.nq(); }
    const Model &model() const override { return inner.model(); }
    void begin_step(int s) override { inner.begin_step(s); committed_lambda = 0.0; trial_lambda = 0.0; }
    bool is_linear_step(int s) const override { return inner.is_linear_step(s); }
    void apply_dirichlet(double lf, Vec &q) const override { inner.apply_dirichlet(lf, q); }
    const std::vector<char> &step_fixed() const override { return inner.step_fixed(); }

    bool eval_residual(const Vec &q, double lf, Vec &fi, Vec &fe) override
    {
        trial_lambda = lf;
        if (lf - committed_lambda > max_lambda_jump + 1e-12) {
            return false; // Simulate element inversion / constitutive failure on too-large step
        }
        return inner.eval_residual(q, lf, fi, fe);
    }

    const LinOp &update_tangent(const Vec &q, double lf) override { return inner.update_tangent(q, lf); }
    const Vec &fine_diag() const override { return inner.fine_diag(); }
    double mean_diag() const override { return inner.mean_diag(); }
    bool tangent_is_symmetric() const override { return inner.tangent_is_symmetric(); }
    Csr assemble_coarse_tangent(const Coarse &co, bool spd) const override { return inner.assemble_coarse_tangent(co, spd); }

    void commit_state() override
    {
        inner.commit_state();
        committed_lambda = trial_lambda;
        commits++;
    }

    void rollback_state() override
    {
        inner.rollback_state();
        // Verify trial state matches committed state identically after rollback!
        const auto &sc = inner.committed_state();
        const auto &st = inner.trial_state();
        check(sc.size() == st.size(), "state buffer size mismatch");
        for (size_t i = 0; i < sc.size(); i++) {
            check(sc[i].J == st[i].J && sc[i].S[0] == st[i].S[0] && sc[i].F[0] == st[i].F[0],
                  "state_trial not cleanly restored to state_committed on rollback");
        }
        trial_lambda = committed_lambda;
        rollbacks++;
    }

    void compute_nodal_stress(const Vec &q, Vec &S) const override { inner.compute_nodal_stress(q, S); }
};

void test_forced_cutback_and_rollback()
{
    // Build a uniaxial NLGEOM single-tet deck with dt0 = 1.0, force cutbacks whenever dlambda > 0.35
    Model m = build_deck_model(curved_tet_deck("*ELASTIC\n1000.0, 0.25\n", "1.0, 1.0, 1e-4, 1.0\n"));
    CutbackTestProblem prob_cb(m, 0.35);
    NlSolidProblem prob_ref(m);

    NlSolveOpts opt;
    opt.tol_f = 1e-10;
    opt.tol_u = 1e-9;

    NlSolveOut r_cb = solve_nonlinear(prob_cb, opt);
    NlSolveOut r_ref = solve_nonlinear(prob_ref, opt);

    check(r_cb.total_cutbacks >= 1, "expected at least 1 cutback, got 0");
    check(prob_cb.rollbacks >= 1 && prob_cb.commits == r_cb.total_incs,
          "rollback/commit counters inconsistent");
    check(r_cb.total_incs >= 3, "expected >= 3 increments after cutback, got " + std::to_string(r_cb.total_incs));

    // Final converged solution must match un-cutback reference to < 1e-8!
    double diff = 0.0, norm = 0.0;
    for (size_t i = 0; i < r_cb.q[0].size(); i++) {
        diff = std::max(diff, std::fabs(r_cb.q[0][i] - r_ref.q[0][i]));
        norm = std::max(norm, std::fabs(r_ref.q[0][i]));
    }
    const double rel = diff / std::max(norm, 1e-30);
    std::printf("  [PASS] Forced cutback + state rollback (incs=%d, cutbacks=%d, rollbacks=%d, diff=%.2e)\n",
                r_cb.total_incs, r_cb.total_cutbacks, prob_cb.rollbacks, rel);
    check(rel < 1e-8, "Cutback solution differs from reference: " + std::to_string(rel));
}

void test_fd_tangent_plastic()
{
    const std::string mat_card =
        "*ELASTIC\n10000.0, 0.3\n"
        "*PLASTIC\n200.0, 0.0\n260.0, 0.05\n300.0, 0.15\n";

    for (int mode = 0; mode < 2; mode++) {
        const bool nlgeom = (mode == 1);
        std::string deck = curved_tet_deck(mat_card);
        if (!nlgeom) {
            const size_t pos = deck.find("*STEP, NLGEOM");
            deck.replace(pos, 13, "*STEP");
        }
        Model m = build_deck_model(deck);
        NlSolidProblem prob(m);
        prob.begin_step(0);
        check(prob.tangent_is_symmetric() == !nlgeom,
              std::string("plastic tangent_is_symmetric wrong for nlgeom=") + (nlgeom ? "1" : "0"));

        // Step 1: deform past yield and COMMIT so eps_p_n != 0 / Cp_inv_n != I / eq_p_n > 0!
        Vec q_big = make_large_deform_q(m);
        Vec q1(q_big.size(), 0.0), q2(q_big.size(), 0.0);
        const double sc1 = nlgeom ? 0.35 : 0.08;
        const double sc2 = nlgeom ? 0.65 : 0.14;
        Vec v_shift = make_rand_free_vec(m, 111222333ULL);
        for (size_t i = 0; i < q_big.size(); i++) {
            q1[i] = sc1 * q_big[i];
            q2[i] = sc2 * q_big[i] + (nlgeom ? 0.04 : 0.015) * v_shift[i];
        }
        Vec fi, fe;
        check(prob.eval_residual(q1, 0.5, fi, fe), "plastic step 1 eval_residual failed");
        prob.commit_state();
        for (const auto &st : prob.committed_state())
            check(st.eq_p > 1e-4, "expected all GPs to yield in plastic step 1");

        // Verify rollback restores committed plastic state identically
        check(prob.eval_residual(q2, 1.0, fi, fe), "plastic step 2 eval_residual failed");
        check(prob.trial_state()[0].eq_p > prob.committed_state()[0].eq_p, "expected further yielding in step 2");
        prob.rollback_state();
        for (size_t i = 0; i < prob.committed_state().size(); i++) {
            const auto &sc = prob.committed_state()[i];
            const auto &st = prob.trial_state()[i];
            check(sc.eq_p == st.eq_p && sc.eps_p[0] == st.eps_p[0] && sc.Cp_inv[0] == st.Cp_inv[0],
                  "plastic rollback did not restore committed state");
        }

        // Re-evaluate at q2, update tangent, check FD tangent, symmetry (if !nlgeom), fine_diag, and coarse Galerkin
        check(prob.eval_residual(q2, 1.0, fi, fe), "plastic q2 eval_residual failed");
        const LinOp &KT = prob.update_tangent(q2, 1.0);

        Vec v = make_rand_free_vec(m, nlgeom ? 918273645ULL : 546372819ULL);
        Vec w = make_rand_free_vec(m, nlgeom ? 192837465ULL : 564738291ULL);

        if (!nlgeom) {
            const double sym_err = sym_error(KT, v, w);
            check(sym_err < 1e-12, "small-strain plastic tangent symmetry error " + std::to_string(sym_err));
        }

        const double rel_err = fd_error(prob, m, KT, q2, v, 1.0, "plastic");
        std::printf("  [PASS] J2 plastic (%s) curved C3D10 FD tangent rel_err = %.3e\n",
                    nlgeom ? "Simo-1988 NLGEOM" : "small-strain", rel_err);
        check(rel_err < 1e-8, "plastic FD tangent error too large: " + std::to_string(rel_err));

        // Exact fine_diag check
        check(prob.eval_residual(q2, 1.0, fi, fe), "plastic re-eval failed");
        prob.update_tangent(q2, 1.0);
        const double d_err = diag_error(KT, prob.fine_diag());
        check(d_err < 1e-12, "plastic fine_diag mismatch: " + std::to_string(d_err));

        // Coarse Galerkin consistency check on small-strain plastic
        if (!nlgeom) {
            Coarse co = build_coarse(m);
            Csr Kc = prob.assemble_coarse_tangent(co, false);
            const double gal_err = galerkin_error(m, co, KT, Kc, make_rand_free_vec(co.mc, 314159265ULL));
            check(gal_err < 1e-11, "plastic coarse Galerkin error: " + std::to_string(gal_err));
            std::printf("  [PASS] J2 plastic coarse tet4 Galerkin err = %.3e\n", gal_err);
        }
    }
}

void test_tri6_projection_and_tie()
{
    // 1. Curved parabolic tri6 patch: z = 0.25 * (x^2 + y^2) on (0,0)-(1,0)-(0,1)
    // Nodes ordered so (x1-x0)x(x2-x0) = +z (inward), hence n_out points -z.
    double Xf[18];
    const double uv[6][2] = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {0.5, 0.0}, {0.5, 0.5}, {0.0, 0.5}};
    for (int a = 0; a < 6; a++) {
        const double x = uv[a][0], y = uv[a][1];
        Xf[3 * a + 0] = x;
        Xf[3 * a + 1] = y;
        Xf[3 * a + 2] = 0.25 * (x * x + y * y);
    }
    double x0[3], tx[3], te[3], n0[3];
    tri6_eval(Xf, 0.31, 0.42, x0, tx, te, n0);
    check(n0[2] < -0.5, "expected outward normal pointing -z on test patch");
    const double gap_true = 0.12;
    const double p_int[3] = {x0[0] + gap_true * n0[0], x0[1] + gap_true * n0[1], x0[2] + gap_true * n0[2]};
    Tri6Proj pr = tri6_closest_point(Xf, p_int);
    check(std::fabs(pr.xi - 0.31) < 1e-12 && std::fabs(pr.eta - 0.42) < 1e-12,
          "curved tri6 interior closest_point (xi,eta) inaccurate");
    check(std::fabs(pr.dist - gap_true) < 1e-12 && std::fabs(pr.signed_gap - gap_true) < 1e-12,
          "curved tri6 interior dist/signed_gap inaccurate");

    // Query point projecting onto curved hypotenuse edge (xi + eta = 1)
    double xe[3], txe[3], tee[3], ne[3];
    tri6_eval(Xf, 0.63, 0.37, xe, txe, tee, ne);
    const double p_edge[3] = {xe[0] + 0.15, xe[1] + 0.15, xe[2] - 0.05};
    Tri6Proj pre = tri6_closest_point(Xf, p_edge);
    check(pre.on_boundary && std::fabs(pre.xi + pre.eta - 1.0) < 1e-11,
          "curved tri6 edge closest_point did not land on hypotenuse");
    double x_chk[3], tx_c[3], te_c[3], n_c[3];
    tri6_eval(Xf, pre.xi, pre.eta, x_chk, tx_c, te_c, n_c);
    const double edge_t[3] = {te_c[0] - tx_c[0], te_c[1] - tx_c[1], te_c[2] - tx_c[2]};
    const double r_dot_et = (p_edge[0] - x_chk[0]) * edge_t[0] + (p_edge[1] - x_chk[1]) * edge_t[1] + (p_edge[2] - x_chk[2]) * edge_t[2];
    check(std::fabs(r_dot_et) < 1e-11, "curved tri6 edge optimality violated: " + std::to_string(r_dot_et));

    // 2. Two disconnected C3D10 tets coupled ONLY by *TIE (non-matching nodes on face S3, plane x+y+z=1)
    const std::string tie_deck =
        "*NODE\n"
        "1, 0.0, 0.0, 0.0\n"
        "2, 1.0, 0.0, 0.0\n"
        "3, 0.0, 1.0, 0.0\n"
        "4, 0.0, 0.0, 1.0\n"
        "5, 0.5, 0.0, 0.0\n"
        "6, 0.5, 0.5, 0.0\n"
        "7, 0.0, 0.5, 0.0\n"
        "8, 0.0, 0.0, 0.5\n"
        "9, 0.5, 0.0, 0.5\n"
        "10, 0.0, 0.5, 0.5\n"
        "11, 0.41, 0.31, 0.31\n"
        "12, 0.61, 0.21, 0.21\n"
        "13, 0.21, 0.61, 0.21\n"
        "14, 0.80, 0.80, 0.80\n"
        "15, 0.51, 0.26, 0.26\n"
        "16, 0.41, 0.41, 0.21\n"
        "17, 0.31, 0.46, 0.26\n"
        "18, 0.605, 0.555, 0.555\n"
        "19, 0.705, 0.505, 0.505\n"
        "20, 0.505, 0.705, 0.505\n"
        "*ELEMENT, TYPE=C3D10, ELSET=EALL\n"
        "1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\n"
        "2, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20\n"
        "*NSET, NSET=FIX\n1, 2, 3, 5, 6, 7\n"
        "*NSET, NSET=NSLAV\n11, 12, 13, 15, 16, 17\n"
        "*SURFACE, NAME=SMAST, TYPE=ELEMENT\n1, S3\n"
        "*SURFACE, NAME=SSLAV, TYPE=NODE\nNSLAV\n"
        "*TIE, NAME=T1, POSITION TOLERANCE=0.1\nSSLAV, SMAST\n"
        "*MATERIAL, NAME=M1\n*ELASTIC\n10000.0, 0.3\n"
        "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        "*BOUNDARY\nFIX, 1, 3\n"
        "*STEP, NLGEOM, INC=20\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n"
        "*CLOAD\n14, 1, 5.0\n14, 2, -3.0\n14, 3, 4.0\n"
        "*END STEP\n";

    Model m = build_deck_model(tie_deck);
    check(m.has_tie && m.ties.size() == 6, "expected 6 tied slave nodes, got " + std::to_string(m.ties.size()));
    for (const auto &tp : m.ties) {
        const double *xs = &m.X[3 * (size_t)tp.slave];
        check(std::fabs(xs[0] + xs[1] + xs[2] - 1.0) < 1e-12, "ADJUST=YES failed to project slave onto master face");
    }

    NlSolidProblem prob(m);
    prob.begin_step(0);
    check(prob.tangent_is_symmetric(), "*TIE tangent must be symmetric");

    Vec q = make_rand_free_vec(m, 424242ULL);
    for (double &v : q) v *= 0.02;
    Vec fi, fe;
    check(prob.eval_residual(q, 1.0, fi, fe), "tie eval_residual failed");
    const LinOp &KT = prob.update_tangent(q, 1.0);

    Vec v = make_rand_free_vec(m, 1234567ULL);
    Vec w = make_rand_free_vec(m, 7654321ULL);
    const double sym_err = sym_error(KT, v, w);
    check(sym_err < 1e-12, "tie tangent symmetry error: " + std::to_string(sym_err));

    const double rel_err = fd_error(prob, m, KT, q, v, 1.0, "tie");
    check(rel_err < 1e-8, "tie FD tangent error too large: " + std::to_string(rel_err));

    // Exact coarse tet4 Galerkin check P^T (K_elem + K_tie) P == Kc
    check(prob.eval_residual(q, 1.0, fi, fe), "tie re-eval failed");
    prob.update_tangent(q, 1.0);
    Coarse co = build_coarse(m);
    Csr Kc = prob.assemble_coarse_tangent(co, false);
    const double gal_err = galerkin_error(m, co, KT, Kc, make_rand_free_vec(co.mc, 999888777ULL));
    check(gal_err < 1e-11, "tie coarse Galerkin error: " + std::to_string(gal_err));

    // Full nonlinear solve of floating tied tet2 -> verify residual and AL tie gap < 1e-6!
    NlSolidProblem prob_solve(m);
    NlSolveOpts opt;
    opt.tol_f = 1e-7;
    opt.tol_u = 1e-6;
    NlSolveOut res = solve_nonlinear(prob_solve, opt);
    check(res.rel_res[0] < 1e-6, "tie solve residual too large: " + std::to_string(res.rel_res[0]));
    Vec u_sol;
    m.expand(res.q[0], u_sol);
    double max_tie_gap = 0.0, max_u = 0.0;
    for (double val : u_sol) max_u = std::max(max_u, std::fabs(val));
    for (const auto &tp : m.ties) {
        for (int d = 0; d < 3; d++) {
            double um = 0.0;
            for (int a = 0; a < 6; a++) um += tp.w[a] * u_sol[3 * (size_t)tp.master[a] + (size_t)d];
            max_tie_gap = std::max(max_tie_gap, std::fabs(u_sol[3 * (size_t)tp.slave + (size_t)d] - um));
        }
    }
    const double rel_gap = max_tie_gap / std::max(max_u, 1e-30);
    check(rel_gap < 1e-6, "tie AL gap too large: " + std::to_string(rel_gap));
    std::printf("  [PASS] Curved tri6 projection + *TIE (FD=%.2e, coarse_Gal=%.2e, AL_gap=%.2e)\n",
                rel_err, gal_err, rel_gap);
}

// Two disconnected curved C3D10 tets: master tet 1 has bowed curved face S3 near x+y+z=1;
// slave tet 2 sits opposing S3 and penetrates slightly into the interior of master S3 so
// finite-sliding curvature (k_ab, H, C) and rotation terms are all non-zero.
std::string make_contact_deck(const std::string &si_body, const std::string &cp_opts, bool node_slave)
{
    std::ostringstream ss;
    ss << "*NODE\n"
       // Master tet 1 (corners 1-4, midsides 5-10 with curved S3 face 2-4-3 + midsides 8,9,5 -> nodes 2,3,4,6,9,10)
       << "1, 0.0, 0.0, 0.0\n"
       << "2, 1.0, 0.0, 0.0\n"
       << "3, 0.0, 1.0, 0.0\n"
       << "4, 0.0, 0.0, 1.0\n"
       << "5, 0.5, 0.0, 0.0\n"
       << "6, 0.53, 0.52, 0.03\n"
       << "7, 0.0, 0.5, 0.0\n"
       << "8, 0.0, 0.0, 0.5\n"
       << "9, 0.52, 0.03, 0.53\n"
       << "10, 0.03, 0.53, 0.52\n"
       // Slave tet 2: the order 11, 12, 13 gives face S1 (nodes 11,12,13,15,16,17) the outward normal ~(-1,-1,-1)/sqrt(3),
       // against that of master S3
       << "11, 0.40, 0.28, 0.28\n"
       << "12, 0.52, 0.20, 0.24\n"
       << "13, 0.24, 0.52, 0.20\n"
       << "14, 0.85, 0.85, 0.85\n"
       << "15, 0.46, 0.24, 0.26\n"
       << "16, 0.38, 0.36, 0.22\n"
       << "17, 0.32, 0.40, 0.24\n"
       << "18, 0.625, 0.565, 0.565\n"
       << "19, 0.685, 0.525, 0.545\n"
       << "20, 0.545, 0.685, 0.525\n"
       << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n"
       << "1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\n"
       << "2, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20\n"
       << "*NSET, NSET=FIX\n1, 2, 3, 5, 6, 7\n"
       << "*NSET, NSET=NSLAV\n11, 12, 13, 15, 16, 17\n"
       << "*SURFACE, NAME=SMAST, TYPE=ELEMENT\n1, S3\n";
    if (node_slave) {
        ss << "*SURFACE, NAME=SSLAV, TYPE=NODE\nNSLAV, 0.08\n";
    } else {
        ss << "*SURFACE, NAME=SSLAV, TYPE=ELEMENT\n2, S1\n";
    }
    ss << "*SURFACE INTERACTION, NAME=SI1\n" << si_body
       << "*CONTACT PAIR, INTERACTION=SI1" << cp_opts << "\nSSLAV, SMAST\n"
       << "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n"
       << "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
       << "*BOUNDARY\nFIX, 1, 3\n"
       << "*STEP, NLGEOM\n*STATIC\n"
       << "*CLOAD\n14, 1, -1.0\n"
       << "*END STEP\n";
    return ss.str();
}

void test_contact_tangent_and_coarse()
{
    struct Case { const char *name; std::string si; std::string cp; bool nslav; };
    const Case cases[] = {
        {"STS-LINEAR-FINITE", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n5000.0\n", ", TYPE=SURFACE TO SURFACE", false},
        {"STS-EXP-FINITE",    "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=EXPONENTIAL\n0.05, 120.0\n", ", TYPE=SURFACE TO SURFACE", false},
        {"NTS-HARD-FINITE",   "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD\n", ", TYPE=NODE TO SURFACE", true},
        {"STS-LINEAR-SMALL",  "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n5000.0\n", ", TYPE=SURFACE TO SURFACE, SMALL SLIDING", false},
    };

    for (const auto &cs : cases) {
        Model m = build_deck_model(make_contact_deck(cs.si, cs.cp, cs.nslav));
        check(m.has_contact && m.contacts.size() == 1, std::string(cs.name) + ": contact missing");
        NlSolidProblem prob(m);
        prob.begin_step(0);
        check(prob.tangent_is_symmetric(), std::string(cs.name) + ": frictionless contact must be symmetric");
        check(!prob.is_linear_step(0), std::string(cs.name) + ": contact step must be nonlinear");

        // Deformed penetrating state (tilt master slightly & push slave into curved master interior)
        Vec q = make_rand_free_vec(m, 11223344ULL);
        for (double &x : q) x *= 0.015;
        for (int p = 0; p < m.nq_nodes; p++) {
            const int64_t nid = m.nid[(size_t)m.keep[p]];
            if (nid >= 11) {
                for (int d = 0; d < 3; d++) {
                    if (!m.fixed[3 * (size_t)p + (size_t)d]) q[3 * (size_t)p + (size_t)d] -= 0.025;
                }
            }
        }

        Vec fi, fe;
        check(prob.eval_residual(q, 1.0, fi, fe), std::string(cs.name) + ": eval_residual failed");
        const LinOp &KT = prob.update_tangent(q, 1.0);

        Vec v = make_rand_free_vec(m, 55667788ULL);
        Vec w = make_rand_free_vec(m, 99887766ULL);

        // 1. Exact symmetry check
        const double sym_err = sym_error(KT, v, w);
        check(sym_err < 1e-12, std::string(cs.name) + " sym_err=" + std::to_string(sym_err));

        // 2. Central finite difference check (d f_int / du == K_T)
        const double rel_err = fd_error(prob, m, KT, q, v, 1.0, std::string(cs.name));
        check(rel_err < 1e-8, std::string(cs.name) + " FD rel_err=" + std::to_string(rel_err));

        // 3. Exact fine_diag and fine_diag3 check
        check(prob.eval_residual(q, 1.0, fi, fe), std::string(cs.name) + ": re-eval failed");
        prob.update_tangent(q, 1.0);
        check(prob.fine_diag3() != nullptr, std::string(cs.name) + ": expected fine_diag3");
        double d3_err = 0.0;
        const double d_err = diag_error(KT, prob.fine_diag(), &m, prob.fine_diag3(), &d3_err);
        check(d_err < 1e-12, std::string(cs.name) + " fine_diag err=" + std::to_string(d_err));
        check(d3_err < 1e-12, std::string(cs.name) + " fine_diag3 err=" + std::to_string(d3_err));

        // 4. Exact coarse tet4 Galerkin check P^T (K_elem + K_contact) P == Kc
        Coarse co = build_coarse(m);
        Csr Kc = prob.assemble_coarse_tangent(co, false);
        Csr Kc_spd = prob.assemble_coarse_tangent(co, true);
        SpChol<double> chol;
        chol.analyze(Kc_spd.n, Kc_spd.ptr.data(), Kc_spd.col.data());
        check(chol.factor(Kc_spd.ptr.data(), Kc_spd.col.data(), Kc_spd.val.data()), std::string(cs.name) + ": spd coarse tangent is not positive definite");
        const double gal_err = galerkin_error(m, co, KT, Kc, make_rand_free_vec(co.mc, 314159265ULL));
        check(gal_err < 1e-11, std::string(cs.name) + " coarse Galerkin err=" + std::to_string(gal_err));

        std::printf("  [PASS] Contact %-16s (FD=%.2e, sym=%.2e, diag3=%.2e, coarse_Gal=%.2e)\n",
                    cs.name, rel_err, sym_err, d3_err, gal_err);
    }

    // 5. Active-set open/close check on ContactContributor directly
    {
        Model m = build_deck_model(make_contact_deck("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n5000.0\n",
                                                     ", TYPE=SURFACE TO SURFACE", false));
        ContactContributor cc(m);
        cc.begin_step(0, true, m.fixed);
        Vec u_open(3 * (size_t)m.n_nodes, 0.0), fi(3 * (size_t)m.n_nodes, 0.0), fe(3 * (size_t)m.n_nodes, 0.0);
        for (int k = 0; k < m.n_nodes; k++) {
            if (m.nid[(size_t)k] >= 11) {
                u_open[3 * (size_t)k + 0] = 0.2;
                u_open[3 * (size_t)k + 1] = 0.2;
                u_open[3 * (size_t)k + 2] = 0.2;
            }
        }
        cc.eval_force(u_open, 1.0, fi, fe);
        check(cc.num_active() == 0 && cc.total_normal_force() == 0.0, "open contact should have 0 active pts");
        Vec u_close(3 * (size_t)m.n_nodes, 0.0);
        for (int k = 0; k < m.n_nodes; k++) {
            if (m.nid[(size_t)k] >= 11) {
                u_close[3 * (size_t)k + 0] = -0.05;
                u_close[3 * (size_t)k + 1] = -0.05;
                u_close[3 * (size_t)k + 2] = -0.05;
            }
        }
        cc.eval_force(u_close, 1.0, fi, fe);
        check(cc.num_active() > 0 && cc.total_normal_force() > 0.0 && cc.max_penetration() > 0.0,
              "closed contact should activate and produce positive normal force");
        std::printf("  [PASS] Contact active-set open/close (active=%d, F_n=%.3g, pen=%.3e)\n",
                    cc.num_active(), cc.total_normal_force(), cc.max_penetration());
    }
}

// A node far from its partner is not looked up again until it can have reached it. Both bodies turn, jump and slide past each
// other in one go, or creep: the forces are always those of a contact that has never seen a state before.
void test_contact_far_nodes()
{
    struct Pt { double x[3]; };
    std::vector<Pt> pts;
    std::vector<std::array<int, 10>> els;
    std::ostringstream top, below;
    int n_master = 0;
    auto block = [&](double x0, double y0, double z0, double h, int nx, int ny, bool master) {
        const int first = (int)pts.size(), sx = 2 * nx + 1, sy = 2 * ny + 1;
        for (int k = 0; k < 3; k++) for (int j = 0; j < sy; j++) for (int i = 0; i < sx; i++) {
            Pt q{{x0 + 0.5 * h * i, y0 + 0.5 * h * j, z0 + 0.5 * h * k}};
            if (master) q.x[2] += 0.25 * std::sin(1.3 * q.x[0]) * std::cos(1.1 * q.x[1]); // hills and hollows
            if (!master && k == 0) below << first + (k * sy + j) * sx + i + 1 << "\n";
            pts.push_back(q);
        }
        const int perm[6][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}};
        for (int cy = 0; cy < ny; cy++) for (int cx = 0; cx < nx; cx++)
            for (int t = 0; t < 6; t++) {
                int c[4][3] = {{2 * cx, 2 * cy, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
                for (int v = 1; v < 4; v++) {
                    for (int d = 0; d < 3; d++) c[v][d] = c[v - 1][d];
                    c[v][perm[t][v - 1]] += 2;
                }
                if (t >= 3) for (int d = 0; d < 3; d++) std::swap(c[1][d], c[2][d]);
                const int ed[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};
                std::array<int, 10> e{};
                auto id = [&](int i, int j, int k) { return first + (k * sy + j) * sx + i; };
                for (int v = 0; v < 4; v++) e[(size_t)v] = id(c[v][0], c[v][1], c[v][2]);
                for (int m = 0; m < 6; m++) {
                    const int *a = c[ed[m][0]], *b = c[ed[m][1]];
                    e[(size_t)(4 + m)] = id((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2);
                }
                els.push_back(e);
                const int fc[4][3] = {{0, 1, 2}, {0, 3, 1}, {1, 3, 2}, {2, 3, 0}};
                if (master) for (int f = 0; f < 4; f++)
                    if (c[fc[f][0]][2] == 2 && c[fc[f][1]][2] == 2 && c[fc[f][2]][2] == 2) top << els.size() << ", S" << f + 1 << "\n";
            }
        if (master) n_master = (int)pts.size();
    };
    block(-3.0, -3.0, -1.0, 1.0, 6, 6, true);
    block(-1.0, -1.0, 0.3, 0.5, 4, 4, false);

    const char *laws[] = {"PRESSURE-OVERCLOSURE=HARD\n", "PRESSURE-OVERCLOSURE=LINEAR\n5000.0, 5.0, 0.1\n", "PRESSURE-OVERCLOSURE=EXPONENTIAL\n0.05, 120.0\n"};
    for (const char *law : laws) {
        std::ostringstream ss;
        ss.precision(15);
        ss << "*NODE\n";
        for (size_t i = 0; i < pts.size(); i++) ss << i + 1 << ", " << pts[i].x[0] << ", " << pts[i].x[1] << ", " << pts[i].x[2] << "\n";
        ss << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n";
        for (size_t e = 0; e < els.size(); e++) { ss << e + 1; for (int nd : els[e]) ss << ", " << nd + 1; ss << "\n"; }
        ss << "*NSET, NSET=FIX\n1, 2, 3\n*NSET, NSET=NSLAV\n" << below.str()
           << "*SURFACE, NAME=SMAST, TYPE=ELEMENT\n" << top.str() << "*SURFACE, NAME=SSLAV, TYPE=NODE\nNSLAV, 0.06\n"
           << "*SURFACE INTERACTION, NAME=SI1\n*SURFACE BEHAVIOR, " << law
           << "*CONTACT PAIR, INTERACTION=SI1, TYPE=NODE TO SURFACE\nSSLAV, SMAST\n"
           << "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
           << "*BOUNDARY\nFIX, 1, 3\n*STEP, NLGEOM\n*STATIC\n*CLOAD\n" << pts.size() << ", 3, -1.0\n*END STEP\n";
        Model m = build_deck_model(ss.str());
        ContactContributor seen(m);
        seen.begin_step(0, true, m.fixed);
        const size_t n3 = 3 * (size_t)m.n_nodes;
        Vec u(n3), fa(n3), fb(n3), fe(n3);
        std::mt19937 rng(7);
        auto rnd = [&](double a, double b) { return a + (b - a) * (rng() / 4294967296.0); };
        double w[3] = {0, 0, 0}, tr[3] = {0, 0, 0}, off[3] = {0, 0, 0}, sw[3] = {0, 0, 0};
        auto turn = [](const double r[3], const double x[3], double y[3]) { // Rodrigues
            const double th = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
            if (th < 1e-12) { for (int d = 0; d < 3; d++) y[d] = x[d]; return; }
            const double k[3] = {r[0] / th, r[1] / th, r[2] / th}, c = std::cos(th), s1 = std::sin(th);
            const double kx = k[0] * x[0] + k[1] * x[1] + k[2] * x[2];
            const double cr[3] = {k[1] * x[2] - k[2] * x[1], k[2] * x[0] - k[0] * x[2], k[0] * x[1] - k[1] * x[0]};
            for (int d = 0; d < 3; d++) y[d] = x[d] * c + cr[d] * s1 + k[d] * kx * (1.0 - c);
        };
        int touching = 0;
        double worst = 0.0;
        for (int st = 0; st < 400; st++) {
            const bool jump = st % 5 == 0;
            for (int d = 0; d < 3; d++) {
                if (jump) { w[d] = rnd(-1.0, 1.0); tr[d] = rnd(-2.0, 2.0); sw[d] = rnd(-0.3, 0.3); off[d] = d < 2 ? rnd(-3.0, 3.0) : rnd(-0.3, 0.8); }
                else { w[d] += rnd(-0.03, 0.03); tr[d] += rnd(-0.1, 0.1); sw[d] += rnd(-0.03, 0.03); off[d] += d < 2 ? rnd(-0.2, 0.2) : rnd(-0.12, 0.08); }
            }
            for (int k = 0; k < m.n_nodes; k++) {
                const double *X = &m.X[3 * (size_t)k];
                double a[3] = {X[0], X[1], X[2]}, y[3];
                if (m.nid[(size_t)k] > n_master) { turn(sw, X, a); for (int d = 0; d < 3; d++) a[d] += off[d]; }
                turn(w, a, y);
                for (int d = 0; d < 3; d++) u[3 * (size_t)k + (size_t)d] = y[d] + tr[d] - X[d];
            }
            ContactContributor fresh(m);
            fresh.begin_step(0, true, m.fixed);
            std::fill(fa.begin(), fa.end(), 0.0);
            std::fill(fb.begin(), fb.end(), 0.0);
            seen.eval_force(u, 1.0, fa, fe);
            fresh.eval_force(u, 1.0, fb, fe);
            double d2 = 0.0, b2 = 0.0;
            for (size_t i = 0; i < n3; i++) { d2 += (fa[i] - fb[i]) * (fa[i] - fb[i]); b2 += fb[i] * fb[i]; }
            touching += b2 > 0.0;
            check(seen.num_active() == fresh.num_active(), "far nodes: " + std::to_string(seen.num_active()) + " points instead of " + std::to_string(fresh.num_active()) + " in state " + std::to_string(st));
            worst = std::max(worst, std::sqrt(d2 / std::max(b2, 1e-20)));
        }
        check(touching > 100 && touching < 400, "far nodes: too few states that touch, or none that do not: " + std::to_string(touching));
        check(worst < 1e-9, "far nodes: forces differ by " + std::to_string(worst));
        std::printf("  [PASS] Contact far nodes (%d of 400 states touch, worst difference %.1e)\n", touching, worst);
    }
}

// A node on the rim of its partner: Newton on its way does not take it out of contact a little past the rim, the renewal of
// the partners does, where the balance holds.
void test_contact_rim_node()
{
    Model m = build_deck_model(
        "*NODE\n1, 0, 0, 0\n2, 0, 1, 0\n3, 1, 0, 0\n4, 0, 0, -1\n5, 0, 0.5, 0\n6, 0.5, 0.5, 0\n7, 0.5, 0, 0\n8, 0, 0, -0.5\n9, 0, 0.5, -0.5\n10, 0.5, 0, -0.5\n"
        "11, 0.3, 0, 0\n12, 0.1, 0, 1\n13, 0.5, 0, 1\n14, 0.3, 0.5, 1\n15, 0.2, 0, 0.5\n16, 0.3, 0, 1\n17, 0.4, 0, 0.5\n18, 0.3, 0.25, 0.5\n19, 0.2, 0.25, 1\n20, 0.4, 0.25, 1\n"
        "*ELEMENT, TYPE=C3D10, ELSET=EALL\n1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\n2, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20\n"
        "*NSET, NSET=FIX\n1, 2, 3\n*NSET, NSET=NSLAV\n11\n*SURFACE, NAME=SMAST, TYPE=ELEMENT\n1, S1\n*SURFACE, NAME=SSLAV, TYPE=NODE\nNSLAV, 0.06\n"
        "*SURFACE INTERACTION, NAME=SI1\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n5000.0, 5.0, 0.001\n"
        "*CONTACT PAIR, INTERACTION=SI1, TYPE=NODE TO SURFACE\nSSLAV, SMAST\n"
        "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        "*BOUNDARY\nFIX, 1, 3\n*STEP, NLGEOM\n*STATIC\n*CLOAD\n14, 3, -1.0\n*END STEP\n");
    const double rim = 0.001 * std::sqrt(0.06); // how far past the rim a node still carries
    Vec fi(3 * (size_t)m.n_nodes, 0.0), fe(fi);
    auto at = [&](double out) { // the body above pressed on, its lowest node this far past the rim
        Vec u(3 * (size_t)m.n_nodes, 0.0);
        for (int k = 0; k < m.n_nodes; k++) if (m.nid[(size_t)k] >= 11) { u[3 * (size_t)k + 1] = -out; u[3 * (size_t)k + 2] = -0.001; }
        return u;
    };
    ContactContributor cc(m);
    cc.begin_step(0, true, m.fixed);
    cc.eval_force(at(0.0), 1.0, fi, fe);
    check(cc.num_active() == 1, "rim: the node starts in contact");
    cc.eval_force(at(3.0 * rim), 1.0, fi, fe);
    check(cc.num_active() == 1 && cc.total_normal_force() > 0.0, "rim: a step of Newton past the rim drops the node");
    cc.eval_force(at(0.5 * rim), 1.0, fi, fe);
    check(!cc.renew_pairing(at(0.5 * rim)) && cc.num_active() == 1, "rim: the node stays where the balance holds inside");
    cc.eval_force(at(3.0 * rim), 1.0, fi, fe);
    check(cc.renew_pairing(at(3.0 * rim)) && cc.num_active() == 0, "rim: the node leaves where the balance holds outside");
    cc.eval_force(at(3.0 * rim), 1.0, fi, fe);
    check(cc.num_active() == 0, "rim: the node that left stays out");
    std::printf("  [PASS] Contact node at the rim\n");
}

void test_transform_and_coarse()
{
    // 1. Frame invariance: 45-deg rectangular *TRANSFORM with rotated *BOUNDARY and *CLOAD
    //    produces identical global displacement norm and peak Cauchy stress as unrotated deck.
    {
        auto base = block_c3d10_mesh(1, 1, 1, 1.0, 1.0, 1.0);
        const std::string mat = "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n";
        // Nodes on x=0: i=0 -> nids 1..9; nodes on x=1: i=2 -> nids 19..27
        const std::string sets =
            "*NSET, NSET=X0\n1, 2, 3, 4, 5, 6, 7, 8, 9\n"
            "*NSET, NSET=X1\n19, 20, 21, 22, 23, 24, 25, 26, 27\n";
        std::string deck_ref = base + sets + mat +
            "*BOUNDARY\nX0, 1, 3\n"
            "*STEP, NLGEOM\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n"
            "*CLOAD\n27, 1, 25.0\n27, 2, 25.0\n27, 3, -15.0\n*END STEP\n";
        // Rotate node 27's local frame by 45 deg around z: e1=(1,1,0)/sqrt2, e2=(-1,1,0)/sqrt2, e3=(0,0,1)
        // Load (25, 25, -15) in global = (25*sqrt(2), 0, -15) in rotated local frame!
        const double f1 = 25.0 * std::sqrt(2.0);
        std::ostringstream dtr;
        dtr << std::setprecision(17)
            << base << sets << mat
            << "*NSET, NSET=TRN\n27\n"
            << "*TRANSFORM, NSET=TRN, TYPE=R\n1.0, 1.0, 0.0, -1.0, 1.0, 0.0\n"
            << "*BOUNDARY\nX0, 1, 3\n"
            << "*STEP, NLGEOM\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n"
            << "*CLOAD\n27, 1, " << f1 << "\n27, 3, -15.0\n*END STEP\n";

        Model m_ref = build_deck_model(deck_ref);
        Model m_tr = build_deck_model(dtr.str());
        check(m_tr.has_transform, "expected has_transform");
        NlSolveOpts opt;
        opt.tol_f = 1e-9;
        opt.tol_u = 1e-9;
        NlSolidProblem p_ref(m_ref), p_tr(m_tr);
        NlSolveOut r_ref = solve_nonlinear(p_ref, opt);
        NlSolveOut r_tr = solve_nonlinear(p_tr, opt);
        Vec u_ref, u_tr;
        m_ref.expand(r_ref.q[0], u_ref);
        m_tr.expand(r_tr.q[0], u_tr);
        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < u_ref.size(); i++) {
            err2 += (u_tr[i] - u_ref[i]) * (u_tr[i] - u_ref[i]);
            ref2 += u_ref[i] * u_ref[i];
        }
        const double u_inv = std::sqrt(err2 / std::max(ref2, 1e-30));
        if (!(u_inv < 1e-9)) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "transform frame invariance err=%.3e", u_inv);
            check(false, buf);
        }
    }

    // 2. Combined TYPE=R + TYPE=C *TRANSFORM with *BOUNDARY, *EQUATION, *RIGID BODY, SPRING1:
    //    verify NLGEOM FD tangent, symmetry, fine_diag/diag3, and CSR + BSR3 coarse Galerkin P^T K P == Kc.
    {
        std::ostringstream ss;
        ss << block_c3d10_mesh(1, 1, 1, 1.0, 1.0, 1.0)
           // Add rigid pilot ref node 28 & rot node 29 (outside mesh, not in tet)
           << "*NODE\n28, 1.0, 0.5, 0.5\n29, 1.0, 0.5, 0.5\n"
           << "*ELEMENT, TYPE=SPRING1, ELSET=ESP\n100, 18\n"
           << "*SPRING, ELSET=ESP\n2\n350.0\n"
           << "*NSET, NSET=X0\n1, 2, 3, 4, 5, 6, 7, 8, 9\n"
           << "*NSET, NSET=TR_R\n10, 11, 12, 13, 14, 15, 28\n"
           << "*NSET, NSET=TR_C\n16, 17, 18\n"
           << "*NSET, NSET=RIGS\n19, 20, 21, 22, 23, 24, 25, 26, 27\n"
           << "*TRANSFORM, NSET=TR_R, TYPE=R\n0.8, 0.6, 0.1, -0.5, 0.7, 0.4\n"
           << "*TRANSFORM, NSET=TR_C, TYPE=C\n-0.3, -0.4, 0.0, -0.3, -0.4, 1.0\n"
           << "*RIGID BODY, NSET=RIGS, REF NODE=28, ROT NODE=29\n"
           << "*EQUATION\n2\n15, 1, 1.0, 14, 1, -1.0\n"
           << "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n"
           << "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
           << "*BOUNDARY\nX0, 1, 3\n16, 1, 1\n29, 1, 3\n"
           << "*STEP, NLGEOM\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n"
           << "*CLOAD\n28, 1, 15.0\n28, 3, -10.0\n*END STEP\n";
        Model m = build_deck_model(ss.str());
        check(m.has_transform && m.has_spring && !m.slaves.empty(), "expected transform + spring + rigid");
        NlSolidProblem prob(m);
        prob.begin_step(0);

        Vec q = make_rand_free_vec(m, 44556677ULL);
        for (double &x : q) x *= 0.04;
        Vec fi, fe;
        check(prob.eval_residual(q, 1.0, fi, fe), "transform eval_residual failed");
        const LinOp &KT = prob.update_tangent(q, 1.0);
        check(prob.tangent_is_symmetric(), "transform+spring+rigid tangent must be symmetric");

        Vec v = make_rand_free_vec(m, 11335577ULL);
        Vec w = make_rand_free_vec(m, 22446688ULL);
        const double sym_err = sym_error(KT, v, w);
        check(sym_err < 1e-12, "transform sym_err=" + std::to_string(sym_err));

        const double rel_err = fd_error(prob, m, KT, q, v, 1.0, "transform");
        check(rel_err < 1e-8, "transform FD rel_err=" + std::to_string(rel_err));

        // Exact coarse Galerkin check (P^T K_T P == Kc) on transformed model without pilot_eq
        // (pilot_eq eliminates dof 15,1 via m.expand/restrict; verify on a deck with *TRANSFORM R+C + SPRING1 + BC)
        std::ostringstream ss2;
        ss2 << block_c3d10_mesh(1, 1, 1, 1.0, 1.0, 1.0)
            << "*ELEMENT, TYPE=SPRING1, ELSET=ESP\n100, 18\n101, 27\n"
            << "*SPRING, ELSET=ESP\n2\n350.0\n"
            << "*NSET, NSET=X0\n1, 2, 3, 4, 5, 6, 7, 8, 9\n"
            << "*NSET, NSET=TR_R\n10, 11, 12, 13, 14, 15, 19, 20, 21\n"
            << "*NSET, NSET=TR_C\n16, 17, 18, 22, 23, 24, 25, 26, 27\n"
            << "*TRANSFORM, NSET=TR_R, TYPE=R\n0.8, 0.6, 0.1, -0.5, 0.7, 0.4\n"
            << "*TRANSFORM, NSET=TR_C, TYPE=C\n-0.3, -0.4, 0.0, -0.3, -0.4, 1.0\n"
            // Include an unused material at index 0 to also exercise single_material with first_mi > 0
            << "*MATERIAL, NAME=UNUSED\n*ELASTIC\n2000.0, 0.3\n"
            << "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n"
            << "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
            << "*BOUNDARY\nX0, 1, 3\n16, 1, 1\n27, 2, 2\n"
            << "*STEP, NLGEOM\n*STATIC\n*CLOAD\n25, 1, 10.0\n*END STEP\n";
        Model m2 = build_deck_model(ss2.str());
        NlSolidProblem prob2(m2);
        prob2.begin_step(0);
        Vec q2 = make_rand_free_vec(m2, 77889911ULL);
        for (double &x : q2) x *= 0.05;
        Vec fi2, fe2;
        check(prob2.eval_residual(q2, 1.0, fi2, fe2), "transform2 eval_residual failed");
        const LinOp &KT2 = prob2.update_tangent(q2, 1.0);

        // Verify fine_diag & fine_diag3 exact match on transformed model
        check(prob2.fine_diag3() != nullptr, "transform expected fine_diag3");
        double d3_err = 0.0;
        const double d_err = diag_error(KT2, prob2.fine_diag(), &m2, prob2.fine_diag3(), &d3_err);
        check(d_err < 1e-12 && d3_err < 1e-12, "transform diag err=" + std::to_string(d_err) + " d3=" + std::to_string(d3_err));

        Coarse co = build_coarse(m2);
        Csr Kc = prob2.assemble_coarse_tangent(co, false);
        const double gal_err = galerkin_error(m2, co, KT2, Kc, make_rand_free_vec(co.mc, 918273645ULL));
        check(gal_err < 1e-11, "transform coarse Galerkin err=" + std::to_string(gal_err));

        std::printf("  [PASS] *TRANSFORM (R+C + rigid + eq + SPRING1: FD=%.2e, sym=%.2e, diag3=%.2e, coarse_Gal=%.2e)\n",
                    rel_err, sym_err, d3_err, gal_err);
    }
}

void test_spring_tangent_and_coarse()
{
    // Two disconnected C3D10 tets coupled by SPRING2 and SPRINGA, plus grounded SPRING1.
    // Test both linear (*STATIC) and nonlinear (*SPRING, NONLINEAR + NLGEOM finite-rotation SPRINGA).
    auto make_spring_deck = [](bool nonlinear_step) {
        std::ostringstream ss;
        ss << "*NODE\n"
           << "1, 0.0, 0.0, 0.0\n2, 1.0, 0.0, 0.0\n3, 0.0, 1.0, 0.0\n4, 0.0, 0.0, 1.0\n"
           << "5, 0.5, 0.0, 0.0\n6, 0.5, 0.5, 0.0\n7, 0.0, 0.5, 0.0\n8, 0.0, 0.0, 0.5\n9, 0.5, 0.0, 0.5\n10, 0.0, 0.5, 0.5\n"
           // Second tet shifted by (+2.0, +0.3, +0.2)
           << "11, 2.0, 0.3, 0.2\n12, 3.0, 0.3, 0.2\n13, 2.0, 1.3, 0.2\n14, 2.0, 0.3, 1.2\n"
           << "15, 2.5, 0.3, 0.2\n16, 2.5, 0.8, 0.2\n17, 2.0, 0.8, 0.2\n18, 2.0, 0.3, 0.7\n19, 2.5, 0.3, 0.7\n20, 2.0, 0.8, 0.7\n"
           << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n"
           << "1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\n"
           << "2, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20\n"
           << "*ELEMENT, TYPE=SPRING1, ELSET=ESP1\n101, 12\n102, 16\n"
           << "*ELEMENT, TYPE=SPRING2, ELSET=ESP2\n103, 4, 14\n104, 9, 18\n"
           << "*ELEMENT, TYPE=SPRINGA, ELSET=ESPA\n105, 2, 11\n106, 6, 17\n";
        if (!nonlinear_step) {
            ss << "*SPRING, ELSET=ESP1\n3\n450.0\n"
               << "*SPRING, ELSET=ESP2\n1, 2\n600.0\n"
               << "*SPRING, ELSET=ESPA\n\n800.0\n";
        } else {
            ss << "*SPRING, ELSET=ESP1, NONLINEAR\n3\n-500.0, -0.5\n0.0, 0.0\n120.0, 0.2\n900.0, 0.8\n"
               << "*SPRING, ELSET=ESP2, NONLINEAR\n1, 2\n-600.0, -0.6\n0.0, 0.0\n180.0, 0.25\n1100.0, 0.9\n"
               << "*SPRING, ELSET=ESPA, NONLINEAR\n\n-900.0, -0.6\n0.0, 0.0\n240.0, 0.2\n1400.0, 0.8\n";
        }
        ss << "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n"
           << "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
           << "*BOUNDARY\n1, 1, 3\n2, 2, 3\n3, 3, 3\n11, 2, 3\n13, 3, 3\n"
           << (nonlinear_step ? "*STEP, NLGEOM\n" : "*STEP\n")
           << "*STATIC\n*CLOAD\n14, 1, 25.0\n14, 3, 15.0\n*END STEP\n";
        return ss.str();
    };

    for (bool nl : {false, true}) {
        Model m = build_deck_model(make_spring_deck(nl));
        check(m.has_spring && m.springs.size() == 6, "expected 6 spring elements");
        NlSolidProblem prob(m);
        prob.begin_step(0);
        check(prob.is_linear_step(0) == !nl, "spring step linearity mismatch");
        check(prob.tangent_is_symmetric(), "spring tangent must be symmetric");

        // Choose deformed state well inside piecewise table segments (away from knot delta=0, 0.2, 0.25)
        Vec q = make_rand_free_vec(m, nl ? 31415926ULL : 27182818ULL);
        for (int p = 0; p < m.nq_nodes; p++) {
            const int64_t nid = m.nid[(size_t)m.keep[p]];
            for (int d = 0; d < 3; d++) {
                const int idx = 3 * p + d;
                if (m.fixed[idx]) { q[idx] = 0.0; continue; }
                q[idx] = 0.08 * q[idx] + (nid >= 11 ? 0.31 : 0.0);
            }
        }
        Vec fi, fe;
        check(prob.eval_residual(q, 1.0, fi, fe), "spring eval_residual failed");
        const LinOp &KT = prob.update_tangent(q, 1.0);

        Vec v = make_rand_free_vec(m, 88776655ULL);
        Vec w = make_rand_free_vec(m, 55667788ULL);
        const double sym_err = sym_error(KT, v, w);
        check(sym_err < 1e-12, "spring sym_err=" + std::to_string(sym_err));

        const double rel_err = fd_error(prob, m, KT, q, v, 1.0, "spring");
        check(rel_err < 1e-8, "spring FD rel_err=" + std::to_string(rel_err));

        // Exact fine_diag & fine_diag3 check
        check(prob.eval_residual(q, 1.0, fi, fe), "spring re-eval failed");
        prob.update_tangent(q, 1.0);
        check(prob.fine_diag3() != nullptr, "spring expected fine_diag3");
        double d3_err = 0.0;
        const double d_err = diag_error(KT, prob.fine_diag(), &m, prob.fine_diag3(), &d3_err);
        check(d_err < 1e-12 && d3_err < 1e-12, "spring diag err=" + std::to_string(d_err) + " d3=" + std::to_string(d3_err));

        // Exact coarse Galerkin check P^T K_T P == Kc
        Coarse co = build_coarse(m);
        Csr Kc = prob.assemble_coarse_tangent(co, false);
        const double gal_err = galerkin_error(m, co, KT, Kc, make_rand_free_vec(co.mc, 135792468ULL));
        check(gal_err < 1e-11, "spring coarse Galerkin err=" + std::to_string(gal_err));

        std::printf("  [PASS] *SPRING %-9s (SPRING1/2/A: FD=%.2e, sym=%.2e, diag3=%.2e, coarse_Gal=%.2e)\n",
                    nl ? "NONLINEAR" : "LINEAR", rel_err, sym_err, d3_err, gal_err);
    }
}

void test_friction_contact_tangent()
{
    struct Case { const char *name; std::string cp; bool nslav; };
    const Case cases[] = {
        {"STS-FRIC", ", TYPE=SURFACE TO SURFACE", false},
        {"NTS-FRIC", ", TYPE=NODE TO SURFACE", true},
    };

    for (const auto &cs : cases) {
        Model m = build_deck_model(make_contact_deck("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n5000.0\n*FRICTION\n0.3, 4000\n", cs.cp, cs.nslav));
        check(m.has_contact && m.contacts[0].has_friction, std::string(cs.name) + ": friction missing");
        NlSolidProblem prob(m);
        prob.begin_step(0);
        check(!prob.tangent_is_symmetric(), std::string(cs.name) + ": frictional tangent must report non-symmetric");
        check(prob.is_path_dependent(), std::string(cs.name) + ": frictional contact must be path-dependent");

        // Step A: Compress into contact and commit history
        Vec q_base = make_rand_free_vec(m, 10203040ULL);
        for (double &x : q_base) x *= 0.005;
        for (int p = 0; p < m.nq_nodes; p++) {
            if (m.nid[(size_t)m.keep[p]] >= 11) {
                for (int d = 0; d < 3; d++)
                    if (!m.fixed[3 * (size_t)p + (size_t)d]) q_base[3 * (size_t)p + (size_t)d] -= 0.03;
            }
        }
        Vec fi, fe;
        check(prob.eval_residual(q_base, 1.0, fi, fe), std::string(cs.name) + ": base eval failed");
        prob.commit_state();

        // Check both STICK (tiny tangential shift) and SLIP (large tangential shift)
        // Tangent direction to x+y+z=1 plane: t = (1, -1, 0)/sqrt(2)
        for (bool slip_mode : {false, true}) {
            const double shift = slip_mode ? 0.05 : 0.0015;
            Vec q = q_base;
            for (int p = 0; p < m.nq_nodes; p++) {
                if (m.nid[(size_t)m.keep[p]] >= 11) {
                    const int i0 = 3 * p, i1 = 3 * p + 1;
                    if (!m.fixed[i0]) q[i0] += shift;
                    if (!m.fixed[i1]) q[i1] -= shift;
                }
            }
            check(prob.eval_residual(q, 1.0, fi, fe), std::string(cs.name) + ": eval failed");
            const LinOp &KT = prob.update_tangent(q, 1.0);

            Vec v = make_rand_free_vec(m, slip_mode ? 99112233ULL : 44332211ULL);
            Vec w = make_rand_free_vec(m, slip_mode ? 77553311ULL : 66554433ULL);
            const double sym_diff = sym_error(KT, v, w);

            const double rel_err = fd_error(prob, m, KT, q, v, 1.0, std::string(cs.name));
            check(rel_err < 1e-7, std::string(cs.name) + (slip_mode ? " SLIP" : " STICK") + " FD rel_err=" + std::to_string(rel_err));

            if (slip_mode) {
                check(sym_diff > 1e-4, std::string(cs.name) + " SLIP tangent should be genuinely non-symmetric");
            }

            // Verify rollback restores committed state cleanly
            prob.rollback_state();
            Vec fi_chk, fe_chk;
            check(prob.eval_residual(q, 1.0, fi_chk, fe_chk), "rollback re-eval failed");
            double rb2 = 0.0, rbref = 0.0;
            for (size_t i = 0; i < fi.size(); i++) {
                rb2 += (fi[i] - fi_chk[i]) * (fi[i] - fi_chk[i]);
                rbref += fi[i] * fi[i];
            }
            check(std::sqrt(rb2 / std::max(rbref, 1e-30)) < 1e-13, "friction rollback mismatch");

            std::printf("  [PASS] Friction %-8s %-5s (FD=%.2e, non-sym=%.2e)\n",
                        cs.name, slip_mode ? "SLIP" : "STICK", rel_err, sym_diff);
        }
    }
}

void test_perturbation_tangent_and_state()
{
    // 3-step curved Neo-Hookean C3D10 deck:
    //   Step 1: NLGEOM preload (F_base + u_bc_base)
    //   Step 2: *STEP, PERTURBATION with incremental *CLOAD and incremental *BOUNDARY
    //   Step 3: NLGEOM continuation
    // Verify: (a) Step 2 dq matches exact FD derivative of nonlinear equilibrium w.r.t. (dF, du_bc)
    //         (b) Step 2 does not mutate committed state -> Step 3 matches identical 2-step deck without Step 2.
    // Stiff enough that the loads stay below the limit point of the element (at C10 = 150 it lies at 9 % of them, and
    // whether Newton jumps across it is luck).
    auto make_deck = [](bool with_pert, double eps_load, double eps_bc) {
        std::ostringstream ss;
        ss << std::setprecision(17)
           << "*NODE\n"
           << "1, 0.0, 0.0, 0.0\n2, 1.15, 0.12, -0.05\n3, 0.08, 1.05, 0.09\n4, -0.06, 0.11, 1.18\n"
           << "5, 0.59, 0.09, -0.01\n6, 0.63, 0.61, 0.04\n7, 0.02, 0.54, 0.06\n8, -0.01, 0.07, 0.61\n"
           << "9, 0.56, 0.14, 0.59\n10, 0.03, 0.60, 0.66\n"
           << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\n"
           << "*MATERIAL, NAME=NH\n*HYPERELASTIC, NEO HOOKE\n6000.0, 5e-5\n"
           << "*SOLID SECTION, ELSET=EALL, MATERIAL=NH\n"
           << "*BOUNDARY\n1, 1, 3\n2, 2, 3\n3, 3, 3\n"
           << "*STEP, NLGEOM, INC=50\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n"
           << "*BOUNDARY\n2, 1, 1, " << (0.12 + eps_bc) << "\n"
           << "*CLOAD\n4, 1, " << (18.0 + 12.0 * eps_load) << "\n4, 3, " << (-25.0 + 15.0 * eps_load) << "\n"
           << "*END STEP\n";
        if (with_pert) {
            ss << "*STEP, PERTURBATION\n*STATIC\n"
               << "*BOUNDARY\n2, 1, 1, 0.04\n"
               << "*CLOAD\n4, 1, 12.0\n4, 3, 15.0\n"
               << "*END STEP\n";
        }
        ss << "*STEP, NLGEOM, INC=50\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n"
           << "*BOUNDARY\n2, 1, 1, 0.18\n"
           << "*CLOAD\n4, 1, 22.0\n4, 3, -32.0\n"
           << "*END STEP\n";
        return ss.str();
    };

    NlSolveOpts opt;
    opt.tol_f = 1e-12;
    opt.tol_u = 1e-12;

    Model m3 = build_deck_model(make_deck(true, 0.0, 0.0));
    check(m3.has_perturbation && m3.step_data.size() == 3 && m3.step_data[1].perturbation, "expected 3-step with PERTURBATION");
    NlSolidProblem p3(m3);
    check(p3.is_perturbation_step(1) && p3.is_linear_step(1), "perturbation step flags mismatch");
    NlSolveOut r3 = solve_nonlinear(p3, opt);
    check(r3.q.size() == 3, "expected 3 step outputs");

    // 2-step control deck (no PERTURBATION) -> Step 3 must match bitwise/machine precision
    Model m2 = build_deck_model(make_deck(false, 0.0, 0.0));
    NlSolidProblem p2(m2);
    NlSolveOut r2 = solve_nonlinear(p2, opt);
    double s3_err2 = 0.0, s3_ref2 = 0.0;
    for (size_t i = 0; i < r2.q[1].size(); i++) {
        s3_err2 += (r3.q[2][i] - r2.q[1][i]) * (r3.q[2][i] - r2.q[1][i]);
        s3_ref2 += r2.q[1][i] * r2.q[1][i];
    }
    const double s3_err = std::sqrt(s3_err2 / std::max(s3_ref2, 1e-30));
    check(s3_err < 1e-11, "PERTURBATION mutated state for subsequent NLGEOM step: err=" + std::to_string(s3_err));

    // Central FD check of Step 2 perturbation response dq_pert against nonlinear Step 1 equilibrium at +-eps
    const double eps = 1e-5;
    Model mp = build_deck_model(make_deck(false, +eps, +0.04 * eps));
    Model mm = build_deck_model(make_deck(false, -eps, -0.04 * eps));
    NlSolidProblem pp(mp), pm(mm);
    NlSolveOut rp = solve_nonlinear(pp, opt);
    NlSolveOut rm = solve_nonlinear(pm, opt);
    double fd_err2 = 0.0, fd_ref2 = 0.0;
    for (size_t i = 0; i < r3.q[1].size(); i++) {
        const double dq_fd = (rp.q[0][i] - rm.q[0][i]) / (2.0 * eps);
        const double dq_p = r3.q[1][i];
        fd_err2 += (dq_p - dq_fd) * (dq_p - dq_fd);
        fd_ref2 += dq_fd * dq_fd;
    }
    const double pert_fd_err = std::sqrt(fd_err2 / std::max(fd_ref2, 1e-30));
    if (!(pert_fd_err < 1e-7)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "PERTURBATION FD tangent response err=%.3e (r3_res=%.2e rp_res=%.2e rm_res=%.2e)",
                      pert_fd_err, r3.rel_res[1], rp.rel_res[0], rm.rel_res[0]);
        check(false, buf);
    }
    std::printf("  [PASS] *STEP, PERTURBATION (NH FD_resp=%.2e, post-step_state_err=%.2e)\n", pert_fd_err, s3_err);
}

void test_eigenstrain_hook()
{
    // Per-element inherent strain through Model::StepData::elem_eigen (the hook a layered build sets at element
    // birth) must give the same answer as the same strain written as *EXPANSION, TYPE=ANISO with a unit temperature
    // change, in small strain and NLGEOM. The strain holds into a later load step; ramp=false applies it at once.
    const double a6[6] = {-3e-3, -2e-3, 1e-3, 5e-4, -4e-4, 3e-4};         // ccx order 11 22 33 12 13 23
    const double e6[6] = {a6[0], a6[1], a6[2], a6[3], a6[5], a6[4]};      // fastsolve order xx yy zz xy yz zx
    auto make_deck = [&](bool aniso, bool nlgeom) {
        std::ostringstream ss;
        ss << std::setprecision(17) << block_c3d10_mesh(2, 1, 1, 2.0, 1.0, 1.0)
           << "*NSET, NSET=NALL, GENERATE\n1, 45, 1\n*NSET, NSET=X0, GENERATE\n1, 9, 1\n"
           << "*ELSET, ELSET=EA, GENERATE\n1, 5, 1\n*ELSET, ELSET=EB, GENERATE\n6, 10, 1\n"
           << "*MATERIAL, NAME=MA\n*ELASTIC\n1000.0, 0.3\n*MATERIAL, NAME=MB\n*ELASTIC\n1000.0, 0.3\n";
        if (aniso) {
            ss << "*EXPANSION, TYPE=ANISO, ZERO=0.0\n";
            for (int k = 0; k < 6; k++) ss << (k ? ", " : "") << a6[k];
            ss << "\n";
        }
        ss << "*SOLID SECTION, ELSET=EA, MATERIAL=MA\n*SOLID SECTION, ELSET=EB, MATERIAL=MB\n";
        if (aniso) ss << "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 0.0\n";
        ss << "*BOUNDARY\nX0, 1, 3\n" << (nlgeom ? "*STEP, NLGEOM\n" : "*STEP\n") << "*STATIC\n";
        if (aniso) ss << "*TEMPERATURE\nNALL, 1.0\n";
        ss << "*END STEP\n" << (nlgeom ? "*STEP, NLGEOM\n" : "*STEP\n") << "*STATIC\n*CLOAD\n45, 3, 0.5\n*END STEP\n";
        return ss.str();
    };
    NlSolveOpts opt;
    opt.tol_f = 1e-10;
    opt.tol_u = 1e-10;
    double worst = 0.0;
    for (int nl = 0; nl < 2; nl++) {
        Model mA = build_deck_model(make_deck(true, nl == 1));
        Model mB = build_deck_model(make_deck(false, nl == 1));
        check(mA.has_eigenstrain && !mB.has_eigenstrain, "eigenstrain hook: has_eigenstrain flags");
        int n_b = 0;
        for (int e = 0; e < mB.n_elems; e++) {
            if (mB.elem_order[(size_t)e] < 5) continue; // deck elements 6..10 = ELSET EB
            Model::StepData::ElemEigen ee;
            ee.elem = e;
            for (int k = 0; k < 6; k++) ee.e[k] = e6[k];
            mB.step_data[0].elem_eigen.push_back(ee);
            n_b++;
        }
        check(n_b == 5, "eigenstrain hook: expected 5 elements in EB");
        mB.has_eigenstrain = true;
        NlSolidProblem pA(mA), pB(mB);
        NlSolveOut rA = solve_nonlinear(pA, opt);
        NlSolveOut rB = solve_nonlinear(pB, opt);
        check(rA.q.size() == 2 && rB.q.size() == 2, "eigenstrain hook: expected 2 step outputs");
        for (int s = 0; s < 2; s++) {
            double d2 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < rA.q[(size_t)s].size(); i++) {
                const double d = rB.q[(size_t)s][i] - rA.q[(size_t)s][i];
                d2 += d * d;
                r2 += rA.q[(size_t)s][i] * rA.q[(size_t)s][i];
            }
            check(r2 > 1e-8, "eigenstrain hook: no displacement");
            const double err = std::sqrt(d2 / r2);
            worst = std::max(worst, err);
            check(err < 1e-8, "eigenstrain hook: elem_eigen vs *EXPANSION ANISO step " + std::to_string(s + 1) +
                                  " nlgeom=" + std::to_string(nl) + " err=" + std::to_string(err));
        }
        // After the solve (last step): both models hold e6 on EB and nothing on EA, at any step fraction.
        double gA[6], gB[6];
        for (int e = 0; e < mA.n_elems; e++)
            for (int g = 0; g < 4; g++) {
                pA.eigenstrain_at(e, g, 0.3, gA);
                pB.eigenstrain_at(e, g, 0.3, gB);
                const bool in_b = mA.elem_order[(size_t)e] >= 5;
                for (int k = 0; k < 6; k++) {
                    check(std::fabs(gA[k] - (in_b ? e6[k] : 0.0)) < 1e-15, "eigenstrain hook: *EXPANSION held value");
                    check(std::fabs(gB[k] - (in_b ? e6[k] : 0.0)) < 1e-15, "eigenstrain hook: elem_eigen held value");
                }
            }
        // Step 1 again: the strain ramps from 0; set_elem_eigenstrain(ramp=false) applies it in full at the start.
        pB.begin_step(0);
        int e_b = -1;
        for (int e = 0; e < mB.n_elems && e_b < 0; e++)
            if (mB.elem_order[(size_t)e] >= 5) e_b = e;
        pB.eigenstrain_at(e_b, 2, 0.5, gB);
        for (int k = 0; k < 6; k++) check(std::fabs(gB[k] - 0.5 * e6[k]) < 1e-15, "eigenstrain hook: linear ramp");
        pB.set_elem_eigenstrain(e_b, e6, false);
        pB.eigenstrain_at(e_b, 1, 0.0, gB);
        for (int k = 0; k < 6; k++) check(std::fabs(gB[k] - e6[k]) < 1e-15, "eigenstrain hook: ramp=false");
    }
    std::printf("  [PASS] eigenstrain hook (elem_eigen vs *EXPANSION ANISO, small strain + NLGEOM, max err=%.2e)\n", worst);
}

// ---- Metal-AM eigenstrain physics: exact NLGEOM eigenstrain tangents, J2 + eigenstrain + strain-free birth ----

// 2-hex C3D10 block (EA = elements 1..5, EB = 6..10); only node 1 (the origin) is held, so homogeneous and
// rotated fields need no BC correction. Both materials carry a 6-component
// *EXPANSION, TYPE=ANISO (ccx order 11 22 33 12 13 23) driven by a unit temperature change in step 1.
// birth: step 1 removes EB, step 2 adds it back strain-free (ADD) on the deformed EA.
std::string am_eig_deck(const std::string &mat_a, const std::string &mat_b, const double a6a[6], const double a6b[6],
                        bool nlgeom, bool birth)
{
    std::ostringstream ss;
    ss << std::setprecision(17) << block_c3d10_mesh(2, 1, 1, 2.0, 1.0, 1.0)
       << "*NSET, NSET=NALL, GENERATE\n1, 45, 1\n*NSET, NSET=X0, GENERATE\n1, 9, 1\n"
       << "*ELSET, ELSET=EA, GENERATE\n1, 5, 1\n*ELSET, ELSET=EB, GENERATE\n6, 10, 1\n";
    auto mat = [&](const char *name, const std::string &card, const double *a6) {
        ss << "*MATERIAL, NAME=" << name << "\n" << card << "*EXPANSION, TYPE=ANISO, ZERO=0.0\n";
        for (int k = 0; k < 6; k++) ss << (k ? ", " : "") << a6[k];
        ss << "\n";
    };
    mat("MA", mat_a, a6a);
    mat("MB", mat_b, a6b);
    const char *stp = nlgeom ? "*STEP, NLGEOM\n*STATIC\n" : "*STEP\n*STATIC\n";
    ss << "*SOLID SECTION, ELSET=EA, MATERIAL=MA\n*SOLID SECTION, ELSET=EB, MATERIAL=MB\n"
       << "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 0.0\n*BOUNDARY\n1, 1, 3\n" << stp;
    if (birth) ss << "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nEB\n";
    ss << "*TEMPERATURE\nNALL, 1.0\n*END STEP\n" << stp;
    if (birth) ss << "*MODEL CHANGE, TYPE=ELEMENT, ADD\nEB\n";
    ss << "*CLOAD\n45, 3, 0.5\n*END STEP\n";
    return ss.str();
}

// K_T v against central differences of the residual, K_T e_i against fine_diag (all dofs), optional symmetry and
// coarse Galerkin (P^T K_T P == Kc) checks. The residual at q must have been evaluated (and the state set) before.
double fd_tangent_check(NlSolidProblem &prob, const Model &m, const Vec &q, double lam, bool sym, bool coarse,
                        const std::string &label, uint64_t seed)
{
    Vec fi, fe;
    check(prob.eval_residual(q, lam, fi, fe), label + ": eval_residual at q failed");
    const LinOp &KT = prob.update_tangent(q, lam);
    Vec v = make_rand_free_vec(m, seed), w = make_rand_free_vec(m, seed * 7 + 3);
    if (sym) {
        const double se = sym_error(KT, v, w);
        check(se < 1e-11, label + ": tangent symmetry error " + std::to_string(se));
    }
    const double rel = fd_error(prob, m, KT, q, v, lam, label);
    check(rel < 1e-7, label + ": FD tangent error " + std::to_string(rel));
    check(prob.eval_residual(q, lam, fi, fe), label + ": re-eval failed");
    prob.update_tangent(q, lam);
    const double d_err = diag_error(KT, prob.fine_diag());
    check(d_err < 1e-11, label + ": fine_diag mismatch " + std::to_string(d_err));
    if (coarse) {
        Coarse co = build_coarse(m);
        Csr Kc = prob.assemble_coarse_tangent(co, false);
        const double ge = galerkin_error(m, co, KT, Kc, make_rand_free_vec(co.mc, seed ^ 0x9e3779b97f4a7c15ULL));
        check(ge < 1e-10, label + ": coarse Galerkin error " + std::to_string(ge));
    }
    return rel;
}

// Displacement field of x = F0 X (homogeneous), zero on nothing: the caller's deck must allow it at fixed dofs.
Vec homogeneous_q(const Model &m, const double F0[9])
{
    Vec q((size_t)m.nq(), 0.0);
    for (int p = 0; p < m.nq_nodes; p++) {
        const double *X = &m.X[3 * (size_t)m.keep[p]];
        for (int i = 0; i < 3; i++)
            q[3 * (size_t)p + i] = F0[3 * i] * X[0] + F0[3 * i + 1] * X[1] + F0[3 * i + 2] * X[2] - X[i];
    }
    return q;
}

void test_fd_tangent_eig_svk_nlgeom()
{
    // 5-10 % normal inherent strain plus shear, different per material; NLGEOM SVK uses the exact eigenstrain
    // tangent (EigSvkGpCache) on every path: matrix-free apply, fine diagonal and coarse Galerkin.
    const double a6a[6] = {-0.08, 0.05, 0.10, 0.03, -0.02, 0.025};
    const double a6b[6] = {0.06, -0.07, 0.05, -0.035, 0.03, 0.02};
    double worst = 0.0;
    for (int birth = 0; birth < 2; birth++) {
        Model m = build_deck_model(am_eig_deck("*ELASTIC\n1000.0, 0.3\n", "*ELASTIC\n1500.0, 0.25\n", a6a, a6b, true, birth == 1));
        NlSolidProblem prob(m);
        Vec qb = make_large_deform_q(m), q1(qb.size()), q2(qb.size());
        Vec vs = make_rand_free_vec(m, 4242ULL);
        for (size_t i = 0; i < qb.size(); i++) { q1[i] = 0.3 * qb[i]; q2[i] = 0.6 * qb[i] + 0.03 * vs[i]; }
        Vec fi, fe;
        prob.begin_step(0);
        if (birth) {
            check(prob.eval_residual(q1, 1.0, fi, fe), "eig SVK: step 1 residual failed");
            prob.commit_state();
            prob.set_step_end_q(0, q1);
            prob.begin_step(1);
            check(prob.eval_residual(q2, 1.0, fi, fe), "eig SVK: step 2 residual (birth) failed");
        }
        check(!prob.supports_f32_tangent(), "eig SVK NLGEOM: the f32 tangent must be off (exact eigenstrain tangent)");
        worst = std::max(worst, fd_tangent_check(prob, m, q2, 1.0, true, true,
                                                 birth ? "eig SVK NLGEOM + strain-free birth (s0)" : "eig SVK NLGEOM",
                                                 birth ? 777ULL : 555ULL));
    }
    std::printf("  [PASS] 6-comp aniso eigenstrain SVK NLGEOM exact tangent (FD, sym, diag, coarse; +s0), rel_err = %.3e\n", worst);
}

void test_fd_tangent_j2_eig_birth()
{
    // J2 plastic with 6-component inherent strain; EB is born strain-free on the deformed EA in step 2. EA has a
    // high yield stress (elastic GPs), EB a low one (actively yielding GPs at the check point).
    const double a6a[6] = {-0.004, 0.003, 0.006, 0.002, -0.0015, 0.001};
    const double a6b[6] = {0.005, -0.004, 0.003, -0.002, 0.0025, 0.0015};
    const std::string ma = "*ELASTIC\n10000.0, 0.3\n*PLASTIC\n1.0e6, 0.0\n";
    const std::string mb = "*ELASTIC\n10000.0, 0.3\n*PLASTIC\n20.0, 0.0\n40.0, 0.05\n60.0, 0.2\n";
    double worst = 0.0;
    for (int nl = 0; nl < 2; nl++) {
        Model m = build_deck_model(am_eig_deck(ma, mb, a6a, a6b, nl == 1, true));
        NlSolidProblem prob(m);
        Vec qb = make_large_deform_q(m), q1(qb.size()), q2(qb.size()), q3(qb.size());
        Vec vs = make_rand_free_vec(m, 99ULL);
        const double s1 = nl ? 0.25 : 0.01, s2 = nl ? 0.40 : 0.02, s3 = nl ? 0.55 : 0.03;
        for (size_t i = 0; i < qb.size(); i++) {
            q1[i] = s1 * qb[i];
            q2[i] = s2 * qb[i] + 0.2 * s1 * vs[i];
            q3[i] = s3 * qb[i] + 0.3 * s1 * vs[i];
        }
        Vec fi, fe;
        prob.begin_step(0);
        check(prob.eval_residual(q1, 1.0, fi, fe), "J2 eig: step 1 residual failed");
        prob.commit_state();
        prob.set_step_end_q(0, q1);
        prob.begin_step(1);
        check(prob.eval_residual(q2, 1.0, fi, fe), "J2 eig: step 2 residual (birth) failed");
        prob.commit_state();
        check(prob.eval_residual(q3, 1.0, fi, fe), "J2 eig: q3 residual failed");
        if (nl) check(!prob.supports_f32_tangent(), "J2 eig: plastic points born under NLGEOM need the exact FP64 tangent");
        int n_el = 0, n_yield = 0;
        for (int e = 0; e < m.n_elems; e++)
            for (int g = 0; g < 4; g++) {
                const size_t k = 4 * (size_t)e + g;
                const double dq = prob.trial_state()[k].eq_p - prob.committed_state()[k].eq_p;
                if (m.elem_order[(size_t)e] < 5) { check(prob.trial_state()[k].eq_p == 0.0, "J2 eig: EA must stay elastic"); n_el++; }
                else if (dq > 1e-6) n_yield++;
            }
        check(n_el == 20 && n_yield >= 10, "J2 eig: expected elastic EA and yielding EB GPs, got " + std::to_string(n_yield));
        worst = std::max(worst, fd_tangent_check(prob, m, q3, 1.0, nl == 0, nl == 0, // NLGEOM plastic coarse blocks are symmetrized (preconditioner only)
                                                 nl ? "J2 NLGEOM + eig + strain-free birth" : "J2 small + eig + strain-free birth",
                                                 nl ? 31337ULL : 27182ULL));
    }
    std::printf("  [PASS] J2 + 6-comp eigenstrain + strain-free birth FD tangent (small strain + NLGEOM, elastic + yielding GPs), rel_err = %.3e\n", worst);
}

void test_eig_free_expansion_and_objectivity()
{
    // x = R Fth X with Fth = I + e0 (6-comp, finite) is stress-free; S (2nd PK) is unchanged by a rotation R in
    // front of any F, and the nodal forces rotate with R. SVK and J2 (NLGEOM).
    const double a6[6] = {0.07, -0.05, 0.09, 0.03, -0.02, 0.04};          // ccx order 11 22 33 12 13 23
    const double Fth[9] = {1.0 + a6[0], a6[3], a6[4], a6[3], 1.0 + a6[1], a6[5], a6[4], a6[5], 1.0 + a6[2]};
    const double ang = 0.9, c = std::cos(ang), s = std::sin(ang);
    const double R[9] = {c, -s, 0.0, s * 0.8, c * 0.8, -0.6, s * 0.6, c * 0.6, 0.8}; // Rx(0.6435) Rz(0.9)
    auto mul = [](const double *A, const double *B, double *C) {
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
    };
    double worst_s = 0.0, worst_o = 0.0;
    for (int pl = 0; pl < 2; pl++) {
        const std::string mc = pl ? "*ELASTIC\n100.0, 0.3\n*PLASTIC\n0.3, 0.0\n0.6, 0.1\n" : "*ELASTIC\n100.0, 0.3\n";
        std::string deck = am_eig_deck(mc, mc, a6, a6, true, false);
        Model m = build_deck_model(deck);
        NlSolidProblem prob(m);
        prob.begin_step(0);
        double RF[9];
        mul(R, Fth, RF);
        Vec fi, fe;
        for (int rot = 0; rot < 2; rot++) {
            check(prob.eval_residual(homogeneous_q(m, rot ? RF : Fth), 1.0, fi, fe), "free expansion residual failed");
            for (const auto &st : prob.trial_state()) {
                for (int k = 0; k < 6; k++) worst_s = std::max(worst_s, std::fabs(st.S[k]));
                check(st.eq_p == 0.0, "free expansion: no plastic flow expected");
            }
        }
        { char b[64]; std::snprintf(b, sizeof b, "%.3e", worst_s); check(worst_s < 1e-12, std::string("free aniso expansion is not stress-free: |S| = ") + b); }
        // Objectivity at a general state F0 = Fth (I + shear) and R F0.
        const double Gs[9] = {1.0, 0.04, -0.03, 0.02, 1.0, 0.05, -0.01, 0.03, 1.0};
        double F0[9], RF0[9];
        mul(Fth, Gs, F0);
        mul(R, F0, RF0);
        Vec fa, fb;
        check(prob.eval_residual(homogeneous_q(m, F0), 1.0, fa, fe), "objectivity residual A failed");
        auto sa = prob.trial_state();
        check(prob.eval_residual(homogeneous_q(m, RF0), 1.0, fb, fe), "objectivity residual B failed");
        double smax = 0.0, fmax = 0.0;
        for (size_t k = 0; k < sa.size(); k++)
            for (int j = 0; j < 6; j++) {
                smax = std::max(smax, std::fabs(sa[k].S[j]));
                worst_o = std::max(worst_o, std::fabs(sa[k].S[j] - prob.trial_state()[k].S[j]));
            }
        for (double v : fa) fmax = std::max(fmax, std::fabs(v));
        double fe_max = 0.0;
        for (int p = 0; p < m.nq_nodes; p++) {
            double rf[3];
            for (int i = 0; i < 3; i++) rf[i] = R[3 * i] * fa[3 * p] + R[3 * i + 1] * fa[3 * p + 1] + R[3 * i + 2] * fa[3 * p + 2];
            for (int i = 0; i < 3; i++) fe_max = std::max(fe_max, std::fabs(rf[i] - fb[3 * (size_t)p + i]));
        }
        check(smax > 0.1 && worst_o < 1e-10 * smax, "eigenstrain objectivity: S differs under rotation by " + std::to_string(worst_o));
        check(fe_max < 1e-10 * fmax, "eigenstrain objectivity: nodal forces do not rotate with R");
        worst_o /= smax;
    }
    std::printf("  [PASS] free finite aniso expansion stress-free (|S| = %.1e) and objective (rel %.1e), SVK + J2\n", worst_s, worst_o);
}

// ---------------------------------------------------------------------------------------------- AM compact tests
// Layered block (3 x 2 x nz hexes, 5 C3D10 per hex, one layer per hex row in z, base z = 0 clamped).
// Element ids of layer k (1-based) are listed in ELSET Lk.
std::string am_layer_mesh(int nz)
{
    const int nx = 3, ny = 2, gx = 2 * nx + 1, gy = 2 * ny + 1, gz = 2 * nz + 1;
    auto nid = [&](int i, int j, int k) { return (i * gy + j) * gz + k + 1; };
    std::ostringstream ss;
    ss << block_c3d10_mesh(nx, ny, nz, 3.0, 2.0, (double)nz);
    for (int iz = 0; iz < nz; iz++) {
        ss << "*ELSET, ELSET=L" << (iz + 1) << "\n";
        int n = 0;
        for (int ix = 0; ix < nx; ix++)
            for (int iy = 0; iy < ny; iy++)
                for (int j = 0; j < 5; j++) {
                    ss << (((ix * ny + iy) * nz + iz) * 5 + j + 1) << ((++n % 8) ? ", " : "\n");
                }
        ss << "\n";
    }
    ss << "*NSET, NSET=NBOT\n";
    for (int i = 0; i < gx; i++)
        for (int j = 0; j < gy; j++) ss << nid(i, j, 0) << "\n";
    ss << "*MATERIAL, NAME=M1\n*ELASTIC\n110000.0, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
       << "*BOUNDARY\nNBOT, 1, 3, 0.0\n";
    return ss.str();
}

std::string am_step(const std::string &body)
{
    return "*STEP, NLGEOM, INC=100\n*STATIC\n1.0, 1.0, 1e-5, 1.0\n" + body + "*END STEP\n";
}

// Run fn with FS_NL_NO_COMPACT set (non-compact per-Gauss-point reference path), then unset it.
template <class Fn> auto with_no_compact(Fn fn)
{
    _putenv("FS_NL_NO_COMPACT=1");
    try {
        auto r = fn();
        _putenv("FS_NL_NO_COMPACT=");
        return r;
    } catch (...) {
        _putenv("FS_NL_NO_COMPACT=");
        throw;
    }
}

double rel_diff(const Vec &a, const Vec &b)
{
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < a.size(); i++) { d2 += (a[i] - b[i]) * (a[i] - b[i]); r2 += b[i] * b[i]; }
    return std::sqrt(d2 / std::max(r2, 1e-300));
}

// 1. Compact FP32 eigenstrain + NLGEOM + ADD=STRAIN FREE + REMOVE (> 64 elements): compact_state_ stays on, the
//    residual and tangent match the non-compact per-Gauss-point reference, and the tangent passes a central FD check.
void test_am_compact_eig_nlgeom()
{
    std::string deck = am_layer_mesh(5);
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL2, L3, L4, L5\n*INHERENT STRAIN\nL1, -3e-3, -3e-3, -3e-3\n");
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL2\n");
    deck += am_step("*INHERENT STRAIN\nL2, -3e-3, -2e-3, -1e-3, 6e-4, -4e-4, 3e-4\n");
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL3\n");
    deck += am_step("*INHERENT STRAIN\nL3, -2.5e-3, -2.5e-3, -2.5e-3\n");
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL3\n");
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL3, L4\n*INHERENT STRAIN\nL4, -3e-3, -1e-3, -2e-3, -5e-4, 2e-4, 4e-4\n");
    Model mc = build_deck_model(deck);
    Model mn = build_deck_model(deck);
    check(mc.n_elems > 64, "am compact: needs > 64 elements");
    NlSolveOpts opt;
    opt.tol_f = 1e-11;
    opt.tol_u = 1e-11;
    NlSolidProblem pc(mc);
    std::unique_ptr<NlSolidProblem> pn(with_no_compact([&] { return new NlSolidProblem(mn); }));
    check(pc.compact_state(), "am compact: compact_state_ must stay on with eigenstrain + strain-free + REMOVE");
    check(!pn->compact_state(), "am compact: FS_NL_NO_COMPACT=1 must turn compact state off");
    NlSolveOut rc = solve_nonlinear(pc, opt);
    NlSolveOut rn = solve_nonlinear(*pn, opt);
    check(rc.q.size() == 7 && rn.q.size() == 7, "am compact: expected 7 step outputs");
    double q_err = 0.0;
    for (size_t s = 0; s < rc.q.size(); s++) q_err = std::max(q_err, rel_diff(rc.q[s], rn.q[s]));
    check(q_err < 1e-8, "am compact: step solutions differ from the non-compact reference, err=" + std::to_string(q_err));

    // Same state on both (last step, lambda = 0.6, perturbed converged q): residual and tangent. The probe vector
    // is zero on the step's fixed DOFs (base BC and the nodes of inactive elements), where both apply mean_diag_.
    const int ls = (int)rc.q.size() - 1;
    Vec q = rc.q[(size_t)ls], dq = make_rand_free_vec(mc, 4242ULL);
    double qn = 0.0;
    for (double v : q) qn = std::max(qn, std::fabs(v));
    const double lam = 0.6;
    pc.begin_step(ls);
    pn->begin_step(ls);
    const auto &sfix = pc.step_fixed();
    for (size_t i = 0; i < q.size(); i++) if (!sfix[i]) q[i] += 0.05 * qn * dq[i];
    Vec fic, fec, fin_, fen;
    check(pc.eval_residual(q, lam, fic, fec) && pn->eval_residual(q, lam, fin_, fen), "am compact: residual failed");
    const double r_err = rel_diff(fic, fin_);
    const LinOp &Kc = pc.update_tangent(q, lam);
    const LinOp &Kn = pn->update_tangent(q, lam);
    Vec v = make_rand_free_vec(mc, 777ULL), kvc, kvn;
    for (size_t i = 0; i < v.size(); i++) if (sfix[i]) v[i] = 0.0;
    Kc.apply(v, kvc);
    Kn.apply(v, kvn);
    const double t_err = rel_diff(kvc, kvn);
    check(r_err <= 1e-10, "am compact: residual vs non-compact err=" + std::to_string(r_err));
    // The non-compact path carries the exact general eigenstrain pullback dP = jt dPe(dF Fi) Fi (EigSvkGpCache); the
    // compact SIMD tangent scales F by eig_tan_f_scale, exact for isotropic e0 only (test_am_iso_eig_exact_tangent),
    // so with the anisotropic / shear e0 of L2 and L4 the two differ by the scalar-fit error (same order as the FD
    // error below). The converged step solutions above still agree to 1e-8: only the residual decides them.
    check(t_err < 2e-2, "am compact: tangent vs non-compact err=" + std::to_string(t_err));

    // Central FD on the compact residual. The eigenstrain tangent drops the dFth terms (K is the SVK tangent of
    // the elastic state), so the FD error scales with |e0| ~ 3e-3 instead of the round-off level.
    const double eps = 1e-6 * qn;
    Vec qp(q), qm(q), fip, fep, fim, fem;
    for (size_t i = 0; i < q.size(); i++) { qp[i] += eps * v[i]; qm[i] -= eps * v[i]; }
    check(pc.eval_residual(qp, lam, fip, fep) && pc.eval_residual(qm, lam, fim, fem), "am compact: FD residual failed");
    Vec fd(q.size());
    for (size_t i = 0; i < q.size(); i++) fd[i] = sfix[i] ? 0.0 : (fip[i] - fim[i]) / (2.0 * eps);
    Vec kv_free(kvc);
    for (size_t i = 0; i < q.size(); i++) if (sfix[i]) kv_free[i] = 0.0;
    const double fd_err = rel_diff(kv_free, fd);
    check(fd_err < 2e-2, "am compact: FD tangent err=" + std::to_string(fd_err));
    // Central FD on the non-compact residual: the exact general pullback is the derivative of the residual (the
    // residual is a polynomial in q, so the larger step keeps the round-off down).
    const double eps_n = 1e-4 * qn;
    Vec qpn(q), qmn(q);
    for (size_t i = 0; i < q.size(); i++) { qpn[i] += eps_n * v[i]; qmn[i] -= eps_n * v[i]; }
    check(pn->eval_residual(qpn, lam, fip, fep) && pn->eval_residual(qmn, lam, fim, fem), "am compact: non-compact FD residual failed");
    for (size_t i = 0; i < q.size(); i++) fd[i] = sfix[i] ? 0.0 : (fip[i] - fim[i]) / (2.0 * eps_n);
    Vec kn_free(kvn);
    for (size_t i = 0; i < q.size(); i++) if (sfix[i]) kn_free[i] = 0.0;
    const double fd_err_n = rel_diff(kn_free, fd);
    check(fd_err_n < 1e-7, "am compact: non-compact (exact) FD tangent err=" + std::to_string(fd_err_n));
    std::printf("  [PASS] AM compact eig+NLGEOM+ADD SF+REMOVE (E=%d, q_err=%.2e, res_err=%.2e, tan_err=%.2e, FD=%.2e, "
                "FD non-compact=%.2e)\n", mc.n_elems, q_err, r_err, t_err, fd_err, fd_err_n);
}

// 1b. Isotropic inherent strain under NLGEOM (> 64 elements, a strain-free birth, plain and strained lanes mixed):
//     with the tangent F scaled by (1 + e0)^-1/2 the SVK tangent is the exact derivative of the eigenstrain
//     residual, so a central FD check passes at round-off level on the compact and the non-compact path, and the
//     two tangents agree.
void test_am_iso_eig_exact_tangent()
{
    std::string deck = am_layer_mesh(5);
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL4, L5\n*INHERENT STRAIN\nL1, -3e-3, -3e-3, -3e-3\n"
                    "L2, -2e-3, -2e-3, -2e-3\n");
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL4\n*INHERENT STRAIN\nL4, -2.5e-3, -2.5e-3, -2.5e-3\n");
    Model mc = build_deck_model(deck);
    Model mn = build_deck_model(deck);
    check(mc.n_elems > 64, "am iso tangent: needs > 64 elements");
    NlSolveOpts opt;
    opt.tol_f = 1e-11;
    opt.tol_u = 1e-11;
    NlSolidProblem pc(mc);
    std::unique_ptr<NlSolidProblem> pn(with_no_compact([&] { return new NlSolidProblem(mn); }));
    check(pc.compact_state() && !pn->compact_state(), "am iso tangent: compact flags");
    NlSolveOut rc = solve_nonlinear(pc, opt);
    NlSolveOut rn = solve_nonlinear(*pn, opt);
    check(rc.q.size() == 2 && rn.q.size() == 2, "am iso tangent: expected 2 step outputs");
    const int ls = 1;
    Vec q = rc.q[(size_t)ls], dq = make_rand_free_vec(mc, 5151ULL);
    double qn = 0.0;
    for (double x : q) qn = std::max(qn, std::fabs(x));
    const double lam = 0.6;
    pc.begin_step(ls);
    pn->begin_step(ls);
    const auto &sfix = pc.step_fixed();
    for (size_t i = 0; i < q.size(); i++) if (!sfix[i]) q[i] += 0.05 * qn * dq[i];
    Vec v = make_rand_free_vec(mc, 6262ULL);
    for (size_t i = 0; i < v.size(); i++) if (sfix[i]) v[i] = 0.0;
    double fd_err[2] = {0.0, 0.0};
    Vec kv[2];
    for (int k = 0; k < 2; k++) {
        NlSolidProblem &pr = k == 0 ? pc : *pn;
        Vec fi, fe;
        check(pr.eval_residual(q, lam, fi, fe), "am iso tangent: residual failed");
        const LinOp &K = pr.update_tangent(q, lam);
        K.apply(v, kv[k]);
        // The residual is a cubic polynomial in q: a larger step keeps the FD round-off (prestressed elements)
        // below 1e-9 while the O(eps^2) truncation stays far smaller.
        const double eps = 1e-4 * qn;
        Vec qp(q), qm(q), fip, fep, fim, fem;
        for (size_t i = 0; i < q.size(); i++) { qp[i] += eps * v[i]; qm[i] -= eps * v[i]; }
        check(pr.eval_residual(qp, lam, fip, fep) && pr.eval_residual(qm, lam, fim, fem), "am iso tangent: FD residual failed");
        Vec fd(q.size()), kf(kv[k]);
        for (size_t i = 0; i < q.size(); i++) {
            fd[i] = sfix[i] ? 0.0 : (fip[i] - fim[i]) / (2.0 * eps);
            if (sfix[i]) kf[i] = 0.0;
        }
        fd_err[k] = rel_diff(kf, fd);
    }
    const double t_err = rel_diff(kv[0], kv[1]);
    check(fd_err[0] < 1e-6, "am iso tangent: compact FD tangent err=" + std::to_string(fd_err[0] * 1e9) + "e-9");
    check(fd_err[1] < 1e-9, "am iso tangent: non-compact FD tangent err=" + std::to_string(fd_err[1] * 1e9) + "e-9");
    check(t_err <= 1e-12, "am iso tangent: compact vs non-compact tangent err=" + std::to_string(t_err));
    std::printf("  [PASS] AM isotropic eig NLGEOM exact tangent (E=%d, FD compact=%.2e, non-compact=%.2e, "
                "compact vs non-compact=%.2e)\n", mc.n_elems, fd_err[0], fd_err[1], t_err);
}

// 2. Strain-free history and rebirth: ADD SF -> REMOVE -> ADD SF (L3) and active -> REMOVE -> ADD SF (L2).
//    compute_nodal_stress replays every step from q alone (no per-step Gauss-point snapshots). The replay matches
//    the non-compact reference and, for each step k, the live stress right after solving the deck cut at step k.
void test_am_strain_free_history()
{
    const std::string mesh = am_layer_mesh(4);
    const std::vector<std::string> steps = {
        am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL3, L4\n*INHERENT STRAIN\nL1, -2e-3, -2e-3, -2e-3\nL2, -2e-3, -2e-3, -2e-3\n"),
        am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL3\n"),
        am_step("*INHERENT STRAIN\nL3, -3e-3, -1e-3, -2e-3, 5e-4, -3e-4, 2e-4\n"),
        am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL3\n"),
        am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL3\n*INHERENT STRAIN\nL3, -1e-3, -1e-3, -3e-3\n"),
        am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL2, L3\n"),
        am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL2, L3\n*INHERENT STRAIN\nL2, -2e-3, -3e-3, -1e-3, 0.0, 4e-4, 0.0\n")};
    std::string deck = mesh;
    for (const auto &st : steps) deck += st;
    Model mc = build_deck_model(deck);
    Model mn = build_deck_model(deck);
    NlSolveOpts opt;
    opt.tol_f = 1e-11;
    opt.tol_u = 1e-11;
    NlSolidProblem pc(mc);
    std::unique_ptr<NlSolidProblem> pn(with_no_compact([&] { return new NlSolidProblem(mn); }));
    check(pc.compact_state(), "am history: compact_state_ must stay on");
    NlSolveOut rc = solve_nonlinear(pc, opt);
    NlSolveOut rn = solve_nonlinear(*pn, opt);
    const size_t ns = rc.q.size();
    check(ns == 7 && rn.q.size() == 7, "am history: expected 7 step outputs");
    check(pc.n_stress_snapshots() == 0 && pn->n_stress_snapshots() == 0, "am history: elastic AM must keep no stress snapshots");
    double q_err = 0.0, s_err = 0.0, r_err = 0.0, s_max = 0.0;
    std::vector<Vec> sc(ns);
    for (size_t s = 0; s < ns; s++) {
        q_err = std::max(q_err, rel_diff(rc.q[s], rn.q[s]));
        Vec sn;
        pc.begin_step((int)s);
        pc.compute_nodal_stress(rc.q[s], sc[s]);
        pn->begin_step((int)s);
        pn->compute_nodal_stress(rn.q[s], sn);
        s_err = std::max(s_err, rel_diff(sc[s], sn));
        for (double x : sn) s_max = std::max(s_max, std::fabs(x));
    }
    for (size_t k = 0; k < ns; k++) {
        std::string dk = mesh;
        for (size_t j = 0; j <= k; j++) dk += steps[j];
        Model mk = build_deck_model(dk);
        NlSolidProblem pk(mk);
        NlSolveOut rk = solve_nonlinear(pk, opt);
        Vec sl;
        pk.compute_nodal_stress(rk.q.back(), sl);
        r_err = std::max(r_err, rel_diff(sc[k], sl));
    }
    check(pc.n_stress_snapshots() == 0, "am history: the stress replay must not store snapshots");
    check(s_max > 1.0, "am history: the eigenstrain history must leave a residual stress");
    check(q_err < 1e-8, "am history: q vs non-compact err=" + std::to_string(q_err));
    check(s_err < 1e-8, "am history: stress vs non-compact err=" + std::to_string(s_err));
    check(r_err <= 1e-9, "am history: replay vs live stress err=" + std::to_string(r_err));
    std::printf("  [PASS] AM strain-free history + rebirth (q_err=%.2e, stress_err=%.2e, replay_vs_live=%.2e, |S|max=%.1f)\n",
                q_err, s_err, r_err, s_max);
}

// 3. eig_first_tan_ under compact: a large compressive eigenstrain under NLGEOM (> 64 elements) converges, the
//    second application starts from the committed state, and both match the non-compact reference.
void test_am_compact_first_tangent()
{
    std::string deck = am_layer_mesh(4);
    deck += am_step("*INHERENT STRAIN\nEALL, -3e-2, -3e-2, -4e-2\n");
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL4\n");
    deck += am_step("*INHERENT STRAIN\nL1, -5e-2, -4e-2, -6e-2, 1e-2, 0.0, -1e-2\nL2, -5e-2, -4e-2, -6e-2, 1e-2, 0.0, -1e-2\nL3, -5e-2, -4e-2, -6e-2, 1e-2, 0.0, -1e-2\n");
    Model mc = build_deck_model(deck);
    Model mn = build_deck_model(deck);
    check(mc.n_elems > 64, "am first tan: needs > 64 elements");
    NlSolveOpts opt;
    opt.tol_f = 1e-10;
    opt.tol_u = 1e-10;
    NlSolidProblem pc(mc);
    std::unique_ptr<NlSolidProblem> pn(with_no_compact([&] { return new NlSolidProblem(mn); }));
    check(pc.compact_state(), "am first tan: compact_state_ must stay on");
    NlSolveOut rc = solve_nonlinear(pc, opt);
    NlSolveOut rn = solve_nonlinear(*pn, opt);
    check(rc.q.size() == 3 && rn.q.size() == 3, "am first tan: expected 3 step outputs");
    double q_err = 0.0, umax = 0.0;
    for (size_t s = 0; s < rc.q.size(); s++) q_err = std::max(q_err, rel_diff(rc.q[s], rn.q[s]));
    for (double x : rc.q.back()) umax = std::max(umax, std::fabs(x));
    check(umax > 1e-2, "am first tan: the eigenstrain must deform the block");
    check(q_err < 1e-7, "am first tan: q vs non-compact err=" + std::to_string(q_err));
    check(rc.total_cutbacks == rn.total_cutbacks, "am first tan: compact cut back where the reference did not");
    std::printf("  [PASS] AM compact first tangent, large eigenstrain (E=%d, q_err=%.2e, newton %d vs %d, cutbacks %d)\n",
                mc.n_elems, q_err, rc.total_newton, rn.total_newton, rc.total_cutbacks);
}

// 4. The residual-packed tangent (st8_from_res_) is reused only for the same q, load factor and active set.
void test_am_tangent_reuse_fingerprint()
{
    std::string deck = am_layer_mesh(4);
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL4\n*INHERENT STRAIN\nL1, -3e-3, -2e-3, -1e-3, 4e-4, 0.0, -2e-4\nL2, -3e-3, -2e-3, -1e-3, 4e-4, 0.0, -2e-4\nL3, -3e-3, -2e-3, -1e-3, 4e-4, 0.0, -2e-4\n");
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL4\n*INHERENT STRAIN\nL4, -2e-3, -2e-3, -2e-3\n");
    Model mc = build_deck_model(deck);
    Model mr = build_deck_model(deck);
    Model mn = build_deck_model(deck);
    NlSolidProblem pc(mc);
    // Reference tangents: a second compact problem driven exactly like the non-compact one (never reuses). The
    // non-compact path carries the exact general eigenstrain pullback, the compact SIMD tangent the eig_tan_f_scale
    // fit (exact for isotropic e0 only), so with the shear e0 of L1-L3 pn agrees with pc only to the fit error.
    NlSolidProblem pr(mr);
    std::unique_ptr<NlSolidProblem> pn(with_no_compact([&] { return new NlSolidProblem(mn); }));
    check(pc.compact_state() && pr.compact_state(), "am reuse: compact_state_ must stay on");
    NlSolveOpts opt;
    opt.tol_f = 1e-10;
    opt.tol_u = 1e-10;
    NlSolveOut rc = solve_nonlinear(pc, opt);
    NlSolveOut rr = solve_nonlinear(pr, opt);
    NlSolveOut rn = solve_nonlinear(*pn, opt);
    check(rc.q.size() == 2 && rr.q.size() == 2 && rn.q.size() == 2, "am reuse: expected 2 step outputs");
    pc.begin_step(1);
    pr.begin_step(1);
    pn->begin_step(1);
    Vec q = rc.q[0], dq = make_rand_free_vec(mc, 31ULL), f0, f1, kv, kn, g0, g1;
    double qn = 0.0;
    for (double x : q) qn = std::max(qn, std::fabs(x));
    const auto &sfix = pc.step_fixed();
    for (size_t i = 0; i < q.size(); i++) if (!sfix[i]) q[i] += 0.02 * qn * dq[i];
    Vec v = make_rand_free_vec(mc, 32ULL);
    for (size_t i = 0; i < v.size(); i++) if (sfix[i]) v[i] = 0.0;

    check(pc.eval_residual(q, 0.5, f0, f1), "am reuse: residual failed");
    pc.update_tangent(q, 0.5);
    check(pc.last_tangent_reused_residual(), "am reuse: same q and load factor must reuse the residual tangent");

    // Same q, new load factor: the eigenstrain (and so the tangent state) changes, no reuse.
    check(pc.eval_residual(q, 0.5, f0, f1), "am reuse: residual failed");
    pc.update_tangent(q, 0.9).apply(v, kv);
    check(!pc.last_tangent_reused_residual(), "am reuse: a new load factor must not reuse the residual tangent");
    check(pr.eval_residual(q, 0.9, g0, g1), "am reuse: reference residual failed");
    pr.update_tangent(q, 0.9).apply(v, kn);
    const double e_lam = rel_diff(kv, kn);
    check(e_lam <= 1e-10, "am reuse: tangent after a load-factor change err=" + std::to_string(e_lam));
    Vec kx;
    check(pn->eval_residual(q, 0.9, g0, g1), "am reuse: non-compact residual failed");
    pn->update_tangent(q, 0.9).apply(v, kx);
    check(!pn->last_tangent_reused_residual(), "am reuse: the non-compact path never reports reuse");
    const double e_lam_nc = rel_diff(kv, kx);
    check(e_lam_nc < 2e-2, "am reuse: compact vs exact non-compact tangent err=" + std::to_string(e_lam_nc));

    // Same q and load factor, new active set (step 0 mask, L4 removed): no reuse.
    check(pc.eval_residual(q, 0.5, f0, f1), "am reuse: residual failed");
    pc.begin_step(0);
    pr.begin_step(0);
    const auto &sfix0 = pc.step_fixed();
    for (size_t i = 0; i < v.size(); i++) if (sfix0[i]) v[i] = 0.0;
    pc.update_tangent(q, 0.5).apply(v, kv);
    check(!pc.last_tangent_reused_residual(), "am reuse: a new active set must not reuse the residual tangent");
    check(pr.eval_residual(q, 0.5, g0, g1), "am reuse: reference residual failed");
    pr.update_tangent(q, 0.5).apply(v, kn);
    const double e_act = rel_diff(kv, kn);
    check(e_act <= 1e-10, "am reuse: tangent after an active-set change err=" + std::to_string(e_act));
    std::printf("  [PASS] AM st8_from_res_ fingerprint (lambda err=%.2e, active-set err=%.2e, vs exact non-compact=%.2e)\n",
                e_lam, e_act, e_lam_nc);
}

// 5. Birth-step fast path: a pure ADD=STRAIN FREE step (no load, no eigenstrain, no BC change) is accepted at
//    Newton iteration 0 with no Krylov work and leaves q unchanged. A following ADD + eigenstrain step and an
//    ADD + *CLOAD step run Newton as usual. Parity: the same decks with a zero *INHERENT STRAIN on the born layer
//    (which turns the fast path off) give the same step solutions.
void test_am_birth_fast_path()
{
    const std::string mesh = am_layer_mesh(4);
    const int gy = 5, gz = 9;
    const int top = (6 * gy + 4) * gz + 8 + 1; // nid(6, 4, 8): top corner node of L4
    const std::string s1 = am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL3, L4\n*INHERENT STRAIN\n"
                                   "L1, -3e-3, -2e-3, -2.5e-3\nL2, -3e-3, -2e-3, -1e-3, 4e-4, -2e-4, 3e-4\n");
    const std::string birth = "*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL3\n";
    const std::string birth_off = birth + "*INHERENT STRAIN\nL3, 0.0, 0.0, 0.0\n";
    const std::string s3_eig = am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL4\n*INHERENT STRAIN\n"
                                       "L3, -2e-3, -3e-3, -1e-3, -3e-4, 2e-4, 1e-4\n");
    const std::string s3_cl = am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL4\n*CLOAD\n" +
                                      std::to_string(top) + ", 3, 25.0\n");
    NlSolveOpts opt;
    opt.tol_f = 1e-11;
    opt.tol_u = 1e-11;
    double q_err = 0.0, q_birth = 0.0;
    int nw3[2] = {0, 0};
    for (int v = 0; v < 2; v++) {
        const std::string &s3 = v == 0 ? s3_eig : s3_cl;
        Model mf = build_deck_model(mesh + s1 + am_step(birth) + s3);
        Model mr = build_deck_model(mesh + s1 + am_step(birth_off) + s3);
        check(mf.n_elems > 64, "am birth: needs > 64 elements");
        NlSolidProblem pf(mf), pr(mr);
        check(pf.compact_state(), "am birth: compact_state_ must stay on");
        NlSolveOut rf = solve_nonlinear(pf, opt);
        NlSolveOut rr = solve_nonlinear(pr, opt);
        check(rf.q.size() == 3 && rr.q.size() == 3, "am birth: expected 3 step outputs");
        check(rf.newton_per_step[1] == 0 && rf.krylov_per_step[1] == 0,
              "am birth: pure ADD=STRAIN FREE step must take 0 Newton / 0 Krylov, got " +
                  std::to_string(rf.newton_per_step[1]) + " / " + std::to_string(rf.krylov_per_step[1]));
        double d = 0.0;
        for (size_t i = 0; i < rf.q[1].size(); i++) d = std::max(d, std::fabs(rf.q[1][i] - rf.q[0][i]));
        check(d == 0.0, "am birth: the fast-path step must keep q unchanged");
        q_birth = std::max(q_birth, rel_diff(rf.q[1], rr.q[1]));
        check(rf.newton_per_step[2] > 0 && rf.krylov_per_step[2] > 0,
              std::string("am birth: the ADD + ") + (v == 0 ? "eigenstrain" : "CLOAD") + " step must run Newton");
        nw3[v] = rf.newton_per_step[2];
        for (size_t s = 0; s < 3; s++) q_err = std::max(q_err, rel_diff(rf.q[s], rr.q[s]));
        // The born step is accepted at the previous equilibrium: its final relative residual meets the step tolerance.
        check(rf.rel_res.size() == 3 && rf.rel_res[1] <= opt.tol_f,
              "am birth: born state not in equilibrium, rel_res=" + std::to_string(rf.rel_res[1]));
    }
    check(q_birth <= 1e-9, "am birth: fast-path birth q vs full Newton err=" + std::to_string(q_birth));
    check(q_err <= 1e-8, "am birth: step solutions vs full Newton err=" + std::to_string(q_err));
    std::printf("  [PASS] AM birth fast path (0 Newton / 0 Krylov on pure ADD SF; next step newton eig=%d cload=%d; "
                "birth_err=%.2e, q_err=%.2e)\n", nw3[0], nw3[1], q_birth, q_err);
}

// 6. Coarse AMG on layer births: baseplate L1..L4 + 8 build layers L5..L12, 16 steps (REMOVE, 7 x (ADD SF,
//    INHERENT STRAIN), then baseplate REMOVE with a 3-2-1 *BOUNDARY, OP=NEW). The pure births rebuild nothing, so
//    rebuilds stay at one per strained layer plus the BC change, no refresh, and no AMG built one Newton
//    iteration ago is rebuilt again. The non-compact path gives the same displacements and stresses.
void test_am_amg_layers()
{
    const int nz = 12, nb = 4, gy = 5, gz = 2 * nz + 1;
    auto nid = [&](int i, int j, int k) { return (i * gy + j) * gz + k + 1; };
    std::string deck = am_layer_mesh(nz);
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL6, L7, L8, L9, L10, L11, L12\n*INHERENT STRAIN\n"
                    "L5, -3e-3, -3e-3, -2e-3, 3e-4, -2e-4, 1e-4\n");
    for (int k = nb + 2; k <= nz; k++) {
        deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL" + std::to_string(k) + "\n");
        deck += am_step("*INHERENT STRAIN\nL" + std::to_string(k) + ", -3e-3, -3e-3, -2e-3, 3e-4, -2e-4, 1e-4\n");
    }
    deck += am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL1, L2, L3, L4\n*BOUNDARY, OP=NEW\n" +
                    std::to_string(nid(0, 0, 2 * nb)) + ", 1, 3, 0.0\n" + std::to_string(nid(6, 0, 2 * nb)) + ", 2, 3, 0.0\n" +
                    std::to_string(nid(0, 4, 2 * nb)) +
                    ", 3, 3, 0.0\n");
    Model md = build_deck_model(deck), mn = build_deck_model(deck);
    NlSolveOpts opt;
    opt.tol_f = 1e-11;
    opt.tol_u = 1e-11;
    NlSolidProblem pd(md);
    check(pd.compact_state(), "am defer: compact_state_ must stay on");
    NlSolveOut rd = solve_nonlinear(pd, opt);
    std::unique_ptr<NlSolidProblem> pn(with_no_compact([&] { return new NlSolidProblem(mn); }));
    NlSolveOut rn = solve_nonlinear(*pn, opt);
    check(rd.q.size() == 16 && rn.q.size() == 16, "am defer: expected 16 step outputs");
    check(rd.precond_builds == 1 && rd.precond_rebuilds <= 8,
          "am defer: precond_rebuilds=" + std::to_string(rd.precond_rebuilds) + " (need <= 7 births + 1 BC change)");
    check(rd.precond_refreshes == 0, "am defer: precond_refreshes=" + std::to_string(rd.precond_refreshes) + " (need 0)");
    for (int s = 1; s < 15; s += 2)
        check(rd.newton_per_step[(size_t)s] == 0 && rd.krylov_per_step[(size_t)s] == 0,
              "am defer: pure birth step " + std::to_string(s + 1) + " must take 0 Newton / 0 Krylov");
    double q_n = 0.0, umax = 0.0;
    for (size_t s = 0; s < 16; s++) q_n = std::max(q_n, rel_diff(rd.q[s], rn.q[s]));
    for (double x : rd.q.back()) umax = std::max(umax, std::fabs(x));
    check(umax > 1e-4, "am defer: the build must deform");
    Vec sd, sn;
    pd.begin_step(15);
    pd.compute_nodal_stress(rd.q.back(), sd);
    pn->begin_step(15);
    pn->compute_nodal_stress(rn.q.back(), sn);
    const double s_n = rel_diff(sd, sn);
    check(rel_diff(rd.q.back(), rn.q.back()) <= 1e-9 && s_n <= 1e-9,
          "am defer: final q/stress vs non-compact err=" + std::to_string(q_n) + "/" + std::to_string(s_n));
    std::printf("  [PASS] AM layer AMG, 8 layers / 16 steps (E=%d, rebuilds %d, refreshes %d, newton %d, krylov %d; "
                "q err %.2e, stress err %.2e)\n",
                md.n_elems, rd.precond_rebuilds, rd.precond_refreshes, rd.total_newton, rd.total_krylov, q_n, s_n);
}

// One-solve AM build (am_onesolve.hpp). A 12-layer block: 4 base layers, layer 5 strained in step 1, layers 6..12
// added strain-free then strained (two steps a layer, or one step a layer with a ramped strain and a breakpoint at
// 1e-7), and optionally a last step that cuts the base off and holds the part 3-2-1.
std::string am1_deck(bool nlgeom, bool one_step, bool cut, const std::string &extra_mat = "", const std::string &mid = "")
{
    const int nz = 12, nb = 4, gy = 5, gz = 2 * nz + 1;
    auto nid = [&](int i, int j, int k) { return (i * gy + j) * gz + k + 1; };
    std::string mesh = am_layer_mesh(nz);
    if (!extra_mat.empty()) {
        const std::string key = "110000.0, 0.3\n";
        mesh.replace(mesh.find(key), key.size(), key + extra_mat);
    }
    std::string deck = mesh;
    if (one_step) deck += "*AMPLITUDE, NAME=BIRTH_BP\n0.0, 0.0, 1e-7, 0.0, 1.0, 1.0\n";
    auto step = [&](const std::string &body) {
        return std::string(nlgeom ? "*STEP, NLGEOM, INC=100\n" : "*STEP, INC=100\n") + "*STATIC\n1.0, 1.0, 1e-9, 1.0\n" + body + "*END STEP\n";
    };
    const std::string add = nlgeom ? "*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\n" : "*MODEL CHANGE, TYPE=ELEMENT, ADD=WITH STRAIN\n";
    std::string rm;
    for (int k = nb + 2; k <= nz; k++) rm += (rm.empty() ? "L" : ", L") + std::to_string(k);
    deck += step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n" + rm + "\n*INHERENT STRAIN\nL5, -3e-3, -3e-3, -2e-3, 3e-4, -2e-4, 1e-4\n");
    for (int k = nb + 2; k <= nz; k++) {
        const std::string L = "L" + std::to_string(k);
        const std::string eig = L + ", -3e-3, -2.5e-3, -2e-3, 3e-4, -2e-4, 1e-4\n";
        if (one_step)
            deck += step(add + L + "\n*CLOAD, AMPLITUDE=BIRTH_BP\n1, 1, 0.0\n*INHERENT STRAIN, RAMP=YES\n" + eig);
        else {
            deck += step(add + L + "\n");
            deck += step("*INHERENT STRAIN\n" + eig);
        }
        if (k == 8 && !mid.empty()) deck += step(mid);
    }
    if (cut)
        deck += step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL1, L2, L3, L4\n*BOUNDARY, OP=NEW\n" + std::to_string(nid(0, 0, 2 * nb)) +
                     ", 1, 3, 0.0\n" + std::to_string(nid(6, 0, 2 * nb)) + ", 2, 3, 0.0\n" + std::to_string(nid(0, 4, 2 * nb)) + ", 3, 3, 0.0\n");
    return deck;
}

// The step-by-step and the one-solve run of one deck: the largest q error over the steps `cmp`, and the stress error
// at the last step (both relative, 2-norm).
struct Am1Cmp { double q = 0.0, s = 0.0, umax = 0.0; int steps = 0; std::string why; bool eligible = false; };
std::string am1_g(double x) { char b[32]; std::snprintf(b, sizeof b, "%.3e", x); return b; }

Am1Cmp am1_compare(const std::string &deck, bool all_steps, int fine_layers = 0)
{
    Model ma = build_deck_model(deck), mb = build_deck_model(deck);
    NlSolidProblem pa(ma), pb(mb);
    Am1Cmp c;
    c.eligible = am_onesolve_eligible(pb, mb, &c.why);
    NlSolveOpts opt;
    opt.tol_f = 1e-10;
    opt.tol_u = 1e-10;
    NlSolveOut ra = solve_nonlinear(pa, opt);
    NlSolveOpts ob = opt;
    ob.am_onesolve = true;
    ob.am_fine_layers = fine_layers;
    NlSolveOut rb = solve_nonlinear_am(pb, mb, ob);
    const int ns = (int)ma.step_data.size();
    check((int)ra.q.size() == ns && (int)rb.q.size() == ns && (int)rb.rel_res.size() == ns, "am1: one output per step");
    c.steps = ns;
    const bool cut = ma.step_data.back().elem_eigen.empty() && ma.step_data.back().added_strain_free.empty();
    for (int s = 0; s < ns; s++) {
        if (!all_steps && s < ns - (cut ? 2 : 1)) continue;
        c.q = std::max(c.q, rel_diff(rb.q[(size_t)s], ra.q[(size_t)s]));
    }
    for (double x : ra.q.back()) c.umax = std::max(c.umax, std::fabs(x));
    Vec sa, sb;
    pa.begin_step(ns - 1);
    pa.compute_nodal_stress(ra.q.back(), sa);
    pb.begin_step(ns - 1);
    pb.compute_nodal_stress(rb.q.back(), sb);
    c.s = rel_diff(sb, sa);
    return c;
}

// 1. Eligibility: both deck forms, with and without the cut, qualify; plasticity, a mid-build removal and a load do not,
//    and solve_nonlinear_am then gives the step-by-step result.
void test_am_onesolve_eligibility()
{
    std::string why;
    for (int f = 0; f < 4; f++) {
        const std::string deck = am1_deck(true, f & 1, f & 2);
        Model m = build_deck_model(deck);
        NlSolidProblem p(m);
        check(am_onesolve_eligible(p, m, &why), "am1 eligible: form " + std::to_string(f) + " refused (" + why + ")");
    }
    struct Bad { const char *name; std::string deck; } bad[] = {
        {"plastic", am1_deck(true, false, true, "*PLASTIC\n200., 0.\n400., 0.1\n")},
        {"mid-build removal", am1_deck(true, false, true, "", "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL8\n")},
        {"load", am1_deck(true, false, true, "", "*CLOAD\n17, 3, 1.0\n")},
    };
    for (auto &b : bad) {
        Model m = build_deck_model(b.deck);
        NlSolidProblem p(m);
        check(!am_onesolve_eligible(p, m, &why), std::string("am1 eligible: ") + b.name + " must be refused");
    }
    // The refused plastic deck falls back to the steps: same result as solve_nonlinear
    {
        Model ma = build_deck_model(bad[0].deck), mb = build_deck_model(bad[0].deck);
        NlSolidProblem pa(ma), pb(mb);
        NlSolveOpts opt;
        NlSolveOut ra = solve_nonlinear(pa, opt);
        opt.am_onesolve = true;
        NlSolveOut rb = solve_nonlinear_am(pb, mb, opt);
        check(ra.q.size() == rb.q.size() && rel_diff(rb.q.back(), ra.q.back()) == 0.0, "am1 fallback: plastic deck must solve step by step");
        check(rb.total_newton == ra.total_newton, "am1 fallback: same Newton count");
    }
    std::printf("PASS am_onesolve eligibility (2 forms x cut, plastic / mid-build removal / load refused, fallback exact)\n");
}

// 2. Small strain: the offsets are the step solutions, so every step matches the step-by-step run to rounding.
void test_am_onesolve_small_strain()
{
    for (int f = 0; f < 2; f++) {
        const Am1Cmp c = am1_compare(am1_deck(false, false, f == 1), true);
        check(c.eligible, "am1 small strain: refused (" + c.why + ")");
        check(c.umax > 1e-4, "am1 small strain: the build must deform");
        check(c.q < 1e-8 && c.s < 1e-6, "am1 small strain: q err=" + am1_g(c.q) + " stress err=" + am1_g(c.s));
    }
    std::printf("PASS am_onesolve small strain (all steps exact, with and without the cut)\n");
}

// 3. NLGEOM, both deck forms, with the cut: the built and cut-off shapes and the last stress within 0.5 %; with the
//    whole part in the fine band (no tet4 foundation) too.
void test_am_onesolve_nlgeom()
{
    for (int f = 0; f < 2; f++)
        for (int band : {0, 100}) {
            const Am1Cmp c = am1_compare(am1_deck(true, f == 1, true), false, band);
            check(c.eligible, "am1 nlgeom: refused (" + c.why + ")");
            check(c.q < 5e-3 && c.s < 5e-3, std::string("am1 nlgeom ") + (f ? "1-step" : "2-step") + " band " + std::to_string(band) +
                                               ": q err=" + am1_g(c.q) + " stress err=" + am1_g(c.s));
            std::printf("  am1 nlgeom %s band %d: built/cut q err %.2e, cut stress err %.2e\n", f ? "1-step" : "2-step", band, c.q, c.s);
        }
    const Am1Cmp c = am1_compare(am1_deck(true, false, false), false);
    check(c.q < 5e-3 && c.s < 5e-3, "am1 nlgeom no cut: q err=" + am1_g(c.q) + " stress err=" + am1_g(c.s));
    std::printf("PASS am_onesolve nlgeom (2 forms, cut and no cut, within 0.5 %%)\n");
}

// Warp every node of a deck by a smooth nonlinear map: mid-side nodes leave the straight edge midpoints, so the
// C3D10 elements are curved (per-Gauss-point Jacobians).
std::string warp_deck_nodes(const std::string &deck)
{
    std::istringstream in(deck);
    std::ostringstream out;
    out << std::setprecision(17);
    std::string line;
    bool in_node = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line[0] == '*') {
            in_node = line == "*NODE";
            out << line << "\n";
            continue;
        }
        if (!in_node) {
            out << line << "\n";
            continue;
        }
        int id;
        double x, y, z;
        char c;
        std::istringstream ls(line);
        ls >> id >> c >> x >> c >> y >> c >> z;
        const double xw = x + 0.06 * std::sin(1.1 * y + 0.4 * z);
        const double yw = y + 0.05 * std::sin(0.9 * x) * std::cos(0.7 * z);
        const double zw = z + 0.04 * std::sin(1.3 * x + 0.8 * y);
        out << id << ", " << xw << ", " << yw << ", " << zw << "\n";
    }
    return out.str();
}

// 7. 4-wide FP64 eigenstrain residual (eig_compact) vs the non-compact per-Gauss-point residual: affine and curved
//    C3D10 (> 64 elements), diagonal and shear inherent strain, small strain and NLGEOM (with a strain-free birth).
void test_am_eig_compact_v4_parity()
{
    double worst = 0.0;
    for (int curved = 0; curved < 2; curved++)
        for (int nl = 0; nl < 2; nl++) {
            std::string deck = am_layer_mesh(4);
            if (curved) deck = warp_deck_nodes(deck);
            std::string steps = am_step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL4\n*INHERENT STRAIN\n"
                                        "L1, -3e-3, -2e-3, -1e-3\nL2, -3e-3, -2e-3, -1e-3, 6e-4, -4e-4, 3e-4\n"
                                        "L3, -2e-3, -2.5e-3, -3e-3\n");
            // Strain-free births need NLGEOM: the small-strain variant strains an active layer instead.
            steps += am_step(nl ? "*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nL4\n*INHERENT STRAIN\n"
                                  "L4, -2e-3, -3e-3, -1e-3, -5e-4, 2e-4, 4e-4\n"
                                : "*INHERENT STRAIN\nL3, -2e-3, -3e-3, -1e-3, -5e-4, 2e-4, 4e-4\n");
            if (!nl) {
                for (size_t p = steps.find("*STEP, NLGEOM, "); p != std::string::npos; p = steps.find("*STEP, NLGEOM, "))
                    steps.replace(p, 15, "*STEP, ");
            }
            deck += steps;
            Model mc = build_deck_model(deck);
            Model mn = build_deck_model(deck);
            check(mc.n_elems > 64, "am v4: needs > 64 elements");
            NlSolveOpts opt;
            opt.tol_f = 1e-10;
            opt.tol_u = 1e-10;
            NlSolidProblem pc(mc);
            std::unique_ptr<NlSolidProblem> pn(with_no_compact([&] { return new NlSolidProblem(mn); }));
            check(pc.compact_state() && !pn->compact_state(), "am v4: compact flags");
            NlSolveOut rc = solve_nonlinear(pc, opt);
            NlSolveOut rn = solve_nonlinear(*pn, opt);
            check(rc.q.size() == 2 && rn.q.size() == 2, "am v4: expected 2 step outputs");
            // The strain-free birth of step 2 (NLGEOM) takes its offset from each problem's own converged step-1
            // solution. The non-compact path carries the exact eigenstrain tangent and the compact one the
            // eig_tan_f_scale fit, so their Newton paths (and those solutions) differ at the solver tolerance; the
            // step-2 bound scales with that difference. Step 1 and the small-strain steps keep round-off parity.
            const double dq0 = rel_diff(rc.q[0], rn.q[0]);
            for (int s = 0; s < 2; s++) {
                const double tol = (nl && s == 1) ? std::max(1e-13, 1e3 * dq0) : 1e-13;
                Vec q = rc.q[(size_t)s], dq = make_rand_free_vec(mc, 9001ULL + (uint64_t)s);
                double qn = 1e-3;
                for (double v : q) qn = std::max(qn, std::fabs(v));
                pc.begin_step(s);
                pn->begin_step(s);
                const auto &sfix = pc.step_fixed();
                for (size_t i = 0; i < q.size(); i++) if (!sfix[i]) q[i] += 0.3 * qn * dq[i];
                for (double lam : {0.35, 1.0}) {
                    Vec fic, fec, fin_, fen;
                    check(pc.eval_residual(q, lam, fic, fec) && pn->eval_residual(q, lam, fin_, fen), "am v4: residual failed");
                    const double e = rel_diff(fic, fin_);
                    worst = std::max(worst, e);
                    char eb[32];
                    std::snprintf(eb, sizeof(eb), "%.3e", e);
                    std::snprintf(eb + 16, sizeof(eb) - 16, "%.3e", dq0);
                    check(e <= tol, "am v4: residual vs non-compact (curved=" + std::to_string(curved) +
                                        ", nlgeom=" + std::to_string(nl) + ", step " + std::to_string(s + 1) +
                                        ", lam=" + std::to_string(lam) + ") err=" + std::string(eb) +
                                        " (step-1 q diff " + std::string(eb + 16) + ")");
                }
            }
        }
    std::printf("  [PASS] AM 4-wide eigenstrain residual parity (affine+curved, small strain+NLGEOM, max err=%.2e)\n", worst);
}

// The return of four small-strain points at once against one point at a time (elastic, at yield, far beyond, unloading, and
// neighbours of another kind and material), then a block of straight elements against the path with a record per point.
void test_j2_four_at_once()
{
#ifdef __GNUC__
    const YieldCurve steel = {{200.0, 0.0}, {260.0, 0.05}, {300.0, 0.15}}, soft = {{20.0, 0.0}, {25.0, 0.3}};
    const YieldCurve *const kinds[3] = {&steel, &soft, nullptr};
    uint64_t seed = 271828182845ULL;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (double)(seed >> 11) / 4503599627370496.0 - 1.0; };
    double worst = 0.0;
    int seen[3] = {0, 0, 0}; // elastic, yielding, plastic tangent without yielding
    for (int run = 0; run < 4000; run++) {
        const bool loading = run % 2 == 1;
        j2_v4 lam, mu, H[9], ep[6], eq;
        double Hs[4][9], eps[4][6], eqs[4], ls[4], ms[4];
        const YieldCurve *curve[4];
        for (int l = 0; l < 4; l++) {
            const int kind = (int)(1.5 * (rnd() + 1.0)) % 3;
            curve[l] = kinds[kind];
            ls[l] = 5000.0 * (1.5 + rnd());
            ms[l] = 4000.0 * (1.5 + rnd());
            const double size = std::pow(10.0, -3.0 + 2.0 * rnd());
            for (double &h : Hs[l]) h = size * rnd();
            const bool used = rnd() > 0.0;
            eqs[l] = used ? 0.1 * (rnd() + 1.0) : 0.0;
            for (double &e : eps[l]) e = used ? 0.01 * rnd() : 0.0;
            eps[l][2] = -eps[l][0] - eps[l][1];
            if (curve[l] && rnd() > 0.3) { // onto the yield surface: scale the strain beyond the plastic one
                J2Point<double> p;
                const YieldCurve *none = nullptr;
                j2_return_small(ls[l], ms[l], &none, Hs[l], eps[l], eqs[l], false, false, p);
                const double m = (p.S[0] + p.S[1] + p.S[2]) / 3.0, d[6] = {p.S[0] - m, p.S[1] - m, p.S[2] - m, p.S[3], p.S[4], p.S[5]};
                const double f = std::sqrt(2.0 / 3.0) * eval_hardening_sy(*curve[l], eqs[l]) / std::sqrt(j2_dot(d, d));
                const int at[9] = {0, 3, 5, 3, 1, 4, 5, 4, 2};
                double h[9];
                for (int k = 0; k < 9; k++) h[k] = eps[l][at[k]] + f * (0.5 * (Hs[l][k] + Hs[l][3 * (k % 3) + k / 3]) - eps[l][at[k]]);
                std::copy(h, h + 9, Hs[l]);
            }
        }
        for (int l = 0; l < 4; l++) {
            lam[l] = ls[l]; mu[l] = ms[l]; eq[l] = eqs[l];
            for (int k = 0; k < 6; k++) ep[k][l] = eps[l][k];
            for (int k = 0; k < 9; k++) H[k][l] = Hs[l][k];
        }
        J2Point<j2_v4> four;
        check(j2_return_small(lam, mu, curve, H, ep, eq, false, loading, four), "four points at once: the return failed");
        for (int l = 0; l < 4; l++) {
            J2Point<double> one;
            check(j2_return_small(ls[l], ms[l], &curve[l], Hs[l], eps[l], eqs[l], false, loading, one), "one point: the return failed");
            check(one.active == (four.active[l] != 0), "four points at once: another point yields");
            seen[!one.active ? 0 : one.eq_p > eqs[l] ? 1 : 2]++;
            double sig = 1e-300;
            for (int k = 0; k < 6; k++) sig = std::max(sig, std::fabs(one.S[k]));
            for (int k = 0; k < 6; k++) {
                worst = std::max(worst, std::fabs(one.S[k] - four.S[k][l]) / sig);
                worst = std::max(worst, std::fabs(one.n[k] - four.n[k][l]));
                worst = std::max(worst, std::fabs(one.eps_p[k] - four.eps_p[k][l]));
            }
            worst = std::max(worst, std::fabs(one.eq_p - four.eq_p[l]));
            worst = std::max(worst, std::fabs(one.lam - four.lam[l]) / ls[l]);
            worst = std::max(worst, std::fabs(one.mu - four.mu[l]) / ms[l]);
            worst = std::max(worst, std::fabs(one.cn - four.cn[l]) / ms[l]);
        }
    }
    check(seen[0] > 1000 && seen[1] > 1000 && seen[2] > 100, "four points at once: a kind of point is missing: " + std::to_string(seen[0]) + ", " + std::to_string(seen[1]) + ", " + std::to_string(seen[2]));
    check(worst < 1e-12, "four points at once differ from one: " + std::to_string(worst));

    std::string deck = block_c3d10_deck(3, 2, 2, 3.0, 1.0, 1.0);
    deck.replace(deck.find("*STEP, NLGEOM"), 13, "*STEP");
    deck.replace(deck.find("2000.0, 0.3\n"), 12, "2000.0, 0.3\n*PLASTIC\n2.0, 0.0\n3.0, 0.01\n4.0, 0.1\n");
    Model ma = build_deck_model(deck), mb = build_deck_model(deck);
    NlSolidProblem a(ma);
    std::unique_ptr<NlSolidProblem> b(with_no_compact([&] { return new NlSolidProblem(mb); }));
    a.begin_step(0);
    b->begin_step(0);
    const Vec dir = make_rand_free_vec(ma, 5551212ULL), back = make_rand_free_vec(ma, 9876543ULL), v = make_rand_free_vec(ma, 13579ULL);
    double err[2][3];
    for (int inc = 0; inc < 2; inc++) {
        Vec q = dir, fa, fb, fe, ka, kb;
        for (size_t i = 0; i < q.size(); i++) q[i] = inc == 0 ? 4e-4 * dir[i] : 2e-4 * dir[i] + 3e-4 * back[i];
        check(a.eval_residual(q, 1.0, fa, fe) && b->eval_residual(q, 1.0, fb, fe), "block of plastic elements: residual failed");
        int n = 0, all = 0;
        for (const GpState &st : b->trial_state()) { n += st.eq_p > 0.0; all++; }
        check(n > all / 10 && n < all, "block of plastic elements: should yield in part, " + std::to_string(n) + " of " + std::to_string(all));
        a.update_tangent(q, 1.0).apply(v, ka);
        b->update_tangent(q, 1.0).apply(v, kb);
        err[inc][0] = rel_diff(fa, fb);
        err[inc][1] = rel_diff(a.fine_diag(), b->fine_diag());
        err[inc][2] = rel_diff(ka, kb);
        a.commit_state();
        b->commit_state();
    }
    std::printf("  [PASS] J2 four at once: points %.2e, block residual %.2e, diagonal %.2e, product %.2e, second increment %.2e %.2e %.2e\n",
                worst, err[0][0], err[0][1], err[0][2], err[1][0], err[1][1], err[1][2]);
    check(err[0][0] < 1e-12 && err[0][1] < 1e-12 && err[0][2] < 1e-6, "block of plastic elements differs from the path with records");
    check(err[1][0] < 1e-6 && err[1][1] < 1e-6 && err[1][2] < 1e-6, "second increment differs from the path with records"); // the history is in single precision
#endif
}

// A rubber element sheared so far that C = F'F has an eigenvalue below its rounding: the Jacobi value of it may come out
// negative. The element must then be refused, never give forces or stresses of sqrt(negative) = NaN.
void test_rubber_principal_not_negative()
{
    Model m = build_deck_model(curved_tet_deck("*HYPERELASTIC, MOONEY-RIVLIN\n80., 20., 0.002\n"));
    check(m.has_law, "rubber: the law is not used");
    NlSolidProblem prob(m);
    prob.begin_step(0);
    int nan_ok = 0, tried = 0, refused = 0;
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    for (int t = 0; t < 40; t++) {
        const double s = std::pow(10.0, 5.0 + 2.0 * (U(rng) + 1.0) / 2.0), a = s * U(rng), b = s * U(rng), c = s * U(rng);
        Vec q((size_t)m.nq(), 0.0);
        for (int p = 0; p < m.nq_nodes; p++) {
            const double *X = &m.X[3 * (size_t)m.keep[p]];
            const double u[3] = {a * X[1] + b * X[2], c * X[2], 0.0}; // three shears, J = 1
            for (int i = 0; i < 3; i++) q[(size_t)(3 * p + i)] = u[i];
        }
        Vec fi, fe;
        tried++;
        const bool ok = prob.eval_residual(q, 1.0, fi, fe);
        refused += !ok;
        if (!ok) continue;
        bool bad = false;
        for (double v : fi) bad |= !std::isfinite(v);
        Vec S;
        prob.compute_nodal_stress(q, S); // the stresses of the results go through the general law (eval)
        for (double v : S) bad |= !std::isfinite(v);
        nan_ok += bad;
    }
    std::printf("  rubber at extreme shear: %d of %d accepted with a non-finite force or stress, %d refused\n", nan_ok, tried, refused);
    check(nan_ok == 0, "rubber: eval accepted a state whose forces are not finite");
}

// The test that ends a Newton run that went to NaN has to look at what it brings down (merit), not only the residual
void test_newton_nonfinite_merit()
{
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    check(!newton_not_finite(1.0, 1.0), "finite residual and merit is not divergence");
    check(newton_not_finite(nan, 1.0) && newton_not_finite(inf, 1.0), "non-finite residual");
    check(newton_not_finite(1.0, nan) && newton_not_finite(1.0, inf), "finite residual with a non-finite merit (pressure mismatch)");
    std::printf("  [PASS] Newton stops on a non-finite residual or merit\n");
}

// A non-finite Jacobian determinant is no better than a negative one: NaN <= 0 is false, so it has to be asked for
void test_nonfinite_jacobian_refused()
{
    double dN4[120], xe[30], ji[36], wd[4];
    fs_tet10_ref_grads4(dN4);
    const double P[10][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.5, 0, 0}, {0.5, 0.5, 0}, {0, 0.5, 0}, {0, 0, 0.5}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    for (int a = 0; a < 10; a++) for (int i = 0; i < 3; i++) xe[3 * a + i] = P[a][i];
    check(fs_tet10_geom_t(dN4, xe, ji, wd) > 0, "a good tet10");
    xe[3 * 9 + 2] = std::numeric_limits<double>::quiet_NaN();
    check(fs_tet10_geom_t(dN4, xe, ji, wd) <= 0, "a tet10 with a NaN node must report a non-positive Jacobian");
    for (int a = 0; a < 10; a++) for (int i = 0; i < 3; i++) xe[3 * a + i] = P[a][i];
    xe[3 * 9 + 2] = std::numeric_limits<double>::infinity();
    check(fs_tet10_geom_t(dN4, xe, ji, wd) <= 0, "a tet10 with an infinite node must report a non-positive Jacobian");
    // Through the model: a straight tet whose determinant overflows to Inf - Inf = NaN, and a curved one with a NaN node
    auto deck = [](const char *n4, const char *n10) {
        std::ostringstream ss;
        ss << "*NODE\n1, 0, 0, 0\n2, 1e200, 0, 0\n3, 0, 1e200, 0\n" << n4 << "\n5, 5e199, 0, 0\n6, 5e199, 5e199, 0\n"
           << "7, 0, 5e199, 0\n8, 0, 0, 5e199\n9, 5e199, 0, 5e199\n" << n10 << "\n"
           << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\n"
           << "*MATERIAL, NAME=MAT1\n*ELASTIC\n1000.0, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1\n"
           << "*BOUNDARY\n1, 1, 3\n*STEP\n*STATIC\n*CLOAD\n4, 3, 10.0\n*END STEP\n";
        return ss.str();
    };
    for (const auto &c : {std::make_pair("4, 1e200, 1e200, 1e200", "10, 5e199, 1e200, 5e199"), std::make_pair("4, 0, 0, 1e200", "10, 0, 5e199, nan")}) {
        std::string msg;
        try { build_deck_model(deck(c.first, c.second)); } catch (const std::exception &e) { msg = e.what(); }
        check(msg.find("non-positive Jacobian") != std::string::npos, std::string("non-finite Jacobian of ") + c.first + " / " + c.second + ": " + (msg.empty() ? "accepted" : msg));
    }
    std::printf("  [PASS] non-finite Jacobians are refused\n");
}

// A shell whose volume at a point overflows is no more usable than one turned inside out
void test_shell_nonfinite_volume()
{
    thin::ShellShape s{};
    const double c[6][2] = {{0, 0}, {1, 0}, {0, 1}, {0.5, 0}, {0.5, 0.5}, {0, 0.5}};
    for (int k = 0; k < 6; k++) { s.m[k][0] = c[k][0]; s.m[k][1] = c[k][1]; s.m[k][2] = 0; s.d[k][2] = 0.05; }
    double dv[9];
    check(thin::shell_volumes(s, dv), "a good shell");
    for (int k = 0; k < 6; k++) for (int i = 0; i < 2; i++) s.m[k][i] *= 1e300;
    for (int k = 0; k < 6; k++) s.d[k][2] = 1e300;
    const bool ok = thin::shell_volumes(s, dv);
    bool finite = true;
    for (double v : dv) finite &= std::isfinite(v);
    check(!ok || finite, "shell_volumes accepts a shell whose point volumes are not finite");
    s = thin::ShellShape{};
    for (int k = 0; k < 6; k++) { s.m[k][0] = c[k][0]; s.m[k][1] = c[k][1]; s.d[k][2] = 0.05; }
    s.m[2][2] = std::numeric_limits<double>::quiet_NaN();
    check(!thin::shell_volumes(s, dv), "shell_volumes accepts a shell with a NaN node");
    std::printf("  [PASS] shells with non-finite volumes are refused\n");
}

// A collapsed shell (all its nodes on a line) gives K and M of finite numbers, not NaN (PHY-10, R2-SOLVER-05)
void test_shell_collapsed_finite()
{
    thin::ShellShape s{};
    const double c[6] = {0, 1, 2, 0.5, 1.5, 1};
    for (int k = 0; k < 6; k++) { s.m[k][0] = c[k]; s.d[k][2] = 0.05; }
    double dv[9];
    check(!thin::shell_volumes(s, dv), "shell_volumes accepts a shell whose nodes lie on a line");
    std::vector<double> K(45 * 45, 0.0), M(45 * 45, 0.0);
    thin::shell_stiffness(s, thin::ShellLaw{200e3, 0.3}, K.data());
    thin::shell_mass(s, 7.8e-9, M.data());
    bool finite = true;
    for (double v : K) finite &= std::isfinite(v);
    for (double v : M) finite &= std::isfinite(v);
    check(finite, "a collapsed shell gives a stiffness or mass that is not a number");
    std::printf("  [PASS] a collapsed shell gives finite K and M\n");
}

} // namespace

int main()
{
    try {
        std::printf("Running fastsolve nonlinear C++ unit tests...\n");
        test_product_from_kept_state();
        test_j2_four_at_once();
        test_rubber_principal_not_negative();
        test_newton_nonfinite_merit();
        test_nonfinite_jacobian_refused();
        test_shell_nonfinite_volume();
        test_shell_collapsed_finite();
        test_fcg_negative_curvature();
        _putenv("FS_NL_F64_STATE=1"); // the tests from here on check the tangent itself, to more digits than single precision has
        test_fd_tangent_svk();
        test_fd_tangent_neohookean();
        test_fd_tangent_laws();
        test_aniso_tangent_small_strain();
        test_fd_tangent_follower_pressure();
        test_fd_tangent_plastic();
        test_tri6_projection_and_tie();
        test_contact_tangent_and_coarse();
        test_contact_far_nodes();
        test_contact_rim_node();
        test_transform_and_coarse();
        test_spring_tangent_and_coarse();
        test_friction_contact_tangent();
        test_perturbation_tangent_and_state();
        test_eigenstrain_hook();
        test_fd_tangent_eig_svk_nlgeom();
        test_fd_tangent_j2_eig_birth();
        test_eig_free_expansion_and_objectivity();
        test_am_compact_eig_nlgeom();
        test_am_iso_eig_exact_tangent();
        test_am_strain_free_history();
        test_am_compact_first_tangent();
        test_am_tangent_reuse_fingerprint();
        test_am_birth_fast_path();
        test_am_amg_layers();
        test_am_eig_compact_v4_parity();
        test_am_onesolve_eligibility();
        test_am_onesolve_small_strain();
        test_am_onesolve_nlgeom();
        test_coarse_tangent_and_amg_refresh();
        test_fgmres_and_minres();
        test_forced_cutback_and_rollback();
        std::printf("ALL NONLINEAR UNIT TESTS PASSED.\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "UNIT TEST ERROR: %s\n", e.what());
        return 1;
    }
}
