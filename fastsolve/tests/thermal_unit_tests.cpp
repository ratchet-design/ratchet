// C++ unit test harness for fastsolve thermal FEA solver:
// 1. Exact analytic vs central finite-difference tangent checks (ISO k(T), ORTHO k(T), cp(T), *FILM, *RADIATE, *TIE, *GAP CONDUCTANCE STS & NTS)
// 2. Exact Galerkin coarse operator checks (P^T A_sym P == A_coarse with partial BCs, transient, film, rad, tie, gap)
// 3. Exact nodal heat flux recovery (HFL) on linear orthotropic temperature field
// 4. Exact analytic Kirchhoff solution for nonlinear steady-state k(T)
#include "fastsolve.hpp"
#include "thermal.hpp"
#include "tet10_text.hpp"
#include "thermal_parts.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace fs;

// Stub for model.cpp's OpenCL skip-pack check (not linked into the thermal-only unit test target)
namespace fs { bool mfop_skip_pack() { return false; } void set_mfop_skip_pack(bool) {} }

static int g_fails = 0;

static void check(bool ok, const std::string &msg)
{
    if (ok) {
        std::printf("[PASS] %s\n", msg.c_str());
    } else {
        std::printf("[FAIL] %s\n", msg.c_str());
        g_fails++;
    }
    std::fflush(stdout);
}

static std::string write_temp_deck(const std::string &name, const std::string &content)
{
    const std::string path = "tmp_th_unit_" + name + ".inp";
    std::ofstream f(path);
    if (!f) fail("cannot write " + path);
    f << content;
    return path;
}

static Model load_deck_str(const std::string &name, const std::string &content)
{
    const std::string p = write_temp_deck(name, content);
    Deck d = read_deck(p);
    std::remove(p.c_str());
    return build_model(d);
}

static void grid_pos(int i, int j, int k, double x[3]) { x[0] = i; x[1] = j; x[2] = k; } // enough for the sign of a volume

// Generate a 1-hex (6 C3D10 tets, 27 nodes) unit cube [x0,x0+1] x [0,1] x [0,1]
static std::string make_cube_mesh(int node_off, int elem_off, double x0,
                                  const std::string &elset, const std::string &nset_x0,
                                  const std::string &nset_x1, const std::string &surf_x0,
                                  const std::string &surf_x1)
{
    std::ostringstream ss;
    auto nid = [&](int i, int j, int k) { return node_off + (i * 3 + j) * 3 + k + 1; };
    ss << "*NODE\n";
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++)
                ss << nid(i, j, k) << ", " << (x0 + 0.5 * i) << ", " << (0.5 * j) << ", " << (0.5 * k) << "\n";

    const int FC[4][3] = {{0,1,2},{0,3,1},{1,3,2},{2,3,0}};
    ss << "*ELEMENT, TYPE=C3D10, ELSET=" << elset << "\n";
    std::vector<std::pair<int, int>> sx0, sx1;
    for (int t = 0; t < 6; t++) {
        int pts[4][3];
        for (int a = 0; a < 4; a++)
            for (int c = 0; c < 3; c++) pts[a][c] = KUHN[t][a][c];
        const int eid = elem_off + t + 1;
        put_tet10(ss, eid, pts, nid, grid_pos);
        for (int fi = 0; fi < 4; fi++) {
            bool on0 = true, on1 = true;
            for (int k = 0; k < 3; k++) {
                if (pts[FC[fi][k]][0] != 0) on0 = false;
                if (pts[FC[fi][k]][0] != 2) on1 = false;
            }
            if (on0) sx0.push_back({eid, fi + 1});
            if (on1) sx1.push_back({eid, fi + 1});
        }
    }
    if (!nset_x0.empty()) {
        ss << "*NSET, NSET=" << nset_x0 << "\n";
        for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) ss << nid(0,j,k) << "\n";
    }
    if (!nset_x1.empty()) {
        ss << "*NSET, NSET=" << nset_x1 << "\n";
        for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) ss << nid(2,j,k) << "\n";
    }
    if (!surf_x0.empty()) {
        ss << "*SURFACE, NAME=" << surf_x0 << ", TYPE=ELEMENT\n";
        for (auto &p : sx0) ss << p.first << ", S" << p.second << "\n";
    }
    if (!surf_x1.empty()) {
        ss << "*SURFACE, NAME=" << surf_x1 << ", TYPE=ELEMENT\n";
        for (auto &p : sx1) ss << p.first << ", S" << p.second << "\n";
    }
    return ss.str();
}

static void check_fd_tangent(const std::string &label, const Model &m, int step_idx,
                             const Vec &T, const Vec &T_prev, double t_step, double dt)
{
    const int N = m.n_nodes;
    Vec v((size_t)N, 0.0);
    for (int i = 0; i < N; i++) {
        if (!m.thermal_steps[(size_t)step_idx].fixed[(size_t)i])
            v[(size_t)i] = 0.7 * std::sin(1.7 * (i + 1)) + 0.3 * std::cos(2.3 * (i + 1));
    }
    Vec r0, Jv, rp, rm;
    double gal_err = 0.0;
    thermal_debug_eval(m, step_idx, T, T_prev, t_step, dt, r0, &v, &Jv, &gal_err);

    const double eps = 1e-6;
    Vec Tp = T, Tm = T;
    for (int i = 0; i < N; i++) { Tp[(size_t)i] += eps * v[(size_t)i]; Tm[(size_t)i] -= eps * v[(size_t)i]; }
    thermal_debug_eval(m, step_idx, Tp, T_prev, t_step, dt, rp);
    thermal_debug_eval(m, step_idx, Tm, T_prev, t_step, dt, rm);

    double err = 0.0, ref = 0.0;
    for (int i = 0; i < N; i++) {
        const double fd = (rp[(size_t)i] - rm[(size_t)i]) / (2.0 * eps);
        err = std::max(err, std::fabs(Jv[(size_t)i] - fd));
        ref = std::max(ref, std::fabs(fd));
    }
    const double rel = err / std::max(ref, 1e-12);
    char buf[256];
    std::snprintf(buf, sizeof buf, "FD tangent %-28s rel_err=%.3e", label.c_str(), rel);
    check(rel < 1e-6, buf);
    std::snprintf(buf, sizeof buf, "Galerkin   %-28s max_err=%.3e", label.c_str(), gal_err);
    check(gal_err < 1e-9 * std::max(ref, 1.0), buf);
}

int main()
{
    // 1. ISO k(T) + partial BC + *FILM + *RADIATE (abs_zero = -273.15)
    {
        std::string deck = make_cube_mesh(0, 0, 0.0, "EALL", "NX0", "NX1", "SX0", "SX1") +
            "*PHYSICAL CONSTANTS, ABSOLUTE ZERO=-273.15, STEFAN BOLTZMANN=5.670374e-8\n"
            "*MATERIAL, NAME=M1\n"
            "*CONDUCTIVITY\n"
            "20.0, 0.0\n"
            "60.0, 200.0\n"
            "*DENSITY\n"
            "2700.0\n"
            "*SPECIFIC HEAT\n"
            "800.0, 0.0\n"
            "1100.0, 200.0\n"
            "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
            "*STEP\n"
            "*HEAT TRANSFER, DIRECT\n"
            "0.25, 1.0\n"
            "*BOUNDARY\n"
            "1, 11, 11, 30.0\n"
            "2, 11, 11, 30.0\n"
            "4, 11, 11, 30.0\n"
            "*DFLUX\n"
            "EALL, BF, 5000.0\n"
            "*FILM\n"
            "SX1, F, 25.0, 15.0\n"
            "*RADIATE\n"
            "SX1, R, 20.0, 0.85\n"
            "*END STEP\n";
        Model m = load_deck_str("iso_nl", deck);
        Vec T((size_t)m.n_nodes), Tprev((size_t)m.n_nodes);
        for (int i = 0; i < m.n_nodes; i++) {
            const double x = m.X[3*(size_t)i], y = m.X[3*(size_t)i+1], z = m.X[3*(size_t)i+2];
            T[(size_t)i] = 40.0 + 70.0 * x + 30.0 * y + 20.0 * z + 15.0 * x * y;
            Tprev[(size_t)i] = 25.0 + 10.0 * x;
        }
        check_fd_tangent("ISO k(T)+cp(T)+FILM+RAD", m, 0, T, Tprev, 0.25, 0.25);
    }

    // 2. ORTHO k(T) + *RADIATE (abs_zero = 0.0)
    {
        std::string deck = make_cube_mesh(0, 0, 0.0, "EALL", "NX0", "NX1", "SX0", "SX1") +
            "*PHYSICAL CONSTANTS, ABSOLUTE ZERO=0.0, STEFAN BOLTZMANN=5.670374e-8\n"
            "*MATERIAL, NAME=MO\n"
            "*CONDUCTIVITY, TYPE=ORTHO\n"
            "10.0, 30.0, 70.0, 200.0\n"
            "40.0, 90.0, 150.0, 600.0\n"
            "*SOLID SECTION, ELSET=EALL, MATERIAL=MO\n"
            "*STEP\n"
            "*HEAT TRANSFER, STEADY STATE\n"
            "*BOUNDARY\n"
            "NX0, 11, 11, 300.0\n"
            "*RADIATE\n"
            "SX1, R, 290.0, 0.9\n"
            "*END STEP\n";
        Model m = load_deck_str("ortho_rad", deck);
        Vec T((size_t)m.n_nodes), Tprev((size_t)m.n_nodes, 300.0);
        for (int i = 0; i < m.n_nodes; i++) {
            const double x = m.X[3*(size_t)i], y = m.X[3*(size_t)i+1], z = m.X[3*(size_t)i+2];
            T[(size_t)i] = 310.0 + 120.0 * x + 45.0 * y + 60.0 * z;
        }
        check_fd_tangent("ORTHO k(T)+RAD(K)", m, 0, T, Tprev, 1.0, 0.0);
    }

    // 3. Two cubes with *TIE
    {
        std::string deck = make_cube_mesh(0, 0, 0.0, "E1", "NX0", "", "", "S1R") +
                           make_cube_mesh(100, 100, 1.0, "E2", "", "NX2", "S2L", "") +
            "*TIE, NAME=T1, POSITION TOLERANCE=0.05\n"
            "S2L, S1R\n"
            "*MATERIAL, NAME=M1\n"
            "*CONDUCTIVITY\n"
            "50.0\n"
            "*SOLID SECTION, ELSET=E1, MATERIAL=M1\n"
            "*SOLID SECTION, ELSET=E2, MATERIAL=M1\n"
            "*STEP\n"
            "*HEAT TRANSFER, STEADY STATE\n"
            "*BOUNDARY\n"
            "NX0, 11, 11, 100.0\n"
            "NX2, 11, 11, 20.0\n"
            "*END STEP\n";
        Model m = load_deck_str("tie2", deck);
        Vec T((size_t)m.n_nodes), Tprev((size_t)m.n_nodes, 0.0);
        for (int i = 0; i < m.n_nodes; i++)
            T[(size_t)i] = 100.0 - 40.0 * m.X[3*(size_t)i] + 5.0 * std::sin((double)i);
        check_fd_tangent("Two-body *TIE", m, 0, T, Tprev, 1.0, 0.0);
    }

    // 4. Two cubes with STS mortar *GAP CONDUCTANCE h(T)
    {
        std::string deck = make_cube_mesh(0, 0, 0.0, "E1", "NX0", "", "", "S1R") +
                           make_cube_mesh(100, 100, 1.0, "E2", "", "NX2", "S2L", "") +
            "*SURFACE INTERACTION, NAME=SI1\n"
            "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n"
            "1e6\n"
            "*GAP CONDUCTANCE\n"
            "20.0, 0.0, 0.0\n"
            "80.0, 0.0, 100.0\n"
            "*CONTACT PAIR, INTERACTION=SI1, TYPE=SURFACE TO SURFACE\n"
            "S2L, S1R\n"
            "*MATERIAL, NAME=M1\n"
            "*CONDUCTIVITY\n"
            "50.0\n"
            "*SOLID SECTION, ELSET=E1, MATERIAL=M1\n"
            "*SOLID SECTION, ELSET=E2, MATERIAL=M1\n"
            "*STEP\n"
            "*HEAT TRANSFER, STEADY STATE\n"
            "*BOUNDARY\n"
            "NX0, 11, 11, 100.0\n"
            "NX2, 11, 11, 10.0\n"
            "*END STEP\n";
        Model m = load_deck_str("gap_sts", deck);
        Vec T((size_t)m.n_nodes), Tprev((size_t)m.n_nodes, 0.0);
        for (int i = 0; i < m.n_nodes; i++)
            T[(size_t)i] = 90.0 - 35.0 * m.X[3*(size_t)i] + 7.0 * std::cos(1.3 * i);
        check_fd_tangent("STS *GAP CONDUCTANCE h(T)", m, 0, T, Tprev, 1.0, 0.0);
    }

    // 5. Two cubes with NTS *GAP CONDUCTANCE (constant h)
    {
        std::string deck = make_cube_mesh(0, 0, 0.0, "E1", "NX0", "", "", "S1R") +
                           make_cube_mesh(100, 100, 1.0, "E2", "", "NX2", "S2L", "") +
            "*SURFACE INTERACTION, NAME=SI1\n"
            "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n"
            "1e6\n"
            "*GAP CONDUCTANCE\n"
            "35.0, 0.0\n"
            "*CONTACT PAIR, INTERACTION=SI1, TYPE=NODE TO SURFACE\n"
            "S2L, S1R\n"
            "*MATERIAL, NAME=M1\n"
            "*CONDUCTIVITY\n"
            "50.0\n"
            "*SOLID SECTION, ELSET=E1, MATERIAL=M1\n"
            "*SOLID SECTION, ELSET=E2, MATERIAL=M1\n"
            "*STEP\n"
            "*HEAT TRANSFER, STEADY STATE\n"
            "*BOUNDARY\n"
            "NX0, 11, 11, 100.0\n"
            "NX2, 11, 11, 10.0\n"
            "*END STEP\n";
        Model m = load_deck_str("gap_nts", deck);
        Vec T((size_t)m.n_nodes), Tprev((size_t)m.n_nodes, 0.0);
        for (int i = 0; i < m.n_nodes; i++)
            T[(size_t)i] = 95.0 - 30.0 * m.X[3*(size_t)i] + 4.0 * std::sin(1.1 * i);
        check_fd_tangent("NTS *GAP CONDUCTANCE", m, 0, T, Tprev, 1.0, 0.0);
    }

    // 6. HFL exactness on linear orthotropic temperature field T = 10 + 3x - 5y + 7z
    {
        std::string deck = make_cube_mesh(0, 0, 0.0, "EALL", "NX0", "NX1", "SX0", "SX1") +
            "*MATERIAL, NAME=MO\n"
            "*CONDUCTIVITY, TYPE=ORTHO\n"
            "20.0, 40.0, 80.0\n"
            "*SOLID SECTION, ELSET=EALL, MATERIAL=MO\n"
            "*STEP\n"
            "*HEAT TRANSFER, STEADY STATE\n"
            "*BOUNDARY\n"
            "NX0, 11, 11, 10.0\n"
            "*END STEP\n";
        Model m = load_deck_str("hfl_exact", deck);
        Vec T((size_t)m.n_nodes), hfl;
        for (int i = 0; i < m.n_nodes; i++)
            T[(size_t)i] = 10.0 + 3.0 * m.X[3*(size_t)i] - 5.0 * m.X[3*(size_t)i+1] + 7.0 * m.X[3*(size_t)i+2];
        thermal_parts::ThermalProblem(m).compute_nodal_hfl_fast(T, hfl);
        double max_err = 0.0;
        for (int i = 0; i < m.n_nodes; i++) {
            max_err = std::max(max_err, std::fabs(hfl[3*(size_t)i + 0] - (-60.0)));
            max_err = std::max(max_err, std::fabs(hfl[3*(size_t)i + 1] - (200.0)));
            max_err = std::max(max_err, std::fabs(hfl[3*(size_t)i + 2] - (-560.0)));
        }
        char buf[128];
        std::snprintf(buf, sizeof buf, "HFL linear ortho recovery  max_err=%.3e", max_err);
        check(max_err < 1e-11, buf);
    }

    // 7. Exact Kirchhoff nonlinear steady-state k(T) = 10 + 0.2*T on [0,1], T(0)=0, T(1)=100
    // Integral_0^T (10 + 0.2 u) du = 10 T + 0.1 T^2 = x * (1000 + 1000) = 2000 x
    // => T(x) = (-10 + sqrt(100 + 800 x)) / 0.2 = 50 * (-1 + sqrt(1 + 8 x))
    {
        auto run_kirchhoff = [&](int nx, int &newt, int &kry, double &rel_res) -> double {
            const int gx = 2 * nx + 1, gy = 3, gz = 3;
            auto nid = [&](int i, int j, int k) { return (i * gy + j) * gz + k + 1; };
            std::ostringstream ss;
            ss << "*NODE\n";
            for (int i = 0; i < gx; i++)
                for (int j = 0; j < gy; j++)
                    for (int k = 0; k < gz; k++)
                        ss << nid(i, j, k) << ", " << (double(i) / (gx - 1))
                           << ", " << (0.125 * j) << ", " << (0.125 * k) << "\n";
            ss << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n";
            int eid = 0;
            for (int ix = 0; ix < nx; ix++) {
                for (int t = 0; t < 6; t++) {
                    int pts[4][3];
                    for (int a = 0; a < 4; a++) {
                        pts[a][0] = 2 * ix + KUHN[t][a][0];
                        pts[a][1] = KUHN[t][a][1];
                        pts[a][2] = KUHN[t][a][2];
                    }
                    put_tet10(ss, ++eid, pts, nid, grid_pos);
                }
            }
            ss << "*NSET, NSET=NX0\n";
            for (int j = 0; j < gy; j++) for (int k = 0; k < gz; k++) ss << nid(0, j, k) << "\n";
            ss << "*NSET, NSET=NX1\n";
            for (int j = 0; j < gy; j++) for (int k = 0; k < gz; k++) ss << nid(gx - 1, j, k) << "\n";
            std::string deck = ss.str() +
                "*MATERIAL, NAME=MK\n"
                "*CONDUCTIVITY\n"
                "10.0, 0.0\n"
                "30.0, 100.0\n"
                "*SOLID SECTION, ELSET=EALL, MATERIAL=MK\n"
                "*STEP\n"
                "*HEAT TRANSFER, STEADY STATE\n"
                "*BOUNDARY\n"
                "NX0, 11, 11, 0.0\n"
                "NX1, 11, 11, 100.0\n"
                "*END STEP\n";
            Model m = load_deck_str("kirchhoff_" + std::to_string(nx), deck);
            ThermalSolveOpts opt;
            opt.tol = 1e-10;
            opt.tol_T = 1e-10;
            opt.verbose = false;
            ThermalSolveOut out = solve_thermal(m, opt);
            newt = out.total_newton;
            kry = out.total_krylov;
            rel_res = out.rel_res[0];
            double max_err = 0.0;
            for (int i = 0; i < m.n_nodes; i++) {
                const double x = m.X[3*(size_t)i];
                const double tex = 50.0 * (-1.0 + std::sqrt(1.0 + 8.0 * x));
                max_err = std::max(max_err, std::fabs(out.T[0][(size_t)i] - tex));
            }
            return max_err;
        };
        try {
            int n8 = 0, k8 = 0, n16 = 0, k16 = 0;
            double r8 = 0.0, r16 = 0.0;
            double e8 = run_kirchhoff(8, n8, k8, r8);
            double e16 = run_kirchhoff(16, n16, k16, r16);
            char buf[160];
            std::snprintf(buf, sizeof buf,
                          "Kirchhoff nonlinear k(T)   e8=%.3e e16=%.3e ratio=%.2f (newt=%d/%d, iters=%d/%d)",
                          e8, e16, e8 / std::max(e16, 1e-30), n8, n16, k8, k16);
            check(e16 < 0.03 && e8 / std::max(e16, 1e-30) > 3.8 && r8 < 1e-9 && r16 < 1e-9, buf);
        } catch (const std::exception &ex) {
            check(false, std::string("Kirchhoff nonlinear k(T) threw: ") + ex.what());
        }
    }

    std::printf("\nSummary: %d failure(s)\n", g_fails);
    return g_fails ? 1 : 0;
}
