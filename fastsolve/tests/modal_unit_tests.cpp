// C++ unit tests for native matrix-free Modal (*FREQUENCY) solver kernels and operators.
#include "fastsolve.hpp"
#include "modal.hpp"
#include "modal_dev.hpp"
#include "modal_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace fs;

static int g_pass = 0, g_fail = 0;

static void check(bool cond, const char *name, const std::string &detail = "")
{
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        std::fprintf(stderr, "FAIL: %s %s\n", name, detail.c_str());
    }
}

static void test_mass_kernels()
{
    // Curved C3D10 element (shifted midsides) to verify affine vs general exactness
    double xe[30] = {
        0.0, 0.0, 0.0,
        1.2, 0.1, 0.0,
        0.1, 1.3, 0.2,
        0.2, 0.1, 1.4,
        0.62, 0.06, -0.02, // 4: (0,1)
        0.66, 0.72, 0.11,  // 5: (1,2)
        0.04, 0.66, 0.12,  // 6: (2,0)
        0.11, 0.04, 0.72,  // 7: (0,3)
        0.71, 0.12, 0.68,  // 8: (1,3)
        0.16, 0.71, 0.79   // 9: (2,3)
    };
    double dN4[120], jinv[36], wdet[4];
    fs_tet10_ref_grads4(dN4);
    const double mindet = fs_tet10_geom_t(dN4, xe, jinv, wdet);
    check(mindet > 0.0, "curved_tet_mindet");

    const double rho = 7.85e-9;
    double me[900], de10[10], ue[30], fe[30], fe_ref[30];
    fs_tet10_me(wdet, rho, me);
    fs_tet10_mass_diag10(wdet, rho, de10);

    // 1. Diagonal exactness
    double max_derr = 0.0;
    for (int a = 0; a < 10; a++)
        for (int i = 0; i < 3; i++)
            max_derr = std::max(max_derr, std::fabs(de10[a] - me[30 * (3 * a + i) + 3 * a + i]));
    check(max_derr <= 1e-15 * rho, "mass_diag_exact");

    // 2. Scalar mass apply vs 30x30 dense M_e
    for (int i = 0; i < 30; i++) ue[i] = std::sin(1.3 * (i + 1)) + 0.5 * std::cos(0.7 * i);
    fs_tet10_mass_apply(wdet, rho, ue, fe);
    double max_aerr = 0.0, nrm = 0.0;
    for (int i = 0; i < 30; i++) {
        double s = 0.0;
        for (int j = 0; j < 30; j++) s += me[30 * i + j] * ue[j];
        fe_ref[i] = s;
        max_aerr = std::max(max_aerr, std::fabs(fe[i] - fe_ref[i]));
        nrm = std::max(nrm, std::fabs(fe_ref[i]));
    }
    check(max_aerr <= 1e-14 * nrm, "mass_apply_vs_dense");

    // 3. Partition of unity & exact volume: 1^T M_e 1 = rho * sum(wdet) per component
    const double vol = wdet[0] + wdet[1] + wdet[2] + wdet[3];
    double ones[30] = {0};
    for (int a = 0; a < 10; a++) ones[3 * a] = 1.0;
    fs_tet10_mass_apply(wdet, rho, ones, fe);
    double m_sum = 0.0;
    for (int a = 0; a < 10; a++) m_sum += fe[3 * a];
    check(std::fabs(m_sum - rho * vol) <= 1e-14 * rho * vol, "mass_total_volume");

    // 4. Exact Galerkin coarse mass P_e^T M_e P_e == fs_tet4_me4
    const int ei[6] = {0, 1, 2, 0, 1, 2}, ej[6] = {1, 2, 0, 3, 3, 3};
    double P[10][4] = {{0}};
    for (int c = 0; c < 4; c++) P[c][c] = 1.0;
    for (int m = 0; m < 6; m++) { P[4 + m][ei[m]] = 0.5; P[4 + m][ej[m]] = 0.5; }
    double m10[100], m4[16];
    fs_tet10_me10(wdet, rho, m10);
    fs_tet4_me4(wdet, rho, m4);
    double max_cerr = 0.0;
    for (int a = 0; a < 4; a++) {
        for (int b = 0; b < 4; b++) {
            double s = 0.0;
            for (int p = 0; p < 10; p++)
                for (int q = 0; q < 10; q++) s += P[p][a] * m10[10 * p + q] * P[q][b];
            max_cerr = std::max(max_cerr, std::fabs(s - m4[4 * a + b]));
        }
    }
    check(max_cerr <= 1e-14 * rho * vol, "coarse_galerkin_mass_exact");

#ifdef FS_HAVE_BATCH4
    // 5. 4-wide AVX2 FP64 mass & stiffness kernel parity vs scalar
    fs_v4 jv[36], lwv[4], mwv[4], rwv[4], uev[30], fev[30], fekv[30];
    const double lam = 1.2e5, mu = 8.0e4;
    for (int k = 0; k < 36; k++)
        for (int l = 0; l < 4; l++) jv[k][l] = jinv[k];
    for (int g = 0; g < 4; g++)
        for (int l = 0; l < 4; l++) {
            lwv[g][l] = lam * wdet[g];
            mwv[g][l] = mu * wdet[g];
            rwv[g][l] = rho * wdet[g];
        }
    for (int i = 0; i < 30; i++)
        for (int l = 0; l < 4; l++) uev[i][l] = ue[i] * (1.0 + 0.1 * l);
    fs_tet10_mass_apply_b4_curv(rwv, uev, fev);
    fs_tet10_k_b4_pre_curv(jv, lwv, mwv, uev, fekv);
    double fek_ref[30];
    fs_tet10_apply_t(dN4, jinv, wdet, lam, mu, ue, fek_ref);
    double m_b4_err = 0.0, k_b4_err = 0.0, k_nrm = 0.0;
    for (int i = 0; i < 30; i++) {
        k_nrm = std::max(k_nrm, std::fabs(fek_ref[i]));
        for (int l = 0; l < 4; l++) {
            const double sc = 1.0 + 0.1 * l;
            m_b4_err = std::max(m_b4_err, std::fabs(fev[i][l] - sc * fe_ref[i]));
            k_b4_err = std::max(k_b4_err, std::fabs(fekv[i][l] - sc * fek_ref[i]));
        }
    }
    check(m_b4_err <= 1e-13 * nrm, "mass_b4_vs_scalar");
    check(k_b4_err <= 1e-12 * k_nrm, "stiff_b4_pre_vs_scalar");
#endif
}

static void test_single_tet_ccx_parity()
{
    // Exact same 1-tet problem checked against ccx.exe:
    // CCX Mode 1..6 eigenvalues: 1050.146, 1050.146, 1811.965, 9984.831, 9984.831, 20138.72
    // CCX total effective mass: 0.24 (X,Y,Z), 0.03381966 (RX,RY,RZ)
    const char *path = "_fs_modal_unit_1tet.inp";
    {
        std::ofstream f(path);
        f << "*NODE\n"
          << "1, 0, 0, 0\n2, 1, 0, 0\n3, 0, 1, 0\n4, 0, 0, 1\n"
          << "5, 0.5, 0, 0\n6, 0.5, 0.5, 0\n7, 0, 0.5, 0\n"
          << "8, 0, 0, 0.5\n9, 0.5, 0, 0.5\n10, 0, 0.5, 0.5\n"
          << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n"
          << "1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\n"
          << "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n*DENSITY\n1.0\n"
          << "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
          << "*BOUNDARY\n1, 1, 3\n2, 1, 3\n3, 1, 3\n4, 1, 3\n"
          << "*STEP\n*FREQUENCY\n6\n*END STEP\n";
    }
    Deck d = read_deck(path);
    std::remove(path);
    Model m = build_model(d);
    ModalOpts mo;
    mo.tol = 1e-8;
    ModalOut out = solve_modal(m, mo);
    check(out.n_converged == 6 && out.eigenvalues.size() == 6, "1tet_nconv");
    const double ref_eig[6] = {1050.146, 1050.146, 1811.965, 9984.831, 9984.831, 20138.72};
    for (int k = 0; k < 6; k++) {
        const double rel = std::fabs(out.eigenvalues[k] - ref_eig[k]) / ref_eig[k];
        check(rel < 1e-5, "1tet_eig_parity", "mode=" + std::to_string(k + 1) + " rel=" + std::to_string(rel));
    }
    for (int j = 0; j < 3; j++) {
        check(std::fabs(out.total_effective_mass[j] - 0.24) < 1e-12, "1tet_tot_mass_trans");
        check(std::fabs(out.total_effective_mass[3 + j] - 0.03381966011250105) < 1e-12, "1tet_tot_mass_rot");
    }
}

static void set_env(const char *name, const char *value)
{
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// A block of 4 x 3 x 2 cubes of six tet10 each, straight or bent. Large enough for the iteration, small enough for the dense solution
static Model block(bool held, bool bent, int nev)
{
    const int c[3] = {4, 3, 2};
    const int n[3] = {2 * c[0] + 1, 2 * c[1] + 1, 2 * c[2] + 1};
    auto id = [&](const int *g) { return 1 + g[0] + n[0] * (g[1] + n[1] * g[2]); };
    const char *path = "_fs_modal_unit_block.inp";
    {
        std::ofstream f(path);
        f.precision(17);
        f << "*NODE\n";
        int g[3];
        for (g[2] = 0; g[2] < n[2]; g[2]++)
            for (g[1] = 0; g[1] < n[1]; g[1]++)
                for (g[0] = 0; g[0] < n[0]; g[0]++) {
                    const double x = 5.0 * g[0], y = 4.0 * g[1], z = 3.0 * g[2];
                    f << id(g) << ", " << x << ", " << y << ", " << z + (bent ? 0.004 * x * x : 0.0) << "\n";
                }
        f << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n";
        const int perm[6][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {1, 0, 2}, {2, 1, 0}};
        int e = 0;
        for (int k = 0; k < c[0] * c[1] * c[2]; k++)
            for (int t = 0; t < 6; t++) {
                int v[4][3] = {{2 * (k % c[0]), 2 * (k / c[0] % c[1]), 2 * (k / c[0] / c[1])}};
                for (int j = 0; j < 3; j++) {
                    for (int d = 0; d < 3; d++) v[j + 1][d] = v[j][d];
                    v[j + 1][perm[t][j]] += 2;
                }
                if (t >= 3) std::swap(v[1], v[2]); // keeps the volume positive
                const int ed[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};
                f << ++e;
                for (auto &q : v) f << ", " << id(q);
                for (auto &q : ed) {
                    int mid[3];
                    for (int d = 0; d < 3; d++) mid[d] = (v[q[0]][d] + v[q[1]][d]) / 2;
                    f << ", " << id(mid);
                }
                f << "\n";
            }
        f << "*MATERIAL, NAME=M1\n*ELASTIC\n70000.0, 0.33\n*DENSITY\n2.7E-9\n*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n";
        if (held) {
            f << "*BOUNDARY\n";
            for (g[2] = 0; g[2] < n[2]; g[2]++)
                for (g[0] = g[1] = 0; g[1] < n[1]; g[1]++) f << id(g) << ", 1, 3\n";
        }
        f << "*STEP\n*FREQUENCY\n" << nev << "\n*END STEP\n";
    }
    Deck d = read_deck(path);
    std::remove(path);
    return build_model(d);
}

// The iteration against the exact dense solution. With FS_MODAL_OCL=1 in a program with the GPU part, the steps must have run there
static void test_iteration_vs_dense()
{
    const char *ocl = std::getenv("FS_MODAL_OCL");
    const bool gpu = modal_parts::modal_dev_maker && ocl && std::string(ocl) == "1";
    for (int kind = 0; kind < 8; kind++) {
        const bool held = kind & 1, bent = kind & 2, rough = kind & 4; // rough: the default, float32 on a GPU
        const std::string what = std::string(held ? "held" : "free") + (bent ? " bent" : " straight") + (rough ? " 1e-6" : " 1e-8");
        Model m = block(held, bent, 14);
        ModalOpts mo;
        mo.tol = rough ? 1e-6 : 1e-8;
        set_env("FS_MODAL_DENSE_MAX", "100000");
        const ModalOut ref = solve_modal(m, mo);
        set_env("FS_MODAL_DENSE_MAX", "");
        const ModalOut out = solve_modal(m, mo);
        check(ref.way == "dense" && out.way != "dense", "block_way", what + ": " + ref.way + ", " + out.way);
        check((out.info.find("steps on") != std::string::npos) == gpu, "block_device", what + ": " + out.info);
        check(out.eigenvalues.size() == 14 && ref.eigenvalues.size() == 14, "block_nconv", what);
        double worst = 0.0;
        for (size_t k = 0; k < std::min(out.eigenvalues.size(), ref.eigenvalues.size()); k++)
            worst = std::max(worst, std::fabs(out.eigenvalues[k] - ref.eigenvalues[k]) / std::max(std::fabs(ref.eigenvalues[k]), ref.eigenvalues.back() * 1e-3));
        check(worst < (rough ? 1e-6 : 1e-8), "block_eigenvalues", what + " worst=" + std::to_string(worst * 1e9) + "e-9");
    }
}

int main()
{
    test_mass_kernels();
    test_single_tet_ccx_parity();
    test_iteration_vs_dense();
    std::printf("fastsolve_modal_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
