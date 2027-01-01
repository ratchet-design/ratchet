// C++ unit tests for fastsolve matrix-free Linear Buckling (*BUCKLE) infrastructure:
// 1. Pulled-back K_G (fs_tet10_kg_apply & AVX2 fs_tet10_kg_scalar_b4) vs explicit 30x30 fs_tet10_kge on affine & curved C3D10
// 2. Exact tet4 coarse Galerkin identity P^T K_G P == Mbar (element-level affine & curved + mesh-level Coarse::prolong/restrict)
// 3. KgOp symmetry & apply_block vs apply equivalence (direct path and general rigid-body path)
// 4. Sylvester compression/tension principal-stress checks & pure-tension fast exit + negative buckling modes
// 5. Linearized TL perturbation 2nd PK stress fs_tet10_gp_stress_tl vs central finite-difference of SVK 2nd PK stress
// 6. Cantilever Euler column analytical convergence, K-orthonormality, eigen-residual & load-scale invariance
// 7. FS_OCL_TEST (fastsolve_ocl_buckle_tests): K_G of the GPU against KgOp, PressureTerm and the tet4 mesh
// 8. Follower pressure on an end face: what its stiffness adds at the rim
#include "fastsolve.hpp"
#include "buckle.hpp"
#include "buckle_kernel.h"
#ifdef FS_OCL_TEST
#include "ocl_buckle.hpp"
#endif
#include "tet10_text.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fs;

namespace {

void check(bool cond, const std::string &msg)
{
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

double next_rand(uint64_t &seed)
{
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return (double)(seed >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}

Model build_deck_model(const std::string &text)
{
    static int counter = 0;
    const std::string path = "tmp_buckle_unit_deck_" + std::to_string(++counter) + ".inp";
    {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + path);
        f << text;
    }
    Deck d = read_deck(path);
    std::remove(path.c_str());
    return build_model(d);
}

// Build a structured rectangular C3D10 column (5 tets per hex, positive Jacobians).
// Clamped at z = 0, total axial load Pz applied at z = Lz (Pz < 0 = compression).
std::string make_column_deck(int nx, int ny, int nz, double Lx, double Ly, double Lz,
                             double E, double nu, double Pz, int nev = 4,
                             bool with_rigid_top = false, bool curve_mids = false)
{
    const int gx = 2 * nx + 1, gy = 2 * ny + 1, gz = 2 * nz + 1;
    auto nid = [&](int i, int j, int k) { return (i * gy + j) * gz + k + 1; };
    auto coord = [&](int i, int j, int k, double out[3]) {
        double x = Lx * i / (gx - 1);
        double y = Ly * j / (gy - 1);
        double z = Lz * k / (gz - 1);
        if (curve_mids && ((i & 1) || (j & 1) || (k & 1)) && k > 0 && k < gz - 1) {
            x += 0.015 * (Lx / nx) * std::sin(3.141592653589793 * z / Lz);
            y -= 0.012 * (Ly / ny) * std::cos(3.141592653589793 * x / Lx);
        }
        out[0] = x; out[1] = y; out[2] = z;
    };

    std::ostringstream ss;
    ss << std::setprecision(14);
    ss << "*NODE\n";
    std::vector<int> bot_nodes, top_nodes;
    for (int i = 0; i < gx; i++) {
        for (int j = 0; j < gy; j++) {
            for (int k = 0; k < gz; k++) {
                double p[3];
                coord(i, j, k, p);
                const int id = nid(i, j, k);
                ss << id << ", " << p[0] << ", " << p[1] << ", " << p[2] << "\n";
                if (k == 0) bot_nodes.push_back(id);
                if (k == gz - 1) top_nodes.push_back(id);
            }
        }
    }
    const int ref_id = gx * gy * gz + 1;
    const int rot_id = gx * gy * gz + 2;
    if (with_rigid_top) {
        ss << ref_id << ", " << 0.5 * Lx << ", " << 0.5 * Ly << ", " << Lz << "\n";
        ss << rot_id << ", " << 0.5 * Lx << ", " << 0.5 * Ly << ", " << Lz << "\n";
    }

    ss << "*ELEMENT, TYPE=C3D10, ELSET=EALL\n";
    put_block5(ss, nx, ny, nz, nid, coord);

    ss << "*NSET, NSET=BOT\n";
    for (int id : bot_nodes) ss << id << "\n";
    ss << "*NSET, NSET=TOP\n";
    for (int id : top_nodes) ss << id << "\n";
    if (with_rigid_top) {
        ss << "*RIGID BODY, NSET=TOP, REF NODE=" << ref_id << ", ROT NODE=" << rot_id << "\n";
    }
    ss << "*MATERIAL, NAME=MAT1\n*ELASTIC\n" << E << ", " << nu << "\n";
    ss << "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1\n";
    ss << "*BOUNDARY\nBOT, 1, 3\n";
    ss << "*STEP\n*BUCKLE\n" << nev << "\n*CLOAD\n";
    if (with_rigid_top) {
        ss << ref_id << ", 3, " << Pz << "\n";
    } else {
        const double fnode = Pz / (double)top_nodes.size();
        for (int id : top_nodes) ss << id << ", 3, " << fnode << "\n";
    }
    ss << "*END STEP\n";
    return ss.str();
}

// Reference 30-DOF affine and curved C3D10 element coordinates
void make_tet10_coords(bool curved, double xe[30])
{
    const double c[4][3] = {
        {0.0,  0.0,  0.0},
        {1.15, 0.12, -0.05},
        {0.08, 1.05, 0.09},
        {-0.06, 0.11, 1.18}
    };
    const int e0[6] = {0, 1, 2, 0, 1, 2};
    const int e1[6] = {1, 2, 0, 3, 3, 3};
    const double bow[6][3] = {
        {0.025, 0.030, -0.015},
        {0.018, -0.022, 0.020},
        {-0.020, 0.015, 0.018},
        {0.014, 0.021, -0.017},
        {-0.016, 0.019, 0.024},
        {0.022, -0.018, -0.012}
    };
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) xe[3 * a + i] = c[a][i];
    for (int m = 0; m < 6; m++)
        for (int i = 0; i < 3; i++)
            xe[3 * (4 + m) + i] = 0.5 * (c[e0[m]][i] + c[e1[m]][i]) + (curved ? bow[m][i] : 0.0);
}

double geom(const double *xe, double *jinv, double *wdet)
{
    double dN4[120];
    fs_tet10_ref_grads4(dN4);
    return fs_tet10_geom_t(dN4, xe, jinv, wdet);
}

// ---------------------------------------------------------------- Test 1: Pulled-back K_G vs explicit 30x30 fs_tet10_kge
void test_pulled_back_kg()
{
    uint64_t seed = 0x123456789ABCDEF0ULL;
    for (int curved = 0; curved < 2; curved++) {
        double xe[30], jinv[36], wdet[4], gp[24], M24[24], kge[900], ue[30], f_pull[30], f_ref[30];
        make_tet10_coords(curved != 0, xe);
        double mindet = geom(xe, jinv, wdet);
        check(mindet > 0.0, "positive Jacobian");
        // Arbitrary non-uniform symmetric 3x3 stress tensors at each GP
        for (int g = 0; g < 4; g++) {
            for (int k = 0; k < 6; k++) gp[6 * g + k] = 100.0 * next_rand(seed);
            fs_buckle_pullback_gp(jinv + 9 * g, wdet[g], gp + 6 * g, M24 + 6 * g);
        }
        fs_tet10_kge(jinv, wdet, gp, kge);

        // Verify symmetry of kge
        double sym_err = 0.0, k_norm = 0.0;
        for (int i = 0; i < 30; i++)
            for (int j = 0; j < 30; j++) {
                sym_err = std::max(sym_err, std::fabs(kge[30 * i + j] - kge[30 * j + i]));
                k_norm = std::max(k_norm, std::fabs(kge[30 * i + j]));
            }
        check(sym_err <= 1e-13 * k_norm, "fs_tet10_kge symmetry");

        // Compare fs_tet10_kg_apply against kge * ue
        for (int i = 0; i < 30; i++) ue[i] = next_rand(seed);
        fs_tet10_kg_apply(M24, ue, f_pull);
        for (int i = 0; i < 30; i++) {
            double s = 0.0;
            for (int j = 0; j < 30; j++) s += kge[30 * i + j] * ue[j];
            f_ref[i] = s;
        }
        double err = 0.0, ref_nrm = 0.0;
        for (int i = 0; i < 30; i++) {
            err = std::max(err, std::fabs(f_pull[i] - f_ref[i]));
            ref_nrm = std::max(ref_nrm, std::fabs(f_ref[i]));
        }
        std::printf("[PASS] pulled-back K_G vs explicit 30x30 (%s): rel_err=%.3e\n",
                    curved ? "curved" : "affine", err / ref_nrm);
        check(err <= 1e-13 * ref_nrm, "pulled-back K_G mismatch vs explicit 30x30");

#ifdef FS_HAVE_BATCH4
        // Also test 4-wide AVX2 fs_tet10_kg_scalar_b4 with 4 distinct curved/affine elements in 4 lanes
        fs_v4 M_b4[24], u_b4[10], f_b4[10];
        double f_lane_ref[4][10];
        for (int l = 0; l < 4; l++) {
            double xel[30], jil[36], wdl[4], gpl[24], M24l[24], ul[10];
            make_tet10_coords((l & 1) != 0, xel);
            for (int i = 0; i < 30; i++) xel[i] += 0.01 * l * next_rand(seed);
            geom(xel, jil, wdl);
            for (int g = 0; g < 4; g++) {
                for (int k = 0; k < 6; k++) gpl[6 * g + k] = 100.0 * next_rand(seed);
                fs_buckle_pullback_gp(jil + 9 * g, wdl[g], gpl + 6 * g, M24l + 6 * g);
            }
            for (int k = 0; k < 24; k++) M_b4[k][l] = M24l[k];
            for (int a = 0; a < 10; a++) { ul[a] = next_rand(seed); u_b4[a][l] = ul[a]; }
            fs_tet10_kg_scalar_ref(M24l, ul, f_lane_ref[l]);
        }
        fs_tet10_kg_scalar_b4(M_b4, u_b4, f_b4);
        double b4_err = 0.0, b4_nrm = 0.0;
        for (int l = 0; l < 4; l++)
            for (int a = 0; a < 10; a++) {
                b4_err = std::max(b4_err, std::fabs(f_b4[a][l] - f_lane_ref[l][a]));
                b4_nrm = std::max(b4_nrm, std::fabs(f_lane_ref[l][a]));
            }
        check(b4_err <= 1e-13 * b4_nrm, "fs_tet10_kg_scalar_b4 mismatch");
        if (curved == 1) std::printf("[PASS] AVX2 4-wide fs_tet10_kg_scalar_b4: rel_err=%.3e\n", b4_err / b4_nrm);
#endif
    }
}

// ---------------------------------------------------------------- Test 2: Exact tet4 coarse identity P^T K_G P == Mbar
void test_exact_tet4_mbar()
{
    uint64_t seed = 0xCAFEBABE12345678ULL;
    const int e0[6] = {0, 1, 2, 0, 1, 2};
    const int e1[6] = {1, 2, 0, 3, 3, 3};

    // Element-level exactness on both affine and curved C3D10
    for (int curved = 0; curved < 2; curved++) {
        double xe[30], jinv[36], wdet[4], gp[24], M24[24], Mbar[6] = {0};
        make_tet10_coords(curved != 0, xe);
        geom(xe, jinv, wdet);
        for (int g = 0; g < 4; g++) {
            for (int k = 0; k < 6; k++) gp[6 * g + k] = 50.0 * next_rand(seed);
            fs_buckle_pullback_gp(jinv + 9 * g, wdet[g], gp + 6 * g, M24 + 6 * g);
            for (int k = 0; k < 6; k++) Mbar[k] += M24[6 * g + k];
        }
        double uc[4], uf[10], ff[10], fc_proj[4], fc_mbar[4];
        for (int a = 0; a < 4; a++) uc[a] = next_rand(seed);
        // Prolong linear tet4 -> tet10: mid-side node is mean of its two corners
        for (int a = 0; a < 4; a++) uf[a] = uc[a];
        for (int m = 0; m < 6; m++) uf[4 + m] = 0.5 * (uc[e0[m]] + uc[e1[m]]);
        fs_tet10_kg_scalar_ref(M24, uf, ff);
        // Restrict P^T ff
        for (int a = 0; a < 4; a++) fc_proj[a] = ff[a];
        for (int m = 0; m < 6; m++) {
            fc_proj[e0[m]] += 0.5 * ff[4 + m];
            fc_proj[e1[m]] += 0.5 * ff[4 + m];
        }
        fs_tet4_kg_scalar(Mbar, uc, fc_mbar);
        double err = 0.0, nrm = 0.0;
        for (int a = 0; a < 4; a++) {
            err = std::max(err, std::fabs(fc_proj[a] - fc_mbar[a]));
            nrm = std::max(nrm, std::fabs(fc_proj[a]));
        }
        std::printf("[PASS] exact tet4 P^T K_G P == Mbar (%s elem): rel_err=%.3e\n",
                    curved ? "curved" : "affine", err / nrm);
        check(err <= 1e-13 * nrm, "element P^T K_G P != Mbar");
    }

    // Mesh-level exactness via Coarse::prolong / restrict_to and KgOp::Mbar on a curved multi-element mesh
    Model m = build_deck_model(make_column_deck(2, 2, 3, 1.0, 1.2, 3.0, 210000.0, 0.3, -100.0, 2, false, true));
    Coarse co = build_coarse(m);
    Vec u_pre(3 * (size_t)m.n_nodes);
    for (double &v : u_pre) v = 1e-3 * next_rand(seed);
    KgOp kg(m, u_pre, m.fixed, nullptr, /*negate=*/false);

    const int nc = co.mc.nq();
    Vec vc((size_t)nc, 0.0);
    for (int i = 0; i < nc; i++) vc[i] = co.mc.fixed[i] ? 0.0 : next_rand(seed);
    Vec vf, kg_vf, pt_kg_p_vc;
    co.prolong(vc, vf);
    for (int i = 0; i < m.nq(); i++) if (m.fixed[i]) vf[i] = 0.0;
    kg.apply(vf, kg_vf);
    co.restrict_to(kg_vf, pt_kg_p_vc);
    for (int i = 0; i < nc; i++) if (co.mc.fixed[i]) pt_kg_p_vc[i] = 0.0;

    // Direct tet4 assembly from kg.Mbar
    Vec uc_full, fc_full(3 * (size_t)co.mc.n_nodes, 0.0), fc_mbar;
    co.mc.expand(vc, uc_full);
    for (int e = 0; e < co.mc.n_elems; e++) {
        const int *c = &co.mc.tets[4 * (size_t)e];
        const double *m6 = &kg.Mbar[6 * (size_t)e];
        for (int comp = 0; comp < 3; comp++) {
            double ul[4], fl[4];
            for (int a = 0; a < 4; a++) ul[a] = uc_full[3 * (size_t)c[a] + comp];
            fs_tet4_kg_scalar(m6, ul, fl);
            for (int a = 0; a < 4; a++) fc_full[3 * (size_t)c[a] + comp] += fl[a];
        }
    }
    co.mc.restrict(fc_full, fc_mbar);
    for (int i = 0; i < nc; i++) if (co.mc.fixed[i]) fc_mbar[i] = 0.0;

    double merr = 0.0, mnrm = 0.0;
    for (int i = 0; i < nc; i++) {
        merr = std::max(merr, std::fabs(pt_kg_p_vc[i] - fc_mbar[i]));
        mnrm = std::max(mnrm, std::fabs(pt_kg_p_vc[i]));
    }
    std::printf("[PASS] exact tet4 P^T K_G P == Mbar (curved mesh, %d elems): rel_err=%.3e\n", m.n_elems, merr / mnrm);
    check(merr <= 1e-12 * mnrm, "mesh-level P^T K_G P != Mbar");
}

// ---------------------------------------------------------------- Test 3: KgOp symmetry & apply_block equivalence
void test_kgop_symmetry_and_block()
{
    uint64_t seed = 0xDEADBEEF87654321ULL;
    for (int rb = 0; rb < 2; rb++) {
        Model m = build_deck_model(make_column_deck(2, 2, 3, 1.0, 1.2, 3.0, 210000.0, 0.3, -100.0, 2, rb != 0, true));
        MfOp mf(m);
        Vec u_pre(3 * (size_t)m.n_nodes);
        for (double &v : u_pre) v = 1e-3 * next_rand(seed);
        KgOp kg(m, u_pre, m.fixed, &mf, /*negate=*/true);

        const int n = m.nq();
        const int nv = 5;
        std::vector<Vec> X((size_t)nv, Vec((size_t)n, 0.0)), Y_blk((size_t)nv), Y_seq((size_t)nv);
        for (int v = 0; v < nv; v++) {
            for (int i = 0; i < n; i++) X[v][i] = m.fixed[i] ? 0.0 : next_rand(seed);
            // Also inject non-zero fixed values on last vector of rb==1 to exercise masked general path
            if (rb == 1 && v == nv - 1)
                for (int i = 0; i < n; i++) if (m.fixed[i]) X[v][i] = 1.23;
        }
        kg.apply_block(nv, X.data(), Y_blk.data());
        for (int v = 0; v < nv; v++) kg.apply(X[v], Y_seq[v]);

        double berr = 0.0, bnrm = 0.0;
        for (int v = 0; v < nv; v++) {
            for (int i = 0; i < n; i++) {
                berr = std::max(berr, std::fabs(Y_blk[v][i] - Y_seq[v][i]));
                bnrm = std::max(bnrm, std::fabs(Y_seq[v][i]));
                if (m.fixed[i]) check(Y_blk[v][i] == 0.0, "KgOp output must be zero on fixed DOFs");
            }
        }
        check(berr <= 1e-13 * bnrm, "KgOp::apply_block != KgOp::apply");

        // Symmetry check: X[0]^T (K_G X[1]) == X[1]^T (K_G X[0])
        double d01 = blas::dot(X[0], Y_blk[1]);
        double d10 = blas::dot(X[1], Y_blk[0]);
        double sym = std::fabs(d01 - d10) / std::max(std::fabs(d01), 1e-30);
        std::printf("[PASS] KgOp symmetry & apply_block (%s): blk_err=%.3e sym_rel=%.3e\n",
                    rb ? "rigid-body" : "direct", berr / bnrm, sym);
        check(sym <= 1e-13, "KgOp is not symmetric");
    }
}

// ---------------------------------------------------------------- Test 4: Pure-tension Sylvester check & negative buckling
void test_sylvester_and_pure_tension()
{
    // Pure tension (all positive eigenvalues)
    const double s_tens[6] = {10.0, 5.0, 2.0, 0.5, -0.3, 0.2};
    check(fs_stress_has_compression(s_tens, 1e-12) == 0, "SPD stress flagged as compression");
    check(fs_stress_has_tension(s_tens, 1e-12) == 1, "SPD stress missing tension");

    // Pure compression (all negative eigenvalues)
    const double s_comp[6] = {-10.0, -5.0, -2.0, 0.5, -0.3, 0.2};
    check(fs_stress_has_compression(s_comp, 1e-12) == 1, "NSD stress missing compression");
    check(fs_stress_has_tension(s_comp, 1e-12) == 0, "NSD stress flagged as tension");

    // Pure shear (indefinite: eigenvalues +tau, -tau, 0)
    const double s_shear[6] = {0.0, 0.0, 0.0, 7.5, 0.0, 0.0};
    check(fs_stress_has_compression(s_shear, 1e-12) == 1, "pure shear missing compression");
    check(fs_stress_has_tension(s_shear, 1e-12) == 1, "pure shear missing tension");

    // Uniaxial tension with tiny negative numerical noise (< tol_rel)
    const double s_uni[6] = {100.0, -1e-14, 0.0, 0.0, 0.0, 0.0};
    check(fs_stress_has_compression(s_uni, 1e-12) == 0, "uniaxial tension with 1e-14 noise flagged as compression");
    check(fs_stress_has_tension(s_uni, 1e-12) == 1, "uniaxial tension missing tension");

    // Positive diagonal but negative minor (indefinite: [[1, 2, 0], [2, 1, 0], [0, 0, 5]] has eig -1)
    const double s_indef[6] = {1.0, 1.0, 5.0, 2.0, 0.0, 0.0};
    check(fs_stress_has_compression(s_indef, 1e-12) == 1, "indefinite positive-diag stress missing compression");
    check(fs_stress_has_tension(s_indef, 1e-12) == 1, "indefinite positive-diag stress missing tension");

    // End-to-end pure-tension column (nu = 0, rigid top plate -> exact uniform uniaxial tensile sigma_zz > 0 everywhere)
    Model mt = build_deck_model(make_column_deck(1, 1, 4, 1.0, 1.2, 6.0, 200000.0, 0.0, +100.0, 3, /*with_rigid_top=*/true));
    SolveOpts so;
    BuckleOpts bo;
    bo.eig_tol = 1e-6;
    BuckleOut ot = solve_buckle(mt, so, bo);
    check(ot.pure_tension && ot.factors.empty(), "pure-tension column should fast-exit with pure_tension=true");

    // Same column with include_negative=true must find negative factors matching -1 * compression factors
    bo.include_negative = true;
    BuckleOut otn = solve_buckle(mt, so, bo);
    check(!otn.pure_tension && otn.factors.size() == 3, "include_negative on tension column should find 3 negative modes");

    Model mc = build_deck_model(make_column_deck(1, 1, 4, 1.0, 1.2, 6.0, 200000.0, 0.0, -100.0, 3, /*with_rigid_top=*/true));
    bo.include_negative = false;
    BuckleOut oc = solve_buckle(mc, so, bo);
    check(oc.factors.size() == 3, "compression column should find 3 positive modes");
    double max_rel = 0.0;
    for (size_t i = 0; i < 3; i++) {
        check(otn.factors[i] < 0.0 && oc.factors[i] > 0.0, "sign mismatch");
        max_rel = std::max(max_rel, std::fabs(otn.factors[i] + oc.factors[i]) / oc.factors[i]);
    }
    std::printf("[PASS] Sylvester check & pure-tension/negative symmetry: max_rel=%.3e\n", max_rel);
    check(max_rel < 1e-6, "negative buckling factors on tension != -positive factors on compression");
}

// ---------------------------------------------------------------- Test 5: TL perturbation stress vs central FD
void test_tl_perturbation_stress_fd()
{
    uint64_t seed = 0x0FEDCBA987654321ULL;
    double xe[30], jinv[36], wdet[4];
    make_tet10_coords(/*curved=*/true, xe);
    geom(xe, jinv, wdet);

    // Large finite deformation + rotation for u_base, arbitrary perturbation for u_pert
    const double ang = 0.72, ca = std::cos(ang), sa = std::sin(ang);
    double u_base[30], u_pert[30];
    for (int a = 0; a < 10; a++) {
        const double X = xe[3 * a], Y = xe[3 * a + 1], Z = xe[3 * a + 2];
        double x1 = 1.18 * X + 0.14 * Y - 0.07 * Z;
        double y1 = 0.08 * X + 0.92 * Y + 0.11 * Z;
        double z1 = -0.05 * X + 0.09 * Y + 1.15 * Z;
        u_base[3 * a + 0] = (ca * x1 - sa * y1) - X;
        u_base[3 * a + 1] = (sa * x1 + ca * y1) - Y;
        u_base[3 * a + 2] = z1 - Z;
        for (int i = 0; i < 3; i++) u_pert[3 * a + i] = next_rand(seed);
    }

    const double E = 210000.0, nu = 0.3;
    const double mu = E / (2.0 * (1.0 + nu));
    const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));

    double dS_an[24];
    fs_tet10_gp_stress_tl(jinv, lam, mu, u_base, u_pert, dS_an);

    // Evaluate nonlinear SVK 2nd PK stress S(u) at all 4 GPs
    auto eval_svk_S = [&](const double *u, double S_out[24]) {
        double G[30];
        for (int g = 0; g < 4; g++) {
            double F[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            fs_tet10_phys_grads(g, jinv + 9 * g, G);
            for (int a = 0; a < 10; a++)
                for (int i = 0; i < 3; i++)
                    for (int J = 0; J < 3; J++) F[3 * i + J] += u[3 * a + i] * G[3 * a + J];
            // E_GL = 0.5 * (F^T F - I)
            double C[6]; // 00, 11, 22, 01, 12, 02
            auto ftf = [&](int J, int K) { return F[J] * F[K] + F[3 + J] * F[3 + K] + F[6 + J] * F[6 + K]; };
            C[0] = 0.5 * (ftf(0, 0) - 1.0);
            C[1] = 0.5 * (ftf(1, 1) - 1.0);
            C[2] = 0.5 * (ftf(2, 2) - 1.0);
            C[3] = 0.5 * ftf(0, 1);
            C[4] = 0.5 * ftf(1, 2);
            C[5] = 0.5 * ftf(0, 2);
            double ltr = lam * (C[0] + C[1] + C[2]);
            S_out[6 * g + 0] = ltr + 2.0 * mu * C[0];
            S_out[6 * g + 1] = ltr + 2.0 * mu * C[1];
            S_out[6 * g + 2] = ltr + 2.0 * mu * C[2];
            S_out[6 * g + 3] = 2.0 * mu * C[3];
            S_out[6 * g + 4] = 2.0 * mu * C[4];
            S_out[6 * g + 5] = 2.0 * mu * C[5];
        }
    };

    // SVK 2nd PK stress is quadratic in u, so central FD has zero truncation error; eps=1e-5 minimizes roundoff
    const double eps = 1e-5;
    double up[30], um[30], Sp[24], Sm[24];
    for (int i = 0; i < 30; i++) {
        up[i] = u_base[i] + eps * u_pert[i];
        um[i] = u_base[i] - eps * u_pert[i];
    }
    eval_svk_S(up, Sp);
    eval_svk_S(um, Sm);

    double err = 0.0, nrm = 0.0;
    for (int i = 0; i < 24; i++) {
        const double fd = (Sp[i] - Sm[i]) / (2.0 * eps);
        err = std::max(err, std::fabs(dS_an[i] - fd));
        nrm = std::max(nrm, std::fabs(fd));
    }
    std::printf("[PASS] fs_tet10_gp_stress_tl vs central FD (curved + large rot): rel_err=%.3e\n", err / nrm);
    check(err <= 1e-9 * nrm, "TL perturbation stress mismatch vs central FD");
}

// ---------------------------------------------------------------- Test 6: Euler column convergence & eigen properties
void test_euler_column_convergence()
{
    // Slender fixed-free rectangular column: b = 1.0, h = 1.4, L = 20.0, E = 2e5, nu = 0.0, P = -1.0
    // Weak-axis bending about y (flexural rigidity E * I_y = E * h * b^3 / 12)
    // Strong-axis bending about x (flexural rigidity E * I_x = E * b * h^3 / 12)
    // Analytical Euler critical loads: P_cr,k = ((2k-1) pi / (2 L))^2 * E * I
    const double b = 1.0, h = 1.4, L = 20.0, E = 2.0e5, nu = 0.0, P = -1.0;
    const double pi = 3.14159265358979323846;
    const double Iy = h * b * b * b / 12.0;
    const double Ix = b * h * h * h / 12.0;
    const double Pcr1 = (pi * pi * E * Iy) / (4.0 * L * L);
    const double Pcr2 = (pi * pi * E * Ix) / (4.0 * L * L);

    SolveOpts so;
    BuckleOpts bo;
    bo.eig_tol = 1e-7;

    // Coarse (1x1x6) vs refined (2x2x12)
    Model m1 = build_deck_model(make_column_deck(1, 1, 6, b, h, L, E, nu, P, 3));
    Model m2 = build_deck_model(make_column_deck(2, 2, 12, b, h, L, E, nu, P, 3));
    BuckleOut o1 = solve_buckle(m1, so, bo);
    BuckleOut o2 = solve_buckle(m2, so, bo);
    check(o1.factors.size() == 3 && o2.factors.size() == 3, "Euler column must return 3 modes");

    const double err1_coarse = std::fabs(o1.factors[0] - Pcr1) / Pcr1;
    const double err1_fine   = std::fabs(o2.factors[0] - Pcr1) / Pcr1;
    const double err2_fine   = std::fabs(o2.factors[1] - Pcr2) / Pcr2;
    std::printf("[PASS] Euler column: Pcr1_an=%.6f coarse=%.6f (err=%.3e) fine=%.6f (err=%.3e) mode2_err=%.3e\n",
                Pcr1, o1.factors[0], err1_coarse, o2.factors[0], err1_fine, err2_fine);
    // Mesh refinement must improve accuracy toward Euler (and stay within ~1.5% for L/b=20 Timoshenko/3D beam)
    check(err1_fine < err1_coarse && err1_fine < 0.015, "Euler mode 1 convergence failed");
    check(err2_fine < 0.025, "Euler mode 2 accuracy failed");

    // Verify K-orthonormality phi_i^T K phi_j == delta_ij and eigen equation (-K_G) phi_i == (1/lambda_i) K phi_i
    MfOp mf2(m2);
    KgOp neg_kg2(m2, o2.u_preload, m2.fixed, &mf2, /*negate=*/true);
    double max_ortho_err = 0.0, max_eig_rel = 0.0;
    for (size_t i = 0; i < 3; i++) {
        Vec Kphi, Gphi;
        mf2.apply(o2.modes_q[i], Kphi);
        neg_kg2.apply(o2.modes_q[i], Gphi);
        for (size_t j = 0; j < 3; j++) {
            double ip = blas::dot(o2.modes_q[j], Kphi);
            max_ortho_err = std::max(max_ortho_err, std::fabs(ip - (i == j ? 1.0 : 0.0)));
        }
        double th = 1.0 / o2.factors[i];
        double r2 = 0.0, g2 = 0.0;
        for (size_t k = 0; k < Kphi.size(); k++) {
            if (m2.fixed[k]) continue;
            double d = Gphi[k] - th * Kphi[k];
            r2 += d * d;
            g2 += Gphi[k] * Gphi[k];
        }
        max_eig_rel = std::max(max_eig_rel, std::sqrt(r2 / g2));
    }

    // Scale invariance: 7.3x load -> factors scale by 1/7.3
    const double alpha = 7.3;
    Model m2s = build_deck_model(make_column_deck(2, 2, 12, b, h, L, E, nu, alpha * P, 3));
    BuckleOut o2s = solve_buckle(m2s, so, bo);
    double max_scale_err = 0.0;
    for (size_t i = 0; i < 3; i++)
        max_scale_err = std::max(max_scale_err, std::fabs(o2s.factors[i] * alpha - o2.factors[i]) / o2.factors[i]);

    std::printf("[PASS] K-orthonormality=%.3e eig_rel=%.3e scale_invariance=%.3e\n",
                max_ortho_err, max_eig_rel, max_scale_err);
    check(max_ortho_err < 1e-11, "modes are not K-orthonormal");
    check(max_eig_rel < 1e-4, "eigen equation residual too large");
    check(max_scale_err < 1e-6, "load scale invariance failed");
}

// Pressure on the end of a block that is flat, domed, hollow or bulged by the preload, its rim plane and free. The half-sum of the
// follower stiffness with what is added at the rim: no work for any shift, no force for a shift across the rim's normal, and
// for a turn by one radian about the middle of the rim p (theta^2 x.n - theta.x theta.n) over the end, which is what the stress in the
// part takes back (it is 2 p V, V the volume between end and rim; 0 for a flat end that keeps the direction of its load).
void test_pressure_at_a_rim()
{
    std::printf("test_pressure_at_a_rim...\n");
    const Model flat = build_deck_model(make_column_deck(4, 4, 2, 1.0, 1.2, 1.0, 1000.0, 0.3, -1.0, 1));
    const int N = flat.n_nodes;
    // Loaded faces: those with every node where on() holds
    auto faces = [&](const Model &m, double p, auto &&on) {
        std::vector<Model::FaceLoad> l;
        for (int e = 0; e < m.n_elems; e++)
            for (int f = 0; f < 4; f++) {
                bool all = true;
                for (int a = 0; a < 6; a++) all = all && on(&flat.X[3 * (size_t)m.tets[10 * (size_t)e + (size_t)FS_TET10_FACE[f][a]]]);
                if (all) { Model::FaceLoad one{}; one.elem = e; one.face = f; one.p = p; one.amp = -1; l.push_back(one); }
            }
        return l;
    };
    auto same = [](double a, double b) { return std::fabs(a - b) < 1e-9; };
    auto term = [](const Model &m, const std::vector<Model::FaceLoad> &l, const Vec *base = nullptr) {
        Model::StepData sd;
        sd.face_loads = l;
        return PressureTerm(m, sd, base);
    };
    auto dot = [](const Vec &a, const Vec &b) { double s = 0; for (size_t i = 0; i < a.size(); i++) s += a[i] * b[i]; return s; };
    auto field = [&](const Model &m, auto &&f) { Vec u(3 * (size_t)N); for (int i = 0; i < N; i++) f(&m.X[3 * (size_t)i], &u[3 * (size_t)i]); return u; };
    auto on_top = [&](const double *x) { return same(x[2], 1.0); };
    const double p = 0.7;
    struct Case { const char *name; double h; bool base; };
    for (const Case &c : {Case{"flat", 0.0, false}, Case{"domed", 0.3, false}, Case{"hollow", -0.3, false}, Case{"bulged", 0.1, true}}) {
        Model m = flat;
        for (int i = 0; i < N; i++) {
            const double *x = &flat.X[3 * (size_t)i];
            m.X[3 * (size_t)i + 2] += c.h * x[2] * 4 * x[0] * (1 - x[0]) * 4 * x[1] / 1.2 * (1 - x[1] / 1.2);
        }
        Vec bulge(3 * (size_t)N);
        for (size_t i = 0; i < bulge.size(); i++) bulge[i] = m.X[i] - flat.X[i];
        const auto l = faces(flat, p, on_top);
        check(l.size() == 32, "faces of the end");
        const PressureTerm T = c.base ? term(flat, l, &bulge) : term(m, l);
        double work = 0, force = 0, turn = 0, size = 0;
        for (const auto &e : T.edges.edge) for (const auto &g : e.s) for (float v : g) size += std::fabs(v);
        for (int d = 0; d < 3; d++) {
            const Vec u = field(m, [&](const double *, double *v) { v[0] = v[1] = v[2] = 0; v[d] = 1; });
            Vec y(u.size(), 0.0), z(u.size(), 0.0);
            T.add(u.data(), y.data());
            T.edges.add(u.data(), z.data(), 1.0);
            work = std::max({work, std::fabs(dot(u, y)), std::fabs(dot(u, z))});
            if (d < 2) for (double v : y) force = std::max(force, std::fabs(v));
            const Vec r = field(m, [&](const double *x, double *v) {
                const double q[3] = {x[0] - 0.5, x[1] - 0.6, x[2] - 1.0};
                v[d] = 0; v[(d + 1) % 3] = -q[(d + 2) % 3]; v[(d + 2) % 3] = q[(d + 1) % 3];
            });
            std::fill(y.begin(), y.end(), 0.0);
            T.add(r.data(), y.data());
            double want = 0; // 3 x 3 Gauss points on each face, folded to the triangle
            for (const auto &one : l)
                for (int g = 0; g < 9; g++) {
                    static const double P[3] = {0.5 - 0.387298334620742, 0.5, 0.5 + 0.387298334620742}, W[3] = {5.0 / 18, 8.0 / 18, 5.0 / 18};
                    const double s = P[g / 3], t = P[g % 3] * (1 - s), w = W[g / 3] * W[g % 3] * (1 - s);
                    double S[6], a[6], b[6], x[3] = {-0.5, -0.6, -1.0}, gx[3] = {}, ge[3] = {};
                    tri6_shape(s, t, S, a, b);
                    for (int k = 0; k < 6; k++)
                        for (int i = 0; i < 3; i++) {
                            const double X = m.X[3 * (size_t)m.tets[10 * (size_t)one.elem + (size_t)FS_TET10_FACE[one.face][k]] + (size_t)i];
                            x[i] += S[k] * X; gx[i] += a[k] * X; ge[i] += b[k] * X;
                        }
                    const int i = (d + 1) % 3, j = (d + 2) % 3;
                    const double ni = gx[j] * ge[d] - gx[d] * ge[j], nj = gx[d] * ge[i] - gx[i] * ge[d];
                    want += w * p * (x[i] * ni + x[j] * nj);
                }
            turn = std::max(turn, std::fabs(std::fabs(dot(r, y)) - std::fabs(want)));
        }
        std::printf("  %-6s work of a shift %.1e, force of a shift across %.1e, turn against 2 p V %.1e (all of the rim %.1e)\n", c.name, work, force, turn, size);
        check(work < 1e-6 && force < 1e-6 && turn < 1e-3 * p, std::string("rim of a ") + c.name + " end");
    }

    auto diff = [&](const PressureTerm &a, std::vector<PressureTerm> parts) { // a u - sum of the parts u, u random
        uint64_t seed = 7;
        Vec u(3 * (size_t)N), y(u.size(), 0.0);
        for (double &v : u) v = next_rand(seed);
        a.add(u.data(), y.data());
        for (const auto &b : parts) b.add(u.data(), y.data(), -1.0);
        double s = 0;
        for (double v : y) s = std::max(s, std::fabs(v));
        return s;
    };
    auto join = [](std::vector<Model::FaceLoad> a, const std::vector<Model::FaceLoad> &b) { a.insert(a.end(), b.begin(), b.end()); return a; };
    // Two rims: a flat end without its middle, and the middle pulled the other way
    const auto middle = [&](const double *x) { return on_top(x) && x[0] > 0.24 && x[0] < 0.76 && x[1] > 0.29 && x[1] < 0.91; };
    auto ring = faces(flat, p, on_top);
    const auto hole = faces(flat, -p, middle);
    const PressureTerm annulus = term(flat, join(ring, hole));
    check(annulus.edges.edge.size() == 16 + 8, "an annular face has two rims");
    const double e1 = diff(annulus, {term(flat, ring), term(flat, hole)});
    // Two areas in different planes that touch in one node keep a rim each
    const auto a1 = faces(flat, p, [&](const double *x) { return on_top(x) && x[0] < 0.51; });
    const auto a2 = faces(flat, p, [&](const double *x) { return same(x[1], 0.0) && x[0] > 0.49 && x[2] > 0.49; });
    const double e2 = diff(term(flat, join(a1, a2)), {term(flat, a1), term(flat, a2)});
    // p beside -p on a flat end: no resultant, but still a normal
    const auto b2 = faces(flat, -p, [&](const double *x) { return on_top(x) && x[0] > 0.49; });
    const double e3 = diff(term(flat, join(a1, b2)), {term(flat, a1), term(flat, b2)});
    // Two walls pressed, two pulled, no resultant and no plane: said, and nothing turns
    auto walls = faces(flat, p, [&](const double *x) { return same(x[0], 0.0); });
    walls = join(walls, faces(flat, p, [&](const double *x) { return same(x[0], 1.0); }));
    walls = join(walls, faces(flat, -p, [&](const double *x) { return same(x[1], 0.0); }));
    walls = join(walls, faces(flat, -p, [&](const double *x) { return same(x[1], 1.2); }));
    const PressureTerm none = term(flat, walls);
    std::printf("  two rims %.1e, touching in a node %.1e, p beside -p %.1e, no direction: %s\n", e1, e2, e3, none.edges.unclear ? "left out" : "NOT SEEN");
    check(e1 < 1e-6 && e2 < 1e-6 && e3 < 1e-6, "rims that belong to different areas");
    // Planes of symmetry. Half of a domed end has at its rim what the whole one has there; a strip between two planes, sloped and
    // bent, has two straight edges that stand still only together
    Model bent = flat;
    for (int i = 0; i < N; i++) {
        const double *x = &flat.X[3 * (size_t)i];
        bent.X[3 * (size_t)i + 2] += 0.3 * x[2] * 4 * x[0] * (1 - x[0]) * 4 * x[1] / 1.2 * (1 - x[1] / 1.2);
    }
    const PressureTerm whole = term(bent, faces(flat, p, on_top));
    const auto hold = [&](Model &m, double at) { for (int i = 0; i < N; i++) if (same(flat.X[3 * (size_t)i], at)) m.fixed[3 * (size_t)m.qn[(size_t)i]] = 1; };
    hold(bent, 0.5);
    const PressureTerm half = term(bent, a1);
    double e4 = 0;
    int found = 0;
    for (const auto &e : half.edges.edge)
        for (const auto &w : whole.edges.edge)
            if (std::equal(e.nd, e.nd + 3, w.nd)) {
                found++;
                for (int g = 0; g < 3; g++) for (int c = 0; c < 6; c++) e4 = std::max(e4, (double)std::fabs(e.s[g][c] - w.s[g][c]));
            }
    Model strip = flat;
    for (int i = 0; i < N; i++) { const double y = flat.X[3 * (size_t)i + 1]; strip.X[3 * (size_t)i + 2] += flat.X[3 * (size_t)i + 2] * (0.2 * y + 0.3 * y * y); }
    hold(strip, 0.0);
    hold(strip, 1.0);
    const PressureTerm S = term(strip, faces(flat, p, on_top));
    double e5 = 0;
    for (int d = 0; d < 3; d++) {
        const Vec u = field(strip, [&](const double *, double *v) { v[0] = 0; v[1] = d != 0; v[2] = d != 1; }); // y and z, z, y
        Vec y(u.size(), 0.0);
        S.edges.add(u.data(), y.data(), 1.0);
        e5 = std::max(e5, std::fabs(dot(u, y)));
    }
    std::printf("  half of a domed end %.1e (%d edges), strip between two planes %.1e (%d edges)\n", e4, found, e5, (int)S.edges.edge.size());
    check(found == 8 && half.edges.edge.size() == 8 && e4 < 1e-6, "half of a rim");
    check(S.edges.edge.size() == 8 && e5 < 1e-6, "a rim between two planes of symmetry");
    check(none.edges.unclear && none.node.empty() && none.edges.edge.empty(), "a rim without a direction");
}

#ifdef FS_OCL_TEST
// The largest difference of two blocks over the largest value of the first
double block_diff(const std::vector<Vec> &a, const std::vector<Vec> &b)
{
    double e = 0.0, s = 0.0;
    for (size_t v = 0; v < a.size(); v++)
        for (size_t i = 0; i < a[v].size(); i++) { e = std::max(e, std::fabs(a[v][i] - b[v][i])); s = std::max(s, std::fabs(a[v][i])); }
    return e / s;
}

void test_device_kg()
{
    uint64_t seed = 0x1234567890ABCDEFULL;
    // 900 elements: 15 clusters, the last one not full
    const Model m = build_deck_model(make_column_deck(5, 4, 9, 1.0, 1.2, 3.0, 210000.0, 0.3, -100.0, 2, false, true));
    const int n = m.nq(), nv = 11; // more than one pass of 8
    Vec u_pre((size_t)n);
    for (double &v : u_pre) v = 1e-3 * next_rand(seed);
    KgOp kg(m, u_pre, m.fixed, nullptr, true, nullptr, nullptr, false, /*keep_elem=*/true);
    std::vector<Vec> X((size_t)nv, Vec((size_t)n + 1, 0.0)), Y((size_t)nv), Z((size_t)nv);
    for (Vec &x : X) { x.resize((size_t)n); for (int i = 0; i < n; i++) x[(size_t)i] = m.fixed[(size_t)i] ? 0.0 : next_rand(seed); }
    Model::StepData end; // pressure on the free end: its rim is a free edge
    for (int e = 0; e < m.n_elems; e++)
        for (int f = 0; f < 4; f++) {
            bool all = true;
            for (int a = 0; a < 6; a++) all = all && std::fabs(m.X[3 * (size_t)m.tets[10 * (size_t)e + (size_t)FS_TET10_FACE[f][a]] + 2] - 3.0) < 1e-9;
            if (all) { Model::FaceLoad one{}; one.elem = e; one.face = f; one.p = 3.0; one.amp = -1; end.face_loads.push_back(one); }
        }
    const PressureTerm press(m, end, nullptr, &m.fixed);
    check(!press.node.empty() && !press.edges.edge.empty(), "the test has no pressure with free edges");
    for (const bool with : {false, true})
        for (const bool fast : {false, true}) {
            OclKg::Mesh ms;
            ms.n_nodes = m.n_nodes; ms.n_elems = m.n_elems; ms.tets = m.tets.data(); ms.X = m.X.data();
            ms.M = kg.M_elem.data(); ms.fixed = m.fixed.data(); ms.pressure = with ? &press : nullptr;
            kg.apply_block(nv, X.data(), Y.data());
            if (with) for (int v = 0; v < nv; v++) {
                press.add(X[(size_t)v].data(), Y[(size_t)v].data());
                for (int i = 0; i < n; i++) if (m.fixed[(size_t)i]) Y[(size_t)v][(size_t)i] = 0.0;
            }
            for (Vec &y : Y) for (double &v : y) v *= -2.0;
            const OclKg dev(ms, fast);
            dev.apply_host(nv, X.data(), Z.data(), -2.0);
            const double e = block_diff(Y, Z);
            std::vector<Vec> one(1);
            dev.apply_host(1, &X[3], one.data(), -2.0); // a single vector: the frequencies of a loaded part
            const double e1 = block_diff({Y[3]}, one);
            std::printf("  K_G on the GPU, %s%s: %.1e, one vector %.1e\n", fast ? "float32" : "float64", with ? " with pressure" : "", e, e1);
            check(std::max(e, e1) < (fast ? 2e-6 : 1e-12), "K_G on the GPU");
        }
    // The tet4 mesh
    const Coarse co = build_coarse(m);
    const int nc = 3 * co.mc.n_nodes;
    std::vector<Vec> xc(3, Vec((size_t)nc)), yc(3, Vec((size_t)nc, 0.0)), zc(3);
    for (Vec &x : xc) for (double &v : x) v = next_rand(seed);
    for (size_t v = 0; v < 3; v++)
        for (int e = 0; e < co.mc.n_elems; e++) {
            const int *c = &co.mc.tets[4 * (size_t)e];
            for (int d = 0; d < 3; d++) {
                double ul[4], fl[4];
                for (int a = 0; a < 4; a++) ul[a] = xc[v][3 * (size_t)c[a] + (size_t)d];
                fs_tet4_kg_scalar(&kg.Mbar[6 * (size_t)e], ul, fl);
                for (int a = 0; a < 4; a++) yc[v][3 * (size_t)c[a] + (size_t)d] += fl[a];
            }
        }
    OclKg::Mesh ms;
    ms.n_nodes = co.mc.n_nodes; ms.n_elems = co.mc.n_elems; ms.corners = 4;
    ms.tets = co.mc.tets.data(); ms.X = co.mc.X.data(); ms.M = kg.Mbar.data();
    OclKg(ms, false).apply_host(3, xc.data(), zc.data());
    const double ec = block_diff(yc, zc);
    std::printf("  K_G of the tet4 mesh on the GPU: %.1e\n", ec);
    check(ec < 1e-12, "K_G of the tet4 mesh on the GPU");
}
#endif

} // namespace

int main()
{
    try {
#ifdef FS_OCL_TEST
        test_device_kg(); // the other tests are those of fastsolve_buckle_tests
        return 0;
#endif
        test_pulled_back_kg();
        test_exact_tet4_mbar();
        test_kgop_symmetry_and_block();
        test_sylvester_and_pure_tension();
        test_tl_perturbation_stress_fd();
        test_euler_column_convergence();
        test_pressure_at_a_rim();
        std::printf("ALL BUCKLE UNIT TESTS PASSED.\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
