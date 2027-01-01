"""Linear Buckling (*BUCKLE) C++ unit test + CalculiX (ccx.exe) parity test suite.

Run:
    python -m pytest -q fastsolve/tests/test_buckle.py

On the GPU: FASTSOLVE_EXE=<fastsolve_ocl> FASTSOLVE_ARGS="--backend ocl" FS_BUCKLE_OCL=1 (whatever the size of the part).
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import test_modal
from app_decks import APP
from test_app_decks import read_res
from test_modal import BUILD, EXE

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT_EXE = os.path.join(BUILD, "fastsolve_buckle_tests.exe" if os.name == "nt" else "fastsolve_buckle_tests")


def _load_viz():
    if APP not in sys.path:
        sys.path.insert(0, APP)
    viz_path = os.path.join(APP, "viz.py")
    spec = importlib.util.spec_from_file_location("app_viz", viz_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VIZ = _load_viz()


def run_fastsolve(deck_text, *args):
    r, d = test_modal.run_fastsolve(deck_text, *args)
    data = None
    if r.returncode == 0 and r.stdout.strip().startswith("{"):
        data = json.loads(r.stdout)
    return r, d, data


def run_ccx(deck_text):
    dat, frd, d = test_modal.run_ccx_modal(deck_text, threads="1")
    assert os.path.exists(frd), f"ccx wrote no {frd}"
    return frd, dat, d


def parse_dat_factors(dat_path):
    """Parse CalculiX / fastsolve .dat B U C K L I N G table (same rule as app/engine.py::dat_table)."""
    out, on = [], False
    with open(dat_path, encoding="utf-8") as f:
        for line in f:
            if "B U C K L I N G" in line:
                on = True
                continue
            toks = line.split()
            if on and toks and toks[0].isdigit():
                out.append(float(toks[1]))
            elif on and out and toks:
                break
    return out


def make_c3d10_column(nx, ny, nz, Lx=1.0, Ly=1.2, Lz=10.0, curve_fn=None):
    """Structured C3D10 rectangular column (5 tets per hex, positive Jacobians).

    Default cross-section 1.0 x 1.2 avoids square-section mode degeneracy in CCX.
    """
    m = test_modal.make_c3d10_block(nx, ny, nz, Lx, Ly, Lz, curve_fn=curve_fn and (lambda i, j, k, gx, gy, gz, x, y, z: curve_fn(x, y, z)))
    nid, gx, gy, gz, coords = (m[k] for k in ("nid", "gx", "gy", "gz", "coords"))
    used_set = {int(n) for line in m["elems_str"].splitlines() for n in line.split(",")[1:]}
    elem_meta = [{"eid": e, "ix": q // (ny * nz), "iy": q // nz % ny, "iz": q % nz, "z_top_faces": []}
                 for e in m["elem_ids"] for q in [(e - 1) // 5]]
    for e, f in m["faces"]["zmax"]:
        elem_meta[e - 1]["z_top_faces"].append(f)

    used_nodes = sorted(used_set)
    nodes_used = [f"{n_id}, {coords[n_id][0]:.12g}, {coords[n_id][1]:.12g}, {coords[n_id][2]:.12g}\n" for n_id in used_nodes]
    zmin_nodes = [nid(i, j, 0) for i in range(gx) for j in range(gy) if nid(i, j, 0) in used_set]
    zmax_nodes = [nid(i, j, gz - 1) for i in range(gx) for j in range(gy) if nid(i, j, gz - 1) in used_set]
    return {
        "nodes_str": "".join(nodes_used),
        "elems_str": m["elems_str"],
        "nid": nid,
        "gx": gx, "gy": gy, "gz": gz,
        "n_nodes": len(used_nodes),
        "max_nid": gx * gy * gz,
        "used_nodes": used_nodes,
        "n_elems": m["n_elems"],
        "zmin_nodes": zmin_nodes,
        "zmax_nodes": zmax_nodes,
        "elem_meta": elem_meta,
        "coords": {n_id: coords[n_id] for n_id in used_nodes},
    }


def fmt_set(ids):
    return "".join(", ".join(map(str, ids[i:i + 12])) + "\n" for i in range(0, len(ids), 12))


def align_block(blk, node_ids, ncol):
    """Extract the (len(node_ids), ncol) values aligned to node_ids from a VIZ.read_frd block."""
    idx_map = {int(round(row[0])): k for k, row in enumerate(blk)}
    return np.array([blk[idx_map[nid], 1:1 + ncol] for nid in node_ids], dtype=np.float64)


def compare_mode_shapes(fs_modes, ccx_modes, fs_factors, ccx_factors, tol=1e-5, deg_tol=1e-3):
    """Compare normalized mode shapes up to sign (or subspace for nearly-degenerate eigenvalues)."""
    n_modes = len(ccx_factors)
    assert len(fs_modes) >= n_modes and len(ccx_modes) >= n_modes
    i = 0
    max_err = 0.0
    while i < n_modes:
        j = i + 1
        while j < n_modes and abs(ccx_factors[j] - ccx_factors[i]) / max(abs(ccx_factors[i]), 1e-30) < deg_tol:
            j += 1
        if j == i + 1:
            u_f = fs_modes[i].ravel()
            u_c = ccx_modes[i].ravel()
            u_f = u_f / max(np.max(np.abs(u_f)), 1e-30)
            u_c = u_c / max(np.max(np.abs(u_c)), 1e-30)
            # Optimal scalar s matching sign/amplitude on L2, then measure max_abs
            s = float(np.dot(u_f, u_c) / max(np.dot(u_f, u_f), 1e-30))
            err = float(np.max(np.abs(s * u_f - u_c)) / max(np.max(np.abs(u_c)), 1e-30))
            max_err = max(max_err, err)
            assert err <= tol, f"mode {i + 1} shape max_rel={err:.3e} > {tol} (fs={fs_factors[i]}, ccx={ccx_factors[i]})"
        else:
            # Degenerate cluster [i..j): check subspace projection residual
            Q_f, _ = np.linalg.qr(np.column_stack([fs_modes[k].ravel() for k in range(i, j)]))
            for k in range(i, j):
                v = ccx_modes[k].ravel()
                v = v / max(np.max(np.abs(v)), 1e-30)
                proj = Q_f @ (Q_f.T @ v)
                err = float(np.max(np.abs(v - proj)))
                max_err = max(max_err, err)
                assert err <= tol, f"degenerate cluster [{i + 1}..{j}] mode {k + 1} subspace max_rel={err:.3e} > {tol}"
        i = j
    return max_err


def assert_buckle_parity(deck_text, mesh_node_ids, nev, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5,
                         check_preload_stress=False):
    """Run both fastsolve and pixi ccx on deck_text and verify full eigenvalue/preload/mode parity."""
    frd_ccx, dat_ccx, _ = run_ccx(deck_text)
    ccx_factors = parse_dat_factors(dat_ccx)
    assert len(ccx_factors) >= nev, f"ccx returned {len(ccx_factors)} factors, expected {nev}: {ccx_factors}"
    ccx_factors = ccx_factors[:nev]

    B_ccx, fac_ccx = VIZ.read_frd(frd_ccx, with_100cl=True)
    ccx_disp = B_ccx["DISP"]

    r, d_fs, res = run_fastsolve(
        deck_text,
        "--tol", "1e-8",
        "--buckle-tol", "1e-8",
        "--write-dat", "@/fs.dat",
        "--write-frd", "@/fs.frd",
        "--write-u", "@/u.f64",
        "--write-modes", "@/modes.f64",
    )
    assert r.returncode == 0, f"fastsolve failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    assert res is not None and res["buckle"] is True
    fs_factors = res["buckling_factors"]
    assert len(fs_factors) == nev, f"fastsolve returned {len(fs_factors)} factors, expected {nev}: {fs_factors}"

    # 1. Eigenvalue parity
    max_eig_rel = 0.0
    for k in range(nev):
        rel = abs(fs_factors[k] - ccx_factors[k]) / max(abs(ccx_factors[k]), 1e-30)
        max_eig_rel = max(max_eig_rel, rel)
        assert rel <= eig_tol, (
            f"mode {k + 1} eigenvalue mismatch: fs={fs_factors[k]:.9g}, ccx={ccx_factors[k]:.9g}, rel={rel:.3e}"
        )

    # 2. fastsolve FRD & DAT consistency with app/viz.py
    fs_dat_factors = parse_dat_factors(os.path.join(d_fs, "fs.dat"))
    assert len(fs_dat_factors) == nev
    for k in range(nev):
        assert abs(fs_dat_factors[k] - fs_factors[k]) / max(abs(fs_factors[k]), 1e-30) <= 1e-6

    B_fs, fac_fs = VIZ.read_frd(os.path.join(d_fs, "fs.frd"), with_100cl=True)
    assert len(B_fs["DISP"]) == 1 + nev
    assert len(fac_fs) == len(B_fs["DISP"]), f"100CL count mismatch: len(fac)={len(fac_fs)} vs len(DISP)={len(B_fs['DISP'])}"
    assert fac_fs[0] == 0.0
    for k in range(nev):
        assert abs(fac_fs[k + 1] - fs_factors[k]) / max(abs(fs_factors[k]), 1e-30) <= 1e-4

    # 3. Preload displacement parity
    pre_idx = len(ccx_disp) - nev - 1
    u_fs_pre = align_block(B_fs["DISP"][0], mesh_node_ids, 3)
    u_ccx_pre = align_block(ccx_disp[pre_idx], mesh_node_ids, 3)
    denom = max(float(np.max(np.abs(u_ccx_pre))), 1e-30)
    pre_rel = float(np.max(np.abs(u_fs_pre - u_ccx_pre)) / denom)
    assert pre_rel <= disp_tol, f"preload displacement max_rel={pre_rel:.3e} > {disp_tol}"

    if check_preload_stress:
        assert "STRESS" in B_fs and len(B_fs["STRESS"]) == 1
        assert "STRESS" in B_ccx and len(B_ccx["STRESS"]) >= pre_idx + 1
        s_fs_pre = align_block(B_fs["STRESS"][0], mesh_node_ids, 6)
        s_ccx_pre = align_block(B_ccx["STRESS"][pre_idx], mesh_node_ids, 6)
        s_denom = max(float(np.max(np.abs(s_ccx_pre))), 1e-30)
        s_rel = float(np.max(np.abs(s_fs_pre - s_ccx_pre)) / s_denom)
        assert s_rel <= max(disp_tol, 5e-5), f"preload stress max_rel={s_rel:.3e}"

    # 4. Mode shape parity (last nev DISP blocks in CCX FRD are the buckling modes)
    fs_modes = [align_block(B_fs["DISP"][1 + k], mesh_node_ids, 3) for k in range(nev)]
    ccx_modes = [align_block(ccx_disp[len(ccx_disp) - nev + k], mesh_node_ids, 3) for k in range(nev)]
    max_mode_rel = compare_mode_shapes(fs_modes, ccx_modes, fs_factors, ccx_factors, tol=mode_tol)
    return res, ccx_factors, max_eig_rel, max_mode_rel


def _cload_top_lines(zmax_nodes, total_fz):
    f_each = total_fz / len(zmax_nodes)
    return "".join(f"{n}, 3, {f_each:.12g}\n" for n in zmax_nodes)


def build_basic_column_deck(mesh, E=1000.0, nu=0.3, total_fz=-0.8, nev=4, with_stress=True):
    s_block = "*EL FILE\nS\n" if with_stress else ""
    return (
        "*NODE\n" + mesh["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n" + f"{E}, {nu}\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nZMIN, 1, 3, 0.\n"
        + "*STEP\n*BUCKLE\n" + f"{nev}\n"
        + "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], total_fz)
        + "*NODE FILE\nU\n" + s_block
        + "*END STEP\n"
    )


# ------------------------------------------------------------------ Tests

def test_cpp_buckle_unit_tests():
    assert os.path.exists(UNIT_EXE), f"missing {UNIT_EXE}"
    r = subprocess.run([UNIT_EXE], capture_output=True, text=True)
    assert r.returncode == 0, f"unit tests failed:\n{r.stdout}\n{r.stderr}"
    assert "ALL BUCKLE UNIT TESTS PASSED." in r.stdout


def test_single_step_cload_parity_and_outputs():
    mesh = make_c3d10_column(2, 2, 8, Lx=1.0, Ly=1.2, Lz=10.0)
    deck = build_basic_column_deck(mesh, total_fz=-0.8, nev=4, with_stress=True)
    node_ids = sorted(mesh["coords"].keys())
    res, ccx_facs, eig_rel, mode_rel = assert_buckle_parity(
        deck, node_ids, nev=4, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5,
        check_preload_stress=True,
    )
    assert res["pure_tension"] is False
    # Also verify raw binary --write-u / --write-vm / --write-modes sizes
    r, d_fs, res2 = run_fastsolve(
        deck, "--tol", "1e-8", "--buckle-tol", "1e-8",
        "--write-u", "@/u.f64", "--write-vm", "@/vm.f64", "--write-modes", "@/m.f64",
        "--write-frd", "@/out.frd", "--write-dat", "@/out.dat",
    )
    assert r.returncode == 0
    N = mesh["n_nodes"]
    assert os.path.getsize(os.path.join(d_fs, "u.f64")) == N * 3 * 8
    assert os.path.getsize(os.path.join(d_fs, "vm.f64")) == N * 8
    assert os.path.getsize(os.path.join(d_fs, "m.f64")) == 4 * N * 3 * 8
    # Verify app/viz.py::read_frd 100CL buckling factor extraction specifically
    B, fac = VIZ.read_frd(os.path.join(d_fs, "out.frd"), with_100cl=True)
    assert len(B["DISP"]) == 5 and len(B["STRESS"]) == 1 and len(fac) == 5
    assert fac[0] == 0.0
    for k in range(4):
        assert abs(fac[k + 1] - res2["buckling_factors"][k]) / abs(res2["buckling_factors"][k]) < 1e-4


def test_scale_invariance():
    mesh = make_c3d10_column(1, 1, 6, Lx=1.0, Ly=1.2, Lz=10.0)
    scales = [1e-3, 1.0, 1e3]
    products = []
    for s in scales:
        deck = build_basic_column_deck(mesh, total_fz=-0.8 * s, nev=3, with_stress=False)
        r, _, res = run_fastsolve(deck, "--tol", "1e-10", "--buckle-tol", "1e-10")
        assert r.returncode == 0, r.stderr
        products.append([s * lam for lam in res["buckling_factors"]])
    for idx in (0, 2):
        for k in range(3):
            rel = abs(products[idx][k] - products[1][k]) / abs(products[1][k])
            assert rel <= 1e-8, f"scale {scales[idx]} mode {k + 1} rel={rel:.3e}"


def test_two_step_static_then_buckle():
    """2-step deck: Step 1 *STATIC followed by non-perturbation Step 2 *BUCKLE."""
    mesh = make_c3d10_column(2, 2, 6, Lx=1.0, Ly=1.2, Lz=10.0)
    deck = (
        "*NODE\n" + mesh["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nZMIN, 1, 3, 0.\n"
        + "*STEP\n*STATIC\n"
        + "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], -0.4)
        + "*NODE FILE\nU\n*END STEP\n"
        + "*STEP\n*BUCKLE\n3\n"
        + "*CLOAD, OP=NEW\n" + _cload_top_lines(mesh["zmax_nodes"], -0.8)
        + "*NODE FILE\nU\n*END STEP\n"
    )
    # In a non-perturbation *BUCKLE step with OP=NEW loads, buckling factors depend only on the
    # *BUCKLE step's linear preload (-0.8) — identical to single-step *BUCKLE with -0.8.
    deck_single = build_basic_column_deck(mesh, total_fz=-0.8, nev=3, with_stress=False)
    r2, _, res2 = run_fastsolve(deck, "--tol", "1e-8", "--buckle-tol", "1e-8")
    r1, _, res1 = run_fastsolve(deck_single, "--tol", "1e-8", "--buckle-tol", "1e-8")
    assert r2.returncode == 0, r2.stderr
    assert r1.returncode == 0, r1.stderr
    for k in range(3):
        rel = abs(res2["buckling_factors"][k] - res1["buckling_factors"][k]) / abs(res1["buckling_factors"][k])
        assert rel <= 1e-7, f"2-step non-pert vs single-step mode {k + 1} rel={rel:.3e}"
    # The app's result file has the fields of the preload step under step 1 and the shapes under step 2.
    d = tempfile.mkdtemp(prefix="fastsolve-buckle-")
    with open(os.path.join(d, "job.inp"), "w", encoding="utf-8") as f:
        f.write(deck)
    with open(os.path.join(d, "job.json"), "w", encoding="utf-8") as f:
        json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "analysis": "buckle", "threads": 4,
                   "must": ["eigenvalues", "mode_shape", "displacement", "stress"], "want": ["reactions"]}, f)
    r = subprocess.run([EXE, "--job", "job.json"], cwd=d, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    res = read_res(os.path.join(d, "job.res"))
    assert set(res) == {("displacement", 1, 0), ("stress", 1, 0), ("reactions", 1, 0), ("eigenvalues", 0, 0),
                        ("mode_shape", 2, 1), ("mode_shape", 2, 2), ("mode_shape", 2, 3)}
    u = max(np.abs(v).max() for v in res["displacement", 1, 0].values())
    assert abs(2.0 * u / res1["u_max_preload"] - 1.0) <= 1e-6
    # Also verify parity against CCX on the single-step equivalent (CCX 2.20 has a known bug on
    # non-perturbation *BUCKLE after *STATIC, see BS and buckle_rescale in app/engine.py; PERTURBATION is tested next).
    node_ids = sorted(mesh["coords"].keys())
    assert_buckle_parity(deck_single, node_ids, nev=3, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5)


@pytest.mark.parametrize("nx,ny,nz", [(1, 1, 4), (2, 2, 4)])  # 20-tet and 80-tet
def test_perturbation_linear_parity(nx, ny, nz):
    """Step 1 linear *STATIC preload + Step 2 *STEP, PERTURBATION *BUCKLE."""
    mesh = make_c3d10_column(nx, ny, nz, Lx=1.0, Ly=1.2, Lz=10.0)
    # Base load -0.5 (well below Pcr ~ 2.5), perturbation load -0.7 -> lambda_pert ~ (Pcr - 0.5) / 0.7 ~ 2.8
    # Note: in linear Step 1 (no NLGEOM), CCX tangent K_T = K_0 (no K_G(sigma_base) unless NLGEOM).
    deck = (
        "*NODE\n" + mesh["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nZMIN, 1, 3, 0.\n"
        + "*STEP\n*STATIC\n"
        + "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], -0.5)
        + "*NODE FILE\nU\n*END STEP\n"
        + "*STEP, PERTURBATION\n*BUCKLE\n3\n"
        + "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], -0.7)
        + "*NODE FILE\nU\n*END STEP\n"
    )
    node_ids = sorted(mesh["coords"].keys())
    # CCX FRD has: DISP[0] = Step 1 static, DISP[1] = Step 2 perturbation preload, DISP[2..4] = 3 modes
    assert_buckle_parity(
        deck, node_ids, nev=3, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5,
    )


@pytest.mark.parametrize("nx,ny,nz", [(1, 1, 4), (2, 2, 4)])  # 20-tet and 80-tet
def test_perturbation_nlgeom_parity(nx, ny, nz):
    """Step 1 *STEP, NLGEOM *STATIC preload + Step 2 *STEP, PERTURBATION *BUCKLE."""
    mesh = make_c3d10_column(nx, ny, nz, Lx=1.0, Ly=1.2, Lz=10.0)
    # Apply both axial compression (-0.6) and small lateral bending (+0.08 in x) in NLGEOM base step
    # so F_base != I and base geometric stiffness K_G(sigma_base) meaningfully shifts buckling factors!
    n_top = len(mesh["zmax_nodes"])
    base_loads = "".join(
        f"{n}, 3, {-0.6 / n_top:.12g}\n{n}, 1, {0.08 / n_top:.12g}\n"
        for n in mesh["zmax_nodes"]
    )
    deck = (
        "*NODE\n" + mesh["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nZMIN, 1, 3, 0.\n"
        + "*STEP, NLGEOM\n*STATIC\n0.5, 1.0, 1e-5, 0.5\n"
        + "*CLOAD\n" + base_loads
        + "*NODE FILE\nU\n*END STEP\n"
        + "*STEP, PERTURBATION\n*BUCKLE\n3\n"
        + "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], -0.7)
        + "*NODE FILE\nU\n*END STEP\n"
    )
    node_ids = sorted(mesh["coords"].keys())
    # Step 1 NLGEOM in CCX stops Newton at default ~0.18% disp correction (~1.3e-5 on Step 2 pert u);
    # eigenvalues & mode shapes still match to <= 1e-5!
    assert_buckle_parity(
        deck, node_ids, nev=3, eig_tol=1e-5, disp_tol=3e-5, mode_tol=1e-5,
    )


def test_multimaterial_parity():
    mesh = make_c3d10_column(2, 2, 6, Lx=1.0, Ly=1.2, Lz=10.0)
    e_bot = [em["eid"] for em in mesh["elem_meta"] if em["iz"] < 3]
    e_top = [em["eid"] for em in mesh["elem_meta"] if em["iz"] >= 3]
    deck = (
        "*NODE\n" + mesh["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*ELSET, ELSET=EBOT\n" + fmt_set(e_bot)
        + "*ELSET, ELSET=ETOP\n" + fmt_set(e_top)
        + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
        + "*MATERIAL, NAME=M1\n*ELASTIC\n1000., 0.3\n"
        + "*MATERIAL, NAME=M2\n*ELASTIC\n2500., 0.25\n"
        + "*SOLID SECTION, ELSET=EBOT, MATERIAL=M1\n"
        + "*SOLID SECTION, ELSET=ETOP, MATERIAL=M2\n"
        + "*BOUNDARY\nZMIN, 1, 3, 0.\n"
        + "*STEP\n*BUCKLE\n3\n"
        + "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], -1.0)
        + "*NODE FILE\nU\n*END STEP\n"
    )
    node_ids = sorted(mesh["coords"].keys())
    assert_buckle_parity(deck, node_ids, nev=3, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5)


@pytest.mark.parametrize("side", ["", "*BOUNDARY\nSIDE, 2, 2\n"])
def test_tie_parity(side):
    # two columns with different meshes on the tied faces; side: a support that also holds tied nodes
    low = make_c3d10_column(2, 2, 3, Lx=1.0, Ly=1.2, Lz=5.0)
    top = make_c3d10_column(1, 2, 3, Lx=1.0, Ly=1.2, Lz=5.0)
    dn, de = low["max_nid"], low["n_elems"]
    nodes = "".join(f"{n + dn}, {x:.12g}, {y:.12g}, {z + 5.0:.12g}\n" for n, (x, y, z) in top["coords"].items())
    elems = "".join(", ".join(str(int(v) + (dn if i else de)) for i, v in enumerate(ln.split(","))) + "\n"
                    for ln in top["elems_str"].splitlines())
    master = "".join(f"{em['eid']}, S{f}\n" for em in low["elem_meta"] for f in em["z_top_faces"])
    held = [n + dn for n, (x, y, z) in top["coords"].items() if y == 0.0 and z < 2.0]
    deck = (
        "*NODE\n" + low["nodes_str"] + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + low["elems_str"] + elems
        + "*NSET, NSET=ZMIN\n" + fmt_set(low["zmin_nodes"])
        + "*NSET, NSET=SIDE\n" + fmt_set(held)
        + "*NSET, NSET=JOINT\n" + fmt_set([n + dn for n in top["zmin_nodes"]])
        + "*SURFACE, NAME=SM, TYPE=ELEMENT\n" + master
        + "*SURFACE, NAME=SS, TYPE=NODE\nJOINT\n"
        + "*TIE, NAME=T1, POSITION TOLERANCE=0.1, ADJUST=NO\nSS, SM\n"
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nZMIN, 1, 3, 0.\n" + side
        + "*STEP\n*BUCKLE\n3\n"
        + "*CLOAD\n" + _cload_top_lines([n + dn for n in top["zmax_nodes"]], -0.8)
        + "*NODE FILE\nU\n*END STEP\n"
    )
    node_ids = low["used_nodes"] + [n + dn for n in top["used_nodes"]]
    assert_buckle_parity(deck, node_ids, nev=3, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5)


def test_dload_pressure_and_grav_parity():
    mesh = make_c3d10_column(2, 2, 6, Lx=1.0, Ly=1.2, Lz=10.0)
    dload_lines = ["EALL, GRAV, 0.03, 0., 0., -1.\n"]
    for em in mesh["elem_meta"]:
        for fi in em["z_top_faces"]:
            dload_lines.append(f"{em['eid']}, P{fi}, 0.5\n")
    side = "ZMAX, 1, 2, 0.\n"
    deck = (
        "*NODE\n" + mesh["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
        + "*NSET, NSET=ZMAX\n" + fmt_set(mesh["zmax_nodes"])
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n*DENSITY\n1.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nZMIN, 1, 3, 0.\n" + side
        + "*STEP\n*BUCKLE\n3\n"
        + "*DLOAD\n" + "".join(dload_lines)
        + "*NODE FILE\nU\n*END STEP\n"
    )
    node_ids = sorted(mesh["coords"].keys())
    # CalculiX does not turn the pressure. On a flat end held sideways that makes no difference
    assert_buckle_parity(deck, node_ids, nev=3, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5)
    r, _, res = run_fastsolve(deck.replace(side, ""))
    assert res["pressure_turns"] and "has a free edge" in r.stderr, r.stderr


def test_rigid_body_parity():
    mesh = make_c3d10_column(2, 2, 6, Lx=1.0, Ly=1.2, Lz=10.0)
    ref_nid = mesh["max_nid"] + 1
    rot_nid = mesh["max_nid"] + 2
    extra_nodes = f"{ref_nid}, 0.5, 0.6, 10.0\n{rot_nid}, 0.5, 0.6, 10.0\n"
    deck = (
        "*NODE\n" + mesh["nodes_str"] + extra_nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
        + "*NSET, NSET=ZMAX\n" + fmt_set(mesh["zmax_nodes"])
        + f"*RIGID BODY, NSET=ZMAX, REF NODE={ref_nid}, ROT NODE={rot_nid}\n"
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nZMIN, 1, 3, 0.\n"
        + "*STEP\n*BUCKLE\n3\n"
        + f"*CLOAD\n{ref_nid}, 3, -0.8\n"
        + "*NODE FILE\nU\n*END STEP\n"
    )
    node_ids = sorted(mesh["coords"].keys())
    assert_buckle_parity(deck, node_ids, nev=3, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5)


def test_equation_ortho_and_rigid_mode_parity():
    """Two *EQUATION tests:
    (A) ortho / projected tying of top-face uz to a single master node;
    (B) symmetric displacement constraint eliminating a free x-translation rigid mode.
    """
    mesh = make_c3d10_column(2, 2, 6, Lx=1.0, Ly=1.2, Lz=10.0)
    node_ids = sorted(mesh["coords"].keys())

    # (A) Tie all top-face uz to center top node (rigid axial cap via *EQUATION)
    master = mesh["nid"](mesh["gx"] // 2, mesh["gy"] // 2, mesh["gz"] - 1)
    eq_lines = []
    for n in mesh["zmax_nodes"]:
        if n != master:
            eq_lines.append(f"*EQUATION\n2\n{n}, 3, 1.0, {master}, 3, -1.0\n")
    deck_a = (
        "*NODE\n" + mesh["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "".join(eq_lines)
        + "*BOUNDARY\nZMIN, 1, 3, 0.\n"
        + "*STEP\n*BUCKLE\n3\n"
        + f"*CLOAD\n{master}, 3, -0.8\n"
        + "*NODE FILE\nU\n*END STEP\n"
    )
    res_a, _, _, _ = assert_buckle_parity(deck_a, node_ids, nev=3, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5)
    assert res_a["equations"] == "projected"

    # (B) Floating body held solely by 6 averaged rigid-mode *EQUATIONs (no *BOUNDARY),
    # loaded by self-equilibrated opposite axial loads on zmin & zmax!
    c00 = mesh["nid"](0, 0, 0)
    c10 = mesh["nid"](mesh["gx"] - 1, 0, 0)
    c01 = mesh["nid"](0, mesh["gy"] - 1, 0)
    c11 = mesh["nid"](mesh["gx"] - 1, mesh["gy"] - 1, 0)
    rigid_eqs = (
        f"*EQUATION\n4\n{c00}, 1, 1.0, {c10}, 1, 1.0, {c01}, 1, 1.0, {c11}, 1, 1.0\n"
        f"*EQUATION\n4\n{c00}, 2, 1.0, {c10}, 2, 1.0, {c01}, 2, 1.0, {c11}, 2, 1.0\n"
        f"*EQUATION\n4\n{c00}, 3, 1.0, {c10}, 3, 1.0, {c01}, 3, 1.0, {c11}, 3, 1.0\n"
        f"*EQUATION\n4\n{c01}, 3, 1.0, {c11}, 3, 1.0, {c00}, 3, -1.0, {c10}, 3, -1.0\n"
        f"*EQUATION\n4\n{c10}, 3, 1.0, {c11}, 3, 1.0, {c00}, 3, -1.0, {c01}, 3, -1.0\n"
        f"*EQUATION\n4\n{c10}, 2, 1.0, {c11}, 2, 1.0, {c00}, 2, -1.0, {c01}, 2, -1.0\n"
    )
    deck_b = (
        "*NODE\n" + mesh["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + rigid_eqs
        + "*STEP\n*BUCKLE\n3\n"
        + "*CLOAD\n"
        + _cload_top_lines(mesh["zmax_nodes"], -3.0)
        + _cload_top_lines(mesh["zmin_nodes"], +3.0)
        + "*NODE FILE\nU\n*END STEP\n"
    )
    res_b, _, _, _ = assert_buckle_parity(deck_b, node_ids, nev=3, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5)
    assert res_b["equations"] == "rigid-mode equations"


def test_curved_mesh_parity():
    """Non-affine curved C3D10 mesh (midside nodes follow smooth analytical curve)."""
    Lz = 10.0

    def curve_fn(x, y, z):
        s = z / Lz
        x_new = x + 0.30 * math.sin(math.pi * s) + 0.05 * (y - 0.6) * s
        y_new = y + 0.15 * s * (1.0 - s)
        return (x_new, y_new, z)

    mesh = make_c3d10_column(2, 2, 6, Lx=1.0, Ly=1.2, Lz=Lz, curve_fn=curve_fn)
    deck = build_basic_column_deck(mesh, total_fz=-0.8, nev=3, with_stress=False)
    node_ids = sorted(mesh["coords"].keys())
    assert_buckle_parity(deck, node_ids, nev=3, eig_tol=1e-5, disp_tol=1e-5, mode_tol=1e-5)


def test_thin_plate():
    """A 100 x 100 x 1 plate of flat elements, held out of plane on four sides, pressed on one side.
    The factors are CalculiX's on this mesh (it nears 4 pi^2 D / b^2 = 7.23 with more elements: 7.25 with 32 x 32).
    A hierarchy alone needs thousands of iterations here and leaves the modes at many times the true factor."""
    mesh = make_c3d10_column(16, 16, 1, 100.0, 100.0, 1.0)
    mid = {i: c for i, c in mesh["coords"].items() if abs(c[2] - 0.5) < 1e-9}
    side = [i for i, c in mid.items() if min(c[0], c[1], 100 - c[0], 100 - c[1]) < 1e-9]
    near, far = [i for i in side if mid[i][0] < 1e-9], [i for i in side if mid[i][0] > 100 - 1e-9]
    load = ""
    for i in far: # one line of quadratic edges: 1, 4, 2, 4, ... 1
        j = round(mid[i][1] / 100.0 * 32)
        load += f"{i}, 1, {-1000.0 * (1 if j in (0, 32) else 4 if j % 2 else 2) / 96:.12g}\n"
    deck = ("*NODE\n" + mesh["nodes_str"] + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
            + "*NSET, NSET=SIDE\n" + fmt_set(side) + "*NSET, NSET=NEAR\n" + fmt_set(near)
            + "*MATERIAL, NAME=MAT\n*ELASTIC\n200000., 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
            + f"*BOUNDARY\nSIDE, 3, 3\nNEAR, 1, 1\n{mesh['nid'](0, 0, 1)}, 2, 2\n"
            + "*STEP\n*BUCKLE\n3\n*CLOAD\n" + load + "*NODE FILE\nU\n*END STEP\n")
    runs = [run_fastsolve(deck, "--write-modes", "@/m.f64", *more) for more in ((), ("--tol", "1e-10", "--buckle-tol", "1e-9"))]
    for r, _, res in runs:
        assert r.returncode == 0, r.stderr
        for got, ref in zip(res["buckling_factors"], (9.930834, 17.94129, 33.72290), strict=True):
            assert abs(got / ref - 1) < 1e-4, res["buckling_factors"]
    # A mode stops on its residual over the gap to the next one, so the shape is judged and not the residual: mode 3 stops at
    # 2.6e-4 and is 0.011 % off in shape, 0.041 % in stress. The stress is off four times as much, so 2.5e-4 keeps it within 0.1 %.
    assert max(runs[1][2]["mode_residuals"]) < 1e-5, runs[1][2]["mode_residuals"]
    shapes = [np.fromfile(os.path.join(d, "m.f64")).reshape(3, -1) for _, d, _ in runs]
    compare_mode_shapes(*shapes, *(res["buckling_factors"] for _, _, res in runs), tol=2.5e-4)


def _ring_deck(steps, ends_held, R=100.0, t=1.0, n=60):
    """A quarter of a ring of width t, 1 x 1 x n cells, between its two planes of symmetry; `steps` with @P@ for the pressure 1 from outside."""
    def bend(x, y, z):
        a, r = z, R - 0.5 * t + x
        return (r * math.cos(a), r * math.sin(a), y)
    mesh = make_c3d10_column(1, 1, n, Lx=t, Ly=t, Lz=0.5 * math.pi, curve_fn=bend)
    X = mesh["coords"]
    outer = {k for k, x in X.items() if abs(math.hypot(x[0], x[1]) - R - 0.5 * t) < 1e-6}
    load = ""
    for line in mesh["elems_str"].splitlines():
        c = [int(v) for v in line.split(",")]
        for f, abc in enumerate(((1, 2, 3), (1, 2, 4), (2, 3, 4), (1, 3, 4))):
            if all(c[a] in outer for a in abc):
                load += f"{c[0]}, P{f + 1}, 1.\n"
    held = [k for k, x in X.items() if abs(x[2]) < 1e-9 or (ends_held and abs(x[2] - t) < 1e-9)]
    return ("*NODE\n" + mesh["nodes_str"] + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
            + "*NSET, NSET=XAXIS\n" + fmt_set([k for k, x in X.items() if abs(x[1]) < 1e-6])
            + "*NSET, NSET=YAXIS\n" + fmt_set([k for k, x in X.items() if abs(x[0]) < 1e-6])
            + "*NSET, NSET=FLAT\n" + fmt_set(held)
            + "*MATERIAL, NAME=MAT\n*ELASTIC\n1e7, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
            + "*BOUNDARY\nXAXIS, 2, 2\nYAXIS, 1, 1\nFLAT, 3, 3\n" + steps.replace("@P@", "*DLOAD\n" + load))


def _first_factor(deck):
    r, _, res = run_fastsolve(deck, "--tol", "1e-9", "--buckle-tol", "1e-7")
    assert r.returncode == 0, r.stderr
    return res["buckling_factors"][0]


def test_pressure_that_turns_ring_and_tube():
    """A ring under outer pressure: 3 EI / R^3, a long tube: E / (4 (1 - nu^2)) (t / R)^3. A pressure that kept its direction would give a third more."""
    E, nu, R, t = 1e7, 0.3, 100.0, 1.0
    one = "*STEP\n*BUCKLE\n1\n@P@*END STEP\n"
    ring, tube = _first_factor(_ring_deck(one, False)), _first_factor(_ring_deck(one, True))
    print("ring", ring, 3 * E * t ** 3 / 12 / R ** 3, "tube", tube, E / (4 * (1 - nu ** 2)) * (t / R) ** 3)
    assert abs(ring / (3 * E * t ** 3 / 12 / R ** 3) - 1) < 0.01
    assert abs(tube / (E / (4 * (1 - nu ** 2)) * (t / R) ** 3) - 1) < 0.01
    # Half of the load before the buckling step: the rest has to come from the other half
    for how in ("", ", NLGEOM"):
        pre = _first_factor(_ring_deck(f"*STEP{how}\n*STATIC\n@P@*END STEP\n*STEP, PERTURBATION\n*BUCKLE\n1\n@P@*END STEP\n", False))
        print("after a load of 1" + how, pre, "sum", pre + 1)
        assert abs((pre + 1) / ring - 1) < 0.005


def test_pressure_on_a_slanted_or_tied_ring():
    """The ring again. Turned by 30 degrees, its planes of symmetry are equations n . u = 0 of one node each: they hold it as
    supports do, so there is no free edge. Cut at 45 degrees and tied: the seam is no free edge either. Read as free edges they gave 271 and 177."""
    want, one = 3 * 1e7 * 4.0 ** 3 / 12 / 100.0 ** 3, "*STEP\n*BUCKLE\n1\n@P@*END STEP\n"
    deck = _ring_deck(one, False, t=4.0, n=30)
    nodes, rest = deck.split("*ELEMENT", 1)
    X = {int(l.split(",")[0]): [float(v) for v in l.split(",")[1:]] for l in nodes.splitlines()[1:]}
    write = lambda X: "*NODE\n" + "".join(f"{k}, {x[0]:.15g}, {x[1]:.15g}, {x[2]:.15g}\n" for k, x in X.items())
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    rows = "".join(f"*EQUATION\n2\n{k}, 1, {a:.15g}, {k}, 2, {b:.15g}\n" for k, x in X.items()
                   for on, a, b in ((abs(x[1]) < 1e-6, -s, c), (abs(x[0]) < 1e-6, c, s)) if on)
    slanted = _first_factor(write({k: (c * x[0] - s * x[1], s * x[0] + c * x[1], x[2]) for k, x in X.items()})
                            + "*ELEMENT" + rest.replace("*BOUNDARY\nXAXIS, 2, 2\nYAXIS, 1, 1\n", rows + "*BOUNDARY\n"))
    head, tail = rest.split("*NSET", 1)
    seam = {k: 100000 + k for k, x in X.items() if abs(x[0] - x[1]) < 1e-6}
    lines, faces = head.splitlines(), {"A": "", "B": ""}
    for i, line in enumerate(lines[1:], 1):
        e, *n = [int(v) for v in line.split(",")]
        above = sum(X[k][1] - X[k][0] for k in n[:4]) > 0
        for f, abc in enumerate(((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))):
            if all(n[a] in seam for a in abc): faces["B" if above else "A"] += f"{e}, S{f + 1}\n"
        if above: lines[i] = ", ".join(str(v) for v in [e] + [seam.get(k, k) for k in n])
    X.update({v: X[k] for k, v in seam.items()})
    flat = "FLAT, 3, 3\n" + "".join(f"{v}, 3, 3\n" for v in seam.values() if abs(X[v][2]) < 1e-9)
    tie = "".join(f"*SURFACE, NAME={n}, TYPE=ELEMENT\n{f}" for n, f in faces.items()) + "*TIE, NAME=SEAM, POSITION TOLERANCE=0.1, ADJUST=NO\nA, B\n"
    tied = _first_factor(write(X) + "*ELEMENT" + "\n".join(lines) + "\n*NSET" + tail.replace("FLAT, 3, 3\n", flat).replace("*BOUNDARY\n", tie + "*BOUNDARY\n"))
    print("slanted", slanted, "tied", tied, "by hand", want)
    assert abs(slanted / want - 1) < 0.01 and abs(tied / want - 1) < 0.01


def test_pressure_on_a_wheel_sector_keeps_its_direction():
    """A quarter of a ring whose ends are tied to each other: its edge goes on in the next sector, which the solver does not follow.
    So the pressure keeps its direction, as in CalculiX, and the result says so. Only the equations hold the part."""
    deck = _ring_deck("*STEP\n*BUCKLE\n1\n@P@*END STEP\n", False, t=4.0, n=30)
    X = {}
    for line in deck.split("*ELEMENT")[0].splitlines()[1:]:
        k, *x = line.split(",")
        X[int(k)] = [float(v) for v in x]
    at = {(round(x[0], 5), round(x[2], 5)): k for k, x in X.items() if abs(x[1]) < 1e-6}
    ties = "".join(f"*EQUATION\n2\n{k}, {i}, 1., {at[round(x[1], 5), round(x[2], 5)]}, {j}, {c}\n"
                   for k, x in X.items() if abs(x[0]) < 1e-6 for i, j, c in ((1, 2, 1.0), (2, 1, -1.0), (3, 3, -1.0)) if i < 3 or x[2] > 1e-9)
    turn = min(X, key=lambda k: abs(X[k][0] - X[k][1]) + X[k][2])
    deck = deck.replace("XAXIS, 2, 2\nYAXIS, 1, 1\nFLAT, 3, 3\n", f"{turn}, 1, 1\nFLAT, 3, 3\n").replace("*BOUNDARY\n", ties + "*BOUNDARY\n")
    r, _, res = run_fastsolve(deck, "--tol", "1e-9", "--buckle-tol", "1e-7")
    assert r.returncode == 0, r.stderr
    ref = parse_dat_factors(run_ccx(deck.replace("*BUCKLE\n1\n", "*BUCKLE\n1, 1e-8\n"))[1])[0]  # with its default accuracy it is 0.5 % off
    print("sector", res["buckling_factors"][0], "ccx", ref)
    assert res.get("pressure_turns_unclear") and "pressure_turns" not in res
    assert abs(res["buckling_factors"][0] / ref - 1) < 1e-4
    # Free to turn, or too large for the factor that holds it: a reason, never a factor near zero
    r = run_fastsolve(deck.replace(f"{turn}, 1, 1\n", ""))[0]
    assert r.returncode != 0 and "turn about an axis along z" in r.stderr, r.stderr
    os.environ["FS_BUCKLE_CHOL_DOFS"] = "1"
    try: r = run_fastsolve(deck)[0]
    finally: del os.environ["FS_BUCKLE_CHOL_DOFS"]
    assert r.returncode != 0 and "only equations hold the part" in r.stderr, r.stderr


def test_pressure_on_a_free_end():
    """A column pressed on its free end: the pressure keeps its direction there, whatever else is loaded and however the load is split."""
    mesh = make_c3d10_column(2, 2, 6, Lx=1.0, Ly=1.2, Lz=10.0)
    X = mesh["coords"]
    end, sides = [], []
    for line in mesh["elems_str"].splitlines():
        c = [int(v) for v in line.split(",")]
        for f, abc in enumerate(((1, 2, 3), (1, 2, 4), (2, 3, 4), (1, 3, 4))):
            x = [X[c[a]] for a in abc]
            on = lambda i, v: all(abs(p[i] - v) < 1e-9 for p in x)
            if on(2, 10.0): end.append(f"{c[0]}, P{f + 1}, ")
            elif on(0, 0.0) or on(0, 1.0) or on(1, 0.0) or on(1, 1.2): sides.append(f"{c[0]}, P{f + 1}, ")
    load = lambda faces, p: "".join(f"{one}{p}\n" for one in faces)
    head = ("*NODE\n" + mesh["nodes_str"] + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"] + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
            + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n*BOUNDARY\nZMIN, 1, 3, 0.\n")
    step = lambda p: "*STEP\n*BUCKLE\n1\n*DLOAD\n" + p + "*END STEP\n"
    alone = _first_factor(head + step(load(end, 0.5)))
    twice = _first_factor(head + step(load(end, 0.2) + load(end, 0.3)))
    small = _first_factor(head + step(load(end, 0.5) + load(sides, 0.0005)))
    print("end", alone, "in two lines", twice, "with 0.001 of it on the sides", small)
    split = [_first_factor(head + f"*STEP{how}\n*STATIC\n*DLOAD\n" + load(end, 0.5 * 0.5 * alone) + "*END STEP\n"
                           + step(load(end, 0.5)).replace("*STEP\n", "*STEP, PERTURBATION\n", 1)) + 0.5 * alone for how in ("", ", NLGEOM")]
    print("half of it before the step", split)
    assert abs(twice / alone - 1) < 1e-6
    assert abs(small / alone - 1) < 2e-3
    assert all(abs(one / alone - 1) < 5e-3 for one in split)


def curved_end(h, sections=6):
    """A cantilever 1 x 1.2 x 10 whose free end is a dome of height h (h < 0: hollow) with a flat rim: deck up to the steps, the
    faces of the end, and forces along the rim that sum to 1 downwards."""
    mesh = make_c3d10_column(2, 2, sections, Lx=1.0, Ly=1.2, Lz=10.0,
                             curve_fn=lambda x, y, z: (x, y, z + h * max(0.0, z - 9.0) * 16 * x * (1 - x) * y / 1.2 * (1 - y / 1.2)))
    tag = lambda i, j: mesh["nid"](i, j, mesh["gz"] - 1)
    end = [f"{em['eid']}, P{f}, " for em in mesh["elem_meta"] for f in em["z_top_faces"]]
    rim = {}
    for side, length in (([tag(i, j) for i in range(5)], 1.0) for j in (0, 4)):
        for k in (0, 2):
            for n, w in zip(side[k:k + 3], (1, 4, 1)): rim[n] = rim.get(n, 0.0) + w * length / 12 / 4.4
    for side, length in (([tag(i, j) for j in range(5)], 1.2) for i in (0, 4)):
        for k in (0, 2):
            for n, w in zip(side[k:k + 3], (1, 4, 1)): rim[n] = rim.get(n, 0.0) + w * length / 12 / 4.4
    head = ("*NODE\n" + mesh["nodes_str"] + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"] + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
            + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n*BOUNDARY\nZMIN, 1, 3, 0.\n")
    return mesh, head, end, rim


@pytest.mark.parametrize("h", [0.3, -0.3])
def test_pressure_on_a_curved_free_end(h):
    """On a domed or hollow end the pressure has the resultant p x (area of the rim), which keeps its direction and goes through the rim:
    the same factor as fixed forces along the rim. The direction of the faces on the spot at the edge must not matter."""
    _, head, end, rim = curved_end(h)
    step = "*STEP\n*BUCKLE\n1\n"
    turning = _first_factor(head + step + "*DLOAD\n" + "".join(f"{f}0.5\n" for f in end) + "*END STEP\n")
    fixed = _first_factor(head + step + "*CLOAD\n" + "".join(f"{n}, 3, {-0.6 * f:.12g}\n" for n, f in rim.items()) + "*END STEP\n")
    print("end", h, "pressure", turning, "forces along the rim", fixed)
    assert abs(turning / fixed - 1) < 5e-3


def test_pure_tension_and_negative_flag():
    mesh = make_c3d10_column(2, 2, 6, Lx=1.0, Ly=1.2, Lz=10.0)

    # 1. Exact pure uniaxial tension: uniform tensile traction (negative pressure P = -0.6 on zmax)
    #    with roller base (uz=0) + minimal 3-DOF rigid pins so sigma_zz = +0.6 everywhere, all other stress = 0.
    p_tens_lines = "".join(
        f"{em['eid']}, P{fi}, -0.6\n"
        for em in mesh["elem_meta"] for fi in em["z_top_faces"]
    )
    p_comp_lines = "".join(
        f"{em['eid']}, P{fi}, 0.6\n"
        for em in mesh["elem_meta"] for fi in em["z_top_faces"]
    )
    pin0 = mesh["nid"](0, 0, 0)
    pin1 = mesh["nid"](mesh["gx"] - 1, 0, 0)
    header_roller = (
        "*NODE\n" + mesh["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + f"*BOUNDARY\nZMIN, 3, 3, 0.\n{pin0}, 1, 2, 0.\n{pin1}, 2, 2, 0.\n"
    )
    deck_pure_tens = header_roller + "*STEP\n*BUCKLE\n3\n*DLOAD\n" + p_tens_lines + "*NODE FILE\nU\n*END STEP\n"
    deck_pure_comp = header_roller + "*STEP\n*BUCKLE\n3\n*DLOAD\n" + p_comp_lines + "*NODE FILE\nU\n*END STEP\n"

    # Pure tension without --buckle-negative -> fast exit with pure_tension=True, 0 modes
    r_t, _, res_t = run_fastsolve(deck_pure_tens, "--tol", "1e-8", "--buckle-tol", "1e-8")
    assert r_t.returncode == 0, r_t.stderr
    assert res_t["pure_tension"] is True
    assert res_t["n_modes"] == 0
    assert res_t["buckling_factors"] == []

    # Pure tension WITH --buckle-negative -> exact negative of compressive factors
    r_c, _, res_c = run_fastsolve(deck_pure_comp, "--tol", "1e-8", "--buckle-tol", "1e-8")
    r_n, _, res_n = run_fastsolve(deck_pure_tens, "--tol", "1e-8", "--buckle-tol", "1e-8", "--buckle-negative")
    assert r_c.returncode == 0 and r_n.returncode == 0
    assert res_n["pure_tension"] is False
    assert len(res_n["buckling_factors"]) == 3
    for k in range(3):
        rel = abs(res_n["buckling_factors"][k] + res_c["buckling_factors"][k]) / abs(res_c["buckling_factors"][k])
        assert rel <= 1e-6, f"negative mode {k + 1}: {res_n['buckling_factors'][k]} vs -{res_c['buckling_factors'][k]}"

    # 2. Clamped column under positive/negative CLOAD with --buckle-negative: reversal symmetry
    deck_comp = build_basic_column_deck(mesh, total_fz=-0.8, nev=3, with_stress=False)
    deck_tens = build_basic_column_deck(mesh, total_fz=+0.8, nev=3, with_stress=False)
    r_cc, _, res_cc = run_fastsolve(deck_comp, "--tol", "1e-8", "--buckle-tol", "1e-8")
    r_tn, _, res_tn = run_fastsolve(deck_tens, "--tol", "1e-8", "--buckle-tol", "1e-8", "--buckle-negative")
    assert r_cc.returncode == 0 and r_tn.returncode == 0
    for k in range(3):
        rel = abs(res_tn["buckling_factors"][k] + res_cc["buckling_factors"][k]) / abs(res_cc["buckling_factors"][k])
        assert rel <= 1e-6, f"clamped negative mode {k + 1}: {res_tn['buckling_factors'][k]} vs -{res_cc['buckling_factors'][k]}"

    # Bending-induced mixed stress (cantilever with transverse tip load -> symmetric +-lambda pairs)
    n_top = len(mesh["zmax_nodes"])
    tip_fx = "".join(f"{n}, 1, {2.0 / n_top:.12g}\n" for n in mesh["zmax_nodes"])
    deck_bend = (
        "*NODE\n" + mesh["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
        + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"])
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nZMIN, 1, 3, 0.\n"
        + "*STEP\n*BUCKLE\n4\n"
        + "*CLOAD\n" + tip_fx
        + "*NODE FILE\nU\n*END STEP\n"
    )
    r_b, _, res_b = run_fastsolve(deck_bend, "--tol", "1e-8", "--buckle-tol", "1e-8", "--buckle-negative")
    assert r_b.returncode == 0, r_b.stderr
    facs = res_b["buckling_factors"]
    assert len(facs) == 4
    # By symmetry of rectangular section under pure x-bending, factors come in +- pairs
    pos = sorted([v for v in facs if v > 0])
    neg = sorted([-v for v in facs if v < 0])
    assert len(pos) == 2 and len(neg) == 2, f"expected symmetric +- pairs, got {facs}"
    for p, n in zip(pos, neg):
        assert abs(p - n) / p <= 1e-5, f"asymmetric bending pair: +{p} vs -{n}"
