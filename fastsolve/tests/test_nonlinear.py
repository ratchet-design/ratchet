"""Nonlinear solver infrastructure & CalculiX (ccx.exe) verification tests for fastsolve.

Run:
    python -m pytest -q fastsolve/tests/test_nonlinear.py
"""
import json
import math
import os
import re
import struct
import subprocess

import numpy as np
import pytest

import test_app_decks as decks
import test_modal
from test_modal import BUILD, EXE, fmt_ids, run_ccx_modal, run_fastsolve

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT_EXE = os.path.join(BUILD, "fastsolve_nl_tests.exe" if os.name == "nt" else "fastsolve_nl_tests")


def run_ccx(deck_text):
    _, frd, d = run_ccx_modal(deck_text)
    assert os.path.exists(frd), f"ccx wrote no {frd}"
    return frd, d


def make_c3d10_block(nx, ny, nz, Lx, Ly, Lz):
    """Build a structured hex mesh split into 5 C3D10 tets per hex (positive Jacobians).

    Returns: (nodes_str, elems_str, nid_fn, elem_meta_list)
    where elem_meta_list holds one dict per element: eid, ix, iy, iz, z_top_faces, x_end_faces.
    """
    m = test_modal.make_c3d10_block(nx, ny, nz, Lx, Ly, Lz)
    elem_meta = [{"eid": e, "ix": q // (ny * nz), "iy": q // nz % ny, "iz": q % nz, "z_top_faces": [], "x_end_faces": []}
                 for e in m["elem_ids"] for q in [(e - 1) // 5]]
    for side, key in (("zmax", "z_top_faces"), ("xmax", "x_end_faces")):
        for e, f in m["faces"][side]:
            elem_meta[e - 1][key].append(f)
    return m["nodes_str"], m["elems_str"], m["nid"], elem_meta


def test_cpp_unit_tests():
    """Run C++ unit tests: FD tangents (SVK, Neo-Hookean, follower P3/P4), coarse Galerkin + Amg::refresh, FGMRES/MINRES, forced cutback/rollback."""
    assert os.path.exists(UNIT_EXE), f"missing {UNIT_EXE}"
    r = subprocess.run([UNIT_EXE], capture_output=True, text=True)
    assert r.returncode == 0, f"C++ unit tests failed:\n{r.stdout}\n{r.stderr}"
    assert "ALL NONLINEAR UNIT TESTS PASSED." in r.stdout


@pytest.mark.parametrize("sign,label", [(1.0, "tension"), (-1.0, "compression")])
def test_ccx_uniaxial_finite_strain(sign, label):
    """Finite-strain uniaxial tension & compression on a C3D10 block (NLGEOM) vs CalculiX."""
    nodes, elems, nid, meta = make_c3d10_block(1, 1, 1, 1.0, 1.0, 1.0)
    gx = gy = gz = 3
    # Symmetry planes at x=0, y=0, z=0; prescribed z-displacement = +-0.15 (15% engineering strain) on z=1
    x0_nodes = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    y0_nodes = [nid(i, 0, k) for i in range(gx) for k in range(gz)]
    z0_nodes = [nid(i, j, 0) for i in range(gx) for j in range(gy)]
    z1_nodes = [nid(i, j, gz - 1) for i in range(gx) for j in range(gy)]
    uz = 0.15 * sign

    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=X0\n" + ", ".join(map(str, x0_nodes)) + "\n"
        + "*NSET, NSET=Y0\n" + ", ".join(map(str, y0_nodes)) + "\n"
        + "*NSET, NSET=Z0\n" + ", ".join(map(str, z0_nodes)) + "\n"
        + "*NSET, NSET=Z1\n" + ", ".join(map(str, z1_nodes)) + "\n"
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000.0, 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nX0, 1, 1\nY0, 2, 2\nZ0, 3, 3\n"
        + "*STEP, NLGEOM, INC=50\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n"
        + f"*BOUNDARY\nZ1, 3, 3, {uz}\n"
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd, _ = run_ccx(deck)
    r, _ = run_fastsolve(deck, "--tol", "1e-8", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["nonlinear"] is True
    assert j["u_err_rel"] < 1e-4, f"{label}: u_err_rel={j['u_err_rel']}"
    assert j["vm_peak_err_rel"] < 1e-4, f"{label}: vm_peak_err_rel={j['vm_peak_err_rel']}"
    # Verify genuine nonlinear Cauchy stress differs significantly (>10%) from linear E * eps = 150
    assert abs(j["vm_peak"] - 150.0) > 15.0, f"expected nonlinear stress far from 150, got {j['vm_peak']}"


def test_ccx_large_deflection_cantilever(monkeypatch):
    """Large-deflection 3D cantilever beam (C3D10, tip deflection > 25% of length) vs CalculiX."""
    L, W, H = 10.0, 1.0, 1.0
    nx, ny, nz = 8, 1, 1
    nodes, elems, nid, meta = make_c3d10_block(nx, ny, nz, L, W, H)
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    fix_nodes = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    # Apply vertical tip load on x = L face via *CLOAD on tip corner/midside nodes
    # Linear beam tip deflection: delta = F L^3 / (3 E I), I = W H^3 / 12 = 1/12.
    # For E = 1e4, F = 9.0 -> linear delta = 9 * 1000 / (3 * 1e4 / 12) = 3.6 (36% of L!).
    # Nonlinear NLGEOM foreshortening + stiffening reduces tip deflection to ~3.0 (still > 25% of L!).
    tip_nodes = [nid(gx - 1, j, k) for j in range(gy) for k in range(gz)]
    f_per_node = -9.0 / len(tip_nodes)
    cloads = "".join(f"{n}, 3, {f_per_node:.12g}\n" for n in tip_nodes)

    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=FIX\n" + ", ".join(map(str, fix_nodes)) + "\n"
        + "*MATERIAL, NAME=STEEL\n*ELASTIC\n10000.0, 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        + "*BOUNDARY\nFIX, 1, 3\n"
        + "*STEP, NLGEOM, INC=100\n*STATIC\n0.2, 1.0, 1e-5, 0.25\n"
        + "*CLOAD\n" + cloads
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd, _ = run_ccx(deck)
    r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["nonlinear"] is True
    # Tip deflection > 25% of beam length L=10 -> u_max > 2.5
    assert j["u_max"][0] > 2.5, f"expected large deflection > 2.5, got {j['u_max'][0]}"
    assert j["u_err_rel"] < 5e-4, f"cantilever u_err_rel={j['u_err_rel']}"
    assert j["vm_peak_err_rel"] < 5e-4, f"cantilever vm_peak_err_rel={j['vm_peak_err_rel']}"
    assert j["increments"] >= 4
    assert j["precond_builds"] == 1
    assert j["precond_refreshes"] >= 1, f"expected Amg::refresh() reuse across increments, got {j}"
    assert j["precond_rebuilds"] == 0

    # Also verify full multi-level FastGeo AMG + Amg::refresh() (bypassing small-mesh direct coarse shortcut)
    monkeypatch.setenv("FS_DIRECT_MAX", "30")
    monkeypatch.setenv("FS_NL_COARSE_FACTOR", "0")  # the exact coarse factor would take over from the AMG
    r2, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r2.returncode == 0, r2.stderr
    j2 = json.loads(r2.stdout)
    assert j2["u_err_rel"] < 5e-4 and j2["vm_peak_err_rel"] < 5e-4
    assert j2["precond_builds"] == 1 and j2["precond_refreshes"] >= 1 and j2["precond_rebuilds"] == 0


def test_ccx_multimaterial_and_prescribed_bc():
    """Two-material composite C3D10 bar (10x stiffness contrast) with non-zero *BOUNDARY vs CalculiX (linear & NLGEOM)."""
    nodes, elems, nid, meta = make_c3d10_block(4, 1, 1, 4.0, 1.0, 1.0)
    gx, gy, gz = 9, 3, 3
    e_left = [m["eid"] for m in meta if m["ix"] < 2]
    e_right = [m["eid"] for m in meta if m["ix"] >= 2]
    x0_nodes = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    x1_nodes = [nid(gx - 1, j, k) for j in range(gy) for k in range(gz)]

    for nlgeom in (False, True):
        step_hdr = "*STEP, NLGEOM, INC=50\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n" if nlgeom else "*STEP\n*STATIC\n"
        ux = 0.25 if nlgeom else 0.02
        deck = (
            "*NODE\n" + nodes
            + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
            + "*ELSET, ELSET=ELEFT\n" + ", ".join(map(str, e_left)) + "\n"
            + "*ELSET, ELSET=ERIGHT\n" + ", ".join(map(str, e_right)) + "\n"
            + "*NSET, NSET=X0\n" + ", ".join(map(str, x0_nodes)) + "\n"
            + "*NSET, NSET=X1\n" + ", ".join(map(str, x1_nodes)) + "\n"
            + "*MATERIAL, NAME=SOFT\n*ELASTIC\n1000.0, 0.3\n"
            + "*MATERIAL, NAME=STIFF\n*ELASTIC\n10000.0, 0.25\n"
            + "*SOLID SECTION, ELSET=ELEFT, MATERIAL=SOFT\n"
            + "*SOLID SECTION, ELSET=ERIGHT, MATERIAL=STIFF\n"
            + "*BOUNDARY\nX0, 1, 3\n"
            + step_hdr
            + f"*BOUNDARY\nX1, 1, 1, {ux}\n"
            + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
        )
        frd, _ = run_ccx(deck)
        r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
        assert r.returncode == 0, r.stderr
        j = json.loads(r.stdout)
        assert j["u_err_rel"] < 5e-4, f"nlgeom={nlgeom}: u_err_rel={j['u_err_rel']}"
        assert j["vm_peak_err_rel"] < 5e-4, f"nlgeom={nlgeom}: vm_peak_err_rel={j['vm_peak_err_rel']}"


def _banded_bar(soft, held_by_soft=True):
    """A bent bar of stiff blocks between bands `soft` times softer; or stiff all along with soft pads on top."""
    n = 14
    nodes, elems, nid, meta = make_c3d10_block(n, 2, 2, 28.0, 2.0, 2.0)
    pad = [m["eid"] for m in meta if (m["ix"] // 2 % 2 == 1 if held_by_soft else m["iz"] == 1)]
    rest = sorted({m["eid"] for m in meta} - set(pad))
    ids = lambda v: "".join(", ".join(map(str, v[i:i + 12])) + "\n" for i in range(0, len(v), 12))
    ends = [[nid(i, j, k) for j in range(5) for k in range(5)] for i in (0, 2 * n)]
    return ("*NODE\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems + "*ELSET, ELSET=SOFT\n" + ids(pad) + "*ELSET, ELSET=STIFF\n" + ids(rest)
            + "*NSET, NSET=X0\n" + ids(ends[0]) + "*NSET, NSET=X1\n" + ids(ends[1])
            + f"*MATERIAL, NAME=A\n*ELASTIC\n{2e5 / soft:.8g}, 0.3\n*MATERIAL, NAME=B\n*ELASTIC\n2e5, 0.3\n"
            + "*SOLID SECTION, ELSET=SOFT, MATERIAL=A\n*SOLID SECTION, ELSET=STIFF, MATERIAL=B\n*BOUNDARY\nX0, 1, 3\n"
            + "*STEP\n*STATIC\n*CLOAD\nX1, 3, -1e-3\n*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")


def test_stiff_blocks_between_soft_bands(tmp_path, monkeypatch):
    """Single precision loses the forces of a stiff block that moves as a whole: the iterations must not grow with the contrast."""
    monkeypatch.setenv("FS_NL_TRACE", "1")
    def run(deck, *args):
        r, _ = run_fastsolve(deck, "--write-u", str(tmp_path / "u.bin"), *args)
        assert r.returncode == 0, r.stderr
        return np.fromfile(tmp_path / "u.bin"), sum(json.loads(r.stdout)["iters_per_step"]), r.stderr
    mild = run(_banded_bar(1e2))[1]
    u, its, said = run(_banded_bar(1e6))
    assert "[C] coarse factor:" in said and its <= 1.5 * mild + 5, (mild, its)
    # The factor of the whole part instead, in double precision: so has its matrix to be
    monkeypatch.setenv("FS_NL_SOFT_RATIO", "1e30")
    monkeypatch.setenv("FS_NL_DIRECT", "2")
    monkeypatch.setenv("FS_NL_DIRECT_AT", "0")
    v, _, said = run(_banded_bar(1e6), "--tol", "1e-8")
    assert "in double precision" in said and "not positive definite" not in said, said
    assert np.abs(u - v).max() < 5e-4 * np.abs(v).max()
    monkeypatch.undo()
    monkeypatch.setenv("FS_NL_TRACE", "1")
    assert "[C] coarse factor:" not in run(_banded_bar(1e6, held_by_soft=False))[2]


def test_ccx_dload_follower_pressure_and_gravity():
    """Follower face pressure (*DLOAD P1..P4) + gravity (GRAV + *DENSITY) on a C3D10 cantilever under NLGEOM vs CalculiX."""
    L, W, H = 6.0, 1.0, 1.0
    nx, ny, nz = 4, 1, 1
    nodes, elems, nid, meta = make_c3d10_block(nx, ny, nz, L, W, H)
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    fix_nodes = [nid(0, j, k) for j in range(gy) for k in range(gz)]

    # Top face (z = H) pressure P > 0 pushes inward (-z), creating large follower-load bending + gravity in -z
    dload_rows = []
    for m in meta:
        for fi in m["z_top_faces"]:
            dload_rows.append(f"{m['eid']}, P{fi}, 3.0\n")
    dload_rows.append("EALL, GRAV, 9.81, 0.0, 0.0, -1.0\n")

    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=FIX\n" + ", ".join(map(str, fix_nodes)) + "\n"
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n5000.0, 0.3\n*DENSITY\n0.2\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nFIX, 1, 3\n"
        + "*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.0, 1e-5, 0.5\n"
        + "*DLOAD\n" + "".join(dload_rows)
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd, _ = run_ccx(deck)
    r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["nonlinear"] is True
    assert j["u_max"][0] > 0.5, f"expected noticeable bending deflection, got {j['u_max'][0]}"
    assert j["u_err_rel"] < 5e-4, f"dload u_err_rel={j['u_err_rel']}"
    assert j["vm_peak_err_rel"] < 5e-4, f"dload vm_peak_err_rel={j['vm_peak_err_rel']}"


def test_ccx_cli_forced_cutback_large_step():
    """Severe NLGEOM cantilever with dt0 = 1.0 triggers automatic cutback & rollback, yet matches CalculiX."""
    L, W, H = 10.0, 1.0, 1.0
    nx, ny, nz = 6, 1, 1
    nodes, elems, nid, _ = make_c3d10_block(nx, ny, nz, L, W, H)
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    fix_nodes = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    tip_nodes = [nid(gx - 1, j, k) for j in range(gy) for k in range(gz)]
    # Severe tip load (>80% tip deflection; Crisfield line search handles -20 in 1 inc) with dt0 = 1.0 forces cutback
    f_per_node = -60.0 / len(tip_nodes)
    cloads = "".join(f"{n}, 3, {f_per_node:.12g}\n" for n in tip_nodes)

    deck_ccx = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=FIX\n" + ", ".join(map(str, fix_nodes)) + "\n"
        + "*MATERIAL, NAME=STEEL\n*ELASTIC\n10000.0, 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        + "*BOUNDARY\nFIX, 1, 3\n"
        + "*STEP, NLGEOM, INC=100\n*STATIC\n0.1, 1.0, 1e-5, 0.2\n"
        + "*CLOAD\n" + cloads
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    deck_fs = deck_ccx.replace("0.1, 1.0, 1e-5, 0.2", "1.0, 1.0, 1e-5, 1.0")
    frd, _ = run_ccx(deck_ccx)
    r, _ = run_fastsolve(deck_fs, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["cutbacks"] >= 1, f"expected cutback on aggressive dt0=1.0, got {j}"
    assert j["u_max"][0] > 4.0, f"expected massive tip deflection > 4.0, got {j['u_max'][0]}"
    assert j["u_err_rel"] < 5e-4, f"cutback cantilever u_err_rel={j['u_err_rel']}"
    assert j["vm_peak_err_rel"] < 5e-4, f"cutback cantilever vm_peak_err_rel={j['vm_peak_err_rel']}"


def test_ccx_neohookean_hyperelastic():
    """Compressible Neo-Hookean (*HYPERELASTIC, NEO HOOKE) large stretch (30%) vs CalculiX."""
    nodes, elems, nid, meta = make_c3d10_block(1, 1, 1, 1.0, 1.0, 1.0)
    gx = gy = gz = 3
    x0_nodes = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    y0_nodes = [nid(i, 0, k) for i in range(gx) for k in range(gz)]
    z0_nodes = [nid(i, j, 0) for i in range(gx) for j in range(gy)]
    z1_nodes = [nid(i, j, gz - 1) for i in range(gx) for j in range(gy)]

    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=X0\n" + ", ".join(map(str, x0_nodes)) + "\n"
        + "*NSET, NSET=Y0\n" + ", ".join(map(str, y0_nodes)) + "\n"
        + "*NSET, NSET=Z0\n" + ", ".join(map(str, z0_nodes)) + "\n"
        + "*NSET, NSET=Z1\n" + ", ".join(map(str, z1_nodes)) + "\n"
        + "*MATERIAL, NAME=RUBBER\n*HYPERELASTIC, NEO HOOKE\n10.0, 0.02\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=RUBBER\n"
        + "*BOUNDARY\nX0, 1, 1\nY0, 2, 2\nZ0, 3, 3\n"
        + "*STEP, NLGEOM, INC=50\n*STATIC\n0.25, 1.0, 1e-5, 0.5\n"
        + "*BOUNDARY\nZ1, 3, 3, 0.30\n"
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd, _ = run_ccx(deck)
    r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["nonlinear"] is True
    assert j["u_err_rel"] < 5e-4, f"neo-hookean u_err_rel={j['u_err_rel']}"
    assert j["vm_peak_err_rel"] < 5e-4, f"neo-hookean vm_peak_err_rel={j['vm_peak_err_rel']}"


@pytest.mark.parametrize("law,n", [("NEO HOOKE\n10., 0.02", 3), ("YEOH\n10., -0.5, 0.1, 0.02, 0.05, 0.05", 3), ("OGDEN\n20., 3., 0.02", 1), ("MOONEY-RIVLIN\n6., 4., 0.0002", 3)])
def test_ccx_rubber_grows_with_heat(law, n):
    """Rubber that is pulled and heated. n = 3: on a layer of an elastic material that grows too, held at its foot, hotter at the
    foot than at the top; nearly incompressible or n = 1: the same everywhere, where the plain elements of ccx do not lock."""
    even = n == 1 or "0.0002" in law
    nodes, elems, nid, meta = make_c3d10_block(n, n, n, 1.0, 1.0, 1.0)
    g = range(2 * n + 1)
    face = lambda on: fmt_ids([nid(i, j, k) for i in g for j in g for k in g if on(i, j, k)])
    soft = [e["eid"] for e in meta if e["iz"] == 0 and not even]
    deck = (
        f"*NODE, NSET=NALL\n{nodes}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{elems}*ELSET, ELSET=RUB\n{fmt_ids([e['eid'] for e in meta if e['eid'] not in soft])}"
        + (f"*ELSET, ELSET=SOFT\n{fmt_ids(soft)}" if soft else "")
        + f"*NSET, NSET=X0\n{face(lambda i, j, k: i == 0)}*NSET, NSET=Y0\n{face(lambda i, j, k: j == 0)}"
        f"*NSET, NSET=Z0\n{face(lambda i, j, k: k == 0)}*NSET, NSET=Z1\n{face(lambda i, j, k: k == 2 * n)}"
        f"*MATERIAL, NAME=R\n*HYPERELASTIC, {law}\n*EXPANSION, ZERO=20.\n6e-4\n*SOLID SECTION, ELSET=RUB, MATERIAL=R\n"
        + ("*MATERIAL, NAME=S\n*ELASTIC\n200., 0.3\n*EXPANSION, ZERO=20.\n1e-4\n*SOLID SECTION, ELSET=SOFT, MATERIAL=S\n" if soft else "")
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.\n*BOUNDARY\n" + ("X0, 1, 1\nY0, 2, 2\nZ0, 3, 3\n" if even else "Z0, 1, 3\n")
        + "*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.0, 1e-5, 0.25\n*BOUNDARY\nZ1, 3, 3, 0.25\n*TEMPERATURE\nNALL, 120.\n" + ("" if even else "Z1, 70.\n")
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")
    frd, _ = run_ccx(deck)
    r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["u_err_rel"] < 1e-3 and j["vm_peak_err_rel"] < 1e-3


@pytest.mark.parametrize("held", [False, True])
def test_ccx_force_on_a_rigid_face_that_turns(held):
    """Forces that keep their direction pull nodes of a rigid face, whose lever changes as it turns; the second step takes other
    ones. held: the reference node stays and the face turns about one axis, as in a bore on a pin."""
    n = 4
    nodes, elems, nid, _ = make_c3d10_block(n, 1, 1, 10.0, 1.0, 1.0)
    face = lambda i: fmt_ids([nid(i, j, k) for j in range(3) for k in range(3)])
    a, b = nid(2 * n, 2, 2), nid(2 * n, 0, 1)
    step = lambda load: f"*STEP, NLGEOM, INC=100\n*STATIC\n0.2, 1.0, 1e-5, 0.2\n*CLOAD{load}*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    f = 300.0 if held else 4.0
    deck = (
        f"*NODE\n{nodes}9001, 10., 0.3, 0.6\n9002, 10., 0.3, 0.6\n*ELEMENT, TYPE=C3D10, ELSET=EALL\n{elems}*NSET, NSET=X0\n{face(0)}*NSET, NSET=X1\n{face(2 * n)}"
        "*RIGID BODY, NSET=X1, REF NODE=9001, ROT NODE=9002\n*MATERIAL, NAME=S\n*ELASTIC\n10000., 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=S\n"
        "*BOUNDARY\nX0, 1, 3\n" + ("9001, 1, 3\n9002, 1, 2\n" if held else "")
        + step(f"\n{a}, 1, {-f}\n{a}, 2, {f}\n") + step(f", OP=NEW\n{a}, 1, {-f}\n{b}, 2, {2 * f}\n{b}, 3, {f}\n"))
    # As ccx stops by itself, its held face is 0.1 % off; with this it comes to ours
    frd, _ = run_ccx(deck.replace("*STATIC", "*CONTROLS, PARAMETERS=FIELD\n1e-4, 1e-3\n*STATIC"))
    r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["u_err_rel"] < 1e-3 and j["vm_peak_err_rel"] < 1e-3


@pytest.mark.parametrize("nlgeom", [False, True], ids=["small_strain", "nlgeom"])
def test_ccx_j2_plastic_cyclic_amplitude(nlgeom):
    """Cyclic tension -> unloading -> reverse compression -> reload with *PLASTIC + *AMPLITUDE vs CalculiX."""
    nodes, elems, nid, _ = make_c3d10_block(1, 1, 1, 1.0, 1.0, 1.0)
    gx = gy = gz = 3
    x0_nodes = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    y0_nodes = [nid(i, 0, k) for i in range(gx) for k in range(gz)]
    z0_nodes = [nid(i, j, 0) for i in range(gx) for j in range(gy)]
    z1_nodes = [nid(i, j, gz - 1) for i in range(gx) for j in range(gy)]

    # Multi-pair *AMPLITUDE: tension to +0.08 -> unload to 0 -> reverse compress to -0.06 -> partial unload to -0.01
    step_hdr = "*STEP, NLGEOM, INC=100\n" if nlgeom else "*STEP, INC=100\n"
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=X0\n" + ", ".join(map(str, x0_nodes)) + "\n"
        + "*NSET, NSET=Y0\n" + ", ".join(map(str, y0_nodes)) + "\n"
        + "*NSET, NSET=Z0\n" + ", ".join(map(str, z0_nodes)) + "\n"
        + "*NSET, NSET=Z1\n" + ", ".join(map(str, z1_nodes)) + "\n"
        + "*AMPLITUDE, NAME=CYC\n"
        + "0.0, 0.0, 0.3, 1.0, 0.5, 0.0, 0.8, -0.75\n"
        + "1.0, -0.125\n"
        + "*MATERIAL, NAME=STEEL\n"
        + "*ELASTIC\n200000.0, 0.3\n"
        + "*PLASTIC\n250.0, 0.0\n400.0, 0.05\n450.0, 0.12\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        + "*BOUNDARY\nX0, 1, 1\nY0, 2, 2\nZ0, 3, 3\n"
        + step_hdr
        + "*STATIC\n0.05, 1.0, 1e-5, 0.05\n"
        + "*BOUNDARY, AMPLITUDE=CYC\nZ1, 3, 3, 0.08\n"
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd, _ = run_ccx(deck)
    r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["nonlinear"] is True
    assert j["u_err_rel"] < 5e-4, f"nlgeom={nlgeom}: u_err_rel={j['u_err_rel']}"
    assert j["vm_peak_err_rel"] < 5e-4, f"nlgeom={nlgeom}: vm_peak_err_rel={j['vm_peak_err_rel']}"


def test_repeated_load_follows_the_strain(monkeypatch):
    """A twisted and bent bar that yields. A load that comes again is solved with returns that follow the strain through the increment:
    closer to the answer of short increments. A load that comes once, or two loads one after the other, are solved as before."""
    nodes, elems, nid, _ = make_c3d10_block(4, 1, 1, 6.0, 1.0, 1.0)
    root, tip = ([nid(i, j, k) for j in range(3) for k in range(3)] for i in (0, 8))
    head = (f"*NODE\n{nodes}9001, 6., 0.5, 0.5\n9002, 6., 0.5, 0.5\n*ELEMENT, TYPE=C3D10, ELSET=EALL\n{elems}*NSET, NSET=FIX\n{fmt_ids(root)}"
            f"*NSET, NSET=TIP\n{fmt_ids(tip)}*RIGID BODY, NSET=TIP, REF NODE=9001, ROT NODE=9002\n*MATERIAL, NAME=AL\n*ELASTIC\n70000., 0.33\n"
            "*PLASTIC\n200., 0.\n280., 0.02\n320., 0.1\n*SOLID SECTION, ELSET=EALL, MATERIAL=AL\n*BOUNDARY\nFIX, 1, 3\n")

    def solve(loads, length, path=None, table=""):
        steps = "".join(f"*STEP, INC=1000\n*STATIC{length}\n*CLOAD{', AMPLITUDE=A' if table else ''}\n9001, 3, {8 * bend}\n9002, 1, {40 * twist}\n"
                        "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n" for bend, twist in loads)
        monkeypatch.delenv("FS_NL_PATH", raising=False)
        if path is not None: monkeypatch.setenv("FS_NL_PATH", path)
        r, d = run_fastsolve(head + table + steps, "--tol", "1e-7", "--write-u", "@/u.bin")
        assert r.returncode == 0, r.stderr
        return np.fromfile(os.path.join(d, "u.bin"))

    app = "\n0.1, 1., 1e-5, 0.5"
    off = lambda u, v: np.abs(u - v).max() / np.abs(v).max()
    again = [(1, 0.2), (0.2, -1), (1, 0.2), (0.2, -1), (1, 0.2)]
    exact = solve(again, ", DIRECT\n0.005, 1.", "0")
    one, followed = off(solve(again, app, "0"), exact), off(solve(again, app), exact)
    assert followed < 0.4 * one, (one, followed)
    table = "*AMPLITUDE, NAME=A\n0., 0., 0.4, 1., 0.7, -1., 1., 1.\n"
    assert off(solve([(1, 1)], app, None, table), solve([(1, 1)], app, "1", table)) == 0.0
    for once in ([(1, 0.2), (0, 0)], [(1, 0), (1, 1), (0, 1), (0, 0)]):
        assert off(solve(once, app), solve(once, app, "0")) == 0.0


def test_ccx_j2_plastic_multistep_bending_hysteresis():
    """Elastoplastic cantilever bending: Step 1 plastic load + Step 2 unload (residual stress) + TIME=TOTAL TIME *AMPLITUDE vs CalculiX."""
    L, W, H = 6.0, 1.0, 1.0
    nx, ny, nz = 4, 1, 1
    nodes, elems, nid, _ = make_c3d10_block(nx, ny, nz, L, W, H)
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    fix_nodes = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    tip_nodes = [nid(gx - 1, j, k) for j in range(gy) for k in range(gz)]
    f_per_node = -12.0 / len(tip_nodes)
    cloads = "".join(f"{n}, 3, {f_per_node:.12g}\n" for n in tip_nodes)

    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=FIX\n" + ", ".join(map(str, fix_nodes)) + "\n"
        + "*AMPLITUDE, NAME=TOT_CYC, TIME=TOTAL TIME\n"
        + "0.0, 0.0, 1.0, 1.0, 2.0, 0.0\n"
        + "*MATERIAL, NAME=AL\n"
        + "*ELASTIC\n70000.0, 0.33\n"
        + "*PLASTIC\n200.0, 0.0\n280.0, 0.02\n320.0, 0.10\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=AL\n"
        + "*BOUNDARY\nFIX, 1, 3\n"
        + "*STEP, NLGEOM, INC=100\n"
        + "*STATIC, DIRECT\n0.1, 1.0\n"
        + "*CLOAD, AMPLITUDE=TOT_CYC\n" + cloads
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
        + "*STEP, NLGEOM, INC=100\n"
        + "*STATIC, DIRECT\n0.2, 1.0\n"
        + "*CLOAD, AMPLITUDE=TOT_CYC\n" + cloads
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd, _ = run_ccx(deck)
    r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["nonlinear"] is True
    assert j["n_steps"] == 2
    # Permanent plastic set & residual stress after full unloading in step 2!
    assert j["u_max"][1] > 1e-3, f"expected permanent plastic deflection after unloading, got {j['u_max']}"
    assert j["vm_peak_per_step"][1] > 1.0, f"expected non-zero residual stress after unloading, got {j['vm_peak_per_step']}"
    assert j["u_err_rel"] < 5e-4, f"bending hysteresis u_err_rel={j['u_err_rel_per_step']}"
    assert j["vm_peak_err_rel"] < 1e-3, f"bending hysteresis vm_peak_err_rel={j['vm_peak_err_rel_per_step']}"


def test_ccx_amplitude_dload_pressure():
    """*DLOAD pressure driven by *AMPLITUDE (TIME=STEP TIME) under NLGEOM vs CalculiX."""
    L, W, H = 4.0, 1.0, 1.0
    nx, ny, nz = 3, 1, 1
    nodes, elems, nid, meta = make_c3d10_block(nx, ny, nz, L, W, H)
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    fix_nodes = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    dload_rows = [f"{m['eid']}, P{fi}, 10.0\n" for m in meta for fi in m["z_top_faces"]]
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=FIX\n" + ", ".join(map(str, fix_nodes)) + "\n"
        + "*AMPLITUDE, NAME=RAMP_HALF\n"
        + "0.0, 0.0, 0.5, 0.8, 1.0, 0.4\n"
        + "*MATERIAL, NAME=MAT\n*ELASTIC\n5000.0, 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        + "*BOUNDARY\nFIX, 1, 3\n"
        + "*STEP, NLGEOM, INC=50\n*STATIC\n0.25, 1.0, 1e-5, 0.5\n"
        + "*DLOAD, AMPLITUDE=RAMP_HALF\n" + "".join(dload_rows)
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd, _ = run_ccx(deck)
    r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["u_err_rel"] < 5e-4, f"dload amplitude u_err_rel={j['u_err_rel']}"
    assert j["vm_peak_err_rel"] < 5e-4, f"dload amplitude vm_peak_err_rel={j['vm_peak_err_rel']}"


def _make_two_tied_blocks(gap=0.0, nlgeom=False, slave_type="NODE", pos_tol=0.05, adjust=None, tip_load=-5.0, support_block2=False):
    """Build two non-matching C3D10 blocks: Block 1 (2x1x1 on x in [0,2]) tied to Block 2 (2x2x2 on x in [2+gap, 4+gap])."""
    n1, e1, nid1, m1 = make_c3d10_block(2, 1, 1, 2.0, 1.0, 1.0)
    b2 = test_modal.make_c3d10_block(2, 2, 2, 2.0, 1.0, 1.0, origin=(2.0 + gap, 0.0, 0.0), node_off=1000, elem_off=1000)
    nid2 = b2["nid"]

    smast = "".join(f"{m['eid']}, S{fi}\n" for m in m1 for fi in m["x_end_faces"])
    gy2, gz2 = 5, 5
    slav_nodes = [nid2(0, j, k) for j in range(gy2) for k in range(gz2)]
    fix_nodes = [nid1(0, j, k) for j in range(3) for k in range(3)]
    tip_nodes = [nid2(4, j, k) for j in range(gy2) for k in range(gz2)]

    if slave_type == "ELEMENT":
        surf_slave = "*SURFACE, NAME=SSLAV, TYPE=ELEMENT\n" + "".join(f"{e}, S{f}\n" for e, f in b2["faces"]["xmin"])
    else:
        surf_slave = "*NSET, NSET=NSLAV\n" + fmt_ids(slav_nodes) + "*SURFACE, NAME=SSLAV, TYPE=NODE\nNSLAV\n"

    tie_opts = "NAME=T1"
    if pos_tol is not None:
        tie_opts += f", POSITION TOLERANCE={pos_tol}"
    if adjust is not None:
        tie_opts += f", ADJUST={adjust}"

    bc_extra = ""
    if support_block2:
        # Clamp Block 2 at x = 4+gap so the untied case is a well-posed cantilever in its own right
        bc_extra = "".join(f"{n}, 1, 3\n" for n in tip_nodes)
        load_nodes = slav_nodes
    else:
        load_nodes = tip_nodes
    f_per = tip_load / len(load_nodes)
    step_hdr = "*STEP, NLGEOM, INC=50\n*STATIC\n0.5, 1.0, 1e-5, 0.5\n" if nlgeom else "*STEP\n*STATIC\n"

    return (
        "*NODE\n" + n1 + b2["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1 + b2["elems_str"]
        + "*NSET, NSET=FIX\n" + fmt_ids(fix_nodes)
        + "*SURFACE, NAME=SMAST, TYPE=ELEMENT\n" + smast
        + surf_slave
        + f"*TIE, {tie_opts}\nSSLAV, SMAST\n"
        + "*MATERIAL, NAME=M1\n*ELASTIC\n10000.0, 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*BOUNDARY\nFIX, 1, 3\n" + bc_extra
        + step_hdr
        + "*CLOAD\n" + "".join(f"{n}, 3, {f_per:.12g}\n" for n in load_nodes)
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )


@pytest.mark.parametrize("nlgeom,slave_type", [
    (False, "NODE"),
    (True, "NODE"),
    (True, "ELEMENT"),
])
def test_ccx_tie_nonmatching_blocks(nlgeom, slave_type, monkeypatch):
    """Non-matching tied C3D10 blocks (Block 2 floating, held solely by *TIE) vs CalculiX in linear & NLGEOM."""
    deck = _make_two_tied_blocks(gap=0.0, nlgeom=nlgeom, slave_type=slave_type, pos_tol=0.05, tip_load=-12.0 if nlgeom else -5.0)
    frd, _ = run_ccx(deck)
    r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["u_err_rel"] < 5e-4, f"tie nlgeom={nlgeom} {slave_type}: u_err_rel={j['u_err_rel']}"
    assert j["vm_peak_err_rel"] < 1e-3, f"tie nlgeom={nlgeom} {slave_type}: vm_peak_err_rel={j['vm_peak_err_rel']}"

    # Also verify BSR3 multi-level FastGeo coarse tie coupling path (bypassing direct coarse threshold)
    if nlgeom and slave_type == "NODE":
        monkeypatch.setenv("FS_DIRECT_MAX", "30")
        r2, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
        assert r2.returncode == 0, r2.stderr
        j2 = json.loads(r2.stdout)
        assert j2["u_err_rel"] < 5e-4 and j2["vm_peak_err_rel"] < 1e-3
        assert j2["precond_rebuilds"] == 0


def _held_by_equations(turns=True):
    """Two bonded blocks whose end face equations hold on average: against a shift, and against a turn as well with `turns`."""
    deck = _make_two_tied_blocks()
    face = [(nid + 1001, y / 4 - 0.5, z / 4 - 0.5) for y in range(5) for z in range(5) for nid in [(4 * 5 + y) * 5 + z]]
    rows = [[(n, k, 1.0) for n, _, _ in face] for k in (1, 2, 3)]
    for wx, wy, wz in ((1, 1, 1), (1, -1, 1), (1, 1, -1)) if turns else ():  # w . (r x u) = 0: the face does not turn about w on average
        rows.append([(n, k, c) for n, y, z in face for k, c in ((1, wy * z - wz * y), (2, -wx * z), (3, wx * y)) if c])
    eq = "".join(f"*EQUATION\n{len(r)}\n" + "".join(", ".join(f"{n}, {k}, {c:.12g}" for n, k, c in r[i:i + 4]) + "\n" for i in range(0, len(r), 4)) for r in rows)
    held = deck.replace("*BOUNDARY\nFIX, 1, 3\n", eq)
    assert held != deck
    return held[:held.index("*CLOAD\n")] + "*CLOAD\nFIX, 2, 0.3\nFIX, 3, -0.5\n*NODE FILE\nU\n*END STEP\n", rows


def test_a_free_turn_is_refused_also_when_the_load_does_not_turn_it():
    """A pull through the point the part can turn about does no work in the turn, so the displacement stays small: refused all the same."""
    for turns in (False, True):
        deck = _held_by_equations(turns)[0]
        pull = deck.replace("*CLOAD\nFIX, 2, 0.3\nFIX, 3, -0.5\n", "*CLOAD\nFIX, 1, -0.5\n")
        assert pull != deck
        r, _ = run_fastsolve(pull, "--tol", "1e-8")
        said = r.stdout + r.stderr
        assert (r.returncode == 0, "not held" in said) == (turns, not turns), said


@pytest.mark.parametrize("large", [False, True], ids=["linear", "nlgeom"])
def test_bonded_blocks_on_a_coupling_when_the_iteration_stalls(tmp_path, monkeypatch, large):
    """The iteration may stop far too early: equations over the held face (short and long ones) and a bond, solved with a factor instead."""
    held, rows = _held_by_equations()
    assert min(map(len, rows)) <= 40 < max(map(len, rows))
    if large: held = held.replace("*STEP\n", "*STEP, NLGEOM\n"); assert "NLGEOM" in held
    u = []
    for i, extra in enumerate(([], ["--maxiter", "3"])):
        r, _ = run_fastsolve(held, "--tol", "1e-8", "--write-u", str(tmp_path / f"u{i}.bin"), *extra)
        assert r.returncode == 0, r.stderr
        u.append(np.fromfile(tmp_path / f"u{i}.bin"))
    # With the factor for nothing, a linear solve is left at once for it
    monkeypatch.setenv("FS_NL_DIRECT_AT", "0")
    monkeypatch.setenv("FS_NL_TRACE", "1")
    r, _ = run_fastsolve(held, "--tol", "1e-8", "--write-u", str(tmp_path / "u2.bin"))
    assert r.returncode == 0, r.stderr
    assert large or "[D] left after" in r.stderr
    # What only the equations hold stands on springs in the factor, and those are taken out again: it is as good as an inverse
    steps = [int(k) for k in re.findall(r"again with the factor: kr=(\d+)", r.stderr)]
    assert large or (steps and max(steps) <= 6), r.stderr
    u.append(np.fromfile(tmp_path / "u2.bin"))
    for v in u[1:]:
        assert np.abs(u[0]).max() > 0 and np.abs(v - u[0]).max() < (1e-4 if large else 1e-5) * np.abs(u[0]).max()


@pytest.mark.parametrize("dt, span, load", [(1e-7, 2e-6, 60.0), (5e-7, 1.5e-5, 60.0)], ids=["short", "large"])
@pytest.mark.parametrize("law", ["*ELASTIC\n10000.0, 0.3\n", "*HYPERELASTIC, NEO HOOKE\n2.0, 0.05\n"], ids=["metal", "rubber"])
def test_glued_pair_moves_as_one_piece(law, dt, span, load):
    """A bar set in motion by a sudden load, and the same mesh cut in the middle and glued there. In the short time steps the inertia of the nodes at
    the glue is far more than their stiffness: glue that is stiff beside the material alone stays open. In the longer run the bar bends far."""
    if "HYPER" in law: dt, span, load = dt * 20, span * 20, load / 1200 # as much softer
    nodes, elems, nid, _ = make_c3d10_block(4, 1, 1, 4.0, 1.0, 1.0); at = {int(v[0]): v[1:] for v in (l.split(",") for l in nodes.splitlines())}
    cut = [nid(4, j, k) for j in range(3) for k in range(3)]; rows = [[int(x) for x in l.split(",")] for l in elems.splitlines()]
    right = [r for r in rows if sum(float(at[n][0]) for n in r[1:5]) > 8.0]; left = [r for r in rows if r not in right]; copy = {n: n + 5000 for n in cut}
    faces = [f"{r[0]}, S{s + 1}\n" for r in left for s, c in enumerate([(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]) if all(r[1 + i] in copy for i in c)]; assert len(faces) == 2
    glued = (nodes + "".join(f"{copy[n]}," + ",".join(at[n]) + "\n" for n in cut), "".join(", ".join(map(str, r)) + "\n" for r in left + [[r[0]] + [copy.get(n, n) for n in r[1:]] for r in right]),
             "*NSET, NSET=CUT\n" + fmt_ids(list(copy.values())) + "*SURFACE, NAME=SLAVE, TYPE=NODE\nCUT\n*SURFACE, NAME=MASTER, TYPE=ELEMENT\n" + "".join(faces) + "*TIE, NAME=GLUE, POSITION TOLERANCE=0.05\nSLAVE, MASTER\n")
    end, u = [nid(8, j, k) for j in range(3) for k in range(3)], []
    for n, e, tie in ((nodes, elems, ""), glued):
        r, tmp = run_fastsolve(f"*NODE\n{n}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{e}*NSET, NSET=FIX\n{fmt_ids([nid(0, j, k) for j in range(3) for k in range(3)])}{tie}*MATERIAL, NAME=M1\n{law}*DENSITY\n1e-9\n"
                               f"*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n*BOUNDARY\nFIX, 1, 3\n*STEP, NLGEOM, INC=100\n*DYNAMIC, DIRECT\n{dt:g}, {span:g}\n*CLOAD\n"
                               + "".join(f"{k}, 3, {-load / 9:.9g}\n" for k in end) + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n", "--write-u", "@/u.bin")
        assert r.returncode == 0, r.stderr[-500:]
        u.append(np.fromfile(os.path.join(tmp, "u.bin")).reshape(-1, 3)[-(len(at) + (9 if tie else 0)):])
    one, two = u[0], u[1]; top = abs(one).max(); gap = abs(two[len(at):] - two[[n - 1 for n in cut]]).max(); off = abs(two[:len(at)] - one).max(); print("largest move", top, "open", gap / top, "off", off / top)
    assert max(gap, off) < 1e-3 * top and (span < 5e-6 or "HYPER" in law and span < 1e-4 or top > 0.4)


def test_ccx_tie_position_tolerance_and_adjust():
    """Verify *TIE POSITION TOLERANCE filtering and ADJUST=YES (CalculiX default) vs ADJUST=NO."""
    # 1. Gap 0.02 within POSITION TOLERANCE=0.05, default ADJUST=YES -> matches CalculiX exact adjusted geometry
    deck_adj = _make_two_tied_blocks(gap=0.02, nlgeom=True, slave_type="NODE", pos_tol=0.05, tip_load=-5.0)
    frd, _ = run_ccx(deck_adj)
    r_adj, _ = run_fastsolve(deck_adj, "--tol", "1e-7", "--frd", frd)
    assert r_adj.returncode == 0, r_adj.stderr
    j_adj = json.loads(r_adj.stdout)
    assert j_adj["u_err_rel"] < 5e-4, f"tie gap=0.02 ADJUST=YES u_err_rel={j_adj['u_err_rel']}"
    assert j_adj["vm_peak_err_rel"] < 1e-3, f"tie gap=0.02 ADJUST=YES vm_peak_err_rel={j_adj['vm_peak_err_rel']}"

    # 2. ADJUST=NO keeps original unstretched elements -> measurably stiffer (~1.4% smaller tip deflection) than ADJUST=YES
    deck_noadj = _make_two_tied_blocks(gap=0.02, nlgeom=True, slave_type="NODE", pos_tol=0.05, adjust="NO", tip_load=-5.0)
    r_noadj, _ = run_fastsolve(deck_noadj, "--tol", "1e-7")
    assert r_noadj.returncode == 0, r_noadj.stderr
    j_noadj = json.loads(r_noadj.stdout)
    assert j_noadj["u_max"][0] < j_adj["u_max"][0] * 0.995, (
        f"expected ADJUST=NO ({j_noadj['u_max'][0]}) stiffer than ADJUST=YES ({j_adj['u_max'][0]})"
    )

    # 3. POSITION TOLERANCE=0.005 < gap=0.02 -> no nodes tied; supported Block 2 deflects very differently from tied case
    deck_untied = _make_two_tied_blocks(gap=0.02, nlgeom=False, slave_type="NODE", pos_tol=0.005, tip_load=-5.0, support_block2=True)
    deck_tied2 = _make_two_tied_blocks(gap=0.02, nlgeom=False, slave_type="NODE", pos_tol=0.05, tip_load=-5.0, support_block2=True)
    r_un, _ = run_fastsolve(deck_untied, "--tol", "1e-7")
    r_ti, _ = run_fastsolve(deck_tied2, "--tol", "1e-7")
    assert r_un.returncode == 0 and r_ti.returncode == 0, r_un.stderr + r_ti.stderr
    j_un, j_ti = json.loads(r_un.stdout), json.loads(r_ti.stdout)
    assert j_un["u_max"][0] > 2.0 * j_ti["u_max"][0], (
        f"expected untied block (tol<gap) much more compliant: untied={j_un['u_max'][0]} vs tied={j_ti['u_max'][0]}"
    )


def _make_two_contact_blocks(
    n1_div=(2, 2, 1),
    n2_div=(2, 2, 1),
    size1=(1.0, 1.0, 0.5),
    size2=(1.0, 1.0, 0.5),
    offset2=(0.0, 0.0),
    gap=0.0,
    contact_type="SURFACE TO SURFACE",
    slave_type="ELEMENT",
    po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD\n",
    small_sliding=False,
    adjust=None,
    nlgeom=True,
    load_mode="disp",
    uz_top=-0.02,
    ux_top=0.0,
    fz_total=-40.0,
    E1=10000.0,
    E2=10000.0,
    dt0=0.5,
):
    """Build two stacked C3D10 blocks in frictionless contact: Block 1 (master) fixed at z=0, Block 2 (slave) above."""
    nx1, ny1, nz1 = n1_div
    nx2, ny2, nz2 = n2_div
    Lx1, Ly1, Lz1 = size1
    Lx2, Ly2, Lz2 = size2
    ox2, oy2 = offset2
    n1, e1, nid1, m1 = make_c3d10_block(nx1, ny1, nz1, Lx1, Ly1, Lz1)
    b2 = test_modal.make_c3d10_block(nx2, ny2, nz2, Lx2, Ly2, Lz2, origin=(ox2, oy2, Lz1 + gap), node_off=5000, elem_off=5000)
    nid2 = b2["nid"]

    gx1, gy1, gz1 = 2 * nx1 + 1, 2 * ny1 + 1, 2 * nz1 + 1
    gx2, gy2, gz2 = 2 * nx2 + 1, 2 * ny2 + 1, 2 * nz2 + 1
    fix1_nodes = [nid1(i, j, 0) for i in range(gx1) for j in range(gy1)]
    slav_nodes = [nid2(i, j, 0) for i in range(gx2) for j in range(gy2)]
    top2_nodes = [nid2(i, j, gz2 - 1) for i in range(gx2) for j in range(gy2)]

    # Master surface: top z=Lz1 faces of Block 1
    smast = "".join(f"{m['eid']}, S{fi}\n" for m in m1 for fi in m["z_top_faces"])

    # Slave surface: bottom z=Lz1+gap faces (or nodes) of Block 2
    if slave_type == "ELEMENT":
        surf_slave = "*SURFACE, NAME=SSLAV, TYPE=ELEMENT\n" + "".join(f"{e}, S{f}\n" for e, f in b2["faces"]["zmin"])
    else:
        surf_slave = "*NSET, NSET=NSLAV\n" + fmt_ids(slav_nodes) + "*SURFACE, NAME=SSLAV, TYPE=NODE\nNSLAV\n"

    nset_extra = ""
    cp_opts = f"INTERACTION=SI1, TYPE={contact_type}"
    if small_sliding:
        cp_opts += ", SMALL SLIDING"
    if adjust is not None:
        if isinstance(adjust, str):
            nset_extra = f"*NSET, NSET={adjust}\n" + fmt_ids(slav_nodes)
        cp_opts += f", ADJUST={adjust}"

    step_hdr = (
        f"*STEP, NLGEOM, INC=50\n*STATIC\n{dt0}, 1.0, 1e-5, {dt0}\n"
        if nlgeom
        else f"*STEP, INC=50\n*STATIC\n{dt0}, 1.0, 1e-5, {dt0}\n"
    )

    if load_mode == "disp":
        # Prescribed displacement on top face of Block 2 (x, y, z) -> well-posed even when gap > 0
        bc_step = (
            "*BOUNDARY\n"
            + f"TOP2, 1, 1, {ux_top:.12g}\n"
            + "TOP2, 2, 2, 0.0\n"
            + f"TOP2, 3, 3, {uz_top:.12g}\n"
        )
        load_step = ""
        bc_model_extra = ""
    else:
        # Force-controlled compression: guide x/y on top face of Block 2 so rigid lateral/yaw modes are fixed
        # while vertical translation & tilt are held purely by contact!
        bc_model_extra = "TOP2, 1, 2\n"
        bc_step = ""
        f_per = fz_total / len(top2_nodes)
        load_step = "*CLOAD\n" + "".join(f"{n}, 3, {f_per:.12g}\n" for n in top2_nodes)

    mat_cards = (
        f"*MATERIAL, NAME=M1\n*ELASTIC\n{E1}, 0.3\n"
        f"*MATERIAL, NAME=M2\n*ELASTIC\n{E2}, 0.3\n"
        "*SOLID SECTION, ELSET=E1, MATERIAL=M1\n"
        "*SOLID SECTION, ELSET=E2, MATERIAL=M2\n"
    )

    return (
        "*NODE\n" + n1 + b2["nodes_str"]
        + "*ELEMENT, TYPE=C3D10, ELSET=E1\n" + e1
        + "*ELEMENT, TYPE=C3D10, ELSET=E2\n" + b2["elems_str"]
        + "*NSET, NSET=FIX1\n" + fmt_ids(fix1_nodes)
        + "*NSET, NSET=TOP2\n" + fmt_ids(top2_nodes)
        + nset_extra
        + "*SURFACE, NAME=SMAST, TYPE=ELEMENT\n" + smast
        + surf_slave
        + "*SURFACE INTERACTION, NAME=SI1\n" + po_card
        + f"*CONTACT PAIR, {cp_opts}\nSSLAV, SMAST\n"
        + mat_cards
        + "*BOUNDARY\nFIX1, 1, 3\n" + bc_model_extra
        + step_hdr
        + bc_step
        + load_step
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )


@pytest.mark.parametrize("name,kw,u_tol,vm_tol", [
    ("sts_linear_force", dict(
        contact_type="SURFACE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.0\n",
        nlgeom=False, load_mode="force", fz_total=-50.0, dt0=1.0,
    ), 2e-3, 5e-3),
    ("sts_hard_disp", dict(
        contact_type="SURFACE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD\n",
        nlgeom=True, load_mode="disp", uz_top=-0.02, dt0=0.5,
    ), 2e-3, 5e-3),
    ("sts_exp_disp", dict(
        contact_type="SURFACE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=EXPONENTIAL\n0.02, 50.0\n",
        gap=0.005, nlgeom=True, load_mode="disp", uz_top=-0.025, dt0=0.5,
    ), 5e-3, 1e-2),
    ("nts_linear_elem_force", dict(
        contact_type="NODE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.0\n",
        nlgeom=False, load_mode="force", fz_total=-50.0, dt0=1.0,
    ), 5e-3, 1.5e-2),
    ("nts_hard_elem_disp", dict(
        n1_div=(3, 3, 1), n2_div=(2, 2, 1),
        size1=(1.4, 1.4, 0.5), size2=(0.8, 0.8, 0.5), offset2=(0.3, 0.3),
        contact_type="NODE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD\n",
        nlgeom=True, load_mode="disp", uz_top=-0.02, dt0=0.5,
    ), 5e-3, 5e-3),
    ("nts_exp_elem_disp", dict(
        contact_type="NODE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=EXPONENTIAL\n0.02, 50.0\n",
        gap=0.005, nlgeom=True, load_mode="disp", uz_top=-0.025, dt0=0.5,
    ), 8e-3, 2e-2),
])
def test_ccx_contact_laws_sts_and_nts(name, kw, u_tol, vm_tol):
    """Frictionless STS and NTS contact (LINEAR, HARD, EXPONENTIAL) vs CalculiX."""
    deck = _make_two_contact_blocks(**kw)
    frd, _ = run_ccx(deck)
    r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
    assert r.returncode == 0, f"{name}: {r.stderr}"
    j = json.loads(r.stdout)
    assert j["nonlinear"] is True
    assert j["u_err_rel"] < u_tol, f"{name}: u_err_rel={j['u_err_rel']} (tol={u_tol})"
    assert j["vm_peak_err_rel"] < vm_tol, f"{name}: vm_peak_err_rel={j['vm_peak_err_rel']} (tol={vm_tol})"

    # Also verify TYPE=NODE slave surface reconstructs identical physical tributary areas as TYPE=ELEMENT
    if name == "nts_hard_elem_disp":
        kw_node = dict(kw, slave_type="NODE")
        deck_node = _make_two_contact_blocks(**kw_node)
        rn, _ = run_fastsolve(deck_node, "--tol", "1e-7", "--frd", frd)
        assert rn.returncode == 0, f"nts_hard_node_disp: {rn.stderr}"
        jn = json.loads(rn.stdout)
        assert jn["u_err_rel"] < u_tol and jn["vm_peak_err_rel"] < vm_tol
        assert abs(jn["vm_peak"] - j["vm_peak"]) / j["vm_peak"] < 1e-6


def test_ccx_contact_gap_closing_and_adjust():
    """Initial gap closing mid-step + ADJUST=<tol> and ADJUST=<nset> parity vs CalculiX."""
    # 1. Gap=0.02 closes under uz=-0.045 (no adjust)
    deck_gap = _make_two_contact_blocks(
        gap=0.02, contact_type="SURFACE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n80000.0\n",
        nlgeom=True, load_mode="disp", uz_top=-0.045, dt0=0.5,
    )
    frd_gap, _ = run_ccx(deck_gap)
    r_gap, _ = run_fastsolve(deck_gap, "--tol", "1e-7", "--frd", frd_gap)
    assert r_gap.returncode == 0, r_gap.stderr
    j_gap = json.loads(r_gap.stdout)
    assert j_gap["u_err_rel"] < 3e-3, f"gap close u_err_rel={j_gap['u_err_rel']}"
    assert j_gap["vm_peak_err_rel"] < 6e-3, f"gap close vm_peak_err_rel={j_gap['vm_peak_err_rel']}"

    # 2. ADJUST=0.03 closes gap=0.02 in reference configuration before solve -> matches CalculiX
    deck_adj_tol = _make_two_contact_blocks(
        gap=0.02, adjust=0.03, contact_type="SURFACE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD\n",
        nlgeom=True, load_mode="disp", uz_top=-0.02, dt0=0.5,
    )
    frd_adj, _ = run_ccx(deck_adj_tol)
    r_adj, _ = run_fastsolve(deck_adj_tol, "--tol", "1e-7", "--frd", frd_adj)
    assert r_adj.returncode == 0, r_adj.stderr
    j_adj = json.loads(r_adj.stdout)
    assert j_adj["u_err_rel"] < 3e-3, f"ADJUST=tol u_err_rel={j_adj['u_err_rel']}"
    assert j_adj["vm_peak_err_rel"] < 6e-3, f"ADJUST=tol vm_peak_err_rel={j_adj['vm_peak_err_rel']}"

    # 3. ADJUST=<nset> produces identical result to ADJUST=0.03
    deck_adj_nset = _make_two_contact_blocks(
        gap=0.02, adjust="NADJ", contact_type="SURFACE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD\n",
        nlgeom=True, load_mode="disp", uz_top=-0.02, dt0=0.5,
    )
    r_nset, _ = run_fastsolve(deck_adj_nset, "--tol", "1e-7", "--frd", frd_adj)
    assert r_nset.returncode == 0, r_nset.stderr
    j_nset = json.loads(r_nset.stdout)
    assert j_nset["u_err_rel"] < 3e-3, f"ADJUST=nset u_err_rel={j_nset['u_err_rel']}"
    assert j_nset["vm_peak_err_rel"] < 6e-3, f"ADJUST=nset vm_peak_err_rel={j_nset['vm_peak_err_rel']}"


def test_ccx_contact_sliding_indentation_and_small_sliding(monkeypatch):
    """Smaller upper punch indenting & sliding across a wider non-matching master block (finite vs SMALL SLIDING) + BSR3 AMG."""
    # Note: CalculiX lags STS mortar pairing by one increment (O(dt0)), so dt0=0.05 brings ccx onto exact finite-sliding equilibrium.
    kw = dict(
        n1_div=(3, 2, 1), n2_div=(2, 2, 1),
        size1=(1.5, 1.0, 0.5), size2=(0.6, 0.6, 0.4),
        offset2=(0.25, 0.2), gap=0.0,
        contact_type="SURFACE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD\n",
        nlgeom=True, load_mode="disp", uz_top=-0.025, ux_top=0.20, dt0=0.05,
    )
    deck_fin = _make_two_contact_blocks(small_sliding=False, **kw)
    frd_fin, _ = run_ccx(deck_fin)
    r_fin, _ = run_fastsolve(deck_fin, "--tol", "1e-7", "--frd", frd_fin)
    assert r_fin.returncode == 0, r_fin.stderr
    j_fin = json.loads(r_fin.stdout)
    assert j_fin["u_err_rel"] < 5e-3, f"finite sliding indent u_err_rel={j_fin['u_err_rel']}"
    assert j_fin["vm_peak_err_rel"] < 1.5e-2, f"finite sliding indent vm_peak_err_rel={j_fin['vm_peak_err_rel']}"

    # Verify SMALL SLIDING on small-strain NTS vs CalculiX (ccx ignores SMALL SLIDING on STS)
    deck_nts_sm = _make_two_contact_blocks(
        n1_div=(3, 2, 1), n2_div=(2, 2, 1),
        size1=(1.5, 1.0, 0.5), size2=(0.6, 0.6, 0.4),
        offset2=(0.25, 0.2), gap=0.0,
        contact_type="NODE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n80000.0\n",
        small_sliding=True, nlgeom=False, load_mode="disp", uz_top=-0.002, ux_top=0.005, dt0=0.5,
    )
    frd_sm, _ = run_ccx(deck_nts_sm)
    r_sm, _ = run_fastsolve(deck_nts_sm, "--tol", "1e-7", "--frd", frd_sm)
    assert r_sm.returncode == 0, r_sm.stderr
    j_sm = json.loads(r_sm.stdout)
    assert j_sm["u_err_rel"] < 5e-3, f"NTS small sliding u_err_rel={j_sm['u_err_rel']}"
    assert j_sm["vm_peak_err_rel"] < 1e-2, f"NTS small sliding vm_peak_err_rel={j_sm['vm_peak_err_rel']}"

    # Verify STS SMALL SLIDING freezes reference contact kinematics (distinct from finite sliding at large ux=0.20)
    deck_sts_sm = _make_two_contact_blocks(small_sliding=True, **kw)
    r_sts_sm, _ = run_fastsolve(deck_sts_sm, "--tol", "1e-7", "--frd", frd_fin)
    assert r_sts_sm.returncode == 0, r_sts_sm.stderr
    j_sts_sm = json.loads(r_sts_sm.stdout)
    assert j_sts_sm["u_err_rel"] > 0.02, f"expected STS SMALL SLIDING to differ from large finite slide, got {j_sts_sm['u_err_rel']}"

    # Also verify BSR3 multi-level FastGeo coarse contact coupling path (bypassing direct coarse threshold)
    monkeypatch.setenv("FS_DIRECT_MAX", "30")
    r_bsr, _ = run_fastsolve(deck_fin, "--tol", "1e-7", "--frd", frd_fin)
    assert r_bsr.returncode == 0, r_bsr.stderr
    j_bsr = json.loads(r_bsr.stdout)
    assert j_bsr["u_err_rel"] < 5e-3 and j_bsr["vm_peak_err_rel"] < 1.5e-2


@pytest.mark.parametrize("div, tilt, push, steps, least, force", [(10, 0.002, 0.018, 0, 400, None), (5, 0.005, 0.02, 5, 45, 8911.4)])
def test_tilted_contact_closes_every_point(tmp_path, div, tilt, push, steps, least, force):
    """A flat block pushed onto another one while tilted over its 10 mm: some points come into reach of a face only once the
    contact turns the block. None may end inside the other block without pressure (CalculiX has 181 to 387 MPa where they once did),
    and the answer may not depend on the number of threads. In five steps, contact partners given up on the way once left a whole
    edge without pressure. The force is that of CalculiX in 5, 20 and 50 steps."""
    lines = _make_two_contact_blocks(
        n1_div=(div, div, 2), n2_div=(div * 6 // 5, div * 6 // 5, 2), size1=(10.0, 10.0, 5.0), size2=(10.0, 10.0, 5.0), contact_type="NODE TO SURFACE",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n8.4e6\n", nlgeom=False, uz_top=-push, E1=210000.0, E2=210000.0, dt0=1.0).split("\n")
    if steps:
        i = lines.index("*STATIC")
        lines[i:i + 2] = ["*STATIC, DIRECT", f"{1 / steps}, 1.0"]
    for i in range(1, next(i for i, l in enumerate(lines) if l.startswith("*ELEMENT"))):
        n, x, y, z = lines[i].split(",")
        if int(n) > 5000:
            lines[i] = f"{n}, {x}, {y}, {float(z) + tilt * float(x):.12g}"
    (tmp_path / "job.inp").write_text("\n".join(lines))
    res = []
    for threads in (1, 4):
        (tmp_path / "job.json").write_text(json.dumps({"format": 1, "deck": "job.inp", "result": "job.res", "analysis": "static", "must": ["displacement"],
                                                       "want": ["contact_pressure", "contact_gap", "reactions"], "threads": threads}))
        r = subprocess.run([EXE, "--tol", "1e-9", "--job", "job.json"], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-500:]
        res.append({k[0]: v for k, v in decks.read_res(tmp_path / "job.res").items()})
        p, gap = res[-1]["contact_pressure"], res[-1]["contact_gap"]
        assert sum(v[0] > 0 for v in p.values()) > least
        free = {n: g[0] for n, g in gap.items() if g[0] < -1e-7 and p[n][0] <= 0}
        assert not free, f"{threads} threads: inside the other block without pressure {free}"
        if force:
            assert abs(sum(v[2] for n, v in res[-1]["reactions"].items() if n <= 5000) / force - 1.0) < 1e-3
    for name in ("displacement", "contact_pressure"):
        a, b = (np.array([r[name][n] for n in sorted(res[0][name])]) for r in res)
        assert abs(a - b).max() < 1e-4 * abs(a).max(), name  # 9e-6 at most in 24 runs; the old fault was 0.24


def test_unimplemented_cards_rejected_cleanly():
    """Cards that do not fit the model (*SHELL SECTION, *FREQUENCY) and a misplaced *FRICTION, a bad *TRANSFORM type or a *SPRING without its set produce explicit errors."""
    nodes, elems, nid, _ = make_c3d10_block(1, 1, 1, 1.0, 1.0, 1.0)
    base = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n%(mat_extra)s"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*BOUNDARY\n1, 1, 3\n2, 2, 3\n3, 3, 3\n"
        + "%(model_extra)s"
        + "*STEP%(step_extra)s\n%(proc)s\n*CLOAD\n27, 3, 1.0\n*END STEP\n"
    )
    for kw, needle, subs in [
        ("*SHELL SECTION", "needs shell elements", dict(mat_extra="", model_extra="*SHELL SECTION, ELSET=EALL, MATERIAL=M1\n1.0\n", step_extra="", proc="*STATIC")),
        ("*FREQUENCY", "*DENSITY", dict(mat_extra="", model_extra="", step_extra="", proc="*FREQUENCY\n5")),
        ("*FRICTION outside SI", "outside a *SURFACE INTERACTION", dict(mat_extra="", model_extra="*FRICTION\n0.2, 1000.0\n", step_extra="", proc="*STATIC")),
        ("*TRANSFORM bad TYPE", "not handled", dict(mat_extra="", model_extra="*NSET, NSET=N1\n27\n*TRANSFORM, NSET=N1, TYPE=S\n1,0,0,0,1,0\n", step_extra="", proc="*STATIC")),
        ("*SPRING missing ELSET", "does not exist", dict(mat_extra="", model_extra="*SPRING, ELSET=NO_SUCH\n1\n10.0\n", step_extra="", proc="*STATIC")),
    ]:
        r, _ = run_fastsolve(base % subs)
        assert r.returncode == 1 and needle in r.stderr, f"{kw}: expected '{needle}' in:\n{r.stderr}"


def test_ccx_transform_rect_and_cyl(monkeypatch):
    """*TRANSFORM TYPE=R (with *BOUNDARY, *CLOAD, *EQUATION, SPRING1) and TYPE=C parity vs CalculiX."""
    n1, e1, nid1, _ = make_c3d10_block(2, 1, 1, 2.0, 1.0, 1.0)
    gx, gy, gz = 5, 3, 3
    x0 = [nid1(0, j, k) for j in range(gy) for k in range(gz)]
    x1 = [nid1(gx - 1, j, k) for j in range(gy) for k in range(gz)]

    # 1. TYPE=R: 45-degree rotated local frame + local BC + local CLOAD + local *EQUATION + global SPRING1
    deck_r = (
        "*NODE\n" + n1
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1
        + f"*ELEMENT, TYPE=SPRING1, ELSET=ESPR\n9001, {nid1(gx - 1, 0, 0)}\n"
        + "*NSET, NSET=X0\n" + fmt_ids(x0)
        + "*NSET, NSET=X1\n" + fmt_ids(x1)
        + "*TRANSFORM, NSET=X1, TYPE=R\n"
        + "0.7071067811865476, 0.7071067811865476, 0.0, -0.7071067811865476, 0.7071067811865476, 0.0\n"
        + "*SPRING, ELSET=ESPR\n2\n500.0\n"
        + f"*EQUATION\n2\n{nid1(gx - 1, gy - 1, gz - 1)}, 1, 1.0, {nid1(gx - 1, 0, gz - 1)}, 1, -1.0\n"
        + "*MATERIAL, NAME=M1\n*ELASTIC\n10000.0, 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*BOUNDARY\nX0, 1, 3\nX1, 2, 2, 0.0\n"
        + "*STEP, NLGEOM\n*STATIC\n0.5, 1.0\n"
        + f"*CLOAD\n{nid1(gx - 1, 1, 1)}, 1, 120.0\n{nid1(gx - 1, 1, 1)}, 3, -40.0\n"
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd_r, _ = run_ccx(deck_r)
    r_r, _ = run_fastsolve(deck_r, "--tol", "1e-7", "--frd", frd_r)
    assert r_r.returncode == 0, r_r.stderr
    j_r = json.loads(r_r.stdout)
    assert j_r["u_err_rel"] < 1e-4, f"TRANSFORM TYPE=R u_err_rel={j_r['u_err_rel']}"
    assert j_r["vm_peak_err_rel"] < 2e-4, f"TRANSFORM TYPE=R vm_peak_err_rel={j_r['vm_peak_err_rel']}"

    # Verify BSR3 multi-level coarse path with transformed nodes + equations + spring
    with monkeypatch.context() as mp:
        mp.setenv("FS_DIRECT_MAX", "30")
        r_rb, _ = run_fastsolve(deck_r, "--tol", "1e-7", "--frd", frd_r)
        assert r_rb.returncode == 0, r_rb.stderr
        j_rb = json.loads(r_rb.stdout)
        assert j_rb["u_err_rel"] < 1e-4 and j_rb["vm_peak_err_rel"] < 2e-4

    # 2. TYPE=C: cylindrical frame about (-1, -1, z) with circumferential slide constraint + radial load
    deck_c = (
        "*NODE\n" + n1
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1
        + "*NSET, NSET=X0\n" + fmt_ids(x0)
        + "*NSET, NSET=X1\n" + fmt_ids(x1)
        + "*TRANSFORM, NSET=X1, TYPE=C\n-1.0, -1.0, 0.0, -1.0, -1.0, 1.0\n"
        + "*MATERIAL, NAME=M1\n*ELASTIC\n10000.0, 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*BOUNDARY\nX0, 1, 3\nX1, 2, 2, 0.0\n"
        + "*STEP, NLGEOM\n*STATIC\n0.5, 1.0\n"
        + "*CLOAD\n" + "".join(f"{n}, 1, 25.0\n" for n in x1)
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd_c, _ = run_ccx(deck_c)
    r_c, _ = run_fastsolve(deck_c, "--tol", "1e-7", "--frd", frd_c)
    assert r_c.returncode == 0, r_c.stderr
    j_c = json.loads(r_c.stdout)
    assert j_c["u_err_rel"] < 1e-4, f"TRANSFORM TYPE=C u_err_rel={j_c['u_err_rel']}"
    assert j_c["vm_peak_err_rel"] < 2e-4, f"TRANSFORM TYPE=C vm_peak_err_rel={j_c['vm_peak_err_rel']}"


def test_ccx_springs_linear_and_nonlinear():
    """SPRING1, SPRING2, SPRINGA (linear small-strain & NLGEOM) and *SPRING, NONLINEAR vs CalculiX."""
    n1, e1, nid1, _ = make_c3d10_block(2, 1, 1, 2.0, 1.0, 1.0)
    gx, gy, gz = 5, 3, 3
    x0 = [nid1(0, j, k) for j in range(gy) for k in range(gz)]
    n_tip = nid1(gx - 1, 1, 1)
    n_tip2 = nid1(gx - 1, 0, 1)
    n_tip3 = nid1(gx - 1, 2, 1)

    for nlgeom in (False, True):
        step_hdr = "*STEP, NLGEOM\n*STATIC\n0.5, 1.0\n" if nlgeom else "*STEP\n*STATIC\n1.0, 1.0\n"
        deck_lin = (
            "*NODE\n" + n1
            + "901, 2.5, 0.5, 0.5\n902, 2.0, 0.0, 1.5\n"
            + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1
            + f"*ELEMENT, TYPE=SPRING1, ELSET=ES1\n9001, {n_tip}\n"
            + f"*ELEMENT, TYPE=SPRING2, ELSET=ES2\n9002, {n_tip2}, 901\n"
            + f"*ELEMENT, TYPE=SPRINGA, ELSET=ESA\n9003, {n_tip3}, 902\n"
            + "*SPRING, ELSET=ES1\n3\n800.0\n"
            + "*SPRING, ELSET=ES2\n1, 1\n600.0\n"
            + "*SPRING, ELSET=ESA\n\n700.0\n"
            + "*NSET, NSET=X0\n" + fmt_ids(x0)
            + "*MATERIAL, NAME=M1\n*ELASTIC\n10000.0, 0.3\n"
            + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
            + "*BOUNDARY\nX0, 1, 3\n901, 1, 3\n902, 1, 3\n"
            + step_hdr
            + f"*CLOAD\n{n_tip}, 3, -150.0\n{n_tip2}, 1, 90.0\n{n_tip3}, 3, -80.0\n"
            + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
        )
        frd_l, _ = run_ccx(deck_lin)
        r_l, _ = run_fastsolve(deck_lin, "--tol", "1e-7", "--frd", frd_l)
        assert r_l.returncode == 0, r_l.stderr
        j_l = json.loads(r_l.stdout)
        assert j_l["u_err_rel"] < 1e-4, f"SPRING linear nlgeom={nlgeom} u_err_rel={j_l['u_err_rel']}"
        assert j_l["vm_peak_err_rel"] < 2e-4, f"SPRING linear nlgeom={nlgeom} vm_peak_err_rel={j_l['vm_peak_err_rel']}"

    # Nonlinear piecewise-linear *SPRING, NONLINEAR (SPRING1 + SPRINGA in NLGEOM)
    deck_nl = (
        "*NODE\n" + n1
        + "902, 2.0, 1.0, 1.5\n"
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1
        + f"*ELEMENT, TYPE=SPRING1, ELSET=ES1\n9001, {n_tip}\n"
        + f"*ELEMENT, TYPE=SPRINGA, ELSET=ESA\n9003, {n_tip3}, 902\n"
        + "*SPRING, ELSET=ES1, NONLINEAR\n3\n-300.0, -0.2\n-100.0, -0.05\n0.0, 0.0\n100.0, 0.05\n300.0, 0.2\n"
        + "*SPRING, ELSET=ESA, NONLINEAR\n\n-250.0, -0.2\n-80.0, -0.05\n0.0, 0.0\n80.0, 0.05\n250.0, 0.2\n"
        + "*NSET, NSET=X0\n" + fmt_ids(x0)
        + "*MATERIAL, NAME=M1\n*ELASTIC\n10000.0, 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*BOUNDARY\nX0, 1, 3\n902, 1, 3\n"
        + "*STEP, NLGEOM\n*STATIC\n0.25, 1.0\n"
        + f"*CLOAD\n{n_tip}, 3, -220.0\n{n_tip3}, 3, -140.0\n"
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd_nl, _ = run_ccx(deck_nl)
    r_nl, _ = run_fastsolve(deck_nl, "--tol", "1e-7", "--frd", frd_nl)
    assert r_nl.returncode == 0, r_nl.stderr
    j_nl = json.loads(r_nl.stdout)
    assert j_nl["u_err_rel"] < 5e-4, f"SPRING NONLINEAR u_err_rel={j_nl['u_err_rel']}"
    assert j_nl["vm_peak_err_rel"] < 5e-4, f"SPRING NONLINEAR vm_peak_err_rel={j_nl['vm_peak_err_rel']}"


def test_ccx_contact_friction_sts_and_nts(monkeypatch):
    """Coulomb *FRICTION on STS (flush + 2-step punch stick/slip) and NTS vs CalculiX."""
    # 1. STS flush block: combined normal compression + tangential shear
    deck_sts = _make_two_contact_blocks(
        n1_div=(2, 2, 1), n2_div=(2, 2, 1),
        size1=(1.0, 1.0, 0.5), size2=(1.0, 1.0, 0.5),
        contact_type="SURFACE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.0\n*FRICTION\n0.3, 10000.0\n",
        nlgeom=True, load_mode="disp", uz_top=-0.02, ux_top=0.015, dt0=0.25,
    )
    frd_sts, _ = run_ccx(deck_sts)
    r_sts, _ = run_fastsolve(deck_sts, "--tol", "1e-7", "--frd", frd_sts)
    assert r_sts.returncode == 0, r_sts.stderr
    j_sts = json.loads(r_sts.stdout)
    assert j_sts["u_err_rel"] < 5e-3, f"FRICTION STS flush u_err_rel={j_sts['u_err_rel']}"
    assert j_sts["vm_peak_err_rel"] < 5e-3, f"FRICTION STS flush vm_peak_err_rel={j_sts['vm_peak_err_rel']}"

    # 2. STS 2-step punch: Step 1 pure compression, Step 2 lateral shear (stick -> slip transition)
    def make_punch_2step(mu):
        fric_card = f"*FRICTION\n{mu}, 10000.0\n" if mu > 0 else ""
        step1 = _make_two_contact_blocks(
            n1_div=(3, 3, 1), n2_div=(2, 2, 1),
            size1=(1.4, 1.4, 0.5), size2=(0.8, 0.8, 0.5), offset2=(0.3, 0.3),
            contact_type="SURFACE TO SURFACE", slave_type="ELEMENT",
            po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.0\n" + fric_card,
            nlgeom=True, load_mode="disp", uz_top=-0.02, ux_top=0.0, dt0=0.5,
        )
        return step1 + (
            "*STEP, NLGEOM, INC=50\n*STATIC\n0.2, 1.0, 1e-5, 0.2\n"
            "*BOUNDARY\nTOP2, 1, 1, 0.03\nTOP2, 2, 2, 0.0\nTOP2, 3, 3, -0.02\n"
            "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
        )

    deck_p2 = make_punch_2step(0.25)
    frd_p2, _ = run_ccx(deck_p2)
    r_p2, _ = run_fastsolve(deck_p2, "--tol", "1e-7", "--frd", frd_p2)
    assert r_p2.returncode == 0, r_p2.stderr
    j_p2 = json.loads(r_p2.stdout)
    assert max(j_p2["u_err_rel_per_step"]) < 8e-3, f"FRICTION STS 2-step u_err={j_p2['u_err_rel_per_step']}"
    assert max(j_p2["vm_peak_err_rel_per_step"]) < 8e-3, f"FRICTION STS 2-step vm_err={j_p2['vm_peak_err_rel_per_step']}"

    # Confirm genuine Coulomb slip: mu=0.25 peak stress sits strictly between frictionless (mu=0) and pure stick (mu=5)
    r_p0, _ = run_fastsolve(make_punch_2step(0.0), "--tol", "1e-7")
    r_ps, _ = run_fastsolve(make_punch_2step(5.0), "--tol", "1e-7")
    assert r_p0.returncode == 0 and r_ps.returncode == 0
    vm0 = json.loads(r_p0.stdout)["vm_peak_per_step"][1]
    vm_mid = j_p2["vm_peak_per_step"][1]
    vms = json.loads(r_ps.stdout)["vm_peak_per_step"][1]
    assert vm0 < vm_mid * 0.95 and vm_mid < vms * 0.95, f"expected stick-slip ordering vm0={vm0} < vm_mid={vm_mid} < vms={vms}"

    # 3. NTS punch with friction (plus BSR3 multi-level coarse check)
    deck_nts = _make_two_contact_blocks(
        n1_div=(3, 3, 1), n2_div=(2, 2, 1),
        size1=(1.4, 1.4, 0.5), size2=(0.8, 0.8, 0.5), offset2=(0.3, 0.3),
        contact_type="NODE TO SURFACE", slave_type="ELEMENT",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.0\n*FRICTION\n0.3, 10000.0\n",
        nlgeom=True, load_mode="disp", uz_top=-0.02, ux_top=0.015, dt0=0.25,
    )
    frd_nts, _ = run_ccx(deck_nts)
    r_nts, _ = run_fastsolve(deck_nts, "--tol", "1e-7", "--frd", frd_nts)
    assert r_nts.returncode == 0, r_nts.stderr
    j_nts = json.loads(r_nts.stdout)
    assert j_nts["u_err_rel"] < 8e-3, f"FRICTION NTS u_err_rel={j_nts['u_err_rel']}"
    assert j_nts["vm_peak_err_rel"] < 8e-3, f"FRICTION NTS vm_peak_err_rel={j_nts['vm_peak_err_rel']}"

    monkeypatch.setenv("FS_DIRECT_MAX", "30")
    r_ntsb, _ = run_fastsolve(deck_nts, "--tol", "1e-7", "--frd", frd_nts)
    assert r_ntsb.returncode == 0, r_ntsb.stderr
    j_ntsb = json.loads(r_ntsb.stdout)
    assert j_ntsb["u_err_rel"] < 8e-3 and j_ntsb["vm_peak_err_rel"] < 8e-3


@pytest.mark.parametrize("turn, beside", [(90, False), (0, False), (90, True)])
def test_friction_under_a_side_load_that_turns(tmp_path, turn, beside):
    """A block on springs slides along x, then its side load turns by 90 degrees. In one increment the friction lags behind the
    sliding, which moved the block 8 % wrong: the increments have to become shorter by themselves. A block that slides straight
    on still takes one increment a step. With the springs 5 mm beside its middle, 4 fixed increments leave the block 4.5 % wrong
    (against 1280): the result has to say that the path matters, and only there."""
    text = _make_two_contact_blocks(
        n1_div=(5, 4, 1), n2_div=(4, 2, 2), size1=(32.0, 24.0, 6.0), size2=(20.0, 10.0, 10.0), offset2=(6.0, 7.0), contact_type="NODE TO SURFACE",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1e6\n*FRICTION\n0.25, 1e5\n", load_mode="force", E1=200000.0, E2=200000.0)
    head = text[:text.index("*STEP")].replace("TOP2, 1, 2\n", "")
    top = [int(n) for n in head.split("NSET=TOP2\n")[1].split("*")[0].replace(",", " ").split()]
    x = {int(w[0]): float(w[1]) for w in (l.split(",") for l in head[:head.index("*ELEMENT")].splitlines() if l[:1].isdigit())}
    held = [n for n in top if x[n] == 21.0] if beside else top
    for k in (1, 2):
        head += (f"*ELEMENT, TYPE=SPRING1, ELSET=SP{k}\n" + "".join(f"{k * 10000 + i}, {n}\n" for i, n in enumerate(held))
                 + f"*SPRING, ELSET=SP{k}\n{k}\n{100 / len(held):.12g}\n")
    moved, incs = [], []
    for static in ("*STATIC, DIRECT\n0.25, 1.\n" if beside else "*STATIC\n1., 1., 0.003, 1.\n", "*STATIC, DIRECT\n0.025, 1.\n"):
        deck = head
        for a in (0.0, math.radians(turn)):
            force = [80 * math.cos(a), 80 * math.sin(a), -200.0]
            deck += "*STEP, INC=200\n" + static + "*CLOAD\n" + "".join(f"{n}, {d + 1}, {f / len(top):.12g}\n" for n in top for d, f in enumerate(force)) + "*NODE FILE\nU\n*END STEP\n"
        (tmp_path / "job.inp").write_text(deck)
        assert decks.solve_fast(tmp_path, []) == (0, None)
        res = decks.read_res(tmp_path / "job.res")
        u = res[max(k for k in res if k[0] == "displacement")]
        moved.append(np.array([u[n] for n in top]))
        out = json.loads((tmp_path / "fs.json").read_text())
        incs.append(out["increments"])
        if len(incs) == 1:
            assert [(n["code"], n["step"]) for n in out.get("notes", [])] == [("friction_path", 2)] * beside, out.get("notes")
            if beside:  # and the app has to hear it
                said = subprocess.run([EXE, "--job", "job.json"], cwd=tmp_path, capture_output=True, text=True).stdout
                assert "@note friction_path step=2 turn=" in said, said
                return
    assert abs(moved[0] - moved[1]).max() < 0.01 * abs(moved[1]).max(), incs
    assert turn or incs[0] == 2


@pytest.mark.parametrize("nlgeom", ["", ", NLGEOM"])
def test_friction_of_a_block_that_was_lifted(tmp_path, nlgeom):
    """A block on springs (100 N/mm) slides to the side, is lifted by 2 N while its side load goes, and is pressed down with 200 N beside a
    side load of 20 N. By hand: it slides until friction holds the rest, (80 N - 0.25 * 200 N) / 100 N/mm = 0.3 mm; in the air the springs
    bring it back to 0; it lands after 2/202 of the last step, 20 N * 2/202 / 100 N/mm = 0.002 mm out at most, and friction (50 N) holds it
    there. Friction that remembers where the block left the ground pulled it out again, to 0.006 mm in our increments and 0.066 mm in ten."""
    text = _make_two_contact_blocks(
        n1_div=(5, 4, 1), n2_div=(4, 2, 2), size1=(32.0, 24.0, 6.0), size2=(20.0, 10.0, 10.0), offset2=(6.0, 7.0), contact_type="NODE TO SURFACE",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1e4, 0.003\n*FRICTION\n0.25, 1e5\n", load_mode="force", E1=200000.0, E2=200000.0)
    head = text[:text.index("*STEP")].replace("TOP2, 1, 2\n", "")
    top = [int(n) for n in head.split("NSET=TOP2\n")[1].split("*")[0].replace(",", " ").split()]
    for k in (1, 2, 3):
        head += (f"*ELEMENT, TYPE=SPRING1, ELSET=SP{k}\n" + "".join(f"{k * 10000 + i}, {n}\n" for i, n in enumerate(top))
                 + f"*SPRING, ELSET=SP{k}\n{k}\n{100 / len(top):.12g}\n")
    for static in ("*STATIC\n1., 1., 1e-4, 1.\n", "*STATIC\n0.25, 1., 1e-4, 1.\n", "*STATIC, DIRECT\n0.1, 1.\n"):
        deck = head
        for side, down in ((80.0, -200.0), (0.0, 2.0), (20.0, -200.0)):
            deck += (f"*STEP, INC=400{nlgeom}\n" + static + "*CLOAD\n"
                     + "".join(f"{n}, 1, {side / len(top):.12g}\n{n}, 3, {down / len(top):.12g}\n" for n in top) + "*NODE FILE\nU\n*END STEP\n")
        (tmp_path / "job.inp").write_text(deck)
        assert decks.solve_fast(tmp_path, []) == (0, None), static
        res = decks.read_res(tmp_path / "job.res")
        u = [sum(res[k][n][0] for n in top) / len(top) for k in sorted(k for k in res if k[0] == "displacement")]
        assert u[:2] == pytest.approx([0.3, 0.0], abs=0.001) and -0.0005 < u[2] < 0.0025, (static, u)


def test_friction_of_a_block_that_lands(tmp_path):
    """A block is lifted off its floor, thrown to +x, turned round in the air, and lands 1.2 mm from where it left, moving to -x. By hand: it
    comes down with -1100 mm/s and -2000 mm/s to the side (gravity times time); it slides as long as it touches, so friction takes 0.25 of
    what the floor gives it upwards, however long that lasts, and never drives it. Friction that remembers where the block left the ground
    pushes it on to -x in the time step it lands in."""
    text = _make_two_contact_blocks(
        n1_div=(6, 5, 1), n2_div=(5, 3, 3), size1=(32.0, 24.0, 6.0), size2=(20.0, 10.0, 10.0), offset2=(6.0, 7.0), contact_type="NODE TO SURFACE",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n100., 0.003\n*FRICTION\n0.25, 1e5\n", load_mode="force", E1=200000.0, E2=200000.0)
    head = text[:text.index("*STEP")].replace("TOP2, 1, 2\n", "").replace("200000.0, 0.3\n", "200000.0, 0.3\n*DENSITY\n7.85e-9\n")
    for name, back in (("AZ", -2.1), ("AX", -4.0 / 3.0)):
        head += f"*AMPLITUDE, NAME={name}\n0., 0., 4e-5, 1., 2e-4, 1., 2.4e-4, 0.\n3e-4, 0., 3.4e-4, {back:.12g}, 5e-4, {back:.12g}, 5.4e-4, 0.\n1., 0.\n"
    # The nodes of the block, without those in the middle of a brick of tets: no element has them
    block = sorted({int(n) for line in head.split("ELSET=E2\n")[1].split("*")[0].splitlines() for n in line.split(",")[1:]})
    for n in (50, 100): # the corners of the loads are on the time steps; it lands at 0.69 ms
        (tmp_path / "job.inp").write_text(
            head + f"*STEP, NLGEOM, INC=1000\n*DYNAMIC\n{1e-3 / n:.12g}, 1e-3, 1e-12, {1e-3 / n:.12g}\n*DLOAD, AMPLITUDE=AZ\nE2, GRAV, 5e6, 0., 0., 1.\n"
            "*DLOAD, AMPLITUDE=AX\nE2, GRAV, 3e7, 1., 0., 0.\n*NODE FILE\nU\n*END STEP\n")
        assert decks.solve_fast(tmp_path, []) == (0, None), n
        res = decks.read_res(tmp_path / "job.res")
        u = np.array([[res[k][i] for i in block] for k in sorted(k for k in res if k[0] == "displacement")])
        assert len(u) == n
        v = np.diff(u, axis=0) * n / 1e-3 # v[k] from time step k + 1 to k + 2
        mean, energy = v.mean(axis=1), (v ** 2).sum(axis=2).mean(axis=1)
        a = round(0.68 * n) - 2 # the last one in the air
        d = mean[-1] - mean[a]
        assert mean[a] == pytest.approx([-2000.0, 0.0, -1100.0], abs=5.0) and mean[-1][2] > 500.0, (n, mean[a:])
        assert d[0] / d[2] == pytest.approx(0.25, rel=0.01), (n, mean[a:])
        assert np.diff(mean[a:, 0]).min() > -2.0 and energy[a:].max() < 1.001 * energy[a], (n, mean[a:], energy[a:])


def test_ccx_perturbation_three_step_and_nh_fd():
    """*STEP, PERTURBATION: 3-step NLGEOM -> PERT -> NLGEOM vs CalculiX + Neo-Hookean FD & state-isolation check."""
    n1, e1, nid1, _ = make_c3d10_block(2, 1, 1, 2.0, 1.0, 1.0)
    gx, gy, gz = 5, 3, 3
    x0 = [nid1(0, j, k) for j in range(gy) for k in range(gz)]
    x1 = [nid1(gx - 1, j, k) for j in range(gy) for k in range(gz)]
    tip = nid1(gx - 1, 1, 1)
    f_per = -180.0 / len(x1)
    cload_z = "".join(f"{n}, 3, {f_per:.12g}\n" for n in x1)

    # 1. 3-step NLGEOM -> PERTURBATION -> NLGEOM with multi-increment steps & TIME=TOTAL TIME amplitude vs ccx
    deck_el = (
        "*NODE\n" + n1
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1
        + "*NSET, NSET=X0\n" + fmt_ids(x0)
        + "*MATERIAL, NAME=M1\n*ELASTIC\n10000.0, 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*AMPLITUDE, NAME=A1, TIME=TOTAL TIME\n0.0, 0.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.5\n"
        + "*BOUNDARY\nX0, 1, 3\n"
        + "*STEP, NLGEOM\n*STATIC\n0.25, 1.0\n"
        + "*CLOAD, AMPLITUDE=A1\n" + cload_z
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
        + "*STEP, PERTURBATION\n*STATIC\n"
        + f"*CLOAD, OP=NEW\n{tip}, 2, 1.0\n"
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
        + "*STEP, NLGEOM\n*STATIC\n0.5, 1.0\n"
        + "*CLOAD, OP=NEW, AMPLITUDE=A1\n" + cload_z
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    frd_el, _ = run_ccx(deck_el)
    r_el, _ = run_fastsolve(deck_el, "--tol", "1e-7", "--frd", frd_el)
    assert r_el.returncode == 0, r_el.stderr
    j_el = json.loads(r_el.stdout)
    assert j_el["n_steps"] == 3
    assert j_el["newton_per_step"][1] == 1, f"expected 1 linear solve in PERTURBATION, got {j_el['newton_per_step']}"
    assert max(j_el["u_err_rel_per_step"]) < 5e-4, f"PERT 3-step u_err={j_el['u_err_rel_per_step']}"
    assert max(j_el["vm_peak_err_rel_per_step"]) < 5e-3, f"PERT 3-step vm_err={j_el['vm_peak_err_rel_per_step']}"

    # 2. Neo-Hookean 3-step NLGEOM -> PERT -> NLGEOM: CLI central-FD check on Step 2 + state isolation on Step 3
    def make_nh_deck(with_pert, f_pert_scale=0.0):
        step2 = (
            f"*STEP, PERTURBATION\n*STATIC\n*CLOAD, OP=NEW\n{tip}, 2, 10.0\n{tip}, 3, -20.0\n*END STEP\n"
            if with_pert else ""
        )
        return (
            "*NODE\n" + n1
            + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1
            + "*NSET, NSET=X0\n" + fmt_ids(x0)
            + "*MATERIAL, NAME=NH\n*HYPERELASTIC, NEO HOOKE\n400.0, 0.0005\n"
            + "*SOLID SECTION, ELSET=EALL, MATERIAL=NH\n"
            + "*BOUNDARY\nX0, 1, 3\n"
            + "*STEP, NLGEOM\n*STATIC\n0.5, 1.0\n"
            + f"*CLOAD\n{tip}, 2, {10.0 * f_pert_scale:.17g}\n{tip}, 3, {-120.0 - 20.0 * f_pert_scale:.17g}\n"
            + "*END STEP\n"
            + step2
            + "*STEP, NLGEOM\n*STATIC\n0.5, 1.0\n"
            + f"*CLOAD, OP=NEW\n{tip}, 3, -180.0\n"
            + "*END STEP\n"
        )

    r3, d3 = run_fastsolve(make_nh_deck(True, 0.0), "--tol", "1e-10", "--write-u", "@/u.bin")
    r2, d2 = run_fastsolve(make_nh_deck(False, 0.0), "--tol", "1e-10", "--write-u", "@/u.bin")
    eps = 1e-4
    rp, dp = run_fastsolve(make_nh_deck(False, +eps), "--tol", "1e-10", "--write-u", "@/u.bin")
    rm, dm = run_fastsolve(make_nh_deck(False, -eps), "--tol", "1e-10", "--write-u", "@/u.bin")
    assert r3.returncode == 0 and r2.returncode == 0 and rp.returncode == 0 and rm.returncode == 0

    def load_u(path):
        raw = open(path, "rb").read()
        return struct.unpack(f"<{len(raw) // 8}d", raw)

    u3 = load_u(os.path.join(d3, "u.bin"))
    u2 = load_u(os.path.join(d2, "u.bin"))
    up = load_u(os.path.join(dp, "u.bin"))
    um = load_u(os.path.join(dm, "u.bin"))
    n3 = len(u2) // 2  # DOFs per step
    # State isolation: Step 3 of 3-step deck == Step 2 of 2-step deck
    s3_err = math.sqrt(sum((u3[2 * n3 + i] - u2[n3 + i]) ** 2 for i in range(n3)) / max(sum(u2[n3 + i] ** 2 for i in range(n3)), 1e-30))
    assert s3_err < 1e-7, f"NH PERTURBATION mutated Step 3 state: err={s3_err}"
    # Central FD tangent match: Step 2 perturbation == (u(+eps) - u(-eps)) / (2*eps)
    fd_err2 = 0.0
    fd_ref2 = 0.0
    for i in range(n3):
        dq_fd = (up[i] - um[i]) / (2.0 * eps)
        dq_p = u3[n3 + i]
        fd_err2 += (dq_p - dq_fd) ** 2
        fd_ref2 += dq_fd ** 2
    fd_err = math.sqrt(fd_err2 / max(fd_ref2, 1e-30))
    assert fd_err < 1e-5, f"NH PERTURBATION CLI FD tangent err={fd_err}"



@pytest.mark.parametrize("nlgeom,plastic", [(False, False), (True, False), (False, True), (True, True)],
                         ids=["small_strain", "nlgeom", "plastic_small_strain", "plastic_nlgeom"])
def test_ccx_model_change_cut_off_and_add_with_strain(nlgeom, plastic):
    """*MODEL CHANGE, TYPE=ELEMENT vs CalculiX: Step 2 cuts the end column off a clamped-clamped bar under gravity, so
    it becomes a cantilever; a *CLOAD on a node that only the cut-off elements use is dropped and such nodes keep their
    Step 1 displacement. Step 3 adds the column back WITH STRAIN (elastic only: ccx does not converge when the yielded
    column comes back)."""
    L, W, H = 6.0, 1.0, 1.0
    nx, ny, nz = 6, 1, 1
    nodes, elems, nid, meta = make_c3d10_block(nx, ny, nz, L, W, H)
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    left = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    right = [nid(gx - 1, j, k) for j in range(gy) for k in range(gz)]
    cut = [m["eid"] for m in meta if m["ix"] == nx - 1]
    dead_node = nid(gx - 2, 1, gz - 1)  # midside node that only the cut-off column uses
    live_node = nid(gx // 2, 1, gz - 1)
    stp = ("*STEP, NLGEOM, INC=100\n" if nlgeom else "*STEP, INC=100\n") + "*STATIC\n0.25, 1.0\n"
    loads = (
        "*DLOAD\nEALL, GRAV, 0.2, 0., 0., -1.\n"
        + f"*CLOAD\n{dead_node}, 3, -0.3\n{live_node}, 2, 0.05\n"
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=LEFT\n" + fmt_ids(left)
        + "*NSET, NSET=RIGHT\n" + fmt_ids(right)
        + "*ELSET, ELSET=CUT\n" + fmt_ids(cut)
        + "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n"
        + ("*PLASTIC\n3.0, 0.0\n12.0, 0.02\n14.0, 0.2\n" if plastic else "")
        + "*DENSITY\n1.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*BOUNDARY\nLEFT, 1, 3\nRIGHT, 1, 3\n"
        + stp + loads
        + stp + "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nCUT\n" + loads
        + ("" if plastic else stp + "*MODEL CHANGE, TYPE=ELEMENT, ADD=WITH STRAIN\nCUT\n" + loads)
    )
    frd, _ = run_ccx(deck)
    r, d = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd, "--write-u", "@/u.bin")
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    n_steps = 2 if plastic else 3
    assert j["n_steps"] == n_steps
    u = j["u_max"]
    assert u[1] > 10.0 * u[0], f"the cut-off should turn the bar into a cantilever: u_max={u}"
    if not plastic:
        assert abs(u[2] / u[0] - 1.0) < 1e-5, f"adding the column back WITH STRAIN should restore Step 1: u_max={u}"
    # Finite-strain J2 differs from ccx by ~1e-4 without *MODEL CHANGE too (same cantilever loaded directly).
    u_tol, vm_tol = (5e-4, 1e-3) if (plastic and nlgeom) else (1e-4, 1e-4)
    assert j["u_err_rel"] < u_tol, f"model change u_err_rel={j['u_err_rel_per_step']}"
    assert j["vm_peak_err_rel"] < vm_tol, f"model change vm_peak_err_rel={j['vm_peak_err_rel_per_step']}"
    # ccx writes no results for nodes that only removed elements use, so check the hold directly.
    raw = open(os.path.join(d, "u.bin"), "rb").read()
    uu = struct.unpack(f"<{len(raw) // 8}d", raw)
    n3 = len(uu) // n_steps
    k = 3 * (dead_node - 1)  # make_c3d10_block writes the nodes in id order
    assert abs(uu[k + 2]) > 1e-4, f"the loaded node should move in Step 1: {uu[k:k + 3]}"
    for c in range(3):
        assert abs(uu[n3 + k + c] - uu[k + c]) <= 1e-12 * max(1.0, abs(uu[k + c])), (
            f"a node only removed elements use should keep its Step 1 displacement: {uu[k:k + 3]} -> {uu[n3 + k:n3 + k + 3]}")


def test_model_change_invalid_input_rejected_cleanly():
    """*MODEL CHANGE input that fastsolve does not handle, or that ccx would read as switching an element back, fails
    with an explicit error."""
    nodes, elems, nid, meta = make_c3d10_block(2, 1, 1, 2.0, 1.0, 1.0)
    fix = [nid(0, j, k) for j in range(3) for k in range(3)]
    e2 = [m["eid"] for m in meta if m["ix"] == 1]
    head = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=FIX\n" + fmt_ids(fix)
        + "*ELSET, ELSET=E2\n" + fmt_ids(e2)
        + "*MATERIAL, NAME=M1\n*ELASTIC\n1000.0, 0.3\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*BOUNDARY\nFIX, 1, 3\n"
    )
    load_node = nid(2, 1, 2)

    def step(card, nlgeom=True):
        return ("*STEP, NLGEOM\n" if nlgeom else "*STEP\n") + "*STATIC\n" + card + f"*CLOAD\n{load_node}, 3, -0.1\n*END STEP\n"

    rm = "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nE2\n"
    # Strain-free birth works for linear elastic and *PLASTIC elements (see test_am_physics.py); a hyperelastic
    # element still has to be added WITH STRAIN.
    hyper = head.replace("*ELASTIC\n1000.0, 0.3\n", "*HYPERELASTIC, NEO HOOKE\n400.0, 0.0005\n")
    r, _ = run_fastsolve(hyper + step(rm) + step("*MODEL CHANGE, TYPE=ELEMENT, ADD\nE2\n"))
    assert r.returncode == 1 and "use ADD=WITH STRAIN for hyperelastic elements" in r.stderr, r.stderr
    for label, needle, body in [
        ("zero-strain ADD without NLGEOM", "no meaning in a purely linear step",
         step(rm, False) + step("*MODEL CHANGE, TYPE=ELEMENT, ADD=WITH ZERO STRAIN\nE2\n", False)),
        ("strain-free ADD without NLGEOM", "no meaning in a purely linear step; use ADD=WITH STRAIN",
         step(rm, False) + step("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\nE2\n", False)),
        ("TYPE=CONTACT PAIR", "cannot switch contact pairs", step("*MODEL CHANGE, TYPE=CONTACT PAIR, REMOVE\nCP1\n")),
        ("ADD and REMOVE", "asks for ADD and REMOVE at once",
         step("*MODEL CHANGE, TYPE=ELEMENT, ADD=WITH STRAIN, REMOVE\nE2\n")),
        ("REMOVE twice", "is already removed", step(rm) + step(rm)),
        ("listed twice", "is listed twice", step(rm + rm)),
        ("ADD of an active element", "is already active", step("*MODEL CHANGE, TYPE=ELEMENT, ADD=WITH STRAIN\nE2\n")),
        ("outside a step", "belongs inside a step", rm + step("")),
        ("no TYPE", "needs TYPE=ELEMENT", step("*MODEL CHANGE, REMOVE\nE2\n")),
        ("unknown TYPE", "TYPE='NODE'", step("*MODEL CHANGE, TYPE=NODE, REMOVE\nE2\n")),
        ("neither ADD nor REMOVE", "give ADD or REMOVE", step("*MODEL CHANGE, TYPE=ELEMENT\nE2\n")),
        ("unknown ADD form", "ADD='COLD'", step("*MODEL CHANGE, TYPE=ELEMENT, ADD=COLD\nE2\n")),
        ("REMOVE with a value", "REMOVE takes no value", step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE=NO\nE2\n")),
        ("mech strain to residual", "does not support MECH STRAIN TO RESIDUAL",
         step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE, mech strain toresidual\nE2\n")),
        ("unknown parameter", "unknown parameter 'FOO'", step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE, FOO=1\nE2\n")),
        ("no data line", "lists no elements", step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n")),
        ("only commas", "lists no elements", step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n, ,\n")),
    ]:
        r, _ = run_fastsolve(head + body)
        assert r.returncode == 1 and needle in r.stderr, f"{label}: expected '{needle}' in:\n{r.stderr}"
        if "*MODEL CHANGE " in r.stderr:  # reader messages start with the deck line of the card
            line = (head + body)[:(head + body).rindex("*MODEL CHANGE")].count("\n") + 1
            assert f":{line}: *MODEL CHANGE" in r.stderr, f"{label}: no place in the deck in:\n{r.stderr}"

    # Spellings that must run: case, blanks and tabs do not count, targets are ids or set names over several rows.
    ids = [str(e) for e in e2]
    plastic = head.replace("*ELASTIC\n1000.0, 0.3\n", "*ELASTIC\n1000.0, 0.3\n*PLASTIC\n1e6, 0.0\n2e6, 1.0\n")
    for label, hd, cards in [
        ("mixed case and blanks", head, [step("*Model Change, t y p e = Ele\tment, Re move\ne2\n"),
                                         step("*MODELCHANGE, type=element, add=with\tSTRAIN\nE2\n")]),
        ("ids over two rows", head, [step("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n" + ids[0] + ",\n" + ", ".join(ids[1:]) + "\n")]),
        ("ADD is strain-free with NLGEOM", head, [step(rm), step("*MODEL CHANGE, TYPE=ELEMENT, ADD\nE2\n")]),
        ("ADD=WITH ZERO STRAIN is strain-free", plastic,
         [step(rm, False), step("*MODEL CHANGE, TYPE=ELEMENT, ADD=With Zero Strain\nE2\n", False)]),
        ("ADD=STRAIN FREE, small strain with *PLASTIC", plastic,
         [step(rm, False), step("*MODEL CHANGE, TYPE=ELEMENT, ADD=strainfree\nE2\n", False)]),
        ("ADD=WITH STRAIN, small strain", head, [step(rm, False), step("*MODEL CHANGE, TYPE=ELEMENT, ADD=WITH STRAIN\nE2\n", False)]),
    ]:
        r, _ = run_fastsolve(hd + "".join(cards))
        assert r.returncode == 0, f"{label}: {r.stderr}"


def test_rigid_face_turns_by_right_angles(tmp_path):
    """A free block hangs on a rigid face, which turns by 90 degrees about z and then by 90 degrees about x: the block turns with
    it, and stays free of stress."""
    m = test_modal.make_c3d10_block(2, 1, 1, 20.0, 10.0, 10.0)
    X = {int(w[0]): np.array([float(v) for v in w[1:]]) for w in (l.split(",") for l in m["nodes_str"].splitlines())}
    ref = np.array([25.0, 3.0, -4.0])
    turn = lambda dof: f"*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.\n*BOUNDARY\n9002, {dof}, {dof}, {np.pi / 2:.15g}\n*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    (tmp_path / "job.inp").write_text(
        f"*NODE\n{m['nodes_str']}9001, 25, 3, -4\n9002, 25, 3, -4\n*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*NSET, NSET=FACE\n{fmt_ids(m['nset_face']('xmax'))}*RIGID BODY, NSET=FACE, REF NODE=9001, ROT NODE=9002\n"
        "*MATERIAL, NAME=S\n*ELASTIC\n200000, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=S\n*BOUNDARY\n9001, 1, 3\n9002, 1, 3\n" + turn(3) + turn(1))
    assert decks.solve_fast(tmp_path, []) == (0, None)
    R = decks.read_res(tmp_path / "job.res")
    about_z, about_x = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]), np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    for step, Q in ((1, about_z), (2, about_x @ about_z)):
        u, s = R["displacement", step, 0], R["stress", step, 0]
        assert max(np.abs(u[n] - (Q - np.eye(3)) @ (x - ref)).max() for n, x in X.items() if n in s) < 1e-6  # s: the nodes of the elements
        assert max(np.abs(v).max() for v in s.values()) < 1e-3


@pytest.mark.parametrize("side", ["slave", "master"])
def test_flat_elements_at_a_bonded_face(side):
    """Two blocks bonded with *TIE, their nodes not opposite each other, and a few nearly flat elements on one of the two faces:
    these take little more iterations than none, and the end moves as far. Patches that did not know of the bond took eight times
    as many on the slave face."""
    a, b = (10, 9) if side == "slave" else (9, 10)  # elements across the block that has the flat ones, and across the other
    out = []
    for flat in (False, True):
        n1, e1, id1, m1 = make_c3d10_block(a, a, a, 10.0, 10.0, 10.0)
        n2, e2, id2, m2 = make_c3d10_block(b, b, b, 10.0, 10.0, 10.0)
        X = {int(w[0]): np.array([float(v) for v in w[1:4]]) for w in (l.split(",") for l in n1.splitlines())}
        E = [[int(v) for v in l.split(",")] for l in e1.splitlines()]
        if flat:  # two corner nodes of the first layer go down to the face, x = 0
            for j, k in ((4, 4), (12, 12)): X[id1(2, j, k)][0] = 0.02
            for e in E:
                for mid, p, q in ((5, 1, 2), (6, 2, 3), (7, 3, 1), (8, 1, 4), (9, 2, 4), (10, 3, 4)): X[e[mid]] = 0.5 * (X[e[p]] + X[e[q]])
        nodes = "".join(f"{i}, {x[0]:.12g}, {x[1]:.12g}, {x[2]:.12g}\n" for i, x in X.items())
        off = 100000
        for l in n2.splitlines():
            w = l.split(",")
            nodes += f"{int(w[0]) + off}, {float(w[1]) - 10.0:.12g}, {w[2]}, {w[3]}\n"
        elems = e1 + "".join(", ".join(str(int(v) + off) for v in l.split(",")) + "\n" for l in e2.splitlines())
        near = lambda conn, eid, on: [f"{eid}, S{i + 1}\n" for i, c in enumerate(((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))) if all(conn[v] in on for v in c)]
        r1, r2 = range(2 * a + 1), range(2 * b + 1)
        f1, f2 = {id1(0, j, k) for j in r1 for k in r1}, {id2(2 * b, j, k) for j in r2 for k in r2}
        s1 = "".join(x for e in E for x in near(e[1:], e[0], f1))
        s2 = "".join(x for l in e2.splitlines() for w in [[int(v) for v in l.split(",")]] for x in near(w[1:], w[0] + off, f2))
        r, _ = run_fastsolve(
            f"*NODE\n{nodes}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{elems}*SURFACE, NAME=F1, TYPE=ELEMENT\n{s1}*SURFACE, NAME=F2, TYPE=ELEMENT\n{s2}"
            f"*TIE, NAME=T1, POSITION TOLERANCE=0.05\n{'F1, F2' if side == 'slave' else 'F2, F1'}\n"
            f"*NSET, NSET=FIX\n{fmt_ids([id2(0, j, k) + off for j in r2 for k in r2])}*NSET, NSET=TIP\n{fmt_ids([id1(2 * a, j, k) for j in r1 for k in r1])}"
            "*MATERIAL, NAME=S\n*ELASTIC\n200000, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=S\n*BOUNDARY\nFIX, 1, 3\n"
            "*STEP\n*STATIC\n*CLOAD\nTIP, 3, -10.0\n*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")
        assert r.returncode == 0, r.stderr[-500:]
        j = json.loads(r.stdout)
        out.append((sum(j["iters_per_step"]), j["u_max"]))
    assert out[1][0] <= (3 if side == "slave" else 1.5) * out[0][0], out
    assert out[1][1] == pytest.approx(out[0][1], rel=0.01)


def test_thin_plate_under_pressure(tmp_path):
    """A plate with one flat element over its thickness, on supported edges, under a pressure so small that the way with large
    deflection must give the linear answer. The pressure turns with the surface, so the equations are not symmetric."""
    n, l, t = 20, 160.0, 0.5
    nodes, elems, nid, meta = make_c3d10_block(n, n, 1, l, l, t)
    edge = [nid(i, j, k) for i in range(2 * n + 1) for j in range(2 * n + 1) for k in range(3) if i in (0, 2 * n) or j in (0, 2 * n)]
    top = "".join(f"{e['eid']}, P{f}, 1e-5\n" for e in meta for f in e["z_top_faces"])
    w = {}
    for step in ("*STEP", "*STEP, NLGEOM"):
        (tmp_path / "job.inp").write_text(
            f"*NODE\n{nodes}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{elems}*NSET, NSET=EDGE\n{fmt_ids(edge)}*MATERIAL, NAME=S\n*ELASTIC\n200000, 0.3\n"
            f"*SOLID SECTION, ELSET=EALL, MATERIAL=S\n*BOUNDARY\nEDGE, 3, 3\n{nid(0, 0, 0)}, 1, 2\n{nid(2 * n, 0, 0)}, 2, 2\n{step}\n*STATIC\n*DLOAD\n{top}*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")
        assert decks.solve_fast(tmp_path, []) == (0, None)
        w[step] = decks.read_res(tmp_path / "job.res")["displacement", 1, 0][nid(n, n, 1)][2]
    assert w["*STEP"] < 0 and w["*STEP, NLGEOM"] == pytest.approx(w["*STEP"], rel=1e-3)


@pytest.mark.parametrize("dt", [1e-6, 1e-9])
def test_any_time_step(dt):
    """A block pushed at one end, over three time steps: about right for its waves (1e-6 s), and far shorter than any of them."""
    m = test_modal.make_c3d10_block(4, 2, 2, 20.0, 10.0, 10.0)
    ids = lambda f: fmt_ids(m["nset_face"](f))
    r, _ = run_fastsolve(f"*NODE\n{m['nodes_str']}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}*NSET, NSET=A\n{ids('xmin')}*NSET, NSET=B\n{ids('xmax')}"
                         "*MATERIAL, NAME=S\n*ELASTIC\n70000, 0.3\n*DENSITY\n2.7e-9\n*SOLID SECTION, ELSET=EALL, MATERIAL=S\n*BOUNDARY\nA, 1, 3\n"
                         f"*STEP, NLGEOM, INC=100\n*DYNAMIC\n{dt}, {3 * dt}, 1e-15, {dt}\n*CLOAD\nB, 1, 10.\n*NODE FILE\nU\n*END STEP\n")
    assert r.returncode == 0, r.stderr[-500:]
    assert json.loads(r.stdout)["iters"] < 100


def test_support_that_stops_a_moving_beam(tmp_path, monkeypatch):
    """A second step over time holds the end of a vibrating beam in another direction, so nodes that move stop at once. Those
    beside them get accelerations that move them even within the short first increment, in the step solved as a whole too."""
    m = test_modal.make_c3d10_block(20, 3, 3, 100.0, 15.0, 15.0)
    step = ("*DYNAMIC\n1e-5, 0.001, 1e-11, 1e-5\n*CLOAD, AMPLITUDE=A\nB, 2, %g\nB, 3, 6.\nB, 1, 10.\n*NODE FILE, TIME POINTS=TP\nU\n"
            "*EL FILE, TIME POINTS=TP\nS\n*END STEP\n")
    (tmp_path / "job.inp").write_text(
        f"*NODE\n{m['nodes_str']}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}*NSET, NSET=R\n{fmt_ids(m['nset_face']('xmin'))}"
        f"*NSET, NSET=B\n{fmt_ids(m['nset_face']('xmax'))}*MATERIAL, NAME=S\n*ELASTIC\n210000, 0.3\n*DENSITY\n7.85e-9\n"
        "*SOLID SECTION, ELSET=EALL, MATERIAL=S\n*AMPLITUDE, NAME=A\n0, 0, 2e-4, 1\n*TIME POINTS, NAME=TP, GENERATE\n0.0002, 0.001, 0.0002\n"
        "*BOUNDARY\nR, 1, 2\n*STEP, INC=1000\n" + step % 4 + "*STEP, INC=1000\n*BOUNDARY, OP=NEW, FIXED\nR, 2, 3\n" + step % -3)
    res = []
    for whole in ("1", "0"):
        monkeypatch.setenv("FS_NL_TIME_BASIS", whole)
        assert decks.solve_fast(tmp_path, []) == (0, None)
        res.append(decks.read_res(tmp_path / "job.res"))
    keys = [k for k in res[1] if k[0] == "stress"]
    rms = lambda d: np.sqrt(np.mean(np.square(d)))
    top = max(rms(np.array(list(res[1][k].values()))) for k in keys)
    assert len(keys) == 10
    for k in keys:
        assert rms(np.array(list(res[0][k].values())) - np.array(list(res[1][k].values()))) < 1e-3 * top, k


def test_part_that_nothing_holds_is_named():
    """A block free along z and pushed that way: without contact the step ends at once with that reason. Before a contact that is
    still open it is cut back to the end first, since a contact may close, and the reason comes with the last cutback."""
    n, e, nid, _ = make_c3d10_block(2, 1, 1, 2.0, 1.0, 1.0)
    guide = [nid(i, j, k) for i in (0, 4) for j in (0, 2) for k in (0, 2)]
    r, _ = run_fastsolve(f"*NODE\n{n}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{e}*NSET, NSET=GUIDE\n{fmt_ids(guide)}*MATERIAL, NAME=S\n*ELASTIC\n10000, 0.3\n"
                         f"*SOLID SECTION, ELSET=EALL, MATERIAL=S\n*BOUNDARY\nGUIDE, 1, 2\n*STEP, NLGEOM\n*STATIC\n0.25, 1.0\n*CLOAD\n{nid(4, 1, 1)}, 3, -20.0\n"
                         "*NODE FILE\nU\n*END STEP\n")
    assert r.returncode == 1 and "nonlinear step 1: The part is not held: it can still move along z" in r.stderr, r.stderr
    assert "did not converge" not in r.stderr and "contact that is still open" not in r.stderr, r.stderr
    r, _ = run_fastsolve(_make_two_contact_blocks(gap=0.01, load_mode="force", fz_total=-50.0))
    assert r.returncode == 1 and "did not converge" in r.stderr, r.stderr
    assert "A part of the model is not held (the one with node 5001): it can still move along z" in r.stderr, r.stderr
    assert "A contact that is still open does not hold it." in r.stderr, r.stderr


def _loaded_foot(foot_follows, step, moved=0.0, nodes=False, corners=False, half=False):
    """A plate whose two end faces are held, and a foot tied to one of them. The follower side of the *TIE is the foot,
    or the held face (nodes: as a surface of nodes; corners: supports hold only the corners of its elements, and only those are in it).
    foot_follows None: no tie, supports hold the foot itself.
    half: supports hold only the half y <= 2 of the glued face, and with foot_follows None the same half of the foot, whose tie to the rest stays."""
    plate = test_modal.make_c3d10_block(2, 2, 2, 8.0, 4.0, 3.0)
    foot = test_modal.make_c3d10_block(3, 1, 1, 8.0, 4.0, 3.0, origin=(8.0, 0.0, 0.0), node_off=plate["n_nodes"], elem_off=plate["n_elems"])
    face = lambda m, at: "".join(f"{e}, S{f}\n" for e, f in m["faces"][at])
    glued = plate["nset_face"]("xmax")
    if corners:
        at = {int(v[0]): (float(v[2]) / 2.0, float(v[3]) / 1.5) for v in (l.split(",") for l in plate["nodes_str"].splitlines())}
        glued = [k for k in glued if all(x == int(x) for x in at[k])]
    low = lambda m, ids: [k for k in ids if not half or {int(v[0]): float(v[2]) for v in (l.split(",") for l in m["nodes_str"].splitlines())}[k] < 2.001]
    side = (f"*NSET, NSET=NP\n{fmt_ids(glued)}*SURFACE, NAME=SP, TYPE=NODE\nNP\n" if nodes else
            f"*SURFACE, NAME=SP, TYPE=ELEMENT\n{face(plate, 'xmax')}")
    return (
        f"*NODE\n{plate['nodes_str']}{foot['nodes_str']}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{plate['elems_str']}{foot['elems_str']}"
        f"*NSET, NSET=FIX\n{fmt_ids(plate['nset_face']('xmin') + low(plate, glued) + (low(foot, foot['nset_face']('xmin')) if foot_follows is None else []))}*NSET, NSET=TIP\n{fmt_ids(foot['nset_face']('xmax'))}"
        f"{side}*SURFACE, NAME=SF, TYPE=ELEMENT\n{face(foot, 'xmin')}"
        f"{'' if foot_follows is None and not half else '*TIE, NAME=T1, POSITION TOLERANCE=0.1' + chr(10) + ('SF, SP' if foot_follows else 'SP, SF') + chr(10)}"
        "*MATERIAL, NAME=M1\n*ELASTIC\n10000.0, 0.3\n*DENSITY\n7.85e-9\n*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n*BOUNDARY\nFIX, 1, 3\n"
        f"{step[0]}{f'*BOUNDARY{chr(10)}FIX, 3, 3, {moved}{chr(10)}' if moved else ''}{step[1]}*END STEP\n"
    ), foot


_FOOT_LOAD = "*CLOAD\nTIP, 1, -1.0\nTIP, 3, 0.7\n*NODE FILE\nU\n*EL FILE\nS\n"


@pytest.mark.parametrize("moved", [0.0, 0.1])
@pytest.mark.parametrize("head", ["*STEP\n*STATIC\n", "*STEP, NLGEOM\n*STATIC\n0.5, 1.0\n"], ids=["linear", "nlgeom"])
def test_loaded_foot_on_a_held_face(tmp_path, head, moved):
    """A foot glued only to nodes that supports hold. A held node follows no tie: where the follower side of a *TIE is held, the other
    side follows it, so both orders of the sides give the answer of the foot that supports hold itself, and CalculiX's for that. The
    held side may be a surface of nodes, too."""
    step, res = (head, _FOOT_LOAD), []
    frd, _ = run_ccx(_loaded_foot(None, step, moved)[0])
    for foot_follows, nodes in ((None, False), (True, False), (False, False), (False, True)):
        deck, foot = _loaded_foot(foot_follows, step, moved, nodes)
        r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
        assert r.returncode == 0, r.stderr
        j = json.loads(r.stdout)
        assert j["u_err_rel"] < 1e-3 and j["vm_peak_err_rel"] < 1e-3, (foot_follows, nodes, j["u_err_rel"], j["vm_peak_err_rel"])
        (tmp_path / "job.inp").write_text(deck)
        assert decks.solve_fast(tmp_path, ["reactions"], "--tol", "1e-7") == (0, None)
        R = decks.read_res(tmp_path / "job.res")
        res.append(R)
        last = max(k[1:] for k in R if k[0] == "reactions")
        tip = foot["nset_face"]("xmax") # a loaded node counts its load
        total, n = sum(v for k, v in R["reactions", *last].items() if k not in tip), len(tip)
        assert np.abs(total - n * np.array([1.0, 0.0, -0.7])).max() < 1e-3 * n, total
    for name in ("displacement", "stress"):
        last = max(k[1:] for k in res[0] if k[0] == name)
        a = res[0][name, *last]
        top = max(np.abs(v).max() for v in a.values())
        for b in (r[name, *last] for r in res[1:]):
            assert max(np.abs(a[k] - b[k]).max() for k in a) < 1e-3 * top, name


@pytest.mark.parametrize("moved", [0.0, 0.1])
@pytest.mark.parametrize("head", ["*STEP\n*STATIC\n", "*STEP, NLGEOM\n*STATIC\n0.5, 1.0\n"], ids=["linear", "nlgeom"])
def test_loaded_foot_on_a_half_held_face(head, moved):
    """Supports hold half of the glued face. There the foot follows it, the free nodes of the face follow the foot, and those next to
    the line between hang on nodes of the foot that follow the held ones. The answer is CalculiX's for a foot whose
    nodes on that half are held themselves."""
    step = (head, _FOOT_LOAD)
    ref = _loaded_foot(None, step, moved, half=True)[0]
    frd, _ = run_ccx(ref)
    for deck, note in ((ref, False), (_loaded_foot(False, step, moved, half=True)[0], True), (_loaded_foot(False, step, moved, nodes=True, half=True)[0], True)):
        r, _ = run_fastsolve(deck, "--tol", "1e-7", "--frd", frd)
        assert r.returncode == 0, r.stderr
        assert not note or "CalculiX drops this connection" in r.stderr, r.stderr
        j = json.loads(r.stdout)
        assert j["u_err_rel"] < 1e-3 and j["vm_peak_err_rel"] < 1e-3, (note, j["u_err_rel"], j["vm_peak_err_rel"])


@pytest.mark.parametrize("step,key", [
    (("*STEP\n*BUCKLE\n2\n", "*CLOAD\nTIP, 1, -1.0\n*NODE FILE\nU\n"), "buckling_factors"),
    (("*STEP\n*FREQUENCY\n4\n", "*NODE FILE\nU\n"), "eigenvalues"),
], ids=["buckle", "modes"])
def test_foot_on_a_held_face_buckles_and_swings(step, key):
    val = []
    for foot_follows in (True, False):
        r, _ = run_fastsolve(_loaded_foot(foot_follows, step)[0])
        assert r.returncode == 0, r.stderr
        val.append(np.array(json.loads(r.stdout)[key], float))
    assert len(val[0]) and np.abs(val[1] / val[0] - 1).max() < 1e-4, val


@pytest.mark.parametrize("head", ["*STEP\n*STATIC\n", "*STEP, NLGEOM\n*STATIC\n0.5, 1.0\n"], ids=["linear", "nlgeom"])
def test_foot_that_only_held_nodes_would_follow_is_refused(head):
    """Supports hold no whole face of the follower side, so there is nothing the foot could follow: an error, not a displacement."""
    r, _ = run_fastsolve(_loaded_foot(False, (head, _FOOT_LOAD), nodes=True, corners=True)[0])
    assert r.returncode == 1 and "is not held" in r.stderr and "Hold the whole face, or take the support off the glued face." in r.stderr, (r.returncode, r.stderr)


@pytest.mark.parametrize("nu,limit", [("0.3", ("--maxiter", "5")), ("0.4999", ())], ids=["few_iterations", "nearly_incompressible"])
def test_perturbation_step_that_the_iteration_does_not_reach(nu, limit):
    """A thin plate bent by its end in a perturbation step of its own: the answer of the plain linear step, not where the iteration happened to stop."""
    nodes, elems, nid, _ = make_c3d10_block(24, 24, 2, 100.0, 100.0, 0.5)
    face = lambda i: fmt_ids([nid(i, j, k) for j in range(49) for k in range(5)])
    text = (f"*NODE\n{nodes}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{elems}*NSET, NSET=FIX\n{face(0)}*NSET, NSET=END\n{face(48)}*MATERIAL, NAME=M\n*ELASTIC\n210000, {nu}\n"
            "*SOLID SECTION, ELSET=EALL, MATERIAL=M\n*BOUNDARY\nFIX, 1, 3\n*STEP%s\n*STATIC\n*CLOAD\nEND, 3, -1.0\n*NODE FILE\nU\n*END STEP\n")
    (r, _), (p, _) = run_fastsolve(text % ""), run_fastsolve(text % ", PERTURBATION", *limit)
    assert r.returncode == p.returncode == 0, r.stderr + p.stderr
    want, got = json.loads(r.stdout)["u_max"][0], json.loads(p.stdout)["u_max"][0]
    print(want, got)
    assert abs(got / want - 1) < 1e-3, (want, got)


def test_more_loose_bodies_than_the_contact_space_holds(monkeypatch):
    """Seven loose blocks on a fixed one bring 42 motions of their own: with room for 30 directions the solve goes on without that space and gives the same answer."""
    nodes, elems, nid, _ = make_c3d10_block(2, 2, 2, 10.0, 10.0, 10.0)
    N, E = [[float(v) for v in l.split(",")] for l in nodes.splitlines()], [[int(v) for v in l.split(",")] for l in elems.splitlines()]
    side = lambda k: [(e[0], f + 1) for e in E for f, c in enumerate(((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))) if all((e[1 + i] - 1) % 5 == k for i in c)]
    level = lambda b, k: fmt_ids([nid(i, j, k) + 1000 * b for i in range(5) for j in range(5)])
    text = "*NODE\n" + "".join(f"{int(n) + 1000 * b}, {x:.12g}, {y:.12g}, {z + 10 * b:.12g}\n" for b in range(8) for n, x, y, z in N)
    text += "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + "".join(", ".join(str(v + 1000 * b) for v in e) + "\n" for b in range(8) for e in E)
    text += f"*NSET, NSET=FIX\n{level(0, 0)}*NSET, NSET=TOP\n{level(7, 4)}"
    text += "".join(f"*SURFACE, NAME={name}{b}, TYPE=ELEMENT\n" + "".join(f"{e + 1000 * b}, S{f}\n" for e, f in side(k)) for b in range(8) for name, k in (("LOW", 0), ("UP", 4)))
    text += "*MATERIAL, NAME=M\n*ELASTIC\n210000, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=M\n*SURFACE INTERACTION, NAME=I\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1e6\n*FRICTION\n0.3, 1e5\n"
    text += "".join(f"*CONTACT PAIR, INTERACTION=I, TYPE=SURFACE TO SURFACE\nLOW{b}, UP{b - 1}\n" for b in range(1, 8))
    text += "*BOUNDARY\nFIX, 1, 3\n*STEP\n*STATIC\n1., 1.\n*CLOAD\nTOP, 3, -100.\nTOP, 1, 1.\n*NODE FILE\nU\n*END STEP\n"
    monkeypatch.setenv("FS_RC_SYM_IT", "0")
    u = []
    for room in ("320", "30"):
        monkeypatch.setenv("FS_RC_CAP", room)
        r, _ = run_fastsolve(text)
        assert r.returncode == 0, (room, r.returncode, r.stderr)
        u.append(json.loads(r.stdout)["u_max"][0])
    print(u)
    assert abs(u[1] / u[0] - 1) < 1e-3, u


def _yielding_cantilever(load, plastic="250, 0\n", step="*STEP, INC=40"):
    """8 x 1 x 1, clamped at one end, no strain hardening; load: the force on the tip as a share of the hinge load sy b h^2 / (4 L)"""
    nodes, elems, nid, _ = make_c3d10_block(8, 1, 2, 8.0, 1.0, 1.0)
    face = lambda i: [nid(i, j, k) for j in range(3) for k in range(5)]
    return (f"*NODE\n{nodes}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{elems}*NSET, NSET=FIX\n" + "".join(f"{n}\n" for n in face(0))
            + f"*MATERIAL, NAME=M\n*ELASTIC\n200000, 0.3\n*PLASTIC\n{plastic}*SOLID SECTION, ELSET=EALL, MATERIAL=M\n*BOUNDARY\nFIX, 1, 3\n{step}\n*STATIC\n0.1, 1., 1e-5, 0.5\n*CLOAD\n"
            + "".join(f"{n}, 3, {-load * 250 / 32 / 15:.9g}\n" for n in face(16)) + "*NODE FILE\nU\n*END STEP\n")


def _pushed_block(side):
    """A block pressed on a floor with 200 N (friction holds 50 N), then pushed with `side` N"""
    text = _make_two_contact_blocks(
        n1_div=(5, 4, 1), n2_div=(4, 2, 2), size1=(32.0, 24.0, 6.0), size2=(20.0, 10.0, 10.0), offset2=(6.0, 7.0), contact_type="NODE TO SURFACE",
        po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1e4\n*FRICTION\n0.25, 1e5\n", load_mode="force", E1=200000.0, E2=200000.0)
    deck = text[:text.index("*STEP")].replace("TOP2, 1, 2\n", "")
    top = [int(n) for n in deck.split("NSET=TOP2\n")[1].split("*")[0].replace(",", " ").split()]
    for a in (0.0, side):
        deck += "*STEP, INC=200\n*STATIC\n1., 1., 0.003, 1.\n*CLOAD\n" + "".join(f"{n}, 1, {a / len(top):.12g}\n{n}, 3, {-200 / len(top):.12g}\n" for n in top) + "*NODE FILE\nU\n*END STEP\n"
    return deck


@pytest.mark.parametrize("deck, limit, words, most", [
    (_yielding_cantilever(1.5), 0.8638, "Whole sections yield there", 90), (_pushed_block(62.5), 0.8, "The parts slide past each other there", 100)], ids=["yields", "slides"])
def test_load_above_the_limit_is_named(deck, limit, words, most):
    """A load that no balance can carry: the run says so and at which share of the load, and does not halve its increments down to the
    smallest one first (115 and 124 Newton iterations before, and only "did not converge"). The hinge comes at 0.8638 of the load
    (found with increments down to 1e-5), friction holds 50 of the 62.5 N."""
    r, _ = run_fastsolve(deck, "--verbose")
    said = re.search(r"no balance above the limit load at t=\S+ balanced at ([\d.]+) % of the load, not at ([\d.]+) %", r.stderr)
    assert r.returncode == 1 and said and words in r.stderr, r.stderr[-1500:]
    low, high = (float(v) / 100 for v in said.groups())
    assert 0.99 * limit < low < 1.001 * limit and low < high < 1.01 * low, (low, high)
    assert len(re.findall(r"it \d+: rel_r", r.stderr)) < most


def test_steps_grow_when_the_increments_would_run_out():
    """Past the hinge load large displacements let the cantilever carry more, slowly: at the short steps found at the hinge, INC=40 ended
    at 97 % of the load. The steps now grow, and the bending is that of a run with as many increments as it likes."""
    u = []
    for inc in (40, 400):
        r, d = run_fastsolve(_yielding_cantilever(1.42, step=f"*STEP, INC={inc}, NLGEOM"), "--write-u", "@/u.f64")
        assert r.returncode == 0, r.stderr
        u.append(np.fromfile(os.path.join(d, "u.f64")))
    assert abs(u[0] - u[1]).max() < 2e-3 * abs(u[1]).max()  # 0.12 %: with INC=40 half of what is left is kept for cutbacks, so the steps are longer


@pytest.mark.parametrize("deck", [_yielding_cantilever(1.2), _yielding_cantilever(1.5, "250, 0\n1250, 0.5\n"), _pushed_block(48.0)], ids=["below", "hardens", "holds"])
def test_load_below_the_limit_is_carried(deck):
    """Close to the limit load, or soft because the metal hardens slowly: no reason to stop"""
    r, _ = run_fastsolve(deck)
    assert r.returncode == 0, r.stderr
