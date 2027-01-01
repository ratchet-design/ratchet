"""Thermal FEA solver & CalculiX (ccx.exe) verification suite for fastsolve.

Run:
    python -m pytest -q fastsolve/tests/test_thermal.py
"""
import json
import os
import struct
import subprocess
import pytest

from test_modal import BUILD, run_fastsolve
from test_nonlinear import run_ccx

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT_EXE = os.path.join(BUILD, "fastsolve_thermal_tests.exe" if os.name == "nt" else "fastsolve_thermal_tests")


def make_c3d10_block(nx, ny, nz, Lx, Ly, Lz, x0=0.0, y0=0.0, z0=0.0, node_off=0, elem_off=0):
    """Build a structured hex mesh split into 6 C3D10 Kuhn tets per hex (positive Jacobians, conforming)."""
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1

    def nid(i, j, k):
        return node_off + (i * gy + j) * gz + k + 1

    def coord(i, j, k):
        return (
            x0 + Lx * i / (gx - 1),
            y0 + Ly * j / (gy - 1),
            z0 + Lz * k / (gz - 1),
        )

    nodes = []
    for i in range(gx):
        for j in range(gy):
            for k in range(gz):
                x, y, z = coord(i, j, k)
                nodes.append(f"{nid(i, j, k)}, {x:.12g}, {y:.12g}, {z:.12g}\n")

    KUHN = [
        ((0, 0, 0), (2, 0, 0), (2, 2, 0), (2, 2, 2)),
        ((0, 0, 0), (2, 0, 0), (2, 0, 2), (2, 2, 2)),
        ((0, 0, 0), (0, 2, 0), (2, 2, 0), (2, 2, 2)),
        ((0, 0, 0), (0, 2, 0), (0, 2, 2), (2, 2, 2)),
        ((0, 0, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2)),
        ((0, 0, 0), (0, 0, 2), (0, 2, 2), (2, 2, 2)),
    ]
    FACE_CORNERS = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]

    elems = []
    elem_meta = []
    eid = elem_off
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for tet in KUHN:
                    pts = [(2 * ix + a[0], 2 * iy + a[1], 2 * iz + a[2]) for a in tet]
                    pa, pb, pc, pd = (coord(*p) for p in pts)
                    u = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
                    v = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
                    w = (pd[0] - pa[0], pd[1] - pa[1], pd[2] - pa[2])
                    det = (
                        u[0] * (v[1] * w[2] - v[2] * w[1])
                        - u[1] * (v[0] * w[2] - v[2] * w[0])
                        + u[2] * (v[0] * w[1] - v[1] * w[0])
                    )
                    if det < 0:
                        pts[1], pts[2] = pts[2], pts[1]
                    n0, n1, n2, n3 = pts

                    def mid(p, q):
                        return nid((p[0] + q[0]) // 2, (p[1] + q[1]) // 2, (p[2] + q[2]) // 2)

                    eid += 1
                    conn = [
                        nid(*n0), nid(*n1), nid(*n2), nid(*n3),
                        mid(n0, n1), mid(n1, n2), mid(n2, n0),
                        mid(n0, n3), mid(n1, n3), mid(n2, n3),
                    ]
                    elems.append(f"{eid}, " + ", ".join(map(str, conn)) + "\n")
                    faces = {"x0": [], "x1": [], "y0": [], "y1": [], "z0": [], "z1": []}
                    for fi, (c0, c1, c2) in enumerate(FACE_CORNERS):
                        cpts = (pts[c0], pts[c1], pts[c2])
                        for a, last in enumerate((gx - 1, gy - 1, gz - 1)):
                            for side, at in (("0", 0), ("1", last)):
                                if all(p[a] == at for p in cpts):
                                    faces["xyz"[a] + side].append(fi + 1)
                    elem_meta.append({"eid": eid, "ix": ix, "iy": iy, "iz": iz, "faces": faces})

    return "".join(nodes), "".join(elems), nid, elem_meta, (gx, gy, gz)


def nset_plane(name, nid, dims, axis, idx):
    assert axis == 0
    _, gy, gz = dims
    return f"*NSET, NSET={name}\n" + "".join(f"{nid(idx, j, k)}\n" for j in range(gy) for k in range(gz))


def surface_from_meta(name, elem_meta, side):
    out = [f"*SURFACE, NAME={name}, TYPE=ELEMENT\n"]
    for em in elem_meta:
        for fi in em["faces"][side]:
            out.append(f"{em['eid']}, S{fi}\n")
    return "".join(out)


def face_rows_from_meta(elem_meta, side, prefix, tail):
    out = []
    for em in elem_meta:
        for fi in em["faces"][side]:
            out.append(f"{em['eid']}, {prefix}{fi}, {tail}\n")
    return "".join(out)


def verify_vs_ccx(deck_text, extra_args=(), tol_T=1e-4, tol_hfl=1e-3, check_hfl=True):
    frd, _ = run_ccx(deck_text)
    r, d = run_fastsolve(deck_text, "--frd", frd, *extra_args)
    assert r.returncode == 0, f"fastsolve failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    j = json.loads(r.stdout)
    assert j["physics"] == "thermal"
    assert j["T_err_rel"] < tol_T, f"T_err_rel={j['T_err_rel']} >= {tol_T} (abs={j['T_err_abs']}), json={j}"
    if check_hfl:
        assert "hfl_err_rel" in j, f"missing hfl_err_rel in json: {j}"
        assert j["hfl_err_rel"] < tol_hfl, f"hfl_err_rel={j['hfl_err_rel']} >= {tol_hfl}, json={j}"
    return j, d


def test_cpp_thermal_unit_tests():
    assert os.path.exists(UNIT_EXE), f"missing {UNIT_EXE}"
    r = subprocess.run([UNIT_EXE], capture_output=True, text=True)
    assert r.returncode == 0, f"thermal_unit_tests failed:\n{r.stdout}\n{r.stderr}"
    assert "0 failure(s)" in r.stdout


def test_steady_linear_iso_dflux_cflux_hfl():
    nodes, elems, nid, meta, dims = make_c3d10_block(3, 2, 2, 1.5, 0.8, 0.6)
    gx, gy, gz = dims
    s_x1 = surface_from_meta("SX1", meta, "x1")
    s_z1_rows = face_rows_from_meta(meta, "z1", "S", "450.0")
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + nset_plane("NX0", nid, dims, 0, 0)
        + s_x1
        + "*MATERIAL, NAME=AL\n"
        + "*CONDUCTIVITY\n180.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=AL\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 25.0\n"
        + "*CFLUX\n" + f"{nid(gx - 1, gy // 2, gz // 2)}, 11, 12.5\n"
        + "*DFLUX\nEALL, BF, 2500.0\nSX1, S, 800.0\n" + s_z1_rows
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    )
    j, _ = verify_vs_ccx(deck, extra_args=("--tol", "1e-9"), tol_T=1e-5, tol_hfl=1e-4)
    assert j["steady_state"] is True
    assert j["nonlinear"] is False
    assert j["newton_iters"] == 1


def test_steady_linear_ortho():
    nodes, elems, nid, meta, dims = make_c3d10_block(3, 2, 2, 1.0, 0.8, 0.6)
    s_y1 = surface_from_meta("SY1", meta, "y1")
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + nset_plane("NX0", nid, dims, 0, 0)
        + nset_plane("NX1", nid, dims, 0, dims[0] - 1)
        + s_y1
        + "*MATERIAL, NAME=COMP\n"
        + "*CONDUCTIVITY, TYPE=ORTHO\n12.0, 45.0, 110.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=COMP\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 20.0\nNX1, 11, 11, 120.0\n"
        + "*DFLUX\nEALL, BF, 1800.0\nSY1, S, -600.0\n"
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    )
    j, _ = verify_vs_ccx(deck, extra_args=("--tol", "1e-9"), tol_T=1e-5, tol_hfl=1e-4)
    assert j["steady_state"] is True
    assert j["nonlinear"] is False


def test_steady_multi_material():
    nodes, elems, nid, meta, dims = make_c3d10_block(4, 2, 2, 2.0, 0.6, 0.6)
    e1 = [str(em["eid"]) for em in meta if em["ix"] < 2]
    e2 = [str(em["eid"]) for em in meta if em["ix"] >= 2]
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*ELSET, ELSET=EL1\n" + "\n".join(e1) + "\n"
        + "*ELSET, ELSET=EL2\n" + "\n".join(e2) + "\n"
        + nset_plane("NX0", nid, dims, 0, 0)
        + nset_plane("NX1", nid, dims, 0, dims[0] - 1)
        + "*MATERIAL, NAME=CU\n*CONDUCTIVITY\n380.0\n"
        + "*MATERIAL, NAME=SS\n*CONDUCTIVITY\n16.0\n"
        + "*SOLID SECTION, ELSET=EL1, MATERIAL=CU\n"
        + "*SOLID SECTION, ELSET=EL2, MATERIAL=SS\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 10.0\nNX1, 11, 11, 210.0\n"
        + "*DFLUX\nEL1, BF, 3000.0\n"
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    )
    verify_vs_ccx(deck, extra_args=("--tol", "1e-9"), tol_T=1e-5, tol_hfl=1e-4)


def test_film_face_and_surface_with_amplitudes():
    nodes, elems, nid, meta, dims = make_c3d10_block(3, 2, 2, 1.2, 0.6, 0.5)
    s_x1 = surface_from_meta("SX1", meta, "x1")
    f_x1_rows = face_rows_from_meta(meta, "x1", "F", "20.0, 40.0")
    f_z1_rows = face_rows_from_meta(meta, "z1", "F", "30.0, 25.0")
    common = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + nset_plane("NX0", nid, dims, 0, 0)
        + s_x1
        + "*MATERIAL, NAME=M1\n"
        + "*CONDUCTIVITY\n45.0\n"
        + "*DENSITY\n7800.0\n"
        + "*SPECIFIC HEAT\n480.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\n"
        + "".join(f"{i}, 20.0\n" for i in range(1, dims[0] * dims[1] * dims[2] + 1))
        + "*AMPLITUDE, NAME=ASINK\n0.0, 1.0, 10.0, 2.5\n"
        + "*AMPLITUDE, NAME=AHCOEFF\n0.0, 0.5, 10.0, 1.8\n"
        + "*STEP\n*HEAT TRANSFER, DIRECT\n2.0, 10.0\n"
        + "*BOUNDARY\nNX0, 11, 11, 150.0\n"
    )
    tail = "*FILM\n" + f_z1_rows + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    deck_ccx = common + "*FILM, AMPLITUDE=ASINK, FILM AMPLITUDE=AHCOEFF\n" + f_x1_rows + tail
    deck_surf = common + "*FILM, AMPLITUDE=ASINK, FILM AMPLITUDE=AHCOEFF\nSX1, F, 20.0, 40.0\n" + tail
    j, _ = verify_vs_ccx(deck_ccx, extra_args=("--tol", "1e-9"), tol_T=1e-4, tol_hfl=5e-4)
    assert j["steady_state"] is False
    assert j["increments"] == 5
    # Verify surface-shorthand F matches explicit F1..F4 identically
    r_f, d_f = run_fastsolve(deck_ccx, "--tol", "1e-10", "--write-t", "@/T.bin")
    r_s, d_s = run_fastsolve(deck_surf, "--tol", "1e-10", "--write-t", "@/T.bin")
    assert r_f.returncode == 0 and r_s.returncode == 0
    n_tot = dims[0] * dims[1] * dims[2]
    Tf = struct.unpack(f"{n_tot}d", open(os.path.join(d_f, "T.bin"), "rb").read())
    Ts = struct.unpack(f"{n_tot}d", open(os.path.join(d_s, "T.bin"), "rb").read())
    assert max(abs(a - b) for a, b in zip(Tf, Ts)) < 1e-11


@pytest.mark.parametrize("abs_zero,T_bc,T_sink", [(-273.15, 250.0, 25.0), (0.0, 600.0, 300.0)])
def test_steady_radiate(abs_zero, T_bc, T_sink):
    nodes, elems, nid, meta, dims = make_c3d10_block(3, 2, 2, 1.0, 0.5, 0.5)
    s_x1 = surface_from_meta("SX1", meta, "x1")
    r_x1_rows = face_rows_from_meta(meta, "x1", "R", f"{T_sink}, 0.85")
    r_z1_rows = face_rows_from_meta(meta, "z1", "R", f"{T_sink}, 0.75")
    common = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + nset_plane("NX0", nid, dims, 0, 0)
        + s_x1
        + f"*PHYSICAL CONSTANTS, ABSOLUTE ZERO={abs_zero}, STEFAN BOLTZMANN=5.670374e-8\n"
        + "*MATERIAL, NAME=M1\n*CONDUCTIVITY\n15.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + f"*BOUNDARY\nNX0, 11, 11, {T_bc}\n"
    )
    deck_ccx = common + "*RADIATE\n" + r_x1_rows + r_z1_rows + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    deck_surf = common + f"*RADIATE\nSX1, R, {T_sink}, 0.85\n" + r_z1_rows + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    j, _ = verify_vs_ccx(deck_ccx, extra_args=("--tol", "1e-9"), tol_T=5e-4, tol_hfl=2e-3)
    assert j["nonlinear"] is True
    assert j["newton_iters"] >= 2
    r_f, d_f = run_fastsolve(deck_ccx, "--tol", "1e-10", "--write-t", "@/T.bin")
    r_s, d_s = run_fastsolve(deck_surf, "--tol", "1e-10", "--write-t", "@/T.bin")
    assert r_f.returncode == 0 and r_s.returncode == 0
    n_tot = dims[0] * dims[1] * dims[2]
    Tf = struct.unpack(f"{n_tot}d", open(os.path.join(d_f, "T.bin"), "rb").read())
    Ts = struct.unpack(f"{n_tot}d", open(os.path.join(d_s, "T.bin"), "rb").read())
    assert max(abs(a - b) for a, b in zip(Tf, Ts)) < 1e-11


def test_nonlinear_k_and_cp_transient():
    nodes, elems, nid, meta, dims = make_c3d10_block(3, 2, 2, 1.0, 0.5, 0.5)
    n_tot = dims[0] * dims[1] * dims[2]
    s_x1 = surface_from_meta("SX1", meta, "x1")
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + nset_plane("NX0", nid, dims, 0, 0)
        + s_x1
        + "*MATERIAL, NAME=NL\n"
        + "*CONDUCTIVITY\n15.0, 0.0\n45.0, 200.0\n75.0, 500.0\n"
        + "*DENSITY\n2700.0\n"
        + "*SPECIFIC HEAT\n800.0, 0.0\n1100.0, 300.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=NL\n"
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\n"
        + "".join(f"{i}, 25.0\n" for i in range(1, n_tot + 1))
        + "*AMPLITUDE, NAME=RAMP\n0.0, 0.25, 20.0, 1.0\n"
        + "*STEP\n*HEAT TRANSFER, DIRECT\n2.5, 20.0\n"
        + "*BOUNDARY, AMPLITUDE=RAMP\nNX0, 11, 11, 200.0\n"
        + "*DFLUX\nSX1, S, 1500.0\n"
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    )
    j, _ = verify_vs_ccx(deck, extra_args=("--tol", "1e-8"), tol_T=1e-3, tol_hfl=3e-3)
    assert j["nonlinear"] is True
    assert j["steady_state"] is False
    assert j["increments"] == 8


def test_transient_adaptive_deltmx():
    nodes, elems, nid, meta, dims = make_c3d10_block(3, 2, 2, 1.0, 0.5, 0.5)
    n_tot = dims[0] * dims[1] * dims[2]
    f_x1_rows = face_rows_from_meta(meta, "x1", "F", "20.0, 30.0")
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + nset_plane("NX0", nid, dims, 0, 0)
        + "*MATERIAL, NAME=ST\n"
        + "*CONDUCTIVITY\n35.0\n"
        + "*DENSITY\n7800.0\n"
        + "*SPECIFIC HEAT\n500.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=ST\n"
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\n"
        + "".join(f"{i}, 20.0\n" for i in range(1, n_tot + 1))
        + "*STEP\n*HEAT TRANSFER, DELTMX=15.0\n10.0, 100.0, 0.1, 25.0\n"
        + "*BOUNDARY\nNX0, 11, 11, 220.0\n"
        + "*FILM\n" + f_x1_rows
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    )
    j, _ = verify_vs_ccx(deck, extra_args=("--tol", "1e-8"), tol_T=5e-3, tol_hfl=1.5e-2)
    assert j["steady_state"] is False
    assert j["increments"] >= 5


def test_multistep_op_mod_op_new_and_amplitudes():
    nodes, elems, nid, meta, dims = make_c3d10_block(3, 2, 2, 1.0, 0.5, 0.5)
    s_x1 = surface_from_meta("SX1", meta, "x1")
    f_x1_s1 = face_rows_from_meta(meta, "x1", "F", "20.0, 25.0")
    f_x1_s3 = face_rows_from_meta(meta, "x1", "F", "30.0, 60.0")
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + nset_plane("NX0", nid, dims, 0, 0)
        + s_x1
        + "*MATERIAL, NAME=M1\n"
        + "*CONDUCTIVITY\n50.0\n"
        + "*DENSITY\n7800.0\n"
        + "*SPECIFIC HEAT\n450.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*AMPLITUDE, NAME=ASTEP\n0.0, 0.5, 1.0, 1.5\n"
        + "*AMPLITUDE, NAME=ATOT, TIME=TOTAL TIME\n0.0, 1.0, 1.0, 1.0, 11.0, 2.0\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 50.0\n"
        + "*DFLUX, AMPLITUDE=ASTEP\nSX1, S, 1000.0\n"
        + "*FILM, AMPLITUDE=ATOT\n" + f_x1_s1
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
        + "*STEP\n*HEAT TRANSFER, DIRECT\n2.0, 10.0\n"
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY, OP=NEW\nNX0, 11, 11, 80.0\n"
        + "*DFLUX, OP=NEW\nSX1, S, -400.0\n"
        + "*FILM, OP=NEW\n" + f_x1_s3
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    )
    j, _ = verify_vs_ccx(deck, extra_args=("--tol", "1e-9"), tol_T=5e-4, tol_hfl=2e-3)
    assert j["n_steps"] == 3
    assert len(j["T_err_rel_per_step"]) == 3
    assert max(j["T_err_rel_per_step"]) < 5e-4


def test_assembly_tie_steady_and_transient():
    n1, e1, nid1, m1, d1 = make_c3d10_block(2, 2, 2, 1.0, 0.6, 0.6, x0=0.0, node_off=0, elem_off=0)
    n2, e2, nid2, m2, d2 = make_c3d10_block(2, 2, 2, 1.0, 0.6, 0.6, x0=1.0, node_off=1000, elem_off=1000)
    deck = (
        "*NODE\n" + n1 + n2
        + "*ELEMENT, TYPE=C3D10, ELSET=E1\n" + e1
        + "*ELEMENT, TYPE=C3D10, ELSET=E2\n" + e2
        + nset_plane("NX0", nid1, d1, 0, 0)
        + nset_plane("NX2", nid2, d2, 0, d2[0] - 1)
        + surface_from_meta("S1R", m1, "x1")
        + surface_from_meta("S2L", m2, "x0")
        + "*TIE, NAME=T1, POSITION TOLERANCE=0.05\nS2L, S1R\n"
        + "*MATERIAL, NAME=M1\n*CONDUCTIVITY\n120.0\n*DENSITY\n2700.0\n*SPECIFIC HEAT\n900.0\n"
        + "*MATERIAL, NAME=M2\n*CONDUCTIVITY\n30.0\n*DENSITY\n7800.0\n*SPECIFIC HEAT\n460.0\n"
        + "*SOLID SECTION, ELSET=E1, MATERIAL=M1\n"
        + "*SOLID SECTION, ELSET=E2, MATERIAL=M2\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 100.0\nNX2, 11, 11, 20.0\n"
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
        + "*STEP\n*HEAT TRANSFER, DIRECT\n5.0, 20.0\n"
        + "*BOUNDARY\nNX0, 11, 11, 200.0\n"
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    )
    j, _ = verify_vs_ccx(deck, extra_args=("--tol", "1e-9"), tol_T=1e-3, tol_hfl=5e-3)
    assert j["n_steps"] == 2


@pytest.mark.parametrize("pair_type,nl_gap", [
    ("SURFACE TO SURFACE", False),
    ("SURFACE TO SURFACE", True),
    ("NODE TO SURFACE", False),
])
def test_gap_conductance_sts_and_nts(pair_type, nl_gap):
    n1, e1, nid1, m1, d1 = make_c3d10_block(2, 2, 2, 1.0, 0.6, 0.6, x0=0.0, node_off=0, elem_off=0)
    n2, e2, nid2, m2, d2 = make_c3d10_block(2, 2, 2, 1.0, 0.6, 0.6, x0=1.0, node_off=1000, elem_off=1000)
    gap_rows = "20.0, 0.0, 0.0\n80.0, 0.0, 120.0\n" if nl_gap else "45.0, 0.0\n"
    deck = (
        "*NODE\n" + n1 + n2
        + "*ELEMENT, TYPE=C3D10, ELSET=E1\n" + e1
        + "*ELEMENT, TYPE=C3D10, ELSET=E2\n" + e2
        + nset_plane("NX0", nid1, d1, 0, 0)
        + nset_plane("NX2", nid2, d2, 0, d2[0] - 1)
        + surface_from_meta("S1R", m1, "x1")
        + surface_from_meta("S2L", m2, "x0")
        + "*SURFACE INTERACTION, NAME=SI1\n"
        + "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1e6, 1e-3\n"
        + "*GAP CONDUCTANCE\n" + gap_rows
        + f"*CONTACT PAIR, INTERACTION=SI1, TYPE={pair_type}\nS2L, S1R\n"
        + "*MATERIAL, NAME=M1\n*CONDUCTIVITY\n50.0\n"
        + "*SOLID SECTION, ELSET=E1, MATERIAL=M1\n"
        + "*SOLID SECTION, ELSET=E2, MATERIAL=M1\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 120.0\nNX2, 11, 11, 20.0\n"
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    )
    # Note: mortar/NTS integration schemes between fastsolve and ccx can differ slightly at corners
    j, _ = verify_vs_ccx(deck, extra_args=("--tol", "1e-9"), tol_T=5e-3, tol_hfl=2e-2)
    assert j["nonlinear"] is nl_gap


def test_cli_outputs_and_multithread_invariance():
    nodes, elems, nid, meta, dims = make_c3d10_block(4, 3, 3, 1.2, 0.8, 0.6)
    n_tot = dims[0] * dims[1] * dims[2]
    s_x1 = surface_from_meta("SX1", meta, "x1")
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + nset_plane("NX0", nid, dims, 0, 0)
        + s_x1
        + "*PHYSICAL CONSTANTS, ABSOLUTE ZERO=-273.15, STEFAN BOLTZMANN=5.670374e-8\n"
        + "*MATERIAL, NAME=M1\n"
        + "*CONDUCTIVITY\n20.0, 0.0\n60.0, 300.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 200.0\n"
        + "*DFLUX\nEALL, BF, 4000.0\n"
        + "*FILM\nSX1, F, 25.0, 20.0\n"
        + "*RADIATE\nSX1, R, 25.0, 0.8\n"
        + "*END STEP\n"
    )
    r1, d1 = run_fastsolve(
        deck, "--tol", "1e-10", "--threads", "1",
        "--write-t", "@/T.bin", "--write-hfl", "@/HFL.bin", "--json", "@/out.json",
    )
    assert r1.returncode == 0, r1.stderr
    r4, d4 = run_fastsolve(
        deck, "--tol", "1e-10", "--threads", "4",
        "--write-t", "@/T.bin", "--write-hfl", "@/HFL.bin",
    )
    assert r4.returncode == 0, r4.stderr

    j1 = json.loads(open(os.path.join(d1, "out.json")).read())
    assert j1 == json.loads(r1.stdout)
    assert j1["threads"] == 1
    assert json.loads(r4.stdout)["threads"] == 4

    T1 = struct.unpack(f"{n_tot}d", open(os.path.join(d1, "T.bin"), "rb").read())
    T4 = struct.unpack(f"{n_tot}d", open(os.path.join(d4, "T.bin"), "rb").read())
    Q1 = struct.unpack(f"{3 * n_tot}d", open(os.path.join(d1, "HFL.bin"), "rb").read())
    Q4 = struct.unpack(f"{3 * n_tot}d", open(os.path.join(d4, "HFL.bin"), "rb").read())

    assert abs(min(T1) - j1["T_min"]) < 1e-5
    assert abs(max(T1) - j1["T_max"]) < 1e-5
    assert max(abs(a - b) for a, b in zip(T1, T4)) < 1e-8
    assert max(abs(a - b) for a, b in zip(Q1, Q4)) < 1e-6


def test_film_amplitude_of_one_value():
    """A film whose amplitudes keep one value is the film times that value: same temperatures, and the matrix is made once."""
    nodes, elems, nid, meta, dims = make_c3d10_block(4, 4, 3, 1.2, 0.8, 0.6)
    n_tot = dims[0] * dims[1] * dims[2]
    out = []
    for amp, film in (("*FILM\n", "45.0, 200.0"), ("*FILM, AMPLITUDE=AS, FILM AMPLITUDE=AH\n", "90.0, 400.0")):
        r, d = run_fastsolve(
            "*NODE\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems + surface_from_meta("SX1", meta, "x1")
            + "*MATERIAL, NAME=M1\n*CONDUCTIVITY\n45.0\n*DENSITY\n7800.0\n*SPECIFIC HEAT\n480.0\n*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
            + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\n" + "".join(f"{i}, 20.0\n" for i in range(1, n_tot + 1))
            + "*AMPLITUDE, NAME=AS\n0.0, 0.5, 5000.0, 0.5\n*AMPLITUDE, NAME=AH\n0.0, 0.5, 100.0, 0.5, 5000.0, 0.5\n"
            + "*STEP, INC=1000\n*HEAT TRANSFER, DIRECT\n50.0, 1000.0\n" + amp + f"SX1, F, {film}\n*END STEP\n",
            "--tol", "1e-9", "--write-t", "@/T.bin")
        assert r.returncode == 0, r.stderr
        out.append((json.loads(r.stdout)["precond_refreshes"], struct.unpack(f"{n_tot}d", open(os.path.join(d, "T.bin"), "rb").read())))
    assert out[1][0] == out[0][0] == 0
    assert max(out[0][1]) - min(out[0][1]) > 0.1
    assert max(abs(a - b) for a, b in zip(out[0][1], out[1][1])) < 1e-9


def test_pure_robin_no_dirichlet_bc():
    """Steady-state & transient pure-Robin (*FILM + *RADIATE + *DFLUX, no *BOUNDARY)."""
    nodes, elems, nid, meta, dims = make_c3d10_block(3, 2, 2, 1.0, 0.6, 0.5)
    n_tot = dims[0] * dims[1] * dims[2]
    f_x0 = face_rows_from_meta(meta, "x0", "F", "25.0, 40.0")
    r_x1 = face_rows_from_meta(meta, "x1", "R", "20.0, 0.8")
    deck = (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*PHYSICAL CONSTANTS, ABSOLUTE ZERO=-273.15, STEFAN BOLTZMANN=5.670374e-8\n"
        + "*MATERIAL, NAME=AL\n*CONDUCTIVITY\n150.0\n*DENSITY\n2700.0\n*SPECIFIC HEAT\n900.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=AL\n"
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\n"
        + "".join(f"{i}, 25.0\n" for i in range(1, n_tot + 1))
        + "*STEP\n*HEAT TRANSFER, DIRECT\n5.0, 25.0\n"
        + "*DFLUX\nEALL, BF, 25000.0\n"
        + "*FILM\n" + f_x0
        + "*RADIATE\n" + r_x1
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    )
    j, _ = verify_vs_ccx(deck, extra_args=("--tol", "1e-9"), tol_T=5e-4, tol_hfl=2e-3)
    assert j["n_steps"] == 2
    assert max(j["T_err_rel_per_step"]) < 5e-4


def test_nonmatching_tie_and_gap_conductance():
    """Non-conforming interface meshes (3x3 vs 2x2) with *TIE and STS *GAP CONDUCTANCE."""
    n1, e1, nid1, m1, d1 = make_c3d10_block(2, 3, 3, 1.0, 0.6, 0.6, x0=0.0, node_off=0, elem_off=0)
    n2, e2, nid2, m2, d2 = make_c3d10_block(2, 2, 2, 1.0, 0.6, 0.6, x0=1.0, node_off=2000, elem_off=2000)
    base = (
        "*NODE\n" + n1 + n2
        + "*ELEMENT, TYPE=C3D10, ELSET=E1\n" + e1
        + "*ELEMENT, TYPE=C3D10, ELSET=E2\n" + e2
        + nset_plane("NX0", nid1, d1, 0, 0)
        + nset_plane("NX2", nid2, d2, 0, d2[0] - 1)
        + surface_from_meta("S1R", m1, "x1")
        + surface_from_meta("S2L", m2, "x0")
        + "*MATERIAL, NAME=M1\n*CONDUCTIVITY\n80.0\n"
        + "*MATERIAL, NAME=M2\n*CONDUCTIVITY\n25.0\n"
        + "*SOLID SECTION, ELSET=E1, MATERIAL=M1\n"
        + "*SOLID SECTION, ELSET=E2, MATERIAL=M2\n"
    )
    step = (
        "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 150.0\nNX2, 11, 11, 30.0\n"
        + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
    )
    deck_tie = base + "*TIE, NAME=T1, POSITION TOLERANCE=0.05\nS2L, S1R\n" + step
    verify_vs_ccx(deck_tie, extra_args=("--tol", "1e-9"), tol_T=2e-3, tol_hfl=1e-2)

    deck_gap = (
        base
        + "*SURFACE INTERACTION, NAME=SI1\n"
        + "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1e6, 1e-3\n"
        + "*GAP CONDUCTANCE\n30.0, 0.0, 0.0\n90.0, 0.0, 150.0\n"
        + "*CONTACT PAIR, INTERACTION=SI1, TYPE=SURFACE TO SURFACE\nS2L, S1R\n"
        + step
    )
    verify_vs_ccx(deck_gap, extra_args=("--tol", "1e-9"), tol_T=5e-3, tol_hfl=2e-2)

