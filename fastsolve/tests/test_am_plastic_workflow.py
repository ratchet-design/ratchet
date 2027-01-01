"""fastsolve.am Wave 3A: live fast-I/O defaults (FSMESH01 + --write-steps), J2 *PLASTIC presets and decks, and the
elastic-screen -> plastic-verify compensation workflow.

Run:
    python -m pytest -q fastsolve/tests/test_am_plastic_workflow.py
Solver tests skip when no fastsolve executable is found (set FASTSOLVE_EXE to a build with *PLASTIC, *MESH BINARY
and --write-steps).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import fastsolve.am as am  # noqa: E402
from fastsolve.am.cli import build_parser  # noqa: E402
from test_am_memory import _lb_mesh  # noqa: E402

THREADS = 2
SS_STRAIN = (-0.003, -0.003, -0.0015, 0.0, 0.0, 0.0)          # SS316L preset strain (elastic peak >> 480 MPa)
TI_STRAIN = (-0.008, -0.008, -0.004, 0.0, 0.0, 0.0)           # strong enough to yield Ti6Al4V (1000 MPa)


def _relmax(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def _material_block(txt, name):
    i = txt.index(f"*MATERIAL, NAME={name}\n")
    j = txt.index("*", i + 1)
    while txt.startswith(("*ELASTIC", "*PLASTIC"), j):
        j = txt.index("*", j + 1)
    return txt[i:j]


# --- 1. pure Python ---------------------------------------------------------------------------------------------------

def test_resolve_write_steps():
    r = am.resolve_write_steps
    assert r("all", 4) == [1, 2, 3, 4] and r("ALL", 1) == [1]
    assert r("last", 7) == [7] and r(" Last ", 7) == [7]
    assert r("last2", 7) == [6, 7] and r("last2", 1) == [1]
    assert r("3", 7) == [3] and r("2-4", 7) == [2, 3, 4] and r("2 - 4", 7) == [2, 3, 4]
    assert r("5,1,3-4,last,LAST2,1", 7) == [1, 3, 4, 5, 6, 7]
    assert r("4-4", 4) == [4]
    for bad, n in (("", 5), (" ", 5), ("0", 5), ("6", 5), ("3-2", 5), ("1,,2", 5), ("abc", 5), ("1-9", 5),
                   ("-1", 5), ("1.5", 5), ("last3", 5), (None, 5), ("all", 0)):
        with pytest.raises(ValueError):
            r(bad, n)
    assert "resolve_write_steps" in am.runner.__all__ and "resolve_write_steps" in am.__all__


def test_material_plastic_curves():
    want = {"Ti6Al4V": ((1000.0, 0.0), (1080.0, 0.01), (1130.0, 0.03), (1160.0, 0.08)),
            "IN718": ((750.0, 0.0), (880.0, 0.02), (980.0, 0.06), (1050.0, 0.15)),
            "SS316L": ((480.0, 0.0), (540.0, 0.02), (610.0, 0.08), (680.0, 0.20)),
            "AlSi10Mg": ((255.0, 0.0), (320.0, 0.015), (370.0, 0.04), (400.0, 0.08))}
    assert set(am.MATERIALS) == set(want)
    for name, curve in want.items():
        m = am.MATERIALS[name]
        assert m.plastic_curve == curve and am.validate_plastic_curve(m.plastic_curve) == curve
        sy = [r[0] for r in curve]
        assert curve[0][1] == 0.0 and all(b > a for a, b in zip(sy, sy[1:]))
        assert sy[0] / m.E < 0.01              # yield strain well below 1 %
    # 4-argument construction still works: an elastic-only preset
    p = am.MaterialPreset("X", 100e3, 0.3, (-1e-3,) * 3 + (0.0,) * 3)
    assert p.plastic_curve == ()
    v = am.validate_plastic_curve([[500, 0], (600, 0.05), np.array([600.0, 0.05])])
    assert v == ((500.0, 0.0), (600.0, 0.05), (600.0, 0.05)) and all(type(x) is float for r in v for x in r)
    for bad in ([], None, "500,0", [(500, 0, 1)], [(0.0, 0.0)], [(-5.0, 0.0)], [(500, -0.01)],
                [(500, 0.05), (600, 0.01)], [(np.nan, 0.0)], [(500, np.inf)], [("a", 0)], [5.0]):
        with pytest.raises(ValueError):
            am.validate_plastic_curve(bad)


def test_parse_plastic_curve():
    ref = ((500.0, 0.0), (600.0, 0.05))
    assert am.parse_plastic_curve("500:0,600:0.05") == ref
    assert am.parse_plastic_curve(" 500 : 0 , 600 : 0.05 ") == ref
    assert am.parse_plastic_curve("500,0;600,0.05") == ref
    assert am.parse_plastic_curve("500,0;600,0.05;") == ref
    assert am.parse_plastic_curve("480:0") == ((480.0, 0.0),)
    for bad in ("", "500", "500:x", "500:0,400:-1", "600:0.05,500:0.01", "500:0:1"):
        with pytest.raises(ValueError):
            am.parse_plastic_curve(bad)


def test_plastic_deck_generation(tmp_path):
    m = _lb_mesh(1)
    assert m.n_support_elems > 0
    curve = am.MATERIALS["SS316L"].plastic_curve
    pl = "*PLASTIC\n480, 0\n540, 0.02\n610, 0.08\n680, 0.2\n"
    di = am.generate_am_deck(m, tmp_path / "p", "SS316L", plastic=True)
    t = Path(di.deck_path).read_text()
    assert di.plastic and di.plastic_curve == curve
    assert _material_block(t, "MPART").endswith(pl)
    assert "*PLASTIC" not in _material_block(t, "MBASE") and "*PLASTIC" not in _material_block(t, "MSUP")
    assert t.count("*PLASTIC") == 1
    # supports / plate plastic on request (support E still scaled)
    t2 = Path(am.generate_am_deck(m, tmp_path / "ps", "SS316L", plastic=True, plastic_supports=True,
                                  plastic_base=True).deck_path).read_text()
    assert t2.count("*PLASTIC") == 3 and _material_block(t2, "MSUP").endswith(pl)
    assert _material_block(t2, "MBASE").endswith(pl)
    assert f"{0.1 * am.MATERIALS['SS316L'].E:.10g}, 0.3\n" in _material_block(t2, "MSUP")
    # a custom curve overrides the preset and implies plasticity
    dc = am.generate_am_deck(m, tmp_path / "c", "Ti6Al4V", plastic_curve=[(900, 0), (950, 0.1)])
    tc = Path(dc.deck_path).read_text()
    assert dc.plastic and dc.plastic_curve == ((900.0, 0.0), (950.0, 0.1))
    assert _material_block(tc, "MPART").endswith("*PLASTIC\n900, 0\n950, 0.1\n")
    with pytest.raises(ValueError):
        am.generate_am_deck(m, tmp_path / "bad", "Ti6Al4V", plastic=True, plastic_curve=[(900, 0.1), (950, 0.0)])
    bare = am.MaterialPreset("bare", 100e3, 0.3, (-1e-3,) * 3 + (0.0,) * 3)
    with pytest.raises(ValueError):
        am.generate_am_deck(m, tmp_path / "bare", bare, plastic=True)
    # NLGEOM plastic: strain-free ADD + BIRTH_BP like the elastic NLGEOM deck
    assert "*MODEL CHANGE, TYPE=ELEMENT, ADD\nL2, S2\n" in t and "*AMPLITUDE, NAME=BIRTH_BP" in t
    assert ", NLGEOM" in t
    # small strain + *PLASTIC is a nonlinear model: strain-free ADD and the birth breakpoint, no NLGEOM
    d0 = am.generate_am_deck(m, tmp_path / "ss", "SS316L", plastic=True, nlgeom=False)
    t0 = Path(d0.deck_path).read_text()
    assert ", NLGEOM" not in t0 and "ADD=WITH STRAIN" not in t0
    assert "*MODEL CHANGE, TYPE=ELEMENT, ADD\nL2, S2\n" in t0 and "*AMPLITUDE, NAME=BIRTH_BP" in t0
    assert "*CLOAD, AMPLITUDE=BIRTH_BP" in t0
    # elastic small strain keeps ADD=WITH STRAIN and no breakpoint
    te = Path(am.generate_am_deck(m, tmp_path / "es", "SS316L", nlgeom=False).deck_path).read_text()
    assert "ADD=WITH STRAIN\nL2, S2\n" in te and "BIRTH_BP" not in te
    # the 2-step form under *PLASTIC: birth steps with plain ADD, no breakpoint
    t2s = Path(am.generate_am_deck(m, tmp_path / "two", "SS316L", plastic=True, nlgeom=False,
                                   steps_per_layer=2).deck_path).read_text()
    assert "BIRTH_BP" not in t2s and "*MODEL CHANGE, TYPE=ELEMENT, ADD\nL2, S2\n" in t2s


def test_export_vtk_written_subset(tmp_path):
    m = _lb_mesh(1)
    di = am.generate_am_deck(m, tmp_path / "d")
    n = m.n_nodes
    rng = np.random.default_rng(0)
    U = rng.normal(size=(2, n, 3))
    VM = rng.uniform(1, 2, size=(2, n))
    res = am.AMResult(U, VM, {}, di, tmp_path, 0.0, written_steps=(di.as_built_step, di.cutoff_step))
    assert res.step_index(di.cutoff_step) == 1 and res.step_index(di.as_built_step) == 0
    with pytest.raises(ValueError):
        res.step_index(1)

    def vtk_u(path):
        lines = path.read_text().splitlines()
        i = lines.index("VECTORS U double")
        return np.array([[float(v) for v in ln.split()] for ln in lines[i + 1:i + 4]])

    pc = am.export_vtk(m, res, tmp_path / "c.vtk")
    pa = am.export_vtk(m, res, tmp_path / "a.vtk", step="as_built")
    pk = am.export_vtk(m, res, tmp_path / "k.vtk", step=di.cutoff_step, part_only=False)
    assert f"step {di.cutoff_step}" in pc.read_text().splitlines()[1]
    assert f"step {di.as_built_step}" in pa.read_text().splitlines()[1]
    rows = np.nonzero(m.elem_group == am.mesher.GROUP_PART)[0]
    used = np.unique(m.elements[rows] - 1)
    np.testing.assert_allclose(vtk_u(pc), U[1][used[:3]], rtol=1e-9)
    np.testing.assert_allclose(vtk_u(pa), U[0][used[:3]], rtol=1e-9)
    np.testing.assert_allclose(vtk_u(pk), U[1][:3], rtol=1e-9)
    with pytest.raises(ValueError, match="not written"):
        am.export_vtk(m, res, tmp_path / "x.vtk", step=1)
    # only the last step written (cut-off), with cutoff: "as_built" is missing, "cutoff" works
    r1 = am.AMResult(U[1:], None, {}, di, tmp_path, 0.0, written_steps=(di.cutoff_step,))
    am.export_vtk(m, r1, tmp_path / "c1.vtk")
    with pytest.raises(ValueError):
        am.export_vtk(m, r1, tmp_path / "a1.vtk", step="as_built")
    # every step written: rows are steps (also the default when written_steps is empty)
    UA = rng.normal(size=(di.n_steps, n, 3))
    ra = am.AMResult(UA, None, {}, di, tmp_path, 0.0)
    assert ra.step_index(3) == 2
    np.testing.assert_allclose(vtk_u(am.export_vtk(m, ra, tmp_path / "s3.vtk", step=3, part_only=False)), UA[2][:3],
                               rtol=1e-9)


def test_cli_parser_flags():
    p = build_parser()
    a = p.parse_args(["solve", "x.stl"])
    assert a.binary_mesh is True and a.plastic is False and a.plastic_curve is None and a.small_strain is False
    assert a.write_steps is None
    a = p.parse_args(["solve", "x.stl", "--ascii-mesh", "--plastic", "--plastic-curve", "500:0,600:0.05",
                      "--small-strain", "--write-steps", "all"])
    assert a.binary_mesh is False and a.plastic and a.plastic_curve == ((500.0, 0.0), (600.0, 0.05))
    assert a.small_strain and a.write_steps == "all"
    assert p.parse_args(["slice", "x.stl", "--ascii-mesh"]).binary_mesh is False
    assert p.parse_args(["slice", "x.stl", "--binary-mesh"]).binary_mesh is True
    a = p.parse_args(["compensate", "x.stl", "--out-stl", "y.stl", "--screen-then-verify",
                      "--verify-baseline-plastic", "--write-steps", "last2", "--plastic-curve", "480,0;680,0.2"])
    assert a.screen_then_verify and a.verify_baseline_plastic and a.write_steps == "last2" and a.binary_mesh
    a = p.parse_args(["calibrate", "--measured-x", "m.csv", "--ascii-mesh", "--plastic"])
    assert a.binary_mesh is False and a.plastic
    with pytest.raises(SystemExit):
        p.parse_args(["solve", "x.stl", "--ascii-mesh", "--binary-mesh"])
    with pytest.raises(SystemExit):
        p.parse_args(["solve", "x.stl", "--plastic-curve", "600:0.1,500:0"])


def test_compensate_plastic_needs_curve(tmp_path):
    bare = am.MaterialPreset("bare", 100e3, 0.3, (-1e-3,) * 3 + (0.0,) * 3)
    stl = am.make_l_bracket_stl(subdivisions=1)
    for kw in (dict(plastic=True), dict(screen_then_verify=True)):
        with pytest.raises(ValueError, match="plastic_curve"):
            am.compensate_stl(stl, bare, work_dir=tmp_path, exe_path=tmp_path / "missing.exe", **kw)


# --- 2. live fast I/O parity ------------------------------------------------------------------------------------------

def test_fastio_binary_last2_matches_ascii_all(tmp_path, exe):
    m = _lb_mesh()
    strain = (-0.004, -0.003, -0.002, 0.0, 0.0, 0.0)
    db = am.generate_am_deck(m, tmp_path / "bin", "Ti6Al4V", strain, scan_rotation_deg=67.0)
    da = am.generate_am_deck(m, tmp_path / "asc", "Ti6Al4V", strain, scan_rotation_deg=67.0, binary_mesh=False)
    assert db.binary_mesh and not da.binary_mesh
    t0 = time.perf_counter()
    rb = am.run_fastsolve_am(m, db, exe_path=exe, threads=THREADS)
    tb = time.perf_counter() - t0
    t0 = time.perf_counter()
    ra = am.run_fastsolve_am(m, da, exe_path=exe, threads=THREADS, write_steps="all")
    ta = time.perf_counter() - t0
    assert rb.written_steps == (db.n_steps - 1, db.n_steps) and rb.u.shape == (2, m.n_nodes, 3)
    assert ra.written_steps == tuple(range(1, da.n_steps + 1)) and ra.u.shape[0] == da.n_steps
    errs = {k: _relmax(getattr(rb, k), getattr(ra, k)) for k in ("u_as_built", "u_cutoff", "vm_as_built", "vm_cutoff")}
    print(f"binary+last2 vs ascii+all: {errs}; {tb:.2f} s vs {ta:.2f} s")
    assert max(errs.values()) < 1e-12, errs
    assert rb.metrics["n_steps"] == 2 and rb.metrics["total_steps"] == db.n_steps
    assert rb.metrics["written_steps"] == [db.n_steps - 1, db.n_steps]
    for k in ("max_disp_as_built", "max_disp_cutoff", "max_vm_as_built", "max_vm_cutoff"):
        assert rb.metrics[k] == pytest.approx(ra.metrics[k], rel=1e-12), k
    # "last" with a cut-off: only the cut-off; no as-built fields
    rl = am.run_fastsolve_am(m, db, exe_path=exe, threads=THREADS, write_steps="last", compute_vm=False)
    assert rl.written_steps == (db.cutoff_step,) and rl.u.shape[0] == 1 and rl.vm is None
    assert rl.u_as_built is None and rl.max_disp_as_built is None and "max_disp_as_built" not in rl.metrics
    assert rl.vm_cutoff is None and rl.max_vm_cutoff is None
    assert _relmax(rl.u_cutoff, ra.u_cutoff) < 1e-12
    am.export_vtk(m, rl, tmp_path / "last.vtk")
    with pytest.raises(ValueError):
        am.export_vtk(m, rl, tmp_path / "ab.vtk", step="as_built")
    # explicit list: step 1 and the as-built step
    rs = am.run_fastsolve_am(m, db, exe_path=exe, threads=THREADS, write_steps=f"1,{db.as_built_step}")
    assert rs.written_steps == (1, db.as_built_step) and rs.u_cutoff is None and rs.max_disp_cutoff is None
    assert _relmax(rs.u[0], ra.u[0]) < 1e-12 and _relmax(rs.u_as_built, ra.u_as_built) < 1e-12
    # no cut-off: the default is "last" = the as-built step
    dn = am.generate_am_deck(m, tmp_path / "nocut", "Ti6Al4V", strain, scan_rotation_deg=67.0, cutoff=False)
    rn = am.run_fastsolve_am(m, dn, exe_path=exe, threads=THREADS, compute_vm=False)
    assert rn.written_steps == (dn.n_steps,) == (dn.as_built_step,) and rn.u_cutoff is None
    assert _relmax(rn.u_as_built, ra.u_as_built) < 1e-12
    assert am.export_vtk(m, rn, tmp_path / "nc.vtk").read_text().startswith("# vtk")


# --- 3. live *PLASTIC builds ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("nlgeom", [True, False], ids=["nlgeom", "small"])
def test_plastic_single_step_matches_two_step(tmp_path, exe, nlgeom):
    lb = _lb_mesh()
    cant = am.build_cantilever_mesh()
    # Small strain + *PLASTIC + 67 deg scan rotation + base_and_supports cut-off: the solver's cut-off step stalls at
    # rel. residual ~2e-2 whatever the increment (a solver-side limit, not a deck one), so small strain runs 0 deg.
    rot = 67.0 if nlgeom else 0.0
    for name, m, kw in (("lbracket", lb, dict(cutoff_mode="base_and_supports", scan_rotation_deg=rot)),
                        ("cantilever", cant, dict(cutoff_mode="supports_only", support_stiffness_fraction=1.0))):
        res = {}
        for spl in (1, 2):
            di = am.generate_am_deck(m, tmp_path / f"{name}{spl}", "SS316L", SS_STRAIN, steps_per_layer=spl,
                                     plastic=True, nlgeom=nlgeom, **kw)
            res[spl] = am.run_fastsolve_am(m, di, exe_path=exe, threads=THREADS)
        a, b = res[1], res[2]
        errs = {"u_as_built": _relmax(a.u_as_built, b.u_as_built), "u_cutoff": _relmax(a.u_cutoff, b.u_cutoff),
                "vm_as_built": _relmax(a.vm_as_built, b.vm_as_built), "vm_cutoff": _relmax(a.vm_cutoff, b.vm_cutoff)}
        print(f"{name} plastic nlgeom={nlgeom}: 1 vs 2 steps/layer " + ", ".join(f"{k} {v:.2e}" for k, v in errs.items())
              + f"; {a.runtime_s:.2f} s vs {b.runtime_s:.2f} s; peak vm {a.max_vm_as_built:.1f} MPa")
        assert np.isfinite(a.u).all() and np.isfinite(a.vm).all()
        assert a.max_vm_as_built > 480.0          # the build did yield
        # Each run shortens the increments whose plastic strain is too coarse for itself: 1.1e-4 at the worst point (1e-6 without)
        assert max(errs.values()) < 2e-4, (name, errs)


def _elastic_vs_plastic(tmp_path, exe, mat, strain, m, name, **kw):
    out = {}
    for pl in (False, True):
        di = am.generate_am_deck(m, tmp_path / f"{name}_{mat}_{int(pl)}", mat, strain, plastic=pl, **kw)
        out[pl] = am.run_fastsolve_am(m, di, exe_path=exe, threads=THREADS)
    return out[False], out[True]


@pytest.mark.parametrize("mat,strain", [("SS316L", SS_STRAIN), ("Ti6Al4V", TI_STRAIN)])
def test_elastic_vs_plastic_build(tmp_path, exe, mat, strain):
    curve = am.MATERIALS[mat].plastic_curve
    sy0, sy_max = curve[0][0], curve[-1][0]
    for name, m, kw in (("lbracket", _lb_mesh(), dict(cutoff_mode="base_and_supports")),
                        ("cantilever", am.build_cantilever_mesh(),
                         dict(cutoff_mode="supports_only", support_stiffness_fraction=1.0))):
        e, p = _elastic_vs_plastic(tmp_path, exe, mat, strain, m, name, **kw)
        pm = m.part_node_mask
        du = float(np.linalg.norm(p.u_cutoff[pm] - e.u_cutoff[pm], axis=1).max())
        print(f"{name} {mat}: peak vm as-built elastic {e.max_vm_as_built:.1f} / plastic {p.max_vm_as_built:.1f} MPa,"
              f" cut-off {e.max_vm_cutoff:.1f} / {p.max_vm_cutoff:.1f} MPa; max |u| cut-off elastic "
              f"{e.max_disp_cutoff:.4f} / plastic {p.max_disp_cutoff:.4f} mm, max |du| {du:.4f} mm; "
              f"{e.runtime_s:.2f} s / {p.runtime_s:.2f} s")
        assert e.max_vm_as_built > 1.2 * sy0, "the elastic build must exceed the yield stress"
        assert p.max_vm_as_built < 0.9 * e.max_vm_as_built
        # nodal (extrapolated + averaged) von Mises: capped near the hardening envelope
        assert p.max_vm_as_built < 1.25 * sy_max and p.max_vm_cutoff < 1.25 * sy_max
        assert np.isfinite(p.u).all() and np.isfinite(p.vm).all()
        # plastic flow changes the spring-back visibly
        assert du > 0.02 * e.max_disp_cutoff


# --- 4. live elastic-screen -> plastic-verify compensation ------------------------------------------------------------

def test_screen_then_verify_compensation(tmp_path, exe):
    target = am.make_l_bracket_stl(subdivisions=2)
    kw = dict(material="SS316L", inherent_strain=SS_STRAIN, voxel_size=2.0, layer_thickness=2.0, max_iters=3,
              alpha=1.0, tol_max_err=1e-6, exe_path=exe, threads=THREADS)
    t0 = time.perf_counter()
    sv = am.compensate_stl(target, work_dir=tmp_path / "sv", screen_then_verify=True, **kw)
    t_sv = time.perf_counter() - t0
    v = sv.verification
    keys = ("mode", "material", "plastic_curve", "elastic_initial_max_error", "elastic_initial_rms_error",
            "elastic_final_max_error", "elastic_final_rms_error", "elastic_error_reduction_pct",
            "elastic_max_vm_as_built", "elastic_max_vm_cutoff", "elastic_max_disp_as_built", "elastic_max_disp_cutoff",
            "plastic_final_max_error", "plastic_final_rms_error", "plastic_max_vm_as_built", "plastic_max_vm_cutoff",
            "plastic_max_disp_as_built", "plastic_max_disp_cutoff", "vm_as_built_ratio_plastic_to_elastic",
            "vm_cutoff_ratio_plastic_to_elastic", "uncompensated_plastic_max_error",
            "uncompensated_plastic_rms_error", "plastic_error_reduction_vs_elastic_initial_pct",
            "plastic_error_reduction_pct", "n_elastic_solves", "n_plastic_solves", "timing")
    assert all(k in v for k in keys), [k for k in keys if k not in v]
    assert v["mode"] == "screen_then_verify" and v["material"] == "SS316L" and v["n_plastic_solves"] == 1
    assert v["plastic_curve"] == [list(r) for r in am.MATERIALS["SS316L"].plastic_curve]
    assert v["n_elastic_solves"] == len(sv.history) == 4 and not any(h["plastic"] for h in sv.history)
    assert v["uncompensated_plastic_max_error"] is None and v["timing"]["plastic_baseline_s"] is None
    assert v["plastic_error_reduction_pct"] == v["plastic_error_reduction_vs_elastic_initial_pct"]
    assert sv.final_max_error == v["plastic_final_max_error"] and sv.error_reduction_pct == v["plastic_error_reduction_pct"]
    assert sv.final_predicted_stl is sv.plastic_predicted_stl and am.is_watertight(sv.compensated_stl)
    assert "verification" in sv.to_dict() and json.dumps(sv.to_dict())
    print(f"screen-then-verify SS316L: elastic {v['elastic_initial_max_error']:.4f} -> {v['elastic_final_max_error']:.4e}"
          f" mm; plastic verified {v['plastic_final_max_error']:.4f} mm ({v['plastic_error_reduction_pct']:.1f} %); "
          f"vm as-built elastic {v['elastic_max_vm_as_built']:.1f} / plastic {v['plastic_max_vm_as_built']:.1f} MPa,"
          f" cut-off {v['elastic_max_vm_cutoff']:.1f} / {v['plastic_max_vm_cutoff']:.1f} MPa; "
          f"timing {v['timing']}")
    assert v["elastic_error_reduction_pct"] >= 88.0
    assert v["elastic_max_vm_as_built"] > 1.2 * 480.0
    assert v["vm_as_built_ratio_plastic_to_elastic"] < 0.9 and v["plastic_max_vm_as_built"] < 1.25 * 680.0
    assert v["plastic_error_reduction_pct"] >= 50.0

    # exact plastic baseline: one more plastic solve
    sb = am.compensate_stl(target, work_dir=tmp_path / "sb", screen_then_verify=True,
                           verify_uncompensated_plastic=True, **kw)
    vb = sb.verification
    assert vb["n_plastic_solves"] == 2 and vb["uncompensated_plastic_max_error"] > vb["plastic_final_max_error"]
    assert vb["plastic_error_reduction_pct"] == pytest.approx(
        100.0 * (1.0 - vb["plastic_final_max_error"] / vb["uncompensated_plastic_max_error"]))
    assert sb.initial_max_error == vb["uncompensated_plastic_max_error"]
    assert vb["plastic_final_max_error"] == pytest.approx(v["plastic_final_max_error"], rel=1e-9)
    print(f"  uncompensated plastic {vb['uncompensated_plastic_max_error']:.4f} mm -> compensated plastic "
          f"{vb['plastic_final_max_error']:.4f} mm ({vb['plastic_error_reduction_pct']:.1f} %)")
    assert vb["plastic_error_reduction_pct"] >= 50.0

    # full plastic iterative compensation: every iteration plastic, slower
    t0 = time.perf_counter()
    fp = am.compensate_stl(target, work_dir=tmp_path / "fp", plastic=True, **kw)
    t_fp = time.perf_counter() - t0
    assert fp.verification is None and all(h["plastic"] for h in fp.history) and len(fp.history) == 4
    print(f"  full plastic compensation: {fp.initial_max_error:.4f} -> {fp.final_max_error:.4e} mm "
          f"({fp.error_reduction_pct:.1f} %), {t_fp:.2f} s vs screen-then-verify {t_sv:.2f} s")
    assert fp.initial_max_error == pytest.approx(vb["uncompensated_plastic_max_error"], rel=1e-9)
    assert fp.error_reduction_pct >= 80.0
    assert t_sv < t_fp


# --- 5. CLI -----------------------------------------------------------------------------------------------------------

def _cli(*args, timeout=600):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), env.get("PYTHONPATH", "")])
    r = subprocess.run([sys.executable, "-m", "fastsolve.am", *map(str, args)], cwd=str(REPO), env=env,
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, f"CLI {args[0]} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r


def test_cli_plastic_smoke(tmp_path, exe):
    stl = am.write_stl(tmp_path / "lb.stl", am.make_l_bracket_stl())
    th = ("--threads", str(THREADS), "--exe", exe)
    _cli("slice", stl, "--voxel-size", "2", "--layer-thickness", "2", "--ascii-mesh", "--out-dir", tmp_path / "sl")
    d = json.loads((tmp_path / "sl" / "slice.json").read_text())
    assert "*NODE\n" in Path(d["deck"]).read_text() and not (tmp_path / "sl" / "mesh.fsmesh").exists()
    r = _cli("solve", stl, "--material", "SS316L", "--voxel-size", "2", "--layer-thickness", "2", "--plastic",
             "--write-steps", "last", "--json", tmp_path / "p.json", "--out-dir", tmp_path / "p", *th)
    s = json.loads((tmp_path / "p.json").read_text())
    assert s["plastic"] and s["metrics"]["written_steps"] == [s["cutoff_step"]] and s["metrics"]["max_disp_cutoff"] > 0
    assert "max_disp_as_built" not in s["metrics"] and '"max_disp_as_built": null' in r.stdout
    assert "*PLASTIC" in (tmp_path / "p" / "job.inp").read_text()
    _cli("solve", stl, "--material", "SS316L", "--voxel-size", "2", "--layer-thickness", "2",
         "--plastic-curve", "480:0,680:0.2", "--small-strain", "--write-steps", "all", "--ascii-mesh",
         "--vtk", tmp_path / "pc.vtk", "--json", tmp_path / "pc.json", "--out-dir", tmp_path / "pc", *th)
    s = json.loads((tmp_path / "pc.json").read_text())
    assert s["plastic_curve"] == [[480.0, 0.0], [680.0, 0.2]] and len(s["metrics"]["written_steps"]) == s["n_steps"]
    deck = (tmp_path / "pc" / "job.inp").read_text()
    assert "NLGEOM" not in deck and "*PLASTIC\n480, 0\n680, 0.2\n" in deck and (tmp_path / "pc.vtk").is_file()
    r = _cli("compensate", stl, "--out-stl", tmp_path / "comp.stl", "--material", "SS316L", "--voxel-size", "2",
             "--layer-thickness", "2", "--max-iters", "1", "--screen-then-verify", "--verify-baseline-plastic",
             "--json", tmp_path / "comp.json", "--out-dir", tmp_path / "comp", *th)
    cj = json.loads((tmp_path / "comp.json").read_text())
    v = cj["verification"]
    assert v["mode"] == "screen_then_verify" and v["n_plastic_solves"] == 2 and v["n_elastic_solves"] >= 2
    assert cj["final_max_error"] == v["plastic_final_max_error"] < v["uncompensated_plastic_max_error"]
    assert "screen-then-verify (SS316L)" in r.stdout and "peak von Mises" in r.stdout
    assert am.is_watertight(am.read_stl(tmp_path / "comp.stl"))
