"""Tests for the Wave 3B real-part AM benchmark (fastsolve/bench/bench_am_realparts.py).

Pure-Python tests (geometry, meshing, binary deck, build lock, RSS tracker) always run. The end-to-end tests run the
ci tier through fastsolve.exe and skip when no binary is found (set FASTSOLVE_EXE to point at one).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "fastsolve" / "bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fastsolve.am as am  # noqa: E402
import bench_am_realparts as b  # noqa: E402

THREADS = 2
PARTS = sorted(b.PARTS)
CI_DOF_BAND = (10_000, 40_000)


@pytest.fixture(scope="module")
def ci_meshes():
    return {p: b.mesh_part(p, "ci") for p in PARTS}


# --- geometry --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("part", PARTS)
def test_generator_watertight(part, tmp_path):
    stl = b.PARTS[part]()
    c = b.check_stl_manifold(stl)
    assert c["is_valid"], c
    assert c["n_boundary_edges"] == 0 and c["n_nonmanifold_edges"] == 0
    assert c["n_degenerate"] == 0
    assert c["signed_volume"] > 0
    # binary STL round trip keeps a closed, consistently wound surface of the same volume
    path = tmp_path / f"{part}.stl"
    am.write_stl(path, stl)
    assert path.stat().st_size == 84 + 50 * len(stl.faces)
    back = am.read_stl(path)
    c2 = b.check_stl_manifold(back)
    assert c2["is_valid"], c2
    assert len(back.faces) == len(stl.faces)
    assert abs(c2["signed_volume"] - c["signed_volume"]) <= 1e-4 * c["signed_volume"]


def test_generators_return_fresh_copies():
    a = b.make_aerospace_bracket_stl()
    a.vertices[:] = 0.0
    assert np.ptp(b.make_aerospace_bracket_stl().vertices[:, 0]) > 0


def test_manifold_cavity_is_hollow(ci_meshes):
    _, mesh, d = ci_meshes["manifold"]
    assert d["cavity_voxels"] > 0
    assert d["cavity_part_voxels"] == 0
    assert d["cavity_core_part_elem_centroids"] == 0
    # the exterior flange overhang is supported from the base plate
    assert d["flange_support_voxels"] > 0
    # analytic volume: the block 56 x 44 x 32 and the flange 12 x 24 x 12 minus the U passage (two legs 46 x 8 x 10 and
    # the turn 8 x 28 x 10, which overlaps each leg by 8 x 8 x 10), so the cavity is really inside the STL solid
    vol = b.check_stl_manifold(b.make_cooling_manifold_stl())["signed_volume"]
    assert vol == pytest.approx(56 * 44 * 32 + 12 * 24 * 12 - (2 * 46 + 28 - 2 * 8) * 8 * 10, rel=1e-6)


def test_housing_ring_and_ovality_metrics():
    stl = b.make_ribbed_housing_stl()
    m = b.housing_radial_ovality_metrics(stl, stl)
    assert m["bore_n"] > 0 and m["flange_rim_n"] > 0
    assert abs(m["bore_dr_max_abs"]) < 1e-9 and abs(m["bore_ovality_pred"] - m["bore_ovality_target"]) < 1e-9


def test_post_compensation_check_flags_inverted_mesh():
    t = b.make_aerospace_bracket_stl()
    ok = b.check_post_compensation_stl(t, t)
    assert ok["ok"] and ok["n_flipped"] == 0 and abs(ok["vol_delta_pct"]) < 1e-9
    bad = am.STLMesh(t.vertices * np.array([1.0, 1.0, -1.0]), t.faces.copy(), name="mirrored")
    assert not b.check_post_compensation_stl(t, bad)["ok"]


# --- meshing and binary deck -----------------------------------------------------------------------------------------

def test_bracket_supports_jacobians_fsmesh(ci_meshes, tmp_path):
    _, mesh, d = ci_meshes["bracket"]
    assert d["support_voxels"] > 0 and d["n_support_elems"] > 0
    assert d["shelf_support_voxels"] > 0
    assert d["n_overhang_tris"] > 0
    assert d["jacobians_ok"] and d["min_jacobian"] > 0
    di = am.generate_am_deck(mesh, tmp_path, material="Ti6Al4V", scan_rotation_deg=67.0, steps_per_layer=1,
                             binary_mesh=True)
    assert di.fsmesh_path is not None and Path(di.fsmesh_path).read_bytes()[:8] == b"FSMESH01"
    assert Path(di.fseig_path).read_bytes()[:8] == b"FSEIG001"
    fm = am.read_fsmesh(di.fsmesh_path)
    assert fm["nodes"].shape == mesh.nodes.shape
    assert np.allclose(fm["nodes"], mesh.nodes)
    assert np.array_equal(np.asarray(fm["elements"], dtype=np.int64), np.asarray(mesh.elements, dtype=np.int64))
    assert any(n.upper().startswith("S") for n in fm["elsets"])  # support element sets present


@pytest.mark.parametrize("part", PARTS)
def test_all_parts_jacobians_and_binary_deck(part, ci_meshes, tmp_path):
    _, mesh, d = ci_meshes[part]
    lo, hi = CI_DOF_BAND
    assert lo <= d["n_dof"] <= hi, d["n_dof"]
    assert d["jacobians_ok"] and d["min_jacobian"] > 0
    di = am.generate_am_deck(mesh, tmp_path, material="Ti6Al4V", scan_rotation_deg=67.0, steps_per_layer=1,
                             binary_mesh=True)
    assert di.n_steps == mesh.n_layers + 1  # one step per layer + base/support cutoff
    assert di.cutoff_step == di.n_steps and di.as_built_step == di.n_steps - 1
    assert Path(di.fsmesh_path).read_bytes()[:8] == b"FSMESH01"
    lines = Path(di.deck_path).read_text(encoding="utf-8", errors="replace").upper().splitlines()
    node_cards = [ln for ln in lines if ln.startswith("*NODE") and not ln.startswith(("*NODE FILE", "*NODE PRINT",
                                                                                      "*NODE OUTPUT"))]
    assert not node_cards  # nodes live in the binary FSMESH01 sidecar


def test_tier_params():
    for tier in ("ci", "medium", "large"):
        for part in PARTS:
            p = b.part_params(part, tier)
            assert p["voxel_size"] > 0 and p["n_layers"] > 0
    assert b.part_params("bracket", "ci", voxel_size=3.0)["voxel_size"] == 3.0


# --- build lock ------------------------------------------------------------------------------------------------------

def _dead_pid():
    pr = subprocess.Popen([sys.executable, "-c", "pass"])
    pr.wait()
    return pr.pid


def test_build_lock_acquire_release(tmp_path):
    lp = tmp_path / "build.lock"
    with b.BuildLock(lp, reason="unit test") as lk:
        assert lk.acquired and lp.is_dir()
        tok = (lp / "pid").read_text(encoding="utf-8").split()
        assert int(tok[0]) == os.getpid()
        assert abs(float(tok[2]) - time.time()) < 60
        assert "unit" in tok[3:]
        assert (lp / "owner.txt").read_text(encoding="utf-8").split()[0] == str(os.getpid())
    assert not lp.exists()


def test_build_lock_env_default(tmp_path, monkeypatch):
    lp = tmp_path / "env.lock"
    monkeypatch.setenv("FASTSOLVE_LOCK_PATH", str(lp))
    assert b.BuildLock().path == lp
    monkeypatch.delenv("FASTSOLVE_LOCK_PATH")
    assert str(b.BuildLock().path).replace("\\", "/") == b.DEFAULT_LOCK_PATH


def test_build_lock_released_on_error(tmp_path):
    lp = tmp_path / "err.lock"
    with pytest.raises(ValueError):
        with b.BuildLock(lp):
            raise ValueError("boom")
    assert not lp.exists()


def test_build_lock_stale_dead_pid_recovered(tmp_path):
    lp = tmp_path / "stale.lock"
    lp.mkdir()
    old = time.time() - 4000.0
    (lp / "pid").write_text(f"{_dead_pid()} 2026-01-01T00:00:00 {old:.3f} crashed\n", encoding="utf-8")
    lk = b.BuildLock(lp, poll_s=0.05, timeout_s=5.0)
    with lk:
        assert lk.stale_removed == 1
        assert int((lp / "pid").read_text(encoding="utf-8").split()[0]) == os.getpid()
    assert not lp.exists()


def test_build_lock_stale_owner_txt_convention(tmp_path):
    import datetime
    lp = tmp_path / "ws.lock"
    lp.mkdir()
    iso = datetime.datetime.fromtimestamp(time.time() - 4000.0).isoformat()
    (lp / "owner.txt").write_text(f"{_dead_pid()} {iso}", encoding="utf-8")
    with b.BuildLock(lp, poll_s=0.05, timeout_s=5.0) as lk:
        assert lk.stale_removed == 1


@pytest.mark.parametrize("age_s", [0.0, 4000.0])
def test_build_lock_live_holder_times_out(tmp_path, age_s):
    lp = tmp_path / "held.lock"
    lp.mkdir()
    ts = time.time() - age_s
    (lp / "pid").write_text(f"{os.getpid()} x {ts:.3f} holder\n", encoding="utf-8")
    lk = b.BuildLock(lp, poll_s=0.05, timeout_s=0.3)
    with pytest.raises(TimeoutError):
        lk.acquire()
    assert lk.stale_removed == 0 and lp.is_dir() and not lk.acquired
    assert lk.waited_s >= 0.25


def test_build_lock_fresh_dead_pid_not_stale(tmp_path):
    lp = tmp_path / "fresh.lock"
    lp.mkdir()
    (lp / "pid").write_text(f"{_dead_pid()} x {time.time():.3f} young\n", encoding="utf-8")
    assert not b.BuildLock(lp).is_stale()


# --- memory tracker --------------------------------------------------------------------------------------------------

def test_peak_rss_tracker():
    tr = b.PeakRSSTracker(max_rss_gb=100.0)
    assert tr.max_rss_gb == b.MAX_RSS_GB  # hard ceiling
    cur = tr.before_solve()
    if os.name == "nt":
        assert cur > 1.0
    assert tr.after_solve({"peak_rss_mb": 123.0}) == 123.0
    assert tr.solver_peak_from_summary({"peak_rss_mb": 7.5}) == 7.5
    assert tr.solver_peak_from_summary({}) is None
    for ph in ("mesh", "deck", "solve", "compensate", "mesh"):
        tr.phase(ph)
    r = tr.report()
    assert r["solver_peak_rss_mb"] == 123.0
    if os.name == "nt":
        pk = r["phase_py_peak_rss_mb"]
        assert list(pk) == ["mesh", "deck", "solve", "compensate"] and pk["deck"] <= pk["compensate"]
    assert r["combined_peak_rss_mb"] >= 123.0
    tr.check("ok")
    tiny = b.PeakRSSTracker(max_rss_gb=1e-6)
    tiny.sample()
    if os.name == "nt":
        with pytest.raises(b.RSSCapExceeded):
            tiny.check("tiny")


def test_cli_mesh_only(capsys):
    rc = b.main(["--tier", "ci", "--parts", "bracket", "--mesh-only", "--no-lock"])
    assert rc == 0
    assert "bracket" in capsys.readouterr().out


# --- end to end ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("part", PARTS)
def test_e2e_ci(part, exe, tmp_path):
    r = b.run_part_benchmark(part, "ci", exe_path=exe, threads=THREADS, use_lock=False, timeout=600,
                             work_dir=tmp_path)
    assert r["status"] == "ok", r.get("error")
    for s in r["solves"]:
        assert s["n_steps_written"] == 2
        assert s["finite"]
    assert r["fresh"]["u_finite"]
    assert r["mesh"]["jacobians_ok"] and r["mesh"]["min_jacobian"] > 0
    assert r["fresh"]["mesh"]["jacobians_ok"] and r["fresh"]["mesh"]["min_jacobian"] > 0
    assert r["io"]["fsmesh_magic"] == "FSMESH01" and r["io"]["fseig_magic"] == "FSEIG001"
    if part == "bracket":
        assert r["mesh"]["support_voxels"] > 0 and r["mesh"]["shelf_support_voxels"] > 0
        assert r["solves"][0]["max_springback"] > 0
    if part == "manifold":
        assert r["mesh"]["cavity_part_voxels"] == 0
        assert r["fresh"]["mesh"]["cavity_part_voxels"] == 0
    assert r["fidelity"]["reduction_pct"] >= 80.0
    red = r["fresh"]["fresh_reduction_pct"]
    assert red >= 75.0, f"fresh-grid reduction {red:.1f}% below the 75% floor"
    if red < 80.0:
        import warnings
        warnings.warn(f"{part}: fresh-grid reduction {red:.1f}% below the 80% target")
    assert r["post_comp"]["ok"], r["post_comp"]
    assert r["stl_roundtrip"]["manifold"]["is_valid"], r["stl_roundtrip"]
