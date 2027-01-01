"""fastsolve.am.mcp_tools: argument checks, outputs and MCP registration of am_slice / am_calibrate / am_solve /
am_compensate, plus one end-to-end chain (calibrate -> slice -> solve -> compensate) on the Wave 3B aerospace
bracket at the ci tier (~20k DOF). The end-to-end test skips when no fastsolve binary is found (FASTSOLVE_EXE).

Run:
    python -m pytest -q fastsolve/tests/test_am_mcp_tools.py
"""
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "fastsolve" / "bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fastsolve.am as am  # noqa: E402
from fastsolve.am import mcp_tools as mt  # noqa: E402
from fastsolve.am.mcp_tools import AMToolError  # noqa: E402

THREADS = 2


@pytest.fixture
def box_stl(tmp_path):
    return str(am.write_stl(tmp_path / "box.stl", am.make_box_stl(12.0, 8.0, 6.0)))


def _profile_csv(path, s, uz):
    path.write_text("s,uz\n" + "\n".join(f"{float(a)!r},{float(b)!r}" for a, b in zip(s, uz)))
    return str(path)


# --- inherent strain / plastic curve arguments -----------------------------------------------------------------------

def test_resolve_inherent_strain_forms(tmp_path):
    r = mt.resolve_inherent_strain
    assert r(None) is None
    assert r(-0.002) == -0.002 and r("-0.002") == -0.002
    assert r([-0.004, -0.004, -0.002]) == (-0.004, -0.004, -0.002)
    assert r([-0.004, -0.004, -0.002, 0, 0, 1e-4]) == (-0.004, -0.004, -0.002, 0.0, 0.0, 1e-4)
    js = tmp_path / "calibration.json"
    js.write_text(json.dumps({"strain_tensor": [-0.003, -0.003, -0.003, 0, 0, 0]}))
    assert r(str(js)) == (-0.003, -0.003, -0.003, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("bad,msg", [
    ([-0.001, -0.002], "1, 3 or 6"),
    ([0.5], "not %"),
    ([float("nan"), 0, 0], "non-finite"),
    (True, "a number"),
    ({"exx": 1}, "a number"),
    ("nope.json", "file not found"),
])
def test_resolve_inherent_strain_errors(bad, msg):
    with pytest.raises(AMToolError, match=msg):
        mt.resolve_inherent_strain(bad)


def test_resolve_inherent_strain_json_without_tensor(tmp_path):
    js = tmp_path / "x.json"
    js.write_text(json.dumps({"params": [1]}))
    with pytest.raises(AMToolError, match="strain_tensor"):
        mt.resolve_inherent_strain(str(js))
    js.write_text("{broken")
    with pytest.raises(AMToolError, match="cannot read"):
        mt.resolve_inherent_strain(str(js))


def test_plastic_curve_forms():
    assert mt._plastic_curve(None) is None
    assert mt._plastic_curve("500:0,600:0.05") == ((500.0, 0.0), (600.0, 0.05))
    assert mt._plastic_curve([[500, 0], [600, 0.05]]) == ((500.0, 0.0), (600.0, 0.05))
    with pytest.raises(AMToolError, match="plastic_curve"):
        mt._plastic_curve([[500, 0.1], [600, 0.05]])


# --- am_slice (no solver needed) -------------------------------------------------------------------------------------

def test_slice_outputs(box_stl, tmp_path):
    out = mt.am_slice(box_stl, str(tmp_path / "slice"), voxel_size=2.0, layer_thickness=2.0)
    assert out["tool"] == "am_slice" and out["n_triangles"] == 12 and out["warnings"] == []
    assert out["n_layers"] == 3 and out["part_voxels"] == 6 * 4 * 3 and out["n_dof"] == 3 * out["n_nodes"]
    for k in ("deck_path", "fseig_path", "fsmesh_path", "slice_json"):
        assert Path(out[k]).is_file(), k
    assert json.loads(Path(out["slice_json"]).read_text()) == out
    json.dumps(out)


def test_slice_ascii_deck_and_material(box_stl, tmp_path):
    out = mt.am_slice(box_stl, str(tmp_path / "s"), voxel_size=[3.0, 2.0], n_layers=2, binary_mesh=False,
                      material="in718")
    assert out["material"] == "IN718" and out["fsmesh_path"] is None and out["spacing_mm"][:2] == [3.0, 2.0]


@pytest.mark.parametrize("kw,msg", [
    ({"material": "steel"}, "unknown 'steel'"),
    ({"voxel_size": 0}, "voxel_size"),
    ({"voxel_size": [1, 2, 3]}, "voxel_size"),
    ({"layer_thickness": 1.0, "n_layers": 3}, "not both"),
    ({"n_layers": 2.5}, "n_layers"),
    ({"overhang_angle_deg": 95}, "overhang_angle_deg"),
    ({"steps_per_layer": 3}, "steps_per_layer"),
    ({"base_layers": 0}, "base_layers"),
])
def test_slice_bad_args(box_stl, tmp_path, kw, msg):
    with pytest.raises(AMToolError, match=msg):
        mt.am_slice(box_stl, str(tmp_path / "s"), **kw)


def test_slice_bad_files(tmp_path, box_stl):
    with pytest.raises(AMToolError, match="file not found"):
        mt.am_slice(str(tmp_path / "missing.stl"), str(tmp_path / "o"))
    (tmp_path / "part.step").write_text("ISO-10303-21;")
    with pytest.raises(AMToolError, match=r"\.stl file"):
        mt.am_slice(str(tmp_path / "part.step"), str(tmp_path / "o"))
    (tmp_path / "junk.stl").write_bytes(b"\x00\x01garbage")
    with pytest.raises(AMToolError, match="junk.stl"):
        mt.am_slice(str(tmp_path / "junk.stl"), str(tmp_path / "o"))
    (tmp_path / "afile").write_text("x")
    with pytest.raises(AMToolError, match="not a folder"):
        mt.am_slice(box_stl, str(tmp_path / "afile"))
    with pytest.raises(AMToolError, match="out_dir"):
        mt.am_slice(box_stl, "")


def test_slice_open_stl_warns(tmp_path):
    box = am.make_box_stl(6.0, 6.0, 4.0)
    open_box = am.STLMesh(box.vertices, box.faces[:-1])
    p = am.write_stl(tmp_path / "open.stl", open_box)
    out = mt.am_slice(str(p), str(tmp_path / "o"), voxel_size=2.0, layer_thickness=2.0)
    assert any("watertight" in w for w in out["warnings"])


# --- calibrate / solve / compensate argument checks (no solve reached) -----------------------------------------------

def test_calibrate_bad_args(tmp_path):
    s = np.linspace(0, 36, 13)
    csv = _profile_csv(tmp_path / "x.csv", s, -1e-3 * s)
    with pytest.raises(AMToolError, match="measured_y_path"):
        mt.am_calibrate(csv, str(tmp_path / "c"), mode="orthotropic")
    with pytest.raises(AMToolError, match="mode"):
        mt.am_calibrate(csv, str(tmp_path / "c"), mode="anisotropic")
    with pytest.raises(AMToolError, match="method"):
        mt.am_calibrate(csv, str(tmp_path / "c"), method="newton")
    with pytest.raises(AMToolError, match="x0"):
        mt.am_calibrate(csv, str(tmp_path / "c"), x0=[-0.001, -0.001])
    with pytest.raises(AMToolError, match="coupon: unknown key"):
        mt.am_calibrate(csv, str(tmp_path / "c"), coupon={"lenght": 30})
    short = _profile_csv(tmp_path / "short.csv", [0, 1], [0, 0])
    with pytest.raises(AMToolError, match=">= 3"):
        mt.am_calibrate(short, str(tmp_path / "c"))
    with pytest.raises(AMToolError, match="file not found"):
        mt.am_calibrate(str(tmp_path / "none.csv"), str(tmp_path / "c"))


def test_compensate_bad_args(box_stl, tmp_path):
    with pytest.raises(AMToolError, match="must differ"):
        mt.am_compensate(box_stl, box_stl, str(tmp_path / "c"))
    with pytest.raises(AMToolError, match=r"\.stl file path"):
        mt.am_compensate(box_stl, str(tmp_path / "out.obj"), str(tmp_path / "c"))
    with pytest.raises(AMToolError, match="screen_then_verify"):
        mt.am_compensate(box_stl, str(tmp_path / "out.stl"), str(tmp_path / "c"), verify_uncompensated_plastic=True)
    with pytest.raises(AMToolError, match="max_iters"):
        mt.am_compensate(box_stl, str(tmp_path / "out.stl"), str(tmp_path / "c"), max_iters=-1)
    with pytest.raises(AMToolError, match="inherent_strain"):
        mt.am_compensate(box_stl, str(tmp_path / "out.stl"), str(tmp_path / "c"), inherent_strain=[1, 2])


def test_solve_missing_exe(box_stl, tmp_path, monkeypatch):
    import fastsolve.am.runner as runner
    monkeypatch.delenv("FASTSOLVE_EXE", raising=False)
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    with pytest.raises(AMToolError, match="FASTSOLVE_EXE"):
        mt.am_solve(box_stl, str(tmp_path / "s"), voxel_size=2.0, layer_thickness=2.0,
                    exe_path=str(tmp_path / "nope.exe"))


def test_solve_bad_args(box_stl, tmp_path):
    with pytest.raises(AMToolError, match="vtk_step"):
        mt.am_solve(box_stl, str(tmp_path / "s"), vtk_step="all")
    with pytest.raises(AMToolError, match="support_stiffness"):
        mt.am_solve(box_stl, str(tmp_path / "s"), support_stiffness=0)
    with pytest.raises(AMToolError, match="plastic_curve"):
        mt.am_solve(box_stl, str(tmp_path / "s"), plastic_curve="abc")


# --- MCP registration ------------------------------------------------------------------------------------------------

class _FakeServer:
    def __init__(self):
        self.tools = {}

    def tool(self, name=None, description=None):
        def deco(fn):
            self.tools[name] = (fn, description)
            return fn
        return deco


def test_register_tools_and_types():
    srv = _FakeServer()
    names = mt.register_tools(srv, prefix="fs_")
    assert names == ["fs_am_slice", "fs_am_calibrate", "fs_am_solve", "fs_am_compensate"]
    for n in names:
        fn, desc = srv.tools[n]
        assert desc and len(desc) > 40
        sig = inspect.signature(fn)
        missing = [p.name for p in sig.parameters.values() if p.annotation is inspect.Parameter.empty]
        assert not missing, f"{n}: untyped parameters {missing}"
        assert sig.return_annotation is not inspect.Signature.empty
    assert issubclass(AMToolError, ValueError)


# --- end to end on a small real part ---------------------------------------------------------------------------------

def test_e2e_calibrate_slice_solve_compensate(exe, tmp_path):
    """Calibrate from a synthetic coupon (truth -0.003), then slice, solve and compensate the aerospace bracket
    (Wave 3B, ci tier) with the calibration JSON, all through the tool layer."""
    import bench_am_realparts as b
    truth = -0.003
    s, uz = am.simulate_cantilever_profile(am.calibrate.params_to_strain([truth], "isotropic"),
                                           am.CantileverSpec(orientation="x"), work_dir=tmp_path / "truth",
                                           exe_path=exe, threads=THREADS)
    csv = _profile_csv(tmp_path / "coupon_x.csv", s, uz)
    cal = mt.am_calibrate(csv, str(tmp_path / "cal"), x0=[-0.001], threads=THREADS, exe_path=str(exe))
    assert cal["success"] and abs(cal["params"][0] - truth) <= 1e-5 * abs(truth), cal
    assert Path(cal["calibration_json"]).is_file() and "predicted_x" not in cal
    assert json.loads(Path(cal["calibration_json"]).read_text())["predicted_x"]["s"]
    json.dumps(cal)

    stl = str(am.write_stl(tmp_path / "bracket.stl", b.PARTS["bracket"]()))
    grid = b.TIERS["ci"]["bracket"]
    mesh_kw = {"voxel_size": grid["voxel_size"], "n_layers": grid["n_layers"]}
    sl = mt.am_slice(stl, str(tmp_path / "slice"), **mesh_kw)
    assert 10_000 <= sl["n_dof"] <= 40_000 and sl["support_elems"] > 0 and sl["warnings"] == []

    so = mt.am_solve(stl, str(tmp_path / "solve"), inherent_strain=cal["calibration_json"], threads=THREADS,
                     exe_path=str(exe), **mesh_kw)
    assert so["n_dof"] == sl["n_dof"]
    assert so["inherent_strain"] == pytest.approx([cal["params"][0]] * 3 + [0, 0, 0], abs=1e-12)
    for k in ("max_disp_as_built_mm", "max_disp_cutoff_mm", "max_vm_as_built_mpa", "max_vm_cutoff_mpa"):
        assert so[k] is not None and np.isfinite(so[k]) and so[k] > 0, k
    assert so["max_disp_cutoff_mm"] < 5.0 and so["max_vm_as_built_mpa"] < 1e5
    assert Path(so["summary_json"]).is_file() and Path(so["vtk_path"]).stat().st_size > 1000
    assert json.loads(Path(so["summary_json"]).read_text())["metrics"]["max_disp_cutoff"] == so["max_disp_cutoff_mm"]
    json.dumps(so)

    co = mt.am_compensate(stl, str(tmp_path / "out" / "bracket_comp.stl"), str(tmp_path / "comp"),
                          inherent_strain=cal["calibration_json"], max_iters=2, threads=THREADS, exe_path=str(exe),
                          **mesh_kw)
    assert co["n_solves"] == 3 and co["final_max_error"] < co["initial_max_error"]
    assert co["error_reduction_pct"] > 30.0, co["error_reduction_pct"]
    assert co["initial_max_error"] == pytest.approx(so["max_disp_cutoff_mm"], rel=0.5)
    comp = am.read_stl(co["out_stl_path"])
    target = am.read_stl(stl)
    assert am.is_watertight(comp) and len(comp.faces) == len(target.faces)
    # read_stl may renumber vertices, so compare the shapes: bounding box and volume
    bb = lambda m: np.concatenate([m.vertices.min(0), m.vertices.max(0)])  # noqa: E731
    shift = np.abs(bb(comp) - bb(target)).max()
    assert 0.0 < shift < 5.0 and comp.volume() == pytest.approx(target.volume(), rel=0.05)
    assert Path(co["predicted_stl_path"]).is_file() and Path(co["compensation_json"]).is_file()
    json.dumps(co)
