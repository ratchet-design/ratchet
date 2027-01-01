"""MCP tool wrappers for fastsolve.am: slice, calibrate, solve and compensate, end to end, on file paths.

Each tool takes plain JSON-typed arguments (str paths, numbers, lists, bools), checks them, runs the native
fastsolve AM pipeline, writes its outputs into out_dir and returns a JSON-serializable dict of numbers and output
paths. Bad input or a failed solve raises AMToolError (a ValueError) with a one-line reason; an MCP server turns
it into a tool error. The tools chain through files:

    am_slice(stl, out_dir)                                   -> deck + slice.json (mesh size check, no solve)
    am_calibrate(measured_x, out_dir)                        -> calibration.json (fitted inherent strain)
    am_solve(stl, out_dir, inherent_strain=calibration.json) -> am_summary.json + part.vtk (distortion, stress)
    am_compensate(stl, out_stl, out_dir, inherent_strain=..) -> pre-warped STL + compensation.json

inherent_strain is everywhere one of: None (the material preset), a number (isotropic), a list of 3 or 6 strains
[exx, eyy, ezz(, exy, eyz, ezx)] (tensor shear), or the path of a calibration JSON from am_calibrate.

The module does not import the MCP SDK. register_tools(server) adds the tools to any server with a FastMCP-style
.tool() decorator (mcp.server.fastmcp.FastMCP, mcp.server.mcpserver.MCPServer); `python -m fastsolve.am.mcp_tools`
runs a stdio server when the `mcp` package is installed. Units: mm, MPa.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Literal, Optional, Union

import numpy as np

from .deck_gen import MATERIALS, generate_am_deck, get_material, parse_plastic_curve, validate_plastic_curve

MaterialName = Literal["Ti6Al4V", "IN718", "SS316L", "AlSi10Mg"]
CalibrationMode = Literal["isotropic", "in_plane_isotropic", "orthotropic"]
CalibrationMethod = Literal["linear_basis", "least_squares"]
StrainArg = Union[None, float, list, str]
CurveArg = Union[None, str, list]

MAX_ABS_STRAIN = 0.1          # |inherent strain| above this is a units mistake, not a strain
_MODE_NPARAMS = {"isotropic": 1, "in_plane_isotropic": 2, "orthotropic": 3}


class AMToolError(ValueError):
    """A tool input or run problem, with a message meant for the caller (an agent or a person)."""


# --- argument checks -------------------------------------------------------------------------------------------------

def _in_file(path, what, suffixes=None) -> Path:
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise AMToolError(f"{what}: give a file path")
    p = Path(path).expanduser()
    if not p.is_file():
        raise AMToolError(f"{what}: file not found: {p}")
    if suffixes and p.suffix.lower() not in suffixes:
        raise AMToolError(f"{what}: expected a {' or '.join(suffixes)} file, got {p.name}")
    return p.resolve()


def _out_dir(out_dir) -> Path:
    if not isinstance(out_dir, (str, Path)) or not str(out_dir).strip():
        raise AMToolError("out_dir: give a folder path for the outputs")
    d = Path(out_dir).expanduser()
    if d.exists() and not d.is_dir():
        raise AMToolError(f"out_dir: {d} exists and is not a folder")
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise AMToolError(f"out_dir: cannot create {d}: {e}") from None
    return d.resolve()


def _material(material) -> str:
    try:
        return get_material(material).name
    except (KeyError, TypeError):
        raise AMToolError(f"material: unknown {material!r}; one of {', '.join(MATERIALS)}") from None


def _positive(v, what, allow_none=False):
    if v is None and allow_none:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise AMToolError(f"{what}: a number > 0, got {v!r}") from None
    if not math.isfinite(f) or f <= 0.0:
        raise AMToolError(f"{what}: a number > 0, got {v!r}")
    return f


def _pos_int(v, what, allow_none=True, minimum=1):
    if v is None and allow_none:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or int(v) < minimum:
        raise AMToolError(f"{what}: an integer >= {minimum}, got {v!r}")
    return int(v)


def _voxel_size(v):
    if isinstance(v, (list, tuple)):
        if len(v) not in (1, 2):
            raise AMToolError(f"voxel_size: a number or [dx, dy] in mm, got {len(v)} values")
        vals = tuple(_positive(x, "voxel_size") for x in v)
        return vals[0] if len(vals) == 1 else vals
    return _positive(v, "voxel_size")


def _strain_values(vals, what):
    try:
        a = np.asarray(vals, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        raise AMToolError(f"{what}: numbers only, got {vals!r}") from None
    if a.size not in (1, 3, 6):
        raise AMToolError(f"{what}: 1, 3 or 6 strains [exx, eyy, ezz(, exy, eyz, ezx)], got {a.size}")
    if not np.all(np.isfinite(a)):
        raise AMToolError(f"{what}: non-finite value in {a.tolist()}")
    if np.max(np.abs(a)) > MAX_ABS_STRAIN:
        raise AMToolError(f"{what}: |strain| <= {MAX_ABS_STRAIN} expected (mm/mm, not %), got {a.tolist()}")
    return float(a[0]) if a.size == 1 else tuple(float(x) for x in a)


def resolve_inherent_strain(inherent_strain: StrainArg):
    """None, a number, a list of 3 / 6 strains, or a calibration JSON path -> what generate_am_deck takes."""
    if inherent_strain is None:
        return None
    if isinstance(inherent_strain, bool):
        raise AMToolError("inherent_strain: a number, a list of 3 or 6 strains, or a calibration JSON path")
    if isinstance(inherent_strain, (int, float)):
        return _strain_values([inherent_strain], "inherent_strain")
    if isinstance(inherent_strain, (str, Path)):
        s = str(inherent_strain).strip()
        try:                         # a number passed as text
            return _strain_values([float(s)], "inherent_strain")
        except ValueError:
            pass
        p = _in_file(s, "inherent_strain (calibration JSON)", (".json",))
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError) as e:
            raise AMToolError(f"inherent_strain: cannot read calibration JSON {p}: {e}") from None
        if not isinstance(d, dict) or "strain_tensor" not in d:
            raise AMToolError(f"inherent_strain: {p} has no 'strain_tensor' (write it with am_calibrate)")
        return _strain_values(d["strain_tensor"], f"inherent_strain ({p.name} strain_tensor)")
    if isinstance(inherent_strain, (list, tuple)):
        return _strain_values(inherent_strain, "inherent_strain")
    raise AMToolError("inherent_strain: a number, a list of 3 or 6 strains, or a calibration JSON path")


def _plastic_curve(plastic_curve: CurveArg):
    if plastic_curve is None:
        return None
    try:
        if isinstance(plastic_curve, str):
            return parse_plastic_curve(plastic_curve)
        return validate_plastic_curve(plastic_curve)
    except ValueError as e:
        raise AMToolError(f"plastic_curve: {e}") from None


def _read_stl(path):
    from .stl import is_watertight, read_stl
    p = _in_file(path, "stl_path", (".stl",))
    try:
        stl = read_stl(p)
    except Exception as e:                       # truncated / not an STL
        raise AMToolError(f"stl_path: cannot read {p.name} as an STL: {e}") from None
    if len(stl.faces) == 0:
        raise AMToolError(f"stl_path: {p.name} has no triangles")
    warnings = []
    if not is_watertight(stl):
        warnings.append("STL is not watertight (open or non-manifold edges): the voxel fill may be wrong")
    if stl.volume() <= 0:
        warnings.append("STL has non-positive signed volume (inward normals?)")
    return p, stl, warnings


def _layer_args(layer_thickness, n_layers, overhang_angle_deg):
    if layer_thickness is not None and n_layers is not None:
        raise AMToolError("give layer_thickness or n_layers, not both")
    try:
        oa = float(overhang_angle_deg)
    except (TypeError, ValueError):
        oa = float("nan")
    if not 0.0 < oa < 90.0:
        raise AMToolError(f"overhang_angle_deg: a number in (0, 90), got {overhang_angle_deg!r}")
    return oa


def _mesh(stl, voxel_size, layer_thickness, n_layers, supports, overhang_angle_deg, base_layers, base_height):
    from .mesher import voxelize_and_mesh
    oa = _layer_args(layer_thickness, n_layers, overhang_angle_deg)
    vs = _voxel_size(voxel_size)
    lt = _positive(layer_thickness, "layer_thickness", allow_none=True)
    nl = _pos_int(n_layers, "n_layers")
    bl = _pos_int(base_layers, "base_layers", allow_none=False)
    bh = _positive(base_height, "base_height", allow_none=True)
    try:
        mesh = voxelize_and_mesh(stl, vs, lt, nl, bool(supports), oa, bl, bh)
    except (ValueError, RuntimeError) as e:
        raise AMToolError(f"meshing failed: {e}") from None
    if len(mesh.part_eids) == 0:
        raise AMToolError("meshing produced no part voxels: voxel_size is too coarse for this STL")
    return mesh, dict(voxel_size=vs, layer_thickness=lt, n_layers=nl, supports=bool(supports),
                      overhang_angle_deg=oa, base_layers=bl, base_height=bh)


def _solver_call(fn, *args, **kw):
    """Run a solver step; turn its failures into AMToolError with the solver's own message."""
    try:
        return fn(*args, **kw)
    except AMToolError:
        raise
    except FileNotFoundError as e:
        raise AMToolError(f"fastsolve executable not found ({e}); set FASTSOLVE_EXE or pass exe_path") from None
    except subprocess.TimeoutExpired as e:
        raise AMToolError(f"fastsolve timed out after {e.timeout} s") from None
    except RuntimeError as e:
        msg = str(e)
        raise AMToolError(msg if len(msg) <= 4000 else msg[:1500] + "\n...\n" + msg[-2500:]) from None
    except (ValueError, KeyError) as e:
        raise AMToolError(f"invalid input: {e}") from None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _mesh_stats(mesh):
    return {"n_nodes": int(mesh.n_nodes), "n_elems": int(mesh.n_elems), "n_dof": int(3 * mesh.n_nodes),
            "n_layers": int(mesh.n_layers), "spacing_mm": [float(v) for v in mesh.spacing],
            "z_shift_mm": float(mesh.z_shift), "part_voxels": int(mesh.part_voxel_grid.sum()),
            "support_voxels": int(mesh.support_voxel_grid.sum()), "base_elems": int(len(mesh.base_eids)),
            "support_elems": int(mesh.n_support_elems)}


# --- tools -----------------------------------------------------------------------------------------------------------

def am_slice(stl_path: str, out_dir: str, voxel_size: Union[float, list] = 2.0, layer_thickness: Optional[float] = None,
             n_layers: Optional[int] = None, supports: bool = True, overhang_angle_deg: float = 45.0,
             base_layers: int = 2, base_height: Optional[float] = None, material: MaterialName = "Ti6Al4V",
             steps_per_layer: int = 1, binary_mesh: bool = True) -> dict:
    """Voxelize an STL into the layered C3D10 build mesh (baseplate, layers, overhang supports) and write the
    fastsolve build deck to out_dir. No solve: use it to check the mesh size (n_dof) before am_solve.

    Returns mesh counts, the deck / sidecar paths and out_dir/slice.json (the same dict)."""
    t0 = time.perf_counter()
    p, stl, warnings = _read_stl(stl_path)
    d = _out_dir(out_dir)
    mat = _material(material)
    if steps_per_layer not in (1, 2):
        raise AMToolError(f"steps_per_layer: 1 or 2, got {steps_per_layer!r}")
    mesh, margs = _mesh(stl, voxel_size, layer_thickness, n_layers, supports, overhang_angle_deg, base_layers,
                        base_height)
    di = _solver_call(generate_am_deck, mesh, d, mat, cutoff=True, steps_per_layer=steps_per_layer,
                      binary_mesh=bool(binary_mesh))
    out = {"tool": "am_slice", "stl_path": str(p), "out_dir": str(d), "n_triangles": int(len(stl.faces)),
           "material": mat, **_mesh_stats(mesh), "mesh_args": margs, "deck_path": str(di.deck_path),
           "fseig_path": str(di.fseig_path), "fsmesh_path": None if di.fsmesh_path is None else str(di.fsmesh_path),
           "n_steps": int(di.n_steps), "warnings": warnings, "runtime_s": time.perf_counter() - t0}
    js = d / "slice.json"
    out["slice_json"] = str(js)
    out = _jsonable(out)
    js.write_text(json.dumps(out, indent=2))
    return out


def am_calibrate(measured_x_path: str, out_dir: str, measured_y_path: Optional[str] = None,
                 mode: CalibrationMode = "isotropic", material: MaterialName = "Ti6Al4V",
                 method: CalibrationMethod = "linear_basis", x0: Optional[list] = None,
                 coupon: Optional[dict] = None, plastic: bool = False, plastic_curve: CurveArg = None,
                 threads: Optional[int] = None, tol: float = 1e-9, exe_path: Optional[str] = None) -> dict:
    """Fit the inherent strain to measured cantilever coupon profiles (top centreline u_z after the teeth cut).

    measured_x_path / measured_y_path: .csv (s, uz columns, mm) or .json {"s": [...], "uz": [...]}. orthotropic
    needs the y coupon too. coupon: CantileverSpec overrides, e.g. {"length": 36, "dz": 2}. Writes
    out_dir/calibration.json (pass it as inherent_strain to am_solve / am_compensate). A fit that does not converge
    is returned with success=false, not raised."""
    from .calibrate import CantileverSpec, calibrate_inherent_strain, load_profile
    t0 = time.perf_counter()
    if mode not in _MODE_NPARAMS:
        raise AMToolError(f"mode: one of {', '.join(_MODE_NPARAMS)}, got {mode!r}")
    if method not in ("linear_basis", "least_squares"):
        raise AMToolError(f"method: linear_basis or least_squares, got {method!r}")
    if mode == "orthotropic" and not measured_y_path:
        raise AMToolError("mode orthotropic needs measured_y_path (the y coupon profile)")
    profiles = []
    for what, path in (("measured_x_path", measured_x_path), ("measured_y_path", measured_y_path)):
        if path is None:
            profiles.append(None)
            continue
        pp = _in_file(path, what, (".csv", ".json", ".txt"))
        try:
            s, uz = load_profile(pp)
        except Exception as e:
            raise AMToolError(f"{what}: cannot read the profile {pp.name}: {e}") from None
        if len(s) < 3 or not (np.all(np.isfinite(s)) and np.all(np.isfinite(uz))):
            raise AMToolError(f"{what}: need >= 3 finite (s, uz) rows, got {len(s)}")
        profiles.append((s, uz))
    d = _out_dir(out_dir)
    mat = _material(material)
    if x0 is not None:
        try:
            x0 = [float(v) for v in x0]
        except (TypeError, ValueError):
            raise AMToolError(f"x0: a list of {_MODE_NPARAMS[mode]} numbers, got {x0!r}") from None
        if len(x0) != _MODE_NPARAMS[mode]:
            raise AMToolError(f"x0: mode {mode} has {_MODE_NPARAMS[mode]} parameter(s), got {len(x0)}")
    spec_kw = dict(coupon or {})
    allowed = set(CantileverSpec.__dataclass_fields__) - {"orientation"}
    bad = sorted(set(spec_kw) - allowed)
    if bad:
        raise AMToolError(f"coupon: unknown key(s) {bad}; allowed: {', '.join(sorted(allowed))}")
    try:
        spec_x, spec_y = CantileverSpec(orientation="x", **spec_kw), CantileverSpec(orientation="y", **spec_kw)
    except TypeError as e:
        raise AMToolError(f"coupon: {e}") from None
    curve = _plastic_curve(plastic_curve)
    r = _solver_call(calibrate_inherent_strain, profiles[0], profiles[1], mode, mat, spec_x, spec_y, x0, d / "work",
                     exe_path, _pos_int(threads, "threads"), _positive(tol, "tol"), method=method,
                     plastic=bool(plastic), plastic_curve=curve)
    out = {"tool": "am_calibrate", "out_dir": str(d), "material": mat, **r.to_dict(),
           "runtime_s": time.perf_counter() - t0}
    js = d / "calibration.json"
    out["calibration_json"] = str(js)
    out = _jsonable(out)
    js.write_text(json.dumps(out, indent=2))
    # the predicted profiles stay in the JSON; the reply keeps only the numbers
    return {k: v for k, v in out.items() if k not in ("predicted_x", "predicted_y")}


def am_solve(stl_path: str, out_dir: str, material: MaterialName = "Ti6Al4V", inherent_strain: StrainArg = None,
             voxel_size: Union[float, list] = 2.0, layer_thickness: Optional[float] = None,
             n_layers: Optional[int] = None, supports: bool = True, overhang_angle_deg: float = 45.0,
             base_layers: int = 2, base_height: Optional[float] = None, support_stiffness: float = 0.10,
             scan_rotation_deg: float = 0.0, cutoff: bool = True, plastic: bool = False,
             plastic_curve: CurveArg = None, nlgeom: bool = True, write_vtk: bool = True,
             vtk_step: Literal["cutoff", "as_built"] = "cutoff", threads: Optional[int] = None, tol: float = 1e-7,
             timeout_s: float = 600.0, exe_path: Optional[str] = None) -> dict:
    """Simulate the layer-by-layer build (and cut-off from the plate) of an STL with the native fastsolve
    inherent-strain solver. Writes out_dir/am_summary.json and, with write_vtk, out_dir/part.vtk (part only).

    Returns max |u| as built and after cut-off (mm), peak von Mises (MPa), mesh size and output paths."""
    from .runner import export_summary_json, export_vtk, run_fastsolve_am
    t0 = time.perf_counter()
    p, stl, warnings = _read_stl(stl_path)
    d = _out_dir(out_dir)
    mat = _material(material)
    strain = resolve_inherent_strain(inherent_strain)
    curve = _plastic_curve(plastic_curve)
    ss = _positive(support_stiffness, "support_stiffness")
    if vtk_step not in ("cutoff", "as_built"):
        raise AMToolError(f"vtk_step: cutoff or as_built, got {vtk_step!r}")
    if vtk_step == "cutoff" and not cutoff and write_vtk:
        vtk_step = "as_built"
    mesh, margs = _mesh(stl, voxel_size, layer_thickness, n_layers, supports, overhang_angle_deg, base_layers,
                        base_height)
    di = _solver_call(generate_am_deck, mesh, d, mat, strain, float(scan_rotation_deg), ss, cutoff=bool(cutoff),
                      nlgeom=bool(nlgeom), plastic=bool(plastic), plastic_curve=curve)
    res = _solver_call(run_fastsolve_am, mesh, di, exe_path=exe_path, tol=_positive(tol, "tol"),
                       threads=_pos_int(threads, "threads"), timeout=_positive(timeout_s, "timeout_s"), compute_vm=True)
    js = export_summary_json(res, d / "am_summary.json",
                             {"stl": str(p), "material": mat, "plastic": di.plastic,
                              "plastic_curve": [list(r) for r in di.plastic_curve]})
    vtk = None
    if write_vtk:
        vtk = str(_solver_call(export_vtk, mesh, res, d / "part.vtk", step=vtk_step))
    m = res.metrics
    return _jsonable({
        "tool": "am_solve", "stl_path": str(p), "out_dir": str(d), "material": mat,
        "inherent_strain": None if di.layer_strains is None else np.asarray(di.layer_strains)[0].tolist(),
        "plastic": bool(di.plastic), "nlgeom": bool(nlgeom), "cutoff": bool(cutoff), **_mesh_stats(mesh),
        "mesh_args": margs, "max_disp_as_built_mm": m.get("max_disp_as_built"),
        "max_disp_cutoff_mm": m.get("max_disp_cutoff"), "max_vm_as_built_mpa": m.get("max_vm_as_built"),
        "max_vm_cutoff_mpa": m.get("max_vm_cutoff"), "solver_runtime_s": res.runtime_s,
        "summary_json": str(js), "vtk_path": vtk, "warnings": warnings, "runtime_s": time.perf_counter() - t0})


def am_compensate(stl_path: str, out_stl_path: str, out_dir: str, material: MaterialName = "Ti6Al4V",
                  inherent_strain: StrainArg = None, voxel_size: Union[float, list] = 2.0,
                  layer_thickness: Optional[float] = None, n_layers: Optional[int] = None, supports: bool = True,
                  overhang_angle_deg: float = 45.0, base_layers: int = 2, base_height: Optional[float] = None,
                  support_stiffness: float = 0.10, scan_rotation_deg: float = 0.0, max_iters: int = 3,
                  alpha: float = 1.0, tol_max_err_mm: float = 1e-3, plastic: bool = False,
                  plastic_curve: CurveArg = None, screen_then_verify: bool = False,
                  verify_uncompensated_plastic: bool = False, nlgeom: bool = True,
                  write_predicted_stl: bool = True, threads: Optional[int] = None, tol: float = 1e-7,
                  exe_path: Optional[str] = None) -> dict:
    """Pre-warp an STL so that after the build and cut-off it matches the target shape (fixed-point iteration
    X_{k+1} = X_k - alpha (X_k + u_k - target)). Writes the compensated STL to out_stl_path,
    out_dir/compensation.json and, with write_predicted_stl, out_dir/predicted.stl (the predicted as-printed
    shape of the compensated STL).

    screen_then_verify: elastic iterations, then one elastoplastic check of the result. Returns the max / rms
    shape error before and after (mm), the error reduction (%) and the output paths."""
    from .compensate import compensate_stl
    from .stl import write_stl
    t0 = time.perf_counter()
    p, stl, warnings = _read_stl(stl_path)
    if not isinstance(out_stl_path, (str, Path)) or Path(out_stl_path).suffix.lower() != ".stl":
        raise AMToolError(f"out_stl_path: a .stl file path, got {out_stl_path!r}")
    out_stl = Path(out_stl_path).expanduser()
    if out_stl.resolve() == p:
        raise AMToolError("out_stl_path: must differ from stl_path (the target is not overwritten)")
    d = _out_dir(out_dir)
    mat = _material(material)
    strain = resolve_inherent_strain(inherent_strain)
    curve = _plastic_curve(plastic_curve)
    if verify_uncompensated_plastic and not screen_then_verify:
        raise AMToolError("verify_uncompensated_plastic needs screen_then_verify=true")
    oa = _layer_args(layer_thickness, n_layers, overhang_angle_deg)
    mi = _pos_int(max_iters, "max_iters", allow_none=False, minimum=0)
    r = _solver_call(compensate_stl, stl, mat, strain, _voxel_size(voxel_size),
                     _positive(layer_thickness, "layer_thickness", allow_none=True), _pos_int(n_layers, "n_layers"),
                     bool(supports), oa, _positive(support_stiffness, "support_stiffness"), float(scan_rotation_deg),
                     _pos_int(base_layers, "base_layers", allow_none=False),
                     _positive(base_height, "base_height", allow_none=True), 1, mi, _positive(alpha, "alpha"),
                     _positive(tol_max_err_mm, "tol_max_err_mm"), d / "work", exe_path, _pos_int(threads, "threads"),
                     _positive(tol, "tol"), plastic=bool(plastic), plastic_curve=curve,
                     screen_then_verify=bool(screen_then_verify),
                     verify_uncompensated_plastic=bool(verify_uncompensated_plastic), nlgeom=bool(nlgeom))
    out_stl.parent.mkdir(parents=True, exist_ok=True)
    write_stl(out_stl, r.compensated_stl)
    pred = None
    if write_predicted_stl and r.final_predicted_stl is not None:
        pred = str(write_stl(d / "predicted.stl", r.final_predicted_stl))
    out = {"tool": "am_compensate", "stl_path": str(p), "out_dir": str(d), "material": mat,
           "out_stl_path": str(out_stl.resolve()), "predicted_stl_path": pred, **r.to_dict(),
           "n_solves": len(r.history), "warnings": warnings, "runtime_s": time.perf_counter() - t0}
    js = d / "compensation.json"
    out["compensation_json"] = str(js)
    out = _jsonable(out)
    js.write_text(json.dumps(out, indent=2))
    return out


TOOLS = {"am_slice": am_slice, "am_calibrate": am_calibrate, "am_solve": am_solve, "am_compensate": am_compensate}


def register_tools(server: Any, prefix: str = "") -> list:
    """Add the four tools to an MCP server with a FastMCP-style .tool(name=..., description=...) decorator.
    Returns the registered names. The server turns an AMToolError into a tool error result."""
    names = []
    for name, fn in TOOLS.items():
        full = prefix + name
        server.tool(name=full, description=(fn.__doc__ or "").strip())(fn)
        names.append(full)
    return names


def _make_server(name="fastsolve-am"):
    try:
        from mcp.server.fastmcp import FastMCP
        return FastMCP(name)
    except ImportError:
        pass
    try:
        from mcp.server.mcpserver import MCPServer
        return MCPServer(name)
    except ImportError:
        raise SystemExit("the MCP SDK is not installed: pip install mcp (or wire register_tools into a server)")


def main():
    server = _make_server()
    register_tools(server)
    server.run()


if __name__ == "__main__":
    main()
