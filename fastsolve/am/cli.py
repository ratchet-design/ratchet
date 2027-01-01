"""python -m fastsolve.am {slice, solve, calibrate, compensate} ..."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path


def _floats(s):
    return tuple(float(v) for v in s.replace(";", ",").split(",") if v.strip())


def _curve(s):
    from .deck_gen import parse_plastic_curve
    try:
        return parse_plastic_curve(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _binary_mesh_args(p):
    g = p.add_mutually_exclusive_group()
    g.add_argument("--binary-mesh", dest="binary_mesh", action="store_true", default=True,
                   help="write mesh.fsmesh (FSMESH01) + *MESH BINARY (default)")
    g.add_argument("--ascii-mesh", dest="binary_mesh", action="store_false",
                   help="write the ASCII *NODE / *ELEMENT deck instead (debugging, ccx cross-check)")


def _plastic_args(p):
    p.add_argument("--plastic", action="store_true",
                   help="J2 elastoplastic part (*PLASTIC, the material preset's hardening curve)")
    p.add_argument("--plastic-curve", type=_curve, default=None,
                   help="hardening curve sy:ep,sy:ep,... (MPa, eq. plastic strain), or sy,ep;sy,ep; implies --plastic")


def _voxel(s):
    v = _floats(s)
    return v[0] if len(v) == 1 else v[:2]


def _mesh_args(p):
    p.add_argument("stl", help="closed STL part (binary or ASCII)")
    p.add_argument("--voxel-size", type=_voxel, default=2.0, help="XY voxel size in mm (d or dx,dy)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--layer-thickness", type=float, default=None, help="layer (voxel) thickness in mm")
    g.add_argument("--n-layers", type=int, default=None, help="number of layers over the part height")
    p.add_argument("--no-supports", action="store_true", help="no overhang supports")
    p.add_argument("--overhang-angle", type=float, default=45.0, help="overhang angle from vertical (deg)")
    p.add_argument("--base-layers", type=int, default=2, help="baseplate voxel layers")
    p.add_argument("--base-height", type=float, default=None, help="baseplate thickness (default: layers x dz)")
    p.add_argument("--out-dir", default=None, help="work folder (default: a temp folder)")
    p.add_argument("--steps-per-layer", type=int, choices=(1, 2), default=1,
                   help="deck steps per layer: 1 (birth + strain in one step) or 2 (legacy birth step + strain step)")
    _binary_mesh_args(p)


def _material_args(p):
    p.add_argument("--material", default="Ti6Al4V", help="Ti6Al4V, IN718, SS316L or AlSi10Mg")
    p.add_argument("--strain", type=_floats, default=None,
                   help="inherent strain: eps | exx,eyy,ezz | exx,eyy,ezz,exy,eyz,ezx (default: material preset)")
    p.add_argument("--scan-rotation", type=float, default=0.0, help="scan rotation per layer (deg)")
    p.add_argument("--support-stiffness", type=float, default=0.10, help="support E as a fraction of E")
    p.add_argument("--threads", type=int, default=None,
                   help="solver threads (default: auto, min(8, cpu_count))")
    p.add_argument("--tol", type=float, default=1e-7)
    p.add_argument("--exe", default=None, help="fastsolve executable")
    _plastic_args(p)
    p.add_argument("--small-strain", action="store_true", help="small-strain steps (no NLGEOM)")


def _strain(a):
    return None if a.strain is None else (a.strain[0] if len(a.strain) == 1 else a.strain)


def _out_dir(a, prefix):
    d = Path(a.out_dir) if a.out_dir else Path(tempfile.mkdtemp(prefix=prefix))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _mesh(a):
    from .mesher import voxelize_and_mesh
    from .stl import read_stl
    stl = read_stl(a.stl)
    return stl, voxelize_and_mesh(stl, a.voxel_size, a.layer_thickness, a.n_layers, not a.no_supports,
                                  a.overhang_angle, a.base_layers, a.base_height)


def cmd_slice(a):
    from .deck_gen import generate_am_deck
    stl, mesh = _mesh(a)
    d = _out_dir(a, "am-slice-")
    di = generate_am_deck(mesh, d, "Ti6Al4V", cutoff=True, steps_per_layer=a.steps_per_layer,
                          binary_mesh=a.binary_mesh)
    out = {"stl": str(a.stl), "n_triangles": len(stl.faces), "n_nodes": mesh.n_nodes, "n_elems": mesh.n_elems,
           "n_layers": mesh.n_layers, "spacing": mesh.spacing.tolist(), "z_shift": mesh.z_shift,
           "part_voxels": int(mesh.part_voxel_grid.sum()), "support_voxels": int(mesh.support_voxel_grid.sum()),
           "base_elems": len(mesh.base_eids), "support_elems": mesh.n_support_elems,
           "support_321": [[n, list(d_)] for n, d_ in mesh.support_321], "deck": str(di.deck_path),
           "fseig": str(di.fseig_path), "n_steps": di.n_steps}
    (d / "slice.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


def cmd_solve(a):
    from .deck_gen import generate_am_deck
    from .runner import export_summary_json, export_vtk, run_fastsolve_am
    _, mesh = _mesh(a)
    d = _out_dir(a, "am-solve-")
    di = generate_am_deck(mesh, d, a.material, _strain(a), a.scan_rotation, a.support_stiffness,
                          cutoff=not a.no_cutoff, steps_per_layer=a.steps_per_layer, binary_mesh=a.binary_mesh,
                          nlgeom=not a.small_strain, plastic=a.plastic, plastic_curve=a.plastic_curve)
    res = run_fastsolve_am(mesh, di, exe_path=a.exe, threads=a.threads, tol=a.tol, compute_vm=not a.no_vm,
                           write_steps=a.write_steps)
    js = Path(a.json) if a.json else d / "am_summary.json"
    export_summary_json(res, js, {"stl": str(a.stl), "material": a.material, "plastic": di.plastic,
                                  "plastic_curve": [list(r) for r in di.plastic_curve]})
    if a.vtk:
        export_vtk(mesh, res, a.vtk, step="cutoff" if res.u_cutoff is not None else
                   ("as_built" if res.u_as_built is not None else res.written_steps[-1]))
    mt = dict(res.metrics)
    if res.max_disp_as_built is None:
        mt["max_disp_as_built"] = None   # as-built step not written (e.g. --write-steps last with a cut-off)
    print(json.dumps({"summary": str(js), "vtk": a.vtk, "plastic": di.plastic, **mt}, indent=2))
    return 0


def cmd_calibrate(a):
    from .calibrate import CantileverSpec, calibrate_inherent_strain, load_profile
    mx = load_profile(a.measured_x)
    my = load_profile(a.measured_y) if a.measured_y else None
    spec_kw = {}
    for k in ("length", "width", "beam_height", "teeth_height", "anchor_length", "dx", "dy", "dz"):
        v = getattr(a, k)
        if v is not None:
            spec_kw[k] = v
    r = calibrate_inherent_strain(mx, my, a.mode, a.material, CantileverSpec(orientation="x", **spec_kw),
                                  CantileverSpec(orientation="y", **spec_kw), a.x0, a.out_dir, a.exe, a.threads,
                                  a.tol, method=a.method, binary_mesh=a.binary_mesh, plastic=a.plastic,
                                  plastic_curve=a.plastic_curve)
    out = r.to_dict()
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("mode", "strain_tensor", "params", "rms_error", "max_error", "n_evals",
                                          "success")}, indent=2))
    return 0 if r.success else 1


def cmd_compensate(a):
    from .compensate import compensate_stl
    from .stl import read_stl, write_stl
    stl = read_stl(a.stl)
    d = _out_dir(a, "am-comp-")
    r = compensate_stl(stl, a.material, _strain(a), a.voxel_size, a.layer_thickness, a.n_layers,
                       not a.no_supports, a.overhang_angle, a.support_stiffness, a.scan_rotation, a.base_layers,
                       a.base_height, 1, a.max_iters, a.alpha, a.tol_max_err, d, a.exe, a.threads, a.tol,
                       steps_per_layer=a.steps_per_layer, binary_mesh=a.binary_mesh, plastic=a.plastic,
                       plastic_curve=a.plastic_curve, screen_then_verify=a.screen_then_verify,
                       verify_uncompensated_plastic=a.verify_baseline_plastic, nlgeom=not a.small_strain,
                       write_steps=a.write_steps)
    write_stl(a.out_stl, r.compensated_stl)
    out = r.to_dict()
    out["out_stl"] = str(a.out_stl)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=2))
    v = r.verification
    if v is not None:
        def f(x, fmt):
            return "n/a" if x is None else format(x, fmt)
        tm = v["timing"]
        print(f"screen-then-verify ({v['material']}): elastic screen {v['n_elastic_solves']} solves "
              f"{tm['elastic_screen_s']:.2f} s, plastic verify {v['n_plastic_solves']} solve(s) "
              f"{tm['plastic_verify_s'] + (tm['plastic_baseline_s'] or 0.0):.2f} s, total {tm['total_s']:.2f} s")
        print(f"  max error: elastic {v['elastic_initial_max_error']:.4e} -> {v['elastic_final_max_error']:.4e} mm, "
              f"plastic verified {v['plastic_final_max_error']:.4e} mm"
              f" (uncompensated plastic {f(v['uncompensated_plastic_max_error'], '.4e')} mm), "
              f"reduction {v['plastic_error_reduction_pct']:.2f} %")
        print(f"  peak von Mises as-built: elastic {f(v['elastic_max_vm_as_built'], '.1f')} MPa, plastic "
              f"{f(v['plastic_max_vm_as_built'], '.1f')} MPa; cut-off: elastic {f(v['elastic_max_vm_cutoff'], '.1f')}"
              f" MPa, plastic {f(v['plastic_max_vm_cutoff'], '.1f')} MPa")
    print(json.dumps(out, indent=2))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m fastsolve.am", description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("slice", help="voxelize + mesh an STL and write the build deck")
    _mesh_args(p)
    p.set_defaults(func=cmd_slice)
    p = sp.add_parser("solve", help="simulate the build (and cut-off) of an STL")
    _mesh_args(p)
    _material_args(p)
    p.add_argument("--no-cutoff", action="store_true")
    p.add_argument("--vtk", default=None, help="write a legacy VTK file of the part")
    p.add_argument("--json", default=None, help="summary JSON path")
    p.add_argument("--no-vm", action="store_true", help="skip the von Mises output (no --write-vm)")
    p.add_argument("--write-steps", default=None,
                   help="fastsolve --write-steps: all, last, last2, k, a-b, comma lists (default: last2 with a "
                        "cut-off, else last; 'all' for the whole build history)")
    p.set_defaults(func=cmd_solve)
    p = sp.add_parser("calibrate", help="fit the inherent strain to measured cantilever profiles")
    p.add_argument("--mode", choices=("isotropic", "in_plane_isotropic", "orthotropic"), default="isotropic")
    p.add_argument("--measured-x", required=True, help="x coupon profile: .csv (s, uz) or .json {s, uz}")
    p.add_argument("--measured-y", default=None, help="y coupon profile (orthotropic)")
    p.add_argument("--material", default="Ti6Al4V")
    p.add_argument("--x0", type=_floats, default=None, help="initial parameters")
    p.add_argument("--method", choices=("linear_basis", "least_squares"), default="linear_basis",
                   help="fit: linear sensitivity basis + Broyden polish (default) or scipy least_squares")
    for k in ("length", "width", "beam_height", "teeth_height", "anchor_length", "dx", "dy", "dz"):
        p.add_argument("--" + k.replace("_", "-"), dest=k, type=float, default=None)
    p.add_argument("--threads", type=int, default=None,
                   help="solver threads (default: auto, min(8, cpu_count))")
    p.add_argument("--tol", type=float, default=1e-9)
    p.add_argument("--exe", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--out-json", default=None)
    _binary_mesh_args(p)
    _plastic_args(p)
    p.set_defaults(func=cmd_calibrate)
    p = sp.add_parser("compensate", help="pre-warp an STL against the predicted distortion")
    _mesh_args(p)
    _material_args(p)
    p.add_argument("--out-stl", required=True)
    p.add_argument("--max-iters", type=int, default=3)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--tol-max-err", type=float, default=1e-3)
    p.add_argument("--json", default=None)
    p.add_argument("--screen-then-verify", action="store_true",
                   help="elastic compensation loop, then one elastoplastic verification solve of the result")
    p.add_argument("--verify-baseline-plastic", action="store_true",
                   help="with --screen-then-verify: also solve the uncompensated part plastically (exact baseline)")
    p.add_argument("--write-steps", default=None,
                   help="steps the final solve writes (default last2: as-built + cut-off)")
    p.set_defaults(func=cmd_compensate)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
