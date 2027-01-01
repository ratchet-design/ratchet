"""Displacement transfer from the C3D10 build mesh to STL vertices, and iterative pre-warp compensation."""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .deck_gen import generate_am_deck, get_material, validate_plastic_curve
from .mesher import AMMesh, C3D10_EDGES, grid_of, voxelize_and_mesh
from .runner import default_threads, open_batch, run_fastsolve_am
from .stl import STLMesh

__all__ = ["interpolate_displacement_to_stl", "CompensationResult", "compensate_stl"]


_INTERP_CHUNK = 4096                    # query points per KD-tree fallback block


def _part_tet_cache(mesh: AMMesh):
    """Lookup structures of the PART tets, filled lazily: a voxel -> part-voxel row grid, per-tet x0 and inverse
    corner matrices for the tets touched so far, and the voxel-centre / part-node KD-trees (built on first need).
    Tet data is held per PART tet slot s = 5 * part_voxel + k (element row part_voxel_elems.flat[s]), not per element
    row, so BASE and SUPPORT tets take no cache memory."""
    c = mesh.info.get("_tet_cache")
    if c is not None:
        return c
    ijk = mesh.part_voxel_ijk
    E = 5 * len(ijk)
    g = np.full(mesh.part_voxel_grid.shape, -1, dtype=np.int32)
    g[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = np.arange(len(ijk), dtype=np.int32)
    c = {"grid_vidx": g, "x0": np.empty((E, 3)), "Tinv": np.empty((E, 3, 3)), "have": np.zeros(E, dtype=bool),
         "tree": None, "node_tree": None, "part_nodes": None}
    mesh.info["_tet_cache"] = c
    return c


def _ensure_tinv(c, mesh: AMMesh, slots):
    """Fill x0 and the inverse of T = [x1 - x0, x2 - x0, x3 - x0] (columns) for PART tet slots (analytic adjugate)."""
    slots = np.unique(slots)
    need = slots[~c["have"][slots]]
    if not len(need):
        return
    rows = mesh.part_voxel_elems.reshape(-1)[need]
    X = mesh.nodes[mesh.elements[rows, :4] - 1]                                 # (n, 4, 3)
    a, b, d = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]
    bxd, dxa, axb = np.cross(b, d), np.cross(d, a), np.cross(a, b)
    det = np.einsum("ij,ij->i", a, bxd)[:, None]
    c["Tinv"][need] = np.stack([bxd / det, dxa / det, axb / det], axis=1)      # rows of T^-1
    c["x0"][need] = X[:, 0]
    c["have"][need] = True


def _bary(c, mesh, q, cand):
    """Barycentric coordinates (Q, C, 4) of points q (Q, 3) in candidate PART tet slots cand (Q, C)."""
    _ensure_tinv(c, mesh, cand.ravel())
    rel = q[:, None, :] - c["x0"][cand]
    L234 = np.einsum("qcij,qcj->qci", c["Tinv"][cand], rel)
    return np.concatenate([1.0 - L234.sum(-1, keepdims=True), L234], axis=-1)


def interpolate_displacement_to_stl(mesh: AMMesh, u_nodes: np.ndarray, stl_vertices: np.ndarray,
                                    k_vox: int = 8, return_kind: bool = False):
    """Nodal C3D10 field u_nodes (N, 3) at STL vertices (STL frame).

    Points in or on a PART voxel: quadratic C3D10 shape functions of the containing tet. Points slightly outside:
    linear (P1) extrapolation on the nearest PART tet. Points farther than 1.5 voxel diagonals from every PART voxel
    centre: inverse-distance weighting over the 8 nearest PART nodes.

    Fast path: the voxel holding a point is found directly on the grid and its 5 tets are tried first; only the
    points it does not resolve go through the KD-tree search over the k_vox nearest PART voxels.
    """
    u_nodes = np.asarray(u_nodes, dtype=np.float64)
    q = np.asarray(stl_vertices, dtype=np.float64) + np.array([0.0, 0.0, mesh.z_shift])
    c = _part_tet_cache(mesh)
    nq = len(q)
    eb = np.zeros(nq, dtype=np.int64)
    Lb = np.zeros((nq, 4))
    inside = np.zeros(nq, dtype=bool)
    far = np.zeros(nq, dtype=bool)
    # 1. direct voxel lookup (points within 1e-6 voxel of the grid's outer faces are clamped onto it)
    g = c["grid_vidx"]
    shp = np.array(g.shape)
    f = (q - mesh.origin) / mesh.spacing
    ijk = np.floor(f).astype(np.int64)
    ijk = np.where((ijk < 0) & (f > -1e-6), 0, ijk)
    ijk = np.where((ijk >= shp) & (f < shp + 1e-6), shp - 1, ijk)
    ok = np.all((ijk >= 0) & (ijk < shp), axis=1)
    vidx = np.full(nq, -1, dtype=np.int64)
    vidx[ok] = g[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    fast = np.flatnonzero(vidx >= 0)
    pslot = mesh.part_voxel_elems.reshape(-1)                                   # PART tet slot -> element row
    if len(fast):
        cand = vidx[fast][:, None] * 5 + np.arange(5)                          # (F, 5) PART tet slots
        L = _bary(c, mesh, q[fast], cand)
        minb = L.min(-1)
        best = np.argmax(minb, axis=1)
        r = np.arange(len(fast))
        hit = minb[r, best] >= -1e-9
        sel = fast[hit]
        eb[sel] = pslot[cand[r[hit], best[hit]]]
        Lb[sel] = L[r[hit], best[hit]]
        inside[sel] = True
    # 2. the rest: best tet over the k_vox nearest PART voxels
    rest = np.flatnonzero(~inside)
    if len(rest):
        if c["tree"] is None:
            c["tree"] = cKDTree(mesh.origin + (mesh.part_voxel_ijk + 0.5) * mesh.spacing)
        kv = min(k_vox, len(mesh.part_voxel_ijk))
        dfar = 1.5 * float(np.linalg.norm(mesh.spacing))
        # in chunks: the (R, 5 kv, 3, 3) candidate temporaries take ~3 kB a point at kv = 8
        for i0 in range(0, len(rest), _INTERP_CHUNK):
            rs = rest[i0:i0 + _INTERP_CHUNK]
            dist, vi = c["tree"].query(q[rs], k=kv)
            if kv == 1:
                dist, vi = dist[:, None], vi[:, None]
            cand = (vi[:, :, None] * 5 + np.arange(5)).reshape(len(rs), -1)    # (R, 5 kv) PART tet slots
            L = _bary(c, mesh, q[rs], cand)
            minb = L.min(-1)
            best = np.argmax(minb, axis=1)
            r = np.arange(len(rs))
            eb[rs] = pslot[cand[r, best]]
            Lb[rs] = L[r, best]
            inside[rs] = minb[r, best] >= -1e-9
            far[rs] = dist[:, 0] > dfar
    conn = mesh.elements[eb] - 1                                                # (Q, 10)
    out = np.empty((nq, 3))
    # quadratic C3D10
    if inside.any():
        Li = np.clip(Lb[inside], 0.0, None)
        Li /= Li.sum(1, keepdims=True)
        N = np.empty((len(Li), 10))
        N[:, :4] = Li * (2.0 * Li - 1.0)
        for m, (a, b) in enumerate(C3D10_EDGES):
            N[:, 4 + m] = 4.0 * Li[:, a] * Li[:, b]
        out[inside] = np.einsum("qn,qnk->qk", N, u_nodes[conn[inside]])
    # linear extrapolation on the corners of the nearest tet
    ext = ~inside
    if ext.any():
        out[ext] = np.einsum("qn,qnk->qk", Lb[ext], u_nodes[conn[ext, :4]])
    # far points: IDW over the nearest PART nodes
    if far.any():
        if c["node_tree"] is None:
            c["part_nodes"] = np.nonzero(mesh.part_node_mask)[0]
            c["node_tree"] = cKDTree(mesh.nodes[c["part_nodes"]])
        kn = min(8, len(c["part_nodes"]))
        dn, ni = c["node_tree"].query(q[far], k=kn)
        if kn == 1:
            dn, ni = dn[:, None], ni[:, None]
        w = 1.0 / np.maximum(dn, 1e-12) ** 2
        w /= w.sum(1, keepdims=True)
        out[far] = np.einsum("qk,qkc->qc", w, u_nodes[c["part_nodes"][ni]])
    if return_kind:
        kind = np.where(far, 2, np.where(inside, 0, 1))
        return out, kind
    return out


@dataclass
class CompensationResult:
    compensated_stl: STLMesh
    history: list
    initial_max_error: float
    final_max_error: float
    initial_rms_error: float
    final_rms_error: float
    error_reduction_pct: float
    final_predicted_stl: STLMesh
    initial_predicted_stl: STLMesh = None
    best_iteration: int = 0
    work_dir: Path = None
    verification: dict = None                # screen_then_verify: elastic screen vs plastic verification numbers
    plastic_predicted_stl: STLMesh = None    # screen_then_verify: plastic prediction of the compensated STL

    def to_dict(self):
        d = {"history": self.history, "initial_max_error": self.initial_max_error,
             "final_max_error": self.final_max_error, "initial_rms_error": self.initial_rms_error,
             "final_rms_error": self.final_rms_error, "error_reduction_pct": self.error_reduction_pct,
             "best_iteration": self.best_iteration}
        if self.verification is not None:
            d["verification"] = self.verification
        return d


def _ratio(a, b):
    return None if a is None or b is None or b == 0 else float(a) / float(b)


def _pct(final, initial):
    return 100.0 * (1.0 - final / initial) if initial and initial > 0 else 0.0


def compensate_stl(target_stl: STLMesh, material="Ti6Al4V", inherent_strain=None, voxel_size=2.0,
                   layer_thickness=None, n_layers=None, enable_supports=True, overhang_angle_deg=45.0,
                   support_stiffness_fraction=0.10, scan_rotation_deg=0.0,
                   n_base_layers=2, base_height=None, base_margin=1, max_iters=3, alpha=1.0, tol_max_err=1e-3,
                   work_dir=None, exe_path=None, threads=None, tol=1e-7, verbose=False,
                   steps_per_layer=1, binary_mesh=True, plastic=False, plastic_curve=None, plastic_supports=False,
                   screen_then_verify=False, verify_uncompensated_plastic=False, nlgeom=True, write_steps=None) -> CompensationResult:
    """Pre-warp target_stl so the part after the build and cut-off matches it.

    Fixed point: X_0 = target; for k = 0..max_iters solve the build of X_k, predict X_k + u_k, err = pred - target;
    stop at k = max_iters or max |err| <= tol_max_err, else X_{k+1} = X_k - alpha err. k = 0 is the uncompensated
    baseline and the last k is the verification solve of the final pre-warped STL. The warped
    geometry is voxelized on the target's voxel grid (stable voxel layout between iterations). threads=None uses
    default_threads(). Intermediate solves write only the cut-off step and no stresses (write_steps="last",
    compute_vm=False); the k = max_iters solve writes write_steps (default "last2": as-built + cut-off) with
    von Mises.

    Material model:

    * elastic (default): every solve is linear elastic (nlgeom as given).
    * plastic=True (or a plastic_curve), screen_then_verify=False: every iteration is elastoplastic (J2 *PLASTIC
      on the part, plastic_curve or the material preset's; plastic_supports also on the supports).
    * screen_then_verify=True: the fixed-point loop runs elastic (fast screening), then ONE elastoplastic solve of
      the compensated STL on the same voxel grid gives the yield-capped residual stress and the plastic spring-back
      distortion. verify_uncompensated_plastic adds one plastic solve of the uncompensated target for the exact
      plastic baseline error. The top-level final_* / error_reduction_pct / final_predicted_stl are then the
      plastic verification's (initial_* the plastic baseline's when it ran, else the elastic baseline's); the
      elastic loop stays in history, and verification holds both sides, their ratios and the timings.
    """
    t_all = time.perf_counter()
    mat = get_material(material)
    use_plastic = bool(plastic) or plastic_curve is not None
    curve = None
    if use_plastic or screen_then_verify:
        src = mat.plastic_curve if plastic_curve is None else plastic_curve
        if src is None or len(src) == 0:
            raise ValueError(f"plastic solve: material {mat.name!r} has no plastic_curve; pass plastic_curve")
        curve = validate_plastic_curve(src)
    loop_plastic = use_plastic and not screen_then_verify
    final_ws = write_steps or "last2"
    threads = default_threads() if threads is None else int(threads)
    wd = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="am-comp-"))
    XT = target_stl.vertices.copy()
    grid = None
    # every solve of this call runs in one fastsolve --batch process (no process start per solve)
    batch = open_batch(exe_path)

    def solve(X, tag, pl, ws, cvm, k=None):
        nonlocal grid
        mesh = voxelize_and_mesh(target_stl.with_vertices(X), voxel_size, layer_thickness, n_layers,
                                 enable_supports, overhang_angle_deg, n_base_layers, base_height, base_margin,
                                 grid=grid)
        if grid is None:
            grid = grid_of(mesh)
        di = generate_am_deck(mesh, wd / tag, mat, inherent_strain, scan_rotation_deg,
                              support_stiffness_fraction, cutoff=True, steps_per_layer=steps_per_layer,
                              nlgeom=nlgeom, binary_mesh=binary_mesh, plastic=pl,
                              plastic_curve=curve if pl else None, plastic_supports=bool(pl and plastic_supports))
        res = run_fastsolve_am(mesh, di, exe_path=exe_path, threads=threads, tol=tol, compute_vm=cvm,
                               write_steps=ws, batch=batch)
        if res.u_cutoff is None:
            raise ValueError(f"write_steps={ws!r} did not write cut-off step {di.cutoff_step}")
        u = interpolate_displacement_to_stl(mesh, res.u_cutoff, X)
        Xp = X + u
        err = Xp - XT
        en = np.linalg.norm(err, axis=1)
        mt = res.metrics
        rec = {"iter": k, "max_err": float(en.max()), "rms_err": float(np.sqrt(np.mean(en ** 2))),
               "max_disp_cutoff": mt["max_disp_cutoff"], "max_vm_cutoff": mt.get("max_vm_cutoff"),
               "max_disp_as_built": mt.get("max_disp_as_built"), "max_vm_as_built": mt.get("max_vm_as_built"),
               "max_prewarp": float(np.linalg.norm(X - XT, axis=1).max()), "n_elems": mesh.n_elems,
               "runtime_s": res.runtime_s, "plastic": bool(pl)}
        if verbose:
            print(f"  compensate {tag}{' (plastic)' if pl else ''}: max err {rec['max_err']:.4e} "
                  f"rms {rec['rms_err']:.4e} (pre-warp {rec['max_prewarp']:.3e}, {res.runtime_s:.2f} s)")
        return rec, Xp, err

    X = XT.copy()
    hist, best, pred0 = [], None, None
    for k in range(max_iters + 1):
        last = k == max_iters
        rec, Xp, err = solve(X, f"iter{k}", loop_plastic, final_ws if last else "last", last, k)
        hist.append(rec)
        if k == 0:
            pred0 = Xp.copy()
        if best is None or rec["max_err"] < best[0]["max_err"]:
            best = (rec, X.copy(), Xp.copy())
        if last or rec["max_err"] <= tol_max_err:
            break
        X = X - alpha * err
    rec_b, Xb, Xpb = best
    i0 = hist[0]
    faces = target_stl.faces
    nm = target_stl.name
    out = dict(
        compensated_stl=STLMesh(Xb, faces, None, nm + "_compensated"), history=hist,
        initial_max_error=i0["max_err"], final_max_error=rec_b["max_err"], initial_rms_error=i0["rms_err"],
        final_rms_error=rec_b["rms_err"], error_reduction_pct=_pct(rec_b["max_err"], i0["max_err"]),
        final_predicted_stl=STLMesh(Xpb, faces, None, nm + "_predicted"),
        initial_predicted_stl=STLMesh(pred0, faces, None, nm + "_predicted0"),
        best_iteration=int(rec_b["iter"]), work_dir=wd)
    if not screen_then_verify:
        if batch is not None:
            batch.close()
        return CompensationResult(**out)

    # elastic screen done: make sure the compensated geometry has elastic stresses for the comparison
    n_el = len(hist)
    ev = rec_b
    if ev.get("max_vm_cutoff") is None:
        ev, _, _ = solve(Xb, "elastic_vm", False, "last2", True)
        n_el += 1
    t_el = time.perf_counter() - t_all
    t0 = time.perf_counter()
    pv, Xpp, _ = solve(Xb, "plastic_verify", True, final_ws, True)
    t_pv = time.perf_counter() - t0
    pb, t_pb, Xp0p = None, None, None
    if verify_uncompensated_plastic:
        t0 = time.perf_counter()
        pb, Xp0p, _ = solve(XT.copy(), "plastic_baseline", True, "last", False)
        t_pb = time.perf_counter() - t0
    red_el0 = _pct(pv["max_err"], i0["max_err"])
    red = _pct(pv["max_err"], pb["max_err"]) if pb else red_el0
    ver = {
        "mode": "screen_then_verify", "material": mat.name, "plastic_curve": [list(r) for r in curve],
        "elastic_initial_max_error": i0["max_err"], "elastic_initial_rms_error": i0["rms_err"],
        "elastic_final_max_error": rec_b["max_err"], "elastic_final_rms_error": rec_b["rms_err"],
        "elastic_error_reduction_pct": _pct(rec_b["max_err"], i0["max_err"]),
        "elastic_max_vm_as_built": ev.get("max_vm_as_built"), "elastic_max_vm_cutoff": ev.get("max_vm_cutoff"),
        "elastic_max_disp_as_built": ev.get("max_disp_as_built"),
        "elastic_max_disp_cutoff": ev.get("max_disp_cutoff"),
        "plastic_final_max_error": pv["max_err"], "plastic_final_rms_error": pv["rms_err"],
        "plastic_max_vm_as_built": pv.get("max_vm_as_built"), "plastic_max_vm_cutoff": pv.get("max_vm_cutoff"),
        "plastic_max_disp_as_built": pv.get("max_disp_as_built"),
        "plastic_max_disp_cutoff": pv.get("max_disp_cutoff"),
        "vm_as_built_ratio_plastic_to_elastic": _ratio(pv.get("max_vm_as_built"), ev.get("max_vm_as_built")),
        "vm_cutoff_ratio_plastic_to_elastic": _ratio(pv.get("max_vm_cutoff"), ev.get("max_vm_cutoff")),
        "uncompensated_plastic_max_error": pb["max_err"] if pb else None,
        "uncompensated_plastic_rms_error": pb["rms_err"] if pb else None,
        "plastic_error_reduction_vs_elastic_initial_pct": red_el0,
        "plastic_error_reduction_pct": red,
        "n_elastic_solves": n_el, "n_plastic_solves": 1 + (1 if pb else 0),
        "timing": {"elastic_screen_s": t_el, "plastic_verify_s": t_pv, "plastic_baseline_s": t_pb,
                   "total_s": time.perf_counter() - t_all},
    }
    pstl = STLMesh(Xpp, faces, None, nm + "_predicted_plastic")
    out.update(final_max_error=pv["max_err"], final_rms_error=pv["rms_err"], error_reduction_pct=red,
               final_predicted_stl=pstl, verification=ver, plastic_predicted_stl=pstl)
    if pb:
        out.update(initial_max_error=pb["max_err"], initial_rms_error=pb["rms_err"],
                   initial_predicted_stl=STLMesh(Xp0p, faces, None, nm + "_predicted0_plastic"))
    if batch is not None:
        batch.close()
    return CompensationResult(**out)
