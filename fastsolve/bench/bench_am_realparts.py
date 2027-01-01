"""Real-part end-to-end metal AM distortion benchmark for fastsolve.am (Wave 3B).

Three closed parametric metal-AM parts (pure numpy, conformal cell-boundary extraction so every STL is closed,
2-manifold, consistently outward-wound, free of T-junctions and degenerate triangles):

* bracket  - aerospace bracket: bolt flange, vertical web, two 45 deg wedge gusset ribs, 46 mm cantilever shelf
* housing  - ribbed cylindrical housing: thin wall, base ring, 6 axial ribs, stepped top overhang flange
* manifold - cooling manifold: block with an internal U-shaped passage (genus 1) and an exterior overhang flange

Pipeline per part: STL -> manifold check -> voxel C3D10 build mesh (FSMESH01 + FSEIG001 deck, 1 step per layer,
67 deg scan rotation) -> fastsolve.exe (--write-steps last2) -> displacement transfer -> pre-warp compensation
fixed point -> binary STL write / read-back -> independent fresh-grid round-trip solve of the compensated STL.

Heavy solves (n_dof > 100k, or the medium / large tiers) take the shared workspace build lock (a directory made
atomically with os.mkdir). Peak memory is tracked with the standard library only (ctypes on Windows, resource on
POSIX) and the solver's own peak_rss_mb from summary.json.

Usage:
    python fastsolve/bench/bench_am_realparts.py --tier ci
    python fastsolve/bench/bench_am_realparts.py --tier medium --parts bracket housing --json out.json
    python fastsolve/bench/bench_am_realparts.py --tier large --mesh-only
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import fastsolve.am as am  # noqa: E402
from fastsolve.am.mcp_tools import _jsonable  # noqa: E402
from fastsolve.am.mesher import GROUP_PART  # noqa: E402
from fastsolve.am.stl import STLMesh, _breaks, face_normals  # noqa: E402
from build_lock import DEFAULT_LOCK_PATH, BuildLock  # noqa: E402,F401

MAX_RSS_GB = 15.2            # this PC's physical RAM: hard ceiling
DEFAULT_MAX_RSS_GB = 14.0    # abort guard
LOCK_DOF_THRESHOLD = 100_000


# --- 1. manifold and post-compensation checks ------------------------------------------------------------------------

def _areas(vertices, faces):
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


def check_stl_manifold(stl: STLMesh) -> dict:
    """Closedness, edge-manifoldness, winding consistency, orientation (positive volume) and degeneracy of stl."""
    f = np.asarray(stl.faces, dtype=np.int64)
    v = np.asarray(stl.vertices, dtype=np.float64)
    out = {"n_verts": int(len(v)), "n_tris": int(len(f))}
    if len(f) == 0:
        out.update(watertight=False, n_boundary_edges=0, n_nonmanifold_edges=0, consistent_winding=False,
                   signed_volume=0.0, min_area=0.0, n_degenerate=0, is_valid=False)
        return out
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    und = np.sort(e, axis=1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    d_unique, dcnt = np.unique(e, axis=0, return_counts=True)
    # every directed half-edge once, and its reverse once
    once = bool(np.all(dcnt == 1))
    if once:
        key = d_unique[:, 0] * (len(v) + 1) + d_unique[:, 1]
        rkey = d_unique[:, 1] * (len(v) + 1) + d_unique[:, 0]
        has_rev = bool(np.isin(rkey, key).all())
    else:
        has_rev = False
    t = v[f]
    vol = float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)
    a = _areas(v, f)
    out.update(
        watertight=bool(am.is_watertight(stl)), n_boundary_edges=int(np.sum(cnt != 2)),
        n_nonmanifold_edges=int(np.sum(cnt > 2)), consistent_winding=bool(once and has_rev), signed_volume=vol,
        min_area=float(a.min()), n_degenerate=int(np.sum(a <= 1e-12)))
    out["is_valid"] = bool(out["watertight"] and out["n_boundary_edges"] == 0 and out["n_nonmanifold_edges"] == 0
                           and out["consistent_winding"] and vol > 0 and out["n_degenerate"] == 0)
    return out


def check_post_compensation_stl(target_stl: STLMesh, comp_stl: STLMesh, max_vol_delta_pct: float = 15.0) -> dict:
    """Sanity of a pre-warped STL against its target: still a valid closed manifold, same topology, no inverted
    (normal dot <= 0.5) or collapsed (area ratio <= 0.1) triangles, volume change within +-max_vol_delta_pct."""
    m = check_stl_manifold(comp_stl)
    same_shape = comp_stl.faces.shape == target_stl.faces.shape
    same_conn = bool(same_shape and np.array_equal(comp_stl.faces, target_stl.faces))
    out = {"manifold": m, "same_topology": same_conn, "n_verts_match": len(comp_stl.vertices) ==
           len(target_stl.vertices)}
    if same_conn:
        n0 = face_normals(target_stl.vertices, target_stl.faces)
        n1 = face_normals(comp_stl.vertices, comp_stl.faces)
        dots = np.einsum("ij,ij->i", n0, n1)
        a0 = _areas(target_stl.vertices, target_stl.faces)
        a1 = _areas(comp_stl.vertices, comp_stl.faces)
        ratio = a1 / np.maximum(a0, 1e-300)
        disp = np.linalg.norm(comp_stl.vertices - target_stl.vertices, axis=1)
        out.update(min_normal_dot=float(dots.min()), n_flipped=int(np.sum(dots <= 0.0)),
                   min_area_ratio=float(ratio.min()), max_area_ratio=float(ratio.max()),
                   max_vertex_shift=float(disp.max()), rms_vertex_shift=float(np.sqrt(np.mean(disp ** 2))))
    else:
        out.update(min_normal_dot=float("nan"), n_flipped=-1, min_area_ratio=float("nan"),
                   max_area_ratio=float("nan"), max_vertex_shift=float("nan"), rms_vertex_shift=float("nan"))
    v0 = target_stl.volume()
    v1 = comp_stl.volume()
    out.update(volume_target=float(v0), volume_comp=float(v1),
               vol_delta_pct=float(100.0 * (v1 - v0) / v0) if v0 > 0 else float("nan"))
    out["ok"] = bool(m["is_valid"] and same_conn and out["min_normal_dot"] > 0.5 and out["min_area_ratio"] > 0.1
                     and v1 > 0 and abs(out["vol_delta_pct"]) <= max_vol_delta_pct)
    return out


# --- 2. conformal cell-boundary extraction ---------------------------------------------------------------------------

def _boundary_from_cells(points, cells, name):
    """Closed surface of a union of convex polyhedral cells sharing vertex ids.

    cells: iterable of (centre (3,), faces), each face a tuple of vertex ids in cyclic order. A face that two cells
    share (same vertex set) is interior and cancels; the rest is the boundary, each face wound outward from its own
    cell (normal away from the cell centre) and fan-triangulated. Conformal cells (faces match exactly) give a
    closed 2-manifold without T-junctions.
    """
    pts = np.asarray(points, dtype=np.float64)
    seen = {}
    for c, faces in cells:
        for fc in faces:
            key = tuple(sorted(fc))
            if key in seen:
                if seen[key] is None:
                    raise ValueError(f"face {key} shared by more than two cells")
                seen[key] = None
            else:
                seen[key] = (fc, c)
    tris = []
    for item in seen.values():
        if item is None:
            continue
        fc, c = item
        p = pts[list(fc)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(n, p.mean(0) - c) < 0:
            fc = fc[::-1]
        for i in range(1, len(fc) - 1):
            tris.append((fc[0], fc[i], fc[i + 1]))
    tri = np.asarray(tris, dtype=np.int64)
    used, inv = np.unique(tri.ravel(), return_inverse=True)
    return STLMesh(pts[used], inv.reshape(-1, 3), None, name)


# hex corners as (di, dj, dk) and its 6 faces in cyclic order
_HEX = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
_HEX_FACES = [(0, 3, 7, 4), (1, 2, 6, 5), (0, 1, 5, 4), (3, 2, 6, 7), (0, 1, 2, 3), (4, 5, 6, 7)]
# xz-wedge: the half of a cell below the descending xz-diagonal (x0, z1) - (x1, z0), extruded along y.
# corners A = (x0, z0), B = (x1, z0), C = (x0, z1) at y0 (suffix 0) and y1 (suffix 1), as hex corner indices
_A0, _B0, _C0 = 0, 1, 4
_A1, _B1, _C1 = 3, 2, 7
_WEDGE_FACES = [(_A0, _B0, _B1, _A1),   # bottom z = z0
                (_A0, _C0, _C1, _A1),   # x = x0
                (_B0, _C0, _C1, _B1),   # sloped diagonal face
                (_A0, _B0, _C0),        # y = y0
                (_A1, _B1, _C1)]        # y = y1

EMPTY, FULL, WEDGE_XZ = 0, 1, 2


def _cartesian_surface(xs, ys, zs, kind, name):
    """Boundary of the cells of the rectilinear grid xs x ys x zs marked FULL (hexahedron) or WEDGE_XZ."""
    xs, ys, zs = (np.asarray(a, dtype=np.float64) for a in (xs, ys, zs))
    gy, gz = len(ys), len(zs)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    def vid(i, j, k):
        return (i * gy + j) * gz + k

    cells = []
    for i, j, k in zip(*np.nonzero(kind)):
        corner = [vid(i + a, j + b, k + c) for a, b, c in _HEX]
        tmpl = _HEX_FACES if kind[i, j, k] == FULL else _WEDGE_FACES
        used = sorted({n for fc in tmpl for n in fc})
        centre = pts[[corner[n] for n in used]].mean(0)
        cells.append((centre, [tuple(corner[n] for n in fc) for fc in tmpl]))
    return _boundary_from_cells(pts, cells, name)


def _cylindrical_surface(rs, n_theta, zs, inside, name):
    """Boundary of the (r, theta, z) cells marked in inside (nr, n_theta, nz) on radial stations rs, n_theta equal
    angular cells (periodic) and axial stations zs. Cells are straight-sided hexahedra (chord faces)."""
    rs, zs = np.asarray(rs, dtype=np.float64), np.asarray(zs, dtype=np.float64)
    nt = int(n_theta)
    gz = len(zs)
    th = 2.0 * np.pi * np.arange(nt) / nt
    R, T, Z = np.meshgrid(rs, th, zs, indexing="ij")
    pts = np.stack([(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel(), Z.ravel()], axis=1)

    def vid(i, t, k):
        return (i * nt + (t % nt)) * gz + k

    cells = []
    for i, t, k in zip(*np.nonzero(inside)):
        corner = [vid(i + a, t + b, k + c) for a, b, c in _HEX]
        cells.append((pts[corner].mean(0), [tuple(corner[n] for n in fc) for fc in _HEX_FACES]))
    return _boundary_from_cells(pts, cells, name)


def _in_box(p, box, margin=0.0):
    x0, x1, y0, y1, z0, z1 = box
    m = margin
    return ((p[..., 0] > x0 + m) & (p[..., 0] < x1 - m) & (p[..., 1] > y0 + m) & (p[..., 1] < y1 - m)
            & (p[..., 2] > z0 + m) & (p[..., 2] < z1 - m))


# --- 2a. aerospace bracket -------------------------------------------------------------------------------------------

BRACKET_GEOMETRY = {
    "flange": (0.0, 48.0, 0.0, 36.0, 0.0, 6.0),
    "web": (0.0, 10.0, 0.0, 36.0, 6.0, 34.0),
    "shelf": (0.0, 56.0, 0.0, 36.0, 34.0, 40.0),
    "gusset_y": ((0.0, 5.0), (31.0, 36.0)),
    "gusset_line": ((10.0, 30.0), (34.0, 6.0)),   # (x, z) top -> toe; slope 45 deg
    "overhang_x": (10.0, 56.0),                    # shelf underside z = 34 past the web
}


@functools.lru_cache(maxsize=None)
def _bracket_cached():
    g = BRACKET_GEOMETRY
    (gx0, gz1), (gx1, gz0) = g["gusset_line"]
    # gusset diagonal x + z = 40 passes through the corners of the 4 mm stations x 10..34, z 6..30
    xs = _breaks([0.0, 10.0, 34.0, 48.0, 56.0], [2, 6, 2, 2])
    ys = _breaks([0.0, 5.0, 31.0, 36.0], [2, 5, 2])
    zs = _breaks([0.0, 6.0, 30.0, 34.0, 40.0], [2, 6, 1, 2])
    c = gx0 + gz1
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    kind = np.zeros((nx, ny, nz), dtype=np.int8)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                p = np.array([0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1]), 0.5 * (zs[k] + zs[k + 1])])
                if any(_in_box(p, g[b]) for b in ("flange", "web", "shelf")):
                    kind[i, j, k] = FULL
                    continue
                in_rib = any(a < p[1] < b for a, b in g["gusset_y"])
                if in_rib and gx0 < p[0] < gx1 and gz0 < p[2] < gz1:
                    x0, x1, z0, z1 = xs[i], xs[i + 1], zs[k], zs[k + 1]
                    if x1 + z1 <= c + 1e-9:
                        kind[i, j, k] = FULL
                    elif x0 + z0 >= c - 1e-9:
                        pass
                    else:
                        assert abs(x0 + z1 - c) < 1e-9 and abs(x1 + z0 - c) < 1e-9, "gusset diagonal off-grid"
                        kind[i, j, k] = WEDGE_XZ
    return _cartesian_surface(xs, ys, zs, kind, "aerospace_bracket")


def make_aerospace_bracket_stl() -> STLMesh:
    """Aerospace bracket, 56 x 36 x 40 mm on z = 0 (see BRACKET_GEOMETRY)."""
    return _bracket_cached().copy()


# --- 2b. ribbed cylindrical housing ----------------------------------------------------------------------------------

HOUSING_GEOMETRY = {
    "H": 44.0, "R_in": 16.0, "R_out": 21.0, "R_base": 24.5, "R_rib": 26.5, "R_flange": 28.5,
    "base_z": (0.0, 4.0), "rib_z": (4.0, 38.0), "flange_z": (38.0, 44.0),
    "n_ribs": 6, "rib_width_deg": 15.0, "n_theta": 72, "radial_stations": (16.0, 21.0, 24.5, 26.5, 28.5),
}


@functools.lru_cache(maxsize=None)
def _housing_cached():
    g = HOUSING_GEOMETRY
    rs = np.array(g["radial_stations"])
    nt = int(g["n_theta"])
    zs = _breaks([0.0, 4.0, 38.0, 44.0], [1, 10, 2])
    zc = 0.5 * (zs[1:] + zs[:-1])
    per = nt // g["n_ribs"]                                   # 12 angular cells per sector
    w = int(round(g["rib_width_deg"] / (360.0 / nt)))          # 3 cells = 15 deg
    rib = (np.arange(nt) % per) < w
    base = zc < g["base_z"][1]
    fl = zc > g["flange_z"][0]
    mid = ~base & ~fl
    inside = np.zeros((len(rs) - 1, nt, len(zc)), dtype=bool)
    inside[0] = True                                            # wall R_in..R_out, full height
    inside[1] = base[None, :] | fl[None, :] | (rib[:, None] & mid[None, :])   # R_out..R_base
    inside[2] = fl[None, :] | (rib[:, None] & mid[None, :])                    # R_base..R_rib
    inside[3] = fl[None, :]                                                     # R_rib..R_flange
    return _cylindrical_surface(rs, nt, zs, inside, "ribbed_housing")


def make_ribbed_housing_stl() -> STLMesh:
    """Ribbed cylindrical housing, H 44 mm, bore R 16 (see HOUSING_GEOMETRY)."""
    return _housing_cached().copy()


def housing_radial_ovality_metrics(target_stl: STLMesh, pred_stl: STLMesh) -> dict:
    """Radial / roundness preservation of the housing: bore and flange-rim radius deviation (pred - target) and the
    bore ovality (max - min radius on each z ring of bore vertices, worst ring) about the target axis x = y = 0."""
    g = HOUSING_GEOMETRY
    T = np.asarray(target_stl.vertices)
    P = np.asarray(pred_stl.vertices)
    rt = np.hypot(T[:, 0], T[:, 1])
    rp = np.hypot(P[:, 0], P[:, 1])
    out = {}
    for key, R in (("bore", g["R_in"]), ("flange_rim", g["R_flange"])):
        sel = np.abs(rt - R) < 1e-6
        dr = rp[sel] - rt[sel]
        out[f"{key}_n"] = int(sel.sum())
        out[f"{key}_dr_mean"] = float(dr.mean()) if sel.any() else float("nan")
        out[f"{key}_dr_max_abs"] = float(np.abs(dr).max()) if sel.any() else float("nan")
    bore = np.abs(rt - g["R_in"]) < 1e-6
    zk = np.round(T[bore, 2], 6)
    ov_t, ov_p = 0.0, 0.0
    for z in np.unique(zk):
        s = zk == z
        ov_t = max(ov_t, float(np.ptp(rt[bore][s])))
        ov_p = max(ov_p, float(np.ptp(rp[bore][s])))
    out.update(bore_ovality_target=ov_t, bore_ovality_pred=ov_p)
    return out


# --- 2c. cooling manifold --------------------------------------------------------------------------------------------

MANIFOLD_GEOMETRY = {
    "block": (0.0, 56.0, 0.0, 44.0, 0.0, 32.0),
    "flange": (56.0, 68.0, 10.0, 34.0, 20.0, 32.0),     # exterior overhang on +x, underside z = 20
    "cavity": {
        "inlet": (0.0, 46.0, 8.0, 16.0, 11.0, 21.0),
        "outlet": (0.0, 46.0, 28.0, 36.0, 11.0, 21.0),
        "uturn": (38.0, 46.0, 8.0, 36.0, 11.0, 21.0),
    },
}


@functools.lru_cache(maxsize=None)
def _manifold_cached():
    g = MANIFOLD_GEOMETRY
    xs = _breaks([0.0, 38.0, 46.0, 56.0, 68.0], [6, 2, 2, 3])
    ys = _breaks([0.0, 8.0, 10.0, 16.0, 28.0, 34.0, 36.0, 44.0], [2, 1, 2, 3, 2, 1, 2])
    zs = _breaks([0.0, 11.0, 20.0, 21.0, 32.0], [2, 2, 1, 2])
    P = np.stack(np.meshgrid(0.5 * (xs[1:] + xs[:-1]), 0.5 * (ys[1:] + ys[:-1]), 0.5 * (zs[1:] + zs[:-1]),
                             indexing="ij"), axis=-1)
    solid = (_in_box(P, g["block"]) | _in_box(P, g["flange"])) & ~manifold_cavity_mask(P)
    return _cartesian_surface(xs, ys, zs, solid.astype(np.int8), "cooling_manifold")


def make_cooling_manifold_stl() -> STLMesh:
    """Cooling manifold block 56 x 44 x 32 mm with a U passage open on x = 0 and a +x overhang flange."""
    return _manifold_cached().copy()


def manifold_cavity_mask(points, margin=0.0) -> np.ndarray:
    """True where points (..., 3), STL frame, lie strictly inside the U passage shrunk by margin on every side."""
    p = np.asarray(points, dtype=np.float64)
    out = np.zeros(p.shape[:-1], dtype=bool)
    for box in MANIFOLD_GEOMETRY["cavity"].values():
        out |= _in_box(p, box, margin)
    return out


def manifold_exterior_overhang_mask(points) -> np.ndarray:
    """True where points (..., 3), STL frame, lie under the exterior +x flange (its footprint, below z = 20)."""
    x0, x1, y0, y1, z0, _ = MANIFOLD_GEOMETRY["flange"]
    p = np.asarray(points, dtype=np.float64)
    return (p[..., 0] > x0) & (p[..., 0] < x1) & (p[..., 1] > y0) & (p[..., 1] < y1) & (p[..., 2] < z0)


PARTS = {
    "bracket": make_aerospace_bracket_stl,
    "housing": make_ribbed_housing_stl,
    "manifold": make_cooling_manifold_stl,
}

# per part: voxel_size (mm), n_layers, max_iters (compensation solves after the baseline)
TIERS = {
    "ci": {
        "bracket": {"voxel_size": 4.5, "n_layers": 9, "max_iters": 3},
        "housing": {"voxel_size": 4.2, "n_layers": 9, "max_iters": 3},
        "manifold": {"voxel_size": 4.6, "n_layers": 8, "max_iters": 3},
    },
    "medium": {
        "bracket": {"voxel_size": 2.7, "n_layers": 26, "max_iters": 2},
        "housing": {"voxel_size": 2.85, "n_layers": 28, "max_iters": 2},
        "manifold": {"voxel_size": 3.1, "n_layers": 25, "max_iters": 2},
    },
    "large": {
        "bracket": {"voxel_size": 1.75, "n_layers": 52, "max_iters": 1},
        "housing": {"voxel_size": 1.9, "n_layers": 54, "max_iters": 1},
        "manifold": {"voxel_size": 2.0, "n_layers": 50, "max_iters": 1},
    },
}
DEFAULT_TIER_PARTS = {"ci": ("bracket", "housing", "manifold"), "medium": ("bracket", "housing", "manifold"),
                      "large": ("bracket",)}


def part_params(part, tier="ci", voxel_size=None, n_layers=None, max_iters=None) -> dict:
    """Tier preset of part (bracket parameters for an unknown / user STL part) with the given overrides."""
    p = dict(TIERS[tier].get(part, TIERS[tier]["bracket"]))
    for k, v in (("voxel_size", voxel_size), ("n_layers", n_layers), ("max_iters", max_iters)):
        if v is not None:
            p[k] = v
    return p


# --- 3. memory tracking --------------- -------------------------------------------------------------------------------

class RSSCapExceeded(RuntimeError):
    pass


if os.name == "nt":
    class _PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def _process_memory_mb():
    """(current RSS MB, peak RSS MB) of this Python process, standard library only; (nan, nan) if unavailable."""
    mb = 1024.0 * 1024.0
    if os.name == "nt":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        h = k32.GetCurrentProcess()
        fns = []
        if hasattr(k32, "K32GetProcessMemoryInfo"):
            fns.append(k32.K32GetProcessMemoryInfo)
        try:
            fns.append(ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo)
        except OSError:
            pass
        for fn in fns:
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
            fn.restype = ctypes.c_int
            if fn(h, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / mb, pmc.PeakWorkingSetSize / mb
        return float("nan"), float("nan")
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = peak / mb if sys.platform == "darwin" else peak / 1024.0
    except (ImportError, OSError):
        peak = float("nan")
    try:
        with open("/proc/self/statm") as f:
            cur = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / mb
    except (OSError, ValueError, IndexError):
        cur = peak
    return cur, peak


class PeakRSSTracker:
    """Peak memory of this process and of the fastsolve.exe solves (summary.json peak_rss_mb).

    combined_peak_rss_mb = max(python peak, max over solves of python RSS before the solve + solver peak), a
    conservative estimate of the simultaneous footprint. check() raises RSSCapExceeded above max_rss_gb.
    phase(name) records the Python process peak RSS at the end of each pipeline phase (mesh, deck, solve,
    compensate): report()["phase_py_peak_rss_mb"]. The peak only grows, so the first phase whose value jumps is the
    one that set it.
    """

    def __init__(self, max_rss_gb=DEFAULT_MAX_RSS_GB):
        self.max_rss_gb = min(float(max_rss_gb), MAX_RSS_GB)
        self.samples = []
        self.solver_peaks = []
        self.combined_solve_peak_mb = 0.0
        self._before = None
        self.phase_peaks = {}

    def sample(self, label=""):
        cur, peak = _process_memory_mb()
        self.samples.append((label, cur, peak))
        return cur

    def phase(self, name):
        cur, peak = _process_memory_mb()
        self.samples.append((name, cur, peak))
        if np.isfinite(peak):
            self.phase_peaks[name] = max(self.phase_peaks.get(name, 0.0), float(peak))
        return cur

    def before_solve(self):
        self._before = self.sample("before_solve")
        return self._before

    def solver_peak_from_summary(self, summary):
        v = (summary or {}).get("peak_rss_mb")
        return float(v) if isinstance(v, (int, float)) and np.isfinite(v) and v > 0 else None

    def after_solve(self, summary):
        pk = self.solver_peak_from_summary(summary)
        if pk is None and os.name != "nt":
            try:
                import resource
                r = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
                pk = r / 1048576.0 if sys.platform == "darwin" else r / 1024.0
            except (ImportError, OSError):
                pk = None
        if pk is not None:
            self.solver_peaks.append(pk)
            base = self._before if self._before is not None and np.isfinite(self._before) else 0.0
            self.combined_solve_peak_mb = max(self.combined_solve_peak_mb, base + pk)
        self.sample("after_solve")
        return pk

    def report(self) -> dict:
        cur, peak = _process_memory_mb()
        peaks = [s[2] for s in self.samples if np.isfinite(s[2])] + ([peak] if np.isfinite(peak) else [])
        py_peak = max(peaks) if peaks else float("nan")
        sp = max(self.solver_peaks) if self.solver_peaks else None
        comb = max(py_peak if np.isfinite(py_peak) else 0.0, self.combined_solve_peak_mb)
        return {"py_rss_mb": cur, "py_peak_rss_mb": py_peak,
                "py_rss_before_solve_mb": self._before, "solver_peak_rss_mb": sp,
                "combined_peak_rss_mb": comb, "max_rss_gb": self.max_rss_gb, "hard_ceiling_gb": MAX_RSS_GB,
                "phase_py_peak_rss_mb": dict(self.phase_peaks)}

    def check(self, where=""):
        comb = self.report()["combined_peak_rss_mb"]
        if comb > 1024.0 * self.max_rss_gb:
            raise RSSCapExceeded(f"peak RSS {comb / 1024.0:.2f} GB > cap {self.max_rss_gb:.2f} GB ({where})")


# --- 4. pipeline -----------------------------------------------------------------------------------------------------

def voxel_centers_stl(mesh, grid) -> np.ndarray:
    """STL-frame centres (n, 3) of the True voxels of grid (nx, ny, nl) of mesh."""
    ijk = np.argwhere(grid)
    return mesh.origin + (ijk + 0.5) * mesh.spacing - np.array([0.0, 0.0, mesh.z_shift])


def _elem_centroids_stl(mesh, rows) -> np.ndarray:
    c = mesh.nodes[mesh.elements[rows, :4] - 1].mean(1)
    c[:, 2] -= mesh.z_shift
    return c


def mesh_diagnostics(part, mesh, check_jacobians=True) -> dict:
    """Mesh size, supports and (manifold) cavity / overhang diagnostics of an AM build mesh of part."""
    d = {"n_nodes": int(mesh.n_nodes), "n_dof": int(3 * mesh.n_nodes), "n_elems": int(mesh.n_elems),
         "n_layers": int(mesh.n_layers), "spacing": [float(s) for s in mesh.spacing],
         "grid_shape": [int(s) for s in mesh.part_voxel_grid.shape],
         "part_voxels": int(mesh.part_voxel_grid.sum()), "support_voxels": int(mesh.support_voxel_grid.sum()),
         "n_support_elems": int(mesh.n_support_elems), "n_overhang_tris": int(mesh.info.get("n_overhang_tris", 0))}
    if check_jacobians:
        t = time.perf_counter()
        try:
            d["min_jacobian"] = float(am.verify_positive_jacobians(mesh.nodes, mesh.elements, check_gauss=True))
            d["jacobians_ok"] = True
        except AssertionError as e:
            d["min_jacobian"] = float("nan")
            d["jacobians_ok"] = False
            d["jacobian_error"] = str(e)
        d["t_jacobian"] = time.perf_counter() - t
    if part == "manifold":
        h = float(np.max(mesh.spacing))
        pc = voxel_centers_stl(mesh, mesh.part_voxel_grid)
        sc = voxel_centers_stl(mesh, mesh.support_voxel_grid)
        prow = np.flatnonzero(mesh.elem_group == GROUP_PART)
        # tet centroids sit within a quarter voxel of their voxel centre: a half-voxel margin keeps the core clean
        ec = _elem_centroids_stl(mesh, prow)
        g = np.zeros(mesh.part_voxel_grid.shape, dtype=bool)
        cav_vox = manifold_cavity_mask(voxel_centers_stl(mesh, ~g))
        d.update(cavity_voxels=int(cav_vox.sum()), cavity_part_voxels=int(manifold_cavity_mask(pc).sum()),
                 cavity_core_margin=0.5 * h,
                 cavity_core_part_elem_centroids=int(manifold_cavity_mask(ec, 0.5 * h).sum()),
                 cavity_support_voxels=int(manifold_cavity_mask(sc).sum()),
                 exterior_support_voxels=int((~manifold_cavity_mask(sc)).sum()),
                 flange_support_voxels=int(manifold_exterior_overhang_mask(sc).sum()))
    if part == "bracket":
        sc = voxel_centers_stl(mesh, mesh.support_voxel_grid)
        x0, x1 = BRACKET_GEOMETRY["overhang_x"]
        d["shelf_support_voxels"] = int(np.sum((sc[:, 0] > x0) & (sc[:, 0] < x1) & (sc[:, 2] < 34.0)))
    return d


def mesh_part(part, tier="ci", voxel_size=None, n_layers=None, stl=None, check_jacobians=True):
    """(stl, mesh, diagnostics) of one part at a tier, without the solver."""
    s = stl if stl is not None else PARTS[part]()
    p = part_params(part, tier, voxel_size, n_layers)
    t = time.perf_counter()
    mesh = am.voxelize_and_mesh(s, voxel_size=p["voxel_size"], n_layers=p["n_layers"], enable_supports=True,
                                overhang_angle_deg=45.0)
    dt = time.perf_counter() - t
    d = mesh_diagnostics(part, mesh, check_jacobians)
    d.update(voxel_size=float(p["voxel_size"]), t_mesh=dt)
    return s, mesh, d


def _file_size(p):
    try:
        return int(Path(p).stat().st_size) if p else 0
    except OSError:
        return 0


def _magic(p, n=8):
    try:
        with open(p, "rb") as f:
            return f.read(n).decode("ascii", "replace")
    except (OSError, TypeError):
        return ""


def _solve_record(mesh, di, res, t_solve, tracker):
    pm = mesh.part_node_mask
    ns = int(res.u.shape[0])
    u_cut = res.u_cutoff
    u_ab = res.u_as_built                    # None when --write-steps leaves the as-built step out
    rec = {"n_steps_deck": int(di.n_steps), "n_steps_written": ns, "t_solve": float(t_solve),
           "runtime_s": float(res.runtime_s), "t_read": res.summary.get("t_read"),
           "u_bin_bytes": _file_size(Path(di.deck_path).parent / "u.bin"),
           "finite": bool(np.all(np.isfinite(res.u))),
           "max_disp_cutoff": float(np.linalg.norm(u_cut[pm], axis=1).max()),
           "max_disp_as_built": None if u_ab is None else float(np.linalg.norm(u_ab[pm], axis=1).max()),
           "max_springback": None if u_ab is None else float(np.linalg.norm((u_cut - u_ab)[pm], axis=1).max()),
           "solver_peak_rss_mb": tracker.after_solve(res.summary)}
    return rec


def run_part_benchmark(part="bracket", tier="ci", stl=None, voxel_size=None, n_layers=None, material="Ti6Al4V",
                       scan_rotation_deg=67.0, max_iters=None, alpha=1.0, tol_max_err=1e-3, tol=1e-7, threads=None,
                       timeout=300, exe_path=None, write_steps="last2", compute_vm=False, use_lock=True,
                       lock_path=None, max_rss_gb=DEFAULT_MAX_RSS_GB, work_dir=None, keep_work=False,
                       steps_per_layer=1, binary_mesh=True, fresh_grid=True, verbose=False) -> dict:
    """Full fastsolve.am pipeline on one part: baseline + compensation fixed point (k = 0..max_iters), binary STL
    round trip, post-compensation sanity, independent fresh-grid verification solve. Never raises for a solver
    timeout, RSS cap or solver failure: status is "ok", "timeout", "rss_cap" or "error" with everything gathered
    up to that point."""
    t_all = time.perf_counter()
    p = part_params(part, tier, voxel_size, n_layers, max_iters)
    threads = am.default_threads() if threads is None else int(threads)
    exe = am.find_fastsolve_exe(exe_path)
    tracker = PeakRSSTracker(max_rss_gb)
    tracker.sample("start")
    r = {"part": part, "tier": tier, "status": "running", "params": dict(p, material=str(material),
         scan_rotation_deg=float(scan_rotation_deg), steps_per_layer=int(steps_per_layer),
         write_steps=write_steps, compute_vm=bool(compute_vm), binary_mesh=bool(binary_mesh), threads=threads,
         tol=float(tol), alpha=float(alpha), exe=str(exe)),
         "timings": {}, "io": {}, "history": [], "solves": [], "lock": {"used": False}}
    T = r["timings"]
    own_dir = work_dir is None
    base = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix=f"am-realparts-{part}-"))
    wd = base if own_dir else base / f"{part}-{tier}-{os.getpid()}"
    wd.mkdir(parents=True, exist_ok=True)
    r["work_dir"] = str(wd)
    stack = contextlib.ExitStack()

    def log(msg):
        if verbose:
            print(f"  [{part}/{tier}] {msg}", flush=True)

    def solve(mesh, di, label):
        tracker.before_solve()
        tracker.check(f"before {label}")
        t = time.perf_counter()
        res = am.run_fastsolve_am(mesh, di, exe_path=exe, tol=tol, threads=threads, timeout=timeout,
                                  compute_vm=compute_vm, write_steps=write_steps)
        rec = _solve_record(mesh, di, res, time.perf_counter() - t, tracker)
        rec["label"] = label
        r["solves"].append(rec)
        tracker.phase("solve")
        tracker.check(f"after {label}")
        return res, rec

    try:
        t = time.perf_counter()
        target = stl if stl is not None else PARTS[part]()
        T["t_stl"] = time.perf_counter() - t
        t = time.perf_counter()
        r["stl"] = check_stl_manifold(target)
        T["t_manifold_check"] = time.perf_counter() - t
        XT = target.vertices.copy()
        X = XT.copy()
        grid, best, mesh0, pred0 = None, None, None, None
        T.update(t_mesh_total=0.0, t_deck_total=0.0, t_solve_total=0.0, t_transfer_total=0.0)
        for k in range(int(p["max_iters"]) + 1):
            stl_k = target.with_vertices(X)
            t = time.perf_counter()
            mesh = am.voxelize_and_mesh(stl_k, voxel_size=p["voxel_size"], n_layers=p["n_layers"],
                                        enable_supports=True, overhang_angle_deg=45.0, grid=grid)
            dt = time.perf_counter() - t
            T["t_mesh_total"] += dt
            tracker.phase("mesh")
            if k == 0:
                T["t_mesh"] = dt
                grid = am.grid_of(mesh)
                mesh0 = mesh
                r["mesh"] = mesh_diagnostics(part, mesh, check_jacobians=True)
                T["t_jacobian"] = r["mesh"].pop("t_jacobian", None)
                log(f"mesh {r['mesh']['n_nodes']} nodes / {r['mesh']['n_dof']} DOF, {mesh.n_layers} layers, "
                    f"{dt:.2f} s")
                if use_lock and (r["mesh"]["n_dof"] > LOCK_DOF_THRESHOLD or tier in ("medium", "large")):
                    lk = BuildLock(lock_path, reason=f"bench_am_realparts {part}/{tier}", verbose=verbose)
                    t = time.perf_counter()
                    stack.enter_context(lk)
                    r["lock"] = {"used": True, "path": str(lk.path), "waited_s": time.perf_counter() - t,
                                 "stale_removed": lk.stale_removed}
                tracker.check("after mesh")
            t = time.perf_counter()
            di = am.generate_am_deck(mesh, wd / f"iter{k}", material=material, scan_rotation_deg=scan_rotation_deg,
                                     steps_per_layer=steps_per_layer, cutoff=True, cutoff_mode="base_and_supports",
                                     binary_mesh=binary_mesh)
            dt = time.perf_counter() - t
            tracker.phase("deck")
            T["t_deck_total"] += dt
            if k == 0:
                T["t_deck"] = dt
                r["io"].update(fsmesh_bytes=_file_size(di.fsmesh_path), fseig_bytes=_file_size(di.fseig_path),
                               deck_bytes=_file_size(di.deck_path), fsmesh_magic=_magic(di.fsmesh_path),
                               fseig_magic=_magic(di.fseig_path), cutoff_mode=di.cutoff_mode,
                               n_steps_deck=int(di.n_steps), as_built_step=int(di.as_built_step),
                               cutoff_step=di.cutoff_step)
            res, rec = solve(mesh, di, f"iter{k}")
            T["t_solve_total"] += rec["t_solve"]
            if k == 0:
                T["t_solve"] = rec["t_solve"]
                T["t_read"] = rec["t_read"]
                r["io"]["u_bin_bytes"] = rec["u_bin_bytes"]
            t = time.perf_counter()
            u = am.interpolate_displacement_to_stl(mesh, res.u_cutoff, X)
            dt = time.perf_counter() - t
            tracker.phase("compensate")
            T["t_transfer_total"] += dt
            if k == 0:
                T["t_transfer"] = dt
                pred0 = X + u
            err = X + u - XT
            en = np.linalg.norm(err, axis=1)
            h = {"iter": k, "max_err": float(en.max()), "rms_err": float(np.sqrt(np.mean(en ** 2))),
                 "max_prewarp": float(np.linalg.norm(X - XT, axis=1).max()),
                 "max_disp_cutoff": rec["max_disp_cutoff"], "stl_u_finite": bool(np.isfinite(u).all()),
                 "n_elems": int(mesh.n_elems), "t_solve": rec["t_solve"]}
            r["history"].append(h)
            log(f"iter {k}: max err {h['max_err']:.4e} rms {h['rms_err']:.4e} ({rec['t_solve']:.2f} s solve)")
            if best is None or h["max_err"] < best[0]["max_err"]:
                best = (h, X.copy())
            if not keep_work:
                shutil.rmtree(wd / f"iter{k}", ignore_errors=True)
            del res
            if k == int(p["max_iters"]) or h["max_err"] <= tol_max_err:
                break
            X = X - alpha * err
        h0 = r["history"][0]
        hb, Xb = best
        r["fidelity"] = {"uncomp_max_err": h0["max_err"], "uncomp_rms_err": h0["rms_err"],
                         "best_iter": hb["iter"], "comp_max_err": hb["max_err"], "comp_rms_err": hb["rms_err"],
                         "reduction_pct": 100.0 * (1.0 - hb["max_err"] / h0["max_err"]) if h0["max_err"] else 0.0,
                         "rms_reduction_pct": 100.0 * (1.0 - hb["rms_err"] / h0["rms_err"]) if h0["rms_err"]
                         else 0.0}
        comp = STLMesh(Xb, target.faces.copy(), None, target.name + "_compensated")
        r["post_comp"] = check_post_compensation_stl(target, comp)
        # binary STL write + read-back
        t = time.perf_counter()
        sp = am.write_stl(wd / f"{part}_compensated.stl", comp, binary=True)
        back = am.read_stl(sp)
        T["t_stl_io"] = time.perf_counter() - t
        dist, idx = cKDTree(comp.vertices).query(back.vertices)
        rb = check_stl_manifold(back)
        r["stl_roundtrip"] = {"manifold": rb, "n_verts_match": len(back.vertices) == len(comp.vertices),
                              "n_tris_match": len(back.faces) == len(comp.faces),
                              "unique_mapping": bool(len(np.unique(idx)) == len(idx)),
                              "max_pos_dev": float(dist.max()), "bytes": _file_size(sp)}
        r["stl_roundtrip"]["ok"] = bool(rb["is_valid"] and r["stl_roundtrip"]["n_verts_match"]
                                        and r["stl_roundtrip"]["n_tris_match"]
                                        and r["stl_roundtrip"]["unique_mapping"]
                                        and r["stl_roundtrip"]["max_pos_dev"] < 1e-3)
        if part == "housing":
            r["housing_metrics_uncomp"] = housing_radial_ovality_metrics(target, STLMesh(pred0, target.faces.copy()))
            r["housing_metrics_prewarp"] = housing_radial_ovality_metrics(target, comp)
        # independent fresh-grid round trip on the read-back STL
        if fresh_grid:
            t = time.perf_counter()
            mf = am.voxelize_and_mesh(back, voxel_size=p["voxel_size"], n_layers=p["n_layers"], enable_supports=True,
                                      overhang_angle_deg=45.0, grid=None)
            T["t_fresh_mesh"] = time.perf_counter() - t
            tracker.phase("mesh")
            fm = mesh_diagnostics(part, mf, check_jacobians=True)
            fm.pop("t_jacobian", None)
            t = time.perf_counter()
            dif = am.generate_am_deck(mf, wd / "fresh", material=material, scan_rotation_deg=scan_rotation_deg,
                                      steps_per_layer=steps_per_layer, cutoff=True, cutoff_mode="base_and_supports",
                                      binary_mesh=binary_mesh)
            T["t_fresh_deck"] = time.perf_counter() - t
            tracker.phase("deck")
            resf, recf = solve(mf, dif, "fresh")
            T["t_fresh_solve"] = recf["t_solve"]
            uf = am.interpolate_displacement_to_stl(mf, resf.u_cutoff, back.vertices)
            tracker.phase("compensate")
            pred = back.vertices + uf
            ef = np.linalg.norm(pred - XT[idx], axis=1)
            u0 = h0["max_err"]
            fr = {"mesh": fm, "grid_origin_shift": [float(a) for a in (mf.origin - mesh0.origin)],
                  "z_shift": float(mf.z_shift), "fresh_max_err": float(ef.max()),
                  "fresh_rms_err": float(np.sqrt(np.mean(ef ** 2))), "u_finite": bool(np.isfinite(uf).all())}
            fr["fresh_reduction_pct"] = 100.0 * (1.0 - fr["fresh_max_err"] / u0) if u0 else 0.0
            fr["fresh_rms_reduction_pct"] = 100.0 * (1.0 - fr["fresh_rms_err"] / h0["rms_err"]) \
                if h0["rms_err"] else 0.0
            r["fresh"] = fr
            log(f"fresh grid: max err {fr['fresh_max_err']:.4e} ({fr['fresh_reduction_pct']:.1f} % reduction)")
            if part == "housing":
                pv = np.empty_like(XT)
                pv[idx] = pred
                r["housing_metrics_fresh"] = housing_radial_ovality_metrics(target, STLMesh(pv, target.faces.copy()))
            if not keep_work:
                shutil.rmtree(wd / "fresh", ignore_errors=True)
            del resf
        r["status"] = "ok"
    except subprocess.TimeoutExpired as e:
        r["status"] = "timeout"
        r["error"] = f"fastsolve timed out after {e.timeout} s"
    except RSSCapExceeded as e:
        r["status"] = "rss_cap"
        r["error"] = str(e)
    except (RuntimeError, ValueError, AssertionError, OSError, TimeoutError) as e:
        r["status"] = "error"
        r["error"] = f"{type(e).__name__}: {e}"[:4000]
    finally:
        stack.close()
        r["memory"] = tracker.report()
        T["t_total"] = time.perf_counter() - t_all
        if not keep_work:
            shutil.rmtree(wd, ignore_errors=True)
    return r


# --- CLI -------------------------------------------------------------------------------------------------------------

def _f(v, fmt="{:.3g}"):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return "nan" if not np.isfinite(v) else fmt.format(v)
    return str(v)


def _table(title, cols, rows):
    w = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(cols)]
    line = "  ".join(c.rjust(w[i]) if i else c.ljust(w[i]) for i, c in enumerate(cols))
    out = [f"\n== {title} ==", line, "-" * len(line)]
    for r in rows:
        out.append("  ".join(s.rjust(w[i]) if i else s.ljust(w[i]) for i, s in enumerate(r)))
    return "\n".join(out)


def print_report(results):
    g = lambda r, *ks: functools.reduce(lambda d, k: d.get(k) if isinstance(d, dict) else None, ks, r)  # noqa
    rows1, rows2, rows3 = [], [], []
    for r in results:
        name = f"{r['part']}/{r['tier']}"
        m = r.get("mesh") or {}
        rows1.append([name, r.get("status", "?"), _f(g(r, "stl", "n_tris")), _f(g(r, "stl", "is_valid")),
                      _f(m.get("voxel_size") or g(r, "params", "voxel_size")), _f(m.get("n_layers")),
                      _f(m.get("part_voxels")), _f(m.get("support_voxels")),
                      _f(m.get("n_nodes")), _f(m.get("n_dof")), _f(m.get("n_elems")),
                      _f(m.get("min_jacobian"), "{:.2e}")])
        T = r.get("timings", {})
        io = r.get("io", {})
        rows2.append([name, _f(T.get("t_mesh"), "{:.2f}"), _f(T.get("t_deck"), "{:.2f}"),
                      _f(T.get("t_solve"), "{:.2f}"), _f(T.get("t_read"), "{:.3f}"),
                      _f(T.get("t_transfer"), "{:.3f}"), _f(T.get("t_fresh_solve"), "{:.2f}"),
                      _f(T.get("t_total"), "{:.1f}"), *(_f(io[k] / 1e6, "{:.2f}") if io.get(k) else "-"
                                                        for k in ("fsmesh_bytes", "fseig_bytes", "u_bin_bytes"))])
        mem = r.get("memory", {})
        fid = r.get("fidelity", {})
        fr = r.get("fresh", {})
        rows3.append([name, _f(mem.get("py_peak_rss_mb"), "{:.0f}"), _f(mem.get("solver_peak_rss_mb"), "{:.0f}"),
                      _f(mem.get("combined_peak_rss_mb"), "{:.0f}"),
                      _f(fid.get("uncomp_max_err"), "{:.4f}"), _f(fid.get("uncomp_rms_err"), "{:.4f}"),
                      _f(fid.get("comp_max_err"), "{:.4f}"), _f(fid.get("reduction_pct"), "{:.1f}"),
                      _f(fr.get("fresh_max_err"), "{:.4f}"), _f(fr.get("fresh_rms_err"), "{:.4f}"),
                      _f(fr.get("fresh_reduction_pct"), "{:.1f}"),
                      _f(g(r, "post_comp", "ok")), _f(g(r, "post_comp", "vol_delta_pct"), "{:+.3f}")])
    print(_table("Geometry & Mesh", ["part/tier", "status", "tris", "manifold", "voxel", "layers", "part vox",
                                     "sup vox", "nodes", "DOF", "elems", "min detJ"], rows1))
    print(_table("Timings (s) & I/O (MB)", ["part/tier", "mesh", "deck", "solve", "read", "xfer", "fresh",
                                            "total", "fsmesh", "fseig", "u.bin"], rows2))
    print(_table("Memory (MB) & Fidelity (mm)", ["part/tier", "py peak", "solver pk", "combined",
                                                 "uncomp max", "uncomp rms", "comp max", "red %",
                                                 "fresh max", "fresh rms", "fresh red %", "post ok",
                                                 "dVol %"], rows3))
    for r in results:
        if r.get("error"):
            print(f"\n{r['part']}/{r['tier']}: {r['status']}: {r['error'].splitlines()[0]}")
        m = r.get("mesh") or {}
        if "cavity_part_voxels" in m:
            print(f"\n{r['part']}/{r['tier']} cavity: {m['cavity_voxels']} cavity voxels, {m['cavity_part_voxels']} "
                  f"part voxels inside, {m['cavity_core_part_elem_centroids']} part tet centroids in the core; "
                  f"supports: {m['cavity_support_voxels']} in the cavity, {m['exterior_support_voxels']} exterior "
                  f"({m['flange_support_voxels']} under the +x flange)")


def build_parser():
    ap = argparse.ArgumentParser(description="fastsolve.am real-part end-to-end AM distortion benchmark")
    ap.add_argument("--tier", choices=sorted(TIERS), default="ci")
    ap.add_argument("--parts", nargs="+", choices=sorted(PARTS), default=None,
                    help="default: all three for ci / medium, bracket for large")
    ap.add_argument("--stl", default=None, help="user STL instead of the generated parts")
    ap.add_argument("--voxel-size", type=float, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--material", default="Ti6Al4V")
    ap.add_argument("--scan-rotation", type=float, default=67.0)
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--exe", default=None)
    ap.add_argument("--write-steps", default="last2")
    ap.add_argument("--compute-vm", action="store_true")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--lock-path", default=None)
    ap.add_argument("--max-rss-gb", type=float, default=DEFAULT_MAX_RSS_GB)
    ap.add_argument("--json", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--mesh-only", action="store_true", help="mesh sizing and checks only, no solver")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    parts = a.parts or list(DEFAULT_TIER_PARTS[a.tier])
    jobs = []
    if a.stl:
        s = am.read_stl(a.stl)
        jobs.append((parts[0] if a.parts else Path(a.stl).stem, s))
    else:
        jobs = [(p, None) for p in parts]
    results = []
    for name, s in jobs:
        pname = name if name in PARTS else "user"
        if a.mesh_only:
            t = time.perf_counter()
            stl, mesh, d = mesh_part(pname, a.tier, a.voxel_size, a.n_layers, stl=s)
            r = {"part": name, "tier": a.tier, "status": "mesh_only", "stl": check_stl_manifold(stl), "mesh": d,
                 "timings": {"t_mesh": d.get("t_mesh"), "t_total": time.perf_counter() - t},
                 "memory": PeakRSSTracker(a.max_rss_gb).report()}
        else:
            r = run_part_benchmark(pname, a.tier, stl=s, voxel_size=a.voxel_size,
                                   n_layers=a.n_layers, material=a.material, scan_rotation_deg=a.scan_rotation,
                                   max_iters=a.max_iters, tol=a.tol, threads=a.threads, timeout=a.timeout,
                                   exe_path=a.exe, write_steps=a.write_steps, compute_vm=a.compute_vm,
                                   use_lock=not a.no_lock, lock_path=a.lock_path, max_rss_gb=a.max_rss_gb,
                                   work_dir=a.work_dir, keep_work=a.keep_work, verbose=True)
            r["part"] = name
        results.append(r)
    print_report(results)
    if a.json:
        p = Path(a.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_jsonable(results), indent=2))
        print(f"\nwrote {p}")
    return 0 if all(r["status"] in ("ok", "mesh_only") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
