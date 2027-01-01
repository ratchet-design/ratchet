"""Pure-OCP in-memory warm tet10 mesh mover.

Moves an anchor tet10 mesh directly onto a parametrically updated build123d / OCP
shape in memory with zero STEP I/O and zero Gmsh calls:
  1. Instant topology count check (< 0.05 ms reject on face/edge/vertex count change).
  2. Fast OCP face / vertex / edge bijection (fast identity path + face_match fallback).
  3. Two-phase sliding boundary deformation:
       - 0D CAD vertices -> exact new vertex positions.
       - 1D CAD edges -> parameter-preserving analytic mapping (Line, Circle, general curve).
       - 2D CAD face interiors -> cached 2D harmonic extension + vectorized analytic surface
         projection (Plane, Cylinder, Torus, Cone, Sphere, Newton steps on the NURBS of other faces, Extrema_ExtPS as the last resort).
  4. 3D interior corner harmonic extension (solved to rounding on small meshes; affine + subspace
     warm-started vectorized 3-column Jacobi-PCG on large meshes).
  5. Exact midpoint placement for all mid-side nodes + curved edge/face projection.
  6. Fused inversion & quality verification + curved-tet straightening & gate checks.
"""
from __future__ import annotations

import math
import sys
import threading
import time

import numpy as np
from . import csr, kernels as _KERN

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as _AncMap,
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as _ShapeMap,
)
from OCP.Extrema import Extrema_ExtPC, Extrema_ExtPS
from OCP.GeomAbs import (
    GeomAbs_BezierSurface,
    GeomAbs_BSplineSurface,
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Line,
    GeomAbs_OffsetSurface,
    GeomAbs_OtherSurface,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCP.Geom import (
    Geom_BezierCurve,
    Geom_BezierSurface,
    Geom_BSplineCurve,
    Geom_BSplineSurface,
    Geom_Conic,
    Geom_Line,
    Geom_RectangularTrimmedSurface,
    Geom_SurfaceOfLinearExtrusion,
    Geom_SurfaceOfRevolution,
    Geom_TrimmedCurve,
)
from OCP.GeomConvert import GeomConvert
from OCP.gp import gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS

# Gmsh tet10 midside edge table: (corner_i, corner_j, midside_col)
MID_EDGES = ((0, 1, 4), (1, 2, 5), (0, 2, 6), (0, 3, 7), (2, 3, 8), (1, 3, 9))
_MID_MAP = {(i, j): k for i, j, k in MID_EDGES}
_FACES_4 = np.array(((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)), dtype=np.int64)
_FMID_GMSH = np.array(((4, 5, 6), (7, 9, 4), (9, 8, 5), (8, 7, 6)), dtype=np.int64)

_STYPE_NAMES = {
    GeomAbs_Plane: "Plane",
    GeomAbs_Cylinder: "Cylinder",
    GeomAbs_Cone: "Cone",
    GeomAbs_Sphere: "Sphere",
    GeomAbs_Torus: "Torus",
    GeomAbs_BezierSurface: "Bezier",
    GeomAbs_BSplineSurface: "BSpline",
    GeomAbs_SurfaceOfRevolution: "Revolution",
    GeomAbs_SurfaceOfExtrusion: "Extrusion",
    GeomAbs_OffsetSurface: "Offset",
    GeomAbs_OtherSurface: "Other",
}

_ANALYTIC_SURFS = (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus)
_COS_5DEG = math.cos(math.radians(5.0))
_SQRT2 = math.sqrt(2.0)


def _build_dn_flat():
    a, b = 0.5854101966, 0.1381966011
    pts = (
        [np.eye(4)[i] for i in range(4)]
        + [(np.eye(4)[i] + np.eye(4)[j]) / 2.0 for i, j in _MID_MAP]
        + [np.full(4, 0.25)]
        + [np.roll([a, b, b, b], i) for i in range(4)]
    )
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    out = np.zeros((len(pts), 10, 3), dtype=np.float64)
    for pi, L in enumerate(pts):
        for i in range(4):
            out[pi, i] = (4.0 * L[i] - 1.0) * dL[i]
        for (i, j), k in _MID_MAP.items():
            out[pi, k] = 4.0 * (L[j] * dL[i] + L[i] * dL[j])
    return np.ascontiguousarray(out.transpose(1, 0, 2).reshape(10, -1)), len(pts)


_DN_FLAT, _N_JPTS = _build_dn_flat()

import os as _os


def _det3(J: np.ndarray) -> np.ndarray:
    return (
        J[..., 0, 0] * (J[..., 1, 1] * J[..., 2, 2] - J[..., 1, 2] * J[..., 2, 1])
        - J[..., 0, 1] * (J[..., 1, 0] * J[..., 2, 2] - J[..., 1, 2] * J[..., 2, 0])
        + J[..., 0, 2] * (J[..., 1, 0] * J[..., 2, 1] - J[..., 1, 1] * J[..., 2, 0])
    )


def _check_mesh_fast(
    X: np.ndarray,
    conn: np.ndarray,
    curved_tets: np.ndarray | None = None,
    subset: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fused corner inversion, curved Jacobian inversion, and tet_quality.

    Matches app/engine.py `inverted` and `tet_quality` identically while avoiding
    (m, 10, 3) and (m, 4, 4, 3) temporary allocations.
    Returns (inv_bool, corner_bad_bool, qual_arr).
    """
    c = conn if subset is None else conn[subset]
    p0 = X[c[:, 0]]
    p1 = X[c[:, 1]]
    p2 = X[c[:, 2]]
    p3 = X[c[:, 3]]

    e01 = p1 - p0
    e02 = p2 - p0
    e03 = p3 - p0
    e12 = p2 - p1
    e13 = p3 - p1
    e23 = p3 - p2

    # cross(e01, e02) . e03
    cx = e01[:, 1] * e02[:, 2] - e01[:, 2] * e02[:, 1]
    cy = e01[:, 2] * e02[:, 0] - e01[:, 0] * e02[:, 2]
    cz = e01[:, 0] * e02[:, 1] - e01[:, 1] * e02[:, 0]
    vol6 = cx * e03[:, 0] + cy * e03[:, 1] + cz * e03[:, 2]

    s01 = np.einsum("ij,ij->i", e01, e01)
    s02 = np.einsum("ij,ij->i", e02, e02)
    s03 = np.einsum("ij,ij->i", e03, e03)
    s12 = np.einsum("ij,ij->i", e12, e12)
    s13 = np.einsum("ij,ij->i", e13, e13)
    s23 = np.einsum("ij,ij->i", e23, e23)

    l2 = np.maximum(np.maximum(np.maximum(s01, s02), np.maximum(s03, s12)), np.maximum(s13, s23))
    corner_bad = vol6 <= 1e-6 * l2 * np.sqrt(l2)
    bad = corner_bad.copy()

    sl6 = s01 + s02 + s03 + s12 + s13 + s23
    den = np.sqrt(sl6 / 6.0)
    den = den * den * den
    qual = np.divide(_SQRT2 * vol6, den, out=np.zeros_like(vol6), where=den > 0.0)

    if subset is None and curved_tets is not None:
        ci = curved_tets[~bad[curved_tets]]
    else:
        curved = np.zeros(len(c), dtype=bool)
        for i, j, k in MID_EDGES:
            diff = X[c[:, k]] - 0.5 * (X[c[:, i]] + X[c[:, j]])
            ec = X[c[:, j]] - X[c[:, i]]
            curved |= (diff * diff).sum(1) > 1e-18 * (ec * ec).sum(1)
        ci = np.flatnonzero(curved & ~bad)

    if len(ci):
        # Proven-valid filter: J = (I + E J0^-1) J0 with |E J0^-1| <= 4 * sum|d_k| * max|grad L_i| and
        # max|grad L_i| <= (sqrt(3)/2) * l_max^2 / vol6. Below 1 the curved Jacobian cannot change sign,
        # so only the rest needs the 15-point determinant.
        cc = c[ci]
        sd = np.zeros(len(ci))
        for i, j, k in MID_EDGES:
            dk = X[cc[:, k]] - 0.5 * (X[cc[:, i]] + X[cc[:, j]])
            sd += np.sqrt(np.einsum("ij,ij->i", dk, dk))
        ci = ci[3.4641016151377544 * sd * l2[ci] >= 0.999 * vol6[ci]]
    if len(ci):
        # Evaluate in chunks to stay cache-friendly
        chunk = 32768
        for a in range(0, len(ci), chunk):
            sub_ci = ci[a : a + chunk]
            Pc = np.ascontiguousarray(X[c[sub_ci]].transpose(0, 2, 1))
            J = (Pc @ _DN_FLAT).reshape(len(sub_ci), 3, _N_JPTS, 3).transpose(0, 2, 1, 3)
            bad[sub_ci] = (_det3(J) <= 0.0).any(axis=1)

    return bad, corner_bad, qual


def _unwrap_shape(shape):
    return shape.wrapped if hasattr(shape, "wrapped") else shape


def _count_faces(shape) -> int:
    s = _unwrap_shape(shape)
    fmap = _ShapeMap()
    TopExp.MapShapes_s(s, TopAbs_FACE, fmap)
    return fmap.Extent()


def _pnt_arr(p) -> np.ndarray:
    return np.array((p.X(), p.Y(), p.Z()), dtype=np.float64)


def _dir_arr(d) -> np.ndarray:
    # OpenCASCADE gp_Dir is unit-normalized by construction
    return np.array((d.X(), d.Y(), d.Z()), dtype=np.float64)


def _extract_ocp(shape, expected_nf: int | None = None) -> dict | None:
    """Fast OCP topology + analytic surface/curve geometry extraction.

    Returns None immediately if expected_nf is given and face count differs.
    """
    s = _unwrap_shape(shape)
    fmap = _ShapeMap()
    TopExp.MapShapes_s(s, TopAbs_FACE, fmap)
    nf = fmap.Extent()
    if expected_nf is not None and nf != expected_nf:
        return None

    emap = _ShapeMap()
    TopExp.MapShapes_s(s, TopAbs_EDGE, emap)
    vmap = _ShapeMap()
    TopExp.MapShapes_s(s, TopAbs_VERTEX, vmap)
    # Edge -> faces by walking each face's edges (iterating the ancestor map's shape lists from Python cost 20 to 30 ms)
    edge_faces: list[set[int]] = [set() for _ in range(emap.Extent())]
    exp = TopExp_Explorer()
    for i in range(1, nf + 1):
        exp.Init(fmap.FindKey(i), TopAbs_EDGE)
        while exp.More():
            k = emap.FindIndex(exp.Current())
            if k > 0:
                edge_faces[k - 1].add(i - 1)
            exp.Next()

    faces = []
    b_lo = [[math.inf, math.inf, math.inf] for _ in range(nf)]
    b_hi = [[-math.inf, -math.inf, -math.inf] for _ in range(nf)]
    stypes = np.empty(nf, dtype=np.int32)
    for i in range(1, nf + 1):
        f = TopoDS.Face(fmap.FindKey(i))
        ad = BRepAdaptor_Surface(f, False)
        st = ad.GetType()
        stypes[i - 1] = int(st)

        info: dict = {
            "idx": i - 1,
            "face": f,
            "stype": st,
            "type_name": _STYPE_NAMES.get(st, "Other"),
            "dir": None,
            "radius": None,
            "params": None,
            "planar": st == GeomAbs_Plane,
        }
        if st == GeomAbs_Plane:
            pl = ad.Plane()
            loc = _pnt_arr(pl.Location())
            nrm = _dir_arr(pl.Axis().Direction())
            info["dir"] = nrm
            info["rev"] = f.Orientation() == TopAbs_REVERSED  # the outward normal is -nrm
            info["params"] = (loc, nrm)
        elif st == GeomAbs_Cylinder:
            cyl = ad.Cylinder()
            loc = _pnt_arr(cyl.Location())
            ax = _dir_arr(cyl.Axis().Direction())
            r = float(cyl.Radius())
            info["dir"] = ax
            info["radius"] = r
            info["params"] = (loc, ax, r)
        elif st == GeomAbs_Torus:
            tor = ad.Torus()
            loc = _pnt_arr(tor.Location())
            ax = _dir_arr(tor.Axis().Direction())
            rmaj = float(tor.MajorRadius())
            rmin = float(tor.MinorRadius())
            info["dir"] = ax
            info["radius"] = rmin
            info["params"] = (loc, ax, rmaj, rmin)
        elif st == GeomAbs_Cone:
            co = ad.Cone()
            loc = _pnt_arr(co.Location())
            ax = _dir_arr(co.Axis().Direction())
            r0 = float(co.RefRadius())
            ang = float(co.SemiAngle())
            info["dir"] = ax
            info["params"] = (loc, ax, r0, ang)
        elif st == GeomAbs_Sphere:
            sph = ad.Sphere()
            loc = _pnt_arr(sph.Location())
            r = float(sph.Radius())
            info["radius"] = r
            info["params"] = (loc, r)
        else:
            info["params"] = BRepAdaptor_Surface(f, True)
        faces.append(info)

    # Pre-read raw vertex positions once (avoids redundant curve endpoint evaluations for Line & general edges)
    ne = emap.Extent()
    nv_raw = vmap.Extent()
    v_pos_list = []
    for vi in range(nv_raw):
        pt = BRep_Tool.Pnt_s(TopoDS.Vertex(vmap.FindKey(vi + 1)))
        v_pos_list.append((pt.X(), pt.Y(), pt.Z()))
    v_pos = np.array(v_pos_list, dtype=np.float64).reshape(nv_raw, 3)

    vert_real_deg = [0] * nv_raw
    vert_faces: list[set[int]] = [set() for _ in range(nv_raw)]
    raw_real_edges = []

    for ei in range(1, ne + 1):
        e = TopoDS.Edge(emap.FindKey(ei))
        if BRep_Tool.Degenerated_s(e):
            continue
        fs_raw = edge_faces[ei - 1]
        if len(fs_raw) < 2:
            continue  # seam edge: interior to its single face
        fs_list = sorted(fs_raw)
        fs = tuple(fs_list)
        # CumOri=False so v0 ALWAYS matches FirstParameter() and v1 matches LastParameter()
        vf = TopExp.FirstVertex_s(e, False)
        vl = TopExp.LastVertex_s(e, False)
        v0 = vmap.FindIndex(vf) - 1
        v1 = vmap.FindIndex(vl) - 1
        x0e, y0e, z0e = v_pos_list[v0]
        x1e, y1e, z1e = v_pos_list[v1]
        lx = x0e if x0e < x1e else x1e; hx = x1e if x0e < x1e else x0e
        ly = y0e if y0e < y1e else y1e; hy = y1e if y0e < y1e else y0e
        lz = z0e if z0e < z1e else z1e; hz = z1e if z0e < z1e else z0e
        for fi_e in fs_list:
            bl = b_lo[fi_e]; bh = b_hi[fi_e]
            if lx < bl[0]: bl[0] = lx
            if ly < bl[1]: bl[1] = ly
            if lz < bl[2]: bl[2] = lz
            if hx > bh[0]: bh[0] = hx
            if hy > bh[1]: bh[1] = hy
            if hz > bh[2]: bh[2] = hz
        closed = v0 == v1
        if not closed:
            vert_real_deg[v0] += 1
            vert_real_deg[v1] += 1
            vert_faces[v0].update(fs)
            vert_faces[v1].update(fs)
        else:
            # Closed edge: its single seam vertex may still touch another real edge
            vert_real_deg[v0] += 1
            vert_faces[v0].update(fs)

        ad = BRepAdaptor_Curve(e)
        ct = ad.GetType()
        u0 = float(ad.FirstParameter())
        u1 = float(ad.LastParameter())
        einfo: dict = {
            "edge": e,
            "faces": fs,
            "v0_raw": v0,
            "v1_raw": v1,
            "closed": closed,
            "ctype": ct,
            "u0": u0,
            "u1": u1,
            "linear": ct == GeomAbs_Line,
        }
        if ct == GeomAbs_Line:
            p0 = v_pos[v0]
            p1 = v_pos[v1]
            einfo["params"] = (p0, p1)
            einfo["mid"] = 0.5 * (p0 + p1)
        elif ct == GeomAbs_Circle:
            ci = ad.Circle()
            loc_c = ci.Location()
            cx, cy, cz = loc_c.X(), loc_c.Y(), loc_c.Z()
            cen = np.array((cx, cy, cz), dtype=np.float64)
            ax = _dir_arr(ci.Axis().Direction())
            xd = _dir_arr(ci.XAxis().Direction())
            yd = _dir_arr(ci.YAxis().Direction())
            r = float(ci.Radius())
            einfo["params"] = (cen, ax, xd, yd, r, u0, u1)
            um = 0.5 * (u0 + u1)
            if closed:
                einfo["mid"] = cen
                lx_c, hx_c = cx - r, cx + r
                ly_c, hy_c = cy - r, cy + r
                lz_c, hz_c = cz - r, cz + r
                for fi_e in fs_list:
                    bl = b_lo[fi_e]; bh = b_hi[fi_e]
                    if lx_c < bl[0]: bl[0] = lx_c
                    if ly_c < bl[1]: bl[1] = ly_c
                    if lz_c < bl[2]: bl[2] = lz_c
                    if hx_c > bh[0]: bh[0] = hx_c
                    if hy_c > bh[1]: bh[1] = hy_c
                    if hz_c > bh[2]: bh[2] = hz_c
            else:
                rc, rs = r * math.cos(um), r * math.sin(um)
                mx = cx + rc * float(xd[0]) + rs * float(yd[0])
                my = cy + rc * float(xd[1]) + rs * float(yd[1])
                mz = cz + rc * float(xd[2]) + rs * float(yd[2])
                einfo["mid"] = np.array((mx, my, mz), dtype=np.float64)
                for fi_e in fs_list:
                    bl = b_lo[fi_e]; bh = b_hi[fi_e]
                    if mx < bl[0]: bl[0] = mx
                    if my < bl[1]: bl[1] = my
                    if mz < bl[2]: bl[2] = mz
                    if mx > bh[0]: bh[0] = mx
                    if my > bh[1]: bh[1] = my
                    if mz > bh[2]: bh[2] = mz
        else:
            einfo["params"] = ad
            einfo["mid"] = None  # computed lazily only if parallel-edge disambiguation needs it
            einfo["p0"] = v_pos[v0]
            einfo["p1"] = v_pos[v1]
        raw_real_edges.append(einfo)

    # Real vertices: touched by >= 2 distinct real edges (or >= 3 distinct faces)
    raw_to_rv = [-1] * nv_raw
    rverts = []
    for vi in range(nv_raw):
        if vert_real_deg[vi] >= 2 or len(vert_faces[vi]) >= 3:
            rv_idx = len(rverts)
            raw_to_rv[vi] = rv_idx
            rverts.append(
                {
                    "idx": rv_idx,
                    "pos": v_pos[vi],
                    "faces": tuple(sorted(vert_faces[vi])),
                }
            )

    for idx, einfo in enumerate(raw_real_edges):
        einfo["idx"] = idx
        einfo["v0"] = raw_to_rv[einfo["v0_raw"]]
        einfo["v1"] = raw_to_rv[einfo["v1_raw"]]

    bboxes = np.empty((nf, 6), dtype=np.float64)
    for i in range(nf):
        bl = b_lo[i]; bh = b_hi[i]
        if bl[0] > bh[0]:
            bx = Bnd_Box()
            BRepBndLib.Add_s(faces[i]["face"], bx, False)
            p0, p1 = bx.CornerMin(), bx.CornerMax()
            bboxes[i] = (p0.X(), p0.Y(), p0.Z(), p1.X(), p1.Y(), p1.Z())
        else:
            bboxes[i, 0] = bl[0]; bboxes[i, 1] = bl[1]; bboxes[i, 2] = bl[2]
            bboxes[i, 3] = bh[0]; bboxes[i, 4] = bh[1]; bboxes[i, 5] = bh[2]

    lo = bboxes[:, :3].min(axis=0)
    hi = bboxes[:, 3:].max(axis=0)
    diag = float(np.linalg.norm(hi - lo))

    return {
        "n_faces": nf,
        "faces": faces,
        "bboxes": bboxes,
        "stypes": stypes,
        "edges": raw_real_edges,
        "verts": rverts,
        "lo": lo,
        "hi": hi,
        "diag": max(diag, 1e-9),
        "_facematch_rows": None,
    }


def _facematch_rows(topo: dict) -> list[dict]:
    """Compute full GProp face_rows lazily (only needed if fast identity matching fails)."""
    if topo["_facematch_rows"] is not None:
        return topo["_facematch_rows"]
    rows = []
    for fi, finfo in enumerate(topo["faces"]):
        gp = GProp_GProps()
        BRepGProp.SurfaceProperties_s(finfo["face"], gp)
        c = gp.CentreOfMass()
        bx = Bnd_Box()
        BRepBndLib.Add_s(finfo["face"], bx, False)
        p0, p1 = bx.CornerMin(), bx.CornerMax()
        row = {
            "id": fi + 1,
            "type": finfo["type_name"],
            "area_mm2": float(gp.Mass()),
            "centroid": [c.X(), c.Y(), c.Z()],
            "normal": _face_dirs(topo)[fi].tolist() if finfo["stype"] == GeomAbs_Plane else None,  # outward
            "bbox": [p0.X(), p0.Y(), p0.Z(), p1.X(), p1.Y(), p1.Z()],
        }
        if finfo["stype"] in (GeomAbs_Cylinder, GeomAbs_Torus, GeomAbs_Cone) and finfo["dir"] is not None:
            row["axis_dir"] = finfo["dir"].tolist()
        if finfo["radius"] is not None:
            row["radius"] = float(finfo["radius"])
        rows.append(row)
    topo["_facematch_rows"] = rows
    return rows


def _bbox_frac(c: np.ndarray, lo: np.ndarray, hi: np.ndarray, diag: float) -> np.ndarray:
    ext = hi - lo
    safe = np.where(ext > 0.0, ext, 1.0)
    return np.where(ext > 1e-9 * diag, (c - lo) / safe, 0.5)


def _unsure(C: np.ndarray, r: np.ndarray, c: np.ndarray, diag: float) -> bool:
    """True when a matching of points by distance C is not clear: a pair moved more than 15 % of the part's size (the
    bound of the face check), or a point lies nearly as close to another candidate as to its partner. The caller then
    remeshes instead of moving the mesh onto a wrong vertex or edge."""
    d = C[r, c]
    if (d > 0.15 * diag).any():
        return True
    for k, (ri, ci) in enumerate(zip(r, c)):
        if d[k] <= 1e-6 * diag:  # did not move: nothing to confuse it with
            continue
        other = np.delete(C[ri], ci)
        if len(other) and other.min() < 1.5 * d[k]:
            return True
    return False


def _face_dirs(topo: dict) -> np.ndarray:
    """(n faces, 3): the outward normal of each plane (its surface normal turned when the face is reversed, so the two
    sides of a thin wall differ) and the axis of other faces, NaN for a face with neither. Cached in topo."""
    u = topo.get("_dirs")
    if u is None:
        u = np.full((topo["n_faces"], 3), np.nan)
        for i, fi in enumerate(topo["faces"]):
            if fi["dir"] is not None:
                u[i] = -fi["dir"] if fi["planar"] and fi.get("rev") else fi["dir"]
        topo["_dirs"] = u
    return u


def _dir_fits(ua: np.ndarray, ub: np.ndarray, dot: np.ndarray, planar: np.ndarray) -> np.ndarray:
    """Whether two face directions agree within 5 degrees: with their sign for outward plane normals, without it for
    axes, and always when either face has none. ua, ub: directions broadcasting to dot's shape + (3,); planar: whether the
    pair are planes, broadcasting to dot's shape."""
    has = ~(np.isnan(ua).any(axis=-1) | np.isnan(ub).any(axis=-1))
    dot = np.nan_to_num(dot)
    return ~has | (np.where(planar, dot, np.abs(dot)) >= _COS_5DEG)


def _match_topology(topo0: dict, topo1: dict) -> tuple[np.ndarray | None, np.ndarray | None, list | None, str]:
    """Match faces, real vertices, and real edges between topo0 and topo1.

    Returns (face_map, vert_map, edge_map, reason) where:
      - face_map[f0] = f1 (0-based)
      - vert_map[v0] = v1 (0-based)
      - edge_map[e0] = (e1, reversed_bool)
    """
    nf = topo0["n_faces"]
    if topo1["n_faces"] != nf:
        return None, None, None, f"face count changed ({nf} to {topo1['n_faces']})"
    if len(topo1["edges"]) != len(topo0["edges"]):
        return None, None, None, f"edge count changed ({len(topo0['edges'])} to {len(topo1['edges'])})"
    if len(topo1["verts"]) != len(topo0["verts"]):
        return None, None, None, f"vertex count changed ({len(topo0['verts'])} to {len(topo1['verts'])})"

    # --- Step 1: Face bijection ---
    face_map = None
    diag = max(topo0["diag"], topo1["diag"], 1e-9)

    # Fast identity check (zero GProp, ~0.05 ms)
    if np.array_equal(topo0["stypes"], topo1["stypes"]):
        c0 = 0.5 * (topo0["bboxes"][:, :3] + topo0["bboxes"][:, 3:])
        c1 = 0.5 * (topo1["bboxes"][:, :3] + topo1["bboxes"][:, 3:])
        d_mm = np.linalg.norm(c1 - c0, axis=1) / diag
        f0 = _bbox_frac(c0, topo0["lo"], topo0["hi"], topo0["diag"])
        f1 = _bbox_frac(c1, topo1["lo"], topo1["hi"], topo1["diag"])
        d_fr = np.linalg.norm(f1 - f0, axis=1) / math.sqrt(3.0)
        shift = np.minimum(d_mm, d_fr)

        ok = bool((shift <= 0.15).all())
        u0, u1 = _face_dirs(topo0), _face_dirs(topo1)
        if ok:
            # Verify direction & radius & non-degenerate extent
            if not _dir_fits(u0, u1, (u0 * u1).sum(axis=1), topo0["stypes"] == int(GeomAbs_Plane)).all():
                ok = False
        if ok:
            for i in range(nf):
                ra, rb = topo0["faces"][i]["radius"], topo1["faces"][i]["radius"]
                if ra is not None and rb is not None and ra > 0.0 and rb > 0.0:
                    ratio = ra / rb
                    if ratio > 3.0 or ratio < 1.0 / 3.0:
                        ok = False
                        break
        if ok:
            # Verify topology adjacency multiset under identity
            ef0 = sorted(e["faces"] for e in topo0["edges"])
            ef1 = sorted(e["faces"] for e in topo1["edges"])
            if ef0 != ef1:
                ok = False
        if ok:
            # Margin check for every face that moved at all: no face of the same kind and direction may lie about as close
            # to its old place as its own new place does (a small move beside a twin is as ambiguous as a large one)
            moved_idx = np.flatnonzero(shift > 1e-6)
            if len(moved_idx):
                diff_mm = np.linalg.norm(c0[moved_idx, None, :] - c1[None, :, :], axis=2) / diag
                diff_fr = np.linalg.norm(f0[moved_idx, None, :] - f1[None, :, :], axis=2) / math.sqrt(3.0)
                D_all = np.minimum(diff_mm, diff_fr)
                rival = topo1["stypes"][None, :] == topo0["stypes"][moved_idx, None]
                rival[np.arange(len(moved_idx)), moved_idx] = False
                rival &= _dir_fits(u0[moved_idx, None, :], u1[None, :, :], np.nan_to_num(u0[moved_idx]) @ np.nan_to_num(u1).T,
                                   (topo0["stypes"][moved_idx] == int(GeomAbs_Plane))[:, None])
                rival &= D_all < np.maximum(1e-9, 1.5 * shift[moved_idx])[:, None]
                if rival.any():
                    ok = False
        if ok:
            face_map = np.arange(nf, dtype=np.int32)

    if face_map is None:
        # General fallback: face_match.match with exact GProp properties
        from . import face_match

        rows0 = _facematch_rows(topo0)
        rows1 = _facematch_rows(topo1)
        m = face_match.match(rows0, rows1)
        if m["lost"] or len(m["kept"]) != nf or len(set(m["kept"].values())) != nf:
            why = next(iter(m["lost"].values()))[:100] if m["lost"] else "non-bijective face match"
            return None, None, None, f"face match failed ({why})"
        face_map = np.empty(nf, dtype=np.int32)
        for fid0, fid1 in m["kept"].items():
            face_map[fid0 - 1] = fid1 - 1

    # --- Step 2: Real vertex bijection ---
    nv = len(topo0["verts"])
    vert_map = np.full(nv, -1, dtype=np.int32)
    buckets1_v: dict[tuple[int, ...], list[int]] = {}
    for v1 in topo1["verts"]:
        buckets1_v.setdefault(v1["faces"], []).append(v1["idx"])

    buckets0_v: dict[tuple[int, ...], list[int]] = {}
    for v0 in topo0["verts"]:
        key = tuple(sorted(int(face_map[f]) for f in v0["faces"]))
        buckets0_v.setdefault(key, []).append(v0["idx"])

    for key, vs0 in buckets0_v.items():
        vs1 = buckets1_v.get(key)
        if vs1 is None or len(vs1) != len(vs0):
            return None, None, None, "vertex topology changed"
        if len(vs0) == 1:
            vert_map[vs0[0]] = vs1[0]
        else:
            P0 = np.array([topo0["verts"][i]["pos"] for i in vs0])
            P1 = np.array([topo1["verts"][j]["pos"] for j in vs1])
            C = np.linalg.norm(P0[:, None, :] - P1[None, :, :], axis=2)
            r, c = csr.pairs(C)
            if _unsure(C, r, c, diag):
                return None, None, None, "ambiguous vertex match"
            for ri, ci in zip(r, c):
                vert_map[vs0[ri]] = vs1[ci]

    # --- Step 3: Real edge bijection + orientation ---
    ne = len(topo0["edges"])
    edge_map: list[tuple[int, bool] | None] = [None] * ne
    buckets1_e: dict[tuple, list[int]] = {}
    for e1 in topo1["edges"]:
        ekey = (e1["faces"], e1["closed"], frozenset((e1["v0"], e1["v1"])) if not e1["closed"] else None)
        buckets1_e.setdefault(ekey, []).append(e1["idx"])

    buckets0_e: dict[tuple, list[int]] = {}
    for e0 in topo0["edges"]:
        m_fs = tuple(sorted(int(face_map[f]) for f in e0["faces"]))
        m_vs = frozenset((int(vert_map[e0["v0"]]), int(vert_map[e0["v1"]]))) if not e0["closed"] else None
        ekey = (m_fs, e0["closed"], m_vs)
        buckets0_e.setdefault(ekey, []).append(e0["idx"])

    for ekey, es0 in buckets0_e.items():
        es1 = buckets1_e.get(ekey)
        if es1 is None or len(es1) != len(es0):
            return None, None, None, "edge topology changed"
        if len(es0) == 1:
            pairs = [(es0[0], es1[0])]
        else:
            def _emid(ei_):
                m_ = ei_["mid"]
                if m_ is None:
                    m_ = _pnt_arr(ei_["params"].Value(0.5 * (ei_["u0"] + ei_["u1"])))
                    ei_["mid"] = m_
                return m_
            M0 = np.array([_emid(topo0["edges"][i]) for i in es0])
            M1 = np.array([_emid(topo1["edges"][j]) for j in es1])
            C = np.linalg.norm(M0[:, None, :] - M1[None, :, :], axis=2)
            r, c = csr.pairs(C)
            if _unsure(C, r, c, diag):
                return None, None, None, "ambiguous edge match"
            pairs = [(es0[ri], es1[ci]) for ri, ci in zip(r, c)]

        for i0, i1 in pairs:
            e0 = topo0["edges"][i0]
            e1 = topo1["edges"][i1]
            if e0["closed"]:
                rev = False
            else:
                mv0 = int(vert_map[e0["v0"]])
                mv1 = int(vert_map[e0["v1"]])
                if mv0 == e1["v0"] and mv1 == e1["v1"]:
                    rev = False
                elif mv0 == e1["v1"] and mv1 == e1["v0"]:
                    rev = True
                else:
                    return None, None, None, "edge endpoint mismatch"
            edge_map[i0] = (i1, rev)

    return face_map, vert_map, edge_map, ""


# --- Free-form faces: all points of a face at once ---

def _knots(b, way: str):
    """(knots with their multiplicity, degree) of a B-spline curve (way "") or of a B-spline surface in U or V."""
    n = getattr(b, f"Nb{way}Knots")()
    knot, mult = getattr(b, way + "Knot"), getattr(b, way + "Multiplicity")
    return np.repeat([knot(i) for i in range(1, n + 1)], [mult(i) for i in range(1, n + 1)]), getattr(b, way + "Degree")()


def _curve_nurbs(c, a: float, b: float):
    """(knots, degree, poles (n, 4) times their weight, period or 0, first and last parameter) of a curve; None: it has no exact B-spline."""
    while isinstance(c, Geom_TrimmedCurve):
        c = c.BasisCurve()
    period = 0.0
    if isinstance(c, (Geom_Line, Geom_Conic)):
        c = GeomConvert.CurveToBSplineCurve_s(Geom_TrimmedCurve(c, a, b, True, True))
        a, b = c.FirstParameter(), c.LastParameter()
    elif isinstance(c, Geom_BSplineCurve):
        if c.IsPeriodic():
            period = c.Period()
            c = c.Copy()
            c.SetNotPeriodic()
    elif not isinstance(c, Geom_BezierCurve):
        return None
    if isinstance(c, Geom_BezierCurve):
        p = c.Degree()
        t = np.repeat([0.0, 1.0], p + 1)
    else:
        t, p = _knots(c, "")
    H = np.array([(q.X(), q.Y(), q.Z(), 1.0) for q in (c.Pole(i + 1) for i in range(c.NbPoles()))])
    if c.IsRational():
        H *= np.array([c.Weight(i + 1) for i in range(len(H))])[:, None]
    return t, p, H, period, a, b


def _nurbs(finfo: dict):
    """The face as a tensor product B-spline: ((knots, degree, period or 0, first, last parameter of the face) for u and for v, poles
    (nu, nv, 4) times their weight, sample parameters u and v, the sample points). None: it has no exact one (offset faces and others).
    Made from the knots and poles alone: GeomConvert ends the whole process on a closed B-spline face (a division by zero in 8.0)."""
    if "nurbs" in finfo:
        return finfo["nurbs"]
    out = None
    try:
        ad, s = finfo["params"], BRep_Tool.Surface_s(finfo["face"])
        while isinstance(s, Geom_RectangularTrimmedSurface):
            s = s.BasisSurface()
        u0, u1, v0, v1 = ad.FirstUParameter(), ad.LastUParameter(), ad.FirstVParameter(), ad.LastVParameter()
        U = V = P = None
        if isinstance(s, (Geom_BSplineSurface, Geom_BezierSurface)):
            pu = pv = 0.0
            if isinstance(s, Geom_BezierSurface):
                U, V = ((np.repeat([0.0, 1.0], d + 1), d) for d in (s.UDegree(), s.VDegree()))
            else:
                if s.IsUPeriodic() or s.IsVPeriodic():
                    s = s.Copy()
                    if s.IsUPeriodic():
                        pu = s.UPeriod()
                        s.SetUNotPeriodic()
                    if s.IsVPeriodic():
                        pv = s.VPeriod()
                        s.SetVNotPeriodic()
                U, V = _knots(s, "U"), _knots(s, "V")
            nu, nv = s.NbUPoles(), s.NbVPoles()
            P = np.array([(q.X(), q.Y(), q.Z(), 1.0) for q in (s.Pole(i, j) for i in range(1, nu + 1) for j in range(1, nv + 1))]).reshape(nu, nv, 4)
            if s.IsURational() or s.IsVRational():
                P *= np.array([s.Weight(i, j) for i in range(1, nu + 1) for j in range(1, nv + 1)]).reshape(nu, nv, 1)
            U, V = (*U, pu, u0, u1), (*V, pv, v0, v1)
        elif isinstance(s, Geom_SurfaceOfLinearExtrusion):
            c = _curve_nurbs(s.BasisCurve(), u0, u1)
            if c is not None:
                d = np.append(_dir_arr(s.Direction()), 0.0)
                P = np.stack([c[2] + v * d * c[2][:, 3:] for v in (v0, v1)], axis=1)
                U, V = (c[0], c[1], *c[3:]), (np.array([v0, v0, v1, v1]), 1, 0.0, v0, v1)
        elif isinstance(s, Geom_SurfaceOfRevolution):
            c = _curve_nurbs(s.BasisCurve(), v0, v1)
            if c is not None:
                loc, ax = _pnt_arr(s.Axis().Location()), _dir_arr(s.Axis().Direction())
                H, w = c[2], c[2][:, 3:]
                r = H[:, :3] - w * loc
                z = (r @ ax)[:, None] * ax
                r = r - z
                q = np.cross(ax, r)
                n = max(1, int(np.ceil((u1 - u0) / 1.6)))  # arcs of at most 92 degrees, each a rational parabola
                P = np.empty((2 * n + 1, len(H), 4))
                for i in range(2 * n + 1):
                    g, k = u0 + (u1 - u0) * i / (2 * n), 1.0 if i % 2 == 0 else math.cos((u1 - u0) / (2 * n))
                    P[i, :, :3] = k * (z + w * loc) + math.cos(g) * r + math.sin(g) * q
                    P[i, :, 3:] = k * w
                U = (np.concatenate([[0.0], np.repeat(np.arange(n + 1.0), 2), [float(n)]]), 2, 0.0, 0.0, float(n))
                V = (c[0], c[1], *c[3:])
        if P is not None:
            U, V = (_whole_turn(*way, ends) for way, ends in ((U, (P[0], P[-1])), (V, (P[:, 0], P[:, -1]))))
            su, sv = _span_samples(*U), _span_samples(*V)
            iu, (Bu,) = _basis(U, su, 0)
            iv, (Bv,) = _basis(V, sv, 0)
            H = np.einsum("ai,aijc->ajc", Bu, P[iu[:, None] + np.arange(U[1] + 1)])
            H = np.einsum("bj,abjc->abc", Bv, H[:, iv[:, None] + np.arange(V[1] + 1)])
            out = (U, V, P, su, sv, (H[..., :3] / H[..., 3:]).reshape(-1, 3))
    except Exception:  # the CAD library refuses a call: the search point by point takes this face
        out = None
    finfo["nurbs"] = out
    return out


def _whole_turn(t, p, period, a, b, ends):
    """The same with a period where the face closes on itself, and the range inside the knots where it does not."""
    lo, hi = float(t[p]), float(t[-p - 1])
    if not period and b - a > (1.0 - 1e-6) * (hi - lo) and np.abs(ends[0] - ends[1]).max() <= 1e-9 * np.ptp(ends[0], axis=0).max():
        period = hi - lo
    return (t, p, period, a, b) if period else (t, p, 0.0, max(a, lo), min(b, hi))


def _span_samples(t, p, period, a, b) -> np.ndarray:
    """Parameters from a to b that see every piece between two knots, at most about 64."""
    k = np.unique(t)
    if period:
        k = np.unique(np.concatenate([k + i * period for i in range(int((a - k[0]) // period), int((b - k[0]) // period) + 1)]))
    k = np.concatenate([[a], k[(k > a) & (k < b)], [b]])
    n = min(p + 1, max(1, 64 // (len(k) - 1))) if p > 1 else 1
    s = np.append((k[:-1, None] + np.diff(k)[:, None] * np.arange(n) / n).ravel(), k[-1])
    return s if len(s) <= 65 else s[np.linspace(0, len(s) - 1, 65).astype(int)]


def _basis(way, u: np.ndarray, der: int):
    """(first pole, [the p + 1 basis functions at each u, their first, their second derivative]) up to order der."""
    t, p, period = way[:3]
    if period:
        u = t[p] + np.mod(u - t[p], period)
    k = np.clip(np.searchsorted(t, u, side="right") - 1, p, len(t) - p - 2)
    lo = [None] + [np.stack([t[k + 1 - d + r] for r in range(d)], axis=1) for d in range(1, p + 1)]
    hi = [None] + [np.stack([t[k + 1 + r] for r in range(d)], axis=1) for d in range(1, p + 1)]
    N = [np.ones((len(u), 1))]
    for d in range(1, p + 1):
        q = N[-1] / (hi[d] - lo[d])
        a = np.zeros((len(u), d + 1))
        a[:, :-1] = (hi[d] - u[:, None]) * q
        a[:, 1:] += (u[:, None] - lo[d]) * q
        N.append(a)

    def slope(a, d):  # the derivative of functions of degree d from those of degree d - 1
        q = d * a / (hi[d] - lo[d])
        b = np.zeros((len(u), d + 1))
        b[:, :-1] = -q
        b[:, 1:] += q
        return b
    out = [N[p]]
    if der > 0:
        out.append(slope(N[p - 1], p))
    if der > 1:
        out.append(slope(slope(N[p - 2], p - 1), p) if p > 1 else np.zeros((len(u), p + 1)))
    return k - p, out


def _project_nurbs(nb, pts: np.ndarray):
    """(nearest points on the face, which of them are safe): Newton steps from the nearest sample point, inside the parameter range."""
    U, V, P, su, sv, S = nb
    mid = S.mean(axis=0)
    Sc, Q = S - mid, pts - mid
    s2 = np.einsum("ij,ij->i", Sc, Sc)
    near = np.empty(len(pts), dtype=np.int64)
    step = max(1, 2_000_000 // len(S))
    for a in range(0, len(pts), step):
        near[a:a + step] = (s2 - 2.0 * (Q[a:a + step] @ Sc.T)).argmin(axis=1)
    d_start = np.linalg.norm(S[near] - pts, axis=1)
    u, v = su[near // len(sv)].copy(), sv[near % len(sv)].copy()
    # a face that closes on itself has no end in that direction
    (u0, u1), (v0, v1) = ((-np.inf, np.inf) if w[2] and w[4] - w[3] > (1.0 - 1e-6) * w[2] else (w[3], w[4]) for w in (U, V))
    size = float(np.linalg.norm(np.ptp(S, axis=0)))
    out, ok = np.empty_like(pts), np.zeros(len(pts), dtype=bool)
    on = np.arange(len(pts))
    for _ in range(20):
        iu, Bu = _basis(U, u[on], 2)
        iv, Bv = _basis(V, v[on], 2)
        C = P[(iu[:, None] + np.arange(U[1] + 1))[:, :, None], (iv[:, None] + np.arange(V[1] + 1))[:, None, :]]
        G = [np.einsum("ni,nijc->njc", b, C) for b in Bu]
        h = {(a, b): np.einsum("nj,njc->nc", Bv[b], G[a]) for a in range(3) for b in range(3 - a)}
        w = h[0, 0][:, 3:]
        x = h[0, 0][:, :3] / w
        xu, xv = ((h[k][:, :3] - h[k][:, 3:] * x) / w for k in ((1, 0), (0, 1)))
        xuu = (h[2, 0][:, :3] - 2.0 * h[1, 0][:, 3:] * xu - h[2, 0][:, 3:] * x) / w
        xvv = (h[0, 2][:, :3] - 2.0 * h[0, 1][:, 3:] * xv - h[0, 2][:, 3:] * x) / w
        xuv = (h[1, 1][:, :3] - h[1, 0][:, 3:] * xv - h[0, 1][:, 3:] * xu - h[1, 1][:, 3:] * x) / w
        r = x - pts[on]
        dot = lambda a, b: np.einsum("ij,ij->i", a, b)
        gu, gv, guu, guv, gvv = dot(r, xu), dot(r, xv), dot(xu, xu), dot(xu, xv), dot(xv, xv)
        a, b, c = guu + dot(r, xuu), guv + dot(r, xuv), gvv + dot(r, xvv)
        bad = (a <= 0.1 * guu) | (c <= 0.1 * gvv) | (a * c - b * b <= 0.01 * guu * gvv)  # not a minimum here: the step without curvature
        a, b, c = np.where(bad, guu, a), np.where(bad, guv, b), np.where(bad, gvv, c)
        uo, vo = u[on], v[on]
        fu = ((uo <= u0) & (gu > 0)) | ((uo >= u1) & (gu < 0))  # at the end of the range and the point is beyond it
        fv = ((vo <= v0) & (gv > 0)) | ((vo >= v1) & (gv < 0))
        a, b, gu = np.where(fu, 1.0, a), np.where(fu | fv, 0.0, b), np.where(fu, 0.0, gu)
        c, gv = np.where(fv, 1.0, c), np.where(fv, 0.0, gv)
        det = a * c - b * b
        det = np.where(np.abs(det) > 1e-300, det, np.inf)
        un = np.clip(uo - (c * gu - b * gv) / det, u0, u1)
        vn = np.clip(vo - (a * gv - b * gu) / det, v0, v1)
        move = np.abs(un - uo) * np.sqrt(guu) + np.abs(vn - vo) * np.sqrt(gvv)
        end = move <= 1e-11 * size
        out[on[end]] = x[end]
        ok[on[end]] = (np.linalg.norm(r[end], axis=1) <= d_start[on[end]] * (1.0 + 1e-9) + 1e-11 * size) & np.isfinite(det[end])
        u[on], v[on] = un, vn
        on = on[~end]
        if not len(on):
            break
    return out, ok


# --- Vectorized analytic surface & curve projections ---

def _project_surface(finfo: dict, pts: np.ndarray) -> np.ndarray:
    """Project (k, 3) points onto an OCP face's underlying surface."""
    if len(pts) == 0:
        return pts
    st = finfo["stype"]
    p = finfo["params"]
    if st == GeomAbs_Plane:
        loc, nrm = p
        d = (pts - loc) @ nrm
        return pts - d[:, None] * nrm
    if st == GeomAbs_Cylinder:
        loc, ax, r = p
        v = pts - loc
        z = v @ ax
        vr = v - z[:, None] * ax
        rho = np.linalg.norm(vr, axis=1)
        safe = np.where(rho > 1e-15, r / np.where(rho > 1e-15, rho, 1.0), 0.0)
        return loc + z[:, None] * ax + safe[:, None] * vr
    if st == GeomAbs_Torus:
        loc, ax, rmaj, rmin = p
        v = pts - loc
        z = v @ ax
        vr = v - z[:, None] * ax
        rho = np.linalg.norm(vr, axis=1)
        s_rho = np.where(rho > 1e-15, rmaj / np.where(rho > 1e-15, rho, 1.0), 0.0)
        c_tube = loc + s_rho[:, None] * vr
        d = pts - c_tube
        dn = np.linalg.norm(d, axis=1)
        s_d = np.where(dn > 1e-15, rmin / np.where(dn > 1e-15, dn, 1.0), 0.0)
        return c_tube + s_d[:, None] * d
    if st == GeomAbs_Sphere:
        loc, r = p
        v = pts - loc
        vn = np.linalg.norm(v, axis=1)
        s = np.where(vn > 1e-15, r / np.where(vn > 1e-15, vn, 1.0), 0.0)
        return loc + s[:, None] * v
    if st == GeomAbs_Cone:
        loc, ax, r0, ang = p
        v = pts - loc
        z = v @ ax
        vr = v - z[:, None] * ax
        rho = np.linalg.norm(vr, axis=1)
        sa = math.sin(ang)
        ca = math.cos(ang)
        s = (rho - r0) * sa + z * ca
        rho_p = r0 + s * sa
        if sa != 0.0:
            neg = rho_p < 0.0
            if neg.any():
                s = np.where(neg, -r0 / sa, s)
                rho_p = np.maximum(rho_p, 0.0)
        z_p = s * ca
        unit_r = np.where(rho[:, None] > 1e-15, vr / np.where(rho[:, None] > 1e-15, rho[:, None], 1.0), 0.0)
        return loc + z_p[:, None] * ax + rho_p[:, None] * unit_r

    # BSpline / Bezier / Revolution / Extrusion: all points at once, and those that did not come to rest one by one
    nb = _nurbs(finfo) if len(pts) > 24 else None  # below that the search is as fast
    if nb is not None:
        out, ok = _project_nurbs(nb, pts)
        if not ok.all():
            out[~ok] = _search_surface(p, pts[~ok])
        return out
    return _search_surface(p, pts)


def _search_surface(sad, pts: np.ndarray) -> np.ndarray:
    """The nearest points on any surface by the CAD library's own search, one after the other (0.1 to 0.3 ms each)."""
    u0, u1 = sad.FirstUParameter(), sad.LastUParameter()
    v0, v1 = sad.FirstVParameter(), sad.LastVParameter()
    ext = Extrema_ExtPS()
    ext.Initialize(sad, u0, u1, v0, v1, 1e-7, 1e-7)
    out = np.empty_like(pts)
    for k in range(len(pts)):
        q = pts[k]
        ext.Perform(gp_Pnt(float(q[0]), float(q[1]), float(q[2])))
        if ext.IsDone() and ext.NbExt() > 0:
            best_i = min(range(1, ext.NbExt() + 1), key=ext.SquareDistance)
            pp = ext.Point(best_i).Value()
            out[k] = (pp.X(), pp.Y(), pp.Z())
        else:
            out[k] = q
    return out


def _project_surface_inplace(finfo: dict, X: np.ndarray, idx: np.ndarray) -> None:
    """In-place surface projection on X[idx], using parallel C++ for large analytic sets."""
    n_idx = len(idx)
    if n_idx == 0:
        return
    if n_idx >= 32 and _KERN.NATIVE_AVAILABLE:
        st = finfo["stype"]
        p = finfo["params"]
        if st == GeomAbs_Plane:
            loc, nrm = p
            pa = np.array([loc[0], loc[1], loc[2], nrm[0], nrm[1], nrm[2]], dtype=np.float64)
            _KERN.project_surf_batch(X, idx, 0, pa)
            return
        if st == GeomAbs_Cylinder:
            loc, ax, r = p
            pa = np.array([loc[0], loc[1], loc[2], ax[0], ax[1], ax[2], r], dtype=np.float64)
            _KERN.project_surf_batch(X, idx, 1, pa)
            return
        if st == GeomAbs_Sphere:
            loc, r = p
            pa = np.array([loc[0], loc[1], loc[2], r], dtype=np.float64)
            _KERN.project_surf_batch(X, idx, 2, pa)
            return
        if st == GeomAbs_Cone:
            loc, ax, r0, ang = p
            pa = np.array([loc[0], loc[1], loc[2], ax[0], ax[1], ax[2], r0, math.cos(ang), math.sin(ang)], dtype=np.float64)
            _KERN.project_surf_batch(X, idx, 3, pa)
            return
        if st == GeomAbs_Torus:
            loc, ax, rmaj, rmin = p
            pa = np.array([loc[0], loc[1], loc[2], ax[0], ax[1], ax[2], rmaj, rmin], dtype=np.float64)
            _KERN.project_surf_batch(X, idx, 4, pa)
            return
    X[idx] = _project_surface(finfo, X[idx])


def _project_circle_inplace(einfo: dict, X: np.ndarray, idx: np.ndarray) -> None:
    if len(idx) >= 32 and _KERN.NATIVE_AVAILABLE:
        cen, ax, _xd, _yd, r, _u0, _u1 = einfo["params"]
        pa = np.array([cen[0], cen[1], cen[2], ax[0], ax[1], ax[2], r], dtype=np.float64)
        _KERN.project_surf_batch(X, idx, 5, pa)
        return
    X[idx] = _project_circle(einfo, X[idx])


def _surface_dist_sample(finfo: dict, pts: np.ndarray) -> float:
    proj = _project_surface(finfo, pts)
    return float(np.linalg.norm(proj - pts, axis=1).max()) if len(pts) else 0.0


def _project_circle(einfo: dict, pts: np.ndarray) -> np.ndarray:
    """Vectorized analytic projection onto a 3D circle."""
    cen, ax, _xd, _yd, r, _u0, _u1 = einfo["params"]
    v = pts - cen
    vr = v - (v @ ax)[:, None] * ax
    rho = np.linalg.norm(vr, axis=1)
    s = np.where(rho > 1e-15, r / np.where(rho > 1e-15, rho, 1.0), 0.0)
    return cen + s[:, None] * vr


def _project_curve_param(einfo: dict, pts: np.ndarray) -> np.ndarray:
    """Compute normalized parameter t in [0, 1] of points along a curve (anchor init)."""
    ct = einfo["ctype"]
    if ct == GeomAbs_Line:
        p0, p1 = einfo["params"]
        d = p1 - p0
        l2 = float(np.dot(d, d))
        if l2 < 1e-24:
            return np.zeros(len(pts), dtype=np.float64)
        return np.clip(((pts - p0) @ d) / l2, 0.0, 1.0)
    if ct == GeomAbs_Circle:
        cen, _ax, xd, yd, _r, u0, u1 = einfo["params"]
        v = pts - cen
        ang = np.arctan2(v @ yd, v @ xd)
        # Unwrap each angle into [u0 - tol, u1 + tol]
        two_pi = 2.0 * math.pi
        span = u1 - u0
        u = u0 + np.mod(ang - u0, two_pi)
        # Handle tiny numerical undershoot near u0 (wrapped to u0 + 2*pi)
        wrap_back = (u - u1) > (two_pi - span) * 0.5
        u = np.where(wrap_back, u - two_pi, u)
        return np.clip((u - u0) / max(span, 1e-15), 0.0, 1.0)

    ad = einfo["params"]
    u0, u1 = einfo["u0"], einfo["u1"]
    span = max(u1 - u0, 1e-15)
    t = np.empty(len(pts), dtype=np.float64)
    ext = Extrema_ExtPC()
    ext.Initialize(ad, u0, u1, 1e-7)
    for k in range(len(pts)):
        q = pts[k]
        ext.Perform(gp_Pnt(float(q[0]), float(q[1]), float(q[2])))
        if ext.IsDone() and ext.NbExt() > 0:
            best_i = min(range(1, ext.NbExt() + 1), key=ext.SquareDistance)
            u = ext.Point(best_i).Parameter()
        else:
            # Fallback to closer endpoint
            d0 = np.linalg.norm(q - einfo["p0"])
            d1 = np.linalg.norm(q - einfo["p1"])
            u = u0 if d0 <= d1 else u1
        t[k] = min(1.0, max(0.0, (u - u0) / span))
    return t


def _eval_open_edge(einfo: dict, t: np.ndarray, rev: bool) -> np.ndarray:
    """Evaluate points on an open edge at normalized parameters t in [0, 1]."""
    te = (1.0 - t) if rev else t
    ct = einfo["ctype"]
    if ct == GeomAbs_Line:
        p0, p1 = einfo["params"]
        return p0 + te[:, None] * (p1 - p0)
    if ct == GeomAbs_Circle:
        cen, _ax, xd, yd, r, u0, u1 = einfo["params"]
        u = u0 + te * (u1 - u0)
        return cen + (r * np.cos(u))[:, None] * xd + (r * np.sin(u))[:, None] * yd
    ad = einfo["params"]
    u0, u1 = einfo["u0"], einfo["u1"]
    span = u1 - u0
    out = np.empty((len(te), 3), dtype=np.float64)
    for k in range(len(te)):
        pp = ad.Value(float(u0 + te[k] * span))
        out[k] = (pp.X(), pp.Y(), pp.Z())
    return out


def _eval_closed_circle(e0: dict, e1: dict, r_hat: np.ndarray) -> np.ndarray:
    """Map points on a closed full circle using seam-independent 3D unit radial vectors."""
    _c0, ax0, _x0, _y0, _r0, _u00, _u01 = e0["params"]
    c1, ax1, _x1, _y1, r1, _u10, _u11 = e1["params"]
    # Align axis sign so dot(ax0, ax1) >= 0
    dot = float(np.dot(ax0, ax1))
    if dot < 0.0:
        ax1 = -ax1
        dot = -dot
    if dot > 1.0 - 1e-12:
        rv = r_hat
    else:
        # Rodrigues rotation taking ax0 -> ax1
        k = np.cross(ax0, ax1)
        kn = float(np.linalg.norm(k))
        if kn > 1e-12:
            k /= kn
            ang = math.acos(min(1.0, max(-1.0, dot)))
            ca, sa = math.cos(ang), math.sin(ang)
            rv = r_hat * ca + np.cross(k, r_hat) * sa + np.outer(r_hat @ k, k) * (1.0 - ca)
        else:
            rv = r_hat
    # Re-orthogonalize against ax1 for machine precision
    rv = rv - (rv @ ax1)[:, None] * ax1
    rvn = np.linalg.norm(rv, axis=1)
    rv = rv / np.where(rvn > 1e-15, rvn, 1.0)[:, None]
    return c1 + r1 * rv


def _same_surface_shifted(f0: dict, f1: dict, shift: np.ndarray, tol: float = 1e-10) -> bool:
    """True when analytic surface f1 equals f0 rigidly translated by `shift`."""
    st = f0["stype"]
    if st != f1["stype"] or st not in _ANALYTIC_SURFS:
        return False
    p0, p1 = f0["params"], f1["params"]
    if st == GeomAbs_Plane:
        loc0, n0 = p0
        loc1, n1 = p1
        if abs(float(np.dot(n0, n1))) < 1.0 - 1e-12:
            return False
        return abs(float(np.dot(loc1 - (loc0 + shift), n0))) <= tol
    if st == GeomAbs_Cylinder:
        loc0, a0, r0 = p0
        loc1, a1, r1 = p1
        if abs(r1 - r0) > tol or abs(float(np.dot(a0, a1))) < 1.0 - 1e-12:
            return False
        d = loc1 - (loc0 + shift)
        return float(np.linalg.norm(d - float(np.dot(d, a0)) * a0)) <= tol
    if st == GeomAbs_Torus:
        loc0, a0, R0, r0 = p0
        loc1, a1, R1, r1 = p1
        return (
            abs(R1 - R0) <= tol
            and abs(r1 - r0) <= tol
            and abs(float(np.dot(a0, a1))) >= 1.0 - 1e-12
            and float(np.linalg.norm(loc1 - (loc0 + shift))) <= tol
        )
    if st == GeomAbs_Sphere:
        loc0, r0 = p0
        loc1, r1 = p1
        return abs(r1 - r0) <= tol and float(np.linalg.norm(loc1 - (loc0 + shift))) <= tol
    if st == GeomAbs_Cone:
        loc0, a0, r0, ang0 = p0
        loc1, a1, r1, ang1 = p1
        return (
            abs(r1 - r0) <= tol
            and abs(ang1 - ang0) <= tol
            and abs(float(np.dot(a0, a1))) >= 1.0 - 1e-12
            and float(np.linalg.norm(loc1 - (loc0 + shift))) <= tol
        )
    return False


def _edge_rigid_shift(e0: dict, e1: dict, rev: bool, topo0: dict, topo1: dict, face_map: np.ndarray) -> np.ndarray | None:
    """If open general edge e1 is an exact rigid translation of e0 (both incident analytic faces shifted identically), return shift."""
    if rev or e0["closed"] or e1["closed"] or e0["ctype"] != e1["ctype"]:
        return None
    p0_0, p1_0 = e0.get("p0"), e0.get("p1")
    p0_1, p1_1 = e1.get("p0"), e1.get("p1")
    if p0_0 is None or p0_1 is None:
        return None
    d0 = p0_1 - p0_0
    if float(np.linalg.norm((p1_1 - p1_0) - d0)) > 1e-10:
        return None
    fs0 = e0["faces"]
    if len(fs0) < 2:
        return None
    for fi in fs0:
        if not _same_surface_shifted(topo0["faces"][fi], topo1["faces"][int(face_map[fi])], d0):
            return None
    return d0


# --- Fast sparse Laplacian assembly & solvers ---

def _build_3d_laplacian_edges(X0: np.ndarray, e0: np.ndarray, e1: np.ndarray, mult: np.ndarray, free_nodes: np.ndarray, bc_nodes: np.ndarray):
    """The 3D corner-node Laplacian blocks (L_II, L_IB) of the free corners and the inverse diagonal of L_II, from the mesh's unique
    edge table (one mid-side node per edge): w_ij = (number of tets on the edge) / L_ij."""
    n = len(X0)
    n_free = len(free_nodes)
    n_bc = len(bc_nodes)
    if n_free == 0:
        return None, None, None
    free_id = np.full(n, -1, dtype=np.int32)
    free_id[free_nodes] = np.arange(n_free, dtype=np.int32)
    fu = free_id[e0]
    fv = free_id[e1]
    m_u = fu >= 0
    m_v = fv >= 0
    keep = np.flatnonzero(m_u | m_v)
    u, v, fu, fv, m_u, m_v = e0[keep], e1[keep], fu[keep], fv[keep], m_u[keep], m_v[keep]
    diff = X0[u] - X0[v]
    w = mult[keep] / np.maximum(np.sqrt(np.einsum("ij,ij->i", diff, diff)), 1e-12)
    diag = np.bincount(fu[m_u], weights=w[m_u], minlength=n_free) + np.bincount(fv[m_v], weights=w[m_v], minlength=n_free)
    m_ff = m_u & m_v
    m_fb = m_u & ~m_v
    m_bf = ~m_u & m_v
    ar = np.arange(n_free, dtype=np.int32)
    wff = -w[m_ff]
    L_II = csr.from_coo(np.concatenate((wff, wff, diag)), np.concatenate((fu[m_ff], fv[m_ff], ar)), np.concatenate((fv[m_ff], fu[m_ff], ar)), (n_free, n_free))
    bc_id = np.full(n, -1, dtype=np.int32)
    bc_id[bc_nodes] = np.arange(n_bc, dtype=np.int32)
    L_IB = csr.from_coo(np.concatenate((-w[m_fb], -w[m_bf])), np.concatenate((fu[m_fb], fv[m_bf])), np.concatenate((bc_id[v[m_fb]], bc_id[u[m_bf]])), (n_free, n_bc))
    return L_II, L_IB, 1.0 / np.maximum(diag, 1e-18)


_EXACT_DENSE = int(_os.environ.get("FM_MOVE_EXACT_DENSE", "1000"))  # rows up to which _Exact keeps the inverse (8 MB at 1000)


class _Exact:
    """Solves with a symmetric positive definite block to rounding. It is also the way out when the Jacobi iteration of a face does not
    get there, so it must not be that iteration again: up to _EXACT_DENSE rows it keeps the inverse from a Cholesky factor (made once,
    LinAlgError when the block is not positive definite), above that it runs SSOR-preconditioned CG to 1e-10. `iters` and `converged`
    say how the last solve went, and a solve that stops short says so on stderr."""
    def __init__(self, A):
        self.A, self.inv, self.M, self.iters, self.converged = A, 1.0 / np.maximum(A.diagonal(), 1e-18), None, 0, True
        n = A.shape[0]
        if n <= _EXACT_DENSE:
            D = np.zeros((n, n)); D[np.repeat(np.arange(n), np.diff(A.indptr)), A.indices] = A.data
            ci = np.linalg.inv(np.linalg.cholesky(D)); self.M = ci.T @ ci

    def solve(self, B):
        if self.M is not None: return self.M @ B
        cap = 20 * len(B) + 100
        if _KERN.NATIVE_AVAILABLE:
            X, it = _KERN.pcg3_ssor_csr(self.A, B, self.inv, None, tol=1e-10, max_iter=cap)
        else:
            X, it = _pcg_3col(self.A, B, self.inv, X0=np.zeros_like(B), tol=1e-10, max_iter=cap)
        self.iters, self.converged = int(it), int(it) < cap
        if not self.converged:
            print(f"[fastmesh.move] a block of {len(B)} rows did not solve in {cap} iterations; the move keeps the last iterate", file=sys.stderr, flush=True)
        return X


def _pcg_3col(
    A: csr.Csr,
    B: np.ndarray,
    inv_diag: np.ndarray,
    X0: np.ndarray | None = None,
    tol: float = 1e-4,
    max_iter: int = 250,
) -> tuple[np.ndarray, int]:
    """Simultaneous 3-column Jacobi-preconditioned Conjugate Gradient for SPD A @ X = B."""
    X = np.zeros_like(B) if X0 is None else X0.copy()
    R = B - A @ X
    b_norm = np.linalg.norm(B, axis=0)
    # Guard zero columns
    thresh = np.maximum(tol * b_norm, 1e-13)
    r_norm = np.linalg.norm(R, axis=0)
    if (r_norm <= thresh).all():
        return X, 0

    Z = inv_diag[:, None] * R
    P = Z.copy()
    rz = np.einsum("ij,ij->j", R, Z)

    for it in range(1, max_iter + 1):
        AP = A @ P
        pAp = np.einsum("ij,ij->j", P, AP)
        active = (r_norm > thresh) & (pAp > 1e-30)
        if not active.any():
            return X, it - 1
        alpha = np.where(active, rz / np.where(active, pAp, 1.0), 0.0)
        X += P * alpha[None, :]
        R -= AP * alpha[None, :]
        r_norm = np.linalg.norm(R, axis=0)
        if (r_norm <= thresh).all():
            return X, it
        Z = inv_diag[:, None] * R
        rz_new = np.einsum("ij,ij->j", R, Z)
        beta = np.where(active & (rz > 1e-30), rz_new / np.where(rz > 1e-30, rz, 1.0), 0.0)
        P = Z + P * beta[None, :]
        rz = rz_new

    return X, max_iter


def _solve_3d_harmonic(prep: dict, D_bc: np.ndarray) -> tuple[np.ndarray, int]:
    """Solve L_II @ D_I = -L_IB @ D_bc using an exact solve (small) or warm-started PCG (large)."""
    n_free = len(prep["free_nodes"])
    if n_free == 0:
        return np.empty((0, 3), dtype=np.float64), 0

    # Constant boundary displacement fast path
    ptp = D_bc.max(axis=0) - D_bc.min(axis=0)
    if float(ptp.max()) < 1e-12:
        return np.broadcast_to(D_bc[0], (n_free, 3)).copy(), 0

    rhs = -(prep["L_IB"] @ D_bc)

    if n_free <= _LU3D_MAX:
        _t = time.perf_counter()
        lu = prep["lu_3d"]
        if lu is None:
            lu = _Exact(prep["L_II"])
            prep["lu_3d"] = lu
            _dbg["lu3d_factor_ms"] = round((time.perf_counter() - _t) * 1e3, 2)
        _t = time.perf_counter()
        out = lu.solve(rhs)
        _dbg["lu3d_solve_ms"] = round((time.perf_counter() - _t) * 1e3, 2)
        return out, 0

    # Build initial guess via affine fit + previous solved displacement subspace
    X_init = None
    basis = prep["warm_basis"]  # list of (D_bc_k (n_bc, 3), D_I_k (n_free, 3))
    # 1. Always try affine fit [P_bc, 1] @ W ≈ D_bc
    W_aff = prep["aff_btb_inv"] @ (prep["aff_B"].T @ D_bc)  # (4, 3) via 4x4 normal-eq inverse (zero (4, n_bc) matrix!)
    res_aff = D_bc - prep["aff_B"] @ W_aff
    X_aff = prep["aff_I"] @ W_aff
    if len(basis) == 0:
        X_init = X_aff
    else:
        # Project residual boundary displacement onto previous solved harmonic basis
        # Each basis entry is already an exact/converged harmonic pair (B_k, I_k)
        # Solve small scalar least squares per coordinate axis
        X_init = X_aff.copy()
        rem_B = res_aff
        for c in range(3):
            cols_B = [b_k[:, c] for b_k, _ in basis if float(b_k[:, c] @ b_k[:, c]) > 1e-24]
            if not cols_B:
                continue
            cols_I = [i_k[:, c] for b_k, i_k in basis if float(b_k[:, c] @ b_k[:, c]) > 1e-24]
            if len(cols_B) == 1:
                b0 = cols_B[0]
                ck = float(b0 @ rem_B[:, c]) / float(b0 @ b0)
                X_init[:, c] += ck * cols_I[0]
            else:
                M = np.column_stack(cols_B)
                MtM = M.T @ M
                Mtr = M.T @ rem_B[:, c]
                try:
                    coef = np.linalg.solve(MtM + 1e-18 * np.eye(len(cols_B)), Mtr)
                except np.linalg.LinAlgError:
                    coef, _, _, _ = np.linalg.lstsq(M, rem_B[:, c], rcond=None)
                for ck, ik in zip(coef, cols_I):
                    X_init[:, c] += ck * ik

    D_I, iters = _pcg_3d_solve(prep["L_II"], rhs, prep["inv_diag_3d"], X_init, tol=1.5e-3, max_iter=300)
    _dbg["pcg_iters"] = iters

    # Record non-affine component into warm-start basis (up to 4 vectors)
    if iters > 2 and len(basis) < 4:
        basis.append((res_aff.copy(), (D_I - X_aff).copy()))
    return D_I, iters


def _pcg_3d_solve(L_II, rhs, inv_diag, X_init, tol=1e-4, max_iter=300):
    if _KERN.NATIVE_AVAILABLE:
        return _KERN.pcg3_csr(L_II, rhs, inv_diag, X_init, tol=tol, max_iter=max_iter)
    return _pcg_3col(L_II, rhs, inv_diag, X0=X_init, tol=tol, max_iter=max_iter)


def _build_2d_face_laplacian(
    X0: np.ndarray,
    tris_f: np.ndarray,
    int_nodes: np.ndarray,
    bnd_nodes: np.ndarray,
    n_total: int,
) -> dict:
    """Build sparse 2D triangle graph Laplacian blocks (L_ff, L_fb) with 1/L edge weights."""
    n_int = len(int_nodes)
    n_bnd = len(bnd_nodes)
    int_id = np.full(n_total, -1, dtype=np.int32)
    int_id[int_nodes] = np.arange(n_int, dtype=np.int32)
    bnd_id = np.full(n_total, -1, dtype=np.int32)
    bnd_id[bnd_nodes] = np.arange(n_bnd, dtype=np.int32)

    u = np.concatenate((tris_f[:, 0], tris_f[:, 1], tris_f[:, 2]))
    v = np.concatenate((tris_f[:, 1], tris_f[:, 2], tris_f[:, 0]))
    iu = int_id[u]
    iv = int_id[v]
    keep = (iu >= 0) | (iv >= 0)
    u, v, iu, iv = u[keep], v[keep], iu[keep], iv[keep]

    diff = X0[u] - X0[v]
    w = 1.0 / np.maximum(np.sqrt(np.einsum("ij,ij->i", diff, diff)), 1e-12)

    mu = iu >= 0
    mv = iv >= 0
    diag = np.bincount(iu[mu], weights=w[mu], minlength=n_int) + np.bincount(iv[mv], weights=w[mv], minlength=n_int)

    m_ff = mu & mv
    m_fb = mu & ~mv
    m_bf = ~mu & mv

    ff_r = np.concatenate((iu[m_ff], iv[m_ff], np.arange(n_int, dtype=np.int32)))
    ff_c = np.concatenate((iv[m_ff], iu[m_ff], np.arange(n_int, dtype=np.int32)))
    ff_v = np.concatenate((-w[m_ff], -w[m_ff], diag))
    L_ff = csr.from_coo(ff_v, ff_r, ff_c, (n_int, n_int))

    fb_r = np.concatenate((iu[m_fb], iv[m_bf]))
    fb_c = np.concatenate((bnd_id[v[m_fb]], bnd_id[u[m_bf]]))
    fb_v = np.concatenate((-w[m_fb], -w[m_bf]))
    L_fb = csr.from_coo(fb_v, fb_r, fb_c, (n_int, n_bnd))

    return {
        "int_nodes": int_nodes,
        "bnd_nodes": bnd_nodes,
        "L_ff": L_ff,
        "L_fb": L_fb,
        "lu": None,  # its _Exact solver, made ONLY if this face ever gets non-uniform boundary displacement
    }


_LU3D_MAX = int(_os.environ.get("FM_MOVE_LU3D_MAX", "400"))
_dbg: dict = {}


_PAR = _os.environ.get("FM_MOVE_PAR", "1") != "0"  # round 5: preparation sections and face solves on a small thread pool (numpy and the native library release the GIL)
_PAR_MIN_NODES = int(_os.environ.get("FM_MOVE_PAR_MIN", "40000"))
_POOL = None
# The 2D face jobs of one move run on _pool() threads; OCP surface queries are not safe to run side by side, so they take turns.
_PROJ_LOCK = threading.Lock()


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="fm-move")
    return _POOL


def _affine_fit_full(P: np.ndarray, D: np.ndarray):
    """(centre, W (3, 3), d0, exact_bool, res_bnd) for best affine map D ≈ (P - centre) @ W + d0."""
    c = P.mean(axis=0)
    Q = P - c
    d0 = D.mean(axis=0)
    E = D - d0
    W = np.linalg.pinv(Q.T @ Q, rcond=1e-10, hermitian=True) @ (Q.T @ E)
    r = E - Q @ W
    exact = float(np.abs(r).max()) <= 1e-7 * max(float(np.abs(D).max()), 1e-30)
    return c, W, d0, exact, r


def _prepare_anchor(anchor: dict) -> dict:
    """Lazily classify boundary nodes and assemble cached 2D & 3D Laplacians (once per anchor)."""
    if anchor["_prep"] is not None:
        return anchor["_prep"]
    t0 = time.perf_counter()
    X0 = anchor["X"]
    conn = anchor["conn"]
    fn = anchor["fn"]
    size_mm = anchor["size_mm"]
    n = len(X0)
    c4 = conn[:, :4]

    _pm = [("start", t0)]
    topo0 = _extract_ocp(anchor["shape"])
    nf = topo0["n_faces"]

    _pm.append(("s1", time.perf_counter()))
    # --- 1. Normalize fn arrays & verify mapping to OCP face indices 0..nf-1 ---
    raw_fn: dict[int, np.ndarray] = {}
    for k, v in fn.items():
        if isinstance(v, np.ndarray):
            arr = v.astype(np.int32, copy=False).ravel()
        else:
            arr = np.fromiter(v, dtype=np.int32, count=len(v))
        raw_fn[int(k)] = arr

    face_nodes: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(nf)]
    direct_ok = len(raw_fn) == nf and all(1 <= k <= nf for k in raw_fn)
    if direct_ok:
        tol_map = max(1e-2, 0.05 * size_mm)
        for fid, arr in raw_fn.items():
            if len(arr) == 0:
                continue
            smp = arr[[0, len(arr) // 2, -1]]
            if _surface_dist_sample(topo0["faces"][fid - 1], X0[smp]) > tol_map:
                direct_ok = False
                break
    if direct_ok:
        for fid, arr in raw_fn.items():
            face_nodes[fid - 1] = arr
    else:
        # Automatic geometric fallback: match each fn entry to its closest OCP face
        used_f = set()
        for fid, arr in raw_fn.items():
            if len(arr) == 0:
                continue
            smp = arr[[0, len(arr) // 2, -1]]
            best_fi = min(
                (fi for fi in range(nf) if fi not in used_f),
                key=lambda fi: _surface_dist_sample(topo0["faces"][fi], X0[smp]),
            )
            used_f.add(best_fi)
            face_nodes[best_fi] = arr

    _pm.append(("s2", time.perf_counter()))
    # --- 2. Corner mask & midside->(c0, c1) table ---
    ep_anc = anchor.get("edge_pairs")
    n4_anc = anchor.get("n4")
    has_ep = (ep_anc is not None and n4_anc is not None and (int(n4_anc) + len(ep_anc)) == n)
    if has_ep:
        is_corner = np.zeros(n, dtype=bool)
        is_corner[:int(n4_anc)] = True
    else:
        is_corner = np.zeros(n, dtype=bool)
        is_corner[c4.ravel()] = True

    def _mid_table():
        if has_ep:
            if _KERN.NATIVE_AVAILABLE:
                empty32 = np.empty(0, dtype=np.int32)
                return empty32, empty32, empty32
            return np.arange(int(n4_anc), n, dtype=np.int32), ep_anc[:, 0].astype(np.int32), ep_anc[:, 1].astype(np.int32)
        mid_c0 = np.full(n, -1, dtype=np.int32)
        mid_c1 = np.full(n, -1, dtype=np.int32)
        for i, j, k in MID_EDGES:
            mk = conn[:, k]
            mid_c0[mk] = conn[:, i]
            mid_c1[mk] = conn[:, j]
        mn = np.flatnonzero(mid_c0 >= 0).astype(np.int32)
        return mn, mid_c0[mn], mid_c1[mn]

    par = _PAR and n >= _PAR_MIN_NODES
    if not par:
        mid_nodes, mid_e0, mid_e1 = _mid_table()

    _pm.append(("s3", time.perf_counter()))
    # --- 3. Vectorized per-node face incidence (deduplicated per face) ---
    face_cnt = np.zeros(n, dtype=np.int16)
    first_face = np.full(n, -1, dtype=np.int32)
    second_face = np.full(n, -1, dtype=np.int32)
    dedup_face_nodes: list[np.ndarray] = []
    for fi, arr in enumerate(face_nodes):
        if len(arr):
            if len(arr) > 1 and not (arr[1:] > arr[:-1]).all():  # mostly sorted and unique already
                arr = np.unique(arr)
            c = face_cnt[arr]
            first_face[arr[c == 0]] = fi
            second_face[arr[c == 1]] = fi
            face_cnt[arr] = c + 1
        dedup_face_nodes.append(arr)
    face_nodes = dedup_face_nodes
    is_bnd_corner = is_corner & (face_cnt > 0)

    def _vol():  # section 7 (and the mid-side table when it runs on the pool)
        mn, m0, m1 = _mid_table() if par else (mid_nodes, mid_e0, mid_e1)
        free_nodes = np.flatnonzero(is_corner & (face_cnt == 0)).astype(np.int32)
        bc_nodes = np.flatnonzero(is_bnd_corner).astype(np.int32)
        if has_ep and _KERN.NATIVE_AVAILABLE and len(free_nodes):
            n4_v = int(n4_anc)
            free_id = np.full(n4_v, -1, dtype=np.int32)
            free_id[free_nodes] = np.arange(len(free_nodes), dtype=np.int32)
            bc_id = np.full(n4_v, -1, dtype=np.int32)
            bc_id[bc_nodes] = np.arange(len(bc_nodes), dtype=np.int32)
            L_II, L_IB, inv_diag_3d = _KERN.build_lap3d_csr(X0, ep_anc, conn, n4_v, free_id, bc_id, len(free_nodes), len(bc_nodes))
        else:
            mult = np.bincount(conn[:, 4:].ravel(), minlength=n)[mn].astype(np.float64)
            L_II, L_IB, inv_diag_3d = _build_3d_laplacian_edges(X0, m0, m1, mult, free_nodes, bc_nodes)
        aff_B = None
        aff_I = None
        aff_btb_inv = None
        if len(free_nodes) > _LU3D_MAX and len(bc_nodes) >= 4:
            aff_B = np.column_stack((X0[bc_nodes], np.ones(len(bc_nodes), dtype=np.float64)))
            aff_I = np.column_stack((X0[free_nodes], np.ones(len(free_nodes), dtype=np.float64)))
            BtB = aff_B.T @ aff_B
            try:
                aff_btb_inv = np.linalg.inv(BtB + 1e-12 * np.eye(4))
            except np.linalg.LinAlgError:
                aff_btb_inv = np.linalg.pinv(BtB)
        return mn, m0, m1, free_nodes, bc_nodes, L_II, L_IB, inv_diag_3d, aff_B, aff_I, aff_btb_inv

    def _q0(curved_tets):  # section 8
        qual0 = anchor.get("qual0")
        if qual0 is not None and len(qual0) == len(conn):
            return np.asarray(qual0)
        if _KERN.NATIVE_AVAILABLE:
            return _KERN.inverted_and_quality(X0, conn)[1]
        return _check_mesh_fast(X0, conn, curved_tets=curved_tets)[2]

    fut_vol = _pool().submit(_vol) if par else None

    _pm.append(("s4", time.perf_counter()))
    # --- 4. Classify 0D vertices, 1D edge corners, and 2D face interior corners ---
    # Index real edges by sorted face-pair tuple
    edges_by_fp: dict[tuple[int, int], list[int]] = {}
    for e in topo0["edges"]:
        fs = e["faces"]
        if len(fs) == 2:
            edges_by_fp.setdefault((fs[0], fs[1]), []).append(e["idx"])
        else:
            for a in range(len(fs)):
                for b in range(a + 1, len(fs)):
                    edges_by_fp.setdefault((fs[a], fs[b]), []).append(e["idx"])

    rv_pos = np.array([v["pos"] for v in topo0["verts"]], dtype=np.float64) if topo0["verts"] else np.empty((0, 3))
    rv_fsets = [set(v["faces"]) for v in topo0["verts"]]

    def _by_face_pair(nodes):
        """(face A, face B, their nodes) for nodes with two faces."""
        fp_key = first_face[nodes].astype(np.int64) * nf + second_face[nodes].astype(np.int64)
        order = np.argsort(fp_key)
        nodes, fp_key = nodes[order], fp_key[order]
        cuts = np.flatnonzero(np.diff(fp_key)) + 1
        for s_i, e_i in zip(np.concatenate(([0], cuts)), np.concatenate((cuts, [len(nodes)]))):
            yield (*divmod(int(fp_key[s_i]), nf), nodes[s_i:e_i])

    def _nearest_edges(grp, cand_es):
        """[(edge, its nodes)]: each node of grp goes to the closest candidate edge."""
        if len(cand_es) == 1:
            return [(cand_es[0], grp)]
        P_g = X0[grp]
        dists = np.empty((len(grp), len(cand_es)), dtype=np.float64)
        for ci, eidx in enumerate(cand_es):
            einfo = topo0["edges"][eidx]
            q_tmp = _project_circle(einfo, P_g) if einfo["closed"] else _eval_open_edge(einfo, _project_curve_param(einfo, P_g), False)
            dists[:, ci] = np.linalg.norm(P_g - q_tmp, axis=1)
        best_e = dists.argmin(axis=1)
        return [(eidx, grp[best_e == ci]) for ci, eidx in enumerate(cand_es) if (best_e == ci).any()]

    vert_node_ids: list[int] = []
    vert_rv_ids: list[int] = []

    # Nodes with >= 3 incident faces -> 0D vertices
    v_cand = np.flatnonzero(is_corner & (face_cnt >= 3))
    if len(v_cand) and len(rv_pos):
        d_mat = np.linalg.norm(X0[v_cand, None, :] - rv_pos[None, :, :], axis=2)
        nearest_rv = d_mat.argmin(axis=1)
        for ni, rvi in zip(v_cand.tolist(), nearest_rv.tolist()):
            vert_node_ids.append(ni)
            vert_rv_ids.append(rvi)

    # Nodes with == 2 incident faces -> 1D edges (or rare 2-face cusp vertices)
    e2_corners = np.flatnonzero(is_corner & (face_cnt == 2))
    edge_corner_groups: list[dict] = []  # {"eidx", "nodes", "t" or "r_hat", "closed_circle"}

    if len(e2_corners):
        v_tol = max(1e-5, 1e-4 * size_mm)

        for fA, fB, grp in _by_face_pair(e2_corners):
            # Check if any node in grp coincides with a real vertex touching {fA, fB}
            cand_rvs = [vi for vi, fs in enumerate(rv_fsets) if fA in fs and fB in fs]
            if cand_rvs:
                P_g = X0[grp]
                V_c = rv_pos[cand_rvs]
                dv = np.linalg.norm(P_g[:, None, :] - V_c[None, :, :], axis=2)
                min_d = dv.min(axis=1)
                is_v = min_d <= v_tol
                if is_v.any():
                    best_c = dv[is_v].argmin(axis=1)
                    for ni, ci in zip(grp[is_v].tolist(), best_c.tolist()):
                        vert_node_ids.append(ni)
                        vert_rv_ids.append(cand_rvs[ci])
                    grp = grp[~is_v]
                    if len(grp) == 0:
                        continue

            cand_es = edges_by_fp.get((fA, fB), [])
            if not cand_es:
                continue
            for eidx, sub in _nearest_edges(grp, cand_es):
                einfo = topo0["edges"][eidx]
                P_sub = X0[sub]
                if einfo["closed"] and einfo["ctype"] == GeomAbs_Circle:
                    cen, ax, _xd, _yd, _r, _u0, _u1 = einfo["params"]
                    v = P_sub - cen
                    vr = v - (v @ ax)[:, None] * ax
                    rn = np.linalg.norm(vr, axis=1)
                    r_hat = vr / np.where(rn > 1e-15, rn, 1.0)[:, None]
                    edge_corner_groups.append(
                        {"eidx": eidx, "nodes": sub.astype(np.int32), "r_hat": r_hat, "closed_circle": True}
                    )
                else:
                    if einfo["ctype"] in (GeomAbs_Line, GeomAbs_Circle):
                        t = _project_curve_param(einfo, P_sub)
                    else:
                        t = None  # lazy: skipped when _edge_rigid_shift handles this BSpline/Ellipse edge!
                    edge_corner_groups.append(
                        {"eidx": eidx, "nodes": sub.astype(np.int32), "t": t, "closed_circle": False}
                    )

    vert_nodes_arr = np.array(vert_node_ids, dtype=np.int32)
    vert_rvs_arr = np.array(vert_rv_ids, dtype=np.int32)

    _pm.append(("s5", time.perf_counter()))
    # --- 5. Classify curved mid-side nodes (curved edges & curved faces) ---
    is_curved_mid = np.zeros(n, dtype=bool)
    curved_edge_mids: list[dict] = []  # {"eidx", "nodes", "ctype", "t"(optional)}

    if has_ep:
        m_cnt = face_cnt[int(n4_anc):]
        e2_mids = np.flatnonzero(m_cnt == 2) + int(n4_anc)
    else:
        e2_mids = np.flatnonzero((~is_corner) & (face_cnt == 2))
    if len(e2_mids):
        for fA, fB, grp in _by_face_pair(e2_mids):
            cand_es = edges_by_fp.get((fA, fB), [])
            if not cand_es:
                continue
            if all(topo0["edges"][eidx]["linear"] for eidx in cand_es):
                continue
            for eidx, sub in _nearest_edges(grp, cand_es):
                einfo = topo0["edges"][eidx]
                if einfo["linear"]:
                    continue
                sub32 = sub.astype(np.int32)
                is_curved_mid[sub32] = True
                curved_edge_mids.append({"eidx": eidx, "nodes": sub32, "is_circle": einfo["ctype"] == GeomAbs_Circle, "t": None})

    curved_face_mids: list[tuple[int, np.ndarray]] = []
    if has_ep:
        f1_mids = np.flatnonzero(face_cnt[int(n4_anc):] == 1) + int(n4_anc)
    else:
        f1_mids = np.flatnonzero((~is_corner) & (face_cnt == 1))
    if len(f1_mids):
        ff_m = first_face[f1_mids]
        curved_f = np.array([not topo0["faces"][fi]["planar"] for fi in range(nf)], dtype=bool)
        if curved_f.any():
            cm_mask = curved_f[ff_m]
            if cm_mask.any():
                cm_nodes = f1_mids[cm_mask].astype(np.int32)
                cm_fids = ff_m[cm_mask]
                is_curved_mid[cm_nodes] = True
                ord_c = np.argsort(cm_fids)
                cn_s = cm_nodes[ord_c]
                cf_s = cm_fids[ord_c]
                cuts_c = np.flatnonzero(np.diff(cf_s)) + 1
                for s_c, e_c in zip(np.concatenate(([0], cuts_c)), np.concatenate((cuts_c, [len(cf_s)]))):
                    curved_face_mids.append((int(cf_s[s_c]), cn_s[s_c:e_c]))

    # Only tets touching at least one curved mid-side node can invert internally (only needed for Python fallback)
    if _KERN.NATIVE_AVAILABLE:
        curved_tets = None
    else:
        curved_tets = np.flatnonzero(is_curved_mid[conn[:, 4:]].any(axis=1)).astype(np.int32)

    _pm.append(("s6", time.perf_counter()))
    # --- 6. Extract boundary triangles & build per-face 2D Laplacians ---
    fut_q0 = _pool().submit(_q0, curved_tets) if par else None
    face_solvers: list[dict | None] = [None] * nf
    ft_anc = anchor.get("face_tris")
    if direct_ok and ft_anc is not None and len(ft_anc) == nf:
        for fi in range(nf):
            tris_fi = ft_anc.get(fi + 1)
            if tris_fi is None or len(tris_fi) == 0:
                continue
            f_arr = face_nodes[fi]
            f_corners = f_arr[is_corner[f_arr]]
            int_c = f_corners[face_cnt[f_corners] == 1].astype(np.int32)
            if len(int_c) == 0:
                continue
            bnd_c = f_corners[face_cnt[f_corners] >= 2].astype(np.int32)
            if len(bnd_c) == 0:
                continue
            face_solvers[fi] = {"int_nodes": int_c, "bnd_nodes": bnd_c, "tris": tris_fi, "n_total": int(n4_anc) if has_ep else n, "L_ff": None, "L_fb": None, "lu": None}
        bnd_tets = ()
    else:
        bnd_tets = np.flatnonzero(is_bnd_corner[c4].sum(axis=1) >= 3)
        if len(bnd_tets):
            bc4 = c4[bnd_tets]  # (nt, 4)
            cand_tris = bc4[:, _FACES_4].reshape(-1, 3)
            m3 = is_bnd_corner[cand_tris].all(axis=1)
            cand_tris = cand_tris[m3]
            cand_tet_idx = np.repeat(bnd_tets, 4)[m3]
            cand_lf_idx = np.tile(np.arange(4, dtype=np.int64), len(bnd_tets))[m3]

    if len(bnd_tets):
        # Unique (non-duplicated) triangles = true surface boundary triangles
        st_tris = np.sort(cand_tris, axis=1)
        k1 = st_tris[:, 0].astype(np.int64) * n + st_tris[:, 1].astype(np.int64)
        k2 = st_tris[:, 2].astype(np.int64)
        o = np.lexsort((k2, k1))
        k1s, k2s = k1[o], k2[o]
        same = (k1s[1:] == k1s[:-1]) & (k2s[1:] == k2s[:-1])
        dup = np.zeros(len(o), dtype=bool)
        dup[1:] |= same
        dup[:-1] |= same
        keep_b = o[~dup]

        bnd_tris = cand_tris[keep_b]
        bnd_tet_b = cand_tet_idx[keep_b]
        bnd_lf_b = cand_lf_idx[keep_b]
        bnd_mids_b = conn[bnd_tet_b[:, None], _FMID_GMSH[bnd_lf_b]]

        # Vectorized triangle -> CAD face id assignment
        tri_face = np.full(len(bnd_tris), -1, dtype=np.int32)
        for col in range(3):
            un = tri_face < 0
            if not un.any():
                break
            nd = bnd_tris[un, col]
            ok = face_cnt[nd] == 1
            if ok.any():
                tri_face[np.flatnonzero(un)[ok]] = first_face[nd[ok]]
        for col in range(3):
            un = tri_face < 0
            if not un.any():
                break
            nd = bnd_mids_b[un, col]
            ok = face_cnt[nd] == 1
            if ok.any():
                tri_face[np.flatnonzero(un)[ok]] = first_face[nd[ok]]

        # Rare fallback: triangles whose 3 corners AND 3 midsides all lie on CAD edges
        rem = np.flatnonzero(tri_face < 0)
        if len(rem):
            node_fmap: dict[int, set[int]] = {}
            rem_arr = np.unique(bnd_tris[rem])
            for fi, arr in enumerate(face_nodes):  # every face list is sorted and unique here
                if len(arr):
                    pos = np.minimum(np.searchsorted(arr, rem_arr), len(arr) - 1)
                    for nd in rem_arr[arr[pos] == rem_arr].tolist():
                        node_fmap.setdefault(nd, set()).add(fi)
            for ti in rem:
                a, b, c_ = bnd_tris[ti].tolist()
                common = node_fmap.get(a, set()) & node_fmap.get(b, set()) & node_fmap.get(c_, set())
                if len(common) == 1:
                    tri_face[ti] = next(iter(common))
                elif len(common) > 1:
                    cent = X0[[a, b, c_]].mean(axis=0, keepdims=True)
                    tri_face[ti] = min(common, key=lambda fi: _surface_dist_sample(topo0["faces"][fi], cent))

        # Group boundary triangles by CAD face and build 2D Laplacian for faces with interior corners
        valid_t = tri_face >= 0
        if valid_t.any():
            tf_v = tri_face[valid_t]
            bt_v = bnd_tris[valid_t]
            to = np.argsort(tf_v)
            tf_s = tf_v[to]
            bt_s = bt_v[to]
            t_cuts = np.flatnonzero(np.diff(tf_s)) + 1
            t_starts = np.concatenate(([0], t_cuts))
            t_ends = np.concatenate((t_cuts, [len(tf_s)]))

            for s_i, e_i in zip(t_starts, t_ends):
                fi = int(tf_s[s_i])
                f_arr = face_nodes[fi]
                f_corners = f_arr[is_corner[f_arr]]
                int_c = f_corners[face_cnt[f_corners] == 1].astype(np.int32)
                if len(int_c) == 0:
                    continue
                bnd_c = f_corners[face_cnt[f_corners] >= 2].astype(np.int32)
                if len(bnd_c) == 0:
                    continue
                # the Laplacian of a face is built at its first non-uniform boundary move
                face_solvers[fi] = {"int_nodes": int_c, "bnd_nodes": bnd_c, "tris": bt_s[s_i:e_i], "n_total": int(n4_anc) if has_ep else n, "L_ff": None, "L_fb": None, "lu": None}

    _pm.append(("s7", time.perf_counter()))
    # --- 7. Build 3D interior corner Laplacian & affine predictor ---
    mid_nodes, mid_e0, mid_e1, free_nodes, bc_nodes, L_II, L_IB, inv_diag_3d, aff_B, aff_I, aff_btb_inv = fut_vol.result() if par else _vol()

    _pm.append(("s8", time.perf_counter()))
    # --- 8. Anchor baseline quality & inversion ---
    q0 = fut_q0.result() if par else _q0(curved_tets)
    q0_min = float(q0.min()) if len(q0) else 0.0
    q0_mean = float(q0.mean()) if len(q0) else 0.0
    if anchor.get("q_ref") is not None:  # (min, mean) of the last new mesh, for an anchor rebuilt from a moved mesh
        q0_min, q0_mean = anchor["q_ref"]

    prep = {
        "topo0": topo0,
        "n_faces": nf,
        "mid_nodes": mid_nodes,
        "mid_e0": mid_e0,
        "mid_e1": mid_e1,
        "edge_pairs": ep_anc if has_ep else None,
        "n4": int(n4_anc) if has_ep else None,
        "vert_nodes": vert_nodes_arr,
        "vert_rvs": vert_rvs_arr,
        "edge_corner_groups": edge_corner_groups,
        "curved_edge_mids": curved_edge_mids,
        "curved_face_mids": curved_face_mids,
        "curved_tets": curved_tets,
        "face_solvers": face_solvers,
        "free_nodes": free_nodes,
        "bc_nodes": bc_nodes,
        "L_II": L_II,
        "L_IB": L_IB,
        "inv_diag_3d": inv_diag_3d,
        "lu_3d": None,
        "aff_B": aff_B,
        "aff_I": aff_I,
        "aff_btb_inv": aff_btb_inv,
        "warm_basis": [],
        "q0_min": q0_min,
        "q0_mean": q0_mean,
        "prep_marks": _pm + [("end", time.perf_counter())],
    }
    anchor["_prep"] = prep
    return prep


def _q4(P: np.ndarray) -> np.ndarray:
    """tet_quality of corner coordinates P (m, 4, 3); a non-positive volume gives a non-positive value."""
    e = P[:, [1, 2, 3, 2, 3, 3]] - P[:, [0, 0, 0, 1, 1, 2]]
    vol6 = np.einsum("ij,ij->i", np.cross(e[:, 0], e[:, 1]), e[:, 2])
    den = np.sqrt(np.einsum("ijk,ijk->i", e, e) / 6.0) ** 3
    return _SQRT2 * vol6 / np.maximum(den, 1e-300)


def _repair_corners(prep: dict, X: np.ndarray, conn: np.ndarray, qual: np.ndarray, lim: float) -> bool:
    """Raise the lowest corner quality by moving free interior corner nodes of the tets below lim.

    Each node tries steps toward its neighbour centroid and pushes off the opposite face of its worst tet;
    a step is kept only when the lowest quality of the node's own tets rises. X and qual change in place.
    """
    if _KERN.NATIVE_AVAILABLE:
        n4_r = prep.get("n4")
        if n4_r is None:
            n4_r = int(conn[:, :4].max()) + 1 if len(conn) else 0
        fm = prep.get("free_mask_n4")
        if fm is None:
            fm = np.zeros(n4_r, dtype=np.uint8)
            fn_ = prep["free_nodes"]
            fm[fn_[fn_ < n4_r]] = 1
            prep["free_mask_n4"] = fm
        return _KERN.repair_corners(X, conn, qual, fm, n4_r, lim, 6)

    bad = np.flatnonzero(qual < lim)
    if len(bad) == 0 or len(bad) > 4000:
        return False
    c4 = conn[:, :4]
    adj = prep.get("n2t")
    if adj is None:
        flat = c4.ravel()
        order = np.argsort(flat, kind="stable")
        ptr = np.searchsorted(flat[order], np.arange(len(X) + 1))
        is_free = np.zeros(len(X), dtype=bool)
        is_free[prep["free_nodes"]] = True
        adj = prep["n2t"] = (ptr, (order // 4).astype(np.int64), is_free)
    ptr, tets, is_free = adj
    changed = False
    for _ in range(6):
        nodes = np.unique(c4[bad].ravel())
        nodes = nodes[is_free[nodes]]
        if len(nodes) == 0:
            break
        moved = False
        for nd in nodes.tolist():
            T = tets[ptr[nd] : ptr[nd + 1]]
            cT = c4[T]
            sel = cT == nd
            P = X[cT]
            q = _q4(P)
            q_cur = float(q.min())
            if q_cur >= lim * 1.5:
                continue
            x0 = X[nd].copy()
            neigh = np.unique(cT)
            cen = X[neigh[neigh != nd]].mean(axis=0)
            w = int(np.argmin(q))
            o = P[w][~sel[w]]
            nrm = np.cross(o[1] - o[0], o[2] - o[0])
            nl = float(np.linalg.norm(nrm))
            ln = float(np.sqrt(((P[w] - P[w].mean(axis=0)) ** 2).sum() / 2.0))
            cands = [x0 + a * (cen - x0) for a in (1.0, 0.5, 0.25)]
            if nl > 0.0:
                nrm = nrm / nl * (1.0 if float(np.dot(x0 - o[0], nrm)) >= 0.0 else -1.0)
                cands += [x0 + b * ln * nrm for b in (0.4, 0.2, 0.1)]
                cands += [x0 + 0.5 * (cen - x0) + 0.2 * ln * nrm]
            best_q, best_x = q_cur, None
            for xc in cands:
                P[sel] = xc
                qc = float(_q4(P).min())
                if qc > best_q + 1e-4:
                    best_q, best_x = qc, xc
            if best_x is not None:
                X[nd] = best_x
                P[sel] = best_x
                qual[T] = _q4(P)
                moved = True
        if not moved:
            break
        changed = True
        bad = np.flatnonzero(qual < lim)
        if len(bad) == 0:
            break
    return changed


def build_move_anchor(shape, X: np.ndarray, conn_gmsh: np.ndarray, fn: dict, size_mm: float,
                      qual0: np.ndarray | None = None, edge_pairs: np.ndarray | None = None,
                      n4: int | None = None, face_tris: dict | None = None) -> dict:
    """Create a lightweight lazy move anchor (< 0.1 ms). Heavy setup runs on first try_move()."""
    anchor = {
        "shape": shape,
        "X": np.asarray(X, dtype=np.float64),
        "conn": np.asarray(conn_gmsh, dtype=np.int64),
        "fn": fn,
        "size_mm": float(size_mm),
        "qual0": qual0,  # the new mesh's element quality when the caller has it (saves one quality pass in the first move)
        "edge_pairs": edge_pairs,
        "n4": n4,
        "face_tris": face_tris,
        "_n_faces": None,
        "_prep": None,
    }
    return anchor


def try_move(
    anchor: dict,
    shape_new,
    size_mm: float,
) -> tuple[np.ndarray | None, str, dict]:
    """Move anchor mesh onto shape_new in memory.

    Returns:
      - On success: (X_new, "moved", info_dict)
      - On fallback: (None, reason_str, {"stages": stages})
    """
    pc = time.perf_counter
    stages: dict[str, float] = {}
    _dbg.clear()
    t_all = pc()

    # --- 0. Ultra-fast face-count reject BEFORE lazy anchor preparation (< 0.05 ms) ---
    t = pc()
    nf0 = anchor["_n_faces"]
    if nf0 is None:
        nf0 = anchor["_prep"]["n_faces"] if anchor["_prep"] is not None else _count_faces(anchor["shape"])
        anchor["_n_faces"] = nf0
    topo1 = _extract_ocp(shape_new, expected_nf=nf0)
    stages["ocp_extract"] = pc() - t
    if topo1 is None:
        nf1 = _count_faces(shape_new)
        return None, f"face count changed ({nf0} to {nf1})", {"stages": stages}

    # --- 1. Lazy anchor preparation (paid once on first valid move) ---
    t = pc()
    prep = _prepare_anchor(anchor)
    stages["anchor_prep"] = pc() - t

    # --- 2. Topology & geometry bijection ---
    t = pc()
    topo0 = prep["topo0"]
    face_map, vert_map, edge_map, why = _match_topology(topo0, topo1)
    stages["topo_match"] = pc() - t
    if face_map is None:
        return None, why, {"stages": stages}

    X0 = anchor["X"]
    conn = anchor["conn"]
    if prep.get("edge_pairs") is not None and prep.get("n4") is not None and _KERN.NATIVE_AVAILABLE:
        X = np.empty_like(X0)
        n4_p = int(prep["n4"])
        X[:n4_p] = X0[:n4_p]
    else:
        X = X0.copy()
    nf = prep["n_faces"]

    # --- 3. Phase 0: 0D CAD vertices ---
    t = pc()
    v_nodes = prep["vert_nodes"]
    if len(v_nodes):
        v1_pos = np.array([v["pos"] for v in topo1["verts"]], dtype=np.float64)
        X[v_nodes] = v1_pos[vert_map[prep["vert_rvs"]]]

    # --- 4. Phase 1: 1D CAD edges (corners) ---
    edge_shifts: dict[int, np.ndarray | None] = {}
    for grp in prep["edge_corner_groups"]:
        e0_idx = grp["eidx"]
        e1_idx, rev = edge_map[e0_idx]
        e0 = topo0["edges"][e0_idx]
        e1 = topo1["edges"][e1_idx]
        nd = grp["nodes"]
        if grp["closed_circle"]:
            if e1["ctype"] == GeomAbs_Circle:
                X[nd] = _eval_closed_circle(e0, e1, grp["r_hat"])
            else:
                return None, "closed circle changed curve type", {"stages": stages}
        else:
            if e1["ctype"] not in (GeomAbs_Line, GeomAbs_Circle):
                sh_e = _edge_rigid_shift(e0, e1, rev, topo0, topo1, face_map)
                edge_shifts[e0_idx] = sh_e
                if sh_e is not None:
                    if float(np.dot(sh_e, sh_e)) > 1e-24:
                        X[nd] = X0[nd] + sh_e
                    continue
            t_c = grp["t"]
            if t_c is None:
                t_c = _project_curve_param(e0, X0[nd])
                grp["t"] = t_c
            X[nd] = _eval_open_edge(e1, t_c, rev)
    stages["bnd_0d_1d"] = pc() - t

    # --- 5. Phase 2: 2D CAD face interiors (harmonic slide + analytic projection) ---
    t = pc()
    face_solvers = prep["face_solvers"]
    use_pcg2d = _KERN.NATIVE_AVAILABLE
    work_id_2d = None
    pcg2d_jobs = []

    def _run_pcg2d_job(job):
        fi, fs, f1, int_nd, bnd_nd, D_edge, aff = job
        _tl = pc()
        if fs.get("L_ff_csr") is None:
            wid = np.full(fs["n_total"], -1, dtype=np.int32)
            L_ff_csr, L_fb_csr, inv_d = _KERN.build_lap2d_csr(X0, fs["tris"], int_nd, bnd_nd, wid)
            fs["L_ff_csr"] = L_ff_csr
            fs["L_fb_csr"] = L_fb_csr
            fs["inv_diag_2d"] = inv_d
        rhs = -(fs["L_fb_csr"] @ D_edge)
        X_aff = (X0[int_nd] - aff[0]) @ aff[1] + aff[2]
        res_e = aff[4]
        prev_pair = fs.get("warm_2d")
        if prev_pair is not None:
            p_re, p_ri = prev_pair
            X_init = X_aff.copy()
            for c_ in range(3):
                den = float(p_re[:, c_] @ p_re[:, c_])
                if den > 1e-24:
                    X_init[:, c_] += (float(p_re[:, c_] @ res_e[:, c_]) / den) * p_ri[:, c_]
        else:
            X_init = X_aff
        D_int, it2 = _KERN.pcg3_csr(fs["L_ff_csr"], rhs, fs["inv_diag_2d"], X_init, tol=2e-3, max_iter=400)
        if it2 >= 400:
            if fs["lu"] is None:
                fs["lu"] = _Exact(fs["L_ff_csr"])
            D_int = fs["lu"].solve(rhs)
        if it2 > 1 and prev_pair is None:
            fs["warm_2d"] = (res_e.copy(), (D_int - X_aff).copy())
        X[int_nd] = X0[int_nd] + D_int
        with _PROJ_LOCK:
            _project_surface_inplace(f1, X, int_nd)
        return int(it2), pc() - _tl

    def _face(fi):
        fs = face_solvers[fi]
        f0 = topo0["faces"][fi]
        f1 = topo1["faces"][int(face_map[fi])]
        bnd_nd = fs["bnd_nodes"]
        int_nd = fs["int_nodes"]
        D_edge = X[bnd_nd] - X0[bnd_nd]

        ptp = D_edge.max(axis=0) - D_edge.min(axis=0)
        if float(ptp.max()) < 1e-12:
            d0 = D_edge[0]
            if float(np.dot(d0, d0)) < 1e-24 and _same_surface_shifted(f0, f1, np.zeros(3), tol=1e-11):
                return  # stationary face: zero work!
            X[int_nd] = X0[int_nd] + d0
            _project_surface_inplace(f1, X, int_nd)
            return
        else:
            aff = _affine_fit_full(X0[bnd_nd], D_edge)
            if aff[3]:
                X[int_nd] = X0[int_nd] + (X0[int_nd] - aff[0]) @ aff[1] + aff[2]
                _project_surface_inplace(f1, X, int_nd)
                _dbg["aff2d"] = _dbg.get("aff2d", 0) + 1
                return
            elif use_pcg2d and len(int_nd) >= 4:
                pcg2d_jobs.append((fi, fs, f1, int_nd, bnd_nd, D_edge, aff))
                return
            else:
                _tl = pc()
                lu = fs["lu"]
                if lu is None and fs["L_ff"] is None:
                    fs.update(_build_2d_face_laplacian(X0, fs["tris"], int_nd, bnd_nd, fs["n_total"]))
                if lu is None:
                    lu = _Exact(fs["L_ff"])
                    fs["lu"] = lu
                D_int = lu.solve(-(fs["L_fb"] @ D_edge))
                P_pred = X0[int_nd] + D_int
                _dbg["lu2d"] = _dbg.get("lu2d", 0) + 1; _dbg["lu2d_ms"] = round(_dbg.get("lu2d_ms", 0.0) + (pc() - _tl) * 1e3, 2)

        X[int_nd] = _project_surface(f1, P_pred)

    act = [fi for fi in range(nf) if face_solvers[fi] is not None]
    for fi in act:
        _face(fi)
    if pcg2d_jobs:
        n_big_2d = sum(1 for j in pcg2d_jobs if len(j[3]) >= 1000)
        if _PAR and n_big_2d >= 2:
            pcg2d_jobs.sort(key=lambda j: len(j[3]), reverse=True)
            res_2d = list(_pool().map(_run_pcg2d_job, pcg2d_jobs))
        else:
            res_2d = [_run_pcg2d_job(j) for j in pcg2d_jobs]
        _dbg["pcg2d"] = len(res_2d)
        _dbg["pcg2d_it"] = int(sum(r_[0] for r_ in res_2d))
        _dbg["pcg2d_ms"] = round(sum(r_[1] for r_ in res_2d) * 1e3, 2)
    stages["bnd_2d"] = pc() - t

    # --- 6. Phase 3: 3D interior corner harmonic extension ---
    t = pc()
    free_nd = prep["free_nodes"]
    bc_nd = prep["bc_nodes"]
    if len(free_nd):
        D_bc = X[bc_nd] - X0[bc_nd]
        X[free_nd] = X0[free_nd] + _solve_3d_harmonic(prep, D_bc)[0]
    stages["vol_3d"] = pc() - t

    for attempt in (0, 1):
        # --- 7. Phase 4: Mid-side nodes (exact edge midpoint + curved edge/face projection) ---
        t = pc()
        mid_nd = prep["mid_nodes"]
        if prep.get("edge_pairs") is not None and _KERN.NATIVE_AVAILABLE:
            _KERN.update_midsides(X, prep["edge_pairs"], prep["n4"])
        else:
            ip = prep.get("mid_ip")
            if ip is None:
                ip = prep["mid_ip"] = (mid_nd.astype(np.intp), prep["mid_e0"].astype(np.intp), prep["mid_e1"].astype(np.intp))
            M = X.take(ip[1], axis=0)
            M += X.take(ip[2], axis=0)
            M *= 0.5
            X[ip[0]] = M
        _dbg["mid_lin_ms"] = round((pc() - t) * 1e3, 2); _tm = pc()

        # Project curved 2D face midsides
        for fi, m_idx in prep["curved_face_mids"]:
            f1 = topo1["faces"][int(face_map[fi])]
            _project_surface_inplace(f1, X, m_idx)

        _dbg["mid_face_ms"] = round((pc() - _tm) * 1e3, 2); _dbg["mid_face_n"] = int(sum(len(m) for _, m in prep["curved_face_mids"]))
        # Project curved 1D edge midsides (AFTER face midsides so shared edge midsides sit on BOTH faces)
        for em in prep["curved_edge_mids"]:
            e0_idx = em["eidx"]
            e1_idx, rev = edge_map[e0_idx]
            e1 = topo1["edges"][e1_idx]
            m_idx = em["nodes"]
            if em["is_circle"] and e1["ctype"] == GeomAbs_Circle:
                _project_circle_inplace(e1, X, m_idx)
            else:
                if e0_idx in edge_shifts:
                    sh_e = edge_shifts[e0_idx]
                else:
                    sh_e = _edge_rigid_shift(topo0["edges"][e0_idx], e1, rev, topo0, topo1, face_map)
                    edge_shifts[e0_idx] = sh_e
                if sh_e is not None:
                    X[m_idx] = X0[m_idx] + sh_e
                    continue
                t_m = em["t"]
                if t_m is None:
                    t_m = _project_curve_param(topo0["edges"][e0_idx], X0[m_idx])
                    em["t"] = t_m
                X[m_idx] = _eval_open_edge(e1, t_m, rev)
        stages["midsides"] = stages.get("midsides", 0.0) + pc() - t

        # --- 8. Validation, curved-tet straightening & gates ---
        t = pc()
        tol_dist = max(1e-5, 1e-3 * float(size_mm))
        curved_tets = prep["curved_tets"]

        if _KERN.NATIVE_AVAILABLE:
            inv, qual = _KERN.inverted_and_quality(X, conn)
            corner_bad = None
        else:
            inv, corner_bad, qual = _check_mesh_fast(X, conn, curved_tets=curved_tets)

        # Straighten inverted curved tet10s (up to 6 passes, as app/engine.py does)
        straightened_mids = np.zeros(len(X), dtype=bool)
        if inv.any():
            if corner_bad is not None and corner_bad.any():
                stages["checks"] = pc() - t
                return None, f"{int(corner_bad.sum())} linear corner tet inverted", {"stages": stages}
            cand = None
            for _ in range(6):
                if cand is None:
                    bad_idx = np.flatnonzero(inv)
                else:
                    if len(cand) == 0:
                        bad_idx = np.empty(0, dtype=np.int64)
                    else:
                        sub_inv, sub_cbad, _ = _check_mesh_fast(X, conn, subset=cand)
                        if sub_cbad.any():
                            stages["checks"] = pc() - t
                            return None, f"{int(sub_cbad.sum())} linear corner tet inverted", {"stages": stages}
                        bad_idx = cand[sub_inv]
                if len(bad_idx) == 0:
                    inv = np.zeros(len(conn), dtype=bool)
                    break
                ch = np.zeros(len(X), dtype=bool)
                for i, j, k in MID_EDGES:
                    mk = conn[bad_idx, k]
                    X[mk] = 0.5 * (X[conn[bad_idx, i]] + X[conn[bad_idx, j]])
                    ch[mk] = True
                straightened_mids |= ch
                cand = np.flatnonzero(ch[conn[:, 4:]].any(axis=1))
            else:
                # Verify after final pass
                if cand is not None and len(cand):
                    sub_inv, _, _ = _check_mesh_fast(X, conn, subset=cand)
                    if sub_inv.any():
                        stages["checks"] = pc() - t
                        return None, f"{int(sub_inv.sum())} curved tet10 still inverted after straightening", {"stages": stages}
                inv = np.zeros(len(conn), dtype=bool)

        # Check boundary distance residual if any curved midside was straightened
        resid = 0.0
        if straightened_mids.any():
            for fi, m_idx in prep["curved_face_mids"]:
                hit = m_idx[straightened_mids[m_idx]]
                if len(hit):
                    f1 = topo1["faces"][int(face_map[fi])]
                    d = float(np.linalg.norm(_project_surface(f1, X[hit]) - X[hit], axis=1).max())
                    if d > resid:
                        resid = d
            for em in prep["curved_edge_mids"]:
                m_idx = em["nodes"]
                hit = m_idx[straightened_mids[m_idx]]
                if len(hit):
                    e1_idx, _ = edge_map[em["eidx"]]
                    e1 = topo1["edges"][e1_idx]
                    if e1["ctype"] == GeomAbs_Circle:
                        d = float(np.linalg.norm(_project_circle(e1, X[hit]) - X[hit], axis=1).max())
                    else:
                        # Measure against adjacent face
                        f1 = topo1["faces"][e1["faces"][0]]
                        d = float(np.linalg.norm(_project_surface(f1, X[hit]) - X[hit], axis=1).max())
                    if d > resid:
                        resid = d
            if resid > tol_dist:
                stages["checks"] = pc() - t
                return None, f"straightened midside distance {resid:.3g} mm > {tol_dist:.3g} mm", {"stages": stages}

        q_min = float(qual.min()) if len(qual) else 0.0
        q_mean = float(qual.mean()) if len(qual) else 0.0
        q_min_lim = 0.152 if len(X0) < 30000 else min(0.15, 0.6 * prep["q0_min"])
        q_mean_lim = 0.8 * prep["q0_mean"]

        if q_mean < q_mean_lim:
            stages["checks"] = pc() - t
            return None, f"q_mean {q_mean:.4f} < limit {q_mean_lim:.4f} (anchor {prep['q0_mean']:.4f})", {
                "stages": stages, "q_mean": q_mean, "q_min": q_min, "X_moved": X,
                "topo1": topo1, "face_map": face_map, "edge_map": edge_map,
            }
        if q_min < q_min_lim:
            if attempt == 0 and _repair_corners(prep, X, conn, qual, 1.05 * q_min_lim):
                stages["repair"] = pc() - t
                continue
            stages["checks"] = pc() - t
            return None, f"q_min {q_min:.4f} < limit {q_min_lim:.4f} (anchor {prep['q0_min']:.4f})", {"stages": stages}
        break

    stages["checks"] = pc() - t
    stages["total"] = pc() - t_all
    if _os.environ.get("FM_MOVE_DBG"):  # one line per move on stderr: stage ms, counters, and the preparation sections (ms) of this anchor
        import sys as _sys
        pm = prep.get("prep_marks") or []
        print("MOVEDBG stages=%s dbg=%s prep=%s" % ({k: round(v * 1e3, 1) for k, v in stages.items()}, _dbg,
              [(pm[i + 1][0], round((pm[i + 1][1] - pm[i][1]) * 1e3, 1)) for i in range(len(pm) - 1)] if stages.get("anchor_prep", 0.0) > 1e-4 else "-"),
              file=_sys.stderr if _os.environ["FM_MOVE_DBG"] == "1" else open(_os.environ["FM_MOVE_DBG"], "a"))  # any other value: a file to append to

    info = {
        "inv": inv,
        "qual": qual,
        "q_min": q_min,
        "q_mean": q_mean,
        "stages": stages,
        "topo1": topo1,
        "face_map": face_map,
        "edge_map": edge_map,
    }
    return X, "moved", info
