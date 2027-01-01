"""Fast native 2D planar CDT + conformal 3-tet prism sweeper for constant-cross-section extrusions.

General geometric rule (no part names): detects any single-solid B-Rep with two parallel,
congruent planar cap faces separated by H along unit axis n_hat, where every other face is
a Plane perpendicular to n_hat or a Cylinder parallel to n_hat spanning [d_bot, d_top].

For those solids:
  - Cold / topo: extracts the bottom cap boundary loops in OCP memory, runs native C++ 2D CDT +
    graded refinement + smoothing (`fm_sweep.cpp`), extrudes K conformal herringbone tet layers,
    writes them as tet10 with cylindrical wall midsides on the cylinder (`fm_extrude_prism_tet10_phase1/2`), and
    emits exact `fn` and boundary faces with their CAD face. Zero BREP, zero Gmsh, 100% repeatable.
  - Warm axial update: when the new shape is a prism with identical 2D cross-section along the same
    axis (only cap planes moved), scales nodes strictly along n_hat in ~0.05-0.5 ms keeping
    identical connectivity (`same_conn=True`). If stretch drops quality below limits, re-extrudes
    the cached 2D cap mesh with updated K (zero 2D remeshing).
"""
from __future__ import annotations

import ctypes
import math
import os
import time
import numpy as np

from . import kernels as _kn

_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_I64_P = ctypes.POINTER(ctypes.c_int64)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_U8_P = ctypes.POINTER(ctypes.c_uint8)
_C_VOID_PP = ctypes.POINTER(ctypes.c_void_p)

_SWEEP_LIB = None
SWEEP_AVAILABLE = False


def _load_sweep_lib():
    global _SWEEP_LIB, SWEEP_AVAILABLE
    try:
        lib = _kn.load("fm_sweep")
        lib.fm_mesh_2d_phase1.argtypes = [
            _C_DBL_P, ctypes.c_int32, _C_I32_P, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int32,
            _C_I64_P, _C_I64_P, _C_VOID_PP,
        ]
        lib.fm_mesh_2d_phase1.restype = ctypes.c_int
        lib.fm_mesh_2d_phase2.argtypes = [ctypes.c_void_p, _C_DBL_P, _C_I64_P]
        lib.fm_mesh_2d_phase2.restype = None
        lib.fm_extrude_prism_tet10_phase1.argtypes = [
            ctypes.c_int64, _C_I64_P, ctypes.c_int64, _C_I64_P, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _C_I64_P, _C_I64_P, _C_I64_P, _C_I64_P, _C_VOID_PP,
        ]
        lib.fm_extrude_prism_tet10_phase1.restype = ctypes.c_int
        lib.fm_extrude_prism_tet10_phase2.argtypes = [
            ctypes.c_void_p, _C_DBL_P, _C_I64_P, _C_I64_P, _C_I32_P, _C_DBL_P, ctypes.c_double,
            _C_I32_P, _C_DBL_P, ctypes.c_int32,
            _C_DBL_P, _C_I64_P, _C_I64_P, _C_DBL_P,
            _C_I64_P, _C_I64_P, _C_I64_P, _C_I64_P, _C_I32_P, _C_U8_P,
        ]
        lib.fm_extrude_prism_tet10_phase2.restype = None
        lib.fm_prism_layer_qual.argtypes = [
            _C_DBL_P, _C_I64_P, ctypes.c_int64, ctypes.c_double,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
            _C_DBL_P, _C_DBL_P, _C_I64_P,
        ]
        lib.fm_prism_layer_qual.restype = None
        lib.fm_axial_scale.argtypes = [
            _C_DBL_P, ctypes.c_int64, _C_DBL_P,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _C_DBL_P,
        ]
        lib.fm_axial_scale.restype = None
        _SWEEP_LIB = lib
        SWEEP_AVAILABLE = True
    except Exception:
        _SWEEP_LIB = None
        SWEEP_AVAILABLE = False


_load_sweep_lib()

# Lazy OCP imports
_OCP_READY = False
_OCP = {}


def _ensure_ocp():
    global _OCP_READY
    if _OCP_READY:
        return
    from OCP.TopExp import TopExp_Explorer, TopExp
    from OCP.TopAbs import TopAbs_FACE, TopAbs_WIRE, TopAbs_EDGE, TopAbs_VERTEX, TopAbs_SOLID, TopAbs_REVERSED
    from OCP.TopoDS import TopoDS
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Circle
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    _OCP.update(
        TopExp_Explorer=TopExp_Explorer, TopExp=TopExp, ShapeMap=ShapeMap,
        TopAbs_FACE=TopAbs_FACE, TopAbs_WIRE=TopAbs_WIRE, TopAbs_EDGE=TopAbs_EDGE,
        TopAbs_VERTEX=TopAbs_VERTEX, TopAbs_SOLID=TopAbs_SOLID, TopAbs_REVERSED=TopAbs_REVERSED,
        TopoDS=TopoDS, BRep_Tool=BRep_Tool,
        BRepAdaptor_Surface=BRepAdaptor_Surface, BRepAdaptor_Curve=BRepAdaptor_Curve,
        GeomAbs_Plane=GeomAbs_Plane, GeomAbs_Cylinder=GeomAbs_Cylinder,
        GeomAbs_Line=GeomAbs_Line, GeomAbs_Circle=GeomAbs_Circle,
        BRepTools=BRepTools, BRepTools_WireExplorer=BRepTools_WireExplorer,
    )
    _OCP_READY = True


def _canon_unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-15:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u = v / n
    for c in u:
        if abs(c) > 1e-6:
            return -u if c < 0.0 else u
    return u


def _make_frame(n_hat: np.ndarray, d_bot: float):
    """Build right-handed orthonormal frame (origin, u_hat, v_hat, n_hat) on plane p . n_hat = d_bot."""
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = ref - float(ref @ n_hat) * n_hat
    u /= float(np.linalg.norm(u))
    v = np.cross(n_hat, u)
    v /= float(np.linalg.norm(v))
    origin = d_bot * n_hat
    return origin, u, v, n_hat


def _bb_span_along(bb, n_hat: np.ndarray) -> tuple[float, float]:
    """Min and max of box corners projected onto unit vector n_hat."""
    xs = (bb[0], bb[3])
    ys = (bb[1], bb[4])
    zs = (bb[2], bb[5])
    lo = 1e30
    hi = -1e30
    nx, ny, nz = float(n_hat[0]), float(n_hat[1]), float(n_hat[2])
    for x in xs:
        for y in ys:
            for z in zs:
                p = x * nx + y * ny + z * nz
                if p < lo:
                    lo = p
                if p > hi:
                    hi = p
    return lo, hi


def _cap_analytic_geom(f_occ, origin: np.ndarray, u_hat: np.ndarray, v_hat: np.ndarray, n_hat: np.ndarray, emap=None, edge_wall_fid=None, fid_self: int = 0):
    """Exact analytic 2D Green's theorem area + exact 3D bbox + cached Line/Circle wire data (zero BRepGProp / BRepBndLib).

    Returns (area, bb6_tuple, cap_wires_or_None, edge_bbs_by_wfid_or_None) or None if any edge is non-Line/Circle.
    """
    TopoDS = _OCP["TopoDS"]
    TopExp_Explorer = _OCP["TopExp_Explorer"]
    BRepTools = _OCP["BRepTools"]
    WireExplorer = _OCP["BRepTools_WireExplorer"]
    Curve = _OCP["BRepAdaptor_Curve"]
    GLine = _OCP["GeomAbs_Line"]
    GCirc = _OCP["GeomAbs_Circle"]
    REVERSED = _OCP["TopAbs_REVERSED"]

    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    ux, uy, uz = float(u_hat[0]), float(u_hat[1]), float(u_hat[2])
    vx, vy, vz = float(v_hat[0]), float(v_hat[1]), float(v_hat[2])
    nx, ny, nz = float(n_hat[0]), float(n_hat[1]), float(n_hat[2])

    outer_wire = BRepTools.OuterWire_s(f_occ)
    wires = [outer_wire]
    ex_w = TopExp_Explorer(f_occ, _OCP["TopAbs_WIRE"])
    while ex_w.More():
        w = TopoDS.Wire(ex_w.Current())
        ex_w.Next()
        if not any(w.IsSame(ow) for ow in wires):
            wires.append(w)

    xlo = ylo = zlo = math.inf
    xhi = yhi = zhi = -math.inf
    tot_area = 0.0
    want_wf = (emap is not None and edge_wall_fid is not None)
    cap_wires = [] if want_wf else None
    edge_bbs = {} if want_wf else None
    two_pi = 2.0 * math.pi

    for li, wire in enumerate(wires):
        area2 = 0.0
        w_list = [] if cap_wires is not None else None
        wex = WireExplorer(wire, f_occ)
        while wex.More():
            edge = wex.Current()
            wex.Next()
            wfid = 0
            if want_wf:
                ek = emap.FindIndex(edge)
                wfid = edge_wall_fid[ek] if ek > 0 else 0
                if wfid <= 0 or wfid == fid_self:
                    return None
            c = Curve(edge)
            ct = c.GetType()
            if ct != GLine and ct != GCirc:
                return None
            t0 = float(c.FirstParameter())
            t1 = float(c.LastParameter())
            if edge.Orientation() == REVERSED:
                t0, t1 = t1, t0

            if ct == GLine:
                p0 = c.Value(t0)
                p1 = c.Value(t1)
                x0, y0, z0 = p0.X(), p0.Y(), p0.Z()
                x1, y1, z1 = p1.X(), p1.Y(), p1.Z()
                ex0 = x0 if x0 < x1 else x1; ex1 = x1 if x0 < x1 else x0
                ey0 = y0 if y0 < y1 else y1; ey1 = y1 if y0 < y1 else y0
                ez0 = z0 if z0 < z1 else z1; ez1 = z1 if z0 < z1 else z0
                dx0, dy0, dz0 = x0 - ox, y0 - oy, z0 - oz
                dx1, dy1, dz1 = x1 - ox, y1 - oy, z1 - oz
                u0 = dx0 * ux + dy0 * uy + dz0 * uz; v0 = dx0 * vx + dy0 * vy + dz0 * vz
                u1 = dx1 * ux + dy1 * uy + dz1 * uz; v1 = dx1 * vx + dy1 * vy + dz1 * vz
                area2 += u0 * v1 - v0 * u1
                if w_list is not None:
                    L = math.hypot(u1 - u0, v1 - v0)
                    w_list.append((0, wfid, u0, v0, u1, v1, L))
            else:
                ci = c.Circle()
                R = float(ci.Radius())
                loc = ci.Location()
                cx, cy, cz = loc.X(), loc.Y(), loc.Z()
                ax = ci.Axis().Direction()
                xd = ci.XAxis().Direction()
                yd = ci.YAxis().Direction()
                axx, axy, axz = ax.X(), ax.Y(), ax.Z()
                xdx, xdy, xdz = xd.X(), xd.Y(), xd.Z()
                ydx, ydy, ydz = yd.X(), yd.Y(), yd.Z()
                dcx, dcy, dcz = cx - ox, cy - oy, cz - oz
                cu = dcx * ux + dcy * uy + dcz * uz
                cv = dcx * vx + dcy * vy + dcz * vz
                xdu = xdx * ux + xdy * uy + xdz * uz
                xdv = xdx * vx + xdy * vy + xdz * vz
                ydu = ydx * ux + ydy * uy + ydz * uz
                ydv = ydx * vx + ydy * vy + ydz * vz
                ct0, st0 = math.cos(t0), math.sin(t0)
                ct1, st1 = math.cos(t1), math.sin(t1)
                u0 = cu + R * (ct0 * xdu + st0 * ydu)
                v0 = cv + R * (ct0 * xdv + st0 * ydv)
                u1 = cu + R * (ct1 * xdu + st1 * ydu)
                v1 = cv + R * (ct1 * xdv + st1 * ydv)
                sgn = 1.0 if (axx * nx + axy * ny + axz * nz) >= 0.0 else -1.0
                dth_s = (t1 - t0) * sgn
                area2 += (u0 * v1 - v0 * u1) + R * R * (dth_s - math.sin(dth_s))
                if w_list is not None:
                    w_list.append((1, wfid, cu, cv, xdu, xdv, ydu, ydv, R, t0, t1))

                # Exact 3D bbox of the circular arc
                if abs(t1 - t0) >= two_pi - 1e-6:
                    rx = R * math.sqrt(max(0.0, 1.0 - axx * axx))
                    ry = R * math.sqrt(max(0.0, 1.0 - axy * axy))
                    rz = R * math.sqrt(max(0.0, 1.0 - axz * axz))
                    ex0, ex1 = cx - rx, cx + rx
                    ey0, ey1 = cy - ry, cy + ry
                    ez0, ez1 = cz - rz, cz + rz
                else:
                    x0 = cx + R * (ct0 * xdx + st0 * ydx); y0 = cy + R * (ct0 * xdy + st0 * ydy); z0 = cz + R * (ct0 * xdz + st0 * ydz)
                    x1 = cx + R * (ct1 * xdx + st1 * ydx); y1 = cy + R * (ct1 * xdy + st1 * ydy); z1 = cz + R * (ct1 * xdz + st1 * ydz)
                    ex0 = x0 if x0 < x1 else x1; ex1 = x1 if x0 < x1 else x0
                    ey0 = y0 if y0 < y1 else y1; ey1 = y1 if y0 < y1 else y0
                    ez0 = z0 if z0 < z1 else z1; ez1 = z1 if z0 < z1 else z0
                    t_lo, t_hi = (t0, t1) if t0 < t1 else (t1, t0)
                    for xd_c, yd_c, c_c, idx_c in ((xdx, ydx, cx, 0), (xdy, ydy, cy, 1), (xdz, ydz, cz, 2)):
                        if xd_c * xd_c + yd_c * yd_c > 1e-18:
                            base_t = math.atan2(yd_c, xd_c)
                            for shift in (0.0, math.pi):
                                te = base_t + shift
                                te += two_pi * math.ceil((t_lo - te) / two_pi)
                                if te <= t_hi + 1e-12:
                                    val = c_c + R * (math.cos(te) * xd_c + math.sin(te) * yd_c)
                                    if idx_c == 0:
                                        if val < ex0: ex0 = val
                                        if val > ex1: ex1 = val
                                    elif idx_c == 1:
                                        if val < ey0: ey0 = val
                                        if val > ey1: ey1 = val
                                    else:
                                        if val < ez0: ez0 = val
                                        if val > ez1: ez1 = val

            if ex0 < xlo: xlo = ex0
            if ey0 < ylo: ylo = ey0
            if ez0 < zlo: zlo = ez0
            if ex1 > xhi: xhi = ex1
            if ey1 > yhi: yhi = ey1
            if ez1 > zhi: zhi = ez1
            if edge_bbs is not None:
                eb = edge_bbs.get(wfid)
                if eb is None:
                    edge_bbs[wfid] = [ex0, ey0, ez0, ex1, ey1, ez1]
                else:
                    if ex0 < eb[0]: eb[0] = ex0
                    if ey0 < eb[1]: eb[1] = ey0
                    if ez0 < eb[2]: eb[2] = ez0
                    if ex1 > eb[3]: eb[3] = ex1
                    if ey1 > eb[4]: eb[4] = ey1
                    if ez1 > eb[5]: eb[5] = ez1

        wa = 0.5 * abs(area2)
        tot_area += wa if li == 0 else -wa
        if cap_wires is not None:
            cap_wires.append(w_list)

    if xlo > xhi or tot_area <= 1e-9:
        return None
    return tot_area, (xlo, ylo, zlo, xhi, yhi, zhi), cap_wires, edge_bbs


def _face_vert_span_along(f_occ, n_hat: np.ndarray) -> tuple[float, float] | None:
    """Exact min/max projection of a face's vertices onto unit vector n_hat (zero BRepBndLib)."""
    TopoDS = _OCP["TopoDS"]
    BRep_Tool = _OCP["BRep_Tool"]
    ex_v = _OCP["TopExp_Explorer"](f_occ, _OCP["TopAbs_VERTEX"])
    nx, ny, nz = float(n_hat[0]), float(n_hat[1]), float(n_hat[2])
    slo = math.inf
    shi = -math.inf
    while ex_v.More():
        pt = BRep_Tool.Pnt_s(TopoDS.Vertex(ex_v.Current()))
        p = pt.X() * nx + pt.Y() * ny + pt.Z() * nz
        if p < slo: slo = p
        if p > shi: shi = p
        ex_v.Next()
    if slo > shi:
        return None
    return slo, shi


def _classify(shape, nf_min: int):
    """(occ, faces, info per face, plane faces grouped by parallel normal) of a single solid with Plane and Cylinder faces only, else None."""
    _ensure_ocp()
    occ = shape.wrapped if hasattr(shape, "wrapped") else shape
    ex_s = _OCP["TopExp_Explorer"](occ, _OCP["TopAbs_SOLID"])
    if not ex_s.More():
        return None
    ex_s.Next()
    if ex_s.More():
        return None

    TopoDS = _OCP["TopoDS"]
    Surf = _OCP["BRepAdaptor_Surface"]
    GPlane = _OCP["GeomAbs_Plane"]
    GCyl = _OCP["GeomAbs_Cylinder"]
    fmap = _OCP["ShapeMap"]()
    _OCP["TopExp"].MapShapes_s(occ, _OCP["TopAbs_FACE"], fmap)
    nf = fmap.Extent()
    if nf < nf_min:
        return None
    faces_occ = []
    f_info = []
    groups: list[list[int]] = []
    for fid in range(1, nf + 1):
        f = TopoDS.Face(fmap.FindKey(fid))
        s = Surf(f, False)
        st = s.GetType()
        if st != GPlane and st != GCyl:
            return None
        if st == GPlane:
            pl = s.Plane()
            ax = pl.Axis().Direction()
            loc = pl.Location()
            n = _canon_unit(np.array([ax.X(), ax.Y(), ax.Z()], dtype=np.float64))
            d = float(loc.X() * n[0] + loc.Y() * n[1] + loc.Z() * n[2])
            f_info.append({"kind": 0, "n": n, "d": d, "fid": fid})
        else:
            cy = s.Cylinder()
            ax = cy.Axis().Direction()
            loc = cy.Location()
            a = _canon_unit(np.array([ax.X(), ax.Y(), ax.Z()], dtype=np.float64))
            o = np.array([loc.X(), loc.Y(), loc.Z()], dtype=np.float64)
            f_info.append({"kind": 1, "ax": a, "orig": o, "r": float(cy.Radius()), "fid": fid})
        faces_occ.append(f)
    for idx, fi in enumerate(f_info):
        if fi["kind"] != 0:
            continue
        for g in groups:
            if abs(float(fi["n"] @ f_info[g[0]]["n"])) > 1.0 - 1e-6:
                g.append(idx)
                break
        else:
            groups.append([idx])
    return occ, faces_occ, f_info, groups


def _walls_along(f_info: list, caps, n_hat: np.ndarray) -> bool:
    """Every face but the caps is a plane or cylinder parallel to n_hat (checked before any wire or vertex walk)."""
    for idx, fi in enumerate(f_info):
        if idx in caps:
            continue
        if fi["kind"] == 0:
            if abs(float(fi["n"] @ n_hat)) > 1e-5:
                return False
        elif abs(float(fi["ax"] @ n_hat)) < 1.0 - 1e-5:
            return False
    return True


def detect_prism(shape) -> dict | None:
    """Detect if `shape` is a single-solid pure swept prism with Plane/Cylinder walls.

    Zero BRepGProp and zero BRepBndLib: Pass 1 checks surface types and parallel plane grouping;
    Pass 2 computes exact Green's theorem cap areas, vertex wall spans, and caches analytic cap wires.
    """
    cl = _classify(shape, 5)
    if cl is None:
        return None
    occ, faces_occ, f_info, groups = cl
    nf = len(f_info)
    TopoDS = _OCP["TopoDS"]

    cand_groups = [g for g in groups if len(g) == 2]
    if not cand_groups:
        return None

    TopExp = _OCP["TopExp"]
    TopExp_Explorer = _OCP["TopExp_Explorer"]
    TopAbs_EDGE = _OCP["TopAbs_EDGE"]
    BRep_Tool = _OCP["BRep_Tool"]

    # Map all edges and vertices ONCE (O(1) FindIndex instead of per-face vertex explorer & O(nf*ne) IsSame!)
    emap = None
    vmap = None
    v_xyz = None
    edge_v = None

    for g in cand_groups:
        i0, i1 = g[0], g[1]
        fi0, fi1 = f_info[i0], f_info[i1]
        n_hat = fi0["n"]
        d0, d1 = fi0["d"], fi1["d"]
        if d0 > d1:
            i0, i1 = i1, i0
            fi0, fi1 = fi1, fi0
            d0, d1 = d1, d0
        H = d1 - d0
        if H <= 1e-5:
            continue

        if not _walls_along(f_info, (i0, i1), n_hat):
            continue

        if emap is None:
            emap = _OCP["ShapeMap"]()
            TopExp.MapShapes_s(occ, TopAbs_EDGE, emap)
            vmap = _OCP["ShapeMap"]()
            TopExp.MapShapes_s(occ, _OCP["TopAbs_VERTEX"], vmap)
            nv_v = vmap.Extent()
            v_xyz = [None] * (nv_v + 1)
            for vi in range(1, nv_v + 1):
                pt = BRep_Tool.Pnt_s(TopoDS.Vertex(vmap.FindKey(vi)))
                v_xyz[vi] = (pt.X(), pt.Y(), pt.Z())
            ne_e = emap.Extent()
            edge_v = [None] * (ne_e + 1)
            for ei in range(1, ne_e + 1):
                ed_o = TopoDS.Edge(emap.FindKey(ei))
                v0_i = vmap.FindIndex(TopExp.FirstVertex_s(ed_o, False))
                v1_i = vmap.FindIndex(TopExp.LastVertex_s(ed_o, False))
                edge_v[ei] = (v0_i, v1_i)

        nx_, ny_, nz_ = float(n_hat[0]), float(n_hat[1]), float(n_hat[2])
        v_s = [0.0] + [p[0] * nx_ + p[1] * ny_ + p[2] * nz_ for p in v_xyz[1:]]

        # Verify wall spans match [d0, d1] and build O(1) edge_wall_fid map in ONE edge walk per wall!
        tol_h = max(1e-3, 1e-3 * H)
        cyl_walls = {}
        wall_sig = []
        edge_wall_fid = [0] * (emap.Extent() + 1)
        ex_e = TopExp_Explorer()
        ok = True
        for idx, fi in enumerate(f_info):
            if idx == i0 or idx == i1:
                continue
            wfid_i = fi["fid"]
            slo = math.inf
            shi = -math.inf
            ex_e.Init(faces_occ[idx], TopAbs_EDGE)
            while ex_e.More():
                ek = emap.FindIndex(ex_e.Current())
                if ek > 0:
                    edge_wall_fid[ek] = wfid_i
                    v0_i, v1_i = edge_v[ek]
                    if v0_i > 0:
                        s0 = v_s[v0_i]
                        if s0 < slo: slo = s0
                        if s0 > shi: shi = s0
                    if v1_i > 0:
                        s1 = v_s[v1_i]
                        if s1 < slo: slo = s1
                        if s1 > shi: shi = s1
                ex_e.Next()
            if slo > shi or abs(slo - d0) > tol_h or abs(shi - d1) > tol_h:
                ok = False
                break
            if fi["kind"] == 1:
                o_perp = fi["orig"] - float(fi["orig"] @ n_hat) * n_hat
                cyl_walls[wfid_i] = (o_perp, n_hat, fi["r"])
                wall_sig.append((1, wfid_i, round(float(o_perp[0]), 4), round(float(o_perp[1]), 4), round(float(o_perp[2]), 4), round(fi["r"], 4)))
            else:
                wn = fi["n"]
                wall_sig.append((0, wfid_i, round(float(wn[0]), 4), round(float(wn[1]), 4), round(float(wn[2]), 4), round(fi["d"], 4)))
        if not ok:
            continue

        # Analytic Green's theorem area + exact bbox + cached cap wires on bottom cap (zero BRepGProp / BRepBndLib!)
        origin, u_hat, v_hat, n_hat = _make_frame(n_hat, d0)
        g0 = _cap_analytic_geom(faces_occ[i0], origin, u_hat, v_hat, n_hat, emap=emap, edge_wall_fid=edge_wall_fid, fid_self=fi0["fid"])
        if g0 is None:
            continue
        a0, b0, cap_wires, edge_bbs = g0

        # Fast O(edges) top-cap congruence verification (avoids redundant 2nd _cap_analytic_geom / BRepAdaptor_Curve pass!):
        # since all remaining faces are vertical planes/cylinders spanning [d0, d1] and only 2 faces are normal to n_hat,
        # matching wire count, edge count, wall-face incidence, and vertex (u, v) span guarantees top cap == bot cap + H*n_hat.
        n_edges_bot = sum(len(w_) for w_ in cap_wires)
        ux_, uy_, uz_ = float(u_hat[0]), float(u_hat[1]), float(u_hat[2])
        vx_, vy_, vz_ = float(v_hat[0]), float(v_hat[1]), float(v_hat[2])
        u0_lo, u0_hi = _bb_span_along(b0, u_hat)
        v0_lo, v0_hi = _bb_span_along(b0, v_hat)
        diag_uv = math.hypot(u0_hi - u0_lo, v0_hi - v0_lo)
        tol_uv = max(1e-3, 1e-3 * diag_uv)

        n_edges_top = 0
        top_ok = True
        vu_t0 = vv_t0 = math.inf; vu_t1 = vv_t1 = -math.inf
        ex_e.Init(faces_occ[i1], TopAbs_EDGE)
        while ex_e.More():
            ek = emap.FindIndex(ex_e.Current())
            if ek <= 0 or edge_wall_fid[ek] <= 0 or edge_wall_fid[ek] == fi1["fid"]:
                top_ok = False
                break
            n_edges_top += 1
            v0_i, v1_i = edge_v[ek]
            if v0_i > 0:
                px, py, pz = v_xyz[v0_i]
                pu = px * ux_ + py * uy_ + pz * uz_; pv = px * vx_ + py * vy_ + pz * vz_
                if pu < vu_t0: vu_t0 = pu
                if pu > vu_t1: vu_t1 = pu
                if pv < vv_t0: vv_t0 = pv
                if pv > vv_t1: vv_t1 = pv
            if v1_i > 0:
                px, py, pz = v_xyz[v1_i]
                pu = px * ux_ + py * uy_ + pz * uz_; pv = px * vx_ + py * vy_ + pz * vz_
                if pu < vu_t0: vu_t0 = pu
                if pu > vu_t1: vu_t1 = pu
                if pv < vv_t0: vv_t0 = pv
                if pv > vv_t1: vv_t1 = pv
            ex_e.Next()
        if not top_ok or n_edges_top != n_edges_bot:
            continue

        # Record exact vertex (u, v) span from v_xyz and verify top cap vertex span matches bottom cap
        vu_b0 = vv_b0 = math.inf; vu_b1 = vv_b1 = -math.inf
        vu0 = vv0 = math.inf; vu1 = vv1 = -math.inf
        for vi_a in range(1, len(v_xyz)):
            px, py, pz = v_xyz[vi_a]
            pu = px * ux_ + py * uy_ + pz * uz_
            pv = px * vx_ + py * vy_ + pz * vz_
            if pu < vu0: vu0 = pu
            if pu > vu1: vu1 = pu
            if pv < vv0: vv0 = pv
            if pv > vv1: vv1 = pv
            if abs(v_s[vi_a] - d0) <= tol_h:
                if pu < vu_b0: vu_b0 = pu
                if pu > vu_b1: vu_b1 = pu
                if pv < vv_b0: vv_b0 = pv
                if pv > vv_b1: vv_b1 = pv
        if (abs(vu_t0 - vu_b0) > tol_uv or abs(vu_t1 - vu_b1) > tol_uv
                or abs(vv_t0 - vv_b0) > tol_uv or abs(vv_t1 - vv_b1) > tol_uv):
            continue

        # Exact face_bb for every face: top cap == b0 + H * n_hat, walls == edge_bb extruded by H * n_hat
        hx, hy, hz = H * nx_, H * ny_, H * nz_
        b1 = (b0[0] + hx, b0[1] + hy, b0[2] + hz, b0[3] + hx, b0[4] + hy, b0[5] + hz)
        face_bb = np.empty((nf, 6), dtype=np.float64)
        face_bb[i0] = b0
        face_bb[i1] = b1
        for idx, fi in enumerate(f_info):
            if idx == i0 or idx == i1:
                continue
            eb = edge_bbs.get(fi["fid"])
            if eb is not None:
                face_bb[idx, 0] = min(eb[0], eb[0] + hx)
                face_bb[idx, 1] = min(eb[1], eb[1] + hy)
                face_bb[idx, 2] = min(eb[2], eb[2] + hz)
                face_bb[idx, 3] = max(eb[3], eb[3] + hx)
                face_bb[idx, 4] = max(eb[4], eb[4] + hy)
                face_bb[idx, 5] = max(eb[5], eb[5] + hz)
            else:
                face_bb[idx] = (
                    min(b0[0], b1[0]), min(b0[1], b1[1]), min(b0[2], b1[2]),
                    max(b0[3], b1[3]), max(b0[4], b1[4]), max(b0[5], b1[5]),
                )

        return {
            "nf": nf,
            "fid_bot": fi0["fid"],
            "fid_top": fi1["fid"],
            "area_cap": a0,
            "d_bot": d0,
            "d_top": d1,
            "H": H,
            "origin": origin,
            "u_hat": u_hat,
            "v_hat": v_hat,
            "n_hat": n_hat,
            "uv_span": (u0_lo, u0_hi, v0_lo, v0_hi),
            "uv_vert_span": (vu0, vu1, vv0, vv1),
            "cyl_walls": cyl_walls,
            "wall_sig": tuple(wall_sig),
            "face_bb": face_bb,
            "_cap_wires": cap_wires,
        }
    return None


def _detect_prism_same_xsec(shape, prev_prism: dict) -> dict | None:
    """Fast O(nf) check for axial-only prism update: zero BRepGProp and Bnd_Box, C++ MapShapes, Surf(f, False)."""
    _ensure_ocp()
    occ = shape.wrapped if hasattr(shape, "wrapped") else shape
    ex_s = _OCP["TopExp_Explorer"](occ, _OCP["TopAbs_SOLID"])
    if not ex_s.More():
        return None
    ex_s.Next()
    if ex_s.More():
        return None

    prev_nf = prev_prism["nf"]
    fmap = _OCP["ShapeMap"]()
    _OCP["TopExp"].MapShapes_s(occ, _OCP["TopAbs_FACE"], fmap)
    if fmap.Extent() != prev_nf:
        return None

    TopoDS = _OCP["TopoDS"]
    Surf = _OCP["BRepAdaptor_Surface"]
    GPlane = _OCP["GeomAbs_Plane"]
    GCyl = _OCP["GeomAbs_Cylinder"]

    prev_n = prev_prism["n_hat"]
    pnx, pny, pnz = float(prev_n[0]), float(prev_n[1]), float(prev_n[2])
    prev_fb = prev_prism["fid_bot"]
    prev_ft = prev_prism["fid_top"]
    prev_ws = prev_prism["wall_sig"]

    def _cu3(x: float, y: float, z: float):
        nm = math.sqrt(x * x + y * y + z * z)
        if nm <= 1e-15:
            return 0.0, 0.0, 1.0
        inv = 1.0 / nm
        x *= inv; y *= inv; z *= inv
        if abs(x) > 1e-6:
            return (-x, -y, -z) if x < 0.0 else (x, y, z)
        if abs(y) > 1e-6:
            return (-x, -y, -z) if y < 0.0 else (x, y, z)
        if abs(z) > 1e-6:
            return (-x, -y, -z) if z < 0.0 else (x, y, z)
        return x, y, z

    wall_sig = []
    d_bot = d_top = None
    for fid in range(1, prev_nf + 1):
        f = TopoDS.Face(fmap.FindKey(fid))
        s = Surf(f, False)
        st = s.GetType()
        if st != GPlane and st != GCyl:
            return None
        if fid == prev_fb or fid == prev_ft:
            if st != GPlane:
                return None
            pl = s.Plane()
            ax = pl.Axis().Direction()
            loc = pl.Location()
            nx, ny, nz = _cu3(ax.X(), ax.Y(), ax.Z())
            if abs(nx * pnx + ny * pny + nz * pnz) < 1.0 - 1e-6:
                return None
            d = loc.X() * pnx + loc.Y() * pny + loc.Z() * pnz
            if fid == prev_fb:
                d_bot = d
            else:
                d_top = d
        else:
            if st == GPlane:
                pl = s.Plane()
                ax = pl.Axis().Direction()
                loc = pl.Location()
                wnx, wny, wnz = _cu3(ax.X(), ax.Y(), ax.Z())
                if abs(wnx * pnx + wny * pny + wnz * pnz) > 1e-5:
                    return None
                wd = loc.X() * wnx + loc.Y() * wny + loc.Z() * wnz
                wall_sig.append((0, fid, round(wnx, 4), round(wny, 4), round(wnz, 4), round(wd, 4)))
            else:
                cy = s.Cylinder()
                ax = cy.Axis().Direction()
                loc = cy.Location()
                ax_, ay_, az_ = _cu3(ax.X(), ax.Y(), ax.Z())
                if abs(ax_ * pnx + ay_ * pny + az_ * pnz) < 1.0 - 1e-5:
                    return None
                ox_, oy_, oz_ = loc.X(), loc.Y(), loc.Z()
                op = ox_ * pnx + oy_ * pny + oz_ * pnz
                wall_sig.append((1, fid, round(ox_ - op * pnx, 4), round(oy_ - op * pny, 4), round(oz_ - op * pnz, 4), round(float(cy.Radius()), 4)))

    if d_bot is None or d_top is None or tuple(wall_sig) != prev_ws:
        return None
    H = d_top - d_bot
    if H <= 1e-5:
        return None

    # Zero-BRepBndLib vertex span check along n_hat and (u_hat, v_hat)
    vmap = _OCP["ShapeMap"]()
    _OCP["TopExp"].MapShapes_s(occ, _OCP["TopAbs_VERTEX"], vmap)
    nv_v = vmap.Extent()
    if nv_v < 2:
        return None
    BRep_Tool = _OCP["BRep_Tool"]
    u_hat = prev_prism["u_hat"]; v_hat = prev_prism["v_hat"]
    ux_, uy_, uz_ = float(u_hat[0]), float(u_hat[1]), float(u_hat[2])
    vx_, vy_, vz_ = float(v_hat[0]), float(v_hat[1]), float(v_hat[2])
    slo = vu0 = vv0 = math.inf
    shi = vu1 = vv1 = -math.inf
    for vi in range(1, nv_v + 1):
        pt = BRep_Tool.Pnt_s(TopoDS.Vertex(vmap.FindKey(vi)))
        px, py, pz = pt.X(), pt.Y(), pt.Z()
        ps = px * pnx + py * pny + pz * pnz
        pu = px * ux_ + py * uy_ + pz * uz_
        pv = px * vx_ + py * vy_ + pz * vz_
        if ps < slo: slo = ps
        if ps > shi: shi = ps
        if pu < vu0: vu0 = pu
        if pu > vu1: vu1 = pu
        if pv < vv0: vv0 = pv
        if pv > vv1: vv1 = pv
    tol_h = max(1e-3, 1e-3 * H)
    if abs(slo - d_bot) > tol_h or abs(shi - d_top) > tol_h:
        return None
    uv_prev = prev_prism.get("uv_span")
    uv_vprev = prev_prism.get("uv_vert_span")
    if uv_vprev is not None:
        diag_uv = math.hypot(uv_vprev[1] - uv_vprev[0], uv_vprev[3] - uv_vprev[2])
        tol_uv = max(1e-3, 1e-3 * max(diag_uv, 1.0))
        if abs(vu0 - uv_vprev[0]) > tol_uv or abs(vu1 - uv_vprev[1]) > tol_uv or abs(vv0 - uv_vprev[2]) > tol_uv or abs(vv1 - uv_vprev[3]) > tol_uv:
            return None

    return {
        "d_bot": d_bot,
        "d_top": d_top,
        "H": H,
        "origin": d_bot * prev_n,
        "u_hat": u_hat,
        "v_hat": v_hat,
        "n_hat": prev_n,
        "fid_bot": prev_fb,
        "fid_top": prev_ft,
        "area_cap": prev_prism["area_cap"],
        "cyl_walls": prev_prism["cyl_walls"],
        "wall_sig": prev_ws,
        "nf": prev_nf,
        "uv_span": uv_prev,
        "uv_vert_span": uv_vprev,
        "face_bb": None,
    }


def _close_loop(w_pts: list, w_fids: list, outer: bool, tol: float, all_pts: list, all_fids: list, loop_ptr: list, bnd_segs: list) -> bool:
    """Append one loop to the cap's lists: no doubled end point, the outer loop counter-clockwise and holes clockwise. False: fewer than 3 points."""
    while len(w_pts) > 2 and math.hypot(w_pts[-1][0] - w_pts[0][0], w_pts[-1][1] - w_pts[0][1]) < tol:
        w_pts.pop()
        w_fids.pop()
    n_l = len(w_pts)
    if n_l < 3:
        return False
    area2 = 0.0
    for k in range(n_l):
        x0, y0 = w_pts[k]
        x1, y1 = w_pts[(k + 1) % n_l]
        area2 += x0 * y1 - y0 * x1
    if outer != (area2 > 0.0):
        # [p0, p_{n-1}, ..., p1]: segment j is then the reverse of the old segment n - 1 - j
        w_pts = [w_pts[0]] + w_pts[1:][::-1]
        w_fids = w_fids[::-1]
    base = len(all_pts)
    all_pts.extend(w_pts)
    all_fids.extend(w_fids)
    for k in range(n_l):
        bnd_segs.append((base + k, base + ((k + 1) % n_l)))
    loop_ptr.append(len(all_pts))
    return True


def _loop_arrays(all_pts: list, loop_ptr: list, bnd_segs: list, all_fids: list):
    return (
        np.asarray(all_pts, dtype=np.float64),
        np.asarray(loop_ptr, dtype=np.int32),
        np.asarray(bnd_segs, dtype=np.int64),
        np.asarray(all_fids, dtype=np.int32),
    )


def _extract_cap_loops(prism: dict, size_mm: float, curv: int):
    """Extract oriented 2D boundary loops of the bottom cap face + wall face ID per segment.

    Uses the analytic Line/Circle wire data cached by detect_prism (zero OCP calls).
    Returns (pts_uv (nb, 2), loop_ptr (nl+1,), bnd_seg (nb, 2), bnd_fid (nb,)) or None.
    """
    all_pts = []
    all_fids = []
    loop_ptr = [0]
    bnd_segs = []
    min_seg_tol = max(1e-6, 1e-5 * size_mm)
    inv_2pi = 1.0 / (2.0 * math.pi)
    for li, w_edges in enumerate(prism["_cap_wires"]):
        w_pts = []
        w_fids = []
        for ed in w_edges:
            if ed[0] == 0:
                _, wfid, u0, v0, u1, v1, L = ed
                if L < min_seg_tol:
                    continue
                n_seg = max(1, int(math.ceil(L / size_mm)))
                du = (u1 - u0) / n_seg
                dv = (v1 - v0) / n_seg
                for k in range(n_seg):
                    pu = u0 + k * du
                    pv = v0 + k * dv
                    if w_pts and math.hypot(pu - w_pts[-1][0], pv - w_pts[-1][1]) < min_seg_tol:
                        continue
                    w_pts.append((pu, pv))
                    w_fids.append(wfid)
            else:
                _, wfid, cu, cv, xdu, xdv, ydu, ydv, R, t0, t1 = ed
                dth = abs(t1 - t0)
                L = R * dth
                if L < min_seg_tol:
                    continue
                n_curv = int(math.ceil(1.03 * dth * curv * inv_2pi)) if curv > 0 else 0
                n_size = int(math.ceil(L / size_mm))
                n_min = 8 if dth > 6.0 else 2
                n_seg = max(n_curv, n_size, n_min)
                dt = (t1 - t0) / n_seg
                for k in range(n_seg):
                    tk = t0 + k * dt
                    ctk = math.cos(tk); stk = math.sin(tk)
                    pu = cu + R * (ctk * xdu + stk * ydu)
                    pv = cv + R * (ctk * xdv + stk * ydv)
                    if w_pts and math.hypot(pu - w_pts[-1][0], pv - w_pts[-1][1]) < min_seg_tol:
                        continue
                    w_pts.append((pu, pv))
                    w_fids.append(wfid)

        if not _close_loop(w_pts, w_fids, li == 0, min_seg_tol, all_pts, all_fids, loop_ptr, bnd_segs):
            return None

    return _loop_arrays(all_pts, loop_ptr, bnd_segs, all_fids)


def _iso_density(prism: dict, cap: dict, size_mm: float) -> float | None:
    """Nodes of an isotropic tet10 mesh of this prism per point and side of its cap mesh; K layers have 2K + 1.

    Fitted to the cold mesher on 2700 random plates, blocks and discs with 0 to 2 holes. A wide cap needs 2.1 + 1.3 H / size, a
    plate one element thick no less than 3.4, and the outline (its share of the points and sides) adds to both. None for a section
    about one element wide: the count varies too much there.
    """
    n2, m2, nb = len(cap["uv"]), len(cap["tri2"]), len(cap["bnd_seg"])
    b, x = nb / (n2 + (3 * m2 + nb) / 2), prism["H"] / size_mm
    if b > 0.2 and cap["size"] > 1.05 * math.sqrt((4.0 / math.sqrt(3.0)) * prism["area_cap"] / m2):
        return None
    return max(2.1 + 1.3 * x + b * (3.2 + 2.9 * x), 3.4 + 2.0 * b) * (cap["size"] / size_mm) ** 2


def _cyl_args(cyl_walls: dict):
    """The cylinder walls for the native extrusion: (ids pointer, axis and radius pointer, count, the arrays behind them)."""
    cf_arr = np.array(list(cyl_walls.keys()), dtype=np.int32)
    cp_arr = np.array([[*o, *a, r] for (o, a, r) in cyl_walls.values()], dtype=np.float64)
    return cf_arr.ctypes.data_as(_C_I32_P), cp_arr.ctypes.data_as(_C_DBL_P), len(cf_arr), (cf_arr, cp_arr)


def _t10_arrays(n10: int, m4: int, nbf: int):
    """Output arrays of the native tet10 extrusion: X, conn (gmsh), conn (CalculiX), quality, boundary faces, moved nodes."""
    return (
        _kn.x_with_room(n10),
        np.empty((m4, 10), dtype=np.int64),
        np.empty((m4, 10), dtype=np.int64),
        np.empty(m4, dtype=np.float64),
        (np.empty(nbf, dtype=np.int64), np.empty(nbf, dtype=np.int64), np.empty((nbf, 3), dtype=np.int64),
         np.empty((nbf, 3), dtype=np.int64), np.empty(nbf, dtype=np.int32)),
        np.zeros(n10, dtype=np.uint8),
    )


def _straighten(X10: np.ndarray, conn10: np.ndarray, moved: np.ndarray, n_cyl: int) -> bool:
    """Straighten curved elements that are inverted, and tell t10_fast that the mesh is checked. False: some stay inverted."""
    n10 = len(X10)
    cand = _kn.select_marked_mid(conn10, moved) if n_cyl > 0 else np.empty(0, dtype=np.int64)
    bad_cur = np.empty(0, dtype=np.int64)
    for _ in range(6):
        if not len(cand):
            bad_cur = np.empty(0, dtype=np.int64)
            break
        inv_m = _kn.inverted_subset(X10, conn10, cand)
        bad_cur = cand[inv_m]
        if not len(bad_cur):
            break
        ch_n = np.zeros(n10, dtype=np.uint8)
        for (ci_, cj_), ck_ in _kn.MID.items():
            mk = conn10[bad_cur, ck_]
            X10[mk] = 0.5 * (X10[conn10[bad_cur, ci_]] + X10[conn10[bad_cur, cj_]])
            ch_n[mk] = 1
        cand = _kn.select_marked_mid(conn10, ch_n)
    if len(bad_cur):
        return False
    from . import t10_fast as _t10
    _t10.VERIFIED = (X10, conn10)
    return True


def _wall_nodes(fn: dict, w_fids: np.ndarray, w_c3: np.ndarray, w_m3: np.ndarray):
    """fn of the wall faces from their boundary triangles."""
    if len(w_fids):
        ord_w = np.argsort(w_fids, kind="stable")
        wf_s = w_fids[ord_w]
        cuts_w = np.flatnonzero(np.diff(wf_s)) + 1
        st_w = np.concatenate(([0], cuts_w))
        en_w = np.concatenate((cuts_w, [len(wf_s)]))
        for s_i, e_i in zip(st_w, en_w):
            idx_w = ord_w[s_i:e_i]
            fn[int(wf_s[s_i])] = np.unique(np.concatenate([w_c3[idx_w].ravel(), w_m3[idx_w].ravel()]))


def _extrude_and_tet10(prism: dict, cap: dict, size_mm: float, K: int | None = None, t_cap: float = 0.0, retry_hint: bool = False):
    """Run C++ prism extrusion -> tet4->tet10 -> analytic cylinder midside projection -> fn/fid tables."""
    pc = time.perf_counter
    uv = cap["uv"]
    tri2 = cap["tri2"]
    bnd_seg = cap["bnd_seg"]
    bnd_fid = cap["bnd_fid"]
    n2 = len(uv)
    m2 = len(tri2)
    nb = len(bnd_seg)

    H = prism["H"]
    frame = np.concatenate([prism["origin"], prism["u_hat"], prism["v_hat"], prism["n_hat"]]).astype(np.float64)

    # K layers for the node count of an isotropic mesh, a few more where the measured tet4 quality asks for them (at most 12 % over the count)
    t0 = pc()
    want = _iso_density(prism, cap, size_mm)
    if want is None:
        return None
    k_cap = max(1, int((1.12 * want - 1) / 2))
    K0 = min(k_cap, max(1, int(round((want - 1) / 2)))) if K is None else max(1, int(K))

    # Zero-allocation exact 2-layer quality evaluation (identical to that of all K layers)
    def _eval_k_fast(k_layers: int):
        qm_c = ctypes.c_double(0.0)
        qmean_c = ctypes.c_double(0.0)
        nb_c = ctypes.c_int64(0)
        _SWEEP_LIB.fm_prism_layer_qual(
            uv.ctypes.data_as(_C_DBL_P), tri2.ctypes.data_as(_C_I64_P), m2,
            float(H) / float(k_layers), 0, int(k_layers), 0.16,
            ctypes.byref(qm_c), ctypes.byref(qmean_c), ctypes.byref(nb_c),
        )
        return (k_layers, qm_c.value, qmean_c.value, nb_c.value)

    best_f = _eval_k_fast(K0)
    if K is None:
        cands_f = [best_f]
        if 2 * K0 - 1 >= 0.9 * want and best_f[3] == 0 and best_f[2] < 0.675:
            nxt = _eval_k_fast(K0 - 1)
            cands_f.append(nxt)
            if nxt[1] >= 0.16 and nxt[2] > best_f[2] + 0.005:
                best_f = nxt
        ku = K0
        while (best_f[1] < 0.16 or best_f[2] < 0.655) and ku < k_cap and 3 * (ku + 1) * m2 <= 600000:
            ku += 1
            nxt = _eval_k_fast(ku)
            cands_f.append(nxt)
            if nxt[1] >= 0.16 and (best_f[1] < 0.16 or nxt[2] > best_f[2] + 0.002):
                best_f = nxt
            elif best_f[1] < 0.16 and nxt[1] > best_f[1] + 1e-4:
                best_f = nxt
            else:
                break
        valid_f = [c for c in cands_f if c[1] >= 0.155]
        best_f = max(valid_f, key=lambda c: c[2]) if valid_f else max(cands_f, key=lambda c: c[1])

    K_use, q_min, q_mean, _ = best_f
    if q_min < 0.15 or q_mean < 0.63 or (H / K_use) < 0.38 * size_mm:
        return None
    t_ext = pc() - t0
    if retry_hint and 2 * K_use + 1 < 0.9 * want:
        return cap["size"] * math.sqrt((2 * K_use + 1) / want)  # too few whole layers fit: the cap size that makes up for it

    # Direct closed-form structured tet10 extrusion + analytic cylinder midsides + exact bf & fn
    t0 = pc()
    n10_c = ctypes.c_int64(0)
    m4_c = ctypes.c_int64(0)
    nbf_c = ctypes.c_int64(0)
    e2_c = ctypes.c_int64(0)
    st_p = ctypes.c_void_p()
    ok_p1 = _SWEEP_LIB.fm_extrude_prism_tet10_phase1(
        n2, tri2.ctypes.data_as(_C_I64_P), m2,
        bnd_seg.ctypes.data_as(_C_I64_P), nb,
        int(K_use), int(prism["fid_bot"]), int(prism["fid_top"]),
        ctypes.byref(n10_c), ctypes.byref(m4_c), ctypes.byref(nbf_c), ctypes.byref(e2_c), ctypes.byref(st_p),
    )
    if not ok_p1:
        return None
    n10 = n10_c.value
    m4_v = m4_c.value
    nbf_v = nbf_c.value
    e2_v = e2_c.value
    n4 = (K_use + 1) * n2
    cyl_walls = prism["cyl_walls"]
    cf_p, cp_p, n_cyl, _cyl = _cyl_args(cyl_walls)
    X10, conn10, conn_ccx, qual10, (bf_el, bf_k, bf_c3, bf_m3, bf_fid), moved = _t10_arrays(n10, m4_v, nbf_v)
    _SWEEP_LIB.fm_extrude_prism_tet10_phase2(
        st_p, uv.ctypes.data_as(_C_DBL_P), tri2.ctypes.data_as(_C_I64_P),
        bnd_seg.ctypes.data_as(_C_I64_P), bnd_fid.ctypes.data_as(_C_I32_P),
        frame.ctypes.data_as(_C_DBL_P), float(H),
        cf_p, cp_p, n_cyl,
        X10.ctypes.data_as(_C_DBL_P), conn10.ctypes.data_as(_C_I64_P),
        conn_ccx.ctypes.data_as(_C_I64_P), qual10.ctypes.data_as(_C_DBL_P),
        bf_el.ctypes.data_as(_C_I64_P), bf_k.ctypes.data_as(_C_I64_P),
        bf_c3.ctypes.data_as(_C_I64_P), bf_m3.ctypes.data_as(_C_I64_P),
        bf_fid.ctypes.data_as(_C_I32_P), moved.ctypes.data_as(_C_U8_P),
    )
    t_edges = pc() - t0

    t0 = pc()
    if not _straighten(X10, conn10, moved, n_cyl):
        return None
    t_proj = pc() - t0

    t0 = pc()
    fn = {
        int(prism["fid_bot"]): np.concatenate([
            np.arange(0, n2, dtype=np.int64),
            np.arange(n4, n4 + e2_v, dtype=np.int64),
        ]),
        int(prism["fid_top"]): np.concatenate([
            np.arange(K_use * n2, (K_use + 1) * n2, dtype=np.int64),
            np.arange(n4 + K_use * e2_v, n4 + (K_use + 1) * e2_v, dtype=np.int64),
        ]),
    }
    w_fids = bf_fid[2 * m2:]
    w_c3 = bf_c3[2 * m2:]
    w_m3 = bf_m3[2 * m2:]
    _wall_nodes(fn, w_fids, w_c3, w_m3)
    t_fn = pc() - t0

    return {
        "X": X10,
        "conn_gmsh": conn10,
        "conn_ccx": conn_ccx,
        "bf_pre": (bf_el, bf_k, bf_c3, bf_m3, bf_fid.astype(np.int64)),
        "fn": fn,
        "fid_keys": None,
        "fid_vals": None,
        "surf_tris": bf_c3,
        "face_tris": None,
        "edge_pairs": None,
        "n4": int(n4),
        "qual": qual10,
        "face_bb": prism["face_bb"],
        "repeatable": True,
        "conformal": True,
        "prism": {
            "d_bot": prism["d_bot"],
            "H": H,
            "K": K_use,
            "n_hat": prism["n_hat"],
            "u_hat": prism["u_hat"],
            "v_hat": prism["v_hat"],
            "origin": prism["origin"],
            "uv_span": prism.get("uv_span"),
            "uv_vert_span": prism.get("uv_vert_span"),
            "fid_bot": prism["fid_bot"],
            "fid_top": prism["fid_top"],
            "area_cap": prism["area_cap"],
            "cyl_walls": prism["cyl_walls"],
            "wall_sig": prism["wall_sig"],
            "nf": prism["nf"],
            "q0_min": float(q_min),
            "q0_mean": float(q_mean),
            "cap": cap,
        },
        "stages": {
            "sw_cap2d": t_cap,
            "sw_extrude": t_ext,
            "t10_edges": t_edges,
            "t10_proj": t_proj,
            "t10_fn": t_fn,
        },
    }


def _mesh_cap_2d(prism: dict, pts_uv: np.ndarray, loop_ptr: np.ndarray, size_mm: float, curv: int):
    n2_c = ctypes.c_int64(0)
    m2_c = ctypes.c_int64(0)
    state = _kn.State(_SWEEP_LIB)
    min_sz = float(size_mm) / 20.0 if curv else float(size_mm)
    bb = prism["face_bb"]
    diag = math.sqrt((float(bb[:, 3].max()) - float(bb[:, 0].min())) ** 2 +
                     (float(bb[:, 4].max()) - float(bb[:, 1].min())) ** 2 +
                     (float(bb[:, 5].max()) - float(bb[:, 2].min())) ** 2)
    grade = 0.22 if (diag / max(float(size_mm), 1e-9)) < 35.0 else 0.165
    ok = _SWEEP_LIB.fm_mesh_2d_phase1(
        pts_uv.ctypes.data_as(_C_DBL_P), len(pts_uv),
        loop_ptr.ctypes.data_as(_C_I32_P), len(loop_ptr) - 1,
        float(size_mm), float(min_sz), float(grade), 200000,
        ctypes.byref(n2_c), ctypes.byref(m2_c), ctypes.byref(state),
    )
    if not ok or n2_c.value < 3 or m2_c.value < 1:
        return None
    uv = np.empty((n2_c.value, 2), dtype=np.float64)
    tri2 = np.empty((m2_c.value, 3), dtype=np.int64)
    _SWEEP_LIB.fm_mesh_2d_phase2(state.take(), uv.ctypes.data_as(_C_DBL_P), tri2.ctypes.data_as(_C_I64_P))
    return uv, tri2


def _sweep_prism_with_retry(prism: dict, size_mm: float, curv: int, t0: float):
    """Mesh the cap and extrude it; a plate too thin for the whole number of layers it needs gets a finer cap instead, once."""
    pc = time.perf_counter
    cap_size = size_mm
    for last in (False, True):
        loops = _extract_cap_loops(prism, cap_size, curv)
        m2d = _mesh_cap_2d(prism, loops[0], loops[1], cap_size, curv) if loops is not None else None
        if m2d is None:
            return None
        cap = {"uv": m2d[0], "tri2": m2d[1], "bnd_seg": loops[2], "bnd_fid": loops[3], "size": cap_size}
        res = _extrude_and_tet10(prism, cap, size_mm, t_cap=pc() - t0, retry_hint=not last)
        if not isinstance(res, float):
            return res
        cap_size = res


def try_sweep_cold(shape, size_mm: float, curv: int) -> dict | None:
    """Attempt fast native swept-prism meshing on `shape`. Returns cold-mesh dict or None."""
    if not SWEEP_AVAILABLE or not _kn.NATIVE_AVAILABLE:
        return None
    if os.environ.get("FM_SWEEP", "1") == "0":
        return None
    t0 = time.perf_counter()
    prism = detect_prism(shape)
    if prism is None:
        return None
    return _sweep_prism_with_retry(prism, float(size_mm), int(curv or 0), t0)


def try_sweep_update(prev_prism: dict, prev_mesh: dict, shape_new, size_mm: float, curv: int):
    """Fast update when previous mesh is a swept prism.

    Returns:
      ("moved", X_new, inv, qual, new_prism, stages)   -> exact axial stretch, same_conn=True!
      ("reextrude", cold_dict)                          -> cached 2D cap + new K, zero 2D remesh!
      ("remesh", cold_dict)                             -> new prism (e.g. extra through-hole topo)!
      None                                              -> fall through to standard move_fast / cold_mesher
    """
    if not SWEEP_AVAILABLE or not _kn.NATIVE_AVAILABLE:
        return None
    if os.environ.get("FM_SWEEP", "1") == "0":
        return None
    pc = time.perf_counter
    t0 = pc()
    p1 = _detect_prism_same_xsec(shape_new, prev_prism)
    same_xsec = (p1 is not None)
    if not same_xsec:
        p1 = detect_prism(shape_new)
        if p1 is None:
            return None
        same_axis = abs(float(p1["n_hat"] @ prev_prism["n_hat"])) > 1.0 - 1e-6
        same_xsec = (
            same_axis
            and p1["nf"] == prev_prism["nf"]
            and p1["fid_bot"] == prev_prism["fid_bot"]
            and p1["fid_top"] == prev_prism["fid_top"]
            and p1["wall_sig"] == prev_prism["wall_sig"]
        )
    t_det = pc() - t0

    if same_xsec:
        t1 = pc()
        X0 = prev_mesh["X"]
        n_hat = np.ascontiguousarray(prev_prism["n_hat"], dtype=np.float64)
        d0_old, H_old = prev_prism["d_bot"], prev_prism["H"]
        d0_new, H_new = p1["d_bot"], p1["H"]
        cap_p = prev_prism["cap"]
        uv_p = cap_p["uv"]; tri2_p = cap_p["tri2"]
        K_p = int(prev_prism["K"])
        qm_c = ctypes.c_double(0.0); qmean_c = ctypes.c_double(0.0); nb_c = ctypes.c_int64(0)
        _SWEEP_LIB.fm_prism_layer_qual(
            uv_p.ctypes.data_as(_C_DBL_P), tri2_p.ctypes.data_as(_C_I64_P), len(tri2_p),
            float(H_new) / float(K_p), 0, K_p, 0.0,
            ctypes.byref(qm_c), ctypes.byref(qmean_c), ctypes.byref(nb_c),
        )
        q_min = qm_c.value; q_mean = qmean_c.value
        has_inv = (nb_c.value > 0)
        q0_min, q0_mean = prev_prism["q0_min"], prev_prism["q0_mean"]
        q_min_lim = min(0.15, 0.6 * q0_min)
        if not has_inv and q_min >= q_min_lim and q_mean >= 0.88 * q0_mean:
            X0_c = np.ascontiguousarray(X0, dtype=np.float64)
            X_new = _kn.x_with_room(len(X0_c))
            _SWEEP_LIB.fm_axial_scale(
                X0_c.ctypes.data_as(_C_DBL_P), len(X0_c), n_hat.ctypes.data_as(_C_DBL_P),
                float(d0_old), float(H_old), float(d0_new), float(H_new),
                X_new.ctypes.data_as(_C_DBL_P),
            )
            new_p = dict(prev_prism, d_bot=d0_new, H=H_new, origin=p1["origin"])
            return ("moved", X_new, (), None, new_p, {"sw_detect": t_det, "sw_scale": pc() - t1})

        p1_aligned = dict(p1, u_hat=prev_prism["u_hat"], v_hat=prev_prism["v_hat"],
                          n_hat=prev_prism["n_hat"], origin=d0_new * prev_prism["n_hat"])
        res = _extrude_and_tet10(p1_aligned, prev_prism["cap"], float(size_mm), K=None, t_cap=t_det)
        if isinstance(res, dict):
            return ("reextrude", res)
        return None

    # Cross-section changed (e.g., extra through-hole `topo` step): still a swept prism -> fast fresh sweep!
    if p1["nf"] != prev_prism["nf"]:
        res = _sweep_prism_with_retry(p1, float(size_mm), int(curv or 0), t0)
        if res is not None:
            return ("remesh", res)
    return None
