"""Fast native 2-slab stepped-extrusion sweeper (pocketed plates & stepped bosses).

General geometric rule (no part names): detects any single-solid B-Rep composed exclusively
of Plane and Cylinder faces with a unique sweep axis n_hat where:
  - Planar caps perpendicular to n_hat sit at 3 distinct elevations z0 < z1 < z2 (1 cap each),
    with area(base cap) == area(mid cap) + area(top cap) within 2 %.
  - Every other face is a Plane perpendicular to n_hat's cross-section or a Cylinder parallel
    to n_hat spanning [z0, z2] (full wall), [z1, z2] (step wall), or [z0, z1] (bottom wall).

Meshes the top cap (Region A, active on slabs 0 & 1) and mid cap (Region B, active on slab 0)
with identical shared boundary discretization on the step interface using `fm_mesh_2d_phase1/2`,
extrudes both slabs conformally via `fm_extrude_stepped_tet10_phase1/2`, and provides exact piecewise-linear
axial warm updates keeping 100 % identical connectivity (`same_conn=True`). Zero BREP, zero Gmsh,
100 % repeatable.
"""
from __future__ import annotations

import ctypes
import math
import os
import time
import numpy as np

from . import kernels as _kn
from . import sweep_fast as _sw

_C_DBL_P = _sw._C_DBL_P
_C_I64_P = _sw._C_I64_P
_C_I32_P = _sw._C_I32_P
_C_U8_P = _sw._C_U8_P
_STEPPED_READY = False


def _ensure_lib():
    global _STEPPED_READY
    if _STEPPED_READY:
        return True
    lib = _sw._SWEEP_LIB
    if lib is None or not _sw.SWEEP_AVAILABLE:
        return False
    try:
        lib.fm_extrude_stepped_tet10_phase1.argtypes = [
            ctypes.c_int64, ctypes.c_int64,
            _C_I64_P, ctypes.c_int64, _C_I64_P, ctypes.c_int64,
            _C_I64_P, ctypes.c_int64, _C_I64_P, ctypes.c_int64, _C_I64_P, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _C_I64_P, _C_I64_P, _C_I64_P, _C_I64_P, _C_I64_P, ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.fm_extrude_stepped_tet10_phase1.restype = ctypes.c_int
        lib.fm_extrude_stepped_tet10_phase2.argtypes = [
            ctypes.c_void_p, _C_DBL_P, _C_I64_P, _C_I64_P,
            _C_I64_P, _C_I32_P, _C_I64_P, _C_I32_P, _C_I64_P, _C_I32_P,
            _C_DBL_P, ctypes.c_double, ctypes.c_double,
            _C_I32_P, _C_DBL_P, ctypes.c_int32,
            _C_DBL_P, _C_I64_P, _C_I64_P, _C_DBL_P,
            _C_I64_P, _C_I64_P, _C_I64_P, _C_I64_P, _C_I32_P, _C_U8_P,
        ]
        lib.fm_extrude_stepped_tet10_phase2.restype = None
        lib.fm_stepped_axial_scale.argtypes = [
            _C_DBL_P, ctypes.c_int64, _C_DBL_P,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _C_DBL_P,
        ]
        lib.fm_stepped_axial_scale.restype = None
        _STEPPED_READY = True
        return True
    except AttributeError:
        return False


def detect_stepped_prism(shape) -> dict | None:
    """Detect a single-solid 2-slab stepped extrusion (3 cap elevations, Plane/Cylinder walls)."""
    cl = _sw._classify(shape, 7)
    if cl is None:
        return None
    _, faces_occ, f_info, groups = cl
    nf = len(f_info)

    # exactly 3 caps along the sweep axis
    cand_groups = [g for g in groups if len(g) == 3]
    if not cand_groups:
        return None

    for g in cand_groups:
        n_hat = f_info[g[0]]["n"]
        cap_set = set(g)
        if not _sw._walls_along(f_info, cap_set, n_hat):
            continue
        ok = True

        # Sort the 3 caps by elevation along n_hat
        caps = sorted(g, key=lambda idx: f_info[idx]["d"])
        ds = [f_info[i]["d"] for i in caps]
        if (ds[1] - ds[0]) <= 1e-4 or (ds[2] - ds[1]) <= 1e-4:
            continue
        # Zero-BRepGProp analytic Green's theorem areas & exact cap bboxes
        _, u_tmp, v_tmp, _ = _sw._make_frame(n_hat, ds[0])
        cg = []
        for ci_idx, di_v in zip(caps, ds):
            r_cg = _sw._cap_analytic_geom(faces_occ[ci_idx], di_v * n_hat, u_tmp, v_tmp, n_hat)
            if r_cg is None:
                ok = False
                break
            cg.append(r_cg)
        if not ok:
            continue
        areas = [x[0] for x in cg]
        cap_bbs = {caps[k]: cg[k][1] for k in range(3)}
        # Orient n_hat so caps[0] is the full base cap (area_0 == area_1 + area_2)
        if abs(areas[0] - (areas[1] + areas[2])) <= 0.02 * max(areas[0], 1.0):
            i_bot, i_mid, i_top = caps[0], caps[1], caps[2]
            z0, z1, z2 = ds[0], ds[1], ds[2]
            area_bot = areas[0]
        elif abs(areas[2] - (areas[0] + areas[1])) <= 0.02 * max(areas[2], 1.0):
            n_hat = -n_hat
            i_bot, i_mid, i_top = caps[2], caps[1], caps[0]
            z0, z1, z2 = -ds[2], -ds[1], -ds[0]
            area_bot = areas[2]
        else:
            continue

        H0 = z1 - z0
        H1 = z2 - z1
        H = z2 - z0
        tol_h = max(1e-3, 1e-3 * H)

        cyl_walls = {}
        wall_span = {}  # fid -> 0 (full [z0,z2]), 1 (step [z1,z2]), 2 (bot [z0,z1])
        wall_sig = []
        face_bb = np.empty((nf, 6), dtype=np.float64)
        for ci_k, cbb_k in cap_bbs.items():
            face_bb[ci_k] = cbb_k
        bb_all = (
            min(b[0] for b in cap_bbs.values()), min(b[1] for b in cap_bbs.values()), min(b[2] for b in cap_bbs.values()),
            max(b[3] for b in cap_bbs.values()), max(b[4] for b in cap_bbs.values()), max(b[5] for b in cap_bbs.values()),
        )
        for idx, fi in enumerate(f_info):
            if idx in cap_set:
                continue
            sp_v = _sw._face_vert_span_along(faces_occ[idx], n_hat)
            if sp_v is None:
                ok = False
                break
            slo, shi = sp_v
            if abs(slo - z0) <= tol_h and abs(shi - z2) <= tol_h:
                sp = 0
            elif abs(slo - z1) <= tol_h and abs(shi - z2) <= tol_h:
                sp = 1
            elif abs(slo - z0) <= tol_h and abs(shi - z1) <= tol_h:
                sp = 2
            else:
                ok = False
                break
            fid = fi["fid"]
            wall_span[fid] = sp
            face_bb[idx] = bb_all
            if fi["kind"] == 1:
                o_perp = fi["orig"] - float(fi["orig"] @ n_hat) * n_hat
                cyl_walls[fid] = (o_perp, n_hat, fi["r"])
                wall_sig.append((1, fid, sp, round(float(o_perp[0]), 4), round(float(o_perp[1]), 4), round(float(o_perp[2]), 4), round(fi["r"], 4)))
            else:
                wn = fi["n"]
                wall_sig.append((0, fid, sp, round(float(wn[0]), 4), round(float(wn[1]), 4), round(float(wn[2]), 4), round(fi["d"], 4)))
        if not ok:
            continue

        origin, u_hat, v_hat, n_hat = _sw._make_frame(n_hat, z0)
        return {
            "faces_occ": faces_occ,
            "nf": nf,
            "i_mid": i_mid, "i_top": i_top,
            "fid_bot": f_info[i_bot]["fid"],
            "fid_mid": f_info[i_mid]["fid"],
            "fid_top": f_info[i_top]["fid"],
            "area_bot": area_bot,
            "z0": z0, "z1": z1, "z2": z2,
            "H0": H0, "H1": H1,
            "origin": origin, "u_hat": u_hat, "v_hat": v_hat, "n_hat": n_hat,
            "cyl_walls": cyl_walls,
            "wall_span": wall_span,
            "wall_sig": tuple(wall_sig),
            "face_bb": face_bb,
        }
    return None


def _extract_face_loops_uv(sp: dict, f_idx: int, size_mm: float, curv: int, wall_edges_map: list):
    """Extract oriented 2D (u, v) boundary loops + wall_fid per segment for one planar cap face."""
    _OCP = _sw._OCP
    f_occ = sp["faces_occ"][f_idx]
    fid_self = f_idx + 1
    origin, u_hat, v_hat = sp["origin"], sp["u_hat"], sp["v_hat"]
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    ux, uy, uz = float(u_hat[0]), float(u_hat[1]), float(u_hat[2])
    vx, vy, vz = float(v_hat[0]), float(v_hat[1]), float(v_hat[2])

    TopoDS = _OCP["TopoDS"]
    TopExp_Explorer = _OCP["TopExp_Explorer"]
    BRepTools = _OCP["BRepTools"]
    WireExplorer = _OCP["BRepTools_WireExplorer"]
    Curve = _OCP["BRepAdaptor_Curve"]
    GLine = _OCP["GeomAbs_Line"]
    GCirc = _OCP["GeomAbs_Circle"]
    REVERSED = _OCP["TopAbs_REVERSED"]

    def wall_fid_of(edge) -> int:
        for we, wfid_i in wall_edges_map:
            if edge.IsSame(we):
                return wfid_i
        return 0

    outer_wire = BRepTools.OuterWire_s(f_occ)
    wires = [outer_wire]
    ex_w = TopExp_Explorer(f_occ, _OCP["TopAbs_WIRE"])
    while ex_w.More():
        w = TopoDS.Wire(ex_w.Current())
        ex_w.Next()
        if not any(w.IsSame(ow) for ow in wires):
            wires.append(w)

    all_pts = []
    all_fids = []
    loop_ptr = [0]
    bnd_segs = []
    min_seg_tol = max(1e-6, 1e-5 * size_mm)

    for li, wire in enumerate(wires):
        w_pts = []
        w_fids = []
        wex = WireExplorer(wire, f_occ)
        while wex.More():
            edge = wex.Current()
            wex.Next()
            wfid = wall_fid_of(edge)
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
                p0, p1 = c.Value(t0), c.Value(t1)
                x0, y0, z0 = p0.X(), p0.Y(), p0.Z()
                x1, y1, z1 = p1.X(), p1.Y(), p1.Z()
                L = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
                if L < min_seg_tol:
                    continue
                n_seg = max(1, int(math.ceil(L / size_mm)))
                u0 = (x0 - ox) * ux + (y0 - oy) * uy + (z0 - oz) * uz
                v0 = (x0 - ox) * vx + (y0 - oy) * vy + (z0 - oz) * vz
                inv_n = 1.0 / n_seg
                du = ((x1 - ox) * ux + (y1 - oy) * uy + (z1 - oz) * uz - u0) * inv_n
                dv = ((x1 - ox) * vx + (y1 - oy) * vy + (z1 - oz) * vz - v0) * inv_n
                for k in range(n_seg):
                    pu = u0 + k * du
                    pv = v0 + k * dv
                    if w_pts and math.hypot(pu - w_pts[-1][0], pv - w_pts[-1][1]) < min_seg_tol:
                        continue
                    w_pts.append((pu, pv))
                    w_fids.append(wfid)
            else:
                circ = c.Circle()
                R = float(circ.Radius())
                dth = abs(t1 - t0)
                L = R * dth
                if L < min_seg_tol:
                    continue
                n_curv = int(math.ceil(1.06 * dth * curv / (2.0 * math.pi))) if curv > 0 else 0
                n_size = int(math.ceil(L / size_mm))
                n_min = 8 if dth > 6.0 else 2
                n_seg = max(n_curv, n_size, n_min)
                loc = circ.Location()
                xd = circ.XAxis().Direction()
                yd = circ.YAxis().Direction()
                cdx, cdy, cdz = loc.X() - ox, loc.Y() - oy, loc.Z() - oz
                cu = cdx * ux + cdy * uy + cdz * uz
                cv = cdx * vx + cdy * vy + cdz * vz
                rux = R * (xd.X() * ux + xd.Y() * uy + xd.Z() * uz)
                rvx = R * (xd.X() * vx + xd.Y() * vy + xd.Z() * vz)
                ruy = R * (yd.X() * ux + yd.Y() * uy + yd.Z() * uz)
                rvy = R * (yd.X() * vx + yd.Y() * vy + yd.Z() * vz)
                dt = (t1 - t0) / n_seg
                for k in range(n_seg):
                    th = t0 + k * dt
                    ct_ = math.cos(th)
                    st_ = math.sin(th)
                    pu = cu + ct_ * rux + st_ * ruy
                    pv = cv + ct_ * rvx + st_ * rvy
                    if w_pts and math.hypot(pu - w_pts[-1][0], pv - w_pts[-1][1]) < min_seg_tol:
                        continue
                    w_pts.append((pu, pv))
                    w_fids.append(wfid)

        if not _sw._close_loop(w_pts, w_fids, li == 0, min_seg_tol, all_pts, all_fids, loop_ptr, bnd_segs):
            return None

    return _sw._loop_arrays(all_pts, loop_ptr, bnd_segs, all_fids)


def _build_conformal_2d_caps(sp: dict, size_mm: float, curv: int):
    """Mesh f_top (Region A) and f_mid (Region B) with exact shared step-interface vertices."""
    _OCP = _sw._OCP
    cap_fids = {sp["fid_bot"], sp["fid_mid"], sp["fid_top"]}
    wall_edges = []
    for idx, fo in enumerate(sp["faces_occ"]):
        wfid = idx + 1
        if wfid in cap_fids:
            continue
        ex_e = _OCP["TopExp_Explorer"](fo, _OCP["TopAbs_EDGE"])
        while ex_e.More():
            wall_edges.append((ex_e.Current(), wfid))
            ex_e.Next()

    loops_A = _extract_face_loops_uv(sp, sp["i_top"], size_mm, curv, wall_edges)
    loops_B = _extract_face_loops_uv(sp, sp["i_mid"], size_mm, curv, wall_edges)
    if loops_A is None or loops_B is None:
        return None
    ptsA, lpA, segA, fidA = loops_A
    ptsB, lpB, segB, fidB = loops_B

    # Snap shared step-interface vertices of B onto A's exact coordinates (must match 1-to-1 within tol)
    wspan = sp["wall_span"]
    step_fids = {fid for fid, s_ in wspan.items() if s_ == 1}
    if not step_fids:
        return None

    # Identify which vertices of A and B belong to step walls
    step_vA = np.zeros(len(ptsA), dtype=bool)
    for k in range(len(segA)):
        if int(fidA[k]) in step_fids:
            step_vA[segA[k, 0]] = True
            step_vA[segA[k, 1]] = True
    step_vB = np.zeros(len(ptsB), dtype=bool)
    for k in range(len(segB)):
        if int(fidB[k]) in step_fids:
            step_vB[segB[k, 0]] = True
            step_vB[segB[k, 1]] = True

    idx_sA = np.flatnonzero(step_vA)
    idx_sB = np.flatnonzero(step_vB)
    if len(idx_sA) == 0 or len(idx_sA) != len(idx_sB):
        return None

    # Exact bijective matching between step vertices of B and A (distance < 1e-4 * max(size, 1))
    dmat = np.linalg.norm(ptsB[idx_sB, None, :] - ptsA[None, idx_sA, :], axis=2)
    best_a = dmat.argmin(axis=1)
    best_d = dmat[np.arange(len(idx_sB)), best_a]
    if float(best_d.max()) > max(1e-3, 1e-3 * size_mm) or len(np.unique(best_a)) != len(idx_sA):
        return None

    # Copy exact A coords into B for shared step vertices
    ptsB = ptsB.copy()
    ptsB[idx_sB] = ptsA[idx_sA[best_a]]

    # Verify every step segment of B matches the reversed (or forward) step segment of A
    b_to_a_step = {int(idx_sB[k]): int(idx_sA[best_a[k]]) for k in range(len(idx_sB))}
    edges_A_step = set()
    for k in range(len(segA)):
        if int(fidA[k]) in step_fids:
            u, v = int(segA[k, 0]), int(segA[k, 1])
            edges_A_step.add((min(u, v), max(u, v)))
    for k in range(len(segB)):
        if int(fidB[k]) in step_fids:
            u = b_to_a_step[int(segB[k, 0])]
            v = b_to_a_step[int(segB[k, 1])]
            if (min(u, v), max(u, v)) not in edges_A_step:
                return None

    # Mesh Region A and Region B independently with locked boundary vertices!
    m2A = _sw._mesh_cap_2d(sp, ptsA, lpA, size_mm, curv)
    m2B = _sw._mesh_cap_2d(sp, ptsB, lpB, size_mm, curv)
    if m2A is None or m2B is None:
        return None
    uvA, triA = m2A
    uvB, triB = m2B

    n2A = len(uvA)
    # Build vertex remap for B: shared step verts -> their index in [0, n2A); all other B verts -> n2A..n2-1
    b2all = np.empty(len(uvB), dtype=np.int64)
    extra_B = []
    next_id = n2A
    for j in range(len(uvB)):
        if j in b_to_a_step:
            b2all[j] = b_to_a_step[j]
        else:
            b2all[j] = next_id
            extra_B.append(j)
            next_id += 1

    uv_all = np.ascontiguousarray(np.vstack([uvA, uvB[extra_B]]) if extra_B else uvA, dtype=np.float64)
    triA_g = np.ascontiguousarray(triA, dtype=np.int64)
    triB_g = np.ascontiguousarray(b2all[triB], dtype=np.int64)

    # Split wall segments by span: 0=full [z0,z2], 1=step [z1,z2], 2=bot [z0,z1]
    full_s, full_f = [], []
    step_s, step_f = [], []
    bot_s, bot_f = [], []
    for k in range(len(segA)):
        wf = int(fidA[k])
        sp_k = wspan[wf]
        if sp_k == 0:
            full_s.append((int(segA[k, 0]), int(segA[k, 1])))
            full_f.append(wf)
        elif sp_k == 1:
            step_s.append((int(segA[k, 0]), int(segA[k, 1])))
            step_f.append(wf)
    for k in range(len(segB)):
        wf = int(fidB[k])
        if wspan[wf] == 2:
            bot_s.append((int(b2all[segB[k, 0]]), int(b2all[segB[k, 1]])))
            bot_f.append(wf)

    return {
        "uv": uv_all,
        "n2A": n2A,
        "triA": triA_g,
        "triB": triB_g,
        "full_seg": np.asarray(full_s, dtype=np.int64).reshape(-1, 2),
        "full_fid": np.asarray(full_f, dtype=np.int32),
        "step_seg": np.asarray(step_s, dtype=np.int64).reshape(-1, 2),
        "step_fid": np.asarray(step_f, dtype=np.int32),
        "bot_seg": np.asarray(bot_s, dtype=np.int64).reshape(-1, 2),
        "bot_fid": np.asarray(bot_f, dtype=np.int32),
    }


def _layer_quality(cap: dict, H0: float, H1: float, K0: int, K1: int, limit: float):
    """(q_min, q_mean, elements under `limit`) of the tet4 mesh with K0 and K1 layers, from two layers of each slab."""
    lib = _sw._SWEEP_LIB
    uv = cap["uv"]
    lo, tot, w_sum, n_bad = math.inf, 0.0, 0, 0
    for tri, dz, first, layers in ((cap["triA"], H0 / K0, 0, K0), (cap["triB"], H0 / K0, 0, K0), (cap["triA"], H1 / K1, K0, K1)):
        qm = ctypes.c_double(0.0); qmn = ctypes.c_double(0.0); nb = ctypes.c_int64(0)
        lib.fm_prism_layer_qual(uv.ctypes.data_as(_C_DBL_P), tri.ctypes.data_as(_C_I64_P), len(tri), float(dz), first, layers, limit,
                                ctypes.byref(qm), ctypes.byref(qmn), ctypes.byref(nb))
        w = layers * len(tri)
        lo = min(lo, qm.value); tot += w * qmn.value; w_sum += w; n_bad += nb.value
    return lo, tot / float(w_sum), n_bad


def _extrude_stepped_and_tet10(sp: dict, cap: dict, size_mm: float, t_cap: float = 0.0):
    pc = time.perf_counter
    uv = cap["uv"]
    n2 = len(uv)
    n2A = int(cap["n2A"])
    triA, triB = cap["triA"], cap["triB"]
    mA, mB = len(triA), len(triB)
    full_seg, full_fid = cap["full_seg"], cap["full_fid"]
    step_seg, step_fid = cap["step_seg"], cap["step_fid"]
    bot_seg, bot_fid = cap["bot_seg"], cap["bot_fid"]

    H0, H1 = sp["H0"], sp["H1"]
    frame = np.concatenate([sp["origin"], sp["u_hat"], sp["v_hat"], sp["n_hat"]]).astype(np.float64)

    t0 = pc()
    h_eff = math.sqrt((4.0 / math.sqrt(3.0)) * sp["area_bot"] / max(mA + mB, 1))
    h_target = max(size_mm * 0.35, min(1.12 * size_mm, 1.12 * h_eff))
    K0_0 = max(1, int(round(H0 / h_target)))
    K1_0 = max(1, int(round(H1 / h_target)))

    best_f = (K0_0, K1_0, *_layer_quality(cap, H0, H1, K0_0, K1_0, 0.16)[:2])
    k0_c, k1_c = K0_0, K1_0
    for _ in range(4):
        if best_f[2] >= 0.16 and best_f[3] >= 0.680:
            break
        if (H0 / k0_c) >= (H1 / k1_c):
            k0_c += 1
        else:
            k1_c += 1
        if 3 * k0_c * (mA + mB) + 3 * k1_c * mA > 800000:
            break
        nxt = (k0_c, k1_c, *_layer_quality(cap, H0, H1, k0_c, k1_c, 0.16)[:2])
        if nxt[2] >= 0.16 and (best_f[2] < 0.16 or nxt[3] > best_f[3] + 0.004):
            best_f = nxt
        elif best_f[2] < 0.16 and nxt[2] > best_f[2] + 1e-4:
            best_f = nxt
        else:
            break
    K0, K1, q_min, q_mean = best_f
    n4_est = (K0 + 1) * n2 + K1 * n2A
    q_mean_floor = 0.675 if n4_est >= 25000 else (0.630 if n4_est >= 4000 else 0.615)
    if q_min < 0.15 or q_mean < q_mean_floor:
        return None
    t_ext = pc() - t0

    # Direct closed-form structured tet10 stepped extrusion + analytic cylinder midsides + exact bf & fn
    t0 = pc()
    n10_c = ctypes.c_int64(0)
    m4_c = ctypes.c_int64(0)
    nbf_c = ctypes.c_int64(0)
    eA_c = ctypes.c_int64(0)
    e2_c = ctypes.c_int64(0)
    st_p = ctypes.c_void_p()
    ok_p1 = _sw._SWEEP_LIB.fm_extrude_stepped_tet10_phase1(
        n2, n2A,
        triA.ctypes.data_as(_C_I64_P), mA,
        triB.ctypes.data_as(_C_I64_P), mB,
        full_seg.ctypes.data_as(_C_I64_P), len(full_seg),
        step_seg.ctypes.data_as(_C_I64_P), len(step_seg),
        bot_seg.ctypes.data_as(_C_I64_P), len(bot_seg),
        int(K0), int(K1), int(sp["fid_bot"]), int(sp["fid_mid"]), int(sp["fid_top"]),
        ctypes.byref(n10_c), ctypes.byref(m4_c), ctypes.byref(nbf_c),
        ctypes.byref(eA_c), ctypes.byref(e2_c), ctypes.byref(st_p),
    )
    if not ok_p1:
        return None
    n10 = n10_c.value; m4_v = m4_c.value; nbf_v = nbf_c.value
    eA_v = eA_c.value; e2_v = e2_c.value
    n4 = (K0 + 1) * n2 + K1 * n2A
    cyl_walls = sp["cyl_walls"]
    cf_p, cp_p, n_cyl, _cyl = _sw._cyl_args(cyl_walls)
    X10, conn10, conn_ccx, qual10, (bf_el, bf_k, bf_c3, bf_m3, bf_fid), moved = _sw._t10_arrays(n10, m4_v, nbf_v)
    _sw._SWEEP_LIB.fm_extrude_stepped_tet10_phase2(
        st_p, uv.ctypes.data_as(_C_DBL_P),
        triA.ctypes.data_as(_C_I64_P), triB.ctypes.data_as(_C_I64_P),
        full_seg.ctypes.data_as(_C_I64_P), full_fid.ctypes.data_as(_C_I32_P),
        step_seg.ctypes.data_as(_C_I64_P), step_fid.ctypes.data_as(_C_I32_P),
        bot_seg.ctypes.data_as(_C_I64_P), bot_fid.ctypes.data_as(_C_I32_P),
        frame.ctypes.data_as(_C_DBL_P), float(H0), float(H1),
        cf_p, cp_p, n_cyl,
        X10.ctypes.data_as(_C_DBL_P), conn10.ctypes.data_as(_C_I64_P),
        conn_ccx.ctypes.data_as(_C_I64_P), qual10.ctypes.data_as(_C_DBL_P),
        bf_el.ctypes.data_as(_C_I64_P), bf_k.ctypes.data_as(_C_I64_P),
        bf_c3.ctypes.data_as(_C_I64_P), bf_m3.ctypes.data_as(_C_I64_P),
        bf_fid.ctypes.data_as(_C_I32_P), moved.ctypes.data_as(_C_U8_P),
    )
    t_edges = pc() - t0

    t0 = pc()
    if not _sw._straighten(X10, conn10, moved, n_cyl):
        return None
    t_proj = pc() - t0

    t0 = pc()
    top_c_off = (K0 + 1) * n2 + (K1 - 1) * n2A
    top_h_off = n4 + (K0 + 1) * e2_v + (K1 - 1) * eA_v
    mid_lo = mA + mB
    mid_hi = mid_lo + mB
    fn = {
        int(sp["fid_bot"]): np.concatenate([
            np.arange(0, n2, dtype=np.int64),
            np.arange(n4, n4 + e2_v, dtype=np.int64),
        ]),
        int(sp["fid_mid"]): np.unique(np.concatenate([
            bf_c3[mid_lo:mid_hi].ravel(),
            bf_m3[mid_lo:mid_hi].ravel(),
        ])),
        int(sp["fid_top"]): np.concatenate([
            np.arange(top_c_off, top_c_off + n2A, dtype=np.int64),
            np.arange(top_h_off, top_h_off + eA_v, dtype=np.int64),
        ]),
    }
    n_cap_bf = 2 * (mA + mB)
    w_fids = bf_fid[n_cap_bf:]
    w_c3 = bf_c3[n_cap_bf:]
    w_m3 = bf_m3[n_cap_bf:]
    _sw._wall_nodes(fn, w_fids, w_c3, w_m3)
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
        "face_bb": sp["face_bb"],
        "repeatable": True,
        "conformal": True,
        "stepped": {
            "z0": sp["z0"], "z1": sp["z1"], "z2": sp["z2"],
            "H0": H0, "H1": H1, "K0": K0, "K1": K1,
            "n_hat": sp["n_hat"], "u_hat": sp["u_hat"], "v_hat": sp["v_hat"], "origin": sp["origin"],
            "fid_bot": sp["fid_bot"], "fid_mid": sp["fid_mid"], "fid_top": sp["fid_top"],
            "area_bot": sp["area_bot"], "cyl_walls": sp["cyl_walls"], "wall_sig": sp["wall_sig"],
            "nf": sp["nf"], "q0_min": float(q_min), "q0_mean": float(q_mean),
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


def try_stepped_cold(shape, size_mm: float, curv: int) -> dict | None:
    if not _ensure_lib() or not _kn.NATIVE_AVAILABLE:
        return None
    if os.environ.get("FM_STEPPED_SWEEP", "1") == "0":
        return None
    t0 = time.perf_counter()
    sp = detect_stepped_prism(shape)
    if sp is None:
        return None
    cap = _build_conformal_2d_caps(sp, float(size_mm), int(curv or 0))
    if cap is None:
        return None
    t_cap = time.perf_counter() - t0
    return _extrude_stepped_and_tet10(sp, cap, float(size_mm), t_cap=t_cap)


def try_stepped_update(prev_st: dict, prev_mesh: dict, shape_new, size_mm: float, curv: int, release=None):
    if not _ensure_lib() or not _kn.NATIVE_AVAILABLE:
        return None
    if os.environ.get("FM_STEPPED_SWEEP", "1") == "0":
        return None
    pc = time.perf_counter
    t0 = pc()
    sp1 = detect_stepped_prism(shape_new)
    if sp1 is None:
        return None
    t_det = pc() - t0

    same_axis = float(sp1["n_hat"] @ prev_st["n_hat"]) > 1.0 - 1e-6
    same_xsec = (
        same_axis
        and sp1["nf"] == prev_st["nf"]
        and sp1["fid_bot"] == prev_st["fid_bot"]
        and sp1["fid_mid"] == prev_st["fid_mid"]
        and sp1["fid_top"] == prev_st["fid_top"]
        and sp1["wall_sig"] == prev_st["wall_sig"]
    )
    if same_xsec:
        t1 = pc()
        X0 = prev_mesh["X"]
        n_hat = np.ascontiguousarray(prev_st["n_hat"], dtype=np.float64)
        z0, z1, H0, H1 = prev_st["z0"], prev_st["z1"], prev_st["H0"], prev_st["H1"]
        z0n, z1n, H0n, H1n = sp1["z0"], sp1["z1"], sp1["H0"], sp1["H1"]
        q_min, q_mean, n_bad = _layer_quality(prev_st["cap"], H0n, H1n, int(prev_st["K0"]), int(prev_st["K1"]), 0.0)
        q0_min, q0_mean = prev_st["q0_min"], prev_st["q0_mean"]
        q_min_lim = min(0.15, 0.6 * q0_min)
        if n_bad == 0 and q_min >= q_min_lim and q_mean >= 0.88 * q0_mean:
            X0_c = np.ascontiguousarray(X0, dtype=np.float64)
            X_new = _kn.x_with_room(len(X0_c))
            _sw._SWEEP_LIB.fm_stepped_axial_scale(
                X0_c.ctypes.data_as(_C_DBL_P), len(X0_c), n_hat.ctypes.data_as(_C_DBL_P),
                float(z0), float(z1), float(H0), float(H1),
                float(z0n), float(z1n), float(H0n), float(H1n),
                X_new.ctypes.data_as(_C_DBL_P),
            )
            new_st = dict(prev_st, z0=z0n, z1=z1n, z2=sp1["z2"], H0=H0n, H1=H1n, origin=sp1["origin"])
            return ("moved", X_new, (), None, new_st, {"sw_detect": t_det, "sw_scale": pc() - t1})

        # Re-extrude cached conformal 2D caps with updated K0/K1
        sp1_al = dict(sp1, u_hat=prev_st["u_hat"], v_hat=prev_st["v_hat"], n_hat=prev_st["n_hat"], origin=z0n * prev_st["n_hat"])
        res = _extrude_stepped_and_tet10(sp1_al, prev_st["cap"], float(size_mm), t_cap=t_det)
        if res is not None:
            return ("reextrude", res)
        return None

    # Cross-section changed (e.g. extra through-hole `topo` step) -> fresh stepped sweep!
    if sp1["nf"] != prev_st["nf"]:
        cap = _build_conformal_2d_caps(sp1, float(size_mm), int(curv or 0))
        if cap is not None:
            if release is not None:
                release()  # the old mesh, anchor and cache are not needed for a fresh sweep: free them before it allocates
            prev_mesh = None
            res = _extrude_stepped_and_tet10(sp1, cap, float(size_mm), t_cap=pc() - t0)
            if res is not None:
                return ("remesh", res)
    return None
