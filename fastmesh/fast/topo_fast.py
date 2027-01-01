"""Extra-hole (`topo`) update step without a full new mesh: local cavity remesh.

ENTRY (the only one):

    try_topo(prev_state, shape, size_mm, curv=0, margin=None, q_floor=None, max_share=0.6, refill=1.0) -> dict or None

    None = rejected, the caller makes a new mesh. `try_topo.last_reject` holds the reason (str).

STATE IT NEEDS (`prev_state`, a dict the caller keeps from the previous step):
    "X"      float (n, 3)   node coordinates of the previous tet10 mesh, mm
    "conn"   int (m, 10)    previous tet10, 0-based, CalculiX C3D10 order
                            (4 corners, then mid-side 1-2, 2-3, 1-3, 1-4, 2-4, 3-4), positive volume
    "shape"  previous build123d Shape / OCP TopoDS_Shape
    "q_min"  optional float, lowest tet4 quality of the previous mesh (sets the quality floor)

RESULT (dict):
    "X" (n2, 3), "conn" (m2, 10) CalculiX order: kept elements first in their old order, new ones last
    "changed": {"nodes": share of rows of X that are new, "elems": share of rows of conn that are new}
    "same_conn": False
    "n_kept_elems": rows [0, n_kept) of conn are old elements; "kept_elem_idx": their old row index
    "node_old2new": int (n,) old node row -> new row, -1 when the node is gone
    "new_nodes": new rows of X (they take the rows of the dropped nodes first, the rest go to the end)
    for the regions step:
      "face_old2new": int (f,) previous CAD face id - 1 -> new CAD face id (0 = no match)
      "new_face_tags": ids of the faces that did not exist before
      "new_surf_tris": int (k, 3) corner rows of X of the boundary triangles on the new faces,
      "new_surf_fid": int (k,) their CAD face id
      "mod_surf_tris": int (k2, 3) boundary triangles remeshed on the old planar faces around the hole
      (kept boundary triangles keep their old face; map the old id through "face_old2new")
    "q_min_cav", "q_mean_cav", "stages"

Refill: cold_mesher.tets. Quality floor = `q_floor`, else min(0.15, 0.6 * prev_state["q_min"]), else 0.15.

`refill`: size cap inside the cavity as a factor of `size_mm` (under 1 = more nodes around the new faces;
measured at preview: 0.6 lifts the node count from 0.76 to 0.79 of the reference, so the default stays 1.0).

RULES (geometry and size only): a face of `shape` whose box matches no previous face box is new.
The cavity is every tet with a node inside the box of the new faces grown by `margin * size_mm`;
`margin=None` tries 4.0, 3.0, 2.0, 1.25 and takes the first whose cavity closes (wide = node
count nearer the reference, which refines far around a small hole: 0.71 of it at 3.0, 0.78 at 4.0);
from 60000 tets it tries 2.0, 3.0, 4.0, 1.25. The planar faces that carry a boundary loop of the new faces are
remeshed in the cavity; every other face that it touches keeps its triangles.
Rejected when: no new face, more than half of the faces new, cavity share > max_share, loops not planar
or not simple, the refill fails, quality under the floor,
a new tet10 element is inverted (engine's sampled-Jacobian test),
a projected mid-side node moves more than a quarter of its edge.
"""
import math
import time

import numpy as np

# CalculiX C3D10 mid-side node -> corner pair
_MID = np.array([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)], dtype=np.int64)


def _loops(tris):
    """Ordered closed boundary loops of an oriented triangle patch, None when not simple."""
    he = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    es = set(map(tuple, he.tolist()))
    nxt = {}
    for a, b in es:
        if (b, a) not in es:
            if a in nxt:
                return None
            nxt[a] = b
    loops, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, cur = [], s
        while cur not in seen:
            seen.add(cur)
            loop.append(cur)
            if cur not in nxt:
                return None
            cur = nxt[cur]
        if cur != s:
            return None
        loops.append(loop)
    return loops


def _occ_faces_and_bbs(shape):
    """(bb (nf, 6), faces list) straight from OCC using IndexedMap (O(nf), <0.3 ms)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as _ShapeMap
    occ = shape.wrapped if hasattr(shape, "wrapped") else shape
    fmap = _ShapeMap()
    TopExp.MapShapes_s(occ, TopAbs_FACE, fmap)
    nf = fmap.Extent()
    if nf == 0:
        return None, None
    fs = [TopoDS.Face(fmap.FindKey(i)) for i in range(1, nf + 1)]
    bb = np.empty((nf, 6), dtype=np.float64)
    for i, f in enumerate(fs):
        b = Bnd_Box()
        BRepBndLib.Add_s(f, b, False)
        lo, hi = b.CornerMin(), b.CornerMax()
        bb[i] = (lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z())
    return bb, fs


def _mesh_new_faces_native(faces_occ, new_tags, size, curv):
    """Structured mesh of new full cylindrical hole/boss faces.

    Returns (Xh, Th, hf, edges (e, 2), their midside nodes (e, 3)) or None: _mesh_new_faces then.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Circle
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as _ShapeMap

    x_parts = []
    t_parts = []
    f_parts = []
    e_parts = []
    m_parts = []
    v_off = 0
    for tag in new_tags:
        f_occ = faces_occ[tag - 1]
        surf = BRepAdaptor_Surface(f_occ, False)
        if surf.GetType() != GeomAbs_Cylinder:
            return None
        cyl = surf.Cylinder()
        loc = cyl.Location()
        pos = cyl.Position()
        xd, yd, zd = pos.XDirection(), pos.YDirection(), pos.Direction()
        O = np.array([loc.X(), loc.Y(), loc.Z()], dtype=np.float64)
        U = np.array([xd.X(), xd.Y(), xd.Z()], dtype=np.float64)
        V = np.array([yd.X(), yd.Y(), yd.Z()], dtype=np.float64)
        ax = np.array([zd.X(), zd.Y(), zd.Z()], dtype=np.float64)
        R = float(cyl.Radius())
        if R <= 1e-6:
            return None

        # Walk unique edges of the cylindrical face; skip seam & degenerated edges,
        # require remaining edges to be full circular rings at exactly 2 distinct axial stations z_lo < z_hi.
        emap = _ShapeMap()
        TopExp.MapShapes_s(f_occ, TopAbs_EDGE, emap)
        rings: list[list[float]] = []  # [[z_station, dth_sum], ...]
        for ei in range(1, emap.Extent() + 1):
            e = TopoDS.Edge(emap.FindKey(ei))
            if BRep_Tool.Degenerated_s(e) or BRep_Tool.IsClosed_s(e, f_occ):
                continue
            c = BRepAdaptor_Curve(e)
            if c.GetType() != GeomAbs_Circle:
                return None
            ci = c.Circle()
            if abs(float(ci.Radius()) - R) > max(1e-4, 1e-3 * R):
                return None
            cd = ci.Axis().Direction()
            if abs(cd.X() * ax[0] + cd.Y() * ax[1] + cd.Z() * ax[2]) < 0.9999:
                return None
            cl = ci.Location()
            dv = np.array([cl.X() - O[0], cl.Y() - O[1], cl.Z() - O[2]], dtype=np.float64)
            z_cur = float(dv @ ax)
            if np.linalg.norm(dv - z_cur * ax) > max(1e-4, 1e-3 * R):
                return None
            dth = abs(float(c.LastParameter()) - float(c.FirstParameter()))
            placed = False
            for rg in rings:
                if abs(rg[0] - z_cur) <= 1e-4:
                    rg[1] += dth
                    placed = True
                    break
            if not placed:
                rings.append([z_cur, dth])

        if len(rings) != 2:
            return None
        if abs(rings[0][1] - 2.0 * math.pi) > 1e-2 or abs(rings[1][1] - 2.0 * math.pi) > 1e-2:
            return None
        z_lo, z_hi = (rings[0][0], rings[1][0]) if rings[0][0] < rings[1][0] else (rings[1][0], rings[0][0])
        H = z_hi - z_lo
        if H <= 1e-6:
            return None

        n_curv = int(math.ceil(1.06 * curv)) if curv else 0
        n_sz = int(math.ceil(2.0 * math.pi * R / size))
        n_circ = max(8, n_curv, n_sz)
        ds_circ = 2.0 * math.pi * R / n_circ
        h_ax = min(size, max(0.55 * size, 1.15 * ds_circ))
        n_ax = max(1, int(round(H / h_ax)))

        th = np.linspace(0.0, 2.0 * math.pi, n_circ, endpoint=False)
        ct = np.cos(th)
        st_ = np.sin(th)
        ring = (R * ct)[:, None] * U[None, :] + (R * st_)[:, None] * V[None, :]
        z_vals = np.linspace(z_lo, z_hi, n_ax + 1)
        pts = (O[None, None, :] + z_vals[:, None, None] * ax[None, None, :] + ring[None, :, :]).reshape(-1, 3)

        jj, ii = np.meshgrid(np.arange(n_ax, dtype=np.int64), np.arange(n_circ, dtype=np.int64), indexing="ij")
        jj = jj.ravel()
        ii = ii.ravel()
        inxt = (ii + 1) % n_circ
        v00 = v_off + jj * n_circ + ii
        v01 = v_off + jj * n_circ + inxt
        v10 = v_off + (jj + 1) * n_circ + ii
        v11 = v_off + (jj + 1) * n_circ + inxt
        alt = ((ii + jj) & 1) == 0
        t1 = np.empty((len(v00), 3), dtype=np.int64)
        t2 = np.empty((len(v00), 3), dtype=np.int64)
        t1[alt] = np.stack([v00[alt], v01[alt], v11[alt]], axis=1)
        t2[alt] = np.stack([v00[alt], v11[alt], v10[alt]], axis=1)
        na = ~alt
        t1[na] = np.stack([v00[na], v01[na], v10[na]], axis=1)
        t2[na] = np.stack([v01[na], v11[na], v10[na]], axis=1)
        tris = np.vstack([t1, t2])

        x_parts.append(pts)
        t_parts.append(tris)
        f_parts.append(np.full(len(tris), tag, dtype=np.int64))
        e = np.unique(np.sort(tris[:, [(0, 1), (1, 2), (2, 0)]].reshape(-1, 2), axis=1), axis=0)
        d = pts[e - v_off].mean(axis=1) - O
        on_ax = (d @ ax)[:, None] * ax
        d -= on_ax
        e_parts.append(e)
        m_parts.append(O + on_ax + d * (R / np.linalg.norm(d, axis=1))[:, None])
        v_off += len(pts)

    return np.vstack(x_parts), np.vstack(t_parts), np.concatenate(f_parts), np.vstack(e_parts), np.vstack(m_parts)


def _mesh_new_faces(shape, new_tags, size, curv):
    """The same for faces of any kind, cut out of our own surface mesh of the whole shape."""
    from . import own_surf
    S = own_surf.surface(shape, size, curv)
    on = np.isin(S["fid"], new_tags)
    nodes, tris = np.unique(S["T"][on], return_inverse=True)
    row = np.full(len(S["P"]), -1, dtype=np.int64)
    row[nodes] = np.arange(len(nodes))
    e = row[S["mid_ab"]]
    k = (e >= 0).all(axis=1)
    return S["P"][nodes], tris.reshape(-1, 3), S["fid"][on].astype(np.int64), e[k], S["mid"][k]


def _annulus_native(outer, inners, size):
    """Native C++ 2D CDT planar annulus mesher (fm_sweep.fm_mesh_2d_phase1/2). -> (ip, tris) or None."""
    import ctypes
    from . import sweep_fast as _sw
    if not _sw.SWEEP_AVAILABLE:
        return None
    outer_a = np.asarray(outer, dtype=np.float64)
    if len(outer_a) < 3:
        return None
    p0 = outer_a.mean(axis=0)
    q = outer_a - p0
    pn = np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
    nrm = float(np.linalg.norm(pn))
    if nrm < 1e-12:
        return None
    pn = pn / nrm
    # Orthonormal frame (u_hat, v_hat) on the plane
    ref = np.array([1.0, 0.0, 0.0]) if abs(pn[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_hat = np.cross(pn, ref)
    u_hat /= float(np.linalg.norm(u_hat))
    v_hat = np.cross(pn, u_hat)

    def to_uv(P):
        d = P - p0
        return np.column_stack([d @ u_hat, d @ v_hat])

    def area2_uv(uv_):
        return float((uv_[:, 0] * np.roll(uv_[:, 1], -1) - np.roll(uv_[:, 0], -1) * uv_[:, 1]).sum())

    out_uv = to_uv(outer_a)
    if area2_uv(out_uv) < 0.0:
        v_hat = -v_hat
        out_uv[:, 1] = -out_uv[:, 1]

    uv_list = [out_uv]
    idx_parts = [np.arange(len(outer_a), dtype=np.int64)]
    loop_ptr = [0, len(outer_a)]
    off = len(outer_a)
    for h in inners:
        ha = np.asarray(h, dtype=np.float64)
        if len(ha) < 3:
            return None
        h_uv = to_uv(ha)
        idx_h = np.arange(off, off + len(ha), dtype=np.int64)
        if area2_uv(h_uv) > 0.0:
            h_uv = h_uv[::-1]
            idx_h = idx_h[::-1]
        uv_list.append(h_uv)
        idx_parts.append(idx_h)
        off += len(ha)
        loop_ptr.append(off)

    pts_uv = np.ascontiguousarray(np.vstack(uv_list), dtype=np.float64)
    idx_map = np.concatenate(idx_parts)
    lp = np.asarray(loop_ptr, dtype=np.int32)
    nb = len(pts_uv)

    n2_c = ctypes.c_int64(0)
    m2_c = ctypes.c_int64(0)
    state = ctypes.c_void_p()
    ok = _sw._SWEEP_LIB.fm_mesh_2d_phase1(
        pts_uv.ctypes.data_as(_sw._C_DBL_P), nb,
        lp.ctypes.data_as(_sw._C_I32_P), len(lp) - 1,
        float(size), float(size / 20.0), 0.18, 120000,
        ctypes.byref(n2_c), ctypes.byref(m2_c), ctypes.byref(state),
    )
    if not ok or n2_c.value < nb or m2_c.value < 1:
        return None
    uv = np.empty((n2_c.value, 2), dtype=np.float64)
    tri2 = np.empty((m2_c.value, 3), dtype=np.int64)
    _sw._SWEEP_LIB.fm_mesh_2d_phase2(state, uv.ctypes.data_as(_sw._C_DBL_P), tri2.ctypes.data_as(_sw._C_I64_P))

    n_int = n2_c.value - nb
    if n_int > 0:
        int_uv = uv[nb:]
        ip = p0 + int_uv[:, 0:1] * u_hat + int_uv[:, 1:2] * v_hat
        full_map = np.concatenate([idx_map, np.arange(nb, n2_c.value, dtype=np.int64)])
    else:
        ip = np.empty((0, 3), dtype=np.float64)
        full_map = idx_map
    return ip, full_map[tri2]


def try_topo(prev_state, shape, size_mm, curv=0, margin=None, q_floor=None, max_share=0.6, refill=1.0):
    pc = time.perf_counter
    st = {}
    try_topo.last_reject = None

    def rej(why):
        try_topo.last_reject = why
        return None

    size = float(size_mm)
    Xp = np.asarray(prev_state["X"], dtype=np.float64)
    c10 = np.asarray(prev_state["conn"], dtype=np.int64)
    T = c10[:, :4]
    try:
        # 1. new faces: box matches no previous face box
        t0 = pc()
        new_bb, faces_occ = _occ_faces_and_bbs(shape)
        old_bb = _occ_faces_and_bbs(prev_state["shape"])[0]
        if new_bb is None or old_bb is None:
            return rej("no face boxes")
        d = np.abs(new_bb[:, None, :] - old_bb[None, :, :]).max(axis=2)
        tol = max(1e-6, 1e-3 * size)
        is_new = d.min(axis=1) > tol
        new_tags = (np.nonzero(is_new)[0] + 1).tolist()
        face_old2new = np.where(d.min(axis=0) <= tol, d.argmin(axis=0) + 1, 0)
        if not new_tags:
            return rej("no new face")
        if len(new_tags) > 0.5 * len(new_bb):
            return rej("more than half of the faces are new (%d of %d)" % (len(new_tags), len(new_bb)))
        st["import"] = (pc() - t0) * 1e3
        t0 = pc()
        Xh, Th, hf, Eh, Mh = _mesh_new_faces_native(faces_occ, new_tags, size, curv) or _mesh_new_faces(shape, new_tags, size, curv)
        hloops = _loops(Th)
        if not hloops:
            return rej("new-face boundary loops not simple")
        st["new_faces"] = (pc() - t0) * 1e3

        def build(margin):
            # 2. cavity
            t0 = pc()
            lo = new_bb[is_new][:, :3].min(axis=0) - margin * size
            hi = new_bb[is_new][:, 3:].max(axis=0) + margin * size
            from . import kernels as _kn
            rc_c, n_drop, drop, adj, S_int, S_ext = _kn.cavity_faces_bbox(Xp, T, lo, hi, max_share)
            if rc_c == -1 or n_drop == 0:
                return ("cavity is empty")
            if rc_c == -2:
                return ("cavity share %.2f > %.2f" % (n_drop / len(T), max_share))
            if not len(S_ext):
                return ("cavity does not reach the surface")
            ev = Xp[S_ext]
            ec = ev.mean(axis=1)
            en_ = np.cross(ev[:, 1] - ev[:, 0], ev[:, 2] - ev[:, 0])
            en_ /= np.maximum(np.linalg.norm(en_, axis=1, keepdims=True), 1e-300)
            st["cavity"] = (pc() - t0) * 1e3

            # 3. shell: interface + new faces + plane patches
            t0 = pc()
            cav_old = np.unique(np.concatenate([S_int.ravel(), S_ext.ravel()]))
            o2c = np.full(len(Xp), -1, dtype=np.int64)
            o2c[cav_old] = np.arange(len(cav_old))
            n_old = len(cav_old)
            int_nodes = np.zeros(len(Xp), bool)
            int_nodes[S_int.ravel()] = True
            XL = [Xp[cav_old], Xh]
            cur = n_old + len(Xh)
            # new-face triangles: normals into the solid = away from the cavity's outside; match S_int (inward)
            tris = [o2c[S_int]]
            used = np.zeros(len(S_ext), bool)
            planes = []
            for lp in hloops:
                hp = Xh[lp]
                p0 = hp.mean(axis=0)
                pn = np.linalg.svd(hp - p0)[2][2]
                if np.abs((hp - p0) @ pn).max() > 1e-6 + 1e-4 * size:
                    return ("a new-face loop is not planar")
                for pl in planes:
                    if abs(pl[1] @ pn) > 0.9999 and abs((pl[0] - p0) @ pl[1]) < 1e-4:
                        pl[2].append(lp)
                        break
                else:
                    planes.append([p0, pn, [lp]])
            mod_tris = []
            mod_old = []
            for p0, pn, lps in planes:
                onp = (~used) & (np.abs((ec - p0) @ pn) < 1e-4 + 1e-4 * size) & (np.abs(en_ @ pn) > 0.9999)
                if not onp.any():
                    return ("no dropped boundary triangles on a loop plane")
                used |= onp
                patch = S_ext[onp]
                pin = en_[onp][0]
                ol = _loops(patch)
                if not ol:
                    return ("dropped patch on a plane has %s outer loops" % (None if ol is None else len(ol)))

                def parea(P):
                    qq = P - p0
                    return 0.5 * abs(np.cross(qq, np.roll(qq, -1, axis=0)).sum(axis=0) @ pn)

                # the patch may reach the face's own edges and hold its old holes: largest loop = outer, the rest locked inner loops
                io_ = int(np.argmax([parea(Xp[l]) for l in ol])) if len(ol) > 1 else 0
                oin = [l for i, l in enumerate(ol) if i != io_]
                ol = ol[io_]
                ann_inners = [Xp[l] for l in oin] + [Xh[lp] for lp in lps]
                ann = _annulus_native(Xp[ol], ann_inners, size * refill)
                if ann is None:
                    return ("a plane around the new faces could not be meshed")
                ip, at = ann
                l2c = np.concatenate([o2c[ol]] + [o2c[l] for l in oin] + [np.asarray(lp, dtype=np.int64) + n_old for lp in lps]
                                     + [np.arange(cur, cur + len(ip), dtype=np.int64)])
                XL.append(ip)
                cur += len(ip)
                ac = l2c[at]
                Xt = np.vstack(XL)
                a = Xt[ac]
                acr = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
                an = acr.sum(axis=0)
                pv_ = Xp[patch]
                a_old = 0.5 * np.linalg.norm(np.cross(pv_[:, 1] - pv_[:, 0], pv_[:, 2] - pv_[:, 0]), axis=1).sum()
                a_new = 0.5 * np.linalg.norm(acr, axis=1).sum()
                if abs(a_old - sum(parea(Xh[lp]) for lp in lps) - a_new) > 1e-6 * a_old:
                    return ("remeshed patch area does not match the old patch minus the new loops (outer loops)")
                if an @ pin < 0:
                    ac = ac[:, [0, 2, 1]]
                tris.append(ac)
                mod_tris.append(ac)
                mod_old.append(np.repeat(patch[:1], len(ac), axis=0))
            if not used.all():  # the cavity reaches other faces (a wall, a side): their old triangles stay as they are
                tris.append(o2c[S_ext[~used]])
            # orient the new-face triangles so every directed edge of the shell is matched
            base = np.vstack(tris)
            Tc = Th + n_old
            n0 = cur + 1
            bk = np.concatenate([base[:, 0] * n0 + base[:, 1], base[:, 1] * n0 + base[:, 2], base[:, 2] * n0 + base[:, 0]])
            hk = np.concatenate([Tc[:, 0] * n0 + Tc[:, 1], Tc[:, 1] * n0 + Tc[:, 2], Tc[:, 2] * n0 + Tc[:, 0]])
            if np.isin(hk, bk).any():
                Tc = Tc[:, [0, 2, 1]]
            tris.append(Tc)
            Xs = np.vstack(XL)
            Ts = np.vstack(tris)
            he = np.vstack([Ts[:, [0, 1]], Ts[:, [1, 2]], Ts[:, [2, 0]]])
            nn = len(Xs) + 1
            if not np.array_equal(np.sort(he[:, 0] * nn + he[:, 1]), np.sort(he[:, 1] * nn + he[:, 0])):
                return ("cavity shell not closed or not consistently oriented")
            st["shell"] = (pc() - t0) * 1e3

            return drop, adj, cav_old, n_old, Xs, Ts, mod_tris, mod_old

        res = None
        # Adaptive margin: large meshes (>60k tets) keep node ratio ~0.92 with margin 2 first (cuts cavity & stitch ~70 ms);
        # mid-size meshes (20k-60k tets) keep margin 4 first so node ratio stays comfortably above 0.70.
        mgs = (2.0, 3.0, 4.0, 1.25) if len(T) >= 60000 else (4.0, 3.0, 2.0, 1.25)
        for mg in (mgs if margin is None else (margin,)):
            res = build(mg)  # a string = this margin's cavity cannot be closed (wall, loops, share): next margin
            if not isinstance(res, str) or not any(w in res for w in ("outer loops", "cavity share")):
                break
        if isinstance(res, str):
            return rej(res)
        drop, adj, cav_old, n_old, Xs, Ts, mod_tris, mod_old = res
        st["margin"] = mg

        # 4. refill (the normals of the shell point into the cavity)
        t0 = pc()
        if q_floor is None:
            pq = prev_state.get("q_min")
            q_floor = 0.15 if pq is None else min(0.15, 0.6 * float(pq))
        from . import cold_mesher as _cm
        cx, ce, straight = _cm.tets(Xs, Ts[:, [0, 2, 1]], mid=(Eh + n_old, Mh))
        ce = ce.astype(np.int64)
        Eh, Mh = np.delete(Eh, straight, axis=0), np.delete(Mh, straight, axis=0)
        st["refill"] = (pc() - t0) * 1e3

        # 5. stitch, tet10
        t0 = pc()
        nP = len(Xp)
        s2g = np.concatenate([cav_old, nP + np.arange(len(cx) - n_old)])
        Tn = s2g[ce]
        X_ext_c = cx[n_old:]
        n_ext_c = len(X_ext_c)
        nA0 = nP + n_ext_c

        def _get_xyz(idx):
            arr = np.asarray(idx, dtype=np.int64)
            out = np.empty(arr.shape + (3,), dtype=np.float64)
            m_old = arr < nP
            if m_old.any():
                out[m_old] = Xp[arr[m_old]]
            if (~m_old).any():
                out[~m_old] = X_ext_c[arr[~m_old] - nP]
            return out

        from . import kernels as _kn
        _, q = _kn.tet4_check_qual(cx, ce, 0.0)
        q_min_n = float(q.min()) if len(q) else 0.0
        if q_min_n < 1e-5:
            return rej("refill has flat tets")
        if q_min_n < q_floor:
            return rej("refill quality %.3f under the floor %.3f" % (q_min_n, q_floor))
        # volume of the refill must equal dropped volume minus what the new faces cut away: checked by closure only

        NA = nA0 + 1
        # mid nodes on the interface come from kept elements
        ka = c10[adj | drop]  # dropped elements too: old edges on the kept wall triangles keep their (curved) mid-side nodes
        ke = ka[:, _MID].reshape(-1, 2)
        km = ka[:, 4:].reshape(-1)
        kkey = np.minimum(ke[:, 0], ke[:, 1]) * NA + np.maximum(ke[:, 0], ke[:, 1])
        ko = np.argsort(kkey)
        kkey = kkey[ko]
        km = km[ko]
        ne = Tn[:, _MID].reshape(-1, 2)
        nkey = np.minimum(ne[:, 0], ne[:, 1]) * NA + np.maximum(ne[:, 0], ne[:, 1])
        uk, uinv = np.unique(nkey, return_inverse=True)
        pos = np.searchsorted(kkey, uk)
        pos_c = np.minimum(pos, max(len(kkey) - 1, 0))
        hit = (kkey[pos_c] == uk) if len(kkey) else np.zeros(len(uk), bool)
        mid_id = np.empty(len(uk), dtype=np.int64)
        mid_id[hit] = km[pos_c[hit]]
        n_newmid = int((~hit).sum())
        mid_id[~hit] = nA0 + np.arange(n_newmid)
        ua = uk[~hit] // NA
        ub = uk[~hit] % NA
        Xa_m = _get_xyz(ua)
        Xb_m = _get_xyz(ub)
        Xm = 0.5 * (Xa_m + Xb_m)
        # mids on the new faces
        Thg = Th + nP
        nk_new = uk[~hit]
        nA_tot = nA0 + n_newmid
        moved = np.zeros(nA_tot, bool)  # mid-side nodes taken off the straight edge
        moved[c10[drop][:, 4:].ravel()] = True  # re-used old mid-side nodes may be curved ones
        moved[c10[adj][:, 4:].ravel()] = False  # (those of kept elements: as before)
        ek = (Eh.min(axis=1) + nP) * NA + Eh.max(axis=1) + nP
        p = np.minimum(np.searchsorted(nk_new, ek), len(nk_new) - 1)
        k = nk_new[p] == ek
        p, cp = p[k], Mh[k]
        if (np.linalg.norm(cp - Xm[p], axis=1) > 0.25 * np.linalg.norm(Xa_m[p] - Xb_m[p], axis=1)).any():
            return rej("a projected mid-side node moves more than a quarter of its edge")
        Xm[p] = cp
        moved[nA0 + p] = True
        cn = np.concatenate([Tn, mid_id[uinv].reshape(-1, 6)], axis=1)
        cur_el = moved[cn[:, 4:]].any(axis=1)  # straight-sided new elements have a constant Jacobian, checked above
        X_ext_all = np.vstack([X_ext_c, Xm])
        keep_idx = np.nonzero(~drop)[0]
        n_kept = len(keep_idx)
        conn = np.empty((n_kept + len(cn), 10), dtype=np.int64)
        usedm = _kn.topo_mark_and_copy(c10, drop, cn, nP, nA_tot, conn[:n_kept])
        n_kept_nodes = int(usedm[:nP].sum())
        free = np.nonzero(~usedm[:nP])[0]
        newu = nP + np.nonzero(usedm[nP:])[0]
        remap = np.full(nA_tot, -1, dtype=np.int64)
        if len(newu) >= len(free):
            remap[:nP] = np.where(usedm[:nP], np.arange(nP), -1)
            remap[newu[:len(free)]] = free
            remap[newu[len(free):]] = nP + np.arange(len(newu) - len(free))
            X = np.empty((nP + len(newu) - len(free), 3), dtype=np.float64)
            X[:nP] = Xp
            X[free] = X_ext_all[newu[:len(free)] - nP]
            X[nP:] = X_ext_all[newu[len(free):] - nP]
            conn[n_kept:] = remap[cn]
            new_nodes = remap[newu]
        else:
            remap[usedm] = np.arange(int(usedm.sum()))
            X = np.vstack([Xp[usedm[:nP]], X_ext_all[usedm[nP:]]])
            conn[:n_kept] = remap[conn[:n_kept]]
            conn[n_kept:] = remap[cn]
            new_nodes = np.arange(n_kept_nodes, len(X))
        if cur_el.any():
            cn_cur = conn[n_kept:][cur_el]
            cn_g = np.ascontiguousarray(cn_cur[:, _kn.GMSH2CCX])
            inv_c, _ = _kn.inverted_and_quality(X, cn_g, want_quality=False)
            n_inv10 = int(inv_c.sum())
        else:
            n_inv10 = 0
        if n_inv10:
            return rej("%d new tet10 elements inverted after the mid-side projection" % n_inv10)
        st["stitch"] = (pc() - t0) * 1e3
        st["total"] = sum(v for k, v in st.items() if k != "margin")
        return {
            "X": X, "conn": conn, "same_conn": False,
            "changed": {"nodes": (len(X) - n_kept_nodes) / len(X), "elems": len(cn) / len(conn)},
            "n_kept_elems": len(keep_idx), "kept_elem_idx": keep_idx,
            "node_old2new": remap[:nP], "new_nodes": new_nodes,
            "face_old2new": face_old2new, "new_face_tags": new_tags,
            "new_surf_tris": remap[Thg], "new_surf_fid": hf,
            "mod_surf_tris": remap[s2g[np.vstack(mod_tris)]],
            "mod_surf_old": np.vstack(mod_old),  # per row of mod_surf_tris: an old boundary triangle (old node rows) of the same CAD face
            "q_new": q, "q_min_cav": float(q.min()), "q_mean_cav": float(q.mean()), "stages": st,
        }
    except Exception as ex:  # any failure of the local step = reject, the caller makes a new mesh
        return rej("error: %s: %s" % (type(ex).__name__, str(ex)[:160]))


try_topo.last_reject = None
