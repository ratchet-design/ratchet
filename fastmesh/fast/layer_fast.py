"""Conformal Priority-Edge Tet4 Bisection for large parametric stretches.

When a parametric dimension grows enough that pure node movement preserves 0 inversions
but lowers mean element quality below the quality limit (e.g. a +50% plate thickness growth),
this module takes the ALREADY-moved body-fitted linear corner mesh, marks edges whose
length stretched significantly, and splits them conformally in C++ (`kernels.bisect_tet4`)
with zero Gmsh/STEP/BREP calls:
  - Identical priority-edge bisection on both volume tets and boundary triangles guarantees
    100% conformality (zero hanging nodes) and strictly positive sub-tet volumes.
  - Newly inserted boundary vertices and curved mid-side nodes are projected analytically
    onto the matched OCP faces/edges in `topo1`.
  - Reports `changed = {"nodes": ..., "elems": ...}` and `same_conn = False`.
"""
import time
import numpy as np
from OCP.GeomAbs import GeomAbs_Circle

from . import kernels, move_fast


def _project_edges(topo1, cand_es, X, sub):
    """Move the nodes sub of X in place onto the closest of the CAD edges cand_es."""
    if len(cand_es) == 1:
        einfo = topo1["edges"][cand_es[0]]
        if einfo["ctype"] == GeomAbs_Circle:
            move_fast._project_circle_inplace(einfo, X, sub)
        else:
            t_c = move_fast._project_curve_param(einfo, X[sub])
            X[sub] = move_fast._eval_open_edge(einfo, t_c, False)
    else:
        P_g = X[sub]
        best_q = P_g.copy()
        best_d = np.full(len(sub), np.inf)
        for ei in cand_es:
            einfo = topo1["edges"][ei]
            q_c = move_fast._project_circle(einfo, P_g) if einfo["ctype"] == GeomAbs_Circle else move_fast._eval_open_edge(einfo, move_fast._project_curve_param(einfo, P_g), False)
            d_c = np.linalg.norm(P_g - q_c, axis=1)
            sel = d_c < best_d
            best_q[sel] = q_c[sel]
            best_d[sel] = d_c[sel]
        X[sub] = best_q


def try_stretch_bisect(anchor, X_moved, move_info, size_mm):
    """Attempt conformal stretched-edge bisection from a valid moved mesh whose q_mean fell too low.

    Returns dict matching cold_mesher output (+ inv, qual, changed, stages) or None on reject.
    """
    if not kernels.NATIVE_AVAILABLE:
        return None
    prep = anchor.get("_prep")
    edge_pairs = anchor.get("edge_pairs")
    n4 = anchor.get("n4")
    face_tris = anchor.get("face_tris")
    topo1 = move_info.get("topo1")
    face_map = move_info.get("face_map")
    edge_map = move_info.get("edge_map")
    if prep is None or edge_pairs is None or n4 is None or not face_tris or topo1 is None or face_map is None:
        return None

    pc = time.perf_counter
    t0 = pc()
    n4 = int(n4)
    X0 = anchor["X"][:n4]
    X4_mv = np.ascontiguousarray(X_moved[:n4], dtype=np.float64)
    c4 = np.ascontiguousarray(anchor["conn"][:, :4], dtype=np.int64)
    topo0 = prep["topo0"]

    # 1. Measure per-edge stretch from anchor to moved geometry
    u = edge_pairs[:, 0]
    v = edge_pairs[:, 1]
    d0 = X0[v] - X0[u]
    d1 = X4_mv[v] - X4_mv[u]
    l0 = np.sqrt(np.einsum("ij,ij->i", d0, d0))
    l1 = np.sqrt(np.einsum("ij,ij->i", d1, d1))
    ratio = l1 / np.maximum(l0, 1e-12)
    max_ratio = float(ratio.max()) if len(ratio) else 1.0
    if max_ratio < 1.22:
        return None

    # General geometric criterion: bisect edges stretched by > 24% that are longer than 0.65 * size_mm
    mark_mask = (ratio > 1.24) & (l1 > 0.65 * float(size_mm))
    if int(mark_mask.sum()) < max(16, int(0.01 * len(edge_pairs))):
        mark_mask = (ratio > 1.18) & (l1 > 0.75 * float(size_mm))
    mark_idx = np.flatnonzero(mark_mask)
    if len(mark_idx) == 0 or len(mark_idx) > len(edge_pairs):
        return None

    mark_u = u[mark_idx].astype(np.int64, copy=False)
    mark_v = v[mark_idx].astype(np.int64, copy=False)
    # Strictly unique priority rank: longer stretched edges bisect first (tie-break by edge index)
    order = np.lexsort((mark_idx, l1[mark_idx]))
    mark_rank = np.empty(len(mark_idx), dtype=np.int32)
    mark_rank[order] = np.arange(1, len(mark_idx) + 1, dtype=np.int32)

    # Pack anchor boundary triangles + 1-based CAD face IDs
    t_list, f_list = [], []
    for fid_i, tri in face_tris.items():
        if len(tri):
            t_list.append(tri)
            f_list.append(np.full(len(tri), int(fid_i), dtype=np.int32))
    if not t_list:
        return None
    tri_c3 = np.ascontiguousarray(np.vstack(t_list), dtype=np.int64)
    tri_fid = np.ascontiguousarray(np.concatenate(f_list), dtype=np.int32)

    # 2. C++ conformal bisection of volume tets + boundary triangles
    t_b = pc()
    c4_new, tri_new, tri_fid_new, new_v_f1, new_v_f2 = kernels.bisect_tet4(
        c4, n4, tri_c3, tri_fid, mark_u, mark_v, mark_rank
    )
    t_bisect = pc() - t_b
    if len(c4_new) == 0:
        return None

    # 3. Build new corner coordinates & project curved-boundary new corners onto topo1
    t_p = pc()
    n_mark = len(mark_idx)
    n4_new = n4 + n_mark
    X4_new = np.empty((n4_new, 3), dtype=np.float64)
    X4_new[:n4] = X4_mv
    X4_new[n4:] = 0.5 * (X4_mv[mark_u] + X4_mv[mark_v])

    # Build (f1_new, f2_new) -> edge lookup in topo1 for curved CAD edges
    edges_by_fp1 = {}
    for e in topo1["edges"]:
        fs = e["faces"]
        for a_ in range(len(fs)):
            for b_ in range(a_ + 1, len(fs)):
                edges_by_fp1.setdefault((fs[a_], fs[b_]), []).append(e["idx"])

    # Map old 1-based face IDs -> new 1-based face IDs (face_map is 0-based)
    nf = len(face_map)
    old1_to_new1 = np.zeros(nf + 1, dtype=np.int32)
    for fi in range(nf):
        old1_to_new1[fi + 1] = int(face_map[fi]) + 1
    tri_fid_new1 = old1_to_new1[tri_fid_new]

    # Project newly inserted corners lying on curved faces or curved edges
    f1_new = np.where(new_v_f1 > 0, old1_to_new1[new_v_f1], 0)
    f2_new = np.where(new_v_f2 > 0, old1_to_new1[new_v_f2], 0)
    # 3a. Single-face interior new corners on non-planar faces
    m_face_only = (f1_new > 0) & (f2_new == 0)
    if m_face_only.any():
        for nf1 in np.unique(f1_new[m_face_only]).tolist():
            finfo = topo1["faces"][nf1 - 1]
            if finfo["planar"]:
                continue
            sub = (n4 + np.flatnonzero(m_face_only & (f1_new == nf1))).astype(np.int32)
            move_fast._project_surface_inplace(finfo, X4_new, sub)
    # 3b. Two-face (CAD edge) new corners on non-linear edges
    m_edge = (f1_new > 0) & (f2_new > 0)
    if m_edge.any():
        em_idx = np.flatnonzero(m_edge)
        fa_arr = np.minimum(f1_new[em_idx], f2_new[em_idx]) - 1
        fb_arr = np.maximum(f1_new[em_idx], f2_new[em_idx]) - 1
        fp_k = fa_arr.astype(np.int64) * nf + fb_arr.astype(np.int64)
        for k_val in np.unique(fp_k).tolist():
            fA, fB = divmod(k_val, nf)
            cand_es = edges_by_fp1.get((fA, fB), [])
            if not cand_es or all(topo1["edges"][ei]["linear"] for ei in cand_es):
                continue
            sub = (n4 + em_idx[fp_k == k_val]).astype(np.int32)
            _project_edges(topo1, cand_es, X4_new, sub)

    # 4. Check linear tet4 quality BEFORE building tet10 (fast early reject if bisection didn't lift q_mean)
    n_bad_t4, qual_new = kernels.tet4_check_qual(X4_new, c4_new, 0.0)
    q_min_new = float(qual_new.min()) if len(qual_new) else 0.0
    q_mean_new = float(qual_new.mean()) if len(qual_new) else 0.0
    q0_min = prep["q0_min"]
    q0_mean = prep["q0_mean"]
    q_min_lim = min(0.15, 0.6 * q0_min)
    # Same_conn=False: Gate 3 requires q_mean >= 0.9 * ref.q_mean; require 0.92 * q0_mean margin
    if q_min_new < q_min_lim or q_mean_new < 0.92 * q0_mean:
        return None
    t_corners = pc() - t_p

    # 5. Build tet10 via native C++ kernel
    t_t10 = pc()
    X10, conn10, edge_keys, edge_pairs_new = kernels.tet4_to_tet10(X4_new, c4_new)
    ne_new = len(edge_keys)

    # Build fn_new, face_tris_new, fid_keys_new, fid_vals_new and project curved boundary midsides
    if n4_new >= (1 << 21):
        return None
    raw_fk = kernels.pack_face_keys(tri_new)
    fk_ord = np.argsort(raw_fk)
    fid_keys_new = np.ascontiguousarray(raw_fk[fk_ord], dtype=np.int64)
    fid_vals_new = np.ascontiguousarray(tri_fid_new1[fk_ord], dtype=np.int32)

    # Group boundary triangles by new 1-based CAD face ID
    fo = np.argsort(tri_fid_new1)
    tf_s = tri_fid_new1[fo]
    tr_s = tri_new[fo]
    cuts = np.flatnonzero(np.diff(tf_s)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [len(tf_s)]))

    fn_new = {}
    face_tris_new = {}
    emask = np.zeros(ne_new, dtype=bool)
    cmask = np.zeros(n4_new, dtype=bool)
    mid_fcnt = np.zeros(ne_new, dtype=np.int8)
    mid_f1 = np.zeros(ne_new, dtype=np.int32)
    mid_f2 = np.zeros(ne_new, dtype=np.int32)

    from . import t10_fast as _t10
    _, eidx = _t10._adapt_kernel_edges((X10, conn10, edge_keys, edge_pairs_new), n4_new)

    for s_i, e_i in zip(starts, ends):
        cid_new = int(tf_s[s_i])
        if cid_new <= 0:
            continue
        tri_f = np.ascontiguousarray(tr_s[s_i:e_i], dtype=np.int64)
        face_tris_new[cid_new] = tri_f
        ei = eidx(tri_f[:, (0, 1, 2)], tri_f[:, (1, 2, 0)])
        emask[ei] = True
        ei = np.flatnonzero(emask)
        emask[ei] = False

        cmask[tri_f] = True
        corners = np.flatnonzero(cmask)
        cmask[corners] = False
        fn_new[cid_new] = np.concatenate([corners, n4_new + ei.astype(np.int64, copy=False)])

        # Track face incidence of boundary mid-side edges (to detect curved CAD edges)
        c_prev = mid_fcnt[ei]
        mid_f1[ei[c_prev == 0]] = cid_new
        mid_f2[ei[c_prev == 1]] = cid_new
        mid_fcnt[ei] = np.minimum(c_prev + 1, 2)

        finfo = topo1["faces"][cid_new - 1]
        if not finfo["planar"]:
            move_fast._project_surface_inplace(finfo, X10, (n4_new + ei).astype(np.int32))

    # Project 1D curved CAD edge midsides AFTER 2D faces
    em_edge = np.flatnonzero(mid_fcnt >= 2)
    if len(em_edge):
        fa_m = np.minimum(mid_f1[em_edge], mid_f2[em_edge]) - 1
        fb_m = np.maximum(mid_f1[em_edge], mid_f2[em_edge]) - 1
        fp_m = fa_m.astype(np.int64) * nf + fb_m.astype(np.int64)
        for k_val in np.unique(fp_m).tolist():
            fA, fB = divmod(k_val, nf)
            cand_es = edges_by_fp1.get((fA, fB), [])
            if not cand_es or all(topo1["edges"][ei]["linear"] for ei in cand_es):
                continue
            sub = (n4_new + em_edge[fp_m == k_val]).astype(np.int32)
            _project_edges(topo1, cand_es, X10, sub)

    # 6. Verify curved tet10 Jacobian (and straighten any folded curved tets)
    inv, qual10 = kernels.inverted_and_quality(X10, conn10, want_quality=True)
    if inv.any():
        bad = np.flatnonzero(inv)
        for _ in range(6):
            ch = np.zeros(len(X10), dtype=np.uint8)
            for i_, j_, k_ in move_fast.MID_EDGES:
                mk = conn10[bad, k_]
                X10[mk] = 0.5 * (X10[conn10[bad, i_]] + X10[conn10[bad, j_]])
                ch[mk] = 1
            cand = kernels.select_marked_mid(conn10, ch)
            if not len(cand):
                bad = np.empty(0, dtype=np.int64)
                break
            bad = cand[np.flatnonzero(kernels.inverted_subset(X10, conn10, cand))]
            if not len(bad):
                break
        if len(bad):
            return None
        inv = np.zeros(len(conn10), dtype=bool)
    t_t10_s = pc() - t_t10

    n_old_nodes = len(anchor["X"])
    n_old_elems = len(anchor["conn"])
    # Approximate share of changed nodes/elements (conservative upper bound)
    changed_nodes = min(1.0, float(max(0, len(X10) - n_old_nodes) + n_mark) / max(len(X10), 1))
    changed_elems = min(1.0, float(max(0, len(conn10) - n_old_elems) * 2) / max(len(conn10), 1))

    return {
        "X": X10,
        "conn_gmsh": conn10,
        "fn": fn_new,
        "fid_keys": fid_keys_new,
        "fid_vals": fid_vals_new,
        "face_tris": face_tris_new,
        "edge_pairs": edge_pairs_new,
        "n4": n4_new,
        "inv": inv,
        "qual": qual10,
        "changed": {"nodes": changed_nodes, "elems": changed_elems},
        "stages": {
            "lay_bisect": t_bisect,
            "lay_corners": t_corners,
            "lay_t10": t_t10_s,
            "lay_total": pc() - t0,
        },
        "note": f"stretched-edge bisect ({n_mark} edges, {n_old_elems}->{len(conn10)} tets)",
    }
