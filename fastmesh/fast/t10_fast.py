"""Tet4 to tet10: midside nodes, node and face tables per CAD face, and the check of the curved elements.

  1. Every edge once, with its midside node (kernels.tet4_to_tet10).
  2. The midside nodes on curved faces and edges go to the places the surface mesh gives (surf["mids"]).
  3. fn: the nodes of every CAD face; fid_keys and fid_vals: the CAD face of a corner triangle.
  4. An element with a moved midside node whose Jacobian is not positive gets straight edges again.
"""
import time
import numpy as np

from . import csr, kernels


def _adapt_kernel_edges(kres, n4):
    """(X10, conn10, edge_keys, edge_pairs) of kernels.tet4_to_tet10 -> (ne, eidx).

    The sorted keys (lo << sh) | hi are a table by lo: a lookup is a short search inside one row, not a binary search over all edges.
    """
    ep = kres[3]; ne = len(ep)
    indptr, indices = csr.edge_rows(ep, n4)

    def eidx(p, q): return csr.edge_ids(indptr, indices, p, q)
    eidx._csr = indptr, indices
    return ne, eidx


# (X10, conn10) of the last build_tet10_flat whose every element is known not inverted (post_fast skips its own check)
VERIFIED = None


def build_tet10_flat(X4, c4, surf):
    """Tet10 mesh of the tets c4 (m, 4) on the corners X4, whose first rows are the corners of the surface.

    surf: tris_surf (k, 3) the surface triangles, surf_fids (k,) the CAD face of each (1-based), face_tris_flat {face: its
    triangles}, mids = (edges (e, 2), their midside nodes (e, 3)) for the edges that are not straight.
    """
    pc = time.perf_counter
    t0 = pc()
    X4 = np.ascontiguousarray(X4, dtype=np.float64)
    c4 = np.ascontiguousarray(c4, dtype=np.int64)
    n4 = len(X4)
    global VERIFIED
    VERIFIED = None
    qual_tet4 = kernels.tet4_check_qual(X4, c4, 0.0)[1]
    kres = kernels.tet4_to_tet10(X4, c4)
    ne, eidx = _adapt_kernel_edges(kres, n4)
    X10, conn10, edge_pairs_out = kres[0], kres[1], kres[3]
    mid = conn10[:, 4:]
    t_edges = pc() - t0

    t1 = pc()
    face_tris = surf["face_tris_flat"]
    surf_tris = surf["tris_surf"]
    fn = {}
    fid_keys = fid_vals = sres = None
    if len(face_tris):
        ip_c, ix_c = eidx._csr
        sres = kernels.surf_face_nodes(n4, ip_c, ix_c, surf_tris, surf["surf_fids"], max(int(k) for k in face_tris))
    if sres is not None:
        fn, _, fid_keys, fid_vals = sres
    else:
        for fi, tri in face_tris.items():
            ei = np.unique(eidx(tri[:, (0, 1, 2)], tri[:, (1, 2, 0)]))
            fn[int(fi)] = np.concatenate([np.unique(tri), n4 + ei.astype(np.int64, copy=False)])
        ts = np.sort(surf_tris, axis=1)
        if n4 >= (1 << 21):
            raise OverflowError(f"corner node count {n4} exceeds 21-bit fid_key packing limit")
        raw_keys = (ts[:, 0] << 42) | (ts[:, 1] << 21) | ts[:, 2]
        order = np.argsort(raw_keys)
        fid_keys = np.ascontiguousarray(raw_keys[order], dtype=np.int64)
        fid_vals = np.ascontiguousarray(surf["surf_fids"][order], dtype=np.int32)
    t_fn = pc() - t1

    t1 = pc()
    moved = np.zeros(n4 + ne, dtype=np.uint8)
    ends, at = surf["mids"]
    ei = eidx(ends[:, 0], ends[:, 1])
    X10[n4 + ei] = at
    moved[n4 + ei] = 1
    t_mid = pc() - t1

    # Curved tet10 inversion check & straightening
    t1 = pc()
    cand = kernels.select_marked_mid(conn10, moved)
    n_curved_bad = 0
    n_checked = int(len(cand))
    bad_cur = np.empty(0, dtype=np.int64)
    for _ in range(6):
        if not len(cand):
            bad_cur = np.empty(0, dtype=np.int64)
            break
        inv_mask = kernels.inverted_subset(X10, conn10, cand)
        bad_cur = cand[inv_mask]
        if not len(bad_cur):
            break
        n_curved_bad += len(bad_cur)
        bad_n = np.unique(mid[bad_cur])
        ep_b = edge_pairs_out[bad_n - n4]
        X10[bad_n] = 0.5 * (X10[ep_b[:, 0]] + X10[ep_b[:, 1]])
        ch_n = np.zeros(n4 + ne, dtype=np.uint8)
        ch_n[bad_n] = 1
        cand = kernels.select_marked_mid(conn10, ch_n)
    if len(qual_tet4) and qual_tet4.min() > 0 and not len(bad_cur):
        VERIFIED = (X10, conn10)
    t_check = pc() - t1

    return {
        "X": X10,
        "conn_gmsh": conn10,
        "fn": fn,
        "fid_keys": fid_keys,
        "fid_vals": fid_vals,
        "surf_tris": surf_tris,
        "face_tris": face_tris,
        "edge_pairs": edge_pairs_out,
        "n4": int(n4),
        "qual": qual_tet4,
        "n_curved_bad": int(n_curved_bad),
        "n_inverted_after": int(len(bad_cur)),
        "n_checked": n_checked,
        "stages": {"t10_edges": t_edges, "t10_proj": t_mid + t_check, "t10_fn": t_fn, "t10_check": t_check},
    }
