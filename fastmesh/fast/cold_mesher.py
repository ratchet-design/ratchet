"""New body-fitted tet10 mesh of any CAD solid by our own meshers. No Gmsh.

  1. own_surf: the surface, with the CAD face of every triangle and the midside nodes on the true shape.
  2. own_tet: the inside, each solid on its own.
  3. t10_fast: tet4 to tet10, node and face tables per CAD face.
"""
import os
import time

import numpy as np

from . import kernels, own_surf, own_tet, t10_fast

_STATE = {"ready": False, "cores": 8}


def _physical_cores():
    try:
        import psutil
        c = psutil.cpu_count(logical=False)
        if c and c > 0:
            return int(c)
    except Exception:
        pass
    lc = os.cpu_count() or 1
    return max(1, lc // 2 if lc >= 4 else lc)


def init_mesher():
    """Load the libraries and warm up on a plain Box (never the chain's part)."""
    _STATE.update(ready=True, cores=_physical_cores())
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    cold_mesh(BRepPrimAPI_MakeBox(gp_Pnt(-10, -5, -2.5), 20, 10, 5).Shape(), size_mm=4.0, curv=0)


def tets(P, T, h=None, field=None, mid=None):
    """Tets inside the closed surface (P, T), oriented outward -> (X with P first, C positive, rows of `mid` to keep straight)."""
    V = own_tet.tet_mesh(P, T, h=h, field=field, mid=mid, threads=_STATE["cores"])
    return V["X"], V["C"], V["bad"]


def _inside_sizes(S, size):
    """The wanted sizes inside on a grid, for own_tet: (values, smallest corner, step)."""
    lo, hi = S["P"].min(0), S["P"].max(0)
    step = max(size / 2, (float(np.prod(hi - lo)) / 2e5) ** (1 / 3))
    n = np.ceil((hi - lo) / step).astype(int) + 1
    g = np.stack(np.meshgrid(*[lo[i] + step * np.arange(n[i]) for i in range(3)], indexing="ij"), -1)
    return S["at"](g.reshape(-1, 3)).reshape(n), lo, step


def _fill(S, size):
    """Every solid of the surface S filled on its own: two solids share only triangles, and those stay as they are."""
    P, T, E, M = S["P"], S["T"], S["mid_ab"], S["mid"]
    solids = np.unique(S["solid"])
    # only a shape with local sizes says what it wants inside; else the sides of the triangles do
    h, field = (S["h"], _inside_sizes(S, size)) if S["at"] else (None, None)
    if len(solids) == 1:
        return tets(P, T, h, field, (E, M))[:2]
    X, C, n = [P], [], len(P)
    for s in solids:
        used, t = np.unique(T[S["solid"] == s], return_inverse=True)
        new = np.full(len(P), -1, np.int32)
        new[used] = np.arange(len(used), dtype=np.int32)
        e = np.flatnonzero((new[E] >= 0).all(1))
        x, c, _ = tets(P[used], t.reshape(-1, 3), None if h is None else h[used], field, (new[E[e]], M[e]))
        k = len(x) - len(used)
        X.append(x[len(used):])
        C.append(np.r_[used, np.arange(n, n + k)][c])
        n += k
    return np.concatenate(X), np.concatenate(C)


def cold_mesh(shape, size_mm, curv, split=(), local=()):
    """New tet10 mesh of an in-memory build123d/OCP shape; split and local as in own_surf.surface.

    Returns a dict with X, conn_gmsh, fn, fid_keys, fid_vals, surf_tris, repeatable, stages, note.
    """
    if not _STATE["ready"]:
        init_mesher()
    pc = time.perf_counter
    size_mm = float(size_mm)
    curv = int(curv) if curv else 0
    t0 = pc()
    S = own_surf.surface(shape, size_mm, curv, local, split)
    t1 = pc()
    X4, c4 = _fill(S, size_mm)
    own_surf.slide(S, X4, c4)
    inner = own_surf.bend(S, X4, c4)
    t2 = pc()
    T, fid = S["T"], S["fid"]
    n_solids = len(np.unique(S["solid"]))
    if n_solids > 1:  # a face between two solids is in T once per solid
        if len(S["P"]) >= (1 << 21):  # a corner number does not fit 21 bits: compare the rows, slower, same order
            one = np.unique(np.sort(T, axis=1).astype(np.int64), axis=0, return_index=True)[1]
        else:
            one = np.unique(kernels.pack_face_keys(T), return_index=True)[1]
        T, fid = T[one], fid[one]
    o = np.argsort(fid, kind="stable")
    T, fid = T[o].astype(np.int64), fid[o]
    ids = np.unique(fid[fid > 0])
    a, b = np.searchsorted(fid, ids), np.searchsorted(fid, ids, side="right")
    R = t10_fast.build_tet10_flat(X4, c4, {
        "tris_surf": T, "surf_fids": fid, "face_tris_flat": {int(f): T[i:j] for f, i, j in zip(ids, a, b)},
        "mids": (np.concatenate([S["mid_ab"], inner[0]]), np.concatenate([S["mid"], inner[1]])),
    })
    if R["n_inverted_after"]:
        raise RuntimeError(f"{R['n_inverted_after']} inverted elements")
    st = R["stages"]
    return {
        **{k: R[k] for k in ("X", "conn_gmsh", "fn", "fid_keys", "fid_vals", "surf_tris", "face_tris", "edge_pairs", "n4", "qual", "n_checked", "n_curved_bad")},
        "n_surf": len(S["P"]), "conformal": n_solids == 1, "face_bb": None, "repeatable": True, "note": S["note"],
        "stages": {"2d": t1 - t0, "3d": t2 - t1, "t10_edges": st["t10_edges"], "t10_proj": st["t10_proj"], "t10_fn": st["t10_fn"], "t10_check": st["t10_check"]},
    }
