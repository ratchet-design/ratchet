"""Our own surface mesh of any CAD solid: native/fm_surf.cpp behind numpy arrays. No Gmsh.

surface(shape, size, curv, local, split) -> dict
  P (n, 3) float64  points in mm: CAD vertices, then points on edges, then points in faces
  T (m, 3) int32    triangles of all solids, oriented outward; `solid` (m,) the solid of each, `fid` (m,) its CAD face, from 1.
                    Two solids that share a face (a split plane) share its points and have its triangles once each.
  h (n,) float64    wanted size per point; `at(points)` the wanted size inside, None without local sizes
  dim, ent (n,)     dimension (0 vertex, 1 edge, 2 face) and number (from 0) of the CAD entity of each point
  mid_ab (k, 2) int32, mid (k, 3) float64   midside node of every edge of the triangles, on the true curve or surface
  note              what was repaired or left out, '' when nothing
Faces are numbered as TopExp.MapShapes does in the shape as given; a piece of a face cut by a split plane keeps its number, the
cut itself has -1. `ent` counts in the shape after the split. Raises ValueError when the shape cannot be read.
"""
import ctypes
import io

import numpy as np

from . import kernels

_D = ctypes.POINTER(ctypes.c_double)
_I = ctypes.POINTER(ctypes.c_int32)
_P, _N, _F = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
_L = None


def _lib():
    global _L
    if _L is None:
        L = kernels.load("fm_surf")
        if L is None:
            raise RuntimeError(kernels.load_note() or "fm_surf is not built")
        for f, r, a in ((L.fm_surf_open, _P, [ctypes.c_char_p, _N]), (L.fm_surf_close, None, [_P]), (L.fm_surf_counts, None, [_P, _I]),
                        (L.fm_surf_error, ctypes.c_char_p, [_P]), (L.fm_surf_note, ctypes.c_char_p, [_P]),
                        (L.fm_surf_box, None, [_P, _D, _D, _F]), (L.fm_surf_grid, None, [_P, _D, _F, _I, _D]),
                        (L.fm_surf_on, ctypes.c_int32, [_P, ctypes.c_int32, _I, _F]), (L.fm_surf_at, None, [_P, _N, _D, _D]),
                        (L.fm_surf_mesh, _N, [_P, _F, _F, _F, ctypes.POINTER(_N)]), (L.fm_surf_get, None, [_P, _D, _D, _I, _I, _I, _I]),
                        (L.fm_surf_mids, _N, [_P, _I, _D, _I]), (L.fm_surf_uses, ctypes.c_int32, [_P, _I]),
                        (L.fm_surf_slide, _N, [_N, _D, _N, _I, _N, _I, _N, _I, _N, _I, _D, _F, ctypes.c_int32]),
                        (L.fm_surf_bend, _P, [_N, _D, _N, _I, _N, _N, _I, _D, ctypes.POINTER(_N)]), (L.fm_surf_bent, None, [_P, _I, _D])):
            f.restype, f.argtypes = r, a
        _L = L
    return _L


def _d(a):
    return a.ctypes.data_as(_D)


def _i(a):
    return a.ctypes.data_as(_I)


def _ints(a, cols=None):
    """a as C-contiguous int32 (a copy when it is not), of `cols` columns."""
    a = np.ascontiguousarray(a, np.int32)
    if cols is not None and (a.ndim != 2 or a.shape[1] != cols):
        raise ValueError(f"needs an (n, {cols}) array, not {a.shape}")
    return a


def _pts(a, what):
    """a itself, an (n, 3) float array the library changes in place: a copy would lose the change."""
    if not isinstance(a, np.ndarray) or a.dtype != np.float64 or a.ndim != 2 or a.shape[1] != 3 or not a.flags.c_contiguous \
            or not a.flags.writeable:
        raise ValueError(f"{what} must be a writable C-contiguous (n, 3) float64 array")
    return a


class _Handle:
    """A shape in the library, closed with the last reference to it."""

    def __init__(self, buf):
        self.L = _lib()
        self.h = self.L.fm_surf_open(buf, len(buf))
        self.check()

    def check(self):
        err = self.L.fm_surf_error(self.h).decode()
        if err:
            raise ValueError(err)

    def __del__(self):
        if getattr(self, "h", None):  # None when fm_surf_open itself failed
            self.L.fm_surf_close(self.h)

    def at(self, points):
        p = np.ascontiguousarray(points, float).reshape(-1, 3)
        s = np.empty(len(p))
        self.L.fm_surf_at(self.h, len(p), _d(p), _d(s))
        return s


def stream(shape):
    """The shape as OpenCASCADE's binary B-rep without its display mesh."""
    from OCP.BinTools import BinTools, BinTools_FormatVersion
    b = io.BytesIO()
    BinTools.Write_s(shape, b, False, False, BinTools_FormatVersion.BinTools_FormatVersion_CURRENT)
    return b.getvalue()


def cut(shape, split):
    """The solids of a shape cut by planes [{"axis": "x", "at": mm}, ...]; the pieces share the cut faces.
    Returns the new shape and, for each of its faces, the number of the face it is a piece of (-1: a cut)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as Map, List_TopoDS_Shape
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp

    def faces(s):
        m = Map()
        TopExp.MapShapes_s(s, TopAbs_FACE, m)
        return m
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    lo, hi = (np.array([p.X(), p.Y(), p.Z()]) for p in (box.CornerMin(), box.CornerMax()))
    r = 1.2 * np.linalg.norm(hi - lo)
    args, tools = List_TopoDS_Shape(), List_TopoDS_Shape()
    args.Append(shape)
    for s in split:
        c = 0.5 * (lo + hi)
        c["xyz".index(s["axis"])] = s["at"]
        pln = gp_Pln(gp_Ax3(gp_Pnt(*c.tolist()), gp_Dir(*[float(a == s["axis"]) for a in "xyz"])))
        tools.Append(BRepBuilderAPI_MakeFace(pln, -r, r, -r, r).Face())
    op = BRepAlgoAPI_Splitter()
    op.SetArguments(args)
    op.SetTools(tools)
    op.Build()
    if not op.IsDone():
        raise ValueError(f"the split planes {list(split)} could not be cut into the part")
    old, new = faces(shape), faces(op.Shape())
    fmap = np.full(new.Extent(), -1, np.int32)
    for i in range(1, old.Extent() + 1):
        f = old.FindKey(i)
        for g in list(op.Modified(f)) or [f]:
            k = new.FindIndex(g)
            if k:
                fmap[k - 1] = i
    return op.Shape(), fmap


def surface(shape, size, curv=0, local=(), split=()):
    """Mesh a build123d or OCP shape; size in mm, curv = elements per full circle (0: none).
    local: [(where, s), ...] with where a list of face numbers (size s on them, back to `size` at 2 size from them), a box
    {"x": (lo, hi), ...} (the same around it) or a grid {"grid": .., "lo": (x, y, z), "d": cell, "v": 3-D array of sizes}."""
    L = _lib()
    fmap = None
    shape = getattr(shape, "wrapped", shape)
    if split:
        shape, fmap = cut(shape, split)
    H = _Handle(stream(shape))
    n5 = np.empty(5, np.int32)
    L.fm_surf_counts(H.h, _i(n5))
    if fmap is None:
        fmap = np.arange(1, n5[0] + 1, dtype=np.int32)
    for where, s in local:
        if not isinstance(where, dict):
            bad = sorted(set(where) - set(fmap.tolist()))
            if bad:
                raise ValueError(f"local size on unknown face(s) {bad}")
            f = np.flatnonzero(np.isin(fmap, list(where))).astype(np.int32)
            L.fm_surf_on(H.h, len(f), _i(f), s)
        elif "grid" in where:
            v, lo, d = np.ascontiguousarray(where["v"], float), np.ascontiguousarray(where["lo"], float), float(where["d"])
            if v.ndim != 3 or not v.size or lo.shape != (3,) or not d > 0 or not np.isfinite(v).all():
                raise ValueError("a local size grid needs lo (x, y, z), a cell d > 0 and a 3-D array v of sizes")
            L.fm_surf_grid(H.h, _d(lo), d, _i(np.array(v.shape, np.int32)), _d(v))
        else:
            lo, hi = np.array([where.get(a, (-1e9, 1e9)) for a in "xyz"], float).T.copy()
            L.fm_surf_box(H.h, _d(lo), _d(hi), s)
    nt = _N()
    n = L.fm_surf_mesh(H.h, size, min([size / 20 if curv else size] + [s for _, s in local]), curv, ctypes.byref(nt))
    H.check()
    P, h = np.empty((n, 3)), np.empty(n)
    dim, ent = np.empty(n, np.int32), np.empty(n, np.int32)
    T, F = np.empty((nt.value, 3), np.int32), np.empty(nt.value, np.int32)
    L.fm_surf_get(H.h, _d(P), _d(h), _i(dim), _i(ent), _i(T), _i(F))
    k = L.fm_surf_mids(H.h, None, None, None)
    ab, mid, me = np.empty((k, 2), np.int32), np.empty((k, 3)), np.empty(k, np.int32)
    L.fm_surf_mids(H.h, _i(ab), _d(mid), _i(me))
    use = np.empty((L.fm_surf_uses(H.h, None), 4), np.int32)
    L.fm_surf_uses(H.h, _i(use))
    note = L.fm_surf_note(H.h).decode()
    # triangles come face by face along the natural side of the face: one copy per use of the face in a shell, turned outward
    a = np.searchsorted(F, use[:, 2])
    b = np.searchsorted(F, use[:, 2], side="right")
    rows = np.concatenate([np.arange(i, j) for i, j in zip(a, b)] or [np.empty(0, int)])
    rev = np.repeat(use[:, 3] == 1, b - a)
    T = T[rows]
    T[rev] = T[rev][:, [0, 2, 1]]
    return {"P": P, "T": T, "h": h, "at": H.at if local else None, "fid": fmap[F[rows]], "solid": np.repeat(use[:, 1], b - a), "dim": dim,
            "ent": ent, "mid_ab": ab, "mid": mid, "note": note}


def slide(S, X, C, below=0.35, rounds=3):
    """Better the tets (X, C) under the quality `below` that fill the surface S: points in flat faces slide in their plane, those
    of straight edges along the edge, the inner ones follow. X (the points of S first) and S["mid"] change, no triangle does."""
    C, T, dim, ab = _ints(C, 4), _ints(S["T"], 3), _ints(S["dim"]), _ints(S["mid_ab"], 2)
    X, mid = _pts(X, "X"), _pts(S["mid"], 'S["mid"]')
    return _lib().fm_surf_slide(len(X), _d(X), len(C), _i(C), len(T), _i(T), len(S["P"]), _i(dim), len(mid), _i(ab), _d(mid), below, rounds)


def bend(S, X, C):
    """The middle nodes of the tet10 mesh with the corners (X, C) inside the surface S, so that no element turns over: the sides
    inside bend where those on the surface do -> (sides (k, 2), their middle nodes (k, 3)), all others inside are straight.
    Where that is not enough S["mid"] changes: these nodes stand between the CAD and the middle of their side."""
    C, sab, X, smid = _ints(C, 4), _ints(S["mid_ab"], 2), np.ascontiguousarray(X, float), _pts(S["mid"], 'S["mid"]')
    count = (_N * 5)()
    h = _lib().fm_surf_bend(len(X), _d(X), len(C), _i(C), len(S["P"]), len(smid), _i(sab), _d(smid), count)
    try:
        ab, mid = np.empty((count[0], 2), np.int32), np.empty((count[0], 3))
    except BaseException:
        _lib().fm_surf_bent(h, None, None)  # ends the handle
        raise
    _lib().fm_surf_bent(h, _i(ab), _d(mid))
    return ab, mid
