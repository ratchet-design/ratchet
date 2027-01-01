"""Our own tetrahedral mesher for the inside of closed surfaces: native/fm_tet.cpp behind numpy arrays.

tet_mesh(P, T) -> dict
  X (k, 3) float64  all points: the given ones first, unchanged and in order, then new ones inside
  C (m, 4) int32    tets, positive: det(X[c1]-X[c0], X[c2]-X[c0], X[c3]-X[c0]) > 0
  body (m,) int32   shell number of every tet
  bad (j,) int32    edges of `mid` whose middle node still leaves a tet10 that may turn over: keep them straight
The given triangles are faces of the result as they are. Raises SurfaceError, with the place in it, for a surface that is
open, turned the wrong way or cuts itself.
"""
import ctypes

import numpy as np

from . import kernels

_D = ctypes.POINTER(ctypes.c_double)
_I = ctypes.POINTER(ctypes.c_int32)
_L = None


class SurfaceError(ValueError):
    """The surface cannot be meshed. `at` is the place (x, y, z), or None."""
    at = None


def _lib():
    global _L
    if _L is None:
        L = kernels.load("fm_tet")
        if L is None:
            raise RuntimeError(kernels.load_note() or "fm_tet is not built")
        L.fm_tet_run.restype = ctypes.c_void_p
        L.fm_tet_run.argtypes = [ctypes.c_int32, _D, ctypes.c_int32, _I, _I, _D, ctypes.c_double, _D, _D, ctypes.c_double, _I, ctypes.c_int32, _I, _D, ctypes.c_int32]
        L.fm_tet_info.restype = ctypes.c_char_p
        L.fm_tet_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), _D]
        L.fm_tet_get.argtypes = [ctypes.c_void_p, _D, _I, _I, _I]
        L.fm_tet_free.argtypes = [ctypes.c_void_p]
        _L = L
    return _L


def _d(a):
    return None if a is None else a.ctypes.data_as(_D)


def _i(a):
    return None if a is None else a.ctypes.data_as(_I)


def tet_mesh(P, T, h=None, field=None, mid=None, threads=0):
    """Mesh the inside of the triangles T (m, 3), oriented outward, over the points P (n, 3) in mm.

    h (n,): wanted size per point, default the mean side length there. field: sizes for
    the inside on a grid, (values v[ix, iy, iz], smallest corner (3,), step). mid: (E (e, 2), M (e, 3)), the middle nodes M
    that edges E of the surface will get; the inside is shaped so that the tet10 with them are valid. threads: 0 for one per
    core; the result does not depend on it."""
    L = _lib()
    P = np.ascontiguousarray(P, np.float64).reshape(-1, 3)
    T = np.ascontiguousarray(T, np.int32).reshape(-1, 3)
    h = None if h is None else np.ascontiguousarray(np.broadcast_to(np.asarray(h, np.float64), len(P)))
    v = lo = gn = None
    step = 0.0
    if field is not None:
        v, lo, step = np.asarray(field[0], np.float64), np.array(field[1], np.float64), float(field[2])
        if v.ndim != 3 or not v.size or lo.shape != (3,) or not step > 0 or not np.isfinite(v).all():
            raise ValueError("field needs a 3-D array of sizes, the smallest corner (x, y, z) and a step > 0")
        gn = np.array(v.shape, np.int32)
        v = np.ascontiguousarray(v.ravel(order="F"))
    E, M = (np.zeros((0, 2), np.int32), np.zeros((0, 3))) if mid is None else (np.ascontiguousarray(mid[0], np.int32), np.ascontiguousarray(mid[1], np.float64))
    if E.ndim != 2 or E.shape[1] != 2 or M.shape != (len(E), 3):
        raise ValueError(f"mid needs edges (e, 2) and their middle nodes (e, 3), not {E.shape} and {M.shape}")
    r = L.fm_tet_run(len(P), _d(P), len(T), _i(T), None, _d(h), 0.0, _d(v), _d(lo), step, _i(gn), len(E), _i(E), _d(M), int(threads))
    try:
        count, at = (ctypes.c_int64 * 4)(), np.zeros(3)
        msg = L.fm_tet_info(r, count, _d(at)).decode()
        if count[0]:
            e = SurfaceError(msg)
            e.at = tuple(at.tolist()) if " near x " in msg else None
            raise e
        X, C, body, bad = np.empty((len(P) + count[1], 3)), np.empty((count[2], 4), np.int32), np.empty(count[2], np.int32), np.empty(count[3], np.int32)
        X[:len(P)] = P
        L.fm_tet_get(r, _d(X[len(P):]), _i(C), _i(body), _i(bad))
    finally:
        L.fm_tet_free(r)
    return {"X": X, "C": C, "body": body, "bad": bad}
