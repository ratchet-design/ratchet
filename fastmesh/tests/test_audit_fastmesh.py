"""Checks of the audit fixes: null handles and bad size grids are errors and not crashes, face keys past 21 bits do not collide, every
thread has its own equation reducer, points at the same place in a large surface, and no personal path in the bench.
Usage: python -m pytest fastmesh/tests/test_audit_fastmesh.py, with the native libraries built (cd fastmesh && pixi run --frozen build)."""
import ctypes
import os
import re
import sys
import threading
import unittest
import unittest.mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FASTMESH = os.path.dirname(HERE)
sys.path.insert(0, FASTMESH)

from fast import cold_mesher, kernels as K, own_surf, own_tet  # noqa: E402

LIM = 1 << 21


def cube(k):
    """The surface of the unit cube with k x k squares a side: (P, T outward), corners of the sides joined."""
    g = np.arange(k + 1)
    P, T = [], []
    for ax in range(3):
        for side in (0, k):
            a, b = np.meshgrid(g, g, indexing="ij")
            p = np.empty((a.size, 3), np.int64)
            p[:, ax], p[:, (ax + 1) % 3], p[:, (ax + 2) % 3] = side, a.ravel(), b.ravel()
            i = (np.arange(k)[:, None] * (k + 1) + np.arange(k)).ravel()
            t = np.concatenate([np.c_[i, i + k + 1, i + k + 2], np.c_[i, i + k + 2, i + 1]])
            T.append((t if side else t[:, ::-1]) + sum(map(len, P)))
            P.append(p)
    P, T = np.concatenate(P), np.concatenate(T)
    u, inv = np.unique(P, axis=0, return_inverse=True)
    return u / k, inv.reshape(-1)[T].astype(np.int32)


def volume(R):
    X, C = R["X"], R["C"]
    d = np.linalg.det(X[C[:, 1:]] - X[C[:, :1]])
    assert (d > 0).all()
    return d.sum() / 6


@unittest.skipUnless(K.load("fm_surf"), "fm_surf not built")
class NullHandles(unittest.TestCase):
    def test_every_export_refuses_null(self):
        L = own_surf._lib()
        d, i = (ctypes.c_double * 64)(), (ctypes.c_int32 * 64)()
        n = ctypes.c_int64(0)
        calls = {"error": (), "note": (), "counts": (i,), "box": (d, d, 1.0), "grid": (d, 1.0, i, d), "on": (0, i, 1.0), "at": (1, d, d),
                 "mesh": (1.0, 0.1, 0.0, ctypes.byref(n)), "get": (d, d, i, i, i, i), "mids": (None, None, None), "uses": (None,)}
        for name, args in calls.items():
            with self.subTest(name), self.assertRaises(RuntimeError):
                getattr(L, "fm_surf_" + name)(None, *args)
        L.fm_surf_close(None)  # like free(NULL)
        L.fm_surf_bent(None, None, None)

    def test_handle_without_mesh(self):
        L = own_surf._lib()
        h = L.fm_surf_open(b"no shape", 8)
        try:
            self.assertTrue(L.fm_surf_error(h))
            d, i = (ctypes.c_double * 8)(), (ctypes.c_int32 * 8)()
            for name, args in {"at": (1, d, d), "get": (d, d, i, i, i, i), "mids": (None, None, None)}.items():
                with self.subTest(name), self.assertRaises(RuntimeError):
                    getattr(L, "fm_surf_" + name)(h, *args)
        finally:
            L.fm_surf_close(h)


@unittest.skipUnless(K.load("fm_tet"), "fm_tet not built")
class Tets(unittest.TestCase):
    def _code(self, step=1.0, n=(2, 2, 2), lo=(0.0, 0.0, 0.0)):
        """The error code of fm_tet_run itself (own_tet.tet_mesh checks the grid before)."""
        L, (P, T) = own_tet._lib(), cube(1)
        T = np.ascontiguousarray(T)
        v, lo, gn = np.ones(8), None if lo is None else np.array(lo, float), None if n is None else np.array(n, np.int32)
        r = L.fm_tet_run(len(P), own_tet._d(P), len(T), own_tet._i(T), None, None, 0.0, own_tet._d(v), own_tet._d(lo), step, own_tet._i(gn), 0, None, None, 1)
        try:
            count, at = (ctypes.c_int64 * 4)(), np.zeros(3)
            msg = L.fm_tet_info(r, count, own_tet._d(at)).decode()
            return count[0], msg
        finally:
            L.fm_tet_free(r)

    def test_grid(self):
        self.assertEqual(self._code(), (0, ""))
        for bad in ({"step": 0.0}, {"step": -1.0}, {"step": float("nan")}, {"step": float("inf")}, {"n": (2, 0, 2)}, {"n": (2, 2, -1)},
                    {"n": None}, {"lo": None}, {"lo": (0.0, float("nan"), 0.0)}):
            with self.subTest(bad):
                code, msg = self._code(**bad)
                self.assertNotEqual(code, 0)
                self.assertIn("grid of sizes", msg)

    def test_large_surface_with_points_at_the_same_place(self):
        # over 5000 points: the path with free points inside, and its retry when a wanted size does not go with the triangles
        P, T = cube(32)
        n = len(P)
        self.assertGreater(n, 5000)
        T = T.copy()
        T[::2] += n  # every other triangle names a second copy of its points
        P = np.concatenate([P, P])
        for h in (None, np.where(np.arange(2 * n) % 7 == 0, 0.5, 1 / 32)):
            with self.subTest(h=h is not None):
                self.assertAlmostEqual(volume(own_tet.tet_mesh(P, T, h)), 1.0, places=9)


class FaceKeys(unittest.TestCase):
    def test_pack_face_keys(self):
        np.testing.assert_array_equal(K.pack_face_keys([[3, 1, 2], [LIM - 1, 0, 5]]), [(1 << 42) | (2 << 21) | 3, (5 << 21) | (LIM - 1)])
        # (0, 0, 2^21 + 7) had the key of (0, 1, 7)
        k = K.pack_face_keys([[0, 1, 7], [0, 0, LIM + 7], [LIM, LIM + 1, LIM + 2]])
        np.testing.assert_array_equal(k, [(1 << 21) | 7, -1, -1])
        self.assertEqual(len(K.pack_face_keys(np.empty((0, 3)))), 0)

    def test_cold_mesh_joins_shared_faces_past_21_bits(self):
        # two solids over more than 2^21 points; (0, 1, 7) and (0, 1, 2^21 + 7) had one key and lost a triangle
        T = np.array([[0, 1, 7], [0, 1, LIM + 7], [1, 0, 7]], np.int32)
        self.assertEqual(*[(int(a) << 42) | (int(b) << 21) | int(c) for a, b, c in T[:2]])
        S = {"P": np.zeros((LIM + 8, 1)), "T": T, "fid": np.array([1, 2, 1]), "solid": np.array([0, 0, 1]), "note": "",
             "mid_ab": np.zeros((0, 2), int), "mid": np.zeros((0, 3))}
        seen = {}

        class Stop(Exception):
            pass

        def build(X4, c4, surf, kernels=None):
            seen.update(surf)
            raise Stop

        m = unittest.mock.patch.object
        with m(cold_mesher, "_fill", lambda *a: (S["P"], None)), m(cold_mesher.own_surf, "surface", lambda *a: S), \
                m(cold_mesher.own_surf, "slide", lambda *a: None), m(cold_mesher.own_surf, "bend", lambda *a: (S["mid_ab"], S["mid"])), \
                m(cold_mesher.t10_fast, "build_tet10_flat", build), unittest.mock.patch.dict(cold_mesher._STATE, ready=True), self.assertRaises(Stop):
            cold_mesher.cold_mesh(None, 1.0, 0)
        self.assertEqual(sorted(map(tuple, seen["tris_surf"].tolist())), [(0, 1, 7), (0, 1, LIM + 7)])


@unittest.skipUnless(K._LIB is not None, "fm_kernels not built")
class Reducer(unittest.TestCase):
    @staticmethod
    def _chain(n_mesh, between=lambda: None):
        """x1 + x2 = 0, then x1 + x2 + x3 / 2 = 0: only with the first one remembered is x3 the one that is free. -> the two picks"""
        blocked, near, dep = np.zeros((n_mesh, 3), np.uint8), np.zeros(n_mesh, np.uint8), np.zeros((n_mesh, 3), np.uint8)
        K.eq_reset(n_mesh)
        out = []
        for nodes, coefs in (([1, 2], [1.0, 1.0]), ([1, 2, 3], [1.0, 1.0, 0.5])):
            between()
            ok, n, d, c, i = K.eq_step(nodes, [1] * len(nodes), coefs, n_mesh, blocked, dep, near, None)
            assert ok
            out.append(int(n[i]))
            between()
        return out

    def test_two_threads_in_step(self):
        want = self._chain(10)
        self.assertEqual(want[1], 3)
        gate, got = threading.Barrier(2, timeout=20), {}

        def work(t, n):  # both reset before either adds its first equation, and both add the first before the second
            got[t] = self._chain(n, gate.wait)

        ths = [threading.Thread(target=work, args=a) for a in ((0, 10), (1, 5000))]
        for th in ths: th.start()
        for th in ths: th.join(60)
        self.assertEqual(got, {0: want, 1: want})

    def test_many_threads(self):
        want, bad = self._chain(10), []

        def work(t):
            for r in range(100):
                try:
                    if self._chain(10 + 997 * ((t + r) % 5)) != want: bad.append((t, r))
                except Exception as e:  # noqa: BLE001
                    bad.append(repr(e))

        ths = [threading.Thread(target=work, args=(t,)) for t in range(8)]
        for th in ths: th.start()
        for th in ths: th.join(60)
        self.assertEqual(bad, [])

    def test_large_buffer_is_given_back_and_small_ones_work(self):
        want = self._chain(10)
        self.assertEqual(self._chain(1_200_000), want)  # 3.6 million dofs, over the limit
        self.assertEqual(self._chain(10), want)
        self.assertEqual(self._chain(2000), want)


class Bench(unittest.TestCase):
    def test_no_personal_path(self):
        for name in sorted(os.listdir(os.path.join(FASTMESH, "bench"))):
            if name.endswith((".py", ".json", ".md")):
                with open(os.path.join(FASTMESH, "bench", name), encoding="utf-8") as f:
                    self.assertIsNone(re.search(r"[A-Za-z]:[/\\]+Users|/home/|loop-judge", f.read()), name)


if __name__ == "__main__":
    unittest.main()
