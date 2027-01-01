"""Regression checks of the 1.0 backlog fixes: native errors reach Python, phase states are freed, the CSR helpers refuse what they cannot
answer, writes land in the caller's arrays, the exact block solve, the vertex/edge/face matching margins, the link's STEP byte count and
its packed face pairs, the build target and the STEP reader.
Usage: python fastmesh/tests/test_backlog.py   (or pytest), with the native libraries built (cd fastmesh && pixi run --frozen build)."""
import json
import os
import re
import subprocess
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FASTMESH = os.path.dirname(HERE)
sys.path.insert(0, FASTMESH)

from fast import csr, kernels as K  # noqa: E402

NATIVE = K._LIB is not None
try:
    import OCP  # noqa: F401  (the CAD kernel: move_fast and the link need it)
    HAS_OCP = True
except ImportError:
    HAS_OCP = False


@unittest.skipUnless(NATIVE, "fm_kernels not built")
class NativeErrors(unittest.TestCase):
    def test_exception_becomes_python_error(self):
        # 3 << 60 doubles is past what a vector can hold: the C++ throws, the export catches it and Python raises
        with self.assertRaises((MemoryError, RuntimeError)):
            K._LIB.fm_eq_reset(1 << 60)
        self.assertEqual(K._LIB.fm_last_error(), 0)  # the code is cleared once read
        K.eq_reset(10)  # and the library still works

    def test_state_freed_when_python_fails_between_phases(self):
        X4 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        c4 = np.array([[0, 1, 2, 3]], np.int64)
        freed, real_del, real_empty = [], K.State.__del__, np.empty

        def spy_del(self):
            freed.append(bool(self.value))
            real_del(self)

        def no_room(*a, **k):
            raise MemoryError("test")

        K.State.__del__ = spy_del
        try:
            K.np.empty = no_room
            try:
                with self.assertRaises(MemoryError):
                    K.tet4_to_tet10(X4, c4)
            finally:
                K.np.empty = real_empty
            import gc
            gc.collect()
            self.assertIn(True, freed)  # the unconsumed state went to fm_state_free
            freed.clear()
            X10, conn10, _, _ = K.tet4_to_tet10(X4, c4)
            gc.collect()
            self.assertEqual(conn10.shape, (1, 10))
            self.assertNotIn(True, freed)  # a state handed to phase2 is not freed twice
        finally:
            K.State.__del__ = real_del


class CsrRefusals(unittest.TestCase):
    def _table(self):
        e = np.array([[0, 1], [0, 2], [1, 2]])
        return csr.edge_rows(e, 3)

    def test_edge_ids_missing_edge(self):
        t = self._table()
        ptr, ind = (t[0], t[1]) if isinstance(t, tuple) else (t.indptr, t.indices)
        self.assertEqual(list(csr.edge_ids(ptr, ind, [1, 2, 0], [0, 1, 2])), list(csr.edge_ids(ptr, ind, [0, 1, 0], [1, 2, 2])))
        with self.assertRaises(ValueError):
            csr.edge_ids(ptr, ind, [0, 1], [1, 3])  # 1-3 is no edge
        with self.assertRaises(ValueError):
            csr.edge_ids(ptr, ind, [7], [8])  # nor is a node past the table
        if NATIVE:
            out = K.edge_ids(ptr, ind, np.array([0, 1, 7]), np.array([1, 3, 8]))
            self.assertGreaterEqual(out[0], 0)
            self.assertEqual(list(out[1:]), [-1, -1])

    def test_pairs_refuses_bad_costs(self):
        C = np.array([[1.0, np.nan], [0.0, 2.0]])
        with self.assertRaises(ValueError):
            csr.pairs(C)
        with self.assertRaises(ValueError):
            csr.pairs(np.ones((2, 3)))
        r, c = csr.pairs(np.array([[5.0, 1.0], [1.0, 5.0]]))
        self.assertEqual(list(c), [1, 0])
        if NATIVE:
            with self.assertRaises(ValueError):
                K.pairs(C)

    def test_has_csr_does_not_need_r14(self):
        if NATIVE:
            self.assertTrue(hasattr(K._LIB, "fm_pairs"))


class Arrays(unittest.TestCase):
    def test_io_refuses_copies(self):
        a = np.zeros(6, np.int32)
        self.assertIs(K._io(a, "a", np.int32), a)
        for bad in (a[::2], a.astype(np.int64), [0, 0]):
            with self.assertRaises(ValueError):
                K._io(bad, "a", np.int32)
        ro = np.zeros(3, np.int32); ro.flags.writeable = False
        with self.assertRaises(ValueError):
            K._io(ro, "a", np.int32)

    def test_surface_handle_without_shape(self):
        from fast import own_surf
        h = own_surf._Handle.__new__(own_surf._Handle)  # as left by an fm_surf_open that raised
        h.__del__()


@unittest.skipUnless(HAS_OCP, "OCP is not installed for this Python")
class ExactSolve(unittest.TestCase):
    def _block(self, k=12):
        n = k
        r = np.concatenate([np.arange(n), np.arange(n - 1), np.arange(1, n)])
        c = np.concatenate([np.arange(n), np.arange(1, n), np.arange(n - 1)])
        v = np.concatenate([np.full(n, 2.05), np.full(2 * (n - 1), -1.0)])
        return csr.from_coo(v, r, c, (n, n)), n

    def test_dense_and_iterative_agree(self):
        from fast import move_fast as mf
        A, n = self._block()
        D = np.zeros((n, n)); D[np.repeat(np.arange(n), np.diff(A.indptr)), A.indices] = A.data
        B = np.random.default_rng(1).normal(size=(n, 3))
        want = np.linalg.solve(D, B)
        dense = mf._Exact(A)
        self.assertIsNotNone(dense.M)
        np.testing.assert_allclose(dense.solve(B), want, rtol=1e-10, atol=1e-12)
        keep = mf._EXACT_DENSE
        mf._EXACT_DENSE = 0
        try:
            it = mf._Exact(A)
            self.assertIsNone(it.M)
            np.testing.assert_allclose(it.solve(B), want, rtol=1e-7, atol=1e-9)
            self.assertTrue(it.converged)
        finally:
            mf._EXACT_DENSE = keep


class Matching(unittest.TestCase):
    @unittest.skipUnless(HAS_OCP, "OCP is not installed for this Python")
    def test_point_match_margin(self):
        from fast.move_fast import _unsure
        P0 = np.array([[0.0, 0, 0], [10, 0, 0]])
        for P1, want in ((P0 + [0.5, 0, 0], False),        # both moved a little, far apart
                         (P0 + [4.5, 0, 0], True),         # the first lands about as close to the second's old place
                         (P0.copy(), False),               # nothing moved
                         (P0 + [30, 0, 0], True)):         # moved past 15 % of the part
            C = np.linalg.norm(P0[:, None] - P1[None], axis=2)
            r, c = csr.pairs(C)
            self.assertEqual(_unsure(C, r, c, 100.0), want, P1)

    def test_thin_wall_sides_are_different_faces(self):
        from fast import face_match as fm
        def plane(i, z, nz):
            return {"id": i, "type": "Plane", "area_mm2": 100.0, "centroid": [5.0, 5.0, z], "normal": [0, 0, nz],
                    "bbox": [0, 0, z, 10, 10, z]}
        box = {"id": 9, "type": "Plane", "area_mm2": 100.0, "centroid": [5.0, 0.0, 50.0], "normal": [0, -1, 0], "bbox": [0, 0, 0, 10, 0, 100]}
        old = [plane(1, 10.0, 1), plane(2, 10.4, -1), box]
        new = [plane(11, 10.4, -1), plane(12, 10.0, 1), dict(box, id=13)]  # the same wall, listed in the other order
        m = fm.match(old, new)
        self.assertEqual(m["kept"], {1: 12, 2: 11, 9: 13})
        self.assertFalse(fm.same_kind(plane(1, 0, 1), plane(2, 0, -1)))
        self.assertTrue(fm.same_kind({"type": "Cylinder", "axis_dir": [0, 0, 1]}, {"type": "Cylinder", "axis_dir": [0, 0, -1]}))


class Link(unittest.TestCase):
    def test_packed_pairs_equal_the_old_ones(self):
        from fast import link
        rng = np.random.default_rng(3)
        X = rng.normal(size=(40, 3))
        conn = rng.integers(0, 36, size=(20, 10))  # nodes 36.. are unused and drop out
        tri = conn[:6, :3]
        fn = {1: list(range(0, 40, 2)), 2: set(range(10, 30)), 3: np.arange(5, 15), 4: [1, 2]}
        ids = np.array([-1, 7, 3, 7, -1])  # face 4 has no id, faces 1 and 3 share one
        r = {"X": X, "conn": conn, "tri": tri, "tri_fid": np.ones(len(tri), int), "fn": fn}
        n, parts = link.pack_mesh(r, ids)
        used = np.zeros(len(X), bool); used[conn] = True; num = np.cumsum(used)
        old = np.unique(np.concatenate([np.stack([np.full(int(used[np.asarray(sorted(v))].sum()), ids[f]),
                                                  num[np.asarray(sorted(v))[used[np.asarray(sorted(v))]]]], 1)
                                        for f, v in fn.items() if ids[f] >= 0]), axis=0)
        self.assertEqual(n, used.sum())
        got = np.frombuffer(parts[-1], "<i8").reshape(-1, 2)
        np.testing.assert_array_equal(got, old)

    def _serve(self, data):
        p = subprocess.run([sys.executable, "-I", os.path.join(FASTMESH, "program.py"), "--serve"], input=data, capture_output=True, timeout=120)
        return p.returncode, [json.loads(l) for l in p.stdout.splitlines() if l.startswith(b"{")]

    @unittest.skipUnless(HAS_OCP and NATIVE, "the link needs OCP and the built libraries")
    def test_serve_refuses_bad_byte_counts(self):
        code, out = self._serve(b'{"step": "a.step", "step_bytes": -1, "size_mm": 5}\n' + b"x" * 10)
        self.assertEqual((code, out[0]["code"]), (1, 1), out)
        self.assertIn("step_bytes", out[0]["reason"])
        code, out = self._serve(b'{"step": "a.step", "step_bytes": 100, "size_mm": 5}\nISO-10303')
        self.assertEqual((code, out[0]["code"]), (1, 1), out)
        self.assertIn("9 of 100", out[0]["reason"])


class Build(unittest.TestCase):
    def test_target_and_reader(self):
        with open(os.path.join(FASTMESH, "native", "build.py"), encoding="utf-8") as f:
            b = f.read()
        self.assertIn("-march=x86-64-v3", b)
        self.assertNotRegex(b, r"-mavx2|-mfma")
        with open(os.path.join(FASTMESH, "fast", "step_mesh.py"), encoding="utf-8") as f:
            self.assertIsNone(re.search(r"^\s*(from|import) build123d", f.read(), re.M))


if __name__ == "__main__":
    unittest.main(verbosity=2)
