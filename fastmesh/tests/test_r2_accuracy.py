"""Accuracy and race checks of the native mesher kernels (audit round 2).
Usage: python fastmesh/tests/test_r2_accuracy.py   (or pytest), with the native libraries built (cd fastmesh && pixi run --frozen build)."""
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FASTMESH = os.path.dirname(HERE)
sys.path.insert(0, FASTMESH)


def _grid_laplacian(k, shift=0.01):
    """7-point Laplacian of a k^3 grid plus shift * I, as int32/float64 CSR arrays."""
    n = k ** 3
    idx = np.arange(n).reshape(k, k, k)
    rows, cols = [np.arange(n)], [np.arange(n)]
    vals = [np.full(n, 6.0 + shift)]
    for ax in range(3):
        a = np.take(idx, np.arange(k - 1), axis=ax).ravel()
        b = np.take(idx, np.arange(1, k), axis=ax).ravel()
        rows += [a, b]; cols += [b, a]; vals += [np.full(len(a), -1.0)] * 2
    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    o = np.lexsort((c, r))
    r, c, v = r[o], c[o], v[o]
    indptr = np.zeros(n + 1, np.int32); np.cumsum(np.bincount(r, minlength=n), out=indptr[1:])
    return indptr, c.astype(np.int32), v


_POOL_CHILD = textwrap.dedent(r'''
    import sys, threading
    import numpy as np
    sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
    from fast import csr, kernels as K
    from test_r2_accuracy import _grid_laplacian
    assert K.NATIVE_AVAILABLE, "fm_kernels not built"
    indptr, indices, data = _grid_laplacian(34)          # 39304 rows: the parallel PCG path (n >= 32768)
    n = len(indptr) - 1
    A = csr.Csr(indptr, indices, data, (n, n))
    inv_d = np.full(n, 1.0 / 6.01)
    rng = np.random.default_rng(7)
    rhs = rng.standard_normal((n, 3))
    X4 = rng.standard_normal((20000, 3))
    ep = rng.integers(0, 20000, size=(30000, 2)).astype(np.int64)   # >= 8192 edges: the parallel midside path
    mid_ref = 0.5 * (X4[ep[:, 0]] + X4[ep[:, 1]])
    ROUNDS, NTH = 6, 4
    out, errs = {}, []
    go = threading.Barrier(NTH)
    def work(t):
        try:
            go.wait()                                    # the first calls start the pool from four threads at once
            for r in range(ROUNDS):
                x, it = K.pcg3_csr(A, rhs, inv_d, np.zeros((n, 3)), tol=1e-9, max_iter=3000)
                X = np.vstack([X4, np.zeros((len(ep), 3))])
                K.update_midsides(X, ep, len(X4))
                out[(t, r)] = (x, it, X[len(X4):].copy())
        except Exception as e:
            errs.append(repr(e))
    ths = [threading.Thread(target=work, args=(t,), daemon=True) for t in range(NTH)]
    for th in ths: th.start()
    for th in ths: th.join()
    assert not errs, errs
    x_ref, it_ref = K.pcg3_csr(A, rhs, inv_d, np.zeros((n, 3)), tol=1e-9, max_iter=3000)  # one caller alone
    res = np.linalg.norm(A @ x_ref - rhs) / np.linalg.norm(rhs)
    assert res < 1e-7, f"reference residual {res}"
    bad = []
    for (t, r), (x, it, mid) in sorted(out.items()):
        if it != it_ref or not np.array_equal(x, x_ref): bad.append(f"pcg t{t} r{r}: it {it} vs {it_ref}, max diff {np.abs(x - x_ref).max():.3g}")
        if not np.allclose(mid, mid_ref, rtol=0, atol=1e-12): bad.append(f"midsides t{t} r{r}: max diff {np.abs(mid - mid_ref).max():.3g}")
    assert len(out) == ROUNDS * NTH, len(out)
    assert not bad, bad[:5]
    print("OK", it_ref)
''')


def test_pool_concurrent_callers_match_single_thread():
    """P0-5: four Python threads calling the parallel kernels at once get the answer of one caller alone, with no hang."""
    try:
        p = subprocess.run([sys.executable, "-c", _POOL_CHILD, FASTMESH, HERE], capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        raise AssertionError("concurrent kernel calls hung (pool deadlock)")
    assert p.returncode == 0 and "OK" in p.stdout, (p.returncode, p.stdout[-2000:], p.stderr[-2000:])


def _cxx():
    """The C++ compiler of native/build.py: on PATH, or in fastmesh's pixi environment; None skips the header tests."""
    name = "x86_64-w64-mingw32-g++" if os.name == "nt" else "x86_64-conda-linux-gnu-g++"
    env = os.path.join(FASTMESH, ".pixi", "envs", "default", "Library" if os.name == "nt" else "", "bin")
    return os.environ.get("FM_CXX") or shutil.which(name) or shutil.which(name, path=env) or shutil.which("g++")


def _run_cpp(src, flags=()):
    """Build tests/<src> against native/ (the flags of its library) and return what it prints."""
    cxx = _cxx()
    if not cxx:
        raise unittest.SkipTest("no C++ compiler (cd fastmesh && pixi install)")
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "t.exe")
        env = dict(os.environ, PATH=os.path.dirname(cxx) + os.pathsep + os.environ.get("PATH", ""))
        b = subprocess.run([cxx, "-O2", "-std=c++17", *flags, "-I", os.path.join(FASTMESH, "native"), os.path.join(HERE, src), "-o", exe]
                           + (["-static"] if os.name == "nt" else []), capture_output=True, text=True, env=env, timeout=300)
        assert b.returncode == 0, b.stderr[-2000:]
        r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, (r.returncode, r.stdout[-1000:], r.stderr[-1000:])
        return r.stdout


def test_weighted_insphere_filter_matches_exact():
    """P1-20a: with negative lifts (weights larger than the squared distances) the filter of insphere() must not pass a
    wrong sign: 200000 five-point weighted configurations on one lifted hyperplane, filter sign == exact sign."""
    out = _run_cpp("r2_pred_check.cpp", ["-march=x86-64-v3", "-ffp-contract=off"]).split()
    trials, neg, wrong = int(out[1]), int(out[3]), int(out[5])
    assert trials > 100000 and neg == trials, out
    assert wrong == 0, f"{wrong} of {trials} filtered signs differ from the exact sign"


def test_bend_skips_flat_and_turned_tets():
    """P1-20b: the bend of fm_surf gives a flat (six == 0) or turned (six < 0) straight tet finite coefficients marked
    invalid, never NaN/Inf or a sign-flipped ratio, and leaves the middle nodes of such tets alone."""
    out = _run_cpp("r2_bend_check.cpp", ["-ffp-contract=off"])
    assert "FAIL" not in out and out.count(" ok") == 6, out


def _eq(nodes, dofs, coefs, n_mesh=4):
    from fast import kernels as K
    assert K.NATIVE_AVAILABLE, "fm_kernels not built"
    K.eq_reset(n_mesh)
    z = lambda: np.zeros((n_mesh, 3), np.uint8)
    blocked, dep, near = z(), z(), np.zeros(n_mesh, np.uint8)
    return K.eq_step(np.array(nodes, np.int64), np.array(dofs, np.int32), np.array(coefs, float), n_mesh, blocked, dep, near, None)


def test_eq_step_sums_duplicate_terms():
    """P1-21d: two terms of the same (node, dof) are one term with their sum, in the reduction and in what comes back."""
    ok, n, d, c, pick = _eq([1, 1], [1, 1], [1.0, 2.0])
    assert ok and list(n) == [1] and list(d) == [1] and list(c) == [3.0] and pick == 0, (ok, n, d, c, pick)
    ok, n, d, c, pick = _eq([1, 2, 2], [1, 1, 1], [5.0, 1.0, 2.0])
    assert ok and list(zip(n, d, c)) == [(1, 1, 5.0), (2, 1, 3.0)] and pick == 0, (ok, n, d, c, pick)


def test_eq_step_refuses_terms_out_of_range():
    """P1-21d: a node outside 1..n_mesh or a dof outside 1..3 is a ValueError, not a write past the scratch arrays."""
    for nodes, dofs in (([1, 5], [1, 1]), ([0, 1], [1, 1]), ([1, 2], [1, 4]), ([1, 2], [0, 1]), ([1, 10 ** 9], [1, 3])):
        try:
            r = _eq(nodes, dofs, [1.0, 2.0])
        except ValueError:
            continue
        raise AssertionError(f"nodes {nodes} dofs {dofs}: no error, got {r}")
    ok, n, d, c, pick = _eq([1, 4], [3, 3], [1.0, 2.0])  # the edges of the range still work
    assert ok and list(n) == [1, 4] and pick == 1, (ok, n, d, c, pick)


def test_update_midsides_writes_into_a_strided_slice():
    """P1-21a: update_midsides on a non-contiguous X (every second row of a buffer) changes the caller's X."""
    from fast import kernels as K
    assert K.NATIVE_AVAILABLE, "fm_kernels not built"
    rng = np.random.default_rng(3)
    n4, ne = 50, 20000                                   # >= 8192 edges: the parallel path
    buf = np.zeros((2 * (n4 + ne), 3)); X = buf[::2]
    X[:n4] = rng.standard_normal((n4, 3))
    ep = rng.integers(0, n4, size=(ne, 2)).astype(np.int64)
    K.update_midsides(X, ep, n4)
    assert np.allclose(X[n4:], 0.5 * (X[ep[:, 0]] + X[ep[:, 1]]), rtol=0, atol=1e-12)
    assert not buf[1::2].any()                           # the rows in between stay as they were


def _star():
    """A cube around a free middle node 0 pushed near one face: 12 tets (node 0 + a triangle of a face), the bad one there."""
    from fast import kernels as K
    c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    X = np.vstack([[0.5, 0.5, 0.03], c])
    faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    conn = []
    for a, b, cc, d in faces:
        for t in ((a, b, cc), (a, cc, d)):
            e = [0, t[0] + 1, t[1] + 1, t[2] + 1]
            if np.linalg.det(X[e[1:]] - X[0]) < 0: e[2], e[3] = e[3], e[2]
            conn.append(e)
    conn = np.array(conn, np.int64)
    bad, q = K.tet4_check_qual(X, conn, 0.0)
    return X, conn, q


def test_repair_corners_writes_into_a_strided_slice():
    """P1-21a: repair_corners on a non-contiguous X and qual changes the caller's arrays, not a copy."""
    from fast import kernels as K
    assert K.NATIVE_AVAILABLE, "fm_kernels not built"
    X0, conn, q0 = _star()
    lim = 0.5 * float(np.sort(q0)[-1])
    assert q0.min() < lim
    buf = np.zeros((2 * len(X0), 3)); X = buf[::2]; X[:] = X0
    qbuf = np.zeros(2 * len(q0)); qual = qbuf[::2]; qual[:] = q0
    free = np.zeros(len(X0), np.uint8); free[0] = 1
    changed = K.repair_corners(X, conn, qual, free, len(X0), lim, 6)
    assert changed, "the repair moved nothing (test set-up)"
    assert not np.array_equal(X[0], X0[0]), "the move of node 0 did not reach the caller's X"
    assert np.array_equal(X[1:], X0[1:]) and not buf[1::2].any()
    assert qual.min() > q0.min(), "the new qualities did not reach the caller's qual"


if __name__ == "__main__":
    fails = 0
    for name, f in sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)):
        try:
            f(); print(f"  {name}: PASS", flush=True)
        except unittest.SkipTest as e:
            print(f"  {name}: SKIP {e}", flush=True)
        except Exception as e:
            fails += 1; print(f"  {name}: FAIL {e}", flush=True)
    print(f"{fails} failed" if fails else "all passed"); sys.exit(bool(fails))
