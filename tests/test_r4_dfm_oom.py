"""Out of memory in the native DFM mesh build is an error ("not enough memory"), never a mesh without a BVH that reports a clean part.
  python: Geo raises MemoryError when dfm_mesh_build returns NULL for a mesh with triangles
  native: build_bvh failing malloc makes dfm_mesh_build return NULL (tests/dfm_native_oom.c, malloc number N fails); skipped without a C compiler
Usage (from app/): pixi run python tests/test_r4_dfm_oom.py   Exit 1 on any failure."""
import os, subprocess, sys, tempfile
import numpy as np
import testkit  # noqa: F401
from testkit import FAIL, shown as check
from build123d import Box
import dfm, build_dfm_native



class NullLib:  # dfm_mesh_build out of memory
    def dfm_mesh_build(self, *a): return None
    def dfm_mesh_free(self, m): pass

V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float); T = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]); FI = np.zeros(4, np.int64)
solid = Box(1, 1, 1).solids()[0]; keep = dfm._NATIVE_LIB; dfm._NATIVE_LIB = NullLib()
try: dfm.Geo(solid, (V, T, FI)); err = None
except MemoryError as e: err = e
finally: dfm._NATIVE_LIB = keep
check("python: NULL from dfm_mesh_build raises MemoryError", err is not None and "not enough memory" in str(err), repr(err))

cc = build_dfm_native.find_cc()
if not cc: print("SKIP native: no C compiler")
else:
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "oom.exe"); src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dfm_native_oom.c")
        r = subprocess.run([cc, "-O1", "-std=c11", "-o", exe, src, "-lm"], capture_output=True, text=True, env={**os.environ, "PATH": os.path.dirname(cc) + os.pathsep + os.environ["PATH"]})
        check("native: the harness compiles", r.returncode == 0, r.stderr[-400:])
        if r.returncode == 0:
            run = lambda n: subprocess.run([exe, str(n)], capture_output=True, text=True, env={**os.environ, "PATH": os.path.dirname(cc) + os.pathsep + os.environ["PATH"]}).stdout.strip()
            check("native: no failure builds the BVH", run(0).startswith("mesh") and run(0).endswith("bvh") and "nobvh" not in run(0), run(0))
            for n, what in ((3, "nodes"), (4, "tris")):  # malloc 1 bt, 2 nrm, 3 BVH nodes, 4 BVH tris
                check(f"native: build_bvh {what} malloc fails -> NULL", run(n) == "null", run(n))
sys.exit(1 if FAIL else 0)
