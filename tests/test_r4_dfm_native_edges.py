"""dfm_native edge cases: bad counts and indices are refused, a cylinder with gaps between its triangles is not full, a CRLF
checkout of dfm_native.c names the same library, and the build has no CPU-specific flags.
  native: tests/dfm_native_edges.c (skipped without a C compiler)
Usage (from app/): pixi run python tests/test_r4_dfm_native_edges.py   Exit 1 on any failure."""
import os, re, subprocess, sys, tempfile
import numpy as np
import testkit  # noqa: F401
from build123d import Box
import dfm, build_dfm_native

fails = 0
def check(name, ok, got=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f"  {got}" if got != "" else "")); fails += not ok

with tempfile.TemporaryDirectory() as d:
    a, b = os.path.join(d, "lf.c"), os.path.join(d, "crlf.c")
    open(a, "wb").write(b"int x;\nint y;\n"); open(b, "wb").write(b"int x;\r\nint y;\r\n")
    check("lib_name: CRLF and LF sources name the same library", build_dfm_native.lib_name(a) == build_dfm_native.lib_name(b))
src = open(build_dfm_native.__file__, encoding="utf-8").read()
check("build: no -mavx2 / -mfma / -march flags", all(f'"{f}' not in src for f in ("-mavx2", "-mfma", "-march")))
check("build: no hard-coded home folder", not re.search(r"[A-Za-z]:[\\/]+Users[\\/]", src, re.I))

V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float); T = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]); FI = np.zeros(4, np.int64)
solid = Box(1, 1, 1).solids()[0]
try: dfm.Geo(solid, (V, np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 9]]), FI)); err = None
except ValueError as e: err = e
check("Geo: a triangle naming a missing vertex is a ValueError", err is not None, repr(err))
G = dfm.Geo(solid, (V, T, FI))
if G._c_mesh:
    try: G.ray(np.zeros((2, 2)), np.zeros((2, 3))); err = None
    except ValueError as e: err = e
    check("Geo.ray (native): (n, 2) origins are refused, not read past", err is not None, repr(err))
    try: G.ray(np.zeros((3, 3)), np.ones((2, 3))); err = None
    except ValueError as e: err = e
    check("Geo.ray (native): origins and directions of different length are refused", err is not None, repr(err))
else:
    print("SKIP native ray shape checks: no dfm_native library built")

cc = build_dfm_native.find_cc()
if not cc: print("SKIP native: no C compiler")
else:
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "edges.exe"); csrc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dfm_native_edges.c")
        env = {**os.environ, "PATH": os.path.dirname(cc) + os.pathsep + os.environ["PATH"]}
        r = subprocess.run([cc, "-O1", "-std=c11", "-o", exe, csrc, "-lm"], capture_output=True, text=True, env=env)
        check("native: the harness compiles", r.returncode == 0, r.stderr[-400:])
        if r.returncode == 0:
            out = dict(l.split(" ", 1) for l in subprocess.run([exe], capture_output=True, text=True, env=env).stdout.splitlines())
            check("native: an index past nV gives NULL", out.get("badindex") == "null", out.get("badindex"))
            check("native: a negative vertex count gives NULL", out.get("negcount") == "null", out.get("negcount"))
            check("native: negative point or direction counts write nothing", out.get("negreach") == "7", out.get("negreach"))
            check("native: past the float range the box bounds saturate, never NaN", out.get("flt") == "0 0", out.get("flt"))
            check("native: slivers with gaps between them are not a full cylinder", out.get("sparse") == "0", out.get("sparse"))
            check("native: touching wall triangles are a full cylinder", out.get("dense") == "1", out.get("dense"))
            check("native: a cap triangle around the axis is not a full cylinder", out.get("cap") == "0", out.get("cap"))
sys.exit(1 if fails else 0)
