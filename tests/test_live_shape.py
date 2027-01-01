"""An uploaded STEP file is read by the loaded live worker (live.shape): the same files and words as without it, and the engine does the step whenever the worker cannot.
Run from the repository folder: pixi run python tests/test_live_shape.py"""
import json, os, shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path
from testkit import FAIL, ok

HERE = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="live-shape-test-")); PARTS = TMP / "parts"; PARTS.mkdir()
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), ENGINE_LOCK=str(TMP / "engine.lock")); os.environ.pop("ENGINE_LOCK_HELD", None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import contract, live, viz
import numpy as np


ONE = "from build123d import *\npart = Box(100, 20, 10) - Pos(-10, 0, 0) * Cylinder(4, 60)\n"
TWO = "from build123d import *\na = Box(50, 20, 10) - Cylinder(3, 60); a.label = 'base'\nb = Pos(50, 0, 0) * Box(50, 20, 10); b.label = 'arm'\npart = Compound(children=[a, b])\n"


def new(n, script, data=None):
    pd = PARTS / n; (pd / "cad").mkdir(parents=True); (pd / "inputs").mkdir(); (pd / "brief.json").write_text('{"part": "p"}'); (pd / "cad/part.py").write_text(script)
    if data is not None: (pd / "inputs/part.step").write_bytes(data)
    return pd


def faces(pd):
    r = subprocess.run([sys.executable, str(HERE / "engine.py"), str(pd), "faces"], cwd=HERE, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr).replace(str(pd), "PART").replace(pd.name, "PART")


def drawn(pd):
    """{face: the area of its triangles, to 0.5 %} of the drawing. The triangles themselves differ from one run of the engine to the next: gmsh meshes several faces at once."""
    if not (f := pd / "viz/cad.json").exists(): return None
    d = json.loads(f.read_text()); p, t, a = np.reshape(d["vertices"], (-1, 3)), np.reshape(d["triangles"], (-1, 3)), {}
    for n, x in zip(d["face_ids"], np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1) / 2): a[n] = a.get(n, 0) + x
    return Areas(a)


class Areas(dict):
    def __eq__(self, o): return isinstance(o, Areas) and self.keys() == o.keys() and all(abs(self[k] / o[k] - 1) < 0.005 for k in self)
    def __ne__(self, o): return not self == o


def files(pd):
    read = lambda f: (pd / f).read_bytes() if (pd / f).exists() else None
    return {**{f: read(f) for f in ("cad/faces.json", "cad/props.json", "cad/cad.key")}, "drawing": drawn(pd), "step": viz.step_key(str(pd / "cad/part.step")) if (pd / "cad/part.step").exists() else None,
            "names": sorted(f.name for f in (pd / "cad").iterdir())}


def running(): return live._W["p"] is not None and live._W["p"].poll() is None


data = {}
for n, s in (("one", ONE), ("two", TWO)):
    pd = new(f"src-{n}", s); r = faces(pd); assert r[0] == 0, r[1]; data[n] = (pd / "cad/part.step").read_bytes()
bad = data["one"][:len(data["one"]) // 3] + b"\nENDSEC;\nEND-ISO-10303-21;\n"

p = new("cold", contract.STEP_STUB, data["one"]); ok("no worker runs: none is started, the engine does the step", live.shape(p) is False and not running())
with live._LOCK: live._worker()
for n in data:
    a, b = new(f"{n}-a", contract.STEP_STUB, data[n]), new(f"{n}-b", contract.STEP_STUB, data[n]); done = live.shape(b); ra, rb = faces(a), faces(b); fa, fb = files(a), files(b)
    ok(f"{n}: the worker writes the shape and the engine takes it", done and "not read again" in rb[1] and ra[0] == rb[0] == 0, (done, rb))
    ok(f"{n}: the same shape, faces, numbers and drawing", fa == fb, [k for k in fa if fa[k] != fb[k]])
    said = lambda t: [ln.split("] ", 1)[-1] for ln in t.splitlines() if "solid" in ln]
    ok(f"{n}: the same words on its solids", said(ra[1]) == said(rb[1]) and said(ra[1]), (ra[1], rb[1]))
names = (PARTS / "two-b/cad/part.step").read_text(); ok("two: the solids keep their names", "'base'" in names and "'arm'" in names)

# a damaged file, as the first upload and in the place of a good one
for n, first in (("new", False), ("replaced", True)):
    P = [new(f"bad-{n}-{k}", contract.STEP_STUB, data["one"] if first else bad) for k in "ab"]
    if first:
        for q in P: assert faces(q)[0] == 0; (q / "inputs/part.step").write_bytes(bad)
    was = files(P[1]); done = live.shape(P[1]); left = files(P[1]); ra, rb = faces(P[0]), faces(P[1])
    ok(f"damaged, {n}: the worker refuses it and changes no file", done is False and left == was, (done, [k for k in was if was[k] != left[k]]))
    ok(f"damaged, {n}: the engine's exit code, words and files are those without the worker", ra == rb and ra[0] != 0 and files(P[0]) == files(P[1]), (ra, rb))
ok("a refused file leaves the worker running", running())

ok("a part with its own script is not for the worker", live.shape(PARTS / "src-one") is False and running())
q = new("large", contract.STEP_STUB, data["one"] + b" " * live.SHAPE_BYTES); ok("a large file is not for the worker", live.shape(q) is False)
q = new("busy", contract.STEP_STUB, data["one"])
with live._LOCK:
    t = time.monotonic(); r = []; th = threading.Thread(target=lambda: r.append(live.shape(q))); th.start(); th.join(5); t = time.monotonic() - t
ok("a busy worker is not waited for", r == [False] and t < 0.5, (r, t))


class Dies:
    """The worker's end of the line; the worker is gone as soon as it has the job."""
    def __init__(self, c, pid): self.c, self.pid = c, pid
    def send(self, x): (q / "cad/part.new.step").write_bytes(b"half"); oskit.kill_tree(self.pid); self.c.send(x)
    def __getattr__(self, n): return getattr(self.c, n)


live._W["c"] = Dies(live._W["c"], live._W["p"].pid); r = live.shape(q)
ok("a worker that dies of a file leaves nothing half written", r is False and files(q)["names"] == ["part.py"], (r, files(q)["names"]))
r = faces(q); ok("and the engine builds the part", r[0] == 0 and files(q)["step"] == files(PARTS / "one-a")["step"], r)
live.stop(); shutil.rmtree(TMP, ignore_errors=True)
print("\nall passed" if not FAIL else f"\n{len(FAIL)} FAILED: " + "; ".join(FAIL)); sys.exit(bool(FAIL))
