"""A circle or a box on a face (Studio): the page reads and writes the engine's own regions, a too small one is refused before it is saved, and the engine gives the load its right total.
Run from app/: pixi run python tests/test_studio_area.py [page exact solve second carry moves]   (the page's part needs node)"""
import json, math, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tests")]
import areas, changes, record, testkit
from testkit import FAIL, ok

STEEL = {"name": "4130", "E_MPa": 205000, "nu": 0.29, "yield_MPa": 460, "density_t_mm3": 7.85e-9}


def circle(f, c, r, axis="z"): return {"and": [{"faces": [f]}, {"cylinder": {"center": c, "axis": axis, "radius": r, "inside": True}}]}
def deep(f, c, r, lo, hi, axis="z"): return {"and": [*circle(f, c, r, axis)["and"], {"box": {axis: [lo, hi]}}]}   # on a curved face
def box(f, **b): return {"and": [{"faces": [f]}, {"box": b}]}


def page():
    if not shutil.which("node"): print("SKIP: no node here"); return
    js = """import * as A from './console/static/studio/area.js'; const o = {}, c = { kind: 'circle', face: 6, n: 2, at: [10, -2.5], size: [15] }, b = { kind: 'box', face: 6, n: 2, at: [10, 0], size: [30, 16] };
    // the face z = 5, x -50 to 50, y -10 to 10, with a hole x 30 to 40, y -5 to 5
    const q = (x0, x1, y0, y1) => [[[x0, y0, 5], [x1, y0, 5], [x1, y1, 5]], [[x0, y0, 5], [x1, y1, 5], [x0, y1, 5]]], T = [...q(-50, 30, -10, 10), ...q(40, 50, -10, 10), ...q(30, 40, -10, -5), ...q(30, 40, 5, 10)];
    o.circle = A.makeArea(c, 5); o.box = A.makeArea(b); o.back = [A.readArea(o.circle), A.readArea(o.box)]; o.turned = A.readArea({ and: [...o.circle.and].reverse() }); o.body = [A.makeArea({ ...c, body: 'UP' }, 5), A.readArea(A.makeArea({ ...c, body: 'UP' }, 5)), A.readArea({ and: o.circle.and, body: 'PART' }), A.readArea({ and: o.circle.and, body: '*' })]; o.x = A.readArea(A.makeArea({ ...b, n: 0 }));
    const C = o.circle.and[1].cylinder, F = o.circle.and[0]; o.other = [{ or: o.circle.and }, { and: [F] }, { and: [...o.circle.and, F] }, { and: [F, { cylinder: { ...C, inside: false } }] }, { and: [F, { cylinder: C, tol: 1 }] }, { and: [{ faces: [6, 5] }, { cylinder: C }] }, { and: [F, { box: { x: [0, 1] } }] }, { and: [F, { box: { x: [0, 1], y: [0, 1], z: [0, 1] } }] }, { and: [F, { not: [{ cylinder: C }] }] }, { faces: [6] }, 'A', null].map(A.readArea);
    const up = { flat: true, dir: [0, 0, 1] }, slant = { flat: true, dir: [0, 0.6, 0.8] }; o.suits = [A.suits(c, up), A.suits(c, slant), A.suits(b, up), A.suits(b, slant), A.suits({ ...c, n: 0 }, up), A.suits(c, { flat: false, dir: [0, 0, 1] })];
    o.wrong = [A.wrongArea(c, T, 5), A.wrongArea({ ...c, size: [14.9] }, T, 5), A.wrongArea({ ...b, size: [30, 14] }, T, 5), A.wrongArea({ ...c, at: [35, 0] }, T, 5), A.wrongArea({ ...c, at: [70, 0] }, T, 5)];
    o.size = [A.sizeAt({ size_mm: 5 }, 6), A.sizeAt({ size_mm: 5, local: [{ faces: [6], size_mm: 1 }, { faces: [2], size_mm: 0.5 }] }, 6), A.sizeAt({ size_mm: 5, local: [{ box: { x: [0, 1] }, size_mm: 1 }] }, 6)]; const B = { lo: [-50, -10, 5], hi: [50, 10, 5] };
    o.first = ['circle', 'box'].map((k) => [5, 1].map((h) => A.wrongArea(A.firstArea(k, 6, 2, [0, 0], B, h), T, h) || A.firstArea(k, 6, 2, [0, 0], B, h).size)); console.log(JSON.stringify(o));"""
    r = subprocess.run(["node", "--input-type=module", "-e", js], cwd=HERE, capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode: return ok("area.js runs", False, r.stderr[-600:])
    o = json.loads(r.stdout); C, B = circle(6, [10, -2.5, 5], 7.5), box(6, x=[-5, 25], y=[-8, 8])
    ok("a circle is saved as the face and a cylinder", o["circle"] == C, o["circle"]); ok("a box is saved as the face and a box", o["box"] == B, o["box"])
    ok("both open again with their numbers", o["back"] == [{"kind": "circle", "face": 6, "n": 2, "at": [10, -2.5], "size": [15]}, {"kind": "box", "face": 6, "n": 2, "at": [10, 0], "size": [30, 16]}], o["back"])
    ok("one on another solid keeps its name", o["body"] == [{**C, "body": "UP"}, {**o["back"][0], "body": "UP"}, o["back"][0], None], o["body"]); ok("the order of the two does not matter, nor the axis", o["turned"] == o["back"][0] and o["x"] and o["x"]["n"] == 0, (o["turned"], o["x"])); ok("any other combination is not one of them", not any(o["other"]), o["other"])
    ok("a slanted face takes the circle only, and a round face none", o["suits"] == [True, True, True, False, False, False], o["suits"])
    w = o["wrong"]; ok("a good one passes; too small, in a hole and beside the face are refused", w[0] == "" and all("at least 15 mm" in x for x in w[1:3]) and all("not on Face 6" in x for x in w[3:]), w)
    ok("the element size of the face itself counts", o["size"] == [5, 1, 5], o["size"]); ok("the first one offered is never refused", o["first"] == [[[15], [8]], [[40, 15], [40, 8]]], o["first"])
    a, b = areas.read({}, C), areas.read({"regions": {"R": B}}, "R"); ok("the engine reads the same two", a[:3] == (6, 2, "circle") and [*a[3], *a[4]] == [10, -2.5, 7.5, 7.5] and b[:3] == (6, 2, "box") and [*b[3], *b[4]] == [10, 0, 15, 8], (a, b))
    ok("and no other", not any(areas.read({}, s) for s in ({"faces": [6]}, {"or": C["and"]}, {"and": [*C["and"], {"faces": [6]}]}, {"and": [{"faces": [6]}, {"box": [[0, 0], [1, 1]]}]}, {"and": [{"faces": [6]}, {"cylinder": {}}]}, "ALL", None)))
    ok("both have words", record.rlabel(C) == "Circle on Face 6" and changes.place(C, {}) == "a circle of 15 mm on Face 6" and changes.place(B, {}) == "a box of 30 x 16 mm on Face 6", (record.rlabel(C), changes.place(C, {}), changes.place(B, {})))


def layer():
    """On a curved face a circle means the layer that was clicked: a tube of 30 mm along x has its far side in the same face."""
    if not shutil.which("node"): print("SKIP: no node here"); return
    js = """import * as A from './console/static/studio/area.js'; const R = 15, N = 72, p = (i, x) => [x, R * Math.sin(2 * Math.PI * (i % N) / N), R * Math.cos(2 * Math.PI * (i % N) / N)], T = []; for (let i = 0; i < N; i++) T.push([p(i, -40), p(i + 1, -40), p(i + 1, 40)], [p(i, -40), p(i + 1, 40), p(i, 40)]);
    const L = (at, r, z) => A.layerOf(T, 2, at, r, z), c = { kind: 'circle', face: 3, n: 2, at: [10, 0], size: [16], z: 15 }, d = L([10, 0], 8, 15).deep, full = { ...c, deep: d }, saved = A.makeArea(full, 15);
    const step = [[[0, 0, 0], [20, 0, 0], [20, 20, 0]], [[0, 0, 0], [20, 20, 0], [0, 20, 0]], [[0, 0, 1], [20, 0, 1], [20, 20, 1]], [[0, 0, 1], [20, 20, 1], [0, 20, 1]]];
    console.log(JSON.stringify({ top: d, low: L([10, 0], 8, -14).deep, side: L([10, 6], 5, 15).deep, wide: L([10, 0], 14.9, 15).why, edge: L([10, 11], 6, 15).why, off: L([10, 20], 5, 15).why, thin: A.layerOf(step, 2, [10, 10], 5, 0.9).deep, saved, back: A.readArea(saved), on: [[10, 1, 14.9], [10, 1, -14.9], [30, 0, 15]].map((q) => A.inArea(full, q)),
      suits: [A.suits(full, { flat: false }), A.suits(c, { flat: false }), A.suits(full, { flat: true, dir: [0, 0, 1] })], look: A.lookAt(T, [10, 15, 0]).map(Math.abs), wrong: [A.wrongArea(full, T, 3), A.wrongArea({ ...full, size: [29.8] }, T, 3)] }));"""
    r = subprocess.run(["node", "--input-type=module", "-e", js], cwd=HERE, capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode: return ok("area.js runs", False, r.stderr[-600:])
    o = json.loads(r.stdout); ok("the near side only: the range ends at the axis of the tube", abs(o["top"][0]) < 0.05 and o["top"][1] > 30 and abs(o["low"][1]) < 0.05 and o["low"][0] < -30 and abs(o["side"][0]) < 0.05, o)
    ok("a circle that reaches round to the side is refused", o["wide"] == o["edge"] == "steep" and o["off"] == "off" and o["wrong"][0] == "" and "steep side of Face 3, seen along Z" in o["wrong"][1], o); ok("two layers 1 mm apart are told apart", abs(o["thin"][0] - 0.5) < 1e-9, o["thin"])
    a = areas.read({}, o["saved"]); ok("saved with its range, read again by the page and by the engine", o["back"]["deep"] == o["saved"]["and"][2]["box"]["z"] and a and a[:3] == (3, 2, "circle") and list(a[5]) == o["back"]["deep"], (o, a)); ok("the far side is not in it", o["on"] == [True, False, False], o["on"]); ok("with a range it belongs on a curved face, without one on a flat one", o["suits"] == [True, False, False], o["suits"]); ok("a click on the side looks along y", o["look"][1] > 0.99, o["look"])


def tube():
    """A thin tube, 30 mm wide with a wall of 2 mm, held at one end: a circle of 16 mm on its top, wider than the wall is thick, takes a load or holds it, and the far side gets nothing."""
    tmp = Path(tempfile.mkdtemp(prefix="tube-"))
    def new(name, S, R=15): pd = tmp / name; (pd / "cad").mkdir(parents=True); (pd / "cad" / "part.py").write_text(f"from build123d import Cylinder, Rot\npart = Rot(0, 90, 0) * (Cylinder({R}, 80) - Cylinder({R - 2}, 80))\n", encoding="utf-8"); (pd / "setup.json").write_text(json.dumps(S), encoding="utf-8"); return pd
    def table(name, R): f = new(name, {}, R); testkit.run("engine.py", f, "faces"); return json.loads((f / "cad" / "faces.json").read_text(encoding="utf-8"))
    T, U = table("f", 15), table("g", 17); top = next(x["id"] for x in T if x["type"] == "Cylinder" and x["bbox"][5] > 14.9); on = lambda x, r=8: deep(top, [x, 0, 15], r, 0, 46); end = {"plane": {"axis": "x", "at": -40}}; want = 2 * math.pi * 64; push = lambda k, reg: {"type": k, "region": reg, "vector": [0, 0, -500]}
    cases = {"a force": ("coarse", end, push("force", on(15)), 500), "a spread force": ("coarse", end, push("distributed", on(15)), 500), "a spread force, live": ("preview", end, push("distributed", on(15)), 500), "a pressure": ("coarse", end, {"type": "pressure", "region": on(15), "p_MPa": 2}, want), "a support": ("coarse", on(-15), push("distributed", on(20)), 500), "too wide": ("coarse", end, push("distributed", on(15, 14.9)), 0)}
    def run(k):
        mode, hold, load, _ = cases[k]; pd = new(k.replace(" ", "-").replace(",", ""), {"material": STEEL, "mesh": {"size_mm": 3, "auto_passes": 0}, "bcs": [{"region": hold, "dofs": [1, 2, 3]}], "loads": [load], "probes": {}}); r = testkit.run("engine.py", pd, mode, env={"ENGINE_LOCK": str(pd / "lock"), "RATCHET_EXTERNAL_SOLVER": "off"}, timeout=300); f = pd / "fea" / mode / "level.json"
        return r, json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}, _deck(pd, mode)
    with ThreadPoolExecutor(3) as ex: R = dict(zip(cases, ex.map(run, cases)))
    r = R.pop("too wide")[0]; ok("a circle that reaches round to the side ends the run in plain words", r.returncode == 5 and "steep side of the face, seen along Z" in r.stdout + r.stderr, (r.returncode, (r.stdout + r.stderr)[-500:]))
    inside = lambda xyz, N, x, d=0.05, more=0: bool(N) and all(xyz[n][2] > 12 and -d < math.hypot(*xyz[n][1:]) - 15 < 0.05 and math.hypot(xyz[n][0] - x, xyz[n][1]) <= 8.001 + more for n in N)  # more: an element that the border cuts carries its part inside with all of its nodes (engine.over)
    for k, (r, lv, (xyz, load, held)) in R.items():
        w = cases[k][3]; z_ = _z(lv); ok(f"{k} on a circle on the tube: the support takes {w:.5g} N, {[round(v, 2) for v in z_]}", r.returncode == 0 and z_ and min(abs(abs(v) / w - 1) for v in z_) < 5e-3, (r.returncode, z_, (r.stdout + r.stderr)[-700:]))
        N = {n for n, v in load.items() if v}; x = 20 if k == "a support" else 15
        # a plain force acts at one point, the middle of the area, which lies a little under the round surface
        if k != "a pressure": ok(f"{k}: {len(N)} loaded nodes on the near side, {_push(xyz, load)}", inside(xyz, N, x, 1.2 if k == "a force" else 0.05, 3) and _right(xyz, load, x), [xyz.get(n) for n in N if not inside(xyz, {n}, x, 0.05, 3)][:9])
        if k == "a support": ok(f"{k}: {len(held)} nodes held, all inside the circle and on the near side", inside(xyz, held, -15), [xyz.get(n) for n in held if not inside(xyz, {n}, -15)][:9])
    S = {"loads": [{"region": on(0)}]}; st = {"areas": areas.stamps(S, {}, T)}; L = areas.places(S, st, U); ok("a wider tube: the circle stays in the middle, its range still ends at the axis", len(L) == 1 and L[0]["now"] == deep(top, [0, 0, 17], 8, 0, 48), (L, st))
    up = [{**x, "bbox": [a + d for a, d in zip(x["bbox"], [0, 0, 7] * 2)], "axis_point": [*x.get("axis_point", [0, 0, 0])[:2], 7]} for x in T]; L = areas.places(S, st, up); ok("the tube moves up: the range goes along", len(L) == 1 and L[0]["now"] == deep(top, [0, 0, 22], 8, 7, 53), L); shutil.rmtree(tmp, ignore_errors=True)


def exact():
    """The size of an area on a face of 100 x 20 mm, against the formula."""
    def tris(nx, ny, tilt=0.0):
        x, y = np.linspace(-50, 50, nx + 1), np.linspace(-10, 10, ny + 1); p = lambda i, j: np.array([x[i], y[j], tilt * y[j]]); T = [t for i in range(nx) for j in range(ny) for t in ((p(i, j), p(i + 1, j), p(i + 1, j + 1)), (p(i, j), p(i + 1, j + 1), p(i, j + 1)))]
        P = np.array(T); return [(1, (0, 1, 2), np.arange(len(P)), P[:, 0], P[:, 1], P[:, 2], 0.5 * np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]))]
    size = lambda s, *a: sum(float((q * np.linalg.norm(v, axis=1) / np.abs(v[:, areas.read({}, s)[1]])).sum()) for q, v in areas._inside(areas.read({}, s), tris(*a))); r = 12; cut = r * r * math.acos(5 / r) - 5 * math.sqrt(r * r - 25)
    for n in ((1, 1), (7, 3), (40, 9)):
        got = [size(circle(6, [3, 1, 0], 7), *n), size(circle(6, [0, 5, 0], r), *n), size(box(6, x=[-7, 9], y=[-4, 3]), *n), size(box(6, x=[40, 70], y=[0, 30]), *n)]; want = [math.pi * 49, math.pi * r * r - cut, 112, 100]
        ok(f"circle and box, whole and over the edge, on {n[0]} x {n[1]} elements", np.allclose(got, want, rtol=1e-9), (got, want))
    fit = lambda s, *a: areas.fits(areas.read({}, s), tris(*a)); R = tris(7, 3); R[0][-1][3] = [0, 9, 9]
    ok("only on a flat face that it cuts straight through", [fit(circle(6, [3, 1, 0], 7), 7, 3), fit(box(6, x=[0, 9], y=[0, 9]), 7, 3), fit(circle(6, [3, 1, 0], 7), 7, 3, 0.75), fit(box(6, x=[0, 9], y=[0, 9]), 7, 3, 0.75), fit(circle(6, [3, 1, 0], 7, "x"), 7, 3), areas.fits(areas.read({}, circle(6, [3, 1, 0], 7)), R)] == [True, True, True, False, False, False])
    ok("on a slanted face the circle is longer", math.isclose(size(circle(6, [3, 1, 0], 7), 7, 3, 0.75), math.pi * 49 * 1.25, rel_tol=1e-9))


def cut():
    """A pressure on a region with a border inside a face, written in any other way, has the size of that region; what no scale can put right is said."""
    P = lambda *c: np.array([[*c, *((np.array(c[i], float) + c[j]) / 2 for i, j in ((0, 1), (1, 2), (0, 2)))]], float); T = np.concatenate([P((0, 0, 0), (20, 0, 0), (0, 20, 0)), P((20, 20, 0), (0, 20, 0), (20, 0, 0))])
    size = lambda s, neg=1: float((areas.cover(T, lambda p, i, e: neg * areas.depth_in(s, 0)(p, neg * e)) * 200).sum()); disc = {"cylinder": {"center": [11, 9, 0], "axis": "z", "radius": 5, "inside": True}}; got = [size(disc), size(disc, -1), size({"box": {"x": [3, 14], "y": [-5, 9]}}), size({"box": {"x": [0, 20]}})]; want = [25 * math.pi, 400 - 25 * math.pi, 99, 400]
    ok("the share of an element face inside a circle, outside of it, in a box, in one that ends at its edge", np.allclose(got, want, rtol=2e-3), (got, want))
    tmp = Path(tempfile.mkdtemp(prefix="cut-")); top = {"plane": {"axis": "z", "at": 10}}; c = lambda x, y, r: {"cylinder": {"center": [x, y, 10], "axis": "z", "radius": r, "inside": True}}
    tube = lambda y: {"cylinder": {"center": [0, 0, 0], "axis": "x", "radius": 15}}; flat, bent = "Pos(20, 10, 5) * Box(40, 20, 10)", "Rot(0, 90, 0) * Cylinder(15, 80)"
    cases = {"a ring": (flat, {"and": [top, c(20, 10, 8), {"not": [c(20, 10, 4)]}]}, 48 * math.pi, False), "everything but a circle": (flat, {"and": [top, {"not": [c(20, 10, 6)]}]}, 800 - 36 * math.pi, False), "two circles": (flat, {"and": [top, {"or": [c(10, 10, 5), c(30, 10, 5)]}]}, 50 * math.pi, False),
             "a box cut twice": (flat, {"and": [top, {"box": {"x": [5, 30]}}, {"box": {"y": [3, 14]}}]}, 275, False), "a layer at the top": (flat, {"and": [{"box": {"z": [9, 10]}}, {"box": {"x": [1, 40]}}]}, 780, True), "half a round bar": (bent, {"and": [tube(0), {"box": {"z": [4, 20], "x": [-31, 27]}}]}, None, None)}
    def run(k):
        src, reg, _, _ = cases[k]; pd = tmp / k.replace(" ", "-"); (pd / "cad").mkdir(parents=True); (pd / "cad" / "part.py").write_text(f"from build123d import Box, Cylinder, Pos, Rot\npart = {src}\n", encoding="utf-8"); x0 = 0 if src is flat else -40
        (pd / "setup.json").write_text(json.dumps({"material": STEEL, "mesh": {"size_mm": 3, "auto_passes": 0}, "bcs": [{"region": {"plane": {"axis": "x", "at": x0}}, "dofs": [1, 2, 3]}], "loads": [{"type": "pressure", "region": reg, "p_MPa": 2}], "probes": {}}), encoding="utf-8")
        r = testkit.run("engine.py", pd, "coarse", env={"ENGINE_LOCK": str(pd / "lock"), "RATCHET_EXTERNAL_SOLVER": "off"}, timeout=300); f = pd / "fea" / "coarse" / "level.json"; return r, json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    with ThreadPoolExecutor(3) as ex: R = dict(zip(cases, ex.map(run, cases)))
    for k, (r, lv) in R.items():
        want, note = cases[k][2:]; z = _z(lv); said = [p["msg"] for p in lv.get("plausibility", []) if p["code"] == "load_held"]; area = (lv.get("loads") or [{}])[0].get("area_mm2")
        if want is None: want = 58 * 30 * math.acos(4 / 15); note = bool(said); w = 2 * 58 * 2 * math.sqrt(225 - 16); print("  said:", said)  # along z the pressure acts on the width of the bar there
        else: w = 2 * want
        ok(f"{k}: {want:.5g} mm2, {w:.5g} N, {'said' if note else 'nothing to say'}", r.returncode == 0 and z and area and abs(area / want - 1) < 0.01 and bool(said) == note and (note and cases[k][3] is None or min(abs(abs(v) / w - 1) for v in z) < 0.01), (r.returncode, area, z, w, said, (r.stdout + r.stderr)[-900:]))
    shutil.rmtree(tmp, ignore_errors=True)


def solve():
    """A block of 100 x 20 x 10 mm held at x = -50, with elements of 5 mm, through the engine."""
    tmp = Path(tempfile.mkdtemp(prefix="area-"))
    def run(name, mode, loads, hold=None, size=5):
        pd = tmp / name; (pd / "cad").mkdir(parents=True); (pd / "cad" / "part.py").write_text("from build123d import Box\npart = Box(100, 20, 10)\n", encoding="utf-8")
        S = {"material": STEEL, "mesh": {"size_mm": size, "auto_passes": 0}, "bcs": [{"region": hold or {"plane": {"axis": "x", "at": -50}}, "dofs": [1, 2, 3]}], "loads": loads, "probes": {}}; (pd / "setup.json").write_text(json.dumps(S), encoding="utf-8")
        r = testkit.run("engine.py", pd, mode, env={"ENGINE_LOCK": str(tmp / f"{name}.lock"), "RATCHET_EXTERNAL_SOLVER": "off"}, timeout=300); f = pd / "fea" / mode / "level.json"; return r, json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    r = testkit.run("engine.py", (lambda pd: ((pd / "cad").mkdir(parents=True), (pd / "cad" / "part.py").write_text("from build123d import Box\npart = Box(100, 20, 10)\n", encoding="utf-8"), (pd / "setup.json").write_text("{}"), pd)[-1])(tmp / "f"), "faces")
    T = json.loads((tmp / "f" / "cad" / "faces.json").read_text(encoding="utf-8")); top = next(f["id"] for f in T if f["bbox"][2] > 4.9); low = next(f["id"] for f in T if f["bbox"][5] < -4.9)
    push = lambda reg: [{"type": "distributed", "region": reg, "vector": [0, 0, -500]}]; press = lambda reg: [{"type": "pressure", "region": reg, "p_MPa": 2}]; on = circle(top, [20, 0, 5], 7.5)
    cases = {"live": ("preview", push(on)), "check": ("coarse", push(on)), "round": ("coarse", press(on)), "over": ("coarse", press(box(top, x=[0, 30], y=[-2, 30]))), "small": ("coarse", push(circle(top, [21, 1, 5], 1.2))),
             "small-live": ("preview", push(circle(top, [21, 1, 5], 3)), None, 2), "held": ("coarse", push(circle(top, [30, 0, 5], 7.5)), box(low, x=[-45, -15], y=[-8, 8]))}
    with ThreadPoolExecutor(3) as ex: R = dict(zip(cases, ex.map(lambda k: run(k, *cases[k]), cases)))   # small meshes: three at a time
    for k, name, want in (("live", "a force on a circle, live", 500), ("check", "a force on a circle, check", 500), ("round", "a pressure on a circle", 2 * math.pi * 7.5 ** 2), ("over", "a pressure on a box over the edge", 2 * 30 * 12), ("small-live", "a small circle on a live mesh", 500), ("held", "a support on a box", 500)):
        r, lv = R[k]; z = _z(lv); ok(f"{name}: the support takes {want:.5g} N", r.returncode == 0 and z and min(abs(abs(v) / want - 1) for v in z) < 2e-3, (r.returncode, z, (r.stdout + r.stderr)[-700:]))
    r = R["small"][0]; ok("a circle no element fits into ends the run in plain words", r.returncode == 5 and "covers no whole element of the mesh" in r.stdout + r.stderr, (r.returncode, (r.stdout + r.stderr)[-500:]))
    shutil.rmtree(tmp, ignore_errors=True)
def _middle(xyz, load): F = sum(load.values()); return [sum(v * xyz[n][i] for n, v in load.items() if v) / F for i in (0, 1)]
def _push(xyz, load): return f"{sum(load.values()):.5g} N, their middle at x, y = {', '.join(f'{v:.3f}' for v in _middle(xyz, load))} mm"
def _right(xyz, load, x):  # 500 N down in total, and they act at the middle of the circle
    m = _middle(xyz, load); return abs(sum(load.values()) + 500) < 0.5 and math.hypot(m[0] - x, m[1]) < 0.03
def _deck(pd, tag):
    """What the solver was given: {node: place}, the loaded nodes with their z force, the nodes held."""
    xyz, sets, load, held, kind, name = {}, {}, {}, [], "", ""
    for f in (pd / "mesh" / f"part-{tag}.inp", pd / "fea" / tag / "job.inp"):
        for ln in f.read_text(encoding="utf-8").splitlines() if f.exists() else ():
            if ln.startswith("*"): kind = ln.replace(" ", "").upper(); name = kind.split("NSET=")[-1].split(",")[0] if kind.startswith("*NSET") else ""; continue
            v = [x.strip() for x in ln.split(",") if x.strip()]
            if kind.split(",")[0] == "*NODE" and len(v) == 4: xyz[int(v[0])] = [float(x) for x in v[1:]]
            elif name: sets.setdefault(name, []).extend(map(int, v))
            elif kind.startswith("*CLOAD") and v[1] == "3": load[int(v[0])] = load.get(int(v[0]), 0) + float(v[2])
            elif kind.startswith("*BOUNDARY"): held.append(v[0])
    return xyz, load, {n for h in held for n in ([int(h)] if h.isdigit() else sets.get(h.upper(), []))}


def second():
    """Two blocks of 100 x 20 x 10 mm in one file, one on the other and joined: a circle on the top of the second one takes a load or holds it, and the solver's input has the nodes inside the circle and no others."""
    tmp = Path(tempfile.mkdtemp(prefix="second-")); src = "from build123d import Box, Compound, Pos\npart = Compound(children=[Box(100, 20, 10), Pos(0, 0, 10) * Box(100, 20, 10)])\n"
    def new(name, S): pd = tmp / name; (pd / "cad").mkdir(parents=True); (pd / "cad" / "part.py").write_text(src, encoding="utf-8"); (pd / "setup.json").write_text(json.dumps(S), encoding="utf-8"); return pd
    testkit.run("engine.py", (f := new("f", {})), "faces"); T = json.loads((f / "cad" / "faces.json").read_text(encoding="utf-8")); top = next(x["id"] for x in T if x["bbox"][2] > 14.9)
    on = lambda x: {**circle(top, [x, 0, 15], 7.5), "body": "UP"}; end = {"plane": {"axis": "x", "at": -50}}; z = {"axis": "z", "at": 5}; want = 2 * math.pi * 7.5 ** 2; push = lambda k: {"type": k, "region": on(20), "vector": [0, 0, -500]}
    base = {"part_solid": 1, "material": STEEL, "mating_parts": [{"name": "UP", "solid": 2, "material": STEEL}], "connections": [{"name": "J", "type": "bonded", "a": {"plane": z}, "b": {"plane": z, "body": "UP"}}], "mesh": {"size_mm": 5, "auto_passes": 0}, "probes": {}}
    cases = {"a force": ("coarse", end, push("force"), 500), "a spread force": ("coarse", end, push("distributed"), 500), "a spread force, live": ("preview", end, push("distributed"), 500), "a pressure": ("coarse", end, {"type": "pressure", "region": on(20), "p_MPa": 2}, want), "a support": ("coarse", on(-30), push("distributed"), 500)}
    def run(k):
        mode, hold, load, _ = cases[k]; pd = new(k.replace(" ", "-").replace(",", ""), {**base, "bcs": [{"region": hold, "dofs": [1, 2, 3]}], "loads": [load]}); r = testkit.run("engine.py", pd, mode, env={"ENGINE_LOCK": str(pd / "lock"), "RATCHET_EXTERNAL_SOLVER": "off"}, timeout=300); f = pd / "fea" / mode / "level.json"
        return r, json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}, _deck(pd, mode)
    with ThreadPoolExecutor(3) as ex: R = dict(zip(cases, ex.map(run, cases)))
    inside = lambda xyz, N, x, more=0: bool(N) and all(abs(xyz[n][2] - 15) < 1e-6 and math.hypot(xyz[n][0] - x, xyz[n][1]) <= 7.5 + more + 1e-6 for n in N)
    for k, (r, lv, (xyz, load, held)) in R.items():
        w = cases[k][3]; z_ = _z(lv); ok(f"{k} on a circle of the second part: the support takes {w:.5g} N", r.returncode == 0 and z_ and min(abs(abs(v) / w - 1) for v in z_) < 2e-3, (r.returncode, z_, (r.stdout + r.stderr)[-700:]))
        N = {n for n, v in load.items() if v}
        if k != "a pressure": ok(f"{k}: the solver gets {len(N)} loaded nodes, {_push(xyz, load)}", inside(xyz, N, 20, 5) and _right(xyz, load, 20), (len(xyz), [xyz.get(n) for n in N][:20]))
        if k == "a support": ok(f"{k}: the solver holds {len(held)} nodes, all inside the circle", inside(xyz, held, -30), (len(held), [xyz.get(n) for n in held][:20]))
    small = {**circle(top, [21, 1, 15], 1.2), "body": "UP"}; pd = new("small", {**base, "bcs": [{"region": end, "dofs": [1, 2, 3]}], "loads": [{"type": "distributed", "region": small, "vector": [0, 0, -500]}]}); r = testkit.run("engine.py", pd, "coarse", env={"ENGINE_LOCK": str(pd / "lock"), "RATCHET_EXTERNAL_SOLVER": "off"}, timeout=300)
    ok("a circle no element fits into ends the run in plain words", r.returncode == 5 and "covers no whole element of the mesh" in r.stdout + r.stderr, (r.returncode, (r.stdout + r.stderr)[-500:])); ok("a circle on the second part has words", record.rlabel(on(20)) == f"Circle on Face {top} of UP" and changes.place(on(20), {}) == f"a circle of 15 mm on Face {top} of UP", (record.rlabel(on(20)), changes.place(on(20), {})))
    S = {"loads": [{"region": on(20)}], "mating_parts": base["mating_parts"]}; go = [{**x, "bbox": [a + d for a, d in zip(x["bbox"], [9, 0, 0] * 2)], **({"axis_point": x["axis_point"]} if "axis_point" in x else {})} for x in T]; L = areas.places(S, {"areas": areas.stamps(S, {}, T)}, go)
    ok("when the second part moves, the circle goes along and stays on that part", len(L) == 1 and L[0]["now"] == {**circle(top, [29, 0, 15], 7.5), "body": "UP"} and areas.moved(S, L)["loads"][0]["region"] == L[0]["now"], L); shutil.rmtree(tmp, ignore_errors=True)


def carry():
    """Where an area goes when its face changes, on a face table of one plate with a hole. No solver."""
    def rows(x0=-50, x1=50, y0=-10, y1=10, z=5, hole=(20, 0), normal=(0, 0, 1)): return [{"id": 6, "type": "Plane", "normal": list(normal), "bbox": [x0, y0, z, x1, y1, z]}, *([{"id": 7, "type": "Cylinder", "axis_dir": [0, 0, -1.0], "axis_point": [*hole, 99], "bbox": [hole[0] - 3, hole[1] - 3, -5, hole[0] + 3, hole[1] + 3, z]}] if hole else [])]
    def go(spec, new, was=None):
        S = {"loads": [{"region": spec}]}; L = areas.places(S, {"areas": areas.stamps(S, {}, was or rows())}, new); return (L[0]["now"] or L[0]["why"]) if L else "stays"
    C, B = lambda x, y: circle(6, [x, y, 5], 4), lambda *x: box(6, x=list(x), y=[-10, 10])
    for name, got, want in (("the whole face moves: the circle goes along", go(C(-20, 3), rows(-10, 90, hole=(60, 0))), C(20, 3)), ("only the depth changes: it stays", go(C(-20, 3), rows(z=9)), "stays"),
            ("around a hole that moves: it follows the hole", go(C(20, 0), rows(hole=(27, 2))), C(27, 2)), ("the hole is gone", go(C(20, 0), rows(hole=None)), "the hole it lies around is another one now"),
            ("one edge moves, off the middle: nobody can tell", go(C(-20, 0), rows(x1=80)), "one edge of the face moved and the other did not"), ("in the middle of the face it stays in the middle", go(C(0, 0), rows(x1=80)), C(15, 0)),
            ("a box at the edge that moves stays at that edge", go(B(30, 50), rows(x1=80)), B(60, 80)), ("at the other edge it stays", go(B(-50, -30), rows(x1=80)), "stays"), ("a box from edge to edge grows with the face", go(B(-50, 50), rows(x1=80)), B(-50, 80)),
            ("the face turned", go(C(-20, 3), rows(normal=(0, 0.1, 0.995))), "the face has turned")): ok(name, got == want, got)
    S = {"loads": [{"region": "R"}], "regions": {"R": C(-20, 3)}}; one = areas.stamps(S, {}, rows()); two = areas.stamps(S, {"areas": one}, rows(0, 100)); ok("two changes in a row count from where it was placed", one == two and areas.moved(S, areas.places(S, {"areas": two}, rows(-40, 60)))["regions"]["R"] == C(-10, 3), (one, two))
    ok("one placed in the same step as the new shape lies where it says", areas.stamps(S, {"areas": {areas.key(C(-20, 3)): "new"}}, rows()) == {} and areas.stamps(S, {"areas": {areas.key(C(-20, 3)): "new"}}, None) == {})


def moves():
    """A block whose place and length are dimensions, through the engine and the History: the load goes with its face, or the run is refused in plain words."""
    import events, studio
    tmp = Path(tempfile.mkdtemp(prefix="moves-")); pd = tmp / "p"; (pd / "cad").mkdir(parents=True); dim = lambda **k: (pd / "cad" / "params.json").write_text(json.dumps({"at": 0, "long": 100, **k}), encoding="utf-8")
    (pd / "cad" / "part.py").write_text("import json\nfrom build123d import Box, Pos\np = json.load(open('params.json'))\npart = Pos(p['at'] + p['long'] / 2, 0, 0) * Box(p['long'], 20, 10)\n", encoding="utf-8"); dim(); (pd / "setup.json").write_text("{}")
    def run(mode="coarse"):
        r = testkit.run("engine.py", pd, mode, env={"ENGINE_LOCK": str(tmp / "lock"), "RATCHET_EXTERNAL_SOLVER": "off"}, timeout=300); f = pd / "fea" / mode / "level.json"; return r.returncode, r.stdout + r.stderr, _z(json.loads(f.read_text(encoding="utf-8"))) if f.exists() and not r.returncode else []
    rj = lambda f: json.loads(f.read_text(encoding="utf-8")) if f.exists() else None; con = type("Con", (), {"rj": staticmethod(rj)}); run("faces"); top = next(f["id"] for f in rj(pd / "cad" / "faces.json") if f["bbox"][2] > 4.9); end = next(f["id"] for f in rj(pd / "cad" / "faces.json") if f["bbox"][3] < 0.1)
    on = circle(top, [70, 0, 5], 7.5); S = {"material": STEEL, "mesh": {"size_mm": 5, "auto_passes": 0}, "bcs": [{"region": {"faces": [end]}, "dofs": [1, 2, 3]}], "loads": [{"type": "pressure", "region": on, "p_MPa": 2}], "probes": {}}; want = 2 * math.pi * 7.5 ** 2
    good = lambda r: r[0] == 0 and r[2] and min(abs(abs(v) / want - 1) for v in r[2]) < 2e-3
    events.change(pd, "user", setup=S); a = run(); ok("the test: the load as it was placed", good(a), a[1][-500:])
    events.change(pd, "user", params={"at": 90, "long": 100}); b = run(); ok("the block moves by 90 mm and the circle with it", good(b) and "moved with the face" in b[1], (b[0], b[2], b[1][-500:]))
    ok("the setup keeps its numbers, and the page hears where the circle is", rj(pd / "setup.json")["loads"][0]["region"] == on and [x["now"] for x in areas.of(pd)] == [circle(top, [160, 0, 5], 7.5)], areas.of(pd))
    events.undo(pd); c = run(); ok("undo: it is back where it was", good(c) and areas.of(pd) == [], (c[0], areas.of(pd), c[1][-400:]))
    events.change(pd, "user", params={"at": 0, "long": 130}); d = run(); L = studio.lost_faces(con, pd)
    ok("only one edge moved: the run is refused in plain words", d[0] == 5 and "cannot follow the new shape: one edge of the face moved" in d[1], (d[0], d[1][-500:])); ok("the row says so", [(x["id"], x["key"], x["faces"]) for x in L] == [("load/0", "scope", [top])], L)
    S["loads"][0]["region"] = {"and": on["and"][::-1]}; events.change(pd, "user", setup=S); e = run(); ok("left where it is: solved, nothing is lost", good(e) and studio.lost_faces(con, pd) == [] == areas.of(pd), (e[0], areas.of(pd), e[1][-400:]))
    events.undo(pd); ok("undo: the question is back", len(studio.lost_faces(con, pd)) == 1, areas.of(pd))
    # a part nobody inspected has no face table: the first solve makes it, so the next shape has something to follow
    S["loads"][0]["region"] = on; events.change(pd, "user", setup=S, params={"at": 0, "long": 100}); [(pd / "cad" / n).unlink() for n in ("faces.json", "facemap.json")]; f = run()
    events.change(pd, "user", params={"at": 90, "long": 100}); g = run(); ok("never inspected: the circle goes along too", good(f) and good(g) and [x["now"] for x in areas.of(pd)] == [circle(top, [160, 0, 5], 7.5)], (f[0], g[0], areas.of(pd), g[1][-400:])); shutil.rmtree(tmp, ignore_errors=True)


def _z(lv):  # the z forces of the supports in a level.json
    out = []
    def walk(x, k=""):
        if isinstance(x, dict): [walk(v, q) for q, v in x.items()]
        elif isinstance(x, list) and len(x) == 3 and "react" in k.lower() and all(isinstance(v, (int, float)) for v in x): out.append(x[2])
        elif isinstance(x, list): [walk(v, k) for v in x]
    walk(lv); return out


if __name__ == "__main__":
    for n in sys.argv[1:] or ("page", "layer", "exact", "cut", "solve", "second", "tube", "carry", "moves"): print("--", n, flush=True); globals()[n]()
    print("FAILED: " + ", ".join(FAIL) if FAIL else "ALL PASS"); sys.exit(bool(FAIL))
