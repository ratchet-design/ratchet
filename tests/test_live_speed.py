"""The short cuts of a live drag give what the long way gave: the face table read from the shape in memory against Gmsh's of the STEP file, the sharpest inside corner and the coupling
equations against the plain loops they replaced (kept here), a mesh file's nodes per face, and a drag handed to a mesher as a BREP file, also to one that reads STEP files only.
Run from the repository folder: pixi run python tests/test_live_speed.py"""
import json, os, shutil, sys, tempfile, types
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="live-speed-test-")); PARTS = TMP / "parts"; PARTS.mkdir()
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), RATCHET_HOME=str(TMP), ENGINE_LOCK=str(TMP / "engine.lock"), RATCHET_EXTERNAL_SOLVER="off", RATCHET_EXTERNAL_MESHER="off"); os.environ.pop("ENGINE_LOCK_HELD", None)
for k in ("RATCHET_PREVIEW_NODES", "RATCHET_PREVIEW_MM", "RATCHET_PREVIEW_REFINE"): os.environ.pop(k, None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import numpy as np
import gmsh
import arrays, connections, live, meshers, solvers, viz, zones
from build123d import Align, Axis, Box, Compound, Cone, Cylinder, Line, Pos, Rot, Sphere, Spline, export_step, extrude, fillet, make_face

FAIL = []
def ok(name, cond, got=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f": {str(got)[:900]}"), flush=True)
    if not cond: FAIL.append(name)


# ---------------------------------------------------------------- the face table
def engine():  # engine.py as the live worker loads it, without a run
    m = types.ModuleType("engine_live"); m.__dict__.update(__file__=str(HERE / "engine.py"), WARM={"lib": True}); argv = sys.argv; sys.argv = ["engine.py", str(TMP), "preview"]; sys.modules["engine_live"] = m
    try: exec(compile((HERE / "engine.py").read_text(encoding="utf-8"), str(HERE / "engine.py"), "exec"), m.__dict__)
    finally: sys.argv = argv
    return m


def by_gmsh(f):
    g = viz.load_step(str(f), (), False)
    try: return ENG.face_rows(g)
    finally: g.finalize()


def differ(a, b, tol):  # what two face tables do not have in common
    if [(f["id"], f["type"], sorted(f)) for f in a] != [(f["id"], f["type"], sorted(f)) for f in b]: return "ids, types or fields", a[:2], b[:2]
    return [(f["id"], k, f[k], g[k]) for f, g in zip(a, b) for k in f if k not in ("id", "type") and f[k] != g[k] and not (f[k] is not None and g[k] is not None and np.allclose(f[k], g[k], rtol=0, atol=tol))]


ENG = engine(); plate = Box(40, 30, 10) - Pos(8, 3, 0) * Cylinder(5, 20)
spline = Spline((0, 0), (10, 6), (20, -2), (30, 5)); wave = extrude(make_face([spline, Line((30, 5), (30, -15)), Line((30, -15), (0, -15)), Line((0, -15), (0, 0))]), 8)
for n, p in (("plate with a hole", plate), ("the plate turned", Pos(3, 4, 5) * Rot(20, 30, 40) * plate), ("rounded block", fillet(Box(40, 30, 10).edges().filter_by(Axis.Z), 4)), ("half ring", (Cylinder(10, 20) - Cylinder(6, 20)) & Pos(0, 10, 0) * Box(40, 20, 40)), ("cone and ball", Cone(12, 5, 20) + Pos(0, 0, 15) * Sphere(8))):
    export_step(p, str(TMP / "t.step")); b = live.brep_bytes(p); want = by_gmsh(TMP / "t.step"); got = ENG.face_rows_ocp(p.wrapped)
    ok(f"{n}: the face table from memory is the one of the STEP file", got is not None and not differ(want, got, 2e-6), got and differ(want, got, 2e-6))
    if b is not None: (TMP / "t.brep").write_bytes(b); d = differ(want, by_gmsh(TMP / "t.brep"), 2e-6); ok(f"{n}: so is the one Gmsh reads from the BREP file", not d, d)
    else: ok(f"{n}: has a BREP file", False)
ring = fillet(Cylinder(12, 20).edges(), 3); export_step(ring, str(TMP / "t.step")); (TMP / "t.brep").write_bytes(live.brep_bytes(ring)); d = differ(by_gmsh(TMP / "t.step"), by_gmsh(TMP / "t.brep"), 2e-6)
ok("a rounding along a round edge: Gmsh reads its BREP file, the same table", ENG.face_rows_ocp(ring.wrapped) is None and not d, d)
ok("a free-form face and two solids stay on the STEP file", live.brep_bytes(wave) is None and ENG.face_rows_ocp(wave.wrapped) is None and live.brep_bytes(Compound(children=[Box(5, 5, 5), Pos(20, 0, 0) * Box(5, 5, 5)])) is None)


# ---------------------------------------------------------------- the sharpest inside corner
MID = zones.MID
def old_inside(X, R, bf, fid, i, least=20.0, rounds=None):
    ek, k_, T = bf[:3]; F = R[ek][np.arange(len(ek))[:, None], np.array(((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)))[k_]]; mine = np.nonzero((F == i).any(1))[0]
    if not len(mine): return None
    near = np.nonzero(np.isin(F, F[mine]).sum(1) >= 2)[0]; own, by, off = set(mine.tolist()), {}, {}
    for t in near.tolist():
        e = R[ek[t]]; c = [int(np.nonzero(e == n)[0][0]) for n in F[t]]; o = X[e[6 - sum(c)]]; mid = lambda a, b: X[e[MID[min(a, b), max(a, b)]]]
        for a, b, w in ((c[0], c[1], c[2]), (c[1], c[2], c[0]), (c[2], c[0], c[1])):
            u = X[e[b]] - X[e[a]]; lu = np.linalg.norm(u)
            if not lu > 0: continue  # two corners on one point: no edge, no direction
            u = u / lu; d = 2 * (mid(b, w) + mid(w, a) - mid(a, b)) - X[e[w]] - (X[e[a]] + X[e[b]]) / 2; d = d - (d @ u) * u; L = np.linalg.norm(d)  # d: along the face, away from this edge, at its middle
            if rounds and L > 0 and (q := rounds.get(fid.get(tuple(sorted(int(x) for x in T[t]))))):
                h = X[e[w]] - (X[e[a]] + X[e[b]]) / 2; h = h - (h @ u) * u; g = h - (h @ q[1]) * q[1]
                if h @ d > 0.9999 * L * np.linalg.norm(h): off[t, min(e[a], e[b]), max(e[a], e[b])] = float(np.degrees(np.arcsin(min(np.linalg.norm(g) / (2 * q[0]), 1))))
            if L > 0: n = np.cross(u, d); by.setdefault((min(e[a], e[b]), max(e[a], e[b])), []).append((t, d / L, n / L * (-1 if n @ (o - X[e[a]]) > 0 else 1)))
    best = 0.0
    for k, p in by.items():
        if len(p) != 2 or not own & {p[0][0], p[1][0]}: continue
        (s, d, n), (t, g, _) = p; f = [fid.get(tuple(sorted(int(x) for x in T[q])), -1) for q in (s, t)]
        if g @ n > 0 and not f[0] == f[1] != -1: best = max(best, float(np.degrees(np.arccos(np.clip(-(d @ g), -1, 1)))) - off.get((s, *k), 0) - off.get((t, *k), 0))  # inside one CAD face there is no corner
    return round(180 - best, 1) if best > least else None

def old_near(X, R, bf, fid, i, rounds=None):
    if a := old_inside(X, R, bf, fid, i, rounds=rounds): return a, i
    near = np.unique(R[(R == i).any(1)]); ek, k_, T = bf[:3]; m = np.isin(R[ek], near).any(1); b = (ek[m], k_[m], T[m])  # the faces around, so each look is short
    return max(((a, int(j)) for j in near.tolist() if (a := old_inside(X, R, b, fid, j, rounds=rounds))), default=(None, i), key=lambda q: -q[0])


def solid(shape, size):  # its Gmsh mesh as zones wants it: positions, elements, boundary faces, their CAD faces, and the radius and axis of the cylinders
    export_step(shape, str(TMP / "t.step")); gmsh.initialize(["-nopopup"], interruptible=False); o = gmsh.option.setNumber; o("General.Terminal", 0); o("Mesh.MeshSizeMax", size); o("Mesh.MeshSizeFromCurvature", 8)
    gmsh.model.occ.importShapes(str(TMP / "t.step")); gmsh.model.occ.synchronize(); gmsh.model.mesh.generate(3); gmsh.model.mesh.setOrder(2); ids, X, _ = gmsh.model.mesh.getNodes(); ids = ids.astype(np.int64); q = np.argsort(ids); ids, X = ids[q], X.reshape(-1, 3)[q]
    R = np.searchsorted(ids, gmsh.model.mesh.getElementsByType(11)[1].reshape(-1, 10).astype(np.int64)[:, meshers.CCX_ORDER]); fid = {}
    for _, f in gmsh.model.getEntities(2): fid.update({tuple(sorted(t)): f for t in np.searchsorted(ids, gmsh.model.mesh.getElementsByType(9, f)[1].reshape(-1, 6)[:, :3].astype(np.int64)).tolist()})
    rows = ENG.face_rows(gmsh); gmsh.finalize(); bf = [(e, k, c) for e, r in enumerate(R.tolist()) for k, f in enumerate(ENG.FACES) if tuple(sorted(c := [r[i] for i in f])) in fid]
    return X, R, tuple(np.array([b[j] for b in bf]) for j in range(3)), fid, {f["id"]: (f["radius"], np.array(f["axis_dir"])) for f in rows if f["type"] == "Cylinder"}


A0 = (Align.MIN,) * 3; ell = Box(60, 20, 8, align=A0) + Box(8, 20, 50, align=A0)
for n, p, size, sharp in (("sharp L", ell, 7, True), ("L with a 3 mm rounding", fillet(ell.edges().filter_by(lambda e: abs(e.center().X - 8) < 1e-3 and abs(e.center().Z - 8) < 1e-3), 3), 8, False)):
    X, R, bf, fid, rounds = solid(p, size); edge = [i for i, x in enumerate(X) if abs(x[0] - 8) < 4 and abs(x[2] - 8) < 4]; ask = edge[:60] + np.random.default_rng(1).choice(len(X), 60, replace=False).tolist(); off, hit = [], 0
    for r in (None, rounds):
        for i in ask:
            a = old_inside(X, R, bf, fid, i, rounds=r), old_near(X, R, bf, fid, i, rounds=r); b = zones.inside_corner(X, R, bf, fid, i, rounds=r), zones.corner_near(X, R, bf, arrays.Faces.made(fid), i, rounds=r); hit += a[1][0] is not None
            if a != b: off.append((i, a, b))
    ok(f"{n}: the same corner and the same node at {2 * len(ask)} places", not off and (hit > 0) == sharp and hit < 2 * len(ask), (hit, off[:4]))


# ---------------------------------------------------------------- the coupling equations
def old_equation(self, tm, ref=(), label=""):  # tm: terms in x, y, z. ref terms (e.g. a reference node dof) come first and become dependent; else the biggest free term does
    tm = self.local(tm); top = list(ref)
    if not top:
        ok = [t for t in sorted(tm, key=lambda t: -abs(t[2])) if (t[0], t[1]) not in self.blocked and (t[0], t[1]) not in self.dep]
        if not ok: raise ValueError(f"no free dependent dof for coupling equation{f' ({label})' if label else ''} (every node already has an SPC or tie/other constraint)")
        # the dependent term must stay non-zero after ccx substitutes the dependent dofs of the earlier equations into this one: pick on the
        # reduced coefficients, not the raw ones (two nodes with the same lever arm cancel exactly, ccx then loops for ever).
        red = {}
        for n_, d_, c_ in tm: red[(n_, d_)] = red.get((n_, d_), 0.0) + c_
        for dk, row in self.eqs:
            f = red.pop(dk, 0.0)
            if f:
                for k_, c_ in row.items(): red[k_] = red.get(k_, 0.0) - f * c_
        rmax = max(abs(red.get((t[0], t[1]), 0.0)) for t in ok)
        scale = max(abs(t[2]) for t in tm)
        if not rmax > 1e-12 * scale:  # the earlier equations already fix every free term: a dependent term of 0 is a zero pivot in ccx
            if max((abs(v_) for v_ in red.values()), default=0.0) <= 1e-9 * scale: return  # the same equation again (implied by the earlier ones): nothing to write
            raise ValueError(f"coupling equation{f' ({label})' if label else ''} contradicts the earlier ones on dofs that are already held")
        snd = [t for t in ok if abs(red.get((t[0], t[1]), 0.0)) >= max(1e-3 * abs(t[2]), 1e-6 * rmax)] or [t for t in ok if abs(red.get((t[0], t[1]), 0.0)) >= rmax]
        ok = snd
        pick = ok[0]
        if len(tm) >= 300:  # big equation: ccx assembly time grows with (dependent dofs in one element)^2 x terms^2, so each big equation gets its own node, in elements no other one uses
            if self.ecnt is None: self.ecnt = Counter(self.conn.ravel().tolist())
            far = [t for t in ok if abs(t[2]) >= 0.9 * abs(ok[0][2]) and t[0] not in self.near]
            if far: pick = min(far, key=lambda t: self.ecnt[t[0]])  # fewest elements; ties keep the larger coefficient
            self.near |= set(self.conn[np.any(self.conn == pick[0], axis=1)].ravel().tolist())
        top = [pick]; tm.remove(pick)
        pk = (pick[0], pick[1]); piv = red.get(pk, 0.0)
        if piv: self.eqs.append((pk, {k_: v_ / piv for k_, v_ in red.items() if v_ and k_ != pk}))
    self.dep.add((top[0][0], top[0][1])); tm = top + tm; self.eqsq += len(tm) ** 2  # an n-term equation fills an n x n dense block in the solver matrix
    self.gnd |= {n for n, d, _ in tm if (n, d) in self.held}
    self.lines += ["*EQUATION", str(len(tm))] + [", ".join(f"{n}, {d}, {c:.9g}" for n, d, c in tm[i:i+4]) for i in range(0, len(tm), 4)]


def conns(X, conn, Q):
    used = np.arange(1, len(X) + 1); row = lambda n: np.asarray(n) - 1; new, old = (connections.Conn(used, X, conn, row) for _ in range(2)); new.Q = old.Q = Q; old.eqs = []; return new, old


gx = np.stack(np.meshgrid(np.arange(12.0), np.arange(12.0), np.arange(6.0), indexing="ij"), -1).reshape(-1, 3); rng = np.random.default_rng(3); X = gx + rng.uniform(-0.2, 0.2, gx.shape); conn = np.array([rng.choice(np.arange(max(1, c - 40), min(len(X), c + 40)), 10, replace=False) for c in range(2, len(X), 3)])
turn = np.tile(np.eye(3), (len(X), 1, 1)); a = np.arctan2(X[:, 1], X[:, 0])[:200]; turn[:200] = np.stack([np.cos(a), np.sin(a), 0 * a, -np.sin(a), np.cos(a), 0 * a, 0 * a, 0 * a, 0 * a + 1], 1).reshape(-1, 3, 3)
for n, Q in (("plain", None), ("with turned nodes", turn)):
    new, old = conns(X, conn, Q); said = [], []
    for c in (new, old): c.blocked = {(i, 1) for i in range(1, 40)}; c.held = {(i, 1) for i in range(1, 40)}
    sets = [np.arange(1, 190), np.arange(120, 300), np.arange(400, 420), np.arange(120, 300)]  # the second shares nodes with the first, the last is the second again
    for ids in sets:
        w = rng.uniform(0.5, 1.5, len(ids)) if len(ids) != 180 else np.ones(180); w = w / w.sum(); at = X[ids - 1].mean(0) + [0, 0, 5.0]
        for dof in (1, 2, 3, 4, 5, 6):
            for c, f, s in ((new, connections.Conn.equation, said[0]), (old, old_equation, said[1])):
                try: f(c, c.terms(ids, w, at, dof), label="x"); s.append("")
                except ValueError as ex: s.append(str(ex))
    ok(f"coupling equations {n}: the same lines, the same dependent directions", new.lines == old.lines and new.dep == old.dep and new.gnd == old.gnd and new.near == old.near and new.eqsq == old.eqsq and said[0] == said[1] and len(new.lines) > 500, (len(new.lines), len(old.lines), [q for q in zip(new.lines, old.lines) if q[0] != q[1]][:2], new.dep ^ old.dep, said))
c = conns(X, conn, None)[0]; c.blocked = {(1, 1)}
try: c.equation([(1, 1, 1.0)], label="x"); why = ""
except ValueError as ex: why = str(ex)
ok("a coupling equation that has only held directions is refused", "no free dependent dof" in why, why)


# ---------------------------------------------------------------- a drag through the live worker
STEEL = {"name": "test steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "Sut_MPa": 500, "density_t_mm3": 7.85e-9}
SRC = '''import json
P = {"H": 10, **json.load(open("params.json"))}
from build123d import *
A = (Align.MIN, Align.MIN, Align.MIN)
part = Box(100, 20, P["H"], align=A) - Pos(40, 10, 0) * Cylinder(4, 60)
'''
SETUP = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 4}, "regions": {"X0": {"plane": {"axis": "x", "at": 0}}, "END": {"plane": {"axis": "x", "at": 100}}}, "bcs": [{"region": "X0", "dofs": [1, 2, 3]}],
         "loads": [{"type": "force", "region": "END", "vector": [0, 0, -300]}], "probes": {"u": {"region": "END", "field": "U", "comp": "uz", "reduce": "mean"}, "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.2}}


def new_part(n):
    pd = PARTS / n
    for d in ("cad", "inputs", ".mcp"): (pd / d).mkdir(parents=True)
    (pd / "brief.json").write_text(json.dumps({"part": n, "title": n, "objective": "analysis"})); (pd / "cad/part.py").write_text(SRC, encoding="utf-8"); (pd / "cad/params.json").write_text("{}"); (pd / "setup.json").write_text(json.dumps(SETUP)); return pd


def by(r): return ((r.get("level") or {}).get("mesher") or {}).get("ran")


live.load()
for mode in ("gmsh", "step only"):  # the stand-in of test_meshers.py: a mesher that takes both kinds of file, and one that refuses a BREP file
    (TMP / "m.json").write_text(json.dumps({"format": 1, "name": f"Stand-in {mode}", "version": "0.1", "program": sys.executable, "args": [str(HERE / "tests/test_meshers.py"), "as-mesher", mode]})); os.environ["RATCHET_EXTERNAL_MESHER"] = str(TMP / "m.json"); meshers.stop()
    pd = new_part(mode.replace(" ", "-")); go = lambda **k: live.update({"part": str(pd), "viz": False, **k}, lambda m: None); cad = pd / ".mcp/live/cad"; r = go(refine=False); ok(f"mesher ({mode}): the part opens", r["rc"] == 0 and by(r) == "external", (r["error"], r["log"][-4:]))
    a = go(drag=True, params={"H": 12}); fa = {f.name for f in cad.iterdir()}; b = go(drag=True, params={"H": 13}); fb = {f.name for f in cad.iterdir()}
    ok(f"mesher ({mode}): both drags solve on it", a["rc"] == b["rc"] == 0 and by(a) == by(b) == "external", (a["error"], b["error"], by(a), by(b), b["log"][-6:]))
    want = [{viz.LIVE_BREP}, {viz.LIVE_BREP}] if mode == "gmsh" else [{viz.LIVE_BREP, "part.step"}, {"part.step"}]
    ok(f"mesher ({mode}): " + ("a drag writes no STEP file" if mode == "gmsh" else "the refused BREP file is followed by a STEP file, and the next drag starts with one"), [f & {viz.LIVE_BREP, "part.step"} for f in (fa, fb)] == want, (fa, fb))
    r = go(params={"H": 13}, refine=True); lv = r["level"] or {}
    ok(f"mesher ({mode}): the release reads the drag's stresses again and writes the STEP file", r["rc"] == 0 and any("nothing to solve" in x and "[preview]" in x for x in r["log"]) and lv.get("probes") == b["level"]["probes"] and (pd / "cad/part.step").exists() and not (pd / "cad" / viz.LIVE_BREP).exists(), (r["error"], r["log"][-6:]))
meshers.stop(); solvers.stop(); shutil.rmtree(TMP, ignore_errors=True)
print("\nall passed" if not FAIL else f"\n{len(FAIL)} FAILED: " + "; ".join(FAIL)); sys.stdout.flush(); sys.exit(bool(FAIL))
