"""A place on an added part means the same as the same place on the first part. The same body stands in the model three times: as the part (P), as another solid of its
file (S, whose faces have numbers) and out of a file of its own (O, whose faces are saved as the planes and cylinders a click writes). Everything that takes a place is
put on all three, and has to give the same force, moment, area, temperature or stress, or to be refused in words.
Usage (from the app folder): pixi run python tests/test_added_part.py [loads supports joints heat reads beside]   Exit 1 on any failure."""
import json, math, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import testkit

STEEL = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9, "conductivity_W_mK": 50}
C3 = "align=(Align.CENTER, Align.CENTER, Align.MIN)"; C0 = "align=(Align.MIN, Align.MIN, Align.MIN)"
BLOCK = f"(Pos(0, {{y}}, 0) * Box(40, 20, 10, {C0}) - Pos(28, {{y}} + 10, 0) * Cylinder(4, 10, {C3}))"
PLATE = f"(Pos(0, 0, {{z}}) * Box(40, 40, 8, {C0}) - Pos(20, 20, {{z}}) * Cylinder(4.5, 8, {C3}))"
OFF = {"P": 0, "S": 40, "O": 80}; NAME = {"P": "PART", "S": "SOLID_2", "O": "OTHER"}
JOINTS = {"bolt_faces": ["bolt, faces"], "bolt_thread": ["bolt, thread in the hole"], "bolt_hole": ["bolt, both ends in the hole"], "bonded_pin": ["bonded", "pin"]}
CASES = ["loads", "supports", *JOINTS, "heat", "reads", "beside"]
bad, seen = [], 0


def ok(what, good, got=""):
    global seen
    seen += 1; bad.extend([] if good else [what]); print(f"  {'PASS' if good else 'FAIL'} {what}{'' if good else f': {got}'}", flush=True)


def base(root, name, first, second, other):  # the CAD of a model, built once: the part, a second solid in its file or None, a file of its own or None
    pd = Path(root) / name; (pd / "cad").mkdir(parents=True); (pd / "inputs").mkdir()
    if other: subprocess.run([sys.executable, "-c", f"from build123d import *\nexport_step({other}, {str(pd / 'inputs' / 'other.step')!r})"], check=True, capture_output=True)
    (pd / "cad" / "part.py").write_text(f"from build123d import *\npart = {f'Compound([{first}, {second}])' if second else first}\n")
    (pd / "setup.json").write_text(json.dumps({"analysis": "static", "material": STEEL, "mesh": {"size_mm": 4}, "bcs": [], "loads": []}))
    r = testkit.run("engine.py", pd, "faces", env={"ENGINE_LOCK": str(pd) + ".lock"}); assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    return pd, json.loads((pd / "cad" / "faces.json").read_text(encoding="utf-8"))


def face(F, c, kind="Plane", second=False):  # the number of the face with this middle; where two parts touch, the one of the first or of the second solid (its numbers come later)
    f = min((f for f in sorted(F, key=lambda f: f["id"], reverse=second) if f["type"] == kind), key=lambda f: math.dist(f["centroid"], c)); assert math.dist(f["centroid"], c) < 1.5, (c, f); return f["id"]


def run(pd, name, su):
    d = pd.parent / f"{pd.name}-{name}"; shutil.copytree(pd, d); (d / "setup.json").write_text(json.dumps(su))
    r = testkit.run("engine.py", d, "coarse", env={"ENGINE_LOCK": str(d) + ".lock"}); f = d / "fea" / "coarse" / "level.json"
    return json.loads(f.read_text(encoding="utf-8")) if r.returncode == 0 and f.is_file() else {"refused": (r.stdout.strip().splitlines() or [""])[-1][:300], "code": r.returncode}


def runs(pd, table):
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex: return dict(zip(table, ex.map(lambda n: run(pd, n, table[n]), table)))


def places(F):  # {place: {body: [the ways to say it: by the number of its face where it has one, and as planes and cylinders]}}
    out = {}
    for b, y in OFF.items():
        on = {} if b == "P" else {"body": NAME[b]}; num = lambda c, k="Plane": face(F, c, k) if b != "O" else None
        flat = lambda n, ax, at, box: [*([{"faces": [n], **on}] if n else []), {"and": [{"plane": {"axis": ax, "at": at}}, {"box": box}], **on}]
        ys, mid = [y, y + 20], y + 10; ring = {"cylinder": {"center": [10, mid, 10], "axis": "z", "radius": 5, "inside": True}}; box = {"box": {"x": [5, 16], "y": [mid - 5, mid + 5]}}; low = {"cylinder": {**ring["cylinder"], "center": [10, mid, 0]}}
        n = num; top, bottom = n([18.7, mid, 10]), n([18.7, mid, 0]); z = lambda at: {"plane": {"axis": "z", "at": at}}; whole = {"box": {"x": [0, 40], "y": ys}}
        part = lambda f, at, cut: [*([{"and": [{"faces": [f]}, cut], **on}] if f else []), {"and": [z(at), cut], **on}, {"and": [z(at), whole, cut], **on}]
        for k, v in {"start": flat(n([0, mid, 5]), "x", 0, {"y": ys, "z": [0, 10]}), "end": flat(n([40, mid, 5]), "x", 40, {"y": ys, "z": [0, 10]}), "top": flat(top, "z", 10, whole["box"]), "bottom": flat(bottom, "z", 0, whole["box"]),
                     "hole": [*([{"faces": [num([28, mid, 5], "Cylinder")], **on}] if b != "O" else []), {"and": [{"cylinder": {"center": [28, mid, 5], "axis": "z", "radius": 4}}, {"box": {"z": [0, 10]}}], **on}],
                     "circle": part(top, 10, ring), "box": part(top, 10, box), "low circle": part(bottom, 0, low)}.items(): out.setdefault(k, {})[b] = v
    return out


def three(R, **k):  # the setup with the three bodies, each held at its start
    return {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 3, "curvature_pts": 0}, "part_solid": 1,
            "mating_parts": [{"name": "SOLID_2", "solid": 2, "material": STEEL}, {"name": "OTHER", "step": "inputs/other.step", "material": STEEL}],
            "bcs": [{"name": b, "region": R["start"][b][0], "dofs": [1, 2, 3]} for b in OFF], **k}


def same(what, got, want, tol):  # vectors or numbers, tol as an absolute size
    g, w = ([x] if isinstance(x, (int, float)) else list(x or []) for x in (got, want)); ok(what, len(g) == len(w) and all(abs(a - b) <= tol for a, b in zip(g, w)), f"{got} instead of {want}")


AREA = {"end": 200, "top": 800 - 16 * math.pi, "circle": 25 * math.pi, "box": 110}
MID = {"end": (40, 10, 5), "circle": (10, 10, 10), "box": (10.5, 10, 10)}


def loads(pd, R):
    """Every load on every kind of place, each way of saying it a load case of its own: what the support of each body carries."""
    V = [120, 80, -300]; KINDS = {"force": lambda y: {"type": "force", "vector": V}, "spread force": lambda y: {"type": "distributed", "vector": V}, "pressure": lambda y: {"type": "pressure", "p_MPa": 2},
         "moment": lambda y: {"type": "remote", "force": [0, 0, 0], "moment": [3000, 2000, 1000]}, "remote load": lambda y: {"type": "remote", "force": V, "moment": [0, 0, 0], "at": [60, y + 10, 25]},
         "rigid remote load": lambda y: {"type": "remote", "force": V, "moment": [0, 0, 0], "at": [60, y + 10, 25], "coupling": "kinematic"}, "bearing load": lambda y: {"type": "bearing", "force": [300, 0, 0]}}
    T = {}
    for p in ("end", "top", "hole", "circle", "box"):
        st = [{"name": f"{k}|{b}|{w}", "loads": [{**f(OFF[b]), "region": r, "name": f"{k} {b} {w}"}]} for k, f in KINDS.items() if (k == "bearing load") <= (p == "hole") for b in OFF for w, r in enumerate(R[p][b])]
        for part in (("force",), ("rigid remote load",), None): T[f"{p}-{part[0].split()[0] if part else 'rest'}"] = three(R, steps=[s for s in st if (s["name"].split("|")[0] in part if part else s["name"].split("|")[0] not in ("force", "rigid remote load"))])  # what makes its place rigid stands in a model of its own
    for n, L in runs(pd, T).items():
        p = n.rsplit("-", 1)[0]
        if "refused" in L: ok(f"{n}: solved", False, L); continue
        rx = {s["name"]: [(L["reactions"].get(b) or {}).get(s["name"], {}).get(q) or [0, 0, 0] for q in ("force", "moment") for b in [s["name"].split("|")[1]]] for s in T[n]["steps"]}
        at = {b: next(iter(L["reactions"][b].values()))["at"] for b in OFF if L["reactions"].get(b)}; info = {(l.get("step"), l.get("name")): l for l in L.get("loads") or []}
        for s in rx:
            k, b, w = s.split("|"); f, m = rx[s]; f0, m0 = rx[f"{k}|P|0"]; size = max(math.hypot(*f0), 1e-9); arm = 0.05 if p in ("end", "top", "hole") else 0.6
            if s == f"{k}|P|0":
                if k == "pressure" and p in AREA: same(f"{k} on the {p}, first part: pressure x area", math.hypot(*f), 2 * AREA[p], 0.01 * 2 * AREA[p])
                elif k in ("force", "spread force", "remote load", "rigid remote load"): same(f"{k} on the {p}, first part: the force that was entered", f, [-x for x in V], 0.5)
                continue
            if abs(at[b][1] - at["P"][1] - OFF[b]) > 0.2: ok(f"{k} on the {p}, {b} way {w}: middle of the support", False, at); continue
            same(f"{k} on the {p}, {b} way {w}: force", f, f0, 0.01 * size if size > 1 else 0.5); same(f"{k} on the {p}, {b} way {w}: moment", m, m0, max(arm * size, 0.01 * math.hypot(*m0), 5))


def supports(pd, R):
    """Every support on every kind of place it takes: how far each body moves and what each support carries."""
    H = lambda p, b, **k: {"region": R[p][b][0], "name": f"{b} {p}", **k}; y = lambda b: OFF[b] + 10; S = [1, 2, 3]
    HOLD = {"fixed, face": lambda b: [H("start", b, dofs=S)], "fixed, circle": lambda b: [H("circle", b, dofs=S)], "fixed, box": lambda b: [H("box", b, dofs=S)], "one direction each": lambda b: [H("start", b, dofs=[1]), H("hole", b, dofs=[2]), H("bottom", b, dofs=[3])],
            "round support": lambda b: [H("hole", b, dofs=S, cyl={"axis": "z", "center": [28, y(b), 0]})], "held at a point": lambda b: [H("start", b, dofs=[1, 2, 3, 4, 5, 6], coupling="distributing")], "rigid at a point": lambda b: [H("start", b, dofs=[1, 2, 3, 4, 5, 6], coupling="kinematic")],
            "gives way, whole": lambda b: [H("start", b, dofs=S, stiffness_N_per_mm=2e4)], "gives way, by area": lambda b: [H("start", b, dofs=[1, 2]), H("low circle", b, dofs=[3], stiffness_N_per_mm3=5)]}
    pr = {f"{b} {c}": {"region": R["end"][b][0], "field": "U", "comp": c, "reduce": "mean"} for b in OFF for c in ("ux", "uy", "uz")}
    T = {n: {**three(R, probes=pr, loads=[{"type": "distributed", "region": R["circle" if "area" in n else "end"][b][0], "vector": [0, 0, -200] if "area" in n else [100, 60, -200]} for b in OFF]), "bcs": [x for b in OFF for x in h(b)]} for n, h in HOLD.items()}
    for n, L in runs(pd, T).items():
        if "refused" in L: ok(f"{n}: solved", False, L); continue
        u = {b: [L["probes"][f"{b} {c}"] for c in ("ux", "uy", "uz")] for b in OFF}; tol = (0.02 if n not in ("fixed, circle", "fixed, box") else 0.12) * max(map(abs, u["P"]))
        for b in "SO":
            same(f"{n}, {b}: how far the end moves", u[b], u["P"], tol)
            if L.get("reactions"):
                for x in T[n]["bcs"]:
                    if x["name"].startswith("P ") and (q := L["reactions"].get(x["name"])): same(f"{n}, {b}: force on the support of the {x['name'][2:]}", *(((L["reactions"].get(k) or {}).get("static") or next(iter((L["reactions"].get(k) or {"": {}}).values()))).get("force") for k in (x["name"].replace("P ", f"{b} "), x["name"])), 8)


def joints(root, kinds):
    """Two plates on each other, which of them is the first part and which the added one, and how the added one came: bolt, pin, bonded and touching faces."""
    who = {"added on top": (0, 8, False), "added on top, own file": (0, 8, True), "added below": (8, 0, False), "added below, own file": (8, 0, True)}; T, keep = {}, {}
    def make(n):
        z0, z1, own = who[n]; return base(root, n.replace(" ", "-").replace(",", ""), PLATE.format(z=z0), None if own else PLATE.format(z=z1), PLATE.format(z=z1) if own else None)
    with ThreadPoolExecutor(4) as ex: B = dict(zip(who, ex.map(make, who)))
    def setups(n):
        z0, z1, own = who[n]; F = B[n][1]; nm = "OTHER" if own else "SOLID_2"; full = {"x": [0, 40], "y": [0, 40]}
        def reg(z, c, box, wall=False):  # a face of the plate that begins at z
            on = {"body": nm} if z != z0 else {} if own else {"body": "PART"}  # two parts of one file: a face number needs its part
            if z == z0 or not own: return {"faces": [face(F, c, "Cylinder" if wall else "Plane", z != z0)], **on}
            return {"and": [{"cylinder": {"center": [20, 20, z + 4], "axis": "z", "radius": 4.5}} if wall else {"plane": box[0]}, {"box": box[1]}], **on}
        head, nut, up, low = reg(8, [20, 20, 16], ({"axis": "z", "at": 16}, full)), reg(0, [20, 20, 0], ({"axis": "z", "at": 0}, full)), reg(8, [20, 20, 8], ({"axis": "z", "at": 8}, full)), reg(0, [20, 20, 8], ({"axis": "z", "at": 8}, full))
        wall = [reg(z, [20, 20, z + 4], (None, {"z": [z, z + 8]}), True) for z in (8, 0)]; end = lambda z, x: reg(z, [x, 20, z + 4], ({"axis": "x", "at": x}, {"y": [0, 40], "z": [z, z + 8]}))
        touch = {"name": "TOUCH", "type": "contact", "a": up, "b": low, "friction": 0.2}; bolt = {"name": "M8", "type": "bolt", "d_mm": 8, "preload_N": 8000, "E_MPa": 200000}
        su = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 6, "curvature_pts": 0, "auto_refine": False}, **({} if own else {"part_solid": 1}), "mating_parts": [{"name": nm, **({"step": "inputs/other.step"} if own else {"solid": 2}), "material": STEEL}],
              "bcs": [{"region": end(0, 0), "dofs": [1, 2, 3], "name": "held"}], "loads": [{"type": "distributed", "region": end(8, 40), "vector": [600, 0, 0]}]}
        return {"bolt, faces": {**su, "connections": [{**bolt, "head": head, "thread": nut}, touch]}, "bolt, thread in the hole": {**su, "connections": [{**bolt, "head": head, "thread": wall[1]}, touch]},
                "bolt, both ends in the hole": {**su, "connections": [{**bolt, "head": wall[0], "thread": wall[1]}, touch]}, "bonded": {**su, "connections": [{"name": "TOUCH", "type": "bonded", "a": up, "b": low}]},
                "pin": {**su, "bcs": [*su["bcs"], {"region": end(8, 0), "dofs": [1, 2, 3], "name": "held too"}], "connections": [{"name": "PIN", "type": "pin", "a": wall[0], "b": wall[1], "dofs": [1, 2]}]}}
    A = {(n, k): su for n in who for k, su in setups(n).items() if k in kinds}
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex: L = dict(zip(A, ex.map(lambda q: run(B[q[0]][0], q[1].replace(" ", "-").replace(",", ""), A[q]), A)))
    first = "added on top"
    for (n, k), r in L.items():
        if "refused" in r: ok(f"{k}, {n}: solved", False, r); continue
        z0, _, own = who[n]; nm = "OTHER" if own else "SOLID_2"; up, low = (nm, "PART") if z0 == 0 else ("PART", nm); g = lambda r, up, low: {"plate on top": r["parts"][up]["stress_max_MPa"], "plate below": r["parts"][low]["stress_max_MPa"], **{f"{c}, {q}": abs(v) for c, x in r["connections"].items() for v_ in [list(x.values())[-1]] for q, v in v_.items() if q in ("axial_N", "normal_N", "shear_N") and isinstance(v, (int, float))}}
        keep[(n, k)] = g(r, up, low)
        if n == first: print(f"  {k}: {json.dumps({a: round(v, 1) for a, v in keep[(n, k)].items()})}"); continue
        if not (w := keep.get((first, k))): continue
        for q, v in keep[(n, k)].items(): same(f"{k}, {n}: {q}", v, w[q], 0.12 * w[q] if q.startswith("plate") else max(0.03 * w[q], 30))


def heat(pd, R):
    """Set temperature, film, heat flow by area and in all: how warm each body gets."""
    pr = {f"{b} {p}": {"region": R[p][b][0], "field": "T", "comp": "T", "reduce": "mean"} for b in OFF for p in ("end", "top")}; T = {}
    for w in (0, 1):
        g = lambda p, b: R[p][b][min(w, len(R[p][b]) - 1)]; hold = [{"region": g("start", b), "temperature_C": 20} for b in OFF]
        T[f"whole faces, way {w}"] = {**three(R, analysis="thermal", probes=pr, loads=[l for b in OFF for l in ({"type": "film", "region": g("end", b), "h_W_m2K": 1000, "sink_C": 80}, {"type": "heat_flux", "region": g("top", b), "q_W_m2": 20000}, {"type": "heat_power", "region": g("hole", b), "power_W": 8})]), "bcs": hold}
        for p in ("circle", "box"):
            T[f"flow into the {p}, way {w}"] = {**three(R, analysis="thermal", probes=pr, loads=[{"type": "heat_flux", "region": g(p, b), "q_W_m2": 2e5} for b in OFF]), "bcs": hold}
            T[f"film on the {p}, way {w}"] = {**three(R, analysis="thermal", probes=pr, loads=[{"type": "film", "region": g(p, b), "h_W_m2K": 1000, "sink_C": 120} for b in OFF]), "bcs": hold}
    for n, L in runs(pd, T).items():
        if "refused" in L: ok(f"{n}: solved", False, L); continue
        for p in ("end", "top"):
            for b in "SO": same(f"{n}, {b}: temperature of the {p}", L["probes"][f"{b} {p}"], L["probes"][f"P {p}"], 0.02 * abs(L["probes"][f"P {p}"] - 20))


def reads(pd, R):
    """Where a result is read, what is left out of the verdict, and where the mesh is finer."""
    pr = {f"{b} {p} {w} {q[1]}": {"region": r, "field": q[0], "comp": q[1], "reduce": "mean"} for p in R for b in OFF for w, r in enumerate(R[p][b]) for q in (("U", "uz"), ("S", "mises"))}
    ld = [{"type": "distributed", "region": R["end"][b][0], "vector": [0, 0, -200]} for b in OFF]; out = lambda b: [R["start"][b][0], R["hole"][b][0]]; vm = {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}
    su = three(R, loads=ld, probes={**pr, **vm}, criteria={"stress_probe": "vm", "sf_required": 1.5, "exclude": out("P")})
    for m, b in zip(su["mating_parts"], "SO"): m["criteria"] = {"sf_required": 1.5, "exclude": out(b)}
    fine = lambda *f, **k: {**three(R, loads=ld, probes=vm), "mesh": {"size_mm": 4, "curvature_pts": 0, "local": [{"faces": [x["faces"][0] for x in f], "size_mm": 1, **k}]}}; none = {**three(R, loads=ld, probes=vm), "mesh": {"size_mm": 4, "curvature_pts": 0}}
    L = runs(pd, {"read": su, "none": none, "finer P": fine(R["top"]["P"][0]), "finer S": fine(R["top"]["S"][0]), "finer S named": fine(R["top"]["S"][0], body="SOLID_2")}); r = L["read"]
    if "refused" in r: ok("read: solved", False, r)
    else:
        for k, v in r["probes"].items():
            if k != "vm" and not k.startswith("P "): w = r["probes"][f"P {k.split(' ', 1)[1].rsplit(' ', 2)[0]} 0 {k.rsplit(' ', 1)[1]}"]; same(f"read, {k}", v, w, (0.03 if k.endswith("uz") else 0.12) * abs(w))
        q = r["parts"]
        for b in "SO": same(f"left out, {b}: stress that is judged", q[NAME[b]]["stress_max_MPa"], q["PART"]["stress_max_MPa"], 0.1 * q["PART"]["stress_max_MPa"]); ok(f"left out, {b}: it is less than the stress with everything", q[NAME[b]]["stress_max_MPa"] < 0.999 * q[NAME[b]]["stress_all_MPa"], q[NAME[b]])
    more = {k: v["nodes"] - L["none"].get("nodes", 0) if "nodes" in v else v["refused"] for k, v in L.items() if k.startswith("finer")}; print("  finer mesh, mesh points more:", json.dumps(more))
    ok("finer mesh on the first part", isinstance(more["finer P"], int) and more["finer P"] > 500, more)
    for k in ("finer S", "finer S named"): ok(f"{k}: as on the first part, or refused in words", isinstance(more[k], str) and len(more[k]) > 20 or isinstance(more[k], int) and abs(more[k] - more["finer P"]) < 0.2 * more["finer P"], more)



def beside(root):
    """A flat face with five shallow grooves 1 mm wide under a 3 mm mesh: the mesh triangles of a groove have all their corners on the edges of the flat face, and are not part of it. What loads and holds the flat face is its own area."""
    G = f"(Pos(0, {{y}}, 0) * Box(40, 20, 10, {C0}) - [Pos(20, {{y}} + 2 + 4 * i, {10 + math.sqrt(24.75)!r}) * Rot(0, 90, 0) * Cylinder(5, 30) for i in range(5)])"; pd, F = base(root, "beside", *(G.format(y=y) for y in OFF.values()))
    A = 800 - 5 * 30; on = lambda b: {} if b == "P" else {"body": NAME[b]}; flat = lambda b, z: {"and": [{"plane": {"axis": "z", "at": z}}, {"box": {"x": [0, 40], "y": [OFF[b], OFF[b] + 20]}}], **on(b)}; end = lambda b: flat(b, 0)
    wall = {b: [*([{"faces": [face(F, [20, OFF[b] + 10, 10])], **on(b)}] if b != "O" else []), flat(b, 10)] for b in OFF}; held = {"start": {b: [end(b)] for b in OFF}}
    T = {"loads": {**three(held), "steps": [{"name": f"{t} {b} {w}", "loads": [{"type": t, "region": r, "name": f"{t} {b} {w}", **v}]} for t, v in (("pressure", {"p_MPa": 2}), ("distributed", {"vector": [0, 0, -300]})) for b in OFF for w, r in enumerate(wall[b])]},
         **{f"held {w}": {**three(held), "bcs": [{"name": b, "region": wall[b][min(w, len(wall[b]) - 1)], "dofs": [1, 2, 3], "stiffness_N_per_mm3": 0.5} for b in OFF], "loads": [{"type": "distributed", "vector": [0, 0, -370], "region": end(b), "name": b} for b in OFF], "probes": {b: {"region": end(b), "field": "U", "comp": "uz", "reduce": "mean"} for b in OFF}} for w in (0, 1)}}
    for n, L in runs(pd, T).items():
        if "refused" in L: ok(f"{n}: solved", False, L); continue
        if n == "loads":
            for x, s in zip(L["loads"], T[n]["steps"]): same(f"{s['name']}: loaded area", x["area_mm2"], A, 0.01 * A)
            ok("every load says its area", len(L["loads"]) == len(T[n]["steps"]), L["loads"])
        else:
            for b in OFF: same(f"{n}, {b}: area that holds it", 370 / 0.5 / abs(L["probes"][b]), A, 0.01 * A)


if __name__ == "__main__":
    want = sys.argv[1:] or CASES
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        pd = R = None
        if set(want) - {*JOINTS, "beside"}: pd, F = base(root, "three", BLOCK.format(y=0), BLOCK.format(y=40), BLOCK.format(y=80)); R = places(F)
        for w in want: print(w, flush=True); joints(Path(root) / w, JOINTS[w]) if w in JOINTS else beside(root) if w == "beside" else globals()[w](pd, R)
    print(f"{seen - len(bad)} of {seen} pass" + ("" if not bad else "\nFAILED: " + "; ".join(bad))); sys.exit(bool(bad))
