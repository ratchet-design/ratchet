"""Several bodies in one model (assembly.py): textbook joints (bonded bar in tension with two materials, plates pressed together, bolted plates), each given
once as one STEP with two solids and once as a part with a mating part, against the closed form and against each other; the verdict per part; what is
said about solids nobody picked; and the setup mistakes that are refused.
Usage (from the repository folder): pixi run python tests/test_assembly.py [bonded corner contact bolt pin forces verdict leave cases heat brittle rules solids]   Exit 1 on any failure."""
import copy, json, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import testkit
import assembly, nonlinear

fails = 0
metal = lambda name, E, nu, y, rho: dict(name=name, E_MPa=E, nu=nu, yield_MPa=y, density_t_mm3=rho)
STEEL, ALU = metal("steel", 200000, 0.3, 350, 7.85e-9), metal("aluminium", 70000, 0.105, 100, 2.7e-9)  # nu / E as steel: both halves of the bar narrow alike, so the stress is F / A everywhere
CORNER = "align=(Align.MIN, Align.MIN, Align.MIN)"
TWO = "from build123d import *\na = {a}\nb = {b}\npart = Compound([a, b])\n"
BAR = (f"Box(50, 20, 10, {CORNER})", f"Pos(50, 0, 0) * Box(50, 20, 10, {CORNER})")


def cond(label, ok, note=""):
    global fails
    fails += not ok; print(f"  {label}: {note} {'PASS' if ok else 'FAIL'}", flush=True)


def chk(label, v, target, tol_pct):
    err = 100 * (v / target - 1); cond(label, abs(err) <= tol_pct, f"{v:.6g} vs {target:.6g} ({err:+.3f}%, limit {tol_pct}%)")


def make(root, name, a, b, su, one):
    """A part folder: both solids in cad/part.py (one), or a in cad/part.py and b as inputs/other.step."""
    pd = os.path.join(root, name); os.makedirs(os.path.join(pd, "cad")); os.makedirs(os.path.join(pd, "inputs"))
    if not one:
        src = os.path.join(pd, "inputs", "other.step"); subprocess.run([sys.executable, "-c", f"from build123d import *\nexport_step({b}, {src!r})"], check=True, capture_output=True)
    with open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8") as f: f.write(TWO.format(a=a, b=b) if one else f"from build123d import *\npart = {a}\n")
    put(pd, su); return pd


def put(pd, su):
    with open(os.path.join(pd, "setup.json"), "w", encoding="utf-8") as f: json.dump(su, f, indent=1)


def solve(pd):
    r = testkit.run("engine.py", pd, env={"ENGINE_LOCK": pd + ".lock"}); p = os.path.join(pd, "results.json")
    res = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    if res is None: print(r.stdout[-1500:], r.stderr[-800:])
    return r, res


def both(root, a, b, su, mate, kind, keep=()):
    """The assembly as one STEP, joined as the survey proposes, and as separate files with the same regions by plane: the two results."""
    one = make(root, "one", a, b, su, True); assert testkit.run("engine.py", one, "faces", env={"ENGINE_LOCK": one + ".lock"}).returncode == 0
    pr = assembly.propose(assembly.survey(one, su), su, kind); s1 = copy.deepcopy(su)
    cond("one touching pair is proposed", len(pr["connections"]) == 1 and pr["part_solid"] == 1 and [m["name"] for m in pr["mating_parts"]] == ["SOLID_2"], json.dumps(pr["connections"]))
    s1["part_solid"] = 1; s1["mating_parts"] = [{**pr["mating_parts"][0], **mate}]; s1["regions"].update(pr["regions"]); s1["connections"] = [{**pr["connections"][0], "name": "JOINT", **({"friction": keep[0]} if keep else {})}] + su.get("connections", [])
    s2 = copy.deepcopy(su); s2["mating_parts"] = [{"name": "SOLID_2", "step": "inputs/other.step", **mate}]
    s2["connections"] = [{"name": "JOINT", "type": kind, "a": "FACE_A", "b": "FACE_B", **({"friction": keep[0]} if keep else {})}] + su.get("connections", [])
    put(one, s1); sep = make(root, "sep", a, b, s2, False)
    with ThreadPoolExecutor(2) as ex: (r1, one_), (r2, sep_) = ex.map(solve, (one, sep))
    cond("both runs pass", r1.returncode == 0 and r2.returncode == 0, f"exit {r1.returncode} and {r2.returncode}")
    return one, one_, sep_


def bonded(root):  # F / A in both halves, end displacement F / A (L1 / E1 + L2 / E2)
    su = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 5},
          "regions": {"X0": {"plane": {"axis": "x", "at": 0}}, "Y0": {"plane": {"axis": "y", "at": 0}, "body": "*"}, "Z0": {"plane": {"axis": "z", "at": 0}, "body": "*"}, "END": {"plane": {"axis": "x", "at": 100}, "body": "SOLID_2"},
                      "FACE_A": {"plane": {"axis": "x", "at": 50}}, "FACE_B": {"plane": {"axis": "x", "at": 50}, "body": "SOLID_2"}},
          "bcs": [{"region": "X0", "dofs": [1]}, {"region": "Y0", "dofs": [2]}, {"region": "Z0", "dofs": [3]}], "loads": [{"type": "distributed", "region": "END", "vector": [10000, 0, 0]}],
          "probes": {"end_ux": {"region": "END", "field": "U", "comp": "ux", "reduce": "mean"}, "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}},
          "convergence": {"probes": ["end_ux"], "tol_pct": 2}, "criteria": {"stress_probe": "vm", "sf_required": 2}}
    pd, one, sep = both(root, *BAR, su, {"material": ALU, "criteria": {"sf_required": 1.5, "exclude": [{"box": {"x": [50, 70]}}]}}, "bonded")
    for n, r in (("one STEP", one), ("separate", sep)):
        chk(f"{n}: end displacement", r["levels"]["fine"]["probes"]["end_ux"], 50 * (50 / 200000 + 50 / 70000), 0.5)
        chk(f"{n}: PART stress", r["parts"]["PART"]["stress_max_MPa"], 50, 1); chk(f"{n}: SOLID_2 stress", r["parts"]["SOLID_2"]["stress_max_MPa"], 50, 1)
        chk(f"{n}: SOLID_2 safety factor on its own yield", r["parts"]["SOLID_2"]["sf"], 2, 1); cond(f"{n}: both parts pass", r["parts"]["PART"]["pass"] is True and r["parts"]["SOLID_2"]["pass"] is True and r["pass"] is True)
        cond(f"{n}: SOLID_2 is read outside its own exclude", r["parts"]["SOLID_2"]["at"]["xyz"][0] > 70)
        chk(f"{n}: SOLID_2 mass", r["parts"]["SOLID_2"]["mass_kg"], 50 * 20 * 10 * 2.7e-6, 0.1)
    chk("one STEP = separate: end displacement", one["levels"]["fine"]["probes"]["end_ux"], sep["levels"]["fine"]["probes"]["end_ux"], 0.05)
    for n, r in (("one STEP", one), ("separate", sep)):
        b = r["levels"]["fine"]["bonds"]["JOINT"]; b = b[next(iter(b))]; chk(f"{n}: the bond feels the whole pull", b["pull_N"], 10000, 2); cond(f"{n}: the result names the pair that is pulled apart", "pulled apart" in r["solids"]["pulled"] and "olid 2" in r["solids"]["pulled"] and "e+" not in r["solids"]["pulled"], r["solids"]["pulled"]); cond(f"{n}: and says once that a firm joint cannot open", "firm" not in r["solids"] and r["solids"]["note"].count("cannot slide or open here") == 1, r["solids"]["note"])
    r = testkit.run("engine.py", pd, "preview", env={"ENGINE_LOCK": pd + ".lock"}); f = os.path.join(pd, "fea", "preview", "level.json"); lv = json.load(open(f, encoding="utf-8")) if r.returncode == 0 else {}
    cond("the live answer says it too, in the same words", lv.get("pulled", "").split("(")[0] == one["solids"]["pulled"].split("(")[0] != "", (lv.get("pulled"), (r.stdout + r.stderr)[-300:]))  # the force may differ a little on the coarser mesh
    say = lambda pull, press, through, **o: assembly.pulled({"JOINT": {"static": {"pull_N": pull, "press_N": press, "through_N": through}}, **o}, su | {"connections": [{"name": "JOINT", "type": "bonded", "a": "FACE_A", "b": "FACE_B"}]})
    cond("a pressed pair is not named", say(20, 5000, 5100) == ""); cond("a bent one is, though its whole force is zero", "in part of the joint" in say(2000, 2000, 4100)); cond("one that carries next to nothing is not", say(3, 0, 3, OTHER={"static": {"pull_N": 0, "press_N": 5000, "through_N": 5000}}) == "")
    V = json.load(open(os.path.join(pd, "viz", "fine.json"), encoding="utf-8")); chk("viz: SOLID_2 stress", V["parts"]["SOLID_2"]["mises"]["max"]["value"], 50, 1)
    rep = open(os.path.join(pd, "report.md"), encoding="utf-8").read(); cond("the report has a row per part", all(f"| {n} |" in rep for n in ("PART", "SOLID_2")))


def corner(root):
    """Three blocks that meet in one edge, every pair bonded: they carry a pull like one block. A point of that edge belongs to all three bonds."""
    b = lambda x, z, l: f"Pos({x}, 0, {z}) * Box({l}, 20, 10, {CORNER})"; pd = make(root, "corner", b(0, 0, 40), b(0, 10, 20), {}, True); all_ = lambda ax, at: {"plane": {"axis": ax, "at": at}, "body": "*"}
    with open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8") as f: f.write(f"from build123d import *\npart = Compound([{b(0, 0, 40)}, {b(0, 10, 20)}, {b(20, 10, 20)}])\n")
    assert testkit.run("engine.py", pd, "faces", env={"ENGINE_LOCK": pd + ".lock"}).returncode == 0
    su = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 5}, "bcs": [{"region": all_(a, 0), "dofs": [i]} for i, a in enumerate("xyz", 1)], "loads": [{"type": "distributed", "region": all_("x", 40), "vector": [20000, 0, 0]}],
          "probes": {"ux": {"region": all_("x", 40), "field": "U", "comp": "ux", "reduce": "mean"}, "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["ux"], "tol_pct": 2}, "criteria": {"stress_probe": "vm", "sf_required": 2}}
    s = assembly.settle(su, assembly.survey(pd, su), None, {"1-2": "bonded", "1-3": "bonded", "2-3": "bonded"})[0]; put(pd, s); r, res = solve(pd); cond("it runs with all three bonds", r.returncode == 0 and len(s["connections"]) == 3, (r.stdout + r.stderr)[-300:] if r.returncode else "")
    if res: P = res["levels"]["fine"]["probes"]; chk("the end moves as with one block", P["ux"], 20000 * 40 / (400 * 200000), 0.2); chk("the stress is the same everywhere", P["vm"], 50, 1)


def contact(root):  # p (h1 / E1 + h2 / E2), contact force p A
    al = {**ALU, "nu": 0.3}
    su = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 4, "refine": 1.5, "curvature_pts": 0},
          "regions": {"BASE": {"plane": {"axis": "z", "at": 0}}, "X0": {"plane": {"axis": "x", "at": 0}, "body": "*"}, "Y0": {"plane": {"axis": "y", "at": 0}, "body": "*"}, "TOP": {"plane": {"axis": "z", "at": 20}, "body": "SOLID_2"},
                      "FACE_A": {"plane": {"axis": "z", "at": 10}}, "FACE_B": {"plane": {"axis": "z", "at": 10}, "body": "SOLID_2"}},
          "bcs": [{"region": "BASE", "dofs": [3]}, {"region": "X0", "dofs": [1]}, {"region": "Y0", "dofs": [2]}], "loads": [{"type": "pressure", "region": "TOP", "p_MPa": 10}],
          "probes": {"top_uz": {"region": "TOP", "field": "U", "comp": "uz", "reduce": "mean"}}, "convergence": {"probes": ["top_uz"], "tol_pct": 2}}
    _, one, sep = both(root, f"Box(20, 20, 10, {CORNER})", f"Pos(0, 0, 10) * Box(20, 20, 10, {CORNER})", su, {"material": al}, "contact", (0,))
    for n, r in (("one STEP", one), ("separate", sep)):
        chk(f"{n}: top displacement", r["levels"]["fine"]["probes"]["top_uz"], -10 * (10 / 200000 + 10 / 70000), 2); chk(f"{n}: contact force", r["levels"]["fine"]["connections"]["JOINT"]["static"]["normal_N"], 4000, 1)
    chk("one STEP = separate: top displacement", one["levels"]["fine"]["probes"]["top_uz"], sep["levels"]["fine"]["probes"]["top_uz"], 0.2)


def bolt(root):  # preload P in the bolt and in the joint; a separating force F: bolt - joint = F; a shear force stays in friction
    P, F, plate = 10000, 3000, "(Pos(0, 0, {z}) * Box(40, 40, 10, " + CORNER + ") - Pos(20, 20, {z}) * Cylinder(4.5, 10, align=(Align.CENTER, Align.CENTER, Align.MIN)))"
    seat = lambda z, **k: {"and": [{"plane": {"axis": "z", "at": z}}, {"cylinder": {"center": [20, 20, 0], "axis": "z", "radius": 7, "inside": True}}], **k}
    su = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 0},
          "regions": {"END0": {"plane": {"axis": "x", "at": 0}}, "HEAD": seat(20, body="SOLID_2"), "NUT": seat(0), "FACE_A": {"plane": {"axis": "z", "at": 10}}, "FACE_B": {"plane": {"axis": "z", "at": 10}, "body": "SOLID_2"},
                      "TOP": {"plane": {"axis": "z", "at": 20}, "body": "SOLID_2"}, "END": {"plane": {"axis": "x", "at": 40}, "body": "SOLID_2"}},
          "bcs": [{"region": "END0", "dofs": [1, 2, 3]}], "connections": [{"name": "M8", "type": "bolt", "head": "HEAD", "thread": "NUT", "d_mm": 8, "preload_N": P, "E_MPa": 200000}],
          "steps": [{"name": "separate", "loads": [{"type": "distributed", "region": "TOP", "vector": [0, 0, F]}]}, {"name": "shear", "loads": [{"type": "force", "region": "END", "vector": [1000, 0, 0]}]}],
          "probes": {"end_ux": {"region": "END", "field": "U", "comp": "ux", "reduce": "mean", "step": "shear"}}, "convergence": {"probes": []}}
    _, one, sep = both(root, plate.format(z=0), plate.format(z=10), su, {"material": STEEL}, "contact", (0.2,))
    C = [r["levels"]["fine"]["connections"] for r in (one, sep)]
    for n, c in zip(("one STEP", "separate"), C):
        chk(f"{n}: bolt force at preload", c["M8"]["preload"]["axial_N"], P, 1); chk(f"{n}: joint force at preload", c["JOINT"]["preload"]["normal_N"], P, 2)
        chk(f"{n}: bolt - joint = F", c["M8"]["separate"]["axial_N"] - c["JOINT"]["separate"]["normal_N"], F, 2); chk(f"{n}: friction carries the shear force", c["JOINT"]["shear"]["shear_N"], 1000, 2)
    chk("one STEP = separate: bolt force with F", C[0]["M8"]["separate"]["axial_N"], C[1]["M8"]["separate"]["axial_N"], 0.5)
    chk("one STEP = separate: end displacement", *(r["levels"]["fine"]["probes"]["end_ux"] for r in (one, sep)), 2)


def pin(root):  # an axle in the two ears of a clevis, half of the load on each: whole load at once, and the forces of its two contacts add up to the load
    C = "align=(Align.CENTER, Align.CENTER, Align.MIN)"; ear = lambda y: f"Pos(0, {y}, 0) * Box(40, 8, 48, {CORNER}) - Pos(20, {y}, 28) * Rot(-90, 0, 0) * Cylinder(5, 8, {C})"; cyl = lambda y0, y1, r: {"and": [{"cylinder": {"center": [20, 0, 28], "axis": "y", "radius": r}}, {"box": {"y": [y0, y1]}}]}
    axle = f"Pos(20, 0, 28) * Rot(-90, 0, 0) * Cylinder(5, 8, {C}) + Pos(20, 8, 28) * Rot(-90, 0, 0) * Cylinder(4.5, 14, {C}) + Pos(20, 22, 28) * Rot(-90, 0, 0) * Cylinder(5, 8, {C})"
    su = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 7}, "regions": {"BASE": {"plane": {"axis": "z", "at": 0}}, "MID": {**cyl(8, 22, 4.5), "body": "AXLE"}, **{f"{n}{i}": {**cyl(y, y + 8, 5), **b} for i, y in ((1, 0), (2, 22)) for n, b in (("HOLE", {}), ("END", {"body": "AXLE"}))}},
          "mating_parts": [{"name": "AXLE", "step": "inputs/other.step", "material": STEEL, "mesh_scale": 0.42}], "bcs": [{"region": "BASE", "dofs": [1, 2, 3]}], "loads": [{"type": "distributed", "region": "MID", "vector": [0, 0, -2000]}],
          "connections": [{"name": f"C{i}", "type": "contact", "a": f"HOLE{i}", "b": f"END{i}", "friction": 0.2} for i in (1, 2)], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}}
    pd = make(root, "pin", f"(Box(40, 30, 10, {CORNER}) + {ear(0)} + {ear(22)})", axle, su, False); r = testkit.run("engine.py", pd, "coarse", env={"ENGINE_LOCK": pd + ".lock"}); d = os.path.join(pd, "fea", "coarse")
    if r.returncode: return cond("the pin is solved", False, (r.stdout + r.stderr)[-1500:])
    c = json.load(open(os.path.join(d, "level.json"), encoding="utf-8"))["connections"]; f = [abs(c[n]["static"]["force"][2]) for n in ("C1", "C2")]
    chk("the two contacts carry the load", sum(f), 2000, 0.1); chk("half of it each", f[0], 1000, 2)
    if os.path.exists(os.path.join(d, "job.sta")):  # only CalculiX writes its rounds there
        n = nonlinear.increments(open(os.path.join(d, "job.sta"), encoding="utf-8").read(), [1.0])[1]; cond("few solver rounds", n["iterations"] <= 20, n)


def balance(cn, step, own):  # {body: (force, moment about the origin) that is left over} of the joints in connections of a level and what acts from outside: own {body: [(force, moment, point)]}
    left = {b: np.zeros((2, 3)) for b in own}
    def add(b, F, M, at, s=1): left[b] += s * np.array([F, np.add(M, np.cross(at, F))])
    for b, xs in own.items():
        for x in xs: add(b, *x)
    for r in (ss[step] for ss in cn.values() if "on_body" in ss.get(step, {})): add(r["on_body"], r["force"], r["moment"], r["at"]); add(r["from_body"], r["force"], r["moment"], r["at"], -1)
    return left


def forces(root):  # a force at every joint: two plates pressed together by a bolt, a block glued to the upper one and a lid on three pins, with loads on both glued faces themselves, on the lid and as weight. Joints, loads and support of every body add up to nothing
    P, face = [300, 500, -800], lambda a, v, b=None, **k: {"and": [{"plane": {"axis": a, "at": v}}, {"box": k}], **({"body": b} if b else {})} if k else {"plane": {"axis": a, "at": v}, **({"body": b} if b else {})}
    hole = lambda z: f"Pos(0, 0, {z}) * Box(40, 40, 10, {CORNER}) - Pos(20, 20, {z}) * Cylinder(4.5, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))"; seat = lambda z, **k: {"and": [{"plane": {"axis": "z", "at": z}}, {"cylinder": {"center": [20, 20, 0], "axis": "z", "radius": 7, "inside": True}}], **k}
    quad = {"1": dict(y=[-1, 14], z=[9, 20]), "2": dict(y=[26, 41], z=[9, 20]), "3": dict(y=[-1, 41], z=[23, 31])}; g = 1e6  # mm/s2: about a hundred times its weight, so the share of the glued points counts
    su = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 6, "curvature_pts": 0}, "part_solid": 1, "mating_parts": [{"name": n, "solid": i, "material": STEEL} for i, n in ((2, "UPPER"), (3, "BLOCK"), (4, "LID"))],
          "regions": {"END0": face("x", 0), "NUT": seat(0), "HEAD": seat(20, body="UPPER"), "LOW": face("z", 10), "UP": face("z", 10, "UPPER"), "GLUE_A": face("x", 40, "UPPER"), "GLUE_B": face("x", 40, "BLOCK", y=[-1, 41], z=[9, 20.01]), "SIDE": face("y", 40, "LID"),
                      **{f"{n}{q}": face("x", 60, b, **k) for q, k in quad.items() for n, b in (("BP", "BLOCK"), ("LP", "LID"))}},
          "bcs": [{"name": "WALL", "region": "END0", "dofs": [1, 2, 3]}], "probes": {"u": {"region": "SIDE", "field": "U", "comp": "uz", "reduce": "mean"}},
          "loads": [{"type": "distributed", "region": "SIDE", "vector": P}, {"type": "distributed", "region": "GLUE_A", "vector": [0, 0, -400]}, {"type": "distributed", "region": "GLUE_B", "vector": [0, 200, -700]}, {"type": "gravity", "vector": [0, 0, -g]}],
          "connections": [{"name": "M8", "type": "bolt", "head": "HEAD", "thread": "NUT", "d_mm": 8, "preload_N": 10000}, {"name": "TOUCH", "type": "contact", "a": "LOW", "b": "UP", "friction": 0.3}, {"name": "GLUE", "type": "bonded", "a": "GLUE_A", "b": "GLUE_B"},
                          *({"name": f"P{q}", "type": "pin", "a": f"BP{q}", "b": f"LP{q}", "dofs": [1, 2, 3]} for q in quad)]}
    pd = make(root, "forces", "0", "0", su, True); solids = [hole(0), hole(10), f"Pos(40, 0, 10) * Box(20, 40, 20, {CORNER})", f"Pos(60, 0, 10) * Box(10, 40, 20, {CORNER})"]
    with open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8") as f: f.write("from build123d import *\npart = Compound([" + ", ".join(solids) + "])\n")
    import solvers; ext = solvers.external()[0]; twin = pd + "-ccx"
    if ext: shutil.copytree(pd, twin)
    r = testkit.run("engine.py", pd, "coarse", env={"ENGINE_LOCK": pd + ".lock"})
    if r.returncode: return cond("the assembly is solved", False, (r.stdout + r.stderr)[-1500:])
    lv = json.load(open(os.path.join(pd, "fea", "coarse", "level.json"), encoding="utf-8")); cn, re_ = lv["connections"], lv["reactions"]["WALL"]
    w = lambda V, *c: ([0, 0, -V * STEEL["density_t_mm3"] * g], [0, 0, 0], c); V = 40 * 40 * 10 - np.pi * 4.5 ** 2 * 10; at = lambda *x: x
    own = {"PART": [w(V, 20, 20, 5)], "UPPER": [w(V, 20, 20, 15), ([0, 0, -400], [0, 0, 0], at(40, 20, 15))], "BLOCK": [w(16000, 50, 20, 20), ([0, 200, -700], [0, 0, 0], at(40, 20, 15))], "LID": [w(8000, 65, 20, 20), (P, [0, 0, 0], at(65, 40, 20))]}
    top = max(np.linalg.norm(s["static"]["force"]) for s in cn.values()); r_ = re_["static"]; full = {**own, "PART": [*own["PART"], (r_["force"], r_["moment"], r_["at"])]}
    cond("every joint has force, moment, bodies and point", set(cn) == {"M8", "TOUCH", "GLUE", "P1", "P2", "P3"} and all({"force", "moment", "on_body", "from_body", "at"} <= set(s["static"]) for s in cn.values()), json.dumps(cn)[:3000])
    for b, (F, M) in balance(cn, "static", full).items(): cond(f"{b}: joints, loads and support add up to nothing", np.linalg.norm(F) < 1e-3 * top and np.linalg.norm(M) < 1e-3 * top * 80, f"{np.linalg.norm(F):.3g} N and {np.linalg.norm(M):.3g} N mm left, largest joint {top:.0f} N")
    import connections; t = connections.text_lines(cn); cond("the reply of the MCP server names each joint", any(x.startswith("joint GLUE, static: force [") and " on " in x and " from " in x for x in t), t[-1])
    if ext:  # an external solver took the run: CalculiX gives the same record
        r = testkit.run("engine.py", twin, "coarse", env={"ENGINE_LOCK": twin + ".lock", "RATCHET_EXTERNAL_SOLVER": "off"})
        if r.returncode: return cond("CalculiX solves the assembly too", False, (r.stdout + r.stderr)[-1500:])
        two = json.load(open(os.path.join(twin, "fea", "coarse", "level.json"), encoding="utf-8")); off = lambda k, u: {n: float(np.linalg.norm(np.subtract(v["static"][k], two["connections"][n]["static"][k]))) / u for n, v in cn.items()}
        cond("the external solver ran, then CalculiX", (lv["solver"]["ran"], two["solver"]["ran"]) == ("external", "calculix"), f"{lv['solver']} {two['solver']}")
        F, M = off("force", top), off("moment", top * 80); cond("both solvers give the same joint record", max(*F.values(), *M.values()) < 0.01 and all(v["static"][k] == two["connections"][n]["static"][k] for n, v in cn.items() for k in ("on_body", "from_body")), f"largest difference: force {max(F.values()):.2%}, moment {max(M.values()):.2%} of the largest joint; {F} {M}")


BASE = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 10}, "regions": {"X0": {"plane": {"axis": "x", "at": 0}}, "END": {"plane": {"axis": "x", "at": 100}, "body": "SOLID_2"}},
        "part_solid": 1, "mating_parts": [{"name": "SOLID_2", "solid": 2, "material": ALU, "criteria": {"sf_required": 5}}], "bcs": [{"region": "X0", "dofs": [1, 2, 3]}],
        "loads": [{"type": "distributed", "region": "END", "vector": [10000, 0, 0]}], "probes": {"u": {"region": "END", "field": "U", "comp": "ux", "reduce": "mean"}, "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}},
        "convergence": {"probes": ["u"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": 1.2}}


def joined(pd):  # BASE with the joint the survey proposes
    pr = assembly.propose(assembly.survey(pd, BASE), BASE); s = copy.deepcopy(BASE); s["regions"].update(pr["regions"]); s["connections"] = pr["connections"]; return s


def verdict(root):  # a mating part under its required safety factor fails the run, whatever the Part does
    pd = make(root, "fail", *BAR, BASE, True); assert testkit.run("engine.py", pd, "faces", env={"ENGINE_LOCK": pd + ".lock"}).returncode == 0
    put(pd, joined(pd)); r, res = solve(pd)
    cond("the Part passes, SOLID_2 fails, the run fails", r.returncode == 1 and res["parts"]["PART"]["pass"] is True and res["parts"]["SOLID_2"]["pass"] is False and res["pass"] is False, f"exit {r.returncode} {({k: (v['sf'], v['pass']) for k, v in res['parts'].items()})}")
    cond("a body carries the name the page shows, the main part none", res["parts"]["SOLID_2"].get("title") == "Solid 2" and "title" not in res["parts"]["PART"], json.dumps({k: v.get("title") for k, v in res["parts"].items()}))
    cond("results.json counts the solids", res["solids"]["count"] == 2 and res["solids"]["treated"] is True, json.dumps(res["solids"]))


def leave(root):  # a place on a mating part is left out of its verdict: judged from the stresses that are there, and the peak inside stays readable
    pd = make(root, "leave", *BAR, BASE, True); assert testkit.run("engine.py", pd, "faces", env={"ENGINE_LOCK": pd + ".lock"}).returncode == 0
    s = joined(pd); s["mating_parts"][0]["criteria"]["sf_required"] = 0.5; s["loads"][0]["vector"] = [0, 0, -500]; put(pd, s); r, res = solve(pd)  # bending: the highest stress of the second bar is at the joint
    at = res["parts"]["SOLID_2"]["at"]; sg = at.get("suggest"); cond("the place of its highest stress is named, with the zone to leave out", bool(sg) and sg["kind"] == "joined" and at["faces"] and bool(at["connection"]), json.dumps(at))
    s["mating_parts"][0]["criteria"]["exclude"] = [{"region": sg["region"], "distance_mm": sg["distance_mm"]}]; put(pd, s); r2, new = solve(pd); a, b = res["parts"]["SOLID_2"], new["parts"]["SOLID_2"]
    cond("nothing is solved again", new.get("reused") is True and r2.stdout.count("nothing to solve") == 2, r2.stdout[-600:] if not new.get("reused") else "")
    z = b.get("zones") or [{}]; cond("the verdict stress falls, the left out one stays in the result", b["stress_max_MPa"] < a["stress_max_MPa"] and abs(z[0].get("peak_MPa", 0) / a["stress_max_MPa"] - 1) < 1e-4 and abs(b["value_all"] / a["sf"] - 1) < 1e-4 and 0 < z[0]["volume_pct"] < 50, json.dumps(b))


def cases(root):  # two load cases, each hard on another body: every body names the case that governs it
    pd = make(root, "cases", *BAR, BASE, True); assert testkit.run("engine.py", pd, "faces", env={"ENGINE_LOCK": pd + ".lock"}).returncode == 0
    s = joined(pd); s.pop("loads"); s["mating_parts"][0]["criteria"]["sf_required"] = 1.5; s["regions"]["MID"] = {"plane": {"axis": "x", "at": 50}}
    s["bcs"] = [{"region": "X0", "dofs": [1]}, {"region": {"plane": {"axis": "y", "at": 0}, "body": "*"}, "dofs": [2]}, {"region": {"plane": {"axis": "z", "at": 0}, "body": "*"}, "dofs": [3]}]
    end = lambda f: {"type": "distributed", "region": "END", "vector": [f, 0, 0]}
    s["steps"] = [{"name": "pull", "loads": [end(10000)]}, {"name": "root", "loads": [end(2000), {"type": "distributed", "region": "MID", "vector": [18000, 0, 0]}]}]
    put(pd, s); r, res = solve(pd); P, M = res["parts"]["PART"], res["parts"]["SOLID_2"]; cond("the run passes", r.returncode == 0, f"exit {r.returncode}")
    cond("each body names its governing case", P["at"]["step"] == "root" and M["at"]["step"] == "pull", f"{P['at']} {M['at']}")
    chk("SOLID_2: safety factor in its case", M["sf"], 2, 2); chk("PART: stress in the other case", P["steps"]["pull"]["stress_max_MPa"], 50, 2)
    cond("the case values and the body's own number agree", P["steps"]["root"]["stress_max_MPa"] == P["stress_max_MPa"] > 95 and M["steps"]["root"]["stress_max_MPa"] < 25 and M["steps"]["pull"]["sf"] == M["sf"])
    rep = open(os.path.join(pd, "report.md"), encoding="utf-8").read(); cond("the report names the cases", " (root) |" in rep and "| SOLID_2 | pull (governs) |" in rep and "| SOLID_2 | root |" in rep)


def heat(root):  # a bar of two solids between rigid walls, 80 C hotter: E alpha dT in both, each body against its own yield strength at that temperature
    m = {"name": "bar", "E_MPa": 200000, "nu": 0.3, "conductivity_W_mK": 50, "expansion_per_K": 1.2e-5, "density_t_mm3": 7.85e-9}
    pd = make(root, "heat", *BAR, BASE, True); assert testkit.run("engine.py", pd, "faces", env={"ENGINE_LOCK": pd + ".lock"}).returncode == 0
    s = joined(pd); s.pop("loads"); s["analysis"] = "thermal_stress"; s["material"] = {**m, "by_temperature": [{"T_C": 20, "yield_MPa": 300}, {"T_C": 120, "yield_MPa": 225}]}
    s["mating_parts"][0].update(material={**m, "yield_MPa": 480}, criteria={"sf_required": 2})
    side = lambda a: {"region": {"plane": {"axis": a, "at": 0}, "body": "*"}, "dofs": ["xyz".index(a) + 1]}
    s["bcs"] = [side("x"), side("y"), side("z"), {"region": "END", "dofs": [1]}, {"region": {"box": {"x": [-1, 101]}, "body": "*"}, "temperature_C": 100}]
    put(pd, s); r, res = solve(pd); P, M = res["parts"]["PART"], res["parts"]["SOLID_2"]; cond("the run passes", r.returncode == 0, f"exit {r.returncode}")
    for n, p, y in (("PART", P, 240), ("SOLID_2", M, 480)): chk(f"{n}: stress", p["stress_max_MPa"], 192, 0.5); chk(f"{n}: safety factor at 100 C", p["sf"], y / 192, 0.5)
    V = json.load(open(os.path.join(pd, "viz", "fine.json"), encoding="utf-8"))["parts"]; chk("viz: PART safety factor", V["PART"]["sf"]["min"]["value"], 1.25, 0.5); chk("viz: SOLID_2 safety factor", V["SOLID_2"]["sf"]["min"]["value"], 2.5, 0.5)


def brittle(root):  # F / A in both halves, pulled with 50 MPa and pushed with 180: cast iron is held against 250 in tension and 840 in compression, the body beside it against its own strength
    iron = {"name": "iron", "E_MPa": 110000, "nu": 0.165, "brittle": True, "Sut_MPa": 250, "Suc_MPa": 840}; end = lambda f: {"type": "distributed", "region": "END", "vector": [f, 0, 0]}
    base = make(root, "iron_b", *BAR, BASE, True); assert testkit.run("engine.py", base, "faces", env={"ENGINE_LOCK": base + ".lock"}).returncode == 0
    s = joined(base); s.pop("loads"); s["steps"] = [{"name": "pull", "loads": [end(10000)]}, {"name": "push", "loads": [end(-36000)]}]; s["mating_parts"][0].update(material=iron, criteria={"sf_required": 5})
    s["bcs"] = [{"region": "X0", "dofs": [1]}, {"region": {"plane": {"axis": "y", "at": 0}, "body": "*"}, "dofs": [2]}, {"region": {"plane": {"axis": "z", "at": 0}, "body": "*"}, "dofs": [3]}]
    t = copy.deepcopy(s); t["material"] = {**{k: v for k, v in iron.items() if k != "Suc_MPa"}, "Sut_MPa": 300}; t["mating_parts"][0].update(material={**ALU, "yield_MPa": 270}, criteria={"sf_required": 1.4})
    other = os.path.join(root, "iron_a"); shutil.copytree(base, other); put(base, s); put(other, t)
    with ThreadPoolExecutor(2) as ex: (r1, one), (r2, two) = ex.map(solve, (base, other))
    P, M = one["parts"]["PART"], one["parts"]["SOLID_2"]; cond("iron SOLID_2 fails its 5, steel PART passes", r1.returncode == 1 and M["pass"] is False and P["pass"] is True and one["pass"] is False, f"exit {r1.returncode}")
    chk("iron SOLID_2: safety factor, pushed", M["sf"], 840 / 180, 1); chk("iron SOLID_2: safety factor, pulled", M["steps"]["pull"]["sf"], 5, 1); chk("iron SOLID_2: strength / stress", M["strength_MPa"] / M["stress_max_MPa"], M["sf"], 0.001)
    cond("iron SOLID_2: compression governs, in push", M["governs"] == "compression" and M["at"]["step"] == "push", f"{M['governs']} {M['at']}"); chk("steel PART beside it: von Mises against yield", P["sf"], 350 / 180, 1); cond("steel PART carries no brittle rule", "rule" not in P)
    rep = open(os.path.join(base, "report.md"), encoding="utf-8").read(); cond("the report says the rule of SOLID_2", "(brittle rule, compression)" in rep and "SOLID_2: Brittle material" in rep)
    P, M = two["parts"]["PART"], two["parts"]["SOLID_2"]; chk("iron PART without Suc: compression against Sut", P["sf"], 300 / 180, 1); chk("iron PART: its own number and the run's agree", P["sf"], two["sf"]["value"], 0.5); chk("aluminium SOLID_2 beside it", M["sf"], 270 / 180, 1); cond("both pass", r2.returncode == 0, f"exit {r2.returncode}")
    for n, pd, w in (("iron SOLID_2", base, (350 / 180, 840 / 180)), ("iron PART", other, (300 / 180, 270 / 180))):
        V = [json.load(open(os.path.join(pd, "viz", f), encoding="utf-8")) for f in sorted(os.listdir(os.path.join(pd, "viz"))) if f.startswith("fine") and f.endswith(".json")]; V = [v for v in V if (v.get("parts") or {}).get("PART", {}).get("sf")]
        for b, x in zip(("PART", "SOLID_2"), w): chk(f"picture, {n}: {b} safety factor", min(v["parts"][b]["sf"]["min"]["value"] for v in V), x, 1)
        chk(f"picture, {n}: lowest drawn safety factor", min(min(v["fields"]["sf"]) for v in V), min(w), 1)


def rules(root):  # nothing here solves: what is said about solids nobody picked, and what is refused
    s = {k: v for k, v in BASE.items() if k not in ("part_solid", "mating_parts")}; s["regions"] = {**BASE["regions"], "END": {"plane": {"axis": "x", "at": 100}}}
    pd = make(root, "two", *BAR, s, True); r = testkit.run("engine.py", pd, "faces", env={"ENGINE_LOCK": pd + ".lock"}); assert r.returncode == 0
    cond("reading the STEP says there are 2 solids that touch", "2 solids and they touch" in r.stdout, r.stdout[-300:].strip())
    n = assembly.notice(pd, {}, 2); cond("nobody picked: said", n and n["count"] == 2 and n["touch"] is True and n["treated"] is False, json.dumps(n))
    r = testkit.run("engine.py", pd, env={"ENGINE_LOCK": pd + ".lock"}); cond("a run of touching solids nobody picked stops and says why", r.returncode == 2 and "2 solids that touch" in r.stdout + r.stderr, f"exit {r.returncode}")
    n = assembly.notice(pd, {k: v for k, v in BASE.items() if k != "mating_parts"}, 2); cond("a solid no body uses: said", n and n.get("unused") == [2], json.dumps(n))
    n = assembly.notice(pd, BASE, 2); cond("touching bodies without a connection: said", n and "No connection joins PART and SOLID_2" in n["note"], json.dumps(n))
    ok = joined(pd); mine = ok["regions"]["PART_TO_SOLID_2"]["faces"][0]; other = ok["regions"]["SOLID_2_TO_PART"]["faces"][0]
    def refused(label, edit, want):
        s = copy.deepcopy(ok); edit(s); r = testkit.run("engine.py", pd, "check", stdin=json.dumps(s)); out = r.stdout + r.stderr
        cond(label, r.returncode == (5 if want else 0) and want in out, f"exit {r.returncode} {out.strip()[-260:]}")
    refused("the proposal is a valid setup", lambda s: None, "")
    refused("solid 3 of 2", lambda s: s["mating_parts"][0].update(solid=3), "solid 3 does not exist")
    refused("two bodies on one solid", lambda s: s["mating_parts"][0].update(solid=1), "is both PART and SOLID_2")
    refused("solid without part_solid", lambda s: s.pop("part_solid"), "part_solid")
    refused("a face of the other solid", lambda s: s["regions"]["PART_TO_SOLID_2"].update(faces=[other]), f"face {other} is not on PART")
    refused("a body without a material", lambda s: [s["mating_parts"][0].pop(k) for k in ("material", "criteria")], "SOLID_2: no material chosen")
    refused("topology of one solid", lambda s: s.update(topology={"volume_fraction": 0.5}), "topology cannot shape one solid")
    w = "\n".join(assembly.words(pd, {})); cond("the words name the faces and the gap", f"solid 1 face {mine} and solid 2 face {other} (Plane): touches, 200 mm2" in w and '"bonded"' in w, w[-700:])
    pd = make(root, "gap", BAR[0], BAR[1].replace("Pos(50", "Pos(50.3"), BASE, True); testkit.run("engine.py", pd, "faces", env={"ENGINE_LOCK": pd + ".lock"}); A = assembly.survey(pd, {})
    cond("solids 0.3 mm apart: the gap is found, nothing is proposed", not A["touch"][0]["touch"] and abs(A["touch"][0]["gap_mm"] - 0.3) < 1e-6 and not assembly.propose(A)["connections"], json.dumps(A["touch"])[:300])


def solids(root):
    """A STEP with several solids nobody has spoken about: what is said, the one call that settles it, and the check that waits for it."""
    top = f"Pos(5, 5, 10) * Box(10, 10, 10, {CORNER})"; pd = make(root, "stack", f"Box(40, 20, 10, {CORNER})", top, {}, True); src = os.path.join(pd, "cad", "part.py")
    def read(*solids_):
        with open(src, "w", encoding="utf-8") as f: f.write("from build123d import *\npart = Compound([" + ", ".join(solids_) + "])\n")
        r = testkit.run("engine.py", pd, "faces", env={"ENGINE_LOCK": pd + ".lock"}); assert r.returncode == 0, r.stderr[-400:]
        return assembly.survey(pd, {})
    a = f"Box(40, 20, 10, {CORNER})"; A = read(top, a); F = {s["solid"]: s["faces"] for s in A["solids"]}; face = lambda k, z: next(i for i in F[k] if abs(faces[i]["centroid"][2] - z) < 1e-6)
    with open(os.path.join(pd, "cad", "faces.json"), encoding="utf-8") as f: faces = {x["id"]: x for x in json.load(f)}
    c = assembly.choice(A, {}); cond("two blocks on each other: one sentence", c["open"] and c["text"] == "This file has 2 solids. They touch, but nothing joins them yet.", c["text"])
    su = {"material": STEEL, "bcs": [{"region": {"faces": [face(2, 0)]}, "dofs": [1, 2, 3]}], "loads": [{"type": "force", "vector": [0, 0, -100], "region": {"faces": [face(1, 20)]}}], "mesh": {"size_mm": 5}, "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}}
    put(pd, su); cond("a check of it waits for the answer", "2 solids" in assembly.undecided(pd, su), assembly.undecided(pd, su)); cond("not when each is held", not assembly.undecided(pd, {**su, "bcs": [{"region": {"faces": [face(1, 20), face(2, 0)]}, "dofs": [1, 2, 3]}]}))
    s, said = assembly.settle(su, A); m = s["mating_parts"]; cond("the largest is the Part, the other a body with its material, and no screw goes through, so they are joined", s["part_solid"] == 2 and [x["solid"] for x in m] == [1] and m[0]["material"]["name"] == "steel" and [x["type"] for x in s["connections"]] == ["bonded"] and "2 parts now. 1 pair joined firmly." in said, said)
    b = assembly.settle(su, A, None, {"1-2": "contact"})[0]; cond("on each other when that is said", [(x["type"], x.get("friction")) for x in b["connections"]] == [("contact", 0.15)], json.dumps(b["connections"])); cond("frequencies and heat start with a bond", all(assembly.settle({**su, "analysis": k}, A)[0]["connections"][0]["type"] == "bonded" for k in ("modal", "thermal")))
    cond("support and load stay on their faces", s["bcs"][0]["region"]["faces"] == su["bcs"][0]["region"]["faces"] and s["loads"][0]["region"] == {"faces": [face(1, 20)], "body": m[0]["name"]}, json.dumps([s["bcs"], s["loads"]])); cond("the setup that came in is not changed", "part_solid" not in su and su["loads"][0]["region"] == {"faces": [face(1, 20)]})
    put(pd, s); r = testkit.run("engine.py", pd, "check", stdin=json.dumps(s)); cond("the engine takes it", r.returncode == 0 and not assembly.undecided(pd, s), (r.stdout + r.stderr)[-300:])
    r = testkit.run("engine.py", pd, "preview", env={"ENGINE_LOCK": pd + ".lock"}); cond("and the first look solves it and draws it", r.returncode == 0, (r.stdout + r.stderr)[-300:])
    # measured beside the work: the same answers, and whoever waits for them measures nothing again
    kept = [os.path.join(pd, "cad", f) for f in ("gaps.json", "assembly.json")]; clear = lambda: [os.path.exists(f) and os.remove(f) for f in kept]; clear(); own = assembly._measured(s, pd), assembly.survey(pd, s); clear(); look, assembly._look = assembly._look, None
    try: assembly.beside(pd, s); got = assembly._measured(s, pd), assembly.survey(pd, s)
    finally: assembly._look = look
    assembly.arrived(pd); one = assembly._BESIDE[os.path.abspath(pd)]; assembly.beside(pd, s); cond("measured in a process beside the work: the same, once", json.dumps(got) == json.dumps(own) and bool(own[0][2]) and assembly._BESIDE[os.path.abspath(pd)] is one, json.dumps([got[0], own[0]])[:300])
    s, said = assembly.settle(su, A, 1); cond("only one: the other and what was on it are gone", s["part_solid"] == 1 and not s.get("mating_parts") and not s.get("connections") and s["bcs"] == [] and len(s["loads"]) == 1, said)
    c = assembly.choice(read(a, f"Pos(100, 0, 0) * {a}"), {}); cond("none touch: said", c["open"] and "None of them touch" in c["text"], c["text"]); c = assembly.choice(read(a, f"Pos(20, 10, 5) * {a}"), {}); cond("solids that run into each other: said, not joined", c["overlap"] and "run into each other" in c["text"], c["text"])
    # screws drawn at their full size in a core hole: the smaller of each pair starts left out, and what it held is joined firmly
    rod = lambda x, z, d, h: f"Pos({x}, 15, {z}) * Cylinder({d / 2}, {h}, align=(Align.CENTER, Align.CENTER, Align.MIN))"; B_ = lambda z, h, d: f"(Pos(0, 0, {z}) * Box(60, 30, {h}, {CORNER}) - {rod(15, z, d, h)} - {rod(45, z, d, h)})"; screw = lambda x: f"({rod(x, 2, 6, 18)} + {rod(x, 20, 10, 6)})"
    A3 = read(B_(0, 12, 5), B_(12, 8, 6.6), screw(15), screw(45)); c = assembly.choice(A3, {}); cond("a screw in its thread: the screws start left out, and it says why", c["overlap"] and c["out"] == [3, 4] and sorted(c["into"]) == [[1, 3], [1, 4]] and "as a screw does in its thread" in c["text"] and c["holds"].get(3) == [[1, 2]], json.dumps([c["text"], c["out"], c["into"], c["holds"], A3["apart"]]))
    s, said = assembly.settle({"material": STEEL}, A3, None, {"1-2": "bonded"}, c["out"]); cond("the two plates are the parts, joined", s["part_solid"] == 1 and [m["solid"] for m in s["mating_parts"]] == [2] and [x["type"] for x in s["connections"]] == ["bonded"], json.dumps(s)); cond("and what is left out is said", "Left out: Solid 3 and Solid 4. The parts they held are joined firmly." in said, said)
    n = assembly.notice(pd, s, 4); cond("in the result too, with what a firm joint does not tell", "Left out: Solid 3 and Solid 4" in n["note"] and "cannot slide or open here" in n["firm"], json.dumps(n)); n = assembly.settle({"material": STEEL}, A3, None, {"1-2": "contact"}, c["out"])[1]; cond("lying on each other: nothing presses them together", "nothing presses them together" in n, n)
    # the same screws in holes of their size stay in: the plates they press together lie on each other, and so it is with a bolt and its nut in holes with air. An axle that carries two rings presses nothing
    rings = lambda x: f"(Pos({x}, 0, 0) * Rot(0, 90, 0) * (Cylinder(12, 10) - Cylinder(5, 10)))"; pairs = lambda A_: {tuple(x["pair"]) for x in assembly.choice(A_, {})["pairs"] if x["as"] == "contact"}
    A4 = read(B_(0, 12, 6), B_(12, 8, 6), screw(15), screw(45)); cond("only the pair the screws press together lies on each other", pairs(A4) == {(1, 2)}, json.dumps(assembly.choice(A4, {})["pairs"])); s, said = assembly.settle({"material": STEEL}, A4); cond("and one line counts them", "4 parts now. " in said and "pairs joined firmly, 1 lies on each other." in said, said)
    s = assembly.settle({"material": STEEL}, A4, None, None, [3, 4])[0]; cond("without the screws nothing presses them: joined", [x["type"] for x in s["connections"]] == ["bonded"], json.dumps(s["connections"]))
    A4 = read(B_(0, 12, 6.6), B_(12, 8, 6.6), f"({rod(15, -8, 6, 28)} + {rod(15, 20, 10, 6)})", f"({rod(15, -5, 10, 5)} - {rod(15, -5, 6, 5)})"); cond("a bolt with a nut, with air around it", pairs(A4) == {(1, 2)}, json.dumps(assembly.choice(A4, {})["pairs"]))
    A4 = read("Rot(0, 90, 0) * Cylinder(5, 80)", rings(-5), rings(5)); cond("two rings on an axle are joined", len(assembly.choice(A4, {})["pairs"]) == 3 and not pairs(A4), json.dumps(assembly.choice(A4, {})["pairs"]))
    c = assembly.choice(read(a, f"Pos(10, 0, 0) * {a}", f"Pos(0, 20, 0) * {a}"), {}); cond("half of a solid in another one is a fault, with the names and the share", c["out"] == [] and "Solid 1 and Solid 2 run into each other: 75 %" in c["text"] and "fault in the drawing" in c["text"], c["text"])
    # chosen again after the setup was worked on: only what is left out goes
    A3 = read(a, f"Pos(0, 0, 10) * {a}", f"Pos(0, 0, 20) * {a}"); F3 = {x["solid"]: x["faces"] for x in A3["solids"]}; s = assembly.settle({"material": STEEL, "mesh": {"size_mm": 5}, "bcs": [{"region": {"faces": F3[1][:1]}, "dofs": [1, 2, 3]}], "loads": [{"name": "top", "type": "force", "vector": [0, 0, -9], "region": {"faces": F3[3][:1]}}, {"name": "mid", "type": "force", "vector": [0, 0, -9], "region": {"faces": F3[2][:1]}}]}, A3, None, {"1-2": "contact", "2-3": "contact"})[0]
    s["mating_parts"][0]["material"] = {**STEEL, "name": "other"}; next(x for x in s["connections"] if x["name"] == "PART_SOLID_2" or x["name"] == "SOLID_2_PART")["friction"] = 0.4; t, said = assembly.settle(s, A3, None, None, [3]); cond("a part that stays keeps its material, its joint and its load", t["mating_parts"] == [s["mating_parts"][0]] and [x["friction"] for x in t["connections"]] == [0.4] and [x["name"] for x in t["loads"]] == ["mid"] and not any("SOLID_3" in k for k in t["regions"]) and "it sat on a solid that is left out: top" in said, json.dumps([t, said]))
    u = assembly.settle(t, A3, None, {"1-2": "contact", "2-3": "contact"})[0]; cond("and the one that comes back is joined again", [m["name"] for m in u["mating_parts"]] == ["SOLID_2", "SOLID_3"] and len(u["connections"]) == 2 and sorted(x["friction"] for x in u["connections"]) == [0.15, 0.4], json.dumps(u["connections"])); put(pd, u); r = testkit.run("engine.py", pd, "check", stdin=json.dumps(u)); cond("the engine takes it", r.returncode == 0, (r.stdout + r.stderr)[-300:])
    t = assembly.settle(s, A3, None, None, [1])[0]; cond("without the first part another one is the Part, on its own faces", t["part_solid"] == 2 and t["material"]["name"] == "other" and [m["solid"] for m in t["mating_parts"]] == [3] and t["loads"][1]["region"] == {"faces": F3[2][:1]}, json.dumps(t))
    w = [f"n({b}, {t!r})" for b, t in ((a, "Clamp"), (f"Pos(0, 0, 10) * {a}", "M5 screw"), (f"Pos(0, 0, 20) * {a}", "M5 screw"), (f"Pos(0, 0, 30) * {a}", ""))]
    with open(src, "w", encoding="utf-8") as f: f.write("from build123d import *\ndef n(s, t): s.label = t; return s\npart = Compound(children=[" + ", ".join(w) + "])\n")
    r = testkit.run("engine.py", pd, "faces", env={"ENGINE_LOCK": pd + ".lock"}); assert r.returncode == 0, r.stderr[-400:]
    N_ = assembly.survey(pd, {}); shown = [x["name"] for x in assembly.choice(N_, {})["solids"]]; cond("solids have the names the CAD gave them", shown == ["Clamp", "M5 screw 1", "M5 screw 2", "Solid 4"], json.dumps([shown, [x.get("name") for x in N_["solids"]]]))
    s, said = assembly.settle({"material": STEEL}, N_, None); cond("and so do the parts", {m["name"] for m in s["mating_parts"]} < {"CLAMP", "M5_SCREW_1", "M5_SCREW_2", "SOLID_4"} and len(s["mating_parts"]) == 3, json.dumps(s["mating_parts"])[:300])
    n = assembly.MANY; c = assembly.choice(read(*(f"Pos({i * 10}, 0, 0) * Box(10, 10, 10, {CORNER})" for i in range(n))), {}); cond(f"{n} solids: the number is in the text", f"A check of {n} parts takes long" in c["text"], c["text"])
    w = assembly.drift_words(*(f"P{i}" for i in range(5))); cond("five loose bodies: one sentence", w.startswith("Nothing holds P0, P1, P2 and 2 more: they have"), w)


CASES = {"bonded": bonded, "corner": corner, "contact": contact, "bolt": bolt, "pin": pin, "forces": forces, "verdict": verdict, "leave": leave, "cases": cases, "heat": heat, "brittle": brittle, "rules": rules, "solids": solids}
if __name__ == "__main__":
    for name in sys.argv[1:] or CASES:
        print(f"{name}:", flush=True); tmp = tempfile.mkdtemp(prefix="asm-")
        try: CASES[name](tmp)
        except Exception as ex: cond(f"{name} ran", False, f"{type(ex).__name__}: {ex}")
        finally: shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if fails else 0)
