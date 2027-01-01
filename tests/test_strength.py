"""The brittle rule (strength.py): a cast-iron bar 10 x 10 x 100 mm, judged at mid length, where the stress is known by hand.
Pull 10 kN = 100 MPa: 250 / 100 = 2.5. Push 30 kN = 300 MPa: 840 / 300 = 2.8, where von Mises against yield (165 MPa) says 0.55. Bend 500 N at the end = +-150 MPa: 1.667.
The fibre rule: a ply pulled at 0 to 90 degrees to its fibres, pushed, sheared, bent as a sheet and as one body of an assembly, each against the closed formula.
Usage (from app/): pixi run python tests/test_strength.py [rule | fibre_rule | refused | fibre_refused | solve | fibre_solve]   Exit 1 on any failure."""
import json, os, sys, tempfile
import testkit
from testkit import FAIL, shown as check
import contract, materials, strength  # noqa: E402
import numpy as np


pl = lambda a, v: {"plane": {"axis": a, "at": v}}
force = lambda *v: {"type": "force", "region": "TOP", "vector": list(v)}
PART = "from build123d import Align, Box\npart = Box(10, 10, 100, align=(Align.CENTER, Align.CENTER, Align.MIN))\n"
MID = {"box": {"x": [-6, 6], "y": [-6, 6], "z": [47, 53]}}
BASE = {"analysis": "static", "material": {"name": "cast iron"}, "mesh": {"size_mm": 4}, "regions": {"BOT": pl("z", 0), "TOP": pl("z", 100), "MID": MID}, "bcs": [{"region": "BOT", "dofs": [1, 2, 3]}],
        "probes": {"vm": {"region": "MID", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": 2}}


def run(tmp, name, su, part=PART):
    pd = os.path.join(tmp, name); os.makedirs(os.path.join(pd, "cad"), exist_ok=True)
    open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8").write(part); json.dump(su, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8"))
    r = testkit.run("engine.py", pd); p = os.path.join(pd, "results.json")
    return r, json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}, pd


def solve():
    ductile = {"E_MPa": 110000, "nu": 0.25, "yield_MPa": 165, "density_t_mm3": 7.2e-9}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for name, su, want, gov in (("pull", {"loads": [force(0, 0, 10000)]}, 2.5, "tension"), ("push", {"loads": [force(0, 0, -30000)]}, 2.8, "compression"), ("push_yield", {"loads": [force(0, 0, -30000)], "material": ductile}, 0.55, None),
                                    ("bend", {"loads": [force(500, 0, 0)]}, 250 / (500 * 53 * 6 / 1000), "tension"), ("steps", {"steps": [{"name": "pull", "loads": [force(0, 0, 10000)]}, {"name": "push", "loads": [force(0, 0, -36000)]}]}, 840 / 360, "compression"),
                                    ("large", {"loads": [force(0, 0, 10000)], "nonlinear": {"large_deflection": True}}, 2.5, "tension"),
                                    ("unknown", {"loads": [force(500, 0, -30000)], "material": {"name": "my iron", "E_MPa": 110000, "nu": 0.25, "brittle": True, "Sut_MPa": 250}}, 250 / 460, "compression")):
            r, d, pd = run(tmp, name, {**BASE, **su}); sf = d.get("sf") or {}; v = sf.get("value")
            check(f"{name}: safety factor", v and abs(v / want - 1) < 0.03, f"{v} against {want}, exit {r.returncode}, {d.get('change_pct')}" + ("" if sf else (r.stdout + r.stderr)[-1500:]))
            check(f"{name}: rule", sf.get("rule") == ("yield" if gov is None else "brittle") and sf.get("governs") == gov, {k: x for k, x in sf.items() if k.endswith("MPa") or k in ("rule", "governs", "pass", "step")})
            rep = open(os.path.join(pd, "report.md"), encoding="utf-8").read() if sf else ""; q = [x for x in rep.splitlines() if x.startswith(("Safety", "Brittle", "Material"))]
            check(f"{name}: report", ("Brittle material" in rep and "= tensile strength 250" in rep) if gov else "= yield 165" in rep, q)
            if name == "unknown": check("unknown: the missing compressive strength is said", "compressive strength is not given" in rep)
            if name == "pull":
                su2 = {**BASE, **su, "material": {"name": "cast iron", "Sut_MPa": 200}}; r, d, _ = run(tmp, name, su2)
                check("a new tensile strength is judged without a new solve", d.get("reused") is True and abs(d["sf"]["value"] / 2.0 - 1) < 0.03, (d.get("reused"), (d.get("sf") or {}).get("value")))


def rule():
    m = {"brittle": True, "Sut_MPa": 250, "Suc_MPa": 840}; S = np.array([[100, 0, 0, 0, 0, 0], [0, -420, 0, 0, 0, 0], [0, 0, 0, 80, 0, 0], [-50, -50, -50, 0, 0, 0]], float)
    check("equivalent stress", np.allclose(strength.equivalent(S, m), [100, 125, 80, 50 * 250 / 840]), strength.equivalent(S, m).round(3).tolist())
    check("without Suc the compression is held against Sut", np.allclose(strength.equivalent(S, {"brittle": True, "Sut_MPa": 250}), [100, 420, 80, 50]))
    check("a ductile material keeps von Mises", np.allclose(strength.equivalent(S, {"yield_MPa": 250}), [100, 420, 80 * 3 ** .5, 0]) and strength.limit({"yield_MPa": 250, "Sut_MPa": 400}) == 250)
    check("library lines", all("BRITTLE" in q and "yield None" not in q for q in materials.table().splitlines() if q.startswith(("EN-GJL-250:", "A48-40:"))), [q[:200] for q in materials.table().splitlines() if q.startswith("EN-GJL")])


PLY = {"1_tension": 1995.8, "1_compression": 1397.6, "2_tension": 63.9, "2_compression": 267.9, "12_shear": 91.6}
FULL = {**PLY, "3_tension": 63.9, "3_compression": 267.9, "13_shear": 91.6, "23_shear": 63.9}


def factor(s1, s2, t12, X=PLY):  # the closed formula in the plane 1-2, written apart from strength.py: the lower of maximum stress and Tsai-Wu
    a, b, c, d, s = (X[k] for k in ("1_tension", "1_compression", "2_tension", "2_compression", "12_shear"))
    one = min((a if s1 > 0 else b) / abs(s1) if s1 else 1e9, (c if s2 > 0 else d) / abs(s2) if s2 else 1e9, s / abs(t12) if t12 else 1e9)
    A = s1 ** 2 / (a * b) + s2 ** 2 / (c * d) + t12 ** 2 / s ** 2 - s1 * s2 / (a * b * c * d) ** 0.5; B = s1 * (1 / a - 1 / b) + s2 * (1 / c - 1 / d)
    return min(one, max(np.roots([A, B, -1]).real))


def off_axis(p, deg): c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); return factor(p * c * c, p * s * s, -p * c * s)


def fibre_rule():
    m = {"orthotropic": {}, "strength_MPa": FULL}; X = np.zeros((1, 3)); sf = lambda S, m, at: strength.limit(m, at.sheet) / strength.equivalent(np.array([S], float), m, at)[0]
    for deg in (0, 15, 30, 45, 90):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); m_ = {**m, "direction": {"x": [c, s, 0], "y": [-s, c, 0]}}; at = strength.axes(m_, X)
        for p in (100, -100): check(f"{p:+d} MPa at {deg} degrees", abs(sf([p, 0, 0, 0, 0, 0], m_, at) / off_axis(p, deg) - 1) < 1e-9, sf([p, 0, 0, 0, 0, 0], m_, at))
    at = strength.axes(m, X)
    for S, k in (([0, 0, 50, 0, 0, 0], "3_tension"), ([0, 0, 0, 0, 0, -50], "13_shear"), ([0, 0, 0, 0, 50, 0], "23_shear")): check("alone: " + k, abs(sf(S, m, at) * 50 / FULL[k] - 1) < 1e-9)
    S = np.array([[30, 12, -40, 9, -7, 21]], float); check("the factor is on the load: twice the load, half the factor", abs(sf(S[0], m, at) / sf(2 * S[0], m, at) - 2) < 1e-9)
    d = strength.detail([(np.array([[0, 45, 0, 0, 0, 0]], float), None)], np.array([True]), 0, 0, m, at); check("what governs", (d["direction"], d["governs"], d["ply_strength_MPa"]) == ("2", "tension", 63.9), d)
    q = {**m, "direction": {"axis": [0, 0, 2], "center": [1, 0, 0]}}; at = strength.axes(q, np.array([[1, 5, 3], [4, 0, 0], [1, 0, 7]], float))
    check("round an axis: 1 radial, 2 around, 3 along", np.allclose(at.R[0], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) and np.allclose(at.R[1], np.eye(3)) and np.allclose(at.R[2] @ at.R[2].T, np.eye(3)))
    c = np.sqrt(.5); P = np.array([[0, 0, 0], [2 * c, 0, 2 * c], [0, 2, 0], [c, 0, c], [c, 1, c], [0, 1, 0]]); T = np.arange(6)[None]
    check("a tilted sheet: 1 is laid into it", np.allclose(strength.axes(m, P, T).R[:, 0], [c, 0, c]) and np.allclose(np.abs(strength.axes(m, P, T).R[:, 1]), [0, 1, 0]))
    check("a sheet that 1 stands on: 3 is laid into it", np.allclose(np.abs(strength.axes({**m, "direction": {"x": [-c, 0, c], "y": [0, 1, 0]}}, P, T).R[:, 0]), [c, 0, c]))
    check("a strength is missing", strength.limit({**m, "strength_MPa": PLY}) is None and strength.limit({**m, "strength_MPa": PLY}, True) == 63.9)


def refused():
    ok = lambda **k: contract.check_setup({**BASE, "loads": [force(0, 0, 1)], **k, "material": materials.fill(k.get("material", BASE["material"]))})
    check("the base setup passes", ok() == [], ok())
    I = {"name": "x", "E_MPa": 1e5, "nu": .25, "brittle": True}
    for name, k in (("no Sut", {"material": I}), ("mean probe", {"probes": {"vm": {**BASE["probes"]["vm"], "reduce": "mean"}}}), ("plasticity", {"nonlinear": {"plasticity": True}}), ("brittle as text", {"material": {**I, "brittle": "yes"}}), ("negative Suc", {"material": {**I, "Sut_MPa": 250, "Suc_MPa": -840}})):
        check("refused: " + name, ok(**k) != [], ok(**k))



def fibre_refused():
    lib = materials.fill("carbon-epoxy-AS4-8552"); no = {k: v for k, v in lib.items() if k != "strength_MPa"}
    ok = lambda **k: contract.check_setup({**BASE, "loads": [force(0, 0, 1)], "material": lib, **k})
    check("the library ply passes, a sheet with five strengths too", ok() == [] and ok(shell={"faces": [1], "thickness_mm": 2}, material={**no, "strength_MPa": PLY}) == [], ok())
    e = ok(material=no); check("no strengths: one sentence names all nine", len(e) == 1 and all(k in e[0] for k in FULL), e)
    e = ok(material={**no, "yield_MPa": 2000}); check("a yield strength does not stand in", len(e) == 1 and "1_tension" in e[0], e)
    e = ok(material={**no, "strength_MPa": PLY}); check("a solid with the five of a sheet: only the missing four", len(e) == 1 and "3_tension" in e[0] and "2_tension" not in e[0], e)
    e = ok(material=no, criteria={}); check("no safety factor asked: no strengths needed", e == [], e)
    for name, k, w in (("unknown key", {"material": {**no, "strength_MPa": {**FULL, "12_shear_5pct": 90}}}, "12_shear_5pct"), ("negative strength", {"material": {**no, "strength_MPa": {**FULL, "2_compression": -267.9}}}, "2_compression"), ("strengths of a metal", {"material": {**materials.fill("A36"), "strength_MPa": PLY}}, "only read with"),
                       ("large deflection", {"nonlinear": {"large_deflection": True}}, "large_deflection"), ("random", {"analysis": "random", "loads": [], "modes": 5, "random": {"psd_g2_Hz": [[20, .01], [2000, .01]], "direction": [0, 0, 1]}, "damping": {"ratio": .02}}, "random"), ("mean probe", {"probes": {"vm": {**BASE["probes"]["vm"], "reduce": "mean"}}}, "stress_probe"), ("fatigue", {"fatigue": {"Sf_MPa": 100}}, "fatigue")):
        e = ok(**k); check("refused: " + name, any(w in x for x in e), e)



CUBE = "from build123d import Align, Box\npart = Box(10, 10, 10, align=(Align.MIN, Align.MIN, Align.MIN))\n"  # one stress in the whole coupon, so any mesh is exact
SHEET = "from build123d import Align, Box\npart = Box(200, 40, 2, align=(Align.MIN, Align.CENTER, Align.MIN))\n"
BAR2 = "from build123d import Align, Box, Compound, Pos\nb = Box(10, 10, 50, align=(Align.CENTER, Align.CENTER, Align.MIN))\npart = Compound([b, Pos(0, 0, 50) * b])\n"


def turned(deg): c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); return {"x": [c, s, 0], "y": [-s, c, 0]}


def fibre_solve():
    ply = lambda d: {"name": "carbon-epoxy-AS4-8552", "direction": d}; pt = lambda *p: {"point": list(p)}; far = -1e4 * np.array([np.cos(np.pi / 6), .5, 0])
    face = lambda p, q=0: [{"type": "pressure", "region": r, "p_MPa": -v} for r, v in (("X0", p), ("XE", p), ("Y0", q), ("YE", q)) if v]
    cube = lambda d, loads: {"analysis": "static", "material": ply(d), "mesh": {"size_mm": 5}, "regions": {"X0": pl("x", 0), "XE": pl("x", 10), "Y0": pl("y", 0), "YE": pl("y", 10), "O": pt(0, 0, 0), "PX": pt(10, 0, 0), "PY": pt(0, 10, 0)},
                             "bcs": [{"region": "O", "dofs": [1, 2, 3]}, {"region": "PX", "dofs": [2, 3]}, {"region": "PY", "dofs": [3]}], **loads, "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": .3}}
    sheet = lambda f, m, near=5: {"analysis": "static", "material": m, "mesh": {"size_mm": 5}, "shell": {"faces": [6], "thickness_mm": 2}, "regions": {"HELD": {"box": {"x": [-.1, .1]}}, "TIP": {"box": {"x": [199.9, 200.1]}}}, "bcs": [{"region": "HELD", "dofs": [1, 2, 3, 4, 5, 6]}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, f]}],
                               "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": 1.5, "exclude": [{"region": "HELD", "distance_mm": near}]}}
    across = {"x": [0, 1, 0], "y": [-1, 0, 0]}; iron = {"name": "iron", "E_MPa": 110000, "nu": .25, "brittle": True, "Sut_MPa": 60, "Suc_MPa": 240}; root = 6 * 195 / (40 * 2 ** 2 / 6); far_ = 6 * 160 / (40 * 2 ** 2 / 6)  # the bending stress 5 and 40 mm from the held edge (nearer than that the support, which keeps the iron from getting narrower, adds to it)
    s45 = np.sqrt(.5); half = lambda n, **k: {"name": n, **k}
    two = {**BASE, "material": {"name": "A36"}, "mating_parts": [half("PLY", solid=2, material=ply({"x": [s45, 0, s45], "y": [0, 1, 0]}), criteria={"sf_required": .3, "exclude": [{"box": {"z": [49, 75]}}]})], "part_solid": 1, "connections": [{"name": "glue", "type": "bonded", "a": pl("z", 50), "b": {"body": "PLY", **pl("z", 50)}}],
           "bcs": [{"region": "BOT", "dofs": [1, 2, 3]}], "loads": [{"type": "pressure", "region": {"body": "PLY", **pl("z", 100)}, "p_MPa": -100}]}
    cases = [*((f"pull at {d} degrees", CUBE, cube(turned(d), {"loads": face(100)}), off_axis(100, d), .02) for d in (0, 15, 30, 45, 90)), ("push at 30 degrees", CUBE, cube(turned(30), {"loads": face(-100)}), off_axis(-100, 30), .02), ("shear alone", CUBE, cube(turned(45), {"loads": face(60, -60)}), 91.6 / 60, .02),
             ("1 radial from a far axis", CUBE, cube({"axis": [0, 0, 1], "center": far.tolist()}, {"loads": face(100)}), off_axis(100, 30), .02), ("steps", CUBE, cube(turned(30), {"steps": [{"name": "push", "loads": face(-100)}, {"name": "pull", "loads": face(100)}]}), off_axis(100, 30), .02),
             ("sheet bent down", SHEET, sheet(-6, ply(across)), factor(0, root, 0), .05), ("sheet bent up", SHEET, sheet(6, ply(across)), factor(0, root, 0), .05), ("sheet of iron bent down", SHEET, sheet(-6, iron, 40), 60 / far_, .05), ("sheet of iron bent up", SHEET, sheet(6, iron, 40), 60 / far_, .05), ("one body of two", BAR2, two, off_axis(100, 45), .02)]
    pick = sys.argv[2:]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for i, (name, part, su, want, tol) in enumerate(cases):
            if pick and not any(w in name for w in pick): continue
            r, d, pd = run(tmp, f"f{i}", su, part); b = (d.get("parts") or {}).get("PLY"); sf = d.get("sf") or {}; v = b and b.get("sf") or (sf.get("value") if not b else None); q = b or sf
            check(f"{name}: safety factor", v and abs(v / want - 1) < tol, f"{v} against {want:.4g}, exit {r.returncode}" + ("" if v else (r.stdout + r.stderr)[-1500:]))
            if not v: continue
            check(f"{name}: what governs", q.get("rule") == ("brittle" if "iron" in name else "fibre"), {k: q.get(k) for k in ("governs", "direction", "criterion", "ply_stress_MPa", "sf_max_stress", "sf_tsai_wu", "step", "pass")})
            x = json.load(open(os.path.join(pd, "viz", "fine.json"), encoding="utf-8")); e = (x.get("parts") or {}).get("PLY") or x.get("extremes") or {}; e = ((e.get("sf") or {}).get("min") or {})
            check(f"{name}: the colours show the same factor", abs(min(v, 10) / (e.get("value") or 1e9) - 1) < (.02 if "iron" in name else 1e-3), e)  # the iron's worst point lies on the edge of the distance, between two nodes
            if "steps" == name: check("steps: the pull governs", sf.get("step") == "pull", d.get("load_cases"))
            rep = [x for x in open(os.path.join(pd, "report.md"), encoding="utf-8").read().splitlines() if x.startswith(("Safety", "Fibre", "Material", "PLY:", "| PLY"))]; check(f"{name}: report", "iron" in name or any("own directions" in x for x in rep), rep if name in ("sheet bent down", "one body of two") else "")


for f in (rule, fibre_rule, refused, fibre_refused, solve, fibre_solve):
    if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: f()
print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(1 if FAIL else 0)
