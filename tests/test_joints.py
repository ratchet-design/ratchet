"""Bolts and fillet welds (joints.py) against worked examples; the sources with their addresses are in the head of joints.py.
  bolts:   Shigley 8-3 (load on one bolt), 8-4 (stiffness, bolt load, separation), 8-7 (four bolts in shear and moment), EN 1993-1-8 (16 bolts), Sandia app. C (separation), NASA-STD-5020B Eq. 20 and 22
  welds:   EN 1993-1-8 (two side welds; two welds under force and moment), Shigley 9-1 (C-shaped weld), a round weld in torsion by the closed form
  seats:   the mean pressure under a bolt head and nut by hand, which end and body is judged, what page, report and verdict say when it fails
  grips:   how many times the load the plates between the bolts stand before they slide or come apart, and what makes them hold
  refused: wrong setups say what is wrong
  page:    what the page writes for the same post gives the same numbers
  solve:   a post on its base face: the forces by statics; a new size is judged without a new solve; the bolt of conn-bolt-01, which is in the model
Usage (from app/): pixi run python tests/test_joints.py [bolts | welds | seats | grips | refused | page | solve | nonlin | model]   Exit 1 on any failure."""
import json, math, os, re, subprocess, sys, tempfile
from pathlib import Path
import testkit
from testkit import FAIL, shown as check
import assembly, contract, edges, joints, materials  # noqa: E402



def near(name, v, want, pct=0.5): check(name, v is not None and abs(v / want - 1) <= pct / 100, f"{v} against {want}")

LBF, IN, KSI = 4.4482216, 25.4, joints.KSI
STEEL = {"name": "steel", "E_MPa": 206800, "nu": .3, "Sut_MPa": 400, "yield_MPa": 250}


def fake(F, M=(0, 0, 0), normal=(0, 0, 1), **su):  # one support that carries the force F and the moment M about the origin -> results block "joints"
    fi = {"reactions": {"S": {"load": {"force": list(F), "moment": list(M), "at": [0, 0, 0]}}}, "support_normals": {"S": list(normal)}}
    return joints.run({"material": STEEL, **{k: [{"support": "S", **b} for b in v] for k, v in su.items()}}, fi)


def bolts():
    b = {"at": [[0, 0, 0]], "size": "3/4-16", "class": "SAE 5", "preload_N": 25000 * LBF, "joint_constant": .32, "preload_scatter": 0}
    j = fake((0, 0, 6000 * LBF), bolts=[b])["bolts"][0]; w = j["worst"]
    near("Shigley 8-3: stress area 0.373 in2", j["stress_area_mm2"] / IN ** 2, .373); near("8-3: bolt stress in service 72.17 ksi", w["bolt_load_N"] / j["stress_area_mm2"] / KSI, 72.17); near("8-3: proof strength 85 ksi", j["proof_MPa"] / KSI, 85)
    near("8-3: area at the bottom of the thread 0.351 in2", joints.areas(*joints.size("3/4-16"))[1] / IN ** 2, .351)
    six = [[100 * math.cos(k * math.pi / 3), 100 * math.sin(k * math.pi / 3), 0] for k in range(6)]
    b = {"at": six, "size": "5/8-11", "class": "SAE 5", "preload_N": 14400 * LBF, "preload_scatter": 0, "grip_mm": 1.5 * IN, "thread_in_grip_mm": .75 * IN, "bolt_E_MPa": 30e3 * KSI, "member_E_MPa": 14e3 * KSI}
    j = fake((0, 0, 36000 * LBF), bolts=[b])["bolts"][0]; f = j["worst"]["factors"]; U = LBF / IN * 1e6
    near("Shigley 8-4: bolt stiffness 5.21 Mlbf/in", j["kb_N_mm"] / U, 5.21); near("8-4: member stiffness 8.95 Mlbf/in", j["km_N_mm"] / U, 8.95); near("8-4: joint constant 0.368", j["joint_constant"], .368)
    near("8-4: load factor 2.18", f["bolt load"], 2.18); near("8-4: separation 3.80", f["separation"], 3.80); near("8-4: proof / bolt load 1.16", 100 / j["proof_used_pct"], 1.16)
    j = fake((0, 5000 * LBF, 0), normal=(0, 1, 0), bolts=[{**{k: v for k, v in b.items() if k[-7:] != "grip_mm" and "_E_" not in k}, "at": [[0, 0, 0]], "joint_constant": .28, "preload_scatter": 1 - 8388 / 14400}])["bolts"][0]
    near("Sandia app. C: separation of the nominal preload 4.002", j["worst"]["factors"]["separation"] * 14400 / 8388, 4.002); near("Sandia: with the lowest preload 8,388 lbf", j["worst"]["factors"]["separation"], 4.002 * 8388 / 14400)
    at = [[-75, 60, 0], [75, 60, 0], [75, -60, 0], [-75, -60, 0]]  # Shigley 8-7: 16 kN down at the right, 6800 N m; the two bolts nearest the load carry most
    j = fake((0, -16000, 0), (0, 0, -6800e3), bolts=[{"at": at, "size": "M16", "class": "8.8", "preload_N": 0}])["bolts"][0]; v = [r["shear_N"] / 1000 for r in j["cases"]["load"]]
    near("Shigley 8-7: near bolts 21.0 kN", v[1], 21.0); near("8-7: far bolts 14.8 kN", v[0], 14.8, 1); check("8-7: symmetric", abs(v[1] - v[2]) < 1e-6 and abs(v[0] - v[3]) < 1e-6, v)
    at = [[x, y, 0] for x in (-120, -40, 40, 120) for y in (-120, -40, 40, 120)]
    v = [r["shear_N"] / 1000 for r in fake((0, 0, 0), (0, 0, 96e6), bolts=[{"at": at, "size": "M20", "class": "8.8"}])["bolts"][0]["cases"]["load"]]; near("EN 1993-1-8, 16 bolts: corner bolt from the moment 63.66 kN", max(v), 63.66)
    v = [r["shear_N"] / 1000 for r in fake((60e3, 80e3, 0), (0, 0, 96e6), bolts=[{"at": at, "size": "M20", "class": "8.8"}])["bolts"][0]["cases"]["load"]]; near("16 bolts: corner bolt with N 60 and V 80 kN", max(v), math.hypot(45 + 3.75, 45 + 5))
    Tu = Vu = 1e4; near("NASA Eq. 22 (threads): factor at which 0.5^2 + 0.5^1.2 grows to 1", (lambda n: (n * .5) ** 2 + (n * .5) ** 1.2)(joints.together(.5 * Tu, .5 * Vu, Tu, Vu, True)), 1, .01)
    near("NASA Eq. 20 (shank)", (lambda n: (n * .5) ** 1.5 + (n * .5) ** 2.5)(joints.together(.5 * Tu, .5 * Vu, Tu, Vu, False)), 1, .01); near("tension alone", joints.together(.5 * Tu, 0, Tu, Vu, True), 2, .01); near("shear alone", joints.together(0, .5 * Vu, Tu, Vu, True), 2, .01)
    j = fake((0, 0, 1000), bolts=[{"at": [[0, 0, 0]], "size": "M8", "class": "8.8", "preload_N": 15000, "preload_scatter": .2, "friction": .2}])["bolts"][0]; near("NASA slip: mu P_min / (V + mu P)", j["worst"]["factors"]["slip"], .2 * 12000 / 200)
    near("M8: stress area 36.6 mm2", j["stress_area_mm2"], 36.6); near("M8 class 8.8: proof load 21,200 N", j["proof_load_N"], 21200)
    j = fake((0, 0, 1000), (2e4, 0, 0), bolts=[{"at": [[0, 0, 0]], "size": "M8", "class": "8.8"}])["bolts"][0]; check("a moment on one bolt is not judged", j["pass"] is None and "not judged" in joints.head(j, "bolts"), joints.head(j, "bolts"))
    j = fake((0, 0, 60000), bolts=[{"at": [[0, 0, 0]], "size": "M8", "class": "8.8"}]); check("too small a bolt fails", j["pass"] is False and j["bolts"][0]["sf"] < 1, joints.head(j["bolts"][0], "bolts"))
    j = fake((0, 0, 0), bolts=[{"at": [[0, 0, 0]], "size": "M8", "class": "8.8"}]); check("no load passes", j["pass"] is True, joints.head(j["bolts"][0], "bolts"))
    check("sizes and classes", joints.size("M7.3") is None and joints.size('3/8"-24 UNF')[2] and joints.size("m10 x 1.25")[1] == 1.25 and abs(joints.size("1 1/4-7")[0] - 31.75) < 1e-9 and joints.size("#10-32") and joints.grade("8.8", 20)[0] == 830 and joints.grade("SAE 8", 12) and joints.grade("7.7", 8) is None)


def welds():
    L = lambda *p: [list(x) for x in p]
    w = fake((0, 0, 720e3), welds=[{"throat_mm": 5, "fu_MPa": 340, "lines": [L((0, -60, -185), (0, -60, 185)), L((0, 60, -185), (0, 60, 185))]}])["welds"][0]
    near("EN 1993-1-8, two side welds: 194.6 MPa", w["stress_MPa"], 194.6); near("strength 340 / (1.732 x 0.8) = 245.4 MPa", w["strength_MPa"], 245.4); near("factor 1.261 (with the partial factor 1.25: 196.3 MPa, just enough)", w["sf"], 196.3 * 1.25 / 194.6); check("a factor of 1.26 against 1.5 fails", w["pass"] is False)
    w = fake((100e3, 0, 120e3), (0, 180e6, 0), welds=[{"throat_mm": 10, "electrode_MPa": 482.6, "sf_required": 1.2, "lines": [L((0, -6, -250), (0, -6, 250)), L((0, 6, -250), (0, 6, 250))]}])["welds"][0]
    near("EN 1993-1-8, force and moment: throat area 10,000 mm2", w["area_mm2"], 10000); near("12.0, 10.0 and 216.1 MPa together", w["stress_MPa"], math.hypot(12, 10 + 216.1)); near("E70: 0.60 x 482.6 MPa", w["strength_MPa"], 289.6); check("enough for 1.2", w["pass"] is True, w["sf"])
    w = fake((0, -25e3, 0), (0, 0, 2.5e6), welds=[{"leg_mm": 6, "lines": [L((56, 95, 0), (0, 95, 0), (0, -95, 0), (56, -95, 0))]}])["welds"][0]
    near("Shigley 9-1: throat area 1280 mm2", w["area_mm2"], 1280); near("9-1: 43.9 MPa in the corner", w["stress_MPa"], 43.9); near("9-1: the corner is the worst place", abs(w["at"][1]) + w["at"][0], 95)
    seg = joints.points([L((56, 95, 0), (0, 95, 0), (0, -95, 0), (56, -95, 0))]); P, q, c = joints.group(seg, math.sqrt(.5) * 6); near("9-1: middle 10.4 mm from the web", c[0], 10.4); near("9-1: J 7.07e6 mm4", float((q * ((P - c) ** 2).sum(1)).sum()), 7.07e6)
    w = fake((0, 0, 0), (0, 0, 2e6), welds=[{"throat_mm": 4, "strength_MPa": 100, "lines": [{"circle": {"center": [0, 0, 5], "axis": [0, 0, 1], "r": 30}}]}])["welds"][0]
    near("round weld in torsion: T / (2 pi r^2 a)", w["stress_MPa"], 2e6 / (2 * math.pi * 900 * 4)); near("round weld: length 2 pi r", w["length_mm"], 2 * math.pi * 30, .01)
    w = fake((0, 0, 100), (1e5, 0, 0), welds=[{"throat_mm": 4, "strength_MPa": 100, "lines": [L((0, 0, 0), (50, 0, 0))]}])["welds"][0]; check("a moment about one straight weld is not judged", w["pass"] is None, joints.head(w, "welds"))


pl = lambda a, v: {"plane": {"axis": a, "at": v}}
SQ = [[20, 20, 0], [-20, 20, 0], [-20, -20, 0], [20, -20, 0], [20, 20, 0]]
AT = [[x, y, 0] for x in (-15, 15) for y in (-15, 15)]
BASE = {"analysis": "static", "material": {"name": "A36"}, "mesh": {"size_mm": 10}, "regions": {"BOT": pl("z", 0), "TOP": pl("z", 100), "MID": {"box": {"x": [-21, 21], "y": [-21, 21], "z": [45, 55]}}}, "bcs": [{"name": "foot", "region": "BOT", "dofs": [1, 2, 3]}],
        "loads": [{"type": "force", "region": "TOP", "vector": [2000, 0, 5000]}], "probes": {"vm": {"region": "MID", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": 2}}
B, W = {"name": "base bolts", "support": "foot", "at": AT, "size": "M8", "class": "8.8", "grip_mm": 20}, {"name": "foot weld", "support": "foot", "throat_mm": 3, "electrode_MPa": 483, "lines": [SQ]}


def seats():
    """M10 through steel (yield 250) and aluminium (yield 100): 20 kN on the ring from 5.5 to 9 mm radius, area 159.44 mm2, is 125.4 MPa. Tightened to 18 kN, 20 kN in the case 'pull'."""
    AL = {"name": "alu", "E_MPa": 70000, "nu": .33, "yield_MPa": 100}; ring = {"r_hole_mm": 5.5, "r_head_mm": 9.0}
    su = {"analysis": "static", "material": STEEL, "criteria": {"sf_required": 1.5}, "mating_parts": [{"name": "low", "material": AL}]}
    fi = {"bolt_seats": {"B1": [{"end": "head", "body": "PART", **ring}, {"end": "nut", "body": "low", **ring}], "B2": [{"end": "head", "body": "PART", **ring}], "B3": []}, "connections": {"B1": {"preload": {"axial_N": 18000.0}, "pull": {"axial_N": 20000.0}}, "B2": {"preload": {"axial_N": -3.0}}, "B3": {"preload": {"axial_N": 9e4}}}}
    j = joints.run(su, fi); h, n, z = j["seats"]
    near("head on steel: 125.4 MPa by hand", h["pressure_MPa"], 125.44); near("its factor 250 / 125.4", h["sf"], 1.993); check("it holds, at the largest force and not at the tightening", h["pass"] is True and h["step"] == "pull" and h["force_N"] == 20000, h)
    near("nut on aluminium: 100 / 125.4", n["sf"], .797); check("it fails and fails the joints", n["pass"] is False and j["pass"] is False); check("its sentence is about the nut", n["say"].startswith("The nut presses") and "bolt head" not in n["say"], n["say"])
    check("a bolt without a pull has no factor and passes; one on two walls has no line", z["sf"] is None and z["pass"] is True and len(j["seats"]) == 3)
    check("a brittle body and a shaking run are not judged by this", not (joints.run({**su, "material": {**STEEL, "brittle": True}, "mating_parts": []}, {**fi, "bolt_seats": {"B2": fi["bolt_seats"]["B2"]}}) or {}).get("seats") and not (joints.run({**su, "analysis": "modal"}, fi) or {}).get("seats"))
    # what the failed nut says helps, put in as the page does it, makes that nut hold: the washer goes through the bolt's card, the engine takes its ring from there
    con = {"name": "B1", "type": "bolt", "head": {"faces": [1]}, "thread": {"faces": [2]}, "d_mm": 10, "preload_N": 18000}
    js = "import * as M from './console/static/fea-model.js'; const [s, mm] = JSON.parse(process.argv[1]); const t = M.setProp(s, 'conn/0', 'nut_mm', mm), row = M.details(t, 'conn/0', {}).groups.flatMap((g) => g.rows).find((r) => r.key === 'nut_mm'); console.log(JSON.stringify([t.connections[0], row?.value]))"
    p = subprocess.run(["node", "--input-type=module", "-e", js, json.dumps([{**su, "connections": [con]}, n.get("washer_mm")])], capture_output=True, text=True, cwd=testkit.APP); c, shown = json.loads(p.stdout or "[{}, null]"); check("the card has the field", shown == n.get("washer_mm") and shown, p.stderr[-300:])
    rh, rn = assembly.seat_radii({**con, **c}, 5.5); k = joints.run(su, {**fi, "bolt_seats": {"B1": [{**ring, "end": "head", "body": "PART", "r_head_mm": rh}, {**ring, "end": "nut", "body": "low", "r_head_mm": rn}]}})["seats"]
    check("20 kN on aluminium: 2 sqrt(20000 1.5 / (100 pi) + 5.5^2) = 22.4, so a washer of 23 mm", n["washer_mm"] == 23 and "A washer of at least 23 mm across" in n["help"], n.get("help")); check("with it the nut holds, and the head keeps its width", k[1]["pass"] is True and rh == 8, k)
    # the force: 100 / 1.5 on 159.44 mm2 is 10629 N, less the 2 kN the load adds
    check("or tightened to 8600 N, because the load adds 2 kN", n["allowed_N"] == 8600 and "tightening to at most 8,600 N" in n["help"] and edges.seat(8600 + 2000, 5.5, 9, 100, 1.5)["ok"], n["help"]); check("a seat that holds needs no advice", "help" not in h)
    # the plate is worked 1.5 times as hard at the edge of that hole as under the nut (18 kN: 112.9 MPa): the washer has to be enough for both, 2 sqrt(20000 1.5 1.5 / (100 pi) + 5.5^2) = 26.3; and 10629 / 1.5 - 2000 = 5086 N
    beside = lambda x: joints.run(su, {**fi, "bolt_seats": {"B1": [{"end": "nut", "body": "low", **ring, "at": [0, 0, 0], "axis": [0, 0, 1]}]}, "parts": {"low": {"at": {"xyz": [x, 0, 4]}, "steps": {"preload": {"stress_max_MPa": 1.5 * 18000 / 159.436}}}}})["seats"][0]
    o = beside(5.5); check("the washer is wide enough for the stress beside the hole too", (o["washer_mm"], o["allowed_N"]) == (27, 5000), o); check("a peak far from the bolt changes no advice", beside(40)["washer_mm"] == 23)
    # 0.15 x 18 kN holds 2700 N. A pull of 1000 N needs 1.5 x 1000 / 0.15 = 10000 N of tightening, one of 800 N needs 8000 N: 8600 N is offered only for the second. The same when 5 kN of the 18 kN go off the contact: 1.5 x 5000 + 8000 is too much
    grip = lambda T, off=0: joints.run({**su, "regions": {"UP": {"faces": [1]}, "LOW": {"faces": [2], "body": "low"}}, "connections": [{"name": "C", "type": "contact", "a": "UP", "b": "LOW", "friction": .15}]}, {**fi, "connections": {**fi["connections"], "C": {"preload": {"normal_N": 18000, "shear_N": 0}, "pull": {"normal_N": 18000 - off, "shear_N": T}}}})["seats"][1]
    check("less tightening is not offered when the parts would slide or come apart", [grip(*x)["allowed_N"] for x in ((1000,), (800,), (800, 5000))] == [None, 8600, None] and "would not hold together at 1.5 times the load" in grip(1000)["help"] and "N would do" not in grip(1000)["help"], grip(1000))
    o = edges.seat(20000, 5.5, 9, 100, 1.5, 0, 10)["help"]; check("no washer is advised that is wider than its flat face", o["washer_mm"] is None and o["force_N"] == 10600 and o["say"].startswith("At most 10,600 N would do."), o)
    t = " ".join(joints.text_lines(j)); check("the text for the AI has what helps", n["help"] in t, t[:300]); check("the text for the AI has the sentence", n["say"] in t, t[:300])
    js = "import * as M from './console/static/fea-model.js'; const r = JSON.parse(process.argv[1]); console.log(JSON.stringify([M.lowestSeat(r)?.name, M.jointsOf(r).map((x) => x.called), M.failReasons(r)]))"
    p = subprocess.run(["node", "--input-type=module", "-e", js, json.dumps({"pass": False, "analysis": "static", "joints": j, "sf": {"value": 3, "required": 1.5}})], capture_output=True, text=True, cwd=testkit.APP)
    o = json.loads(p.stdout or "[]"); check("the page names the lowest seat alone, and as the reason", o[:2] == ["Nut of B1", ["seat under the nut of B1"]] and "seat under the nut of B1: safety factor 0.797 below 1.5" in json.dumps(o[2]), p.stdout + p.stderr[-300:])


def grips():
    """Two A36 plates, one M10, friction 0.15, 1.5 needed. 14,700 N hold 2205 N against 1800 N: 1.225 times, and 1.5 needs 1.5 x 1800 / 0.15 = 18,000 N. On the ring from 5.5 to 8 mm those are 169.8 MPa, 1.47 times below 250: the washer is 2 sqrt(18000 x 1.5 / (250 pi) + 5.5^2) = 16.1, so 17 mm."""
    R = {"UP": {"faces": [1]}, "LOW": {"faces": [2], "body": "low"}}; steel = {**STEEL, "yield_MPa": 250}
    def go(N, r_head, T=1800.0, off=0.0, slides=True, bolts_=("M10",), **k):
        su = {"analysis": "static", "material": steel, "criteria": {"sf_required": 1.5}, "mating_parts": [{"name": "low", "material": steel}], "regions": R, "connections": [{"name": "Plates", "type": "contact", "a": "UP", "b": "LOW", "friction": .15}, {"name": "M10", "type": "bolt", "head": "UP", "thread": "LOW", "d_mm": 10, "preload_N": N}], **k}
        ring = {"r_hole_mm": 5.5, "r_head_mm": r_head}; f = {"clamped": [{"contacts": ["Plates"], "bolts": bolts_ and list(bolts_), "slides": slides}], "bolt_seats": {"M10": [{"end": "head", "body": "PART", **ring}, {"end": "nut", "body": "low", **ring}]},
              "connections": {"M10": {"preload": {"axial_N": N}, "pull": {"axial_N": N, "shear_N": 0.0}}, "Plates": {"preload": {"normal_N": N, "shear_N": 0.0}, "pull": {"normal_N": N - off, "shear_N": T}}}}
        return joints.run(su, f) or {}
    j = go(14700, 8); x = (j.get("grips") or [{}])[0]; near("14,700 N: the plates slide at 1.225 times the load", x.get("sf"), 1.225); check("that fails, and the joints with it, although both seats hold", x.get("pass") is False and j["pass"] is False and all(s["pass"] for s in j["seats"]) and x["governs"] == "slip", j)
    check("the sentence", re.fullmatch(r"The parts hold against sliding only up to 1\.2[23] times the load; 1\.5 is needed\.", x.get("say", "")), x.get("say")); check("it needs 18,000 N, and a washer that carries them", x.get("tighten_N") == {"M10": 18000} and "at least 18,000 N, with washers of at least 17 mm across under head and nut" in x.get("help", ""), x.get("help"))
    k = go(18000, 8.5); check("with both it holds", k["pass"] is True and [q["pass"] for q in k["seats"] + k["grips"]] == [True] * 3, k)
    k = go(25200, 9.5); near("25,200 N with 19 mm washers: 2.1 times", k["grips"][0]["sf"], 2.1); check("Pass", k["pass"] is True and "help" not in k["grips"][0], k)
    k = go(18000, 8); check("the washer that a failed seat asks for is enough for the tightening the plates need", k["grips"][0]["pass"] is True and {s["washer_mm"] for s in k["seats"]} == {17} and all(s["allowed_N"] is None for s in k["seats"]), k["seats"])
    a = go(14700, 9.5, T=0.0, off=12000.0)["grips"][0]; near("pulled apart: 12,000 N off 14,700 N", a["sf"], 1.225); check("it comes apart, and 18,000 N keep it together", a["pass"] is False and a["governs"] == "separation" and "stay together only up to 1.2" in a["say"] and a["tighten_N"] == {"M10": 18000}, a)
    check("held along its faces by something else: sliding is not judged, coming apart is", not go(14700, 8, slides=False).get("grips") and go(14700, 8, off=12000.0, slides=False)["grips"][0]["governs"] == "separation")
    j2 = go(14700, 8, bolts=[{"connection": "M10", "contact": "Plates", "size": "M10", "class": "8.8", "friction": .15}]); check("a joint that a bolt check names is judged once, there", not j2.get("grips") and j2["bolts"][0]["pass"] is False and j2["pass"] is False, j2.get("bolts"))
    say = "Not checked: whether the main part and Low slide or come apart. It is unclear which bolt presses them; add a bolt check with their contact."; k = go(14700, 9.5, bolts_=None); u = k.get("unchecked") or [{}]
    check("a contact whose bolt is not clear: one sentence, and no verdict on it", [x.get("say") for x in u] == [say] and not k.get("grips") and k["pass"] is True and say in joints.text_lines(k) and any(say in t for t in joints.report_lines(k)), k)
    check("nothing pushes on it: nothing is said", "unchecked" not in go(14700, 9.5, T=0.0, bolts_=None)); check("a load that pulls them apart: said", "unchecked" in go(14700, 9.5, T=0.0, off=12000.0, bolts_=None)); check("a bolt check names it: judged there, nothing is said", "unchecked" not in go(14700, 9.5, bolts_=None, bolts=[{"connection": "M10", "contact": "Plates", "size": "M10", "class": "8.8", "friction": .15}]))
    su = {"analysis": "static", "connections": [{"name": n, "type": "contact", "friction": .15} for n in ("Low", "High")]}; F = {"connections": {"Low": {"preload": {"normal_N": 14700.0}, "pull": {"normal_N": 14700.0, "shear_N": 1800.0}}, "High": {"preload": {"normal_N": 0.0}, "pull": {"normal_N": 0.0, "shear_N": 0.0}}}}
    h = joints._hold(su, F, ["Low", "High"], 1.5); check("two faces, one of them pressed by nothing: the other still holds 1.225 times the load, and that is said", h[1] is not None and abs(h[1] - 1.225) < 1e-6 and h[2:] == ("slip", "pull"), h)
    js = "import * as M from './console/static/fea-model.js'; const r = JSON.parse(process.argv[1]); console.log(JSON.stringify([M.jointsOf(r).map((x) => x.called), M.failReasons(r)]))"; r = {"pass": False, "analysis": "static", "joints": j, "sf": {"value": 3, "required": 1.5, "pass": True}}
    p = subprocess.run(["node", "--input-type=module", "-e", js, json.dumps(r)], capture_output=True, text=True, cwd=testkit.APP); check("the page names it as the reason", "sliding at Plates" in p.stdout and "sliding at Plates: safety factor 1.2" in p.stdout, p.stdout + p.stderr[-300:]); check("and the rule of the verdict fails it", "joints" in contract.fails(r), contract.fails(r))


def refused():
    ok = lambda **k: contract.check_setup({**BASE, **k, "material": materials.fill(k.get("material", BASE["material"]))}); no = lambda d, k: {x: v for x, v in d.items() if x != k}
    check("the right setup passes", ok(bolts=[B], welds=[W]) == [], ok(bolts=[B], welds=[W]))
    for name, k, say in (("size", {"bolts": [{**B, "size": "M8.5"}]}, "is not known"), ("class", {"bolts": [{**B, "class": "9.9"}]}, "class '9.9'"), ("support", {"bolts": [{**B, "support": "TOP"}]}, "no support is named"), ("nothing named", {"bolts": [no(B, "support")]}, "which force"),
                         ("typo", {"bolts": [{**B, "sise": 1}]}, "unknown key"), ("no positions", {"bolts": [no(B, "at")]}, "bolt positions"), ("preload over proof", {"bolts": [{**B, "preload_N": 3e4}]}, "over the proof load"), ("axis", {"bolts": [{**B, "axis": [0, 0, 0]}]}, "axis must be"),
                         ("planes", {"bolts": [{**B, "shear_planes": 3}]}, "shear_planes"), ("not a list", {"bolts": B}, "must be a list"), ("both throat and leg", {"welds": [{**W, "leg_mm": 4}]}, "one of them"), ("lines", {"welds": [{**W, "lines": [[0, 0, 0], [1, 0, 0]]}]}, "list of weld lines"),
                         ("weld strength of aluminum", {"material": {"name": "6061-T6"}, "welds": [no(W, "electrode_MPa")]}, "strength of the weld is not known"), ("analysis", {"analysis": "modal", "bolts": [B]}, "static or thermal_stress"), ("connection", {"bolts": [{"connection": "X", "size": "M8", "class": "8.8"}]}, "no bolt or pin")):
        e = ok(**k); check("refused: " + name, any(say in x for x in e), e)


def solve():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        pd = os.path.join(tmp, "post"); os.makedirs(os.path.join(pd, "cad"))
        open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8").write("from build123d import Align, Box\npart = Box(40, 40, 100, align=(Align.CENTER, Align.CENTER, Align.MIN))\n")
        def go(su):
            json.dump(su, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8")); r = testkit.run("engine.py", pd); p = os.path.join(pd, "results.json"); d = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
            if not d.get("joints"): print("" if "bolts" not in su else (r.stdout + r.stderr)[-2500:])
            return r, d
        r, d = go(BASE); check("post: without bolts no block", "joints" not in d and d.get("pass") is True and r.returncode == 0)
        r, d = go({**BASE, "bolts": [B], "welds": [W]}); check("post: bolts added later need no new solve", d.get("reused") is True); j = d.get("joints") or {"bolts": [{}], "welds": [{}]}; b, w = j["bolts"][0], j["welds"][0]; T = 5000 / 4 + 2000 * 100 * 15 / (4 * 225)
        near("post: tension of the worst bolt by statics", (b.get("worst") or {}).get("tension_N"), T, .2); near("post: shear of a bolt", (b.get("worst") or {}).get("shear_N"), 500, .2)
        near("post: weld stress by hand", w.get("stress_MPa"), math.hypot(5000 / 480 + 2e5 * 20 / (3 * (40 ** 3 / 6 + 80 * 400)), 2000 / 480), .2); check("post: all hold, exit 0", r.returncode == 0 and j.get("pass") is True and d["pass"] is True, (r.returncode, j.get("pass"), d.get("pass")))
        rep = open(os.path.join(pd, "report.md"), encoding="utf-8").read(); s = rep.find("## Bolts and welds"); check("post: the report names it", s > 0 and "Assumed:" in rep and "NASA-STD-5020B" in rep); print(rep[s:s + 4200])
        r, d = go({**BASE, "bolts": [{**B, "size": "M4", "class": "4.6"}]}); j = d.get("joints") or {}; check("post: M4 is judged without a new solve and fails the run", d.get("reused") is True and j.get("pass") is False and d.get("pass") is False and r.returncode != 0, (d.get("reused"), j.get("pass"), d.get("pass"), r.returncode))
        check("post: the part itself still holds", d["sf"]["pass"] is True, d["sf"]["value"])
        import console.server as cs; check("post: the verdict names the bolts", 'bolts "base bolts"' in cs.result_fail_why(d), cs.result_fail_why(d))
        r, d = go({**{k: v for k, v in BASE.items() if k != "criteria"}, "bolts": [B]}); check("post: bolts alone are a verdict", d.get("pass") is True and d.get("sf_missing") is False and not cs.sf_missing(d) and r.returncode == 0, d.get("sf_missing"))


def nonlin():
    """The forces come from the last converged state: a post 10 x 10 x 200 under a side load and a push that bends it far. The moment at the foot is side load x height + push x the sideways movement of the top."""
    P, V, H = 1500.0, 300.0, 200.0; q = [[sx * 15, sy * 15, 0] for sx in (-1, 1) for sy in (-1, 1)]; pr = lambda c: {"region": "TOP", "field": "U", "comp": c, "reduce": "mean", "step": "load"}
    su = {**BASE, "mesh": {"size_mm": 5}, "regions": {"BOT": pl("z", 0), "TOP": pl("z", H), "MID": {"box": {"x": [-6, 6], "y": [-6, 6], "z": [95, 105]}}}, "bolts": [{**B, "at": q}], "welds": [{**W, "lines": [[[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0], [-5, -5, 0]]]}], "probes": {**BASE["probes"], "ux": pr("ux"), "uz": pr("uz")}}
    del su["loads"]; hard = {"name": "steel", "E_MPa": 206800, "nu": .3, "yield_MPa": 300, "Sut_MPa": 500}; soft = {**hard, "plastic_curve": [[300, 0], [420, 0.02], [600, 0.2]]}
    def go(tmp, n, V, P, **k):
        pd = os.path.join(tmp, n); os.makedirs(os.path.join(pd, "cad")); open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8").write("from build123d import Align, Box\npart = Box(10, 10, 200, align=(Align.CENTER, Align.CENTER, Align.MIN))\n")
        json.dump({**su, "steps": [{"name": "load", "loads": [{"type": "force", "region": "TOP", "vector": [V, 0, -P]}]}], **k}, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8")); r = testkit.run("engine.py", pd); p = os.path.join(pd, "results.json"); d = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
        b, w = [((d.get("joints") or {}).get(x) or [{}])[0] for x in ("bolts", "welds")]; u = {x: (((d.get("levels") or {}).get("fine") or {}).get("probes") or {}).get(x) or 0 for x in ("ux", "uz")}
        if not b.get("sf"): print((r.stdout + r.stderr)[-1800:], b)
        return b, w, u
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for n, V, P, k, far in (("large", V, P, {"material": hard, "nonlinear": {"large_deflection": True}}, 1), ("plastic", 300.0, 0.0, {"material": soft, "nonlinear": {"plasticity": True}}, 0)):
            b, w, u = go(tmp, n, V, P, **k); M = V * (H + far * u["uz"]) + far * P * u["ux"]; print(f"  {n}: top moves {u}, moment {M:.6g} against {V * H:.6g} on the undeformed shape")
            near(f"{n}: outside tension of the worst bolt", max((x["tension_N"] for x in (b.get("cases") or {}).get("load") or []), default=None), M * 15 / 900 - P / 4, .5 if far else 1.5)
            near(f"{n}: weld stress", w.get("stress_MPa"), math.hypot(M * 5 / (3 * 4 / 3 * 500) + P / 120, V / 120), .5 if far else 1.5)
            check(f"{n}: said in the assumptions", "nonlinear solve" in " ".join(b.get("assumptions") or []))
    fi = {"reactions": {"foot": {"load": {"force": [-300, 0, 0], "moment": [0, -58000, 0], "at": [0, 0, 0]}}}, "support_normals": {"foot": [0, 0, -1]}, "equilibrium": {"load": {"moment_residual_pct": 3.3}}}
    for n, k, want in (("plasticity", {"plasticity": True}, True), ("large deflection", {"large_deflection": True}, False)): x = joints.run({**su, "material": hard, "nonlinear": k}, fi)["welds"][0]["notes"]; check(f"a moment 3.3 % off is noted with {n}: {want}", any("3.3 %" in t for t in x) == want, x)
    ok = lambda **k: contract.check_setup({**su, "material": hard, "steps": [{"name": "load", "loads": [{"type": "force", "region": "TOP", "vector": [1, 0, 0]}]}], **k}); L = {"nonlinear": {"large_deflection": True}}
    check("held in all directions: accepted", ok(**L) == [], ok(**L)); slide = {"bcs": [{"name": "foot", "region": "BOT", "dofs": [1, 3]}, {"region": "MID", "dofs": [2]}]}; spring = {"bcs": [{"name": "foot", "region": "BOT", "dofs": [1, 2, 3], "stiffness_N_per_mm": 1e5}]}
    for n, k in (("a sliding support", slide), ("a support with a stiffness", spring)): e = ok(**k, **L); check(f"{n} with large deflection is refused, without it not", any("can move at support 'foot'" in x for x in e) and not any("can move" in x for x in ok(**k)), e[:1])


def model():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        pd = testkit.copy_part("conn-bolt-01", tmp, MODELS); f = pd / "setup.json"; su = json.loads(f.read_text(encoding="utf-8")); print("  ", json.dumps(su)[:1500])
        c = {x["type"]: x for x in su["connections"]}; P = c["bolt"]["preload_N"]; su["bolts"] = [{"connection": c["bolt"]["name"], "contact": c["contact"]["name"], "size": "M8", "class": "8.8", "friction": c["contact"]["friction"], "preload_scatter": 0}]
        f.write_text(json.dumps(su), encoding="utf-8"); r = testkit.run("engine.py", pd); p = pd / "results.json"; d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        b = ((d.get("joints") or {}).get("bolts") or [{}])[0]; check("modelled bolt: judged", b.get("sf") is not None, (joints.head(b, "bolts") if b.get("size") else (r.stdout + r.stderr)[-2500:])); print(json.dumps(b, indent=1)[:3500])
        fine = d["levels"]["fine"]["connections"][c["bolt"]["name"]]; print(fine); near("modelled bolt: preload", b["preload_N"], P)
        for s, xs in b["cases"].items(): near(f"modelled bolt, {s}: bolt load from the solve", xs[0]["bolt_load_N"], fine[s]["axial_N"], .01)


PAGE = """
import { readFileSync } from 'node:fs'; const D = process.argv[2], M = await import(D + 'model.js'), F = await import(D + 'fasten.js'), { base, library } = JSON.parse(readFileSync(0, 'utf8')); F.setBoltLibrary(library); const out = {}, set = (s, id, L) => Object.entries(L).reduce((s, [k, v]) => M.setProp(s, id, k, v), s), P = [[-20, -20, 0], [-20, 20, 0], [20, 20, 0], [20, -20, 0]], foot = [[P[0], P[1], P[2]], [P[0], P[2], P[3]]];
const at = F.fourOn(P, [0, 0, -1]), sides = F.sidesOf(foot); out.sides = sides.map((q) => [q.name, q.mm, q.on]); let r = F.insertFasten(base, 'bolt', 'bc/0', { at }); out.first = r.setup.bolts[0]; let s = set(r.setup, r.nodeId, { grip_mm: 20 }); r = F.insertFasten(s, 'weld', 'bc/0', { lines: sides.map((q) => q.line) });
out.asks = F.wrongFasten(r.setup).map((x) => x[1]); s = set(r.setup, r.nodeId, { sized: 'throat_mm', throat_mm: 3, by: 'electrode_MPa', electrode: 'E70' }); out.done = F.wrongFasten(s); out.setup = M.toEngine(s); const rows = (id) => M.details(s, id, { joints: { sides: () => sides } }).groups.flatMap((g) => g.rows).map((x) => x.key); out.rows = [rows('bolts/0'), rows('welds/0')];
const t = set(s, 'bolts/0', { size: 'M10', class: '10.9', tight: 'own', torque_Nm: 25, friction: 0.2 }); out.torque = t.bolts[0].preload_N; out.none = set(t, 'bolts/0', { tight: 'none' }).bolts[0]; out.renamed = M.setProp(s, 'bc/0', 'name', 'base').welds[0].support; const g = M.remove(s, 'bc/0').setup; out.gone = [g.bolts, g.welds];
const o = structuredClone(s); o.bcs[0].suppressed = true; const e = M.toEngine(o), m = M.toEngine({ ...s, analysis: 'modal' }); out.off = [e.bolts, o.bolts.length, m.bolts, m.welds]; out.left = M.remove(s, 'bolts/0').setup.bolts;
const n = 24, c = (r, i) => [r * Math.cos(2 * Math.PI * i / n), r * Math.sin(2 * Math.PI * i / n), 5], ring = Array.from({ length: n }, (_, i) => [[c(30, i), c(30, i + 1), c(10, i)], [c(10, i), c(30, i + 1), c(10, i + 1)]]).flat(); out.ring = F.sidesOf(ring).map((q) => [q.on, q.line.circle?.r, q.line.circle?.center]);
const j = { ...base, connections: [{ name: 'B1', type: 'bolt', head: 'a', thread: 'b', d_mm: 10, preload_N: 2e4 }, { name: 'B2', type: 'bolt', head: 'a', thread: 'b', d_mm: 10, preload_N: 2e4 }, { name: 'B3', type: 'bolt', head: 'a', thread: 'b', d_mm: 6, preload_N: 5e3 }, { name: 'C', type: 'contact', a: 'a', b: 'b' }] }; r = F.insertFasten(j, 'bolt', 'conn/1'); out.group = r.setup.bolts[0]; out.one = M.remove(r.setup, 'conn/0').setup.bolts[0].connection;
const two = { ...base, bcs: [...base.bcs, { region: 'MID', dofs: [1, 2, 3] }, { name: 'side', region: 'TOP', dofs: [1] }] }, place = { foot: { at: [[0, 0, 0], [9, 0, 0]], way: [0, 0, -1] }, MID: { at: [[9, 0, 0], [30, 0, 0]], way: [0, 0, -1] }, side: { at: [[1, 1, 1]], way: [1, 0, 0] } }, at2 = (b) => place[b.name || b.region];
const own = F.insertFasten(two, 'bolt', 'bc/0', { at: [[0, 0, 0], [9, 0, 0], [5, 5, 0]] }).setup, both = F.boltsAt(own, 'bolts/0', 1, true, at2), back = F.boltsAt(both, 'bolts/0', 0, false, at2), none = F.boltsAt(back, 'bolts/0', 1, false, at2);
out.many = [both, back, none].map((s) => [s.bolts[0].support, s.bolts[0].at]); out.other = F.boltsAt(own, 'bolts/0', 2, true, at2); out.empty = F.wrongFasten(none).map((x) => x[1]); out.both = M.toEngine(both); console.log(JSON.stringify(out));
"""


def page():  # what a click on "Check the bolts" and "Check the weld" writes (studio/fasten.js), judged by joints.py: the same numbers as the solved post
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "page.mjs"; f.write_text(PAGE, encoding="utf-8"); lib = joints.library(); base = {**BASE, "material": materials.fill(BASE["material"])}
        p = subprocess.run(["node", str(f), (testkit.APP / "console/static/studio").as_uri() + "/"], input=json.dumps({"base": base, "library": lib}), capture_output=True, text=True, encoding="utf-8"); check("node runs it", p.returncode == 0, p.stderr[-1500:]); o = json.loads(p.stdout)
    su = o["setup"]; b, w = su["bolts"][0], su["welds"][0]; check("four bolts at the corners, M8 8.8", sorted(b["at"]) == sorted(map(list, AT)) and (b["size"], b["class"], b["support"]) == ("M8", "8.8", "foot"), b); check("the weld has four sides of 40 mm", [q[1:] for q in o["sides"]] == [[40, True]] * 4, o["sides"])
    check("it asks for the size of the weld and nothing else", len(o["asks"]) == 1 and "how big" in o["asks"][0] and not o["done"], (o["asks"], o["done"])); check("the engine takes it", contract.check_setup(su) == [], contract.check_setup(su)); check("each block has its own fields", "at" in o["rows"][0] and "side/3" in o["rows"][1], o["rows"])
    j = joints.run(su, {"reactions": {"foot": {"load": {"force": [-2000, 0, -5000], "moment": [0, -2e5, 0], "at": [0, 0, 0]}}}, "support_normals": {"foot": [0, 0, -1]}}); x = j["bolts"][0]["worst"]
    near("worst bolt: 5000/4 + 2e5/60 = 4583 N", x["tension_N"], 5000 / 4 + 2e5 / 60, .01); near("each bolt: 500 N of shear", x["shear_N"], 500, .01); near("weld stress", j["welds"][0]["stress_MPa"], math.hypot(5000 / 480 + 2e5 * 20 / (3 * (40 ** 3 / 6 + 80 * 400)), 2000 / 480), .1); near("tightened to 75 % of the proof load", j["bolts"][0]["preload_N"], .75 * lib["proof_N"]["M8"]["8.8"], .01)
    near("25 N m on M10: 25000 / (0.2 x 10)", o["torque"], 12500, .01); check("not tightened: nothing that needs a clamp force is left", o["none"].get("preload_N") == 0 and not {"grip_mm", "friction"} & set(o["none"]), o["none"]); check("a new name of the support goes along", o["renamed"] == "base", o["renamed"]); check("a support takes its checks with it", o["gone"] in ([None, None], []), o["gone"])
    check("a support that is off, and a frequency run: not sent, but kept", o["off"] == [None, 1, None, None], o["off"]); check("removed", o.get("left") is None, o.get("left")); check("a ring has two round welds, the outer one outside", sorted(o["ring"], key=lambda q: -q[1]) == [[True, 30, [0, 0, 5]], [False, 10, [0, 0, 5]]], o["ring"])
    check("equal bolts are one group, with the contact they press", o["group"]["connection"] == ["B1", "B2"] and o["group"]["contact"] == "C" and o["group"]["size"] == "M10" and o["one"] in ("B2", ["B2"]), (o["group"], o["one"])); check("a second support brings its bolts, the shared one once", o["many"][0] == [["foot", "MID"], [[0, 0, 0], [9, 0, 0], [5, 5, 0], [30, 0, 0]]], o["many"][0]); check("without the first: its own bolt goes, a typed place and a shared one stay", o["many"][1] == ["MID", [[9, 0, 0], [5, 5, 0], [30, 0, 0]]], o["many"][1])
    check("none ticked is asked for", o["many"][2][0] == [] and "Tick at least one support." in o["empty"], (o["many"][2], o["empty"])); check("bolts that go another way are not taken in", o["other"] is None, o["other"]); check("the engine takes a group over two supports", contract.check_setup(o["both"]) == [], contract.check_setup(o["both"]))
    check("every size has a class", all(lib["proof_N"][x["size"]] for x in lib["sizes"]) and all(joints.size(x["size"]) for x in lib["sizes"]))


MODELS = testkit.APP / "parts"
for f in (bolts, welds, seats, grips, refused, page, solve, nonlin, model):
    if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: f()
print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(1 if FAIL else 0)
