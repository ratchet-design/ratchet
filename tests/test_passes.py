"""The passes of a full Check (engine.main): the finer mesh of one pass is the coarser one of the next and is not solved twice, and the numbers are those of a check that starts at that mesh.
Usage (from app/): pixi run python tests/test_passes.py [static | modal | away | buckle | heat | contact | patch | busy | hurry | quiet | corner | clamped | groove | failed | held | first | minutes | lost | shaken]   without a name: all. Exit 1 on any failure."""
import json, math, os, re, sys, tempfile
from pathlib import Path
from unittest import mock
import testkit

APP = Path(__file__).resolve().parents[1]; fails = 0
STEEL = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 250, "density_t_mm3": 7.85e-9}
A = "from build123d import Box, Align, Cylinder, Pos, Compound\nA = (Align.MIN,) * 3\n"
BLOCK = A + "part = Box(60, 20, 8, align=A) - Pos(30, 10, 0) * Cylinder(4, 40)\n"; ELL = A + "part = Box(60, 20, 8, align=A) + Box(8, 20, 40, align=A)\n"
TWO = A + "part = Compound(children=[Box(30, 20, 8, align=A), Pos(0, 0, 8) * Box(30, 20, 8, align=A)])\n"
X = lambda at, **k: {"plane": {"axis": "x", "at": at}, **k}
VM = {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}; UZ = {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}


def cond(label, ok, note=""):
    global fails
    fails += not ok; print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f": {note}" if note and not ok else ""), flush=True)


def check(tmp, name, src, setup, by=("engine.py",)):  # a full Check -> (exit code, results, log text, output)
    pd = Path(tmp) / name; (pd / "cad").mkdir(parents=True, exist_ok=True); (pd / "cad/part.py").write_text(src, encoding="utf-8"); (pd / "setup.json").write_text(json.dumps(setup), encoding="utf-8"); (pd / "results.json").unlink(missing_ok=True)
    r = testkit.run(*by, pd); f = pd / "results.json"
    return r.returncode, json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}, (pd / "log.jsonl").read_text(encoding="utf-8"), r.stdout + r.stderr


def finer(s, by=1.5):  # the same setup, started one pass later: every size, the points of a curve and the time step
    s = json.loads(json.dumps(s)); m = s["mesh"]; m["size_mm"] /= by; m["auto_passes"] = 0
    for l in m.get("local", []): l["size_mm"] /= by
    if m.get("curvature_pts", 0) >= 16: m["curvature_pts"] = round(m["curvature_pts"] * by)
    if s.get("time"): s["time"]["dt_s"] /= by
    return s


def same(tmp, name, src, s):  # two passes against a check that starts at the second one's meshes
    rc, R, log, o = check(tmp, name, src, s); rc2, F, _, o2 = check(tmp, name + "-fresh", src, finer(s)); mp = R.get("mesh_passes") or {}; ps = mp.get("passes") or [{}]
    cond(f"{name}: two passes, and the coarser mesh of the second is the finer of the first", mp.get("run") == 2 and ps[1]["coarse_nodes"] == ps[0]["fine_nodes"] and ps[1]["fine_nodes"] > ps[1]["coarse_nodes"], [rc, ps, o[-500:]])
    cond(f"{name}: it is not solved again", log.count("nothing to solve") == 1 and f"[coarse] ccx started ({ps[1].get('coarse_nodes')} nodes" not in log, [x for x in log.splitlines() if "ccx started" in x])
    L, G = R.get("levels") or {}, F.get("levels") or {}; bad = []
    for t in ("coarse", "fine"):
        a, b = L.get(t) or {}, G.get(t) or {}
        if not b or a.get("nodes") != b.get("nodes"): bad.append((t, "nodes", a.get("nodes"), b.get("nodes")))
        bad += [(t, k, a.get("probes", {}).get(k), v) for k, v in (b.get("probes") or {}).items() if not isinstance(v, (int, float)) or abs(a["probes"][k] - v) > 1e-4 * abs(v) + 1e-12]
    cond(f"{name}: the numbers of both meshes are those of a check that starts there", rc2 in (0, 1) and not bad and R["pass"] == F["pass"], [bad, o2[-500:]])
    cond(f"{name}: the result names the meshes it ended on", abs(ps[1]["coarse_mm"] - F["mesh_passes"]["start_size_mm"]) < 1e-9 and (R.get("mesh") or {}).get("size_mm") == (F.get("mesh") or {}).get("size_mm"), [R.get("mesh"), F.get("mesh")])
    return R


def static(tmp):
    s = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 16, "auto_passes": 1, "local": [{"box": {"x": [0, 8]}, "size_mm": 4}]}, "bcs": [{"region": X(0), "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": X(60), "vector": [0, 0, -100]}],
         "probes": {"vm": VM, "u": UZ}, "criteria": {"stress_probe": "vm", "sf_required": 1.5, "exclude": [{"region": X(0), "distance_mm": 3}]}, "convergence": {"probes": ["u"], "tol_pct": 0.001}}
    R = same(tmp, "static", BLOCK, s); s["criteria"]["sf_required"] = 1.4; rc, J, log, o = check(tmp, "static", BLOCK, s)
    cond("static: another limit reads both kept meshes again", J.get("reused") and all((J["levels"][t]).get("reused") for t in ("coarse", "fine")) and J["sf"]["stress_MPa"] == R["sf"]["stress_MPa"] and J["levels"]["fine"]["nodes"] == R["levels"]["fine"]["nodes"], [J.get("reused"), o[-500:]])
    rep = (Path(tmp) / "static/report.md").read_text(encoding="utf-8"); cond("static: the report names the element sizes of the last pass", "2.667 mm coarse and 1.78 mm fine" in rep, re.findall(r"Elements of another size.*", rep))


def away(tmp):
    S = {"analysis": "modal", "modes": 3, "material": STEEL, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 0}, "bcs": [{"region": X(0), "dofs": [1, 2, 3]}], "probes": {}, "convergence": {"probes": ["f1"], "tol_pct": 5}}
    go = lambda hz: check(tmp, "away", BLOCK, {**S, "criteria": {"keep_away": [{"hz": hz, "pct": 20}]}}); code, R, _, out = go(10); K = R.get("keep_away") or {}; p = ((R.get("levels") or {}).get("fine") or {}).get("probes") or {}
    cond("away: far below every frequency passes", code == 0 and R.get("pass") is True and K.get("pass") is True and K["rows"][0]["mode"] == 1 and K["rows"][0]["nearest_Hz"] == p["f1"], [code, K, out[-600:]])
    if not p: return
    code, R, log, _ = go(1.1 * p["f1"]); cond("away: 9 % beside the first frequency fails and says so", code == 1 and R["pass"] is False and R["keep_away"]["rows"][0]["pass"] is False and abs(R["keep_away"]["rows"][0]["off_pct"] - 100 / 11) < 0.01 and "20 % needed FAIL" in log, [code, R["keep_away"]])
    code, R, log, _ = go(1.5 * p["f3"]); cond("away: above the highest frequency found nothing passes", code == 1 and R["pass"] is False and R["keep_away"]["pass"] is None and R["keep_away"]["needs_modes"] is True and "Not proven yet: more frequencies are needed" in log, [code, R["keep_away"]]); cond("away: the frequency the answer rests on is checked on both meshes", {"f1", "f3"} <= set(R["change_pct"]), R["change_pct"])


def modal(tmp):
    same(tmp, "modal", BLOCK, {"analysis": "modal", "modes": 3, "material": STEEL, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 0, "auto_passes": 1}, "bcs": [{"region": X(0), "dofs": [1, 2, 3]}], "probes": {}, "convergence": {"probes": ["f1"], "tol_pct": 0.0001}})


def buckle(tmp):
    same(tmp, "buckle", A + "part = Box(100, 10, 4, align=A)\n", {"analysis": "buckle", "buckle": 1, "material": STEEL, "mesh": {"size_mm": 5, "refine": 1.5, "curvature_pts": 0, "auto_passes": 1}, "bcs": [{"region": X(0), "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": X(100), "vector": [-100, 0, 0]}],
         "probes": {}, "criteria": {"buckle_required": 2}, "convergence": {"probes": ["bf1"], "tol_pct": 0.0001}})


def heat(tmp):
    same(tmp, "heat", BLOCK, {"analysis": "thermal", "time": {"end_s": 6, "dt_s": 1.5, "outputs": 2}, "material": {**STEEL, "conductivity_W_mK": 45, "specific_heat_J_kgK": 460}, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 0, "auto_passes": 1}, "thermal": {"initial_C": 20},
         "bcs": [{"region": X(0), "temperature_C": 100}], "loads": [], "probes": {"t": {"region": X(60), "field": "T", "comp": "T", "reduce": "mean"}}, "convergence": {"probes": ["t"], "tol_pct": 0.0001}})


def contact(tmp):  # a stiffness that follows the first mesh size: both passes must use the same one, so the numbers settle
    z = lambda at, **k: {"plane": {"axis": "z", "at": at}, **k}
    s = {"analysis": "static", "part_solid": 1, "material": STEEL, "mesh": {"size_mm": 5, "refine": 1.5, "curvature_pts": 0, "auto_passes": 1, "auto_refine": False}, "mating_parts": [{"name": "TOP", "solid": 2, "material": STEEL}],
         "regions": {"A": z(8), "B": z(8, body="TOP"), "SIDE": {**X(0), "body": "TOP"}, "BACK": {"plane": {"axis": "y", "at": 0}, "body": "TOP"}, "CAP": z(16, body="TOP")}, "bcs": [{"region": z(0), "dofs": [1, 2, 3]}, {"region": "SIDE", "dofs": [1]}, {"region": "BACK", "dofs": [2]}],
         "connections": [{"name": "J", "type": "contact", "a": "A", "b": "B"}], "loads": [{"type": "pressure", "region": "CAP", "p_MPa": 10}], "probes": {"vm": VM, "u": UZ}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}, "convergence": {"probes": ["u"], "tol_pct": 0.00001}}
    with mock.patch.dict(os.environ, RATCHET_CORES="2"): rc, R, log, o = check(tmp, "contact", TWO, s)  # few cores: a small model on many takes the same number either way, and then nothing waits
    mp = R.get("mesh_passes") or {}; ps = mp.get("passes") or [{}]
    cond("contact: the second pass starts from the solved mesh and ends with a result", rc in (0, 1) and mp.get("run") == 2 and log.count("nothing to solve") == 1 and ps[1]["coarse_nodes"] == ps[0]["fine_nodes"], [rc, ps, o[-900:]])
    turn = [log.find(w) for w in ("[fine] waits for the coarse mesh", "[coarse] ccx done", "[fine] ccx started")]
    cond("contact: the finer mesh of the first pass is solved after the coarser one", -1 < turn[0] < turn[1] < turn[2] and log.count("waits for the coarse mesh") == 1, turn)
    cond("contact: the displacement stays where it was", all(abs(p["change_pct"]["u"]) < 1.5 for p in ps), ps)



EDGE = A + "part = Compound(children=[Box(20, 20, 8, align=A), Pos(0, 0, 8) * Box(40, 20, 4, align=A)])\n"
def edge(size=6, **mesh):  # a held beam that is pressed down beyond the block under it: they touch in a narrow strip along the block's upper edge (x = 20), narrower than one element
    z = lambda at, **k: {"plane": {"axis": "z", "at": at}, **k}
    return {"analysis": "static", "part_solid": 1, "material": STEEL, "mesh": {"size_mm": size, "refine": 1.5, "curvature_pts": 0, **mesh}, "mating_parts": [{"name": "BEAM", "solid": 2, "material": STEEL}],
            "regions": {"A": z(8), "B": z(8, body="BEAM"), "HELD": {**X(0), "body": "BEAM"}, "TIP": {**X(40), "body": "BEAM"}}, "bcs": [{"region": z(0), "dofs": [1, 2, 3]}, {"region": "HELD", "dofs": [1, 2, 3]}],
            "connections": [{"name": "J", "type": "contact", "a": "A", "b": "B"}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -20]}], "probes": {"vm": VM, "u": UZ}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}, "convergence": {"probes": ["vm", "u"], "tol_pct": 2}}


def patch(tmp):  # two parts touch in a strip the first meshes cannot see: the check solves both again with smaller elements there, also in the run that builds the shape
    rc, R, log, o = check(tmp, "patch", EDGE, edge(auto_passes=1)); mp = R.get("mesh_passes") or {}; print("   ", rc, mp, [(p["name"], round(p["ratio"], 2)) for p in ((R.get("levels") or {}).get("fine") or {}).get("contact_patches", [])], flush=True)
    cond("patch: the contact gets a finer mesh in the first pass", log.count("solving again with the mesh refined there") == 1, o[-900:])
    cond("patch: and the check ends with a result", rc in (0, 1) and mp.get("run", 0) >= 1 and "could not be built" not in log, [rc, o[-900:]])



BUSY = """import sys; f = sys.argv.pop(1); src = open(f, encoding="utf-8").read(); end = "\\nif not WARM.get(\\"lib\\")"; assert src.count(end) == 1
new = "\\nlate_was = too_late\\ndef too_late(*n): return 150.0 if len(CONTACT_T) > 1 else late_was(*n)\\nlate_said = too_late\\n"
sys.argv[0] = __file__ = f; sys.path.insert(0, __import__("os").path.dirname(f)); exec(compile(src.replace(end, new + end), f, "exec"))
"""


def busy(tmp):  # the same pair on a slow computer: the finer mesh at the contact would take too long. The check says so and names the contact, and the one button solves just that mesh
    drv = Path(tmp) / "busy.py"; drv.write_text(BUSY, encoding="utf-8"); by = (drv, APP / "engine.py"); rc, R, log, o = check(tmp, "busy", EDGE, edge(), by); mp = R.get("mesh_passes") or {}; p1 = (mp.get("passes") or [{}])[-1]
    cond("busy: not proven, and it names the contact", rc == 1 and not R["pass"] and mp.get("stop") == "time_limit" and mp.get("open_contacts") == ["J"] and mp.get("next_s") == 150 and "too large where 'J' touches" in mp["stop_reason"], [rc, mp, o[-600:]])
    with mock.patch.dict(os.environ, RATCHET_FINER="1"): rc, J, log, o = check(tmp, "busy", EDGE, edge(), by)
    m2 = J.get("mesh_passes") or {}; p2 = (m2.get("passes") or [{}])[-1]; print("   ", p1, p2, m2.get("stop_reason"), [(p["name"], p["ratio"]) for p in J["levels"]["fine"].get("contact_patches", [])], flush=True)
    cond("busy: asked for, both meshes get smaller elements there and nowhere else", (p2.get("coarse_mm"), p2.get("fine_mm")) == (p1["coarse_mm"], p1["fine_mm"]) and p2["fine_nodes"] > p1["fine_nodes"] and p2["coarse_nodes"] > p1["coarse_nodes"] and [a["auto"] for a in J.get("auto_refine") or []] == ["J"] and log.count("solving again with the mesh refined there") == 1, [m2, J.get("auto_refine"), o[-600:]])
    left = J["levels"]["fine"]["contact_patches"][0]["ratio"] < 0.5; cond("busy: it is still not proven only when it still names the contact or a mesh to wait for", J["pass"] or left == (m2.get("open_contacts") == ["J"]) and left == ("still too large where 'J' touches" in (m2.get("stop_reason") or "")), [J["pass"], m2])


HURRY = """import sys; f = sys.argv.pop(1); src = open(f, encoding="utf-8").read(); assert src.count("\\nWAIT_S = contract.WAIT_S") == 1
sys.argv[0] = __file__ = f; sys.path.insert(0, __import__("os").path.dirname(f)); exec(compile(src.replace("\\nWAIT_S = contract.WAIT_S", "\\nWAIT_S = 0"), f, "exec"))
"""


def hurry(tmp):  # the finer mesh of a contact check would take longer than a person waits: the given mesh becomes the finer one, one coarser is solved beside it, and the check ends with a result that names its next step
    z = lambda at, **k: {"plane": {"axis": "z", "at": at}, **k}
    s = {"analysis": "static", "part_solid": 1, "material": STEEL, "mesh": {"size_mm": 3, "refine": 1.5, "curvature_pts": 0}, "mating_parts": [{"name": "TOP", "solid": 2, "material": STEEL}],
         "regions": {"A": z(8), "B": z(8, body="TOP"), "SIDE": {**X(0), "body": "TOP"}, "BACK": {"plane": {"axis": "y", "at": 0}, "body": "TOP"}, "CAP": z(16, body="TOP")}, "bcs": [{"region": z(0), "dofs": [1, 2, 3]}, {"region": "SIDE", "dofs": [1]}, {"region": "BACK", "dofs": [2]}],
         "connections": [{"name": "J", "type": "contact", "a": "A", "b": "B"}], "loads": [{"type": "pressure", "region": "CAP", "p_MPa": 60}], "probes": {"vm": VM, "u": UZ}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}, "convergence": {"probes": ["u"], "tol_pct": 0.00001}}
    drv = Path(tmp) / "hurry.py"; drv.write_text(HURRY, encoding="utf-8"); pd = Path(tmp) / "hurry"; (pd / "cad").mkdir(parents=True); (pd / "cad/part.py").write_text(TWO, encoding="utf-8")
    def go():
        (pd / "setup.json").write_text(json.dumps(s), encoding="utf-8")
        with mock.patch.dict(os.environ, RATCHET_CORES="2"): r = testkit.run(drv, APP / "engine.py", pd)
        f = pd / "results.json"; return r.returncode, json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}, (pd / "log.jsonl").read_text(encoding="utf-8"), r.stdout[-900:] + r.stderr[-900:]
    rc, R, log, o = go(); mp = R.get("mesh_passes") or {}; ps = mp.get("passes") or [{}]; L = R.get("levels") or {}
    cond("hurry: it ends after the given mesh and one coarser, not proven, and says why", rc == 1 and mp.get("run") == 1 and mp.get("stop") == "time_limit" and not R["pass"] and (ps[0]["coarse_mm"], ps[0]["fine_mm"]) == (4.5, 3) and "set the element size to 2 mm" in mp["stop_reason"], [rc, mp, o])
    cond("hurry: two meshes are solved, the finer one is the given one", log.count("ccx started") == 2 and ps[0]["coarse_nodes"] < ps[0]["fine_nodes"] and [L[t]["nodes"] for t in ("coarse", "fine")] == [ps[0]["coarse_nodes"], ps[0]["fine_nodes"]], [[x for x in log.splitlines() if "ccx started" in x], ps])
    s["criteria"]["sf_required"] = 1.4; rc, J, log, o = go()
    cond("hurry: another limit reads both again and ends the same way", J.get("reused") and J["mesh_passes"]["stop"] == "time_limit" and J["sf"]["stress_MPa"] == R["sf"]["stress_MPa"] and all(J["levels"][t]["nodes"] == L[t]["nodes"] for t in L), [rc, J.get("reused"), J.get("mesh_passes"), o])
    testkit.run(APP / "engine.py", pd, "faces"); f = next(x["id"] for x in json.loads((pd / "cad/faces.json").read_text(encoding="utf-8")) if abs(x["centroid"][1] - 20) < 1e-6 and abs(x["centroid"][2] - 4) < 1e-6)
    s["loads"].append({"type": "pressure", "region": {"and": [{"faces": [f]}, {"cylinder": {"center": [15, 20, 4], "axis": "y", "radius": 3.2, "inside": True}}]}, "p_MPa": 10}); rc, J, log, o = go(); ps = (J.get("mesh_passes") or {}).get("passes") or [{}]
    cond("hurry: a circle that holds an element of the given mesh but none of the coarser one: the finer mesh is solved after all, and the check ends with a result", (ps[0].get("coarse_mm"), ps[0].get("fine_mm")) == (3, 2) and "so the finer one is solved after all" in log, [rc, J.get("mesh_passes"), o])


QUIET = """import sys; f = sys.argv.pop(1); free = sys.argv.pop(1); src = open(f, encoding="utf-8").read(); end = "\\nif not WARM.get(\\"lib\\")"; assert src.count(end) == 1
new = "\\nread_ = solvers.result_blocks\\ndef inf_(p, *a, **k):\\n    B = read_(p, *a, **k)\\n    if os.path.basename(str(p)) == 'fine' and not PATIENT[0]: B['DISP'] = [np.hstack([b[:, :1], b[:, 1:] * np.inf]) for b in B['DISP']]\\n    return B\\nsolvers.result_blocks = inf_\\n" + ("mem_free = lambda: 1e6\\n" if free == "full" else "mem_free = lambda: 64e9\\ncontract.old_fast = lambda: False\\n")
sys.argv[0] = __file__ = f; sys.path.insert(0, __import__("os").path.dirname(f)); exec(compile(src.replace(end, new + end), f, "exec"))
"""


def quiet(tmp):  # CalculiX ends with exit code 0 and numbers that are not finite: with too little free memory for that mesh it is a full memory, and the check goes on one mesh coarser; with enough it is a part that is not held
    s = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 0}, "bcs": [{"region": X(0), "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": X(60), "vector": [0, 0, -100]}],
         "probes": {"vm": VM, "u": UZ}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}, "convergence": {"probes": ["u"], "tol_pct": 0.001}}
    drv = Path(tmp) / "quiet.py"; drv.write_text(QUIET, encoding="utf-8")
    rc, R, log, o = check(tmp, "quiet-full", BLOCK, s, by=[drv, APP / "engine.py", "full"]); mp = R.get("mesh_passes") or {}; ps = mp.get("passes") or [{}]
    cond("quiet: a full memory that the solver does not name ends on the mesh that fits, and says so", (mp.get("run"), mp.get("stop")) == (1, "node_limit") and (ps[0]["coarse_mm"], ps[0]["fine_mm"]) == (9, 6) and rc == 1 and not R["pass"] and "element size 4 mm) needs more memory than this computer has free" in mp["stop_reason"] and "close other programs and check again" in mp["stop_reason"], [rc, mp, o[-1200:]])
    rc, R, log, o = check(tmp, "quiet-held", BLOCK, s, by=[drv, APP / "engine.py", "enough"]); cond("quiet: with enough memory it says that a part is not held", rc == 2 and not R and "a part is not held" in o, [rc, o[-1200:]])


def corner(tmp):  # the highest stress sits beside a sharp inside corner and changes less with every pass (25, 15, 7 %): the check does not give up before its last one, a turned piston settled there in the third (7.5, 3.9, 0.7 %)
    s = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 4, "refine": 1.5, "curvature_pts": 0}, "bcs": [{"region": {"plane": {"axis": "z", "at": 40}}, "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": X(60), "vector": [0, 0, -100]}],
         "probes": {"vm": VM, "u": UZ}, "criteria": {"stress_probe": "vm", "sf_required": 1.5, "exclude": [{"region": {"plane": {"axis": "z", "at": 40}}, "distance_mm": 4}]}, "convergence": {"probes": ["vm", "u"], "tol_pct": 2}}
    rc, R, log, o = check(tmp, "corner", ELL, s); k = 2.2 / R["sf"]["value"]; s["loads"][0]["vector"][2] /= k; rc, R, log, o = check(tmp, "corner", ELL, s); sf = R["sf"]["value"]; at = R["sf"]["at"]; mp = R["mesh_passes"]
    cond("corner: found, also when the highest point is the one beside it", at.get("corner_deg") and abs(at["corner_deg"] - 90) < 3, at)
    cond("corner: every pass is made, and it stays not proven", rc == 1 and mp["run"] == 3 and mp["stop"] == "pass_cap" and not R["pass"] and "wide_margin" not in R, [rc, sf, mp])


def groove(tmp):  # a square groove in a round bar: every angle on its edge is 90 degrees, whatever the curved elements beside it look like
    s = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 5, "refine": 1.5, "curvature_pts": 0, "auto_passes": 1}, "bcs": [{"region": {"plane": {"axis": "z", "at": 0}}, "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": {"plane": {"axis": "z", "at": 60}}, "vector": [0, 0, 20000]}],
         "probes": {"vm": VM, "u": UZ}, "criteria": {"stress_probe": "vm", "sf_required": 1.5, "exclude": [{"region": {"plane": {"axis": "z", "at": 0}}, "distance_mm": 6}, {"region": {"plane": {"axis": "z", "at": 60}}, "distance_mm": 6}]}, "convergence": {"probes": ["vm", "u"], "tol_pct": 2}}
    rc, R, log, o = check(tmp, "groove", A + "H = (Align.CENTER, Align.CENTER, Align.MIN)\npart = Cylinder(20, 60, align=H) - Pos(0, 0, 29) * (Cylinder(21, 2.5, align=H) - Cylinder(17, 2.5, align=H))\n", s); at = (R.get("sf") or {}).get("at") or {}
    cond("groove: its corner has 90 degrees", at.get("corner_deg") and abs(at["corner_deg"] - 90) < 3, [rc, at, o[-400:]])


def clamped(tmp):  # the highest stress sits on the sharp edge of a clamped face and only grows (11, then 17 %): no finer mesh is solved, unless one may still tell that the part holds
    s = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 4, "refine": 1.5, "curvature_pts": 0}, "bcs": [{"region": X(0), "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": X(100), "vector": [15000, 0, 0]}],
         "probes": {"vm": VM, "u": UZ}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}, "convergence": {"probes": ["vm", "u"], "tol_pct": 2}}
    rc, R, log, o = check(tmp, "clamped", A + "part = Box(100, 20, 10, align=A)\n", s); mp = R.get("mesh_passes") or {}
    cond("clamped: it ends after the first pass and names the edge", rc == 1 and (mp.get("run"), mp.get("stop")) == (1, "singular") and "the edge of the support" in mp["stop_reason"] and not R["pass"], [rc, mp, (R.get("sf") or {}).get("at"), o[-400:]])
    h = mp["passes"][0]["fine_mm"]; k = 1.5 * (h / 0.1) ** 0.5 * 0.95 / R["sf"]["value"]; s["loads"][0]["vector"][0] /= k; rc, R, log, o = check(tmp, "clamped", A + "part = Box(100, 20, 10, align=A)\n", s); mp = R.get("mesh_passes") or {}
    cond("clamped: a light load, where the next mesh may still prove a wide margin: it is solved", mp.get("run", 0) > 1, [rc, R.get("sf"), mp, R.get("wide_margin")])


FAIL = """import sys; f = sys.argv.pop(1); kind = sys.argv.pop(1); src = open(f, encoding="utf-8").read(); end = "\\nif not WARM.get(\\"lib\\")"; assert src.count(end) == 1
new = "\\nsolve_ = level_solve\\ndef level_solve(tag, *a):\\n    if PASS[0] == 2: log('fea', f'[{tag}] made to fail'); shutil.copytree(path('fea', 'last-pass'), path('was')); raise " + kind + "(2)\\n    return solve_(tag, *a)\\n"
sys.argv[0] = __file__ = f; sys.path.insert(0, __import__("os").path.dirname(f)); exec(compile(src.replace(end, new + end), f, "exec"))
"""


def failed(tmp):  # the finer pass gives no result after it took over the last mesh: the pass before it is the result again, with both of its meshes
    s = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 0, "auto_passes": 1, "local": [{"box": {"x": [0, 8]}, "size_mm": 4}]}, "bcs": [{"region": X(0), "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": X(60), "vector": [0, 0, -100]}],
         "probes": {"vm": VM, "u": UZ}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}, "convergence": {"probes": ["u"], "tol_pct": 0.001}}
    one = {**s, "mesh": {**s["mesh"], "auto_passes": 0}}; rc, F, _, o = check(tmp, "failed-one", BLOCK, one); fd = Path(tmp) / "failed-one"; drv = Path(tmp) / "fail.py"; drv.write_text(FAIL, encoding="utf-8")
    keep = ("fea/coarse/job.inp", "fea/fine/job.inp", "mesh/part-coarse.inp", "mesh/part-fine.inp")
    for kind, code in (("NoRoom", "node_limit"), ("TooLong", "time_limit"), ("NoMesh", "no_mesh")):
        name = "failed-" + kind; pd = Path(tmp) / name; (pd / "cad").mkdir(parents=True); (pd / "cad/part.py").write_text(BLOCK, encoding="utf-8"); (pd / "setup.json").write_text(json.dumps(s), encoding="utf-8")
        r = testkit.run(drv, APP / "engine.py", kind, pd); R = json.loads((pd / "results.json").read_text(encoding="utf-8")) if (pd / "results.json").is_file() else {}; log = (pd / "log.jsonl").read_text(encoding="utf-8"); mp = R.get("mesh_passes") or {}
        cond(f"{kind}: the finer pass had taken over the last mesh and failed; the pass before it is the result", r.returncode == 1 and log.count("nothing to solve") == 1 and log.count("made to fail") == 1 and mp.get("run") == 1 and mp.get("stop") == code and not R["pass"], [r.returncode, mp, r.stdout[-700:] + r.stderr[-700:]])
        L, G = R.get("levels") or {}, F["levels"]; cond(f"{kind}: both levels have the numbers of a check with one pass", all((L.get(t) or {}).get("nodes") == G[t]["nodes"] and L[t]["probes"] == G[t]["probes"] for t in ("coarse", "fine")) and R["mesh"]["size_mm"] == 6, {t: ((L.get(t) or {}).get("probes"), G[t]["probes"]) for t in G})
        was = [f.relative_to(pd / "was") for f in (pd / "was").rglob("*") if f.is_file()]; odd = [str(f) for f in was if not (pd / f).is_file() or (pd / f).read_bytes() != (pd / "was" / f).read_bytes()]
        text = lambda d, f: (d / f).read_text(encoding="utf-8").replace(d.as_posix(), "") if (d / f).is_file() else None; odd += [f for f in keep if text(pd, f) is None or text(pd, f) != text(fd, f)]
        cond(f"{kind}: so do its files, and nothing is left over", not odd and len(was) > 10 and not (pd / "fea/last-pass").exists(), [len(was), odd])
    s["criteria"]["sf_required"] = 1.4; s["mesh"]["auto_passes"] = 0; rc, J, log, o = check(tmp, name, BLOCK, s)
    cond("another limit reads both of its meshes again", J.get("reused") and all(J["levels"][t].get("reused") and J["levels"][t]["probes"] == F["levels"][t]["probes"] for t in ("coarse", "fine")), [J.get("reused"), o[-500:]])


def held(tmp):  # another program holds a file of the last mesh: both levels are solved again
    src = re.search(r"def twin.*?\n\n\n", (APP / "engine.py").read_text(encoding="utf-8"), re.S).group(0); said = []; d = Path(tmp) / "held"; (d / "fea/fine").mkdir(parents=True)
    class Os:
        path = os.path
        def link(self, a, b): raise PermissionError(13, "held by another program", a)
    class Sh:
        copyfile = Os.link
        def copytree(self, a, b, copy_function): copy_function(a, b)
    gone = []; ns = {"os": Os(), "shutil": Sh(), "pass_files": lambda: ["half"], "drop": gone.append, "join_viz": lambda: None, "path": lambda *p: str(d.joinpath(*p)), "NODES": {"fine": 5}, "QUAL": {}, "INV": {}, "log": lambda *a, **k: said.append(a[1])}; exec(src, ns)
    cond("a held file: said, and the level is solved again", ns["hand_down"]({}, {str(d / "fea/fine"): str(d / "fea/fine"), str(d / "mesh/part-fine.inp"): "x"}) is False and "solved again" in said[0] and ns["NODES"] == {"fine": 5} and gone == ["half"], [said, gone])


FIRST = """import sys; f = sys.argv.pop(1); src = open(f, encoding="utf-8").read(); end = "\\nif not WARM.get(\\"lib\\")"; assert src.count(end) == 1
new = "\\nend_ = end_mesh\\ndef end_mesh(): time.sleep(1); log('cad', 'a line of the part'); end_()\\ndef level(SU, tag, *a):\\n    if tag == 'coarse': time.sleep(1); die(2, 'setup', 'Nothing holds the separate piece')\\n    while True: check_abort(); time.sleep(0.01)\\n"
sys.argv[0] = __file__ = f; sys.path.insert(0, __import__("os").path.dirname(f)); exec(compile(src.replace(end, new + end), f, "exec"))
"""


def first(tmp):  # one level fails for a reason of its own while the other still works: that reason is the last error of the run, not the one of the level that was stopped for it
    drv = Path(tmp) / "first.py"; drv.write_text(FIRST, encoding="utf-8"); s = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 6}, "bcs": [{"region": X(0), "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": X(60), "vector": [0, 0, -100]}], "probes": {"u": UZ}}
    rc, R, log, o = check(tmp, "first", BLOCK, s, by=[drv, APP / "engine.py"]); from console import server; why = server.fail_cause(o); cond("first: the real reason is the one that is shown, also when another line comes after it", rc == 2 and not R and why == "Nothing holds the separate piece" and "a line of the part" in o.strip().splitlines()[-1] and "other mesh level" not in o + log, [rc, why, o[-500:]])


def minutes(tmp):  # the minutes said before a finer mesh of a contact check are close to what it takes: the solve times of an assembly of 22 parts, whose two finer meshes took 86 and 361 s
    src = re.search(r"def contact_time.*?(?=def too_late)", (APP / "engine.py").read_text(encoding="utf-8"), re.S).group(0); ns = {"math": math, "CONTACT_T": {33254: 24.0, 58446: 58.0}, "EXT_OFF": [True]}; exec(src, ns)
    s = sum(ns["contact_time"](n, True) for n in (70955, 140134)); cond("minutes: the finer meshes of the assembly take the time that is said, within 15 %", abs(s / 447 - 1) < 0.15, round(s))


def lost(tmp):  # the files of the last solve are gone (Free up space) or cut: a new limit solves again, with the same numbers
    import contract, space, zones
    s = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 0, "auto_passes": 0}, "bcs": [{"region": X(0), "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": X(60), "vector": [0, 0, -100]}], "probes": {"vm": VM, "u": UZ}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}}
    pd = Path(tmp) / "lost"; frd = pd / "fea/fine/job.frd"; stamp = pd / "fea/fine" / zones.STAMP; rc, R, _, o = check(tmp, "lost", BLOCK, s); was = {t: l["probes"] for t, l in (R.get("levels") or {}).items()}
    def cut(): b = frd.read_bytes(); frd.write_bytes(b[:len(b) * 7 // 10])
    def old(): d = json.loads(stamp.read_text(encoding="utf-8")); d.pop("sizes", None); stamp.write_text(json.dumps(d), encoding="utf-8")
    for i, (what, break_, again) in enumerate((("after Free up space", lambda: [os.remove(f) for f, _ in space.work_files(pd)], 0), ("a cut result file", cut, 1), ("a missing solver log", (pd / "fea/fine/ccx.log").unlink, 1), ("a stamp without sizes", old, 1), ("nothing lost", lambda: None, 2))):
        break_(); s["criteria"]["sf_required"] = 1.4 - i / 100; rc, J, _, o = check(tmp, "lost", BLOCK, s)
        cond(f"{what}: {2 - again} of the two meshes solved again, the numbers are the same", rc == 0 and o.count("nothing to solve") == again and {t: l["probes"] for t, l in (J.get("levels") or {}).items()} == was, [rc, o.count("nothing to solve"), o[-500:]])
        if rc: check(tmp, "lost", BLOCK, s)  # whole again for the next one
    k = lambda: (zones.deck_key("a", stamp), zones._hashes(s, "g")[0]); a = k()
    with mock.patch.object(contract, "version", lambda: "0.0.1"): b = k()
    with mock.patch.object(contract, "ccx_exe", lambda: sys.executable): c = k()
    with mock.patch.object(zones.solvers, "external", lambda: (mock.Mock(title="Other 2.0"), None)): d = k()
    cond("another app version, another CalculiX and an external solver each solve again", a == k() and all(len({x[i] for x in (a, b, c, d)}) == 4 for i in (0, 1)), [a, b, c, d])


def shaken(tmp):  # shaking and damping come in after the solve: another level, spectrum, range or damping reads the kept frequencies again and gives the numbers of a new solve; all else solves again
    import zones; OLD = "the model is the one already solved"
    num = lambda R: {t: {k: v for k, v in l.items() if k in ("probes", "stress", "stress_at", "judged", "modes", "response", "peaks", "random", "shock", "preload")} for t, l in (R.get("levels") or {}).items()}
    def near(a, b): return near(list(a.values()), list(b.values())) if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() else len(a) == len(b) and all(map(near, a, b)) if isinstance(a, list) and isinstance(b, list) else a == b or isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-6 * max(abs(a), abs(b), 1e-9)
    base = {"modes": 4, "material": STEEL, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 0, "auto_passes": 0}, "bcs": [{"region": X(0), "dofs": [1, 2, 3]}], "damping": {"ratio": 0.02}, "loads": [],
            "probes": {"vm": VM, "a": {"region": X(60), "field": "A", "comp": "az", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}}
    pull = {"preload": {"loads": [{"type": "force", "region": X(60), "vector": [5000, 0, 0]}]}}; shake = {"type": "base_accel", "accel_g": 1, "direction": [0, 0, 1]}
    for an, more, new, other in (
            ("random", {"random": {"direction": [0, 0, 1], "psd_g2_Hz": [[20, 0.01], [5000, 0.01]]}, "mesh": {**base["mesh"], "auto_passes": 1}, "convergence": {"probes": ["vm"], "tol_pct": 0.0001}},
             {"random": {"direction": [0, 1, 0], "psd_g2_Hz": [[20, 0.01], [3000, 0.05]]}}, {"modes": 5}),
            ("shock", {"shock": {"direction": [0, 0, 1], "spectrum_g": [[10, 5], [2000, 50]]}, **pull}, {"shock": {"direction": [0, 1, 1], "spectrum_g": [[10, 9], [2000, 90]], "combine": "cqc"}, "damping": {"ratio": 0.05}}, {"material": {**STEEL, "density_t_mm3": 5e-9}}),
            ("harmonic", {"harmonic": {"f_min_Hz": 500, "f_max_Hz": 6000, "points": 10}, "loads": [shake, {"type": "force", "region": X(60), "vector": [0, 0, 10]}], "damping": None, "material": {**STEEL, "damping_ratio": 0.02}},
             {"harmonic": {"f_min_Hz": 300, "f_max_Hz": 7000, "points": 14}, "material": {**STEEL, "damping_ratio": 0.04}}, {"loads": [shake, {"type": "force", "region": X(60), "vector": [0, 0, 20]}]})):
        s = {k: v for k, v in {**base, "analysis": an, **more}.items() if v is not None}; go = lambda x: check(tmp, an, BLOCK, x); rc, R, _, o = go(s); s2 = {**s, **new}
        _, J, _, o2 = go(s2); _, F, _, o3 = go(s2); s3 = {**s2, **other}; _, _, _, o4 = go(s3)
        cond(f"{an}: another shaking or damping solves nothing", J.get("reused") is True and o2.count(OLD) == 2 and num(J) != num(R), [rc, o[-300:], o2[-500:]])
        cond(f"{an}: the same setup sent again is solved again, with the numbers that were made without a solve", not F.get("reused") and OLD not in o3 and len(num(F)) == 2 and near(num(J), num(F)) and near(J["sf"], F["sf"]), [o3[-300:], num(J), num(F)])
        cond(f"{an}: another {next(iter(other))} is solved again", OLD not in o4 and "ccx done" in o4, o4[-500:])
        h = lambda **k: zones._hashes({**s, **k}, "g")[0]; m = s["material"]
        cond(f"{an}: what the solver works with stays in the key", h(**new) == h() and len({h(), h(modes=9), h(loads=[{**shake, "accel_g": 3}]), h(preload={"loads": []}), h(bcs=[]), h(connections=[1]), h(mesh={"size_mm": 5}), h(material={**m, "density_t_mm3": 1e-9}), h(material={**m, "E_MPa": 1e5}), h(shell={}), h(mating_parts=[{"name": "b"}])}) == 11)
    k = lambda an: zones._hashes({"analysis": an, "material": STEEL, "damping": {"ratio": 0.1}}, "g")[0] != zones._hashes({"analysis": an, "material": STEEL, "damping": {"ratio": 0.2}}, "g")[0]
    cond("damping stays in the key of a run over time, where the solver works with it", k("transient") and not k("random"))


ALL = (static, modal, away, buckle, heat, contact, patch, busy, hurry, quiet, corner, clamped, groove, failed, held, first, minutes, lost, shaken)
if __name__ == "__main__":
    want = [f for f in ALL if f.__name__ in sys.argv[1:]] or ALL
    with tempfile.TemporaryDirectory(prefix="passes-", ignore_cleanup_errors=True) as tmp:
        for f in want: print(f.__name__); f(tmp)
    print("FAILED" if fails else "all pass", fails or ""); sys.exit(bool(fails))
