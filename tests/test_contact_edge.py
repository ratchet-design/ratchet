"""A sharp contact edge (edges.py): the stress there has no finite value, so a narrow strip is left out only when two meshes prove that, and what decides instead is right. The joint is two bolted plates that lap.
Run from app/: python tests/test_contact_edge.py [rule lap weak round end blind off body root second]"""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE)); import edges
FAIL = []
def ok(what, good, got=""): print(("ok    " if good else "FAIL  ") + what + ("" if good and not got else f"   {got}"), flush=True); FAIL.extend([] if good else [what]); return good

PRE = "from build123d import *\nA = (Align.MIN,) * 3; C = (Align.CENTER, Align.CENTER, Align.MIN); box = lambda x, y, z, *s: Pos(x, y, z) * Box(*s, align=A); rod = lambda x, y, z, d, h: Pos(x, y, z) * Cylinder(d / 2, h, align=C)\n"
LOW = "part = box(0, 0, 0, 60, 30, 8) - rod(45, 15, 0, 8, 8)\n"
UP = "upper = box(30, 0, 8, 60, 30, 8) + rod(45, 15, 16, 14, 0.5) - rod(45, 15, 8, 9, 9)\n"
ROUND = "upper = fillet(upper.edges().filter_by(GeomType.CIRCLE).filter_by(lambda e: abs(e.center().Z - 8) < 1e-6), 0.5)\n"  # the edge that presses is rounded
SECOND = "lies on another sharp contact edge, of TOUCH"


def setup(yield_MPa=250):
    steel = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": yield_MPa, "density_t_mm3": 7.85e-9}; pl = lambda a, at, b=None: {"plane": {"axis": a, "at": at}, **({"body": b} if b else {})}
    return {"analysis": "static", "material": steel, "mesh": {"size_mm": 2.4, "refine": 1.5}, "mating_parts": [{"name": "UPPER", "step": "inputs/upper.step", "material": {**steel, "yield_MPa": 250}}],
            "regions": {"WALL": pl("x", 0), "END": pl("x", 90, "UPPER"), "LOW": pl("z", 8), "UP": pl("z", 8, "UPPER"), "HEAD": pl("z", 16.5, "UPPER"), "THREAD": {"cylinder": {"center": [45, 15, 4], "axis": "z", "radius": 4}}},
            "bcs": [{"region": "WALL", "dofs": [1, 2, 3]}], "loads": [{"type": "distributed", "region": "END", "vector": [1000, 0, 0]}],
            "connections": [{"name": "TOUCH", "type": "contact", "a": "LOW", "b": "UP", "friction": 0.2}, {"name": "M8", "type": "bolt", "head": "HEAD", "thread": "THREAD", "d_mm": 8, "preload_N": 10000}],
            "probes": {"vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}, "umax": {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}},
            "convergence": {"probes": ["vm_max", "umax"], "tol_pct": 5}, "criteria": {"stress_probe": "vm_max", "sf_required": 1.5}}


def full(D, su, upper=None, low=None):  # a full check in the folder D -> (results.json, seconds)
    if upper: [(D / x).mkdir(parents=True, exist_ok=True) for x in ("cad", "inputs")]; (D / "cad/part.py").write_text(PRE + (low or LOW)); subprocess.run([sys.executable, "-c", PRE + upper + f"export_step(upper, {str(D / 'inputs/upper.step')!r})"], check=True)
    (D / "setup.json").write_text(json.dumps(su)); t = time.time(); r = subprocess.run([sys.executable, "engine.py", str(D), "full"], text=True, capture_output=True, cwd=HERE, env={**os.environ, "PYTHONUTF8": "1", "ENGINE_LOCK": str(D / "lock")}); t = time.time() - t
    print("\n".join(l[:600] for l in (r.stdout + r.stderr).splitlines() if "@progress" not in l and any(w in l for w in ("[mesh]", "[check]", "[fea]", "Traceback", "Error"))), flush=True)
    try: print("      seconds per pass " + str([(p["nodes"], {k: round(v, 1) for k, v in p["stages"].items() if v >= 1}) for p in json.loads((D / "fea/timing-full.json").read_text()).get("passes") or []]))
    except (OSError, ValueError): pass
    if r.returncode not in (0, 1): print((r.stdout + r.stderr)[-2500:])
    R = json.loads((D / "results.json").read_text("utf-8")) if (D / "results.json").exists() else {}; sf = R.get("sf") or {}
    print(f"      {t:.1f} s, exit {r.returncode}, stress {sf.get('stress_MPa')}, factor {sf.get('value')}, by {sf.get('by', 'stress')}, passes {[(p['fine_nodes'], p.get('stress_MPa'), {k: round(v, 2) for k, v in (p.get('change_pct') or {}).items()}) for p in (R.get('mesh_passes') or {}).get('passes', [])]}, stop {(R.get('mesh_passes') or {}).get('stop')}\n      {json.dumps(R.get('contact_edge'))}", flush=True); return R, t


def rule():
    J = lambda v, g=10, b=0.5, p=80, **k: edges.judge(g, b, v, 1.5, p, 250, 1.0, **k)
    ok("nothing is left out when the stress at the edge hardly grows", not J([150, 143, 140], g=3)["proved"]); ok("nor when the stress beside it moves too", not J([150, 143, 140], b=2.5)["proved"] and not J([150, 143, 140], g=27, b=-5)["proved"] and J([150, 143, 140], g=27, b=-4.4)["proved"])
    a = J([150, 143, 140]); ok("the same verdict at three widths counts", a["proved"] and a["steady"] and abs(a["sf"] - 250 / 143) < 1e-9 and a["by"] == "stress", a)
    ok("another verdict at half the width is not proven", J([170, 143, 140])["steady"] is False); a = J([150, 143, 140], p=200); ok("the contact pressure decides when it is worse", a["by"] == "pressure" and abs(a["sf"] - 1.25) < 1e-9 and a["steady"], a)
    a = J([150, 143, 140], p=140, seen=(135, 140, 125)); ok("a pressure whose whole range is under the limit passes, and the range is named", a["steady"] and "between 120 and 145 MPa" in a["sentence"], a)
    a = J([150, 143, 140], p=160, seen=(150, 160, 145)); ok("a range that crosses the limit decides nothing", a["steady"] is False and a["open"] == "edge_pressure" and "between 135 and 170 MPa" in a["why"], a)
    a = J([150, 143, 140], p=190, seen=(185, 190, 180)); ok("one that is over the limit everywhere fails", a["steady"] and a["by"] == "pressure" and a["sf"] < 1.5, a)
    import numpy as np; x = np.arange(0, 100.5); M = np.c_[x, 0 * x, 0 * x]; one = np.ones(len(x)); ok("a load on one end of a long edge is not averaged away", abs((h := edges.hardest(M, 200 * x / 100, one, 4))[0] - 196) < 1e-9 and h[1][0] > 95 and abs(edges.hardest(M, 90 * one, one, 4)[0] - 90) < 1e-9)


    why = lambda full=None, a=None, n=1, of=3, c=True, **mh: edges.unseen(mh, n, of, full, c, lambda: a and (a, "words"))
    got = [why(), why(auto_refine=False), why(of=1), why(n=3), why(full="no room"), why(a="node_limit"), why(a="time_limit"), why(c=False)]
    ok("the check knows why it may not look at the edge", got == [None, "off", "off", "last", "points", "points", "time", "uncompared"], got)
    e = {"name": "TOUCH", "width": 1.0, "centre": np.array([10.0, 0, 0])}; T = {k: edges.unseen_words(e, "PART", k) for k in edges.UNSEEN}
    ok("each reason is said in words, with what to do", all(edges.UNSEEN[k][0] in t and t.endswith("ound that edge") for k, t in T.items()) and "Switch it on" in T["off"] and "Allow more meshes" in T["last"] and "stress of UPPER sits" in edges.unseen_words(e, "UPPER", "body"), T)
    ok("a look counts only where its two meshes had their small elements", edges.seen(e, [[12.4, 0, 0]]) and not edges.seen(e, [[12.6, 0, 0]]) and not edges.seen(e, []))


def lap(D):
    R, t = full(D, setup(), UP); sf, e = R.get("sf") or {}, R.get("contact_edge") or {}
    if (R.get("mesh_passes") or {}).get("stop") == "time_limit" and not sys.argv[1:]: print("NOT TESTED: lap, weak, blind, off, body, second and end. This solver is too slow here: the check stopped at its time limit before the edge could be looked at. Name the blocks to insist"); return False
    ok("the strip along the edge is left out", abs(e.get("width", 0) - 1) < 1e-6, e); ok("the stress outside it is the one of the threaded hole, not the 127.8 MPa two coarse meshes agree on", 143 < sf.get("stress_MPa", 0) < 148, sf.get("stress_MPa"))  # 143.9 at 2.4 mm and 146.4 at 1.9 mm; friction that holds ten times stiffer moved the first from 144.5
    ok("the factor is about 1.71 and it passes", 1.69 < (sf.get("value") or 0) < 1.74 and R.get("pass") is True and R.get("converged") is True, (sf.get("value"), R.get("pass"), R.get("converged")))
    T = (D / "report.md").read_text("utf-8") if (D / "report.md").exists() else ""; ok("the record says it in one sentence", T.count("has no finite value") == 1, T.count("has no finite value")); print(f"time  {t:.1f} s (wanted: under 60)"); return True


def one_end(D):  # a wide shelf screwed on with two bolts and loaded at one of its corners: the long edge of the plate below, x = 60, presses hard at that end only. Little preload and a base that is held from below: otherwise the hole of either bolt has the highest stress. The loaded corner is a face of its own: as a box its area, and with it the largest displacement, moved by 8 to 12 % from mesh to mesh
    global LOW
    was, LOW = LOW, "part = box(0, 0, 0, 60, 120, 8) - rod(45, 20, 0, 8, 8) - rod(45, 100, 0, 8, 8)\n"
    s = setup(); s["mesh"]["size_mm"] = 4; R_ = s["regions"]; R_["WALL"] = {"plane": {"axis": "z", "at": 0}}; bolt = {**s["connections"].pop(), "preload_N": 3000}; R_.pop("HEAD"), R_.pop("THREAD")
    for i, y in ((1, 20), (2, 100)):
        R_[f"HEAD{i}"] = {"and": [{"plane": {"axis": "z", "at": 16.5}}, {"box": {"y": [y - 10, y + 10]}}], "body": "UPPER"}; R_[f"THREAD{i}"] = {"cylinder": {"center": [45, y, 4], "axis": "z", "radius": 4}}
        s["connections"].append({**bolt, "name": f"M8_{i}", "head": f"HEAD{i}", "thread": f"THREAD{i}"})
    s["loads"] = [{"type": "distributed", "region": "END", "vector": [0, 0, -1500]}]
    try: R, _ = full(D, s, "upper = box(30, 0, 8, 60, 120, 8) + rod(45, 20, 16, 14, 0.5) + rod(45, 100, 16, 14, 0.5) - rod(45, 20, 8, 9, 9) - rod(45, 100, 8, 9, 9) - box(89.5, 30, 8, 1, 90, 8)\n")
    finally: LOW = was
    e = R.get("contact_edge") or {}; p = e.get("pressure") or {}; at = e.get("hardest") or [0, 999, 0]
    ok("the pressure is that of the loaded end, not the mean of the long edge", at[0] > 59 and at[1] < 40, (at, p)); ok("and it lies between the lowest and the highest that the meshes allow", bool(p) and 0 < p["low"] <= p["pressure"] <= p["high"] < 1.5 * p["low"], p)


def weak(D):  # after lap: the same joint of a weaker steel, judged from the stresses there
    R, _ = full(D, setup(200)); sf = R.get("sf") or {}; ok("a joint that is too weak outside the strip still fails", R.get("contact_edge") and sf.get("pass") is False and R.get("pass") is False and R.get("converged") is True and 1.35 < sf["value"] < 1.39, (sf.get("value"), R.get("converged")))
    ok("and nobody speaks of a second sharp edge there", bool(R.get("contact_edge")) and SECOND not in R["contact_edge"]["sentence"], (sf.get("at"), (R.get("contact_edge") or {}).get("sentence")))


def blind(D):  # the lap joint with large deflection: the rule may not run. At 2 mm the first two meshes agree on 159 MPa, a settled Pass without edges.blind, and with elements small enough at that edge it is 233 MPa
    s = setup(); s["mesh"]["size_mm"] = 2.0; s["nonlinear"] = {"large_deflection": True}
    R, _ = full(D, s, UP); mp = R.get("mesh_passes") or {}; c = [abs(v) for v in (R.get("change_pct") or {"": 99}).values()]
    ok("two meshes agree on a stress at the sharp edge, and that settles nothing", max(c) < 5 and (R.get("sf") or {}).get("pass") is True and R.get("pass") is False and R.get("converged") is False and mp.get("stop") == "edge_open" and "with large deflection" in (mp.get("stop_reason") or ""), (R.get("change_pct"), R.get("pass"), R.get("converged"), mp.get("stop"), mp.get("stop_reason"), (R.get("sf") or {}).get("at")))


def off(D):  # the lap joint with automatic refinement off: nobody looks at that edge, so the first two meshes, which agree on 159 MPa, prove nothing
    s = setup(); s["mesh"].update(size_mm=2.0, auto_passes=0)
    R, _ = full(D, s, UP); mp = R.get("mesh_passes") or {}; c = [abs(v) for v in (R.get("change_pct") or {"": 99}).values()]
    ok("with automatic refinement off two meshes that agree at the sharp edge settle nothing", max(c) < 5 and (R.get("sf") or {}).get("pass") is True and R.get("pass") is False and R.get("converged") is False and (mp.get("stop"), mp.get("unseen")) == ("edge_open", "off") and "automatic refinement is off" in (mp.get("stop_reason") or ""), (R.get("change_pct"), R.get("pass"), R.get("converged"), mp.get("stop"), mp.get("unseen"), mp.get("stop_reason"), (R.get("sf") or {}).get("at"), (R.get("parts") or {}).get("UPPER")))


def body(D):  # the lap joint with the threaded hole left out: the highest stress of the plate on top sits on the sharp edge of its own hole, which presses on the plate below. That edge gets the same look as one of the main part. The size matters: at 1.9, 2.0, 2.2 and 2.4 mm the check ends with "not proven" instead
    s = setup(); s["mesh"]["size_mm"] = 2.1; s["criteria"]["exclude"] = [{"region": "THREAD", "distance_mm": 3}]; s["mating_parts"][0]["criteria"] = {"sf_required": 0.5}
    get = lambda R: (R.get("pass"), R.get("converged"), (R.get("mesh_passes") or {}).get("stop"), (R.get("mesh_passes") or {}).get("unseen"), {k: v for k, v in (R["parts"]["UPPER"] if R.get("parts") else {}).items() if k in ("stress_max_MPa", "stress_all_MPa", "at", "sf", "value_all", "pass", "contact_edge")})
    R, t0 = full(D, s, UP); u = (R.get("parts") or {}).get("UPPER") or {}; e = u.get("contact_edge") or {}
    ok("the edge of the plate on top is looked at, and it passes", R.get("pass") is True and R.get("converged") is True and e.get("growth_pct", 0) >= 5 and e.get("steady") is True and u["stress_max_MPa"] < u["stress_all_MPa"], get(R))
    if not e: return
    T = (D / "report.md").read_text("utf-8"); ok("the record says it in one sentence", T.count("has no finite value") == 1 and "On UPPER: The stress right" in T, T.count("has no finite value"))
    half, raw = 250 / e["stress_MPa"][0], u["value_all"]; print(f"      half a width {half:.3f}, measured {raw:.3f}, outside {e['sf_stress']:.3f}, pressure {e['pressure']['sf']}")
    for need, what in ((1.05 * e["sf_stress"], "above what the stress outside the strip allows"), ((half + raw) / 2, "between the factor at half the width and the measured one")):
        s["mating_parts"][0]["criteria"]["sf_required"] = need; R, t = full(D, s); ok(f"a needed value {what} does not pass", R.get("pass") is False, (need, t, get(R)))
    s["mating_parts"][0]["criteria"]["sf_required"] = 0.5; R, t = full(D, s); ok("the look is remembered when only the needed value changes", R.get("pass") is True and R.get("reused") is True and t < t0 / 2, (t, R.get("reused"), get(R)))


def rounded(D):
    R, _ = full(D, setup(), UP + ROUND); mp = R.get("mesh_passes") or {}; ok("and nobody is told to round it", "Round the corner" not in (mp.get("stop_reason") or "") and mp.get("stop") != "singular", (mp.get("stop"), mp.get("stop_reason"))); ok("a rounded edge never gets a strip", bool(R.get("sf")) and not R.get("contact_edge") and "zones" not in R["sf"], R.get("contact_edge"))


def stand(size, z):  # a plate held at x = 0 and loaded at x = 100 that stands on a block, 20 mm high, which it touches at the height z
    pl = lambda a, at, b=None: {"plane": {"axis": a, "at": at}, **({"body": b} if b else {})}; s = setup(350); s["mesh"]["size_mm"] = size; s["mating_parts"][0]["material"]["yield_MPa"] = 2000
    s["regions"] = {"WALL": pl("x", 0), "END": pl("x", 100), "PAD": pl("z", z), "BASE": pl("z", z, "UPPER"), "FOOT": pl("z", z - 20, "UPPER")}; s["bcs"].append({"region": "FOOT", "dofs": [1, 2, 3]}); s["loads"][0]["vector"] = [0, 0, -10000]
    s["connections"] = [{"name": "TOUCH", "type": "contact", "a": "PAD", "b": "BASE", "friction": 0.2}]; return s


def root(D):  # that plate with a pad 1 mm high under it. The rounding of 0.5 mm at the foot of the pad begins inside the 2.5 mm that would be left out along the pad's sharp edge. On a mesh with small elements there it carries 597 MPa: factor 0.59
    import solvers; alone = bool(solvers.external()[1]); s = stand(5 if alone else 4, -1); s["criteria"]["sf_required"] = 1.2
    if alone: s["mesh"]["auto_passes"] = 0; s["convergence"]["tol_pct"] = 10  # CalculiX alone: two coarse meshes that agree, and nobody looks at the edge. With the mesh of 4 mm the 5 min for a check with contact decided which meshes were solved, so the result hung on the speed of the machine
    R, _ = full(D, s, "upper = box(45, -5, -21, 50, 40, 20)\n", "part = box(0, 0, 0, 100, 30, 20) + box(60, 0, -1, 20, 30, 1)\npart = fillet(part.edges().filter_by(Axis.Y).filter_by(lambda e: abs(e.center().Z) < 1e-6 and 50 < e.center().X < 90), 0.5)\n")
    sf = R.get("sf") or {}
    if alone:
        w = (R.get("edge_open") or {}).get("words", ""); T = (D / "report.md").read_text("utf-8"); C = [l for l in T.splitlines() if l.startswith("| Verdict stress") or "vm_max" in l]
        return ok("a Fail whose contact edge was not refined stays a Fail, says so once and is not called converged", R.get("pass") is False and sf.get("pass") is False and not R.get("contact_edge") and "TOUCH was not refined; it can be higher" in w and T.count(w) == 1 and "| Not refined at the contact edge |" in T and "MPa" in T and not any("| Converged |" in l for l in C), (sf.get("value"), sf.get("stress_MPa"), R.get("edge_open"), R.get("mesh_passes"), [l for l in T.splitlines() if "onverged" in l or "refined" in l]))
    ok("a rounding that begins inside the strip counts with its own stress", R.get("pass") is False and 0.5 < (sf.get("value") or 9) < 0.65, (R.get("pass"), sf.get("value"), sf.get("stress_MPa")))
    ok("and nobody speaks of a second sharp edge there, or of one that was not refined", bool(R.get("contact_edge")) and SECOND not in R["contact_edge"]["sentence"] and not R.get("edge_open"), ((R.get("contact_edge") or {}).get("sentence"), R.get("edge_open")))


def second(D):  # the plate lies flat on a narrower block. At 3 mm the strip goes along one side edge of the plate, and the largest stress outside it, 304 MPa, sits at the other side edge, at the end of the block: factor 1.15. Outside a strip along the end of the block it is 163 to 188 MPa on small elements. The Fail stays, but it says where it comes from
    R, _ = full(D, stand(3, 0), "upper = box(45, -5, -20, 35, 40, 20)\n", "part = box(0, 0, 0, 100, 30, 20)\n"); sf, e = R.get("sf") or {}, R.get("contact_edge") or {}; T = (D / "report.md").read_text("utf-8") if (D / "report.md").exists() else ""
    ok("a Fail from a second sharp edge stays a Fail and says so", R.get("pass") is False and sf.get("pass") is False and SECOND in e.get("sentence", "") and SECOND in T, (R.get("converged"), sf.get("value"), sf.get("at"), e.get("sentence")))


if __name__ == "__main__":
    want = sys.argv[1:] or ["rule", "lap", "weak", "round", "end", "blind", "off", "body", "root", "second"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as T:
        if "rule" in want: rule()
        done = ("lap" in want or "weak" in want) and lap(Path(T) / "lap")
        if "weak" in want and done: weak(Path(T) / "lap")
        if "round" in want: rounded(Path(T) / "round")
        if "blind" in want and (done or "lap" not in want): blind(Path(T) / "blind")
        if "off" in want and (done or "lap" not in want): off(Path(T) / "off")
        if "body" in want and (done or "lap" not in want): body(Path(T) / "body")
        if "root" in want: root(Path(T) / "root")
        if "second" in want and (done or "lap" not in want): second(Path(T) / "second")
        if "end" in want and (done or "lap" not in want): one_end(Path(T) / "end")
    print("FAILED: " + "; ".join(FAIL) if FAIL else "all good"); sys.exit(bool(FAIL))
