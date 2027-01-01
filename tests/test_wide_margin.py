"""A part that is safe by a wide margin passes, and one that is too weak by a wide margin fails, although the peak at its held edge has not settled (margin.py); close to the limit it stays not proven.
A block of 100 x 20 x 10 mm, held at x = 0 and pushed down at x = 100: its highest stress sits at the edge of the held face and grows with every finer mesh.
Usage (from app/): pixi run python tests/test_wide_margin.py [rule]   rule: without the solves. Exit 1 on any failure."""
import json, math, subprocess, sys, tempfile
from pathlib import Path
import testkit
from testkit import FAIL, ok as cond

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "console"))
import oskit  # noqa: E402,F401
import margin, server, zones  # noqa: E402


print("the rule")
SU = {"analysis": "static", "material": {"yield_MPa": 350}, "probes": {"vm": {"field": "S", "comp": "mises"}, "u": {"field": "U"}, "sy": {"field": "S", "comp": "yy"}}}


def judge(sf=50.0, req=2.0, co=100.0, fi=110.0, ch=None, before=None, su=None, h=2.0, **k):
    passes = [{"change_pct": c} for c in (before, ch or {"vm": 100 * (fi / co - 1)}) if c]
    a, b = {"stress": co, **k.pop("coarse", {})}, {"stress": fi, **k.pop("fine", {})}
    return margin.judge({**SU, **(su or {})}, a, b, passes, h, 1.5, 2, sf and {"value": sf, "required": req}, k.pop("parts", None), k.pop("fat", None), k.pop("fdl", None), k.pop("checks", ()), k.pop("worse", 1.0), k.pop("bkl", None), endless=k.pop("endless", ()))


w = judge()
cond("SF 50 of 2 with a stress that grew 10%", w and w["pass"] and w["end_mm"] == 0.1 and abs(w["times"] - 20 ** 0.5) < 0.01 and w["value"] == 11.1, w)
cond("one sentence says it", w and w["words"].startswith("Peak stress still changed") and "safety factor 11.1, needs 2." in w["words"], w)
cond("close to the limit: no", judge(sf=2.5) is None and judge(sf=8.9) is None and judge(sf=9) is not None)
cond("a steeper growth than a crack's counts as measured", judge(sf=35, co=100, fi=150) is None and judge(sf=120, co=100, fi=150)["rows"][0]["exponent"] == 1.0)
cond("... also the one of the pass before", judge(sf=30, before={"vm": 50.0}) is None)
cond("a finer mesh is worth its time only when it can still tell: near the margin on either side, not far from it or past it", [margin.could_tell(v, 1.5, c, 3.0, 1.5) for v, c in ((7, 5), (10, 5), (3, 5), (0.7, 10), (0.4, 10))] == [True, False, False, True, False])
cond("a coarse mesh is judged at the same 0.1 mm edge", judge(h=20.0)["times"] > 14 and judge(h=0.5)["end_mm"] == 0.025)
cond("a stress that fell counts like one that grew", judge(sf=8, co=110, fi=100) is None and judge(co=110, fi=100) is not None)
w = judge(ch={"vm": 10.0, "u": 5.0})
cond("an unsettled displacement that nothing is held against: the margin decides, and the sentence names it", w and w["pass"] and "Peak stress and deflection still changed 10% and 5% on the finer mesh." in w["words"], w)
cond("... one that is held against a target: no", judge(ch={"vm": 10.0, "u": 5.0}, checks=[{"probe": "u"}]) is None and judge(ch={"vm": 10.0, "u": 1.0}, checks=[{"probe": "u"}]) is not None)
cond("... one that changes more than a crack's stress widens the margin", judge(sf=35, ch={"vm": 10.0, "u": 50.0}) is None and judge(sf=120, ch={"vm": 10.0, "u": -40.0})["rows"][0]["exponent"] > 1)
w = judge(sf=8, co=100, fi=101, ch={"vm": 1.0, "u": 5.0}); cond("... and no stress counts as settled beside it", w is None and "Deflection still changed 5% on" in judge(co=100, fi=101, ch={"vm": 1.0, "u": 5.0})["words"], w)
cond("an unsettled temperature: no", judge(ch={"vm": 10.0, "t": 5.0}, su={"probes": {**SU["probes"], "t": {"field": "NT"}}}) is None)
cond("an unsettled stress that is held against a target: no", judge(ch={"vm": 10.0, "sy": 5.0}, checks=[{"probe": "sy"}]) is None and judge(ch={"vm": 10.0, "sy": 5.0}) is not None)
cond("no two meshes, no answer", margin.judge(SU, {}, {"stress": 1}, [], 2, 1.5, 2, {"value": 500, "required": 2}) is None and judge(co=0, ch={"vm": float("inf")}) is None)
cond("other analyses and yielding or rubber bodies: no", all(judge(sf=5000, su=s) is None for s in ({"analysis": "transient"}, {"analysis": "harmonic"}, {"analysis": "buckle"}, {"nonlinear": {"plasticity": True}}, {"material": {"hyperelastic": {}}})))
cond("a stress on a sharp contact edge never counts as settled", judge(sf=4, co=100, fi=101, endless={"PART"}) is None and judge(co=100, fi=101, endless={"PART"})["pass"] is True and judge(co=100, fi=101) is None)
two = lambda **k: judge(ch={"vm": 10.0}, coarse={"parts": {"UP": {"stress_max_MPa": 100}}}, parts={"UP": {"pass": True, "sf": 4, "required": 2, "stress_max_MPa": 101}}, **k)
cond("... nor that of another body on such an edge", two() is not None and two(endless={"UP"}) is None)
cond("a contact on one row of points: no", judge(sf=5000, fine={"contact_patches": [{"ratio": 0.3}]}) is None and judge(fine={"contact_patches": [{"ratio": 0.8}]}) is not None)
cond("brittle: a ten times sharper edge", judge(sf=20, su={"material": {"brittle": True}}) is None and judge(sf=20) is not None and judge(sf=30, su={"material": {"brittle": True}})["end_mm"] == 0.01)
cond("fatigue needs the margin too", judge(fat={"n_min": 6.0, "required": 1.5}) is None and judge(fat={"n_min": 7.0, "required": 1.5})["what"] == "fatigue safety factor")
cond("so do printed layers", judge(fdl={"n_min": 6.0, "required": 1.5}) is None)
body = lambda s, sf, req=1.5: {"stress_max_MPa": s, "sf": sf, "required": req, "pass": True}
M2 = {"mating_parts": [{"name": "PIN", "material": {"yield_MPa": 300}}]}
cond("a body that settled counts as measured", judge(su=M2, coarse={"parts": {"PIN": body(100, 1.7)}}, parts={"PIN": body(101, 1.7)}) is not None)
cond("a body close to its limit whose stress still grows: no", judge(su=M2, coarse={"parts": {"PIN": body(100, 1.7)}}, parts={"PIN": body(110, 1.7)}) is None)
w = judge(sf=5000, su=M2, coarse={"parts": {"PIN": body(100, 20)}}, parts={"PIN": body(110, 20)})
cond("a body with its own margin, and the sentence names it", w and w["what"] == "safety factor of PIN", w)
cond("a load case that grew more than the governing one", judge(sf=12, coarse={"stress_steps": {"A": 100, "B": 50}}, fine={"stress_steps": {"A": 100.5, "B": 80}}, ch={"vm": 60.0}) is None)

print("the other side: too weak")
w = judge(sf=0.33, req=1.5, co=100, fi=114.4)
cond("SF 0.33 of 1.5 with meshes 14.4% apart: a fail", w and w["pass"] is False and w["value"] < 1.5 and w["rows"][0]["exponent"] == 0.332, w)
cond("... one sentence says why", w and w["words"].startswith("Peak stress still changed") and "Fail even at" in w["words"], w)
cond("just under the limit: not proven", judge(sf=1.4, req=1.5) is None and judge(sf=0.7, req=1.5)["pass"] is False)
cond("meshes further apart need more", judge(sf=0.33, req=1.5, co=100, fi=150) is None and judge(sf=0.33, req=1.5, before={"vm": 50.0}) is None)
cond("a stress that fell counts like one that grew", judge(sf=0.33, req=1.5, co=114.4, fi=100)["pass"] is False and judge(sf=1.4, req=1.5, co=110, fi=100) is None)
cond("a coarser mesh that was above the limit: not proven", judge(sf=0.6, req=1.5) is not None and margin.judge(SU, {"stress": 100}, {"stress": 105}, [{"change_pct": {"vm": 200.0}, "stress_MPa": [30, 90]}, {"change_pct": {"vm": 11.0}, "stress_MPa": [90, 100]}, {"change_pct": {"vm": 5.0}, "stress_MPa": [100, 105]}], 2.0, 1.5, 2, {"value": 0.6, "required": 1.5}) is None)
cond("an unsettled displacement widens it too", judge(sf=0.33, req=1.5, ch={"vm": 10.0, "u": 5.0})["pass"] is False and judge(sf=0.33, req=1.5, ch={"vm": 10.0, "u": 80.0}) is None)
cond("a run before with a lower stress on the same mesh size counts", judge(sf=0.6, req=1.5, worse=0.5) is None and judge(sf=0.6, req=1.5)["pass"] is False)
cond("any analysis and any material can be too weak", all(judge(sf=0.2, req=1.5, su=s)["pass"] is False for s in ({"analysis": "transient"}, {"analysis": "harmonic"}, {"nonlinear": {"plasticity": True}}, {"material": {"brittle": True}})))
cond("one weak body is enough, with its name", (w := judge(su=M2, coarse={"parts": {"PIN": body(100, 0.3)}}, parts={"PIN": body(110, 0.3)})) and w["pass"] is False and w["what"] == "safety factor of PIN", w)
T = {"stress_at": {"thread": "B1"}}; cond("a stress at the rim of a thread fails nothing before it has settled, one that has does, and another body still can", judge(sf=0.33, req=1.5, fine=T, fat={"n_min": 0.3, "required": 1.5}) is None and judge(sf=0.33, req=1.5)["pass"] is False and judge(sf=1.4, req=1.5, co=100, fi=100.5, ch={"vm": 0.5, "u": 3.0}, fine=T)["pass"] is False and judge(sf=0.33, req=1.5, su=M2, coarse={"parts": {"PIN": body(100, 0.3)}}, parts={"PIN": body(110, 0.3)}, fine=T)["what"] == "safety factor of PIN")
cond("so is fatigue", (w := judge(fat={"n_min": 0.3, "required": 1.5})) and w["pass"] is False and w["what"] == "fatigue safety factor", w)
cond("and a buckling factor", (w := judge(sf=None, su={"analysis": "buckle"}, ch={"bf1": -5.0}, bkl={"value": 0.4, "required": 3})) and w["pass"] is False and "1.46 times the factor" in w["words"] and judge(sf=None, su={"analysis": "buckle"}, ch={"bf1": -5.0}, bkl={"value": 2.8, "required": 3}) is None, w)
cond("a number that settled at a value too low", (w := judge(sf=1.4, req=1.5, co=100, fi=100.5, ch={"vm": 0.5, "u": 3.0})) and w["pass"] is False and "too low: 1.4, needs 1.5" in w["words"], w)

print("what every surface reads")
R = {"analysis": "static", "pass": True, "converged": False, "change_pct": {"vm": 10.0}, "sf": {"value": 50, "required": 2, "pass": True, "probe": "vm", "at": {"suggest": {"name": "Wall"}}}, "levels": {}, "mesh_passes": {"run": 2, "stop": "singular", "stop_reason": "x"}, "wide_margin": judge()}
N = {**R, "pass": False}; N.pop("wide_margin")
cond("server: a verdict", not server.unproven(R) and server.not_proven(R) == "" and server.unproven(N) and server.not_proven(N))
F = {**N, "sf": {"value": 0.33, "required": 1.5, "pass": False, "probe": "vm", "at": {"suggest": {"name": "Wall", "kind": "held", "gap_mm": 0, "region": "Wall", "distance_mm": 1, "why": "x"}}}, "wide_margin": judge(sf=0.33, req=1.5, co=100, fi=114.4)}; said = F["wide_margin"]["words"]
cond("server: too weak is a fail with its reason, and no 'not proven'", not server.unproven(F) and server.not_proven(F) == "" and server.check_fail_msg(F) == f"Solved, but a check failed: safety factor 0.33 is below the required 1.5. {said}", server.check_fail_msg(F))
with tempfile.TemporaryDirectory(prefix="wide-") as tmp:
    PF = Path(tmp) / "bar"; PF.mkdir(); (PF / "results.json").write_text(json.dumps(F), encoding="utf-8"); vs, vl = server.verdict_summary(PF), server.verdict_line(PF)
    cond("the list of parts and History: Fail", vs["sf_pass"] is False and "unproven" not in vs and vl.startswith("FAIL (SF 0.33 of 1.5 FAIL") and "too weak by a wide margin" in vl and "not converged" not in vl, [vs, vl])
import mcp_server, report  # noqa: E402
with tempfile.TemporaryDirectory(prefix="wide-") as tmp:
    PF = Path(tmp) / "bar"; PF.mkdir(); (PF / "results.json").write_text(json.dumps(F), encoding="utf-8"); m = mcp_server.rc_meaning(PF, 1); (PF / "results.json").write_text(json.dumps(N), encoding="utf-8"); m2 = mcp_server.rc_meaning(PF, 1)
    cond("the AI's text: failed, not 'not proven'", m.startswith("finished, failed") and said in m and m2.startswith("finished, not proven"), [m, m2])
cond("the printed report: Fail, Not proven, Pass", [report.verdict(x["sf"]["pass"], x) for x in (F, N, R)] == ["Fail", "Not proven", "Pass"])
cond("a zone that may be left out is still offered for a part that is too weak", bool(zones.advice(F)))
cond("server: no zone is offered for a part that is safe", zones.advice(R) is None)
js = "import('./console/static/fea-model.js').then(async (M) => { const T = await import('./console/static/report-text.js'); const [R, N, F] = JSON.parse(process.argv[1]); console.log(JSON.stringify([M.verdictOf(R), M.verdictOf(N), M.failReasons(R), T.verdict(R, false).sf, M.verdictOf(F), M.overallLine(F), T.verdict(F, false).sf])); });"
r = subprocess.run(["node", "-e", js, json.dumps([R, N, F])], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, encoding="utf-8")
if r.returncode: cond("page", False, r.stderr[-600:])
else:
    v, n, why, txt, f, line, ftxt = json.loads(r.stdout)
    cond("page: Fail with the reason, and no word of Not proven", f["state"] == "fail" and f["headline"] == "Fail: SF 0.33 below 1.5" and said in f["plain"] and not f["estimate"], f)
    cond("report: FAIL and the sentence", line == "Overall: **FAIL** (SF 0.33 below 1.5)" and "FAIL" in ftxt and said in ftxt and "NOT PROVEN" not in ftxt, [line, ftxt])
    cond("page: Pass, marked as not settled, with the sentence", v["state"] == "pass" and v["unsettled"] and v["plain"] == R["wide_margin"]["words"] and not v["steps"] and not why, [v, why])
    cond("page: without the margin it stays Not proven", n["state"] == "notproven", n)
    cond("report: PASS and the sentence", "PASS" in txt and "still changed" in txt, txt)

if "rule" not in sys.argv[1:]:
    print("solved")
    with tempfile.TemporaryDirectory(prefix="wide-") as tmp:
        PD = Path(tmp) / "block"; (PD / "cad").mkdir(parents=True)
        (PD / "cad" / "part.py").write_text("from build123d import Box, Align\npart = Box(100, 8, 10, align=(Align.MIN, Align.MIN, Align.MIN))\n", encoding="utf-8")
        plane = lambda at: {"plane": {"axis": "x", "at": at}}
        def solve(load=100.0, req=2.0, mat=None, **more):
            s = {"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9, **(mat or {})}, "mesh": {"size_mm": 3, "refine": 1.6, "curvature_pts": 0, "auto_passes": 1},
                 "bcs": [{"name": "Wall", "region": plane(0), "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": plane(100), "vector": [0, 0, -load]}],
                 "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": req}, "convergence": {"probes": ["vm"], "tol_pct": 2}, **more}
            if "steps" in more: s.pop("loads")
            (PD / "setup.json").write_text(json.dumps(s), encoding="utf-8"); r = testkit.run("engine.py", PD)
            return r.returncode, json.loads((PD / "results.json").read_text(encoding="utf-8")) if r.returncode in (0, 1) else {}, r.stdout + r.stderr
        rc, R, o = solve(10); sf = (R.get("sf") or {}).get("value"); w = R.get("wide_margin") or {}
        cond("a very safe part passes", rc == 0 and R["pass"] and w.get("pass"), [rc, R.get("change_pct"), sf, o[-500:]])
        cond("... its mesh is still said not to have settled, and the number is the measured one", R.get("converged") is False and R["mesh_passes"]["proven"] is False and sf == 350 / R["sf"]["stress_MPa"], [R.get("converged"), sf])
        rep = (PD / "report.md").read_text(encoding="utf-8")
        cond("... the report says it in words", "Overall: **PASS**" in rep and "wide margin" in rep and "Not proven" not in rep, rep[:900])
        print("       ", w.get("words")); s1 = R["sf"]["stress_MPa"]
        rc, R, o = solve(10, req=sf / 2); cond("the same stresses against a limit half as far away: not proven, as before", rc == 1 and not R["pass"] and "wide_margin" not in R and server.not_proven(R), [rc, R.get("sf")])
        rc, R, o = solve(10, req=sf / 15, mat={"brittle": True, "Sut_MPa": 350, "Suc_MPa": 350}); cond("a brittle part needs more: not proven where steel passes", rc == 1 and "wide_margin" not in R, [rc, R.get("wide_margin")])
        rc, R, o = solve(10, req=sf / 15); cond("... steel there passes", rc == 0 and R["wide_margin"]["pass"], [rc, o[-300:]])
        rc, R, o = solve(10, req=sf * 5); w5 = R.get("wide_margin") or {}; rep = (PD / "report.md").read_text(encoding="utf-8")
        cond("a limit five times higher: a fail, on meshes that have not settled", rc == 1 and R["converged"] is False and w5.get("pass") is False and "Overall: **FAIL**" in rep and "Fail even at" in rep and "Not proven" not in rep, [rc, w5, rep[:900]])
        import flags
        rc, R, o = solve(1e6); fl = (R.get("levels") or {}).get("fine"); cond("a load that makes the numbers worthless: no verdict by a wide margin beside it", rc == 1 and flags.void(fl) and "wide_margin" not in R and "wide margin" not in (PD / "report.md").read_text(encoding="utf-8"), [rc, R.get("wide_margin"), o[-300:]])
        rc, R, o = solve(10, req=sf * 1.05); cond("a limit just above it: not proven", rc == 1 and "wide_margin" not in R and server.not_proven(R), [rc, R.get("wide_margin")])
        # the promise itself: a much finer mesh at the held edge stays under the stress the sentence allows
        L = {"mesh": {"size_mm": 3, "refine": 1.6, "curvature_pts": 0, "auto_passes": 0, "local": [{"box": {"x": [0, 1], "y": [0, 8], "z": [8.5, 10]}, "size_mm": 0.4}]}}
        rc, R, o = solve(10, **L); s2 = (R.get("sf") or {}).get("stress_MPa", math.inf); cond("a mesh about five times finer at the held edge stays below what the sentence allows", s1 < s2 < s1 * w.get("times", 0), [s1, s2, w.get("times"), o[-300:]])
        print(f"        {s1:.4g} MPa, at the finer edge {s2:.4g} MPa, allowed for {s1 * w.get('times', 0):.4g} MPa")
        fat = lambda se: dict(fatigue={"Sf_MPa": se, "Sut_MPa": 500, "steps": ["push", "none"], "sf_required": 1.5}, steps=[{"name": "push", "loads": [{"type": "force", "region": plane(100), "vector": [0, 0, -10]}]}, {"name": "none", "loads": [{"type": "force", "region": plane(100), "vector": [0, 0, -0.001]}]}])
        rc, R, o = solve(10, **fat(200.0)); f = R.get("fatigue") or {}; cond("a fatigue check far from its limit passes with it", rc == 0 and f.get("pass") and any(r["what"].startswith("fatigue") for r in R["wide_margin"]["rows"]), [rc, f.get("n_min"), o[-500:]])
        rc, R, o = solve(10, **fat(200.0 * 3 / f.get("n_min", 1))); f = R.get("fatigue") or {}; cond("a fatigue check near its limit stays not proven", rc == 1 and f.get("pass") and "wide_margin" not in R, [rc, f, o[-300:]])
print("FAILED" if FAIL else "all pass", FAIL or ""); sys.exit(bool(FAIL))
