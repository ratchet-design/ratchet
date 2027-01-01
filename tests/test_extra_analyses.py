"""Extra analyses after a full solve (jobs.extra_setup, jobs.extra_analyses). Run from the repository folder: pixi run python tests/test_extra_analyses.py
Hand-worked cases: a ticked modal checkbox stages analyses/modal/ with analysis modal and 6 modes (the setup's steps, probes, criteria, fatigue and optimize
left out); a ticked buckle keeps the static loads with 3 buckle modes; a shell setup keeps its shell block for modal and buckle; fatigue is not an Analyses checkbox, so nothing runs
for it; a failed engine run is noted and the main result stays as it is. The last cases solve a small column for real."""
import json, os, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "console"))
import contract  # noqa: E402
import jobs  # noqa: E402
import size  # noqa: E402

fails, n = [], [0]
def check(name, ok):
    n[0] += 1
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: fails.append(name)

S = {"analysis": "static", "material": {"E_MPa": 200000, "nu": 0.3, "density_t_mm3": 7.85e-9, "yield_MPa": 500}, "mesh": {"size_mm": 2},
     "loads": [{"type": "force", "F": [0, 0, -100]}], "steps": [{"name": "a", "loads": []}], "probes": {"p": {}}, "convergence": {"probes": ["p"]}, "checks": [{"probe": "p", "target": 1}], "criteria": {"exclude": []},
     "optimize": {}, "fatigue": {}, "fdm": {}}
m = jobs.extra_setup(S, "modal")
check("modal setup: analysis modal with 6 modes", m["analysis"] == "modal" and m["modes"] == 6)
check("modal setup: steps, probes, convergence, checks, criteria, fatigue, optimize left out; loads empty", not {"steps", "probes", "convergence", "checks", "fatigue", "optimize", "fdm"} & set(m) and m["loads"] == [] and m["criteria"] == {})
check("modal setup keeps the material and mesh", m["material"] == S["material"] and m["mesh"] == S["mesh"])
b = jobs.extra_setup(S, "buckle")
check("buckle setup: 3 buckle modes and the static loads", b["analysis"] == "buckle" and b["buckle"] == 3 and b["loads"] == S["loads"] and "modes" not in b)
sh_m = jobs.extra_setup({**S, "shell": {"faces": [6], "thickness_mm": 2}}, "modal")
sh_b = jobs.extra_setup({**S, "shell": {"faces": [6], "thickness_mm": 2}}, "buckle")
check("shell keeps its shell block for modal and buckle", sh_m["analysis"] == "modal" and sh_m["shell"] == {"faces": [6], "thickness_mm": 2} and sh_b["analysis"] == "buckle" and sh_b["shell"] == {"faces": [6], "thickness_mm": 2})

def run(analyses, rc_engine=0, setup=S):
    pd = Path(tempfile.mkdtemp())
    (pd / "cad").mkdir(); (pd / "cad" / "part.py").write_text("part = None\n", encoding="utf-8")
    (pd / "brief.json").write_text(json.dumps({"process": "mill", "analyses": analyses}), encoding="utf-8")
    (pd / "setup.json").write_text(json.dumps(setup), encoding="utf-8")
    calls, notes = [], []
    orig = size.run_engine
    size.run_engine = lambda d, *mode: (calls.append(Path(d).name), rc_engine)[1]
    try: jobs.extra_analyses(pd, notes.append)
    finally: size.run_engine = orig
    return pd, calls, notes

pd, calls, notes = run(["modal", "buckle", "fatigue"])
check("ticked modal and buckle each run once; fatigue does not", calls == ["modal", "buckle"])
sm = json.loads((pd / "analyses" / "modal" / "setup.json").read_text(encoding="utf-8"))
check("analyses/modal/setup.json is the modal setup, with brief and cad staged", sm["analysis"] == "modal" and sm["modes"] == 6 and (pd / "analyses" / "modal" / "brief.json").is_file() and (pd / "analyses" / "modal" / "cad" / "part.py").is_file())
check("the extra setup is also kept under .mcp", json.loads((pd / ".mcp" / "analysis-buckle.json").read_text(encoding="utf-8"))["buckle"] == 3)
check("a solved extra run is noted", any("Extra analysis modal solved" in x for x in notes) and any("Extra analysis buckle solved" in x for x in notes))
check("no fatigue folder is made", not (pd / "analyses" / "fatigue").exists())

pd2, calls2, notes2 = run(["modal"], rc_engine=5)
check("a refused extra run is noted, not raised", calls2 == ["modal"] and any("did not solve (exit 5)" in x and "main result is unchanged" in x for x in notes2))

push = {"type": "force", "F": [0, 0, -100]}; only = lambda *names: {**{k: v for k, v in S.items() if k != "loads"}, "steps": [{"name": x, "loads": [push]} for x in names]}
pd7, calls7, notes7 = run(["buckle"], setup=only("a"))
check("buckling of a part whose one load case is a step: its loads", calls7 == ["buckle"] and json.loads((pd7 / "analyses" / "buckle" / "setup.json").read_text(encoding="utf-8"))["loads"] == [push])
pd8, calls8, notes8 = run(["modal", "buckle"], setup=only("a", "b"))
check("several load cases: buckling is not run, and the log says what to do", calls8 == ["modal"] and any("this setup has 2 load cases. Check Buckling on its own" in x for x in notes8))

pd3, calls3, notes3 = run([])
check("no ticked analyses: nothing runs and nothing is noted", calls3 == [] and notes3 == [])

pd5 = Path(tempfile.mkdtemp()); (pd5 / "cad").mkdir(); (pd5 / "cad" / "part.py").write_text("part = None\n", encoding="utf-8")
for nm in ("modal", "buckle"): (pd5 / "analyses" / nm).mkdir(parents=True); (pd5 / "analyses" / nm / "results.json").write_text("{}", encoding="utf-8")
(pd5 / "analyses" / "modal" / contract.EXTRA_MARK).write_text("console\n", encoding="utf-8")  # a console-run modal (marked); the buckle has no marker: AI-made over MCP
(pd5 / "brief.json").write_text(json.dumps({"process": "mill", "analyses": ["buckle"]}), encoding="utf-8")
(pd5 / "setup.json").write_text(json.dumps(S), encoding="utf-8")
orig5 = size.run_engine
size.run_engine = lambda d, *mode: 0
try: jobs.extra_analyses(pd5, lambda m: None)
finally: size.run_engine = orig5
check("unticked console-run modal: its marked analyses/modal/ folder is removed on the solve", not (pd5 / "analyses" / "modal").exists())
check("ticked buckle: its folder is rerun and marked as console-run", (pd5 / "analyses" / "buckle" / "setup.json").is_file() and (pd5 / "analyses" / "buckle" / contract.EXTRA_MARK).is_file())
pd6 = Path(tempfile.mkdtemp())
(pd6 / "analyses" / "modal").mkdir(parents=True); (pd6 / "analyses" / "modal" / "results.json").write_text("{}", encoding="utf-8")
(pd6 / "analyses" / "buckle").mkdir(parents=True); (pd6 / "analyses" / "buckle" / contract.EXTRA_MARK).write_text("console\n", encoding="utf-8")
(pd6 / "brief.json").write_text(json.dumps({"process": "mill"}), encoding="utf-8")
orig6 = size.run_engine
size.run_engine = lambda d, *mode: 0
try: jobs.extra_analyses(pd6, lambda m: None)
finally: size.run_engine = orig6
check("unmarked (MCP-made) modal is kept when unticked", (pd6 / "analyses" / "modal" / "results.json").is_file())
check("marked buckle with no checkbox is removed", not (pd6 / "analyses" / "buckle").exists())

import server  # noqa: E402
check("marked unticked folder is hidden", not server.shown_analysis(pd5 / "analyses" / "buckle", {"analyses": []}) and server.shown_analysis(pd5 / "analyses" / "buckle", {"analyses": ["buckle"]}))
check("unmarked folder is shown whether or not ticked", server.shown_analysis(pd6 / "analyses" / "modal", {}) and server.shown_analysis(pd6 / "analyses" / "modal", {"analyses": ["buckle"]}))
check("a non-extra folder is always shown", server.shown_analysis(pd6 / "analyses" / "topo", {}))

pd4, calls4, notes4 = run(["modal", "buckle"], setup={**S, "shell": {"faces": [6], "thickness_mm": 2}})
check("a shell setup runs ticked modal and buckle", calls4 == ["modal", "buckle"] and any("Extra analysis modal solved" in x for x in notes4) and any("Extra analysis buckle solved" in x for x in notes4))

# Real solves of one small column: the extra runs take the main check's sizes, shape and mesh
pd9 = Path(tempfile.mkdtemp()); (pd9 / "cad").mkdir(); PARAMS = pd9 / "cad" / "params.json"; os.environ["RATCHET_PICS"] = "later"  # no pictures
(pd9 / "cad" / "part.py").write_text("import json, os\nfrom build123d import Box, Align\nP = {'t': 5.0}\nif os.path.exists('params.json'): P.update(json.load(open('params.json')))\npart = Box(10, P['t'], 40, align=(Align.MIN, Align.MIN, Align.MIN))\n", encoding="utf-8")
column = {"analysis": "static", "material": {"E_MPa": 200000, "nu": 0.3, "density_t_mm3": 7.85e-9, "yield_MPa": 350}, "mesh": {"size_mm": 5}, "bcs": [{"region": "FOOT", "dofs": [1, 2, 3]}],
          "loads": [{"type": "force", "region": "TOP", "vector": [0, 0, -100]}]}
def main_check(side, **more):
    regions = {"FOOT": {"plane": {"axis": "z", "at": 0}}, "TOP": {"plane": {"axis": "z", "at": 40}}, "SIDE": {"plane": {"axis": "y", "at": side}}}
    (pd9 / "setup.json").write_text(json.dumps({**column, "regions": regions, **more}), encoding="utf-8"); size.run_engine(str(pd9)); return kg(pd9)
def extra(*names):
    (pd9 / "brief.json").write_text(json.dumps({"analyses": names}), encoding="utf-8"); jobs.extra_analyses(pd9, print); return [kg(pd9 / "analyses" / x) for x in names]
def kg(d): return round(json.loads((d / "results.json").read_text(encoding="utf-8"))["volume_mm3"] * 7.85e-6, 6) if (d / "results.json").is_file() else None
def said(text): return text in (pd9 / "analyses" / "modal" / "log.jsonl").read_text(encoding="utf-8")
of = lambda t: round(10 * t * 40 * 7.85e-6, 6)  # kg of the column t mm thick

PARAMS.write_text('{"t": 8}', encoding="utf-8"); got = main_check(8), extra("modal", "buckle")
check(f"changed size: modal and buckle weigh what the main check weighs {got}", got == (of(8), [of(8), of(8)]))
check("changed size: the shape and the mesh of the main check are used again", said("not read again") and said("reused the mesh"))
got = main_check("=t"), extra("modal")
check(f"a setup with =t solves {got}", got == (of(8), [of(8)]))
PARAMS.write_text('{"t": 6}', encoding="utf-8"); got = extra("modal")
check(f"a size edited after the main check: the shape is built again {got}", got == [of(6)] and not said("not read again"))
PARAMS.unlink(); got = main_check(5), extra("modal")
check(f"no params.json: part.py's own sizes {got}", got == (of(5), [of(5)]))
(pd9 / "cad" / "part.py").unlink(); got = main_check(5), extra("modal")
check(f"a part with only cad/part.step solves {got}", got == (of(5), [of(5)]))

# The frequencies of the last check are read again when a limit changed, and never when something else did
A = pd9 / "analyses"; full = lambda **k: main_check(5, probes={"u": {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}}, **k); limit = lambda v: [{"probe": "u", "max": v}]
hz = lambda name="modal": {t: l["probes"] for t, l in json.loads((A / name / "results.json").read_text(encoding="utf-8"))["levels"].items()}
twice = lambda name="modal": (A / name / "log.jsonl").read_text(encoding="utf-8").count("nothing to solve")
full(checks=limit(1)); extra("modal", "buckle"); was = hz(), hz("buckle"); full(checks=limit(2)); extra("modal", "buckle")
check("a new limit: the frequencies are not solved again and are the same", twice() == 2 and hz() == was[0]); again = hz("buckle"); off = max(abs(again[t][k] / v - 1) for t, l in was[1].items() for k, v in l.items() if v)
check(f"a new limit: buckling is solved again as before, off by {off:.1e}", twice("buckle") == 0 and off < 1e-4)  # several threads add up in another order each time
stiff = {**column["material"], "E_MPa": 100000}; full(checks=limit(2), material=stiff); extra("modal"); f = hz()["fine"]["f1"] / was[0]["fine"]["f1"]
check(f"another material: solved again, half the stiffness gives 0.707 of the frequency {f:.4f}", twice() == 0 and abs(f - 0.5 ** 0.5) < 1e-3)
full(checks=limit(3), material=stiff); os.environ["MAX_NODES"] = "10"; extra("modal"); os.environ.pop("MAX_NODES")
left = [p.relative_to(A / "modal").as_posix() for p in (A / "modal").rglob("*") if p.is_file() and (p.name in ("results.json", "report.md") or p.parent.name in ("pics", "viz") and p.stem not in ("mesh", "cad"))]
check(f"an extra run that is refused shows nothing of the last one {left}", left == [])
extra("modal"); check("the run after it gives the frequencies of this material", abs(hz()["fine"]["f1"] / was[0]["fine"]["f1"] - f) < 1e-6)
orig = size.run_engine; size.run_engine = lambda d, *mode: 2  # stopped before the engine did anything
try: extra("modal")
finally: size.run_engine = orig
check("a stopped extra run leaves no result", not (A / "modal" / "results.json").exists() and not (pd9 / ".mcp" / "solved-before").exists() and "RATCHET_REREAD" not in os.environ)
(A / "modal" / contract.EXTRA_MARK).unlink(missing_ok=True); extra("modal"); check("a folder that the check did not make itself is not read", twice() == 0)

print(f"{n[0] - len(fails)} passed, {len(fails)} failed")
sys.exit(1 if fails else 0)
