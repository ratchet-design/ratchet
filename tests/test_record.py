"""The calculation record (record.py) speaks as the page does: no region ids or setup keys, zero is zero against the size of the loads, one name for one thing,
and one sentence for a run that nothing judges, the same in the record, on the page and in the MCP answers.
Usage (from app/): pixi run python tests/test_record.py   No solver needed. Exit 1 on any failure."""
import copy, json, re, shutil, subprocess, sys
import testkit
APP = testkit.APP; sys.path.insert(0, str(APP / "console"))
import contract, record, setuppic  # noqa: E402

bad = 0
def check(name, ok, got=""):
    global bad
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"\n      {str(got)[:900]}")); bad += not ok


SU = json.loads((APP / "examples/bolted-joint/setup.json").read_text(encoding="utf-8"))
PROBED = {**copy.deepcopy(SU), "probes": {"gap_uz": {"region": "UP", "field": "U", "comp": "uz", "reduce": "max"}}, "convergence": {"probes": ["gap_uz"], "tol_pct": 5}}
eq = lambda gross, f, m: {"applied_force": [0.0, 0.0, 6.8e-13], "applied_moment": [7.2e-12, -5.4e-12, 0.0], "reaction_force": f, "reaction_moment": m, "force_residual": f, "moment_residual": m, "gross_force_N": gross,
                          "force_residual_pct": 1e-9 if gross else None, "moment_residual_pct": 1e-9 if gross else None, "force_residual_ref": f"the gross load {gross:g} N" if gross else None, "moment_residual_ref": f"{gross * 24.5:g} N mm" if gross else None}
re_ = lambda f, m: {"force": f, "moment": m, "at": [0.0, 7.75, 10.0]}
FINE = {"solver": {"ran": "calculix", "name": "CalculiX", "version": "2.24", "why": "the external solver is switched off"}, "nodes": 2905, "elements": 1500, "load_cases": "in_order", "probes": {"gap_uz": 0.0021}, "steps": {"preload": {"gap_uz": 0.0021}, "static": {"gap_uz": 0.001}},
        "connections": {"C1": {"preload": {"normal_N": 2500.0, "shear_N": 4.8e-06, "force": [2.1e-07, 0.0, -2500.0], "on_body": "PART"}}, "B1": {"preload": {"axial_N": 2500.0, "shear_N": 4.8e-06}}},
        "bolts_held": {"B1": "The bolt 'B1' is held on the flat ring under its head and on the flat ring under its nut."},
        "reactions": {"X0": {"preload": re_([2.09e-07, 0.0, 0.0], [0.0, 0.0, 12.9035]), "static": re_([-2.2e-07, 0.0, 0.0], [0.0, 0.0, 4.911])}},
        "equilibrium": {"preload": eq(0.0, [2.09e-07, 2.95e-07, -4.2e-13], [4.8e-06, -3.4e-06, -2.9e-08]), "static": eq(4000.0, [-2.2e-07, 8.7e-08, -9.4e-14], [5.2e-07, -4.0e-06, 2.0e-06])}}
body = {"material": "steel", "mass_kg": 0.0043, "stress_max_MPa": 48.13, "umag_max_mm": 0.0024, "sf": 5.194, "required": None, "pass": None, "at": {"xyz": [2.1, 5.08, 0.0], "step": "preload"}}
R = {"analysis": "static", "pass": True, "converged": True, "sf": None, "sf_missing": True, "checks": [], "mesh": {"size_mm": 2.5, "refine": 1.5}, "change_pct": {"gap_uz": 0.4}, "solver": {"ran": "calculix", "name": "CalculiX", "version": "2.24", "why": "the external solver is switched off"},
     "levels": {"coarse": {**FINE, "nodes": 1280}, "fine": FINE}, "parts": {"PART": body, "UPPER": {**body, "sf": 5.193}}}
t = "\n".join(record.lines(PROBED, R))
finer = lambda *a: [x for x in record.lines(PROBED, {**R, "auto_refine": list(a)}) if "smaller elements" in x or "contact was too coarse" in x]; peak = {"faces": [7], "size_mm": 1.4, "auto": "peak"}
check("a finer mesh on a rounded face is not said to be one for a contact", finer(peak) == ["The peak stress sits on a rounded face, so the last mesh had smaller elements there: 1.4 mm on face 7."] and "contact was too coarse" in finer({"size_mm": 1, "auto": "C1"})[0], finer(peak))
ids = [k for k in (*PROBED["regions"], "gap_uz", "normal_N", "axial_N", "shear_N", "on_body", "convergence.probes", "preload_N") if re.search(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])", t)]
check("no region id, probe key or results field", not ids, ids)
other = {**R, "levels": {**R["levels"], "fine": {**R["levels"]["fine"], "solver": {**R["solver"], "why": "Stand-in crashed (code 1)"}}}}
check("the record names the solver, and why only where another one gave up", "Solver: CalculiX 2.24." in t.splitlines() and "Solver: CalculiX 2.24 (Stand-in crashed (code 1))." in record.lines(PROBED, other), [x for x in t.splitlines() if "Solver" in x])
check("round-off is written as zero", not re.search(r"\d[eE]-\d", t) and "| Load case 1 | 0, 0, 0 | 0, 0, 0 |" in t, [x for x in t.splitlines() if "e-" in x or "Equilibrium" in x or "Load case 1" in x])
check("a small number that is no round-off stays", "12.9" in t and "4.911" in t and "0.0021" in t, t)
check("the record says how the bolt is held", "The bolt 'B1' is held on the flat ring under its head" in t, t)
rim = "The highest stress is at the rim of the bolt's hole, where the model holds the bolt on the wall. The rest of the part takes 2.3 times the load."; on = {**R, "pass": False, "parts": {}, "sf_missing": False, "sf": {"value": 1.1, "required": 1.5, "pass": False, "stress_MPa": 395.0, "yield_MPa": 435, "step": "static", "at": {"xyz": [60, 24.5, 0], "step": "static", "thread": "B1"}}}
check("a Fail that is only the rim of the bolt's hole says so, and only then", rim in "\n".join(record.lines(PROBED, {**on, "rim_only": rim})) and "times the load" not in "\n".join(record.lines(PROBED, on)), [x for x in record.lines(PROBED, on) if "rim" in x or "wall" in x])
front = {m["tag"] for m in setuppic.marks(PROBED) if m["kind"] == "connection"}
check("a connection has its own name in the record and in front of it", front == {"C1", "B1"} and all(f"| {n} |" in t for n in front), front)

head, why = contract.unjudged(R)
check("a factor nobody asked for is named", head == "CHECKED" and "5.19, Upper in Bolts tightened" in why and f"Overall: **{head}** ({why})" in t, [head, why])
none = {**R, "parts": {}}; check("no factor at all", contract.unjudged(none)[0] == "CHECKED", contract.unjudged(none))
import mcp_server  # noqa: E402
said = {mcp_server.console.sf_missing(x) for x in (R, none)}; check("both are runs that nothing judges", said == {True}, said)
if node := shutil.which("node"):
    js = """import('./console/static/fea-model.js').then(async (M) => { const T = await import('./console/static/report-text.js'), [L, su, md] = JSON.parse(process.argv[1]);
    console.log(JSON.stringify([L.map((r) => [M.unjudged(r).word.toUpperCase(), M.unjudged(r).why, M.overallLine(r, false), M.verdictOf(r).headline]), T.reportSource({ report: md, results: L[0], setup: su }),
      [{}, { status: { state: 'new' } }, { status: { state: 'running' } }, { solve: { state: 'failed' } }].map((x) => M.solvedBare({ results: L[0], ...x })), M.solvedBare({})])); });"""
    p = subprocess.run([node, "-e", js, json.dumps([[R, none], PROBED, "## Analysis (engine)\n\n" + t])], cwd=APP, capture_output=True, text=True, encoding="utf-8")
    H, page, bare, empty = json.loads(p.stdout) if p.returncode == 0 else ([], "", [], None)
    want = [[h, w, f"Overall: **{h}** ({w})", h.capitalize()] for h, w in map(contract.unjudged, (R, none))]
    check("the page says it in the same words", H == want, H or p.stderr[-600:])
    check("the page shows the record once, with its headings", page.count("Overall:") == 1 and all(f"## {h}" in page for h in ("Model and mesh", "Convergence", "Equilibrium", "Support forces")), page[:900])
    check("a result that no job tells of is a finished run, not a part to set up", bare == [True, True, False, False] and empty is False, [bare, empty])
else: print("SKIP  the page's words: node is not on PATH")
PL = {"analysis": "static", "probes": {"pe": {"region": "ALL", "field": "PE", "reduce": "max"}, "pe2": {"region": "UP", "field": "PE", "reduce": "max"}}, "criteria": {"plastic_strain_max": 0.05}}
lv = lambda a, b: {"probes": {"pe": a, "pe2": b}, "nonlinear": {"plastic_strain_max": a}}
t = [x for x in record._values(record.Names(PL), PL, {}, lv(0.01231, 0.002), lv(0.01234, 0.003), {"plastic_strain": 0.24}, {}, 2) if x.startswith("| ")][1:]
check("the judged plastic strain has one line, a strain elsewhere keeps its own", len(t) == 2 and "Largest plastic strain" in t[0] and "Converged" in t[0] and "0.01234" not in t[1] and "not compared with this limit" in t[1], t)
check("no setup key where a person reads", record.Names({}).plain("set 'Gap closed' (tol_mm) to at least 0.5 mm") == "set 'Gap closed' to at least 0.5 mm" and record.Names({}).plain("Use more (mesh.auto_passes) passes") == "Use more passes")
print("FAILED" if bad else "ALL PASS"); sys.exit(1 if bad else 0)
