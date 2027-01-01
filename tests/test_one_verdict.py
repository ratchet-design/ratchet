"""One verdict rule for a part: contract.fails / not_proven, the same as console/static/status.js fails / isNotProven, and every surface reads it: the chip and the headline of the page,
the list of parts, the report, the zip and the AI tools. A fail stays a fail whatever the mesh; "not proven" only when nothing fails. The page tester's part: an unsettled mesh, SF 5.69 of
1.5, and a shape that breaks a rule of turning said four different things. Run: python tests/test_one_verdict.py (cwd app)"""
import json, re, subprocess, sys, tempfile
from types import SimpleNamespace
from pathlib import Path
import testkit
APP = testkit.APP; sys.path.insert(0, str(APP / "console"))
import connections, contract, flags, joints, mcp_server, nonlinear, report  # noqa: E402
server = mcp_server.console; bad = []


def cond(name, ok, got=""):
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"\n      got {got}"))
    if not ok: bad.append(name)


OPEN, SF = {"analysis": "static", "pass": False, "converged": False}, {"value": 5.69, "required": 1.5, "pass": True, "stress_MPa": 48.5, "yield_MPa": 276, "probe": "vm"}
OK, LOW, TURN = {"analysis": "static", "pass": True, "converged": True, "sf": SF}, {**SF, "value": 1.2, "pass": False}, {"pass": False, "process": "turning", "violations": [{"rule": "revolution"}]}
BAL = contract.balance({"A": (1e-9, [(500.0, "applied")]), "B": (124.0, [(500.0, "applied")])}); OFF = "Loads and support forces are 124 N apart, 24.8 % of the 500 N applied in B. Check that every load sits on a part and every part is held."
WIDE = {"pass": True, "words": "Safe either way."}
def strain(v, kind="contact", yields=True): return nonlinear.level_result({"nonlinear": {"plasticity": yields, "large_deflection": True}, "connections": [{"type": kind}], "criteria": {"plastic_strain_max": 0.02}}, {"nonlinear": {"plastic_strain_max": v, "plastic_strain_at": {}}})["plastic"]
NEAR = strain(0.019); CLOSE = "Not proven yet: the plastic strain is too close to its limit"
flag = lambda *c: {"levels": {"fine": {"plausibility": [{"code": x, "msg": x} for x in c]}}}
AWAY = lambda *hz, found={1: 0.001, 2: 46.1, 3: 120.0}: contract.keep_away([{"hz": h, "pct": 20} for h in hz], found, (1,))
ROWS = [{"step": "turn", "turn": 0.051, "held": 0.97}]
def turned(v, need=1.5, **k): sf = {**SF, "value": v, "required": need, "pass": v >= need}; f = contract.friction_path(ROWS, sf, k.get("parts")); return {**OK, "sf": sf, "pass": v >= need and f["pass"] is True, "friction": f, **k}
HOT = {"pass": None, "words": "The Part gets 200 °C hot, but the strength of 7075-T6 is only known at room temperature."}
SEAT = contract.unseated({"M8_1": connections.held("M8_1", None, None, 8, loose=["head"])}, [SF], {"lid": SF})
BARE = contract.no_strength({"mating_parts": [{"name": "LID_2", "material": {"E_MPa": 7e4}}, {"name": "SEAL", "material": {"hyperelastic": {}}}, {"name": "PIN", "material": {"yield_MPa": 250}}]}, SF, {"LID_2": {"sf": None}, "SEAL": {"sf": None}, "PIN": {"sf": None}})
OLD = lambda **m: contract.older({"sf": dict(SF), "parts": {}}, {"mating_parts": [{"name": "LID_2", "material": {"E_MPa": 7e4, **m}}]}).get("no_strength") or {}  # a result of 0.1.0: a body without a factor, and nothing said so
LATE = contract.between_times([{"what": "stress", "time_s": 0.0006, "peak": 120.0, "shown": 24.0}], {}, SF)
WAVE = {"analysis": "modal", "pass": False, "converged": True}
CASES = [  # what, results.json, dfm.json, what fails, not proven
    ("the tester's part", {**OPEN, "sf": SF}, TURN, ["make"], False),
    ("the same without the make check", {**OPEN, "sf": SF}, None, [], True),
    ("the same, its make rules kept", {**OPEN, "sf": SF}, {**TURN, "pass": True, "violations": []}, [], True),
    ("too low on an unsettled mesh", {**OPEN, "sf": LOW, "fdm": {"n_min": 1, "required": 2, "pass": False}, "fatigue": {"n_min": 1, "required": 2, "pass": False}, "checks": [{"pass": False}], "buckling": {"pass": False}}, None, [], True),
    ("a bolt that fails on an unsettled mesh", {**OPEN, "sf": SF, "joints": {"bolts": [{"name": "M6", "pass": False}]}}, None, ["joints"], False),
    ("a flag on an unsettled mesh", {**OPEN, "sf": SF, **flag("rigid_motion")}, None, ["flags"], False),
    ("the buckling flag on an unsettled mesh", {**OPEN, "sf": SF, **flag("buckle")}, None, [], True),
    ("a warning", {**OK, **flag("load_held")}, None, [], False),
    ("the forces do not balance", {**OK, "pass": False, "balance": BAL}, None, [], True), ("the engine passed it all the same", {**OK, "balance": BAL}, None, [], True),
    ("the forces do not balance, safe by a wide margin", {**OPEN, "sf": SF, "wide_margin": WIDE, "balance": BAL}, None, [], True), ("the forces do not balance on an unsettled mesh", {**OPEN, "sf": SF, "balance": BAL}, None, [], True),
    ("the forces do not balance, too low", {**OK, "pass": False, "sf": LOW, "balance": BAL}, None, [], True), ("the forces do not balance and a bolt fails", {**OK, "pass": False, "balance": BAL, "joints": {"bolts": [{"name": "M6", "pass": False}]}}, None, ["joints"], False),
    ("the forces balance", {**OK, "balance": contract.balance({"A": (1.0, [(500.0, "applied")])})}, None, [], False), ("a balance that is not judged", {**OK, "balance": contract.balance({}, "in motion")}, None, [], False),
    ("yielding just under its limit", {**OK, "pass": False, "plastic": NEAR}, None, [], True), ("yielding just under its limit, safe by a wide margin", {**OPEN, "sf": SF, "wide_margin": WIDE, "plastic": NEAR}, None, [], True),
    ("yielding just under its limit, too low", {**OK, "pass": False, "sf": LOW, "plastic": NEAR}, None, ["sf"], False), ("yielding just under its limit on an unsettled mesh", {**OPEN, "sf": SF, "plastic": NEAR}, None, [], True),
    ("a frequency too near to one to stay away from", {**WAVE, "keep_away": AWAY(48.33, 110)}, None, ["away"], False), ("the highest frequency found is not far enough", {**WAVE, "keep_away": AWAY(20, 160)}, None, [], True),
    ("every frequency far enough", {**WAVE, "pass": True, "keep_away": AWAY(20, 80)}, None, [], False), ("a frequency too near on an unsettled mesh", {**OPEN, "keep_away": AWAY(48.33)}, None, [], True),
    ("friction close to its limit, a narrow pass", turned(1.7), None, [], True), ("friction close to its limit, far above", turned(5.69), None, [], False), ("friction close to its limit, too low", turned(0.9), None, ["sf"], False),
    ("a strength nobody knows in the heat", {**OK, "pass": False, "hot_strength": HOT}, None, [], True), ("the same, too low", {**OK, "pass": False, "sf": LOW, "hot_strength": HOT}, None, ["sf"], False), ("the same, a typed strength", {**OK, "hot_strength": {**HOT, "pass": True}}, None, [], False),
    ("a bolt not seated", {**OK, "pass": False, "unseated": SEAT}, None, [], True), ("the same, too low", {**OK, "pass": False, "sf": LOW, "unseated": SEAT}, None, ["sf"], False),
    ("a body without a strength", {**OK, "pass": False, "no_strength": BARE}, None, [], True), ("the same, the main part too low", {**OK, "pass": False, "sf": LOW, "no_strength": BARE}, None, ["sf"], False),
    ("a peak between two result times", {**OK, "pass": False, "between": LATE}, None, [], True), ("the same, too low", {**OK, "pass": False, "sf": LOW, "between": LATE}, None, ["sf"], False), ("the same, far above", {**OK, "between": {**LATE, "pass": True}}, None, [], False),
    ("pass", OK, None, [], False), ("pass, but it cannot be made", OK, TURN, ["make"], False),
    ("too low", {**OK, "pass": False, "sf": LOW}, None, ["sf"], False), ("too low and it cannot be made", {**OK, "pass": False, "sf": LOW}, TURN, ["sf", "make"], False),
    ("too weak by a wide margin", {**OPEN, "sf": LOW, "wide_margin": {"pass": False, "words": "Too weak either way."}}, None, ["sf"], False),
    ("another body, the heat and the yielding", {**OK, "pass": False, "parts": {"PART": {"pass": False}, "PIN": {"pass": False}}, "temperature": {"pass": False}, "plastic": {"pass": False}}, None, ["bodies", "temperature", "plastic"], False),
    ("the engine failed it and names nothing", {**OK, "pass": False}, None, ["other"], False), ("no result yet", None, TURN, ["make"], False),
    ("a safety factor below 1 on an unsettled mesh", {**OPEN, "sf": {**LOW, "value": 0.8}}, None, ["sf"], False),
    ("a body without a limit of its own, below what the setup needs", {**OK, "parts": {"PART": {"sf": 5.69, "required": 1.5, "pass": True}, "LID_2": {"sf": 1.2, "required": None, "pass": None}}}, None, ["bodies"], False),
    ("a screwed stand, its upright nearer to its limit", {**OK, "sf": {**SF, "value": 886.0}, "parts": {"PART": {"sf": 886.0, "required": 1.5, "pass": True}, "UPRIGHT_2": {"sf": 51.74, "required": None, "pass": None}, "SCREW_1": {"sf": 67.9, "required": None, "pass": None}}}, None, [], False),
    ("the same, above it", {**OK, "parts": {"LID_2": {"sf": 1.6, "required": None, "pass": None}}}, None, [], False),
    ("a body that needs less than the setup", {**OK, "parts": {"LID_2": {"sf": 1.2, "required": 1.1, "pass": True}}}, None, [], False),
    ("a low body on an unsettled mesh", {**OPEN, "sf": SF, "parts": {"LID_2": {"sf": 1.2, "required": None, "pass": None}}}, None, [], True),
    ("a post on bolts, its bolts nearer to their limit", {**OK, "sf": {**SF, "value": 18.57}, "joints": {"bolts": [{"name": "foot bolts", "sf": 2.85, "required": 1.5, "pass": True, "governs": "tension", "notes": []}, {"name": "spare", "sf": None, "required": 1.5, "pass": True, "notes": []}], "welds": [{"name": "Seam", "sf": 0.2, "required": 2, "pass": None, "governs": "shear", "notes": []}],
        "seats": [{"name": "a", "end": "head", "bolt": "FOOT_1", "sf": 9.0, "required": 1.0, "pass": True, "step": "static", "say": ""}, {"name": "b", "end": "nut", "bolt": "FOOT_2", "sf": 8.0, "required": 1.0, "pass": True, "step": "static", "say": ""}], "grips": [{"name": "g", "contacts": ["POST_FOOT", "BASE_FOOT"], "sf": 4.0, "required": 1.25, "pass": True, "step": "static", "say": ""}]}}, None, [], False),
    ("fatigue nearer to its limit than the part", {**OK, "fatigue": {"n_min": 2.0, "required": 2.0, "pass": True}, "fdm": {"n_min": 9.0, "required": None}}, None, [], False),
    ("a frame that folds before it yields", {**OK, "analysis": "frame", "buckling": {"global": {"value": 3.5}, "member": {"value": 3.1}, "required": 3, "pass": True}}, None, [], False),
    ("a body below 1 on an unsettled mesh", {**OPEN, "sf": SF, "parts": {"LID_2": {"sf": 0.8, "required": None, "pass": None}}}, None, ["bodies"], False)]
RULES = [TURN, {**TURN, "violations": [{}] * 3}, {**TURN, "violations": []}, {**TURN, "process": None}, {**TURN, "process": "am_fdm"}, {**TURN, "process": "cnc_3axis"}, {**TURN, "process": "own_way"}, {**TURN, "pass": True}, None]
js = """const [C, D] = JSON.parse(process.argv[1]); const S = await import('./console/static/status.js'), M = await import('./console/static/fea-model.js'), H = [];
for (const [r, d] of C) { const v = M.verdictOf(r, { dfm: d }); H.push({ fails: S.fails(r, d), np: S.isNotProven(r, d), state: v.state, headline: v.headline, plain: v.plain, low: S.lowestSf(r), limits: r && S.limitsOf(r).map(({ id, ...x }) => x), steps: v.steps.map((s) => s.text), line: r && M.overallLine(r, false, '', d), row: S.resultUnproven('done', false, { results: r, dfm: d, status: {} }) }); }
console.log(JSON.stringify([H, D.map(S.dfmWhy), S.WARN_ONLY, S.NOT_PROVEN_BY, [null, 0.8, 1.2].map((v) => S.verdictOn(false, { pass: false, converged: false }, v))]));"""
r = subprocess.run(["node", "--input-type=module", "-e", js, json.dumps([[c[1:3] for c in CASES], RULES])], cwd=APP, capture_output=True, text=True, encoding="utf-8")
if r.returncode: print(r.stderr[-1500:]); sys.exit(1)
H, WHY, WARN, SAYS, ON = json.loads(r.stdout)
print("the rule")
for (name, R, D, ids, np), h in zip(CASES, H):
    cond(name, contract.fails(R, D) == ids == h["fails"] and contract.not_proven(R, D) is np is h["np"], [contract.fails(R, D), h])
    cond("... the page's word", h["state"] == ("notproven" if np else "fail" if ids and R else "none" if not R else "pass") and h["row"] is np, h)
cond("the broken rules in the same words, here and on the page", [contract.dfm_why(d) for d in RULES] == WHY and WHY[:2] == ["breaks 1 make rule for turning", "breaks 3 make rules for turning"], WHY)
cond("one list of flags that only warn", contract.WARN_ONLY == server.WARN_ONLY == tuple(WARN) == flags.WARN_ONLY, [WARN, flags.WARN_ONLY])
cond("every reason for no verdict has its own headline on the page, the same as in the report", {k: SAYS.get(k) for k in contract.OPEN_WHY} == {k: server.NOT_PROVEN_BY[k] for k in contract.OPEN_WHY}, SAYS)
for name, first in (("a strength nobody knows in the heat", "Give the material its strength at that temperature"), ("a peak between two result times", "Add the time of the peak"), ("a bolt not seated", "Pick that face")):
    h = H[[c[0] for c in CASES].index(name)]; cond(f"page, {name}: its next step, and no word of the mesh", len(h["steps"]) == 1 and h["steps"][0].startswith(first), h)
cond("a check without a safety factor on an unsettled mesh is not proven, one below 1 fails", ON == ["not proven", "fail", "not proven"], ON)
print("one safety factor for a whole assembly: the body nearest to its limit")  # the headline said 886 (the main part), the top of the page 51.7 (Upright 2)
for (name, R, *_), h in zip(CASES, H):
    if (sf := (R or {}).get("sf")): low = contract.lowest(R.get("parts"), sf["value"], sf["required"]); cond(f"the page reads the same one: {name}", (h["low"]["value"], h["low"].get("of")) == (low["sf"], low.get("of")), [h["low"], low])
print("the factor closest to its limit: one rule for the start page, the chip, the report and the AI")  # the start page said 18.57 (the part), the bolts stood at 2.85
for (name, R, *_), h in zip(CASES, H):
    if R: L = contract.limits_of(R); cond(f"the page has the same list: {name}", h["limits"] == L, [h["limits"], L])
near = lambda name: contract.closest(CASES[[c[0] for c in CASES].index(name)][1])
cond("the bolts, not the part", near("a post on bolts, its bolts nearer to their limit") == "Foot bolts 2.85 of 1.5", near("a post on bolts, its bolts nearer to their limit"))
L = [x["name"] for x in contract.limits_of(CASES[[c[0] for c in CASES].index("a post on bolts, its bolts nearer to their limit")][1])]
cond("of the seats only the lowest, nothing that is not judged", L == ["Foot bolts", "Post foot and Base foot", "Nut of Foot 2", "Safety factor"], L)
cond("fatigue, a frame's buckling, another body", [near(n) for n in ("fatigue nearer to its limit than the part", "a frame that folds before it yields", "a screwed stand, its upright nearer to its limit")] == ["Fatigue 2.00 of 2", "Buckling 3.10 of 3", "Safety factor in Upright 2 51.74 of 1.5"], [near(n) for n in ("fatigue nearer to its limit than the part", "a frame that folds before it yields", "a screwed stand, its upright nearer to its limit")])
cond("the part itself needs no second line", near("pass") == "", near("pass"))
h = H[[c[0] for c in CASES].index("a screwed stand, its upright nearer to its limit")]; cond("the headline says that one and where", h["headline"] == "Pass: safety factor 51.7 against 1.5 required in Upright 2", h)
h = H[[c[0] for c in CASES].index("a low body on an unsettled mesh")]; cond("so does a result that is not proven", "safety factor 1.2 in Lid 2, needed 1.5" in h["plain"] and "5.69" not in h["plain"], h)
h = H[[c[0] for c in CASES].index("a body without a limit of its own, below what the setup needs")]; cond("a fail names it once, and no other number", h["headline"] == "Fail: body Lid 2: safety factor 1.2 below 1.5" and "5.69" not in h["plain"] and h["plain"].count("1.2") == 1, h)
print("the balance of the forces")
cond("the worst load case, in N and in %, and what to do", BAL["words"] == OFF and BAL["pass"] is False and (BAL["step"], BAL["pct"], BAL["limit_pct"]) == ("B", 24.8, 2), BAL)
J = lambda d, *refs: contract.balance({"A": (d, list(refs))})
cond("the limit", J(10.0, (500.0, "applied"))["pass"] and not J(10.1, (500.0, "applied"))["pass"])
cond("measured against the largest force, never against nearly nothing", J(1e-3, (1e-12, "applied"), (0.0, "m"), (40.0, "in the supports"))["pass"] and contract.balance({"A": (1e-3, [(0.0, "applied")])}) is None)
cond("an older result says nothing", contract.unbalanced(OK) == contract.unbalanced(None) == "")
for (name, *_), h in zip(CASES, H):
    if name.startswith(("the forces do not balance", "the engine passed it")): cond(f"page, {name}: headline, sentence, next step", h["headline"] == "Not proven yet: the forces do not balance" and h["plain"] == OFF and h["steps"][0].startswith("Check that every load") and OFF in h["line"] and "efine" not in " ".join(h["steps"]) if h["np"] else h["headline"].startswith("Fail: ") and "the forces do not balance" in h["plain"], h)
print("a plastic strain close under its limit, where a contact presses into metal that yields")
cond("no pass from 0.9 of the limit up to the limit", [strain(v)["pass"] for v in (0.0179, 0.018, 0.02, 0.0201)] == [True, None, None, False] and "words" not in strain(0.0179) and "words" not in strain(0.0201), strain(0.018))
cond("only with a contact", strain(0.019, "tie")["pass"] is True and strain(0.019, yields=False)["pass"] is True)
h = next(h for (n, *_), h in zip(CASES, H) if n == "yielding just under its limit"); cond("page: headline, sentence, next step", h["headline"] == CLOSE and h["plain"] == NEAR["words"] and h["steps"][0].startswith("Apply the load in more steps") and NEAR["words"] in h["line"] and "efine" not in " ".join(h["steps"]), h)
print("frequencies to stay away from")
a = AWAY(48.33, 110); cond("the nearest vibration mode counts, never the whole part moving", a["pass"] is False and [(x["mode"], x["nearest_Hz"], x["pass"]) for x in a["rows"]] == [(2, 46.1, False), (3, 120.0, False)] and round(a["rows"][0]["off_pct"], 2) == 4.61 and AWAY(0.001)["rows"][0]["mode"] == 2, a)
cond("20 % is the limit, on both sides", [AWAY(v)["pass"] for v in (57.6, 57.7, 38.4, 38.5)] == [False, True, True, False])
a = AWAY(20, 160); cond("too few modes: no pass", a["pass"] is None and a["needs_modes"] and a["words"] == "The highest frequency found is 120 Hz, and 160 Hz has to be clear up to 192 Hz. Ask for more frequencies, then check again.", a); cond("no mode at all: no pass", AWAY(10, found={1: 0.0})["pass"] is None)
h = {n: h for (n, *_), h in zip(CASES, H)}; f, o = h["a frequency too near to one to stay away from"], h["the highest frequency found is not far enough"]; NEARF = "natural frequency 46.1 Hz is 4.61 % from 48.3 Hz, 20 % needed"
cond("page: what is too near, and what helps", NEARF in f["headline"] + f["plain"] and NEARF in f["line"] and f["steps"][0].startswith("Make the part stiffer"), f)
cond("page: more frequencies are needed", o["headline"] == "Not proven yet: more frequencies are needed" and o["plain"] == a["words"] and o["steps"] == ["Raise the number of frequencies in the setup, then run the Full check again."], o)
h = next(h for (n, *_), h in zip(CASES, H) if n == "friction close to its limit, a narrow pass"); cond("page: friction close to its limit: headline and next step", h["headline"] == "Not proven yet: the friction is close to its limit" and len(h["steps"]) == 1 and h["steps"][0].startswith("Put the load on in more load cases"), h)
cond("only from 1 to 1.2 times the needed factor, of the body nearest to its limit", [turned(v)["friction"]["pass"] for v in (1.49, 1.5, 1.8, 1.81)] == [True, None, None, True] and turned(5.69, parts={"LID_2": {"sf": 1.6, "required": None, "pass": None}})["friction"]["pass"] is None and contract.friction_path(ROWS)["pass"] is True and contract.friction_path([]) is None)
J_ = lambda v, b, held=1: contract.friction_path(ROWS, SF, bolts=joints.by_friction({"bolts": [b], "bcs": [{}] * held}, {"bolts": [{"name": "B1", "sf": v, "required": 1.5, "pass": v >= 1.5}]}))["pass"]; cond("the same for the limit of a displacement and for a bolt that friction can move", [contract.friction_path(ROWS, SF, checks=[{"field": "U", "max": 1.0, "fea": v, "pass": v <= 1.0}])["pass"] for v in (0.83, 0.84, 1.0, 1.01)] == [True, None, None, True] == [J_(v, {"connection": "C"}) for v in (1.81, 1.8, 1.5, 1.49)] and [J_(1.6, {"support": "S"}, n) for n in (1, 2)] == [True, None])
print("the tester's part, on every surface")
h, why = H[0], "breaks 1 make rule for turning"; plain = lambda t: "cnc_3axis" not in t and "DFM" not in t and "Manufacturability" not in t
cond("page: the headline names what fails", h["headline"] == f"Fail: {why}" and h["plain"].startswith(f"The part {why}. Safety factor 5.69 is only an estimate"), h)
cond("page: the first step is the rule", h["steps"][0] == "Fix the 1 broken make rule for turning: the Make tab shows it and what to change." and all(map(plain, h["steps"])), h["steps"])
cond("report page: FAIL with its reason, no 'mesh not converged' as one", h["line"] == f"Overall: **FAIL** ({why})", h["line"])
with tempfile.TemporaryDirectory(prefix="verdict-") as tmp:
    P = Path(tmp) / "block"; P.mkdir()
    def put(R, D, reply=False):  # reply: also the text of job_results; most of the results here are too short for it
        (P / "results.json").write_text(json.dumps(R), encoding="utf-8"); (P / "dfm.json").write_text(json.dumps(D), encoding="utf-8") if D else (P / "dfm.json").unlink(missing_ok=True)
        (P / "report.md").write_text(f"Overall: **{'PASS' if R['pass'] else 'FAIL'}**.\n", encoding="utf-8")
        return server.verdict_summary(P), server.verdict_line(P), mcp_server.rc_meaning(P, 0 if R["pass"] else 1), server.report_md(P), "\n".join(x for x in mcp_server.job_results(P.name) if isinstance(x, str)) if reply else ""
    keep = server.dfm_of, mcp_server.console.PARTS, mcp_server.state; mcp_server.console.PARTS, mcp_server.state = P.parent, lambda pd: ("done", ""); server.dfm_of = lambda pd: server.rj(pd / "dfm.json")  # the folder holds no shape or process to compare it with
    try:
        v, line, ai, rep, _ = put(*CASES[0][1:3])
        cond("list of parts: a fail, no 'not proven'", v["dfm_pass"] is False and "unproven" not in v and v["sf_pass"] is None, v)
        cond("zip and list_parts", line == f"FAIL (SF 5.69 of 1.5, mesh not converged, {why})", line)
        cond("the AI's text", ai.startswith(f"finished, failed (results exist): {why}") and "not proven" not in ai.lower(), ai)
        cond("report.md", rep.startswith(f"Overall: **FAIL** ({why};"), rep)
        L = report.limits(report.Ctx(P, "mm", CASES[0][2]))["rows"]
        cond("report page, Limits: the make rules fail, the yield is not proven", L[-1] == ["Make rules for turning", "1 broken", "none broken", "Fail"] and [x[-1] for x in L[:-1]] == ["Not proven"], L)
        v, line, ai, rep, _ = put(*CASES[1][1:3])
        cond("without a broken rule every one of them is not proven", v["unproven"] and v["sf_pass"] is None and "res_pass" not in v and line == "NOT PROVEN (SF 5.69 of 1.5, mesh not converged)" and ai.startswith("finished, not proven") and "failed" not in ai and rep.startswith("Overall: **NOT PROVEN**"), [v, line, ai, rep])
        v, line, ai, rep, _ = put(OK, TURN)
        cond("a pass that cannot be made is a fail", line == f"FAIL (SF 5.69 of 1.5 pass, {why})" and ai == f"finished, failed (results exist): the part {why}; the FEA itself passed" and rep.startswith(f"Overall: **FAIL** ({why}; the FEA itself passed)"), [line, ai, rep])
        v, line, ai, rep, _ = put(*CASES[4][1:3])
        cond("a bolt that fails is named", v["res_why"] == 'bolts "M6"' and v["res_pass"] is False and "unproven" not in v and line.startswith("FAIL") and ai.startswith("finished, failed"), [v, line, ai])
        cond("an old result that left a body unjudged: open, with its reason", OLD()["pass"] is None and "no strength" in OLD()["words"] and OLD(yield_MPa=250)["old"] and "did not judge Lid 2" in OLD(yield_MPa=250)["words"] and not OLD(hyperelastic={}) and contract.near_stop({"no_strength": OLD()}) == "bare", [OLD(), OLD(yield_MPa=250)])
        v, line, *_, text = put(*CASES[[c[0] for c in CASES].index("a post on bolts, its bolts nearer to their limit")][1:3], reply=True)
        cond("the start page, the list of parts and the AI name the bolts first", v["near"]["name"] == "Foot bolts" and line.startswith("PASS (Foot bolts 2.85 of 1.5, SF 18.57") and "closest to its limit: Foot bolts 2.85 of 1.5" in text and "18.57 of the main part" in text, [v, line, text[:600]])
        for R in (c[1] for c in CASES if c[0] in ("a body without a limit of its own, below what the setup needs", "a body below 1 on an unsettled mesh")):
            v, line, ai, rep, _ = put(R, None); sf = R["parts"]["LID_2"]["sf"]; why = f"body Lid 2 safety factor {sf} of 1.5"
            cond(f"a body at {sf} is a fail in every place, by its name", v["res_pass"] is False and v["res_why"] == why and "unproven" not in v and line.startswith("FAIL") and why in line and ai.startswith("finished, failed") and why in ai and rep.startswith("Overall: **FAIL**") and why in rep, [v, line, ai, rep])
            L = {x[0]: x[-1] for x in report.bodies(report.Ctx(P, "mm", R))["rows"]}; cond("... and in the report's table of bodies", L["Lid 2"] == "Fail", L)
        v, line, ai, rep, _ = put(UNDER := next(c[1] for c in CASES if c[0] == "a safety factor below 1 on an unsettled mesh"), None)
        cond("a safety factor below 1 is a fail in every place", v["sf_pass"] is False and "unproven" not in v and line.startswith("FAIL") and ai.startswith("finished, failed") and rep.startswith("Overall: **FAIL**") and report.limits(report.Ctx(P, "mm", UNDER))["rows"][0][-1] == "Fail", [v, line, ai, rep])
        v, line, ai, rep, _ = put({**OPEN, "analysis": "modal"}, None)
        cond("no safety factor and an unsettled mesh: not proven", v == {"unproven": True, "unproven_stop": None} and line == "NOT PROVEN (mesh not converged)", [v, line])
        for R, both in (({**OK, "pass": False, "balance": BAL}, ""), ({**OPEN, "sf": SF, "balance": BAL}, "mesh not converged, ")):
            v, line, ai, rep, res = put(R, None)
            cond("forces that do not balance: not proven in every place, with the sentence", v["unproven"] and v["unproven_stop"] == "balance" and v["sf_pass"] is None and line == f"NOT PROVEN (SF 5.69 of 1.5, {both}forces do not balance)" and ai.startswith("finished, not proven") and OFF.rstrip(".") in ai and rep.startswith(f"Overall: **NOT PROVEN** ({both}forces do not balance)") and "PASS" not in line + ai + rep, [v, line, ai, rep])
            c = report.Ctx(P, "mm"); s = report.sure(c); cond("... and the report", OFF in s and report.limits(c)["rows"][0][-1] == "Not proven", s)
        v, line, ai, rep, _ = put({**OK, "pass": False, "plastic": NEAR}, None); c = report.Ctx(P, "mm"); L = [x[-1] for x in report.limits(c)["rows"]]
        cond("a plastic strain close under its limit: not proven in every place, the safety factor keeps its pass", v["unproven"] and v["unproven_stop"] == "strain" and "res_pass" not in v and line == "NOT PROVEN (SF 5.69 of 1.5 pass, plastic strain too close to its limit)" and ai.startswith("finished, not proven") and NEAR["words"].rstrip(".") in ai
             and rep.startswith("Overall: **NOT PROVEN** (plastic strain too close to its limit)") and NEAR["words"] in report.sure(c) and "Pass" in L and "Not proven" in L and "Fail" not in L, [v, line, ai, rep, L])
        v, line, ai, rep, _ = put({**WAVE, "keep_away": AWAY(48.33, 80)}, None); L = [x[-1] for x in report.limits(report.Ctx(P, "mm"))["rows"]]
        cond("a frequency too near: a fail in every place, with both numbers", v["res_pass"] is False and "unproven" not in v and all(NEARF in x for x in (v["res_why"], line)) and "46.1 Hz is 4.61 % from 48.3 Hz" in ai and rep.startswith("Overall: **FAIL**") and line.startswith("FAIL") and L == ["Fail", "Pass"], [v, line, ai, rep, L])
        v, line, ai, rep, _ = put({**WAVE, "keep_away": AWAY(20, 160)}, None); c = report.Ctx(P, "mm"); L = [x[-1] for x in report.limits(c)["rows"]]
        cond("too few frequencies: not proven in every place, with the sentence", v["unproven"] and v["unproven_stop"] == "modes" and line == "NOT PROVEN (more frequencies are needed)" and ai.startswith("finished, not proven") and rep.startswith("Overall: **NOT PROVEN** (more frequencies are needed)") and AWAY(20, 160)["words"] in report.sure(c) and L == ["Pass", "Not proven"], [v, line, ai, rep, L])
        for name, word, start, page in (("a narrow pass", "NOT PROVEN (SF 1.70 of 1.5 pass, friction close to its limit)", "Overall: **NOT PROVEN** (friction close to its limit)", "notproven"), ("far above", "PASS", "Overall: **PASS**", "pass"), ("too low", "FAIL", "Overall: **FAIL**", "fail")):
            k = next(i for i, c in enumerate(CASES) if c[0] == f"friction close to its limit, {name}"); R, h = CASES[k][1], H[k]; said = R["friction"]["words"]; v, line, ai, rep, _ = put(R, None); s = report.sure(report.Ctx(P, "mm"))
            cond(f"friction close to its limit, {name}: the verdict in every place, the note once with each", line.startswith(word) and rep.startswith(start) and h["state"] == page and h["plain"].count(said) == 1 and s.count(said) == 1 and v.get("unproven_stop") == ("friction" if page == "notproven" else None), [v, line, ai, rep, h, s])
        put({**OK, "balance": contract.balance({}, "in motion")}, None); s = report.sure(report.Ctx(P, "mm")); cond("a balance that is not judged is named", "The balance of the forces is not judged: in motion." in s, s)
    finally: server.dfm_of, mcp_server.console.PARTS, mcp_server.state = keep
print("buckling under a pressure: it turns with the wall, the factor leaves that out")
PUSH, PUMP = {"type": "force", "region": "B", "vector": [0, 0, -1]}, {"type": "pressure", "region": "B", "p_MPa": 1}; TURNS, UNDER3 = "the pressure turns with the wall", "below the 3 needed"; COUNTS = "This factor counts that"
def bent(v, need=3): return {"analysis": "buckle", "pass": v >= (need or 0), "converged": True, "levels": {"fine": {"probes": {"bf1": v}, "buckle": {"mode": 1, "factor": v}}}, **({"buckling": {"value": v, "required": need, "mode": 1, "pass": v >= need}} if need else {})}
def turned(v): r = bent(v); r["levels"]["fine"]["pressure_turns"] = True; return r
def unclear(v): r = bent(v); r["levels"]["fine"]["pressure_turns_unclear"] = True; return r
def judged(su, r):  # as engine.py ends a run
    if b := r.get("buckling"): b = r["buckling"] = contract.pressure_open(su, b, r["levels"]["fine"]); r["pass"] = r["pass"] and bool(b["pass"])
    return r
B = lambda **k: {"analysis": "buckle", "buckle": 1, "regions": {"B": {"plane": {"axis": "x", "at": 1}}}, **k}
BUCK = [("a force alone", B(loads=[PUSH]), bent(3.5), 0, 0), ("a pressure, room enough", B(loads=[PUSH, PUMP]), bent(4), 1, 0), ("a pressure, less than 25 % to spare", B(loads=[PUMP]), bent(3.9), 1, 1), ("a pressure that stays on", B(loads=[PUSH], preload={"loads": [PUMP]}), bent(3.9), 1, 1),
        ("a pressure left out", B(loads=[PUSH, {**PUMP, "suppressed": True}]), bent(3.9), 0, 0), ("a pressure, no limit", B(loads=[PUMP]), bent(3.9, None), 1, 0), ("a pressure, it fails already", B(loads=[PUMP]), bent(2), 1, 0), ("a pressure, not a buckling run", {**B(loads=[PUMP]), "analysis": "static"}, OK, 0, 0),
        ("a pressure the solver did turn", B(loads=[PUMP]), turned(3.9), 2, 0), ("a pressure the solver could not turn, its edge is unclear", B(loads=[PUMP]), unclear(3.9), 1, 1)]
BUCK = [(n, su, judged(su, R), on, near) for n, su, R, on, near in BUCK]
js = "const M = await import('./console/static/fea-model.js'); console.log(JSON.stringify(JSON.parse(process.argv[1]).map(([, s, r]) => [M.pressureNote(s, r), M.verdictOf(r, { setup: s })])));"
r = subprocess.run(["node", "--input-type=module", "-e", js, json.dumps(BUCK)], cwd=APP, capture_output=True, text=True, encoding="utf-8"); PAGE = json.loads(r.stdout) if not r.returncode else sys.exit(r.stderr[-1500:])
with tempfile.TemporaryDirectory(prefix="pressed-") as tmp:
    P = Path(tmp)
    for (name, su, R, on, near), (said, plain) in zip(BUCK, PAGE):
        for f, d in (("setup.json", su), ("results.json", R)): (P / f).write_text(json.dumps(d), encoding="utf-8")
        t = contract.pressure_note(su, R); cond(f"{name}: said or not, the same on the page", t == said and (TURNS in t) == bool(on) and (COUNTS in t) == (on == 2) and ("no clear direction" in t) == ("unclear" in name), [t, said])
        if R["analysis"] == "buckle": cond("... never a Pass when a turning pressure could take it below its limit, and what was left out is said beside a Pass", (plain["state"] == "notproven") == bool(near) == (UNDER3 in plain["plain"]) == (contract.open_why(R) == "the pressure may lower the factor") and (plain["state"] != "pass" or (TURNS in plain["plain"]) == (on == 1)), plain)
        if R["analysis"] == "buckle": c = report.Ctx(P, "mm"); a, b = report.buckle_cases(c), report.limits(c); cond("... and in the report, beside the factor and beside its limit", (TURNS in json.dumps(a)) == bool(on) and ("Not proven" in json.dumps(b)) == bool(near) and (UNDER3 in " ".join(report.sure(c))) == bool(near), [a, b])
print("a limit on the movement and a peak between two result times")
def moves(p, seen=0.15): return contract.between_times([{"what": "displacement", "time_s": 0.0006, "peak": 0.25, "shown": 0.15}], {"probes": {"umax": {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max", **p}}}, None, None, [{"probe": "umax", "field": "U", "fea": seen, "max": 0.2, "pass": seen <= 0.2}])["pass"]
cond("the page's own limit (no step, no time) and one with time max are open, one that is read at a time of its own is not, and one that is far below stays", [moves({}), moves({"time": "max"}), moves({"time": 0.001}), moves({"step": "a"}), moves({}, 0.1)] == [None, None, True, True, True], [moves({}), moves({"time": "max"}), moves({"time": 0.001}), moves({"step": "a"}), moves({}, 0.1)])
def seen(part, lid):  # what the coarse mesh of two bodies saw (stress at three times, the first and the last are result times), judged: PART 276 MPa, LID_2 40 MPa, 1.5 needed
    B = {"STRESS": [nonlinear.np.array([[1, p, 0, 0, 0, 0, 0], [2, q, 0, 0, 0, 0, 0]], float) for p, q in zip(part, lid)]}; Z = SimpleNamespace(conn=nonlinear.np.array([[1], [2]]), bel={"PART": (0, 1), "LID_2": (1, 2)}, mats=[("PART", {"yield_MPa": 276}), ("LID_2", {"yield_MPa": 40})])
    f = {n: v / max(s[0], s[2]) for n, v, s in (("PART", 276, part), ("LID_2", 40, lid))}
    return contract.between_times(nonlinear.between({}, Z, B, [0.1, 0.2, 0.3], [0, 2]), {}, {"value": f["PART"], "required": 1.5}, {n: {"sf": v, "required": 1.5, "pass": v >= 1.5} for n, v in f.items()}) or {}
x = seen((10, 10, 10), (26, 27, 26)); cond("a peak of 4 % that takes a body below what it needs is said, and leaves the result open", "pass" in x and x["pass"] is None and "body LID_2" in x["of"] and "about 1.48" in x["words"], x)
x = seen((10, 10, 10), (20, 20.8, 20)); cond("one that decides nothing is not", x == {}, x)
x = seen((10, 20, 10), (26, 26, 26)); cond("a peak in a body with much to spare takes nothing from the factor of another body", x.get("pass", True) is True, x)
x = seen((10, 20, 10), (26, 30, 26)); cond("the body whose peak is nearest to its strength is the one judged", x.get("pass") is None and "body LID_2" in x.get("of", []) and "about 1.33" in x.get("words", ""), x)
x = contract.between_times([{"what": "temperature", "time_s": 5.0, "peak": 105.0, "shown": 100.0}], {}, None, None, [], {"value": 118.0, "limit": 120.0, "pass": True}); cond("the peak counts on top of the temperature of the fine mesh", x["pass"] is None and x["of"] == ["temperature"], x)
with tempfile.TemporaryDirectory(prefix="others-") as tmp:
    d = Path(tmp) / "analyses" / "shock"; d.mkdir(parents=True); (d / "results.json").write_text(json.dumps({**OK, "analysis": "transient", "pass": False, "between": LATE}), encoding="utf-8"); (Path(tmp) / "results.json").write_text(json.dumps(OK), encoding="utf-8")
    x = report.others(report.Ctx(Path(tmp), "mm")); cond("the list of further analyses says Not proven for a result that is no verdict, not Fail", [r[-1] for r in x["rows"]] == ["Not proven"], x)
with tempfile.TemporaryDirectory(prefix="rows-") as tmp:
    def row(R): (Path(tmp) / "results.json").write_text(json.dumps(R), encoding="utf-8"); return [x[-1] for x in report.limits(report.Ctx(Path(tmp), "mm"))["rows"]]
    got = [row({**OK, "pass": False, "between": LATE}), row({**OK, "between": {**LATE, "pass": True}}), row({**OK, "pass": False, "sf": LOW, "between": LATE}), row({**OK, "pass": False, "sf": {**SF, "value": 1.6}, "friction": contract.friction_path(ROWS, {**SF, "value": 1.6})})]
    cond("the row of the report whose number is open says so too, and a Fail stays a Fail", got == [["Not proven"], ["Pass"], ["Fail"], ["Not proven"]], got)
print("the version that made the result")
now = contract.version(); older = "Checked with an older version of Ratchet. Check again to use this version."
cond("made by this version, or no result: nothing is said", contract.other_version({"ratchet": now}) == contract.other_version(None) == "")
cond("another version by its number, none at all: an older version", contract.other_version({"ratchet": "0.0.9"}) == "Checked with Ratchet 0.0.9. Check again to use this version." and contract.other_version(OK) == older, [contract.other_version({"ratchet": "0.0.9"}), contract.other_version(OK)])
with tempfile.TemporaryDirectory(prefix="version-") as tmp:
    said = {}
    for v in (None, now): (Path(tmp) / "results.json").write_text(json.dumps({**OK, **({"ratchet": v} if v else {})}), encoding="utf-8"); said[v] = report.sure(report.Ctx(Path(tmp), "mm"))
    cond("the report says it last, and only then", said[None][-1:] == [older] and older not in said[now], said)
print("plain words")
import dfm  # noqa: E402
cond("the fix of a broken rule names no internal key", not [t for t in dfm.FIX.values() if re.search(r"cnc_3axis|mill_turn|am_\*|setup_dirs|check_dfm|brief", t)], dfm.FIX)
print("all passed" if not bad else f"{len(bad)} FAILED: {bad}"); sys.exit(1 if bad else 0)
