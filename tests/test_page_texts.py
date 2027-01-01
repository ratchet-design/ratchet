"""Texts that reach a person on the page: what happened, then what to do. No solver or mesher name, no file, no key of the setup; the details stand in
the log line before. One run whose loads cancel each other says that, not "low free memory".
Usage (from the repository folder): pixi run python tests/test_page_texts.py   Exit 1 on any failure."""
import ast, json, re, sys, tempfile, types
from pathlib import Path
import testkit
from testkit import FAIL, ok as cond

APP = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(APP), str(APP / "console")]
TECH = re.compile(r"\bccx\b|calculix|gmsh|\bjob\.(dat|frd|sta)|\bfea/|\.log\b|\bmesh\.[a-z]|[a-z]+_(mm|MPa|C|s|kg)\b|mesh_scale|(setup|params|faces)\.json|part\.(py|step)|inspect_part|\btet10|\bnodes?\b|\brc=|\bDISP\b|criteria[. ]exclude|traceback|time\.outputs|plastic_curve|\bkinematic\b|data folder|\bregion\b", re.I)


def words(n):  # the fixed words of a message: the strings it is put together from, not the keys its code reads
    if isinstance(n, ast.Constant): return n.value if isinstance(n.value, str) else ""
    if isinstance(n, ast.JoinedStr): return "".join(words(v) if isinstance(v, ast.Constant) else f" {words(v.value)} " for v in n.values)
    if isinstance(n, ast.BinOp): return words(n.left) + words(n.right)
    if isinstance(n, ast.IfExp): return words(n.body) + " " + words(n.orelse)
    return ""


def spoken(name):  # (line, words) of every message a run of file `name` can end with
    for n in ast.walk(ast.parse((APP / name).read_text(encoding="utf-8"))):
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "die" and len(n.args) in (3, 4): yield n.lineno, words(n.args[2])
        elif name == "live.py" and isinstance(n, ast.Dict): yield from ((n.lineno, words(v)) for k, v in zip(n.keys, n.values) if getattr(k, "value", None) == "error")
        elif name == "live.py" and isinstance(n, ast.Raise) and getattr(getattr(n.exc, "func", None), "id", "") == "RuntimeError": yield n.lineno, words(n.exc)


print("the words a run can end with")
for f in ("engine.py", "nonlinear.py", "thermal.py", "vibration.py", "prebuckle.py", "live.py"):
    L = list(spoken(f)); bad = [f"{f}:{n} {t[:110]}" for n, t in L if TECH.search(t)]
    cond(f"{f}: none of its {len(L)} end messages names a solver, a file or a key", not bad, "\n        ".join([""] + bad))

import contract, dims, nonlinear, server
E = {}; exec("def stop_words" + (APP / "engine.py").read_text(encoding="utf-8").split("\ndef stop_words")[1].split("\ndef ")[0], E)   # the engine itself runs on import
t = E["stop_words"]("*ERROR: too many cutbacks", ["UPRIGHT_1_BUSHING_1", "SHAFT_COLLAR_1"], True)
cond("a solve that stopped with parts on each other: one sentence, no list of joints", t.count(".") == 1 and "_" not in t and not TECH.search(t) and "join it firmly" in t, t)
cond("a crash without words", not TECH.search(t := contract.crash_words(1)) and "element size" in t, t)
t = nonlinear.stopped({"analysis": "static", "nonlinear": {"plasticity": True}, "loads": [{"type": "remote", "name": "Pull", "region": "A", "coupling": "distributing", "force": [1, 0, 0]}]}, " too many cutbacks ", tempfile.gettempdir(), ["static"], types.SimpleNamespace(cx=None))
cond("a load the part cannot carry", bool(t) and not TECH.search(t), t)
for who, said in (("the external solver", "error: nonlinear step 1: exceeded INC=200 at t=0.250000/1.000000"), ("CalculiX, after a step it had to halve", " no convergence\n *ERROR in nonlingeo: max. # of increments reached")):
    t = nonlinear.ran_out({"analysis": "static", "nonlinear": {"plasticity": True}}, said, tempfile.gettempdir(), ["static"], types.SimpleNamespace(cx=None))
    cond(f"increments used up, {who}: no word against the part", bool(t) and "all 200 increments" in t and "not a limit of the part" in t and "up to 1,000" in t and not TECH.search(t), t)
t = nonlinear.went_through({"analysis": "static"}, "error: nonlinear step 1: at t=0.460000/1.000000 37 points of contact pair 1 go through the surface they press against, however small the increment. The parts slip", tempfile.gettempdir(), ["static"], types.SimpleNamespace(cx=types.SimpleNamespace(items=[{"type": "contact", "name": "Strip on block"}])))
cond("a body that would pass through another", bool(t) and "46% of the load" in t and "Strip on block" in t and not TECH.search(t), t)

import flags
S_ = {"analysis": "static", "nonlinear": {"plasticity": True}, "material": {"hardening": "kinematic", "plastic_curve": [[200, 0], [250, 0.01], [300, 0.05]]}, "steps": [{"name": "pull"}, {"name": "push"}], "connections": [{"type": "bolt"}]}
N = [nonlinear.many_rows(S_), nonlinear.bolts_note({**S_, "nonlinear": {"large_deflection": True}}), nonlinear.sf_note(S_, "PART", 0.01), 'The face under the 50 N force on Face 1 is held rigid, because the part may bend far. ("coupling": "distributing" gives it the fixed pattern.)']
R = flags.told({"nonlinear": {"notes": N}})
cond("the page is told what a run with yielding or large deflection says about itself", len(R) == 4 and not any(TECH.search(flags.words(r)) or "coupling" in flags.words(r) for r in R) and R[1]["text"].endswith("the axis they start with.") and "not reliable" in R[1]["do"], R)

out = "[setup] read p\n[fea] [fine] ccx FAILED rc=201: *ERROR in cascade; see fea/fine/ccx.log\n[fea] ERROR: The solve stopped before it was done. Try again.\n"
cond("the cause is the sentence, not the details before it", server.fail_cause(out) == "The solve stopped before it was done. Try again.", server.fail_cause(out))
cond("the page's box holds that sentence alone", server.end_words(out.splitlines()) == "[fea] The solve stopped before it was done. Try again.", server.end_words(out.splitlines()))
cond("the live card too", dims.trouble(Path(tempfile.gettempdir()), {}, "[fea] ERROR: The solve stopped.") == "The solve stopped.", dims.trouble(Path(tempfile.gettempdir()), {}, "[fea] ERROR: The solve stopped."))

print("a run whose loads cancel each other")
BLOCK = "from build123d import Box, Align\npart = Box(40, 20, 10, align=(Align.MIN, Align.MIN, Align.MIN))\n"
face = lambda x: {"plane": {"axis": "x", "at": x}}
for kind in ("force", "distributed"):
    with tempfile.TemporaryDirectory(prefix="words-") as tmp:
        PD = Path(tmp) / "block"; (PD / "cad").mkdir(parents=True); (PD / "cad" / "part.py").write_text(BLOCK, encoding="utf-8")
        (PD / "setup.json").write_text(json.dumps({"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350}, "mesh": {"size_mm": 8, "curvature_pts": 0}, "bcs": [{"region": face(0), "dofs": [1, 2, 3]}],
            "loads": [{"type": kind, "region": face(40), "vector": [0, 0, v]} for v in (-100, 100)], "probes": {"u": {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}}, "convergence": {"probes": ["u"], "tol_pct": 50}}), encoding="utf-8")
        r = testkit.run("engine.py", PD, "coarse"); o = r.stdout + r.stderr; t = server.fail_cause(o)
        cond(f"{kind}: named as such", r.returncode == 5 and "cancel" in t and "memory" not in t and not TECH.search(t), (r.returncode, t, o[-300:]))

print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(1 if FAIL else 0)
