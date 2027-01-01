"""One part, one setup, two solvers: is it the same answer on the page?
    python tests/compare_solvers.py                every kind of run
    python tests/compare_solvers.py plastic heat   these kinds (any mix)
Runs each kind through engine.py with CalculiX and with the installed external solver, and compares what a user reads: every
number of results.json, the verdict, the warnings, the calculation record in report.md and the extremes of the 3D views.
Options: --keep DIR (keep the run folders there), --json FILE, --list, --timeout SECONDS (per run).
Allowed: 1 % on a judged number, 3 % on the value of a single node (a largest or smallest stress and what is worked out from it).
A number under 1 % of the largest of its sort in the run (stresses, forces, frequencies ...) is measured against that 1 %: it is a zero with
rounding on it. For a moment that is also 1 % of the largest force times the longest side of the part, for a force 1 % of the largest moment over that side. The sign of a mode, the directions of modes with one frequency and the place of a stress that two places share are free.
Exit 1 on any difference; without an external solver it says SKIP. Run it from app/ under pixi."""
import argparse, copy, json, math, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP), str(APP / "tests")]
import solvers
from connections import BY_FACES
from run_reference import prepare

# kind -> (folder with cad/ and setup.json, what is laid over the setup). JUDGE adds a safety factor to a run that has none.
JUDGE = object()
YIELDS = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-09, "plastic_curve": [[350, 0], [450, 0.05], [550, 0.3]]}
KINDS = {
    "static": ("examples/beam-tip-force", {}),
    "load-cases": ("tests/reference/static-two-supports-reactions", {JUDGE: 1.5, "combinations": [{"name": "all", "factors": {"down": 1.35, "pull": 1.5, "weight": 1}}]}),
    "moved-support": ("tests/reference/static-moved-support", {JUDGE: 1.5}),
    "cylinder-support": ("tests/reference/static-cyl-support-reactions", {JUDGE: 1.5}),
    "spring-support": ("tests/reference/static-beam-on-spring-support", {JUDGE: 1.5}),
    "elastic-support": ("tests/reference/static-block-on-foundation", {JUDGE: 1.5}),
    "bearing-load": ("tests/reference/static-bearing-bending", {JUDGE: 1.5}),
    "remote-force": ("tests/reference/static-remote-offset-force", {JUDGE: 1.5}),
    "remote-moment": ("tests/reference/static-remote-moment", {JUDGE: 1.5}),
    "depth-pressure": ("tests/reference/static-tank-wall-depth", {JUDGE: 1.5}),
    "spinning": ("tests/reference/static-centrifugal-disc", {JUDGE: 1.5}),
    "brittle": ("examples/cast-iron-bar", {}),
    "fatigue": ("examples/plate-hole-fatigue", {}),
    "print-layers": ("examples/beam-tip-force", {"fdm": {"build_dir": [0, 0, 1], "z_strength_MPa": 30, "shear_strength_MPa": 10, "sf_required": 1.5}}),
    "contact": ("examples/blocks-in-contact", {}),
    "contact-round": ("tests/reference/contact-hertz-sphere", {JUDGE: 1.5}),
    "friction-holds": ("tests/reference/friction-block-holds", {JUDGE: 1.5}),
    "friction-slides": ("tests/reference/friction-block-slides", {JUDGE: 1.5}),
    "bolted": ("examples/bolted-joint", {JUDGE: 1.5}),
    "bolt-load": ("tests/reference/bolt-external-load", {JUDGE: 1.5}),
    "bolt-opens": ("tests/reference/bolt-joint-opens", {JUDGE: 1.5}),
    "bolts-welds": ("examples/post-on-bolts", {}),
    "bonded": ("examples/two-metal-bar", {}),
    "bonded-weight": ("tests/reference/static-gravity-hanging-bars", {JUDGE: 1.5}),
    "large-deflection": ("examples/strip-bent-far", {JUDGE: 1.5}),
    "large-moment": ("tests/reference/large-deflection-end-moment-90", {JUDGE: 1.5}),
    "plastic": ("examples/bar-that-yields", {JUDGE: 1.5}),
    "plastic-beam": ("tests/reference/plasticity-beam-hinge", {JUDGE: 1.5}),
    "cyclic": ("tests/reference/cyclic-beam-reversal", {JUDGE: 1.5}),
    "rubber": ("examples/rubber-block", {}),
    "rubber-ogden": ("tests/reference/rubber-ogden-uniaxial", {}),
    "fibre": ("examples/carbon-plate", {}),
    "fibre-large": ("examples/carbon-plate", {"nonlinear": {"large_deflection": True}}),
    "fibre-off-axis": ("tests/reference/orthotropic-off-axis", {}),
    "shell": ("examples/plate-thin-shell", {}),
    "shell-pressure": ("tests/reference/shell-cylinder-pressure", {JUDGE: 1.5}),
    "shell-modes": ("tests/reference/shell-plate-ss-modes", {}),
    "fibre-shell-modes": ("tests/reference/orthotropic-shell-modes", {}),
    "buckling": ("examples/column-buckling", {"criteria": {"buckle_required": 1.5}}),
    "buckling-plate": ("tests/reference/buckle-plate-uniaxial", {"criteria": {"buckle_required": 1.5}}),
    "buckling-weight": ("tests/reference/buckle-self-weight", {"criteria": {"buckle_required": 1.5}}),
    "buckling-preload": ("tests/reference/buckle-after-preload", {"criteria": {"buckle_required": 1.5}}),
    "modes": ("examples/beam-vibration", {}),
    "modes-free": ("tests/reference/modal-free-free-beam", {}),
    "modes-preload": ("examples/beam-vibration-stretched", {}),
    "modes-spinning": ("tests/reference/prestress-spinning-disc", {}),
    "modes-spring": ("tests/reference/modal-mass-on-spring", {}),
    "harmonic": ("examples/beam-on-shaker", {JUDGE: 1.5}),
    "harmonic-force": ("tests/reference/harmonic-cantilever-tip-force", {JUDGE: 1.5}),
    "random": ("examples/beam-random-vibration", {JUDGE: 1.5}),
    "shock": ("examples/beam-shock", {JUDGE: 1.5}),
    "shock-preload": ("tests/reference/shock-remote-coupling", {JUDGE: 1.5}),
    "motion": ("examples/beam-sudden-load", {JUDGE: 1.5}),
    "motion-contact": ("examples/blocks-in-contact", {"analysis": "transient", "loads": [{"type": "pressure", "region": "LID", "p_MPa": 100, "curve": [[0, 0], [0.001, 1]]}], "time": {"end_s": 0.001, "dt_s": 5e-5, "outputs": [0.0005, 0.001]}}),  # a ramp: a sudden load sends a wave through the blocks in 4 us, which these steps cannot follow
    "motion-spring": ("tests/reference/transient-sdof-damped", {JUDGE: 1.5}),
    "heat": ("examples/cooling-fin", {"criteria": {"T_max_C": 90}}),
    "heat-over-time": ("examples/cube-cooling-down", {"criteria": {"T_max_C": 90}}),
    "heat-stress": ("examples/heated-bar", {}),
    "heat-stress-two-metals": ("tests/reference/thermal-stress-bimetal-strip", {JUDGE: 1.5}),
    "hot-material": ("tests/reference/temperature-restrained-bar", {JUDGE: 1.5}),
    # several features in one run
    "bonded-contact-bolt": ("tests/combined/bonded-contact-bolt", {JUDGE: 1.5}),
    "contact-plastic": ("tests/reference/contact-hertz-sphere", {"nonlinear": {"plasticity": True}, "material": YIELDS, "mating_parts": [{"name": "BLOCK", "step": "inputs/block.step", "material": YIELDS}]}),
    "contact-plastic-large": ("tests/combined/strip-over-block", {}),
    "bonded-plastic": ("examples/two-metal-bar", {"nonlinear": {"plasticity": True}, "material": {"name": "A36", "plastic_curve": [[250, 0], [400, 0.15]]},
        "mating_parts": [{"name": "ALU", "solid": 2, "material": {"name": "6061-T6", "plastic_curve": [[276, 0], [330, 0.1]]}}], "loads": [{"type": "distributed", "region": "END", "vector": [56000, 0, 0]}]}),
    "friction-large": ("tests/combined/strip-over-block", {"nonlinear": {"large_deflection": True}, "connections": [{"name": "C1", "type": "contact", "a": "SOLE", "b": "ROUND", "friction": 0.2}]}),
}
OWN = {"frame": "frame.py solves it", "topology": "topo.py runs it, compared in test_solvers.py topology"}  # kinds that do not go through engine.py

SKIP_KEYS = {"solver", "made_by", "mesher", "node", "xyz", "increments", "iterations", "cutbacks", "suggest", "region", "seconds", "timings", "phase_deg", "ccx_peak_bytes", "force_residual", "moment_residual"}  # who, where and how fast, not how much; what is left of the balance is read as its _pct
PCT = re.compile(r"(_pct|participation)(/\d+)?$|change_pct|^/balance/pct$")
SORTS = [(s, re.compile(p)) for s, p in (("stress", r"stress|MPa|mises|extremes/s_|plastic_stress"), ("moment", r"moment|torque"), ("force", r"force|reaction|preload_N|_N$"), ("frequency", r"f_Hz|probes/f\d+$"), ("factor", r"probes/bf\d+$"))]
# kind -> (the values, the most they differ in %, why): a difference whose cause is known. It is shown, and anything else is still a fault.
KNOWN = {"heat-stress-two-metals": (re.compile(r"^/levels/coarse/(probes/vm_all|stress|parts/PART/(stress_max_MPa|sf))$|^/mesh_passes/passes/0/stress_MPa$"), 6,
    "largest stress of the coarse mesh: it lies on the edge of the glued joint, whose two meshes do not match. Away from the edges the exact stress is 20 and -12 MPa, and there CalculiX is up to 4.2 MPa off on this mesh")}
OWN_WORDS = re.compile("could turn only about")  # true of the run with CalculiX only: what the app did to help it
PEAK = re.compile(r"stress|MPa|mises|^views/.*/s[123]/|/sf|/n_min|/n$|by_axis|plastic|p_max|extremes|required")  # the value of one node, or worked out from one
NUMBER = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")


def build(kind, work):
    src, over = KINDS[kind]
    src = APP / src
    s = json.loads((src / "setup.json").read_text(encoding="utf-8"))
    prepare(json.loads((src / "case.json").read_text(encoding="utf-8")) if (src / "case.json").is_file() else {}, work, src)
    over = copy.deepcopy({k: v for k, v in over.items() if k is not JUDGE}) | ({"criteria": {"stress_probe": "vm_all", "sf_required": KINDS[kind][1][JUDGE]}} if JUDGE in KINDS[kind][1] else {})
    s |= over
    if s.get("analysis", "static") not in ("modal", "buckle"):
        pr = s.setdefault("probes", {})
        if s.get("analysis") != "thermal":
            pr["vm_all"] = {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}
            pr["u_all"] = {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}
    (work / "setup.json").write_text(text := json.dumps(s), encoding="utf-8")
    return text


# CalculiX gets softer friction springs than the external solver (connections.STICK_CCX), because the stiff ones cost it 4 to 6 times the time. That is another model, so here both solve the same one; what each says by itself is held against the exact values in run_reference.py
SAME = "import sys, runpy, connections as c; c.STICK_CCX = c.STICK; c.creep = lambda *a: []; sys.argv = ['engine.py', *sys.argv[1:]]; runpy.run_path('engine.py', run_name='__main__')"


def run(work, setup, env, timeout):
    """(engine's exit code, its log, seconds)"""
    r = subprocess.run([sys.executable, str(APP / "engine.py"), str(work), "check"], input=setup, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=APP, timeout=180)
    if r.returncode: raise RuntimeError("the setup is refused: " + next((ln for ln in (r.stdout + r.stderr).splitlines() if "ERROR" in ln or "invalid" in ln), r.stderr[-300:])[:400])
    t = time.perf_counter()
    r = subprocess.run([sys.executable, "-c", SAME, str(work), "full"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=APP, timeout=timeout)
    log = r.stdout + r.stderr; (work / "run.log").write_text(log, encoding="utf-8")
    if r.returncode not in (0, 1) or not (work / "results.json").is_file():
        raise RuntimeError(f"engine exit {r.returncode}: " + next((ln for ln in log.splitlines() if "ERROR" in ln), log.strip()[-300:])[:400])
    return r.returncode, log, time.perf_counter() - t


def words(text, names):
    """The text without its numbers and without the name of the solver: what is said, not how much."""
    for n in names: text = text.replace(n, "<solver>")
    text = re.sub(r" The point lies on .*?\.(?= |$)", "", NUMBER.sub("#", text))  # of two equal stresses each solver may name another place
    return re.sub(r"\s+", " ", text.replace("under #%", "#%").replace("#,", "#")).strip()


def read(work, code, log, names):
    """What the page shows of one run: {path: number, vector or text}."""
    res = json.loads((work / "results.json").read_text(encoding="utf-8")); out = {"exit code": code}; mixed = set()  # modes of one frequency: any mix of them is right
    for L in (res.get("levels") or {}).values():
        if notes := (L.get("nonlinear") or {}).get("notes"): L["nonlinear"]["notes"] = [n for n in notes if not OWN_WORDS.search(n)]
        f = [m.get("f_Hz") or 0 for m in L.get("modes") or []]
        for i, m in enumerate(L.get("modes") or []):
            if any(abs(f[i] - x) <= 1e-3 * max(f) + 1e-3 * x for j, x in enumerate(f) if j != i): m.pop("participation", None); m.pop("effective_mass_pct", None); mixed.add(i + 1)
            elif p := m.get("participation"): m["participation"] = [abs(x) for x in p]
    for k in ("faces", "support"): ((res.get("sf") or {}).get("at") or {}).pop(k, None)
    for k in ("step", "of_N", "of") if (res.get("balance") or {}).get("pass") else (): res["balance"].pop(k, None)  # the load case with the largest rounding
    def walk(o, at):
        if isinstance(o, dict):
            for k, v in o.items():
                if k not in SKIP_KEYS: walk(v, f"{at}/{k}")
        elif isinstance(o, list) and o and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in o): out[at] = [float(x) for x in o]
        elif isinstance(o, list):
            out[f"{at}/count"] = len(o)
            for i, v in enumerate(o): walk(v, f"{at}/{i}")
        elif isinstance(o, str): out[at] = words(o, names)
        else: out[at] = o
    walk(res, "")
    rep = (work / "report.md").read_text(encoding="utf-8") if (work / "report.md").is_file() else ""
    m = re.search(r"<!-- engine:begin -->(.*?)<!-- engine:end -->", rep, re.S)
    out["record"] = [w for ln in (m.group(1) if m else "").splitlines() if (w := words(ln, names)) and "<solver>" not in w and not OWN_WORDS.search(w)]
    out["warnings"] = sorted({words(re.sub(r"^.*?WARNING:", "", ln), names) for ln in log.splitlines() if "WARNING:" in ln})
    views = {}
    for f in sorted((work / "viz").glob("fine*.json")):
        v = json.loads(f.read_text(encoding="utf-8")); mode = re.search(r"--mode-(\d+)$", f.stem)
        if (int(mode[1]) if mode else f.stem == "fine" and res.get("levels", {}).get("fine", {}).get("modes") and 1) in mixed: continue  # the picture without a number shows the first mode
        if "extremes" in v: views.setdefault(NUMBER.sub("#", f.stem), []).append(v["extremes"])
    walk(views, "views")
    return out, res


def size(v): return math.sqrt(sum(x * x for x in v)) if isinstance(v, list) else abs(v)


def compare(A, B, setup, side=0):
    """side: longest side of the part in mm. [(path, CalculiX, external, difference)] of what is not the same, and the largest difference seen in %."""
    bad, worst = [], 0.0
    kind = lambda p: next((s for s, x in SORTS if x.search(p) and not PCT.search(p)), "/".join(x for x in p.split("/") if not x.isdigit()).rsplit("/", 1)[-1])
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) or isinstance(v, list) and v and all(isinstance(x, float) for x in v)
    top = {}  # the largest number of each name: a value far below it is a zero with noise on it
    for D in (A, B):
        for p, v in D.items():
            if num(v): top[kind(p)] = max(top.get(kind(p), 0), size(v))
    if side:  # a part under a force has a moment that is zero, and one under a moment a force that is zero
        f, m = top.get("force", 0), top.get("moment", 0)
        top["force"], top["moment"] = max(f, m / side), max(m, f * side)
    nodal = {k for k, p in (json.loads(setup).get("probes") or {}).items() if p.get("reduce", "max") in ("max", "min", "absmax")}
    for p in dict.fromkeys([*A, *B]):
        a, b = A.get(p, "absent"), B.get(p, "absent")
        if a == b: continue
        if not (num(a) and num(b)) or isinstance(a, list) != isinstance(b, list) or isinstance(a, list) and len(a) != len(b): bad.append((p, a, b, "")); continue
        d = size([x - y for x, y in zip(a, b)]) if isinstance(a, list) else abs(a - b)
        if PCT.search(p):
            if d > 1: bad.append((p, a, b, f"{d:.3g} points"))
            continue
        if min(size(a), size(b)) > 1000 and re.search(r"/sf\b|/n(_min)?$", p): continue  # no stress to speak of
        pct = 100 * d / max(size(a), size(b), 1e-2 * top[kind(p)], 1e-9)
        worst = max(worst, pct)
        if pct > (3 if PEAK.search(p) or p.rsplit("/", 1)[-1] in nodal else 1): bad.append((p, a, b, f"{pct:.2f} %"))
    return bad, worst


def second_try(work):
    """The meshes solved with the engine's second contact method (connections.face_contact), which gives other stresses at the contact."""
    f = lambda lv: (work / "fea" / lv / "job.inp").read_text(encoding="utf-8") if (work / "fea" / lv / "job.inp").is_file() else ""
    return [lv for lv in ("coarse", "fine") if BY_FACES in f(lv)]


def headline(res):
    """The numbers a user reads first: [(name, value)]."""
    L = (res.get("levels") or {}).get("fine") or (res.get("levels") or {}).get("coarse") or {}
    pr, out = L.get("probes") or {}, []
    if (res.get("sf") or {}).get("value"): out.append(("safety factor", res["sf"]["value"]))
    if "u_all" in pr: out.append(("movement mm", pr["u_all"]))
    out += [(n, pr[k]) for k, n in (("f1", "frequency Hz"), ("bf1", "buckling factor")) if k in pr]
    if (t := L.get("temperature")): out.append(("hottest C", t["value"]))
    rx = [size(s["force"]) for r in (L.get("reactions") or {}).values() for s in r.values()]
    return out + ([("support N", max(rx))] if rx else [])


def short(v):
    s = f"{v:.5g}" if isinstance(v, float) else "[" + ", ".join(f"{x:.4g}" for x in v) + "]" if isinstance(v, list) and v and isinstance(v[0], float) else str(v)
    return s if len(s) < 170 else s[:167] + "..."


def one(kind, root, env, timeout):
    got = {}
    for who, extra in (("ccx", {"RATCHET_EXTERNAL_SOLVER": "off"}), ("external", {})):
        setup = build(kind, root / kind / who)
        got[who] = run(root / kind / who, setup, {**env, **extra}, timeout)
    ext, _ = solvers.external(); names = [f"{ext.name} {ext.version}", ext.name, "CalculiX", "ccx"]
    (A, ra), (B, rb) = (read(root / kind / w, *got[w][:2], names) for w in ("ccx", "external"))
    ran = rb.get("solver") or {}
    note = "" if ran.get("ran") == "external" and not ran.get("mixed") else ("mixed: " if ran.get("mixed") else "CalculiX took over: ") + str(ran.get("why"))
    faces = second_try(root / kind / "ccx")
    if faces and not second_try(root / kind / "external"):
        skip = re.compile(r"/levels/coarse/|/mesh_passes/passes/0/" if "fine" not in faces else r"/levels/(?!fine/probes/|fine/reactions/.*/force)|/mesh_passes/|/assembly/|/parts/|/contact|views/")
        A, B = ({k: v for k, v in D.items() if not skip.match(k)} for D in (A, B))
        note = "; ".join(filter(None, [note, "CalculiX stopped on the coarse mesh and solved it again with surface-to-surface contact: another model, " + (
            "only the fine mesh is compared" if "fine" not in faces else "used on the fine mesh too, so only the safety factor, the movement and the support forces are compared")]))
    lo, hi = json.loads((root / kind / "ccx" / "cad" / "props.json").read_text(encoding="utf-8"))["bbox"]
    bad, worst = compare(A, B, setup, max(h - l for l, h in zip(lo, hi)))
    known = []
    if kind in KNOWN:
        paths, limit, why = KNOWN[kind]
        known = [r for r in bad if paths.search(r[0]) and r[3].endswith(" %") and float(r[3][:-2]) <= limit]
        bad = [r for r in bad if r not in known]
        if known: note = "; ".join(filter(None, [note, f"known difference ({', '.join(sorted({r[3] for r in known}))}): {why}"]))
    for name in ("record", "warnings"):  # say the lines, not the whole text
        for i, r in enumerate(bad):
            if r[0] == name: bad[i] = (name, [x for x in r[1] if x not in r[2]], [x for x in r[2] if x not in r[1]], "")
    same = all(A.get(k) == B.get(k) for k in ("exit code", "/pass", "/converged", "/sf/pass"))
    return {"kind": kind, "numbers": [(n, a, b) for (n, a), (_, b) in zip(headline(ra), headline(rb))], "same_verdict": same, "verdict": [A["exit code"], B["exit code"]], "note": note,
            "worst_pct": worst, "differences": bad, "seconds": [round(got[w][2], 1) for w in ("ccx", "external")]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kinds", nargs="*"); ap.add_argument("--keep"); ap.add_argument("--json"); ap.add_argument("--timeout", type=int, default=1800); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, (src, _) in KINDS.items(): print(f"{k:24s} {src}")
        for k, why in OWN.items(): print(f"{k:24s} no comparison: {why}")
        return 0
    if unknown := [k for k in a.kinds if k not in KINDS]: sys.exit(f"no such kind: {', '.join(unknown)}; there are {', '.join(KINDS)}")
    found, why = solvers.external()
    if not found: print(f"SKIP: {why}"); return 0
    root = Path(a.keep or tempfile.mkdtemp(prefix="ratchet-cmp-")).resolve()
    env = {**os.environ, "PYTHONUTF8": "1", "ENGINE_LOCK": str(root / "engine.lock"), "RATCHET_EXTERNAL_MESHER": "off"}
    rows, failed = [], 0
    print(f"{'kind':22s} {'number':16s} {'CalculiX':>12s} {'external':>12s} {'diff':>8s}  same verdict")
    try:
        for k in a.kinds or KINDS:
            try: r = one(k, root, env, a.timeout)
            except Exception as ex: print(f"{k:22s} ERROR {type(ex).__name__}: {ex}", flush=True); failed += 1; rows.append({"kind": k, "error": str(ex)}); continue
            rows.append(r); failed += bool(r["differences"])
            v = f"{'yes' if r['same_verdict'] else 'NO'} (exit {r['verdict'][0]}, {r['verdict'][1]}; {r['seconds'][0]} s, {r['seconds'][1]} s; largest difference {r['worst_pct']:.2f} %)"
            for i, (n, x, y) in enumerate(r["numbers"] or [("none", 0.0, 0.0)]):
                print(f"{k if not i else '':22s} {n:16s} {x:12.5g} {y:12.5g} {100 * abs(x - y) / max(abs(x), 1e-30):7.2f}%  {v if not i else ''}")
            if r["note"]: print(f"{'':22s} {r['note']}")
            for p, x, y, d in r["differences"][:25]: print(f"{'':6s}DIFF {p}: {short(x)} | {short(y)} {d}")
            if len(r["differences"]) > 25: print(f"{'':6s}and {len(r['differences']) - 25} more")
            sys.stdout.flush()
            if not a.keep: shutil.rmtree(root / k, ignore_errors=True)
    finally:
        if not a.keep: shutil.rmtree(root, ignore_errors=True)
    print(f"{len(rows) - failed} of {len(rows)} kinds give the same answer")
    if a.json: Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__": sys.exit(main())
