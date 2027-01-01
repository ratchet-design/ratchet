"""Regression check: runs every parts/*/ with a setup.json through engine.py natively, each in a fresh temp copy,
plus a negative case (cantilever with E=0 must exit 5) and a load-steps case (+F then -F: tip_uz must flip sign). Usage (from the repository folder): pixi run python tests/test_engine.py"""
import glob, json, os, shutil, subprocess, sys, tempfile
import testkit

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def run(tmp, part):
    return testkit.run("engine.py", os.path.join(tmp, part))
def stage(tmp, src, part, edit=None):
    if os.path.isdir(os.path.join(src, "inputs")): shutil.copytree(os.path.join(src, "inputs"), os.path.join(tmp, part, "inputs"))  # Mating Part STEP files
    for f in ("brief.json", "setup.json", os.path.join("cad", "part.py"), os.path.join("cad", "recon.npz")):  # recon parts load recon.npz
        if os.path.exists(os.path.join(src, f)):
            os.makedirs(os.path.dirname(os.path.join(tmp, part, f)), exist_ok=True); shutil.copy(os.path.join(src, f), os.path.join(tmp, part, f))
    if edit:
        p = os.path.join(tmp, part, "setup.json"); s = json.load(open(p)); edit(s); json.dump(s, open(p, "w"))

def once(size=None, tol=None):  # an edit for a case whose question does not depend on the mesh: one pass (the engine refines an unconverged result twice by itself, up to 330,000 nodes and 13 GB), at the given coarse size
    def edit(s):
        s["mesh"].update(auto_passes=0, **({"size_mm": size} if size else {}))
        if tol: s["convergence"]["tol_pct"] = tol
    return edit
# loop-f-*: real shapes with load cases and fatigue, no reference numbers, so a mesh of 10,000 to 50,000 nodes checks the same. The modal beam has reference numbers:
# its finer mesh here is the coarser one of parts/ (2.5 mm), whose f1 and f2 are within 0.02 % of the 1.67 mm mesh
MESH = {"loop-f-battery-bracket-01": once(5, 10), "loop-f-brake-pedal-01": once(5, 10), "loop-f-clevis-tab-01": once(4, 10), "loop-f-sprocket-carrier-01": once(6, 10), "loop-b-fixed-fixed-modal-01": once(3.75)}
# the same files solved unchanged by another test, which asks for exit 0 too and for more than that
ELSEWHERE = {"conn-bolt-01": "test_connections", "conn-bonded-01": "test_connections", "conn-shaft-01": "test_connections", "loop-b-column-buckle-01": "column-buckle-01 here: same bar, same mesh, same load, same target",
             **dict.fromkeys(("shell-strip-01", "shell-plate-ss-01", "shell-disc-01", "shell-lbracket-01", "shell-lbracket-solid-01"), "test_shell")}
fails = 0; n0 = float("inf")  # conn-contact-01 coarse node count, for the mesh.local box check
# conn-bearing-01 runs past the 60 min run limit on the stock CalculiX 2.24 (SPOOLES) solver, so it is skipped unless
# RATCHET_TEST_SLOW=1 (or it is named on the command line); re-enable it once the fast solver ships
SLOW = set() if os.environ.get("RATCHET_TEST_SLOW") else {"conn-bearing-01"}
QUICK = "quick" in sys.argv[1:]  # per-fix gate (~3 min): 2 parts + every negative / pure-function case; the full run is for before merge
for setup in sorted(glob.glob(os.path.join(APP, "parts", "*", "setup.json"))):
    src = os.path.dirname(setup); part = os.path.basename(src)
    if QUICK and part not in ("cantilever-01", "conn-contact-01"): continue
    if part in ELSEWHERE: print(f"SKIP {part}: solved by {ELSEWHERE[part]}"); continue
    if part in SLOW: print(f"SKIP {part}: slow on the stock solver (set RATCHET_TEST_SLOW=1 to run it)"); continue
    su_ = json.load(open(setup))
    if "optimize" in su_ or su_.get("analysis") == "frame": continue  # optimize -> test_size.py; frame -> test_frame.py
    tmp = tempfile.mkdtemp(prefix="engine-")
    try:
        stage(tmp, src, part, MESH.get(part)); r = run(tmp, part)
        lines = [l for l in r.stdout.splitlines() if l.startswith("[check]")]
        print(f"{part}: exit {r.returncode}\n  " + "\n  ".join(lines) if lines else f"{part}: exit {r.returncode}\n{r.stdout[-800:]}{r.stderr[-800:]}")
        fails += r.returncode != 0
        if part == "conn-contact-01" and r.returncode in (0, 1): n0 = json.load(open(os.path.join(tmp, part, "results.json")))["levels"]["coarse"]["nodes"]
    finally: shutil.rmtree(tmp, ignore_errors=True)
def steps(s):  # cantilever with two static steps, +F then -F; no checks (sig_mid flips sign in step 2)
    f = lambda v: [{"type": "force", "region": "TIP", "vector": [0, 0, v]}]
    once(5)(s); del s["loads"], s["checks"]; s["steps"] = [{"name": "push", "loads": f(-500)}, {"name": "pull", "loads": f(500)}]
    s["probes"].update(up={"region": "TIP", "field": "U", "comp": "uz", "reduce": "mean", "step": "push"}, dn={"region": "TIP", "field": "U", "comp": "uz", "reduce": "mean", "step": "pull"})
    s["convergence"]["probes"] = ["up"]
tmp = tempfile.mkdtemp(prefix="engine-")
try:
    stage(tmp, os.path.join(APP, "parts", "cantilever-01"), "steps", steps); r = run(tmp, "steps")
    rj = json.load(open(os.path.join(tmp, "steps", "results.json"))) if r.returncode in (0, 1) else {"levels": {"fine": {}}}; st = rj["levels"]["fine"].get("steps", {})
    at = (rj.get("sf") or {}).get("at") or {}  # the governing stress carries its node, xyz and step
    ok = r.returncode in (0, 1) and at.get("step") in ("push", "pull") and len(at.get("xyz", [])) == 3 and set(st) == {"push", "pull"} and abs(st["push"]["tip_uz"] + st["pull"]["tip_uz"]) < 1e-3 * abs(st["push"]["tip_uz"]) and st["push"]["tip_uz"] < 0
    print(f"steps: exit {r.returncode}  push tip_uz {st.get('push', {}).get('tip_uz')} pull {st.get('pull', {}).get('tip_uz')} {'PASS' if ok else 'FAIL'}")
    if not ok: print(r.stdout[-800:], r.stderr[-400:])
    fails += not ok
finally: shutil.rmtree(tmp, ignore_errors=True)
tmp = tempfile.mkdtemp(prefix="engine-")
try:
    stage(tmp, os.path.join(APP, "parts", "cantilever-01"), "bad-e", lambda s: s["material"].update(E_MPa=0)); r = run(tmp, "bad-e")
    print(f"negative E=0: exit {r.returncode} (want 5)  " + (r.stdout.strip().splitlines() or [""])[-1])
    fails += r.returncode != 5
    stage(tmp, os.path.join(APP, "parts", "conn-contact-01"), "bad-k", lambda s: s["connections"][0].update(stiffness=0)); r = run(tmp, "bad-k")  # 0 must not pass as "null"
    print(f"contact stiffness=0: exit {r.returncode} (want 5)  " + (r.stdout.strip().splitlines() or [""])[-1])
    fails += r.returncode != 5
    cf = lambda **k: lambda s: s.update(loads=[{"type": "centrifugal", "axis": [0, 0, 1], **k}])  # centrifugal load: exactly one of omega_rad_s / rpm, density needed
    for nm_, ed in (("cf-both", cf(omega_rad_s=100, rpm=900)), ("cf-none", cf()), ("cf-nodensity", lambda s: (cf(rpm=900)(s), s["material"].update(name="unlisted-alloy"), s["material"].pop("density_t_mm3", None)))):  # "steel" is now a library alias (A36) that fills density, so use a name the library does not know
        stage(tmp, os.path.join(APP, "parts", "loop-b-rotating-ring-01"), nm_, ed); r = run(tmp, nm_)
        print(f"{nm_}: exit {r.returncode} (want 5)  " + (r.stdout.strip().splitlines() or [""])[-1]); fails += r.returncode != 5
finally: shutil.rmtree(tmp, ignore_errors=True)
tmp = tempfile.mkdtemp(prefix="engine-")
try:  # loop-15/17/18: a Mating Part reached only by a contact pair is a free rigid-body mode: warn, naming the body
    stage(tmp, os.path.join(APP, "parts", "conn-contact-01"), "free-body", lambda s: (once(10)(s), s.update(bcs=[b for b in s["bcs"] if b["region"] == "BASE"]))); r = run(tmp, "free-body")
    okf = "WARNING: body UPPER has no support" in r.stdout  # ccx may still stop later on the free body (exit 2)
    print(f"free body warning: exit {r.returncode} {'PASS' if okf else 'FAIL'}"); fails += not okf
finally: shutil.rmtree(tmp, ignore_errors=True)
tmp = tempfile.mkdtemp(prefix="engine-")
try:  # a cyl bc is in balance too; with criteria.exclude the criteria probe converges on the verdict stress
    def cylv(s):
        once(5)(s); s["bcs"][0]["cyl"] = {"axis": "x", "center": [0, 0, 0]}; s["convergence"]["probes"] = s["convergence"]["probes"] + ["vm_max"]
    stage(tmp, os.path.join(APP, "parts", "cantilever-01"), "cylv", cylv); r = run(tmp, "cylv")
    rc_ = json.load(open(os.path.join(tmp, "cylv", "results.json"))) if r.returncode in (0, 1) else {"levels": {"fine": {}}}
    fi_, cp_ = rc_["levels"]["fine"], rc_.get("change_pct") or {}
    okc = r.returncode in (0, 1) and (q_ := list((fi_.get("equilibrium") or {}).values())) and all((x["force_residual_pct"] or 0) < 0.1 for x in q_) and fi_.get("reactions") and "verdict" in cp_ and "vm_max" not in cp_ \
        and abs(cp_["verdict"] - 100 * (fi_["stress"] / rc_["levels"]["coarse"]["stress"] - 1)) < 1e-6
    print(f"cyl bc + verdict convergence: exit {r.returncode} change {cp_} equilibrium {fi_.get('equilibrium')} {'PASS' if okc else 'FAIL'}"); fails += not okc
    if not okc: print(r.stdout[-800:], r.stderr[-400:])
finally: shutil.rmtree(tmp, ignore_errors=True)
tmp = tempfile.mkdtemp(prefix="engine-")
try:  # loop-18: a mesh.local box refines every body it covers; this one (z 18..20, 4 -> 2 mm) lies in the Mating Part UPPER only
    box = lambda **k: lambda s: s["mesh"].update(local=[{"box": {"z": [18, 20]}, "size_mm": 2, **k}])
    stage(tmp, os.path.join(APP, "parts", "conn-contact-01"), "box", box()); r = run(tmp, "box")
    n1 = json.load(open(os.path.join(tmp, "box", "results.json")))["levels"]["coarse"]["nodes"] if r.returncode in (0, 1) else 0
    stage(tmp, os.path.join(APP, "parts", "conn-contact-01"), "bad-box", box(faces=[1])); rb = run(tmp, "bad-box")  # faces and box together: exit 5
    okb = n1 > 2 * n0 and rb.returncode == 5  # 2.8 times; a box that reaches only the lower block, whose elements shrink towards it too, gives 1.6 times
    print(f"mesh.local box: exit {r.returncode} nodes {n0} -> {n1}, faces+box exit {rb.returncode} (want 5) {'PASS' if okb else 'FAIL'}"); fails += not okb
finally: shutil.rmtree(tmp, ignore_errors=True)
import re, numpy as np  # pure-function checks pulled out of engine.py source (no FEA)
src_e = open(os.path.join(APP, "engine.py"), encoding="utf-8").read()
ns = {"np": np, "re": re}
exec(re.search(r"def eq_comp_pct.*?\n\n\n", src_e, re.S).group(0), ns)
exec(re.search(r"def curv_pts.*?\n\n\n", src_e, re.S).group(0), ns)
from solvers import ccx_errors, ccx_untied; ns.update(ccx_errors=ccx_errors, ccx_untied=ccx_untied)
exec(re.search(r"def contact_boxes.*?\n\n\n", src_e, re.S).group(0), ns)
cb = ns["contact_boxes"]([{"name": "S", "ratio": 0.2, "step": "a", "h": 4.0, "box": [[0, 0, 0], [2, 20, 2]]}, {"name": "OK", "ratio": 0.8, "step": "a", "h": 4.0, "box": [[0, 0, 0], [1, 1, 1]]}], 1.5)
okc = len(cb) == 1 and cb[0]["auto"] == "S" and cb[0]["size_mm"] == 1.5 and cb[0]["box"] == {"x": [-4.0, 6.0], "y": [-4.0, 24.0], "z": [-4.0, 6.0]} and not ns["contact_boxes"]([{"name": "BIG", "ratio": 0.1, "step": "a", "h": 4.0, "box": [[0, 0, 0], [300, 300, 300]]}], 1.5)  # 4x finer than h in the bounds padded by h, scaled to the coarse level; a patch too large for the node cap gets no box
print(f"contact_boxes: {cb} {'PASS' if okc else 'FAIL'}"); fails += not okc
c = ns["eq_comp_pct"](np.array([0.0, 0.0, 1000.0]), np.array([0.0, 0.0, 260.0])); c2 = ns["eq_comp_pct"](np.array([1000.0, 10.0, 0.0]), np.array([0.0, 50.0, 0.0]))
c3 = ns["eq_comp_pct"](np.array([1e-9, 1e-9, 1e-9]), np.array([1.0, 1.0, 1.0]), 1e6)  # noise moment of an axisymmetric step: no per-component percentages
c4 = ns["eq_comp_pct"](np.array([20.7, 0.0, 0.0]), np.array([19.9, 0.0, 0.0]), 3e6)  # loop-14: 20 N mm of 3e6 scale is noise, not a 96% residual
c5 = ns["eq_comp_pct"](np.array([14.4, 3.29, 0.0]), np.array([1.0, 1.0, 0.0]), 5e7)  # loop-17 coarse: 15 N mm of 5e7
dens = bool(re.search(r'"\*DENSITY", f"\{m_\[.density_t_mm3.\]:\.8g\}"', src_e))  # loop-16: str(float) of 1.2210012210012211e-08 overflowed ccx's 20-char field
ok = abs(c[2] - 26) < 1e-9 and c[0] is None and c2[0] == 0 and c2[1] is None and c3 == [None] * 3 and c4 == [None] * 3 and c5 == [None] * 3 and dens
print(f"eq_comp_pct: {c} {'PASS' if ok else 'FAIL'}"); fails += not ok
cp = ns["curv_pts"]
okc = cp(0, 1.5) == 0 and cp(1) == 1 and cp(1, 1.3) == 1 and cp(1, 1.5) == 1 and cp(16, 1.5) == 24 and cp(16, 1.05) == 17 and cp(12, 1.5) == 12
print(f"curv_pts: 1->({cp(1)},{cp(1, 1.3)}) 16->({cp(16)},{cp(16, 1.5)}) 16x1.05->{cp(16, 1.05)} 12x1.5->{cp(12, 1.5)} {'PASS' if okc else 'FAIL'}"); fails += not okc
err_log = (" STEP 1\n"
           " *ERROR in cascade: the DOF corresponding to\n"
           "        node 36 in direction 3 is detected on\n"
           "        the dependent side of a MPC and a SPC\n"
           " *ERROR in cascade: the DOF corresponding to\n"
           "        node 36 in direction 3 is detected on\n"
           "        the dependent side of a MPC and a SPC\n"
           " STEP 2\n"
           " no convergence; cutback\n"
           " *ERROR in cascade: the DOF corresponding to \n"  # real CalculiX C format: continuations at the *ERROR line's own 1-space indent
           " node 5 in direction 3 is detected on the \n"
           " dependent side of a MPC and a SPC\n"
           " Job finished\n")
em = ns["ccx_errors"](err_log)
oke = ("node 36 in direction 3" in em and "dependent side of a MPC and a SPC" in em and "STEP 2" not in em and "no convergence; cutback" in em and em.count("node 36") == 1
       and "node 5 in direction 3" in em and "Job finished" not in em)
print(f"ccx_errors: {em!r} {'PASS' if oke else 'FAIL'}"); fails += not oke
tie_log = (" *WARNING in gentiedmpc: no tied MPC\n"
           "          generated for node           24\n"
           "          no opposite master face\n"
           " *WARNING in gentiedmpc: no tied MPC\n"
           "          generated for node          799\n"
           " *WARNING in gentiedmpc: no tied MPC\n"
           "          generated for node           24\n"
           " *WARNING in gentiedmpc: no tied MPC generated for node 800\n"
           " *WARNING in gentiedmpc:\n          DOF            2  of node        10163  is not active;\n          no tied constraint is generated\n")  # SPC-held dof only: still tied
tu = ns["ccx_untied"](tie_log)
okt = tu == [24, 799, 800] and ns["ccx_untied"](" Job finished\n") == []
print(f"ccx_untied: {tu} {'PASS' if okt else 'FAIL'}"); fails += not okt
exec(re.search(r"def plausibility.*?\n\n\n", src_e, re.S).group(0), ns)
pl = ns["plausibility"]; cd = lambda **k: [f["code"] for f in pl(100.0, **k)]
sane = dict(umax=1.0, bfs=[5.0], contacts={"C": [100.0, 120.0]}, load=100.0, stress=50.0, yld=350.0)
for name, bad, want in (("displacement", dict(umax=150.0), "displacement"), ("buckle", dict(bfs=[0.7]), "buckle"), ("buckle_rigid", dict(bfs=[0.00097]), "buckle_rigid"), ("free_body", dict(free=["PIN"]), "free_body"),
                        ("contact_open", dict(contacts={"C": [0.0, 1e-9]}), "contact_open"), ("no_load_path", dict(stress=1e-6), "no_load_path")):
    got = cd(**{**sane, **bad}); okp = got == [want] and cd(**sane) == [] and (name != "buckle_rigid" or "rigid-body" in pl(100.0, bfs=[0.00097])[0]["msg"])
    print(f"plausibility {name}: {got} {'PASS' if okp else 'FAIL'}"); fails += not okp
okp = cd(**{**sane, "load": 0.0, "contacts": {"C": [0.0]}}) == [] and cd(**{**sane, "bfs": [0.5], "stress": 1e-9}) == ["buckle", "no_load_path"]  # no applied load: a quiet contact is fine; flags add up
print(f"plausibility load-free and combined: {'PASS' if okp else 'FAIL'}"); fails += not okp
# a negative factor is the reversed load's buckling mode, not a rigid-body mode; the lowest POSITIVE factor is the buckling factor
sb = {k: v for k, v in sane.items() if k != "bfs"}
okp = (cd(**sb, bfs=[-769.66, -176.81, 8996.3]) == [] and cd(**sb, bfs=[-0.5, 3.0]) == ["buckle_reversed"]
       and cd(**sb, bfs=[-50.0, 0.8, 2.0]) == ["buckle"] and "bf2 0.8" in pl(100.0, bfs=[-50.0, 0.8, 2.0])[0]["msg"]
       and cd(**sb, bfs=[1e-5, -1e-4, 4.0]) == ["buckle_rigid"] and "reversed" in pl(100.0, bfs=[-0.5, 3.0])[0]["msg"])
print(f"plausibility negative buckling factors: {'PASS' if okp else 'FAIL'}"); fails += not okp
okp = (cd(**sane, freqs=[0.0, 120.0, 300.0]) == ["modal_rigid"] and cd(**sane, freqs=[0.0, 0.0]) == ["modal_rigid"] and cd(**sane, freqs=[float("nan"), 200.0]) == ["modal_rigid"]
       and cd(**sane, freqs=[85.0, 120.0, 300.0]) == [] and "rigid body" in pl(100.0, freqs=[0.0, 120.0])[0]["msg"])  # a 0 Hz mode fails; a real first mode does not
print(f"plausibility modal_rigid: {'PASS' if okp else 'FAIL'}"); fails += not okp
# lowest_buckle is the one governing factor (lowest POSITIVE >= 0.01, with its mode); a negative factor is never it
exec(re.search(r"def lowest_buckle.*?\n\n", src_e, re.S).group(0), ns)
lb = ns["lowest_buckle"]
okp = (lb([-769.66, -176.81, 8996.3, 25.322]) == {"mode": 4, "factor": 25.322} and lb([-720.02, 25.322, 40.0]) == {"mode": 2, "factor": 25.322}
       and lb([-50.0, 0.005]) is None and lb([-1.0]) is None and lb([None, 3.0]) == {"mode": 2, "factor": 3.0} and lb([]) is None and lb(None) is None)
print(f"lowest_buckle governing factor: {'PASS' if okp else 'FAIL'}"); fails += not okp
import contract
okp = {"buckle_reversed", "mesh_inverted"} <= set(contract.WARN_ONLY)  # a reversed-load note (and the inverted-mesh note) never fails the overall result
print(f"buckle_reversed is a risk note only: {'PASS' if okp else 'FAIL'}"); fails += not okp
def _check_mode(setup):  # engine.py <part> check: setup JSON on stdin, ERROR lines on stdout, no CAD or solve 
    r = subprocess.run([sys.executable, os.path.join(APP, "engine.py"), os.path.join(APP, "parts", "conn-bolt-01"), "check"], input=json.dumps(setup), capture_output=True, text=True)
    return r.returncode, [l for l in r.stdout.splitlines() if l.startswith("ERROR: ")]
def _bolt_base():
    with open(os.path.join(APP, "parts", "conn-bolt-01", "setup.json")) as f: return json.load(f)
def test_bolt_missing_preload_names_the_bolt():  # "bolt M8: preload_N missing", not "must be > 0"
    S = _bolt_base(); del S["connections"][1]["preload_N"]
    rc, errs = _check_mode(S)
    assert rc == 5 and "ERROR: bolt M8: preload_N missing" in errs, (rc, errs)
def test_check_mode_returns_all_errors_at_once():  # every error in one reply, not the first only
    S = _bolt_base(); del S["connections"][1]["preload_N"]; S["bcs"] = [{"region": "NOPE_REGION", "dofs": [1, 2, 3]}]
    rc, errs = _check_mode(S)
    assert rc == 5 and len(errs) >= 2 and any("preload_N" in e for e in errs) and any("NOPE_REGION" in e for e in errs), (rc, errs)
def test_connection_region_error_names_connection():  # the connection and side are named, not a raw dict
    S = _bolt_base(); S["connections"][0]["a"] = "NOT_A_REGION"
    rc, errs = _check_mode(S)
    assert rc == 5 and any("connection PLATES a" in e and "NOT_A_REGION" in e for e in errs), (rc, errs)
def test_faces_region_accepted_with_split_planes():  # split pieces map back to inspect_part face ids (viz.cad_ids), so faces regions and mesh.local faces keep working
    S = _bolt_base(); S["mesh"]["split_planes"] = [{"axis": "x", "at": 20}]; S["mesh"]["local"] = [{"faces": [1], "size_mm": 1}]; S["regions"]["FACE_REG"] = {"faces": [1]}; S["bcs"] = [{"region": "FACE_REG", "dofs": [1, 2, 3]}]
    rc, errs = _check_mode(S)
    assert not any("split_planes" in e for e in errs), (rc, errs)
def test_region_errors_name_the_region_and_check_ids_and_bbox():  # name the region, list the kinds, refuse unknown face ids and a plane off the part before queuing
    d = tempfile.mkdtemp(); os.makedirs(os.path.join(d, "cad"))
    json.dump([{"id": i} for i in range(1, 15)], open(os.path.join(d, "cad", "faces.json"), "w")); json.dump({"bbox": [[0, 0, 0], [8, 40, 40]]}, open(os.path.join(d, "cad", "props.json"), "w"))
    S = json.load(open(os.path.join(APP, "parts", "cantilever-01", "setup.json")))
    S["regions"].update(PIVOT={"hexagon": {"center": [4, 20, 20]}}, PUSH={"faces": [99]}, NOWHERE={"plane": {"axis": "x", "at": 50}})
    try:
        r = subprocess.run([sys.executable, os.path.join(APP, "engine.py"), d, "check"], input=json.dumps(S), capture_output=True, text=True)
        out = r.stdout
        assert r.returncode == 5 and "region PIVOT: unknown kind hexagon; use one of" in out and "plane" in out, out
        assert "region PUSH: unknown face id(s) [99]; the part's face ids are 1..14" in out and "region NOWHERE: plane x=50 is outside the part (x 0 to 8)" in out, out
    finally: shutil.rmtree(d, ignore_errors=True)
import math as _m
ns.update(math=_m, NODES={})
exec(re.search(r"def fit_size.*?\n(?=def suggest)", src_e, re.S).group(0), ns)
fs = ns["fit_size"]
def test_fit_size_keeps_fine_level_under_the_limit():  # 1.5 mm gave fine 873886 nodes; the old advice 1.9 mm still gave 514226 (> 500000). Real exponent from those two runs: ln(873886/514226)/ln(1.9/1.5) = 2.24
    ns["NODES"].clear(); ns["NODES"]["fine"] = 873886
    s_ = fs(1.5, 1.5, 500000); p_ = _m.log(873886 / 514226) / _m.log(1.9 / 1.5)
    assert s_ >= 2.0 and 873886 * (1.5 / s_) ** p_ < 0.9 * 500000, (s_, 873886 * (1.5 / s_) ** p_)
def test_fit_size_uses_both_level_counts():  # with both counts the exponent comes from them (thin walls: well under 3)
    ns["NODES"].clear(); ns["NODES"].update(coarse=300000, fine=873886)  # p = ln(2.913)/ln(1.5) = 2.64
    s_ = fs(1.5, 1.5, 500000); assert 873886 * (1.5 / s_) ** 2.64 < 0.9 * 500000 and s_ < 2.2, s_
def test_fit_size_always_above_current_size():  # at 3 mm the memory advice read "about 3.0 mm" (no change)
    ns["NODES"].clear(); ns["NODES"].update(coarse=60000, fine=175882)
    assert fs(3, 1.5, 175882 / 1.01) > 3.0 and fs(3, 1.5, 10 ** 9) > 3.0, (fs(3, 1.5, 175882 / 1.01), fs(3, 1.5, 10 ** 9))
def test_fit_size_scales_from_a_run_that_fitted():  # 0.8 mm gave coarse 1367211 nodes; 2.5 mm / refine 1.5 had run with fine 238318. The advice was 3.7 mm; ~2.0 mm fits
    ns["NODES"].clear(); ns["NODES"]["coarse"] = 1367211
    s_ = fs(0.8, 1.5, 500000, (2.5 / 1.5, 238318)); p_ = _m.log(1367211 / 238318) / _m.log((2.5 / 1.5) / 0.8)
    assert 1.8 <= s_ <= 2.2 and 238318 * ((2.5 / 1.5) / (s_ / 1.5)) ** p_ < 0.9 * 500000, s_
    assert fs(0.8, 1.5, 500000) <= 2.8, fs(0.8, 1.5, 500000)  # no earlier run: coarse x rf^p with the same p (was coarse x rf^3 with p 2: 2.7 at the cap)
def test_report_names_material_supports_loads():  # the written report (the deliverable) says what the SF rests on
    import record
    o = "\n".join(record.model_lines({"material": {"name": "A36", "E_MPa": 200000, "nu": 0.26, "yield_MPa": 250}, "bcs": [{"region": "PIVOT", "dofs": [1, 2, 3]}],
                                      "loads": [{"type": "bearing", "region": "BORE", "force": [0, 0, -2500]}], "mating_parts": [{"name": "UPPER", "material": {"name": "6061-T6"}}]}))
    assert "Material: A36 (E 200000 MPa, nu 0.26, yield 250 MPa)." in o and "Supports: S1 Fixed on PIVOT." in o and "Loads: L1 Bearing force 2,500 N, -Z on BORE." in o and "Mating parts: UPPER (6061-T6)." in o, o
def test_over_cap_ends_the_whole_run_at_once():  # a level over the node cap ends the job at once; the other level is not waited for (it held the queue ~10 min)
    import time
    pd = os.path.join(tempfile.mkdtemp(), "cantilever-01"); shutil.copytree(os.path.join(APP, "parts", "cantilever-01"), pd)
    t0 = time.time()
    r = testkit.run("engine.py", pd, env={"MAX_NODES": "10"}, timeout=900)  # the cap in the environment
    out = r.stdout + r.stderr
    assert r.returncode == 5 and "over the node limit of 10" in out and "before any solve" in out and "raise mesh.size_mm to " in out and "ccx done" not in out, (r.returncode, out[-600:])
    assert time.time() - t0 < 240, f"run took {time.time() - t0:.0f} s after the cap"
def test_memory_warning_says_at_risk_and_the_fix():  # the memory warning states the risk and names the same size as the node limit's advice (suggest), compared with the machine's total RAM
    # the at-risk rule and the fix text come from the engine's own helpers, run here
    ns5 = {"math": _m, "os": os}
    exec(re.search(r"def mem_at_risk.*?\n(?=def coarser_advice)", src_e, re.S).group(0), ns5); exec(re.search(r"def coarser_advice.*?\n(?=def prev_peak)", src_e, re.S).group(0), ns5)
    ar, ca = ns5["mem_at_risk"], ns5["coarser_advice"]
    assert ar(12e9, 10e9, None, 200000) and not ar(9e9, 10e9, None, 200000) and not ar(12e9, 0, None, 200000)  # over total RAM warns; under it, or with no RAM figure, does not
    assert not ar(12e9, 10e9, (2.0 / 1.5, 300000, 2.0), 250000) and ar(12e9, 10e9, (2.0 / 1.5, 300000, 2.0), 300001)  # a run of at least this many fine nodes already finished: no warning
    assert ca(2.7, 2.0, None) == "raise mesh.size_mm to 2.7 mm (or lower mesh.curvature_pts)", ca(2.7, 2.0, None)
    assert ca(2.0, 2.0, (1.3333, 1000, 2.0)) == "coarsen mesh.local sizes or lower mesh.curvature_pts (a coarser mesh.size_mm is not suggested: 2 mm already ran on this part)", ca(2.0, 2.0, (1.3333, 1000, 2.0))
    # and the RAM-based size is never coarser than a size that already ran on this part (2.5 mm ran; the advice was 2.7 mm)
    ns3 = {"os": os, "solvers": __import__("solvers"), "math": _m, "fit_size": fs, "mem_total": lambda: 10.4e9, "prev_fine": lambda: (2.5 / 1.5, 140507, 2.5)}
    exec(re.search(r"def sizes.*?\n(?=def prev_peak)", src_e, re.S).group(0), ns3); ns["NODES"].clear(); ns["NODES"].update(coarse=74496, fine=162419)
    os.environ.pop("MAX_NODES", None); sr = ns3["sizes"](2.5, 1.5)[1]
    assert sr is None or sr <= 2.5 + 1e-9, sr
def test_memory_warning_not_raised_for_a_run_that_fits_a_finished_one():  # 2.0 mm ran with 453665 fine nodes; this 2.8 mm run has 409524, so no warning. Before, the advice was 3.0 mm (the node cap's size, 1.05 x 2.8 floor, is not a memory need)
    ns3 = {"os": os, "solvers": __import__("solvers"), "math": _m, "fit_size": fs, "mem_total": lambda: 10.4e9, "prev_fine": lambda: (2.0 / 1.5, 453665, 2.0)}
    exec(re.search(r"def sizes.*?\n(?=def prev_peak)", src_e, re.S).group(0), ns3); ns["NODES"].clear(); ns["NODES"]["fine"] = 409524
    os.environ["MAX_NODES"] = "500000"
    try: sc_, sr_ = ns3["sizes"](2.8, 1.5); sg_ = sr_ or 2.8
    finally: os.environ.pop("MAX_NODES", None)
    assert sc_ > 2.8 and sg_ <= 2.8 + 1e-9, (sc_, sg_)  # the node cap alone would say > 2.8; the RAM advice is not coarser than 2.8
    ns6 = {"math": _m, "os": os}; exec(re.search(r"def mem_at_risk.*?\n(?=def coarser_advice)", src_e, re.S).group(0), ns6)
    assert not ns6["mem_at_risk"](12e9, 10.4e9, (2.0 / 1.5, 453665, 2.0), 409524) and ns6["mem_at_risk"](12e9, 10.4e9, None, 409524)  # behavior: the finished 2.0 mm run covers this mesh, so no warning
def test_mesh_sensitive_names_both_runs():  # fine 1.33 mm gave 16.2 MPa, fine 1.4 mm gives 13.2 MPa: Converged is wrong
    exec(re.search(r"def mesh_sens.*?\n(?=def sizes)", src_e, re.S).group(0), ns); ms_ = ns["mesh_sens"]
    prev = {"h": 1.3333, "nodes": 1, "size": 2.0, "stress": 16.235, "umax": None, "setup": None}
    assert ms_(1.4, 13.215, None, prev) == "mesh sensitive: fine 1.33 mm gave 16.2 MPa, fine 1.4 mm gives 13.2 MPa", ms_(1.4, 13.215, None, prev)
    assert ms_(1.6, 13.215, None, prev) is None and ms_(1.4, 15.0, None, prev) is None and ms_(1.4, 13.215, None, None) is None  # h 20% apart; stress 7.6% apart; no previous run
    u_ = ms_(1.4, 16.235, 0.6, {**prev, "umax": 0.5}); assert u_ == "mesh sensitive: fine 1.33 mm gave u_max 0.5 mm, fine 1.4 mm gives u_max 0.6 mm", u_
    assert ms_(1.4, None, None, prev) is None  # a run with no stress (modal, buckle, no criteria) is not compared and does not raise
def test_prev_result_reads_set_aside_then_results():  # the previous finished run (.mcp/prev/results.json first, else results.json); old results without a fine stress give None
    D = tempfile.mkdtemp()
    try:
        nsp = {"json": json, "os": os, "path": lambda *p: os.path.join(D, *p)}; exec(re.search(r"def prev_result.*?\n(?=def mesh_sens)", src_e, re.S).group(0), nsp)
        doc = lambda st, sh: {"mesh": {"size_mm": 2.0, "refine": 1.5}, "levels": {"fine": {"nodes": 1000, "stress": st, "probes": {"u_max": 0.4}}}, "setup_hash": sh}
        assert nsp["prev_result"]() is None
        json.dump(doc(16.2, "abc"), open(os.path.join(D, "results.json"), "w"))
        p_ = nsp["prev_result"](); assert abs(p_["h"] - 2.0 / 1.5) < 1e-9 and p_["stress"] == 16.2 and p_["umax"] == 0.4 and p_["setup"] == "abc" and p_["nodes"] == 1000, p_
        os.makedirs(os.path.join(D, ".mcp", "prev")); json.dump(doc(99.0, "xyz"), open(os.path.join(D, ".mcp", "prev", "results.json"), "w"))
        assert nsp["prev_result"]()["stress"] == 99.0
        json.dump({"mesh": {"size_mm": 2.0}, "levels": {"fine": {"nodes": 1000}}}, open(os.path.join(D, ".mcp", "prev", "results.json"), "w"))
        assert nsp["prev_result"]()["stress"] == 16.2  # no fine stress in the set-aside file: fall back to results.json
    finally: shutil.rmtree(D, ignore_errors=True)
def test_mesh_inverted_warns_only_above_one_percent():  # a large straightened-midside count is a plausibility risk note naming the count and the thin-wall cause
    assert cd(**sane, inv=(120, 10000)) == ["mesh_inverted"] and "120 of 10000" in pl(100.0, **sane, inv=(120, 10000))[0]["msg"] and "thin wall" in pl(100.0, **sane, inv=(120, 10000))[0]["msg"]
    assert cd(**sane, inv=(5, 10000)) == [] and cd(**sane, inv=(0, 0)) == [], cd(**sane, inv=(5, 10000))
    assert 'INV.setdefault(tag.split("/")[0]' in src_e and "mesh_inverted" in contract.WARN_ONLY and 'inv=INV.get(tag)' in src_e
def test_report_mesh_line_names_local_sizing():  # mesh.local sizes are in the report's mesh line
    import record
    t = record.local_line({"mesh": {"size_mm": 2.5, "local": [{"faces": [41, 42], "size_mm": 0.8}, {"box": {}, "size_mm": 1, "auto": "BORE"}]}}, 1.5)
    assert "0.8 mm coarse and 0.533 mm fine on faces 41, 42" in t and "in 1 place the engine chose" in t, t
    assert record.local_line({"mesh": {"size_mm": 2.5}}, 1.5) == ""
def test_inverted_catches_negative_zero_and_sliver_tets():  # negative, zero, and coplanar sliver straight tets must be flagged (CalculiX rejects nonpositive Jacobians)
    from connections import MID; nsi = {"np": np, "MID": MID}; exec(re.search(r"def _build_dn_flat.*?\n(?=KINDS =)", src_e, re.S).group(0), nsi)
    def mk(c):
        m = np.array([(c[i] + c[j]) / 2 for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3))])
        return np.vstack([c, m])
    good = mk(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], float))
    neg = mk(np.array([[0, 0, 0], [0, 2, 0], [2, 0, 0], [0, 0, 2]], float))       # swapped corners -> 6V = -8
    zero = mk(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [1, 1, 0]], float))      # coplanar -> 6V = 0
    sliv = mk(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 1.5e-6]], float)) # sliver -> 6V = 6e-6 mm3
    got = nsi["inverted"](np.stack([good, neg, zero, sliv])).tolist()
    assert got == [False, True, True, True], got
def test_auto_passes_stop_reasons():  # after an unconverged pass the run refines again, or ends with one plain stop reason
    ns2 = {"os": os, "solvers": __import__("solvers"), "math": _m, "mem_total": lambda: 0, "USED_MEM": {}}
    exec(re.search(r"def next_pass_nodes.*?\n\n\n", src_e, re.S).group(0), ns2); exec(re.search(r"def no_next_pass.*?\n\n\n", src_e, re.S).group(0), ns2)
    f_ = ns2["no_next_pass"]; co, fi = {"nodes": 1000}, {"nodes": 2800}
    os.environ.pop("MAX_NODES", None)
    assert f_(1, 3, 6.0, 1.5, co, fi, {"tip_uz": 0.17}, 0.1, None, "sig") is None  # first pass, room left: refine
    assert f_(3, 3, 6.0, 1.5, co, fi, {"tip_uz": 0.17}, 0.1, None, "sig")[0] == "pass_cap"
    assert f_(2, 3, 6.0, 1.5, co, fi, {"sig": 9.0}, 0.1, {"worst": "sig", "mag": 8.0}, "sig")[0] == "singular"  # the stress peak keeps growing
    assert f_(2, 3, 6.0, 1.5, co, fi, {"tip_uz": 0.2}, 0.1, {"worst": "tip_uz", "mag": 0.2}, "sig")[0] == "stalled"
    assert f_(2, 3, 6.0, 1.5, co, fi, {"tip_uz": 0.1}, 0.1, {"worst": "tip_uz", "mag": 0.2}, "sig") is None  # halved: converging, refine again
    ns2["mem_total"] = lambda: 16e9; ns2["USED_MEM"] = {"calculix": {40e3: 0.55e9, 109e3: 2.2e9}}; big = lambda nf: f_(1, 3, 6.0, 1.5, {"nodes": nf / 2.5}, {"nodes": nf}, {"tip_uz": 0.17}, 0.1, None, "sig")
    assert big(109e3) is None and big(200e3)[0] == "node_limit"  # the measured growth counts: 2.2 GB at 109,000 nodes makes 22 GB, not 12 GB, at 575,000
    ns2["mem_total"] = lambda: 0
    os.environ["MAX_NODES"] = "3000"
    try: assert f_(1, 3, 6.0, 1.5, co, fi, {"tip_uz": 0.17}, 0.1, None, "sig")[0] == "node_limit"
    finally: os.environ.pop("MAX_NODES", None)
def test_auto_passes_refine_a_real_solve():  # cantilever-01: coarse 6 mm with a tight tolerance is not converged at pass 1; the engine refines by itself and records every pass
    tmp = tempfile.mkdtemp(prefix="engine-q2-")
    try:
        def tight(s): s["mesh"]["size_mm"] = 6; s["mesh"]["auto_passes"] = 1; s["convergence"] = {"probes": ["tip_uz", "sig_mid"], "tol_pct": 0.001}
        stage(tmp, os.path.join(APP, "parts", "cantilever-01"), "cantilever-01", tight); r = run(tmp, "cantilever-01")
        mp = json.load(open(os.path.join(tmp, "cantilever-01", "results.json")))["mesh_passes"]
        assert r.returncode == 1 and mp["run"] == 2 and mp["max"] == 2 and not mp["proven"] and mp["stop"] == "pass_cap" and mp["stop_reason"], (r.returncode, mp)
        assert [p["pass"] for p in mp["passes"]] == [1, 2] and mp["passes"][1]["coarse_mm"] < mp["passes"][0]["coarse_mm"], mp["passes"]
        assert "pass 2 of 2" in open(os.path.join(tmp, "cantilever-01", "log.jsonl")).read() and "Not proven yet" in r.stdout
    finally: shutil.rmtree(tmp, ignore_errors=True)
def test_a_finer_pass_without_memory_keeps_the_result_before_it():  # the solver of pass 2 is killed as when the memory runs out: pass 1 is the result, with its own files, and the reason is said
    import contract
    tmp = tempfile.mkdtemp(prefix="engine-room-")
    try:
        fake = os.path.join(tmp, "ccx.py"); open(fake, "w").write("import os, subprocess, sys\nk = sys.argv[1]\nopen(k, 'a').write('x')\nsys.exit(137 if os.path.getsize(k) > 2 else subprocess.call([%r, *sys.argv[2:]]))\n" % contract.ccx_exe())
        w = os.path.join(tmp, "ccx.cmd" if os.name == "nt" else "ccx"); n_ = os.path.join(tmp, "n")
        open(w, "w").write(f'@"{sys.executable}" "{fake}" "{n_}" %*\n' if os.name == "nt" else f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "{n_}" "$@"\n'); os.chmod(w, 0o755)
        def tight(s): s["mesh"]["size_mm"] = 6; s["mesh"]["auto_passes"] = 2; s["convergence"] = {"probes": ["tip_uz", "sig_mid"], "tol_pct": 0.001}
        d = os.path.join(tmp, "cantilever-01"); stage(tmp, os.path.join(APP, "parts", "cantilever-01"), "cantilever-01", tight); os.environ["RATCHET_CCX"] = w
        try: r = run(tmp, "cantilever-01")
        finally: os.environ.pop("RATCHET_CCX")
        assert os.path.isfile(os.path.join(d, "results.json")), r.stdout[-1500:]
        res = json.load(open(os.path.join(d, "results.json"))); mp = res["mesh_passes"]
        assert r.returncode == 1 and mp["run"] == 1 and mp["stop"] == "node_limit" and "more memory than" in mp["stop_reason"] and "pass 1" in mp["stop_reason"], (r.returncode, mp)
        n = sum(1 for l in open(os.path.join(d, "mesh", "part-fine.inp")) if l.split(",")[0].strip().isdigit() and l.count(",") == 3)
        assert abs(n - res["levels"]["fine"]["nodes"]) < 20 and res["mesh"]["size_mm"] == 6 and not os.path.exists(os.path.join(d, "fea", "last-pass")), (n, res["levels"]["fine"]["nodes"], res["mesh"])
        assert os.path.isfile(os.path.join(d, "fea", "fine", "job.frd")) and os.path.isfile(os.path.join(d, "viz", "fine.json"))
    finally: shutil.rmtree(tmp, ignore_errors=True)
def test_a_factorization_without_memory_is_said():  # the fast build stops on a PARDISO error: memory is named for -2 only, and a run that failed never calls its memory warning an over-estimate
    tmp = tempfile.mkdtemp(prefix="engine-pardiso-")
    try:
        fake = os.path.join(tmp, "ccx.py"); w = os.path.join(tmp, "ccx.cmd" if os.name == "nt" else "ccx")
        open(w, "w").write(f'@"{sys.executable}" "{fake}" %*\n' if os.name == "nt" else f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n'); os.chmod(w, 0o755)
        for n, line, code in ((-2, "PARDISO error -2 (not enough memory)", 201), (-4, "PARDISO error -4", 0)):  # 0 and a result file: a build from 0.1.0 goes on
            open(fake, "w").write(f"import sys\nprint(' *ERROR in pardiso_factor: {line}')\nopen('job.frd', 'w').close()\nsys.exit({code})\n")
            shutil.rmtree(os.path.join(tmp, "cantilever-01"), ignore_errors=True); stage(tmp, os.path.join(APP, "parts", "cantilever-01"), "cantilever-01", lambda s: s["mesh"].update(size_mm=6)); os.environ["RATCHET_CCX"] = w
            try: r = run(tmp, "cantilever-01")
            finally: os.environ.pop("RATCHET_CCX")
            said = next(l for l in r.stdout.splitlines() if "ERROR: " in l)
            assert r.returncode == 2 and ("memory" in said.lower()) == (n == -2) and f"PARDISO error {n}" in r.stdout and "over-estimate" not in r.stdout, (n, r.returncode, r.stdout[-1500:])
    finally: shutil.rmtree(tmp, ignore_errors=True)
def test_a_bolt_that_has_not_settled_gets_smaller_elements_only_under_it():  # two plates and an M8 bolt: the next mesh of the whole part took 7 to 10 minutes, too long for a check with contact, so it ended without a verdict. No mesh here: which places, how small, how many points
    import assembly, estimate; from pathlib import Path
    ns = {"assembly": assembly, "estimate": estimate, "P": "x"}; exec(re.search(r"def peak_rings.*?(?=\ndef )", src_e, re.S).group(0), ns); was = assembly._measured
    assembly._measured = lambda S, P, known=False: ([], [("B1", 8, None)], {}, {"B1": ([45, 15, 0], [0, 0, 1], 4.5, [0, 16])})
    try:
        SU = {"mesh": {"size_mm": 3, "refine": 1.5}, "connections": [{"type": "contact", "a": {"faces": [1]}, "b": {"faces": [2]}, "friction": .2}, {"type": "bolt", "name": "B1", "d_mm": 8}]}; under, away = ({"nodes": 12000, "stress_at": {"xyz": [x, 15, .3]}} for x in (49.8, 70))
        f = lambda fi=under, **ch: ns["peak_rings"](SU, fi, {"sig": -8.0, "u": 1.5, **ch}, "sig", 5, 4.5, 1.5, 3)
        E, n = f(); s = (6.4 - 4.5) / 2.4 / 1.5; assert len(E) == 2 and all(e["auto"] == "bolt" and abs(e["size_mm"] - s) < 1e-9 and "circle" not in e["box"] for e in E), E  # the finer mesh of the pass has 3 mm, as the setup says
        assert E[0]["box"]["z"][0] < 0 < E[0]["box"]["z"][1] < 2 * s + 1e-9 and E[1]["box"]["z"][1] > 16 > E[1]["box"]["z"][0], E  # one layer into each plate, on the side of the steel
        by_hand = 2 * 5.5 * _m.pi * (6.4 ** 2 - 4.5 ** 2) * 1.25 * s * (s ** -3 - (1.5 * s) ** -3); assert abs(n - 12000 - by_hand) < 2, (n, by_hand)
        assert f(away)[0] is None and f(u=6.0)[0] is None and f(sig=-4.0)[0] is None  # the stress sits elsewhere, something else moves too, or it has settled
        SU["mesh"]["local"] = E; assert abs(f()[0][0]["size_mm"] - s / 1.5) < 1e-9  # once more: smaller again
        with tempfile.TemporaryDirectory(prefix="engine-bolt-") as tmp:
            SU["mesh"].pop("local"); a = estimate.rings(Path(tmp), SU, 0); assert abs(a[0]["points"] - by_hand) < 2, (a, by_hand)
            json.dump({"mesh_passes": {"passes": [{"change_pct": {}}]}}, open(os.path.join(tmp, "results.json"), "w")); assert estimate.rings(Path(tmp), SU, 0) == []  # the last check needed none
    finally: assembly._measured = was
def test_a_rounding_along_a_round_edge_is_a_rounded_face():  # a pressure cup, 6 mm inside where wall and floor meet: with no radius in the table that face got no finer elements, and the check ended at +8 % and "Not proven" where one more mesh settles it
    import estimate; from pathlib import Path
    PART = "from build123d import *\nwith BuildPart() as p:\n    Cylinder(50, 60, align=(Align.CENTER, Align.CENTER, Align.MIN))\n    with BuildSketch(Plane.XY.offset(14)): Circle(40)\n    extrude(amount=46, mode=Mode.SUBTRACT)\n    fillet(p.edges().filter_by(GeomType.CIRCLE).filter_by(lambda e: abs(e.radius - 40) < 1e-6 and abs(e.center().Z - 14) < 1e-6), 6)\npart = p.part\n"
    with tempfile.TemporaryDirectory(prefix="engine-round-") as tmp:
        os.makedirs(os.path.join(tmp, "cup", "cad")); open(os.path.join(tmp, "cup", "cad", "part.py"), "w").write(PART); json.dump({"mesh": {"size_mm": 5, "refine": 1.5}}, open(os.path.join(tmp, "cup", "setup.json"), "w"))
        r = testkit.run("engine.py", os.path.join(tmp, "cup"), "faces"); F = json.load(open(os.path.join(tmp, "cup", "cad", "faces.json"))); T = [f for f in F if f["type"] == "Torus"]
        assert len(T) == 1 and abs(T[0]["round_mm"] - 6) < 1e-3 and "radius" not in T[0] and not any("round_mm" in f for f in F if f not in T), (r.stdout[-500:], F)
        json.dump({"mesh_passes": {"passes": [{"local_faces": [T[0]["id"]]}]}}, open(os.path.join(tmp, "cup", "results.json"), "w")); e = estimate.peak(Path(tmp, "cup"), {"mesh": {"size_mm": 5, "refine": 1.5}})
        assert [x["faces"] for x in e] == [[T[0]["id"]]] and abs(e[0]["size_mm"] - 1.5 * (18 * T[0]["area_mm2"] / 5e4) ** .5) < 1e-6, ("the forecast leaves out the third mesh that ran there", e)
def test_a_peak_on_a_rounded_face_gets_small_elements_there():  # a strap with a hole, by hand (3 - 3.14 k + 3.667 k2 - 1.527 k3 = 2.30 at k = 10/30) x 111.1 MPa = 256 MPa; the first two meshes give 207 and 216. With auto_refine off the reason says where and which size
    PART = "from build123d import *\nwith BuildPart() as p:\n    Box(200, 30, 8, align=(Align.MIN, Align.MIN, Align.MIN))\n    with Locations((100, 15, 0)): Hole(5)\npart = p.part\n"
    pl = lambda at: {"plane": {"axis": "x", "at": at}}; tmp = tempfile.mkdtemp(prefix="engine-peak-")
    try:
        for n, more in (("by-itself", {}), ("off", {"auto_refine": False, "auto_passes": 1})):
            os.makedirs(os.path.join(tmp, n, "cad")); open(os.path.join(tmp, n, "cad", "part.py"), "w").write(PART)
            json.dump({"material": {"name": "Steel", "E_MPa": 205000, "nu": .29, "yield_MPa": 435, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 6.8, "refine": 1.5, **more}, "regions": {"A": pl(0), "B": pl(200)}, "bcs": [{"region": "A", "dofs": [1, 2, 3]}],
                       "loads": [{"type": "force", "region": "B", "vector": [17777.8, 0, 0]}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}, "convergence": {"probes": ["vm"], "tol_pct": 2}}, open(os.path.join(tmp, n, "setup.json"), "w"))
            r = run(tmp, n); assert r.returncode in (0, 1), r.stdout[-800:] + r.stderr[-800:]
            res = json.load(open(os.path.join(tmp, n, "results.json"))); mp = res["mesh_passes"]; last = mp["passes"][-1]
            if not more: assert mp["proven"] and mp["run"] == 2 and mp["meshes"] == 4 and last["local_faces"] and last["coarse_mm"] == 6.8 and abs(res["sf"]["stress_MPa"] / 256 - 1) < 0.02, (mp, res["sf"])
            else: assert not mp["proven"] and "local_mm" not in last and "5 mm radius" in mp["stop_reason"] and "elements of 1 mm" in mp["stop_reason"] and mp["rounding"]["size_mm"] == 1, mp
    finally: shutil.rmtree(tmp, ignore_errors=True)
def test_two_meshes_that_agree_but_are_too_coarse_on_a_rounding_prove_nothing():  # a bracket with a 6 mm inner rounding and a 14 mm hole, both stressed highest: the first two meshes differ by 3 % (limit 5) and give 66.9 MPa. 71.2 MPa with 0.6 mm elements on both, settled within 0.1 %
    PART = "from build123d import *\nb = Pos(45, 25, 4) * Box(90, 50, 8) + Pos(4, 25, 33) * Box(8, 50, 50)\nb = fillet(b.edges().filter_by(Axis.Y).filter_by(lambda e: abs(e.center().X - 8) + abs(e.center().Z - 8) < 1e-6), 6)\npart = b - Pos(60, 12, 4) * Cylinder(7, 8) - Pos(60, 38, 4) * Cylinder(4, 8) - Pos(4, 25, 40) * Rot(0, 90, 0) * Cylinder(5, 8)\n"
    pl = lambda at: {"plane": {"axis": "x", "at": at}}; tmp = tempfile.mkdtemp(prefix="engine-round-")
    try:
        os.makedirs(os.path.join(tmp, "b", "cad")); open(os.path.join(tmp, "b", "cad", "part.py"), "w").write(PART)
        json.dump({"material": {"name": "Steel", "E_MPa": 205000, "nu": .29, "yield_MPa": 350, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 4, "refine": 1.5}, "regions": {"A": pl(0), "B": pl(90)}, "bcs": [{"region": "A", "dofs": [1, 2, 3]}],
                   "loads": [{"type": "force", "region": "B", "vector": [0, 0, -400]}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}, "convergence": {"probes": ["vm"], "tol_pct": 5}}, open(os.path.join(tmp, "b", "setup.json"), "w"))
        r = run(tmp, "b"); assert r.returncode in (0, 1), r.stdout[-800:] + r.stderr[-800:]
        res = json.load(open(os.path.join(tmp, "b", "results.json"))); mp = res["mesh_passes"]
        assert mp["proven"] and mp["run"] == 2 and abs(res["sf"]["stress_MPa"] / 71.2 - 1) < 0.02, (mp, res["sf"])
        for d in ("cad/part.py", "setup.json"): os.makedirs(os.path.dirname(os.path.join(tmp, "seen", d)), exist_ok=True); shutil.copy(os.path.join(tmp, "b", d), os.path.join(tmp, "seen", d))
        r = subprocess.run([sys.executable, os.path.join(APP, "engine.py"), os.path.join(tmp, "seen"), "preview"], env={**os.environ, "RATCHET_PREVIEW_REFINE": "1"}, capture_output=True, text=True); assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
        r = run(tmp, "seen"); res = json.load(open(os.path.join(tmp, "seen", "results.json"))); mp = res["mesh_passes"]
        assert mp["proven"] and mp["run"] == 1 and abs(res["sf"]["stress_MPa"] / 71.2 - 1) < 0.02, ("the live view had seen the peak on the rounding", mp, res["sf"], r.stdout[-600:])  # the pair that proves nothing is not solved again
    finally: shutil.rmtree(tmp, ignore_errors=True)
def test_a_rounding_nearly_as_stressed_as_a_sharp_corner_is_checked_too():  # a strip with a sharp notch 4.5 mm deep and a round one of 3 mm: the first two meshes put the highest stress on the sharp corner, differ by 5 % (limit 10) and give 171 MPa, a pass. On the round notch 197 MPa with 0.6 mm elements, a fail
    PART = "from build123d import *\npart = Box(120, 40, 8) - Pos(-20, 17.75, 0) * Box(6, 4.5, 8) - Pos(20, -20, 0) * Cylinder(3, 8)\n"
    pl = lambda at: {"plane": {"axis": "x", "at": at}}; tmp = tempfile.mkdtemp(prefix="engine-sharp-")
    try:
        os.makedirs(os.path.join(tmp, "s", "cad")); open(os.path.join(tmp, "s", "cad", "part.py"), "w").write(PART)
        json.dump({"material": {"name": "Steel", "E_MPa": 205000, "nu": .29, "yield_MPa": 280, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 6, "refine": 1.5}, "regions": {"A": pl(-60), "B": pl(60)}, "bcs": [{"region": "A", "dofs": [1, 2, 3]}],
                   "loads": [{"type": "force", "region": "B", "vector": [20000, 0, 0]}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}, "convergence": {"probes": ["vm"], "tol_pct": 10}}, open(os.path.join(tmp, "s", "setup.json"), "w"))
        r = run(tmp, "s"); assert r.returncode in (0, 1), r.stdout[-800:] + r.stderr[-800:]
        res = json.load(open(os.path.join(tmp, "s", "results.json"))); mp = res["mesh_passes"]
        assert not res["pass"] and mp["run"] == 2 and mp["passes"][-1]["local_faces"] and abs(res["sf"]["stress_MPa"] / 197 - 1) < 0.02, (res["pass"], mp, res["sf"])
    finally: shutil.rmtree(tmp, ignore_errors=True)
ANGLE = "from build123d import *\nA = (Align.MIN,) * 3\ns = Box(50, 160, 8, align=A) + Box(8, 160, 50, align=A)\npart = fillet([e for e in s.edges().filter_by(Axis.Y) if abs(e.center().X - 8) < .01 and abs(e.center().Z - 8) < .01], 2)\n"  # its inner rounding: 2 mm radius, 160 mm long
def angle(d, mode=None, tol=5, **mesh):
    pl = lambda at: {"plane": {"axis": "z", "at": at}}; os.makedirs(os.path.join(d, "cad"), exist_ok=True); open(os.path.join(d, "cad", "part.py"), "w").write(ANGLE)
    json.dump({"material": {"name": "Steel", "E_MPa": 205000, "nu": .29, "yield_MPa": 350, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 7, "refine": 1.5, **mesh}, "regions": {"A": pl(0), "B": pl(50)}, "bcs": [{"region": "A", "dofs": [1, 2, 3]}],
               "loads": [{"type": "force", "region": "B", "vector": [2000, 0, 0]}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}, "convergence": {"probes": ["vm"], "tol_pct": tol}}, open(os.path.join(d, "setup.json"), "w"))
    r = testkit.run("engine.py", d, *([mode] if mode else [])); assert r.returncode in (0, 1), r.stdout[-800:] + r.stderr[-800:]; return r
def test_a_long_rounding_gets_small_elements_all_along():  # 75.3 MPa with 0.27 mm elements all along it. Finer only around the place where the coarse mesh had its peak: 70.3, and the check called 70.4 proven at both limits (last change 0.2 %)
    tmp = tempfile.mkdtemp(prefix="engine-long-")
    try:
        for tol in (5, 2):
            d = os.path.join(tmp, f"a{tol}"); angle(d, tol=tol); res = json.load(open(os.path.join(d, "results.json"))); mp = res["mesh_passes"]
            assert mp["proven"] and abs(res["sf"]["stress_MPa"] / 75.3 - 1) < 0.01 and (tol == 2 or mp["run"] == 2), (tol, mp, res["sf"])
    finally: shutil.rmtree(tmp, ignore_errors=True)
def test_a_size_given_to_a_long_face_is_there_all_along():  # gmsh knows the distance to a face from 20 points along it: between two of them the elements were 1.0 mm where 0.43 was asked
    sys.path.insert(0, APP); tmp = tempfile.mkdtemp(prefix="engine-size-"); d = os.path.join(tmp, "a")
    try:
        angle(d, "faces"); f = next(f["id"] for f in json.load(open(os.path.join(d, "cad", "faces.json"))) if abs((f.get("radius") or 0) - 2) < 1e-6); angle(d, "mesh", local=[{"faces": [f], "size_mm": 0.5}])
        C = glob.glob(os.path.join(d, "fea", "meshcache", "*.npz")); assert C, os.listdir(d)
        z = np.load(max(C, key=os.path.getsize)); tags, X = z["tags"], z["xyz"]; fid = dict(zip(map(tuple, z["fid_k"].tolist()), z["fid_v"].tolist())); X = np.asarray(X).reshape(-1, 3); at = np.zeros(int(max(tags)) + 1, int); at[np.asarray(tags, int)] = np.arange(len(tags))
        T = np.array([k for k, v in fid.items() if v == f]); Q = X[at[T]]; e = np.linalg.norm(Q - np.roll(Q, 1, axis=1), axis=2).mean(1); y = Q[:, :, 1].mean(1); m = [e[(y >= a) & (y < a + 4)].mean() for a in range(0, 160, 4)]
        assert any(0.85 < max(m) / s < 1.15 and min(m) / s > 0.85 for s in (0.5, 0.5 / 1.5)), (len(C), min(m), max(m))  # the size of the setup, or that of the finer level
    finally: shutil.rmtree(tmp, ignore_errors=True)
for _t in [f for n, f in list(globals().items()) if n.startswith("test_")]:  # script run of these checks (pytest collects them too)
    try: _t(); print(f"{_t.__name__}: PASS")
    except AssertionError as e: fails += 1; print(f"{_t.__name__}: FAIL {e}")
if "pytest" not in sys.modules: sys.exit(1 if fails else 0)  # script run; pytest collects the test_ functions above
