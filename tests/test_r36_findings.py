"""Regression checks for the round-36 e2e findings. Run: python tests/test_r36_findings.py (without gmsh the engine and MCP parts skip; under pixi run all of it runs)
F3/F10 a node-limit refusal is a plain sentence naming the submitted size, and the agent's refused run carries code/limit to the console;
F5 a mode that peaks where a local mode peaks is flagged local too; F7 exit 1 names the failed check; F11 factors parked at ccx's shift
are an overshoot (load down 10x); F12 a buckle run takes criteria.buckle_required."""
import json, math, os, shutil, subprocess, sys, tempfile
from testkit import FAIL, seg, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))
src = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()

# modes 1 and 2 peak at local mode 3's spot -> flagged local too; a mode peaking far away is not
ns = {"math": math}; exec(seg(src, "plausibility"), ns)
fl = ns["plausibility"](100, bfs=[272.69, 273.52, 273.82, 400.0], an="buckle", spread=[(900, 207823, 1), (800, 207823, 2), (154, 207823, 3), (5000, 207823, 4)],
                        where=["", "", "at (1, 2, 3) mm on CAD face 26; add mesh.local [...] there", ""], peaks=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [60, 0, 0]], near=6)
loc = sorted(f["mode"] for f in fl if f["code"] == "mode_local")
check("F5: modes sharing the local mode's peak are flagged", loc == [1, 2, 3], loc)
check("F5: the message names the local mode it follows", any("same spot as local mode 3" in f["msg"] for f in fl if f["mode"] == 1), [f["msg"] for f in fl])
check("F5: no peaks given -> old behaviour", sorted(f["mode"] for f in ns["plausibility"](100, bfs=[1, 2], an="buckle", spread=[(5000, 9e5, 1), (10, 9e5, 2)]) if f["code"] == "mode_local") == [2])

# factors at ccx's shift (all ~1) after a rescale -> the load drops 10x, not 3x; an in-range factor stops the loop
def rescale(seq):
    calls, logs = [], []
    g = {"BUCKLE_OK": {}, "BS": 1e-3, "log": lambda s, m: logs.append(m), "jwrite": lambda *a: None, "path": lambda *p: "", "level_deck_job": lambda *a: None,
         "level_solve": lambda *a: calls.append(1), "dat_table": lambda *a: seq[min(len(calls), len(seq) - 1)]}
    exec(seg(src, "buckle_rescale"), g)
    Z = type("Z", (), {"bs": 1e-3})()
    g["buckle_rescale"]({"buckle": 3, "mesh": {}}, "coarse", 3.0, Z, None)
    return Z.bs, len(calls), logs
bs, n, _ = rescale([[3.5e5, 3.6e5, 3.7e5], [0.996, 0.9997, 1.0014], [5.1, 5.2, 5.3]])
check("F11: shift cluster -> /10, then stop in range", n == 2 and abs(bs - 3.5e5 * 1e-3 / 3 / 10) < 1e-6, (bs, n))
bs, n, lg = rescale([[3.5e5], [0.996, 0.9997, 1.0014]])
check("F11: still parked at the shift after 4 tries -> a warning, not silence", n == 4 and any("unreliable" in m for m in lg), (n, lg))

# F3/F10 (console server): fields read once, never shown; the agent's refused run carries code/limit
import server as S
line = "[mesh] ERROR: [fine] NODE_LIMIT level=fine nodes=873886 cap=500000 size_mm=2.5: the fine mesh at mesh.size_mm 1.5 mm has 873886 nodes, over this account's limit of 500000"
check("F3: node_limit fields", S.node_limit(line) == {"code": "node_limit", "limit": {"level": "fine", "nodes": 873886, "cap": 500000, "size_mm": 2.5}}, S.node_limit(line))
c = S.fail_cause(line)
check("F10: cause has no raw fields and names the submitted size", "NODE_LIMIT" not in c and "size_mm=" not in c and "mesh.size_mm 1.5 mm" in c, c)
d = tempfile.mkdtemp(prefix="r36-"); pd = __import__("pathlib").Path(d) / "p"
try:
    (pd / ".mcp").mkdir(parents=True); (pd / ".mcp" / "job.json").write_text(json.dumps({"started": 1}))
    (pd / ".mcp" / "engine.out").write_text(line + "\n"); (pd / ".mcp" / "rc").write_text("5")
    rec = S.agent_failed_run(pd, None)
    check("F3: agent refusal carries code node_limit", rec.get("code") == "node_limit" and rec["limit"]["cap"] == 500000 and rec["state"] == "failed", rec)
finally: shutil.rmtree(d, ignore_errors=True)

# F12 (server): a judged solid buckle run says buckling in its fail reasons and summary
R = {"analysis": "buckle", "pass": False, "converged": True, "buckling": {"value": 136.1, "mode": 1, "required": 300, "pass": False}, "levels": {"fine": {"buckle": {"mode": 1, "factor": 136.1}}}}
check("F12: result_fail_why names buckling", "buckling" in S.result_fail_why(R), S.result_fail_why(R))

# Engine and MCP parts need the engine image (build123d, mcp)
try: import mcp_server as MS
except ImportError as ex: MS = None; print(f"SKIP MCP/engine checks on this host: {ex}")
if MS:
    d = tempfile.mkdtemp(prefix="r36-"); pd = __import__("pathlib").Path(d)
    try:
        json.dump({"analysis": "frame", "pass": False, "sf": {"value": 38.9, "required": 2, "pass": True}, "buckling": {"required": 2, "pass": False, "global": {"value": 1.45}}}, open(pd / "results.json", "w"))
        m = MS.rc_meaning(pd, 1)
        check("F7: exit 1 names buckling, not convergence", "buckling" in m and "convergence" not in m, m)
        check("F7: other codes unchanged", MS.rc_meaning(pd, 2) == MS.RC_MEANING[2])
    finally: shutil.rmtree(d, ignore_errors=True)
    base = json.load(open(os.path.join(HERE, "parts", "cantilever-01", "setup.json")))
    def eng_check(S_):
        r = subprocess.run([sys.executable, os.path.join(HERE, "engine.py"), os.path.join(HERE, "parts", "cantilever-01"), "check"], input=json.dumps(S_), capture_output=True, text=True, timeout=120)
        return r.returncode, r.stdout
    bk = {k: v for k, v in base.items() if k not in ("criteria", "checks", "probes", "convergence", "fatigue")}; bk.update(analysis="buckle", buckle=2)
    rc, out = eng_check({**bk, "criteria": {"buckle_required": 3}})
    check("F12: buckle criteria.buckle_required accepted", "criteria" not in out, out)
    rc, out = eng_check({**bk, "criteria": {"sf_required": 2, "stress_probe": "vm_max"}})
    check("F12: other criteria keys refused on buckle", "take only buckle_required" in out, out)

print("FAILED" if FAIL else "ALL PASS"); sys.exit(1 if FAIL else 0)
