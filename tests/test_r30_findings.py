"""Regression checks for the round-30 e2e findings. Run: python tests/test_r30_findings.py (host).
F1 a stop that lands after the engine wrote results.json discards that run's result (the stop wins); F2 the console solve message names
every failed check (mesh not converged, not a passing SF) and follows a later agent run; F6 a build_dir set by check_dfm is not called a
brief override; F7 Solution Information shows the agent's failed run."""
import json, os, sys, tempfile, time
from pathlib import Path
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))

import server as S
tmp = Path(tempfile.mkdtemp(prefix="r30-"))

# no earlier result (launch had nothing to set aside: only its marker): the stopped run's own results.json and pictures go, nothing is "kept"
pd = tmp / "stop-a"; (pd / ".mcp" / "prev").mkdir(parents=True); (pd / ".mcp" / "prev" / "run.json").write_text("{}"); (pd / "pics").mkdir()
(pd / "results.json").write_text(json.dumps({"pass": True, "sf": {"value": 1.72}})); (pd / "pics" / "fine-mises.png").write_bytes(b"x")
kept = S.restore_prev(pd)
check("F1 stop wins, no earlier result", not kept and not (pd / "results.json").exists() and not (pd / "pics").exists(), [kept, list(pd.rglob("*"))])
# with an earlier result set aside, that one comes back (not the stopped run's)
pd = tmp / "stop-b"; (pd / ".mcp" / "prev" / "pics").mkdir(parents=True); (pd / "pics").mkdir()
(pd / "results.json").write_text(json.dumps({"sf": {"value": 9}})); (pd / ".mcp" / "prev" / "results.json").write_text(json.dumps({"sf": {"value": 2}})); (pd / ".mcp" / "prev" / "run.json").write_text("{}")
(pd / ".mcp" / "prev" / "pics" / "old.png").write_bytes(b"o"); (pd / "pics" / "new.png").write_bytes(b"n")
kept = S.restore_prev(pd)
check("F1 stop wins, earlier result kept", kept and json.loads((pd / "results.json").read_text())["sf"]["value"] == 2 and (pd / "pics" / "old.png").exists() and not (pd / "pics" / "new.png").exists())

# the AI's run is stopped: its own setup goes back to the one of the kept result, but one the user changed during the run stays
import jobs
for edited in (False, True):
    pd = tmp / f"stop-edit-{edited}"; (pd / ".mcp" / "prev").mkdir(parents=True)
    (pd / "setup.json").write_text(json.dumps({"loads": ["ai"]})); (pd / ".mcp" / "solved-setup.json").write_text(json.dumps({"loads": ["old"]}))
    (pd / ".mcp" / "prev" / "results.json").write_text("{}"); (pd / ".mcp" / "prev" / "run.json").write_text("{}")
    (pd / ".mcp" / "job.json").write_text(json.dumps({"started": 1, "setup": jobs.setup_mark(pd)}))
    if edited: (pd / "setup.json").write_text(json.dumps({"loads": ["hand"]}))
    S.restore_prev(pd); got = json.loads((pd / "setup.json").read_text())["loads"][0]
    check(f"a stop {'keeps a hand edit' if edited else 'puts the old setup back'}", got == ("hand" if edited else "old"), got)

# an SF above the required one that failed on convergence names the convergence, never "below the required"
R = {"pass": False, "converged": False, "change_pct": {"verdict": 10.09, "vm_max": 3.0}, "sf": {"value": 18.7, "required": 1.5, "pass": True}}
m = S.check_fail_msg(R, 5)
check("F2 message names the failed check", "below" not in m and "mesh not converged" in m and "+10.09%" in m and "5% limit" in m, m)
check("F2 SF fail still named", "safety factor 1.2 is below the required 1.5" in S.check_fail_msg({"pass": False, "converged": True, "sf": {"value": 1.2, "required": 1.5, "pass": False}}))
check("F2 pass has no message", S.check_fail_msg({"pass": True}) == "")
# a later agent run replaces the console solve's message with its own (here a pass: no message)
pd = tmp / "msg"; (pd / ".console").mkdir(parents=True)
(pd / ".console" / "solve.json").write_text(json.dumps({"state": "done", "at": "2026-01-01T00:00:00+00:00", "end": "2026-01-01T00:00:10+00:00", "msg": "Solved, but a check failed: x"}))
(pd / "results.json").write_text(json.dumps({"pass": True, "sf": {"value": 29.2, "required": 1.5, "pass": True}}))
s = S.solve_state(pd)
check("F2 newest run's message", s.get("agent_run") and s.get("msg") == "", s)

# an agent run that failed (exit 5) after the last console solve shows as failed in Solution Information, with its error
pd = tmp / "fail"; (pd / ".mcp").mkdir(parents=True)
(pd / ".mcp" / "job.json").write_text(json.dumps({"started": time.time() - 5}))
(pd / ".mcp" / "engine.out").write_text("[coarse] ERROR: region GHOST has no nodes: the part's nodes span x 0 to 8\n[jobs] run refunded\n")
(pd / ".mcp" / "rc").write_text("5")
r = S.solve_with_estimate(pd)
check("F7 agent failed run shown", isinstance(r, dict) and r.get("state") == "failed" and r.get("by") == "agent" and "exit 5" in r.get("msg", ""), r)
(pd / ".mcp" / "rc").write_text("0")
check("F7 a finished agent run is not failed", S.solve_with_estimate(pd) is None)

# Q4: the estimate is this part's last finished run of the same kind (took[mode]); none when it has no such run
pd = tmp / "est"; (pd / ".console").mkdir(parents=True)
sj = lambda **k: (pd / ".console" / "solve.json").write_text(json.dumps(k))
sj(state="running", mode="full", at="2026-01-01T00:00:00+00:00", took={"coarse": 3, "full": 41})
check("Q4 full run uses took.full", S.solve_with_estimate(pd).get("estimate_s") == 41, S.solve_with_estimate(pd))
sj(state="running", mode="coarse", at="2026-01-01T00:00:00+00:00", took={"coarse": 3, "full": 41})
check("Q4 coarse run uses took.coarse", S.solve_with_estimate(pd).get("estimate_s") == 3, S.solve_with_estimate(pd))
sj(state="running", mode="coarse", at="2026-01-01T00:00:00+00:00", took={"full": 41})
check("Q4 no run of this kind: no estimate_s", "estimate_s" not in S.solve_with_estimate(pd), S.solve_with_estimate(pd))
sj(state="running", mode="full", at="2026-01-01T00:00:00+00:00")
check("Q4 no runs at all: no estimate_s", "estimate_s" not in S.solve_with_estimate(pd), S.solve_with_estimate(pd))

# build_dir set by check_dfm is named as that; a brief override stays a brief override
import dfm
L = dfm.limits({"process_key": "am_fdm", "dfm": {"build_dir": [1, 0, 0]}, "dfm_by_check": ["build_dir"]})
check("F6 build_dir source", L.get("build_dir_source") == "check_dfm build_dir", L.get("build_dir_source"))
L = dfm.limits({"process_key": "am_fdm", "dfm": {"build_dir": [1, 0, 0]}})
check("F6 brief build_dir source", L.get("build_dir_source") == "the brief's dfm.build_dir", L.get("build_dir_source"))
src = Path(HERE, "dfm.py").read_text(encoding="utf-8")
check("F6 report line", "Set by check_dfm: " in src and "k not in by_chk" in src)

print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(1 if FAIL else 0)
