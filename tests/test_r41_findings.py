"""Regression checks for the round-41 e2e findings. Run from the repository folder: pixi run python tests/test_r41_findings.py
F1-F3 a run is stopped at the run time limit (exit 2) so one slow ccx solve cannot hold the one-run queue for hours;
F4/F6/F7 the queued wait names how long the run holding the queue has run and the limit that bounds it (MCP job_status and the console API)."""
import importlib.util, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from testkit import FAIL, ok as check

HERE = Path(__file__).resolve().parents[1]

tmp = Path(tempfile.mkdtemp(prefix="r41-"))
os.environ.update(PARTS_DIR=str(tmp / "parts"), ENGINE_LOCK=str(tmp / "engine.lock"), RUN_TIME_LIMIT_MIN="60")
(tmp / "parts").mkdir()
spec = importlib.util.spec_from_file_location("srv_r41", HERE / "console" / "server.py")
srv = importlib.util.module_from_spec(spec); spec.loader.exec_module(srv)

# no run has written its start: only the limit is known; then the head's minutes and an upper bound
q = srv.queue_info()
check("F4: queue_info without a holder gives the limit only", q == {"limit_min": 60.0}, q)
(tmp / "engine.lock.run").write_text(str(time.time() - 25 * 60))
q = srv.queue_info()
check("F4: queue_info gives the head run's minutes", q.get("head_min") == 25 and q.get("limit_min") == 60.0, q)
w = srv.queue_words(q, 3)
check("F4: the wait names the head's run time and the limit", "has run 25 min" in w and "60 min time limit" in w, w)
check("F7: the bound counts the runs ahead (35 left of the head + 2 x 60)", "within about 155 min at most" in w, w)
check("F6: no 'a few minutes' estimate", "few minutes" not in w, w)

# the console API carries it on a queued agent job (the header badge and Solution Information read it)
pd = tmp / "parts" / "qpart"; (pd / ".mcp").mkdir(parents=True)
(pd / ".mcp" / "job.json").write_text(json.dumps({**srv.oskit.process(), "started": time.time()}))
srv.mcp_job = lambda p: ("queued", "")
st = srv.job_status(pd, {"state": "running", "gate": "analysis"})
check("F7: the console status of a queued job carries the queue", st.get("state") == "queued" and st.get("queue", {}).get("head_min") == 25, st)
srv.mcp_job = lambda p: ("running", "")
check("F7: a running job carries no queue", "queue" not in srv.job_status(pd, {"state": "running", "gate": "analysis"}))

# F4/F5/F8 in the MCP server (needs the mcp SDK): a queued part's job_status wait, a fast list_parts row, the queued refusal wording
try:
    import mcp  # noqa: F401
    have_mcp = True
except ImportError: have_mcp = False
if have_mcp:
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "console"))
    import mcp_server as ms
    qp = ms.console.PARTS / "queued-part"; (qp / ".mcp").mkdir(parents=True); (qp / "inputs").mkdir()
    (qp / "brief.json").write_text(json.dumps({"title": "Q"})); (qp / "inputs" / "part.step").write_text("x")
    (qp / ".mcp" / "job.json").write_text(json.dumps({**srv.oskit.process(), "started": time.time()}))
    (qp / ".mcp" / "engine.out").write_text("[queue] waiting for another part's run to finish\n")
    (tmp / "engine.lock.run").write_text(str(time.time() - 25 * 60)); s_, d_ = ms.state(qp)
    check("F4: job_status of a queued part names the head run's minutes", s_ == "queued" and "has run 25 min" in d_ and "few minutes" not in d_, d_)
    check("F5: list_parts' state read skips the estimate", ms.state(qp, False) == ("queued", ""))
    t0 = time.time(); lp = ms.list_parts()
    check("F5: list_parts lists the queued part", "queued-part | Q | queued" in lp, lp)
    try: ms.not_busy(qp); e = ""
    except Exception as ex: e = str(ex)
    check("F8: a tool refused on a queued part says queued, not running", "a job is queued for this part" in e, e)
else:
    print("F4/F5/F8 MCP server: skipped (no mcp SDK here)")

# a ccx that never ends is stopped at the run time limit; the job exits 2
if os.name == "nt" or shutil.which("ccx"):  # POSIX: a fake ccx that never ends (engine.py runs RATCHET_CCX in place of ccx); Windows: the real ccx with a limit shorter than its solve (a fake cmd wrapper leaves a child holding ccx's pipes)
    bind = tmp / "bin"; bind.mkdir(); fake = bind / "ccx"
    if os.name != "nt": fake.write_text("#!/bin/sh\nexec sleep 600\n"); fake.chmod(0o755)
    parts = tmp / "jparts"; parts.mkdir()
    jp = parts / "slow"; src = HERE / "parts" / "cantilever-01"
    (jp / "cad").mkdir(parents=True); shutil.copy(src / "cad" / "part.py", jp / "cad" / "part.py")
    shutil.copy(src / "brief.json", jp / "brief.json")
    shutil.copy(src / "setup.json", jp / "setup.json")
    env = {**os.environ, "PARTS_DIR": str(parts), "ENGINE_LOCK": str(tmp / "e2.lock"), "RUN_TIME_LIMIT_MIN": "0.05" if os.name == "nt" else "0.75", **({} if os.name == "nt" else {"RATCHET_CCX": str(fake)})}
    for k in ("MAX_NODES", "ENGINE_BACKEND"): env.pop(k, None)
    t0 = time.time()
    r = subprocess.run([sys.executable, str(HERE / "jobs.py"), str(jp)], env=env, cwd=HERE, capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    check("F1: the job stops at the run time limit with exit 2", r.returncode == 2 and "run time limit" in out, (r.returncode, out[-1500:]))
    check("F1: it stops within a minute of the limit, not after ccx's 600 s", time.time() - t0 < 300, time.time() - t0)
    check("F3: the cause names the limit and what makes the run faster", "time limit" in srv.fail_cause(out) and "element size" in srv.fail_cause(out), srv.fail_cause(out))
    check("F4: the run that got the queue wrote its start time", (tmp / "e2.lock.run").is_file())

print("FAILS:", len(FAIL))
sys.exit(1 if FAIL else 0)
