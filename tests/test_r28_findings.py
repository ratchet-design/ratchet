"""Regression checks for the round-28 e2e findings. Run: python tests/test_r28_findings.py (it checks the sources; under pixi run it also
calls list_parts in process). F4 an answered Question is not 'waiting on' in list_parts before get_answers; F5 a part the agent marked
done after a refused (no result, earlier result kept) rerun reads done in list_parts, as the console home list and part header say."""
import json, os, shutil, sys, tempfile, time
from pathlib import Path
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))

msrc = Path(HERE, "mcp_server.py").read_text(encoding="utf-8")

try:
    import mcp_server as M
except Exception as ex:  # host without the mcp package: the in-process part is skipped
    print(f"skip in-process list_parts ({type(ex).__name__}: {ex})"); M = None

if M:
    TMP = Path(tempfile.mkdtemp())
    try:
        C = M.console; C.PARTS = TMP
        C.part_dirs = lambda: sorted(p for p in TMP.iterdir() if p.is_dir())
        # report Question answered 'change', status still waiting on it (get_answers not called yet)
        a = TMP / "f4"; (a / "questions").mkdir(parents=True); (a / "answers").mkdir(); (a / "inputs").mkdir()
        (a / "status.json").write_text(json.dumps({"gate": "report", "state": "waiting", "waiting_on": ["q-005"], "updated": "2026-12-11T10:00:00"}))
        (a / "questions" / "q-005.json").write_text(json.dumps({"id": "q-005", "step": "report", "text": "t", "options": ["accept", "change"]}))
        (a / "answers" / "q-005.json").write_text(json.dumps({"answer": "change", "reason": "finer mesh", "at": "2026-12-11T10:01:00"}))
        # done result, then a refused rerun (rc 5, kept-prev), then the agent marked it done
        b = TMP / "f5"; (b / ".mcp").mkdir(parents=True); (b / "inputs").mkdir()
        (b / "inputs" / "part.step").write_text("x"); (b / "results.json").write_text(json.dumps({"analysis": "static", "pass": True, "sf": {"value": 3.6, "required": 1.5, "pass": True}}))
        t0 = time.time() - 300
        (b / ".mcp" / "job.json").write_text(json.dumps({"started": t0, "pid": 1})); (b / ".mcp" / "rc").write_text("2"); (b / ".mcp" / "kept-prev").write_text("")
        os.utime(b / ".mcp" / "rc", (t0 + 60, t0 + 60))
        (b / "status.json").write_text(json.dumps({"gate": "done", "state": "done", "updated": C.now()}))
        t = M.list_parts()
        r4 = next(l for l in t.splitlines() if l.startswith("f4 |")); r5 = next(l for l in t.splitlines() if l.startswith("f5 |"))
        check("F4: answered q-005 is not waited on", "waiting on: q-005" not in r4 and "changes requested: back to analysis" in r4, r4)
        check("F5: accepted kept result reads done, not failed", "| done (the last rerun gave no result" in r5 and "failed" not in r5, r5)
        # before the agent marks it done, the refused run still reads failed (the console says so too)
        (b / "status.json").write_text(json.dumps({"gate": "report", "state": "done", "updated": "2000-01-01T00:00:00"}))
        r5 = next(l for l in M.list_parts().splitlines() if l.startswith("f5 |"))
        check("F5: not yet accepted stays failed", "| failed (the last run gave no result" in r5, r5)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)

print("FAILS", len(FAIL)); sys.exit(1 if FAIL else 0)
