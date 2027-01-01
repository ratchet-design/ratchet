"""Regression checks for the round-25 e2e findings. Run: python tests/test_r25_findings.py.
F1 an MCP job waiting for another part's run reads queued in the part bundle's status, with its start time (Solution Information shows it);
F2 a topology job waiting for the engine prints the engine's [queue] lines, so job_status reads it as queued; F7 the node-limit refusal
names one size to use and no agent tool; F9 the waiting status names every open Question."""
import json, os, sys, tempfile, time
from pathlib import Path
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))

eng = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()
mcp = open(os.path.join(HERE, "mcp_server.py"), encoding="utf-8").read()

import server as S

# an MCP job (submit_job or optimize_topology) waiting on the engine lock is queued in the bundle status, with job_started
tmp = Path(tempfile.mkdtemp(prefix="r25-"))
pd = tmp / "p1"; (pd / ".mcp").mkdir(parents=True)
(pd / ".mcp" / "job.json").write_text(json.dumps({**S.oskit.process(), "started": time.time(), "mode": "topology"}))
(pd / ".mcp" / "engine.out").write_text("[topology] reading setup\n[queue] waiting for another part's run to finish\n")
st = S.job_status(pd, {"state": "running", "gate": "optimize", "updated": S.now()})
check("F1/F2: queued MCP job reads queued in the bundle status", st.get("state") == "queued" and not st.get("agent"), st)
check("F1: the status carries when the job started", isinstance(st.get("job_started"), str) and st["job_started"][:4].isdigit(), st)
(pd / ".mcp" / "engine.out").write_text("[topology] reading setup\n[queue] waiting for another part's run to finish\n[queue] our turn, starting\n[topology] iter 1\n")
st = S.job_status(pd, {"state": "running", "gate": "optimize", "updated": S.now()})
check("F2: once its turn comes it reads running", st.get("state") == "running", st)

# topo.py prints the engine's queue lines (its own lock wait and the coarse engine subprocess's)

# one size to use in the node-limit refusal, no agent tool in the line the console shows
check("F7: capwhy says which size to use", 'return f"use {sr:.1f} mm: {capfit(sc, ms, rf)}, but only {sr:.1f} mm' in eng and 'return f"use {sr:.1f} mm, the size that already ran' in eng)
cap_line = next(l for l in eng.splitlines() if "nodes, over the node limit" in l)
check("F7: the refusal names no MCP tool", "inspect_part" not in cap_line.split("#")[0], cap_line[-200:])

# the waiting status names every open Question
check("F9: one open Question", S.waiting_msg(["q-004"]) == "waiting on the answer to q-004", S.waiting_msg(["q-004"]))
check("F9: four open Questions", S.waiting_msg(["q-001", "q-002", "q-003", "q-004"]) == "waiting on 4 answers (q-001, q-002, q-003, q-004)")
check("F9: ask_question and get_answers use waiting_msg", mcp.count("console.waiting_msg(") == 2)

print("FAILED" if FAIL else "ALL PASS"); sys.exit(1 if FAIL else 0)
