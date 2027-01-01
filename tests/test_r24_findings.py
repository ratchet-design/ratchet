"""Regression checks for the round-24 e2e findings. Run: python tests/test_r24_findings.py (the pics check needs matplotlib, which the pixi environment has).
F1 a console solve waiting for another part's run reads Queued on the parts list (solve_summary), as job_status says; F2 a peak in a
connection names the connection's region (what criteria.exclude takes), not the connection name; F7 the engine warning makes no "it grows"
claim; F9 a governing point hidden from both top views gets a view from below."""
import json, os, sys, tempfile, threading
from pathlib import Path
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))

eng = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()
mcp = open(os.path.join(HERE, "mcp_server.py"), encoding="utf-8").read()

# the engine records the region of the connection that holds the peak; its warning names it and claims no growth
check("F2: engine records stress_at.connection_region", '"connection_region": sreg_' in eng)
check("F2: engine warning names the region for criteria.exclude", "add region {sreg_ if isinstance(sreg_, str) else json.dumps(sreg_)} to criteria.exclude" in eng)
check("F7: no 'it grows with mesh refinement' claim in the connection warning", "likely singular (it grows with mesh refinement)" not in eng)
check("F2: job_results says the connection name is not a region", "(the connection name {at['connection']} is not a region)" in mcp
      and 'add {cr_txt} to criteria.exclude' in mcp)

# a console solve waiting on the engine lock is queued on the parts list too
import server as S
tmp = Path(tempfile.mkdtemp(prefix="r24-"))
pd = tmp / "p1"; (pd / ".console").mkdir(parents=True)
(pd / ".console" / "solve.json").write_text(json.dumps({"state": "running", "at": S.now(), "mode": "full"}))
(pd / ".console" / "solve.out").write_text("[queue] waiting for another part's run to finish\n")
ev = threading.Event(); th = threading.Thread(target=ev.wait, daemon=True); th.start(); S.SOLVE_WATCH[pd.name] = th  # a live watcher: the solve is not cut off
try:
    ss = S.solve_summary(pd, {"state": "running"}, {})
    check("F1: queued console solve reads queued on the parts list", ss.get("state") == "queued" and "solving" not in ss, ss)
    (pd / ".console" / "solve.out").write_text("[queue] waiting for another part's run to finish\n[queue] our turn, starting\n[mesh] [coarse] meshing\n")
    ss = S.solve_summary(pd, {"state": "running"}, {})
    check("F1: once its turn comes it reads running (solving)", ss.get("state") == "running" and ss.get("solving") == "full", ss)
finally:
    ev.set(); S.SOLVE_WATCH.pop(pd.name, None)

# a point on the bottom face of a box is hidden from both top views; the view from below shows it
try:
    import numpy as np
    import pics
    V = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]]
    T = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    p = np.array([5.0, 5.0, 0.0])
    vz = {"vertices": [c for v in V for c in v], "triangles": [i for t in T for i in t], "tag": "fine",
          "fields": {"mises": [1, 1, 1, 1, 1, 1, 1, 1]}, "extremes": {"mises": {"min": {"value": 1, "node": 1, "xyz": [0, 0, 10]}, "max": {"value": 9, "node": 309, "xyz": list(p)}}}}
    sh = pics.shared(vz); Va = np.asarray(V, float); Ta = np.asarray(T)
    top = [pics._hidden(Va, Ta, v[3], v[5], p) for v in sh["views"]]
    bel = sh["alt"](130, -35.264)
    check("F9: bottom point hidden from both top views, visible from below", all(top) and not pics._hidden(Va, Ta, bel[3], bel[5], p), (top,))
    out = tmp / "m.png"; pics.render(vz, "mises", str(out), sh)
    check("F9: render with the view from below writes the picture", out.is_file() and out.stat().st_size > 1000)
except ImportError as x:
    print(f"F9 pics: skipped on this host ({x})")

print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
