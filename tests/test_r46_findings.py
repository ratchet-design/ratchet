"""Regression checks for the round-46 e2e findings. Run from the repository folder: pixi run python tests/test_r46_findings.py
F1 an MCP run refused at the node limit reads "Run refused before any solve" in the console's solve message and Activity log line, never "failed";
F5 the engine's NODE_LIMIT fields carry the size range (lo_mm), read into the solve record;
F2 the frame report names a section in words, not JSON;
F6 a local mode's zoomed view turns to a side that shows the peak when the peak is hidden there."""
import sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "console"))
import server as console  # noqa: E402


LINE = ("[mesh] [fine] NODE_LIMIT level=fine nodes=873886 cap=500000 size_mm=3.0 lo_mm=2.1: the fine mesh at mesh.size_mm 1.5 mm has 873886 nodes, "
        "over this account's limit of 500000 (checked right after meshing, before any solve): raise mesh.size_mm to 3.0 mm")

# the size range is a field; an old line without lo_mm still parses
nl = console.node_limit(LINE)
check("F5: node_limit reads lo_mm", nl.get("limit", {}).get("lo_mm") == 2.1 and nl["limit"]["size_mm"] == 3.0, nl)
old = console.node_limit(LINE.replace(" lo_mm=2.1", ""))
check("F5: a line without lo_mm still parses", old.get("code") == "node_limit" and "lo_mm" not in old["limit"], old)

# the cause has no stage tags and no machine fields; the console's agent-run message says refused, not failed
cause = console.fail_cause(LINE)
check("F1: fail_cause strips every leading tag and the NODE_LIMIT fields", cause.startswith("the fine mesh") and "NODE_LIMIT" not in cause, cause)
pd = Path(tempfile.mkdtemp(prefix="r46-")); (pd / ".mcp").mkdir()
(pd / ".mcp" / "engine.out").write_text(LINE + "\n[jobs] run refunded\n", encoding="utf-8")
note = console.mcp_fail_note(pd)
check("F1: the agent-run message says refused, not failed", note.startswith("Run refused before any solve") and "failed" not in note.lower(), note)
(pd / ".mcp" / "engine.out").write_text("[ccx] ERROR: solver diverged\n[jobs] run refunded\n", encoding="utf-8")
check("F1: a real failure keeps 'The run failed'", console.mcp_fail_note(pd).startswith("The run failed: solver diverged"), console.mcp_fail_note(pd))

# a frame section in words
import frame  # noqa: E402
check("F2: tube section in words", frame.sec_text({"tube": {"od_mm": 25.4, "wall_mm": 1.65}}) == "tube OD 25.4 x 1.65 mm wall", frame.sec_text({"tube": {"od_mm": 25.4, "wall_mm": 1.65}}))
check("F2: every kind has words, no JSON", all("{" not in frame.sec_text(s) for s in ({"box": {"w_mm": 40, "h_mm": 30, "wall_mm": 2}}, {"rect": {"w_mm": 20, "h_mm": 10}}, {"circ": {"d_mm": 12}})))

# a local mode whose peak is visible in the left view but hidden in the right (zoom) view: the right view turns
try:
    import numpy as np
    import pics
    V = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]]
    T = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    Va, Ta = np.asarray(V, float), np.asarray(T)
    vz0 = {"vertices": [c for v in V for c in v], "triangles": [i for t in T for i in t], "tag": "fine"}
    sh = pics.shared(vz0)
    side = [p for p in ([5, 0, 5], [10, 5, 5], [5, 10, 5], [0, 5, 5]) if not pics._hidden(Va, Ta, sh["views"][0][3], sh["views"][0][5], np.array(p, float))
            and pics._hidden(Va, Ta, sh["views"][1][3], sh["views"][1][5], np.array(p, float))]
    check("F6: a side point visible left, hidden right exists", bool(side))
    p = side[0]; vi = min(range(8), key=lambda i: np.linalg.norm(Va[i] - p))
    f = [0.0] * 8; f[vi] = 1.0
    vz = {**vz0, "mode": 1, "fields": {"umag": f}, "spread": {"n": 1, "of": 100000}, "extremes": {"umag": {"min": {"value": 0, "node": 0, "xyz": V[0]}, "max": {"value": 1, "node": vi, "xyz": p}}}}
    sh = pics.shared(vz); calls = []
    alt = sh["alt"]; sh["alt"] = lambda az, el: (calls.append((az, el)), alt(az, el))[1]
    out = Path(tempfile.mkdtemp(prefix="r46p-")) / "m.png"; pics.render(vz, "umag", str(out), sh)
    check("F6: the zoomed view looks for a side that shows the peak", bool(calls) and out.stat().st_size > 1000, calls)
except ImportError as x:
    print(f"F6 pics: skipped on this host ({x})")

print("FAILS:", len(FAIL)); sys.exit(1 if FAIL else 0)
