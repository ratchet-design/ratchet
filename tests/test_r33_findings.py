"""Regression checks for the round-33 e2e findings. Run: python tests/test_r33_findings.py (host).
F1 a local mode names where it is (xyz, CAD faces) and a ready mesh.local entry; F2 a static setup whose every load is zero is refused by the
engine's validate (every caller: MCP and console); F5 the node-limit refusal turns the thin-wall advice into the measured wall or a CAD fix;
F6 list_parts' verdict carries the local-mode caveat; F7 the user answers Questions with a click on the part's page, or in the AI chat while it is closed; F8 a negative pressure gets a note."""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np
from testkit import FAIL, seg, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))
rd = lambda *p: open(os.path.join(HERE, *p), encoding="utf-8").read()
src, msrc = rd("engine.py"), rd("mcp_server.py")

tmp = Path(tempfile.mkdtemp(prefix="r33-"))
import viz  # engine.mode_where uses viz.clusters
ns = {"viz": viz, "np": np, "json": json, "path": lambda *a: os.path.join(str(tmp), *a)}
for k in ("mode_spread", "mode_where", "mode_wheres", "plausibility", "dfm_thinnest", "thin_note"): exec(seg(src, k), ns)

# a mode carried by 3 nodes near (10, 0, 0) on CAD face 83
used = np.arange(1, 2001); X = np.column_stack([np.linspace(0, 100, 2000), np.zeros(2000), np.zeros(2000)])
blk = [[int(n), 0.0, 0.0, 0.0] for n in used]
for n, u in ((200, 1.0), (201, 0.8), (202, 0.5)): blk[n - 1][3] = u
fn = {83: {199, 200, 201, 202}, 84: {202, 203}, 7: set(range(1000, 1100))}
w = ns["mode_where"](blk, X, used, fn, 3.0)
check("F1: where names the xyz of the peak", w.startswith("at (9.955, 0, 0) mm"), w)
check("F1: where names the CAD faces", "on CAD faces 83, 84" in w, w)
check("F1: where gives a ready mesh.local box and faces form", '"box": {"x": [' in w and '"faces": [83, 84], "size_mm": 1.0' in w, w)
sp = ns["mode_spread"]([np.array(blk)])
f = ns["plausibility"](100.0, bfs=[155.38], an="buckle", spread=sp, where=[w])
m = [x for x in f if x["code"] == "mode_local"][0]["msg"]
check("F1: mode_local msg carries the location and the mesh.local entry", "at (9.955, 0, 0) mm on CAD faces 83, 84" in m and "add mesh.local [{" in m and "mesh.local on those faces" not in m, m)
f0 = ns["plausibility"](100.0, bfs=[155.38], an="buckle", spread=sp)
check("F1: without a location the old words stay", "mesh.local on those faces" in f0[0]["msg"], f0)
blk_all = [[int(n), 0.0, 0.0, 1.0] for n in used]  # a global mode: every node moves
wl = ns["mode_wheres"]([blk, blk_all], ns["mode_spread"]([np.array(blk), np.array(blk_all)]), X, used, fn, {"mesh": {"size_mm": 3.0}})
check("F1: mode_wheres locates the local mode only", wl[0].startswith("at (9.955, 0, 0) mm") and wl[1] == "", wl)

# thin-wall advice from dfm.json
check("F5: no DFM check -> CAD fix named", "thicken or remove it in CAD" in ns["thin_note"](1.2))
(tmp / "dfm.json").write_text(json.dumps({"violations": [{"rule": "min_wall", "value": 0.098, "where": {"point": [1, 2, 3]}}, {"rule": "min_wall", "value": 0.9}]}))
t5 = ns["thin_note"](1.2)
check("F5: sliver named with its thickness and a CAD fix", "wall of 0.098 mm at [1, 2, 3] mm" in t5 and "no local size there fits this limit" in t5, t5)
(tmp / "dfm.json").write_text(json.dumps({"violations": [{"rule": "min_wall", "value": 0.8}]}))
check("F5: a wall that fits gets a local size", "about 0.4 mm" in ns["thin_note"](1.2))
check("F5: refusal keeps the size advice the console parses", "raise mesh.size_mm to {suggest(ms, rf):.1f} mm" in src and "{thin_note(ms)}" in src)

# a load without a size is an unfinished setup: kept, but not solved (contract.unfinished, asked by the engine's validate)
import contract
check("F2: the engine asks for unfinished loads", "contract.unfinished(" in seg(src, "validate"))
z = lambda l, **s: [m for m, *_ in contract.unfinished({"loads": [l], **s})]
check("F2: zero force / pressure / remote have no size", z({"type": "force", "vector": [0, 0, 0]}) and z({"type": "pressure", "p_MPa": 0}) and z({"type": "remote"}))
check("F2: a real load has one", not z({"type": "force", "vector": [0, -1, 0]}) and not z({"type": "pressure", "p_MPa": -5}) and not z({"type": "remote", "moment": [0, 0, 5]}))
one = lambda v: {"type": "force", "region": "A", "vector": v}
check("F2: a zero is an answer when another load case has the size", not contract.unfinished({"steps": [{"loads": [one([0, 0, 9])]}, {"loads": [one([0, 0, 0])]}]}) and len(contract.unfinished({"steps": [{"loads": [one([0, 0, 0])]}, {"loads": [one([0, 0, 0])]}]})) == 2)
bear = {"type": "bearing", "region": "PUSH", "force": [0, 0, 5000]}; rest = {"type": "force", "region": "PUSH", "vector": [0, 0, 0]}
check("F2: a rest case may write the bearing load of another case as a force of 0, not a load of another face", not contract.unfinished({"steps": [{"loads": [bear]}, {"loads": [rest]}]}) and len(contract.unfinished({"steps": [{"loads": [bear]}, {"loads": [{**rest, "region": "TOP"}]}]})) == 1)
check("F2: unfinished is a draft, a mistake is not", contract.draft(z({"type": "force", "vector": [0, 0, 0]})) and not contract.draft(["unknown analysis"]))

# list_parts' verdict line carries the local-mode caveat
import server as S
pd = tmp / "bk"; pd.mkdir()
(pd / "results.json").write_text(json.dumps({"analysis": "buckle", "pass": True, "converged": True, "levels": {"fine": {"buckle": {"mode": 1, "factor": 155.38},
    "plausibility": [{"code": "mode_local", "mode": 1, "msg": "x"}]}}}))
vl = S.verdict_line(pd)
check("F6: verdict says local mode", "buckling factor 155.38 (mode 1, local mode, likely a mesh artefact)" in vl, vl)
(pd / "results.json").write_text(json.dumps({"analysis": "buckle", "pass": True, "converged": True, "levels": {"fine": {"buckle": {"mode": 1, "factor": 155.38}, "plausibility": []}}}))
check("F6: no caveat without the flag", "(mode 1)" in S.verdict_line(pd), S.verdict_line(pd))

# F7, F8 (MCP)
check("F7: Questions are answered on the part's page, in the AI chat while it is closed", "The user answers Questions with a click on the part's page, or in the AI chat while that page is closed" in msrc and "record_answer counts only while the page is closed" in msrc)
nn = {}; exec(seg(msrc, "neg_pressure_note"), nn); npn = nn["neg_pressure_note"]
check("F8: negative pressure noted", "loads[0] (p_MPa -5) is a negative pressure" in npn({"loads": [{"type": "pressure", "region": "PR", "p_MPa": -5}]}))
check("F8: positive pressure silent", npn({"loads": [{"type": "pressure", "region": "PR", "p_MPa": 5}]}) == "")
check("F8: submit_job appends the note", "+ neg_pressure_note(S)" in msrc)

print("test_r33_findings:", "OK" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
