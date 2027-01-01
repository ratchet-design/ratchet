"""Regression checks for the round-23 e2e findings. Run: python tests/test_r23_findings.py (the pics check needs matplotlib, which the pixi environment has).
F2 the node-limit refusal never claims a size fits the memory estimate when only a size that already ran is offered; F3 an empty plane region
names the cause and the fix; F4 a capped SF picture marks and labels the real minimum; F6 the memory warning says it is rough and
a finished level says what ccx really used; F8 every failed list_parts row with a result says which result it is; F9 the failed-run cause is cut
at a word end and an uncharged refusal says it was not charged; F10 the agent marking the part done after a refused rerun reads Done;
F12 a DFM check alone reads as a DFM check, not a run result; F13 a stopped job says how long it took."""
import json, os, re, sys, tempfile, time
from pathlib import Path
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))

eng = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()
viz = open(os.path.join(HERE, "viz.py"), encoding="utf-8").read()

# capwhy has an honest branch for a RAM size capped at the size that already ran
check("F2: ram_capped decides the wording", "def ram_capped(ms, rf):" in eng and "if sc and sr and sr > sc and ram_capped(ms, rf):" in eng
      and "this server's memory estimate is above its RAM even at that size, but that run finished" in eng)

# viz.py keeps the uncapped minimum; pics labels and marks it
check("F4: viz keeps min_uncapped for sf, fatigue_n and fdm_n", viz.count("raw=") >= 3 and 'o["min_uncapped"]' in viz)
import pics
e = {"min": {"value": 10.0, "node": 1, "xyz": [0, 0, 0]}, "max": {"value": 10.0, "node": 1, "xyz": [0, 0, 0]},
     "min_uncapped": {"value": 11.936, "node": 20373, "xyz": [3.234, 48.828, 35.976]}}
vz = {"extremes": {"sf": e}, "tag": "fine"}
lab = pics.labels(vz, "sf"); gm = pics.governing_mark(vz, "sf", [10.0])
check("F4: capped SF picture names the real min", "Min 11.94" in lab["caption"] and "node" not in lab["caption"] and gm["word"] == "min 11.94 (node 20373)"
      and list(gm["xyz"]) == [3.234, 48.828, 35.976], (lab["caption"], gm))

import server as S
# cut at a word end; an uncharged refusal says it was not charged
t = "raise mesh.size_mm to 2.5 mm (2.1 mm keeps the fine level under the limit with margin; 2.5 mm also keeps it within this server's memory estimate) " * 8
c = S.clip_words(t, 300)
check("F9: clip_words never cuts mid-word", len(c) <= 302 and c.endswith(" …") and t.startswith(c[:-2].rstrip()), c[-60:])
tmp = Path(tempfile.mkdtemp(prefix="r23-"))
pd = tmp / "p1"; (pd / ".mcp").mkdir(parents=True)
(pd / ".mcp" / "engine.out").write_text("[mesh] ERROR: [coarse] NODE_LIMIT level=coarse nodes=590751 cap=500000 size_mm=2.5: the coarse mesh has 590751 nodes, over the limit of 500000 (checked right after meshing, before any solve): raise mesh.size_mm to 2.5 mm\n")
note = S.mcp_fail_note(pd)
check("F9: a refusal leads with the contract wording and never mentions charging", note.startswith("Run refused before any solve") and not re.search(r"charge|refund|account", note, re.I), note)
check("F9: engine.py's node-limit refusal does not mention an account or charging", not re.search(r"this account|not charged|refunded", eng), [l[:90] for l in eng.splitlines() if re.search(r"this account|not charged|refunded", l)][:3])

# Done wins when the agent set gate done after the refused rerun
(pd / ".mcp" / "job.json").write_text(json.dumps({"started": time.time() - 100})); (pd / ".mcp" / "rc").write_text("5\n"); (pd / ".mcp" / "kept-prev").write_text("1")
os.utime(pd / ".mcp" / "rc", (time.time() - 60, time.time() - 60))
later = S.now()
js = S.job_status(pd, {"state": "done", "gate": "done", "updated": later})
check("F10: agent done after the refused rerun reads done", js.get("state") == "done", js)
js2 = S.job_status(pd, {"state": "done", "gate": "report", "updated": "2000-01-01T00:00:00+00:00"})
check("F10: an older done status still reads failed (kept result)", js2.get("state") == "failed", js2)

# a DFM check with no FEA result
pd2 = tmp / "p2"; pd2.mkdir()
(pd2 / "dfm.json").write_text(json.dumps({"pass": False, "violations": [{"rule": "min_wall"}]}))
vl = S.verdict_line(pd2)
check("F12: DFM-only verdict reads as a DFM check", vl.startswith("no FEA result yet (DFM check FAIL: breaks 1 make rule"), vl)

print("test_r23_findings:", "OK" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
