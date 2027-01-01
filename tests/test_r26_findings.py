"""Regression checks for the round-26 e2e findings. Run: python tests/test_r26_findings.py.
F1 a rerun answer at the Report gate sends the part back to Analysis (server change_gate, the rule fea-model.js redoGate shares);
F2 a mode picture's local-mode count is the engine's node count (viz stores it, pics uses it); F3 a frame result carries its largest
displacement and node, in the report and job_results; F7 check_dfm lists every violation; F9 a point hidden from both top views is shown
from another direction."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))

import server as S
check("F1: rerun option at report is a redo", S.is_redo("report", "exclude HUB_HOLES and rerun"))
check("F1: change is a redo at any gate", S.is_redo("setup", "change") and S.is_redo("report", "change"))
check("F1: accept as is / no rerun is not a redo", not S.is_redo("report", "accept as is, no rerun") and not S.is_redo("report", "accept"))
check("F1: an optimise option is not a redo", not S.is_redo("report", "run topology optimisation and rerun"))
check("F1: a rerun option at setup is not a redo (only report)", not S.is_redo("setup", "rerun with finer mesh"))

# viz stores the engine-rule node count; pics prefers it and says nodes
import numpy as np
import pics
vz = {"mode": 2, "extremes": {"umag": {"max": {"xyz": [1, 2, 3]}}}, "spread": {"n": 21, "of": 207823}}
pk = pics.mode_peak(vz, "umag", np.ones(127901))
check("F2: picture uses the engine node count", pk and pk["n"] == 21 and pk["of"] == 207823 and pk["unit"] == "nodes" and pk["local"], pk)
pk2 = pics.mode_peak({"mode": 2, "extremes": vz["extremes"]}, "umag", np.r_[np.ones(5), np.zeros(10000)])
check("F2: old viz files still count surface points", pk2 and pk2["unit"] == "surface points" and pk2["n"] == 5, pk2)
vsrc = Path(HERE, "viz.py").read_text(encoding="utf-8")
check("F2: viz writes spread for every mode", vsrc.count("mode_spr(modes[") == 2)

# alternative views beyond the view from below
# a point inside a closed box's cavity is hidden from everywhere; a point on the inner face of an open slot must be found from some direction
psrc = Path(HERE, "pics.py").read_text(encoding="utf-8")
check("F9: render walks ALT_VIEWS until one shows the point", "for az_, el_ in ALT_VIEWS" in psrc and "_hidden(V, T, v_[3], v_[5]" in psrc)

# frame max displacement
d = tempfile.mkdtemp()
try:
    shutil.copy(os.path.join(HERE, "parts", "frame-cantilever", "setup.json"), d)
    p = subprocess.run([sys.executable, os.path.join(HERE, "frame.py"), d], capture_output=True, text=True)
    R = json.load(open(os.path.join(d, "results.json")))
    md = R.get("max_disp") or {}
    u = R["steps"]["static"]["displacements"]
    mag = max((x[0] ** 2 + x[1] ** 2 + x[2] ** 2) ** 0.5 for x in u.values())
    check("F3: results.json max_disp is the largest translation and its node", md.get("node") in u and abs(md.get("value", 0) - mag) <= 1e-6 * max(mag, 1), md)
    rep = Path(d, "report.md").read_text(encoding="utf-8") if Path(d, "report.md").exists() else ""
    check("F3: frame report names the largest displacement", "Largest displacement" in rep, rep[:300])
finally:
    shutil.rmtree(d, ignore_errors=True)
msrc = Path(HERE, "mcp_server.py").read_text(encoding="utf-8")
check("F3: job_results frame text names the largest displacement", "largest displacement {fmt(R['max_disp']['value'])} mm at node" in msrc)
check("F7: check_dfm lists every violation, no 'more in dfm.json'", "more in dfm.json" not in msrc and "for v in V[:200]]" in msrc)

print("FAILS:", len(FAIL)); sys.exit(1 if FAIL else 0)
