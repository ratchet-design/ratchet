"""Regression checks for the round-47 e2e findings. Run from the repository folder: pixi run python tests/test_r47_findings.py
F1 submit_job moves a part still before the analysis gate to analysis (to_analysis), never back from a later gate;
F5 a missing material is one engine line, not its E_MPa / nu range lines too;
F3 an SF picture of a setup without criteria says information only; F4 an all-zero field has no max marker;
F10 an interior peak is marked on the surface above it and said to be below that face."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "console"))
import server as console  # noqa: E402


# the engine's check mode on {"analysis": "static"}
pd = Path(tempfile.mkdtemp(prefix="r47-"))
p = subprocess.run([sys.executable, str(HERE / "engine.py"), str(pd), "check"], input=json.dumps({"analysis": "static"}), capture_output=True, text=True, timeout=120)
errs = [l for l in p.stdout.splitlines() if l.startswith("ERROR: ")]
if errs:
    check("F5: one material line", sum("material" in l for l in errs) == 1 and not any("must be" in l and "material." in l for l in errs), errs)
    p = subprocess.run([sys.executable, str(HERE / "engine.py"), str(pd), "check"], input=json.dumps({"analysis": "static", "material": {"E_MPa": -1, "nu": 0.7}}), capture_output=True, text=True, timeout=120)
    check("F5: given values out of range still get their range lines", "material.E_MPa must be > 0" in p.stdout and "material.nu must be in" in p.stdout, p.stdout[-400:])
else:
    check("F5: engine check prints ERROR lines for a setup with no bcs, mesh or geometry", False, (p.stdout + p.stderr).strip()[-400:])

# F1
try:
    os.environ.setdefault("CONSOLE_DATA", str(pd))
    import mcp_server as ms
    q = Path(tempfile.mkdtemp(prefix="r47g-"))
    (q / "status.json").write_text(json.dumps({"gate": "setup", "state": "running"}))
    ms.to_analysis(q); check("F1: setup -> analysis on submit", json.loads((q / "status.json").read_text())["gate"] == "analysis")
    (q / "status.json").write_text(json.dumps({"gate": "report", "state": "waiting"}))
    ms.to_analysis(q); check("F1: a later gate is kept", json.loads((q / "status.json").read_text())["gate"] == "report")
    (q / "status.json").unlink(); ms.to_analysis(q); check("F1: no status yet -> analysis", json.loads((q / "status.json").read_text())["gate"] == "analysis")
except ImportError as x:
    print(f"F1: skipped on this host ({x})")

try:
    import numpy as np
    import pics
    V = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]]
    T = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    vz = {"vertices": [c for v in V for c in v], "triangles": [i for t in T for i in t], "tag": "fine", "face_ids": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]}
    # an interior node 0.76 mm under the top face (z = 10)
    vz10 = {**vz, "fields": {"mises": [1.0] * 8}, "extremes": {"mises": {"min": {"value": 0.1, "node": 0, "xyz": V[0]}, "max": {"value": 82.2, "node": 99, "xyz": [5, 5, 9.24]}}}}
    pk = pics.governing_mark(vz10, "mises", np.ones(8))
    check("F10: interior peak marked on the face above it", np.allclose(pk["xyz"], [5, 5, 10]) and "0.76 mm below Face 2" in pk["word"], pk)
    pk = pics.governing_mark({**vz10, "extremes": {"mises": {**vz10["extremes"]["mises"], "max": {"value": 82.2, "node": 6, "xyz": V[6]}}}}, "mises", np.ones(8))
    check("F10: a surface node is unchanged", "below" not in pk["word"] and np.allclose(pk["xyz"], V[6]), pk)
    # F10 again on a taller block (top at z = 20) with the interior node 1.54 mm under it: the depth is measured, not fixed
    V2 = [[x, y, 2 * z] for x, y, z in V]
    vz20 = {**vz, "vertices": [c for v in V2 for c in v], "fields": {"mises": [1.0] * 8}, "extremes": {"mises": {"min": {"value": 0.1, "node": 0, "xyz": V2[0]}, "max": {"value": 82.2, "node": 99, "xyz": [5, 5, 18.46]}}}}
    pk20 = pics.governing_mark(vz20, "mises", np.ones(8))
    check("F10: the depth follows the node (1.54 mm below Face 2 on the taller block)", np.allclose(pk20["xyz"], [5, 5, 20]) and "1.5 mm below Face 2" in pk20["word"], pk20)
    # all-zero deflection
    vz4 = {**vz, "fields": {"umag": [0.0] * 8}, "extremes": {"umag": {"min": {"value": 0, "node": 1, "xyz": V[0]}, "max": {"value": 0, "node": 1, "xyz": V[0]}}}}
    check("F4: no marker on an all-zero field", pics.governing_mark(vz4, "umag", np.zeros(8)) is None)
    # F3
    vz3 = {**vz, "sf_info_only": True, "extremes": {"sf": {"min": {"value": 2.5, "node": 3, "xyz": V[3]}, "max": {"value": 10, "node": 4, "xyz": V[4]}}}}
    lab = pics.labels(vz3, "sf")
    check("F3: no criteria -> information only, not a safety factor", "Information only" in lab["caption"] and lab["head"].startswith("Yield / von Mises ratio"), lab)
    vz3["sf_info_only"] = False
    check("F3: with criteria the title stays", pics.labels(vz3, "sf")["head"].startswith("Safety factor"))
except ImportError as x:
    print(f"pics: skipped on this host ({x})")

print("FAILS:", len(FAIL)); sys.exit(1 if FAIL else 0)
