"""Regression checks for the round-38 e2e findings. Run: python tests/test_r38_findings.py.
F4 the node-limit refusal on a part with no measured memory use calls the RAM size rough and says the finer sizes may run;
F3 a governing node on a curved face that sits a chord error behind a facet of its own face is not tagged hidden; a point behind another face still is."""
import os, sys
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

try:
    import numpy as np, pics
except ImportError as e:
    check("F3: numpy and pics import (no skip: run with pixi run python)", False, e); np = None
if np is not None:
    V = [0, 0, 0, 10, 0, 0, 10, 10, 0, 0, 10, 0, 0, 0, 10, 10, 0, 10, 10, 10, 10, 0, 10, 10]
    T = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7]
    fid = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]  # bottom, top, four sides
    vz = {"tag": "fine", "vertices": V, "triangles": T, "face_ids": fid, "fields": {"sf": [2.0] * 8}, "excluded": [], "step": "static", "extremes": {}}
    sh = pics.shared(vz)
    Va, Ta = np.asarray(V, float).reshape(-1, 3), np.asarray(T, int).reshape(-1, 3)
    po, basis = sh["views"][0][3], sh["views"][0][5]
    sag = np.array([5.0, 5, 9.95])  # a node on the (curved in reality) top face, 0.05 mm under its flat facets
    check("F3: chord error alone hides the point when face ids are not used", pics._hidden(Va, Ta, po, basis, sag))
    check("F3: a point a chord error behind its own face's facet is visible", not pics._hidden(Va, Ta, po, basis, sag, sh["fid"]))
    check("F3: the underside point is still hidden behind the top face", pics._hidden(Va, Ta, po, basis, np.array([5.0, 5, 0]), sh["fid"]))
    one = pics.shared({**vz, "face_ids": [1] * 12})
    check("F3: the far side of a single closed face stays hidden", pics._hidden(Va, Ta, one["views"][0][3], one["views"][0][5], np.array([5.0, 5, 0]), one["fid"]))

import json, math, re
src = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()
ns = {"os": os, "solvers": __import__("solvers"), "math": math, "json": json, "re": re, "path": lambda *a: os.path.join(HERE, "__no_such_dir__", *a)}
exec(src[src.index("def fit_size("):src.index("def cap_check(")], ns)
ns.update(mem_total=lambda: 10.4e9, NODES={"coarse": 1367211}, prev_fine=lambda: None)
os.environ["MAX_NODES"] = "500000"
sc, sr = ns["sizes"](0.8, 1.5)
cw = ns["capwhy"](0.8, 1.5)
check("F4: an unmeasured memory estimate is called rough and the node-limit size is not ruled out",
      sc and sr and sr > sc and "estimate is rough" in cw and f"a size from {sc:.1f} to {sr:.1f} mm may run too" in cw, (sc, sr, cw))
ns["prev_peak"] = lambda: 20e3
check("F4: with a measured run the note is left out", "estimate is rough" not in ns["capwhy"](0.8, 1.5), ns["capwhy"](0.8, 1.5))

print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
