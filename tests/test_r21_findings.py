"""Regression checks for the round-21 e2e findings (pictures, MCP, DFM). Run natively with pixi: pixi run python tests/test_r21_findings.py (pics needs matplotlib).
F3 the SF / stress pictures circle the governing node and say when it is on the far side; F5 export_part names the deliverable .zip,
not a per-file download the page does not have; F6 the CNC machinability note names the part's material."""
import os, sys, tempfile
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

# the machinability note follows the material (A36 is steel, not the generic 6061 line)
import dfm
check("F6: steel note for A36", dfm.machinability("A36").startswith("Machinability (A36): carbon and alloy steel"), dfm.machinability("A36"))
check("r22 F11: the note names the part's material", dfm.machinability("6061-T6 6061-T6", "6061-T6").startswith("Machinability (6061-T6): aluminium"), dfm.machinability("6061-T6 6061-T6", "6061-T6"))
check("F6: aluminium note for 6061-T6", "aluminium" in dfm.machinability("6061-T6"))
check("F6: stainless note", "stainless" in dfm.machinability("304 stainless steel"))
check("F6: unknown material says general", "general" in dfm.machinability(""))

# export_part points to the zip's export/ folder
msrc = open(os.path.join(HERE, "mcp_server.py"), encoding="utf-8").read()
check("F5: export_part names the deliverable zip", "deliverable .zip, folder export/" in msrc and "Download them from the console" not in msrc)

# a cube 0..10; the SF minimum on the underside (z=0) is circled and named hidden from the two top-down views
import numpy as np, pics
V = [0, 0, 0, 10, 0, 0, 10, 10, 0, 0, 10, 0, 0, 0, 10, 10, 0, 10, 10, 10, 10, 0, 10, 10]
T = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7]
ext = lambda v, n, xyz: {"value": v, "node": n, "xyz": list(xyz), "step": "static"}
f = {"sf": [1.3, 4, 4, 4, 4, 4, 4, 4], "mises": [190, 60, 60, 60, 60, 60, 60, 60]}
vz = {"tag": "fine", "vertices": V, "triangles": T, "face_ids": [1] * 12, "fields": f, "excluded": [], "step": "static",
      "extremes": {"sf": {"min": ext(1.275, 6053, (5, 5, 0)), "max": ext(4.0, 2, (10, 10, 10))},
                   "mises": {"max": ext(196.1, 6053, (5, 5, 0)), "min": ext(60.0, 2, (10, 10, 10))}}}
pk = pics.governing_mark(vz, "sf", np.asarray(f["sf"], float))
check("F3: SF picture marks the min node", pk is not None and "6053" in pk["word"] and list(pk["xyz"]) == [5, 5, 0], pk)
sh = pics.shared(vz)
po, basis = sh["views"][0][3], sh["views"][0][5]
Va = np.asarray(V, float).reshape(-1, 3); Ta = np.asarray(T, int).reshape(-1, 3)
check("F3: underside point is hidden from above", pics._hidden(Va, Ta, po, basis, np.array([5.0, 5, 0])))
check("F3: top point is visible", not pics._hidden(Va, Ta, po, basis, np.array([5.0, 5, 10])))
import matplotlib.pyplot as plt
titles, real = [], plt.close
pics.plt.close = lambda fig: titles.append(fig.texts[-1].get_text())   # W4: the circled-spot note is the caption under the picture; the title is one short line
try:
    out = tempfile.mkdtemp(prefix="r21-")
    pics.render(vz, "sf", os.path.join(out, "sf.png"), sh)
finally:
    pics.plt.close = real
check("F3: title says the min is circled and on the far side (or, since r26 F9, the other view it is seen in)", "Min circled" in titles[0] and ("far side" in titles[0] or "seen in the view from" in titles[0]), titles)
capped = {**vz, "extremes": {**vz["extremes"], "sf": {"min": ext(10.0, 1, (0, 0, 0)), "max": ext(10.0, 2, (1, 1, 1))}}}
cpk = pics.governing_mark({**capped, "extremes": {**vz["extremes"], "sf": {"min": ext(28.79, 52719, (0, 0, 0)), "max": ext(40.0, 2, (1, 1, 1))}}}, "sf", np.full(8, 10.0))
check("r22 F12: capped SF (10 or more everywhere) still circles and names the real min", cpk is not None and "52719" in cpk["word"] and "28.79" in cpk["word"], cpk)

print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
