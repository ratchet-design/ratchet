"""Mesh quality and thin-wall checks (engine.tet_quality, dfm_thinnest, mesh_quality). Run from the repository folder: pixi run python tests/test_mesh_quality.py
Hand-worked cases: a regular tet scores 1, a flat tet 0, an inverted one -1, the unit corner tet sqrt(2)/1.5**1.5 = 0.7698.
A level with 1.2 mm of DFM-measured wall at 0.5 mm elements has 2.4 elements through it: under 3, so it is flagged (thin_wall True).
"""
import ast, json, math, os, sys, tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
SRC = (HERE / "engine.py").read_text(encoding="utf-8")
TREE = ast.parse(SRC)
ns = {"np": np, "json": json, "os": os, "QUAL": {}, "path": lambda *a: os.path.join(TMP, *a)}
TMP = tempfile.mkdtemp()
for node in TREE.body:  # exec the real definitions from engine.py (same extraction as test_audit2_engine.py)
    if isinstance(node, ast.FunctionDef) and node.name in ("tet_quality", "dfm_thinnest", "mesh_quality"):
        exec(compile(ast.Module(body=[node], type_ignores=[]), "engine.py", "exec"), ns)
tet_quality, dfm_thinnest, mesh_quality = ns["tet_quality"], ns["dfm_thinnest"], ns["mesh_quality"]

fails, RESULTS = [], [0]
def check(name, ok):
    RESULTS[0] += 1
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: fails.append(name)

def q_of(*pts):
    return float(tet_quality(np.array([pts], dtype=float))[0])

s3 = math.sqrt(3)
REG = [(0, 0, 0), (1, 0, 0), (0.5, s3 / 2, 0), (0.5, s3 / 6, math.sqrt(2 / 3))]
check("regular tet scores 1", abs(q_of(*REG) - 1) < 1e-9)
check("flat tet scores 0", abs(q_of((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0))) < 1e-12)
check("inverted tet (two vertices swapped) scores -1", abs(q_of(REG[1], REG[0], REG[2], REG[3]) + 1) < 1e-9)
check("degenerate tet scores 0, not nan", q_of(*[(0, 0, 0)] * 4) == 0.0)
check("unit corner tet scores sqrt(2)/1.5**1.5", abs(q_of((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)) - math.sqrt(2) / 1.5 ** 1.5) < 1e-9)
check("batch of elements keeps one value per element", tet_quality(np.array([REG, REG])).shape == (2,))

def write_dfm(obj):
    with open(os.path.join(TMP, "dfm.json"), "w", encoding="utf-8") as f: json.dump(obj, f)

check("no dfm.json: no thinnest wall", dfm_thinnest() is None)
write_dfm({"violations": [{"rule": "min_wall", "value": 0.7}, {"rule": "min_wall", "value": "x"}, {"rule": "hole", "value": 0.1}, {"rule": "min_wall", "value": 0.6, "where": {"point": [1, 2, 3]}}]})
w = dfm_thinnest()
check("thinnest min_wall violation is chosen (non-numeric and other rules ignored)", w is not None and w["value"] == 0.6 and w["where"]["point"] == [1, 2, 3])
write_dfm({"violations": []})
check("dfm.json with no min_wall violation: None", dfm_thinnest() is None)

ns["QUAL"]["fine"] = [np.array([1.0, 0.5]), np.array([0.25])]
ns["dfm_thinnest"] = lambda: {"value": 1.2}
mq = mesh_quality("fine", 0.5)
check("mesh_quality: element count, min and mean quality", mq["elements"] == 3 and mq["quality_min"] == 0.25 and mq["quality_mean"] == 0.583)
check("mesh_quality: 1.2 mm wall at 0.5 mm elements is 2.4 elements, thin_wall", mq["wall_mm"] == 1.2 and mq["wall_elements"] == 2.4 and mq["thin_wall"] is True)
ns["dfm_thinnest"] = lambda: {"value": 2.0}
mq2 = mesh_quality("fine", 0.5)
check("mesh_quality: 2.0 mm wall at 0.5 mm elements is 4 elements, not thin", mq2["wall_elements"] == 4.0 and mq2["thin_wall"] is False)
ns["dfm_thinnest"] = lambda: None
mq3 = mesh_quality("coarse", 1.0)
check("mesh_quality: no quality data and no DFM wall give no wall keys", mq3 == {"elements": 0, "quality_min": None, "quality_mean": None})

# a thin shaft on a block: gmsh leaves four elements around the shaft at this size, and the straightening of one inverted element puts an edge through its middle
import contextlib, re, time
sys.path.insert(0, str(HERE)); import arrays, gmsh, meshers, viz
def _die(c, st, m, note=None, end=None): raise RuntimeError(note or m)
said = []; E = {"np": np, "arrays": arrays, "os": os, "re": re, "meshers": meshers, "time": time, "viz": viz, "json": json, "die": _die, "NoMesh": SystemExit, "Crossing": SystemExit, "log": lambda s, m: said.append(m), "rlabel": str, "no_mesh": str, "tadd": lambda *a: None, "check_abort": lambda: None, "late_workers": lambda: None,
    "mesh_prog": lambda *a: None, "GLOCK": contextlib.nullcontext(), "WARM": {"cache": False}, "WORK": None, "THREADS": 1, "INV": {}, "BENT": {}, "QUAL": {}, "path": ns["path"], "tet_quality": tet_quality}
exec(re.search(r"^from connections import .*?\n(?=KINDS =)", SRC, re.S | re.M).group(0), E)
for node in TREE.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("load", "draw_circles", "on_faces", "meshgmsh", "cut_rounds", "meshwith"): exec(compile(ast.Module(body=[node], type_ignores=[]), "engine.py", "exec"), E)
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
o.fuse([(3, o.addBox(-20, -20, 0, 40, 40, 20))], [(3, o.addCylinder(0, 0, 20, 0, 0, 25, 2.5))]); o.synchronize(); stp = os.path.join(TMP, "shaft.step"); gmsh.write(stp); gmsh.finalize()
used, X, conn, fid, fn = E["meshwith"](None, stp, [], 5.0, 0, "fine")
P = [X[np.searchsorted(used, sorted(n))] for n in fn.values() if n]; low = min(np.hypot(p[:, 0], p[:, 1]).min() for p in P if np.ptp(p[:, 2]) > 24)  # the only face 25 mm high
check(f"a shaft of 2.5 mm radius keeps its section: every node of its round face is at 2 mm or more from the axis ({low:.2f})", low >= 2.0)
check("and the log names the place and the size that the second mesh has there", any("cut into it: meshing again with elements of 2.5" in m for m in said))
# the same mesh when the second one fails: the first is used, and the result carries a warning although under 1 % of the elements were straightened
E["INV"].clear(); one = E["meshwith"]; E["meshwith"] = lambda *a: _die(2, "mesh", "no mesh") if a[-1] else one(*a); E["NoMesh"] = RuntimeError; r = one(None, stp, [], 5.0, 0, "fine"); inv = E["INV"]["fine"]
exec(compile(ast.Module(body=[n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "plausibility"], type_ignores=[]), "engine.py", "exec"), E); note = E["plausibility"](100.0, inv=[1, 1000, *inv[2:]])
check("a second mesh that fails leaves the first one, and the result says that a round is cut", len(r[0]) > 0 and len(inv) > 2 and [n["code"] for n in note] == ["mesh_inverted"] and "cut off" in note[0]["msg"])

print(f"{RESULTS[0] - len(fails)} passed, {len(fails)} failed")
sys.exit(1 if fails else 0)
