"""A mesh too coarse to bend like the part says so (trust.py: too_stiff), and the refined level puts its elements where the energy is held wrongly.
The movement of a cantilever plate against the closed form. Run from the app folder: pixi run python tests/test_movement.py"""
import json, os, shutil, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok

HERE = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="movement-test-")); PARTS = TMP / "parts"; PARTS.mkdir()
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), ENGINE_LOCK=str(TMP / "engine.lock")); os.environ.pop("ENGINE_LOCK_HELD", None)
for k in ("RATCHET_PREVIEW_NODES", "RATCHET_PREVIEW_MM", "RATCHET_PREVIEW_REFINE"): os.environ.pop(k, None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import live, trust



def run(n, L, b, t, F):
    pd = PARTS / n
    for d in ("cad", "inputs", ".mcp"): (pd / d).mkdir(parents=True)
    (pd / "brief.json").write_text(json.dumps({"part": n, "title": n, "objective": "analysis"})); (pd / "cad/params.json").write_text("{}")
    (pd / "cad/part.py").write_text(f"from build123d import *\npart = Box({L}, {b}, {t}, align=(Align.MIN,) * 3)\n")
    (pd / "setup.json").write_text(json.dumps({"analysis": "static", "material": {"name": "test steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 5}, "regions": {"X0": {"plane": {"axis": "x", "at": 0}}, "END": {"plane": {"axis": "x", "at": L}}},
        "bcs": [{"region": "X0", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "END", "vector": [0, 0, -F]}], "probes": {"u": {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}, "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.2}}))
    r = live.request({"part": str(pd), "viz": False, "refine": True}); beam = 4 * F * L ** 3 / (200000 * b * t ** 3)  # a wide plate moves between 1 - nu^2 and 1 times this
    out = [(x["nodes"], round(x["probes"]["u"] / beam, 3), x["stiff_pct"], x["too_stiff"]) for x in (r["level"], r.get("refined")) if x]; print("    ", n, "(nodes, movement over the beam's, stiff_pct, too_stiff):", out, r["error"] or ""); return out


p = run("thin-plate", 300, 200, 0.5, 1); b = run("block", 100, 20, 20, 1000)
ok("a thin plate on the quick mesh moves too little, and the level says so", p[0][1] < 0.98 * p[1][1] and p[0][3], p); ok("the refined level is closer", 0.91 < p[1][1] < 1.02, p)
ok("a block bends as it should, and nothing is said", all(0.98 < x[1] < 1.08 and not x[3] for x in b), b)
live.stop(); shutil.rmtree(TMP, ignore_errors=True)
print("\nall passed" if not FAIL else f"\n{len(FAIL)} FAILED: " + "; ".join(FAIL)); sys.exit(bool(FAIL))
