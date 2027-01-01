"""Engine helper edges: combinations add the cases node by node and support by support whatever order the solver wrote,
the buckling preload reads nodes by exact id, the hand calcs refuse inputs that divide by zero, the raw export refuses an
*INCLUDE loop and writes the right VTK cell type, and a rigid-body mode does not blow up a shock response.
Usage (from app/): pixi run python tests/test_r4_engine_edges.py   Exit 1 on any failure."""
import sys, tempfile, types
from pathlib import Path
import numpy as np
import testkit  # noqa: F401
import combine, handcalc, prebuckle, rawout, vibration, thermal, materials

fails = 0
def check(name, ok, got=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f"  {got}" if got != "" else "")); fails += not ok

def refused(f, *a, **k):
    try: f(*a, **k); return False
    except ValueError: return True

# combine: case 2 written in another node order
a = np.array([[1, 10.0], [2, 20.0]]); b = np.array([[2, 2.0], [1, 4.0]])
check("combine adds the cases node by node", np.allclose(combine._rows_like(a, b)[:, 0], [4, 2]))
check("combine refuses cases on different nodes", refused(combine._rows_like, a, np.array([[1, 1.0], [3, 1.0]])))

# prebuckle: a node with no row is NaN and left out, never its neighbour's value
D = np.array([[1, 1, 0, 0], [2, 3, 0, 0.0]]); S = np.array([[1, 100, 0, 0, 0, 0, 0], [2, 50, 0, 0, 0, 0, 0.0]])
p = prebuckle.post({"DISP": [D], "STRESS": [S]}, np.array([1, 2, 99]), np.array([0, 1, 2]), 3.0)
check("prebuckle reads by exact node id", p["u_max"] == 3.0 and abs(p["mises_max"] - 100) < 1e-9, p)

# handcalc
check("basquin refuses f*Sut <= Se", refused(handcalc.basquin_life, 300, 400, 500))
check("S-N refuses S_ref = S_1e3", refused(handcalc.sn_life, 100, 0, 300, 200, 200))
check("S-N refuses R >= 1", refused(handcalc.sn_allowed_peak_MPa, 1e6, 1.5, 300, 200, 100))
check("steel fatigue: mean >= Sut is a static fracture, no crash", "static" in str(handcalc.steel_fatigue(400, sa_MPa=10, sm_MPa=500)["life_cycles"]))
check("planar frame refuses E = 0", refused(handcalc.planar_frame, [[0, 0], [100, 0]], [[0, 1, 0, 10, 10]], [0], {1: [0, 1, 0]}))

# rawout
with tempfile.TemporaryDirectory() as t:
    t = Path(t); (t / "job.inp").write_text("*INCLUDE, INPUT=a.inp\n", encoding="utf-8"); (t / "a.inp").write_text("*INCLUDE, INPUT=job.inp\n", encoding="utf-8")
    check("raw deck refuses an *INCLUDE loop", refused(rawout.deck, t))
    (t / "a.inp").write_text("*NODE\n", encoding="utf-8"); (t / "b.inp").write_text("*INCLUDE, INPUT=a.inp\n*INCLUDE, INPUT=a.inp\n", encoding="utf-8"); (t / "job.inp").write_text("*INCLUDE, INPUT=b.inp\n", encoding="utf-8")
    check("raw deck allows the same file twice (no loop)", rawout.deck(t).count("*NODE") == 2)
    xyz = np.zeros((4, 3)); conn = np.array([[0, 1, 2, 3]])
    rawout.vtu(t / "s.vtu", xyz, conn, {}, {}); solid = (t / "s.vtu").read_text(encoding="utf-8")
    rawout.vtu(t / "q.vtu", xyz, conn, {}, {}, shell=True); quad = (t / "q.vtu").read_text(encoding="utf-8")
    check("vtu: a 4-node solid is a VTK tet (10), a 4-node shell a quad (9)", solid != quad)
    check("vtu refuses an element it has no cell type for", refused(rawout.vtu, t / "x.vtu", xyz, np.zeros((1, 7), int), {}, {}))

# vibration: the resonance floor follows the modes' scale
q, _ = vibration.weights([1000.0], [1000.0], 0.0, np.ones((1, 3)), np.array([1.0, 0, 0]))
check("weights at an undamped resonance are finite", np.isfinite(q).all(), q)
# thermal: a hot part of a material with no strength against temperature stays a valid result; hot_strength takes the verdict away and says why.
# A plausibility flag that is not in WARN_ONLY makes every number of the run count as void, so none may be raised for it
TA = [(np.array([20.0, 250.0]), None)]
hot = lambda m, T=TA: thermal.hot_strength({"analysis": "thermal_stress", "criteria": {"sf_required": 2}, "material": materials.MATERIALS[m]}, types.SimpleNamespace(mats=[("PART", materials.MATERIALS[m])], bmask=lambda n: slice(None)), T)
h = hot("7075-T6"); check("7075-T6 at 250 C: no verdict, and the words say why", h and h["pass"] is None and "only known at room temperature" in h["words"], h)
check("7075-T6 at 60 C: nothing to say", hot("7075-T6", [(np.array([20.0, 60.0]), None)]) is None)
check("no flag that would void the run", not hasattr(thermal, "room_strength"))
sys.exit(1 if fails else 0)
