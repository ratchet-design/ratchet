"""fatigue.py edges: the mean stress does not jump as the midpoint passes pure shear, is never below the old "0 when
compressive" rule, and a node with no stress gives a finite n in the spot rows (JSON has no Infinity).
Usage (from app/): pixi run python tests/test_r4_fatigue_edges.py   Exit 1 on any failure."""
import json, sys
import numpy as np
import testkit  # noqa: F401
import fatigue
from viz import mises

fails = 0
def check(name, ok, got=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f"  {got}" if got != "" else "")); fails += not ok

def sm_of(a, b):
    t = np.array([[[a[0], a[1], 0, 0, 0, 0]], [[b[0], b[1], 0, 0, 0, 0]]], float)
    return float(fatigue.criterion(t, 200.0, 400.0)[2][0])
lo, hi = sm_of((100, -101), (150, -151)), sm_of((100, -99), (150, -149))
check("sm is continuous across pure shear (no jump to 0)", abs(lo - hi) < 0.02 * hi, (lo, hi))
check("uniaxial tension: sm = von Mises of the midpoint", abs(sm_of((100, 0), (200, 0)) - 150) < 1e-6)
check("uniaxial compression: sm = 0", sm_of((-100, 0), (-200, 0)) == 0.0)
check("pure shear counts as tension", abs(sm_of((100, -100), (150, -150)) - float(mises(np.array([125, -125, 0, 0, 0, 0.0])))) < 1e-6)
t = np.zeros((2, 3, 6)); t[1, 0, 0] = 100
n, sa, sm = fatigue.criterion(t, 200.0, 400.0)
check("a node with no stress has n = inf in the criterion", np.isinf(n[1]))
src = open(fatigue.__file__, encoding="utf-8").read()
check("the spot rows use the capped n", '"n": round(float(n_cap[i]), 4)' in src)
check("run() passes setup to load_stress_steps", "preloaded=preloaded, setup=setup)" in src)
json.dumps({"n": round(float(np.minimum(n, fatigue.CAP)[1]), 4)}, allow_nan=False)
sys.exit(1 if fails else 0)
