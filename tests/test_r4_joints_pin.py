"""A bolt check on a pin connection (shear only, no axial force in the results) gives a shear factor, not a TypeError from C * P.
Usage (from app/): pixi run python tests/test_r4_joints_pin.py   Exit 1 on any failure."""
import sys
import testkit  # noqa: F401
from testkit import FAIL, shown as check
import joints


q = {"preload_N": 10000.0, "preload_min_N": 7500.0, "C": None, "C_sep": None, "proof_MPa": 600.0, "tensile_MPa": 800.0, "At_mm2": 58.0,
     "shear_N": 0.6 * 800.0 * 58.0, "threads": True, "mu": 0.2, "clamped": None}
try: n = joints.factors(q, 0.0, 1000.0, None); err = None
except TypeError as e: n, err = None, e
check("factors: pin (C None, P 0) has no TypeError", err is None, err or "")
if n is not None:
    check("factors: no bolt load factor without tension", n["bolt load"] is None, n)
    check("factors: tension and shear = shear strength / V", n["tension and shear"] is not None and abs(n["tension and shear"] - q["shear_N"] / 1000.0) < 1e-6 * q["shear_N"], n)
    check("factors: no separation without tension", n["separation"] is None, n)
    check("factors: slip = mu Fmin / V", n["slip"] is not None and abs(n["slip"] - 0.2 * 7500.0 / 1000.0) < 1e-9, n)

b = {"size": "M10", "class": "8.8", "connection": "pin1"}
SU = {"connections": [{"name": "pin1", "type": "pin"}], "material": {"E_MPa": 2e5}}
fi = {"connections": {"pin1": {"load": {"force": [600.0, 800.0, 0.0]}}}}
try: out = joints._bolt(b, SU, fi); err = None
except TypeError as e: out, err = None, e
check("_bolt: pin connection has no TypeError", err is None, err or "")
if out is not None:
    s = str(out); check("_bolt: the pin row carries the 1000 N shear", "1000" in s, s[:400])
sys.exit(1 if FAIL else 0)
