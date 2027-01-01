"""An explicit 0 for fdm z_strength_MPa or shear_strength_MPa is refused (ValueError), never replaced by the material value or Z/sqrt(3).
Usage (from app/): pixi run python tests/test_r4_fdm_zero.py   Exit 1 on any failure."""
import sys
import testkit  # noqa: F401
import fdm

fails = 0
def refused(name, setup):
    global fails
    try: fdm.params(setup); ok = False; got = "accepted"
    except ValueError as e: ok = True; got = str(e)
    print(("PASS " if ok else "FAIL ") + name + "  " + got); fails += not ok

mat = {"z_strength_MPa": 30.0}
for zero in (0, 0.0):
    refused(f"z_strength_MPa={zero!r} with a material Z", {"fdm": {"z_strength_MPa": zero}, "material": mat})
    refused(f"shear_strength_MPa={zero!r}", {"fdm": {"z_strength_MPa": 30.0, "shear_strength_MPa": zero}, "material": mat})
    refused(f"shear_strength_MPa={zero!r} with the material Z", {"fdm": {"shear_strength_MPa": zero}, "material": mat})
n, z, s, req = fdm.params({"fdm": {}, "material": mat})
ok = z == 30.0 and abs(s - 30.0 / 3 ** 0.5) < 1e-12; print(("PASS " if ok else "FAIL ") + f"no value given: material Z and Z/sqrt(3)  {z} {s}"); fails += not ok
sys.exit(1 if fails else 0)
