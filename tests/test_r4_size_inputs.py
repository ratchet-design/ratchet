"""size.py refuses an optimize block it cannot run, before any engine run: a bound that is a bool or not finite, a limit setup outside the part
folder, a limit that is no number, a run count that is no whole number in range. Usage (from app/): pixi run python tests/test_r4_size_inputs.py"""
import json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []
def check(name, ok, got=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{got}]" if not ok else ""))
    if not ok: fails.append(name)

def run(opt):
    P = tempfile.mkdtemp(); json.dump({"analysis": "static", "probes": {"u": {"field": "U"}}, "criteria": {"sf_required": 1.5, "stress_probe": "s"}, "optimize": opt}, open(os.path.join(P, "setup.json"), "w"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "size.py"), P], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout + r.stderr

OK = {"t": [2.0, 8.0]}
for name, opt, word in [
    ("a bound that is a bool", {"params": {"t": [True, 8.0]}}, "finite numbers"),
    ("a bound that is NaN", {"params": {"t": [float("nan"), 8.0]}}, "finite numbers"),
    ("a limit setup outside the part", {"params": OK, "limits": [{"setup": "../other.json", "probe": "u", "max": 1}]}, "in the part folder"),
    ("a limit that is no number", {"params": OK, "limits": [{"probe": "u", "max": "1"}]}, "finite numbers"),
    ("limits that are no list", {"params": OK, "limits": {"probe": "u"}}, "must be a list"),
    ("runs 2.5", {"params": OK, "runs": 2.5}, "runs must be"),
    ("runs 0", {"params": OK, "runs": 0}, "runs must be"),
    ("confirm -1", {"params": OK, "confirm": -1}, "confirm must be"),
    ("runs 10**9", {"params": OK, "runs": 10 ** 9}, "runs must be"),
]:
    rc, out = run(opt)
    check(f"{name}: exit 5 with its reason", rc == 5 and word in out, (rc, out.strip()[-300:]))
sys.exit(1 if fails else 0)
