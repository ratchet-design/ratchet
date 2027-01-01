"""Regression checks for the round-31 e2e findings, engine side. Run: pixi run python tests/test_r31_findings.py
F5 criteria.exclude naming a region on a mating part is refused at submit (criteria cover the Part only, so it changed nothing)."""
import json, os, subprocess, sys
from testkit import FAIL, ok as check

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_mode(setup):  # engine.py <part> check: setup JSON on stdin, ERROR lines on stdout, no CAD or solve
    r = subprocess.run([sys.executable, os.path.join(APP, "engine.py"), os.path.join(APP, "parts", "conn-bolt-01"), "check"], input=json.dumps(setup), capture_output=True, text=True)
    return r.returncode, [l for l in r.stdout.splitlines() if l.startswith("ERROR: ")]


with open(os.path.join(APP, "parts", "conn-bolt-01", "setup.json")) as f: S = json.load(f)
S["criteria"] = {"stress_probe": "vm_max", "sf_required": 2, "exclude": ["NUT_SEAT", "HEAD_SEAT"]}
rc, errs = check_mode(S)
check("F5: criteria.exclude HEAD_SEAT (body UPPER) is refused, naming the mating part", rc == 5 and any("criteria.exclude HEAD_SEAT: it is on mating part UPPER" in e for e in errs), (rc, errs))
check("F5: NUT_SEAT (on the Part) is not refused", not any("NUT_SEAT" in e for e in errs), errs)
S["criteria"]["exclude"] = ["NUT_SEAT", {"plane": {"axis": "z", "at": 20}, "body": "*"}]
rc, errs = check_mode(S)
check("F5: Part-only and all-bodies regions pass", rc == 0 and not errs, (rc, errs))
sys.exit(1 if FAIL else 0)
