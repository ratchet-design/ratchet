"""Regression checks for the round-17 e2e findings (engine and MCP side). Run natively with pixi: pixi run python tests/test_r17_findings.py (engine check mode
imports build123d/gmsh). F1 runs engine.py in check mode on a setup from stdin; F9 calls record.model_lines; F2/F4/F5 check the shared code path."""
import json, os, re, subprocess, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "console"))
src = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()


def engine_check(setup):
    d = tempfile.mkdtemp()
    p = subprocess.run([sys.executable, os.path.join(HERE, "engine.py"), d, "check"], input=json.dumps(setup), capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout + p.stderr


base = {"material": {"name": "a", "E_MPa": 70000, "nu": 0.33, "yield_MPa": 276}, "mesh": {"size_mm": 3},
        "regions": {"PUSH": {"faces": [2]}, "PIVOT": {"faces": [6]}}, "bcs": [{"region": "PIVOT", "dofs": [1, 2, 3]}],
        "probes": {"vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}}

# a force load with "force" and no "vector" names the load and what it needs, not "KeyError 'vector'"
rc, out = engine_check({**base, "loads": [{"type": "force", "region": "PUSH", "force": -5000}]})
check("F1 missing vector names the load", rc == 5 and 'loads[0] (force on "PUSH"): unknown key "force"; a force load takes' in out and "vector" in out and "KeyError" not in out, out)  # the one-table wording names the allowed keys
rc, out = engine_check({**base, "loads": [{"type": "pressure", "region": "PUSH"}]})
check("F1 missing p_MPa names the load", rc == 5 and 'loads[0] (pressure on "PUSH"): needs "p_MPa"' in out and "KeyError" not in out, out)
rc, out = engine_check({**base, "loads": [{"type": "force", "region": "PUSH", "vector": [0, 0, -5000]}]})
check("F1 a good force load still passes the check", "vector" not in out and "KeyError" not in out, out)

# a self-balanced load (net force ~1e-12 N) is judged against its gross force, not the round-off net (pressure and centrifugal pass it to ea)
check("F2 gross load scale", "if sf_ < 1e-3 * gF_: sf_ = gF_" in src and 'abs(p_) * float(np.linalg.norm(Fc, axis=1).sum()))' in src and "ea(st, Fc_, np.zeros(3), Mc_, g_c)" in src)

# no convergence probes reads "not checked", never "Converged" / "mesh converged: True"
# the engine sets mesh_note (test_engine checks it); the console only relays it: a PASS with that note reads "mesh not checked" in the verdict line
import server as CS
_pd17 = Path(tempfile.mkdtemp(prefix="r17-")); _shown17 = CS.shown_results
CS.shown_results = lambda pd: {"pass": True, "sf": {"value": 3.0, "pass": True}, "sf_required": 1.5, "mesh_note": "mesh not checked (no convergence probes)"}
try: vl17 = CS.verdict_line(_pd17)
finally: CS.shown_results = _shown17
check("F4 list_parts verdict", "mesh not checked (no convergence probes)" in vl17, vl17)

# the report's model lines name a face region as "Face 6", not raw JSON
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import record
o = " ".join(record.model_lines({"material": {"name": "6061", "E_MPa": 69000, "nu": 0.33, "yield_MPa": 276}, "bcs": [{"region": {"faces": [6]}, "dofs": [1, 2, 3]}],
                                "loads": [{"type": "distributed", "region": {"faces": [2]}, "vector": [0, 0, -1000]}]}))
check("F9 plain face words", "Supports: S1 Fixed on face 6." in o and "Loads: L1 Spread force 1,000 N, -Z on face 2." in o and '{"faces"' not in o, o)

print("FAILED" if FAIL else "ALL PASS"); sys.exit(1 if FAIL else 0)
