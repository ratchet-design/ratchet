"""Regression checks for the round-18 e2e findings (engine and MCP side). Run natively with pixi: pixi run python tests/test_r18_findings.py.
F2 calls record.model_lines on a cyl bc; F4 checks the equilibrium rows name the reference of each residual %."""
import json, os, re, sys
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()
msrc = open(os.path.join(HERE, "mcp_server.py"), encoding="utf-8").read()

# a cyl bc reads radial / tangential / axial with its axis, never global x, z
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import record
o = " ".join(record.model_lines({"material": {"name": "6061", "E_MPa": 69000, "nu": 0.33, "yield_MPa": 276},
                                "bcs": [{"region": "PIVOT", "dofs": [1, 3], "cyl": {"axis": "x", "center": [4, 20, 20]}}, {"region": "FIX", "dofs": [1, 2, 3]}]}))
check("F2 cyl bc in words", "Held radially, along the axis (axis X through 4, 20, 20 mm) on PIVOT" in o and "Fixed on FIX" in o and "Held in X" not in o, o)

# each residual % names its reference (|F|, |M| or F x model size), in the report table and in job_results
check("F4 engine stores the references", '"force_residual_ref"' in src and '"moment_residual_ref"' in src and "x model size" in src)
check("F4 report table prints them", all(f"pc(e{g % 'pct'}, e.get('{k}_residual_ref'))" in open(record.__file__, encoding="utf-8").read() for k, g in (("force", "['force_residual_%s']"), ("moment", ".get('moment_residual_%s')"))))
check("F4 job_results prints them", "e.get('moment_residual_ref')" in msrc)

print("FAILED" if FAIL else "ALL PASS"); sys.exit(1 if FAIL else 0)
