"""Checks fdm.py. Closed form on synthetic tensors (no engine), then one native engine run on a tension bar.
Bar 100x20x10 along x, 3000 N tension: s = 15 MPa, Z = 30 -> build along x n = 2.0, along y and z the cap, away from the ends.
Usage: python tests/test_fdm.py"""
import json, os, shutil, sys, tempfile
import numpy as np
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, APP)
import fdm
import testkit

Z, S = 30.0, 30 / 3 ** 0.5
def ni(t, n): return [float(v[0]) for v in fdm.criterion(np.array([[t]], float), np.array(n, float) / np.linalg.norm(n), Z, S)]
s = 20.0; uni = [s, 0, 0, 0, 0, 0]
assert abs(ni(uni, [1, 0, 0])[0] - Z / s) < 1e-9                      # tension across layers: n = Z/s
assert ni(uni, [0, 0, 1])[0] == 100.0                                 # build z: no traction
n, sn, tau = ni(uni, [1, 0, 1]); assert abs(sn - s / 2) < 1e-9 and abs(tau - s / 2) < 1e-9  # 45 degrees: sn = tau = s/2
assert abs(n - 1 / np.hypot(s / 2 / Z, s / 2 / S)) < 1e-9
assert ni([-s, 0, 0, 0, 0, 0], [1, 0, 0])[0] == 100.0                 # compression across layers: cap
assert abs(ni([0, 0, 0, 0, 0, 10], [1, 0, 0])[0] - S / 10) < 1e-9     # pure shear (zx) on the layer plane: n = S/tau
w = fdm.criterion(np.array([[uni], [[3 * s, 0, 0, 0, 0, 0]]], float).reshape(2, 1, 6), np.array([1., 0, 0]), Z, S)[0]; assert abs(w[0] - Z / (3 * s)) < 1e-9  # worst step wins
for bad in ({"build_dir": [0, 0, 0], "z_strength_MPa": 30}, {"z_strength_MPa": -1}, {},
            {"z_strength_MPa": 30, "shear_strength_MPa": "abc"}, {"z_strength_MPa": 30, "sf_required": "high"}, {"z_strength_MPa": [30]}, {"build_dir": [{"a": 1}, 0, 0], "z_strength_MPa": 30}):  # r-ship: non-numeric values are ValueError (engine exit 5), not TypeError
    try: fdm.params({"fdm": bad, "material": {}}); raise SystemExit(f"no ValueError for {bad}")
    except ValueError: pass
assert abs(fdm.params({"fdm": {"z_strength_MPa": 30}, "material": {}})[2] - S) < 1e-9
print("closed form OK")

SETUP = {"analysis": "static", "material": {"name": "PLA-print"}, "mesh": {"size_mm": 3, "refine": 1.5, "curvature_pts": 0},
         "regions": {"ROOT": {"plane": {"axis": "x", "at": 0}}, "TIP": {"plane": {"axis": "x", "at": 100}},
                     "ENDA": {"box": {"x": [0, 30]}}, "ENDB": {"box": {"x": [70, 100]}}},
         "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [3000, 0, 0]}],
         "probes": {"tip_ux": {"region": "TIP", "field": "U", "comp": "ux", "reduce": "mean"}, "vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}},
         "convergence": {"probes": ["tip_ux"], "tol_pct": 5}, "checks": [],
         "criteria": {"stress_probe": "vm_max", "sf_required": 1.0, "exclude": ["ENDA", "ENDB"]},
         "fdm": {"build_dir": [1, 0, 0], "z_strength_MPa": 30, "sf_required": 1.5}}
tmp = tempfile.mkdtemp(prefix="fdm-")
try:
    p = os.path.join(tmp, "bar"); os.makedirs(os.path.join(p, "cad"))
    shutil.copy(os.path.join(APP, "parts", "cantilever-01", "cad", "part.py"), os.path.join(p, "cad", "part.py"))
    shutil.copy(os.path.join(APP, "parts", "cantilever-01", "brief.json"), p)
    json.dump(SETUP, open(os.path.join(p, "setup.json"), "w"))
    r = testkit.run("engine.py", p)
    assert r.returncode == 0, (r.returncode, r.stdout[-600:], r.stderr[-600:])
    f = json.load(open(os.path.join(p, "results.json")))["fdm"]
    print({k: f[k] for k in ("n_min", "required", "pass", "by_axis", "sn_MPa", "tau_MPa")})
    assert abs(f["n_min"] - 2.0) < 0.1 and f["pass"] and abs(f["by_axis"]["x"] - 2.0) < 0.1, f   # within 5% of Z / (F/A)
    assert f["by_axis"]["y"] > 50 and f["by_axis"]["z"] > 50 and f["z_strength_MPa"] == 30 and "Layer strength" in open(os.path.join(p, "report.md")).read()
    print("engine OK")
finally: shutil.rmtree(tmp, ignore_errors=True)
