"""Checks fatigue.py against the engine's own static stress on parts/plate-hole-fatigue-01 (native, like test_engine.py):
  1. push/pull (fully reversed): sa = vm(push), sm = 0, so n_min x max vm(push) = Sf
  2. push/zero (R = 0): sa = sm = vm/2, so n_min = 1/(vm/2/Sf + vm/2/Sut)
  3. -push/zero (compression only): sm = 0 at the hole, so n_min = Sf/(vm/2)
all within 0.5%, vm = max von Mises of the engine's push step over nodes outside criteria.exclude.
  4. three states of which the pair with the largest swing is not the worst one (the rule alone, by hand)
Also prints n_min against the Heywood hand value 300/242.2. Usage: python tests/test_fatigue.py"""
import json, os, shutil, subprocess, sys, tempfile
import testkit

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, APP)
SRC = os.path.join(APP, "parts", "plate-hole-fatigue-01")
VM = """  # runs as python -c <this> <part dir>: max von Mises of the push step over nodes outside criteria.exclude, from the engine's own job.frd
import json, sys, numpy as np
from viz import read_frd
st = read_frd(sys.argv[1] + '/fea/fine/job.frd')['STRESS'][0]
x, y, z, xy, yz, zx = st[:, 1:7].T
v = np.sqrt(0.5*((x-y)**2 + (y-z)**2 + (z-x)**2) + 3*(xy**2 + yz**2 + zx**2))
print(v[~np.isin(st[:, 0].astype(int), json.load(open(sys.argv[1] + '/fea/fine/excluded.json')))].max())
"""


def case(name, loads):  # loads = force x for each step; returns (results.json fatigue block, max vm of step 1 outside the exclusions)
    tmp = tempfile.mkdtemp(prefix="fatigue-")
    try:
        for f in ("brief.json", "setup.json", os.path.join("cad", "part.py")):
            os.makedirs(os.path.dirname(os.path.join(tmp, "p", f)), exist_ok=True); shutil.copy(os.path.join(SRC, f), os.path.join(tmp, "p", f))
        sp = os.path.join(tmp, "p", "setup.json"); s = json.load(open(sp))
        s["steps"] = [{"name": n, "loads": [{"type": "force", "region": "TIP", "vector": [v, 0, 0]}]} for n, v in zip(("push", "pull"), loads)]
        json.dump(s, open(sp, "w"))
        r = testkit.run("engine.py", os.path.join(tmp, "p"))
        assert os.path.exists(os.path.join(tmp, "p", "results.json")), r.stdout[-800:] + r.stderr[-400:]
        fat = json.load(open(os.path.join(tmp, "p", "results.json")))["fatigue"]
        fea = os.path.join(tmp, "p", "fea", "fine")
        q = subprocess.run([testkit.PY, "-c", VM, os.path.join(tmp, "p")], cwd=APP, capture_output=True, text=True)
        vm = float(q.stdout.strip().splitlines()[-1])  # raises if the helper failed
        fj = json.load(open(os.path.join(fea, "fatigue.json")))
        assert str(fat["node"]) in fj and abs(fj[str(fat["node"])] / fat["n_min"] - 1) < 1e-3, "fatigue.json disagrees with results.json"
        return fat, vm
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def near(name, got, want):
    err = 100 * (got / want - 1); ok = abs(err) <= 0.5
    print(f"{name}: n_min {got:.4f} vs {want:.4f} ({err:+.3f}%) {'PASS' if ok else 'FAIL'}")
    return ok


Sf, Sut = 300.0, 600.0
ok = True
fat, vm = case("reversed", (15000, -15000))
ok &= near("1 reversed", fat["n_min"], Sf / vm)
print(f"   critical node {fat['node']} at {fat['xyz']} mm, sa {fat['sa_MPa']} MPa, sm {fat['sm_MPa']} MPa, {len(fat['spots'])} spots, pass={fat['pass']}")
print(f"   Heywood hand value 300/242.2 = {Sf / 242.2:.3f}, FEA n_min {fat['n_min']:.3f} ({100 * (fat['n_min'] / (Sf / 242.2) - 1):+.1f}%)")
fat, vm = case("R0", (15000, 0))
ok &= near("2 R=0", fat["n_min"], 1 / (vm / 2 / Sf + vm / 2 / Sut))
fat, vm = case("compression", (-15000, 0))
ok &= near("3 compression", fat["n_min"], Sf / (vm / 2))
import numpy as np
import fatigue
# 0 and -200: sa 100, the largest swing, sm 0, n 2. 0 and +190: sa 95, sm 95, n 1.40. The worst is -200 along x and +190 along y:
# sa = mises(-200, -190) / 2 = 97.60; the midpoint (-100, 95) is just on the compressive side of pure shear, sm = 168.89 * (1 - 5 / 195) = 164.56, n 1.112
n, sa, sm = fatigue.criterion(np.array([[[0, 0, 0, 0, 0, 0]], [[-200, 0, 0, 0, 0, 0]], [[0, 190, 0, 0, 0, 0]]], float), 200.0, 400.0)
wa = (200**2 + 190**2 - 200 * 190) ** 0.5 / 2; wm = (100**2 + 95**2 + 100 * 95) ** 0.5 * (1 - 5 / 195)
ok &= near("4 the worst pair", float(n[0]), 1 / (wa / 200 + wm / 400)); ok &= abs(sa[0] - wa) < 1e-6 and abs(sm[0] - wm) < 1e-6
sys.exit(0 if ok else 1)
