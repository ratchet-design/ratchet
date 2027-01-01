"""criteria.stress_probe must be the highest von Mises stress. A signed or averaged stress is refused by contract.check_setup and by the engine's own check,
and a judged stress below zero is never a Pass. Brittle and fibre materials keep the rule and the sentence of strength.py.
Usage (from app/): pixi run python tests/test_r4_stress_probe.py   Exit 1 on any failure."""
import ast, json, os, subprocess, sys, tempfile
import testkit
from testkit import FAIL, shown as check
import contract, materials


SAY = 'criteria.stress_probe \'vm\' must be the highest von Mises stress: {"field": "S", "comp": "mises", "reduce": "max"}. Other stresses can stay as probes, they are only shown.'
PART = "from build123d import Align, Box\npart = Box(10, 10, 40, align=(Align.CENTER, Align.CENTER, Align.MIN))\n"
STEEL = {"name": "test steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}
IRON = {"name": "test iron", "E_MPa": 110000, "nu": 0.25, "brittle": True, "Sut_MPa": 250, "Suc_MPa": 840, "density_t_mm3": 7.2e-9}
PLY = materials.fill("carbon-epoxy-AS4-8552")
pl = lambda v: {"plane": {"axis": "z", "at": v}}


def setup(comp="mises", reduce="max", field="S", material=STEEL):  # a bar pushed with 50 kN = 500 MPa
    return {"analysis": "static", "material": material, "mesh": {"size_mm": 5}, "regions": {"BOT": pl(0), "TOP": pl(40), "ALL": {"box": {"z": [-1, 41]}}}, "bcs": [{"region": "BOT", "dofs": [1, 2, 3]}],
            "loads": [{"type": "force", "region": "TOP", "vector": [0, 0, -50000]}], "probes": {"vm": {"region": "ALL", "field": field, "comp": comp, "reduce": reduce}}, "convergence": {"probes": ["vm"], "tol_pct": 50}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}}


def engine(pd, *mode, su=None, off="pass"):  # engine.py with one check switched off first, so that the one behind it is seen
    code = f"import runpy, sys; sys.path.insert(0, {str(testkit.APP)!r}); import contract, strength; {off}; sys.argv = {['engine.py', str(pd), *mode]!r}; runpy.run_path({str(testkit.APP / 'engine.py')!r}, run_name='__main__')"
    return subprocess.run([testkit.PY, "-c", code], cwd=testkit.APP, input=json.dumps(su) if su else None, capture_output=True, text=True, encoding="utf-8")


def both(name, su, want, no=None):  # want: a text both checks say, or None when both accept the setup
    own = "contract.check_setup = lambda S: []"
    c = contract.check_setup(su)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as pd: runs = [("engine check", engine(pd, "check", su=su))] + ([("engine check alone", engine(pd, "check", su=su, off=own))] if no is None else [])
    if want is None: check(f"{name}: contract accepts", c == [], c)
    else: check(f"{name}: contract refuses", (sum(want in x for x in c) == 1 and len(c) == 1) and not (no and any(no in x for x in c)), c)
    for w, r in runs:
        t = r.stdout + r.stderr
        if want is None: check(f"{name}: {w} accepts", r.returncode == 0 and "OK" in r.stdout, t[-400:])
        else: check(f"{name}: {w} refuses once", r.returncode == 5 and t.count(want) == 1 and not (no and no in t), t[-400:])


def verdict(v, y=350.0, need=1.5):  # the lines of engine.py that make the safety factor and the verdict, run with this judged stress
    src = open(testkit.APP / "engine.py", encoding="utf-8").read()
    line = next(x for x in src.splitlines() if x.strip().startswith('v = fi["stress"]; y = fi.get("yield_MPa"')); sf = next(x for x in src.splitlines() if x.strip().startswith('sf = {"value": s, "required"'))
    d = ast.parse(sf.strip()).body[0].value; e = next(b for a, b in zip(d.keys, d.values) if a is not None and a.value == "pass")
    n = {"fi": {"stress": v, "yield_MPa": y}, "SU": {"material": {}}, "strength": __import__("strength"), "cr": {"sf_required": need}}
    exec(line.strip(), n); return n["s"], eval(compile(ast.Expression(e), "engine.py", "eval"), n)


for comp, red in (("s3", "min"), ("sxx", "min"), ("s1", "max"), ("mises", "min"), ("mises", "mean")): both(f"{comp}+{red}", setup(comp, red), SAY)
both("U uz+max", setup("uz", "max", "U"), SAY)
for red in ("max", "maxabs"): both(f"mises+{red}", setup(reduce=red), None)
both("brittle s1+max", setup("s1", material=IRON), None)
both("fibre s1+max", setup("s1", material=PLY), None)
both("brittle mean", setup(reduce="mean", material=IRON), "for a brittle material it says only where to look", "must be the highest von Mises stress")
both("fibre mean", setup(reduce="mean", material=PLY), "for a fibre material it says only where to look", "must be the highest von Mises stress")

check("verdict at -500 MPa is no Pass", verdict(-500.0) == (None, False), verdict(-500.0))
check("verdict at 0 MPa: a part without stress passes", verdict(0.0) == (None, True), verdict(0.0))
check("verdict at 100 MPa passes", verdict(100.0) == (3.5, True), verdict(100.0))
check("verdict at 350 MPa fails", verdict(350.0) == (1.0, False), verdict(350.0))
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as pd:  # a whole run with the new refusal switched off
    os.makedirs(os.path.join(pd, "cad")); open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8").write(PART); json.dump(setup("s3", "min"), open(os.path.join(pd, "setup.json"), "w", encoding="utf-8"))
    r = engine(pd, off="strength.probe_problem = lambda *a: None"); p = os.path.join(pd, "results.json"); sf = (json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}).get("sf") or {}
    check("a solved bar judged at its lowest s3 is no Pass", sf.get("stress_MPa", 0) < -400 and sf.get("pass") is False, {k: sf.get(k) for k in ("value", "pass", "stress_MPa")} if sf else (r.stdout + r.stderr)[-800:])
sys.exit(1 if FAIL else 0)
