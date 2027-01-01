"""Buckling after a constant preload (prebuckle.py): a 10 x 10 x 290 mm cantilever column, E 210000 MPa, Euler load pi^2 E I / (4 L^2) = 5134 N.
The factor belongs to the live loads alone: 2000 N constant and 1000 N live give (5134 - 2000) / 1000, not 5134 / 3000.
Usage (from app/): pixi run python tests/test_prebuckle.py [solve | weight | spun | skipped | pairs | pressed | refused]   Exit 1 on any failure."""
import copy, json, os, shutil, sys, tempfile
import testkit
from testkit import FAIL, shown as check
import contract, materials, solvers  # noqa: E402


pl = lambda a, v: {"plane": {"axis": a, "at": v}}
force = lambda n: {"type": "force", "region": "TOP", "vector": [0, 0, -n]}
STEEL = {"name": "steel", "E_MPa": 210000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}
PART = "from build123d import Align, Box\npart = Box(10, 10, 290, align=(Align.CENTER, Align.CENTER, Align.MIN))\n"
BASE = {"analysis": "buckle", "material": STEEL, "mesh": {"size_mm": 5}, "regions": {"BOT": pl("z", 0), "TOP": pl("z", 290)}, "bcs": [{"region": "BOT", "dofs": [1, 2, 3]}],
        "loads": [force(1000)], "buckle": 3, "criteria": {"buckle_required": 1.5}}


def run(tmp, name, su, part=PART, env=None):
    pd = os.path.join(tmp, name); os.makedirs(os.path.join(pd, "cad"))
    open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8").write(part); json.dump(su, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8"))
    r = testkit.run("engine.py", pd, env=env); p = os.path.join(pd, "results.json")
    return r, json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}, pd


def solve():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for name, pre, want in (("plain", None, 5.134), ("pushed", 2000, 3.134), ("pulled", -2000, 7.134)):
            r, d, pd = run(tmp, name, {**BASE, **({"preload": {"loads": [force(pre)]}} if pre else {})})
            fi = (d.get("levels") or {}).get("fine") or {}; f = (fi.get("buckle") or {}).get("factor") or 0
            check(f"{name}: factor of the live load", r.returncode == 0 and abs(f / want - 1) < 0.01, f"{f} against {want}, exit {r.returncode}" + ("" if fi else (r.stdout + r.stderr)[-1500:]))
            if pre:
                check(f"{name}: preload result", fi.get("preload", {}).get("mises_max", 0) > 15, fi.get("preload"))
                v = open(os.path.join(pd, "viz", "fine.json"), encoding="utf-8").read(); check(f"{name}: the picture is the first mode, not the preload step", f"Mode 1 (bf {f:.4g})" in v, v[v.find('"steps"'):][:200])
                rep = open(os.path.join(pd, "report.md"), encoding="utf-8").read()
                check(f"{name}: the report says what the factor multiplies", "the preload stays constant" in rep, [q for q in rep.splitlines() if "preload" in q])
        r, d, _ = run(tmp, "over", {**BASE, "preload": {"loads": [force(6000)]}})
        check("a preload that buckles the part alone stops the run", r.returncode == 2 and "preload" in (r.stdout + r.stderr), (r.stdout + r.stderr).strip()[-400:])


def weight():
    """Its own weight pushes, 3363 N in all: with the sine shape of the plain column 0.2974 of it acts like a load at the top, so 1000 N less. Without the weight kept in the buckling step CalculiX crashes."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        r, d, _ = run(tmp, "weight", {**BASE, "preload": {"loads": [{"type": "gravity", "vector": [0, 0, -1.477e7]}]}})
        f = (((d.get("levels") or {}).get("fine") or {}).get("buckle") or {}).get("factor") or 0
        check("weight: the weight of the part lowers the factor", r.returncode == 0 and abs(f / 4.134 - 1) < 0.015, f"{f} against 4.134, exit {r.returncode}" + ("" if f else (r.stdout + r.stderr)[-1500:]))


def spun():
    """Spun about x through its foot: tension rho A w^2 (L^2 - z^2) / 2. With the sine shape of the plain column that adds 0.2320 rho A w^2 L^2 = 2000 N."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        r, d, _ = run(tmp, "spun", {**BASE, "preload": {"loads": [{"type": "centrifugal", "axis": [1, 0, 0], "omega_rad_s": 361.4}]}})
        f = (((d.get("levels") or {}).get("fine") or {}).get("buckle") or {}).get("factor") or 0
        check("spun: the pull of the rotation raises the factor", r.returncode == 0 and abs(f / 7.134 - 1) < 0.015, f"{f} against 7.134, exit {r.returncode}" + ("" if f else (r.stdout + r.stderr)[-1500:]))


def skipped():
    """CalculiX leaves out factors near the end of the list it is asked for: asked for one factor of this plate it gives the second one (11.2)."""
    for v, n, want in (([3, 5, 8], 2, [0, 1]), ([-770, -177, 8996], 2, [1, 2]), ([-9, -8, -7, 1.5, 30], 3, [1, 2, 3]), ([-3, -2, 1e-4, 50], 3, [1, 2, 3]), ([-3, -2], 1, [1]), ([], 2, [])): check(f"lowest {n} of {v}", solvers.lowest(v, n) == want, solvers.lowest(v, n))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        ref = os.path.join(testkit.APP, "tests", "reference", "buckle-plate-uniaxial"); pd = os.path.join(tmp, "plate"); shutil.copytree(ref, pd); p = os.path.join(pd, "setup.json")
        su = {**json.load(open(p, encoding="utf-8")), "buckle": 1, "criteria": {"buckle_required": 5}}; json.dump(su, open(p, "w", encoding="utf-8")); r = testkit.run("engine.py", pd)
        d = json.load(open(os.path.join(pd, "results.json"), encoding="utf-8")); fi = d["levels"]["fine"]; f = fi["buckle"]["factor"]
        check("one factor asked for is the lowest", r.returncode == 0 and abs(f / 7.2305 - 1) < 0.03, f"{f} against 7.2305, exit {r.returncode}")
        check("only the factors asked for are shown", [k for k in fi["probes"] if k.startswith("bf")] == ["bf1"], fi["probes"])
        v = json.load(open(os.path.join(pd, "viz", "fine.json"), encoding="utf-8")); s = json.dumps(v)
        check("the picture is that mode", f"(bf {f:.4g})" in s and "Mode 2" not in s, [s[i:i + 40] for i in range(len(s)) if s.startswith("Mode ", i)][:4])


def pairs():
    """A round tube has its factors in pairs. At CalculiX's own accuracy this one lost one of a pair (2.879 once, then 2.890 and 2.932, which do not exist). The true ones: accuracy 1e-8, 200 vectors, 30 factors."""
    want = [2.8654, 2.8661, 2.8790, 2.8791, 2.9115, 2.9132]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        x = lambda a: pl("x", a); su = {"analysis": "buckle", "buckle": 6, "material": {**STEEL, "E_MPa": 200000}, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 24}, "shell": {"faces": [4], "thickness_mm": 0.6},
            "bcs": [{"region": x(-30), "dofs": [1, 2, 3, 4, 5, 6]}], "loads": [{"type": "force", "region": x(30), "vector": [-1000, 0, 0]}], "criteria": {"buckle_required": 1.5}}
        r, d, _ = run(tmp, "tube", su, "from build123d import Cylinder, Rot\npart = Rot(0, 90, 0) * (Cylinder(30.3, 60) - Cylinder(29.7, 60))\n")
        p = ((d.get("levels") or {}).get("coarse") or {}).get("probes") or {}; f = [v for k, v in p.items() if k.startswith("bf")]; s = f[0] / want[0] if f else 0  # the first factor sets the scale of the load
        check("pairs: both factors of every pair are there", len(f) == 6 and all(abs(v / s / w - 1) < 5e-4 for v, w in zip(f, want)), f"{[round(v / s, 4) for v in f] if s else (r.stdout + r.stderr)[-900:]} against {want}")


def pressed():
    """The same 1000 N as a pressure of 10 MPa, needed 4.5: 5.134 is above it, a quarter less is not. CalculiX keeps the direction of a pressure, so that is no Pass; a solver that says it turned the pressure gives one."""
    su = {**BASE, "loads": [{"type": "pressure", "region": "TOP", "p_MPa": 10}], "criteria": {"buckle_required": 4.5}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        real = contract.ccx_exe()
        def says(note):
            p = os.path.join(tmp, note + (".cmd" if os.name == "nt" else ""))
            open(p, "w", encoding="utf-8").write(f'@"{real}" %*\n@set E=%ERRORLEVEL%\n@echo @note {note}\n@exit /b %E%\n' if os.name == "nt" else f'#!/bin/sh\n"{real}" "$@"; e=$?\necho "@note {note}"\nexit $e\n'); os.chmod(p, 0o755)
            return {"RATCHET_CCX": p}
        for name, env, want in (("kept", None, None), ("turned", says("pressure_turns"), True), ("unclear", says("pressure_turns_unclear"), None)):
            r, d, _ = run(tmp, name, su, env=env); b, fi = d.get("buckling") or {}, (d.get("levels") or {}).get("fine") or {}
            check(f"pressed, the direction {name}: {'a Pass' if want else 'not proven'}", abs((b.get("value") or 0) / 5.134 - 1) < 0.01 and b.get("pass") is want and d.get("pass") is bool(want) and [k for k in fi if k.startswith("pressure_turns")] == list({"turned": ["pressure_turns"], "unclear": ["pressure_turns_unclear"]}.get(name, [])) and contract.near_stop(d) == ("" if want else "pressure"),
                  [r.returncode, b, fi.get("pressure_turns"), d.get("pass")] if d else (r.stdout + r.stderr)[-1200:])


def refused():
    ok = lambda s: contract.check_setup({**s, "material": materials.fill(s["material"])})
    P = {**BASE, "preload": {"loads": [force(2000)]}}
    check("buckle with a preload is accepted", ok(P) == [], ok(P))
    check("remote preload is refused", ok({**P, "preload": {"loads": [{"type": "remote", "region": "TOP", "at": [0, 0, 300], "force": [0, 0, -5]}]}}) != [])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = copy.deepcopy(P); s["loads"] = []; r, d, _ = run(tmp, "noload", s)
        check("a preload alone is no buckling analysis", r.returncode == 5, (r.stdout + r.stderr).strip()[-300:])


for f in (solve, weight, spun, skipped, pairs, pressed, refused):
    if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: f()
print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(1 if FAIL else 0)
