"""The verdict of a part that may yield: by the plastic strain of its integration points, never by a safety factor on yield, and one peak in every place
that shows it. A bar 50 x 20 x 10 mm in pure bending yields in its outer fibres (yield 250 MPa, slope 3000 MPa); beside it a bar of the same section that stays elastic.
  alone:    the setup asks for a safety factor of 1.2 on yield. It failed with less (the stress carried out to the nodes lies over the yield curve)
  under:    at 1.02 times the moment at first yield every integration point is still below the yield stress and the stress carried out to the surface is over it:
            no strain, so it passes, whatever the stress in the picture says
  assembly: the elastic bar has no safety factor of its own, so it is held to the one of the setup: too weak it fails, strong it passes
The ends where a load or the joint enters (a peak that no mesh settles) are left out.
Usage (from app/): pixi run python tests/test_yield_verdict.py [alone | under | assembly]   Exit 1 on any failure."""
import json, sys, tempfile
import testkit
import report, surface, units, views  # noqa: E402

fails = 0
def check(name, ok, got=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f"  {got}" if got != "" else ""), flush=True); fails += not ok

SOFT = {"name": "soft steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 250, "density_t_mm3": 7.85e-9, "plastic_curve": [[250, 0], [400, 0.05]]}
HARD = {"name": "hard steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 300, "density_t_mm3": 7.85e-9}
M = 115000.0  # N mm: 345 MPa at the surface of an elastic bar, 1.38 times the moment at first yield
pl = lambda a, v, **k: {"plane": {"axis": a, "at": v}, **k}; most = lambda f, c, body: {"region": body, "field": f, "comp": c, "reduce": "max"}
A = "align=(Align.MIN, Align.MIN, Align.MIN)"


def setup(bodies):
    end = {"body": "SOLID_2"} if bodies == 2 else {}
    return {"analysis": "static", "material": SOFT, "mesh": {"size_mm": 5, "refine": 1.5}, "nonlinear": {"plasticity": True},
            "regions": {"X0": pl("x", 0), "ORIGIN": {"point": [0, 0, 0]}, "SIDE": {"point": [0, 20, 0]}, "END": pl("x", 50 * bodies, **end), "BODY": {"box": {"x": [-1, 35]}},
                        **({"FACE_A": pl("x", 50), "FACE_B": pl("x", 50, body="SOLID_2")} if bodies == 2 else {})},
            "bcs": [{"region": "X0", "dofs": [1]}, {"region": "ORIGIN", "dofs": [2, 3]}, {"region": "SIDE", "dofs": [3]}],
            "loads": [{"type": "remote", "region": "END", "name": "bend", "force": [0, 0, 0], "moment": [0, M, 0], "coupling": "kinematic"}],
            "probes": {"turn": {"region": "END", "field": "U", "comp": "uz", "reduce": "mean"}, "vm": most("S", "mises", "BODY"), "strain": most("PE", "peeq", "BODY")},
            "convergence": {"probes": ["turn"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": 1.2, "exclude": [{"box": {"x": [35, 51]}}]},
            **({"mating_parts": [{"name": "SOLID_2", "step": "inputs/other.step", "material": HARD, "criteria": {"exclude": [{"box": {"x": [49, 62]}}, {"box": {"x": [85, 101]}}]}}], "connections": [{"name": "JOINT", "type": "bonded", "a": "FACE_A", "b": "FACE_B"}]} if bodies == 2 else {})}


def solve(pd, su):
    (pd / "setup.json").write_text(json.dumps(su, indent=1), encoding="utf-8"); r = testkit.run("engine.py", str(pd), env={"ENGINE_LOCK": f"{pd}.lock"})
    try: return r, json.loads((pd / "results.json").read_text(encoding="utf-8"))
    except OSError: print((r.stdout + r.stderr)[-2500:]); return r, {}


def make(tmp, name, bodies):
    pd = testkit.Path(tmp, name); (pd / "cad").mkdir(parents=True); (pd / "inputs").mkdir(); (pd / "cad" / "part.py").write_text(f"from build123d import *\npart = Box(50, 20, 10, {A})\n", encoding="utf-8")
    if bodies == 2: testkit.subprocess.run([sys.executable, "-c", f"from build123d import *\nexport_step(Pos(50, 0, 0) * Box(50, 20, 10, {A}), {str(pd / 'inputs' / 'other.step')!r})"], check=True, capture_output=True)
    return pd


def one_peak(pd, R):
    """The legend, the probe, the report and the verdict name the same peak."""
    lv = R["levels"]["fine"]; v = R["plastic"]["value"]; p = lv["probes"]; e = next(iter(surface.read_header(views.path(pd, "fine"))["frames"]))["extremes"]
    check("the probe of the plastic strain is the judged one", abs(p["strain"] / v - 1) < 1e-6, (p["strain"], v)); check("the legend ends at it", abs(e["peeq"]["max"]["value"] / v - 1) < 1e-4, e["peeq"]["max"])
    check("the stress: legend and probe", abs(e["stress"]["max"]["value"] / p["vm"] - 1) < 1e-4, (e["stress"]["max"]["value"], p["vm"])); curve = 250 + 3000 * v; check("the stress lies on the yield curve, not over it", p["vm"] < 1.07 * curve, (p["vm"], curve))
    t = report.yielding(report.Ctx(pd, "mm")); check("the report", any(units.say(100 * v, "pct") in r for r in t["rows"]) and "Plastic path followed in" in t["note"], t)


def alone(tmp):
    pd = make(tmp, "alone", 1); r, R = solve(pd, setup(1)); print("  ", json.dumps({k: R.get(k) for k in ("pass", "sf", "plastic", "change_pct")})[:900]); q = R.get("plastic") or {}
    check("a yielded part passes by its strain", R.get("pass") is True and q.get("pass") is True and r.returncode == 0, r.returncode); check("no safety factor on yield", R.get("sf") is None, R.get("sf"))
    check("it says why and which limit", "safety factor" in (q.get("note") or "") and "1 %" in q["note"], q.get("note")); check("the limit is 1 %", q.get("limit") == 0.01)
    check("the strain is that of a bar in bending", 0.0006 < q.get("value", 0) < 0.0014, q.get("value"))
    if q: one_peak(pd, {**R, "plastic": q})


def under(tmp):
    pd = make(tmp, "under", 1); su = setup(1); su["loads"][0]["moment"] = [0, 1.02 * 250 * 20 * 10**2 / 6, 0]; r, R = solve(pd, su); q = R.get("plastic") or {}; vm = (R.get("levels") or {}).get("fine", {}).get("probes", {}).get("vm") or 0
    check("the stress of the picture lies over the yield stress", vm > 250, vm); check("no point has yielded", q.get("value") == 0, q); check("a part just under yield passes", R.get("pass") is True and q.get("pass") is True and R.get("sf") is None and r.returncode == 0, json.dumps({k: R.get(k) for k in ("pass", "sf", "change_pct", "converged")}))


def assembly(tmp):
    pd = make(tmp, "assembly", 2); su = setup(2); r, R = solve(pd, su); p = R.get("parts") or {}; b = p.get("SOLID_2") or {}; print("  ", json.dumps({k: R.get(k) for k in ("pass", "sf", "plastic", "parts", "change_pct")})[:1500])
    check("a too weak elastic body beside a yielded part fails", R.get("pass") is False and b.get("pass") is False and b.get("required") == 1.2 and r.returncode != 0, b); check("by its own factor, 300 / 345", abs((b.get("sf") or 0) / (300 / 345) - 1) < 0.05, b.get("sf"))
    check("the yielded part itself holds, by its strain", (R.get("plastic") or {}).get("pass") is True and (p.get("PART") or {}).get("pass") is True and p["PART"].get("sf") is None, p.get("PART"))
    if R.get("plastic"): one_peak(pd, R)
    su["mating_parts"][0]["material"] = {**HARD, "yield_MPa": 3000}; r, R = solve(pd, su); check("strong enough, all of it passes", R.get("pass") is True and r.returncode == 0, json.dumps({k: R.get(k) for k in ("pass", "converged", "change_pct", "parts")})[:900] + r.stdout[-300:])


for name in sys.argv[1:] or ("alone", "under", "assembly"):
    print(f"{name}:", flush=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        try: globals()[name](tmp)
        except Exception as ex: import traceback; traceback.print_exc(); check(f"{name} ran", False, f"{type(ex).__name__}: {ex}")
sys.exit(1 if fails else 0)
