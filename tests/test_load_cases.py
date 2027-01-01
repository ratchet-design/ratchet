"""Load cases (CONTRACT.md "Load cases and steps"): a 100 x 20 x 10 mm cantilever with two separate cases whose numbers are known by hand,
and the rule that tells separate cases from steps that build on each other. Run: pixi run --frozen python -m pytest tests/test_load_cases.py"""
import json, os, tempfile
from pathlib import Path

import contract, testkit

E, L = 200000.0, 100.0
DOWN, SIDE = -500 * L ** 3 / (3 * E * 20 * 10 ** 3 / 12), 300 * L ** 3 / (3 * E * 10 * 20 ** 3 / 12)  # F L^3 / 3 E I of each case
force = lambda *v: [{"type": "force", "region": "TIP", "vector": list(v)}]
STEPS = [{"name": "down", "loads": force(0, 0, -500)}, {"name": "side", "loads": force(0, 300, 0)}]  # the weaker case last: the last step must not become the result


def test_each_case_keeps_its_numbers():
    root = Path(tempfile.mkdtemp(prefix="cases-")); d = testkit.copy_part("cantilever-01", root)
    s = json.loads((d / "setup.json").read_text(encoding="utf-8")); s.pop("loads")
    u = lambda c, **k: {"region": "TIP", "field": "U", "comp": c, "reduce": "mean", **k}
    s.update(steps=STEPS, probes={**s["probes"], "tip_uy": u("uy"), "side_uz": u("uz", step="side")},
             checks=[{"probe": "tip_uz", "target": DOWN, "tol_pct": 3, "source": "FL^3/3EI"}, {"probe": "tip_uy", "target": SIDE, "tol_pct": 3, "source": "FL^3/3EI"}])
    s["convergence"]["probes"] = ["tip_uz", "tip_uy", "vm_max"]; s["convergence"]["tol_pct"] = 5; s["mesh"]["auto_passes"] = 0
    (d / "setup.json").write_text(json.dumps(s), encoding="utf-8")
    r = testkit.run("engine.py", d); assert r.returncode in (0, 1), r.stdout[-1500:] + r.stderr[-800:]
    R = json.loads((d / "results.json").read_text(encoding="utf-8")); fine, co = R["levels"]["fine"], R["levels"]["coarse"]
    assert abs(fine["probes"]["tip_uz"] / DOWN - 1) < 0.03 and abs(fine["probes"]["tip_uy"] / SIDE - 1) < 0.03, fine["probes"]
    assert fine["load_cases"] == "separate" and fine["probe_at"] == {"tip_uz": "down", "sig_mid": "down", "vm_max": "down", "tip_uy": "side", "side_uz": "side"} == co["probe_at"]
    assert abs(fine["probes"]["side_uz"]) < 0.01 * abs(DOWN) and fine["probes"]["vm_max"] == max(v["vm_max"] for v in fine["steps"].values())
    assert [(c["probe"], c["step"], c["pass"]) for c in R["checks"]] == [("tip_uz", "down", True), ("tip_uy", "side", True)]
    assert set(R["change_at"]) == {"tip_uz", "tip_uy", "verdict"} and R["sf"]["step"] == "down" == R["sf"]["at"]["step"]
    rep = (d / "report.md").read_text(encoding="utf-8")
    assert f"(tip_uz) (mm) | down | {co['probes']['tip_uz']:.8g} | {fine['probes']['tip_uz']:.8g} |" in rep and "separate load cases" in rep
    os.environ.setdefault("PARTS_DIR", str(root))
    import mcp_server as ms
    ms.mine = lambda _p: d; ms.state = lambda _pd, detail=True: ("done", "exit 0")
    text = ms.job_results("cantilever-01")[0]
    assert f"tip_uz={ms.fmt(fine['probes']['tip_uz'])} @ down" in text and "case side: " in text


def test_which_steps_build_on_each_other():
    sep = lambda **k: contract.separate_cases({"steps": STEPS, **k})
    assert sep() and sep(analysis="static", connections=[{"type": "bonded"}], nonlinear={"plasticity": False})
    assert not sep(connections=[{"type": "contact"}]) and not sep(connections=[{"type": "bolt"}])
    assert not sep(nonlinear={"plasticity": True}) and not sep(nonlinear={"large_deflection": True}) and not contract.separate_cases({"loads": []})
    assert sep(material={"E_MPa": 1}) and not sep(material={"hyperelastic": {}}) and not sep(mating_parts=[{"material": {"hyperelastic": {}}}])


def test_governing_case_and_change():
    assert contract.governing({"a": 1.0, "b": -3.0}, "mean") == ("b", -3.0) and contract.governing({"a": 1.0, "b": -3.0}, "max") == ("a", 1.0)
    assert contract.governing({"a": 1.0, "b": -3.0}, "min") == ("b", -3.0) and contract.governing({"push": -0.5, "pull": 0.50000001}, "mean") == ("push", -0.5)
    # load cases of one size: rounding of the solver must not choose, the first case does, and the largest value still counts
    for push, pull in ((163.0, 163.05), (163.05, 163.0)):
        assert contract.governing({"push": push, "pull": pull}, "max")[0] == "push" and contract.first_top([1.0, push, pull]) == 1
    assert contract.governing({"push": 163.0, "pull": 163.5}, "max")[0] == "pull" and contract.first_top([0.0, 0.0]) == 0 and contract.first_top([1.0, float("inf")]) == 1
    ch = contract.case_change({"push": 100.0, "pull": 100.0}, {"push": 103.0, "pull": 103.002})
    assert ch[1] == "push" and abs(ch[0] - 3.002) < 1e-9  # the name of the first one, the number of the largest
    assert contract.case_change({"pull": 100.0, "push": 100.0}, {"pull": 100.0121, "push": 100.0123})[1] == "pull"  # a small change of two equal cases: rounding does not pick the name
    ch = contract.case_change({"a": 100.0, "b": -50.0, "c": 1e-9}, {"a": 101.0, "b": -55.0, "c": 5e-9})
    assert ch[1] == "b" and abs(ch[0] - 10) < 1e-9
    lv = {"load_cases": "separate", "probes": {"u": 3.0}, "steps": {"a": {"u": -2.0}, "b": {"u": 3.0}}}
    assert contract.limit_value(lv, "u", "min") == -2.0 and contract.limit_value(lv, "u", "max") == 3.0 and contract.limit_value({"probes": {"u": 1}}, "u", "min") == 1


def test_each_case_turns_about_its_own_axis():
    """A 10 x 10 x 290 mm steel bar that turns about x, about z beside it and about x again: the pull on the foot is m w^2 r of each case. CalculiX keeps one axis per element set and drops the others without a word."""
    d = Path(tempfile.mkdtemp(prefix="spin-")) / "bar"; (d / "cad").mkdir(parents=True); m, w, v = 7.85e-9 * 29000, 361.4, 600.0
    (d / "cad" / "part.py").write_text("from build123d import Align, Box\npart = Box(10, 10, 290, align=(Align.CENTER, Align.CENTER, Align.MIN))\n", encoding="utf-8")
    spin = lambda ax, w, c=(0, 0, 0): {"type": "centrifugal", "axis": ax, "omega_rad_s": w, "center": list(c)}; a, b = spin([1, 0, 0], w), spin([0, 0, 1], v, (20, 0, 0))
    s = {"analysis": "static", "material": {"name": "steel", "E_MPa": 210000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 8}, "regions": {"BOT": {"plane": {"axis": "z", "at": 0}}},
         "bcs": [{"region": "BOT", "dofs": [1, 2, 3]}], "steps": [{"name": "x", "loads": [a]}, {"name": "z", "loads": [b]}, {"name": "x again", "loads": [a]}]}
    (d / "setup.json").write_text(json.dumps(s), encoding="utf-8"); r = testkit.run("engine.py", d); assert r.returncode in (0, 1), r.stdout[-1500:] + r.stderr[-800:]
    eq = json.loads((d / "results.json").read_text(encoding="utf-8"))["levels"]["fine"]["equilibrium"]
    for case, want in (("x", (0, 0, -m * w * w * 145)), ("z", (m * v * v * 20, 0, 0)), ("x again", (0, 0, -m * w * w * 145))):
        assert max(abs(g - h) for g, h in zip(eq[case]["reaction_force"], want)) < 0.001 * max(map(abs, want)), (case, eq[case]["reaction_force"], want)
    s["steps"] = [{"name": "both", "loads": [a, b]}]; (d / "setup.json").write_text(json.dumps(s), encoding="utf-8")
    r = testkit.run("engine.py", d); assert r.returncode == 5 and "one axis only" in r.stdout + r.stderr, r.stdout[-600:]
