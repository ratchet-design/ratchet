"""Heat on CalculiX (thermal.py), what the reference cases leave out: contact conductance, bonded bodies, load curves, a start temperature other than the
reference temperature, yield and plastic curves by temperature, T_max_C, the two warnings, the files of the viewer, the refusals. Every number is a one-dimensional hand calculation.
RATCHET_TEST_EXTERNAL_SOLVER names the manifest of an external solver: then that one has to solve them.
Usage (from app/): pixi run python tests/test_heat.py [case ...]"""
import json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

APP = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(APP))
import numpy as np
import contract, materials
STEEL = {"name": "steel, constant", "E_MPa": 200000, "nu": 0.0, "yield_MPa": 350, "density_t_mm3": 7.85e-9, "conductivity_W_mK": 50, "specific_heat_J_kgK": 480, "expansion_per_K": 1.2e-5}
BAR = "from build123d import Box, Pos\npart = Pos({x}, 0, 0) * Box({l}, 10, 10)\n"
X = lambda at, body=None: {"plane": {"axis": "x", "at": at}, **({"body": body} if body else {})}
T = lambda reg, **k: {"region": reg, "field": "T", "comp": "T", "reduce": "mean", **k}
UX = lambda reg, **k: {"region": reg, "field": "U", "comp": "ux", "reduce": "mean", **k}
HOLD = {"A": X(0), "B": X(100), "P1": {"point": [0, -5, -5]}, "P2": {"point": [0, 5, -5]}}
FREE = [{"region": "A", "dofs": [1]}, {"region": "P1", "dofs": [2, 3]}, {"region": "P2", "dofs": [3]}]  # held without any stress from a uniform temperature
EXTERNAL = os.environ.get("RATCHET_TEST_EXTERNAL_SOLVER")  # its manifest: the same cases with the external solver
bad = []


def ok(name, good, got=""):
    print(f"  {'ok' if good else 'FAILED'}  {name}" + (f": {got}" if not good or got != "" else "")); bad.extend([] if good else [name])


def near(name, got, want, tol):
    ok(name, got is not None and abs(got - want) <= tol * abs(want), f"{got if got is None else round(got, 6)} (hand calculation {want:.6g})")


def run(name, S, length=100, mate=None, rc=0, mode="full", more="", refused=False):  # more: lines of the part program after the bar; refused: the external solver may hand the case to CalculiX
    d = Path(ROOT) / name; (d / "cad").mkdir(parents=True); (d / "inputs").mkdir()
    (d / "cad" / "part.py").write_text(BAR.format(x=length / 2, l=length) + more)
    if mate:
        subprocess.run([sys.executable, "-c", f"from build123d import Box, Pos, export_step\nexport_step(Pos({length + mate / 2}, 0, 0) * Box({mate}, 10, 10), r'{d / 'inputs' / 'mate.step'}')"], check=True)
        S["mating_parts"] = [{"name": "MATE", "step": "inputs/mate.step", "material": STEEL}]
    S = {"material": STEEL, "mesh": {"size_mm": 4, "curvature_pts": 0, "auto_passes": 0}, "bcs": [], "loads": [], **S}; (d / "setup.json").write_text(json.dumps(S))
    r = subprocess.run([sys.executable, str(APP / "engine.py"), str(d), mode], input=json.dumps(S) if mode == "check" else None, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=APP,
                       env={**os.environ, "ENGINE_LOCK": str(d / "lock"), "PYTHONUTF8": "1", "RATCHET_EXTERNAL_SOLVER": EXTERNAL or "off", "CCX_NPROC_RESULTS": "2"})  # two threads on a machine with one core too (solvers.CalculiX.prepare)
    out = r.stdout + r.stderr; print(f"{name}: exit {r.returncode}")
    ok(f"{name}: exit code", r.returncode == rc, r.returncode if r.returncode == rc else out[-1500:])
    R = json.loads((d / "results.json").read_text(encoding="utf-8")) if (d / "results.json").exists() else {}
    if EXTERNAL and R and not refused: ok(f"{name}: the external solver ran", (R.get("solver") or {}).get("ran") == "external", R.get("solver"))
    return R, (R.get("levels") or {}).get("fine") or {"probes": {}}, d, out


# two steel bars of 20 mm, 100 C and 0 C at the far ends, h = 2000 W/(m2 K) between them: q = 100 / (2 L/k + 1/h)
Q = 100 / (2 * 0.02 / 50 + 1 / 2000); TA, TB = 100 - Q * 0.02 / 50, Q * 0.02 / 50
PAIR = {"regions": {"A": X(0), "S": X(20), "M": X(20, "MATE"), "END": X(40, "MATE")},
        "connections": [{"name": "J", "type": "contact", "a": "S", "b": "M", "friction": 0, "conductance_W_m2K": 2000}]}


def contact():
    R, f, _, _ = run("contact", {**PAIR, "analysis": "thermal", "bcs": [{"region": "A", "temperature_C": 100}, {"region": "END", "temperature_C": 0}],
                                 "probes": {"Ts": T("S"), "Tm": T("M"), "q": {"region": "S", "field": "HFL", "comp": "qx", "reduce": "mean"}}}, 20, 20)
    near("contact: warm side", f["probes"].get("Ts"), TA, 0.01); near("contact: cold side", f["probes"].get("Tm"), TB, 0.02); near("contact: heat flux", f["probes"].get("q"), Q, 0.01)


def shut_in():  # a contact that passes no heat leaves the second bar without a steady temperature: said from the setup alone, before anything is meshed
    S = {**PAIR, "analysis": "thermal", "bcs": [{"region": "A", "temperature_C": 100}], "probes": {"Tm": T("M")}}; dry = {k: v for k, v in PAIR["connections"][0].items() if k != "conductance_W_m2K"}
    *_, out = run("shut_in", {**S, "connections": [dry]}, 20, 20, 5, "check"); ok("shut_in: the bar is named", "MATE can give its heat to nothing" in out, out[-400:])
    run("shut_in_cooled", {**S, "connections": [dry], "loads": [{"type": "film", "region": "END", "h_W_m2K": 20, "sink_C": 20}]}, 20, 20, 0, "check"); run("shut_in_joined", S, 20, 20, 0, "check")


def loose_piece():  # one part of two bars that share nothing: the second has no way out for its heat. Its temperature was whatever the solver made of a singular system
    S = {"analysis": "thermal", "regions": {"A": X(0), "END": X(50)}, "bcs": [{"region": "A", "temperature_C": 100}], "probes": {"Te": T("END")}}; two = "part = part + Pos(40, 0, 0) * Box(20, 10, 10)\n"
    *_, out = run("loose_piece", S, 20, None, 5, "coarse", two); ok("loose_piece: named by its place", "the separate piece of the Part around (40, " in out and "can give its heat to nothing" in out, out[-600:])
    run("loose_piece_cooled", {**S, "loads": [{"type": "film", "region": "END", "h_W_m2K": 20, "sink_C": 20}]}, 20, None, 0, "coarse", two)


def contact_stress():  # between two walls that let the bars widen from their middle planes: s = -E a (mean T - 20)
    mid = {b + a: {"plane": {"axis": a, "at": 0}, "body": b} for b in ("PART", "MATE") for a in "yz"}; hold = [{"region": k, "dofs": [2 if k[-1] == "y" else 3]} for k in mid]
    R, f, _, _ = run("contact_stress", {**PAIR, "regions": {**PAIR["regions"], **mid}, "mesh": {"size_mm": 4, "curvature_pts": 0, "auto_passes": 0, "split_planes": [{"axis": "y", "at": 0}, {"axis": "z", "at": 0}]}, "analysis": "thermal_stress", "bcs": [{"region": "A", "temperature_C": 100, "dofs": [1]}, {"region": "END", "temperature_C": 0, "dofs": [1]}, *hold],
                                        "probes": {"Ts": T("S"), "Tm": T("M"), "sxx": {"region": "A", "field": "S", "comp": "sxx", "reduce": "mean"}}}, 20, 20)
    near("contact_stress: warm side", f["probes"].get("Ts"), TA, 0.01); near("contact_stress: cold side", f["probes"].get("Tm"), TB, 0.02); near("contact_stress: stress", f["probes"].get("sxx"), -200000 * 1.2e-5 * 30, 0.05)
    near("contact_stress: contact force", ((f.get("connections") or {}).get("J") or {}).get("steady", {}).get("normal_N"), 7200, 0.01)


def bonded():  # 2 W made in the mating bar flow through both bars to the face at 20 C: T = 20 + Q L / (k A), half of the source bar's own length
    R, f, _, _ = run("bonded", {"analysis": "thermal", "regions": PAIR["regions"], "connections": [{"name": "J", "type": "bonded", "a": "S", "b": "M"}], "bcs": [{"region": "A", "temperature_C": 20}],
                                "loads": [{"type": "heat_power", "body": "MATE", "power_W": 2}], "probes": {"Ts": T("S"), "Tend": T("END")}, "convergence": {"probes": ["Ts"]}, "criteria": {"T_max_C": 25}}, 20, 20, rc=1)
    near("bonded: joint", f["probes"].get("Ts"), 20 + 2 * 0.02 / (50 * 1e-4), 0.005); near("bonded: far end", f["probes"].get("Tend"), 20 + 2 * 0.03 / (50 * 1e-4), 0.005)
    t = R.get("temperature") or {}; ok("bonded: over T_max_C fails the run, and only the Part counts", t.get("pass") is False and R.get("pass") is False and abs(t["value"] - 28) < 0.1, t)


def warming():  # from 70 C to 120 C in 10 s while a pressure of 100 MPa comes on; no thermal strain at 20 C
    S = {"analysis": "thermal_stress", "time": {"end_s": 10, "dt_s": 1, "outputs": 4}, "thermal": {"initial_C": 70, "reference_C": 20}, "regions": HOLD, "bcs": [*FREE, {"region": "ALL", "temperature_C": [[0, 70], [10, 120]]}],
         "loads": [{"type": "pressure", "region": "B", "p_MPa": 100, "curve": [[0, 0], [10, 1]]}, {"type": "force", "region": "B", "vector": [-1000, 0, 0]}],
         "probes": {"ux": UX("B"), "ux5": UX("B", time=5), "uxmin": UX("B", time="min"), "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["ux"]}, "criteria": {"stress_probe": "vm", "sf_required": 2}}
    u = lambda t: 1.2e-5 * 100 * (50 + 5 * t) - (10 * t + 10) / 200000 * 100
    R, f, d, _ = run("warming", S)
    near("warming: 10 s", f["probes"].get("ux"), u(10), 0.005); near("warming: 5 s", f["probes"].get("ux5"), u(5), 0.005); near("warming: smallest", f["probes"].get("uxmin"), u(2.5), 0.005)
    near("warming: safety factor", (R.get("sf") or {}).get("value"), 350 / 110, 0.02); ok("warming: result times", (f.get("history") or {}).get("times_s") == [2.5, 5, 7.5, 10], (f.get("history") or {}).get("times_s"))
    e = (f.get("equilibrium") or {}).get("t=5 s") or {}; ok("warming: supports balance the loads at 5 s", abs((e.get("force_residual_pct") or 99)) < 0.5 and abs(e["applied_force"][0] + 6000) < 30, e.get("applied_force"))
    V = json.loads((d / "viz" / "fine.json").read_text()); ok("warming: the viewer has 4 result times and the temperature", len(V.get("steps", [])) == 4 and {"T", "mises", "umag", "sf"} <= set(V["fields"]) and V.get("step") == "t=10 s", [x["id"] for x in V.get("steps", [])])
    ok("warming: every step file is there", all((d / "viz" / f"{x['id']}.json").exists() for x in V.get("steps", []))); ok("warming: a picture of the temperature", (d / "pics" / "fine-T.png").exists())


def yield_by_temperature():  # 220 C everywhere, 100 MPa: the yield strength there is 150 MPa
    m = {**{k: v for k, v in STEEL.items() if k != "yield_MPa"}, "by_temperature": [{"T_C": 20, "yield_MPa": 350}, {"T_C": 220, "yield_MPa": 150}]}
    S = {"analysis": "thermal_stress", "material": m, "regions": HOLD, "bcs": [*FREE, {"region": "ALL", "temperature_C": 220}], "loads": [{"type": "pressure", "region": "B", "p_MPa": 100}],
         "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"]}, "criteria": {"stress_probe": "vm", "sf_required": 1.2, "T_max_C": 250}}
    R, f, _, _ = run("yield_by_temperature", S); near("yield_by_temperature: safety factor", (R.get("sf") or {}).get("value"), 1.5, 0.01); ok("yield_by_temperature: both limits hold", R.get("pass") is True and R["temperature"]["pass"])


def hot_yield():  # a bar pulled over yield at 20, 160 and 300 C, and with 20 C at one end and 300 C at the other. Between two rows: both curves at the same plastic strain, weighted by the temperature
    cold, warm = [[350, 0], [450, 0.02], [500, 0.1]], [[200, 0], [260, 0.05], [300, 0.1]]; s_at = lambda p, w: (1 - w) * np.interp(p, [r[1] for r in cold], [r[0] for r in cold]) + w * np.interp(p, [r[1] for r in warm], [r[0] for r in warm])
    grid = np.linspace(0, 0.1, 100001); strain = lambda s, w: float(np.interp(s, s_at(grid, w), grid)); hand = lambda s, E, T_, p: 100 * (1.2e-5 * (T_ - 20) + s / E + p)
    rows = {**STEEL, "by_temperature": [{"T_C": 20, "plastic_curve": cold}, {"T_C": 300, "plastic_curve": warm}]}; A36 = materials.fill("A36"); base = A36["plastic_curve"]
    ends = [{"region": "A", "temperature_C": 20}, {"region": "B", "temperature_C": 300}]; w = (np.arange(20000) + 0.5) / 20000
    for nm, m, s, heat, u, p in (("20", rows, 400, 20, hand(400, 2e5, 20, 0.01), 0.01), ("160", rows, 310, 160, hand(310, 2e5, 160, strain(310, 0.5)), strain(310, 0.5)), ("300", rows, 230, 300, hand(230, 2e5, 300, 0.025), 0.025),
                                 ("reversing", {**rows, "hardening": "kinematic"}, 310, 160, hand(310, 2e5, 160, strain(310, 0.5)), strain(310, 0.5)), ("along", rows, 260, None, 100 * (1.2e-5 * 140 + 260 / 2e5 + np.mean([strain(260, x) for x in w[::40]])), None),  # 300 MPa is all the warm end can carry
                                 ("warming", rows, 230, [[0, 20], [10, 300]], hand(230, 2e5, 300, 0.025), 0.025),  # load and heat come on together
                                 ("library", {"name": "A36", "nu": 0.0, "expansion_per_K": 1.2e-5}, 220, 300, None, float(np.interp(220 / 0.78, [r[0] for r in base], [r[1] for r in base])))):  # EN 1993-1-2: 0.78 of the yield strength is left at 300 C
        tol = 0.003 if nm == "reversing" and not EXTERNAL else 0.001  # CalculiX is 0.2% off with kinematic hardening while the bar still gets warmer
        if nm == "library": u = hand(220, 0.8 * A36["E_MPa"], 300, p)
        R, f, d, _ = run("hot_yield_" + nm, {"analysis": "thermal_stress", "nonlinear": {"plasticity": True}, "material": m, "mesh": {"size_mm": 10, "curvature_pts": 0, "auto_passes": 0}, "regions": HOLD, "bcs": [*FREE, *([{"region": "ALL", "temperature_C": heat}] if heat else ends)],
                                             "loads": [{"type": "distributed", "region": "B", "vector": [100 * s, 0, 0], **({"curve": [[0, 0], [10, 1]]} if nm == "warming" else {})}], "probes": {"ux": UX("B"), "pe": {"region": "ALL", "field": "PE", "comp": "peeq", "reduce": "max"}}, "convergence": {"probes": ["ux"]}, "criteria": {"plastic_strain_max": 0.002 if nm == "library" else 0.09}, **({"time": {"end_s": 10, "dt_s": 1, "outputs": 2}} if nm == "warming" else {})}, rc=int(nm == "library"))  # the cold curve let the library steel pass
        near(f"hot_yield {nm}: end moves", f["probes"].get("ux"), u, 0.01 if nm == "along" else tol)
        ok(f"hot_yield {nm}: the report names the assumed curve", ("Assumed for A36" in (d / "report.md").read_text(encoding="utf-8") if (d / "report.md").exists() else None) is (nm == "library"))
        if p: near(f"hot_yield {nm}: plastic strain", f["probes"].get("pe"), p, tol)
    m = {**{k: v for k, v in STEEL.items() if k != "yield_MPa"}, "by_temperature": rows["by_temperature"]}  # stays below yield: judged by the start of the curve at 160 C, 275 MPa
    R, f, _, _ = run("hot_yield_below", {"analysis": "thermal_stress", "material": m, "regions": HOLD, "bcs": [*FREE, {"region": "ALL", "temperature_C": 160}], "loads": [{"type": "pressure", "region": "B", "p_MPa": 110}],
                                        "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"]}, "criteria": {"stress_probe": "vm", "sf_required": 1.2}}); near("hot_yield below: safety factor", (R.get("sf") or {}).get("value"), 2.5, 0.001)


def cooled():  # made at 300 C, now at 160 C. The expansion of a row is the mean one from 20 C, as data sheets give it: strain 1.3e-5 x 140 - 1.4e-5 x 280
    m = {**STEEL, "by_temperature": [{"T_C": 20, "expansion_per_K": 1.2e-5}, {"T_C": 300, "expansion_per_K": 1.4e-5}]}
    _, f, _, _ = run("cooled", {"analysis": "thermal_stress", "thermal": {"reference_C": 300}, "material": m, "mesh": {"size_mm": 10, "curvature_pts": 0, "auto_passes": 0}, "regions": HOLD, "bcs": [*FREE, {"region": "ALL", "temperature_C": 160}], "probes": {"ux": UX("B")}, "convergence": {"probes": ["ux"]}})
    near("cooled: end moves", f["probes"].get("ux"), -0.21, 0.001)


def hot_strength():  # 100 MPa at 200 C. 7075-T6 has 503 MPa at room temperature and no values for the heat, so 503 / 100 is no pass; a number somebody typed is one, with a word about it
    for nm, m, rc in (("library", {"name": "7075-T6"}, 1), ("typed", STEEL, 0)):
        R, _, _, out = run("hot_strength_" + nm, {"analysis": "thermal_stress", "material": m, "mesh": {"size_mm": 10, "curvature_pts": 0, "auto_passes": 0}, "regions": HOLD, "bcs": [*FREE, {"region": "ALL", "temperature_C": 200}], "loads": [{"type": "pressure", "region": "B", "p_MPa": 100}],
                                                  "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"]}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}}, rc=rc)
        h = R.get("hot_strength") or {}; ok(f"hot_strength {nm}: the verdict", contract.not_proven(R) is (nm == "library") and not contract.fails(R) and h.get("pass", 0) is (None if nm == "library" else True), h); ok(f"hot_strength {nm}: said", "200 °C" in h.get("words", ""), h.get("words"))


def contact_yield():  # a bar that yields at 160 C, pressed by a steel bar through a contact without friction with 310 MPa
    cold, warm = [[350, 0], [450, 0.02], [500, 0.1]], [[200, 0], [260, 0.05], [300, 0.1]]; g = np.linspace(0, 0.1, 100001)
    p = float(np.interp(310, sum(np.interp(g, [r[1] for r in c], [r[0] for r in c]) for c in (cold, warm)) / 2, g)); u = 40 * 1.2e-5 * 140 - 310 / 2e5 * 40 - 20 * p
    mid = {b + a: {"plane": {"axis": a, "at": 0}, "body": b} for b in ("PART", "MATE") for a in "yz"}; hold = [{"region": k, "dofs": [2 if k[-1] == "y" else 3]} for k in mid]
    R, f, _, _ = run("contact_yield", {**PAIR, "analysis": "thermal_stress", "nonlinear": {"plasticity": True}, "material": {**STEEL, "by_temperature": [{"T_C": 20, "plastic_curve": cold}, {"T_C": 300, "plastic_curve": warm}]}, "regions": {**PAIR["regions"], **mid},
                                       "mesh": {"size_mm": 5, "curvature_pts": 0, "auto_passes": 0, "split_planes": [{"axis": "y", "at": 0}, {"axis": "z", "at": 0}]}, "bcs": [{"region": "A", "temperature_C": 160, "dofs": [1]}, {"region": "END", "temperature_C": 160}, *hold],
                                       "loads": [{"type": "distributed", "region": "END", "vector": [-31000, 0, 0]}], "probes": {"ux": UX("END"), "pe": {"region": "ALL", "field": "PE", "comp": "peeq", "reduce": "mean"}}, "convergence": {"probes": ["ux"]}, "criteria": {"plastic_strain_max": 0.09}}, 20, 20, refused=True)
    near("contact_yield: end moves", f["probes"].get("ux"), u, 0.01); near("contact_yield: plastic strain", f["probes"].get("pe"), p, 0.01)


def too_coarse():  # one end of a cold bar put to 100 C at once, with steps of 5 s
    S = {"analysis": "thermal", "time": {"end_s": 10, "dt_s": 5, "outputs": 2}, "regions": HOLD, "mesh": {"size_mm": 10, "curvature_pts": 0, "auto_passes": 0}, "bcs": [{"region": "A", "temperature_C": [[0, 20], [0.1, 100]]}],
         "probes": {"T20": T({"plane": {"axis": "x", "at": 20}, "tol": 5})}}
    R, f, _, out = run("too_coarse", S); ok("too_coarse: warns about the time step", any(x["code"] == "time_step" for x in f.get("plausibility", [])), [x["msg"] for x in f.get("plausibility", [])])


def preview():  # the live update's level: no convergence, no results.json; 100 C to 0 C along the bar
    S = {"analysis": "thermal", "regions": HOLD, "bcs": [{"region": "A", "temperature_C": 100}, {"region": "B", "temperature_C": 0}], "probes": {"Tm": T({"plane": {"axis": "x", "at": 50}, "tol": 3})}}
    _, _, d, _ = run("preview", S, mode="preview"); lv = json.loads((d / "fea" / "preview" / "level.json").read_text(encoding="utf-8"))
    near("preview: middle", lv["probes"].get("Tm"), 50, 0.02); ok("preview: hottest point, no safety factor", abs(lv["temperature"]["value"] - 100) < 0.01 and lv["sf"] is None, lv["temperature"])


def supports_and_weight():  # a hot bar under its own weight (1000 g) between a wall that moves and a spring, steady and at the end of a slow run over time: spring force N = -k u(L)
    k, EA, w, u0 = 1e5, 200000 * 100, 7.85e-9 * 9.81e6 * 100, -0.05; uL = (u0 + 1.2e-5 * 100 * 100 + w * 100 ** 2 / 2 / EA) / (1 + k * 100 / EA)
    for nm, over in (("steady", {}), ("warming", {"time": {"end_s": 1000, "dt_s": 50, "outputs": 2}})):
        c = {"curve": [[0, 0], [1000, 1]]} if over else {}
        R, f, _, _ = run("supports_" + nm, {**over, "analysis": "thermal_stress", "regions": HOLD, "bcs": [{"name": "WALL", "region": "A", "dofs": [1], "temperature_C": 120}, *FREE[1:], {"name": "SPRING", "region": "B", "dofs": [1], "stiffness_N_per_mm": k}, {"region": "B", "temperature_C": 120}],
                                            "loads": [{"type": "gravity", "vector": [9.81e6, 0, 0], **c}, {"type": "move", "support": "WALL", "vector": [u0, 0, 0], **c}], "probes": {"uL": UX("B")}, "convergence": {"probes": ["uL"], "tol_pct": 5}})
        re = {n: list(v.values())[-1]["force"][0] for n, v in (f.get("reactions") or {}).items()}; near(f"supports_{nm}: end moves", (f["probes"] or {}).get("uL"), uL, 0.005)
        near(f"supports_{nm}: spring force", re.get("SPRING"), -k * uL, 0.005); near(f"supports_{nm}: wall force", re.get("WALL"), k * uL - w * 100, 0.005)


def everything_else():  # heat in at one end, air on everything except that end: a whole number of mm2 cooled, on any mesh. The mesh faces along the edge of that end once stayed dry, so a flat block read 6 degrees too hot
    over = 1 / (20e-6 * 900)
    for nm, air in (("not", {"not": ["A"]}), ("and_not", {"and": ["ALL", {"not": ["A"]}]})):
        R, f, _, out = run("everything_else_" + nm, {"analysis": "thermal", "regions": {"A": X(0), "AIR": air}, "loads": [{"type": "film", "region": "AIR", "h_W_m2K": 20, "sink_C": 20}, {"type": "heat_power", "region": "A", "power_W": 1}], "probes": {"Tm": T("AIR")}}, 20)
        ok(f"{nm}: the whole rest is cooled", "film on AIR" in out and "area 900 mm2" in out, [x for x in out.splitlines() if "film on" in x]); near(f"{nm}: temperature", f["probes"].get("Tm"), 20 + over, 0.005)


def support_forces():  # nothing pushes, so the support forces have to cancel among themselves: heat between two walls, a wall that moves, one clamped face, and a bar that is free to expand and must not be warned about
    hot = {"region": "ALL", "temperature_C": 70}; ends = [{"name": "LEFT", "region": "A", "dofs": [1, 2, 3]}, {"name": "RIGHT", "region": "B", "dofs": [1, 2, 3]}]; EA = 200000 * 100
    for nm, S, N in (("between_walls", {"analysis": "thermal_stress", "bcs": [*ends, hot]}, EA * 1.2e-5 * 50), ("wall_moves", {"bcs": ends, "loads": [{"type": "move", "support": "RIGHT", "vector": [0.05, 0, 0]}]}, EA * 0.05 / 100),
                     ("one_clamp", {"analysis": "thermal_stress", "bcs": [ends[0], hot]}, None), ("free", {"analysis": "thermal_stress", "bcs": [*FREE, hot]}, 0)):
        R, _, _, _ = run("forces_" + nm, {"regions": HOLD, "probes": {"uL": UX("B")}, **S}); b = R.get("balance") or {}
        if N == 0: ok(f"{nm}: nothing to judge, no warning", b.get("pass") is None and "why" in b, b); continue
        ok(f"{nm}: the support forces cancel", b.get("pass") is True, b)
        if N: near(f"{nm}: measured against the support force", b.get("of_N"), N, 0.01)
    b = contract.balance({"S": (24000.0, contract.held_alone([24000.0, 0.0], 24000.0, 1.0))}); ok("a lost support force is said", b["pass"] is False and "The support forces are 24,000 N apart" in b["words"], b)


def peak_between():  # the peak lies between two result times: a tip load put on at once bends a beam to twice the static bow after half a period, and both result times see the static one; a bar heated to 100 C and cooled again is judged when it is cool
    f = 1.8751 ** 2 / (2 * np.pi * 100 ** 2) * (200000 * 10 ** 2 / (12 * STEEL["density_t_mm3"])) ** 0.5; P = 1 / f; still = 100 * 100 ** 3 / (3 * 200000 * 10 ** 4 / 12)
    R, _, _, _ = run("peak_beam", {"analysis": "transient", "material": {**STEEL, "yield_MPa": 130}, "regions": HOLD, "bcs": [{"region": "A", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "B", "vector": [0, 0, -100]}], "mesh": {"size_mm": 7, "curvature_pts": 0, "auto_passes": 0},
                                   "time": {"end_s": 1.75 * P, "dt_s": P / 40, "outputs": [1.25 * P, 1.75 * P]}, "probes": {"vm": {"region": "A", "field": "S", "comp": "mises", "reduce": "max", "time": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}}, rc=1)
    b = R.get("between") or {}; r = {x["what"]: x for x in b.get("rows", [])}; near("peak_beam: bow at the result times", (r.get("displacement") or {}).get("shown"), still, 0.1); near("peak_beam: the largest bow", (r.get("displacement") or {}).get("peak"), 2 * still, 0.05)
    ok("peak_beam: a pass of the result times is not proven", (R.get("sf") or {}).get("pass") is True and R["pass"] is False and b.get("pass") is None and contract.near_stop(R) == "times", (R.get("sf"), b.get("words")))
    subprocess.run([sys.executable, str(APP / "rawout.py"), str(Path(ROOT) / "peak_beam")], cwd=APP, capture_output=True); raw = "".join(p.read_text(encoding="utf-8", errors="replace") for p in (Path(ROOT) / "peak_beam" / "export" / "raw").glob("*.vtu")); ok("peak_beam: the raw results hold both result times", raw.count('Name="displacement mm [') == 2, raw.count('Name="displacement mm'))
    R, _, _, _ = run("peak_heat", {"analysis": "thermal", "bcs": [{"region": "ALL", "temperature_C": [[0, 20], [5, 100], [10, 20], [20, 20]]}], "time": {"end_s": 20, "dt_s": 0.5, "outputs": [2.5, 20]}, "probes": {"Tm": T("ALL")}, "criteria": {"T_max_C": 90}}, 20, rc=1)
    b = R.get("between") or {}; r = (b.get("rows") or [{}])[0]; near("peak_heat: shown", r.get("shown"), 60, 0.01); near("peak_heat: the peak", r.get("peak"), 100, 0.01); ok("peak_heat: not proven", b.get("pass") is None and "over the limit of 90" in str(b.get("words")), b)


def refused():
    S = {"analysis": "thermal_stress", "regions": {**PAIR["regions"], "H": {"cylinder": {"axis": "x", "center": [0, 0], "r": 3}}}, "bcs": [{"region": "A", "temperature_C": 100, "dofs": [1, 2, 3]}],
         "connections": [{"name": "J", "type": "bolt", "head": "H", "thread": "M", "d_mm": 6, "preload_N": 1000}], "probes": {"Ts": T("S")}}
    _, _, _, out = run("refused", S, 20, 20, rc=5, mode="check"); ok("refused: a bolt in a thermal-stress run", "expand" in out, out[-300:])


def spin_balance():  # with large deflection the centrifugal force of the stretched shape is what the supports carry
    R, f, _, _ = run("spin_balance", {"analysis": "static", "regions": HOLD, "bcs": FREE, "nonlinear": {"large_deflection": True}, "loads": [{"type": "centrifugal", "omega_rad_s": 12000, "axis": [0, 0, 1], "center": [0, 0, 0]}]})
    q, e = R.get("balance") or {}, f.get("equilibrium") or {}; ok("spin_balance: judged and in balance", q.get("pass") is True and q["pct"] < 0.5 and q["of"] == "applied", q)
    F0 = 7.85e-9 * 12000 ** 2 * 100 * 100 ** 2 / 2; F = max((abs(x["applied_force"][0]) for x in e.values()), default=0); ok("spin_balance: the stretched bar pulls more than the straight one", F > 1.02 * F0, (F, F0))


CASES = {f.__name__: f for f in (contact, shut_in, loose_piece, contact_stress, bonded, warming, yield_by_temperature, hot_yield, cooled, hot_strength, contact_yield, peak_between, supports_and_weight, too_coarse, preview, everything_else, support_forces, spin_balance, refused)}
if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as ROOT:
        if keep := os.environ.get("KEEP"): ROOT = keep; os.makedirs(keep, exist_ok=True)
        with ThreadPoolExecutor(2) as ex: list(ex.map(lambda n: CASES[n](), sys.argv[1:] or CASES))
    print("FAILED: " + "; ".join(bad) if bad else "all ok"); sys.exit(bool(bad))
