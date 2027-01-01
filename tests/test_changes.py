"""What the history, the AI's log and the Undo button say about a change (events.words, changes.py): the words of the page, never raw data and never the
path of a key, for every key a setup can hold. Usage (from app/): pixi run python tests/test_changes.py [-v]   Exit 1 on any failure."""
import copy, json, re, sys, tempfile
from pathlib import Path
APP = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(APP))
import contract, events

fails = 0; SHOW = "-v" in sys.argv
def ok(name, cond, note=""):
    global fails; fails += not cond; print(("PASS " if cond else "FAIL ") + name + (f"  {note}" if note != "" and (SHOW or not cond) else ""), flush=True)


RAW = re.compile(r'[\[\]{}"]|\(none\)|\bNone\b|\b[a-z]+_[A-Za-z_]+\b|\w\.[a-z]\w*\b(?<!\.step)')  # JSON, a key, a path of keys
pd = Path(tempfile.mkdtemp(prefix="ratchet-changes-")); (pd / "cad").mkdir()
(pd / "cad" / "part.py").write_text('DIMS = [{"name": "T", "label": "Plate thickness", "value": 5, "min": 2, "max": 9, "step": 0.5}, {"name": "w", "value": 40, "min": 30, "max": 60, "step": 1}]\n', encoding="utf-8")


def said(a, b, **half):
    """The words of the step from setup a to setup b, as events._diff cuts it: only the top keys that differ."""
    A, B = ({k: v for k, v in x.items() if x.get(k) != y.get(k)} for x, y in ((a, b), (b, a))); (pd / "setup.json").write_text(json.dumps(b), encoding="utf-8")
    return events.words(pd, {"setup": A}, {"setup": B}, most=99)


F3, F6 = {"faces": [3]}, {"faces": [6]}; force = lambda r, v, **k: {"type": "distributed", "region": r, "vector": v, **k}
BASE = {"analysis": "static", "material": {"name": "6061-T6"}, "mesh": {"size_mm": 3}, "regions": {"NS_1": F3, "TIP": F6}, "bcs": [{"region": "NS_1", "dofs": [1, 2, 3]}], "loads": [force("TIP", [0, 0, -500])]}
def step(**k): x = copy.deepcopy(BASE); x.update(k); return {n: v for n, v in x.items() if v is not None}


USUAL = {"vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}, "umax": {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}}
# the sentences of the brief, and what a user does most
two = step(loads=None, steps=[{"name": "Load case 1", "loads": BASE["loads"]}, {"name": "Load case 2", "loads": [force("TIP", [300, 0, 0])]}])
for name, a, b, want in [
    ("a second load case", BASE, two, "Load case 2 added"),
    ("back to plain loads", two, BASE, "Load case 2 removed"),
    ("one case around the loads", BASE, step(loads=None, steps=[{"name": "Load case 1", "loads": BASE["loads"]}]), "The loads are now Load case 1"),
    ("a load in a case", two, step(loads=None, steps=[two["steps"][0], {"name": "Load case 2", "loads": [force("TIP", [600, 0, 0])]}]), "Force on Tip in Load case 2 300 N -> 600 N"),
    ("a case gets a name", two, step(loads=None, steps=[two["steps"][0], {**two["steps"][1], "name": "wind"}]), "Load case 2 is now called Wind"),
    ("a bigger force", BASE, step(loads=[force("TIP", [0, 0, -600])]), "Force on Tip 500 N -> 600 N"),
    ("a turned force", BASE, step(loads=[force("TIP", [500, 0, 0])]), "Force on Tip direction -Z -> +X"),
    ("a second force", BASE, step(loads=BASE["loads"] + [force({"faces": [8, 9]}, [0, 40, 0])]), "Force 40 N on Faces 8, 9 added"),
    ("no load any more", BASE, step(loads=[]), "Force 500 N on Tip removed"),
    ("no support any more", BASE, step(bcs=[]), "Fixed support on Face 3 removed"),
    ("a support on one more face", BASE, step(bcs=[{"region": {"faces": [3, 4]}, "dofs": [1, 2, 3]}]), "Fixed support Face 3 -> Faces 3, 4"),
    ("a support that lets go", BASE, step(bcs=[{"region": "NS_1", "dofs": [1, 2]}]), "Fixed support on Face 3 is now a displacement; Displacement on Face 3 held directions X Y Z -> X Y"),
    ("another material", BASE, step(material={"name": "A36"}), "Material 6061-T6 -> A36"),
    ("a number of the material", BASE, step(material={"name": "6061-T6", "yield_MPa": 240}), "Yield strength 276 MPa -> 240 MPa"),
    ("a finer mesh", BASE, step(mesh={"size_mm": 2}), "Element size 3 mm -> 2 mm"),
    ("another analysis", BASE, step(analysis="modal", modes=6), "Analysis Static stress -> Natural frequencies; Number of frequencies set to 6"),
    ("the values every stress run measures", BASE, step(loads=BASE["loads"] + [force({"faces": [8]}, [0, 40, 0])], probes=USUAL), "Force 40 N on Face 8 added"),
    ("and nothing but those", BASE, step(probes=USUAL), "The highest stress and the largest movement are measured"),
    ("a first setup", {}, BASE, "Material set to 6061-T6; Fixed support on Face 3 added; Force 500 N on Tip added"),
    ("a file moved into a face", BASE, step(regions={"NS_1": F3, "TIP": {"faces": [7]}}), "Area Tip Face 6 -> Face 7")]:
    t = said(a, b); ok(name, t == want, f"{t!r}, wanted {want!r}" if t != want else t)
a, b = {"analysis": "static", **BASE, "criteria": {"sf_required": 2}}, {**step(loads=[]), "analysis": "modal", "modes": 6}
for who, gone in (("user", False), ("claude", True)):   # the page keeps the loads for the way back, an AI deletes them
    t = events.words(pd, {"setup": a}, {"setup": b}, who=who); ok(f"another analysis by {who}: the load is told as {'removed' if gone else 'nothing'}", ("Force 500 N on Tip removed" in t) == gone and "Natural frequencies" in t, t)
t = events.words(pd, {"params": {"T": 8}, "files": {"cad/part.py": "x"}}, {"params": {"T": 9}, "files": {"cad/part.py": "y"}}); ok("a dimension by its label, a file by what it is", t == "Plate thickness 8 -> 9; Shape script replaced", t)

# every key of contract.py: it comes, changes in every value under it, and goes; none may show as raw data, and no change may be silent
PRE = {"loads": [force("TIP", [1, 0, 0])]}
FULL = {"analysis": "transient", "material": {"name": "own steel", "E_MPa": 2e5, "nu": 0.3, "yield_MPa": 300, "Sut_MPa": 400, "Suc_MPa": 500, "density_t_mm3": 7.8e-9, "z_strength_MPa": 20, "source": "a sheet", "source_date": "2026", "saved_by": "me", "own": True, "brittle": True, "conductivity_W_mK": 40,
            "expansion_per_K": 1e-5, "specific_heat_J_kgK": 460, "damping_ratio": 0.02, "plastic_curve": [[300, 0], [400, 0.1]], "hardening": "isotropic", "hyperelastic": {"model": "neo_hookean", "C10_MPa": 1}, "orthotropic": {"E_MPa": [1, 2, 3]}, "strength_MPa": {"1_tension": 1500, "12_shear": 70}, "direction": [1, 0, 0], "by_temperature": [{"T_C": 20, "E_MPa": 2e5}]},
        "mesh": {"size_mm": 3, "refine": 1.5, "curvature_pts": 16, "split_planes": [{"axis": "z", "at": 0}], "local": [{"faces": [7], "size_mm": 1}], "auto_refine": True, "auto_passes": 2},
        "regions": {"P": {"plane": {"axis": "x", "at": 0}}, "C": {"cylinder": {"center": [0, 0, 0], "axis": "z", "radius": 5}}, "B": {"box": {"x": [0, 1]}}, "Q": {"point": [0, 0, 1]}, "M": {"and": ["P", "B"]}, "E": {"ellipse": {"center": [0, 0], "axis": "z", "a": 3, "b": 2}}, "N": {"not": ["P"]}},
        "bcs": [{"region": "P", "dofs": [1], "name": "foot"}, {"region": "C", "dofs": [1], "cyl": {"axis": "x", "center": [0, 0, 0]}}, {"region": "B", "dofs": [1, 2, 3], "coupling": "kinematic", "at": [0, 0, 9]}, {"region": F3, "dofs": [3], "stiffness_N_per_mm": 100}, {"region": F6, "dofs": [3], "stiffness_N_per_mm3": 2}, {"region": "ALL", "temperature_C": 80}],
        "loads": [{"type": "force", "region": "P", "vector": [0, 0, 5]}, {"type": "distributed", "region": "C", "vector": [1, 2, 3], "curve": [[0, 0], [1, 1]]}, {"type": "pressure", "region": "P", "p_MPa": 2}, {"type": "pressure", "region": "B", "depth": {"density_t_mm3": 1e-9, "axis": "z", "surface": 100}}, {"type": "bearing", "region": "C", "force": [0, 9, 0]},
                  {"type": "remote", "region": "M", "force": [0, 0, 5], "moment": [0, 4000, 0], "at": [1, 2, 3], "coupling": "distributing"}, {"type": "centrifugal", "region": "ALL", "rpm": 3000, "axis": [0, 0, 1], "center": [0, 0, 0]}, {"type": "centrifugal", "omega_rad_s": 30, "body": "PLATE"}, {"type": "gravity", "vector": [0, 0, -9810]}, {"type": "move", "support": "foot", "vector": [0, 0.1, 0]},
                  {"type": "film", "region": "Q", "h_W_m2K": 25, "sink_C": 20}, {"type": "heat_flux", "region": "E", "q_W_m2": 5000}, {"type": "heat_power", "body": "PART", "power_W": 4}, {"type": "base_accel", "accel_g": 2, "direction": [0, 0, 1], "phase_deg": 90}, {"type": "joint", "region": "Q", "force": [0, 0, 5], "moment": [0, 0, 9], "at": [0, 0, 1], "field": "J0.0"}],
        "steps": [{"name": "push", "loads": [force("P", [0, 0, 5])]}, {"name": "pull", "loads": [force("P", [0, 0, -5]), {"type": "pressure", "region": "B", "p_MPa": 1}]}], "combinations": [{"name": "ULS1", "factors": {"push": 1.35, "pull": 1.5}}],
        "probes": {"tip_uz": {"region": "P", "field": "U", "comp": "uz", "reduce": "mean", "step": "push", "time": 0.1}, "f_two": {"field": "F", "mode": 2}}, "convergence": {"probes": ["tip_uz"], "tol_pct": 2}, "checks": [{"probe": "tip_uz", "target": -0.5, "tol_pct": 3, "source": "FL^3/3EI", "basis": {"loads": "abc"}}],
        "criteria": {"stress_probe": "tip_uz", "sf_required": 2, "exclude": ["P", {"region": "C", "distance_mm": 3}], "buckle_required": 3, "T_max_C": 90, "plastic_strain_max": 0.02, "sigma": 3}, "modes": 6, "buckle": 4, "shell": {"thickness_mm": 2, "faces": [1, 2]},
        "mating_parts": [{"name": "PLATE", "step": "inputs/plate.step", "material": {"name": "A36"}, "mesh_scale": 2, "criteria": {"sf_required": 1.5, "exclude": ["P"]}}],
        "connections": [{"name": "J_1", "type": "contact", "a": "P", "b": F3, "friction": 0.15, "adjust": False}, {"type": "bonded", "a": "P", "b": "C", "tol_mm": 0.05}, {"name": "M8_1", "type": "bolt", "head": "P", "thread": "C", "d_mm": 8, "preload_N": 16000, "E_MPa": 2e5}, {"type": "pin", "a": "P", "b": "B", "dofs": [1, 2], "stiffness": 100}],
        "fatigue": {"steps": ["push", "pull"], "Sf_MPa": 97, "Sut_MPa": 310, "sf_required": 1.2}, "fdm": {"build_dir": [0, 0, 1], "z_strength_MPa": 30, "shear_strength_MPa": 10, "sf_required": 1.5}, "optimize": {"params": {"t": [3, 8]}, "objective": "mass", "runs": 12, "limits": [{"probe": "tip_uz", "min": -1.5}]}, "topology": {"volume_fraction": 0.4, "keep": ["P"], "extrude": "z", "cyclic": {"axis": "z", "n": 3, "center": [0, 0, 0]}, "filter_mm": 3},
        "frame": {"nodes": {"A": [0, 0, 0], "B": [0, 0, 9]}, "sections": {"T30": {"tube": {"od_mm": 30, "wall_mm": 2}}}, "members": [{"name": "left", "a": "A", "b": "B", "section": "T30", "pin_a": True}], "supports": [{"node": "A", "dofs": [1, 2, 3]}], "loads": [{"node": "B", "force": [5, 0, 0]}, {"node": "A", "moment": [5, 0, 0]}], "gravity": [0, 0, -9810]},
        "part_solid": "PLATE", "bolts": [{"name": "base_bolts", "support": "foot", "at": [[0, 0, 0]], "size": "M8", "class": {"tensile_MPa": 800, "proof_MPa": 600}, "grip_mm": 20, "friction": 0.2}], "welds": [{"name": "foot_weld", "support": "foot", "leg_mm": 5, "electrode_MPa": 483, "lines": [[[0, 0, 0], [1, 0, 0]], {"circle": {"r": 12}}]}],
        "thermal": {"initial_C": 20, "reference_C": 20}, "time": {"end_s": 1, "dt_s": 0.1, "outputs": 20}, "preload": PRE, "nonlinear": {"plasticity": True, "large_deflection": False, "max_increments": 400}, "harmonic": {"f_min_Hz": 20, "f_max_Hz": 200, "points": 20}, "random": {"direction": [0, 0, 1], "psd_g2_Hz": [[20, 0.01], [80, 0.04]]},
        "shock": {"direction": [1, 0, 0], "spectrum_g": [[20, 1]], "combine": "srss"}, "damping": {"ratio": 0.02, "alpha_per_s": 1, "beta_s": 1e-5, "f1_Hz": 10, "f2_Hz": 90}}
ok("the check has every key of a setup", set(FULL) >= contract._TOP, contract._TOP - set(FULL))
have = {l["type"]: set() for l in FULL["loads"]}; [have[l["type"]].update(l) for l in FULL["loads"]]; ok("and every kind of load with its keys", all(have.get(k, set()) >= v - {"body", "center", "axis"} for k, v in contract.LOAD_KEYS.items()), have)
for n, want in (("mesh", contract._MESH), ("material", {*contract._MAT, *contract._MAT_BASE}), *((k, v[0]) for k, v in contract._BLOCKS.items())): ok(f"and every key of {n}", set(FULL[n]) >= want, want - set(FULL[n]))


def leaves(v, at=()):  # every place in a value that can change, with another value for it
    if isinstance(v, dict):
        for k, x in v.items(): yield (*at, k), None; yield from leaves(x, (*at, k))
    elif isinstance(v, list) and any(isinstance(x, (dict, list)) for x in v):
        for i, x in enumerate(v): yield (*at, i), None; yield from leaves(x, (*at, i))
    else: yield at, (not v if isinstance(v, bool) else v * 2 + 1 if isinstance(v, (int, float)) else v + "x" if isinstance(v, str) else v + v[:1] if v else [1])


def put(S, at, new):
    S = copy.deepcopy(S); x = S
    for k in at[:-1]: x = x[k]
    if new is None: del x[at[-1]]
    else: x[at[-1]] = new
    return S


bad, silent, n = [], [], 0
for k, v in FULL.items():
    base = {"analysis": "static", "bcs": []} if k not in ("analysis", "bcs") else {"mesh": {"size_mm": 3}}; full = {**base, k: v}
    for name, a, b in [("comes", base, full), ("goes", full, base)] + [(".".join(map(str, at)), *p) for at, new in leaves(v, (k,)) for p in ([(full, put(full, at, new))] + [(put(full, at, None), full)] * (new is None))]:
        t = said(a, b); n += 1
        if SHOW: print(f"     {k} {name}: {t}")
        if RAW.search(t) or len(t) > 1500: bad.append((k, name, t[:200]))
        if name == "checks.0.basis" and "basis" not in a["checks"][0]: continue  # the server's own note of what a known value was worked out for, not a change of the user's
        if not t.strip() or "none changed" in t or t.startswith("Material numbers from"): silent.append((k, name, t))
ok(f"{n} changes over every key: never raw data, never a key", not bad, f"{len(bad)}: {bad[:12]}"); ok("and none is silent", not silent, f"{len(silent)}: {silent[:8]}")
t = said({"bcs": []}, {"bcs": [], "new_block_mm": {"some_list": [{"a_b": [1, {"c": 2}]}]}, "new_number_MPa": 4}); ok("a key that is new gets a name of its own", not RAW.search(t) and "New number set to 4 MPa" in t, t)
sys.exit(fails > 0)
