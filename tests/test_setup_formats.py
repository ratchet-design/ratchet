"""contract.check_setup: the setup keys of CONTRACT.md "More analyses". Every stored setup passes, a right setup of each new analysis has no
problem, a wrong key or value gives a message that names it, and what is not built is refused with one sentence."""
import copy, glob, json, os, sys
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import contract, materials

stored = {}
for p in glob.glob(os.path.join(HERE, "parts", "*", "setup*.json")):
    S = json.load(open(p, encoding="utf-8")); S["material"] = materials.fill(S.get("material", {})); stored[p] = contract.check_setup(S)
check(f"stored setups ({len(stored)}) mean what they meant", stored and all(r == [] for r in stored.values()), {p: r for p, r in stored.items() if r != []})

full = {**materials.fill("A36"), "conductivity_W_mK": 50, "expansion_per_K": 1.2e-5, "specific_heat_J_kgK": 470, "damping_ratio": 0.02, "plastic_curve": [[250, 0], [300, 0.05]]}
base = {"material": full, "mesh": {"size_mm": 3}, "regions": {"A": {"plane": {"axis": "x", "at": 0}}, "B": {"plane": {"axis": "x", "at": 100}}}, "bcs": [{"region": "A", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "B", "vector": [0, 0, -5]}]}
P = {"p": {"region": "B", "field": "U", "comp": "uz", "reduce": "mean"}}
good = {
 "thermal steady": {**base, "analysis": "thermal", "bcs": [{"region": "A", "temperature_C": 100}], "loads": [{"type": "film", "region": "B", "h_W_m2K": 25, "sink_C": 20}], "probes": {"t": {"region": "B", "field": "T", "comp": "T", "reduce": "max"}}, "criteria": {"T_max_C": 120}},
 "heat by film only, no bcs, no E": {**{k: v for k, v in base.items() if k != "bcs"}, "analysis": "thermal", "material": {"name": "own", "conductivity_W_mK": 200}, "loads": [{"type": "film", "region": "B", "h_W_m2K": 25, "sink_C": 20}, {"type": "film", "region": "A", "h_W_m2K": 50, "sink_C": 90}], "probes": {"t": {"region": "B", "field": "T", "comp": "T", "reduce": "max"}}, "criteria": {}},
 "thermal transient": {**base, "analysis": "thermal", "time": {"end_s": 60, "dt_s": 2, "outputs": [10, 60]}, "bcs": [{"region": "A", "temperature_C": [[0, 20], [5, 100]]}], "loads": [{"type": "heat_power", "body": "PART", "power_W": 5, "curve": [[0, 0], [1, 1]]}], "probes": {"t": {"region": "B", "field": "T", "comp": "T", "reduce": "max", "time": "max"}}},
 "thermal stress": {**base, "analysis": "thermal_stress", "thermal": {"reference_C": 20}, "bcs": [{"region": "A", "dofs": [1, 2, 3], "temperature_C": 100}], "loads": base["loads"] + [{"type": "film", "region": "B", "h_W_m2K": 25, "sink_C": 20}], "probes": P},
 "preloaded modal": {**base, "analysis": "modal", "modes": 4, "preload": {"loads": base["loads"]}},
 "harmonic": {**base, "analysis": "harmonic", "modes": 6, "harmonic": {"f_min_Hz": 10, "f_max_Hz": 2000}, "damping": {"ratio": 0.02}, "loads": [{"type": "base_accel", "accel_g": 1, "direction": [0, 0, 1], "phase_deg": 90}], "probes": {"a": {"region": "B", "field": "A", "comp": "az", "reduce": "mean"}}},
 "random": {**base, "analysis": "random", "modes": 6, "random": {"direction": [0, 0, 1], "psd_g2_Hz": [[20, 0.01], [2000, 0.01]]}, "loads": [], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5, "sigma": 3}},
 "shock": {**base, "analysis": "shock", "modes": 6, "shock": {"direction": [0, 0, 1], "spectrum_g": [[10, 5], [2000, 50]], "combine": "srss"}, "loads": []},
 "plastic": {**base, "nonlinear": {"plasticity": True}, "probes": {"e": {"region": "ALL", "field": "PE", "comp": "peeq", "reduce": "max"}}, "criteria": {"plastic_strain_max": 0.01}},
 "large": {**base, "nonlinear": {"large_deflection": True, "max_increments": 1000}},
 "rubber": {**base, "material": {"name": "r", "hyperelastic": {"model": "ogden", "constants": {"mu_MPa": [0.6, 0.01], "alpha": [1.3, 5]}}}},
 "transient": {**base, "analysis": "transient", "time": {"end_s": 0.1, "dt_s": 1e-4}, "damping": {"ratio": 0.02, "f1_Hz": 50, "f2_Hz": 500}, "loads": [{**base["loads"][0], "curve": [[0, 0], [0.01, 1]]}], "probes": P},
 "ortho": {**base, "material": {**full, "orthotropic": {"E_MPa": [135000, 10000, 10000], "nu": [0.3, 0.3, 0.45], "G_MPa": [5000, 5000, 3500]}, "direction": {"x": [1, 0, 0], "y": [0, 1, 0]}}},
 "temps": {**base, "analysis": "thermal_stress", "bcs": [{"region": "A", "dofs": [1, 2, 3], "temperature_C": 100}], "loads": [], "material": {**full, "by_temperature": [{"T_C": 20, "E_MPa": 2e5}, {"T_C": 300, "E_MPa": 1.8e5}]}},
 "yield by temperature only": {**base, "analysis": "thermal_stress", "bcs": [{"region": "A", "dofs": [1, 2, 3], "temperature_C": 100}], "material": {**{k: v for k, v in full.items() if k != "yield_MPa"}, "by_temperature": [{"T_C": 20, "yield_MPa": 350}, {"T_C": 300, "yield_MPa": 200}]}, "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}},
 "curves by temperature": {**base, "analysis": "thermal_stress", "nonlinear": {"plasticity": True}, "bcs": [{"region": "A", "dofs": [1, 2, 3], "temperature_C": 100}], "material": {**{k: v for k, v in full.items() if k not in ("yield_MPa", "plastic_curve")}, "by_temperature": [{"T_C": 20, "plastic_curve": [[250, 0], [300, 0.05]]}, {"T_C": 300, "plastic_curve": [[180, 0]]}]}, "criteria": {"plastic_strain_max": 0.01}},
 "bodies": {**base, "part_solid": 1, "mating_parts": [{"name": "LID", "solid": 2, "material": full, "criteria": {"sf_required": 1.5}}]},
}
for k, s in good.items():
    e = contract.check_setup(s); check(f"{k} has no problem", e == [], e)


S = {**copy.deepcopy(base), "probes": {"p": {**P["p"], "region": "all"}}}
contract.upper_all(S)
check('"all" is "ALL"', S["probes"]["p"]["region"] == "ALL", S["probes"])


def ch(k, f): s = copy.deepcopy(good[k]); f(s); return s


for name, s, want in (
    ('film without h', ch("thermal steady", lambda s: s["loads"][0].pop("h_W_m2K")), 'film needs h_W_m2K'),
    ('wrong load key', ch("thermal steady", lambda s: s["loads"][0].update(h=3)), 'unknown key "h"; a film load takes h_W_m2K'),
    ('unknown key', {**base, "combine": True}, 'unknown key "combine"; a setup takes'),
    ('unknown key in a step', {**base, "loads": [], "steps": [{"name": "s1", "loads": base["loads"], "combine": True}]}, 'unknown key "combine"'),
    ('misspelled criteria key', {**base, "criteria": {"sf_requird": 2}}, 'did you mean "sf_required"'),
    ('unknown mesh key', {**base, "mesh": {"size": 3}}, 'unknown key "size"'),
    ('unknown probe key', {**base, "probes": {"p": {**P["p"], "reducer": "max"}}}, 'unknown key "reducer"'),
    ('misspelled block', ch("thermal steady", lambda s: s.update(tme={})), 'did you mean "time"'),
    ('missing conductivity', ch("thermal steady", lambda s: s.update(material={k: full[k] for k in ("E_MPa", "nu", "density_t_mm3")})), 'thermal needs material.conductivity_W_mK'),
    ('misspelled material key', ch("thermal steady", lambda s: s["material"].update(conductivity_W_mk=5)), 'did you mean "conductivity_W_mK"'),
    ('a material key in the user\'s own words', ch("thermal steady", lambda s: s["material"].update({"yield": 100})), 'unknown key "yield"; a material takes'),
    ('dofs in thermal', ch("thermal steady", lambda s: s["bcs"][0].update(dofs=[1])), 'takes region, temperature_C and name, not dofs'),
    ('no fixed temperature', ch("thermal steady", lambda s: s.update(bcs=[], loads=[])), 'no fixed level'),
    ('harmonic without modes', ch("harmonic", lambda s: s.pop("modes")), 'harmonic needs modes >= 1'),
    ('wrong block key', ch("harmonic", lambda s: s["harmonic"].update(fmin=3)), '"harmonic": unknown key "fmin"; it takes f_max_Hz, f_min_Hz, points'),
    ('wrong load type', ch("harmonic", lambda s: s["loads"].append({"type": "centrifugal", "rpm": 3, "axis": [0, 0, 1]})), 'a centrifugal load does not go into a harmonic analysis'),
    ('loads in random', ch("random", lambda s: s["loads"].append(base["loads"][0])), 'takes no loads'),
    ('falling PSD table', ch("random", lambda s: s["random"].update(psd_g2_Hz=[[20, 1], [10, 1]])), 'random.psd_g2_Hz must be a table'),
    ('curves by temperature in a run that does not read them', {**{k: v for k, v in ch("curves by temperature", lambda s: None).items() if k != "analysis"}, "bcs": base["bcs"]}, 'read by a thermal_stress analysis only, not by static'),
    ('curves by temperature on a fibre material', ch("curves by temperature", lambda s: s["material"].update(orthotropic=good["ortho"]["material"]["orthotropic"])), 'cannot yield, so remove its plastic_curve'),
    ('plastic curve not from 0', ch("plastic", lambda s: s["material"].update(plastic_curve=[[250, 0.1], [300, 0.2]])), 'must start at plastic strain 0'),
    ('too many increments', ch("large", lambda s: s["nonlinear"].update(max_increments=5000)), 'max_increments must be a whole number from 10 to 1000'),
    ('misspelled nonlinear', ch("large", lambda s: s.update(non_linear=s.pop("nonlinear"))), 'did you mean "nonlinear"'),
    ('transient without time', ch("transient", lambda s: s.pop("time")), 'transient needs "time"'),
    ('transient damping', ch("transient", lambda s: s.update(damping={"ratio": 0.02})), 'f1_Hz and f2_Hz'),
    ('unknown rubber model', ch("rubber", lambda s: s["material"]["hyperelastic"].update(model="neo")), 'must be one of neo_hookean'),
    ('impossible orthotropic', ch("ortho", lambda s: s["material"]["orthotropic"].update(nu=[2, 2, 2])), 'cannot belong to a real material'),
    ('film in static', {**base, "loads": [{"type": "film", "region": "B"}]}, 'does not go into a static analysis'),
    ('temperature in static', {**base, "bcs": [{"region": "A", "temperature_C": 3}]}, 'needs a thermal or thermal_stress analysis'),
    ('T_max_C in static', {**base, "criteria": {"T_max_C": 3}}, 'unknown key "T_max_C"'),
    ('block of another analysis', {**base, "time": {"end_s": 1, "dt_s": 1}}, 'only read by the analyses'),
):
    e = contract.check_setup(s); check(name, any(want in x for x in e), e)

for ty, l, why in (("gravity", {"type": "gravity", "vector": [0, 0, -9810]}, "material that is removed"), ("centrifugal", {"type": "centrifugal", "rpm": 3000, "axis": [1, 0, 0]}, "material that is removed"), ("move", {"type": "move", "support": "s", "vector": [0, 0, 1]}, "weakest layout")):
    s = {**base, "bcs": [{**base["bcs"][0], "name": "s"}], "loads": [*base["loads"], l]}; e = contract.check_setup({**s, "topology": {"volume_fraction": 0.5}})
    check(f"no layout with a {ty} load, and why; the load alone is right", contract.check_setup(s) == [] and len(e) == 1 and f"topology does not support {ty} loads" in e[0] and why in e[0], (contract.check_setup(s), e))

sys.exit(1 if FAIL else 0)
