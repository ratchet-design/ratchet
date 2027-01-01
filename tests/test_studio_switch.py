"""One part, many analyses (console/static/studio/switch.js): another analysis and back gives the setup from before, with what was edited in between. Run from app/: python tests/test_studio_switch.py   (needs node)"""
import json, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
JS = """
import * as M from './console/static/fea-model.js'; import { change } from './console/static/studio/switch.js'; import { clashes } from './console/static/studio/offers.js';
const S = JSON.parse(process.argv[1]), geo = (r) => ({ PIVOT: { axis: 'x', mid: [4, 20, 20], flat: false } })[r] || null, out = [], sort = (x) => (Array.isArray(x) ? x.map(sort) : x && typeof x === 'object' ? Object.fromEntries(Object.keys(x).sort().map((k) => [k, sort(x[k])])) : x);
const same = (a, b) => JSON.stringify(sort(M.toEngine(M.normalize(a)))) === JSON.stringify(sort(M.toEngine(M.normalize(b)))), t = (n, ok, got) => out.push([n, !!ok, ok ? '' : JSON.stringify(got)]);
const go = (s, was, ...ids) => { let r = { setup: M.normalize(s), all: was }; for (const id of ids) r = change(r.setup, id, r.all && JSON.parse(JSON.stringify(r.all)), { geo }); return r; };
let r = go(S, null, 'modal'); t('frequencies: the pin is a round hole that turns', r.setup.bcs[0].cyl && !r.setup.bcs[0].coupling && r.setup.modes === 6 && !r.setup.criteria && !r.setup.steps, r.setup);
t('frequencies: it says where the load cases went', change(M.normalize(S), 'modal', null, { geo }).told.some((x) => /need no load cases. Your 2 are kept/.test(x)), change(M.normalize(S), 'modal', null, { geo }).told);
for (const way of [['modal', 'static'], ['buckle', 'static'], ['modal', 'buckle', 'static'], ['modal', 'static', 'buckle', 'modal', 'static']]) { const b = go(S, null, ...way); t(`${way.join(', ')}: the setup from before`, same(b.setup, S), b.setup); }
const one = go(S, null, 'modal'); one.setup.bcs[0].name = 'axle'; one.setup.bcs.push({ name: 'extra', region: 'DAMPER', dofs: [1] }); one.setup.material.E_MPa = 70000; one.setup.modes = 9; one.setup.bcs.splice(1, 1); let b = change(one.setup, 'static', one.all, { geo }).setup;
t('a new name, a new support, a support taken away and a material stay', b.bcs.length === 2 && b.bcs[0].name === 'axle' && b.bcs[0].coupling && b.bcs[1].name === 'extra' && b.material.E_MPa === 70000 && b.steps?.length === 2, b);
b = change(b, 'modal', change(one.setup, 'static', one.all, { geo }).all, { geo }).setup; t('and the number of frequencies is kept for the next time', b.modes === 9, b);
const held = go(S, null, 'modal'); held.setup.bcs[0] = { ...held.setup.bcs[0], dofs: [1, 2, 3] }; delete held.setup.bcs[0].cyl; b = change(held.setup, 'static', held.all, { geo }).setup; t('another way to hold, chosen on purpose, counts everywhere', !b.bcs[0].coupling && b.bcs[0].dofs.length === 3 && !b.bcs[0].cyl, b.bcs);
const load = go(S, null, 'buckle'); load.setup.loads[0].vector = [0, 0, -7]; b = change(load.setup, 'static', load.all, { geo }).setup; t('a load changed in buckling is changed in its load case, the other case is not', b.steps[0].loads[0].vector[2] === -7 && b.steps[1].loads[0].vector[2] === 50 && !b.loads?.length, b);
const step = go(S, null, 'modal', 'static'), back = go(S, null, 'modal'); t('a step back in History to the frequencies still knows the way', same(change(back.setup, 'static', step.all, { geo }).setup, S), 0);
const moved = go(S, null, 'modal'); b = change(moved.setup, 'static', moved.all, { geo: () => ({ axis: 'x', mid: [9, 9, 9], flat: false }) }).setup; t('and a hole that moved in between', same(b, S), b);
const ai = { ...M.normalize({ analysis: 'modal', material: S.material, bcs: [{ region: { faces: [1] }, dofs: [1, 2, 3] }] }), modes: 6 }; r = change(ai, 'static', null, { geo, need: 2 }); t('a part only ever set up for frequencies gets a stress, a needed factor and a word', r.setup.probes.vm_max && r.setup.criteria.sf_required === 2 && r.told.length === 1 && !r.setup.modes, r);
// heat, shaking and time: each reads its own share, and gives the rest back
const NEW = ['nonlinear', 'thermal', 'thermal_stress', 'harmonic', 'random', 'shock', 'transient']; for (const id of NEW) { const b = go(S, null, id, 'static'); t(`${id} and back: the setup from before`, same(b.setup, S), b.setup); }
b = go(S, null, ...NEW, 'modal', 'buckle', 'static'); t('through all of them and back', same(b.setup, S), b.setup);
let q = go(S, null, 'thermal'); t('heat reads no force and no plain support', !q.setup.loads.length && !q.setup.bcs.length && !q.setup.criteria && q.setup.probes.T_max, q.setup);
q.setup.bcs.push({ name: 'warm', region: 'TIP', temperature_C: 80 }); q.setup.loads.push({ type: 'film', region: 'DAMPER', h_W_m2K: 10, sink_C: 20 }); b = change(q.setup, 'thermal_stress', q.all, { geo }); t('thermal stress reads the heat and the first load case', b.setup.bcs.length === 3 && b.setup.loads.length === 2 && b.told.some((x) => /one load case/.test(x)) && b.setup.criteria.sf_required === 1.7, b);
b = change(b.setup, 'static', b.all, { geo }); t('and the stress run is as before', same(b.setup, S), b.setup); b = change(b.setup, 'thermal', b.all, { geo }); t('while the heat is still there', b.setup.bcs.length === 1 && b.setup.bcs[0].temperature_C === 80 && b.setup.loads.length === 1, b.setup);
const both = { ...S, analysis: 'thermal_stress', steps: undefined, fatigue: undefined, loads: [], bcs: [{ name: 'foot', region: 'TIP', dofs: [1, 2, 3], temperature_C: 50 }] }; q = go(both, null, 'thermal'); t('a held and warm face is only warm in the heat run', !q.setup.bcs[0].dofs && q.setup.bcs[0].temperature_C === 50, q.setup.bcs); q.setup.bcs = []; b = change(q.setup, 'thermal_stress', q.all, { geo }).setup; t('its warmth taken away there, it still holds', b.bcs.length === 1 && b.bcs[0].dofs.length === 3 && b.bcs[0].temperature_C == null, b.bcs);
q = go(S, null, 'transient'); q.setup.loads[0].curve = [[0, 0], [0.01, 1]]; b = change(q.setup, 'static', q.all, { geo }); t('a course over time is no part of the stress run', !b.setup.steps[0].loads[0].curve, b.setup.steps); b.setup.steps[0].loads[0].vector = [0, 0, -9]; b = change(b.setup, 'transient', b.all, { geo }).setup; t('but is there again over time, with the force changed in between', b.loads[0].curve?.length === 2 && b.loads[0].vector[2] === -9, b.loads);
q = go(S, null, 'nonlinear'); t('beyond yield it is the lasting stretch that is judged', q.setup.analysis === 'static' && q.setup.nonlinear.plasticity && q.setup.criteria.plastic_strain_max === 0.01 && !q.setup.criteria.sf_required && q.setup.steps.length === 2, q.setup);
q = go({ ...S, fdm: { build: 'z' } }, null, 'random', 'static'); t('settings only the plain analyses take come back', q.setup.fdm?.build === 'z' && !go({ ...S, fdm: { build: 'z' } }, null, 'random').setup.fdm, q.setup.fdm);
// what a menu greys: a part whose faces start at 2 (a moved face renumbers them) refuses the example's face 1, and no row may be grey for that
const ids = [2, 3, 4, 5], bar = { ...S, steps: undefined, fatigue: undefined, loads: [], bcs: [{ name: 'foot', region: 'FOOT', dofs: [1, 2, 3] }], regions: { FOOT: { faces: [2] } } }, facesIn = (x) => (x && typeof x === 'object' ? Object.entries(x).flatMap(([k, v]) => (k === 'faces' && Array.isArray(v) ? v : facesIn(v))) : []); console.warn = () => {};
const asked = []; const engine = async (x) => { asked.push(...facesIn(x)); const bad = facesIn(x).filter((f) => !ids.includes(f)); return [...(bad.length ? [`a selected region: unknown face id(s) [${bad}]; the part's face ids are 2..5 (inspect_part lists them)`] : []), ...(x.connections?.some((c) => c.type === 'pin') ? ['a pin does not work here'] : [])]; };
for (const what of ['support', 'load', 'connection', 'picker']) { asked.length = 0; const no = await clashes(what, M.normalize(structuredClone(bar)), { geo, faces: ids }, engine); t(`${what}: the example takes faces the part has, only a real clash is grey`, asked.length && asked.every((f) => ids.includes(f)) && JSON.stringify(Object.keys(no)) === (what === 'connection' ? '["pin"]' : '[]'), [no, [...new Set(asked)]]); }
const lost = await clashes('load', M.normalize(structuredClone(bar)), { geo, faces: [7, 8] }, engine); t('an answer about the example itself greys nothing', !Object.keys(lost).length, lost);
console.log(JSON.stringify(out));
"""
S = {"analysis": "static", "material": {"name": "4130", "E_MPa": 205000, "nu": 0.29, "yield_MPa": 460, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 5, "refine": 1.5}, "regions": {"PIVOT": {"faces": [12]}, "DAMPER": {"faces": [13]}, "TIP": {"faces": [3]}},
     "bcs": [{"name": "pivot", "region": "PIVOT", "dofs": [1, 2, 3, 5, 6], "coupling": "kinematic", "at": [4, 20, 20]}, {"name": "damper", "region": "DAMPER", "dofs": [2]}],
     "steps": [{"name": "push", "loads": [{"type": "distributed", "region": "TIP", "vector": [0, 0, -50]}]}, {"name": "pull", "loads": [{"type": "distributed", "region": "TIP", "vector": [0, 0, 50]}]}],
     "probes": {"vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max", "step": "push"}}, "fatigue": {"steps": ["push", "pull"], "sf_required": 1.5}, "criteria": {"stress_probe": "vm_max", "sf_required": 1.7, "exclude": ["TIP"]}, "convergence": {"probes": ["vm_max"], "tol_pct": 3}}


def main():
    if not shutil.which("node"): print("SKIP: no node here"); return 0
    r = subprocess.run(["node", "--input-type=module", "-e", JS, json.dumps(S)], cwd=HERE, capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode: print("FAIL it runs:", r.stderr[-1500:]); return 1
    rows = json.loads(r.stdout.strip().splitlines()[-1])
    for n, good, got in rows: print(("PASS " if good else "FAIL ") + n + ("" if good else f": {got[:900]}"))
    bad = [n for n, good, _ in rows if not good]; print(f"{len(bad)} failed" if bad else "all passed"); return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
