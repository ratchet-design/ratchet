import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import * as M from '../static/fea-model.js';

const here = fileURLToPath(new URL('../static', import.meta.url));
const load = (p) => JSON.parse(readFileSync(join(here, '../../parts', p, 'setup.json'), 'utf8'));
const msgs = (s, id) => M.validate(s).filter((v) => v.nodeId === id);

// defaults
// a part whose material is known: the server hands over the library's row (brief_material)
const LIB = (k) => ({ ...M.MATERIALS[k], key: M.MATERIALS[k].lib, name: M.MATERIALS[k].name });
const start = (c = {}) => M.defaultSetup({ briefMaterial: LIB(c.brief?.material === '6061-T6' ? 'al_6061_t6' : 'structural_steel'), ...c });
const d = start({ props: { bbox: [[0, 0, 0], [100, 30, 10]] }, brief: { material: '6061-T6', sf_required: 2 } });
assert.equal(d.analysis, 'static');
assert.equal(d.material.E_MPa, 68900);
assert.equal(d.mesh.size_mm, 3.5); // diag 104.7 / 30 = 3.49
assert.equal(d.criteria.sf_required, 2);
assert.deepEqual(d.convergence, { probes: ['vm_max', 'umax'], tol_pct: 5 }); // r7 F9: the SF stress probe is a convergence probe
assert.ok(d.probes.vm_max && d.probes.umax);
assert.equal(start({}).mesh.size_mm, 5);
// nobody but the user, or the brief by a name the library knows, picks a material: without the library's row it stays open
for (const material of [undefined, 'brass', '316 stainless steel', '2024 aluminum']) { const n = M.defaultSetup({ brief: { material } }); assert.ok(!('material' in n), String(material)); assert.ok(msgs(n, 'material').some((v) => v.msg === 'Choose a material first' && v.incomplete)); assert.ok(!('material' in M.normalize(n)) && n.criteria.sf_required === 1.5); }
assert.ok(!('material' in M.insert(start({}), 'mating_part', { mating: 'pin' }).setup.mating_parts[0]));

const cs = load('cantilever-01');
const csConv = { ...cs, convergence: { ...cs.convergence, probes: [...cs.convergence.probes, 'vm_max'] } }; // its SF stress is mesh-checked
// r7 F9: a safety factor whose stress probe is not a convergence probe is flagged before the solve (the engine says the same after it)
assert.match(msgs(cs, 'criteria').map((v) => v.msg).join(' '), /not mesh-checked/);
assert.deepEqual(msgs(csConv, 'criteria'), []);
// r7 F8: a new Force does not start on the face the Fixed Support just took (the 3D selection still holds it); other faces it keeps
{
  const fx = M.insert(start({}), 'fixed', { faces: [6] }).setup;
  assert.equal(M.insert(fx, 'force', { faces: [6] }).setup.loads.at(-1).region, null);
  assert.deepEqual(M.insert(fx, 'force', { faces: [2] }).setup.loads.at(-1).region, { faces: [2] });
}
// r7 F10: the Safety Factor's Stress probe list offers stress probes only
{
  const d0 = start({ brief: { material: '6061-T6' } });
  const sp = M.details(d0, 'criteria').groups.flatMap((g) => g.rows).find((r) => r.key === 'criteria.stress_probe');
  assert.ok(sp && !sp.options.some((o) => o.value === 'umax'), JSON.stringify(sp?.options));
}
// Brake 17 / Rocker 20: a real rocker results.json (push and rest steps) shows its equilibrium reactions in Solution details, full and quick
const rocker = JSON.parse(readFileSync(join(here, '../../parts', 'loop-f-rocker-arm-01', 'results.json'), 'utf8'));
const rfRows = (r) => M.details(start({}), 'solution', { results: r }).groups.find((g) => g.title.startsWith('Last solve')).rows;
const rfFull = rfRows(rocker).find((x) => x.key === 'out.rf');
assert.ok(rfFull && Array.isArray(rfFull.value) && rfFull.value[2] === -5000, 'rocker reaction force from the push step');
assert.equal(rfFull.label, 'Reaction force (push)');
const rfQuick = rfRows({ coarseOnly: true, levels: { coarse: rocker.levels.fine }, sf: { value: 2 } }).find((x) => x.key === 'out.rf');
assert.deepEqual(rfQuick.value, rfFull.value, 'quick solve reaction force matches the full run');
assert.ok(rfRows(rocker).find((x) => x.key === 'out.rm'), 'reaction moment row present');

// details on every node of both setups: no throw, has title
for (const [f, ids] of [['cantilever-01', ['model', 'geometry', 'geometry/part', 'material', 'ns', 'ns/ROOT', 'connections', 'mesh', 'analysis', 'settings', 'bc/0', 'load/0', 'solution', 'solinfo', 'probe/tip_uz', 'criteria', 'convergence', 'result/vm']], ['conn-bolt-01', ['geometry/mp/0', 'conn/0', 'conn/1', 'step/0', 'step/1', 'step/0/load/0', 'step/1/load/0', 'fatigue']]])
  for (const id of ids) {
    const dt = M.details(load(f), id, { props: { volume_mm3: 1000 } });
    assert.ok(dt.title && Array.isArray(dt.groups) && Array.isArray(dt.actions), id);
  }

// insert force with faces -> clean
let r = M.insert(start({}), 'force', { faces: [3, 4] });
assert.equal(r.nodeId, 'load/0');
assert.deepEqual(r.setup.loads[0].region, { faces: [3, 4] });
// clean apart from the value still to type (r14 F8: a new Force starts at 0, not a made-up 100 N)
assert.deepEqual(msgs(r.setup, 'load/0').map((v) => v.msg), ['Load is zero: enter a value in any X, Y or Z box (a minus sign reverses the direction). For several load cases, use Analysis Settings > Add load case']);
assert.equal(msgs(M.setProp(r.setup, 'load/0', 'vector', [0, 0, -100]), 'load/0').length, 0);
r = M.insert(start({}), 'force');
assert.ok(msgs(r.setup, r.nodeId).some((v) => v.msg.startsWith('No geometry selected') && v.level === 'error'));
{
  // Materials: a row opens its body's material
  const cs2 = load('conn-bolt-01');
  assert.equal(M.details(cs2, 'material/part').title, 'Material');   // the row opens the Materials details
  assert.equal(M.details(cs2, 'material/mp/0').title, cs2.mating_parts[0].name);   // a mating row opens that part's details
}

// steps (UX-935): with no loads the first Load case click adds ONE case; with existing loads they are wrapped into Load case 1 plus one new case
r = M.insert(start({}), 'step');
assert.deepEqual(r.setup.steps.map((x) => x.name), ['Load case 1']);
assert.equal(r.setup.steps[0].loads.length, 0);
assert.equal(r.nodeId, 'step/0');
assert.equal(M.insert(r.setup, 'step').nodeId, 'step/1');
let s =M.insert(start({}), 'force', { faces: [1] }).setup;
r = M.insert(s, 'step');
assert.equal(r.nodeId, 'step/1');
assert.deepEqual(r.setup.steps.map((x) => x.name), ['Load case 1', 'Load case 2']);
assert.equal(r.setup.steps[0].loads.length, 1);
assert.ok(!('loads' in r.setup));
r = M.insert(r.setup, 'pressure', { faces: [2], nodeId: 'step/0' });
assert.equal(r.nodeId, 'step/0/load/1');
r = M.insert(r.setup, 'pressure', { faces: [2] });
assert.equal(r.nodeId, 'step/1/load/0');
r = M.insert(r.setup, 'step');
assert.equal(r.setup.steps[2].name, 'Load case 3');
r = M.remove(r.setup, 'step/2');
assert.equal(r.setup.steps.length, 2);
const dup = M.duplicate(r.setup, 'step/0/load/0');
assert.equal(dup.nodeId, 'step/0/load/1');
assert.equal(dup.setup.steps[0].loads.length, 3);

// magnitude / direction keep components consistent
s = M.insert(start({}), 'force', { faces: [1] }).setup;
// r14 F8: a new Force with no brief load starts at zero and asks for a value, never a made-up -100 N
assert.deepEqual(s.loads[0].vector || s.loads[0].force, [0, 0, 0]);
assert.ok(M.validate(s).some((x) => x.nodeId === 'load/0' && /Load is zero/.test(x.msg)));
s = M.setProp(s, 'load/0', 'vector', [0, 0, -100]);
let q = M.setProp(s, 'load/0', 'defineBy', 'vector');
let rows = M.details(q, 'load/0').groups.flatMap((g) => g.rows);
assert.equal(rows.find((x) => x.key === 'magnitude').value, 100);
assert.equal(rows.find((x) => x.key === 'direction').value, '-Z');
q = M.setProp(q, 'load/0', 'direction', '+X');
assert.deepEqual(q.loads[0].vector, [100, 0, 0]);
q = M.setProp(q, 'load/0', 'magnitude', 250);
assert.deepEqual(q.loads[0].vector, [250, 0, 0]);
q = M.setProp(q, 'load/0', 'vector', [1, 1, 0]);
rows = M.details(q, 'load/0').groups.flatMap((g) => g.rows);
assert.equal(rows.find((x) => x.key === 'direction').value, 'custom');
q = M.setProp(q, 'load/0', 'magnitude', Math.SQRT2 * 2);
assert.ok(Math.abs(q.loads[0].vector[0] - 2) < 1e-9);
assert.ok(!('defineBy' in M.toEngine(q).loads[0]));
assert.equal(M.setProp(q, 'load/0', 'behavior', 'rigid').loads[0].type, 'force');
assert.equal(s.loads[0].vector[2], -100); // input not mutated

// rename a named selection updates references
const cl = load('cantilever-01');
const rn = M.setProp(cl, 'ns/ROOT', 'name', 'FIXED_END');
assert.ok('FIXED_END' in rn.regions && !('ROOT' in rn.regions));
assert.equal(rn.bcs[0].region, 'FIXED_END');
assert.deepEqual(rn.criteria.exclude, ['FIXED_END']);
assert.equal(M.setProp(cl, 'ns/TOP', 'name', 'TIP').regions.TOP.plane.at, 10); // refused: exists
const rn2 = M.setProp(cl, 'ns/TOP', 'name', 'UPPER');
assert.deepEqual(rn2.regions.MIDTOP.and, ['UPPER', 'BAND']);
assert.equal(M.renamedId('ns/TOP', 'name', 'UPPER'), 'ns/UPPER');
// used named selection cannot be deleted; unused can
assert.ok(M.remove(cl, 'ns/ROOT').error);
assert.ok(M.remove(cl, 'ns/MIDTOP').error);
const ni = M.insert(cl, 'named_selection', { faces: [1] });
assert.ok(M.remove(ni.setup, ni.nodeId).setup);

// removing a probe drops references
const rp = M.remove(cl, 'probe/tip_uz').setup;
assert.ok(!('tip_uz' in rp.probes));
assert.deepEqual(rp.convergence.probes, ['sig_mid']);
assert.equal(rp.checks.length, 1);
const rv = M.remove(cl, 'probe/vm_max').setup;
assert.ok(!('stress_probe' in rv.criteria));
assert.ok(msgs(rv, 'criteria').length > 0);
assert.deepEqual(M.remove(cl, 'bc/0').setup.bcs, []);

// unknown keys round-trip
const odd = { ...cl, optimize: { params: { t: [3, 8] } }, topology: { volume_fraction: 0.4, keep: ['ROOT'] }, future_key: { a: [1, 2] } };
let o = M.setProp(odd, 'mesh', 'mesh.size_mm', 4);
o = M.setProp(o, 'material', 'preset', 'al_6061_t6');
o = M.setProp(o, 'bc/0', 'dofs', [1, 2]);
o = M.setProp(o, 'load/0', 'magnitude', 10);
for (const k of ['optimize', 'topology', 'checks', 'future_key']) assert.deepEqual(o[k], odd[k], k);
assert.equal(o.mesh.size_mm, 4);
assert.equal(o.material.E_MPa, 68900);
assert.deepEqual(odd.mesh, cl.mesh);
const nm = M.normalize({ analysis: 'static', material: { E_MPa: 1, nu: 0.2 }, mesh: { size_mm: 9 } });
assert.equal(nm.mesh.size_mm, 9);
assert.equal(nm.material.E_MPa, 1);
assert.ok(nm.probes.vm_max);
assert.ok(!('criteria' in nm)); // no yield -> no criteria

// validate
assert.ok(msgs(start({}), 'analysis').some((v) => /No supports/.test(v.msg)));
const modal = { ...start({}), analysis: 'modal', modes: 4 };
modal.material = { ...modal.material }; delete modal.material.density_t_mm3;
assert.ok(msgs(modal, 'material').some((v) => /density/i.test(v.msg)));
const cm = { ...load('conn-bolt-01'), analysis: 'modal', modes: 3 };
assert.ok(M.validate(cm).some((v) => v.nodeId === 'conn/0' && /static/.test(v.msg)));
assert.equal(M.validate(load('cantilever-01')).filter((v) => v.level === 'error').length, 0);
assert.equal(M.validate(load('conn-bolt-01')).filter((v) => v.level === 'error').length, 0);
const bad = M.setProp(M.setProp(cl, 'mesh', 'mesh.refine', 1), 'material', 'material.E_MPa', 0);
assert.ok(msgs(bad, 'mesh').length && msgs(bad, 'material').length);
assert.ok(M.validate({ ...cl, bcs: [{ region: 'NOPE', dofs: [1, 2, 3] }] }).some((v) => /Unknown region/.test(v.msg)));
assert.ok(M.validate({ ...cl, fatigue: { Sf_MPa: 1, Sut_MPa: 2 } }).some((v) => v.nodeId === 'fatigue' && /2 load cases/.test(v.msg)));
const zero = M.setProp(M.insert(cl, 'force', { faces: [1] }).setup, 'load/1', 'vector', [0, 0, 0]);
assert.ok(M.validate(zero).some((v) => v.nodeId === 'load/1' && v.level === 'warn'));

// every insert kind works and validates without throwing
for (const { kind } of M.INSERTS) {
  const x = M.insert(start({}), kind, { faces: [5] });
  assert.ok(x.nodeId, kind);
  assert.ok(M.details(x.setup, x.nodeId).title, kind);
  assert.ok(M.duplicate(x.setup, x.nodeId).nodeId, kind);
}
{ // Named Selection type switch: faces -> box -> back, JSON row edits the box
  const ns = M.insert(start({}), 'named_selection', { faces: [2] });
  let t = M.setProp(ns.setup, ns.nodeId, 'kind', 'box');
  assert.deepEqual(t.regions.NS_1, { box: { x: [0, 10], y: [0, 10], z: [0, 10] } }); // never a zero-size box
  assert.deepEqual(M.setProp(ns.setup, ns.nodeId, 'kind', 'box', [[0, 1, 2], [8, 90, 80]]).regions.NS_1, { box: { x: [0, 8], y: [1, 90], z: [2, 80] } });
  assert.deepEqual(M.setProp(ns.setup, ns.nodeId, 'kind', 'box', [[-3.3306690738754696e-15, 5, 5], [8.000000000000004, 95, 85]]).regions.NS_1.box.x, [0, 8]); // bbox float noise rounded
  assert.equal(M.details(t, ns.nodeId).groups[0].rows.find((r) => r.key === 'kind').type, 'select');
  { // supports and remote loads get a Name row; blank deletes the name
    let b = M.insert(start({}), 'remote_disp'), nm = (st) => M.details(st, b.nodeId).groups.flatMap((g) => g.rows).find((r) => r.key === 'name');
    assert.ok(nm(b.setup));
    b = { ...b, setup: M.setProp(b.setup, b.nodeId, 'name', 'pivot') };
    assert.equal(M.toEngine(b.setup).bcs[0].name, 'pivot');
    assert.equal(M.setProp(b.setup, b.nodeId, 'name', '').bcs[0].name, undefined);
  }
  t = M.setProp(t, ns.nodeId, 'json', '{"box":{"y":[0,6]}}');
  assert.deepEqual(t.regions.NS_1, { box: { y: [0, 6] } });
  assert.deepEqual(M.setProp(t, ns.nodeId, 'kind', 'faces').regions.NS_1, { faces: [] });
}
assert.equal(M.scopeText({ faces: [3] }), 'Face 3');
assert.equal(M.scopeText({ faces: [3, 4, 5] }), '3 Faces');
assert.equal(M.scopeText('ROOT'), 'Named Selection: ROOT');
assert.equal(M.scopeText('ALL'), 'All bodies');
assert.equal(M.scopeText({ plane: { axis: 'x', at: 0 } }), 'Plane x = 0');
assert.equal(M.scopeText(null), 'No selection');

// a saved setup keeps exactly its probes; default probes only appear when there are none
assert.deepEqual(Object.keys(M.normalize({ analysis: 'static', probes: { a: { region: 'ALL', field: 'S', comp: 'mises', reduce: 'max' } } }).probes), ['a']);
assert.deepEqual(Object.keys(M.normalize({ analysis: 'static' }).probes), ['vm_max', 'umax']);

// solve numbers show in the Details of the probe, safety factor, fatigue, convergence and solution nodes
{
  const s = start({}), vals = (id, results) => M.details(s, id, { results }).groups.filter((g) => g.title === 'Last solve').flatMap((g) => g.rows.map((r) => r.value));
  const results = { pass: true, converged: true, levels: { coarse: { nodes: 10, probes: { umax: 1.5, vm_max: 3 } }, fine: { nodes: 20, probes: { umax: 1.6, vm_max: 3 } } }, change_pct: { umax: 0.5 },
    sf: { value: 1.7176, required: 1.5, pass: true, stress_MPa: 267.8, at: { xyz: [4, 41.87, 39.9] } }, fatigue: { n_min: 1.789, required: 1.2, pass: true } };
  assert.deepEqual(vals('probe/umax', results), [1.5, 1.6, 0.5]);
  assert.equal(vals('result/sf', results)[0], 1.7176);                      // full precision, the UI rounds to 4 figures
  assert.equal(vals('fatigue', results)[0], 1.789);
  assert.deepEqual(vals('solinfo', results), ['10', '20', 1.7176, 1.5, 'built geometry', 1.789, 'yes', 'PASS']);
  // unit kinds ride along so the UI shows the display units
  const rows = (id, r) => M.details(s, id, { results: r }).groups.find((g) => g.title === 'Last solve').rows;
  assert.equal(rows('probe/umax', results)[0].unit, 'len');
  assert.equal(rows('probe/vm_max', results)[0].unit, 'stress');
  assert.equal(rows('result/sf', results).find((x) => x.key === 'out.str').unit, 'stress');
  // quick solve: coarse level only, no pass/fail words, reactions from the last step
  const q = { coarseOnly: true, levels: { coarse: { nodes: 9, probes: { umax: 0.00216 }, equilibrium: { a: { reaction_force: [1, 2, 3] }, b: { reaction_force: [0, 0, -3000], reaction_moment: [1, 2, 3] } } } }, sf: { value: 2.5 } };
  assert.deepEqual(vals('probe/umax', q), ['coarse only (quick solve)', 0.00216]);
  assert.equal(rows('result/sf', q).length, 2);     // mesh note + safety factor, no PASS/FAIL
  assert.deepEqual(rows('solinfo', q).find((x) => x.key === 'out.rf').value, [0, 0, -3000]);
  assert.equal(rows('solinfo', q)[0].value, 'coarse only (quick solve)');
  assert.deepEqual(vals('criteria', undefined), []);
  // old numbers carry the revision label; a signed-off part with nothing saved does not read "not solved"
  const old = M.details(s, 'result/sf', { results, stale: true }).groups.at(-1);
  assert.equal(old.title, 'Last solve (previous revision)');
  assert.equal(M.details(s, 'solinfo', { signedOff: true }).groups[0].rows[0].value, 'signed off, no results saved here');
}

// loop 3: mating part, geometric NS, probe step, definition remove/add, null stiffness
{
  let s = start({ props: { bbox: [[0, 0, 0], [40, 40, 20]] } });
  const mp = M.insert(s, 'mating_part'); s = mp.setup;
  assert.equal(mp.nodeId, 'geometry/mp/0');
  assert.ok(s.mating_parts[0].name.startsWith('Mating Part'));
  // geometric NS: kind switch keeps body, g.* setters edit numbers
  s = M.insert(s, 'named_selection').setup;
  s = M.setProp(s, 'ns/NS_1', 'kind', 'plane', [[0, 0, 0], [40, 40, 20]]);
  s = M.setProp(s, 'ns/NS_1', 'body', s.mating_parts[0].name);
  assert.equal(s.regions.NS_1.body, s.mating_parts[0].name);
  s = M.setProp(s, 'ns/NS_1', 'g.plane.at', 20); assert.equal(s.regions.NS_1.plane.at, 20);
  s = M.setProp(s, 'ns/NS_1', 'kind', 'box', [[0, 0, 0], [40, 40, 20]]);
  assert.equal(s.regions.NS_1.body, s.mating_parts[0].name); assert.ok(s.regions.NS_1.box);
  // rename of the mating part follows into region body refs; unknown body is flagged
  s = M.setProp(s, 'geometry/mp/0', 'name', 'UPPER'); assert.equal(s.regions.NS_1.body, 'UPPER');
  assert.equal(msgs(s, 'ns/NS_1').filter((v) => /Unknown body/.test(v.msg)).length, 0);
  s.regions.NS_1.body = 'GHOST';
  assert.ok(M.validate(s).some((v) => /Unknown body/.test(v.msg)));
  // Rebuild geometry action is always there
  assert.ok(M.details(s, 'geometry/part').actions.some((a) => a.id === 'rebuild-faces'));
  for (const n of ['geometry', 'geometry/part']) {
    assert.ok(['swap-step', 'make-block'].every((id) => M.details(s, n, { canSwap: true }).actions.some((a) => a.id === id)));
    assert.ok(!M.details(s, n).actions.some((a) => a.id === 'swap-step'));
  }
  // sample bar: every Solution node offers the way to a safety factor for the user's own part
  for (const n of ['solution', 'solinfo', 'criteria', 'convergence', 'result/sf']) {
    const d = M.details(s, n, { sample: true, canSwap: true });
    assert.deepEqual(d.actions.slice(0, 2).map((a) => a.id), ['swap-step', 'make-block'], n);
    assert.match(d.plain, /not your part/, n);
  }
  // probe step offers preload only with a bolt
  const stepOpts = (x) => M.details(x, 'probe/umax').groups.flatMap((g) => g.rows).find((r) => r.key === 'step')?.options?.map((o) => o.value ?? o);
  let b = M.insert(start({}), 'step').setup;
  assert.ok(!stepOpts(b).includes('preload'));
  b = M.insert(b, 'bolt').setup;
  assert.ok(stepOpts(b).includes('preload'));
  // a contact's stiffness: null (auto) is kept as loaded, so a save does not drop the field
  let c = M.insert(start({}), 'contact').setup;
  assert.equal(M.toEngine(c).connections[0].stiffness, null);
  assert.ok('stiffness' in M.toEngine(c).connections[0]);
  // remove then add the Safety Factor definition
  let e = start({ props: { bbox: [[0, 0, 0], [10, 10, 10]] }, brief: { material: '6061-T6', sf_required: 2 } });
  assert.ok(M.details(e, 'criteria').actions.some((a) => a.id === 'delete'));
  e = M.remove(e, 'criteria').setup;
  assert.equal(M.normalize(e).criteria, undefined);
  assert.ok(M.details(e, 'criteria').actions.some((a) => a.id === 'add-def'));
  e = M.addDef(e, 'criteria').setup; assert.ok(e.criteria);
  assert.ok(M.addDef(start({}), 'fatigue').setup.fatigue);
  assert.ok(M.addDef(start({}), 'convergence').setup.convergence);
}

{ // body "*" (all bodies) is valid and selectable
  const s = M.normalize({ mating_parts: [{ name: 'UP', step: 'inputs/u.step' }], regions: { A: { plane: { axis: 'z', at: 0 }, body: '*' } } });
  if (M.validate(s).some((x) => /Unknown body/.test(x.msg))) throw new Error('body * flagged');
  const row = M.details(s, 'ns/A', {}).groups.flatMap((g) => g.rows).find((r) => r.key === 'body');
  if (!row.options.some((o) => (o.value ?? o[0]) === '*')) throw new Error('no All bodies option');
}

// blank convergence tolerance: key removed, no validation error (engine default applies)
{
  const s = M.setProp(start({}), 'convergence', 'convergence.tol_pct', undefined);
  assert.ok(!('tol_pct' in s.convergence));
  assert.ok(!M.validate(s).some((x) => x.nodeId === 'convergence'));
}

// regionPred: client copy of the engine region test (3D highlight of geometric Named Selections)
{
  const regs = { P: { plane: { axis: 'z', at: 10 } }, B: { box: { x: [26, 34], y: [16, 24], z: [10, 10] } }, C: { cylinder: { center: [20, 20, 0], axis: 'z', radius: 7, inside: true } } };
  const t = (spec, p) => M.regionPred(spec, regs, 57)(p);
  assert.ok(t('P', [1, 2, 10]) && !t('P', [1, 2, 11]));
  assert.ok(t('B', [30, 20, 10]) && !t('B', [30, 20, 11]) && !t('B', [20, 20, 10]));
  assert.ok(t({ and: ['P', 'B'] }, [30, 20, 10]) && !t({ and: ['P', 'B'] }, [20, 20, 10]));
  assert.ok(t({ not: ['P'] }, [0, 0, 5]) && !t({ not: ['P'] }, [0, 0, 10]));
  assert.ok(t('C', [25, 20, 3]) && !t('C', [30, 20, 3]));
  assert.ok(!t('NOPE', [0, 0, 0]) && t({ or: ['P', 'C'] }, [25, 20, 3]));
}

// solved fixture with no saved setup (motor-cooling-jacket): the default draft has no error-level validation
{
  const brief = JSON.parse(readFileSync(join(here, '../fixtures/motor-cooling-jacket/brief.json'), 'utf8'));
  const dflt = start({ brief, props: { bbox: [[0, 0, 0], [100, 30, 10]] } });
  assert.deepEqual(M.validate(dflt).filter((v) => v.level === 'error' && !v.incomplete), []);
}
// scope hint on an empty support, none once faces are picked; plain-word line on the details
{
  const s = M.insert(start({}), 'fixed').setup;
  const row = M.details(s, 'bc/0', {}).groups.flatMap((g) => g.rows).find((r) => r.key === 'scope');
  assert.match(row.hint, /bolted or clamped/);
  assert.match(M.details(s, 'bc/0', {}).plain, /./);
  s.regions = { F: { faces: [3] } }; s.bcs[0].region = 'F';
  assert.equal(M.details(s, 'bc/0', {}).groups.flatMap((g) => g.rows).find((r) => r.key === 'scope').hint, undefined);
}
// no load on a static setup: warned and blocks Solve; a force or a modal analysis clears it
{
  const base = M.insert(start({}), 'fixed').setup;
  assert.match(M.noLoadWhy(base), /No load defined/);
  assert.ok(msgs(base, 'analysis').some((v) => v.level === 'warn' && /No load defined/.test(v.msg)));
  const loaded = M.insert(base, 'force', { faces: [3] }).setup;
  assert.equal(M.noLoadWhy(loaded), '');
  assert.equal(M.noLoadWhy({ ...base, analysis: 'modal' }), '');
}
// convergence fields are never blank, result nodes have no Add or Remove, change % rounds to 2 decimals
{
  const base = M.insert(start({}), 'fixed').setup;
  const rows = (s, ctx) => M.details(s, 'convergence', ctx).groups.flatMap((g) => g.rows);
  assert.equal(rows(base, {}).find((r) => r.key === 'convergence.tol_pct').value, 5);
  const noTol = { ...base, convergence: { probes: ['umax'] } };
  assert.equal(rows(noTol, {}).find((r) => r.key === 'convergence.tol_pct').value, 5);
  const fromRun = { ...base, convergence: { tol_pct: 5 } };
  assert.equal(rows(fromRun, { results: { levels: { fine: { probes: { umax: 1 } } } } }).find((r) => r.key === 'convergence.probes').value, 'umax');
  assert.ok(M.details(base, 'convergence', {}).actions.length > 0);
  assert.deepEqual(M.details(base, 'convergence', { results: {} }).actions, []);
  const cm = rows(base, { results: { converged: false, change_pct: { umax: 3.14159 }, levels: {} } });
  assert.equal(cm.find((r) => r.key === 'out.cumax').value, 3.14);
}
// a Fixed Support with no name shows its type and scope, not a blank field
{
  const nm = (s) => M.details(s, 'bc/0', {}).groups.flatMap((g) => g.rows).find((r) => r.key === 'name').value;
  const base = M.insert(start({}), 'fixed').setup;
  assert.equal(nm(base), 'Fixed Support');
  delete base.bcs[0].name;  // r30 F12: insert now saves the name; a support saved without one (older setups) still shows type and scope
  assert.equal(nm(base), 'Fixed Support');
  const named = structuredClone(base); named.bcs[0].region = 'ROOT';
  assert.equal(nm(named), 'Fixed Support · ROOT');
  named.bcs[0].name = 'Mount';
  assert.equal(nm(named), 'Mount');
}
// Suppress: a suppressed support or load stays in the draft and tree, but leaves the engine setup and the checks
{
  let s = M.insert(start({}), 'fixed').setup;
  s = M.insert(s, 'force').setup;
  assert.equal(M.noSupportWhy(s), '');
  assert.equal(M.noSupportWhy(M.remove(s, 'bc/0').setup), 'No supports: add a Fixed Support');
  const off = M.setSuppressed(s, 'bc/0', true).setup;
  assert.equal(off.bcs[0].suppressed, true);
  assert.equal(M.noSupportWhy(off), 'The only support is suppressed, so nothing holds the part');
  assert.ok(msgs(off, 'analysis').some((v) => v.level === 'error' && /^The only support is suppressed, so nothing holds the part\. Unsuppress it/.test(v.msg)));
  assert.equal(M.toEngine(off).bcs.length, 0);
  assert.equal(off.bcs.length, 1);   // the draft keeps it
  assert.equal(M.details(off, 'bc/0', {}).actions[0].label, 'Unsuppress');
  assert.equal(M.details(s, 'bc/0', {}).actions[0].label, 'Suppress');
  const back = M.setSuppressed(off, 'bc/0', false).setup;
  assert.equal('suppressed' in back.bcs[0], false);
  assert.equal(M.toEngine(back).bcs.length, 0);   // still waiting for its face: the engine would reject it, so it is not sent
  assert.equal(M.toEngine({ ...back, bcs: [{ ...back.bcs[0], region: { faces: [1] } }] }).bcs.length, 1);
  const noLoad = M.setSuppressed(s, 'load/0', true).setup;
  assert.match(M.noLoadWhy(noLoad), /No load defined/);
  assert.equal(M.toEngine(noLoad).loads.length, 0);
  assert.equal(M.details(s, 'analysis', {}).actions.some((a) => a.id === 'suppress'), false);
  assert.equal(M.canSuppress('step/0/load/1'), true);
  assert.equal(M.canSuppress('mesh'), false);
}

// a second Fixed Support on a face that already has one warns and names the first; another face does not
{
  let s = M.insert(start({}), 'fixed', { faces: [2] }).setup;
  // inserting Fixed on an already-fixed face selects the existing support; a duplicate can still arrive in a saved setup
  const again = M.insert(s, 'fixed', { faces: [2] });
  assert.equal(again.existing, true); assert.equal(again.nodeId, 'bc/0'); assert.equal(again.setup.bcs.length, 1);
  s = { ...s, bcs: [...s.bcs, { region: { faces: [2] }, dofs: [1, 2, 3] }] };
  const w = msgs(s, 'bc/1').find((v) => v.msg === 'Face 2 already has a Fixed Support');
  assert.equal(w?.level, 'warn');
  assert.equal(w.other, 'bc/0');
  assert.equal(M.validate(s).filter((v) => v.msg.startsWith('Face 2 already')).length, 1);
  const other = M.insert(s, 'fixed', { faces: [3] }).setup;
  assert.equal(M.validate(other).some((v) => v.msg.includes('already has a Fixed Support') && v.nodeId === 'bc/2'), false);
  assert.equal(M.validate(M.setSuppressed(s, 'bc/1', true).setup).some((v) => v.msg.includes('already has a Fixed Support')), false);
}

// a load on a fully fixed face warns; a load elsewhere does not
{
  const s = { material: {}, regions: { F: { faces: [3] } }, bcs: [{ region: 'F', dofs: [1, 2, 3] }], loads: [{ type: 'force', region: { faces: [3, 4] }, vector: [1, 0, 0] }] };
  const hit = () => msgs(s, 'load/0').some((v) => /holds fixed/.test(v.msg));
  assert.ok(hit());
  s.loads[0].region = { faces: [4] };
  assert.ok(!hit());
}
// the brief's load is in the tree before any click, and Force gives it the picked face
{
  const brief = { load_cases: '500 N along -Z' };
  const d0 = start({ brief });
  assert.deepEqual(d0.loads, [{ type: 'distributed', region: null, vector: [0, 0, -500] }]);
  const r1 = M.insert(d0, 'force', { faces: [6], loadCases: brief.load_cases });
  assert.equal(r1.nodeId, 'load/0');
  assert.deepEqual(r1.setup.loads.map((l) => l.region), [{ faces: [6] }]);
}
// sample bar: the Solution Details warns and offers the user's own part
{
  const d = M.details(cs, 'solution', { sample: true, canSwap: true });
  assert.match(d.plain, /sample bar, not your part.*replace the bar with your STEP file/);
  const solved = M.details(cs, 'solution', { sample: true, results: { sf: { value: 2.33, required: 1.5, pass: true } } }).groups.at(-1).rows;
  assert.equal(solved.find((r) => r.key === 'out.yours').value, 'Not checked');
  assert.ok(!solved.some((r) => r.key === 'out.sf' || r.key === 'out.req'), 'no sample SF number to mistake for the part');
  // Safety Factor panel: no sample SF or Required beside the "not checked" result
  const panel = M.details(cs, 'criteria', { sample: true, results: { sf: { value: 2.33, required: 1.5, pass: true } } }).groups.at(-1).rows;
  assert.ok(!panel.some((r) => r.key === 'out.sf' || r.key === 'out.req'));
  assert.deepEqual(d.actions.map((a) => a.id), ['swap-step', 'make-block']);
  assert.equal(M.details(cs, 'solution', {}).actions.length, 0);
}
// a force along its face gets a shear note; one pushing into it does not
{
  const s = M.insert(start({ brief: { load_cases: '500 N along -Z' } }), 'force', { faces: [4], loadCases: '500 N along -Z' }).setup;
  const hint = (n) => M.details(s, 'load/0', { faceNormal: () => n }).groups[0].rows[0].hint ?? '';
  assert.match(hint([0, 1, 0]), /shear.*Face 4 points \+Y/);
  assert.doesNotMatch(hint([0, 0, 1]), /shear/);
  assert.doesNotMatch(hint(null), /shear/);
}


// r5 F7: a failed DFM check makes the Overall line FAIL, with the reason; a passing or absent one changes nothing
assert.equal(M.overallLine({ pass: true, sf: { value: 19.3, required: 1.5 } }, false, '', { pass: false, process: 'cnc_3axis', violations: [{}] }), 'Overall: **FAIL** (breaks 1 make rule for 3-axis milling)');
assert.equal(M.overallLine({ pass: true, sf: { value: 19.3, required: 1.5 } }, false, '', { pass: true, violations: [] }), 'Overall: **PASS**');
// r8 F2: the advice follows what failed: a mesh that did not converge asks for a finer mesh (not a thicker part);
// r10 F1/F2: the buckling header and the mesh verdict use the lowest POSITIVE factor per level (levels.<tag>.buckle), never index bf1 (-720 was a reversed-load mode)
{
  assert.deepEqual(M.governingBuckle({ buckle: { mode: 2, factor: 25.322 } }), { mode: 2, factor: 25.322 });
  assert.equal(M.governingBuckle({ probes: { bf1: -720.02, bf2: 25.322 } }), null);  // no stored factor: nothing shown, never the reversed-load bf1
  assert.equal(M.governingBuckle(undefined), null);
  // r50 F1: one requirement rule for the part header and the report
  assert.equal(M.bucklingReq({ criteria: { buckle_required: 2 } }), 2);
  assert.equal(M.bucklingReq({ analysis: 'frame', criteria: { sf_required: 1.5 } }), 1.5, 'a frame without buckle_required is judged against sf_required, as frame.py does');
  assert.equal(M.bucklingReq({ analysis: 'frame', criteria: { buckle_required: 3, sf_required: 1.5 } }), 3);
  assert.equal(M.bucklingReq({ analysis: 'buckle', criteria: { bf_required: 3 } }), null, 'only the keys the engine takes');
  assert.equal(M.bucklingReq({ criteria: { sf_required: 1.5 } }), null);
  assert.equal(M.bucklingReq(undefined), null);
  const bk = { analysis: 'buckle', pass: false, converged: false, levels: { coarse: { buckle: { mode: 3, factor: 23.88 } }, fine: { buckle: { mode: 2, factor: 25.322 } } }, change_pct: { lowest_bf: 6.03 } };
  const conv = M.failAdvice(bk);
  assert.match(conv, /lowest positive buckling factor changed \+6\.03 %/);
  assert.doesNotMatch(conv, /lowest bf|bf1/);
  assert.equal(M.probeLabel('lowest_bf'), 'Lowest positive buckling factor');
}

// a governing peak in a connection region names the region and criteria.exclude
{
  const conv = M.failAdvice({ pass: false, converged: false, sf: { value: 3.56, required: 2, pass: true }, change_pct: { umax: 26.83, vm_max: 1.2 } });
  assert.match(conv, /mesh did not converge \(max displacement changed \+26\.83 %/);
  assert.match(conv, /refine the mesh/i);
  assert.doesNotMatch(conv, /Thicken/);
  const sing = M.failAdvice({ pass: false, converged: true, sf: { value: 1.13, required: 2, pass: false, at: { node: 304, connection: 'M8' } } });
  // r24 F2: the connection name M8 is not a region criteria.exclude takes: never "Add M8"
  assert.match(sing, /connection M8: a peak at a bolted, glued or pinned joint is often singular/);
  assert.doesNotMatch(sing, /Add M8 to criteria\.exclude/);
  assert.match(sing, /Add the region of M8 that holds the peak/);
  const sing2 = M.failAdvice({ pass: false, converged: true, change_pct: { verdict: -18.8 }, sf: { value: 1.99, required: 2, pass: false, at: { node: 309, connection: 'M8', connection_region: 'NUT_SEAT' } } });
  assert.match(sing2, /connection M8 \(region NUT_SEAT\)/);
  assert.match(sing2, /Add NUT_SEAT to criteria\.exclude/);
  // r24 F7: no "grows as the mesh is refined" claim; the run's own change is given
  assert.doesNotMatch(sing2, /grows/);
  assert.match(sing2, /changed -18\.8 % from coarse to fine/);
  assert.match(M.failAdvice({ pass: false, converged: true, sf: { value: 1, required: 2, pass: false, at: { connection: 'G', connection_region: { faces: [6] } } } }), /Add \{"faces":\[6\]\} to criteria\.exclude/);
  assert.doesNotMatch(sing, /Thicken/);
  assert.match(M.failAdvice({ pass: false, converged: true, sf: { value: 1.1, required: 2, pass: false, at: { node: 5 } } }), /^Thicken the weakest section/);
  // r11 F7: the bolt preload step governs: the advice names the preload and the bolt seat, not the section
  assert.match(M.failAdvice({ pass: false, converged: true, sf: { value: 1.91, required: 2, pass: false, at: { node: 6053, step: 'preload' } } }), /bolt preload step[\s\S]*washer/);
  assert.equal(M.failAdvice({ pass: true, converged: true, sf: { value: 3, required: 2, pass: true } }), '');
}

// r9 F1-F3: a frame part (solve_frame) gets its own Outline and Details: no "Unknown analysis", no STEP/face to-dos, buckling shown
{
  const fs = { analysis: 'frame', material: { name: '4130', E_MPa: 205000, nu: 0.29, yield_MPa: 460, density_t_mm3: 7.85e-9 },
    frame: { nodes: { A: [0, 0, 0], B: [2000, 0, 0], C: [1000, 0, 1000], D: [1000, 0, 0] }, sections: { T: { tube: { od_mm: 25.4, wall_mm: 1.65 } } },
      members: [{ name: 'AC', a: 'A', b: 'C', section: 'T' }, { name: 'CB', a: 'C', b: 'B', section: 'T' }, { name: 'CD', a: 'C', b: 'D', section: 'T' }],
      supports: [{ node: 'A', dofs: [1, 2, 3, 4, 5, 6] }, { node: 'B', dofs: [2, 3] }], loads: [{ node: 'D', force: [0, 0, -2000] }] },
    criteria: { sf_required: 2, buckle_required: 2 } };
  const fr = { analysis: 'frame', pass: true, sf: { value: 27.399, required: 2, pass: true, member: 'CD', step: 'static' }, buckling: { global: { value: 5.4657, step: 'static' }, member: { value: 6.2619, member: 'AC' }, required: 2, pass: true }, mass_kg: 5.633 };
  assert.deepEqual(M.validate(fs), []);
  const da = M.details(fs, 'analysis', { results: fr, frame: true });
  assert.equal(da.title, 'Frame (beam elements)');
  assert.ok(!JSON.stringify(da).match(/Upload STEP|Static Structural|"select"/), JSON.stringify(da));
  assert.ok(JSON.stringify(M.details(fs, 'buckling', { results: fr, frame: true })).includes('5.4657'));
  const m = M.frameMargins(fr); assert.equal(m.by, 'buckling'); assert.equal(m.gov, 5.4657);
  assert.ok(M.hasModel({ setup: fs }) && M.hasModel({ brief: { objective: 'frame analysis' } }) && !M.hasModel({ setup: { analysis: 'static' } }));
  console.log('frame details: PASS');
}

{ // r10 F3: the Overall line names every failed check (layer check, mesh), not only DFM
  const r = { analysis: 'static', pass: false, converged: false, sf: { value: 2.8457, required: 2, pass: true }, fdm: { n_min: 1.3966, required: 1.5, pass: false } };
  assert.deepEqual(M.failReasons(r, { pass: false, violations: [{}, {}], process: 'am_fdm' }), ['breaks 2 make rules for 3D print (FDM)']);
  assert.equal(M.overallLine(r, false, '', null), 'Overall: **Not proven yet: refine the mesh** (layer SF 1.4 below 1.5 (across print layers); mesh not converged)');
  // Q1/Q2: the first line follows the engine's stop (status.js notProven), the engine's stop_reason is the next line, unchanged
  const mp = (stop, stop_reason) => ({ ...r, mesh_passes: { run: 3, max: 3, proven: false, stop, stop_reason } });
  const first = (x) => M.overallLine(x, false, '', null).split('\n');
  assert.equal(first(mp('node_limit', 'the next pass would need 32,346 nodes'))[0], 'Overall: **Not proven yet: node limit reached** (layer SF 1.4 below 1.5 (across print layers); mesh not converged)');
  assert.equal(first(mp('node_limit', 'the next pass would need 32,346 nodes'))[1], 'the next pass would need 32,346 nodes');
  assert.match(first(mp('singular', 'peak keeps growing'))[0], /^Overall: \*\*Not proven yet: the peak keeps growing as the mesh gets finer\*\*/);
  assert.match(first(mp('stalled', 'x'))[0], /^Overall: \*\*Not proven yet: result still changing\*\*/);
  assert.match(first(mp('pass_cap', 'x'))[0], /^Overall: \*\*Not proven yet: refine the mesh\*\*/);
  assert.equal(first(mp(null, null)).length, 1);
  // the advice no longer tells the user to refine by hand what the Full check already did
  assert.match(M.refineAdvice(mp('singular', 'x')), /will not settle this peak/);
  assert.doesNotMatch(M.refineAdvice(mp('singular', 'x')), /smaller Element size/);
  assert.match(M.refineAdvice(mp('pass_cap', 'x')), /already refined the mesh by itself \(3 of 3 passes\)/);
  assert.match(M.refineAdvice(mp('node_limit', 'x')), /Face Sizing/);
  const open = (unseen) => M.refineAdvice({ converged: false, mesh_passes: { stop: 'edge_open', unseen } });
  assert.match(open('off'), /switch on Refine by itself.*or round the edge/); assert.match(open('time'), /larger Element size/); assert.match(open('body'), /Round that edge/); assert.match(open('beside'), /beside the sharp edge.*smaller Element size/); assert.match(open(undefined), /Round that edge/);
  assert.match(M.refineAdvice({ converged: false }), /a smaller Element size/);   // no engine passes (an older result): the default advice stays
  assert.equal(M.overallLine({ analysis: 'static', pass: true, sf: { value: 3, required: 2, pass: true } }, false), 'Overall: **PASS**');
  console.log('overall line fail reasons: PASS');
}
{ // round 9 F1: the vm_max peak is named for the probe's real region; "all regions" only when the region is ALL
  assert.equal(M.vmPeakName({ probes: { vm_max: { region: 'BORE' } } }), 'Peak von Mises (BORE)');
  assert.equal(M.vmPeakName({ probes: { vm_max: { region: 'ALL' } } }), 'Peak von Mises (all regions)');
  assert.equal(M.vmPeakName({ probes: { vm_max: { region: 'all' } } }), 'Peak von Mises (all regions)');
  assert.equal(M.vmPeakName({ probes: {} }), 'Peak von Mises (probe region not in setup)');
  console.log('vm peak name by region: PASS');
}
{ // round 9 F15: a tiny raw number reads in scientific notation; ordinary numbers keep their digits
  assert.equal(M.tidy('0.000000007850'), '7.85e-9');
  assert.equal(M.tidy('0.0000000000001905'), '1.905e-13');
  assert.equal(M.tidy('0.1'), '0.1');
  assert.equal(M.tidy('2.53'), '2.53');
  assert.equal(M.tidy('0.0001'), '0.0001');
  console.log('tidy small numbers: PASS');
}
{ // round 9 F4: a failed solve shows its reason (msg) in Solution Information, not only in the Activity log
  const d4 = M.details(load('cantilever-01'), 'solinfo', { solve: { state: 'failed', msg: 'Mesh refused: 3 elements' } });
  const txt = JSON.stringify(d4);
  assert.ok(txt.includes('failed, see Message') && txt.includes('Mesh refused: 3 elements'), txt);
  console.log('solution info shows failure message: PASS');
}
{ // round 9 F17: a frame's governing member and its stress, read from the result record
  const fr = { analysis: 'frame', sf: { value: 27.4, required: 2, member: 'BD', step: 'static' }, members: [{ name: 'BD', steps: { static: { vm_MPa: 27.9 } } }] };
  assert.deepEqual(M.frameSfMember(fr), { member: 'BD', mpa: 27.9 });
  assert.equal(M.frameSfMember({ analysis: 'frame', sf: { value: 2, member: 'AC', step: 'static' }, members: [] }).mpa, null);
  assert.equal(M.frameSfMember({ analysis: 'static', sf: { value: 2, member: 'AC' } }), null);
  console.log('frame sf member: PASS');
}
{ // r14 F5: "not mesh-checked" is advisory (submit_job and the engine accept it), so it never blocks Solve; F10: a new probe is probe_1, scoped to the picks
  let s = M.insert(start({}), 'force', { faces: [2] }).setup;
  s = M.setProp(s, 'load/0', 'vector', [0, 0, -1000]);
  s.criteria = { ...(s.criteria || {}), stress_probe: 'vm_max', sf_required: 1.5 };
  s.convergence = { probes: ['umax'], tol_pct: 3 };
  const w = M.validate(s).find((x) => /not mesh-checked/.test(x.msg));
  assert.ok(w && w.level === 'warn' && w.advisory === true, JSON.stringify(w));
  const p = M.insert(s, 'probe', { faces: [3] });
  assert.equal(p.nodeId, 'probe/probe_1');
  assert.deepEqual(p.setup.probes.probe_1.region, { faces: [3] });
  assert.equal(M.probeLabel('probe_1', p.setup.probes.probe_1), 'Probe 1 · Max von Mises');
  // r14 F1: an inline excluded region reads as words, never [object Object]
  assert.deepEqual(M.exNames({ exclude: ['BORE', { faces: [6] }] }), ['BORE', 'Face 6']);
  assert.deepEqual(M.exNames({ exclude: [{ faces: [6] }], exclude_names: ['Face 6'] }), ['Face 6']);
  console.log('r14 advisory mesh-check, probe insert, excluded names: PASS');
}

{ // r15 F15: a failed DFM check adds its Hard Rule line to "What to change" (failAdvice, shared by report and part page)
  const dfm3 = { pass: false, process: 'cnc_3axis', violations: [{}, {}, {}] };
  assert.equal(M.dfmAdvice(dfm3), 'Fix the 3 broken make rules for 3-axis milling: the Make tab shows each one and what to change.');
  assert.equal(M.dfmAdvice({ pass: false, process: 'am_fdm', violations: [{}] }), 'Fix the 1 broken make rule for 3D print (FDM): the Make tab shows it and what to change.');
  assert.equal(M.dfmAdvice({ pass: false, violations: [] }), 'Fix the broken make rule: the Make tab shows each one and what to change.');
  assert.equal(M.dfmAdvice({ pass: true, violations: [{}] }), '');
  assert.equal(M.dfmAdvice(null), '');
  // DFM fails, mesh not converged: the mesh advice and the DFM line both show, mesh first
  const meshDfm = M.failAdvice({ pass: false, converged: false, change_pct: { umax: 4 } }, dfm3);
  assert.match(meshDfm, /^The mesh did not converge[\s\S]*refine the mesh[\s\S]* Fix the 3 broken make rules for 3-axis milling: the Make tab shows each one and what to change\.$/i);
  // DFM fails, result passes: only the DFM line (no generic "Thicken" advice)
  assert.equal(M.failAdvice({ pass: true, converged: true, sf: { value: 3, required: 2, pass: true } }, dfm3), 'Fix the 3 broken make rules for 3-axis milling: the Make tab shows each one and what to change.');
  // DFM fails with a failing SF: the thicken advice then the DFM line, not the thicken advice alone
  assert.equal(M.failAdvice({ pass: false, converged: true, sf: { value: 1.1, required: 2, pass: false } }, dfm3), 'Thicken the weakest section or choose a stronger material, then solve again. Fix the 3 broken make rules for 3-axis milling: the Make tab shows each one and what to change.');
  // no DFM fail and no record: unchanged
  assert.equal(M.failAdvice(null), '');
  assert.equal(M.failAdvice({ pass: true, converged: true }, { pass: true, violations: [] }), '');
  console.log('r15 F15 DFM what-to-change line: PASS');
}


{ // r13 F10/F19: report header shows a frame's buckling factor; "What to change" never pastes a cut piece of the agent's status message
  const src = readFileSync(join(here, 'report.js'), 'utf8');
  assert.match(src, /rows\.push\(\['Buckling factor'/, 'report header row for the frame buckling factor');
  assert.doesNotMatch(src, /msg\.slice\(msg\.indexOf\(';'\)/, 'no fragment of set_status msg as advice');
  console.log('r13 F10/F19 report header + advice: PASS');
}
{ // r16 F6: near the account's node limit the convergence advice says to refine locally, not "a smaller mesh.size_mm"
  const near = { converged: false, mesh: { max_nodes: 500000 }, levels: { coarse: { nodes: 190635 }, fine: { nodes: 409146 } } };
  assert.match(M.refineAdvice(near), /limit of 500,000 nodes/);
  assert.match(M.refineAdvice(near), /Face Sizing entries/);
  assert.match(M.failAdvice(near), /Face Sizing entries/);
  assert.doesNotMatch(M.failAdvice(near), /refine the mesh \(a smaller Element size/);
  const far = { converged: false, mesh: { max_nodes: 500000 }, levels: { coarse: { nodes: 20000 }, fine: { nodes: 60000 } } };
  assert.match(M.refineAdvice(far), /a smaller Element size/);
  console.log('r16 F6 refine advice within the node limit: PASS');
}

// r17 F3: changing a probe's Field keeps its scope (it reset to ALL and silently averaged the whole part)
{
  const s0 = { analysis: 'static', regions: {}, bcs: [], loads: [], probes: { tip_uz: { region: { faces: [2] }, field: 'S', comp: 'mises', reduce: 'max' } } };
  const s1 = M.setProp(s0, 'probe/tip_uz', 'field', 'U');
  assert.deepEqual(s1.probes.tip_uz.region, { faces: [2] }, 'field change keeps the face scope');
  assert.equal(s1.probes.tip_uz.field, 'U');
}
// r17 F10: a written decimal ending in 5 rounds up in report text, as the part page rounds the raw value (16.715 -> 16.72, not 16.71)
assert.equal(M.tidy('| 16.715 | 16.716 |'), '| 16.72 | 16.72 |');
assert.equal(M.tidy('-16.715'), '-16.72');
{ // round 39 F3: ALL (and any region without a body) is the Part only once the setup has mating parts: never "All bodies"
  const s = { mating_parts: [{ name: 'SHAFT' }], probes: { vm_max: { region: 'ALL' } } };
  assert.equal(M.scopeText('ALL', s), 'Part only (mating parts not included)');
  assert.equal(M.scopeText('ALL', {}), 'All bodies');
  assert.equal(M.vmPeakName(s), 'Peak von Mises (part only)');
  console.log('ALL scope with mating parts: PASS');
}

{ // a body of an assembly that fails is named in the verdict, and one that is judged backs it
  const r = { analysis: 'static', pass: false, converged: true, sf: { value: 5, required: 1.5, pass: true }, parts: { PART: { sf: 5, required: 1.5, pass: true }, ALU: { sf: 1.2, required: 1.5, pass: false } } };
  assert.equal(M.verdictOf(r).headline, 'Fail: body Alu: safety factor 1.2 below 1.5');
  assert.equal(M.verdictOf({ ...r, parts: { ...r.parts, ALU: { ...r.parts.ALU, title: 'ALU plate T6' } } }).headline, 'Fail: body ALU plate T6: safety factor 1.2 below 1.5');   // as the CAD calls it
  assert.equal(M.sfMissing({ analysis: 'static', pass: true, parts: { ALU: { sf: 5, required: 1.5, pass: true } } }), false);
  assert.equal(M.sfMissing({ analysis: 'static', pass: true, parts: { ALU: { sf: 5, required: null, pass: null } } }), true);
  console.log('bodies in the verdict: PASS');
}

{ // a safety factor can only be read from the highest von Mises stress, so only that is offered (contract.check_setup refuses any other)
  const s = { analysis: 'static', probes: { low: { region: 'ALL', field: 'S', comp: 's3', reduce: 'min' }, umax: { region: 'ALL', field: 'U', comp: 'umag', reduce: 'max' }, vm_max: { region: 'ALL', field: 'S', comp: 'mises', reduce: 'max' } }, criteria: { stress_probe: 'vm_max', sf_required: 1.5 } };
  const row = M.details(s, 'criteria').groups.flatMap((g) => g.rows).find((r) => r.key === 'criteria.stress_probe');
  assert.deepEqual(row.options.map((o) => o[0] ?? o.value), ['vm_max']);
  console.log('what a safety factor is read from: PASS');
}
