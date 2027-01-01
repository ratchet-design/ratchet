// Round-52 console fixes: the Preset list is the server's material library (F2). Run: node test_r52.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

const rows = (d) => d.groups.flatMap((g) => g.rows);
const row = (d, key) => rows(d).find((r) => r.key === key);
const presetRow = (s, ctx = {}) => row(M.details(s, 'material', ctx), 'preset');
const LIB = [
  { key: 'al_6061_t6', name: 'Aluminum 6061-T6', E_MPa: 68900, nu: 0.33, yield_MPa: 276, Sut_MPa: 310, z_strength_MPa: null, density_t_mm3: 2.70e-9, verified: true },
  { key: 'pla', name: 'PLA', E_MPa: 3500, nu: 0.36, yield_MPa: 50, Sut_MPa: 55, z_strength_MPa: null, density_t_mm3: 1.24e-9, verified: true },
  { key: 'pla-print', name: 'PLA-print', E_MPa: 3500, nu: 0.36, yield_MPa: 50, Sut_MPa: 55, z_strength_MPa: 20, density_t_mm3: 1.24e-9, verified: true },
  { key: 'nameless', E_MPa: 1000, nu: 0.3, yield_MPa: 10, Sut_MPa: 12, z_strength_MPa: null, density_t_mm3: 1e-9, verified: false },
];
const values = (r) => r.options.map((o) => o.value);
const s0 = { analysis: 'static', material: { name: 'Structural Steel (A36)', E_MPa: 200000, nu: 0.26, yield_MPa: 250, density_t_mm3: 7.85e-9 } };

// without the library the six built-ins still list, then Custom
M.setMaterialLibrary([]);
{
  const v = values(presetRow(s0));
  assert.deepEqual(v, ['structural_steel', 'al_6061_t6', 'al_7075_t6', 'ss_304', 'steel_4130', 'ti_6al_4v', 'custom']);
  assert.equal(M.setMaterialLibrary(null), undefined);
  assert.equal(values(presetRow(s0)).length, 7, 'a failed fetch (null) keeps the built-ins');
}

// library loaded: the options are the library entries (value = key, label = name) and Custom
M.setMaterialLibrary(LIB);
{
  const pr = presetRow(s0);
  assert.deepEqual(values(pr), ['al_6061_t6', 'pla', 'pla-print', 'nameless', 'custom']);
  const lab = Object.fromEntries(pr.options.map((o) => [o.value, o.label]));
  assert.equal(lab['pla-print'], 'PLA-print');
  assert.equal(lab.nameless, 'nameless', 'a missing name reads as the key');
  assert.equal(lab.custom, 'Custom');
  assert.ok(M.presets().every((p) => typeof p.label === 'string' && p.label.length > 0));
}

// the current preset: the setup's numbers match PLA (a plastic); a name match wins over an equal-number entry
{
  const pla = { name: 'Plastic (PLA)', E_MPa: 3500, nu: 0.36, yield_MPa: 50, density_t_mm3: 1.24e-9 };
  assert.equal(presetRow({ analysis: 'static', material: pla }).value, 'pla', 'numbers within 1 % read as the first matching entry');
  const printed = { ...pla, name: 'pla-print' };
  assert.equal(presetRow({ analysis: 'static', material: printed }).value, 'pla-print', 'the entry named like the setup wins');
  assert.equal(presetRow({ analysis: 'static', material: { ...pla, name: 'Mine', E_MPa: 1 } }).value, 'custom', 'no numbers match: custom');
  assert.equal(presetRow(s0, { matUnset: true }).value, '', 'r24 F5: nothing chosen still reads Not chosen');
  assert.equal(presetRow(s0, { matUnset: true }).options[0].label, 'Not chosen', 'no default is offered as a choice made');
}

// picking a -print preset writes its Z strength (and Sut); picking a metal after it removes the stale Z
{
  let s = M.setProp(s0, 'material', 'preset', 'pla-print');
  assert.equal(s.material.z_strength_MPa, 20);
  assert.equal(s.material.Sut_MPa, 55);
  assert.equal(s.material.name, 'PLA-print');
  assert.equal(s.material.E_MPa, 3500);
  s = M.setProp(s, 'material', 'preset', 'al_6061_t6');
  assert.equal('z_strength_MPa' in s.material, false, 'a metal after a printed material has no Z strength');
  assert.equal(s.material.E_MPa, 68900);
  assert.equal(s.material.Sut_MPa, 310);
  // a plastic without a Z strength also drops it
  const withZ = M.setProp(s0, 'material', 'preset', 'pla-print');
  assert.equal('z_strength_MPa' in M.setProp(withZ, 'material', 'preset', 'pla').material, false);
  // a preset key that is not in the list leaves the setup alone
  assert.deepEqual(M.setProp(s0, 'material', 'preset', 'nope').material, s0.material);
}

// the Z (layer) strength row: shown for a printed material or a setup with an FDM block, not for a metal
{
  const z = row(M.details({ analysis: 'static', material: { name: 'PLA-print', E_MPa: 3500, nu: 0.36, yield_MPa: 50, density_t_mm3: 1.24e-9, z_strength_MPa: 20 } }, 'material'), 'material.z_strength_MPa');
  assert.ok(z, 'Z row for a printed material');
  assert.equal(z.label, 'Z (layer) strength');
  assert.equal(z.value, 20);
  assert.equal(z.unit, 'stress');
  assert.equal(row(M.details(s0, 'material'), 'material.z_strength_MPa'), undefined, 'no Z row for a metal');
  const fdm = M.details({ ...s0, fdm: { required: 1.5 } }, 'material');
  assert.ok(row(fdm, 'material.z_strength_MPa'), 'an FDM block shows the Z row');
}

// the built-in fallback still resolves a setup named like the library's steel entry
M.setMaterialLibrary([]);
assert.equal(presetRow(s0).value, 'structural_steel');
console.log('test_r52: all assertions passed');

// Words of the Studio page: a load case that has the default name, the axis of a moment, a row turned off, what an analysis does not go with, strengths that contradict each other
{
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {} }); globalThis.localStorage ??= { getItem: () => null, setItem() {} }; globalThis.document ??= { documentElement: { dataset: {} }, querySelector: () => null, addEventListener() {}, createElement: () => ({ style: {} }) }; globalThis.addEventListener ??= () => {}; globalThis.location ??= { search: '', href: '' };
  const S = '../static/studio/', { loadWords } = await import(`${S}items.js`), { inCase, from, S: state } = await import(`${S}store.js`), { stepWords } = await import(`${S}words.js`), { notWith } = await import(`${S}setup.js`), { validate } = await import(`${S}model.js`), { OFF } = await import(`${S}api.js`);
  assert.equal(inCase('Load case 2'), 'load case 2'); assert.equal(inCase('Lift'), 'load case Lift');
  const turn = (z) => loadWords({ type: 'moment', region: { faces: [1] }, moment: [0, 0, z] }); assert.match(turn(500), /\+Z$/); assert.match(turn(-500), /−Z$/);
  const load = { type: 'force', region: { faces: [1] }, force: [0, 0, -100] }; assert.equal(stepWords({ what: 'Force on Face 1 turned off', before: { setup: { loads: [load] } }, after: { setup: { loads: [] } } }), 'Force on Face 1 turned off');
  assert.equal(notWith('contact, bolt and pin connections need static analysis (or "preload")'), 'Not with a contact, bolt or pin. Remove it or turn it off first.');
  const odd = (y, u) => validate({ analysis: 'static', material: { name: 'x', E_MPa: 2e5, nu: 0.3, yield_MPa: y, Sut_MPa: u }, bcs: [], loads: [] }, {}).some((p) => /cannot yield above/.test(p.msg)); assert.ok(odd(500, 400) && !odd(250, 400) && !odd(250, undefined));
  globalThis.requestAnimationFrame ??= () => 0; state.problems = [OFF.data.error, 'other']; from.connected(true); assert.deepEqual(state.problems, ['other']);
}
