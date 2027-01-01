// R18b: one number format, one sentence per load case state. Run: node test_r18b.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';
import { qty, sig4, DISPLAY_SIG } from '../static/numfmt.js';

// the number rule: at most 4 significant figures, never padded, no float noise, no -0
assert.equal(qty(0.0975437), '0.09754');
assert.equal(qty(0.1702), '0.1702');
assert.equal(qty(0.17021234), '0.1702');
assert.equal(qty(2.7), '2.7');
assert.equal(qty(7.850000000000001), '7.85');
assert.equal(qty(10730.4), '10,730');
assert.equal(qty(0), '0');
assert.equal(qty(-1e-12 * 0), '0');
assert.equal(qty(6.59957e-5), '6.6e-5');
assert.equal(sig4(499.99998), 500);

// Details: a converted Density (g/cm3 to lb/in3) reads with the same rule as every other row
const setup = { analysis: 'static', material: { name: 'Steel', E_MPa: 200000, nu: 0.3, yield_MPa: 250, density_t_mm3: 2.7e-9 }, mesh: { size_mm: 5 }, bcs: [], loads: [] };

// an empty load case is named by one sentence
const two = { ...setup, steps: [{ name: 'Load case 1', loads: [{ type: 'force', region: { faces: [1] }, force: [0, 0, -100] }] }, { name: 'Load case 2', loads: [] }], bcs: [{ name: 'Fixed', type: 'fixed', region: { faces: [2] }, dofs: [1, 2, 3] }] };
const det = M.validate(two).find((v) => v.nodeId === 'step/1');
assert.ok(det, 'the empty load case has a Details sentence');
assert.equal(det.msg, M.STATE_TEXT.emptyCase('Load case 2'));
assert.match(det.msg, /Load case 2" has no load/);


// the fatigue message names load cases, not steps (the settled term)
assert.ok(M.validate({ analysis: 'static', material: setup.material, mesh: setup.mesh, bcs: [], loads: [], fatigue: { Sf_MPa: 1, Sut_MPa: 2 } }).every((v) => !/load steps?/i.test(v.msg)));
console.log('r18b ok');
