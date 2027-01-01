// Round-40 e2e findings, console side. Run: node test_r40.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

const rows = (d) => d.groups.flatMap((g) => g.rows);
const s = { analysis: 'static', material: { name: 'A36', E_MPa: 200000, nu: 0.26, yield_MPa: 250 }, mesh: { size_mm: 2 }, bcs: [{ name: 'Fixed Support', region: { faces: [6] }, dofs: [1, 2, 3] }] };

// F4: the reaction moment row is taken about the supports' centroid when the run recorded it, and names that point
const eq = { applied_force: [0, 0, -1000], reaction_force: [0, 0, 1000], reaction_moment: [0, -9000, 0], reaction_point: [9, 76, 20], reaction_moment_at_point: [-76000, 0, 0] };
const r = { analysis: 'static', pass: true, levels: { coarse: { nodes: 10 }, fine: { nodes: 20, equilibrium: { load: eq } } } };
const d = rows(M.details(s, 'solinfo', { results: r, savedSetup: s }));
const rm = d.find((x) => /^Reaction moment/.test(x.label));
assert.ok(rm, 'a reaction moment row');
assert.match(rm.label, /about the supports' centroid/);
assert.deepEqual(rm.value, [-76000, 0, 0]);
assert.ok(d.some((x) => /centroid \(moment taken about\)/.test(x.label)), 'the point is shown');
// a run from before r40 (moment about the origin only) says so in the label
const old = { ...r, levels: { ...r.levels, fine: { nodes: 20, equilibrium: { load: { applied_force: eq.applied_force, reaction_force: eq.reaction_force, reaction_moment: eq.reaction_moment } } } } };
const o = rows(M.details(s, 'solinfo', { results: old, savedSetup: s })).find((x) => /^Reaction moment/.test(x.label));
assert.match(o.label, /about the origin \(0, 0, 0\)/);
assert.deepEqual(o.value, [0, -9000, 0]);
// the support's own Details uses the same rows
const b = rows(M.details(s, 'bc/0', { results: r, savedSetup: s })).find((x) => /^Reaction moment/.test(x.label));
assert.ok(b); assert.match(b.label, /about the supports' centroid/);

console.log('test_r40.mjs: all passed');
