// Round-34 e2e findings, console side. Run: node test_r34.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F1 + F7: a verdict stress that FELL with refinement at the zone edge is not called a singularity; a rising one gets no 'refine' advice;
// the region keeps its underscore (criteria.exclude takes PIVOT_ZONE)
const setup = { regions: { PIVOT_ZONE: { cylinder: { axis: 'x', center: [0, 76, 20], r: 9 } } }, criteria: { exclude: ['PIVOT_ZONE'] } };
const at = { xyz: [18, 85, 20], near_excluded: { region: 'PIVOT_ZONE', name: 'PIVOT_ZONE', gap_mm: 0.9, limit_mm: 1.5 } };
const fell = { converged: false, change_pct: { verdict: -3.66, vm_max: 12 }, sf: { pass: true, exclude: ['PIVOT_ZONE'], at } };
const a1 = M.failAdvice(fell, null, setup);
assert.doesNotMatch(a1, /singularity, which/, a1);
assert.match(a1, /fell 3\.7 % from coarse to fine/, a1);
assert.match(a1, /exclusion-boundary effect/, a1);
assert.match(a1, /excluded region PIVOT_ZONE/, a1);
assert.doesNotMatch(a1, /PIVOT ZONE/, a1);
const rose = { ...fell, change_pct: { verdict: 10.83 } };
const a2 = M.failAdvice(rose, null, setup);
assert.match(a2, /likely its singularity/, a2);
assert.match(a2, /Widen PIVOT_ZONE/, a2);
assert.doesNotMatch(a2, /refine the mesh \(a smaller mesh\.size_mm/, 'F1: no refine advice beside "a finer mesh will not settle it"');

console.log('test_r34.mjs: all passed');
