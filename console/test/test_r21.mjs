// Round-21 e2e findings, console side. Run: node test_r21.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F1: with criteria.exclude, the vm_max probe (whole-region peak) is never called "Verdict stress"
const s = { analysis: 'static', probes: { vm_max: { field: 'S', comp: 'mises', reduce: 'max', region: 'ALL' } }, criteria: { stress_probe: 'vm_max', exclude: ['BORE'] } };
assert.equal(M.probeLabel('vm_max', s.probes.vm_max, s), 'Peak von Mises (all regions)');
assert.equal(M.probeLabel('vm_max', s.probes.vm_max, { ...s, criteria: { stress_probe: 'vm_max' } }), 'Verdict stress');

console.log('test_r21 OK');
