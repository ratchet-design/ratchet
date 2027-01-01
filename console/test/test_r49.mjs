// Round-49 e2e findings, console side. Run: node test_r49.mjs
import assert from 'node:assert/strict';
import { wholePeak, stressNote } from '../static/report-text.js';


// F9: equal peaks in two steps (a fully reversed load) name both steps in the report
assert.deepEqual(wholePeak({ steps: { pos: { vm_max: 55.823 }, neg: { vm_max: 55.823 } } }, 'vm_max'), { v: 55.823, step: 'pos and neg' });
assert.deepEqual(wholePeak({ steps: { pos: { vm_max: 50 }, neg: { vm_max: 55.823 } } }, 'vm_max'), { v: 55.823, step: 'neg' });
const r9 = { sf: { stress_MPa: 43.57, probe: 'vm_max', exclude: ['SEAT'], at: { step: 'pos' } }, levels: { fine: { probes: { vm_max: 55.823 }, steps: { pos: { vm_max: 55.823 }, neg: { vm_max: 55.823 } } } } };
assert.match(stressNote(r9), /is 55\.82 MPa at steps pos and neg \(equal\)\./);
console.log('test_r49 OK');
