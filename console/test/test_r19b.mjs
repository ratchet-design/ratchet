// R19b: where a part stands, the same on every surface. Run: node test_r19b.mjs
import assert from 'node:assert/strict';
import { verdictOf } from '../static/fea-model.js';


// UX-1005: the header's failed word comes from the one verdict, so a fatigue-only failure is a failure too
assert.equal(verdictOf({ pass: true, fatigue: { pass: false, n_min: 0.8, required: 1 }, sf: { value: 3, required: 2, pass: true } }).state, 'fail');
console.log('test_r19b: all passed');
