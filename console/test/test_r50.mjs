// Round-50 e2e findings, console side. Run: node test_r50.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F11/F16: the reduce word never repeats the component's word
assert.equal(M.probeLabel('probe_1', { field: 'S', comp: 's1', reduce: 'max' }), 'Probe 1 · Peak max principal stress');
assert.equal(M.probeLabel('probe_2', { field: 'S', comp: 's3', reduce: 'min' }), 'Probe 2 · Peak min principal stress');
assert.equal(M.probeLabel('probe_3', { field: 'S', comp: 'mises', reduce: 'max' }), 'Probe 3 · Max von Mises', 'a component with another first word keeps its reduce word');
assert.equal(M.probeLabel('probe_4', { field: 'U', comp: 'umag', reduce: 'mean', region: 'SHAFT_ALL' }), 'Probe 4 · Average displacement · SHAFT_ALL');
assert.equal(M.probePhrase({ region: 'ALL', comp: 's3', reduce: 'min' }), 'peak min principal stress');
assert.equal(M.probePhrase({ region: 'SHAFT_ALL', comp: 'mises', reduce: 'max' }), 'max von Mises in SHAFT_ALL');
assert.equal(M.probePhrase({ region: 'ALL', comp: 'nope', reduce: 'max' }), null, 'no known component: no phrase');
for (const comp of Object.keys({ mises: 1, umag: 1, s1: 1, s3: 1, sxx: 1, uz: 1 })) {
  for (const reduce of ['max', 'min', 'mean', 'maxabs', 'value']) {
    const label = M.probeLabel('probe_9', { field: 'S', comp, reduce });
    assert.doesNotMatch(label, /\b(\w+) \1\b/i, `no repeated word in "${label}"`);
    const phrase = M.probePhrase({ region: 'ALL', comp, reduce });
    assert.doesNotMatch(phrase, /\b(\w+) \1\b/i, `no repeated word in "${phrase}"`);
  }
}

