// Round-24 e2e findings, console side. Run: node test_r24.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F5: material not chosen: the Preset reads "Not chosen", so picking the default preset is a change; the pick counts as an edit
const s = { ...M.defaultSetup({}), material: { ...M.MATERIALS.structural_steel } };
const det = M.details(s, 'material', { matUnset: true });
const pr = det.groups.flatMap((g) => g.rows).find((r) => r.key === 'preset');
assert.ok(pr, 'preset row');
assert.equal(pr.value, '');
assert.equal(pr.options[0].label, 'Not chosen');
const det2 = M.details(s, 'material', { matUnset: false });
assert.equal(det2.groups.flatMap((g) => g.rows).find((r) => r.key === 'preset').value, 'structural_steel');

console.log('PASS test_r24.mjs');
