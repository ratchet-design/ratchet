// Round-45 e2e findings, console side. Run: node test_r45.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F3: a node-limit refusal has its own lead, never 'Solve failed'
const lim = M.nodeLimit({ code: 'node_limit', limit: { level: 'coarse', nodes: 1009128, cap: 500000, size_mm: 3 } });
assert.match(lim.lead, /refused/i);
assert.doesNotMatch(lim.lead, /failed/i);

console.log('test_r45: all passed');
