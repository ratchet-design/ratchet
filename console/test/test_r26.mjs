// Round-26 e2e findings, console side. Run: node test_r26.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F1: a rerun answer at Report sends the part back to Analysis (one rule: part page, report page, server)
assert.equal(M.redoGate('report', 'exclude HUB_HOLES and rerun'), 'analysis');
assert.equal(M.redoGate('report', 'change'), 'analysis');
assert.equal(M.redoGate('cad_review', 'change'), 'cad');
assert.equal(M.redoGate('report', 'accept as is, no rerun'), null);
assert.equal(M.redoGate('report', 'accept'), null);
assert.equal(M.redoGate('report', 'run topology optimisation'), null);
assert.equal(M.redoGate('setup', 'rerun later'), null);
console.log('test_r26: all passed');
