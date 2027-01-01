// R19d: one name per thing, from one place. Run: node test_r19d.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';
// UX-980: a name is never repeated in its own title
assert.equal(M.titled('Fixed Support', 'Fixed Support'), 'Fixed Support');
assert.equal(M.titled('Fixed Support', 'Fixed Support 1'), 'Fixed Support 1');
assert.equal(M.titled('Force', 'motor pull'), 'Force "motor pull"');
assert.equal(M.titled('Force', 'force 2'), 'force 2');
// UX-989, 1001, 1009: one action table; messages name the buttons
assert.match(M.READY_WORD, /Full check/); assert.doesNotMatch(M.READY_WORD, /Solve/);
{
  const d = M.details({ analysis: 'static', steps: [{ name: 'Load case 1', loads: [] }], bcs: [], regions: {} }, 'analysis', {});
  assert.ok((d.actions || []).some((a) => a.label === M.ACTIONS.addCase), 'Details uses the same label');
}

// UX-997, 216: outline notes are plain sentences from STATE_TEXT
assert.equal(M.STATE_TEXT.briefNoFace('Force', '500 N −Z'), 'Force: 500 N −Z, pick its face');
// UX-998: the form's direction choices are the part page's X, Y, Z components
assert.equal(M.dirComponents('-Z'), 'X 0, Y 0, Z −F');
assert.equal(M.dirComponents('+X'), 'X F, Y 0, Z 0');
assert.equal(M.dirComponents('?'), '');
console.log('r19d ok');
