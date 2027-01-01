// Slice S2: one verdict for every results surface. Run: node test_s2_verdict.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';
import { moved } from '../static/status.js';
import { verdict, tidyVec } from '../static/report-text.js';

const np = { analysis: 'static', converged: false, pass: false, change_pct: { verdict: 12 }, mesh_passes: { stop: 'limit', stop_reason: 'extra passes used up' },
  sf: { value: 1.2, required: 1.5, pass: false, at: { xyz: [1, 2, 3], support: 'FIXED' } }, mesh_checked: true };
const ok = { analysis: 'static', converged: true, pass: true, sf: { value: 3, required: 1.5, pass: true } };
const bad = { analysis: 'static', converged: true, pass: false, sf: { value: 1.1, required: 1.5, pass: false } };

// one function decides the state: an unconverged mesh is not proven, never a fail, in every surface
assert.equal(M.verdictOf(np).state, 'notproven');
assert.equal(M.verdictOf(ok).state, 'pass');
assert.equal(M.verdictOf(bad).state, 'fail');
assert.equal(M.verdictOf(ok, { old: 'Pass' }).state, 'outofdate');
assert.equal(M.verdictOf(ok, { old: 'Pass' }).was, 'pass');
assert.equal(M.verdictOf(null).state, 'none');

// a not-proven result: one plain line saying it is not a yes or a no, the estimate once, no AI tool names
const v = M.verdictOf(np);
assert.match(v.plain, /^As it stands it does not hold: safety factor 1\.2, needed 1\.5\. The highest stress had not settled .*, so 1\.2 can still move\.$/);   // below what is needed: it says so
const near = M.verdictOf({ ...np, sf: { ...np.sf, value: 1.6 } }).plain; assert.equal(near, 'The highest stress has not settled yet.');
assert.match(v.headline, /^Not proven yet/);
assert.doesNotMatch(JSON.stringify(v), /inspect_part|mesh\.auto_passes|n_min/);
// the value that moved is named: here the stress had settled and the lasting strain had not
const ep = { ...np, change_pct: { verdict: 1.6, plastic_strain: 40.2 } }, su = { convergence: { tol_pct: 5 } };
assert.match(M.verdictOf(ep, { setup: su }).plain, /largest lasting strain had not settled when the check ended \(40\.2 % between/);
assert.doesNotMatch(M.verdictOf(ep, { setup: su }).plain, /stress ha[ds] not/);
assert.deepEqual(moved({ ...ep, converged: true }, su), { key: 'verdict', pct: 1.6, name: 'highest stress' });
assert.equal(moved({ ...np, change_pct: { TIP: -9 } }, { probes: { TIP: { field: 'U', comp: 'uz', reduce: 'max', region: 'ALL' } } }).name, 'highest Z displacement');

// the report sentence never says PASS or FAIL for the same unproven result
const sentence = JSON.stringify(verdict(np, false, '', null));
assert.doesNotMatch(String(sentence), /\bFAIL\b/);
assert.match(String(sentence), /NOT PROVEN/);

// an action a message names exists where the message points: the steps carry the exclude button
const steps = M.nextSteps(np, { dfm: null, setup: null, canSolve: true });
assert.ok(steps.some((s) => s.button && /exclude/i.test(s.button.attr + s.button.label)), 'exclude button in the steps');
assert.doesNotMatch(M.refineAdvice(np), /inspect_part|mesh\.auto_passes/);

// vectors in report tables: no float noise
assert.equal(tidyVec('[-2.753e-14, 4,000, 0.0]', '-2.753e-14, 4,000, 0.0'), '[0, 4,000, 0]');

console.log('s2 verdict ok');
