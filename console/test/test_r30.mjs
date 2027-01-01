// Round-30 e2e findings, console side. Run: node test_r30.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F3: the part page's Results panel gives the fail advice (near-excluded singularity: "Widen BORE") for a FAIL
const r = { pass: false, converged: false, change_pct: { verdict: 10.09 }, sf: { value: 18.7, required: 1.5, pass: true, exclude: ['BORE'], at: { xyz: [18, 80, 23], near_excluded: { region: 'BORE', name: 'BORE', gap_mm: 0.7, limit_mm: 1.5 } } } };
assert.match(M.failAdvice(r, null, { regions: { BORE: { faces: [6] } }, criteria: { exclude: ['BORE'] } }), /0\.7 mm from the excluded region BORE.*Widen BORE/);
// F4: a queued solve reads queued in the Results panel and the Details progress, not "Solving" or "Running for"
assert.equal(M.queueStateOf({ queue_state: 'queued' }, {}), 'queued');
assert.equal(M.queueStateOf(null, { queued: true }), 'queued');                       // stored status without queue_state
assert.equal(M.queueStateOf({ queue_state: 'started' }, { queued: true }), 'started'); // the server's state wins over the stale flag
assert.equal(M.queueStateOf({ queue_state: 'stopped-in-queue' }, { queued: true }), 'stopped-in-queue');
assert.equal(M.queueStateOf(null, {}), 'started');
// F8: an unknown region says how to make one and lists the existing Named Selections
const v = M.validate({ analysis: 'static', regions: { FIX: { faces: [6] } }, bcs: [{ region: 'FIX', dofs: [1, 2, 3] }], criteria: { exclude: ['BORE'] } });
assert.match(M.unknownRegion('BORE', { FIX: {} }), /Unknown region "BORE": make it first under Model > Named Selections \(right-click > Named Selection\); existing: FIX/);
assert.ok(v.some((x) => /Named Selections/.test(x.msg)), JSON.stringify(v));

// F9: with criteria.exclude the Safety Factor's stress probe reads as the verdict stress outside the excluded regions
const s = { analysis: 'static', probes: { vm_max: { field: 'S', comp: 'mises', reduce: 'max', region: 'ALL' } }, criteria: { stress_probe: 'vm_max', exclude: ['BORE'], sf_required: 1.5 }, material: { yield_MPa: 503 } };
const d = M.details(s, 'criteria', {});
assert.match(JSON.stringify(d), /Verdict stress \(outside BORE\)/);
// F12: a new support is saved with its name, and a single support's reaction is labelled with it
const ins = M.insert({}, 'fixed', { faces: [6] }), ins2 = M.insert(ins.setup, 'fixed', { faces: [7] });
assert.equal(ins.setup.bcs[0].name, 'Fixed Support');
assert.equal(ins2.setup.bcs[1].name, 'Fixed Support 1');
console.log('test_r30: all pass');
