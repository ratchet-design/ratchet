// Round-28 e2e findings, console side. Run: node test_r28.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F2: an unconverged verdict stress 1.4 mm from an excluded bolt seat gets the singularity advice beside the refine advice
const setup = { regions: { NUT_SEAT: { box: { x: [0, 10], y: [0, 10], z: [0, 0.45] } }, FIX: { box: { x: [90, 100] } } }, criteria: { exclude: ['FIX', 'NUT_SEAT'] } };
const r = { analysis: 'static', pass: false, converged: false, change_pct: { verdict: 15.92 }, sf: { value: 2.06, required: 2, pass: true, exclude: ['FIX', 'NUT_SEAT'], at: { xyz: [5, 5, 1.85], near_excluded: { region: 'NUT_SEAT', name: 'NUT_SEAT', gap_mm: 1.4, limit_mm: 3 } } },
  levels: { coarse: { stress: 144.2 }, fine: { stress: 121.3 } } };
const adv = M.failAdvice(r, null, setup);
assert.match(adv, /The mesh did not converge/, 'F2: refine advice kept');
assert.match(adv, /\d(\.\d)? mm from the excluded region NUT_SEAT: .*singularity.*Widen NUT_SEAT/, 'F2: singularity advice: ' + adv);
assert.ok(!/excluded region/.test(M.failAdvice({ ...r, sf: { ...r.sf, at: { xyz: [50, 50, 20] } } }, null, setup)), 'F2: a far peak gets no singularity line');
assert.ok(!/excluded region/.test(M.failAdvice({ ...r, sf: { ...r.sf, at: { xyz: [5, 5, 1.85] } } })), 'F2: no setup and no engine near_excluded, no claim');
// F6: a modal result's frequencies, sorted by mode, and its lowest
const mr = { analysis: 'modal', levels: { coarse: { probes: { f1: 836 } }, fine: { probes: { f10: 2000, f2: 835.26, f1: 835.17, vm_max: 3 } } } };
assert.deepEqual(M.modalFreqs(mr).map(([k]) => k), ['f1', 'f2', 'f10']);
assert.deepEqual(M.lowestFreq(mr), ['f1', 835.17]);
assert.equal(M.lowestFreq({ analysis: 'static', levels: { fine: { probes: { vm_max: 3 } } } }), null);
console.log('test_r28: all passed');
