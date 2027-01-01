// R19h (UX-1004): a check judged against a stale hand-calc target (pass null) never fails the verdict. Run: node test_r19h.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

const base = { analysis: 'static', converged: true, mesh_checked: true, pass: true, sf: { value: 2.2, required: 1.5, pass: true } };
const stale = { probe: 'tip_uz', fea: -0.1126, target: -0.0743, err_pct: null, tol_pct: 10, pass: null };
const failed = { ...stale, err_pct: 51.6, pass: false };

assert.equal(M.judgedChecks({ checks: [stale] }).length, 0);
assert.equal(M.judgedChecks({ checks: [failed] }).length, 1);
const v = M.verdictOf({ ...base, checks: [stale] });
assert.ok(!/analytical check failed/.test(JSON.stringify(v)), 'a stale target is no failed check');
assert.equal(M.failReasons({ ...base, checks: [stale] }).length, M.failReasons(base).length);
assert.ok(M.failReasons({ ...base, pass: false, checks: [failed] }).join(' ').includes('analytical check failed'), 'a real miss still reads as a miss');
// a run judged only by a not-comparable check has nothing behind its Pass
assert.equal(M.sfMissing({ analysis: 'static', pass: true, checks: [stale] }), true);
assert.equal(M.noSfReq({ pass: true, checks: [stale] }), false);
assert.equal(M.noSfReq({ pass: true, checks: [{ ...stale, pass: true }] }), true);
console.log('r19h ok');
