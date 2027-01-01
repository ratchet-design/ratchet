// Round-44 e2e findings, console side. Run: node test_r44.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F2: a run that failed only on a verification check gets check advice, never "thicken the weakest section"
const chk = { pass: false, analysis: 'static', converged: true, sf: { value: 3.43, required: 1.5, pass: true },
  checks: [{ probe: 'syy_mid', fea: 16.717, target: 21, err_pct: -20.4, tol_pct: 10, pass: false }] };
const a = M.failAdvice(chk);
assert.match(a, /A verification check missed its target \(syy_mid: FEA 16\.7 vs target 21, -20\.4 % of 10 % allowed\): review the check's target/);
assert.doesNotMatch(a, /Thicken/, 'SF passed: no strength advice');
// a failed SF still gets the strength advice, with the check line beside it
assert.match(M.failAdvice({ ...chk, sf: { value: 1.2, required: 1.5, pass: false } }), /^Thicken the weakest section.*A verification check missed/);
assert.doesNotMatch(M.failAdvice({ ...chk, checks: [{ ...chk.checks[0], pass: true }], pass: true }), /verification check/);

const setup = { analysis: 'static', material: { name: 'Aluminium', E_MPa: 70000, nu: 0.33, yield_MPa: 276 }, criteria: { stress_probe: 'vm_max', sf_required: 1.5 },
  probes: { vm_max: { region: 'ALL', field: 'S', comp: 'mises', reduce: 'max' } }, regions: {}, bcs: [], loads: [] };
// F5: a probe that repeats another (same scope, field, component, reduction) is flagged, pointing at the one it repeats
const dup = { ...setup, probes: { ...setup.probes, probe_1: { region: 'ALL', field: 'S', comp: 'mises', reduce: 'max' } } };
const w = M.validate(dup).find((m) => m.nodeId === 'probe/probe_1' && /same as probe vm_max/.test(m.msg));
assert.ok(w && w.level === 'warn' && w.advisory && w.other === 'probe/vm_max', JSON.stringify(M.validate(dup)));
assert.ok(!M.validate(dup).some((m) => m.nodeId === 'probe/vm_max' && /same as/.test(m.msg)), 'the first one is not flagged');
const diff = { ...setup, probes: { ...setup.probes, probe_1: { region: 'ALL', field: 'S', comp: 's1', reduce: 'max' } } };
assert.ok(!M.validate(diff).some((m) => /same as probe/.test(m.msg)));

console.log('test_r44.mjs: all passed');
