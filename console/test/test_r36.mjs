// Round-36 e2e findings, console side. Run: node test_r36.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F6: buckling-governed advice is brace/stiffen, never "a stronger material"
{
  const a = M.failAdvice({ analysis: 'frame', pass: false, sf: { value: 38.9, required: 2, pass: true }, buckling: { pass: false, global: { value: 1.452 }, member: { value: 6.25 } } });
  assert.match(a, /brace/);
  assert.match(a, /Young's modulus/);
  assert.doesNotMatch(a, /choose a stronger material/);
  assert.match(M.failAdvice({ analysis: 'static', pass: false, sf: { value: 1.1, required: 2, pass: false } }), /stronger material/, 'a yield failure keeps the strength advice');
}
// F3: a node-limit refusal from the agent's run (server sets code/limit on it too) reads as a mesh-size choice
{
  const lim = M.nodeLimit({ state: 'failed', by: 'agent', rc: 5, code: 'node_limit', limit: { level: 'fine', nodes: 873886, cap: 500000, size_mm: 2.5 } });
  assert.match(lim.why, /over the node limit of 500,000/);
  assert.equal(lim.size, 2.5);
  assert.match(lim.next, new RegExp(`Element size ${lim.size} mm\\)`));
}
// F12: a buckle setup takes criteria.buckle_required only
{
  const base = { analysis: 'buckle', buckle: 3, material: { E_MPa: 2000, nu: 0.4 } };
  const errs = (s) => M.validate(s).filter((i) => i.nodeId === 'criteria' && i.level !== 'warn' && i.level !== 'adv').map((i) => i.msg);
  assert.deepEqual(errs({ ...base, criteria: { buckle_required: 3 } }), []);
  assert.ok(errs({ ...base, criteria: { buckle_required: 0 } }).length);
  assert.ok(errs({ ...base, criteria: { sf_required: 2, stress_probe: 'vm_max' } }).some((m) => /only buckle_required/.test(m)));
}
console.log('test_r36.mjs: all assertions passed');
