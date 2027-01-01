// Round-20 e2e findings, console side. Run: node test_r20.mjs
import assert from 'node:assert/strict';
import { reportSource, verdict } from '../static/report-text.js';
import * as M from '../static/fea-model.js';

const sf = { value: 13.828, required: 1.5, pass: true, probe: 'vm_max', stress_MPa: 36.374533, yield_MPa: 503, exclude: [], at: { node: 265, xyz: [0, 80.755, 21.545], step: 'static', support: 'Face 6', connection: null } };

// F5: the formatted report keeps the support-singularity caveat report.md gives
const v = verdict({ analysis: 'static', pass: true, sf });
assert.match(v.sf, /on the held face Face 6, where a calculated stress is often higher than the real one/, v.sf);
assert.match(verdict({ analysis: 'static', pass: true, sf: { ...sf, at: { ...sf.at, support: null, connection: 'BOLT' } } }).sf, /the point lies in the joint BOLT, where/);
assert.match(verdict({ analysis: 'static', pass: true, sf: { ...sf, at: { ...sf.at, support: null, connection: 'M8', connection_region: 'NUT_SEAT' } } }).sf, /joint M8 \(NUT_SEAT\)/);  // r24 F2

// F9 / F15: probe rows folded into the convergence table use the unrounded level values, so one stress rounds one way
const rep = ['Overall: **PASS**.', '',
  '| Convergence (limit 5%) | Coarse | Fine | Change | Result |', '|---|---|---|---|---|', '| vm_max | 36.498123 | 36.374533 | -0.34% | Converged |', '',
  '| Probe | Coarse | Fine |', '|---|---|---|', '| vm_max | 36.498 | 36.375 |', '| bore_vm | 36.498 | 36.375 |', '| bf4 | 175.1 | 170.45 |'].join('\n');
const levels = { coarse: { probes: { vm_max: 36.498123, bore_vm: 36.498123, bf4: 175.1 } }, fine: { probes: { vm_max: 36.374533, bore_vm: 36.374533, bf4: 170.4498 } } };
const src = reportSource({ report: rep, results: { analysis: 'static', pass: true, sf, levels, converged: true }, setup: { probes: { bore_vm: { field: 'S' } } } });
const bore = src.split('\n').find((l) => /bore/.test(l));
assert.ok(bore && /36\.37\b/.test(bore) && !/36\.38/.test(bore), bore);
const bf = src.split('\n').find((l) => /bf4|buckling factor 4/i.test(l));
assert.ok(bf && /170\.4\b/.test(bf) && !/170\.5/.test(bf), bf);

// F3: the "SF NOT COMPUTED" of a report from before 1.0 is replaced once by the record's line; the engine flag alone marks it
const rNo = { analysis: 'static', pass: true, sf: null, sf_missing: true, levels: {} };
assert.equal(M.sfMissing({ sf_missing: true }), true);
const s3 = reportSource({ report: 'Overall: **SF NOT COMPUTED** (the run finished, but nothing checks the result against a limit: no safety factor, fatigue or checks).', results: rNo });
assert.equal((s3.match(/nothing checks the result/g) || []).length, 1, s3);
assert.match(s3, /\*\*CHECKED\*\*/);

// F16: a named probe shows its name in the tree, an inserted one its number
assert.match(M.probeLabel('bore_vm', { field: 'S', comp: 'mises', reduce: 'max', region: { faces: [6] } }), /^bore_vm · Max von Mises/);
assert.equal(M.probeLabel('probe_1', { field: 'S', comp: 'mises', reduce: 'max' }), 'Probe 1 · Max von Mises');

console.log('PASS test_r20.mjs');
