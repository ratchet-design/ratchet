// Round-31 e2e findings, console side. Run: node test_r31.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F2: Convergence Details say the verdict stress replaced the stress probe in the last solve
const s = { analysis: 'static', regions: { BORE_ZONE: { faces: [6] } }, probes: { tip_uz: { region: 'BORE_ZONE', field: 'U', comp: 'z', reduce: 'max' }, vm_max: { region: 'ALL', field: 'S', comp: 'mises', reduce: 'max' } },
  convergence: { probes: ['tip_uz', 'vm_max'], tol_pct: 5 }, criteria: { stress_probe: 'vm_max', sf_required: 2, exclude: ['BORE_ZONE'] } };
const res = { analysis: 'static', change_pct: { tip_uz: 0.5, verdict: 1.05 }, sf: { probe: 'vm_max', exclude: ['BORE_ZONE'], exclude_names: ['BORE_ZONE'] }, levels: { fine: { probes: { tip_uz: 0.12, vm_max: 103.8 } } } };
const dj = JSON.stringify(M.details(s, 'convergence', { results: res }));
assert.match(dj, /was replaced by Verdict stress \(outside Face 6\) in the convergence check/);
assert.doesNotMatch(JSON.stringify(M.details(s, 'convergence', { results: { ...res, change_pct: { tip_uz: 0.5, vm_max: 1.03 } } })), /replaced by Verdict stress/);

console.log('test_r31.mjs: all pass');
