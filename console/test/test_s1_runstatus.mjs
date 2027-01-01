// S1: the Stop button's label (runstatus.js) and the State and Mode rows of a running solve (fea-model.js)
import assert from 'node:assert/strict';
import { stopLabel } from '../static/runstatus.js';
import * as M from '../static/fea-model.js';

assert.equal(stopLabel({ state: 'queued' }), 'Cancel my wait'); assert.equal(stopLabel({ state: 'running' }), 'Stop');
// the State row and the Mode row use user words
const rows = (d) => d.groups.flatMap((g) => g.rows);
const s = { analysis: 'static', material: { name: 'A36', E_MPa: 200000, nu: 0.26, yield_MPa: 250, density_t_mm3: 7.85e-9 }, mesh: { size_mm: 2 }, bcs: [{ type: 'fixed', region: 'A' }], loads: [{ type: 'force', region: 'B', vector_N: [0, 0, -100] }], regions: { A: { faces: [1] }, B: { faces: [2] } }, probes: { vm_max: { field: 'S', comp: 'mises', stat: 'max' } }, criteria: { sf_required: 1.5, stress_probe: 'vm_max' }, convergence: { probes: ['vm_max'], tol_pct: 5 } };
const d = M.details(s, 'solinfo', { solve: { state: 'running', mode: 'full', at: '2026-12-16T10:00:00-06:00' }, savedSetup: s });
const val = (l) => rows(d).find((r) => r.label === l)?.value;
assert.match(val('State'), /^Running since \d\d:\d\d$/); assert.equal(val('Mode'), 'Full check');
console.log('test_s1_runstatus: all passed');
