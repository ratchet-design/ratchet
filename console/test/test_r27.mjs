// Round-27 e2e findings, console side. Run: node test_r27.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';
import { CHANGE_WORD } from '../static/status.js';

const s = { analysis: 'static', material: { name: 'A36', E_MPa: 200000, nu: 0.26, yield_MPa: 250, density_t_mm3: 7.85e-9 }, mesh: { size_mm: 2 },
  bcs: [{ type: 'fixed', region: 'A' }], loads: [{ type: 'force', region: 'B', vector_N: [0, 0, -100] }], regions: { A: { faces: [1] }, B: { faces: [2] } },
  probes: { vm_max: { field: 'S', comp: 'mises', stat: 'max' } }, criteria: { sf_required: 1.5, stress_probe: 'vm_max' }, convergence: { probes: ['vm_max'], tol_pct: 5 } };
const results = { analysis: 'static', converged: false, pass: false, sf: { value: 3.2, required: 1.5, pass: true },
  levels: { fine: { probes: { vm_max: 80 }, equilibrium: { static: { reaction_force: [0, 0, 100], reaction_moment: [1, 2, 3], applied_force: [0, 0, -100] } } } } };

// F10: a support's Details shows the reaction of the last solve
const d = M.details(s, 'bc/0', { results, facesCount: 3 });
const rows = d.groups.flatMap((g) => g.rows);
assert.ok(rows.some((r) => r.key === 'out.rf' && /Reaction force/.test(r.label)), 'support reaction row');
// F12: the Results chip names mesh convergence, and a Fail lists its reasons
assert.deepEqual(M.failReasons({ converged: false, sf: { pass: true } }), ['mesh not converged']);
// F2: which messages at a gate are a change request
assert.equal(M.redoGate('cad_review', 'change'), 'cad');
assert.equal(M.redoGate('report', 'rerun with finer mesh'), 'analysis');
assert.equal(M.redoGate('report', 'accept'), null, 'an accept is no change request');
assert.equal(CHANGE_WORD, 'Changes requested');
console.log('test_r27: all passed');
