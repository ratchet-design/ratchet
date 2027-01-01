// Round-25 e2e findings, console side. Run: node test_r25.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

const rows = (d) => d.groups.flatMap((g) => g.rows);
const s = { analysis: 'static', material: { name: 'A36', E_MPa: 200000, nu: 0.26, yield_MPa: 250, density_t_mm3: 7.85e-9 }, mesh: { size_mm: 2 } };

// F1: your AI's job (submit_job / optimize_topology) feeds Solution Information: queued, never "not solved" with "To solve"
const q = M.details(s, 'solinfo', { solve: { state: 'running', by: 'agent', queued: true, at: '2026-12-11T20:59:00-06:00' }, savedSetup: s });
const qs = rows(q).find((r) => r.label === 'State').value;
assert.match(qs, /^Queued since \d\d:\d\d$/);   // S1: the State row is the short label; the one long explanation is in the Details alert
assert.ok(!rows(q).some((r) => r.label === 'To solve'), 'no "To solve" while queued');
assert.ok(!(q.actions || []).some((a) => a.id === 'stop'), 'no console Stop action for your AI job');
const r = M.details(s, 'solinfo', { solve: { state: 'running', by: 'agent' }, savedSetup: s });
assert.match(rows(r).find((x) => x.label === 'State').value, /^Running \(your AI's run\)$/);
// still "not solved" with nothing running
const n = M.details(s, 'solinfo', { savedSetup: s });
assert.equal(rows(n).find((x) => x.label === 'State').value, 'not solved');

// F3: a setup naming the library's steel entry (A36) reads as the Structural Steel preset
const det = M.details(s, 'material', { matUnset: false });
assert.equal(rows(det).find((x) => x.label === 'Preset').value, 'structural_steel');
assert.equal(M.MATERIALS.structural_steel.nu, 0.26);

console.log('test_r25: ALL PASS');
