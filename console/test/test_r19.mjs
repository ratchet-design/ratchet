// Round-19 e2e findings, console side. Run: node test_r19.mjs
import assert from 'node:assert/strict';
import { revStale } from '../static/status.js';
import { md } from '../static/md.js';
import { reportSource } from '../static/report-text.js';
import * as M from '../static/fea-model.js';

// F1/F10: an escaped pipe stays inside its table cell; a row keeps the header's cell count
const h = md('| a | b | c |\n|---|---|---|\n| s | 1% of \\|M\\| 5 N mm | x |\n');
assert.equal((h.match(/<td/g) || []).length, 3, h);
assert.match(h, /1% of \|M\| 5 N mm/);

// F2: a known geometry age decides at the setup and analysis gates; the gate rule stands when it is unknown
const R = { pass: true };
assert.equal(revStale({ gate: 'analysis', state: 'running' }, R, false), false);   // frame solved once, then set_status(analysis)
assert.equal(revStale({ gate: 'analysis', state: 'running' }, R, true), true);
assert.equal(revStale({ gate: 'setup', state: 'running' }, R, false), false);
assert.equal(revStale({ gate: 'cad', state: 'running' }, R, false), true);          // your AI is reworking the CAD
assert.equal(revStale({ gate: 'analysis', state: 'running' }, R), true);             // unknown: the gate rule
assert.equal(revStale({ gate: 'report', state: 'done' }, R, true), false);
// F3/F9: the part page's Report pane uses report.html's text: the verdict stress outside the excluded regions, units on convergence rows
const b = {
  report: '# Coupler\n\nSafety factor 10.27 = yield 460 / criteria stress vm_max 44.8 MPa @ step fwd (regions excluded: HOLES), required 2: PASS.\n\n| Convergence | Coarse | Fine | Change | Pass |\n|---|---|---|---|---|\n| verdict stress (outside HOLES) | 46.014143 | 44.812157 | -2.61% | yes |\n',
  results: { pass: true, sf: { value: 10.265, yield_MPa: 460, stress_MPa: 44.812, required: 2, exclude: ['HOLES'], probe: 'vm_max' }, levels: { fine: { probes: { vm_max: 45 } } } },
  setup: { probes: { vm_max: { region: 'ALL', field: 'S' } } },
};
const t = reportSource(b);
assert.doesNotMatch(t, /all regions/, t);
assert.match(t, /verdict stress 44\.81 MPa\)/, t);
assert.match(t, /left out of the verdict: HOLES/);
assert.match(t, /verdict stress \(outside HOLES\) \(MPa\) \| 46\.01 \| 44\.81 \|/, t);
// F8: a frame's Yield Safety Factor details show the member stress
const fs = { analysis: 'frame', material: { name: '4130', yield_MPa: 460 }, criteria: { sf_required: 2 }, frame: { nodes: { A: [0, 0, 0], C: [500, 0, 500] }, sections: { T: { tube: { od_mm: 25.4, t_mm: 1.65 } } }, members: [{ name: 'AC', a: 'A', b: 'C', section: 'T' }], supports: [{ node: 'A', dofs: [1, 2, 3, 4, 5, 6] }], loads: [{ node: 'C', force: [0, 0, -1000] }] } };
const fr = { analysis: 'frame', pass: true, sf: { value: 37.86, member: 'AC', step: 'static', pass: true, required: 2 }, members: [{ name: 'AC', steps: { static: { vm_MPa: 12.15 } } }] };
const d = M.details(fs, 'criteria', { results: fr, frame: true });
assert.equal(d.groups.flatMap((g) => g.rows).find((r) => r.key === 'out.vm')?.value, 12.15);

console.log('PASS test_r19.mjs');
