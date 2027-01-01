// Slice W2a: report page shell, empty state and units. Run: node test_w2a_report.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { unitRows, probeUnit } from '../static/report-text.js';

const rd = (f) => readFileSync(new URL('../static/' + f, import.meta.url), 'utf8');
const html = rd('report.html'), js = rd('report.js'), home = rd('home.css');

// units: every probe row of the report tables names its unit, from the probe's field (U = mm, S = MPa, f1.. = Hz)
const probes = { tip_uz: { field: 'U', comp: 'uz' }, vm_away: { field: 'S', comp: 'mises' }, f1: { field: 'F' }, other: { field: 'X' } };
assert.equal(probeUnit('tip_uz', probes), 'mm');
assert.equal(probeUnit('vm_away', probes), 'MPa');
assert.equal(probeUnit('f1', probes), 'Hz');
assert.equal(probeUnit('other', probes), '');
const md = [
  '| Check | FEA | Target |', '|---|---|---|', '| tip_uz | -0.075 | -0.0743 |',
  '| Convergence (limit 5%) | Coarse | Fine |', '| vm_away | 82.9 | 83.8 |', '| Overall | PASS |', '| other | 1 |',
].join('\n');
const out = unitRows(md, probes).split('\n');
assert.equal(out[2], '| tip_uz (mm) | -0.075 | -0.0743 |');   // a Checks row
assert.equal(out[4], '| vm_away (MPa) | 82.9 | 83.8 |');        // a Convergence row
assert.equal(out[0], '| Check | FEA | Target |');               // header rows stay as written
assert.equal(out[5], '| Overall | PASS |');                     // not a probe
assert.equal(out[6], '| other | 1 |');                          // a probe with no known unit is left alone
assert.equal(unitRows(md, null), md);
assert.ok(js.includes('unitRows(reportSource('), 'the report page puts units into its tables');

// same shell as the rest of the console: the header bar and the two style sheets
assert.ok(/<header class="top">[\s\S]*brand-name[\s\S]*<\/header>/.test(html), 'console header on the report page');
assert.ok(html.includes('href="home.css"') && html.includes('href="style.css"'));

// an example (or any part) without results says so in the console's shared empty-state box
assert.ok(js.includes('emptyState(') && js.includes('class="empty-state"') && js.includes('es-title') && js.includes('es-sub'));
console.log('test_w2a_report: PASS');
