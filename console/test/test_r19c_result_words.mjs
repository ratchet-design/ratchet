// R19c: results and report words. One function for each: the not-proven sentences,
// the name of a selection (regionName), readable maths (mathText). Run: node test_r19c_result_words.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { regionName, nameRegions, mathText, notProven } from '../static/status.js';
import { verdictOf, exNames, vmPeakName } from '../static/fea-model.js';
import { reportSource } from '../static/report-text.js';

const setup = { regions: { ROOT: { faces: [1] }, TIP: { faces: [2] }, AWAY: { box: { x: [2, 20] } }, ZONE: { box: { x: [0, 2] } }, PAIR: { faces: [3, 4, 5] } },
  probes: { vm_max: { region: 'AWAY', field: 'S', comp: 'mises', reduce: 'max' } }, criteria: { exclude: ['ZONE'] } };

// a selection is named by its faces or the box it covers, never by its key
assert.equal(regionName('ROOT', setup), 'Face 1');
assert.equal(regionName('PAIR', setup), 'Faces 3, 4 and 5');
assert.equal(regionName('AWAY', setup), 'the region x 2 to 20 mm');
assert.equal(regionName('ALL', setup), 'ALL');   // not a selection of this setup: left alone
assert.equal(nameRegions('ROOT held in x, y, z. Force 200 N on TIP, outside ZONE. ROOTS stays.', setup),
  'Face 1 held in x, y, z. Force 200 N on Face 2, outside the region x 0 to 2 mm. ROOTS stays.');
assert.deepEqual(exNames({ exclude: ['ZONE'] }, setup), ['the region x 0 to 2 mm']);
assert.ok(!/AWAY/.test(vmPeakName(setup)), vmPeakName(setup));

// formulas as maths
assert.equal(mathText('FL^3/3EI'), 'F L³ / (3 E I)');
assert.equal(mathText('P L^3/(3EI) + P L/(kGA)'), 'P L³ / (3 E I) + P L/(kGA)');
assert.equal(mathText('first\n\nsecond  x'), 'first\n\nsecond  x', 'line breaks stay');
assert.ok(!/\^/.test(mathText('x^2 and y^10')));

// the not-proven block: each line ends in a sentence stop, nothing contradicts itself
const r = { sf: { value: 2.1, required: 1.5, pass: true }, converged: false, pass: true, mesh_passes: { stop: 'singular' }, analysis: 'static' };
const v = verdictOf(r, { setup });
assert.match(v.headline, /^Not proven yet: /);
assert.ok(!/singular peak/.test(v.headline), 'no unexplained term in the first line');
assert.ok(!/looks like/.test(v.plain), v.plain);
assert.match(v.plain, /^The .* has not settled yet\.$/);
assert.ok(!/vm max/.test(notProven('singular')));
const fm = readFileSync(new URL('../static/fea-model.js', import.meta.url), 'utf8');
assert.ok(!/k\.replace\(\/_\/g, ' '\)\} changed/.test(fm), 'the mesh sentence names a probe through probeLabel, never "vm max"');

// the report: selection names and maths in words
const b = { setup, report: 'Supports: ROOT held in x, y, z.\nLoads: force 200 N -Z on TIP\n\n| Check | FEA | Target | Error | Limit | Source | Result |\n|---|---|---|---|---|---|---|\n| tip_uz | -0.075 | -0.0743 | +1.07% | 10% | FL^3/3EI | PASS |\n',
  results: { analysis: 'static', pass: true, sf: { value: 3.3, required: 1.5, pass: true, exclude: ['ZONE'] }, checks: [{ probe: 'tip_uz', source: 'FL^3/3EI' }] } };
const src = reportSource(b);
assert.ok(!/\b(ROOT|TIP|AWAY|ZONE)\b/.test(src), src);
assert.ok(!/FL\^3/.test(src) && /F L³ \/ \(3 E I\)/.test(src), src);
console.log('r19c ok');
