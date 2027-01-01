// Wave 4: the shipped demo part is finished and current; out-of-date wording is said once. Run: node test_w4.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { reportSource, verdict, wasWord } from '../static/report-text.js';
import { revStale } from '../static/status.js';

const fx = (f) => readFileSync(new URL('../fixtures/demo-part/' + f, import.meta.url), 'utf8');
// 1. the demo part's stored state is finished: its status is past the Analysis step, so no screen calls its result an earlier revision (status.js revStale)
const st = JSON.parse(fx('status.json')), res = JSON.parse(fx('results.json'));
assert.deepEqual([st.gate, st.state, st.waiting_on], ['done', 'done', []]);
for (const geomNewer of [undefined, null, false]) assert.equal(revStale(st, res, geomNewer), false, `demo result is current (geomNewer ${geomNewer})`);
// the same part sitting at an open CAD review IS stale: the test fixtures that need that state build it from a copy (test_server.py reopen_cad_review)
assert.equal(revStale({ gate: 'cad_review', state: 'waiting' }, res, null), true);

// 3. out-of-date wording: the banner says whose results these are, once; the body only says "was PASS", and says it once per sentence of the verdict
const b = { results: res, setup: JSON.parse(fx('setup.json')), report: fx('report.md'), dfm: null };
const old = reportSource(b, false, 'earlier revision');
assert.ok(!/earlier revision/.test(old), 'the body does not repeat the banner');
assert.ok(!/Overall/.test(old), 'no third verdict sentence under the banner and the summary');
assert.ok(/Required 1\.5: was PASS\./.test(old));
const analysis = old.split(/\n\n/).find((x) => /Coarse mesh/.test(x));
assert.ok(analysis && (analysis.match(/was PASS/g) || []).length === 0, analysis);   // the Analysis paragraph holds no verdict at all
assert.ok(!/ \.\s*$|nodes\s\./m.test(analysis), 'no stray full stop left where the Overall sentence was');
assert.equal(wasWord('PASS'), 'was PASS');
assert.equal(verdict(res, false, 'earlier revision').overall, '');
const cur = reportSource(b, false, '');
assert.ok(/Overall: \*\*PASS\*\*/.test(cur) || /Overall: PASS/.test(cur), 'a current result keeps its Overall line');

console.log('w4 ok');
