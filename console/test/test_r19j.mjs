// R19j: one validate input everywhere, named run buttons, one name for the AI. Run: node test_r19j.mjs
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import * as M from '../static/fea-model.js';
const rd = (f) => readFileSync(new URL('../static/' + f, import.meta.url), 'utf8');

// (1) the fit check reads the geometry's holes: a bolt that does not fit the picked hole is named, and nothing is said while no holes are known
const setup = (d) => ({ analysis: 'static', material: { preset: 'steel' }, regions: { HEAD: { faces: [3] }, THR: { faces: [7] } }, connections: [{ name: 'Bolt', type: 'bolt', head: 'HEAD', thread: 'THR', d_mm: d }] });
const holes = [{ id: 7, d_mm: 14, d_txt: '14 mm' }];
const fit = (ctx) => M.validate(setup(16), ctx).some((v) => /does not fit the picked hole/.test(v.msg));
assert.ok(fit({ holes })); assert.ok(!fit({}));
assert.doesNotMatch(rd('fea-model.js'), /validate\((s|setup)\)/, 'no validate call without ctx inside the model');

// (4) user text names the real buttons: no bare "Solve" button word in the static text
const bare = /\bSolve (turns|is blocked|is off|are off|again|buttons?|stays off)|and Solve\b|practice Solve|>Solve<|press Solve|Save and Solve/;
for (const f of readdirSync(new URL('../static/', import.meta.url)).filter((f) => /\.(js|html)$/.test(f) && !/^three|^Orbit/.test(f)))
  rd(f).split('\n').filter((l) => !/^\s*(\/\/|\*)/.test(l)).forEach((l, i) => assert.doesNotMatch(l, bare, `${f}:${i + 1} names a Solve button that does not exist`));
assert.match(M.READY_WORD, /Full check/);

// (5) one name for the AI helper in user text
for (const f of readdirSync(new URL('../static/', import.meta.url)).filter((f) => /\.(js|html)$/.test(f) && !/^three|^Orbit/.test(f)))
  rd(f).split('\n').filter((l) => !/^\s*(\/\/|\*)/.test(l)).forEach((l, i) => assert.doesNotMatch(l.replace(/\/\/.*$/, ''), /\b[Tt]he (AI )?agent\b|\bAI agent\b|\ban agent\b/, `${f}:${i + 1} calls the AI helper something other than "your AI"`));

// (5b) the AI helper's name has one source (static/names.js): no other script spells it in a string
for (const f of readdirSync(new URL('../static/', import.meta.url)).filter((f) => /\.js$/.test(f) && !/^three|^Orbit|^names\.js$/.test(f)))
  rd(f).split('\n').filter((l) => !/^\s*(\/\/|\*)/.test(l)).forEach((l, i) => assert.doesNotMatch(l.replace(/\s\/\/.*$/, ''), /[Yy]our AI/, `${f}:${i + 1} spells the AI helper's name itself: use AI_NAME from names.js`));
assert.match(rd('names.js'), /AI_NAME = 'your AI'/);
console.log('ok test_r19j');
