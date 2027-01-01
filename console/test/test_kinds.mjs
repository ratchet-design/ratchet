// Words and one-click steps for the kinds of check other than static stress. Run: node test_kinds.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { withCompare } from '../static/studio/model.js';

const rd = (f) => readFileSync(new URL('../static/' + f, import.meta.url), 'utf8');
const cmp = (s) => withCompare(s).convergence;

// "Compare them": the engine compares only what convergence.probes names, so the step has to fill it
assert.deepEqual(cmp({ analysis: 'modal' }).probes, ['f1']);
assert.deepEqual(cmp({ analysis: 'thermal', probes: { T_tip: { field: 'T', stat: 'avg' } } }).probes, ['T_tip'], 'saved probes are used first');
assert.equal(cmp({ analysis: 'modal' }).tol_pct, 2);
assert.equal(cmp({ analysis: 'modal', convergence: { tol_pct: 5 } }).tol_pct, 5, 'a tolerance that was set stays');
for (const analysis of ['static', 'thermal']) { const s = withCompare({ analysis }); assert.ok(s.convergence.probes.length === 1 && s.probes[s.convergence.probes[0]], `${analysis}: the value that is compared is a probe of the setup`); }
const s0 = { analysis: 'static' }; withCompare(s0); assert.deepEqual(s0, { analysis: 'static' }, 'the setup that came in is not changed');

// nothing asked for is never a pass, on the page and in the report
const rep = rd('report.js'); assert.ok(rep.includes("'Checked, no limit set', 'rp-verdict-none'") && !/PASS[^\n]{0,80}no limit set/.test(rep), 'the report says Checked where no limit is set');
assert.ok(!rep.includes('unjudged(r).why'), 'the report heading has the word of the page, Checked, and not SF NOT COMPUTED');
assert.ok(!rd('studio/ui/tree.js').includes("?? 'not set'}`"), 'a missing buckling limit is not written as "≥ not set"');
assert.ok(!rd('studio/ui/readout.js').includes('Add a probe to check it'), 'a probe alone does not compare the meshes');
// the verdict's card is headed as the page names the analysis: fatigue is solved as static load cases, but nobody chose "Static stress"
const head = rd('studio/ui/why.js').match(/<div class="menu why"><h3>\$\{esc\((.+?)\)\}: /)[1], named = rd('studio/store.js').match(/anShown = (\(\) => \{.+?\n?.*?\});/)[1];
const heading = (setup) => { const S = { b: { setup } }, ANALYSES = [{ id: 'static', name: 'Static stress' }, { id: 'fatigue', name: 'Fatigue' }], analysisOf = () => ANALYSES[0], an = analysisOf; return new Function('S', 'ANALYSES', 'analysisOf', 'an', 'isFrame', `const anShown = ${named}; return ${head};`)(S, ANALYSES, analysisOf, an, () => false); };
assert.equal(heading({ analysis: 'static', fatigue: { Sf_MPa: 250 } }), 'Fatigue', 'a fatigue part\'s card says Fatigue'); assert.equal(heading({ analysis: 'static' }), 'Static stress');
const req = rd('studio/ui/why.js').match(/<label for="req">\$\{(.+?)\}<\/label>/)?.[1], label = (setup) => new Function('S', `return ${req}`)({ b: { setup } });
assert.equal(label({ analysis: 'static', fatigue: {} }), 'Needed safety factor', 'under a failed fatigue factor the field says which number it sets'); assert.equal(label({ analysis: 'static' }), 'Needed');

// the mass of an assembly is compared with the mass of an assembly: while one density is unknown the card shows the first part alone, and that number is remembered as such
const out = rd('studio/ui/readout.js'), cut = (a) => { const i = out.indexOf(`\n${a}`) + 1; assert.ok(i, a); return out.slice(i, out.indexOf(a.startsWith('function') ? '\n}' : '\n', i + 1) + (a.startsWith('function') ? 2 : 0)); };
const card = new Function('num', 'esc', 'grams', 'S', `let said = {}, old = null, tails = [], aged = false; ${['const bare', 'function line', 'const delta = ', 'const total', 'function masses'].map(cut).join('\n')}
  return (n, was) => { said = {}; old = was && { said: was }; return { html: masses(n, null), said }; };`)((x, d) => x.toFixed(d), String, (kg) => [kg * 1000, 'g', 2], { M: { bodies: [1, 2] } });
const half = card({ mass: 0.0043, list: [{ name: 'Lower', kg: 0.0043 }, { name: 'Upper', kg: null }] }), whole = card({ mass: 0.0043, list: [{ name: 'Lower', kg: 0.0043 }, { name: 'Upper', kg: 0.0043 }] }, half.said);
assert.ok(whole.html.includes('8.60') && !whole.html.includes('was 4.30'), `one part is not "was" of the whole: ${whole.html}`);
assert.ok(card({ mass: 0.0043, list: [{ name: 'Lower', kg: 0.0043 }, { name: 'Upper', kg: 0.0050 }] }, whole.said).html.includes('was 8.60'), 'a whole that changed still says what it was');
console.log('test_kinds: PASS');
