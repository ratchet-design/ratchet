// Results: the line of a number remembers its text only, and the probe along a line. Run: node test_r4_results.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
const src = (p) => readFileSync(new URL(`../static/studio/${p}`, import.meta.url), 'utf8').replace(/\r/g, '');

{ // a number written in a colour is quoted later without its tag
  const s = src('ui/readout.js'), from = s.search(/(const bare = .*\n)?function line\(/), body = s.slice(from, s.indexOf('\n}\n', from) + 2);
  const make = new Function('esc', 'old0', `let said = {}, old = old0, aged = false, tails = []; ${body} return { line, said, tails };`), esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const a = make(esc, null); a.line('Safety factor', '<span class="est">~4.62</span>', '', '');
  const b = make(esc, { said: a.said }); b.line('Safety factor', '4.88', '', ''); assert.equal(b.tails[0], 'was ~4.62');
  const c = make(esc, { said: { 'Safety factor': '<span class="est">~4.62</span>' } }); c.line('Safety factor', '4.88', '', ''); assert.equal(c.tails[0], 'was ~4.62', 'remembered by an older page');
  const d = make(esc, { said: { 'Safety factor': '4.62' } }); d.line('Safety factor', '<span class="est">~4.88</span>', '', ''); assert.equal(d.tails[0], 'checked 4.62');
}
{ // a plate of 4 x 4 squares with a wall up at x = 4; the value is x + height
  const s = src('onface.js'), cut = (a, b) => s.slice(s.indexOf(a), s.indexOf(b)), lineOf = new Function(`${cut('const at3 =', '// { lo, hi')} ${cut('export function lineOf', 'const body =').replace('export ', '')} return lineOf;`)();
  const build = (skip) => { const pos = [], node = [], index = [], faceOf = [], ids = new Map(), at = (f, p) => { const k = `${f}|${p}`; if (!ids.has(k)) { ids.set(k, pos.length / 3); pos.push(...p); const n = String(p); if (!ids.has(n)) ids.set(n, ids.size + 1e4); node.push(ids.get(n)); } return ids.get(k); };
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) for (const [f, P] of [[1, (x, y) => [x, y, 0]], [2, (x, y) => [4, y, x]]]) { if (skip?.(f, i, j)) continue; const q = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(([x, y]) => at(f, P(x, y))); index.push(q[0], q[1], q[2], q[0], q[2], q[3]); faceOf.push(f, f); }
    const F = Float64Array.from({ length: pos.length / 3 }, (_, v) => pos[3 * v] + pos[3 * v + 2]); return { b: { pos, node, index, faceOf }, F }; };
  const end = (b, face, p, n) => { for (let t = 0; t < b.faceOf.length; t++) { if (b.faceOf[t] !== face) continue; const tri = [0, 1, 2].map((k) => b.index[3 * t + k]), [A, B, C] = tri.map((v) => (face === 1 ? [b.pos[3 * v], b.pos[3 * v + 1]] : [b.pos[3 * v + 2], b.pos[3 * v + 1]])), D = (B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1]), u = ((p[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (p[1] - A[1])) / D, w = ((B[0] - A[0]) * (p[1] - A[1]) - (p[0] - A[0]) * (B[1] - A[1])) / D; if (u >= -1e-9 && w >= -1e-9 && u + w <= 1 + 1e-9) return { tri, w: [1 - u - w, u, w], n }; } };
  const up = [0, 0, 1], out = [-1, 0, 0], near = (a, b, why) => assert.ok(Math.abs(a - b) < 1e-4, `${why}: ${a}, not ${b}`), { b, F } = build();
  for (const [p, q] of [[[0.3, 0.4], [3.6, 2.7]], [[0, 0], [4, 4]], [[0, 1], [4, 1]], [[1, 1], [3, 1]]]) { const L = lineOf(b, end(b, 1, p, up), end(b, 1, q, up), F); assert.ok(L, `${p} to ${q}`); near(L.at(-1).s, Math.hypot(q[0] - p[0], q[1] - p[1]), 'length'); for (const x of L) { near(x.v, x.p[0], 'value'); near(x.s, Math.hypot(x.p[0] - p[0], x.p[1] - p[1]), 'way'); } }
  const W = lineOf(b, end(b, 1, [2.2, 1.3], up), end(b, 2, [1.5, 1.3], out), F); near(W.at(-1).s, 1.8 + 1.5, 'over the corner'); near(W.at(-1).v, 5.5, 'value on the wall');
  const H = build((f, i, j) => f === 1 && i === 2 && j === 1); assert.equal(lineOf(H.b, end(H.b, 1, [0.5, 1.4], up), end(H.b, 1, [3.6, 1.6], up), H.F), null, 'a gap in between');
}
{ // probed points go into the report of their own result only
  const { markOf, probedRows, probedTable, topped } = await import('../static/studio/probed.js'), r = { analysis: 'static', sf: { value: 1.62 }, levels: { fine: { probes: { vm: 268 } } } };
  const text = JSON.stringify({ mark: markOf(r), rows: [['Probe', 'Stress (MPa)'], [1, '147']] });
  assert.equal(probedRows(text, structuredClone(r)).length, 2); assert.equal(probedRows(text, { ...r, sf: { value: 1.63 } }), null, 'another result'); assert.equal(probedRows(text, null), null); assert.equal(probedRows('{', r), null); assert.equal(probedRows(null, r), null);
  assert.ok(topped('sf', 10) && !topped('sf', 9.99) && !topped('stress', 10) && topped('sf', 1000));
  assert.ok(probedTable([['<b>'], ['1']], (x) => x.replace(/</g, '&lt;')).includes('&lt;b>'));
}
{ // Compare: an older step has stress only, so both sides show stress, and the chosen colours come back after it
  const m = src('more.js'), fn = m.slice(m.indexOf('async function compare('), m.indexOf('Object.assign(act, {')), st = src('store.js'), off = st.match(/compareOff\(\) \{.*\},/)[0].replace(/,$/, '');
  const run = async (show, then) => { const S = { show }, sides = { 1: ['stress'], 2: ['stress', 'umag', 'sf'], 3: ['stress'] }, side = async (id) => ({ M: { bodies: [{ fields: Object.fromEntries(sides[id].map((k) => [k, [1]])) }] } });
    const { compare, act } = new Function('S', 'side', 'emit', `${fn} const act = { ${off} }; return { compare, act };`)(S, side, () => {}); await compare(1, 2); await compare(3, 2); const seen = S.show; then?.(S); act.compareOff(); return [seen, S.show, S.compare]; };
  assert.deepEqual(await run('umag'), ['stress', 'umag', null]); assert.deepEqual(await run('sf'), ['sf', 'sf', null]); assert.deepEqual(await run('stress'), ['stress', 'stress', null]);
  assert.deepEqual(await run('umag', (S) => { S.show = 'sf'; }), ['stress', 'sf', null], 'colours chosen while comparing stay');
}
console.log('test_r4_results.mjs: all passed');
