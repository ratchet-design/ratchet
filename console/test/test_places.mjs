// A circle or a box on a face snaps to the middle, the holes and the edges. Run: node console/test/test_places.mjs
import assert from 'node:assert/strict';
import { placesOf, snapAt, snapSize, around, gridOf } from '../static/studio/places.js';
import { wrongArea, finerFor, covered } from '../static/studio/area.js';
// a plate x 0 to 100, y 0 to 40 at z 5 with a hole of 10 mm at 30, 20: rings of triangles from the hole to the edge
const N = 48, hole = (i) => [30 + 5 * Math.cos(2 * Math.PI * i / N), 20 + 5 * Math.sin(2 * Math.PI * i / N), 5], rim = (i) => { const c = Math.cos(2 * Math.PI * i / N), s = Math.sin(2 * Math.PI * i / N), k = Math.min(c > 1e-9 ? 70 / c : c < -1e-9 ? -30 / c : 1e9, Math.abs(s) > 1e-9 ? 20 / Math.abs(s) : 1e9); return [30 + k * c, 20 + k * s, 5]; };
const T = []; for (let i = 0; i < N; i++) { const [a, b, c, d] = [hole(i % N), hole((i + 1) % N), rim((i + 1) % N), rim(i % N)]; T.push([a, d, c], [a, c, b]); }
const P = placesOf(T, 2), a = { kind: 'circle', face: 1, n: 2, at: [60, 20], size: [12] };
assert.equal(P.at.length, 2); assert.deepEqual(P.at[1].at, [30, 20]); assert.ok(Math.abs(P.at[1].r - 5) < 1e-6, 'the hole');
assert.deepEqual(snapAt(a, [31, 21], P, 1, 1), { at: [30, 20], on: 'hole' }); assert.equal(snapAt(a, [70.3, 20.4], P, 1, 1).at[1], 20, 'in line'); assert.deepEqual(snapAt(a, [70.3, 6.4], P, 1, 1), { at: [70, 6], on: 'at the edge' });
assert.deepEqual(snapSize({ ...a, at: [60, 20] }, 0, 19.6, P, 1, 1), { size: 40, on: 'to the edge' }); assert.equal(snapSize(a, 0, 7.26, P, 0.1, 1).size, 15);
const w = around({ ...a, at: [30, 20] }, P, 2); assert.equal(w.size[0], 17, 'as large as a bolt head'); assert.equal(wrongArea(w, T, 2), ''); assert.match(wrongArea({ ...w, size: [12] }, T, 2), /at least 16 mm wide/); assert.match(wrongArea({ ...w, at: [32, 20] }, T, 2), /not on Face 1/);
assert.equal(around(a, P, 2), a); assert.deepEqual([0.3, 1, 3, 7].map(gridOf), [0.5, 1, 5, 10]); for (const b of [{ ...w, size: [12] }, { ...a, size: [4] }]) { const f = finerFor(b, T, 2); assert.ok(f > 0 && f < 2); assert.equal(wrongArea(b, T, f), '', 'the finer mesh is fine enough'); } assert.equal(finerFor(w, T, 2), null); console.log('ok');

// Ctrl+Z before Apply: each pull goes back by itself; what was changed otherwise is left to the step back of the page
{
  const src = (await import('node:fs')).readFileSync(new URL('../static/studio/ui/area.js', import.meta.url), 'utf8').replaceAll('\r\n', '\n'), one = (re) => src.match(re)[0];
  const S = { sel: 'load/0', draft: { a: 1 } }, act = { undo: () => { S.page = (S.page || 0) + 1; } }, set = new Function('S', 'act', 'now', 'write', 'A', 'bent', 'depthOf', 'movedOf', 'turned', `${one(/^let past = \[\];[\s\S]*?\n};\n/m)}\nconst ${one(/set = \(b, on = false\) => \{.*?\}, now/).slice(0, -5)}; return set;`)(S, act, () => S.draft.a, (a) => { S.draft = { a }; }, { makeArea: (a) => a }, (a) => a, () => 0, () => false, (a) => a);
  set(2); set(3); set(4); act.undo(); assert.equal(S.draft.a, 3); act.undo(); assert.equal(S.draft.a, 2); set(5); act.undo(); assert.equal(S.draft.a, 2); act.undo(); assert.equal(S.draft.a, 1); assert.equal(S.page, undefined); act.undo(); assert.equal(S.page, 1);
  set(7); set(8); set(8.5, true); set(9, true); act.undo(); assert.equal(S.draft.a, 7, 'a whole pull is one step'); act.undo(); assert.equal(S.draft.a, 1); act.undo(); S.page = 1;
  set(6); S.draft = { a: 6, force: 1 }; act.undo(); assert.equal(S.draft.a, 6, 'another field was typed since'); assert.equal(S.page, 2); console.log('ok: step back');
}

{ // the covered part of a face 40 x 20 at z = 0, in two triangles
  const T = [[[0, 0, 0], [40, 0, 0], [40, 20, 0]], [[0, 0, 0], [40, 20, 0], [0, 20, 0]]], near = (x, y) => assert.ok(Math.abs(x - y) < 1e-6 * y, `${x} ${y}`), c = { kind: 'circle', n: 2, at: [20, 10], size: [10] };
  near(covered(c, T), 25 * Math.PI); near(covered({ ...c, at: [40, 10] }, T), 12.5 * Math.PI); near(covered({ ...c, size: [500] }, T), 800); near(covered({ ...c, kind: 'box', at: [38, 10], size: [10, 6] }, T), 42); near(covered(c, T, -0.5), 50 * Math.PI); assert.equal(covered({ ...c, at: [100, 100] }, T), 0); near(covered({ ...c, kind: 'box', size: [90, 90] }, T), 800); console.log('ok: covered');
}

{ // the head and the washer of the bolt that goes through a hole
  const { pressesOf } = await import('../static/studio/places.js'), { boltSizeFor } = await import('../static/fea-model.js'), of = (d) => pressesOf(boltSizeFor(d), d / 2).map((x) => `${x.name} ${x.d}`);
  assert.deepEqual(of(9), ['M8 head 13', 'M8 washer 16']); assert.deepEqual(of(11), ['M10 head 16', 'M10 washer 20']); assert.deepEqual(of(2), []); assert.deepEqual(of(90), []); console.log('ok: sizes');
}
assert.deepEqual(snapAt({ size: [0] }, [50, 50], { lo: [0, 0], hi: [100, 100], at: [] }, 4, 1), { at: [50, 50], on: '' }, 'an L: its middle is off the face and it has no hole');
