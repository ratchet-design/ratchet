// The buttons of the bar while faces are picked (studio/setup.js): the opposite face, a box, only this one, clear. node app/console/test/test_more.mjs
import assert from 'node:assert/strict';
globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {} }); globalThis.localStorage ??= { getItem: () => null, setItem() {} }; globalThis.document ??= { documentElement: { dataset: {} }, querySelector: () => null, addEventListener() {}, createElement: () => ({ style: {} }) }; globalThis.addEventListener ??= () => {}; globalThis.location ??= { search: '', href: '' };
globalThis.requestAnimationFrame ??= () => 0;
const { S, act } = await import('../static/studio/store.js'), { more, across } = await import('../static/studio/setup.js');
const c = [[0, 0, 0], [40, 0, 0], [40, 30, 0], [0, 30, 0], [0, 0, 10], [40, 0, 10], [40, 30, 10], [0, 30, 10]], Q = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]], pos = [], normal = [], index = [], faceOf = [];
Q.forEach((q, f) => { const [a, b, d] = [c[q[0]], c[q[1]], c[q[3]]], u = b.map((x, i) => x - a[i]), v = d.map((x, i) => x - a[i]), n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], l = Math.hypot(...n), o = pos.length / 3; for (const k of q) { pos.push(...c[k]); normal.push(...n.map((x) => x / l)); } index.push(o, o + 1, o + 2, o, o + 2, o + 3); faceOf.push(f + 1, f + 1); });
const setup = { regions: {}, supports: [], loads: [], connections: [] }, id = 'part';
S.M = { rev: 1, bodies: [{ id, pos: new Float32Array(pos), normal: new Float32Array(normal), index: new Uint32Array(index), faceOf: new Uint32Array(faceOf) }], faces: [] }; S.b = { setup, faces: Q.map((_, i) => ({ id: i + 1, type: 'Plane' })) };
S.picking = { live: false, kind: 'named_selection', name: 'NS', id: 'ns/NS', key: 'faces', faces: [1], body: null, also: [], shape: null, side: null };
const far = () => more().find((o) => o.kind === 'opposite'); assert.equal(across(), null);
assert.deepEqual(far()?.faces, [2]); assert.equal(far().words, 'Face 2, opposite'); S.picking.faces = [1, 2]; assert.equal(far(), undefined); S.picking.faces = [1, 5]; assert.deepEqual(far()?.faces, [6]);
S.picking.kind = 'cylindrical'; assert.equal(far(), undefined, 'a hinge has one axis'); 
// the actions behind the buttons, the box and Alt+click
S.picking.kind = 'named_selection'; S.picking.faces = [1]; act.pickMore('opposite'); assert.deepEqual(S.picking.faces, [1, 2]); act.pickBox([{ body: id, face: 3 }, { body: id, face: 4 }]); assert.deepEqual([...S.picking.faces].sort(), [1, 2, 3, 4]);
act.pickOnly({ body: id, face: 5, at: [40, 15, 5] }); assert.deepEqual(S.picking.faces, [5]); act.pickNone(); assert.deepEqual(S.picking.faces, []); act.pickBox([]); assert.equal(S.toast?.t, 'No whole face lies in the box.');
console.log('ok: the opposite face, the box, only this one, clear');
