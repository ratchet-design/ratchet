// Hand-worked checks for the bolt size, preload and picked-face helpers in fea-model.js
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// size from hole diameter: largest M size that fits (8.4 -> M8, 9 -> M8, 7.9 -> M6, 2.9 -> none)
assert.equal(M.boltSizeFor(8.4), 'M8');
assert.equal(M.boltSizeFor(8), 'M8');
assert.equal(M.boltSizeFor(9), 'M8');
assert.equal(M.boltSizeFor(7.9), 'M6');
assert.equal(M.boltSizeFor(36.5), 'M36');
assert.equal(M.boltSizeFor(2.9), null);

// default preload: 0.75 * 580 * As (600 above M16), down to a full 100 N. M8: 435 * 36.6 = 15921 -> 15900. M6: 435 * 20.1 = 8743 -> 8700
assert.equal(M.boltPreloadFor('M8'), 15900);
assert.equal(M.boltPreloadFor('M6'), 8700);
assert.equal(M.boltPreloadFor('M7'), null);

// deleting a pin takes its two regions with it; a region another item still uses stays
{
  const pin = () => ({ regions: { PIN_END1: { faces: [1] }, PIN_END2: { faces: [2] } }, connections: [{ name: 'Pin', type: 'pin', a: 'PIN_END1', b: 'PIN_END2', dofs: [1, 2, 3], k_N_per_mm: null }] });
  const del = M.remove(pin(), 'conn/0');
  assert.ok(!del.error);
  assert.equal(del.setup.connections.length, 0);
  assert.ok(!('PIN_END1' in del.setup.regions) && !('PIN_END2' in del.setup.regions));
  const kept = pin();
  kept.connections.push({ name: 'Other', type: 'contact', a: 'PIN_END1', b: 'PIN_END2', friction: 0, stiffness: null });
  const k2 = M.remove(kept, 'conn/0').setup;
  assert.ok('PIN_END1' in k2.regions);
}

// a 9 mm hole (R 4.5) through PART z 0..10 and UPPER z 10..20, 8 facets, rings of outer radius 10
function holeMesh() {
  const V = [], TR = [], FI = [], TB = [];
  const add = (x, y, z) => { V.push(x, y, z); return V.length / 3 - 1; };
  const N = 8, cx = 20, cy = 20;
  const at = (r, i, z) => add(cx + r * Math.cos((2 * Math.PI * i) / N), cy + r * Math.sin((2 * Math.PI * i) / N), z);
  const quad = (a, b, c, d, fid, body) => { TR.push(a, b, c, a, c, d); FI.push(fid, fid); TB.push(body, body); };
  for (let i = 0; i < N; i++) {
    const j = (i + 1) % N;
    const r0 = at(4.5, i, 0), r1 = at(4.5, j, 0), r10 = at(4.5, j, 10), r10b = at(4.5, i, 10);
    quad(r0, r1, r10, r10b, 7, -1);
    const s0 = at(4.5, i, 10), s1 = at(4.5, j, 10), s20 = at(4.5, j, 20), s20b = at(4.5, i, 20);
    quad(s0, s1, s20, s20b, 8, 0);
    quad(r0, r1, at(10, j, 0), at(10, i, 0), 5, -1);
    quad(s20b, s20, at(10, j, 20), at(10, i, 20), 3, 0);
  }
  return { vertices: V, triangles: TR, face_ids: FI, tri_body: TB, bodies: ['UPPER'] };
}

{
  // the bolt short form shows size, preload and derived torque
  const made = { regions: { H: { faces: [1] }, N: { faces: [2] } }, connections: [{ name: 'M8', type: 'bolt', head: 'H', thread: 'N', d_mm: 8, preload_N: 15900, E_MPa: 200000 }] };
  const d = M.details(made, 'conn/0', {});
  const rows = d.groups.flatMap((g) => g.rows);
  assert.equal(rows.find((r) => r.key === 'size').value, 'M8');
  assert.equal(rows.find((r) => r.key === 'preload_N').value, 15900);
  // 0.2 * 15900 N * 8 mm = 25440 N mm = 25.4 N m
  assert.equal(rows.find((r) => r.key === 'torque_Nm').value, 25.4);
  assert.deepEqual(d.groups.find((g) => g.title === 'Advanced').rows.map((r) => r.key).filter((k) => /_mm$/.test(k)), ['head_mm', 'nut_mm']);   // the two diameters; head and thread moved to Properties
  assert.ok(d.actions.some((a) => a.id === 'flip' && a.label === 'Flip head side'));
}

// a clicked mating face becomes a patch on its body: a flat ring is plane + box, a hole wall is cylinder + box; the Part is refused
{
  const data = holeMesh();
  const top = data.face_ids.indexOf(3), wall = data.face_ids.indexOf(8), part = data.face_ids.indexOf(7);
  const f = M.mateFaceOf(data, top);
  assert.equal(f.ok, true);
  assert.equal(f.body, 'UPPER');
  assert.equal(f.tris.length, 16);
  assert.deepEqual(f.region.and[0], { plane: { axis: 'z', at: 20 } });
  assert.equal(f.region.body, 'UPPER');
  const w = M.mateFaceOf(data, wall);
  assert.equal(w.ok, true);
  assert.equal(w.tris.length, 16);
  assert.deepEqual(w.region.and[0].cylinder.axis, 'z');
  assert.equal(w.region.and[0].cylinder.radius, 4.5);
  assert.deepEqual(w.region.and[1], { box: { z: [10, 20] } });
  assert.equal(M.mateFaceOf(data, part).ok, false);
  // a bonded partner set from the pick is a plain region object in the setup
  const s2 = M.setProp({ regions: {}, connections: [{ name: 'B', type: 'bonded', a: 'ALL', b: null }] }, 'conn/0', 'b', f.region);
  assert.deepEqual(s2.connections[0].b, f.region);
}

console.log('fastener plan checks passed');
