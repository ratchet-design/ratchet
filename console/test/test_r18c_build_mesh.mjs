// R18c (UX-879): Build mesh, the mesh-only action. Run: node test_r18c_build_mesh.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

const rows = (d) => d.groups.flatMap((g) => g.rows.map((r) => [g.title, r.key, r.label, r.value]));
const s = { ...M.defaultSetup({ bbox: [[0, 0, 0], [100, 20, 10]] }), mesh: { size_mm: 6, refine: 1.5 } };
const props = { volume_mm3: 20000 };
const mesh = { elements: 706, nodes: 1467, size_mm: 6, mesh: { size_mm: 6, refine: 1.5, curvature_pts: 0 }, inverted: 0, mesh_quality: { elements: 706, quality_min: 0.31, quality_mean: 0.72, wall_mm: 10, wall_elements: 1.67, thin_wall: true } };

// 1. the action is on Mesh Details, one id, its label follows the mesh and the last mesh run

{
  const a = (ctx) => M.buildMeshAction(ctx);
  assert.equal(a({}).label, 'Build mesh', 'no mesh yet');
  assert.equal(a({ mesh }).label, 'Build mesh', 'built and current: same short ribbon label, the hint says it is current'); assert.match(a({ mesh }).hint, /current/);
  assert.equal(a({ mesh, meshStale: true }).label, 'Rebuild mesh', 'the mesh settings changed since the build');
  assert.equal(a({ solve: { mode: 'mesh', state: 'running' } }).label, 'Building mesh…', 'running');
  assert.equal(a({ solve: { mode: 'mesh', state: 'failed' } }).label, 'Retry build mesh', 'failed run');
  assert.equal(a({ solve: { mode: 'mesh', state: 'stopped' } }).label, 'Retry build mesh', 'stopped run');
  assert.equal(a({ solve: { mode: 'full', state: 'failed' } }).label, 'Build mesh', 'a failed solve is not a failed mesh build');
  assert.equal(a({}).id, 'build-mesh');
}

// 2. Mesh Details: the estimate until a mesh exists, then the real counts and quality facts (no estimate beside them)
{
  const get = M.details;
  const before = get(s, 'mesh', { props });
  assert.ok(rows(before).some((r) => r[1] === 'mesh.estimate'), 'estimate before any mesh');
  assert.ok(before.actions.some((x) => x.id === 'build-mesh'), 'Build mesh on Mesh Details');
  const after = get(s, 'mesh', { props, mesh });
  const r = Object.fromEntries(rows(after).map((x) => [x[1], x[3]]));
  assert.equal(r['mesh.elements'], 706); assert.equal(r['mesh.nodes'], 1467);
  assert.equal(r['mesh.q_min'], 0.31); assert.equal(r['mesh.q_mean'], 0.72);
  assert.match(r['mesh.wall'], /1\.67.*thin/);
  assert.ok(!('mesh.estimate' in r), 'the estimate goes once a real mesh exists');
  assert.ok(rows(after).some((x) => /built mesh, nothing solved/.test(x[0])), 'the group says no solve happened');
}

console.log('PASS test_r18c_build_mesh.mjs');
