// S5 (Details panel, outline items and inputs): one source for what Details says and does. Run: node test_s5.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

const rows = (d) => d.groups.flatMap((g) => g.rows);
const row = (d, key) => rows(d).find((r) => r.key === key);
const base = () => ({ analysis: 'static', material: { name: 'Steel', E_MPa: 200000, nu: 0.3, yield_MPa: 250, density_t_mm3: 7.85e-9 }, mesh: { size_mm: 4 }, bcs: [], regions: {} });
const HOLES = [{ id: 7, d_mm: 14, d_txt: '14 mm', size: 'M12' }, { id: 9, d_mm: 8.4, d_txt: '8.4 mm', size: 'M8' }];

// UX-900 / 920 / 895: every outline item kind opens its own Details with no error, on a part with holes (Mesh threw "G is not defined")
{
  let s = base();
  s = M.insert(s, 'fixed', { faces: [1] }).setup;
  s = M.insert(s, 'force', { faces: [2] }).setup;
  s = M.insert(s, 'bolt', { faces: [7] }).setup;
  s = M.insert(s, 'face_sizing', { faces: [3] }).setup;
  s = M.insert(s, 'step', {}).setup;
  const ctx = { holes: HOLES, facesCount: 12, props: { volume_mm3: 20000, bbox: [[0, 0, 0], [10, 20, 100]] } };
  const ids = ['model', 'geometry', 'geometry/part', 'material', 'ns', 'connections', 'mesh', 'analysis', 'settings', 'supports', 'loads', 'solution', 'solinfo', 'bc/0', 'conn/0', 'mesh/local/0', 'step/0', 'step/1'];
  for (const id of ids) assert.doesNotThrow(() => M.details(s, id, ctx), `Details of ${id}`);
  const d = M.details(s, 'mesh', ctx);
  assert.equal(d.title, 'Mesh');
  assert.ok(row(d, 'mesh.size_mm'), 'Mesh has its Element size');
  assert.ok(d.groups.some((g) => /holes/i.test(g.title)), 'hole elements row group');
  // 962: before any solve a rough element count follows the size
  const est = row(d, 'mesh.estimate');
  assert.match(est.value, /^about [\d,]+$/);
  const big = row(M.details({ ...s, mesh: { size_mm: 2 } }, 'mesh', ctx), 'mesh.estimate').value;
  assert.ok(+big.replace(/\D/g, '') > +est.value.replace(/\D/g, ''), 'a smaller size gives more elements');
  assert.equal(row(M.details(s, 'mesh', { ...ctx, results: { levels: { fine: { elements: 5, nodes: 9 } } } }), 'mesh.estimate'), undefined, 'the real count replaces the estimate');
  // 758: the finer pass shows its resulting size
  assert.ok(Math.abs(row(d, 'mesh.fine_size').value - 4 / 1.5) < 1e-9);
  assert.match(row(d, 'mesh.refine').hint, /4 mm.*2\.67 mm/);
}

// UX-306 / 959: the bolt size against the hole, both numbers
{
  const s = base();
  const b = M.insert(s, 'bolt', { faces: [7] });
  let conn = M.setProp(b.setup, b.nodeId, 'thread', { faces: [7] });
  let d = M.details(conn, b.nodeId, { holes: HOLES, facesCount: 4 });
  assert.match(row(d, 'd_mm').hint, /Bolt Ø 8 mm is much smaller.*Ø 14 mm, Face 7/);
  assert.match(row(d, 'hole_d').value, /14 mm/);
  conn = M.setProp(b.setup, b.nodeId, 'thread', { faces: [9] });
  d = M.details(conn, b.nodeId, { holes: HOLES, facesCount: 4 });
  assert.match(row(d, 'd_mm').hint, /fits/);
  assert.equal(row(d, 'd_mm').warn, undefined);
  const tiny = M.setProp(conn, b.nodeId, 'd_mm', 10);
  assert.match(row(M.details(tiny, b.nodeId, { holes: HOLES, facesCount: 4 }), 'd_mm').hint, /Ø 10 mm does not fit.*Ø 8\.4 mm/);
  assert.equal(M.boltHoleFit({ d_mm: 8 }, s, { holes: HOLES }).hole, null, 'no picked hole: no claim');
}

// UX-960 / 906: plain words and a typical value for the preload
{
  const b = M.insert(base(), 'bolt', { faces: [7] });
  const d = M.details(b.setup, b.nodeId, { holes: [], facesCount: 4 });
  assert.match(row(d, 'preload_N').label, /Preload \(tightening force\)/);
  assert.match(row(d, 'preload_N').hint, /How hard the bolt is tightened.*M8.*15900 N/);
  assert.match(row(d, 'head').label, /Head side/);
  assert.match(row(d, 'thread').label, /Threaded hole/);
  assert.match(d.plain, /clamps two faces/);
}

// UX-633: a blocker names its load case when there are several
{
  let s = M.insert(base(), 'step', {}).setup; s = M.insert(s, 'step', {}).setup;
  s = M.insert(s, 'force', { faces: [], nodeId: 'step/1' }).setup;
  const m2 = M.validate(s).find((m) => /^No geometry selected .*Load/.test(m.msg));
  assert.match(m2.msg, /Load case 2, .*pick its face/);
  const single = M.validate(M.insert(base(), 'force', { faces: [] }).setup).find((m) => /^No geometry selected .*Load/.test(m.msg));
  assert.doesNotMatch(single.msg, /Load case/);
}

// UX-755: Excluded regions says what to type; UX-847: density names its family
{
  const s = base(); s.regions = { fixed_end: { faces: [1] } };
  assert.match(row(M.details(s, 'criteria', {}), 'criteria.exclude').hint, /for example fixed_end/);
  assert.match(row(M.details(s, 'material', {}), 'material.density_t_mm3').hint, /g with g\/cm³.*lb with lb\/in³/);
}

console.log('PASS test_s5.mjs');
