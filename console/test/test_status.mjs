import assert from 'node:assert/strict';
import { revStale, engineWords, notProven, stopOf, meshPassLine, stopReasonOf, singularAt } from '../static/status.js';

// F7: results of the current geometry are not "an earlier revision" once their analysis job is done
const R = { pass: true, sf: { value: 3.2 } };
assert.equal(revStale({ gate: 'analysis', state: 'done' }, R), false);
assert.equal(revStale({ gate: 'analysis', state: 'running' }, R), true);
assert.equal(revStale({ gate: 'analysis', state: 'failed' }, { pass: false }), false);
assert.equal(revStale({ gate: 'setup', state: 'done' }, R), true);
assert.equal(revStale({ gate: 'report', state: 'done' }, R), false);

// r3 F10: the FDM layer line is the layer safety factor, never "fatigue"; with criteria.exclude vm_max is not the verdict stress
const lay = engineWords('Layer strength (build direction [1.0, 0.0, 0.0], Z 19.0 MPa, shear 10.97 MPa): n_min 2.924 at node 18146 [1, 2, 3]');
assert.match(lay, /: layer safety factor 2\.924/); assert.doesNotMatch(lay, /fatigue/);
assert.match(engineWords('| vm_max | 55.67 | 61.55 |', 'peak von Mises (all regions)'), /peak von Mises \(all regions\)/);
assert.match(engineWords('| vm_max | 1 | 2 |'), /verdict stress/);
console.log('PASS test_status.mjs');

// Round 2 Q2/Q3: the unproven first line, the engine's refinement line, and the singular-point label come from the result alone
{
  const mp = { run: 2, max: 3, proven: false, stop: 'node_limit', stop_reason: 'the next pass (element size 1.78 mm) would need about 32,346 nodes, over the node limit of 15,000', passes: [{ fine_mm: 4 }, { fine_mm: 2.667 }] };
  const r = { converged: false, mesh_passes: mp };
  assert.equal(notProven(stopOf(r)), 'Not proven yet: node limit reached');
  assert.equal(notProven(stopOf({ converged: false })), 'Not proven yet: refine the mesh');
  assert.equal(meshPassLine(r), 'Refined by the engine: 2 of 3 passes, element size 4 mm, then 2.67 mm.');
  assert.equal(meshPassLine({ converged: false }), '');
  assert.equal(stopReasonOf(r), mp.stop_reason);
  assert.equal(stopReasonOf({ mesh_passes: { ...mp, proven: true } }), '');
  const at = { connection: 'M8', connection_region: 'M8_HEAD' };
  const res = { converged: false, sf: { pass: false, at } };
  const su = { connections: [{ name: 'M8', type: 'bolt', head: 'M8_HEAD', thread: 'M8_THREAD' }] };
  const s = singularAt(res, su);
  assert.equal(s.label, 'singular point at bolt head M8'); assert.equal(s.raw, 'M8_HEAD');
  assert.equal(singularAt({ ...res, sf: { pass: false, at: { ...at, connection_region: 'M8_THREAD' } } }, su).label, 'singular point at bolt thread M8');
  assert.equal(singularAt(res, { ...su, connections: [{ name: 'M8', type: 'bonded' }] }).label, 'singular point at bonded joint M8');
  assert.equal(singularAt(res, { ...su, criteria: { exclude: ['M8_HEAD'] } }), null);   // already excluded: no button
  assert.equal(singularAt({ converged: true, sf: { pass: true, at } }, su), null);       // proven pass: nothing to say
  assert.equal(singularAt({ converged: false, sf: { at: { connection: 'M8' } } }, su), null);   // no region to exclude
  assert.equal(singularAt(res, { ...su, connections: [] }).label, 'singular point at connection M8');
}
