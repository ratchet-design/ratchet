// R19l: a run just pressed is "Starting" until the engine answers (queued or running): one phase function, every place uses it. Run: node test_r19l.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';
import { runPhase, queueStateOf } from '../static/runstatus.js';

for (const mode of ['full', 'coarse', 'mesh']) {
  const sv = { state: 'running', mode, starting: true };
  assert.equal(runPhase(sv), 'starting'); assert.equal(M.queueStateOf(null, sv), 'starting'); assert.equal(queueStateOf(null, sv), 'starting');
}
// once the engine has answered the flag is gone: queued stays queued, a started run is running
assert.equal(runPhase({ state: 'running', queued: true }), 'queued');
assert.equal(runPhase({ state: 'running', step: 'start' }), 'running');
assert.equal(runPhase({ state: 'done' }), null);
console.log('test_r19l ok');
// a bolt added from a hole names its ends by geometry (plane + cylinder on the hole's axis): the fit check still finds the hole (found in the browser)
const geo = (d) => { const seat = (at) => ({ and: [{ plane: { axis: 'x', at } }, { cylinder: { center: [at, 0.01, -0.02], axis: 'x', radius: 0.8 * d, inside: true } }] });
  return { analysis: 'static', material: { preset: 'steel' }, regions: { HEAD: seat(25), NUT: seat(-25) }, connections: [{ name: 'M6', type: 'bolt', head: 'HEAD', thread: 'NUT', d_mm: d, preload_N: 8700 }] }; };
const hh = [{ id: 6, d_mm: 6, d_txt: '6 mm', axis: 'x', center: [0, 0, 0] }, { id: 9, d_mm: 6, d_txt: '6 mm', axis: 'x', center: [0, 20, 0] }];
let gw = M.validate(geo(12), { holes: hh }).filter((x) => /does not fit the picked hole/.test(x.msg));
assert.equal(gw.length, 1); assert.match(gw[0].msg, /Face 6\b/);
assert.equal(M.validate(geo(5.6), { holes: hh }).filter((x) => /hole/.test(x.msg) && x.level === 'warn' && /does not fit/.test(x.msg)).length, 0);
console.log('test_r19l geometry ok');
