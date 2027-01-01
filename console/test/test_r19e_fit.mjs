// R19e (UX-354): the bolt against its hole is one check in M.validate, run with the geometry (ctx.holes) every time. Run: node test_r19e_fit.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

const setup = (d, faces = [7]) => ({ analysis: 'static', material: { preset: 'steel' }, regions: { HEAD: { faces: [3] }, THR: { faces } }, connections: [{ name: 'Bolt', type: 'bolt', head: 'HEAD', thread: 'THR', d_mm: d, preload_N: 1000, E_MPa: 200000 }], loads: [], supports: [] });
const hole = (d) => [{ id: 7, d_mm: d, d_txt: `${d} mm` }];
const fit = (s, holes) => M.validate(s, { holes }).filter((x) => x.nodeId === 'conn/0' && /hole/.test(x.msg));

// an 8 mm bolt in a 14 mm hole: said, as a warning that does not block the solve
let w = fit(setup(8), hole(14));
assert.equal(w.length, 1); assert.equal(w[0].level, 'warn'); assert.ok(w[0].advisory); assert.match(w[0].msg, /much smaller than the picked hole/);
// a bolt wider than the hole: said too
w = fit(setup(16), hole(14)); assert.equal(w.length, 1); assert.match(w[0].msg, /does not fit the picked hole/);
// it fits: silent. No holes known yet (model still building): silent, and it speaks the moment they are known
assert.equal(fit(setup(8), hole(8.4)).length, 0);
assert.equal(fit(setup(8), []).length, 0);
assert.equal(M.validate(setup(8)).filter((x) => /hole/.test(x.msg)).length, 0);
// the Diameter row reads the same function (one text, two places)
assert.equal(M.boltHoleFit(setup(8).connections[0], setup(8), { holes: hole(14) }).text, M.validate(setup(8), { holes: hole(14) }).find((x) => /hole/.test(x.msg)).msg);
// changing either side re-runs it: the bolt size, or the picked face
assert.equal(fit(setup(12), hole(14)).length, 0);
assert.equal(fit(setup(8, [9]), hole(14)).length, 0);
console.log('ok test_r19e_fit');
