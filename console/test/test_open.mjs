// Opening files: which file is a new version of which part (studio/open.js)
import assert from 'node:assert';
import { recent, sameAs, stem } from '../static/studio/open.js';
for (const n of ['Bracket.step', 'bracket_v2.STEP', 'Bracket rev B.stp', 'bracket (1).step', 'bracket-V3-final.igs', 'bracket_r12.step']) assert.equal(stem(n), 'bracket', n);
assert.notEqual(stem('Bracket left.step'), 'bracket'); assert.equal(stem('Part1.step'), 'part1'); for (const n of ['part 2.step', 'Untitled.step', '12.step']) assert.equal(stem(n), '', n);
const P = [{ part: 'bracket', title: 'Bracket', changed: 1 }, { part: 'bracket-v2', title: 'Bracket v2', changed: 5 }, { part: 'arm', title: 'Arm', sample: true }, { part: 'lid', title: 'Lid', archived: true }], f = (name) => ({ name });
assert.equal(sameAs(f('bracket_v3.step'), P).part, 'bracket-v2');   // the newest one
for (const n of ['arm.step', 'lid.step', 'bracket.zip', 'cover.step']) assert.equal(sameAs(f(n), P), null, n);
assert.deepEqual(recent(P, 'lid', 3).map((p) => p.part), ['lid', 'bracket-v2', 'bracket']); assert.deepEqual(recent(P, 'arm').map((p) => p.part), ['arm', 'bracket-v2', 'bracket']); assert.equal(P[0].part, 'bracket');   // the part menu: the open one, then the newest; the list itself stays as it is
console.log('test_open: PASS');
