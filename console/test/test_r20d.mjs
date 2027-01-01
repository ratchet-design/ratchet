// R20d: one "what can this part do now" (readyWord).
import assert from 'node:assert/strict';
import { readyWord, READY_WORD } from '../static/fea-model.js';
const has = { props: { bbox: [[0, 0, 0], [1, 1, 1]] } };
assert.match(readyWord({ props: null, faces: [] }), /add a 3D model first/); assert.doesNotMatch(readyWord({}), /Full check|supports/);
assert.equal(readyWord(has), READY_WORD); assert.match(readyWord({ ...has, results: {} }), /the last result stands, Full check/);
console.log('test_r20d: ok');
