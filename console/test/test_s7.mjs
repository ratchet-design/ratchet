// S7: the name each file to send gets (static/make.js).
// Run: node test_s7.mjs
import assert from 'node:assert/strict';
import { sendName } from '../static/make.js';

// 378: every row of Files to send names its file; a generic part.step downloads under the part's name
assert.equal(sendName('p', 'export/bracket.step'), 'bracket.step');
assert.equal(sendName('p', 'export/part.step'), 'p.step');
console.log('ok test_s7');
