// R19g: what lies over the 3D view. One "has a 3D model" test.
// Run: node test_r19g.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as M from '../static/fea-model.js';
const src = (f) => fs.readFileSync(new URL(`../static/${f}`, import.meta.url), 'utf8');
// ---- one fact: this part has a 3D model (UX-974, 995) ----
assert.equal(M.has3D(null, 0), false);
assert.equal(M.has3D({}, 0), false);
assert.equal(M.has3D({}, 12), true, 'a model drawn in the viewer counts before the bundle lists faces');
assert.equal(M.has3D({ props: { volume_mm3: 1 } }, 0), true);
assert.equal(M.has3D({ faces: [{ id: 1 }] }, 0), true);
assert.equal(M.has3D({ frame: true }, 0), true);
// no page keeps its own copy of the test
assert.ok(!/ctx\.facesCount === 0/.test(src('fea-model.js')), 'fea-model.js does not count faces to decide there is no model');
console.log('test_r19g ok');
