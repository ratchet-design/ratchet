// R19a: every run is one kind of thing. Run: node test_r19a.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { userWhy } from '../static/runstatus.js';

// 1007 / 1008: a failed mesh build keeps its reason as a sentence on the page (status text), no file names or tags
const why = userWhy('Solver or mesher failed: [setup] material Aluminum 7075-T6 -> 7075-T6 | [setup] read clevis-tab | [cad] part.py failed');
assert.equal(why, 'The 3D model build failed.');
assert.equal(userWhy('The 3D model: part.py timed out after 120 s'), 'The 3D model: the 3D model build timed out after 120 s.');
assert.doesNotMatch(userWhy('[cad] part.py timed out after 120 s'), /\.py|\[/);
// 996 / 999: log wording names the kind; no internal file name in a build failure line
const srv = readFileSync(new URL('../server.py', import.meta.url), 'utf8');
assert.match(srv, /'mesh build' if mode == 'mesh' else 'solve'\} started from the console/);
console.log('test_r19a ok');

// R19i: an engine refusal and a worker that was ended read as sentences, never as file names or exit codes
assert.equal(userWhy('Run refused before any solve (invalid setup or over the mesh node limit): [setup] material steel -> A36 | [setup] invalid setup.json: mesh.size_mm must be > 0'), 'Invalid setup: mesh.size_mm must be > 0.');
assert.equal(userWhy('Solver or mesher failed: [setup] read p | [jobs] engine ended with unexpected exit code 15'), 'The solver ended unexpectedly: it was stopped from outside or crashed.');
assert.equal(userWhy('The solver exited with code -9: the solver ended unexpectedly: it was stopped from outside or crashed'), 'The solver ended unexpectedly: it was stopped from outside or crashed.');
assert.equal(userWhy('The solver exited with code -9: [fea] The memory of this PC ran out during the solve. Set the element size to 3.0 mm.'), 'The memory of this PC ran out during the solve. Set the element size to 3.0 mm.');
