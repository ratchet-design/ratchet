// R18h: a mesh build is a run of its own kind in the one run-status object. Run: node test_r18h_mesh_run.mjs
import assert from 'node:assert/strict';
import { runStatus } from '../static/runstatus.js';

assert.equal(runStatus({ solve: { state: 'running', mode: 'mesh' }, status: {} }).kind, 'mesh');
assert.equal(runStatus({ solve: { state: 'running', mode: 'full' }, status: {} }).kind, 'solve');
// failed and stopped builds are mesh builds with their own record (bundle.mesh_run); the last solve's record stays what it was
const lastSolve = { state: 'done', mode: 'full' };
assert.deepEqual(runStatus({ solve: lastSolve, status: {}, meshRun: { state: 'failed', mode: 'mesh' } }).last, { state: 'failed', lead: 'Mesh build failed.' });
assert.deepEqual(runStatus({ solve: lastSolve, status: {}, meshRun: { state: 'stopped', mode: 'mesh' } }).last, { state: 'stopped', lead: 'Mesh build stopped.' });
assert.equal(runStatus({ solve: lastSolve, status: {} }).last, null);
// a retry in progress is the active run: no ended record is said beside it
assert.equal(runStatus({ solve: { state: 'running', mode: 'mesh' }, meshRun: { state: 'failed', msg: 'x' } }).last, null);
// a failed full solve is not a mesh failure
assert.equal(runStatus({ solve: { state: 'failed', mode: 'full' }, status: {} }).last, null);

console.log('test_r18h_mesh_run: all passed');
