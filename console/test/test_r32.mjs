// Round-32 e2e findings, console side. Run: node test_r32.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

// F1: a run refused at the node limit reads as a mesh-size choice (node counts, coarser mesh.size_mm), never as a CAD-face fault
const msg = "Solver or mesher failed: [mesh] [fine] 1367227 nodes is over the node limit of 500000 (checked right after meshing, before any solve): raise mesh.size_mm to 2.5 mm (x), or lower mesh.refine";
// the solve record the server sends: code 'node_limit' and limit {level, nodes, cap, size_mm} from the engine's NODE_LIMIT fields
const nl = { state: 'failed', msg, code: 'node_limit', limit: { level: 'fine', nodes: 1367227, cap: 500000, size_mm: 2.5 } };
const lim = M.nodeLimit(nl);
assert.ok(lim);
assert.match(lim.why, /1,367,227 nodes, over the node limit of 500,000/);
assert.match(lim.next, new RegExp(`Element size ${nl.limit.size_mm} mm\\)`));
assert.doesNotMatch(lim.why + lim.next, /face|CAD/);
assert.equal(M.nodeLimit({ state: 'failed', msg: '[mesh] gmsh could not mesh the model (surface 5 self-intersects)' }), null);
assert.equal(M.nodeLimit({ state: 'failed', msg, code: 'node_limit' }), null, 'no limit fields, no reading');
console.log('test_r32.mjs: all pass');
