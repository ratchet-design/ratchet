// Round-46 e2e findings, console side. Run: node test_r46.mjs
import assert from 'node:assert/strict';
import * as M from '../static/fea-model.js';

const setup = { analysis: 'static', material: { name: 'PETG', E_MPa: 2000, nu: 0.38, yield_MPa: 46 }, mesh: { size_mm: 1.5 },
  bcs: [{ type: 'fixed', region: 'base' }], loads: [{ type: 'pressure', region: 'wall', value: 0.3 }], regions: { base: { faces: [1] }, wall: { faces: [2] } } };
const limit = { level: 'fine', nodes: 873886, cap: 500000, size_mm: 3, lo_mm: 2.1 };
const refusal = { state: 'failed', rc: 5, rejected: true, code: 'node_limit', limit, msg: 'exit 5: Run refused before any solve (mesh over the node limit): ...' };

// F1: a node-limit refusal reads "refused" on the Loop steps word and in Statistics, never a failed solve
assert.equal(M.solveErrWord(refusal), M.REFUSED_WORD);
assert.doesNotMatch(M.REFUSED_WORD, /error|failed/i);
assert.equal(M.solveErrWord({ state: 'failed', msg: 'Solver or mesher failed: x' }), 'Solve error');
const st = M.details(setup, 'solinfo', { solve: refusal }).groups[0].rows.find((r) => r.key === 'state');
assert.match(String(st.value), /refused/); assert.doesNotMatch(String(st.value), /failed/);

// F5: the console Next names the engine's size range, never "or more"
const lim = M.nodeLimit(refusal);
assert.match(lim.next, /Element size 3 mm; any size from 2\.1 to 3 mm/);
assert.doesNotMatch(lim.next, /or more/);
assert.doesNotMatch(M.nodeLimit({ code: 'node_limit', limit: { ...limit, lo_mm: undefined } }).next, /or more|any size/);

// F3: a frame result's SF is "Yield SF" (the MCP's "lowest yield safety factor"); a solid one keeps its name
assert.equal(M.sfName({ analysis: 'frame', sf: { value: 40.7 } }, 'FEA SF'), 'Yield SF');
assert.equal(M.sfName({ sf: { value: 2 } }, 'FEA SF'), 'FEA SF');
assert.equal(M.sfName(null, 'Static SF'), 'Static SF');

console.log('test_r46: all passed');
