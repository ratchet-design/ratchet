// R19n: Starting, Queued and Running never share a phase. Run: node test_r19n.mjs
import assert from 'node:assert/strict';
import { runPhase } from '../static/runstatus.js';

// every run kind answers through the same status field: an AI job (single, topology, frame) reads queue_state from the server
for (const q of ['starting', 'queued', 'started']) assert.equal(runPhase({ state: 'running' }, { queue_state: q }), q === 'started' ? 'running' : q);

console.log('test_r19n ok');
