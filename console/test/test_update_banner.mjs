// The update: version compare and the run
import assert from 'node:assert/strict';
import { isNewer, applyUpdate } from '../static/version.js';

assert.equal(isNewer('1.2.0', '1.3.0'), true);
assert.equal(isNewer('1.2.0', '1.2.0'), false);
assert.equal(isNewer('1.3.0', '1.2.0'), false);
assert.equal(isNewer('1.9.0', '1.10.0'), true);   // numeric, not text, compare
assert.equal(isNewer('v1.2.0', '1.2.1'), true);
assert.equal(isNewer('1.2.0', 'v1.2.1-rc1'), true);
assert.equal(isNewer('1.2', '1.2.1'), true);
assert.equal(isNewer('1.2.0', null), false);       // offline: latest is null
assert.equal(isNewer('1.2.0', 'garbage'), false);
assert.equal(isNewer(null, '1.0.0'), false);

// applyUpdate: fake deps, no network
const run = (post, versions, tries) => {
  const log = { reloads: 0, waits: 0 };
  const seen = [...versions];
  const deps = {
    post: async () => post,
    version: async () => { const v = seen.shift(); if (v instanceof Error) throw v; return v; },
    reload: () => { log.reloads++; },
    wait: async () => { log.waits++; },
  };
  return applyUpdate(deps, tries).then((out) => ({ out, log }));
};

let r = await run({ ok: false, body: { error: 'fatal: unable to access' } }, []);
assert.deepEqual(r.out, { error: 'fatal: unable to access' });
assert.equal(r.log.reloads, 0);

r = await run({ ok: false, body: {} }, []);
assert.equal(r.out.error, 'The update failed.');

r = await run({ ok: true, body: { updated: true, version: '1.3.0', restart: 'manual' } }, []);
assert.deepEqual(r.out, { manual: true, version: '1.3.0' });
assert.equal(r.log.reloads, 0, 'manual: no reload, no polling');
assert.equal(r.log.waits, 0);

// auto: old version while the old console exits, a restart error, then the new version: reload once it is up
r = await run({ ok: true, body: { updated: true, version: '1.3.0', restart: 'auto' } },
  ['1.2.0', new Error('down'), '1.3.0'], 5);
assert.deepEqual(r.out, { reloaded: true, version: '1.3.0' });
assert.equal(r.log.reloads, 1);
assert.equal(r.log.waits, 3);

r = await run({ ok: true, body: { updated: true, version: '1.3.0', restart: 'auto' } }, ['1.2.0', '1.2.0'], 2);
assert.match(r.out.error, /did not come back/);
assert.equal(r.log.reloads, 0);

console.log('ok test_update_banner');
