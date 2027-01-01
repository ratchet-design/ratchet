// The update: GET /api/version -> {version, latest}; latest is null when the server is offline. The list of parts (studio/home.js) and Studio's menu (studio/more.js) offer it.
const parts = (v) => String(v ?? '').trim().replace(/^v/i, '').split(/[-+]/)[0].split('.').map((x) => parseInt(x, 10));

// true only when both are real dotted versions and latest is strictly newer
export function isNewer(version, latest) {
  if (!latest || !version) return false;
  const a = parts(version), b = parts(latest);
  if (a.some(Number.isNaN) || b.some(Number.isNaN)) return false;
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    const x = a[i] || 0, y = b[i] || 0;
    if (y !== x) return y > x;
  }
  return false;
}

// The update run: POST /api/update; with an auto restart, wait until /api/version reports the new version, then reload.
// deps: post() -> {ok, body}, version() -> string (throws while Ratchet restarts), reload(), wait(ms).
// Returns {error} | {manual: true, version} | {reloaded: true, version}.
export async function applyUpdate(deps, tries = 60) {
  const r = await deps.post();
  if (!r.ok) return { error: (r.body && r.body.error) || 'The update failed.' };
  if (r.body.restart !== 'auto') return { manual: true, version: r.body.version };
  for (let i = 0; i < tries; i++) {
    await deps.wait(1000);
    let now = null;
    try { now = await deps.version(); } catch { /* the console is restarting */ }
    if (now === r.body.version) { deps.reload(); return { reloaded: true, version: now }; }
  }
  return { error: 'Ratchet did not come back after the update. Close it and start it again.' };
}

export const realDeps = {
  async post() {
    const r = await fetch('/api/update', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}', signal: AbortSignal.timeout(300000) });
    let body = null;
    try { body = await r.json(); } catch { /* not JSON: the error text is the default */ }
    return { ok: r.ok, body: body || {} };
  },
  async version() {
    const r = await fetch('/api/version', { signal: AbortSignal.timeout(3000) });
    return (await r.json()).version;
  },
  reload() { location.reload(); },
  wait: (ms) => new Promise((done) => setTimeout(done, ms)),
};

// Is there a newer version? -> {latest, installed} or null
export async function findNewer() {
  const r = await fetch('/api/version').then((x) => x.json()).catch(() => null);
  return r && isNewer(r.version, r.latest) ? { latest: r.latest, installed: r.installed } : null;
}

// What the button does. say(text, button, ms) shows what happens
export async function getNewer(installed, say) {
  if (installed) return void window.open('https://ratchetdesign.com/#download', '_blank', 'noopener');   // an installed copy is updated by its installer
  say('Updating Ratchet. This takes a minute.', null, 3e5);
  let r; try { r = await applyUpdate(realDeps); } catch { r = { error: 'Ratchet did not answer. Check that it still runs.' }; }
  say(r.error || (r.manual ? `Updated to ${r.version}. Close Ratchet and start it again.` : `Updated to ${r.version}.`), null, r.reloaded ? 5000 : 3e4);
}
