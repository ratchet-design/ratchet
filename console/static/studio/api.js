// Every request to the server. A reply is { ok, status, data }; it never throws, so the caller decides what the user reads.
let pid = '';
export const setPart = (p) => { pid = p; };
export const partUrl = (p = pid) => `/api/parts/${encodeURIComponent(p)}`;
export const fileUrl = (rel, p = pid) => `/parts/${encodeURIComponent(p)}/files/${rel.split('/').map(encodeURIComponent).join('/')}`;
export const OFF = { ok: false, status: 0, data: { error: 'Ratchet does not answer. Is it still running?' } };
async function read(r) { const t = r.headers.get('Content-Type') || ''; let data = null; try { data = t.includes('json') ? await r.json() : await r.text(); } catch { /* an empty or cut reply: the status says enough */ } return { ok: r.ok, status: r.status, data }; }
const early = (url) => { const E = globalThis.ratchetEarly, p = E?.[url]; if (p) delete E[url]; return p; };   // early.js
export async function get(url) { try { return await read(await (early(url) || fetch(url, { credentials: 'same-origin', cache: 'no-store' }))); } catch { return OFF; } }
export async function post(url, body = {}) {
  try { return await read(await fetch(url, { method: 'POST', credentials: 'same-origin', ...(body instanceof FormData ? { body } : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) })); } catch { return OFF; }
}
export const part = (path = '') => get(partUrl() + path);
export const send = (path, body) => post(partUrl() + path, body);
export const block = (query = '') => set(`/live${query}`);
export async function set(path) { try { const r = await fetch(partUrl() + path, { credentials: 'same-origin', cache: 'no-store' }); return r.ok ? await r.arrayBuffer() : null; } catch { return null; } }
// One sentence for a reply that is not ok
export const why = (r) => { const d = r.data; if (r.status === 403 && d?.error === 'forbidden') return 'Refused: the request did not come from localhost.'; return d?.error || (Array.isArray(d?.errors) ? d.errors.map((e) => e.message || e.error || e).join(' ') : '') || (typeof d === 'string' && d.length < 300 && !d.includes('<') ? d : '') || `Ratchet answered with an error (${r.status}).`; };
