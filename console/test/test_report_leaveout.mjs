// Which chapters of the report can be left out: some of a plain pass, none with a fail, a warning or "not proven".
import assert from 'node:assert';
const el = (text = '', o = {}) => ({ textContent: text, hidden: false, attrs: {}, on: {}, classes: new Set(o.cls || []), get classList() { const s = this.classes; return { contains: (c) => s.has(c), toggle: (c, v) => (v ? s.add(c) : s.delete(c)) }; }, setAttribute(k, v) { this.attrs[k] = v; }, addEventListener(k, f) { this.on[k] = f; }, after(b) { o.got.push(b); }, querySelector: () => null });
globalThis.document = { createElement: () => el() }; const keep = {}; globalThis.localStorage = { getItem: (k) => keep[k] ?? null, setItem: (k, v) => { keep[k] = v; } };
const { leaveOut } = await import('../static/report-own.js');
function page({ pass = true, warn = false, top = false, raw = 'Nodes 5', failed = false } = {}) {
  const got = [], left = el(), rec = el(raw), chapter = (name, text, cls = [], bad = false) => { const c = el(name + text, { cls }), h = el(name, { got }); c.querySelector = (s) => (s === 'h2' ? h : s === '.b-failed' && bad ? el() : null); return c; };
  const L = [chapter('Loads and supports', ''), chapter('Mesh', '', [], failed), chapter('Assumptions and limits', ''), chapter('Raw values', '', ['rf-rec'])], w = el(); w.hidden = !warn;
  leaveOut({ querySelectorAll: () => L, querySelector: (s) => ({ '#left': left, '#warn': w, '#rec': rec, '#verdict.rp-verdict-pass': pass ? el() : null, '.rf-warn': top ? el() : null })[s] ?? null });
  return { got, left, L, rec, names: got.map((b) => b.attrs['aria-label']) };
}
let p = page(); assert.deepEqual(p.names, ['Leave out: Mesh', 'Leave out: Raw values']); assert.equal(p.left.textContent, '');
p.got[1].on.click(); p.got[0].on.click(); assert.equal(p.left.textContent, 'Left out of this report: Raw values, Mesh.'); assert(p.rec.classes.has('rf-out') && p.L[1].classes.has('rf-out'));
assert.deepEqual(page().names, ['Put back: Mesh', 'Put back: Raw values']);   // kept for the next part
for (const o of [{ pass: false }, { warn: true }, { top: true }]) { p = page(o); assert.deepEqual(p.names, [], JSON.stringify(o)); assert(!p.L.some((c) => c.classes.has('rf-out')) && !p.left.textContent); }
assert.deepEqual(page({ raw: 'Not proven: the mesh' }).names, ['Put back: Mesh']); assert.deepEqual(page({ failed: true }).names, ['Put back: Raw values']);
console.log('test_report_leaveout: PASS');
