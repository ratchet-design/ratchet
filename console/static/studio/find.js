// Every setting by its name. The list is made from the fields the cards show, so a new field is found without a line in here.
// No page and no server in here: node can run it. ui/commands.js shows what it finds.
import * as M from './model.js';
import { menu, withRow } from './offers.js';
import { change, of } from './switch.js';

const copy = (x) => structuredClone(x), DEFS = ['convergence', 'fatigue', 'fdm', 'shell'], CARDS = ['analysis', 'mesh', 'criteria', 'settings'];
const OWN = new Set(['Properties', 'Definition']);   // what the material card has under Own values
const quiet = (r) => r.type === 'readonly' || ['defineBy', 'magnitude', 'type', 'preset', 'behavior'].includes(r.key) || r.key.startsWith('brief.');
// The rows of the setup that have a card of their own
function rowsOf(s) {
  const n = (L, at) => (L || []).map((_, i) => `${at}/${i}`), names = (o, at) => Object.keys(o || {}).map((k) => `${at}/${k}`);
  return ['material', ...CARDS, ...DEFS.filter((k) => s[k]), ...n(s.bcs, 'bc'), ...n(s.loads, 'load'), ...(s.steps || []).flatMap((t, i) => [`step/${i}`, ...n(t.loads, `step/${i}/load`)]), ...n(s.connections, 'conn'), ...n(s.combinations, 'combo'), ...n(s.mesh?.local, 'mesh/local'), ...names(s.probes, 'probe')];
}
const fields = (s, id, ctx) => { let d = null; try { d = M.details(s, id, ctx); } catch { /* a row this setup cannot show has no fields to find */ } return (d?.groups || []).filter((g) => id !== 'material' || OWN.has(g.title)).flatMap((g) => g.rows).filter((r) => !quiet(r)); };
// [{ key, row, id | add | def | analysis }]: a field of a row that is there; of a row that would have to be added; of an analysis that would have to be chosen
export function settingsIn(s0, ctx, o = {}) {
  const s = copy(s0), out = [], have = new Set(), seen = (kind, key) => { const k = `${kind}|${key}`; if (have.has(k)) return true; have.add(k); return false; };
  for (const id of rowsOf(s)) { const kind = M.kindOf(id, M.getItem(s, id)); for (const r of fields(s, id, ctx)) { seen(kind, r.key); out.push({ id, key: r.key, row: r }); } }
  for (const g of ['support', 'load', 'connection']) for (const kind of menu(s, g)) {
    if (kind === 'step' || (g === 'connection' && o.alone)) continue; const x = withRow(s, kind, o.faces); if (!x) continue; const was = new Set(rowsOf(s)), id = rowsOf(x).find((i) => !was.has(i)); if (!id) continue;
    for (const r of fields(x, id, ctx)) if (!['scope', 'name', 'a', 'b'].includes(r.key) && !seen(M.kindOf(id, M.getItem(x, id)), r.key)) out.push({ add: kind, key: r.key, row: r });
  }
  for (const id of DEFS) if (!s[id]) { let x = null; try { x = M.addDef(copy(s), id).setup; } catch { continue; } if (x?.[id]) for (const r of fields(x, id, ctx)) out.push({ def: id, key: r.key, row: r }); }
  for (const a of o.analyses || []) if (a !== of(s)) for (const r of fields(change(copy(s), a, null, { geo: o.geo || (() => null), need: o.need }).setup, 'analysis', ctx)) if (!seen('analysis', r.key)) out.push({ analysis: a, key: r.key, row: r });
  return out;
}
// How well a line fits what was typed: each word has to be in it. The beginning of its name counts most, then the beginning of a word, then the other words that lead to it.
// Of those the first counts more, and words that stand there side by side as typed count more than the same words apart
const plain = (t) => t.toLowerCase().replace(/['’]/g, '').replace(/[-/,]+/g, ' '), one = (w) => (w.length > 3 ? w.replace(/([^s])s$/, '$1') : w);
export function fit(typed, name, more = '') {
  const w = plain(typed).split(/\s+/).filter(Boolean).map(one), n = plain(name), m = plain(more), all = `${n} ${m}`; if (!w.length) return 1; if (!w.every((x) => all.includes(x))) return 0;
  const starts = (t, x) => t.startsWith(x) || t.includes(` ${x}`), q = w.join(' '); return (n.startsWith(q) ? 100 : 0) + (n.trim().split(/\s+/).map(one).join(' ') === q ? 20 : 0) + (m.startsWith(q) ? (w[1] ? 13 : 5) : w[1] && starts(m, q) ? 12 : 0) + w.reduce((a, x) => a + (starts(n, x) ? 10 : n.includes(x) ? 4 : starts(m, x) ? 2 : 1), 0);
}
