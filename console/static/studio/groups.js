// Equal parts of a large assembly as one row: 4 × Screw M6x20. The group has the material and the eye of all of them; open, it shows each one.
// Its id carries what is in it: all/part/p-1-2 (p is the first part, a number its place in mating_parts) or all/conn/3-5.
import { S, act, emit } from './store.js';
import { setup } from './view/pick.js';
import { bodyName, items, jointName } from './items.js';
import { base, save } from './setup.js';
import * as M from './model.js';

export const MANY = 8;   // up to here a list is seen at once, and every part keeps its own row
export const named = (name, q) => { const n = name.toLowerCase(); return q.toLowerCase().trim().split(/[\s_]+/).every((w) => n.includes(w)); };   // every typed word is in the name
export const plainName = (t) => t.replace(/ \d+$/, ''), sort = (x) => `${plainName(x.name)} ${x.volume_mm3.toPrecision(3)}`;   // one kind: the same name but for its number, and the same volume
export const by = (L, key) => { const m = new Map(); for (const x of L) { const k = key(x); m.set(k, [...(m.get(k) || []), x]); } return [...m.values()]; };
export function kindOf(body = 'part') {   // a part from a file of its own is a kind of its own
  const s = setup(), k = body === 'part' ? s?.part_solid : (s?.mating_parts || []).find((m) => m.name === body && !m.step)?.solid, x = k && S.b?.solids?.solids.find((q) => q.solid === k); return x ? sort(x) : body;
}
const idsOf = (id) => (/^all\//.test(id || '') ? id.split('/')[2].split('-') : []), rowId = (id, k) => (id.startsWith('all/conn/') ? `conn/${k}` : k === 'p' ? 'material/part' : `geometry/mp/${k}`);
export const inGroup = (id, row) => idsOf(id).some((k) => rowId(id, k) === row);
export function partsIn(id) { if (!id?.startsWith('all/part/')) return null; const P = setup()?.mating_parts || []; return idsOf(id).map((k) => (k === 'p' ? 'part' : P[+k]?.name)).filter(Boolean); }
export const partGroups = (L) => (L.length > MANY ? by(L, (p) => kindOf(p.id)) : L.map((p) => [p])).map((g) => ({ g, id: g.length > 1 ? `all/part/${g.map((p) => p.i ?? 'p').join('-')}` : '', name: g.length > 1 ? `${g.length} × ${plainName(g[0].name)}` : g[0].name }));
// Joints of one kind between parts of one kind. One with a name of its own stays alone
export function jointGroups(L) {
  const s = setup(); if (L.length <= MANY) return L.map((i) => ({ g: [i] })); return by(L, (i) => (jointName(i.it.name, s) ? [i.kind, i.value, !!i.off, kindOf(i.body), kindOf(i.body2)].join('|') : i.id)).map((g) => (g.length < 2 ? { g } : { g, id: `all/conn/${g.map((i) => i.id.slice(5)).join('-')}`, name: `${g.length} × ${plainName(bodyName(g[0].body))} on ${plainName(bodyName(g[0].body2))}` }));
}
// The pairs before the solids become parts: [the pairs of one line, its words]
export function pairGroups(K, solids) {
  const of = (n) => solids.find((x) => x.solid === +n), name = (n) => of(n)?.name ?? `Solid ${n}`, two = (k, f) => k.split('-').map(f);
  return (K.length > MANY && !S.joins.each ? by(K, (k) => two(k, (n) => (of(n) ? sort(of(n)) : n)).sort().join('|')) : K.map((k) => [k])).map((g) => [g, g.length > 1 ? `${g.length} × ${two(g[0], (n) => plainName(name(n))).join(' and ')}` : two(g[0], name).join(' and ')]);
}

// What a part touches, and what joins it there: [[the other part, the words]]. The pairs come from the file, the joints from the setup
const HOW = { bonded: 'joined firmly', contact: 'lies on it', bolt: 'bolted', pin: 'pinned' };
export function touches(body) {
  const s = setup(), c = S.b?.solids, of = new Map([[s?.part_solid, 'part'], ...(s?.mating_parts || []).filter((m) => m.solid && !m.step).map((m) => [m.solid, m.name])]), out = new Map();
  if (s?.part_solid) for (const p of c?.pairs || []) { const [a, b] = p.pair.map((k) => of.get(k)); if (a && b && (a === body || b === body)) out.set(a === body ? b : a, 'not joined'); }
  for (const i of items(s)) if (i.group === 'connections' && !i.off && i.body && i.body2 && i.body !== i.body2 && (i.body === body || i.body2 === body)) { const o = i.body === body ? i.body2 : i.body, w = HOW[i.kind] || 'joined', was = out.get(o); out.set(o, !was || was === 'not joined' ? w : was.includes(w) ? was : `${was}, ${w}`); }
  return [...out].sort((a, b) => (b[1] === 'not joined') - (a[1] === 'not joined'));   // what nothing joins comes first
}

// The parts whose material differs from this one, as the id of a group, and the key of its material in the list. Null: nothing to do, or a material that is not in the list
export function matForAll(id) {
  const s = setup(), P = s?.mating_parts || [], L = partsIn(id), me = id === 'material/part' || L?.[0] === 'part' ? s?.material : (L ? P.find((m) => m.name === L[0]) : P[+id.split('/')[2]])?.material; if (!P.length || !me?.name) return null;
  const mats = [s.material, ...P.map((m) => m.material)], key = keyOf(me); return !key || mats.every((m) => m?.name === me.name) || (L && !L.every((n) => (n === 'part' ? s.material : P.find((m) => m.name === n).material)?.name === me.name)) ? null : { id: `all/part/p-${P.map((_, i) => i).join('-')}`, key, n: mats.length };
}
export const rowOfMat = (m) => S.materials.find((x) => x.name === m.name || x.key === m.preset || (!m.own && !x.own && x.family?.toLowerCase() === String(m.name || '').toLowerCase())), keyOf = (m) => rowOfMat(m)?.key;   // the row of the list a material is
const solo = () => S.body || S.face?.body || S.hoverFace?.body || null;
globalThis.document?.addEventListener('input', (e) => { if (e.target.id !== 'part-q') return; S.partQ = e.target.value; emit(); }, true);

Object.assign(act, {
  showAll() { S.hidden = {}; emit(); },
  hideIt() { const x = solo(); if (!x || !(S.M?.bodies.length > 1)) return; S.face = S.hoverFace = null; if (S.body === x) S.body = null; act.eye(x); },   // keys: H hides the part that is chosen or under the pointer, I leaves only it
  onlyIt() { const x = solo(); if (x && S.M?.bodies.length > 1) act.only(x); else if (Object.values(S.hidden).some(Boolean)) act.showAll(); },
  openAll(id) { S.sel = S.sel === id ? null : id; S.face = S.body = null; emit(); },
  joinEach() { S.joins.each = !S.joins.each; emit(); },
  async allMat(id, key) {   // one material for all parts of the group, in one step
    if (S.draft && !await act.applyDraft()) return; const p = S.materials.find((m) => m.key === key), n = idsOf(id); if (!p) return; let s = base(), told = []; const was = s.material;
    for (const k of n) s = M.setProp(s, k === 'p' ? 'material' : `geometry/mp/${k}`, 'preset', key); if (n.includes('p')) told = M.fitMat(s, S.b?.brief?.sf_required, was ?? null);
    return save(s, { said: [`${n.length > (s.mating_parts || []).length ? `All ${n.length} parts` : `${n.length} × ${plainName(bodyName(partsIn(id)[0]))}`}: the material is now ${p.own ? p.name : p.family || p.name}.`, ...told].join(' ') });
  },
});
