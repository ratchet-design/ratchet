// The user's own materials: saved on this computer, offered beside the library in every part. The server checks and keeps them (mymaterials.py).
import { S, act, emit } from './store.js';
import { base } from './setup.js';
import { unit, typed } from './units.js'; import { wrongText, wrongField } from './ui/dom.js';
import * as M from './model.js';
import * as api from './api.js';
import { recents } from './last.js';

// key: [label, what it is, kind of unit, optional]
export const FIELDS = {
  E_MPa: ['Stiffness', "Young's modulus", 'mod'], nu: ['Poisson', "Poisson's ratio, 0.3 for most metals", ''], yield_MPa: ['Yields at', 'The stress at which it starts to stay bent', 'stress'], Sut_MPa: ['Breaks at', 'Tensile strength', 'stress'], Suc_MPa: ['Crushes at', 'Compressive strength. Without it the tensile strength counts for both', 'stress', true], density_t_mm3: ['Density', 'For mass, own weight and vibration', 'dens', true],
  conductivity_W_mK: ['Conducts heat', 'Thermal conductivity', 'W/mK', true], expansion_per_K: ['Expands', 'Thermal expansion for every degree', '1/K', true], specific_heat_J_kgK: ['Holds heat', 'Specific heat', 'J/kgK', true], damping_ratio: ['Damping', 'Damping ratio, 0.02 for most bolted metal parts', '', true],
};
export const basic = (f) => (f.brittle ? ['Sut_MPa', 'Suc_MPa', 'density_t_mm3'] : ['yield_MPa', 'Sut_MPa', 'density_t_mm3']), extra = ['conductivity_W_mK', 'expansion_per_K', 'specific_heat_J_kgK', 'damping_ratio'];
export const optional = (k, f) => FIELDS[k][3] || (k === 'Sut_MPa' && !f.brittle);
const plain = (t) => { const s = String(t).replace(/\s*\((?:[A-Z][a-z]*|E)_MPa\)/g, '').trim(); return `${s[0].toUpperCase()}${s.slice(1)}${/[.!?]$/.test(s) ? '' : '.'}`; };
// The library in the order the list shows it, by family; with a search only what has every typed word in its name, its grade or its family
const GROUPS = ['Used last', 'Mine', 'Metal', 'Breaks without yielding', 'Plastic', 'Printed plastic', 'Rubber', 'Different in each direction'], ALSO = [[/alumin/i, 'aluminium'], [/^(1018|4130|A36|304)$/i, 'steel'], [/304|316|stainless/i, 'stainless inox'], [/Ti-6/i, 'titanium'], [/nylon|PA\d|PA-/i, 'polyamide'], [/acetal/i, 'pom delrin'], [/acrylic/i, 'plexiglas pmma'], [/3D printed/i, 'fdm'], [/metal print/i, 'lpbf dmls slm']];
export const groupOf = (x) => (x.recent ? 'Used last' : x.own ? 'Mine' : x.material?.hyperelastic ? 'Rubber' : x.material?.orthotropic ? 'Different in each direction' : x.brittle ? 'Breaks without yielding' : x.z_strength_MPa != null || (x.E_MPa < 10000 && /print/i.test(x.family)) ? 'Printed plastic' : x.E_MPa < 10000 ? 'Plastic' : 'Metal');
export function matHits() {
  const words = (S.matQ || '').toLowerCase().split(/\s+/).filter(Boolean), about = (x) => { const t = `${x.name} ${x.key} ${x.family || ''} ${(x.aliases || []).join(' ')}`; return `${t} ${groupOf(x)} ${ALSO.filter(([re]) => re.test(t) || re.test(x.key)).map(([, w]) => w).join(' ')}`.toLowerCase(); };
  const tight = (t) => t.replace(/[^a-z0-9]/g, ''), hit = (x) => { const t = about(x); return words.every((w) => (w.length > 2 ? t.includes(w) : t.split(/[^a-z0-9]+/).some((p) => p.startsWith(w)))) || (tight(words.join('')).length > 2 && [x.name, x.key, x.family || '', ...(x.aliases || [])].some((n) => tight(n.toLowerCase()).includes(tight(words.join(''))))); };   // "AISI304", "al si10 mg", "EN-GJL 250"
  const first = words.length ? [] : recents().map((x) => ({ ...x, recent: true }));
  return [...first, ...S.materials.filter((x) => hit(x) && !first.some((r) => r.key === x.key))].sort((a, b) => GROUPS.indexOf(groupOf(a)) - GROUPS.indexOf(groupOf(b)));
}
const take = (list) => { S.materials = list; M.setMaterialLibrary(list); };

Object.assign(act, {
  chooseMat() { S.mats = true; S.matForm = null; S.matQ = ''; S.matAt = null; S.focusField = 'mat-q'; emit(); },
  newMat(from) {   // from: '' an empty form, 'part' the numbers the part has now, else the key of an own material to change
    const x = S.materials.find((m) => m.key === from && m.own), m = x ? x.material : from === 'part' ? base().material : {}; S.matSaid = null; S.matDrop = null; S.mats = true;
    S.matForm = { was: x?.name || null, old: x?.material || {}, name: x?.name || (from === 'part' ? `My ${m.name || 'material'}` : S.matQ && !matHits().length ? S.matQ.trim() : ''), source: x?.source || '', brittle: m.brittle === true, ...Object.fromEntries(Object.keys(FIELDS).filter((k) => Number.isFinite(m[k])).map((k) => [k, m[k]])) }; S.focusField = 'm-name'; emit();
  },
  matField(k, value) {
    const f = S.matForm; if (!f) return; f.error = f.at = null; if (k === 'brittle' || k === 'name' || k === 'source') { f[k] = value; return emit(); }
    const { v, why } = typed(value), n = v / unit(FIELDS[k][2])[1]; if (why) { f.error = `${FIELDS[k][0]}: ${why[0].toLowerCase()}${why.slice(1)}`; f.at = `m-${k}`; } else if (v == null) delete f[k]; else f[k] = +n.toPrecision(9); emit();
  },
  async saveMat() {
    const f = S.matForm, need = ['E_MPa', 'nu', ...basic(f)].filter((k) => !optional(k, f) && !(f[k] >= 0)); if (f.busy) return; const no = (why, at) => { f.error = why; f.at = at; S.focusField = at || 'm-no'; emit(); }; if (wrongText()) return no(wrongText(), wrongField()?.id);   // said under the field it is about, and the cursor goes there
    if (!f.name.trim()) return no('Type a name.', 'm-name'); if (need.length) return no(`Type a number for: ${need.map((k) => FIELDS[k][0].toLowerCase()).join(', ')}.`, `m-${need[0]}`); if (!f.source.trim()) return no('Say where the numbers come from, such as a data sheet.', 'm-source'); f.error = f.at = null;
    const m = {}; for (const k of ['E_MPa', 'nu', ...basic(f), ...extra]) if (f[k] != null) m[k] = f[k]; if (f.brittle) m.brittle = true;
    if (f.was) for (const k of [...Object.keys(FIELDS), 'brittle']) if (k in f.old && !(k in m)) m[k] = null;   // what the form no longer has goes away; what it never shows, such as a stress-strain curve, stays
    f.busy = true; emit(); const r = await api.post('/api/materials', { name: f.name.trim(), material: m, source: f.source.trim(), change: !!f.was }); f.busy = false;
    if (!r.ok) return no(plain(r.data?.error || api.why(r)), null);
    take(r.data.materials); S.matForm = null; const n = r.data.material.name; S.matSaid = { name: n, list: r.data.doubts.map(plain) };
    if (!f.was) return act.setMat(n); S.mats = false; act.say(`Saved ${n}. Parts that use it keep their old numbers.`);
  },
  closeMat() { S.matForm = null; S.mats = !!base()?.material?.name && S.mats; emit(); },
  dropMat(key) { S.matDrop = key; emit(); },
  async deleteMat(key) { const r = await api.post('/api/materials/delete', { name: key }); S.matDrop = null; S.matForm = null; if (!r.ok) return act.say(plain(r.data?.error || api.why(r))); take(r.data.materials); act.say(`Deleted ${key} from your materials. Parts that use it keep their numbers.`); },
});
// The search over the list: typing narrows it, the arrows move through it, Enter takes the marked one
globalThis.document?.addEventListener('input', (e) => { if (e.target.id !== 'mat-q') return; S.matQ = e.target.value; S.matAt = S.matQ.trim() ? 0 : null; emit(); }, true);
globalThis.document?.addEventListener('keydown', (e) => {
  if (e.target.id !== 'mat-q' || !['ArrowDown', 'ArrowUp', 'Enter'].includes(e.key) || e.ctrlKey || e.metaKey) return; e.preventDefault(); e.stopPropagation(); const L = matHits(); if (!L.length) return;
  if (e.key === 'Enter') { if (S.matAt != null) act.setMat(L[Math.min(S.matAt, L.length - 1)].key); return; }
  S.matAt = S.matAt == null ? (e.key === 'ArrowDown' ? 0 : L.length - 1) : (S.matAt + (e.key === 'ArrowDown' ? 1 : -1) + L.length) % L.length; emit(); requestAnimationFrame(() => requestAnimationFrame(() => document.querySelector('.mats .mi.on')?.scrollIntoView({ block: 'nearest' })));
}, true);
