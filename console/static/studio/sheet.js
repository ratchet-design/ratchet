// Thin sheets: the part calculated as the faces of one side and a thickness (setup block "shell"), and what that way of calculating does not take.
// How thick the part is and which faces make up its two sides is measured by sheet.py; that answer comes in as m. No page and no server in here: node can run it.
import { R, G, O, of } from './runs.js';

const copy = (x) => structuredClone(x), same = (a, b) => JSON.stringify(a) === JSON.stringify(b), sorted = (F) => [...F].sort((a, b) => a - b);
const rows = (s) => [...(s.bcs || []).map((x, i) => [`bc/${i}`, x]), ...(s.loads || []).map((x, i) => [`load/${i}`, x]), ...(s.steps || []).flatMap((t, j) => (t.loads || []).map((x, i) => [`step/${j}/load/${i}`, x]))].filter(([, x]) => x && !x.suppressed);
const ONLY = ['static', 'modal', 'buckle'];
const sideOf = (s, m) => (Array.isArray(s?.shell?.faces) ? (m?.sides || []).findIndex((x) => same(sorted(x.faces), sorted(s.shell.faces))) : -1);
// the faces of the part that are a side of the sheet and are not calculated
export const otherSide = (s, m) => (Array.isArray(s?.shell?.faces) && m?.sides ? m.sides.flatMap((x) => x.faces).filter((f) => !s.shell.faces.includes(f)) : []);
export const isOff = (s, m) => !!(s?.shell?.thickness_mm > 0 && m?.thickness_mm && Math.abs(s.shell.thickness_mm / m.thickness_mm - 1) > 0.05);

export function addSheet(s0, m) {   // the side that carries the loads and the supports, as thick as the part is there
  const s = copy(s0); if (!m?.sides) { s.shell = { faces: 'all' }; return { setup: s, nodeId: 'shell' }; }
  const n = m.sides.map((x) => rows(s).flatMap(([, r]) => m.facesOf?.(r.region) || []).filter((f) => x.faces.includes(f)).length);
  s.shell = { faces: [...m.sides[n[1] > n[0] ? 1 : 0].faces], thickness_mm: m.thickness_mm };
  // a support that names a plane holds a line of points there, and a sheet turns about a line. As the cut edge itself it holds like the face it was on the solid
  const plane = (r) => { for (let i = 0; i < 8 && typeof r === 'string'; i++) r = s.regions?.[r]; return !!r?.plane; }, skin = m.sides.flatMap((x) => x.faces);
  for (const b of s.bcs || []) { const F = b.dofs?.length && !b.coupling && plane(b.region) ? m.facesOf?.(b.region) || [] : []; if (F.length && !F.some((f) => skin.includes(f))) { if (typeof b.region === 'string') b.name ??= b.region; b.region = { faces: F }; } }
  return { setup: s, nodeId: 'shell' };
}
export function sheetDetails(s, m) {
  const f = s.shell, i = sideOf(s, m); if (!f) return { title: 'Thin sheet', groups: [], actions: m && (m.sides || m.surface) ? [{ id: 'add-def' }] : [] };
  return { title: 'Thin sheet', actions: [{ id: 'delete' }], groups: [G('Definition', [
    ...(m?.sides ? [R('shell.side', 'The checked side. Put loads and supports on it or on the cut edges', 'select', i < 0 ? 'own' : String(i), { short: 'Side', options: O([...m.sides.map((x, k) => [String(k), x.name]), ...(i < 0 ? [['own', 'Faces chosen before']] : [])]) })] : []),
    R('shell.thickness_mm', 'Thickness of the sheet', 'num', f.thickness_mm ?? null, { unit: 'len', short: 'Thickness', hold: 'needed' })])] };
}
export function setSheet(s0, key, v, m) {
  const s = copy(s0); if (key === 'shell.side') { if (m?.sides?.[+v]) s.shell.faces = [...m.sides[+v].faces]; } else if (v == null || v === '') delete s.shell.thickness_mm; else s.shell.thickness_mm = v; return s;
}
export const dropSheet = (s0) => { const s = copy(s0); delete s.shell; return { setup: s }; };

// what a thin sheet does not take, as the engine says it: [the row of the page, the sentence]. The sentence is on the card of the sheet too
const NOT = { connections: 'A thin sheet takes no joints. Remove them, or check it as a solid.', mating_parts: 'A thin sheet is checked alone. Remove the other parts, or check it as a solid.', fatigue: 'Fatigue is not checked in a thin sheet. Remove it, or check the part as a solid.',
  fdm: 'Print layers are not checked in a thin sheet. Remove that check, or check the part as a solid.', bolts: 'Bolts are not checked in a thin sheet: the moment its edge holds is not known. Remove that check, or check the part as a solid.', welds: 'Welds are not checked in a thin sheet: the moment its edge holds is not known. Remove that check, or check the part as a solid.' };
export const wishes = (s) => ['topology', 'optimize'].filter((k) => s[k]);
export function wrongSheet(s, m) {
  const f = s.shell, out = [], add = (id, t) => { out.push(['shell', t]); if (id) out.push([id, t]); }; if (!f) return out;
  if (!(f.thickness_mm > 0)) add('', f.thickness_mm == null ? 'Type the thickness of the sheet.' : 'The thickness must be above zero.');
  else if (isOff(s, m)) add('', 'The part has a different thickness than the one typed here.');
  if (!ONLY.includes(of(s))) add('analysis', 'A thin sheet works only with static stress, buckling and natural frequencies.');
  for (const [k, t] of Object.entries(NOT)) { const v = s[k]; if (Array.isArray(v) ? v.some((x) => !x.suppressed) : v) add(k === 'fatigue' || k === 'fdm' ? k : k === 'mating_parts' ? '' : `${k === 'connections' ? 'conn' : k}/${v.findIndex((x) => !x.suppressed)}`, t); }
  if (wishes(s).length) add('', '“Make it lighter” is still in the setup. A thin sheet does not take it.');
  if (s.material?.hyperelastic) add('material', 'Rubber cannot be checked as a thin sheet.'); if (s.material?.orthotropic?.direction?.axis || s.material?.direction?.axis) add('material', 'A thin sheet takes no material directions around an axis.');
  const no = otherSide(s, m), side = m?.sides?.[sideOf(s, m)]?.name;
  for (const [id, r] of rows(s)) {
    const n = r.name ? `“${r.name}”` : id.startsWith('bc/') ? 'A support' : 'A load', F = m?.facesOf?.(r.region) || [];
    if (r.stiffness_N_per_mm != null || r.stiffness_N_per_mm3 != null) add(id, `${n} is a spring, which a thin sheet does not take.`); if (r.coupling || r.cyl) add(id, `${n} holds the faces as one or around an axis, which a thin sheet does not take. Use a fixed support.`);
    if (F.some((x) => no.includes(x))) add(id, `${n} sits on the side that is not checked. Pick its faces on ${side ? `the checked side (${side.replace(/^The /, 'the ')})` : 'the checked side'}, or choose the other side.`);
    else if (['pressure', 'bearing'].includes(r.type) && Array.isArray(f.faces) && m?.sides && F.some((x) => !f.faces.includes(x))) add(id, `${n} presses on a cut edge. A thin sheet takes that only on its side: use a force there.`);
  }
  return out;
}
