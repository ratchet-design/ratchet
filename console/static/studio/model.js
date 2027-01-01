// The setup model of the page: the rows of fea-model.js plus what the engine can do beyond them (own weight, springs, a support that moves, depth, heat, shaking, combinations of load cases).
// What is not here comes from fea-model.js unchanged. No page and no server in here: node can run it.
import * as F from '../fea-model.js';
import * as A from './runs.js';
import * as B from './fasten.js';
import { system } from './units.js'; import * as L from './layers.js'; import * as K from './known.js'; import * as T from './sheet.js';
import { bodyTitle, pretty } from '../names.js'; export { bodyTitle, pretty };
export * from '../fea-model.js';
export { bendOwn, closes, fitMat, judged, lack, unsaid, yieldOf } from './runs.js';

const copy = (x) => structuredClone(x), { R, G, O } = A;
const len = (v) => Math.hypot(...(v || [0])), uniq = (base, taken) => { if (!taken.includes(base)) return base; let n = 2; while (taken.includes(`${base} ${n}`)) n++; return `${base} ${n}`; };
const G1 = 9810;   // one g in mm/s², as the contract counts it
const WATER = 9.81e-6, SEA = 1.0055e-5;   // MPa for every mm under the surface

// kind: [label, group, how a new one starts, needs no faces]
const MORE = {
  spring: ['Spring Support', 'Supports', { dofs: [1, 2, 3], stiffness_N_per_mm: 0 }], heat: ['Fixed Temperature', 'Supports', { temperature_C: 20 }],
  gravity: ['Own Weight', 'Loads', { type: 'gravity', vector: [0, 0, -G1] }, true], moved: ['Moved Support', 'Loads', { type: 'move', support: '', vector: [0, 0, 0] }, true], depth: ['Pressure by Depth', 'Loads', { type: 'pressure', p_MPa: 0, depth: { from: [0, 0, 0], down: [0, 0, -1], MPa_per_mm: WATER } }],
  film: ['Air Cooling', 'Loads', { type: 'film', h_W_m2K: 10, sink_C: 20 }], flux: ['Heat on a Face', 'Loads', { type: 'heat_power', power_W: 0 }], heatgen: ['Heat Made Inside', 'Loads', { type: 'heat_power', power_W: 0, body: 'PART' }, true],
  shake: ['Shaking of the Supports', 'Loads', { type: 'base_accel', accel_g: 0, direction: [0, 0, 1] }, true],
};
export const INSERTS = [...F.INSERTS, ...Object.entries(MORE).map(([kind, [label, group]]) => ({ kind, label, group, unscoped: false })), { kind: 'combo', label: 'Combination', group: 'Loads', unscoped: true }];
export const faceless = (kind) => ['rotational', 'probe', 'step', 'mating_part', 'combo'].includes(kind) || !!MORE[kind]?.[3];
export const isSpring = (b) => b.stiffness_N_per_mm != null || b.stiffness_N_per_mm3 != null;
export const bcKind = (b) => (b.temperature_C != null && !b.dofs?.length ? 'heat' : isSpring(b) ? 'spring' : b.coupling ? 'remote_disp' : b.cyl ? 'cylindrical' : [...(b.dofs || [])].filter((d) => d < 4).sort().join() === '1,2,3' && !b.values?.some?.((x) => x) ? 'fixed' : 'displacement');
export const loadKind = (l) => (l.type === 'pressure' && l.depth ? 'depth' : l.type === 'heat_power' && 'region' in l ? 'flux' : { distributed: 'force', force: 'force', pressure: 'pressure', bearing: 'bearing', centrifugal: 'rotational', gravity: 'gravity', move: 'moved', film: 'film', heat_flux: 'flux', heat_power: 'heatgen', base_accel: 'shake', joint: 'joint' }[l.type] ?? (l.type === 'remote' ? (!len(l.force) && len(l.moment) ? 'moment' : 'remote_force') : l.type));
export const kindOf = (id, it) => (!it ? null : /^bc\//.test(id) ? bcKind(it) : /(^|\/)load\/\d+$/.test(id) ? loadKind(it) : /^combo\//.test(id) ? 'combo' : null);
const mine = (k) => k in MORE || k === 'combo';

// ---------------------------------------------------------------- a support that moves names the support, so that one needs a name of its own
const carries = (b) => !b.suppressed && !b.coupling && !b.cyl && !isSpring(b) && b.dofs?.length;   // what holds a direction outright can be moved in it
const only = (s, n) => n && s.bcs.filter((b) => b.name === n).length === 1;
const nameIt = (s, i) => { const b = s.bcs[i]; if (!only(s, b.name)) b.name = uniq(b.name || (typeof b.region === 'string' ? b.region : F.INSERTS.find((x) => x.kind === bcKind(b))?.label || 'Support'), s.bcs.filter((x) => x !== b).map((x) => x.name)); return b.name; };
export const movedRow = (s, l) => (s.bcs || []).find((b) => b.name && b.name === l.support);
// how far a support is moved is a load of its own to the engine; on the card it is one value of the support
const moveOf = (s, b) => (b.name ? allLoads(s).filter((l) => l.type === 'move' && l.support === b.name && !l.suppressed) : []), canMove = (s, b) => ['static', 'thermal_stress'].includes(s.analysis || 'static') && !!b.dofs && !b.suppressed && !b.coupling && !b.cyl && !isSpring(b) && moveOf(s, b).length < 2;
const dropMoves = (s, L) => { const keep = (x) => x.filter((l) => !L.includes(l)); if (s.loads) s.loads = keep(s.loads); for (const t of s.steps || []) if (t.loads) t.loads = keep(t.loads); };
function setMoves(s0, id, v, step) {
  const s = copy(s0), i = +id.slice(3), b = s.bcs[i], [had] = moveOf(s, b); if (!v.some((x) => x)) { if (had) dropMoves(s, [had]); return s; }
  b.dofs = [...new Set([...b.dofs, ...[1, 2, 3].filter((d) => v[d - 1])])].sort(); const support = nameIt(s, i); if (had) { had.vector = v; had.support = support; return s; }
  const to = s.steps?.length ? s.steps[step] || s.steps.at(-1) : s; (to.loads ??= []).push({ type: 'move', support, vector: v }); return s;
}
export const allLoads = (s) => [...(s?.loads || []), ...(s?.steps || []).flatMap((t) => t.loads || [])];

// ---------------------------------------------------------------- rows
export const getItem = (s, id) => (!id ? undefined : id === 'fdm' ? s.fdm : id === 'shell' ? s.shell : B.isFasten(id) ? B.fastenItem(s, id) : id.startsWith('combo/') ? s.combinations?.[id.slice(6)] : F.getItem(s, id));
const upOf = (d) => { const l = len(d) || 1, i = d.findIndex((x) => Math.abs(x) > 0.999 * l); return i < 0 ? null : [i, d[i] < 0 ? 1 : -1]; };   // the axis the depth is measured along, and which way up is
export function setLevel(it, v) { const u = upOf(it.depth.down || [0, 0, -1]); if (u) { const p = [0, 0, 0]; p[u[0]] = v; it.depth.from = p; } }
const levelOf = (it) => { const u = upOf(it.depth.down || [0, 0, -1]); return u ? it.depth.from[u[0]] : null; };

// a material that breaks without yielding has no yield strength: it takes what it breaks at in tension, and in compression when known
const matAt = (s, id) => (id === 'material' || id === 'material/part' ? s.material : /^geometry\/mp\//.test(id) ? getItem(s, id)?.material : null);
function matRows(d, m, s) {
  const g = d.groups.find((x) => x.title === 'Properties'), i = g ? g.rows.findIndex((r) => r.key === 'material.yield_MPa') : -1; if (i < 0) return; const more = A.matRows(s, m); if (more.drop.length) { g.rows = [...g.rows.filter((r) => !more.drop.includes(r.key.slice(9))), ...more.rows]; return; } g.rows.push(...more.rows); const S = (k, label) => R(`material.${k}`, label, 'num', m[k] ?? null, { unit: 'stress' });
  g.rows.splice(i, 1, R('material.brittle', 'It breaks without yielding first, like glass, ceramic or cast iron', 'bool', m.brittle === true), ...(m.brittle ? [{ ...S('Sut_MPa', 'Tensile strength'), hold: 'not set' }, S('Suc_MPa', 'Compressive strength. Empty: the tensile strength counts for both')] : [{ ...g.rows[i], hold: 'not set' }, { ...S('Sut_MPa', 'Tensile strength'), hold: 'not set' }]));
}

export function details(s, id, ctx) {
  if (B.isFasten(id)) return B.fastenDetails(s, id, ctx?.joints); if (id === 'fdm') return L.layerDetails(s); if (id === 'shell') return T.sheetDetails(s, ctx?.sheet);
  const it = getItem(s, id), k = kindOf(id, it), an = s.analysis || 'static', plain = A.of(s) === 'static', isLoad = /(^|\/)load\/\d+$/.test(id), course = it && (isLoad || /^bc\//.test(id)) ? A.courseRows(s, it, isLoad) : null; let d = mine(k) ? null : F.details(s, id, ctx);
  const timed = (r) => { if (!course) return r; const rows = r.groups.filter((g) => !/advanced/i.test(g.title)).at(-1).rows, i = rows.findIndex((x) => x.key === 'name'); for (const g of r.groups) g.rows = g.rows.filter((x) => !course.drop.includes(x.key)); const to = r.groups.filter((g) => !/advanced/i.test(g.title)).at(-1).rows; to.splice(i < 0 ? to.length : Math.min(i, to.length), 0, ...course.rows); if (course.late.length) r.groups.push(G('Advanced', course.late)); return r; };
  if (d) {
    const m = matAt(s, id); if (m) matRows(d, m, s); if (/^bc\//.test(id) && it?.temperature_C != null) d.groups[1].rows.push(R('temperature_C', 'Temperature', 'num', it.temperature_C, { unit: '°C' }));
    if (k === 'displacement' || (k === 'fixed' && (/^Displacement/.test(it.name || '') || moveOf(s, it).length))) if (canMove(s, it)) { const g = d.groups.find((x) => x.rows.some((r) => r.key === 'dofs')); g?.rows.splice(g.rows.findIndex((r) => r.key === 'dofs') + 1, 0, R('moves', 'How far the part is moved here. Zero holds it in place', 'vec3', moveOf(s, it)[0]?.vector || [0, 0, 0], { unit: 'len', short: 'Moves by' })); }
    if (id.startsWith('probe/')) d.groups.push(...[K.knownRows(s, id)].filter(Boolean));
    if (id === 'analysis') d.groups = [...A.runRows(s, ctx), ...(plain ? d.groups : [])]; if (id === 'criteria' && (!plain || an === 'modal' || (s.material?.name && !A.judged(s)))) d.groups = A.passRows(s, ctx); else if (id === 'criteria') { const L = d.groups[0].rows; L.splice(L.findIndex((r) => r.key === 'criteria.sf_required') + 1, 0, ...A.moveRow(s)); } return timed(d);
  }
  if (!it) return null;
  const acts = [{ id: 'suppress' }, { id: 'duplicate' }, { id: 'delete' }], res = (rows, actions = acts) => timed({ title: MORE[k]?.[0] || it.name, groups: [G('Definition', rows)], actions }), scope = R('scope', 'Geometry', 'scope', it.region ?? null);
  if (k === 'combo') return res([R('name', 'Name', 'text', it.name), ...(s.steps || []).map((t, j) => R(`f/${j}`, t.name, 'num', it.factors?.[t.name] ?? '', { unit: '×', hold: '0', hint: 'How many times this load case counts. Empty: not in it' }))], acts.slice(1));
  if (k === 'spring') { const per = it.stiffness_N_per_mm3 != null; return res([scope, R('per', 'The stiffness is that of', 'select', per ? 'area' : 'all', { options: O([['all', 'the whole face'], ['area', 'each piece of area']]) }), per ? R('stiffness_N_per_mm3', 'Stiffness per area', 'num', it.stiffness_N_per_mm3, { unit: 'stiffA' }) : R('stiffness_N_per_mm', 'Stiffness of the whole face, in each direction it holds', 'num', it.stiffness_N_per_mm, { unit: 'stiff' }), R('dofs', 'Springs back in', 'dofs', it.dofs || [], { options: O([[1, 'X'], [2, 'Y'], [3, 'Z']]) }), R('name', 'Name', 'text', it.name || '')]); }
  if (k === 'heat') return res([scope, R('temperature_C', 'Temperature', 'num', it.temperature_C, { unit: '°C' }), R('name', 'Name', 'text', it.name || '')]);
  const bodies = (key, all) => (s.mating_parts?.length || (it[key] && it[key] !== 'PART') ? [R(key, 'Of part', 'select', it[key] ?? '', { options: O([...(all ? [['', 'All parts']] : []), ['PART', 'The first part'], ...(s.mating_parts || []).map((m) => [m.name, bodyTitle(m.name)])]) })] : []);
  if (k === 'gravity') return res([R('vector', 'How strong gravity is', 'vec3', it.vector, { unit: 'accel', short: 'Gravity' }), ...bodies('body', true)]);
  if (k === 'moved') { const L = (s.bcs || []).map((b, i) => [b, i]).filter(([b]) => carries(b)); return res([R('support', 'Which support', 'select', it.support, { options: O([...(L.some(([b]) => only(s, b.name) && b.name === it.support) ? [] : [[it.support, it.support || 'Choose']]), ...L.map(([b, i]) => [only(s, b.name) ? b.name : `#${i}`, b.name || `Support ${i + 1}`])]) }), R('vector', 'How far it moves. Only in directions the support holds', 'vec3', it.vector, { unit: 'len', xyz: true, short: 'Moves by' })]); }
  if (k === 'depth') {
    const D = it.depth, u = upOf(D.down || [0, 0, -1]), w = D.MPa_per_mm; return res([scope, R('liquid', 'What it is filled with', 'select', w === WATER ? 'water' : w === SEA ? 'sea' : 'own', { options: O([['water', 'Fresh water'], ['sea', 'Sea water'], ['own', 'Something else']]) }), R('depth.MPa_per_mm', 'How much the pressure grows with depth', 'num', w, { unit: 'perdepth' }), R('depth.down', 'Which way is down', 'dir', D.down || [0, 0, -1]),
      u ? R('level', `Where the surface of the liquid is, along ${'XYZ'[u[0]]}`, 'num', D.from[u[0]], { unit: 'len' }) : R('depth.from', 'A point on the surface of the liquid', 'vec3', D.from, { unit: 'len', short: 'Surface at' }), R('p_MPa', 'Pressure on the surface itself', 'num', it.p_MPa ?? 0, { unit: 'stress', short: 'On top' })]);
  }
  if (k === 'film') return res([scope, R('h_W_m2K', system() === 'si' ? 'How well the air takes heat. Still air about 5 to 10, a fan 25 to 100' : 'How well the air takes heat. Still air about 1 to 2, a fan 4 to 18', 'num', it.h_W_m2K, { unit: 'W/m²K' }), R('sink_C', 'Temperature of the air', 'num', it.sink_C, { unit: '°C' })]);
  if (k === 'flux') { const key = sizeKey(id, it); return res([scope, R(key, key === 'power_W' ? 'Heat that goes in through all these faces together' : 'Heat that goes in through each square metre', 'heat', it[key])]); }
  if (k === 'heatgen') return res([...bodies('body'), R('power_W', 'Heat made in the whole part', 'num', it.power_W, { unit: 'W' })]);
  return res([R('accel_g', 'How hard everything it is mounted on shakes', 'num', it.accel_g, { unit: 'g' }), R('direction', 'Which way', 'dir', it.direction)]);
}

export const setProp = (s0, id, key, value, bbox, ctx) => (key === 'moves' ? setMoves(s0, id, value, ctx?.step) : id === 'fdm' ? L.setLayer(s0, key, value) : id === 'shell' ? T.setSheet(s0, key, value, ctx?.sheet) : B.isFasten(id) ? B.setFasten(s0, id, key, value) : B.follow(s0, setOne(s0, id, key, value, bbox)));
function setOne(s0, id, key, value, bbox) {
  if (K.isKnown(key)) return K.setKnown(s0, id, key, value);
  const old = getItem(s0, id), k = kindOf(id, old);
  if (k === 'combo') { const s = copy(s0), c = getItem(s, id); if (key === 'name') { if (value && ![...(s.steps || []), ...s.combinations].some((x) => x.name === value)) c.name = value; } else { const n = s.steps[+key.slice(2)]?.name; if (n) if (value) (c.factors ??= {})[n] = value; else delete c.factors?.[n]; } return s; }
  if (id === 'analysis' || id === 'criteria') { const s = copy(s0); if (A.setRun(s, key, value)) return s; }
  if (old && (/^bc\//.test(id) || /(^|\/)load\/\d+$/.test(id))) { const s = copy(s0); if (A.setCourse(s, getItem(s, id), key, value)) return s; }
  if (matAt(s0, id) && key.startsWith('material.')) { const s = copy(s0); if (A.setMat(s, matAt(s, id), key, value)) return s; }
  const s = mine(k) && ['per', 'liquid', 'level', 'support', 'body'].includes(key) ? copy(s0) : F.setProp(s0, id, key, value, bbox), it = getItem(s, id);
  if (id.startsWith('probe/') && ['field', 'comp', 'mode'].includes(key) && value !== old?.[key]) K.dropKnown(s, id.slice(6));
  if (key === 'material.brittle') { const m = matAt(s, id); if (value) delete m.yield_MPa; else { delete m.brittle; delete m.Suc_MPa; } }
  if (/^material\.Su[tc]_MPa$/.test(key) && value == null) delete matAt(s, id)[key.slice(9)];
  if (k === 'spring' && key === 'per') { const v = it.stiffness_N_per_mm ?? it.stiffness_N_per_mm3; delete it.stiffness_N_per_mm; delete it.stiffness_N_per_mm3; it[value === 'area' ? 'stiffness_N_per_mm3' : 'stiffness_N_per_mm'] = v; }
  if (k === 'depth') { if (key === 'liquid') it.depth.MPa_per_mm = { water: WATER, sea: SEA }[value] ?? +(it.depth.MPa_per_mm * 1.2).toPrecision(4); if (key === 'level') setLevel(it, value ?? 0); if (key === 'depth.down') { const v = levelOf(old); if (v != null) setLevel(it, v); } }
  if (k === 'moved' && key === 'support') it.support = value[0] === '#' ? nameIt(s, +value.slice(1)) : value;
  if (key === 'dofs' && /^bc\//.test(id)) { const L = moveOf(s, it); for (const l of L) l.vector = l.vector.map((x, i) => (it.dofs.includes(i + 1) ? x : 0)); dropMoves(s, L.filter((l) => !l.vector.some((x) => x))); }   // a direction it no longer holds cannot move
  if (key === 'body' && (k === 'gravity' || k === 'heatgen')) if (value) it.body = value; else delete it.body;
  if (key === 'name' && /^bc\//.test(id) && old.name && old.name !== it.name) for (const l of allLoads(s)) if (l.type === 'move' && l.support === old.name) l.support = it.name || nameIt(s, +id.slice(3));   // a support keeps its movement when it gets another name
  return s;
}

export function insert(s0, kind, o = {}) {
  if (kind === 'combo') { const s = copy(s0), C = (s.combinations ??= []); C.push({ name: uniq('Combination', [...(s.steps || []), ...C].map((x) => x.name)), factors: Object.fromEntries((s.steps || []).map((t) => [t.name, 1])) }); return { setup: s, nodeId: `combo/${C.length - 1}` }; }
  if (!mine(kind)) { const r = F.insert(s0, kind, o), it = !r.existing && getItem(r.setup, r.nodeId); if (it && kind === 'moment') it.moment = [0, 0, 0]; else if (it && SIZE[kind]) it[SIZE[kind]] = 0; if (it && kind === 'bolt' && !r.setup.preload && A.closes(r.setup, r.setup.analysis)) r.setup.preload = { loads: [] }; return r; } const [label, group, x] = MORE[kind], r = F.insert(s0, group === 'Supports' ? 'displacement' : 'rotational', o), it = getItem(r.setup, r.nodeId), s = r.setup, face = !MORE[kind][3] && { region: o.faces?.length ? { faces: [...o.faces] } : null };
  for (const k of Object.keys(it)) delete it[k]; Object.assign(it, group === 'Supports' ? { name: uniq(label, s.bcs.map((b) => b.name)) } : {}, x.type ? { type: x.type } : {}, face || {}, copy(x));
  if (kind === 'moved') { const i = s.bcs.findIndex(carries); if (i >= 0) it.support = nameIt(s, i); }
  return r;
}
// The setup with something to compare between the two meshes of a check
export function withCompare(s0) {
  const s = copy(s0), an = s.analysis || 'static', put = (probes) => { s.convergence = { tol_pct: 2, ...s.convergence, probes }; return s; }; if (an === 'modal' && !Object.keys(s.probes || {}).length) return put(['f1']);
  const P = (s.probes ??= {}); if (!Object.keys(P).length) { if (an === 'thermal') P.T_max = { region: 'ALL', field: 'T', comp: 'T', reduce: 'max' }; else P.vm_max = { region: 'ALL', field: 'S', comp: 'mises', reduce: 'max' }; } return put(Object.keys(P));
}
export const toEngine = (s) => B.live(s, F.toEngine(s));
// The bodies that no support reaches through any joint, by their names; PART is the first one. The rule of assembly.py (loose) for the setup on the screen
export function loose(s0) {
  const s = F.toEngine(s0), all = ['PART', ...(s.mating_parts || []).map((m) => m.name)], is = (x) => !!x && typeof x === 'object' && !Array.isArray(x); if (all.length < 2) return [];
  const of = (r, body, deep = 0) => { if (typeof r === 'string') return r === 'ALL' || deep > 20 ? all : of(s.regions?.[r], body, deep + 1); if (!is(r)) return all; const b = 'body' in r ? r.body : body, L = ['and', 'or', 'not'].flatMap((k) => (r[k] || []).flatMap((x) => of(x, b, deep + 1))); return L.length ? L : b === '*' ? all : [b || 'PART']; };
  const on = new Set((s.bcs || []).filter((b) => 'dofs' in b).flatMap((b) => of(b.region))), links = (s.connections || []).map((c) => ['a', 'b', 'head', 'thread'].filter((k) => k in c).flatMap((k) => of(c[k]))); if (!on.size) on.add('PART');
  for (let n = 0; n !== on.size;) { n = on.size; for (const l of links) if (l.some((x) => on.has(x))) l.forEach((x) => on.add(x)); } return all.filter((x) => !on.has(x));
}
export function remove(s0, id) {
  if (B.isFasten(id)) return B.removeFasten(s0, id); if (id === 'fdm') return L.dropLayers(s0); if (id === 'shell') return T.dropSheet(s0);
  if (id.startsWith('combo/')) { const s = copy(s0); s.combinations.splice(+id.slice(6), 1); if (!s.combinations.length) delete s.combinations; return { setup: s }; }
  const r = F.remove(s0, id); if (r.setup) B.removed(s0, r.setup); return r;
}
export function duplicate(s0, id) {
  if (id.startsWith('combo/')) { const s = copy(s0), i = +id.slice(6), c = copy(s.combinations[i]); c.name = uniq('Combination', [...(s.steps || []), ...s.combinations].map((x) => x.name)); s.combinations.splice(i + 1, 0, c); return { setup: s, nodeId: `combo/${i + 1}` }; }
  return F.duplicate(s0, id);
}
const SIZE = { pressure: 'p_MPa', rotational: 'rpm', flux: 'q_W_m2', heatgen: 'power_W', shake: 'accel_g', spring: 'stiffness_N_per_mm' };   // a new one starts empty: nobody has said how much
export const sizeKey = (id, it) => { const k = SIZE[kindOf(id, it)]; return k === 'stiffness_N_per_mm' && it.stiffness_N_per_mm3 != null ? 'stiffness_N_per_mm3' : k === 'q_W_m2' && it.type === 'heat_power' ? 'power_W' : k; };
export const firstEmptyField = (s, id) => { const it = getItem(s, id), k = sizeKey(id, it); return k ? (it[k] ? null : k) : mine(kindOf(id, it)) ? null : F.firstEmptyField(s, id); };

// ---------------------------------------------------------------- what is wrong with a row, for the kinds fea-model.js does not know. The engine checks the whole setup when it is saved
// The rules of fea-model.js are those of a stress run, a frequency run and a buckling run. Any other analysis is shown to it as a stress run, without what only that analysis has
function twin(s) {
  if (['static', 'modal', 'buckle'].includes(s.analysis ?? 'static') && !s.nonlinear && !s.preload) return s; const t = { ...s }; if (!['modal', 'buckle'].includes(s.analysis)) t.analysis = 'static'; for (const k of ['time', 'thermal', 'nonlinear', 'preload', 'damping', 'harmonic', 'random', 'shock']) delete t[k];
  if (t.analysis === 'static') { delete t.modes; t.probes = Object.fromEntries(Object.entries(s.probes || {}).filter(([, p]) => ['U', 'S'].includes(p.field))); if (s.convergence?.probes) t.convergence = { ...s.convergence, probes: s.convergence.probes.filter((n) => n in t.probes || !(n in (s.probes || {}))) }; t.checks = (s.checks || []).filter((c) => c.probe in t.probes); const c = s.criteria; if (c?.sf_required == null) delete t.criteria; else t.criteria = { stress_probe: c.stress_probe, sf_required: c.sf_required, ...(c.exclude ? { exclude: c.exclude } : {}) }; }
  return t;
}
const HEATONLY = /^No supports|^The only support is|^Every support is|degrees of freedom|needs a material density/, STIFF = /^Young's modulus|^Poisson's ratio|^Yield strength/;
export function validate(s, ctx) {
  const an = s.analysis || 'static', soft = !!(s.material?.hyperelastic || s.material?.orthotropic), other = !['static', 'modal', 'buckle'].includes(an), pushed = an === 'static' || an === 'transient' || an === 'harmonic';
  const E = (nodeId, msg) => ({ nodeId, msg, level: 'error' }), out = F.validate(twin(s), ctx).filter((p) => { const it = p.nodeId && getItem(s, p.nodeId), k = kindOf(p.nodeId || '', it); return (!mine(k) || /geometry selected/i.test(p.msg)) && !(s.material?.brittle && /needs a material yield strength/.test(p.msg)) && !(an === 'thermal' && (HEATONLY.test(p.msg) || STIFF.test(p.msg))) && !(soft && (STIFF.test(p.msg) || /needs a material yield strength/.test(p.msg))) && !(other && !pushed && /^No load defined/.test(p.msg)) && !(s.preload && /Remote Displacement needs|Load cases need/.test(p.msg)) && !(an === 'modal' && /needs a static analysis \(only Bonded|^Modal analysis needs a density/.test(p.msg)); }).map((p) => (/needs a material density/.test(p.msg) ? { ...p, level: 'todo' } : p)), dens = !F.hasMaterial(s.material) || s.material.density_t_mm3 > 0;
  for (const [id, msg] of [...B.wrongFasten(s), ...L.wrongLayers(s), ...K.wrongKnown(s), ...T.wrongSheet(s, ctx?.sheet)]) out.push(E(id, msg));
  for (const [id, msg, level] of A.wrongRun(s)) if (!out.some((p) => p.nodeId === id && p.msg === msg)) out.push({ ...E(id, msg), ...(level ? { level } : {}) });
  const rows = [...(s.bcs || []).map((b, i) => [`bc/${i}`, b]), ...(s.loads || []).map((l, i) => [`load/${i}`, l]), ...(s.steps || []).flatMap((t, j) => (t.loads || []).map((l, i) => [`step/${j}/load/${i}`, l]))];
  for (const [id, it] of rows) {
    if (it.suppressed) continue; const wrong = A.wrongCourse(it); if (wrong) out.push(E(id, wrong)); const k = kindOf(id, it), todo = (msg) => out.push({ nodeId: id, msg, level: 'todo' }), pos = (v, msg) => { if (!v) todo(msg); else if (!(v > 0)) out.push(E(id, msg)); };   // todo: still to type. It can be kept like that, and is not solved
    if (k === 'spring') { pos(it.stiffness_N_per_mm ?? it.stiffness_N_per_mm3, 'The stiffness of a spring is above zero.'); if (!it.dofs?.length) out.push(E(id, 'Tick at least one direction it springs back in.')); }
    if (k === 'gravity') { if (!len(it.vector)) todo('Type how strong gravity is; on the ground it is 1 g.'); if (!dens) todo('The material needs a density before it weighs anything.'); }
    if (k === 'moved') { const b = movedRow(s, it), no = b && [0, 1, 2].filter((i) => it.vector[i] && !b.dofs?.includes(i + 1)); if (!b) out.push(E(id, (s.bcs || []).some(carries) ? 'Choose the support that moves.' : 'Only a fixed support can move. Add one first.')); else if (!len(it.vector)) todo('Type how far it moves.'); else if (no.length) out.push(E(id, `${b.name} does not hold ${no.map((i) => 'XYZ'[i]).join(' or ')}, so it cannot move it that way.`)); }
    if (k === 'depth') pos(it.depth.MPa_per_mm, 'The pressure has to grow with depth.');
    if (k === 'film') pos(it.h_W_m2K, 'Type how well the air takes heat; it is above zero.');
    if (k === 'shake' && !it.accel_g) todo('Type how hard it shakes.');
  }
  if (s.material?.brittle && s.criteria?.sf_required != null && !(s.material.Sut_MPa > 0)) out.push(E('material', 'Type the stress it breaks at in tension. What does not yield is judged by that.'));
  if (s.material?.orthotropic && s.criteria?.sf_required != null) { const no = A.unsaid(s); if (no.length) out.push(E('material', `Type what it breaks at under Own values: ${no.join('; ')}. A safety factor needs each of them.`)); }
  if (!s.material?.brittle && s.material?.Sut_MPa > 0 && s.material.yield_MPa > s.material.Sut_MPa) out.push(E('material', 'It cannot yield above the stress it breaks at. Correct one of the two.'));
  (s.combinations || []).forEach((c, i) => { if (!Object.keys(c.factors || {}).length) out.push(E(`combo/${i}`, 'Type a factor for at least one load case.')); });
  return out;
}
