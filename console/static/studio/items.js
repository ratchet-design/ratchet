// A setup as a flat list of rows: what holds the part, what loads it, what joins it. Ids are those of fea-model.js, so its setProp and remove take them.
import { facesOf, faceOf, sidesOf, areaOf, areasMoved, bodyOfRegion, setup, span, mainBody, box, home } from './view/pick.js';
import { S, act, numbers } from './store.js';
import { peak } from './surface.js';
import { out, system, unit } from './units.js';
import * as M from './model.js';
import { bodyTitle, cadTitle, setupNames } from '../names.js';

// What the menus call each of them. A row and a card nobody named are called the same
export const NAME = { fixed: 'Fixed', displacement: 'Held in some directions', cylindrical: 'Hinge in a hole', remote_disp: 'Held from a point', force: 'Force', pressure: 'Pressure', bearing: 'Bearing load in a hole', moment: 'Moment', remote_force: 'Force from a point', joint: 'Force from the assembly', rotational: 'Spinning', spring: 'Held by a spring', gravity: 'Own weight', depth: 'Pressure that grows with depth', moved: 'A support that moves', step: 'Another load case', heat: 'Fixed temperature', film: 'Air that cools or warms', flux: 'Heat on a face', heatgen: 'Heat made inside', shake: 'The supports shake', bonded: 'Bonded', contact: 'Contact', bolt: 'Bolt', pin: 'Pin' };
export const LABEL = { ...Object.fromEntries(M.INSERTS.map((i) => [i.kind, i.label[0] + i.label.slice(1).toLowerCase()])), ...NAME, fixed: 'Fixed support', step: 'Load case' };
const WORD = { force: 'force', pressure: 'pressure', bearing: 'force', remote_force: 'force', joint: 'force', moment: 'moment', rotational: 'spin', bonded: 'bond', contact: 'contact', bolt: 'bolt', pin: 'pin', spring: 'spring', depth: 'pressure', film: 'air', flux: 'heat' };
export const bodyName = (id) => (!id || id === 'part' || id === 'PART' ? (S.b?.setup?.mating_parts?.length && cadTitle('part')) || S.b?.title || S.pid : bodyTitle(id));   // among the parts of one file the first one has its own name, not that of the file
const { bcKind, loadKind } = M; export const { allLoads, pretty } = M;
// A joint the program named after its two parts, PART_UPPER_PLATE, is written as the two of them: Rail on Upper plate
export function jointName(name, s) {
  const L = ['PART', ...(s?.mating_parts || []).map((m) => m.name)], a = L.find((p) => name?.startsWith(`${p}_`) && L.includes(name.slice(p.length + 1))); return a ? `${bodyName(a)} on ${bodyName(name.slice(a.length + 1))}` : '';
}
// Every name of the setup that is written in capitals, the longest first: a joint's name begins with a part's
setupNames(() => { const s = setup() || S.b?.setup, P = s?.mating_parts || []; if (!P.length) return []; return [...(s.connections || []).map((c) => [c.name, jointName(c.name, s)]), ...['PART', ...P.map((m) => m.name)].map((n) => [n, bodyName(n)])].filter(([n, to]) => to && /^[A-Z][A-Z0-9_]{2,}$/.test(n)).sort((a, b) => b[0].length - a[0].length); });
const PLACES = [['left', 'right'], ['front', 'back'], ['bottom', 'top']];   // where a row lies among those called the same, as the views name the sides
const SAME = new RegExp(`^(${M.INSERTS.map((i) => i.label).join('|')}|${Object.values(NAME).join('|')})( \\d+)?( (${PLACES.flat().join('|')}|no\\. \\d+))?$`, 'i'), APART = new RegExp(` (${PLACES.flat().join('|')}|no\\. \\d+)$`); export const auto = (n) => !n || SAME.test(n) || /^(faces?|ns|sel|region|selection|all|[a-z_]*(support|force|load|pressure|displacement|moment))[_ ]?\d*$/i.test(n);   // a name made by the program says nothing
const AX = 'XYZ', len = (v) => Math.hypot(...v), n0 = (v) => { for (let p = 4; p < 7; p++) { const r = +(+v).toPrecision(p); if (Math.abs(r - v) <= 2e-8 * Math.abs(v)) return r; } return +(+v).toPrecision(4); };   // four digits, or up to six where the number has no more than that: 1.0625 in stays as it was typed
export const fmt = (v) => n0(v).toLocaleString('en-US', { maximumFractionDigits: 6 });
export const amount = (v, kind) => { return `${fmt(out(v, kind))} ${unit(kind)[0]}`; };
const axisOf = (v) => { const l = len(v), i = v.findIndex((x) => Math.abs(x) > 0.999 * l); return l && i >= 0 ? `${v[i] < 0 ? '−' : '+'}${AX[i]}` : ''; };
// Where an arrow points, in words: straight up or down as the part stands on the screen, else along an axis
const way = (v) => { const l = len(v); if (!l) return ''; const a = axisOf(v), i = v.reduce((m, x, k) => (Math.abs(x) > Math.abs(v[m]) ? k : m), 0), up = home().up.findIndex((x) => x); return !a ? `mostly ${v[i] < 0 ? '−' : '+'}${AX[i]}` : i === up ? `${v[i] < 0 ? 'down' : 'up'} (${a})` : `along ${a}`; };
const vec = (l) => { const v = l.vector ?? l.force; return Array.isArray(v) && len(v) ? v : Array.isArray(l.moment) && len(l.moment) ? l.moment : null; };
const temp = (t) => (Array.isArray(t) ? `${fmt(out(t[0]?.[1], '°C'))} to ${amount(t.at(-1)?.[1], '°C')}` : amount(t, '°C'));   // a number, or a table over time
// A body nobody has said the material of, or a row on the list that has no size or no faces yet. A result would leave it out, so nothing is solved before it is finished or gone (contract.py, unfinished: the same rule)
const SIZES = { force: ['vector'], distributed: ['vector'], bearing: ['force'], remote: ['force', 'moment'], joint: ['force', 'moment'], pressure: ['p_MPa'], centrifugal: ['omega_rad_s', 'rpm'], gravity: ['vector'], move: ['vector'], film: ['h_W_m2K'], heat_flux: ['q_W_m2'], heat_power: ['power_W'], base_accel: ['accel_g'] };
const blank = (v) => (Array.isArray(v) ? v.every((x) => !x) : !v), noSize = (l) => (l.type === 'pressure' && l.depth ? blank(l.depth.MPa_per_mm) : !!SIZES[l.type] && SIZES[l.type].every((k) => blank(l[k]))), twinOf = (l) => JSON.stringify(l.name ? [l.name] : [l.type, l.region, l.support]);
const inOther = (s, l) => (s?.steps || []).some((t) => (t.loads || []).some((x) => !x.suppressed && !noSize(x) && twinOf(x) === twinOf(l)));   // it has a size in another load case: a zero says it is not there in this one
const plain = ({ curve, phase_deg, ...l }) => JSON.stringify(l), NO_LOADS = ['modal', 'random', 'shock'];
export const idle = (s, l) => NO_LOADS.includes(s?.analysis) && !l.suppressed && !(s.preload?.loads || []).some((p) => plain(p) === plain(l));   // a load of the stress run that this run leaves out: only what is there first counts
const noFaces = (x, k) => !x.suppressed && !M.toEngine({ [k]: [x] })[k].length, found = new WeakMap(), NONE = [];
export const faceless = (s) => !!s && ((s.bcs || []).some((b) => noFaces(b, 'bcs')) || allLoads(s).some((l) => noFaces(l, 'loads')));
export const unmade = (s) => open(s)[0] || null;   // the first one: [the row, the sentence], or null
function open(s) {   // all of them: [the row, the sentence, what its button says]
  if (!s || s.analysis === 'frame') return NONE; if (found.has(s)) return found.get(s); const no = [], say = (id, t) => no.push([id, `${items(s).find((x) => x.id === id)?.name || 'A row'} has no ${t} yet.`, t === 'faces' ? 'Pick' : 'Type it']);
  if (!M.hasMaterial(s.material)) no.push(['material', 'Choose a material first.', 'Choose']); (s.mating_parts || []).forEach((m, i) => { if (!M.hasMaterial(m.material)) no.push([`geometry/mp/${i}`, `Choose a material for ${bodyTitle(m.name)} first.`, 'Choose']); });
  (s.bcs || []).forEach((b, i) => { if (b.suppressed) return; if (noFaces(b, 'bcs')) say(`bc/${i}`, 'faces'); else if (M.isSpring(b) && !(b.stiffness_N_per_mm || b.stiffness_N_per_mm3)) say(`bc/${i}`, 'stiffness'); });
  const load = (l, id, off) => { if (l.suppressed) return; if (noFaces(l, 'loads')) say(id, 'faces'); else if (!off && noSize(l)) say(id, 'size'); };
  if (s.steps) s.steps.forEach((t, j) => (t.loads || []).forEach((l, i) => load(l, `step/${j}/load/${i}`, inOther(s, l)))); else (s.loads || []).forEach((l, i) => load(l, `load/${i}`, NO_LOADS.includes(s.analysis)));
  if (s.preload?.loads?.some((l) => !l.suppressed && noSize(l))) no.push(['analysis', 'A load that is there first has no size yet. Type it in the stress run, then choose “Loaded first” again.', 'Open']);
  found.set(s, no); return no;
}
// what a load says in one short line
export function loadWords(l, s) {
  const k = loadKind(l), v = vec(l); if (noSize(l)) return inOther(s, l) ? 'none in this case' : 'no size yet'; if (k === 'pressure') return amount(l.p_MPa || 0, 'stress'); if (k === 'rotational') return `${fmt(l.rpm ?? (l.omega_rad_s || 0) * 30 / Math.PI)} rpm`;
  if (k === 'depth') return `${amount(l.depth.MPa_per_mm, 'perdepth')}${l.p_MPa ? ` + ${amount(l.p_MPa, 'stress')}` : ''}`; if (k === 'film') return `${amount(l.h_W_m2K, 'W/m²K')}, ${temp(l.sink_C)}`; if (k === 'flux' && l.type === 'heat_flux') return amount(l.q_W_m2, 'W/m²'); if (k === 'heatgen' || k === 'flux') return amount(l.power_W, 'W'); if (k === 'shake') return `${fmt(l.accel_g)} g ${axisOf(l.direction || [0, 0, 1])}`.trim();
  if (!v) return ''; if (k === 'gravity' || k === 'moved') return `${amount(len(v), k === 'moved' ? 'len' : 'accel')} ${axisOf(v)}`.trim(); return k === 'moment' ? `${amount(len(v), 'moment')} ${axisOf(v)}`.trim() : amount(len(v), 'force');
}
// The same in the list, with its direction as words, so that nobody has to open a row to see where it pushes
const loadLine = (l, s) => { const k = loadKind(l), v = vec(l), w = loadWords(l, s); if (noSize(l) || !v) return w; if (k === 'moment') return `${amount(len(v), 'moment')} about ${axisOf(v) || way(v)}`; return `${amount(len(v), k === 'gravity' ? 'accel' : k === 'moved' ? 'len' : 'force')} ${way(v)}`; };
// A frame's supports and loads sit on joints, not on faces
function onJoints(s) {
  const f = s.frame || {}, N = f.nodes || {}, name = (n) => `Joint ${n}`, L = (l, id, step) => ({ id, group: 'loads', kind: len(l.force || [0]) ? 'force' : 'moment', name: name(l.node), at: N[l.node], vec: len(l.force || [0]) ? l.force : null, words: loadWords({ type: 'remote', ...l }), value: loadLine({ type: 'remote', ...l }, s), faces: [], on: [], step, it: l });
  return [...(f.supports || []).map((b, i) => ({ id: `frame/support/${i}`, group: 'supports', kind: 'fixed', name: name(b.node), at: N[b.node], value: holds({ ...b, coupling: true }), faces: [], on: [], it: b })),
    ...(f.steps ? f.steps.flatMap((t, j) => (t.loads || []).map((l, i) => L(l, `frame/load/${j}/${i}`, t.name || `Load case ${j + 1}`))) : (f.loads || []).map((l, i) => L(l, `frame/load/0/${i}`)))];
}
// How much of a load goes straight into a support, as the result on screen has it: { pct, by }, or null. The engine names the faces by their region or by the place of the load in its list
export const heldPart = (i) => {
  if (i?.group !== 'loads') return null; const L = (S.sees === 'live' ? S.head?.held : S.sees === 'checked' ? S.b?.results?.loads : null) || [], n = i.id.split('/').at(-1), h = L.find((l) => l.held_pct && (l.step ?? '') === (i.step ?? '') && (typeof i.region === 'string' ? l.region === i.region : l.region?.match(/^LD\d+_(\d+)$/)?.[1] === n));
  return h ? { pct: Math.round(h.held_pct), by: (h.held_by || []).map(pretty).join(' and ') } : null;
};
const adrift = (name) => `Nothing holds ${name} yet. Join it to a part that is held, or add a support to it.`;
const CLOSE = 'A load must close it first: choose “Loaded first” under the analysis.';
// A STEP with several solids where nobody has said yet what they are, and no support reaches all of them: a check would stop at the loose ones (assembly.py, undecided)
export function undecided(s) {
  const c = S.b?.solids; if (!c?.several || !s || s.part_solid || s.shell || s.topology || ['thermal', 'frame'].includes(s.analysis)) return ''; const on = new Set(), rows = (s.bcs || []).filter((b) => !b.suppressed && b.dofs), say = `This file has ${c.count} solids and nothing joins them, so a load on one does not reach the others. Say first what they are.`; if (!rows.length) return s.analysis === 'modal' ? '' : say;
  for (const b of rows) { const F = facesOf(b.region, s); if (!F.length) return ''; F.forEach((f) => on.add(f)); }
  for (let n = -1; n !== on.size;) { n = on.size; for (const x of c.solids) if (x.faces.some((f) => on.has(f))) x.faces.forEach((f) => on.add(f)); }   // solids that share a face are one piece already
  return c.solids.some((x) => !x.faces.some((f) => on.has(f))) ? say : '';
}
const BARE = 'This file has only surfaces. Give it a thickness as a thin sheet, or join them into one solid in CAD.';   // as BARE in contract.py
// What a setup still lacks before it can be solved, all of it in the order it is asked for: { say: the sentence, short: the same beside its button, todo, button }
export const onlyBolts = (s) => !!s && !['modal', 'thermal', 'thermal_stress', 'random', 'shock', 'harmonic', 'frame'].includes(s.analysis) && !!s.connections?.some((c) => c.type === 'bolt' && !c.suppressed) && !allLoads(s).some((l) => !l.suppressed);   // a run of its own: how hard the tightened bolts press and bend the parts
export function lacking(s) {
  if (!s) { const c = S.b?.solids; if (c?.open) return [{ say: `This file has ${c.count} solids. Say first what they are.`, todo: 'askSolids', button: 'Say it' }]; s = { analysis: 'static', material: S.b?.brief_material && M.materialOf(S.b.brief_material) }; }
  if (s.analysis === 'frame') return []; if (S.b?.props?.solids === 0 && !s.shell) return [{ say: BARE, todo: 'addDef:shell', button: 'Make it a thin sheet' }]; const an = s.analysis ?? 'static', L = open(s).map(([id, t, button]) => ({ say: t, todo: `${button === 'Pick' ? 'repick' : 'jump'}:${id}${button === 'Pick' ? ':scope' : ''}`, button })), add = (say, todo, button, short) => L.push({ say, short, todo, button }), many = undecided(s);
  if (s === S.draft) for (const id of act.pointless()) add(`${items(s).find((x) => x.id === id)?.name}: say where the point is.`, `midPoint:${id}`, 'Use the middle of the faces');
  if (s === S.draft) for (const [id, key, where] of act.sideless()) add(`${items(s).find((x) => x.id === id)?.name}: click the faces ${where}.`, `repick:${id}:${key}`, 'Pick');
  if (many) return [{ say: many, todo: 'askSolids', button: 'Say it' }, ...L]; const no = M.lack(s), number = () => { if (no) add(no[1], `jump:${no[0]}`, 'Open'); };
  // Steady heat needs one place whose temperature is given: a heat flow alone would warm the part without end
  // Over time a flow alone is enough. With nothing at all the part only stays as warm as it starts
  const heat = () => { const flows = allLoads(s).some((l) => ['heat_flux', 'heat_power'].includes(l.type) && !l.suppressed), { initial_C: from = 20, reference_C: free = 20 } = s.thermal || {}; if (s.bcs?.some((b) => b.temperature_C != null && !b.suppressed) || allLoads(s).some((l) => l.type === 'film' && !l.suppressed) || (s.time && (flows || (an === 'thermal_stress' && from !== free)))) return; const say = flows ? 'Nothing sets a temperature yet.' : 'Nothing heats or cools it yet.'; add(`${say} ${flows ? 'Add a fixed temperature, or air that cools it.' : 'Add a temperature or a heat flow.'}`, 'insert:heat', 'Add a temperature', say); };
  if (an === 'thermal') { heat(); number(); return L; }
  if (!s.bcs?.some((b) => !b.suppressed && (an !== 'thermal_stress' || b.dofs)) && !(an === 'modal' && s.modes >= 7)) add(an === 'modal' ? 'Nothing holds it yet. Add a support, or ask for 7 frequencies or more to see how it rings when free.' : 'Nothing holds it yet. Add a support.', 'insert:fixed', 'Add a support', an === 'modal' ? 'Nothing holds it yet. Free, it needs 7 frequencies or more.' : 'Nothing holds it yet.');
  for (const free of s.mating_parts?.length ? M.loose(s) : []) add(adrift(free === 'PART' ? 'the first part' : bodyTitle(free)), 'insert:bonded', 'Join it');
  if (an === 'thermal_stress') heat(); number(); if (!s.preload && M.closes(s, an)) add(CLOSE, 'jump:analysis', 'Open'); if (s.preload && !['harmonic', 'buckle'].includes(an) || ['modal', 'thermal_stress', 'random', 'shock'].includes(an) || !['harmonic', 'transient', 'buckle'].includes(an) && s.connections?.some((c) => c.type === 'bolt' && !c.suppressed)) return L;
  if (!allLoads(s).some((l) => !l.suppressed)) add('Nothing loads it yet. Add a load.', 'insert:force', 'Add a force', 'Nothing loads it yet.'); return L;
}
// The first of them in one sentence; '' when nothing
export const missing = (s) => (s ? lacking(s)[0]?.say || '' : 'Nothing holds or loads it yet. Add a support and a load.');
// A round face: radially, round its axis, along its axis (1, 2, 3)
const round = (d) => { const [r, t, a] = [1, 2, 3].map((x) => d.includes(x)); return r && t && a ? 'fixed all round' : r && a ? 'hinge: turns only' : r && t ? 'slides, cannot turn' : r ? 'hinge: turns, slides along' : t && a ? 'cannot turn or slide' : t ? 'cannot turn' : a ? 'cannot slide' : 'nothing'; };
export const holds = (b) => { if (b.balance) return 'carries nothing'; const hot = b.temperature_C != null ? temp(b.temperature_C) : ''; if (hot && !b.dofs?.length) return hot; if (M.isSpring(b)) return `${b.stiffness_N_per_mm != null ? amount(b.stiffness_N_per_mm, 'stiff') : amount(b.stiffness_N_per_mm3, 'stiffA')}${b.dofs?.length < 3 ? ` ${b.dofs.map((x) => AX[x - 1]).join(' ')}` : ''}${hot && `, ${hot}`}`; const d = (b.dofs || []).filter((x) => x < 4), r = (b.dofs || []).filter((x) => x > 3), moved = Object.values(b.disp || b.values || {}).some((x) => x); const t = b.cyl ? round(d) : d.length === 3 && r.length === (b.coupling ? 3 : 0) ? 'fixed' : d.length === 3 && b.coupling ? (r.length ? `turns about ${[4, 5, 6].filter((x) => !r.includes(x)).map((x) => AX[x - 4]).join(' and ')}` : 'turns freely') : d.length ? `held in ${d.map((x) => AX[x - 1]).join(' ')}` : r.length ? 'no turning' : 'nothing'; return `${t}${moved ? ', moved' : ''}${hot && `, ${hot}`}`; };
const row = (id, group, kind, it, region, value) => {
  const name = it.name && !auto(it.name) ? pretty(it.name) : typeof region === 'string' && !auto(region) ? `${pretty(region)}${WORD[kind] ? ` ${WORD[kind]}` : ''}` : LABEL[kind] || pretty(kind);
  return { id, group, kind, name, value, region, faces: region ? facesOf(region) : [], on: region ? sidesOf(region) : [], area: region ? areaOf(region) : null, body: region ? bodyOfRegion(region) : undefined, off: !!it.suppressed, it };
};
// Where the highest stress sits when it is a place at which it keeps growing with a finer mesh: 'a support', 'a joint', 'a point load' or 'a sharp corner'; '' anywhere else
let spot = {};
export function peakPlace() {
  const { max: top, body } = numbers(true), s = setup(); if (!S.M || top == null) return ''; if (spot.M === S.M && spot.rev === S.M.rev && spot.s === s && spot.top === top) return spot.is; const p = peak(S.M, 'stress', top * 1.0005, body); spot = { M: S.M, rev: S.M.rev, s, top, is: '' }; if (!p) return '';
  const b = p[4], at = (i) => [b.pos[3 * i], b.pos[3 * i + 1], b.pos[3 * i + 2]], far = (q) => Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]), eps = 1e-6 * span(), mine = []; let h = 0;
  for (let t = 0; t < b.faceOf.length; t++) { const T = [0, 1, 2].map((k) => at(b.index[3 * t + k])), D = T.map(far); if (Math.min(...D) > eps) continue; h = Math.max(h, ...D); const [u, v] = [1, 2].map((k) => T[k].map((x, i) => x - T[0][i])), n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], l = len(n) || 1; mine.push({ face: b.faceOf[t], n: n.map((x) => x / l), c: [0, 1, 2].map((i) => (T[0][i] + T[1][i] + T[2][i]) / 3 - p[i]) }); }
  const near = new Set(b.faceOf.filter((f, t) => [0, 1, 2].some((k) => far(at(b.index[3 * t + k])) <= 2 * h + eps))), on = (faces, body) => (body || mainBody()) === b.id && (faces || []).some((f) => near.has(f)), all = items(s).filter((i) => !i.off);   // two triangles of the drawing are one element
  return (spot.is = all.some((i) => i.group === 'supports' && i.on.some((o) => on(o.faces, o.body))) ? 'a support' : all.some((i) => i.group === 'connections' && (on(i.faces, i.body) || on(i.faces2, i.body2))) ? 'a joint' : all.some((i) => i.group === 'loads' && i.at && !i.whole && far(i.at) <= 2 * h) ? 'a point load'
    : mine.some((x) => mine.some((y) => x.face !== y.face && x.n.reduce((q, a, i) => q + a * y.c[i], 0) > 0.4 * len(y.c))) ? 'a sharp corner' : '');   // a neighbour that rises out of the plane of a face: an inside corner without a radius
}
// Rows nobody named that are called the same say where they lie: Fixed support left. No comma: the engine refuses one in a name. By the direction their middles are farthest apart in; more than two, or two at one place, are counted
function apart(L) {
  const by = new Map(); for (const x of L) if (!x.whole && auto(x.it.name)) { const k = `${x.group}|${x.step || ''}|${x.name}`; by.set(k, [...(by.get(k) || []), x]); }
  for (const g of by.values()) {
    if (g.length < 2) continue; const M0 = g.map((x) => (S.M && x.faces.length ? faceOf(x.faces, x.body)?.mid : null)), up = home().up.findIndex((v) => v), way = up === 2 ? [PLACES[0], PLACES[1], PLACES[2]] : [PLACES[0], PLACES[2], [...PLACES[1]].reverse()];
    const gap = g.length === 2 && M0.every(Boolean) ? M0[1].map((v, i) => v - M0[0][i]) : [0, 0, 0], a = gap.reduce((m, v, i) => (Math.abs(v) > Math.abs(gap[m]) * 1.01 ? i : m), 0), far = Math.abs(gap[a]) > 0.02 * span() && span() > 0;
    g.forEach((x, i) => { x.name += ` ${far ? way[a][+((gap[a] > 0) === (i === 1))] : `no. ${i + 1}`}`; });
  }
  return L;
}
// The same names written into the setup, so that the report, the results and the AI use them. Only where nothing else in the setup calls the support by its old name
export function nameTwins(s, was) {
  if (!S.M || !s?.bcs || JSON.stringify(s.bcs) === JSON.stringify(was?.bcs)) return s; let next = s; const taken = new Set(s.bcs.map((b) => b.name)), all = JSON.stringify(s);
  for (const x of items(s)) {
    if (!/^bc\/\d+$/.test(x.id) || !auto(x.it.name) || x.it.name === x.name || !APART.test(x.name) || taken.has(x.name) || (x.it.name && all.split(JSON.stringify(x.it.name)).length > 2)) continue;
    if (next === s) next = structuredClone(s); next.bcs[+x.id.slice(3)].name = x.name; taken.add(x.name);
  }
  return next;
}
const turning = () => (S.live?.kind === 'moment' ? S.live.id : null);   // a moment being added has no size yet, and without one the setup cannot tell it from a remote force
const seen = new WeakMap();
export function items(s) {
  if (!s) return []; const c = seen.get(s); if (c && c.rev === S.M?.rev && c.moved === areasMoved() && c.units === system() && c.turn === turning()) return c.list; const out = s.analysis === 'frame' ? onJoints(s) : [];
  (s.bcs || []).forEach((b, i) => out.push(row(`bc/${i}`, 'supports', bcKind(b), b, b.region, holds(b))));
  const middle = () => { const b = S.M && box(); return b && b.lo.map((x, i) => (x + b.hi[i]) / 2); };   // what acts on the whole part is drawn at its middle
  const load = (l, id, step) => { const k = id === turning() ? 'moment' : loadKind(l), w = loadWords(l, s), whole = ['gravity', 'shake'].includes(k); out.push({ ...row(id, 'loads', k, l, k === 'moved' ? M.movedRow(s, l)?.region : l.region, w), ...(k === 'moved' ? { name: LABEL.moved } : {}), ...(whole ? { whole, at: middle() } : {}), step, words: w, vec: k === 'moment' || k === 'pressure' || k === 'depth' ? null : k === 'shake' ? l.direction || [0, 0, 1] : vec(l), num: l.p_MPa ?? null, value: loadLine(l, s) }); };
  if (s.steps) s.steps.forEach((st, j) => (st.loads || []).forEach((l, i) => load(l, `step/${j}/load/${i}`, st.name || `Load case ${j + 1}`))); else (s.loads || []).forEach((l, i) => load(l, `load/${i}`));
  (s.connections || []).forEach((x, i) => { const a = x.a ?? x.head, b = x.b ?? x.thread; out.push({ ...row(`conn/${i}`, 'connections', x.type || 'bonded', x, a, x.type === 'contact' ? (x.friction ? `μ ${x.friction}` : 'slides') : x.preload_N ? amount(x.preload_N, 'force') : ''), faces2: b ? facesOf(b) : [], body2: b ? bodyOfRegion(b) : undefined, ...((n) => n && { name: n })(jointName(x.name, s)) }); });
  seen.set(s, { rev: S.M?.rev, moved: areasMoved(), units: system(), turn: turning(), list: apart(out) }); return out;
}
