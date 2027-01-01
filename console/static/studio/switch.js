// One part, many analyses. Each analysis reads its own share of what the user set up: a shape cannot turn on a pin in a frequency run, heat needs no force.
// `all` keeps everything the user made, in the form it was made. A setup for an analysis is a view of it (show), and what was edited in that view goes back into it (take).
// So going to another analysis and back gives the same setup again, and with it the same stress. No page and no server in here: node can run it.
import * as M from './model.js';
import { closes, of, TIMED } from './runs.js';
export { of } from './runs.js';

const eq = (a, b) => { if (a === b) return true; if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false; const x = Object.keys(a).filter((k) => a[k] !== undefined), y = Object.keys(b).filter((k) => b[k] !== undefined); return Array.isArray(a) === Array.isArray(b) && x.length === y.length && x.every((k) => eq(a[k], b[k])); };
const copy = (x) => (x === undefined ? x : structuredClone(x));
export const OWN = ['criteria', 'convergence', 'probes', 'checks', 'fatigue', 'fdm', 'combinations', 'modes', 'buckle', 'time', 'thermal', 'damping', 'harmonic', 'random', 'shock', 'nonlinear', 'preload'];   // what belongs to one analysis and is never read by another
export const PRE = new Set(['force', 'distributed', 'pressure', 'bearing', 'remote', 'joint', 'centrifugal', 'gravity', 'move']);   // the loads that can be there before it starts to shake
const HOLD = ['dofs', 'cyl', 'coupling', 'at'];   // how a support holds: these belong together
const SOLO = ['topology', 'optimize'], PLAIN = new Set(['static', 'modal', 'buckle']);   // only the plain analyses go together with these
// which loads each analysis reads
const PUSH = ['force', 'distributed', 'pressure', 'bearing', 'remote'], MECH = [...PUSH, 'centrifugal', 'gravity'], HEAT = ['film', 'heat_flux', 'heat_power'];
const READS = { static: [...MECH, 'move', 'joint'], nonlinear: [...MECH, 'move', 'joint'], modal: ['force', 'distributed', 'pressure', 'bearing', 'gravity'], buckle: MECH, thermal: HEAT, thermal_stress: [...MECH, 'move', ...HEAT], harmonic: [...PUSH, 'base_accel'], random: [], shock: [], transient: [...MECH, 'base_accel'] };
export const reads = (id, type) => !READS[id] || READS[id].includes(type) || !Object.values(READS).flat().includes(type);

// ---------------------------------------------------------------- one row as an analysis reads it. geo(region): what is known of its faces
const NOTURN = new Set(['modal', 'buckle']);   // solved without a support that turns about a point
function support(b, id, s, geo) {
  if (!b.coupling || !NOTURN.has(id) || s.preload) return [b]; const { coupling, at, ...rest } = b, g = geo(b.region) || {}, name = g.name || b.name || 'A support', turns = [4, 5, 6].filter((d) => !b.dofs.includes(d)), moves = b.dofs.filter((d) => d < 4), back = ' It turns again in the other analyses.';
  if (moves.length === 3 && g.axis && g.mid && !g.flat && turns.length === 1 && turns[0] === 4 + 'xyz'.indexOf(g.axis)) return [{ ...rest, dofs: [1, 3], cyl: { axis: g.axis, center: (at || g.mid).map((x) => +(+x).toFixed(3)) } }, `${name} still turns on its pin; the hole now stays round.`];
  if (!moves.length) return [{ ...b, suppressed: true }, `${name} only stopped turning, which this analysis cannot do. It is off here.`];
  return [{ ...rest, dofs: moves }, `${name} now holds every point of its faces${turns.length ? `, so it no longer turns.${back}` : '.'}`];
}
// a support says how it holds, how hot it is, or both. null: this analysis has no use for it
function holdOf(b, id) { if (id === 'thermal') { if (b.temperature_C == null) return null; const { region, name, temperature_C, suppressed } = b; return { ...(name != null ? { name } : {}), region, temperature_C, ...(suppressed ? { suppressed } : {}) }; } if (id === 'thermal_stress' || b.temperature_C == null) return b; if (!b.dofs?.length && !b.cyl) return null; const { temperature_C, ...rest } = b; return rest; }
function loadOf(l, id) { if (!reads(id, l.type)) return null; if ((l.curve == null || TIMED.has(id)) && (l.phase_deg == null || id === 'harmonic')) return l; const v = { ...l }; if (!TIMED.has(id)) delete v.curve; if (id !== 'harmonic') delete v.phase_deg; return v; }
export const steps = (id) => id === 'static' || id === 'nonlinear';   // the analyses that take load cases

// ---------------------------------------------------------------- all -> the setup of one analysis
// without geo: the rows as they were last shown, not as today's shape would give them
const rowsOf = (all, id, s, geo, told) => all.bcs.map((r) => { let v = geo ? null : r.as?.[id]; if (!v) { const b = holdOf(r.row, id); if (!b) return null; const [p, t] = support(b, id, s, geo || (() => null)); v = p; if (p !== b) (r.as ??= {})[id] = copy(p); else if (r.as) delete r.as[id]; if (t) told?.push(t); } return v; });
const inView = (l, id) => (l.step == null || steps(id) || l.step === 0) && !!loadOf(l.row, id);
const NONE = { modal: 'Natural frequencies need', thermal: 'Heat flow needs', random: 'Random shaking needs', shock: 'A shock needs' };
const ONE = { buckle: 'Buckling', thermal_stress: 'Thermal stress', harmonic: 'Steady shaking', transient: 'A load over time' };
export function show(all, base, id, o = {}) {   // base: the setup on screen, for what every analysis shares (material, mesh, faces, parts, joints)
  const s = copy(base), told = [], own = all.own[id]; for (const k of OWN) delete s[k]; delete s.loads; delete s.steps; s.analysis = id === 'nonlinear' ? 'static' : id; if (PLAIN.has(id)) Object.assign(s, copy(all.solo)); else for (const k of SOLO) delete s[k];
  Object.assign(s, copy(own || first(id, all, o, told))); if (!s.preload && closes(s, id)) { const L = id === 'transient' ? [] : (all.loads || []).filter((l) => PRE.has(l.row.type) && !l.row.suppressed && !(l.step > 0)).map((l) => { const { curve, phase_deg, ...r } = l.row; return copy(r); }), bolt = s.connections.some((c) => c.type === 'bolt' && !c.suppressed); if (L.length || bolt) { s.preload = { loads: L }; told.push(id === 'transient' ? 'The bolts are tightened before the motion starts.' : `${L.length ? 'The static loads press the parts together first' : 'The bolts are tightened first'}, then the shaking starts. Change it on the analysis card.`); } } s.bcs = copy(rowsOf(all, id, s, o.geo || (() => null), told).filter(Boolean));
  const L = all.loads.filter((l) => inView(l, id)), pick = (n) => L.filter((l) => l.step === n).map((l) => copy(loadOf(l.row, id)));
  if (all.steps && steps(id)) { s.steps = all.steps.map((t, i) => ({ ...copy(t), loads: pick(i) })); if (pick(null).length) s.loads = pick(null); }
  else { s.loads = L.map((l) => copy(loadOf(l.row, id))); if (all.steps?.length > 1 && ONE[id]) told.push(`${ONE[id]} takes one load case. This is ${all.steps[0].name}. The others come back with static stress.`); else if (all.steps?.length > 1 && NONE[id]) told.push(`${NONE[id]} no load cases. Your ${all.steps.length} are kept for static stress.`); }
  const text = JSON.stringify([s.bcs, s.loads, s.steps, s.criteria, s.probes]); for (const [n, r] of Object.entries(all.regions || {})) if (!(n in (s.regions || {})) && text.includes(JSON.stringify(n))) (s.regions ??= {})[n] = copy(r);
  if (id === 'static' || !PLAIN.has(id)) told.push(...M.fitMat(s, o.need));
  return { setup: M.normalize(s), told };
}
function first(id, all, o, told) {   // the settings of an analysis the part had none for yet
  const tol_pct = all.own.static?.convergence?.tol_pct ?? 2;
  if (id === 'modal') return { modes: 6, probes: {}, convergence: { probes: ['f1'], tol_pct } };
  if (id === 'buckle') { told.push('It must hold 3 times the load before it buckles (assumed). Change it under Pass when.'); return { buckle: 1, probes: {}, criteria: { buckle_required: 3 }, convergence: { probes: ['bf1'], tol_pct } }; }
  if (id === 'thermal') return { probes: { T_max: HOT }, convergence: { probes: ['T_max'], tol_pct } };
  const d = M.normalize({ analysis: 'static', material: o.material }), st = all.own.static, need = st?.criteria?.sf_required ?? o.need ?? M.SF_DEFAULT, sf = d.criteria || M.judged({ analysis: id, material: o.material, shell: o.shell }) ? { criteria: { stress_probe: 'vm_max', sf_required: need } } : {}, like = { probes: d.probes, ...sf, convergence: { ...d.convergence, tol_pct } };
  if (id === 'nonlinear') return M.bendOwn({ ...(st ? copy({ probes: st.probes, criteria: st.criteria, convergence: st.convergence }) : like) }, { plasticity: !o.material?.hyperelastic && !o.material?.orthotropic && !o.material?.brittle, large_deflection: !!(o.material?.hyperelastic || o.material?.orthotropic || o.material?.brittle) });
  if (id === 'thermal_stress') return { ...like, probes: { ...like.probes, T_max: HOT }, thermal: { initial_C: 20, reference_C: 20 } };
  const damping = o.material?.damping_ratio > 0 ? {} : { damping: { ratio: 0.02 } };
  if (id === 'harmonic') return { ...like, modes: 12, ...damping, harmonic: { f_min_Hz: 20, f_max_Hz: 2000, points: 50 } };
  if (id === 'random') { if (like.criteria) like.criteria.sigma = 3; return { ...like, modes: 12, ...damping, random: { direction: [0, 0, 1], psd_g2_Hz: [[20, 0.01], [80, 0.04], [350, 0.04], [2000, 0.007]] } }; }
  if (id === 'shock') return { ...like, modes: 12, ...damping, shock: { direction: [0, 0, 1], spectrum_g: [[10, 5], [100, 50], [2000, 50]], combine: 'srss' } };
  if (id === 'transient') return { ...like, time: { end_s: 0.1, dt_s: 0.001 } };
  return { probes: d.probes, ...(d.criteria ? { criteria: { ...d.criteria, sf_required: o.need ?? M.SF_DEFAULT } } : {}), convergence: { ...d.convergence, tol_pct: 2 } };
}
const HOT = { region: 'ALL', field: 'T', comp: 'T', reduce: 'max' };

// ---------------------------------------------------------------- the setup on screen -> all. was: what was kept at the last switch
function match(shown, now) {   // shown[i] is now[at[i]]: the same row, else the same name, the same faces, the same place in a list nobody added to
  const at = shown.map(() => -1), used = new Set(), go = (f) => shown.forEach((p, i) => { if (at[i] >= 0) return; const j = now.findIndex((c, k) => !used.has(k) && f(p, c, i, k)); if (j >= 0) { at[i] = j; used.add(j); } }), kind = (p, c) => p.type === c.type;
  go(eq); go((p, c) => p.name && p.name === c.name && kind(p, c)); go((p, c) => p.region != null && eq(p.region, c.region) && kind(p, c)); if (shown.length === now.length) go((p, c, i, k) => i === k && kind(p, c)); return { at, used };
}
function edited(row, shown, now) {   // the row as made, with what was changed on it since
  const out = copy(row), turned = !HOLD.every((k) => eq(row[k], shown[k])), same = eq(shown.dofs, now.dofs) && !!shown.coupling === !!now.coupling && shown.cyl?.axis === now.cyl?.axis;
  for (const k of new Set([...Object.keys(shown), ...Object.keys(now)])) { if (eq(shown[k], now[k]) || (turned && HOLD.includes(k))) continue; if (now[k] === undefined) delete out[k]; else out[k] = copy(now[k]); }
  if (turned && !same) for (const k of HOLD) if (now[k] === undefined) delete out[k]; else out[k] = copy(now[k]);   // another way to hold was chosen: that one counts everywhere
  return out;
}
// a load keeps what the analysis on screen does not read, such as its course over time
function mixed(row, shown, now) { const out = copy(row); for (const k of new Set([...Object.keys(shown), ...Object.keys(now)])) if (!eq(shown[k], now[k])) if (now[k] === undefined) delete out[k]; else out[k] = copy(now[k]); return out; }
const rest = (row, id) => (id === 'thermal' ? row.dofs?.length || row.cyl : row.temperature_C != null && id !== 'thermal_stress') ? (id === 'thermal' ? (({ temperature_C, ...r }) => r)(row) : holdOf(row, 'thermal')) : null;   // a support taken away here: what it still does in the other analyses
export function take(s, was) {
  const id = of(s), own = { ...(was?.own || {}) }; own[id] = {}; for (const k of OWN) if (s[k] !== undefined) own[id][k] = copy(s[k]);
  const now = [...(s.loads || []).map((row) => ({ row, step: null })), ...(s.steps || []).flatMap((t, i) => (t.loads || []).map((row) => ({ row, step: i })))], cases = s.steps?.map(({ loads, ...t }) => copy(t)), solo = PLAIN.has(id) ? Object.fromEntries(SOLO.filter((k) => s[k] !== undefined).map((k) => [k, copy(s[k])])) : was?.solo, tail = solo && Object.keys(solo).length ? { solo } : {};
  if (!was) return { bcs: (s.bcs || []).map((row) => ({ row: copy(row) })), loads: copy(now), ...(cases ? { steps: cases } : {}), own, ...tail, regions: copy(s.regions) };
  const seen = rowsOf(was, id, s, null), shown = seen.filter(Boolean), B = match(shown, s.bcs || []), fresh = (list, used) => list.filter((_, i) => !used.has(i));
  const bcs = was.bcs.flatMap((r, n) => { if (!seen[n]) return [r]; const i = shown.indexOf(seen[n]); if (B.at[i] < 0) { const left = rest(r.row, id); return left ? [{ row: copy(left) }] : []; } const c = s.bcs[B.at[i]], row = edited(r.row, seen[n], c); return [eq(row, r.row) ? r : { row }]; }).concat(fresh(s.bcs || [], B.used).map((row) => ({ row: copy(row) })));
  const mine = was.loads.filter((l) => inView(l, id)), as = mine.map((l) => loadOf(l.row, id)), L = match(as, now.map((l) => l.row)), here = steps(id);   // here: the load cases themselves are on screen
  const loads = was.loads.flatMap((l) => { const i = mine.indexOf(l); if (i < 0) return [l]; if (L.at[i] < 0) return []; const n = now[L.at[i]]; return [{ row: mixed(l.row, as[i], n.row), step: here ? n.step : l.step }]; }).concat(fresh(now, L.used).map((n) => ({ row: copy(n.row), step: here ? n.step : was.steps ? 0 : null })));
  const all = { bcs, loads, own, ...tail, regions: { ...was.regions, ...copy(s.regions) } }, keep = here ? cases : was.steps; if (keep) all.steps = keep; return all;
}
// the setup s for another analysis. Returns it, what to keep for the way back and what the user must know, in sentences
export function change(s, id, was, o = {}) {
  const all = take(s, was), alone = id === 'static' && !all.own.static && !['static', 'nonlinear'].includes(of(s)), r = show(all, s, id, { ...o, material: s.material, shell: s.shell });
  return { setup: r.setup, all, told: alone ? [...r.told, 'This part was only set up for another analysis. Look at its supports before you trust a stress.'] : r.told };
}
