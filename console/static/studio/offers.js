// What can be added to the setup now, or asked of it. The engine knows; it is asked with a finished example of every choice, so what it refuses is a real clash and not a number still to type.
// No page and no server in here: node can run it. setup.js asks the questions.
import * as M from './model.js';
import { change } from './switch.js';
import { HEATED, SHAKEN, of } from './runs.js';

const copy = (x) => structuredClone(x), HOT = ['film', 'flux', 'heatgen'], PUSH = ['force', 'pressure', 'bearing', 'moment', 'remote_force', 'gravity', 'rotational', 'depth', 'moved'], HOLD = ['fixed', 'displacement', 'cylindrical', 'remote_disp', 'spring'], JOIN = ['bonded', 'contact', 'bolt', 'pin'];
// The rows a menu shows for an analysis: what belongs to another field, such as heat in a stress run, is left out; what clashes stays, grey, with the reason
export function menu(s, group) {
  const id = of(s ?? {}), heat = HEATED.has(id);
  if (group === 'support') return [...(id === 'thermal' ? [] : HOLD), ...(heat ? ['heat'] : [])];
  if (group === 'load') return id === 'random' || id === 'shock' ? [] : [...(id === 'thermal' ? [] : PUSH), ...(heat ? HOT : []), ...(id === 'harmonic' || id === 'transient' ? ['shake'] : []), ...(id === 'static' || id === 'nonlinear' ? ['step'] : [])];
  return JOIN;
}
const FULL = {   // a number for each kind that starts without one
  force: (l) => { l.vector = [0, 0, -100]; delete l.force; }, bearing: (l) => { l['vector' in l ? 'vector' : 'force'] = [0, 0, -100]; }, remote_force: (l) => { l.force = [0, 0, -100]; }, moment: (l) => { l.moment = [0, 0, 1000]; }, pressure: (l) => { l.p_MPa = 1; }, rotational: (l) => { delete l.omega_rad_s; l.rpm = 100; }, flux: (l) => { l.power_W = 1; }, heatgen: (l) => { l.power_W = 1; }, shake: (l) => { l.accel_g = 1; }, spring: (b) => { b.stiffness_N_per_mm = 1000; },
  moved: (l, s) => { const b = M.movedRow(s, l), d = b?.dofs?.find((x) => x < 4) || 3; l.vector = [0, 0, 0]; l.vector[d - 1] = 0.1; }, displacement: (b) => { b.dofs = [1]; }, bolt: (c) => { c.preload_N = 1000; c.d_mm ??= 6; }, pin: (c) => { c.d_mm ??= 6; },
};
// Faces for the example: the part's own ids, which need not start at 1, those the setup does not use yet first
function free(s, ids) {
  const used = new Set(), look = (x) => { if (Array.isArray(x)) x.forEach(look); else if (x && typeof x === 'object') for (const [k, v] of Object.entries(x)) if (k === 'faces' && Array.isArray(v)) v.forEach((f) => used.add(f)); else look(v); }; look(s);
  const all = [...new Set(ids?.length ? ids : [1, 2])], f = [...all.filter((x) => !used.has(x)), ...all.filter((x) => used.has(x))]; return [f[0], f[1] ?? f[0]];
}
export function withRow(s0, kind, ids) {   // the setup with a finished row of this kind
  const s = copy(s0); if (kind === 'step') { const n = s.steps?.length || 1; if (!s.steps) { s.steps = [{ name: 'A', loads: s.loads || [] }]; s.loads = []; } s.steps.push({ name: `B${n}`, loads: copy(s.steps[0].loads || []) }); return s; }
  const F = free(s, ids), r = M.insert(s, kind, { faces: [F[0]], nodeId: null }), it = M.getItem(r.setup, r.nodeId); if (!it) return null;
  if (JOIN.includes(kind)) for (const [i, k] of (kind === 'bolt' ? ['head', 'thread'] : ['a', 'b']).entries()) it[k] = { faces: [F[i]] }; else if (it.region === null) it.region = { faces: [F[0]] };
  FULL[kind]?.(it, r.setup); return r.setup;
}
export const ANS = ['static', 'buckle', 'nonlinear', 'modal', 'harmonic', 'random', 'shock', 'thermal', 'thermal_stress', 'transient'];
function whole(s, ids) {   // the least every analysis needs, where the setup has not got it yet
  const id = of(s), add = (kind) => { const r = withRow(s, kind, ids); if (r) s = r; };
  if (id === 'thermal') { if (!s.bcs?.some((b) => b.temperature_C != null)) add('heat'); } else if (!s.bcs?.some((b) => b.dofs?.length && !b.suppressed)) add('fixed');
  if (!['thermal', 'modal', 'random', 'shock'].includes(id) && (!s.preload || id === 'harmonic' || id === 'buckle') && !s.loads?.length && !s.steps?.some((t) => t.loads?.length)) add('force');
  if (!M.hasMaterial(s.material)) s.material = { ...M.MATERIALS.structural_steel }; for (const p of s.mating_parts || []) if (!M.hasMaterial(p.material)) p.material = { ...M.MATERIALS.structural_steel };   // the user has still to choose it
  for (const m of [s.material, ...(s.mating_parts || []).map((p) => p.material)]) if (m) for (const [k, v] of Object.entries({ conductivity_W_mK: 50, expansion_per_K: 1e-5, specific_heat_J_kgK: 500, density_t_mm3: 7.8e-9 })) if (m[k] == null && !(m.orthotropic && k in m.orthotropic) && !m.by_temperature?.some((r) => r[k] != null) && (k === 'density_t_mm3' || HEATED.has(id))) m[k] = v;   // a number still to type is no clash
  if (id === 'thermal_stress' && !s.bcs?.some((b) => b.temperature_C != null)) add('heat');
  if (SHAKEN.has(id) && !(s.damping?.ratio > 0) && s.material?.damping_ratio == null) s.damping = { ...s.damping, ratio: 0.02 }; return s;
}
// [[key, setup]]: the first is what everything else is compared with
function questions(what, s0, o = {}) {
  const s = whole(copy(s0), o.faces);
  if (what === 'picker') return [['', s], ...ANS.filter((id) => id !== of(s0)).map((id) => [id, whole(change(copy(s0), id, copy(o.kept ?? null), { geo: o.geo || (() => null), need: o.need }).setup, o.faces)])];
  return [['', s], ...menu(s0, what).map((k) => [k, withRow(s, k, o.faces)])].filter(([k, x]) => !k || x);
}
// What the engine says about each choice that it does not say about the setup as it is. ask(setup) -> its list of errors
// An answer about the example itself, its face or a number still to type, is no clash: the choice stays open
const EXAMPLE = /^a selected region:|unknown face id|: face \d+ is not on |^no face selected|^The two faces of .* apart\. | does nothing to the part: |straight into the support, so only the rest | would stand askew: | could sit in \d+ holes /;
export async function clashes(what, s, o, ask, words = (t) => t) {
  const Q = questions(what, s, o), was = new Set(await ask(M.toEngine(Q[0][1]))), out = {};
  for (const [k, x] of Q.slice(1)) { const bad = (await ask(M.toEngine(x))).filter((e) => !was.has(e)), no = bad.find((e) => !EXAMPLE.test(e)); if (no) out[k] = words(no); else if (bad.length) console.warn(`${what} ${k}: the example was refused, the choice stays open.`, bad); }
  return out;
}
