// What each analysis beyond the plain stress run asks for: its own numbers, what it is judged by, and what a material, a load or a support says only there.
// model.js puts these rows on the cards and writes them back. No page and no server in here: node can run it.
import * as F from '../fea-model.js';
import { warmRows, setWarm, warmKeys, wrongWarm } from './warm.js'; import { out, unit, fig3 } from './units.js';

const copy = (x) => structuredClone(x), len = (v) => Math.hypot(...(v || [0]));
export const R = (key, label, type, value, x = {}) => ({ key, label, type, value, ...x }), G = (title, rows) => ({ title, rows }), O = (a) => a.map(([value, label]) => ({ value, label }));
// The page counts a static run beyond yield, or one that bends far, as an analysis of its own; the setup says it with its nonlinear block
const bends = (s) => (s?.analysis ?? 'static') === 'static' && !!(s?.nonlinear?.plasticity || s?.nonlinear?.large_deflection);
export const of = (s) => (bends(s) ? 'nonlinear' : s?.analysis ?? 'static');
export const TIMED = new Set(['thermal', 'thermal_stress', 'transient']), SHAKEN = new Set(['harmonic', 'random', 'shock']), HEATED = new Set(['thermal', 'thermal_stress']);
const YIELDS = new Set(['static', 'nonlinear', 'thermal_stress', 'transient']);   // can go beyond yield
const HOLDS = (s) => !['thermal', 'modal', 'buckle'].includes(s.analysis);   // has a stress to judge

// ---------------------------------------------------------------- the material
export const listed = (m) => F.presets().find((p) => m?.name && [p.name, p.label, p.key, p.lib].includes(m.name));
export const lib = (m, k) => m?.[k] ?? listed(m)?.[k] ?? null;   // its own number, or that of the list: the engine fills in the same ones
export const yieldOf = (m) => m?.yield_MPa ?? listed(m)?.yield_MPa;
const elastic = (m) => !!(m?.hyperelastic || m?.orthotropic || m?.brittle);   // never yields
const PLY = [['1_tension', 'Pulled, 1'], ['1_compression', 'Pushed, 1'], ['2_tension', 'Pulled, 2'], ['2_compression', 'Pushed, 2'], ['12_shear', 'Sheared, 12']], THICK = [['3_tension', 'Pulled, 3'], ['3_compression', 'Pushed, 3'], ['13_shear', 'Sheared, 13'], ['23_shear', 'Sheared, 23']];
const plyRows = (s) => (s.shell ? PLY : [...PLY, ...THICK]);   // a sheet is judged in its plane
export const unsaid = (s) => plyRows(s).filter(([k]) => !(lib(s.material, 'strength_MPa')?.[k] > 0)).map(([, t]) => t);   // the strengths a layered material still needs
export const judged = (s) => { const m = s.material || {}; if (m.orthotropic) return !SHAKEN.has(s.analysis) && !s.nonlinear?.large_deflection && !unsaid(s).length; return !m.hyperelastic && (m.brittle ? !SHAKEN.has(s.analysis) : m.yield_MPa > 0 || !!m.by_temperature?.some((r) => r.yield_MPa > 0)); };   // has a stress it must stay below
const NEEDS = { conductivity_W_mK: 'how well it conducts heat', expansion_per_K: 'how much it expands', specific_heat_J_kgK: 'how much heat it holds', density_t_mm3: 'its density' };
const asks = (s, body) => { const an = s.analysis; return [...(HEATED.has(an) ? ['conductivity_W_mK'] : []), ...(an === 'thermal_stress' ? ['expansion_per_K'] : []), ...(HEATED.has(an) && s.time ? ['specific_heat_J_kgK'] : []), ...((HEATED.has(an) && s.time) || SHAKEN.has(an) || an === 'transient' || an === 'modal' || weighs(s, body) ? ['density_t_mm3'] : [])]; };
const weighs = (s, body) => s.analysis !== 'thermal' && [...(s.loads || []), ...(s.steps || []).flatMap((t) => t.loads || []), ...(s.preload?.loads || [])].some((l) => ['gravity', 'centrifugal'].includes(l.type) && !l.suppressed && (l.body ?? body) === body);
function short(s, m, body, where) { if (!F.hasMaterial(m)) return ''; const no = asks(s, body).filter((k) => lib(m, k) == null && m?.orthotropic?.[k] == null && !m?.by_temperature?.some((r) => r[k] != null)).map((k) => NEEDS[k]); return no.length ? `${m?.name || 'The material'} does not say ${no.length > 1 ? `${no.slice(0, -1).join(', ')} and ${no.at(-1)}` : no[0]}. Type it under Own values on ${where}.` : ''; }
export function lack(s) {   // the first material that lacks a number this analysis or a load reads: [its row, the sentence], or null. The parts that were added count too
  for (const [id, m, body, where] of [['material', s.material, 'PART', 'the material card'], ...(s.mating_parts || []).map((p, i) => [`geometry/mp/${i}`, p.material, p.name, `the card of ${p.name.replace(/_/g, ' ')}`])]) { const no = short(s, m, body, where); if (no) return [id, no]; } return null;
}
// a joint that only holds once something presses on it: a vibration run needs that load to be there before it
export const closes = (s, id) => ((id === 'modal' || SHAKEN.has(id)) && s.connections?.some((c) => c.type !== 'bonded' && !c.suppressed)) || (id === 'transient' && s.connections?.some((c) => c.type === 'bolt' && !c.suppressed));
const MODEL = { neo_hookean: ['Neo-Hooke, one constant', ['C10_MPa']], mooney_rivlin: ['Mooney-Rivlin, two', ['C10_MPa', 'C01_MPa']], yeoh: ['Yeoh, three', ['C10_MPa', 'C20_MPa', 'C30_MPa']], ogden: ['Ogden, pairs', []] };
const shear = (h) => { const c = h.constants || {}; return Array.isArray(c.mu_MPa) ? c.mu_MPa.reduce((a, b) => a + b, 0) : 2 * ((c.C10_MPa || 0) + (c.C01_MPa || 0)); }, n4 = (v) => +v.toPrecision(4);
function rubber(model, mu) { return { model, constants: model === 'ogden' ? { mu_MPa: [n4(mu)], alpha: [2] } : model === 'mooney_rivlin' ? { C10_MPa: n4(0.4 * mu), C01_MPa: n4(0.1 * mu) } : { C10_MPa: n4(mu / 2), ...(model === 'yeoh' ? { C20_MPa: 0, C30_MPa: 0 } : {}) } }; }   // another law, just as stiff at the start
const straight = (d) => !!d?.x, STRAIGHT = { x: [1, 0, 0], y: [0, 1, 0] };
export function matRows(s, m) {   // the rows of a material the plain card has none for: { rows, drop } drop: rows that say nothing about this one
  const rows = [], drop = [], P = (k, short, label, unit) => rows.push(R(`material.${k}`, label, 'num', m[k] ?? null, { unit, short, hold: lib(m, k) != null ? String(lib(m, k)) : 'needed' })), need = asks(s), h = m.hyperelastic, o = m.orthotropic;
  if (h) {
    drop.push('E_MPa', 'nu', 'yield_MPa', 'Sut_MPa', 'brittle', 'z_strength_MPa'); const c = h.constants || {}; rows.push(R('material.hyperelastic.model', 'The law that says how the rubber stretches', 'select', h.model, { short: 'Stretches by', options: O(Object.entries(MODEL).map(([k, [t]]) => [k, t])) }));
    if (h.model === 'ogden') rows.push(R('material.ogden', 'The pairs mu and alpha of the law', 'table', (c.mu_MPa || []).map((v, i) => [v, c.alpha?.[i] ?? 2]), { short: 'Constants', cols: [['MPa', 'stress'], ['α']], min: 1, max: 3 })); else for (const k of MODEL[h.model]?.[1] || []) rows.push(R(`material.hyperelastic.constants.${k}`, `Constant ${k.slice(0, 3)} from a stretch test`, 'num', c[k] ?? null, { short: k.slice(0, 3), unit: 'stress' }));
  }
  if (o) {
    drop.push('E_MPa', 'nu', 'yield_MPa', 'Sut_MPa', 'brittle', 'z_strength_MPa'); const three = (k, short, label, unit) => rows.push(R(`material.orthotropic.${k}`, label, 'vec3', o[k], { short, unit, wide: true })), d = m.direction;
    three('E_MPa', 'Stiffness', 'Stiffness in direction 1, 2 and 3', 'mod'); three('nu', 'Poisson', "Poisson's ratio 12, 13 and 23"); three('G_MPa', 'Shear', 'Shear stiffness 12, 13 and 23', 'mod');
    rows.push(R('material.along', 'How the directions 1, 2 and 3 lie in the part', 'select', !d ? '' : straight(d) ? 'straight' : 'round', { short: 'Direction 1', options: O([['', 'along X, 2 along Y'], ['straight', 'chosen by hand'], ['round', 'out from an axis']]) }));
    if (straight(d)) rows.push(R('material.direction.x', 'Where direction 1 points, such as along the fibres', 'dir', d.x, { short: '1 points' }), R('material.direction.y', 'Where direction 2 points', 'dir', d.y, { short: '2 points' })); else if (d) rows.push(R('material.direction.axis', 'Direction 3 lies along this axis, 1 points away from it and 2 runs around it', 'dir', d.axis, { short: 'Axis' }), R('material.direction.center', 'A point on the axis', 'vec3', d.center, { short: 'Through', unit: 'len' }));
  }
  if (o) for (const [k, short] of plyRows(s)) rows.push(R(`material.strength_MPa.${k}`, `The stress it breaks at when ${short[0].toLowerCase()}${short.slice(1).replace(', ', k.endsWith('shear') ? ' in the plane ' : ' along direction ')}`, 'num', m.strength_MPa?.[k] ?? null, { short, unit: 'stress', hold: lib(m, 'strength_MPa')?.[k] != null ? String(lib(m, 'strength_MPa')[k]) : 'not known' }));
  for (const [k, short, label, unit] of [['conductivity_W_mK', 'Conducts heat', 'Thermal conductivity', 'W/mK'], ['expansion_per_K', 'Expands', 'Thermal expansion for every degree', '1/K'], ['specific_heat_J_kgK', 'Holds heat', 'Specific heat', 'J/kgK'], ['damping_ratio', 'Damping', 'Damping ratio, 0.02 for most bolted metal parts', '']]) if ((m[k] != null || need.includes(k)) && !warmKeys(m).includes(k)) P(k, short, label, unit);
  rows.push(...warmRows(s, m));
  if (s.nonlinear?.plasticity && !elastic(m)) {
    const c = m.plastic_curve || listed(m)?.plastic_curve; rows.push(R('material.plastic_curve', 'The true stress it carries once this much stretch stays. One row: it yields and never gets stronger', 'table', (c || []).map((r) => [...r]), { short: 'After yield', cols: [['', 'stress'], ['', 'share']], min: 1 }), R('material.hardening', 'What the next load finds after it was pulled beyond yield', 'select', m.hardening || 'isotropic', { short: 'Pulled, pushed', options: O([['isotropic', 'stronger both ways'], ['kinematic', 'weaker the other way']]) }));
  }
  return { rows, drop };
}
export function setMat(s, m, key, value) {   // writes what the rows above say; false: not one of them
  const k = key.replace(/^material\./, ''); if (setWarm(s, m, k, value)) return true;
  if (k === 'hyperelastic.model') { m.hyperelastic = rubber(value, shear(m.hyperelastic)); return true; }
  if (k === 'ogden') { m.hyperelastic.constants = { ...m.hyperelastic.constants, mu_MPa: value.map((r) => r[0]), alpha: value.map((r) => r[1]) }; return true; }
  if (k.startsWith('strength_MPa.')) { const n = k.slice(13); m.strength_MPa = { ...m.strength_MPa }; if (value == null) delete m.strength_MPa[n]; else m.strength_MPa[n] = value; if (!Object.keys(m.strength_MPa).length) delete m.strength_MPa; return true; }
  if (k === 'along') { if (!value) delete m.direction; else m.direction = value === 'round' ? { axis: [0, 0, 1], center: [0, 0, 0] } : copy(STRAIGHT); return true; }
  if (/^direction\.[xy]$/.test(k)) { const d = m.direction, o = k.at(-1) === 'x' ? 'y' : 'x', a = value, b = d[o]; d[k.at(-1)] = a; if (len([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]) < 1e-6 * len(a) * len(b)) { const i = a.map(Math.abs).indexOf(Math.max(...a.map(Math.abs))); d[o] = [0, 1, 2].map((q) => +(q === (i + 1) % 3)); } return true; }
  if (k === 'yield_MPa' && bare(m) && value > 0) { m.plastic_curve = [[value, 0]]; m.yield_MPa = value; return true; }
  if (value == null && ['conductivity_W_mK', 'expansion_per_K', 'specific_heat_J_kgK', 'damping_ratio'].includes(k)) { delete m[k]; return true; }
  return false;
}
export const bare = (m) => m?.plastic_curve?.length === 1 && m.plastic_curve[0][0] === m.yield_MPa && !m.plastic_curve[0][1];   // a curve that says no more than the yield strength does
export const breaks = (m) => m?.Sut_MPa ?? listed(m)?.Sut_MPa;   // what it breaks at, where the setup or the list knows it
// Another material under a setup that was made for the one before. Says what had to change
export function fitMat(s, need, was) {
  if (!F.hasMaterial(s.material)) return []; const told = [], m = s.material, name = m.name || 'This material';
  if (s.nonlinear?.plasticity && elastic(m)) { bendOwn(s, { large_deflection: s.nonlinear.large_deflection }); told.push(`${name} does not yield, so nothing stays bent. That part of the analysis is off.`); }
  const f = s.fatigue, sut = breaks(m);
  if (f && was !== undefined && !(f.Sut_MPa > 0) && sut > 0) f.Sut_MPa = sut;   // a material was picked; another analysis changes nothing
  if (f && was?.name && was.name !== m.name && (sut !== breaks(was) || yieldOf(m) !== yieldOf(was))) {   // what it endures belongs to the material before; no list has that number
    const had = f.Sf_MPa > 0; delete f.Sf_MPa; if (sut > 0) f.Sut_MPa = sut; else delete f.Sut_MPa;
    if (had) told.push(`What ${was.name || 'the material before'} endures does not count for ${name}. Type ${sut > 0 ? 'the number' : 'both numbers'} for ${name}; Apply then saves ${sut > 0 ? 'it' : 'them'} with the material.`);
  }
  if (!s.nonlinear?.plasticity && bare(m)) delete m.plastic_curve;
  if (s.nonlinear?.plasticity && !m.plastic_curve && !listed(m)?.plastic_curve && m.yield_MPa > 0) { m.plastic_curve = [[m.yield_MPa, 0]]; told.push(`No curve after yield for ${name}: no hardening assumed, on the safe side.`); }
  const c = s.criteria; if (c?.sf_required != null && !judged(s)) { for (const k of ['stress_probe', 'sf_required', 'exclude', 'sigma']) delete c[k]; if (!Object.keys(c).length) delete s.criteria; told.push(SHAKEN.has(s.analysis) && m.brittle ? `${name} breaks without yielding. Shaking has no safety factor for that; look at the largest tension.` : m.orthotropic && !unsaid(s).length ? `${name} is judged in its own directions, and ${SHAKEN.has(s.analysis) ? 'shaking gives stresses without a sign' : 'those turn when the part bends far'}, so there is no safety factor.` : m.orthotropic ? `No safety factor: strengths of ${name} per direction are missing. Add them under Own values.` : `${name} has no stress it must stay below, so there is no safety factor.`); }
  else if (was && HOLDS(s) && judged(s) && !judged({ ...s, material: was }) && c?.sf_required == null && c?.plastic_strain_max == null) setRun(s, 'criteria.sf_required', need || F.SF_DEFAULT);
  return told;
}

// ---------------------------------------------------------------- beyond yield the peak stress says little: what is judged is how much stretch stays
export const LASTING = 0.01;
export function bendOwn(s, nl) {   // s: a setup, or the part of it that belongs to this analysis. nl: {plasticity, large_deflection}
  const c = s.criteria || {}, hot = c.T_max_C != null ? { T_max_C: c.T_max_C } : {}; s.nonlinear = Object.fromEntries(Object.entries(nl).filter(([, v]) => v)); if (!Object.keys(s.nonlinear).length) delete s.nonlinear;
  if (nl.plasticity) { (s.probes ??= {}).ep_max ??= { region: 'ALL', field: 'PE', comp: 'peeq', reduce: 'max' }; if (c.plastic_strain_max == null) s.criteria = { ...hot, plastic_strain_max: LASTING }; }
  else { for (const [k, p] of Object.entries(s.probes || {})) if (p.field === 'PE') { delete s.probes[k]; if (s.convergence?.probes) s.convergence.probes = s.convergence.probes.filter((x) => x !== k); } if (c.plastic_strain_max != null) { delete c.plastic_strain_max; if (s.material?.yield_MPa > 0) { const p = Object.keys(s.probes || {}).find((k) => F.judges(s.probes[k])); if (p) s.criteria = { ...c, stress_probe: p, sf_required: F.SF_DEFAULT }; } if (!Object.keys(s.criteria).length) delete s.criteria; } }
  return s;
}

// ---------------------------------------------------------------- the card "Analysis"
const table = (key, short, label, rows, cols, x = {}) => R(key, label, 'table', (rows || []).map((r) => [...r]), { short, cols, min: 2, ...x });
export function runRows(s, ctx = {}) {   // the rows of the analysis on screen, and those that go under More
  const an = of(s), t = s.time, a = [], b = [], num = (to, key, short, label, value, x) => to.push(R(key, label, 'num', value ?? null, { short, ...x }));
  const nl = s.nonlinear || {}, NL = (to, what) => { if (what.includes('p')) to.push(R('nonlinear.plasticity', 'It may stay bent: the stress stops rising at yield', 'bool', !!nl.plasticity, { short: 'Can yield', no: elastic(s.material) ? `${s.material.name || 'The material'} does not yield.` : '' })); if (what.includes('l')) to.push(R('nonlinear.large_deflection', 'It bends so far that the load and the shape change with it', 'bool', !!nl.large_deflection, { short: 'Bends far' })); };
  const damp = (hold) => num(a, 'damping.ratio', 'Damping', 'How fast the shaking dies out, as a share of critical. 0.02 for most bolted metal parts', s.damping?.ratio, { hold }), own = lib(s.material, 'damping_ratio');
  const before = () => { const n = s.preload?.loads?.length || 0, L = ctx.under || []; b.push(R('preload', 'Loads that are always there while it shakes, such as a clamp or its own weight. They change how it rings', 'select', s.preload ? 'kept' : '', { short: 'Loaded first', options: O([['', 'No'], ...(s.preload ? [['kept', !n ? 'Yes, the bolts are tightened' : n === 1 ? 'Yes, by 1 load' : `Yes, by ${n} loads`]] : []), ...L.map((x, i) => [String(i), x.name])]) })); if (s.preload) NL(b, 'l'); };
  const kept = () => { const o = t?.outputs; b.push(Array.isArray(o) ? R('time.outputs', 'The moments that are kept', 'readonly', `${o.length} of your own`, { short: 'Moments kept' }) : R('time.outputs', 'How many moments are kept to look at', 'int', o ?? null, { short: 'Moments kept', hold: '20' })); };
  const run = () => { num(a, 'time.end_s', 'Runs for', 'How long it is followed', t?.end_s, { unit: 's' }); num(a, 'time.dt_s', 'In steps of', 'The longest step in time. Smaller is slower and more exact', t?.dt_s, { unit: 's' }); };
  if (HEATED.has(an)) {
    a.push(R('timed', 'Follow it over time, instead of the temperature it settles at', 'bool', !!t, { short: 'Over time' })); if (t) { run(); num(a, 'thermal.initial_C', 'Starts at', 'The temperature of the whole part at the start', s.thermal?.initial_C, { unit: '°C', hold: '20' }); }
    if (an === 'thermal_stress') { num(a, 'thermal.reference_C', 'Stress free at', 'The temperature at which it was made or put together: there the heat causes no stress', s.thermal?.reference_C, { unit: '°C', hold: '20' }); NL(b, 'pl'); } if (t) kept();
  }
  if (an === 'nonlinear') { NL(a, 'pl'); b.push(R('nonlinear.max_increments', 'The load is raised in increments. A run that needs more than this stops. At most 1000', 'int', nl.max_increments ?? null, { short: 'Increments allowed', hold: '200' })); }
  if (an === 'transient') {
    run(); const d = s.damping || {}; damp('none'); if (d.ratio != null) { num(b, 'damping.f1_Hz', 'Exact at', 'The damping is exact at two frequencies and higher outside them', d.f1_Hz, { unit: 'Hz' }); num(b, 'damping.f2_Hz', 'and at', 'The second frequency', d.f2_Hz, { unit: 'Hz' }); } if (d.alpha_per_s != null) num(b, 'damping.alpha_per_s', 'Alpha', 'Damping by mass', d.alpha_per_s, { unit: '1/s' }); if (d.beta_s != null) num(b, 'damping.beta_s', 'Beta', 'Damping by stiffness', d.beta_s, { unit: 's' });
    kept(); before(); if (!s.preload) NL(b, 'l'); NL(b, 'p');
  }
  if (an === 'harmonic') { const h = s.harmonic || {}; num(a, 'harmonic.f_min_Hz', 'From', 'The lowest frequency it is shaken at', h.f_min_Hz, { unit: 'Hz' }); num(a, 'harmonic.f_max_Hz', 'To', 'The highest frequency it is shaken at', h.f_max_Hz, { unit: 'Hz' }); b.push(R('harmonic.points', 'Frequencies worked out between two natural ones', 'int', h.points ?? null, { short: 'Points', hold: '20' })); }
  if (an === 'random') a.push(R('random.direction', 'Which way what it is mounted on shakes', 'dir', s.random?.direction, { short: 'Shakes along' }), table('random.psd_g2_Hz', 'Strength', 'How strong the shaking is at each frequency, from the test standard or a measurement', s.random?.psd_g2_Hz, [['Hz'], ['g²/Hz']]));
  if (an === 'shock') { a.push(R('shock.direction', 'Which way the knock goes', 'dir', s.shock?.direction, { short: 'Knocked along' }), table('shock.spectrum_g', 'Strength', 'How hard the knock hits something that rings at each frequency: the shock response spectrum', s.shock?.spectrum_g, [['Hz'], ['g']])); b.push(R('shock.combine', 'How the answers of the single frequencies are added up', 'select', s.shock?.combine || 'srss', { short: 'Added up', options: O([['srss', 'square root of squares'], ['cqc', 'the same, for close ones'], ['abs', 'all at once, the safe side'], ['nrl', 'the largest, plus the rest']]) })); }
  if (SHAKEN.has(an)) damp(own != null ? String(own) : 'needed');
  if (SHAKEN.has(an) || an === 'modal') { (an === 'modal' ? a : b).push(R('modes', 'How many natural frequencies it is built from', 'int', s.modes ?? null, { short: an === 'modal' ? 'Frequencies to find' : 'Frequencies' })); before(); }
  if (an === 'buckle') a.push(R('buckle', 'How many ways to fold are worked out', 'int', s.buckle ?? null, { short: 'Shapes to find' }));
  return [G('Definition', a), G('Advanced', b)].filter((g) => g.rows.length);
}
// ---------------------------------------------------------------- the card "Pass when"
// How far any point may move: a check with a largest value on the probe that reads the whole part. The engine holds it in every load case, at every moment and for every part
const farthest = (p) => p?.field === 'U' && (p.comp || 'umag') === 'umag' && p.region === 'ALL' && p.reduce === 'max' && !('step' in p) && !('time' in p);
export const sagOf = (s) => (s?.checks || []).find((c) => c.max != null && farthest(s.probes?.[c.probe])) || null;
export const moveRow = (s) => (YIELDS.has(of(s)) && !s.frame ? [R('criteria.move_max', 'How far any point may move under the load. The check fails when one moves farther', 'num', sagOf(s)?.max ?? null, { short: 'Deflection', unit: 'len', hold: 'no limit' })] : []);
function setMove(s, max) {
  const c = sagOf(s), L = (s.checks || []).filter((x) => x !== c); if (max != null) { const P = (s.probes ??= {}); let id = c?.probe ?? Object.keys(P).find((k) => farthest(P[k])); if (!id) { id = 'umax'; while (P[id]) id += '_all'; P[id] = { region: 'ALL', field: 'U', comp: 'umag', reduce: 'max' }; } L.push({ ...c, probe: id, max }); }
  if (L.length) s.checks = L; else delete s.checks; return true;
}
export function passRows(s, ctx = {}) {
  if (s.analysis === 'buckle') return [G('Definition', [R('criteria.buckle_required', 'How many times the load it must hold before it folds. 3 is common, because real parts are never perfectly straight', 'num', s.criteria?.buckle_required ?? null, { hold: 'no limit' })])];
  const c = s.criteria || {}, an = of(s), a = [], b = [], P = Object.entries(s.probes || {}).filter(([k, p]) => F.judges(p) || k === c.stress_probe);
  if (HOLDS(s) && (judged(s) || c.sf_required != null) && !(s.nonlinear?.plasticity && c.sf_required == null)) {
    a.push(R('criteria.sf_required', 'The stress it can take, divided by the highest stress', 'num', c.sf_required ?? null, { hold: 'no limit', hint: 'Empty: no safety factor is needed' })); if (an === 'random') a.push(R('criteria.sigma', 'The stress of random shaking has no top. 3 times its average covers 99.7 % of the time', 'select', String(c.sigma ?? 3), { short: 'Counts', options: O([['1', '1 × the RMS stress'], ['2', '2 × the RMS stress'], ['3', '3 × the RMS stress']]) }));
    if (c.sf_required != null) { if (P.length > 1) b.push(R('criteria.stress_probe', 'The probe the highest stress is read from', 'select', c.stress_probe ?? '', { options: O(P.map(([k, p]) => [k, F.probeLabel(k, p, s)])) })); b.push(R('criteria.exclude', 'Named selections that do not count, with commas between them', 'text', (c.exclude || []).map((x) => (typeof x === 'string' ? x : F.scopeText(x))).join(', '))); }
  }
  a.push(...moveRow(s));
  if (YIELDS.has(an) && s.nonlinear?.plasticity) a.push(R('criteria.plastic_strain_max', 'How much stretch may stay at the worst place', 'num', c.plastic_strain_max ?? null, { short: 'Stays, at most', unit: 'share', hold: 'no limit' }));
  if (HEATED.has(an)) a.push(R('criteria.T_max_C', 'The hottest any point may get', 'num', c.T_max_C ?? null, { short: 'Hottest', unit: '°C', hold: 'no limit' }));
  if (an === 'modal') a.push(R('criteria.keep_away', 'What shakes it, such as a motor that turns at this speed. A natural frequency close to it makes the part ring', 'away', c.keep_away || []));
  return [G('Definition', a), G('Advanced', b)].filter((g) => g.rows.length);
}
export const speed = (hz, rpm) => (rpm ? `${n(hz * 60)} rpm` : `${n(hz)} Hz`);   // one turn of a motor each second is 1 Hz
export function awayWords(r, rpm) {   // the answer in one sentence: the speed that is nearest to a natural frequency, for its limit
  const k = r?.keep_away, L = k?.rows || []; if (!L.length) return ''; if (k.needs_modes) return `The frequencies that were found do not reach far enough beyond ${speed(Math.max(...L.map((x) => x.hz)), rpm)} to say yes or no. More of them have to be found.`;
  const x = L.reduce((a, b) => (b.off_pct / b.pct < a.off_pct / a.pct ? b : a)), at = speed(x.hz, rpm), near = `mode ${x.mode} at ${rpm ? speed(x.nearest_Hz, rpm) : `${fig3(x.nearest_Hz)} Hz`} is ${n(+x.off_pct.toFixed(1))} %`; return x.pass ? `Far enough from ${at}: the nearest one, ${near} away, needed ${n(x.pct)} %.` : `Too close to ${at}: ${near} away, needed ${n(x.pct)} %.`;
}
// ---------------------------------------------------------------- what the rows of both cards write
const put = (s, path, v) => { const k = path.split('.'), last = k.pop(); let o = s; for (const q of k) o = o[q] ??= {}; if (v == null) delete o[last]; else o[last] = v; if (k.length && !Object.keys(o).length) delete s[k[0]]; };
const final = (t) => (Array.isArray(t) ? t.at(-1)?.[1] : t);
export function setRun(s, key, value) {   // changes s; false: not a row of these cards
  const loads = [...(s.loads || []), ...(s.steps || []).flatMap((t) => t.loads || [])], probe = (id, p) => { const old = Object.keys(s.probes || {}).find((k) => s.probes[k].field === p.field && s.probes[k].reduce === 'max'); if (old) return old; (s.probes ??= {})[id] = { region: 'ALL', reduce: 'max', ...p }; return id; };
  if (key === 'timed') { if (value) { s.time = { end_s: 600, dt_s: 10 }; (s.thermal ??= {}).initial_C ??= 20; } else { delete s.time; for (const l of loads) { delete l.curve; if (l.sink_C != null) l.sink_C = final(l.sink_C); } for (const b of s.bcs || []) if (b.temperature_C != null) b.temperature_C = final(b.temperature_C); } return true; }
  if (key === 'preload') { if (value === 'kept') return true; if (value) s.preload = { loads: copy(value.loads ?? value) }; else { delete s.preload; if (s.analysis === 'modal' || SHAKEN.has(s.analysis)) delete s.nonlinear; } return true; }
  if (key === 'nonlinear.max_increments') { put(s, key, value); return true; }
  if (key.startsWith('nonlinear.')) { bendOwn(s, { ...s.nonlinear, [key.slice(10)]: !!value }); return true; }
  if (key === 'damping.ratio') { if (value == null) delete s.damping; else s.damping = { ratio: value, ...(s.analysis === 'transient' ? { f1_Hz: s.damping?.f1_Hz ?? 50, f2_Hz: s.damping?.f2_Hz ?? 500 } : {}) }; return true; }
  if (key === 'criteria.buckle_required') { put(s, key, value); return true; }
  if (key === 'criteria.keep_away') { put(s, key, value?.length ? value : null); return true; }
  if (key === 'criteria.move_max') return setMove(s, value);
  if (key === 'criteria.sigma') { s.criteria.sigma = +value; return true; }
  if (key === 'criteria.sf_required') { const c = (s.criteria ??= {}); if (value == null) for (const k of ['stress_probe', 'sf_required', 'exclude', 'sigma']) delete c[k]; else { c.sf_required = value; c.stress_probe ??= probe('vm_max', { field: 'S', comp: 'mises' }); if (s.analysis === 'random') c.sigma ??= 3; } if (!Object.keys(c).length) delete s.criteria; return true; }
  if (key === 'criteria.plastic_strain_max' || key === 'criteria.T_max_C') { if (value != null) key.endsWith('C') ? probe('T_max', { field: 'T', comp: 'T' }) : probe('ep_max', { field: 'PE', comp: 'peeq' }); put(s, key, value); return true; }
  if (/^(time|thermal|damping|harmonic|random|shock)\./.test(key)) { put(s, key, value); return true; }
  return false;
}

// ---------------------------------------------------------------- a load or a support that changes while the clock runs, or trails behind the others
const Tkey = (it) => (it.sink_C != null ? 'sink_C' : it.temperature_C != null ? 'temperature_C' : null);
export function courseRows(s, it, isLoad) {   // {rows, late, drop}
  const rows = [], late = [], drop = [], tk = Tkey(it);
  if (s.time && TIMED.has(s.analysis)) {
    if (tk) { const own = Array.isArray(it[tk]); rows.push(R('tcourse', 'Whether this temperature changes while the time runs', 'select', own ? 'own' : '', { short: 'Over time', options: O([['', 'stays the same'], ['own', 'changes']]) })); if (own) { drop.push(tk); rows.push(table(tk, 'Course', 'The temperature at each moment. It goes straight from one row to the next', it[tk], [['s'], ['', '°C']])); } }
    if (isLoad && it.type !== 'move') { const own = Array.isArray(it.curve); rows.push(R('course', 'Whether the load is there in full from the first moment', 'select', own ? 'own' : '', { short: 'Acts', options: O([['', 'all there from the start'], ['own', 'comes and goes']]) })); if (own) rows.push(table('curve', 'Course', 'How many times the load acts at each moment. It goes straight from one row to the next', it.curve, [['s'], ['×']])); }
  }
  if (isLoad && s.analysis === 'harmonic') late.push(R('phase_deg', 'How far it trails behind the other loads, in degrees of one turn', 'num', it.phase_deg ?? null, { short: 'Trails by', unit: '°', hold: '0' }));
  return { rows, late, drop };
}
export function setCourse(s, it, key, value) {
  const end = s.time?.end_s ?? 1;
  if (key === 'course') { if (value) it.curve = [[0, 0], [end, 1]]; else delete it.curve; return true; }
  if (key === 'tcourse') { const k = Tkey(it), v = final(it[k]); it[k] = value ? [[0, s.thermal?.initial_C ?? 20], [end, v]] : v; return true; }
  if (key === 'phase_deg' && value == null) { delete it.phase_deg; return true; }
  return false;
}

// ---------------------------------------------------------------- what is wrong, in words of this page. The engine has the last word when it is saved
const rises = (t) => t.every((r, i) => !i || r[0] > t[i - 1][0]), whole = (v) => Number.isInteger(v) && v > 0;
export function wrongRun(s) {   // [row id, sentence]
  const an = s.analysis || 'static', out = [], A = (t) => out.push(['analysis', t]), C = (t) => out.push(['criteria', t]), t = s.time, c = s.criteria || {}, d = s.damping || {}, tab = (rows, what) => { if (!(rows?.length > 1)) A(`${what} needs two rows or more.`); else if (!rises(rows)) A(`${what}: the frequencies have to rise from row to row.`); else if (rows.some((r) => !(r[0] > 0 && r[1] > 0))) A(`${what}: every number is above zero.`); };
  if (t || an === 'transient') { if (!(t?.end_s > 0)) A('Type how long it runs.'); else if (!(t.dt_s > 0 && t.dt_s <= t.end_s)) A('A step in time is above zero and no longer than the whole run.'); else if (t.end_s / t.dt_s > 20000) A(`That is ${Math.round(t.end_s / t.dt_s).toLocaleString('en-US')} steps. Take longer steps or a shorter run.`); if (t?.outputs != null && !Array.isArray(t.outputs) && !(whole(t.outputs) && t.outputs <= 1000)) A('Between 1 and 1,000 moments can be kept.'); }
  if (an === 'harmonic') { const h = s.harmonic || {}; if (!(h.f_min_Hz >= 0 && h.f_max_Hz > h.f_min_Hz)) A('The highest frequency has to lie above the lowest.'); if (h.points != null && !(whole(h.points) && h.points >= 2 && h.points <= 500)) A('Between 2 and 500 points.'); }
  if (an === 'random') tab(s.random?.psd_g2_Hz, 'Strength'); if (an === 'shock') tab(s.shock?.spectrum_g, 'Strength'); if (SHAKEN.has(an) && !whole(s.modes)) A('Type how many natural frequencies it is built from; 12 is a good start.');
  if (SHAKEN.has(an) && d.ratio == null && lib(s.material, 'damping_ratio') == null) A('Type the damping. 0.02 is common for bolted metal parts.'); if (d.ratio != null && !(d.ratio >= 0 && d.ratio < 1)) A('The damping is a share between 0 and 1, such as 0.02.'); if (an === 'transient' && d.ratio != null && !(d.f1_Hz > 0 && d.f2_Hz > d.f1_Hz)) A('The second frequency of the damping has to lie above the first.');
  if (c.sf_required != null && !(c.sf_required > 0)) C('The needed safety factor is above zero.'); if (c.plastic_strain_max != null && !(c.plastic_strain_max > 0)) C('What may stay is above zero.'); if (sagOf(s) && !(sagOf(s).max > 0)) C('How far it may move is above zero.');
  if (an === 'modal') for (const x of c.keep_away || []) { if (!(x.hz > 0)) C('Type the speed it has to stay away from.'); else if (!(x.pct > 0 && x.pct < 100)) C('How far away: more than 0 % and less than 100 %.'); }
  if (!F.hasMaterial(s.material)) return out; const no = lack(s); if (no) out.push([...no, 'todo']); const m = s.material || {};
  for (const [id, x] of [['material', m], ...(s.mating_parts || []).map((p, i) => [`geometry/mp/${i}`, p.material])]) { const no = wrongWarm(x); if (no) out.push([id, no]); }
  if (s.nonlinear?.plasticity && !elastic(m)) { const q = m.plastic_curve || listed(m)?.plastic_curve; if (!q?.length) out.push(['material', 'Type the stress it yields at, on the row After yield.']); else if (q[0][1] !== 0) out.push(['material', 'After yield: the first row is the yield stress, where nothing stays yet.']); else if (q.some((r, i) => i && (r[1] <= q[i - 1][1] || r[0] < q[i - 1][0]))) out.push(['material', 'After yield: what stays has to rise from row to row, and the stress never falls.']); }
  if (m.orthotropic && ['E_MPa', 'G_MPa'].some((k) => !m.orthotropic[k]?.every((v) => v > 0))) out.push(['material', 'Every stiffness is above zero.']);
  return out;
}
export const wrongCourse = (it) => { const t = Array.isArray(it.curve) ? it.curve : Array.isArray(it.sink_C) ? it.sink_C : Array.isArray(it.temperature_C) ? it.temperature_C : null; return t && (t.length < 2 ? 'The course needs two rows or more.' : !rises(t) ? 'The course: the time has to rise from row to row.' : it.curve && t.some((r) => r[1] < 0) ? 'The course: a load cannot act less than zero times. Turn its direction instead.' : ''); };

// ---------------------------------------------------------------- the analysis in one short line, for the tree
const n = (v) => (+(+v).toPrecision(4)).toLocaleString('en-US', { maximumFractionDigits: 6 }), along = (v) => { const i = (v || []).findIndex((x) => Math.abs(x) > 0.999 * len(v)); return i < 0 ? 'its own way' : `along ${'XYZ'[i]}`; };
const span = (t) => { const [v, u] = t >= 7200 ? [t / 3600, 'h'] : t >= 120 ? [t / 60, 'min'] : t < 0.01 ? [t * 1000, 'ms'] : [t, 's']; return `${n(v)} ${u}`; };
export function runWords(s) {
  const an = of(s), hz = (t) => (t?.length ? `, ${n(t[0][0])} to ${n(t.at(-1)[0])} Hz` : ''); if (an === 'harmonic') return `${n(s.harmonic?.f_min_Hz ?? 0)} to ${n(s.harmonic?.f_max_Hz ?? 0)} Hz`; if (an === 'random') return along(s.random?.direction) + hz(s.random?.psd_g2_Hz); if (an === 'shock') return along(s.shock?.direction) + hz(s.shock?.spectrum_g);
  if (an === 'transient' || (HEATED.has(an) && s.time)) return `${span(s.time?.end_s ?? 0)} in steps of ${span(s.time?.dt_s ?? 0)}`; if (HEATED.has(an)) return 'once it has settled'; if (an === 'nonlinear') return [s.nonlinear.plasticity && 'can yield', s.nonlinear.large_deflection && 'bends far'].filter(Boolean).join(', '); if (an === 'modal') return `the first ${s.modes ?? 6} frequencies`; if (an === 'buckle') return (s.buckle ?? 1) > 1 ? `the first ${s.buckle} shapes` : 'the first shape'; return '';
}
export function passWords(s, sf, rpm, far = (v) => `${n(v)} mm`) { const c = s?.criteria || {}, an = of(s || {}), rows = []; if (HOLDS(s || {}) && c.sf_required != null) rows.push(['Safety factor', `≥ ${sf ?? c.sf_required}`]); if (sagOf(s)) rows.push(['Deflection', `≤ ${far(sagOf(s).max)}`]); if (c.plastic_strain_max != null) rows.push(['Stretch that stays', `≤ ${n(c.plastic_strain_max * 100)} %`]); if (c.T_max_C != null) rows.push(['Hottest point', `≤ ${n(out(c.T_max_C, '°C'))} ${unit('°C')[0]}`]); if (an === 'modal') for (const x of c.keep_away || []) rows.push([`Away from ${speed(x.hz, rpm)}`, `≥ ${n(x.pct)} %`]); return rows.length || (an === 'static' && (!s?.material || judged(s))) ? rows : [['No limit', '']]; }
