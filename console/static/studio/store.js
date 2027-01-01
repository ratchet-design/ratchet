// One state object, one list of actions. Views read S and call act; only this file changes S. What the server says and what the user clicks go through the same actions.
import * as api from './api.js';
import { parse, bodies, bodiesOf, setField, blend, ofViz, join } from './surface.js';
import { ANALYSES, analysisOf, limitOf } from './analyses.js';
import * as M from '../fea-model.js';
import { setBoltLibrary } from './fasten.js';
import { userWhy } from '../runstatus.js';
import { SLIDES } from './slip.js';
import { moved } from '../status.js';
import { stepWords } from './words.js';
import { missing, undecided, unmade, faceless } from './items.js';
import { frameModel, worst } from './frame.js';
import { choose, unit, typed, inUnits } from './units.js';
import { bodyTitle, cadNames, cadTitle } from '../names.js';

export const calm = matchMedia('(prefers-reduced-motion: reduce)');
const subs = []; let due = 0;
export const onChange = (f) => subs.push(f);
const drawAll = () => { due = 0; if (!S.draft) S.base = S.b?.setup_key ?? null; for (const f of subs) f(S); };
export const emit = () => { if (!due) due = requestAnimationFrame(drawAll); };
export const drawNow = () => { if (due) { cancelAnimationFrame(due); drawAll(); } };   // a key acts on what the page is, not on what it was one picture ago: a menu that has closed has the focus no longer
const kept = (k, d) => { try { return JSON.parse(localStorage.getItem(`ratchet-studio-${k}`)) ?? d; } catch { return d; } };
const keep = (k, v) => { try { localStorage.setItem(`ratchet-studio-${k}`, JSON.stringify(v)); } catch { /* a private window: kept until the page closes */ } };

export const STAY = { fit: false, ortho: false, advanced: false, moreFields: false, eachMass: false, jointHow: false, left: true, right: false, letters: true };   // how the user left the page, for the next part too: the colour scale, the perspective, open folds and panels

export const S = {
  pid: '', b: null, parts: [], materials: [], mode: 'shape', was: 'shape', auto: false,
  awayRpm: kept('rpm', true), awayMore: false,          // a speed is shown in rpm or in Hz; one more is being typed
  rows: [], dims: {}, shown: {},                        // the dimensions: what the server knows, what is asked for, what the model on screen shows
  M: null, head: null, sees: null, checked: null,       // the model, the live numbers that belong to it, where it comes from (cad, live, checked), the valid checked result
  events: new Map(), hist: [], at: 0, inEffect: [], pending: [], undo: null, locks: [], page: '',
  drag: null, prev: null, bad: null, failed: false, waiting: 0, checking: null, connected: null, heard: false,
  ai: { now: null, moving: null, paused: false, seen: null, told: [] },
  hover: null, selDim: null, typing: null, sel: null, face: null, hoverFace: null, picking: null, asking: null, look: null, probes: [], measure: null,
  tool: 'select', show: 'stress', deform: false, playing: false, section: false, cut: 0.5, ortho: false, fit: false, band: kept('band', false), weak: false, wire: false, hidden: {}, body: null,
  left: true, right: true, term: { open: false }, advanced: false, pop: null, popIn: null, toast: null, draft: null, problems: [], briefEdit: false, compare: null, jobs: [], clean: false, nogl: false,
  ...Object.fromEntries(Object.entries(STAY).map(([k, d]) => [k, kept(k, d)])),
};
export const rowOf = (id) => S.rows.find((r) => r.name === id) || (S.fresh?.name === id ? S.fresh : undefined);
// An older step whose own dimensions were set again later: 'stands' while one of them still has its value, 'back' when all have the value from before it, else 'changed'
const isAt = (e, k, side) => { const r = rowOf(k); return !!r && Math.abs(r.value - (e[side]?.params?.[k] ?? r.default)) < 1e-6; };
export const standing = (e) => { const ks = Object.keys({ ...e.before?.params, ...e.after?.params }); return !ks.length || e.before?.setup || e.after?.setup || e.before?.files || e.after?.files || !ks.every(rowOf) || ks.some((k) => isAt(e, k, 'after')) ? 'stands' : ks.every((k) => isAt(e, k, 'before')) ? 'back' : 'changed'; };
export const isEdit = (r) => !!r && !!S.b?.can_upload_step;   // a dimension of an uploaded part is a direct edit of it (edit.js)
export const digits = (v) => [0, 1, 2].find((d) => Math.abs(v - v.toFixed(d)) < 1e-6) ?? 3;
export const dimUnit = (r) => ((r?.unit || 'mm') === 'mm' ? unit('len') : [r.unit, 1, 0]);
export const fmtDim = (id, v) => { const r = rowOf(id), [, k, more] = dimUnit(r), dp = r ? Math.min(3, Math.max(!S.ai.moving && Number.isFinite(v) ? digits(v) : 0, Math.ceil(-Math.log10(r.step || 1) - 1e-9))) : 1; return Number.isFinite(v) ? (v * k).toFixed(Math.max(dp, 1) + more) : '–'; };
export const symDim = (id, v) => `${{ radius: 'R', diameter: 'Ø' }[rowOf(id)?.kind] || ''}${fmtDim(id, v)}`, unitDim = (id) => ` ${dimUnit(rowOf(id))[0]}`;
export const required = () => S.b?.setup?.criteria?.sf_required ?? S.b?.brief?.sf_required ?? M.SF_DEFAULT;
export const asks = () => [S.b?.setup?.criteria, S.b?.brief, ...(S.b?.setup?.mating_parts || []).map((m) => m.criteria)].some((c) => c?.sf_required != null);   // somebody asked for a safety factor; if not, nothing is judged by one and no page says 'needs'
export const shown = () => S.b?.setup_ui || S.b?.setup;   // the saved setup as the list shows it: with the rows that are switched off or not finished, which setup.json leaves out
export const undone = () => unmade(shown());   // a load or support on the list is not finished: no result belongs to this setup, and nothing solves it
const matOf = (body) => (mates().find((m) => m.name === body) || S.b?.setup)?.material;   // body: a second part has its own
export const brittle = (body) => matOf(body)?.brittle === true;   // breaks without yielding: its largest tension counts, not the von Mises stress
export const layered = (body) => !!matOf(body)?.orthotropic;   // another strength in each direction: only the engine's own factor counts, no stress on the picture can be held against a limit
export const ruled = (body) => brittle(body) || layered(body);
export const strengthMPa = (body) => { const m = matOf(body), s = m?.orthotropic && ['1_tension', '1_compression', '2_tension', '2_compression', '12_shear'].map((k) => m.strength_MPa?.[k]); return s ? (s.every((v) => v > 0) ? Math.min(...s) : null) : m?.hyperelastic ? null : m?.[brittle(body) ? 'Sut_MPa' : 'yield_MPa'] ?? null; };   // a layered material: the smallest in its plane, which the engine gives the judged stress for. none for a rubber
export const yieldMPa = (body) => (ruled(body) ? null : strengthMPa(body));   // what a von Mises stress can be held against
// The strength the numbers on screen were held against: a material that gets weaker with the heat has the one of the place that decides. warm: only then, else null
export const warmMPa = (body = 'part') => { if (ruled(body) || !matOf(body)?.by_temperature?.some((r) => r.yield_MPa != null)) return null; const r = S.sees === 'checked' ? S.b?.results : null, H = S.sees === 'live' ? S.head : null, y = body !== 'part' ? (r ? lastLevel(r) : H)?.parts?.[body]?.yield_MPa : r ? r.sf?.yield_MPa : H?.judged_MPa * H?.sf; return y > 0 && Math.abs(y / strengthMPa(body) - 1) > 0.002 ? y : null; };
export const limitMPa = (body) => warmMPa(body) ?? strengthMPa(body);
export const isFrame = () => !!S.b?.frame;
// The lowest margin of a frame's checked result against what each needs: { sf, need, folds }. A frame can yield or fold, and the nearer one counts
export function frameNeed(r = S.b?.results) { const m = M.frameMargins(r); if (!m) return null; const y = m.sf != null ? m.sf / (r.sf?.required || 1) : Infinity, f = m.buck != null ? m.buck / (m.buckReq || 1) : Infinity; return f < y ? { sf: m.buck, need: m.buckReq || 1, folds: true } : { sf: m.sf, need: r.sf?.required ?? required(), folds: false }; }
export const an = () => analysisOf(S.b?.setup), anShown = () => { const a = an(); return a.id === 'static' && (S.draft || S.b?.setup)?.fatigue ? ANALYSES.find((x) => x.id === 'fatigue') : a; };   // anShown: as it is named on the page. Fatigue is judged from the static solve of its load cases
// What the engine doubts about the result on screen (flags.py): [{ code, void, text, do }]. void: its numbers mean nothing, so none is shown, only why and what to do
export const flags = () => (undone() ? null : S.sees === 'checked' ? S.b?.flags : S.sees === 'live' ? S.head?.flags : null) || [];
export const voided = () => flags().find((f) => f.void) || null;
const noResult = (f) => ({ state: 'error', word: 'No valid result', why: inUnits(`${f.text} ${f.do}`) });
// The numbers of the model on screen: { level, sf, max, mass, probes }. A checked result counts only while it belongs to the part as it is.
// With several load cases the checked numbers are those of the case on screen (`step`); all: those of the worst case, for a comparison with a live result, which always shows the worst of all cases.
export function numbers(all = false) {
  if (voided()) return { level: 'void', sf: null, max: null, mass: (S.sees === 'checked' ? solvedMass(S.b.results) : quickMass(S.head)) ?? dragMass(), probes: {} };
  const r = S.b?.results, now = S.b?.setup?.analysis || 'static', H = undone() || (S.head?.analysis || 'static') !== now ? null : S.head; if (S.sees === 'checked' && !undone() && r && (r.analysis || 'static') === now) { const c = !all && caseOf(r); if (c) return whole(ofCase(r, c), partsOf(r), c); return whole({ level: 'checked', ...checkedOf(r) }, partsOf(r)); }
  if (S.sees === 'live' && H) return whole({ level: H.level, sf: H.sf ?? margin()?.sf ?? null, max: (ruled() || isShaken() ? null : H.judged_MPa) ?? H.max_MPa ?? margin()?.max ?? null, mass: quickMass(H) ?? dragMass(), probes: largest(H), coarse: !!H.coarse, stiff: !!H.stiff }, H.parts);
  return { level: 'none', sf: null, max: null, mass: (offScreen() ? ownMass(S.M.volume) : S.b?.props?.mass_kg) ?? (isFrame() && S.M ? S.M.volume * 1000 * (S.b.setup?.material?.density_t_mm3 || NaN) || null : null), probes: {} };
}
export const LIGHTER = 'Make it lighter', TOPOLOGY = 'Topology optimization';
// The checked part misses its factor: the search over its sizes then goes up, and has the name of the button that leads to it
export const weak = () => { const r = S.b?.results, n = numbers(); return n.level === 'checked' && r?.pass === false && !isFrame() && !S.b.setup?.shell && (S.b.setup?.analysis === 'buckle' || r.fatigue?.pass === false || (n.sf != null && n.sf < required())); };
export const sizesName = () => (weak() || (S.checking && S.b?.solve?.mode === 'size' && S.lightest?.helped) ? 'Find sizes that hold' : LIGHTER);
// The part's files hold the shape that was built last. After a change that did not work out the model on screen is still the one before it: its mass and size are measured on it
export const offScreen = () => (S.failed || !!S.bad) && !!S.M && !isFrame() && S.sees !== 'cad';
const ownMass = (mm3) => { const d = S.b?.setup?.material?.density_t_mm3; return d && mm3 && !S.b.setup.shell && !S.b.setup.part_solid ? mm3 * d * 1000 : null; };
const solvedMass = (r) => lastLevel(r)?.mass_kg ?? ownMass(r.volume_mm3) ?? r.mass_kg ?? null;   // of the shape this result solved. A sheet and one body out of several say theirs with the level
const ownRule = (r) => (['brittle', 'fibre'].includes(r?.rule) ? r : null);   // judged by another rule than the von Mises stress
export const breaks = (R) => (!R.direction ? R.governs : R.governs === 'shear' ? `shear between directions ${R.direction[0]} and ${R.direction[1]}` : `${R.governs} in direction ${R.direction}`);
const checkedOf = (r) => { const own = r.sf || isFrame() || isModes() || S.sees !== 'checked' ? null : margin(); return { sf: frameNeed(r)?.sf ?? r.sf?.value ?? (S.b.setup?.nonlinear?.plasticity ? null : own?.sf) ?? null, max: isFrame() ? worst(r, 'stress') : r.sf?.stress_MPa ?? lastLevel(r)?.stress ?? own?.max ?? null, rule: ownRule(r.sf), mass: solvedMass(r), probes: largest(lastLevel(r)) }; };
// In an assembly every body has its own numbers (`parts`, assembly.py), and the one nearest to the factor it needs counts. of, body, need: whose numbers these are and what it needs. list: every body with its own.
// open: the bodies whose strength is not known. c: the load case on screen
const partsOf = (r) => lastLevel(r)?.parts || r?.parts;
const needOf = (body) => mates().find((m) => m.name === body)?.criteria?.sf_required ?? required();
function whole(n, P, c = null) {
  if (!mates().length || isModes() || isFrame() || (!P && n.sf == null && n.max == null)) return n;
  const now = (p) => (c != null ? p?.steps?.[c] : p), list = [{ id: 'part', name: (mates().length && cadTitle('part')) || S.b.title, sf: n.sf, need: required(), rule: n.rule, kg: n.mass }, ...mates().map((m) => { const p = P?.[m.name], q = now(p), at = p?.steps ? p.at?.step : null; return { id: m.name, name: bodyTitle(m.name), sf: q?.sf ?? null, max: q?.stress_max_MPa ?? null, need: needOf(m.name), rule: c == null || c === at ? ownRule(p) : null, kg: p?.mass_kg ?? null, at }; })];
  const all = Object.entries(P || {}).map(([k, p]) => [k, now(p)?.umag_max_mm]).filter(([, v]) => Number.isFinite(v)), far = all.length ? all.reduce((a, b) => (b[1] > a[1] ? b : a)) : null;   // the largest move of all bodies, and whose it is where they differ
  n = { ...n, of: list[0].name, body: 'part', need: required(), list, move: far?.[1] ?? null, moveOf: far && all.some(([, v]) => Math.abs(v - far[1]) > 0.005 * far[1]) ? list.find((b) => b.id === far[0])?.name ?? list[0].name : null, open: list.slice(1).filter((b) => b.sf == null && !(b.max != null && strengthMPa(b.id) > 0)).map((b) => b.name) };
  for (const b of list.slice(1)) if (b.sf != null && (n.sf == null || b.sf / b.need < n.sf / n.need)) Object.assign(n, { sf: b.sf, max: b.max, rule: b.rule, need: b.need, of: b.name, body: b.id, at: b.at });
  return n;
}
// A shaken part is drawn as its swing alone (random: the RMS). The stress its safety factor stands on, a preload included, is the one the engine wrote; a result from before it did so has none
/* the setup's picture with arrows and pins: asked for, or there is no stress to show yet */
export const plain = () => S.mode === 'loads' || (S.mode === 'shape' && (!S.sees || S.sees === 'cad'));
export const isShaken = () => ['harmonic', 'random', 'shock'].includes(S.b?.setup?.analysis);
export const judged = () => (S.sees === 'checked' && isShaken() ? lastLevel(S.b.results)?.judged ?? null : null);
// A setup without a needed safety factor still has a highest stress and a margin to yield, read from the drawing
function margin() {
  if (isShaken()) { const j = judged(); return j && { max: j.stress_MPa, sf: j.sf ?? null }; }
  const M = S.M; if (!M || !strengthMPa()) return null; if (own.M === M && own.rev === M.rev) return own.is; let max = null, sf = null; const top = S.sees === 'checked' ? M.extremes?.mises?.max?.value : null;
  for (const b of M.bodies) { const F = b.fields.stress; if (!F || mates().some((x) => x.name === b.id)) continue; let m = 0; for (const v of F) if (v > m) m = v; if (top) m = top; const y = yieldMPa(); if (m > (max ?? 0)) max = m; if (y && m > 0 && y / m < (sf ?? Infinity)) sf = y / m; }
  own = { M, rev: M.rev, is: { max, sf } }; return own.is;
}
let own = {};
export const isModes = () => ['modal', 'buckle'].includes(S.b?.setup?.analysis);   // the result is a list of shapes without a real size
const gap = () => moved(S.b?.results, S.b?.setup), gapKey = () => gap()?.key;
export const gapName = () => (gap()?.name ?? '').replace('highest stress', 'peak stress');   // the value that number is of
export const gapCase = () => { if (Object.keys(lastLevel(S.b?.results)?.steps || {}).length < 2) return null; const at = S.b.results.change_at || {}, k = gapKey(); return at[k] ?? (k === 'verdict' ? at[S.b.results.sf?.probe] ?? worstCase() : null); };   // the load case that number was read in
export const caseWord = (n) => ({ static: 'Load case 1', preload: 'Bolts tightened' })[n] || n;   // the two steps the solver names itself, in the words of the report (contract.py step_name)
export const inCase = (n) => (n === 'preload' ? 'the step “Bolts tightened”' : `load case ${String(caseWord(n)).replace(/^load case\s+/i, '')}`);   // a case with no name of its own is already called "Load case 2"
export const meshGap = () => gap()?.pct ?? null;   // how far the answer moved between the two meshes, in %
export const lastLevel = (r) => { const L = r?.levels || {}; return L.fine || Object.values(L).at(-1) || null; };
// The load case on screen and the one that decides the verdict; null when there is only one
export const caseOf = (r = S.b?.results) => { const all = Object.keys(lastLevel(r)?.steps || {}), c = S.M?.step; return S.sees === 'checked' && all.length > 1 && all.includes(c) && lastLevel(r).load_cases !== 'in_order' ? c : null; };   // steps that build on each other are one run, not cases
export const worstCase = (r = S.b?.results) => r?.sf?.step ?? r?.sf?.at?.step ?? null;
const ownCase = (k) => S.b?.setup?.probes?.[k]?.step != null;   // a probe that reads one load case keeps that one
function largest(L) {   // each probe where it is largest over the load cases
  const P = { ...L?.probes }, T = Object.values(L?.steps || {}); if (T.length > 1) for (const k in P) if (!ownCase(k)) for (const t of T) if (Math.abs(t[k]) > Math.abs(P[k])) P[k] = t[k]; return P;
}
// The load case the shown value of a probe was read in; null with one case only, or when it is the case on screen, which the card names
export function probeCase(k) {
  const own = S.b?.setup?.probes?.[k]?.step; if (own != null) return own; const r = S.sees === 'checked' ? S.b?.results : null, L = r ? lastLevel(r) : S.head, T = Object.entries(L?.steps || {}).filter(([, t]) => Number.isFinite(t[k])); if (T.length < 2 || (r && caseOf(r))) return null;
  return T.sort((a, b) => Math.abs(b[1][k]) - Math.abs(a[1][k]))[0][0];
}
// The part's own safety factor in one load case. The engine writes the stress it judged in each case (`stress_steps`: places left out are out, the material's own rule is in), so the factors are to each other as those stresses are. null: a result from before it did
function factorIn(sf, L, c) { const J = L?.stress_steps, top = J && Math.max(...Object.values(J)); return sf > 0 && top > 0 && J[c] != null ? (J[c] > 0 ? (sf * top) / J[c] : Infinity) : null; }
// Every load case with its factor, the one closest to what it needs first: [{ step, sf, need, of }]. In an assembly it is that of the part closest to its limit in that case. The pull of the bolts alone is no load case
export function caseFactors() {
  const r = S.sees === 'checked' ? S.b?.results : null, L = r ? lastLevel(r) : S.head, sf = r ? r.sf?.value : S.head?.sf, T = Object.keys(L?.steps || {}).filter((c) => c !== 'preload'); if (T.length < 2 || isFrame() || isModes() || isShaken()) return [];
  const all = T.map((step) => ({ need: required(), ...whole({ sf: factorIn(sf, L, step), max: null, mass: null }, r ? partsOf(r) : L.parts, step), step })); if (sf != null && all.some((x) => factorIn(sf, L, x.step) == null)) return [];
  return all.filter((x) => x.sf != null).sort((a, b) => a.sf / (a.need || 1) - b.sf / (b.need || 1));
}
function ofCase(r, c) {
  if (ownRule(r.sf) && c !== worstCase(r)) { const own = factorIn(r.sf.value, lastLevel(r), c), sf = own ?? lowestDrawn(), n = ofYield(r, c); return { ...n, sf, max: sf > 0 && sf < (own ? Infinity : 10) ? r.sf.strength_MPa / sf : null }; }   // the drawing holds the rule of the material at every point, capped at 10
  return { ...ofYield(r, c), rule: ownRule(r.sf) };
}
const lowestDrawn = () => { let m = null; for (const b of S.M.bodies) if (!mates().some((x) => x.name === b.id)) for (const v of b.fields.sf || []) if (v < (m ?? Infinity)) m = v; return m; };
function ofYield(r, c) {
  const L = lastLevel(r), P = { ...L.probes }, k = r.sf?.probe, reg = S.b.setup?.probes?.[k]?.region; for (const n in P) if (!ownCase(n)) { if (c in L.steps && n in L.steps[c]) P[n] = L.steps[c][n]; else delete P[n]; }
  // the stress that counts leaves out the excluded places, which the drawing's highest value does too; a probe on one region with places left out has no number per case
  const f = factorIn(r.sf?.value, L, c), max = c === worstCase(r) ? r.sf?.stress_MPa : f != null ? L.stress_steps[c] : ['ALL', 'PART'].includes(reg) ? S.M.extremes?.mises?.max?.value : r.sf?.exclude?.length ? null : L.steps[c][k];
  return { level: 'checked', step: c, sf: c === worstCase(r) ? r.sf?.value ?? null : f != null ? f : max > 0 && r.sf?.yield_MPa ? r.sf.yield_MPa / max : null, max: max ?? null, mass: solvedMass(r), probes: P };
}
const quickMass = (h) => { const now = S.b?.setup?.material?.density_t_mm3; return h.mass_kg && now && h.density_t_mm3 ? (h.mass_kg * now) / h.density_t_mm3 : h.mass_kg; };   // a quick result knows the density it was solved with: the material may have changed since
let massPer = null;   // kg per mm³ of the last solved shape, over its density: a drag sends no mass, so its volume and the material of now give it
const rho = () => S.b?.setup?.material?.density_t_mm3 || 1, dragMass = () => (massPer && S.M?.volume ? S.M.volume * massPer * rho() : null);

// The one verdict. state: loading, none, live, refined, stale, checking, pass, fail, nolimit, notproven, untrusted, sample, error, lost
// The quick mesh is too coarse at the peak: the stress can be much higher, so it gives no safety factor. One already below the needed stays, it can only fall
export const rough = (n = numbers()) => n.level === 'live' && !!n.coarse && n.sf != null && n.max != null && !(n.sf < (n.need ?? required()));
export function verdict() {
  if (S.checking) return { ...S.checking, state: 'checking' };
  const b = S.b; if (!b) return S.gone ? { state: 'none', word: 'Not here' } : { state: 'loading', word: 'Loading' };
  const hurt = damaged(); if (hurt) return { state: 'error', word: hurt.file === 'setup.json' ? 'Setup damaged' : 'Dimensions damaged', why: hurt.text };
  const lost = lostFaces(); if (lost.length) return { state: 'lost', word: 'Setup broken', why: lost[0].text };
  if (b.solve?.state === 'failed' && !(b.solve.interrupted && b.results) && !S.checked && !awaits(b.solve.end || b.solve.at) && !S.drag && !changedSince(b.solve.end || b.solve.at)) return !b.solve.interrupted && SLIDES.test(userWhy(b.solve.msg)) ? { state: 'fail', word: 'Fail', why: userWhy(b.solve.msg), slid: true } : { state: 'error', word: b.solve.interrupted ? 'Check interrupted' : 'Check failed', why: b.solve.interrupted ? 'Ratchet or this PC stopped while it ran.' : userWhy(b.solve.msg) || 'The check ended with an error.' };
  const r = b.results, head = act.headline?.(), open = undone(); if (r && !open && !S.heard && !S.checked && !S.head) return { state: 'loading', word: 'Loading' };
  if (S.checked && r?.void && !S.drag && !S.waiting && !open) return noResult(S.b.flags.find((f) => f.void)); if (S.sees === 'live' && voided()) return { ...noResult(voided()), late: !!S.waiting || lagging() || behind() };
  if (S.checked && r && !S.drag && !S.waiting && !open) { const v = M.verdictOf(r, { dfm: b.dfm, setup: b.setup, untrusted: !!b.consistency, sample: !!b.sample_geometry }), n = S.sees === 'checked' ? numbers(true) : whole({ level: 'checked', ...checkedOf(r) }, partsOf(r));   // the checked model may still be loading: a live number never stands under this verdict
    if (v.state === 'nosf') return { state: 'nolimit', word: 'Checked', sf: n.sf, head, v, r }; return { state: { pass: 'pass', fail: 'fail', notproven: 'notproven', untrusted: 'untrusted', sample: 'sample' }[v.state] || 'none', word: { pass: 'Pass', fail: 'Fail', notproven: 'Not proven', untrusted: 'Untrusted', sample: 'Sample bar' }[v.state] || 'Not checked', head, ...(n.body ? { sf: n.sf, need: n.need, of: n.of, body: n.body } : { sf: frameNeed(r)?.sf ?? r.sf?.value ?? null }), v, r }; }
  const n = numbers();
  if (S.sees === 'live' && !open && (n.sf != null || head)) return { state: n.level === 'live' ? 'live' : 'refined', sf: rough(n) ? null : n.sf, rough: rough(n), need: n.need, head, late: !!S.waiting || lagging() || behind(), was: r };
  if (r) return { state: 'stale', word: 'Out of date', why: open?.[1], sf: whole({ sf: r.sf?.value ?? null }, partsOf(r)).sf, head: act.headline?.('stale'), r };
  return { state: 'none', word: open ? 'Not finished' : 'Not checked', why: open?.[1] };
}
export const loading = () => verdict().state === 'loading' || (!!S.checked && S.sees !== 'checked' && pulling);   // the part was just opened: whether its result still counts, or the picture of it, is on the way
export const isJudged = () => !!verdict().v || numbers().level === 'checked';   // the verdict stands on the checked result, also while its picture is still loading
const awaits = (t) => S.waiting && !(S.events.get(S.waiting)?.time <= String(t));   // a live answer is on its way to a change made after t. One to a change from before t says nothing new: the check that ended then keeps the word
const changedSince = (t) => { const e = S.hist.at(-1); return !!(e && t && e.time > String(t).slice(0, 19)); };
export const building = () => !!(S.M && (S.waiting || S.coming) && !S.drag && !S.compare) && (Object.keys(S.dims).some((k) => Math.abs((S.dims[k] ?? 0) - (S.shown[k] ?? 0)) > 1e-9) || (Object.keys(S.events.get(S.waiting || S.coming)?.after?.files || {}).length > 0 && (S.head?.event || 0) < (S.waiting || S.coming)));   // the shape on screen is still the one before the last change
// what became of the size that was typed last, in words: S.took is { dim, v }. '' when it is another one, or when it did not work (then the reason stands there)
export function tookWords(dim) {
  const t = S.took; if (!t || t.dim !== dim || S.drag) return ''; const sent = S.making === dim || S.waiting === -1; if (S.failed || S.bad || (!sent && Math.abs((S.dims[dim] ?? NaN) - t.v) > 1e-6)) { S.took = null; return ''; }
  if (sent) return 'Taken. The part is being changed.'; if (solvable() ? building() : Math.abs((S.shown[dim] ?? t.v) - t.v) > 1e-9 && performance.now() - t.at < 60000) return 'Taken. The part is being rebuilt.'; if (S.waiting || S.coming) return 'The part is rebuilt. Its new result is on the way.';
  if (!t.done) { t.done = true; setTimeout(() => { if (S.took === t) { S.took = null; emit(); } }, 4000); } return 'Done.';
}
const lagging = () => !!S.drag && Object.keys(S.dims).some((k) => Math.abs((S.dims[k] ?? 0) - (S.shown[k] ?? 0)) > 1e-9);
// a change that is in effect came after the live numbers were solved: they are of the setup before it, also when nothing solves it now (a check runs, or the live solve gave up)
export const behind = () => S.sees === 'live' && !!S.head && S.hist.some((e) => e.id > (S.head.event || 0) && S.inEffect.includes(e.id) && (Object.keys({ ...e.before?.params, ...e.after?.params }).length || e.after?.files || ((e.before?.setup || e.after?.setup) && !onlyWish(e))));
export const lostFaces = () => S.b?.lost_faces || [];
export const damaged = () => (S.b?.damaged || []).find((d) => 'good' in d);   // a setup or dimensions file nobody can read any more (events.damaged): nothing is solved until it is whole again
const soFar = (at) => { const s = Math.round((Date.now() - Date.parse(at)) / 1000); return !(s >= 10) ? '' : ` ${s < 90 ? `${s} s` : `${Math.floor(s / 60)} min`} so far.`; };   // of a wait, from 10 s on
export const seekingTouch = () => { const b = S.b, n = b?.props?.solids; return b?.step_export?.state === 'running' && n > 1 && !b.solids && !b.setup?.part_solid ? `This file has ${n} solids. Looking for where they touch.${soFar(b.step_export.at)}` : ''; };   // the shape stands, but what is asked about its solids comes later
export const noPicture = () => (S.M || isFrame() || !S.b ? '' : S.b.step_export?.state === 'running' ? `Drawing the shape.${soFar(S.b.step_export.at)}` : S.b.step_export?.state === 'failed' ? userWhy(S.b.step_export.msg) : S.b.faces?.length && !S.b.viz?.length ? 'This shape cannot be shown. Export it again as one clean solid.' : '');   // why the middle of the page is empty
export const lostSteps = () => { const d = (S.b?.damaged || []).find((x) => x.missing); return d && kept(`lost-${S.pid}`, '') !== JSON.stringify(d.missing) ? d : null; };   // history entries nobody can read any more: said until you hide it
export const inRun = () => !!S.checking && !S.judging;   // a check that was asked for: it reads the setup it began with, so a change of the setup waits for it or ends it
export const lightening = () => !!S.checking && S.b?.solve?.mode === 'topology';   // material is being taken away, then the new shape is checked
export const forecast = () => (S.draft || S.drag || S.typing || S.waiting === -1 || building() ? null : S.b?.estimate) || null;   // how long a check takes: of the setup and the shape on screen, or nothing while they are being changed
export const canCheck = () => !!S.b?.setup && !S.bad && !damaged() && !lostFaces().length;   // also while the quick numbers are on their way: a button that goes grey under the pointer loses the click without a word

// ---------------------------------------------------------------- the model on screen
let blendRun = 0;
async function moveTo(positions, stress, dims, ms = 220) {   // from the shape on screen to the new one of the same mesh structure
  const run = ++blendRun, M = S.M, step = blend(M, positions, stress), from = { ...S.shown }, t0 = performance.now(); let k = calm.matches || document.hidden ? 1 : 0;
  for (;;) {
    const e = 1 - (1 - k) ** 3; step(e); for (const n in dims) S.shown[n] = (from[n] ?? dims[n]) + (dims[n] - (from[n] ?? dims[n])) * e; act.moved?.();
    if (k >= 1) break; await new Promise(requestAnimationFrame); if (run !== blendRun || S.M !== M) return false; k = Math.min(1, (performance.now() - t0) / ms);
  }
  emit(); return true;
}
let pulling = false, again = null, waits = false;   // waits: the pull under way has not asked for the picture yet, so it brings the newest one
const arrived = () => { if (S.coming) { S.coming = 0; emit(); } };   // S.coming: the change whose result is ready and whose picture is on its way
async function pull(what) {   // what: 'live' or 'checked'. One at a time; a newer wish replaces the waiting one
  if (isFrame()) return drawFrame();
  if (undone() || (what === 'live' && !solvable())) return;   // left over from a setup that could be solved
  if (pulling) { if (!(again === 'checked' && S.checked && !S.drag)) again = what; return; } pulling = true;   // the checked result stays the wish while it is of this shape
  try {
    if (what === 'checked') { waits = true; try { await reading; } finally { waits = false; } blendRun++; if (S.b?.results?.void) return await pullVoid(); if (await act.checkedSet?.()) { S.shown = { ...defaults(), ...S.dims }; const kg = S.b?.results && solvedMass(S.b.results); if (kg && S.M?.volume) massPer = kg / S.M.volume / rho(); return emit(); } if (isModes()) return; }   // the result with all its frames (sets.js)
    const topo = S.M?.topology, buf = await api.block(what === 'checked' ? `?level=checked` : topo ? `?topology=${topo}` : ''); arrived();
    if (buf) {   // a read under way may still bring the setup this result is of
      const s = parse(buf), h = s.head, other = () => (h.analysis ?? 'static') !== (S.b?.setup?.analysis ?? 'static'); if (h.frames || other()) await reading; if (other()) return; const dims = { ...defaults(), ...(h.params || (what === 'checked' ? S.dims : {})) };
      if (what === 'live' && S.checked && !h.drag && !S.drag) return;   // the checked surface of the same shape is the better one
      act.sheetBack?.(); const first = S.sees !== 'live' && S.sees !== 'checked', like = !S.compare;
      S.head = what === 'live' ? h : S.head; S.sees = what; if (h.mass_kg) massPer = null;
      if (S.drag && !h.drag && S.prev) S.prev = { ...numbers(true), dims: S.prev.dims };   // the better numbers of the shape the drag began with came in late: compare with those
      if (!h.frames || voided()) act.oneSet?.(); if (voided()) { if (s.triangles || like) { blendRun++; if (s.triangles) S.M = plainOf(s); else blend(S.M, s.positions, null)(1); S.shown = dims; } blank(); } else if (h.frames) { const still = act.liveSet(s); if (still) moveTo(still, null, dims); else { blendRun++; S.shown = dims; } } else if (s.triangles) { blendRun++; const N = plainOf(s); setField(N, 'stress', s.stress); if (s.fatigue_n) setField(N, 'fatigue_n', s.fatigue_n); N.topology = h.topology; S.M = N; S.shown = dims; if (what === 'checked') await fineFields(); } else if (like) moveTo(s.positions, s.stress, dims).then((done) => { if (done && s.fatigue_n) setField(S.M, 'fatigue_n', s.fatigue_n); if (done && h.mass_kg && S.M?.volume) massPer = quickMass(h) / S.M.volume / rho(); });
      if (h.mass_kg && S.M?.volume) massPer = quickMass(h) / S.M.volume / rho();
      if (S.drag && S.bad && !S.drag.sent) S.bad = null;
      act.arrived?.(h, first); emit();
    }
  } finally { pulling = false; if (!again) arrived(); if (again) { const w = again; again = null; pull(w); } }
}
const plainOf = (s) => (s.head.frames ? bodiesOf(s) : bodies({ ...s, names: mates().map((m) => m.name) }));
function blank() { if (!S.M) return; for (const b of S.M.bodies) { b.fields = {}; b.disp = null; } S.M.topology = null; S.M.rev++; S.deform = S.playing = false; }   // the shape alone. No topology: the next result comes whole
async function pullVoid() {   // a full check whose numbers mean nothing: its shape, without colours
  const buf = await api.block('?level=checked'), s = buf && parse(buf); act.oneSet?.(); if (s?.triangles) S.M = plainOf(s); else { const r = S.M ? null : await api.get(api.fileUrl('viz/cad.json')); if (r?.ok && r.data?.vertices) S.M = cadOf(r.data); }
  S.sees = 'checked'; S.shown = { ...defaults(), ...S.dims }; blank(); emit();
}
async function fineFields(tag = 'fine') {   // the checked result also has the displacement and the other fields; each load case and each mode has its own file
  const r = await api.get(api.fileUrl(`viz/${encodeURIComponent(tag)}.json`)); if (!r.ok || !r.data?.vertices) return;
  const M2 = ofViz(r.data); if (M2.bodies.length) { M2.topology = S.M?.topology; S.M = M2; }
}
let cadStamp = null;
const solidsUsed = () => { const s = S.b?.setup, k = s?.part_solid; return S.b?.solids && k ? [[k, 'part'], ...mates().filter((m) => !m.step && m.solid).map((m) => [m.solid, m.name])] : null; };   // which body each solid of the STEP is, once that is said
cadNames((n) => { const k = solidsUsed()?.find(([, b]) => b === n)?.[0]; return k && S.b.solids.solids.find((x) => x.solid === k)?.name; });
const cadOf = (d) => { const L = solidsUsed(); return ofViz(d, undefined, L && new Map(L.reverse().flatMap(([k, n]) => (S.b.solids.solids.find((x) => x.solid === k)?.faces || []).map((f) => [f, n])))); };
const solved = () => (S.sees === 'live' || S.sees === 'checked') && (S.checked || !undecided(S.b?.setup));   // a result is on screen, and not one of parts that are one file again
async function pullCad() {   // before the first solve there is only the shape
  const st = [S.b?.viz_stamp?.['viz/cad'] ?? S.b?.viz_stamp, solidsUsed()]; if (solved() || !S.b?.viz?.includes('cad') || S.sees === 'cad' && JSON.stringify(st) === cadStamp) return; cadStamp = JSON.stringify(st);
  const r = await api.get(api.fileUrl('viz/cad.json')); if (!r.ok || !r.data?.vertices || solved()) return;
  S.M = cadOf(r.data); S.sees = 'cad'; S.head = null; S.shown = { ...S.dims }; emit(); pullMates();
}
const mates = () => S.b?.setup?.mating_parts || [], drawn = new Map();
async function pullMates() {   // a second part is drawn from its own file until a result shows them all
  if (S.sees !== 'cad') return; const names = mates().map((m) => m.name); if (S.M?.bodies.some((b) => b.id !== 'part' && !names.includes(b.id))) S.M = { ...S.M, rev: S.M.rev + 1, bodies: S.M.bodies.filter((b) => b.id === 'part' || names.includes(b.id)) };
  for (const m of mates()) {
    if (!m.step) continue; const k = JSON.stringify([S.pid, m.name, m.step]); if (!drawn.has(k)) drawn.set(k, api.part(`/shape?name=${encodeURIComponent(m.name)}`)); const r = await drawn.get(k);
    if (!r.ok) { drawn.delete(k); act.say(api.why(r)); continue; } if (S.sees === 'cad' && S.M && !S.M.bodies.some((b) => b.id === m.name)) { S.M = join(S.M, m.name, r.data); act.grew?.(); }
  } emit();
}
let drawnAs = '';
function drawFrame() {   // a frame's model comes from its setup, its colours from the checked result
  const r = S.checked && S.b.results?.analysis === 'frame' ? S.b.results : null, k = JSON.stringify([S.b.setup?.frame, r && S.checked.version]); S.sees = r ? 'checked' : S.b.setup?.frame ? 'cad' : null; if (k !== drawnAs) { drawnAs = k; const M = frameModel(S.b.setup, r); S.M = M.bodies.length ? M : null; } emit();
}
const defaults = () => Object.fromEntries(S.rows.map((r) => [r.name, r.default]));

// ---------------------------------------------------------------- reading the part
const known = (d) => !reading && !!d.stamp && S.b?.stamp === d.stamp;   // the part has not changed on disk since it was read here (studio.py, stamp)
let reading = null, readAgain = false;   // reading: the promise of the read under way; it ends with the last one asked for
function readPart() { if (reading) { readAgain = true; return reading; } return reading = readNow(); }
let writes = 0;   // act.wrote(): a setup was saved here: a read that was already under way knows the one before it, and does not put it back
async function readNow() {
  const n = writes, r = await api.part(); reading = null;
  if (r.ok && n !== writes) readAgain = true; else if (r.ok) { S.b = r.data; if (!S.b.results && S.b.earlier) Object.assign(S.b, S.b.earlier.results.analysis ? { results: S.b.earlier.results, flags: S.b.earlier.flags } : {}); if (S.b.flags?.some((f) => f.void)) { const { analysis, volume_mm3, levels = {} } = S.b.results || {}; S.b.results = { analysis, volume_mm3, pass: false, void: true, levels: levels?.fine?.mass_kg ? { fine: { mass_kg: levels.fine.mass_kg } } : {} }; } S.gone = false; leave(); remember(); if (isFrame()) drawFrame(); else if (!solved()) { if ((S.had || S.checked) && solvable() && !S.waiting) { if (!(waits && S.checked)) pull(S.checked ? 'checked' : 'live'); } else { pullCad(); pullMates(); } } act.partRead?.(); emit(); } else if (r.status === 404) { S.gone = true; emit(); }
  if (r.ok || !S.b) S.cannot = r.ok || r.status === 404 ? '' : api.why(r);   // why the page has no part to show yet: begin() asks again
  if (readAgain) { readAgain = false; return readPart(); }
}
const madeBy = () => (S.sees === 'checked' ? S.b.results : S.sees === 'live' ? S.head : S.b.setup)?.analysis ?? 'static';   // the analysis the numbers and colours on screen were solved for, as their level says
const leave = () => { const open = undone(); if (open) S.waiting = 0; else if (isFrame() || madeBy() === (S.b.setup?.analysis ?? 'static')) return; if (S.sees === 'live' || S.sees === 'checked') S.sees = null; };   // they belong to a setup that is not finished any more, or to another analysis: only the shape stays
export const setupKey = () => JSON.stringify([S.b.setup?.loads, S.b.setup?.steps, S.b.setup?.bcs, S.b.setup?.material]);   // what a safety factor hangs on besides the shape
function remember() {   // the checked number of each step, for History: the server keeps only the last result
  const r = S.b.results?.void ? { value: 0 } : S.b.results?.sf; if (!S.checked || !Number.isFinite(r?.value) || S.waiting || undone()) return; const k = `checked:${S.pid}`, all = kept(k, {}); const v = verdict(), one = S.b.results.void ? { state: 'void' } : { sf: v.sf, state: v.state, word: v.word, head: act.headNum(v).replace(/^SF /, '') }; if (one.sf > 0 && v.state !== 'checking') keep(`check:${S.pid}`, { sf: one.sf, dims: { ...S.dims }, of: setupKey() }); if (v.state === 'checking' || all[S.at]?.sf === one.sf && all[S.at]?.state === one.state && all[S.at]?.head === one.head) return; all[S.at] = one; keep(k, all);
}
async function readDims() {
  const r = await api.part('/dims'); if (!r.ok) { S.rows = []; emit(); return; }
  const had = S.rows, first = !S.dimsRead; S.rows = r.data.dims; S.dimsRead = true; for (const d of had) if (!S.rows.some((x) => x.name === d.name)) { delete S.dims[d.name]; delete S.shown[d.name]; }
  for (const d of S.rows) { if (S.drag?.dim !== d.name && !S.ai.moving?.dims.includes(d.name) && !(S.bad?.dim === d.name) && S.size?.name !== d.name) S.dims[d.name] = d.value; if (!(d.name in S.shown)) S.shown[d.name] = first ? d.value : d.default; } emit();   // a dimension that came with an edit: the model on screen does not have it yet
}

// ---------------------------------------------------------------- history: the steps, and which one the part stands at (events.py, _stacks)
const isStep = (e) => e.status === 'done' && !('of' in e) && !('undo' in e) && !('to' in e) && Object.keys({ ...e.before, ...e.after }).length > 0;
function rebuild() {
  const at = new Map([[0, []]]), fwd = new Map(); let st = []; const steps = [];   // fwd: the step that came after each one on the way taken last, for Redo
  for (const e of S.events.values()) {
    if (e.status !== 'done' || !Object.keys({ ...e.before, ...e.after }).length) continue;
    const back = 'to' in e || ('undo' in e && e.undo === st.at(-1)); st = 'to' in e ? at.get(e.to) || [] : 'undo' in e ? st.filter((i) => i !== e.undo) : [...st, e.id]; at.set(e.id, st); for (let i = isStep(e) ? st.length - 1 : 0; i < st.length; i++) fwd.set(st[i - 1] || 0, st[i]); if (isStep(e)) steps.push(e);
    const x = back && e.result?.ok ? S.events.get(st.at(-1)) : null; if (x && !x.result?.ok) x.result = { ...e.result };   // solved again after going back to it: a step that has no numbers of its own gets these
  }
  S.inEffect = st; S.at = st.at(-1) || 0; S.hist = steps; S.stacks = at; S.fwd = fwd;
}

// ---------------------------------------------------------------- a drag: only the newest value is worked on, never another before the last answer or 200 ms
let asked = null, sentAt = 0, answered = true, sendTimer = 0;
function sendDrag() {
  const g = S.drag; if (!g || !g.live) return; const v = S.dims[g.dim]; if (v === asked) return;
  const left = answered ? 0 : 200 - (performance.now() - sentAt); if (left > 0) { clearTimeout(sendTimer); sendTimer = setTimeout(sendDrag, left); return; }
  asked = v; answered = false; sentAt = performance.now(); g.sent = true;
  api.send('/drag', { params: { [g.dim]: v } }).then((r) => { if (r.ok || S.drag !== g) return; if (r.status === 409) { g.live = false; act.say(api.why(r), { label: 'Stop the check', todo: 'stopCheck' }); } else if (r.status === 422) { S.bad = { dim: g.dim, last: S.shown[g.dim], value: v, why: api.why(r) }; emit(); } else answered = true; });   // nothing will answer a failed send: the next one need not wait
}
const wake = () => { answered = true; sendDrag(); };
const before = () => { S.prev = { ...numbers(true), dims: { ...S.dims } }; S.fitTop = null; if (!S.draft) S.problems = []; };

// ---------------------------------------------------------------- what the server says
export const from = {
  connected(on) { S.connected = on; if (on) S.problems = S.problems.filter((x) => x !== api.OFF.data.error); emit(); },
  hello(d) {
    const first = !S.page; S.page = d.page; from.state(d); S.helloId = d.last_id; if (S.drag) act.cancelDrag(); if (S.b) { if (!(first && known(d))) readPart(); readDims(); }
  },
  state(d) { S.pending = d.pending; S.undo = d.undo; S.locks = d.locks; S.ai.paused = d.paused; S.update = d.update; emit(); },
  change(e) {
    S.heard = Math.max(S.heard || 0, e.id);
    if ('of' in e) { const o = S.events.get(e.of); if (o) { if ('status' in e) o.status = e.status; if ('result' in e) o.result = e.result; if (S.waiting === e.of && e.result && e.result.ok != null) { S.waiting = 0; if (S.ai.moving?.id === e.of) setTimeout(() => { if (S.ai.moving?.id === e.of) { S.ai.moving = null; S.ai.now = null; emit(); } }, 1800); } } }
    else S.events.set(e.id, { ...e });
    if (e.closes && S.events.has(e.closes)) S.events.get(e.closes).status = 'approved';
    rebuild(); const fresh = e.id > S.helloId;
    if (fresh && !('of' in e) && e.status === 'done') {
      const P = { ...e.before?.params, ...e.after?.params }, ks = Object.keys(P);
      if (ks.length || e.after?.files || ((e.before?.setup || e.after?.setup) && !onlyWish(e))) { if (solvable(setupAfter(e)) && !faceless(shown())) S.waiting = e.who === 'engine' ? 0 : e.id; else { S.waiting = 0; S.sees = S.sees === 'cad' ? 'cad' : null; } clearTimeout(act.waitT); act.waitT = setTimeout(() => { if (S.waiting === e.id && !S.events.get(e.id)?.result) return; S.waiting = 0; emit(); }, 60000); }
      if (e.before?.process || e.after?.process) readPart();
      if (e.who === 'user' && ks.length) told(stepWords(e)); if ('lock' in e) told(e.what);
      if (ks.length) { if (e.who !== 'user' && ks.every(rowOf)) aiMoves(e, ks); else if (e.who !== 'user' && isEdit({})) readDims().then(() => { if (!ks.every(rowOf) || S.at !== e.id) return; for (const k of ks) S.dims[k] = e.before?.params?.[k] ?? rowOf(k).default; aiMoves(e, ks); }); else { if (e.who === 'user') { S.ai.moving = null; S.ai.now = null; } readDims(); } }
    }
    emit();
  },
  live(h) {
    if (h.level === 'checked') { S.checked = h.version ? h : null; if (h.version) { S.waiting = 0; S.failed = false; if (!known(h)) readPart(); pull('checked'); } else if (S.sees === 'checked' && S.head && !S.drag) emit(); return emit(); }
    if (h.drag && !S.drag && !S.waiting) return; if (S.checked && !h.drag && !S.drag && !S.waiting) { S.head = h; return; }
    if (h.drag) wake(); if (S.bad && h.drag && S.bad.value !== S.dims[S.bad.dim]) S.bad = null;   // while the pointer rests on the value that failed, this is the late answer for one before it
    if (!h.drag && h.level === 'refined' && (!S.waiting || (h.event || 0) >= S.waiting)) { S.waiting = 0; if (S.ai.moving) { S.ai.moving = null; S.ai.now = null; } }
    if (!h.drag && h.areas && S.b && (h.event || 0) >= S.waiting) { S.b.areas = h.areas; S.b.lost_faces = []; }   // it was solved, so nothing is lost
    S.had = h; S.failed = false; pull('live'); S.coming = pulling && !h.drag && S.head ? h.event || 0 : 0;
  },
  trouble(d) {   // the shape or the solve did not work out: the model stays the last one that did
    if (d.stopped) { const old = building(); S.waiting = S.coming = 0; S.failed = 'You stopped the solve. Press Check, or change something.'; S.ai.moving = null; S.ai.now = null; readDims(); return old ? act.say('Stopped. The model still shows the shape before your change.', S.undo ? { label: 'Undo the change', todo: 'undo' } : null) : emit(); }
    if (d.drag) { wake(); if (!S.drag) return; }
    const ks = Object.keys(d.params || {}), dim = S.drag?.dim || ks[0]; S.waiting = 0; S.failed = d.error || true; S.ai.moving = null; S.ai.now = null;
    if (SLIDES.test(d.error)) return emit();   // not the fault of the shape or of the size that changed: the numbers beside the model say it (ui/readout.js)
    if (!d.drag && / is gone\.$| cannot follow the new shape: /.test(d.error)) { readDims(); readPart().then(() => { if (!lostFaces().length) act.say(d.error); }); return emit(); }   // the card of the lost face says it, and opens it
    if (d.again) d.error = `${d.error} It was tried twice.`;   // the server asked again by itself before it said so (studio.py, _again)
    if (!d.drag && dim && isEdit(rowOf(dim))) { readDims().then(() => { if (S.dims[dim] !== d.params[dim]) act.refuse(dim, d.error, S.dims[dim]); else { S.bad = { dim, last: S.shown[dim] ?? rowOf(dim)?.default, value: d.params[dim], why: d.error, over: true }; emit(); } }); return emit(); }
    if (d.drag && d.params?.[dim] !== S.dims[dim]) return; if (dim && rowOf(dim)) S.bad = { dim, last: S.shown[dim], value: d.params?.[dim], why: d.error, over: !d.drag }; else act.say(d.error); if (!d.drag) readDims(); emit();
  },
  check(d) {
    S.heard = true;   // the first look of the server at the part ends with this, so a result that still counts was said before it
    if (d.state !== 'idle') { const was = S.checking?.state; const said = S.checking?.label; S.checking = d; if (was !== d.state || (d.state === 'queued' && said !== d.label)) readJobs(); if (said !== d.label && S.b?.solve?.mode === 'size') triedNow(); return emit(); }
    if (asking) { early = { of: S.checking }; return; }   // the server clears the last run away before it writes the new one: idle in between is not the end of the check that was just asked for
    const run = S.checking, end = () => { if (S.checking === run) ended(); }; if (!run && known(d)) return end(); readPart().then(end, (e) => { end(); throw e; });   // the old result never stands there between the end of the check and the reading of its answer
  },   // idle comes again when the run writes how it ended (studio.py check: "stamp"), a moment after its process is gone
  part() { readPart(); readDims(); readJobs(); },
  agent(d) { S.ai.seen = d; if (d.at && Date.now() / 1000 - d.at > 90) return emit(); if (d.face) S.ai.point = { face: d.face, text: d.msg }; else if (d.tool === 'set_status') S.ai.point = null; else if (d.tool === 'mark_face') readPart(); S.ai.now = d.msg || d.tool; clearTimeout(act.nowT); act.nowT = setTimeout(() => { S.ai.now = null; emit(); }, d.done ? 6000 : 90000); emit(); },
};
// The shapes a running search has tried so far; only they are taken over, the part stays as it is on screen
async function triedNow() { const b = S.b, r = await api.part(); if (r.ok && S.b === b && r.data.size) { b.size = r.data.size; emit(); } }
function ended() { const was = S.checking; S.checking = null; S.judging = false; if (was) readJobs(); remember(); looked(); emit(); }   // the answer was read while the check still counted as running, so its number is kept only now
function looked() {   // a finished check shows its stress: the card that was open when it was asked for closes. A card opened since, or something being changed, stays
  const L = S.look; if (!L || !S.checked) return; S.look = null; if (S.mode === 'loads' && S.auto && S.sel === L.sel && !S.draft && !S.picking && !S.face) { S.sel = null; S.mode = 'shape'; S.auto = false; emit(); }
}
const told = (t) => { S.ai.told = [t, ...S.ai.told].slice(0, 10); };
function aiMoves(e, ks) {   // somebody else's change is a drag by them: the label and the handle go first, the model follows when it is solved
  if (S.drag) act.endDrag(); const k = ks[0], a = e.before?.params?.[k] ?? rowOf(k).default, z = e.after?.params?.[k] ?? rowOf(k).default; before();
  S.ai.moving = { dim: k, dims: ks, from: a, to: z, why: e.reason, what: e.what, who: e.who, id: e.id, at: performance.now() }; S.selDim = k; S.bad = null; S.ai.now = e.who === 'ai' ? `Changing ${rowOf(k).label.toLowerCase()}` : S.ai.now;
  const to = Object.fromEntries(ks.map((n) => [n, e.after?.params?.[n] ?? rowOf(n).default])), f = Object.fromEntries(ks.map((n) => [n, S.dims[n]])), t0 = performance.now(), mv = S.ai.moving;
  const go = () => { if (S.ai.moving !== mv) return S.drag ? 0 : readDims(); const q = calm.matches ? 1 : Math.min(1, (performance.now() - t0) / 450), s = q * q * (3 - 2 * q); for (const n of ks) S.dims[n] = f[n] + (to[n] - f[n]) * s; act.moved?.(); emit(); if (q < 1) requestAnimationFrame(go); else readDims(); }; go();
  if (!solvable() || e.who === 'engine') setTimeout(() => { if (S.ai.moving === mv) { S.ai.moving = null; emit(); } }, 1600);   // a run of Ratchet that changed the part has checked it: no live result follows
}
export const opening = () => solvable() && !S.waiting && !S.head && !S.checked && !S.failed && S.connected === true;   // the part was just opened: its first live result is on the way
const solvable = (s = shown()) => !isFrame() && ['static', 'modal', 'buckle', 'thermal', 'thermal_stress'].includes(s?.analysis ?? 'static') && !missing(s) && !fullOnly(s);   // the server solves it after every change (studio.py, solvable)
const fullOnly = (s) => !!s?.preload || Object.values(s?.nonlinear || {}).some(Boolean) || [s?.material, ...(s?.mating_parts || []).map((p) => p.material)].some((m) => m?.hyperelastic);   // only a full run solves these (views.py, update)
const onlyWish = (e) => { const K = Object.keys({ ...e.before?.setup, ...e.after?.setup }); return K.some((k) => k === 'topology' || k === 'optimize') && K.every((k) => ['topology', 'optimize', 'probes'].includes(k)); };   // what the next shape should be: the numbers on screen stay true (events.py, setup_kept_since)
const setupAfter = (e) => { const s = { ...S.b?.setup, ...e.after?.setup }; for (const k in e.before?.setup) if (!(k in (e.after?.setup || {}))) delete s[k]; return Object.keys(s).length ? s : null; };   // an event holds only the parts that changed
let parts = null; const readParts = () => (parts ||= api.get('/api/parts').then((r) => { if (r.ok) { S.parts = r.data; emit(); } }));   // building the list slows the page's own first requests: it is read once, 3 s after the page is up, or as soon as the parts menu or the search opens
async function readJobs() { const r = await api.get('/api/jobs'); if (r.ok && r.data) { S.jobs = r.data.jobs || []; emit(); } }

// ---------------------------------------------------------------- what the user does
// A check the page started by itself (S.judging) gives way to the next change; one that was asked for keeps the setup until it is stopped
const giveWay = async (asked) => { if (!S.checking || !(asked || S.judging)) return; for (let i = 0; S.checking && i < 100; i++) { if (i % 10 === 0) await api.send('/solve/stop', {}); await new Promise((r) => setTimeout(r, 50)); } };   // asked again: it may not have started yet
let asking = 0, early = null;   // early: what stood there when the server said idle while the answer to a click was still on its way
const STARTS = ['/solve', '/lighten', '/lightest'];
const ask = async (path, body, o = {}) => {
  if (!STARTS.includes(path)) return askNow(path, body, o); asking++; let r; try { r = await askNow(path, body, o); } finally { asking--; }
  if (early && !asking) { const run = early.of, over = () => readPart().then(() => { if (S.checking !== run) return; if (S.b?.solve?.state === 'running') setTimeout(over, 1500); else ended(); }); early = null; if (r.ok) setTimeout(over, 1500); }   // nothing came since: it was over before the answer to the click
  return r;
};
const askNow = async (path, body, o = {}) => { if (path === '/undo' || (path === '/setup' && !body.check_only)) await giveWay(); if (path === '/setup') return saveSetup(body); const r = await api.send(path, body); if (!r.ok && !o.quiet) act.say(api.why(r), r.status === 409 && (S.checking || /solve is (already )?running/i.test(api.why(r))) && !S.b?.newer && !S.b?.script_held ? { label: 'Stop the check', todo: 'stopCheck' } : null); return r; };
// A setup goes out with the name of the one its edit began with. When another window saved in between, nothing is written: both are shown and you choose (ui/notice.js)
async function saveSetup(body) {
  const r = await api.send('/setup', { ...body, based_on: S.draft ? S.base : S.b.setup_key ?? null }), d = r.data; if (r.ok && d.saved) S.base = S.b.setup_key = d.setup_key;   // a question alone (check_only) saves nothing and names none
  if (r.status === 412) { S.clash = { key: d.setup_key, theirs: d.setup, mine: body.setup, lines: d.lines }; emit(); } return r;
}
// A size that did not reach Ratchet stays in its field with the reason, and one press sends it again
function unsent(dim, v, back, r) { const text = fmtDim(dim, v), why = api.why(r); if (isEdit(rowOf(dim))) { S.dims[dim] = v; act.refuse(dim, why, back); } S.dims[dim] = back; S.refused = { ...(S.refused?.dim === dim ? S.refused : { dim, text, why }), v }; act.say('The new size was not saved.', { label: 'Try again', todo: 'sendAgain' }); }
export const act = {
  moreFlags() { S.allFlags = !S.allFlags; emit(); },   // the full text of what the engine doubts
  // dimensions
  beginDrag(dim) {
    if (S.making) return; if (S.mode === 'loads') { S.mode = 'shape'; S.auto = false; } if (S.size) act.dropSize(); S.refused = null; S.took = null;
    if (S.compare) act.compareOff(); if (S.ai.moving) { S.ai.moving = null; S.ai.now = null; }
    clearTimeout(sendTimer); before(); asked = S.dims[dim]; answered = true; S.drag = { dim, from: S.dims[dim], live: solvable() && !rowOf(dim)?.fresh && (S.update ?? 'live') === 'live', sent: false }; S.selDim = dim; S.bad = null; S.playing = false; S.typing = null; emit();
  },
  dragTo(dim, v) {
    const r = rowOf(dim); if (!r || !S.drag) return; const x = +(Math.round((Math.max(r.min, Math.min(r.max, v)) - r.min) / r.step) * r.step + r.min).toFixed(6); if (x === S.dims[dim]) return;
    S.dims[dim] = x; act.moved?.(); emit(); sendDrag();
  },
  async endDrag(reason = '') {
    const g = S.drag; if (!g) return; clearTimeout(sendTimer); const v = S.dims[g.dim], own = isEdit(rowOf(g.dim)); if (S.bad && own) { const why = S.bad.why; S.drag = null; if (g.sent) api.send('/drag', { cancel: true }); return act.refuse(g.dim, why, g.from); } if (S.bad) { emit(); return; }
    S.drag = null; if (v === g.from && !g.sent) return emit();
    if (v !== g.from && solvable()) S.waiting = -1; if (own) { S.making = g.dim; S.madeFrom = g.from; } emit(); const e = act.editOf(g.dim, g.from, v), r = e ? await ask('/edit', { ...e, reason }) : await ask('/dims', { params: { [g.dim]: v }, reason }); S.making = null; if (!r.ok) S.took = null;
    if (S.waiting === -1) S.waiting = r.ok && r.data.event ? r.data.event.id : 0;
    if (r.ok && S.head?.event >= S.waiting && S.head?.level === 'refined') S.waiting = 0;
    if (own && !r.ok) { if (g.sent) api.send('/drag', { cancel: true }); if (r.status === 422) return act.refuse(g.dim, api.why(r), g.from); if (r.status === 409) { S.dims[g.dim] = g.from; return emit(); } return unsent(g.dim, v, g.from, r); }
    if (r.status === 422) { S.bad = { dim: g.dim, last: g.from, value: v, why: api.why(r), over: true }; S.toast = null; } if (!r.ok) { if (g.sent) api.send('/drag', { cancel: true }); if (r.status !== 409) S.dims[g.dim] = g.from; if (r.status !== 409 && r.status !== 422) return unsent(g.dim, v, g.from, r); } emit();
  },
  sendAgain() { const x = S.refused; if (x?.v == null) return; S.refused = S.toast = null; return act.setDim(x.dim, x.v); },
  cancelDrag() { const g = S.drag; if (!g) return; clearTimeout(sendTimer); S.drag = null; S.bad = null; S.dims[g.dim] = g.from; if (g.sent) api.send('/drag', { cancel: true }); act.dropGrip?.(); emit(); },
  setDim(dim, v) { if (!Number.isFinite(v) || v === S.dims[dim]) return emit(); if (S.making) return act.say('The last change of the part is still being made.'); act.beginDrag(dim); S.drag.live = false; const r = rowOf(dim); S.dims[dim] = isEdit(r) ? v : Math.max(r.min, Math.min(r.max, v)); act.moved?.(); S.took = { dim, v: S.dims[dim], at: performance.now() }; return act.endDrag(); },   // a typed size is taken as it is, also between two steps of the slider
  goBackTo() {
    const b = S.bad, g = S.drag; if (!b) return; S.bad = null; const v = b.last; S.dims[b.dim] = v; S.drag = null;
    // over, and the part has the size (only its result is missing): it goes back too
    if (b.over) { emit(); return readDims().then(() => { const e = S.events.get(S.at); if (isEdit(rowOf(b.dim)) && S.dims[b.dim] === b.value && b.dim in { ...e?.after?.params }) return act.undoOnce(); }); }
    if (g && v === g.from) { api.send('/drag', { cancel: true }); return emit(); } S.drag = g || { dim: b.dim, from: NaN, sent: true }; act.endDrag();
  },
  typeDim(dim) { if (S.locks.includes(dim)) act.say(`${rowOf(dim)?.label} is locked for the AI. You can still change it.`); S.typing = dim; S.selDim = dim; emit(); },
  typed(dim, text, here = false) {   // here: in the row of the dimension, where the reason stands beside a value that is not taken
    if (S.typing !== dim) return; S.typing = null; S.refused = null; const no = (why) => { S.refused = { dim, text, why }; if (!here) act.say(why); emit(); }; const r = rowOf(dim), [u, k] = dimUnit(r), x = typed(text, u), v = x.v / k; if (x.why) return no(x.why); if (x.v == null || !r || v === S.dims[dim] || String(text) === fmtDim(dim, S.dims[dim])) return emit();
    if (!isEdit(r) && (v < r.min - 1e-9 || v > r.max + 1e-9)) return no(`${here ? 'It' : r.label} goes from ${fmtDim(dim, r.min)} to ${fmtDim(dim, r.max)} ${u}.`); if (S.making) return no('The last change of the part is still being made. Press Enter here again after it.'); act.setDim(dim, v);
  },
  async unlock(dim) { const on = !S.locks.includes(dim), r = await ask('/lock', { name: dim, on, page: S.page }); if (r.ok) { S.locks = on ? [...S.locks, dim] : S.locks.filter((x) => x !== dim); emit(); } },

  wrote(setup, ui) { writes++; S.b.estimate = null; S.b.setup = setup; S.b.setup_ui = ui; leave(); },

  // checking
  async check(mode = 'full', auto = false, finer = false) {
    if (S.checking) return act.say('A check is already running.', { label: 'Stop the check', todo: 'stopCheck' }); for (const t = Date.now(); S.waiting === -1 || (S.waiting > 0 && !auto && Date.now() - t < 3000);) await new Promise((r) => setTimeout(r, 30));   // a new size is still on its way to the server: the check is of that one, and the new shape shows first. Behind the check it would wait until that ends
    if (S.checking) return; if (S.bad) return act.say('This shape does not work yet. Go back to one that does, then check.'); if (act.dirty?.() && !await act.applyDraft()) return; if (!S.b?.setup && S.b?.solids?.open && mode !== 'mesh') return act.askSolids(); if (!S.b?.setup) { act.setMode('setup'); return act.say('Say what holds the part and what loads it first.', { label: 'Add', todo: 'openPop:insert' }); } const lack = mode === 'mesh' ? '' : missing(shown()), row = lack && undone(); if (mode !== 'mesh' && undecided(shown())) return act.askSolids(); if (row) act.jump(row[0]); if (lack) { act.setMode('setup'); return act.say(lack); }
    S.checking = { state: 'queued', label: 'Queued', share: 0, seconds: 0 }; S.judging = auto; S.look = auto || mode === 'mesh' ? null : { sel: S.sel }; emit(); const r = await ask('/solve', finer ? { mode, finer } : { mode }); if (!r.ok) { S.checking = null; emit(); } },
  finer() { return act.check('full', false, true); },   // the one finer mesh the last check left out for its time
  endCheck() { return giveWay(true); },   // for a change that was told it stops the check
  async stopCheck() { if (S.stopping) return; S.stopping = true; emit(); let r; try { r = await ask('/solve/stop', {}); } finally { S.stopping = false; emit(); } if (r.ok) act.say(S.b?.results ? 'Stopped. The last finished result stays.' : 'Stopped. There is no result yet.'); },
  stopWait() { return ask('/halt', {}); },   // the quick solve after a change, not a check
  async drawAgain(stop) { const r = await ask('/export-step', stop ? { stop: true } : {}); if (r.ok) await readPart(); emit(); },

  // history
  async goTo(id) { id = +id; if (id === S.at) return; before(); S.compare = null; await stepBack({ to: id }); },   // a step also brings its face numbers back, so the faces are read again
  async undoOnce(id) { before(); await stepBack(id ? { only: +id } : {}); },
  undo() { if (S.drag) return act.cancelDrag(); if (S.undo) act.undoOnce(); },
  redo() { const n = nextStep(); if (n) act.goTo(n.id); },

  // the AI
  async pauseAi() { const r = await ask('/pause', { on: !S.ai.paused, page: S.page }); if (r.ok) { S.ai.paused = !S.ai.paused; emit(); } },
  async stopAi() { const m = S.ai.moving; if (!S.ai.paused) await act.pauseAi(); if (m) act.undoAi(m.id); S.ai.moving = null; S.ai.now = null; emit(); },
  async yesCard(id) { before(); const r = await ask(`/changes/${id}/approve`, { page: S.page }); if (r.ok) { S.pending = S.pending.filter((e) => e.id !== +id); told(`You said yes to: ${stepWords(S.events.get(+id) || {})}`); emit(); } },
  async noCard(id) { const r = await ask(`/changes/${id}/decline`, { page: S.page }); if (r.ok) { S.pending = S.pending.filter((e) => e.id !== +id); told(`You said no to: ${stepWords(S.events.get(+id) || {})}`); emit(); } },
  async undoAi(id) {   // takes one AI change back: only its own values, whatever came after it
    const e = S.events.get(+id); if (!e) return false; if (S.inEffect.at(-1) === e.id) { before(); return stepBack({}); }
    const P = e.before?.params; if (!P || e.before.setup || e.after?.setup) { act.say('Later changes build on this one. Go back to a step in History instead.'); return false; }
    before(); const params = Object.fromEntries(Object.keys({ ...P, ...e.after.params }).filter((k) => isAt(e, k, 'after')).map((k) => [k, P[k] ?? rowOf(k)?.default])); if (!Object.keys(params).length) { act.say('You changed this since. There is nothing to undo.'); return false; } const r = await ask('/dims', { params, reason: 'Took back a change of the AI' }); return r.ok;
  },
  async keepMine(id) { const e = S.events.get(+id), ks = Object.keys(e?.after?.params || {}); if (!ks.length || !await act.undoAi(id)) return; for (const k of ks) if (!S.locks.includes(k)) await act.unlock(k); act.say('Your value is back, and the AI may not change it.'); },

  // shell
  // 'setup' is the list on the left. Its picture is the one with the live stress (shape) or the plain one with arrows and pins (loads). Going to a load shows the arrows until its card is closed (auto); the button "Show stress" stays as pressed
  setMode(m) {
    const set = (x) => x === 'shape' || x === 'loads'; if (m === 'setup') { if (set(S.mode)) return; m = S.was; } if (S.mode === m) return;
    const from = S.mode; if (set(from)) S.was = S.auto ? 'shape' : from; S.auto = m === 'loads' && S.was === 'shape'; S.mode = m; S.sel = null; S.face = null; S.pop = null; S.picking = null; S.selDim = null; S.tool = 'select'; S.measure = null; if (m !== 'results') S.playing = false; else { api.part('/pictures'); act.swing?.(); } emit();   // the report's pictures are drawn while the results are looked at
  },
  arrows() { act.setMode('loads'); },
  stress() { S.mode = S.was = S.mode === 'shape' ? 'loads' : 'shape'; S.auto = false; S.selDim = null; emit(); },
  select(id) { S.sel = S.sel === id ? null : id; S.zoneMm = 0; S.face = null; S.picking = null; emit(); },
  openPop(p) { S.pop = S.pop === p ? null : p; if (S.pop === 'more') act.newer?.(); if (S.pop === 'jobs') readJobs(); if (S.pop === 'doc') readParts(); emit(); },
  panel(side) { act.toggle(side); },
  toggle(k) { S[k] = !S[k]; if (k in STAY) keep(k, S[k]); emit(); },
  band() { S.band = !S.band; keep('band', S.band); emit(); },
  weak() { const on = !(S.weak && S.show === 'sf'), was = S.weakWas; if (on) { const from = S.show; act.setShow('sf'); S.weak = true; S.weakWas = from; } else act.setShow(was || 'sf'); emit(); },   // on goes to the safety factor, off goes back to what was shown
  setShow(s) { S.weak = false; S.weakWas = null; S.show = s; S.showWas = null; S.chose = true; keep(`show:${S.pid}`, s); S.fitTop = null; emit(); },
  seeResult(k) { act.setMode('results'); if (k === 'band') act.band(); else if (k !== 'weak') act.setShow(k); else if (!(S.weak && S.show === 'sf')) act.weak(); S.pop = null; emit(); },   // straight from the search
  units(k) { choose(k); window.ratchetLook.saveUnits(k); emit(); act.redraw?.(); },
  async restore() { const r = await ask('/restore', {}); if (r.ok) readPart(); },
  hideLostSteps() { keep(`lost-${S.pid}`, JSON.stringify(S.b.damaged.find((d) => d.missing).missing)); emit(); },
  theme() { window.ratchetLook.setTheme(document.documentElement.dataset.theme === 'light' ? 'dark' : 'light'); S.pop = null; emit(); },
  say(t, button = null, ms = 5000) { button ??= act.fixSaid?.(t) ?? null; S.toast = t ? { t: inUnits(t), button } : null; emit(); clearTimeout(act.sayT); act.sayT = setTimeout(() => { S.toast = null; emit(); }, Array.isArray(button) ? 60000 : button ? 8000 : ms); },   // a message can come by itself, from the server: it leaves an open menu alone. A click in a menu closes it (main.js)
  close() {
    if (S.drag) return act.cancelDrag(); if (S.pop) S.pop = null; else if (S.joins) S.joins = null; else if (S.typing) S.typing = null; else if (S.picking) return act.cancelFaces(); else if (S.asking) S.asking = null; else if (S.briefEdit) S.briefEdit = false; else if (S.draft) return act.cancelDraft(); else if (S.tool !== 'select') { S.tool = 'select'; S.measure = null; } else if (S.compare) act.compareOff(); else if (S.bad) return act.goBackTo(); else S.sel = S.face = S.selDim = S.body = null; emit();
  },
  compareOff() { const was = S.compare?.was; S.compare = null; if (was && S.show === 'stress') S.show = was; emit(); },
};
export const nextStep = () => S.events.get(S.fwd?.get(S.at)) || null;
function after(r) { S.refused = null; const e = r.data?.event; if (e && solvable(setupAfter(e)) && !faceless(shown()) && !e.result) S.waiting = Math.max(S.waiting, e.id); readDims(); emit(); }
// what is judged from the stresses the last check kept, so a change of it alone needs no new solve
export const JUDGED = ['bolts', 'welds', 'fdm', 'checks', 'probes'], onlyJudged = (e) => { const K = Object.keys({ ...e?.before?.setup, ...e?.after?.setup }); return K.length > 0 && Object.keys({ ...e.before, ...e.after }).join() === 'setup' && K.every((k) => JUDGED.includes(k)); };
async function stepBack(to) {   // S.checked is read before it is sent: the stream takes it back
  if (S.draft) { act.say('A card is not applied yet. Apply or cancel it first.', { label: 'Cancel it', todo: 'cancelDraft' }); return false; }   // its rows are typed on the setup of now
  const was = S.checked || S.judging, r = await ask('/undo', to); if (!r.ok) return false; after(r); readPart().then(() => { if (was && !S.checking && !S.draft && onlyJudged(r.data?.event)) act.check('full', true); }); return true;
}
export { readPart, readDims, readJobs, readParts, pull, before, kept, keep, ask };
export async function begin(pid) {
  S.pid = pid; api.setPart(pid); await Promise.all([readPart(), readDims()]);
  while (!S.b && !S.gone) { emit(); await new Promise((r) => setTimeout(r, 2000)); await Promise.all([readPart(), readDims()]); }   // Ratchet is off or failed: the page comes by itself once it answers
  setInterval(() => { if (S.b?.step_export?.state === 'running' && !document.hidden) emit(); }, 5000);   // the time so far runs
  readJobs(); setInterval(() => { if (S.pop === 'jobs' && !document.hidden) readJobs(); }, 1000);   // the open list shows a clock and a bar: they run
  if (S.b) { S.mode = kept(`mode:${pid}`, 'shape'); S.showWas = kept(`show:${pid}`, null); }
  api.get('/api/bolts').then((r) => { if (r.ok) { setBoltLibrary(r.data); emit(); } });
  api.get('/api/materials').then((r) => { if (r.ok) { S.materials = r.data; M.setMaterialLibrary?.(r.data); emit(); } }); setTimeout(readParts, 3000); api.get('/api/ai').then((r) => { if (r.ok) { S.aiInfo = r.data; emit(); } }); api.get('/api/version');   // the server keeps the answer an hour, so the More menu has it at once
}
export { limitOf };
