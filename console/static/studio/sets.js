// Results with more than one picture: which set is on screen, which of its frames, and the curves that belong to it. A frame is a mode shape, a load step, a moment or a frequency (views.py).
// A checked set is read frame by frame as it is looked at; a live one comes whole. Loaded by store.js, which decides when a result is due.
import * as api from './api.js';
import { S, act, emit, lastLevel, judged, calm } from './store.js';
import { parse, bodiesOf, putFrame } from './surface.js';
import { rigidModes, lowestFreq } from '../fea-model.js';
import { num } from './ui/dom.js'; import { say, fig3 } from './units.js';

export const analysisNow = () => S.b?.setup?.analysis ?? 'static';
const SHAPES = ['modal', 'buckle'], frames = () => S.set?.head.frames || [];
export const frameNow = () => frames()[S.M?.frame] || null;
const timed = (f) => ['time', 'frequency'].includes(f?.kind) || f?.kind === 'step' && Object.values(S.b?.setup?.nonlinear || {}).some(Boolean) || f?.kind === 'step' && analysisNow() === 'transient';
// The frames that follow each other, for the slider and Play: moments, frequencies, or the steps of a load that builds up. Separate load cases do not.
export const row = () => { const f = frameNow(), i = f && timed(f) ? frames().flatMap((q, j) => (q.kind === f.kind ? [j] : [])) : []; return i.length > 1 ? i : []; };
// A saved probe over a run in time has a value at every moment: the one of the moment on screen, or null when the run kept no such list
export const atMoment = (k) => { const H = S.sees === 'checked' && lastLevel(S.b?.results)?.history, f = frameNow(), v = H?.probes?.[k]; if (!v || f?.kind !== 'time' || !Number.isFinite(f.value)) return null; const T = H.times_s, i = T.reduce((b, t, j) => (Math.abs(t - f.value) < Math.abs(T[b] - f.value) ? j : b), 0); return Number.isFinite(v[i]) ? v[i] : null; };
// A mode at which the whole part moves and nothing bends
const loose = (h, i, r) => (h.level === 'checked' ? i < rigidModes(r) : h.analysis === 'modal' && h.frames[i].value < 1e-3 * Math.max(...h.frames.map((f) => f.value || 0)));
export const modes = () => (S.set && ['live', 'checked'].includes(S.sees) ? frames().flatMap((f, i) => (f.kind === 'mode' ? [{ ...f, i, loose: loose(S.set.head, i, S.b?.results) }] : [])) : []);
// Where a mode goes and how much of the mass goes with it (checked results only)
export function way(mode) {
  const E = S.sees === 'checked' && lastLevel(S.b?.results)?.modes?.find((m) => m.mode === mode)?.effective_mass_pct; if (!E) return null; const top = (a) => a.reduce((k, v, i) => (v > a[k] ? i : k), 0), t = top(E.slice(0, 3)), r = 3 + top(E.slice(3)), i = E[t] >= 5 || E[t] >= E[r] ? t : r; if (!(E[i] >= 1)) return { short: '', full: 'Moves less than 1 % of the mass in any direction' };
  return { short: i < 3 ? `${'XYZ'[i]} ${num(E[i], 0)} %` : `turns ${'XYZ'[i - 3]}`, full: i < 3 ? `Moves along ${'XYZ'[i]} with ${num(E[i], 0)} % of the mass` : `Turns about ${'XYZ'[i - 3]} with ${num(E[i], 0)} % of its inertia` };
}
const firstMode = () => modes().find((m) => !m.loose) || null;

// What the page shows first of each kind of result, and what it takes when that is not there
const FIRST = { modal: 'umag', buckle: 'umag', thermal: 'T' };
function turn(k) { if (S.kind === k) return; Object.assign(S, { kind: k, show: FIRST[k] || 'stress', deform: SHAPES.includes(k), playing: false, bendK: 0, fitTop: null }); swing(); }
// A mode shape has no size, only a way to move: it swings as soon as it is looked at, unless the system asks for less motion
function swing() { if (S.mode === 'results' && SHAPES.includes(S.kind) && !S.compare && !calm.matches) S.deform = S.playing = true; }
act.swing = swing;
function opening(h) {   // the frame a new result opens with: the mode looked at before, else the first real one, else the one that governs
  if (!SHAPES.includes(h.analysis)) return h.shown || 0; const real = h.frames.flatMap((f, i) => (loose(h, i, S.b?.results) ? [] : [i])), m = real.find((i) => h.frames[i].mode === S.modeAt); return m ?? real[0] ?? 0;
}
export function show(i) {
  act.sheetBack?.(); putFrame(S.M, S.set, i); S.shape = S.set.head.frames[i].id; turn(S.set.head.analysis || 'static'); const has = (n) => S.M.bodies.some((b) => b.fields[n]), F = S.fell; if (F && S.show === F.got && has(F.want)) { S.show = F.want; S.deform = F.bent; S.fell = null; }   // back from a frame without that field, such as a mode shape
  if (!has(S.show) && !(S.show === 'sf' && has('stress'))) { const got = ['stress', 'T', 'umag'].find(has) || 'stress'; S.fell = { want: S.show, got, bent: S.deform }; S.show = got; if (S.set.head.frames[i].kind === 'mode') S.deform = true; } if (S.show !== 'stress') S.fitTop = null;
}
// A set that came with the live block. Gives back the positions when the mesh structure is the one on screen: store.js moves the shape there
act.liveSet = (s) => { const like = !s.triangles && !!S.M; S.set = { head: s.head, held: s.held, all: true }; if (!like) S.M = bodiesOf(s); S.M.topology = s.head.topology; show(opening(s.head)); if (!s.head.drag) curves('live'); return like ? s.positions : null; };
act.oneSet = () => { if (S.set) for (const b of S.M?.bodies || []) { b.fields = {}; b.disp = null; } if (S.set && S.M) Object.assign(S.M, { steps: [], step: null, mode: null, span: null, extremes: {} }); asked++; Object.assign(S, { set: null, series: [], curve: null }); turn('static'); };   // the quick stress has one picture only
// The checked result. False when it has no picture of its own
act.checkedSet = async () => {
  const buf = await api.set('/frames/fine'); if (!buf) return false; const s = parse(buf), h = s.head; if (!h.frames?.length || (h.analysis || 'static') !== analysisNow()) return false;
  const set = { head: h, held: s.held, have: new Set([h.shown || 0]) }; let i = opening(h); if (!(await load(set, i))) i = h.shown || 0; S.set = set; S.M = bodiesOf(s); S.M.topology = h.topology; S.sees = 'checked'; S.head = null; show(i); curves(); return true;
};
async function load(set, i) {   // the values of one frame, or of all of them for Play
  if (set.all || set.have.has(i)) return true; const buf = await api.set(`/frames/fine?version=${set.head.version}&frames=${i}`); if (!buf) return false; const s = parse(buf); if (s.head.version !== set.head.version) return false;   // a newer check is on its way
  for (const [k, v] of s.held) set.held.set(k, v); if (i === 'all') set.all = true; else set.have.add(i); return true;
}
let want = null;   // only the newest wish is drawn, however fast the slider moves
export async function go(i) { const set = S.set; if (!set || !set.head.frames[i]) return; want = i; if (!(await load(set, i)) || set !== S.set || want !== i) return; if (S.M.frame !== i) show(i); act.moved?.(); emit(); }

// ---------------------------------------------------------------- curves
let asked = 0;
async function curves(level) {   // of the result on screen; the old ones stay, dimmed, until the new ones are here
  const n = ++asked, r = await api.part(`/series${level === 'live' ? '?level=live' : ''}`); if (n !== asked) return; S.series = r.ok ? r.data.series : []; S.seriesOf = analysisNow(); if (!S.series.some((c) => c.id === S.curve)) S.curve = S.series[0]?.id || null; emit();
}

// ---------------------------------------------------------------- what the user does
Object.assign(act, {
  setFrame(i) { S.playing = false; S.modeAt = frames()[+i]?.mode ?? S.modeAt; return go(+i); },
  async setShape(id) {   // a clicked mode swings, so that one sees how it moves. Who asked the system for less motion gets it standing still, with Play in the toolbar
    const i = frames().findIndex((f) => f.id === id), set = S.set; await act.setFrame(i); if (!SHAPES.includes(analysisNow()) || S.set !== set || S.M?.frame !== i || S.mode !== 'results') return;
    S.deform = true; S.playing = !calm.matches; emit();
  },
  setCurve(id) { S.curve = id; emit(); },
  async writeRaw() { if (S.raw) return; S.raw = true; emit(); const r = await api.send('/raw', {}); S.raw = false; if (!r.ok) act.say(api.why(r)); else S.b.exports = [...(S.b.exports || []).filter((f) => !/^raw\//.test(f.path)), ...r.data.files]; emit(); },
  // Play: frames that follow each other run in order; anything else swings to and fro (viewer.swing)
  async runFrames() {
    const set = S.set, R = row(); if (!R.length || S.running) return; S.running = true; try { if (!(await load(set, 'all'))) return act.say('The other moments could not be read.'); let k = R.indexOf(S.M.frame); if (k === R.length - 1) k = -1;
    const ms = Math.max(60, Math.min(400, 4000 / R.length)); while (S.playing && S.set === set && ++k < R.length) { await go(R[k]); await new Promise((r) => setTimeout(r, ms)); } } finally { S.running = false; S.playing = false; emit(); }
  },
});

// ---------------------------------------------------------------- the number of a result that is not a safety factor
const hz = (v) => `${fig3(v)} Hz`;
export const heat = () => { const T = frames().map((f) => f.ranges?.T).filter(Boolean), f = frameNow()?.ranges?.T; return T.length ? { hi: Math.max(...T.map((t) => t[1])), lo: Math.min(...T.map((t) => t[0])), now: f ? f[1] : null } : null; };
const said = { modal: (r) => lowestFreq(r)?.[1], buckle: (r) => r.buckling?.value ?? lastLevel(r)?.buckle?.factor, thermal: (r) => r.temperature?.value ?? lastLevel(r)?.temperature?.value }, seen = { modal: () => firstMode()?.value, buckle: () => modes().map((m) => m.value).filter((v) => v > 0).sort((a, b) => a - b)[0], thermal: () => heat()?.hi };
const WORDS = { modal: hz, buckle: (v) => `${num(v, 2)}× load`, thermal: (v) => say(v, '°C', 1) };
// The largest strain that stays after yielding, as a share of 1; null when the setup does not let the part yield
export const lasting = (old) => (old || S.checked && !S.drag && !S.waiting ? S.b?.results?.plastic?.value ?? lastLevel(S.b?.results)?.nonlinear?.plastic_strain_max ?? null : null);
export const pct = (v) => num(100 * v, v < 0.0095 ? 3 : 2);
// Random shaking is judged at so many times its RMS stress, while the picture shows the RMS itself
export const sigmas = () => (analysisNow() === 'random' ? judged()?.sigma ?? S.b.setup.criteria?.sigma ?? 3 : null);
const pre = () => judged()?.steady_MPa != null;
// What the judged stress of a shaken part is made of, and what its pictures and probes leave out of it
export const madeOf = () => (sigmas() ? `${pre() ? 'preload + ' : ''}${sigmas()} × RMS` : pre() ? 'with preload' : '');
export const swingOnly = () => (sigmas() ? 'RMS' : pre() ? 'shaking alone' : '');
export const peakName = () => { const m = madeOf(); return `${m.startsWith('pre') ? 'Stress' : 'Peak stress'}${m ? `, ${m}` : ''}`; };   // shorter with a preload: the card has one line for it
export const HEAD = { modal: 'Lowest frequency', buckle: 'Buckling factor', thermal: 'Hottest point' };
act.headline = (old) => { const a = analysisNow(), r = S.b?.results; if (!r?.sf && lasting(old) != null) return `${pct(lasting(old))} % stays`; if (!WORDS[a]) return null; const v = (old || S.checked && !S.drag && !S.waiting) && r && (r.analysis || 'static') === a ? said[a](r) : S.sees === 'live' && S.set ? seen[a]() : null; return Number.isFinite(v) ? WORDS[a](v) : null; };
