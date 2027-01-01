// What the verdict leaves out: the place of the highest stress, the zone drawn around it, and what stays readable inside. The rule is criteria.exclude (zones.py): a region, or a region and so many mm around it.
// An added part has its own list, in its own criteria (mating_parts[i].criteria.exclude).
import { S, act, emit, numbers, isFrame, strengthMPa } from './store.js';
import { setup, facesOf, faceOf, bodyOfRegion, mainBody, numbered, axisOfFace, faceName, box } from './view/pick.js';
import { base, save, shapeAt, spot } from './setup.js';
import { items, jointName, pretty } from './items.js';
import { unit, typed } from './units.js';
import { regionPred } from '../fea-model.js';
import { bodyTitle } from '../names.js';
import { nearest, square } from './near.js'; import { through } from './places.js'; import { trisOn, facesIn } from './surface.js';

// What was worked out about the model on screen, until its shape changes
const kept = new WeakMap(), at = () => { let c = kept.get(S.M); if (!c || c.rev !== S.M.rev) kept.set(S.M, c = { rev: S.M.rev, at: {} }); return c.at; }, once = (k, f) => { const c = at(); return k in c ? c[k] : (c[k] = f()); };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b), solid = (r, s = setup()) => { for (let i = 0; i < 8 && typeof r === 'string'; i++) r = s?.regions?.[r]; return r; };
const entry = (x) => (x && typeof x === 'object' && ('region' in x || 'distance_mm' in x) ? { region: x.region, mm: x.distance_mm || 0 } : { region: x, mm: 0 });
// The checked result on screen, of the body whose number stands there: { sf, stress, limit, all, at, step }. An added part has its place in `parts`, the first one in `sf`
const judged = (of = numbers().body) => {
  const r = S.b?.results; if (S.compare || isFrame() || numbers().level !== 'checked' || !r?.sf) return null; const body = added(of) ? of : mainBody(), p = added(of) ? r.parts?.[of] : r.sf; if (!p) return null;
  return { body, part: added(of) ? bodyTitle(of) : '', sf: p.sf ?? p.value, stress: p.stress_max_MPa ?? p.stress_MPa, limit: p.strength_MPa ?? p.yield_MPa ?? strengthMPa(added(of) ? of : 'part'), all: p.value_all, at: p.at, step: p.at?.step || p.step, zones: p.zones, steps: Object.keys(S.b.results.levels?.fine?.steps || {}).length > 1 };
};
const added = (id) => !!id && !!setup()?.mating_parts?.some((m) => m.name === id);
// 0.4 wall thicknesses, the wall being 2 × volume ÷ surface: what "auto" means to the engine
const autoMm = (body = mainBody()) => (S.M ? once(`auto:${body}`, () => wallMm(body)) : 1);
function wallMm(body) {
  const b = S.M?.bodies.find((x) => x.id === body); if (!b) return 1; let v = 0, a = 0; for (let t = 0; t < b.index.length; t += 3) { const [p, q, r] = [0, 1, 2].map((k) => 3 * b.index[t + k]).map((i) => [b.pos[i], b.pos[i + 1], b.pos[i + 2]]), u = q.map((x, i) => x - p[i]), w = r.map((x, i) => x - p[i]), n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]; a += Math.hypot(...n) / 2; v += (p[0] * n[0] + p[1] * n[1] + p[2] * n[2]) / 6; }
  return +(0.8 * Math.abs(v) / a).toPrecision(2) || 1;
}

// ---------------------------------------------------------------- the place of the highest stress
// A round face: its axis, middle and radius, whether it is a hole, and whether it goes all the way round
const round = (id, body) => (S.M ? once(`round:${body}:${id}`, () => roundOf(id, body)) : null);
function roundOf(id, body) {
  const b = S.M?.bodies.find((x) => x.id === body), f = b && faceOf([id], b.id); if (!f || f.flat) return null; const a = 'xyz'.indexOf(axisOfFace([id], b.id)), R = circleOf(b, [id], a); return R && { a, ...R, lo: f.box.lo[a], hi: f.box.hi[a] };
}
// The circle these faces run around along axis a. It goes through the corners at their borders. A mesh of a solve cuts across the bend at a few of its corners, up to a third of the radius
// inside: those few are left out. The way the triangles face tells a hole from a shaft, the largest gap around the circle whether it is closed
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
function circleOf(b, ids, a) {
  const [u, w] = [0, 1, 2].filter((i) => i !== a), at = (i) => [b.pos[3 * i + u], b.pos[3 * i + w]], mine = new Set(), rim = new Map(), T = []; let along = 0, area = 0;
  trisOn(b, ids).forEach((t) => { const v = [0, 1, 2].map((k) => b.index[3 * t + k]), q = v.map((i) => [b.pos[3 * i], b.pos[3 * i + 1], b.pos[3 * i + 2]]), d = sub(q[1], q[0]), e = sub(q[2], q[0]), n = [d[1] * e[2] - d[2] * e[1], d[2] * e[0] - d[0] * e[2], d[0] * e[1] - d[1] * e[0]]; along += Math.abs(n[a]); area += Math.hypot(...n); v.forEach((i, k) => { const j = v[(k + 1) % 3], e = i < j ? `${i},${j}` : `${j},${i}`; mine.add(i); rim.set(e, rim.has(e) ? null : [i, j]); }); T.push([q[0][u], q[0][w], n[u], n[w]]); });
  const all = [...new Set([...rim.values()].filter(Boolean).flat())].map(at); if (all.length < 3 || along > 0.2 * area) return null; let P = all, C = null;
  for (let i = 0; i < 4; i++) { C = through(P); if (!C) return null; const near = all.filter((p) => Math.abs(C.off(p)) <= 0.05 * C.r + 0.02); if (near.length < 3) return null; if (near.length === P.length) break; P = near; }
  if (P.length < 0.8 * all.length || [...mine].some((i) => { const d = C.off(at(i)); return d > 0.05 * C.r + 0.02 || d < -0.35 * C.r; })) return null; const { c, r } = C, A = P.map((p) => Math.atan2(p[1] - c[1], p[0] - c[0])).sort((x, y) => x - y), gap = Math.max(...A.map((x, i) => (i ? x - A[i - 1] : x + 2 * Math.PI - A.at(-1))));
  return { c, r, hole: T.reduce((s, t) => s + (t[0] - c[0]) * t[2] + (t[1] - c[1]) * t[3], 0) < 0, shut: gap < 1.3 };
}
export const wholeRound = (id, body = mainBody()) => (S.M ? once(`whole:${body}:${id}`, () => wholeOf(id, body)) : null);
function wholeOf(id, body) {   // a hole that a CAD program cut in two halves is one hole
  const R = round(id, body); if (!R) return null; const b = S.M.bodies.find((x) => x.id === body), tol = 0.02 * R.r + 1e-3, F = facesIn(b).filter((f) => { if (f === id) return true; const q = round(f, body); return q && q.a === R.a && q.hole === R.hole && Math.abs(q.r - R.r) < tol && Math.hypot(q.c[0] - R.c[0], q.c[1] - R.c[1]) < tol && q.lo < R.hi + tol && q.hi > R.lo - tol; });
  return { ...R, faces: F.sort((x, y) => x - y), shut: R.shut || !!circleOf(b, F, R.a)?.shut };
}
export const finerAt = (pass) => { if (!pass?.faces?.length) return ''; const R = S.M && wholeRound(+pass.faces[0]); return R?.shut && R.hole ? 'the hole' : R?.shut ? 'the round face' : 'the rounding'; };   // where the running check makes its third mesh finer (engine.py peak_face), else ''
const joint = (n, r) => items(setup()).find((x) => x.group === 'connections' && (x.it.name === n || (r != null && ['a', 'b', 'head', 'thread'].some((k) => same(x.it[k], r)))));
// The faces of an added part have numbers of the page's own (surface.js patches), so the ones at a place are the ones that lie on it: most: as many as the engine found there
const facesAt = (body, p, most) => (S.M ? once(`at:${body}:${p}:${most}`, () => nearestFaces(body, p, most)) : []);
function nearestFaces(body, p, most) {
  const b = S.M?.bodies.find((x) => x.id === body), by = new Map(); if (!b || !most) return []; const T = new Float64Array(9);
  b.faceOf.forEach((f, t) => { for (let q = 0; q < 9; q++) T[q] = b.pos[3 * b.index[3 * t + Math.floor(q / 3)] + q % 3]; const d = Math.sqrt(square(T, 0, ...p)); if (!(d >= by.get(f))) by.set(f, d); }); const L = [...by].sort((x, y) => x[1] - y[1]), far = L[0][1] + 1e-3 * Math.hypot(...box().size); return L.filter(([, d]) => d <= far).slice(0, most).map(([f]) => f);
}
// { what, title, region, mm, why, at, step, body, stress, sf } — region is null for a plain face: nothing there makes the number unreal
export function peakSpot() {
  const J = judged(), at = J?.at; if (!at?.xyz) return null; const g = at.suggest, r = g?.region ?? at.connection_region ?? null, mm = g?.distance_mm || autoMm(J.body), out = { ...J, at: at.xyz, mm }, mine = added(J.body), F = mine ? facesAt(J.body, at.xyz, Math.min(2, at.faces?.length || 0)) : (at.faces || []).map(Number);
  const on = (L) => { if (!mine) return L.length > 1 ? { and: L.map((f) => ({ faces: [f] })) } : { faces: L }; const G = L.map((f) => shapeAt(spot({ body: J.body, face: f })).region); return G.every(Boolean) ? { and: G.flatMap((g) => g.and), body: J.body } : { faces: at.faces, body: J.body }; };   // a face no plane or cylinder describes goes by the engine's own number
  const had = g?.kind === 'excluded' && zones().find((z) => z.body === J.body && same(z.region, r)), sup = r != null && !had ? items(setup()).find((x) => x.group === 'supports' && same(x.it.region, r)) : typeof at.support === 'string' && !g ? items(setup()).find((x) => x.group === 'supports' && (x.it.region === at.support || x.it.name === at.support)) : null;
  if (at.root) return { ...out, what: '', title: `At the support ${pretty(String(at.support || ''))}`.trim(), region: null, why: 'From the force and moment at the held face, as by hand. Stress at that edge is left out.' };
  if (had) return { ...out, what: 'this place', title: `At the edge of what is left out: ${had.name}`, region: r, mm: +Math.max(mm, 2 * had.mm).toPrecision(2), why: 'Still high at the edge of what was left out.' };
  if (at.connection || g?.kind === 'joined') { const j = joint(at.connection, r); return { ...out, what: 'this joint', title: `At the joint ${j?.name || jointName(at.connection, setup()) || pretty(at.connection || '')}`, region: r, why: 'At a joint edge the stress can grow with every finer mesh. Then it is not real.' }; }
  if (sup) return { ...out, what: 'this support', title: `At the support ${pretty(sup.name)}`, region: sup.it.region, why: 'At a held edge the stress can grow with every finer mesh. Then it is not real.' };
  const R = F.map((f) => wholeRound(f, J.body)).find(Boolean); if (R) return { ...out, what: R.shut ? (R.hole ? 'this hole' : 'this round face') : 'this rounding', title: `At the ${R.shut ? (R.hole ? 'hole' : 'round face') : 'rounding'}${mine ? '' : `, ${R.faces.map(faceName).join(' and ').toLowerCase()}`}`, region: mine ? on([F.find((f) => R.faces.includes(f))]) : { faces: R.faces }, why: 'This stress is real. Leave it out only if you judge it separately or another part stiffens it.' };
  if (F.length > 1) return { ...out, what: 'this edge', title: `At the edge of ${mine ? 'two faces' : F.slice(0, 2).map(faceName).join(' and ').toLowerCase()}`, region: on(F.slice(0, 2)), why: 'In a sharp corner the stress grows with every finer mesh. Better: add a rounding.' };
  return { ...out, what: '', title: F.length ? `On ${mine ? 'a face' : faceName(F[0]).toLowerCase()}` : 'Inside the part', region: null, why: 'Away from holes, edges, joints and supports, so it counts.' };
}

// The faces of the first part where the checked stress is highest, a round one with all its pieces: the ones a finer mesh is for. [] while the shape on screen is not the checked one
export function peakFaces() {
  const at = S.checked && S.M && numbered(mainBody()) ? S.b?.results?.sf?.at : null, F = (at?.faces || []).map(Number); return (F.map((f) => wholeRound(f)).find(Boolean)?.faces || F).filter((f) => faceOf([f]));
}
act.pickHot = () => { for (const f of peakFaces()) act.togglePick({ ...spot({ body: mainBody(), face: f }), face: f, at: faceOf([f]).at }); };

// ---------------------------------------------------------------- the zones
// Every entry of the setup, the first part's and then those of each added part, with what the checked result says about it. A setup row the result does not know yet has no numbers
const lists = (s) => [[mainBody(), s?.criteria?.exclude], ...(s?.mating_parts || []).map((m) => [m.name, m.criteria?.exclude])].flatMap(([body, L]) => (L || []).map((x, k) => ({ body, x, k })));
export const zones = () => lists(setup()).map(({ body, x, k }, i) => {
  const e = entry(x), J = S.checked && judged(body), r = J?.zones?.find((z) => same(z.region, e.region)), mm = r?.distance_mm ?? (e.mm === 'auto' ? autoMm() : e.mm), f = solid(e.region)?.faces, F = f || (S.M && added(body) ? facesOf(e.region) : null), R = F?.length && S.M ? wholeRound(+F[0], body) : null, kind = R ? (R.shut ? (R.hole ? 'Hole' : 'Round face') : 'Rounding') : F?.length > 1 ? 'Faces' : 'Face';
  const it = items(setup()).find((q) => q.it.region != null && same(q.it.region, e.region)), name = it?.group === 'supports' ? `Support ${pretty(it.name)}` : typeof e.region === 'string' ? jointName(e.region.replace('_TO_', '_'), setup()) || pretty(e.region) : f ? `${kind} ${f.join(', ')}` : F?.length ? kind : e.region?.and?.every((q) => q.faces) ? `Edge of faces ${e.region.and.flatMap((q) => q.faces).join(', ')}` : 'Zone';
  return { i, k, id: `zone/${i}`, body, region: e.region, mm, name: added(body) ? `${name}, ${bodyTitle(body)}` : name, r, limit: J?.limit, all: J?.all, sf: J?.sf };
});
// How far each corner of the surface is from a region, on the region's own part, right for every corner within `mm` and for those that share a triangle with one. Farther away it is the distance to the box around the region: that is enough to say it is outside
function reach(region, own, mm = 0) {
  const c = at(), k = `reach:${JSON.stringify([region, solid(region), own])}`; let q = c[k];
  if (!q) {
    const main = bodyOfRegion(region), body = added(own) && main === mainBody() ? own : main, b = S.M.bodies.find((x) => x.id === body), n = b.pos.length / 3, D = new Float32Array(n).fill(1e9), r = solid(region), P = (i) => [b.pos[3 * i], b.pos[3 * i + 1], b.pos[3 * i + 2]], T = [], held = [];
    const edge = r?.and?.every((x) => solid(x)?.faces) && r.and.map((x) => solid(x).faces.map(Number)), near = 1e-4 * Math.hypot(...box().size), corner = (i) => { const p = P(i); T.push(...p, ...p, ...p); }, tree = () => nearest(Float64Array.from(T));
    if (edge) { const L = edge.map((F) => { const m = new Map(); for (const t of trisOn(b, F)) for (let j = 0; j < 3; j++) { const i = b.index[3 * t + j]; m.set(P(i).map((x) => Math.round(x / near)).join(), i); } return m; }); for (const [x, i] of L[0]) if (L.every((m) => m.has(x))) corner(i); }   // the corners both faces have
    else { for (const t of trisOn(b, facesOf(region))) for (let j = 0; j < 3; j++) T.push(...P(b.index[3 * t + j])); if (r && !r.faces) { const ins = regionPred(region, setup()?.regions || {}, Math.hypot(...box().size)); for (let i = 0; i < n; i++) if (ins(P(i))) { D[i] = 0; held.push(i); } } }
    let N = tree(); const more = held.filter((i) => N.to(...P(i)) > 1e-6); if (more.length) { more.forEach(corner); N = tree(); }   // corners of the region that are on none of its faces
    q = c[k] = { body, D, far: T.length ? -1 : Infinity, N, done: Uint8Array.from(D, (d) => +!d) }; if (T.length) for (let i = 0; i < n; i++) if (D[i]) D[i] = N.outside(b.pos[3 * i], b.pos[3 * i + 1], b.pos[3 * i + 2]);
  }
  if (q.far < mm) {   // a larger zone measures only the corners it reaches anew
    const { index: I, pos: p } = S.M.bodies.find((x) => x.id === q.body), { D, done } = q, far = q.far = 1.02 * mm, measure = (i) => { if (!done[i]) { done[i] = 1; D[i] = q.N.to(p[3 * i], p[3 * i + 1], p[3 * i + 2]); } };
    for (let i = 0; i < D.length; i++) if (D[i] <= far) measure(i); for (let t = 0; t < I.length; t += 3) if (D[I[t]] <= mm || D[I[t + 1]] <= mm || D[I[t + 2]] <= mm) { measure(I[t]); measure(I[t + 1]); measure(I[t + 2]); }
  }
  return q;
}
// What the 3D view hatches: the zones, and the one the card offers
export function zoneMarks() {
  if (S.mode !== 'results' || S.compare || !S.M || isFrame()) return []; const L = zones().map((z) => ({ ...z, mm: S.sel === z.id && S.zoneMm ? S.zoneMm : z.mm, on: S.sel === z.id })), p = S.sel === 'peak' && peakSpot(); if (p?.region) L.push({ body: p.body, region: p.region, mm: S.zoneMm || p.mm, on: true });
  return L.map((z) => { const q = reach(z.region, z.body, z.mm); return { body: q.body, zone: q.D, mm: z.mm, on: z.on }; });
}
// Whether corner i of a body is in a zone, as a test for many corners: the zones are looked up once. null: there are none
export function inZones(Z = zones()) { const L = Z.map((z) => [reach(z.region, z.body, z.mm + 1e-6), z.mm + 1e-6]); return L.length ? (body, i) => L.some(([q, mm]) => q.body === body && q.D[i] <= mm) : null; }
// The tag of the highest stress opens its card where there is something to say about it
export const canLeave = () => { const at = judged()?.at; return at?.xyz ? at : null; };

// One list changed: saved, and judged again from the stresses that are there. body: whose list; make: the new list from the old one
const again = async (body, make, said, sel) => {
  const s = base(), m = added(body) && s.mating_parts.find((x) => x.name === body), o = m || s, L = make([...(o.criteria?.exclude || [])]); o.criteria = { ...o.criteria, exclude: L }; if (!L.length) delete o.criteria.exclude; if (m && !Object.keys(m.criteria).length) delete m.criteria;
  S.zoneMm = 0; S.pop = null; if (!(await save(s, { said }))) return; S.sel = sel?.() ?? null; emit(); act.check();
};
Object.assign(act, {
  zoneSize(v) { const n = typed(v), x = n.v / unit('len')[1]; if (n.why) return act.say(n.why); if (!(x > 0)) return act.say('The distance is a number above 0.'); S.zoneMm = +x.toPrecision(6); emit(); },
  leaveOut() {   // the place of the highest stress and what is around it; an entry that is already there grows instead of being named twice
    const p = peakSpot(); if (!p?.region) return emit(); const x = { region: p.region, distance_mm: S.zoneMm || p.mm };
    return again(p.body, (L) => { const i = L.findIndex((y) => same(entry(y).region, p.region)); if (i < 0) L.push(x); else L[i] = x; return L; }, `The verdict leaves out ${p.what}. Checking again.`, () => zones().find((z) => z.body === p.body && same(z.region, p.region))?.id);
  },
  zoneSet(i) { const z = zones()[i], mm = S.zoneMm; if (!z || !mm) return; return again(z.body, (L) => { L[z.k] = { region: z.region, distance_mm: mm }; return L; }, 'The place that is left out has a new size. Checking again.', () => z.id); },
  zoneBack(i) { const z = zones()[i]; return z && again(z.body, (L) => L.filter((_, j) => j !== z.k), 'It counts again. Checking again.'); },
});
