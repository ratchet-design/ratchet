// Where things are on the model on screen: faces of a setup region, the standard views, and what a click hits.
import { S } from '../store.js';
import { bounds, faceInfo, trisOn } from '../surface.js';
import * as F from '../../fea-model.js';
import { readArea, suits } from '../area.js';

// the setup being edited, else the saved one
export const setup = () => S.draft || S.b?.setup_ui || S.b?.setup || null;
const cache = new WeakMap(), of = (M) => { let c = cache.get(M); if (!c) cache.set(M, c = {}); if (c.rev !== M.rev) { c.rev = M.rev; c.at = {}; } return c.at; };
export function faceOf(ids, body = 'part') { if (!S.M || !ids?.length) return null; const c = of(S.M), k = `${body}:${ids}`; return k in c ? c[k] : (c[k] = faceInfo(S.M, ids, body)); }
export function box() { const c = of(S.M); return c.box || (c.box = bounds(S.M)); }
export const span = () => (S.M ? Math.hypot(...box().size) : 0);   // the diagonal, the measure for everything drawn on the part
const own = new WeakMap();
export function numbered(id) { const b = S.M?.bodies.find((x) => x.id === id); if (!b) return false; if (!own.has(b)) own.set(b, b.faceOf.some((f) => f >= 0 && f < 100000)); return own.get(b); }   // a body whose faces have the numbers of the STEP: the part, and each solid of its file
export const mainBody = () => (S.M?.bodies.some((b) => b.id === 'part') ? 'part' : S.M?.bodies[0]?.id);

// The circle or the box on a face that a region is (area.js), or null: any other region, and one that means something else on this face
export function areaOf(region, s = setup()) {
  let r = region; for (let i = 0; i < 8 && typeof r === 'string' && r !== 'ALL'; i++) r = s?.regions?.[r]; let a = S.M && r?.and ? readArea(r) : null; if (!a) return null; const m = movedOf(r); if (m?.now) a = readArea(m.now); return (!a.body || numbered(a.body)) && suits(a, faceOf([a.face], a.body || mainBody())) ? a : null;
}
// Where a change of the shape put the circles and boxes of the setup (areas.py): { was: the region as written, now: where it belongs, or null, why }. The two halves of a region the other way round are another region: somebody said that it stays (ui/area.js)
export const areasMoved = () => (S.sees === 'live' && S.head?.areas) || S.b?.areas || NONE;
const NONE = [], text = (r) => JSON.stringify([!!r.and[0].faces, readArea(r)]);
export const movedOf = (r) => { const L = areasMoved(); if (!L.length || !r?.and || !readArea(r)) return null; const t = text(r); return L.find((x) => text(x.was) === t) || null; };
export function trisOf(face, body = mainBody()) { const b = S.M?.bodies.find((x) => x.id === body), T = []; b?.faceOf.forEach((f, t) => { if (f === face) T.push([0, 1, 2].map((q) => { const i = 3 * b.index[3 * t + q]; return [b.pos[i], b.pos[i + 1], b.pos[i + 2]]; })); }); return T; }

// The faces a region means. A region made of planes and cylinders is tested on the middle points of the triangles, which lie on it only for flat ones, so its vertices decide
export function facesOf(region, s = setup()) {
  let r = region; for (let i = 0; i < 8 && typeof r === 'string' && r !== 'ALL'; i++) r = s?.regions?.[r]; if (r == null || r === 'ALL') return []; if (Array.isArray(r)) return r.map(Number); if (Array.isArray(r.faces)) return r.faces.map(Number); if (parted(r)) return r.or.flatMap((x) => facesOf(x, s)); if (r.or?.length && r.or.every((x) => Array.isArray(x?.faces))) return r.or.flatMap((x) => x.faces.map(Number)); const a = areaOf(r, s); if (a) return [a.face];
  const ring = r.and?.length > 1 && r.and.find((x) => x?.cylinder?.inside === true); if (ring) { const L = r.and.filter((x) => x !== ring), F = facesOf(L.length > 1 ? { ...r, and: L } : { ...L[0], ...(r.body ? { body: r.body } : {}) }, s); if (F.length === 1 && faceOf(F, bodyOfRegion(r, s))?.flat) return F; }   // a ring around a hole of a flat face: that face
  const on = r.body || r.and?.find((x) => x?.body)?.body, b = S.M?.bodies.find((x) => x.id === on) || S.M?.bodies.find((x) => x.id === mainBody()); if (!b) return []; const c = of(S.M), k = `r:${JSON.stringify(r)}`; if (k in c) return c[k];
  const inside = F.regionPred(r, s?.regions || {}, span()), hits = new Map(); b.faceOf.forEach((f, t) => { const n = [0, 1, 2].every((q) => { const i = 3 * b.index[3 * t + q]; return inside([b.pos[i], b.pos[i + 1], b.pos[i + 2]]); }), h = hits.get(f) || [0, 0]; h[n ? 0 : 1]++; hits.set(f, h); });
  return (c[k] = [...hits].filter(([, h]) => h[0] > h[1]).map(([f]) => f));
}
export const bodyOfRegion = (region, s = setup()) => { let r = region; for (let i = 0; i < 8 && typeof r === 'string'; i++) r = s?.regions?.[r]; const b = r?.body && r.body !== '*' ? r.body : (r?.and || r?.or)?.find((x) => x?.body)?.body; return b && S.M?.bodies.some((x) => x.id === b) ? b : mainBody(); };

// The faces of a region, body by body: one load may lie on several solids
const parted = (r) => r?.or?.length > 1 && r.or.every((x) => x?.body);   // every one of them says its own body
export function sidesOf(region, s = setup()) {
  let r = region; for (let i = 0; i < 8 && typeof r === 'string' && r !== 'ALL'; i++) r = s?.regions?.[r]; const F = facesOf(region, s), one = [{ body: bodyOfRegion(region, s), faces: F }]; if (parted(r)) { const by = new Map(); for (const x of r.or) { const b = bodyOfRegion(x, s); by.set(b, [...(by.get(b) || []), ...facesOf(x, s)]); } return [...by].map(([body, faces]) => ({ body, faces })); } if (!(r?.or?.length > 1) || !r.or.every((x) => Array.isArray(x?.faces))) return one;
  const by = new Map(); for (const x of r.or) { const b = bodyOfRegion({ body: x.body ?? r.body }, s); by.set(b, [...(by.get(b) || []), ...x.faces.map(Number)]); } return [...by].map(([body, faces]) => ({ body, faces }));
}

export const areaIn = (region, s = setup()) => (region == null ? 0 : sidesOf(region, s).reduce((sum, o) => sum + (o.faces.length ? faceOf(o.faces, o.body)?.area || 0 : 0), 0));   // mm², 0: not known
export function facesAll(body) { const c = of(S.M), k = `all:${body}`; return c[k] || (c[k] = [...new Set(S.M.bodies.find((x) => x.id === body)?.faceOf || [])].filter((f) => f >= 0 && f < 100000)); }

// The first view: a flat part from its flat side with a slight tilt, anything else from a corner. z is up unless the part is flat in z.
export function home() {
  if (!S.M) return { dir: [1, -0.9, 0.75], up: [0, 0, 1] };   // the rows say up and down before the model is there
  const b = box(), s = [0, 1, 2].map((i) => b.hi[i] - b.lo[i]), thin = s.indexOf(Math.min(...s)), flat = s[thin] < 0.25 * Math.max(...s) && Math.max(...s) > 0; if (!flat) return { dir: [1, -0.9, 0.75], up: [0, 0, 1] };
  const h = thin === 0 ? { dir: [1, -0.34, 0.3], up: [0, 0, 1] } : thin === 1 ? { dir: [0.34, -1, 0.3], up: [0, 0, 1] } : { dir: [-0.3, -0.36, 1], up: [0, 1, 0] }, long = s.indexOf(Math.max(...s));
  if (s[long] > 3 * s[3 - thin - long]) h.dir[long] = 0.6 * Math.sign(h.dir[long]); return h;   // a bar is turned further, so that its end, where it is held or loaded, can be clicked also when it fills a wide window
}
const Z = [0, 0, 1], Y = [0, 1, 0];
export function view(name) {   // front looks at the wide side of the part; the names stay the same for every part
  const h = home(), up = h.up; if (name === 'home') return h; const z = up[2] === 1;
  return { iso: { dir: z ? [1, -0.9, 0.75] : [0.9, 0.75, 1], up }, front: { dir: z ? [0, -1, 0] : Z, up }, back: { dir: z ? Y : [0, 0, -1], up }, right: { dir: [1, 0, 0], up }, left: { dir: [-1, 0, 0], up }, top: { dir: z ? Z : Y, up: z ? Y : [0, 0, -1] }, bottom: { dir: z ? [0, 0, -1] : [0, -1, 0], up: z ? [0, -1, 0] : Z } }[name] || h;
}
// The flat faces of a body: { number: { area, dir, mid, box } }
export function flats(body) {
  const c = of(S.M), k = `flats:${body}`; if (c[k]) return c[k]; const b = S.M.bodies.find((x) => x.id === body), F = new Map();
  b?.faceOf.forEach((g, t) => {
    if (g < 0 || g >= 100000) return; const P = [0, 1, 2].map((q) => { const i = 3 * b.index[3 * t + q]; return [b.pos[i], b.pos[i + 1], b.pos[i + 2]]; }), u = P[1].map((x, a) => x - P[0][a]), v = P[2].map((x, a) => x - P[0][a]), n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], A = Math.hypot(...n) / 2;
    let f = F.get(g); if (!f) F.set(g, f = { area: 0, dir: [0, 0, 0], mid: [0, 0, 0], box: { lo: [Infinity, Infinity, Infinity], hi: [-Infinity, -Infinity, -Infinity] } }); f.area += A;
    for (let a = 0; a < 3; a++) { f.dir[a] += n[a] / 2; f.mid[a] += A * (P[0][a] + P[1][a] + P[2][a]) / 3; for (const p of P) { f.box.lo[a] = Math.min(f.box.lo[a], p[a]); f.box.hi[a] = Math.max(f.box.hi[a], p[a]); } }
  });
  for (const [g, f] of F) { const l = Math.hypot(...f.dir); if (!(l > 0.999 * f.area) || !l) { F.delete(g); continue; } f.dir = f.dir.map((x) => x / l); f.mid = f.mid.map((x) => x / f.area); } return (c[k] = F);
}
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], reach = (B, d) => d.reduce((s, x, a) => s + x * (x > 0 ? B.hi[a] : B.lo[a]), 0), boxOf = (id) => { const c = of(S.M), k = `box:${id}`; return c[k] || (c[k] = bounds(S.M, [id])); };   // reach: how far a box goes along a direction
// another body lies in front of this flat face: it touches it or the face looks at it
export function covered(id, body) {
  const c = of(S.M), k = `covered:${body}:${id}`; if (k in c) return c[k]; const f = flats(body).get(id), e = 1e-4 * span(); if (!f) return (c[k] = false); const i = f.dir.map(Math.abs).indexOf(Math.min(...f.dir.map(Math.abs))), u = [0, 1, 2].map((a) => (a === i) - f.dir[i] * f.dir[a]), v = [f.dir[1] * u[2] - f.dir[2] * u[1], f.dir[2] * u[0] - f.dir[0] * u[2], f.dir[0] * u[1] - f.dir[1] * u[0]], at = dot(f.mid, f.dir);
  return (c[k] = S.M.bodies.some((b) => {
    if (b.id === body || reach(boxOf(b.id), f.dir) < at + e) return false; const L = [Infinity, Infinity], H = [-Infinity, -Infinity];
    for (let q = 0; q < b.pos.length; q += 3) { const p = [b.pos[q], b.pos[q + 1], b.pos[q + 2]]; if (dot(p, f.dir) > at + e) [u, v].forEach((d, s) => { const x = dot(p, d); if (x < L[s]) L[s] = x; if (x > H[s]) H[s] = x; }); }
    return [u, v].every((d, s) => { const l = Math.hypot(...d) * e; return L[s] < reach(f.box, d) - l && H[s] > -reach(f.box, d.map((x) => -x)) + l; });
  }));
}
export const outermost = (id, body) => { const f = flats(body).get(id); return !!f && S.M.bodies.every((b) => reach(boxOf(b.id), f.dir) < dot(f.mid, f.dir) + 1e-4 * span()); };   // nothing of the assembly goes further than this face
// The flat face at the far end: it looks the other way than this one and is the farthest behind it, over all solids or only over some, { body, face } or null. One that another body covers does not count.
export function farFace(id, body = mainBody(), only = null) {
  const f = S.M && flats(body).get(id); if (!f) return null; const B = only || S.M.bodies.map((b) => b.id).filter(numbered), one = B.length === 1 && B[0] === body, e = 1e-6 * span(), L = [];
  for (const b of B) for (const [g, q] of flats(b)) {
    const d = dot(f.mid, f.dir) - dot(q.mid, f.dir); if (d <= e || dot(q.dir, f.dir) > -0.999) continue;
    if (one && ![0, 1, 2].every((a) => Math.abs(f.dir[a]) > 0.7 || (q.box.lo[a] < f.box.hi[a] && q.box.hi[a] > f.box.lo[a]))) continue; if (!covered(g, b)) L.push({ body: b, face: g, d, area: q.area });
  }
  const most = one ? 0 : 0.05 * Math.max(...L.map((x) => x.area)); let o = null; for (const x of L) if (x.area >= most && (!o || x.d > o.d + e || (x.d > o.d - e && x.area > o.area))) o = x;   // the end of a screw is no far end
  return o && { body: o.body, face: o.face };
}
export const faceName = (id) => (id >= 100000 ? 'Face' : `Face ${id}`);
// The axis a round face turns about, or a flat one points along: x, y or z
export function axisOfFace(ids, body = mainBody()) {
  const b = S.M?.bodies.find((x) => x.id === body), s = [0, 0, 0]; if (!b) return 'z'; let flat = null; const f = faceOf(ids, body); if (f?.flat) flat = f.dir;
  if (!flat) trisOn(b, ids).forEach((t) => { for (let q = 0; q < 3; q++) { const i = 3 * b.index[3 * t + q]; for (let a = 0; a < 3; a++) s[a] += b.normal[i + a] ** 2; } });
  const v = flat ? flat.map((x) => -Math.abs(x)) : s; return 'xyz'[v.indexOf(Math.min(...v))];
}
export const thinAxis = () => { const s = box().size; return s.indexOf(Math.min(...s)); };   // across which a section shows most
// How many times the bend is drawn: a round number that makes the largest move about 7 % of the part, unless the user set one
export function bendOf(M) { if (S.bendK) return S.bendK; let m = M?.span?.umag?.[1] || 0; if (!m) for (const b of M?.bodies || []) if (b.disp) for (let i = 0; i < b.disp.length; i += 3) m = Math.max(m, Math.hypot(b.disp[i], b.disp[i + 1], b.disp[i + 2])); if (!m) return 0; const k = 0.07 * span() / m, p = 10 ** Math.floor(Math.log10(k)); return Math.max(1, Math.round(k / p) * p); }
