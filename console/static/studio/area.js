import { placesOf, holeAt, ringLeast } from './places.js';
// A part of a face: a circle around a point, or on a flat face also a box along the axes. Saved as the engine's own regions: the face, and a cylinder or a box that cuts it. No page and no server in here: node can run it.
const num = (x) => typeof x === 'number' && Number.isFinite(x), keys = (o, ...k) => !!o && typeof o === 'object' && !Array.isArray(o) && Object.keys(o).sort().join() === k.sort().join(), r6 = (x) => +x.toFixed(6) || 0, AX = 'xyz';
const others = (n) => [0, 1, 2].filter((i) => i !== n);

// The normal axis of a flat face, 0 to 2, and whether the face lies square to it. A box is cut along the axes, so it needs that; a circle on a slanted face is round only seen along the axis
export function planeOf(dir) { if (!dir) return null; const a = dir.map(Math.abs), n = a.indexOf(Math.max(...a)); return { n, square: a[n] > 1 - 1e-8 }; }

// { kind, face, n: the axis it is cut along, at: its middle on the other two axes, size: [diameter] or [two sides] } of a region of exactly these forms, else null. A circle on a curved face also has deep: the range along the axis that its layer of the face lies in, and z: where in it the middle lies
export function readArea(r) {
  if (!(keys(r, 'and') || (keys(r, 'and', 'body') && typeof r.body === 'string' && r.body !== '*')) || !Array.isArray(r.and) || r.and.length < 2 || r.and.length > 3) return null; const f = r.and.find((x) => keys(x, 'faces')), o = r.and.length === 3 ? r.and.find((x) => keys(x, 'cylinder')) : r.and.find((x) => x !== f), q = r.and.length === 3 ? r.and.find((x) => x !== f && x !== o) : null; if (!f || !Array.isArray(f.faces) || f.faces.length !== 1 || !Number.isInteger(f.faces[0])) return null; const face = f.faces[0], on = r.body && r.body !== 'PART' ? { body: r.body } : {};   // body: another solid of the part's file
  if (keys(o, 'cylinder')) { const c = o.cylinder, n = AX.indexOf(c?.axis); if (!keys(c, 'center', 'axis', 'radius', 'inside') || c.axis?.length !== 1 || n < 0 || c.inside !== true || !num(c.radius) || !(c.radius > 0) || !Array.isArray(c.center) || c.center.length !== 3 || !c.center.every(num)) return null; let deep = null; if (r.and.length === 3) { deep = q?.box?.[AX[n]]; if (!keys(q, 'box') || !keys(q.box, AX[n]) || !Array.isArray(deep) || deep.length !== 2 || !deep.every(num) || !(deep[0] < deep[1])) return null; } return { kind: 'circle', face, n, at: others(n).map((i) => c.center[i]), size: [r6(2 * c.radius)], ...(deep ? { deep: [...deep], z: c.center[n] } : {}), ...on }; }
  if (r.and.length === 3) return null;
  if (keys(o, 'box')) { const b = o.box, k = b && typeof b === 'object' ? Object.keys(b).sort() : [], n = [0, 1, 2].find((i) => !k.includes(AX[i])); if (k.length !== 2 || !k.every((a) => a.length === 1 && AX.includes(a) && Array.isArray(b[a]) && b[a].length === 2 && b[a].every(num) && b[a][0] < b[a][1])) return null; return { kind: 'box', face, n, at: k.map((a) => r6((b[a][0] + b[a][1]) / 2)), size: k.map((a) => r6(b[a][1] - b[a][0])), ...on }; }
  return null;
}
// It is that area only on a face it cuts straight through: a cylinder along the face, or a box on a slanted one, is something else. On a curved face the range has to be there
export const suits = (a, f) => { if (a.deep) return !!f && !f.flat; const p = f?.flat && planeOf(f.dir); return !!p && p.n === a.n && (a.kind === 'circle' || p.square); };
export function makeArea(a, depth = 0) {   // depth: where the face lies along the axis; the engine does not need it, a reader of the setup does
  const [u, v] = others(a.n), c = [0, 0, 0]; c[a.n] = r6(depth); c[u] = r6(a.at[0]); c[v] = r6(a.at[1]);
  return { and: [{ faces: [a.face] }, a.kind === 'circle' ? { cylinder: { center: c, axis: AX[a.n], radius: +(a.size[0] / 2).toPrecision(12), inside: true } } : { box: Object.fromEntries([u, v].map((i, k) => [AX[i], [r6(a.at[k] - a.size[k] / 2), r6(a.at[k] + a.size[k] / 2)]])) }, ...(a.deep ? [{ box: { [AX[a.n]]: a.deep.map(r6) } }] : [])], ...(a.body ? { body: a.body } : {}) };
}
export const inArea = (a, p) => { if (a.deep && !(p[a.n] > a.deep[0] && p[a.n] < a.deep[1])) return false; const d = others(a.n).map((i, k) => p[i] - a.at[k]); return a.kind === 'circle' ? Math.hypot(...d) <= a.size[0] / 2 : d.every((x, k) => Math.abs(x) <= a.size[k] / 2); };

// Where the point lies on the face along the axis, or null where the face has no material there: in a hole, or beside it. T: its triangles, three corners each. near: of several layers the one closest to this depth
export function onFace(T, n, at, near = null) {
  const [u, v] = others(n); let best = null; for (const [A, B, C] of T) {
    const d = (B[u] - A[u]) * (C[v] - A[v]) - (C[u] - A[u]) * (B[v] - A[v]); if (!d) continue; const s = ((at[0] - A[u]) * (C[v] - A[v]) - (C[u] - A[u]) * (at[1] - A[v])) / d, t = ((B[u] - A[u]) * (at[1] - A[v]) - (at[0] - A[u]) * (B[v] - A[v])) / d;
    if (s >= -1e-6 && t >= -1e-6 && s + t <= 1 + 1e-6) { const z = A[n] + s * (B[n] - A[n]) + t * (C[n] - A[n]); if (near == null) return z; if (best == null || Math.abs(z - near) < Math.abs(best - near)) best = z; }
  } return best;
}
const sub = (a, b) => a.map((x, i) => x - b[i]), cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
// The way a curved face looks at a point on it: across the triangle that holds the point
export function lookAt(T, p) {
  let best = null, d0 = Infinity; for (const [A, B, C] of T) { const m = cross(sub(B, A), sub(C, A)), q = dot(m, m); if (!q) continue; const w = sub(p, A), s = dot(cross(w, sub(C, A)), m) / q, t = dot(cross(sub(B, A), w), m) / q, d = Math.abs(dot(w, m)) / Math.sqrt(q) + Math.sqrt(q) ** 0.5 * Math.max(0, -s, -t, s + t - 1); if (d < d0) { d0 = d; best = m.map((x) => x / Math.sqrt(q)); } } return best;
}
// Lowest and highest place along the axis of what a triangle has inside the circle, or null when it has nothing there. on: which of its three edges cross the circle
function part(t, n, at, r) {
  const o = others(n), P = t.map((c) => o.map((i, k) => c[i] - at[k])), z = t.map((c) => c[n]), L = [], on = [];
  for (let i = 0; i < 3; i++) { const j = (i + 1) % 3, d = [P[j][0] - P[i][0], P[j][1] - P[i][1]], a = dot(d, d), b = dot(P[i], d), c = dot(P[i], P[i]) - r * r, h = b * b - a * c; if (c <= 0) L.push(z[i]); if (!a || h <= 0) { on.push(c <= 0); continue; } const [s, e] = [-1, 1].map((k) => (-b + k * Math.sqrt(h)) / a); on.push(s < 1 && e > 0); for (const q of [s, e]) if (q >= 0 && q <= 1) L.push(z[i] + q * (z[j] - z[i])); }
  const [e, f] = [1, 2].map((k) => [P[k][0] - P[0][0], P[k][1] - P[0][1]]), D = e[0] * f[1] - e[1] * f[0]; if (D) { const a = z[1] - z[0], b = z[2] - z[0], g = [(a * f[1] - b * e[1]) / D, (b * e[0] - a * f[0]) / D], l = Math.hypot(...g); for (const k of [-1, 1]) { const p = l ? g.map((x) => (k * r * x) / l) : [0, 0], w = [p[0] - P[0][0], p[1] - P[0][1]], s = (w[0] * f[1] - w[1] * f[0]) / D, q = (e[0] * w[1] - e[1] * w[0]) / D; if (s >= 0 && q >= 0 && s + q <= 1) L.push(z[0] + s * a + q * b); } }
  return L.length ? { lo: Math.min(...L), hi: Math.max(...L), on } : null;
}
// The layer of a curved face that a circle means: what hangs together with its middle inside the circle. A tube has its far side in the same face, and a cylinder goes on through it.
// { deep: the range along the axis, half way to the next layer on each side, z: the depth of the middle } or { why }: 'off' no face there, 'steep' it reaches round to where the face runs along the axis, 'near' another layer at the same depth
export function layerOf(T, n, at, r, near) {
  const z = onFace(T, n, at, near); if (z == null) return { why: 'off' }; const eps = 1e-6 * (1 + Math.abs(z)), Q = [], by = new Map(), key = (a, b) => [a, b].map((p) => p.map((x) => x.toFixed(4)).join()).sort().join('|');
  for (const t of T) { const p = part(t, n, at, r); if (!p) continue; const i = Q.push({ t, ...p }) - 1; p.on.forEach((on, k) => { if (on) { const e = key(t[k], t[(k + 1) % 3]); by.set(e, [...(by.get(e) || []), i]); } }); }
  const go = Q.flatMap((q, i) => { const d = onFace([q.t], n, at); return d != null && Math.abs(d - z) <= eps ? [i] : []; }), seen = new Set(go); while (go.length) { const q = Q[go.pop()]; q.on.forEach((on, k) => { if (on) for (const j of by.get(key(q.t[k], q.t[(k + 1) % 3]))) if (!seen.has(j)) { seen.add(j); go.push(j); } }); }
  let lo = Infinity, hi = -Infinity, down = -Infinity, up = Infinity, side = 0; for (const i of seen) { const { t, lo: a, hi: b } = Q[i], m = cross(sub(t[1], t[0]), sub(t[2], t[0])), w = m[n] / Math.hypot(...m); if (Math.abs(w) < 0.2 || (side && Math.sign(w) !== side)) return { z, why: 'steep' }; side = Math.sign(w) || side; lo = Math.min(lo, a); hi = Math.max(hi, b); }
  for (const [i, q] of Q.entries()) if (!seen.has(i)) { if (q.hi < lo) down = Math.max(down, q.hi); else if (q.lo > hi) up = Math.min(up, q.lo); else return { z, why: 'near' }; }
  const Z = T.flatMap((t) => t.map((c) => c[n])), a = Z.reduce((x, y) => Math.min(x, y)), b = Z.reduce((x, y) => Math.max(x, y)), far = b - a + 1; return { z, deep: [down > -Infinity ? (down + lo) / 2 : a - far, up < Infinity ? (up + hi) / 2 : b + far] };
}
// Loads act on whole element faces, so an area has to hold one for sure. The element around its middle is inside when no edge is longer than half the area: with edges up to one and a half times the element size that takes three elements across
const ACROSS = 3;
export const sizeAt = (mesh, face) => { const L = [mesh?.size_mm, ...(mesh?.local || []).filter((l) => l?.faces?.includes?.(face)).map((l) => l.size_mm)].filter((x) => num(x) && x > 0); return L.length ? Math.min(...L) : null; };
export const least = (h) => (h ? +(ACROSS * h).toPrecision(6) : 0);
// what is wrong with it in plain words, or ''
export function wrongArea(a, T, h) {
  const it = a.kind === 'circle' ? 'circle' : 'box'; const hole = !a.deep && onFace(T, a.n, a.at) == null && holeAt(placesOf(T, a.n), a.at); if (hole) { const m = ringLeast(hole, h); return Math.min(...a.size) < m * (1 - 1e-9) || Math.min(...a.size) <= 2.02 * hole.r ? `The ${it} has to reach past the hole: at least ${+Math.max(m, 2.1 * hole.r).toPrecision(4)} mm ${it === 'circle' ? 'wide' : 'on each side'}${h ? ` with elements of ${+h.toPrecision(4)} mm` : ''}.` : ''; }
  if (onFace(T, a.n, a.at) == null) return `The middle of the ${it} is not on Face ${a.face}. Click a point on the face, or type one that lies on it.`; const m = least(h), why = a.deep && layerOf(T, a.n, a.at, a.size[0] / 2, a.z).why;
  if (why) return why === 'near' ? `Another part of Face ${a.face} lies in this circle at the same height. Make the circle smaller, or move it.` : `The circle reaches round to the steep side of Face ${a.face}, seen along ${AX[a.n].toUpperCase()}. Make it smaller, or move it.`;
  return Math.min(...a.size) < m * (1 - 1e-9) ? `The ${it} is too small for this mesh. With elements of ${+h.toPrecision(4)} mm it has to be at least ${+m.toPrecision(4)} mm ${it === 'circle' ? 'wide' : 'on each side'}. Make it bigger, or set a finer mesh on this face.` : '';
}
// How much of a flat face lies inside the area, mm²: a circle or a box may hang over the edge or a hole. slope: of the face's normal along the axis
export function covered(a, T, slope = 1) {
  const o = others(a.n), N = 96, w = (2 * Math.PI) / N, r = (a.size[0] / 2) * Math.sqrt(w / Math.sin(w)), [p, q] = a.size, B = a.kind === 'circle' ? Array.from({ length: N }, (_, i) => [r * Math.cos(i * w), r * Math.sin(i * w)]) : [[-p, -q], [p, -q], [p, q], [-p, q]].map((x) => x.map((y) => y / 2)), size = (P) => P.reduce((s, x, i) => { const y = P[(i + 1) % P.length]; return s + (x[0] * y[1] - y[0] * x[1]) / 2; }, 0); let all = 0;
  for (const t of T) { let P = B; const Q = t.map((c) => o.map((i, k) => c[i] - a.at[k])), m = size(Q), s = Math.sign(m); if (!s || [0, 1].some((k) => Q.every((x) => x[k] > (a.size[k] ?? p) / 2) || Q.every((x) => x[k] < -(a.size[k] ?? p) / 2))) continue;
    if (Q.every((x) => (a.kind === 'circle' ? Math.hypot(...x) <= p / 2 : Math.abs(x[0]) <= p / 2 && Math.abs(x[1]) <= q / 2))) { all += Math.abs(m); continue; }
    for (let i = 0; i < 3 && P.length; i++) { const u = Q[i], v = Q[(i + 1) % 3], d = (x) => s * ((v[0] - u[0]) * (x[1] - u[1]) - (v[1] - u[1]) * (x[0] - u[0])); P = P.flatMap((x, j) => { const y = P[(j + 1) % P.length], e = d(x), f = d(y), cut = (e > 0) !== (f > 0) && e !== f ? [x.map((c, k) => c + (y[k] - c) * e / (e - f))] : []; return e > 0 ? [x, ...cut] : cut; }); } all += Math.abs(size(P)); }
  return all / Math.abs(slope);
}
// The largest element, in two digits, that a too small area can do with; null when a finer mesh does not help
export function finerFor(a, T, h) {
  if (!h || !wrongArea(a, T, h)) return null; const q = !a.deep && onFace(T, a.n, a.at) == null && holeAt(placesOf(T, a.n), a.at), x = (Math.min(...a.size) - (q ? 2 * q.r : 0)) / ACROSS; if (!(x >= h / 10)) return null;
  const p = 10 ** (Math.floor(Math.log10(x)) - 1), f = +(Math.floor(x / p + 1e-9) * p).toPrecision(2); return wrongArea(a, T, f) ? null : f;
}
// A first one to change: around the point, 40 % of the narrow side of the face, as large as the mesh needs, in a round number
export function firstArea(kind, face, n, at, box, h) {
  const w = others(n).map((i) => box.hi[i] - box.lo[i]), nice = (x) => +Math.max(x, least(h)).toPrecision(2), up = (x) => { const y = nice(x); return y < least(h) ? least(h) : y; }; return { kind, face, n, at: at.map((x) => +x.toFixed(3)), size: kind === 'circle' ? [up(0.4 * Math.min(...w))] : w.map((x) => up(0.4 * x)) };
}
