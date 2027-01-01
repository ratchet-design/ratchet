// Reading a whole face, a whole edge or a line between two points with the Probe: the lowest, highest and mean value on the face, or the value along the way as a curve, each with its numbers as a file.
import { S, act, emit, isFrame } from './store.js';
import { faceName } from './view/pick.js'; import { hold } from './surface.js'; import { topped } from './probed.js';
import { field } from './ui/readout.js';
import { esc, num } from './ui/dom.js'; import { show, unit } from './units.js';

const PLAIN = ['worst_case'], RATIO = ['sf', 'fatigue_n', 'fdm_n'];   // numbers of things have no mean, and a mean safety factor says nothing
export const kinds = () => (S.M && !isFrame() && !PLAIN.includes(S.show) ? [['point', 'Point'], ['face', 'Whole face'], ['edge', 'Along edge'], ['line', 'Along line']] : []);
const way = () => (kinds().length ? S.reads || 'point' : 'point');
act.reads = (k) => { S.reads = k; S.on = null; emit(); };
// A click of the Probe on the model; false leaves it to the point probe (main.js)
export function onFace(p) { if (way() === 'point') return false; if (p) { const q = { body: p.body, face: p.face, tri: p.tri, w: p.w, mesh: null }, first = way() === 'line' && S.on?.ends?.length === 1 && S.on.body === p.body ? S.on.ends : []; S.on = { way: way(), body: p.body, face: p.face, at: p.at, ends: way() === 'line' ? [...first, q] : null }; } emit(); return true; }

const at3 = (b, v) => [b.pos[3 * v], b.pos[3 * v + 1], b.pos[3 * v + 2]], gap = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
// { lo, hi, mean, area, points: the corners of the face with a value }. The mean counts every bit of area alike; a value runs straight over a triangle
export function overFace(b, face, F) {
  let A = 0, sum = 0; const seen = new Set(); b.faceOf.forEach((f, t) => {
    if (f !== face) return; const q = [b.index[3 * t], b.index[3 * t + 1], b.index[3 * t + 2]], [x, y, z] = q.map((v) => at3(b, v)), u = y.map((c, i) => c - x[i]), w = z.map((c, i) => c - x[i]); const a = Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]) / 2, m = (F[q[0]] + F[q[1]] + F[q[2]]) / 3;
    for (const v of q) if (F[v] === F[v]) seen.add(v); if (m === m) { A += a; sum += a * m; }
  });
  const points = [...seen], V = points.map((v) => F[v]); return points.length ? { lo: V.reduce((a, c) => Math.min(a, c)), hi: V.reduce((a, c) => Math.max(a, c)), mean: sum / A, area: A, points } : null;
}
// The edge of the face nearest to a point: its corners in order. An edge ends where another face begins on its far side
export function edgeOf(b, face, at) {
  const N = 2 ** 26, key = (u, v) => Math.min(b.node[u], b.node[v]) * N + Math.max(b.node[u], b.node[v]), sides = new Map(), mine = [];
  b.faceOf.forEach((f, t) => { for (let k = 0; k < 3; k++) { const u = b.index[3 * t + k], v = b.index[3 * t + (k + 1) % 3], q = key(u, v); if (f === face) mine.push([u, v, q]); else (sides.get(q) || sides.set(q, []).get(q)).push(f); } });
  const times = new Map(); for (const [, , q] of mine) times.set(q, (times.get(q) || 0) + 1); const rim = mine.filter(([, , q]) => times.get(q) === 1).map(([u, v, q]) => ({ u, v, on: (sides.get(q) || [-1])[0] })); if (!rim.length) return null;
  const far = ({ u, v }) => { const a = at3(b, u), c = at3(b, v), d = c.map((x, i) => x - a[i]), l = d[0] ** 2 + d[1] ** 2 + d[2] ** 2, k = l ? Math.max(0, Math.min(1, d.reduce((s, x, i) => s + x * (at[i] - a[i]), 0) / l)) : 0; return gap(at, a.map((x, i) => x + k * d[i])); };
  const first = rim.reduce((m, e) => (far(e) < far(m) ? e : m)), next = new Map(), prev = new Map(); for (const e of rim) if (e.on === first.on) { next.set(e.u, e); prev.set(e.v, e); }   // the triangles of a face all turn the same way, so its rim runs one way round
  const line = [first.u, first.v], used = new Set([first]); for (let e; (e = next.get(line.at(-1))) && !used.has(e);) { used.add(e); line.push(e.v); } for (let e; (e = prev.get(line[0])) && !used.has(e);) { used.add(e); line.unshift(e.u); } return line;
}
function along(b, line, F) { let s = 0; return line.map((v, i) => { const p = at3(b, v); if (i) s += gap(p, at3(b, line[i - 1])); return { s, p, v: F[v] }; }); }

// The straight way over the surface from one point to another: the cut of a plane that holds both points and stands on the surface. a, b: { tri, w, n } (surface.js hold).
// [{ s, p, v }] the shorter way round, or null when the surface has no such way, as with a hole in between
export function lineOf(b, a, c, F) {
  const P = [a, c].map((q) => [0, 1, 2].map((i) => q.tri.reduce((s, v, k) => s + b.pos[3 * v + i] * q.w[k], 0))), d = P[1].map((x, i) => x - P[0][i]), L = Math.hypot(...d); if (!L) return null;
  const up = a.n.map((x, i) => x + c.n[i]), m = [d[1] * up[2] - d[2] * up[1], d[2] * up[0] - d[0] * up[2], d[0] * up[1] - d[1] * up[0]], l = Math.hypot(...m); if (l < 1e-6 * L) return null;
  const N = 2 ** 26, ends = (t) => [0, 1, 2].map((k) => b.index[3 * t + k]), key = (u, v) => Math.min(b.node[u], b.node[v]) * N + Math.max(b.node[u], b.node[v]), at = (q) => b.faceOf.findIndex((_, t) => q.tri.every((v, k) => b.index[3 * t + k] === v)), from = at(a), to = at(c); if (from < 0 || to < 0) return null;
  const value = (q) => q.tri.reduce((s, v, k) => s + F[v] * q.w[k], 0), first = { p: P[0], v: value(a) }, last = { p: P[1], v: value(c) }, done = (Q) => { let s = 0; return Q.map((q, i) => { if (i) s += gap(q.p, Q[i - 1].p); return { ...q, s }; }); }; if (from === to) return done([first, last]);
  for (const off of [0, 1e-7, -1e-7, 1e-5, -1e-5]) {   // a hair to the side when the plane runs exactly through corners
    const far = (v) => m.reduce((s, x, i) => s + x * (b.pos[3 * v + i] - P[0][i]), 0) / l - off * L, cut = new Map();
    b.faceOf.forEach((_, t) => { const T = ends(t), D = T.map((v) => far(v) >= 0); if (D[0] === D[1] && D[1] === D[2]) return; for (let k = 0; k < 3; k++) if (D[k] !== D[(k + 1) % 3]) { const u = T[k], v = T[(k + 1) % 3], q = key(u, v); (cut.get(q) || cut.set(q, []).get(q)).push({ t, q, u, v }); } });
    const of = new Map(); for (const E of cut.values()) for (const e of E) (of.get(e.t) || of.set(e.t, []).get(e.t)).push(e); if (!of.has(from) || !of.has(to)) continue;
    const spot = ({ u, v }) => { const x = far(u), k = x / (x - far(v)), A = at3(b, u), B = at3(b, v); return { p: A.map((y, i) => y + k * (B[i] - y)), v: F[u] + k * (F[v] - F[u]) }; };
    const ways = of.get(from).map((out) => { const Q = [first]; let t = from, e = out; for (let n = 0; n <= of.size; n++) { const x = spot(e), i = cut.get(e.q).find((y) => y.t !== t); Q.push(x); if (!i) return null; const y = spot(i); if (Math.abs(y.v - x.v) > 1e-9 * Math.abs(x.v)) Q.push(y); t = i.t; if (t === to) return done([...Q, last]); if (t === from) return null; e = of.get(t).find((z) => z.q !== e.q); if (!e) return null; } return null; }).filter(Boolean);
    return ways.length ? ways.reduce((x, y) => (y.at(-1).s < x.at(-1).s ? y : x)) : null;
  }
  return null;
}

const body = () => S.on && S.mode === 'results' && S.tool === 'probe' && !S.compare && S.sees && S.sees !== 'cad' ? S.M?.bodies.find((b) => b.id === S.on.body) : null;
let had = null;   // a face is read once for one state of the model
function read() {
  const b = body(), F = b?.fields[S.show]; if (!F) return null; const k = [b.index, S.M.rev, S.show, S.on, S.sees]; if (had && had.k.every((x, i) => x === k[i])) return had.r;
  let r = null; if (S.on.way === 'face') r = overFace(b, S.on.face, F); else if (S.on.way === 'line') { const E = S.on.ends || [], L = E.length === 2 && E.every((q) => hold(q, S.M)) ? lineOf(b, ...E, F) : null; if (L) r = { line: L }; } else { const L = edgeOf(b, S.on.face, S.on.at); if (L) r = { line: along(b, L, F) }; } had = { k, r: r && { ...r, b, F } }; return had.r;
}
// What stands out on the model: the face that is read, or the line of the edge (view/annotations.js)
export const readMarks = () => { const r = read(), q = S.on?.ends?.[0], a = !r && q && body() && hold(q, S.M); return a ? [{ path: [a, a.map((x) => x + 1e-3)], color: 0xf59e0b }] : !r ? [] : r.line ? [{ path: r.line.map((q) => q.p), color: 0xf59e0b }] : [{ body: r.b.id, faces: [S.on.face], color: 0xf59e0b, opacity: 0.16, rim: true }]; };
const fmt = (v) => { if (topped(S.show, v)) return 'over 10'; const [, , dp, k, zero] = field(S.show), r = had?.r, m = k * Math.max(...(r?.line ? r.line.map((q) => Math.abs(q.v) || 0) : [Math.abs(r?.lo) || 0, Math.abs(r?.hi) || 0])); return num(v * k + zero, m ? Math.max(dp, Math.min(6, 2 - Math.floor(Math.log10(m)))) : dp); }, sure = () => (S.sees === 'checked' ? '' : '~');
function chart(L) {   // the value over the way along the edge
  const W = 300, H = 92, l = 46, b = 20, t = 8, r = 10, V = L.map((q) => q.v).filter((v) => v === v), end = L.at(-1).s || 1; let lo = Math.min(...V), hi = Math.max(...V); if (lo > 0 && lo < 0.6 * hi) lo = 0; const d = hi - lo || Math.abs(hi) || 1, x = (s) => l + s / end * (W - l - r), y = (v) => H - b - (v - lo) / d * (H - b - t);
  const T = [lo, lo + d / 2, lo + d]; return `<svg width="${W}" height="${H}" class="mono along" role="img" aria-label="${esc(field(S.show)[0])} along the ${S.on.way}">${T.map((v) => `<line class="gr" x1="${l}" x2="${W - r}" y1="${y(v)}" y2="${y(v)}"/><text x="${l - 6}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>`).join('')}<path d="${L.map((q, i) => (q.v === q.v ? `${i && L[i - 1].v === L[i - 1].v ? 'L' : 'M'}${x(q.s).toFixed(1)} ${y(q.v).toFixed(1)}` : '')).join('')}"/><text x="${l}" y="${H - 5}">0</text><text x="${W - r}" y="${H - 5}" text-anchor="end">${show(end, 'len')} ${unit('len')[0]}</text></svg>`;
}
// The bar of the Probe (ui/inspector.js): what a click reads, and what was read
export function readBar() {
  const K = kinds(), w = way(), r = read(), u = field(S.show)[1], pick = K.map(([k, t]) => `<button type="button" class="tb ${k === w ? 'on' : ''}" data-do="reads:${k}" aria-pressed="${k === w}">${t}</button>`).join(''), v = (t, x) => `<span>${t} <b class="mono">${sure()}${fmt(x)}${u ? ` ${u}` : ''}</b></span>`;
  const V = r?.line?.map((q) => q.v).filter((x) => x === x), out = !r ? '' : r.line ? (V.length ? `<div class="float barin sub" id="onface">${chart(r.line)}<div class="reads"><span>From the dot</span>${v('Highest', Math.max(...V))}${v('Lowest', Math.min(...V))}</div><button type="button" class="btn" data-do="readFile">Save CSV</button></div>` : '') : `<div class="float barin sub" id="onface"><span>${esc(faceName(S.on.face))}</span>${v('Highest', r.hi)}${RATIO.includes(S.show) ? '' : v('Mean', r.mean)}${v('Lowest', r.lo)}<button type="button" class="btn" data-do="readFile">Save CSV</button></div>`;
  return `${out}<div class="float barin" id="reads" role="group" aria-label="What the probe reads">${pick}<span>${{ point: 'Click the model to read a value.', face: 'Click a face.', edge: 'Click near an edge.', line: S.on?.ends?.length === 1 ? 'Click the second point.' : S.on?.ends && !r ? 'No straight way over the surface between them.' : 'Click two points.' }[w]}</span><button type="button" class="btn" data-do="setTool:select">Done</button></div>`;
}
act.readFile = () => {
  const r = read(); if (!r) return; const [name, u, , k, zero] = field(S.show), [L, m] = unit('len'), n = (x) => String(+x.toPrecision(7)), val = (v) => (topped(S.show, v) ? 'over 10' : v * k + zero), top = [...(r.line ? [`along (${L})`] : []), `x (${L})`, `y (${L})`, `z (${L})`, `${name}${u ? ` (${u})` : ''}`];
  const rows = r.line ? r.line.map((q) => [q.s * m, ...q.p.map((c) => c * m), val(q.v)]) : r.points.map((v) => [...at3(r.b, v).map((c) => c * m), val(r.F[v])]);
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([`\ufeff${[top, ...rows.map((q) => q.map((c) => (typeof c === 'string' ? c : c === c ? n(c) : '')))].map((q) => q.map((c) => (/[",]/.test(c) ? `"${c}"` : c)).join(',')).join('\r\n')}\r\n`], { type: 'text/csv' })); a.download = `${S.pid}-${r.line ? S.on.way : `face-${S.on.face}`}.csv`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
};
