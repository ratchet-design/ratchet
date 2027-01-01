// A frame of bars. It has no STEP file and no mesh, so its model is drawn here from the setup: one body, bar number i is face i + 1.
// After a check every bar carries its highest stress and its margin, and the bars bend as the beam solution says.
import { bodies, setField, setDisp } from './surface.js';
const sub = (a, b) => a.map((x, i) => x - b[i]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const size = (v) => Math.hypot(...v), unit = (v) => { const l = size(v) || 1; return v.map((x) => x / l); }, CUTS = 16, ROUND = 24, isVec = (v) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);

// The outline of a section across the bar (its width, its depth), and its area in mm²
function shape(sec) {
  const ring = (d) => Array.from({ length: ROUND }, (_, i) => [d / 2 * Math.cos(2 * Math.PI * i / ROUND), d / 2 * Math.sin(2 * Math.PI * i / ROUND)]), s = sec || {}, t = s.tube, b = s.box || s.rect, c = s.circ;
  if (t) return { round: true, pts: ring(t.od_mm), area: Math.PI * (t.od_mm - t.wall_mm) * t.wall_mm }; if (c) return { round: true, pts: ring(c.d_mm), area: Math.PI * c.d_mm ** 2 / 4 };
  if (b) { const w = b.w_mm / 2, h = b.h_mm / 2, k = b.wall_mm; return { pts: [[-w, -h], [w, -h], [w, h], [-w, h]], area: k ? 4 * w * h - (2 * w - 2 * k) * (2 * h - 2 * k) : 4 * w * h }; } return null;
}
// The bars as { i, name, a, b, A, B, len, dir, up, sec, pins }; a bar with a joint or section that does not exist is left out
export function bars(s) {
  const f = s?.frame || {}, N = f.nodes || {}; return (f.members || []).flatMap((m, i) => { const A = N[m.a], B = N[m.b]; if (!isVec(A) || !isVec(B) || size(sub(B, A)) < 1e-9) return []; const d = sub(B, A); return [{ i, name: m.name, a: m.a, b: m.b, A, B, len: size(d), dir: unit(d), up: m.up, sec: m.section, pins: [!!m.pin_a, !!m.pin_b] }]; });
}
// How far the bar moves at x (0 to 1): along itself in a straight line, across itself as a beam bent by its end moves and turns. A pinned end turns freely
function bent(m, ua, ub) {
  const L = m.len, across = (v) => { const k = dot(v, m.dir); return v.map((x, i) => x - k * m.dir[i]); }, a = across(ua), b = across(ub), chord = sub(b, a).map((x) => x / L), turn = (r) => cross(r, m.dir);
  let ta = turn(ua.slice(3)), tb = turn(ub.slice(3)); if (m.pins[0] && m.pins[1]) ta = tb = chord; else if (m.pins[0]) ta = chord.map((c, i) => 1.5 * c - 0.5 * tb[i]); else if (m.pins[1]) tb = chord.map((c, i) => 1.5 * c - 0.5 * ta[i]);
  const la = dot(ua, m.dir), lb = dot(ub, m.dir); return (x) => { const h = [1 - 3 * x * x + 2 * x ** 3, L * (x - 2 * x * x + x ** 3), 3 * x * x - 2 * x ** 3, L * (x ** 3 - x * x)], l = la + (lb - la) * x; return [0, 1, 2].map((i) => h[0] * a[i] + h[1] * ta[i] + h[2] * b[i] + h[3] * tb[i] + l * m.dir[i]); };
}
// The lowest of a bar's margins: against yield, and against folding when it is pushed. { sf, euler, low, by, force: along the bar in N (+ pulls it), stress }
export function margin(r, name) {
  const m = (r?.members || []).find((x) => x.name === name); if (!m) return null; const st = Object.values(m.steps || {}), N = st.map((x) => x.a?.N).filter(Number.isFinite).sort((a, b) => Math.abs(b) - Math.abs(a))[0], low = [m.sf, m.euler_sf].filter(Number.isFinite);
  return { sf: m.sf, euler: m.euler_sf, low: low.length ? Math.min(...low) : null, by: Number.isFinite(m.euler_sf) && !(m.sf <= m.euler_sf) ? 'folding' : 'yield', force: N ?? null, stress: Math.max(0, ...st.map((x) => x.vm_MPa || 0)) };
}
export const worst = (r, key) => { const v = (r?.members || []).map((m) => margin(r, m.name)?.[key]).filter(Number.isFinite); return v.length ? (key === 'stress' ? Math.max(...v) : Math.min(...v)) : null; };

export function frameModel(s, r = null) {
  const B = bars(s), P = [], T = [], F = [], D = [], own = []; let vol = 0; const step = r?.max_disp?.step ?? Object.keys(r?.steps || {})[0], U = r?.steps?.[step]?.displacements || {};
  for (const m of B) {
    const sh = shape(s.frame.sections?.[m.sec]); if (!sh) continue; vol += sh.area * m.len; const up = isVec(m.up) ? m.up : Math.abs(m.dir[2]) < 0.99 ? [0, 0, 1] : [0, 1, 0], k = dot(up, m.dir), ez = unit(up.map((x, i) => x - k * m.dir[i])), ey = cross(ez, m.dir);
    const n = sh.pts.length, move = U[m.a] && U[m.b] ? bent(m, U[m.a], U[m.b]) : null, put = (x, [w, h]) => { const id = P.length / 3; for (let i = 0; i < 3; i++) P.push(m.A[i] + m.dir[i] * m.len * x + ey[i] * w + ez[i] * h); D.push(...(move ? move(x) : [0, 0, 0])); own.push(m.name); return id; }, tri = (...t) => { T.push(...t); F.push(m.i + 1); };
    const rows = Array.from({ length: CUTS + 1 }, (_, j) => (sh.round ? sh.pts.map((p) => put(j / CUTS, p)) : sh.pts.flatMap((p, i) => [put(j / CUTS, p), put(j / CUTS, sh.pts[(i + 1) % n])])));   // the corners of a box belong to two sides, so they stay sharp
    for (let j = 0; j < CUTS; j++) for (let i = 0; i < n; i++) { const [p, q] = sh.round ? [i, (i + 1) % n] : [2 * i, 2 * i + 1], a = rows[j][p], b = rows[j][q], c = rows[j + 1][q], d = rows[j + 1][p]; tri(a, b, c); tri(a, c, d); }
    for (const x of [0, 1]) { const e = sh.pts.map((p) => put(x, p)); for (let i = 1; i < n - 1; i++) if (x) tri(e[0], e[i], e[i + 1]); else tri(e[0], e[i + 1], e[i]); }
  }
  const M = bodies({ positions: Float32Array.from(P), triangles: Uint32Array.from(T), faces: Int32Array.from(F), topology: null }); M.volume = vol; if (!r || !M.bodies.length) return M;
  const by = new Map((r.members || []).map((m) => [m.name, margin(r, m.name)])), of = (f) => Float32Array.from(own, (n) => f(by.get(n)) ?? 0); setField(M, 'stress', of((m) => m?.stress)); setField(M, 'sf', of((m) => m?.low ?? 1e3));
  if (Object.keys(U).length) { const one = (f) => Float32Array.from(own, (_, i) => f(D.slice(3 * i, 3 * i + 3))); setDisp(M, Float32Array.from(D)); setField(M, 'umag', one(size)); ['ux', 'uy', 'uz'].forEach((k, i) => setField(M, k, one((d) => d[i]))); } return M;
}
