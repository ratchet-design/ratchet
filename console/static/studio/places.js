// The places on a face one means: its middle, the centres of its holes, its edges. A circle or a box (area.js) snaps to them. No page and no server in here: node can run it.
const others = (n) => [0, 1, 2].filter((i) => i !== n);

// The borders of a face as closed lines, seen along axis n: { lo, hi, round: { c, r } or null }
function rims(T, n) {
  const o = others(n), key = (p) => p.map((x) => x.toFixed(4)).join(), one = new Map(), next = new Map(), at = new Map(), out = [];
  for (const t of T) for (let i = 0; i < 3; i++) { const a = key(t[i]), b = key(t[(i + 1) % 3]); if (a === b) continue; at.set(a, t[i]); const k = a < b ? `${a}|${b}` : `${b}|${a}`; one.set(k, one.has(k) ? null : [a, b]); }
  for (const e of one.values()) if (e) for (const [a, b] of [e, [e[1], e[0]]]) next.set(a, [...(next.get(a) || []), b]);
  const seen = new Set(); for (const s of next.keys()) {
    if (seen.has(s)) continue; const L = [], go = [s]; seen.add(s); while (go.length) { const k = go.pop(); L.push(o.map((i) => at.get(k)[i])); for (const q of next.get(k)) if (!seen.has(q)) { seen.add(q); go.push(q); } }
    out.push({ lo: [0, 1].map((k) => Math.min(...L.map((p) => p[k]))), hi: [0, 1].map((k) => Math.max(...L.map((p) => p[k]))), round: roundOf(L) });
  } return out;
}
export function through(P) {   // the circle nearest to these points; off: how far a point is outside it
  const m = [0, 1].map((k) => P.reduce((s, p) => s + p[k], 0) / P.length); let xx = 0, xy = 0, yy = 0, xz = 0, yz = 0, zz = 0; for (const p of P) { const x = p[0] - m[0], y = p[1] - m[1], z = x * x + y * y; xx += x * x; xy += x * y; yy += y * y; xz += x * z; yz += y * z; zz += z; }
  const det = 2 * (xx * yy - xy * xy); if (!(det > 1e-9 * zz * zz)) return null; const o = [(xz * yy - yz * xy) / det, (yz * xx - xz * xy) / det], c = [m[0] + o[0], m[1] + o[1]], r = Math.sqrt(o[0] ** 2 + o[1] ** 2 + zz / P.length); return { c, r, off: (p) => Math.hypot(p[0] - c[0], p[1] - c[1]) - r };
}
function roundOf(P) {   // the circle all these points lie on, or null
  const C = P.length < 6 ? null : through(P); if (!C) return null; const { c, r } = C;
  if (P.some((p) => Math.abs(C.off(p)) > 0.01 * r + 1e-3)) return null; const A = P.map((p) => Math.atan2(p[1] - c[1], p[0] - c[0])).sort((x, y) => x - y); return Math.max(...A.map((x, i) => (i ? x - A[i - 1] : x + 2 * Math.PI - A.at(-1)))) < 1.3 ? { c, r } : null;
}
// { lo, hi: the outer edges, at: [{ at, r: of a hole, 0 for the middle }] }, the middle first
export function placesOf(T, n) {
  const R = rims(T, n), wide = (x) => (x.hi[0] - x.lo[0]) * (x.hi[1] - x.lo[1]); if (!R.length) return null; const out = R.reduce((a, b) => (wide(b) > wide(a) ? b : a)), mid = [0, 1].map((k) => (out.lo[k] + out.hi[k]) / 2), r4 = (p) => p.map((x) => +x.toFixed(4) || 0);
  const H = R.filter((x) => x !== out && x.round).map((x) => ({ at: r4(x.round.c), r: x.round.r })).sort((a, b) => b.r - a.r || a.at[0] - b.at[0] || a.at[1] - b.at[1]); return { lo: out.lo, hi: out.hi, at: [...(H.some((h) => Math.hypot(h.at[0] - mid[0], h.at[1] - mid[1]) < 2e-3) ? [] : [{ at: r4(mid), r: 0 }]), ...H] };
}
export const holeAt = (P, at) => P?.at.find((x) => x.r && Math.hypot(x.at[0] - at[0], x.at[1] - at[1]) < 2e-3) || null;
// What presses around a hole for a bolt, mm across: the hexagon head (ISO 4017, across flats) and the plain washer (ISO 7089)
const PRESS = { M3: [5.5, 7], M4: [7, 9], M5: [8, 10], M6: [10, 12], M8: [13, 16], M10: [16, 20], M12: [18, 24], M16: [24, 30], M20: [30, 37], M24: [36, 44] };
export const washerFor = (d_mm, least) => Math.max(least, PRESS[`M${+d_mm}`]?.[1] || 0);   // the plain washer one can buy for this bolt, wider only where that one is too narrow
export const pressesOf = (size, r) => (PRESS[size] || []).map((d, i) => ({ name: `${size} ${i ? 'washer' : 'head'}`, d })).filter((x) => x.d > 2.1 * r);
// Around a hole the ring that is left has to hold elements: one and a half on each side. A smaller area grows to the size of a bolt head
export const ringLeast = (hole, h) => 2 * hole.r + 3 * (h || 0);
export function around(a, P, h) { const q = holeAt(P, a.at), m = q && ringLeast(q, h); if (!q || Math.min(...a.size) >= Math.max(m, 2.1 * q.r)) return a; const d = Math.ceil(2 * Math.max(m, 3.4 * q.r) - 1e-6) / 2; return { ...a, size: a.size.map((x) => Math.max(x, d)) }; }

// Where the middle goes when it is pulled to `at`: { at, on }. tol: how near counts, mm; step: the grid it stands on elsewhere
export function snapAt(a, at, P, tol, step) {
  const best = P?.at.map((x) => ({ x, d: Math.hypot(x.at[0] - at[0], x.at[1] - at[1]) })).sort((p, q) => p.d - q.d)[0]; if (best && best.d <= Math.max(tol, 0.6 * best.x.r)) return { at: [...best.x.at], on: best.x.r ? 'hole' : 'middle' };
  const on = []; return { at: at.map((v, k) => {
    const half = (a.size[k] ?? a.size[0]) / 2, C = P ? [...P.at.map((x) => [x.at[k], x.r ? 'in line with a hole' : 'in line with the middle']), [P.lo[k] + half, 'at the edge'], [P.hi[k] - half, 'at the edge']] : []; let b = null; for (const c of C) { const d = Math.abs(c[0] - v); if (d <= tol && (!b || d < b.d - 1e-9)) b = { d, c }; }
    if (b) { if (!on.includes(b.c[1])) on.push(b.c[1]); return +b.c[0].toFixed(4); } return +(Math.round(v / step) * step).toFixed(6);
  }), on: on.join(', ') };
}
// The size when the edge is pulled to `half` from the middle on side k; the round number next to it, or up to the edge of the face
export function snapSize(a, k, half, P, tol, step) {
  const E = P ? (a.kind === 'circle' ? [0, 1] : [k]).flatMap((i) => [a.at[i] - P.lo[i], P.hi[i] - a.at[i]]).filter((x) => x > 0) : [], e = E.sort((x, y) => Math.abs(x - half) - Math.abs(y - half))[0]; if (e != null && Math.abs(e - half) <= tol) return { size: +(2 * e).toFixed(4), on: 'to the edge' };
  return { size: +Math.max(step, Math.round(2 * half / step) * step).toFixed(6), on: '' };
}
export const gridOf = (mm) => { const p = 10 ** Math.floor(Math.log10(mm)); return [1, 2, 5, 10].map((x) => x * p).find((x) => x >= mm * 0.999); };   // 1, 2 or 5 and its tens, the first one not below
