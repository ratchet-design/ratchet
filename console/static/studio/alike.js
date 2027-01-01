// Faces that belong together: equal holes, equal faces, a pocket, a cutout, a tangent run. Worked out from the triangles of one body, which carry the face numbers of the STEP.
const TAU = 2 * Math.PI, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); }, near = (a, b, t) => Math.abs(a - b) <= t * Math.max(Math.abs(a), Math.abs(b));
// b: { pos, normal, index, faceOf }, rows: the faces of the STEP, [{ id, type, radius }]
export function readFaces(b, rows = []) {
  const F = new Map(), at = (A, i) => [A[3 * i], A[3 * i + 1], A[3 * i + 2]], ids = new Map(), node = new Int32Array(b.pos.length / 3), E = new Map(), N = 2 ** 26, R = new Map(rows.map((r) => [r.id, r]));
  let size = 0; for (const x of b.pos) size = Math.max(size, Math.abs(x)); const g = 1e6 / (size || 1); for (let i = 0; i < node.length; i++) { const k = `${Math.round(b.pos[3 * i] * g)},${Math.round(b.pos[3 * i + 1] * g)},${Math.round(b.pos[3 * i + 2] * g)}`; if (!ids.has(k)) ids.set(k, ids.size); node[i] = ids.get(k); }
  b.faceOf.forEach((f, t) => {
    if (f < 0) return; const v = [0, 1, 2].map((q) => b.index[3 * t + q]), P = v.map((i) => at(b.pos, i)), n = cross(sub(P[1], P[0]), sub(P[2], P[0])), A = Math.hypot(...n) / 2; if (!(A > 0)) return;
    let o = F.get(f); if (!o) F.set(f, o = { id: f, area: 0, sum: [0, 0, 0], rim: 0, inward: 0, v: new Set(), by: new Map(), type: R.get(f)?.type, radius: R.get(f)?.radius }); o.area += A; for (let a = 0; a < 3; a++) o.sum[a] += n[a] / 2; v.forEach((i) => o.v.add(i));
    const T = { f, n: n.map((x) => x / 2 / A), P }; for (let k = 0; k < 3; k++) { const p = node[v[k]], q = node[v[(k + 1) % 3]], key = Math.min(p, q) * N + Math.max(p, q), e = E.get(key); if (e) e.push([T, k]); else E.set(key, [[T, k]]); }
  });
  for (const L of E.values()) if (L.length === 2 && L[0][0].f !== L[1][0].f) {   // an edge between two faces
    const [[s, k], [t, j]] = L, l = Math.hypot(...sub(s.P[(k + 1) % 3], s.P[k])), way = dot(s.n, t.n) > 0.9 ? 'smooth' : dot(s.n, sub(t.P[(j + 2) % 3], s.P[k])) > 0 ? 'inner' : 'outer';
    for (const [x, y] of [[s.f, t.f], [t.f, s.f]]) { const o = F.get(x); o.rim += l; let e = o.by.get(y); if (!e) o.by.set(y, e = { smooth: 0, inner: 0, outer: 0 }); e[way] += l; }
  }
  for (const o of F.values()) {
    const V = [...o.v], m = [0, 0, 0], c = [0, 0, 0], l = Math.hypot(...o.sum); o.flat = l > 0.999 * o.area; o.dir = o.flat ? o.sum.map((x) => x / l) : null; delete o.v; if (o.flat) continue;
    for (const i of V) for (let a = 0; a < 3; a++) { m[a] += b.pos[3 * i + a] / V.length; c[a] += b.normal[3 * i + a] / V.length; } let s = 0; for (const i of V) s += dot(sub(at(b.pos, i), m), sub(at(b.normal, i), c)); o.hollow = s < 0;
    if (!/cyl/i.test(o.type || '') || !(o.radius > 0)) continue; const a0 = at(b.normal, V[0]); let ax = [0, 0, 0]; for (const i of V) { const x = cross(a0, at(b.normal, i)); if (Math.hypot(...x) > Math.hypot(...ax)) ax = x; } ax = unit(ax);
    const C = [0, 0, 0]; for (const i of V) for (let a = 0; a < 3; a++) C[a] += (b.pos[3 * i + a] + (o.hollow ? 1 : -1) * o.radius * b.normal[3 * i + a]) / V.length; const u = unit(sub(a0, ax.map((x) => x * dot(a0, ax)))), w = cross(ax, u), A = V.map((i) => { const d = sub(at(b.pos, i), C); return Math.atan2(dot(d, w), dot(d, u)); }).sort((x, y) => x - y);
    let gap = A[0] + TAU - A.at(-1); for (let i = 1; i < A.length; i++) gap = Math.max(gap, A[i] - A[i - 1]); Object.assign(o, { ax, C, sweep: gap < 0.9 ? TAU : TAU - gap });
  }
  return F;
}
// The round holes, each with every face of its wall: { r, faces }. A slot end or an inner corner is none
export function holesOf(F) {
  const L = [...F.values()].filter((o) => o.hollow && o.sweep), out = []; for (const o of L.filter((x) => x.sweep === TAU)) out.push({ r: o.radius, faces: [o.id] });
  const part = L.filter((x) => x.sweep < TAU), used = new Set(); for (const o of part) {
    if (used.has(o.id)) continue; const G = [o]; let all = o.sweep; for (const x of part) if (x !== o && !used.has(x.id) && all < 5.9 && near(x.radius, o.radius, 1e-3) && Math.abs(dot(x.ax, o.ax)) > 0.999 && o.by.has(x.id)) { const d = sub(x.C, o.C), z = dot(d, o.ax); if (Math.hypot(...sub(d, o.ax.map((q) => q * z))) < 0.05 * o.radius) { G.push(x); all += x.sweep; } }
    if (all > 5.9) { G.forEach((x) => used.add(x.id)); out.push({ r: o.radius, faces: G.map((x) => x.id) }); }
  }
  return out;
}
const flood = (F, id, go) => { const S = new Set([id]), q = [id]; while (q.length) { const o = F.get(q.pop()); for (const [k, e] of o.by) if (!S.has(k) && go(o, F.get(k), e)) { S.add(k); q.push(k); } } return [...S]; };
const most = (e) => ['smooth', 'inner', 'outer'].reduce((m, k) => (e[k] > e[m] ? k : m), 'smooth'), inside = (a, b, e) => { const w = most(e); return w === 'inner' || (w === 'smooth' && !!(a.hollow || b.hollow)); };
// What a click on this face may have meant as well: [{ kind, faces, n, r }]
export function alike(F, id) {
  const o = F.get(id); if (!o) return []; const out = [], H = holesOf(F), mine = H.find((h) => h.faces.includes(id));
  if (mine) { const L = H.filter((h) => near(h.r, mine.r, 1e-3)); if (mine.faces.length > 1) out.push({ kind: 'hole', faces: mine.faces, n: 1, r: mine.r }); if (L.length > 1) out.push({ kind: 'holes', faces: L.flatMap((h) => h.faces), n: L.length, r: mine.r }); }
  const P = flood(F, id, inside), set = new Set(P), links = (x) => [...F.get(x).by.keys()].filter((k) => set.has(k)).length;
  if (P.length > 1 && P.length < F.size && !mine) {
    const floor = P.some((x) => { const f = F.get(x); return f.flat && f.rim && [...f.by].reduce((s, [k, e]) => s + (set.has(k) ? e.inner + e.smooth : 0), 0) > 0.7 * f.rim; });
    if (floor) out.push({ kind: 'pocket', faces: P, n: P.length }); else if (P.length > 2 && P.every((x) => links(x) === 2)) out.push({ kind: 'cutout', faces: P, n: P.length });
  }
  const T = flood(F, id, (a, b, e) => most(e) === 'smooth'); if (!mine && T.length > 1 && T.length < F.size && !out.some((x) => x.faces.length === T.length && T.every((f) => x.faces.includes(f)))) out.push({ kind: 'tangent', faces: T, n: T.length });
  if (!mine) { const t = o.flat ? 0.002 : 0.01, L = [...F.values()].filter((x) => x.flat === o.flat && x.type === o.type && !!x.hollow === !!o.hollow && near(x.area, o.area, t) && near(x.rim, o.rim, t) && (!o.radius || near(x.radius, o.radius, 1e-3))), same = o.flat ? L.filter((x) => dot(x.dir, o.dir) > 0.999) : L; const G = same.length > 1 ? same : L.length > 2 ? L : []; if (G.length) out.push({ kind: 'equal', faces: G.map((x) => x.id), n: G.length }); }
  return out;
}
