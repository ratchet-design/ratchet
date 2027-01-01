// A stress surface: reads the server's binary block or a drawing file, and turns it into bodies the 3D view can draw.
// A body's vertices are split per face, so faces meet in a sharp edge; its arrays are changed in place while the mesh structure stays the same.
const KIND = { float32: Float32Array, uint32: Uint32Array, int32: Int32Array, uint16: Uint16Array, int16: Int16Array };
export function parse(buf) {
  if (new TextDecoder().decode(new Uint8Array(buf, 0, 4)) !== 'RLV1') throw new Error('not a surface block');
  const n = new DataView(buf).getUint32(4, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n))), out = { head, held: new Map() }; let next = 0;
  for (const a of head.arrays) { const c = a.shape.reduce((x, y) => x * y, 1); const T = KIND[a.type], at = 8 + n + (a.at ?? next); if (!T || at % T.BYTES_PER_ELEMENT || at + c * T.BYTES_PER_ELEMENT > buf.byteLength) throw new Error(`surface block: array ${a.name} does not fit`); out[a.name] = new T(buf, at, c); next = (a.at ?? next) + out[a.name].byteLength; if ('frame' in a) out.held.set(`${a.name}|${a.frame ?? ''}`, [a, out[a.name]]); }   // held: the values of a result set (head.frames), by field and frame
  return out;
}

// ---------------------------------------------------------------- a result set: one mesh with the values of several frames, each a mode shape, a load step, a moment or a frequency (views.py)
const real = ([a, q]) => { const o = new Float32Array(q.length); if ('scale' in a) for (let i = 0; i < q.length; i++) o[i] = q[i] * a.scale; else for (let i = 0, k = (a.hi - a.lo) / 65534; i < q.length; i++) o[i] = q[i] === 65535 ? NaN : a.lo + q[i] * k; return o; };   // NaN: no value at this place
// A triangle on another body: minus the number of the body, with the face's own number above it when the body has one, as a solid of the part's own STEP does (surface.py, _of)
const nth = (f) => -f % 4096, faceNo = (f) => (f < -4095 ? Math.floor(-f / 4096) : f);
// The bodies of a set, named as the setup names them; with one body a triangle without a face number is still that body
export function bodiesOf(s) { const names = s.head.bodies || ['PART'], own = s.faces.some((f) => f >= 0); return bodies({ ...s, topology: s.head.topology, bodyOf: Array.from(s.faces, (f) => (names.length < 2 || f >= 0 || !own && f === -1 ? 'part' : names[nth(f)] || 'mates')) }); }
// Puts the values of frame i on the model M: the colours, the movement, and what the page asks of a drawing (steps, extremes)
export function putFrame(M, set, i) {
  const f = set.head.frames[i], of = (n) => { const v = set.held.get(`${n}|${i}`) || set.held.get(`${n}|`); return v ? real(v) : null; }, many = set.head.frames.length > 1; for (const b of M.bodies) { b.fields = {}; b.disp = null; b.sfOf = false; }
  for (const { name } of set.head.fields) { const v = name === 'move' ? null : of(name); if (v) setField(M, name === 'amplitude' ? 'umag' : name, v); }
  const D = of('move'); if (D) { const n = D.length / 3, u = [0, 1, 2].map(() => new Float32Array(n)), m = new Float32Array(n); for (let j = 0; j < n; j++) { for (let a = 0; a < 3; a++) u[a][j] = D[3 * j + a]; m[j] = Math.hypot(D[3 * j], D[3 * j + 1], D[3 * j + 2]); } setDisp(M, D); ['ux', 'uy', 'uz'].forEach((k, a) => setField(M, k, u[a])); if (!M.bodies[0].fields.umag) setField(M, 'umag', m); }
  const x = f.extremes || {}; Object.assign(M, { frame: i, frames: set.head.frames, step: many ? f.label : null, steps: many ? set.head.frames.map((q) => ({ id: q.id, label: q.label })) : [], mode: f.mode ?? null, extremes: { ...x, mises: x.stress, umag: x.move }, cases: set.head.cases || null, span: over(set, f) }); M.rev++;
}
// The smallest and largest value of each field over all frames of the same kind: over time a colour and a bend mean the same in every moment
function over(set, f) { const o = {}; if (!['time', 'frequency'].includes(f.kind)) return o; for (const q of set.head.frames) if (q.kind === f.kind) for (const [k, r] of Object.entries(q.ranges || {})) { const n = k === 'amplitude' || k === 'move' && !q.ranges.amplitude ? 'umag' : k; o[n] = [Math.min(o[n]?.[0] ?? r[0], r[0]), Math.max(o[n]?.[1] ?? r[1], r[1])]; } return o; }

function split(tri, faces, pick) {   // the triangles of one body, with one vertex for each (node, face)
  const seen = new Map(), node = [], face = [], index = new Uint32Array(3 * pick.length), once = new Map(), edges = [], N = 2 ** 26;
  pick.forEach((t, i) => {
    const f = faces[t] + 2;
    for (let k = 0; k < 3; k++) {
      const n = tri[3 * t + k], key = f * N + n; let v = seen.get(key); if (v === undefined) { v = node.length; seen.set(key, v); node.push(n); } index[3 * i + k] = v;
    }
    face.push(faces[t]);
    for (let k = 0; k < 3; k++) { const a = index[3 * i + k], b = index[3 * i + (k + 1) % 3], key = Math.min(a, b) * N + Math.max(a, b); once.set(key, once.has(key) ? null : [a, b]); }
  });
  const drawn = new Set();
  for (const e of once.values()) if (e) { const a = node[e[0]], b = node[e[1]], key = Math.min(a, b) * N + Math.max(a, b); if (!drawn.has(key)) { drawn.add(key); edges.push(e[0], e[1]); } }   // an edge used once within its face is the border of that face
  return { node: Uint32Array.from(node), index, faceOf: Int32Array.from(face), edges: Uint32Array.from(edges) };
}
function normals(pos, index) {
  const n = new Float32Array(pos.length);
  for (let i = 0; i < index.length; i += 3) {
    const a = 3 * index[i], b = 3 * index[i + 1], c = 3 * index[i + 2], ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2], vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2], x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    for (const v of [a, b, c]) { n[v] += x; n[v + 1] += y; n[v + 2] += z; }
  }
  for (let i = 0; i < n.length; i += 3) { const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1; n[i] /= l; n[i + 1] /= l; n[i + 2] /= l; }
  return n;
}
const of3 = (A, node) => { const o = new Float32Array(3 * node.length); for (let i = 0; i < node.length; i++) { const n = 3 * node[i]; o[3 * i] = A[n]; o[3 * i + 1] = A[n + 1]; o[3 * i + 2] = A[n + 2]; } return o; };
const of1 = (A, node) => { const o = new Float32Array(node.length); for (let i = 0; i < node.length; i++) o[i] = A[node[i]]; return o; };

// A second part comes without face numbers: triangles that join smoothly count as one face, numbered from 100000
function patches(pos, tri, pick) {
  const by = new Map(), n = pick.map((t) => { const [a, b, c] = [0, 1, 2].map((k) => 3 * tri[3 * t + k]), u = [0, 1, 2].map((i) => pos[b + i] - pos[a + i]), v = [0, 1, 2].map((i) => pos[c + i] - pos[a + i]), x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], l = Math.hypot(...x) || 1; return x.map((y) => y / l); });
  pick.forEach((t, i) => { for (let k = 0; k < 3; k++) { const a = tri[3 * t + k], b = tri[3 * t + (k + 1) % 3], key = Math.min(a, b) * 2 ** 26 + Math.max(a, b); if (by.has(key)) by.get(key).push(i); else by.set(key, [i]); } });
  const id = new Int32Array(pick.length).fill(-1); let next = 100000;
  for (let s = 0; s < pick.length; s++) if (id[s] < 0) { const q = [s]; id[s] = next; while (q.length) { const i = q.pop(), t = pick[i]; for (let k = 0; k < 3; k++) { const a = tri[3 * t + k], b = tri[3 * t + (k + 1) % 3]; for (const j of by.get(Math.min(a, b) * 2 ** 26 + Math.max(a, b))) if (id[j] < 0 && n[i][0] * n[j][0] + n[i][1] * n[j][1] + n[i][2] * n[j][2] > 0.94) { id[j] = next; q.push(j); } } } next++; }
  return id;
}

// Bodies from a surface: `bodyOf` names the body of each triangle; without it, face -1, -2 ... means the first, second ... of the other parts, called `names`
export function bodies({ positions, triangles, faces, topology, bodyOf = null, names = [] }) {
  const by = new Map(), own = faces.some((f) => f >= 0); for (let t = 0; t < faces.length; t++) { const id = bodyOf ? bodyOf[t] : own && faces[t] < 0 ? names[nth(faces[t]) - 1] || 'mates' : 'part'; if (id == null) continue; if (!by.has(id)) by.set(id, []); by.get(id).push(t); }
  let mine = false;   // faces is copied once before it is changed: the caller's array stays as it was
  if (faces.some((f) => f < -4095)) { faces = Int32Array.from(faces, faceNo); mine = true; }
  const M = { topology, rev: 0, bodies: [...by].map(([id, pick]) => { if (id !== 'part' && pick.every((t) => faces[t] < 0)) { const p = patches(positions, triangles, pick); if (!mine) { faces = Int32Array.from(faces); mine = true; } pick.forEach((t, i) => { faces[t] = p[i]; }); } const s = split(triangles, faces, pick), pos = of3(positions, s.node); return { id, ...s, pos, normal: normals(pos, s.index), fields: {}, disp: null }; }) };
  M.volume = volume(M); return M;
}
export const setField = (M, name, values) => { for (const b of M.bodies) b.fields[name] = values && of1(values, b.node); M.rev++; };
export const setDisp = (M, D) => { for (const b of M.bodies) b.disp = D && of3(D, b.node); M.rev++; };
// From where the model stands now to new positions and stress (null: the positions alone) of the same mesh structure: call the result with 0 to 1
export function blend(M, positions, stress) {
  const to = M.bodies.map((b) => { const pos = of3(positions, b.node); return { pos, normal: normals(pos, b.index), stress: stress && of1(stress, b.node), p0: b.pos.slice(), n0: b.normal.slice(), s0: b.fields.stress?.slice() }; });
  return (k) => {
    M.bodies.forEach((b, i) => {
      const t = to[i], mix = (out, a, z) => { for (let j = 0; j < out.length; j++) out[j] = a[j] + (z[j] - a[j]) * k; };
      if (k >= 1) { b.pos.set(t.pos); b.normal.set(t.normal); if (t.stress) b.fields.stress = t.stress; } else { mix(b.pos, t.p0, t.pos); mix(b.normal, t.n0, t.normal); if (t.s0 && t.stress) mix(b.fields.stress, t.s0, t.stress); }
    });
    M.rev++; if (k >= 1) M.volume = volume(M);
  };
}
function volume(M) {   // of the part itself, mm³
  let v = 0; const b = M.bodies.find((x) => x.id === 'part') || M.bodies[0]; if (!b) return 0; const p = b.pos;
  for (let i = 0; i < b.index.length; i += 3) { const a = 3 * b.index[i], c = 3 * b.index[i + 1], d = 3 * b.index[i + 2]; v += p[a] * (p[c + 1] * p[d + 2] - p[c + 2] * p[d + 1]) - p[a + 1] * (p[c] * p[d + 2] - p[c + 2] * p[d]) + p[a + 2] * (p[c] * p[d + 1] - p[c + 1] * p[d]); }
  return Math.abs(v) / 6;
}

// A drawing file (viz/<tag>.json) as { surface, fields, disp }; it names its bodies itself (0: the part); `names` for one that does not
export function ofViz(d, names = d.bodies || [], bodyOfFace = null) {   // bodyOfFace: the body each face of a whole STEP is on; a face of none is not drawn
  const F = d.fields || {}, n = d.vertices.length / 3, bodyOf = d.tri_body ? Array.from(d.tri_body, (i) => (i ? names[i] || `body ${i}` : 'part')) : null;
  const faces = d.face_ids?.length ? Int32Array.from(d.face_ids) : new Int32Array(d.triangles.length / 3).fill(-1);
  const M = bodies({ positions: Float32Array.from(d.vertices), triangles: Uint32Array.from(d.triangles), faces, topology: null, bodyOf: bodyOfFace ? Array.from(faces, (f) => bodyOfFace.get(f)) : bodyOf });
  for (const [k, v] of Object.entries(F)) if (Array.isArray(v) && v.length === n) setField(M, k === 'mises' ? 'stress' : k, Float32Array.from(v, (x) => x ?? 0));
  if (F.ux && F.uy && F.uz) { const D = new Float32Array(3 * n); for (let i = 0; i < n; i++) { D[3 * i] = F.ux[i]; D[3 * i + 1] = F.uy[i]; D[3 * i + 2] = F.uz[i]; } setDisp(M, D); }
  M.extremes = d.extremes || {}; M.ranges = d.ranges || {}; M.mode = d.mode ?? null; M.step = d.step ?? null; M.steps = Array.isArray(d.steps) ? d.steps : []; return M;
}
// One more part beside what is on screen, from its own drawing file
export function join(M, id, d) { const b = ofViz({ ...d, tri_body: d.face_ids.map(() => 1), face_ids: d.face_ids.map(() => -1) }, ['part', id]).bodies[0]; for (const k in M.bodies[0].fields) b.fields[k] = null; return { ...M, rev: M.rev + 1, bodies: [...M.bodies, b] }; }
export function bounds(M, ids = null) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const b of M?.bodies || []) if (!ids || ids.includes(b.id)) for (let i = 0; i < b.pos.length; i++) { const a = i % 3; if (b.pos[i] < lo[a]) lo[a] = b.pos[i]; if (b.pos[i] > hi[a]) hi[a] = b.pos[i]; }
  return lo[0] <= hi[0] ? { lo, hi, mid: lo.map((x, i) => (x + hi[i]) / 2), size: hi.map((x, i) => x - lo[i]) } : null;
}
// The triangles of some faces of a body, in their order, and the faces it has: looked up in a list that is made once for a mesh
const lists = new WeakMap(), byFace = (b) => { let m = lists.get(b.faceOf); if (!m) { m = new Map(); b.faceOf.forEach((f, t) => { const L = m.get(f); if (L) L.push(t); else m.set(f, [t]); }); lists.set(b.faceOf, m); } return m; };
export const facesIn = (b) => [...byFace(b).keys()];
export const trisOn = (b, ids) => { const m = byFace(b), L = [...new Set(ids)].map((f) => m.get(f) || []); return L.length === 1 ? L[0] : L.flat().sort((x, y) => x - y); };
// Where a face is and which way it points: { at: a point on it near its middle, dir, area, box }
export function faceInfo(M, ids, body = 'part') {
  const b = M?.bodies.find((x) => x.id === body); if (!b) return null; const c = [0, 0, 0], n = [0, 0, 0]; let A = 0; const vs = new Set();
  trisOn(b, ids).forEach((t) => {
    const [i, j, k] = [0, 1, 2].map((q) => 3 * b.index[3 * t + q]), u = [0, 1, 2].map((a) => b.pos[j + a] - b.pos[i + a]), v = [0, 1, 2].map((a) => b.pos[k + a] - b.pos[i + a]), x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], a = Math.hypot(...x) / 2;
    A += a; for (let q = 0; q < 3; q++) { c[q] += a * (b.pos[i + q] + b.pos[j + q] + b.pos[k + q]) / 3; n[q] += x[q] / 2; } vs.add(i); vs.add(j); vs.add(k);
  });
  if (!A) return null; const mid = c.map((x) => x / A); let at = mid, best = Infinity; const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const i of vs) { const p = [b.pos[i], b.pos[i + 1], b.pos[i + 2]], d = Math.hypot(p[0] - mid[0], p[1] - mid[1], p[2] - mid[2]); if (d < best) { best = d; at = p; } for (let q = 0; q < 3; q++) { lo[q] = Math.min(lo[q], p[q]); hi[q] = Math.max(hi[q], p[q]); } }
  const l = Math.hypot(...n); return { at, mid, area: A, dir: l > 1e-3 * A ? n.map((x) => x / l) : null, flat: l > 0.999 * A, box: { lo, hi } };   // dir: null for a closed ring such as a hole
}
// The vertex with the highest value of a field that is not above `most` (places left out of the count may be higher), [x, y, z, value, body]
export function peak(M, name = 'stress', most = Infinity, body = null, skip = null) {
  let v = -Infinity, p = null; let on = null; for (const b of M?.bodies || []) { const F = !body || b.id === body ? b.fields[name] : null; if (F) for (let i = 0; i < F.length; i++) if (F[i] > v && F[i] <= most && !skip?.(b.id, i)) { v = F[i]; on = b; p = [b.pos[3 * i], b.pos[3 * i + 1], b.pos[3 * i + 2]]; } }
  return p && [...p, v, on];
}
// The point of a triangle that lies nearest to p, as the weights of its corners
export function nearestOn(p, [a, b, c]) {
  const sub = (u, v) => [u[0] - v[0], u[1] - v[1], u[2] - v[2]], dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2], ab = sub(b, a), ac = sub(c, a), ap = sub(p, a), d = [dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ap, ab), dot(ap, ac)], D = d[0] * d[2] - d[1] ** 2;
  if (D > 1e-12 * d[0] * d[2]) { const v = (d[2] * d[3] - d[1] * d[4]) / D, w = (d[0] * d[4] - d[1] * d[3]) / D; if (v >= 0 && w >= 0 && v + w <= 1) return [1 - v - w, v, w]; }
  const along = (u, v) => { const e = sub(v, u), l = dot(e, e); return l ? Math.max(0, Math.min(1, dot(sub(p, u), e) / l)) : 0; }, r = along(a, b), s = along(b, c), t = along(c, a), far = (W) => Math.hypot(...[0, 1, 2].map((i) => W[0] * a[i] + W[1] * b[i] + W[2] * c[i] - p[i]));
  return [[1 - r, r, 0], [0, 1 - s, s], [t, 0, 1 - t]].reduce((m, W) => (far(W) < far(m) ? W : m));
}
// Where a probe { body, face, tri, w } is on the model on screen, [x, y, z], or null when its body is not there. The triangle it was set on has a meaning in one mesh only: in another
// one the probe goes to the place where it was, on the same face and the same side. While a mesh is dragged along with a size, the probe goes with it.
export function hold(p, M) {
  const b = M?.bodies.find((x) => x.id === p.body); if (!b) return null; const v = (i) => [b.pos[3 * i], b.pos[3 * i + 1], b.pos[3 * i + 2]], spot = () => { const T = p.tri.map(v); return [0, 1, 2].map((a) => T.reduce((s, x, k) => s + x[a] * p.w[k], 0)); };
  if (p.mesh !== b.index && p.at) {
    let best = null; for (const same of [true, false]) {
      for (let t = 0; t < b.faceOf.length; t++) {
        if (same && b.faceOf[t] !== p.face) continue; const tri = [b.index[3 * t], b.index[3 * t + 1], b.index[3 * t + 2]], T = tri.map(v), n = upOf(T); if (!n || n[0] * p.n[0] + n[1] * p.n[1] + n[2] * p.n[2] < 0.5) continue;
        const w = nearestOn(p.at, T), d = Math.hypot(...[0, 1, 2].map((a) => T.reduce((s, x, k) => s + x[a] * w[k], 0) - p.at[a])); if (!best || d < best.d) best = { d, tri, w, n };
      } if (best) break;   // a face that lost its number: the nearest place that looks the same way
    }
    if (!best) return null; Object.assign(p, { tri: best.tri, w: best.w, n: best.n, mesh: b.index, put: null });
  }
  const at = spot(); if (!p.at) Object.assign(p, { at, n: upOf(p.tri.map(v)) || [0, 0, 1] }); else if (p.put) p.at = p.at.map((x, a) => x + at[a] - p.put[a]);
  p.mesh = b.index; p.put = at; return at;
}
function upOf([a, b, c]) { const u = [0, 1, 2].map((i) => b[i] - a[i]), v = [0, 1, 2].map((i) => c[i] - a[i]), x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], l = Math.hypot(...x); return l ? x.map((y) => y / l) : null; }
