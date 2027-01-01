// How far points are from a set of triangles, exactly. The triangles stand in a tree of boxes, so one point is measured against a few of them and not against all.
// T: nine numbers for each triangle. A triangle may be a single point, its three corners in one place.
function boxTree(T) {   // the halves of box i: i + 1 and kid[i]; a box with a count holds that many triangles, from at[from[i]] on
  const n = T.length / 9, at = new Uint32Array(n), box = new Float64Array(6 * n), mid = new Float64Array(3 * n), B = [], kid = [], from = [], count = [];
  for (let t = 0; t < n; t++) { at[t] = t; for (let a = 0; a < 3; a++) { const p = T[9 * t + a], q = T[9 * t + 3 + a], r = T[9 * t + 6 + a]; box[6 * t + a] = Math.min(p, q, r); box[6 * t + 3 + a] = Math.max(p, q, r); mid[3 * t + a] = (p + q + r) / 3; } }
  const todo = n ? [[0, n, -1]] : [];
  while (todo.length) {   // a box is cut in the middle of its longest side; the second half comes straight after the first one's own halves
    const [s, e, up] = todo.pop(), i = kid.length, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], l = [Infinity, Infinity, Infinity], h = [-Infinity, -Infinity, -Infinity]; if (up >= 0) kid[up] = i;
    for (let k = s; k < e; k++) { const t = at[k]; for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], box[6 * t + a]); hi[a] = Math.max(hi[a], box[6 * t + 3 + a]); l[a] = Math.min(l[a], mid[3 * t + a]); h[a] = Math.max(h[a], mid[3 * t + a]); } }
    B.push(...lo, ...hi); kid.push(0); from.push(s); count.push(e - s); if (e - s <= 4) continue; let a = 0; for (const k of [1, 2]) if (h[k] - l[k] > h[a] - l[a]) a = k;
    const cut = (l[a] + h[a]) / 2; let m = s; for (let k = s; k < e; k++) if (mid[3 * at[k] + a] < cut) { const t = at[k]; at[k] = at[m]; at[m++] = t; } if (m === s || m === e) m = (s + e) >> 1;
    count[i] = 0; todo.push([m, e, i], [s, m, -1]);
  }
  return { n, at, boxes: Float64Array.from(B), kid, from, count };
}
export function nearest(T) {
  const { n, at, boxes, kid, from, count } = boxTree(T), stack = new Int32Array(2 * kid.length + 2), far = new Float64Array(2 * kid.length + 2), gap = (i, x, y, z) => { const k = 6 * i, u = Math.max(boxes[k] - x, 0, x - boxes[k + 3]), v = Math.max(boxes[k + 1] - y, 0, y - boxes[k + 4]), w = Math.max(boxes[k + 2] - z, 0, z - boxes[k + 5]); return u * u + v * v + w * w; };
  let last = 0; const me = { tests: 0, outside: (x, y, z) => (n ? Math.sqrt(gap(0, x, y, z)) : Infinity), to(x, y, z) {   // the triangle nearest to the point before is a good first guess for this one
    if (!n) return Infinity; me.tests++; let best = square(T, last, x, y, z), top = 0; stack[top] = 0; far[top++] = gap(0, x, y, z);
    while (top) {
      const i = stack[--top]; if (far[top] >= best) continue; if (count[i]) { for (let k = from[i]; k < from[i] + count[i]; k++) { const t = at[k]; me.tests++; const d = square(T, t, x, y, z); if (d < best) { best = d; last = t; } } continue; }
      const p = i + 1, q = kid[i], a = gap(p, x, y, z), b = gap(q, x, y, z), first = a <= b; stack[top] = first ? q : p; far[top++] = first ? b : a; stack[top] = first ? p : q; far[top++] = first ? a : b;
    }
    return Math.sqrt(best);
  } }; return me;
}
// The triangles a ray may meet, in their order: those whose small box it goes through. I: three corners for each triangle, P: the places of the corners. Corners that moved need fit()
export function onRay(I, P) {
  const n = I.length / 3, T = new Float64Array(9 * n), read = () => { for (let k = 0; k < 3 * n; k++) { const i = 3 * I[k]; T[3 * k] = P[i]; T[3 * k + 1] = P[i + 1]; T[3 * k + 2] = P[i + 2]; } }; read(); const { at, boxes: B, kid, from, count } = boxTree(T);
  return {
    fit() {   // the same tree around the corners as they are now, from the smallest boxes up
      read(); for (let i = kid.length - 1; i >= 0; i--) for (let a = 0; a < 3; a++) { let lo = Infinity, hi = -Infinity; if (count[i]) for (let k = from[i]; k < from[i] + count[i]; k++) for (let q = a; q < 9; q += 3) { const x = T[9 * at[k] + q]; if (x < lo) lo = x; if (x > hi) hi = x; } else { lo = Math.min(B[6 * i + 6 + a], B[6 * kid[i] + a]); hi = Math.max(B[6 * i + 9 + a], B[6 * kid[i] + 3 + a]); } B[6 * i + a] = lo; B[6 * i + 3 + a] = hi; }
    },
    along(o, d) {   // o: where the ray starts, d: its direction
      const out = [], todo = n ? [0] : []; while (todo.length) {
        const i = todo.pop(); let lo = 0, hi = Infinity; for (let a = 0; a < 3; a++) { const p = B[6 * i + a], q = B[6 * i + 3 + a], e = 1e-6 * (1 + Math.abs(p) + Math.abs(q)); if (Math.abs(d[a]) < 1e-12) { if (o[a] < p - e || o[a] > q + e) lo = Infinity; } else { const u = (p - e - o[a]) / d[a], v = (q + e - o[a]) / d[a]; lo = Math.max(lo, Math.min(u, v)); hi = Math.min(hi, Math.max(u, v)); } }
        if (lo > hi || lo === Infinity) continue; if (count[i]) for (let k = from[i]; k < from[i] + count[i]; k++) out.push(at[k]); else todo.push(i + 1, kid[i]);
      } return out.sort((x, y) => x - y);
    },
  };
}
// The square of the distance from a point to triangle t
export function square(T, t, x, y, z) {
  const k = 9 * t, ax = x - T[k], ay = y - T[k + 1], az = z - T[k + 2], ux = T[k + 3] - T[k], uy = T[k + 4] - T[k + 1], uz = T[k + 5] - T[k + 2], vx = T[k + 6] - T[k], vy = T[k + 7] - T[k + 1], vz = T[k + 8] - T[k + 2];
  const uu = ux * ux + uy * uy + uz * uz, uv = ux * vx + uy * vy + uz * vz, vv = vx * vx + vy * vy + vz * vz, au = ax * ux + ay * uy + az * uz, av = ax * vx + ay * vy + az * vz, nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, N = nx * nx + ny * ny + nz * nz;
  if (N > 1e-24) { const v = vv * au - uv * av, w = uu * av - uv * au; if (v >= 0 && w >= 0 && v + w <= N) { const d = ax * nx + ay * ny + az * nz; return d * d / N; } }   // above the triangle itself
  const e = along(ax, ay, az, ux, uy, uz, au, uu), f = along(ax, ay, az, vx, vy, vz, av, vv), wx = vx - ux, wy = vy - uy, wz = vz - uz, bx = ax - ux, by = ay - uy, bz = az - uz; return Math.min(e, f, along(bx, by, bz, wx, wy, wz, bx * wx + by * wy + bz * wz, wx * wx + wy * wy + wz * wz));
}
function along(x, y, z, u, v, w, d, l) { const k = l > 0 ? Math.min(1, Math.max(0, d / l)) : 0, a = x - k * u, b = y - k * v, c = z - k * w; return a * a + b * b + c * c; }
// Whether a place is drawn, so a click can mean it. above: only what has at least this value is drawn, null: all of it. v: the value there, null without a result. A part that moved in -X has values below zero, and null counts as 0 in a comparison
export const isDrawn = (above, v) => above == null || v == null || v >= above;
