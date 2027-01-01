// Distances to a set of triangles: the tree (studio/near.js) against every triangle one by one, on a mesh with some thousand triangles, and how many triangles it looks at. node app/console/test/test_near.mjs
import { readFileSync } from 'node:fs';
const { nearest, isDrawn } = await import(`data:text/javascript,${encodeURIComponent(readFileSync(new URL('../static/studio/near.js', import.meta.url), 'utf8'))}`);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
function toTri(p, [a, b, c]) {   // the plain way
  const e = [sub(b, a), sub(c, b), sub(a, c)], v = [sub(p, a), sub(p, b), sub(p, c)], n = [e[0][1] * -e[2][2] + e[0][2] * e[2][1], e[0][2] * -e[2][0] + e[0][0] * e[2][2], e[0][0] * -e[2][1] + e[0][1] * e[2][0]], l = Math.hypot(...n);
  if (l > 1e-12 && e.every((q, i) => dot([n[1] * q[2] - n[2] * q[1], n[2] * q[0] - n[0] * q[2], n[0] * q[1] - n[1] * q[0]], v[i]) >= 0)) return Math.abs(dot(n, v[0])) / l;
  return Math.min(...e.map((q, i) => { const k = Math.min(1, Math.max(0, dot(v[i], q) / (dot(q, q) || 1))); return Math.hypot(v[i][0] - k * q[0], v[i][1] - k * q[1], v[i][2] - k * q[2]); }));
}
let seed = 1; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
function holes(n, m) {   // two screw holes of radius 2.25, with n by m squares each
  const T = [], at = (y, i, j) => [20 * j / m, y + 2.25 * Math.cos(2 * Math.PI * i / n), 10 + 2.25 * Math.sin(2 * Math.PI * i / n)]; for (const y of [10, 70]) for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const q = [at(y, i, j), at(y, i + 1, j), at(y, i + 1, j + 1), at(y, i, j + 1)]; T.push([q[0], q[1], q[2]], [q[0], q[2], q[3]]); } return T;
}
const points = (n) => Array.from({ length: n }, () => [30 * rnd() - 5, 80 * rnd(), 20 * rnd()]), bad = [], flat = (T) => Float64Array.from(T.flat(2));
const small = [...holes(40, 25), ...points(200).map((p) => [p, p, p])], N = nearest(flat(small)); let off = 0; for (const p of [...points(600), ...small.slice(0, 100).map((t) => t[1])]) off = Math.max(off, Math.abs(N.to(...p) - Math.min(...small.map((t) => toTri(p, t)))));
if (off > 1e-6) bad.push(`${off} mm off on ${small.length} triangles`);
const big = holes(160, 100), B = nearest(flat(big)), near = points(60000).filter(([, y, z]) => Math.min(Math.abs(Math.hypot(y - 10, z - 10) - 2.25), Math.abs(Math.hypot(y - 70, z - 10) - 2.25)) < 2.75), P = near.filter(([, y, z]) => Math.min(Math.hypot(y - 10, z - 10), Math.hypot(y - 70, z - 10)) > 2.25); for (const p of P) B.to(...p); const each = B.tests / P.length; if (each > 60) bad.push(`${each} triangles looked at for a point, of ${big.length}`);   // points around the holes, as on the wall of a part
if (nearest(new Float64Array(0)).to(0, 0, 0) !== Infinity) bad.push('no triangles is not far');
if (!isDrawn(null, -0.333) || !isDrawn(undefined, -0.333) || !isDrawn(5, null) || !isDrawn(-1, -0.5) || isDrawn(5, 4) || isDrawn(5, NaN)) bad.push('a click on a face with a value below zero is lost, or one meets what is not drawn');
if (!/isDrawn\(this\.slots/.test(readFileSync(new URL('../static/studio/view/viewer.js', import.meta.url), 'utf8'))) bad.push('the view does not ask isDrawn');
console.log(bad.length ? `FAIL: ${bad.join('; ')}` : `ok: ${off.toExponential(1)} mm off on ${small.length} triangles; ${each.toFixed(1)} of ${big.length} looked at for a point`); process.exit(bad.length ? 1 : 0);
