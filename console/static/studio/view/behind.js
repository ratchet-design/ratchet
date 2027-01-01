// Whether the part covers a place on it, and from where one sees that place. Numbers only, no page: bodies are { id, pos, index, off, field, above, face }.
// off: hidden or drawn faint, so it covers nothing. above: only what has at least this value is drawn. face: the cut face, which the section never takes away. clip: [x, y, z, d], what is below 0 is cut away
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const TINY = 2e-4, INSIDE = 5e-3;   // of the size of the part: so near a surface a place lies on it; so far from every surface it is inside
// The place on the skin nearest to p: { id, tri, w: weights of its corners, n: the way the skin looks, gap }
export function anchor(bodies, p, nearestOn) {
  let best = null, far = Infinity;
  for (const { id, pos: P, index: I } of bodies) for (let t = 0; t < I.length; t += 3) {
    const a = 3 * I[t], b = 3 * I[t + 1], c = 3 * I[t + 2]; let q = 0; for (let k = 0; k < 3; k++) { const x = P[a + k], y = P[b + k], z = P[c + k], lo = x < y ? (x < z ? x : z) : y < z ? y : z, hi = x > y ? (x > z ? x : z) : y > z ? y : z, d = p[k] < lo ? lo - p[k] : p[k] > hi ? p[k] - hi : 0; q += d * d; } if (q >= far) continue;
    const T = [a, b, c].map((i) => [P[i], P[i + 1], P[i + 2]]), w = nearestOn(p, T), e = Math.hypot(...[0, 1, 2].map((k) => w[0] * T[0][k] + w[1] * T[1][k] + w[2] * T[2][k] - p[k])); if (e * e < far) { far = e * e; best = { id, tri: [I[t], I[t + 1], I[t + 2]], w, n: unit(cross(sub(T[1], T[0]), sub(T[2], T[0]))), gap: e }; if (!e) return best; }
  }
  return best;
}
export const isInside = (a, L) => !a || a.gap > INSIDE * L;
// eye: { at } for a view with perspective, { dir } for one without. n: the way the skin looks there; a place that is not turned away is asked a hair above it, so a wall seen along its face does not cover itself
export function covered(bodies, p, eye, L, clip = null, n = null) {
  const D = eye.at ? sub(eye.at, p) : eye.dir, end = eye.at ? Math.hypot(...D) : Infinity, d = unit(D), [dx, dy, dz] = d, eps = TINY * L, [px, py, pz] = n && dot(n, d) > -1e-3 ? p.map((x, i) => x + eps * n[i]) : p;
  for (const { pos: P, index: I, off, field: F, above, face } of bodies) if (!off) for (let t = 0; t < I.length; t += 3) {
    const a = 3 * I[t], b = 3 * I[t + 1], c = 3 * I[t + 2], ax = P[a], ay = P[a + 1], az = P[a + 2], ux = P[b] - ax, uy = P[b + 1] - ay, uz = P[b + 2] - az, vx = P[c] - ax, vy = P[c + 1] - ay, vz = P[c + 2] - az;
    const hx = dy * vz - dz * vy, hy = dz * vx - dx * vz, hz = dx * vy - dy * vx, det = ux * hx + uy * hy + uz * hz; if (det === 0) continue;
    const sx = px - ax, sy = py - ay, sz = pz - az, u = (sx * hx + sy * hy + sz * hz) / det; if (!(u >= -1e-6 && u <= 1.000001)) continue;
    const qx = sy * uz - sz * uy, qy = sz * ux - sx * uz, qz = sx * uy - sy * ux, v = (dx * qx + dy * qy + dz * qz) / det; if (!(v >= -1e-6 && u + v <= 1.000001)) continue;
    const s = (vx * qx + vy * qy + vz * qz) / det; if (!(s > eps && s < end)) continue;
    if (clip && !face && clip[0] * (px + s * dx) + clip[1] * (py + s * dy) + clip[2] * (pz + s * dz) + clip[3] < 0) continue;
    if (above != null && F && !((1 - u - v) * F[I[t]] + u * F[I[t + 1]] + v * F[I[t + 2]] >= above)) continue;
    return true;
  }
  return false;
}
// The directions one sees the place from, the best first: onto the skin rather than along it, little turning, not straight from above. None for a place nothing can see
export function* sights(bodies, p, n, now, L, clip = null) {
  const all = [unit(n)]; for (let x = -2; x <= 2; x++) for (let y = -2; y <= 2; y++) for (let z = -2; z <= 2; z++) if (x || y || z) all.push(unit([x, y, z]));
  const good = (d) => 0.6 * dot(n, d) + 0.4 * dot(now, d) - 0.3 * +(Math.abs(d[2]) > 0.95); for (const d of all.sort((a, b) => good(b) - good(a))) if (!covered(bodies, p, { dir: d }, L, clip, n)) yield d;
}
