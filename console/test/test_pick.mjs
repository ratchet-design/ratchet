// The face under the pointer: the search with the tree of boxes (studio/view/viewer.js rayOn) against three's own search, also after the shape has bent and with new triangles, and how many triangles it looks at. node app/console/test/test_pick.mjs
import { readFileSync } from 'node:fs';
import * as T from '../static/three.module.js';
const text = (f) => readFileSync(new URL(`../static/studio/${f}`, import.meta.url), 'utf8').replaceAll('\r\n', '\n'), { onRay } = await import(`data:text/javascript,${encodeURIComponent(text('near.js'))}`);
const src = text('view/viewer.js').match(/^const trees = [\s\S]*?\n}\n/m)[0].replace('export function', 'function'); let looked = 0;
const rayOn = new Function('T', 'onRay', `${src}; return rayOn;`)(T, (...a) => { const t = onRay(...a); return { fit: t.fit, along: (...q) => { const L = t.along(...q); looked += L.length; return L; } }; });
const g = new T.TorusKnotGeometry(20, 6, 200, 40), mesh = new T.Mesh(g, new T.MeshBasicMaterial({ side: T.DoubleSide })), n = g.index.count / 3, bad = [], ray = new T.Raycaster(); let seed = 1, hits = 0, rays = 0;
const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, spot = (r) => new T.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).multiplyScalar(r), said = (L) => JSON.stringify(L.map((h) => [h.faceIndex, ...[h.distance, ...h.point.toArray(), ...h.face.normal.toArray()].map((x) => Math.round(1e8 * x) / 1e8 + 0), h.face.a, h.face.b, h.face.c]));
function same(name) {
  for (let i = 0; i < 150; i++) {
    const from = spot(200), to = spot(50), d = to.sub(from).normalize(); if (i % 5 === 0) d.set(...[[1, 0, 0], [0, -1, 0], [0, 0, 1]][i % 3]); if (i % 5 === 0) from.set(...spot(40).toArray()).addScaledVector(d, -100);
    ray.set(from, d); ray.near = i % 7 ? 0 : 80; ray.far = i % 11 ? Infinity : 110; const a = [], b = []; T.Mesh.prototype.raycast.call(mesh, ray, a); rayOn.call(mesh, ray, b); hits += a.length; rays++; if (said(a) !== said(b)) { bad.push(`${name}: other hits than three finds`); return; }
  }
}
same('at rest'); mesh.material.side = T.FrontSide; same('one side only'); mesh.material.side = T.DoubleSide;
const p = g.attributes.position; for (let i = 0; i < p.count; i++) p.setXYZ(i, p.getX(i) * 1.5, p.getY(i) + 0.01 * p.getX(i) ** 2, p.getZ(i) - 4); p.needsUpdate = true; g.computeBoundingSphere(); same('bent');
g.setIndex(Array.from(g.index.array).slice(0, 9000)); same('new triangles');
if (hits < 300) bad.push(`only ${hits} hits`); if (looked / rays > n / 50) bad.push(`${looked / rays} of ${n} triangles looked at`);
console.log(bad.length ? `FAIL: ${bad.join('; ')}` : `ok: ${hits} hits as three finds them; ${(looked / rays).toFixed(0)} of ${n} triangles looked at for a ray`); process.exit(bad.length ? 1 : 0);
