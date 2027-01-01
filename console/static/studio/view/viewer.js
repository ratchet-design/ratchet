// The 3D view: draws bodies from flat arrays, colours them by one field, picks faces, projects points for the overlay.
// The camera is three things: the point looked at (at), the direction from there to the eye (v, with u up on the screen) and half the height seen at that point (span). Both cameras are set from them.
import * as T from 'three';
import { stops, greyOf, colourAt, BANDS } from './colours.js'; import { onRay, isDrawn } from '../near.js'; import { trisOn } from '../surface.js';
const trees = new WeakMap();   // of each shape: its triangles in a tree of boxes, so a click or a pointer that moves looks at a few of them and not at all
export function rayOn(ray, hits) {   // in place of three's own search, with the same answer. `this`: a body, which stands where its corners are
  const g = this.geometry, I = g.index.array, p = g.attributes.position; let t = trees.get(g); if (t?.I !== I || t.p !== p) trees.set(g, t = { I, p, v: p.version, tree: onRay(I, p.array) }); else if (t.v !== p.version) { t.tree.fit(); t.v = p.version; }
  const { origin, direction } = ray.ray, at = new T.Vector3(), front = this.material.side === T.FrontSide; for (const k of t.tree.along(origin.toArray(), direction.toArray())) {
    const [a, b, c] = [I[3 * k], I[3 * k + 1], I[3 * k + 2]], [A, B, C] = [a, b, c].map((i) => new T.Vector3().fromBufferAttribute(p, i)); if (!ray.ray.intersectTriangle(A, B, C, front, at)) continue;
    const distance = origin.distanceTo(at); if (distance >= ray.near && distance <= ray.far) hits.push({ distance, point: at.clone(), object: this, faceIndex: k, face: { a, b, c, normal: T.Triangle.getNormal(A, B, C, new T.Vector3()) } });
  }
}

const V = (a) => new T.Vector3(...a);
// The material of a part. With ONE_COLOUR a triangle takes the colour of its last corner as it is: half way between load case 1 and 3 is not case 2
const PX = { value: new T.Vector2(1, 1) };   // the view in pixels of the screen
// The outline of the cut face, 2 px wide: a line of WebGL has 1 px, so each is drawn five times, moved by a pixel to every side
function outlined(line) { const g = line.geometry; g.instanceCount = 5; g.setAttribute('off', new T.InstancedBufferAttribute(new Float32Array([0, 0, 1, 0, -1, 0, 0, 1, 0, -1]), 2)); line.frustumCulled = false; line.renderOrder = 2; line.material.onBeforeCompile = (s) => { s.uniforms.px = PX; s.vertexShader = `attribute vec2 off; uniform vec2 px;\n${s.vertexShader}`.replace('#include <project_vertex>', '#include <project_vertex>\n  gl_Position.xy += off / px * gl_Position.w; gl_Position.z -= 0.0004 * gl_Position.w;'); }; return line; }
const INNER = { value: 0 };   // 1: the skin is cut open and its inner side is hatched grey, so it never passes for the cut face
const surface = (clip) => { const m = new T.MeshLambertMaterial({ side: T.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, clippingPlanes: [clip] }), flat = (s, k) => s.replace(`#include <${k}>`, T.ShaderChunk[k].replace('varying vec2 vMapUv;', '#ifdef ONE_COLOUR\n flat varying vec2 vMapUv;\n#else\n varying vec2 vMapUv;\n#endif')); m.onBeforeCompile = (s) => { s.vertexShader = flat(s.vertexShader, 'uv_pars_vertex'); s.fragmentShader = flat(s.fragmentShader, 'uv_pars_fragment'); s.uniforms.inner = INNER; s.uniforms.above = m.userData.above ||= { value: 0 }; s.vertexShader = `#ifdef ABOVE\nattribute float val; varying float vVal;\n#endif\n${s.vertexShader}`.replace('#include <begin_vertex>', '#include <begin_vertex>\n#ifdef ABOVE\nvVal = val;\n#endif'); s.fragmentShader = `uniform float inner;\n#ifdef ABOVE\nuniform float above; varying float vVal;\n#endif\n${s.fragmentShader}`.replace('#include <color_fragment>', '#include <color_fragment>\n#ifdef ABOVE\nif (!(vVal >= above)) discard;\n#endif\nif (inner > 0.5 && !gl_FrontFacing) diffuseColor.rgb = vec3(mod(gl_FragCoord.x + gl_FragCoord.y, 10.0) < 1.6 ? 0.12 : 0.3);\n#ifdef LIMIT\nfloat wide = fwidth(vMapUv.x);\nif (vMapUv.y < 0.5 && abs(vMapUv.x - 0.998) < 0.8 * wide) diffuseColor.rgb = vec3(0.01);\n#endif\n#ifdef HATCH\nif (mod(gl_FragCoord.x - gl_FragCoord.y, 14.0) < 1.6) diffuseColor.rgb *= 0.6;\n#endif'); }; return m; };
// Draws only what lies inside a circle or a box on the face (area.js), with a full line at its edge. Every point asks for itself, as the engine asks its nodes, so holes and the end of the face cut it too
function cut(m, a, px) {
  const [u, v] = 'xyz'.replace('xyz'[a.n], ''), w = 'xyz'[a.n], r = a.size[0] / 2, far = a.kind === 'circle' ? 'length(d) - wide2.x' : 'max(abs(d.x) - wide2.x, abs(d.y) - wide2.y)';
  m.onBeforeCompile = (s) => { s.uniforms.mid2 = { value: new T.Vector2(...a.at) }; s.uniforms.wide2 = { value: new T.Vector2(r, (a.size[1] ?? a.size[0]) / 2) }; s.uniforms.deep2 = { value: new T.Vector2(...(a.deep || [-1e9, 1e9])) }; s.vertexShader = `varying vec3 vOn;\n${s.vertexShader}`.replace('#include <begin_vertex>', `#include <begin_vertex>\nvOn = position.${u}${v}${w};`); s.fragmentShader = `varying vec3 vOn; uniform vec2 deep2; uniform vec2 mid2; uniform vec2 wide2;\n${s.fragmentShader}`.replace('#include <color_fragment>', `#include <color_fragment>\nif (vOn.z < deep2.x || vOn.z > deep2.y) discard; vec2 d = vOn.xy - mid2; float far = ${far}; float w = fwidth(far); if (far > 0.0) discard; if (-far < ${(2 * px).toFixed(1)} * w) diffuseColor.a = 1.0;`); };
  m.customProgramCacheKey = () => `area-${a.kind}-${a.n}-${px}`;
}
// A shape on the corners of a body. They are the body's: without this, three.js frees them with the shape, and the body is drawn where it stood then
function onBody(position) { const g = new T.BufferGeometry(); g.setAttribute('position', position); g.addEventListener('dispose', () => g.deleteAttribute('position')); return g; }
// The border of some triangles: the sides that only one of them has
function rimOf(position, idx, color, clip) {
  const n = new Map(), g = onBody(position), out = []; for (let i = 0; i < idx.length; i += 3) for (let k = 0; k < 3; k++) { const a = idx[i + k], b = idx[i + (k + 1) % 3], q = a < b ? `${a},${b}` : `${b},${a}`; n.set(q, n.has(q) ? null : [a, b]); }
  for (const e of n.values()) if (e) out.push(...e); g.setIndex(out); const l = new T.LineSegments(g, new T.LineBasicMaterial({ color, clippingPlanes: [clip] })); l.renderOrder = 2; l.frustumCulled = false; l.material.onBeforeCompile = (s) => { s.vertexShader = s.vertexShader.replace('#include <project_vertex>', '#include <project_vertex>\n  gl_Position.z -= 0.0004 * gl_Position.w;'); }; return l;   // a little in front of the edges of the part, which lie in the same place
}
const sharp = () => Math.min(2, devicePixelRatio);
const within = new WeakMap();   // the triangles a zone reaches, by its distances
export class Viewer {
  constructor(host, canvas) {
    this.host = host; this.canvas = canvas;
    this.r = new T.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.r.setPixelRatio(sharp()); this.r.localClippingEnabled = true;
    this.scenes = [new T.Scene(), new T.Scene()]; this.slots = [new Map(), new Map()]; this.split = false;
    this.rigs = this.scenes.map((s) => {   // the lights turn with the eye, so every side is as bright as the first one
      const g = new T.Group(), k = new T.DirectionalLight(0xffffff, 1.7), f = new T.DirectionalLight(0xffffff, 0.5), h = new T.HemisphereLight(0xffffff, 0xb8bcc6, 1.9);
      k.position.set(-0.5, 0.9, 1.3); f.position.set(1, -0.4, 0.5); h.position.set(0, 1, 0); g.add(k, f, h, k.target, f.target); s.add(g); return g;
    });
    this.persp = new T.PerspectiveCamera(26, 1, 1, 4000); this.ortho = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1); this.cam = this.persp;
    this.at = new T.Vector3(); this.v = new T.Vector3(1, 0, 0); this.u = new T.Vector3(0, 0, 1); this.up = new T.Vector3(0, 0, 1); this.span = 0; this.L = 100; this.inset = { l: 0, t: 0, r: 0, b: 0 };
    this.clip = new T.Plane(new T.Vector3(0, 0, -1), 1e9); this.whole = new T.Plane(new T.Vector3(0, 0, -1), 1e12); this.wire = false; this.slots.push(new Map(), new Map()); this.scenes.push(this.scenes[0], this.scenes[0]);   // the third set is the cut face of the section (cut.js): it lies in the plane, so the plane never cuts it. The fourth is the inner side of what lies above a value
    this.onDraw = []; this.ray = new T.Raycaster(); this.marks = new T.Group(); this.scenes[0].add(this.marks);
    this.onLost = (e) => { e.preventDefault(); this.lost = true; };   // without preventDefault the browser never gives the graphics card back
    this.onBack = () => { this.lost = false; for (const x of this.kinds?.values() || []) x.dispose(); this.kinds?.clear(); this.draw(); };   // three.js loads the shapes again by itself; the programs in `kinds` went with the old context
    canvas.addEventListener('webglcontextlost', this.onLost); canvas.addEventListener('webglcontextrestored', this.onBack);
    (this.watch = new ResizeObserver(() => this.size())).observe(host); this.hands(); this.theme();
  }
  theme() {
    this.dark = document.documentElement.dataset.theme !== 'light'; for (const t of this.ramps?.values() || []) t.dispose(); this.ramps = new Map();
    for (const m of this.slots) for (const b of m.values()) this.skin(b); this.draw();
  }
  ramp({ sf, list, band, weak, below, move, limit } = {}) {   // a colour scale is one row of its picture; the second row is grey, for a place without a value. list: colours for things that have no order, each as wide as the others and none mixed
    const key = list ? list.join() : `${sf ? 'sf' : move ? 'move' : 'stress'}${band ? ' band' : ''}${weak ? ' weak' : ''}${below ? ` ${below}` : ''}${limit ? ' limit' : ''}`, had = this.ramps.get(key); if (had) return had;
    const st = list || stops({ sf, move }), grey = greyOf(), n = list ? list.length : below && band ? BANDS : 256, hard = list || band || weak || below, d = new Uint8Array(2 * n * 4).fill(grey[0]).map((v, i) => (i % 4 === 3 ? 255 : v));
    for (let i = 0; i < n; i++) d.set([...(list ? colourAt([list[i], list[i]], 0, {}) : colourAt(st, below ? (i + 0.5) / n : i / (n - 1), { band, weak, grey, below, limit })), 255], 4 * i);
    const t = new T.DataTexture(d, n, 2); t.colorSpace = T.SRGBColorSpace; t.magFilter = t.minFilter = hard ? T.NearestFilter : T.LinearFilter; t.needsUpdate = true; this.ramps.set(key, t); return t;
  }
  size() { const w = this.host.clientWidth, h = this.host.clientHeight; if (!w || !h || (w === this.w && h === this.h && this.dpr === devicePixelRatio)) return; if (this.dpr !== devicePixelRatio) { this.dpr = devicePixelRatio; this.r.setPixelRatio(this.coarse ? sharp() / 2 : sharp()); } this.w = w; this.h = h; this.r.setSize(w, h, false); PX.value.set(w, h); this.place(); }
  get W() { return this.split ? this.w / 2 : this.w; }
  place() {   // both cameras from at, v, u and span
    if (!this.w || !this.span) return this.draw(); const a = this.W / this.h, p = this.persp, o = this.ortho, D = this.span / Math.tan(p.fov * Math.PI / 360), R = 1.5 * this.L + this.at.distanceTo(this.mid || this.at);
    p.aspect = a; p.near = Math.max(D - R, D / 200, 1e-3); p.far = D + R; o.left = -this.span * a; o.right = this.span * a; o.top = this.span; o.bottom = -this.span; o.near = 0; o.far = 2 * R;
    for (const [c, d] of [[p, D], [o, R]]) { c.up.copy(this.u); c.position.copy(this.at).addScaledVector(this.v, d); c.lookAt(this.at); c.updateProjectionMatrix(); c.updateMatrixWorld(); }
    this.draw();
  }
  // bodies: [{ id, pos, normal, index, node, faceOf, edges, field, disp, amount, ghost, hidden, plain }], scale: { lo, hi, sf, band, weak } or { list: colours, slot: the colour of each value }, rev: raised when positions or fields changed in place
  set(bodies, scale, rev = 0, slot = 0) {
    const m = this.slots[slot], sc = this.scenes[slot], seen = new Set(), face = slot === 2, clip = face ? this.whole : this.clip;
    for (const b of bodies) {
      seen.add(b.id); let o = m.get(b.id);
      if (!o) { const g = new T.BufferGeometry(); o = { mesh: new T.Mesh(g, surface(clip)), line: new T.LineSegments(face ? new T.InstancedBufferGeometry() : new T.BufferGeometry(), new T.LineBasicMaterial({ transparent: true, clippingPlanes: [clip] })), net: new T.Mesh(g, new T.MeshBasicMaterial({ wireframe: true, transparent: true, opacity: 0.35, clippingPlanes: [clip] })) }; if (face) { o.face = true; outlined(o.line); } o.mesh.userData.id = b.id; o.mesh.raycast = rayOn; sc.add(o.mesh, o.line, o.net); m.set(b.id, o); }
      const g = o.mesh.geometry, nv = b.pos.length / 3, fresh = o.index !== b.index, moved = fresh || o.rev !== rev; Object.assign(o, { b, scale, rev, index: b.index });
      if (fresh) {
        const at = (a, n) => new T.BufferAttribute(new Float32Array(a), n), pos = at(3 * nv, 3); pos.usage = T.DynamicDrawUsage; g.setAttribute('position', pos); g.setAttribute('normal', at(3 * nv, 3)); g.setAttribute('uv', at(2 * nv, 2)); const ix = new T.BufferAttribute(b.index, 1); ix.version = (g.index?.version ?? -1) + 1; g.setIndex(ix);   // three.js keeps the mesh lines of an index until one with a higher version comes
        o.line.geometry.setAttribute('position', pos); o.line.geometry.setIndex(new T.BufferAttribute(b.edges, 1));
      }
      if (moved) { g.attributes.position.array.set(b.pos); g.attributes.position.needsUpdate = true; g.attributes.normal.array.set(b.normal); g.attributes.normal.needsUpdate = true; o.bent = false; g.boundingSphere = g.boundingBox = o.line.geometry.boundingSphere = null; }
      if (b.field) { const uv = g.attributes.uv, { lo = 0, hi, list, slot, below } = scale, d = hi - lo || 1; for (let i = 0; i < nv; i++) { const v = b.field[i], none = v !== v; uv.array[2 * i] = none ? 0.5 : list ? (slot[v] + 0.5) / list.length : below ? Math.max(0.0005, Math.min(0.9995, (v - lo) / d + 1e-5)) : 0.002 + 0.996 * Math.max(0, Math.min(scale.limit ? 1e3 : 1, (v - lo) / d)); uv.array[2 * i + 1] = none ? 0.75 : 0.25; } uv.needsUpdate = true; }
      if (scale.above != null && b.field) { if (g.attributes.val?.count !== nv) g.setAttribute('val', new T.BufferAttribute(new Float32Array(nv), 1)); g.attributes.val.array.set(b.field); g.attributes.val.needsUpdate = true; }
      this.bend(o, b.amount || 0); this.straight(o, moved); this.skin(o);
    }
    for (const [id, o] of m) if (!seen.has(id)) { sc.remove(o.mesh, o.line, o.net); o.mesh.geometry.dispose(); o.line.geometry.dispose(); for (const x of [o.mesh, o.line, o.net]) x.material.dispose(); this.straight(o, true, true); m.delete(id); }
    if (!slot) { const box = this.box(); if (box) { this.L = box.getSize(new T.Vector3()).length() || 1; this.mid = box.getCenter(new T.Vector3()); } }
    this.draw();
  }
  box() { const box = new T.Box3(); for (const o of this.slots[0].values()) if (!o.b.hidden) { const g = o.mesh.geometry; if (!g.boundingBox) g.computeBoundingBox(); box.union(g.boundingBox); } return box.isEmpty() ? null : box; }
  bend(o, k) {   // move the vertices along the displacement, k times
    const p = o.mesh.geometry.attributes.position, b = o.b; if (!b.disp || !k) { if (o.bent) { p.array.set(b.pos); p.needsUpdate = true; o.bent = false; o.mesh.geometry.boundingBox = o.mesh.geometry.boundingSphere = null; } return; }
    for (let i = 0; i < p.array.length; i++) p.array[i] = b.pos[i] + k * b.disp[i]; p.needsUpdate = true; o.bent = true; o.mesh.geometry.boundingBox = o.mesh.geometry.boundingSphere = null;   // picking and culling use where it is drawn
  }
  straight(o, moved, gone) {   // the edges of the shape before it bends, drawn behind it while it is shown bent
    const { b } = o, on = !gone && !!(b.disp && b.amount && !b.ghost && !b.hidden); if (o.was && (moved || !on)) { o.was.removeFromParent(); o.was.geometry.dispose(); o.was.material.dispose(); o.was = null; } if (!on || o.was) return;
    const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(new Float32Array(b.pos), 3)); g.setIndex(new T.BufferAttribute(b.edges, 1)); o.was = new T.LineSegments(g, new T.LineBasicMaterial({ transparent: true, opacity: 0.5, clippingPlanes: [this.clip] })); o.mesh.parent.add(o.was);
  }
  skin(o) {
    const { b, mesh, line, net } = o, m = mesh.material, painted = b.field && !b.plain, map = painted ? this.ramp(o.scale) : null, one = !!(map && o.scale?.list), part = !!(map && o.scale?.above != null), limit = !!(map && o.scale?.limit), hatch = !!(o.face && !map), key = [one, part, limit, hatch].join(' '); if (part) (m.userData.above ||= { value: 0 }).value = o.scale.above;
    if (!m.map !== !map || m.transparent !== !!b.ghost || (m.userData.key ?? 'false false false false') !== key) m.needsUpdate = true; m.userData.key = key; m.defines = one || part || limit || hatch ? { ...(one && { ONE_COLOUR: '' }), ...(part && { ABOVE: '' }), ...(limit && { LIMIT: '' }), ...(hatch && { HATCH: '' }) } : undefined;
    m.map = map; m.color.set(painted ? 0xffffff : b.tone || (this.dark ? 0x9ca3af : 0xa8aeb8)); m.transparent = !!b.ghost; m.opacity = b.ghost ? 0.16 : 1; m.depthWrite = !b.ghost;
    mesh.visible = line.visible = !b.hidden; net.visible = this.wire && !b.hidden && !b.ghost; net.material.color.set(this.dark ? 0x000000 : 0x1c1b19); line.material.color.set(o.face && this.dark ? 0xe8eaed : this.dark ? 0x000000 : 0x1c1b19); line.material.opacity = b.ghost ? 0.12 : o.face ? 1 : this.dark ? 0.55 : 0.5; o.was?.material.color.set(this.dark ? 0xe8eaed : 0x1c1b19);
  }
  setWire(on) { if (this.wire === on) return; this.wire = on; for (const m of this.slots) for (const o of m.values()) this.skin(o); this.draw(); }
  look(dir, up) { this.v = V(dir).normalize(); const w = V(up || this.up); this.u = w.addScaledVector(this.v, -w.dot(this.v)); if (this.u.lengthSq() < 1e-6) this.u = Math.abs(this.v.z) < 0.9 ? new T.Vector3(0, 0, 1) : new T.Vector3(0, 1, 0); this.u.addScaledVector(this.v, -this.u.dot(this.v)).normalize(); }
  spills() {   // some of the shown shape is outside the part of the view that nothing covers
    const i = this.inset, q = new T.Vector3(); for (const o of this.slots[0].values()) if (!o.b.hidden && !o.b.ghost) { const a = o.mesh.geometry.attributes.position.array; for (let k = 0; k < a.length; k += 30) { q.set(a[k], a[k + 1], a[k + 2]).project(this.cam); const x = (q.x + 1) / 2 * this.W, y = (1 - q.y) / 2 * this.h; if (x < i.l - 8 || x > this.W - i.r + 8 || y < i.t - 8 || y > this.h - i.b + 8) return true; } } return false;
  }
  frame(dir, up, pad = 1.16) {   // fit all shown bodies into the part of the view that nothing covers
    const pts = []; for (const o of this.slots.flatMap((m) => [...m.values()])) if (!o.b.hidden && !o.b.ghost) { const a = o.mesh.geometry.attributes.position.array, n = a.length / 3, st = Math.max(1, Math.floor(n / 3000)), { pos, disp: d, amount: k } = o.b; for (let i = 0; i < n; i += st) if (this.anim && d && k) for (const s of [k, -k]) pts.push(new T.Vector3(pos[3 * i] + s * d[3 * i], pos[3 * i + 1] + s * d[3 * i + 1], pos[3 * i + 2] + s * d[3 * i + 2])); else pts.push(new T.Vector3(a[3 * i], a[3 * i + 1], a[3 * i + 2])); }   // what swings has room for both ends of its swing
    if (!pts.length || !this.w) return; if (dir) this.look(dir, up);
    const right = new T.Vector3().crossVectors(this.u, this.v), i = this.inset, W = this.W, H = this.h, fw = Math.max(80, W - i.l - i.r), fh = Math.max(80, H - i.t - i.b), q = new T.Vector3(), tan = Math.tan(this.persp.fov * Math.PI / 360), mx = i.l + fw / 2, my = i.t + fh / 2; this.at.copy(this.mid); this.span = this.L;
    const near = this.cam === this.persp ? pts.reduce((m, p) => Math.max(m, q.copy(p).sub(this.mid).dot(this.v)), 0) * tan : 0;   // half the height seen when the eye is at the near end: it never comes closer, also to a long part seen from its end
    for (let k = 0; k < 6; k++) {   // a near corner looks larger, so the fit is measured on the screen and put right
      this.place(); let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; for (const p of pts) { q.copy(p).project(this.cam); const x = (q.x + 1) / 2 * W, y = (1 - q.y) / 2 * H; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
      const z = Math.max((x1 - x0) / fw, (y1 - y0) / fh) * pad, px = 2 * (this.span - near) / H; this.at.addScaledVector(right, ((x0 + x1) / 2 - mx) * px).addScaledVector(this.u, -((y0 + y1) / 2 - my) * px); this.span = near + (this.span - near) * z;
    }
    this.moved = false; this.fitL = this.L; this.place();
  }
  turn(x, y) {   // degrees: about the up axis of the part, then towards or away from it
    const k = Math.PI / 180, up = this.up, right = new T.Vector3().crossVectors(this.u, this.v), a = this.v.angleTo(up), b = Math.max(0, Math.min(Math.PI, a - y * k)) - a, side = new T.Vector3().crossVectors(up, this.v);
    this.v.applyAxisAngle(right, b * (side.lengthSq() < 1e-9 || side.dot(right) >= 0 ? 1 : -1)); this.u.crossVectors(this.v, right).normalize();
    this.v.applyAxisAngle(up, x * k).normalize(); this.u.applyAxisAngle(up, x * k).normalize(); this.moved = this.stir = true; this.place();
  }
  zoom(k, x = this.W / 2, y = this.h / 2) {   // what is under the pointer stays there
    const px = 2 * this.span / this.h, right = new T.Vector3().crossVectors(this.u, this.v), f = 1 - 1 / k; this.at.addScaledVector(right, (x - this.W / 2) * px * f).addScaledVector(this.u, -(y - this.h / 2) * px * f); this.span = Math.max(this.L / 5000, Math.min(this.L * 50, this.span / k)); this.moved = this.stir = true; this.place();
  }
  pan(x, y) { const px = 2 * this.span / this.h; this.at.addScaledVector(new T.Vector3().crossVectors(this.u, this.v), -x * px).addScaledVector(this.u, y * px); this.moved = this.stir = true; this.place(); }
  hands() {   // left or middle drag turns, right drag or Ctrl and middle pans, the wheel zooms; a press that does not move is a click, and a second one centres the view there
    const c = this.canvas; let g = null, last = 0, one = null; const centre = (e) => { const p = this.pick(e); if (p) { this.at.copy(V(p.at)); this.moved = this.stir = true; this.place(); } };
    c.addEventListener('pointerdown', (e) => { this.goes = null; g = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, b: e.button, pan: e.button === 2 || (e.button === 1 && e.ctrlKey), box: e.button === 0 && e.shiftKey && !!this.boxing?.(), far: false }; c.setPointerCapture(e.pointerId); if (e.button === 1) e.preventDefault(); });
    c.addEventListener('pointermove', (e) => { if (!g) return; if (!g.far && Math.hypot(e.clientX - g.x0, e.clientY - g.y0) < 4) return; g.far = true; if (g.box) return this.drawBox(g, e); const dx = e.clientX - g.x, dy = e.clientY - g.y; g.x = e.clientX; g.y = e.clientY; if (g.pan) this.pan(dx, dy); else this.turn(-dx * 0.4, dy * 0.4); });
    c.addEventListener('pointerup', (e) => { const was = g; g = null; if (was?.box && was.far) { this.drawBox(); return this.onBox?.(this.inBox(Math.min(was.x0, e.clientX), Math.min(was.y0, e.clientY), Math.max(was.x0, e.clientX), Math.max(was.y0, e.clientY))); } if (!was || was.far) return; if (was.b === 1) { const now = performance.now(); if (now - last < 400) this.frame(); else centre(e); last = now; } else if (was.b === 0 && one && performance.now() - one.t < 400 && Math.hypot(e.clientX - one.x, e.clientY - one.y) < 5) { one = null; centre(e); } else { one = was.b ? null : { t: performance.now(), x: e.clientX, y: e.clientY }; this.onClick?.(e, was.b); } });
    c.addEventListener('pointercancel', () => { g = null; }); c.addEventListener('contextmenu', (e) => e.preventDefault());
    c.addEventListener('wheel', (e) => { e.preventDefault(); this.goes = null; const r = c.getBoundingClientRect(), x = e.clientX - r.left; this.zoom(Math.exp(-Math.max(-240, Math.min(240, e.deltaMode ? e.deltaY * 33 : e.deltaY)) * 0.0014), this.split ? x % this.W : x, e.clientY - r.top); }, { passive: false });
    Object.defineProperty(this, 'turning', { get: () => !!g?.far });
  }
  project(p) { const q = V(p).project(this.cam); return [(q.x + 1) / 2 * this.W, (1 - q.y) / 2 * this.h]; }
  setOrtho(on) { const c = on ? this.ortho : this.persp; if (c === this.cam) return; this.cam = c; this.place(); }
  pick(e, all = false) {   // the face under the pointer; all: every face on the way through the part, from the front to the back
    const r = this.canvas.getBoundingClientRect(), x = (e.clientX - r.left) / this.W * 2 - 1, y = 1 - (e.clientY - r.top) / this.h * 2; if (x > 1) return all ? [] : null; this.ray.setFromCamera(new T.Vector2(x, y), this.cam);
    const on = [...this.slots[0].values()].filter((o) => o.mesh.visible), met = (ghost, f = 'find') => this.ray.intersectObjects(on.filter((o) => !!o.b.ghost === ghost).map((o) => o.mesh))[f]((h) => this.clip.distanceToPoint(h.point) >= -1e-6 && isDrawn(this.slots[0].get(h.object.userData.id).scale.above, this.spot(h).value)); if (all) { const had = new Set(); return met(false, 'filter').map((h) => this.spot(h)).filter((p) => !had.has(`${p.body}:${p.face}`) && had.add(`${p.body}:${p.face}`)); }
    const hit = met(false) || met(true); return hit && ![...this.slots[2].values()].some((o) => o.mesh.visible && !o.b.ghost && this.ray.intersectObject(o.mesh)[0]?.distance < hit.distance) ? this.spot(hit) : null;   // a part that is drawn faint takes clicks too, but never in front of the one that stands out
  }
  spot(hit) {
    const o = this.slots[0].get(hit.object.userData.id), f = hit.face, b = o.b, w = T.Triangle.getBarycoord(hit.point, ...[f.a, f.b, f.c].map((i) => new T.Vector3().fromBufferAttribute(o.mesh.geometry.attributes.position, i)), new T.Vector3()) || new T.Vector3(1, 0, 0), of = (F) => F[f.a] * w.x + F[f.b] * w.y + F[f.c] * w.z;
    return { body: b.id, face: b.faceOf[hit.faceIndex], t: hit.faceIndex, tri: [f.a, f.b, f.c], w: w.toArray(), at: hit.point.toArray(), normal: f.normal.toArray(), value: b.field ? of(b.field) : null };
  }
  drawBox(g, e) {   // the box that is being drawn, null: gone
    if (!g) { this.boxed?.remove(); this.boxed = null; return; } if (!this.boxed) { this.boxed = document.createElement('div'); this.boxed.className = 'pickbox'; document.body.append(this.boxed); }
    Object.assign(this.boxed.style, { left: `${Math.min(g.x0, e.clientX)}px`, top: `${Math.min(g.y0, e.clientY)}px`, width: `${Math.abs(e.clientX - g.x0)}px`, height: `${Math.abs(e.clientY - g.y0)}px` });
  }
  inBox(x0, y0, x1, y1) {   // the faces that lie wholly in a box on the screen and that the eye reaches
    const r = this.canvas.getBoundingClientRect(), out = [], c = this.cam.position, look = this.cam.getWorldDirection(new T.Vector3());
    for (const [body, o] of this.slots[0]) {
      if (!o.mesh.visible || o.b.ghost) continue; const b = o.b, P = o.mesh.geometry.attributes.position, n = P.count, X = new Float32Array(n), Y = new Float32Array(n), v = new T.Vector3(), off = new Set(), by = new Map(); for (let i = 0; i < n; i++) { v.fromBufferAttribute(P, i).project(this.cam); X[i] = r.left + (v.x + 1) / 2 * this.W; Y[i] = r.top + (1 - v.y) / 2 * this.h; }
      for (let t = 0; t < b.faceOf.length; t++) { const f = b.faceOf[t]; if (f < 0 || off.has(f)) continue; const I = [b.index[3 * t], b.index[3 * t + 1], b.index[3 * t + 2]]; if (I.some((i) => X[i] < x0 || X[i] > x1 || Y[i] < y0 || Y[i] > y1)) { off.add(f); by.delete(f); } else if (by.has(f)) by.get(f).push(t); else by.set(f, [t]); }
      for (const [face, L] of by) {
        const some = []; for (const t of L) { const g = new T.Triangle(...[0, 1, 2].map((q) => new T.Vector3().fromBufferAttribute(P, b.index[3 * t + q]))), m = g.getMidpoint(new T.Vector3()), to = this.cam === this.ortho ? look : m.clone().sub(c); if (g.getNormal(new T.Vector3()).dot(to) < 0) some.push([g.getArea(), m]); }
        some.sort((p, q) => q[0] - p[0]); if (some.slice(0, 12).some(([, m]) => { const [x, y] = this.project(m.toArray()), h = this.pick({ clientX: r.left + x, clientY: r.top + y }); return h?.face === face && h.body === body; })) out.push({ body, face });
      }
    }
    return out;
  }
  seen(id, face) {   // a spot of this face the eye reaches, as pick() gives it: from where the view is, else after turning to the face; null when something covers it from there too
    const o = this.slots[0].get(id), b = o?.b; if (!b) return null; const P = o.mesh.geometry.attributes.position, T3 = [], v = [0, 1, 2].map(() => new T.Vector3()), get = (t) => { for (let q = 0; q < 3; q++) v[q].fromBufferAttribute(P, b.index[3 * t + q]); return new T.Triangle(...v); };
    for (const t of trisOn(b, [face])) T3.push([t, get(t).getArea()]); if (!T3.length) return null; T3.sort((x, y) => y[1] - x[1]); const some = T3.length > 40 ? [...T3.slice(0, 20), ...T3.filter((_, i) => i % Math.ceil(T3.length / 20) === 0)] : T3, r = this.canvas.getBoundingClientRect(), mid = new T.Vector3(), n = new T.Vector3();
    const look = () => { for (const [t] of some) { const g = get(t); g.getMidpoint(mid); g.getNormal(n); const [x, y] = this.project(mid.toArray()), i = this.inset; if (x < i.l || x > this.W - i.r || y < i.t || y > this.h - i.b) continue; const p = this.pick({ clientX: r.left + x, clientY: r.top + y }); if (p?.face === face && p.body === id) return p; } return null; };
    let p = look(); if (p) return p; const [t] = T3[0], g = get(t); g.getMidpoint(mid); g.getNormal(n); const q = mid.toArray(), d = n.toArray();
    for (const s of [[0.25, -0.2, 0.2], [-0.5, 0.4, 0.5], [0.6, 0.6, -0.4], [-1, -1, 0.8]]) { this.frame(d.map((x, i) => x + s[i])); this.moved = true; if ((p = look())) return p; }
    return { body: id, face, t, tri: [0, 1, 2].map((k) => b.index[3 * t + k]), w: [1 / 3, 1 / 3, 1 / 3], at: q, normal: d, value: null };   // a face inside: it can be picked all the same
  }
  hatch(o, t) {   // stripes over everything within t.mm of a region, with a line at its edge. t.zone: the distance of every corner
    const I = o.b.index, Z = t.zone, mm = t.mm, g = onBody(o.mesh.geometry.attributes.position); let w = within.get(Z); if (w?.I !== I || w.mm !== mm) { const idx = []; for (let i = 0; i < I.length; i += 3) { const a = Z[I[i]], b = Z[I[i + 1]], c = Z[I[i + 2]]; if (mm ? a <= mm || b <= mm || c <= mm : a < 1e-6 && b < 1e-6 && c < 1e-6) idx.push(I[i], I[i + 1], I[i + 2]); } within.set(Z, w = { I, mm, idx }); } const { idx } = w; if (!idx.length) return;   // the pointer moves over the part many times while a zone stays as it is
    g.setAttribute('zone', new T.BufferAttribute(t.zone, 1)); g.setIndex(idx); const m = new T.MeshBasicMaterial({ color: this.dark ? 0xffffff : 0x111111, transparent: true, opacity: t.on ? 0.95 : 0.7, side: T.DoubleSide, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3, clippingPlanes: [this.clip] }), px = this.r.getPixelRatio();
    m.onBeforeCompile = (s) => { s.uniforms.edge = { value: t.mm || 1e9 }; s.uniforms.px = { value: px }; s.vertexShader = `attribute float zone; varying float vZone;\n${s.vertexShader}`.replace('#include <begin_vertex>', '#include <begin_vertex>\nvZone = zone;'); s.fragmentShader = `varying float vZone; uniform float edge; uniform float px;\n${s.fragmentShader}`.replace('#include <color_fragment>', '#include <color_fragment>\nif (vZone > edge) discard; if (edge - vZone > 1.6 * px * fwidth(vZone) && mod(gl_FragCoord.x + gl_FragCoord.y, 9.0 * px) > 1.6 * px) discard;'); };
    const x = new T.Mesh(g, m); x.frustumCulled = false; x.renderOrder = 2; this.marks.add(x);
  }
  drop(m) {   // the marks are made anew at every change. The first material of each kind stays, else the graphics card would build its program again each time
    const p = this.r.properties.get(m).currentProgram, k = this.kinds ||= new Map(); if (!p || k.get(p) === m) return p || m.dispose(); if (k.has(p)) m.dispose(); else k.set(p, m);
  }
  // tints: [{ body, faces: [..], color, opacity }]   arrows: [{ from, to, color, ghost }]
  mark(tints, arrows = []) {
    for (const c of [...this.marks.children]) { this.marks.remove(c); c.geometry?.dispose(); if (c.material) this.drop(c.material); }
    for (const t of tints) {
      if (t.path) { const r = 0.004 * this.L, m = new T.MeshBasicMaterial({ color: t.color, depthTest: false }), P = t.path.map(V), c = new T.CurvePath(); P.slice(1).forEach((p, i) => { if (p.distanceTo(P[i]) > 1e-9) c.add(new T.LineCurve3(P[i], p)); }); if (!c.curves.length) continue; const x = new T.Mesh(new T.TubeGeometry(c, Math.min(400, 2 * P.length), r, 6), m), s = new T.Mesh(new T.SphereGeometry(2.6 * r, 16, 12), m); s.position.copy(P[0]); x.renderOrder = s.renderOrder = 8; this.marks.add(x, s); continue; }   // a line on the part with a dot where it starts
      if (t.zone) { const o = this.slots[0].get(t.body); if (o && !o.b.hidden) this.hatch(o, t); continue; }
      const o = this.slots[0].get(t.body); if (!o || o.b.hidden) continue; const idx = []; for (const i of trisOn(o.b, t.faces)) idx.push(o.b.index[3 * i], o.b.index[3 * i + 1], o.b.index[3 * i + 2]);
      if (!idx.length) continue; const g = onBody(o.mesh.geometry.attributes.position); g.setIndex(idx); const x = new T.Mesh(g, new T.MeshBasicMaterial({ color: t.color, transparent: true, opacity: t.opacity ?? 0.45, side: T.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, depthTest: !t.over, clippingPlanes: [this.clip] })); if (t.over) x.renderOrder = 5; if (t.area) cut(x.material, t.area, this.r.getPixelRatio()); x.frustumCulled = false; this.marks.add(x); if (t.rim) { const l = rimOf(o.mesh.geometry.attributes.position, idx, t.color, this.clip); if (t.through || t.over) { l.material.depthTest = false; l.renderOrder = 6; } this.marks.add(l); }   // through: the border of a picked face also shows from the other side
    }
    for (const a of arrows) {
      const A = V(a.from), B = V(a.to), d = B.clone().sub(A), l = d.length(); if (!(l > 0)) continue; const r = 0.0085 * this.L, m = new T.MeshBasicMaterial({ color: a.color, transparent: true, opacity: a.ghost ? 0.4 : 1, depthTest: false }), tip = Math.min(l * 0.45, r * 7);
      const shaft = new T.Mesh(new T.CylinderGeometry(r, r, l - tip, 14), m), cone = new T.Mesh(new T.ConeGeometry(r * 2.6, tip, 18), m), q = new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 1, 0), d.normalize());
      shaft.quaternion.copy(q); cone.quaternion.copy(q); shaft.position.copy(A).addScaledVector(d, (l - tip) / 2); cone.position.copy(A).addScaledVector(d, l - tip / 2); shaft.renderOrder = cone.renderOrder = 9; this.marks.add(shaft, cone);
    }
    this.draw();
  }
  swing(on) {   // play the deformed shape back and forth
    cancelAnimationFrame(this.anim); this.anim = 0; this.goes = this.swept = null; if (!on) { for (const o of this.slots[0].values()) this.bend(o, o.b.amount || 0); return this.draw(); }
    const go = (t) => { this.side(t); for (const o of this.slots[0].values()) if (o.b.disp) this.bend(o, (o.b.amount || 0) * Math.sin(t / 260)); this.now(); this.anim = requestAnimationFrame(go); }; this.anim = requestAnimationFrame(go);
  }
  side(t) {   // what moves straight at the eye does not look like moving. Once for each shape that swings the part turns until most of its movement runs across the screen; after that the view is the user's
    const L = [...this.slots[0].values()].filter((o) => o.b.disp && o.b.amount && !o.b.hidden && !o.b.ghost).map((o) => o.b), shape = L[0]?.disp; if (!shape || this.split) return;
    if (this.swept !== shape) {
      this.goes = null; const box = this.box(); if (!box) return; this.swept = shape; const M = Array(9).fill(0); let all = 0; for (const { disp: d } of L) for (let i = 0, st = 3 * Math.max(1, Math.floor(d.length / 9000)); i < d.length; i += st) for (let a = 0; a < 3; a++) { all += d[i + a] ** 2; for (let b = 0; b < 3; b++) M[3 * a + b] += d[i + a] * d[i + b]; }
      const across = (v) => Math.sqrt(Math.max(0, 1 - M.reduce((s, m, i) => s + m * v[Math.floor(i / 3)] * v[i % 3], 0) / all)); if (!(all > 0) || across(this.v.toArray()) > 0.75) return;
      const size = box.getSize(new T.Vector3()).toArray(), sum = size[0] + size[1] + size[2] || 1, wide = (v) => size.reduce((s, x, i) => s + x * Math.sqrt(Math.max(0, 1 - v[i] ** 2)), 0) / sum; let best = -1, to = null;   // among the views from above: much of the movement, much of the part, little turning
      for (let x = -3; x <= 3; x++) for (let y = -3; y <= 3; y++) for (let z = -3; z <= 3; z++) { const v = new T.Vector3(x, y, z); if (!v.lengthSq()) continue; const h = v.normalize().dot(this.up); if (h < 0.1 || h > 0.93) continue; const p = v.toArray(), s = across(p) * wide(p) + 0.12 * v.dot(this.v); if (s > best) { best = s; to = v; } }
      this.goes = { from: this.v.clone(), to, t };
    }
    if (!this.goes) return; const { from, to, t: t0 } = this.goes, k = matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : Math.min(1, (t - t0) / 450), e = k * k * (3 - 2 * k), v = from.clone().lerp(to, e); if (v.lengthSq() < 1e-3) v.copy(to); this.frame(v.toArray()); if (k === 1) this.goes = null;
  }
  section(on, n = [0, 0, 1], at = 0, solid = false) { INNER.value = +(on && solid); this.clip.normal.set(-n[0], -n[1], -n[2]); this.clip.constant = on ? at : 1e9; this.draw(); }   // keeps what lies below `at` along n
  destroy() {   // a page that drops its view frees the graphics card's memory and stops every timer of it
    this.canvas.removeEventListener('webglcontextlost', this.onLost); this.canvas.removeEventListener('webglcontextrestored', this.onBack);
    this.watch.disconnect(); cancelAnimationFrame(this.anim); cancelAnimationFrame(this.q); clearTimeout(this.rest); this.anim = 0; this.q = -1; this.onDraw = [];
    this.mark([]); for (const [i, m] of this.slots.entries()) this.set([], {}, 0, i); for (const t of this.ramps?.values() || []) t.dispose(); for (const x of this.kinds?.values() || []) x.dispose(); this.r.dispose();
  }
  draw() { if (this.q) return; this.q = requestAnimationFrame((t) => { this.q = 0; this.pace(t); this.now(); }); }
  pace(t) {   // a big part turns in half the sharpness when its frames come late, and is sharp again as soon as it stands still
    if (!this.stir) return; this.stir = false; requestAnimationFrame((next) => { this.late = next - t - (this.over || 0) > 38 ? (this.late || 0) + 1 : 0; if (this.late >= 3 && !this.coarse) { this.coarse = true; this.r.setPixelRatio(sharp() / 2); this.draw(); } });
    clearTimeout(this.rest); this.rest = setTimeout(() => { this.late = 0; if (this.coarse) { this.coarse = false; this.r.setPixelRatio(sharp()); this.draw(); } }, 180);
  }
  now() {
    if (!this.w || !this.span || this.lost) return; const r = this.r; r.setScissorTest(this.split); this.rigs.forEach((g) => g.quaternion.copy(this.cam.quaternion));
    if (this.split) { const w = this.w / 2; r.setViewport(0, 0, w, this.h); r.setScissor(0, 0, w, this.h); r.render(this.scenes[0], this.cam); r.setViewport(w, 0, w, this.h); r.setScissor(w, 0, w, this.h); r.render(this.scenes[1], this.cam); }
    else { r.setViewport(0, 0, this.w, this.h); r.render(this.scenes[0], this.cam); }
    const t = performance.now(); for (const f of this.onDraw) f(); this.over = performance.now() - t;   // the labels over the picture cost the same at any sharpness
  }
}
