// What is written on the model apart from dimensions: supports and loads, the peak, probes, a question or a lost face.
import { S, numbers, judged, breaks, plain, isModes } from '../store.js';
import { peak, hold, nearestOn } from '../surface.js'; import { anchor, isInside, covered, sights } from './behind.js'; import { settle } from './tags.js';
import { setup, faceOf, sidesOf, span, mainBody, view } from './pick.js';
import { items } from '../items.js'; import { inGroup } from '../groups.js'; import { dirOf } from '../setup.js';
import { say } from '../units.js'; import { readMarks } from '../onface.js'; import { above, lowLabel, lowest } from '../only.js';
import { $, esc, icon, num } from '../ui/dom.js';
import { probeText } from '../ui/results.js'; import { onlyAt, inLen } from '../ui/readout.js';
import { row, frameNow, madeOf, swingOnly, pct } from '../sets.js';
import { isFasten, fastenItem, supportsOf } from '../fasten.js'; import { sides, boltLine } from '../fastened.js';
import { zones, zoneMarks, inZones, canLeave } from '../zones.js'; import { middleOf } from '../ui/area.js';
import { KINDS } from '../ui/ai-pane.js';
// A question about a face is a card on the model with its answers; long ones are answered in the pane
const short = (t, n) => (t.length > n ? `${t.slice(0, n - 1).trimEnd()}…` : t), words = (o) => (typeof o === 'string' ? o : o.label || o.text || '');
const qcard = (q) => { const L = (q.options || []).map(words).map((t, i) => [t, i]).filter(([t]) => t !== 'change'), all = L.length && L.length <= 3 && L.every(([t]) => t.length <= 26), say = (t) => (/^[a-z_]+$/.test(t) ? t.replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase()) : t); return `<p>${icon('q')}<span>${esc(short(q.text, 110))}</span></p><div class="bt">${all ? L.map(([t, i]) => `<button type="button" class="btn ${t === q.recommended ? 'go' : ''}" data-do="answer:${esc(q.id)}:${i}">${esc(say(t))}</button>`).join('') : `<button type="button" class="btn" data-do="toQuestion:${esc(q.id)}">Answer</button>`}</div>`; };

const light = () => document.documentElement.dataset.theme === 'light', HOLD = [0x1d4ed8, 0x3b73ff], RED = [0xc4161c, 0xff3b3b];   // [light, dark]: full colours, they have to stand out on a grey part (studio.css has the same for the rows)
const BC = { fixed: HOLD, spring: HOLD, displacement: HOLD, cylindrical: HOLD, remote_disp: HOLD, bonded: [0x7e22ce, 0xa855f7], contact: [0x0f766e, 0x14b8a6], bolt: [0x0e7490, 0x06a5c9], pin: [0xbe185d, 0xec3a8b], film: [0x0369a1, 0x0ea5e9] };
const col = (k) => (BC[k] || RED)[light() ? 0 : 1], LOAD = () => col('load'), PICK = 0xf59e0b;
const mul = (a, b, k) => a.map((x, i) => x + b[i] * k), unit = (v) => { const l = Math.hypot(...v); return l > 0 ? v.map((x) => x / l) : null; };

// The arrow of a load: it ends on a face it pushes on, and starts in a hole or on a face it pulls. The load whose card is open has one before its size is typed: the direction the card shows
const wayOf = (it) => (it.vec ? unit(it.vec) : S.sel === it.id && ['force', 'bearing', 'remote_force', 'joint'].includes(it.kind) ? dirOf(it.id, ['remote_force', 'joint'].includes(it.kind) ? 'force' : 'vector') : null);
function arrowOf(it) {
  if (it.at) { const v = wayOf(it), l = 0.13 * span(); return v ? { from: mul(it.at, v, -l), to: it.at, at: mul(it.at, v, -l) } : { at: it.at }; }
  const f = faceOf(it.faces, it.body); if (!f) return null; const v = wayOf(it) || ((it.kind === 'pressure' || it.kind === 'depth') && f.dir ? f.dir.map((x) => (it.num < 0 ? x : -x)) : null); if (!v) return { at: it.area ? middleOf(it.area) : f.at };
  const l = 0.17 * span(), push = f.flat && f.dir && v[0] * f.dir[0] + v[1] * f.dir[1] + v[2] * f.dir[2] < -0.2, p = it.area ? middleOf(it.area) : f.flat ? f.at : f.mid; const end = mul(p, v, push ? -l : l); return push ? { from: end, to: p, at: end } : { from: p, to: end, at: end };
}
const shown = () => (S.compare || !S.M ? [] : items(setup()).filter((i) => (i.faces.length || i.at) && !i.off));
// the bolts or the weld whose card is open, with the support it hangs on
const joint = () => { const s = setup(), it = plain() && isFasten(S.sel) && fastenItem(s, S.sel); return it ? { it, id: S.sel, sup: it.support ? supportsOf(s, it) : null } : null; };
const askFace = () => (S.b?.questions || []).filter((q) => !q.answer && Number.isInteger(q.face));
export function marks(viewer) {
  const t = [], a = [], body = mainBody(); if (!S.M || S.compare) return viewer.mark(t, a);
  const J = joint();
  if (plain()) for (const i of shown()) {
    const on = S.sel === i.id || inGroup(S.sel, i.id) || (J && (J.sup ? J.sup.includes(i.it) : [].concat(J.it.connection || []).includes(i.it.name))); if (i.group === 'connections' && S.sel && !on) continue; if (i.faces.length) for (const o of i.on) t.push({ ...o, area: i.area, color: col(i.kind), opacity: S.sel && !on ? 0.4 : 0.8 }); if (i.faces2?.length) t.push({ body: i.body2, faces: i.faces2, color: col(i.kind), opacity: S.sel && !on ? 0.4 : 0.7 });
    if (i.group === 'loads') for (const o of i.on?.length > 1 ? i.on : [{}]) { const w = arrowOf({ ...i, ...o }); if (w?.from) a.push({ from: w.from, to: w.to, color: LOAD(), ghost: !!S.sel && !on }); }   // a load on several solids has an arrow on each
  }
  t.push(...zoneMarks(), ...readMarks());
  for (const g of S.picking?.also || []) t.push({ body: g.body, faces: g.faces, color: PICK, opacity: 0.8 });
  if (S.picking?.faces?.length) t.push({ body: S.picking.body || body, faces: S.picking.faces, color: PICK, opacity: 0.8 });
  const ns = !plain() && S.sel ? shown().find((x) => x.id === S.sel) : null; if (ns) for (const o of ns.on) t.push({ ...o, area: ns.area, color: col(ns.kind), opacity: 0.2, rim: !ns.area });   // the colours of the result stay readable under the row that is open
  if (S.sel?.startsWith('bar/')) t.push({ body, faces: [+S.sel.slice(4) + 1], color: PICK, opacity: 0.75 });
  if (S.sel?.startsWith('ns/')) for (const o of sidesOf(S.sel.slice(3))) t.push({ ...o, color: PICK, opacity: 0.6 });
  for (const q of askFace()) t.push({ body, faces: [q.face], color: 0xeac54f, opacity: 0.9 });
  if (S.sel === 'shell' && Array.isArray(setup()?.shell?.faces)) t.push({ body, faces: setup().shell.faces, color: PICK, opacity: 0.6 });   // the side that is calculated
  if (S.ai.point) t.push({ body, faces: [S.ai.point.face], color: 0xeac54f, opacity: 0.7 });
  const on = S.face || S.asking; if (on?.face != null) t.push({ body: on.body || body, faces: [on.face], color: PICK, opacity: 0.7, rim: true, through: true });
  if (S.hoverFace && !S.drag) t.push({ body: S.hoverFace.body, faces: [S.hoverFace.face], color: S.picking || plain() ? PICK : 0x22d3ee, opacity: S.hoverFace.over ? 0.45 : S.picking || plain() ? 0.16 : 0, rim: true, over: S.hoverFace.over });
  viewer.mark(t, a);
}
// The place where a field has its lowest value (way -1) or its largest move (way 1), on the shape before it bends: [x, y, z, value]
function extreme(k, way, skip) { let v = -Infinity, at = null; for (const b of S.M.bodies) { const F = S.hidden[b.id] ? null : b.fields[k]; if (F) for (let i = 0; i < F.length; i++) { const x = way < 0 ? -F[i] : Math.abs(F[i]); if (x > v && !skip?.(b.id, i)) { v = x; at = [b, i]; } } } if (!at) return null; const [b, i] = at, p = b.pos; return p.length > 3 * i ? [p[3 * i], p[3 * i + 1], p[3 * i + 2], b.fields[k][i]] : null; }
function around(c) { const n = unit(c.axis), i = n.map(Math.abs).indexOf(Math.min(...n.map(Math.abs))), e = [0, 1, 2].map((k) => +(k === i)), x = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], u = unit(x(n, e)), v = x(n, u); return Array.from({ length: 49 }, (_, k) => mul(mul(c.center, u, c.r * Math.cos(k * Math.PI / 24)), v, c.r * Math.sin(k * Math.PI / 24))); }   // a round weld as a line of points
const GAP = 4, wide = (s) => s.replace(/<svg.*?<\/svg>/g, '___').replace(/<[^>]*>/g, '').replace(/&\w+;/g, '_').length * 7.4 + 16;
// Which marks lie behind the part. Asked once when the view rests; while it turns the last answer stays
const REST = 120, VIEWS = ['front', 'right', 'top', 'back', 'left', 'bottom'];
const corners = () => { const { dir, up } = view('iso'), k = up.indexOf(1), [a, b] = [0, 1, 2].filter((i) => i !== k); return [1, -0.5].flatMap((h) => [[1, 1], [1, -1], [-1, 1], [-1, -1]].map(([x, y]) => ({ h, dir: dir.map((d, i) => d * (i === a ? x : i === b ? y : h)), up }))); };   // from as high as Iso, then from a little below: a place on the ceiling of a hole
function hiding(viewer) {
  const at = new Map(), said = new Map(); let mesh = '', rest = '', want = '', timer = 0, opened = null; const list = (k) => [...viewer.slots[k].values()];
  const drawn = (o) => (viewer.anim ? o.b.pos : o.mesh.geometry.attributes.position.array);   // what swings is asked in its middle
  const bodies = () => [...list(0), ...list(2)].map((o) => ({ id: o.b.id, pos: drawn(o), index: o.b.index, off: o.b.hidden || o.b.ghost, field: o.b.field, above: o.scale?.above, face: !!o.face })), clip = () => (S.section ? [...viewer.clip.normal.toArray(), viewer.clip.constant] : null), eye = () => (viewer.cam === viewer.ortho ? { dir: viewer.v.toArray() } : { at: viewer.cam.position.toArray() });
  const put = (a, p, arr) => { const o = a && viewer.slots[0].get(a.id); if (!o) return p; const P = arr(o), B = o.b.pos; return p.map((x, k) => x + a.tri.reduce((s, v, i) => s + a.w[i] * (P[3 * v + k] - B[3 * v + k]), 0) + (isInside(a, viewer.L) ? 0 : a.on[k] - x)); };   // goes with the shape when it bends, and lies on the skin that is drawn
  const pose = () => ({ at: viewer.at.clone(), v: viewer.v.clone(), u: viewer.u.clone(), span: viewer.span, moved: viewer.moved, fitL: viewer.fitL });
  const ask = (m) => covered(bodies(), put(m.a, m.p, drawn), eye(), viewer.L, clip(), m.a?.n);
  return {
    start() {   // once for each picture
      const now = [S.M.rev, ...list(0).map((o) => `${o.b.id} ${o.b.index.length}`)].join(); if (now !== mesh) { mesh = now; at.clear(); said.clear(); }
      const key = [...viewer.cam.matrixWorld.elements.map((x) => x.toFixed(4)), viewer.cam === viewer.ortho, clip(), mesh, !!viewer.anim, ...[...list(0), ...list(2)].map((o) => `${+!!(o.b.hidden || o.b.ghost)} ${o.b.amount} ${o.scale?.above} ${o.rev}`)].join(); if (key === rest) return; if (key === want && !timer) { rest = key; said.clear(); return; }
      if (key !== want) { want = key; clearTimeout(timer); timer = setTimeout(() => { timer = 0; viewer.draw(); }, REST); }
    },
    of(p) {   // { p, a: the place and what it lies on, now: where it is drawn, back: the part covers it }
      const k = p.join(); let a = at.get(k); if (a === undefined) { a = anchor(list(0).map((o) => ({ id: o.b.id, pos: o.b.pos, index: o.b.index })), p, nearestOn); if (a) { const P = viewer.slots[0].get(a.id).b.pos; a.on = [0, 1, 2].map((i) => a.tri.reduce((s, v, q) => s + a.w[q] * P[3 * v + i], 0)); } at.set(k, a); }
      const m = { p, a }; if (!said.has(k)) said.set(k, ask(m)); return { ...m, now: put(a, p, (o) => o.mesh.geometry.attributes.position.array), back: said.get(k) };
    },
    turn(m, dirs) {   // to a view that shows the place; the view stays when none does
      const was = pose();
      for (const d of dirs || (m.a ? sights(bodies(), put(m.a, m.p, drawn), m.a.n, was.v.toArray(), viewer.L, clip()) : [])) { viewer.frame(d.dir || d, d.up); if (!ask(m)) return true; } Object.assign(viewer, was); viewer.place(); return false;
    },
    open(m) {   // the results of a check open in a view that shows the place of the verdict, a corner before a flat one, unless the user has turned the part
      const k = S.sees === 'checked' && S.mode === 'results' && !viewer.anim ? `${S.pid} ${S.checked?.version}` : null; if (!k || k === opened) return; opened = k; if (m.back && !viewer.moved) queueMicrotask(() => { const old = pose(), was = old.v.toArray(), all = [...said.keys()].map((q) => ({ p: q.split(',').map(Number), a: at.get(q) })), C = corners().map((c) => { viewer.frame(c.dir, c.up); return { ...c, seen: all.filter((x) => !ask(x)).length, near: viewer.v.toArray().reduce((t, x, i) => t + x * was[i], 0) }; }).sort((x, y) => y.h - x.h || y.seen - x.seen || y.near - x.near); if (this.turn(m, [...C, ...VIEWS.map(view)])) { viewer.moved = false; viewer.now(); } else { Object.assign(viewer, old); viewer.place(); } });
    },
  };
}
export function mountAnnotations(viewer) {
  const hide = hiding(viewer), kept = new Map(), sizes = new Map(); let backs = []; document.fonts?.ready.then(() => sizes.clear());
  const layer = document.createElement('div'); $('#tags').append(layer); let html = '';
  layer.addEventListener('click', (e) => { const m = backs[e.target.closest('[data-back]')?.dataset.back]; if (m && hide.turn(m)) viewer.moved = true; });   // a mark behind the part: the view turns to it, and its card opens as always
  const triad = () => { const q = viewer.cam.matrixWorldInverse.elements; $('#triad').innerHTML = [['X', 0, '#f87171'], ['Y', 1, '#4ade80'], ['Z', 2, '#60a5fa']].map(([n, i, c]) => `<line x1="30" y1="34" x2="${(30 + q[4 * i] * 19).toFixed(1)}" y2="${(34 - q[4 * i + 1] * 19).toFixed(1)}" stroke="${c}"/><text x="${(30 + q[4 * i] * 27).toFixed(1)}" y="${(38 - q[4 * i + 1] * 27).toFixed(1)}" fill="var(--fg)">${n}</text>`).join(''); };
  const clear = (w, wd) => {   // past the free end of the arrow, on the line it is drawn on
    if (!w.from) return [0, -16]; const e = viewer.project(w.at), o = viewer.project(w.at === w.to ? w.from : w.to), d = [e[0] - o[0], e[1] - o[1]], l = Math.hypot(...d); if (l < 4) return [0, -22];
    const x = d[0] / l, y = d[1] / l, r = Math.min(Math.abs(x) > 1e-3 ? wd / 2 / Math.abs(x) : 1e9, Math.abs(y) > 1e-3 ? 12 / Math.abs(y) : 1e9) + 8; return [x * r, y * r];
  };
  const sizeOf = (cls, inner, box) => {   // how large the tag is on the page: measured once for each text
    const k = `${cls}|${inner}`; let z = sizes.get(k); if (!z) { if (sizes.size > 400) sizes.clear(); const e = document.createElement('div'); e.className = `tag ${cls}`; e.style.visibility = 'hidden'; e.innerHTML = inner; $('#tags').append(e); const r = e.getBoundingClientRect(); e.remove(); sizes.set(k, z = [Math.ceil(r.width) || box[0] || wide(inner), Math.ceil(r.height) || box[1] || 24]); } return z;
  };
  const draw = () => {
    backs = []; if (!S.compare && S.M && S.sees) hide.start(); const l = [], lines = [], tags = [], pin = (p, cls, inner, off, lead = false, more = null) => {   // more: the size of a card, or what a click on the tag does; gone when its point is outside the view
      const m = / (pk|ghost|pr)\b/.test(cls) ? hide.of(p.slice(0, 3)) : null, back = m?.back; if (m) { p = m.now; if (back) inner += ', behind'; if (/ pk\b/.test(cls)) hide.open(m); }
      if (m && S.section && viewer.clip.normal.x * p[0] + viewer.clip.normal.y * p[1] + viewer.clip.normal.z * p[2] + viewer.clip.constant < -1e-3) return;   // the section took this place away
      const q = viewer.project(p), box = Array.isArray(more), todo = back ? `data-back="${backs.push(m) - 1}" ${more || 'title="Turn the part to this place"'}` : (!box && more) || ''; if (q[0] < 0 || q[1] < 0 || q[0] > viewer.W || q[1] > viewer.h) return;
      const [w, h] = sizeOf(cls, inner, box && more), name = `${cls} ${inner.replace(', behind', '')}`, n = tags.filter((t) => t.name === name).length; tags.push({ key: `${name} ${n}`, name, cls, inner, todo, back, q, off, w, h, c: / c\b/.test(cls), lead, note: /npin|qcard/.test(cls) });
    };
    const put = () => {   // the tag of the verdict's place first, then questions and notes; no tag covers another, the tools, the colour scale or a bar
      const st = viewer.host.getBoundingClientRect(), wall = (id, way) => { const e = $(id), r = e && !e.hidden && e.childNodes.length && e.getBoundingClientRect(); return r && r.width && r.height ? [{ way, r: [r.left - st.left - GAP, r.top - st.top - GAP, r.right - st.left + GAP, r.bottom - st.top + GAP] }] : []; };
      const first = tags.find((t) => / pk\b/.test(t.cls)), rank = (t) => (t === first ? 0 : t.note ? 1 : 2), T = [...tags].sort((a, b) => rank(a) - rank(b)); if (!T.length) return;
      settle(T, { W: viewer.W, H: viewer.h, top: 54, walls: [...wall('#legend', 'left'), ...wall('#triad', 'left'), ...wall('#bar', 'up'), ...(S.left ? [] : wall('#readout', 'right'))] }, kept).forEach(({ r, way }, i) => {
        const { q, w, c, cls, inner, todo, back, lead, note } = T[i], f = (x) => x.toFixed(1), y = r[1] + 12;
        if (note) { const e = [Math.max(r[0], Math.min(r[2], q[0])), Math.max(r[1], Math.min(r[3], q[1]))]; lines.push(`<line x1="${f(q[0])}" y1="${f(q[1])}" x2="${f(e[0])}" y2="${f(e[1])}"/><circle cx="${f(q[0])}" cy="${f(q[1])}" r="2.5"/>`); }
        else if (lead || way) { const ex = r[0] > q[0] ? r[0] : Math.min(q[0], r[2]), k = back ? 4 : 0, len = Math.hypot(ex - q[0], y - q[1]) || 1; lines.push(`<g class="${back ? 'back' : / pk\b/.test(cls) ? 'most' : ''}"><line x1="${f(q[0] + k * (ex - q[0]) / len)}" y1="${f(q[1] + k * (y - q[1]) / len)}" x2="${f(ex)}" y2="${f(y)}"/><circle cx="${f(q[0])}" cy="${f(q[1])}" r="${k || 2.5}"/></g>`); }   // to where the label really is
        l.push(`<${todo ? 'button type="button"' : 'div'} class="tag ${cls}" ${todo} style="transform:translate(${f(r[0] + (c ? w / 2 : 0))}px,${f(y)}px)">${inner}</${todo ? 'button' : 'div'}>`);
      });
    };
    if (!S.compare && S.M && S.sees) {
      const R = numbers().rule, main = R ? 's1' : 'stress';   // the field the verdict looks at
      if (S.mode === 'results' && (S.show === 'mises_worst' || (R && S.show === 'stress'))) { const p = peak(S.M, S.show, R ? Infinity : (numbers(true).max ?? Infinity) * 1.0005); if (p) pin(p, 'mono pk', say(p[3], 'stress'), [58, -40], true); }
      if (S.mode === 'results' && S.show === 'peeq') { const p = peak(S.M, 'peeq'); if (p?.[3] > 0) pin(p, 'mono pk', `${pct(p[3])} %`, [58, -40], true); }
      if (S.mode === 'results' && S.show === 'sf' && R?.direction && R.at?.xyz) pin([...R.at.xyz], 'mono pk', `${say(Math.abs(R.ply_stress_MPa), 'stress')}, ${breaks(R)}`, [58, -40], true);
      if (S.mode === 'results' && ['sf', 'fatigue_n', 'fdm_n'].includes(S.show) && !(S.show === 'sf' && R?.direction)) { const p = extreme(S.show, -1, inZones()), n = S.show === 'sf' && !row().length ? numbers().sf : null; if (p?.[3] < 10) pin(p, 'mono pk', `Lowest ${numbers().level === 'checked' ? '' : '~'}${num(n ?? p[3], 2)}`, [58, -40], true); }
      if (S.mode === 'results' && /^u(mag|[xyz])$/.test(S.show)) { const p = extreme(S.show, 1); if (p?.[3]) pin(p, 'mono pk', isModes() ? 'Moves most' : `${numbers().level === 'checked' ? '' : '~'}${inLen(p[3])}`, [58, -40], true); }
      if (S.mode === 'results' && S.show === main && !R?.direction) { const N = numbers(), o = R ? null : onlyAt(N), n = R ? { ...N, max: R.tension_max_MPa } : N, Z = zones(), J = judged(), here = !J || frameNow()?.kind !== 'frequency' || frameNow().label === J.case, at = J ? J.xyz : Z.length && R?.governs !== 'compression' && canLeave()?.xyz, p = n.max != null && (J ? (here ? at && [...at, n.max] : peak(S.M, main, Infinity, n.body, inZones(Z))) : at && (!S.M.step || S.M.step === canLeave().step) ? [...at, n.max] : peak(S.M, main, n.max * 1.0005, n.body, inZones(Z))); for (const z of Z) if (z.r?.peak_MPa) pin(z.r.xyz, 'mono ghost', `Left out, ${say(z.r.peak_MPa, 'stress')}`, [40, 46], true, `data-do="select:${z.id}" title="${esc(z.name)}: what is left out"`); if (o?.top) pin(o.at, 'mono ghost', `${say(o.top, 'stress')}, not judged`, [40, 46], true); if (p) pin(p, 'mono pk', `${n.level === 'checked' ? '' : '~'}${say(row().length ? p[3] : n.max, 'stress')}${o ? ', judged place' : ''}${(here ? madeOf() : swingOnly()) ? `, ${here ? madeOf() : swingOnly()}` : ''}`, [58, -40], true, canLeave() ? 'data-do="select:peak" title="Where the highest stress is, and how to leave it out"' : ''); }
      if (S.mode === 'results' && lowest()) { const p = extreme(S.show, -1), t = p && p[3] >= (above() ?? -Infinity) && lowLabel(p[3], numbers().level === 'checked' ? '' : '~'); if (t) pin(p, 'mono pk', t, [-58, 40], true); }
      if (S.mode === 'results' && S.show === 'T') { const p = peak(S.M, 'T'); if (p) pin(p, 'mono pk', `${numbers().level === 'checked' ? '' : '~'}${say(p[3], '°C', 1)}`, [58, -40], true); }
      if (plain()) for (const i of shown()) if (i.group === 'loads' && i.words) { const w = arrowOf(i); if (w) pin(w.at, 'mono c', esc(i.words), clear(w, wide(esc(i.words)))); }
      if (plain()) for (const i of shown()) if (i.group === 'connections' && i.faces2?.length && ![i.body, i.body2].some((b) => S.hidden[b || 'part'])) { const p = faceOf(i.faces, i.body), q = faceOf(i.faces2, i.body2); if (p && q) { const [a, b] = ((i.kind === 'bolt' && boltLine(i)) || [p, q].map((f) => (f.flat ? f.at : f.mid))).map((x) => viewer.project(x)), n = (x) => x.toFixed(1); lines.push(`<g class="join ${S.sel === i.id || inGroup(S.sel, i.id) ? 'on' : ''} ${i.kind === 'bolt' ? 'bolt' : ''}"><line x1="${n(a[0])}" y1="${n(a[1])}" x2="${n(b[0])}" y2="${n(b[1])}"/><circle cx="${n(a[0])}" cy="${n(a[1])}" r="3"/><circle cx="${n(b[0])}" cy="${n(b[1])}" r="3"/></g>`); } }   // which two places a connection joins; not while one of its parts is hidden
      if (plain()) for (const i of shown()) if (i.at && i.group === 'supports') { const q = viewer.project(i.at), on = S.sel === i.id, all = i.it.dofs?.length === 6; lines.push(`<path class="held ${on ? 'on' : ''}" d="${all ? 'M-9 4h18v9h-18z' : 'M0 3l9 14h-18z'}" transform="translate(${q[0].toFixed(1)} ${q[1].toFixed(1)})"/>`); if (on) pin(i.at, 'mono c', esc(`${i.name}: ${i.value}`), [0, 32]); }
      const J = !S.picking && joint(); if (J) {   // where each bolt is, with its number in the results; where the weld runs, and the names of the sides it could run along
        (J.it.at || []).forEach((p, i) => pin(p, 'mono c', String(i + 1), [0, -20], true)); const L = J.it.lines || [], w = L.flatMap((l) => (l.circle ? around(l.circle) : l).slice(1).map((p, i, r) => [i ? r[i - 1] : (l.circle ? around(l.circle) : l)[0], p])).map((l) => l.map((p) => viewer.project(p)));
        if (w.length) lines.push(`<g class="seam">${w.map(([a, b]) => `<line x1="${a[0].toFixed(1)}" y1="${a[1].toFixed(1)}" x2="${b[0].toFixed(1)}" y2="${b[1].toFixed(1)}"/>`).join('')}</g>`); if (J.id.startsWith('welds')) for (const q of sides(J.it)) pin(q.at, 'c', esc(q.name), [0, -16]);
      }
      for (const q of askFace()) { const f = faceOf([q.face]); if (f) pin(f.at, 'qcard', qcard(q), [46, -26], true, [262, 30 + 18 * Math.ceil(Math.min(q.text.length, 110) / 30) + 34 * Math.max(1, (q.options || []).length)]); }
      for (const m of S.b?.marks || []) { const f = faceOf([m.face]); if (f) pin(f.at, 'npin', `<i class="ai">AI</i><span>${esc(short(m.text, 60))}</span>`, [40, -22], true); }
      const by = {}; for (const n of S.b?.notes || []) if (n.anchor?.face != null && (n.kind ? n.status !== 'withdrawn' : n.status === 'pending' || S.face?.face === n.anchor.face)) (by[n.anchor.face] ||= []).push(n);   // a note on a face is a pin; its words show when the face is picked
      for (const n of S.b?.notes || []) if (n.anchor?.point && n.status === 'pending') pin(n.anchor.point, 'npin', `${icon('notes')}<span>${esc(short(n.text, 60))}</span>`, [26, -26], true);   // a note at a point has no face to pick, so its words stay
      for (const [k, L] of Object.entries(by)) { const f = faceOf([+k]), open = S.face?.face === +k && S.face.body === mainBody(), n = L.at(-1); if (f) pin(f.at, 'npin', `<button type="button" data-do="noteAt:${k}" title="${esc(n.text)}" aria-label="Note: ${esc(short(n.text, 60))}">${icon(n.kind ? KINDS[n.kind][0] : 'notes')}${open ? `<span>${esc(short(n.text, 60))}</span>` : ''}${L.length > 1 ? `<span class="mono">${L.length}</span>` : ''}</button>`, [26, -26], true); }
      if (S.ai.point && !askFace().some((q) => q.face === S.ai.point.face)) { const f = faceOf([S.ai.point.face]); if (f) pin(f.at, 'qpin', `${icon('q')}<span>${esc(S.ai.point.text)}</span>`, [46, -26], true); }
      for (const x of S.b?.lost_faces || []) if (x.at) pin(x.at, 'mono bad', esc(x.name || 'Lost face'), [32, -60], true);
      if (S.mode === 'results') S.probes.forEach((p, i) => { const at = hold(p, S.M); if (at) pin(at, 'mono pr', `<b>${i + 1}</b>&ensp;${esc(probeText(p, true))}`, [30, 26], true); });
      if (S.measure?.pts.length) { const P = S.measure.pts, q = P.map((p) => viewer.project(p)); for (const x of q) lines.push(`<circle cx="${x[0]}" cy="${x[1]}" r="3"/>`); if (P.length === 2) { lines.push(`<line x1="${q[0][0]}" y1="${q[0][1]}" x2="${q[1][0]}" y2="${q[1][1]}"/>`); pin(mul(P[0], P[1].map((x, i) => x - P[0][i]), 0.5), 'mono c', say(Math.hypot(...P[1].map((x, i) => x - P[0][i])), 'len', 2), [0, -14]); } }
    }
    put(); const h = l.join(''); if (h !== html) { layer.innerHTML = h; html = h; } $('#lines').innerHTML = lines.join(''); triad();
  };
  viewer.onDraw.push(draw); return draw;
}
