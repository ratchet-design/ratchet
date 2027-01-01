// Dimensions drawn on the model like on a drawing: extension lines, a dimension line, the value, and a grip to pull.
import { S, act, rowOf, isEdit, fmtDim, symDim, plain } from '../store.js';
import { faceOf, box, home, mainBody } from './pick.js';
import { placeEdit, outline } from '../edit.js';
import { esc } from '../ui/dom.js';

const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); };
const axes = [0, 1, 2].flatMap((i) => [1, -1].map((s) => [0, 0, 0].map((_, k) => (k === i ? s : 0))));

// The point of a face to hold a dimension at: where the face looks most along dir, there as far as possible along `far`
function anchor(ids, dir, far) {
  const b = S.M.bodies.find((x) => x.id === mainBody()), want = new Set(ids), seen = new Set(), P = []; let top = 0;
  const per = ids.length > 1 ? new Map() : null;   // two faces mean the edge between them: their shared points
  b.faceOf.forEach((f, t) => { if (!want.has(f)) return; for (let q = 0; q < 3; q++) { const i = b.index[3 * t + q]; if (per) { const n = b.node[i]; if (!per.has(n)) per.set(n, new Set()); per.get(n).add(f); } if (seen.has(i)) continue; seen.add(i); P.push(i); } });
  let pts = P.map((i) => ({ p: [b.pos[3 * i], b.pos[3 * i + 1], b.pos[3 * i + 2]], a: Math.abs(dot([b.normal[3 * i], b.normal[3 * i + 1], b.normal[3 * i + 2]], dir)), n: b.node[i] })); if (!pts.length) return null;
  if (per) { const e = pts.filter((x) => per.get(x.n).size > 1); if (e.length) { return e.reduce((z, x) => { const k = dot(x.p, dir) * 1e3 + dot(x.p, far); return k > z.k ? { k, p: x.p } : z; }, { k: -Infinity, p: null }).p; } }
  for (const x of pts) top = Math.max(top, x.a); pts = pts.filter((x) => x.a > top - 0.01); return pts.reduce((z, x) => { const k = dot(x.p, far); return k > z.k ? { k, p: x.p } : z; }, { k: -Infinity, p: null }).p;
}

// Each dimension keeps the side of the part it was first put at, so nothing jumps while the part changes
let sides = {}, key = '';
function side(r, d, at, edge) {
  if (sides[r.name]) return sides[r.name]; const b = box(), ext = [0, 1, 2].map((i) => b.hi[i] - b.lo[i]), most = Math.max(...ext) || 1; let best = null;
  for (const a of axes) { const i = a.findIndex((x) => x); if (Math.abs(dot(a, d)) > 0.1 || ext[i] < 0.25 * most) continue; const dist = edge ? 0 : a[i] > 0 ? b.hi[i] - at[i] : at[i] - b.lo[i], cost = dist / most + 0.6 * Object.values(sides).filter((x) => x === a).length; if (!best || cost < best.cost - 1e-6) best = { a, cost }; }
  return (sides[r.name] = best?.a || axes.find((a) => Math.abs(dot(a, d)) < 0.9));
}
function place(r) {   // { a, b, ext, leader, end, axis, gain, L }: points in space, for the value asked for; the extension lines stay on the shape on screen
  const h = r.handle; if (!h?.faces?.length || !h.dir) return null; const b = box(), ext = [0, 1, 2].map((i) => b.hi[i] - b.lo[i]), L = Math.max(...ext), d = unit(h.dir), eye = home().dir, v = S.dims[r.name] ?? r.value, v0 = S.shown[r.name] ?? v, move = (v - v0) * (h.scale || 1);
  const thin = ext.indexOf(Math.min(...ext)), front = (p) => { const q = [...p]; if (ext[thin] < 0.25 * L && Math.abs(d[thin]) < 0.5) q[thin] = eye[thin] > 0 ? b.hi[thin] : b.lo[thin]; return q; };   // on the side of a flat part that faces the eye
  if (isEdit(r)) {   // a face that is moved is pulled along its normal; a hole is pulled across its axis, a rounding towards or away from its corner
    const e = placeEdit(r); if (!e) return null; if (r.kind !== 'diameter') { const Q = add(e.at, e.dir, (v - v0) * e.k), end = add(Q, e.dir, 0.1 * L); return { leader: [Q, end], b: Q, end, axis: e.dir, gain: Math.sign(e.k) / Math.max(Math.abs(e.k), 0.1), L }; }
    const flat = (x) => add(x, e.ax, -dot(x, e.ax)), s = side(r, e.ax, e.C), t = Math.abs(dot(s, d)) > 0.9 ? s : add(s.map((x) => x * 0.82), d, 0.57), g = unit(flat(t)), Q = add(e.C, g, v / 2), end = add(e.C, g, v / 2 + 0.16 * L); return { leader: [add(e.C, g, -v / 2), Q, end], b: Q, end, axis: g, gain: 2, L };
  }
  if (r.kind === 'linear') {
    let A, B, s; const two = r.between?.map((f) => faceOf([f])); if (two?.[0] && two[1]) { B = front(two[1].mid); A = front(two[0].mid); if (dot(add(B, A, -1), d) < 0) [A, B] = [B, A]; s = side(r, d, A); A = add(B, d, -dot(add(B, A, -1), d)); }
    else { const f = faceOf(h.faces); if (!f) return null; s = side(r, d, f.mid, true); B = anchor(h.faces, d, s); if (!B) return null; A = add(B, d, -v0); }
    const i = s.findIndex((x) => x), out = s[i] > 0 ? b.hi[i] : b.lo[i], off = (p, k = 0) => { const q = [...p]; q[i] = out + s[i] * (0.085 + k) * L; return q; };
    return { ext: [[A, off(A, 0.02)], [B, off(B, 0.02)]], a: off(A), b: off(add(B, d, move)), axis: d, gain: 1 / (h.scale || 1), mid: true, L };
  }
  const f = faceOf(h.faces.slice(0, 1)); if (!f) return null; const R = (S.dims[r.name] ?? r.value) / (r.kind === 'diameter' ? 2 : 1), R0 = v0 / (r.kind === 'diameter' ? 2 : 1), hole = !f.dir && Math.abs(Math.abs(h.scale || 1) * (r.kind === 'diameter' ? 2 : 1) - 1) < 0.05; let g = d, P;
  if (hole) { const C = front(f.mid), s = side(r, unit(crossAxis(f, thin)), C), t = Math.abs(dot(s, d)) > 0.9 ? s : unit(add(s.map((x) => x * 0.82), d, 0.57)); g = t; P = add(C, g, R0); const Q = add(P, g, move), end = add(C, g, R + 0.16 * L); return { leader: [r.kind === 'diameter' ? add(C, g, -R) : C, Q, end], b: Q, end, axis: g, gain: 1 / (h.scale || 1), L }; }
  P = front(anchor(h.faces, d, eye) || f.at); const Q = add(P, d, move), end = add(Q, d, Math.min(0.12 * L, Math.max(0.05 * L, R * 0.6))); return { leader: [Q, end], b: Q, end, axis: d, gain: 1 / (h.scale || 1), L };
}
const crossAxis = (f, thin) => { const s = [0, 1, 2].map((i) => f.box.hi[i] - f.box.lo[i]), m = [0, 1, 2].reduce((z, i) => (Math.abs(s[(i + 1) % 3] - s[(i + 2) % 3]) < Math.abs(s[(z + 1) % 3] - s[(z + 2) % 3]) - 1e-6 ? i : z), thin); return [0, 1, 2].map((i) => (i === m ? 1 : 0)); };   // the axis of a round hole: the other two extents are the same

const line = (a, b, cls = '') => `<line class="${cls}" x1="${a[0].toFixed(1)}" y1="${a[1].toFixed(1)}" x2="${b[0].toFixed(1)}" y2="${b[1].toFixed(1)}"/>`;
const arrow = (at, to, cls = '') => { const a = Math.atan2(to[1] - at[1], to[0] - at[0]), l = 9, w = 0.32, q = (k) => `${(at[0] + l * Math.cos(a + k)).toFixed(1)} ${(at[1] + l * Math.sin(a + k)).toFixed(1)}`; return `<path class="arr ${cls}" d="M${at[0].toFixed(1)} ${at[1].toFixed(1)}L${q(-w)}L${q(w)}Z"/>`; };

export function mountDimensions(viewer, svg, layer) {
  const els = {}, lines = svg.querySelector('#dimlines');
  function along(p) {   // screen pixels per unit of the value; a direction seen almost end on still pulls at a usable rate
    const z = viewer.project(p.b), q = viewer.project(add(p.b, p.axis, p.L * 0.05)), s = [(q[0] - z[0]) / (p.L * 0.05), (q[1] - z[1]) / (p.L * 0.05)], k = Math.hypot(...s), px = viewer.h / 2 / viewer.span, least = 0.3 * px;
    return k < 1e-9 ? [0, -least] : k < least ? s.map((x) => x / k * least) : s;
  }
  function make(id) {
    const r = rowOf(id), g = document.createElement('button'), l = document.createElement('button'); g.className = 'grip'; g.type = l.type = 'button'; g.dataset.dim = id; g.setAttribute('role', 'slider'); g.setAttribute('aria-label', `${r.label}, pull to change`);
    l.className = 'dimv mono'; l.dataset.do = `typeDim:${id}`; layer.append(g, l);
    g.addEventListener('pointerenter', () => { S.hover = id; viewer.draw(); act.lit?.(); }); g.addEventListener('pointerleave', () => { S.hover = null; viewer.draw(); act.lit?.(); });
    for (const k of ['focus', 'blur']) g.addEventListener(k, () => viewer.draw());
    g.addEventListener('pointerdown', (e) => {
      if (e.button) return; e.preventDefault(); e.stopPropagation(); g.focus({ preventScroll: true }); g.setPointerCapture(e.pointerId); const p = place(rowOf(id)); if (!p) return;
      const ax = along(p), k = ax[0] ** 2 + ax[1] ** 2, v0 = S.dims[id], x0 = e.clientX, y0 = e.clientY; act.beginDrag(id);
      const move = (m) => act.dragTo(id, v0 + ((m.clientX - x0) * ax[0] + (m.clientY - y0) * ax[1]) / k * p.gain), off = () => { g.removeEventListener('pointermove', move); g.removeEventListener('pointerup', up); g.removeEventListener('pointercancel', up); act.dropGrip = null; try { g.releasePointerCapture(e.pointerId); } catch { /* already gone */ } }, up = () => { off(); act.endDrag(); };
      act.dropGrip = off; g.addEventListener('pointermove', move); g.addEventListener('pointerup', up); g.addEventListener('pointercancel', up);
    });
    g.addEventListener('keydown', (e) => { const s = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[e.key]; if (s) { e.preventDefault(); e.stopPropagation(); act.setDim(id, S.dims[id] + s * rowOf(id).step * (e.shiftKey ? 10 : 1)); } });
    return { g, l };
  }
  function draw() {
    const rows = S.fresh ? [...S.rows, S.fresh] : S.rows, names = rows.map((r) => r.name).join('|'); if (names !== key && !S.drag) {   // a face gets its first change: its own row follows the one that stood for it, in the same place
      const was = key.split('|'), old = was.find((n) => n.startsWith('new-')), now = rows.find((r) => !was.includes(r.name) && !r.fresh)?.name, held = els[old]?.g === document.activeElement; key = names; if (old && now && sides[old]) sides[now] = sides[old];
      for (const k in els) if (!rows.some((r) => r.name === k)) { els[k].g.remove(); els[k].l.remove(); delete els[k]; } for (const k in sides) if (!rows.some((r) => r.name === k)) delete sides[k]; if (held && now) { els[now] = make(now); els[now].g.hidden = false; els[now].g.focus({ preventScroll: true }); }
    }
    const on = S.mode === 'shape' && !S.compare && S.M && S.sees, few = S.rows.length <= 6, painted = !plain(); let out = ''; const put = [];
    for (const r of rows) {
      const id = r.name, e = els[id] || (els[id] = make(id)), { g, l } = e, drag = S.drag?.dim === id, mv = S.ai.moving?.dims.includes(id) ? S.ai.moving : null, bad = S.bad?.dim === id, hot = drag || mv || S.hover === id || S.selDim === id || S.typing === id, face = S.face && r.handle?.faces?.includes(S.face.face);
      const p = on && (few || hot || bad || face) && !((S.drag || S.bad) && !drag && !bad) ? place(r) : null; const quiet = painted && !hot && !bad && !face && document.activeElement !== g; g.hidden = !p; l.hidden = !p || quiet; if (!p) continue;   // over the colours of a result only the one that is meant has its lines; the handles of the others show when the pointer or the focus reaches them
      const pr = (x) => viewer.project(x), cls = `${hot ? 'hot' : ''} ${bad ? 'bad' : ''} ${mv ? 'ai' : ''}`, B = pr(p.b); let at; if (quiet) { g.style.transform = `translate(${B[0].toFixed(1)}px,${B[1].toFixed(1)}px)`; g.className = 'grip off'; g.setAttribute('aria-valuemin', r.min); g.setAttribute('aria-valuemax', r.max); g.setAttribute('aria-valuenow', S.dims[id]); continue; }
      if (isEdit(r)) for (const [a, b] of outline(r)) out += line(pr(a), pr(b), 'ghost');
      if (p.ext) for (const [a, b] of p.ext) out += line(pr(a), pr(b), 'ext ' + cls);
      let tight = false; if (p.a) { const A = pr(p.a), len = Math.hypot(B[0] - A[0], B[1] - A[1]); out += line(A, B, cls); if (len > 34) out += arrow(A, B, cls) + arrow(B, A, cls); tight = len < 70; const w = [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2]; at = tight ? [B[0] + 18, B[1]] : w; }
      else { const q = p.leader.map(pr), E = q.at(-1), n = q.length - 1; for (let i = 1; i <= n; i++) out += line(q[i - 1], q[i], cls); out += arrow(q[n - 1], q.length > 2 ? q[0] : E, cls); if (q.length > 2 && r.kind === 'diameter') out += arrow(q[0], q[1], cls); at = [E[0] + (E[0] >= B[0] ? 26 : -26), E[1] + (E[1] > B[1] ? 8 : -8)]; }
      if (drag || mv || bad) {   // the track: how far this one may go, and where it came from
        const from = S.drag?.from ?? mv?.from ?? S.bad?.last, u = along(p), len = Math.hypot(...u), n = [-u[1] / len, u[0] / len], q = (v) => { const k = (v - S.dims[id]) / p.gain; return [B[0] + u[0] * k + n[0] * 12, B[1] + u[1] * k + n[1] * 12]; }, tick = (v, c) => { const a = q(v); return line([a[0] - n[0] * 4, a[1] - n[1] * 4], [a[0] + n[0] * 4, a[1] + n[1] * 4], c); };
        out += (r.fresh ? '' : line(q(r.min), q(r.max), 'track') + tick(r.min, 'track') + tick(r.max, 'track')) + (Number.isFinite(from) ? tick(from, 'was') : '');
      }
      g.style.transform = `translate(${B[0].toFixed(1)}px,${B[1].toFixed(1)}px)`; g.className = `grip ${cls}`; l.className = `dimv mono ${cls}`; g.setAttribute('aria-valuemin', r.min); g.setAttribute('aria-valuemax', r.max); g.setAttribute('aria-valuenow', S.dims[id]); l.title = `${r.label}: click to type a value`;
      const range = `${fmtDim(id, r.min)} to ${fmtDim(id, r.max)}`, sub = drag && !bad ? (S.drag.from === S.dims[id] ? (r.fresh ? '' : range) : `was ${fmtDim(id, S.drag.from)}${r.fresh ? '' : ` · ${range}`}`) : bad ? `last good ${fmtDim(id, S.bad.last)}` : '';
      const txt = mv && mv.dim === id ? `<i class="ai">${{ ai: 'AI', engine: 'Ratchet' }[mv.who] || 'Outside'}</i>${esc(fmtDim(id, mv.from))} → ${esc(fmtDim(id, mv.to))}` : esc(symDim(id, S.dims[id])) + (sub ? `<small>${esc(sub)}</small>` : ''); if (l._t !== txt && !l.querySelector('input')) { l.innerHTML = txt; l._t = txt; }
      const w = (sub ? sub.length * 6.6 : 38) + 14, hh = sub ? 36 : 22; let [x, y] = at; const left = tight; if (left) x += w / 2; x = Math.max(w / 2 + 4, Math.min(viewer.W - w / 2 - 4, x)); y = Math.max(hh / 2 + 4, Math.min(viewer.h - hh / 2 - 4, y));
      if (tight && Math.abs(x - B[0]) < w / 2 + 10 && Math.abs(y - B[1]) < hh / 2 + 10) y = B[1] + (B[1] + hh + 26 < viewer.h ? 1 : -1) * (hh / 2 + 16);   // no room beside the handle
      for (const o of put) if (Math.abs(o.x - x) < (o.w + w) / 2 && Math.abs(o.y - y) < (o.h + hh) / 2) y = o.y + Math.sign(y - o.y || 1) * ((o.h + hh) / 2 + 2); put.push({ x, y, w, h: hh });
      l.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) translate(-50%,-50%)`;
    }
    lines.innerHTML = out;
  }
  viewer.onDraw.push(draw); return draw;
}
