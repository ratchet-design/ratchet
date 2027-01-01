// The handles of a circle or a box on a face while its card is open: pull the middle, pull the edge. Both snap to what is on the face (places.js); Alt does not.
import { S, act, plain } from '../store.js';
import { unit, show, typed } from '../units.js';
import { esc } from '../ui/dom.js';
import { pullable } from '../ui/area.js';
import { snapAt, snapSize, gridOf, around } from '../places.js';

const others = (n) => [0, 1, 2].filter((i) => i !== n);
export function mountAreaGrips(viewer, svg, layer) {
  const own = svg.appendChild(document.createElementNS('http://www.w3.org/2000/svg', 'g')), G = {}, tag = document.createElement('span'); tag.className = 'dimv mono hot'; tag.hidden = true; layer.append(tag); let held = null, frame = 0;
  const aimed = (e) => { const r = viewer.canvas.getBoundingClientRect(); viewer.ray.setFromCamera({ x: (e.clientX - r.left) / viewer.W * 2 - 1, y: 1 - (e.clientY - r.top) / viewer.h * 2 }, viewer.cam); return viewer.ray.ray; };
  const meet = (e, p, d) => { const { origin: o, direction: q } = aimed(e), O = o.toArray(), Q = q.toArray(), s = Q.reduce((t, x, i) => t + x * d[i], 0); if (Math.abs(s) < 0.02) return null; const k = p.reduce((t, x, i) => t + (x - O[i]) * d[i], 0) / s; return k > 0 || viewer.cam === viewer.ortho ? O.map((x, i) => x + k * Q[i]) : null; };   // where the pointer meets a plane
  function to(e, H) {   // { p: the point of the face under the pointer }: a flat face goes on beyond its edge and over its holes
    const { w, a } = H; if (w.flat) return meet(e, w.point(a.at), w.dir); const h = viewer.pick(e); return h?.face === a.face && h.body === w.body ? h.at : null;
  }
  const mmPx = () => 2 * viewer.span / viewer.h, grid = () => { const k = unit('len')[1]; return gridOf(4 * mmPx() * k) / k; };
  function pull(e) {
    const H = held; if (!H) return; const { a, w, k } = H, p = to(e, H); if (!p) return; const q = others(a.n).map((i) => p[i]), free = e.altKey, tol = free ? 0 : 9 * mmPx(), step = free ? 0.001 : grid();
    if (k === 'mid') { const x = free ? { at: q.map((v) => +v.toFixed(3)), on: '' } : snapAt(a, q, w.places, tol, step); H.on = x.on; H.next = around({ ...a, at: x.at, ...(a.deep ? { z: p[a.n] } : {}) }, w.places, w.h); }
    else { const d = q.map((v, i) => v - a.at[i]), half = a.kind === 'circle' ? Math.hypot(...d) : Math.abs(d[k]), x = snapSize(a, k, half, w.places, tol, step); H.on = x.on; H.next = { ...a, size: a.size.map((v, i) => (a.kind === 'circle' || i === k ? x.size : v)) }; }
    act.areaPull(H.next, H.moved); H.moved = true;   // one pull is one step back
  }
  function make(k) {
    const g = document.createElement('button'); g.type = 'button'; g.className = `grip ${k === 'mid' ? 'mid' : ''}`; g.dataset.area = k; layer.append(g);
    g.addEventListener('pointerdown', (e) => {
      if (e.button) return; const w = pullable(); if (!w) return; e.preventDefault(); e.stopPropagation(); g.setPointerCapture(e.pointerId); const from = [e.clientX, e.clientY]; let far = false, last = null; held = { k, w, a: w.a, on: '', id: S.sel };
      const move = (m) => { far ||= Math.hypot(m.clientX - from[0], m.clientY - from[1]) > 3; last = m; if (far && !frame) frame = requestAnimationFrame(() => { frame = 0; if (S.sel === held?.id) pull(last); }); };
      const off = () => { cancelAnimationFrame(frame); frame = 0; for (const [n, f] of [['pointermove', move], ['pointerup', up], ['pointercancel', off]]) g.removeEventListener(n, f); held = null; viewer.draw(); }, up = (m) => { if (far && S.sel === held?.id) pull(m); off(); };
      g.addEventListener('pointermove', move); g.addEventListener('pointerup', up); g.addEventListener('pointercancel', off); viewer.draw();
    });
    g.addEventListener('keydown', (e) => {
      const d = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key], w = d && pullable(); if (!w) return; e.preventDefault(); e.stopPropagation(); const s = (e.shiftKey ? 10 : 1) / unit('len')[1], a = w.a, r = (x) => +x.toFixed(6);
      act.areaPull(k === 'mid' ? { ...a, at: a.at.map((x, i) => r(x + d[i] * s)) } : { ...a, size: a.size.map((x, i) => (a.kind === 'circle' || i === k ? Math.max(s, r(x + (d[0] + d[1]) * s)) : x)) });
    });
    return g;
  }
  // How far the middle is from the nearest edge of a flat face on each side, as on a drawing: { from: the edge, at: the middle, mm, sign }
  const E = [0, 1].map((k) => { const b = document.createElement('button'); b.type = 'button'; b.className = 'dimv mono'; b.hidden = true; b.title = 'From the edge: click to type'; b.addEventListener('click', (e) => { if (b.querySelector('input')) return; e.stopPropagation(); const d = edges(pullable())[k]; if (!d) return; b.innerHTML = `<input value="${+(d.mm * unit('len')[1]).toPrecision(6)}" inputmode="decimal" aria-label="From the edge, ${unit('len')[0]}">`; b._t = null; const i = b.firstChild; i.focus(); i.select(); let over = false;
    const end = (take) => { if (over) return; over = true; const v = typed(i.value, unit('len')[0]), w = pullable(), now = edges(w)[k]; b.textContent = ''; if (take && now && v.v != null && !v.why && i.value !== i.defaultValue) act.areaPull({ ...w.a, at: w.a.at.map((x, j) => (j === k ? +(now.edge + now.sign * v.v / unit('len')[1]).toFixed(6) : x)) }); else { if (take && v.why) act.say(v.why); viewer.draw(); } };
    i.addEventListener('keydown', (q) => { q.stopPropagation(); if (q.key === 'Enter') end(true); else if (q.key === 'Escape') end(false); }); i.addEventListener('blur', () => end(true)); }); layer.append(b); return b; });
  const edges = (w) => (w?.flat && w.places && Math.abs(w.dir[w.a.n]) > 1 - 1e-8 ? w.a.at.map((x, k) => { const lo = x - w.places.lo[k], hi = w.places.hi[k] - x, sign = lo <= hi ? 1 : -1; return { edge: sign > 0 ? w.places.lo[k] : w.places.hi[k], mm: Math.min(lo, hi), sign }; }) : []);
  viewer.onDraw.push(() => {
    const w = plain() && !S.compare && S.M && S.sel ? pullable() : null, a = w?.a, n = (x) => show(x, 'len'), mm = unit('len')[0]; let out = '';
    for (const k of ['mid', 0, 1]) {
      const p = w && (k === 'mid' ? w.point(a.at) : k < a.size.length ? w.point(a.at.map((x, i) => x + (i === k ? a.size[k] / 2 : 0))) : null), g = G[k] || (w ? G[k] = make(k) : null); if (!g) continue; g.hidden = !p; if (!p) continue;
      const [x, y] = viewer.project(p); g.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px)`; const say = k === 'mid' ? 'Move it' : 'Change its size'; if (g.title !== say) { g.title = say; g.setAttribute('aria-label', `${say}: pull, or use the arrow keys`); }
    }
    if (w && (held?.k === 'mid' || S.aim === S.sel)) for (const q of w.places?.at.slice(0, 60) || []) { const [x, y] = viewer.project(w.point(q.at)); out += [[7, 0], [0, 7]].map(([i, j]) => `<line style="stroke:var(--acc)" x1="${(x - i).toFixed(1)}" y1="${(y - j).toFixed(1)}" x2="${(x + i).toFixed(1)}" y2="${(y + j).toFixed(1)}"/>`).join(''); }
    const D = edges(w); for (const k of [0, 1]) {
      const d = D[k], b = E[k]; b.hidden = !d || !(d.mm > 1e-6); if (b.hidden) continue; const A = viewer.project(w.point(a.at.map((x, i) => (i === k ? d.edge : x)))), B = viewer.project(w.point(a.at)), l = Math.hypot(B[0] - A[0], B[1] - A[1]), q = l ? [(B[1] - A[1]) / l * 5, (A[0] - B[0]) / l * 5] : [0, 0]; if (l < 12) { b.hidden = !b.querySelector('input'); if (b.hidden) continue; }
      out += `<line style="stroke:var(--fg)" x1="${A[0].toFixed(1)}" y1="${A[1].toFixed(1)}" x2="${B[0].toFixed(1)}" y2="${B[1].toFixed(1)}"/><line style="stroke:var(--fg)" x1="${(A[0] - q[0]).toFixed(1)}" y1="${(A[1] - q[1]).toFixed(1)}" x2="${(A[0] + q[0]).toFixed(1)}" y2="${(A[1] + q[1]).toFixed(1)}"/>`;
      const t = n(d.mm); if (!b.querySelector('input') && b.textContent !== t) b.textContent = t; b.style.transform = `translate(${(A[0] + (B[0] - A[0]) * 0.4).toFixed(1)}px,${(A[1] + (B[1] - A[1]) * 0.4).toFixed(1)}px) translate(-50%,-50%)`;
    }
    if (own._t !== out) own.innerHTML = own._t = out; tag.hidden = !w || !held; if (tag.hidden) return;
    const [x, y] = viewer.project(w.point(held.k === 'mid' ? a.at : a.at.map((v, i) => v + (i === held.k ? a.size[held.k] / 2 : 0)))), on = { hole: 'centre of the hole', middle: 'middle of the face' }[held.on] || held.on;
    tag.innerHTML = `${held.k === 'mid' ? `${n(a.at[0])}, ${n(a.at[1])}` : `${a.kind === 'circle' ? 'Ø ' : ''}${n(a.size[held.k])}`} ${mm}${on ? `<small>${esc(on)}</small>` : ''}`; tag.style.transform = `translate(${(x + 16).toFixed(1)}px,${(y - 14).toFixed(1)}px) translate(0,-100%)`;
  });
  // A click while the middle is asked for: near a middle or in a hole it means that place. null: none is near
  act.areaNear = (e, p) => {
    const w = pullable(); if (!w?.places || !e?.clientX) return null; const r = viewer.canvas.getBoundingClientRect(), L = w.places.at.map((q) => { const [x, y] = viewer.project(w.point(q.at)); return { q, d: Math.hypot(x - e.clientX + r.left, y - e.clientY + r.top) }; }).sort((x, y) => x.d - y.d), b = L[0]; if (b?.d < 10) return b.q.at;
    if (p?.face === w.a.face && p.body === w.body) return null; const m = w.flat && meet(e, w.point(w.a.at), w.dir), at = m && others(w.a.n).map((i) => m[i]); return (at && w.places.at.find((q) => q.r && Math.hypot(q.at[0] - at[0], q.at[1] - at[1]) < q.r)?.at) || null;
  };
}
