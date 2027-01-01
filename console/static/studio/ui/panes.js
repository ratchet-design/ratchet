// Panel widths: drag the edge, double-click it for the normal width, or use the arrow keys on it. The terminal keeps its own width.
import { S } from '../store.js';
import { $ } from './dom.js';
const KEY = 'ratchet-studio-widths', LIMIT = { S: [300, 560], R: [200, 560], T: [360, 1000] };
let W = {}; try { W = JSON.parse(localStorage.getItem(KEY)) || {}; } catch { /* a private window: widths last until reload */ }
const slot = (side) => (side === 'L' ? 'S' : S.term.open ? 'T' : side), px = (side) => $(side === 'L' ? '#left' : '#right').offsetWidth;
const PART = 520, RAIL = 32;   // what the part keeps, and a panel that is shut
// Widths kept from a larger window give way until the part has its place. The kept widths stay as they are, for the larger window
export function fit(kept, plain, open, least, room) {
  const out = {}, free = room - PART, side = (o) => (open[o] ? (kept[o] ? least[o] : plain[o]) : RAIL);
  if (kept.L) out.L = Math.max(least.L, Math.min(kept.L, free - side('R')));
  if (kept.R) out.R = Math.max(least.R, Math.min(kept.R, free - (open.L ? out.L || plain.L : RAIL)));
  return out;
}
export function widths() {
  const b = document.body.style; for (const side of ['L', 'R']) b.removeProperty(`--${side}`);
  const own = getComputedStyle(document.body), plain = (side) => parseFloat(own.getPropertyValue(`--${side}`)), open = { L: S.left, R: S.right }, now = fit({ L: W[slot('L')], R: W[slot('R')] }, { L: plain('L'), R: plain('R') }, open, { L: LIMIT[slot('L')][0], R: LIMIT[slot('R')][0] }, innerWidth);
  for (const side of ['L', 'R']) if (now[side]) b.setProperty(`--${side}`, `${now[side]}px`);
  for (const h of document.querySelectorAll('.rz')) { const s = h.dataset.side; h.hidden = !(s === 'L' ? S.left : S.right); h.setAttribute('aria-valuenow', px(s)); [h.ariaValueMin, h.ariaValueMax] = LIMIT[slot(s)]; }
}
const set = (side, v) => {
  const k = slot(side), [a, b] = LIMIT[k]; if (v == null) delete W[k]; else W[k] = Math.round(Math.max(a, Math.min(b, innerWidth * 0.55, v)));
  try { localStorage.setItem(KEY, JSON.stringify(W)); } catch { /* as above */ } widths(); dispatchEvent(new Event('resize'));   // the model fits again in what is left (main.js)
};
export function wirePanes() {
  for (const h of document.querySelectorAll('.rz')) {
    const side = h.dataset.side, dir = side === 'L' ? 1 : -1; let from = null;
    h.addEventListener('pointerdown', (e) => { from = [e.clientX, px(side)]; h.setPointerCapture(e.pointerId); h.classList.add('on'); e.preventDefault(); });
    h.addEventListener('pointermove', (e) => { if (from) set(side, from[1] + dir * (e.clientX - from[0])); });
    h.addEventListener('lostpointercapture', () => { from = null; h.classList.remove('on'); });
    h.addEventListener('dblclick', () => set(side, null));
    h.addEventListener('keydown', (e) => { const d = { ArrowLeft: -16, ArrowRight: 16 }[e.key], end = { Home: 0, End: 1 }[e.key]; if (!d && end == null) return; e.preventDefault(); e.stopPropagation(); set(side, d ? px(side) + dir * d : LIMIT[slot(side)][end]); });
  }
}
