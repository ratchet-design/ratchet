// The strip under the 3D view: a curve over time, frequency or load, with a cursor that is tied to the picture above it. Frames that follow each other without a curve get a slider only.
import { S, act, isFrame } from '../store.js';
import { row, frameNow, analysisNow } from '../sets.js';
import { unit } from '../units.js';
import { probeLabel } from '../../fea-model.js';
import { $, put, ib, esc } from './dom.js';

const PAD = { l: 58, r: 18, t: 10, b: 32 }, KIND = { MPa: 'stress', mm: 'len', N: 'force', '°C': '°C', 'W/m²': 'W/m²' };
const f3 = (v) => (!v ? '0' : Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3 ? v.toExponential(1).replace('e+', 'e').replace('-', '−') : (+v.toPrecision(3)).toLocaleString('en-US', { maximumFractionDigits: 9 }).replace('-', '−'));
const nice = (a, b, n) => { const r = (b - a) / n, p = 10 ** Math.floor(Math.log10(r)), s = [1, 2, 5, 10].find((k) => k * p >= r * 0.999) * p, o = []; for (let v = Math.ceil(a / s - 1e-9) * s; v <= b + 1e-9 * s; v += s) o.push(Math.abs(v) < s * 1e-6 ? 0 : v); return o; };
function scaleOf(kind, vals, a, b, zero) {   // data to pixels, with the places of the grid lines
  if (kind === 'log') { const P = vals.filter((v) => v > 0), flat = Math.max(...P) < 1.01 * Math.min(...P) ? 0.5 : 0, lo = Math.log10(Math.min(...P)) - flat, hi = Math.log10(Math.max(...P)) + flat, d = hi - lo, f = (v) => a + (Math.log10(Math.max(v, 1e-300)) - lo) / d * (b - a), t = []; for (let e = Math.floor(lo); e <= hi + 1e-9; e++) for (const k of hi - lo < 1.5 ? [1, 2, 5] : [1]) { const v = k * 10 ** e; if (Math.log10(v) >= lo - 1e-9 && Math.log10(v) <= hi + 1e-9) t.push(v); } f.inv = (p) => 10 ** (lo + (p - a) / (b - a) * d); f.ticks = t; return f; }
  let lo = Math.min(...vals), hi = Math.max(...vals); if (zero) { lo = Math.min(0, lo); hi = Math.max(0, hi); } if (hi - lo < 1e-9 * Math.max(1, Math.abs(hi))) { lo -= Math.abs(lo) * 0.05 || 0.5; hi += Math.abs(hi) * 0.05 || 0.5; } const f = (v) => a + (v - lo) / (hi - lo) * (b - a); f.inv = (p) => lo + (p - a) / (b - a) * (hi - lo); f.ticks = nice(lo, hi, 5); return f;
}
const curve = () => S.series?.find((c) => c.id === S.curve) || null;
// The places of a curve that have a picture: { x, i: the frame }
function stops(c) {
  if (!c) return row().map((i) => ({ i, x: S.set.head.frames[i].value })); if (c.cursor.length) return c.cursor.map((q) => ({ x: q.x, i: q.frame })); const F = S.set?.head.frames || [];
  return c.marks.flatMap((m) => { const i = m.kind === 'step' ? (F.length === 1 ? 0 : F.findIndex((f) => f.label === m.name)) : m.kind === 'mode' ? F.findIndex((f) => f.kind === 'mode' && f.mode === m.mode) : -1; return i < 0 ? [] : [{ x: m.x, i }]; }).sort((a, b) => a.x - b.x);
}
const at = (l, x) => { const X = l.x, n = X.length; if (!(x >= X[0] && x <= X[n - 1])) return null; const i = Math.max(1, X.findIndex((v) => v >= x)), k = X[i] === X[i - 1] ? 1 : (x - X[i - 1]) / (X[i] - X[i - 1]); return l.y[i - 1] + k * (l.y[i] - l.y[i - 1]); };
const nameOf = (l) => { const p = S.b?.setup?.probes?.[l.id]; if (!p) return l.name; const t = probeLabel(l.id, p, S.b.setup); return t.startsWith(`${l.id} · `) ? l.id.replaceAll('_', ' ') : t; };
let now = null;   // what is drawn: { x: the scale, stops }, for the pointer
function draw(c, w, h, dots, on) {
  const [u, k, , zero = 0] = KIND[c.y.unit] ? unit(KIND[c.y.unit]) : [c.y.unit, 1], [ux, kx] = KIND[c.x.unit] ? unit(KIND[c.x.unit]) : [c.x.unit, 1], L = c.lines, lim = c.marks.filter((m) => m.kind === 'limit' && m.y != null), Y = L.flatMap((l) => l.y).filter(Number.isFinite), ylog = c.y.scale === 'log' && Y.some((v) => v > 0);
  const x = scaleOf(c.x.scale, L.flatMap((l) => l.x).map((v) => v * kx), PAD.l, w - PAD.r), y = scaleOf(ylog ? 'log' : 'linear', [...Y, ...lim.map((m) => m.y)].map((v) => v * k + zero), h - PAD.b, PAD.t, c.y.unit !== '°C'), X = (v) => x(v * kx), Q = (v) => y(v * k + zero); now = { x, kx, stops: dots };
  const path = (l) => l.x.map((v, i) => (Number.isFinite(l.y[i]) && (!ylog || l.y[i] > 0) ? `${i ? 'L' : 'M'}${X(v).toFixed(1)} ${Q(l.y[i]).toFixed(1)}` : '')).join(' ').replace(/^ *L/, 'M'); let last = -1e9, room = Infinity; const marks = c.marks.filter((m) => m.x != null && m.kind !== 'step');
  return `<svg width="${w}" height="${h}" class="mono" role="img" aria-label="${esc(c.name)}">${y.ticks.map((v) => `<line class="gr" x1="${PAD.l}" x2="${w - PAD.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${PAD.l - 8}" y="${y(v) + 4}" text-anchor="end">${f3(v)}</text>`).join('')}${x.ticks.map((v) => `<line class="gr v" x1="${x(v)}" x2="${x(v)}" y1="${PAD.t}" y2="${h - PAD.b}"/><text x="${x(v)}" y="${h - PAD.b + 15}" text-anchor="middle">${f3(v)}</text>`).join('')}`
    + marks.map((m) => { const p = X(m.x), left = p > w - 90, t = left ? p - 60 > last && p < room : p > last; if (t) { last = p + (left ? 4 : 64); if (left) room = p; } return `<line class="mk" x1="${p}" x2="${p}" y1="${PAD.t}" y2="${h - PAD.b}"/>${t ? `<text class="mt" x="${p + (left ? -4 : 4)}" y="${PAD.t + 10}" text-anchor="${left ? 'end' : 'start'}">${esc(m.kind === 'peak' ? `${f3(m.x)} Hz` : m.name)}</text>` : ''}`; }).join('')
    + lim.map((m) => `<line class="mk lim" x1="${PAD.l}" x2="${w - PAD.r}" y1="${Q(m.y)}" y2="${Q(m.y)}"/><text x="${w - PAD.r - 4}" y="${Q(m.y) + (Q(m.y) < PAD.t + 14 ? 13 : -4)}" text-anchor="end">${esc(m.name)} ${f3(m.y * k + zero)}</text>`).join('')
    + L.map((l, i) => `<path class="ln k${i % 5}" d="${path(l)}"/>${l.x.length <= 30 ? l.x.map((v, j) => (Number.isFinite(l.y[j]) ? `<circle class="pt" r="2.6" cx="${X(v)}" cy="${Q(l.y[j])}"/>` : '')).join('') : ''}`).join('')
    + (on ? `<g class="cur"><line x1="${X(on.x)}" x2="${X(on.x)}" y1="${PAD.t}" y2="${h - PAD.b}"/>${L.map((l) => at(l, on.x)).filter((v) => v != null && (!ylog || v > 0)).map((v) => `<circle r="4.5" cx="${X(on.x)}" cy="${Q(v)}"/>`).join('')}</g>` : '')
    + `<text class="ax" x="${w - PAD.r}" y="${h - 3}" text-anchor="end">${esc(c.x.name)}, ${esc(ux)}</text></svg>`;
}
export function plot() {
  const el = $('#plot'), sees = ['live', 'checked'].includes(S.sees), c = S.seriesOf === analysisNow() ? curve() : null, R = sees && !isFrame() ? row() : [], old = !sees || !!S.waiting; el.hidden = S.mode !== 'results' || !!S.compare || isFrame() || !(c || R.length); if (S.playing && R.length && !S.running) act.runFrames(); if (el.hidden) { now = null; return; }
  const dots = sees ? stops(c) : [], f = sees ? frameNow() : null, on = dots.find((q) => q.i === S.M?.frame) || null, u = c && (KIND[c.y.unit] ? unit(KIND[c.y.unit]) : [c.y.unit, 1]), many = (S.series || []).length > 1; el.className = `${c ? '' : 'slim'} ${old ? 'late' : ''}`; const word = f?.label ? esc(f.label.replace(/^t=/, 't = ').replace(/^f=([\d.]+)/, (_, x) => f3(+x))) : '';
  const name = !c ? { time: 'Moment', frequency: 'Frequency' }[f?.kind] || 'Load step' : '', title = !c ? `<b>${name}</b>` : many ? `<select aria-label="Curve" data-change="setCurve">${S.series.map((s) => `<option value="${esc(s.id)}" ${s === c ? 'selected' : ''}>${esc(s.name)}</option>`).join('')}</select>` : `<b>${esc(c.name)}</b>`, i = dots.indexOf(on);
  const head = `<div class="pt">${title}${c ? `<span class="mono mut">${esc(u[0])}</span>${c.lines.slice(0, 5).map((l, j) => { const v = on ? at(l, on.x) : null; return `<span class="key k${j % 5}" title="${esc(nameOf(l))}">${c.lines.length === 1 && nameOf(l) === c.name ? '' : `<i>${esc(nameOf(l))}</i>`}${v == null ? '' : ` <b class="mono">${f3(v * u[1] + (u[3] || 0))}</b>`}</span>`; }).join('')}` : `<input type="range" min="0" max="${dots.length - 1}" value="${Math.max(i, 0)}" id="frames" aria-label="${name}" aria-valuetext="${word}">`}<span class="grow"></span>${old ? '<span class="lv">Out of date</span>' : `<span class="mono">${word}</span>`}${R.length ? ib(S.playing ? 'pause' : 'play', S.playing ? 'Stop' : 'Play through', 'toggle:playing', S.playing) : ''}</div>`;
  put(el, c ? `${head}<div class="pb" ${dots.length ? `tabindex="0" role="slider" aria-label="${esc(c.x.name)}" aria-valuemin="0" aria-valuemax="${dots.length - 1}" aria-valuenow="${Math.max(i, 0)}" aria-valuetext="${word}"` : ''}>${draw(c, el.clientWidth || 900, 190 - 35, dots, on)}</div>` : head); if (!c) now = { stops: dots };
}
// The cursor goes to the nearest place that has a picture
const step = (d) => { const L = now?.stops || [], i = L.findIndex((q) => q.i === S.M?.frame), n = L[Math.max(0, Math.min(L.length - 1, i + d))]; if (n) act.setFrame(n.i); };
{
  const el = $('#plot'); let held = false; const to = (e) => { const p = el.querySelector('.pb'); if (!p || !now?.x || !now.stops.length) return; const x = e.clientX - p.getBoundingClientRect().left; let b = null, d = Infinity; for (const q of now.stops) { const g = Math.abs(now.x(q.x * now.kx) - x); if (g < d) { d = g; b = q; } } if (b && b.i !== S.M?.frame) act.setFrame(b.i); };
  el.addEventListener('pointerdown', (e) => { if (!e.target.closest('.pb')) return; held = true; el.setPointerCapture(e.pointerId); to(e); }); el.addEventListener('pointermove', (e) => { if (held) to(e); }); for (const n of ['pointerup', 'pointercancel']) el.addEventListener(n, () => { held = false; });
  el.addEventListener('input', (e) => { if (e.target.id === 'frames') { const q = now?.stops[+e.target.value]; if (q) act.setFrame(q.i); } });
  el.addEventListener('keydown', (e) => { if (!e.target.closest('.pb')) return; const d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, Home: -1e9, End: 1e9 }[e.key]; if (d) { e.preventDefault(); e.stopPropagation(); step(d); } });
}
