// The colours of a scale from 0 to 1: one place for the model and for the key beside it.
export const SF = ['#B3301E', '#E06A24', '#F2A54A', '#A9CC8C', '#C6DDB0'], BANDS = 10, NEED = 0.9;   // NEED: where the needed safety factor stands on the scale that greys what has it; the last band of ten is the grey
const MOVE = ['#33415C', '#2F6690', '#3A8FB7', '#5DC1CF', '#8FE3DC'];   // how far something moves: shades of one grey-blue, so that nobody takes it for stress
const LOW = ['#B3301E', '#F08C32'], HIGH = ['#8CBF7A', '#A9CC8C', '#C6DDB0'];   // the needed factor is an edge: reds and oranges below it, greens from it on. Every colour is lighter than the one before, so that the order also shows in grey
export const OVER = '#D61FC4';   // above the limit of a stress: magenta, flat, because the scale itself ends in red; a dark line where it begins (viewer.js)
export const under = (need) => Math.min(BANDS - 1, Math.max(2, Math.ceil(need - 1e-9)));   // how many of the ten bands lie below the needed factor, so that the scale ends near 10 and a factor stored as 10 has the last colour or the one before
const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
export function colourAt(st, t, { band, weak, grey, below, limit }) {   // [r, g, b]. st: the colours from low to high. band: ten steps, `below` of them under the needed factor. weak: only what is below the needed factor has a colour, and none of them is green
  if (limit && t >= 1) return rgb(OVER);
  if (below && !band) { const k = below / BANDS, low = t < k; st = low ? LOW : HIGH; t = low ? t / k : (t - k) / (1 - k); }
  else if (below) { const i = Math.min(BANDS - 1, Math.floor(t * BANDS + 1e-6)), low = i < below; st = low ? LOW : HIGH; t = low ? i / (below - 1) : (i - below) / Math.max(1, BANDS - 1 - below); }
  else if (weak) { if (t >= NEED) return grey; st = SF.slice(0, 3); t /= NEED; } if (band && !below) { const n = weak ? BANDS - 1 : BANDS; t = Math.min(n - 1, Math.floor(t * n + 1e-6)) / (n - 1); }
  const x = t * (st.length - 1), k = Math.min(st.length - 2, Math.floor(x)), a = rgb(st[k]), b = rgb(st[k + 1]); return a.map((v, i) => v + (b[i] - v) * (x - k));
}
export const greyOf = () => Array(3).fill(document.documentElement.dataset.theme !== 'light' ? 96 : 176);
export const stops = (s = {}) => (s.sf ? SF : s.move ? MOVE : getComputedStyle(document.documentElement).getPropertyValue('--stress-ramp').match(/#[0-9A-Fa-f]{6}/g) || SF);
export const gradient = (s) => { const n = s.band ? BANDS : 40, st = stops(s), o = { ...s, grey: greyOf() }, c = (i) => `rgb(${colourAt(st, (i + 0.5) / n, o).map(Math.round)})`; return `linear-gradient(90deg, ${Array.from({ length: n }, (_, i) => `${c(i)} ${i / n * 100}% ${(i + 1) / n * 100}%`).join(', ')})`; };
