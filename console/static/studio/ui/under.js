// The line at the foot of the view that says which face is under the mouse, the name of the view beside the axes, and the zoom to one face.
import { S, isFrame } from '../store.js';
import { faceOf, faceName, mainBody, numbered, box, view } from '../view/pick.js';
import { holeAt, roundAt } from '../edit.js';
import { say } from '../units.js';
import { probeText } from './results.js';
import { $ } from './dom.js';
import { bodyTitle } from '../../names.js';
const NAMES = { iso: 'Iso', front: 'Front', back: 'Back', left: 'Left', right: 'Right', top: 'Top', bottom: 'Bottom' };
const SIDES = ['top', 'bottom', 'front', 'back', 'left', 'right'];
function end(f) {   // which side of the part a flat face is, by the names of the views; on a long part, which end the face is at
  const side = f.flat && f.dir && SIDES.find((k) => { const d = view(k).dir; return f.dir.reduce((s, x, i) => s + x * d[i], 0) / Math.hypot(...d) > 0.999; }), e = where(f); return [side && `on the ${side} side`, side && e === 'midway along it' ? '' : e].filter(Boolean).join(', ');
}
function where(f) {
  const b = box(), s = b.size, k = s.indexOf(Math.max(...s)), [, second] = [...s].sort((x, y) => y - x); if (!(s[k] > 2.5 * second)) return ''; const t = (f.mid[k] - b.lo[k]) / s[k], X = 'XYZ'[k];
  return t < 0.12 ? `at the −${X} end` : t > 0.88 ? `at the +${X} end` : t > 0.42 && t < 0.58 ? 'midway along it' : '';
}
// A second part has no face numbers: which way the face looks and where it lies tells its faces apart
function lies(f) {
  const k = f.flat && f.dir ? f.dir.findIndex((x) => Math.abs(x) > 0.999) : -1; if (k >= 0) return `facing ${f.dir[k] > 0 ? '+' : '−'}${'XYZ'[k]} at ${say(f.mid[k], 'len', 2)}`;
  return `middle at ${f.mid.map((x, i) => `${'XYZ'[i]} ${say(x, 'len', 2)}`).join(', ')}`;
}
export function faceWords(p, round, item) {
  const f = faceOf([p.face], p.body), own = p.body === mainBody(), no = !own && numbered(p.body), b = S.M.bodies.find((x) => x.id === p.body), v = S.mode === 'results' && S.sees && S.sees !== 'cad' && b?.fields[S.show] ? probeText(p, true) : ''; if (!f) return '';
  const h = own && holeAt(p.face), o = own && !h && roundAt(p.face); return [own ? faceName(p.face) : no ? `${bodyTitle(p.body)}, ${faceName(p.face).toLowerCase()}` : bodyTitle(p.body), item, h ? `diameter ${say(2 * h.R, 'len', 2)}` : o ? `radius ${say(o.R, 'len', 2)}` : round ? `${round.word.toLowerCase()} ${say(round.v, 'len', 2)}` : f.flat ? `flat, ${say(f.area, 'area', f.area < 100 ? 1 : 0)}` : 'curved', own ? end(f) : lies(f), v && v !== '–' ? v : ''].filter(Boolean).join(', ');
}
export function holes() {   // the round holes of the part: full rings whose surface looks at its own axis
  const b = S.M?.bodies.find((x) => x.id === mainBody()), by = new Map((S.b?.faces || []).filter((f) => /cyl/i.test(f.type) && f.radius > 0).map((f) => [f.id, { r: f.radius, at: faceOf([f.id])?.mid, in: 0, n: 0, s: [0, 0, 0] }])); if (!b?.normal || !by.size) return [];
  b.faceOf.forEach((f, t) => { const h = by.get(f); if (h?.at) for (let q = 0; q < 3; q++) { const i = 3 * b.index[3 * t + q]; h.n++; for (let a = 0; a < 3; a++) { h.in += b.normal[i + a] * (h.at[a] - b.pos[i + a]); h.s[a] += b.normal[i + a]; } } });
  return [...by].filter(([, h]) => h.n && h.in > 0 && Math.hypot(...h.s) < 0.15 * h.n).map(([id, h]) => ({ id, d_mm: 2 * h.r, d_txt: say(2 * h.r, 'len', 2).replace(/\.?0+(?= )/, '') }));
}
let was = ''; export function under(t = '') { if (t === was) return; was = t; const e = $('#under'); e.textContent = t; e.hidden = !t; }
export function viewName(viewer) {   // blank between the standard views
  if (!S.M || isFrame() && !S.M.bodies.length) return; const n = Object.keys(NAMES).find((k) => { const d = view(k).dir, l = Math.hypot(...d); return (viewer.v.x * d[0] + viewer.v.y * d[1] + viewer.v.z * d[2]) / l > 0.99995; }), e = $('#vname'), t = n ? NAMES[n] : ''; if (e.textContent !== t) e.textContent = t;
}
export function zoomTo(viewer, f) {   // the face fills about half of the view; the direction of the view stays
  const { lo, hi } = f.box, size = Math.hypot(...hi.map((x, i) => x - lo[i])), i = viewer.inset, free = Math.max(80, Math.min(viewer.W - i.l - i.r, viewer.h - i.t - i.b)) / viewer.h;
  viewer.at.set(...hi.map((x, k) => (x + lo[k]) / 2)); viewer.span = Math.max(viewer.L / 2000, size / free * 0.8); viewer.moved = true; viewer.place();
}
