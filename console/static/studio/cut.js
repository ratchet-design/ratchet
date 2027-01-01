// The cut face of the section: the inside of the result on the plane, filled and coloured as the skin is, and what passes through it. The server cuts the mesh (cut.py); without a volume there the section stays open.
import { S, act, emit, isShaken } from './store.js';
import { set } from './api.js';
import { parse, bodies, setField } from './surface.js';
import { above } from './only.js';
import { box, setup, thinAxis } from './view/pick.js';
import { esc } from './ui/dom.js'; import { say, typed, unit } from './units.js';

const LATE = 250;   // so long the plane waits for its face, that the two move together; a slower answer comes after it
const asker = () => ({ held: null, busy: null, want: null, none: '', key: '' }), onPlane = asker(), onValue = asker(); let again = null;   // held: the face shown; busy: the one asked for; want: the next; none: the result that has no inside. again draws the view
const axis = () => 'xyz'.indexOf(S.cutAxis || 'xyz'[thinAxis()]);
export const cutPlace = () => { const b = box(), a = axis(); return b.lo[a] + (b.hi[a] - b.lo[a]) * S.cut; };
act.cutAt = (t) => { const { v, why } = typed(t, unit('len')[0]), b = box(), a = axis(), at = v / unit('len')[1]; if (why || v == null) act.say(why || 'Type a number.'); else S.cut = Math.max(0, Math.min(1, (at - b.lo[a]) / (b.hi[a] - b.lo[a] || 1))); emit(); };

async function ask(o, q) {
  if (o.busy) { o.want = q; return; } o.busy = { ...q, t: performance.now() }; setTimeout(() => again?.(), LATE + 5);
  const buf = await set(`/cut?${q.key}&at=${q.at}`); o.busy = null;
  if (buf) { const s = parse(buf), n = s.triangles.length / 3, name = s.head.bodies.map((x, i) => (i ? x : 'part')); const M = bodies({ positions: s.positions, triangles: s.triangles, faces: new Int32Array(n), bodyOf: Array.from(s.body, (i) => name[i]) }); for (const f of s.head.fields) setField(M, f, s[f]); o.held = { ...q, M, through: s.head.through }; } else { o.none = q.key; o.held = null; }
  const w = o.want; o.want = null; if (w && w.key !== o.none) ask(o, w); emit();
}
const whose = () => (['live', 'checked'].includes(S.sees) && !S.playing && !S.drag ? S.sees === 'checked' ? S.checked?.version : S.head?.at : null);
// The face to show for this axis and place, or null. It is asked for when it is not there; an older one of the same kind stays until the new one is late
function get(o, on, axis, at, dress) {
  const rev = on && whose(), bent = S.deform ? dress(S.M).find((b) => b.disp)?.amount || 0 : 0, q = rev && { at, key: new URLSearchParams({ level: S.sees, v: rev, axis, field: S.show, frame: S.M.frames?.[S.M.frame]?.id ?? '', bend: bent }).toString() };
  o.key = q ? q.key : ''; if (!q || q.key === o.none) o.held = o.want = null; else if (o.held?.key !== q.key || o.held.at !== at) { if (o.busy?.key !== q.key || o.busy.at !== at) ask(o, q); else o.want = null; }
  return q && o.held?.key === q.key && (o.held.at === at || !(o.busy && performance.now() - o.busy.t > LATE)) ? o.held : null;
}
// Puts the section plane into the view and its face with it. dress: the bodies of a model as the view draws them (main.js)
export function cutFace(viewer, whole, a, at, dress, scale, paint) {
  again = paint; const n = [0, 1, 2].map((i) => +(i === a)), f = get(onPlane, S.section && whole, 'xyz'[a], at, dress); viewer.section(S.section, n, f ? f.at : at, !setup()?.shell);
  viewer.set(f ? dress(f.M).map((b) => { for (let i = 0; i < b.normal.length; i++) b.normal[i] = n[i % 3]; return { ...b, amount: 0 }; }) : [], scale(), f?.M.rev || 0, 2);
}
// The inner side of what lies above a value (only.js): where the inside of the part has just that value
export function aboveFace(viewer, whole, dress, scale) {
  const v = above(), f = get(onValue, v != null && whole, 'v', v, dress); viewer.set(f ? dress(f.M).map((b) => ({ ...b, amount: 0 })) : [], { ...scale(), above: null }, f?.M.rev || 0, 3);
}
// The bar under the plane: what the material above the cut passes to the material below it
export function cutForce() {
  const { held, none, key } = onPlane; if (S.section && key && key === none) return `<div class="float barin sub" id="cutforce"><span>${setup()?.shell ? 'A thin sheet has no inside.' : 'Only the surface is kept. Check again to see inside.'}</span></div>`; const t = held?.through; if (!t || S.M?.mode != null || isShaken() || S.mode === 'loads' || S.mode === 'make') return '';
  const a = +'xyz'.indexOf(new URLSearchParams(held.key).get('axis')), F = t.force, M = t.moment, side = (v) => Math.hypot(...v.filter((_, i) => i !== a)), all = Math.hypot(...F), far = Math.max(Math.hypot(...M), all * Math.sqrt(t.area)), least = t.least || 0, arm = least * Math.sqrt(t.area), bolts = (setup()?.connections || []).some((c) => ['bolt', 'pin'].includes(c.type) && !c.suppressed), L = [[F[a] < 0 ? 'Push' : 'Pull', F[a], 'force', all, least], ['Shear', side(F), 'force', all, least], ['Bending', side(M), 'moment', far, arm], ['Twist', M[a], 'moment', far, arm]].filter(([, v, , of, min]) => Math.abs(v) > Math.max(0.003 * of, min) && of > 0.01);   // what is not there is not named
  return `<div class="float barin sub" id="cutforce" title="${esc('What the part above the cut passes on, from the stress; moments about its middle.')}"><span>Through the cut</span>${L.map(([k, v, u]) => `<span>${k} <b class="mono">${esc(say(Math.abs(v), u))}</b></span>`).join('') || '<span>no force</span>'}${bolts ? '<span>Bolts and pins not counted</span>' : ''}</div>`;
}
