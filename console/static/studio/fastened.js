// "Check the bolts" and "Check the weld": where the bolts and the weld are is read from the held face, so the card opens with places and sizes to check instead of empty fields. The rules of the two blocks are fasten.js and joints.py.
import { S, act, emit } from './store.js';
import { setup, facesOf, faceOf, faceName, bodyOfRegion, mainBody, box } from './view/pick.js';
import { arrows, base, edit } from './setup.js'; import { items } from './items.js';
import { wholeRound } from './zones.js';
import { say } from './units.js';
import { boltSizeFor } from '../fea-model.js';
import * as B from './fasten.js';

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b), kept = new WeakMap();
// what is read from the faces is kept until the shape changes
function once(key, f) { let c = kept.get(S.M); if (c?.rev !== S.M.rev) kept.set(S.M, c = { rev: S.M.rev, at: {} }); return key in c.at ? c.at[key] : (c.at[key] = f()); }
const facesAt = (b) => { const F = b && S.M ? facesOf(b.region) : []; return F.length ? { F, body: bodyOfRegion(b.region) } : null; };
function trisOf({ F, body }) { const m = S.M.bodies.find((x) => x.id === body), on = new Set(F), P = (i) => [m.pos[3 * i], m.pos[3 * i + 1], m.pos[3 * i + 2]], T = []; m.faceOf.forEach((f, t) => { if (on.has(f)) T.push([0, 1, 2].map((q) => P(m.index[3 * t + q]))); }); return T; }
export const sides = (it) => { const h = facesAt(B.supportOf(setup() || {}, it)); return h ? once(`s:${h.body}:${h.F}`, () => B.sidesOf(trisOf(h))) : []; };

// Where the bolts of a support are: { at, size, axis?, way?, from }. way: from the part into what it is bolted to, where the face tells it. from: 'bores' the held holes, 'holes' those in the held face, 'corners' a guess on a face without holes, 'middle' one bolt in the middle of what is held
const boltsOf = (b) => { const h = facesAt(b); return h && once(`b:${h.body}:${h.F}`, () => find(h)); };
const p3 = (R, h) => { const p = [0, 0, 0], [u, w] = [0, 1, 2].filter((i) => i !== R.a); p[R.a] = h; p[u] = R.c[0]; p[w] = R.c[1]; return p.map((x) => +x.toFixed(3) + 0); }, uniq = (L) => [...new Map(L.filter(Boolean).map((R) => [String(R.faces), R])).values()], bore = (id, body) => { const R = wholeRound(id, body); return R?.hole && R.shut ? R : null; };
// the round holes that open into a flat face
function openInto({ F, body }) {
  const f = faceOf(F, body), m = S.M.bodies.find((x) => x.id === body), a = f.dir.findIndex((x) => Math.abs(x) > 0.999), h = f.mid[a], tol = 1e-3 * Math.hypot(...box().size);
  return a < 0 ? [] : uniq([...new Set(m.faceOf)].filter((id) => !F.includes(id)).map((id) => bore(id, body))).filter((R) => R.a === a && (Math.abs(R.lo - h) < tol || Math.abs(R.hi - h) < tol) && p3(R, h).every((x, i) => i === a || (x > f.box.lo[i] && x < f.box.hi[i])));
}
// The flat face a hole comes out of, on the side `way` of its axis, as a click on the edge of the hole there: { body, face, at }
function mouth(Q, body, way) {
  const a = Q.a, h = way > 0 ? Q.hi : Q.lo, tol = 1e-3 * Math.hypot(...box().size), b = S.M.bodies.find((x) => x.id === body);
  const face = [...new Set(b.faceOf)].find((id) => { const g = faceOf([id], body); return g?.flat && g.dir?.[a] * way > 0.999 && Math.abs(g.mid[a] - h) < tol && openInto({ F: [id], body }).some((q) => same(q.faces, Q.faces)); }); if (face == null) return null;
  const at = p3(Q, h); at[a === 0 ? 1 : 0] += Q.r; return { body, face, at };
}
// a flat face picked with the wall of one of its holes: { flat, R }, else null
const ringOf = ({ F, body }) => { const L = F.length > 1 ? F.filter((id) => faceOf([id], body)?.flat) : []; if (L.length !== 1) return null; const R = openInto({ F: L, body }).find((x) => F.every((id) => id === L[0] || x.faces.includes(id))); return R ? { flat: L[0], R } : null; };
// Where a bolt of the model runs, [under its head, at its nut or thread]: through the hole that the faces picked for its two ends share, as the engine seats it (engine.py bolt_seats), not between the middles of two plates. Null: no such hole, or several
export function boltLine({ it, faces, body, faces2, body2 }) {
  const d = it.d_mm || 0, near = [it.head, it.thread].map((r) => { for (let i = 0; i < 8 && typeof r === 'string'; i++) r = setup()?.regions?.[r]; return r?.and?.find((x) => x?.cylinder?.inside)?.cylinder.center; }).find(Boolean); if (!S.M || !faces?.length || !faces2?.length) return null;
  return once(`l:${body}:${faces}:${body2}:${faces2}:${d}:${near}`, () => {
    const E = [{ F: faces, body }, { F: faces2, body: body2 }].map((e) => { const r = ringOf(e); if (r) return [{ R: r.R, p: p3(r.R, faceOf([r.flat], e.body).mid[r.R.a]) }]; const f = faceOf(e.F, e.body); return !f ? [] : f.flat ? openInto(e).map((R) => ({ R, p: p3(R, f.mid[R.a]) })) : uniq(e.F.map((id) => bore(id, e.body))).map((R) => ({ R, p: p3(R, (R.lo + R.hi) / 2) })); });
    const fits = ({ R }) => R.r > 0.35 * d && R.r < d, off = (A, c) => Math.hypot(A.R.c[0] - c[0], A.R.c[1] - c[1]), two = E[0].filter(fits).flatMap((A) => E[1].filter((B) => fits(B) && A.R.a === B.R.a && off(A, B.R.c) < 0.25 * d).map((B) => [A, B])), here = near ? two.filter(([A]) => off(A, near.filter((_, i) => i !== A.R.a)) < A.R.r) : two;
    return here.length === 1 ? here[0].map((x) => x.p) : null;
  });
}
function find({ F, body }) {
  const f = faceOf(F, body), own = body === mainBody();
  // the bolts of one group are equal: of holes of several sizes the most numerous are taken, of as many the larger
  const group = (L) => { const by = {}; for (const R of L) (by[R.r.toFixed(1)] ??= []).push(R); return Object.values(by).sort((x, y) => y.length - x.length || y[0].r - x[0].r)[0]; }, out = (L, at, from, axis) => ({ at, size: boltSizeFor(2 * L[0].r) || 'M8', from, way: axis || f.dir, ...(axis ? { axis } : {}) });
  const bores = own ? uniq(F.map((id) => bore(id, body))) : []; if (bores.length) { const L = group(bores), a = L[0].a, mid = (box().lo[a] + box().hi[a]) / 2, all = L.filter((R) => R.a === a), up = all.reduce((s, R) => s + (R.lo + R.hi) / 2 - mid, 0) > 1e-6; return out(all, all.map((R) => p3(R, up ? R.hi : R.lo)), 'bores', [0, 1, 2].map((i) => (i === a ? (up ? 1 : -1) : 0))); }
  if (f.flat && own) { const L = openInto({ F, body }); if (L.length) { const G = group(L); return out(G, G.map((R) => p3(R, f.mid[R.a])), 'holes'); } }
  if (f.flat) return { at: B.fourOn(trisOf({ F, body }).flat(), f.dir), size: 'M8', from: 'corners', way: f.dir };
  return { at: [f.mid.map((x) => +x.toFixed(3))], size: 'M8', from: 'middle', axis: [0, 0, -1] };
}
// what the card says about the places, and whether the face would give others than those that are written down
const allOf = (s, it) => { const L = B.supportsOf(s, it).map(boltsOf); return L.length && L.every(Boolean) ? { at: L.flatMap((p) => p.at).filter((q, i, A) => A.findIndex((x) => same(x, q)) === i), axis: L.find((p) => p.axis)?.axis, from: ['middle', 'corners'].find((k) => L.some((p) => p.from === k)) || L[0].from, many: L.length > 1 } : null; };
const FROM = { corners: 'No holes here: four bolts assumed near the corners. Their places are under More.', middle: 'One bolt assumed in the middle. Type where the bolts are and their direction.' };
export function fromFace(id) {
  const s = setup(), it = B.fastenItem(s, id), weld = id.startsWith('welds'); if (!it?.support || !S.M || !(weld ? it.lines && !Array.isArray(it.support) : it.at)) return {}; if (weld) { const L = sides(it); return { moved: L.length > 0 && !L.some((q) => B.welded(it.lines, q.line)) }; }
  const p = allOf(s, it), now = !!p && p.at.length === it.at.length && p.at.every((q) => it.at.some((x) => same(x, q))); return p ? { word: !now ? '' : p.many && FROM[p.from] ? 'Some bolt places are assumed. Type where they are.' : FROM[p.from], moved: !now && ['bores', 'holes'].includes(p.from) } : {};
}
const rimOf = (L) => { const on = L.filter((q) => q.on); return (on.length ? on : L).map((q) => q.line); };   // welded all around the outside

function open(kind, id) {
  const has = B.checksOf(setup(), id, kind)[0]; arrows(); S.pop = null; if (has) { S.sel = has.id; return emit(); }
  const s = base(), b = id.startsWith('bc/') ? s.bcs[+id.slice(3)] : null, r = B.insertFasten(s, kind, id, kind === 'weld' ? { lines: rimOf(facesAt(b) ? B.sidesOf(trisOf(facesAt(b))) : []) } : (b && boltsOf(b)) || { at: [[0, 0, 0]] }); S.focusField = kind === 'weld' ? 'leg_mm' : 'size'; edit(r.setup, r.nodeId); const n = B.fastenItem(r.setup, r.nodeId); if (n?.contact && n.friction) act.say(`Friction ${n.friction} is taken from the contact “${n.contact}”.`, null, 9000);
}
Object.assign(act, {
  jointCtx: () => ({ sides, named: (i) => items(setup()).find((x) => x.id === `bc/${i}`)?.name, say: (mm) => say(mm, 'len', 1) }),
  holeWords(F, body) { const r = S.M && F.length > 1 && once(`w:${body}:${F}`, () => ringOf({ F, body })); return r ? `${faceName(r.flat)}, hole ${say(2 * r.R.r, 'len', 2)}` : ''; },
  // the hole of a flat face that is nearest to a click, by its edge: { R, only }, only: the face has no other one and its middle lies in it, so nobody has to say which. Null: no hole there
  holeNear({ body, face, at }) {
    const f = at && faceOf([face], body); if (!f?.flat || !f.dir) return null; const L = once(`o:${body}:${face}`, () => openInto({ F: [face], body })), off = (R, p) => Math.hypot(...[0, 1, 2].filter((i) => i !== R.a).map((i, k) => p[i] - R.c[k])); if (!L.length) return null;
    const R = L.reduce((x, y) => (off(y, at) - y.r < off(x, at) - x.r ? y : x)); return { R, only: L.length < 2 && off(R, f.mid) < 0.1 * R.r, one: L.length < 2 };
  },
  // The nut end of a bolt, from a click under its head: the clicked hole is followed along its axis, from part to part, to the flat face it comes out of: a click there, { body, face, at }, and size, the bolt this hole is for.
  // No face: the last hole ends inside its part or is too narrow for the bolt, so it has a thread and no nut
  nutOf(hit) {
    const N = act.holeNear(hit); if (!N) return null; const { R } = N, a = R.a, size = boltSizeFor(2 * R.r), d = size && +size.slice(1) > 1.5 * R.r ? +size.slice(1) : 1.8 * R.r, out = { size: d === 1.8 * R.r ? null : size, d }, f = faceOf([hit.face], hit.body), way = -Math.sign(f.dir[a]), tol = 1e-3 * Math.hypot(...box().size), end = (Q) => (way > 0 ? Q.hi : Q.lo), start = (Q) => (way > 0 ? Q.lo : Q.hi);
    const all = once(`n:${a}:${R.c}:${R.r}`, () => S.M.bodies.flatMap((b) => uniq([...new Set(b.faceOf)].filter((id) => { const g = faceOf([id], b.id); return g && !g.flat && [0, 1, 2].filter((i) => i !== a).every((i, k) => R.c[k] > g.box.lo[i] - 0.25 * d && R.c[k] < g.box.hi[i] + 0.25 * d); }).map((id) => bore(id, b.id))).filter((Q) => Q.a === a && Q.r < 0.75 * d && Math.hypot(Q.c[0] - R.c[0], Q.c[1] - R.c[1]) < 0.25 * d).map((Q) => ({ Q, body: b.id }))));
    let last = { Q: R, body: hit.body }; for (let next; (next = all.filter(({ Q }) => way * (end(Q) - end(last.Q)) > tol && way * (start(Q) - end(last.Q)) < 0.5 * d).sort((x, y) => way * (start(x.Q) - start(y.Q)))[0]);) last = next;   // a gap of half a bolt is still the same joint
    const { Q, body } = last; if (2 * Q.r < 0.98 * d) return out;
    return { ...out, ...mouth(Q, body, way) };
  },
  // The head of a bolt sits on the flat face around its hole, so a click on the wall of the hole means the end of it that points away from the other parts. Null: not a hole, or both ends lead to another part
  headSeat(hit) {
    if (S.M.bodies.length < 2 || faceOf([hit.face], hit.body)?.flat) return null; const Q = bore(hit.face, hit.body); if (!Q) return null;
    const L = [1, -1].map((way) => mouth(Q, hit.body, way)).filter((m) => { const N = m && act.nutOf(m); return N?.face != null && N.body !== hit.body; }); return L.length === 1 ? L[0] : null;
  },
  checkBolts(id) { open('bolt', id); },
  checkWeld(id) { open('weld', id); },
  boltsAt(i, on) { const s = B.boltsAt(base(), S.sel, +i, on, boltsOf); if (!s) { act.say('The bolts of that support go another way, so they need a group of their own: open the support and choose Check the bolts.', null, 9000); return emit(); } edit(s, S.sel); },
  weldSide(i, on) { const s = base(), it = B.fastenItem(s, S.sel), l = it && sides(it)[+i]?.line; if (!l) return; it.lines = B.weldAlong(it.lines, l, on); edit(s, S.sel); },
  fromFace(id) { const s = base(), it = B.fastenItem(s, id), p = id.startsWith('welds') ? null : allOf(s, it); if (!p) it.lines = rimOf(sides(it)); else { it.at = p.at; if (p.axis) it.axis = p.axis; else delete it.axis; } edit(s, id); },
});
