// The part of a face a support or a load sits on: the whole face, a circle or, on a flat face, a box. The choice on its card, the numbers, and the click that says where the middle is.
import { S, act, emit, onChange, lostFaces } from '../store.js';
import { setup, areaOf, facesOf, movedOf, trisOf, faceOf, bodyOfRegion, sidesOf, mainBody, numbered } from '../view/pick.js';
import { base, edit, save, uses } from '../setup.js';
import { items } from '../items.js';
import { unit, typed, show } from '../units.js';
import { line } from './card.js';
import { esc } from './dom.js';
import * as M from '../model.js';
import * as A from '../area.js'; import { boltSizeFor } from '../../fea-model.js'; import { placesOf, holeAt, around, snapAt, pressesOf } from '../places.js';

const others = (n) => [0, 1, 2].filter((i) => i !== n), XYZ = 'XYZ', num9 = (x) => String(+x.toPrecision(9));
// what counts by the area of its elements, or needs a round face: these take whole faces
const WHOLE = new Set(['flux', 'film', 'depth', 'bearing', 'cylindrical']), on = (a) => a.body || mainBody(), depthOf = (a) => A.onFace(trisOf(a.face, on(a)), a.n, a.at, a.deep ? a.z : null) ?? faceOf([a.face], on(a))?.mid[a.n] ?? 0;
export function middleOf(a) { const p = [0, 0, 0], [u, v] = others(a.n); p[a.n] = depthOf(a); p[u] = a.at[0]; p[v] = a.at[1]; return p; }
// What was worked out about a face, until the shape changes
const kept = new WeakMap(), once = (k, f) => { let c = kept.get(S.M); if (!c || c.rev !== S.M.rev) kept.set(S.M, c = { rev: S.M.rev, at: {} }); return k in c.at ? c.at[k] : (c.at[k] = f()); };
const tris = (face, B) => once(`t:${B}:${face}`, () => trisOf(face, B));
const placesAt = (face, B, n) => once(`p:${B}:${face}:${n}`, () => { const T = tris(face, B), P = placesOf(T, n); const flat = faceOf([face], B)?.flat; return P && { ...P, at: P.at.filter((q) => (q.r ? flat : A.onFace(T, n, q.at) != null)) }; });   // the middle of an L lies beside it
// The area of the open card for the handles on the model: { a, body, flat, dir, places, h: element size there, point: (two numbers) => the place on the face }
export function pullable() {
  const a = S.M && areaOf(rowOf(S.sel || '')?.region); if (!a) return null; const B = on(a), f = faceOf([a.face], B), T = tris(a.face, B), [u, v] = others(a.n), m = f.mid;
  const point = (q) => { const p = [0, 0, 0]; p[u] = q[0]; p[v] = q[1]; p[a.n] = f.flat ? m[a.n] - (f.dir[u] * (q[0] - m[u]) + f.dir[v] * (q[1] - m[v])) / f.dir[a.n] : A.onFace(T, a.n, q, a.z) ?? once(`z:${JSON.stringify(a)}`, () => depthOf(a)); return p; };
  return { a, body: B, flat: f.flat, dir: f.dir, places: placesAt(a.face, B, a.n), h: A.sizeAt(meshOf(setup()), a.face), point };
}
const rowOf = (id) => { const it = M.getItem(setup() || {}, id); return it?.region ? it : null; };
const middle = (T) => { let best = T[0], most = -1; for (const t of T) { const a = [0, 1, 2].map((i) => t[1][i] - t[0][i]), b = [0, 1, 2].map((i) => t[2][i] - t[0][i]), s = Math.hypot(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]); if (s > most) { most = s; best = t; } } return [0, 1, 2].map((i) => (best[0][i] + best[1][i] + best[2][i]) / 3); };   // a point that lies on a curved face for sure
const shapeOf = (it) => it && (typeof it.region === 'string' ? setup().regions?.[it.region] : it.region);
const foreign = (id) => { const r = shapeOf(rowOf(id)); return !!r && !Array.isArray(r) && !r.or && !numbered(bodyOfRegion(r)) && facesOf(r).length === 1; };   // on a part from a file of its own, whose faces have no numbers
function oneFace(id) {   // the one face that this row sits on, { face, body: another solid than the part, or undefined }, or null
  const it = rowOf(id), r = shapeOf(it), a = areaOf(it?.region); if (a) return { face: a.face, body: a.body }; if (!r || Array.isArray(r) || Object.keys(r).some((k) => k !== 'faces' && k !== 'body') || r.faces?.length !== 1) return null; const body = bodyOfRegion(r); return numbered(body) && faceOf(r.faces, body) ? { face: r.faces[0], body: body === mainBody() ? undefined : body } : null;
}
export function areaRows(id) {
  const row = items(setup()).find((x) => x.id === id), it = ['supports', 'loads'].includes(row?.group) && 'region' in row.it ? row.it : null; if (!it || it.region === 'ALL') return ''; const a = areaOf(row.region), at = oneFace(id); if (!a && (WHOLE.has(row.kind) || it.stiffness_N_per_mm3 != null)) return '';
  if (!at) { const A2 = sidesOf(it.region).map((o) => o.faces.length ? faceOf(o.faces, o.body)?.area || 0 : 0), f = { area: A2.reduce((a, b) => a + b, 0) }; return line('Area', 'How large the faces are together', `<span class="mono">${f?.area ? `${show(f.area, 'area', f.area < 100 ? 1 : 0)} ${unit('area')[0]}` : '–'}</span>`) + (foreign(id) ? '<p class="mut">A circle or a box needs a part from the same CAD file as the first one.</p>' : ''); }   // the row stays while faces are picked, so Apply does not move
  const f = faceOf([at.face], on(at)), p = f.flat ? A.planeOf(f.dir) : { n: a?.n ?? 2, square: false }, [u, k] = unit('len'), [i, j] = others(p.n).map((x) => XYZ[x]), word = a?.kind === 'box' ? 'box' : 'circle', aim = S.aim === id;
  const field = (key, q, value, label) => `<input class="mono" id="c-${key}-${q}" value="${esc(num9(value * k))}" inputmode="decimal" data-change="${key}:${q}" aria-label="${label}, ${u}" autocomplete="off">`;
  return line('Area', 'Which part of the face it sits on', `<select id="c-area" data-change="areaKind" aria-label="Area">${[['face', 'Whole face'], ['circle', 'Circle'], ...(p.square ? [['box', 'Box']] : [])].map(([v, t]) => `<option value="${v}" ${(a?.kind || 'face') === v ? 'selected' : ''}>${t}</option>`).join('')}</select>`)
    + (a ? line(`Middle ${i}, ${j}`, `The middle of the ${word} on the face, ${u}`, `<span class="xyz two">${field('areaAt', 0, a.at[0], `Middle ${i}`)}${field('areaAt', 1, a.at[1], `Middle ${j}`)}<i>${u}</i></span>`) + centre(a, aim, u)
      + (a.kind === 'circle' ? line('Diameter', 'How wide the circle is', `<span class="inp">${field('areaSize', 0, a.size[0], 'Diameter')}<i>${u}</i></span>`) : line(`Size ${i}, ${j}`, `The two sides of the box, ${u}`, `<span class="xyz two">${field('areaSize', 0, a.size[0], `Size ${i}`)}${field('areaSize', 1, a.size[1], `Size ${j}`)}<i>${u}</i></span>`))
      + sizeAs(a) + covers(row, a, f) + wrong(a)
      + (aim ? `<p class="mut">Click Face ${a.face}. Holes and the middle snap.</p>` : '') : covers(row, null, f))
    + (!f.flat ? (a ? `<p class="mut">The circle is round seen along ${XYZ[p.n]}. A box needs a flat face.</p>` : '') : p.square ? '' : `<p class="mut">This face is slanted. A box only fits a face that is square to X, Y or Z${a ? `, and the circle is round seen along ${XYZ[p.n]}` : ''}.</p>`)
    + (a && row.group === 'supports' && setup().shell && !it.coupling ? `<p class="mut">On a thin sheet a ${word} holds the place but not the turning, so a narrow one acts like a hinge.${S.b?.props?.solids === 0 ? '' : ' To clamp the sheet, hold one of its cut edges.'}</p>` : '');
}
// Where the middle goes in one step: the middle of the face, a hole, or a click on the model
function centre(a, aim, u) {
  const P = placesAt(a.face, on(a), a.n)?.at.slice(0, 40) || [], k = unit('len')[1], name = (q) => (q.r ? `Hole Ø ${show(2 * q.r, 'len')}` : 'Middle of the face'), is = P.findIndex((q) => Math.hypot(q.at[0] - a.at[0], q.at[1] - a.at[1]) < 2e-3);
  const rest = freeHoles(a);
  const opt = P.map((q, i) => `<option value="${i}" ${i === is ? 'selected' : ''}>${name(q)}${q.r && P.filter((x) => name(x) === name(q)).length > 1 ? ` at ${+(q.at[0] * k).toPrecision(4)}, ${+(q.at[1] * k).toPrecision(4)}` : ''}</option>`).join('');
  return line('Centre on', 'Puts the middle on a place of the face', `<span class="ctr">${P.length ? `<select id="c-centre" data-change="areaCentre" aria-label="Centre on">${is < 0 ? '<option value="" selected>Own point</option>' : ''}${opt}</select>` : ''}<button type="button" class="btn ${aim ? 'on' : ''}" data-do="areaAim" aria-pressed="${aim}" title="Click the middle on the model">Pick point</button></span>`)
    + (rest.length ? line('Same holes', 'One more row on each, with the same settings', `<button type="button" class="btn" data-do="areaCopies">Copy to ${rest.length} more Ø ${show(2 * rest[0].r, 'len')}</button>`) : '');
}
// Around a bolt hole the circle is as wide as the head or the washer
function sizeAs(a) {
  const q = a.kind === 'circle' && holeAt(placesAt(a.face, on(a), a.n), a.at), L = q ? pressesOf(boltSizeFor(2 * q.r), q.r) : []; if (!L.length) return ''; const is = L.find((x) => Math.abs(x.d - a.size[0]) < 1e-3);
  return line('Size of', 'What presses around the hole', `<select id="c-as" data-change="areaAs" aria-label="Size of">${is ? '' : '<option value="" selected>Own size</option>'}${L.map((x) => `<option value="${x.d}" ${x === is ? 'selected' : ''}>${x.name} Ø ${show(x.d, 'len')}</option>`).join('')}</select>`);
}
let last = {}; const under = (a, f) => { const T = tris(a.face, on(a)), k = JSON.stringify(a); if (last.T !== T || last.k !== k) last = { T, k, mm2: A.covered(a, T, f.dir[a.n]) }; return last.mm2; };
// How much of the face it really covers, and what a pressure on it comes to
function covers(row, a, f) {
  if (!f.flat || (!a && row.kind !== 'pressure')) return ''; const mm2 = !a ? f.area : under(a, f), p = row.kind === 'pressure' ? Math.abs(row.it.p_MPa || 0) : 0; if (!(mm2 > 0)) return '';
  return line('Covers', 'The part of the face under it, without holes and what hangs over', `<span class="mono">${show(mm2, 'area', mm2 < 100 ? 1 : 0)} ${unit('area')[0]}${p ? ` = ${show(p * mm2, 'force')} ${unit('force')[0]}` : ''}</span>`);
}
// What is wrong with the area is said while it is made, not at Apply; the mesh it needs is one click
function wrong(a) {
  const T = tris(a.face, on(a)), h = A.sizeAt(meshOf(setup()), a.face), why = A.wrongArea(a, T, h); if (!why) return ''; const f = a.body ? null : A.finerFor(a, T, h), mm = (x) => `${show(x, 'len')} ${unit('len')[0]}`;
  return f ? line('Mesh', why, `<button type="button" class="btn" data-do="areaFiner:${f}">Finer here: ${mm(f)}</button>`) + `<p class="no">Too small for elements of ${mm(h)}.</p>` : S.problems.includes(why) ? '' : `<p class="no">${esc(why)}</p>`;
}
// The row's own list, and the holes of the same size on its face that no row of this list lies around yet
const listOf = (s, id) => { const it = M.getItem(s, id); return [s.bcs, s.loads, ...(s.steps || []).flatMap((x) => [x.bcs, x.loads])].find((L) => L?.includes(it)); };
function freeHoles(a, s = setup()) {
  const P = placesAt(a.face, on(a), a.n), own = holeAt(P, a.at), L = own && listOf(s, S.sel); if (!L) return []; const taken = L.map((x) => areaOf(x.region, s)).filter((b) => b && b.face === a.face && on(b) === on(a));
  return P.at.filter((q) => q !== own && q.r && Math.abs(q.r - own.r) < 1e-3 * own.r + 1e-4 && !taken.some((b) => Math.hypot(b.at[0] - q.at[0], b.at[1] - q.at[1]) < 2e-3));
}
function write(region) { const id = S.sel, s = base(), it = M.getItem(s, id); if (!it) return; const n = it.region; if (typeof n === 'string' && s.regions?.[n] && uses(s, n) < 2) s.regions[n] = region; else it.region = region; edit(s, id); }
const turned = (r) => ({ ...r, and: [...r.and].reverse() });   // the same area, written anew: it lies where its numbers say on the shape of now
const bent = (a) => { const d = A.layerOf(trisOf(a.face, on(a)), a.n, a.at, a.size[0] / 2, a.z), z = d.z ?? a.z; return { ...a, z, deep: d.deep || (z > a.deep?.[0] && z < a.deep[1] ? a.deep : [z - 0.001, z + 0.001]) }; };   // its layer of a curved face, new for every place and size; where there is none, areaWrong says why
const set = (b, on = false) => { const o = now(); if (on && past.length) past.at(-1).draft = null; else if (o) past.push({ id: S.sel, was: o, draft: null }); const a = b.deep ? bent(b) : b, r = A.makeArea(a, a.deep ? a.z : depthOf(a)); write(movedOf(r) ? turned(r) : r); if (past.length) past.at(-1).draft ??= S.draft; }, now = () => areaOf(rowOf(S.sel || '')?.region), refuse = (t) => { S.problems = [t]; emit(); }, meshOf = (s) => M.toEngine(s).mesh;
// Ctrl+Z before Apply takes the last pull or typed number of the area back, one at a time, while nothing else was changed since
let past = []; const back = act.undo; act.undo = () => {
  const p = past.pop(); if (S.drag || !p || !S.draft || p.id !== S.sel || p.draft !== S.draft) { past = []; return back(); }
  const keep = past; past = []; set(p.was); past = keep; if (past.length) past.at(-1).draft = S.draft;
};
let next = null;   // the circle or box asked for in the search, until its row has a face
Object.assign(act, {
  areaStart(kind) { S.pop = null; if (oneFace(S.sel || '') && areaRows(S.sel).includes(`value="${kind}"`)) return act.areaKind(kind); const f = S.face; next = kind; if (f) act.put('force'); else act.insert('force'); emit(); },
  areaKind(kind) {
    const id = S.sel, w = oneFace(id), a = now(); if (!w) return; const { face, body } = w, B = on(w), more = body ? { body } : {}; if (kind === 'face') { S.aim = null; return write({ faces: [face], ...more }); } S.aim = id; if (!document.querySelector('#c-area')?.matches(':focus-visible')) S.focusField = 'areaSize'; if (S.picking?.live) S.picking = null; const f = faceOf([face], B), T = trisOf(face, B), mine = S.hit?.face === face && S.hit.body === B;
    if (!f.flat) { const p = mine ? S.hit.at : middle(T), n = A.planeOf(A.lookAt(T, p)).n; let b = { ...A.firstArea('circle', face, n, others(n).map((i) => p[i]), f.box, A.sizeAt(meshOf(base()), face)), z: p[n], deep: [], ...more }; for (let i = 0; i < 6 && A.layerOf(T, n, b.at, b.size[0] / 2, b.z).why === 'steep'; i++) b = { ...b, size: [+(b.size[0] / 1.5).toPrecision(2)] }; return set(b); }   // the first one goes on the side that was clicked, as wide as that side allows
    const n = A.planeOf(f.dir).n, o = others(n), hit = mine ? S.hit.at : f.mid;
    const P = placesAt(face, B, n), h = A.sizeAt(meshOf(base()), face), wide = Math.min(...o.map((i) => f.box.hi[i] - f.box.lo[i])); let at = a ? a.at : o.map((i) => hit[i]); if (!a && P) { const s = snapAt({ size: [0] }, at, P, 0.04 * wide, 0.001); if (s.on === 'hole' || s.on === 'middle') at = s.at; } if (A.onFace(T, n, at) == null && !holeAt(P, at)) { const t = T[0]; at = o.map((i) => (t[0][i] + t[1][i] + t[2][i]) / 3); }   // the middle of a ring is a hole
    const b = { ...A.firstArea(kind, face, n, at, f.box, A.sizeAt(meshOf(base()), face)), ...more }; set(a ? { ...b, at: a.at, size: kind === 'box' ? [a.size[0], a.size[0]] : [Math.min(...a.size)] } : around(b, P, h));
  },
  areaAt(k, value) { const a = now(), { v, why } = typed(value); if (!a) return; if (why || v == null) return refuse(why || 'Type a number.'); set({ ...a, at: a.at.map((x, i) => (i === +k ? v / unit('len')[1] : x)) }); },
  areaSize(k, value) { const a = now(), { v, why } = typed(value); if (!a) return; if (why || !(v > 0)) return refuse(why || 'Type a size above 0.'); set({ ...a, size: a.size.map((x, i) => (i === +k ? v / unit('len')[1] : x)) }); },
  areaAs(d) { const a = now(); if (a && +d > 0) set({ ...a, size: [+d] }); },
  areaKeep() {   // the shape changed and nobody can tell where the area belongs: it stays where it is
    const t = JSON.stringify(lostFaces()[0]?.area), walk = (x) => (!x || typeof x !== 'object' ? x : JSON.stringify(x) === t ? turned(x) : Array.isArray(x) ? x.map(walk) : Object.fromEntries(Object.entries(x).map(([k, v]) => [k, walk(v)]))); return t && save(walk(base()), { said: 'It stays where it was.' });
  },
  areaCentre(i) { const a = now(), P = a && placesAt(a.face, on(a), a.n), q = P?.at[+i]; if (i === '' || !q) return; S.aim = null; set(around({ ...a, at: [...q.at] }, P, A.sizeAt(meshOf(base()), a.face))); },
  areaCopies() {
    const id = S.sel, a = now(), s = base(), L = a && listOf(s, id), it = L && M.getItem(s, id); if (!it) return; const Q = freeHoles(a, s), names = new Set(L.map((x) => x.name)), next = (n) => { let i = 2; while (names.has(`${n} ${i}`)) i++; names.add(`${n} ${i}`); return `${n} ${i}`; };
    for (const q of Q) L.push({ ...structuredClone(it), region: A.makeArea({ ...a, at: [...q.at] }, depthOf({ ...a, at: q.at })), ...(it.name ? { name: next(it.name) } : {}) }); edit(s, id);
  },
  areaFiner(f) { const a = now(), s = base(); if (!a) return; const L = ((s.mesh ??= {}).local ??= []), own = L.find((l) => l.faces?.length === 1 && l.faces[0] === a.face && Object.keys(l).every((k) => k === 'faces' || k === 'size_mm')); if (own) own.size_mm = +f; else L.push({ faces: [a.face], size_mm: +f }); edit(s, S.sel); },
  areaPull(b, on) { if (S.picking?.live) S.picking = null; set(b, on); },
  areaAgain(id) { S.sel = S.aim = id; emit(); },
  areaAim() { S.aim = S.aim === S.sel ? null : S.sel; if (S.picking?.live) S.picking = null; emit(); },
  placeArea(hit, e) {   // a click on the model while the middle is asked for; false: the click means something else
    const a = S.aim && S.aim === S.sel && now(); if (!a) return false; const near = act.areaNear?.(e, hit); if (near) { S.focusField = 'areaSize'; set(around({ ...a, at: [...near] }, placesAt(a.face, on(a), a.n), A.sizeAt(meshOf(base()), a.face))); return true; } if (hit?.face !== a.face || hit.body !== on(a)) { act.say(`Click on Face ${a.face}. For another face, choose it under Faces first.`); return true; }
    S.focusField = 'areaSize'; const n = a.deep ? A.planeOf(A.lookAt(trisOf(a.face, on(a)), hit.at)).n : a.n; set({ ...a, n, at: others(n).map((i) => +hit.at[i].toFixed(3)), ...(a.deep ? { z: hit.at[n] } : {}) }); return true;
  },
  areaMiddle(region) { const a = areaOf(region); return a && middleOf(a); },
  areaWrong(s, id) { const a = areaOf(M.getItem(s, id)?.region, s); return a ? A.wrongArea(a, trisOf(a.face, on(a)), A.sizeAt(meshOf(s), a.face)) : ''; },
});
onChange(() => {
  if (S.aim && S.aim !== S.sel) S.aim = null;
  if (next && !S.picking && !S.draft) next = null; else if (next && S.sel && oneFace(S.sel)) { const k = next; next = null; queueMicrotask(() => { if (areaRows(S.sel || '').includes(`value="${k}"`)) act.areaKind(k); else act.say('A box needs a face square to X, Y or Z.'); }); }
});
