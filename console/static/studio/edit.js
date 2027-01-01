// Direct edits of an uploaded part: a flat face is moved, a round hole gets another diameter, a rounded edge another radius. The server (stepedit.py) makes each one a dimension of the part; a face without one gets a row of the page's own (S.fresh) until its first change is made.
import { S, act, rowOf, digits, isEdit, isFrame, fmtDim, dimUnit, emit, tookWords } from './store.js';
import { faceOf, box, span, home, mainBody } from './view/pick.js';
import { facts, line, btn } from './ui/card.js';
import { show, unit, typed, inUnits } from './units.js';
import { esc, ai } from './ui/dom.js'; import { trisOn } from './surface.js';

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], norm = (a) => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); };
const kept = new WeakMap();   // what is worked out from the model on screen, until it changes
function once(k, f) { const M = S.M; let c = kept.get(M); if (!c || c.rev !== M.rev || c.F !== S.b?.faces) kept.set(M, c = { rev: M.rev, F: S.b?.faces, at: {} }); return k in c.at ? c.at[k] : (c.at[k] = f()); }
const body = () => S.M.bodies.find((b) => b.id === mainBody()), P = (b, i) => [b.pos[3 * i], b.pos[3 * i + 1], b.pos[3 * i + 2]], N = (b, i) => [b.normal[3 * i], b.normal[3 * i + 1], b.normal[3 * i + 2]];
const rowsOf = () => S.b?.faces || [], nice = (x) => { const p = 10 ** Math.floor(Math.log10(x)); return [5, 2, 1].map((m) => m * p).find((v) => v <= x * (1 + 1e-9)); };
const canEdit = () => !!S.b?.can_upload_step && !!S.b.cad_step && !isFrame() && !!S.M && !!S.sees;

// A cylinder face as the model on screen has it: its axis, a point on it, the angles it covers, and whether it is hollow
function tube(id) {
  return once(`tube:${id}`, () => {
    const r = rowsOf().find((f) => f.id === id), b = body(); if (r?.type !== 'Cylinder' || !b) return null; const I = new Set(); for (const t of trisOn(b, [id])) for (let q = 0; q < 3; q++) I.add(b.index[3 * t + q]); const V = [...I]; if (V.length < 4) return null;
    const p0 = [0, 0, 0], n0 = [0, 0, 0]; for (const i of V) for (let q = 0; q < 3; q++) { p0[q] += b.pos[3 * i + q] / V.length; n0[q] += b.normal[3 * i + q] / V.length; }
    let pn = 0, ax = [0, 0, 0]; const a0 = N(b, V[0]); for (const i of V) { const n = N(b, i), c = cross(a0, n); pn += dot(sub(P(b, i), p0), sub(n, n0)); if (Math.hypot(...c) > Math.hypot(...ax)) ax = c; } ax = norm(ax);
    const R = r.radius, C = [0, 0, 0]; for (const i of V) { const c = add(P(b, i), N(b, i), pn < 0 ? R : -R); for (let q = 0; q < 3; q++) C[q] += c[q] / V.length; }
    const u = norm(sub(a0, ax.map((x) => x * dot(a0, ax)))), w = cross(ax, u), A = [], Z = []; for (const i of V) { const d = sub(P(b, i), C); A.push(Math.atan2(dot(d, w), dot(d, u))); Z.push(dot(d, ax)); }
    return { id, R, ax, C, u, w, hollow: pn < 0, A, lo: Math.min(...Z), hi: Math.max(...Z) };
  });
}
// The round hole a face belongs to, with every face of its wall (many programs write it as two halves); null for a rounded edge, a pin, a slot end
export function holeAt(id) {
  return once(`hole:${id}`, () => {
    const t = tube(id); if (!t?.hollow) return null; const all = rowsOf().filter((f) => f.type === 'Cylinder' && Math.abs(f.radius - t.R) < 1e-4 * t.R).map((f) => tube(f.id)).filter((o) => {
      if (!o?.hollow || Math.abs(dot(o.ax, t.ax)) < 0.999) return false; const d = sub(o.C, t.C), z = dot(d, t.ax), off = Math.hypot(...sub(d, t.ax.map((x) => x * z))), s = Math.sign(dot(o.ax, t.ax)), a = z + Math.min(o.lo * s, o.hi * s), e = z + Math.max(o.lo * s, o.hi * s); return off < 0.05 * t.R && Math.min(e, t.hi) - Math.max(a, t.lo) > 0.5 * Math.min(e - a, t.hi - t.lo); });
    const b = body(), F = new Set(all.map((o) => o.id)), A = []; for (const k of trisOn(b, [...F])) for (let q = 0; q < 3; q++) { const d = sub(P(b, b.index[3 * k + q]), t.C); A.push(Math.atan2(dot(d, t.w), dot(d, t.u))); } A.sort((x, y) => x - y); let gap = A[0] + 2 * Math.PI - A.at(-1); for (let i = 1; i < A.length; i++) gap = Math.max(gap, A[i] - A[i - 1]);
    const Z = [...F].flatMap((f) => { const o = tube(f), z = dot(sub(o.C, t.C), t.ax), k = Math.sign(dot(o.ax, t.ax)); return [z + o.lo * k, z + o.hi * k]; });
    return gap < 1.8 ? { faces: [...F], R: t.R, ax: t.ax, C: t.C, dir: t.u, lo: Math.min(...Z), hi: Math.max(...Z) } : null;
  });
}
// The line a round face turns about: { center, axis }, whichever way it points. null: a flat face, a rounded edge, or a face the CAD file does not call a cylinder
act.roundEdge = (hit) => hit.body === mainBody() && !!roundAt(hit.face);
act.axisAt = (id) => {
  const t = tube(id); if (!t || roundAt(id)) return null; const m = t.ax.map(Math.abs), i = m.indexOf(Math.max(...m)), s = Math.sign(t.ax[i]);
  return { center: t.C.map((x) => +x.toFixed(3) || 0), axis: m[i] > 0.9999 ? m.map((_, k) => +(k === i)) : t.ax.map((x) => +(x * s).toFixed(6) || 0) };
};
// The rounded edge a face is: its middle, the way out of its axis, the sharp corner X the two faces beside it would meet in, and how far its middle moves per mm of radius
export function roundAt(id) {
  return once(`round:${id}`, () => {
    const t = tube(id); if (!t || holeAt(id)) return null; const A = t.A.map((x) => x - 2 * Math.PI * Math.round((x - t.A[0]) / (2 * Math.PI))), lo = Math.min(...A), hi = Math.max(...A), half = (hi - lo) / 2, m = (hi + lo) / 2; if (half < 0.01 || half > 1.5) return null;
    const d = add(t.u.map((x) => x * Math.cos(m)), t.w, Math.sin(m)), C = add(t.C, t.ax, (t.lo + t.hi) / 2); return { R: t.R, ax: t.ax, hollow: t.hollow, d, at: add(C, d, t.R), X: add(C, d, t.R / Math.cos(half)), k: 1 / Math.cos(half) - 1 };
  });
}
// How thick the part is behind a flat face: the shortest way through the material to a flat face opposite it; null when there is none
function thick(id) {
  return once(`thick:${id}`, () => {
    const f = faceOf([id], mainBody()), b = body(); if (!f?.flat || !b) return null; const n = f.dir, T = [], pos = (t) => [0, 1, 2].map((q) => P(b, b.index[3 * t + q])); b.faceOf.forEach((x, t) => { if (x === id) { const [a, c, d] = pos(t); T.push([Math.hypot(...cross(sub(c, a), sub(d, a))), [0, 1, 2].map((q) => (a[q] + c[q] + d[q]) / 3)]); } });
    T.sort((x, y) => y[0] - x[0]); const from = T.filter((_, i) => i % Math.ceil(T.length / 12) === 0).map((x) => x[1]), hits = from.map(() => null), least = 1e-5 * span();
    const down = n.map((x) => -x); b.faceOf.forEach((x, t) => {
      if (x === id) return; const [a, c, d] = pos(t), e1 = sub(c, a), e2 = sub(d, a), h = cross(down, e2), k = dot(e1, h); if (Math.abs(k) < 1e-12) return;
      from.forEach((o, i) => { const s = sub(o, a), u = dot(s, h) / k, q = cross(s, e1), v = dot(down, q) / k, z = dot(e2, q) / k; if (z > least && u >= -1e-9 && v >= -1e-9 && u + v <= 1 + 1e-9 && !(hits[i]?.z <= z)) hits[i] = { z, flat: k < -0.999 * Math.hypot(...cross(e1, e2)) }; });
    });
    const good = hits.filter((h) => h?.flat); return good.length * 2 >= from.length && good.length ? Math.min(...good.map((h) => h.z)) : null;
  });
}
// The same where nothing flat lies opposite (a round or slanted back): how far the part reaches behind the face
const deep = (id) => thick(id) ?? once(`deep:${id}`, () => {
  const f = faceOf([id], mainBody()), b = body(); if (!f?.flat || !b) return null; const n = f.dir; let own = -Infinity, far = Infinity; b.faceOf.forEach((x, t) => { for (let q = 0; q < 3; q++) { const z = dot(P(b, b.index[3 * t + q]), n); if (x === id && z > own) own = z; if (z < far) far = z; } }); return own - far > 1e-5 * span() ? own - far : null;
});
const spanWord = (face, mm) => (thick(face) == null ? 'To the far side' : mm > 0.5 * Math.max(...box().size) ? 'Length' : 'Thickness');

const holds = (r, face) => !!r.handle && (r.handle.faces.includes(face) || (r.kind === 'diameter' && !!holeAt(face)?.faces.some((f) => r.handle.faces.includes(f))));
export const rowAt = (face) => (canEdit() ? S.rows.find((r) => holds(r, face)) || (S.fresh && holds(S.fresh, face) ? S.fresh : null) : null);
function fresh(face) {   // the row of a face that was never changed; its limits are only how far the handle may go, the server says what works
  const f = faceOf([face], mainBody()), t = rowsOf().find((x) => x.id === face), h = holeAt(face), o = roundAt(face); if (!f || !t) return null; let lo, hi, v = 0;
  if (o) { v = +o.R.toFixed(6); [lo, hi] = [0.1 * v, 3 * v]; } else if (h) { v = +(2 * h.R).toFixed(6); [lo, hi] = [0.1 * v, 3 * v]; } else if (t.type === 'Plane' && f.flat) { const s = box().size, ext = Math.abs(f.dir[0]) * s[0] + Math.abs(f.dir[1]) * s[1] + Math.abs(f.dir[2]) * s[2]; [lo, hi] = [-0.9 * (thick(face) || ext), Math.max(ext, 0.25 * span())]; } else return null;
  const step = nice((hi - lo) / 100), grid = (x) => +(Math.round((x - v) / step) * step + v).toFixed(9), up = Math.floor((v - lo) / step);
  return { name: `new-${face}`, label: o ? 'Radius' : h ? 'Diameter' : 'Move face', kind: o ? 'radius' : h ? 'diameter' : 'linear', unit: 'mm', value: v, default: v, min: grid(v - up * step), max: grid(hi), step, fresh: true, handle: { faces: [face], dir: o ? o.d.map((x) => -x) : h ? h.dir : f.dir, scale: o ? o.k : h ? 0.5 : 1 } };
}
const forget = () => { const n = S.fresh?.name; S.fresh = null; if (n) { delete S.dims[n]; delete S.shown[n]; } };
export function follow() {   // once per drawing, before anything reads the rows
  const F = S.face, on = F && canEdit() && !S.compare && F.body === mainBody(); if (S.size && (!on || !holds(rowOf(S.size.name) || {}, F.face))) dropSize(); if (S.refused?.face != null && (!on || !same(S.refused.face, F.face))) S.refused = null;
  hold(); if (S.fresh && S.drag?.dim === S.fresh.name) return; if (!on || S.rows.some((r) => holds(r, F.face))) return forget(); if (S.making || S.size) return;
  const r = fresh(F.face); if (!r) return forget(); if (S.fresh?.name !== r.name) forget(); S.fresh = r; S.dims[r.name] = r.value; S.shown[r.name] = r.value;
}
const hold = () => { const r = S.fresh; if (r && !(r.name in S.shown)) S.shown[r.name] = r.default; };   // a new model came in with the values of the real rows only
const same = (a, b) => a === b || !!holeAt(b)?.faces.includes(a);
function dropSize() { const s = S.size; S.size = null; if (s && s.name in S.dims) S.dims[s.name] = s.from; }

// ---------------------------------------------------------------- the card of the picked face
const wide = (r) => { const t = r.kind === 'linear' ? deep(r.handle.faces[0]) : null; return t == null ? null : t - (S.shown[r.name] ?? S.dims[r.name]); };   // what to add to the way the face was moved to get how thick the part is there; null where the part does not reach behind it
// The same for the cards that work with sizes (ui/sizes.js), with the word for it
export const behind = (r) => { const a = isEdit(r) && canEdit() && !r.fresh ? wide(r) : null; return a == null ? null : { add: +a.toFixed(3), word: spanWord(r.handle.faces[0], a + r.value) }; };
export function sizeRows(face) {   // the number, and what it makes of the part
  if ((S.mode !== 'shape' && S.mode !== 'loads') || !canEdit()) return ''; const r = rowAt(face);
  if (!r) return '<p class="mut">Only flat faces, round holes and straight rounded edges can be changed.</p>'; const n = r.name, v = S.dims[n], from = S.size?.name === n ? S.size.from : S.drag?.dim === n ? S.drag.from : S.making === n ? S.madeFrom : v, word = { diameter: 'Diameter', radius: 'Radius' }[r.kind], u = dimUnit(r)[0], will = [];
  if (word) { if (v !== from) will.push([word, `${fmtDim(n, from)} → ${fmtDim(n, v)}`, u]); }
  else { const t = deep(face), now = t == null ? null : t - ((S.shown[n] ?? from) - from), size = spanWord(face, now), to = now + v - from, len = (x) => show(x, 'len', Math.abs(x * 10 - Math.round(x * 10)) < 1e-3 ? 1 : 2); if (now != null) { if (v !== from) will.push([size, to > 1e-9 ? `${len(now)} → ${len(to)}` : `${len(now)} → none`, unit('len')[0]]); } else if (v !== from) will.push(['Moves', `${len(Math.abs(v - from))} ${v > from ? 'out' : 'in'}`, unit('len')[0]]); }
  const no = S.refused && (S.refused.dim === n || (S.refused.face != null && same(S.refused.face, face))) ? S.refused : null, why = no?.why || '', wait = S.making === n, took = tookWords(n), base = wide(r), big = spanWord(face, base + from), way = thick(face) == null ? 'How far the part reaches behind this face. Type the new distance' : `How far it is from this face to the one opposite. Type the new ${big.toLowerCase()}`, bad = no && !no.wide ? no : null, bad2 = no?.wide ? no : null;
  return (base == null ? '' : line(big, `${way}, or drag the arrow on the part`, `<span class="inp"><input class="mono" id="wide-${face}" data-wide="${esc(n)}" data-change="wideTo:${esc(n)}" value="${esc(bad2?.text ?? fmtDim(n, base + v))}" inputmode="decimal" autocomplete="off" ${bad2 ? 'aria-invalid="true"' : ''} aria-label="${big}" ${wait ? 'disabled' : ''}><i>${u}</i></span>`)) + line(word || 'Move face', r.kind === 'diameter' ? 'The diameter of the hole' : word ? 'The radius of the rounded edge' : 'How far the face stands from where the uploaded file has it; a minus moves it into the part', `<span class="inp"><input class="mono" id="size-${face}" data-size="${esc(n)}" data-change="sized:${esc(n)}" value="${esc(bad?.text ?? fmtDim(n, v))}" inputmode="decimal" autocomplete="off" ${bad ? 'aria-invalid="true"' : ''} aria-label="${word || 'Move face'}" ${wait ? 'disabled' : ''}><i>${u}</i></span>`)
    + (will.length ? facts(will) : '') + (why ? `<p class="no" role="alert">${esc(inUnits(why))}</p>` : '') + (took ? `<p class="mut" role="status">${took}</p>` : '') + (wait ? (took ? '' : '<p class="mut" role="status">Changing the part.</p>') : S.size?.name === n ? `<footer>${btn('Apply', 'applySize', 'go')}${btn('Cancel', 'dropSize')}</footer>` : S.rows.includes(r) ? `<footer>${btn('Chart over this size', `chartOf:${n}`)}</footer>` : '');
}

// ---------------------------------------------------------------- the actions
Object.assign(act, {
  wideTo(name, text, typing) { const r = rowOf(name), base = r && wide(r); if (base != null) act.sized(name, text, typing, base); },
  sized(name, text, typing, base = 0) {   // typed, not yet applied: the card and the outline on the part show what it would do
    const r = rowOf(name); if (!r || S.making || S.drag || S.refused?.dim === name && !!S.refused.wide === (base !== 0) && S.refused.text === String(text)) return; const from = S.size?.name === name ? S.size.from : S.dims[name]; const [u, k] = dimUnit(r), x = typed(text, u); let v = x.v == null || x.why || String(text) === fmtDim(name, from + base) ? from : x.v / k - base; v = +v.toFixed(6);
    S.size = v === from ? null : { name, from, v }; S.dims[name] = v; S.refused = x.why && !typing ? { dim: name, face: r.handle.faces[0], why: x.why, text, wide: base !== 0 } : null; act.moved?.(); emit();
  },
  applySize() { const s = S.size; if (!s) return; dropSize(); return act.setDim(s.name, s.v); },
  dropSize() { dropSize(); act.moved?.(); emit(); },
  // What the server has to do for a dimension that has no row there yet, or a value outside the limits it found: a direct edit. null: a change of the dimension
  editOf(dim, from, v) { const r = rowOf(dim); return isEdit(r) && (r.fresh || v < r.min || v > r.max) ? { face: r.handle.faces[0], ...(r.kind === 'diameter' ? { diameter: v } : r.kind === 'radius' ? { radius: v } : { by: +(v - from).toFixed(9) }) } : null; },
  refuse(dim, why, back) {   // the sentence stands in the card of the face; the number and the part are as before
    const face = rowOf(dim)?.handle?.faces[0], text = fmtDim(dim, S.dims[dim]); S.bad = null; S.took = null; S.toast = null; S.dims[dim] = back; if (face == null) return act.say(why); S.refused = { dim, face, why, text }; if (!S.face || !same(face, S.face.face)) { S.face = { face, body: mainBody() }; S.sel = null; } emit();
  },
});

// ---------------------------------------------------------------- drawn on the part
export function placeEdit(r) {   // where the handle of an edit stands: { C, ax } for a hole, { at, dir, k } for a flat face or a rounding: its handle stands in the air and moves k mm per mm
  const id = r.handle.faces[0], o = r.kind === 'radius' && roundAt(id); if (r.kind === 'radius') return o ? { at: o.at, dir: o.hollow ? o.d.map((x) => -x) : o.d, k: o.hollow ? o.k : -o.k } : null; if (r.kind !== 'diameter') { const f = faceOf([id], mainBody()); return f && { at: f.at, dir: f.dir || r.handle.dir, k: 1 }; } const h = holeAt(id); if (!h) return null; const e = Math.sign(dot(h.ax, home().dir)) || 1; return { C: add(h.C, h.ax, e > 0 ? h.hi : h.lo), ax: h.ax };   // at the end of the hole that faces the eye
}
const rim = (faces) => once(`rim:${faces}`, () => {   // the edges round a face, as pairs of points
  const b = body(), F = new Set(faces), E = new Map(); b.faceOf.forEach((f, t) => { if (F.has(f)) for (let q = 0; q < 3; q++) { const i = b.index[3 * t + q], j = b.index[3 * t + (q + 1) % 3], k = [b.node[i], b.node[j]].sort((x, y) => x - y).join(); E.set(k, E.has(k) ? null : [P(b, i), P(b, j)]); } }); return [...E.values()].filter(Boolean); });
export function outline(r) {   // where the face or the wall of the hole will be: shown while the model on screen has another value
  const v = S.dims[r.name], v0 = S.shown[r.name] ?? v; if (!Number.isFinite(v) || Math.abs(v - v0) < 1e-9) return []; const id = r.handle.faces[0], o = r.kind === 'radius' && roundAt(id); if (o) return rim([id]).map((e) => e.map((p) => { const d = sub(p, o.X), z = o.ax.map((x) => x * dot(d, o.ax)); return add(add(o.X, z), sub(d, z), Math.max(0, v) / v0); }));
  if (r.kind !== 'diameter') { const f = r.kind === 'linear' && faceOf([id], mainBody()); return f?.dir ? rim([id]).map((e) => e.map((p) => add(p, f.dir, v - v0))) : []; }
  const h = holeAt(id), k = Math.max(0, v) / v0; return h ? rim(h.faces).map((e) => e.map((p) => { const d = sub(p, h.C), z = h.ax.map((x) => x * dot(d, h.ax)); return add(add(h.C, z), sub(d, z), k); })) : [];
}

// ---------------------------------------------------------------- a script of the AI that waits for your click: its text is shown, never run or read as HTML
const FIRST = 8;
export function scriptCard(e) {
  const L = e.script.replace(/\r\n/g, '\n').replace(/\n+$/, '').split('\n'), all = S.wholeScript === e.id, val = (v, u) => (u === 'mm' ? `${show(v, 'len', digits(v * unit('len')[1]) || 1)} ${unit('len')[0]}` : `${v} ${u}`), ns = e.numbers || [];
  return `<section class="need" id="script-${e.id}"><h3>${ai} wants to run a CAD script</h3>${e.reason ? `<p>${esc(e.reason)}</p>` : ''}${ns.map(([l, p, q, u]) => `<p class="chg mono"><span>${esc(l)}</span>${p == null ? '' : `${esc(val(p, u))} → `}<b>${esc(val(q, u))}</b></p>`).join('')}
    <pre class="mono code" tabindex="0" aria-label="The text of the script">${esc((all ? L : L.slice(0, FIRST)).join('\n'))}</pre>${L.length > FIRST ? `<button type="button" class="tx" data-do="wholeScript:${e.id}" aria-expanded="${all}">${all ? 'Show less' : `Show all ${L.length} lines`}</button>` : ''}
    <p>${esc(e.what.replace(/^[^.]*\.\s*/, ''))}.</p><div class="bt"><button type="button" class="btn go" data-do="yesCard:${e.id}">Let it run</button><button type="button" class="btn" data-do="noCard:${e.id}">Do not run it</button></div></section>`;
}
act.wholeScript = (id) => { S.wholeScript = S.wholeScript === +id ? null : +id; emit(); };
