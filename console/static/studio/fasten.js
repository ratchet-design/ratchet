// Bolts and welds that are checked from the forces of the solve: the setup blocks "bolts" and "welds" (joints.py). Rows bolts/0, welds/0. Which strength, which formula and
// what passes is joints.py alone; its sizes and classes come from the server (/api/bolts). No page and no server in here: node can run it.
import { O, R, G } from './runs.js';
import { boltSizeFor } from '../fea-model.js';

const copy = (x) => structuredClone(x), list = (v) => (Array.isArray(v) ? v : v == null ? [] : [v]), len = (v) => Math.hypot(...v), sub = (a, b) => a.map((x, i) => x - b[i]), dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], round = (p) => p.map((x) => +x.toFixed(3) + 0), eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const uniq = (base, taken) => { let t = base, n = 2; while (taken.includes(t)) t = `${base} ${n++}`; return t; };
let LIB = { sizes: [], classes: [], proof_N: {}, preload: 0.75, scatter: 0.35, electrodes: {} };
export const scatterOf = (it) => it?.preload_scatter ?? LIB.scatter;   // the share of the clamp force that counts as lost
export const setBoltLibrary = (x) => { LIB = x; };
export const isFasten = (id) => /^(bolts|welds)\/\d+$/.test(id || '');
export const judges = (s) => ['static', 'thermal_stress'].includes(s?.analysis ?? 'static');   // the analyses that give the support forces it needs
export const fastenItem = (s, id) => { const [k, i] = (id || '').split('/'); return s?.[k]?.[+i]; };
export const shown = (n) => (n ? n[0].toUpperCase() + n.slice(1) : '');   // a name as the page shows it; the setup keeps it as it was typed
export const fastened = (s) => (judges(s) ? ['bolts', 'welds'].flatMap((k) => (s?.[k] || []).map((it, i) => ({ id: `${k}/${i}`, kind: k === 'bolts' ? 'bolt' : 'weld', name: shown(it.name) || `${k === 'bolts' ? 'Bolts' : 'Weld'} ${i + 1}`, it }))) : []);
export const className = (c) => (c && typeof c === 'object' ? 'own strength' : String(c ?? '').replace(/^class\s*/i, ''));
const dOf = (size) => { const t = String(size || '').trim(), m = /^M\s*(\d+(?:\.\d+)?)/i.exec(t) || null, k = t.replace(/\s*-\s*\d+(\s*UN[CF])?$/i, '').replace(/"/g, ''); if (m) return +m[1]; const f = LIB.sizes.find((x) => x.size === k); return f ? f.d_mm : null; };
const proofOf = (it) => (typeof it.class === 'object' ? null : LIB.proof_N[String(it.size)]?.[className(it.class)] ?? null);

// The lowest class that carries the force a bolt of the model is tightened to, with the usual share of its proof load: { text, bad }. bad: not even the strongest does. Null: no such bolt size, or no force yet
export function classLine(d, F, say = (n) => `${Math.round(n)} N`) {
  const z = d > 0 && F > 0 && LIB.sizes.find((x) => Math.abs(x.d_mm - d) < 0.01 * d); if (!z) return null; const P = LIB.proof_N[z.size], L = Object.keys(P).filter((c) => (/^M/.test(z.size) ? /^\d+\.\d$/.test(c) && !(c === '9.8' && d > 16) : /^SAE/.test(c))).sort((a, b) => P[a] - P[b]), most = (c) => LIB.preload * P[c], c = L.find((x) => F <= 1.005 * most(x)), w = (x) => (/^SAE/.test(x) ? x : `class ${x}`), top = L.at(-1); if (!top) return null;   // 0.5 %: a force rounded to 100 N, as this page rounds it
  return c ? { bad: false, text: `${z.size} needs ${w(c)} or higher. It takes ${say(most(c))}, ${Math.round(100 * LIB.preload)} % of its proof load.` } : { bad: true, text: `Too much force: ${z.size} of ${w(top)}, the strongest, takes ${say(most(top))}, ${Math.round(100 * LIB.preload)} % of its proof load. Use a larger bolt or less force.` };
}

// ---------------------------------------------------------------- what it reads its force from: a support or a joint, by name. A support without a name counts by its named faces
const held = (b) => b?.name || (typeof b?.region === 'string' ? b.region : null), once = (L, n) => n && L.filter((x) => x === n).length === 1;
function refOf(s, id) {   // the name to write down for this row; it gets one when it has none of its own
  const [k, i] = id.split('/'), L = k === 'bc' ? s.bcs : s.connections, x = L[+i], n = k === 'bc' ? held(x) : x.name; if (once(L.map(k === 'bc' ? held : (c) => c.name), n)) return n;
  return (x.name = uniq(n || (k === 'bc' ? 'Support' : 'Bolt'), L.filter((y) => y !== x).map((y) => (k === 'bc' ? held(y) : y.name))));
}
export const checksOf = (s, id, kind) => { const [k, i] = id.split('/'), x = (k === 'bc' ? s?.bcs : s?.connections)?.[+i], n = k === 'bc' ? held(x) : x?.name; return n ? fastened(s).filter((f) => f.kind === kind && list(f.it[k === 'bc' ? 'support' : 'connection']).includes(n)) : []; };
export const supportsOf = (s, it) => (s.bcs || []).filter((b) => held(b) && list(it.support).includes(held(b))), supportOf = (s, it) => supportsOf(s, it)[0];
const each = (s, f) => { for (const k of ['bolts', 'welds']) if (s[k]) { s[k] = s[k].filter((b) => f(b) !== false); if (!s[k].length) delete s[k]; } return s; };
const put = (b, k, L) => { b[k] = Array.isArray(b[k]) && L.length > 1 ? L : L[0]; };
// a support or a joint got another name: what is checked there goes along
export function follow(s0, s) {
  if (!s.bolts && !s.welds) return s; const swap = (key, A, B) => { if (A.length !== B.length) return; A.forEach((a, i) => { if (a && B[i] && a !== B[i] && !B.includes(a)) each(s, (b) => { if (b[key]) put(b, key, list(b[key]).map((n) => (n === a ? B[i] : n))); if (key === 'connection' && b.contact === a) b.contact = B[i]; }); }); };
  swap('support', (s0.bcs || []).map(held), (s.bcs || []).map(held)); swap('connection', (s0.connections || []).map((c) => c.name), (s.connections || []).map((c) => c.name)); return s;
}
// what is no longer there takes its check with it. was: the names that were there, now: those that are
function without(s, was, now) {
  const gone = (k) => was[k].filter((n) => n && !now[k].includes(n)), S = gone('support'), C = gone('connection'); if (!S.length && !C.length) return s;
  return each(s, (b) => { for (const [k, L] of [['support', S], ['connection', C]]) if (b[k]) { const left = list(b[k]).filter((n) => !L.includes(n)); if (!left.length && b[k].length) return false; if (left.length) put(b, k, left); } if (C.includes(b.contact)) { delete b.contact; delete b.friction; } });
}
const names = (s) => ({ support: (s.bcs || []).filter((b) => !b.suppressed).map(held), connection: (s.connections || []).filter((c) => !c.suppressed).map((c) => c.name) });
export const removed = (s0, s) => without(s, names(s0), names(s));
// what goes to the engine: nothing that hangs on a row that is switched off, and nothing in an analysis without support forces. The list keeps it
export function live(s0, s) { if (!s.bolts && !s.welds) return s; if (!judges(s)) { delete s.bolts; delete s.welds; return s; } return without(s, { support: (s0.bcs || []).map(held), connection: (s0.connections || []).map((c) => c.name) }, names(s0)); }

// ---------------------------------------------------------------- rows
const FU = { electrode_MPa: 'weld', fu_MPa: 'steel', strength_MPa: 'own' }, by = (it) => Object.keys(FU).find((k) => k in it) || 'part';
const steel = (m) => m?.Sut_MPa > 0 && m?.E_MPa > 180000;
// ---------------------------------------------------------------- the lines of a weld against the sides of the held face, piece by piece: one line may run along several sides
const pieces = (l) => (l.circle ? [] : l.slice(1).map((p, i) => [l[i], p])), near = (p, q) => len(sub(p, q)) < 0.01, samePiece = ([a, b], [c, d]) => (near(a, c) && near(b, d)) || (near(a, d) && near(b, c)), isPiece = (g, l) => pieces(l).some((h) => samePiece(g, h));
export const welded = (lines, side) => (side.circle ? lines.some((l) => eq(l, side)) : pieces(side).every((g) => lines.some((l) => isPiece(g, l))));
// the weld with this side or without it. A line that runs on along other sides is cut there
export function weldAlong(lines, side, on) {
  if (on && welded(lines, side)) return lines; const out = [];
  for (const l of lines) {
    if (side.circle || l.circle) { if (!eq(l, side)) out.push(l); continue; } if (!pieces(l).some((g) => isPiece(g, side))) { out.push(l); continue; }
    const runs = []; let run = null; for (const g of pieces(l)) { if (isPiece(g, side)) run = null; else if (run) run.push(g[1]); else runs.push(run = [...g]); }
    if (runs.length > 1 && near(l[0], l.at(-1)) && near(runs[0][0], l[0]) && near(runs.at(-1).at(-1), l[0])) runs[0] = [...runs.pop(), ...runs[0].slice(1)];   // a closed line goes on through its start
    out.push(...runs);
  }
  return on ? [...out, side] : out;
}
export function fastenDetails(s, id, ctx = {}) {
  const it = fastenItem(s, id); if (!it) return null; const weld = id.startsWith('welds'), need = String(s.criteria?.sf_required ?? 1.5), sup = (s.bcs || []).filter((b) => !b.suppressed && (b.dofs || b.coupling) && held(b)).map(held), main = [], deep = [];
  const at = weld || !it.support ? [] : (s.bcs || []).map((b, i) => [b, i]).filter(([b]) => !b.suppressed && (b.dofs || b.coupling));   // one group of bolts can hold at several supports
  if (at.length > 1) { for (const [b, i] of at) { const n = ctx.named?.(i) || held(b) || `Support ${i + 1}`; main.push(R(`sup/${i}`, `Bolts of this group hold at ${n}`, 'bool', !!held(b) && list(it.support).includes(held(b)), { short: `At ${n}`, change: `boltsAt:${i}` })); } if (!it.at) main.push(R('each', 'One bolt in each of these supports', 'readonly', 'one at each', { short: 'Bolts' })); }
  else if (it.support && !Array.isArray(it.support)) deep.push(R('support', weld ? 'The support this weld makes' : 'The support these bolts make', 'select', it.support, { options: O((sup.includes(it.support) ? sup : [it.support, ...sup]).map((n) => [n, n])) })); else if (it.support) main.push(R('support', 'One bolt in each of these supports', 'readonly', it.support.join(', '), { short: 'Supports' }));
  const last = [R('sf_required', 'Empty: the safety factor the part needs', 'num', it.sf_required ?? null, { hold: need, short: 'Safety factor' })];
  if (weld) {
    const leg = 'throat_mm' in it ? 'throat_mm' : 'leg_mm', b = by(it), steelPart = steel(s.material), sides = ctx.sides?.(it) || [], own = it.lines.map((l, i) => [l, i]).filter(([l]) => (l.circle ? !sides.some((q) => eq(q.line, l)) : !pieces(l).every((g) => sides.some((q) => isPiece(g, q.line) && welded(it.lines, q.line)))));
    main.push(R('sized', 'Which size of the weld you know', 'select', leg, { options: O([['leg_mm', 'its leg'], ['throat_mm', 'its throat']]), short: 'You know' }), R(leg, leg === 'leg_mm' ? 'Leg of the weld, along the plate. The throat is 0.707 of it' : 'Throat of the weld, the shortest way through it', 'num', it[leg] || null, { unit: 'len', short: leg === 'leg_mm' ? 'Leg' : 'Throat', hold: 'type it' }),
      R('by', 'What the strength of the weld comes from', 'select', b, { options: O([...(steelPart || b === 'part' ? [['part', 'the steel of the part']] : []), ['electrode_MPa', 'the weld metal'], ['fu_MPa', 'the weaker steel it joins'], ['strength_MPa', 'a shear strength you know']]), short: 'Strength from' }));
    if (b === 'electrode_MPa') { const E = Object.entries(LIB.electrodes), hit = E.find(([, v]) => v === it.electrode_MPa); main.push(R('electrode', 'Weld metal', 'select', hit ? hit[0] : 'own', { options: O([...E.map(([n]) => [n, n]), ['own', 'another one']]), short: 'Weld metal' })); if (!hit) main.push(R('electrode_MPa', 'Tensile strength of the weld metal', 'num', it.electrode_MPa || null, { unit: 'stress', short: 'Breaks at', hold: 'type it' })); }
    else if (b !== 'part') main.push(R(b, b === 'fu_MPa' ? 'Tensile strength of the weaker steel' : 'Shear strength of the weld itself', 'num', it[b] || null, { unit: 'stress', short: b === 'fu_MPa' ? 'Breaks at' : 'Shears at', hold: 'type it' }));
    sides.forEach((q, i) => main.push(R(`side/${i}`, `Weld along ${q.name.toLowerCase()} of the held face, ${ctx.say ? ctx.say(q.mm) : `${q.mm} mm`}`, 'bool', welded(it.lines, q.line), { short: `${q.name}, ${ctx.say ? ctx.say(q.mm) : `${q.mm} mm`}`, change: `weldSide:${i}` })));
    own.forEach(([l, i]) => (l.circle ? main.push(R(`round/${i}`, 'A round weld', 'readonly', l.circle.r * 2, { unit: 'len', short: 'Round, diameter' })) : deep.push(R(`line/${i}`, 'A line of the weld, from point to point', 'table', l, { cols: XYZ, min: 2, short: 'Own line' }))));
    if (['part', 'fu_MPa'].includes(b)) deep.push(R('beta_w', 'Factor of EN 1993-1-8 for how much weaker the weld is than the steel. Empty: by the strength of the steel', 'num', it.beta_w ?? null, { short: 'βw' }));
  } else {
    const cls = className(it.class), own = typeof it.class === 'object', known = LIB.proof_N[it.size], classes = LIB.classes.filter((c) => !known || known[c]), sizes = LIB.sizes.map((x) => x.size), P = proofOf(it), tight = !('preload_N' in it) ? 'auto' : it.preload_N === 0 ? 'none' : 'own', con = list(it.connection), all = (s.connections || []).filter((c) => ['bolt', 'pin'].includes(c.type) && c.name && !c.suppressed), con0 = all.find((c) => c.name === con[0]);
    main.push(R('size', 'Size of the bolts', 'select', it.size, { options: O([...(sizes.includes(it.size) ? [] : [[it.size, it.size]]), ...sizes.map((n) => [n, n])]), short: 'Size' }), R('class', 'Strength class, as stamped on the head', 'select', own ? 'own' : cls, { options: O([...(own || classes.includes(cls) ? [] : [[cls, cls]]), ...classes.map((c) => [c, c]), ['own', 'own strength']]), short: 'Class' }));
    if (own) main.push(R('class.tensile_MPa', 'Tensile strength of the bolt', 'num', it.class.tensile_MPa || null, { unit: 'stress', short: 'Breaks at', hold: 'type it' }), R('class.proof_MPa', 'Stress the bolt is rated for, its proof strength', 'num', it.class.proof_MPa || null, { unit: 'stress', short: 'Rated for', hold: 'type it' }));
    if (con.length) {
      if (all.length > 1) for (const c of all) main.push(R(`use/${c.name}`, `Check ${c.name} here`, 'bool', con.includes(c.name), { short: c.name }));
      if (con0?.type === 'bolt') { main.push(R('held', 'Set on the bolt itself', 'readonly', con0.preload_N ?? 0, { unit: 'force', short: 'Clamp force' })); const K = (s.connections || []).filter((c) => c.type === 'contact' && c.name && !c.suppressed); if (K.length || it.contact) main.push(R('contact', 'The contact these bolts press together. Then coming apart and sliding are checked too', 'select', it.contact || '', { options: O([['', 'not checked'], ...K.map((c) => [c.name, c.name])]), short: 'Presses' })); }
    } else {
      main.push(R('tight', 'How far the bolts are tightened', 'select', tight, { options: O([['auto', `${Math.round(100 * LIB.preload)} % of rated`], ['own', 'to a force or torque'], ['none', 'not tightened']]), short: 'Tightened' }));
      if (tight === 'auto' && P) main.push(R('held', `${Math.round(100 * LIB.preload)} % of the load the bolt is rated for`, 'readonly', LIB.preload * P, { unit: 'force', short: 'Clamp force' }));
      if (tight === 'own') { const d = dOf(it.size); main.push(R('preload_N', 'Force each bolt clamps with', 'num', it.preload_N, { unit: 'force', short: 'Clamp force' })); if (d) main.push(R('torque_Nm', 'Torque that gives this force on dry steel: 0.2 × force × diameter', 'num', +(0.2 * it.preload_N * d / 1000).toPrecision(4), { unit: 'N·m', short: 'Torque' })); }
      if (it.at) (it.at.length ? deep : main).push(R('at', 'Where the bolts are', 'table', it.at, { cols: XYZ, min: 1, short: 'Bolts at' }));
      if (tight !== 'none') deep.push(R('grip_mm', 'All the bolt clamps together. Empty: the bolt takes the whole pull, the safe side', 'num', it.grip_mm ?? null, { unit: 'len', short: 'Thickness', hold: 'not known' }));
    }
    if (con.length ? it.contact : tight !== 'none') main.push(R('friction', 'About 0.15 oiled to 0.3 blasted. Empty: sliding is not checked', 'num', it.friction ?? null, { short: 'Friction', hold: 'no slip check' }));
    deep.push(R('own_size', 'Another size, such as a fine thread: M10x1.25 or 3/8-24', 'text', sizes.includes(it.size) ? '' : it.size, { short: 'Other size' }), R('shear_planes', 'In how many planes each bolt is sheared', 'select', it.shear_planes ?? 1, { options: O([[1, 'one'], [2, 'two']]), short: 'Shear planes' }), R('threads_in_shear', 'The thread reaches into the shear plane. The safe side', 'bool', it.threads_in_shear !== false, { short: 'Thread sheared' }));
    if (con0?.type !== 'pin' && tight !== 'none') main.push(R('scatter', 'Clamp force that can be lost. 35 % for a torque wrench, dry. Counts against coming apart and sliding', 'num', +(100 * scatterOf(it)).toPrecision(4), { unit: '%', short: 'May lose' }));
    if (!con.length) {
      deep.push(R('axis_by', 'Which way the bolts go from the part into what it is bolted to', 'select', it.axis ? 'own' : 'face', { options: O([['face', 'out of the held face'], ['own', 'own direction']]), short: 'Bolts go' })); if (it.axis) deep.push(R('axis', 'Which way the bolts go from the part into what it is bolted to', 'dir', it.axis, { short: 'Direction' }));
      if (tight !== 'none') { deep.push(R('joint_constant', 'Share of the outside pull that the bolt takes, 0 to 1. Empty: from the clamped thickness', 'num', it.joint_constant ?? null, { short: 'Bolt takes' })); if (it.grip_mm) deep.push(R('member_E_MPa', 'Stiffness of the clamped parts. Empty: that of the part', 'num', it.member_E_MPa ?? null, { unit: 'mod', short: 'Parts’ stiffness' }), R('bolt_E_MPa', 'Stiffness of the bolt. Empty: steel', 'num', it.bolt_E_MPa ?? null, { unit: 'mod', short: 'Bolt stiffness' }), R('thread_in_grip_mm', 'Length of thread inside the clamped thickness. Empty: that of a standard bolt', 'num', it.thread_in_grip_mm ?? null, { unit: 'len', short: 'Thread in it' })); }
    }
  }
  return { title: shown(it.name) || (weld ? 'Weld' : 'Bolts'), groups: [G('Definition', main), G('Advanced', [...last, ...deep, R('name', 'Name', 'text', it.name || '', { short: 'Name' })])], actions: [{ id: 'delete' }] };
}
const XYZ = [['X', 'len'], ['Y', 'len'], ['Z', 'len']];

export function setFasten(s0, id, key, v) {
  const s = copy(s0), it = fastenItem(s, id), set = (k, x) => { if (x == null || x === '') delete it[k]; else it[k] = x; }, [k, i] = key.split(/\/(.*)/);
  if (key === 'sized') { const x = it.leg_mm ?? it.throat_mm, was = 'leg_mm' in it ? 'leg_mm' : 'throat_mm'; if (v !== was) { delete it[was]; it[v] = +(x * (v === 'throat_mm' ? Math.SQRT1_2 : Math.SQRT2)).toPrecision(3); } }
  else if (key === 'by') { for (const x in FU) delete it[x]; if (v !== 'part') it[v] = v === 'electrode_MPa' ? LIB.electrodes.E70 : 0; if (!['part', 'fu_MPa'].includes(v)) delete it.beta_w; }
  else if (key === 'electrode') it.electrode_MPa = LIB.electrodes[v] ?? 0;
  else if (key === 'leg_mm' || key === 'throat_mm' || key in FU) it[key] = v ?? 0;
  else if (k === 'line') it.lines[+i] = v.map(round);
  else if (key === 'size' || key === 'own_size') { if (v) { it.size = v; if (typeof it.class !== 'object' && LIB.proof_N[v] && !LIB.proof_N[v][className(it.class)]) it.class = '8.8'; } }
  else if (key === 'class') { if (v !== 'own') it.class = v; else if (typeof it.class !== 'object') it.class = { tensile_MPa: 0, proof_MPa: 0 }; }
  else if (key.startsWith('class.')) it.class[key.slice(6)] = v ?? 0;
  else if (key === 'tight') { if (v === 'auto') delete it.preload_N; else it.preload_N = v === 'none' ? 0 : it.preload_N || Math.round(LIB.preload * (proofOf(it) || 0) / 100) * 100 || 1000; if (v === 'none') for (const x of ['friction', 'grip_mm', 'joint_constant', 'member_E_MPa', 'bolt_E_MPa', 'thread_in_grip_mm', 'preload_scatter']) delete it[x]; }
  else if (key === 'torque_Nm') it.preload_N = v ? +(1000 * v / (0.2 * dOf(it.size))).toPrecision(4) : 0;
  else if (key === 'preload_N') it.preload_N = v ?? 0;
  else if (key === 'at') it.at = v.map(round);
  else if (key === 'axis_by') { if (v === 'own') it.axis ??= [0, 0, -1]; else delete it.axis; }
  else if (key === 'scatter') { if (v == null || Math.abs(v / 100 - LIB.scatter) < 1e-9) delete it.preload_scatter; else it.preload_scatter = +(v / 100).toPrecision(4); }
  else if (key === 'threads_in_shear') { if (v) delete it.threads_in_shear; else it.threads_in_shear = false; }
  else if (key === 'shear_planes') { if (+v === 2) it.shear_planes = 2; else delete it.shear_planes; }
  else if (k === 'use') { const L = list(it.connection).filter((n) => n !== i); it.connection = v ? [...L, i] : L; }
  else if (key === 'contact') { const f = (n) => s.connections?.find((x) => x.type === 'contact' && x.name === n)?.friction, own = it.friction != null && it.friction !== f(it.contact); set('contact', v); if (!v) delete it.friction; else if (!own && f(v) > 0) it.friction = f(v); }   // the friction of the contact, until another one is typed
  else if (key === 'grip_mm') { set(key, v); if (!v) for (const x of ['member_E_MPa', 'bolt_E_MPa', 'thread_in_grip_mm']) delete it[x]; }
  else set(key, v);
  return s;
}
// one more support, or one less, for a group of bolts. Its bolts come or go with it; places typed by hand stay. places(support): { at, axis?, way? } as the model shows them. Null: its bolts go another way than those of the group
export function boltsAt(s0, id, i, on, places) {
  const s = copy(s0), it = fastenItem(s, id), n = refOf(s, `bc/${i}`), L = list(it.support).filter((x) => x !== n), of = (x) => places(s.bcs.find((b) => held(b) === x)) || { at: [] }, p = of(n), has = (A, q) => A.some((x) => eq(x, q));
  if (on) {
    if (!L.length) delete it.axis; const way = it.axis || L.map(of).find((q) => q.way)?.way; if (way && p.way && dot(way, p.way) < 0.9 * len(way) * len(p.way)) return null;
    if (it.at) it.at = [...it.at, ...p.at.filter((q) => !has(it.at, q))]; if (!it.axis && p.axis) it.axis = p.axis; L.push(n);
  } else if (it.at) { const rest = L.flatMap((x) => of(x).at); it.at = it.at.filter((q) => !has(p.at, q) || has(rest, q)); }
  if (!it.at && L.length < 2) it.at = L.flatMap((x) => of(x).at); it.support = L.length === 1 ? L[0] : L; return s;
}
// what: { at, axis, size } for bolts, { lines } for a weld, as the model on screen shows them (fastened.js)
export function insertFasten(s0, kind, id, what = {}) {
  const s = copy(s0), n = refOf(s, id), weld = kind === 'weld', k = weld ? 'welds' : 'bolts', L = (s[k] ??= []), taken = L.map((x) => x.name), m = s.material;
  if (weld) L.push({ name: uniq(`Weld at ${n}`, taken), support: n, leg_mm: 0, ...(steel(m) ? {} : m?.E_MPa > 180000 ? { electrode_MPa: LIB.electrodes.E70 } : { strength_MPa: 0 }), lines: what.lines || [] });
  else if (id.startsWith('bc/')) L.push({ name: uniq(`Bolts at ${n}`, taken), support: n, at: what.at, ...(what.axis ? { axis: what.axis } : {}), size: what.size || 'M8', class: '8.8' });
  else { const c = s.connections[+id.split('/')[1]], like = s.connections.filter((x) => x === c || (x.type === c.type && !x.suppressed && x.name && x.d_mm === c.d_mm && x.preload_N === c.preload_N && once(s.connections.map((y) => y.name), x.name))).map((x) => x.name), K = s.connections.filter((x) => x.type === 'contact' && !x.suppressed && x.name); L.push({ name: uniq(like.length > 1 ? (c.type === 'pin' ? 'Pins' : 'Bolts') : n, taken), connection: like, ...(c.type === 'bolt' && K.length === 1 ? { contact: K[0].name, ...(K[0].friction > 0 ? { friction: K[0].friction } : {}) } : {}), size: (c.d_mm && boltSizeFor(c.d_mm)) || what.size || 'M8', class: '8.8' }); }   // bolts of one kind are one group
  return { setup: s, nodeId: `${k}/${L.length - 1}` };
}
export function removeFasten(s0, id) { const s = copy(s0), [k, i] = id.split('/'); s[k].splice(+i, 1); if (!s[k].length) delete s[k]; return { setup: s }; }
export function wrongFasten(s) {   // only what is still to type: every rule of the check itself is the engine's
  const out = [], E = (id, msg) => out.push([id, msg]);
  for (const { id, kind, it } of fastened(s)) {
    if (kind === 'weld') { if (!(('throat_mm' in it ? it.throat_mm : it.leg_mm) > 0)) E(id, 'Type how big the weld is.'); if (!it.lines?.length) E(id, 'Tick at least one side for the weld.'); if (by(it) !== 'part' && !(it[by(it)] > 0)) E(id, by(it) === 'strength_MPa' ? 'Type the shear strength of the weld. Welding softens anything but steel.' : 'Type how strong it is.'); continue; }
    if (it.connection && !list(it.connection).length) E(id, 'Tick at least one bolt.'); if (Array.isArray(it.support) && !it.support.length) E(id, 'Tick at least one support.'); else if (it.at && !it.at.length) E(id, 'Type where the bolts are.'); if (typeof it.class === 'object' && !(it.class.tensile_MPa > 0 && it.class.proof_MPa > 0)) E(id, 'Type both strengths of the bolt.'); if (it.at && new Set(it.at.map(String)).size < it.at.length) E(id, 'Two bolts are at the same place. Move or remove one.');
  }
  return out;
}

// ---------------------------------------------------------------- from the shape: the sides of a held face, where a weld can run, and where bolts go on one without holes
// tris: the triangles of the held faces, as three points each. Returns [{ name, line, mm, on }]: straight sides, a round one, or an outline without corners as a whole; on: at the outside
export function sidesOf(tris) {
  const key = (p) => p.map((x) => Math.round(x * 1e4)).join(), at = {}, E = new Map(), N = [0, 0, 0]; for (const t of tris) { const n = cross(sub(t[1], t[0]), sub(t[2], t[0])); n.forEach((x, i) => { N[i] += x; }); for (let q = 0; q < 3; q++) { const a = key(t[q]), b = key(t[(q + 1) % 3]); if (a === b) continue; at[a] = t[q]; if (E.has(`${b}|${a}`)) E.delete(`${b}|${a}`); else E.set(`${a}|${b}`, [a, b]); } }
  const next = new Map(); for (const [a, b] of E.values()) next.set(a, [...(next.get(a) || []), b]); const loops = []; while (next.size) { const a0 = next.keys().next().value, L = []; let a = a0; do { const B = next.get(a); if (!B) break; L.push(at[a]); const b = B.pop(); if (!B.length) next.delete(a); a = b; } while (a !== a0); if (L.length > 2) loops.push(L); }
  const way = (a, b) => { const d = sub(b, a), l = len(d); return d.map((x) => x / l); }, bend = (L, i) => dot(way(L.at(i - 1), L[i]), way(L[i], L[(i + 1) % L.length])), out = [];
  for (const L0 of loops) {
    const n = [0, 0, 0]; L0.forEach((p, i) => cross(p, L0[(i + 1) % L0.length]).forEach((x, k) => { n[k] += x / 2; })); const outside = len(N) < 1e-6 || dot(n, N) > 0, L = L0.filter((_, i) => bend(L0, i) < 1 - 1e-7); if (L.length < 3) continue; const C = ring(L, n);
    if (C) { out.push({ name: 'Around it', line: { circle: C }, mm: 2 * Math.PI * C.r, on: outside, at: C.center.map((x, i) => x + L[0][i] - C.center[i]) }); continue; }
    const K = L.map((_, i) => i).filter((i) => bend(L, i) < 0.87), P = L.map(round), chain = (i, j) => { const c = [P[i]]; for (let k = i; k !== j || c.length === 1; ) { k = (k + 1) % L.length; c.push(P[k]); } return c.filter((p, q) => !q || !eq(p, c[q - 1])); };   // a corner turns by more than 30 degrees
    for (const c of K.length ? K.map((i, q) => chain(i, K[(q + 1) % K.length])) : [chain(0, 0)]) { if (c.length < 2) continue; const mm = c.slice(1).reduce((s, p, q) => s + len(sub(p, c[q])), 0), m = c.length === 2 ? c[0].map((x, q) => (x + c[1][q]) / 2) : c[c.length >> 1]; out.push({ name: K.length ? 'Side' : 'Around it', line: c, mm, on: outside, at: m }); }
  }
  const many = out.filter((x) => x.name === 'Side').length > 1; let k = 0, r = 0; const rings = out.filter((x) => x.name !== 'Side').length; for (const x of out) x.name = x.name === 'Side' ? (many ? `Side ${++k}` : 'Side') : rings > 1 ? `Around ${++r}` : x.name; return out;
}
function ring(L, n) {   // the circle through all points, or null
  if (L.length < 8) return null; const l = len(n), a = L[0], b = L[Math.floor(L.length / 3)], c = L[Math.floor(2 * L.length / 3)], u = sub(b, a), v = sub(c, a), w = cross(u, v), q = 2 * dot(w, w); if (!(q > 0)) return null; const o = cross(w, u).map((x, i) => (x * dot(v, v) + cross(v, w)[i] * dot(u, u)) / q), m = a.map((x, i) => x + o[i]), r = len(o);
  return L.every((p) => Math.abs(len(sub(p, m)) - r) < 0.01 * r) ? { center: round(m), axis: n.map((x) => +(x / l).toFixed(6) + 0), r: +r.toFixed(3) } : null;
}
export function fourOn(points, n) {   // near the corners of a flat face, an eighth in from each edge
  const i = n.map(Math.abs).indexOf(Math.min(...n.map(Math.abs))), e = [0, 1, 2].map((k) => +(k === i)), u0 = e.map((x, k) => x - n[k] * dot(e, n)), u = u0.map((x) => x / len(u0)), v = cross(n, u), h = dot(points[0], n), R2 = [u, v].map((d) => { const L = points.map((p) => dot(p, d)), lo = Math.min(...L), hi = Math.max(...L); return [lo + (hi - lo) / 8, hi - (hi - lo) / 8]; });
  return [[0, 0], [1, 0], [1, 1], [0, 1]].map(([a, b]) => round(u.map((x, k) => x * R2[0][a] + v[k] * R2[1][b] + n[k] * h)));
}
