// Do the parts slide on each other? Asked of the setup on the screen, without a solve (slip.js), and said with what helps.
import { S } from '../store.js';
import { setup, sidesOf, faceOf } from './pick.js';
import { slides } from '../slip.js';
import { fastened, scatterOf } from '../fasten.js';
import { jointName, pretty } from '../items.js';
import { say } from '../units.js';
import * as M from '../model.js';

const known = new WeakMap(), list = (v) => (Array.isArray(v) ? v : v == null ? [] : [v]), name = (b) => (b === 'part' ? 'PART' : b);
// slides() of the setup on the screen where the load is more than what is held, else null. Loads whose share on each body is not known here (gravity, spin, a moved face) say nothing: the check knows them
export function slipping() {
  const s0 = setup(); if (!s0 || !S.M || (s0.analysis ?? 'static') !== 'static' || !s0.connections?.some((c) => c.type === 'contact')) return null; const was = known.get(s0); if (was?.M === S.M && was.rev === S.M.rev && was.at === JSON.stringify(s0)) return was.x;
  let x = null; try { x = find(s0); } catch { /* a row in the making: nothing to say yet */ } if (x && !(x.load > x.holds)) x = null; known.set(s0, { M: S.M, rev: S.M.rev, at: JSON.stringify(s0), x }); return x;
}
function find(s0) {
  const s = M.toEngine(s0), on = (r) => sidesOf(r, s).filter((o) => o.faces.length).map((o) => ({ ...o, id: name(o.body), f: faceOf(o.faces, o.body) })), held = {}, firm = [], touch = [], bolts = [], loads = {};
  for (const b of s.bcs || []) { const d = b.dofs || [], plain = d.length && !['coupling', 'cyl', 'disp', 'values', 'axes'].some((k) => k in b); if (d.length || M.isSpring(b)) for (const o of on(b.region)) held[o.id] = [...(held[o.id] || []), ...(plain && !M.isSpring(b) ? d.filter((x) => x < 4).map((x) => x - 1) : [0, 1, 2])]; }
  const lost = new Map(fastened(s).filter((f) => f.kind === 'bolt').flatMap((f) => list(f.it.connection).map((n) => [n, scatterOf(f.it)])));
  for (const c of s.connections) {
    const bolt = c.type === 'bolt', [A, B] = (bolt ? [c.head, c.thread] : [c.a, c.b]).map(on); if (A.length !== 1 || B.length !== 1) return null; const [a, b] = [A[0], B[0]], flat = (o) => (o.f?.flat ? o.f.dir : null);
    if (bolt) { const v = a.f.mid.map((x, i) => x - b.f.mid[i]), l = Math.hypot(...v); bolts.push([c.name, a.id, b.id, c.preload_N || 0, lost.get(c.name) ?? 0, flat(a) || flat(b) || (l > 1e-9 ? v.map((x) => x / l) : null)]); }
    else if (c.type === 'contact') touch.push([c.name, a.id, b.id, flat(a), c.friction || 0]); else firm.push([a.id, b.id]);
  }
  for (const st of s.steps?.length ? s.steps : [{ name: '', loads: s.loads || [] }]) {
    const F = (loads[st.name] = {}), add = (b, v) => { F[b] = (F[b] || [0, 0, 0]).map((x, i) => x + v[i]); };
    for (const l of st.loads || []) {
      const O = on(l.region), all = O.reduce((t, o) => t + (o.f?.area || 0), 0); if (!['force', 'distributed', 'remote', 'bearing', 'pressure'].includes(l.type) || l.depth || !O.length || (O.length > 1 && ['remote', 'bearing'].includes(l.type))) return null;
      for (const o of O) { if (l.type !== 'pressure') add(o.id, (l.vector || l.force || [0, 0, 0]).map((x) => x * o.f.area / all)); else if (o.f.flat) add(o.id, o.f.dir.map((x) => -l.p_MPa * o.f.area * x)); else if (o.f.dir) return null; }
    }
  }
  return slides(['PART', ...(s.mating_parts || []).map((m) => m.name)], held, firm, touch, bolts, loads);
}
export function slideWords(x) {
  const s = setup(), at = x.contacts.slice(0, 2).map((c) => `“${jointName(c, s) || pretty(c)}”`).join(' and '), lost = Math.round(100 * x.loss);
  return `The parts slide on each other at ${at}${x.step && s.steps?.length > 1 ? ` in load case ${x.step}` : ''}: ${x.bolts.length ? 'the bolts hold' : 'friction holds'} ${say(x.holds, 'force')}${x.bolts.length ? ` by friction${lost ? ` (${lost} % of the tightening counted as lost)` : ''}` : ''}, the load is ${say(x.load, 'force')}.`;
}
// [the sentence, its button, what the button does]
export function slideHelp(x) {
  const s = setup(), i = s.connections.findIndex((c) => c.name === x.bolts[0]), f = i >= 0 && fastened(s).find((b) => b.kind === 'bolt' && list(b.it.connection).includes(x.bolts[0])), j = s.connections.findIndex((c) => c.name === x.contacts[0]);
  return [i >= 0 ? ['Tighten the bolts more, or use larger or more bolts.', 'Change bolts', `jump:${f ? f.id : `conn/${i}`}`] : ['Press the parts together harder, or bolt them.'], ['Set the friction the faces have: about 0.15 oiled, 0.3 blasted.', 'Change friction', `jump:conn/${j}`], ['Or add a pin or a stop that takes the load.'],
    ...(i >= 0 ? [['Once the parts slide, a bolt touches the side of its hole and carries part of the load. This check does not count that.']] : [])];
}
