// Bolts and welds in Results: they are judged beside the stress, from the forces the solve gives, so each has its own safety factor (joints.py).
import { S, numbers, isJudged, caseWord } from '../store.js';
import { show, unit, inUnits } from '../units.js';
import { card, facts, btn } from './card.js';
import * as M from '../model.js';
import { fastened, scatterOf, shown } from '../fasten.js';
import { num, factor, esc } from './dom.js'; import { bodyName, items, jointName, pretty } from '../items.js';

const WHY = { 'bolt load': 'The bolt reaches the load it is rated for', separation: 'The parts come apart', slip: 'The parts slide on each other', 'tension and shear': 'The bolt breaks from pull and shear together', 'weld throat': 'The weld breaks along its throat', 'seat pressure': 'The face under it is pressed flat' }, cap = (t) => { const s = String(t || ''); return s && s[0].toUpperCase() + s.slice(1); }, end = (t) => cap(t) + (/[.!?]$/.test(t) ? '' : '.');
export const joints = () => (S.b?.results && isJudged() ? M.jointRows(S.b.results).map((x, i) => ({ ...x, ...(x.kind === 'seats' ? { name: `${cap(x.end)} of ${jointName(x.bolt, S.b.setup) || pretty(x.bolt)}`, seat: x.name } : x.kind === 'grips' ? { name: x.contacts.map((c) => jointName(c, S.b.setup) || pretty(c)).join(' and '), seat: x.name } : { name: shown(x.name) }), id: `jt/${i}`, icon: x.kind === 'welds' ? 'weld' : x.kind === 'grips' ? 'contact' : 'bolt' })) : []);
// what the verdict and the numbers on the model name: of the heads and nuts, and of the parts pressed together, only the lowest one
export const limiting = () => joints().filter((x) => !['seats', 'grips'].includes(x.kind) || x.seat === M.lowestSeat(S.b?.results, x.kind)?.name);
export const factorOf = (x) => (x.pass == null ? 'not judged' : x.sf == null ? 'no load' : factor(x.sf, x.required));
// Contacts whose bolt the app cannot tell: a sentence each, no number and no part of the verdict
export const unchecked = () => (isJudged() && S.b?.results?.joints?.unchecked || []).map((x) => ({ ...x, say: `Not checked: whether ${x.between.map(bodyName).join(' and ')} slide or come apart. It is unclear which bolt presses them; add a bolt check with their contact.` }));
// Parts that only friction holds against sliding: how many times over it does, in the load case where that is least. One that nothing pushes sideways is not in the list
export function sliding() {
  const r = S.b?.results, C = (r && (r.levels?.fine || Object.values(r.levels || {}).at(-1)))?.connections; if (!C || numbers().level !== 'checked') return []; const out = [], judged = new Set((r.joints?.grips || []).filter((x) => x.governs === 'slip').flatMap((x) => x.contacts)), open = new Set(unchecked().flatMap((x) => x.contacts));   // judged: those have a factor that counts
  (S.b.setup?.connections || []).forEach((c, i) => {
    if (c.type !== 'contact' || c.suppressed || !(c.friction > 0) || judged.has(c.name)) return; let low = null;
    for (const [step, o] of Object.entries(C[c.name] || {})) { const f = o.normal_N > 0 && o.shear_N > 0 ? c.friction * o.normal_N / o.shear_N : Infinity; if (f < (low?.f ?? 100)) low = { f, step }; }
    if (low && (low.f < 1.02 || !open.has(c.name))) out.push({ ...low, id: `conn/${i}`, name: jointName(c.name, S.b.setup) || pretty(c.name), slips: low.f < 1.02 });
  });
  return out.sort((a, b) => a.f - b.f);
}
export const failedJoint = () => joints().filter((x) => x.pass === false).sort((a, b) => (a.sf ?? 0) / (a.required || 1) - (b.sf ?? 0) / (b.required || 1))[0] || null;   // the one furthest below what it needs
const setOf = (x) => fastened(S.b.setup_ui || S.b.setup).find((f) => f.name === x.name && f.kind === 'bolt')?.it, lostOf = (x) => (x.kind === 'bolts' && x.preload_N > 0 && ['slip', 'separation'].includes(x.governs) ? Math.round(100 * scatterOf(setOf(x))) : 0);
// The same joint has two numbers, with the whole tightening and less what counts as lost: each of the two says so and names the other
export function fullGrip(id) {   // on the card of a contact
  const c = S.b.setup?.connections?.[+String(id).split('/')[1]]?.name, x = c && joints().find((j) => j.governs === 'slip' && j.sf != null && lostOf(j) && setOf(j)?.contact === c); return x ? `At full preload. “${x.name}” is judged with ${lostOf(x)} % lost: ${num(x.sf, 2)}.` : '';
}
function lessGrip(x) {   // on the card of the bolts
  const l = lostOf(x), all = l && x.governs === 'slip' && sliding().find((c) => S.b.setup.connections[+c.id.split('/')[1]].name === setOf(x)?.contact); return l ? `${l} % of the clamp force counts as lost.${all ? ` At full preload: ${num(all.f, 2)} against sliding.` : ''}` : '';
}
export const slides = (x) => x?.pass === false && (x.governs === 'slip' || x.kind === 'grips');   // what helps then is in slipHelp
const near = (x) => x.sf >= 1 && ['slip', 'separation'].includes(x.governs);   // the joint holds the load, with less to spare than asked for
export const failWords = (x) => (near(x) ? `“${x.name}” ${x.governs === 'slip' ? 'holds against sliding' : 'stays together'} up to ${factor(x.sf, x.required)} times the load, needs ${num(x.required, 2)}.` : x.kind === 'grips' ? `${x.say.replace(/;.*/, '')} at “${x.name}”, needs ${num(x.required, 2)}.` : slides(x) ? `The parts slide on each other at “${x.name}”: safety factor ${factor(x.sf, x.required)}, needs ${num(x.required, 2)}.` : x.kind === 'seats' ? inUnits(x.say) : `${x.kind === 'welds' ? 'The weld' : 'The bolts'} “${x.name}” ${x.kind === 'welds' ? 'is' : 'are'} too weak: ${x.sf != null ? `safety factor ${factor(x.sf, x.required)}, needs ${num(x.required, 2)}` : 'the check does not pass'}.`);
// A face pressed too hard under a bolt head or nut
export function seatHelp(x) {
  const i = (S.b.setup?.connections || []).findIndex((c) => c.name === x.bolt), m = (S.b.setup?.mating_parts || []).findIndex((p) => p.name === x.body), both = x.washer_mm && joints().find((j) => j.kind === 'seats' && j.bolt === x.bolt && j.end !== x.end && j.pass === false && j.washer_mm); return [[`${inUnits(x.help) || 'Use a wider washer, or tighten the bolt less.'}${both ? inUnits(` The ${both.end} needs a washer too, at least ${both.washer_mm} mm.`) : ''}`, ...(seatWashers(x) || ['Change bolt', i < 0 ? '' : `want:row:conn/${i}:preload_N`])], ['Or share the force between more bolts.'], ['Use a stronger material for the part under it.', 'Change material', m < 0 ? 'jump:material' : `jump:geometry/mp/${m}`]];
}
// the bolt whose tightening helps, and the button to the washer it needs for that: the first one that is not wide enough
const boltAt = (x) => (S.b.setup?.connections || []).findIndex((c) => c.name === x.bolts[0]);
const setWashers = (bolt, w) => { const i = (S.b.setup?.connections || []).findIndex((c) => c.name === bolt); return i < 0 || !(w.head || w.nut) ? null : [w.head && w.nut ? 'Set washers' : 'Set washer', `washers:${i}:${w.head || ''}:${w.nut || ''}`]; };   // [the button, what it does]: the card of the bolt with them filled in
const seatWashers = (x) => setWashers(x.bolt, Object.fromEntries([x, ...joints().filter((j) => j.kind === 'seats' && j.bolt === x.bolt && j.end !== x.end && j.pass === false)].map((j) => [j.end, j.washer_mm])));
const gripWasher = (x) => { for (const [b, w] of Object.entries(x.washers_mm || {})) { const s = setWashers(b, w); if (s) return s; } return null; };
// what helps against sliding: [the sentence, its button, what the button does]
export function slipHelp(x) {
  if (x.kind === 'grips') { const w = gripWasher(x), at = boltAt(x); return [[inUnits(x.help), ...(w || ['Change bolt', at < 0 ? '' : `want:row:conn/${at}:preload_N`])], ...(w ? [['Then tighten it.', 'Change bolt', `want:row:conn/${at}:preload_N`]] : []), ['Or use more bolts, a pin or a stop.']]; }
  const f = fastened(S.b.setup_ui || S.b.setup).find((b) => b.name === x.name && b.kind === 'bolt'), sc = Math.round(100 * scatterOf(f?.it)), go = f ? `jump:${f.id}` : '';
  return [['Tighten the bolts more, or use larger or more bolts.', 'Change bolts', go], ...(f?.it.friction >= 0.3 ? [] : [[`Blast or dry the faces: friction up to 0.3${f?.it.friction ? `, now ${f.it.friction}` : ''}.`]]), ...(sc > 0 ? [[`Tighten with less scatter: ${sc} % of the clamp force counts as lost.`]] : [])];
}
// what helps a bolt that breaks or comes loose, or a weld that breaks
export function joinHelp(x) {
  const f = fastened(S.b.setup_ui || S.b.setup).find((b) => b.name === x.name && b.kind === (x.kind === 'welds' ? 'weld' : 'bolt')), go = f ? `jump:${f.id}` : '', load = items(S.b.setup).find((i) => i.group === 'loads' && !i.off), less = load ? [['', 'Reduce the load', `jump:${load.id}`]] : [];
  if (x.kind === 'welds') return [['Make the weld thicker or longer, or use a stronger filler.', 'Change weld', go], ...less];
  return [[x.governs === 'separation' ? 'Tighten the bolts more, or use larger or more bolts.' : 'Use larger or more bolts, or a stronger class.', 'Change bolts', go], ...(x.governs === 'separation' ? [] : [['Or set them further apart, so each takes less.']]), ...less];
}
const U = (v, kind) => [show(v, kind).replace('-', '−'), unit(kind)[0]];
const table = (heads, rows) => `<div class="tw"><table class="mono"><thead><tr>${heads.map((h) => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr class="${r.on ? 'on' : ''}">${r.map((c) => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const mark = (r, on) => { r.on = on; return r; }, least = (f) => { const v = Object.values(f || {}).filter(Number.isFinite); return v.length ? num(Math.min(...v), 2) : 'no load'; };

function seatCard(x) {
  const i = (S.b.setup?.connections || []).findIndex((c) => c.name === x.bolt), many = (S.b.setup?.steps?.length || 0) > 1 || x.step === 'preload';
  return card(x.icon, x.name, facts([['Safety factor', factorOf(x)], ['Needs', num(x.required, 2)], many && ['Worst in', caseWord(x.step)], ['Force of the bolt', ...U(x.force_N, 'force')], ['Mean pressure', ...U(x.pressure_MPa, 'stress')], ['It yields at', ...U(x.yield_MPa, 'stress')]])
    + (x.sf == null ? '<p>No load goes through it.</p>' : `<p class="${x.pass ? 'mut' : 'no'}">${esc(inUnits(x.say))}</p>${x.help ? `<p>${esc(inUnits(x.help))}</p>` : ''}`), i < 0 ? '' : btn(...((x.help && seatWashers(x)) || ['Change', `jump:conn/${i}`])));
}
// What presses the parts together against what the load asks of it
function gripCard(x) {
  const i = boltAt(x), many = (S.b.setup?.steps?.length || 0) > 1, w = gripWasher(x);
  return card('contact', x.name, facts([['Safety factor', factorOf(x)], ['Needs', num(x.required, 2)], many && ['Worst in', caseWord(x.step)]])
    + `<p class="${x.pass ? 'mut' : 'no'}">${esc(inUnits(x.say))}</p>${x.help ? `<p>${esc(inUnits(x.help))}</p>` : ''}`, i < 0 ? '' : btn(...(w || ['Change bolt', x.help ? `want:row:conn/${i}:preload_N` : `jump:conn/${i}`])));
}
export function jointCard(id) {
  const x = joints().find((j) => j.id === id); if (!x) return ''; if (x.kind === 'seats') return seatCard(x); if (x.kind === 'grips') return gripCard(x); const weld = x.kind === 'welds', C = x.cases || {}, names = Object.keys(C), many = names.length > 1, rows = C[x.step] || [], F = unit('force')[0];
  const top = facts([['Safety factor', factorOf(x)], ['Needs', num(x.required, 2)], many && x.step && ['Worst in', caseWord(x.step)], ...(weld ? [x.stress_MPa != null && ['Stress in the weld', ...U(x.stress_MPa, 'stress')], x.strength_MPa && ['It holds', ...U(x.strength_MPa, 'stress')], x.throat_mm && ['Throat', ...U(x.throat_mm, 'len')], x.length_mm && ['Length', ...U(x.length_mm, 'len')]]
    : [x.size && ['Bolts', `${x.count} × ${x.size}, ${x.class}`], x.preload_N != null && ['Tightened to', ...U(x.preload_N, 'force')], x.proof_load_N && ['Rated for', ...U(x.proof_load_N, 'force')], x.proof_used_pct != null && ['Most loaded bolt', `${num(x.proof_used_pct, 0)} %`]])]);
  const why = x.pass == null ? '' : x.sf == null ? '<p>No load goes through it.</p>' : `<p class="${x.pass ? '' : 'no'}">${esc(WHY[x.governs] || cap(x.governs))} first.</p>${lessGrip(x) ? `<p>${esc(lessGrip(x))}</p>` : ''}`, notes = (x.notes || []).map((t) => `<p class="${/^Not judged/.test(t) ? 'no' : 'mut'}">${esc(end(t))}</p>`).join('');
  const each = weld || !rows.length ? '' : `<h4>Each bolt${many ? ` in ${esc(x.step)}` : ''}, in ${F}</h4>` + table(['Bolt', 'Pull', 'Shear', 'Factor'], rows.map((r) => mark([String(r.bolt), r.tension_N != null ? show(r.tension_N, 'force').replace('-', '−') : r.clamp_N != null ? show(r.clamp_N, 'force') : r.bolt_load_N != null ? show(r.bolt_load_N, 'force') : '', r.shear_N != null ? show(r.shear_N, 'force') : '', least(r.factors)], x.worst && r.bolt === x.worst.bolt)));
  const cases = many ? `<h4>Each load case</h4>` + table(['Load case', 'Factor'], names.map((n) => mark([n, weld ? (C[n].sf != null ? num(C[n].sf, 2) : 'no load') : least(C[n].flatMap((r) => Object.values(r.factors || {})))], n === x.step))) : '';
  const how = x.assumptions?.length ? `<button type="button" class="fold" data-do="toggle:jointHow" aria-expanded="${!!S.jointHow}">Method</button>${S.jointHow ? `<ul class="mut">${x.assumptions.map((t) => `<li>${esc(end(t))}</li>`).join('')}${(x.sources || []).length ? `<li>From ${esc(x.sources.join('; '))}.</li>` : ''}</ul>` : ''}` : '';
  const row = fastened(S.b.setup_ui || S.b.setup).find((f) => f.name === x.name && f.id.startsWith(x.kind)); return card(x.icon, x.name, top + why + notes + each + cases + how, row ? btn('Change', `jump:${row.id}`) : '');
}
