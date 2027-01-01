// Two cards about the dimensions: "Make it lighter, Change the sizes" (a range for each one that may change, size.py does the search) and the chart of safety factor and weight over one of them.
import { S, act, ask, emit, numbers, an, isFrame, required, rowOf, dimUnit, fmtDim as fmtRow, setupKey, kept, LIGHTER, weak, sizesName } from '../store.js';
import { setup } from '../view/pick.js';
import { mass, typed, inUnits, POINT } from '../units.js';
import { card, facts, line, btn } from './card.js';
import { icon, num, esc } from './dom.js';
import { start, sent, typedLimit, limitRows, limitFacts, reach, reachRow, swings } from './limits.js';
import { userWhy } from '../../runstatus.js';
import { ways } from './lighter.js'; import { sig } from './tree.js';
import { behind } from '../edit.js';
// A moved face of an uploaded part: the cards say how thick the part is there, not how far the face went. add: from the one to the other, in mm
const add = (r) => behind(r)?.add || 0, called = (r) => (behind(r) ? `${behind(r).word}, face ${r.handle.faces[0]}` : r.label), fmtDim = (id, v) => fmtRow(id, v + add(rowOf(id)));
const weight = (kg) => { const [v, u, dp] = mass(kg); return [num(v, dp), u]; }, words = (kg) => weight(kg).join(' ');
const field = (id, value, todo, u, label) => `<span class="inp"><input class="mono" id="${id}" value="${esc(value)}" inputmode="decimal" data-change="${todo}" aria-label="${esc(label)}" autocomplete="off"><i>${esc(u)}</i></span>`;
const range = (r, lo, hi, todo) => `<span class="rng">${field(`${todo}-${r.name}-0`, fmtDim(r.name, lo), `${todo}:${r.name}:0`, 'to', `${called(r)} from`)}${field(`${todo}-${r.name}-1`, fmtDim(r.name, hi), `${todo}:${r.name}:1`, dimUnit(r)[0], `${called(r)} to`)}</span>`;
const only = (icon, title) => (isFrame() || !['static', 'fatigue'].includes(an().id) || setup()?.shell ? card(icon, title, '<p>Works only for a solid part with Static stress. Switch the analysis first.</p>') : '');
// one end of a range the user typed; the reason when it cannot be used
function end(r, was, i, text) {
  const [u, k] = dimUnit(r), x = typed(text, u), v = x.v / k - add(r), next = [...was]; if (x.why || x.v == null) return [was, x.why === POINT ? x.why : `Type a number for ${called(r)}.`]; next[i] = v;
  return v < r.min - 1e-9 || v > r.max + 1e-9 ? [was, `${called(r)} goes from ${fmtDim(r.name, r.min)} to ${fmtDim(r.name, r.max)} ${u}.`] : next[0] < next[1] ? [next, ''] : [was, `${called(r)} needs a range from a smaller to a larger size.`];
}

// ---- Make it lighter: change the sizes
// Sizes one can buy or make: a step, or the thicknesses plate is sold in. Inches when the page shows inches
const PLATE = [0.5, 0.8, 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100], PLATE_IN = [1 / 16, 3 / 32, 1 / 8, 3 / 16, 1 / 4, 5 / 16, 3 / 8, 1 / 2, 5 / 8, 3 / 4, 1, 1.25, 1.5, 2, 2.5, 3, 4];
const mm = (r) => (r.unit || 'mm') === 'mm', inch = (r) => mm(r) && dimUnit(r)[0] === 'in';
export const roundings = (r) => (inch(r) ? [['plate', 'Plate stock', PLATE_IN.map((x) => +(x * 25.4).toFixed(4))], ...[[8, '1/8'], [16, '1/16'], [32, '1/32']].map(([n, t]) => [t, `${t} in steps`, 25.4 / n])] : mm(r) ? [['plate', 'Plate stock', PLATE], ...[1, 0.5, 0.1].map((x) => [String(x), `${x} mm steps`, x])] : [1, 0.5, 0.1].map((x) => [String(x), `${x} ${r.unit} steps`, x])).concat([['any', 'Any size', null]]);
const stock = (r, [a, b], z = add(r)) => (inch(r) ? PLATE_IN.map((x) => x * 25.4) : PLATE).filter((x) => x >= a + z - 1e-6 && x <= b + z + 1e-6).length;
// Plate stock for a thickness; else the coarsest step that still leaves about eight sizes to choose from
export function rounding(r, of) {
  const R = roundings(r); if (mm(r) && /thick/i.test(called(r)) && stock(r, of) > 2) return 'plate';
  const s = R.filter(([, , x]) => typeof x === 'number'); return (s.find(([, , x]) => x <= (inch(r) ? 25.4 / 16 : 0.5) && (of[1] - of[0]) / x >= 8) || s.at(-1))[0];
}
// A rounding as the server takes it: a step, or the values themselves where the size is not the dimension's own number
const sizesOf = (r, g, [a, b], z = add(r)) => (g == null || (!z && typeof g === 'number') ? g : (Array.isArray(g) ? g : steps(g, a + z, b + z)).map((x) => +(x - z).toFixed(4)));
const steps = (g, a, b) => { const i = Math.ceil(a / g - 1e-6), n = Math.floor(b / g + 1e-6) - i + 1; return n > 0 && n < 5000 ? Array.from({ length: n }, (_, k) => +((i + k) * g).toFixed(4)) : []; };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const rounds = (p, r) => { const k = p.round[r.name], R = roundings(r); return R.find(([id]) => id === k) || R.find(([id]) => id === rounding(r, p.of[r.name])); };
const roundRow = (p, r) => `<div class="may rd"><span class="mut">Round to</span><select id="may-round-${esc(r.name)}" data-change="mayRound:${esc(r.name)}" aria-label="${esc(called(r))}: round to">${roundings(r).map(([id, t]) => `<option value="${id}" ${id === rounds(p, r)[0] ? 'selected' : ''}>${esc(t)}</option>`).join('')}</select></div>`;
function plan() {
  if (S.lightest?.pid === S.pid) return helping(S.lightest); const P = setup()?.optimize?.params || {}, Q = setup()?.optimize?.round || {};
  S.lightest = { pid: S.pid, on: Object.fromEntries(S.rows.map((r) => [r.name, !!P[r.name]])), of: Object.fromEntries(S.rows.map((r) => [r.name, P[r.name] || [r.min, r.max]])), round: Object.fromEntries(S.rows.filter((r) => P[r.name]).map((r) => [r.name, (roundings(r).find(([, , v]) => same(sizesOf(r, v, P[r.name]), Q[r.name] ?? null)) || [])[0]])), keep: start(), why: '' }; return helping(S.lightest);
}
// A part that is too weak: what makes it stronger is ticked, from today's size up, until the user chooses. Once it holds, these ticks go again
const STRONGER = (r) => /thick|wall|corner|fillet|rounding/i.test(called(r)) && !/hole/i.test(called(r));
function helping(p) {
  if (p.touched || S.checking) return p; const on = weak(), P = setup()?.optimize?.params || {}; if (!on && !p.helped) return p; if (on && !p.helped && S.rows.some((r) => p.on[r.name])) return p;
  for (const r of S.rows) { const now = S.dims[r.name], up = on && STRONGER(r) && now < r.max - 1e-6; p.on[r.name] = on ? up : !!P[r.name]; p.of[r.name] = up ? [Math.max(now, r.min), r.max] : P[r.name] || [r.min, r.max]; } p.helped = on; return p;
}
const of = () => setup()?.analysis || 'static', ENOUGH = { modal: 'that swings fast enough', buckle: 'that does not fold' }, enough = () => ENOUGH[of()] || 'that is strong enough';
// What it searches, in one sentence
const aim = (p) => { const f = of() === 'modal' && reach(p.keep), b = setup()?.criteria?.buckle_required; return of() === 'modal' ? (f ? `The lightest shape that swings by itself at ${sig(f)} Hz or faster.` : `How fast must it swing by itself?${swings() ? ` It is ${sig(swings())} Hz now.` : ''}`) : of() === 'buckle' ? `The lightest shape that carries ${num(b, 2).replace(/\.?0+$/, '')} times the load before it folds.` : `The lightest shape with a safety factor of ${num(required(), 2)} or more.`; };
// The factor it must keep is the one of "Pass when": typed here, it is saved there. null: another card says it (a speed, or cycles of load)
const need = () => { const s = setup(), c = s?.criteria || {}; return of() === 'buckle' ? { v: c.buckle_required, name: 'Buckling factor', ask: 'Type how many times the load it must carry before it folds.' } : of() === 'static' && (c.sf_required || !s?.fatigue) ? { v: c.sf_required, name: 'Safety factor', ask: 'Type the safety factor it needs.' } : null; };
const needRow = (p) => { const n = need(); return n ? line(n.name, `${n.name} it needs at least, the same number as under Pass when`, `<span class="inp"><i class="mono">≥</i><input class="mono" id="may-need" value="${esc(p.text ?? n.v ?? '')}" inputmode="decimal" data-change="mayNeed" aria-label="${n.name} at least" autocomplete="off"></span>`) : ''; };
// The other limits stand behind a fold; one that is set is never hidden
const limitFold = (keep) => { const rows = limitRows(keep), set = Object.values(keep).some((k) => k?.some((v) => v != null)); return !rows || set ? rows : `<button type="button" class="fold" data-do="toggle:moreFields" aria-expanded="${!!S.moreFields}">${icon(S.moreFields ? 'down' : 'right')}Other limits</button>${S.moreFields ? rows : ''}`; };
// Each size before and after; the step of the History before the search changed them
const changed = (R) => Object.entries(R.best.params).filter(([k]) => rowOf(k)).map(([k, v]) => { const a = R.baseline?.params?.[k]; return [called(rowOf(k)), a == null || Math.abs(a - v) < 1e-6 ? fmtDim(k, v) : `${fmtDim(k, a)} → ${fmtDim(k, v)}`, dimUnit(rowOf(k))[0]]; });
// The sizes it found at the end of the range it was given, where the dimension itself could go further
function ended(R) {
  const Q = setup()?.optimize?.round || {}; return Object.entries(R.best.params).filter(([k, v]) => {
    const r = rowOf(k), of = R.params?.[k]; if (!r || !of) return false; const q = Q[k], V = Array.isArray(q) ? q.filter((x) => x >= of[0] - 1e-6 && x <= of[1] + 1e-6) : q ? steps(q, ...of) : of, lo = Math.min(...V), hi = Math.max(...V), near = (r.max - r.min) * 0.01;
    return (Math.abs(v - lo) < 1e-3 && of[0] > r.min + near) || (Math.abs(v - hi) < 1e-3 && of[1] < r.max - near);
  }).map(([k]) => rowOf(k));
}
const full = (p, r) => p.of[r.name][0] <= r.min && p.of[r.name][1] >= r.max;
function atEnd(R) {
  const E = ended(R), L = E.map(called), p = plan();
  return L.length ? `<p class="mut">${esc(L.join(', '))}: at the end of ${L.length > 1 ? 'their ranges' : 'its range'}. A wider one may give a lighter part.</p>${E.every((r) => full(p, r)) ? '' : `<p>${btn('Use the full range', 'mayWide')}</p>`}` : '';
}
const begun = () => S.inEffect.findLastIndex((id) => /^(Find the lightest|Size optimisation started)/.test(S.events.get(id)?.what));   // by the user or by the AI
const back = () => { const i = begun(); return i >= 0 && i < S.inEffect.length - 1 ? S.inEffect[i] : 0; };
// The tried shapes still count while nothing but the searched sizes changed since
const fresh = (R) => { const i = begun(); return i >= 0 && S.inEffect.slice(i + 1).every((id) => { const a = S.events.get(id)?.after || {}; return !a.setup && Object.keys(a.params || {}).every((k) => k in (R.params || {})); }); };
// Every shape it tried: weight across, how much of the needed factor it has upwards. A click takes its sizes
function tried(R) {
  const Q = (R.runs || []).filter((q) => q.rc === 0 && q.mass_kg > 0 && Object.values(q.margins || {}).length), own = (R.constraints || []).length === 1 && ['sf', 'bf'].includes(R.constraints[0].name) && R.constraints[0], P = Q.map((q) => ({ q, m: own ? q.values[own.name] : Math.min(...Object.values(q.margins)) })).filter((p) => p.m > 0); if (P.length < 3) return '';
  const T = own ? own.required : 1, title = own ? { sf: 'Safety factor', bf: 'Buckling factor' }[own.name] : 'Reserve, 1 just holds', K = P.map((p) => p.q.mass_kg), k0 = Math.min(...K), k1 = Math.max(...K), top = Math.min(Math.max(...P.map((p) => p.m)), 3 * T), lo = Math.min(T, ...P.map((p) => p.m)), pad = (top - lo || 1) * 0.08;
  const x = (k) => X0 + (k - k0) / (k1 - k0 || 1) * (X1 - X0), y = (m) => H - 12 - (Math.min(m, top) - lo + pad) / (top - lo + 2 * pad) * (H - 40), sizes = (q) => Object.entries(q.params).filter(([k]) => rowOf(k)).map(([k, v]) => `${called(rowOf(k))} ${fmtDim(k, v)}`).join(', '), is = (q) => Object.entries(q.params).every(([k, v]) => Math.abs(S.dims[k] - v) < 1e-3), can = !S.checking;
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(`${P.length} shapes tried, ${title} over weight`)}"><text x="0" y="11" class="t">${esc(title)}</text><path class="gr" d="M${X0} ${H - 6}H${X1}"/><path class="need" d="M${X0} ${y(T).toFixed(1)}H${X1}"/><text class="ax" x="0" y="${(y(T) + 4).toFixed(1)}">${num(T, 2)}</text>${P.map(({ q, m }) => `<circle class="pt ${q.feasible ? '' : 'low'} ${is(q) ? 'on' : ''}" r="${is(q) ? 6 : 4}" cx="${x(q.mass_kg).toFixed(1)}" cy="${y(m).toFixed(1)}" ${can ? `data-do="mayUse:${esc(q.id)}"` : ''}><title>${esc(`${sizes(q)}: ${words(q.mass_kg)}, ${num(m, 2)}`)}</title></circle>`).join('')}</svg><div class="ends mono"><span>${words(k0)}</span><span>${P.length} shapes tried</span><span>${words(k1)}</span></div></div><p class="mut">Quick values.${can ? ' Click a point to use its sizes.' : ''}</p><p>${btn('Copy table', 'mayTable')}</p>`;
}
// The numbers of a chart as a table that a spreadsheet takes: tabs between the columns, one unit for all weights
export function table(names, L) {   // L: [{ params, kg, more: [...] }]
  const R = names.map(rowOf).filter(Boolean), top = Math.max(...L.map((q) => q.kg || 0)), [t, u] = mass(top), w = (kg) => (kg > 0 ? +(kg * t / top).toPrecision(5) : '');
  return [[...R.map((r) => `${called(r)} (${dimUnit(r)[0]})`), `Weight (${u})`, ...L.names], ...L.map((q) => [...R.map((r) => fmtDim(r.name, q.params[r.name])), w(q.kg), ...q.more])].map((x) => x.join('\t')).join('\n');
}
const two = (v) => (Number.isFinite(v) ? +v.toFixed(2) : '');
const paste = async (t) => { try { await navigator.clipboard.writeText(t); act.say('Table copied.'); } catch { act.say('The browser did not allow copying.'); } };
// While it searches: the lightest tried shape that holds, before it is checked
function soFar(R) {
  const L = (R.runs || []).filter((q) => q.rc === 0 && q.feasible && q.mass_kg > 0).sort((a, b) => a.mass_kg - b.mass_kg), was = numbers().mass, q = L[0]; if (!q) return '';
  const now = Object.entries(q.params).every(([k, v]) => Math.abs(S.dims[k] - v) < 1e-3); if (!S.checking && now) return '';
  return facts([['Lightest so far', ...weight(q.mass_kg)], S.checking && was > 0 && ['Weighed', ...weight(was)], ...Object.entries(q.params).filter(([k]) => rowOf(k)).map(([k, v]) => [called(rowOf(k)), fmtDim(k, v), dimUnit(rowOf(k))[0]])]) + (S.checking ? '' : `<p>${btn('Use these sizes', `mayUse:${esc(q.id)}`)}</p>`);
}
const nth = () => { const m = /^Trying design (\d+) of up to (\d+)/.exec(S.checking?.label || ''); return m ? `<p class="mut">Shape ${m[1]} of up to ${m[2]}. After the first few, the results so far decide which comes next.</p>` : ''; };
export function lightestCard() {
  const T = sizesName(), top = T === LIGHTER ? ways('lightest') : '', no = ['modal', 'buckle'].includes(an().id) && !setup()?.shell && !isFrame() ? '' : isFrame() || !['static', 'fatigue'].includes(an().id) || setup()?.shell ? card('lighter', T, top + '<p>Works for a solid part with Static stress, Natural frequencies or Buckling.</p>') : ''; if (no) return no; if (!S.rows.length) return ''; const p = plan(), last = S.b.solve, R = S.b.size, shapes = R && fresh(R) ? (R.status === 'stopped' ? soFar(R) : '') + tried(R) : '';
  if (S.checking && last?.mode === 'size') return card('lighter', T, top + `<p>Trying shapes in your ranges, then checking the lightest one ${enough()}. Stop brings your sizes back.</p>${nth()}` + (R ? soFar(R) + tried(R) : ''));
  if (numbers().level !== 'checked' || (need() && !need().v)) return card('lighter', T, top + `<p>Tries sizes in your ranges and keeps the lightest shape ${enough()}. It starts from a checked result.</p>` + shapes + (S.checking ? '' : needRow(p) + (p.why ? `<p class="no" role="alert">${esc(p.why)}</p>` : '')), S.checking ? '<p class="mut">Start here when the check has ended.</p>' : btn('Check this shape first', 'mayCheck', 'go'));
  const any = S.rows.some((r) => p.on[r.name]), best = R?.status === 'confirmed' && Object.entries(R.best?.params || {}).every(([k, v]) => Math.abs((S.dims[k] ?? NaN) - v) < 1e-3) ? R : null, was = best?.baseline?.mass_kg, less = best && was ? (1 - best.best.mass_kg / was) * 100 : 0;
  const found = best ? `<p>${less > 0.05 ? `Lightest found: ${num(less, less < 10 ? 1 : 0)} % lighter than before.` : best.baseline?.feasible === false ? `The part was too ${of() === 'modal' ? 'slow' : 'weak'} before. This is the lightest found ${enough()}.` : `Your part is already the lightest ${enough()} in these ranges.`}</p>` + facts([['Weighs', ...weight(best.best.mass_kg)], was && ['Weighed', ...weight(was)], best.best.values?.sf && ['Safety factor', num(best.best.values.sf, 2)], best.best.values?.bf && ['Buckling factor', num(best.best.values.bf, 2)], ...limitFacts(best), ...changed(best)]) + atEnd(best) : '';
  return card('lighter', T, top + found + shapes + `<p>${esc(aim(p))}</p>` + (of() === 'modal' ? reachRow(p.keep) : '') + '<h4>May change</h4>' + (S.rows.length > 2 ? `<div class="may"><label><input type="checkbox" id="may-all" data-change="mayAll" ${S.rows.every((r) => p.on[r.name]) ? 'checked' : ''}><span>All</span></label></div>` : '') + S.rows.map((r) => `<div class="may"><label title="${esc(called(r))}"><input type="checkbox" id="may-${esc(r.name)}" data-change="mayOn:${esc(r.name)}" ${p.on[r.name] ? 'checked' : ''}><span>${esc(called(r))}</span></label>${p.on[r.name] ? range(r, ...p.of[r.name], 'mayTo') : `<span class="mono mut">${fmtDim(r.name, S.dims[r.name])} ${esc(dimUnit(r)[0])}</span>`}</div>${p.on[r.name] ? roundRow(p, r) : ''}`).join('') + limitFold(p.keep)
    + `<p class="mut">${any ? 'Takes several minutes.' : 'Tick a size that may change.'}</p>` + (p.why || (last?.mode === 'size' && last.state === 'failed') ? `<p class="no" role="alert">${esc(p.why || userWhy(last.msg))}</p>` : ''), btn(best ? 'Search again' : 'Start', 'mayStart', best ? '' : 'go').replace('>', any ? '>' : ' disabled title="Tick a size first">') + (best && back() ? btn('Old sizes back', `goTo:${back()}`) : ''), 'wide');
}

// ---- Chart over a size
const others = (dim) => JSON.stringify([S.rows.filter((r) => r.name !== dim).map((r) => S.dims[r.name]), setupKey()]);
// The last check of this setup, when nothing but the charted size changed since: { sf, dims }
const checkOf = (dim) => { const k = kept(`check:${S.pid}`, null); return k && k.of === setupKey() && S.rows.every((r) => r.name === dim || Math.abs(k.dims[r.name] - S.dims[r.name]) < 1e-9) && Number.isFinite(k.dims[dim]) ? k : null; };
const wants = (c) => required() * (c.by ? 1.02 : 1.05);
// The last size on the curve that holds, a little inside it and rounded to the safe side, so that a check does not turn it down
function holds(c) {
  const P = c.pts.filter((p) => p.sf != null), T = wants(c), over = P.filter((p) => p.sf >= T).length; if (P.length < 2 || c.busy || P.length < c.pts.length) return ''; if (over === P.length) return ' Every size here holds.'; if (!over) return ' No size here is sure to hold.';
  const X = P.slice(1).map((p, i) => [P[i], p]).filter(([a, b]) => (a.sf >= T) !== (b.sf >= T)); if (X.length > 1) return ''; const [[a, b]] = X, down = a.sf >= T, v = a.v + (b.v - a.v) * (T - a.sf) / (b.sf - a.sf), k = dimUnit(rowOf(c.dim))[1], dp = c.of[1] - c.of[0] < 2 ? 2 : 1, places = inch(rowOf(c.dim)) ? dp + 1 : dp, one = 10 ** -places;
  const at = (v + add(rowOf(c.dim))) * k / one, safe = (down ? Math.floor(at + 1e-6) : Math.ceil(at - 1e-6)) * one; return ` Holds ${down ? 'up to' : 'from'} ${safe.toFixed(places)} ${dimUnit(rowOf(c.dim))[0]}${down ? '' : ' up'}.`;
}
// The sizes of a range one can buy or make, rounded the way this size is rounded by itself
export function buyable(r, [a, b]) {
  const g = roundings(r).find(([id]) => id === rounding(r, [a, b]))[2], L = sizesOf(r, g, [a, b]); return Array.isArray(L) ? L.filter((x) => x >= a - 1e-6 && x <= b + 1e-6) : steps(g, a, b);
}
// The one next to the place where the curve crosses, on the side that holds; null when no size can be named
export function firstHeld(pts, need, G) {
  const P = pts.filter((p) => p.sf != null), X = P.slice(1).map((p, i) => [P[i], p]).filter(([a, b]) => (a.sf >= need) !== (b.sf >= need)); if (P.length < pts.length || X.length !== 1 || bends(pts, need)) return null;
  const [[a, b]] = X, v = a.v + (b.v - a.v) * (need - a.sf) / (b.sf - a.sf); return (a.sf >= need ? G.filter((x) => x <= v + 1e-6).at(-1) : G.find((x) => x >= v - 1e-6)) ?? null;
}
function useRow(c, r) {
  const v = c.busy || !c.pts.length ? null : firstHeld(c.pts, wants(c), buyable(r, c.of)); return v == null || Math.abs(v - S.dims[c.dim]) < 1e-6 ? '' : `<p>${btn(`Use ${fmtDim(c.dim, v)} ${dimUnit(r)[0]}`, `chartUse:${v}`)}</p>`;
}
function chart() {
  if (S.chart?.pid === S.pid && rowOf(S.chart.dim)) return S.chart; const r = rowOf(S.selDim) || S.rows[0]; return S.chart = { pid: S.pid, dim: r.name, of: [r.min, r.max], pts: [], why: '' };
}
// The curve crosses the needed factor more than once, or turns right beside the crossing: then no size can be named
export function bends(pts, need) {
  const P = pts.filter((p) => p.sf != null), up = (i) => { const d = P[i] && P[i + 1] ? P[i + 1].sf - P[i].sf : 0; return Math.abs(d) > 0.01 * need ? Math.sign(d) : 0; }, L = P.map((_, i) => i).filter((i) => P[i + 1] && (P[i].sf >= need) !== (P[i + 1].sf >= need)); if (!L.length) return false;
  const [i] = L, d = P[i + 1].sf > P[i].sf ? 1 : -1; return L.length > 1 || up(i - 1) === -d || up(i + 1) === -d;
}
const says = (c) => (c.busy || !c.pts.length ? '' : bends(c.pts, wants(c)) ? `The curve crosses ${num(required(), 2).replace(/0$/, '')} more than once: compare the points.` : holds(c).trim());
const W = 306, H = 122, X0 = 50, X1 = W - 18;
function panel(c, title, get, say, short, need) {   // one curve over the size, empty until it is drawn, so its place is seen from the start; the shapes that cannot be made leave a gap
  const P = c.pts.filter((p) => get(p) != null), V = [...P.map(get), ...(need ? [need] : [])], lo = V.length ? Math.min(...V) : 0, hi = V.length ? Math.max(...V) : 1, pad = (hi - lo || hi || 1) * 0.08, a = lo - pad, b = hi + pad, [v0, v1] = c.of;
  const x = (v) => X0 + (v - v0) / (v1 - v0) * (X1 - X0), y = (v) => H - 8 - (v - a) / (b - a) * (H - 44), now = S.dims[c.dim]; let d = '', pen = false;
  for (const p of c.pts) { if (get(p) == null) pen = false; else { d += `${pen ? 'L' : 'M'}${x(p.v).toFixed(1)} ${y(get(p)).toFixed(1)}`; pen = true; } }
  return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(`${title}: ${P.map((p) => `${fmtDim(c.dim, p.v)} gives ${say(get(p))}`).join(', ')}`)}"><text x="0" y="11" class="t">${esc(title)}</text><path class="gr" d="M${X0} ${H - 6}H${X1}"/>`
    + (need ? `<path class="need" d="M${X0} ${y(need).toFixed(1)}H${X1}"/><text class="ax" x="0" y="${(y(need) + 4).toFixed(1)}">${num(need, 2)}</text>` : '') + (now >= v0 && now <= v1 ? `<path class="mk" d="M${x(now).toFixed(1)} 18V${H - 6}"/>` : '')
    + `<path class="ln" d="${d}"/>${P.map((p, i) => `<text class="ax" x="${x(p.v).toFixed(1)}" y="${(y(get(p)) + (i && x(p.v) - x(P[i - 1].v) < 32 ? 17 : -8)).toFixed(1)}" text-anchor="middle">${short(get(p))}</text>`).join('')}${P.map((p) => `<circle class="pt ${need && get(p) < need ? 'low' : ''}" r="4" cx="${x(p.v).toFixed(1)}" cy="${y(get(p)).toFixed(1)}" data-do="chartUse:${p.v}"><title>${esc(`${fmtDim(c.dim, p.v)} ${dimUnit(rowOf(c.dim))[0]}: ${say(get(p))}. Click to use this size.`)}</title></circle>`).join('')}</svg>`;
}
export function chartCard() {
  const T = 'Chart over a size', no = only('result', T); if (no) return no; if (!S.rows.length) return ''; const c = chart(), r = rowOf(c.dim), [u] = dimUnit(r), old = c.pts.length && c.key !== others(c.dim), ends = `<div class="ends mono"><span>${fmtDim(c.dim, c.of[0])}</span><span>${esc(called(r))}, ${esc(u)}</span><span>${fmtDim(c.dim, c.of[1])}</span></div>`, bad = c.pts.filter((p) => p.why).length;
  return card('result', T, line('Size', 'Only this dimension changes', `<select id="chart-dim" data-change="chartDim" aria-label="Size">${S.rows.map((x) => `<option value="${esc(x.name)}" ${x.name === c.dim ? 'selected' : ''}>${esc(called(x))}</option>`).join('')}</select>`) + line('From', 'First and last size of the chart', range(r, ...c.of, 'chartTo'))
    + `<footer>${c.busy ? btn(`Stop, ${c.pts.length} of ${c.n} done`, 'chartStop') : btn(c.pts.length ? 'Draw again' : 'Draw', 'chartDraw', c.pts.length && !old ? '' : 'go')}</footer>`
    + `<div class="chart ${old ? 'old' : ''}">${panel(c, 'Safety factor', (p) => p.sf, (v) => num(v, 2), (v) => num(v, 2), required())}${says(c) && !old ? `<p id="chart-at">${esc(says(c))}</p>${useRow(c, r)}` : ''}${panel(c, `Weight, ${mass(c.pts.find((p) => p.kg != null)?.kg || numbers().mass || 1)[1]}`, (p) => p.kg, words, (v) => weight(v)[0])}${ends}</div>`
    + (old ? '<p class="mut">Out of date: the part changed. Draw it again.</p>' : c.pts.length ? `<p class="mut">${c.by ? 'Quick values, corrected by the last check.' : 'Quick values, not checked.'}${bad ? ` ${bad === 1 ? 'One size gives' : `${bad} sizes give`} no shape that works.` : ''} Click a point to use that size.</p>${c.busy ? '' : `<p>${btn('Copy table', 'chartTable')}</p>`}` : c.busy ? '<p class="mut">Solving the first shape.</p>' : '<p class="mut">Solves seven sizes. Your part stays as it is.</p>')
    + (c.why ? `<p class="no" role="alert">${esc(inUnits(c.why))}</p>` : ''), '', 'wide');
}

Object.assign(act, {
  mayTable() {   // every shape the search tried, with what it was held to
    const R = S.b.size, C = R.constraints || [], one = (n) => ({ sf: 'Safety factor', bf: 'Buckling factor', fatigue_n: 'Fatigue safety factor' }[n] || n), L = (R.runs || []).filter((q) => q.rc === 0 && q.mass_kg > 0).map((q) => ({ params: q.params, kg: q.mass_kg, more: [...C.map((c) => (Number.isFinite(q.values?.[c.name]) ? +q.values[c.name].toPrecision(4) : '')), q.feasible ? 'yes' : 'no'] })); L.names = [...C.map((c) => one(c.name)), 'Holds']; return paste(table(Object.keys(R.params || {}), L));
  },
  chartTable() { const c = chart(), L = c.pts.map((p) => ({ params: { [c.dim]: p.v }, kg: p.kg, more: [two(p.sf)] })); L.names = ['Safety factor']; return paste(table([c.dim], L)); },
  mayOn(name, on) { const p = plan(); p.touched = true; p.on[name] = on; p.why = ''; emit(); },
  mayAll(on) { const p = plan(); p.touched = true; for (const r of S.rows) p.on[r.name] = on; p.why = ''; emit(); },
  mayWide() { const p = plan(); p.touched = true; for (const r of ended(S.b.size)) { p.of[r.name] = [r.min, r.max]; p.on[r.name] = true; } p.why = ''; emit(); },
  mayRound(name, v) { const p = plan(); p.touched = true; p.round[name] = v; p.why = ''; emit(); },
  async mayUse(id) {   // all sizes of one tried shape in one step
    const q = S.b.size?.runs?.find((x) => x.id === id), P = Object.fromEntries(Object.entries(q?.params || {}).filter(([k, v]) => rowOf(k) && v !== S.dims[k])); if (!Object.keys(P).length || S.making || S.checking) return;
    const r = await ask('/dims', { params: P, reason: 'A shape the search tried' }); if (r.ok) Object.assign(S.dims, P); emit();
  },
  mayTo(name, i, text) { const p = plan(); p.touched = true; [p.of[name], p.why] = end(rowOf(name), p.of[name], +i, text); emit(); },
  keepTo(n, i, text) { const p = plan(); S.moreFields = true; p.why = typedLimit(p.keep, n, +i, text); emit(); },
  mayNeed(text) {
    const p = plan(), { v, why } = typed(text), low = of() === 'buckle' ? !(v > 0) : !(v >= 1); p.text = why || low ? text : null;
    p.why = why || (v == null ? need().ask : low ? `The ${need().name.toLowerCase()} is a number ${of() === 'buckle' ? 'above 0' : 'of at least 1'}.` : ''); emit(); if (!p.why) p.saving = act.setReq(text);
  },
  async mayCheck() { const p = plan(), n = need(); if (p.text != null) return; await p.saving; if (n && !need().v) { p.why ||= n.ask; return emit(); } p.why = ''; return act.check(); },
  async mayStart() {
    const p = plan(), P = Object.fromEntries(S.rows.filter((r) => p.on[r.name]).map((r) => [r.name, p.of[r.name]])); if (S.checking) { p.why = 'A check is running. Stop it or wait.'; return emit(); } if (!Object.keys(P).length) { p.why = 'Tick at least one dimension.'; return emit(); } if (of() === 'modal' && !reach(p.keep)) { p.why = 'Type the frequency it must reach.'; return emit(); }
    act.chartStop(); S.checking = { state: 'queued', label: 'Queued', share: 0, seconds: 0 }; emit(); const r = await ask('/lightest', { params: P, round: Object.fromEntries(S.rows.filter((r) => p.on[r.name] && rounds(p, r)[2]).map((r) => [r.name, sizesOf(r, rounds(p, r)[2], p.of[r.name])])), limits: sent(p.keep) }, { quiet: true }); if (r.ok) { p.why = ''; S.lightest = p; S.b.solve = { mode: 'size', state: 'running' }; S.b.size = null; return emit(); } S.checking = null; p.why = r.data?.error || 'It could not start.'; emit();
  },
  chartDim(name) { act.chartStop(); const r = rowOf(name); S.chart = { pid: S.pid, dim: name, of: [r.min, r.max], pts: [], why: '' }; emit(); },
  chartOf(dim) { if (S.chart?.pid !== S.pid || S.chart.dim !== dim) act.chartDim(dim); S.typing = null; act.jump('chart'); },
  chartTo(_, i, text) { act.chartStop(); const c = chart(); [c.of, c.why] = end(rowOf(c.dim), c.of, +i, text); if (!c.why) c.pts = []; emit(); },
  chartStop() { if (S.chart) S.chart.busy = false; emit(); },
  chartUse(v) { act.setDim(chart().dim, +v); },
  async chartDraw() {
    const old = chart(), r = rowOf(old.dim), [a, b] = old.of, n = 7, G = buyable(r, old.of), V = [...new Set([...Array(n).keys()].map((i) => (i && i < n - 1 && G.length > 2 ? G.reduce((x, y) => (Math.abs(y - (a + (b - a) * i / (n - 1))) < Math.abs(x - (a + (b - a) * i / (n - 1))) ? y : x)) : +(a + (b - a) * i / (n - 1)).toPrecision(6))))].sort((x, y) => x - y), c = S.chart = { ...old, pts: [], why: '', busy: true, n: V.length, key: others(old.dim), by: 0 }; emit();
    const last = checkOf(r.name); if (last) { const q = await ask('/try', { params: { [r.name]: last.dims[r.name] } }, { quiet: true }); if (S.chart !== c || !c.busy) return; const f = last.sf / (q.ok && q.data.sf); if (f > 0.5 && f < 2) c.by = f; }   // how far the quick value is off where the check knows it
    for (const v of V) {
      const q = await ask('/try', { params: { [r.name]: v } }, { quiet: true }); if (S.chart !== c || !c.busy) return; if (!q.ok) { c.why = q.data?.error || 'It could not be solved.'; break; }
      c.pts.push({ v, sf: q.data.sf && q.data.sf * (c.by || 1), kg: q.data.mass_kg, why: q.data.error }); emit();
    }
    c.busy = false; if (!c.why && c.pts.length && c.pts.every((p) => p.why)) c.why = c.pts[0].why; emit();
  },
});
