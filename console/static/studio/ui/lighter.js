// "Make it lighter" has two ways, each a card: "Change the sizes" (sizes.js) and here "Cut material away": how much of the part to keep, the faces to leave alone, how it is made, and Start. Afterwards: what came out of it.
import { S, act, ask, emit, numbers, an, isFrame, lightening, LIGHTER } from '../store.js';
import { bounds } from '../surface.js';
import { setup, facesOf, faceName, thinAxis } from '../view/pick.js';
import { fmt, allLoads } from '../items.js';
import { card, facts, line, btn } from './card.js';
import { PROCESS } from './make.js';
import { mass, unit, typed } from '../units.js';
import { icon, num, esc, wrongText } from './dom.js';
import { userWhy } from '../../runstatus.js';
const weight = (kg) => { const [v, u, dp] = mass(kg); return [num(v, dp), u]; };

// The two ways, on top of both cards. A part without dimensions has only one
export const ways = (at) => (S.rows.length ? `<div class="ways"><span role="group" aria-label="${LIGHTER}">${[['lightest', 'Change the sizes'], ['topo', 'Cut material away']].map(([id, t]) => `<button type="button" class="tb ${id === at ? 'on' : ''}" data-do="jump:${id}" aria-pressed="${id === at}">${t}</button>`).join('')}</span></div>` : '');
const MADE = ['profile_2d', 'cnc_3axis', 'turning', 'mill_turn', 'sheet_metal', 'am_fdm', 'am_sla', 'am_sls', 'am_metal'], prints = (p) => p.startsWith('am_');
const DO = /^(Remove material: keep|Topology optimisation started)/;   // the step that starts it (studio.py, mcp_server.py)
// Symmetry the new shape keeps: a mirror, or a piece that repeats around an axis. A machined part is cut along one axis: it can only repeat around that one, and only mirror across the others.
const symOf = (T) => (T.cyclic ? `cyclic:${T.cyclic.axis}` : T.mirror ? (Array.isArray(T.mirror) && T.mirror.length !== 1 ? 'own' : `mirror:${[T.mirror].flat()[0].axis}`) : '');
const syms = (p) => [['', 'None'], ...(p.sym === 'own' ? [['own', 'As set up']] : []), ...['x', 'y', 'z'].filter((a) => prints(p.process) || a !== p.axis).map((a) => [`mirror:${a}`, `Mirrored across ${a.toUpperCase()}`]), ...['x', 'y', 'z'].filter((a) => prints(p.process) || a === p.axis).map((a) => [`cyclic:${a}`, `Repeats around ${a.toUpperCase()}`])];
function symBlock(p) {
  const { mirror, cyclic } = p.rest, [kind, a] = p.sym.split(':'), mid = (bounds(S.M)?.mid || [0, 0, 0]).map((x) => +x.toFixed(4)); if (p.sym === 'own') return { mirror }; if (!kind) return {};
  if (kind === 'mirror') return { mirror: p.sym === symOf({ mirror }) ? mirror : { axis: a, at: mid['xyz'.indexOf(a)] } }; return { cyclic: { ...(cyclic?.axis === a ? cyclic : { axis: a, center: mid }), n: p.n } };
}
// what the card shows: what you typed, else what the last run was asked for
function plan() {
  if (S.lighter?.pid === S.pid) return S.lighter; const T = setup()?.topology || {}, p = S.b.make?.process;
  return S.lighter = { pid: S.pid, share: Math.round((T.volume_fraction || 0.5) * 1000) / 10, keep: T.keep || [], process: MADE.includes(p) ? p : 'cnc_3axis', axis: T.extrude || 'xyz'[thinAxis()], rest: T, sym: symOf(T), n: T.cyclic?.n || 4, filter: T.filter_mm ?? '', iter: T.max_iter ?? '', rough: !!T.coarse_start };
}
const block = (p) => { const { extrude, keep, filter_mm, max_iter, mirror, cyclic, coarse_start, ...rest } = p.rest; return { ...rest, ...symBlock(p), volume_fraction: p.share / 100, ...(p.keep.length ? { keep: p.keep } : {}), ...(prints(p.process) ? {} : { extrude: p.axis }), ...(p.filter ? { filter_mm: p.filter } : {}), ...(p.iter ? { max_iter: p.iter } : {}), ...(p.rough ? { coarse_start: true } : {}) }; };
const keepFaces = (p) => p.keep.flatMap((k) => (typeof k === 'string' ? facesOf(k) : k.faces || []));
const keepWords = (p) => { const F = keepFaces(p); return F.length ? `${F.slice(0, 3).map(faceName).join(', ')}${F.length > 3 ? ` +${F.length - 3}` : ''}` : p.keep.length ? p.keep.map((k) => (typeof k === 'string' ? k : 'A region')).join(', ') : 'Pick faces'; };

const before = () => { const i = S.inEffect.findLastIndex((id) => DO.test(S.events.get(id)?.what)); return i < 0 ? null : S.inEffect[i - 1] || 0; };   // the step the material was taken from; a run that was stopped before it is no such step
const box = (id, value, todo, unit, hold = '') => `<span class="inp"><input class="mono" id="${id}" value="${esc(value)}" inputmode="decimal" data-change="${todo}" placeholder="${hold}" autocomplete="off"><i>${unit}</i></span>`;
const select = (id, todo, label, opts, on) => `<select id="${id}" data-change="${todo}" aria-label="${label}">${opts.map(([v, t]) => `<option value="${v}" ${v === on ? 'selected' : ''}>${esc(t)}</option>`).join('')}</select>`;

function came() {   // the part on screen is a lighter one
  const t = S.b.topo || {}, was = t.domain_mass_kg, now = t.built_mass_kg ?? S.b.props?.mass_kg, warn = S.b.recon?.warnings || [], back = before();
  return card('lighter', 'Material removed', ways('topo') + facts([['Kept', num((t.built_volume_fraction ?? t.volume_fraction) * 100, 1), '%'], t.volume_fraction_target && ['Asked for', num(t.volume_fraction_target * 100, 1), '%'], now && ['Weighs', ...weight(now)], was && ['Weighed', ...weight(was)], t.compliance_ratio && ['Bends more by', num((t.compliance_ratio - 1) * 100, 0), '%'], t.iterations && ['Rounds', num(t.iterations)]])
    + (warn.length ? `<button type="button" class="fold" data-do="toggle:moreFields" aria-expanded="${!!S.moreFields}">${icon(S.moreFields ? 'down' : 'right')}From the rebuild</button>${!S.moreFields ? '' : warn.slice(0, 6).map((w) => `<p class="mut">${esc(w[0].toUpperCase() + w.slice(1))}.</p>`).join('')}` : ''), back != null ? btn('Go back', `goTo:${back}`) : '');
}
function never() {   // the loads it cannot work with (contract.py), said before anything starts
  const has = (...T) => allLoads(setup()).some((l) => T.includes(l.type) && !l.suppressed);
  return has('gravity', 'centrifugal') ? `Not possible with own weight or rotation: the load would not follow the shape.${S.rows.length ? ' Try “Change the sizes”.' : ''}` : has('move') ? 'Not possible with a support that moves: the weakest shape would look like the best.' : '';
}
export function lighterCard() {
  if (lightening()) return card('lighter', LIGHTER, ways('topo') + '<p>Removing material, then checking the new shape. Stop brings your part back.</p>');
  if (S.b.lighter) return came();
  if (isFrame() || !['static', 'fatigue'].includes(an().id)) return card('lighter', LIGHTER, ways('topo') + '<p>Works only with Static stress. Switch the analysis first.</p>');
  if (never()) return card('lighter', LIGHTER, ways('topo') + `<p>${never()}</p>`);
  if (numbers().level !== 'checked') return card('lighter', LIGHTER, ways('topo') + '<p>Removes what carries little load. It starts from a checked result.</p>', S.checking ? '<p class="mut">Start here when the check has ended.</p>' : btn('Check this shape first', 'check', 'go'));
  const p = plan(), last = S.b.solve, axis = ['x', 'y', 'z'].map((a) => [a, a.toUpperCase()]);
  const kg = S.b.props?.mass_kg ?? numbers().mass; return card('lighter', LIGHTER, ways('topo') + `<p id="l-saves">Removes material where the stress is low${kg > 0 ? `: about ${weight(kg * p.share / 100).join(' ')} instead of ${weight(kg).join(' ')}` : ''}.</p>` + line('Keep', 'The share of the material that stays', box('l-share', fmt(p.share), 'lightSet:share', '%'))
    + line('Leave alone', 'Faces that keep their material. Those with a support or load always do', `<button type="button" class="facesb" data-do="lightFaces">${esc(keepWords(p))}</button>`)
    + line('Made by', 'Decides which shapes are allowed', select('l-process', 'lightSet:process', 'Made by', MADE.map((x) => [x, PROCESS[x]]), p.process))
    + (prints(p.process) ? '' : line('Cut through', 'Holes and pockets go straight through in this direction', select('l-axis', 'lightSet:axis', 'Cut through along', axis.map(([a, t]) => [a, `Along ${t}`]), p.axis)))
    + `<button type="button" class="fold" data-do="toggle:moreFields" aria-expanded="${!!S.moreFields}">${icon(S.moreFields ? 'down' : 'right')}Symmetry and limits</button>` + (S.moreFields ? line('Symmetry', 'Both sides, or every piece around the middle, get the same shape', select('l-sym', 'lightSet:sym', 'Symmetry', syms(p), p.sym)) + (p.sym.startsWith('cyclic') ? line('Pieces', 'How many times it repeats in one turn, 2 to 64', box('l-n', p.n, 'lightSet:n', '')) : '') + line('Thinnest rib', 'Ribs thinner than about this are removed', box('l-filter', p.filter && fmt(p.filter * unit('len')[1]), 'lightSet:filter', unit('len')[0], 'auto')) + line('Most rounds', 'Stops after this many rounds, 1 to 200', box('l-iter', p.iter, 'lightSet:iter', '', '120')) + (S.b.results?.solver?.ran === 'external' ? line('Start rough', 'Searches on larger elements first. Saves time on a fine mesh', `<label class="ck"><input type="checkbox" id="l-rough" data-change="lightSet:rough" ${p.rough ? 'checked' : ''}></label>`) : '') : '')
    + `<p class="mut">Takes several minutes, then checks the new shape.${S.rows.length ? ' It keeps only rib sizes as dimensions; Undo brings yours back.' : ''}</p>${!S.rows.length && S.b.can_upload_step ? '<p class="mut">To search for the lightest thickness instead, click a face and change it once.</p>' : ''}` + (p.why || (last?.mode === 'topology' && last.state === 'failed') ? `<p class="no" role="alert">${esc(p.why || userWhy(last.msg))}</p>` : ''),
    btn('Start', 'lightStart', 'go'));
}

Object.assign(act, {
  lightSet(key, v) {
    const p = plan(); p.why = ''; if (key === 'rough') { p.rough = v; return emit(); } if (key === 'process' || key === 'axis' || key === 'sym') { p[key] = v; if (!syms(p).some(([x]) => x === p.sym)) p.sym = ''; return emit(); } const { v: n, why } = typed(v), t = n != null;
    if (why) p.why = why; else if (key === 'share') { if (n > 0 && n < 100) p.share = n; else p.why = 'Keep more than 0 % and less than 100 %.'; }
    else if (key === 'n') { if (n >= 2 && n <= 64) p.n = Math.round(n); else p.why = 'It repeats 2 to 64 times.'; }
    else if (!t) p[key] = ''; else if (key === 'filter' ? n > 0 : n >= 1 && n <= 200) p[key] = key === 'iter' ? Math.round(n) : +(n / unit('len')[1]).toPrecision(6); else p.why = key === 'filter' ? 'The thinnest rib is a size above 0.' : 'Rounds go from 1 to 200.';
    emit();
  },
  lightFaces() { const p = plan(), sel = S.sel; S.face = null; S.tool = 'select'; S.picking = { kind: 'topo_keep', name: 'Leave alone', faces: keepFaces(p), on: (r) => { p.keep = r ? [r] : []; S.sel = sel; } }; emit(); },
  async lightStart() {
    const p = plan(); p.why ||= wrongText(); if (p.why) return emit(); if (S.checking) { p.why = 'A check is running. Stop it or wait.'; return emit(); } S.checking = { state: 'queued', label: 'Queued', share: 0, seconds: 0 }; emit();
    const r = await ask('/lighten', { topology: block(p), process: p.process }, { quiet: true }); if (r.ok) { S.lighter = null; return; } S.checking = null; p.why = r.data?.error || 'It could not start.'; emit();
  },
});
