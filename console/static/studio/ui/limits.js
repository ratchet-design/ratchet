// "Change the sizes" with more to keep than the safety factor: how far the part may move, or what a saved probe reads (setup.optimize.limits). Offered is only what the setup on screen can answer; a limit that runs a second setup file is the AI's.
import { S, numbers } from '../store.js';
import { setup } from '../view/pick.js';
import { into, out, typed, unit, POINT } from '../units.js';
import { rigidModes } from '../../fea-model.js';
import { unitFor as unitOf } from '../known.js'; import { sagOf } from '../runs.js';
import { pretty, fmt } from '../items.js';
import { esc } from './dom.js';
import { line } from './card.js';
import { plainProbe } from './tree.js';

const whole = (p) => p.field === 'U' && (p.comp || 'umag') === 'umag' && p.region === 'ALL' && p.reduce === 'max' && !('step' in p), set = () => setup()?.optimize?.limits || [];
const unitFor = (p) => (p.hz ? 'Hz' : unitOf(p)), text = (p, v) => (v == null ? '' : fmt(+out(v, unitFor(p)).toPrecision(5)));
function rows() {   // [key, what it reads, its name]: the deflection of the whole part always, its key is '' because a search may save the probe that reads it
  const s = setup(); if (s?.analysis === 'modal') { const f = `f${rigidModes(S.b?.results) + 1}`; return [[f, { hz: true }, 'First frequency', f]]; }   // a part nothing holds moves as a whole first
  if (s?.analysis === 'buckle') return []; const P = Object.entries(s?.probes || {}), d = P.find(([, p]) => whole(p)), mine = (n) => set().some((l) => !l.setup && l.probe === n);
  return [['', d?.[1] || { field: 'U' }, 'Deflection', d?.[0] || ''], ...P.filter(([n, p]) => n !== d?.[0] && unitFor(p) && (n !== s.criteria?.stress_probe || mine(n))).map(([n, p]) => [n, p, plainProbe(n, p, s), n])];
}
export const start = () => { const K = kept(), top = sagOf(setup())?.max; if (top != null && setup().analysis !== 'modal' && setup().analysis !== 'buckle') K[''] = [K['']?.[0] ?? null, Math.min(K['']?.[1] ?? Infinity, top)]; return K; };   // what "Pass when" allows holds here too
const kept = () => Object.fromEntries(set().filter((l) => !l.setup).map((l) => [rows().find((r) => r[3] === l.probe)?.[0] ?? l.probe, [l.min ?? null, l.max ?? null]]));   // what the setup has now
export const sent = (keep) => rows().filter(([n]) => keep[n]?.some((v) => v != null)).map(([n, , , probe]) => ({ probe, ...(keep[n][0] != null ? { min: keep[n][0] } : {}), ...(keep[n][1] != null ? { max: keep[n][1] } : {}) }));
// Natural frequencies: the one wish there is, how fast it must swing at least
export const reach = (keep) => keep[rows()[0][0]]?.[0] ?? null;
export const swings = () => numbers().probes?.[rows()[0][0]] ?? null;
export const reachRow = (keep) => { const [n] = rows()[0]; return line('At least', 'How fast the part must swing by itself, its first frequency', `<span class="inp"><input class="mono" id="keep-${n}-0" value="${reach(keep) ?? ''}" inputmode="decimal" data-change="keepTo:${n}:0" aria-label="First frequency at least" autocomplete="off"><i>Hz</i></span>`); };
export function typedLimit(keep, n, i, t) {   // -> why it cannot be used, or ''
  const [, p, name] = rows().find((r) => r[0] === n), [u] = unit(unitFor(p)), x = typed(t, u); if (x.why) return x.why === POINT ? x.why : `Type a number for ${name}, or leave it empty.`; const next = [...(keep[n] || [null, null])]; next[i] = x.v == null ? null : into(x.v, unitFor(p)); if (p.hz && next[i] != null && next[i] <= 0) return 'A frequency is above 0 Hz.';
  if (next[0] != null && next[1] != null && next[0] > next[1]) return `${name} needs a range from a smaller to a larger value.`; keep[n] = next; return '';
}
export function limitRows(keep) {
  if (!rows().length || rows()[0][1].hz) return ''; const now = numbers().probes || {}, box = (n, p, name, i) => `<span class="inp"><input class="mono" id="keep-${esc(n)}-${i}" value="${text(p, keep[n]?.[i])}" placeholder="any" inputmode="decimal" data-change="keepTo:${esc(n)}:${i}" aria-label="${esc(name)} ${i ? 'at most' : 'at least'}" autocomplete="off"><i>${i ? esc(unit(unitFor(p))[0]) : 'to'}</i></span>`, ai = set().filter((l) => l.setup);
  return '<p class="mut">What else must stay in a range. Empty: no limit.</p>' + rows().map(([n, p, name, probe]) => `<div class="may"><label title="${esc(name)}${Number.isFinite(now[probe]) ? `, now ${text(p, +now[probe].toPrecision(3))} ${esc(unit(unitFor(p))[0])}` : ''}"><span>${esc(name)}</span></label><span class="rng">${box(n, p, name, 0)}${box(n, p, name, 1)}</span></div>`).join('') + (ai.length ? `<p class="mut">Your AI also set ${ai.length === 1 ? 'a limit' : `${ai.length} limits`} on ${esc(ai.map((l) => pretty(l.probe)).join(', '))} in a second setup. ${ai.length === 1 ? 'It stays' : 'They stay'}.</p>` : '');
}
// what the shape it found reads there
export const limitFacts = (R) => (R.constraints || []).filter((c) => c.source === 'limits').flatMap((c) => { const n = c.name.replace(/ \((min|max)\)$/, ''), r = rows().find((x) => x[3] === n), v = R.best?.values?.[c.name]; return r && v != null ? [[r[2], text(r[1], +v.toPrecision(4)), unit(unitFor(r[1]))[0]]] : []; });
