// The Colours menu: your own ends of the colour scale, only what lies above a value, and a label at the lowest value. Kept for each result by itself, in mm and MPa, until the page closes.
import { S, act, emit, kept, keep } from './store.js';
import { field } from './ui/readout.js';
import { esc, num } from './ui/dom.js'; import { typed } from './units.js';

const own = () => ((S.ends ||= {})[S.show] ||= {}), plainField = () => !['sf', 'fatigue_n', 'fdm_n', 'worst_case'].includes(S.show);   // a safety factor has the ends its need gives it, and its own way to show what is weak
export const above = () => (plainField() && S.mode === 'results' && !S.compare ? S.ends?.[S.show]?.above ?? null : null);
// The scale of the page with the ends that were typed (ui/readout.js)
export function ownEnds(s) {
  const o = plainField() && S.ends?.[S.show]; if (!o || (o.from == null && o.to == null)) return s; const lo = o.from ?? Math.min(s.lo, o.to - 1e-9), hi = o.to ?? Math.max(s.hi, o.from + 1e-9);
  return { ...s, lo, hi, own: true, limit: false, all: false };
}
act.scaleEnd = (k, text) => {
  const [, u, , f, zero] = field(S.show), { v, why } = typed(text, u), o = own(), next = { ...o, [k]: v == null ? null : (v - zero) / f }; if (why) act.say(why); else if (next.from != null && next.to != null && next.from >= next.to) act.say('"To" must be above "From".'); else S.ends[S.show] = next; emit();
};
act.scaleBack = () => { S.ends[S.show] = {}; emit(); };
act.lowest = () => { S.lowest = !lowest(); keep('lowest', S.lowest); emit(); };
export const lowest = () => S.lowest ?? kept('lowest', false);
const said = (v) => { const [, , dp, f, zero] = field(S.show); return v == null ? '' : `${+(v * f + zero).toPrecision(Math.max(4, dp))}`; };
export function endsMenu(tick) {
  if (!plainField()) return ''; const o = S.ends?.[S.show] || {}, u = field(S.show)[1], row = (k, t) => `<label class="f"><span>${t}</span><span class="inp"><input class="mono" inputmode="decimal" value="${said(o[k])}" placeholder="${k === 'above' ? 'all' : 'auto'}" data-change="scaleEnd:${k}">${u ? `<i>${esc(u)}</i>` : ''}</span></label>`;
  return `<hr>${row('from', 'From')}${row('to', 'To')}${row('above', 'Only above')}${tick('Label the lowest', 'lowest', lowest())}`;
}
// What the scale says under it when it is not the one of the page (ui/readout.js)
export function endsCap(s) { const a = above(), u = field(S.show)[1]; return !s.own && a == null ? '' : `<span class="cap">${a != null ? `Only above ${said(a)}${u ? ` ${esc(u)}` : ''}.` : ''}${s.own ? ' Ends you chose.' : ''}<br><button type="button" class="tx" data-do="scaleBack">Reset</button></span>`; }
export function lowLabel(v, about) { const [, u, dp, f, zero] = field(S.show), x = v * f + zero, d = x ? Math.max(dp, Math.min(4, 1 - Math.floor(Math.log10(Math.abs(x))))) : dp; return lowest() && plainField() ? `Lowest ${about}${num(x, d)}${u ? ` ${esc(u)}` : ''}` : ''; }
