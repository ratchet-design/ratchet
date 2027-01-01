// A probe held against a known value: what the last check said about it, on the card of the probe and on one card for all of them.
import { S, numbers, inCase } from '../store.js';
import { setup } from '../view/pick.js';
import { dirty } from '../setup.js';
import { out, show, unit } from '../units.js';
import { probeLabel } from '../../fea-model.js';
import { unitFor } from '../known.js';
import { pretty, fmt } from '../items.js';
import { card, facts, btn } from './card.js';
import { num, esc } from './dom.js';

const held = () => (S.b?.results && numbers().level === 'checked' ? S.b.results.checks || [] : []), all = () => held().filter((c) => c.max == null), P = (n) => setup()?.probes?.[n];
export const failedKnown = () => all().find((c) => c.pass === false) || null;
const val = (c, v) => { const p = P(c.probe), k = unitFor(p); return ['stress', 'len', 'force'].includes(k) ? [show(v, k, k === 'len' ? 3 : 1).replace('-', '−'), unit(k)[0]] : [fmt(+out(v, k).toPrecision(4)), unit(k)[0]]; };
// A limit, such as how far the part may move: the one that is broken the most, else the one that is closest
export const sag = () => held().filter((c) => c.max != null).sort((a, b) => b.fea / b.max - a.fea / a.max)[0] || null;
export const failedSag = () => { const c = sag(); return c?.pass === false ? c : null; };
const read = (c) => { const k = unitFor({ field: c.field }), [u] = unit(k), top = +out(c.max, k).toPrecision(5); let d = 3, v = out(c.fea, k); while (d < 7 && c.pass === false && +v.toPrecision(d) <= top) d += 1; return [fmt(+v.toPrecision(d)), fmt(top), u]; };   // 0.2004 over 0.2 never reads as 0.2 over 0.2
export const sagShort = (c) => { const [v, , u] = read(c); return `${c.field === 'U' ? 'Deflection' : name(c.probe)} ${v} ${u}`.trim(); };
export const sagWords = (c) => { const [v, top, u] = read(c), at = c.step && (setup()?.steps?.length || 0) > 1 ? ` in ${inCase(c.step)}` : ''; return `${c.pass === false && c.field === 'U' ? 'It moves too far: ' : `${c.field === 'U' ? 'It moves' : `${name(c.probe)} is`} `}${v} ${u}${at}, allowed ${top} ${u}.`; };
const name = (n) => (P(n) ? probeLabel(n, P(n), setup()) : pretty(n)), off = (c) => `${num(Math.abs(c.err_pct), 1)} %`;
const said = (c) => (c.pass == null ? /rigid-body/.test(c.note || '') ? 'Not compared: with no support this shape only floats.' : 'Not compared: the setup changed since this value was worked out.' : c.pass ? `Agrees: ${off(c)} apart, ${num(c.tol_pct, c.tol_pct % 1 ? 1 : 0)} % allowed.` : `Does not agree: ${off(c)} apart, ${num(c.tol_pct, c.tol_pct % 1 ? 1 : 0)} % allowed.`);
export const knownFail = (c) => `${name(c.probe)} is ${val(c, c.fea).join(' ').trim()}, but should be ${val(c, c.target).join(' ').trim()}. ${off(c)} apart, ${num(c.tol_pct, c.tol_pct % 1 ? 1 : 0)} % is allowed.`;
export function knownWords(id) {   // under the fields of a probe
  if (dirty()) return ''; const n = id.slice(6), L = all().filter((x) => x.probe === n), old = L.some((c) => c.pass == null && !/rigid-body/.test(c.note || '')); if (!L.length || !setup()?.checks?.some((x) => x.probe === n)) return '';
  return L.map((c) => `<p class="${c.pass === false ? 'no' : 'mut'}">${L.length > 1 ? `Against ${esc(val(c, c.target).join(' ').trim())}: the` : 'The'} check found ${esc(val(c, c.fea).join(' ').trim())}. ${esc(said(c))}</p>`).join('') + (old ? btn('The value still holds', `stillHolds:${id}`) : '');
}
export const knownCard = () => card('criteria', 'Known values', all().map((c) => `<h4>${esc(name(c.probe))}</h4>` + facts([['The check', ...val(c, c.fea)], ['Should be', ...val(c, c.target)]]) + `<p class="${c.pass === false ? 'no' : 'mut'}">${esc(said(c))}${c.source ? ` Source: ${esc(c.source)}.` : ''}</p>${P(c.probe) ? btn('Change', `jump:probe/${c.probe}`) : ''}`).join(''));
