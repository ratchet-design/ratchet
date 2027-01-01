// The values read with the Probe at single points: they stay with the part when the page is closed, each can be taken away, and all go out as a table.
import { S, act, emit, keep, kept, isFrame } from './store.js';
import { hold } from './surface.js';
import { field } from './ui/readout.js';
import { unit } from './units.js'; import { num } from './ui/dom.js'; import { KEY, markOf, topped } from './probed.js';

const NAMES = ['stress', 'sf', 's1', 'umag', 'ux', 'uy', 'uz', 'T', 'peeq', 'contact', 'amag', 'fatigue_n', 'fdm_n'];
export const slim = (L) => L.filter((p) => p.at && p.n).map((p) => ({ body: p.body, face: p.face, at: p.at, n: p.n }));
export const back = (L) => (Array.isArray(L) ? L : []).filter((p) => p?.at?.length === 3 && p.n?.length === 3 && p.at.every(Number.isFinite)).map((p) => ({ ...p, tri: [0, 0, 0], w: [1, 0, 0], mesh: null }));   // the triangle is looked up again (surface.js hold): it means something in one mesh only
const save = () => { keep(`probes:${S.pid}`, slim(S.probes)); forReport(); };
// The table for the report: only what was read from the check, and from one moment of it
export function forReport() {
  if (S.sees !== 'checked' || !S.b?.results) return; const one = !(S.M?.frames?.length > 1) && !isFrame() && !S.b.setup_stale && S.probes.length;
  try { if (one) localStorage.setItem(KEY(S.pid), JSON.stringify({ mark: markOf(S.b.results), rows: pinTable(['stress', 'sf', 'umag', 'T', 'fatigue_n', 'fdm_n'], num) })); else localStorage.removeItem(KEY(S.pid)); } catch { /* storage blocked: the report has no probes */ }
}
export const pinsBack = () => { S.probes = back(kept(`probes:${S.pid}`, [])); };
export const addPin = (p) => { hold(p, S.M); S.probes = [...S.probes, p]; save(); };
const text = (v) => (Number.isFinite(v) ? String(+v.toPrecision(6)) : '');
// [[head], [row], …]: where each probe is, and every field the model has there
// say: rounds a value as the page does; without it all digits go out
export function pinTable(names = NAMES, say = null) {
  const [L, m] = unit('len'), P = S.probes.map((p) => ({ p, at: hold(p, S.M), b: S.M?.bodies.find((b) => b.id === p.body) })), K = names.filter((k) => P.some((q) => q.b?.fields[k])), many = new Set(S.probes.map((p) => p.body)).size > 1;
  return [['Probe', ...(many ? ['Part'] : []), 'Face', `X (${L})`, `Y (${L})`, `Z (${L})`, ...K.map((k) => { const [n, u] = field(k); return `${n}${u ? ` (${u})` : ''}`; })],
    ...P.map(({ p, at, b }, i) => [i + 1, ...(many ? [p.body] : []), p.face > 0 ? p.face : '', ...(at || [NaN, NaN, NaN]).map((x) => (say ? say(x * m, unit('len')[2] || 1) : text(x * m))), ...K.map((k) => { const F = b?.fields[k], [, , dp, f, zero] = field(k), v = F && at ? p.tri.reduce((s, j, q) => s + F[j] * p.w[q], 0) * f + zero : NaN; return !Number.isFinite(v) ? '' : topped(k, v) ? 'over 10' : say ? say(v, dp) : text(v); })])];
}
Object.assign(act, {
  dropProbes() { S.probes = []; save(); emit(); },
  dropProbe(i) { S.probes = S.probes.filter((_, k) => k !== +i); save(); emit(); },
  copyProbes() { return act.copyText(`${S.sees === 'checked' ? '' : 'Estimate, not checked\n'}${pinTable().map((r) => r.join('\t')).join('\n')}`, 'Copied. Paste it into a spreadsheet.'); },
  copyNumbers() {   // the list of the results as it stands, with the verdict on top
    const T = (e) => e?.textContent.replace(/\s+/g, ' ').trim() || '', out = [[document.title.replace(/ – Ratchet$/, '')], [T(document.querySelector('#chip'))]];
    for (const e of document.querySelectorAll('#tree .hd h2, #tree .row')) { if (e.nodeName === 'H2') { const u = T(e.parentNode.querySelector('.unit')); out.push([], [T(e) + (u ? ` (${u})` : '')]); } else if (e.querySelector('.v')) out.push([T(e.querySelector('.nm')), T(e.querySelector('.v'))]); }
    return act.copyText(out.filter((r, i) => !(r.length === 1 && i > 1 && (out[i + 1] === undefined || out[i + 1].length === 0))).map((r) => r.join('\t')).join('\n').replace(/\n{3,}/g, '\n\n'), 'Copied. Paste it into a spreadsheet.');
  },
});
