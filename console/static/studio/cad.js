// The link to a CAD program: the part that is open in SOLIDWORKS, or a Part Studio in Onshape, gives this part its shape; a dimension changed here is set there. The routes are in cadlink.py.
// A program that is not running or not set up is a plain sentence, never an error. Each change takes seconds, so it is sent when its field is left.
import { S, act, emit } from './store.js';
import * as api from './api.js';
import { fresh } from './more.js';
import { cadSays } from './open.js';
import { card, btn, line } from './ui/card.js';
import { row, views } from './ui/tree.js';
import { esc, num } from './ui/dom.js';
import { show, say, typed, unit } from './units.js';
const C = S.cad = { links: null, asking: false, busy: '', bad: '', url: null };   // links: what the programs said last
const link = () => S.b?.cad || null, kindOf = (d) => (d.unit === 'mm' ? 'len' : d.unit), there = (cad) => C.links?.find((l) => l.cad === cad);
const inFront = () => { const l = link(), o = there('solidworks')?.open; return l?.cad === 'solidworks' && o && o.document === l.document ? o : null; };
const far = (a, b, t) => Math.abs(a - b) > t, bulk = () => { const a = inFront()?.volume_mm3, b = S.b?.props?.volume_mm3; return a > 0 && b > 0 && far(a, b, 1e-4 * b); };
const moved = () => { const a = inFront()?.shape, b = link()?.shape; return bulk() || !!(a && b) && (far(a.volume_mm3, b.volume_mm3, 1e-6 * b.volume_mm3) || a.center_mm.some((v, i) => far(v, b.center_mm[i], 1e-4)) || a.inertia_mm2.some((v, i) => far(v, b.inertia_mm2[i], 1e-6 * v + 1e-3))); };   // its shape is not the one here: a hole that moved leaves the volume, not the centre of mass or the inertia
const dimsNow = () => JSON.stringify([link()?.dims.map((d) => d.value), link()?.behind]), blame = (t) => { C.bad = t; C.at = dimsNow(); };   // a refused value is said until the sizes are others, as after Undo
const undone = () => { const L = link(), B = Object.entries(L?.behind || {}); return B.length ? `You undid a change here. ${esc(L.cad_name)} goes back to ${esc(B.map(([n, v]) => `${n} = ${num(v, 3).replace(/\.?0+$/, '')}`).join(', '))} with your next change.` : ''; };
async function look() { if (C.asking) return; C.asking = true; const r = await api.get('/api/cad'); C.asking = false; if (r.ok) C.links = r.data.links; else C.links ||= []; emit(); }
const file = (o) => o.document.split(/[\\/]/).pop();
const address = (l) => line('Address', 'Link of the Onshape Part Studio', `<span class="inp"><input id="cad-url" type="url" value="${esc(C.url ?? (link()?.url || l?.url || ''))}" placeholder="https://cad.onshape.com/…" data-change="cadUrl" autocomplete="off"></span>`);

function state(L) {   // the program of a linked part: is the part open there, and is its shape another one
  const l = there(L.cad), o = l?.open, go = (t, cls = '') => `<div class="bt">${btn(t, `cadTake:${L.cad}`, cls)}</div>`; if (!C.links) return `<p class="mut">Asking ${esc(L.cad_name)}.</p>`; if (!l?.connected) return `<p class="mut">${esc(cadSays(l) || `${L.cad_name} did not answer.`)}</p>`;
  if (L.cad === 'onshape') return address(l) + go('Update shape'); if (!inFront()) return `<p class="mut">Another part is in front in ${esc(L.cad_name)}: ${esc(file(o))}.</p>${go(`Use ${o.name}`)}`;
  if (undone()) return `<p>${undone()}</p>${go('Update shape')}`;   // plain: it would bring the undone change back
  return moved() ? `<p>The shape in ${esc(L.cad_name)} has changed${bulk() ? `: ${say(o.volume_mm3, 'vol')} there, ${say(S.b.props.volume_mm3, 'vol')} here` : ', with the same volume'}.</p>${go('Update shape', 'go')}` : `<p class="mut">Open there${o.volume_mm3 ? link()?.shape && o.shape ? ', same shape' : ', same volume' : ''}.</p>${go('Update shape')}`;
}
const dim = (d, i) => { const k = kindOf(d), u = k === 'len' ? unit(k)[0] : d.unit; return d.settable ? line(d.label, d.label, `<span class="inp"><input class="mono" id="cad-${i}" value="${d.value == null ? '' : show(d.value, k, 3).replace(/,/g, '').replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '')}" inputmode="decimal" data-change="cadDim:${i}" autocomplete="off"><i>${esc(u)}</i></span>`) : line(d.label, d.why, `<span class="mono mut" title="${esc(d.why)}">${d.value == null ? 'calculated' : `${show(d.value, k, 2)} ${esc(u)}`}</span>`); };
function other(l) {   // a program this part is not linked to
  return `<h4>${esc(l.name)}</h4>` + (!l.connected ? `<p class="mut">${esc(cadSays(l))}</p>` : l.cad === 'onshape' ? address(l) + `<div class="bt">${btn('Use this shape', 'cadTake:onshape')}</div>` : `<p>${esc(file(l.open))} is open.</p><div class="bt">${btn('Use this shape', 'cadTake:solidworks')}</div>`);
}
export function cadCard() {
  const L = link(), end = C.busy ? `<p class="mut" role="status">${esc(C.busy)}</p>` : C.bad && C.at === dimsNow() ? `<p class="no" role="alert">${esc(C.bad)}</p>` : '';
  if (!L) return card('body', 'From a CAD program', `<p class="mut">The part open there replaces this shape. Supports and loads stay on the faces that remain.</p>${C.links ? C.links.map(other).join('') : '<p class="mut">Looking for open CAD programs.</p>'}${end}`);
  return card('body', `${L.name} from ${L.cad_name}`, state(L) + `<h4 style="margin: 12px 0 4px">Dimensions in ${esc(L.cad_name)}</h4>${L.dims.length ? L.dims.map(dim).join('') : '<p class="mut">No named dimensions.</p>'}`
    + (undone() && !(there(L.cad)?.connected && inFront()) ? `<p class="mut">${undone()}</p>` : '') + end + `<p class="mut">Ratchet does not save the file in ${esc(L.cad_name)}. Update shape drops the sizes you changed here.</p>`);
}
views.cad = () => { const L = link(); return L ? row('cad', 'body', `From ${L.cad_name}`, moved() ? 'changed' : '', { todo: 'cad', full: `${L.name} from ${L.cad_name}` }) : ''; };

let last = null;
function send(path, body, busy, done) {   // a size typed while the CAD program still works waits for its turn
  if (C.busy && path === '/cad/take') return; return last = Promise.resolve(last).catch(() => {}).then(() => post(path, body, busy, done));
}
async function post(path, body, busy, done) {
  C.busy = busy; blame(''); emit(); const r = await api.send(path, body); C.busy = ''; if (!r.ok) { blame(api.why(r)); return emit(); }
  await fresh(); act.say(done(S.b.cad)); look();
}
Object.assign(act, {
  cad() { act.setMode('shape'); S.pop = S.face = null; S.sel = S.sel === 'cad' ? null : 'cad'; C.bad = ''; C.url = null; emit(); if (S.sel) look(); },
  cadUrl(v) { C.url = v.trim(); },
  cadTake(cad) { const n = there(cad)?.name; return send('/cad/take', { cad, url: cad === 'onshape' ? C.url ?? (link()?.url || there(cad)?.url || '') : '' }, `Getting the shape from ${n}.`, () => `Shape updated from ${n}.`); },
  cadDim(i, text) {
    const L = link(), d = L?.dims[+i]; if (!d) return; const k = kindOf(d), [u, f] = k === 'len' ? unit(k) : [d.unit, 1], { v, why } = typed(text, u); if (v == null || Number.isNaN(v)) { blame(v == null ? `${d.label} needs a number.` : why); return emit(); }
    const x = +(v / f).toFixed(9); if (d.value != null && Math.abs(x - d.value) < 5e-4) { C.bad = ''; return emit(); }
    return send('/cad/dims', { params: { [d.name]: x } }, `${L.cad_name} is rebuilding with ${d.label} at ${text.trim()} ${u}.`, () => `${d.label} is ${text.trim()} ${u} now.`);
  },
});
addEventListener('focus', () => { if (S.sel === 'cad' || link()?.cad === 'solidworks') look(); });   // back from the CAD program: is the shape there another one by now
export const cadOpened = () => { if (link()?.cad === 'solidworks') look(); };
