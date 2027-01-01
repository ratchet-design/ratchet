// The direction a printed part is built in: one control on two cards, "Print layers" under Setup and "Made by" under Make. Where it comes from is said on both.
import { S, act, emit, ask, readPart } from '../store.js';
import { setup } from '../view/pick.js';
import { dirty } from '../setup.js';
import * as api from '../api.js';
import { typed } from '../units.js';
import { layered, wayOf, isGuess } from '../layers.js';
import { DIRS, wayOpts, line, btn } from './card.js';
import { row } from './tree.js';
import { esc, num } from './dom.js';

const P = () => S.b?.print || {}, FROM = { ai: 'Your AI chose this direction when it looked at how the part is made.', brief: 'This direction was chosen for the part.', setup: 'The check of the print layers and the check of how it is made both use it.', default: 'Nobody chose a direction yet, so the layers are taken to stack up along +Z.' };
export const prints = () => String(S.b?.make?.process || '').startsWith('am_') && !!S.b.make.chosen;
// an AI can set one for each check. The page never has two: it asks which one counts
const two = () => { const p = P(); return p.other && !dirty() ? `<p class="no">Two directions are set. The check of how it is made uses ${esc(wayOf(p.build_dir))}, the check of the print layers ${esc(wayOf(p.other))}. The part is built in one of them.</p><div class="bt">${[p.build_dir, p.other].map((v) => btn(`Use ${wayOf(v)} for both`, `printDir:${v.join()}`)).join('')}</div>` : ''; };
const from = () => (P().other || dirty() ? '' : `<p class="mut">${FROM[P().source] || ''}</p>`);

export const short = (v) => { const t = wayOf(v); return t.length < 3 ? t : 'own'; };   // three numbers do not fit in a row
export const layerRow = () => { const s = setup(); if (s?.fdm) return row('fdm', 'criteria', 'Print layers', `≥ ${s.fdm.sf_required ?? 1.5}, ${short(s.fdm.build_dir || [0, 0, 1])}`, { cls: P().other ? 'fail' : '' }); return s && layered(s) && !s.shell && (prints() || s.material?.z_strength_MPa) ? row('fdm', 'criteria', 'Print layers', 'not checked') : ''; };
export const layerWords = () => {   // under the fields of the card "Print layers"
  const s = setup(); if (!s?.fdm) return '<p class="mut">A printed part breaks more easily between its layers than along them. This check gives that its own safety factor.</p>'; const f = P().z_factor ?? 0.5;
  return two() + from() + (isGuess(s, f) ? `<p class="mut">The strength across the layers is assumed: ${num(f * 100, 0)} % of what the material holds along them. Type a tested value when you have one.</p>` : '');
};
export const printFields = () => {   // on the card "Made by"
  if (!prints()) return ''; const v = P().build_dir || [0, 0, 1], l = Math.hypot(...v), hit = !S.vown.print && DIRS.find(([o]) => o.split(',').every((x, i) => Math.abs(x - v[i] / l) < 1e-3));
  return line('Layers stack', 'The direction the layers stack in, one on top of the other. The check of the print layers uses the same one', `<select id="pdir" data-change="printDir" aria-label="Layers stack">${wayOpts(DIRS, hit)}</select>`)
    + (hit ? '' : line('X, Y, Z', 'The direction the layers stack in', `<span class="xyz">${[0, 1, 2].map((i) => `<input class="mono" id="pdir-${i}" value="${+(+v[i]).toFixed(4)}" inputmode="decimal" data-change="printAxis:${i}" aria-label="Layers stack ${'XYZ'[i]}" autocomplete="off">`).join('')}</span>`))
    + line('Supports', 'Whether steep overhangs may be held up while it prints. They are cut off afterwards', `<label class="ck"><input type="checkbox" id="psup" data-change="printSupports" ${P().supports ? 'checked' : ''}>${P().supports ? 'Allowed' : 'None'}</label>`) + two() + from() + (layerRow() ? `<button type="button" class="tx" data-do="jump:fdm">${setup().fdm ? 'Strength of the print layers' : 'Check the strength of the print layers'}</button>` : '');
};
// saved, then judged by both checks again: the layers from the stresses the last check kept, the overhangs right away
async function put(body) { const judge = S.b.setup?.fdm && body.build_dir && (S.checked || S.judging), r = await ask('/brief', body); if (!r.ok) return; delete S.vown.print; await readPart(); if (judge && !S.checking) act.check('full', true); else await act.lookMade(); }
Object.assign(act, {
  printDir(v) { if (v === 'own') { S.vown.print = true; return emit(); } return put({ build_dir: v.split(',').map(Number) }); },
  printAxis(i, t) { const { v, why } = typed(t), d = [...P().build_dir]; if (why || v == null) return act.say(why || 'Type a number.'); d[+i] = v; if (!d.some((x) => x)) return act.say('A direction needs one number that is not 0.'); return put({ build_dir: d }).then(() => { S.vown.print = true; emit(); }); },
  printSupports(on) { return put({ supports: on }); },
  async lookMade() { const d = S.b.make?.chosen && S.b.cad_step && !S.checking ? await ask('/dfm', {}, { quiet: true }) : null; if (d && !d.ok && d.status !== 409) act.say(api.why(d)); return readPart(); },   // how it is made is looked at right away; while a check runs, that check does it at its end
});
