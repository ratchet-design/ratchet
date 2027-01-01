// The card "Thin sheet" under More: what was measured on the part, and the clicks that go with it. The rules are sheet.js, the measuring is sheet.py.
import { S, act, emit } from '../store.js';
import { ofViz } from '../surface.js';
import { setup, facesOf } from '../view/pick.js';
import { base } from '../setup.js';
import * as api from '../api.js';
import { say } from '../units.js';
import { addSheet, setSheet, isOff, otherSide, wishes, wrongSheet } from '../sheet.js';
import { btn } from './card.js';
import { row } from './tree.js';
import { esc } from './dom.js';

// { key, m }: the answer for the shape on file. Asked once per shape, when it is built, and only when somebody needs it
let have = { key: '', m: null };
async function ask(key) { const r = await api.get(`/api/parts/${encodeURIComponent(S.pid)}/sheet`); if (have.key !== key) return; have.m = r.ok ? { ...r.data, facesOf } : { why: 'The thickness could not be measured. Open the card again to try again.', again: true }; emit(); }
const result = () => (S.M?.solid ? S.sheetM : S.M);
// The result of a sheet has only the side that is calculated. While loads and supports are set the page draws the whole part, so its cut edges and its other side can be seen and picked
function whole() {
  const on = S.mode === 'loads' && !!setup()?.shell && !S.drag && !S.compare && ['live', 'checked'].includes(S.sees) && result()?.bodies.length === 1; if (!on) return back(); const m = measured(); if (!m?.shape) return;
  if (!m.M) { m.M = ofViz(m.shape); m.M.solid = true; } if (S.M !== m.M) { S.sheetM = result(); S.M = m.M; }
}
function back() { if (S.M?.solid) S.M = S.sheetM; }
function measured() {
  if (!setup()?.shell && S.sel !== 'shell') { if (have.m?.again) have = { key: '', m: null }; return null; } if (S.drag || S.waiting) return have.key.startsWith(`${S.pid} `) ? have.m : null;   // the new shape is still being built
  const key = `${S.pid} ${JSON.stringify([S.dims, S.sees, result()?.volume?.toPrecision(6), S.b?.viz_stamp?.['viz/cad'], setup()?.mesh?.split_planes, setup()?.part_solid])}`;
  if (have.key !== key) { have = { key, m: null }; ask(key); } return have.m;
}
export const sheetRow = () => { const s = setup(); return !s || s.analysis === 'frame' || s.frame ? '' : row('shell', 'mesh', 'Thin sheet', s.shell ? (s.shell.thickness_mm > 0 ? say(s.shell.thickness_mm, 'len') : 'no thickness') : 'off', { cls: s.shell && wrongSheet(s, measured()).length ? 'fail' : '' }); };
export const sheetWords = () => {   // under the fields of the card
  const s = setup(), m = measured(), p = (t, c = 'mut') => `<p class="${c}">${esc(t)}</p>`; if (!m) return p('Measuring the thickness.');
  if (!s?.shell) return p('Checks a part of one thickness as a sheet: faster than a solid, and better than one element through the thickness.') + (m.why ? p(`Not for this part. ${m.why}`) : m.sides ? p(`This part is ${say(m.thickness_mm, 'len')} thick.`) + (m.note ? p(m.note) : '') : p('This file is a surface. Type its thickness.'));
  return (m.sides ? p(`Measured between the two sides: ${say(m.thickness_mm, 'len')}.`) + (m.note ? p(m.note) : '') : m.why ? p(`${m.why} Make sure the thickness fits the checked faces.`) : '') + (isOff(s, m) ? btn(`Use ${say(m.thickness_mm, 'len')}`, 'sheetMeasured') : '') + (wishes(s).length ? btn('Remove from setup', 'sheetAlone') : '');
};
const edit = (s) => { S.draft = s; S.problems = []; S.told = null; emit(); };
Object.assign(act, {
  sheet: measured,
  sheetWhole: whole,
  sheetBack: back,
  addSheet() { return addSheet(base(), measured()); },
  sheetMeasured() { edit(setSheet(base(), 'shell.thickness_mm', measured().thickness_mm)); },
  sheetAlone() { const s = base(); delete s.topology; delete s.optimize; edit(s); },
  notOnSheet(face) { const s = setup(); return s?.shell && otherSide(s, measured()).includes(face) ? 'This side of the thin sheet is not checked. Pick the same place on the other side.' : ''; },
});
