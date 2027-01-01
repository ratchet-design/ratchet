// The first steps: four sentences on the real page, each done by doing it. They show once, on the example of a fresh install, and again from the menu.
import { S, act, emit, verdict, required, asks } from '../store.js';
import * as api from '../api.js';
import { viewer } from '../more.js';
import { num } from './dom.js';
const N = 4;
let at = 0, from = null, tick = 0;   // the step, the direction of view it began with, the watch over it
const solved = () => { const v = verdict(); return ['pass', 'fail', 'nolimit'].includes(v.state) && v.sf != null ? v : null; };
const words = () => {
  if (at === 1) return 'Drag the part with the left mouse button to turn it.';
  if (at === 2) return 'Setup lists the supports and loads. Click one.';
  if (at === 3) return S.checking ? 'Ratchet compares two meshes.' : 'Click Check to confirm the live result.';
  const v = solved(), need = asks() ? v?.need ?? required() : null; return v ? `The safety factor is ${num(v.sf, 2)}${need ? `, and ${num(need, 2)} is needed` : ''}: at ${num(v.sf, 2)} times this load the part starts to yield.` : 'The safety factor says how many times this load the part takes before it yields.';
};
export const guideBar = () => (at && !S.compare ? `<div class="float barin sub guide" role="status"><span class="mono">${at} of ${N}</span><span>${words()}</span>${at === N ? '<button type="button" class="btn go" data-do="endGuide">Done</button>' : '<button type="button" class="btn" data-do="endGuide">Skip</button>'}</div>` : '');
function step(n) { at = n; if (n) document.body.dataset.guide = n; else delete document.body.dataset.guide; emit(); }
function watch() {   // turning the part draws only the 3D view, so the step looks for itself
  const v = viewer(); if (!v || !S.M) return;
  if (at === 1) { from ||= v.v.clone(); if (v.v.angleTo(from) > 0.15) step(2); } else if (at === 2 && /^(bc|load|step|frame)/.test(S.sel || '')) step(solved() ? 4 : 3); else if (at === 3 && solved()) step(4);
}
Object.assign(act, {
  guide() { from = null; S.pop = null; step(1); clearInterval(tick); tick = setInterval(watch, 300); },
  endGuide() { clearInterval(tick); step(0); api.post('/api/settings', { guide_done: true }); },
});
export async function firstSteps() { const r = await api.get('/api/settings'); if (r.ok && r.data.settings.guide_done?.value === false) act.guide(); }
