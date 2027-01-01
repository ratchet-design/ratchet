// What the user chose by hand last, for the next part: material, process. Not the analysis and not the needed safety factor: those are questions about one part. How the page looks (view, colours, folds) is kept where it is changed, under STAY in store.js.
// A part without a setup starts from the process: one step in History, which Undo takes out. The material is only offered, first in the list and as one button in the tree: the wrong one gives a wrong answer that looks right. A part that has a setup is never touched.
import { S, act, emit, kept, keep, onChange, isFrame } from './store.js';
import { saved, save } from './setup.js';
import * as M from './model.js';

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b), DEEP = 5;
// each: { v, part, step: the History step it was chosen in, was: what was remembered before it }
function learn(k, v, step) { const all = kept('last', {}); let was = all[k]; for (let x = was, i = 1; x; x = x.was, i++) if (i >= DEEP) delete x.was; all[k] = { v, part: S.pid, step, was }; keep('last', all); }
const matKey = (m) => m && [m.name, m.E_MPa, m.nu, m.yield_MPa, m.Sut_MPa, m.density_t_mm3];   // an analysis adds to a material what it needs: that is no choice of another one
Object.assign(act, {
  chose(a, b, step) {   // a setup was saved by this page: a was before, b is now
    const one = same(matKey(a.material), matKey(b.material));
    if (!one && M.hasMaterial(b.material) && !b.material.orthotropic) learn('material', b.material, step);   // the direction of a layered material belongs to its part
  },
  choseProcess(v, step) { if (v) learn('process', v, step); },
  pickMat() { if (S.sel === 'material' && S.mats && S.mode === 'setup') return act.select('material'); act.jump('material'); S.mats = true; S.matForm = null; S.matQ = ''; S.focusField = 'mat-q'; emit(); },
});

function undone() {   // a choice that was taken back is not the last one any more
  const all = kept('last', {}); let hit = false;
  for (const k of Object.keys(all)) while (all[k]?.part === S.pid && all[k].step && S.events.has(all[k].step) && !S.inEffect.includes(all[k].step)) { all[k] = all[k].was; hit = true; }
  if (hit) keep('last', all);
}
let tried = '', at = -1;
onChange(() => {
  if (!S.b || S.helloId == null || (S.heard || 0) < S.helloId || S.clean) return;   // the steps of the part are still on their way
  if (at !== S.at) { at = S.at; undone(); }
  if (tried === S.pid || !S.materials.length || S.b.setup || S.draft || S.picking || S.saving || S.checking || !S.b.cad_step || S.b.sample_geometry || S.b.archived || isFrame() || S.b.solids?.open) return;
  tried = S.pid; if ([...S.events.values()].some((e) => 'setup' in { ...e.before, ...e.after })) return;   // it had a setup once: Undo took it out, and it stays out
  start();
});
async function start() {
  const all = kept('last', {}), v = (k) => all[k]?.v, s0 = saved(), make = S.b.make;
  const process = make && !make.chosen && make.processes?.[v('process')] && v('process');
  if (process) { const what = `From your last part: ${make.processes[process]}`; await save(structuredClone(s0), { what, said: `${what}.`, process, quiet: true }); }
  emit();
}
// The materials picked last, newest first, each once: rows of the list, or the numbers themselves when the list has no such material (`last`). One of the user's own is always the list's: it may have been edited since
export function recents(n = 3) {
  const out = []; for (let x = kept('last', {}).material; x; x = x.was) { const m = x.v; if (!m?.name) continue; const row = S.materials.find((r) => [r.name, r.key, r.family].some((t) => String(t).toLowerCase() === m.name.toLowerCase())), same = row && !row.special && Math.abs((row.E_MPa || 0) - (m.E_MPa || 0)) <= 1e-3 * row.E_MPa && Math.abs((row.yield_MPa || row.Sut_MPa || 0) - (m.yield_MPa || m.Sut_MPa || 0)) <= 1e-3 * (row.yield_MPa || row.Sut_MPa);
    const r = row && (same || row.special || row.own) ? row : { ...m, key: `last:${encodeURIComponent(m.name)}`, family: m.name, last: m }; if (!out.some((o) => o.key === r.key)) out.push(r); if (out.length === n) break; }
  return out;
}
