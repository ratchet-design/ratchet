// The button that does what a refusal or an error asks for: [its words, what it runs], or null when only the reader can do it
import { S } from '../store.js'; import { setup } from '../view/pick.js'; import { items } from '../items.js'; import { say } from '../units.js'; import { userWhy } from '../../runstatus.js';
const TO = [
  [/^Nothing holds .*(?:Join|has no support)/, 'Add a joint', 'fix:openPop:insert-connection'],
  [/^Nothing holds the part yet|is not held: |Add a support/, 'Add a support', 'fix:insert:fixed'], [/^Only a fixed support can move\. Add one/, 'Add a support', 'fix:insert:fixed'],
  [/^(?:Buckling needs a load|The loads cancel)/, 'Add a load', 'fix:openPop:insert-load'], [/^The part has no setup yet/, 'Add a load or a support', 'fix:openPop:insert'],
  [/^Fatigue needs two load cases/, 'Add a load case', 'fix:insert:step'],
  [/“Loaded first” under the analysis/, 'Open the analysis', 'jump:analysis'],
  [/only works in a stress (?:run|analysis)|in the stress analysis/, 'Switch to stress', 'setAnalysis:static'], [/^(?:A fixed temperature needs a heat analysis)/, 'Switch to heat', 'setAnalysis:thermal'], [/does not go with this analysis|needs an analysis over time/, 'Change the analysis', 'openPop:picker'],
  [/thin sheet/i, 'Open the thin sheet', 'jump:shell'], [/^A weight needs a density/, 'Open the material', 'jump:material'],
  [/time limit of .* \(see Settings\)/, 'Change the time limit', 'openChecks'],
];
export function fixOf(text) {
  const t = String(text || ''), mm = /element size (?:to|=) ?(\d+(?:\.\d+)?) mm/i.exec(t); if (mm && +mm[1] > 0) return [`Use ${say(+mm[1], 'len', 1)} and check`, `useSize:${mm[1]}`];
  const to = TO.find(([re]) => re.test(t)); if (to) { if (to[2] !== 'jump:shell' || setup()?.shell) return [to[1], to[2]]; }
  if (/element size|finer mesh|smaller faces/i.test(t) && !/remote load/.test(t)) return ['Change the element size', 'jump:mesh'];
  const L = named(t); if (L) return [`Open ${L.name}`, `jump:${L.id}`];
  return null;
}
export const OUTSIDE = /restart|killed|unexpectedly|timed? ?out|memory|connection|network|crash|shut ?down/i;   // what stopped the check was not the setup
export const fixRun = (s) => (s?.limit?.size_mm ? fixOf(`element size to ${s.limit.size_mm} mm`) : fixOf(userWhy(s?.msg)) || (OUTSIDE.test(s?.msg || '') ? ['Check again', 'checkAgain'] : null));   // the same for a check that failed
// refusals of the report, the drawing, the files and the order
const SAID = [[/^Run a check first/, 'Check', 'check'], [/^No material is chosen/, 'Choose a material', 'jump:material'], [/no STEP file of its shape yet/, 'Make STEP file', 'exportStep'], [/^This part has no saved setup yet\. Save/, 'Add a load or a support', 'fix:openPop:insert'], [/Stop it first/, 'Stop the check', 'stopCheck']];
export function fixSaid(t) { const x = SAID.find(([re]) => re.test(String(t || ''))); return x ? { label: x[1], todo: x[2] } : null; }
// what the solver doubts about its own result (flags.py): the row it names, else the place where its advice is followed
const DOUBT = { buckle_rigid: ['Add a support', 'fix:insert:fixed'], modal_rigid: ['Add a support', 'fix:insert:fixed'], free_body: ['Add a support', 'fix:insert:fixed'], mesh_inverted: ['Change the element size', 'jump:mesh'], mode_local: ['Change the element size', 'jump:mesh'], temperature_range: ['Change the element size', 'jump:mesh'], time_step: ['Change the time step', 'jump:analysis'], few_modes: ['Use more frequencies', 'jump:analysis'] };
const named = (t) => items(setup()).filter((x) => !x.off && [x.name, x.it?.name].some((n) => n && n.length > 1 && t.toLowerCase().includes(String(n).replace(/_/g, ' ').toLowerCase()))).sort((a, b) => b.name.length - a.name.length)[0];
export function fixDoubt(f) {
  if (!f) return null; if (DOUBT[f.code]) return DOUBT[f.code]; const loads = ['displacement', 'too_much_load', 'no_load_path'].includes(f.code), L = items(setup()), x = loads ? L.find((y) => y.group === 'loads' && !y.off) : ['contact_open', 'bolt_loose', 'tie'].includes(f.code) ? named(f.text) : null;
  return x ? [loads && L.filter((y) => y.group === 'loads').length > 1 ? 'Open the first load' : `Open ${x.name}`, `jump:${x.id}`] : null;
}
// for a card: no button that leads to the card it stands on
export const fixHere = (text) => { const f = fixOf(text); return f && f[1] !== `jump:${S.sel}` && !(S.live?.isNew && /^(?:insert|openPop):/.test(f[1])) ? f : null; };
