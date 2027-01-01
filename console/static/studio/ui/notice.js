// What the page has to say about the part itself, in the bar under the model: a choice between two windows, a check that was cut off, a script that waits for you.
import { S, act, emit, keep, kept, readPart, verdict, seekingTouch } from '../store.js';
import { userWhy } from '../../runstatus.js'; import { inUnits } from '../units.js';
import { setup } from '../view/pick.js';
import { diff } from '../words.js'; import { pairGroups } from '../groups.js';
import { esc, icon } from './dom.js'; import { fixRun, fixSaid } from './fix.js'; import { settings } from './popover.js';
export const jointWords = (L) => { const n = L.filter((x) => x === 'bonded').length, m = L.length - n, w = (k) => `${k} pair${k === 1 ? '' : 's'}`, on = `${m === 1 ? 'lies' : 'lie'} on each other.`; return !L.length ? '' : n && m ? `${w(n)} joined firmly, ${m} ${on}` : n ? `${w(n)} joined firmly.` : `${w(m)} ${on}`; };   // as joint_words in assembly.py
const bar = (t, b = '', cls = '') => `<div class="float barin say ${cls}" role="status">${icon('info')}<span>${t}</span>${b}</div>`, btn = (t, todo, cls = '') => `<button type="button" class="btn ${cls}" data-do="${todo}">${t}</button>`;
export function urgent() {   // two windows changed one setup: both are shown, and you choose
  const c = S.clash; if (c && !S.draft) S.clash = null; if (!S.clash) return '';
  const d = diff({ before: { setup: c.theirs }, after: { setup: c.mine }, lines: c.lines });
  return `<section class="float clash" role="alert" aria-label="Two windows changed this setup"><h3>Another window changed this setup too</h3><table class="mono"><thead><tr><td></td><th>The other window</th><th>Yours</th></tr></thead><tbody>${d.slice(0, 6).map(([l, a, b]) => `<tr><th>${esc(l)}</th><td>${esc(a)}</td><td>${esc(b === 'removed' ? 'none' : b)}</td></tr>`).join('')}</tbody></table>${d.length > 6 ? `<p>And ${d.length - 6} more.</p>` : ''}<div class="bt">${btn('Keep mine', 'clashMine', 'go')}${btn('Keep the other', 'clashTheirs')}</div></section>`;
}
// A check that ended with an error while the result before it still counts: the verdict stays, and this says that the new one is missing
const died = (s) => s?.state === 'failed' && ['full', 'coarse', undefined].includes(s.mode) && !!S.b.results && !!S.checked && !['error', 'lost'].includes(verdict().state);
const cut = () => { const s = S.b?.solve; return (s?.interrupted || died(s)) && !S.checking && kept(`cut-${S.pid}`, '') !== (s.end || '') ? s : null; };
// Before the solids become parts: what holds each pair together, to be seen and changed
const AS = [['contact', 'Lie on each other'], ['bonded', 'Joined firmly']];
function joinsBar(c) {
  const as = S.joins.as, K = Object.keys(as), same = (L) => (L.every((k) => as[k] === as[L[0]]) ? as[L[0]] : ''), G = pairGroups(K, c.solids), pick = (k, v, name) => `<label class="f"><span title="${name}">${name}</span><select data-change="joinAs:${k}" id="join-${k}">${v ? '' : '<option value="" selected disabled>Mixed</option>'}${AS.map(([x, t]) => `<option value="${x}" ${x === v ? 'selected' : ''}>${t}</option>`).join('')}</select></label>`;
  const say = c.lies === 'no' ? 'This analysis joins parts firmly, as if glued.' : c.lies === 'can' ? 'Heat passes only between parts joined firmly.' : 'Under a bolt, choose “Lie on each other”: they can slide or lift off.';
  return bar(`<b>What holds the ${c.count - (S.joins.out?.length || 0)} ${S.joins.out?.length ? 'parts' : 'solids'} together?</b> ${c.lies === 'no' ? '' : `${jointWords(Object.values(as))} `}${say}${c.lies === 'no' ? '' : `<span class="joins">${K.length > 3 ? pick('all', same(K), 'All pairs') : ''}${G.map(([g, name]) => pick(g.join(','), same(g), esc(name))).join('')}</span>`}`, btn(setup()?.part_solid ? 'Apply' : 'Make them parts', 'joinSolids', 'go') + (c.lies !== 'no' && (S.joins.each || G.length < K.length) ? btn(S.joins.each ? 'Equal pairs together' : 'Each pair on its own', 'joinEach') : '') + btn('Cancel', 'hideJoins'), 'wrap');
}
const first = (t) => { const s = String(t || '').replace(/^.*?ended unexpectedly, without a result\.\s+(?=\S)/i, '').split(/(?<=[.;])\s/)[0].replace(/;$/, '.'); return s.length > 160 ? `${s.slice(0, s.lastIndexOf(' ', 157))}…` : s; };   // one sentence of the reason: the cause, where the first one says only that there is no answer
export function notice() {
  const b = S.b; if (!b) return ''; if (b.newer) return bar(`${esc(b.newer)} You can look at it, but not change or check it.`, S.newer ? btn(S.installed ? `Get Ratchet ${S.newer}` : 'Update Ratchet', 'update', 'go') : '', 'warn');
  if (S.checking?.slow) return bar(esc(S.checking.slow), btn('Stop the check', 'stopCheck'), 'warn');
  const c = cut(), f = c && !c.interrupted && fixRun(c); if (c) return bar(`The last check ${c.interrupted ? 'was interrupted' : 'failed'}.${b.results ? ' This is the result before it.' : ''}${c.interrupted ? '' : ` ${esc(first(inUnits(userWhy(c.msg))))}`}`, (f ? btn(esc(f[0]), esc(f[1]), 'go') : btn('Check again', 'checkAgain', 'go')) + btn('Hide', 'hideCut'));
  if (b.solids && S.joins?.pid === S.pid) return joinsBar(b.solids);
  if (b.solids?.open && !setup()?.part_solid && (S.askedSolids || !kept(`solids-${S.pid}`, false))) return bar(esc(S.askedSolids ? `Before a check, say what the ${b.solids.count} solids are. ${b.solids.text.replace(/^[^.]*\. /, '')}` : b.solids.text), (b.solids.overlap ? '' : btn('Make each a part', 'splitSolids', 'go')) + (b.solids.count > 2 ? btn('Choose parts', 'chooseSolids', b.solids.overlap ? 'go' : '') : '') + btn('Use only one', 'pickSolids') + btn('Later', 'hideSolids'), 'wrap');
  if (S.M && seekingTouch()) return bar(esc(seekingTouch()));
  if (b.script_held) return bar('This part came with a CAD script of its own. Allow it only if you trust the sender: it can do anything on this PC.', btn('Allow the script', 'allowScript'), 'warn');
  return '';
}
Object.assign(act, {
  async clashMine() { S.b.setup_key = S.base = S.clash.key; S.clash = null; S.problems = []; await act.applyDraft(); },
  async clashTheirs() { S.clash = null; act.cancelDraft(); await readPart(); act.say('Kept the setup of the other window.'); },
  checkAgain() { S.pop = null; return act.check(); },
  fix(todo) { const [name, ...a] = todo.split(':'); if (S.mode === 'results' || S.mode === 'make') act.setMode('setup'); return act[name](...a); },   // a button in the results that adds or opens something of the setup
  fixSaid,   // the button of a refusal that comes as a short message
  openChecks() { location.href = settings('#runs'); },
  hideCut() { keep(`cut-${S.pid}`, S.b.solve.end || ''); emit(); },
});
