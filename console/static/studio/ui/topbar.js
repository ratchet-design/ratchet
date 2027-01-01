// Top bar: which part, which mode, the one verdict, Check.
import { S, act, numbers, verdict, canCheck, forecast, required, asks, undone, meshGap, kept, shown } from '../store.js'; import { missing } from '../items.js';
import { margins, worst } from './margins.js'; import { failedSag, sagShort } from './known.js';
import { finerAt } from '../zones.js'; import { say, system, CHOICES } from '../units.js'; import { slipping } from '../view/sliding.js'; import { openWhy } from '../../status.js';
import { $, put, icon, ib, num, factor, esc } from './dom.js';
const MODES = [['setup', 'Setup'], ['results', 'Results'], ['make', 'Make']], here = (id) => (id === 'setup' ? S.mode === 'shape' || S.mode === 'loads' : S.mode === id);
const PHASE = { queued: 'Waiting for its turn', mesh: 'Meshing', solve: 'Solving', results: 'Solving', optimize: 'Optimizing', dfm: 'Checking the process rules', export: 'Writing files', extra: 'Other analyses', done: 'Reading the result' };
export const title = () => S.b?.title || S.parts.find((p) => p.part === S.pid)?.title || S.pid;
export const clock = (s) => `${Math.floor((s || 0) / 60)}:${String(Math.floor((s || 0) % 60)).padStart(2, '0')}`;
const nearest = (v) => { if (v.head) return ''; if (v.state === 'stale') { const h = kept(`checked:${S.pid}`, {})[S.b.results_step]?.head; return h && !Number.isFinite(+h) ? h : ''; } const m = margins()[0]; return m && m.id !== 'part' && Number.isFinite(m.ratio) ? `${m.name} ${factor(m.sf, m.need)}` : ''; };   // the part, its bolts and its fatigue: the one closest to what it needs, whatever the verdict. Out of date it keeps the name it had
export const headNum = (v) => (v.slid ? '' : v.state === 'fail' && (!low(v.sf, v.need) || worst() && worst().id !== 'part') && missed(v)) || (!v.slid && nearest(v)) || v.head || (v.sf != null ? `SF ${factor(v.sf, v.need ?? required())}` : '');   // the number the verdict is about: a safety factor, or what verdict() found instead
act.headNum = headNum;
const missed = (v) => { const m = margins()[0]; return m?.ratio < 1 ? `${m.name}${m.slides && m.sf < 1 ? ' slides' : ''} ${factor(m.sf, m.need)}` : v.v?.fails?.length && v.v.fails.every((f) => f === 'checks') ? (failedSag() ? sagShort(failedSag()) : 'Known value') : ''; };   // the part holds: what does not
export const low = (sf, need = required()) => asks() && sf != null && need != null && sf < need;   // said in the fail colour and in words, also for a number that decides nothing yet
const whyNot = (v) => { const p = v.r?.converged === false ? meshGap() : null; return p != null ? `two meshes ${num(Math.abs(p), 1)} % apart` : v.state === 'notproven' ? openWhy(v.r) : ''; };   // why it is not proven, beside the word
const span = (s) => (s < 90 ? `${Math.max(5, Math.ceil(s / 5) * 5)} s` : `${Math.ceil(s / 60)} min`);
const load = (v) => { const m = /: (\d+ %) of the load/.exec(v.label || ''); return m ? ` ${m[1]} of the load.` : ''; };   // a joint is loaded step by step
// A running check in one line, for the panel: what it does and how long still. The server says apart when it takes far longer (notice.js)
export function runLine(v = verdict()) {
  if (S.stopping) return 'Stopping.'; if (S.connected === false) return 'Not connected. The check may still run.';
  const other = S.checking?.phase === 'queued' && (S.checking.ahead || S.jobs.find((j) => j.part !== S.pid && j.what !== 'waiting')); if (other) return `Waiting for the check of ${esc(other.title || other.part)} to end.${S.checking.ahead?.left > 0 ? ` Up to ${span(S.checking.ahead.left)}.` : ''}`;
  const does = S.checking?.label === 'Starting the run' ? 'Starting' : PHASE[S.checking?.phase] || 'Checking', left = v.left ?? (v.most > 0 && v.seconds != null ? v.most - v.seconds : null);
  return `${does}.${load(v)}${left == null ? '' : left > 0 ? ` ${v.left == null ? 'Up to' : 'About'} ${span(left)} left.` : ' Longer than expected, still working.'}${v.first > 0 ? ` First mesh: ${esc(say(v.first, 'stress'))}, not a verdict.` : ''}`;
}
export function chip(v = verdict()) {
  const n = headNum(v), N = n ? `<span class="mono">${esc(n)}</span> ` : '';
  if (v.state === 'checking') return ['busy', S.stopping ? '<span>Stopping</span>' : `<span class="mono">${clock(v.seconds)}</span>${v.left != null ? `, ${esc(span(v.left))} left` : v.expect ? ` of ${esc(v.expect)}` : v.most > v.seconds ? `, up to ${esc(span(v.most - v.seconds))} left` : ''} <span>${['Starting the run', 'Queued'].includes(S.checking?.label) ? 'Starting' : finerAt(S.checking?.pass) ? `Finer mesh at ${finerAt(S.checking.pass)}` : PHASE[S.checking?.phase] || 'Checking'}</span>`];   // the long line is in the popover and the tooltip
  if (S.draft && n && ['pass', 'fail', 'nolimit', 'notproven', 'untrusted', 'live', 'refined'].includes(v.state)) return ['late', `<span class="mono">${esc(['live', 'refined'].includes(v.state) ? (v.head ? `~${n}` : `SF ~${num(v.sf, 2)}`) : n)}</span> <span class="lv">Not applied</span>`];   // the numbers are those of the saved setup, not of the card
  if (v.state === 'pass') return ['ok', `${icon('check')}${N}<b>Pass</b>`];
  if (v.state === 'fail') return ['no', `${icon('close')}${N}<b>Fail</b>${v.slid ? ' <span class="lv">parts slide</span>' : ''}`];
  if (v.rough && !v.head) return [v.late || S.draft ? 'late' : '', `<span class="mono">~${esc(say(numbers().max, 'stress'))}</span> <span class="lv">${S.draft ? 'Not applied' : 'rough mesh'}</span>`];
  if (v.state === 'live' || v.state === 'refined') {   // a number from before the last change says so, and one that counts only while nothing slides does not look good
    const few = !v.head && low(v.sf, v.need), slide = !v.late && !!slipping(); return [v.late ? 'late' : few || slide ? 'no' : '', `<span class="mono">${esc(v.head ? `~${n}` : `SF ~${num(v.sf, 2)}`)}</span> ${v.late ? '<span class="lv">old, solving</span>' : `${slide ? '<b>parts slide</b> ' : few ? `<b>below ${v.need ?? required()}</b> ` : ''}<span class="lv">${v.state}</span>`}`];
  }
  if (v.state === 'stale') return ['late', `<span class="mono"><s>${esc(n)}</s></span> <span class="lv">Out of date</span>`];
  if (v.state === 'error' || v.state === 'lost') return ['no', `${icon('close')}<b>${v.word}</b>`];
  if (v.state === 'notproven' || v.state === 'untrusted') return ['warn', `${v.state === 'notproven' && n ? `<span class="mono est">${esc(n.replace(/[\d.]+(?=\D*$)/, '~$&'))}</span> ` : N}<b>${v.word}</b>${whyNot(v) ? ` <span class="lv">${esc(whyNot(v))}</span>` : ''}`];
  if (v.state === 'nolimit') return ['', `${N}<b>${v.word}</b>`];
  return ['', `<span class="lv">${v.word || 'Not checked'}</span>`];
}
// How far the line under the clock is: the time so far of the time it takes, short of the end until the answer is there. Without a forecast it is the stage the run is in
const progress = (v) => (v.left > 0 ? Math.min(0.95, v.seconds / (v.seconds + v.left)) : v.most > 0 && v.seconds != null ? Math.min(0.95, v.seconds / v.most) : +v.share || 0);
// The browser tab, for who works elsewhere while a check runs: how long still, then how it ended, until the page is seen again
let away = false;
const tabTitle = (v, html, name) => {
  if (v.state === 'checking') { away = document.hidden; return `${v.left > 0 ? `${span(v.left)} left` : clock(v.seconds)} – ${name}`; }
  if (v.state !== 'loading' && !document.hidden) away = false; return away && v.state !== 'loading' ? `${html.replace(/<[^>]*>/g, '').replace(/\s+/g, ' ').trim()} – ${name}` : `${name} – Ratchet`;
};
// The verdict for who does not see it: that a check runs, how it ended, and a new number once it stands still. Nothing while a size is dragged, nor what the page opens with
let told = null, ran = '', wait;
function tell(v) {
  const busy = v.state === 'checking', t = busy ? 'Check running' : $('#chip').textContent.replace(/\s+/g, ' ').trim(); if (busy) ran = S.stopping ? 'Check stopped' : 'Check finished'; if (v.state === 'loading' || S.drag || t === told) return;
  const first = told === null; told = t; if (first) return; clearTimeout(wait); wait = setTimeout(() => { $('#said').textContent = busy ? `${t}.` : `${ran ? `${ran}: ` : ''}${t}.`; if (!busy) ran = ''; }, busy ? 0 : 600);
}
export function topbar() {
  const v = verdict(), [cls, html] = chip(v), busy = v.state === 'checking', done = ['pass', 'fail', 'nolimit'].includes(v.state) || v.state === 'notproven', est = v.state !== 'pass' && canCheck() && forecast(), name = title(); document.title = tabTitle(v, html, name);
  put($('#top'), `<a class="logo" href="/" aria-label="Ratchet, all parts">ratchet<b>/</b></a>
    <button type="button" class="doc" id="docbtn" data-do="openPop:doc" aria-expanded="${S.pop === 'doc'}" title="${esc(name)}"><span>${esc(name)}</span>${icon('down')}</button>
    <nav class="modes" aria-label="Mode">${MODES.map(([id, n]) => `<button type="button" class="${here(id) ? 'on' : ''}" data-do="setMode:${id}" ${S.gone ? 'disabled' : ''} ${here(id) ? 'aria-current="page"' : ''}>${n}</button>`).join('')}</nav>
    <button type="button" class="find" id="find" data-do="findAny" aria-expanded="${S.pop === 'cmd'}" title="Find any setting, command or part (Ctrl+K)">${icon('search')}<span>Find any setting</span><kbd class="mono">Ctrl K</kbd></button>
    <span class="grow"></span>
    ${S.jobs.length ? `<button type="button" class="jobs" id="jobs" data-do="openPop:jobs" aria-expanded="${S.pop === 'jobs'}"><span class="mono">${S.jobs.length}</span> ${S.jobs.length > 1 ? 'jobs' : 'job'}</button>` : ''}
    <button type="button" class="chip ${cls}" id="chip" data-do="openPop:verdict" aria-expanded="${S.pop === 'verdict'}" ${S.gone ? 'disabled' : ''} ${busy && S.checking?.label ? `title="${esc(S.checking.label)}"` : ''}>${html}${busy ? `<i class="prog" style="transform:scaleX(${progress(v).toFixed(3)})"></i>` : ''}</button>
    ${busy ? `<button type="button" class="btn run stop" data-do="stopCheck" ${S.stopping ? 'disabled' : ''}>Stop</button>` : `<button type="button" class="btn run ${done || !S.b?.setup || undone() || missing(shown()) || v.state === 'loading' ? '' : 'go'}" data-do="check" title="${esc(undone()?.[1] || `${est ? `${est.text} ` : 'Two meshes, '}Ctrl+Enter`)}" aria-label="Check" ${canCheck() || !S.b?.setup && !S.gone ? '' : 'disabled'}>Check${est ? `<span class="est">${esc(est.say)}</span>` : ''}</button>`}
    <button type="button" class="units" data-do="openPop:units" aria-haspopup="menu" aria-expanded="${S.pop === 'units'}" aria-label="Units: ${CHOICES.find(([k]) => k === system())[1]}">${CHOICES.find(([k]) => k === system())[1].replace(', N', '').replace(', lbf', '')}${icon('down')}</button>
    ${ib('dots', 'More', 'openPop:more', undefined, S.pop === 'more' || S.pop === 'keys' ? 'on more' : 'more')}`); tell(v);
}
