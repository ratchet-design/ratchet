// Ratchet Studio: puts the page together. One state (store.js), one drawing per frame, one 3D view; every click and key ends in an action of `act`.
import './materials.js';
import { S, act, inRun, from, emit, drawNow, onChange, begin, readParts, keep, kept, STAY, isShaken, judged, yieldMPa, brittle, ruled, required, verdict, isFrame, fmtDim, plain } from './store.js';
import { listen } from './stream.js';
import { Viewer } from './view/viewer.js';
import { mountDimensions } from './view/dimensions.js'; import { mountAreaGrips } from './view/areagrip.js';
import { mountAnnotations, marks } from './view/annotations.js';
import { view, box, faceOf, facesOf, mainBody, numbered, setup, bendOf, thinAxis } from './view/pick.js';
import { dirty, chosen, across } from './setup.js'; import { inArea } from './area.js'; import { cutFace, aboveFace } from './cut.js'; import { onFace } from './onface.js'; import { facesIn } from './surface.js';
import { useViewer } from './more.js';
import { items } from './items.js'; import { partsIn } from './groups.js';
import { follow } from './edit.js';
import { topbar } from './ui/topbar.js';
import { tree, lightRows, place, NAMED } from './ui/tree.js';
import { toolbar } from './ui/toolbar.js';
import { readout, legend, scale } from './ui/readout.js';
import { inspector } from './ui/inspector.js';
import { reactions } from './ui/card.js';
import { aiPane } from './ui/ai-pane.js';
import { terminal, inUse } from './ui/terminal.js';
import { strip } from './ui/strip.js';
import { sigmas } from './sets.js';
import './zones.js'; import './fastened.js';
import { cadOpened } from './cad.js'; import './last.js';
import { plot } from './ui/plot.js';
import { history, compareBar } from './ui/history.js';
import { addPin, pinsBack } from './pins.js';
import { popover } from './ui/popover.js';
import { firstSteps } from './ui/guide.js';
import { under, faceWords, viewName } from './ui/under.js';
import { hits } from './ui/commands.js'; import { menu } from './offers.js';
import { widths, wirePanes } from './ui/panes.js';
import { $, wrongText, wrongField, forget } from './ui/dom.js'; import { typed, reading, noHeat } from './units.js';

const q = new URLSearchParams(location.search), pid = q.get('part') || '';
S.clean = q.has('clean'); if (S.clean) Object.assign(S, STAY, { band: false });   // a picture for others looks the same on every computer
 document.body.classList.toggle('clean', S.clean);
let viewer = null; try { viewer = new Viewer($('#stage'), $('#gl')); } catch { S.nogl = true; }

// ---------------------------------------------------------------- the 3D view follows the state
function derive(M) {   // the safety factor of a live answer, from its stress; a second part is always held against its own yield. What breaks without yielding is judged by the engine only. A stored safety factor ends at 10, so a higher need is measured on the stress. A shaken part is drawn as its swing: random counts so many times, and what a preload adds is known to the engine only
  if (S.show !== 'sf' || isFrame()) return; const times = sigmas() || 1, pre = isShaken() && judged()?.steady_MPa != null; for (const b of M.bodies) { const f = b.fields.stress, y = yieldMPa(b.id), own = b.id === mainBody(); if (!f || ((own || ruled(b.id)) && b.fields.sf && !b.sfOf && (pre || required() <= 10 || ruled(b.id)))) continue; if (!y || pre) { delete b.fields.sf; continue; } b.sfOf = true; const o = b.fields.sf?.length === f.length ? b.fields.sf : (b.fields.sf = new Float32Array(f.length)); for (let i = 0; i < f.length; i++) o[i] = f[i] > 1e-9 ? y / f[i] / times : f[i] === f[i] ? 1e3 : NaN; }
}
function bodiesOf(M) {
  derive(M); const bare = S.mode === 'loads' || S.mode === 'make' || !S.sees, big = S.deform || S.playing ? bendOf(M) : 0, seen = S.picking?.live ? null : partsIn(S.sel) || (S.body ? [S.body] : null), known = !!seen && M.bodies.some((b) => seen.includes(b.id));   // a part renamed since this was drawn is not known here: then nothing stands back. A card that waits for faces takes them from every part, so none stands back
  return M.bodies.map((b) => ({ ...b, field: b.fields[S.show], amount: big, plain: bare, hidden: !!S.hidden[b.id], ghost: known && !seen.includes(b.id) }));
}
let alone = null;   // the view before Compare: each half is fitted on its own, and this one comes back after it
let fitted = null, framed = false, swung = false, room = '', drawn = null, said = null;
function paint() {
  if (!viewer || !S.M) return; const C = S.compare, split = !!(C?.A && C?.B);
  const turns = split !== viewer.split; if (turns) { viewer.split = split; if (!split) { viewer.set([], scale(), 0, 1); Object.assign(viewer, alone); inset(); } viewer.place(); }
  if (split) { viewer.set(bodiesOf(C.A.M), scale(), C.A.M.rev, 0); viewer.set(bodiesOf(C.B.M), scale(), C.B.M.rev, 1); if (turns) { alone = { at: viewer.at.clone(), v: viewer.v.clone(), u: viewer.u.clone(), span: viewer.span, moved: viewer.moved }; inset(); viewer.frame(); } } else viewer.set(bodiesOf(S.M), scale(), S.M.rev, 0);
  viewer.setWire(S.wire && !split); viewer.setOrtho(S.ortho); const a = 'xyz'.indexOf(S.cutAxis || 'xyz'[thinAxis()]), b = box(); cutFace(viewer, !split, a, b.lo[a] + (b.hi[a] - b.lo[a]) * S.cut, bodiesOf, scale, paint); aboveFace(viewer, !split, bodiesOf, scale);
  const swing = S.playing && !S.running; if (swung !== swing) viewer.swing(swung = swing); const first = !framed; if (first) { framed = true; const h = view(S.clean || isFrame() ? 'home' : kept('look', 'home')); viewer.up.set(...h.up); inset(); viewer.frame(h.dir, h.up); viewer.moved = false; }
  else if (!split && S.M !== fitted && !S.drag && !S.ai.moving) { fitted = S.M; const r = viewer.L / viewer.fitL; if (r > 1.5 || r < 1 / 1.5 || (!viewer.moved && viewer.spills())) viewer.frame(); }   // a shape that became much larger or smaller is fitted again, wherever the user had moved the view
  marks(viewer); viewer.draw();
}
// How many bars stand under the part. Counted from what is on, not measured: the part does not move while the plane is dragged or a face is read
const bars = () => (S.section ? (S.mode === 'loads' || S.mode === 'make' ? 1 : 2) : S.mode === 'results' && (S.deform || S.playing) ? 1 : 0) + (S.tool === 'probe' || S.tool === 'measure' ? 1 : 0);
function inset() {   // the free rectangle: what the readout, the legend and the tools leave over
  const st = $('#stage').getBoundingClientRect(); if (viewer.split) { const a = $('#cmp .cl').getBoundingClientRect(), b = $('#cmp .ctab').getBoundingClientRect(); const k = $('#legend'), g = k.hidden ? 14 : st.right - k.getBoundingClientRect().left + 8; viewer.inset = { l: 14, r: g, t: a.bottom - st.top + 14, b: st.bottom - b.top + 14 }; return; }
  const w = (id) => { const e = $(id); return e.hidden || !e.offsetWidth ? null : e.getBoundingClientRect(); }, r = S.left ? null : w('#readout'), l = w('#legend'), t = w('#tools') || w('#viewctl');
  viewer.inset = { l: r ? r.right - st.left + 14 : 24, t: t ? t.bottom - st.top + 18 : 20, r: l ? st.right - l.left + 8 : 24, b: 60 + 48 * Math.max(0, bars() - 1) };
}
let field = '';   // the field changed last: a refusal is about it
let card = null;   // whose card is open
document.addEventListener('visibilitychange', () => { if (!document.hidden) emit(); });   // the name of the tab said how a check ended (ui/topbar.js)
addEventListener('change', (e) => { const x = e.target; if (!x.closest('#item')) return; field = x.id; if (x.inputMode !== 'decimal') return; const own = x.dataset.unit ?? (x.nextElementSibling?.nodeName === 'I' || x.dataset.size ? x.nextElementSibling?.textContent : ''); reading([own, x.dataset.also].filter(Boolean)); setTimeout(() => reading([])); x._wrong = typed(x.value).why || ((m) => (m ? noHeat(m[1], m[2], x.value) : ''))(/^field:([^:]+):(num|x.*)$/.exec(x.dataset.change)); }, true);   // the unit may be typed too, and a refusal names it
const fieldAt = (f, key) => { const c = `#c-${CSS.escape(key.replace(/\W/g, '-'))}`, k = CSS.escape(key); return f.querySelector(c) || f.querySelector(`${c}-0`) || f.querySelector(`${c}-0-0`) || f.querySelector(`[data-change^="field:${k}:"]`) || f.querySelector(`[data-do^="repick:"][data-do$=":${k}"]`) || (key === 'at' ? f.querySelector('[data-do^="ownPoint:"]') : null) || f.querySelector(`#${k}`); };   // a number, a list, a table, ticks or faces
let had = false, seen = null;
function arrowsWhileOpen() {   // the card of a support, a load or a joint needs the picture with arrows; when nothing is open any more the live stress comes back
  const open = !!(S.sel || S.face || S.picking || S.draft);
  if (S.mode === 'shape' && S.sel && S.sel !== seen && /^(bc|load|step|conn|combo|bolts|welds)/.test(S.sel)) { S.mode = 'loads'; S.auto = true; } else if (S.mode === 'loads' && S.auto && !open && had) { S.mode = 'shape'; S.auto = false; }
  had = open; seen = S.sel;
}
function render() {
  act.sheetWhole(); arrowsWhileOpen();
  if (S.showWas && S.sees && S.sees !== 'cad' && S.M?.bodies.some((b) => b.fields[S.showWas])) { S.show = S.showWas; S.showWas = null; S.chose = true; }   // the field this part was left with, once the answer has it
  if (!S.chose && brittle() && S.M) { const t = S.M.bodies.some((b) => b.fields.s1); if (S.show === 'stress' && t) S.show = 's1'; else if (S.show === 's1' && !t) S.show = 'stress'; }   // what breaks without yielding is judged by its tension, so that is what it opens on
  { const now = `${S.pid}|${S.sel}|${S.face?.face}`; if (now !== card) { card = now; forget(); } }
  if (S.M?.bodies.some((b) => !b.fields.sf)) derive(S.M);   // before the legend, which hides without the values it is the key of
  document.body.dataset.mode = S.mode; for (const f of [follow, topbar, tree, plot, toolbar, readout, legend, inspector, place, aiPane, terminal, strip, widths, history, compareBar, popover]) f();
  if (S.focusField) {
    const f = $('#item'), own = !f.hidden && typeof S.focusField === 'string' && fieldAt(f, S.focusField), i = f.hidden ? null : own || f.querySelector('input:not([type=checkbox])'), mark = S.mark && own; S.focusField = null; S.mark = false; if (i) { i.focus({ preventScroll: true }); i.select?.(); const r = i.closest('.f') || i; const why = r.nextElementSibling?.matches('.no') && r.nextElementSibling; for (const x of [why, r]) if (x) { x.style.scrollMargin = `34px 0 ${($('#item .card > footer')?.offsetHeight || 0) + 22}px`; x.scrollIntoView({ block: 'nearest' }); } const c = S.sel === 'chart' && i.closest('.card'); if (c) { c.style.scrollMargin = '34px 0 0'; c.scrollIntoView({ block: 'start' }); } }   // the chart is seen whole before it is drawn. Apply stays at the foot of the list, 16 px above its end (#list's padding): the field is seen above it
    if (mark) { const r = own.closest('.f') || own; r.scrollIntoView({ block: 'nearest' }); r.animate([{ outline: '2px solid var(--acc)', outlineOffset: '4px' }, { outline: '2px solid var(--acc)', outlineOffset: '4px', offset: 0.8 }, { outline: '2px solid transparent', outlineOffset: '4px' }], 2200); }   // the search found it: a frame says which one
  }
  if (S.seeWhy) { S.seeWhy = false; const x = $('#item .no[role=alert]'); if (x) { x.style.scrollMargin = `34px 0 ${($('#item .card > footer')?.offsetHeight || 0) + 22}px`; x.scrollIntoView({ block: 'nearest' }); } }   // Apply was refused: the reason is not left behind the buttons
  for (const x of document.querySelectorAll('#item [aria-invalid]')) x.removeAttribute('aria-invalid');
  if ($('#item .no[role=alert]') && !S.problems.server) { const miss = S.miss && S.miss.id === S.sel ? S.miss : null, at = wrongField()?.id || (S.matForm?.error ? S.matForm.at || '' : miss ? (miss.faces ? '' : fieldAt($('#item'), miss.key)?.id) : field); if (at) $(`#item #${CSS.escape(at)}`)?.setAttribute('aria-invalid', 'true'); }   // the frame is on the field the sentence is about: the one that is missing, else the one changed last
  typing(); if (!viewer) return; const now = `${S.left}${S.right}${S.term.open}${$('#plot').hidden}${$('#plot').className.includes('slim')}${$('#strip').hidden}${$('#legend').hidden}${bars()}`;
  if (now !== room) { room = now; viewer.size(); if (framed) { inset(); if (!viewer.moved) viewer.frame(); } }
  paint();
  if (S.drag || drawn !== S.mode || said !== S.M?.rev) under(); said = S.M?.rev; if (drawn !== S.mode) { drawn = S.mode; if (pid && S.b) keep(`mode:${pid}`, S.auto ? 'shape' : S.mode); }
}
{ let later = 0; addEventListener('resize', () => { clearTimeout(later); later = setTimeout(() => { room = ''; emit(); }, 120); }); }   // another window size: the model fits between its neighbours again, unless the user moved the view
function typing() {   // a dimension on the model turns into a field while its value is typed
  const old = $('#tags .dimv input'), id = S.typing; if (old && old.dataset.dim !== id) { const l = old.closest('.dimv'); old.done = true; old.remove(); l._t = null; viewer?.draw(); }
  if (!id || document.activeElement?.classList.contains('num')) return; const l = [...document.querySelectorAll('#tags .dimv')].find((x) => x.dataset.do === `typeDim:${id}`); if (!l || l.querySelector('input')) return;
  l.innerHTML = ''; const i = document.createElement('input'); i.className = 'mono'; i.dataset.dim = id; i.inputMode = 'decimal'; i.value = fmtDim(id, S.dims[id]); i.setAttribute('aria-label', 'New value'); l.append(i); i.focus(); i.select();
  const end = (go) => { if (i.done) return; i.done = true; const v = i.value; i.remove(); l._t = null; if (go) act.typed(id, v); else { S.typing = null; emit(); } viewer?.draw(); };
  i.addEventListener('keydown', (e) => { e.stopPropagation(); if (e.key === 'Enter') end(true); if (e.key === 'Escape') end(false); }); i.addEventListener('blur', () => end(true));
}
act.moved = () => { if (!viewer || S.compare) return; paint(); legend(); readout(); }; act.redraw = () => { viewer?.draw(); lightRows(); }; act.lit = lightRows; act.onTheme = () => { viewer?.theme(); paint(); }; addEventListener('ratchet-theme', () => { act.onTheme(); emit(); }); window.ratchetLook.onUnits = act.units; act.reactions = reactions;
act.viewDir = () => viewer?.v.toArray();
if (viewer) { let back = null; viewer.onDraw.push(() => { const p = S.picking; if (!p?.live || p.faces.length) return; const f = across(), now = f?.back ? `${f.body}:${f.face}` : null; if (now !== back) { back = now; emit(); } }); }   // the part was turned: another face is at the back
if (viewer) { viewer.onDraw.push(() => viewName(viewer)); useViewer(viewer); mountAnnotations(viewer); mountDimensions(viewer, $('#ov'), $('#tags')); mountAreaGrips(viewer, $('#ov'), $('#tags')); }

// ---------------------------------------------------------------- clicks, fields, keys
function run(todo, ...more) {
  const i = todo.indexOf(':'), name = i < 0 ? todo : todo.slice(0, i), rest = i < 0 ? '' : todo.slice(i + 1), f = act[name]; if (!f) return console.warn(`Studio has no action ${name}`);
  const args = !rest ? [] : !more.length && f.length < 2 ? [rest] : rest.split(':'); return f(...args, ...more);
}
const asButton = () => (inRun() ? 'stop' : undefined);   // Enter and Ctrl+S do what the button of the card says
act.findAny = () => { const on = document.activeElement; if (!on?.closest('#pop')) opener = on; S.cmd = { q: '', at: 0 }; S.pop = 'cmd'; readParts(); emit(); drawNow(); $('#cmdq')?.focus(); };
let opener = null;   // what a key opened the menu from: the focus goes back there
const entries = () => [...document.querySelectorAll('#pop a[href], #pop button:not([disabled]), #pop input')];
const land = (el) => { el.tabIndex = -1; el.focus(); el.addEventListener('blur', () => el.removeAttribute('tabindex'), { once: true }); };   // the keyboard goes into a card or a box as a whole, Tab from there into its first field. Only for that long: a click of the mouse beside a field must not take the keys from the model
function intoMenu(from) { if (!from.closest?.('#pop')) opener = from; emit(); drawNow(); if (!S.pop) return opener?.focus?.(); if (S.pop !== 'cmd') { const first = entries()[0]; if (first) first.focus(); else land($('#pop')); } }
function outOf(sel, was) { drawNow(); if (document.activeElement !== document.body) return; const row = sel && $(`#tree [data-do="select:${CSS.escape(sel)}"]`); if (was) (S.picking ? $('#gl') : opener?.isConnected ? opener : null)?.focus(); else row?.focus(); }   // what had the keyboard has closed: a menu gives it to the model when a face is asked for, else to its button; a card to its row
function keepPlace(t, n) { const on = document.activeElement; if (on !== t && on !== document.body) return; if (!t.isConnected) $('#tree button')?.focus(); else if (n) setTimeout(keepPlace, 100, t, n - 1); }   // a button pressed by key that goes away, some only once the server has answered: the keyboard goes on in the list
addEventListener('click', (e) => {
  const file = e.target.closest('a[download]'); if (file && /^\/(api|parts)\//.test(file.getAttribute('href'))) { e.preventDefault(); act.saveFile(file.href, file.download); }
  const t = e.target.closest('[data-do]'), pop = e.target.closest('#pop'), was = S.pop; if (t?.matches('.dimv') && t.querySelector('input')) return;
  if (t && !t.disabled) { const at = t.closest('#item') ? null : t.closest('#tools, #tree, #left, #top, #hist, #ai, #strip'); const sel = S.sel; if (at) S.popIn = `#${at.id}`; run(t.dataset.do); if (e.detail && S.pop && S.pop !== was && !pop) opener = t; if (!e.detail && S.pop && S.pop !== was) intoMenu(t); if (!e.detail && at) keepPlace(t, 50); if (S.pop && S.pop === was && t.dataset.do !== `openPop:${was}`) { S.pop = null; emit(); } if (!e.detail && pop && !S.pop) outOf(null, true); if (e.detail || !e.isTrusted) return; if (t.matches('#tree .rb') && S.sel && S.sel !== sel) { drawNow(); if (document.activeElement === t && !$('#item').hidden) land($('#item')); } else if (sel && !S.sel) outOf(sel); }
  else if (was && !pop) { S.pop = null; emit(); }
});
// The first click into a number selects all of it, so what is typed takes its place. A second click sets the cursor, a drag selects what it covers
{ let first = null; const number = (t) => t?.matches?.('input[inputmode="decimal"]'); addEventListener('pointerdown', (e) => { first = number(e.target) && document.activeElement !== e.target ? e.target : null; }, true);
  addEventListener('dblclick', (e) => { if (number(e.target)) e.target.select(); });   // a double click marks one word, or nothing beside the number: what is typed must not land behind it
  addEventListener('focusin', (e) => { if (!first && number(e.target) && e.target.closest('#item, #pop')) e.target.select(); });
  addEventListener('click', () => { const t = document.activeElement, was = first; first = null; if (was && number(t) && (t === was || (t.id && t.id === was.id)) && t.selectionStart === t.selectionEnd) t.select(); }); }
act.nameRow = (id = S.sel) => {   // the name is typed in the row itself. Enter or a click elsewhere keeps it, Escape does not
  if (/^geometry\/mp\/\d+$/.test(id || '') && !isFrame()) { S.body = null; act.setBody(setup().mating_parts[+id.slice(12)].name); if (S.sel === id) { S.focusField = 'name'; emit(); } return; }   // a part is named in its card: joints and regions follow the name
  if (!NAMED.test(id || '') || isFrame() || S.saving) return; S.naming = id; emit(); drawNow(); const i = $('#rowname'); if (!i) { S.naming = null; return emit(); } i.focus(); i.select(); let over = false;
  const end = (keep) => { if (over) return; over = true; const v = i.value; S.naming = null; if (keep) act.renameRow(id, v); emit(); drawNow(); $(`#tree [data-do="select:${CSS.escape(id)}"]`)?.focus(); };
  i.addEventListener('keydown', (e) => { e.stopPropagation(); if (e.key === 'Enter') end(true); if (e.key === 'Escape') end(false); }); i.addEventListener('blur', () => end(true));
};
addEventListener('keydown', (e) => { if (e.key !== 'F2' || e.ctrlKey || e.altKey) return; const at = document.activeElement?.closest?.('#tree [data-dbl^="nameRow:"]')?.dataset.dbl.slice(8) || S.sel; if (NAMED.test(at || '') || /^geometry\/mp\//.test(at || '')) { e.preventDefault(); act.nameRow(at); } });
addEventListener('dblclick', (e) => { const t = e.target.closest('[data-dbl]'); if (t) run(t.dataset.dbl); });
addEventListener('focusout', (e) => { if (e.target._kept) e.target.dispatchEvent(new Event('change', { bubbles: true })); });   // a value typed before the card was redrawn: the browser no longer sees it as a change
addEventListener('change', (e) => { e.target._kept = false; const t = e.target.closest('[data-change]'); if (t) run(t.dataset.change, t.dataset.dof ? [+t.dataset.dof, t.checked] : t.type === 'checkbox' ? t.checked : t.value); });
addEventListener('input', (e) => { if (e.target.dataset.size) act.sized(e.target.dataset.size, e.target.value, true); if (e.target.dataset.wide) act.wideTo(e.target.dataset.wide, e.target.value, true); if (e.target.id === 'cmdq') { S.cmd = { q: e.target.value, at: 0 }; emit(); } if (e.target.id === 'cut') { S.cut = +e.target.value; emit(); } });
const oldPage = () => { try { return Object.keys(localStorage).some((k) => k.startsWith('loop-ui-')); } catch { return false; } };   // the user knows the old page's keys
addEventListener('beforeunload', (e) => { if (dirty() || inUse()) e.preventDefault(); });   // a card with values that were never applied, or a program in the terminal
const VIEW = ['iso', 'front', 'top', 'right', 'back', 'left', 'bottom'], MODE = ['setup', 'results', 'make'];
addEventListener('keydown', (e) => {   // what is still to be drawn comes first. When that took away what had the focus, the key goes to what has it now
  if (!e.isTrusted) return; drawNow(); if (e.target.isConnected) return; e.stopImmediatePropagation(); if (!(document.activeElement || document.body).dispatchEvent(new KeyboardEvent('keydown', e))) e.preventDefault();
}, true);
addEventListener('keydown', (e) => {
  const inField = e.target.closest?.('input:not([type=range]):not([type=checkbox]), textarea, select'), c = e.ctrlKey || e.metaKey, k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (k === 'Escape') { if (e.target.closest?.('#term')) return; const x = e.target, sel = S.sel, card = x.closest?.('#item');
    if (inField && card && x.matches('input[data-change]') && !x._wrong && x.value !== x.defaultValue) { x.value = x.defaultValue; x._kept = false; if (!S.draft && !S.pop) return x.select?.(); }   // what was typed goes first, and never counts: the field shows what the setup has. The next Escape closes the card
    if (inField) x.blur(); if (S.pop && opener?.isConnected && x.closest?.('#pop')) opener.focus(); act.close(); if (card) outOf(sel); return; } if (e.target.closest?.('#term')) return;
  if (c && k === 'k') { e.preventDefault(); return act.findAny(); }
  if (e.target.id === 'cmdq') { const L = hits(), d = { ArrowDown: 1, ArrowUp: -1 }[k]; if (d) { e.preventDefault(); S.cmd.at = (S.cmd.at + d + L.length) % (L.length || 1); emit(); } else if (k === 'Enter') { e.preventDefault(); $(`#cmd-${Math.min(S.cmd.at, L.length - 1)}`)?.click(); } return; }
  if (e.target.closest?.('#pop') && e.target.id !== 'cmdq' && /^(Arrow(Up|Down)|Tab|Home|End)$/.test(k) && !(k !== 'Tab' && e.target.matches('input, select'))) { const L = entries(), i = L.indexOf(e.target), n = L.length; e.preventDefault(); return L[k === 'Home' ? 0 : k === 'End' ? n - 1 : (i + (k === 'ArrowUp' || (k === 'Tab' && e.shiftKey) ? -1 : 1) + n) % n]?.focus(); }
  if (c && k === 'Enter') { e.preventDefault(); S.pop = null; emit(); return act.check(); } if (c && k === 's') { e.preventDefault(); if (inField) e.target.blur(); if (S.draft) act.applyDraft(asButton()); else if (S.picking) act.applyFaces(asButton()); return; } if (inField) { if (k === 'Enter' && e.target.matches('#item input')) { e.target.blur(); if (S.size && !wrongText()) act.applySize(); if (dirty() && (!S.problems.length || S.problems.server)) act.applyDraft(asButton()); } return; }
  if (c && k === 'z' && !e.shiftKey) { e.preventDefault(); return act.undo(); } if (c && (k === 'y' || (k === 'z' && e.shiftKey))) { e.preventDefault(); return act.redo(); } if (c) return;
  if (e.altKey) { const v = VIEW[e.code.replace('Digit', '') - 1]; if (v) { e.preventDefault(); act.look(v); } return; }
  if (!S.letters && k.length === 1 && k !== ' ') return;   // for who dictates, or hits a key by accident: only keys with Ctrl or Alt, the arrows and the like are left
  const onView = e.target === document.body || e.target.id === 'gl'; if (onView && (k === ',' || k === '.')) { e.preventDefault(); return act.stepFace(k === '.' ? 1 : -1); }
  if (onView && keyed && S.hoverFace && (k === ' ' || (k === 'Enter' && !S.picking?.faces.length))) { e.preventDefault(); return viewer.onClick(e, k === ' ' && e.shiftKey ? 2 : 0, keyed); }
  if (onView && k === ' ' && $('#tools [data-do="toggle:playing"]')) { e.preventDefault(); return act.toggle('playing'); }
  if (k === 'Enter' && S.picking && !e.target.closest('button')) return act.applyFaces(); const A = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[k];
  if (A) { if (onView) { e.preventDefault(); const d = e.shiftKey ? 90 : 15; viewer?.turn(A[0] * d, A[1] * d); } return; }
  const n = '123'.indexOf(k); if (n >= 0) { act.setMode(MODE[n]); if ( !kept('told:keys', 0) && oldPage()) { keep('told:keys', 1); act.say('Keys 1 to 3 now open Setup, Results and Make. In the old page 1 was Results and 2 was Files.'); } return; } if (!viewer && 'fghmnpz'.includes(k)) return;
  const menuOf = (p) => { if (isFrame() || S.gone || !S.b) return; if (!['shape', 'loads'].includes(S.mode)) act.setMode('setup'); S.popIn = '#tools'; if (S.pop !== p) act.openPop(p); intoMenu(e.target); };
  ({ s: () => menuOf('insert-support'), l: () => { if (menu(setup(), 'load').length) menuOf('insert-load'); }, j: () => { if ((S.draft || S.b?.setup)?.mating_parts?.length) menuOf('insert-connection'); }, a: () => menuOf('picker'), m: () => { if (S.M && S.mode !== 'make') act.setTool('measure'); }, d: () => { if (S.mode === 'results' && S.M?.bodies.some((b) => b.disp)) act.toggle('deform'); }, r: () => { if (S.b?.results) act.openReport(); },
    v: () => nextShown(e.shiftKey ? -1 : 1), c: () => { if (!$('#tools [data-do="openPop:colours"]')) return; if (S.pop !== 'colours') act.openPop('colours'); intoMenu(e.target); },
    h: () => (e.shiftKey ? act.showAll() : act.hideIt()), i: () => act.onlyIt(),
    f: act.fitView, z: act.zoomFace, Home: () => act.look('home'), '?': () => { act.openPop('keys'); intoMenu(e.target); }, '[': () => act.panel('left'), ']': () => act.panel('right'), q: () => { if (S.mode === 'results') act.setTool('probe'); }, g: () => act.toggle('section'), n: () => act.toggle('wire'), p: act.picture, b: () => act.faceBehind?.(), '+': () => viewer.zoom(0.85), '=': () => viewer.zoom(0.85), '-': () => viewer.zoom(1.18), Delete: () => { if (S.sel && !isFrame() && /\/|^conn/.test(S.sel) && !S.sel.startsWith('rx/')) act.removeRow(S.sel); } })[k]?.();
});

// ---------------------------------------------------------------- the pointer on the model
// By the keyboard: from face to face in the order of their numbers, turned to where the face can be seen. It is under the pointer then, as if the mouse were on it; the space bar is the click
let keyed = null;
act.colourMenu = () => { act.setMode('results'); if (S.pop !== 'colours') act.openPop('colours'); }; act.lowLabel = () => { act.setMode('results'); act.lowest(); }; act.probeBy = (way) => { act.setMode('results'); act.reads(way); if (S.tool !== 'probe') act.setTool('probe'); };   // straight from the search
act.bendSize = () => { act.setMode('results'); if (!S.deform) act.toggle('deform'); drawNow(); $('#bendk')?.focus(); }; act.ownMaterial = () => { act.jump('material'); act.newMat(''); }; act.pickAnalysis = () => { if (S.mode === 'make') act.setMode('setup'); if (S.pop !== 'picker') act.openPop('picker'); };
const nextShown = (d) => { if (S.mode !== 'results') return; const L = [...document.querySelectorAll('#tree [data-do^="setShow:"]')].filter((x) => x.checkVisibility()), i = L.findIndex((x) => x.dataset.do === `setShow:${S.show}`); if (L.length > 1) L[i < 0 ? 0 : (i + d + L.length) % L.length].click(); };   // the rows under Show, as they stand
act.playIt = () => { act.setMode('results'); if (!S.playing) act.toggle('playing'); }; act.pickCompare = () => { act.setMode('results'); if (S.pop !== 'compare') act.openPop('compare'); };
act.stepFace = (d) => {
  if (!viewer || !S.M || S.compare || isFrame() || S.mode === 'make') return; const L = S.M.bodies.filter((b) => !S.hidden[b.id]).flatMap((b) => facesIn(b).sort((x, y) => x - y).map((face) => ({ body: b.id, face }))); if (!L.length) return;
  const from = S.hoverFace || S.face, i = from ? L.findIndex((x) => x.face === from.face && x.body === from.body) : -1, to = L[i < 0 ? (+d > 0 ? 0 : L.length - 1) : (i + +d + L.length) % L.length];
  keyed = viewer.seen(to.body, to.face); if (!keyed) return; S.hoverFace = to; under(faceWords(keyed, round(keyed), plain() ? itemAt(keyed)?.name : '')); marks(viewer); viewer.draw();
};
const itemAt = (p, c = chosen()) => items(setup()).find((i) => (c == null || !i.id.startsWith('step/') || i.id.startsWith(`step/${c}/`)) && (i.on.some((o) => o.body === p.body && o.faces.includes(p.face)) && (!i.area || inArea(i.area, p.at))) || (i.body2 === p.body && i.faces2?.includes(p.face)));   // a load of another load case than the chosen one does not answer: the face can get a load in this one
function round(p) {   // { word, v }: a full circle by its diameter, a rounding by its radius. The engine measured the radius on the CAD face; the box around a quarter circle is only as wide as its radius
  const f = numbered(p.body) && (S.b?.faces || []).find((x) => x.id === p.face); if (!f || !/cyl/i.test(f.type) || !(f.radius > 0)) return null;
  const full = f.sweep_deg != null ? f.sweep_deg > 350 : f.bbox && [0, 1, 2].filter((i) => Math.abs(f.bbox[i + 3] - f.bbox[i] - 2 * f.radius) < 0.02 * f.radius).length > 1; return full ? { word: 'Diameter', v: 2 * f.radius } : { word: 'Radius', v: f.radius };
}
if (viewer) {
  const near = (e) => { let p = viewer.pick(e); for (let i = 0; i < 8 && !p; i++) p = viewer.pick({ clientX: e.clientX + 4 * Math.cos(i * Math.PI / 4), clientY: e.clientY + 4 * Math.sin(i * Math.PI / 4) }); return p; };   // a click just beside a thin face means that face
  viewer.onClick = (e, button, at) => {
    if (S.compare || S.drag) return; const p = at || (keyed?.behind && keyed) || near(e); keyed = null; S.pop = null; if (p && S.body && S.body !== p.body) S.body = null; if (S.picking) { if (p && button === 0) (e.altKey ? act.pickOnly : act.togglePick)(p); else emit(); return; } if (button === 0 && (act.placeArea(p, e) || (!/probe|measure/.test(S.tool) && S.mode !== 'make' && act.placeAxis(p)))) return;
    if (button === 0 && S.tool === 'probe') { if (onFace(p)) return; if (p) { addPin({ body: p.body, face: p.face, tri: p.tri, w: p.w, mesh: null }); } return emit(); } if (button === 0 && S.tool === 'measure') { if (p) S.measure = { pts: S.measure?.pts.length === 1 ? [...S.measure.pts, p.at] : [p.at] }; return emit(); }
    S.selDim = null; if (p && isFrame()) { S.sel = S.sel === `bar/${p.face - 1}` ? null : `bar/${p.face - 1}`; return emit(); } if (!p) { S.sel = S.face = S.body = null; return emit(); } const it = button === 0 && plain() ? itemAt(p) : null;
    if (it && S.sel !== it.id) { S.sel = it.id; S.face = null; } else if (S.mode !== 'make' && !S.draft) { S.sel = null; S.face = S.face?.face === p.face && S.face.body === p.body && button === 0 ? null : { face: p.face, body: p.body, at: p.at, round: round(p) }; } emit();
  };
  viewer.boxing = act.boxing; viewer.onBox = act.pickBox;
  let wait = 0, mouse = null;
  act.faceBehind = () => {   // the next face behind the pointer, shown through the part; a click or the space bar picks it
    if (!mouse || S.compare || S.mode === 'make' || isFrame()) return; const L = viewer.pick(mouse, true); if (L.length < 2) return; const h = S.hoverFace, i = L.findIndex((x) => x.face === h?.face && x.body === h?.body), p = L[(Math.max(i, 0) + 1) % L.length];
    keyed = { ...p, behind: true }; S.hoverFace = { face: p.face, body: p.body, over: p !== L[0] }; under(faceWords(p, round(p), plain() ? itemAt(p)?.name : '')); marks(viewer);
  };
  $('#gl').addEventListener('pointermove', (e) => { mouse = { clientX: e.clientX, clientY: e.clientY }; if (S.drag || viewer.turning) under(); if (wait || S.drag || viewer.turning) return; wait = requestAnimationFrame(() => { wait = 0; keyed = null; const h = S.mode !== 'make' && !S.compare && !viewer.turning && !isFrame() ? near(e) : null, p = h, a = S.hoverFace; under(h ? faceWords(h, round(h), plain() ? itemAt(h)?.name : '') : ''); if (a?.face === p?.face && a?.body === p?.body) return; S.hoverFace = p ? { face: p.face, body: p.body } : null; marks(viewer); }); });
  $('#gl').addEventListener('pointerleave', () => { mouse = null; under(); if (S.hoverFace) { S.hoverFace = null; marks(viewer); } });
  $('#gl').addEventListener('webglcontextlost', (e) => { e.preventDefault(); S.nogl = true; emit(); }); $('#gl').addEventListener('webglcontextrestored', () => { S.nogl = false; viewer.theme(); emit(); });
}

onChange(render); wirePanes(); window.studio = { S, act, viewer, verdict, faceOf, facesOf };
if (!pid) location.replace('/'); else begin(pid).then(() => { if (S.gone) return; pinsBack(); emit(); listen(from); cadOpened(); if (q.has('guide')) firstSteps(); });
document.fonts?.ready.then(() => { viewer?.size(); emit(); });
