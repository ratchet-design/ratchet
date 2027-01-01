// Every menu and popover of the page. One is open at a time; Escape or a click outside closes it.
import { S, required } from '../store.js';
import { ANALYSES, GROUPS, known } from '../analyses.js';
import { setup } from '../view/pick.js';
import { steps, stepName } from './history.js';
import { VIEWS } from './toolbar.js';
import { weak, canWeak } from './readout.js'; import { endsMenu } from '../only.js';
import { answer, verdictBox } from './why.js';
import { clock } from './topbar.js';
import { CHOICES, system, unit } from '../units.js';
import { refused } from '../setup.js';
import { menu } from '../offers.js';
import { NAME } from '../items.js';
import { commandBox } from './commands.js';
import { $, put, icon, esc } from './dom.js';
import { recent } from '../open.js';
const it = (name, todo, o = {}) => `<button type="button" role="${o.ck ? `menuitemcheckbox" aria-checked="${!!o.on}` : 'menuitem'}" class="mi ${o.on ? 'on' : ''} ${o.no ? 'cannot' : ''}" data-do="${esc(todo)}" ${o.no ? 'disabled' : ''}>${o.ic ? icon(o.ic, `k-${o.ic}`) : ''}<span>${esc(name)}${o.no ? `<small>${esc(o.no)}</small>` : ''}</span>${o.k ? `<kbd class="mono">${o.k}</kbd>` : ''}</button>`;
const to = (name, href, o = {}) => `<a class="mi" role="menuitem" href="${esc(href)}" ${o.file ? 'download' : ''}><span>${esc(name)}</span></a>`;
export const settings = (at = '') => `/settings.html?part=${encodeURIComponent(S.pid)}${at}`;
const TAG = { live: 'while you drag', release: 'when you let go', check: 'on Check' };
const KEYS = [
  ['View', [['Turn', 'Left or middle drag'], ['Turn by 15°', 'Arrows on the view'], ['Move', 'Right drag'], ['Zoom', 'Wheel, + and −'], ['Centre on a point', 'Double click'], ['Fit', 'F'], ['Zoom to the face', 'Z'], ['Standard views', 'Alt+1 to 7'], ['Section', 'G'], ['Mesh', 'N'], ['Hide a part, show all', 'H, Shift+H'], ['Only this part', 'I'], ['Save a picture', 'P'], ['Left panel, AI pane', '[ and ]']]],
  ['Faces', [['Pick a face', 'Click'], ['Only this face, while picking', 'Alt+click'], ['Faces in a box, while picking', 'Shift+drag'], ['Go from face to face', ', and .'], ['Pick that face', 'Space'], ['Face behind the pointer', 'B'], ['Face menu', 'Right click, Shift+Space']]],
  ['Set up', [['Analysis', 'A'], ['Add a support', 'S'], ['Add a load', 'L'], ['Add a joint', 'J'], ['Apply a card', 'Ctrl+S'], ['Rename a row', 'F2'], ['Remove the selected row', 'Delete'], ['Step back, forward', 'Ctrl+Z, Ctrl+Y'], ['Close, cancel', 'Esc']]],
  ['Results', [['Check', 'Ctrl+Enter'], ['Probe', 'Q'], ['Measure', 'M'], ['Stress, factor, deflection', 'V'], ['Colours', 'C'], ['Bend', 'D'], ['Play', 'Space'], ['Report', 'R']]],
  ['Go to', [['Setup, Results, Make', '1 2 3'], ['Find any setting', 'Ctrl+K'], ['This list', '?']]]];
function box(p) {
  if (p === 'doc') return ['#docbtn', `<div class="menu docs" role="menu">${recent(S.parts, S.pid).map((x) => `<a class="mi ${x.part === S.pid ? 'on' : ''}" role="menuitem" href="/studio.html?part=${encodeURIComponent(x.part)}">${icon('body')}<span>${esc(x.title || x.part)}</span></a>`).join('')}<hr>${it('Open file…', 'openStep', { ic: 'plus' })}${to('All parts', '/')}</div>`];
  if (p === 'more') return ['#top .more', `<div class="menu" role="menu">${it('Keys and mouse', 'openPop:keys', { k: '?' })}${it('Find any setting', 'findAny', { k: 'Ctrl+K' })}${it('First steps', 'guide')}${it('What to ask your AI', 'showIdeas')}<hr>${it('Copy link', 'copyLink')}${it('Duplicate', 'duplicate')}${S.b?.setup?.mating_parts?.length ? it('Split into single parts', 'splitOff') : ''}${S.b?.report ? to('Download all as .zip', `/api/parts/${encodeURIComponent(S.pid)}/deliverable.zip`, { file: true }) : ''}${S.b?.can_upload_step ? it('Replace the STEP file', 'openPop:replace') + it('Take the shape from a CAD program', 'cad') : ''}${it(S.b?.archived ? 'Take out of the archive' : 'Archive this part', 'archive')}<hr>${S.newer ? it(S.installed ? `Get Ratchet ${S.newer}` : `Update Ratchet to ${S.newer}`, 'update') : ''}${to('Settings', settings())}${to('About Ratchet', settings('#about'))}${to('Report a problem', settings('#report'))}</div>`, 'end'];
  if (p === 'keys') return ['#top .more', `<div class="menu keys">${KEYS.map(([name, L]) => `<section><h4>${name}</h4>${L.map(([a, b]) => `<div><span>${a}</span><kbd class="mono">${b}</kbd></div>`).join('')}</section>`).join('')}</div>`, 'end'];
  if (p === 'jobs') return ['#jobs', `<div class="menu joblist"><h3>Running now</h3>${S.jobs.map((j) => `<div class="job"><div><b>${esc(j.title || j.part)}</b><span>${esc(j.what === 'waiting' ? '' : j.what || '')}</span></div><span class="mono">${clock(j.seconds)}</span><button type="button" class="btn" data-do="stopJob:${esc(j.part)}">Stop</button><p>${esc(j.what === 'waiting' ? 'Waiting for its turn' : j.label || 'Starting')}${j.left ? `, about ${clock(j.left)} left` : ''}</p><i class="pg"><i style="transform:scaleX(${+j.share || 0})"></i></i></div>`).join('') || '<p>Nothing is running.</p>'}</div>`, 'end'];
  if (p === 'picker') { const s = setup() || {}, no = refused('picker'), why = (a) => (a.on?.(s) ? '' : no[a.id === 'thermalstress' ? 'thermal_stress' : a.id] || ''); return ['#apick', `<div class="pick" role="menu">${GROUPS.map(([g, l]) => `<h4>${l}</h4>${ANALYSES.filter((a) => a.group === g).map((a) => `<button type="button" role="menuitemcheckbox" aria-checked="${!!a.on?.(s)}" class="an ${a.on?.(s) ? 'on' : ''}" data-do="setAnalysis:${a.id}" ${known(a) && !why(a) ? '' : 'disabled'} ${why(a) ? `title="${esc(why(a))}"` : ''}>${icon(a.icon)}<b>${a.name}</b><span>${esc(why(a) || a.ask)}</span><i>${known(a) ? TAG[a.update] : ''}</i>${answer(a)}</button>`).join('')}`).join('')}</div>`]; }
  if (p?.startsWith('insert-')) { const [k, j] = p.slice(7).split('@'), no = refused(k); return [j ? `#tree [data-do="openPop:${p}"]` : `#add-${k}, #tools [data-do="openPop:insert-${k}"]`, `<div class="menu" role="menu">${menu(setup(), k).filter((i) => !j || i !== 'step').map((i) => it(NAME[i], j ? `insertIn:${j}:${i}` : `insert:${i}`, { ic: i, no: no[i] })).join('')}${k === 'load' && !j && menu(setup(), 'support').includes('heat') ? it(NAME.heat, 'insert:heat', { ic: 'heat', no: refused('support').heat }) : ''}</div>`]; }
  if (p === 'view') return ['#viewctl .views', `<div class="menu" role="menu">${VIEWS.map(([v, n], i) => it(n, `look:${v}`, { k: `Alt+${i + 1}` })).join('')}<hr>${it('Perspective', 'toggle:ortho', { ck: true, on: !S.ortho })}${it('Save a picture', 'picture', { k: 'P' })}${S.b?.results ? it('Put this view in the report', 'toReport') : ''}${it('Copy the picture', 'copyPicture')}</div>`, 'end'];
  if (p === 'units') return ['#top .units', `<div class="menu" role="menu">${CHOICES.map(([k, t]) => it(t, `units:${k}`, { ck: true, on: k === system() })).join('')}</div>`, 'end'];
  if (p === 'colours') { const ck = (name, todo, on) => it(name, todo, { ck: true, on }); return ['#tools [data-do="openPop:colours"]', `<div class="menu" role="menu">${['stress', 'mises_worst', 's1'].includes(S.show) ? ck('Fit to this part', 'toggle:fit', S.fit) : ''}${ck('In ten bands', 'band', S.band)}${canWeak() ? ck(`Grey what has the needed ${required()}`, 'weak', weak()) : ''}${endsMenu(ck)}</div>`]; }
  if (p === 'compare') return ['#tools [data-do="openPop:compare"]', `<div class="menu cmpm" role="menu"><p>Compare the shape on screen with</p>${steps().map((h, i) => (h.id === S.at ? '' : it(`${i}  ${stepName(h.start ? null : h)}`, `compareWith:${h.id}`))).join('')}</div>`];
  if (p === 'block') return ['#strip [data-do="openPop:block"]', `<div class="menu why"><h3>A block by size</h3><p>A solid rectangular block, with no holes or cut-outs. It replaces the sample bar, and clears the supports, loads and results made on the bar.</p>${['Length', 'Width', 'Thickness'].map((n, i) => `<label class="f"><span>${n}</span><span class="inp"><input id="blk-${i}" class="mono" inputmode="decimal" value="${(system() === 'si' ? [100, 50, 10] : [4, 2, 0.5])[i]}"><i>${unit('len')[0]}</i></span></label>`).join('')}<div class="bt"><button type="button" class="btn go" data-do="makeBlock">Make the block</button></div></div>`];
  if (p === 'replace') return ['#strip [data-do="replaceStep"], #top .more', `<div class="menu why"><h3>Replace the shape</h3><p>${S.b?.sample_geometry ? 'The setup and results of the sample go away with it.' : 'Supports and loads stay on the faces that remain. Undo brings the old shape back.'}</p><div class="bt"><button type="button" class="btn go" data-do="pickStep">Choose a STEP file</button><button type="button" class="btn" data-do="close">Cancel</button></div></div>`, S.b?.sample_geometry ? '' : 'end'];
  if (p === 'cmd') return ['#find', commandBox()];
  if (p === 'verdict') return ['#chip', verdictBox(), 'end'];
  return null;
}
const CALLED = { doc: 'Parts', picker: 'Analysis', view: 'Views', keys: 'Keys and mouse', jobs: 'Running now', verdict: 'Verdict', cmd: 'Find any setting', block: 'A block by size', replace: 'Replace the shape' };   // for a screen reader; the others are called as their button
export function popover() {
  const el = $('#pop'), b = S.pop && box(S.pop); el.hidden = !b; if (!b) { el._h = null; el.innerHTML = ''; return; }
  const all = [...document.querySelectorAll(b[0])], a = all.find((x) => S.popIn && x.closest(S.popIn)) || all.at(-1), name = CALLED[S.pop] || a?.getAttribute('aria-label') || a?.textContent.trim() || ''; put(el, b[1].replace(/^<div class="([^"]*)"( role="menu")?/, (_, c, menu) => `<div class="${c}" role="${menu ? 'menu' : 'dialog'}" aria-label="${esc(name)}"`)); if (!a) { el.hidden = true; return; }   // the button that was pressed, when two open the same menu
  const r = a.getBoundingClientRect(), w = el.offsetWidth, h = el.offsetHeight, end = b[2] === 'end';
  el.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, end ? r.right - w : r.left))}px`; el.style.top = `${Math.max(8, Math.min(innerHeight - h - 8, r.bottom + 6))}px`;
}
