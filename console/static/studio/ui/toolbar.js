// Tools of the current mode (top left of the view) and the view controls (top right).
import { S, isFrame } from '../store.js';
import { menu } from '../offers.js';
import { setup } from '../view/pick.js';
import { weak } from './readout.js';
import { $, put, icon } from './dom.js';
let narrow = false;   // too little room for the words (studio.css, 649 px): the name is then in the tooltip
const t = (ic, name, todo, on, tip = '') => { if (narrow) tip = tip ? `${name}, ${tip}` : name; return `<button type="button" class="tb ${on ? 'on' : ''}" data-do="${todo}" ${on == null ? '' : `aria-pressed="${!!on}"`} aria-label="${name}" ${tip ? `title="${tip}" data-tip="${tip}"` : ''} ${S.gone && todo.startsWith('openPop:insert') ? 'disabled' : ''}>${icon(ic)}<span>${name}</span></button>`; }, sep = '<span class="sep"></span>';
export const VIEWS = [['iso', 'Iso'], ['front', 'Front'], ['top', 'Top'], ['right', 'Right'], ['back', 'Back'], ['left', 'Left'], ['bottom', 'Bottom']];   // in the order of Alt+1 to Alt+7 (main.js)
export function toolbar() {
  narrow = $('#stage').clientWidth < 650;
  const has = (k) => S.M?.bodies.some((b) => b[k]), frame = isFrame(), seen = S.M && S.sees && S.sees !== 'cad' ? sep + t('result', has('fields') && S.M.bodies.some((x) => x.fields.stress || x.fields.mises) ? 'Show stress' : 'Show result', 'stress', S.mode === 'shape') : '', read = S.M ? t('ruler', 'Measure', 'setTool:measure', S.tool === 'measure', 'Key M') + t('section', 'Section', 'toggle:section', S.section, 'Key G') : '';
  const add = frame ? '' : t('fixed', 'Support', 'openPop:insert-support', S.pop === 'insert-support' ? true : null, 'Key S') + (menu(setup(), 'load').length ? t('force', 'Load', 'openPop:insert-load', S.pop === 'insert-load' ? true : null, 'Key L') : '') + (S.b?.setup?.mating_parts?.length || S.draft?.mating_parts?.length ? t('bonded', 'Joint', 'openPop:insert-connection', null, 'Key J') : '') + (S.M ? t('plus', 'Part', 'addPart') : ''), both = add + (add && read ? sep : '') + read + seen;
  put($('#tools'), {
    shape: both, loads: both,
    results: (S.M && S.sees !== 'cad' ? t('probe', 'Probe', 'setTool:probe', S.tool === 'probe', 'Key Q') : '') + read + (has('disp') ? t('deform', 'Bend', 'toggle:deform', S.deform, 'Key D') + t(S.playing ? 'pause' : 'play', S.playing ? 'Pause' : 'Play', 'toggle:playing', S.playing, 'Space') : '') + (S.M && S.sees && S.sees !== 'cad' && S.show !== 'worst_case' ? t('colours', 'Colours', 'openPop:colours', S.pop === 'colours' || (S.fit && S.show === 'stress') || S.band || weak(), 'Key C') : '') + (S.hist.length && S.b?.setup && !frame ? t('compare', 'Compare', 'openPop:compare', !!S.compare) : ''),
    make: '',
  }[S.mode]);
  const g = $('#tools'); g.hidden = !g.firstChild; g.dataset.pop = S.pop || '';
  put($('#viewctl'), t('fit', 'Fit', 'fitView', null, 'Key F') + sep + VIEWS.slice(0, 4).map(([v, n], i) => `<button type="button" class="tb side" data-do="look:${v}" title="Alt+${i + 1}">${n}</button>`).join('') + `<button type="button" class="tb views" data-do="openPop:view" aria-haspopup="menu">View${icon('down')}</button>` + sep + t('mesh', 'Mesh', 'toggle:wire', S.wire, 'Key N'));
  for (const id of ['#tools', '#viewctl']) one($(id));
}
const one = (bar, to) => { const L = [...bar.querySelectorAll('button')], on = to || L.find((b) => b === document.activeElement) || L.find((b) => b === bar.last) || L[0]; bar.last = on; for (const b of L) b.tabIndex = b === on ? 0 : -1; };   // a toolbar is one stop for Tab; the arrows go through it
for (const bar of [$('#tools'), $('#viewctl')]) bar?.addEventListener('pointerover', (e) => { const b = e.target.closest('.tb'), w = b?.querySelector('span'); if (w) b.title = [w.offsetParent ? '' : w.textContent, b.dataset.tip].filter(Boolean).join(', '); });   // without room for its word the button says it here
for (const bar of [$('#tools'), $('#viewctl')]) bar?.addEventListener('keydown', (e) => {
  const L = [...bar.querySelectorAll('button')].filter((b) => b.offsetParent), i = L.indexOf(e.target), to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: L.length - 1 }[e.key]; if (i < 0 || to == null) return;
  e.preventDefault(); e.stopPropagation(); const b = L[(to + L.length) % L.length]; one(bar, b); b.focus();
});
