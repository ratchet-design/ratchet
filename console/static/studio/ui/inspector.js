// What floats over the 3D view: the card of the selected row, the menu of a clicked face, a lost face, and the one message bar.
import { S, act, building, inRun, fmtDim, lostFaces, damaged, lostSteps, noPicture, isFrame } from '../store.js';
import { faceName, faceOf, bendOf, mainBody, numbered, setup, thinAxis } from '../view/pick.js';
import { menu } from '../offers.js';
import { pickWords, pickOf, pickedOn, refused, chosen, across, acrossWords, rest, more } from '../setup.js';
import { NAME } from '../items.js'; import * as M from '../model.js';
import { urgent, notice } from './notice.js';
import { guideBar } from './guide.js';
import { pretty } from '../items.js'; import { peakFaces } from '../zones.js';
import { rowCard, card, facts } from './card.js';
import { solidWords } from './tree.js';
import { makeCard, frameCard } from './make.js';
import { lighterCard } from './lighter.js';
import { lightestCard, chartCard } from './sizes.js';
import { cadCard } from '../cad.js';
import { show, unit, inUnits } from '../units.js'; import { cutPlace, cutForce } from '../cut.js'; import { readBar } from '../onface.js';
import { sizeRows, rowAt } from '../edit.js';
import { $, put, icon, esc } from './dom.js';
import { bodyTitle } from '../../names.js';
const bar = (inner, cls = '', role = '') => `<div class="float barin ${cls}" ${role ? `role="${role}"` : ''}>${inner}</div>`, btn = (t, todo, cls = '', off = false) => `<button type="button" class="btn ${cls}" data-do="${esc(todo)}" ${off ? 'disabled' : ''}>${esc(t)}</button>`;
// What the clicked face can get, each kind with one click. Short names; the full one is in the tooltip
const TILE = { displacement: 'Partly held', cylindrical: 'Hinge', remote_disp: 'From a point', spring: 'Spring', bearing: 'Bearing', remote_force: 'From a point', joint: 'Assembly', depth: 'Liquid', heat: 'Temperature', film: 'Air', flux: 'Heat' }, ROUND = ['cylindrical', 'bearing'];
function tiles(flat) {
  const some = (group, title) => { const no = refused(group), L = menu(setup(), group).filter((k) => k !== 'step' && !M.faceless(k) && !(flat && ROUND.includes(k))); if (!flat) L.sort((a, b) => ROUND.includes(b) - ROUND.includes(a)); return L.length ? `<h4>${title}</h4><div class="tiles">${L.map((k) => `<button type="button" data-do="put:${k}" title="${esc(no[k] ? `${NAME[k]}. ${no[k]}` : NAME[k])}" ${no[k] ? 'disabled' : ''}>${icon(k, `k-${k}`)}<span>${esc(TILE[k] || NAME[k])}</span></button>`).join('')}</div>` : ''; };
  return some('support', 'Hold it here') + some('load', `Load it here${setup()?.steps?.length > 1 && chosen() != null ? `, in ${esc(setup().steps[chosen()].name || `Load case ${chosen() + 1}`)}` : ''}`) + (S.M?.bodies.length > 1 ? some('connection', 'Join it here') : '');
}
const LOST = { support: 'fixed', load: 'force', connection: 'bonded' };
function body() {
  if (S.bad || S.compare || (S.picking && !S.picking.live) || !S.b) return ''; const lost = !S.live && lostFaces()[0];
  if (lost?.area && !(S.aim && S.aim === lost.id)) return `<div class="card float warn"><header>${icon(LOST[lost.kind], `k-${LOST[lost.kind]}`)}<h3>Where does ${esc(pretty(lost.name))} go now?</h3></header><p>${esc(lost.text)}</p><footer>${lost.id && lost.key === 'scope' ? btn('Place it again', `areaAgain:${lost.id}`, 'go') : ''}${btn('Leave it there', 'areaKeep', lost.id && lost.key === 'scope' ? '' : 'go')}${lost.id ? btn('Remove it', `removeRow:${lost.id}`) : ''}</footer></div>`;
  if (lost && !lost.area) return `<div class="card float warn"><header>${icon(LOST[lost.kind], `k-${LOST[lost.kind]}`)}<h3>${esc(pretty(lost.name))} lost its face</h3></header><p>${esc(lost.text)}</p><footer>${btn('Pick a face', `repick:${lost.id}:${lost.key || 'scope'}`, 'go')}${btn('Remove it', `removeRow:${lost.id}`)}</footer></div>`;
  if (S.face) {
    const f = faceOf([S.face.face], S.face.body), own = S.face.body === 'part' || S.M.bodies.length === 1, no = !own && numbered(S.face.body), name = own ? faceName(S.face.face) : no ? `${bodyTitle(S.face.body)}, ${faceName(S.face.face).toLowerCase()}` : bodyTitle(S.face.body), about = f ? [f.flat ? ['Area', show(f.area, 'area', f.area < 100 ? 1 : 0), unit('area')[0]] : null, S.face.round && !(own && ['shape', 'setup', 'loads'].includes(S.mode) && rowAt(S.face.face)) && [S.face.round.word, show(S.face.round.v, 'len', 2), unit('len')[0]]].filter(Boolean) : [];
    return card('', name, (about.length ? facts(about) : '') + (own ? sizeRows(S.face.face) : '') + `${isFrame() ? '' : tiles(!!f?.flat)}<div class="acts">${isFrame() ? '' : `${own || no ? `<button type="button" data-do="pickFaces:named_selection">${icon('select')}Name this face</button>` : ''}`}${f?.flat ? `<button type="button" data-do="square">${icon('select')}Look straight at it</button>` : ''}${f ? `<button type="button" data-do="zoomFace" title="Z">${icon('fit')}Zoom to it</button>` : ''}<button type="button" data-do="askAbout">${icon('q')}Ask AI about this</button></div>`);
  }
  if (S.mode === 'make') return makeCard(); if (isFrame()) { const f = frameCard(S.sel); if (f != null) return f; }
  return S.sel === 'lightest' ? lightestCard() : S.sel === 'chart' ? chartCard() : S.sel === 'topo' ? lighterCard() : S.sel === 'cad' ? cadCard() : S.sel ? rowCard(S.sel) : '';
}
export function inspector() {
  put($('#item'), body()); const late = building(); $('#stage').classList.toggle('late', late); put($('#busy'), late ? `<span class="float"><i></i>${inRun() ? `The new shape waits for the check${btn('Stop the check', 'stopCheck')}` : `Building the new shape${S.waiting > 0 ? btn('Stop', 'stopWait') : ''}`}</span>` : ''); const p = S.picking, W = noPicture() || (p && !S.M && !isFrame() && S.b?.faces?.length ? 'Drawing the shape.' : ''), drawn = S.b?.step_export, n = p && pickOf(p), M = S.ai.moving; let b = '';
  if (p && !W) { const on = n ? (p.kind === 'solids' ? (p.out.length ? `${p.out.length} of ${S.b.solids.count} left out. Click a part to leave it out or take it back` : pickWords()) : p.kind === 'solid' ? solidWords(p.solid) : p.also?.length ? `on ${n} faces${pickedOn(p) > 1 ? ` of ${pickedOn(p)} parts` : ''}` : p.kind === 'bolt' && act.holeWords(p.faces, p.body || mainBody()) ? `on ${act.holeWords(p.faces, p.body || mainBody()).toLowerCase()}` : p.shape ? `on ${pretty(p.body)}` : `on ${p.faces.slice(0, 4).map((f) => faceName(f).toLowerCase()).join(', ')}${n > 4 ? ` +${n - 4}` : ''}`) : '';   // a row with a card has its Apply there
    const far = across(), hot = p.kind === 'face_sizing' && !n ? peakFaces() : []; b = bar(`${icon({ named_selection: 'select', topo_keep: 'cut', face_sizing: 'mesh', solids: 'cut' }[p.kind] || p.kind, `k-${p.kind}`)}<span role="status"><b>${esc(p.name)}</b> ${S.toast ? esc(S.toast.t) : n ? esc(on) : esc(pickWords())}</span>${far ? btn(acrossWords(far, n), `pickAcross:${far.face}:${far.body}`) : ''}${hot.length ? btn(`${hot.length > 1 ? `Faces ${hot.join(', ')}` : faceName(hot[0])}, highest stress`, 'pickHot') : ''}${rest() ? btn(pickOf(p) ? 'All other faces too' : 'All other faces', 'pickRest') : ''}${more().map((o) => btn(o.words, `pickMore:${o.kind}`)).join('')}${n > 1 && !p.hits && !['bolt', 'solids', 'solid'].includes(p.kind) ? btn('Clear', 'pickNone') : ''}${p.live ? '' : btn('Apply', 'applyFaces', 'go', !n) + btn('Cancel', 'cancelFaces')}`, 'picking'); }
  else if (S.nogl) b = bar(`${icon('info')}<span>The 3D view lost the graphics card. It comes back by itself; your part is safe.</span>`, '', 'status');
  else if (S.gone) b = bar(`${icon('info')}<span>There is no part with this name any more. It was renamed, moved or deleted.</span><a class="btn go" href="/">All parts</a>`, '', 'alert');
  else if (S.cannot) b = bar(`${icon('info')}<span>${esc(S.cannot)} This page tries again by itself.</span>`, '', 'status');
  else if (S.bad) b = bar(`${icon('info')}<span>${esc(inUnits(S.bad.why))} The last shape that works is still on screen.</span>${btn(`Go back to ${fmtDim(S.bad.dim, S.bad.last)}`, 'goBackTo')}`, 'badbar', 'alert');
  else if (urgent()) b = urgent();
  else if (S.toast) b = bar(`<span>${esc(S.toast.t)}</span>${[S.toast.button || []].flat().map((x) => btn(x.label, x.todo, x.go ? 'go' : '')).join('')}`, '', 'status');
  else if (S.connected === false) b = bar(`${icon('info')}<span>Not connected to Ratchet. The page tries again by itself.</span>`, '', 'status');
  else if (damaged()) b = bar(`${icon('info')}<span>${esc(damaged().text)}</span>${damaged().good ? btn('Put it back', 'restore', 'go') : ''}`, '', 'alert');
  else if (notice()) b = notice();
  else if (W) b = bar(`${icon('info')}<span>${esc(W)}</span>${drawn?.state === 'running' ? btn('Stop', 'drawAgain:stop') : drawn?.state === 'failed' && /try again|you stopped/i.test(drawn.msg) ? btn('Draw it again', 'drawAgain', 'go') : ''}${p && !p.live ? btn('Cancel', 'cancelFaces') : ''}`, '', 'status');
  else if (lostSteps()) b = bar(`${icon('info')}<span>${esc(lostSteps().text)}</span>${btn('Hide', 'hideLostSteps')}`, '', 'status');
  else if (M) b = bar(`${M.who === 'ai' ? '<i class="ai">AI</i>' : ''}<span>${esc(M.why || (M.who === 'ai' ? 'It gave no reason.' : M.who === 'engine' ? `${M.what}.` : 'Changed outside Ratchet.'))}</span>${M.who === 'ai' ? btn('Stop', 'stopAi') : ''}`);
  else if (S.tool === 'probe') b = readBar();
  else if (S.tool === 'measure') b = bar(`<span>${S.measure?.pts.length === 1 ? 'Click the second point.' : 'Click two points to measure between them.'}</span>${btn('Done', 'setTool:select')}`);
  const cut = S.section && S.M && !S.compare && !p && !S.bad, bent = (S.deform || S.playing) && S.M?.bodies.some((x) => x.disp) && S.mode === 'results' && !p && !S.bad;   // the section plane and the size of the bend have their own small bar
  if (cut || bent) b = `${cut ? cutForce() : ''}<div class="float barin sub">${cut ? `<span>Cut across</span>${['x', 'y', 'z'].map((a, i) => `<button type="button" class="tb ${(S.cutAxis || 'xyz'[thinAxis()]) === a ? 'on' : ''}" data-do="cutAxis:${a}">${'XYZ'[i]}</button>`).join('')}<input type="range" id="cut" min="0" max="1" step="0.002" value="0.5" aria-label="Where the cut is"><span class="inp"><input id="cutat" class="mono" inputmode="decimal" value="${show(cutPlace(), 'len')}" aria-label="Place of the cut" data-change="cutAt"><i>${unit('len')[0]}</i></span>` : ''}${bent ? `<label for="bendk">Bend shown ×</label><span class="inp"><input id="bendk" class="mono" inputmode="decimal" value="${bendOf(S.M)}" data-change="setBend"></span>` : ''}</div>` + b;
  if (!p && !S.bad) b = guideBar() + b;
  if (put($('#bar'), b) && cut) $('#cut').value = S.cut;
}
