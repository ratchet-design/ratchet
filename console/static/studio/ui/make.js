// Make in three groups: can it be made, the files, the order. Also the cards of a frame's members.
import { S, act, ask, emit, readPart, verdict, numbers, isFrame } from '../store.js';
import { fileUrl, partUrl } from '../api.js';
import { row, views } from './tree.js';
import { card, facts } from './card.js'; import { prints, printFields, short } from './layers.js';
import { bars, margin } from '../frame.js';
import { show, unit, inUnits } from '../units.js';
import { limitTodo } from './results.js';
import { icon, esc, num } from './dom.js';
import { sendName } from '../../make.js';
import { PROCESS } from '../../status.js';
export { PROCESS };
const made = (p) => PROCESS[p] || String(p).replace(/_/g, ' ');
const hd = (t) => `<div class="hd"><h2>${esc(t)}</h2></div>`, none = (t) => `<p class="none">${t}</p>`;
const RULE = { min_wall: ['Thin wall', 1], min_web: ['Narrow web', 1], min_hole_d: ['Small hole', 1], min_slot: ['Narrow slot', 1], inside_corner_r: ['Sharp inside corner', 1], bend_r: ['Tight bend', 1], uniform_thickness: ['More than one thickness', 1], max_thickness: ['Too thick', 1], flat_stock: ['Not a flat piece'], through_features: ['Cut does not go through', 1], laser_7xxx_2xxx: ['Laser on this alloy', 1], reachable: ['A tool cannot reach it'], hole_depth: ['Deep hole', 0, '× d'], pocket_depth: ['Deep pocket', 0, '× width'], revolution: ['Not round about one axis'], overhang: ['Steep overhang', 0, '°'], knife_edge: ['Thin edge', 0, '°'] };   // the rules of dfm.py: plain name, a length?, else its unit
const step1 = (t, todo, about) => `<div class="bt" style="padding: 0 12px 8px"><button type="button" class="btn" style="flex: 1" data-do="${esc(todo)}" title="${esc(about)}">${esc(t)}</button></div>`;   // the next step of a group, as wide as the panel
const rule = (c) => (RULE[c.rule] || [c.rule || 'Rule'])[0], noFlat = () => (S.b.dfm?.violations || []).some((c) => c.rule === 'flat_stock');
const ruled = (c, v) => { const [, len, u] = RULE[c.rule] || []; return v == null || !Number.isFinite(+v) ? v ?? '' : len ? `${show(+v, 'len')} ${unit('len')[0]}` : `${num(+v, v % 1 ? 1 : 0)}${u ? ` ${u}` : c.unit === '%' ? ' %' : ''}`; };
const fresh = (m) => m.process && !S.b.dfm && !S.b.dfm_old && !['running', 'failed'].includes(S.b.dfm_run?.state);   // never looked at: the row of the process says so itself
const looked = (m) => {   // the check of how it is made: what it found, or why it has not looked, with the button that makes it look
  const D = S.b.dfm, run = S.b.dfm_run || {}, bad = D?.violations || []; if (run.state === 'running') return none('Checking the rules of this process.');
  if (D) return bad.length ? bad.map((c, i) => row(`d${i}`, 'close', rule(c), ['reachable', 'revolution', 'flat_stock'].includes(c.rule) ? '' : ruled(c, c.value), { cls: 'fail' })).join('') : none(`No problem found for ${esc(made(D.process || m.process))}.`);
  const look = S.b.cad_step && !isFrame() && m.process ? step1(`Check for ${made(m.process).replace(/^[A-Z](?=[a-z])/, (c) => c.toLowerCase())}`, `setProcess:${m.process}`, `Check the rules of ${made(m.process)}`) : ''; if (fresh(m)) return look;
  return none(run.state === 'failed' ? esc(`Not checked. ${run.msg}`) : S.b.dfm_old ? 'Out of date: the shape or the process changed.' : 'Not checked yet. Choose a process.') + look;
};
const lapsed = () => !S.checked && !!(S.b.results_off || S.b.earlier || S.b.prev_kept || (S.b.geom_newer && S.b.results)), again = () => (S.checking ? 'The check is running. They are for this version when it ends.' : 'Run Check again to order this version.');   // there is a result, of a version before this one
const gone = (ic, name) => `<div class="row"><button type="button" class="rb" disabled title="${esc(`${name}. ${again()}`)}">${icon(ic)}<span class="nm">${esc(name)}</span></button></div>`;
// a file of the list: one to download, or the row that makes it
const link = (f) => { const p = f.path || f; return file(fileUrl(p), /part-drawing\./.test(p) ? `Drawing, ${p.split('.').pop().toUpperCase()}` : sendName(S.pid, p), p, sendName(S.pid, p)); };
const file = (href, name, about, as = '', v = '') => `<div class="row"><a class="rb" href="${esc(href)}" download="${esc(as)}" title="${esc(about)}">${icon('download')}<span class="nm">${esc(name)}</span>${v && `<span class="v">${esc(v)}</span>`}</a></div>`;
const make = (todo, name, about, off) => `<div class="row"><button type="button" class="rb" data-do="${todo}" title="${esc(about)}" ${off ? 'disabled' : ''}>${icon('plus')}<span class="nm">${esc(name)}</span></button></div>`;
views.make = () => {
  const m = S.b.make || {}, files = m.files || [], has = (r) => files.some((f) => r.test(f.path || f)), step = /\.ste?p$/i, shops = (m.vendors || []).length, busy = S.b.step_export?.state === 'running', bare = m.order?.material === '', sold = sells();
  return hd('Can it be made') + (m.process ? row('process', 'settings', m.chosen ? made(m.process) : 'Process', !m.chosen ? 'Not chosen' : fresh(m) ? 'Not checked' : prints() && S.b.print ? short(S.b.print.build_dir) : '', { full: m.chosen ? `Made by ${made(m.process)}. Click to change it` : 'Choose how it is made' }) : '') + looked(m)
    + hd('Files') + (files.length ? files.map(link).join('') : S.b.cad_src || busy ? '' : none('No files yet. Open a STEP file or make a block.')) + (S.b.cad_src && !has(step) ? make('exportStep', busy ? 'Making the STEP file' : 'Make STEP file', 'The shape as a STEP file', busy) : '') + (S.b.cad_step && !isFrame() && !has(/part-drawing\.pdf$/) ? make('makeDrawing', S.drawing ? 'Making the drawing' : 'Make drawing', 'Three views with sizes and holes, as PDF and DXF', S.drawing) : '')
    + (S.b.zip !== false && S.b.report ? file(`${partUrl()}/deliverable.zip`, 'Everything, zip', 'Your own copy, with results and report') : lapsed() ? gone('download', 'Everything, zip') : '') + (S.b.report ? row('report', 'report', 'Report', '', { todo: 'openReport' }) : lapsed() ? gone('report', 'Report') : '') + (lapsed() ? none(again()) : '')
    + hd('Order') + (m.order && !isFrame() && !bare ? row('shop', 'settings', 'Tolerance and finish', given() || 'None given', { full: 'General tolerance, finish, threads and a note for the shop' }) : '') + (sold && S.sel !== 'vendors' ? pieces(' qty') + file(zipUrl(), 'Shop files', zipHas(), '', unproven()) : '') + (verdict().state === 'pass' && sold && shops && S.sel !== 'vendors' ? step1('Order online', 'select:vendors', `${shops} shop${shops > 1 ? 's' : ''}`) : row('vendors', 'link', 'Order online', noFlat() || bare || !shops ? '' : `${shops} shop${shops > 1 ? 's' : ''}`)) + (bare ? step1('Choose a material', 'jump:material', 'An order needs a material') : '');
};
const given = () => { const g = S.b.make?.order?.given || {}; return [g.tolerance, g.finish, Object.values(g.threads || {}).join(', '), g.note && 'Note'].filter(Boolean).join(', '); };
// a drill of this size is for these threads: tapping drill sizes, mm
const TAP = { M2: 1.6, 'M2.5': 2.05, M3: 2.5, M4: 3.3, M5: 4.2, M6: 5, M8: 6.8, M10: 8.5, M12: 10.2, M16: 14, M20: 17.5, '4-40 UNC': 2.26, '6-32 UNC': 2.71, '8-32 UNC': 3.45, '10-24 UNC': 3.8, '10-32 UNF': 4.04, '1/4-20 UNC': 5.11, '5/16-18 UNC': 6.53, '3/8-16 UNC': 7.94, '1/2-13 UNC': 10.72 };
const threads = (d) => [...Object.keys(TAP).filter((k) => Math.abs(TAP[k] - d) < 0.06 || k === `M${+d}`), 'H7'];
const shopCard = () => {
  const o = S.b.make?.order || {}, g = o.given || {}, f = (key, name, v, max, L) => `<div class="f"><span>${esc(name)}</span><span class="inp"><input id="sh-${key}" value="${esc(v || '')}" maxlength="${max}" placeholder="${key === 'note' ? '' : 'None'}" ${L ? `list="shl-${key}"` : ''} autocomplete="off" data-change="tellShop:${key}" aria-label="${esc(name)}"></span></div>${L ? `<datalist id="shl-${key}">${L.map((x) => `<option value="${esc(x)}">`).join('')}</datalist>` : ''}`;
  const R = o.rounds || [], first = R.filter((r) => g.threads?.[r.d]), more = [...first, ...R.filter((r) => !first.includes(r))].slice(0, 12).sort((a, b) => a.d - b.d);
  return card('settings', 'Tolerance and finish', f('tolerance', 'Tolerance', g.tolerance, 60, ['ISO 2768-m', 'ISO 2768-f', 'ISO 2768-c', '± 0.1 mm', '± 0.005 in']) + f('finish', 'Finish', g.finish, 60, ['As machined', 'Ra 3.2 µm', 'Ra 1.6 µm', 'Deburred', 'Anodized', 'Zinc plated', 'Powder coated'])
    + (more.length ? `<h3>Threads and fits</h3>${more.map((r) => f(`d${r.d.replace('.', '_')}`, `Ø${show(+r.d, 'len')} ${unit('len')[0]}${r.n > 1 ? `, ${r.n}×` : ''}`, g.threads?.[r.d], 24, threads(+r.d))).join('')}` : '') + f('note', 'Note', g.note, 240) + '<p class="mut">Goes into the order text and the drawing.</p>');
};
const pcs = () => S.qty || S.b.make?.order?.given?.qty || 1;
const sells = () => { const m = S.b.make || {}; return !noFlat() && m.order?.material !== '' && (m.files || []).some((f) => /\.ste?p$/i.test(f.path || f)); };   // a shop can be asked for it
export const orderText = () => (S.b.make?.order?.text || '').replace('{qty}', pcs()).replace(/^(Size: )(.+) mm$/m, (l, t, v) => (unit('len')[0] === 'mm' ? l : `${l} (${v.split(' × ').map((x) => +(x.replace(/,/g, '') / 25.4).toFixed(3)).join(' × ')} in)`));   // what the form of a shop asks for: the server's words (order_text), the same as ORDER.txt in the zip
const unproven = () => { const v = verdict(); return ['pass', 'nolimit', 'loading'].includes(v.state) ? '' : ['live', 'refined'].includes(v.state) ? 'Not checked' : v.word; };   // files of a part that did not pass say so, in the words of the verdict
const zipUrl = () => `${partUrl()}/order.zip?qty=${pcs()}`, drawn = () => (S.b.make?.files || []).some((f) => /part-drawing\.pdf$/.test(f.path || f)), zipHas = () => (drawn() ? 'STEP file, drawing and order text' : 'STEP file and order text. No drawing is made yet');
// asked once: in the list, or in the card of the order while that is open
const pieces = (cls = '') => `<div class="f${cls}"><span>Pieces</span><span class="inp"><input id="qty" class="mono" inputmode="numeric" value="${pcs()}" data-change="setQty" aria-label="Number of pieces"></span></div>`;
const order = () => `${pieces()}<pre class="ordr">${esc(orderText())}</pre><div class="bt"><a class="btn go" href="${esc(zipUrl())}" download title="${zipHas()}">${icon('download')}Shop files</a><button type="button" class="btn" data-do="copyOrder">Copy text</button>${drawn() || isFrame() || !S.b.cad_step ? '' : `<button type="button" class="btn" data-do="makeDrawing" title="Three views with sizes and holes. It goes into the shop files" ${S.drawing ? 'disabled' : ''}>${S.drawing ? 'Making the drawing' : 'Add drawing'}</button>`}</div>`;
// how the check of this part stands, one true sentence for each state of the verdict. A part that passed needs none
const standing = () => {
  const v = verdict(), say = (t, cls = '') => `<p${cls && ` class="${cls}"`}>${esc(t)}</p>`, why = v.why ? inUnits(v.why) : '';
  switch (v.state) {
    case 'pass': case 'loading': return '';
    case 'fail': return say('This part failed its check.', 'no');
    case 'nolimit': return `${say('Checked, but no limit is set, so nothing has passed.')}<div class="bt"><button type="button" class="btn" data-do="${limitTodo()}">Set a limit</button></div>`;
    case 'notproven': return say('Checked, but not proven yet. Results says what is missing.');
    case 'untrusted': return say('The last check is untrusted. Check again before you order.');
    case 'sample': return say('This is the sample bar, not a part of yours.');
    case 'checking': return say('The check is running. Wait for its result before you order.');
    case 'error': return say(`${v.word}. ${why}`, 'no');
    case 'lost': return say('A load or support has lost its face. Settle that and check before you order.', 'no');
    case 'stale': return say(why ? `Out of date. ${why}` : `The last check was of an earlier version. ${again()}`);
  }
  if (lapsed()) return say(`The last check was of an earlier version. ${again()}`);
  return say(v.state === 'none' ? why ? `Not finished. ${why}` : 'Not checked yet. Press Check before you order.' : 'The stress shown is only an estimate. Press Check before you order.');
};
const vendorCard = () => {
  const m = S.b.make || {}, bare = m.order?.material === ''; return card('', 'Order online', standing() + (bare ? `<p class="no">The material is missing, so no shop can quote this part.</p><button type="button" class="btn go" data-do="jump:material">Choose the material</button>` : '') + (noFlat() ? `<p class="no">${esc(made(m.process))} cannot make this shape: it is not flat stock.</p><button type="button" class="btn" data-do="select:process">Change process</button>` : (S.b.dfm?.violations || []).length ? `<p class="no">It breaks a rule of ${esc(made(m.process))}. See Can it be made.</p>` : '') + (noFlat() || bare ? '' : (m.vendors || []).length ? `${order()}<ul class="vend">${m.vendors.map((x) => `<li><div><b>${esc(x.name)}</b><span>${esc(x.does)}</span></div>${/^https:\/\//.test(x.url || '') ? `<a class="btn" href="${esc(x.url)}" target="_blank" rel="sponsored noopener">Open${icon('link')}</a>` : ''}</li>`).join('')}</ul><p class="mut">${esc(m.disclosure || '')}</p>` : '<p>No shop is known for this process.</p>'), '', 'wide', 'select:vendors');
};
// the shop's own limits, where they differ from the usual ones of the process: [brief key, its label]
const LIMITS = [['min_wall_mm', 'Thinnest wall'], ['min_hole_d_mm', 'Smallest hole'], ['inside_corner_r_mm', 'Inside corner radius'], ['corner_r_depth_ratio', 'Corner radius to depth'], ['setup_dirs', 'Tool comes from']];
function limits() {
  const own = S.b.brief?.dfm || {}, [len, k] = unit('len'), axis = (d) => { const i = d.findIndex((x) => x); return `${d[i] < 0 ? '-' : '+'}${'xyz'[i]}`; };
  const val = (key, v) => (v == null ? '' : key === 'setup_dirs' ? v.map(axis).join(', ') : key.endsWith('_mm') ? +(v * k).toFixed(4) : v);
  return `<details open><summary>Your shop's limits</summary>${LIMITS.map(([key, t]) => `<div class="f"><span>${t}</span><span class="inp"><input class="mono" id="lim-${key}" value="${esc(val(key, own[key]))}" inputmode="${key === 'setup_dirs' ? 'text' : 'decimal'}" data-change="setLimit:${key}" aria-label="${t}">${key.endsWith('_mm') ? `<i>${len}</i>` : ''}</span></div>`).join('')}<p class="mut">Empty: the usual limit. Tool directions: +z, -x.</p></details>`;
}
export function makeCard() {
  const m = S.b.make || {}; if (S.sel === 'process') return card('settings', 'Made by', `<div class="f"><span>Process</span><select id="proc" data-change="setProcess" aria-label="Process">${m.chosen ? '' : `<option value="">${esc(made(m.process))} </option>`}${Object.entries(m.processes || {}).map(([k, t]) => `<option value="${k}"${m.chosen && k === m.process ? ' selected' : ''}>${esc(t)}</option>`).join('')}</select></div>${printFields()}<p class="mut">${m.chosen ? 'Every check includes its rules. A broken rule fails the part.' : 'None chosen yet, so no check includes its rules.'}</p>${limits()}`);
  const i = /^d(\d+)$/.exec(S.sel || ''); if (i) { const D = S.b.dfm, c = (D?.violations || [])[+i[1]]; return c ? card('close', rule(c), (['reachable', 'revolution'].includes(c.rule) ? '' : facts([c.value != null && ['This part', ruled(c, c.value)], c.limit != null && [c.rule === 'max_thickness' || /depth|overhang|through/.test(c.rule) ? 'At most' : c.rule === 'flat_stock' ? 'At least' : 'Needed', ruled(c, c.limit)]])) + (c.fix ? `<p>${esc(c.fix[0].toUpperCase() + c.fix.slice(1))}.</p>` : '') + '<button type="button" class="btn" data-do="select:process">Change process</button>') : ''; }
  return S.sel === 'vendors' ? vendorCard() : S.sel === 'shop' ? shopCard() : '';
}
act.makeDrawing = async () => { if (S.drawing) return; S.drawing = true; emit(); const r = await ask('/drawing', {}); if (r.ok) await readPart(); S.drawing = false; if (r.ok) act.say('The drawing is under Files. It is an overview: send the STEP file too.'); emit(); };
export function frameCard(id) {   // a bar; the other rows of a frame have the card every row has
  const i = /^bar\/(\d+)$/.exec(id || ''); if (!i) return null; const m = bars(S.b.setup).find((x) => x.i === +i[1]); if (!m) return ''; const r = numbers().level === 'checked' ? margin(S.b.results, m.name) : null, dims = Object.entries(Object.values(S.b.setup.frame.sections?.[m.sec] || {})[0] || {});
  return card('', m.name, facts([['Joints', `${m.a} to ${m.b}`], ['Length', show(m.len, 'len', 1), unit('len')[0]], ...dims.map(([k, v]) => [{ od_mm: 'Outside', wall_mm: 'Wall', d_mm: 'Diameter', w_mm: 'Width', h_mm: 'Depth' }[k] || k, ...(Number.isFinite(v) ? [show(v, 'len'), unit('len')[0]] : [v, 'mm'])]), (m.pins[0] || m.pins[1]) && ['Turns freely at', [m.pins[0] && m.a, m.pins[1] && m.b].filter(Boolean).join(' and ')],
    r?.force != null && [r.force >= 0 ? 'Pulled with' : 'Pushed with', show(Math.abs(r.force), 'force'), unit('force')[0]], r && ['Highest stress', show(r.stress, 'stress', 1), unit('stress')[0]], r?.sf != null && ['Against yield', num(r.sf, 2)], r?.euler != null && ['Against folding', num(r.euler, 2)]]) + (r?.low != null ? `<p class="mut">The lower one, ${r.by === 'folding' ? 'folding' : 'yield'}, counts.</p>` : ''), '', '', `select:${id}`);
}
