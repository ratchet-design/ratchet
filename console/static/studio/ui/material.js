// The material card: what the part is made of, the list to choose from, and the form for a material of your own.
import { S } from '../store.js'; import { rowOfMat } from '../groups.js';
import { setup } from '../view/pick.js';
import { dirty, ctx, base } from '../setup.js';
import { fmt, bodyName } from '../items.js';
import { unit, show, say, mass } from '../units.js';
import { FIELDS, basic, extra, optional, groupOf, matHits } from '../materials.js';
import { card, facts, btn, line, more, wrongs, applyFoot } from './card.js';
import * as M from '../model.js';
import { esc, icon, num } from './dom.js';

const holds = (x) => (x.brittle ? (x.Sut_MPa ? `${x.own ? 'breaks ' : ''}${say(x.Sut_MPa, 'stress')}` : '') : x.yield_MPa ? say(x.yield_MPa, 'stress') : '');
const nameOf = (x) => (x.own ? x.name : x.family || x.name);
const NUMS = [['yield_MPa', 'Yield', 'stress'], ['Sut_MPa', 'Breaks at', 'stress'], ['Suc_MPa', 'Crushes at', 'stress'], ['E_MPa', 'Stiffness', 'mod'], ['density_t_mm3', 'Density', 'dens']];

// The pointed or marked material against the one the part has now: what the numbers of the list say, and no safety factor, which only a run gives
const about = (a, b) => { const p = Math.round((b / a - 1) * 100); return p ? `${p > 0 ? '+' : '−'}${Math.abs(p)} %` : 'the same'; };
export function versus(x) {
  const m = base()?.material || {}, y = x?.material || x?.last || x; if (!m.name || !x) return ''; if (y === m || nameOf(x) === m.name || x.name === m.name) return 'The part is made of this now.';
  const s = base(), vol = !s.shell && !s.part_solid && S.b?.props?.volume_mm3, kg = (d) => { const [v, u, dp] = mass(vol * d * 1000); return `${num(v, dp)} ${u}`; }, has = (k) => m[k] > 0 && y[k] > 0, brittle = m.brittle || y.brittle || x.brittle;
  const L = [!brittle && has('yield_MPa') && `yield ${about(m.yield_MPa, y.yield_MPa)}`, brittle && has('Sut_MPa') && `breaks at ${about(m.Sut_MPa, y.Sut_MPa)}`, has('E_MPa') && `stiffness ${about(m.E_MPa, y.E_MPa)}`, has('density_t_mm3') && (vol > 0 ? `mass ${kg(y.density_t_mm3)}, now ${kg(m.density_t_mm3)}` : `mass ${about(m.density_t_mm3, y.density_t_mm3)}`)].filter(Boolean);
  return L.length ? `${nameOf(x)}: ${L.join(', ')}.` : '';
}
globalThis.document?.addEventListener('pointerover', (e) => { const b = e.target.closest?.('.mats .mi'), at = document.getElementById('mat-vs'); if (b && at) at.textContent = versus(matHits()[+b.id.slice(4)]); });

function list(on, m) {
  const L = matHits(), at = S.matAt == null ? L.findIndex((x) => x.key === on?.key) : Math.min(S.matAt, L.length - 1), opt = (x, i) => `<button type="button" role="option" id="mat-${i}" aria-selected="${x.key === on?.key}" class="mi ${i === at ? 'on' : ''}" data-do="setMat:${esc(x.key)}" ${x.own ? `title="${esc(`${x.source}, ${x.source_date}`)}"` : ''}><span>${esc(nameOf(x))}</span><i class="mono">${holds(x)}</i></button>`;
  const says = S.b?.brief?.material, word = typeof says === 'object' ? says?.name : says, head = (x, i) => { const g = groupOf(x); return i && groupOf(L[i - 1]) === g ? '' : `<h4>${g}${g.startsWith('Breaks') ? '<small>breaks at</small>' : ['Metal', 'Plastic', 'Printed plastic'].includes(g) ? '<small>yields at</small>' : ''}</h4>`; };   // a name the list does not know is never turned into one it does
  return card('material', 'Choose a material', (!m.name && word ? `<p>The brief says “${esc(word)}”. ${S.b.brief_material ? 'Choose it here.' : 'Choose the matching material.'}</p>` : '')
    + line('Find', 'Name, grade or family', `<span class="inp"><input id="mat-q" value="${esc(S.matQ || '')}" role="combobox" aria-label="Find a material" aria-expanded="true" aria-controls="mats" ${at >= 0 ? `aria-activedescendant="mat-${at}"` : ''} autocomplete="off" spellcheck="false"></span>`)
    + (L.length ? `<div class="mats" id="mats" role="listbox" aria-label="Materials">${L.map((x, i) => head(x, i) + opt(x, i)).join('')}</div>${m.name ? `<p id="mat-vs" class="mut">${esc(S.matAt == null ? `Point at a material to compare it with ${m.name}.` : versus(L[at]))}</p>` : ''}` : `<p id="mats">No material called “${esc(S.matQ.trim())}”.</p>`), btn('New material', 'newMat:', '', 'plus') + (m.name ? btn('Back', 'toggle:mats') : ''));
}
const box = (id, value, what, u = '', hold = '', how = 'decimal') => `<span class="inp"><input class="mono" id="${id}" value="${esc(value)}" inputmode="${how}" data-change="matField:${what}" placeholder="${esc(hold)}" autocomplete="off"><i>${esc(u)}</i></span>`;
function form() {
  const f = S.matForm, first = basic(f).filter((k) => !optional(k, f)), rest = [...basic(f), ...extra].filter((k) => optional(k, f)), open = S.moreFields || rest.some((k) => f.at === `m-${k}`), no = (id) => (f.error && (f.at || null) === id ? `<p class="no" role="alert" id="m-no" tabindex="-1">${esc(f.error)}</p>` : ''), one = (k) => { const [t, full, kind] = FIELDS[k], [u, n] = unit(kind); return line(t, full, box(`m-${k}`, f[k] == null ? '' : fmt(f[k] * n).replace(/,/g, ''), k, u, '')) + no(`m-${k}`); };
  return card('material', f.was ? `Change ${f.was}` : 'New material', (f.was ? '' : line('Name', 'The name in the list', box('m-name', f.name, 'name', '', '', 'text')) + no('m-name')) + ['E_MPa', 'nu'].map(one).join('') + line('Breaks', 'Glass, ceramic, cast iron, many printed plastics. Their largest tension counts', `<label class="ck"><input type="checkbox" id="m-brittle" data-change="matField:brittle" ${f.brittle ? 'checked' : ''}>without yielding</label>`)
    + first.map(one).join('') + line('Source', 'Data sheet, standard or your own test', box('m-source', f.source, 'source', '', '', 'text')) + no('m-source')
    + `<button type="button" class="fold" data-do="toggle:moreFields" aria-expanded="${!!open}">${icon(open ? 'down' : 'right')}More, optional</button>` + (open ? rest.map(one).join('') : '')
    + no(null) + (S.matDrop && S.matDrop === f.was ? `<p>Delete ${esc(f.was)} from your materials? Parts that use it keep their numbers.</p>` : ''),
  S.matDrop && S.matDrop === f.was ? btn('Delete it', `deleteMat:${f.was}`, 'go') + btn('Keep it', 'dropMat:') : btn(f.busy ? 'Saving' : f.was ? 'Save' : 'Save and use it', 'saveMat', 'go') + btn('Cancel', 'closeMat') + (f.was ? btn('Delete', `dropMat:${f.was}`) : ''), '', 'closeMat');
}
export function materialCard() {
  if (S.matForm) return form(); const s = setup() || base(), m = s.material || {}, on = rowOfMat(m); if (S.mats || !m.name) return list(on || (!m.name && S.materials.find((x) => x.key === S.b?.brief_material?.key)), m);
  S.matQ = ''; S.matAt = null; const lib = on && !on.special && !(m.E_MPa > 0) && !m.hyperelastic && !m.orthotropic ? on : null, n = lib || m;   // a setup with only a name takes the numbers of the list
  const h = m.hyperelastic, o = m.orthotropic, own = h || o, rows = NUMS.map(([k, t, kind]) => (own ? n[k] && k === 'density_t_mm3' : n[k] || (k === 'yield_MPa' && !n.brittle) || k === 'E_MPa' || k === 'density_t_mm3') && [t, show(n[k], kind), unit(kind)[0]]), off = on && !lib && !on.special && !dirty() ? NUMS.filter(([k]) => on[k] != null && Math.abs(on[k] - (m[k] || 0)) > 1e-3 * on[k]) : [], said = S.matSaid?.name === m.name ? S.matSaid.list : [];
  const body = (S.moreFields ? '' : facts([s.mating_parts?.length && ['Part', bodyName('part')], ...(o ? [1, 2, 3].map((i) => [`Stiffness ${i}`, show(o.E_MPa?.[i - 1], 'mod'), unit('mod')[0]]).concat([1, 2].filter((i) => m.strength_MPa?.[`${i}_tension`]).map((i) => [`Breaks along ${i}`, show(m.strength_MPa[`${i}_tension`], 'stress'), unit('stress')[0]])) : []), ...rows])) + (n.brittle ? '<p class="mut">It breaks without yielding, so its largest tension counts.</p>' : '') + (h ? `<p class="mut">Rubber has no yield strength, so there is no safety factor.${on?.strain_range ? ` Measured between ${Math.round(on.strain_range[0] * 100)} and ${Math.round(on.strain_range[1] * 100)} % stretch.` : ''}</p>` : o ? `<p class="mut">${M.unsaid(s).length ? 'No safety factor: some strengths by direction are missing. Type them and direction 1 under Own values.' : 'Each direction is held against its own strength. Set direction 1 under Own values.'}</p>` : '') + (m.own && m.source ? `<p class="mut">Yours, ${esc(m.source_date || '')}. ${esc(m.source)}</p>` : '') + said.map((t) => `<p class="mut">${esc(t)}</p>`).join('')
    + (off.length ? `<p class="mut">Own values. The list says: ${off.map(([k, t, kind]) => `${t.toLowerCase()} ${say(on[k], kind)}`).join(', ')}.</p>` : '');
  const foot = dirty() ? applyFoot() : btn('Change material', 'chooseMat') + btn('New material', 'newMat:') + (off.length ? btn('Use the list', `setMat:${on.key}`) + (on.own ? '' : btn('Save as mine', 'newMat:part')) : '') + (on?.own ? btn('Edit', `newMat:${on.key}`) : '');
  return card('material', m.name, body + more(M.details(s, 'material', ctx()).groups.filter((g) => g.title === 'Properties' || g.title === 'Definition').flatMap((g) => g.rows).filter((r) => r.key !== 'preset'), 'material', 'Own values') + wrongs('material'), foot, '', 'select:material');
}
