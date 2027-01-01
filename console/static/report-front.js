// The report page: title block, page 1 (what was checked, the worst place), then the proof in chapters. The server (report.py) sends every
// text and number ready to show, in the units asked for; this file only lays them out. New tables need nothing here.
import { esc } from './status.js'; import { small } from './report-own.js';
import { qty } from './numfmt.js'; import { use } from './studio/units.js';

const SYS = { si: 'mm', ips: 'inch_psi', ips_ksi: 'inch' }, SEL = { mm: 'si', inch_psi: 'ips', inch: 'ips_ksi' };   // the console's unit choice: the server's name
const saved = () => { try { return SYS[localStorage.getItem('loop-units')] || ''; } catch { return ''; } };
const STRESS = { mm: ['MPa', 1], inch: ['ksi', 0.14503773773020923], inch_psi: ['psi', 145.03773773020923] };
export const stress = (v, s) => { const [u, k] = STRESS[s] || STRESS.mm; return `${qty(v * k)} ${u}`; };

export const readIn = (s) => use(SEL[s] || 'si');   // the sentences and the record of this page in the units of the front part
export async function loadFront(enc, given) {
  const s = given || saved(), r = await fetch(`/api/parts/${enc}/report${s ? `?units=${encodeURIComponent(s)}` : ''}`).catch(() => null);
  return r && r.ok ? r.json() : null;
}

export function unitSelect(sel, d) {
  sel.value = SEL[d.units] || 'si';
  sel.addEventListener('change', () => { try { localStorage.setItem('loop-units', sel.value); } catch { /* storage blocked */ } const u = new URL(location.href); u.searchParams.delete('units'); if (u.href === location.href) location.reload(); else location.replace(u); });
}

// an address a picture may have: a path here, http(s), or a PNG, JPEG or WebP in the text itself. '' for the rest (javascript:, an SVG, which can hold a script)
export const safeSrc = (v) => {
  const s = String(v ?? '').trim(); if (!s) return '';
  try { const u = new URL(s, 'http://localhost/'); return /^https?:$/.test(u.protocol) || /^data:image\/(?:png|jpeg|webp);base64,/i.test(u.href) ? s : ''; } catch { return ''; }   // URL reads it as the browser does, so a line break inside "javascript:" hides nothing
};
const chip = (w) => (w === 'Pass' || w === 'Fail' ? `<span class="badge${w === 'Pass' ? ' b-pass' : ' b-failed'}">${w}</span>` : esc(w));
const table = (columns, rows) => `<div class="tablewrap"><table><thead><tr>${columns.map((c) => `<th${c.num ? ' class="num"' : ''}>${esc(c.t)}</th>`).join('')}</tr></thead><tbody>`
  + rows.map((r) => `<tr>${r.map((v, i) => `<td data-label="${esc(columns[i].t)}"${columns[i].num ? ' class="num"' : ''}><span class="cv">${chip(v)}</span></td>`).join('')}</tr>`).join('') + '</tbody></table></div>';
const block = (b) => `<section class="rf-block${b.rows.length > 12 ? ' rf-long' : ''}">${b.title ? `<h3>${esc(b.title)}</h3>` : ''}${table(b.columns, b.rows)}${b.note ? `<p class="rf-note">${esc(b.note)}</p>` : ''}</section>`;

// the title block: what is filled in, in print; the button opens the form
const FACTS = [['company', 'Company'], ['project', 'Project'], ['author', 'Author'], ['revision', 'Revision'], ['date', 'Date'], ['mass', 'Mass'], ['analysis', 'Analysis'], ['solver', 'Solver'], ['step', 'Step']];
const OWN = ['company', 'project', 'author', 'revision', 'date'];
const projects = () => { try { const L = JSON.parse(localStorage.getItem('ratchet-projects')); return Array.isArray(L) ? L : []; } catch { return []; } };   // offered again on the next part
export function titleBlock(host, d, enc) {
  const t = d.title, logo = safeSrc(t.logo); host.dataset.rev = t.revision || ''; const said = document.getElementById('remarks'); said.innerHTML = t.remarks ? `<h2>Remarks</h2><p>${esc(t.remarks)}</p>` : ''; said.hidden = !t.remarks;
  host.innerHTML = `${logo ? `<img class="rf-logo" alt="${esc(t.company || 'Logo')}" src="${esc(logo)}">` : ''}<dl class="rf-facts">${FACTS.filter(([k]) => t[k]).map(([k, w]) => `<div><dt>${k === 'mass' && t.mass_first ? 'Mass, first part' : w}</dt><dd>${esc(t[k])}</dd></div>`).join('')}</dl>
    <details class="rf-edit"><summary>${OWN.every((k) => t[k]) ? 'Edit title block and remarks' : `Add ${OWN.filter((k) => !t[k]).join(', ')}, remarks`}</summary><form>${OWN.map((k) => `<label>${FACTS.find((f) => f[0] === k)[1]}<input name="${k}" type="${k === 'date' ? 'date' : 'text'}" maxlength="${k === 'revision' ? 40 : 80}" value="${esc(t[k])}"${k === 'project' ? ' list="rf-projects"' : ''}></label>`).join('')}
      <span class="rf-mark"><label class="btn sm">${t.logo ? 'Change logo' : 'Add logo'}<input type="file" class="sr-only" accept="image/png,image/jpeg,image/webp"></label>${t.logo ? '<button type="button" class="btn sm" data-nologo>Remove logo</button>' : ''}</span>
      <label class="rf-say">Remarks<textarea name="remarks" rows="3" maxlength="4000">${esc(t.remarks)}</textarea></label><datalist id="rf-projects">${projects().map((p) => `<option value="${esc(p)}"></option>`).join('')}</datalist><button class="btn sm" type="submit">Save</button><p class="muted">Company, logo and author are kept for every part, the others for this part.</p><p role="alert" class="rf-err"></p></form></details>`;
  const f = host.querySelector('form');
  const typed = () => Object.fromEntries([...OWN, 'remarks'].filter((k) => f.elements[k].value.trim() !== t[k]).map((k) => [k, f.elements[k].value.trim()])), send = async (body) => {   // typed: only what was changed: an untouched date stays the day of the check
    const r = await fetch(`/api/parts/${enc}/report?units=${d.units}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).catch(() => null), n = r ? await r.json().catch(() => ({})) : { error: 'Ratchet does not answer.' };
    if (r && r.ok && body.project) { try { localStorage.setItem('ratchet-projects', JSON.stringify([...new Set([body.project, ...projects()])].slice(0, 20))); } catch { /* storage blocked */ } }
    if (r && r.ok) titleBlock(host, n, enc); else f.querySelector('.rf-err').textContent = n.error || 'The title block could not be written.';
  };
  f.addEventListener('submit', (e) => { e.preventDefault(); const body = typed(); if (Object.keys(body).length) send(body); else host.querySelector('details').open = false; });
  f.querySelector('[type=file]').addEventListener('change', async (e) => { let logo; try { logo = await small(e.target.files[0], 480); } catch { f.querySelector('.rf-err').textContent = 'This file is not a picture that can be read.'; return; } send({ ...typed(), logo }); });
  f.querySelector('[data-nologo]')?.addEventListener('click', () => send({ ...typed(), logo: '' }));
  host.hidden = false;
}

const KIND = { support: 'Support', load: 'Load', connection: 'Joint' };
function setup(d) {
  const { marks } = d.setup, picture = safeSrc(d.setup.picture), cases = marks.some((m) => m.cases.length);
  if (!picture && !marks.length) return '';
  return `<div class="rf-block rf-setup">${picture ? `<figure><img class="rf-pic" alt="Where the part is held and loaded: ${esc(marks.map((m) => `${m.tag} ${m.what}${m.where ? ` at ${m.where}` : ''}`).join('; '))}" src="${esc(picture)}"></figure>` : ''}
    ${marks.length ? table([{ t: '' }, { t: 'Kind' }, { t: 'What' }, { t: 'Where' }, ...(cases ? [{ t: 'Load cases' }] : [])], marks.map((m) => [m.tag, KIND[m.kind] || m.kind, m.what, m.where, ...(cases ? [m.cases.join(', ') || 'all'] : [])])) : ''}</div>`;
}

// page 1, one table: what was held against a limit, the other results, then what held and pushed the part
export function checkedTable(d) {
  const L = d.blocks.find((b) => b.title === 'Limits'), { results = [], facts = [], note = '', warn = [] } = d.checked || {};
  const cell = (t, v, num) => `<td data-label="${t}"${num ? ' class="num"' : ''}><span class="cv">${v}</span></td>`, wide = ([k, v]) => `<tr><td>${esc(k)}</td><td class="rf-wide" colspan="3">${esc(v)}</td></tr>`, free = ([k, v]) => `<tr><td>${esc(k)}</td><td class="num"><span class="cv">${esc(v)}</span></td><td class="rf-free" colspan="2">no limit set</td></tr>`;
  if (!L && !results.length && !facts.length && !warn.length) return '';
  return `${warn.map((w) => `<p class="rf-warn"><b>Warning:</b> ${esc(w)}</p>`).join('')}<div class="rf-block rf-checked"><div class="tablewrap"><table><thead><tr><th>Checked</th><th class="num">Result</th><th>Allowed</th><th>Verdict</th></tr></thead><tbody>${(L ? L.rows : []).map((r) => `<tr>${cell('Checked', esc(r[0]))}${cell('Result', esc(r[1]), true)}${cell('Allowed', esc(r[2]))}${cell('Verdict', chip(r[3]))}</tr>`).join('')
  }${results.map(free).join('')}${facts.map(wide).join('')}</tbody></table></div>${note ? `<p class="rf-note">${esc(note)}</p>` : ''}</div>`;
}

// the record without what the chapters above already say; what only the record knows stays (warnings, joints bolt by bolt, balance, fatigue, modes)
export function trimRecord(src, d) {
  const has = (t) => d.blocks.some((b) => b.title === t), drop = (re) => { src = src.replace(re, ''); };
  const rows = (head) => new RegExp(`^\\| ${head}[^\\n]*\\n\\|[-| ]+\\|\\n(?:\\|[^\\n]*(?:\\n|$))*`, 'gm');
  drop(/ ?Overall: \*\*[^*\n]+\*\*(?: \([^)\n]*\))?\.?/);
  drop(/ \(the external solver is switched off\)/);
  if (d.setup.marks.length) drop(/^(?:Supports|Loads|Connections|Mating parts)(?:, [^:\n]+)?: .*$\n?/gm);
  if (has('Mesh')) { drop(/ Coarse mesh [\d.]+ mm, [\d,]+ nodes; fine mesh [\d.]+ mm, [\d,]+ nodes\./); drop(rows('Convergence')); drop(rows('Probe')); }
  if (has('Forces at the supports')) { drop(rows('Connection \\| Kind')); drop(/^#+ Support forces\n[\s\S]*?(?=^#|(?![\s\S]))/m); }
  if (has('Every body')) drop(rows('Body \\| Material'));
  if (has('Left out of the verdict')) drop(/Left out of the verdict: [^\n]*?, peak inside [^\n]*?(?= Left out of the verdict:| With nothing left out|$) ?/gm);
  if (d.checked?.warn?.length) drop(/(?:The b|B)olt '[^'\n]+' is not seated(?: in its hole)?:[^\n]*?Pick (?:the face itself|that face)\.[ \t]*/g);   // the warning of page 1
  // a note of a chapter is not said again
  const flat = (t) => t.replace(/['"`*]/g, '').toLowerCase(), notes = flat([...d.blocks.map((b) => b.note || ''), ...d.sure].join(' '));
  src = src.split('\n').filter((l) => l.trim().length < 40 || /^[|#!<]/.test(l) || !notes.includes(flat(l.trim()))).join('\n');
  if (has('Bolts, by hand formulas') || has('Fillet welds, by hand formulas')) drop(/^ *Assumed: .*$\n?/gm);
  // the plain sentence of the safety factor: page 1 has its numbers and the picture its place; with anything more in it, it stays
  if (d.worst) drop(new RegExp(`^Safety factor [\\d.,]+(?: of the main part)? \\([^()\\n]*\\)(?: at x, y, z = [-\\d., ]+ mm(?:, load case [^;.\\n]*)?)?${has('Left out of the verdict') ? '(?:; left out of the verdict: [^;.\\n]*)?' : ''}${has('Mesh') ? '(?:; this stress is not among the values compared[^.\\n]*)?' : ''}\\. Required [\\d.]+: (?:PASS|FAIL)\\.[ \\t]*$`, 'm'));
  // thousands are set apart as in the chapters above; a name (4130) and a file path stay as they are
  const apart = (n) => (t) => t.replace(new RegExp(`(?<![\\w.,/])\\d{${n},}(?![\\w/-])`, 'g'), (x) => x.replace(/\B(?=(\d{3})+$)/g, ','));
  let balance = false;
  src = src.split('\n').map((l) => { balance = l.startsWith('| Equilibrium') || (balance && l.startsWith('|')); return l.includes('](') ? l : apart(balance ? 4 : 5)(l); }).join('\n');
  drop(/(?<=\| under 0\.01%) of [^|\n]*?(?= \|)/g);   // what a residual of nothing is a share of: the file has it
  src = src.replace(/^\| Equilibrium(?: \([^)|\n]*\))? \|/gm, '| Load case |').replace(/\n{3,}/g, '\n\n');   // the heading above the table says Equilibrium
  const B = d.bodies || {}, names = Object.keys(B);   // a body by the name the chapters above give it
  if (names.length) src = src.split('\n').map((l) => (l.includes('](') ? l : l.replace(new RegExp(`(?<![\\w'])(?:${names.map((n) => n.replace(/\W/g, '\\$&')).join('|')})(?![\\w'])`, 'g'), (n) => B[n].replace(/\|/g, '/')))).join('\n');
  for (let was = ''; was !== src;) { was = src; src = src.replace(/^(#+) [^\n]*\n+(?=(#+) |(?![\s\S]))/gm, (m, a, b) => (!b || b.length <= a.length ? '' : m)); }   // a heading over nothing
  return src;
}

const chapter = (t, inner) => (inner ? `<section class="rf-chapter"><h2>${t}</h2>${inner}</section>` : '');
// the front part itself; `rec` holds the record's own result pictures, which move here in the reader's units: the worst place to page 1, the others to the results
export function front(host, d, rec, enc) {
  const of = (ch) => d.blocks.filter((b) => b.chapter === ch), all = (ch) => of(ch).map((b) => block(b.title === ch ? { ...b, title: '' } : b)).join(''), one = d.cases?.rows.length === 1 && d.checked?.results.length;   // one load case: page 1 has every number of it
  host.innerHTML = `<div class="rf-worst" hidden></div>${chapter('Loads and supports', setup(d) + all('Loads and supports'))}${chapter('Mesh', all('Mesh'))}
    ${chapter('Results', `${d.cases && !one ? block({ ...d.cases, note: '' }) : ''}${all('Results')}<div class="rf-pics" hidden></div>`)}${chapter('Joints', all('Joints'))}
    ${chapter('Assumptions and limits', `${d.sure.length ? `<ul class="rf-sure">${d.sure.map((t) => `<li>${esc(t)}</li>`).join('')}</ul>` : ''}${all('Assumptions and limits')}`)}${chapter('Part', all('Part'))}
    ${rec.textContent.trim() ? `<section class="rf-chapter rf-rec"><h2>Raw values</h2>${d.units === 'mm' ? '<p class="rf-note">In mm, MPa and N.</p>' : ''}</section>` : ''}`;
  const pics = host.querySelector('.rf-pics'), im = [...rec.querySelectorAll('.repfig')], src = (f) => f.querySelector('img').getAttribute('src'), step = d.worst?.step;
  if (im.length) {
    let h = im[0].closest('p, div') || im[0]; for (h = h.previousElementSibling; h && !/^H\d$/.test(h.tagName); h = h.previousElementSibling);
    if (h && h.textContent.trim() === 'Result plots') h.remove();
    const first = (step && im.find((f) => src(f).endsWith(`-${step}-mises.png`))) || im.find((f) => /-mises\.png$/.test(src(f))) || im.find((f) => /-(?:T|umag)\.png$/.test(src(f))) || im[0], top = host.querySelector('.rf-worst');
    if (pics.parentElement.querySelector('.rf-block')) pics.insertAdjacentHTML('beforeend', '<h3>Result plots</h3>');   // alone in its chapter, the chapter's heading is enough
    for (const f of im) {
      const i = f.querySelector('img'), from = f.parentElement, name = (src(f).match(/pics\/([A-Za-z0-9_.-]+)\.png$/) || [])[1];
      if (name && (d.units !== 'mm' || name.startsWith('fine-'))) i.src = `/api/parts/${enc}/report/pics/${d.units}/${name}.png`;
      (f === first ? top : pics).append(f); if (from !== rec && !from.textContent.trim() && !from.querySelector('img')) from.remove();
    }
    if (d.worst && /-mises\.png$/.test(src(first))) top.insertAdjacentHTML('beforeend', `<p class="rf-note">${esc(d.worst.text)}</p>`);
    if (d.pictures !== d.units) top.insertAdjacentHTML('beforeend', '<p class="rf-note">Pictures in mm and MPa.</p>');
    top.hidden = false; pics.hidden = im.length < 2;
  }
  for (const c of host.querySelectorAll('.rf-chapter:not(.rf-rec)')) if (![...c.children].some((e) => e.tagName !== 'H2' && !e.hidden)) c.remove();   // no empty chapter
  if (!rec.textContent.trim()) rec.remove();
}
