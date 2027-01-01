// A new part from a STEP or IGES file, a part zip or a block size. The part's name is the file's name; everything else is asked where it is needed, on the part's own page.
import * as api from './api.js';
export const ACCEPT = '.step,.stp,.stpz,.igs,.iges,.brep,.brp,.zip';   // what a shape is read from; a file of another kind gets its sentence from the server
const soon = () => { api.post('/api/live/wake'); };   // a shape is about to come: what reads it loads while the user still looks for the file. Nobody waits for it, and a failure says nothing
export function choose(accept, use, many = false) { if (accept === ACCEPT) soon(); const i = document.createElement('input'); i.type = 'file'; i.accept = accept; i.multiple = many; i.onchange = () => { if (i.files[0]) use(many ? [...i.files] : i.files[0]); }; i.click(); }
const idOf = (name) => name.toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-+/, '').slice(0, 36).replace(/-+$/, '');
export const pageOf = (part) => `/studio.html?part=${encodeURIComponent(part)}`;
// A file on its way in: said until it is there, from 10 s on with the time so far. One at a time: a second one is told so
let coming = '';
export async function during(text, say, work) {
  if (coming) return say(`${coming} Wait until it is there.`, null, 9000); coming = text; const t0 = Date.now(), tell = () => { const s = Math.round((Date.now() - t0) / 1000); say(`${text}${s < 10 ? '' : ` ${s < 90 ? `${s} s` : `${Math.floor(s / 60)} min`} so far.`}`, null, 1e9); };
  tell(); let answered = false; const timer = setInterval(tell, 10000); try { return await work((...a) => { answered = true; clearInterval(timer); say(...a); }); } finally { clearInterval(timer); coming = ''; if (!answered) say(text, null, 8000); }
}
const DOWN = 'Ratchet does not answer. Start it, then try again.';
async function sendPart(name, more) {   // { part } or { error }
  const id = idOf(name), send = async (part) => { const d = new FormData(); for (const [k, v] of Object.entries({ part, title: name.slice(0, 200), ...more })) d.append(k, v); try { const r = await fetch('/api/parts', { method: 'POST', body: d }); return { status: r.status, d: await r.json().catch(() => ({})) }; } catch { return { status: 0, d: {} }; } };
  let r = await send(id.length > 1 ? id : `part-${id || '1'}`); const free = r.status === 409 && /Try (\S+) instead/.exec(r.d.errors?.part || ''); if (free) r = await send(free[1]);
  return r.status === 201 ? { part: r.d.part } : { error: r.status ? Object.values(r.d.errors || {})[0] || r.d.error || 'The file could not be opened. Export it as STEP again.' : DOWN };
}
const go = async (work, say, ms = 9000) => { const r = await work; if (r.part) { location.href = pageOf(r.part); return true; } if (r.error === DOWN) say(r.error, null, ms); else say(r.error, /^\/studio/.test(location.pathname) ? [{ label: 'Choose another file', todo: 'openStep' }] : [{ label: 'Choose another file', todo: 'open' }, { label: 'Close', todo: 'quiet' }], 30000); return false; };   // a refused file: its reason stays, with the way to the next one
const make = (name, more, tell) => during(`Opening ${name}.`, tell, (say) => go(sendPart(name, more), say));
const bare = (n) => n.replace(/\.(step|stp|stpz|igs|iges|brep|brp|zip)$/i, ''), nameOf = (f) => { const n = bare(f.name).replace(/[_\s]+/g, ' ').trim() || 'Part'; return n[0].toUpperCase() + n.slice(1); };
async function raw(url, f, bad) { let r; try { r = await fetch(url, { method: 'POST', body: f, headers: { 'Content-Type': 'application/octet-stream' } }); } catch { return { error: DOWN }; } const d = await r.json().catch(() => ({})); return r.ok ? { part: d.part } : { error: d.error || bad }; }
const zip = (f) => /\.zip$/i.test(f.name), over = (f) => (zip(f) ? f.size > 300 * 2 ** 20 && 'The zip is larger than 300 MB. Choose a smaller one.' : f.size > 50 * 2 ** 20 && `${f.name} is larger than 50 MB. Export only the parts you check.`);
const bring = async (f) => { const no = over(f); return no ? { error: no } : zip(f) ? unzip(f) : cadPart(f); };
const cadPart = (f) => sendPart(nameOf(f), { objective: `Opened from ${f.name}.`, part_model: f });
async function unzip(f) { const r = await raw('/api/import', f, 'The zip could not be imported. Save it from Ratchet again.'); return r.part || !/not a part zip|a part zip does not/.test(r.error) || f.size > 50 * 2 ** 20 ? r : cadPart(f); }   // a part saved by Ratchet, or a zip that only packs a CAD file
export const importZip = (f, say) => during(`Importing ${f.name}.`, say, (tell) => go(bring(f), tell, 12000));   // a part from its zip: its files, setup and results
export const openFile = (f, say) => (over(f) ? say(over(f), null, 9000) : zip(f) ? importZip(f, say) : during(`Opening ${nameOf(f)}.`, say, (tell) => go(bring(f), tell)));
export const openMany = (files, say, done) => during(`Opening ${files.length} files.`, say, async (tell) => {   // each file becomes a part; one that fails does not stop the others
  const bad = []; let n = 0; for (const f of files) { const r = await bring(f); if (r.part) n++; else bad.push(r.error.includes(f.name) ? r.error : `${f.name}: ${r.error}`); }
  await done?.(n); tell([n && `${n === 1 ? 'One part' : `${n} parts`} opened.`, ...bad].filter(Boolean).join(' '), null, bad.length ? 20000 : 5000);
});
// A new version of a part. In the part itself (its History keeps the shape before), or as a new part that starts with the same setup
export const updatePart = (id, title, f, say) => during(`Reading ${f.name}.`, say, (tell) => go(over(f) ? { error: over(f) } : raw(`${api.partUrl(id)}/step?name=${encodeURIComponent(f.name)}`, f, 'The file could not be read. Export it as STEP again.').then((r) => (r.error ? r : { part: id })), tell));
export const likePart = (id, f, say) => during(`Opening ${nameOf(f)}.`, say, (tell) => go(over(f) ? { error: over(f) } : raw(`${api.partUrl(id)}/like?name=${encodeURIComponent(f.name)}&title=${encodeURIComponent(nameOf(f).slice(0, 80))}`, f, 'The file could not be read. Export it as STEP again.'), tell));
// "Bracket v2", "bracket_rev-b" and "bracket (1)" are the Bracket: the name without what counts its versions
export function stem(name) { let s = idOf(bare(name)), t; do { t = s; s = s.replace(/-?(?:v|ver|version|rev|r)-?\d+$|-rev-?[a-z]$|-\d{1,2}$|-(?:final|new|copy|old)$/, ''); } while (s !== t && s.length > 2); return s.length > 2 && !/^(part|body|block|assembly|untitled|unnamed)$/.test(s) ? s : ''; }
export const sameAs = (file, parts) => { const k = !zip(file) && stem(file.name); return (k && parts.filter((p) => !p.sample && !p.archived && (stem(p.title) === k || stem(p.part) === k)).sort((a, b) => (b.changed || 0) - (a.changed || 0))[0]) || null; };
// The parts of the part menu: the open one, then what changed last
export const recent = (parts, open, n = 14) => { const at = (p) => (p.part === open ? Infinity : Math.max(Date.parse(p.updated) || 0, (p.changed || 0) * 1000)); return parts.filter((p) => !p.archived || p.part === open).sort((a, b) => (at(a) === at(b) ? 0 : at(b) - at(a))).slice(0, n); };
export function takeDrops(use) {   // files dropped anywhere on the page
  let deep = 0; const files = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
  for (const [n, d] of [['dragenter', 1], ['dragleave', -1]]) document.addEventListener(n, (e) => { if (files(e)) { if (!deep && d > 0) soon(); deep = Math.max(0, deep + d); document.body.classList.toggle('drop', deep > 0); } });
  document.addEventListener('dragover', (e) => { if (files(e)) e.preventDefault(); }); document.addEventListener('drop', (e) => { if (!files(e)) return; e.preventDefault(); deep = 0; document.body.classList.remove('drop'); if (e.dataTransfer.files[0]) use([...e.dataTransfer.files]); });
}
export const takeNew = (cad, url, name, tell) => during(`Opening the part from ${name}.`, tell, async (say) => {   // the part open in a CAD program, as a new part
  let r; try { r = await fetch('/api/cad/new', { method: 'POST', body: JSON.stringify({ cad, url }), headers: { 'Content-Type': 'application/json' } }); } catch { return say('Ratchet does not answer. Start it, then try again.', null, 9000); }
  const d = await r.json().catch(() => ({})); if (r.ok) location.href = pageOf(d.part); else say(d.error || `The part could not be read from ${name}. Is it still open there?`, null, 12000);
});
// The same, into a part that is here already: its supports and loads stay
export const updateCad = (id, cad, name, say) => during(`Getting the shape from ${name}.`, say, async (tell) => { const r = await api.post(`${api.partUrl(id)}/cad/take`, { cad, url: '' }); return go(r.ok ? { part: id } : { error: api.why(r) }, tell, 12000); });
export const newBlock = (size, say) => make(`Block ${size.join(' × ')}`, { objective: 'A block to start from.', block: size.join(',') }, say);
export const cadSays = (l) => (l?.message || '').replace(/Open your part in \S+ and retry\.$/, 'Open your part there.');   // the page looks again by itself when you come back: nothing to press
