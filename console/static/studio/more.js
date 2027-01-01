// The actions that are neither a dimension nor a field of the setup: the view, the AI's questions and your notes, files and parts, Compare.
import { zoomTo } from './ui/under.js';
import { S, act, ask, emit, keep, drawNow, numbers, readPart, readDims, readJobs } from './store.js';
import * as api from './api.js';
import { applyUpdate, isNewer, realDeps } from '../version.js';
import { parse, bodies, setField } from './surface.js';
import { view, faceOf, mainBody } from './view/pick.js';
import { PROMPT } from './ui/ai-pane.js'; import { starter } from './ui/starters.js';
import { title } from './ui/topbar.js';
import { unit, into } from './units.js';
import { orderText } from './ui/make.js';
import { ACCEPT, choose, importZip, likePart, openFile, openMany, pageOf, takeDrops } from './open.js';
import { $ } from './ui/dom.js'; import { typed } from './units.js'; import { pictureOf, pngOf } from './picture.js'; import { forReport } from './pins.js';
let V = null; const drawn = (f) => { drawNow(); f(); };
export const useViewer = (v) => { V = v; }, viewer = () => V;

// a file from the user's disk, sent as it is
async function sendFile(url, bytes) { let r; try { r = await fetch(url, { method: 'POST', body: bytes, headers: { 'Content-Type': 'application/octet-stream' } }); } catch { return { ok: false, status: 0, data: null }; } return { ok: r.ok, status: r.status, data: await r.json().catch(() => null) }; }
async function onPaper(shot) {   // a report is white: its picture is made in the light look, then the page goes back to its own
  const root = document.documentElement, was = root.dataset.theme, look = (t) => { if (root.dataset.theme !== t) { root.dataset.theme = t; dispatchEvent(new Event('ratchet-theme')); } };
  look('light'); try { return await shot(); } finally { look(was); }
}
const shotNow = () => { S.pop = null; emit(); drawNow(); return pictureOf(V, title(), S.compare ? '' : $('#chip')?.textContent.replace(/\s+/g, ' ').trim() || ''); };
const save = (href, name) => { const a = document.createElement('a'); a.href = href; a.download = name; a.click(); };
export const fresh = () => { S.sees = null; S.M = null; S.checked = null; S.head = null; S.failed = false; S.shown = {}; return Promise.all([readPart(), readDims()]); };
async function newShape(bytes, query = `?name=${encodeURIComponent(bytes.name || '')}`) { S.pop = null; const sample = S.b?.sample_geometry; act.say('Reading the shape.', null, 60000); const r = await sendFile(`${api.partUrl()}/step${query}`, bytes); if (!r.ok) return act.say(api.why(r), null, 9000); await fresh(); act.say(sample || !S.b?.setup ? 'New shape loaded. Add its supports and loads.' : 'New shape loaded. Supports and loads stay on the faces that remain.'); }
// A block of the user's size from the 200 × 20 × 10 sample STEP by scaling its 3D points; the edges drop their 2D face curves, the CAD library rebuilds them
function boxStep(step, size) {
  const line = new Map([...step.matchAll(/(#\d+) = SURFACE_CURVE\('',(#\d+)/g)].map((m) => [m[1], m[2]]));
  return step.replace(/(EDGE_CURVE\('',#\d+,#\d+,)(#\d+)/g, (m, head, c) => head + (line.get(c) || c))
    .replace(/(CARTESIAN_POINT\('',\()([^,()]+),([^,()]+),([^,()]+)\)/g, (m, head, ...v) => `${head}${[200, 20, 10].map((s, i) => (v[i] * size[i] / s).toFixed(6)).join(',')})`);
}

// one side of Compare: the shape on screen, or the finer solve the server kept for that step
async function side(id) {
  if (id === S.at && S.M && S.sees !== 'cad') return { M: S.M, n: numbers() }; const buf = await api.block(`?event=${id}`); if (!buf) return null;
  const s = parse(buf); if (!s.triangles || s.head.frames) return null; const M = bodies(s), no = s.head.flags?.some((f) => f.void); if (!no) setField(M, 'stress', s.stress); return { M, n: no ? { mass: s.head.mass_kg, level: 'void' } : { sf: s.head.sf, max: s.head.max_MPa, mass: s.head.mass_kg, level: s.head.level } };
}
async function compare(a, b) {
  const C0 = S.compare, C = S.compare = { a, b, A: null, B: null, why: '', was: C0?.was }; S.pop = null; S.face = S.sel = null; S.playing = false; emit(); const [A, B] = await Promise.all([side(a), side(b)]); if (S.compare !== C) return;
  C.A = A; C.B = B; if (!A || !B) C.why = 'Only the last 20 steps keep their solved shape. Go back to this step to solve it again.';
  else if (S.show !== 'sf' && [A, B].some((x) => !x.M?.bodies.some((b) => b.fields[S.show]))) { C.was = C0?.was || S.show; S.show = 'stress'; }   // a kept step has stress only; the chosen colours come back after it
  emit();
}

Object.assign(act, {
  jump(id) { if (['shape', 'setup', 'loads'].includes(S.mode)) S.pop = S.face = S.picking = null; else act.setMode('setup'); S.sel = id; S.mats = false; emit(); },
  // parts of an assembly
  addPart() { choose(ACCEPT, act.addFile); }, async addFile(f) { const name = f.name.replace(/\.[^.]*$/, '').replace(/[^A-Za-z0-9_-]+/g, '_').slice(0, 40) || 'part2', id = name === 'part' ? 'part2' : name; act.say(`Reading ${f.name}.`, null, 60000); const r = await sendFile(`${api.partUrl()}/mating/${id}?name=${encodeURIComponent(f.name)}`, f); if (!r.ok) return act.say(api.why(r), null, 9000); const n = r.data?.name || id, [d] = await Promise.all([api.part(`/shape?name=${encodeURIComponent(n)}`), readPart()]); act.addMating?.(n, d.ok ? d.data : null); },
  dropped(way) { const f = dropped; dropped = null; S.toast = null; if (!f) return emit(); return way === 'shape' ? newShape(f) : way === 'like' ? likePart(S.pid, f, act.say) : way === 'add' ? act.addFile(f) : openFile(f, act.say); },
  grew() { V.moved = false; },   // another part came in: the view fits it too
  setBody(id) { S.body = S.body === id ? null : id; const i = (S.b?.setup?.mating_parts || []).findIndex((p) => p.name === id); if (!S.live?.isNew && !(S.live && S.draft)) S.sel = ['shape', 'setup', 'loads'].includes(S.mode) && S.body && i >= 0 ? `geometry/mp/${i}` : S.body === 'part' && ['shape', 'setup', 'loads'].includes(S.mode) && S.b?.setup?.mating_parts?.length ? 'material/part' : null; emit(); },
  goPart(id) { S.hidden = { ...S.hidden, [id]: false }; S.partQ = ''; S.body = null; act.setBody(id); },   // from the search: chosen, never put away
  eye(ids) { const L = ids.split(','), off = !L.every((x) => S.hidden[x]); S.hidden = { ...S.hidden, ...Object.fromEntries(L.map((x) => [x, off])) }; emit(); },   // one part, or all of one kind
  only(ids) { const L = ids.split(','); const all = S.M?.bodies.map((b) => b.id) || [], alone = all.every((x) => L.includes(x) === !S.hidden[x]); S.hidden = alone ? {} : Object.fromEntries(all.map((x) => [x, !L.includes(x)])); emit(); },
  // the view
  setTool(t) { S.tool = S.tool === t ? 'select' : t; S.measure = S.tool === 'measure' ? { pts: [] } : null; S.face = null; if (t === 'probe') S.sel = null; emit(); },
  seeProbe(i) { const p = S.probes[i]; if (!p?.n) return; V.frame([p.n[0] + 0.25, p.n[1] - 0.2, p.n[2] + 0.2]); V.moved = true; emit(); },
  copyText: (t, said) => copy(t, said),
  look(name) { const v = view(name); V.frame(v.dir, v.up); V.moved = name !== 'home'; keep('look', name === 'home' ? null : name); },
  changeAt(face) { act.setMode('setup'); act.lookAt(face); },
  lookAt(face) { const f = faceOf([+face]); if (!f) return act.say('This face is gone.'); S.face = { face: +face, body: mainBody() }; if (f.dir) V.look([f.dir[0] + 0.25, f.dir[1] - 0.2, f.dir[2] + 0.2]); emit(); },
  zoomFace() { const f = S.face && faceOf([S.face.face], S.face.body); if (f) zoomTo(V, f); },
  square() { const f = S.face && faceOf([S.face.face], S.face.body); if (f?.flat && f.dir) { V.frame(f.dir); V.moved = true; } },
  fitView() { V.moved = false; V.frame(); },
  async picture() { try { const u = URL.createObjectURL(await pngOf(await shotNow())); save(u, `${S.pid}-${S.sees && S.sees !== 'cad' ? S.show : 'model'}.png`); setTimeout(() => URL.revokeObjectURL(u), 60000); act.say('Picture saved. Look in your downloads.'); } catch { act.say('The picture could not be made.'); } },
  async toReport() {
    if (S.sees !== 'checked' || !S.b?.results) { S.pop = null; return act.say('Run a check first. The report shows checked results only.'); }
    try { const data = (await onPaper(shotNow)).toDataURL('image/png'), r = await ask('/report/own', { data, view: true, caption: $('#legend > b')?.textContent.trim() || '' }); if (r?.ok) act.say('This view is in the report.', { label: 'Open the report', todo: 'openReport' }); } catch { act.say('The picture could not be made.'); }
  },
  async copyPicture() { try { await navigator.clipboard.write([new ClipboardItem({ 'image/png': shotNow().then(pngOf) })]); act.say('Picture copied.'); } catch { act.say('The browser did not allow copying. Save the picture instead.', { label: 'Save', todo: 'picture' }); } },
  cutAxis(a) { S.cutAxis = a; emit(); },
  setBend(v) { const { v: k, why } = typed(v); if (why) act.say(why); else S.bendK = k > 0 ? k : null; emit(); },
  // Compare
  compareWith(id) { compare(+id, S.at); }, compareSet(s, id) { const C = S.compare; compare(s === 'a' ? +id : C.a, s === 'b' ? +id : C.b); }, useStep(id) { act.compareOff(); act.goTo(id); },
  // the AI
  async answer(qid, i) { const q = S.b.questions.find((x) => x.id === qid), o = i === 'rec' ? q?.recommended : q?.options?.[+i]; if (!q) return; const r = await ask(`/answers/${encodeURIComponent(qid)}`, { answer: typeof o === 'string' ? o : o?.label || o?.text }); if (r.ok) readPart(); },
  async answerOwn(qid, text) { if (!text.trim()) return; const r = await ask(`/answers/${encodeURIComponent(qid)}`, (S.b.questions.find((x) => x.id === qid)?.options || []).includes('change') ? { answer: 'change', reason: text.trim() } : { answer: text.trim(), own: true }); if (r.ok) readPart(); },
  toQuestion(id) { S.right = true; S.term.open = false; emit(); drawn(() => { const el = document.getElementById(`q-${id}`); el?.scrollIntoView({ block: 'nearest' }); el?.querySelector('button.btn, input, textarea')?.focus(); }); },
  dropPoint() { S.ai.point = null; emit(); },
  noteAt(face) { S.face = S.face?.face === +face ? null : { face: +face, body: mainBody() }; S.sel = null; emit(); },
  askKind(k) { S.asking = { ...S.asking, kind: S.asking.kind === k ? '' : k }; emit(); drawn(() => $('#askt')?.focus()); },
  async hideMark(face) { const r = await ask('/marks', { face: +face }); if (r.ok) readPart(); },
  askAbout() { S.asking = S.face || {}; S.face = null; S.right = true; S.term.open = false; emit(); drawn(() => $('#askt')?.focus()); },
  async sendAsk() { const t = $('#askt')?.value.trim(), kind = S.asking.kind || undefined; if (!t && !kind) return $('#askt')?.focus(); const r = await ask('/notes', { text: t, kind, anchor: S.asking.face != null && S.asking.body === mainBody() && S.asking.face < 1e5 ? { face: S.asking.face } : null }); if (r.ok) { S.asking = null; act.say(kind ? 'Note added. Your AI keeps to it.' : 'Your AI reads it at its next step.'); readPart(); } },
  async dropNote(id) { const r = await ask(`/notes/${encodeURIComponent(id)}/withdraw`, {}); if (r.ok) readPart(); },
  editBrief() { S.briefEdit = !S.briefEdit; emit(); if (S.briefEdit) drawn(() => $('#brieft')?.focus()); },
  async saveBrief() { const r = await ask('/brief', { objective: $('#brieft').value }); if (r.ok) { S.briefEdit = false; readPart(); } },
  async setProcess(v) { const r = await ask('/brief', { process: v }); if (r.ok) { act.choseProcess?.(v, r.data?.event); await readPart(); act.lookMade(); } },
  async setLimit(key, text) {   // lengths are typed in the page's unit and kept in mm; then the part is looked at again, as for another process
    let v = text.trim(); if (key !== 'setup_dirs') { const r = typed(v, unit('len')[0]); if (r.why) return act.say(r.why); v = r.v == null ? '' : key.endsWith('_mm') ? r.v / unit('len')[1] : r.v; }
    const r = await ask('/brief', { [`dfm_${key}`]: v }); if (!r.ok) return; await readPart(); act.lookMade();
  },
  hideHand() { S.byHand = null; emit(); },
  async copyPrompt() { await copy(PROMPT(), 'Copied. Paste it into your AI app.', true); },
  async copyIdea(k) { await copy(starter(k, S.pid), 'Copied. Paste it into your AI app.', true); },
  showIdeas() { S.right = true; keep('right', true); emit(); drawNow(); const d = $('#ai .ideas'); d.open = true; d.scrollIntoView({ block: 'nearest' }); d.querySelector('button').focus(); },
  async copyFailure() { await copy(`${PROMPT()}\nThe last check failed. The solver wrote: ${S.b.solve?.msg || ''}`, 'Copied. Paste it into your AI app.', true); },
  openTerm() { S.term.open = !S.term.open || !S.right; S.right = true; emit(); },
  // the program itself
  async newer() { if (S.newer != null) return; S.newer = ''; const r = await fetch('/api/version').then((x) => x.json()).catch(() => null); if (r && isNewer(r.version, r.latest)) { S.newer = r.latest; S.installed = r.installed; emit(); } },
  async update() {
    if (S.installed) return void window.open('https://ratchetdesign.com/#download', '_blank', 'noopener');   // an installed copy is updated by its installer
    act.say('Updating Ratchet. This takes a minute.', null, 3e5); let r; try { r = await applyUpdate(realDeps); } catch { r = { error: 'Ratchet did not answer. Check that it still runs.' }; }
    act.say(r.error || (r.manual ? `Updated to ${r.version}. Close Ratchet and start it again.` : `Updated to ${r.version}.`), null, r.reloaded ? 5000 : 3e4);
  },
  // files
  toList() { if (!S.left) act.panel('left'); drawn(() => ($('#tree button.rb, #tree [data-do]') || $('#left input'))?.focus()); },   // past the tools, for the keyboard
  inMake(id) { act.setMode('make'); S.sel = id || null; S.pop = null; emit(); },
  // a file of the part, to the user's disk: the page has it whole before it says that it is saved. A very large one goes the browser's own way
  async saveFile(href, name) {
    act.say(name ? `Getting ${name}.` : 'Getting the files.', null, 60000); let r, b; const lost = (why = api.OFF.data.error) => act.say(`${name || 'The file'} was not saved. ${why}`, null, 9000); try { r = await fetch(href); } catch { return lost(); } if (!r.ok) return lost(api.why({ status: r.status, data: await r.json().catch(() => null) }));
    name ||= /filename="([^"]+)"/.exec(r.headers.get('Content-Disposition') || '')?.[1] || 'files.zip'; if (+r.headers.get('Content-Length') > 2e8) { r.body.cancel(); save(href, name); return act.say(`${name} is large. The browser shows when it is saved.`, null, 9000); }
    try { b = await r.blob(); } catch { return lost(); } const url = URL.createObjectURL(b); save(url, name); setTimeout(() => URL.revokeObjectURL(url), 60000); act.say(`Saved ${name}. Look in your downloads.`, null, 9000);
  },
  setQty(v) { const { v: n, why } = typed(v); if (why) act.say(why); else { S.qty = Math.max(1, Math.floor(n) || 1); ask('/brief', { order: { qty: S.qty } }).then(async (r) => { if (r.ok) { await readPart(); S.qty = null; } }); } emit(); },
  async tellShop(key, v) {   // tolerance, finish, note, or a thread by its diameter; a drawing that is there is made again with it
    const G = S.b.make?.order?.given || {}, had = (S.b.make?.files || []).some((f) => /part-drawing\./.test(f.path || f)), d = key.startsWith('d') ? key.slice(1).replace('_', '.') : '', r = await ask('/brief', { order: d ? { threads: { ...G.threads, [d]: v } } : { [key]: v } });
    if (r.ok) { await readPart(); if (had) act.makeDrawing(); } else emit();
  },
  copyOrder() { return copy(orderText(), 'Copied. Paste it into the shop’s form.'); },
  copyLink() { return copy(location.href, 'Link copied. It works on this computer.'); },
  replaceStep() { act.openPop('replace'); }, pickStep() { choose(ACCEPT, (f) => newShape(f)); },
  openStep() { S.pop = null; choose(ACCEPT, (F) => (F.length > 1 ? several(F) : openFile(F[0], act.say)), true); },

  async duplicate() { S.pop = null; act.say('Copying the part.', null, 60000); const r = await ask('/duplicate', {}); if (r.ok) location.href = pageOf(r.data.part); },
  async splitOff(ids) {   // each part of the assembly as a part of its own, loaded by what its joints carry
    S.pop = null; act.say('Splitting the assembly.', null, 60000); const r = await ask('/split', { bodies: ids ? ids.split(',').map((x) => (x === 'part' ? 'PART' : x)) : [] }); if (!r.ok) return; const L = r.data.parts;
    if (L.length === 1) location.href = pageOf(L[0].part); else act.say(`${L.length} new parts, each with the forces its joints carry.`, { label: 'All parts', todo: 'goHome', go: true }, 60000);
  },
  goHome() { location.href = '/'; },
  async allowScript() { const r = await ask('/allow-script', { page: S.page }); if (!r.ok) return; act.say('Script allowed. It builds the shape at the next check.'); await Promise.all([readPart(), readDims()]); },
  async makeBlock() { const N = [0, 1, 2].map((i) => typed($(`#blk-${i}`).value, unit('len')[0])), size = N.map((x) => (x.v == null ? x.v : +into(x.v, 'len').toPrecision(9))), no = N.find((x) => x.why); if (no) return act.say(no.why); if (size.some((x) => !(x >= 0.5 && x <= 2000))) return act.say('Each side goes from 0.5 to 2000 mm.'); const t = await fetch('/sample-block.step').then((r) => (r.ok ? r.text() : null)).catch(() => null); if (!t) return act.say('The sample file could not be read.'); return newShape(boxStep(t, size), `?block=${size.join(',')}`); },
  async exportStep() { const r = await ask('/export-step', {}); if (r.ok) { act.say('Making the STEP file. Find it under Files.'); readPart(); } },
  openReport() { forReport(); location.href = `/report.html?part=${encodeURIComponent(S.pid)}`; },
  async archive() { const on = !S.b?.archived, r = await ask('/archive', { archived: on }); if (!r.ok) return; S.b.archived = on; act.say(on ? `${title()} is in the archive.` : `${title()} is back.`, on ? { label: 'Undo', todo: 'archive' } : null); },
  async stopJob(part) { const r = await api.post(`/api/parts/${encodeURIComponent(part)}/solve/stop`, {}); act.say(r.ok ? 'Stopped. The last finished result stays.' : api.why(r)); setTimeout(readJobs, 600); },
});
async function copy(t, said, hand = false) {   // hand: a text the page does not show otherwise; the AI pane shows it when copying is not allowed
  try { await navigator.clipboard.writeText(t); S.byHand = null; act.say(said); } catch { if (hand) { S.byHand = t; S.right = true; emit(); } act.say('The browser did not allow copying. Select the text and press Ctrl+C.'); } }
// A CAD file dropped on a part's page: its new shape, one more part beside it, or a part of its own
let dropped = null;
const several = (files) => openMany(files, act.say, (n) => { if (n) location.href = '/'; });
takeDrops((files) => {
  if (files.length > 1) return several(files); const [f] = files; if (/\.zip$/i.test(f.name)) return importZip(f, act.say); dropped = f; S.pop = null;
  act.say(f.name, [...(S.b?.can_upload_step ? [{ label: 'New version of this part', todo: 'dropped:shape', go: true }] : [{ label: 'New part, same setup', todo: 'dropped:like' }]), ...(S.b?.sample_geometry ? [] : [{ label: 'Add beside it', todo: 'dropped:add' }]), { label: 'Open as a new part', todo: 'dropped:open' }]);
});
