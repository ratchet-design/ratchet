// The setup while it is edited. Faces are picked and values typed into a draft; Apply saves it as one step. The rules of a setup are those of fea-model.js.
import { why as sentence } from './api.js';
import { S, act, emit, ask, before, keep, readPart, onChange, numbers, JUDGED } from './store.js';
import { faceOf, faceName, flats, covered, outermost, farFace, setup, axisOfFace, facesOf, areaOf, bodyOfRegion, mainBody, numbered, span, areaIn, facesAll, home, sidesOf as viewSides } from './view/pick.js';
import { items, nameTwins, LABEL, pretty, bodyName } from './items.js';
import { bounds } from './surface.js'; import { washerFor } from './places.js'; import { into, unit, typed, noHeat, say, inUnits } from './units.js'; import { wrongText, forget } from './ui/dom.js';
import * as M from './model.js';
import { PRE, change, show as viewOf, take } from './switch.js';
import { readFaces, alike } from './alike.js';
import { clashes } from './offers.js'; import { analysisOf } from './analyses.js';
import { coded, sayWrong } from './words.js'; import { fixOf } from './ui/fix.js';
import { of, breaks } from './runs.js'; import { recents } from './last.js';
import { fastened, classLine } from './fasten.js'; import { addLayers, fitLayers } from './layers.js'; import { stillHolds } from './known.js';

// the loads of the stress run, whole or each load case: what can be there before it starts to shake
function under() {
  const s = setup(); if (!s || ['static', 'nonlinear'].includes(of(s))) return []; const v = viewOf(take(s, structuredClone(S.others || S.b?.setup_kept)), s, 'static', { geo, material: s.material, shell: s.shell }).setup, use = (L) => (L || []).filter((l) => PRE.has(l.type) && !l.suppressed && !(of(s) === 'buckle' && l.type === 'remote')).map(({ curve, phase_deg, ...l }) => l);
  return (v.steps ? v.steps.map((t) => ({ name: `Those of ${t.name}`, loads: use([...(v.loads || []), ...(t.loads || [])]) })) : [{ name: 'Those of the stress run', loads: use(v.loads) }]).filter((x) => x.loads.length);
}
// the load case new loads go to: the one whose row, or a load in it, was opened last. Before one is chosen it is the first one of a fatigue, else null
const TURNS = ['vector', 'force', 'moment', 'p_MPa'], plain = (L) => JSON.stringify((L || []).map((l) => { const { name, ...x } = l; return x; })), turned = (l) => { const t = structuredClone(l); for (const k of TURNS) if (t[k] != null) t[k] = Array.isArray(t[k]) ? t[k].map((x) => -x || 0) : -t[k]; return t; };
const ROUND = 'Turned round', REST = 'No load';
// the load that turns round follows the first one: a force added, changed or taken out there is so in the second load case too, as long as nobody changed that one by hand
const follow = (was, next) => { const a = swings(was), b = a?.back && next?.fatigue?.steps?.join() === was.fatigue.steps.join() && ((n) => ({ one: next.steps?.find((t) => t.name === n[0]), other: next.steps?.find((t) => t.name === n[1]) }))(next.fatigue.steps); if (b?.one && b.other && plain(b.one.loads) !== plain(a.one.loads) && plain(b.other.loads) === plain(a.other.loads)) b.other.loads = (b.one.loads || []).map(turned); return next; };
export function swings(s) {   // {one, other, back}: the two load cases of the fatigue; null when the second one is neither no load nor the first one turned round, so it is somebody's own
  const F = s?.fatigue?.steps, [one, other] = F?.length === 2 ? F.map((n) => s.steps?.find((t) => t.name === n)) : []; if (!one || !other || (one.loads?.length && !one.loads.some((l) => TURNS.some((k) => l[k] != null)))) return null;
  const L = one.loads || [], back = L.length ? plain(other.loads) === plain(L.map(turned)) : other.name === ROUND && !other.loads?.length;
  return back || !other.loads?.length ? { one, other, back } : null;
}
export const chosen = () => { const m = /^step\/(\d+)/.exec(S.sel || ''); if (m) S.stepSel = +m[1]; const s = setup(), first = s?.steps?.findIndex((t) => t.name === s.fatigue?.steps?.[0]); return s?.steps?.[S.stepSel] ? S.stepSel : first >= 0 ? first : null; };
onChange(chosen);
export const ctx = () => ({ joints: act.jointCtx?.(), get under() { return under(); }, get sheet() { return act.sheet?.(); }, props: S.b?.props, step: chosen(), sample: !!S.b?.sample_geometry, nutEnd: S.b?.nut_end, boltClass: (d, F) => classLine(d, F, (N) => say(N, 'force')), brief: { ...S.b?.brief, ...S.briefDraft }, sfBrief: S.b?.brief?.sf_required, loadCases: S.b?.brief?.load_cases, mesh: S.b?.mesh, results: null, frame: S.b?.frame, matingUploads: S.b?.mating_uploads || [], facesCount: S.b?.faces?.length, hasModel: !!S.M, faceNormal: (id, body) => faceOf([id], body && body !== 'PART' ? body : undefined)?.dir || null, get boltsHeld() { const r = numbers().level === 'checked' && S.b?.results; return r ? r.levels?.fine?.bolts_held : null; }, seatSay: (bolt) => { const r = numbers().level === 'checked' && S.b?.results; return r ? inUnits(M.lowestSeat({ joints: { seats: (r.joints?.seats || []).filter((x) => x.bolt === bolt) } })?.say) : null; }, holes: [], fields: Object.keys(S.M?.bodies[0]?.fields || {}) });
// what an edit starts from: the draft, the saved setup with its switched-off rows, or a first setup made from the brief
const from = (has) => { const s = M.normalize(structuredClone(has || M.defaultSetup({ props: S.b?.props, brief: S.b?.brief, briefMaterial: S.b?.brief_material }))); if (has && S.b?.brief_material && s.analysis !== 'frame' && !M.hasMaterial(s.material)) s.material = M.materialOf(S.b.brief_material); if (!has && s.convergence) s.convergence.tol_pct = 2; return s; }; export const base = () => from(setup()), saved = () => from(S.b?.setup_ui || S.b?.setup);   // 2 % between two meshes, as the engine takes it
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const wrong = (s, id) => M.validate(M.toEngine(s), ctx()).filter((p) => p.level === 'error' && !later(p) && (!id || p.nodeId === (id === 'material/part' ? 'material' : id))), later = (p) => p.incomplete && ['analysis', 'material'].includes(p.nodeId);   // later: what the setup still lacks. An analysis can be chosen before the first support
// said by the server about itself (no.server), it is no fault of what was typed: no field is framed, and Enter sends it again
export const problems = (id) => (S.problems.length ? S.problems.map((msg) => ({ msg })) : S.draft ? M.validate(S.draft, ctx()).filter((p) => p.nodeId === (id === 'material/part' ? 'material' : id) && !(S.live?.isNew && S.live.id === id && (p.incomplete || p.level === 'todo' || /geometry selected|is zero/i.test(p.msg)))) : []);   // a row that is being added is not told what it still lacks before Apply
// what the engine would refuse to add now, or to ask of this setup: { kind: the reason }. The first draw of a menu asks; the answer draws it again
const offers = {};
const faceIds = () => (S.M && facesAll(mainBody()).length ? facesAll(mainBody()) : S.b?.faces?.length ? S.b.faces.map((f) => f.id) : [...new Set(S.M?.bodies[0]?.faceOf || [])]);
// what of the setup an analysis does not take. The row of the menu is short, and the choices that would let it in come with that analysis only
const WITH = [[/^contact, bolt and pin/, 'a contact, bolt or pin'], [/^coupling bcs/, 'a support that turns as one'], [/^centrifugal loads/, 'a spinning load'], [/^remote loads/, 'a remote force'], [/a support that moves/, 'a support that moves']];
export const notWith = (t) => { const w = WITH.find(([re]) => re.test(t)); return w ? `Not with ${w[1]}. Remove it or turn it off first.` : sayWrong(t); };
export function refused(what) {
  const s = setup(), key = s && JSON.stringify([S.pid, s, what === 'picker' && (S.others || S.b?.setup_kept), faceIds()]), o = offers[what]; if (!s || o?.key === key) return o?.no || {}; const no = o?.no || {}; offers[what] = { key, no };
  clashes(what, base(), { kept: S.others || S.b?.setup_kept, geo, need: S.b?.brief?.sf_required, faces: faceIds() }, async (x) => { const r = await ask('/setup', { setup: x, check_only: 'ask' }, { quiet: true }); return (r.ok && r.data?.errors) || []; }, (t) => { if (what === 'picker') return notWith(t); const w = sayWrong(t); return w === 'It only works in a stress run.' && of(s) === 'modal' && what === 'connection' ? 'A load must close it first: choose “Loaded first” under the analysis.' : coded(w) ? (console.warn(`${what}: no words for`, t), 'It does not go with what is set up now.') : w; }).then((x) => { if (offers[what].key === key) { offers[what].no = x; emit(); } }); return no;
}
export const dirty = () => !!(S.draft || S.briefDraft);

export const arrows = () => act.arrows();
let saving = false, written = null; const onlyJoints = (a, b) => { const bare = (s) => Object.fromEntries(Object.entries(s).filter(([k]) => !JUDGED.includes(k))); return same(bare(a), bare(b)); };   // bolts, welds, print layers and probes are judged from what the last check kept: that takes no new solve, so it is done at once
// One save, one step in History. An unfinished setup is kept too; only a check needs it whole. o.id: the row whose card asked for it. Refused, that card stays open with the reasons; a click without a card changes nothing, and says why
async function save(next, o = {}) {   // o.quiet: the page asked for it, not a click, so a refusal says nothing. o.process: how the part is made, in the same step
  if (saving) { act.say('The last change is still being saved. Try again.'); return false; } follow(setup(), next); next = nameTwins(next, saved()); const engine = M.toEngine(next); if (S.b?.setup && same(engine, S.b.setup) && same(next, S.b.setup_ui || S.b.setup)) { S.draft = null; S.problems = []; done(); emit(); return true; }
  const judge = (S.checked || S.judging) && onlyJoints(M.toEngine(M.normalize(structuredClone(S.b.setup_ui || S.b.setup))), engine), turned = !same(S.b?.setup?.fdm?.build_dir, engine.fdm?.build_dir);   // compared as this page writes it: an AI leaves out what is usual. Read before it is sent: the stream takes S.checked back as soon as the server has the new setup
  let free; written = new Promise((done) => { free = done; }); const was = saved(); saving = true; S.saving = true; before(); emit(); if (o.stop) await act.endCheck(); const r = await ask('/setup', { setup: engine, check_only: false, ...(same(engine, next) ? {} : { ui: next }), ...(S.others ? { kept: S.others } : {}), ...(o.what ? { what: o.what } : {}), ...(o.process ? { process: o.process } : {}) }, { quiet: true }); saving = false; S.saving = false; setTimeout(free);
  if (r.ok) { if (!o.quiet) act.chose?.(was, next, r.data?.event); if (judge) setTimeout(() => { if (!S.checking) act.check('full', true); }); act.wrote(engine, same(engine, next) ? null : next); if (S.others) { S.b.setup_kept = S.others; S.others = null; } S.draft = null; S.problems = []; done(); S.dimsAsk = null; readPart().then(() => turned && !judge && act.lookMade()); if (o.said) act.say(o.said, r.data?.event ? { label: 'Undo', todo: `undoOnce:${r.data.event}` } : null); emit(); return true; }
  if (o.quiet) { emit(); return false; } if (o.id || r.status === 412) { S.draft = next; S.sel = o.id ?? S.sel; } if (r.status === 412) { emit(); return false; }   // 412: two windows, notice.js shows both
  if (r.status === 409) { act.say(r.data?.error || 'A check is running for this part.', { label: 'Stop the check', todo: 'stopCheck' }); return false; }
  const no = r.data?.errors || [sentence(r)]; no.server = !r.status || r.status >= 500; if (o.id) { S.problems = no; S.seeWhy = true; } else { const f = fixOf(sayWrong(no[0])); act.say(`${S.draft && !o.ahead ? '' : 'Nothing was changed. '}${sayWrong(no[0])}`, f && { label: f[0], todo: f[1] }); } emit(); return false;
}
// a draft knows the rows it was typed in, so it is applied to them also when their card is closed or another one is open: [{ id, live }], live for a new row
const rows = new WeakMap(), rowsOf = (d) => rows.get(d) || [];
const edit = (next, id = S.sel) => { follow(setup(), next); if (id) rows.set(next, [...rowsOf(S.draft).filter((r) => r.id !== id), { id, live: S.live?.id === id ? S.live : rowsOf(S.draft).find((r) => r.id === id)?.live }]); S.told = null; S.draft = next; S.problems = []; S.miss = null; S.sel = id; S.face = null; emit(); };

// ---------------------------------------------------------------- faces
const two = { bonded: ['a', 'b'], contact: ['a', 'b'], pin: ['a', 'b'], bolt: ['head', 'thread'] };
const SIDE = { a: 'on the first part', b: 'on the second part', head: 'under the bolt head', thread: 'under the nut' };
const sideWords = (it, k) => (k !== 'thread' ? SIDE[k] : it?.threaded ? 'of the threaded hole' : S.live?.noNut ? `${SIDE.thread}, or of the threaded hole` : SIDE.thread);   // noNut: the clicked hole does not come out at the other side
export const pickWords = () => { const p = S.picking; return p.side ? `Click the faces ${sideWords(M.getItem(setup(), p.id), p.side)}` : p.kind === 'solids' ? 'Click what to leave out, on the model or in the list on the left. Click again to take it back' : p.kind === 'solid' ? 'Click the solid to keep, or choose it in the list on the left' : p.kind === 'named_selection' ? 'Click the faces that belong together' : p.kind === 'topo_keep' ? 'Click the faces that keep their material' : p.kind === 'face_sizing' ? 'Click the faces that need a finer mesh' : 'Click the faces it sits on'; };
// a region from what was picked. A part from a file of its own has no numbered faces, so its flat or round shape says where it is
const lone = (p) => (p.shape ? p.shape : p.faces.length ? { faces: [...p.faces], ...(p.body && p.body !== mainBody() && numbered(p.body) ? { body: p.body } : {}) } : null);
// p.also: what is picked on other parts, [{ body, faces, shape }]. Each part then says its own name, the first one too
const groups = (p) => [...(p.also || []), ...(p.shape || p.faces.length ? [{ body: p.body || mainBody(), faces: [...p.faces], shape: p.shape || null }] : [])];
const region = (p) => { const G = groups(p); return G.length < 2 ? (G[0] ? lone(G[0]) : null) : { or: G.map((g) => { const r = lone(g); return { ...r, body: r.body || 'PART' }; }), body: '*' }; };
export const pickOf = (p) => (p.kind === 'solids' ? 1 : groups(p).reduce((n, g) => n + (g.shape ? 1 : g.faces.length), 0));
export const pickedOn = (p) => new Set(groups(p).map((g) => g.body)).size;
const partsOf = (r) => { for (let i = 0; i < 8 && typeof r === 'string'; i++) r = setup()?.regions?.[r]; if (!(r?.or?.length > 1) || !r.or.every((x) => x?.body)) return null; const G = []; for (const x of r.or) { const body = bodyOfRegion(x), faces = facesOf(x), g = own(body) && G.find((q) => q.body === body); if (g) g.faces.push(...faces); else G.push({ body, faces, shape: own(body) ? null : x }); } return G; };
// The rows that may lie on several parts at once: what holds or loads each face by itself. A hinge, a point that holds a face or a moment ties its faces together, so it stays on one part
const MANY = new Set(['fixed', 'displacement', 'heat', 'force', 'pressure', 'film', 'flux']), many = (p) => { const it = p.live && p.key === 'scope' && MANY.has(p.kind) && M.getItem(setup(), p.id); return !!it && !it.cyl && !it.coupling; };
function gather(p, hit) {   // the clicked face goes in or out, and what is picked on the other parts stays
  const body = hit.body, G = groups(p), mine = own(body), g = G.find((x) => x.body === body && (mine ? !x.shape : x.faces.includes(hit.face))), rest = G.filter((x) => x !== g); let now = null;
  if (!mine) { if (!g) { const m = shapeAt(hit); if (!m.ok) return m.error; now = { body, faces: [hit.face], shape: m.region.body ? m.region : { ...m.region, body } }; } }
  else { const F = g?.faces || [], faces = F.includes(hit.face) ? F.filter((x) => x !== hit.face) : [...F, hit.face]; if (faces.length) now = { body, faces, shape: null }; }
  now ??= rest.pop() || { body: null, faces: [], shape: null }; Object.assign(p, now, { also: rest }); return sit();
}
function place(s, id, kind, faces, body = mainBody()) {   // the values a face already answers: where it acts, its axis, which way it pushes
  const it = M.getItem(s, id), f = faces.length ? faceOf(faces, body) : null; if (!it) return s;
  if (it.at && it.at.every((x) => !x) && !S.vown[`${id}.at`]) delete it.at;   // left out, the engine takes the middle of the faces
  if (kind === 'cylindrical' && f) { it.cyl = { axis: axisOfFace(faces, body), center: f.mid.map((x) => +x.toFixed(3)) }; }
  if (kind === 'moment' && f && it.moment) { const a = 'xyz'.indexOf(axisOfFace(faces, body)); S.vdir[`${id}.moment`] = [0, 1, 2].map((i) => +(i === a)); }
  if (kind === 'depth' && f) { const u = it.depth.down, i = u.findIndex((x) => Math.abs(x) > 0.99); if (i >= 0) M.setLevel(it, +(u[i] < 0 ? f.box.hi[i] : f.box.lo[i]).toFixed(3)); }   // full to the top of the faces
  if (kind === 'force' && f?.flat && f.dir) S.vdir[`${id}.vector`] = f.dir.map((x) => -x);
  if (['force', 'bearing'].includes(kind) && f && !f.flat) for (const k of ['vector', 'force']) S.vdir[`${id}.${k}`] = axisOfFace(faces, body) === 'z' ? [0, -1, 0] : [0, 0, -1];   // in a hole: across it, down where that is across
  return s;
}
const DONE = new Set(['fixed', 'named_selection', 'bonded', 'pin']);

// ---------------------------------------------------------------- one card, one Apply: the row is in the draft from the first moment, its faces are clicked while its values are typed
// S.live: the row the card is about. isNew: it is being added. from: the draft before it. S.picking.live: a click on the model goes into it
const sidesOf = (s, id, it = M.getItem(s, id)) => (!it ? [] : id.startsWith('ns/') || id.startsWith('mesh/local/') ? ['faces'] : id.startsWith('conn/') ? two[it.type] || [] : /^bc\/|(^|\/)load\/\d+$/.test(id) && !M.faceless(M.kindOf(id, it)) ? ['scope'] : []);
const sideAt = (s, id, key) => { const it = M.getItem(s, id); return id.startsWith('ns/') ? it : key === 'faces' ? (it.faces?.length || !it.box ? it.faces : it.box) : it?.[key === 'scope' ? 'region' : key]; };
const bare = (s, r) => { if (typeof r === 'string') r = r === 'ALL' ? r : s.regions?.[r]; return r == null || (Array.isArray(r) ? !r.length : Array.isArray(r.faces) && !r.faces.length); };
const TYPE = { p_MPa: 'Type how large the pressure is.', vector: 'Type how large it is.', force: 'Type how large the force is.', moment: 'Type how large the moment is.', rpm: 'Type how fast it turns.', preload_N: 'Type how hard the bolt clamps.', size_mm: 'Type the size of an element.', accel_g: 'Type how hard it shakes.', power_W: 'Type how much heat.', q_W_m2: 'Type how much heat.' };
// the point a new row acts from: nobody has typed it, and nobody has said that the middle of the faces is meant. A saved setup without one means the middle
const pointless = (s, L) => !!L?.isNew && !L.mid && ['remote_force', 'remote_disp'].includes(L.kind) && !!M.getItem(s, L.id) && !M.getItem(s, L.id).at;
function lacks(s, L, faces = false) {   // the first thing an Apply still needs: { key, msg }
  const it = M.getItem(s, L.id), k = M.kindOf(L.id, it), len = (v) => Math.hypot(...(v || [0])), side = sidesOf(s, L.id, it).find((x) => bare(s, sideAt(s, L.id, x))); if (side) return { key: side, faces: true, msg: `Click the faces ${sideWords(it, side) || (L.kind === 'named_selection' ? 'that belong together' : L.kind === 'face_sizing' ? 'that need a finer mesh' : 'it sits on')}.` };
  if (faces || !it || !L.isNew || !/^bc\/|^conn\/|^mesh\/local\/|(^|\/)load\/\d+$/.test(L.id)) return null; if (/^bc\//.test(L.id) && 'dofs' in it && !it.dofs?.length) return { key: 'dofs', msg: 'Tick at least one direction.' };
  if (pointless(s, L)) return { key: 'at', msg: 'Type where the point is, or use the middle of the faces.' };
  if (it.type === 'remote') return len(it.force) || len(it.moment) ? null : L.kind === 'moment' ? { key: 'moment', msg: TYPE.moment } : { key: 'vector', msg: TYPE.force };
  if (k === 'moved') return it.support ? (len(it.vector) ? null : { key: 'vector', msg: 'Type how far it moves.' }) : { key: 'support', msg: 'Choose the support that moves.' };
  if (k === 'gravity') return len(it.vector) ? null : { key: 'vector', msg: 'Type how strong gravity is.' }; const key = M.firstEmptyField(s, L.id); return key ? { key: key === 'force' ? 'vector' : key, msg: TYPE[key] || 'Type a number.' } : null;
}
export const needs = () => (S.live && setup() ? lacks(setup(), S.live) : null);   // Apply is the blue button only once nothing is missing
function done() { if (S.picking?.live) S.picking = null; S.live = null; S.miss = null; }
function leave() {   // the card is left without Apply: a new row without its faces goes, a changed one stays in the draft
  const L = S.live; if (!L) return; if (S.draft && (L.isNew ? lacks(S.draft, L, true) : same(S.draft, L.from || saved()))) S.draft = L.from; done();
}
const start = () => { leave(); return base(); };   // what a click outside the card starts from
onChange(() => {
  const L = S.live; if (!L) return; if (L.pid !== S.pid || (L.isNew && !S.draft)) return done(); if (S.sel !== L.id) return leave();
  if (!S.picking) if (L.isNew ? lacks(S.draft, L, true) : !S.draft || same(S.draft, L.from || saved())) { leave(); if (L.isNew) S.sel = null; }
});
function begin(kind, r) { const id = r.nodeId, it = M.getItem(r.setup, id), from = S.draft; for (const k of ['vector', 'moment', 'at', 'force']) { delete S.vdir[`${id}.${k}`]; delete S.vown[`${id}.${k}`]; } if (it?.at?.every((x) => !x)) delete it.at; edit(r.setup, id); chosen(); S.live = { id, kind, isNew: true, from, pid: S.pid, turn: !(it?.vector ?? it?.force)?.some?.((x) => x) }; const row = rowsOf(S.draft).find((x) => x.id === id); if (row) row.live = S.live; }
function aim(id, key) {   // the model waits for the faces of this side
  const s = setup(), it = items(s).find((x) => x.id === id), second = key === 'b' || key === 'thread', ns = id.startsWith('ns/'), cur = second ? it?.faces2 : it?.faces ?? facesOf(M.getItem(s, id)?.[key === 'scope' ? 'region' : key] ?? (ns ? id.slice(3) : null)), body = (second ? it?.body2 : it?.body) || null, r0 = ns ? M.getItem(s, id) : M.getItem(s, id)?.[key === 'scope' ? 'region' : key], r = typeof r0 === 'string' ? s.regions?.[r0] : r0, L = S.live;
  (L.was ??= {})[key] ??= { r: structuredClone(r0), def: typeof r0 === 'string' ? structuredClone(r) : null, faces: [...(cur || [])] };
  S.picking = { live: true, kind: L.kind || it?.kind || (ns ? 'named_selection' : id.startsWith('mesh/local/') ? 'face_sizing' : 'probe'), name: it?.name || (ns ? id.slice(3) : id.startsWith('mesh/local/') ? 'Finer mesh' : id.split('/').pop()), id, key, faces: [...(cur || [])], body, also: [], shape: body && body !== mainBody() && r && !Array.isArray(r) && !Array.isArray(r.faces) ? r : null, side: it?.group === 'connections' || two[L.kind] ? key : null };
  const G = key === 'scope' && partsOf(r); if (G) { const last = G.pop(); Object.assign(S.picking, last, { also: G }); }
}
// the free face opposite one that is in use, for the row that waits for its faces: a load goes on the far end, a second temperature on the other side. The part need not be turned for it
// among several solids: only faces of the one that is chosen, else the far end of all of them together. { body, face, of, back }
export function across() {
  const p = S.picking; if (!p?.live || !S.M || p.key !== 'scope' || p.also?.length || p.faces.length > 1 || p.shape || (p.faces.length && !/^(fixed|displacement)$/.test(p.kind))) return null;
  const all = S.M.bodies.map((b) => b.id).filter(numbered), only = p.faces.length ? [p.body || mainBody()] : S.body ? [S.body] : all.length === 1 ? all : null; if (!all.length || (only && !all.includes(only[0]))) return null;
  const s = setup(), L = items(s).filter((x) => x.id !== p.id && !x.off && ['supports', 'loads'].includes(x.group) && x.it?.region && x.it.region !== 'ALL').map((x) => ({ kind: x.kind, on: viewSides(x.it.region, s).flatMap((o) => o.faces.map((face) => ({ body: o.body || mainBody(), face }))) })), at = (o) => L.filter((x) => x.on.some((y) => y.body === o.body && y.face === o.face)).map((x) => x.kind);
  const from = p.faces.length ? p.faces.map((face) => ({ body: only[0], face })) : [...L.filter((x) => x.kind !== p.kind), ...L.filter((x) => x.kind === p.kind)].reverse().flatMap((x) => x.on), far = from.map((f) => ({ ...farFace(f.face, f.body, only), of: f.face })).filter((o) => o.body && !taken(p, o));
  const o = far.find((x) => !at(x).length && !p.faces.includes(x.face)); if (o) return o;
  if (p.faces.length || !/^(force|pressure|moment|remote_force|flux|film|heat|fixed)$/.test(p.kind)) return null;
  if (/^(force|pressure|moment|remote_force|flux)$/.test(p.kind)) { const o2 = far.find((x) => at(x).every((k) => k === p.kind)); if (o2) return o2; }   // two loads of one kind may share a face
  return behind(p, only || all, at);
}
// nothing to be opposite of yet: the largest flat face that looks away from the eye, the one that cannot be clicked without turning the part
function behind(p, B, at) {
  const e = act.viewDir?.() || home().dir, l = Math.hypot(...e) || 1; let best = null, most = 0;
  for (const body of B) for (const [face, q] of flats(body)) { const away = -q.dir.reduce((s, x, i) => s + x * e[i], 0) / l, size = q.area * away; if (away > 0.05 && size > most * 1.001 && !at({ body, face }).length && (B.length > 1 ? outermost(face, body) : !covered(face, body)) && !taken(p, { body, face })) { most = size; best = { body, face, back: true }; } }
  return best;
}
// how the button names it: on one solid by its number, among several with the name of the solid, as "Underside of base"
export function acrossWords(o, too) {
  const end = o.back ? 'at the back' : `opposite${too ? ', too' : ''}`; if (S.M.bodies.length < 2) return `${faceName(o.face)}, ${end}`; const name = bodyName(o.body), q = flats(o.body).get(o.face), z = q?.dir[2] || 0, b = Math.abs(z) > 0.99 && home().up[2] === 1 && bounds(S.M, [o.body]), way = b && Math.abs(q.mid[2] - (z > 0 ? b.hi : b.lo)[2]) < 1e-4 * span() && (z > 0 ? 'Top' : 'Underside');
  return way ? `${way} of ${name}${o.back ? '' : `, ${end}`}` : `${faceName(o.face)} of ${name}, ${end}`;
}
// every face that no heat goes in or out of yet, part by part, without those another part covers; null: there is none, or this row does not ask for it. Air is around all of them
export function rest() {
  const p = S.picking; if (!p?.live || p.key !== 'scope' || p.kind !== 'film' || !S.M) return null; const s = setup(), used = {}, use = (r) => { for (const o of r == null || r === 'ALL' ? [] : viewSides(r, s)) (used[o.body] ??= new Set(), o.faces.forEach((f) => used[o.body].add(f))); };
  for (const x of items(s)) if (!x.off && x.id !== p.id) if (['film', 'flux', 'heat'].includes(x.kind)) use(x.it.region); else if (x.it?.temperature_C != null) use(x.it.region); else if (x.group === 'connections') for (const k of two[x.it.type] || []) use(x.it[k]);
  const B = S.M.bodies.map((b) => b.id).filter(numbered), n = {}; for (const b of B) for (const f of facesAll(b)) n[f] = (n[f] || 0) + 1; const G = B.map((body) => ({ body, faces: facesAll(body).filter((f) => !used[body]?.has(f) && n[f] < 2), shape: null })).filter((g) => g.faces.length), size = G.reduce((a, g) => a + g.faces.length, 0);
  return size && size !== pickOf(p) ? G : null;
}
// what else the last clicked face may have meant: the whole hole, all holes of its size, its pocket, equal faces, the opposite face. [{ kind, faces, words }], only what adds a face
const read = new WeakMap(), SAYS = { hole: () => 'Whole hole', holes: (o) => `${o.n > 2 ? `All ${o.n}` : 'Both'} holes Ø${say(2 * o.r, 'len', 2).replace(/\.0+(?=\D|$)/, '')}`, pocket: (o) => `Pocket, ${o.n} faces`, cutout: (o) => `Cutout, ${o.n} faces`, tangent: (o) => `Tangent faces, ${o.n}`, equal: (o) => `${o.n} equal faces` };
export function more() {
  const p = S.picking, id = p?.faces?.at(-1), body = p?.body || mainBody(), b = id != null && !p.hits && !p.shape && !['bolt', 'solids', 'solid'].includes(p.kind) && own(body) && S.M?.bodies.find((x) => x.id === body); if (!b || !(id < 100000)) return [];
  let R = read.get(b.faceOf); if (!R || R.pos !== b.pos) read.set(b.faceOf, R = { pos: b.pos, F: readFaces(b, body === mainBody() ? S.b?.faces || [] : []), of: new Map() }); if (!R.of.has(id)) R.of.set(id, alike(R.F, id));
  const one = ['cylindrical', 'bearing', 'pin'].includes(p.kind), far = one || across() ? null : farFace(id, body, [body]), O = R.of.get(id).filter((o) => !(one && o.kind !== 'hole') && o.faces.some((f) => !p.faces.includes(f))).slice(0, 3).map((o) => ({ ...o, words: SAYS[o.kind](o) }));   // a hinge has one axis
  return far && !p.faces.includes(far.face) ? [...O.slice(0, 2), { kind: 'opposite', faces: [far.face], words: `${faceName(far.face)}, opposite` }] : O;
}
// several faces of one part at once; what refuses a face leaves only that one out
function takeAll(body, faces) {
  const p = S.picking; let no = '', n = 0; if ((p.body || mainBody()) !== body || p.shape) return ''; for (const face of faces) if (!p.faces.includes(face)) { const why = taken(p, { ...spot({ body, face }), body, face, at: faceOf([face], body)?.at }); if (why) { no = why; continue; } p.faces = [...p.faces, face]; n++; }
  if (n) sit(); return no && (n ? 'Some faces are left out: they are in use by another row.' : no);
}
function press(hit) {   // what goes under the head of a new bolt also says where its nut is
  const p = S.picking, L = S.live, head = p.kind === 'bolt' && p.key === 'head' && L?.isNew, mine = L?.nut && p.key === 'thread';
  if (mine) { if (p.faces.includes(hit.face) && p.body === hit.body) return ''; const was = { faces: p.faces, shape: p.shape, body: p.body, also: p.also }; Object.assign(p, { faces: [], shape: null, body: null, also: [] }); const no = pick(hit); if (no) Object.assign(p, was); else L.nut = false; return no; }   // a click takes another face in place of the found one
  if (head) { const seat = act.headSeat?.(hit); if (seat) hit = { ...spot(seat), ...seat }; }
  const no = pick(hit); return !no && head && S.picking === p && pickOf(p) ? nut(hit) : no;
}
function nut(hit) {   // the far end of the clicked hole, taken at once and open for another click
  const L = S.live, p = S.picking, N = act.nutOf?.(hit); if (!N || !(bare(setup(), sideAt(setup(), p.id, 'thread')) || L.nut)) return '';
  const s = base(), it = M.getItem(s, p.id); if (N.size && it.d_mm === 8 && it.preload_N === M.boltPreloadFor('M8')) { it.d_mm = N.d; it.preload_N = M.boltPreloadFor(N.size); } if (L.nut) it.thread = null; edit(s, p.id); L.nut = false; L.noNut = N.face == null; if (L.noNut) return '';
  aim(p.id, 'thread'); if (pick({ ...spot(N), ...N })) { S.picking = p; return ''; } L.nut = true;
  act.say(`Nut on ${own(N.body) ? faceName(N.face) : 'the flat face'}${S.M.bodies.length > 1 ? ` of ${bodyName(N.body)}` : ''}, other side. Click another face to change it.`, null, 9000); return '';
}
function pick(hit) {   // a face goes in or out; what refuses it comes back as a sentence
  let p = S.picking; const body = hit.body, other = p.side && p.live && p.side === two[p.kind]?.[0] ? two[p.kind][1] : null;
  if (other && p.faces.length && !p.faces.includes(hit.face) && bare(setup(), sideAt(setup(), p.id, other)) && (p.kind === 'bolt' || body !== (p.body || mainBody()))) { aim(p.id, other); p = S.picking; }   // the first side stands, and this face is of the other one
  const there = groups(p).some((g) => g.body === body && g.faces.includes(hit.face)), no = !there && taken(p, hit); if (no) return no; if (many(p)) return gather(p, hit);
  const H = p.kind === 'bolt' && p.live && act.holeNear?.(hit); if (H && (own(body) ? !H.one : !H.only)) return bore(p, hit, H.R, there && (p.body || mainBody()) === body);   // the head or the nut of a bolt sits around one hole
  if (p.live && groups(p).length && (p.body || mainBody()) !== body) act.say(`${p.name} sits on one part at a time: it left ${bodyName(p.body)} for ${bodyName(body)}. To keep both, add another one.`, null, 9000);
  if (!own(body)) { const m = shapeAt(hit); if (!m.ok) return m.error; p.shape = m.region; p.faces = [hit.face]; p.body = body; p.also = []; return sit(); }
  p.also = []; if (p.body && p.body !== body) p.faces = []; p.shape = null; p.body = body; p.faces = p.faces.includes(hit.face) ? p.faces.filter((x) => x !== hit.face) : [...p.faces, hit.face]; return sit();
}
const NEAR = 1.45;   // the head of a bolt is 1.6 times as wide as the bolt, and its hole a tenth wider than the bolt
// a click on a flat face with several holes means the nearest one: the face and the wall of that hole, or on a part without face numbers the ring around it. The same hole again takes it out
function bore(p, hit, R, there) {
  const s = setup(), pair = facesOf(M.getItem(s, p.id)?.[p.key === 'head' ? 'thread' : 'head'] ?? null), wall = R.faces.filter((f) => !pair.includes(f)); p.also = [];
  if (own(hit.body)) { const all = [hit.face, ...wall], off = there && all.every((f) => p.faces.includes(f)); p.shape = null; p.body = hit.body; p.faces = off ? [] : all; return sit(); }
  const c = [0, 1, 2].map((i) => (i === R.a ? (R.lo + R.hi) / 2 : R.c[[0, 1, 2].filter((k) => k !== R.a).indexOf(i)])).map((x) => +x.toFixed(6) || 0), ring = { cylinder: { center: c, axis: 'xyz'[R.a], radius: +(NEAR * R.r).toFixed(6), inside: true } }, m = shapeAt(hit); if (!m.ok) return m.error; const { body, ...r } = m.region, next = { and: [...(r.and || [r]), ring], ...(body ? { body } : {}) };
  const off = there && p.shape && same(p.shape, next); p.shape = off ? null : next; p.faces = off ? [] : [hit.face]; p.body = hit.body; return sit();
}
function sit() {   // what is clicked goes into the draft at once
  const p = S.picking, L = S.live; if (!p.live) return ''; let s = base(); const it = M.getItem(s, p.id), was = L.was[p.key], k = p.key === 'scope' ? 'region' : p.key, back = !p.shape && !p.also?.length && !partsOf(was.r) && was.r != null && was.faces.length && same([...was.faces].sort(), [...p.faces].sort()), r = region(p);   // back: the same faces as before, so its circle or box stays
  if (p.id.startsWith('ns/')) s = M.setProp(s, p.id, 'faces', back ? was.r : r || { faces: [] });
  else if (p.key === 'faces') it.faces = [...p.faces];
  else if (back) { it[k] = was.r; if (was.def) s.regions[was.r] = was.def; }
  else if (typeof it[k] === 'string' && s.regions?.[it[k]] && uses(s, it[k]) < 2) s.regions[it[k]] = r || { faces: [] }; else it[k] = r;   // a named selection others use too is not changed behind their back
  if (L.isNew && p.key === 'scope' && p.faces.length && !p.also?.length) {   // the values the face already answers, unless they were typed
    const kept = L.placed, held = kept && !same(kept, it.cyl || it.depth?.from), dir = { ...S.vdir }, key = p.kind === 'moment' ? 'moment' : 'vector', cyl = it.cyl, from = it.depth?.from; s = place(s, p.id, p.kind, p.faces, p.body || mainBody()); if (held && cyl) it.cyl = cyl; if (held && from) it.depth.from = from; if (!held) L.placed = structuredClone(it.cyl || it.depth?.from);
    if (L.own) S.vdir = dir; else { const d = S.vdir[`${p.id}.${key}`], f = key === 'moment' ? 'moment' : 'vector' in it ? 'vector' : 'force', n = Math.hypot(...(it[f] || [0])); if (d && n && L.turn) it[f] = d.map((x) => +(x * n).toPrecision(9)); }
  }
  edit(s, p.id); const L2 = sidesOf(s, p.id).some((x) => bare(s, sideAt(s, p.id, x)));
  if (L.isNew && !L2 && globalThis.event?.type !== 'keydown') { const next = L.want || lacks(s, L)?.key || (!L.met && !DONE.has(L.kind) && (L.kind === 'bolt' ? 'preload_N' : L.kind === 'displacement' ? `moves-${(it.dofs?.[0] ?? 1) - 1}` : true)); if (next) { S.focusField = next; if (L.want) S.moreFields = S.mark = true; } L.want = null; L.met = true; }   // the cursor waits in the first value; with the keyboard more faces can follow
  return '';
}

const pairsOf = (c, out, firm = () => false) => Object.fromEntries(c.pairs.filter((x) => !x.pair.some((k) => out.includes(k))).map((x) => [x.pair.join('-'), firm(x) ? 'bonded' : x.as]).sort((a, b) => (b[1] === 'contact') - (a[1] === 'contact')));   // what can slide or lift comes first: those are the ones to look at
// A save that comes back closes the card it was for. What is asked for while it runs waits for it, with the clicks on the model that follow, so none of them is lost
function afterSave(kind, f) {
  S.pop = null; const q = S.picking = { kind, name: 'Saving', faces: [], hits: [] }; emit();
  return written.then(() => { if (S.picking !== q) return; S.picking = null; f(); for (const h of q.hits) if (S.picking) act.togglePick(h); });
}
const ASKS = new Set(['harmonic', 'random', 'shock', 'transient', 'nonlinear']);   // what shakes it, for how long, or how it yields is the user's to say first
Object.assign(act, {
  dirty,
  insert(kind) {
    if (saving && kind !== 'mating_part') return afterSave(kind, () => act.insert(kind));
    S.pop = null; if (kind === 'mating_part') return act.addPart(); if (!M.faceless(kind)) return act.pickFaces(kind); const at = S.sel; arrows(); S.sel = at;
    const r = M.insert(start(), kind, { faces: [], nodeId: S.sel, step: chosen(), loadCases: ctx().loadCases });
    if (kind === 'step') {   // the new case and the menu for its load stand there at once, the save runs behind them. Refused, both go again
      const had = S.draft; S.draft = r.setup; S.sel = r.nodeId; S.advanced = true; S.pop = `insert-load@${r.nodeId.split('/')[1]}`;
      return save(r.setup, { ahead: true }).then((ok) => { if (ok || S.clash) return; S.draft = had; S.sel = at; S.pop = null; emit(); });
    }
    begin(kind, r); S.picking = null; S.focusField = M.firstEmptyField(r.setup, r.nodeId) || true;
  },
  insertIn(j, kind) { S.sel = `step/${j}`; S.face = null; act.insert(kind); },   // a load in this load case
  caseFrom(id) {   // a new load case that starts with this load: the same faces, and its own size and direction to type
    S.pop = null; S.face = null; const r = M.insert(start(), 'step'), src = M.getItem(r.setup, id.replace(/^load\//, 'step/0/load/')); if (!src) return; const at = `step/${r.setup.steps.length - 1}`; r.setup.steps.at(-1).loads.push(structuredClone(src));
    begin(M.kindOf(`${at}/load/0`, src), { setup: r.setup, nodeId: `${at}/load/0` }); S.picking = null; S.advanced = true; S.focusField = true; emit();
  },
  // the clicked face gets this at once. What it refuses is said, and the card of the face stays
  put(kind) {
    if (saving) return afterSave(kind, () => act.put(kind));
    const f = S.face; act.pickFaces(kind); const p = S.picking; if (!p) return; if (!pickOf(p)) { S.draft = S.live.from; done(); S.sel = null; S.face = f; return emit(); }
    if (p.side) { aim(p.id, two[kind][1]); return emit(); } if (DONE.has(kind)) return act.applyDraft();
  },
  // straight to one field, found by its name. how: row, a row that is there; add, a kind of row still to add; def, a part of the setup still to set up; analysis, another analysis
  async want(how, what, key) {
    S.pop = null; S.face = null; leave(); S.picking = null; arrows(); const there = () => { S.mats = false; S.matForm = null; S.moreFields = true; S.focusField = key; S.mark = true; emit(); };
    if (how === 'row') { if (!['shape', 'setup', 'loads'].includes(S.mode)) act.setMode('setup'); S.sel = what; if (/^(mesh|settings|ns|probe|step)/.test(what)) S.advanced = true; return there(); }
    if (how === 'add') { act.insert(what); if (S.picking?.live) S.live.want = key; return there(); }
    if (how === 'def') act.addDef(what); else { await act.setAnalysis(what); S.sel = 'analysis'; } there();
  },
  // the card "Pass when" with the usual safety factor already filled in, so only Apply is left. One that is there stays
  async needFactor() {
    await act.want('row', 'criteria', 'criteria.sf_required'); const s = start(); if (s.criteria?.sf_required != null) return;
    S.draft = M.setProp(s, 'criteria', 'criteria.sf_required', S.b?.brief?.sf_required ?? M.SF_DEFAULT); emit();
  },
  // the bolt's card with the washers it needs already filled in, so only Apply and Check are left. A wider one that is there stays
  async washers(i, head, nut) {
    await act.want('row', `conn/${i}`, +head ? 'head_mm' : 'nut_mm'); const s = structuredClone(start()), c = s.connections?.[i]; if (!c) return;
    for (const [k, v] of [['head_mm', +head], ['nut_mm', +nut]]) if (v > (c[k] || 0)) c[k] = washerFor(c.d_mm, v); S.draft = s; emit();
  },
  pickFaces(kind) {   // a new row: its card opens at once, and the model waits for its faces. With a face already chosen it starts there
    const f = S.face, s0 = start(), meet = !f && ['bonded', 'contact', 'pin'].includes(kind) && touching(kind); S.pop = null; S.toast = null; if (kind !== 'named_selection' && kind !== 'face_sizing') arrows();
    const r = M.insert(s0, kind, { faces: [], nodeId: null, step: chosen(), loadCases: ctx().loadCases }); S.tool = 'select';
    if (meet) {   // faces that touch hide each other, so they are proposed instead of clicked
      const it = M.getItem(r.setup, r.nodeId); it.a = meet[0]; it.b = meet[1]; begin(kind, r); S.picking = null; S.focusField = true; return act.say('These are the faces that touch. Change them on the card if you mean others.', null, 9000);
    }
    begin(kind, r); aim(r.nodeId, sidesOf(r.setup, r.nodeId)[0]);
    if (f && (!own(f.body) || (f.face >= 0 && f.face < 100000))) { const no = press({ ...spot(f), body: f.body || mainBody(), face: f.face, at: f.at }); if (no) act.say(no); } emit();
  },
  repick(id, key) {   // other faces for a row that is there, on its card
    if (saving) return afterSave('faces', () => act.repick(id, key));
    if (S.live?.id !== id) { leave(); S.live = { id, from: S.draft, pid: S.pid }; } S.sel = id; S.pop = S.face = S.toast = null; S.mats = false; S.tool = 'select'; aim(id, key); emit();
  },
  togglePick(hit) {   // a click on the model while picking
    if (S.picking.hits) { S.picking.hits.push(hit); return emit(); }
    if (S.picking.kind === 'solids') { const k = S.b.solids.solids.find((x) => x.faces.includes(hit.face))?.solid; return k ? act.dropSolids(k) : undefined; }
    if (S.picking.kind === 'solid') { const k = S.b.solids?.solids.find((x) => x.faces.includes(hit.face))?.solid; return k ? act.pickSolid(k) : undefined; }
    S.toast = null; const no = press(hit); if (no) return act.say(no); S.hit = hit; emit();   // where it was clicked: a circle or a box starts there
  },
  placeAxis(hit) {   // a click on a round face while the card of a spinning load is open: it turns about the middle of that face; false: the click means something else
    const id = S.sel, was = id && M.getItem(setup() || {}, id); if (was?.type !== 'centrifugal' || !hit || faceOf([hit.face], hit.body)?.flat) return false;
    let a = hit.body === mainBody() ? act.axisAt(hit.face) : null; if (!a) { const c = act.roundEdge(hit) ? null : shapeAt(hit).region?.and?.find((x) => x.cylinder)?.cylinder; if (!c) return false; a = { center: c.center, axis: ['x', 'y', 'z'].map((k) => +(k === c.axis)) }; }
    const s = base(), it = M.getItem(s, id); Object.assign(it, a); if (!it.rpm && !it.omega_rad_s) S.focusField = 'rpm'; edit(s, id); act.say('It turns about the middle of this round face.'); return true;
  },
  pickAcross(face, body) { act.togglePick({ ...spot({ body, face: +face }), body, face: +face, at: faceOf([+face], body).at }); },
  pickMore(kind) { const o = more().find((x) => x.kind === kind); if (!o) return; S.toast = null; const no = takeAll(S.picking.body || mainBody(), o.faces); if (no) act.say(no); emit(); },
  pickOnly(hit) {   // Alt and a click: this face in place of what is picked
    const p = S.picking; if (p.hits || p.kind === 'solids' || p.kind === 'solid') return act.togglePick(hit); const was = { faces: p.faces, shape: p.shape, body: p.body, also: p.also }; Object.assign(p, { faces: [], shape: null, body: null, also: [] }); S.toast = null; const no = press(hit); if (no) { Object.assign(p, was); return act.say(no); } S.hit = hit; emit();
  },
  boxing: () => !!S.picking && !S.compare && !S.picking.hits && !['bolt', 'solids', 'solid'].includes(S.picking.kind),
  pickBox(L) {   // every whole face in the drawn box, [{ body, face }]. A row that sits on one part takes those of its part, or of the part with the most
    const p = S.picking, by = {}; if (!act.boxing()) return; for (const x of L) if (own(x.body)) (by[x.body] ??= []).push(x.face); const B = Object.keys(by).sort((a, b) => by[b].length - by[a].length), first = pickOf(p) ? p.body || mainBody() : B[0]; S.toast = null; if (!B.length) return act.say('No whole face lies in the box.');
    if (!pickOf(p)) p.body = first; let no = by[first] ? takeAll(first, by[first]) : ''; if (many(p)) for (const body of B) if (body !== first) for (const face of by[body]) if (!groups(p).some((g) => g.body === body && g.faces.includes(face))) { const hit = { ...spot({ body, face }), body, face, at: faceOf([face], body)?.at }; no = taken(p, hit) || gather(p, hit) || no; }
    if (!pickOf(p)) p.body = null; if (no) act.say(no); emit();
  },
  pickNone() { const p = S.picking; if (!p || p.hits) return; S.toast = null; Object.assign(p, { faces: [], shape: null, body: null, also: [] }); sit(); emit(); },
  pickRest() { const G = rest(), last = G?.pop(); if (!last) return; S.toast = null; Object.assign(S.picking, last, { also: G }); sit(); if (S.M.bodies.some((b) => !numbered(b.id))) return act.say('Click the faces of the parts that came from another file yourself.', null, 9000); emit(); },
  // heat through faces, in W for all of them or in W for each square metre. What is typed with the other unit behind it switches over
  heatSize(value) {
    const s = base(), it = M.getItem(s, S.sel); if (!it) return; const all = it.type === 'heat_power', { v, why, u } = typed(value, (all ? ['W', 'W/m²'] : ['W/m²', 'W']).map((k) => unit(k)[0])); if (why) { S.problems = [why]; return emit(); }
    const W = u ? u === unit('W')[0] : all; delete it.power_W; delete it.q_W_m2; it.type = W ? 'heat_power' : 'heat_flux'; it[W ? 'power_W' : 'q_W_m2'] = +into(v ?? 0, W ? 'W' : 'W/m²').toPrecision(9); edit(s);
  },
  awayHz(i, value) { const { v, why, u } = typed(value, S.awayRpm ? ['rpm', 'Hz'] : ['Hz', 'rpm']); if (why) { S.problems = [why]; return emit(); } if (u) act.awayBy(u); act.awaySet(+i, v == null ? null : { hz: +(S.awayRpm ? v / 60 : v).toPrecision(9) }); },
  awayPct(i, value) { const { v, why } = typed(value, '%'); if (why) { S.problems = [why]; return emit(); } act.awaySet(+i, { pct: v ?? 0 }); },
  awaySet(i, x) { const s = base(), L = [...(s.criteria?.keep_away || [])]; if (x) L[i] = { hz: 0, pct: 20, ...L[i], ...x }; else L.splice(i, 1); S.awayMore = false; edit(M.setProp(s, 'criteria', 'criteria.keep_away', L)); },   // null: this one goes
  awayBy(u) { S.awayRpm = u === 'rpm'; keep('rpm', S.awayRpm); emit(); },
  awayAdd() { S.awayMore = true; S.focusField = `away-${S.b?.setup && (base().criteria?.keep_away || []).length}`; emit(); },
  async awayFind() { const s = saved(); s.modes = Math.min(4 * (s.modes ?? 6), 200); if (await save(s)) act.check(); },   // too few were found to say yes or no
  heatBy(how) {   // the same heat, said the other way
    forget(); const s = base(), it = M.getItem(s, S.sel); if (!it) return; const W = how === 'all', v = it.power_W ?? it.q_W_m2 ?? 0, a = areaIn(it.region, s) * 1e-6; if (W === (it.type === 'heat_power')) return emit(); delete it.power_W; delete it.q_W_m2;
    it.type = W ? 'heat_power' : 'heat_flux'; it[W ? 'power_W' : 'q_W_m2'] = a ? +(W ? v * a : v / a).toPrecision(6) : 0; edit(s);
  },
  applyFaces(how) {   // a card with values has its own Apply; what only asks for faces hands them on
    const p = S.picking; if (!p) return; if (p.live) return act.applyDraft(how); if (!pickOf(p) || p.hits) return; S.picking = null; p.on(region(p)); emit();
  },
  selKind(kind) { if (S.picking?.live) S.picking = null; act.field('kind', 'raw', kind); S.focusField = { plane: 'g.plane.at', box: 'g.box.min', cylinder: 'g.cylinder.center' }[kind] || null; if (kind === 'faces') act.repick(S.sel, 'faces'); },
  // a STEP with several solids: each one a part, after a look at what holds each pair together, or only one of them (assembly.py, settle). One step in History, and Undo takes it back
  splitSolids() {   // before the solids are parts, and again from Setup once they are
    const c = S.b.solids, out = setup()?.part_solid ? c.solids.map((x) => x.solid).filter((k) => !c.used.includes(k)) : []; S.toast = S.picking = null; if (!c.pairs.length) return act.joinSolids(); arrows(); S.sel = S.face = null; S.joins = { pid: S.pid, as: pairsOf(c, out), out }; emit();
  },
  joinAs(k, v) { for (const x of k === 'all' ? Object.keys(S.joins.as) : k.split(',')) S.joins.as[x] = v; emit(); },
  hideJoins() { S.joins = null; emit(); },
  // which solids count: the ones that run into another start left out, and what a left out one held together starts joined firmly. Nothing changes before the last button
  chooseSolids() {
    const c = S.b.solids, was = setup()?.part_solid ? c.solids.map((x) => x.solid).filter((k) => !c.used.includes(k)) : []; S.pop = S.joins = S.toast = null; S.sel = S.face = null; S.askedSolids = false; arrows(); S.sel = null; S.tool = 'select';
    S.picking = { kind: 'solids', name: 'Choose parts', faces: [], body: null, side: null, out: setup()?.part_solid ? was : [...c.out], on() {
      const out = this.out, left = c.solids.filter((x) => !out.includes(x.solid)), bad = c.into.find((p) => !p.some((k) => out.includes(k))), stop = (t) => { S.picking = this; act.say(t); }, word = (k) => c.solids.find((x) => x.solid === k).name;
      if (!left.length) return stop('Keep at least one part.'); if (bad) return stop(`${word(bad[0])} and ${word(bad[1])} run into each other. Leave one of them out.`); if (left.length === 1) return settle(left[0].solid, `Used only solid ${left[0].solid}`);
      const firm = new Set(out.filter((k) => !was.includes(k)).flatMap((k) => c.holds[k] || []).map((p) => p.join('-'))), as = pairsOf(c, out, (x) => firm.has([...x.pair].sort((a, b) => a - b).join('-')));
      S.joins = { pid: S.pid, as, out }; if (!Object.keys(as).length) return act.joinSolids(); } }; act.dropSolids();
  },
  dropScrews() { act.dropSolids(S.b.solids.screws.join('-')); },
  dropSolids(ks) {   // "11-12": all of them go, or all come back when none is left in
    const p = S.picking; if (p?.kind !== 'solids') return; const L = ks == null ? [] : String(ks).split('-').map(Number), all = L.every((k) => p.out.includes(k)); if (L.length) { S.toast = null; p.out = all ? p.out.filter((k) => !L.includes(k)) : [...new Set([...p.out, ...L])]; }
    if (!setup()?.part_solid) { p.faces = S.b.solids.solids.filter((x) => p.out.includes(x.solid)).flatMap((x) => x.faces); p.body = mainBody(); } emit();
  },
  async joinSolids() { const as = S.b.solids.lies === 'no' ? null : S.joins?.as, out = S.joins?.out || []; if (await settle(null, setup()?.part_solid && !S.b.solids.solids.some((x) => out.includes(x.solid) === S.b.solids.used.includes(x.solid)) ? 'Changed how the parts are held together' : (S.b.solids.count - out.length > 1 ? `Split into ${S.b.solids.count - out.length} parts` : 'Kept one solid as the part'), as, out)) { S.joins = null; emit(); } },
  pickSolids() { S.pop = S.joins = null; S.sel = S.face = null; S.askedSolids = false; arrows(); S.sel = null; S.tool = 'select'; S.picking = { kind: 'solid', name: 'Use only one', faces: [], body: null, side: null, on() { return settle(this.solid, `Used only solid ${this.solid}`); } }; emit(); },
  pickSolid(k) { const x = S.b?.solids?.solids.find((q) => q.solid === +k); if (!x) return; if (S.picking?.kind !== 'solid') act.pickSolids(); Object.assign(S.picking, { solid: x.solid, faces: x.faces, body: mainBody() }); emit(); },
  askSolids() { S.toast = S.joins = null; S.picking = null; S.sel = S.face = null; S.askedSolids = true; arrows(); emit(); },
  hideSolids() { S.askedSolids = false; keep(`solids-${S.pid}`, true); emit(); },
  cancelFaces() { if (S.picking?.live) return act.cancelDraft(); S.picking = null; emit(); },

  // the card's fields
  field(key, i, value) {   // i: which of X Y Z, or how to read the value
    const id = S.sel; if (!id) return; if (id === 'material/part' && key === 'preset' && S.materials.some((m) => m.key === value)) return act.setMat(value); const n = (v) => { const x = typed(v); if (x.why) S.problems = [x.why]; return x.v; };
    if (key.startsWith('brief.')) { const k = key.slice(6), [a, b] = k.split('.'); const x = a === 'sf_required' ? n(value) : value; if (Number.isNaN(x)) return emit(); S.briefDraft ??= {}; if (a === 'analyses') { const L = new Set(S.briefDraft.analyses ?? S.b.brief?.analyses ?? []); value ? L.add(b) : L.delete(b); S.briefDraft.analyses = [...L]; } else S.briefDraft[a] = x; return emit(); }
    const s = base(), it = M.getItem(s, id); let v = value; if (key === 'preload' && /^\d+$/.test(value)) v = under()[+value]?.loads;
    if (i === 'num' || i === 'int') { v = n(value); if (Number.isNaN(v)) return emit(); if (noHeat(key, i, value)) { S.problems = [noHeat(key, i, value)]; return emit(); } } else if (i[0] === 'x') { const [f, zero = 0] = i.slice(1).split('o'); v = n(value); v = v == null ? null : +((v - zero) * f).toPrecision(9); if (Number.isNaN(v)) return emit(); if (noHeat(key, i, value)) { S.problems = [noHeat(key, i, value)]; return emit(); } }
    else if (i === 'dof') { const [d, on] = value, cur = M.details(s, id, ctx())?.groups.flatMap((g) => g.rows).find((r) => r.key === key)?.value || []; v = on ? [...cur, d] : cur.filter((x) => x !== d); }
    else if (/^[012]$/.test(i)) { const cur = [...(M.details(s, id, ctx()).groups.flatMap((g) => g.rows).find((r) => r.key === key)?.value || [0, 0, 0])].map(Number); cur[+i] = (n(value) ?? 0) / unit(M.details(s, id, ctx()).groups.flatMap((g) => g.rows).find((r) => r.key === key)?.unit)[1]; if (cur.some(Number.isNaN)) return emit(); v = cur; if (S.live) S.live.own = true; }
    if (key === 'at') S.vown[`${id}.at`] = true; const next = M.setProp(s, id, key, v, S.b?.props?.bbox, ctx()), nid = M.renamedId(id, key, v);
    if (key === 'name' && nid !== id && !M.getItem(next, nid)) { S.problems = [`There is already one called ${v}.`]; return emit(); }
    if (nid !== id) { if (S.draft) rows.set(S.draft, rowsOf(S.draft).map((r) => (r.id === id ? { ...r, id: nid } : r))); if (S.live?.id === id) S.live.id = nid; if (S.picking?.id === id) S.picking.id = nid; } edit(next, nid);
  },
  dirSet(key, value) { const k = `${S.sel}.${key}`; if (value === 'own') { S.vown[k] = true; return emit(); } delete S.vown[k]; act.field(key, 'raw', value.split(',').map(Number)); if (key === 'depth.down') { const it = M.getItem(S.draft || {}, S.sel); if (it) edit(place(S.draft, S.sel, 'depth', facesOf(it.region))); } },
  vsize(key, kind, value) { const id = S.sel, d = dirOf(id, key), { v, why } = typed(value, unit(kind)[0]), n = v / unit(kind)[1]; if (why) { S.problems = [why]; return emit(); } setVec(id, key, d.map((x) => +(x * n).toPrecision(9))); },
  pushTo(key, value) { if (!Math.hypot(...vecAt(S.sel, key))) S.focusField = key; act.vdirSet(key, value); },   // straight into the face or out of it; a size still to type gets the cursor
  vdirSet(key, value) { if (S.live) S.live.own = true; const id = S.sel, k = `${id}.${key}`; if (value === 'own') { S.vown[k] = true; return emit(); } delete S.vown[k]; const d = value.split(',').map(Number), cur = vecAt(id, key), n = Math.hypot(...cur); S.vdir[k] = d; if (n) setVec(id, key, d.map((x) => +(x * n).toPrecision(9))); else emit(); },
  async applyDraft(how) {   // true when what is on the card is saved. how: "stop" ends the check that is running, which reads the setup it began with; without it the server refuses
    const stay = (L) => { S.problems = L; S.seeWhy = true; if (!S.sel) act.say(sayWrong(L[0])); emit(); return false; }, no = wrongText(); if (no) return stay([no]);
    if (S.briefDraft) { const r = await ask('/brief', S.briefDraft, { quiet: true }); if (!r.ok) return stay(Object.values(r.data?.errors || { e: r.data?.error || 'It could not be saved.' })); S.briefDraft = null; readPart(); }
    const at = S.draft && rows.has(S.draft) ? rowsOf(S.draft) : S.sel ? [{ id: S.sel }] : [], show = (r) => { if (S.sel !== r.id) act.jump(r.id); if (r.live) S.live = r.live; };   // what is wrong is said on the card of its row
    for (const r of at) if (r.live && r.live !== S.live && lacks(S.draft, r.live)) { show(r); break; }
    const L = S.live, need = L && S.sel === L.id && lacks(setup() || {}, L); if (need) { if (need.faces) { if (S.picking?.key !== need.key) aim(L.id, need.key); } else S.focusField = need.key; S.problems = []; S.miss = { id: L.id, ...need }; emit(); return false; }   // said at the field it is about; nothing is saved by halves
    if (L?.isNew && L.kind === 'fixed') { const r = M.insert(L.from || saved(), 'fixed', { faces: facesOf(M.getItem(S.draft, L.id).region) }); if (r.existing) { S.draft = L.from; done(); S.sel = r.nodeId; act.say('Those faces are already held.'); return true; } }
    if (S.draft) { for (const r of at) { const bad = wrong(S.draft, r.id).map((x) => x.msg), small = act.areaWrong(S.draft, r.id); if (small) bad.push(small); if (bad.length) { show(r); return stay(bad); } } const id = at.at(-1)?.id; S.aim = null; if (!await save(S.draft, { id, stop: how === 'stop', said: id === 'analysis' && S.told?.find((t) => /load case/.test(t)) })) return false; if (id?.startsWith('ns/')) S.advanced = true; } if (S.live) done(); emit(); return true;
  },
  cancelDraft() { forget(); if (S.live?.isNew && S.live.from) { S.draft = S.live.from; S.problems = []; S.sel = null; done(); return emit(); } done(); const s = S.b?.setup_ui || S.b?.setup; S.draft = null; S.others = null; S.briefDraft = null; S.problems = []; if (S.sel && !M.getItem(s || {}, S.sel) && S.sel !== 'material/part' && /\//.test(S.sel)) S.sel = null; emit(); },
  removeRow(id) { if (S.live?.isNew && S.live.id === id) return act.cancelDraft(); const n = nameOf(id), r = M.remove(start(), id), more = (r.also || []).filter((x) => !x.startsWith('probe/')).map(nameOf); S.sel = null; S.draft = null; if (/^step\/\d+$/.test(id)) S.stepSel = null; return save(r.setup ?? r, { said: `Removed ${n}${more.length ? `, and what was on it: ${more.join(', ')}` : ''}.` }).then((ok) => { if (!ok && !S.draft) { S.sel = id; emit(); } return ok; }); },
  // A row gets another name. A load that comes back in other load cases is one load, so it is called the same in all of them
  async renameRow(id, text) {
    const s = S.draft ? base() : saved(), old = M.getItem(s, id), name = text.trim(); if (!old || name === (nameOf(id) || '')) return true; const like = id.match(/^step\/(\d+)\/load\/\d+$/), twins = like && old.name ? s.steps.flatMap((t, j) => (j === +like[1] ? [] : (t.loads || []).map((l, i) => (l.name === old.name && l.type === old.type ? `step/${j}/load/${i}` : null)))).filter(Boolean) : [];
    const no = (t) => { act.say(t); return false; }; if (!name && !/^(bc\/|load\/|step\/\d+\/load)/.test(id)) return no('It needs a name.');
    const peers = id.startsWith('bc/') ? s.bcs : id.startsWith('conn/') ? s.connections : /^(bolts|welds)\//.test(id) ? s[id.split('/')[0]] : /^(step\/\d+|combo\/\d+)$/.test(id) ? [...(s.steps || []), ...(s.combinations || [])] : []; if (name && (peers || []).some((x) => x.name === name && x.name !== old.name)) return no(`There is already one called ${name}.`);
    let next = s; for (const k of [id, ...twins]) next = M.setProp(next, k, 'name', name, S.b?.props?.bbox, ctx()); if (S.draft) { edit(next, S.sel); return true; } return save(next, { what: name ? `Renamed ${nameOf(id)} to ${name}` : `${nameOf(id)}: own name taken off` });
  },
  async copyRow(id) { const r = M.duplicate(start(), id); if (await save(r.setup)) { S.sel = r.nodeId; emit(); } },
  offRow(id) { const it = M.getItem(start(), id); return save(M.setSuppressed(base(), id, !it?.suppressed).setup, { what: `${nameOf(id)} turned ${it?.suppressed ? 'on' : 'off'}` }); },
  flipBolt(id) { const s = start(), c = M.getItem(s, id); M.swapEnds(c); save(s); },
  stillHolds(id) { return save(stillHolds(base(), id), { said: 'The value counts for the setup as it is now.' }); },
  addDef(id) { leave(); if (id === 'fdm') return edit(addLayers(base(), S.b?.print).setup, id); if (id === 'shell') { edit(act.addSheet().setup, id); if (!S.draft.shell.thickness_mm) S.focusField = 'shell.thickness_mm'; return emit(); } const s = M.addDef(base(), id).setup; if (id === 'convergence') s.convergence.tol_pct = 2; edit(s, id); },
  // what the two meshes are compared by, on the card "Mesh check": the saved probes, or the number this analysis is about. A probe alone is not compared
  compareMeshes() { if (!['shape', 'setup', 'loads'].includes(S.mode)) act.setMode('setup'); leave(); edit(M.withCompare(base()), 'convergence'); },
  addMating(name, shape) { const r = M.insert(start(), 'mating_part', { ...ctx(), mating: name, shape }); return save(r.setup, { said: `${pretty(name)} is in. Say how it is joined to the part.` }); },
  ownPoint(id) { S.vown[`${id}.at`] = true; const it = M.getItem(setup(), id), f = it && faceOf(facesOf(it.region), bodyOfRegion(it.region)); if (f && !it.at) edit(M.setProp(base(), id, 'at', (act.areaMiddle(it.region) || f.mid).map((x) => +x.toFixed(3)), S.b?.props?.bbox), id); else emit(); },
  midPoint(id) { const r = rowsOf(S.draft).find((x) => x.id === id)?.live; if (!r) return; r.mid = true; if (S.miss?.key === 'at') S.miss = null; if (S.live === r) S.focusField = lacks(S.draft, r)?.key; emit(); },
  sideless: () => items(S.draft).filter((x) => x.group === 'connections' && !x.off).flatMap((x) => { const it = M.getItem(S.draft, x.id), k = sidesOf(S.draft, x.id, it).find((y) => bare(S.draft, sideAt(S.draft, x.id, y))); return k ? [[x.id, k, sideWords(it, k)]] : []; }),   // a connection on the list with a side nobody has clicked yet
  pointless: () => rowsOf(S.draft).filter((r) => pointless(S.draft, r.live)).map((r) => r.id),
  addSel() { act.pickFaces('named_selection'); },
  setReq(v) { const { v: x, why } = typed(v), s = start(); if (why) return act.say(why); if (s.analysis === 'buckle') { if (!(x > 0)) return act.say('The needed buckling factor is a number above 0.'); (s.criteria ??= {}).buckle_required = x; return save(s); } if (!(x >= 1)) return act.say('The needed safety factor is a number of at least 1.'); if (!s.criteria?.stress_probe) { const P = s.probes ??= {}, all = Object.keys(P).find((k) => P[k].field === 'S' && P[k].comp === 'mises' && P[k].reduce === 'max' && P[k].region === 'ALL'); if (!all) P.vm_max = { region: 'ALL', field: 'S', comp: 'mises', reduce: 'max' }; s.criteria = { ...s.criteria, stress_probe: all || 'vm_max' }; } s.criteria.sf_required = x; return save(s); },
  async setMat(key) { const p = S.materials.find((m) => m.key === key) || recents(9).find((m) => m.key === key); if (!p) return; S.mats = false; S.matForm = null; const s0 = start(), was = s0.material, s = p.last ? { ...structuredClone(s0), material: structuredClone(p.last) } : M.setProp(s0, 'material', 'preset', key), told = [...M.fitMat(s, S.b?.brief?.sf_required, was ?? null), ...fitLayers(s, was, S.b?.print?.z_factor)]; const bare = (s.mating_parts || []).filter((m) => !m.step && !M.hasMaterial(m.material)); for (const m of bare) m.material = structuredClone(s.material); if (bare.length) told.unshift('The other solids of the file get it too.'); if (s.fatigue && !(s.fatigue.Sf_MPa > 0 && s.fatigue.Sut_MPa > 0)) { if (['make', 'results'].includes(S.mode)) act.setMode('setup'); edit(s, 'fatigue'); S.focusField = 'fatigue.Sf_MPa'; S.told = told; return emit(); }   // a setup without these numbers is not taken: they are typed now, and Apply saves them with the material
    const name = p.own ? p.name : p.family || p.name, rest = (s.mating_parts || []).filter((m) => m.material?.name && m.material.name !== s.material.name), ok = await save(s, { said: [rest.length ? `${bodyName('part')} is now ${name}.` : `Material is now ${name}.`, ...told].join(' ') });
    if (ok && rest.length) act.say([`${bodyName('part')} is now ${name}. ${rest.length === 1 ? `${bodyName(rest[0].name)} keeps its own material.` : 'The other parts keep their own.'}`, ...told].join(' '), { label: 'Use it for all parts', todo: 'matForAll' }); return ok; },
  matForAll() { const s = start(); for (const m of s.mating_parts || []) m.material = structuredClone(s.material); return save(s, { said: `All parts are now ${s.material.name}.` }); },
  async useSize(mm) { S.pop = null; if (await save(M.setProp(start(), 'mesh', 'mesh.size_mm', +mm, S.b?.props?.bbox, ctx()))) act.check(); },   // the element size an error asked for, and the check again
  setAnalysis(id) {   // which analysis the part's setup asks for. What the one before had stays kept, so the way back gives the same setup
    S.pop = null; if (id === 'thermalstress') id = 'thermal_stress'; let s = start(), told = []; const go = (to) => { const c = change(s, to, S.others || S.b?.setup_kept, { geo, need: S.b?.brief?.sf_required }); s = c.setup; told = c.told; S.others = c.all; };
    if (['make', 'results'].includes(S.mode) && (id === 'fatigue' || S.mode === 'make')) S.mode = 'loads';
    if (id === 'fatigue') { if (of(s) !== 'static') go('static'); if (!s.fatigue) {   // it swings between two load cases: with one there is, the other one is no load
        const one = s.steps?.length ? s.steps : [{ name: 'Load', loads: s.loads || [] }], sut = breaks(s.material); if (one.length < 2) { s.steps = [...one, { name: one[0].name === REST ? 'Rest' : REST, loads: [] }]; s.loads = []; S.stepSel = 0; }
        s.fatigue = { steps: s.steps.map((t) => t.name).slice(0, 2), sf_required: s.criteria?.sf_required ?? M.SF_DEFAULT, ...(sut > 0 ? { Sut_MPa: sut } : {}) }; S.focusField = 'fatigue.Sf_MPa';
      } S.anSel = 'fatigue'; edit(s, 'fatigue'); S.told = told; return emit(); }
    S.anSel = null; if (of(s) === id && !s.fatigue) { if (ASKS.has(id)) S.sel = 'analysis'; return emit(); } const had = (S.others || S.b?.setup_kept)?.own?.[id]; if (of(s) !== id) go(id);
    if (ASKS.has(id) && !had) { edit(s, 'analysis'); S.told = told; return emit(); }
    if (S.sel === 'analysis' || S.live) { S.sel = null; done(); } return save(s, { said: [`This is now ${analysisOf(s).name}.`, ...told].join(' ') });   // nothing on its card has to be typed, so it counts at the click
  },
  // fatigue between a load and none, or between a load and the same load the other way round
  swingBack(back) {
    let s = base(); const sw = swings(s), on = back === '1'; if (!sw) return; sw.other.loads = on ? (sw.one.loads || []).map(turned) : [];
    if ([REST, 'Rest', ROUND].includes(sw.other.name)) s = M.setProp(s, `step/${s.steps.indexOf(sw.other)}`, 'name', on ? ROUND : REST); edit(s, 'fatigue');
  },
  buildMesh() { act.check('mesh'); },
});
async function settle(only, what, joins, leave) {
  if (S.draft && !await act.applyDraft()) return; S.askedSolids = false; const r = await ask('/solids', { setup: base(), ...(only ? { only } : {}), ...(joins ? { joins } : {}), ...(leave?.length ? { leave } : {}) }); if (r.ok && await save(r.data.setup, { said: r.data.said, what })) { S.sel = null; arrows(); emit(); return true; }
}
// what the model knows of the faces a support sits on
export const geo = (region) => { const body = bodyOfRegion(region), f = facesOf(region), i = f.length ? faceOf(f, body) : null; return i && { axis: axisOfFace(f, body), mid: i.mid, flat: i.flat, name: items(setup()).find((x) => x.group === 'supports' && same(x.region, region))?.name }; };
// a face that is both held and loaded, or on both sides of a joint, is refused at the click. The engine has the last word when it is saved
function taken(p, hit) {
  if (['film', 'flux', 'heat', 'moved', 'named_selection', 'topo_keep', 'face_sizing', 'probe'].includes(p.kind) || p.on || !own(hit.body)) return ''; const off = act.notOnSheet?.(hit.face); if (off) return off; const it0 = p.id && M.getItem(base(), p.id), pair = { head: 'thread', thread: 'head', a: 'b', b: 'a' }[p.key];
  if (it0?.[pair] && (bodyOfRegion(it0[pair]) || mainBody()) === (hit.body === 'part' ? mainBody() : hit.body) && facesOf(it0[pair]).includes(hit.face)) return 'This face is already on the other side of the joint. Pick another one.';
  // the other rule only knows faces by number: a support written as a plane or a box is turned into the faces it sits on, one on a second part into none. Heat goes well with a support
  const s = structuredClone(base()), id = p.id; const seen = (x) => { if (!x || typeof x !== 'object') return; if (x.region && !Array.isArray(x)) x.region = { faces: ['film', 'heat_flux', 'heat_power'].includes(x.type) || !own(bodyOfRegion(x.region)) || areaOf(x.region) ? [] : facesOf(x.region) }; for (const [k, v] of Object.entries(x)) if (k !== 'region') seen(v); }; seen([s.bcs, s.loads, s.steps]);
  return M.pickConflict(s, id, p.side || p.key, [hit.face], () => 'This face', (f) => (faceOf([f], hit.body)?.flat && !act.holeNear?.(hit) ? false : null), p.side || p.key)?.replace('a Fixed Support', 'a fixed support') || '';
}
export const uses = (s, n) => JSON.stringify([s.bcs, s.loads, s.steps, s.connections, s.criteria, s.topology]).split(JSON.stringify(n)).length - 1;
const caseName = (id) => { const w = { step: 'load case', combo: 'combination' }[/^(step|combo)\/\d+$/.exec(id)?.[1]], n = w && M.getItem(setup(), id)?.name; return !w ? '' : !n ? `${w} ${+id.split('/')[1] + 1}` : n.toLowerCase().startsWith(w) ? w + n.slice(w.length) : `${w} ${n}`; };
const nameOf = (id) => items(setup()).find((x) => x.id === id)?.name || fastened(setup()).find((x) => x.id === id)?.name || caseName(id) || (id.startsWith('mesh/local/') ? 'a finer mesh' : id.split('/').slice(1).join('/')) || (id === 'fdm' ? 'the check of the print layers' : id === 'shell' ? 'the thin sheet' : LABEL[id]) || 'it';
S.vdir = {}; S.vown = {};
export const vecAt = (id, key) => { const it = M.getItem(setup() || {}, id); return (key === 'moment' ? it?.moment : it?.vector ?? it?.force) || [0, 0, 0]; };
export const dirOf = (id, key) => { const v = vecAt(id, key), l = Math.hypot(...v); return l ? v.map((x) => x / l) : S.vdir[`${id}.${key}`] || [0, 0, -1]; };
function setVec(id, key, v) { const s = base(), it = M.getItem(s, id), l = Math.hypot(...v); if (l) S.vdir[`${id}.${key}`] = v.map((x) => x / l); if (key === 'moment') it.moment = v; else it['vector' in it ? 'vector' : 'force'] = v; edit(s, id); }
const own = (body) => !body || body === 'part' || S.M?.bodies.length === 1 || numbered(body); export const spot = (f) => ({ body: f.body, t: S.M.bodies.find((b) => b.id === f.body).faceOf.indexOf(f.face) });   // spot: a face as if it had been clicked
// Where a click landed on a second part, as a region the engine can find again: a flat face lies in a plane, a round one on a cylinder
export function shapeAt(hit) {
  const b = S.M.bodies.find((x) => x.id === hit.body); return M.mateFaceOf({ vertices: b.pos, triangles: b.index, tri_body: new Uint8Array(b.index.length / 3).fill(1), tri_face: b.faceOf, bodies: ['PART', hit.body] }, hit.t);
}
// The two faces of different parts that touch over the largest area and are not joined yet, as two regions: flat ones in one plane that look at each other, or a round one in a hole of its size
function touching(kind) {
  const B = S.M?.bodies || [], near = 1e-4 * span(), used = items(setup()).filter((x) => x.group === 'connections').map((x) => [`${x.body || mainBody()}:${x.faces}`, `${x.body2 || mainBody()}:${x.faces2}`].sort().join('|')); let best = null;
  const of = B.map((b) => [...new Set(b.faceOf)].map((id) => ({ id, body: b.id, ...faceOf([id], b.id) })).filter((f) => f.box && (f.flat ? kind !== 'pin' : !f.dir))), cut = (f, g, i) => Math.min(f.box.hi[i], g.box.hi[i]) - Math.max(f.box.lo[i], g.box.lo[i]);
  of.forEach((F, i) => of.slice(i + 1).forEach((G) => F.forEach((f) => G.forEach((g) => {
    if (f.flat !== g.flat || used.includes([`${f.body}:${f.id}`, `${g.body}:${g.id}`].sort().join('|'))) return; let area;
    if (f.flat) { const d = f.dir, a = d.map(Math.abs), n = a.indexOf(Math.max(...a)); if (d.reduce((s, x, k) => s + x * g.dir[k], 0) > -0.9999 || Math.abs(d.reduce((s, x, k) => s + x * (g.mid[k] - f.mid[k]), 0)) > near) return; const [u, v] = [0, 1, 2].filter((k) => k !== n).map((k) => cut(f, g, k)); if (u <= near || v <= near) return; area = u * v / a[n]; }
    else { const n = 'xyz'.indexOf(axisOfFace([f.id], f.body)); if (n !== 'xyz'.indexOf(axisOfFace([g.id], g.body))) return; const size = (q, k) => q.box.hi[k] - q.box.lo[k], C = [0, 1, 2].filter((k) => k !== n); if (cut(f, g, n) <= near || C.some((k) => Math.abs(size(f, k) - size(g, k)) > 0.02 * size(f, k) || Math.abs(f.box.lo[k] + f.box.hi[k] - g.box.lo[k] - g.box.hi[k]) > 0.02 * size(f, k))) return; area = cut(f, g, n) * size(f, C[0]) * Math.PI; }
    if (area > (best?.area || 0)) best = { area, f, g };
  }))));
  if (!best) return null; const R = [best.f, best.g].map((q) => (own(q.body) ? region({ faces: [q.id], body: q.body }) : shapeAt(spot({ body: q.body, face: q.id })).region)); return R.every(Boolean) ? R : null;
}
export { save, edit };
