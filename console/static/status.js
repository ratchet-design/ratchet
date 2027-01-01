import { sig4 } from './numfmt.js';
import { probePhrase, singRegion } from './fea-model.js';
import { bodyTitle } from './names.js';
// Small helpers every page script shares: one copy, imported where needed.
export const $ = (id) => document.getElementById(id);
export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const sent = (s) => { s = String(s ?? '').replace(/_/g, ' ').trim(); return s.charAt(0).toUpperCase() + s.slice(1); };
export const CHANGE_WORD = 'Changes requested';
// One rule for the part page and the report: stored results belong to an earlier geometry revision while the loop has not
// finished the Analysis step of this one (a done analysis, or one that failed on the SF verdict, owns them).
const LOOP = ['brief', 'concepts', 'cad', 'cad_review', 'setup', 'analysis', 'optimize', 'report', 'done'];
// results of an earlier geometry revision. geomNewer: the server's bundle.geom_newer (the uploaded STEP or the CAD script is newer than the results; a frame never is).
// At the setup and analysis gates a known geomNewer decides (a frame solved once, then set_status(analysis), is current);
// unknown, or at an earlier gate (the agent is reworking the CAD), the gate rule stands.
export const revStale = (st, r, geomNewer) => {
  if (!r || !st?.gate) return false;
  const g = LOOP.indexOf(st.gate);
  if (g > LOOP.indexOf('analysis')) return false;
  if (typeof geomNewer === 'boolean' && g >= LOOP.indexOf('setup')) return geomNewer;
  if (geomNewer === false && st.results_current) return false;   // solved after the status was last set, on this geometry
  return !(st.gate === 'analysis' && (st.state === 'done' || (st.state === 'failed' && r.pass === false)));
};
// engine keys in plain words, for the report's tables and sentences too
// node ids are dropped: "at node 27983" / "(node 5)" mean nothing to the user
// vmLabel: what vm_max is called. It is the verdict stress only when no region is excluded from the safety factor; with criteria.exclude the SF uses the peak outside those regions, so vm_max is just the peak over the part
// Two rules for the part header pill and the report's status line (report.js headerStatus).
// A finished result names no loop step when none was ever recorded: "Done", not the default "Done · Brief".
export const namesStep = (stShort, b) => b.status?.gate !== 'done' && !(stShort === 'done' && !b.status?.gate && !!b.results);
// A result on a mesh that has not converged is no verdict, unless the engine found the part safe, or too weak, by a wide margin (margin.py, results.wide_margin). The one rule for every
// surface; console/server.py unproven(R) is the same. unsettled: the sentence that marks the number of such a pass or fail, '' for any other result.
// Forces that do not balance (results.balance, contract.py balance) are no verdict either; an older result without that record keeps its own.
export const unproven = (r) => !!(meshOpen(r) || unbalanced(r));
const meshOpen = (r) => r?.converged === false && typeof r.wide_margin?.pass !== 'boolean';
export const unbalanced = (r) => (r?.balance?.pass === false ? String(r.balance.words || 'Loads and support forces do not balance.') : '');
// one number that is neither pass nor fail while the others keep their verdict: a plastic strain so close under its limit, a frequency to stay away from above the highest one found, friction close to what it can hold, a buckling factor a turning pressure could take below its limit, a strength that is not known at the temperature of the part, a peak between two result times, a bolt that is not seated, or a body that nothing judges (contract.py near_limit, near_stop, OPEN_IN, OPEN_WHY)
const OPEN_IN = { strain: 'plastic', modes: 'keep_away', friction: 'friction', pressure: 'buckling', heat: 'hot_strength', times: 'between', seat: 'unseated', bare: 'no_strength' }, OPEN_WHY = { strain: 'plastic strain too close to its limit', modes: 'more frequencies are needed', friction: 'friction close to its limit', pressure: 'the pressure may lower the factor', heat: 'strength in the heat not known', times: 'the peak lies between two result times', seat: 'a bolt is not seated', bare: 'a body is not judged' };
const nearStop = (r) => Object.keys(OPEN_IN).find((k) => r?.[OPEN_IN[k]]?.pass === null && r[OPEN_IN[k]].words) || '', nearLimit = (r) => String(r?.[OPEN_IN[nearStop(r)]]?.words || '');
const sig3 = (v) => String(+Number(v).toPrecision(3));
// one short line for every frequency that is too near to one to stay away from (contract.py too_near)
export const tooNear = (r) => (r?.keep_away?.rows || []).filter((x) => x.pass === false).map((x) => `natural frequency ${sig3(x.nearest_Hz)} Hz is ${sig3(x.off_pct)} % from ${sig3(x.hz)} Hz, ${sig3(x.pct)} % needed`);
export const sideNote = (r, said = '') => ['friction', 'hot_strength', 'between', 'edge_open'].map((k) => String(r?.[k]?.words || '')).filter((w) => !said.includes(w)).join(' ');   // said with every verdict, once (contract.py side_notes)
// a number that passes by itself but is one of those that make the result Not proven: "sf", "temperature", a probe, "body PART" (contract.py left_open)
export const leftOpen = (r, what) => ['friction', 'hot_strength', 'between', 'unseated'].some((k) => r?.[k]?.pass === null && (r[k].of || []).includes(what));
export const openWords = (r) => unbalanced(r) || (unproven(r) ? '' : nearLimit(r));   // the sentence when it is not the mesh
export const openWhy = (r) => [meshOpen(r) && 'mesh not converged', unbalanced(r) && 'forces do not balance'].filter(Boolean).join(', ') || (OPEN_WHY[nearStop(r)] || '');   // contract.py open_why
// 'pass', 'fail' or 'not proven' for one judged number, null when nothing judges it: a number of a mesh that has not settled is neither, except a safety factor below 1 (contract.verdict)
export const verdictOn = (ok, r, sf) => (ok == null ? null : !ok && sf != null && sf < 1 ? 'fail' : unproven(r) ? 'not proven' : ok ? 'pass' : 'fail');
export const unsettled = (r) => (r?.converged === false && !unproven(r) ? String(r.wide_margin.words || `The highest stress has not settled, but the part is ${r.wide_margin.pass ? 'safe' : 'too weak'} by a wide margin.`) : '');
// plausibility codes that never fail a result (contract.py WARN_ONLY)
export const WARN_ONLY = ['temperature_range', 'time_step', 'mode_local', 'free_body', 'contact_open', 'buckle_reversed', 'mesh_inverted', 'few_modes', 'load_held', 'bond_gap', 'friction_soft'];
// Every body besides the main part that is under the factor it needs: [{ name, sf, required }]. A body with criteria of its own is judged by the engine; one without is held against the
// needed factor of the setup, because an assembly is as strong as its weakest body (contract.py low_bodies)
export const lowBodies = (r) => Object.entries(r?.parts || {}).filter(([n, p]) => p && !(n === 'PART' && r.sf) && !p.plastic && (p.pass === false || (p.required == null && Number.isFinite(p.sf) && p.sf < r.sf?.required))).map(([name, p]) => ({ name, sf: p.sf ?? null, required: p.required ?? r.sf?.required ?? null }));
// The one safety factor of a result: that of the body nearest to the factor it needs, null without one. { value, required }, with of (its name in the setup) and where (" in Upright 2") when it is
// not the main part's (contract.py lowest)
export function lowestSf(r) {
  if (!Number.isFinite(r?.sf?.value)) return null;
  let low = { value: r.sf.value, required: r.sf.required, where: '' }; const rate = (x) => x.value / (x.required || r.sf.required || 1);
  for (const [of, p] of Object.entries(r.parts || {})) { const x = { value: p?.sf, required: p?.required || r.sf.required, of, where: ` in ${bodyTitle(of, p)}` }; if (of !== 'PART' && Number.isFinite(x.value) && rate(x) < rate(low)) low = x; }
  return low;
}
// Every factor a result is judged by, the one closest to what it needs first: [{ kind, name, sf, need }]. kind: part (with of when it is another body's), bolts, welds, seats and grips (of these two
// only the lowest), fatigue, fdm (print layers), buckling; id: the joint's name in the result. One without a needed factor comes last, one that is not judged is left out. The start page, the chip,
// the report and the AI answers name the first one (contract.py limits_of)
export function limitsOf(r) {
  const L = [], num = Number.isFinite, pos = (v) => (num(v) && v > 0 ? v : null), rate = (x) => (x.need ? x.sf / x.need : Infinity), add = (kind, name, sf, need, more) => { if (num(sf)) L.push({ kind, name, sf, need: pos(need), ...more }); };
  const low = lowestSf(r) || lowestSf({ ...r, sf: { ...r?.sf, value: r?.parts?.PART?.sf } }) || Object.entries(r?.parts || {}).filter(([, p]) => num(p?.sf)).map(([of, p]) => ({ value: p.sf, required: p.required || r?.sf?.required, of, where: ` in ${bodyTitle(of, p)}` })).sort((a, b) => a.value / (a.required || 1) - b.value / (b.required || 1))[0];
  if (low) add('part', `Safety factor${low.where}`, low.value, low.required, low.of ? { of: low.of } : {}); else add('part', 'Safety factor', r?.levels?.fine?.judged?.sf, r?.sf?.required);   // a shaken part without a needed factor
  for (const kind of ['bolts', 'welds', 'seats', 'grips']) {
    const J = (r?.joints?.[kind] || []).filter((x) => num(x.sf) && x.pass !== null).sort(['seats', 'grips'].includes(kind) ? (a, b) => a.sf / (pos(a.required) || 0) - b.sf / (pos(b.required) || 0) : () => 0), up = (t) => t[0]?.toUpperCase() + t.slice(1);
    for (const x of ['seats', 'grips'].includes(kind) ? J.slice(0, 1) : J) add(kind, kind === 'seats' ? `${up(String(x.end || ' '))} of ${bodyTitle(x.bolt)}` : kind === 'grips' ? (x.contacts || [x.name]).map((c) => bodyTitle(c)).join(' and ') : up(String(x.name || ' ')), x.sf, x.required, { id: x.name });
  }
  add('fatigue', 'Fatigue', r?.fatigue?.n_min, r?.fatigue?.required); add('fdm', 'Print layers', r?.fdm?.n_min, r?.fdm?.required);
  const b = r?.buckling || {}, f = [b.global?.value, b.member?.value].filter(num); if (['frame', 'buckle'].includes(r?.analysis)) add('buckling', 'Buckling', f.length ? Math.min(...f) : r.levels?.fine?.buckle?.factor, b.required);
  return L.sort((x, y) => { const p = rate(x), q = rate(y); return p === q ? 0 : p - q; });
}
// What fails in a result and in the manufacturing check (dfm.json), as ids; [] when nothing fails. A fail stays a fail whatever the mesh, but on a mesh that has not settled a number read
// from the stress is no fail yet: only what does not rest on it counts there, and a safety factor below 1 (every: all of them count). The one rule of the chip, the headline, the list of parts and the report;
// contract.py fails(R, dfm) is the same rule for the server, the report and the AI tools, and says what each id means.
export function fails(r, dfm = null, every = false) {
  const open = unproven(r), no = (x) => x?.pass === false, fa = r?.fatigue, bodies = lowBodies(r), weak = (v) => Number.isFinite(v) && v < 1;
  const hit = {
    sf: no(r?.sf), fdm: no(r?.fdm), fatigue: no(fa) || (Number.isFinite(fa?.n_min) && Number.isFinite(fa?.required) && fa.n_min < fa.required), joints: ['bolts', 'welds', 'seats', 'grips'].some((k) => (r?.joints?.[k] || []).some(no)),
    bodies: bodies.length > 0, buckling: no(r?.buckling), away: no(r?.keep_away), temperature: no(r?.temperature), plastic: no(r?.plastic), checks: (r?.checks || []).some(no),
    flags: (r?.levels?.fine?.plausibility || []).some((f) => !WARN_ONLY.includes(f?.code) && (every || !open || f?.code !== 'buckle')), make: no(dfm),   // "buckle" is a number too: the load factor is under 1
  };
  const sure = ['joints', 'flags', 'make', weak(r?.sf?.value) && 'sf', bodies.some((b) => weak(b.sf)) && 'bodies'], ids = Object.keys(hit).filter((k) => hit[k] && (every || !open || sure.includes(k)));
  return ids.length ? ids : r?.pass === false && !open && !nearLimit(r) ? ['other'] : [];
}
// The mesh has not settled and nothing fails: neither Pass nor Fail (contract.py not_proven)
export const isNotProven = (r, dfm = null) => !!openWhy(r) && !fails(r, dfm).length;
// The plain name of a manufacturing process, and what a failed manufacturing check says: "breaks 2 make rules for turning", '' when it did not fail (console/server.py dfm_why)
export const PROCESS = { cnc_3axis: '3-axis milling', cnc_5axis: '5-axis milling', turning: 'Turning', mill_turn: 'Mill-turn', sheet_metal: 'Sheet metal', sheet: 'Sheet metal', profile_2d: 'Flat cutting', fdm: '3D print (FDM)', sla: '3D print (resin)', am_fdm: '3D print (FDM)', am_sla: '3D print (resin)', am_sls: '3D print (nylon powder)', am_metal: '3D print (metal)' };
const processWord = (p) => (PROCESS[p] || String(p).replace(/_/g, ' ')).replace(/^[A-Z](?=[a-z])/, (c) => c.toLowerCase());
export const makeRules = (dfm) => { const n = (dfm?.violations || []).length; return `${n || 'a'} make ${n > 1 ? 'rules' : 'rule'}${dfm?.process ? ` for ${processWord(dfm.process)}` : ''}`; };
export const dfmWhy = (dfm) => (dfm?.pass === false ? `breaks ${makeRules(dfm)}` : '');
// A finished, current result on an unconverged mesh reads "Solved, not proven" whatever step the part was left at.
// the one first line of an unconverged result, on every surface (part tile, chip, Results, report); its number stays, shown greyed as an estimate
const NOT_PROVEN = 'Not proven yet: refine the mesh';
// First line of a solved result that is not proven. stop = results.mesh_passes.stop: why the engine's own refinement ended
// (pass_cap, node_limit, singular, stalled; time_limit, no_mesh, no_solve when a finer pass gave no result), or null when it did not refine. The engine's stop_reason goes on the next line.
export const NOT_PROVEN_BY = { node_limit: 'Not proven yet: node limit reached', singular: 'Not proven yet: the peak keeps growing as the mesh gets finer', stalled: 'Not proven yet: result still changing', edge_width: 'Not proven yet: the result depends on how much is left out at the contact edge', edge_pressure: 'Not proven yet: the pressure at the contact edge is too close to the limit', edge_open: 'Not proven yet: the highest stress sits on a sharp contact edge', balance: 'Not proven yet: the forces do not balance', strain: 'Not proven yet: the plastic strain is too close to its limit', modes: 'Not proven yet: more frequencies are needed', friction: 'Not proven yet: the friction is close to its limit', pressure: 'Not proven yet: the pressure may lower the factor by up to a quarter', heat: 'Not proven yet: the strength in the heat is not known', times: 'Not proven yet: the peak lies between two result times', seat: 'Not proven yet: a bolt is not seated', bare: 'Not proven yet: a body is not judged', time_limit: 'Not proven yet: time limit reached',
  no_mesh: 'Not proven yet: the finer mesh could not be made', no_solve: 'Not proven yet: the finer mesh could not be solved' };
export const notProven = (stop) => NOT_PROVEN_BY[stop] || NOT_PROVEN;
// the highest stress sits on a rounding or a hole and still rises there: the number is too good, and which elements settle it (engine.py round_need)
const roundWords = (r) => { const n = r?.converged === false && !unbalanced(r) && r.mesh_passes?.rounding; return n ? ` Still rising at the ${sig4(n.radius_mm, 3)} mm radius: real stress is probably higher. Use ${sig4(n.size_mm, 3)} mm elements on Face ${n.face}.` : ''; };
// The compared value the mesh check stands on: { key, pct, name }, null when none was compared. While one of them has not settled it is the one that moved most, otherwise the stress of the safety factor.
export function moved(r, setup) {
  const c = r?.change_pct || {}, by = Object.keys(c).filter((k) => Number.isFinite(c[k])).sort((a, b) => Math.abs(c[b]) - Math.abs(c[a])), open = r?.converged === false && Math.abs(c[by[0]]) >= (setup?.convergence?.tol_pct ?? 2);
  const key = (open ? null : ['verdict', r?.sf?.probe].find((k) => Number.isFinite(c[k]))) ?? by[0]; return key == null ? null : { key, pct: Math.abs(c[key]), name: movedName(key, r, setup) };
}
function movedName(k, r, setup) {
  const p = setup?.probes?.[k], m = /^b?f(\d+)$/.exec(k);
  if (k === 'verdict' || k === r?.sf?.probe) return 'highest stress';
  if (k === 'plastic_strain' || k === 'ep_max' || p?.field === 'PE') return 'largest lasting strain';
  if (k === 'lowest_bf' || m) return m && k[0] === 'f' ? `natural frequency ${m[1]}` : `buckling factor${m ? ` ${m[1]}` : ''}`;
  const t = probePhrase(p); return t ? nameRegions(t, setup).replace(/^max absolute|^max/, 'highest').replace(/^min/, 'lowest') : p?.field === 'T' ? `${{ max: 'highest ', min: 'lowest ' }[p.reduce] || ''}temperature` : `value “${plainToken(k)}”`;
}
// "highest stress had not settled when the check ended (14.4 % between the two meshes)"
// the contacts whose elements are too large to see the pressure there: that is why the check is open, whatever else still moves (engine.py open_contacts). '' when there are none
export const openContacts = (r) => { const L = r?.mesh_passes?.open_contacts || []; return L.length ? `where ${L.map((n) => `'${n}'`).join(' and ')} touch${L.length === 1 ? 'es' : ''}` : ''; };
export const notSettled = (r, setup) => { if (unbalanced(r)) return 'forces do not balance'; if (openContacts(r)) return `elements are too large ${openContacts(r)}`; const m = moved(r, setup); return m ? `${m.name} had not settled when the check ended (${sig4(m.pct, 3)} % between the two meshes)` : 'result had not settled when the check ended'; };
// ---- one place for the words around a result (R19c) ----
// The one name of a selection (a key of setup.regions) for a person: its faces ("Face 1", "Faces 1, 2 and 3") or the box it covers
// ("the region x 2 to 20 mm"). A key the setup does not define (ALL, an inline region text) is returned as it is. Never the raw key.
export function regionName(key, setup, faceName = (id) => `Face ${id}`) {
  const r = typeof key === 'string' ? setup?.regions?.[key] : null;
  if (!r || typeof r !== 'object') return key;
  const ids = (Array.isArray(r.faces) ? r.faces : []).map((f) => faceName(f).replace(/^Face (\d+).*$/, '$1'));
  if (ids.length) return `${ids.length === 1 ? 'Face' : 'Faces'} ${ids.length > 1 ? `${ids.slice(0, -1).join(', ')} and ${ids[ids.length - 1]}` : ids[0]}`;
  const b = r.box && typeof r.box === 'object' ? Object.entries(r.box).filter(([a, v]) => 'xyz'.includes(a) && Array.isArray(v) && v.length === 2) : [];
  if (b.length) return `the region ${b.map(([a, v]) => `${a} ${sig4(v[0])} to ${sig4(v[1])} mm`).join(' and ')}`;
  return 'a marked region';
}
// every key of setup.regions that a sentence names reads as regionName (the engine's report text and the part page share this)
export function nameRegions(text, setup) {
  const keys = Object.keys(setup?.regions || {}).filter((k) => /^[A-Za-z0-9_]{2,}$/.test(k)).sort((a, b) => b.length - a.length);
  if (!keys.length) return text;
  return String(text).replace(new RegExp(`(?<![\\w.])(${keys.join('|')})(?![\\w])`, 'g'), (m, k) => regionName(k, setup));
}
// A formula as readable maths: "FL^3/3EI" -> "F L³ / (3 E I)", "P L^3/(3EI)" -> "P L³ / (3 E I)". Text with no such term is returned unchanged.
const SUP = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
export function mathText(s) {
  const sp = (w) => (/^\d*[A-Z]{2,4}$/.test(w) ? w.replace(/(?<=[A-Z\d])(?=[A-Z])/g, ' ') : w);
  return String(s ?? '').replace(/([A-Za-z0-9]+)\^(\d+)/g, (m, b, e) => `${sp(b)}${[...e].map((d) => SUP[d]).join('')}`)
    .replace(/ ?\/ ?\(?(\d*[A-Z]{2,4})\)?(?![\w(]| [A-Z]?\d)/g, (m, w) => ` / (${sp(w)})`);
}
// Setup data keeps shouting identifiers (BOSSES, PIVOT_ZONE): shown to a person as words, "Bosses", "Pivot zone". Mixed-case text is left as it is.
export const plainToken = (t) => (typeof t === 'string' && /^[A-Z][A-Z0-9_]*$/.test(t) && /[A-Z]{2}/.test(t) ? t.toLowerCase().replace(/_+/g, ' ').replace(/^./, (c) => c.toUpperCase()) : t);
// The one way to join sentences (R20e): each part is trimmed, ends in a full stop (or ! ? : keeps its own mark) and is followed by one space, so two sentences never run together.
export const joinSentences = (parts) => parts.filter((p) => p != null && String(p).trim()).map((p) => { const t = String(p).trim(); return /[.!?]$/.test(t) ? t : `${t}.`; }).join(' ');
// What picks the first line of a result that is no verdict: 'balance', 'strain', else results.mesh_passes.stop, null when the engine did not refine (console/server.py stop_of)
export const stopOf = (r) => (unbalanced(r) ? 'balance' : openWords(r) ? nearStop(r) : r?.mesh_passes?.stop ?? null);
// One line under the first line of an unproven result: how far the engine's own refinement got ("Refined by the engine: 2 of 3 passes, element size 4 mm, then 2.67 mm."). '' when it did not refine.
export function meshPassLine(r) {
  const m = r?.mesh_passes, ps = Array.isArray(m?.passes) ? m.passes : [];
  if (!m || !(m.run >= 1)) return '';
  const sz = ps.map((p) => [Number(p?.local_mm) || Number(p?.fine_mm), p?.local_mm]).filter(([x]) => x > 0).map(([x, here]) => `${+x.toPrecision(3)} mm${here ? ' where the stress is highest' : ''}`);
  const set = Number(m.start_size_mm);
  const own = set > 0 && Number(ps[0]?.fine_mm) < set ? ` These are the finer mesh of each pass, smaller than your Element size of ${+set.toPrecision(3)} mm.` : '';
  return `Refined by the engine: ${m.run}${m.max ? ` of ${m.max}` : ''} ${m.run === 1 ? 'pass' : 'passes'}${sz.length ? `, element size ${sz.join(', then ')}` : ''}.${own}`;
}
// the engine's own words for why refining ended, unchanged ('' when proven or not given)
export const stopReasonOf = (r) => (r?.mesh_passes?.proven || unsettled(r) || openWords(r) ? '' : String(r?.mesh_passes?.stop_reason || ''));
// Q3: the governing peak sits in a connection's own region (a singular point: refining makes it grow). null when it does not, when the region is already excluded, or when nothing is at stake.
// The kind comes from the connection's own type; region = what criteria.exclude takes (a name, or the inline region as JSON).
export function singularAt(r, setup) {
  const sf = r?.sf, at = sf?.at, con = at?.connection, reg = singRegion(at);
  if (!con || !reg || at.rounded || !(sf.pass === false || unproven(r))) return null;
  const key = (x) => (typeof x === 'string' ? x : JSON.stringify(x));
  if ([...(setup?.criteria?.exclude || []), ...(sf.exclude || [])].some((x) => key(x) === reg)) return null;
  const c = (setup?.connections || []).find((x) => x?.name === con), t = c?.type;
  const kind = t === 'bolt' ? (c.thread != null && key(c.thread) === reg ? 'bolt thread' : 'bolt head') : t === 'bonded' ? 'bonded joint' : t || 'connection';
  return { name: con, kind, region: reg, raw: at.connection_region, label: `singular point at ${kind} ${con}` };
}
// The zone that holds the governing peak and that the one "Exclude this zone and re-evaluate" button leaves out of the check:
// a connection's region (singularAt) or, failing that, the support region the peak sits on (the engine marks it in sf.at.support).
// raw = what criteria.exclude takes. null when the result names no zone, the zone is already excluded, or nothing is at stake.
export function peakZone(r, setup) {
  const s = singularAt(r, setup); if (s) return s;
  const sf = r?.sf, sup = sf?.at?.support;
  if (typeof sup !== 'string' || !sup || !(sf.pass === false || unproven(r))) return null;
  if ([...(setup?.criteria?.exclude || []), ...(sf.exclude || [])].includes(sup)) return null;
  return { name: sup, kind: 'support', region: sup, raw: sup, label: `peak at support ${sup}` };
}
export const resultUnproven = (stShort, agentWorking, b) => stShort === 'done' && !agentWorking && !b.consistency && isNotProven(b.results, b.dfm) && !revStale(b.status, b.results, b.geom_newer);
export const engineWords = (s, vmLabel) => String(s).replace(/(Layer strength \([^)]*\)): n_min\b/g, '$1: layer safety factor').replace(/\bfdm layer n_min\b/g, 'layer safety factor').replace(/\b\d{4,}(?= (?:nodes|elements|triangles|boundary triangles|faces)\b)/g, (n) => (+n).toLocaleString('en-US')).replace(/\s*\(node \d+\)|,? at node \d+/g, '').replace(/\b(vm_max|n_min|umax|tip_uz|\w+_vm)\b/g, (k) => (k === 'vm_max' && vmLabel ? vmLabel : key(k))).replace(/\bC3D10\b/g, '10-node tetrahedra').replace(/\bccx\b/g, 'solver').replace(/\bAnalysis \(engine\)/g, 'Analysis');
function key(k) {
  return k === 'vm_max' ? 'verdict stress' : k === 'tip_uz' ? 'tip deflection' : k === 'umax' ? 'max displacement' : k === 'n_min' ? 'fatigue safety factor' : `von Mises at ${k.slice(0, -3).replace(/_/g, ' ')}`;
}
