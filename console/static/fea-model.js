// Pure model for the Mechanical-style part page: setup.json <-> Outline tree + Details rows.
// Canonical units (mm, N, MPa, N*mm, tonne/mm3). Every change returns a NEW setup (structuredClone).
// Setup keys the model does not know (optimize, checks, topology, ...) pass through untouched.
// UI-only key: a force-like item may carry `defineBy:'vector'`; run toEngine() before sending to the engine.

const clone = (x) => structuredClone(x);
const isObj = (x) => x && typeof x === 'object' && !Array.isArray(x);
const sig2 = (x) => Number(Number(x).toPrecision(2));
const num = (x) => typeof x === 'number' && Number.isFinite(x);
const cnt = (n) => (num(n) ? n.toLocaleString('en-US') : String(n)); // node and element counts with thousands separators, as the feed and report
const uniq = (base, names) => { let n = 1; while (names.includes(`${base} ${n}`)) n++; return `${base} ${n}`; };
// an unknown region name says how to make one and lists the Named Selections there are
import { digits } from './numfmt.js';
import { notProven as notProvenLine, unproven, unsettled, fails, lowBodies, lowestSf, isNotProven, dfmWhy, makeRules, WARN_ONLY, notSettled, openContacts, unbalanced, openWords, sideNote, openWhy, stopOf, tooNear, peakZone, regionName, joinSentences } from './status.js';   // the one first line of an unproven result (status.js); status.js imports probePhrase back: used only inside functions, so the cycle is safe
import { AI_NAME, AI_NAME_CAP, bodyTitle, pretty } from './names.js';
export const unknownRegion = (x, regs) => { const have = Object.keys(regs || {}); return `Unknown region "${x}": make it first under Model > Named Selections (right-click > Named Selection)${have.length ? `; existing: ${have.join(', ')}` : '; this setup has none yet'}`; };
const renameKey = (o, a, b) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k === a ? b : k, v]));
const toList = (v) => (typeof v === 'string' ? v.split(',').map((x) => x.trim()).filter(Boolean) : v);

// One frame rule for every page: a tube frame or truss (MCP solve_frame) has no STEP file, faces or mesh.
// Its model is the setup's nodes and members, so it never asks for an upload and never reads "no 3D model".
// a frame result (beam elements, no mesh) names its SF "Yield SF" on every surface (header, Results, report; the MCP says
// "lowest yield safety factor"); a solid result keeps its own name (solid: 'FEA SF' in the header, 'Static SF' in Results and the report)
export const sfName = (r, solid) => (r?.analysis === 'frame' ? 'Yield SF' : solid);
export const isFrame = (b) => !!b && (b.frame === true || b.setup?.analysis === 'frame' || b.results?.analysis === 'frame' || b.brief?.objective === 'frame analysis');
export const hasModel = (b) => !!b && !!(b.props || b.faces?.length || isFrame(b));
// THE test of "this part has a 3D model" (every page and message asks this one): the bundle says so, or the viewer has face ids on screen
export const has3D = (b, viewerFaces = 0) => viewerFaces > 0 || hasModel(b);
const ctxHas3D = (ctx) => ctx.hasModel ?? (ctx.facesCount === undefined || has3D({ props: ctx.props }, ctx.facesCount));   // a tree context names the answer or gives the parts of it
// a frame's margins: yield SF and the lower of the two buckling factors; the governing one is the lowest
export function frameMargins(r) {
  if (r?.analysis !== 'frame') return null;
  const b = r.buckling || {}, bk = [b.global?.value, b.member?.value].filter(num), buck = bk.length ? Math.min(...bk) : null, sf = num(r.sf?.value) ? r.sf.value : null;
  const all = [sf, buck].filter(num);
  return { sf, buck, buckReq: b.required ?? null, buckPass: b.pass ?? null, gov: all.length ? Math.min(...all) : null, by: buck != null && (sf == null || buck < sf) ? 'buckling' : 'yield' };
}

// a frame's governing member: the member the yield SF sits in and its von Mises stress at that step (the card names the member, not a verdict probe)
export function frameSfMember(r) {
  if (r?.analysis !== 'frame' || !r.sf?.member) return null;
  const vm = (r.members || []).find((m) => m.name === r.sf.member)?.steps?.[r.sf.step]?.vm_MPa;
  return { member: String(r.sf.member), mpa: num(vm) ? vm : null };
}

// ALL and every region without a body mean the Part only once the setup has mating parts
const hasMating = (s) => Array.isArray(s?.mating_parts) && s.mating_parts.length > 0;

// the vm_max probe's name when criteria.exclude leaves regions out of the SF: the region the probe is on, and "all regions" only when that region is ALL
export function vmPeakName(setup) {
  const reg = setup?.probes?.vm_max?.region;
  if (typeof reg !== 'string' || !reg) return 'Peak von Mises (probe region not in setup)';
  return `Peak von Mises (${reg.toUpperCase() === 'ALL' ? (hasMating(setup) ? 'part only' : 'all regions') : regionName(reg, setup)})`;   // ALL is the Part only (CONTRACT.md: a region without body means the Part)
}

// One sentence per outline-item state: the outline note and the Details panel both read it, so they never differ ("load case", never "step")
export const STATE_TEXT = {
  emptyCase: (name) => `"${name}" has no load: add one or delete the load case`,
  noFace: (what) => `${what}: pick its face`,
  // a load or support made from the brief's text: size and direction are known, only the face is missing
  briefNoFace: (what, from) => `${what}: ${from}, pick its face`,
};

// A load direction ('-Z', '+X') as the X, Y, Z components the part page's Force card asks for: the form and the page say the same thing
export const dirComponents = (dir) => { const m = /^([+-])([XYZ])$/.exec(String(dir || '').replace('−', '-')); return m ? ['X', 'Y', 'Z'].map((a) => `${a} ${a === m[2] ? (m[1] === '-' ? '−F' : 'F') : 0}`).join(', ') : ''; };

// One name per action, used by buttons, messages and tooltips (a message never says "Solve" when the button says "Full check")
export const ACTIONS = { full: 'Full check', quick: 'Quick look', mesh: 'Build mesh', addCase: 'Add load case', addLoad: 'Add another load (same load case)', copy: 'Copy details' };
export const READY_WORD = `No AI connected: set up the part and press ${ACTIONS.full} here`;
// What a part without a connected AI can do now, as one sentence: without a 3D model the one next step is to add a model.
export const readyWord = (b) => (!has3D(b) ? 'No AI connected: add a 3D model first: upload a STEP file or make a block by size in the 3D view'
  : b?.results ? `No AI connected: the last result stands, ${ACTIONS.full} runs it again here` : READY_WORD);
// a result that no job and no step tells of (solved outside this page): the run is over, so the part is done and not "new"
export const solvedBare = (b) => !!b?.results && !b.solve?.state && [undefined, null, '', 'new'].includes(b.status?.state);

// a name is shown once in a title: 'Fixed Support "Fixed Support"' reads 'Fixed Support', 'Fixed Support "Fixed Support 1"' reads 'Fixed Support 1'
export const titled = (base, name, ...also) => (!name ? base : [base, ...also].some((b) => String(name).toLowerCase().includes(String(b).toLowerCase())) ? String(name) : `${base} "${name}"`);

// Raw numbers in report text: 4 significant figures at most, whole numbers from 1000 up, 1 decimal from 100; a tiny value reads in scientific notation (7.85e-9, not 0.000000007850)
export const tidy = (s) => s.replace(/-?\d+\.\d+(?:e[-+]?\d+)?%?|-?\d+e[-+]?\d+%?/gi, (t) => {
  const x = parseFloat(t);
  if (x !== 0 && Math.abs(x) < 1e-4 && !t.endsWith('%')) return (+x.toPrecision(4)).toExponential();
  const dt = /e/i.test(t) ? Infinity : (t.replace('%', '').split('.')[1] || '').length;
  // 4 significant figures at most, never padded past the digits written: "0.1" stays 0.1, not 0.1000
  const d = Math.min(dt, x === 0 || t.endsWith('%') ? 2 : Math.max(0, 3 - Math.floor(Math.log10(Math.abs(x)))));
  // a written decimal ending in 5 rounds up (16.715 reads 16.72, as the part page rounds the raw 16.7154); binary 16.715 is 16.71499.., so nudge by a few ulps first
  const xu = x * (1 + 4 * Number.EPSILON), n = Math.abs(x) >= 1000 ? Math.round(xu).toLocaleString('en-US') : xu.toFixed(Math.abs(x) >= 100 ? 1 : d);
  return (/^-0(\.0*)?$/.test(n) ? n.slice(1) : n) + (t.endsWith('%') ? '%' : '');
});

// one rule (part page, report page, server change_gate) for an answer that sends the part back to work: 'change' at any gate,
// or at Report an option that asks for a rerun or redo (not an optimise option, not an accept-as-is one); REDO names the step that redoes it
const REDO = { cad_review: 'cad', report: 'analysis' };
const OPT_RE = /topolog|optimi|lighten|size it|sizing/i;
const isRedo = (o) => o === 'change' || (/rerun|re-run|change|redo/i.test(o) && !OPT_RE.test(o) && !/accept|approve|as is|\bno\b|without/i.test(o));
export const redoGate = (gate, ans) => (ans === 'change' || (gate === 'report' && isRedo(String(ans ?? '')))) ? (REDO[gate] || gate) : null;

// a run refused at the account's node limit is a mesh-size choice, never a geometry fault. One reading for the part page
// (failInfo, the Mesh tree item) and the home row; null for any other message
// s: a solve record. The server sets code 'node_limit' and limit {level, nodes, cap, size_mm} from the engine's NODE_LIMIT fields
export function nodeLimit(s) {
  if (s?.code !== 'node_limit' || !s.limit) return null;
  const { level, nodes, cap, size_mm: sz, lo_mm: lo } = s.limit, n = (v) => Number(v).toLocaleString('en-US');
  // a refusal before any solve, not a failed solve: its own lead word on every surface
  return { nodes, cap, size: sz ?? null, lead: `${REFUSED_WORD} (mesh over the node limit).`, short: `Mesh too fine: ${n(nodes)} ${level} nodes, over the ${n(cap)} node limit`,
    why: `The ${level} mesh has ${n(nodes)} nodes, over the node limit of ${n(cap)}. Nothing was solved.`,
    // the engine's size range (lo_mm .. size_mm), the words job_status gives; never "or more": much coarser than a thin wall inverts elements
    next: `Set a coarser mesh (Mesh > Element size${sz ? ` ${sz} mm` : ''}${sz && lo && lo < sz ? `; any size from ${lo} to ${sz} mm will likely run` : ''}), then check again.` };
}
// the one word for a run that ended without a result: a node-limit refusal is "Run refused" (before any solve), never a solve error.
// The part page's top bar and Loop steps, the report page and the home row read it
export const REFUSED_WORD = 'Run refused before any solve';
export const solveErrWord = (sv) => (nodeLimit(sv) ? REFUSED_WORD : 'Solve error');
// One mesh rule for the part page and the report: the engine's change_pct when it ran convergence probes;
// otherwise the verdict stress change between the last two levels, and the mesh is "Not checked" (converged null), never "Converged".
export function meshCheck(r) {
  // judged = the changes the verdict compares with the limit; pct may also hold the verdict stress change, shown only
  if (typeof r?.change_pct === 'number') return { pct: { change: r.change_pct }, judged: { change: r.change_pct }, probed: true, converged: r.converged ?? null };
  // the verdict stress: with criteria.exclude the vm_max probe is the peak over the whole part (excluded regions too), so the change
  // shown is the engine's per-level criteria stress (levels.<tag>.stress, key "verdict"), the stress the SF uses; none in older results
  const L = Object.values(r?.levels || {}), ex = !!r?.sf?.exclude?.length, vk = ex ? 'verdict' : 'vm_max';
  const at = (l) => (ex ? l?.stress : l?.probes?.vm_max), a = at(L[L.length - 2]), b = at(L[L.length - 1]);
  const vm = a > 0 && typeof b === 'number' ? { [vk]: ((b - a) / a) * 100 } : {};
  const c = Object.entries(r?.change_pct || {}).filter(([, x]) => typeof x === 'number');
  // the verdict stress change is listed beside the probes, so "largest change" never leaves it out
  if (c.length) return { pct: { ...vm, ...Object.fromEntries(c) }, judged: Object.fromEntries(c), probed: true, converged: r.converged ?? null };
  return { pct: vm, judged: {}, probed: false, converged: null };
}

export const SF_DEFAULT = 1.5;  // the preset required safety factor on yield
// What to change, from what actually failed: one rule for the part page's Results alert and the report's "What to change".
// A governing peak in a connection region is likely singular (job_results says so too); a mesh that did not converge needs a finer
// mesh, not a thicker part. A failed manufacturing check adds its line (dfm: the part's dfm.json).
// '' when nothing failed. Full sentences, each ending with a period.
export function dfmAdvice(dfm) {
  if (dfm?.pass !== false) return '';
  return `Fix ${dfm.violations?.length ? `the ${makeRules(dfm).replace(' make', ' broken make')}` : `the broken make rule${makeRules(dfm).replace('a make rule', '')}`}: the Make tab shows ${dfm.violations?.length === 1 ? 'it' : 'each one'} and what to change.`;
}
// another global refine does not fit the engine's node limit (result mesh.max_nodes, the account's MAX_NODES): the next fine level
// has about fine x (fine / coarse) nodes, the growth of the last refine; the Refine button goes away then
// How to exclude the zone that holds the peak, for the advice text: the button exists (See what to do next) only when the result names the zone
const EXCL_HOW = (r) => (singRegion(r?.sf?.at) || typeof r?.sf?.at?.support === 'string' ? 'use the "Exclude this zone and re-evaluate" button under See what to do next' : 'add its region under Excluded regions in the Safety Factor settings');
const refineStalled = (r) => {
  const cap = r?.mesh?.max_nodes, fine = r?.levels?.fine?.nodes, coarse = r?.levels?.coarse?.nodes;
  return !!(cap && fine && coarse && fine * (fine / coarse) > cap);
};
// "refine the mesh" is the default; near the node limit refine locally instead; a stress concentration is named only as what to check when refining stops helping
const LAST_PASS = { node_limit: 'the node limit allows', time_limit: 'the time limit allows', no_mesh: 'a mesh could be made', no_solve: 'the mesh could be solved' };  // the check ended on its last finished pass: a finer mesh everywhere is no way on
const LOOK_AT_EDGE = { off: 'switch on Refine by itself (under Mesh in the Setup tree)', last: 'start with a smaller Element size', points: 'use a larger Element size or raise the node limit', time: 'use a larger Element size', uncompared: 'add the highest stress to the probes under Convergence' };  // the check did not look closer at a sharp contact edge (mesh_passes.unseen, edges.py UNSEEN): what lets it
export function refineAdvice(r) {
  const cap = r?.mesh?.max_nodes, fine = r?.levels?.fine?.nodes, mp = r?.mesh_passes;
  // the Full check already refined the mesh by itself (mesh_passes): never tell the user to repeat that by hand. Say only what the engine's stop asks for.
  if (mp?.stop === 'singular') return `refining will not settle this peak: it is likely a stress concentration (a sharp inside corner, a point load, a fixed-support edge or a bolt seat). Round it with a fillet, spread the load or support over a face, exclude that zone (${EXCL_HOW(r)}), or check that stress with a hand calc.`;
  if (mp?.stop === 'edge_pressure') return 'the pressure at the contact edge is too close to the limit to say yes or no. Round the edge that presses, or choose a stronger material, and check again.';
  if (mp?.stop === 'stalled' && r?.sf?.at?.rounded) return 'the highest stress sits where a rounded edge presses, and the elements there are too large to see it. Add a Face Sizing entry (under Mesh in the Setup tree) with a smaller Element size on that face, or spread the load, and check again.';
  if (mp?.stop === 'edge_open' && LOOK_AT_EDGE[mp.unseen]) return `${LOOK_AT_EDGE[mp.unseen]}, or round the edge that presses, and check again. Two meshes that agree at a sharp edge do not prove its stress.`;
  if (mp?.stop === 'edge_open' && mp.unseen === 'beside') return 'the stress beside the sharp edge that presses has not settled. Start with a smaller Element size, or round that edge, and check again.';
  if (mp?.stop === 'edge_open') return 'a finer mesh does not settle this, because the stress at a sharp edge that presses has no end. Round that edge and check again.';
  if (mp?.stop === 'edge_width') return 'a finer mesh does not settle this. Round the edge that presses, or make the part stronger there, and check again.';
  if (LAST_PASS[mp?.stop]) return `the Full check refined as far as ${LAST_PASS[mp.stop]}, so refine only where the result changes: add Face Sizing entries (under Mesh in the Setup tree) with a smaller Element size on the thin walls or around the peak, then solve again. Until then, read the fine-level numbers as approximate.`;
  if (mp?.stop === 'pass_cap' || mp?.stop === 'stalled') return `the Full check already refined the mesh by itself (${mp.run ?? '?'} of ${mp.max ?? '?'} passes). Start another Full check with a smaller Element size, and solve again.`;
  if (refineStalled(r)) return `another global refine would go past the node limit of ${cap.toLocaleString('en-US')} nodes per level (the fine level already has ${fine.toLocaleString('en-US')}), so refine only where the result changes: add Face Sizing entries (under Mesh in the Setup tree) with a smaller Element size on the thin walls or around the peak, keep or raise the global Element size, and solve again. If the stress keeps rising there, look for a stress concentration (a sharp inside corner, a point load, a fixed-support edge): round it with a fillet, spread the load or support over a face, or exclude that zone (${EXCL_HOW(r)}). Until then, read the fine-level numbers as approximate.`;
  return `refine the mesh (a smaller Element size or a larger Fine-level refinement) and solve again. If the stress keeps rising after a refine, look for a stress concentration (a sharp inside corner, a point load, a fixed-support edge): round it with a fillet, spread the load or support over a face, or exclude that zone (${EXCL_HOW(r)}).`;
}
// the Results alert's one next step for a not-proven mesh, in refineAdvice's words, capitalised
const notProvenNext = (r) => { const t = refineAdvice(r); return t.charAt(0).toUpperCase() + t.slice(1); };
// the region of a connection that holds the governing peak, as criteria.exclude takes it (a region name, or the inline
// region as JSON); the connection's own name (M8) is not a region. null for results from before the engine recorded it.
export function singRegion(at) {
  const g = at?.connection_region;
  return typeof g === 'string' && g ? g : g && typeof g === 'object' ? JSON.stringify(g) : null;
}
// the run's own coarse-to-fine change of the verdict stress, so the advice never claims the peak grows when it fell
const verdictChange = (r) => { const x = r?.change_pct?.verdict; return Number.isFinite(x) ? `; in this run it changed ${x > 0 ? '+' : ''}${x.toFixed(1)} % from coarse to fine` : ''; };
// an unconverged verdict stress within 3 mm of an excluded region (support zone, bolt seat) is likely its singularity spilling
// past the exclusion: refining alone will not settle it. setup gives the regions; '' when there is none or the point is farther.
function nearExcluded(r, setup) {
  // the engine measures the gap to the excluded region's own nodes (sf.at.near_excluded), so a faces region (BORE = faces [6]) counts
  const at = r?.sf?.at, xyz = at?.xyz, ex = r?.sf?.exclude || setup?.criteria?.exclude || [], ne = at?.near_excluded;
  if (!xyz || !ex.length) return '';
  // the "near" limit is the engine's limit_mm (two mesh sizes at that level); a result without one gets no advice, never a fixed mm guess
  if (!ne || !Number.isFinite(ne.gap_mm)) return null;
  return !Number.isFinite(ne.limit_mm) || ne.gap_mm > ne.limit_mm ? null : [typeof ne.region === 'string' ? ne.region : JSON.stringify(ne.region), ne.gap_mm, ne.name, ne.limit_mm];
}
// only a verdict stress that ROSE from coarse to fine is a singularity spilling past the zone (widen it, refining will not help).
// One that fell sits on the zone's edge nodes, which move with the mesh (a node-based exclusion-boundary effect): refining there settles it,
// and widening the zone would only move the peak to the new edge. The region keeps its own name (PIVOT_ZONE: criteria.exclude takes it).
const rising = (r) => !(Number.isFinite(r?.change_pct?.verdict) && r.change_pct.verdict < 0);
export function nearExcludedAdvice(r, setup) {
  const n = nearExcluded(r, setup); if (!n) return '';
  const where = `The verdict stress sits ${n[1] <= 0.05 ? 'at the edge of' : `${+n[1].toFixed(1)} mm from`} the excluded region ${n[2] || regionName(n[0], setup)}`;
  if (!rising(r)) return `${where} and fell ${Math.abs(r.change_pct.verdict).toFixed(1)} % from coarse to fine: it is read on the nodes just outside ${regionName(n[0], setup)}, which move as the mesh changes (an exclusion-boundary effect, not a growing singularity). Widening that region only moves the peak to its new edge: refine the mesh there (a local mesh box around it with a smaller size_mm) and solve again, or check that stress with a hand calc.`;
  return `${where}: a peak that close to a support or bolt seat is likely its singularity, which grows as the mesh refines (+${r.change_pct?.verdict?.toFixed?.(1) ?? '?'} % here), so a finer mesh will not settle it. Widen ${n[0]} (or exclude the faces around it) in criteria.exclude, or check that stress with a hand calc, then solve again.`;
}
// a modal result's natural frequencies from its finest level, sorted by mode number ([['f1', 835.2], ...]); [] for other runs.
// The part header, its Results pane and the report all read this, so they name the same lowest mode.
// How many of the first modes are the free part moving as a whole (near 0 Hz, no vibration): they are left out here, so the first frequency of a part with no support is f7.
export const rigidModes = (r) => Object.values(r?.levels || {}).at(-1)?.rigid_modes?.length || 0;
export function modalFreqs(r) {
  const L = Object.values(r?.levels || {}), p = L[L.length - 1]?.probes || {}, n = rigidModes(r);
  return Object.entries(p).filter(([k, v]) => /^f\d+$/.test(k) && +k.slice(1) > n && Number.isFinite(v)).sort((a, b) => +a[0].slice(1) - +b[0].slice(1));
}
export const lowestFreq = (r) => { const m = modalFreqs(r); return m.length ? m.reduce((a, x) => (x[1] < a[1] ? x : a)) : null; };
// the advice as a list of single sentences (the part page and the report show them as a list); failAdvice joins them
export const failAdvice = (r, dfm = null, setup = null) => joinSentences(failAdviceList(r, dfm, setup));
export function failAdviceList(r, dfm = null, setup = null) {
  if (!r) return dfmAdvice(dfm) ? [dfmAdvice(dfm)] : [];
  const sf = r.sf, con = sf?.at?.connection, reg = singRegion(sf?.at), out = [];
  if (sf?.pass === false && con) out.push(`The governing peak sits in connection ${con}${reg ? ` (region ${reg})` : ''}: a peak at a bolted, glued or pinned joint is often singular, not a real failure point${verdictChange(r)}. ${reg ? `Add ${reg} to criteria.exclude` : `Add the region of ${con} that holds the peak (its head, thread, a or b region) to criteria.exclude`}, or check that peak with a finer mesh, then solve again.`);
  // the bolt preload step governs (no external load in it): the clamp at the bolt seat sets the SF, not the part's section
  else if (sf?.pass === false && sf?.at?.step === 'preload') out.push('The governing stress is in the bolt preload step, with no external load: the bolt clamp at its seat sets the safety factor. Lower the preload, spread the clamp with a washer or a larger seat, or thicken the material under the bolt head and nut, then solve again.');
  else if (fails(r).some((k) => ['sf', 'bodies', 'fatigue', 'fdm'].includes(k))) out.push('Thicken the weakest section or choose a stronger material, then solve again.');
  if (unbalanced(r)) out.push(unbalanced(r));
  else if (unproven(r)) {
    const j = Object.entries(meshCheck(r).judged).filter(([, x]) => Number.isFinite(x));
    const [k, x] = j.length ? j.reduce((a, b) => (Math.abs(b[1]) > Math.abs(a[1]) ? b : a)) : [];
    const nx = nearExcludedAdvice(r, setup), sing = nx && rising(r);  // a rising peak at the zone gets the widen advice only, never 'refine' beside 'refining will not help'
    out.push(`The mesh did not converge${k ? ` (${k === 'verdict' ? 'verdict stress' : k === 'change' ? 'largest change' : k === 'lowest_bf' ? 'lowest positive buckling factor' : probeLabel(k, setup?.probes?.[k], setup).toLowerCase()} changed ${x > 0 ? '+' : ''}${x.toFixed(2)} % from coarse to fine)` : ''}.`);
    if (!sing) out.push(notProvenNext(r));
    if (nx) out.push(nx);
  }
  // a failed buckling factor is a stiffness problem: yield strength does not raise it
  if (fails(r).includes('buckling')) out.push(`The buckling factor is below the required value${r.analysis === 'frame' && Number.isFinite(r.buckling.global?.value) && (!Number.isFinite(r.buckling.member?.value) || r.buckling.global.value < r.buckling.member.value) ? ' and the whole frame buckles before any single member does: brace it (add a member or a support at the node that sways)' : ': brace it'} or make it stiffer (a larger section second moment of area, a shorter span, or a material with a higher Young's modulus E), then solve again. A higher-strength material does not raise a buckling factor.`);
  if (fails(r).includes('away')) out.push('A natural frequency is too near to one to stay away from. A stiffer or lighter part swings faster, a softer or heavier one slower: change it, then solve again. A higher-strength material does not move a frequency.');
  // a verification check that missed its target says the model or the target is off, not that the part is weak
  for (const c of overMax(r)) out.push(c.field === 'U' ? `The part moves too far: ${tooFar(c)}. Make it stiffer: a thicker section, a shorter span or a support closer to the load. A stronger material does not help.` : `A limit is broken: ${tooFar(c)}.`);
  const bad = (r.checks || []).filter((c) => c?.pass === false && c.max == null);
  if (bad.length) out.push(`${bad.length === 1 ? 'A verification check' : `${bad.length} verification checks`} missed ${bad.length === 1 ? 'its target' : 'their targets'} (${bad.map((c) => `${c.probe}: FEA ${g3v(c.fea)} vs target ${g3v(c.target)}${Number.isFinite(c.err_pct) ? `, ${c.err_pct > 0 ? '+' : ''}${c.err_pct.toFixed(1)} %` : ''}${Number.isFinite(c.tol_pct) ? ` of ${c.tol_pct} % allowed` : ''}`).join('; ')}): review the check's target and its source (the hand calc), and the setup's loads, supports and probe location, then solve again.`);
  if (!out.length && r.pass === false && !dfmAdvice(dfm)) out.push('Thicken the weakest section or choose a stronger material, then solve again.');
  const d = dfmAdvice(dfm); if (d) out.push(d);
  return out.flatMap((t) => t.split(/(?<=[.!?]) (?=[A-Z])/));   // one sentence per item
}

// the governing buckling factor of a level, {mode, factor}, is the engine's lowest POSITIVE factor (engine.py lowest_buckle,
// stored as levels.<tag>.buckle); the console only reads it, so the header, tooltip and report name the same mode. null when the level has none.
export const governingBuckle = (lv) => (Number.isFinite(lv?.buckle?.factor) ? lv.buckle : null);
// the required buckling factor of a setup, one rule for the tree, the part header and the report (null when none is set): a
// buckle run takes criteria.buckle_required only (engine.validate); a frame without one is judged against sf_required (frame.py)
export const bucklingReq = (setup, frame = setup?.analysis === 'frame') => setup?.criteria?.buckle_required ?? (frame ? setup?.criteria?.sf_required : null) ?? null;
// A static run with no safety factor, no fatigue and no analytical checks has nothing behind a Pass: it reads "Checked".
// A hand-calc check whose setup changed since it was computed has pass null ("not comparable"): it is shown, but it never fails or backs a verdict.
// Bolts, welds, the seats of the bolts and what they press together (results.joints) count like a check, as in console/server.py _judged.
export const jointRows = (r) => ['bolts', 'welds', 'seats', 'grips'].flatMap((kind) => (r?.joints?.[kind] || []).map((x) => ({ ...x, kind })));
export const lowestSeat = (r, kind = 'seats') => (r?.joints?.[kind] || []).filter((x) => x.sf != null).sort((a, b) => a.sf / a.required - b.sf / b.required)[0] || null; // of all bolt heads and nuts the one pressed hardest against what it needs: the others are in the list of joints alone
export const jointsOf = (r) => jointRows(r).filter((j) => !['seats', 'grips'].includes(j.kind) || j.name === lowestSeat(r, j.kind)?.name).map((j) => ({ ...j, called: j.kind === 'seats' ? `seat under the ${j.end} of ${j.bolt}` : j.kind === 'grips' ? `${j.governs === 'slip' ? 'sliding' : 'coming apart'} at ${j.name}` : j.name.toLowerCase().includes(j.kind.slice(0, 4)) ? j.name : `${j.kind} ${j.name}` })); // bolts and welds judged by hand formulas (joints.py)
export const bodiesOf = (r) => Object.entries(r?.parts || {}).filter(([n, p]) => p && !(n === 'PART' && r.sf)).map(([name, p]) => ({ name, ...p })); // the other bodies with a verdict of their own (the main part's is r.sf)
// a check that is a limit ({probe, max}) and not a known value: what the run reads there is more than it may be
const overMax = (r) => (r?.checks || []).filter((c) => c?.pass === false && c.max != null), SAID = { U: ' mm', S: ' MPa', RF: ' N', T: ' °C' };
const over3 = (v, max) => { let d = 3; while (d < 7 && +v.toPrecision(d) <= max) d += 1; return +v.toPrecision(d); };   // 0.2004 over 0.2 never reads as 0.2 over 0.2
const tooFar = (c) => { const u = SAID[c.field] || ''; return `${c.field === 'U' ? 'it moves' : `${pretty(c.probe)} is`} ${over3(c.fea, c.max)}${u}, over the ${+c.max.toPrecision(5)}${u} allowed`; };
export const judgedChecks = (r) => [...(r?.checks || []), ...jointRows(r)].filter((c) => c && c.pass != null);
export const sfMissing = (r) => !!r && (typeof r.sf_missing === 'boolean' ? r.sf_missing : (r.analysis === 'static' && !Number.isFinite(r.sf?.value) && !r.fatigue && !r.fdm && !r.plastic && !r.temperature && !judgedChecks(r).length && !bodiesOf(r).some((j) => j.pass != null))); // the engine's own answer; the rule is for results from before it was always written
// Whether anything in a result can pass or fail, the rule of contract.limited; unlimited: a finished run without a limit, which every surface calls Checked and none Pass
export const limited = (r) => !!r && ((r.sf?.required != null && Number.isFinite(r.sf.value)) || r.temperature?.limit != null || r.temperature?.pass != null || r.buckling?.required != null || !!(r.plastic || r.fatigue || r.fdm || r.keep_away) || judgedChecks(r).length > 0 || Object.values(r.parts || {}).some((p) => p?.pass != null));
export const unlimited = (r) => r?.pass === true && (sfMissing(r) || !limited(r));
// what a buckling factor leaves out when a pressure acts, or that the solver counted it, the words of contract.pressure_note
export const pressureNote = (su, r) => {
  if (su?.analysis !== 'buckle' || ![...(su.loads || []), ...(su.preload?.loads || [])].some((l) => l?.type === 'pressure' && !l.suppressed)) return '';
  if (r?.levels?.fine?.pressure_turns) return 'This factor counts that the pressure turns with the wall as it bows out. CalculiX leaves that out: up to a third higher.';
  return `This factor leaves out that the pressure turns with the wall${r?.levels?.fine?.pressure_turns_unclear ? ', because the edge of the pressed faces has no clear direction' : ''}: a long tube under outside pressure can buckle at up to 25 % less load.`;
};
export const pressureLeftOut = (su, r) => (r?.levels?.fine?.pressure_turns ? '' : pressureNote(su, r));   // beside a pass: only what the factor leaves out
// what such a run says instead of a verdict, the words of contract.unjudged: { word, why }. A safety factor nobody asked for is there, so it is not "not computed"
export const unjudged = (r) => {
  const b = Object.entries(r?.parts || {}).filter(([, p]) => p?.sf != null).sort((x, y) => x[1].sf - y[1].sf)[0]
    || [r?.levels?.fine?.judged].filter((j) => j?.sf != null).map((j) => ['', { sf: j.sf }])[0];   // a shaken part
  return b ? { word: 'Checked', sf: b[1].sf, why: `the lowest safety factor is ${g3v(b[1].sf)}${b[0] ? `, ${bodyTitle(b[0], b[1])}` : ''}${b[1].at?.step ? ` in ${{ static: 'Load case 1', preload: 'Bolts tightened' }[b[1].at.step] || b[1].at.step}` : ''}, but no limit is set` }
    : { word: 'Checked', why: 'the run finished, but nothing checks the result against a limit: no safety factor, fatigue or checks' };
};
// a benchmark judged only by analytical checks: no SF is required, so its Pass means "matches analytical targets"
export const noSfReq = (r) => !!r && !r.sf && !r.fatigue && !jointRows(r).length && !!judgedChecks(r).length;
// the report's "Overall:" line, one builder for report.html and the part page's Report group
// dfm: the part's dfm.json; a failed DFM check fails the whole result, as the part header and job_results say
export { dfmWhy };
// the verdict point is on the Part (criteria cover the Part only), so a mating part's region (body SHAFT ...) never names it
// every failed check behind a FAIL, in one list: the report's Overall line and summary name them all, as list_parts does
// the server's queue_state ("queued", "stopped-in-queue", "started") says whether a run is waiting or has begun; stored
// statuses without it fall back to the solve's queued flag. A solve not yet started is never "Solving"
export { queueStateOf, runPhase } from './runstatus.js';
import { runPhase, stopLabel } from './runstatus.js';
export function failReasons(r, dfm = null) {
  if (!r) return [];
  const np = isNotProven(r, dfm), ids = fails(r, dfm, np), bk = [r.buckling, r.buckling?.global, r.buckling?.member].map((x) => x?.value).filter(Number.isFinite);   // not proven: every number under its limit is named beside the mesh, none of them is a fail yet
  const flags = [...new Set((r.levels?.fine?.plausibility || []).filter((f) => !WARN_ONLY.includes(f.code)).map((f) => FLAG_WHY[f.code] || String(f.code).replace(/_/g, ' ')))];
  const say = {
    sf: () => [`SF ${g3v(r.sf.value)} below ${g3v(r.sf.required)}`],
    fdm: () => [`layer SF ${g3v(r.fdm.n_min)} below ${g3v(r.fdm.required)} (across print layers)`],
    fatigue: () => [`fatigue SF ${g3v(r.fatigue.n_min)} below ${g3v(r.fatigue.required)}`],
    joints: () => jointsOf(r).filter((j) => j.pass === false).map((j) => `${j.called}: safety factor ${g3v(j.sf)} below ${g3v(j.required)}`),
    bodies: () => lowBodies(r).map((b) => `body ${bodyTitle(b.name, r.parts[b.name])}: safety factor ${g3v(b.sf)} below ${g3v(b.required)}`),
    buckling: () => [bk.length && r.buckling.required != null ? `buckling factor ${g3v(Math.min(...bk))} below ${g3v(r.buckling.required)}` : 'buckling check failed'],
    away: () => tooNear(r),
    temperature: () => [r.temperature.limit != null ? `${g3v(r.temperature.value)} °C, over the ${g3v(r.temperature.limit)} °C allowed` : 'too hot'],
    plastic: () => [r.plastic.limit != null ? `${g3v(100 * r.plastic.value)} % plastic strain${r.plastic.body ? ` in ${bodyTitle(r.plastic.body, r.parts?.[r.plastic.body])}` : ''}, over the ${g3v(100 * r.plastic.limit)} % allowed` : 'too much plastic strain'],
    checks: () => [...overMax(r).map(tooFar), ...((r.checks || []).some((c) => c?.pass === false && c.max == null) || !overMax(r).length ? ['analytical check failed'] : [])], flags: () => flags, make: () => [dfmWhy(dfm)], other: () => [],
  };
  const by = (k) => k.flatMap((id) => say[id]());
  return [...by(ids.filter((k) => !['checks', 'flags', 'make'].includes(k))), ...(np ? [openWhy(r)] : []), ...by(ids.filter((k) => ['checks', 'flags', 'make'].includes(k)))];
}
// what a plausibility flag of the engine says in a list of reasons (engine.py plausibility); its full sentence is under Plausibility
const FLAG_WHY = { displacement: 'it moves more than its own size', buckle_rigid: 'the part can move freely', modal_rigid: 'the part can move freely', buckle: 'it buckles under the load', no_load_path: 'the load does not reach the part' };
// ONE verdict for every surface (header chip, part summary tile, outline tree, Details panel, report banner and text, legend).
// state: none | untrusted | sample | outofdate | nosf | notproven | fail | pass. A surface may shorten the words, never re-decide the state.
//   old: '' for current results, else whose they are ("previous setup", "earlier revision"): the state is outofdate and `was` keeps the old result.
const VERDICT_WORD = { pass: 'Pass', fail: 'Fail', notproven: 'Not proven', outofdate: 'Out of date', untrusted: 'Untrusted', sample: 'Not checked', nosf: 'Checked', none: '' };
const sfv = (v, need) => (v < need && +g3v(v) >= need ? v.toFixed(digits(v, need)) : g3v(v));   // a factor below the needed one never reads as it
const g3v = (x) => (Number.isFinite(x) ? String(+Number(x).toPrecision(3)) : '?');
// Plain next steps, in console words (no AI tool names, no setup keys). Each step: { id, text, button?: { attr, label } }.
const STEP_EXCLUDE = 'Exclude this zone and re-evaluate';
export function nextSteps(r, o = {}) {
  if (!r) return [];
  const { dfm = null, setup = null, canSolve = true } = o, out = [], mp = r.mesh_passes, np = isNotProven(r, dfm), zone = openContacts(r) ? null : peakZone(r, setup);
  if (zone && !openWords(r) && (np || r.sf?.pass === false)) out.push({ id: 'exclude', text: `The highest stress sits at ${zone.label.replace(/^(?:singular point|peak) at /, 'the ')}, where it grows as the mesh gets finer, so it may not be a real failure point. Leave it out of the check and run again.`, button: canSolve ? { attr: 'data-exclude-zone', label: STEP_EXCLUDE } : null });
  if (np && unbalanced(r)) out.push({ id: 'balance', text: 'Check that every load sits on the part and that every body is held, then run the Full check again.' });
  else if (np && stopOf(r) === 'modes') out.push({ id: 'modes', text: 'Raise the number of frequencies in the setup, then run the Full check again.' });
  else if (np && stopOf(r) === 'friction') out.push({ id: 'friction', text: 'Put the load on in more load cases, one after the other, then run the Full check again. Tighter bolts also help: friction then holds more.' });
  else if (np && stopOf(r) === 'pressure') out.push({ id: 'pressure', text: 'Make the wall thicker, or add a rib or a ring, then run the Full check again. A higher-strength material does not raise a buckling factor.' });
  else if (np && stopOf(r) === 'heat') out.push({ id: 'heat', text: 'Give the material its strength at that temperature, or keep the part cooler.' });
  else if (np && stopOf(r) === 'times') out.push({ id: 'times', text: 'Add the time of the peak to the result times.' });
  else if (np && stopOf(r) === 'seat') out.push({ id: 'seat', text: 'Pick that face, then run the Full check again.' });
  else if (np && stopOf(r) === 'bare') out.push({ id: 'bare', text: 'Then run the Full check again.' });
  else if (np && openWords(r)) out.push({ id: 'strain', text: 'Apply the load in more steps, or make the part a little thicker, then run the Full check again.' });
  else if (np) {
    if (openContacts(r)) out.push({ id: 'local', text: `In the Setup tree, open Mesh and add a Face Sizing entry with a smaller Element size on a face ${openContacts(r)}, then run the Full check again.` });
    else if (mp?.stop === 'singular' && !zone) out.push({ id: 'round', text: 'Refining will not settle this peak: it is a sharp corner, a point load or a held edge. Round the corner, or spread the load or support over a larger face, then run the Full check again.' });
    else if (LAST_PASS[mp?.stop] || refineStalled(r)) out.push({ id: 'local', text: 'The check refined as far as this computer allows. In the Setup tree, open Mesh and add a Face Sizing entry with a smaller Element size on the face with the highest stress, then run the Full check again.' });
    else if (!zone || mp?.stop !== 'singular') out.push({ id: 'refine', text: 'Run the Full check again with a smaller Element size.', button: canSolve ? { attr: 'data-refine-mesh', label: 'Refine mesh and re-solve' } : null });
  } else if (fails(r, dfm).some((k) => ['sf', 'bodies', 'fatigue', 'fdm'].includes(k))) out.push({ id: 'strengthen', text: 'Thicken the weakest section or choose a stronger material, then run again.' });
  else if (overMax(r).some((c) => c.field === 'U')) out.push({ id: 'stiffen', text: 'Make it stiffer: a thicker section, a shorter span or a support closer to the load. A stronger material does not help. Then run again.' });
  else if (fails(r, dfm).includes('away')) out.push({ id: 'away', text: 'Make the part stiffer or lighter to raise its frequencies, or softer or heavier to lower them, then run again.' });
  const d = dfmAdvice(dfm); if (d) out.unshift({ id: 'dfm', text: d });
  if (np && !['modes', 'friction', 'pressure', 'heat', 'times', 'seat', 'bare'].includes(stopOf(r)) || r.sf?.pass === false) out.push({ id: 'show', text: 'See where the highest stress is on the model.', button: { attr: 'data-showpeak', label: 'Show on model' } });
  return out;
}
export function verdictOf(r, o = {}) {
  const v = verdictBare(r, o); return ['nosf', 'notproven', 'fail', 'pass'].includes(v.state) ? { ...v, plain: joinSentences([v.plain, sideNote(r, v.plain)]) } : v;
}
function verdictBare(r, o) {
  const { dfm = null, setup = null, old = '', untrusted = false, sample = false, canSolve = true } = o;
  const none = { state: 'none', word: '', headline: '', plain: '', reason: '', next: '', steps: [], estimate: false, was: null };
  if (!r) return none;
  const ids = fails(r, dfm), why = failReasons(r, dfm);   // the one rule, and its words
  const sf = lowestSf(r);   // of the whole assembly, as the top of the page reads it
  const num = sf ? `safety factor ${sfv(sf.value, sf.required)}${Number.isFinite(sf.required) ? ` against ${g3v(sf.required)} required` : ''}${sf.where}` : '';
  const np = isNotProven(r, dfm);
  const base = untrusted ? 'untrusted' : sample ? 'sample' : np ? 'notproven' : ids.length ? 'fail' : unlimited(r) ? 'nosf' : r.pass === true ? 'pass' : 'none';
  const state = old && base !== 'untrusted' && base !== 'none' ? 'outofdate' : base;
  const steps = untrusted || sample || old ? [] : nextSteps(r, { dfm, setup, canSolve });
  const v = { state, was: old ? (base === 'notproven' ? 'notproven' : base) : null, wasWord: base === 'nosf' ? unjudged(r).word : VERDICT_WORD[base], word: state === 'nosf' ? unjudged(r).word : VERDICT_WORD[state], estimate: unproven(r), steps, fails: ids, reason: why.join('; '), next: steps.map((s) => s.text).join(' ') };
  if (state === 'untrusted') return { ...v, headline: 'Untrusted: check again', plain: 'The two stresses of the last run disagree, so this run gives no verdict.' };
  if (state === 'sample') return { ...v, headline: 'Your part: not checked', plain: 'Only the sample bar was solved, not your part.' };
  if (state === 'outofdate') return { ...v, headline: `Out of date (was ${v.wasWord}): these results are for the ${old}`, plain: `Press ${ACTIONS.full} again to get a verdict for the current setup. The numbers shown are the earlier ones.` };
  if (state === 'nosf') return { ...v, headline: v.word, plain: `${unjudged(r).why[0].toUpperCase()}${unjudged(r).why.slice(1)}.` };
  if (state === 'notproven') {
    if (!openWords(r) && sf && sf.value < sf.required) return { ...v, headline: notProvenLine(stopOf(r)), plain: `As it stands it does not hold: safety factor ${sfv(sf.value, sf.required)}${sf.where}, needed ${g3v(sf.required)}. ${unbalanced(r) ? 'The forces do not balance' : `The ${notSettled(r, setup)}`}, so ${sfv(sf.value, sf.required)} can still move.` };
    return { ...v, headline: notProvenLine(stopOf(r)), plain: openWords(r) || `The ${notSettled(r, setup).replace(/ had not settled when the check ended.*/, ' has not settled yet')}.` };   // the numbers stand above it
  }
  if (state === 'fail') return { ...v, headline: `Fail${why.length ? `: ${why.join('; ')}` : ''}`, plain: joinSentences([...failSentences(why, ids, sf, unproven(r) && notSettled(r, setup)), weak(r), edgeWords(r)]), unsettled: weak(r) };
  if (state === 'pass') return { ...v, headline: `Pass${num ? `: ${num}` : ''}`, plain: joinSentences([unsettled(r), pressureLeftOut(setup, r), edgeWords(r)]), unsettled: unsettled(r) };
  return none;
}
// A fail in full sentences: what fails first, then the safety factor when that is not what failed
const failSentences = (why, ids, sf, open) => {
  if (sf?.of && ids.includes('bodies') && !(open && sf.value >= 1)) sf = null;   // the failing body has said its own number
  const num = open ? (sf ? sf.value < 1 && ids.includes('sf') ? `Safety factor ${sfv(sf.value, sf.required)}${sf.where} is below 1, so the part is too weak, although the ${open}` : `Safety factor ${sfv(sf.value, sf.required)}${sf.where} is only an estimate: the ${open}` : '') : sf && Number.isFinite(sf.required) ? `Safety factor ${sfv(sf.value, sf.required)}${sf.where} is ${sf.value >= sf.required ? 'at or above' : 'below'} the ${g3v(sf.required)} required` : '';
  const say = why.filter((w) => !(num && /^SF /.test(w))).map((w) => (w.startsWith('breaks ') ? `The part ${w}` : `${w[0].toUpperCase()}${w.slice(1)}`));
  return ids.includes('sf') ? [num, ...say] : [...say, num];
};
const edgeWords = (r) => [r, ...Object.values(r.parts || {})].map((x) => x?.contact_edge?.sentence).filter(Boolean).join(' ');   // the stress at a sharp contact edge is left out: what decides instead (edges.py judge)
const weak = (r) => (r.wide_margin?.pass === false ? unsettled(r) : '');   // a fail on a mesh that has not settled says why it is one all the same
export function overallLine(r, untrusted, old = '', dfm = null) {
  const dw = untrusted ? '' : isNotProven(r, dfm) || fails(r, dfm).length ? failReasons(r, dfm).join('; ') : '', noSf = !untrusted && !dw && unlimited(r);
  return `Overall${old ? ` (${old})` : ''}: **${untrusted ? 'UNTRUSTED (check again)' : noSf ? unjudged(r).word.toUpperCase() : isNotProven(r, dfm) ? notProvenLine(stopOf(r)) : `${old ? 'was ' : ''}${r.pass && !dw ? 'PASS' : 'FAIL'}`}**${dw ? ` (${dw})` : ''}${noSf ? ` (${unjudged(r).why})` : ''}${!untrusted && isNotProven(r, dfm) && (openWords(r) || r.mesh_passes?.stop_reason) ? `\n${openWords(r) || r.mesh_passes.stop_reason}` : ''}`;
}

export const MATERIALS = {
  // lib: the materials.py key (or alias) a chip inserts, so the setup resolves to the library entry
  structural_steel: { name: 'Structural Steel (A36)', lib: 'steel', E_MPa: 200000, nu: 0.26, yield_MPa: 250, Sut_MPa: 400, density_t_mm3: 7.85e-9 },   // the library's steel entry (materials.py A36), so a setup naming A36 reads as this preset
  al_6061_t6: { name: 'Aluminum 6061-T6', lib: '6061-T6', E_MPa: 68900, nu: 0.33, yield_MPa: 276, Sut_MPa: 310, density_t_mm3: 2.70e-9 },
  al_7075_t6: { name: 'Aluminum 7075-T6', lib: '7075-T6', E_MPa: 71700, nu: 0.33, yield_MPa: 503, Sut_MPa: 572, density_t_mm3: 2.81e-9 },
  ss_304: { name: 'Stainless Steel 304', lib: '304', E_MPa: 193000, nu: 0.29, yield_MPa: 205, Sut_MPa: 515, density_t_mm3: 8.0e-9 },   // numbers = materials.py (the library wins)
  steel_4130: { name: 'Steel 4130 (normalized)', lib: '4130', E_MPa: 205000, nu: 0.29, yield_MPa: 435, Sut_MPa: 670, density_t_mm3: 7.85e-9 },
  ti_6al_4v: { name: 'Titanium Ti-6Al-4V', lib: 'Ti-6Al-4V', E_MPa: 114000, nu: 0.34, yield_MPa: 910, Sut_MPa: 1000, density_t_mm3: 4.42e-9 },
};
const MAT_KEYS = ['E_MPa', 'nu', 'yield_MPa', 'density_t_mm3'];
const matOf = (p) => ({ name: p.name, E_MPa: p.E_MPa, nu: p.nu, yield_MPa: p.yield_MPa, density_t_mm3: p.density_t_mm3 });
// the server's material library (GET /api/materials), set by the page; null until it lands, so the built-ins list
let matLib = null;
export function setMaterialLibrary(list) {
  const ok = Array.isArray(list) ? list.filter((e) => e && typeof e.key === 'string' && e.key) : [];
  matLib = ok.length ? ok : null;
}
export const materialOf = (row) => presetMat(labelled(row));   // a row of the library as a setup's material
const labelled = (e) => ({ ...e, label: e.own ? e.name : e.family ? e.family.charAt(0).toUpperCase() + e.family.slice(1) : e.name || e.key });  // the New part form's label: the library's longest alias, first letter capitalised
// says what a body is made of. Nobody but the user, or the brief by a name the library knows, sets a material (contract.py no_material)
export const hasMaterial = (m) => (typeof m === 'string' ? !!m : Object.values(m || {}).some((v) => v != null && v !== ''));
// the one Preset list: the library entries when loaded, else the built-ins. value = key, label = name (or key)
export function presets() {
  // the library's short names ('6061-T6', 'A36') read as the New part form's ('Aluminum 6061-T6'): the built-in entry for the same material names it
  if (matLib) return matLib.map(labelled);
  return Object.entries(MATERIALS).map(([key, v]) => ({ ...v, key, label: v.name }));
}
// the setup material a picked preset writes: its numbers, plus Sut and Z strength when it has them
const presetMat = (p) => {
  if (p.material) return { name: p.own ? p.name : p.label || p.name, ...clone(p.material), ...(p.own ? { own: true, source: p.source, source_date: p.source_date, saved_by: p.saved_by } : {}) };   // one of the user's own, a rubber or a composite: every number it has (GET /api/materials)
  const m = matOf({ ...p, name: p.label || p.name || p.key });   // the Name field reads as the list entry that was picked
  if (p.brittle) { m.brittle = true; if (m.yield_MPa == null) delete m.yield_MPa; if (Number.isFinite(p.Suc_MPa)) m.Suc_MPa = p.Suc_MPa; }
  if (Number.isFinite(p.Sut_MPa)) m.Sut_MPa = p.Sut_MPa;
  if (Number.isFinite(p.z_strength_MPa)) m.z_strength_MPa = p.z_strength_MPa;
  return m;
};
// a preset matches within 1 % per property (a brief's E 69000 is still Aluminum 6061-T6's 68900)
const nearNum = (a, b) => typeof b === 'number' && Math.abs(a - b) <= Math.abs(a) * 0.01;
// the current preset: the entry named like the setup and with its numbers, else the first with its numbers, else custom
const presetOf = (m) => {
  const ps = presets(), nm = String(m.name ?? '').trim().toLowerCase();
  const numsOk = (p) => MAT_KEYS.every((f) => nearNum(p[f], m[f]));
  const byName = ps.find((p) => numsOk(p) && nm && [p.label, p.name, p.key].some((x) => String(x ?? '').trim().toLowerCase() === nm));
  return (byName || ps.find(numsOk))?.key ?? 'custom';
};

export const INSERTS = [
  ['fixed', 'Fixed Support', 'Supports'], ['displacement', 'Displacement', 'Supports'], ['cylindrical', 'Cylindrical Support', 'Supports'],
  ['remote_disp', 'Remote Displacement', 'Supports'],
  ['force', 'Force', 'Loads'], ['pressure', 'Pressure', 'Loads'], ['bearing', 'Bearing Load', 'Loads'], ['remote_force', 'Remote Force', 'Loads'],
  ['moment', 'Moment', 'Loads'], ['rotational', 'Rotational Velocity', 'Loads'],
  ['bonded', 'Bonded', 'Connections'], ['contact', 'Contact', 'Connections'], ['bolt', 'Bolt Pretension', 'Connections'], ['pin', 'Pin / Spring', 'Connections'],
  ['face_sizing', 'Face Sizing', 'Mesh'], ['mating_part', 'Mating Part', 'Geometry'], ['named_selection', 'Named Selection', 'Model'], ['probe', 'Probe', 'Solution', true], ['step', 'Load case', 'Loads'],
].map(([kind, label, group, unscoped = false]) => ({ kind, label, group, unscoped }));   // unscoped: a new item starts with no faces (its Scope asks), never with the faces picked for another item
const LABEL = { ...Object.fromEntries(INSERTS.map((i) => [i.kind, i.label])), joint: 'Force from the assembly' };
// a support's name: the saved one, else its kind's label (the Details Name field shows the same)
const bcName = (b) => b.name || LABEL[bcKind(b)];
// Plain-word line for each tool: shown as the ribbon tooltip and under the Details title.
export const PLAIN = {
  fixed: 'Holds faces fully still, like faces bolted or clamped to a frame',
  displacement: 'Moves or holds a face by a set distance in chosen directions',
  cylindrical: 'Holds a hole or shaft in radial, tangential or axial directions',
  remote_disp: 'Hold a face as if attached to a point',
  force: 'A push or pull of a set size, spread over the faces you pick',
  pressure: 'Fluid or gas pressure pushing on faces',
  bearing: 'Pin or shaft pushing on a hole',
  remote_force: 'A force applied at a point away from the part, carried in through faces',
  moment: 'A twist applied through faces',
  rotational: 'Spin the part about an axis at a set speed',
  bonded: 'Two bodies glued together, never separating',
  contact: 'Two bodies press on each other and can open or slide',
  bolt: 'A preloaded bolt clamping bodies together',
  pin: 'A pin through aligned holes carrying shear',
  face_sizing: 'Finer mesh on chosen faces',
  mating_part: 'Another body the part touches, loaded from its own STEP file',
  named_selection: 'A saved group of faces',
  probe: 'Reads one value (stress, displacement) at a place',
  step: 'A stage of the load history',
};
// says only which faces; how to choose them (3D click vs list, Apply) is explained once, where faces are chosen
const SCOPE_HINT = Object.fromEntries(Object.entries({
  fixed: 'the faces bolted or clamped to the frame',
  displacement: 'the faces that are held or moved',
  cylindrical: 'the hole or shaft faces',
  remote_disp: 'the faces that stay attached to the reference point',
  force: 'the faces the push or pull acts on,',
  pressure: 'the faces the pressure acts on,',
  bearing: 'the hole faces the pin or shaft pushes on,',
  remote_force: 'the faces that carry the force into the part',
  moment: 'the faces that carry the twist into the part',
  rotational: 'the body that spins',
}).map(([k, what]) => [k, `Choose ${what.replace(/,$/, '')}.`]));
const emptyScope = (r) => r == null || r === '' || (Array.isArray(r) ? !r.length : Array.isArray(r.faces) && !r.faces.length && Object.keys(r).length <= 1);
const scopeHint = (k, r, ctx) => (emptyScope(r) && SCOPE_HINT[k]
  ? { hint: !ctxHas3D(ctx) ? 'No 3D model yet: upload a STEP file first.' : SCOPE_HINT[k] } : {});

// ---------- defaults ----------
// the element size a body starts with: a 30th of its box's diagonal, and for a compact one no more than ten along a cube of its volume (a 30th would give that one about ten times the nodes of a plate or a bar). As estimate.py size
export const elementSize = (p) => (p?.bbox ? sig2(Math.max(Math.hypot(...p.bbox[1].map((v, i) => v - p.bbox[0][i])) / 30, Math.cbrt(p.volume_mm3 > 0 ? p.volume_mm3 : 0) / 10)) : 0);
export function defaultSetup(ctx = {}) {
  const size = elementSize(ctx.props) || 5;
  const material = ctx.briefMaterial ? materialOf(ctx.briefMaterial) : undefined;   // the library's row for the brief's material (server.py brief_material); not known: left for the user to choose
  return normalize({
    analysis: 'static', ...(material && { material }), mesh: { size_mm: size, refine: 1.5 },
    criteria: { stress_probe: 'vm_max', sf_required: ctx.brief?.sf_required ?? 1.5 },
    // the loads typed in the New part form show in the tree from the start; they only need faces
    bcs: [], loads: briefForces(ctx.brief?.load_cases).map((vector) => ({ type: 'distributed', region: null, vector })),
  });
}

export function normalize(setup) {
  const s = clone(setup || {});
  s.analysis ??= 'static';
  s.mesh ??= {};
  s.mesh.size_mm ??= 5; s.mesh.refine ??= 1.5;
  s.regions ??= {}; s.bcs ??= [];
  if (!s.steps) s.loads ??= [];
  s.steps?.forEach((st, i) => { if (!String(st.name ?? '').trim()) st.name = uniq('Load case', s.steps.map((x) => x.name)); });   // every load case has the name the outline and results show
  const noProbes = !s.probes; // default probes only for a setup that has none: a probe the user deleted must stay deleted after a reload
  s.probes ??= {};
  if (s.analysis === 'static') {
    if (noProbes) {
      s.probes.vm_max = { region: 'ALL', field: 'S', comp: 'mises', reduce: 'max' };
      s.probes.umax = { region: 'ALL', field: 'U', comp: 'umag', reduce: 'max' };
      s.convergence ??= { probes: ['vm_max', 'umax'], tol_pct: 5 }; // the safety factor's stress is mesh-checked too
      if (!hasMaterial(s.material) || s.material.yield_MPa > 0) s.criteria ??= { stress_probe: 'vm_max', sf_required: 1.5 }; // only for a fresh setup: a saved one without criteria must not gain one
    }
  }
  return s;
}

// a suppressed item stays in the draft and the tree but never reaches the engine, the checks or the saved setup
const live = (a) => (a || []).filter((x) => !x.suppressed);
// loads that act on the whole part or on a support, so without faces of their own
const faceless = (x) => ['centrifugal', 'gravity', 'move', 'base_accel'].includes(x.type) || (x.type === 'heat_power' && !!x.body);
// a support or face load still waiting for its face (remote, cylindrical and rotational ones are scoped otherwise) never reaches the engine (it rejects a scope-less one; the draft keeps it in ui)
const scoped = (a) => live(a).filter((x) => x.coupling || x.cyl || x.type === 'remote' || faceless(x) || !(x.region == null || (isObj(x.region) && x.region.faces && !x.region.faces.length)));
// Something is there to load the part before the run: a load of that step, or a bolt that is tightened
const preloads = (s) => !!s.preload?.loads?.length || (s.connections || []).some((c) => c.type === 'bolt' && !c.suppressed);
export function toEngine(setup) {
  const s = clone(setup);
  if (s.bcs) s.bcs = scoped(s.bcs);
  if (s.loads) s.loads = scoped(s.loads);
  if (s.connections) s.connections = live(s.connections);
  for (const st of s.steps || []) if (st.loads) st.loads = scoped(st.loads);
  const off = new Set((setup.bcs || []).filter((b) => b.suppressed && !s.bcs.some((x) => x.name === b.name)).map((b) => b.name)), stays = (l) => l.type !== 'move' || !off.has(l.support);   // a support that is off does not move either; it does again when it is back on
  if (off.size) { if (s.loads) s.loads = s.loads.filter(stays); for (const st of s.steps || []) if (st.loads) st.loads = st.loads.filter(stays); if (s.preload?.loads) s.preload.loads = s.preload.loads.filter(stays); }
  if (!preloads(s)) delete s.preload;
  for (const { item } of loadRefs(s)) delete item.defineBy;
  return s;
}

// ---------- item kinds / lookup ----------
const isZero = (v) => !v || v.every((x) => !x);
const bcKind = (b) => (b.coupling ? 'remote_disp' : b.cyl ? 'cylindrical' : [...(b.dofs || [])].sort().join() === '1,2,3' ? 'fixed' : 'displacement');
const loadKind = (l) => ({ distributed: 'force', force: 'force', pressure: 'pressure', bearing: 'bearing', centrifugal: 'rotational', joint: 'joint' }[l.type]
  ?? (l.type === 'remote' ? (isZero(l.force) && !isZero(l.moment) ? 'moment' : 'remote_force') : l.type));
// a force from the New part form still waiting for its face: its size and direction, so the label can say it carried over
const fromForm = (it, loadCases) => {
  const v = it.type === 'distributed' && !it.region && briefForces(loadCases).find((b) => String(b) === String(it.vector));
  return v ? v.flatMap((c, i) => (c ? [`${Math.abs(c)} N ${c < 0 ? '−' : '+'}${'XYZ'[i]}`] : [])).join(', ') : '';
};
// a force lying in the plane of every face it is on shears them: legitimate, but often a load typed in global axes landing on a face it was not meant to push
const shearNote = (it, s, ctx) => {
  const v = it.vector || [], r = typeof it.region === 'string' ? s.regions?.[it.region] : it.region, faces = r?.faces || [];
  const m = Math.hypot(...v), normals = faces.map((f) => ctx.faceNormal?.(f));
  if (!m || !faces.length || !normals.every((n) => n && Math.abs(n[0] * v[0] + n[1] * v[1] + n[2] * v[2]) < 0.1 * m)) return '';
  const one = faces.length === 1, n = normals[0], i = [0, 1, 2].find((a) => Math.abs(n[a]) > 0.99);
  return `Check the direction: this force runs along the ${one ? 'face' : 'faces'} (shear), it does not push into or pull off ${one ? 'it' : 'them'}.${one && i != null ? ` Face ${faces[0]} points ${n[i] < 0 ? '−' : '+'}${'XYZ'[i]}.` : ''}`;
};
const labelOf = (it, kind, loadCases) => {
  const from = fromForm(it, loadCases);
  if (from) return STATE_TEXT.briefNoFace(LABEL[kind], from);
  const base = kind === 'force' && it.type === 'force' ? 'Force (rigid)' : kind === 'force' && it.type === 'distributed' ? 'Force' : LABEL[kind];   // a distributed load is not a force
  return titled(base, it.name, LABEL[kind]);
};
const loadRefs = (s) => (s.steps
  ? s.steps.flatMap((st, j) => (st.loads || []).map((item, i) => ({ id: `step/${j}/load/${i}`, item, step: j, i })))
  : (s.loads || []).map((item, i) => ({ id: `load/${i}`, item, step: null, i })));
const vk = (l) => (['bearing', 'remote', 'joint'].includes(l.type) ? 'force' : 'vector');

export function getItem(s, id) {
  const p = id.split('/');
  switch (p[0]) {
    case 'bc': return s.bcs?.[p[1]];
    case 'load': return s.loads?.[p[1]];
    case 'step': return p[2] === 'load' ? s.steps?.[p[1]]?.loads?.[p[3]] : s.steps?.[p[1]];
    case 'conn': return s.connections?.[p[1]];
    case 'probe': return s.probes?.[p.slice(1).join('/')];
    case 'mesh': return p[1] === 'local' ? s.mesh?.local?.[p[2]] : undefined;
    case 'geometry': return p[1] === 'mp' ? s.mating_parts?.[p[2]] : undefined;
    case 'ns': return s.regions?.[p.slice(1).join('/')];
    default: return undefined;
  }
}
// [array, index] for array-held items
function slot(s, id) {
  const p = id.split('/');
  const a = p[0] === 'bc' ? s.bcs : p[0] === 'load' ? s.loads : p[0] === 'conn' ? s.connections
    : p[0] === 'step' ? (p[2] === 'load' ? s.steps?.[p[1]]?.loads : s.steps)
      : id.startsWith('mesh/local/') ? s.mesh?.local : id.startsWith('geometry/mp/') ? s.mating_parts : null;
  const i = Number(p[p.length - 1]);
  const idx = p[0] === 'step' && p[2] !== 'load' ? Number(p[1]) : i;
  return a && a[idx] ? [a, idx] : null;
}

// rewrite every region-name reference in place (fn(name) -> name)
function mapRefs(s, fn) {
  const w = (r) => (typeof r === 'string' ? fn(r)
    : isObj(r) ? Object.fromEntries(Object.entries(r).map(([k, v]) => [k, ['and', 'or', 'not'].includes(k) ? v.map(w) : v])) : r);
  for (const k in s.regions || {}) s.regions[k] = w(s.regions[k]);
  for (const b of s.bcs || []) if ('region' in b) b.region = w(b.region);
  for (const { item } of loadRefs(s)) if ('region' in item) item.region = w(item.region);
  for (const c of s.connections || []) for (const k of ['a', 'b', 'head', 'thread']) if (k in c) c[k] = w(c[k]);
  for (const p of Object.values(s.probes || {})) if ('region' in p) p.region = w(p.region);
  if (s.criteria?.exclude) s.criteria.exclude = s.criteria.exclude.map((x) => (isObj(x) && 'region' in x ? { ...x, region: w(x.region) } : w(x)));
  if (s.topology?.keep) s.topology.keep = s.topology.keep.map(w);
}

// ---------- scope text ----------
// the excluded regions of a run's SF as words: the engine's exclude_names, else names and inline regions as scope text (an inline region is a dict)
export function exNames(sf, setup) {
  return sf?.exclude_names?.map((x) => regionName(x, setup)) || (sf?.exclude || []).map((x) => (typeof x === 'string' ? regionName(x, setup) : scopeText(x)));
}

export function scopeText(r, setup) {
  if (r == null) return 'No selection';
  if (r.distance_mm != null) return `${scopeText(r.region, setup)} and ${r.distance_mm === 'auto' ? '0.4 wall thicknesses' : `${r.distance_mm} mm`} around it`;
  if (typeof r === 'string') return r === 'ALL' ? (hasMating(setup) ? 'Part only (mating parts not included)' : 'All bodies') : `Named Selection: ${r}`;
  if (r.faces) return !r.faces.length ? 'No selection' : r.faces.length === 1 ? `Face ${r.faces[0]}` : `${r.faces.length} Faces`;
  if (r.plane) return `Plane ${r.plane.axis} = ${r.plane.at}`;
  if (r.cylinder) return `Cylinder ${r.cylinder.axis}, r ${r.cylinder.radius}`;
  if (r.point) return `Point (${r.point.join(', ')})`;
  if (r.box) return 'Box';
  if (r.ellipse) return 'Ellipse';
  const k = ['and', 'or', 'not'].find((x) => r[x]);
  return k ? `${k.toUpperCase()} of ${r[k].length}` : 'Region';
}

// a probe's display name: the engine key (vm_max, push_root_vm) stays in its Details Name field, the tree and result rows read plain words
const PROBE_NAMES = { vm_max: 'Verdict stress', umax: 'Max displacement', tip_uz: 'Tip deflection', lowest_bf: 'Lowest positive buckling factor' };
const COMP_WORD = { mises: 'von Mises', umag: 'displacement', ux: 'X displacement', uy: 'Y displacement', uz: 'Z displacement', s1: 'max principal stress', s3: 'min principal stress', sxx: 'XX stress', syy: 'YY stress', szz: 'ZZ stress', sxy: 'XY stress', syz: 'YZ stress', szx: 'ZX stress' };
/** The highest von Mises stress somewhere: what a safety factor can be read from (contract.check_setup refuses any other). */
export const judges = (p) => p?.field === 'S' && p.comp === 'mises' && ['max', 'maxabs'].includes(p.reduce);
const RED_WORD = { max: 'Max', min: 'Min', mean: 'Average', maxabs: 'Max absolute', value: 'Value of' };
// an inserted probe (probe_N) keeps its number in the label, so two probes of one kind never read the same
// with criteria.exclude set, vm_max is the whole-region peak (excluded zones in), not the verdict stress: name it so
// the reduce word never repeats the component's first word: "max" + "max principal stress" reads "Peak max principal stress",
// not "Max max principal stress". Shared by the tree label and the Activity log sentence (probeLabel, probePhrase).
const probeReduce = (p) => {
  const red = RED_WORD[p.reduce] || 'Value of';
  return red.split(' ')[0].toLowerCase() === COMP_WORD[p.comp].split(' ')[0].toLowerCase() ? 'Peak' : red;
};
export const probeLabel = (n, p, setup) => (n === 'vm_max' && setup?.criteria?.exclude?.length ? vmPeakName(setup) : PROBE_NAMES[n]) || (isObj(p) && COMP_WORD[p.comp]
  ? `${/^probe_\d+$/.test(n) ? `Probe ${n.slice(6)} · ` : `${n} · `}${probeReduce(p)} ${COMP_WORD[p.comp]}${typeof p.region === 'string' && p.region !== 'ALL' ? ` · ${p.region}` : ''}` : n);

// a defined probe in a sentence (Activity log): "max von Mises in SHAFT_ALL"; null when the probe has no known component
export const probePhrase = (p) => (isObj(p) && COMP_WORD[p.comp] ? `${probeReduce(p).toLowerCase()} ${COMP_WORD[p.comp]}${typeof p.region === 'string' && p.region !== 'ALL' ? ` in ${p.region}` : ''}` : null);

// ---------- validate ----------
const COMPS ={ U: ['ux', 'uy', 'uz', 'umag'], S: ['sxx', 'syy', 'szz', 'sxy', 'syz', 'szx', 'mises', 's1', 's3'] };
const REDUCE = ['mean', 'max', 'min', 'maxabs', 'value'];

// a static setup with no Force, Pressure or load step would solve to zero load: name it, and the run buttons stay off until it is fixed
export function noLoadWhy(s) {
  return (s.analysis || 'static') === 'static' && !loadRefs(s).some((r) => !r.item.suppressed) ? 'No load defined: add a Force or Pressure before solving' : '';
}
// no unsuppressed support = rigid-body motion: the solve cannot start
export function noSupportWhy(s) {
  if (live(s.bcs).length || (s.analysis === 'modal' && s.modes >= 7)) return '';   // a free part rings too: its first six modes are the whole part moving
  // suppressed, not missing: lead with that cause
  const n = (s.bcs || []).filter((b) => b.suppressed).length;
  return n ? `${n > 1 ? 'Every support is' : 'The only support is'} suppressed, so nothing holds the part` : 'No supports: add a Fixed Support';
}
export function setSuppressed(setup, id, on) {
  const s = clone(setup), it = getItem(s, id);
  if (!it) return { setup: s };
  if (on) it.suppressed = true; else delete it.suppressed;
  return { setup: s };
}
export const canSuppress = (id) => /^(bc\/\d+|load\/\d+|step\/\d+\/load\/\d+|conn\/\d+)$/.test(id);
function validateFrame(s) {   // a frame (solve_frame) setup: the frame solver checks it fully; the Outline flags what is missing
  const out = [], fr = s.frame || {}, E = (nodeId, msg) => out.push({ nodeId, msg, level: 'error' });
  const nodes = isObj(fr.nodes) ? fr.nodes : {};
  if (!Object.keys(nodes).length || !(fr.members || []).length) E('frame', 'The frame has no nodes or members yet');
  if (!(fr.supports || []).length) E('analysis', 'No supports: the frame is not held');
  const loads = fr.steps ? fr.steps.flatMap((x) => x.loads || []) : fr.loads || [];
  if (!loads.length && !(fr.gravity || []).some((x) => x)) E('analysis', 'No loads: give a load or gravity');
  return out;
}
export function validate(setup, ctx = {}) {   // ctx: what the 3D view knows (the holes found in it); a check of the setup against the geometry runs here, with every other check, whenever either side changes
  const s = setup, out = [];
  if (s?.analysis === 'frame') return validateFrame(s);
  const E = (nodeId, msg, extra) => out.push({ nodeId, msg, level: 'error', ...extra });
  const Wn = (nodeId, msg) => out.push({ nodeId, msg, level: 'warn' });
  // advisory: said, never a Solve blocker (submit_job and the engine accept it with a warning: one rule for MCP, engine and console)
  const Adv = (nodeId, msg) => out.push({ nodeId, msg, level: 'warn', advisory: true });
  const an = s.analysis || 'static', stat = an === 'static', regs = s.regions || {}, closed = stat || (an === 'modal' && !!s.preload);   // closed: a static step comes first, so a contact closes and a support can turn
  const stepNames = (s.steps || []).map((x) => x.name);
  const reg = (id, r, what = 'Geometry') => {
    if (r == null || (isObj(r) && r.faces && !r.faces.length)) E(id, `No geometry selected (${what})`, { incomplete: true });
    else if (typeof r === 'string' && r !== 'ALL' && !(r in regs)) E(id, unknownRegion(r, regs));
  };
  const m = s.material || {};
  // field: the Details row key, so the error shows under that input (aria-invalid) when its node is open
  const made = hasMaterial(s.material);
  if (!made) E('material', 'Choose a material first', { incomplete: true });
  (s.mating_parts || []).forEach((p, i) => { if (!hasMaterial(p.material)) E(`geometry/mp/${i}`, `Choose a material for ${p.name} first`, { incomplete: true }); });
  if (made && !(m.E_MPa > 0)) E('material', 'Young\'s modulus must be > 0', { field: 'material.E_MPa' });
  if (made && !(m.nu >= 0 && m.nu < 0.5)) E('material', 'Poisson\'s ratio must be at least 0 and below 0.5', { field: 'material.nu' });
  if (m.yield_MPa != null && !(m.yield_MPa > 0)) E('material', 'Yield strength must be > 0', { field: 'material.yield_MPa' });
  if (made && an === 'modal' && !(m.density_t_mm3 > 0)) E('material', 'Modal analysis needs a density', { field: 'material.density_t_mm3' });
  if (!['static', 'modal', 'buckle'].includes(an)) E('analysis', `Unknown analysis "${an}"`);
  if (an === 'modal' && !(s.modes > 0)) E('analysis', 'Number of modes must be > 0');
  if (an === 'buckle' && !(s.buckle > 0)) E('analysis', 'Number of buckling modes must be > 0');
  const me = s.mesh || {};
  if (!(me.size_mm > 0)) E('mesh', 'Element size must be > 0');
  if (me.refine != null && !(me.refine > 1)) E('mesh', 'Refinement factor must be > 1');
  if (me.curvature_pts > 0 && me.curvature_pts < 16) Wn('mesh', 'curvature_pts between 1 and 15 gives the same mesh on both levels (use 0 or >= 16)');
  (me.local || []).forEach((l, i) => {
    if (!l.faces?.length && !l.box) E(`mesh/local/${i}`, 'No geometry selected (Face Sizing)', { incomplete: true });
    if (!(l.size_mm > 0)) E(`mesh/local/${i}`, 'Element size must be > 0');
  });
  if (noSupportWhy(s)) {
    // every support is suppressed (not missing): say so and offer Unsuppress on the first one
    const off = (s.bcs || []).findIndex((b) => b.suppressed);
    if (off >= 0) E('analysis', `${noSupportWhy(s)}. Unsuppress it or add another Fixed Support`, { incomplete: true, unsuppress: `bc/${off}` });
    else E('analysis', `No supports: the part is not held. Pick the faces it is bolted or clamped to and add a Fixed Support${s.analysis === 'modal' ? ', or ask for 7 modes or more to see how the free part vibrates' : ''}`, { incomplete: true });
  }
  (s.bcs || []).forEach((b, i) => {
    if (b.suppressed) return;
    const id = `bc/${i}`;
    reg(id, b.region, STATE_TEXT.noFace(b.name || 'Support'));
    const dofs = b.dofs || [];
    if (!dofs.length || dofs.some((d) => !Number.isInteger(d) || d < 1 || d > (b.coupling ? 6 : 3))) E(id, 'Invalid degrees of freedom');
    if (b.coupling && b.cyl) E(id, 'Cylindrical system cannot be combined with a remote displacement');
    if (b.coupling && !closed) E(id, 'Remote Displacement needs a static analysis');
  });
  // a second Fixed Support on a face that already has one is usually a mis-click: warn and name the first one (its Select button jumps there)
  const fixedAt = {};
  (s.bcs || []).forEach((b, i) => {
    const faces = b.suppressed || bcKind(b) !== 'fixed' ? [] : isObj(b.region) ? b.region.faces || [] : typeof b.region === 'string' ? regs[b.region]?.faces || [] : [];
    for (const f of faces) {
      if (fixedAt[f] != null) { out.push({ nodeId: `bc/${i}`, msg: `Face ${f} already has a Fixed Support`, level: 'warn', other: `bc/${fixedAt[f]}` }); break; }
      fixedAt[f] = i;
    }
  });
  const lr = loadRefs(s).filter((r) => !r.item.suppressed);
  if (s.steps && (s.loads || []).length) E('settings', 'Use either loads or load cases, not both');
  if (s.steps && !stat) E('settings', 'Load cases need a static analysis');
  if (stepNames.some((n, i) => !n || stepNames.indexOf(n) !== i)) E('settings', 'Load case names must be unique and not empty');
  if (an === 'buckle' && !lr.length) E('analysis', 'Buckling needs at least one load', { incomplete: true });
  // a zero load in a step the fatigue tool reads as its rest state is deliberate (unloaded reference), not a missing input
  const restStep = (st) => st != null && (s.fatigue?.steps || []).includes(s.steps?.[st]?.name);
  // an empty load case would solve with nothing on the part: it is a gap until it has a load or is deleted
  (s.steps || []).forEach((x, j) => { if (!(x.loads || []).length && !restStep(j)) Wn(`step/${j}`, STATE_TEXT.emptyCase(x.name)); });
  for (const { id, item: l, step } of lr) {
    if (l.type === 'centrifugal') {
      if (!stat) E(id, 'Rotational Velocity needs a static analysis');
      if (!(num(l.rpm) || num(l.omega_rad_s))) E(id, 'Rotational speed missing');
      if (hasMaterial(s.material) && !(m.density_t_mm3 > 0)) E(id, 'Rotational Velocity needs a material density');
      continue;
    }
    if (faceless(l)) continue;
    reg(id, l.region, STATE_TEXT.noFace(`${(s.steps || []).length > 1 && step != null && s.steps[step] ? `${s.steps[step].name}, ` : ''}${l.name || 'Load'}`));
    if (l.type === 'remote' && !stat) E(id, 'Remote loads need a static analysis');
    if (an === 'modal') Wn(id, 'Loads are ignored in a modal analysis');
    if (l.type === 'pressure' ? !l.p_MPa : isZero(l[vk(l)]) && !(['remote', 'joint'].includes(l.type) && !isZero(l.moment))) { if (!restStep(step)) Wn(id, 'Load is zero: enter a value in any X, Y or Z box (a minus sign reverses the direction). For several load cases, use Analysis Settings > Add load case'); }
  }
  const nl = noLoadWhy(s); if (nl) Wn('analysis', nl);
  const names = (arr) => arr.map((x) => x.name);
  const dup = (arr) => names(arr).some((n, i) => names(arr).indexOf(n) !== i);
  const conns = s.connections || [];
  if (dup(conns)) E('connections', 'Connection names must be unique');
  if (dup(s.mating_parts || [])) E('geometry', 'Mating Part names must be unique');
  conns.forEach((c, i) => {
    if (c.suppressed) return;
    const id = `conn/${i}`;
    if (c.type !== 'bonded' && !closed) E(id, `${c.type} needs a static analysis (only Bonded is allowed here)`);
    if (c.type === 'bolt') {
      // an unset face names the bolt and the face (the solve is blocked by it), not a generic geometry message (UX-172)
      for (const [k, f] of [['head', 'Head'], ['thread', 'Thread']]) {
        if (c[k] == null || (isObj(c[k]) && c[k].faces && !c[k].faces.length)) E(id, `${c.name || 'Bolt'} needs its ${f} face picked: select it in the outline under Connections and use the face pick list or click the face in the viewer`, { incomplete: true });
        else reg(id, c[k], f);
      }
      const fit = boltHoleFit(c, s, ctx);   // the bolt's diameter against the hole its faces belong to (UX-354): one rule, the Diameter row and Needs attention both read it
      if (fit.bad) Adv(id, fit.text);
      // the same face under both rows is not a bolt: the head presses one face, the thread grips another
      const hf = c.head?.faces, tf = c.thread?.faces;
      if (hf?.length && tf?.length && hf.some((f) => tf.includes(f))) E(id, `${c.name || 'Bolt'}: Head and Thread share a face. Pick a different face for one of them (the head's seat face, the thread's hole wall or far end)`);
      if (!(c.d_mm > 0)) E(id, 'Bolt diameter missing');
      for (const k of ['head_mm', 'nut_mm']) { const w = tooSmall(c, k, fit).warn; if (w) E(id, w); }
      if (!num(c.preload_N)) E(id, 'Preload missing');
    } else { reg(id, c.a, 'Scope A'); reg(id, c.b, 'Scope B'); }
    if (c.type === 'pin' && !(c.dofs || []).length) E(id, 'Pin needs at least one DOF');
  });
  // a load on a face that a support already holds in X, Y and Z goes straight into the support
  const faces = (r) => (typeof r === 'string' ? regs[r]?.faces : r?.faces) || [];
  const held = new Set((s.bcs || []).filter((b) => !b.coupling && b.dofs?.length === 3).flatMap((b) => faces(b.region)));
  for (const { id, item: l } of lr) {
    if (faces(l.region).some((f) => held.has(f))) Wn(id, `${l.name || 'A load'} is on a face that a support also holds fixed: the force on that face does nothing. Remove that face from the load.`);
  }
  const probes = s.probes || {};
  const defined =(p) => p in probes || (an === 'modal' && /^f\d+$/.test(p)) || (an === 'buckle' && /^bf\d+$/.test(p));
  for (const [n, p] of Object.entries(probes)) {
    const id = `probe/${n}`;
    if (p.field === 'F' || p.field === 'BF') {
      if (stat) E(id, 'Frequency/buckling probes need a modal/buckle analysis');
      if (!(p.mode > 0)) E(id, 'Mode number missing');
      continue;
    }
    if (!stat) E(id, 'Only mode probes are allowed in modal/buckle');
    if (!COMPS[p.field]) E(id, 'Field must be U or S');
    else if (!COMPS[p.field].includes(p.comp)) E(id, 'Invalid component');
    if (!REDUCE.includes(p.reduce)) E(id, 'Invalid reduction');
    reg(id, p.region, 'Scope');
    // a probe that measures exactly what an earlier one does (same scope, field, component, reduction and step) adds nothing:
    // say so (advisory, never a Solve blocker), with a jump to the probe it repeats
    const same = p.region != null && Object.entries(probes).find(([m, q]) => m !== n && q.field === p.field && JSON.stringify([q.region, q.comp, q.reduce, q.step ?? '']) === JSON.stringify([p.region, p.comp, p.reduce, p.step ?? '']));
    // the verdict is the probe criteria.stress_probe names (its role), not a probe whose key happens to be vm_max
    const sameVerdict = !!same && s.criteria?.stress_probe === same[0];
    if (same && Object.keys(probes).indexOf(same[0]) < Object.keys(probes).indexOf(n)) out.push({ nodeId: id, msg: `Measures the same as probe ${same[0]}${sameVerdict ? ' (the Verdict stress)' : ''}: change its Scope, Component or Reduce, or delete it`, level: 'warn', advisory: true, verdict: sameVerdict, other: `probe/${same[0]}` });
    if (p.step && !stepNames.includes(p.step) && !(p.step === 'preload' && conns.some((c) => c.type === 'bolt'))) E(id, `Unknown load case "${p.step}"`);
  }
  for (const p of s.convergence?.probes || []) if (!defined(p)) E('convergence', `Probe "${p}" is not defined`);
  if (s.convergence && 'tol_pct' in s.convergence && !(s.convergence.tol_pct > 0)) E('convergence', 'Tolerance must be > 0');
  for (const c of s.checks || []) if (!defined(c.probe)) E('analysis', `Check probe "${c.probe}" is not defined`);
  // a buckle run's criteria is {buckle_required} only (engine.validate's rule)
  if (s.criteria && an === 'buckle') {
    const extra = Object.keys(s.criteria).filter((k) => k !== 'buckle_required');
    if (extra.length) E('criteria', `Criteria for a buckling analysis take only buckle_required (got ${extra.join(', ')})`);
    if (!(typeof s.criteria.buckle_required === 'number' && s.criteria.buckle_required > 0)) E('criteria', 'Required buckling factor must be a number > 0');
  } else if (s.criteria && an === 'modal') {   // {keep_away} only (contract.check_setup)
    const L = s.criteria.keep_away, extra = Object.keys(s.criteria).filter((k) => k !== 'keep_away');
    if (extra.length) E('criteria', `Criteria for natural frequencies take only keep_away (got ${extra.join(', ')})`);
    if (!Array.isArray(L) || !L.length || !L.every((x) => x?.hz > 0 && x.pct > 0 && x.pct < 100)) E('criteria', 'A frequency to stay away from needs a value above 0 Hz and a distance between 0 and 100 %');
  } else if (s.criteria) {
    const c = s.criteria;
    if (!stat) E('criteria', 'Safety factor needs a static analysis');
    if (made && m.yield_MPa == null) E('criteria', 'Safety factor needs a material yield strength');
    if (!defined(c.stress_probe)) E('criteria', `Stress probe "${c.stress_probe ?? ''}" is not defined`);
    else if (stat && s.convergence && !(s.convergence.probes || []).includes(c.stress_probe)) Adv('criteria', `The safety factor is not mesh-checked: its stress probe "${probeLabel(c.stress_probe, s.probes?.[c.stress_probe], s)}" is not one of the Convergence probes. Add it to Convergence to check it.`); // said before the solve, not only in the results
    for (const x of c.exclude || []) if (typeof x === 'string' && !(x in regs)) E('criteria', unknownRegion(x, regs));
  }
  if (s.fatigue) {
    const f = s.fatigue, st = f.steps ?? stepNames;
    if (!stat) E('fatigue', 'Fatigue needs a static analysis');
    if (st.length < 2) E('fatigue', 'Fatigue needs at least 2 load cases');
    for (const n of st) if (!stepNames.includes(n)) E('fatigue', `Unknown load case "${n}"`);
    if (!(f.Sf_MPa > 0) || !(f.Sut_MPa > 0)) E('fatigue', 'Sf and Sut must be > 0');
  }
  for (const [n, r] of Object.entries(regs)) {
    const refs = [];
    const walk = (x) => { if (typeof x === 'string') refs.push(x); else if (isObj(x)) for (const k of ['and', 'or', 'not']) (x[k] || []).forEach(walk); };
    walk(r);
    for (const x of refs) if (x !== 'ALL' && !(x in regs)) E(`ns/${n}`, unknownRegion(x, regs));
    if (isObj(r) && r.faces && !r.faces.length) Wn(`ns/${n}`, 'Named Selection has no faces');
    if (isObj(r) && r.body && r.body !== '*' && !(s.mating_parts || []).some((m) => m.name === r.body)) E(`ns/${n}`, `Unknown body "${r.body}"`);
  }
  return out;
}

// ---------- rows ----------
const R = (key, label, type, value, x = {}) => ({ key, label, type, value, ...x });
const O = (arr) => arr.map((v) => (Array.isArray(v) ? { value: v[0], label: v[1] } : { value: v, label: String(v) }));
const DIRS = { '+X': [1, 0, 0], '-X': [-1, 0, 0], '+Y': [0, 1, 0], '-Y': [0, -1, 0], '+Z': [0, 0, 1], '-Z': [0, 0, -1] };
// the load direction is asked one way everywhere (UX-998): the New part form and the part page's Force card build their select from this list and this builder
const LOAD_DIRS = [['-Z', '−Z (down)'], ['+Z', '+Z (up)'], ['-X', '−X'], ['+X', '+X'], ['-Y', '−Y'], ['+Y', '+Y']];
const dirChoices = (lead = [], tail = []) => [...lead, ...LOAD_DIRS.map(([v, l]) => [v, `${l} · ${dirComponents(v)}`]), ...tail].map(([value, label]) => ({ value, label }));
const mag = (v) => Math.hypot(...(v || [0, 0, 0]));
const dirOf = (v) => {
  const m = mag(v);
  return Object.keys(DIRS).find((k) => DIRS[k].every((u, i) => Math.abs(v[i] - u * m) <= 1e-9 * m)) ?? 'custom';
};
const DOF3 = [[1, 'X'], [2, 'Y'], [3, 'Z']], DOF6 = [...DOF3, [4, 'RotX'], [5, 'RotY'], [6, 'RotZ']];
// the bolt's diameter against the round hole its Head or Thread face belongs to: both numbers, never one alone (UX-306, UX-959)
const lenTxt = (mm, ctx) => ctx.lenText?.(mm) ?? `${+Number(mm).toPrecision(4)} mm`;
export function boltHoleFit(it, s, ctx = {}) {
  const fc = (r) => (typeof r === 'string' ? s.regions?.[r]?.faces : r?.faces) || [];
  // a bolt added from a hole (or made in the JSON) names its ends by geometry (a plane and a cylinder about the hole's axis), not by face ids: the hole is then the one on that axis
  const onAxis = (r, hs) => { const reg = typeof r === 'string' ? s.regions?.[r] : r, cyl = [reg, ...(reg?.and || [])].map((x) => x?.cylinder).find(Boolean);
    return cyl && hs.find((h) => h.axis === cyl.axis && Array.isArray(h.center) && Array.isArray(cyl.center) && [0, 1, 2].every((i) => i === { x: 0, y: 1, z: 2 }[cyl.axis] || Math.abs(h.center[i] - cyl.center[i]) <= Math.max(0.1, 0.05 * h.d_mm))); };
  const holes = ctx.holes || [], hole = holes.find((h) => fc(it.thread).includes(h.id)) || holes.find((h) => fc(it.head).includes(h.id)) || onAxis(it.thread, holes) || onAxis(it.head, holes);   // the thread face is the hole's own wall, so it decides first
  if (!hole || !(it.d_mm > 0) || !(hole.d_mm > 0)) return { hole: null, bad: false, text: '' };
  const b = lenTxt(it.d_mm, ctx), h = hole.d_txt || lenTxt(hole.d_mm, ctx);
  if (hole.d_mm < it.d_mm && !it.threaded) return { hole, bad: true, text: `Bolt Ø ${b} does not fit the picked hole (Ø ${h}, Face ${hole.id}): the hole is smaller than the bolt. If it has a thread, tick The hole has a thread.` };
  if (hole.d_mm > it.d_mm * 1.3) return { hole, bad: true, text: `Bolt Ø ${b} is much smaller than the picked hole (Ø ${h}, Face ${hole.id}): it would rattle. Pick a larger bolt or another hole.` };
  return { hole, bad: false, text: `Bolt Ø ${b} in the picked hole Ø ${h} (Face ${hole.id}): it fits.` };
}
const endKind = (r, s, ctx) => { const reg = typeof r === 'string' ? s.regions?.[r] : r; return reg?.faces?.length ? (reg.faces.some((f) => ctx.faceNormal?.(f, reg.body)) ? 'ring' : 'wall') : reg?.and?.[1]?.box ? (reg.and[0].plane ? 'ring' : reg.and[0].cylinder ? 'wall' : '') : ''; };   // of a bolt end (and: a click on an added part, mateFaceOf): a flat face is picked, or nothing but the wall of a hole
const tooSmall = (it, key, fit) => (it[key] > 0 && it[key] <= Math.max(it.d_mm || 0, fit.hole?.d_mm || 0) ? { warn: `The ${key === 'head_mm' ? 'head' : 'nut'} must be wider than the bolt and its hole, or it falls through.` } : {});
const nutOn = (it, ctx) => it.nut || ctx.nutEnd || 'ring';   // nutEnd: contract.NUT_END of the engine
// how the bolt is held, in one sentence: what the last check found on the mesh (engine: bolts_held), else what the picked faces say
export function boltHeld(it, s, ctx = {}) {
  if (ctx.boltsHeld?.[it.name]) return ctx.boltsHeld[it.name].replace(/^The bolt '.*?' is/, 'This bolt is');
  const h = endKind(it.head, s, ctx), n = endKind(it.thread, s, ctx), unsure = ' If its hole is narrower than the bolt or ends inside the part, the wall of the hole holds it, as a thread does. Check says which.';
  if (!h || !n) return '';
  if (n === 'wall' && it.threaded) return 'This bolt is held on the flat ring under its head and on the wall of its threaded hole.';
  if (n === 'wall' && nutOn(it, ctx) === 'wall') return `This bolt is held on the flat ring under its head and, at its nut end, on the wall of its hole.${h === 'wall' ? unsure : ''}`;
  return `This bolt is held on the flat ring under its head and on the flat ring under its nut.${h === 'wall' || n === 'wall' ? unsure : ''}`;
}
const scopeRow = (key, label, val, s, extra = {}) => R(key, label, 'scope', val ?? null, { options: Object.keys(s.regions || {}), ...extra });
// Add load case makes a NEW, separate case: it says so, so it is not mistaken for "add a load to the current case" (UX-903)
const ADD_CASE = { id: 'add-step', label: ACTIONS.addCase, hint: 'Makes a new, separate load case (a second set of loads). To put another load in the current case, add a force to it.' };
// the brief's requirements, editable on the part page (UX-777, UX-478): saved to the brief, like material and process on the Materials page
const requirementsGroup = (ctx) => GR('Requirements (from the brief)', [R('brief.sf_required', 'Required safety factor (ratio, no unit)', 'num', ctx.brief?.sf_required ?? null, { hint: 'The safety factor the part must reach. Saved with the brief; 1 or more, default 1.5. Material and process are on the Materials page.' })]);
const GR = (t, rows) => ({ title: t, rows });
const ITEM_ACTIONS = [{ id: 'duplicate', label: 'Duplicate' }, { id: 'delete', label: 'Delete' }];
// names of the connections that touch a body (a connection's regions name the body they sit on)
const connNames = (s, body) => (s.connections || []).filter((c) => ['a', 'b', 'head', 'thread'].some((k) => { const r = typeof c?.[k] === 'string' ? s.regions?.[c[k]] : c?.[k]; return (r?.body || r?.and?.find?.((x) => x?.body)?.body) === body; })).map((c) => c.name || 'unnamed').join(', ');

function vecRows(it, key, label) {
  const v = it[key] || [0, 0, 0], by = it.defineBy === 'vector' ? 'vector' : 'components';
  return [R('defineBy', 'Define By', 'select', by, { options: O(['components', 'vector']), hint: by === 'vector' ? 'Give one size, then pick the direction it points.' : 'Give the X, Y and Z parts of the force.' }),
    ...(by === 'vector'
      ? [R('magnitude', 'Magnitude', 'num', mag(v), { unit: 'force' }), R('direction', 'Direction', 'select', dirOf(v), { options: dirChoices([], [['custom', 'Custom components']]) })]
      : [R('vector', label, 'vec3', v, { unit: 'force', hint: 'Negative values point toward −X, −Y or −Z.' })])];
}

// Client copy of the engine's region test (engine.py rg()), for the 3D highlight: (x, y, z) => inside the region.
// ponytail: tested on viewer vertices, not FE nodes; "body" is ignored (the viewer shows the one Part); "faces" and "point"
// inside and/or/not select nothing; tolerance floor 1e-4 mm for float32 vertices. Exact version = server side on mesh nodes.
export function regionPred(spec, regions = {}, diag = 0, depth = 0) {
  const none = () => false, AX = { x: 0, y: 1, z: 2 };
  if (depth > 8) return none;
  if (typeof spec === 'string') return spec === 'ALL' ? () => true : regionPred(regions[spec], regions, diag, depth + 1);
  if (!spec || typeof spec !== 'object') return none;
  const k = Object.keys(spec).find((x) => x !== 'tol' && x !== 'body'), v = spec[k], t = spec.tol, tl = Math.max(t ?? 1e-6 * diag, 1e-4);
  if (k === 'plane') return (p) => Math.abs(p[AX[v.axis]] - v.at) <= tl;
  if (k === 'cylinder' || k === 'ellipse') {
    const a = AX[v.axis], [u, w] = [0, 1, 2].filter((i) => i !== a), c = k === 'cylinder' ? v.center : [...v.center, 0];
    const [cu, cw] = k === 'cylinder' ? [c[u], c[w]] : [c[0], c[1]];
    if (k === 'cylinder') return (p) => { const d = Math.hypot(p[u] - cu, p[w] - cw); return v.inside ? d <= v.radius + tl : Math.abs(d - v.radius) <= Math.max(t ?? 2e-3 * v.radius, 1e-4); };
    return (p) => Math.abs(((p[u] - cu) / v.a) ** 2 + ((p[w] - cw) / v.b) ** 2 - 1) <= (t ?? 1e-4);
  }
  if (k === 'box') return (p) => Object.entries(v).every(([ax, [lo, hi]]) => p[AX[ax]] >= lo - tl && p[AX[ax]] <= hi + tl);
  if (k === 'and' || k === 'or' || k === 'not') {
    const ps = (v || []).map((s) => regionPred(s, regions, diag, depth + 1));
    return k === 'and' ? (p) => ps.every((f) => f(p)) : k === 'or' ? (p) => ps.some((f) => f(p)) : (p) => !ps.some((f) => f(p));
  }
  return none;
}

const fmt = (x) => (x == null ? '' : String(x));

// the equilibrium step to report: the one the verdict used (sf.at.step), else the most loaded one; the last step can be an unloaded rest step
function eqStep(eqs, r) {
  const ks = Object.keys(eqs || {}), mag = (k) => Math.hypot(...(eqs[k]?.applied_force || [0]));
  return ks.includes(r?.sf?.at?.step) ? r.sf.at.step : ks.reduce((a, b) => (mag(b) >= mag(a) ? b : a), ks[0]); // ties: the last step
}

// numbers of the last solve (results.json) for the node; empty when there are none yet
// numbers stay numbers (unit kind + 4 significant figures, shown in the display units); words stay text
// what a coarse-to-fine change means for the reader: within the setup's tolerance (the engine's default when none is set) or not
const changeHint = (chg, tol = 2) => (typeof chg !== 'number' ? undefined
  : Math.abs(chg) < tol ? `Within the ${tol} % limit: settled, nothing to do.` : `Over the ${tol} % limit: not settled, see Convergence.`);
function outRows(s, id, r, geom, sample) {
  // a sample bar pass is no verdict on the user's part; a fail stays FAIL
  const verdict = (p, own = false) => (p == null ? null : !p && (own || !unproven(r)) ? 'FAIL' : sample ? 'Your part: not checked' : r?.coarseOnly ? 'Not proven: quick solve on the coarse mesh only' : unproven(r) ? notProvenLine(stopOf(r)) : 'PASS');   // a pass on a mesh that has not converged is not a verdict (header and report say Not proven)
  const num = (v) => (typeof v === 'number' && isFinite(v) ? v : null);
  const SF_ = (k, l, v) => (num(v) == null ? null : R('out.' + k, l, 'readonly', v, { sig: 3 })); // safety factors: 3 significant figures, as header, home and report show them
  const R_ = (k, l, v, unit, hint) => (v == null ? null : R('out.' + k, l, 'readonly', v, { ...(typeof v === 'string' ? {} : { unit, sig: 4 }), ...(hint ? { hint } : {}) }));
  const V_ = (k, l, a, unit) => (Array.isArray(a) && a.length === 3 ? R('out.' + k, l, 'vec3', a, { unit, sig: 4, readonly: true }) : null);
  const lv = r?.levels || {}, f = r?.fatigue, sf = r?.sf, p = id.split('/');
  const PF = (k) => ({ U: 'len', S: 'stress' }[s.probes?.[k]?.field]);
  const eqs = lv.fine?.equilibrium || lv.coarse?.equilibrium, ek = eqStep(eqs, r), eq = eqs?.[ek];
  const conns = (lv.fine || lv.coarse)?.connections || {}, tagK = eqs && Object.keys(eqs).length > 1 ? ` (${ek})` : '';
  // the reaction moment about the held nodes' centroid (the moment the supports carry), with that point; an older run recorded it
  // about the origin only, and the row says so. An all-zero reaction on a loaded part means the run did not record it: never a measured 0
  const reactRows = (q, tl, tg, Rr, Vv) => {
    const zero = (v) => Array.isArray(v) && v.every((x) => !Number(x)), atP = Array.isArray(q?.reaction_moment_at_point) && Array.isArray(q?.reaction_point);
    const lm = `Reaction moment${tl}${tg}, about ${atP ? "the supports' centroid" : 'the origin (0, 0, 0)'}`;
    const rf = zero(q?.reaction_force) ? Rr('rf', `Reaction force${tl}${tg}`, 'not recorded for this run') : Vv('rf', `Reaction force${tl}${tg}`, q?.reaction_force, 'force');
    if (rf && !zero(q?.reaction_force)) rf.hint = 'What the support pushes back with: opposite in sign to the load.';
    return [rf,
      zero(q?.reaction_moment) && zero(q?.reaction_force) ? Rr('rm', lm, 'not recorded for this run') : Vv('rm', lm, atP ? q.reaction_moment_at_point : q?.reaction_moment, 'moment'),
      atP ? Vv('rp', "Supports' centroid (moment taken about)", q.reaction_point, 'len') : null];
  };
  let rows = [];
  if (p[0] === 'probe') {
    const k = p.slice(1).join('/');
    rows = [R_('coarse', 'Coarse mesh', num(lv.coarse?.probes?.[k]), PF(k)), R_('fine', 'Fine mesh', num(lv.fine?.probes?.[k]), PF(k)), R_('chg', 'Change coarse to fine %', num(r.change_pct?.[k]), undefined, changeHint(r.change_pct?.[k], s.convergence?.tol_pct))];
  } else if (p[0] === 'bc' && p.length === 2) {
    // a support's Details shows the reaction of the last solve; the run records one total for all supports, so with several it says so
    const onB = (s.bcs || []).filter((b) => !b.suppressed), on = onB.length, tl = on > 1 ? ', all supports together' : on === 1 ? ` at ${bcName(onB[0])}` : '';
    rows = reactRows(eq, tl, tagK, R_, V_);
  } else if (id === 'result/sf' || id === 'criteria') {
    rows = sf ? [R_('yours', 'Your part safety factor', sample ? 'Not checked' : null), SF_('sf', 'Safety factor (ratio, no unit)', sample ? null : sf.value), R_('req', 'Required', sample ? null : num(sf.required)), R_('pass', 'Result', verdict(sf.pass)), R_('str', 'Verdict stress', num(sf.stress_MPa), 'stress', 'The highest stress found in the part (von Mises, left out the zones you excluded). The safety factor is the material yield strength divided by this number.'), V_('at', 'Verdict stress at', sf.at?.xyz, 'len')] : [];
  } else if (id === 'result/fatigue_n' || id === 'fatigue') {
    rows = f ? [SF_('n', 'Minimum fatigue factor (ratio, no unit)', f.n_min), R_('req', 'Required', num(f.required)), R_('pass', 'Result', verdict(f.pass)), R_('sa', 'Alternating stress', num(f.sa_MPa), 'stress'), R_('sm', 'Mean stress', num(f.sm_MPa), 'stress'), V_('at', 'Worst point', f.xyz, 'len')] : [];
  } else if (id === 'convergence') {
    // per level: nodes, elements and each probe's value, then the change and the limit it is judged against
    // change_pct key "verdict": the engine judged the verdict stress (criteria.exclude left out), read from levels.<tag>.stress
    const pn = (k) => (k === 'verdict' ? 'Verdict stress' : probeLabel(k, s.probes?.[k], s)), pv = (L, k) => (k === 'verdict' ? lv[L]?.stress : k === 'lowest_bf' ? lv[L]?.buckle?.factor : lv[L]?.probes?.[k]);
    const tol = num(s.convergence?.tol_pct), lvl = (L, n) => [R_(`n${L}`, `${n} mesh: nodes`, lv[L]?.nodes == null ? null : cnt(lv[L].nodes)), R_(`e${L}`, `${n} mesh: elements`, lv[L]?.elements == null ? null : cnt(lv[L].elements)),
      R_(`q${L}`, `${n} mesh: worst element quality (1 = regular, 0 = flat, under 0 = inverted)`, lv[L]?.mesh_quality?.quality_min ?? null),
      R_(`w${L}`, `${n} mesh: elements through thinnest DFM wall`, lv[L]?.mesh_quality?.wall_elements == null ? null : lv[L].mesh_quality.thin_wall ? `${lv[L].mesh_quality.wall_elements} (thin: under 3)` : lv[L].mesh_quality.wall_elements),
      ...Object.keys(r.change_pct || {}).map((k) => R_(`${L}_${k}`, `${n} mesh: ${pn(k)}`, num(pv(L, k)), k === 'verdict' ? 'stress' : PF(k)))];
    rows = r.coarseOnly ? [] : [R_('conv', 'Converged', r.edge_open ? 'not at the contact edge' : r.converged ? 'yes' : 'no'), ...lvl('coarse', 'Coarse'), ...lvl('fine', 'Fine'),
      ...Object.entries(r.change_pct || {}).map(([k, v]) => R_('c' + k, `Change in ${pn(k)} %`, num(v) == null ? null : Math.round(v * 100) / 100)),
      R_('tol', 'Limit %', tol),
      unbalanced(r) ? R_('fix', 'To balance', unbalanced(r)) : unproven(r) ? R_('fix', 'To converge', 'The answer still changes when the model is cut into finer pieces. Make the pieces smaller (Mesh > Element size), or make them smaller only at the spot with the highest stress (add a Face Sizing there). If a finer mesh still fails, the peak sits at a sharp inside corner or a tiny contact: round the corner (add a fillet) or spread the force over a bigger face.') : null];
  } else if (id === 'solution' || id === 'solinfo') {
    rows = [R_('nc', 'Nodes, coarse mesh', lv.coarse?.nodes == null ? null : cnt(lv.coarse.nodes)), R_('nf', 'Nodes, fine mesh', lv.fine?.nodes == null ? null : cnt(lv.fine.nodes)), R_('yours', 'Your part safety factor', sample && sf ? 'Not checked' : null), SF_('sf', 'Safety factor (ratio, no unit)', sample ? null : sf?.value), R_('req', 'Required safety factor', sample ? null : num(sf?.required)), R_('geom', 'Safety factor is for', sf && !sample ? geom : null), SF_('fat', 'Fatigue factor (ratio, no unit)', f?.n_min),
      R_('conv', 'Converged', r.converged == null ? null : r.edge_open ? 'not at the contact edge' : r.converged ? 'yes' : 'no'), R_('pass', 'Overall', r.pass == null ? null : unlimited(r) ? unjudged(r).word : isNotProven(r) && openWords(r) ? notProvenLine(stopOf(r)) : verdict(r.pass || isNotProven(r), true)),   // overallLine's rule
      ...((onB) => Object.keys(eqs || {}).length > 1 ? Object.keys(eqs).sort((x, y) => (x === ek ? -1 : y === ek ? 1 : 0)).flatMap((k) => k === ek ? reactRows(eq, onB.length === 1 ? ` at ${bcName(onB[0])}` : onB.length > 1 ? ', all supports together' : '', tagK, R_, V_) : reactRows(eqs[k], onB.length === 1 ? ` at ${bcName(onB[0])}` : onB.length > 1 ? ', all supports together' : '', ` (${k})`, (kk, l, v) => R_(kk + '_' + k, l, v), (kk, l, v, u) => V_(kk + '_' + k, l, v, u))) : reactRows(eq, onB.length === 1 ? ` at ${bcName(onB[0])}` : onB.length > 1 ? ', all supports together' : '', tagK, R_, V_))((s.bcs || []).filter((b) => !b.suppressed)),   // every load case gets its own reaction row   // the support's name labels its reaction
      // per-connection forces (the report's Connection table), same step as the reaction
      ...Object.entries(conns).map(([n, c]) => V_('cf_' + n, `${n[0].toUpperCase() + n.slice(1)} force${tagK}`, c?.[ek]?.force, 'force'))];
    // a quick solve that wrote no coarse numbers leaves the last full run on screen: no fine-mesh count or convergence claimed for it
    if (r.prevFull) rows = [R_('mesh', 'Mesh', 'quick solve (coarse only): no fine-mesh or convergence numbers; rows below are from the previous full run'), ...rows.filter((x) => x && !['out.nf', 'out.conv'].includes(x.key))];
  }
  if (r?.coarseOnly && rows.length) rows.unshift(R_('mesh', 'Mesh', 'coarse only (quick solve)'));
  rows = rows.filter(Boolean);
  return rows.length ? [{ title: 'Last solve', rows }] : [];
}

// the sample bar stands in for the user's part
const swapActions = (ctx) => (ctx.canSwap ? [{ id: 'swap-step', label: 'Replace with your STEP file' }, { id: 'make-block', label: 'Make a block by size' }] : []);

const G = (title, rows) => ({ title, rows: rows.filter((x) => x.value != null && x.value !== '') });
const V3 = (k, l, v, unit) => R(k, l, 'vec3', v, { unit, readonly: true });
function frameForces(r) {
  if (!r) return [];
  const reac = r.reactions || {}, steps = Object.keys(reac);
  const sn = r.sf?.step || steps[0], many = steps.length > 1;
  return [G(`Member axial forces${many && sn ? ` (step ${sn})` : ''}, + tension`, (r.members || []).slice(0, 60).map((m) => R(`out.N.${m.name}`, `Member ${m.name}`, 'readonly', m.steps?.[sn]?.a?.N, { unit: 'force' }))),
    G('Reactions at the held nodes', steps.flatMap((st) => Object.entries(reac[st] || {}).flatMap(([n, v]) => [V3(`out.RF.${st}.${n}`, `Force at ${n}${many ? ` (${st})` : ''}`, (v || []).slice(0, 3), 'force'),
      V3(`out.RM.${st}.${n}`, `Moment at ${n}${many ? ` (${st})` : ''}`, (v || []).slice(3, 6), 'moment')])))];
}
function frameDetails(s, id, ctx) {
  const set = s.analysis === 'frame', fr = set ? s.frame || {} : {}, r = ctx.results?.analysis === 'frame' ? ctx.results : null, m = set ? s.material || {} : {};
  const RO = (k, l, v, x) => R(k, l, 'readonly', v, x);
  const res = (title, groups) => ({ title, groups: groups.filter((g) => g.rows.length), actions: [] });
  const how = `${AI_NAME_CAP} sets this frame up and solves it with beam elements (no STEP file or mesh). Change it by asking ${AI_NAME}; the console shows it read-only.`;
  const nodes = isObj(fr.nodes) ? fr.nodes : {}, dofW = (d) => (d || []).map((k) => ['x', 'y', 'z', 'rx', 'ry', 'rz'][k - 1]).join(', ');
  const verdict = (p) => (p == null ? null : p ? 'Pass' : 'Fail'), fm = frameMargins(r);
  if (!set) return { title: id === 'model' ? 'Model' : 'Frame', groups: [], actions: [], plain: `${how} No frame setup is saved yet.` };
  if (id === 'model') return { ...res('Model', [G('Definition', [RO('analysis', 'Analysis', 'Frame (beam elements)')])]), plain: how };
  if (id === 'frame') return { ...res('Frame', [G('Statistics', [RO('nodes', 'Nodes', Object.keys(nodes).length), RO('members', 'Members', (fr.members || []).length),
      RO('sections', 'Sections', Object.entries(fr.sections || {}).map(([k, v]) => `${k}: ${Object.keys(v || {}).join(' ')}`).join('; ')),
      RO('mass', 'Mass', r?.mass_kg, { unit: 'mass' })]),
    // each section size is its own length row, so the Display units switch converts and labels it (frame.py keys all end _mm)
    G('Sections', Object.entries(fr.sections || {}).flatMap(([k, v]) => Object.entries(v || {}).flatMap(([t, d]) => Object.entries(d || {}).map(([a, b]) =>
      RO(`section.${k}.${a}`, `${k} ${t} ${a.replace(/_mm$/, '').replace(/^od$/, 'outer diameter').replace(/^d$/, 'diameter').replace(/^w$/, 'width').replace(/^h$/, 'height')}`, b, { unit: 'len' }))))),
    G('Nodes', Object.entries(nodes).slice(0, 60).map(([k, v]) => V3(`node.${k}`, `Node ${k}`, v, 'len'))),
    G('Members', (fr.members || []).slice(0, 60).map((x) => RO(`member.${x.name}`, `Member ${x.name}`, `${x.a} to ${x.b} · ${x.section}${x.pin_a || x.pin_b ? ' · pinned end' : ''}`)))]), plain: how };
  if (id === 'material') return res(`Material${m.name ? ` · ${m.name}` : ''}`, [G('Properties', [RO('material.name', 'Name', m.name), RO('material.E_MPa', 'Young\'s modulus', m.E_MPa, { unit: 'mod' }), RO('material.nu', 'Poisson\'s ratio', m.nu),
    RO('material.yield_MPa', 'Yield strength', m.yield_MPa, { unit: 'stress' }), RO('material.density_t_mm3', 'Density', m.density_t_mm3, { unit: 'dens' })])]);
  const sp = /^frame\/support\/(\d+)$/.exec(id), lp = /^frame\/load\/(\d+)\/(\d+)$/.exec(id);
  if (sp) { const x = (fr.supports || [])[+sp[1]] || {}; return res(`Support at node ${x.node}`, [G('Definition', [RO('node', 'Node', x.node), V3('at', 'Position', nodes[x.node], 'len'), RO('dofs', 'Held', (x.dofs || []).length === 6 ? 'all 6 dofs (clamped)' : dofW(x.dofs))])]); }
  if (lp) {
    const stp = (fr.steps || [{ name: 'static', loads: fr.loads || [] }])[+lp[1]] || {}, x = (stp.loads || [])[+lp[2]] || {};
    return res(`Load at node ${x.node}`, [G('Definition', [RO('node', 'Node', x.node), V3('at', 'Position', nodes[x.node], 'len'), V3('force', 'Force', x.force, 'force'), V3('moment', 'Moment', x.moment, 'moment'), RO('step', 'Load case', fr.steps ? stp.name : null)])]);
  }
  if (id === 'analysis') return { ...res('Frame (beam elements)', [G('Definition', [RO('type', 'Analysis', 'Frame: linear, small displacement, Euler-Bernoulli beams'), RO('sup', 'Supports', (fr.supports || []).length),
    RO('loads', 'Loads', (fr.steps ? fr.steps.flatMap((x) => x.loads || []) : fr.loads || []).length), V3('gravity', 'Gravity', fr.gravity, null)])]), plain: how };
  const sf = r?.sf || {}, bk = r?.buckling || {}, cr = s.criteria || {};
  if (id === 'settings') return res('Analysis Settings', []);
  if (id === 'criteria') return res('Yield Safety Factor', [G('Definition', [RO('req', 'Required', cr.sf_required)]), G('Results', [RO('out.sf', 'Lowest yield safety factor', sf.value), RO('out.member', 'In member', sf.member), RO('out.vm', 'Von Mises stress in that member', frameSfMember(r)?.mpa, { unit: 'stress' }), RO('out.step', 'Load case', sf.step), RO('out.pass', 'Result', verdict(sf.pass))])]);
  if (id === 'buckling') return res('Buckling', [G('Definition', [RO('req', 'Required', bucklingReq(s, true) ?? undefined)]), G('Results', [RO('out.global', 'Whole frame (load factor)', bk.global?.value), RO('out.member', 'Weakest member (Euler)', bk.member ? `${bk.member.value}${bk.member.member ? ` in ${bk.member.member}` : ''}` : null), RO('out.pass', 'Result', verdict(bk.pass))])]);
  if (id === 'solution' || id === 'solinfo') return res(id === 'solution' ? 'Solution' : 'Solution Information', [G('Results', [RO('out.pass', 'Result', verdict(r?.pass)),
    RO('out.gov', 'Governing margin', fm?.gov != null ? `${Number(fm.gov.toPrecision(4))} (${fm.by})` : null), RO('out.mass', 'Mass', r?.mass_kg, { unit: 'mass' }), RO('out.eq', 'Worst equilibrium residual (%)', r?.equilibrium_max_pct),
    RO('out.disp', 'Largest displacement', r?.max_disp?.value, { unit: 'len' }), RO('out.dispat', 'Largest displacement at', r?.max_disp ? `node ${r.max_disp.node}${r.max_disp.step ? `, step ${r.max_disp.step}` : ''}` : null)]),
    // the member forces and the reactions on the part page too, not only in the report (step: the one the yield SF names)
    ...frameForces(r)]);
  return res(id, []);
}

// a Materials row edits its body's material: the part's is the Materials node, a mating part's is that part's geometry node
const canonMat = (id) => id === 'material/part' ? 'material' : id.startsWith('material/mp/') ? `geometry/mp/${id.slice(12)}` : id;
// how many elements the set size puts around each hole size, so a bore can be judged before any solve
function holeMesh(me, holes = []) {
  if (!(me.size_mm > 0)) return [];
  const by = new Map(holes.filter((h) => h.d_mm > 0).map((h) => [h.d_txt, h.d_mm]));
  if (!by.size) return [];
  return [G('Around the holes (from the settings)', [...by].map(([txt, d], i) => R(`holemesh${i}`, `Elements around a Ø ${txt} hole`, 'readonly', `about ${Math.max(Math.round(Math.PI * d / me.size_mm), me.curvature_pts >= 16 ? me.curvature_pts : 0)}`)))];
}
export function details(s, id0, ctx = {}) {
  const id = canonMat(id0);
  if (s?.analysis === 'frame' || ctx.frame) return frameDetails(s, id, ctx);   // a frame's own Details, never the solid part's STEP and face rows
  const d = detailsOf(s, id, ctx);
  if (canSuppress(id) && d.actions?.length) d.actions = [{ id: 'suppress', label: getItem(s, id)?.suppressed ? 'Unsuppress' : 'Suppress' }, ...d.actions];
  // every Solution node on the sample bar says it is not the user's part, and leads with the way to their own safety factor
  if (ctx.sample && /^(solution$|solinfo$|criteria$|fatigue$|convergence$|result\/|probe\/)/.test(id)) {
    const how = ctx.canSwap ? ' For your part’s safety factor: replace the bar with your STEP file (or make a block by size, no STEP file needed), add supports and loads, then press Full check.' : '';
    const swap = swapActions(ctx);
    Object.assign(d, { plain: 'The model is the sample bar, not your part: a solve here does not check your design.' + how, actions: [...swap, ...d.actions], actionsFirst: swap.length > 0 });
  }
  // results from an older setup (agent revision, or unsaved edits since the solve) say so in the title, as the tree does
  // a new geometry revision says "previous revision"; a setup edit on the same geometry says "previous setup", also on the verdict itself
  const old = ctx.stale || ctx.dirty, tag = ctx.setupOld ? 'previous setup' : 'previous revision';
  // numbers solved on the sample bar say so, so a PASS never reads as a verdict on the user's part
  const note = [ctx.sample && 'sample bar, not your part', old && tag].filter(Boolean).join(', ');
  if (ctx.results) d.groups = [...d.groups, ...outRows(s, id, ctx.results, ctx.sample ? 'sample bar, not your part' : old ? tag : `built geometry${ctx.rev != null ? `, Rev ${ctx.rev}` : ''}`, ctx.sample)
    .map((g) => (note ? { ...g, title: `${g.title} (${note})`, rows: old ? g.rows.map((r) => (r.key === 'out.pass' && r.value ? { ...r, value: `${r.value} (${tag})` } : r)) : g.rows } : g))
    // an inconsistent run: one verdict word everywhere, never PASS/FAIL
    .map((g) => (ctx.untrusted && !old ? { ...g, rows: g.rows.map((r) => (r.key === 'out.pass' && r.value ? { ...r, value: 'Untrusted (check again)' } : r)) } : g))];
  return d;
}

// the first required field of a just-added item that is still empty, as its Details row key (null: none to type); the console focuses it (UX-385)
export function firstEmptyField(s, id) {
  const it = getItem(s, id); if (!it) return null;
  if (/(^|\/)load\/\d+$/.test(id)) {
    if (it.type === 'centrifugal') return num(it.rpm) || num(it.omega_rad_s) ? null : 'rpm';
    if (it.type === 'pressure') return it.p_MPa ? null : 'p_MPa';
    return isZero(it[vk(it)]) ? vk(it) : null;
  }
  if (id.startsWith('mesh/local/')) return it.size_mm > 0 ? null : 'size_mm';
  if (it.type === 'bolt') return it.preload_N > 0 ? null : 'preload_N';
  return null;
}
// before any solve: a rough element count from the part's volume and the Element size (a tetrahedron of edge h has about 0.1179 h³), so a size change can be judged without a run
function meshEstimate(me, ctx = {}) {
  const v = ctx.props?.volume_mm3, h = me?.size_mm;
  if (ctx.results || ctx.mesh || !(v > 0) || !(h > 0)) return [];
  const n = v / (0.1179 * h ** 3), r = n >= 1e4 ? Math.round(n / 1e3) * 1e3 : Math.round(n / 100) * 100;
  return [{ title: 'Mesh size check (estimate, before any solve)', rows: [R('mesh.estimate', 'About this many elements', 'readonly', `about ${r.toLocaleString('en-US')}`, { hint: 'A rough count from the part volume and the Element size. The solve gives the real element and node counts.' })] }];
}
// element and node counts of the last solve's fine (else coarse) mesh: one group, or [] when no mesh has been solved yet
function meshCount(ctx = {}) {
  const L = ctx.results?.levels || {}, lv = L.fine || L.coarse || Object.values(L)[0];
  if (lv && lv.elements != null) return [{ title: 'Mesh stats (last solve)', rows: [R('mesh.elements', 'Elements', 'readonly', lv.elements), R('mesh.nodes', 'Nodes', 'readonly', lv.nodes ?? null)] }];
  const m = ctx.mesh;   // a mesh built alone (Build mesh): the same counts and quality facts as a solve gives, before any solve
  if (!m || m.elements == null) return [];
  const q = m.mesh_quality || {}, rows = [R('mesh.elements', 'Elements', 'readonly', m.elements), R('mesh.nodes', 'Nodes', 'readonly', m.nodes ?? null)];
  if (q.quality_min != null) rows.push(R('mesh.q_min', 'Worst element quality (1 = regular, 0 = flat, under 0 = inverted)', 'readonly', q.quality_min));
  if (q.quality_mean != null) rows.push(R('mesh.q_mean', 'Average element quality', 'readonly', q.quality_mean));
  if (q.wall_elements != null) rows.push(R('mesh.wall', 'Elements through the thinnest wall', 'readonly', `${q.wall_elements}${q.thin_wall ? ' (thin: under 3)' : ''}`));
  if (m.inverted) rows.push(R('mesh.inverted', 'Curved elements straightened (were inverted)', 'readonly', m.inverted));
  return [{ title: 'Mesh stats (built mesh, nothing solved)', rows }];
}
// the one Build mesh action (Mesh Details and the Mesh ribbon tab): label and state from the run status, the same states a solve shows
export function buildMeshAction(ctx = {}) {
  const run = ctx.solve?.mode === 'mesh' ? ctx.solve : ctx.meshRun || null;
  const built = !!ctx.mesh && !ctx.meshStale;
  const label = run?.state === 'running' ? 'Building mesh…' : run && ['failed', 'stopped'].includes(run.state) ? 'Retry build mesh' : ctx.mesh && ctx.meshStale ? 'Rebuild mesh' : 'Build mesh';
  const hint = built ? 'The mesh is built and current. A solve reuses it.' : 'Meshes the part with no solve and shows it with its counts and quality. Same queue and Stop as a solve. A later solve reuses this mesh while the mesh settings stay the same.';
  return { id: 'build-mesh', label, hint };
}

function detailsOf(s, id, ctx = {}) {
  const p = id.split('/');
  const G = (t, rows) => ({ title: t, rows });
  const res = (t, groups = [], actions = []) => ({ title: t, groups, actions });
  // the extra analyses the New part form offers, added or removed after creation (saved with the brief); shown on Static Structural and Analysis Settings
  const anGroup = () => { const ex = ctx.brief?.analyses || []; return G('Analyses', [R('brief.analyses.modal', 'Vibration (modal)', 'bool', ex.includes('modal'), { hint: 'First 6 natural frequencies, same supports, no loads. No settings.' }), R('brief.analyses.buckle', 'Buckling', 'bool', ex.includes('buckle'), { hint: 'First 3 buckling factors of your loads. No settings.' })]); };
  const it = getItem(s, id);
  if (id === 'model') return res('Model', [G('Definition', [R('analysis', 'Analysis', 'readonly', ANALYSIS_LABEL[s.analysis || 'static'])])]);
  if (id === 'geometry') return res('Geometry', [], swapActions(ctx));
  if (id === 'geometry/part') {
    const bb = ctx.props?.bbox, vol = ctx.props?.volume_mm3, dens = s.material?.density_t_mm3;
    const rows = [];
    if (bb) rows.push(R('size', 'Bounding box', 'vec3', bb[1].map((v, i) => v - bb[0][i]), { unit: 'len', readonly: true }));
    if (vol != null) rows.push(R('volume', 'Volume', 'readonly', vol, { unit: 'vol' }));
    if (vol != null && dens) rows.push(R('mass', 'Mass', 'readonly', vol * dens * 1000, { unit: 'mass', sig: 4 }));
    return res('Part', [G('Statistics', rows)], [...swapActions(ctx), { id: 'rebuild-faces', label: 'Rebuild geometry' }]);
  }
  if (p[0] === 'geometry' && p[1] === 'up') return { title: p[2], groups: [G('Definition', [R('name', 'Name', 'readonly', p[2]), R('step', 'STEP file', 'readonly', `inputs/${p[2]}.step`), R('use', 'In the setup', 'readonly', 'Not yet. Add it as a mating part with its material and connections.')])], actions: [{ id: 'add-mating', label: 'Add as mating part' }] };
  if (p[0] === 'geometry' && p[1] === 'mp' && it) {
    return res(it.name, [G('Definition', [R('name', 'Name', 'text', it.name), R('preset', 'Material', 'select', hasMaterial(it.material) ? presetOf(it.material) : '', { options: [...(hasMaterial(it.material) ? [] : [{ value: '', label: 'Not chosen' }]), ...presets().map((p) => ({ value: p.key, label: p.label })), { value: 'custom', label: 'Custom' }] }), R('step', 'STEP file', 'text', it.step), R('mesh_scale', 'Mesh scale', 'num', it.mesh_scale ?? 1)]),
      G('Properties', [R('material.name', 'Material name', 'text', it.material?.name), R('material.E_MPa', 'Young\'s modulus', 'num', it.material?.E_MPa, { unit: 'mod' }),
        R('material.nu', 'Poisson\'s ratio', 'num', it.material?.nu), R('material.yield_MPa', 'Yield strength', 'num', it.material?.yield_MPa, { unit: 'stress' }), R('material.density_t_mm3', 'Density', 'num', it.material?.density_t_mm3, { unit: 'dens' })]),
      G('Connection', [R('conn', 'Connected by', 'readonly', connNames(s, it.name) || 'No connection yet')])], ITEM_ACTIONS);
  }
  if (id === 'material') {
    const m = s.material || {}, open = ctx.matUnset || !hasMaterial(s.material);
    // nothing chosen yet: the Preset reads "Not chosen", and picking any preset is a change that clears "not set"
    const cur = open ? '' : presetOf(m);
    const none = open ? [{ value: '', label: 'Not chosen' }] : [];
    // the layer strength shows for a printed material, or once the setup has an FDM block
    const zRows = m.z_strength_MPa != null || s.fdm ? [R('material.z_strength_MPa', 'Z (layer) strength', 'num', m.z_strength_MPa, { unit: 'stress' })] : [];
    return res('Material', [G('Definition', [R('preset', 'Preset', 'select', cur, { options: [...none, ...presets().map((p) => ({ value: p.key, label: p.label })), { value: 'custom', label: 'Custom' }] }),
      R('material.name', 'Name', 'text', m.name)]),
    G('Properties', [R('material.E_MPa', 'Young\'s modulus', 'num', m.E_MPa, { unit: 'mod' }), R('material.nu', 'Poisson\'s ratio', 'num', m.nu),
      R('material.yield_MPa', 'Yield strength', 'num', m.yield_MPa, { unit: 'stress' }), R('material.density_t_mm3', 'Density', 'num', m.density_t_mm3, { unit: 'dens', hint: 'Shown in the same family as the part mass: g with g/cm³ (mm·MPa·N), lb with lb/in³ (inch units).' }), ...zRows]),
    // the brief's process and required SF sit by the material; saved to brief.json (not the setup)
    G('Manufacture', [R('brief.process', 'Process', 'text', ctx.brief?.process ?? '', { suggest: ['CNC milled', 'Lathe turned', 'Mill-turn (lathe + CNC)', 'Waterjet / laser cut', 'Sheet metal', '3D printed (SLS PA12)', '3D printed (DMLS metal)'] }), R('brief.sf_required', 'Required safety factor (ratio, no unit)', 'num', ctx.brief?.sf_required ?? null, { hint: 'Saved with the brief. 1 or more; default 1.5. Also under Analysis Settings.' })])]);
  }
  if (id === 'ns') return res('Named Selections', [G('Statistics', [R('count', 'Count', 'readonly', Object.keys(s.regions || {}).length)])]);
  if (p[0] === 'ns' && it) {
    const n = p.slice(1).join('/'), kind = nsKind(it);
    const def = [R('name', 'Name', 'text', n), kind in NS_KINDS || kind === 'faces' ? R('kind', 'Type', 'select', kind, { options: O(['faces', ...Object.keys(NS_KINDS)]) }) : R('kind', 'Type', 'readonly', kind)];
    const mps = (s.mating_parts || []).map((m) => m.name);
    if (mps.length && isObj(it)) def.push(R('body', 'Body', 'select', it.body ?? '', { options: O([['', 'Part'], ...mps, ['*', 'All bodies']]) }));
    if (kind === 'faces') def.push(R('faces', 'Faces', 'faces', it.faces));
    else {
      if (kind === 'and') it.and.forEach((c, i) => def.push(R(`g.and.${i}.kind`, `Combine (AND) part ${i + 1}`, 'select', nsKind(c), { options: O(LEAF) }), ...geomRows(c, `and.${i}.`)));
      else def.push(...geomRows(it, ''));
      def.push(R('json', 'Definition (JSON)', 'text', JSON.stringify(it)));
    }
    return res(n, [G('Definition', def)], ITEM_ACTIONS);
  }
  if (id === 'connections') return res('Connections', [G('Statistics', [R('count', 'Connections in the setup', 'readonly', (s.connections || []).length), ...((ctx.holes || []).length ? [R('holes', 'Holes detected, no bolt yet: add one below', 'readonly', ctx.holes.length, { hint: 'Add a bolt from the list below, or click the hole\'s round wall in the 3D view. The size is the largest metric bolt that fits the hole; the preload is 75 % of the proof load of a class 8.8 bolt of that size. Change either before Add bolt.' })] : [])]),
    // the round holes the mesh shows: each gets an Add bolt button (the 3D click on a hole still works too) (UX-039)
    ...((ctx.holes || []).length ? [G('Detected holes', ctx.holes.map((h) => R('hole' + h.id, `Hole, Face ${h.id}`, 'hole', h)))] : [])],
    [...(ctx.facesCount && !ctx.frame ? [{ id: 'add-bolt', label: 'Add bolt' }] : []), { id: 'add-mating-part', label: 'Add mating part (STEP)' }]);   // a mating part by hand, not only from the New part form (UX-175, UX-148)
  if (p[0] === 'conn' && it) {
    const sc = [], pr = [R('name', 'Name', 'text', it.name)], adv = [];
    if (it.type === 'bolt') {
      // short form: size from the hole, preload (torque shown from it), head side flip; the raw seat scoping sits under Advanced
      const size = boltSizeFor(it.d_mm);
      pr.unshift(R('size', 'Size', 'readonly', size ?? 'Custom'));
      const fit = boltHoleFit(it, s, ctx);
      pr.push(R('d_mm', 'Diameter', 'num', it.d_mm, { unit: 'len', hint: fit.text || ('The bolt shank, a little smaller than its hole (M8 = 8 mm in an 8.4 mm hole).' + ((ctx.holes || []).length ? ' A bolt added from Detected holes (under Connections) takes the hole size for you.' : ' Type the size that fits your hole.')), ...(fit.bad ? { warn: fit.text } : {}) }),
        ...(fit.hole ? [R('hole_d', 'Hole you picked', 'readonly', `Ø ${fit.hole.d_txt} (Face ${fit.hole.id})`)] : []),
        R('preload_N', 'Preload (tightening force)', 'num', it.preload_N, { unit: 'force', hint: `How hard the bolt is tightened (the force along the bolt).${boltPreloadFor(boltSizeFor(it.d_mm)) ? ` Typical for ${boltSizeFor(it.d_mm)}: about ${ctx.forceText?.(boltPreloadFor(boltSizeFor(it.d_mm))) ?? `${boltPreloadFor(boltSizeFor(it.d_mm))} N`} (75 % of the proof load of a class 8.8 bolt).` : ' Typical: 50 to 75 % of the bolt proof load.'}` }),
        R('torque_Nm', 'Wrench torque for this preload, N·m (about 0.2 × force × diameter)', 'readonly', num(it.preload_N) && num(it.d_mm) ? Math.round(0.2 * it.preload_N * it.d_mm / 100) / 10 : null, { unit: 'N·m' }));
      // the head and thread faces sit in Properties with the hole list: a bolt needs them before anything else (UX-142, UX-173)
      pr.push(scopeRow('head', 'Head side (face under the bolt head)', it.head, s, { hint: 'Head side: the face the bolt head presses on, usually the flat seat around the hole. When the wall of the hole is picked, the head sits on the flat ring around it. It must differ from the threaded hole.' }), scopeRow('thread', 'Threaded hole, or the nut side', it.thread, s, { ...(it.threaded ? {} : { short: 'Nut' }), hint: 'With a nut: the flat face the nut presses on. Or the wall of the hole: Nut end held on then says what holds the nut. With a thread: the wall of the hole.' }),
        R('threaded', 'The hole has a thread', 'bool', !!it.threaded, { hint: 'The bolt then holds on to the wall of the hole. A hole narrower than the bolt, or one that ends inside the part, counts as threaded by itself.' }),
        ...(!it.threaded && endKind(it.thread, s, ctx) === 'wall' ? [R('nut', 'Nut end held on', 'select', nutOn(it, ctx), { options: [{ value: 'wall', label: 'wall of the hole' }, { value: 'ring', label: 'flat ring under the nut' }], hint: 'Wall of the hole: the bolt pulls on the wall, so the stress at the rim of the hole there reads too high. Flat ring: the bolt pulls on the ring a nut presses on.' })] : []));
      const cls = ctx.boltClass?.(it.d_mm, it.preload_N); if (cls) pr.splice(pr.findIndex((r) => r.key === 'torque_Nm') + 1, 0, R('class', 'Bolt class it needs', 'say', cls.text, cls.bad ? { bad: true } : {}));
      const held = boltHeld(it, s, ctx); if (held) pr.push(R('held', 'How it is held', 'say', held)); const seat = ctx.seatSay?.(it.name); if (seat) pr.push(R('seat', 'Seat pressure', 'say', seat));
      const own = (key, short, what) => R(key, `Outer diameter of the ${what}, or of the washer under it`, 'num', it[key], { unit: 'len', short, hold: 'by size', hint: `Empty: 1.6 × the diameter of the bolt, as wide as a hexagon ${what}. The model presses on this ring, so stress and seat pressure both change. A washer counts as stiff: a thin one bends and spreads the force less` });   // boltHoleFit: what falls through its hole
      adv.push({ ...own('head_mm', 'Head or washer', 'head'), ...tooSmall(it, 'head_mm', fit) }); if (!it.threaded && !(endKind(it.thread, s, ctx) === 'wall' && nutOn(it, ctx) === 'wall')) adv.push({ ...own('nut_mm', 'Nut or washer', 'nut'), ...tooSmall(it, 'nut_mm', fit) });
      adv.push(R('E_MPa', 'Bolt modulus', 'num', it.E_MPa, { unit: 'stress' }));
    } else {
      // a pin or spring's two faces sit in Properties, not Advanced: they are the first thing it needs (UX-071)
      (it.type === 'pin' ? pr : adv).push(scopeRow('a', 'Scope A', it.a, s), scopeRow('b', 'Scope B', it.b, s));
      if (it.type === 'bonded') pr.push(R('tol_mm', 'Tolerance', 'num', it.tol_mm, { unit: 'len' }));
      if (it.type === 'contact') pr.push(R('friction', 'Friction coefficient', 'num', it.friction ?? 0), R('stiffness', 'Normal stiffness (blank = auto)', 'num', it.stiffness ?? null));
      if (it.type === 'pin') pr.push(R('dofs', 'Tied DOFs', 'dofs', it.dofs || [], { options: O(DOF3) }), R('k_N_per_mm', 'Stiffness N/mm (blank = rigid)', 'num', it.k_N_per_mm ?? null));
    }
    const acts = it.type === 'bolt' ? [{ id: 'flip', label: 'Flip head side' }, ...ITEM_ACTIONS] : ITEM_ACTIONS;
    return { ...res(labelConn(it), [G('Properties', pr), G('Definition', [R('type', 'Type', 'readonly', it.type)]), G('Advanced', adv)], acts), ...(it.type === 'bolt' ? { plain: 'A bolt clamps two faces together: you set its size, how hard it is tightened (preload), the face under its head and the hole it threads into.' } : {}) };
  }
  if (id === 'mesh') {
    const me = s.mesh || {};
    return res('Mesh', [G('Sizing', [R('mesh.size_mm', 'Element size', 'num', me.size_mm, { unit: 'len', hint: 'The size of the mesh pieces in the first solve. The Full check then makes a finer mesh to compare against and, when the two do not agree, refines by itself (up to 2 more passes), so its later meshes are smaller than this. Quick look uses this size only.' }), R('mesh.refine', 'Finer mesh for the check pass (divide the size by, default 1.5)', 'num', me.refine ?? 1.5, { hint: 'The finer second solve uses pieces this many times smaller than the Element size. Example: 1.5 turns 4 mm into 2.67 mm.' }),
      ...(me.size_mm > 0 && (me.refine ?? 1.5) > 1 ? [R('mesh.fine_size', 'Element size in the check pass', 'readonly', me.size_mm / (me.refine ?? 1.5), { unit: 'len', sig: 3 })] : []),
      R('mesh.auto', 'Refine by itself: where the two meshes do not agree, the check solves again on finer ones', 'bool', selfRefines(me)),
      R('mesh.curvature_pts', 'Points around a full circle (0 = use the element size)', 'int', me.curvature_pts ?? 0, { hint: 'The default, 0, leaves curved faces to the element size. Otherwise give the mesh points around a full circle: 16 or more.' }), R('convergence.tol_pct', 'Accept the mesh if the answer changes less than (%)', 'num', s.convergence?.tol_pct ?? null, { hint: 'How much the answer may change, in percent, between the coarse and the finer mesh before the result counts as settled (converged).' })])].concat(holeMesh(me, ctx.holes), meshCount(ctx), meshEstimate(me, ctx)), [buildMeshAction(ctx)]);
  }
  if (id.startsWith('mesh/local/') && it) {
    return res('Face Sizing', [G('Scope', [R('faces', 'Geometry', 'faces', it.faces || [])]), G('Definition', [R('size_mm', 'Element size', 'num', it.size_mm, { unit: 'len' })])], ITEM_ACTIONS);
  }
  if (id === 'analysis') {
    const an = s.analysis || 'static';
    // a static setup has one analysis control: the Vibration and Buckling checkboxes; a setup already on modal or buckle keeps its type select so it can go back
    const rows = [R('analysis', 'Analysis type', 'select', an, { options: O([['static', 'Static Structural'], ['modal', 'Modal'], ['buckle', 'Eigenvalue Buckling']]) })];
    if (an === 'modal') rows.push(R('modes', 'Number of modes', 'int', s.modes ?? 6));
    if (an === 'buckle') rows.push(R('buckle', 'Number of buckling modes', 'int', s.buckle ?? 1));
    return res(ANALYSIS_LABEL[an], [...(an === 'static' ? [] : [G('Definition', rows)]), requirementsGroup(ctx), anGroup()], an === 'static' ? [ADD_CASE] : []);
  }
  if (id === 'settings') {
    // the load cases are the setup's load steps: each name is editable here (renames the step), Add load case adds one
    const st = s.steps || [];
    return res('Analysis Settings', [st.length ? G('Load cases', [R('loadcase.count', 'Load cases', 'readonly', `${st.length}`), ...st.map((x, j) => R(`loadcase.${j}`, `Load case ${j + 1}`, 'text', x.name))]) : G('Definition', [R('steps', 'Load cases', 'readonly', '1 (all loads act together)')]), requirementsGroup(ctx), anGroup()],
      (s.analysis || 'static') === 'static' ? [ADD_CASE] : []);
  }
  if (p[0] === 'step' && p.length === 2 && it) return res(it.name, [G('Definition', [R('name', 'Load case name', 'text', it.name, { hint: 'Loads you add while this load case is selected go to it. Select another load case in the tree to add loads to that one.' })])], (s.analysis || 'static') === 'static' ? [ADD_CASE, ...ITEM_ACTIONS] : ITEM_ACTIONS);
  if (p[0] === 'bc' && it) {
    const k = bcKind(it), scope = it.region == null ? '' : typeof it.region === 'string' ? it.region : scopeText(it.region), df = [R('name', 'Name (labels its reaction in the results)', 'text', it.name || LABEL[k] + (scope ? ' · ' + scope : ''))], sc = [G('Scope', [scopeRow('scope', 'Geometry', it.region, s, scopeHint(k, it.region, ctx))])];
    if (k === 'cylindrical') {
      df.push(R('cyl.axis', 'Axis', 'select', it.cyl.axis, { options: O(['x', 'y', 'z']) }), R('cyl.center', 'Center', 'vec3', it.cyl.center, { unit: 'len' }),
        R('dofs', 'Fixed', 'dofs', it.dofs || [], { options: O([[1, 'Radial'], [2, 'Tangential'], [3, 'Axial']]) }));
    } else if (k === 'remote_disp') {
      df.push(R('coupling', 'Coupling', 'select', it.coupling, { options: O(['distributing', 'kinematic']) }), R('at', 'Reference point', 'vec3', it.at ?? [0, 0, 0], { unit: 'len' }),
        R('dofs', 'Fixed DOFs', 'dofs', it.dofs || [], { options: O(DOF6) }));
    } else if (k === 'displacement') df.push(R('dofs', 'Fixed DOFs', 'dofs', it.dofs || [], { options: O(DOF3) }));
    return { ...res(labelOf(it, k), [...sc, G('Definition', df)], ITEM_ACTIONS), plain: PLAIN[k] };
  }
  if ((p[0] === 'load' || (p[0] === 'step' && p[2] === 'load')) && it) {
    const k = loadKind(it);
    if (k === 'rotational') {
      const rpm = it.rpm ?? (it.omega_rad_s != null ? it.omega_rad_s * 60 / (2 * Math.PI) : null);
      return res(labelOf(it, k), [G('Definition', [R('rpm', 'Speed (rpm)', 'num', rpm), R('axis', 'Axis', 'vec3', it.axis ?? [0, 0, 1]), R('center', 'Center', 'vec3', it.center ?? [0, 0, 0], { unit: 'len' })])], ITEM_ACTIONS);
    }
    const def = it.type === 'remote' || it.type === 'joint' ? [R('name', 'Name (labels its reaction in the results)', 'text', it.name ?? '')] : [];
    // the value boxes come first (X/Y/Z are what is typed next), then Define By, then Behavior (UX-918)
    if (k === 'pressure') def.push(R('p_MPa', 'Magnitude', 'num', it.p_MPa ?? 0, { unit: 'stress' }));
    else { const vr = vecRows(it, vk(it), k === 'moment' ? 'Force' : 'Components'); def.push(...vr.filter((x) => x.key !== 'defineBy'), ...vr.filter((x) => x.key === 'defineBy')); }
    if (k === 'force') def.push(R('behavior', 'Behavior', 'select', it.type === 'force' ? 'rigid' : 'deformable', { options: O(['deformable', 'rigid']), hint: 'Deformable faces can flex under the load; rigid ones keep their shape.' }));
    if (it.type === 'remote') {
      def.push(R('moment', 'Moment', 'vec3', it.moment || [0, 0, 0], { unit: 'moment' }), R('at', 'Reference point', 'vec3', it.at ?? [0, 0, 0], { unit: 'len' }),
        R('coupling', 'Coupling', 'select', it.coupling ?? 'distributing', { options: O(['distributing', 'kinematic']) }));
    }
    if (it.type === 'joint') def.push(R('moment', 'Moment', 'vec3', it.moment || [0, 0, 0], { unit: 'moment' }));
    const from = fromForm(it, ctx.loadCases);
    const shear = k === 'force' ? shearNote(it, s, ctx) : '';
    const hint = shear ? { hint: shear } : from ? { hint: `Your ${from} load: size and direction were copied from the brief. Only the face is missing: click the loaded face on the model or tick it in the list.` } : scopeHint(k, it.region, ctx);
    const groups = [G('Scope', [scopeRow('scope', 'Geometry', it.region, s, hint)]), G('Definition', def)];
    if (p[0] === 'step') groups.push(G('Options', [R('stepName', 'Load case', 'readonly', s.steps[p[1]].name, { hint: 'The load case this load belongs to. New loads go to the load case selected in the tree.' })]));
    return { ...res(labelOf(it, k, ctx.loadCases), groups, ITEM_ACTIONS), plain: PLAIN[k] };
  }
  if (id === 'solution' || id === 'solinfo') {
    const sv = ctx.solve || {};
    const none = ctx.signedOff ? 'signed off, no results saved here' : 'not solved';
    // a queued or running job (a console solve or the agent's submit_job / optimize_topology) says so, with since when
    const since = sv.at && !isNaN(Date.parse(sv.at)) ? ` since ${new Date(sv.at).toTimeString().slice(0, 5)}` : '';
    const rows = [R('state', 'State', 'readonly', sv.state === 'running' && sv.queued ? `Queued${since}` : sv.state === 'running' && sv.starting ? `Starting${since}` : sv.state === 'running' && sv.by === 'agent' ? `Running (${AI_NAME}'s run${since})` : sv.state === 'running' ? `Running${since}` : sv.state === 'failed' && nodeLimit(sv) ? 'refused before any solve (mesh over the node limit)' : sv.state === 'failed' ? 'failed, see Message' : sv.state ?? (ctx.results ? (ctx.stale ? 'solved (previous revision)' : ctx.untrusted ? 'solved, untrusted (re-run needed)' : ctx.sample ? 'sample bar solved, not your part' : 'solved') : none))];
    for (const [k, l] of [['mode', 'Mode'], ['started', 'Started'], ['ended', 'Ended'], ['message', 'Message'], ['msg', 'Message']]) if (sv[k] != null && !(k === 'message' && sv.msg != null)) rows.push(R(k, l, 'readonly', k === 'mode' ? ({ full: 'Full check', coarse: 'Quick look' }[sv[k]] || fmt(sv[k])) : fmt(sv[k])));   // the solve record's reason is msg; shown here, not only in the Activity log
    // Solve lives only on the ribbon, so each solve action has one button; a signed-off part has no solve to run here
    if (!(ctx.signedOff && !ctx.results) && sv.state !== 'running' && !ctx.results) rows.push(R('howto', 'To solve', 'readonly', 'Press Full check in the Setup toolbar above. It refines the mesh by itself if the result has not converged (up to 2 more passes).'));
    const act = sv.state === 'running' && sv.by !== 'agent' ? [{ id: 'stop', label: stopLabel({ state: runPhase(ctx.solve) }) }] : [];
    return res(id === 'solution' ? 'Solution' : 'Solution Information', [G('Statistics', rows)], act);
  }
  if (p[0] === 'result') {
    const f = (ctx.fields || []).find((x) => x.value === p.slice(1).join('/'));
    return res(f?.label ?? p[1], [G('Definition', [R('field', 'Result', 'readonly', f?.label ?? p[1])])]);
  }
  if (p[0] === 'probe' && it) {
    const mode = it.field === 'F' || it.field === 'BF', an = s.analysis || 'static';
    const rows = [R('name', 'Name', 'text', p.slice(1).join('/'))];
    rows.push(R('field', 'Field', 'select', it.field, { options: O(['modal', 'buckle'].includes(an) ? ['F', 'BF'] : [['U', 'Displacement'], ['S', 'Stress']]) }));
    if (mode) rows.push(R('mode', 'Mode', 'int', it.mode ?? 1));
    else {
      rows.push(scopeRow('region', 'Scope', it.region, s, { options: ['ALL', ...Object.keys(s.regions || {})] }),
        R('comp', 'Component', 'select', it.comp, { options: O((COMPS[it.field] || []).map((k) => [k, COMP_WORD[k] || k])) }), R('reduce', 'Reduce', 'select', it.reduce, { hint: 'How the values over the scoped faces become one number, for example the highest.', options: O(REDUCE.map((k) => [k, RED_WORD[k]])) }));
      const bolt = (s.connections || []).some((c) => c.type === 'bolt'); // a bolt adds the preload step before the load steps
      if (s.steps || bolt) rows.push(R('step', 'Load case', 'select', it.step ?? '', { options: O([['', 'Last load case'], ...(bolt ? [['preload', 'Preload (bolt)']] : []), ...(s.steps || []).map((x) => x.name)]) }));
    }
    return res(probeLabel(p.slice(1).join('/'), it, s), [G('Definition', rows)], ITEM_ACTIONS);
  }
  // virtual nodes: the node stays, the definition goes. A solved part's result nodes have no definition to add or remove (that would only dirty the setup)
  const defActs = (k) => (ctx.results ? [] : [s[k] ? { id: 'delete', label: 'Remove' } : { id: 'add-def', label: 'Add definition' }]);
  if (id === 'criteria') {
    const c = s.criteria || {};
    // with criteria.exclude the SF's stress probe gives the verdict stress outside the excluded regions: one label for it, naming them
    const exl = (c.exclude || []).map((x) => (typeof x === 'string' ? regionName(x, s) : 'a region')).join(', '), spl = (k) => (k === c.stress_probe && exl ? `Verdict stress (outside ${exl})` : probeLabel(k, s.probes[k], s));
    return res('Safety Factor', [G('Definition', [R('criteria.stress_probe', 'Stress probe', 'select', c.stress_probe ?? '', { options: O(Object.keys(s.probes || {}).filter((k) => judges(s.probes[k]) || k === c.stress_probe).map((k) => [k, spl(k)])) }), // only what a safety factor can be read from
      // a solved run with no SF and none required: say so instead of an empty field
      c.sf_required == null && ctx.results && !ctx.results.sf ? R('criteria.sf_required', 'Required safety factor (ratio, no unit)', 'readonly', noSfReq(ctx.results) ? 'None: no SF requirement for this benchmark (Pass = matches analytical targets)' : 'None set: this run computed no SF')
        : R('criteria.sf_required', 'Required safety factor (ratio, no unit)', 'num', c.sf_required ?? null, { hint: `Pass if yield strength ÷ peak stress is at least this. Empty = ${ctx.sfBrief != null ? `${ctx.sfBrief} (brief)` : '1.5'}` }),
      R('criteria.exclude', 'Excluded regions (comma separated)', 'text', (c.exclude || []).map((x) => (typeof x === 'string' ? x : scopeText(x))).join(', '), { hint: `Type the name of a Named Selection to ignore, for example ${Object.keys(s.regions || {})[0] || 'force_spot'}; separate several with commas. Use it for fixed-support edges and point-load spots, where the number is not real and keeps rising with a finer mesh (stress on a face that carries a pressure or a spread load is real). Leave empty to judge the whole part.` })])], defActs('criteria'));
  }
  if (id === 'fatigue') {
    const f = s.fatigue || {};
    return res('Fatigue Tool', [G('Definition', [R('fatigue.steps', 'Load cases of one cycle (comma separated)', 'text', (f.steps ?? (s.steps || []).map((x) => x.name)).join(', ')),
      R('fatigue.Sf_MPa', 'Fatigue strength Sf', 'num', f.Sf_MPa ?? null, { unit: 'stress', hold: 'type it' }), R('fatigue.Sut_MPa', 'Ultimate strength Sut', 'num', f.Sut_MPa ?? null, { unit: 'stress', hold: 'type it' }),
      R('fatigue.sf_required', 'Required factor', 'num', f.sf_required ?? null)])], defActs('fatigue'));
  }
  if (id === 'convergence') {
    const c = s.convergence || {};
    // blank fields show the stored default and the probes the solve measured, so they never read as empty
    const lv = ctx.results?.levels, measured = Object.keys((lv?.fine || lv?.coarse)?.probes || {});
    // the value stays the engine ids; the field shows their plain labels (shown) and the save maps labels back to ids
    const ids = c.probes?.length ? c.probes : measured;
    // the last solve compared the verdict stress (outside the excluded regions) in place of the stress probe: say so here, as job_results does
    const vsf = ctx.results?.sf, vSub = !!(vsf?.probe && ctx.results?.change_pct && 'verdict' in ctx.results.change_pct && ids.includes(vsf.probe));
    const exl = vSub ? exNames(vsf, s).join(', ') : '';
    const subHint = vSub ? { hint: `Last solve: ${probeLabel(vsf.probe, s.probes?.[vsf.probe], s)} was replaced by Verdict stress${exl ? ` (outside ${exl})` : ''} in the convergence check, so the rows compare the verdict stress.` } : {};
    return res('Convergence', [G('Definition', [R('convergence.probes', 'Probes (comma separated)', 'text', ids.join(', '), { shown: ids.map((n) => probeLabel(n, s.probes?.[n], s)).join(', '), placeholder: 'default: Verdict stress', ...subHint }), R('convergence.tol_pct', 'Tolerance %', 'num', c.tol_pct ?? 5, { placeholder: 'default: 5' })])], defActs('convergence'));
  }
  return res(id);
}

// starting definitions when a Named Selection is switched to a geometric kind (then edited in the JSON row)
// box starts as the whole-part bounding box (a zero-size box selects nothing)
const rd = (v) => Math.round(v * 1e6) / 1e6 + 0; // + 0 turns -0 into 0; // bbox float noise (-3e-15, 8.000000000000004) never reaches the user
const NS_KINDS = { box: (bb) => (bb ? { x: [rd(bb[0][0]), rd(bb[1][0])], y: [rd(bb[0][1]), rd(bb[1][1])], z: [rd(bb[0][2]), rd(bb[1][2])] } : { x: [0, 10], y: [0, 10], z: [0, 10] }),
  plane: () => ({ axis: 'x', at: 0 }), cylinder: () => ({ center: [0, 0, 0], axis: 'z', radius: 1, inside: true }),
  and: () => [{ plane: { axis: 'z', at: 0 } }, { cylinder: { center: [0, 0, 0], axis: 'z', radius: 1, inside: true } }] };
const LEAF = ['plane', 'box', 'cylinder'];
// editable numbers of one plane/box/cylinder piece; keys 'g.<path>' reach setGeom
function geomRows(n, pf) {
  const k = nsKind(n), g = (x) => `g.${pf}${x}`, AX = O(['x', 'y', 'z']);
  if (k === 'plane') return [R(g('plane.axis'), 'Plane axis', 'select', n.plane.axis, { options: AX }), R(g('plane.at'), 'Plane position', 'num', n.plane.at, { unit: 'len' })];
  if (k === 'box') return [0, 1].map((i) => R(g(`box.${i ? 'max' : 'min'}`), `Box ${i ? 'max' : 'min'}`, 'vec3', ['x', 'y', 'z'].map((a) => n.box[a]?.[i]), { unit: 'len' }));
  if (k === 'cylinder') {
    const c = n.cylinder;
    return [R(g('cylinder.center'), 'Cylinder center', 'vec3', c.center, { unit: 'len' }), R(g('cylinder.axis'), 'Cylinder axis', 'select', c.axis, { options: AX }),
      R(g('cylinder.radius'), 'Cylinder radius', 'num', c.radius, { unit: 'len' }), R(g('cylinder.inside'), 'Inside the radius', 'bool', c.inside !== false)];
  }
  return [];
}
// set one value inside a region object; path like 'and.1.plane.at'; 'kind' swaps a piece, box.min/box.max set the corners
function setGeom(r, path, v, bbox) {
  const k = path.split('.'), last = k.pop();
  let c = r;
  for (const q of k.slice(0, last === 'kind' ? -1 : undefined)) { c = c?.[q]; }
  if (c == null) return;
  if (last === 'kind') { if (NS_KINDS[v]) c[k.at(-1)] = { [v]: NS_KINDS[v](bbox) }; }
  else if (k.at(-1) === 'box' && (last === 'min' || last === 'max')) {
    const i = last === 'min' ? 0 : 1;
    ['x', 'y', 'z'].forEach((a, j) => {
      if (v[j] == null) return;
      const p = (c[a] ??= [v[j], v[j]]); p[i] = v[j];
      if (p[1 - i] == null) p[1 - i] = v[j];
    });
  } else c[last] = v;
}
const nsKind = (it) => (typeof it === 'string' ? 'alias' : Object.keys(it).find((k) => k !== 'tol' && k !== 'body') ?? 'region');

const ANALYSIS_LABEL = { static: 'Static Structural', modal: 'Modal', buckle: 'Eigenvalue Buckling', frame: 'Frame (beam elements)' };
const labelConn = (c) => titled(LABEL[c.type] ?? c.type, c.name);

// ---------- edits ----------
function setPath(o, path, v) {
  const k = path.split('.');
  let c = o;
  for (const q of k.slice(0, -1)) { if (!isObj(c[q])) c[q] = {}; c = c[q]; }
  if (v === undefined) delete c[k.at(-1)]; else c[k.at(-1)] = v;
}
const PFX = { material: 'material.', mesh: 'mesh.', criteria: 'criteria.', fatigue: 'fatigue.', convergence: 'convergence.' };

function setVector(it, vecKey, key, v) {
  const cur = it[vecKey] || [0, 0, 0], m = mag(cur);
  if (key === 'magnitude') {
    const d = m ? cur.map((x) => x / m) : DIRS['-Z'];
    it[vecKey] = d.map((x) => x * Math.abs(v) || 0);
  } else if (key === 'direction' && DIRS[v]) it[vecKey] = DIRS[v].map((x) => x * m || 0);
}

function setItem(s, id, it, key, v) {
  if (key === 'scope') key = 'region';
  if (key === 'vector') it[vk(it)] = v;
  else if (key === 'magnitude' || key === 'direction') setVector(it, vk(it), key, v);
  else if (key === 'defineBy') { if (v === 'vector') it.defineBy = 'vector'; else delete it.defineBy; }
  else if (key === 'behavior') it.type = v === 'rigid' ? 'force' : 'distributed';
  else if (key === 'rpm') { it.rpm = v; delete it.omega_rad_s; }
  else if (key === 'dofs') it.dofs = [...new Set(v)].sort((a, b) => a - b);
  else if (key === 'name' && !v) delete it.name;
  else setPath(it, key, v);
}

export const selfRefines = (me) => (me?.auto_passes ?? 2) > 0;   // the engine's two switches for it are one on the page
export function setProp(setup, id0, key, value, bbox) {
  const id = canonMat(id0), s = clone(setup), p = id.split('/');
  const full = key.includes('.') ? key : (PFX[id] || '') + key;
  const mated = p[0] === 'geometry' && p[1] === 'mp';
  if ((id === 'material' || mated) && key === 'preset') {
    const of = mated ? s.mating_parts[p[2]] : s;   // the body whose material it is
    const pick = presets().find((x) => x.key === value);
    if (pick) {
      of.material = presetMat(pick);   // whole: nothing of the material before stays, such as its layer strength, its curve or its source
    }
    return s;
  }
  if (id === 'settings' && /^loadcase\.\d+$/.test(key)) return setProp(s, `step/${key.split('.')[1]}`, 'name', value, bbox);   // a load case is a load step: the step rename applies
  if (id === 'analysis' && key === 'analysis') {
    s.analysis = value;
    if (value === 'modal') s.modes ??= 6;
    if (value === 'buckle') s.buckle ??= 1;
    return s;
  }
  if (PFX[id] || id === 'analysis') {
    if (/(^|\.)(exclude|probes|steps)$/.test(full)) value = toList(value);
    // a convergence probe typed as its label ("Verdict stress") saves as its engine id (vm_max); an id typed as-is stays
    if (full === 'convergence.probes') value = value.map((x) => (x in (s.probes || {}) ? x : Object.keys(s.probes || {}).find((n) => probeLabel(n, s.probes[n], s) === x) ?? x));
    if (full === 'mesh.auto') { const { auto_passes, auto_refine, ...me } = s.mesh || {}; s.mesh = value ? me : { ...me, auto_passes: 0, auto_refine: false }; return s; }
    setPath(s, full, value);
    return s;
  }
  const it = getItem(s, id);
  if (!it) return s;
  if (p[0] === 'ns') {
    const n = p.slice(1).join('/');
    if (key === 'name') {
      if (!value || value === n || value in s.regions) return s;
      s.regions = renameKey(s.regions, n, value);
      mapRefs(s, (x) => (x === n ? value : x));
    } else if (key === 'faces') s.regions[n] = Array.isArray(value) ? { faces: value } : value;
    else if (key === 'kind') {
      if (nsKind(it) !== value) { s.regions[n] = value === 'faces' ? { faces: [] } : { [value]: NS_KINDS[value](bbox) }; if (isObj(it) && it.body) s.regions[n].body = it.body; }
    } else if (key === 'body') { if (isObj(it)) { if (value) it.body = value; else delete it.body; } }
    else if (key.startsWith('g.')) setGeom(it, key.slice(2), value, bbox);
    else if (key === 'json') { try { const j = JSON.parse(value); if (isObj(j) || typeof j === 'string') s.regions[n] = j; } catch { /* keep old */ } }
    return s;
  }
  if (p[0] === 'probe') {
    const n = p.slice(1).join('/');
    if (key === 'name') {
      if (!value || value === n || value in s.probes) return s;
      s.probes = renameKey(s.probes, n, value);
      if (s.convergence?.probes) s.convergence.probes = s.convergence.probes.map((x) => (x === n ? value : x));
      if (s.criteria?.stress_probe === n) s.criteria.stress_probe = value;
      for (const c of s.checks || []) if (c.probe === n) c.probe = value;
    } else if (key === 'field') {
      const keep = it.step ? { step: it.step } : {};
      if (value !== 'F' && value !== 'BF' && it.region !== undefined) keep.region = it.region; // an unscoped probe (region null) stays unscoped; a new field keeps the probe's scope (it reset to ALL, silently averaging the whole part)
      s.probes[n] = v2probe(value, keep);
    } else if (key === 'step' && !value) delete it.step;
    else setPath(it, key, value);
    return s;
  }
  if (p[0] === 'step' && p.length === 2) {
    if (key === 'name') {
      const old = it.name;
      if (!value || (s.steps || []).some((x) => x.name === value)) return s;
      it.name = value;
      for (const pr of Object.values(s.probes || {})) if (pr.step === old) pr.step = value;
      if (s.fatigue?.steps) s.fatigue.steps = s.fatigue.steps.map((x) => (x === old ? value : x));
      for (const c of s.combinations || []) if (old in (c.factors || {})) c.factors = renameKey(c.factors, old, value);
    }
    return s;
  }
  if (p[0] === 'geometry' && key === 'name') {
    if (!value || (s.mating_parts || []).some((m) => m.name === value)) return s;
    for (const r of Object.values(s.regions || {})) if (isObj(r) && r.body === it.name) r.body = value;
  }
  if (p[0] === 'conn' && key === 'name' && (s.connections || []).some((c, i) => c.name === value && i !== Number(p[1]))) return s;
  if (p[0] === 'conn' && key === 'stiffness' && value === undefined) value = null;
  if (p[0] === 'conn' && ['threaded', 'head_mm', 'nut_mm'].includes(key) && !value) { delete it[key]; return s; }
  setItem(s, id, it, key, value);
  return s;
}
const v2probe = (field, keep) => (field === 'F' || field === 'BF' ? { field, mode: 1, ...keep }
  : { region: 'ALL', field, comp: field === 'U' ? 'umag' : 'mises', reduce: 'max', ...keep });

// id a node gets after setProp(id, key, value) renames it
export function renamedId(id, key, value) {
  if (key !== 'name' || !value) return id;
  const p = id.split('/');
  return p[0] === 'ns' || p[0] === 'probe' ? `${p[0]}/${value}` : id;
}

// the New part form folds its load rows into brief.load_cases as "50 N along -Z; …" (older briefs add " at tip hole"): read them back as vectors in N
function briefForces(text) {
  return [...String(text ?? '').matchAll(/(?:^|; )([\d.]+(?:e[+-]?\d+)?) (N|lbf) along ([+-])([XYZ])(?= at |;|$)/g)].map(([, f, u, sign, axis]) => {
    const v = [0, 0, 0];
    v['XYZ'.indexOf(axis)] = (sign === '-' ? -1 : 1) * Number((f * (u === 'lbf' ? 4.448222 : 1)).toPrecision(6));
    return v;
  });
}

export function insert(setup, kind, opts = {}) {
  const s = clone(setup);
  let faces = opts.faces || [];
  s.mesh ??= {}; s.bcs ??= []; s.regions ??= {};
  const reg = () => (faces.length ? { faces: [...faces] } : null);
  // the nth force added starts from the nth load typed in the brief; with none left it starts at 0 and the Load is zero warning asks for a value,
  // never a made-up 100 N the user did not enter
  const force = () => {
    const used = [...(s.loads || []), ...(s.steps || []).flatMap((st) => st.loads || [])].filter((l) => (l.vector || l.force)?.some((c) => +c)).length;
    return briefForces(opts.loadCases)[used] ?? [0, 0, 0];
  };
  // a new support is saved with its name (Fixed Support, then Fixed Support 1 ...), so its reaction in the results carries it
  const bc = (x) => { const used = s.bcs.map((b) => b.name).filter(Boolean); s.bcs.push({ name: used.includes(LABEL[kind]) ? uniq(LABEL[kind], used) : LABEL[kind], region: reg(), ...x }); return { setup: s, nodeId: `bc/${s.bcs.length - 1}` }; };
  const load = (x) => {
    if (s.steps) {
      const m = /^step\/(\d+)/.exec(opts.nodeId || '');
      // the selected item's load case, else the load case the user last selected in the tree (UX-967), else the last one
      const j = m && s.steps[m[1]] ? Number(m[1]) : s.steps[opts.step] ? Number(opts.step) : s.steps.length - 1;
      const ls = (s.steps[j].loads ??= []);
      // the empty row a new step starts with is filled by the first load added to it
      if (ls.length === 1 && !ls[0].region && !faceless(ls[0])) ls[0] = x; else ls.push(x);
      return { setup: s, nodeId: `step/${j}/load/${ls.length - 1}` };
    }
    (s.loads ??= []).push(x);
    return { setup: s, nodeId: `load/${s.loads.length - 1}` };
  };
  const conn = (type, x) => {
    const c = (s.connections ??= []);
    c.push({ name: uniq(LABEL[type].replace(' / ', ' or '), c.map((y) => y.name)), type, ...x });   // a name with a / in it is refused by the engine
    return { setup: s, nodeId: `conn/${c.length - 1}` };
  };
  // a second Fixed Support on faces that are already fixed adds nothing: pick the existing one instead
  if (kind === 'fixed' && faces.length) {
    const i = s.bcs.findIndex((b) => !b.suppressed && bcKind(b) === 'fixed' && faces.every((f) => regFaces(s, b.region).includes(f)));
    if (i >= 0) return { setup: s, nodeId: `bc/${i}`, existing: true };
  }
  // a load on faces a Fixed Support holds does nothing: the face still picked from adding that support is not carried into a new load
  if (['force', 'pressure', 'bearing', 'remote_force', 'moment'].includes(kind) && faces.length) {
    const held = new Set(s.bcs.filter((b) => !b.suppressed && bcKind(b) === 'fixed').flatMap((b) => regFaces(s, b.region)));
    if (faces.every((f) => held.has(f))) faces = [];
  }
  switch (kind) {
    case 'fixed': return bc({ dofs: [1, 2, 3] });
    case 'displacement': return bc({ dofs: [3] });
    case 'cylindrical': return bc({ dofs: [1], cyl: { axis: 'z', center: [0, 0, 0] } });
    case 'remote_disp': return bc({ dofs: [1, 2, 3, 4, 5, 6], coupling: 'distributing', at: [0, 0, 0] });
    case 'force': {
      // a force still waiting for faces (from the brief) takes the picked ones instead of a second force being added
      const i = (s.loads || []).findIndex((l) => l.type === 'distributed' && !l.region);
      if (i < 0) return load({ type: 'distributed', region: reg(), vector: force() });
      s.loads[i].region = reg();
      return { setup: s, nodeId: `load/${i}` };
    }
    case 'pressure': return load({ type: 'pressure', region: reg(), p_MPa: 1 });
    case 'bearing': return load({ type: 'bearing', region: reg(), force: force() });
    case 'remote_force': return load({ type: 'remote', region: reg(), force: force(), moment: [0, 0, 0], at: [0, 0, 0], coupling: 'distributing' });
    case 'moment': return load({ type: 'remote', region: reg(), force: [0, 0, 0], moment: [0, 0, 1000], at: [0, 0, 0], coupling: 'distributing' });
    case 'rotational': return load({ type: 'centrifugal', rpm: 1000, axis: [0, 0, 1], center: [0, 0, 0] });
    case 'bonded': return conn('bonded', { a: reg(), b: null, tol_mm: 0.05 });
    case 'contact': return conn('contact', { a: reg(), b: null, friction: 0.2, stiffness: null });
    case 'bolt': return conn('bolt', { head: reg(), thread: null, d_mm: 8, preload_N: boltPreloadFor('M8'), E_MPa: 200000 });
    case 'pin': return conn('pin', { a: reg(), b: null, dofs: [1, 2, 3], k_N_per_mm: null });
    case 'face_sizing': {
      (s.mesh.local ??= []).push({ faces: [...faces], size_mm: sig2((s.mesh.size_mm || 5) / 3) });
      return { setup: s, nodeId: `mesh/local/${s.mesh.local.length - 1}` };
    }
    case 'mating_part': {
      const mp = (s.mating_parts ??= []);
      // opts.mating: the STEP name the console uploaded for this part (inputs/<name>.step); none: the placeholder row
      const stem = opts.mating || '';
      const taken = mp.map((x) => x.name);
      mp.push({ name: stem && !taken.includes(stem) ? stem : uniq(stem || 'Mating Part', taken), step: stem ? `inputs/${stem}.step` : 'inputs/mating.step' });
      const k = sig2(elementSize(opts.shape) / elementSize(opts.props)); if (k > 0 && k < Infinity && Math.abs(k - 1) > 0.1) mp[mp.length - 1].mesh_scale = k;   // a small pin in a large plate, or a small bracket on a large block: each body gets elements of its own size
      return { setup: s, nodeId: `geometry/mp/${mp.length - 1}` };
    }
    case 'named_selection': {
      let n = Object.keys(s.regions).length + 1;
      while (`NS_${n}` in s.regions) n++;
      s.regions[`NS_${n}`] = { faces: [...faces] };
      return { setup: s, nodeId: `ns/NS_${n}` };
    }
    case 'probe': {
      const an = s.analysis || 'static';
      // the next free number from 1, and a static probe scoped to the picked faces (none picked: the Scope asks for them),
      // never a copy of the Verdict stress probe over the whole part
      let n = 1; s.probes ??= {};
      while (`probe_${n}` in s.probes) n++;
      s.probes[`probe_${n}`] = v2probe(an === 'modal' ? 'F' : an === 'buckle' ? 'BF' : 'S', ['modal', 'buckle'].includes(an) ? {} : { region: reg() });
      return { setup: s, nodeId: `probe/probe_${n}` };
    }
    case 'step': {
      // the first Add load case wraps the loads already there into Load case 1 (they are not new); with no load there is nothing to wrap, so one click adds one case
      if (!s.steps && (s.loads || []).length) {
        s.steps = [{ name: 'Load case 1', loads: s.loads }]; delete s.loads;
      } else if (!s.steps) { s.steps = []; delete s.loads; }
      // a new load case starts empty: the user adds its load (nothing is pre-filled)
      s.steps.push({ name: uniq('Load case', s.steps.map((x) => x.name)), loads: [] });
      return { setup: s, nodeId: `step/${s.steps.length - 1}` };
    }
    default: return { setup: s, nodeId: opts.nodeId };
  }
}

// A body leaves the setup with everything that needs it: the faces picked on it, and each row that has no face left. also: the ids of those rows, as the setup had them.
function removeBody(s0, name) {
  let s = s0; const also = [];
  const cut = (r, seen = []) => {   // the region without the body's faces; null when nothing of it is left
    if (typeof r === 'string') return s.regions?.[r] && !seen.includes(r) && cut(s.regions[r], [...seen, r]) === null ? null : r;
    if (!isObj(r)) return r;
    if (r.body === name) return null;
    const k = ['or', 'and', 'not'].find((x) => Array.isArray(r[x])); if (!k) return r;
    const L = r[k].map((x) => cut(x, seen)), left = L.filter((x) => x !== null); return !left.length || k === 'and' && left.length < L.length ? null : left.length < L.length ? { ...r, [k]: left } : r;
  };
  const lost = (x, keys = ['region']) => { let no = false; for (const k of keys) if (x[k] != null) { const r = cut(x[k]); if (r === null) no = true; else x[k] = r; } return no || x.body === name; };
  const ids = [...(s.bcs || []).map((b, i) => lost(b) && `bc/${i}`), ...(s.loads || []).map((l, i) => lost(l) && `load/${i}`), ...(s.steps || []).flatMap((t, j) => (t.loads || []).map((l, i) => lost(l) && `step/${j}/load/${i}`)),
    ...(s.connections || []).map((c, i) => lost(c, ['a', 'b', 'head', 'thread']) && `conn/${i}`), ...Object.entries(s.probes || {}).map(([n, p]) => lost(p) && `probe/${n}`)].filter(Boolean);
  const keep = (L) => L?.map((x) => (isObj(x) && 'region' in x ? { ...x, region: cut(x.region) } : cut(x))).filter((x) => x !== null && x.region !== null);
  if (s.preload?.loads) s.preload.loads = s.preload.loads.filter((l) => !lost(l)); if (s.criteria?.exclude) s.criteria.exclude = keep(s.criteria.exclude); if (s.topology?.keep) s.topology.keep = keep(s.topology.keep);
  const dead = Object.keys(s.regions || {}).filter((n) => cut(n) === null); for (const n of Object.keys(s.regions || {})) if (!dead.includes(n)) s.regions[n] = cut(s.regions[n]); for (const n of dead) delete s.regions[n];
  s.mating_parts = s.mating_parts.filter((p) => p.name !== name);
  for (const x of ids.sort((a, b) => b.localeCompare(a, 'en', { numeric: true }))) { also.unshift(x); s = remove(s, x).setup ?? s; }   // from the last to the first: the numbers of those before stay
  if (!preloads(s)) delete s.preload;
  return { setup: s, also };
}

export function remove(setup, id) {
  const s = clone(setup), p = id.split('/');
  if (p[0] === 'ns') {
    const n = p.slice(1).join('/');
    delete s.regions[n];
    let used = false;
    mapRefs(s, (x) => { if (x === n) used = true; return x; });
    return used ? { error: `Named Selection "${n}" is still used by another item` } : { setup: s };
  }
  if (p[0] === 'probe') {
    const n = p.slice(1).join('/');
    delete s.probes[n];
    if (s.convergence?.probes) s.convergence.probes = s.convergence.probes.filter((x) => x !== n);
    if (s.criteria?.stress_probe === n) delete s.criteria.stress_probe;
    if (s.checks) s.checks = s.checks.filter((c) => c.probe !== n);
    return { setup: s };
  }
  if (id === 'criteria' || id === 'fatigue' || id === 'convergence') { delete s[id]; return { setup: s }; }
  const sl = slot(s, id);
  if (!sl) return { error: 'This item cannot be deleted' };
  if (id.startsWith('geometry/mp/')) return removeBody(s, sl[0][sl[1]].name);
  const [arr, i] = sl, gone = arr[i];
  arr.splice(i, 1);
  if (p[0] === 'conn' && (gone.type === 'bolt' || gone.type === 'pin')) { // a fastener's own regions go with it (unless another item still uses one)
    for (const n of [gone.head, gone.thread, gone.a, gone.b]) {
      if (typeof n !== 'string' || !s.regions?.[n]) continue;
      let used = false;
      mapRefs(s, (x) => { if (x === n) used = true; return x; });
      if (!used) delete s.regions[n];
    }
  }
  if (p[0] === 'conn' && !preloads(s)) delete s.preload;
  if (p[0] === 'bc' && gone.name && !(s.bcs || []).some((b) => b.name === gone.name)) {   // a movement goes with the support it moves
    const stays = (l) => l.type !== 'move' || l.support !== gone.name; if (s.loads) s.loads = s.loads.filter(stays); for (const st of s.steps || []) if (st.loads) st.loads = st.loads.filter(stays);
    if (s.preload?.loads) { s.preload.loads = s.preload.loads.filter(stays); if (!preloads(s)) delete s.preload; }
  }
  if (p[0] === 'step' && p.length === 2) {
    for (const pr of Object.values(s.probes || {})) if (pr.step === gone.name) delete pr.step;
    if (s.fatigue?.steps) s.fatigue.steps = s.fatigue.steps.filter((x) => x !== gone.name);
    if (s.combinations) { for (const c of s.combinations) delete c.factors?.[gone.name]; s.combinations = s.combinations.filter((c) => Object.keys(c.factors || {}).length); if (!s.combinations.length) delete s.combinations; }
    if (!s.steps.length) { delete s.steps; s.loads = []; }
  }
  return { setup: s };
}

// bring back a criteria / fatigue / convergence definition that was removed
export function addDef(setup, id) {
  const s = clone(setup);
  if (id === 'criteria') s.criteria = { stress_probe: Object.keys(s.probes || {}).find((k) => judges(s.probes[k])) ?? '', sf_required: 1.5 };
  else if (id === 'fatigue') s.fatigue = {};
  else if (id === 'convergence') s.convergence = { probes: [], tol_pct: 5 };
  else return { setup: s };
  return { setup: s, nodeId: id };
}

export function duplicate(setup, id) {
  const s = clone(setup), p = id.split('/');
  if (p[0] === 'ns' || p[0] === 'probe') {
    const bag = p[0] === 'ns' ? s.regions : s.probes, n = p.slice(1).join('/');
    let k = `${n}_copy`; while (k in bag) k += '_copy';
    bag[k] = clone(bag[n]);
    return { setup: s, nodeId: `${p[0]}/${k}` };
  }
  const sl = slot(s, id);
  if (!sl) return { setup: s, nodeId: id };
  const [arr, i] = sl, c = clone(arr[i]);
  if (p[0] === 'conn') c.name = uniq(LABEL[c.type] ?? 'Connection', arr.map((x) => x.name));
  else if (p[0] === 'step' && p.length === 2) c.name = uniq('Load case', arr.map((x) => x.name));
  else if (c.name) c.name += ' copy';
  arr.splice(i + 1, 0, c);
  p[p.length - 1] = String(i + 1);
  return { setup: s, nodeId: p.join('/') };
}

// Fasteners from a clicked hole. Sizes are ISO coarse; As is the tensile stress area (mm^2).
const BOLT_SIZES = [[3, 5.03], [4, 8.78], [5, 14.2], [6, 20.1], [8, 36.6], [10, 58], [12, 84.3], [16, 157], [20, 245], [24, 353], [30, 561], [36, 817]];
// the size a hole takes: the largest M size whose nominal diameter fits in the hole (8.4 -> M8, 9 -> M8); null when none fits
export function boltSizeFor(dMm) {
  const hit = BOLT_SIZES.filter(([m]) => m <= dMm + 1e-9);
  return hit.length ? `M${hit[hit.length - 1][0]}` : null;
}
// default preload: 75 % of the proof load of class 8.8 (joints.py: 580 MPa up to M16, 600 MPa above), down to a full 100 N, so class 8.8 carries it (M8 -> 15900 N)
export function boltPreloadFor(size) {
  const row = BOLT_SIZES.find(([m]) => `M${m}` === size);
  return row ? Math.floor((0.75 * (row[0] > 16 ? 600 : 580) * row[1]) / 100) * 100 : null;
}
export function swapEnds(c) { [c.head, c.thread, c.head_mm, c.nut_mm] = [c.thread, c.head, c.nut_mm, c.head_mm]; for (const k of ['head_mm', 'nut_mm']) if (c[k] == null) delete c[k]; }   // a washer stays on its side

// A mating-part face has no CAD face id, so a click on one picks a patch: the triangles joined to the clicked one on the same body
// that lie in the same plane (flat) or on the same round wall (curved). The patch is written in the existing region schema, tagged
// with the body: a flat face is plane + box, a round wall is cylinder + box along its axis.
// Returns { ok, body, tris, region, label } or { ok: false, error }.
export function mateFaceOf(data, seed) {
  const { vertices: VX, triangles: TR, tri_body: TB = [], tri_face: TF = null, bodies = [] } = data;
  const nT = TR.length / 3;
  if (!(seed >= 0 && seed < nT) || !(TB[seed] >= 0)) return { ok: false, error: 'Not a mating part face.' };
  const body = TB[seed], name = bodies[body] ?? 'PART';
  const P = (v) => [VX[v * 3], VX[v * 3 + 1], VX[v * 3 + 2]];
  const tri = (t) => [TR[t * 3], TR[t * 3 + 1], TR[t * 3 + 2]];
  const nrm = (t) => {
    const [a, b, c] = tri(t).map(P), u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(...n) || 1;
    return n.map((x) => x / l);
  };
  const key = (v) => P(v).map((x) => x.toFixed(4)).join(',');
  const byVert = new Map();
  for (let t = 0; t < nT; t++) if (TB[t] === body) for (const v of tri(t)) { const k = key(v); if (!byVert.has(k)) byVert.set(k, []); byVert.get(k).push(t); }
  const grow = (ok) => {
    const seen = new Set([seed]), queue = [seed], out = [];
    while (queue.length) { const t = queue.pop(); out.push(t); for (const v of tri(t)) for (const u of byVert.get(key(v)) || []) if (!seen.has(u) && ok(u)) { seen.add(u); queue.push(u); } }
    return out;
  };
  const r3 = (x) => Math.round(x * 1000) / 1000, AXN = 'xyz';
  const range = (tris, i) => { const xs = tris.flatMap((t) => tri(t).map((v) => P(v)[i])); return [r3(Math.min(...xs)), r3(Math.max(...xs))]; };
  // with the face of every triangle known (tri_face) the face is exactly those triangles, however round it is; without it the face is grown from the clicked triangle
  const own = TF && Array.from({ length: nT }, (_, t) => t).filter((t) => TB[t] === body && TF[t] === TF[seed]), n0 = nrm(seed), even = !own || own.every((t) => nrm(t).reduce((s, x, i) => s + x * n0[i], 0) > 0.999), ai = even ? n0.findIndex((x) => Math.abs(x) > 0.95) : -1;
  if (ai >= 0) {
    const at = P(tri(seed)[0])[ai];
    const tris = own || grow((u) => Math.abs(nrm(u)[ai] * Math.sign(n0[ai]) - 1) < 0.02 && tri(u).every((v) => Math.abs(P(v)[ai] - at) <= 1e-3));
    const box = {}; [0, 1, 2].filter((i) => i !== ai).forEach((i) => { box[AXN[i]] = range(tris, i); });
    return { ok: true, body: name, tris, label: `${name}: flat face at ${AXN[ai]} = ${r3(at)}`, region: { and: [{ plane: { axis: AXN[ai], at: r3(at) } }, { box }], body: name } };
  }
  const curved = (t) => Math.max(...nrm(t).map(Math.abs)) < 0.95;
  if (own ? even : !curved(seed)) return { ok: false, error: 'This face is slanted: it cannot be written as a plane. Use a box region instead.' };
  const tris = own || grow(curved);
  const nsq = [0, 0, 0]; for (const t of tris) nrm(t).forEach((x, i) => { nsq[i] += x * x; });
  const k = nsq.indexOf(Math.min(...nsq)), p = (k + 1) % 3, q = (k + 2) % 3;
  const cv = [...new Set(tris.flatMap(tri))].map(P), mid = (i) => { const xs = cv.map((v) => v[i]); return (Math.min(...xs) + Math.max(...xs)) / 2; };
  // the circle that fits the points best, so part of a round wall has its true middle too
  const mp = mid(p), mq = mid(q), m = [0, 0, 0, 0, 0, 0, 0, 0]; for (const v of cv) { const x = v[p] - mp, y = v[q] - mq, z = x * x + y * y; [x * x, x * y, y * y, x, y, x * z, y * z, z].forEach((w, i) => { m[i] += w / cv.length; }); }
  const a = m[0] - m[3] * m[3], b = m[1] - m[3] * m[4], c = m[2] - m[4] * m[4], e = (m[5] - m[3] * m[7]) / 2, f = (m[6] - m[4] * m[7]) / 2, det = a * c - b * b || 1;
  const cp = mp + (e * c - f * b) / det, cq = mq + (a * f - b * e) / det, rs = cv.map((v) => Math.hypot(v[p] - cp, v[q] - cq)), R = rs.reduce((s, x) => s + x, 0) / rs.length;
  if (Math.max(...rs) - Math.min(...rs) > 0.04 * R + 0.02) return { ok: false, error: 'This round face is not a plain cylinder wall: pick a flat face or a hole wall.' };
  const center = [0, 0, 0]; center[p] = r3(cp); center[q] = r3(cq); center[k] = r3(mid(k));
  return { ok: true, body: name, tris, label: `${name}: round wall r ${r3(R)}`, region: { and: [{ cylinder: { center, axis: AXN[k], radius: r3(R) } }, { box: { [AXN[k]]: range(tris, k) } }], body: name } };
}

// ---------- picking faces in the 3D view (S4) ----------
// faces of a region as the engine reads it (a named selection or an inline { faces })
const regFaces = (s, r) => ((typeof r === 'string' ? s?.regions?.[r]?.faces : isObj(r) ? r.faces : null) || []).map(Number);
const isLoadId = (id) => /^load\/|^step\/\d+\/load\//.test(id || '');
// The scope check run on EVERY pick (3D click, list tick, Apply). Returns a short message naming the conflict, or null.
// The same face on a support and a load, or on both sides of a bolt or pin, is refused. `key` is the Geometry row being edited.
// What each pick tool accepts, said once: a bolt goes through a hole, so a click for a bolt takes the round wall of a hole; its Head row,
// once the user works in that row, takes any face (the flat seat under the head, as the row's hint says); every other tool takes any face.
// `key` is the Geometry row the user chose (null or undefined: no row chosen yet, the click is the bolt's hole).
// `curved(f)` answers true (round), false (flat) or null (unknown: then the pick is not refused on its shape).
export const pickAccepts = (setup, nodeId, key) => (/^conn\//.test(nodeId || '') && getItem(setup, nodeId)?.type === 'bolt' && key !== 'head' ? { kind: 'hole', what: 'the round wall of a hole' } : { kind: 'face', what: 'any face' });
export function pickConflict(setup, nodeId, key, ids, name = (f) => `Face ${f}`, curved = () => null, chosen = key) {
  const s = setup; if (!s || !nodeId) return null;
  const it = getItem(s, nodeId); if (!it) return null;
  const want = (ids || []).map(Number).filter((f) => Number.isInteger(f) && f >= 0);
  if (!want.length) return null;
  const hit = (faces) => want.filter((f) => faces.includes(f));
  const nm = (fs) => fs.map(name).join(', ');
  const live = (x) => x && !x.suppressed;
  if (isLoadId(nodeId)) {
    const held = (s.bcs || []).filter((b) => live(b) && bcKind(b) === 'fixed').flatMap((b) => regFaces(s, b.region));
    const bad = hit(held);
    if (bad.length) return `${nm(bad)} ${bad.length > 1 ? 'are' : 'is'} already held by a Fixed Support. Pick another face for this load.`;
  } else if (nodeId.startsWith('bc/') && bcKind(it) === 'fixed') {
    const loaded = loadRefs(s).filter((r) => live(r.item)).flatMap((r) => regFaces(s, r.item.region));
    const bad = hit(loaded);
    if (bad.length) return `${nm(bad)} ${bad.length > 1 ? 'carry' : 'carries'} a load. Pick another face to hold.`;
  } else if (nodeId.startsWith('conn/')) {
    const flat = pickAccepts(s, nodeId, chosen).kind === 'hole' ? want.filter((f) => curved(f) === false) : [];
    if (flat.length) return `${nm(flat)} ${flat.length > 1 ? 'are' : 'is'} flat, not the round wall of a hole. Click the round wall of the hole the bolt goes through.`;
    const pair = { head: 'thread', thread: 'head', a: 'b', b: 'a' }[key];
    const cap = (k) => ({ head: 'Head', thread: 'Thread', a: 'Scope A', b: 'Scope B' })[k];
    const bad = pair ? hit(regFaces(s, it[pair])) : [];
    if (bad.length) return `${nm(bad)} ${bad.length > 1 ? 'are' : 'is'} already the ${cap(pair)} of ${it.name || (it.type === 'bolt' ? 'this bolt' : 'this connection')}. Pick a different face for the ${cap(key)}.`;
  }
  return null;
}
