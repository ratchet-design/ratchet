// report.md in the reader's words, from the results record: one text for report.html and the part page's Report pane.
// The engine's verdict prose is replaced by the record's sentences, probe keys read as words, convergence rows carry units.
import { engineWords, unbalanced, verdictOn, leftOpen, nameRegions, mathText, lowestSf } from './status.js';
import { digits } from './numfmt.js';
import { overallLine, tidy, vmPeakName, exNames, singRegion, verdictOf } from './fea-model.js';
export const f2 = (v, need) => (v == null || isNaN(v) ? '–' : Number(v).toFixed(digits(v, need)));
export const rq = (v) => (v == null || isNaN(v) ? '–' : String(+Number(v).toFixed(2))); // required SF as the part page prints it: 1.5, not 1.50
export const f1 = (v) => (v == null || isNaN(v) ? '–' : (+Number(v).toPrecision(4)).toLocaleString('en-US', { maximumFractionDigits: 20 })); // stresses: 4 significant figures, as the part page prints them
// FAIL only when the value is below the required value; null when either is missing
const meets = (v, req) => (Number.isFinite(v) && Number.isFinite(req) ? v >= req : null);
const word = (ok) => (ok == null ? '' : ok ? 'PASS' : 'FAIL');
// a point in words, never a node id: "x, y, z = 18.00, 6.48, 36.99 mm"
// 4 significant figures, the digits the part page's Results panel gives for the same point (0.495, not 0.49)
export const xyz = (p) => (Array.isArray(p) ? `x, y, z = ${p.map((c) => { const n = Number(c); return Math.abs(n) < 1e-3 ? '0' : String(+n.toPrecision(4)); }).join(', ')} mm` : '');

// '[-2.753e-14, 4,000, 0.0]' -> '[0, 4,000, 0]': near-zero entries read 0 (relative to the largest entry), the rest keep their own digits
export function tidyVec(m, body) {
  const parts = body.split(/,\s+/), vals = parts.map((p) => Number(p.replace(/,/g, '')));
  if (parts.length < 2 || vals.some((x) => !Number.isFinite(x))) return m;
  const big = Math.max(...vals.map(Math.abs));
  return `[${parts.map((p, i) => (Math.abs(vals[i]) <= Math.max(1e-6, big * 1e-9) ? '0' : /e/i.test(p) ? String(+vals[i].toPrecision(4)) : p.replace(/^(-?\d+)\.0+$/, '$1'))).join(', ')}]`;
}
// The verdict sentences, written from the record. They replace the engine's own prose in report.md.
// an untrusted run (its two stresses disagree) gets one verdict word everywhere: UNTRUSTED, never PASS or FAIL
// old: '' for current results, else whose they are ("previous setup", "earlier revision")
// Out-of-date wording has one builder: the banner above the report says whose results these are (once), every verdict word below only says "was PASS"
export const wasWord = (word) => `was ${word}`;
export function verdict(r, untrusted, old = '', dfm = null) {
  const out = {};
  const vd = verdictOf(r, { dfm, old, untrusted });
  const word = (ok, v) => (untrusted ? 'UNTRUSTED (check again)' : ok == null ? '' : verdictOn(ok, r, v) === 'not proven' ? (old ? wasWord('NOT PROVEN') : `NOT PROVEN (an estimate: the ${unbalanced(r) ? 'forces do not balance' : 'mesh did not converge'})`) : old ? wasWord(ok ? 'PASS' : 'FAIL') : ok ? 'PASS' : 'FAIL');
  const sf = r.sf;
  if (sf && Number.isFinite(sf.value)) {
    const ex = sf.exclude?.length ? `; left out of the verdict: ${exNames(sf).join(', ')}` : '';
    const at = sf.at?.xyz ? ` at ${xyz(sf.at.xyz)}${sf.at.step != null ? `, load case ${sf.at.step}` : ''}` : '';
    const ok = meets(sf.value, sf.required);
    // where the peak sits, as report.md says it: in a connection region, or on a held face (the caveat was dropped)
    const sing = sf.at?.connection ? `; the point lies in the joint ${sf.at.connection}${singRegion(sf.at) ? ` (${singRegion(sf.at)})` : ''}, where a calculated stress is often higher than the real one` : sf.at?.support ? `; the point lies on the held face ${sf.at.support}, where a calculated stress is often higher than the real one` : '';
    out.sf = `Safety factor ${f2(sf.value, sf.required)}${lowestSf(r).of ? ' of the main part' : ''} ${sf.by === 'pressure' ? 'from the mean contact pressure at the sharp contact edge' : `(${sf.rule === 'brittle' ? 'tensile strength' : sf.rule === 'fibre' ? 'smallest strength of the fibre material' : 'yield'} ${sf.yield_MPa} / verdict stress ${f1(sf.stress_MPa)} MPa)${at}${sing}`}${ex}${sf.convergence_probe === false ? '; this stress is not among the values compared between the two meshes, so it is not shown that a finer mesh would give the same' : ''}. Required ${rq(sf.required)}: ${ok && !untrusted && leftOpen(r, 'sf') ? (old ? wasWord('NOT PROVEN') : 'NOT PROVEN') : word(ok, sf.value)}.${vd.unsettled ? ` ${vd.unsettled}` : ''}${r.contact_edge ? ` ${r.contact_edge.sentence}` : ''}`;
  }
  const fa = r.fatigue;
  if (fa && Number.isFinite(fa.n_min)) {
    const ok = meets(fa.n_min, fa.required);
    out.fatigue = `Lowest fatigue safety factor ${f2(fa.n_min, fa.required)}${fa.xyz ? ` at ${xyz(fa.xyz)}` : ''} (alternating stress ${f1(fa.sa_MPa)} MPa, mean stress ${f1(fa.sm_MPa)} MPa). Required ${rq(fa.required)}: ${word(ok)}.`;
    // hot spots that tie with the minimum to 4 figures: named by position, so a figure that marks another spot still agrees
    const tie = (fa.spots || []).filter((s) => s.node !== fa.node && Number.isFinite(s.n) && s.n.toPrecision(4) === fa.n_min.toPrecision(4));
    if (tie.length) out.fatigue += ` The same minimum (${fa.n_min.toPrecision(4)}) is also reached at ${tie.map((s) => xyz(s.xyz)).join('; ')}.`;
  }
  // a pass with no SF, fatigue or checks behind it says so (fea-model.js sfMissing, the part page's rule too)
  out.overall = old && !untrusted ? '' : overallLine(r, untrusted, old, dfm);   // out of date: the banner and the Overall row say it, not a third sentence
  return out;
}

// The worst value of a probe over all load steps of one mesh level, and its step: {v, step}; a single-step run gives its probe value and no step
export function wholePeak(lv, probe) {
  const st = Object.entries(lv?.steps || {}).filter(([, p]) => Number.isFinite(p?.[probe]));
  // steps that tie at the peak (a fully reversed load) are all named: "pos and neg", as the Activity log says it
  if (st.length > 1) { const v = Math.max(...st.map(([, p]) => p[probe])), same = (x) => Math.abs(x - v) <= 5e-6 * Math.abs(v); return { v, step: st.filter(([, p]) => same(p[probe])).map(([k]) => k).join(' and ') }; }
  const v = lv?.probes?.[probe];
  return { v: Number.isFinite(v) ? v : null, step: null };
}

// The stress a safety factor must stand on (contract.py judged_stress): of a shaken part the one the engine judged, a preload included. Its probes hold the swing alone, for random shaking 1 x RMS.
export function judgedStress(r) {
  const L = r?.levels?.fine || {}, an = r?.analysis;
  if (['harmonic', 'random', 'shock'].includes(an)) {
    if (L.judged) return L.judged.stress_MPa;
    if (L.preload || r.preload || r.sf?.exclude?.length) return null;
    if (an === 'random') return L.random?.probes?.[r.sf?.probe || 'vm_max']?.sigma ?? null;
  }
  return L.probes?.vm_max;
}
// What that stress is made of, in words: "3 × RMS", "preload + 3 × RMS, added at that point …"; '' for a part that is not shaken
function judgedWords(r) {
  const j = r?.levels?.fine?.judged; if (!j) return '';
  const swing = j.sigma ? `${j.sigma} × RMS` : r.analysis === 'shock' ? 'the combined peak' : `the swing at ${j.case.replace('f=', '')}`;
  return Number.isFinite(j.steady_MPa) ? `preload + ${swing}, added at that point (the preload alone gives ${f1(j.steady_MPa)} MPa there)` : swing;
}

// The safety-factor stress is not the finest-mesh vm_max in general; say so when they differ by more than 1%.
// The SF stress is the sf.probe value at sf.at.step on the finest mesh. If the recorded stress does not match it, the data cannot explain the gap: say the run is inconsistent.
export function stressNote(r) {
  const stress = r.sf?.stress_MPa;
  const vm = judgedStress(r), j = r.levels?.fine?.judged;
  if (!Number.isFinite(stress) || !Number.isFinite(vm) || vm === 0) return '';
  const diff = (Math.abs(stress - vm) / vm) * 100;
  if (j && diff <= 1 && exNames(r.sf).length) return `The safety factor uses the peak stress outside the excluded regions (${exNames(r.sf).join(', ')}): ${f1(stress)} MPa, ${judgedWords(r)}.`;
  if (j && diff <= 1) return j.sigma || Number.isFinite(j.steady_MPa) ? `The safety factor uses ${f1(stress)} MPa: ${judgedWords(r)}. The pictures show ${j.sigma ? 'the RMS' : 'the shaking'} alone.` : '';
  if (diff <= 1) return '';
  const probe = r.sf.probe || 'vm_max', step = r.sf.at?.step;
  const excl = exNames(r.sf), ref = j ? vm : r.levels?.fine?.probes?.[probe] ?? vm;
  // criteria.exclude: the SF uses the peak outside those regions, so it sits at or below the probe over the whole part (server.py consistency)
  // the whole-part peak is the worst step's, with that step named, as job_results says it (the last step's peak was shown next to another step's verdict)
  const pk = wholePeak(r.levels?.fine, probe);
  if (!j && excl.length && stress <= Math.max(ref, vm, pk.v ?? 0) * 1.01) return `The safety factor uses the peak stress outside the excluded regions (${excl.join(', ')}): ${f1(stress)} MPa${step ? ` at step ${step}` : ''}. The peak over the whole part, excluded regions included, is ${f1(pk.v ?? vm)} MPa${pk.step ? ` at step${pk.step.includes(' and ') ? 's' : ''} ${pk.step}${pk.step.includes(' and ') ? ' (equal)' : ''}` : ''}.`;
  // a single-step run has no levels.fine.steps: its probe value on the finest mesh is the one to match (server.py consistency)
  const steps = r.levels?.fine?.steps, hasStep = !!(step && steps?.[step]);
  const stepVal = hasStep ? steps[step][probe] : ref;
  const near = (v) => Number.isFinite(v) && v !== 0 && Math.abs(stress - v) / Math.abs(v) <= 0.01;
  if (hasStep && near(stepVal)) return `The safety factor uses ${probe} at step ${step} (${f1(stress)} MPa), which differs from the finest-mesh vm_max (${f1(vm)} MPa) by ${diff.toFixed(2)}%.`;
  if (near(ref)) return `The safety factor uses ${probe} (${f1(stress)} MPa), which differs from the finest-mesh vm_max (${f1(vm)} MPa) by ${diff.toFixed(2)}%.`;
  const s = r.sf.value, ok = Number.isFinite(r.sf.yield_MPa) ? r.sf.yield_MPa / vm : null;
  return `**Untrusted.** The safety factor uses ${probe}${step ? ` at step ${step}` : ''} = ${f1(stress)} MPa, but ${probe} = ${f1(stepVal)} MPa here (finest mesh, ${f1(vm)} MPa, ${diff.toFixed(2)} % apart; left out: ${r.sf.exclude?.length ? exNames(r.sf).join(', ') : 'nothing'}).${ok ? ` From that stress it would be ${f2(ok)}, not ${f2(s)}.` : ''} Check again.`;
}
// Fatigue n_min below every listed hot spot is the same kind of mismatch.
function fatigueNote(r) {
  const fa = r.fatigue, n = fa?.spots?.map((s) => s.n).filter(Number.isFinite);
  if (!n?.length || !Number.isFinite(fa.n_min) || fa.n_min >= Math.min(...n) - 0.01) return '';
  return `**Untrusted:** the lowest fatigue safety factor ${f2(fa.n_min)} is lower than every listed spot (lowest ${f2(Math.min(...n))}).`;
}

// the unit of one probe: displacement probes (field U) are mm, stress probes (field S) MPa, a modal probe f1, f2 ... Hz; unknown = none
export function probeUnit(key, probes) {
  const f = probes?.[key]?.field;
  return f === 'U' ? 'mm' : f === 'S' ? 'MPa' : /^f\d+$/.test(key) ? 'Hz' : '';
}
// a report table row that is about one probe (its first cell is the probe's name) names the unit there, so no number in a Checks,
// Convergence or Probe table stands without its unit; header and separator rows, and rows of other tables, stay as written
export function unitRows(src, probes) {
  if (!src || !probes) return src;
  return src.replace(/^\|\s*([A-Za-z_][\w.-]*)\s*\|/gm, (m, k) => { const u = probes[k] ? probeUnit(k, probes) : ''; return u ? `| ${k} (${u}) |` : m; });
}
// b: the part bundle (report, results, setup); untrusted: the run's two stresses disagree; oldWord: '' for current results, else "earlier revision" / "previous setup"
// said: the page already states the refinement passes and why they stopped (report.html's banner), so the body leaves them out
export function reportSource(b, untrusted = false, oldWord = '', said = false) {
  const r = b.results;
  const v = r ? verdict(r, untrusted, oldWord, b.dfm) : {};
  let src = tidy((b.report || '').replace(/<!--[\s\S]*?-->/g, ''));
  if (said) { src = src.replace(/^Mesh refined by the engine:.*$\n?/m, ''); if (v.overall) v.overall = v.overall.split('\n')[0]; }
  // the engine's prose verdict lines and its spots table are replaced by the record's sentences
  const note = r ? stressNote(r) : '';
  src = src.replace(/^Safety factor .*$/m, () => (v.sf ? `${v.sf}${note ? ` ${note}` : ''}` : ''))
    .replace(/^Fatigue \(.*$/m, () => (v.fatigue ? `${v.fatigue}${r && fatigueNote(r) ? ` ${fatigueNote(r)}` : ''}` : ''))
    .replace(/^\| Spot \|[^\n]*\n(?:\|[^\n]*\n?)*/m, '')
    .replace(/( ?)Overall: \*\*(PASS|FAIL|CHECKED|SF NOT COMPUTED|NOT JUDGED|NOT PROVEN)\*\*(?: \((?:the run finished|the lowest safety factor)[^)]*\))?(\.?)/, (m, sp, w, dot) => (v.overall ? sp + v.overall + dot : '')) // the engine's own sentence about a run that nothing judges too
    // one convergence table: the engine's later "Probe | Coarse | Fine" table folds into it, every row with its change
    .replace(/^(\| Convergence[^\n]*\n\|[-| ]+\|\n(?:\|[^\n]*\n)*)([\s\S]*?)^\| Probe \| Coarse \| Fine \|[ \t]*\n\|[-| ]+\|[ \t]*\n((?:\|[^\n]*(?:\n|$))*)/m, (m, conv, mid, rows) => {
      const have = new Set([...conv.matchAll(/^\| ([^|]+?) \|/gm)].map((x) => x[1]));
      const extra = rows.split('\n').map((l) => l.split('|').map((x) => x.trim())).filter((x) => x[1] && !have.has(x[1])).map(([, k, a, b]) => {
        // from the unrounded level values and the engine's own rule (fine / coarse - 1, as change_pct), never the 5-figure table text
        const lv = r?.levels || {}, pa = lv.coarse?.probes?.[k], pb = lv.fine?.probes?.[k];
        const ch = typeof pa === 'number' && typeof pb === 'number' ? (pa ? (pb / pa - 1) * 100 : pb ? Infinity : 0) : ((n) => (n(b) / n(a) - 1) * 100)((s) => +String(s).replace(/[, ]/g, ''));   // table text may carry thousands commas
        // the cells too: the unrounded values, so tidy() rounds 36.3745 to 36.37 as the verdict row, not the 5-figure 36.375 to 36.38
        const cv = (v, t) => (typeof v === 'number' && Number.isFinite(v) ? tidy(String(v)) : t);
        return `| ${k} | ${cv(pa, a)} | ${cv(pb, b)} | ${Number.isFinite(ch) ? `${ch > 0 ? '+' : ''}${ch.toFixed(2)}%` : 'n/a'} | Shown, not compared with this limit |\n`;
      });
      return conv + extra.join('') + mid;
    })
    // every static convergence row carries its unit, as the modal rows read "f1 (Hz)": a U probe in mm, an S probe and the verdict stress in MPa
    .replace(/^(\| Convergence[^\n]*\n\|[-| ]+\|\n)((?:\|[^\n]*(?:\n|$))*)/m, (m, head, rows) => head + rows.replace(/^\| ([^|]+?) \|/gm, (x, k) => {
      const f = b.setup?.probes?.[k]?.field, u = /^verdict stress\b/.test(k) || f === 'S' ? 'MPa' : f === 'U' ? 'mm' : '';
      return `| ${k}${u && !/\((mm|MPa|Hz)\)$/.test(k) ? ` (${u})` : ''} |`;
    }))
    // the engine's vm_max probe is the stress the SF uses (peak outside excluded zones): one name with the part page
    .replace(/yield \/ vm_max/g, 'yield / verdict stress').replace(/\bvm_max\b/g, r?.sf?.exclude?.length ? vmPeakName(b.setup) : 'Verdict stress').replace(/\bumax\b/g, 'Max displacement')
    // an empty engine field ("Native rebuilds: .") is dropped, not printed
    .replace(/^[^\n:]+:[ \t]*\.[ \t]*$\n?/gm, '')
    // the engine's DFM heading in words: "Manufacturability (3-axis CNC, 6061-T6): no issues"
    .replace(/^(#*\s*)DFM \(([^,)]+)(?:,\s*([^,)]+))?[^)]*\):\s*(\w+)/gim, (m, h, proc, mat, res) => {
      const p = { cnc_3axis: '3-axis CNC', cnc_5axis: '5-axis CNC', fdm: 'FDM print', sla: 'resin print', sheet: 'sheet metal' }[proc.trim().toLowerCase()] || proc.replace(/_/g, ' ');
      const a = (mat || '').trim().split(/\s+/).pop() || '';
      return `${h}Manufacturability (${p}${a ? `, ${/\d/.test(a) ? a.toUpperCase() : a}` : ''}): ${/^clean$/i.test(res) ? 'no issues' : res}`;
    })
    // figure alt texts as words: "fine-mises" is "Von Mises stress contour, fine mesh"
    // a step or mode picture ("fine-rev-umag", "fine--mode-2-umag") names its step or mode too
    .replace(/!\[(coarse|medium|fine)-+(?:([A-Za-z0-9_.-]+)-)?([A-Za-z0-9_]+)\]/g, (m, lv, mid, f) => `![${{ mises: 'Von Mises stress', sf: 'Static safety factor', fatigue_n: 'Fatigue safety factor', fdm_n: 'Print layer safety factor', umag: 'Displacement magnitude' }[f] || f.replace(/_/g, ' ')} contour, ${lv} mesh${mid ? (/^mode-\d+$/.test(mid) ? `, mode ${mid.slice(5)}` : `, step ${mid}`) : ''}]`);
  // display names for the mesh and load lines: "Coarse mesh 2.5 mm", "Force 500 N −Z on TIP" (the part page's names), not the engine's words
  src = src.replace(/Mesh (\S+ mm) coarse, (\S+ mm) fine/g, 'Coarse mesh $1, fine mesh $2').replace(/\bCoarse (\d+ nodes), fine (\d+ nodes)/g, 'Coarse mesh $1, fine mesh $2')
    .replace(/^Loads: force on (.+?), vector \[([^\]]+)\] N\.?$/m, (m, who, vec) => {
      const v = vec.split(',').map(Number);
      if (v.length !== 3 || v.some((x) => !Number.isFinite(x)) || v.filter((x) => x !== 0).length !== 1) return m;   // one axis only: anything else keeps the engine's line
      const i = v.findIndex((x) => x !== 0);
      return `Loads: force ${f1(Math.abs(v[i]))} N ${v[i] > 0 ? '+' : '−'}${'XYZ'[i]} on ${who}`;
    })
    .replace(/^\| Equilibrium \(fine\)/m, '| Equilibrium (fine mesh)');
  src = engineWords(src, r?.sf?.exclude?.length ? vmPeakName(b.setup).replace(/^P/, 'p') : '').replace(/\| (peak|max|von|fatigue|mode|buckling|layer)/g, (m, w) => `| ${w[0].toUpperCase()}${w.slice(1)}`);
  // the check's own source (results.json) fills the Source column over the agent's prose; probe names in table cells read as words
  const srcOf = new Map((r?.checks || []).filter((c) => c.probe && c.source).map((c) => [c.probe, c.source]));
  src = src.split('\n').map((line) => {
    if (!line.startsWith('|')) return line;
    line = line.replace(/\[([-\d.,e+ ]+)\]/g, (m, body) => tidyVec(m, body));   // a vector cell reads as numbers, never raw floats (-2.753e-14 is 0)
    const cells = line.split('|'), s = srcOf.get(cells[1]?.trim());
    if (s && cells.length === 9) cells[6] = ` ${mathText(s)} `;
    // a table cell that is only "None" is an unloaded spot: "unloaded", as the part page reads it
    return cells.map((c) => (c.trim() === 'None' ? ` unloaded ` : c.replace(/\bmid_uz\b/g, 'Mid uz').replace(/\bsig_mid\b/g, 'Sig mid'))).join('|');
  }).join('\n');
  // out-of-date results: every verdict in the agent's prose and tables reads "was ... (earlier revision / previous setup)", never a bare pass
  if (oldWord) {
    src = src.replace(/\| *Pass *\|/g, '| Result |').replace(/(?<!was )\b(PASS|FAIL)\b(?! \()/g, (w) => wasWord(w))
      .replace(/([^\n.|]*)\b(passes|fails)\b([^\n.|]*)\./g, (m, a, w, z) => `${a}${w === 'passes' ? 'passed' : 'failed'}${z}.`);
  }
  return mathText(nameRegions(sections(src), b.setup));
}
// the engine writes the whole analysis under one heading; the report reads one heading per section, put in front of the block that starts it
// (a report that already carries such a heading, or has no engine analysis heading, is left as written)
const SECTIONS = [[/^(?:Static|Modal|Buckling|Eigenvalue|Natural frequencies|Forced vibration|Random vibration|Shock|Heat|Motion over time)\b.*\bmesh\b/im, 'Model and mesh'], [/^\| Check \|/m, 'Checks'], [/^\| Convergence\b/m, 'Convergence'],
  [/^Safety factor\b/m, 'Safety factor'], [/^!\[/m, 'Result plots'], [/^\| Equilibrium\b/m, 'Equilibrium']];
export function sections(src) {
  const m = src.match(/^(#{1,6})\s*Analysis(?: \(engine\))?[ \t]*$/m);
  if (!m) return src;
  const lvl = m[1], at = m.index, rest = src.slice(at + m[0].length);
  const have = (h) => new RegExp(`^#{1,6}\\s*${h}\\b`, 'mi').test(rest);
  let out = rest;
  const marks = SECTIONS.filter(([, h]) => !have(h)).map(([re, h]) => { const x = re.exec(out); return x && [x.index, h]; }).filter(Boolean).sort((a, c) => c[0] - a[0]);
  for (const [i, h] of marks) out = `${out.slice(0, i)}${lvl} ${h}\n\n${out.slice(i)}`;
  return `${src.slice(0, at)}${out.replace(/^\n+/, '')}`.replace(/\n{3,}/g, '\n\n');
}
