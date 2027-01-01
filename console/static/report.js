// Printable report page: report.md plus the verdict numbers from results.json.
// The header, the verdict sentences and the Pass/Fail marks all come from the one results.json record.
import { md } from './md.js';
import { reportSource, unitRows, verdict, wasWord, f1, f2, rq } from './report-text.js';
import { $, esc, sent, engineWords, revStale, CHANGE_WORD, namesStep, resultUnproven, lowestSf, limitsOf, unproven, unbalanced, sideNote, openWhy, meshPassLine, stopReasonOf, singularAt } from './status.js';
import { jointsOf, readyWord, frameMargins, redoGate, meshCheck, sfMissing, unjudged, solvedBare, dfmWhy, failAdviceList, lowestFreq, failReasons, governingBuckle, bucklingReq, solveErrWord, sfName, verdictOf, has3D, queueStateOf } from './fea-model.js';
import { runStatus } from './runstatus.js';
import { AI_NAME_CAP } from './names.js'; import { reportHtml, saveFile } from './report-file.js'; import { ownPictures, leaveOut } from './report-own.js'; import { KEY, probedRows, probedTable } from './studio/probed.js';
import { fig3, inUnits, recordUnits } from './studio/units.js'; import { readIn, loadFront, unitSelect, titleBlock, front, checkedTable, trimRecord, stress } from './report-front.js';
const q = new URLSearchParams(location.search);
const P = q.get('part') || q.get('p');
// the console's one empty-state box (home.css .empty-state, as the parts list): icon, title, one sentence, the way back
const emptyState = (title, sub, enc) => `<div class="empty-state"><svg width="40" height="40" viewBox="0 0 40 40" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 4 34 12v16L20 36 6 28V12z"/><path d="M6 12l14 8 14-8M20 20v16"/></svg><p class="es-title">${esc(title)}</p><p class="es-sub">${sub}</p><a class="btn" href="/studio.html?part=${enc}">Back to the part</a></div>`;
// FAIL only when the value is below the required value; null when either is missing
const meets = (v, req) => (Number.isFinite(v) && Number.isFinite(req) ? v >= req : null);
// the part's status words for the subtitle, from the same rules as the status line everywhere else
const GLABEL = { brief: 'Requirements', concepts: 'Concepts', cad: 'CAD', cad_review: 'CAD review', setup: 'FEA inputs', analysis: 'Analysis', optimize: 'Optimize', report: 'Report', done: 'Done' };
function headerStatus(b, aiLinked) {
  const st = b.status || {}, qs = b.questions || [], state = st.state || '';
  const open = qs.filter((q) => !q.answer && q.blocking !== false).length;
  const answeredNow = !open && state === 'waiting';
  const lastAns = qs.filter((q) => q.answer && q.step === st.gate).sort((x, y) => String(y.answer.at || '').localeCompare(String(x.answer.at || '')))[0];
  const changeGate = answeredNow && lastAns ? redoGate(st.gate, lastAns.answer?.answer) : null;
  const stg = st.gate || 'brief';   // the agent's gate only: a console save or solve never moves it
  const gname = GLABEL[stg] || sent(stg);
  const sv = b.solve || {};
  const solving = sv.state === 'running';
  const qs0 = solving ? queueStateOf(st, sv) : '';
  const svQ = solving && qs0 === 'queued', svStart = solving && qs0 === 'starting';
  const svEnd = Date.parse(sv.end || '');
  const bare = solvedBare(b), solveDone = bare || !solving && (sv.state === 'done' || sv.state === 'failed') && (!st.updated || svEnd > Date.parse(st.updated));
  const inconsRun = !!b.consistency;
  let stShort = open ? 'waiting' : answeredNow ? 'running' : solving ? (svQ ? 'queued' : 'solving') : bare ? 'done' : solveDone ? sv.state : (state || 'new');
  if (inconsRun && !['waiting', 'running', 'solving', 'queued'].includes(stShort)) stShort = 'failed';
  const rqPend = (b.notes || []).some((n) => n.status === 'pending' && /^Re-run request from the console:/.test(n.text || ''));
  const failWord = inconsRun ? (rqPend ? 'Check asked for' : 'Check again') : b.results?.sf?.pass === false ? 'Fail' : solveErrWord(sv);
  // a finished solve whose verdict fails reads as the failure (static, DFM, fatigue, layer, buckling), never as a plain Done beside FAIL (UX-130)
  const r0 = b.results, verdictFail = stShort === 'done' && !inconsRun && !!r0 && verdictOf(r0, { dfm: b.dfm }).state === 'fail';
  const agentOn = (stShort === 'running' || (stShort === 'done' && st.gate !== 'done')) && !!st.agent && !answeredNow;
  const stWord = stShort === 'failed' ? failWord : verdictFail ? 'Fail'
    : agentOn ? `${AI_NAME_CAP} working` : sent(stShort); // a finished job before set_status reads working too
  const aiPaused = !aiLinked && !open && !solving && !changeGate && (answeredNow || stShort === 'running' || stShort === 'new');
  const noAiChange = !aiLinked && !!changeGate && !open && !solving;
  const noModelDone = stShort === 'done' && st.gate !== 'done' && !has3D(b);
  // a console solve or its finished run names the run, not the workflow gate; an unconverged mesh is solved, not proven
  const direct = !open && !changeGate && !answeredNow && (stShort === 'solving' || svQ || (solveDone && stShort === (bare ? 'done' : sv.state)));
  const pill = aiPaused ? readyWord(b)
    : noModelDone ? `Paused · ${gname} · no 3D model`
    : direct ? stWord
    : gname && namesStep(stShort, b) ? `${open ? 'Waiting on you' : changeGate ? CHANGE_WORD : answeredNow ? 'Answered' : stWord} · ${changeGate ? GLABEL[changeGate] : gname}` : stWord;
  const unver = pill === stWord && stShort === 'done' && !!r0 && r0.pass !== false && sfMissing(r0);
  const unprov = !aiPaused && !noModelDone && !open && !changeGate && !answeredNow && resultUnproven(stShort, agentOn && !verdictFail, b);
  const quick = sv.mode === 'coarse' && sv.state === 'done' && !!b.coarse;
  const noRes = pill === stWord && stShort === 'done' && solveDone && !r0 && !quick;
  const oldRes = pill === stWord && stShort === 'done' && !!r0 && !!b.setup_stale;
  const doneWord = oldRes ? 'Done · out of date' : noRes ? 'Done · no result' : '';
  const mr = runStatus({ solve: sv, status: st, meshRun: b.mesh_run }), mlast = !solving && !open && !changeGate && !answeredNow && ['failed', 'stopped'].includes(mr.last?.state) ? mr.last : null;
  const meshWord = svStart && !open && !changeGate && !answeredNow ? 'Starting' : solving && mr.kind === 'mesh' && !svQ && !open && !changeGate && !answeredNow ? 'Meshing' : mlast ? mlast.lead.replace(/\.$/, '') : '';
  return meshWord || (noAiChange ? `${pill} · AI not connected` : doneWord || (unprov ? 'Done · not proven' : unver ? 'Done · unverified' : pill));
}

// the pictures are drawn when they are first asked for: the print waits for them, a minute at most
const busy = async (b, word, f) => { const was = b.textContent; b.disabled = true; b.textContent = word; try { return await f(); } finally { b.textContent = was; b.disabled = false; } };
const fileName = (rev) => { const r = (rev || '').replace(/[^\p{L}\p{N}._-]+/gu, '-').replace(/^[-.]+|[-.]+$/g, ''); return `${P}${r ? `-rev-${r}` : ''}-report`; };
$('print').addEventListener('click', async () => {
  const open = () => [...document.querySelectorAll('.rp img')].filter((i) => !i.complete);
  for (const i of open()) i.loading = 'eager';
  if (open().length) await busy($('print'), 'Waiting for pictures', async () => { for (const end = Date.now() + 60000; open().length && Date.now() < end;) await new Promise((r) => setTimeout(r, 200)); });
  const was = document.title; document.title = fileName($('title').dataset.rev);   // the name the PDF gets
  $('said').textContent = 'For a PDF choose "Save as PDF" as the printer.'; print(); document.title = was;
});
$('save').addEventListener('click', () => busy($('save'), 'Saving…', async () => {
  try { const { html, missing } = await reportHtml(), name = `${fileName($('title').dataset.rev)}.html`; saveFile(new Blob([html], { type: 'text/html' }), name); $('said').textContent = `Saved in your downloads: ${name}${missing ? `. ${missing} picture${missing > 1 ? 's' : ''} could not be drawn.` : ''}`; }
  catch { $('said').textContent = 'The report could not be saved. Is Ratchet still running?'; }
}));
if (!P) { $('body').textContent = 'No part named in the link. Open a part and use its Report button.'; $('print').disabled = true; }
else {
  const enc = encodeURIComponent(P);
  $('back').href = `/studio.html?part=${enc}`;
  $('zip').href = `/api/parts/${enc}/deliverable.zip`;
  // the AI connector's last request decides "waiting for your AI" ; none = not connected
  const aiP = fetch('/api/ai').then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const frontP = loadFront(enc, q.get('units'));   // title block, load cases, setup picture (report.py), in the units chosen
  fetch(`/api/parts/${enc}`).then((r) => (r.ok ? r.json() : Promise.reject(r.status))).then(async (b) => {
    const fd = await frontP, sys = fd?.units || 'mm', aiLinked = !!(await aiP)?.last_request; readIn(sys);
    const name = b.brief?.name || b.brief?.title || P;
    document.title = `Report · ${name}`;
    $('ttl').textContent = `Report – ${name}`;
    // an inconsistent run is not trusted: its warning leads the page, its cards say Untrusted, and the status line says so
    // the header words come from the part as it is now; an edited setup's earlier results are shown below them, marked out of date
    // the line under the title is there only while something is still to come: of a finished or a failed part the band says it all
    const state = (w) => { $('sub').textContent = w; $('sub').hidden = /^(Done|Fail$)/.test(w); }, sub0 = headerStatus(b, aiLinked);
    if (b.earlier) b = { ...b, ...b.earlier, setup_stale: true };
    const c = b.consistency;
    const warn = c ? `<div class="rp-empty rp-warn" role="alert"><b>Untrusted:</b> safety factor from ${inUnits(`${f1(c.verdict_mpa)} MPa, but peak is ${f1(c.results_mpa)} MPa`)}${c.sf_from_results != null ? ` (safety factor ${f2(c.sf_from_results)} from it)` : ''}. No verdict until you check again. <a class="btn" href="/studio.html?part=${enc}">Check again</a></div>` : '';
    $('warn').innerHTML = warn;
    $('warn').hidden = !warn;
    // the saved material differs from the one the stored results used: the report is out of date and says so (the Pass marks too)
    // any saved setup not solved yet (setup_stale: loads, supports, mesh) makes the report out of date too; the material case names both materials
    // results of an earlier geometry revision (same rule as the part page): the report is out of date too
    const revOld = !c && revStale(b.status, b.results, b.geom_newer);
    const stale = revOld || (!!(b.material_stale || b.setup_stale) && !c);
    const ym = b.results?.sf?.yield_MPa, sm = b.setup?.material;
    const why = revOld ? 'Results are from an earlier revision; this geometry is not analysed.'
      : b.material_stale ? `Results use ${ym != null ? `yield ${f1(ym)} MPa` : 'an earlier material'}; setup uses ${sm?.name || 'a different material'}${sm?.yield_MPa != null ? ` (yield ${f1(sm.yield_MPa)} MPa)` : ''}.` : 'The setup changed after these results were computed.';
    const oldWord = revOld ? 'earlier revision' : stale ? 'previous setup' : '';
    // the status words are the part header's; the warnings above say why the report is out of date or untrusted
    state(sub0);
    const r = b.results;
    const v = r ? verdict(r, !!c, oldWord, b.dfm) : {};
    // the one verdict (fea-model.js verdictOf): banner, Overall row, badges and the closing sentences all read it
    const vd = verdictOf(r, { dfm: b.dfm, setup: b.setup, old: oldWord, untrusted: !!c, canSolve: false });
    document.body.dataset.nosf = r && sfMissing(r) ? '1' : '';   // md.js figure captions: no yield ÷ stress ratio without saying it is not the SF
    const rows = [], low = lowestSf(r), judged = low?.of ? r.parts[low.of].stress_max_MPa : r?.sf?.stress_MPa;   // the factor of the whole assembly, and the stress it stands on
    if (r?.sf) { const s = low || r.sf; rows.push([`${sfName(r, 'Safety factor')}${low?.where || ''}`, `${f2(s.value, s.required)}, needs ${rq(s.required)}`, meets(s.value, s.required), s.value < 1]); }   // below 1 is a fail whatever the mesh (contract.fails)
    else if (sfMissing(r)) rows.push([sfName(r, 'Safety factor'), 'No limit set']);
    { const fm = frameMargins(r); if (fm?.buck != null) rows.push(['Buckling factor', `${f2(fm.buck)}${fm.buckReq != null ? `, needs ${rq(fm.buckReq)}` : ''}${fm.by === 'buckling' ? ' (governs)' : ''}`, fm.buckPass]); }   // a frame's buckling factor, as the part page header
    // a solid buckling run: its governing (lowest positive) factor, as the part header shows it
    { const gb = r?.analysis === 'buckle' ? governingBuckle(r.levels?.fine) : null, bq = bucklingReq(b.setup); if (gb) rows.push(['Buckling factor (lowest positive)', bq != null ? `${f2(gb.factor)} (mode ${gb.mode}), needs ${rq(bq)}` : `${f1(gb.factor)} (mode ${gb.mode}); not judged against a required value`, meets(gb.factor, bq)]); }
    if (judged != null) rows.push([`Peak stress${low?.where || ''}${!low?.of && r.sf.exclude?.length ? ' (without what is left out)' : ''}`, sys === 'mm' ? `${f1(judged)} MPa` : stress(judged, sys)]);
    if (r?.fatigue) rows.push(['Fatigue SF', `${f2(r.fatigue.n_min, r.fatigue.required)}, needs ${rq(r.fatigue.required)}`, meets(r.fatigue.n_min, r.fatigue.required)]);
    if (b.dfm) rows.push(['Make rules', dfmWhy(b.dfm) || 'no make rule broken', b.dfm.pass !== false, true]);
    // no Overall row: the verdict banner below the header says it once, with the failed checks and the safety factor (one verdict per screen)
    if (r?.fdm?.n_min != null) rows.push(['Layer SF (across print layers)', `${f2(r.fdm.n_min, r.fdm.required)}, needs ${rq(r.fdm.required)}`, meets(r.fdm.n_min, r.fdm.required)]);
    for (const j of jointsOf(r)) rows.push([`${j.called[0].toUpperCase()}${j.called.slice(1)}, SF`, j.sf == null ? (j.pass == null ? 'Not judged' : 'No load') : `${f2(j.sf, j.required)}, needs ${rq(j.required)}`, j.pass, true]);
    // the modal result's lowest natural frequency: the same probe as the table, named in lower case (f1), never "F1"
    const lf = lowestFreq(r);   // one rule with the part page header
    if (lf) { const [mk, mv] = lf; rows.push(['Lowest frequency', `${fig3(mv)} Hz (${mk})`]); }
    // the mesh row follows the part page's rule: no convergence probes = "Not checked", with the verdict stress change
    const mc = r ? meshCheck(r) : null, mch = mc && Object.values(mc.probed ? mc.judged : mc.pct);
    if (mch?.length) { const top = mch.reduce((a, x) => (Math.abs(x) > Math.abs(a) ? x : a)); rows.push(['Change on the finer mesh', mc.probed ? `${top.toFixed(2).replace(/^-(?=0\.00$)/, '')} % (${((k) => engineWords(k || '').replace(/_/g, ' ').replace('verdict stress', 'peak stress'))(Object.keys(mc.judged).find((k) => mc.judged[k] === top))})` : `${(r.mesh_note || 'mesh not checked').replace(/^mesh /, '').replace(/^./, (c) => c.toUpperCase())} · peak stress ${top > 0 ? '+' : ''}${top.toFixed(1).replace(/^-(?=0\.0$)/, '')} %`, mc.probed ? mc.converged : null, true]); }
    // the verdict banner leads the headline: red for a fail or an untrusted run, green for a pass; the figures below are the detail
    const vfail = r && !c ? failReasons(r, b.dfm) : [];
    // the banner states the result (verdict and safety factor); the mesh refinement note goes under Analysis, except on a not-proven result where it explains the stop
    const sfNum = low ? `safety factor ${f2(low.value, low.required)}${low.where}${Number.isFinite(low.required) ? `, needs ${rq(low.required)}` : ''}` : '';
    // a pass names the factor closest to its limit first when it is not the part's: bolts, a weld, fatigue (status.js limitsOf)
    const near = limitsOf(r)[0], weak = near && near.kind !== 'part' && near.need ? { called: jointsOf(r).find((j) => j.kind === near.kind && j.name === near.id)?.called || near.name.toLowerCase(), sf: near.sf, required: near.need } : null;
    const passed = [weak && `${weak.called} ${f2(weak.sf, weak.required)}, needs ${rq(weak.required)}`, sfNum].filter(Boolean).join(' · ');
    const vb = !r ? null
      : vd.state === 'untrusted' ? ['UNTRUSTED: check again', 'rp-verdict-fail']
      : vd.state === 'outofdate' ? [`OUT OF DATE (last result: ${vd.wasWord})`, 'rp-verdict-warn']
      : vd.state === 'notproven' ? [[vd.headline, ...vfail.filter((x) => x !== openWhy(r) && !(/safety factor/.test(vd.plain) && /^(SF |body )/.test(x)))].join('; '), 'rp-verdict-warn']   // the headline says why, the sentence below it the lowest factor: neither is said twice
      : vd.state === 'fail' ? [sfNum && vfail.length === 1 && /^SF /.test(vfail[0]) ? `FAIL · ${sfNum}` : `FAIL${vfail.length ? `: ${vfail.join('; ')}` : ''}`, 'rp-verdict-fail']
      : vd.state === 'nosf' ? [unjudged(r).sf != null ? `Checked, no limit set, safety factor ${f2(unjudged(r).sf)}` : 'Checked, no limit set', 'rp-verdict-none']   // unlimited(r): nothing was asked for, so nothing passed
      : vd.state === 'pass' ? [`PASS${passed ? ` · ${passed}` : ''}`, 'rp-verdict-pass'] : null;
    // under the first line: the engine's refinement (passes, element sizes), why it stopped, and a singular peak at a connection (the part page has the button that excludes it)
    const sing = r && !c ? singularAt(r, b.setup) : null, np = vd.state === 'notproven';
    const notes = vb && r && !c && (np || sideNote(r)) ? (np ? [vd.plain, meshPassLine(r), stopReasonOf(r), sing?.label && sing.label[0].toUpperCase() + sing.label.slice(1)] : [sideNote(r)]).filter(Boolean).map((t) => `<small>${esc(inUnits(sent(engineWords(t)).replace(/[^.!?]$/, '$&.')))}</small>`).join('') : '';
    $('verdict').className = `rp-verdict${vb ? ` ${vb[1]}` : ''}`;
    $('verdict').innerHTML = vb ? `${esc(vb[0])}${notes}${vd.state === 'outofdate' ? `<small>${esc(inUnits(why))} Check again; the numbers below are older.</small>` : ''}` : '';
    $('verdict').hidden = !vb;
    // the zip says what it holds, from the server's own list (zip_report): without a report.md the button says there is no written report in it, and where the results are
    if (b.zip_report === false) $('zip').title = `Holds the part's files, setup and results. No written report is in it: this page is the summary.`;
    // a pass read off an unconverged mesh is not one; rows flagged `own` (DFM, mesh check, bolts and welds by hand formulas) do not depend on the solved result
    const unsure = (own) => (np || unproven(r)) && !own;   // below its limit or above it: a number that still moves with the mesh is neither
    // the front part reads the setup as it is saved now, so it stands only beside a result of that setup; an older or untrusted result keeps the record and its numbers in cards
    const proof = !!fd && !!r && !oldWord && !c;
    if (proof) { $('sum').innerHTML = checkedTable(fd); $('sum').hidden = !$('sum').innerHTML; }
    else if (rows.length) {
      $('sum').innerHTML = `<dl class="rp-sum">${rows.map(([k, val, ok, own]) => `<div><dt>${esc(k)}</dt><dd>${esc(val)}${ok == null || (stale && !c) ? '' : c ? ' <span class="badge">Untrusted</span>' : ` <span class="badge${unsure(own) ? ' b-waiting' : !ok ? ' b-failed' : ' b-pass'}">${unsure(own) ? 'Not proven' : !ok ? (k.startsWith('Change on the finer mesh') ? 'Not converged' : 'Fail') : 'Pass'}</span>`}</dd></div>`).join('')}</dl>`;
      $('sum').hidden = false;
    }
    if (b.report) {
      let src = unitRows(reportSource(b, !!c, oldWord, !!notes), b.setup?.probes);   // what the banner says is not said again below; every probe row names its unit
      // the agent's suggestion: its "What to change" section, written outside the engine block
      const fix = src.match(/^#{1,6}\s*What to change\s*\n([\s\S]*?)(?=^#{1,6}\s|(?![\s\S]))/mi);
      src = fix ? src.replace(fix[0], '') : src;
      const failing = (r ? verdictOf(r, { dfm: b.dfm }).state === 'fail' : b.status?.state === 'failed');   // the one verdict rule
      if (fix && fix[1].trim()) {
        $('fix').hidden = false;
        $('fixbody').innerHTML = md(inUnits(fix[1].trim()), `/parts/${enc}/files/`);
      } else if (failing && !b.consistency && !(notes && r?.mesh_passes?.stop === 'singular' && failReasons(r, b.dfm).join() === 'mesh not converged')) {
        // (a singular stop with nothing else failing: the banner's stop reason already says what to change)
        // an inconsistent run is not a verdict to act on, so no generic "thicken" action (the re-run warning above covers it)
        // the advice follows what failed (singular connection peak, mesh not converged), as the part page's Results alert
        const nextList = failAdviceList(r, b.dfm, b.setup);
        if (!nextList.length) nextList.push('Thicken the weakest section or choose a stronger material.');
        $('fix').hidden = false;
        $('fixbody').innerHTML = `${b.status?.cause ? `<p>${esc(b.status.cause)}</p>` : ''}${nextList.length > 1 ? `<ul>${nextList.map((a) => `<li>${esc(inUnits(a))}</li>`).join('')}</ul>` : `<p>${esc(inUnits(nextList[0]))}</p>`}`;
      } else {
        $('fix').hidden = true;
      }
      // table Pass/Fail cells (md.js badges from yes/no) read as past results too
      const html = md(recordUnits(proof ? trimRecord(src, fd) : src), `/parts/${enc}/files/`);
      $('body').innerHTML = `<div id="front"></div><div id="rec">${oldWord ? html.replace(/<span class="badge b-(?:pass|failed)">(Pass|Fail)<\/span>/g, (m, w) => `<span class="badge">${wasWord(w)}</span>`) : html}</div>`;
    } else {
      // a check needs a 3D model (Setup tools stay off without one), so never ask for a run that cannot happen
      const model = b.cad_step || b.frame || b.faces?.length || b.viz?.length;
      const need = model ? 'Run a Full check to create the report.' : `This part has no 3D model, so no check can run${b.can_upload_step ? ' until you upload a STEP file on the part page' : ''}.`;
      // no written report yet: a results report from the solve itself (verdict, SF, max stress, max deflection); the summary table above lists the rest
      const lv = r?.levels?.fine || r?.levels?.coarse, pv = (x) => (x && typeof x === 'object' ? x.value : x), umax = pv(lv?.probes?.umax);
      const verdict = !r ? '' : vd.state === 'untrusted' ? 'UNTRUSTED (check again)' : vd.state === 'sample' ? 'YOUR PART: NOT CHECKED' : vd.state === 'nosf' ? 'Checked, no limit set' : vd.state === 'notproven' ? `${vd.headline}${unproven(r) ? ` (safety factor ${f2(low?.value)}${low?.where || ''} is an estimate: the ${unbalanced(r) ? 'forces do not balance' : 'mesh did not converge'})` : ''}` : vd.state === 'outofdate' ? `Out of date (was ${vd.wasWord})` : vd.state === 'fail' ? 'FAIL' : 'PASS';
      $('body').innerHTML = r ? `<div id="front"></div><div id="rec"></div><div class="rp-empty"><b>Results report</b> <p><b>Verdict:</b> ${esc(verdict)}</p>${low ? `<p><b>Safety factor:</b> ${f2(low.value)}${esc(low.where)}</p>` : ''}${judged != null ? `<p><b>Max stress:</b> ${inUnits(`${f1(judged)} MPa`)}${esc(low?.where || '')}</p>` : ''}${umax != null ? `<p><b>Max deflection:</b> ${inUnits(`${f2(umax)} mm`)}</p>` : ''}<p>No written report yet. The numbers above come from the last solve. <a href="/studio.html?part=${enc}">Back to the part</a></p></div>`
        : emptyState(b.status?.gate === 'done' ? 'Signed off, but no solve results are stored with this part' : 'Nothing to report yet',
            `${b.results_off ? `The stored results are not for the saved setup (${esc(b.results_off)}), so they are not shown. ` : ''}${b.status?.gate === 'done' ? `${esc(String(b.status.msg || '').replace(/^Signed off:?\s*/i, '').replace(/([^.!?])$/, '$1.'))} ` : ''}${need} Print or save PDF turns on once there is a report.${b.solve?.mode === 'coarse' && b.coarse?.sf != null ? ` The quick look (safety factor ${f2(b.coarse.sf)}) is not a report.` : ''}`, enc);
      // the zip always holds the part, its setup and the notes, so this page keeps the download even before a report exists (the tooltip says what is inside)
      if (!r) { $('zip').title = `There are no current results. The zip holds the part's files, setup and notes. ${need}`; $('print').disabled = true; $('print').title = `Nothing to print yet. ${need}`; }
    }
    if (fd) { unitSelect($('units'), fd); titleBlock($('title'), fd, enc); } else $('units').hidden = true;
    if (proof && $('front')) {
      front($('front'), fd, $('rec'), enc); let had = null; try { had = probedRows(localStorage.getItem(KEY(P)), r); } catch { /* storage blocked */ }
      if (had) { const raw = $('front').querySelector('.rf-rec'), h = probedTable(had, esc); if (raw) raw.insertAdjacentHTML('beforebegin', h); else $('front').insertAdjacentHTML('beforeend', h); }
    }
    else if (r && sys !== 'mm') { $('unitnote').textContent = 'The pictures of an earlier result stay in mm and MPa.'; $('unitnote').hidden = false; }
    if (fd) { ownPictures($('own'), fd.own, enc); document.querySelector('.rf-rec')?.before($('own')); leaveOut($('main')); }
    $('save').disabled = !r && !b.report;
    // the status words follow the part as it moves on (the part header polls too), so the two pages never show different states
    const subTick = async () => {
      if (document.hidden) return;
      try {
        const [nb, ai] = await Promise.all([fetch(`/api/parts/${enc}`).then((x) => (x.ok ? x.json() : null)), fetch('/api/ai').then((x) => (x.ok ? x.json() : null)).catch(() => null)]);
        if (nb) state(headerStatus(nb, !!ai?.last_request));
      } catch { /* offline: keep the last words */ }
    };
    setInterval(subTick, 10000); document.addEventListener('visibilitychange', subTick);
  }).catch((s) => { $('body').innerHTML = `<div class="rp-empty" role="alert"><b>Could not load this part${s === 404 ? ': it does not exist' : ''}.</b> <a href="/">All parts</a></div>`; });
}
