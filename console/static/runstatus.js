// The words of a queued, running or ended run, for the Studio and the report.
const cap = (t) => (t ? t[0].toUpperCase() + t.slice(1) : t);
// the server's queue_state ("queued", "stopped-in-queue", "started") says whether a run is waiting or has begun
export const queueStateOf = (status, solve) => status?.queue_state || (solve?.queued ? 'queued' : solve?.starting ? 'starting' : 'started');
// the three phases of a run that is active: Starting (pressed, the engine has not answered yet), Queued (it waits for the engine), Running. One word each, every place uses it
export const runPhase = (solve, status) => { const q = queueStateOf(status, solve); return solve?.state !== 'running' ? null : q === 'queued' ? 'queued' : q === 'starting' ? 'starting' : 'running'; };
// A failure reason for the user: the engine's tags and file names (`[cad] part.py failed`) become a sentence ("The 3D model build failed.").
export function userWhy(msg) {
  let t = String(msg || '').replace(/^\s*(Solver or mesher failed|Engine error[^:]*|Run refused before any solve(?: \([^)]*\))?|The solver exited with code -?\d+|Run failed|exit -?\d+)\s*:?\s*/i, '');
  t = t.replace(/\[\w+\]\s*(?:read|material)\b[^|]*\|?/gi, '|');   // the engine's progress lines ("[setup] read part", "[setup] material steel -> A36") are not a reason, even after a lead-in
  t = t.split('|').map((s) => s.trim()).filter(Boolean).map((s) => s.replace(/^\[\w+\]\s*/, '')).join('; ').replace(/:\s*;\s*/g, ': ');
  t = t.replace(/\bengine ended with unexpected exit code -?\d+/gi, 'the solver ended unexpectedly: it was stopped from outside or crashed');   // the worker was ended (another program, the PC) or died: no exit code for the user
  t = t.replace(/\b(invalid )(?:setup|brief)\.json\b/gi, '$1setup').replace(/\b(?:setup|brief)\.json\b/gi, 'the setup').replace(/\b[\w.-]+\.(?:py|step|stp)\b/gi, 'the 3D model build').replace(/\b[\w.-]+\.(?:jsonl?|out)\b/gi, 'a run file').replace(/(the 3D model build)(?:\s+the 3D model build)+/g, '$1');
  t = t.replace(/ \(tol_mm\)/g, '').replace(/\s+/g, ' ').trim();
  return t ? cap(t).replace(/[.;]*$/, '.') : '';
}
// for the report: what kind the run is, and how a mesh build ended when nothing runs now
// (a mesh build has its own record, `meshRun` = bundle.mesh_run: a failed or stopped build never replaces the last solve's record, results.json or verdict)
export function runStatus({ solve, status, meshRun } = {}) {
  const sv = solve || {}, over = sv.state !== 'running' || queueStateOf(status, sv) === 'stopped-in-queue', lead = { failed: 'Mesh build failed.', stopped: 'Mesh build stopped.' }[meshRun?.state];
  return { kind: sv.mode === 'mesh' ? 'mesh' : 'solve', last: over && lead ? { state: meshRun.state, lead } : null };
}
// the Stop button: while queued it cancels only this run's wait (the run holding the engine is not touched)
export const stopLabel = (r) => (r?.state === 'queued' ? 'Cancel my wait' : 'Stop');
