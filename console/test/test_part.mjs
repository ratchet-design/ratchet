import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
// the source with the AI helper's name constants (static/names.js) written out, so pins read the words

// report.html's text lives in report.js and report-text.js (shared with the part page's Report pane)
const repSrc = readFileSync(new URL('../static/report.js', import.meta.url), 'utf8') + readFileSync(new URL('../static/report-text.js', import.meta.url), 'utf8');
assert.match(repSrc, /vmPeakName\(b\.setup\)/, 'report names the vm_max peak from the setup');
// report tables print an unloaded spot as "unloaded", not "None"
assert.match(repSrc, /c\.trim\(\) === 'None'/, 'report table None cells read unloaded');
// the report summary carries the lowest natural frequency, named f1 (lower case) as the table names it
assert.match(repSrc, /rows\.push\(\['Lowest frequency', `\$\{fig3\(mv\)\} Hz \(\$\{mk\}\)`\]\)/, 'report summary lowest frequency card');

// Layer SF is a Color by field, its legend and readout, and reads the fdm n_min
{
  const vizPy = readFileSync(new URL('../../viz.py', import.meta.url), 'utf8');
  assert.match(vizPy, /for key in \("fatigue", "fdm"\):[^]*fields\[f"\{key\}_n"\] = sf_n/, 'viz.py exports fdm_n from fdm.json');
  assert.match(vizPy, /for k_ in \("mises",[^)]*"fdm_n"[^)]*\)/, 'viz.py legend range covers fdm_n');
  const engPy = readFileSync(new URL('../../engine.py', import.meta.url), 'utf8');
  const ran = engPy.indexOf('fdl = judge("fdm", "fine"');
  assert.ok(ran >= 0 && engPy.indexOf('run_viz("fine")') > ran, 'fine viz runs after fdm writes fdm.json');
  assert.match(engPy, /for stale_ in \("fatigue\.json", "fdm\.json"[,)]/, 'stale fdm.json removed with the mesh');
}
console.log('test_part.mjs: all assertions passed');

