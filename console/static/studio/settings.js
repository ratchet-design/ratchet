// Settings, disk space, About and the problem report: one page. A change is saved when you make it.
import * as api from './api.js';
import { CHOICES, choose, system, typed } from './units.js';
import { $, esc, num, put } from './ui/dom.js'; import { STARTERS, starter } from './ui/starters.js';
let V = null, ai = null, space = null, about = null, report = null, busy = '', sayT, off = false, every = false, who = localStorage.getItem('ratchet-ai'), idea = '';   // off: Ratchet does not answer; every: all parts in the list of sizes; who: the AI whose setup is shown; idea: the first message copied last
const say = (t, ms = 4000) => { put($('#say'), t ? `<div class="barin"><span>${esc(t)}</span></div>` : ''); clearTimeout(sayT); if (t) sayT = setTimeout(() => say(''), ms); };
const line = (label, field, note = '') => `<div class="sl"><div>${label}${note ? `<small>${note}</small>` : ''}</div><div>${field}</div></div>`;
const pick = (name, list, on) => `<div class="modes" role="group" aria-label="${name}">${list.map(([v, t]) => `<button type="button" class="${v === on ? 'on' : ''}" aria-pressed="${v === on}" data-do="${name}:${v}">${t}</button>`).join('')}</div>`;
const LETTERS = 'ratchet-studio-letters', letters = () => { try { return localStorage.getItem(LETTERS) !== 'false'; } catch { return true; } };   // read by store.js as S.letters
const byEnv = (k) => (V.settings[k].source === 'env' ? esc(V.settings[k].note) : '');
const field = (k, label, unit, note, ph) => { const s = V.settings[k], env = byEnv(k); return line(`<label for="${k}">${label}</label>`, `<span class="inp"><input id="${k}" class="mono" inputmode="decimal" value="${s.value ?? ''}" placeholder="${ph}" ${env ? 'readonly' : ''} aria-describedby="${k}-why">${unit ? `<i>${unit}</i>` : ''}</span><small class="no" id="${k}-why"></small>`, env || note); };
const size = (b) => (b >= 1e9 ? `${num(b / 1e9, 1)} GB` : b >= 1e6 ? `${num(b / 1e6)} MB` : b > 0 ? `${num(Math.max(1, b / 1e3))} kB` : '0');
const from = new URLSearchParams(location.search).get('part');
const wait = '<p class="q">Reading.</p>', row = (a, b) => `<div class="sl"><div>${a}</div><div class="val">${b}</div></div>`, link = (u) => `<a class="tx" href="${esc(u)}" target="_blank" rel="noopener">${esc(u.replace(/^https?:\/\//, ''))}</a>`;
const AIS = [['claude', 'Claude Code'], ['desktop', 'Claude Desktop'], ['codex', 'Codex'], ['cursor', 'Cursor'], ['vscode', 'VS Code'], ['antigravity', 'Antigravity'], ['other', 'Other']]; if (!AIS.some(([k]) => k === who)) who = who === 'url' ? 'other' : 'claude';
// The clients that keep their servers in a file: the name connect_ai.py has for them, the file, and what else to know
const FILES = { desktop: ['claude-desktop', '', 'Claude Desktop'], codex: ['codex', '.codex/config.toml', 'Codex'], cursor: ['cursor', '.cursor/mcp.json', 'Cursor'], vscode: ['vscode', '.copilot/mcp-config.json', 'VS Code', 'For GitHub Copilot, in VS Code and in the terminal. '], antigravity: ['antigravity', '.gemini/config/mcp_config.json', 'Antigravity'] };
const cmd = (label, id, text, note = '') => `<div class="cmd"><div>${label}${note ? `<small>${note}</small>` : ''}</div><code class="mono" id="${id}">${esc(text)}</code><button type="button" class="btn" data-do="copy:${id}" aria-label="Copy: ${label}">Copy</button></div>`;
const entry = (k) => { const e = { ...(k === 'cursor' || k === 'vscode' ? { type: 'stdio' } : {}), ...ai.stdio, ...(k === 'vscode' ? { tools: ['*'] } : {}) }; return k === 'codex' ? `[mcp_servers.ratchet]\ncommand = ${JSON.stringify(e.command)}\nargs = ${JSON.stringify(e.args)}\nstartup_timeout_sec = 60` : JSON.stringify({ mcpServers: { ratchet: e } }, null, 2).replace(/\[\s[^\]]*\]/g, (list) => list.replace(/\s*\n\s*/g, ' ')); };
function connect() {
  if (who === 'claude') return cmd('1. Run in a terminal', 'ai-claude', `claude mcp add --scope user --transport http ratchet ${ai.url}`);
  if (who === 'other') return cmd('1. Add this MCP server', 'ai-url', ai.url, 'Type: HTTP. Works while Ratchet is open.') + cmd('Or add these settings', 'ai-stdio', entry(who), 'For an app that starts the server itself.');
  const [id, file, name, about = ''] = FILES[who], path = file && (ai.windows ? `%USERPROFILE%\\${file.replaceAll('/', '\\')}` : `~/${file}`);
  return `${ai.connect_cmd ? cmd('1. Run in a terminal', `ai-add-${who}`, `${ai.connect_cmd} ${id}`, `${about}Then restart ${name}.`) : `<p>1. Open <b>Connect your AI to Ratchet</b> in the ${ai.windows ? 'Start' : 'applications'} menu and click Connect beside ${name}. Then restart ${name}.</p>`}<details><summary>Or by hand</summary>${cmd('Add to its settings file', `ai-${who}`, entry(who), `${path ? `<span class="mono">${esc(path)}</span>` : 'Claude Desktop: Settings, Developer, Edit Config'}<br>Has the file other servers? Add only the ratchet entry.`)}</details>`;
}
function draw() {
  if (off) put($('#off'), '<p>Ratchet does not answer. Start it, then try again.</p><button type="button" class="btn go" data-do="load">Try again</button>'); $('#off').hidden = !off; $('#all').hidden = off; $('.set nav').hidden = off; for (const x of document.querySelectorAll('.set .lead label, #find')) x.hidden = off; if (off) return;
  if (V) {
    const text = (k, label) => line(`<label for="${k}">${label}</label>`, `<span class="inp wide"><input id="${k}" value="${esc(V.settings[k].value ?? '')}" maxlength="80" ${byEnv(k) ? 'readonly' : ''} aria-describedby="${k}-why"></span><small class="no" id="${k}-why"></small>`, byEnv(k)), s = V.solver;
    put($('#look'), `<h2>Display</h2>${line('Units', pick('units', CHOICES, system()), 'Files stay in mm, N and MPa.')}${line('Theme', pick('theme', [['system', 'System'], ['light', 'Light'], ['dark', 'Dark']], window.ratchetLook.theme), byEnv('theme'))}${line('<label for="letters">Single-letter keys</label>', `<input id="letters" type="checkbox" ${letters() ? 'checked' : ''}>`, 'Off: only keys with Ctrl or Alt act.')}${line('Last choices', '<button type="button" class="btn" data-do="forget">Forget my last choices</button>', 'Material, process, view, panels and units.')}`);
    put($('#onreport'), `<h2>Reports</h2>${text('company', 'Company')}${text('author', 'Author')}<p class="q">Shown in the title block of new reports.</p>`);
    put($('#runs'), `<h2>Checks</h2>${field('cores', 'Cores', `of ${V.cpu_count}`, '', 'auto')}${field('memory_limit_gb', 'Memory limit', 'GB', '', 'none')}${field('time_limit_min', 'Time limit', 'min', 'A longer check is stopped.', '60')}${line('<label for="notice">Notify when done</label>', `<input id="notice" type="checkbox" ${V.settings.notice.value ? 'checked' : ''} ${byEnv('notice') ? 'disabled' : ''}>`, byEnv('notice') || 'For checks over 30 seconds.')}${s.gpu ? line('<label for="gpu">Use the graphics card</label><span class="later">Experimental</span>', `<input id="gpu" type="checkbox" ${V.settings.gpu.value ? 'checked' : ''} ${byEnv('gpu') ? 'disabled' : ''}>`, byEnv('gpu') || 'For very large models, from about 200,000 mesh points. If the card fails, the processor solves the model. Tested on one AMD card only.') : ''}${row('Solver', s.found ? esc(V.programs.solver) : `<span class="no">${esc(s.name)} was not found. Checks cannot run.</span>`)}${row('Mesher', esc(V.programs.mesher))}${s.external ? '<p class="q">CalculiX and Gmsh take over what these cannot do.</p>' : ''}${s.old ? `<p class="q">${esc(s.old)}</p>` : ''}`);
  }
  if (ai?.url) {
    const last = ai.last_request && new Date(ai.last_request).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
    put($('#ai'), `<h2>Your AI</h2>${line(!last ? 'Not connected' : Date.now() - new Date(ai.last_request) < 600e3 ? 'Connected' : 'Not at work now', '', last ? `Last request ${esc(last)}` : 'Optional. It can do the steps for you. Which app do you use?')}<div class="ais">${pick('ai', AIS, who)}</div>${connect()}${cmd('2. First message', 'ai-say', 'Use Ratchet. Call get_workflow, then list_parts, and finish my open parts.')}<div class="ais">What to ask your AI<small>Click one to copy it, then paste it into your AI app.</small><div class="bt">${Object.entries(STARTERS).map(([k, [name, , back]]) => `<button type="button" class="btn" aria-pressed="${idea === k}" data-do="copyIdea:${k}" title="${back}">${name}</button>`).join('')}</div>${idea ? `<code class="mono" id="ai-idea">${esc(starter(idea, from))}</code>` : ''}</div>${line('Built-in Ratchet AI<span class="later">Later</span>', '', 'Not in 1.0. Connect your own AI above: it can use every tool.')}`);
  }
  const folder = V ? row('Parts folder', `<span class="path mono">${esc(V.parts_dir)}</span>`) + `<p class="q">${esc(V.data_dir.note)}</p>` : '';
  if (space) {
    const L = [...space.parts].sort((a, b) => b.bytes - a.bytes), all = L.reduce((n, p) => n + p.bytes, 0), can = L.filter((p) => p.freeable > 1e5), sum = can.reduce((n, p) => n + p.freeable, 0);
    put($('#space'), `<h2>Disk space</h2>${line('All parts', can.length ? `<button type="button" class="btn" data-do="free" ${busy ? 'disabled' : ''}>Free ${size(sum)}</button>` : '', `${size(all)} used, ${size(space.free)} free on the disk`)}${can.length ? "<p class=\"q\">Free removes the solver's working files. The next check makes them again. Setup, verdict and pictures stay.</p>" : ''}${L.length ? `<button type="button" class="tx" data-do="every" aria-expanded="${every}">${every ? 'Hide parts' : 'Show each part'}</button>${every ? `<table class="sizes" aria-label="Size of each part"><tbody>${L.map((p) => `<tr><td><a href="/studio.html?part=${encodeURIComponent(p.part)}">${esc(names[p.part] || p.part)}</a></td><td class="mono">${size(p.bytes)}</td><td>${p.freeable > 1e5 ? `<button type="button" class="btn" data-do="free:${esc(p.part)}" ${busy ? 'disabled' : ''}>Free ${size(p.freeable)}</button>` : ''}</td></tr>`).join('')}</tbody></table>` : ''}` : ''}${folder}`);
  } else put($('#space'), `<h2>Disk space</h2>${wait}${folder}`);
  put($('#report'), `<h2>Report a problem</h2>${report ? `<p class="q">${esc(report.note)}</p><textarea id="rep" class="mono" readonly rows="8" aria-label="Problem report">${esc(report.text)}</textarea><div class="bt"><button type="button" class="btn go" data-do="copy">Copy</button>${about ? `<a class="btn" href="${esc(about.source)}/issues/new" target="_blank" rel="noopener">Open GitHub</a>` : ''}</div>` : wait}`);
  put($('#about'), `<h2>About</h2>${about ? `${row(esc(about.name), `Version ${esc(about.version)}`)}${row('Licence', esc(about.licence))}${row('Source', link(about.source))}${row('Solver', esc(about.programs.solver))}${row('Mesher', esc(about.programs.mesher))}<p class="q">${esc(about.note)}</p><details><summary>Built with ${about.parts.length} other programs</summary>${about.parts.map((p) => row(`${esc(p.name)} ${esc(p.version || '')}`, `${esc(p.licence)}${p.source ? `<br>${link(p.source)}` : ''}`)).join('')}</details>` : wait}`);
  hunt();
}
// The search: a section whose name or other names fit stays whole, else only its rows that fit stay.
const ALSO = { look: 'look units keys keyboard shortcuts letters theme dark light inch metric mm psi ksi colour color language', ai: 'ai claude desktop code codex openai mcp connect agent assistant chatgpt cursor vs vscode copilot github antigravity gemini terminal prompt ideas starters built-in ratchet soon', onreport: 'reports company author name logo title block', runs: 'runs checks cores cpu processor memory ram time limit notice notification solver mesher calculix gmsh speed gpu graphics card experimental opencl', space: 'disk space storage folder files free delete size location path', report: 'report a problem bug error help support feedback issue log', about: 'about version licence license source github open source' };
function hunt() {
  const q = $('#find').value.trim().toLowerCase(), fits = (t) => q.split(/\s+/).every((w) => t.toLowerCase().includes(w)); let n = 0;
  for (const [id, also] of Object.entries(ALSO)) {
    const sec = document.getElementById(id), rows = [...sec.querySelectorAll('.sl, .cmd, .ais, .sizes tr')], whole = !q || fits(`${also} ${sec.querySelector('h2')?.textContent || ''}`), hit = whole || rows.some((r) => fits(r.textContent));
    for (const r of rows) r.hidden = !whole && !fits(r.textContent); sec.hidden = !hit; $(`.set nav a[href="#${id}"]`).hidden = !hit; if (hit) n++;
  }
  $('#nohit').hidden = n > 0;
}
const names = {};
let last = null, open = 0, bad = '';   // one save after the other, so an older answer never puts back what was changed since. "Saved." stands only when all of them are in the file
function save(body) {
  open++; say(''); return last = Promise.resolve(last).then(async () => { const r = await api.post('/api/settings', body), why = r.ok ? '' : api.why(r); if (r.ok) V = r.data; else bad = why; if (--open) return why; draw(); say(bad || 'Saved.', bad ? 7000 : 1800); bad = ''; return why; });
}
const act = {
  load, every() { every = !every; draw(); }, ai(k) { who = k; localStorage.setItem('ratchet-ai', k); draw(); }, copyIdea(k) { idea = k; draw(); return act.copy('ai-idea'); }, clear() { $('#find').value = ''; hunt(); $('#find').focus(); },
  async forget() {   // what store.js, last.js and ui/panes.js keep for the next part; the keys of one part and the letter keys stay
    for (const k of ['last', 'band', 'look', 'widths', 'fit', 'ortho', 'advanced', 'moreFields', 'eachMass', 'jointHow', 'left', 'right']) localStorage.removeItem(`ratchet-studio-${k}`);
    await act.units('si'); say('Your last choices are forgotten.');
  },
  async theme(t) { window.ratchetLook.setTheme(t, save); draw(); },
  async units(k) { choose(k); draw(); await save({ units: { ips: 'inch_psi', ips_ksi: 'inch' }[k] || 'mm' }); },
  async free(id) {   // one part, or without an id every part that has something to free, one after the other
    let n = 0, bad = ''; busy = id || 'all'; draw();
    for (const p of space.parts.filter((x) => (id ? x.part === id : x.freeable > 1e5))) { const r = await api.post(`${api.partUrl(p.part)}/free-space`); if (r.ok) { Object.assign(p, { bytes: r.data.bytes, freeable: r.data.freeable }); space.free += r.data.freed; n += r.data.freed; } else bad ||= `${names[p.part] || p.part}: ${api.why(r)}`; }
    busy = ''; say([n || !bad ? `${size(n)} freed.` : '', bad].filter(Boolean).join(' '), 7000); draw();
  },
  async copy(id) { const el = $(id ? `#${id}` : '#rep'); try { await navigator.clipboard.writeText(id ? el.textContent : report.text); say(id ? 'Copied.' : 'Copied. Paste it into your report.'); } catch { if (id) getSelection().selectAllChildren(el); else el.select(); say('The browser did not allow copying. Press Ctrl+C.'); } },
};
document.addEventListener('click', (e) => { const t = e.target.closest('[data-do]'); if (!t) return; const [f, ...a] = t.dataset.do.split(':'); act[f](...a); });
document.addEventListener('change', async (e) => {
  const k = e.target.id; if (k === 'letters') { try { localStorage.setItem(LETTERS, e.target.checked); } catch { /* storage blocked */ } return; } if (!V?.settings[k]) return; const n = k === 'notice' || k === 'gpu' ? { v: e.target.checked } : ['company', 'author'].includes(k) ? { v: e.target.value.trim() || null } : typed(e.target.value), v = n.v;
  const why = n.why ? n.why : await save({ [k]: v }), el = $(`#${k}-why`); if (el) { el.textContent = why; e.target.setAttribute('aria-invalid', !!why); if (why) say(''); }
});
document.addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.target.matches?.('.set input')) e.target.blur(); });
addEventListener('ratchet-theme', draw);
if (from) { $('#back').href = `/studio.html?part=${encodeURIComponent(from)}`; $('#back').textContent = 'Back to the part'; }
const at = () => { if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView(); };
$('#find').addEventListener('input', hunt); $('#find').addEventListener('keydown', (e) => { if (e.key === 'Escape') act.clear(); });
document.addEventListener('keydown', (e) => { if (e.key === '/' && !e.ctrlKey && !e.metaKey && !e.altKey && !/INPUT|TEXTAREA|SELECT/.test(e.target.tagName) && letters()) { e.preventDefault(); $('#find').focus(); } });
async function load() {   // everything the page shows; Ratchet not answering is one sentence with one button
  const get = (u, use) => api.get(u).then((r) => { if (r.ok) use(r.data); else if (u === '/api/settings') { off = !r.status; if (!off) say(api.why(r), 9000); } draw(); });
  off = false; draw();
  await Promise.all([get('/api/settings', (d) => { V = d; }), get('/api/ai', (d) => { ai = d; }), get('/api/about', (d) => { about = d; }), get('/api/problem-report', (d) => { report = d; }), get('/api/parts', (d) => { for (const p of d) names[p.part] = p.title; }).then(() => get('/api/space', (d) => { space = d; }))]); at();
}
load();
