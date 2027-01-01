// Terminal pane: the user's own AI program (Claude Code, Codex, Antigravity CLI) in the Ratchet window. Server side: console/terminal.py.
// Usage:  mountTerminal(element, { onState })
// The page needs xterm.css and terminal.css. Nothing here stores or logs what is typed or shown.
import { Terminal } from './xterm.js';
import { FitAddon } from './xterm-addon-fit.js';

const CHUNK = 65536;  // bytes per message; the server refuses messages over 1 MB
const THEME = { background: '#0E1013', foreground: '#E8EAED', cursor: '#2CCBFF', cursorAccent: '#0E1013', selectionBackground: '#4D545F',
  black: '#1C2027', red: '#F85149', green: '#22C55E', yellow: '#EAC54F', blue: '#6CA8FF', magenta: '#C4B5FD', cyan: '#5EEAD4', white: '#D0D5DB',
  brightBlack: '#8A929D', brightRed: '#FF7B72', brightGreen: '#4ADE80', brightYellow: '#F5D97A', brightBlue: '#93C0FF', brightMagenta: '#DCD3FF',
  brightCyan: '#99F6E4', brightWhite: '#FFFFFF' };

/** The window's one-time token function. pywebview adds it a moment after the page loads; a web browser never has it. */
async function windowApi() {
  for (let i = 0; i < 30; i++) {
    const f = window.pywebview?.api?.terminal_token;
    if (f) return f;
    await new Promise((r) => setTimeout(r, 100));
  }
  return null;
}

/** {available, reason, help, programs: [{id, name}]}. The server decides again when a session starts. */
async function terminalAvailable() {
  const r = await fetch('/api/terminal', { cache: 'no-store' });
  if (!r.ok) throw new Error('no answer');
  const info = await r.json();
  if (info.available && !(await windowApi())) return { ...info, available: false, reason: 'The terminal runs only in the Ratchet window.' };
  return info;
}

/** Pasted text without control characters: a hidden escape sequence in it could end the paste early and press Enter. */
const cleanPaste = (t) => t.replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]/g, '');

const el = (tag, cls, text) => Object.assign(document.createElement(tag), { className: cls || '', textContent: text || '' });

export function mountTerminal(host, { onState = () => {} } = {}) {
  const root = el('section', 'term'), bar = el('div', 'term-bar'), screen = el('div', 'term-screen'), note = el('p', 'term-note');
  root.setAttribute('aria-label', 'AI terminal');
  note.setAttribute('role', 'status');
  const choice = el('div', 'term-choice'), tools = el('label', 'term-tools'), box = el('input');
  choice.setAttribute('role', 'radiogroup');
  choice.setAttribute('aria-label', 'AI program');
  box.type = 'checkbox';
  box.checked = true;
  tools.append(box, el('span', '', 'Connect to Ratchet'));
  const go = el('button', 'term-go', 'Start'), again = el('button', 'term-again', 'Try again');
  go.type = again.type = 'button';
  bar.append(choice, tools, go, again);
  root.append(bar, note, screen);
  host.append(root);

  let info = null, state = 'idle', ws = null, term = null, fit = null, name = '';
  const picked = () => choice.querySelector('input:checked')?.value;

  function paint(message) {
    const ready = !!info?.available && info.programs.length > 0, busy = state !== 'idle';
    root.dataset.state = state;
    choice.hidden = tools.hidden = go.hidden = !ready;
    again.hidden = ready || !(info?.available || info?.lost);
    for (const i of choice.querySelectorAll('input')) i.disabled = busy;
    box.disabled = busy;
    go.textContent = busy ? 'Stop' : 'Start';
    screen.hidden = !term;
    if (message !== undefined) note.replaceChildren(...String(message).split(/(--[\w-]+)/).map((t, i) => (i % 2 ? el('code', '', t) : t)));   // an option as it is typed: the body font joins two hyphens into a dash
    note.hidden = !note.textContent;
  }

  function set(next, message) {
    state = next;
    paint(message);
    onState(state);
  }

  async function available() {
    try { info = await terminalAvailable(); } catch { info = { available: false, lost: true, reason: 'Ratchet does not answer. Start it, then try again.', programs: [] }; }
    const before = picked();
    choice.replaceChildren(...info.programs.map((p, i) => {
      const l = el('label'), r = el('input');
      Object.assign(r, { type: 'radio', name: 'term-program', value: p.id, checked: before ? p.id === before : i === 0 });
      l.append(r, el('span', '', p.name));
      return l;
    }));
    if (!picked() && choice.querySelector('input')) choice.querySelector('input').checked = true;
    if (state === 'idle') {
      paint(!info.available ? info.reason : !info.programs.length ? info.help
        : 'It uses your own account. Sign in below if it asks.');
    }
    return info.available && info.programs.length > 0;
  }

  const send = (m) => { if (ws?.readyState === 1) ws.send(typeof m === 'string' ? m : JSON.stringify(m)); };
  function type(bytes) {
    for (let i = 0; i < bytes.length; i += CHUNK) if (ws?.readyState === 1) ws.send(bytes.subarray(i, i + CHUNK));
  }

  function open() {
    term?.dispose();
    term = new Terminal({ theme: THEME, fontFamily: '"Cascadia Mono", Consolas, "DejaVu Sans Mono", "Liberation Mono", monospace', fontSize: 13,
      scrollback: 5000, cursorBlink: true, ...(info.windows_build ? { windowsPty: { backend: 'conpty', buildNumber: info.windows_build } } : {}) });
    fit = new FitAddon();
    term.loadAddon(fit);
    screen.hidden = false;
    term.open(screen);
    const text = new TextEncoder();
    term.onData((d) => type(text.encode(d)));
    term.onBinary((d) => type(Uint8Array.from(d, (c) => c.charCodeAt(0))));
    term.onResize(({ cols, rows }) => send({ type: 'resize', cols, rows }));
    term.attachCustomKeyEventHandler((e) => {
      if (e.type !== 'keydown' || !e.ctrlKey || e.altKey) return true;
      const k = e.key.toLowerCase();
      if (k === 'v') return false;  // the browser's own paste follows, see the paste listener
      if (k === 'c' && (e.shiftKey || term.hasSelection())) {  // with no selection Ctrl+C goes to the program
        e.preventDefault();
        if (term.hasSelection()) document.execCommand('copy');  // xterm answers the copy event with the selected text
        term.clearSelection();
        return false;
      }
      return true;
    });
    resize();
  }

  function onPaste(e) {
    if (!term) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    term.paste(cleanPaste(e.clipboardData.getData('text/plain')));
  }
  screen.addEventListener('paste', onPaste, true);

  /** Fits the terminal to its box. Runs by itself when the box changes size. */
  function resize() {
    if (term && screen.clientWidth > 0 && screen.clientHeight > 0) fit.fit();
  }
  let frame = 0;
  new ResizeObserver(() => { cancelAnimationFrame(frame); frame = requestAnimationFrame(resize); }).observe(screen);

  /** Starts the picked program. True when it runs. */
  async function start() {
    if (state !== 'idle') return false;
    const program = picked(), ratchet = box.checked;
    set('starting', 'Starting.');
    if (!(await available()) || !info.programs.some((p) => p.id === program)) {
      set('idle', info.available ? (info.programs.length ? 'This program is not installed.' : info.help) : info.reason);
      return false;
    }
    choice.querySelector(`input[value="${program}"]`).checked = true;
    name = info.programs.find((p) => p.id === program).name;
    const token = await (await windowApi())?.();
    if (!token) { set('idle', 'The Ratchet window did not allow a terminal. Close Ratchet and start it again.'); return false; }
    open();
    return new Promise((done) => {
      let last = `${name} did not start.`, first = true;
      const mine = ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/terminal/socket`, ['ratchet-terminal', token]);
      mine.binaryType = 'arraybuffer';
      mine.onopen = () => send({ type: 'start', program, ratchet, cols: term.cols, rows: term.rows });
      mine.onmessage = ({ data }) => {
        if (typeof data !== 'string') {
          const bytes = new Uint8Array(data);
          term.write(bytes, () => { if (ws === mine) send({ type: 'ack', bytes: bytes.length }); });
          return;
        }
        let m; try { m = JSON.parse(data); } catch { return; }
        if (m.type === 'started') { first = false; last = `${name} ended.`; set('running', ''); term.focus(); done(true); }
        else if (m.type === 'error') last = m.message;
        else if (m.type === 'exit' && m.code) last = `${name} ended with code ${m.code}.`;
      };
      mine.onclose = () => {
        if (ws !== mine) return;
        ws = null;
        if (first) { term.dispose(); term = null; done(false); }
        else { term.options.disableStdin = true; term.options.cursorBlink = false; }
        set('idle', last);
        if (first) terminalAvailable().then((i) => { if (i.busy && state === 'idle') paint('A terminal is already open in another Ratchet window. Stop it there first.'); }).catch(() => {});
      };
    });
  }

  /** Ends the session and every process in it. */
  function stop() { ws?.close(); }

  go.addEventListener('click', () => (state === 'idle' ? start() : stop()));
  again.addEventListener('click', available);
  paint('');
  available();
}
