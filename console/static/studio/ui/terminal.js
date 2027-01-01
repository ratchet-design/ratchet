// The place of the terminal pane (static/terminal.js, its server side is console/terminal.py). It is built the first time it is opened and stays, so a session goes on while the pane is closed.
// In a web browser the pane says why it cannot run there; the AI pane above it has the text to copy for a terminal outside.
import { S, act } from '../store.js';
import { $, ib } from './dom.js';
let up = false;
async function build(host) {
  for (const f of ['xterm.css', 'terminal.css']) document.head.append(Object.assign(document.createElement('link'), { rel: 'stylesheet', href: `/${f}` }));
  (await import('../../terminal.js')).mountTerminal(host, { onState: (s) => { S.term.state = s; } });
}
// A session ends with the page. A link to another page asks first, in words; what leaves without a link gets the question of the browser (main.js)
let to = ''; export const inUse = () => S.term.state === 'running' && !to;
addEventListener('click', (e) => {
  const a = e.target.closest?.('a[href]'); if (!a || !inUse() || a.target || a.hasAttribute('download') || e.ctrlKey || e.metaKey || e.shiftKey || a.getAttribute('href').startsWith('#')) return;
  e.preventDefault(); const href = a.href; act.leave = () => { to = href; location.href = href; }; act.say('A program is running in the terminal. Leaving this page ends it.', { label: 'Leave', todo: 'leave' }, 15000);
}, true);
export function terminal() {
  const el = $('#term'); el.hidden = !(S.right && S.term.open); if (el.hidden || up) return; up = true;
  el.innerHTML = `<header class="ph"><h2>Terminal</h2><span class="who"></span>${ib('close', 'Close the terminal', 'openTerm')}</header><div class="pane"></div>`; build(el.querySelector('.pane')).catch(() => { up = false; });
}
