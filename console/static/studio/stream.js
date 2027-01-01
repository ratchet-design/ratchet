// The one live connection of the page: what happens to the part, as events. It comes back by itself and asks only for what it missed.
import { partUrl } from './api.js';
const KINDS = ['hello', 'change', 'state', 'live', 'trouble', 'check', 'part', 'agent'];
export function listen(on) {
  let src = null, timer = 0, again = 0, last = 0, closed = false;
  const open = () => {
    if (closed) return; src = new EventSource(`${partUrl()}/events?since=${last}`);
    for (const k of KINDS) src.addEventListener(k, (e) => { if (e.lastEventId) last = Math.max(last, +e.lastEventId || 0); if (k === 'hello') { clearTimeout(timer); timer = 0; on.connected?.(true); } let d; try { d = JSON.parse(e.data); } catch { return; } on[k]?.(d); });
    src.onerror = () => { timer ||= setTimeout(() => on.connected?.(false), 3000); if (src.readyState === EventSource.CLOSED) again ||= setTimeout(() => { again = 0; open(); }, 2000); };   // a closed one never retries by itself
  };
  open(); addEventListener('pagehide', () => { closed = true; src?.close(); clearTimeout(again); clearTimeout(timer); again = timer = 0; }); addEventListener('pageshow', (e) => { if (e.persisted) { closed = false; open(); } });
}
