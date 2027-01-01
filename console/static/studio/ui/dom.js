import { digits } from '../../numfmt.js';
// Small helpers every view uses.
export const $ = (s, r = document) => r.querySelector(s);
export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const tens = (v) => { const [m, e] = v.toExponential(3).split('e+'); return `${+m} × 10${[...e].map((d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]).join('')}`; };
export const icon = (id, cls = '') => `<svg class="i ${cls}" aria-hidden="true"><use href="#i-${id}"/></svg>`;
// The one way a number is written. From a million on as a power of ten, so that it fits where it stands
export const num = (v, dp = 0) => (Number.isFinite(v) ? Math.abs(v) >= 999999.5 ? tens(v) : v.toLocaleString('en-US', { minimumFractionDigits: dp, maximumFractionDigits: dp }) : '–');
export const factor = (v, need) => num(v, digits(v, need));   // a safety factor, beside the one it needs
// A number and its unit stay on one line: a no-break space between them, in every text put() writes
const UNIT = /(\d) (?=(?:%|°[CF]?|(?:N|lbf)·(?:mm|m|in)|(?:[kM]?N|lbf|kg|lb|[kMG]?Pa|k?psi|[kM]si|mm|cm|m|µm|in|ft|g|k?Hz|rpm|ms|s|min|h|J|W|K)[²³]?)(?![\p{L}\d]))/gu;
export const tied = (s) => String(s ?? '').replace(UNIT, '$1\u00a0');
const tie = (root) => { const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT); for (let n = w.nextNode(); n; n = w.nextNode()) if (/\d /.test(n.data) && !n.parentElement?.closest('textarea, pre, code')) n.data = tied(n.data); };
// Write HTML only when it changed, and change only what is different: a button is not replaced under the pointer while a clock beside it counts, and a fold or a list stays where the user left it
const kind = (n) => (n.nodeType === 1 ? `${n.nodeName}|${n.id}|${n.dataset.do || ''}|${n.dataset.change || ''}|${n.type || ''}` : n.nodeType);   // another button is another node, so a press never lands on what took its place
const own = (n) => n.nodeType === 1 && !!(n.id || n.dataset.do), find = (n, k) => { while (n && !(own(n) && kind(n) === k)) n = n.nextSibling; return n; };
function sync(a, b) {
  let x = a.firstChild; for (let y = b.firstChild, next; y; y = next) {
    next = y.nextSibling; if (!x) { a.append(y); continue; }
    if (kind(x) !== kind(y)) { const z = own(y) && find(x, kind(y)); if (z) while (x !== z) { const n = x.nextSibling; x.remove(); x = n; } else if (own(x) && find(next, kind(x))) { a.insertBefore(y, x); continue; } }   // something new in front of a button moves it, it does not replace it: a press under way still counts
    const after = x.nextSibling;
    if (kind(x) !== kind(y)) x.replaceWith(y); else if (!x.isEqualNode(y)) {
      if (x.nodeType !== 1) x.data = y.data; else {
        const fold = x.nodeName === 'DETAILS' && x.firstElementChild?.textContent === y.firstElementChild?.textContent;
        if (x._wrong && x.getAttribute('value') !== y.getAttribute('value')) x._wrong = '';   // the setup changed underneath, by Take back or by the AI: a refused text is not of this setup any more
        for (const t of [...x.attributes]) if (!y.hasAttribute(t.name) && !(fold && t.name === 'open')) x.removeAttribute(t.name); for (const t of y.attributes) if (x.getAttribute(t.name) !== t.value && !(fold && t.name === 'open')) x.setAttribute(t.name, t.value);
        sync(x, y);
      }
    }
    x = after;
  }
  while (x) { const after = x.nextSibling; x.remove(); x = after; }
}
// A fold the user opened stays open: also when its card is drawn anew, closed and opened again, and after the page is loaded again. By its own words, without the numbers in them
const foldKey = (d) => `ratchet-studio-fold:${d.firstElementChild?.textContent.replace(/[\d.,]+/g, '').trim()}`, folds = (d, v) => { try { if (v == null) return localStorage.getItem(foldKey(d)); localStorage.setItem(foldKey(d), v); } catch { /* a browser without storage */ } return null; };
if (typeof document !== 'undefined') document.addEventListener('click', (e) => { const d = e.target.closest?.('summary')?.parentElement; if (d?.nodeName === 'DETAILS') folds(d, d.open ? '0' : '1'); }, true);
export function put(el, html) {
  if (el._h === html) { for (const x of el.querySelectorAll('input[type=checkbox][data-change]')) x.checked = x.defaultChecked; return false; } el._h = html;   // a tick that was refused goes back
  const f = el.contains(document.activeElement) ? document.activeElement : null, k = f && (f.id ? `#${CSS.escape(f.id)}` : f.dataset.do ? `[data-do="${CSS.escape(f.dataset.do)}"]` : null), top = el.scrollTop, sel = f?.selectionStart != null ? [f.selectionStart, f.selectionEnd, f.value.length] : null;
  const typed = [...el.querySelectorAll('textarea, input:not([type=checkbox])')].filter((x) => x.value !== x.defaultValue && (x.nodeName === 'TEXTAREA' || x === f)).map((x) => [x, x.value]);   // what is being written stays
  const t = document.createElement('template'); t.innerHTML = html; tie(t.content); for (const d of t.content.querySelectorAll('details')) { const v = folds(d); if (v) d.toggleAttribute('open', v === '1'); } sync(el, t.content); el.scrollTop = top;
  for (const [x, v] of typed) { const y = !x.isConnected && x.id && el.querySelector(`#${CSS.escape(x.id)}`); if (y) { y.value = v; y._kept = true; } }
  for (const x of el.querySelectorAll('input, textarea, select')) { if (typed.some(([y]) => y === x) || x._kept || x._wrong) continue; if (x.nodeName === 'SELECT') { const i = [...x.options].findIndex((o) => o.defaultSelected); if (i >= 0) x.selectedIndex = i; } else if (x.type === 'checkbox') x.checked = x.defaultChecked; else if (x.value !== x.defaultValue) x.value = x.defaultValue; }
  const g = k && !f.isConnected ? el.querySelector(k) : f; if (g && g !== f) g.focus({ preventScroll: true });
  if (sel && g?.selectionStart != null) { const [a, b, n] = sel, all = b - a === n, e = g.value.length; if (all ? g.selectionEnd - g.selectionStart !== e : g !== f) g.setSelectionRange(all ? 0 : a, all ? e : b); }   // what was marked stays marked, and an empty box that got a number is marked: the next key replaces it, it does not land in front of the old number
  return true;
}
// A number that was refused stays in its field until it is put right or the card is left; nothing is applied before that
const refusals = () => [...document.querySelectorAll('#item input')].filter((x) => x._wrong);
export const wrongText = () => refusals()[0]?._wrong || '', wrongField = () => { const x = refusals().find((y) => y.id); return x ? { id: x.id, why: x._wrong } : null; };
export const forget = () => { for (const x of refusals()) { x._wrong = ''; x.value = x.defaultValue; } };
export const ib = (id, label, todo, on, cls = '') => `<button type="button" class="ib ${cls} ${on ? 'on' : ''}" data-do="${todo}" title="${esc(label)}" aria-label="${esc(label)}"${on == null ? '' : ` aria-pressed="${!!on}"`}>${icon(id)}</button>`;
export const ai = '<i class="ai">AI</i>';
