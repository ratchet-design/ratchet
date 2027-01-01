import { esc } from './status.js'; import { SF_RAMP } from './sf-ramp.js';
// Markdown subset for report.md (used by report.js)
// one size rule for every report picture, old or new: pics.py draws at DPI = PIC_DENSITY * 96 and the report shows a picture at 1/PIC_DENSITY
// of its pixels, so the text in it lands at its point size * 96/72 CSS px (pics.py FIG_PT, never above the body text), whatever the column width
export const PIC_DENSITY = 2;
if (typeof document !== 'undefined') document.addEventListener('load', (e) => {
  const im = e.target;
  if (im instanceof HTMLImageElement) im.dataset.here = '1';
  if (im instanceof HTMLImageElement && im.classList.contains('repimg') && im.naturalWidth && !im.dataset.sized) { im.dataset.sized = '1'; im.style.width = `${im.naturalWidth / PIC_DENSITY}px`; sameWidth(im); }
}, true);
// the pictures of a check are drawn when they are first asked for: until one is there, style.css says so in its place
if (typeof document !== 'undefined') document.addEventListener('error', (e) => { if (e.target instanceof HTMLImageElement) e.target.dataset.here = '0'; }, true);
// sibling figures (the pictures of one group) share ONE width, the widest of them: pictures drawn a few pixels apart no longer stagger down the page
// (the drawn text then differs by about 1 percent, far under a type-scale step)
function sameWidth(im) {
  const group = [...(im.closest('.repfig')?.parentElement || im.parentElement).querySelectorAll('img.repimg')];
  if (group.length < 2 || !group.every((g) => g.dataset.sized)) return;
  const w = Math.max(...group.map((g) => g.naturalWidth)) / PIC_DENSITY;
  for (const g of group) g.style.width = `${w}px`;
}
// SF pictures made before pics.py used the viewer's ramp colour the lowest SF red and the highest green: such a picture
// (green pixels found; the greens of today's pictures are pale, g < 1.4 r, so they never count) says so under it, and is redrawn in the paler red to green of the 3D view
if (typeof document !== 'undefined') document.addEventListener('load', (e) => {
  const im = e.target;
  if (!(im instanceof HTMLImageElement) || im.dataset.ramp || !/(^|[-_])(sf|fatigue)/i.test((im.getAttribute('src') || '').split('/').pop())) return;   // the file's name, never the part's
  const host = im.closest('.repfig'); if (!host) return;
  im.dataset.ramp = '1';
  let green = 0;
  try {
    const c = document.createElement('canvas'); c.width = c.height = 48;
    const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(im, 0, 0, 48, 48);
    const d = x.getImageData(0, 0, 48, 48).data;
    for (let i = 0; i < d.length; i += 4) if (d[i + 1] > 70 && d[i + 1] > 1.5 * d[i] && d[i + 1] > d[i + 2] + 20) green++;
  } catch { return; }
  if (green < 12 || host.querySelector('.rampnote')) return;
  let done = false;
  const src = im.getAttribute('src') || '';   // read before recolor swaps in a data: URL
  try { done = recolor(im); } catch { /* canvas blocked: keep the picture and say what its colours mean */ }
  const n = document.createElement('small'); n.className = 'rampnote';
  // the caption names the picture's own run (mesh level from its file name) and quantity, never "SF": a part may have no verdict SF
  const lvl = (src.match(/(?:^|\/)(coarse|fine)[-_]/i) || [])[1];
  const run = lvl ? `${lvl[0].toUpperCase()}${lvl.slice(1).toLowerCase()}-mesh picture` : 'Stored picture';
  // a part with no verdict SF: the margin picture is for reference only, and the caption says why it is not the SF
  const q = /fatigue/i.test(src.split('/').pop()) ? 'fatigue margin' : document.body.dataset.nosf === '1' ? 'local strength margin (yield ÷ local stress, for reference only: no load check backs it, so it is not a safety factor)' : 'strength margin (yield ÷ local stress)';
  n.textContent = done ? `${run}, recoloured to the 3D view’s ramp: red is the lowest ${q}, green the highest.`
    : `${run} with its own colour bar: red is the lowest ${q}, green the highest.`;
  // one caption per figure group: skip it when a sibling figure already carries the same words
  if (![...(host.parentElement?.querySelectorAll('.rampnote') || [])].some((x) => x.textContent === n.textContent)) host.append(n);
}, true);
// old pictures: matplotlib RdYlGn times a Lambert shade (pics.py render). Each coloured pixel is matched to the RdYlGn colour with the same
// direction (the shade only scales it), then redrawn as the same shade of the one SF ramp (sf-ramp.js)
const hexs = (a) => a.map((h) => [0, 2, 4].map((k) => parseInt(h.slice(k, k + 2), 16)));
const RDYLGN = hexs(['a50026', 'd73027', 'f46d43', 'fdae61', 'fee08b', 'ffffbf', 'd9ef8b', 'a6d96a', '66bd63', '1a9850', '006837']);
const SF = hexs(SF_RAMP.stops.map((h) => h.slice(1)));
const lerp = (st, t) => { const x = t * (st.length - 1), i = Math.min(st.length - 2, Math.floor(x)), f = x - i; return st[i].map((v, k) => v + (st[i + 1][k] - v) * f); };
const N = 128, OLD = [], NEW = [];
for (let j = 0; j < N; j++) { const t = j / (N - 1), o = lerp(RDYLGN, t), m = Math.hypot(...o); OLD.push([o[0] / m, o[1] / m, o[2] / m, m]); NEW.push(lerp(SF, t)); }
function recolor(im) {
  const w = im.naturalWidth, h = im.naturalHeight; if (!w || !h) return false;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(im, 0, 0);
  const img = x.getImageData(0, 0, w, h), d = img.data, memo = new Map();
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i], g = d[i + 1], b = d[i + 2], mx = Math.max(r, g, b);
    if (mx < 40 || mx - Math.min(r, g, b) < 24) continue;   // greys (excluded zones, text, edges, background) stay
    const key = (r << 16) | (g << 8) | b; let out = memo.get(key);
    if (!out) {
      const m = Math.hypot(r, g, b); let best = 0, bd = -1;
      for (let j = 0; j < N; j++) { const o = OLD[j], dot = (r * o[0] + g * o[1] + b * o[2]) / m; if (dot > bd) { bd = dot; best = j; } }
      const s = Math.min(1, m / OLD[best][3]); out = NEW[best].map((v) => Math.round(v * s)); memo.set(key, out);
    }
    d[i] = out[0]; d[i + 1] = out[1]; d[i + 2] = out[2];
  }
  x.putImageData(img, 0, 0);
  im.dataset.ramp = 'redrawn'; im.src = c.toDataURL('image/png');
  return true;
}
const CLS = { t: '', n: ' class="num"', c: ' class="ctr"' };
const yn = (b) => `<span class="badge${b ? ' b-pass' : ' b-failed'}">${b ? 'Pass' : 'Fail'}</span>`;
function inline(s, base) {
  return esc(s).replace(/\[(\s*-?\d[\d.,e+-]*(?:\s*,\s*-?\d[\d.,e+-]*)+\s*)\]/gi, '($1)')   // a list of numbers reads as (x, y, z), not as a raw array
    .replace(/!\[([^\]]*)\]\((pics\/[A-Za-z0-9_.-]+\.png)\)/g, `<span class="repfig"><img class="repimg" alt="$1" src="${esc(base)}$2"></span>`)
    .replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*(PASS|FAIL)\*\*/g, (m, w) => yn(w === 'PASS')).replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');   // a verdict word is the one chip, never bold text
}
export function md(src, base) {
  const lines = src.split('\n'); let out = '', i = 0;
  const top = Math.min(...(src.match(/^#+(?=\s)/gm) || ['#']).map((s) => s.length)); // shallowest heading renders as h3
  // a cell may hold an escaped pipe (GFM "\\|"): it stays in the cell as "|"
  const cells = (l) => l.trim().replace(/^\||(?<!\\)\|$/g, '').split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, '|'));
  while (i < lines.length) {
    const l = lines[i];
    if (l.startsWith('```')) {
      let code = ''; i++;
      while (i < lines.length && !lines[i].startsWith('```')) code += lines[i++] + '\n';
      i++; out += `<pre>${esc(code)}</pre>`;
    } else if (/^#{1,6}\s/.test(l)) {
      const n = Math.min(l.match(/^#+/)[0].length - top, 1) + 3; out += `<h${n}>${inline(l.replace(/^#+\s*/, ''), base)}</h${n}>`; i++;
    } else if (l.includes('|') && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1] || '')) {
      const head = cells(l); i += 2; const rows = [];
      while (i < lines.length && lines[i].includes('|')) rows.push(cells(lines[i++]));
      const isNum = (c) => /^[-+]?[\d.,]+(e[-+]?\d+)?%?$/i.test(c), isYn = (c) => /^(yes|no|pass|fail)$/i.test(c);
      const col = (j) => (rows.length && rows.every((r) => isYn(r[j] || '')) ? 'c' : rows.length && rows.every((r) => isNum(r[j] || '')) ? 'n' : 't');
      // a mode-frequency row (f1, f2…) names its unit: the report header says mm · MPa · N, which does not cover Hz
      const cell = (c, j) => (isYn(c) ? yn(/^(yes|pass)$/i.test(c)) : j === 0 && /^f\d+$/.test(c) ? `${esc(c)} (Hz)` : inline(c, base));
      out += `<div class="tablewrap"><table><thead><tr>${head.map((c, j) => `<th${CLS[col(j)]}>${inline(c, base)}</th>`).join('')}</tr></thead><tbody>`
        + rows.map((r) => `<tr>${r.map((c, j) => `<td data-label="${esc(head[j])}"${CLS[col(j)]}><span class="cv">${cell(c, j)}</span></td>`).join('')}</tr>`).join('') + '</tbody></table></div>';
    } else if (/^\s*[-*]\s/.test(l)) {
      out += '<ul>'; while (i < lines.length && /^\s*[-*]\s/.test(lines[i])) out += `<li>${inline(lines[i++].replace(/^\s*[-*]\s/, ''), base)}</li>`; out += '</ul>';
    } else if (!l.trim()) i++;
    else {
      let p = ''; while (i < lines.length && lines[i].trim() && !/^(#|```|\s*[-*]\s)/.test(lines[i]) && !lines[i].includes('|')) p += lines[i++] + ' ';
      if (!p) { p = lines[i++]; }
      out += `<p>${inline(p.trim(), base)}</p>`;
    }
  }
  return out;
}
