// The picture of the view for a report or a mail: the model with its labels, the colour scale and the axes, and a line under it that says which part it is and what it was judged.
const css = (e) => getComputedStyle(e), shows = (e, c) => c.display !== 'none' && c.visibility !== 'hidden' && +c.opacity > 0;
const STYLE = ['fill', 'stroke', 'stroke-width', 'stroke-dasharray', 'stroke-linecap', 'opacity', 'font', 'text-anchor'];

async function drawing(g, svg, at) {   // an svg keeps its look only when each of its parts carries it
  const r = svg.getBoundingClientRect(); if (!r.width || !r.height || !shows(svg, css(svg))) return; const c = svg.cloneNode(true), from = [svg, ...svg.querySelectorAll('*')], to = [c, ...c.querySelectorAll('*')];
  from.forEach((e, i) => { const s = css(e); to[i].removeAttribute('class'); to[i].setAttribute('style', STYLE.map((k) => `${k}:${s.getPropertyValue(k)}`).join(';').replaceAll('"', "'") + (s.display === 'none' ? ';display:none' : '')); });
  for (const u of c.querySelectorAll('use')) { const s = document.querySelector(u.getAttribute('href')); if (s) { const n = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); n.innerHTML = s.innerHTML; if (s.getAttribute('viewBox')) n.setAttribute('viewBox', s.getAttribute('viewBox')); u.replaceWith(n); } }
  c.setAttribute('xmlns', 'http://www.w3.org/2000/svg'); c.setAttribute('width', r.width); c.setAttribute('height', r.height); const color = css(svg).color; c.style.color = color;
  const i = new Image(); i.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(new XMLSerializer().serializeToString(c))}`; try { await i.decode(); g.drawImage(i, r.left - at.left, r.top - at.top, r.width, r.height); } catch { /* the rest of the picture is worth more than one mark */ }
}
function ramp(g, e, c, at) {   // the colour bar is laid out flat and turned: it stands on its end, the lowest value at the foot
  const r = e.getBoundingClientRect(), G = g.createLinearGradient(0, r.bottom - at.top, 0, r.top - at.top), L = [...c.backgroundImage.matchAll(/((?:rgba?|color|oklch|oklab)\([^)]*\))((?:\s+[\d.]+%)*)/g)]; if (!L.length) return;
  L.forEach(([, col, p], i) => { const P = p.match(/[\d.]+/g)?.map(Number) || [i / Math.max(1, L.length - 1) * 100]; for (const x of P) G.addColorStop(Math.min(1, Math.max(0, x / 100)), col); }); g.fillStyle = G; g.fillRect(r.left - at.left, r.top - at.top, r.width, r.height);
}
async function paint(g, e, at) {
  const c = css(e); if (!shows(e, c)) return; if (e.namespaceURI.endsWith('svg')) return drawing(g, e, at); const r = e.getBoundingClientRect(), x = r.left - at.left, y = r.top - at.top;
  if (/gradient/.test(c.backgroundImage)) ramp(g, e, c, at); else {
    const b = parseFloat(c.borderTopWidth) || 0; g.beginPath(); g.roundRect(x + b / 2, y + b / 2, Math.max(0, r.width - b), Math.max(0, r.height - b), Math.min(r.height / 2, parseFloat(c.borderTopLeftRadius) || 0)); g.fillStyle = c.backgroundColor; g.fill();
    if (b && c.borderTopStyle !== 'none') { g.strokeStyle = c.borderTopColor; g.lineWidth = b; g.setLineDash(c.borderTopStyle === 'dashed' ? [4, 3] : []); g.stroke(); g.setLineDash([]); }
  }
  if (e.nodeName === 'SELECT') return void write(g, e.selectedOptions[0]?.text || '', c, x + 8, y + r.height / 2);
  for (const n of e.childNodes) if (n.nodeType === 1) await paint(g, n, at); else if (n.nodeType === 3 && n.data.trim()) lines(n).forEach(([t, q]) => write(g, t, c, q.left - at.left, (q.top + q.bottom) / 2 - at.top));
}
const write = (g, t, c, x, y) => { g.font = `${c.fontStyle} ${c.fontWeight} ${c.fontSize} ${c.fontFamily}`; g.fillStyle = c.color; g.textBaseline = 'middle'; g.fillText(t, x, y + 0.5); };
function lines(n) {   // the text as it is broken on the page: [text, where it stands]
  const out = [], r = document.createRange(); for (let i = 0; i < n.length; i++) { r.setStart(n, i); r.setEnd(n, i + 1); const q = r.getClientRects()[0]; if (!q || !q.width) continue; const l = out.at(-1); if (l && Math.abs(l[1].top - q.top) < 3) l[0] += n.data[i]; else out.push([n.data[i], q]); } return out;
}
const PARTS = ['#ov', '#tags', '#legend', '#triad', '#cmp'], FOOT = 40;
export async function pictureOf(viewer, name, said) {   // a canvas; name and said stand under the picture, left and right
  viewer.now(); await document.fonts?.ready; const gl = viewer.r.domElement, st = viewer.host.getBoundingClientRect(), k = Math.max(2, gl.width / st.width), o = document.createElement('canvas'); o.width = Math.round(st.width * k); o.height = Math.round((st.height + FOOT) * k);
  const g = o.getContext('2d'), page = css(document.documentElement), bg = page.getPropertyValue('--bg').trim() || '#fff'; g.scale(k, k); g.fillStyle = bg; g.fillRect(0, 0, st.width, st.height + FOOT); g.drawImage(gl, 0, 0, st.width, st.height);
  const hide = document.querySelectorAll('#cmp .bt'); for (const b of hide) b.style.visibility = 'hidden'; try { for (const id of PARTS) { const e = document.querySelector(id); if (e && !e.hidden) await paint(g, e, st); } } finally { for (const b of hide) b.style.visibility = ''; }
  const b = css(document.body), y = st.height + FOOT / 2, fg = page.getPropertyValue('--fg').trim(); g.fillStyle = page.getPropertyValue('--line').trim() || fg; g.fillRect(0, st.height, st.width, 1); g.fillStyle = fg; g.textBaseline = 'middle';
  g.font = `400 14px ${b.fontFamily}`; const w = g.measureText(said).width; g.fillText(said, st.width - w - 16, y); g.font = `600 14px ${b.fontFamily}`; let t = name; while (t.length > 1 && g.measureText(t).width > st.width - w - 48) t = `${t.replace(/…$/, '').slice(0, -1)}…`; g.fillText(t, 16, y); return o;
}
export const pngOf = (canvas) => new Promise((ok, no) => { canvas.toBlob((b) => (b ? ok(b) : no(new Error('no picture'))), 'image/png'); });
