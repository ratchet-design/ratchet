// The report as one file that opens anywhere: this page without its buttons, in the light look, with styles, fonts and pictures inside. No script, no address of this PC.
const data = async (url) => {
  const r = await fetch(url); if (!r.ok) throw new Error(`${r.status}`);
  const b = await r.blob(); return new Promise((ok, no) => { const f = new FileReader(); f.onload = () => ok(f.result); f.onerror = no; f.readAsDataURL(b); });
};
const once = () => { const had = new Map(); return (u) => { if (!had.has(u)) had.set(u, data(u)); return had.get(u); }; };

async function styles(get) {
  const out = [], read = async (sheet) => {
    for (const r of sheet.cssRules) {
      if (r.styleSheet) { await read(r.styleSheet); continue; }
      let t = r.cssText;
      for (const [all, , u] of [...t.matchAll(/url\((["']?)([^"')]+)\1\)/g)]) if (!u.startsWith('data:')) t = t.replaceAll(all, `url("${await get(new URL(u, sheet.href || location.href).href)}")`);
      out.push(t);
    }
  };
  for (const s of document.styleSheets) await read(s);
  return out.join('\n').replace(/<\/style/gi, '<\\/style');
}

export async function reportHtml() {
  const get = once(), page = document.getElementById('main').cloneNode(true);
  page.querySelectorAll('.rp-bar, .rf-out, .rf-edit, #sub, #unitnote, .rp-warn .btn, script, .rf-add, button, .rf-own span:empty, #own:not(:has(figure)), [hidden], .hide').forEach((e) => e.remove());
  page.querySelectorAll('details').forEach((e) => { e.open = true; });
  page.querySelectorAll('a').forEach((a) => a.replaceWith(...a.childNodes));
  page.querySelectorAll('[contenteditable]').forEach((e) => { e.removeAttribute('contenteditable'); e.removeAttribute('role'); e.removeAttribute('aria-label'); });
  let missing = 0;
  await Promise.all([...page.querySelectorAll('img')].map(async (i) => {
    try { i.src = await get(i.src); i.removeAttribute('loading'); i.dataset.here = '1'; } catch { missing += 1; i.closest('figure, .repfig')?.remove(); i.remove(); }
  }));
  const head = document.implementation.createHTMLDocument(document.title.replace(/^Report · /, 'Report – ')); head.documentElement.lang = 'en'; head.documentElement.dataset.theme = 'light';
  head.head.insertAdjacentHTML('afterbegin', `<meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; font-src data:; style-src 'unsafe-inline'"><meta name="viewport" content="width=device-width, initial-scale=1">`);
  const st = head.createElement('style'); st.textContent = `${await styles(get)}\nhtml, body { background: #fff !important; } .rp { --under: #fff; }`; head.head.append(st);
  head.body.append(head.importNode(page, true));
  return { html: `<!doctype html>\n${head.documentElement.outerHTML}`, missing };
}

export function saveFile(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000); }
