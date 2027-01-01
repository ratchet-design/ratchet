// The user's own pictures in the report: a view of the part, a photo, a sketch, each with a caption.
import { esc } from './status.js';
const post = async (enc, body) => { const r = await fetch(`/api/parts/${enc}/report/own`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).catch(() => null), d = r ? await r.json().catch(() => ({})) : {}; if (!r || !r.ok) throw new Error(d.error || 'Ratchet does not answer.'); return d.own; };
export async function small(file, most = 2000) {   // at most 2000 px wide or high: a phone's photo is far larger than a page can show
  const im = await createImageBitmap(file), k = Math.min(1, most / Math.max(im.width, im.height)), c = document.createElement('canvas'); c.width = Math.round(im.width * k); c.height = Math.round(im.height * k);
  const g = c.getContext('2d'), jpg = file.type === 'image/jpeg'; if (jpg) { g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); } g.drawImage(im, 0, 0, c.width, c.height); const png = jpg ? '' : c.toDataURL('image/png'); return png && png.length < 6e6 ? png : c.toDataURL('image/jpeg', 0.88);
}
export function ownPictures(host, own, enc) {
  const show = (L) => {
    host.innerHTML = `<h2>Pictures</h2>${L.map((p) => `<figure class="rf-own"><img alt="${esc(p.caption)}" src="/api/parts/${enc}/report/own/${encodeURIComponent(p.file)}"><figcaption>${p.old ? '<b>Earlier result.</b> ' : ''}<span contenteditable="plaintext-only" role="textbox" aria-label="Caption" data-file="${esc(p.file)}">${esc(p.caption)}</span><button type="button" class="btn sm" data-out="${esc(p.file)}" aria-label="Remove ${esc(p.caption || 'picture')}">Remove</button></figcaption></figure>`).join('')}<p class="rf-add"><button type="button" class="btn" data-add title="Or paste one with Ctrl+V, or drop it on the page">Add a picture</button> <span role="alert" class="rf-err"></span></p>`;
    host.hidden = false;
  };
  const doing = async (body) => { try { show(await post(enc, await body())); } catch (e) { host.querySelector('.rf-err').textContent = e.message; } };
  const add = (f) => doing(async () => ({ data: await small(f).catch(() => { throw new Error('This file is not a picture that can be read.'); }), caption: f.name.replace(/\.\w+$/, '').replace(/^image$/, '').slice(0, 200) }));   // a pasted picture is always called image.png
  const dropped = (d) => [...(d?.files || [])].filter((f) => f.type.startsWith('image/'));
  document.addEventListener('paste', async (e) => { const L = dropped(e.clipboardData); if (!L.length || e.clipboardData.types.includes('text/plain')) return;   /* text from Word or Excel brings a picture of itself */ e.preventDefault(); for (const f of L) await add(f); host.scrollIntoView({ block: 'end' }); });
  document.addEventListener('dragover', (e) => { if (e.dataTransfer?.types.includes('Files')) e.preventDefault(); });
  document.addEventListener('drop', async (e) => { if (!e.dataTransfer?.types.includes('Files')) return; e.preventDefault(); for (const f of dropped(e.dataTransfer)) await add(f); });
  host.addEventListener('click', (e) => {
    const out = e.target.closest('[data-out]'); if (out) return void doing(() => ({ remove: out.dataset.out }));
    if (!e.target.closest('[data-add]')) return; const i = document.createElement('input'); i.type = 'file'; i.accept = 'image/*'; i.addEventListener('change', () => { const f = i.files[0]; if (f) add(f); }); i.click();
  });
  host.addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.target.dataset.file) { e.preventDefault(); e.target.blur(); } });
  host.addEventListener('focusout', async (e) => { const f = e.target.dataset?.file; if (f) try { await post(enc, { file: f, caption: e.target.textContent.trim().slice(0, 200) }); } catch (x) { host.querySelector('.rf-err').textContent = x.message; } });
  show(own || []);
}
// A chapter the reader does not need stays out of the saved and the printed report, on every part, and the report names it.
// Only of a plain pass: with a fail, a warning or 'not proven' everything stays. The verdict, the loads and the assumptions stay always, and so does a chapter with a warning in it.
const OUT = 'ratchet-report-out', STAY = ['Loads and supports', 'Assumptions and limits', 'Pictures'];
export function leaveOut(root) {
  let out = []; try { const L = JSON.parse(localStorage.getItem(OUT)); if (Array.isArray(L)) out = L; } catch { /* storage blocked */ }
  const said = root.querySelector('#left'), $ = (s) => root.querySelector(s); if (!$('#verdict.rp-verdict-pass') || !$('#warn')?.hidden || $('.rf-warn')) return;
  const names = new Set(), tell = () => { said.textContent = names.size ? `Left out of this report: ${[...names].join(', ')}.` : ''; };
  for (const c of root.querySelectorAll('.rf-chapter')) {
    const h = c.querySelector('h2'), name = h?.textContent.trim(); if (!name || STAY.includes(name)) continue;
    const rec = c.classList.contains('rf-rec') ? $('#rec') : null; if ([c, rec].some((e) => e && (e.querySelector('.b-failed') || /\bwarning|not proven|unproven|not converged|untrusted/i.test(e.textContent)))) continue;
    const b = document.createElement('button'); b.type = 'button'; b.className = 'btn sm rf-drop'; h.after(b);
    const show = () => { const off = out.includes(name); names[off ? 'add' : 'delete'](name); tell(); for (const e of [c, rec]) if (e) e.classList.toggle('rf-out', off); b.textContent = off ? 'Put back' : 'Leave out'; b.setAttribute('aria-label', `${b.textContent}: ${name}`); };
    b.addEventListener('click', () => { out = out.includes(name) ? out.filter((x) => x !== name) : [...out, name]; try { localStorage.setItem(OUT, JSON.stringify(out)); } catch { /* storage blocked */ } show(); }); show();
  }
}
