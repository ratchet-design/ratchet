// The probed points as the report shows them: kept by the Studio (pins.js) in this browser, with a mark of the checked result they were read from. No page and no server in here.
// The safety factor of a drawing ends at 10 (viz.py): there it is 10 or anything above. A live one has 1,000 where there is no stress (main.js derive)
export const topped = (k, v) => k === 'sf' && (Math.abs(v - 10) < 1e-4 || v > 999);
export const KEY = (pid) => `ratchet-studio-probed:${pid}`;
export function markOf(r) { let h = 0; for (const c of JSON.stringify([r?.analysis, r?.sf, r?.levels, r?.parts])) h = (Math.imul(h, 31) + c.charCodeAt(0)) | 0; return h; }
// The rows, or null when there are none or when they belong to another result
export function probedRows(text, r) {
  let d; try { d = JSON.parse(text); } catch { return null; }
  return r && d && d.mark === markOf(r) && Array.isArray(d.rows) && d.rows.length > 1 && d.rows.every(Array.isArray) ? d.rows : null;
}
export const probedTable = (rows, esc) => `<section class="rf-chapter" id="probed"><h2>Probed points</h2><div class="tablewrap"><table><thead><tr>${rows[0].map((c) => `<th class="num">${esc(String(c))}</th>`).join('')}</tr></thead><tbody>${rows.slice(1).map((r) => `<tr>${r.map((c) => `<td class="num">${esc(String(c))}</td>`).join('')}</tr>`).join('')}</tbody></table></div></section>`;
