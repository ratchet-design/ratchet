// A material that changes with heat (material.by_temperature): which properties change, and one table with a row for each temperature. Between two rows the solver takes the line, beyond them the last value.
// The solver has such tables for common metals (materials.py) and uses them by itself while the setup has none. No page and no server in here: node can run it.
import { R, O, lib, listed, HEATED } from './runs.js'; import { say } from './units.js';

const ROOM = 20, PROPS = [['E_MPa', 'Stiffness', 'mod'], ['yield_MPa', 'Yields at', 'stress'], ['expansion_per_K', 'Expands', 'ppm'], ['conductivity_W_mK', 'Conducts heat', 'W/mK'], ['specific_heat_J_kgK', 'Holds heat', 'J/kgK'], ['nu', 'Poisson', '']];
const HEAT = ['expansion_per_K', 'conductivity_W_mK', 'specific_heat_J_kgK'], r5 = (v) => +(+v).toPrecision(5);
const plain = (m) => !m.hyperelastic && !m.orthotropic, has = (rows, k) => !!rows?.[0] && k in rows[0], used = (rows) => PROPS.filter(([k]) => has(rows, k));
function at(rows, k, T) { const i = rows.findIndex((r) => r.T_C >= T); if (i < 1) return rows.at(i)[k]; const a = rows[i - 1], b = rows[i]; return r5(a[k] + (b[k] - a[k]) * (T - a.T_C) / (b.T_C - a.T_C)); }   // i is -1 above the last row, which rows.at() takes as the last
function list(m) {   // the table of the list on this material's own numbers, as materials.py fills it in: a stiffness or a yield of its own scales it, a heat value of its own holds at every temperature
  const L = m.brittle ? null : listed(m)?.by_temperature; if (!L) return null;
  return L.map((r) => Object.fromEntries(Object.entries(r).filter(([k]) => !(HEAT.includes(k) && m[k] != null)).map(([k, v]) => [k, ['E_MPa', 'yield_MPa'].includes(k) && m[k] > 0 && L[0][k] ? r5(v * m[k] / L[0][k]) : v])));
}
export const warmKeys = (m) => used(m.by_temperature).map(([k]) => k);   // these are read from the table, not from their single number
export function warmRows(s, m) {
  const own = m.by_temperature, L = list(m), heat = HEATED.has(s.analysis); if (!plain(m) || !(own || heat)) return [];
  const out = [R('material.warm', own && !heat ? 'Read when the analysis is about heat' : L ? 'The list has values at higher temperatures for this metal, and the solver uses them' : 'Many metals get softer and weaker when they are hot', 'select', own ? 'own' : '', { short: 'When it is hot', options: O([['', L ? 'values of the list' : 'no change'], ['own', 'own values']]) })]; if (!own) return out;
  const may = PROPS.filter(([k]) => has(own, k) || (s.analysis !== 'thermal' || ['conductivity_W_mK', 'specific_heat_J_kgK'].includes(k)) && !(m.brittle && k === 'yield_MPa')), on = used(own);
  out.push(R('material.warm.props', 'What changes when it is hot. The rest keeps its single number', 'dofs', on.map(([k]) => PROPS.findIndex((p) => p[0] === k)), { short: 'What changes', options: may.map((p) => ({ value: PROPS.indexOf(p), label: p[1] })) }));
  out.push(R('material.warm.rows', 'Between two rows the value lies on the line between them; beyond the first and the last it stays', 'table', own.map((r) => [r.T_C, ...on.map(([k]) => r[k]), r]), { short: 'At each temperature', cols: [['', '°C', ''], ...on.map(([, word, unit]) => ['', unit, word])], more: (T) => [T.length > 1 ? 2 * T.at(-1)[0] - T.at(-2)[0] : T[0][0] + 100, ...T.at(-1).slice(1)] })); return out;
}
const room = (m, keys = warmKeys(m)) => { for (const k of keys) m[k] = at(m.by_temperature, k, ROOM); };   // the single number is the one at room temperature
export function setWarm(s, m, k, value) {   // writes what the rows above say; false: not one of them
  const own = m.by_temperature;
  if (k === 'warm') {
    if (!value) { delete m.by_temperature; if (listed(m)?.by_temperature) for (const h of HEAT) if (has(own, h)) delete m[h]; return true; }
    const keys = s.analysis === 'thermal' ? ['conductivity_W_mK'] : ['E_MPa', 'yield_MPa'].filter((p) => lib(m, p) != null); m.by_temperature = list(m) || [ROOM, 100].map((T) => ({ T_C: T, ...Object.fromEntries(keys.map((p) => [p, lib(m, p) ?? 0])) })); room(m); return true;
  }
  if (k === 'warm.props') {
    const L = list({ ...m, by_temperature: undefined, ...Object.fromEntries(HEAT.map((h) => [h, undefined])) }), next = value.map((i) => PROPS[i][0]); if (!next.length && !own.some((r) => r.plastic_curve)) return setWarm(s, m, 'warm', '');
    for (const [p] of PROPS) if (next.includes(p) && !has(own, p)) own.forEach((r) => { r[p] = has(L, p) ? at(L, p, r.T_C) : lib(m, p) ?? 0; }); else if (!next.includes(p) && has(own, p)) { m[p] = at(own, p, ROOM); own.forEach((r) => delete r[p]); }
    room(m); return true;
  }
  if (k === 'warm.rows') { const keys = warmKeys(m); m.by_temperature = value.map((q) => ({ ...q.at(-1), T_C: q[0], ...Object.fromEntries(keys.map((p, i) => [p, q[i + 1]])) })).sort((a, b) => a.T_C - b.T_C); room(m); return true; }
  if (has(own, k) && value > 0 && m[k] > 0) { const f = value / m[k]; own.forEach((r) => { r[k] = r5(r[k] * f); }); m[k] = value; return true; }   // another number at room temperature: the hot ones go with it, as those of the list do
  return false;
}
export function wrongWarm(m) {
  const T = m?.by_temperature; if (!T) return ''; if (T.some((r, i) => i && !(r.T_C > T[i - 1].T_C))) return 'When it is hot: two rows have the same temperature.';
  for (const [k, word] of PROPS) if (k !== 'expansion_per_K' && has(T, k)) { const r = T.find((x) => !(x[k] > 0) && !(k === 'nu' && x[k] === 0)); if (r) return `When it is hot: type a number above zero for “${word}” at ${say(r.T_C, '°C')}.`; if (k === 'nu' && T.some((x) => x.nu >= 0.5)) return 'When it is hot: Poisson lies below 0.5.'; } return '';
}
