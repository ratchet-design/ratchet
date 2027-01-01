// A probe held against a value somebody worked out or measured (setup.checks). How far off it may be is judged in Python alone (contract.judge_check, engine.py). No page and no server in here: node can run it.
import { R, G } from './runs.js';

const UNIT = { S: 'stress', U: 'len', RF: 'force', T: '°C', HFL: 'W/m²', A: 'g', F: 'Hz' };   // as the probes are listed
export const unitFor = (p) => UNIT[p?.field] || '';
const at = (id) => id.slice(6), of = (s, n) => (s.checks || []).filter((c) => c.probe === n && c.max == null);   // an AI may hold one probe against several: the card shows each, the second as known.target.1
export const isKnown = (key) => key.startsWith('known.');
export function knownRows(s, id) {
  const p = s.probes?.[at(id)], L = of(s, at(id)); if (!p) return null;
  return G('Definition', (L.length ? L : [null]).flatMap((c, i) => { const n = i ? `.${i}` : ''; return [R(`known.target${n}`, 'The value it should have, worked out by hand or measured on the real part. Empty: it is compared with nothing', 'num', c?.target ?? null, { unit: unitFor(p), short: i ? 'Or also' : 'Should be', hold: 'no value' }),
    ...(c ? [R(`known.tol_pct${n}`, 'How far off it may be before the check fails', 'num', c.tol_pct ?? null, { unit: '%', short: 'May differ', hold: 'needed' }), R(`known.source${n}`, 'Where the value comes from, such as a formula or a test', 'text', c.source || '', { short: 'Comes from' })] : [])]; }));
}
export function setKnown(s0, id, key, v) {
  const s = structuredClone(s0), n = at(id), [, k, i = 0] = key.split('.'); let c = of(s, n)[+i]; if (k === 'target' && v == null) { s.checks = (s.checks || []).filter((x) => x !== c); return tidy(s); }
  if (!c) { if (k !== 'target') return s; c = { probe: n, target: v, tol_pct: 5 }; (s.checks ??= []).push(c); }
  if (k === 'source' && !v) delete c.source; else c[k] = v; if (k === 'target') { delete c.basis; delete c.scales; } return s;   // the loads an old value was worked out for say nothing about the new one
}
const tidy = (s) => { if (s.checks && !s.checks.length) delete s.checks; return s; };
export const dropKnown = (s, n) => { if (s.checks) s.checks = s.checks.filter((c) => c.probe !== n); return tidy(s); };   // what it reads has another unit now
export const stillHolds = (s0, id) => { const s = structuredClone(s0), L = of(s, at(id)); for (const c of L) { delete c.basis; delete c.scales; } return s; };   // the server notes the loads of today with it (contract.stamp_check_basis)
export const wrongKnown = (s) => (s.checks || []).flatMap((c) => (c.max != null || !(c.probe in (s.probes || {})) ? [] : c.target === 0 ? [[`probe/${c.probe}`, 'The value cannot be 0, because how far off it is counts in percent of it.']] : !(c.tol_pct > 0) ? [[`probe/${c.probe}`, 'Type how far off it may be, above 0 %.']] : []));
