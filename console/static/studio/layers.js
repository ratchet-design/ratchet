// Printed parts: the check across the layers (setup block "fdm", fdm.py) and the one direction the layers stack in, which the manufacturing check reads too (dfm.build_dirs).
// The rule itself, what passes and which direction counts are Python's alone. No page and no server in here: node can run it.
import { R, G, of, lib } from './runs.js';

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
export const layered = (s) => of(s) === 'static';   // the only analysis whose stress it reads
export const wayOf = (v) => { const l = Math.hypot(...(v || [0])) || 1, i = (v || []).findIndex((x) => Math.abs(x) > 0.999 * l); return i < 0 ? (v || []).map((x) => +(x / l).toFixed(2)).join(', ') : `${v[i] < 0 ? '−' : '+'}${'XYZ'[i]}`; };
const breaksAt = (m) => lib(m, 'Sut_MPa') ?? lib(m, 'yield_MPa');
const guess = (m, factor) => { const b = breaksAt(m); return factor && b ? +(factor * b).toPrecision(3) : null; };   // no test of an upright bar is known: the share the process table gives (dfm.TABLE)
export const isGuess = (s, factor) => s.fdm?.z_strength_MPa != null && s.fdm.z_strength_MPa === guess(s.material, factor);

export function addLayers(s0, print) {
  const s = structuredClone(s0), own = lib(s.material, 'z_strength_MPa'), z = own == null ? guess(s.material, print?.z_factor ?? 0.5) : null;
  s.fdm = { build_dir: [...(print?.build_dir || [0, 0, 1])], ...(z ? { z_strength_MPa: z } : {}), sf_required: 1.5 }; return { setup: s, nodeId: 'fdm' };
}
export function layerDetails(s) {
  const f = s.fdm; if (!f) return { title: 'Print layers', groups: [], actions: [{ id: 'add-def' }] };
  return { title: 'Print layers', actions: [{ id: 'delete' }], groups: [G('Definition', [R('fdm.build_dir', 'The direction the layers stack in, one on top of the other. The check of how it is made uses the same one', 'dir', f.build_dir || [0, 0, 1], { short: 'Layers stack' }),
    R('fdm.z_strength_MPa', 'The stress at which two layers come apart when they are pulled', 'num', f.z_strength_MPa ?? lib(s.material, 'z_strength_MPa'), { unit: 'stress', short: 'Across layers', hold: 'needed' }), R('fdm.sf_required', 'The safety factor the layers need', 'num', f.sf_required ?? 1.5, { short: 'Needed SF' })]),
  G('Advanced', [R('fdm.shear_strength_MPa', 'The stress at which two layers slide apart. Empty: the strength across the layers divided by √3, which is assumed and not tested', 'num', f.shear_strength_MPa ?? null, { unit: 'stress', short: 'Slides at' })])] };
}
export function setLayer(s0, key, v) { const s = structuredClone(s0), k = key.slice(4); if (v == null || v === '') delete s.fdm[k]; else s.fdm[k] = v; return s; }
export const dropLayers = (s0) => { const s = structuredClone(s0); delete s.fdm; return { setup: s }; };
export function wrongLayers(s) {
  const f = s.fdm, out = [], z = f && (f.z_strength_MPa ?? lib(s.material, 'z_strength_MPa')); if (!f) return out;
  if (!layered(s)) out.push(['fdm', 'The print layers are checked in a stress run only.']); if (z == null) out.push(['fdm', 'Type how strong it is across the layers. This material has no number for it.']);
  for (const v of [z, f.shear_strength_MPa, f.sf_required]) if (v != null && !(v > 0)) { out.push(['fdm', 'Strengths and the safety factor are above zero.']); break; }
  if (f.build_dir && !f.build_dir.some((x) => x)) out.push(['fdm', 'A direction needs one number that is not 0.']); return out;
}
// another material: the number for the old one says nothing about it. s has the new material already
export function fitLayers(s, was, factor) {
  const f = s.fdm; if (f?.z_strength_MPa == null || same(was, s.material)) return []; const own = lib(s.material, 'z_strength_MPa'), g = [factor, 0.5].map((q) => [q, guess(was, q)]).find(([, x]) => x === f.z_strength_MPa)?.[0];
  if (own != null) { delete f.z_strength_MPa; return ['It has its own strength across the print layers.']; } if (g) { const z = guess(s.material, g); if (z) { f.z_strength_MPa = z; return ['Its strength across the print layers is assumed again.']; } }
  return ['The strength across the print layers is still the one of the old material.'];
}
