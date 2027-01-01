// The one number format for a displayed quantity, in every unit system (Details, Part summary, outline notes, results, probes, Get it made):
// at most DISPLAY_SIG (4) significant figures, no float noise (0.0975437 lb/in³ reads 0.09754), never padded, 4+ digit numbers separated (10,730).
// A value is rounded by this rule when it is shown; the stored value keeps its full precision.
export const DISPLAY_SIG = 4;
export const sig4 = (x, sig = DISPLAY_SIG) => { const n = Number(x); return Number.isFinite(n) ? Number(n.toPrecision(sig)) || 0 : n; };   // || 0: never -0
export const qty = (x, sig = DISPLAY_SIG) => {
  const n = sig4(x, sig);
  if (!Number.isFinite(n)) return String(x);
  if (n !== 0 && (Math.abs(n) < 1e-3 || Math.abs(n) >= 1e21)) return n.toExponential(sig - 1).replace(/(\.\d*?)0+e/, '$1e').replace('.e', 'e');   // 6.6e-5, not 0.000066
  return n.toLocaleString('en-US', { maximumFractionDigits: 20 });
};
// The decimals of a safety factor: 2, and more where a factor below the needed one would read as the needed one (1.4996 of 1.5). The rule of contract.shown.
export const digits = (v, need) => { let d = 2; while (d < 6 && v < need && Number(v).toFixed(d) >= need) d += 1; return d; };
// A count of things (elements, nodes, mesh points): a whole number, never rounded to significant figures, 4+ digits separated (12,345).
export const count = (n) => Math.round(Number(n) || 0).toLocaleString('en-US');
