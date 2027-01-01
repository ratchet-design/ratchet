// Parts that only friction holds against sliding: whether it does, from the setup and the faces that touch, before anything is solved. The same rule as slip.py, which says what goes in and
// comes out (tests/test_slip.py holds the two against each other). No page in here: node can run it.
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0), len = (v) => Math.hypot(...v), join = (L) => [...L].sort().join('\n');
const before = (a, b) => { for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1; return a.length - b.length; };
export function slides(bodies, held, firm, touch, bolts, loads) {
  let of = Object.fromEntries(bodies.map((b) => [b, b])); for (const [a, b] of firm) { const x = of[a], y = of[b]; for (const k in of) if (of[k] === y) of[k] = x; }
  const grip = {}, to = {}, clamp = new Map(); for (const [b, d] of Object.entries(held)) grip[of[b]] = new Set([...(grip[of[b]] || []), ...d]);
  const L = touch.map(([n, a, b, m, mu]) => ({ n, a: of[a], b: of[b], m, mu })).filter((c) => c.a !== c.b); for (const c of L) { (to[c.a] ||= new Set()).add(c.b); (to[c.b] ||= new Set()).add(c.a); }
  const ways = (at, end, seen) => (at === end ? [seen] : [...(to[at] || [])].filter((x) => !seen.includes(x)).flatMap((x) => ways(x, end, [...seen, x])));
  for (const [n, h, t, P, lost, ax] of bolts) { if (of[h] === of[t]) continue; const w = ways(of[h], of[t], [of[h]]); if (w.length !== 1 || !ax) return null; for (let i = 1; i < w[0].length; i++) { const k = join([w[0][i - 1], w[0][i]]); clamp.set(k, [...(clamp.get(k) || []), { n, P, lost, ax }]); } }
  const side = (start, cut) => { const on = new Set([start]), todo = [start]; while (todo.length) { const x = todo.pop(); for (const y of to[x] || []) if (!on.has(y) && join([x, y]) !== cut) { on.add(y); todo.push(y); } } return [...on].sort(); };
  const sets = new Map(); for (const g of Object.values(of)) sets.set(g, [g]); for (const c of L) for (const x of [c.a, c.b]) { const I = side(x, join([c.a, c.b])); sets.set(join(I), I); }
  let best = null;
  for (const I of [...sets.values()].sort(before)) {
    const C = L.filter((c) => I.includes(c.a) !== I.includes(c.b)).map((c) => ({ ...c, m: I.includes(c.a) ? c.m : c.m && c.m.map((x) => -x) })), own = new Set(I.flatMap((g) => [...(grip[g] || [])])); if (!C.length || own.size === 3 || C.some((c) => !c.m)) continue;
    const n = C[0].m; if (C.some((c) => Math.abs(dot(n, c.m)) < 0.9998)) continue; const both = C.some((c) => dot(n, c.m) < 0), pairs = new Map(); for (const c of C) { const k = join([c.a, c.b]); pairs.set(k, Math.max(pairs.get(k) || 0, c.mu)); }
    const B = [...pairs].flatMap(([k, mu]) => (clamp.get(k) || []).map((x) => ({ ...x, mu }))), top = Math.max(...pairs.values()); if ((!B.length && !top) || B.some((x) => Math.abs(dot(n, x.ax)) < 0.98)) continue;
    if (both && !B.length) continue;   // held between two faces: how hard they press it is not known here (slip.py)
    for (const [step, F] of Object.entries(loads)) {
      if (both && Object.values(F).some((v) => Math.abs(dot(n, v)) > 1e-3 * len(v))) continue;
      const f = [0, 0, 0]; for (const [b, v] of Object.entries(F)) if (I.includes(of[b])) v.forEach((x, i) => { f[i] += x; }); const press = dot(f, n), t = f.map((x, i) => (own.has(i) ? 0 : x - press * n[i])), load = len(t); if (load <= 1e-3 * len(f) || !(load > 0)) continue;
      const push = both ? 0 : top * press, sum = (g) => Math.max(B.reduce((s, x) => s + x.mu * x.P * g(x), 0) + push, 0), most = sum(() => 1), holds = sum((x) => 1 - x.lost);
      if (!best || holds * best.load < best.holds * load) best = { contacts: C.map((c) => c.n), bolts: [...new Set(B.map((x) => x.n))], body: I[0], load, holds, most, loss: Math.max(0, ...B.map((x) => x.lost)), step };
    }
  }
  return best;
}
export const SLIDES = /The parts slide on each other at /;   // the sentence with which a check or a live update ends for this reason (slip.py, words)
