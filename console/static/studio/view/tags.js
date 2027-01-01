// Where the tags on the model stand, so that none covers another. Numbers only, no page: a tag is { key, q: its dot, off: from the dot to the tag, w, h, c: centred, lead: has a dot }, the most important one first.
// The first keeps its spot; the others go to the other side of their dot, then above or below it, then up or down. kept remembers the choice, which holds until it no longer fits, so nothing jumps while the part turns
// room: { W, H, top, walls: [{ r: [left, top, right, bottom], way: where a tag goes that would lie on it }] }
const GAP = 4, HALF = 12, SIDE = 6;
const hit = (a, b, g) => a[0] < b[2] + g && a[2] + g > b[0] && a[1] < b[3] + g && a[3] + g > b[1];
const WAYS = [[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 1, -1], [1, 1, 1], [-1, 1, -1], [-1, 1, 1]];   // side, above or below, then the way it is pushed
export function settle(tags, room, kept = new Map()) {
  const { W, H, top, walls = [] } = room, done = [], dots = tags.filter((t) => t.lead).map((t) => [t.q[0], t.q[1], t.q[0], t.q[1]]), now = new Map();
  const rect = (t, x, y) => { x = Math.max(SIDE, Math.min(W - SIDE - t.w, x)); y = Math.max(top, Math.min(H - GAP - t.h, y)); return [x, y, x + t.w, y + t.h]; };
  const spot = (t, sx, sy) => {
    const half = t.c ? t.w / 2 : 0; let r = rect(t, sx > 0 ? t.q[0] + t.off[0] - half : t.q[0] - t.off[0] - t.w + half, sy > 0 ? t.q[1] + t.off[1] - HALF : t.q[1] - t.off[1] - t.h + HALF);
    for (const { r: b, way } of walls) if (hit(r, b, 0)) r = rect(t, way === 'left' ? b[0] - t.w - GAP : way === 'right' ? b[2] + GAP : r[0], way === 'up' ? b[1] - t.h - GAP : r[1]);
    return r;
  };
  const lies = (r) => done.find((d) => hit(r, d.r, GAP - 1))?.r || walls.find((x) => hit(r, x.r, 0))?.r;
  const go = (t, [sx, sy, push]) => {
    let r = spot(t, sx, sy); for (let n = 0, b; push && n < 40 && (b = lies(r)); n++) { const y = push < 0 ? b[1] - GAP - t.h : b[3] + GAP; if (y < top || y > H - GAP - t.h) return null; r = [r[0], y, r[2], y + t.h]; }
    return lies(r) ? null : r;
  };
  const anywhere = (t) => { const o = spot(t, 1, 1); let best = null, far = Infinity; for (let y = top; y <= H - GAP - t.h; y += 14) for (let x = SIDE; x <= W - SIDE - t.w; x += 20) { const d = Math.hypot(x - o[0], y - o[1]); if (d < far && !lies([x, y, x + t.w, y + t.h])) { far = d; best = [x, y, x + t.w, y + t.h]; } } return best || o; };   // a crowd
  tags.forEach((t, i) => {
    let r = i ? null : spot(t, 1, 1), way = 0;
    if (!r) { const old = kept.get(t.key), L = [...new Set([old ?? 0, ...WAYS.keys()])], R = L.map((k) => go(t, WAYS[k])), n = R.findIndex((x) => x && !dots.some((d) => hit(x, d, 3))), m = n < 0 ? R.findIndex(Boolean) : n; way = L[m] ?? 0; r = R[m] || anywhere(t); }
    done.push({ r, way }); now.set(t.key, way);
  });
  kept.clear(); for (const [k, v] of now) kept.set(k, v); return done;
}
