"""A mark on the model whose place the part covers says so (view/behind.js): what covers it, what does not, and from where the place is seen. The end of a U: two walls, x 0 to 10 and 30 to 40, on a floor, y 0 to 60, 40 high.
Run from app/: pixi run python tests/test_studio_behind.py   (needs node, no solver)"""
import json, os, shutil, subprocess, sys
from testkit import FAIL, ok
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [HERE]
import assembly

JS = """import { anchor, covered, sights, isInside } from './console/static/studio/view/behind.js'; import { nearestOn } from './console/static/studio/surface.js';
const box = (id, a, b, more = {}) => { const pos = []; for (let i = 0; i < 8; i++) pos.push(i & 1 ? b[0] : a[0], i & 2 ? b[1] : a[1], i & 4 ? b[2] : a[2]); return { id, pos, index: [0,2,1, 1,2,3, 4,5,6, 5,7,6, 0,1,4, 1,5,4, 2,6,3, 3,6,7, 0,4,2, 2,4,6, 1,3,5, 3,7,5], ...more }; };
const A = box('left', [0, 0, 0], [10, 60, 40]), B = box('right', [30, 0, 0], [40, 60, 40]), F = box('floor', [0, 0, -10], [40, 60, 0]), U = [A, B, F], L = 80, p = [10, 30, 20], far = { at: [300, 30, 20] }, o = {}, c = (b, e = far, clip = null, q = p) => covered(b, q, e, L, clip);
o.wall = c(U); o.near = c([A, F]); o.back = c([A], { at: [-300, 30, 20] }); o.flat = [covered(U, p, { dir: [1, 0, 0] }, L, null, [1, 0, 0]), covered(U, p, { dir: [0, 0, 1] }, L, null, [1, 0, 0])]; o.between = c(U, { at: [20, 30, 20] });
o.off = c([A, { ...B, off: true }, F]); o.cut = [c(U, far, [-1, 0, 0, 25]), c(U, far, [-1, 0, 0, 50])]; o.face = c([A, { ...box('x', [20, 0, 0], [20, 60, 40]), face: true }], far, [-1, 0, 0, 20 - 1e-9]);
const v = (x) => ({ ...B, field: Array(8).fill(x), above: 5 }); o.above = [c([A, v(4)]), c([A, v(6)])];
o.bent = c([A, { ...B, pos: B.pos.map((x, i) => (i % 3 === 2 ? x + 30 : x)) }, F]);
const a = anchor([A, B, F], [10.01, 30, 20], nearestOn); o.on = [a.id, a.n, +a.gap.toFixed(3), isInside(a, L)]; o.deep = isInside(anchor([A], [5, 30, 20], nearestOn), L);
const S = [...sights(U, p, [1, 0, 0], [1, 0, 0], L)]; o.sees = [S.length > 0, S.every((d) => !covered(U, p, { dir: d }, L, null, [1, 0, 0])), S[0]]; o.none = [...sights(U, [5, 30, 20], [1, 0, 0], [1, 0, 0], L)].length; console.log(JSON.stringify(o));"""


def marks():
    if not shutil.which("node"): print("SKIP: no node here"); return
    r = subprocess.run(["node", "--input-type=module", "-e", JS], cwd=HERE, capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode: return ok("behind.js runs", False, r.stderr[-600:])
    o = json.loads(r.stdout)
    ok("the other wall covers a place, and so does the wall it lies on when seen from its back", o["wall"] and o["back"], o); ok("its own surface does not cover it", not o["near"], o)
    ok("without perspective it is the same, and from above it is free", o["flat"] == [True, False], o["flat"]); ok("what is behind the eye covers nothing", not o["between"])
    ok("a hidden or faint body covers nothing", not o["off"]); ok("what the section took away covers nothing, what it left does", o["cut"] == [False, True], o["cut"]); ok("the cut face covers what is behind it", o["face"])
    ok("what is not drawn below a value covers nothing", o["above"] == [False, True], o["above"]); ok("the bent shape decides, not the straight one", not o["bent"])
    ok("a place just off the skin lies on it", o["on"] == ["left", [1, 0, 0], 0.01, False], o["on"]); ok("one in the middle of a wall is inside", o["deep"])
    ok("a view is found that shows the place, over the wall", o["sees"][:2] == [True, True] and o["sees"][2][0] > 0, o["sees"]); ok("a place inside is seen from nowhere", o["none"] == 0, o["none"])


TAGS = """import { settle } from './console/static/studio/view/tags.js'; const P = [[-52, 38, 6], [-60, 52, 0], [0, 0, 10], [70, -40, 0], [-58, 55, 0], [66, -38, 4]], room = { W: 1064, H: 856, top: 54, walls: [{ r: [948, 52, 1060, 376], way: 'left' }, { r: [300, 790, 760, 856], way: 'up' }] };
const at = (k, n) => { const a = 2 * Math.PI * k / n, b = 0.9 * Math.sin(3 * a), [c, s, d, e] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b)]; return P.map(([x, y, z], i) => { const u = c * x + s * y, v = -s * x + c * y; return { key: i, q: [532 + 5 * u, 430 - 5 * (d * z + e * v)], off: i ? i === 5 ? [-58, 40] : [40, 46] : [58, -40], w: i ? 150 : 64, h: 24, lead: true }; }); };
const hit = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1], o = { lie: 0, out: 0, alone: 0, moved: 0, free: 0, jumps: 0, forgets: 0 }; for (const n of [40, 720]) { const kept = new Map(); let was = null, forgot = null; for (let k = 0; k < n; k++) {
  const T = at(k, n), R = settle(T, room, kept).map((x) => x.r), F = settle(T, room).map((x) => x.r); R.forEach((a, i) => { o.lie += R.some((b, j) => j > i && hit(a, b)); o.out += a[0] < 0 || a[1] < 54 || a[2] > 1064 || a[3] > 856 || room.walls.some((w) => hit(a, w.r)); });
  const own = T.map((t) => { const x = t.q[0] + t.off[0], y = t.q[1] + t.off[1] - 12; return [x, y, x + t.w, y + 24]; }); o.alone += own.some((a, i) => own.some((b, j) => j > i && hit(a, b))); const f = own[0], free = f[0] >= 6 && f[1] >= 54 && f[2] <= 1058 && f[3] <= 852 && !room.walls.some((w) => hit(f, w.r)); o.free += free; o.moved += free && Math.hypot(R[0][0] - f[0], R[0][1] - f[1]) > 1e-9;
  if (n === 720 && was) R.forEach((a, i) => { o.jumps += Math.hypot(a[0] - was[i][0], a[1] - was[i][1]) > 40; o.forgets += Math.hypot(F[i][0] - forgot[i][0], F[i][1] - forgot[i][1]) > 40; }); was = R; forgot = F; } }
const two = (x) => [{ key: 'a', q: [400, 300], off: [58, -40], w: 64, h: 24, lead: true }, { key: 'b', q: [x, 214], off: [40, 46], w: 110, h: 24, lead: true }], K = new Map(); o.side = [430, 490, 620].map((x) => { settle(two(x), room, K); return K.get('b'); }); const N = new Map(); settle(two(490), room, N); o.fresh = N.get('b'); o.full = settle(Array.from({ length: 40 }, (_, i) => ({ key: i, q: [500, 400], off: [40, 46], w: 150, h: 24, lead: true })), room).map((x) => x.r); o.full = o.full.filter((a, i) => o.full.some((b, j) => j > i && hit(a, b))).length; console.log(JSON.stringify(o));"""


def tags():  # six marks like those of a bell crank, two of them close together, in 40 views and in 720 small steps of one turn
    if not shutil.which("node"): return
    r = subprocess.run(["node", "--input-type=module", "-e", TAGS], cwd=HERE, capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode: return ok("tags.js runs", False, r.stderr[-600:])
    o = json.loads(r.stdout)
    ok("tags left where they want to stand do overlap", o["alone"] > 40, o); ok("no tag covers another", o["lie"] == 0, o); ok("none leaves the picture or lies on the colour scale or a bar", o["out"] == 0, o); ok("the tag of the verdict's place keeps its spot", o["free"] > 600 and o["moved"] == 0, o)
    ok("while the part turns a tag jumps in under 1 % of the steps, and less than without the memory", o["jumps"] < 0.01 * 719 * 6 and o["jumps"] < 0.75 * o["forgets"], o); ok("the side is kept until it no longer fits", o["side"] == [1, 1, 0] and o["fresh"] == 0, o); ok("40 tags on one place find room", o["full"] == 0, o["full"])


def words():  # the sentence stands under checks where a tightened bolt pulls, not the load
    su = {"connections": [{"name": "J", "type": "bonded", "a": "A", "b": "B"}], "regions": {"A": {"faces": [1]}, "B": {"faces": [2], "body": "UP"}}}
    say = lambda pull, press: assembly.pulled({"J": {"s": {"pull_N": pull, "press_N": press, "through_N": 3000}}}, su, {"PART": "Solid 1", "UP": "Solid 2"}).split(" Parts")[0]
    ok("pulled in part of the joint", say(3000, 3000) == "Solid 1 and Solid 2 are pulled apart (3000 N in part of the joint).", say(3000, 3000)); ok("pulled all over", say(3000, 20) == "Solid 1 and Solid 2 are pulled apart (3000 N).", say(3000, 20))
    three = {"connections": [{"name": n, "type": "bonded", "a": "A", "b": n} for n in "UV"], "regions": {"A": {"faces": [1]}, **{n: {"faces": [2], "body": n} for n in "UV"}}}; got = assembly.pulled({n: {"s": {"pull_N": k, "press_N": 0, "through_N": 3000}} for n, k in (("U", 3000), ("V", 2000))}, three, {"PART": "Plate", "U": "Lid {1}", "V": "Rib"}).split(". Parts")[0]
    ok("two pairs in one list, the larger pull first", got == "Pulled apart: Lid {1} and Plate (3000 N), Plate and Rib (2000 N)", got)


if __name__ == "__main__":
    marks(); tags(); words(); print(f"{len(FAIL)} failed" if FAIL else "all passed"); sys.exit(bool(FAIL))
