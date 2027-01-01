"""Assemblies built on the Studio page by clicks alone, from STEP files to a verdict, each in several orders of the same clicks: the order never matters, and the numbers are those of the hand calculation.
Run from app/ with a Python that has Playwright and chromium: python tests/test_studio_assembly.py [block ...]   (the console runs in the pixi environment and solves for real)"""
import json, re, subprocess, sys, time, urllib.error
from test_studio_page import HERE, PY, ok, run_blocks
from test_studio_results import Walk

# every body of the four assemblies, where it sits in the assembly
SHAPES = '''import sys; from build123d import *
A = (Align.MIN,) * 3; C = (Align.CENTER, Align.CENTER, Align.MIN); box = lambda x, y, z, *s: Pos(x, y, z) * Box(*s, align=A); rod = lambda x, y, z, d, h: Pos(x, y, z) * Cylinder(d / 2, h, align=C)
along = lambda x, y, z, d, h: Pos(x, y, z) * Rot(-90, 0, 0) * Cylinder(d / 2, h, align=C)   # a cylinder from there in +y
clevis = box(0, 0, 0, 40, 30, 8) + box(0, 0, 8, 40, 8, 32) + box(0, 22, 8, 40, 8, 32) - along(20, 0, 28, 10, 30)
def screwed():   # two plates and four screws, drawn at their full size in core holes of 5 mm, as most CAD files have them
    low, top, L = box(0, 0, 0, 80, 50, 12), box(0, 0, 12, 80, 50, 8), []
    for x in (15, 65):
        for y in (12, 38): low -= rod(x, y, 0, 5, 12); top -= rod(x, y, 12, 6.6, 8); s = rod(x, y, 2, 6, 18) + rod(x, y, 20, 10, 6); s.label = "Screw M6"; L.append(s)
    low.label, top.label = "Lower plate", "Upper plate"; return Compound(children=[low, top, *L])
def two(a, b): a[1].label, b[1].label = a[0], b[0]; return Compound(children=[a[1], b[1]])
def stand():   # a shaft in two uprights between two plates: 22 parts, most of them there two or four times
    L = []; add = lambda name, s: (setattr(s, "label", name), L.append(s)); al = lambda x, y, z, d, h: Pos(x, y, z) * Rot(0, 90, 0) * Cylinder(d / 2, h, align=C); base, top = box(0, 0, 0, 200, 120, 12), box(0, 30, 92, 200, 60, 8)
    for x in (15, 165):
        up = box(x, 30, 12, 20, 60, 80) - al(x, 60, 52, 24, 20)
        for y in (40, 80): up -= rod(x + 10, y, 12, 6, 14); up -= rod(x + 10, y, 78, 6, 14); base -= rod(x + 10, y, 0, 6.6, 12); base -= rod(x + 10, y, 0, 11, 6); top -= rod(x + 10, y, 92, 6.6, 8)
        add("Upright", up); add("Bushing", al(x, 60, 52, 24, 20) - al(x, 60, 52, 12, 20))
    add("Base plate", base); add("Top plate", top); add("Shaft", al(5, 60, 52, 12, 190)); add("Pulley", al(90, 60, 52, 60, 20) - al(90, 60, 52, 12, 20))
    for x in (35, 159): add("Collar", al(x, 60, 52, 22, 6) - al(x, 60, 52, 12, 6))
    for x in (25, 175):
        for y in (40, 80): add("Screw M6x20", rod(x, y, 100, 10, 6) + rod(x, y, 80, 6, 20)); add("Screw M6x16", rod(x, y, 0, 10, 6) + rod(x, y, 6, 6, 18))
    for x in (15, 185):
        for y in (15, 105): add("Foot", rod(x, y, -10, 20, 10))
    return Compound(children=L)
parts = {"left": box(0, 0, 0, 50, 20, 10), "right": box(50, 0, 0, 50, 20, 10), "first": box(0, 0, 0, 34, 20, 10), "middle": box(34, 0, 0, 33, 20, 10), "last": box(67, 0, 0, 33, 20, 10),
         "lower": box(0, 0, 0, 60, 30, 8) - rod(45, 15, 0, 8, 8), "upper": box(30, 0, 8, 60, 30, 8) + rod(45, 15, 16, 14, 0.5) - rod(45, 15, 8, 9, 9),
         "low": box(0, 0, 0, 80, 30, 12) - rod(20, 15, 0, 9, 12) - rod(60, 15, 4, 5, 8), "top": box(0, 0, 12, 80, 30, 8) - rod(20, 15, 12, 9, 8) - rod(60, 15, 12, 6.6, 8),
         "clevis": clevis, "axle": along(20, 0, 28, 10, 8) + along(20, 8, 28, 9, 14) + along(20, 22, 28, 10, 8), "below": box(0, 0, 0, 10, 10, 10), "above": box(0, 0, 10, 10, 10, 10), "apart": box(0, 0, 10.5, 10, 10, 10),
         "stack": Compound(children=[Box(60, 60, 20, align=C), Pos(0, 0, 20) * Box(40, 40, 20, align=C), Pos(0, 0, 40) * Box(20, 20, 20, align=C)]), "plate": Compound(children=[box(0, 0, 2, 20, 20, 20), box(0, 0, 0, 100, 20, 2)]), "post": two(("Post", box(17, 17, 10, 26, 26, 60)), ("Base", box(0, 0, 0, 60, 60, 10))), "sheets": two(("Lower plate", box(0, 0, 0, 100, 40, 8)), ("Upper plate", box(60, 0, 8, 100, 40, 8))), "tube": Rot(0, 90, 0) * (Cylinder(15, 80) - Cylinder(13, 80)), "screwed": screwed(), **({"stand": stand()} if "stand" in sys.argv else {})}   # three solids in one file
for n in sys.argv[2:]: export_step(parts[n], f"{sys.argv[1]}/{n}.step")
'''
# the face of a body that looks along an axis at a place, or the round one of a size nearest to a point
FACE = """([body, w]) => { const b = studio.S.M?.bodies.find((x) => x.id === body); let best = null, d = 1; for (const id of new Set(b?.faceOf || [])) { const f = studio.faceOf([id], body); if (!f) continue; let e;
  if (w.dir) { if (!f.flat || f.dir.reduce((s, x, i) => s + x * w.dir[i], 0) < 0.99) continue; e = Math.abs(f.mid.reduce((s, x, i) => s + x * w.dir[i], 0) - w.at); }
  else { if (f.flat) continue; const s = [0, 1, 2].map((i) => f.box.hi[i] - f.box.lo[i]), m = f.box.lo.map((x, i) => (x + f.box.hi[i]) / 2); e = Math.min(...s.map((x, i) => Math.abs(x - w.d) + Math.abs(s[(i + 1) % 3] - w.d))) + Math.hypot(...m.map((x, i) => x - w.mid[i])) / 10; }
  if (e < d) { d = e; best = id; } } return best; }"""
# where the mouse reaches it, once the view is turned to it
REACH = """([body, face]) => { const v = studio.viewer, r = document.querySelector('#gl').getBoundingClientRect(); v.seen(body, face); for (const way of [null, ...[1, -1].flatMap((z) => [[0.5, 0.3, z], [-0.5, 0.3, z], [0.3, -0.5, z], [1, 0.4, 0.4 * z], [-1, 0.4, 0.4 * z], [0.4, 1, 0.4 * z], [0.4, -1, 0.4 * z]])]) { if (way) v.frame(way); for (const step of [8, 3]) for (let y = r.top + 40; y < r.bottom - 20; y += step) for (let x = r.left + 6; x < r.right - 6; x += step) {
  const hit = (d) => { const p = v.pick({ clientX: x + d, clientY: y + d }); return p?.face === face && p.body === body; }; if (hit(0) && hit(2) && document.elementFromPoint(x, y)?.id === 'gl') return [x, y]; } } return null; }"""
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
def flat(axis, at, to=1): return {"dir": [to * a for a in axis], "at": to * at}


class Build(Walk):
    """An assembly in the making: the clicks of a user, each with the check that the page took it."""
    def __init__(self, C, pw, first, *others):
        subprocess.run([PY, "-c", SHAPES, str(C.tmp), first, *others], cwd=HERE, env=C.env, check=True, capture_output=True, timeout=300); self.first = first
        super().__init__(C, pw, "rocker-arm", example=True); self.p.locator("#docbtn").click()
        with self.p.expect_file_chooser() as f: self.p.locator("#pop").get_by_text("Open file…").click()
        f.value.set_files(str(C.tmp / f"{first}.step")); ok(f"{first} opens as a new part", self.until(f"location.search.includes('{first}') && window.studio?.S.M && studio.S.sees === 'cad'", 90), self.js("location.href")); self.pid = self.js("new URLSearchParams(location.search).get('part')"); self.pd = C.parts / self.pid; self.btn("Setup", "#top")
    def bar(self): return self.text("#bar").replace("\n", " ")
    def body(self, b): return "part" if b == self.first else b
    def quiet(self): return self.until("!studio.S.saving && !studio.S.draft && !studio.S.picking", 15)
    def part(self, name):
        with self.p.expect_file_chooser() as f: self.p.locator("#tools").get_by_role("button", name="Part", exact=True).click()
        f.value.set_files(str(self.C.tmp / f"{name}.step")); ok(f"{name} is added", self.until(f"studio.S.b.setup?.mating_parts?.some((m) => m.name === '{name}') && studio.S.M.bodies.some((b) => b.id === '{name}')", 60), self.bar()); self.p.keyboard.press("Escape")
    def click(self, b, face):
        """Turn to the face and click it. False: nothing of it can be reached by the mouse."""
        self.until(f"studio.S.M.bodies.some((b) => b.id === '{self.body(b)}')", 30); f = self.p.evaluate(FACE, [self.body(b), face]); at = f is not None and self.p.evaluate(REACH, [self.body(b), f])
        if at: self.p.mouse.move(*at); self.p.mouse.click(*at)
        return ok(f"a face of {b} is under the mouse", at, (face, f, self.bar()))
    def menu(self, group, kind): self.p.locator("#tools").get_by_role("button", name=group).click(); self.p.locator("#pop").get_by_text(kind, exact=True).first.click(); time.sleep(0.3)
    def n(self, key): return self.js(f"(studio.S.b.setup?.{key} || []).length")
    def steel(self, b=None):
        key = self.js("studio.S.materials.find((m) => /4130/.test(m.key + m.name))?.key"); b = b or self.first
        if b == self.first: self.p.locator("#tree [data-do='select:material']").click(); self.p.locator(f"#item [data-do='setMat:{key}']").first.click(); done = "studio.S.b.setup?.material?.yield_MPa > 0"
        else: self.p.locator(f"#tree [data-do='setBody:{b}']").click(); self.p.select_option("#c-preset", key); self.apply(); done = f"studio.S.b.setup.mating_parts.find((m) => m.name === '{b}').material?.yield_MPa > 0"
        ok(f"{b} is steel", self.until(done, 10), (self.bar(), self.text("#item"))); self.p.keyboard.press("Escape")
        if self.js("!!studio.S.body"): self.p.locator(f"#tree [data-do='setBody:{b}']").click()
    def hold(self, b, face):
        n = self.n("bcs"); self.menu("Support", "Fixed"); self.click(b, face); self.btn("Apply"); ok(f"a support on {b}", self.until(f"studio.S.b.setup?.bcs?.length === {n + 1}", 10), (self.bar(), self.text("#item"), self.js("studio.S.problems"))); self.p.keyboard.press("Escape")
    def push(self, b, face, N, way, here=False):
        n = self.n("loads")
        if here: self.click(b, face); self.btn("Force", "#item"); ok("the clicked face has the load at once", self.until("studio.S.draft && document.activeElement?.id === 'c-vector'", 5), self.text("#item"))
        else: self.menu("Load", "Force"); self.click(b, face)
        self.until("document.activeElement?.id === 'c-vector'", 5); self.p.keyboard.type(str(N)); self.p.keyboard.press("Tab"); self.p.select_option("#c-vector-d", ",".join(map(str, way))) if way else None; self.apply()
        ok(f"{N} N on {b}", self.until(f"studio.S.b.setup?.loads?.length === {n + 1}", 10) and abs(sum(x * x for x in self.setup()["loads"][n]["vector"]) ** 0.5 - N) < 0.01, (self.bar(), self.text("#item"), self.setup().get("loads"))); self.p.keyboard.press("Escape")
    def join(self, kind, a, b, **card):
        """The two faces that touch are proposed; the card is only read and applied."""
        n = self.n("connections"); self.menu("Joint", kind); ok(f"{kind}: the faces that touch are proposed", self.until("studio.S.draft && document.querySelectorAll('#item .facesb').length === 2", 5), (self.bar(), self.text("#item")))
        ends = self.js("(() => { const c = (studio.S.draft || studio.S.b.setup).connections.at(-1); return [c.a, c.b].map((r) => r?.body || r?.and?.find((x) => x.body)?.body || 'part').sort(); })()"); ok(f"{kind}: between {a} and {b}", ends == sorted((self.body(a), self.body(b))), ends); self.card(card)
        ok(f"{kind} is kept", self.until(f"studio.S.b.setup?.connections?.length === {n + 1}", 10), (self.bar(), self.text("#item"))); self.p.keyboard.press("Escape")
    def bolt(self, head, thread, **card):
        n = self.n("connections"); self.menu("Joint", "Bolt"); self.click(*head); self.click(*thread); self.card(card)
        ok("the bolt is kept", self.until(f"studio.S.b.setup?.connections?.length === {n + 1}", 10), (self.bar(), self.text("#item"))); self.p.keyboard.press("Escape")
    def card(self, values):
        for k, v in values.items(): self.p.locator(f"#c-{k}").fill(str(v)); self.p.keyboard.press("Tab")
        self.apply()
    def mesh(self, size):
        if not self.p.locator("#tree [data-do='select:mesh']").count(): self.p.locator("#tree").get_by_text("More").first.click()
        self.p.locator("#tree [data-do='select:mesh']").click(); self.p.locator("#c-mesh-size_mm").fill(str(size)); self.p.keyboard.press("Enter"); ok("the mesh size", self.until(f"studio.S.b.setup?.mesh?.size_mm === {size}", 10), (self.bar(), self.text("#item"))); self.p.keyboard.press("Escape")
    def solve(self, passes=None, **mesh):
        if passes is not None: S = self.setup(); self.C.req("POST", f"/api/parts/{self.pid}/setup", {"setup": {**S, "mesh": {**S["mesh"], "auto_passes": passes, **mesh}}}); ok("the extra mesh passes are set", self.until(f"studio.S.b.setup?.mesh?.auto_passes === {passes}", 60), self.setup()["mesh"])   # the forces in the joints do not ask for them, and with them the run needs more than the 4 GB of a test container
        for k in range(3):
            t = time.time(); done = self.check(1500) if not k else self.until("!studio.S.checking && !studio.S.waiting && ['pass', 'fail', 'notproven', 'error'].includes(studio.verdict().state)", 1500); state = self.js("studio.verdict().state"); print(f"     {self.text('#chip')}   {time.time() - t:.0f} s".replace("\n", " "), flush=True)
            if not done or state != "notproven" or k == (2 if passes is None else 1): break
            self.btn("Results", "#top"); self.p.locator("button.tag.pk").click(); b = self.p.locator("#item").get_by_role("button", name="Leave out")   # the edge of a joint, where the stress has no end: the page names it and offers to judge without it
            if not ok("not proven: the page says where and offers the way on", self.until("[...document.querySelectorAll('#item button')].some((b) => b.textContent.startsWith('Leave out'))", 10), self.text("#item")): break
            print("     ", b.inner_text(), flush=True); b.click(); ok("and checks again", self.until("studio.S.checking", 60), self.bar())
        ok("Check gives a verdict", done and state in ("pass", "fail", *(["notproven"] if passes == 0 else [])), ((self.js("studio.verdict()") or {}).get("v"), self.bar(), self.text("#tree")[:600]))
        self.btn("Results", "#top"); r = json.loads((self.pd / "results.json").read_text(encoding="utf-8")) if (self.pd / "results.json").exists() else {}; self.shot(self.pid); return (r.get("levels") or {}).get("fine") or next(iter(reversed((r.get("levels") or {"": {}}).values())))
    def moved(self): self.until("studio.S.sees === 'checked'", 20); return self.js("Math.max(...studio.S.M.bodies.map((b) => Math.max(...(b.fields.umag || [0]))))")


def near(name, got, want, pct): ok(f"{name}: {got if got is None else round(got, 4)}, by hand {round(want, 4)}", got is not None and abs(got - want) <= pct / 100 * abs(want), got)
def bend(W): return 500 * 100**3 / (3 * W.setup()["material"]["E_MPa"] * 20 * 10**3 / 12)   # F L^3 / 3 E I


def orders(f, i, C, pw):
    """A setup is solved once. Orders that end in the very same setup as order 1, lists in the same order too, are compared with it instead (SAME); every other order is solved."""
    if i not in SAME.get(f, ()): return f(C, pw, ORDERS[f][i - 1])
    first, this = [f(C, pw, ORDERS[f][k], solve=False) for k in (0, i - 1)]; ok("the same setup as with the first order of clicks", first == this, "\n".join(f"{k}: {first.get(k)} / {this.get(k)}" for k in {**first, **this} if first.get(k) != this.get(k)))


def said(W): S = json.loads(json.dumps(W.setup())); W.end(); return S


def plates(C, pw, order):
    """Two halves of a cantilever, bonded in the middle: it bends as one bar."""
    W = Build(C, pw, "left", "right"); do = {"part": lambda: W.part("right"), "steel": W.steel, "steel2": lambda: W.steel("right"), "hold": lambda: W.hold("left", flat(X, 0, -1)), "load": lambda: W.push("right", flat(X, 100), 500, (0, 0, -1)), "here": lambda: W.push("right", flat(X, 100), 500, (0, 0, -1), here=True), "join": lambda: W.join("Bonded", "left", "right"), "mesh": lambda: W.mesh(4)}
    for x in order.split(): do[x]()
    W.solve(); near("the tip moves, mm", W.moved(), bend(W), 4)
    if order == ORDERS[plates][0]: coarse_joint(W)
    W.end()


def coarse_joint(W):  # a check that ended because the elements at a joint are too large: the page names the joint, not how far another part still moves, and has one button for the way on
    W.js("(() => { const b = studio.S.b; Object.defineProperty(studio.S, 'b', { configurable: true, enumerable: true, get: () => b, set: () => {} }); })()")  # a read of the part that comes in now does not put the real result back
    say = lambda more: (W.js(f"(() => {{ const r = studio.S.b.results; delete r.wide_margin; const n = studio.S.b.setup.connections[0].name; Object.assign(r, {{ converged: false, pass: false, change_pct: {{ ...r.change_pct, vm_max: 19.08 }}, mesh_passes: {{ ...r.mesh_passes, proven: false, next_s: null, open_contacts: [n], stop_reason: `the elements are too large where '${{n}}' touches`, ...{json.dumps(more)} }} }}); }})()"), W.js("import('/studio/store.js').then((m) => m.emit())"), W.until(f"/Not proven yet/.test(document.querySelector('#readout').innerText)", 5), W.text("#readout .sum"))[-1]
    t = say({"stop": "time_limit", "next_s": 95}); ok("not proven: it names the joint and what the finer mesh takes", re.search(r"too large where [“'].+[”'] touches\. Smaller elements there take at least 2 min", t) and "apart" not in t and "Check on a finer mesh" in t, t)
    t = say({"stop": "node_limit"}); ok("no room for it: the one step that is left has a button", "Too little memory for a finer mesh" in t and "Finer mesh on a face" in t and "apart" not in t, t); W.shot("coarse-joint")
    W.js("studio.act.openPop('verdict')"); time.sleep(.4); t = W.text("#readout .sum") + "\n" + W.text("#pop"); ok("Why and the panel beside it say the same", "too large where" in t and "had not settled" not in t and "Finer mesh on a face" in t, t); W.p.keyboard.press("Escape")
    W.btn("Finer mesh on a face", "#readout"); ok("and it starts the finer mesh", W.until("studio.S.draft && /size/i.test(document.querySelector('#item').innerText)", 5), W.text("#item"))
    W.js("(() => { const b = studio.S.b; Object.defineProperty(studio.S, 'b', { configurable: true, enumerable: true, writable: true, value: b }); })()")


def chain(C, pw, order):
    """The same bar out of three pieces, held at the first one only."""
    W = Build(C, pw, "first", "middle", "last"); do = {"part2": lambda: W.part("middle"), "part3": lambda: W.part("last"), "steel": W.steel, "steel2": lambda: W.steel("middle"), "steel3": lambda: W.steel("last"), "hold": lambda: W.hold("first", flat(X, 0, -1)), "load": lambda: W.push("last", flat(X, 100), 500, (0, 0, -1)), "join": lambda: W.join("Bonded", "first", "middle"), "join2": lambda: W.join("Bonded", "middle", "last"), "mesh": lambda: W.mesh(4)}
    for x in order.split(): do[x]()
    W.solve(); near("the tip moves, mm", W.moved(), bend(W), 4); W.end()


def nut_heights(pd, name, tag="fine"):
    """Where the solver's own input holds the nut end of a bolt: the lowest and the highest z of the nodes tied to its lower point."""
    xyz, pair, eqs, kind = {}, [], [], ""
    for f in (pd / "mesh" / f"part-{tag}.inp", pd / "fea" / tag / "job.inp"):
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.startswith("*"): kind = ln.replace(" ", "").upper(); eqs += [[]] if kind.startswith("*EQUATION") else []; continue
            v = [x.strip() for x in ln.split(",") if x.strip()]
            if kind.startswith("*NODE") and len(v) == 4: xyz[int(v[0])] = float(v[3])
            elif kind.startswith("*NSET") and kind.endswith(f"NSET=BN_{name}".replace(" ", "").upper()): pair += map(int, v)
            elif kind.startswith("*EQUATION") and len(v) > 2: eqs[-1] += [int(x) for x in v[::3]]
    t = min(pair, key=xyz.get); z = [xyz[n] for e in eqs if t in e and len(e) > 8 for n in e if n != t]; return (round(min(z), 2), round(max(z), 2)) if z else None


def lap(C, pw, order, solve=True):
    """Two plates that overlap, one bolt through both: the bolt keeps its preload, the plates press on each other with it, and friction carries the pull across."""
    W = Build(C, pw, "lower", "upper"); do = {"part": lambda: W.part("upper"), "steel": W.steel, "steel2": lambda: W.steel("upper"), "hold": lambda: W.hold("lower", flat(X, 0, -1)), "load": lambda: W.push("upper", flat(X, 90), 1000, X), "touch": lambda: W.join("Contact", "lower", "upper", friction=0.2), "bolt": lambda: W.bolt(("upper", flat(Z, 16.5)), ("lower", {"d": 8, "mid": [45, 15, 4]}), d_mm=8, preload_N=10000), "mesh": lambda: W.mesh(8)}
    for x in order.split(): do[x]()
    if not solve: return said(W)
    L = W.solve(0, auto_refine=False); c = L.get("connections") or {}; print("     joints:", json.dumps(c)[:1500], flush=True); T = {k["name"]: k["type"] for k in W.setup()["connections"]}; b, p = [next((c.get(n) or {} for n, t in T.items() if t == k), {}) for k in ("bolt", "contact")]; last = next(reversed(b), None)
    near("the bolt is tightened to, N", (b.get("preload") or {}).get("axial_N"), 10000, 1); near("the plates press with, N", (p.get("preload") or {}).get("normal_N"), 10000, 2); near("under the pull the bolt has, N", (b.get(last) or {}).get("axial_N"), 10000, 6); W.js(f"studio.act.select('conn/{[k['type'] for k in W.setup()['connections']].index('bolt')}')"); W.until("document.querySelector('#item')?.innerText.includes('is held')", 5); ok("the card of the bolt says that the flat ring under the nut holds its nut end", "is held on the flat ring under its head and on the flat ring under its nut." in W.text("#item") and W.js("document.querySelector('#c-nut')?.value") == "ring", W.text("#item")); ok("it also says how hard the head presses", "The bolt head presses on its seat with a mean of" in W.text("#item"), W.text("#item")); ok("the seat has its line beside the stress", any(x["bolt"] == b_ and x["end"] == "head" and x["sf"] > 1 for b_ in [n for n, t in T.items() if t == "bolt"] for x in (W.js("studio.S.b.results.joints") or {}).get("seats") or []) and "Head of" in W.text("#readout"), W.text("#readout")); bn = next(n for n, t in T.items() if t == "bolt"); z = nut_heights(W.pd, bn); ok("and in the solver's input the nut end is on the flat face alone", z == (0, 0), z); W.shot("lap-held"); near("the wall holds, N", W.js("studio.act.reactions().find((r) => !r.joint)?.total"), 1000, 2)
    if order.startswith("part steel steel2 touch bolt"): W.p.locator("#c-nut").select_option("wall"); W.apply(); ok("the choice of the wall is saved", W.until("studio.S.b.setup?.connections?.some((c) => c.nut === 'wall')", 10), W.setup()["connections"]); W.solve(0, auto_refine=False); W.js(f"studio.act.select('conn/{[k['type'] for k in W.setup()['connections']].index('bolt')}')"); ok("then the card says the wall of the hole", W.until("document.querySelector('#item')?.innerText.includes('at its other end, on the wall of its hole, as a thread holds it: its nut end is set to the wall')", 5), W.text("#item")); z = nut_heights(W.pd, bn); ok("and in the solver's input the nut end is on the wall, over the height of the plate", z == (0, 8), z)
    W.end()


def clevis(C, pw, order, solve=True):
    """An axle that lies in the two holes of a clevis: contact only, half of the load on each side."""
    W = Build(C, pw, "clevis", "axle"); do = {"part": lambda: W.part("axle"), "steel": W.steel, "steel2": lambda: W.steel("axle"), "hold": lambda: W.hold("clevis", flat(Z, 0, -1)), "load": lambda: W.push("axle", {"d": 9, "mid": [20, 15, 28]}, 2000, (0, 0, -1)), "touch": lambda: W.join("Contact", "clevis", "axle"), "touch2": lambda: W.join("Contact", "clevis", "axle"), "mesh": lambda: W.mesh(4)}
    for x in order.split(): do[x]()
    if not solve: return said(W)
    L = W.solve(0); c = L.get("connections") or {}; print("     joints:", json.dumps(c)[:1500], flush=True); J = W.js("studio.act.reactions().filter((r) => r.joint).map((r) => Math.abs(r.force[2]))"); ok("two contacts carry it", len(J) == 2, J); [near("one side carries, N", x, 1000, 10) for x in J]   # two joints between the same two bodies: each force is summed from the stress at its face, off by several % on this mesh
    near("the base holds, N", W.js("studio.act.reactions().find((r) => !r.joint)?.total"), 2000, 2); W.end()


def cubes(C, pw):
    """Two 10 mm cubes with the mesh the page chooses: done in a few minutes, 10 MPa. The face of the added part gets its load from its own card, and the keyboard tells its faces apart."""
    W = Build(C, pw, "below", "above"); W.steel(); W.part("above"); W.steel("above"); W.join("Bonded", "below", "above"); W.hold("below", flat(Z, 0, -1)); W.p.mouse.move(5, 5); W.js("document.activeElement?.blur()"); seen = {}
    for _ in range(14): W.p.keyboard.press("."); time.sleep(0.1); f = W.js("studio.S.hoverFace"); f and seen.setdefault((f["body"], f["face"]), W.text("#under"))
    up = [t for (b, _), t in seen.items() if b == "above"]; ok("the keyboard gives each face of the added part its own words", len(up) == 6 and len(set(up)) == 6, seen); W.push("above", flat(Z, 20), 1000, None, here=True); print("     mesh:", W.setup()["mesh"], W.setup()["mating_parts"], flush=True)
    W.solve(); u = W.moved(); E = W.setup()["material"]["E_MPa"]; near("the top moves, mm", u, 10 * 20 / E, 6); W.end()


def gap(C, pw):
    """Two cubes with 0.5 mm of air between them: bonded is refused in words that say how far apart they are, and the distance to close is on the card."""
    W = Build(C, pw, "below", "apart"); W.steel(); W.part("apart"); W.steel("apart"); W.menu("Joint", "Bonded")
    for b, other, face in (("below", "apart", flat(Z, 10)), ("apart", "below", flat(Z, 10.5, -1))): e = W.p.locator(f"#tree [data-do='eye:{W.body(other)}']"); e.click(); W.click(b, face); e.click()
    W.btn("Apply")
    no = W.until("document.querySelector('#item .no') && document.querySelector('#item').innerText", 15); print("     ", str(no).replace("\n", " "), flush=True); ok("the card stays open and says how far apart they are", no and "0.5" in no, (no, W.bar())); ok("the distance to close can be typed there", W.p.locator("#c-tol_mm").is_visible(), W.text("#item"))
    W.p.locator("#c-tol_mm").fill("0.6"); W.p.keyboard.press("Tab"); W.apply(); ok("then the joint is kept", W.until("studio.S.b.setup?.connections?.length === 1", 15), (W.bar(), W.text("#item"))); W.p.keyboard.press("Escape"); W.hold("below", flat(Z, 0, -1)); W.push("apart", flat(Z, 20.5), 1000, (0, 0, -1)); W.mesh(3); W.solve(); W.end()


def stack(C, pw):
    """One STEP with three blocks on each other: the page says so, a check before the choice leads to it, and what holds each pair together is seen and chosen before they become three parts. What was set before stays where it was."""
    W = Build(C, pw, "stack"); both = lambda: W.p.locator("#bar").get_by_role("button", name="Make each a part").is_visible() and W.p.locator("#bar").get_by_role("button", name="Use only one").is_visible(); S3 = "This file has 3 solids. They touch, but nothing joins them yet."
    ok("the page says what the file is, with the two ways on", W.until("/3 solids/.test(document.querySelector('#bar').innerText)", 30) and S3 in W.bar() and both(), W.bar()); W.shot("stack-1-opened")
    W.steel(); W.hold("stack", flat(Z, 0, -1)); W.push("stack", flat(Z, 60), 500, (0, 0, -1)); before = W.setup(); faces = [before["bcs"][0]["region"]["faces"], before["loads"][0]["region"]["faces"]]; ok("the choice stays in reach in the list", S3 in W.text("#tree"), W.text("#tree")[:300])
    W.btn("Later", "#bar"); ok("it can wait", W.until("!/3 solids/.test(document.querySelector('#bar').innerText)", 5), W.bar()); W.btn("Check", "#top"); ok("Check before the choice leads to it", W.until("/Before a check, say what the 3 solids are/.test(document.querySelector('#bar').innerText)", 10) and both(), W.bar())
    ok("and nothing was solved", not W.js("studio.S.checking") and not (W.pd / "results.json").exists()); W.shot("stack-2-check")
    try: r = C.req("POST", f"/api/parts/{W.pid}/solve", {"mode": "full"})
    except urllib.error.HTTPError as e: r = (e.code, e.read().decode())
    ok("a check asked for outside the page gets the same answer", r[0] == 409 and "3 solids" in r[1], r)
    W.btn("Make each a part", "#bar"); W.until("document.querySelectorAll('#bar .joins select').length", 5); as_ = W.js("[...document.querySelectorAll('#bar .joins select')].map((s) => s.selectedOptions[0].text)"); ok("before anything changes the page says what holds each pair: no screw goes through, so they start joined", as_ == ["Joined firmly"] * 2 and "2 pairs joined firmly." in W.bar() and "Solid 1 and Solid 2" in W.text("#bar .joins") and not W.setup().get("part_solid"), (as_, W.bar())); W.shot("stack-3-joins")
    W.p.locator("#bar .joins select").nth(0).select_option("contact"); ok("the line counts with it", "1 pair joined firmly, 1 lies on each other." in W.bar(), W.bar()); W.btn("Make them parts", "#bar"); ok("three parts, one pair lying and one joined", W.until("studio.S.b.setup?.mating_parts?.length === 2 && studio.S.b.setup.connections.map((c) => c.type).sort().join() === 'bonded,contact' && studio.S.M.bodies.length === 3", 20), (W.bar(), W.setup())); s = W.setup(); ok("in one step", "3 parts now. 1 pair joined firmly, 1 lies on each other." in W.bar() and "Undo" in W.bar(), W.bar()); W.shot("stack-4-parts"); w = W.setup(); W.p.locator("#tree [data-do='splitSolids']").click(); W.shot("stack-5-change"); ok("in Setup the same line opens the pairs again", "1 pair joined firmly, 1 lies on each other." in W.text("#tree") and sorted(W.js("[...document.querySelectorAll('#bar .joins select')].map((s) => s.value)")) == ["bonded", "contact"], (W.text("#tree"), W.bar())); W.btn("Apply", "#bar"); W.quiet(); ok("and nothing changes when nothing was changed", W.setup() == w, (w, W.setup()))
    top = s["loads"][0]["region"]; ok("the support and the load are on the faces they were on", s["bcs"][0]["region"]["faces"] == faces[0] and top["faces"] == faces[1] and top["body"] == next(m["name"] for m in s["mating_parts"] if m["solid"] == 3), (faces, s["bcs"], s["loads"])); ok("each has the material", all(m["material"] == s["material"] for m in s["mating_parts"]), s["mating_parts"])
    ok("the page draws the load on that part", W.js(f"studio.S.M.bodies.find((b) => b.id === '{top['body']}').faceOf.includes({faces[1][0]})")); two = {"or": [{"faces": faces[1], "body": top["body"]}, {"faces": [1], "body": "PART"}], "body": "*"}; got = W.js(f"import('/studio/view/pick.js').then((m) => m.sidesOf({json.dumps(two)}))"); ok("a load over two solids is on both", got == [{"body": top["body"], "faces": faces[1]}, {"body": "part", "faces": [1]}], got); ok("the live look solves the parts", W.until("studio.S.hist.at(-1).result", 240) and (W.js("studio.S.hist.at(-1).result.sf") or 0) > 0, W.js("studio.S.hist.at(-1).result")); W.p.keyboard.press("Control+z"); ok("one Undo takes it back", W.until("!studio.S.b.setup.part_solid && studio.S.M.bodies.length === 1", 20) and W.setup()["bcs"] == before["bcs"] and "mating_parts" not in W.setup(), W.setup())
    ok("and nothing is said to be solving", W.until("!studio.S.waiting", 10) and "Solving" not in W.text("#readout"), W.text("#readout")); W.p.keyboard.press("Control+y"); ok("and Redo brings it", W.until("studio.S.b.setup.part_solid === 1 && studio.S.M.bodies.length === 3", 20), W.setup()); n = W.n("bcs"); W.hold("SOLID_2", flat(X, 20)); r = W.setup()["bcs"][n]["region"]; ok("a face of the second block is kept by its number", len(r.get("faces") or []) == 1 and r.get("body") == "SOLID_2", r)
    W.p.keyboard.press("Control+z"); W.until(f"studio.S.b.setup.bcs.length === {n}", 10); W.mesh(5); W.solve(0); ok("the base carries the whole load", abs(W.js("studio.act.reactions().find((r) => !r.joint)?.total") - 500) < 5, W.js("studio.act.reactions()")); ok("the checked picture keeps the face numbers", W.js(f"studio.S.sees === 'checked' && studio.S.M.bodies.find((b) => b.id === '{top['body']}').faceOf.includes({faces[1][0]})"), W.js("studio.S.M.bodies.map((b) => [b.id, [...new Set(b.faceOf)]])"))
    ok("and no step is said to have failed", "did not" not in W.text("#hist"), W.text("#hist")); W.end()


def screwed(C, pw):
    """Two plates with screws that run into the thread: the page leaves the screws out by itself and joins the plates, it can be changed before and after, and the check says what it does not tell."""
    W = Build(C, pw, "screwed"); bar = lambda n: W.p.locator("#bar").get_by_role("button", name=n)
    ok("the page says why, and has a way on", W.until("/as a screw does in its thread/.test(document.querySelector('#bar').innerText)", 60) and bar("Choose parts").is_visible() and not bar("Make each a part").count(), W.bar()); W.shot("screwed-1-opened")
    W.btn("Choose parts", "#bar"); ok("the screws start left out, as one row", "4 × Screw M6" in W.text("#tree") and "4 of 6 left out" in W.bar(), (W.bar(), W.text("#tree")[:400])); W.shot("screwed-2-choose"); W.p.locator("#tree [data-do^='dropSolids']").nth(2).click(); W.btn("Apply", "#bar"); ok("a pair that runs into each other cannot stay", "Leave one of them out" in W.bar(), W.bar())
    W.click("screwed", flat(Z, 26)); ok("a click on the model takes one", "1 of 6 left out" in W.bar(), W.bar()); W.p.locator("#tree [data-do^='dropSolids']").nth(2).click(); W.btn("Apply", "#bar"); W.until("document.querySelectorAll('#bar .joins select').length", 5); as_ = W.js("[...document.querySelectorAll('#bar .joins select')].map((s) => s.selectedOptions[0].text)"); ok("the plates they held start joined firmly", as_ == ["Joined firmly"] and "2 parts" in W.bar(), (as_, W.bar())); W.shot("screwed-3-joins")
    W.btn("Make them parts", "#bar"); ok("two parts, one joint", W.until("studio.S.b.setup?.mating_parts?.length === 1 && studio.S.M.bodies.length === 2", 20) and [c["type"] for c in W.setup()["connections"]] == ["bonded"], (W.bar(), W.setup())); ok("Setup says what is left out", "Left out: 4 × Screw M6. The parts they held are joined firmly." in W.text("#tree"), W.text("#tree")); W.shot("screwed-4-parts")
    W.steel(); W.p.locator("#tree [data-do^='setBody:']").nth(1).click() if W.js("!studio.S.b.setup.mating_parts[0].material?.yield_MPa") else None; up = W.setup()["mating_parts"][0]["name"]; W.steel(up) if W.js("!studio.S.b.setup.mating_parts[0].material?.yield_MPa") else None; W.hold("screwed", flat(X, 0, -1)); W.push(up, flat(Z, 20), 500, (0, 0, -1)); W.solve(0); ok("the verdict says what a firm joint does not tell", "cannot slide or open here" in W.text("#readout"), W.text("#readout")); W.btn("Results", "#top"); W.shot("screwed-5-result")
    W.btn("Setup", "#top"); before = W.setup(); W.p.locator("#tree [data-do='chooseSolids']").click(); ok("it can be chosen again", "4 of 6 left out" in W.bar(), W.bar()); W.shot("screwed-6-again"); W.btn("Apply", "#bar"); W.until("studio.S.joins", 5); W.btn("Apply", "#bar"); time.sleep(1); W.quiet(); s = W.setup(); ok("and with the same answer the setup is the same", {k: s.get(k) for k in ("bcs", "loads", "mating_parts", "connections", "regions")} == {k: before.get(k) for k in ("bcs", "loads", "mating_parts", "connections", "regions")}, (before, s)); W.end()


def one(C, pw):
    """The same file, and only the middle block is used: picked in the list, and the top one picked in the view."""
    W = Build(C, pw, "stack"); W.until("/3 solids/.test(document.querySelector('#bar').innerText)", 30); W.btn("Use only one", "#bar"); W.p.locator("#tree [data-do='pickSolid:2']").click(); ok("the list says which one", "Solid 2, 40 × 40 × 20 mm" in W.bar(), W.bar()); W.shot("one-1-list"); W.btn("Apply", "#bar")
    ok("only that one is left", W.until("studio.S.b.setup?.part_solid === 2 && studio.S.M.bodies.length === 1 && new Set(studio.S.M.bodies[0].faceOf).size === 6", 20) and "Only solid 2 is used now" in W.bar(), (W.bar(), W.setup())); W.shot("one-2-used"); W.btn("Undo", "#bar"); W.until("!studio.S.b.setup?.part_solid && new Set(studio.S.M.bodies[0].faceOf).size === 18", 20)
    W.btn("Use only one", "#bar"); W.click("stack", flat(Z, 60)); ok("a click in the view picks the whole solid", "Solid 3, 20 × 20 × 20 mm" in W.bar(), W.bar()); W.btn("Apply", "#bar"); ok("and it is used", W.until("studio.S.b.setup?.part_solid === 3", 20), W.bar()); W.steel()
    # the save of the material takes 2 s: a support chosen meanwhile, and the face clicked for it, are not lost
    W.js("(() => { const f = window.fetch; window.fetch = async (u, o) => { const r = await f(u, o); if (o?.method === 'POST' && /\\/setup$/.test(u)) { window.fetch = f; await new Promise((k) => setTimeout(k, 2000)); } return r; }; })()"); W.p.locator("#tree [data-do='select:material']").click(); W.btn("Change material", "#item"); W.p.locator("#item [data-do^='setMat:']").nth(3).click(); ok("the save still runs", W.until("studio.S.saving", 5)); W.hold("stack", flat(Z, 40, -1)); W.push("stack", flat(Z, 60), 500, (0, 0, -1)); W.mesh(5); W.solve(0)
    ok("its support holds the load", abs(W.js("studio.act.reactions().find((r) => !r.joint)?.total") - 500) < 5, W.js("studio.act.reactions()")); W.end()


def thin(C, pw):
    """A thin plate with a block on it in one file, and only the plate is used, calculated as a sheet: 100 x 20 x 2 mm with 5 N on its end moves F L^3 / 3 E I."""
    W = Build(C, pw, "plate"); W.until("/2 solids/.test(document.querySelector('#bar').innerText)", 30); says = lambda rx, t=60: W.until(f"/{rx}/.test(document.querySelector('#item')?.innerText)", t)
    def card(): W.js("studio.S.advanced") or W.btn("More", "#tree"); W.js("studio.S.sel") == "shell" or W.p.locator('#tree [data-do="select:shell"]').click()
    W.steel(); card(); ok("with both solids the card says what to do first", says("Use only one") and "Set it up" not in W.text("#item"), W.text("#item")); W.shot("thin-1-both"); W.p.keyboard.press("Escape")
    W.btn("Use only one", "#bar"); W.p.locator("#tree [data-do='pickSolid:2']").click(); W.btn("Apply", "#bar"); ok("only the plate is left", W.until("studio.S.b.setup?.part_solid === 2 && studio.S.M.bodies.length === 1", 20), W.bar()); W.hold("plate", flat(X, 0, -1)); W.push("plate", flat(X, 100), 5, (0, 0, -1)); W.mesh(5)
    card(); ok("now it is measured", says("This part is 2(\\.0+)? mm thick"), W.text("#item")); W.btn("Set it up", "#item"); ok("the card is filled in", says("Measured between the two sides", 5), W.text("#item")); W.shot("thin-2-card"); W.apply(); ok("the sheet is kept", W.until("studio.S.b.setup?.shell?.thickness_mm === 2", 15), (W.setup(), W.text("#item"))); W.p.keyboard.press("Escape")
    W.solve(0); W.shot("thin-3-solved"); near("the end moves, mm", W.moved(), 5 * 100**3 / (3 * W.setup()["material"]["E_MPa"] * 20 * 2**3 / 12), 4); W.end()


def several(C, pw):
    """One support and one force over two parts that nothing joins: every click counts, the force keeps its total, and it does not tie the parts together (each bends as its own cantilever)."""
    W = Build(C, pw, "left", "right"); W.steel(); W.part("right"); W.steel("right"); W.menu("Support", "Fixed"); W.click("left", flat(X, 0, -1)); W.click("right", flat(X, 100)); ok("both parts are said", "2 faces of 2 parts" in W.bar(), W.bar()); W.shot("several-1-held"); W.btn("Apply")
    ok("one support on both", W.until("studio.S.b.setup?.bcs?.length === 1 && studio.S.b.setup.bcs[0].region.or?.length === 2", 10), (W.setup().get("bcs"), W.bar(), W.text("#item"))); W.p.keyboard.press("Escape"); W.menu("Load", "Force"); W.click("left", flat(Z, 10)); W.click("right", flat(Z, 10)); W.p.locator("#c-vector").fill("1000"); W.shot("several-2-loaded"); W.btn("Apply")
    ok("one force on both, all of it down", W.until("studio.S.b.setup?.loads?.length === 1 && studio.S.b.setup.loads[0].region.or?.length === 2", 10) and W.setup()["loads"][0]["vector"] == [0, 0, -1000], (W.setup().get("loads"), W.bar(), W.text("#item"))); W.p.keyboard.press("Escape"); W.mesh(4); W.solve(0); W.shot("several-3-solved")
    near("the wall holds, N", W.js("studio.act.reactions().find((r) => !r.joint)?.total"), 1000, 2); E = W.setup()["material"]["E_MPa"]; near("each end sinks as its own arm, mm", W.moved(), 500 * 50**3 / (8 * E * 20 * 10**3 / 12) + 500 * 50 / (2 * 5 / 6 * E / 2.58 * 200), 6); W.end()


def solids(C, pw):
    """The same with the solids of one STEP file, whose faces have numbers: a second click on a face takes only that one out, and a hinge says that it left the first part."""
    W = Build(C, pw, "stack"); W.until("/3 solids/.test(document.querySelector('#bar').innerText)", 30); W.btn("Make each a part", "#bar"); W.until("document.querySelectorAll('#bar .joins select').length", 5); W.btn("Make them parts", "#bar"); W.until("studio.S.b.setup?.mating_parts?.length === 2 && studio.S.M.bodies.length === 3", 20)
    R = lambda: W.js("(studio.S.draft || studio.S.b.setup).bcs[0].region"); W.menu("Support", "Fixed"); W.click("stack", flat(Z, 0, -1)); one_ = R(); W.click("SOLID_2", flat(X, 20)); W.click("SOLID_3", flat(X, 10)); r = R(); ok("three parts in one row", [x["body"] for x in r.get("or", [])] == ["PART", "SOLID_2", "SOLID_3"], r)
    W.click("SOLID_2", flat(X, 20)); ok("only that face goes", [x["body"] for x in R().get("or", [])] == ["PART", "SOLID_3"], R()); W.click("SOLID_3", flat(X, 10)); ok("and the first is as it was", R() == one_, (R(), one_)); W.btn("Apply"); W.until("!studio.S.draft", 10); W.p.keyboard.press("Escape")
    W.menu("Support", "Held from a point"); W.click("stack", flat(X, 30)); W.click("SOLID_2", flat(X, 20)); ok("what holds one part only says what happened", "sits on one part at a time" in W.bar() and "add another one" in W.bar(), W.bar()); W.btn("Cancel", "#item"); W.until("!studio.S.draft", 5)
    # a card that is still open on the second part: a click on another part does not throw it away
    W.menu("Support", "Fixed"); W.click("SOLID_2", flat(X, 20)); W.p.locator("#tools").get_by_role("button", name="Load").click()
    W.p.locator("#pop").get_by_text("Force from a point", exact=True).first.click(); time.sleep(0.3); W.p.locator("#tree [data-do='setBody:SOLID_3']").first.click(); time.sleep(0.5); ok("the open card stays when another part is clicked", W.js("studio.S.live?.kind === 'remote_force' && studio.S.sel === studio.S.live.id") and "Force from a point" in W.text("#item"), W.text("#item"))
    ok("while a card waits for faces no part is drawn faint, so a click takes what the eye sees in front", W.js("!!studio.S.picking?.live && !!studio.S.body && [...studio.viewer.slots[0].values()].every((o) => !o.b.ghost)"), W.js("[studio.S.body, !!studio.S.picking?.live, [...studio.viewer.slots[0].values()].map((o) => !!o.b.ghost)]"))
    # where the point is: asked on the card, missing until it is answered
    W.click("SOLID_3", flat(X, 10)); at = lambda: W.js("studio.S.draft.loads[0].at ?? null"); ok("the card asks for the point, and the cursor is there", W.until("document.activeElement?.id === 'c-at-0' && document.activeElement.value === ''", 5) and W.p.locator("#c-at-2").is_visible(), W.text("#item")); ok("the page says that it is missing", "Force from a point" in W.text("#readout") and "Nothing is missing" not in W.text("body"), W.text("#readout")); W.shot("solids-2-point")
    W.p.locator("#c-vector").fill("500"); W.p.keyboard.press("Tab"); W.btn("Apply", "#item"); ok("Apply asks for it", W.until("/Type where the point is/.test(document.querySelector('#item').innerText)", 5) and W.js("!!studio.S.draft"), W.text("#item"))
    W.btn("Use the middle of the faces", "#item"); ok("one click says it is the middle", W.until("!/say where the point is/.test(document.querySelector('#readout').innerText)", 5) and at() is None, (W.text("#readout"), at())); W.p.locator("#item [data-do^='ownPoint:']").click(); W.until("!!document.querySelector('#c-at-0')", 5)
    for i, v in enumerate(("0", "0", "90")): W.p.locator(f"#c-at-{i}").fill(v); W.p.keyboard.press("Tab")
    ok("both cards are saved with one Apply", W.apply() and W.setup()["loads"][0]["at"] == [0, 0, 90] and W.n("bcs") == 2, (W.text("#item"), W.setup().get("loads"), W.setup()["bcs"]))
    W.p.keyboard.press("Escape"); W.menu("Load", "Force from a point"); W.click("SOLID_3", flat(X, 10)); W.until("document.activeElement?.id === 'c-at-0'", 5)
    for v in ("160", "20", "3"): W.p.keyboard.type(v); W.p.keyboard.press("Tab"); time.sleep(0.2)
    ok("typed one after the other with Tab, each number is what was typed", W.js("studio.S.draft.loads[1].at") == [160, 20, 3], W.js("studio.S.draft.loads[1]")); W.btn("Cancel", "#item")
    raw = ['loads[1]: face 2 is not on PART (solid 2); it is on BASE: add "body": "BASE"', 'steps[0] loads[2]: curve must be [[t, factor], ...]', 'preload.loads[0]: unknown key "foo"', 'bc Fixed: needs dofs', 'bc dofs [7] not in 1..3 (add a coupling for rotations)', 'supports[1]: xyz', 'body X: no "material" given']
    got = W.p.evaluate("(L) => import('/studio/words.js').then((m) => L.map((t) => [m.sayWrong(t), m.coded(m.sayWrong(t))]))", raw); ok("what the engine says by its place in the file reaches the page as a sentence", not any(c or re.search(r"\bbcs?\b|region", t) for t, c in got), got); W.end()


def offers(C, pw):
    """The face the page offers for a support or a load knows the solids: the underside of the base and not a side of the post, and the far end of the other plate and not the inner end of the held one."""
    offer = "document.querySelector('#bar [data-do^=pickAcross]')"
    def begin(name):
        W = Build(C, pw, name); W.until("/2 solids/.test(document.querySelector('#bar').innerText)", 30); W.btn("Make each a part", "#bar"); W.until("document.querySelectorAll('#bar .joins select').length", 5); W.btn("Make them parts", "#bar"); W.until("studio.S.b.setup?.mating_parts?.length === 1 && studio.S.M.bodies.length === 2", 20); W.steel(); return W, W.js("studio.S.b.setup.mating_parts[0].name")
    def take(W, words, body, face, shot):
        W.until(offer, 5); t = W.js(f"{offer}?.textContent"); W.shot(shot); ok(f"offered: {words}", t == words, (t, W.bar())); W.p.locator("#bar [data-do^=pickAcross]").first.click(); W.until("studio.S.picking?.faces.length === 1", 5); r = W.js("(() => { const p = studio.S.picking; return p && [p.body, ...p.faces]; })()")
        ok("and one click takes that face", r == [body, W.p.evaluate(FACE, [body, face])], r)
    W, base = begin("post"); under = flat(Z, 0, -1); W.menu("Support", "Fixed"); take(W, "Underside of Base", base, under, "offers-1-none"); W.p.keyboard.press("Escape"); W.p.keyboard.press("Escape"); W.until("!studio.S.draft && !studio.S.picking", 5)
    W.p.locator(f"#tree [data-do='setBody:{base}']").click(); W.menu("Support", "Fixed"); take(W, "Underside of Base", base, under, "offers-2-base"); W.btn("Apply"); ok("the base is held after 5 clicks: Base, Support, Fixed, the offer, Apply", W.until("studio.S.b.setup?.bcs?.length === 1 && !studio.S.draft", 10), W.bar()); W.p.keyboard.press("Escape")
    if W.js("!!studio.S.body"): W.p.locator(f"#tree [data-do='setBody:{base}']").click()
    W.menu("Load", "Force"); take(W, "Top of Post, opposite", "part", flat(Z, 70), "offers-3-force"); W.end()
    W, up = begin("sheets"); W.hold("sheets", flat(X, 0, -1)); W.menu("Load", "Force"); W.until(offer, 5); n = W.p.evaluate(FACE, [up, flat(X, 160)]); take(W, f"Face {n} of Upper plate, opposite", up, flat(X, 160), "offers-4-plates"); W.end()


def names(C, pw):
    """The first solid of a file has its own name in the list, on its card, in the result and in the report, and its card is as the one of the other solid: there its material is chosen."""
    W = Build(C, pw, "post"); W.until("/2 solids/.test(document.querySelector('#bar').innerText)", 30); W.btn("Make each a part", "#bar"); W.until("document.querySelectorAll('#bar .joins select').length", 5); W.btn("Make them parts", "#bar"); W.until("studio.S.b.setup?.mating_parts?.length === 1 && studio.S.M.bodies.length === 2", 20); base = W.js("studio.S.b.setup.mating_parts[0].name")
    ok("the list has both names", W.p.locator("#tree [data-do^='setBody:']").nth(0).inner_text().startswith("Post") and "Base" in W.text("#tree"), W.text("#tree"))
    W.p.locator("#tree [data-do='setBody:part']").click(); ok("a click on the first one opens its card", W.until("/^Post/.test(document.querySelector('#item')?.innerText.trim())", 5) and W.p.locator("#item select").count() == 1, W.text("#item")); key = W.js("[...document.querySelector('#item select').options].find((o) => /steel/i.test(o.text))?.value"); W.p.select_option("#item select", key)
    ok("the material chosen there is the one of the part", W.until("studio.S.b.setup?.material?.yield_MPa > 0 && !studio.S.saving", 15), (W.setup().get("material"), W.text("#item"))); W.shot("names-1-card")
    other = W.js("[...document.querySelector('#item select').options].find((o) => /6061/.test(o.text))?.value"); W.p.select_option("#item select", other); ok("another material for one of two parts: it says which one got it, and that the other keeps its own", W.until("/Post is now [^]*Base keeps its own material/.test(document.querySelector('#bar').innerText)", 15), W.bar()); W.shot("names-1b-material")
    W.p.get_by_role("button", name="Use it for all parts").click(); ok("one click gives it to all", W.until("!studio.S.saving && !studio.S.draft && studio.S.b.setup.mating_parts[0].material?.name === studio.S.b.setup.material.name", 15), W.setup()); W.p.locator("#tree [data-do='setBody:part']").click()
    W.hold(base, flat(Z, 0, -1)); W.push("post", flat(Z, 70), 500, (0, 0, -1)); W.solve(0); W.btn("Results", "#top"); W.shot("names-2-results"); r = json.loads((W.pd / "results.json").read_text("utf-8")); ok("the result calls it by its name", r["parts"]["PART"].get("title") == "Post", r["parts"]["PART"].get("title")); ok("and so does the page", "Post" in W.text("#tree"), W.text("#tree"))
    o = subprocess.run([PY, "-c", "import sys, json, report; print(json.dumps([x[0] for x in report.bodies(report.Ctx(sys.argv[1], 'mm'))['rows']]))", str(W.pd)], cwd=HERE, env=C.env, capture_output=True, text=True, timeout=120); ok("and the report", o.stdout.strip().endswith('["Post", "Base"]'), (o.stdout[-300:], o.stderr[-600:])); W.end()


def patch(C, pw):
    """A circle on a face of a second part: chosen on the load's card, moved by a click on that part, drawn there, and the support takes the load. A part from a file of its own says why it has none."""
    W = Build(C, pw, "stack", "right"); W.until("/3 solids/.test(document.querySelector('#bar').innerText)", 30); W.btn("Make each a part", "#bar"); W.until("document.querySelectorAll('#bar .joins select').length", 5); W.btn("Make them parts", "#bar"); W.until("studio.S.b.setup?.mating_parts?.length === 2 && studio.S.M.bodies.length === 3", 20)
    W.steel(); W.mesh(4); W.hold("stack", flat(Z, 0, -1)); W.push("SOLID_3", flat(Z, 60), 500, (0, 0, -1)); R = lambda i=0: W.js(f"(studio.S.draft || studio.S.b.setup).loads[{i}].region"); f = R()["faces"][0]
    W.p.locator("#tree [data-do='select:load/0']").click(); W.p.select_option("#c-area", "circle"); r = R(); ok("the circle is on the second part", r.get("body") == "SOLID_3" and r["and"][0] == {"faces": [f]} and "cylinder" in r["and"][1], r); ok("the card offers its middle and its width", W.until("document.querySelector('#c-areaSize-0') && document.querySelector('#c-areaAt-1')", 5), W.text("#item"))
    W.p.locator("#c-areaSize-0").fill("13"); W.p.keyboard.press("Tab"); W.click("SOLID_3", flat(Z, 60)); r = R(); ok("a click on that part moves the middle", r["body"] == "SOLID_3" and r["and"][1]["cylinder"]["radius"] == 6.5 and r["and"][1]["cylinder"]["center"][2] == 60, (r, W.bar())); W.p.locator("#c-areaAt-0").fill("1"); W.p.keyboard.press("Tab"); W.p.locator("#c-areaAt-1").fill("0"); W.p.keyboard.press("Tab")
    W.js("studio.viewer.frame([0.5, -0.6, 0.8])"); W.shot("patch-1-circle"); W.btn("Apply"); W.until("!studio.S.draft", 10); r = R(); ok("it is kept", r["and"][1]["cylinder"]["center"] == [1, 0, 60] and r["body"] == "SOLID_3", (r, W.bar(), W.text("#item"))); ok("History says it as one move", f"face {f} → circle 13 mm on face {f}" in W.text("#hist") and "entries" not in W.text("#hist"), W.text("#hist")); W.p.keyboard.press("Escape")
    W.solve(0); near("the support takes it, N", W.js("studio.act.reactions().find((r) => !r.joint)?.total"), 500, 0.5); W.shot("patch-2-solved")
    W.btn("Setup", "#top"); W.p.locator("#tree [data-do='select:load/0']").click(); W.p.select_option("#c-area", "face"); ok("back to the whole face of that part", R() == {"faces": [f], "body": "SOLID_3"}, R()); W.p.keyboard.press("Escape"); W.p.keyboard.press("Escape")
    W.part("right"); W.menu("Load", "Force"); W.click("right", flat(Z, 10)); ok("a part from another file says why it has no circle", "needs a part from the same CAD file" in W.text("#item") and not W.p.locator("#c-area").count(), W.text("#item")); W.shot("patch-3-other"); W.end()


def tube(C, pw):
    """A circle on the round outside of a thin tube: on the side that was clicked, seen there and not on the far side, refused where it reaches round to the side."""
    W = Build(C, pw, "tube"); W.steel(); W.mesh(3); W.hold("tube", flat(X, -40, -1)); W.push("tube", {"d": 30, "mid": [0, 0, 0]}, 500, (0, 0, -1)); R = lambda: W.js("(studio.S.draft || studio.S.b.setup).loads[0].region")
    W.p.locator("#tree [data-do='select:load/0']").click(); W.p.select_option("#c-area", "circle"); r = R(); ok("a round face takes a circle, with its range", len(r.get("and", [])) == 3 and "cylinder" in r["and"][1] and len(r["and"][2]["box"]) == 1, r); ok("the card has its width and says why there is no box", W.until("document.querySelector('#c-areaSize-0') && /A box needs a flat face/.test(document.querySelector('#item').innerText)", 5), W.text("#item"))
    at = W.p.evaluate("""() => { const v = studio.viewer, r = document.querySelector('#gl').getBoundingClientRect(); v.frame([0, -0.3, 1]); let best = null, d = 1.5; for (let y = r.top + 40; y < r.bottom - 20; y += 4) for (let x = r.left + 6; x < r.right - 6; x += 4) { const p = v.pick({ clientX: x, clientY: y }); if (!p?.at || document.elementFromPoint(x, y)?.id !== 'gl') continue; const e = Math.hypot(p.at[0] - 10, p.at[1], p.at[2] - 15); if (e < d) { d = e; best = [x, y]; } } return best; }"""); ok("the top is under the mouse", at, W.bar()); W.p.mouse.click(*at); time.sleep(0.4)
    W.p.locator("#c-areaSize-0").fill("16"); W.p.keyboard.press("Tab")
    for k, v in (("At-0", "10"), ("At-1", "0")): W.p.locator(f"#c-area{k}").fill(v); W.p.keyboard.press("Tab")
    r = R(); c = r["and"][1]["cylinder"]; b = r["and"][2]["box"].get("z", [9, 9]); ok("the click chose the top: seen along z, down to the axis of the tube", c["axis"] == "z" and c["radius"] == 8 and abs(c["center"][2] - 15) < 0.1 and abs(b[0]) < 0.1 and b[1] > 15, r); W.shot("tube-1-top"); W.js("studio.viewer.frame([0.2, -0.3, -1])"); W.shot("tube-2-below")
    W.p.locator("#c-areaSize-0").fill("29.8"); W.p.keyboard.press("Tab"); W.btn("Apply"); ok("too wide: refused in words", W.until("/steep side of Face/.test(document.querySelector('#item').innerText)", 5), (W.bar(), W.text("#item"))); time.sleep(0.5); ok("and the reason is seen above the buttons", W.js("(() => { const r = document.querySelector('#item .no[role=alert]').getBoundingClientRect(), f = document.querySelector('#item .card > footer').getBoundingClientRect(); return r.bottom <= f.top && r.top > 0; })()")); W.shot("tube-3-wide"); W.p.locator("#c-areaSize-0").fill("16"); W.p.keyboard.press("Tab"); W.btn("Apply"); ok("kept", W.until("!studio.S.draft", 10) and R()["and"][1]["cylinder"]["radius"] == 8, (W.bar(), W.text("#item"))); W.p.keyboard.press("Escape")
    W.solve(0); near("the support takes it, N", W.js("studio.act.reactions().find((r) => !r.joint)?.total"), 500, 0.5); W.js("studio.viewer.frame([0.4, -0.5, 1])"); W.shot("tube-4-solved"); W.end()


def nut(C, pw):
    """A bolt through two plates takes four clicks: Connection, Bolt, the face under its head, Apply. Its nut is found at the other end of the clicked hole, its size from the hole, and a click changes it. A hole that ends inside its part gets no nut."""
    W = Build(C, pw, "low", "top"); W.part("top"); W.p.evaluate("addEventListener('pointerdown', () => { window.clicks = (window.clicks || 0) + 1; }, true)"); con = lambda: W.js("(studio.S.draft || studio.S.b.setup).connections.at(-1)"); low = W.p.evaluate(FACE, ["part", flat(Z, 0, -1)])
    def over(b, face, x):   # the mouse over that face, beside the hole at x
        W.p.evaluate("([a, z]) => studio.viewer.frame([a, -0.3, z])", [0.2, 1 if face["dir"][2] > 0 else -1]); at = W.p.evaluate("""([body, f, x]) => { const v = studio.viewer, r = document.querySelector('#gl').getBoundingClientRect(); for (let y = r.top + 40; y < r.bottom - 20; y += 3) for (let u = r.left + 6; u < r.right - 6; u += 3) { const p = v.pick({ clientX: u, clientY: y }); if (p?.body === body && p.face === f && p.at && Math.hypot(p.at[0] - x, p.at[1] - 15) < 8 && document.elementFromPoint(u, y)?.id === 'gl') return [u, y]; } return null; }""", [W.body(b), W.p.evaluate(FACE, [W.body(b), face]), x])
        if ok(f"beside the hole at {x} on {b}", at, W.bar()): W.p.mouse.click(*at); time.sleep(0.3)
    say = W.js("import('/studio/store.js').then((m) => ['preload', 'static', 'Load case 2', 'crash'].map(m.inCase))"); ok("the solver's own steps have the names of the report", say == ["the step “Bolts tightened”", "load case 1", "load case 2", "load case crash"], say)
    W.js("window.clicks = 0"); W.menu("Joint", "Bolt"); t = W.text("#item"); r = W.text("#readout"); ok("the page says which faces the bolt still needs, and Check is not the next step", "click the faces under the bolt head" in r and "Nothing is missing" not in r and W.js("!document.querySelector('[data-do=check].go')"), r); ok("a new bolt asks for a nut, not for a thread", re.search(r"^Nut$", t, re.M) and not re.search(r"^Thread$", t, re.M), t); over("top", flat(Z, 20), 20); c = con(); ok("the nut is found at the far end of the hole", low in ((c.get("thread") or {}).get("faces") or []), (c, W.bar())); ok("and said, on the bar and on the card", f"Nut on Face {low}" in W.bar() and "other side" in W.bar() and "Nut" in W.text("#item"), (W.bar(), W.text("#item"))); W.shot("nut-1-found")
    ok("the size is that of the hole", (c["d_mm"], c["preload_N"]) == (8, W.js("import('/fea-model.js').then((m) => m.boltPreloadFor('M8'))")), c); ok("class 8.8 carries the force the card starts with", "M8 needs class 8.8 or higher" in W.text("#item"), W.text("#item")); W.btn("Apply", "#item"); ok("the bolt is kept", W.until("!studio.S.draft && studio.S.b.setup?.connections?.length === 1", 10), (W.bar(), W.text("#item"))); n = W.js("window.clicks"); ok(f"clicks from the open assembly to the bolt: {n}", n == 4, n); W.p.keyboard.press("Escape")
    W.menu("Joint", "Bolt"); over("top", flat(Z, 20), 60); c = con(); ok("a hole that ends inside has no nut, the bolt has the size of its hole", not c.get("thread") and c["d_mm"] == 6 and "Pick faces" in W.text("#item"), (c, W.text("#item"))); W.p.keyboard.press("Escape"); W.p.keyboard.press("Escape"); W.until("!studio.S.draft", 5)
    W.menu("Joint", "Bolt"); over("low", flat(Z, 0, -1), 20); c = con(); ok("from below: the nut is on the upper plate", "top" in json.dumps(c.get("thread")) and "other side" in W.bar(), (c, W.bar())); W.click("top", {"d": 9, "mid": [20, 15, 16]}); d = con(); ok("a click takes the wall of the hole in its place", d["head"] == c["head"] and d["thread"] != c["thread"] and "cylinder" in json.dumps(d["thread"]) and "plane" not in json.dumps(d["thread"]), (d, W.bar())); W.shot("nut-2-changed")
    c = con(); W.p.keyboard.press("Escape"); W.p.keyboard.press("Escape"); W.until("!studio.S.draft", 5); W.p.keyboard.press("Escape"); W.menu("Joint", "Bolt"); W.click("top", {"d": 9, "mid": [20, 15, 16]}); e = con(); ok("a click into the hole means the face around it: head, nut and size are there", "plane" in json.dumps(e["head"]) and low in ((e.get("thread") or {}).get("faces") or []) and e["d_mm"] == 8, (e, W.bar())); W.shot("nut-hole")
    W.p.locator("#c-threaded").check(); ok("with a thread in the hole the row says Thread", W.until(r"/^Thread$/m.test(document.querySelector('#item').innerText) && !/^Nut$/m.test(document.querySelector('#item').innerText)", 5), W.text("#item")); W.shot("thread"); W.p.locator("#c-threaded").uncheck(); W.until(r"/^Nut$/m.test(document.querySelector('#item').innerText)", 5)
    for F, cls, say in ((20000, "mut", "M8 needs class 10.9 or higher"), (30000, "no", "Too much force: M8 of class 12.9")):   # proof strength of ISO 898-1 on the stress area of 36.6 mm2, 75 %: 830 MPa carries 22,789 N, 650 MPa 17,847 N and the 970 MPa of class 12.9 26,633 N
        W.p.locator("#c-preload_N").fill(str(F)); W.p.keyboard.press("Tab"); ok(f"M8 at {F} N: {say}", W.until(f"[...document.querySelectorAll('#item p.{cls}')].some((p) => p.innerText.startsWith('{say}'))", 5), W.text("#item")); W.shot(f"class-{F}")
    W.end()


ORDERS = {plates: ("part steel steel2 join hold load mesh", "part load hold join steel2 steel mesh", "steel hold mesh part here steel2 join"),
          chain: ("part2 part3 steel steel2 steel3 join join2 hold load mesh", "hold part3 load part2 join join2 steel3 steel2 steel mesh", "part2 join steel hold steel2 part3 steel3 load join2 mesh"),
          lap: ("part steel steel2 touch bolt hold load mesh", "part bolt load hold touch steel2 steel mesh", "steel hold mesh part load steel2 touch bolt"),
          clevis: ("part steel steel2 touch touch2 hold load mesh", "part load hold touch steel touch2 steel2 mesh", "hold steel part steel2 touch load mesh touch2")}
def many(C, pw):
    """22 parts, most of them there two or four times: equal ones are one row, so a material, the eye and what holds them take one click for all, and every single one is still there."""
    W = Build(C, pw, "stand"); W.until("/22 solids/.test(document.querySelector('#bar').innerText)", 90); W.btn("Make each a part", "#bar"); W.until("document.querySelectorAll('#bar .joins select').length", 20); P = W.p; sel = "document.querySelectorAll('#bar .joins select').length"; pairs = lambda: W.js(sel); rows = lambda: W.text("#tree"); group = lambda name: P.locator("#tree .row.all .rb").filter(has_text=name)
    ok("equal pairs are one line", pairs() == 13 and "4 × Base plate and Foot" in W.text("#bar .joins"), (pairs(), W.text("#bar .joins"))); W.shot("many-1-pairs"); W.btn("Each pair on its own", "#bar"); ok("each pair can be said on its own", W.until(f"{sel} === 34", 5), pairs()); W.btn("Equal pairs together", "#bar"); W.until(f"{sel} === 13", 5)
    P.locator("#bar .joins label").filter(has_text="Base plate and Foot").locator("select").select_option("contact"); ok("one choice counts for all four", W.until("/25 pairs joined firmly, 8 lie on each other/.test(document.querySelector('#bar').innerText)", 5), W.bar()); P.locator("#bar .joins label").filter(has_text="Base plate and Foot").locator("select").select_option("bonded")
    W.btn("Make them parts", "#bar"); ok("22 parts", W.until("studio.S.b.setup?.mating_parts?.length === 21 && studio.S.M.bodies.length === 22", 90), W.bar()); W.steel(); time.sleep(0.5); n = P.locator("#tree .row").count(); ok("the list is short: 10 rows of parts, 12 of joints", n == 10 + 12 + 3 and "4 × Screw M6x20" in rows() and "4 × Base plate on Foot" in rows(), (n, rows())); W.shot("many-2-rows")
    ok("Material, Supports and Loads are seen without a scroll", W.js("(() => { const l = document.querySelector('#list'); l.scrollTop = 0; const b = l.getBoundingClientRect(), H = [...document.querySelectorAll('#tree h2')].filter((h) => /^(Supports|Loads)$/i.test(h.innerText.trim())); return H.length === 2 && H.every((h) => h.getBoundingClientRect().bottom < b.bottom); })()"), W.js("[...document.querySelectorAll('#tree h2')].map((h) => [h.innerText, Math.round(h.getBoundingClientRect().bottom)])"))   # the parts say their material, so it has no row of its own
    key = W.js("studio.S.materials.find((m) => /304/.test(m.name))?.key"); group("4 × Screw M6x20").click(); P.select_option("#c-all", key); ok("four screws get a material in one step", W.until("studio.S.b.setup.mating_parts.filter((m) => /304/.test(m.material?.name)).map((m) => m.name.replace(/_\\d$/, '')).join() === 'SCREW_M6X20,SCREW_M6X20,SCREW_M6X20,SCREW_M6X20'", 10), (W.bar(), W.setup()["mating_parts"])); W.quiet(); W.shot("many-3-material")
    ok("the open group shows each one", all(f"Screw M6x20 {i}" in rows() for i in (1, 2, 3, 4)), rows()); P.locator("#tree .rb").filter(has_text="Screw M6x20 3").first.click(); W.until("document.querySelector('#c-preset')", 5); ok("one of them still has a card of its own", W.js("document.querySelector('#c-preset')?.value") == key and "Screw M6x20 3" in W.text("#item"), W.text("#item")); P.keyboard.press("Escape")
    e = P.locator("#tree .row.all").filter(has_text="Foot").first.locator("[data-do^='eye:']"); e.click(); ok("one click hides the four feet", W.js("Object.entries(studio.S.hidden).filter(([, v]) => v).map(([k]) => k.replace(/_\\d$/, '')).join()") == "FOOT,FOOT,FOOT,FOOT", W.js("studio.S.hidden")); W.shot("many-4-hidden"); e.click(); ok("and one shows them", W.js("Object.values(studio.S.hidden).every((v) => !v)"))
    group("Base plate on Foot").click(); time.sleep(0.5); ok("an open group of joints has each one", all(f"Base plate on Foot {i}" in rows() for i in (1, 2, 3, 4)), rows()); W.shot("many-5-joints"); P.keyboard.press("Escape")
    P.locator("#tree .rb").filter(has_text="Top plate").first.click(); W.until("/Joined by/i.test(document.querySelector('#item').innerText)", 5); ok("a part's card calls its joints as the list does", "Upright 1 on Top plate" in W.text("#item") and "UPRIGHT_1" not in W.text("#item"), W.text("#item"))
    t = P.evaluate("async () => (await import('/studio/units.js')).inUnits(\"The two faces of 'UPRIGHT_1_SCREW_M6X16_1' touch on 78 % of their area only. The safety factor of UPRIGHT_1 is 3.92\")"); ok("so does a sentence of the check", t == "The two faces of “Upright 1 on Screw M6x16 1” touch on 78 % of their area only. The safety factor of Upright 1 is 3.92", t); W.end()


SAME = {lap: (3,), clevis: (2, 3)}
BLOCKS = {**{f"{f.__name__}{i}": (lambda C, pw, f=f, i=i: orders(f, i, C, pw)) for f, L in ORDERS.items() for i in range(1, len(L) + 1)}, "cubes": cubes, "gap": gap, "stack": stack, "screwed": screwed, "one": one, "names": names, "thin": thin, "several": several, "solids": solids, "offers": offers, "nut": nut, "patch": patch, "tube": tube, "many": many}


if __name__ == "__main__": sys.exit(run_blocks(BLOCKS))  # run_tests.py knows a browser test by the word playwright
