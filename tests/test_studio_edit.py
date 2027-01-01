"""Direct edits of uploaded STEP parts on the Studio page, clicked in a real browser: a flat face is moved, a round hole gets another diameter, what is refused, Undo and History, loads and supports, a script of the AI that waits, Find the lightest.
Run from app/ with a Python that has Playwright and chromium: python tests/test_studio_edit.py [part of a section's name ...]
SHOTS=<folder> also saves a picture after each step, in both sizes and both themes."""
import json, math, os, re, subprocess, sys, time, urllib.request, uuid
from pathlib import Path
import test_studio_page as T
from test_studio_app import shot
from test_studio_page import HERE, PY, Page, ok, sync_playwright

SHOTS = os.environ.get("SHOTS"); SECTIONS = []
def section(f): SECTIONS.append(f); return f


# A bracket (an L with a rounded inner edge and three holes), a turned part (steps, a bore whose wall is written as two halves), a plate with many holes; the bracket once more in the sizes the test gives it by hand
PARTS = r"""
import sys; from build123d import *
def out(p, n): export_step(p, f"{sys.argv[1]}/{n}.step")
def bracket(L=80, hole=8): b = Pos(L / 2, 25, 4) * Box(L, 50, 8) + Pos(4, 25, 33) * Box(8, 50, 50); b = fillet(b.edges().filter_by(Axis.Y).filter_by(lambda e: abs(e.center().X - 8) + abs(e.center().Z - 8) < 1e-6), 6); return b - Pos(60, 12, 4) * Cylinder(hole / 2, 8) - Pos(60, 38, 4) * Cylinder(4, 8) - Pos(4, 25, 40) * Rot(0, 90, 0) * Cylinder(5, 8)
out(bracket(), "bracket"); out(bracket(90), "bracket-90"); out(bracket(90, 14), "bracket-90-14")
t = Pos(0, 0, 10) * Cylinder(25, 20) + Pos(0, 0, 45) * Cylinder(15, 50); t = t - Pos(0, 0, 35) * Cylinder(6, 70); h = [t & Pos(s * 50, 0, 35) * Box(100, 100, 100) for s in (1, -1)]; out(h[0].fuse(h[1]), "turned")
out(Box(80, 50, 8), "block"); out(Rot(0, 90, 0) * Cylinder(20, 80) - Pos(0, 0, 25) * Box(100, 60, 30), "round-back")
p = Pos(60, 40, 5) * Box(120, 80, 10)
for x, y in ((12, 12), (108, 12), (12, 68), (108, 68)): p -= Pos(x, y, 5) * Cylinder(3, 10)
p = p - Pos(60, 40, 5) * Cylinder(10, 10) - Pos(35, 40, 5) * Cylinder(3, 10) - Pos(35, 40, 8) * Cylinder(6, 4) - Pos(88, 40, 8.5) * Box(12, 30, 3); out(p, "plate")
"""
STEEL = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}
def faces(C, part): return {f["id"]: f for f in json.loads((C.parts / part / "cad" / "faces.json").read_text(encoding="utf-8"))}
def face(C, part, kind, c): return min((f for f in faces(C, part).values() if f["type"] == kind), key=lambda f: math.dist(f["centroid"], c))["id"]
def vol(C, part): return json.loads((C.parts / part / "cad" / "props.json").read_text(encoding="utf-8"))["volume_mm3"]
def dims(C, part): return [(d["label"], d["value"]) for d in C.req("GET", f"/api/parts/{part}/dims")["dims"]]
AI_EDIT = "import sys, json; sys.path[:0] = ['.', 'console']; import server, stepedit; a = json.load(sys.stdin); print(json.dumps(stepedit.make(a['pd'] and server.Path(a['pd']), 'ai', a['face'], None, a['d'], 'Lighter')))"   # what the AI's tool edit_step does
def near(a, b, tol=1e-3): return abs(a / b - 1) < tol
def volume(C, part, v, t=60):
    """The part has this volume once it is built again; without a setup no solve on the page says when that is."""
    e = time.time() + t
    while time.time() < e and not near(vol(C, part), v, 1e-6): time.sleep(0.3)
    return near(vol(C, part), v, 1e-6)


def user(C, part, **change):
    """A change by the user from outside the page."""
    r = subprocess.run([PY, "-c", "import sys, json; sys.path.insert(0, '.'); import events; a = json.load(sys.stdin); events.change(a.pop('pd'), 'user', **a)"], cwd=HERE, env=C.env, input=json.dumps({"pd": str(C.parts / part), **change}), capture_output=True, text=True, timeout=60)
    if r.returncode: raise RuntimeError(r.stderr[-600:])


def give(C, step, name="", fix=None, tip=None, force=(0, 0, -400)):
    """The STEP file as a user gives it: a new part by upload, then a setup with a support and a load on faces."""
    b = uuid.uuid4().hex; q = {"part": name or step, "title": (name or step).capitalize(), "objective": "Opened from a file."}
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in q.items()) + f'--{b}\r\nContent-Disposition: form-data; name="part_model"; filename="{step}.step"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode() + (C.tmp / f"{step}.step").read_bytes() + f"\r\n--{b}--\r\n".encode()
    pid = json.loads(urllib.request.urlopen(urllib.request.Request(C.url + "/api/parts", body, {"Content-Type": f"multipart/form-data; boundary={b}", "Origin": C.url}), timeout=60).read())["part"]; t = time.time()
    while time.time() - t < 120 and not all((C.parts / pid / f).exists() for f in ("viz/cad.json", "cad/faces.json")): time.sleep(.2)
    if fix: user(C, pid, setup={"analysis": "static", "material": STEEL, "mesh": {"size_mm": 4}, "regions": {"FIX": {"faces": [face(C, pid, *f) for f in fix]}, "TIP": {"faces": [face(C, pid, *tip)]}}, "bcs": [{"region": "FIX", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": list(force)}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}})
    return pid


AT = """(f) => { const v = studio.viewer, r = document.querySelector('#gl').getBoundingClientRect(); for (let y = r.top + 60; y < r.bottom - 40; y += 5) for (let x = r.left + 10; x < r.right - 20; x += 5) { if (document.elementFromPoint(x, y)?.id !== 'gl') continue; const p = v.pick({ clientX: x, clientY: y }), q = v.pick({ clientX: x + 3, clientY: y + 3 }); if (p?.face === f && q?.face === f) return [x + 1, y + 1]; } return null; }"""
class Ed(Page):
    def __init__(s, C, pw, part, stress=True):
        super().__init__(pw, f"{C.url}/studio.html?part={part}"); s.C, s.part = C, part; s.until("window.studio?.S.M && studio.S.b?.cad_step", 90); s.until("studio.S.head?.level === 'refined' && !studio.S.waiting", 120) if stress else None
        s.n0 = s.js("studio.S.hist.length")   # the setup the test gave it is a step of its own
    def click(s, f):
        """The pointer on a face of the part, turned until the face can be seen."""
        for view in (None, [1, -1, .8], [1, 1, .8], [-1, -1, .8], [-1, 1, .8], [1, .3, -.8], [-1, -.3, -.8], [.2, .1, 1]):
            if view: s.js(f"studio.viewer.look({view}, [0, 0, 1]); studio.viewer.frame()"); time.sleep(.5)
            if q := s.p.evaluate(AT, f): s.p.mouse.move(*q); s.p.mouse.click(*q); time.sleep(.3); return q
    def pick(s, f): s.click(f) if s.js("studio.S.face?.face") != f else None; return s.until(f"studio.S.face?.face === {f}", 5)
    def field(s): return s.p.locator("#item input[data-size]")
    def set(s, v, enter=True): i = s.field(); i.fill(str(v)); time.sleep(.2); i.press("Enter") if enter else None
    def done(s, n, t=90): return s.until(f"studio.S.hist.length === {s.n0 + n} && !studio.S.making && !studio.S.waiting && studio.S.head?.level === 'refined' && !studio.S.head.drag", t)
    def pull(s, name, px, up=True):
        """The handle of a dimension on the part, pulled px pixels along its own line, and let go."""
        at = lambda: s.js(f"(() => {{ const e = document.querySelector('.grip[data-dim=\"{name}\"]'); if (!e || e.hidden) return null; const b = e.getBoundingClientRect(), x = b.left + b.width / 2, y = b.top + b.height / 2, t = document.elementFromPoint(x, y); return [x, y, t === e || (t && (t.id || t.className || t.tagName))]; }})()"); m = s.p.mouse; q, same, end = at(), 0, time.time() + 10
        while same < 4 and time.time() < end: time.sleep(.15); n = at(); same = same + 1 if n == q else 0; q = n   # after a resize or a turn the handle still moves
        ok(f"the handle of {name} can be taken", q and q[2] is True, q)
        if not q: return None
        q = q[:2]
        v0 = s.js(f"studio.S.dims['{name}']"); m.move(*q); m.down(); best = (1, 0)
        for a in range(12):   # the line the handle moves on, as the user's eye finds it
            c, d = math.cos(a * math.pi / 6), math.sin(a * math.pi / 6); m.move(q[0] + 24 * c, q[1] + 24 * d); time.sleep(.03); g = s.js(f"studio.S.dims['{name}']") - v0
            if a == 0 or g > top: top, best = g, (c, d)
        for i in range(1, 7): m.move(q[0] + px * i / 6 * best[0], q[1] + px * i / 6 * best[1]); time.sleep(.03)
        if up: m.up()
        return True
    def end(s): ok("no error on the page", not s.bad, s.bad); s.b.close()


@section
def bracket(C, pw):
    """A face by number, a face by its handle, a hole, the stress of the edited part against the same part uploaded in that size."""
    fix = [("Cylinder", (60, 12, 4)), ("Cylinder", (60, 38, 4))]; pid = give(C, "bracket", fix=[("Plane", (0, 25, 29))], tip=("Plane", (80, 25, 4))); P = Ed(C, pw, pid); end, h, v0 = face(C, pid, "Plane", (80, 25, 4)), face(C, pid, *fix[0]), vol(C, pid)
    ok("the list says how a size is changed", "Click a face to change its size" in P.text("#left"), P.text("#left")); ok("the page shows stress", P.js("studio.S.head?.max_MPa > 0"))
    P.pick(end); ok("a flat face offers Move face and what is behind it", "Move face" in P.text("#item") and P.js("document.querySelector('#item input[data-size]')?.value") == "0.0" and "Length" in P.text("#item") and P.js("document.querySelector('#item input[data-wide]')?.value") == "80.0", P.text("#item")); ok("its handle stands on the part", P.js("[...document.querySelectorAll('.grip')].filter((e) => !e.hidden).length") == 1); shot(P, "1-face")
    P.set(10, enter=False); ok("typing shows what it will be, and changes nothing", re.search(r"Length\s+80\.0 → 90\.0", P.text("#item")) and P.js("document.querySelectorAll('#dimlines .ghost').length") > 3 and not dims(C, pid), P.text("#item")); shot(P, "1-typed")
    P.p.locator("#item").get_by_role("button", name="Cancel", exact=True).click(); ok("Cancel puts the number back", P.until("document.querySelector('#item input[data-size]').value === '0.0' && !document.querySelector('#dimlines .ghost')", 3), P.text("#item"))
    P.p.locator("#item input[data-wide]").fill("90"); time.sleep(.2); ok("the new length can be typed too", P.field().input_value() == "10.0", P.text("#item")); P.p.locator("#item input[data-wide]").press("Enter"); ok("the face moves, in one step", P.done(1) and near(vol(C, pid) - v0, 10 * 50 * 8), (vol(C, pid) - v0, P.js("JSON.stringify([studio.S.hist.length, studio.S.waiting, studio.S.making, studio.S.head])"))); ok("the size is in the list with a readable name", dims(C, pid) == [(f"Face {end} moved by", 10)] and f"Face {end} moved by" in P.text("#left"), (dims(C, pid), P.text("#left"))); ok("the card has the new length", P.js("document.querySelector('#item input[data-wide]')?.value") == "90.0", P.text("#item")); shot(P, "1-moved")
    M1 = P.js("studio.S.head.max_MPa"); P.pick(h); ok("a round hole offers its diameter", P.js("document.querySelector('#item input[data-size]')?.value") == "8.0" and "Diameter" in P.text("#item"), P.text("#item")); shot(P, "1-hole"); n = P.js("studio.S.fresh?.name"); P.pull(n, 60, up=False); ok("its handle widens it, with the new wall drawn", P.js(f"studio.S.dims['{n}'] > 8") and P.js("document.querySelectorAll('#dimlines .ghost').length") > 3 and "→" in P.text("#item"), P.text("#item")); shot(P, "1-hole-drag"); P.p.keyboard.press("Escape"); P.p.mouse.up(); ok("Escape in the drag changes nothing", P.until(f"studio.S.dims['{n}'] === 8", 3) and P.js("studio.S.hist.length") == P.n0 + 1, P.js("studio.S.dims"))
    P.pick(h); P.set(14); ok("the hole is wider", P.done(2) and near(vol(C, pid) - v0, 4000 - math.pi * (49 - 16) * 8, 2e-3), (vol(C, pid) - v0, P.text("#item"), P.js("JSON.stringify([studio.S.hist.length, studio.S.waiting, studio.S.making, studio.S.head, studio.S.dims, studio.S.problems, studio.S.face, studio.S.fresh])"))); ok("the hole has a name people use", dims(C, pid)[-1] == ("Hole 1, diameter", 14) and "Hole 1, diameter" in P.text("#left") and "Hole 1, diameter" in P.text("#hist"), (dims(C, pid), P.text("#hist"))); shot(P, "1-hole-done"); M2 = P.js("studio.S.head.max_MPa")
    r = [x for x in P.js("studio.S.rows.map((r) => r.name)") if x.startswith("FACE")][0]; P.pick(end); a = P.js(f"studio.S.dims['{r}']"); P.pull(r, 40, up=False); ok("the second pull shows the stress while the pointer is down", P.until("studio.S.head?.drag && studio.S.head.sf", 60), P.js("JSON.stringify(studio.S.head)")); shot(P, "1-live"); P.p.mouse.up(); ok("letting go makes one step", P.done(3) and dims(C, pid)[0][1] > a, dims(C, pid)); P.end()
    for step, want, what in (("bracket-90", M1, "the moved face"), ("bracket-90-14", M2, "the wider hole")):
        q = give(C, step, fix=[("Plane", (0, 25, 29))], tip=("Plane", (90, 25, 4))); Q = Ed(C, pw, q); got = Q.js("studio.S.head.max_MPa"); print(f"     {what}: edited {want:.3f} MPa, uploaded in that size {got:.3f} MPa, {100 * (want / got - 1):+.2f} %"); ok(f"the stress after {what} is the stress of the same part uploaded in that size", abs(want / got - 1) < .05, (want, got)); Q.end()


@section
def backs(C, pw):
    """A flat face with a round back: a bar of radius 20 cut flat 10 above its middle. The part reaches 30 mm behind the face, and the card says what that becomes while the distance is typed."""
    pid = give(C, "round-back"); P = Ed(C, pw, pid, stress=False); top = face(C, pid, "Plane", (0, 0, 10)); P.pick(top); wide = "document.querySelector('#item input[data-wide]')?.value"
    ok("the card says how far the part reaches behind the face", P.until(f"Math.abs({wide} - 30) < 0.11", 5) and "To the far side" in P.text("#item"), P.text("#item")); P.set(3, enter=False)
    ok("the new size stands there while the distance is typed", re.search(r"To the far side\s+(30\.0|29\.9\d?) → (33\.0|32\.9\d?)", P.text("#item")) and P.js(f"Math.abs({wide} - 33) < 0.11"), P.text("#item")); shot(P, "1-round-back")
    P.js("""import('/studio/ui/dom.js').then(({ put }) => { const d = document.createElement('div'); d.id = 'redraw'; document.body.append(d); const i = '<input id="marked" value="8">'; put(d, `<p>${i}</p>`); document.querySelector('#marked').select(); put(d, `<div><b>new</b>${i}</div>`); })"""); P.p.keyboard.type("14")
    ok("a number typed over the marked one replaces it, also when the card is drawn anew in between", P.js("document.querySelector('#marked').value") == "14", P.js("document.querySelector('#marked').value")); P.end()


@section
def rounding(C, pw):
    """The rounded inner edge of the bracket: its radius by number and by its handle, live stress after it, Undo."""
    pid = give(C, "bracket", fix=[("Plane", (0, 25, 29))], tip=("Plane", (80, 25, 4))); P = Ed(C, pw, pid); v0 = vol(C, pid); e = face(C, pid, "Cylinder", (10, 25, 10)); q = (1 - math.pi / 4) * 50
    P.pick(e); ok("a rounded edge offers its radius", P.js("document.querySelector('#item input[data-size]')?.value") == "6.0" and "Radius" in P.text("#item") and "Move face" not in P.text("#item"), P.text("#item")); ok("its handle stands on the part", P.js("[...document.querySelectorAll('.grip')].filter((e) => !e.hidden).length") == 1); shot(P, "6-rounding")
    n = P.js("studio.S.fresh?.name"); P.pull(n, 40, up=False); a = P.js(f"studio.S.dims['{n}']"); ok("its handle follows the pointer, with the new edge drawn", a != 6 and P.js("document.querySelectorAll('#dimlines .ghost').length") > 3, a); shot(P, "6-rounding-drag"); P.p.keyboard.press("Escape"); P.p.mouse.up(); ok("Escape in the drag changes nothing", P.until(f"studio.S.dims['{n}'] === 6", 3))
    m = P.js("studio.S.head.max_MPa"); P.pick(e); P.set(12); ok("the edge has the new radius", P.done(1) and near(vol(C, pid) - v0, q * (144 - 36), 2e-3) and dims(C, pid) == [("Rounding 1, radius", 12)], (vol(C, pid) - v0, q * 108, dims(C, pid))); ok("a larger rounding lowers the stress", P.js("studio.S.head.max_MPa") < m, (m, P.js("studio.S.head.max_MPa"))); shot(P, "6-rounding-done"); P.end()


@section
def turned(C, pw):
    """A turned part whose walls are written as two halves: the bore is one hole, the outside is no hole."""
    pid = give(C, "turned", fix=[("Plane", (0, 0, 0))], tip=("Plane", (0, 0, 70)), force=(400, 0, 0)); P = Ed(C, pw, pid); F = faces(C, pid); v0 = vol(C, pid); bore = next(i for i, f in F.items() if f["type"] == "Cylinder" and abs(f["radius"] - 6) < 1e-6); outer = next(i for i, f in F.items() if f["type"] == "Cylinder" and abs(f["radius"] - 15) < 1e-6); top = [i for i, f in F.items() if f["type"] == "Plane" and abs(f["centroid"][2] - 70) < 1e-6][0]
    P.pick(outer); ok("a round outside is no hole, and the card says so", "Only flat faces" in P.text("#item") and not P.field().count(), P.text("#item")); shot(P, "2-outside")
    ok("the bore is one hole", P.pick(bore) and P.js("document.querySelector('#item input[data-size]')?.value") == "12.0", P.text("#item")); shot(P, "2-bore"); P.set(16); ok("both halves of the bore are wider", P.done(1) and near(v0 - vol(C, pid), math.pi * (64 - 36) * 70, 3e-3), (v0 - vol(C, pid), P.text("#item"))); P.pick(top); wide = P.js("document.querySelector('#item input[data-wide]')?.value"); ok("the length of the shaft is in the card", "Length" in P.text("#item") and near(float(wide or 0), 70, 1e-3), (wide, P.text("#item"))); P.set(5); ok("the shaft is longer", P.done(2) and [d[1] for d in dims(C, pid)] == [16, 5], dims(C, pid)); shot(P, "2-longer"); P.end()


@section
def refused(C, pw):
    """What cannot be made: one sentence in the card, and the part, the number and the list as before. Then Undo, Forward, History and Compare, and the same edit by the AI."""
    pid = give(C, "plate", fix=[("Cylinder", (12, 12, 5)), ("Cylinder", (12, 68, 5))], tip=("Plane", (120, 40, 5))); P = Ed(C, pw, pid); end, floor, mid = face(C, pid, "Plane", (120, 40, 5)), face(C, pid, "Plane", (88, 40, 7)), face(C, pid, "Cylinder", (60, 40, 5)); v0 = vol(C, pid); post = lambda what: C.req("POST", f"/api/parts/{pid}/{what}", {})
    P.pick(floor); P.set(-7.5); ok("a pocket through the bottom: one sentence in the card", P.until("document.querySelector('#item .no')", 60) and P.text("#item .no").count("\n") == 0 and "mm" in P.text("#item .no"), P.text("#item")); print("     " + P.text("#item .no")); ok("the refused number stays in the field, the part is as before", P.js("document.querySelector('#item input[data-size]').value") == "-7.5" and vol(C, pid) == v0 and not dims(C, pid) and P.js("studio.S.hist.length") == P.n0 and not P.js("document.querySelector('#dimlines .ghost')"), P.text("#item")); shot(P, "3-refused")
    P.pick(mid); ok("the sentence goes with its face", not P.js("document.querySelector('#item .no')")); P.set(75); ok("a hole wider than the plate allows is refused", P.until("document.querySelector('#item .no')", 60) and P.js("document.querySelector('#item input[data-size]').value") == "75.0", P.text("#item")); print("     " + P.text("#item .no")); P.set("abc"); ok("no number is no change", P.js("!studio.S.size && !studio.S.making") and not dims(C, pid))
    P.set(24); ok("a hole that works", P.done(1), P.text("#item")); P.pick(end); P.set(8); ok("a face that works", P.done(2), P.text("#item")); two = dims(C, pid); r = P.js("studio.S.rows.map((r) => r.name)"); ok("both are listed", [d[1] for d in two] == [24, 8], two)
    P.pick(mid); P.set(75); ok("a listed size is refused in the same way", P.until("document.querySelector('#item .no')", 60) and P.js("document.querySelector('#item input[data-size]').value") == "75.0" and "mm" in P.text("#dims .told.no") and dims(C, pid) == two, (P.js("[studio.S.refused, studio.S.size, studio.S.making, studio.S.waiting, studio.S.toast, document.querySelector('#item input[data-size]')?.value, document.querySelector('#dims .told.no')?.textContent]"), dims(C, pid), two))
    P.p.get_by_role("button", name=re.compile("^Take back")).click(); ok("Take back undoes the face", P.until("studio.S.rows.length === 1", 20) and P.until("!studio.S.waiting && studio.S.head?.level === 'refined'", 90) and near(v0 - vol(C, pid), math.pi * (144 - 100) * 10, 3e-3), (dims(C, pid), v0 - vol(C, pid)))
    P.p.get_by_role("button", name=re.compile("^Take back")).click(); ok("and the hole: the part as it was uploaded", P.until("studio.S.rows.length === 0", 20) and P.until("!studio.S.waiting && studio.S.head?.level === 'refined'", 90) and near(vol(C, pid), v0, 1e-6), (dims(C, pid), vol(C, pid), v0)); ok("the card has the first diameter again", P.pick(mid) and P.until("document.querySelector('#item input[data-size]')?.value === '20.0'", 10), P.text("#item"))
    for n in (1, 2): P.p.get_by_role("button", name=re.compile("^Forward again")).click(); P.until(f"studio.S.rows.length === {n}", 20)
    ok("Forward brings both back", P.until("!studio.S.waiting && studio.S.head?.level === 'refined'", 90) and dims(C, pid) == two, dims(C, pid)); ok("History names them", "Hole 1, diameter" in P.text("#hist") and f"Face {end}" in P.text("#hist"), P.text("#hist")); shot(P, "3-history")
    P.p.locator("#hist li .cp").nth(1).click(force=True); ok("Compare shows both shapes with their numbers", P.until("document.querySelectorAll('.ctab tr').length === 4 && !/NaN/.test(document.querySelector('.ctab').innerText)", 90) and "Mass" in P.text(".ctab"), P.js("document.querySelector('.ctab')?.innerText")); print("     " + P.text(".ctab table").replace("\n", " | ")); shot(P, "3-compare"); P.js("studio.act.compareOff()")
    P.p.locator("#hist li button").first.click(); ok("a click on Start goes back to the part as it was uploaded", P.until("studio.S.rows.length === 0", 30) and volume(C, pid, v0), (vol(C, pid), v0, P.js("studio.S.rows.length"))); P.p.locator("#hist li button[data-do^=goTo]").last.click(); ok("and a click on the last step brings both sizes back", P.until("studio.S.rows.length === 2 && !studio.S.waiting && studio.S.head?.level === 'refined'", 120) and dims(C, pid) == two, dims(C, pid))
    n = P.js("studio.S.hist.length"); f = face(C, pid, "Cylinder", (108, 12, 5)); x = subprocess.run([PY, "-c", AI_EDIT], cwd=HERE, env=C.env, input=json.dumps({"pd": str(C.parts / pid), "face": f, "d": 9}), capture_output=True, text=True, timeout=90); ok("the AI edits a hole too", x.returncode == 0, x.stderr[-600:])
    ok("it looks like an edit of the user, with its reason", P.until("studio.S.rows.length === 3 && document.querySelector('#hist').innerText.includes('Hole 2, diameter')", 30) and "Lighter" in P.text("#ai") and P.until(f"Object.values(studio.S.dims).includes(9)", 10), (P.text("#hist"), P.text("#ai"))); shot(P, "3-ai"); P.p.get_by_role("button", name=re.compile("^Keep mine")).first.click(); ok("Keep mine takes it back", P.until("Object.values(studio.S.dims).filter((v) => v === 9).length === 0", 20), P.js("studio.S.dims")); P.end()


@section
def lost(C, pw):
    """Loads and supports stay on their faces; one whose face is gone is named, opened and put on another face."""
    pid = give(C, "plate", fix=[("Cylinder", (12, 12, 5)), ("Cylinder", (12, 68, 5))], tip=("Plane", (120, 40, 5))); P = Ed(C, pw, pid); end = face(C, pid, "Plane", (120, 40, 5)); S0 = json.loads((C.parts / pid / "setup.json").read_text()); P.pick(end); P.set(12); ok("the moved face keeps its load", P.done(1) and json.loads((C.parts / pid / "setup.json").read_text()) == S0 and not P.js("(studio.S.b.lost_faces || []).length") and abs(faces(C, pid)[end]["centroid"][0] - 132) < 1e-3, P.js("studio.S.b.lost_faces"))
    P.pick(face(C, pid, "Cylinder", (12, 12, 5))); P.set(8); ok("a changed hole keeps its support", P.done(2) and not P.js("(studio.S.b.lost_faces || []).length"), P.text("#item"))
    # the load sits on the floor of a pocket that a new file does not have: the way a face goes away
    S = json.loads((C.parts / pid / "setup.json").read_text()); S["regions"]["TIP"]["faces"] = [face(C, pid, "Plane", (88, 40, 7))]; user(C, pid, setup=S); P.until("!studio.S.waiting", 60); time.sleep(1)
    urllib.request.urlopen(urllib.request.Request(f"{C.url}/api/parts/{pid}/step", (C.tmp / "bracket.step").read_bytes(), {"Content-Type": "application/octet-stream", "Origin": C.url}), timeout=60).read()
    ok("the page says which load lost its face", P.until("(studio.S.b.lost_faces || []).length && document.querySelector('#item .warn, #item')?.innerText.includes('lost its face')", 90), (P.js("JSON.stringify(studio.S.b.lost_faces)"), P.text("#item"))); shot(P, "4-lost"); P.p.locator("#item").get_by_role("button", name="Pick a face", exact=True).click(); ok("the click starts picking for it", P.until("studio.S.picking", 5), P.text("#item")); shot(P, "4-pick"); P.end()


@section
def script(C, pw):
    """A script of the AI that waits: its text can be read, it is only text, and the numbers it changes stand above it."""
    pid = give(C, "block"); P = Ed(C, pw, pid, stress=False); time.sleep(2); text = "from build123d import *\n# <img src=x onerror=window.hit=1>\n" + "\n".join(f"a{i} = {i}" for i in range(14)) + "\npart = Box(P['L'], 50, 8)\n"
    def send(L): x = subprocess.run([PY, "-c", "import sys, json; sys.path.insert(0, '.'); import cadscript; a = json.load(sys.stdin); print(json.dumps(cadscript.submit(a['pd'], a['script'], a['dims'], 'So that the length can be dragged', rebuild=True)))"], cwd=HERE, env=C.env, input=json.dumps({"pd": str(C.parts / pid), "script": text, "dims": [{"name": "L", "label": "Length", "value": L, "min": 60, "max": 120, "step": 1}]}), capture_output=True, text=True, timeout=200); assert not x.returncode, x.stderr[-800:]; return json.loads(x.stdout.strip().splitlines()[-1])
    e = send(90); ok("the script waits", "wait" in e, e); ok("the card shows its first lines", P.until("document.querySelector('#ai .code')", 15) and P.text("#ai .code").startswith("from build123d import *") and "a13" not in P.text("#ai .code"), P.text("#ai")); ok("the number it sets", re.search(r"Length\s*90\.0 mm", P.text("#ai")), P.text("#ai")); ok("its text is only text", "<img src=x" in P.text("#ai .code") and not P.js("window.hit") and not P.js("document.querySelector('#ai .code').children.length")); shot(P, "5-script")
    P.p.get_by_role("button", name=re.compile("^Show all")).click(); ok("Show all shows the rest", P.until("document.querySelector('#ai .code').innerText.includes('part = Box')", 5)); ok("the text can be selected, in a fixed width", P.js("(() => { const e = document.querySelector('#ai .code'), s = getComputedStyle(e); getSelection().selectAllChildren(e); return s.userSelect === 'text' && /mono/i.test(s.fontFamily) && getSelection().toString().includes('a13'); })()")); shot(P, "5-script-all")
    P.p.get_by_role("button", name="Do not run it", exact=True).click(); ok("no: it goes away and nothing ran", P.until("!studio.S.pending.length && !document.querySelector('#ai .code')", 10) and "stepedit" not in (C.parts / pid / "cad" / "part.py").read_text() and "build123d import *" not in (C.parts / pid / "cad" / "part.py").read_text()); send(80); P.until("studio.S.pending.length === 1", 10)
    P.p.get_by_role("button", name="Let it run", exact=True).click(); ok("yes: it may run", P.until("!studio.S.pending.length", 10)); ok("sent again, it runs", "event" in send(80)); ok("the part has the dimension", P.until("studio.S.rows.some((r) => r.label === 'Length' && r.value === 80)", 60), P.js("JSON.stringify(studio.S.rows)")); P.end()


@section
def written(C, pw):
    """What is typed for a face: a number that is none says so where it stands; the numbers beside a shape that cannot be solved are of the shape on screen; every length in the chosen unit."""
    pid = give(C, "block", fix=[("Plane", (-40, 0, 0))], tip=("Plane", (40, 0, 0))); P = Ed(C, pw, pid); end = face(C, pid, "Plane", (40, 0, 0)); card = lambda: P.text("#readout"); P.js("studio.act.units('ips')"); m0 = P.js("studio.S.head.mass_kg")
    for how in ("fill", "keys"):
        P.pick(end); i = P.field(); i.fill("2,5") if how == "fill" else (i.click(click_count=3), P.p.keyboard.type("2,5", delay=90)); time.sleep(.3); i.press("Enter"); ok(f"a comma that can mean two things is refused in words ({how})", P.until("/point for decimals/.test(document.querySelector('#item .no')?.innerText)", 3) and P.js("document.querySelector('#item input[data-size]').getAttribute('aria-invalid') === 'true' && document.querySelector('#item input[data-size]').value === '2,5'") and not P.js("studio.S.making"), (P.text("#item"), P.js("document.querySelector('#item input[data-size]').value"))); shot(P, f"6-comma-{how}"); P.p.keyboard.press("Escape"); P.js("studio.act.close?.()"); time.sleep(.3)
    P.pick(end); P.set("-9"); ok("a face moved past the other end: what stands on the card is of the shape on screen", P.until("studio.S.bad || document.querySelector('#item .no') || document.querySelector('#readout .last')", 60), P.text("#item")); time.sleep(1.5); shot(P, "6-too-far")
    mass = lambda: re.search(r"Mass\s+(?:was\s+)?([\d.]+)", card()); lb = m0 / 0.45359237; ok("the mass is the mass of that shape", mass() and abs(float(mass()[1]) - lb) < 0.01 * lb, (lb, card())); ok("no difference against a shape that was never built", not re.search(r"[+−-]\s?\d\d", card()), card())
    seen = P.js("document.body.innerText"); ok("no millimetre is left in inch mode", not re.search(r"\d\s*mm\b", seen), re.findall(r".{0,60}\d\s*mm\b.{0,20}", seen)); P.p.keyboard.press("Escape"); P.pick(end); P.set("0.5"); ok("a size in the history has its unit, and only this one", P.until("/moved by 0.5 in/.test(document.querySelector('#hist').textContent)", 60) and not re.search(r"\d\s*mm\b", P.text("#hist")), P.text("#hist")); P.end()


@section
def working(C, pw):
    """After a changed size the old shape fades and a word says that the new one is being built, until it is there; a changed load leaves the shape alone. On a small window every tool and side stays in reach, and Compare shows both shapes whole."""
    pid = give(C, "block", fix=[("Plane", (-40, 0, 0))], tip=("Plane", (40, 0, 0))); P = Ed(C, pw, pid); end = face(C, pid, "Plane", (40, 0, 0)); sign = "/new shape/.test(document.querySelector('#busy').textContent)"
    P.js("window.signs = []; new MutationObserver(() => signs.push(document.querySelector('#busy').textContent)).observe(document.querySelector('#busy'), { childList: true, subtree: true })")
    P.js("studio.viewer.moved = true"); P.pick(end); P.set("100"); ok("at once: the new shape is being built", P.until(sign, 2), P.text("#stage")); ok("the old one fades", P.until("+getComputedStyle(document.querySelector('#gl')).opacity < 0.5", 3) or not P.js(sign)); ok("the old numbers say they are being updated, in grey", not P.js(sign) or ("updating" in P.text("#readout") and P.js("document.querySelector('#readout').className") == "late"), P.text("#readout"))
    ok("the new shape is there and the sign is gone", P.done(1) and P.until(f"!{sign} && +getComputedStyle(document.querySelector('#gl')).opacity === 1", 3) and P.js("Math.max(...studio.S.M.bodies[0].pos.filter((x, i) => i % 3 === 0))") > 55, P.js("studio.S.head")); ok("a much larger shape is fitted again, wherever the view was", P.until("!studio.viewer.spills()", 3))
    P.p.keyboard.press("Escape"); P.js("signs.length = 0"); P.p.keyboard.press("Control+z"); ok("Undo says it too", P.until("signs.some((x) => /new shape/.test(x))", 10), P.js("signs")); P.until("!studio.S.waiting && studio.S.head?.level === 'refined' && Object.entries(studio.S.dims).every(([k, v]) => Math.abs(v - studio.S.shown[k]) < 1e-9)", 90); P.p.keyboard.press("Control+y"); P.until("!studio.S.waiting && studio.S.head?.level === 'refined' && studio.S.hist.length === studio.S.hist.findIndex((e) => e.id === studio.S.at) + 1 && Object.entries(studio.S.dims).every(([k, v]) => Math.abs(v - studio.S.shown[k]) < 1e-9)", 90); n = P.js("signs.filter(Boolean).length")
    s = P.js("studio.S.b.setup"); s["loads"][0]["vector"] = [0, 0, -500]; e = P.js("studio.S.head.event"); C.req("POST", f"/api/parts/{pid}/setup", {"setup": s, "check_only": False}); ok("a new load is solved", P.until(f"!studio.S.waiting && studio.S.head?.level === 'refined' && studio.S.head.event > {e}", 90), (e, P.js("[studio.S.head, studio.S.waiting, studio.S.failed]"), [json.loads(x) for x in (C.parts / pid / "events.jsonl").read_text(encoding="utf-8").splitlines()][-6:])); ok("and the shape stays as it is", P.js("signs.filter(Boolean).length") == n, P.js("signs"))
    P.p.set_viewport_size({"width": 1280, "height": 720}); P.js("studio.act.setMode('results')"); time.sleep(.5); apart = "(() => { const a = document.querySelector('#tools').getBoundingClientRect(), b = document.querySelector('#viewctl').getBoundingClientRect(); return a.right < b.left; })()"; ok("the tools and the view buttons do not touch", P.js(apart) and P.p.locator("#tools").get_by_role("button", name="Compare").is_visible(), P.js("document.querySelector('#tools').innerHTML"))
    P.p.locator("#viewctl").get_by_role("button", name="View", exact=True).click(); P.p.locator("#pop").get_by_text("Top", exact=True).click(); ok("a side is chosen from the menu", P.until("Math.abs(studio.viewer.v.dot(studio.viewer.up)) > 0.99", 5), P.js("[studio.viewer.v, studio.viewer.up]")); P.js("studio.act.look('iso')")
    P.p.locator("#hist li .cp").last.click(force=True); ok("Compare has both shapes", P.until("studio.S.compare?.A && studio.S.compare?.B && studio.viewer.split", 90)); time.sleep(.4)
    ok("each is whole in its half, over the table", not P.js("studio.viewer.spills()") and P.js("(() => { const v = studio.viewer, i = v.inset, c = v.cam.clone(), r = v.at.clone(); let bad = 0; for (const m of v.slots) for (const o of m.values()) { const a = o.mesh.geometry.attributes.position.array; for (let k = 0; k < a.length; k += 3) { r.set(a[k], a[k + 1], a[k + 2]).project(v.cam); const x = (r.x + 1) / 2 * v.W, y = (1 - r.y) / 2 * v.h; if (x < i.l - 8 || x > v.W - i.r + 8 || y < i.t - 8 || y > v.h - i.b + 8) bad++; } } return bad; })()") == 0)
    P.js("document.documentElement.dataset.theme = 'light'; studio.act.onTheme()"); time.sleep(.3); SHOTS and (Path(SHOTS).mkdir(parents=True, exist_ok=True), P.p.screenshot(path=str(Path(SHOTS) / "narrow-compare.png"))); P.p.get_by_role("button", name="Close", exact=True).click(); time.sleep(.3); ok("the view from before comes back", P.until("!studio.viewer.split", 5)); SHOTS and P.p.screenshot(path=str(Path(SHOTS) / "narrow.png")); P.end()


@section
def lightest(C, pw):
    """The search for the lightest shape runs over direct edits, in the limits the server found for them; the page shows the sizes it kept."""
    pid = give(C, "plate", fix=[("Cylinder", (12, 12, 5)), ("Cylinder", (12, 68, 5))], tip=("Plane", (120, 40, 5)), force=(0, 0, -100)); P = Ed(C, pw, pid); mid = face(C, pid, "Cylinder", (60, 40, 5)); P.pick(mid); P.set(22); ok("the hole is a dimension", P.done(1), P.text("#item")); r = json.loads(P.js("JSON.stringify(studio.S.rows[0])")); ok("it has limits from the server", r["min"] < 20 < 22 < r["max"], r)
    pd = C.parts / pid; S = json.loads((pd / "setup.json").read_text()); user(C, pid, setup={**S, "mesh": {"size_mm": 8}, "optimize": {"params": {r["name"]: [18, min(40, r["max"])]}, "runs": 4, "confirm": 1}}); P.until("!studio.S.waiting", 60); w0 = vol(C, pid)
    x = subprocess.run([PY, "size.py", str(pd)], cwd=HERE, env=C.env, capture_output=True, text=True, timeout=800); out = json.loads((pd / "optimize" / "size.json").read_text()) if (pd / "optimize" / "size.json").is_file() else {}; ok("the search confirms a shape", x.returncode == 0 and out.get("status") == "confirmed", (x.stdout + x.stderr)[-900:]); best = (out.get("best") or {}).get("params", {}).get(r["name"]); print(f"     Hole 1: 22 mm before, {best} mm in the lightest shape")
    ok("the page has the size it kept", best and best > 22 and P.until(f"Math.abs(studio.S.dims['{r['name']}'] - {best}) < 1e-6", 40), P.js("studio.S.dims")); P.end()


def main():
    if not sync_playwright: print("SKIP: this Python has no Playwright"); return 0
    only = sys.argv[1:]
    for f in [f for f in SECTIONS if not only or any(o in f.__name__ for o in only)]:
        print(f"-- {f.__name__}", flush=True); C = T.Con()
        try:
            subprocess.run([PY, "-c", PARTS, str(C.tmp)], cwd=HERE, env=C.env, check=True, capture_output=True, timeout=300)
            with sync_playwright() as pw: f(C, pw)
        except Exception as e:
            ok(f"{f.__name__} runs to its end", False, f"{type(e).__name__}: {str(e)[:900]}\n" + (C.tmp / "console.txt").read_text(errors="replace")[-1500:])
        finally: C.stop()
    print(f"{len(T.FAIL)} failed" if T.FAIL else "all passed"); return 1 if T.FAIL else 0


if __name__ == "__main__": sys.exit(main())
