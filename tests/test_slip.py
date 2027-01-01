"""Parts that only friction holds: what the bolts hold is known before a solve, so the page says it at once and a check ends with it instead of searching a balance that does not exist.
Run from app/: python tests/test_slip.py [rules engine page both unclear]   (rules needs node, page needs Playwright)"""
import json, math, random, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from testkit import FAIL, ok

HERE = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(HERE), str(HERE / "tests"), str(HERE / "console")]

STEEL = {"name": "4130", "E_MPa": 205000, "nu": 0.29, "yield_MPa": 460, "density_t_mm3": 7.85e-9}
PLATES = "from build123d import Align, Box, Compound, Cylinder, Pos\nbox = lambda x, z: Pos(x, 0, z) * Box(60, 30, 8, align=(Align.MIN, Align.MIN, Align.MIN)) - Pos(45, 15, z + 4) * Cylinder(4.5, 8)\npart = Compound([box(0, 0), box(30, 8)])\n"
def plates(pull, checked=True):
    """Two lapped plates, one bolt of 12,000 N, friction 0.2: 2,400 N with nothing lost, 1,560 N with the 35 % the bolt check counts as lost."""
    Z = lambda at, **k: {"plane": {"axis": "z", "at": at}, **k}; up = {"body": "SOLID_2"}; ring = lambda at, **k: {"and": [Z(at), {"cylinder": {"center": [45, 15, at], "axis": "z", "radius": 7, "inside": True}}], **k}
    return {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 5}, "part_solid": 1, "mating_parts": [{"name": "SOLID_2", "solid": 2, "material": STEEL}],
            "regions": {"A": {"plane": {"axis": "x", "at": 0}}, "B": {"plane": {"axis": "x", "at": 90}, **up}, "LOW": Z(8), "UP": Z(8, **up), "NUT": ring(0), "HEAD": ring(16, **up)},
            "bcs": [{"region": "A", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "B", "vector": [pull, 0, 0]}],
            "connections": [{"name": "Plates", "type": "contact", "a": "LOW", "b": "UP", "friction": 0.2}, {"name": "M8", "type": "bolt", "head": "HEAD", "thread": "NUT", "d_mm": 8, "preload_N": 12000}],
            **({"bolts": [{"name": "Bolts", "connection": "M8", "contact": "Plates", "size": "M8", "class": "10.9", "friction": 0.2}]} if checked else {})}


def rules():
    """Joints worked out by hand, and the page's rule against the engine's on random ones."""
    import slip
    Z, X = [0, 0, 1], [1, 0, 0]; fix = {"a": [0, 1, 2]}; one = [("M", "b", "a", 12000, 0.35, Z)]; con = [("P", "a", "b", Z, 0.2)]; pull = {"": {"b": [3500, 0, 0]}}
    x = slip.slides(["a", "b"], fix, [], con, one, pull); ok("one bolt: 12,000 x 0.2 x 0.65, and 3,500 N across", x and [round(x[k]) for k in ("holds", "most", "load")] == [1560, 2400, 3500] and slip.stops(x), x)
    x = slip.slides(["a", "b", "c"], {"a": [0, 1, 2], "c": [0, 1, 2]}, [], [("P", "a", "b", Z, 0.2), ("Q", "b", "c", Z, 0.2)], [("M", "c", "a", 12000, 0.35, Z)], pull); ok("a plate between two: both of its faces hold it", x and round(x["holds"]) == 3120, x)
    x = slip.slides(["a", "b", "c"], {"a": [0, 1, 2], "c": [0, 1, 2]}, [], [("P", "a", "b", Z, 0.2), ("Q", "b", "c", Z, 0.2)], [(m, "c", "a", 12000, 0.35, Z) for m in "MN"], pull); ok("two bolts through three plates: 2 x 2 faces x 1,560 N", x and round(x["holds"]) == 6240 and round(x["most"]) == 9600 and not slip.stops(x), x)
    x = slip.slides(["a", "b"], fix, [], con, one, {"": {"b": [3500, 0, -5000]}}); ok("a load that also presses the plates together: 0.2 x 5,000 N more, and none of that is lost", x and round(x["holds"]) == 2560 and round(x["most"]) == 3400, x)
    jaws = [("P", "a", "b", Z, 0.2), ("Q", "b", "c", Z, 0.2)]; push = {"": {"b": [3500, 0, 0], "c": [0, 0, -36000]}}
    x = slip.slides(["a", "b", "c"], {"a": [0, 1, 2], "c": [0, 1]}, [], jaws, [], push); ok("a plate between two jaws, the outer one pressed on: nothing is said, it is not 0 N", x is None, x)
    x = slip.slides(["a", "b", "c"], {"a": [0, 1, 2], "c": [0, 1]}, [], jaws, [("M", "c", "a", 12000, 0.35, Z)], push); ok("the same with a bolt beside the pressing load: nothing is said, the bolt is not all that holds", x is None, x)
    ok("a pin or a bond beside the bolt: nothing is said", slip.slides(["a", "b"], fix, [("a", "b")], con, one, pull) is None)
    ok("a second contact that looks another way holds it by its shape", slip.slides(["a", "b"], fix, [], [*con, ("S", "a", "b", X, 0.2)], one, pull) is None)
    x = slip.slides(["a", "b"], fix, [], con, [], {"": {"b": [300, 0, -1000]}}); ok("pressed by its load alone: 0.2 x 1,000 N", x and round(x["holds"]) == 200 and not x["bolts"], x)
    x = slip.slides(["a", "b"], fix, [], con, one, {"": {"b": [0, 0, 500]}}); ok("a load straight off the faces does not slide them", x is None, x)
    def press(*a): J = []; slip.slides(*a, {}, J); return J
    ok("what the bolts press together, for the factor after the solve", press(["a", "b"], fix, [], con, one) == [{"contacts": ["P"], "bolts": ["M"], "slides": True}], press(["a", "b"], fix, [], con, one))
    two = [("P", "a", "b", Z, 0.2), ("Q", "b", "c", Z, 0.2)]; J = press(["a", "b", "c"], {"a": [0, 1, 2], "c": [0, 1, 2]}, [], two, [("M", "c", "a", 12000, 0.35, Z)]); ok("a plate between two is one joint with both of its faces", [(sorted(q["contacts"]), q["slides"]) for q in J] == [(["P", "Q"], True), (["P"], False), (["Q"], False)], J)
    J = press(["a", "b"], fix, [], [*con, ("S", "a", "b", X, 0.2)], one); ok("beside a face that looks another way it can only come apart", J == [{"contacts": ["P"], "bolts": ["M"], "slides": False}], J); ok("beside a pin: left out", press(["a", "b"], fix, [("a", "b")], con, one) == [])
    J = press(["a", "b"], fix, [], con, [("M", "b", "a", 12000, 0.35, None)]); ok("a bolt without a direction: said as not clear", J == [{"contacts": ["P"], "bolts": None, "slides": None}], J); ring = [*con, ("S", "a", "c", X, 0.2), ("T", "b", "c", X, 0.2)]; J = press(["a", "b", "c"], {"a": [0, 1, 2], "c": [0, 1, 2]}, [], ring, one); ok("two ways from head to thread: not clear, and faces along the bolt are not called pressed by it", [(q["contacts"], q["bolts"]) for q in J] == [(["P"], None)], J); ok("no bolt: nothing", press(["a", "b"], fix, [], con, []) == [])
    R = random.Random(5); all_ = []
    for _ in range(600):
        B = ["PART", "b1", "b2", "b3"][:R.randint(2, 4)]; two = lambda: R.sample(B, 2); n = lambda: R.choice([Z, Z, Z, [0, 0, -1], X, None])
        all_.append([B, {b: R.choice([[0, 1, 2], [0, 1, 2], [2], [0]]) for b in R.sample(B, R.randint(1, 2))}, [two() for _ in range(R.choice([0, 0, 1]))], [[f"c{i}", *two(), n(), R.choice([0, 0.1, 0.2])] for i in range(R.randint(1, 3))],
                     [[f"m{i}", *two(), 1000 * R.randint(1, 20), R.choice([0, 0.35]), R.choice([Z, Z, Z, X, None])] for i in range(R.randint(0, 2))], {s: {b: [R.randint(-4000, 4000) for _ in range(3)] for b in R.sample(B, R.randint(1, 2))} for s in ("one", "two")[:R.randint(1, 2)]}])
    js = "import { slides } from './console/static/studio/slip.js'; let t = ''; for await (const c of process.stdin) t += c; console.log(JSON.stringify(JSON.parse(t).map((a) => slides(...a))));"
    r = subprocess.run(["node", "--input-type=module", "-e", js], cwd=HERE, input=json.dumps(all_), capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode: return ok("the page's rule runs", False, r.stderr[-600:])
    want = [slip.slides(*a) for a in all_]; near = lambda p, q: p == q or (p and q and p.keys() == q.keys() and all(math.isclose(p[k], q[k], rel_tol=1e-9, abs_tol=1e-6) if isinstance(p[k], float) else p[k] == q[k] for k in p))
    bad = [(a, w, g) for a, w, g in zip(all_, want, json.loads(r.stdout)) if not near(w, g)]; ok("the page and the engine say the same of 600 joints", not bad and 60 < sum(map(bool, want)) < 540, json.dumps(bad[:1]) if bad else sum(map(bool, want)))


def three():
    """A plate between two that are held, two bolts through all three."""
    Z = lambda at, **k: {"plane": {"axis": "z", "at": at}, **k}; ring = lambda x, at, **k: {"and": [Z(at), {"cylinder": {"center": [x, 15, at], "axis": "z", "radius": 7, "inside": True}}], **k}; M, T = {"body": "MIDDLE"}, {"body": "TOP"}
    S = plates(10000, False); S.update(mating_parts=[{"name": "MIDDLE", "solid": 2, "material": STEEL}, {"name": "TOP", "solid": 3, "material": STEEL}],
        regions={"A": {"plane": {"axis": "x", "at": 0}}, "C": {"plane": {"axis": "x", "at": 0}, **T}, "B": {"plane": {"axis": "x", "at": 110}, **M}, "L1": Z(8), "M1": Z(8, **M), "M2": Z(16, **M), "T2": Z(16, **T), **{f"N{x}": ring(x, 0) for x in (40, 60)}, **{f"H{x}": ring(x, 24, **T) for x in (40, 60)}},
        bcs=[{"region": r, "dofs": [1, 2, 3]} for r in "AC"], connections=[{"name": "Low", "type": "contact", "a": "L1", "b": "M1", "friction": 0.2}, {"name": "High", "type": "contact", "a": "M2", "b": "T2", "friction": 0.2}, *({"name": f"M8 {x}", "type": "bolt", "head": f"H{x}", "thread": f"N{x}", "d_mm": 8, "preload_N": 12000} for x in (40, 60))])
    return S, "from build123d import Align, Box, Compound, Cylinder, Pos\nbox = lambda x, z: Pos(x, 0, z) * Box(80, 30, 8, align=(Align.MIN, Align.MIN, Align.MIN)) - Pos(40, 15, z + 4) * Cylinder(4.5, 8) - Pos(60, 15, z + 4) * Cylinder(4.5, 8)\npart = Compound([box(0, 0), box(30, 8), box(0, 16)])\n"


def engine():
    """3,500 N against 1,560 N: the check ends at once and says why, also for two bolts through three plates. 900 N: it solves, and the joint holds."""
    from test_tester_fixes import engine as run
    def one(a): t = time.time(); return (*run(*a), time.time() - t)
    with ThreadPoolExecutor(3) as ex: (c, r, out, s), (c2, r2, out2, s2), (c3, _, out3, _) = ex.map(one, ((plates(3500), PLATES), (plates(900), PLATES), three()))
    print(f"     {s:.0f} s and {s2:.0f} s"); why = next((l for l in out.splitlines() if "ERROR" in l), out[-600:])
    ok("above what friction holds the check ends before a solve", c and "ccx solving" not in out and s < 60, f"{s:.0f} s, {out[-500:]}")
    ok("and says what the bolts hold and what the load is", all(x in why for x in ("slide on each other at 'Plates'", "1,560 N", "35 %", "3,500 N", "pin or a stop")), why)
    why3 = next((l for l in out3.splitlines() if "ERROR" in l), out3[-600:]); ok("two bolts through three plates: both faces of the middle one count", c3 and "9,600 N" in why3 and "10,000 N" in why3, why3)
    ok("below it the check solves and the joint holds", c2 == 0 and (r2.get("joints") or {}).get("bolts", [{}])[0].get("pass") is True and "slide on each other" not in out2, (c2, r2.get("joints"), out2[-500:]))


def page():
    """The same two loads on the page: said before the check, then Fail; no word of it for the joint that holds."""
    from test_studio_page import Con, sync_playwright
    from test_studio_results import Walk, block, HERE as H, PY
    C = Con()
    try:
        with sync_playwright() as pw:
            s = plates(3500, False); block(C, "slip", PLATES, **{k: v for k, v in s.items() if k not in ("part", "analysis", "material", "mesh")}); subprocess.run([PY, "engine.py", str(C.parts / "slip"), "faces"], cwd=H, env=C.env, check=True, capture_output=True, timeout=300)
            W = Walk(C, pw, "slip"); said = lambda: W.text("#readout")
            ok("before a check, without a bolt check: 2,400 N against 3,500 N", W.until("/slide on each other at .Plates.: the bolts hold 2,400 N by friction, the load is 3,500 N/.test(document.querySelector('#readout').innerText)", 60), said()); W.shot("slip-before")
            C.req("POST", "/api/parts/slip/setup", {"setup": {**W.setup(), "bolts": plates(1)["bolts"]}})
            ok("with the bolt check the loss is counted and said", W.until("/hold 1,560 N by friction \\(35 % of the tightening counted as lost\\)/.test(document.querySelector('#readout').innerText)", 20), said()); W.shot("slip-loss")
            def late(r): a = r.fetch(); time.sleep(12); r.fulfill(response=a)   # a slow PC: the check is over before the page hears that it began
            W.p.route("**/solve", late); t = time.time(); W.check(75); s = time.time() - t; W.p.unroute("**/solve"); v = W.js("(({ state, word, why }) => ({ state, word, why }))(studio.verdict())"); ok("the check ends soon as Fail with that reason", v["state"] == "fail" and v["word"] == "Fail" and "slide on each other" in (v["why"] or "") and s < 90, (v, s))
            W.p.locator("#chip").click(); ok("the verdict says what helps, with the way to the bolts", W.until("/slide on each other[\\s\\S]*Tighten the bolts more[\\s\\S]*Change bolts[\\s\\S]*does not count that/.test(document.querySelector('#pop')?.innerText)", 5), W.js("document.querySelector('#pop')?.innerText")); W.shot("slip-verdict"); W.p.keyboard.press("Escape")
            L = W.p.context.new_page(); L.goto(f"{C.url}/parts.html"); L.locator("tr.p td.r").first.wait_for(timeout=15000); r = L.evaluate("(({ innerText, title }) => [innerText, title])(document.querySelector('tr.p td.r'))"); ok("the list of parts says Fail with the reason", r[0].strip() == "Fail" and "slide on each other" in r[1] and r[1].endswith("is not counted."), r); L.close()
            C.req("POST", "/api/parts/slip/setup", {"setup": {**W.setup(), "loads": plates(900)["loads"]}}); ok("a load that friction holds: not a word of it", W.until("!/slide on each other/.test(document.querySelector('#readout').innerText)", 20), said()); W.end()
    finally: C.stop()


def both():
    """20,000 N: friction holds the 3,500 N with all of the tightening and not with 35 % lost, and the plate is too weak as well. The top names the lower of the two, and each number against sliding says why it is not the other."""
    from test_studio_page import Con, sync_playwright
    from test_studio_results import Walk, block
    C = Con()
    try:
        with sync_playwright() as pw:
            s = plates(3500); weak = {**STEEL, "yield_MPa": 360}; s["connections"][1]["preload_N"] = 20000; s["mating_parts"][0]["material"] = weak
            block(C, "both", PLATES, **{k: v for k, v in s.items() if k not in ("part", "analysis", "material", "mesh")}, material=weak, criteria={"sf_required": 1.5, "stress_probe": "vm_max"}); W = Walk(C, pw, "both"); W.btn("Results", "#top"); ok("checked", W.check(), W.js("studio.verdict()"))
            b, sf = W.js("[studio.S.b.results.joints.bolts[0], studio.S.b.results.sf.value]"); ok("both are too low, the bolts by more", b["governs"] == "slip" and b["sf"] < sf < 1.5, (b["governs"], b["sf"], sf)); n = f"{b['sf']:.2f}"
            ok("the top names the lower one", W.until(f"/Bolts slides {n}/.test(document.querySelector('#chip').textContent)", 5), W.text("#chip")); ok("and so does the sentence under it", "The parts slide on each other at “Bolts”" in W.text("#readout"), W.text("#tree")[:300])
            W.p.locator("#chip").click(); ok("its card starts with the sliding and says that the part is too weak as well", W.until("/slide on each other[\\s\\S]*Against the sliding[\\s\\S]*too weak as well/i.test(document.querySelector('#pop')?.innerText)", 5), W.js("document.querySelector('#pop')?.innerText")); W.shot("both-top"); W.p.keyboard.press("Escape")
            W.p.locator("#tree .rb", has=W.p.get_by_text("Bolts", exact=True)).first.click(); ok("the bolts: 35 % counts as lost, with all of it the number is the other one", W.until("/35 % of the clamp force counts as lost\\. At full preload: 1\\.1\\d against sliding/.test(document.querySelector('#item').innerText)", 5), W.text("#item")); W.shot("both-bolts")
            W.p.locator("#tree .rb[data-do^='select:rx/conn/']").first.click(); ok("the faces: with all of the tightening, and which one is judged", W.until(f"/At full preload\\. “Bolts” is judged with 35 % lost: {n}/.test(document.querySelector('#item').innerText)", 5), W.text("#item")); W.shot("both-faces"); W.end()
    finally: C.stop()


def unclear():
    """A block beside both plates touches each of them, so the bolt could press the plates together straight or by way of the block. The app cannot tell, and the result and the report say so in one sentence; the verdict stays that of the stress."""
    from test_studio_page import Con, sync_playwright
    from test_studio_results import Walk, block
    C = Con()
    try:
        with sync_playwright() as pw:
            s = plates(900, False); side, y = {"body": "SIDE"}, {"plane": {"axis": "y", "at": 30}}; s["mating_parts"].append({"name": "SIDE", "solid": 3, "material": STEEL}); s["regions"].update(LOWS=y, UPS={**y, "body": "SOLID_2"}, SIDE1={**y, **side}, FAR={"plane": {"axis": "y", "at": 40}, **side}); s["bcs"].append({"region": "FAR", "dofs": [1, 2, 3]})
            s["connections"] += [{"name": n, "type": "contact", "a": a, "b": "SIDE1", "friction": 0.2} for n, a in (("Side low", "LOWS"), ("Side up", "UPS"))]
            block(C, "unclear", PLATES.replace("box(30, 8)]", "box(30, 8), Pos(35, 30, 0) * Box(20, 10, 16, align=(Align.MIN, Align.MIN, Align.MIN))]"), **{k: v for k, v in s.items() if k not in ("part", "analysis", "material", "mesh")}, criteria={"sf_required": 1.5, "stress_probe": "vm_max"}); W = Walk(C, pw, "unclear"); W.btn("Results", "#top"); ok("checked", W.check(), W.js("studio.verdict()"))
            j = W.js("studio.S.b.results?.joints") or {}; ok("the plates are not judged, and nothing else is called unchecked", [x["contacts"] for x in j.get("unchecked", [])] == [["Plates"]] and not j.get("grips"), j); say = re.compile(r"Not checked: whether .+ and .+ slide or come apart\. It is unclear which bolt presses them; add a bolt check with their contact\.")
            ok("the result says so once above and once in the list, with no number beside it", len(say.findall(W.text("#readout"))) == 1 and len(say.findall(W.text("#tree"))) == 1 and "Plates" not in re.split("against sliding", W.text("#tree"), flags=re.I)[1].split("Support forces")[0], (W.text("#readout"), W.text("#tree"))); print("     ", say.findall(W.text("#readout"))); W.shot("slip-unclear")
            d = C.req("GET", "/api/parts/unclear/report"); d = d[1] if isinstance(d, tuple) else d; ok("and so does the report", len([t for t in d["sure"] if say.search(t)]) == 1, d["sure"]); W.end()
    finally: C.stop()


if __name__ == "__main__":
    from test_studio_page import sync_playwright; pages = ["page", "both", "unclear"] if sync_playwright else []  # CI runs these three in a job of their own, with Playwright
    for k in sys.argv[1:] or ["rules", "engine", *pages]: globals()[k]()
    print(f"\n{len(FAIL)} failed" if FAIL else "\nall passed"); sys.exit(bool(FAIL))
