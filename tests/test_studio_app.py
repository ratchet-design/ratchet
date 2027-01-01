"""The parts list and what surrounds a part in Studio, clicked in a real browser: pictures, parts from outside, settings, the guide, notes.
Run from app/ with a Python that has Playwright and chromium: python tests/test_studio_app.py [part of a section's name ...]
SHOTS=<folder> also saves a picture after each step, in both sizes and both themes."""
import json, os, re, shutil, sys, time, urllib.request
from pathlib import Path
import test_studio_page as T
from test_studio_page import HERE, Page, ok

SHOTS = os.environ.get("SHOTS"); SECTIONS = []
def section(f): SECTIONS.append(f); return f


def shot(P, name):
    if not SHOTS: return
    Path(SHOTS).mkdir(parents=True, exist_ok=True)
    for w, h in ((1440, 900), (1100, 700)):
        P.p.set_viewport_size({"width": w, "height": h})
        for m in ("dark", "light"): P.js(f"document.documentElement.dataset.theme = '{m}'; window.studio?.act.onTheme?.()"); time.sleep(.35); P.p.screenshot(path=str(Path(SHOTS) / f"{name}-{w}x{h}-{m}.png"), timeout=120000)   # slow while the solver runs
    P.js("document.documentElement.dataset.theme = 'dark'; window.studio?.act.onTheme?.()"); P.p.set_viewport_size({"width": 1440, "height": 900}); time.sleep(.2)


def give(C, name, src="parts"):
    """A part from the folder of examples, as if it had always been there."""
    d = C.parts / name; shutil.copytree(HERE / "parts" / name if src == "parts" else HERE / src, d); return d


@section
def no_shape(C, pw):
    """A part that has only a brief, as an AI may start one: its page opens and offers no result."""
    give(C, "cantilever-01"); P = Page(pw, C.url + "/studio.html?part=cantilever-01"); P.until("window.studio?.S.b", 20); time.sleep(2); shot(P, "0-no-shape")
    ok("a part without a shape opens, with no checked result on it", not P.bad and ("SF" not in P.text("#chip") or "~" in P.text("#chip")), (P.bad, P.text("body")[:900])); print("     page:", P.text("body").replace("\n", " | ")[:900]); P.b.close()


@section
def list_pictures(C, pw):
    give(C, "frame-truss"); give(C, "demo", "console/fixtures/demo-part"); give(C, "cantilever-01"); P = Page(pw, C.url + "/parts.html"); row = lambda t: P.p.locator("tr.p", has_text=t)
    ok("a part with only an id reads as words", P.until("[...document.querySelectorAll('.plist .n a')].some((a) => a.title === 'Frame truss')", 10), P.text("#list")); ok("no raw id in the list", "frame-truss" not in P.text("#list"), P.text("#list"))
    ok("the solid and the frame have a picture", P.until("[...document.querySelectorAll('.plist .n img')].filter((i) => i.complete && i.naturalWidth === 112).length === 2", 20), P.js("[...document.querySelectorAll('.plist .n img')].map((i) => [i.src, i.naturalWidth])"))
    ok("a part without a shape keeps the empty square", row("Cantilever").locator(".nopic").count() == 1); ok("the picture is kept with the part", (C.parts / "demo" / ".console" / "picture.png").is_file())
    pic = "[...document.querySelectorAll('.plist .n a')].find((a) => /=demo(&|$)/.test(a.href)).querySelector('img').src"; old = P.js(pic); os.utime(C.parts / "demo" / "viz" / "cad.json", (time.time() + 5,) * 2); ok("a new drawing gives a new picture", P.until(f"{pic} !== '{old}'", 12))
    shot(P, "1-list"); row("Frame truss").locator("a").click(); ok("the part's page has the same name", P.until("window.studio?.S.b && document.querySelector('#top').innerText.includes('Frame truss')", 20), P.text("#top")); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def main_numbers(C, pw):
    """The number of a row on the start page is the one in the results file: a stress check, the same one with no strength to judge it by, a heat check. No result: no number."""
    made = {n: C.req("POST", f"/api/examples/{n}", {})["part"] for n in ("beam-tip-force", "cooling-fin", "beam-vibration")}; R = {}
    for n in ("beam-tip-force", "cooling-fin"):
        r = T.testkit.run("engine.py", C.parts / made[n], "full", env={"ENGINE_LOCK": str(C.tmp / "test.lock"), "RATCHET_EXTERNAL_SOLVER": "off"}, timeout=600); f = C.parts / made[n] / "results.json"
        if not ok(f"{n} was checked", f.is_file(), (r.stdout + r.stderr)[-600:]): return
        R[n] = json.loads(f.read_text(encoding="utf-8"))
    open_ = {**R["beam-tip-force"], "sf": None, "sf_missing": True}; shutil.copytree(C.parts / made["beam-tip-force"], C.parts / "no-strength"); (C.parts / "no-strength" / "results.json").write_text(json.dumps(open_), encoding="utf-8")
    rows = {p["part"]: p for p in C.req("GET", "/api/parts")}; stress = R["beam-tip-force"]["levels"]["fine"]["probes"]["vm_max"]; heat = R["cooling-fin"]["levels"]["fine"]["temperature"]["value"]; sf = R["beam-tip-force"]["sf"]["value"]
    ok("a result with a factor has no second number", rows[made["beam-tip-force"]]["main"] is None and rows[made["beam-tip-force"]]["sf"] == sf, rows[made["beam-tip-force"]])
    ok("the highest stress is the one of the results file", rows["no-strength"]["main"] == {"what": "Highest stress", "kind": "stress", "value": stress}, rows["no-strength"]["main"])
    ok("the highest temperature is the one of the results file", rows[made["cooling-fin"]]["main"] == {"what": "Highest temperature", "kind": "temp", "value": heat}, rows[made["cooling-fin"]]["main"]); ok("a part without a result has none", rows[made["beam-vibration"]]["main"] is None, rows[made["beam-vibration"]]["main"])
    P = Page(pw, C.url + "/parts.html"); P.until("document.querySelectorAll('.plist tr.p').length === 4", 15); cell = lambda part: P.js(f"[...document.querySelectorAll('.plist tr.p')].find((r) => new URL(r.querySelector('.n a').href).searchParams.get('part') === '{part}').querySelector('.r').innerText.replace(/\\s+/g, ' ').trim()")
    for name, part, want in (("the stress check", made["beam-tip-force"], f"SF {sf:.2f} Pass"), ("the stress check with no strength", "no-strength", f"{stress:.1f} MPa Checked"), ("the heat check", made["cooling-fin"], f"{heat:.1f} °C Checked"), ("the part without a result", made["beam-vibration"], "Not checked")):
        ok(f"{name} reads {want}", cell(part) == want, cell(part))
    ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def cut_off(C, pw):
    """A run whose process is gone, as after a power cut: the record says running, nothing answers for it."""
    d = give(C, "demo", "console/fixtures/demo-part"); (d / ".console").mkdir(exist_ok=True); (d / ".console" / "solve.json").write_text(json.dumps({"state": "running", "mode": "full", "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "run": {"pid": 999999, "born": 1}, "app": {"pid": 999999, "born": 1}}))
    P = Page(pw, C.url + "/parts.html"); ok("the list says it", P.until("document.querySelector('#list')?.innerText.includes('Check interrupted')", 15), P.text("#list")); P.p.locator("tr.p a").first.click()
    ok("the page says the last check was interrupted", P.until("document.querySelector('#bar')?.innerText.includes('The last check was interrupted.')", 20), P.text("#bar")); ok("the result before it stays, with its own word", "Check failed" not in P.text("#chip") and "SF" in P.text("#chip"), P.text("#chip")); shot(P, "2-interrupted")
    P.p.get_by_role("button", name="Hide", exact=True).click(); ok("Hide takes it away", P.until("!document.querySelector('#bar').innerText.includes('interrupted')", 5)); P.js("localStorage.clear()"); P.p.reload(); P.until("document.querySelector('#bar')?.innerText.includes('interrupted')", 20)
    P.p.get_by_role("button", name="Check again", exact=True).click(); ok("Check again starts one", P.until("studio.S.checking", 10)); P.js("studio.act.stopCheck()"); P.until("!studio.S.checking", 20)
    ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def failed_check(C, pw):
    """A check that failed says why in one sentence, without the tags, file names and bars of the solver's own text."""
    d = give(C, "demo", "console/fixtures/demo-part"); (d / ".console").mkdir(exist_ok=True); now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (d / ".console" / "solve.json").write_text(json.dumps({"state": "failed", "mode": "full", "at": now, "end": now, "msg": "Solver or mesher failed: [mesh] 3 faces of part.step could not be meshed | see died_part.py | ERROR: Invalid boundary mesh (overlapping facets) on surface 2 surface 2"}))
    (d / "results.json").unlink(); P = Page(pw, C.url + "/studio.html?part=demo"); ok("the check failed", P.until("document.querySelector('#chip')?.innerText.includes('Check failed')", 30), P.text("#chip")); P.p.locator("#chip").click()
    P.until("document.querySelector('.menu.why')", 5); t = P.text(".menu.why"); ok("the reason is a sentence, not the solver's text", "could not be meshed" in t and not re.search(r"\[|\||\.py|\.step", t), t); ok("it says what to do next", "Face 2 crosses itself" in t and "repair the shape" in t, t); P.p.locator(".menu.why summary").click(); ok("the solver's own message is one click away", "died_part.py" in P.text(".menu.why pre"), P.text(".menu.why")); P.p.locator(".menu.why").get_by_role("button", name="Show face 2").click(); ok("the face at fault is picked", P.until("studio.S.face?.face === 2", 5), P.js("studio.S.face")); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def two_windows(C, pw):
    d = give(C, "demo", "console/fixtures/demo-part"); url = C.url + "/studio.html?part=demo"; A, B = Page(pw, url), Page(pw, url); F = lambda: json.loads((d / "setup.json").read_text())["loads"][0]["vector"]
    def edit(P, v, enter=True):
        P.until("window.studio?.S.b && studio.S.M", 30); P.p.locator("#top").get_by_role("button", name="Setup", exact=True).click(); P.until("document.querySelector('#tree .row')", 5); P.js("!!document.querySelector('#item input')") or P.p.locator("#tree [data-do^='select:load/']").first.click(); i = P.p.locator("#item input[data-change^='vsize']").first; i.fill(str(v)); i.press("Enter" if enter else "Tab"); time.sleep(.3)
    n0 = F(); edit(A, 700, enter=False); ok("the first window has an edit that is not saved", A.js("!!studio.S.draft"), A.text("#item")); edit(B, 900); apply = lambda P: P.p.locator("#item").get_by_role("button", name="Apply", exact=True).click()
    B.until("!studio.S.draft", 4) or apply(B)
    ok("the second window saves", B.until("!studio.S.draft && !studio.S.saving", 15) and F() != n0, F()); there = F(); A.until("studio.S.b.setup_key === '%s'" % B.js("studio.S.b.setup_key"), 15); apply(A)
    ok("both are shown, nothing is written", A.until("document.querySelector('.clash')", 15) and F() == there and "900" in A.text(".clash") and "700" in A.text(".clash"), A.text("#bar") + str(F())); shot(A, "2-two-windows")
    A.p.get_by_role("button", name="Keep the other", exact=True).click(); ok("the other one stays", A.until("!document.querySelector('.clash') && !studio.S.draft", 10) and F() == there, F())
    edit(A, 650, enter=False); edit(B, 910)
    B.until("!studio.S.draft", 4) or apply(B)
    B.until("!studio.S.draft && !studio.S.saving", 15); apply(A); A.until("document.querySelector('.clash')", 15); A.p.get_by_role("button", name="Keep mine", exact=True).click(); ok("mine is saved over it", A.until("!document.querySelector('.clash') && !studio.S.draft && !studio.S.saving", 15) and any(abs(abs(x) - 650) < 1 for x in F()), F())
    ok("a save with no other window asks nothing", (edit(A, 640), A.until("!studio.S.draft", 4) or apply(A), A.until("!studio.S.draft && !studio.S.saving", 15), not A.js("!!studio.S.clash"))[-1], A.text("#bar")); bad = [x for x in A.bad + B.bad if " 412 " not in x]; ok("no error on the pages", not bad, bad); A.b.close(); B.b.close()


@section
def outside_parts(C, pw):
    """A part zip whose CAD script waits for the click, Duplicate, the rough time of the first check, files that are refused."""
    d = give(C, "demo", "console/fixtures/demo-part"); (d / "cad" / "part.py").write_text("open('ran.txt', 'w').write('ran')\nfrom build123d import Box\npart = Box(20, 10, 5)\n"); shutil.copy(HERE / "console/static/sample-block.step", d / "cad" / "part.step")
    zf = C.tmp / "demo.zip"; zf.write_bytes(urllib.request.urlopen(C.url + "/api/parts/demo/deliverable.zip", timeout=60).read()); P = Page(pw, C.url + "/parts.html"); P.until("document.querySelector('.plist')", 15)
    def give_file(button, path):
        with P.p.expect_file_chooser() as fc: P.p.get_by_role("button", name=button).click()
        fc.value.set_files(str(path))
    woke = []; P.p.on("response", lambda r: "/api/live/wake" in r.url and woke.append(r.status))  # the live worker loads while the user still looks for the file
    stl = C.tmp / "bracket.stl"; stl.write_text("solid a\nendsolid a\n"); give_file("Open file", stl); ok("a mesh file gets the server's sentence", P.until("document.querySelector('#say').innerText.includes('triangle mesh')", 15), P.text("#say"))
    ok("an open file picker loads the live worker, once", woke == [200], woke)
    drag = "(n, el) => { const t = new DataTransfer(); t.items.add(new File(['x'], 'a.step')); el.dispatchEvent(new DragEvent(n, { bubbles: true, cancelable: true, dataTransfer: t })); }"
    P.js(f"(() => {{ const d = {drag}, a = document.body, b = document.querySelector('#list'); d('dragenter', a); d('dragenter', b); d('dragleave', a); d('dragenter', a); d('dragleave', b); d('dragleave', a); }})()"); P.p.wait_for_timeout(500); ok("a file dragged over the page does too, once per drag", woke == [200, 200], woke)
    bad = C.tmp / "bad.zip"; bad.write_bytes(b"hello"); give_file("Open file", bad); ok("a file that is no zip is refused in one sentence", P.until("document.querySelector('#say').innerText.includes('not a zip')", 15), P.text("#say"))
    P.p.locator("tr.p").first.hover(); P.p.get_by_role("button", name="Duplicate").first.click(); ok("Duplicate puts a copy in the list", P.until("document.querySelectorAll('tr.p').length === 2 && document.querySelector('#list').innerText.includes('(copy)')", 15), P.text("#list")); shot(P, "3-list")
    own = {f: f.stat().st_mtime_ns for f in C.tmp.rglob("ran.txt")}  # the user's own part may run its script: its zip builds a shape older than the script
    give_file("Open file", zf); ok("the zip opens as a part", P.until("location.search === '?part=demo-2' && window.studio?.S.b", 30), P.js("location.href")); ok("the yellow line asks before its script runs", P.until("document.querySelector('#bar')?.innerText.includes('CAD script of its own')", 10), P.text("#bar"))
    ok("the 3D view comes from the STEP file", P.until("studio.S.M?.bodies?.length > 0", 90), P.js("JSON.stringify(studio.S.b.step_export)")); ok("the results came along", P.js("!!studio.S.b.results")); new = C.parts / "demo-2"
    shot(P, "3-script"); now = {f: f.stat().st_mtime_ns for f in C.tmp.rglob("ran.txt")}; ok("nothing ran the script", now == own and not any(new in f.parents for f in now) and not (new / "cad" / "part.py").exists(), (own, now, (new / "cad" / "part.py").exists())); P.p.get_by_role("button", name="Allow the script", exact=True).click(); ok("the click allows it", P.until("!studio.S.b.script_held && !document.querySelector('#bar')?.innerText.includes('script of its own')", 10) and (new / "cad" / "part.py").is_file())
    P.p.locator("#top .more").click(); P.p.get_by_role("menuitem", name="Duplicate", exact=True).click(); ok("Duplicate from the part's menu opens the copy", P.until("location.search === '?part=demo-2-copy'", 20), P.js("location.href")); C.req("POST", "/api/examples/rocker-arm", {}); P.p.goto(C.url + "/studio.html?part=rocker-arm"); ok("a short first check gets no time: none was timed here", P.until("!!studio.S.b?.setup && studio.S.pid === 'rocker-arm'", 20) and P.js("!studio.S.b.estimate && !document.querySelector('#top .est')"), P.text("#top")); P.p.locator("#chip").click(); ok("nor is one said a click away", P.until("!!document.querySelector('#pop')?.innerText", 5) and "Estimate: about" not in P.text("#pop"), P.text("#pop"))
    bad = [x for x in P.bad if " 400 " not in x]; ok("no error on the page", not bad, bad); P.b.close()


@section
def settings_page(C, pw):
    d = give(C, "demo", "console/fixtures/demo-part"); (d / "fea" / "fine").mkdir(parents=True, exist_ok=True); (d / "fea" / "fine" / "job.frd").write_bytes(bytes(3_000_000)); P = Page(pw, C.url + "/studio.html?part=demo"); P.until("window.studio?.S.M", 30); kept = lambda: json.loads((C.tmp / "settings.json").read_text())
    P.p.locator("#top .more").click(); P.p.get_by_role("menuitem", name="Settings", exact=True).click(); ok("the menu opens the settings", P.until("document.querySelector('#cores') && document.querySelector('[data-do=every]') && document.querySelector('#rep')", 15), P.text("main")); shot(P, "3-settings")
    ok("the commands that connect an AI have this Ratchet's own address", P.until("/claude mcp add --scope user --transport http ratchet http.+[/]mcp/.test(document.querySelector('#ai')?.innerText)", 10), P.text("#ai")); P.p.get_by_role("button", name="Claude Desktop", exact=True).click(); ok("another AI has its own command", P.until("document.querySelector('#ai-desktop')?.textContent.includes('mcp-stdio') && !document.querySelector('#ai-claude')", 5), P.text("#ai")); P.p.locator("#find").fill("cpu"); ok("the search finds a setting by another name", P.until("!document.querySelector('#runs').hidden && document.querySelector('#look').hidden", 5)); P.p.locator("#find").fill(""); P.p.locator("#ai .btn").first.click(); ok("Copy says so", P.until("/Copied|Ctrl/.test(document.querySelector('#say').innerText)", 5), P.text("#say"))
    P.p.locator("#cores").fill("2"); P.p.keyboard.press("Enter"); ok("a number is saved", P.until("document.querySelector('#say').innerText.includes('Saved')", 5) and kept()["cores"] == 2, P.text("#say")); P.p.locator("#cores").fill("900"); P.p.keyboard.press("Enter"); ok("a wrong one says why, beside the field", P.until("document.querySelector('#cores-why').innerText.length > 10", 5) and kept()["cores"] == 2, P.text("#cores-why"))
    P.p.locator("#notice").uncheck(); P.p.get_by_role("button", name="Light", exact=True).click(); P.p.get_by_role("button", name="in, lbf, psi").click(); P.until("document.querySelector('[data-do=\"units:ips\"]').ariaPressed === 'true' && document.querySelector('#say').innerText.includes('Saved')", 5); ok("switch, theme and units are saved", kept().get("notice") is False and kept().get("theme") == "light" and kept().get("units") == "inch_psi", kept())
    P.p.get_by_role("button", name="Show each part").click(); ok("the size of the part is shown", "MB" in P.text(".sizes"), P.text(".sizes")); P.p.locator(".sizes .btn").first.click(); ok("Free frees it", P.until("document.querySelector('#say').innerText.includes('freed')", 10) and not (d / "fea" / "fine" / "job.frd").exists(), P.text("#say"))
    ok("About names the version and the programs", "Version" in P.text("#about") and "other programs" in P.text("#about"), P.text("#about")); ok("the report can be read before it is copied", len(P.js("document.querySelector('#rep').value")) > 100); P.p.get_by_role("link", name="Back to the part").click(); ok("back to the part, in the new look", P.until("window.studio?.S.M && document.documentElement.dataset.theme === 'light'", 20))
    Q = Page(pw, C.url + "/studio.html?part=demo"); ok("another browser starts with the same theme and units", Q.until("window.studio?.S.b && document.documentElement.dataset.theme === 'light' && localStorage.getItem('loop-units') === 'ips'", 20)); ok("no error on the pages", not [x for x in P.bad if " 400 " not in x] and not Q.bad, (P.bad, Q.bad)); P.b.close(); Q.b.close()


def rocker(C, pw):
    C.req("POST", "/api/examples/rocker-arm", {}); P = Page(pw, C.url + "/studio.html?part=rocker-arm"); assert P.until("window.studio?.S.M && studio.S.sees === 'live' && studio.S.rows.length", 90), P.js("window.studio ? JSON.stringify([!!studio.S.M, studio.S.sees, studio.S.rows.length, studio.S.failed, studio.S.waiting, studio.S.toast]) : document.body.innerText.slice(0, 300)"); return P


@section
def first_steps(C, pw):
    """A fresh install: the list offers the example, four steps on the real page, then never again except from the menu."""
    P = Page(pw, C.url + "/parts.html", (1280, 800)); ok("the empty list offers the steps", P.until("document.querySelector('#list').innerText.includes('four short steps')", 15), P.text("#list")); shot(P, "5-empty"); P.p.get_by_role("button", name="Open the example").click()
    bar = lambda t, s=15: P.until(f"document.querySelector('.guide')?.innerText.includes('{t}')", s); ok("the example opens with step 1", bar("1 of 4", 90), P.text("#bar")); P.until("studio.S.M && studio.S.rows.length", 90); time.sleep(.6); shot(P, "5-turn")
    P.until("!document.querySelector('#legend').hidden", 90); time.sleep(.6); right = P.js("(() => { const v = studio.viewer, L = document.querySelector('#legend').getBoundingClientRect(), g = document.querySelector('#gl').getBoundingClientRect(); let m = 0; for (const b of studio.S.M.bodies) for (let i = 0; i < b.pos.length; i += 3) m = Math.max(m, g.left + v.project([b.pos[i], b.pos[i + 1], b.pos[i + 2]])[0]); return [m, L.left]; })()"); ok("the part ends before the colour scale", right[0] < right[1], right); shot(P, "5-scale")
    P.js("studio.act.openTerm()"); time.sleep(.6); high = P.js("document.querySelector('.guide').getBoundingClientRect().height"); shot(P, "5-terminal"); ok("the step has two lines at most beside the terminal", high < 60, high); P.js("studio.act.openTerm()"); time.sleep(.4)
    P.js("studio.S.term.state = 'running'"); P.p.locator("#docbtn").click(); P.p.locator("#pop a[href^='/studio.html']").first.click(); time.sleep(1); ok("a program in the terminal is not ended without a question", P.js("studio.S.term.state") == "running" and "Leaving this page ends it" in P.text("body") and P.p.get_by_role("button", name="Leave", exact=True).is_visible(), P.text("#bar")); shot(P, "5-leave"); P.js("studio.S.term.state = 'idle'; studio.S.pop = null; studio.act.say('')"); time.sleep(.3)
    b = P.p.locator("#gl").bounding_box(); x, y = b["x"] + b["width"] * .5, b["y"] + b["height"] * .85; P.p.mouse.move(x, y); P.p.mouse.down(); P.p.mouse.move(x + 90, y - 20, steps=6); P.p.mouse.up(); ok("turning the part is step 1", bar("2 of 4"), P.text("#bar"))
    P.p.get_by_role("button", name="Setup", exact=True).click(); P.p.locator("#tree [data-do^='select:load/']").first.click(); ok("a load of the list is step 2", bar("3 of 4"), P.text("#bar")); shot(P, "5-check"); P.p.get_by_role("button", name="Check", exact=True).click(); ok("the check is step 3", bar("4 of 4", 400), P.text("#bar"))
    ok("step 4 reads the number", re.search(r"safety factor is \d\.\d\d, and 1.50", P.text("#bar")), P.text("#bar")); shot(P, "5-read"); P.p.get_by_role("button", name="Done", exact=True).click(); ok("Done ends it", P.until("!document.querySelector('.guide')", 5))
    P.until("fetch('/api/settings').then((r) => r.json()).then((d) => d.settings.guide_done.value)", 5); P.p.reload(); P.until("window.studio?.S.M", 60); time.sleep(1); ok("it does not come back", not P.js("document.querySelector('.guide')")); P.p.locator("#top .more").click(); P.p.get_by_role("menuitem", name="First steps").click(); ok("the menu brings it back", bar("1 of 4", 5)); P.p.get_by_role("button", name="Skip", exact=True).click(); ok("Skip ends it", P.until("!document.querySelector('.guide')", 5))
    ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def chart_size(C, pw):
    P = rocker(C, pw); P.until("studio.S.sees === 'refined'", 60); go = lambda n: P.p.get_by_role("button", name=n, exact=True).click(); dims = "JSON.stringify(studio.S.dims)"; was, live = P.js(dims), (C.parts / "rocker-arm" / ".mcp" / "live.bin").read_bytes()
    if not P.js("studio.S.advanced"): P.js("studio.act.toggle('advanced')")
    P.js("studio.act.findAny()"); P.p.keyboard.type("graph"); ok("the search finds the chart by another word", P.until("document.querySelector('#pop').innerText.includes('Chart over a size')", 5), P.text("#pop")); P.p.keyboard.press("Escape")
    X = P.js("""import('/studio/ui/sizes.js').then(({ bends: b }) => { const f = (...y) => b(y.map((sf, v) => ({ v, sf })), 1.5); return [f(1, 1.2, 1.8, 2), f(2, 3), f(1, 1.1), f(2, 1.8, 1.2, 1), f(1, 1.6, 1.3, 2), f(1.4, 1.2, 1.7, 1.9), f(1, 1.8, 1.6)]; })""")
    ok("a curve that goes one way at the needed factor, and one that does not", X == [False] * 4 + [True] * 3, X)
    n0 = P.js("studio.S.rows[1].name"); P.p.locator("#dims .dim").nth(1).hover(); P.p.locator(f"[data-do='chartOf:{n0}']").click(); ok("a dimension offers its chart", P.until(f"document.querySelector('#chart-dim')?.value === '{n0}'", 5), P.text("#item"))
    i = P.p.locator(f"[id='chartTo-{n0}-0']"); i.click(); P.p.keyboard.type("4"); ok("the first click into a number selects all of it", i.input_value() == "4", i.input_value()); P.p.keyboard.press("Escape"); P.js("studio.act.chartOf(studio.S.rows[0].name)"); time.sleep(.4); shot(P, "4-before")
    top = lambda: P.p.locator("#item footer .btn").first.bounding_box()["y"]; y0 = top(); go("Draw"); ok("the chart draws seven sizes", P.until("studio.S.chart.pts.length === 7 && !studio.S.chart.busy", 90), P.text("#item")); C2 = P.js("studio.S.chart.pts")
    ok("each size has a safety factor and a weight", all(p["sf"] and p["kg"] for p in C2 if not p.get("why")) and len({p["kg"] for p in C2}) > 3, C2); ok("the part and its picture stay as they are", P.js(dims) == was and (C.parts / "rocker-arm" / ".mcp" / "live.bin").read_bytes() == live)
    ok("the button stays where it was", abs(top() - y0) < 2, [y0, top()]); ok("every point has its value, and the needed factor a sentence", P.js("document.querySelectorAll('.chart svg:first-child text[text-anchor=middle]').length") == len([p for p in C2 if p["sf"]]) and re.search(r"[Hh]olds|sure to hold|goes up and down", P.text("#chart-at")), P.text("#item"))
    b = P.js("(() => { const q = (s) => document.querySelector(s).getBoundingClientRect(); return [q('.chart svg').bottom, q('#readout').top]; })()"); ok("the curve is seen without a scroll", b[0] <= b[1] + 1, b)
    shot(P, "4-chart"); P.p.locator(".chart circle").nth(1).click(); ok("a click on a point uses that size", P.until(f"Math.abs(studio.S.dims[studio.S.chart.dim] - {C2[1]['v']}) < 1e-6 && studio.S.events.size", 20), P.js(dims)); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def chart_named_size(C, pw):
    """A strap with a hole, pulled: the largest hole the chart names passes a check, before any check (the quick value alone) and after one (corrected by it)."""
    d = C.parts / "strap"; [(d / x).mkdir(parents=True) for x in ("cad", "inputs", ".mcp")]; pl = lambda at: {"plane": {"axis": "x", "at": at}}
    (d / "cad" / "part.py").write_text("""import json, os
from build123d import *
DIMS = [{"name": "d", "label": "Hole", "value": 20, "min": 8, "max": 28, "step": 0.1}]
P = {x["name"]: x["value"] for x in DIMS}
f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params.json")
if os.path.exists(f): P.update(json.load(open(f)))
part = Pos(100, 20, 4) * (Box(200, 40, 8) - Cylinder(P["d"] / 2, 8))
""", encoding="utf-8"); (d / "brief.json").write_text(json.dumps({"part": "strap", "title": "Strap", "objective": "analysis"}), encoding="utf-8")
    (d / "setup.json").write_text(json.dumps({"analysis": "static", "material": {"name": "Steel 4130", "E_MPa": 205000, "nu": 0.29, "yield_MPa": 435, "Sut_MPa": 670, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 6.8, "refine": 1.5}, "convergence": {"probes": ["vm_max"], "tol_pct": 2},
        "regions": {"A": pl(0), "B": pl(200)}, "bcs": [{"region": "A", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "B", "vector": [20000, 0, 0]}], "probes": {"vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm_max", "sf_required": 1.5}}), encoding="utf-8")
    P = Page(pw, C.url + "/studio.html?part=strap"); ok("the strap is open", P.until("window.studio?.S.M && studio.S.rows.length", 90), P.text("body")[:600]); P.js("studio.S.advanced || studio.act.toggle('advanced')"); go = lambda n: P.p.get_by_role("button", name=n, exact=True).click()
    def named(word):
        P.js("studio.S.sel === 'chart' || studio.act.select('chart')"); go("Draw again" if P.js("!!studio.S.chart?.pts.length") else "Draw"); ok("the chart is drawn", P.until("studio.S.chart.pts.length === 7 && !studio.S.chart.busy", 90), P.text("#item")); t = P.text("#item"); sf = [round(p["sf"], 3) for p in P.js("studio.S.chart.pts")]; m = re.search(r"Holds up to ([\d.]+) mm", t); print("     ", word, sf, m and m[0], "factor", P.js("studio.S.chart.by"))
        ok(f"it says: {word}", word in t, t); ok("the curve runs one way", sf == sorted(sf, reverse=True), sf); ok("it names a size", bool(m), t); return float(m[1])
    for word in ("Quick values, not checked.", "Quick values, corrected by the last check."):
        v = named(word); P.js(f"studio.act.setDim('d', {v})"); ok("the named size is taken", P.until(f"Math.abs(studio.S.dims.d - {v}) < 1e-6 && !studio.S.waiting", 40), P.js("[studio.S.dims, studio.S.sees]")); P.js("studio.act.check()"); P.until("studio.S.checking", 10)
        ok("a check passes it", P.until("!studio.S.checking && studio.S.checked && !studio.S.waiting", 90) and P.js("studio.S.b.results.sf.value") >= 1.5, P.text("#chip")); print("      checked at", v, "mm:", P.js("studio.S.b.results.sf.value"))
    ok("within 5 % of the largest that holds, 21.3 mm", 20.2 <= v <= 21.5, v); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def find_lightest(C, pw):
    P = rocker(C, pw); go = lambda n: P.p.locator("#item").get_by_role("button", name=n, exact=True).click(); dims = "JSON.stringify(studio.S.dims)"; was = P.js(dims)
    P.js("studio.act.toggle('advanced')") if not P.js("studio.S.advanced") else None; P.p.locator("#left").get_by_text("Make it lighter").click(); go("Check this shape first"); ok("the shape is checked", P.until("studio.S.b.results && !studio.S.checking && document.querySelector('.may')", 240), P.text("#item"))
    ok("nothing ticked: Start is grey and the card says what to do", P.p.locator("#item").get_by_role("button", name="Start", exact=True).is_disabled() and "Tick a size" in P.text("#item"), P.text("#item")); name = P.js("studio.S.rows[0].name"); P.p.locator(f"#may-{name}").check(); lo = P.p.locator(f"[id='mayTo-{name}-0']"); lo.fill("99999"); lo.press("Enter")
    ok("a range outside the dimension is refused", P.until("document.querySelector('#item .no')?.innerText.includes('goes from')", 5), P.text("#item")); shot(P, "4-lightest"); P.p.locator(f"#may-{name}").uncheck(); P.p.locator(f"#may-{name}").check(); go("Start")
    P.js("(() => { const el = document.querySelector('#bar'); window.barSaid = ''; new MutationObserver(() => window.barSaid += el.innerText + '|').observe(el, { childList: true, subtree: true, characterData: true }); })()")
    ok("the search says what it tries", P.until("studio.S.checking?.label?.includes('Trying design')", 90), P.js("studio.S.checking")); shot(P, "4-searching")
    ok("it finds a part that holds", P.until("!studio.S.checking && document.querySelector('#item dl')", 900), P.text("#item")); R = json.loads((C.parts / "rocker-arm" / "optimize" / "size.json").read_text(encoding="utf-8")); ok("confirmed by the full check", R["status"] == "confirmed" and P.js("studio.S.checked") is not None, R["status"]); b = R["best"]["params"][name]; ok("the size is one that can be bought", b == P.js(f"JSON.parse({was!r})['{name}']") or b in (R["constraints"] and json.loads((C.parts / "rocker-arm" / "setup.json").read_text(encoding="utf-8"))["optimize"]["round"][name]), R["best"]["params"]); ok("the tried shapes can be clicked", P.p.locator("#item circle[data-do^=mayUse]").count() > 2, P.text("#item"))
    ok("the top bar says it too, and nothing waits any more", P.until("/Pass/.test(document.querySelector('#chip')?.innerText) && !studio.S.waiting && !studio.S.ai.moving", 75), [P.text("#chip"), P.js("[studio.S.waiting, studio.S.ai.moving, studio.S.checked]")]); ok("its own change is not called one from outside", "outside Ratchet" not in P.js("window.barSaid") + P.text("#bar"), P.js("window.barSaid")); ok("History gives its number, not a wait", P.until("document.querySelector('#hist').innerText.includes('Result of the optimization') && !/\\bsolving\\b/.test(document.querySelector('#hist').innerText)", 5), P.text("#hist"))
    shot(P, "4-found"); P.p.keyboard.press("Control+z"); ok("Undo brings the sizes back", P.until(f"{dims} === '{was}'", 20), P.js(dims)); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def notes(C, pw):
    """A note on a face in three kinds and as a free question, a mark of the AI, a question of the AI as a card on its face."""
    d = give(C, "demo", "console/fixtures/demo-part"); [f.unlink() for x in ("questions", "answers", "notes") for f in (d / x).glob("*.json")]; note = lambda: [json.loads(f.read_text(encoding="utf-8")) for f in sorted((d / "notes").glob("n-*.json"))]
    sys.path.insert(0, str(HERE)); import studio
    P = Page(pw, C.url + "/studio.html?part=demo"); P.until("window.studio?.S.b && studio.S.M", 30); btn = lambda n, at="#ai": P.p.locator(at).get_by_role("button", name=n, exact=True)
    P.js("studio.S.face = {face: 6, body: studio.S.M.bodies[0].id}; studio.act.askAbout()"); ok("the box offers three kinds", P.until("document.querySelectorAll('#ai .kinds button').length === 3", 5), P.text("#ai")); P.p.fill("#askt", "The cover sits here."); btn("Keep this space free").click()
    ok("the words stay when a kind is picked", P.until("document.querySelector('.kinds [aria-pressed=true]')?.innerText.trim() === 'Keep this space free' && document.activeElement.id === 'askt'", 5) and P.js("document.querySelector('#askt').value") == "The cover sits here."); shot(P, "6-note"); P.js("studio.act.sendAsk()")
    ok("the note has its kind and its words", P.until("document.querySelector('#tags .npin button')", 10) and [(n["kind"], n["text"], n["anchor"]) for n in note()] == [("clear", "Keep this space free. The cover sits here.", {"face": 6})], note())
    P.p.locator("#tags .npin button").click(); ok("a click on the pin shows its words", P.until("document.querySelector('#tags .npin').innerText.includes('The cover sits here')", 5), P.text("#tags"))
    (d / "notes" / "status.json").write_text(json.dumps({"n-001": {"status": "applied", "reply": "I keep it free.", "at": "2026-12-22T10:00:00"}})); ok("the pin stays after the AI's answer", P.until("document.querySelector('#ai').innerText.includes('I keep it free.')", 15) and P.js("!!document.querySelector('#tags .npin')"), P.text("#ai"))
    P.js("studio.S.face = {face: 1, body: studio.S.M.bodies[0].id}; studio.act.askAbout()"); btn("Keep this as it is").click(); P.js("studio.act.sendAsk()"); ok("a kind needs no words", P.until("document.querySelectorAll('#tags .npin').length === 2", 10) and note()[-1]["text"] == "Keep this as it is.", note())
    studio.mark(d, 4, "This wall is only 2 mm thick."); P.js("studio.act.dropPoint()"); P.p.reload(); ok("the AI's mark is on its face and in the list", P.until("[...document.querySelectorAll('#tags .npin')].some((x) => x.innerText.includes('only 2 mm')) && document.querySelector('#ai').innerText.includes('marked a face')", 30), P.text("#tags") + P.text("#ai"))
    (d / "questions" / "q-001.json").write_text(json.dumps({"id": "q-001", "step": "setup", "text": "Is this face bolted down, or does it only rest on the plate?", "options": ["Bolted down", "It rests", "change"], "recommended": "Bolted down", "why": "", "blocking": True, "created": "2026-12-22T10:00:00", "face": 6}))
    ok("the question is a card on its face", P.until("document.querySelectorAll('#tags .qcard button').length === 2", 15), P.text("#tags")); ok("no pin covers another", P.js("(() => { const R = [...document.querySelectorAll('#tags .npin, #tags .qcard')].map((x) => x.getBoundingClientRect()); return R.length === 4 && R.every((a, i) => R.every((b, j) => i === j || a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top)); })()"), P.text("#tags")); shot(P, "6-pins"); btn("Bolted down", "#tags").click(); ok("its button answers it", P.until("!document.querySelector('#tags .qcard')", 10) and json.loads((d / "answers" / "q-001.json").read_text())["answer"] == "Bolted down", P.text("#ai"))
    (d / "questions" / "q-002.json").write_text(json.dumps({"id": "q-002", "step": "setup", "text": "Which load does this face carry?", "options": ["500 N along the arm, as in the brief you wrote", "1200 N across it", "change"], "recommended": "", "why": "", "blocking": True, "created": "2026-12-22T10:00:00", "face": 1}))
    ok("long answers are given in the pane", P.until("document.querySelector('#tags .qcard')?.innerText.includes('Answer')", 15), P.text("#tags")); P.js("studio.S.right && studio.act.panel('right')"); btn("Answer", "#tags").click(); ok("Answer opens the pane at the question", P.until("document.activeElement?.closest('#q-q-002')", 5))
    btn("Hide").click(); ok("Hide takes the mark away", P.until("!document.querySelector('#ai').innerText.includes('marked a face')", 10) and studio.marks(d) == []); btn("Take back").first.click(); ok("Take back takes the pin away", P.until("document.querySelectorAll('#tags .npin').length === 1", 10), P.text("#tags")); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def picking(C, pw):
    """The line about the face under the mouse, the zoom to a face, the name of the view, a face by its number, how to export STEP."""
    give(C, "demo", "console/fixtures/demo-part"); P = Page(pw, C.url + "/parts.html"); P.until("document.querySelector('.plist')", 15); P.p.get_by_text("How to export STEP").click(); ok("the ways out of five CAD programs", P.until("document.querySelector('.how').open", 5) and "Part Studio" in P.text(".how")); shot(P, "7-step")
    P.p.goto(C.url + "/studio.html?part=demo"); P.until("window.studio?.S.b && studio.S.M", 30); name = lambda: P.js("document.querySelector('#vname').textContent"); time.sleep(.5)
    P.p.keyboard.press("Alt+3"); ok("the view has its name", P.until("document.querySelector('#vname').textContent === 'Top'", 5), name()); P.p.keyboard.press("ArrowDown"); ok("and none between two views", P.until("document.querySelector('#vname').textContent === ''", 5), name()); P.p.keyboard.press("Alt+1")
    at = lambda f: P.js(f"(() => {{ const f = studio.faceOf([{f}], studio.S.M.bodies[0].id), q = studio.viewer.project(f.at), r = document.querySelector('#gl').getBoundingClientRect(); return [r.left + q[0], r.top + q[1]]; }})()"); time.sleep(.4); x, y = at(6)
    P.p.mouse.move(x - 5, y); P.p.mouse.move(x, y); ok("the face under the mouse has a line", P.until("/^Face 6, flat, .*mm²/.test(document.querySelector('#under').textContent)", 5), P.js("document.querySelector('#under').textContent"))
    P.p.locator("#top").get_by_role("button", name="Results", exact=True).click(); time.sleep(.3); P.p.mouse.move(x - 5, y); P.p.mouse.move(x, y); ok("in Results it reads the value there", P.until("/MPa$/.test(document.querySelector('#under').textContent)", 5), P.js("document.querySelector('#under').textContent")); shot(P, "7-hover")
    x, y = at(6); P.p.mouse.click(x, y); P.until("studio.S.face?.face === 6", 5); was = P.js("studio.viewer.span"); P.p.get_by_role("button", name="Zoom to it").click(); ok("the zoom fills the view with the face", P.until("(() => { const f = studio.faceOf([6], studio.S.M.bodies[0].id), q = studio.viewer.project(f.mid); return studio.viewer.moved && Math.abs(q[0] - studio.viewer.W / 2) < 3; })()", 5) and P.js("studio.viewer.span") != was)
    P.p.keyboard.press("Escape"); P.p.keyboard.press("f"); P.p.keyboard.press("Control+k"); P.p.fill("#cmdq", "face 1"); P.p.wait_for_timeout(200); P.p.keyboard.press("Enter"); ok("a face number opens that face", P.until("studio.S.face?.face === 1", 5)); P.p.keyboard.press("Escape"); P.p.keyboard.press("Escape")
    P.p.mouse.move(5, 5); ok("off the part the line is gone", P.until("document.querySelector('#under').hidden", 5)); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def find_any(C, pw):
    """A clicked face gets its support or load with one more click, and the search opens the card of any setting with the cursor in the field: of a row that is there, and of an analysis that is not chosen yet."""
    give(C, "demo", "console/fixtures/demo-part"); P = Page(pw, C.url + "/studio.html?part=demo", (1280, 800)); P.until("window.studio?.S.b && studio.S.M", 30); time.sleep(.5); had = P.js("studio.S.b.setup.bcs.length")
    x, y = P.js("(() => { const f = studio.faceOf([6], studio.S.M.bodies[0].id), q = studio.viewer.project(f.at), r = document.querySelector('#gl').getBoundingClientRect(); return [r.left + q[0], r.top + q[1]]; })()"); P.p.mouse.move(x - 5, y); P.p.mouse.click(x, y); P.until("studio.S.face?.face === 6", 5); shot(P, "9-face")
    P.p.locator("#item").get_by_role("button", name="Fixed", exact=True).click(); ok("two clicks hold a face", P.until(f"studio.S.b.setup.bcs.length === {had + 1}", 10), P.text("#item"))
    def find(q, field): P.p.locator("#find").click(); P.p.fill("#cmdq", q); P.until("document.querySelectorAll('#cmdl .mi').length > 0", 5); q == "damping" and shot(P, "9-find"); P.p.keyboard.press("Enter"); ok(f"'{q}' ends in its field", P.until(f"document.activeElement?.id === '{field}'", 10), (P.js("document.activeElement?.id"), P.text("#item")))
    find("young", "c-material-E_MPa"); find("damping", "c-damping-ratio"); shot(P, "9-damping"); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def symmetry(C, pw):
    """Cut material away can keep the part symmetric: a mirror or a piece that repeats, around the middle of the part."""
    give(C, "demo", "console/fixtures/demo-part"); P = Page(pw, C.url + "/studio.html?part=demo"); P.until("window.studio?.S.b && studio.S.M && studio.S.checked", 30); sent = []
    P.p.route("**/api/parts/demo/lighten", lambda r: (sent.append(r.request.post_data_json), r.fulfill(status=400, json={"error": "held by the test"}))); P.js("studio.act.setMode('shape'); studio.act.select('topo')"); P.p.get_by_role("button", name="Symmetry and limits").click()
    a = P.p.locator("#l-axis").input_value(); other = "xyz".replace(a, "")[0]; names = P.p.locator("#l-sym option").all_inner_texts(); ok("a machined part repeats only around the axis it is cut along", len(names) == 4 and f"Repeats around {a.upper()}" in names and f"Mirrored across {a.upper()}" not in names, names)
    go = lambda: P.p.locator("#item").get_by_role("button", name="Start", exact=True).click(); P.p.select_option("#l-sym", f"mirror:{other}"); go(); P.until("document.querySelector('#item .no')", 5); mid = P.js("(() => { let lo = 1e9, hi = -1e9; const i = 'xyz'.indexOf('%s'); for (const b of studio.S.M.bodies) for (let k = i; k < b.pos.length; k += 3) { lo = Math.min(lo, b.pos[k]); hi = Math.max(hi, b.pos[k]); } return (lo + hi) / 2; })()" % other)
    ok("the mirror goes through the middle", sent and sent[0]["topology"]["mirror"]["axis"] == other and abs(sent[0]["topology"]["mirror"]["at"] - mid) < 1e-3, (sent, mid)); P.p.select_option("#l-sym", f"cyclic:{a}"); P.p.locator("#l-n").fill("99"); P.p.keyboard.press("Tab"); ok("99 pieces are refused", P.until("document.querySelector('#item .no')?.innerText.includes('2 to 64')", 5), P.text("#item"))
    P.p.locator("#l-n").fill("6"); P.p.keyboard.press("Tab"); shot(P, "8-symmetry"); P.p.set_viewport_size({"width": 1100, "height": 700})
    ok("Start can be clicked in a small window", P.until("(() => { const b = [...document.querySelectorAll('#item button')].find((x) => x.innerText === 'Start'); b.scrollIntoView({ block: 'nearest' }); const r = b.getBoundingClientRect(); return b.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)); })()", 5)); go(); P.until("document.querySelector('#item .no')", 5); time.sleep(.2); T_ = sent[-1]["topology"]; ok("six pieces around the axis", T_.get("cyclic", {}).get("n") == 6 and T_["cyclic"]["axis"] == a and "mirror" not in T_, sent[-1])
    P.js("studio.S.b.setup.loads.push({ type: 'centrifugal', rpm: 3000, axis: [0, 0, 1] }); studio.act.select('material'); studio.act.select('topo')"); ok("a spinning part is told why not, and has no Start", P.until("/own weight or rotation/.test(document.querySelector('#item').innerText) && ![...document.querySelectorAll('#item button')].some((x) => x.innerText === 'Start')", 5), P.text("#item")); ok("no error on the page", not [x for x in P.bad if " 400 " not in x], P.bad); P.b.close()


@section
def last_gaps(C, pw):
    """What the old page had and the new one lacked: print layers, the field of last time, the text for a shop, a note at a point, the line between two joined places, holes in the mesh card, the way past the tools."""
    d = give(C, "demo", "console/fixtures/demo-part"); r = json.loads((d / "results.json").read_text()); r["fdm"] = {"n_min": 1.42, "required": 1.5, "pass": False, "build_dir": [0, 0, 1]}; (d / "results.json").write_text(json.dumps(r))
    C.req("POST", "/api/parts/demo/notes", {"text": "The hose passes here", "anchor": {"point": [10, 5, 5]}}); P = Page(pw, C.url + "/studio.html?part=demo"); P.until("window.studio?.S.b && studio.S.M", 30)
    ok("a note at a point is on the model with its words", P.until("[...document.querySelectorAll('#tags .npin')].some((x) => x.innerText.includes('The hose passes here'))", 10), P.text("#tags"))
    P.p.keyboard.press("Tab"); ok("the first Tab is the way past the tools", P.until("document.activeElement?.classList.contains('skip')", 5)); shot(P, "8-skip"); P.js("document.querySelector('.skip').focus()"); P.p.keyboard.press("Enter"); ok("it goes to the list of the part", P.until("!!document.activeElement?.closest('#left')", 5))
    tab = lambda n: P.p.locator("#top").get_by_role("button", name=n, exact=True).click()
    tab("Results"); ok("the print layers have a row", P.until("studio.verdict().state === 'fail' && ['Print layers', '1.42'].every((w) => document.querySelector('#readout').innerText.includes(w))", 10), P.text("#readout"))
    P.p.locator("#tree").get_by_role("button", name="Safety factor", exact=True).click(); P.until("studio.S.show === 'sf'", 5); P.p.reload(); ok("the field of last time is back", P.until("window.studio?.S.show === 'sf' && studio.S.mode === 'results'", 30), P.js("[window.studio?.S.show, studio.S.mode]")); shot(P, "8-results")
    tab("Make"); P.p.locator("#tree").get_by_role("button", name=re.compile("Order online")).click(); P.until("document.querySelector('#qty')", 5); P.p.fill("#qty", "5"); P.p.keyboard.press("Tab"); ok("the text for a shop has the quantity", P.until("/Material: .+\\nProcess: .+/.test(document.querySelector('.ordr').textContent) && document.querySelector('.ordr').textContent.includes('Quantity: 5')", 5), P.text("#item")); shot(P, "8-order")
    P.p.keyboard.press("Escape"); tab("Setup"); P.js("studio.act.arrows()"); glue = "(() => { const s = studio.S; for (const k of ['setup', 'setup_ui']) if (s.b[k] && s.b[k].connections?.[0]?.name !== 'Glue') { s.b[k] = { ...s.b[k], connections: [{ type: 'bonded', name: 'Glue', a: { faces: [1] }, b: { faces: [2] } }] }; studio.act.redraw(); } return true; })()"  # only in the page's memory: the page reading the part again takes it away, so every look puts it back
    ok("a line joins the two sides of a connection", P.until(f"{glue} && document.querySelectorAll('#lines .join line').length === 1", 5), P.js("document.querySelector('#lines').innerHTML")); shot(P, "8-join")
    P.js("(() => { studio.S.hidden = { part: true }; studio.act.redraw(); })()"); ok("no line to a hidden part", P.until(f"{glue} && document.querySelectorAll('#lines .join').length === 0", 5), P.js("document.querySelector('#lines').innerHTML")); P.js("studio.act.showAll()"); ok("and it is back with the part", P.until(f"{glue} && document.querySelectorAll('#lines .join').length === 1", 5))
    P.js("studio.S.sel = 'material'; studio.act.redraw(); studio.act.setMode('loads')"); ok("no error on the page", not P.bad, P.bad); P.b.close()
    P = rocker(C, pw); P.p.locator("#top").get_by_role("button", name="Setup", exact=True).click(); P.js("studio.S.advanced = true; studio.act.select('mesh')"); ok("the mesh card counts the elements around each hole", P.until("/Around Ø 10 mm/.test(document.querySelector('#item').innerText)", 10), P.text("#item")); shot(P, "8-mesh")
    P.p.locator("#item input").first.fill("abc"); P.p.keyboard.press("Tab"); ok("a refused value marks its field", P.until("document.querySelector('#item [aria-invalid=true]') && document.querySelector('#item .no')", 5), P.text("#item")); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def new_start(C, pw):
    """The list is the page at /, a part opens in Studio, and a bookmark from before Studio ends on the right page."""
    give(C, "demo", "console/fixtures/demo-part"); P = Page(pw, C.url + "/"); at = lambda s, t=20: P.until(f"location.pathname + location.search === '{s}'", t)
    ok("the new list is the start page", P.until("document.querySelector('tr.p')", 20), P.text("body")[:300]); shot(P, "9-start"); P.p.locator("tr.p a").first.click(); ok("a part opens in Studio", P.until("location.pathname === '/studio.html' && location.search.startsWith('?part=demo') && window.studio?.S.b", 30), P.js("location.href"))
    P.p.locator("#top a[href='/']").first.click(); ok("the name at the top goes back to the list", at("/") and P.until("document.querySelector('tr.p')", 20), P.js("location.href"))
    for old, now in (("/index.html", "/"), ("/part.html?p=demo", "/studio.html?part=demo"), ("/part.html?part=demo#get-made", "/studio.html?part=demo"), ("/part.html", "/")):
        P.p.goto(C.url + old); ok(f"the old address {old} ends on {now}", at(now), P.js("location.href"))
    P.p.goto(C.url + "/report.html?p=demo"); ok("the report goes back to Studio", P.until("document.querySelector('#back')?.getAttribute('href') === '/studio.html?part=demo'", 20), P.js("document.querySelector('#back')?.outerHTML"))
    P.p.goto(C.url + "/part?part=demo"); ok("a wrong link offers the part in Studio", P.until("[...document.querySelectorAll('a')].some((a) => a.getAttribute('href') === '/studio.html?part=demo')", 10), P.text("body")[:300]); P.p.goto(C.url + "/studio.html"); ok("Studio without a part goes to the list", at("/"), P.js("location.href")); P.b.close()


@section
def last_choices(C, pw):
    """The process the user chose by hand on one part starts the next one, as one step that Undo takes out; the material is offered as one click and never set; the needed safety factor does not, because it belongs to one part. What the AI chose does not, and a part with a setup stays as it is."""
    def bare(name):   # a part whose brief says nothing of material, factor or process, without a setup
        d = give(C, name, "console/fixtures/demo-part"); b = json.loads((d / "brief.json").read_text(encoding="utf-8")); [b.pop(k) for k in ("material", "sf_required", "process")]; (d / "brief.json").write_text(json.dumps(b), encoding="utf-8")
        for n in ("setup.json", "results.json", "status.json", "handcalc.json"): (d / n).unlink(missing_ok=True)
        for n in ("fea", "viz"): shutil.rmtree(d / n, ignore_errors=True)
        return d
    d = give(C, "demo", "console/fixtures/demo-part"); b, e = bare("two"), bare("three"); kept = json.loads((d / "setup.json").read_text(encoding="utf-8")); url = lambda p: f"{C.url}/studio.html?part={p}"
    P = Page(pw, url("demo")); ready = "window.studio?.S.b && studio.S.materials.length && studio.S.M && studio.S.helloId != null"; ok("the first part opens", P.until(ready, 60)); last = "JSON.parse(localStorage.getItem('ratchet-studio-last')) || {}"
    kept["criteria"]["sf_required"] = 4; C.ai("demo", setup=kept, reason="More room"); P.until("studio.S.b.setup.criteria.sf_required === 4", 15)
    keys = P.js("studio.S.materials.filter((m) => m.yield_MPa > 0 && !m.special && !/6061/.test(m.key + m.name)).slice(0, 2).map((m) => m.key)"); step = "studio.S.hist.at(-1)?.id || 0"
    def act(js): was = P.js(step); P.js(f"(async () => {{ {js} }})()"); return P.until(f"({step}) > {was} && !studio.S.saving", 20)
    act(f"await studio.act.setMat({json.dumps(keys[0])})"); one = P.js("studio.S.b.setup.material.name"); act("await studio.act.setReq('2.5')"); act("await studio.act.setProcess('turning')"); act("await studio.act.setAnalysis('modal')")
    act(f"await studio.act.setMat({json.dumps(keys[1])})"); two = P.js("studio.S.b.setup.material.name"); ok("the last material is remembered", P.js(f"({last}).material?.v.name") == two != one, P.js(last))
    P.js("studio.act.undo()"); ok("Undo gives back the one before it", P.until(f"({last}).material?.v.name === {json.dumps(one)}", 10), P.js(last)); P.js("studio.act.look('front'); studio.act.toggle('fit'); studio.act.toggle('advanced'); studio.act.units('ips')"); had = P.js(step)
    ready = "window.studio?.S.b && studio.S.materials.length && studio.S.helloId != null"   # the bare parts have no picture to wait for
    P.p.goto(url("two")); ok("the next part starts from it", P.until(f"{ready} && studio.S.b.setup && studio.S.hist.length === 1", 40), P.js("[studio.S.b?.setup, studio.S.hist, studio.S.toast]"))
    S = json.loads((b / "setup.json").read_text(encoding="utf-8")) if (b / "setup.json").is_file() else {}; ok("without its material, its factor and its analysis", (S.get("material", {}).get("name"), S.get("criteria", {}).get("sf_required"), S.get("analysis", "static")) == (None, 1.5, "static"), S); ok("the material is offered", "again" in P.text("#tree .from"), P.text("#tree"))
    ok("with its process", P.until("studio.S.b.make.chosen && studio.S.b.make.process === 'turning'", 10), P.js("studio.S.b.make")); ok("History says where it came from", P.until("document.querySelector('#hist').innerText.toLowerCase().includes('from your last part')", 5), P.text("#hist"))
    ok("with its view, scale, folds and units", P.js("[studio.viewer.v.y < -0.99 || studio.viewer.v.z > 0.99 || Math.max(...['x', 'y', 'z'].map((k) => Math.abs(studio.viewer.v[k]))) > 0.99, studio.S.fit, studio.S.advanced, localStorage.getItem('loop-units')]") == [True, True, True, "ips"], P.js("[studio.viewer.v, studio.S.fit, studio.S.advanced, localStorage.getItem('loop-units')]")); shot(P, "10-last")
    P.p.locator("#tree .from").click(); ok("one click takes it", P.until(f"studio.S.b.setup.material?.name === {json.dumps(one)} && !document.querySelector('#tree .from') && !studio.S.saving", 10), P.text("#tree")); P.js("studio.act.undo()"); P.until("!studio.S.b.setup.material?.name && !studio.S.saving", 10)
    P.js("studio.act.undo()"); ok("Undo takes all of it out", P.until("!studio.S.b.setup && !studio.S.b.make.chosen", 15) and not (b / "setup.json").exists() and "process_key" not in json.loads((b / "brief.json").read_text(encoding="utf-8")), P.js("[studio.S.b.setup, studio.S.b.make]"))
    P.p.reload(); P.until(ready, 40); time.sleep(3); ok("and it stays out", not (b / "setup.json").exists(), P.js("studio.S.hist")); P.p.goto(url("demo")); P.until(ready, 40); time.sleep(3); ok("a part with a setup is not touched", P.js(step) == had, (P.js(step), had))
    P.p.goto(f"{C.url}/settings.html"); P.p.get_by_role("button", name="Forget my last choices").click(); ok("one click in Settings forgets them all", P.until("localStorage.getItem('loop-units') === 'si' && !localStorage.getItem('ratchet-studio-fit')", 5) and P.js(last) == {}, P.js(last))
    P.p.goto(url("three")); P.until(ready, 40); time.sleep(3); ok("the part after that starts empty", not (e / "setup.json").exists() and not P.js("studio.S.fit || studio.S.advanced"), P.js("studio.S.hist")); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def clear_miss(C, pw):
    """Too weak: what the number means, and what to change on the part. A rounding has a radius, a force in a hole starts across it."""
    P = rocker(C, pw); F = P.js("studio.S.b.faces.filter((f) => /cyl/i.test(f.type)).map((f) => [f.id, f.radius, f.sweep_deg, f.axis_dir])"); print("     round faces:", F)
    held = set(P.js("studio.S.b.setup.bcs.concat(studio.S.b.setup.loads || [], (studio.S.b.setup.steps || []).flatMap((s) => s.loads)).flatMap((x) => { let r = x.region; while (typeof r === 'string') r = studio.S.b.setup.regions[r]; return r?.faces || []; })"))
    click = lambda f: (P.js(f"(() => {{ studio.act.setMode('setup'); studio.S.sel = studio.S.face = null; studio.viewer.onClick({{}}, 0, {{ face: {f}, body: studio.S.M.bodies[0].id, at: [0, 0, 0] }}); }})()"), time.sleep(.4))
    for part, name, k in (([f for f in F if (f[2] or 0) > 350], "Diameter", 2), ([f for f in F if f[2] and f[2] < 350], "Radius", 1)):
        part = [f for f in part if f[0] not in held]
        if not part: print(f"     no face for {name}"); continue
        click(part[0][0]); r = P.js("studio.S.face?.round"); ok(f"{name}: the word and the number of the CAD face", r and r["word"] == name and abs(r["v"] - k * part[0][1]) < 1e-6, [r, part[0], P.text("#item")]); shot(P, f"6-{name}")
        if name == "Diameter": P.js("studio.act.put('force')"); time.sleep(.5); d = P.js("(() => { const S = studio.S, k = Object.keys(S.vdir).find((x) => x.endsWith('.vector')); return S.vdir[k]; })()"); ok("a force in a hole starts across it", d and abs(sum(a * b for a, b in zip(d, part[0][3]))) < 1e-6, [d, part[0]]); shot(P, "6-force"); P.js("studio.act.cancelDraft()"); time.sleep(.3)
    P.js("studio.act.setReq('50')"); time.sleep(1); P.js("studio.act.setMode('results'); void studio.act.check()"); ok("checked", P.until("studio.S.b.results && !studio.S.checking && studio.S.checked", 240), P.text("#chip"))
    ok("a needed factor it misses by far: Fail", P.until("studio.verdict().state === 'fail' && !studio.S.checking && !studio.S.waiting", 120), P.js("studio.verdict()")); P.js("studio.act.openPop('verdict')"); time.sleep(.4); t = P.text("#pop"); ok("what helps speaks of the part", all(w in t for w in ("What helps", "Make the part thicker", "stronger material", "Reduce the load")), t); shot(P, "6-fail")
    P.js("Object.assign(studio.S.b.results, { converged: false, pass: false, mesh_passes: { ...studio.S.b.results.mesh_passes, stop: 'max_passes' } }); delete studio.S.b.results.wide_margin; studio.act.close(); studio.act.openPop('verdict')"); time.sleep(.4); v = P.js("studio.verdict()"); t = P.text("#readout .sum") + "\n" + P.text("#pop"); print("     then:", v["state"], v.get("sf"), t[:900].replace(chr(10), " | "))
    ok("Not proven and far too low: the first sentence says it does not hold", v["state"] == "notproven" and "As it stands it does not hold" in t and "can still move" in t and t.index("What helps") < t.index("To settle the number"), t)
    shot(P, "6-notproven"); P.p.locator("#pop .helps .btn").first.click(); ok("its button goes to the face, where it is changed", P.until("studio.S.mode !== 'results' && studio.S.face && !studio.S.pop", 5), P.js("[studio.S.mode, studio.S.face, studio.S.pop]")); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def slow_cad(C, pw):
    """A CAD script that never ends is stopped at its own limit and said in words, with no script name or traceback."""
    os.environ["CAD_TIMEOUT_S"] = "3"; C = T.Con(); del os.environ["CAD_TIMEOUT_S"]
    try:
        d = give(C, "cantilever-01"); (d / "cad" / "part.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8"); (d / "cad" / "part.step").unlink(missing_ok=True)
        C.req("POST", "/api/parts/cantilever-01/export-step", {}); rec = d / ".console" / "step-export.json"; end = time.time() + 90
        while time.time() < end and json.loads(rec.read_text(encoding="utf-8"))["state"] == "running": time.sleep(0.5)
        msg = json.loads(rec.read_text(encoding="utf-8")).get("msg", ""); ok("the build is stopped and says it took too long", "took too long" in msg, msg)
        P = Page(pw, C.url + "/studio.html?part=cantilever-01"); ok("the page says so", P.until("document.body.innerText.includes('took too long')", 20), P.text("body")[:900])
        ok("no script name or traceback on the page", "part.py" not in P.text("body") and "Traceback" not in P.text("body") and not P.bad, P.bad); P.b.close()
    finally: C.stop()


if __name__ == "__main__": sys.exit(T.run_sections(SECTIONS))  # run_tests.py knows a browser test by the word playwright
