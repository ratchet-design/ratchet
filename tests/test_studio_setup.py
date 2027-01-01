"""The Studio page in a real browser, from a STEP file to a verdict by clicks alone: open the file, material, support, load, live numbers, edit, undo, a wrong value, another analysis, Check, the results, a face that is gone.
Run from app/ with a Python that has Playwright and chromium: python tests/test_studio_setup.py   (the console runs in the pixi environment and solves for real)"""
import json, os, re, shutil, sys, time
from test_studio_page import Con, FAIL, HERE, Page, ok, sync_playwright

AT = """(face) => { const v = studio.viewer, r = document.querySelector('#gl').getBoundingClientRect(); for (let y = r.top + 60; y < r.bottom - 40; y += 6) for (let x = r.left + 10; x < r.right - 20; x += 6) { if (document.elementFromPoint(x, y)?.id !== 'gl') continue; const hit = (d) => v.pick({ clientX: x + d, clientY: y + d })?.face === face; if (hit(0) && hit(4)) return [x, y]; } return null; }"""


def tests(C, P):
    p = P.p; button = lambda name, within="body": p.locator(within).get_by_role("button", name=name, exact=True).first.click(); setup = lambda: json.loads((C.parts / pid / "setup.json").read_text())
    def insert(group, kind, face): p.locator("#tools").get_by_role("button", name=group).click(); p.locator("#pop").get_by_text(kind, exact=True).first.click(); time.sleep(0.3); p.mouse.click(*p.evaluate(AT, face)); button("Apply")
    row = lambda name: p.locator("#tree .rb", has_text=name).first.click(); refined = "studio.S.head?.level === 'refined' && !studio.S.waiting"
    # the file: a pedal of 18 x 90 x 40 mm; face 6 is its hole, face 7 the flat side to the front
    P.until("window.studio?.S.b", 20); step = C.tmp / "brake_<b>pedal.step" if sys.platform != "win32" else C.tmp / "brake_pedal.step"; shutil.copy(HERE / "parts/loop-f-brake-pedal-01/cad/part.step", step); p.locator("#docbtn").click()
    with p.expect_file_chooser() as f: p.locator("#pop").get_by_text("Open file…").click()
    f.value.set_files(str(step)); ok("a STEP file opens as a new part, by click", P.until("location.search.includes('pedal') && window.studio?.S.M && studio.S.sees === 'cad'", 90), P.js("location.href")); pid = P.js("new URLSearchParams(location.search).get('part')")
    ok("its name is the file's name as words, as plain text", "B" + step.stem[1:].replace("_", " ") in P.text("#docbtn") and not P.js("!!document.querySelector('#docbtn b b')"), P.text("#docbtn")); ok("the readout says what is missing instead of a number", bool(re.search(r"\d steps missing|Nothing holds", P.text("#readout"))) and "Add a support" in P.text("#asks"), P.text("#readout"))
    cad = C.parts / pid / "viz" / "cad.json"; cad.rename(cad.with_suffix(".away")); p.reload(); ok("a shape that could not be drawn is said on the page", P.until("document.querySelector('#bar').innerText.includes('This shape cannot be shown')", 15), P.text("#bar"))
    cad.with_suffix(".away").rename(cad); p.reload(); ok("and not once it is drawn", P.until("window.studio?.S.M && !document.querySelector('#bar').innerText.includes('cannot be shown')", 15), P.text("#bar"))
    button("Setup", "#top"); row("not chosen"); p.locator("#item [data-do^=setMat]", has_text="6061").first.click(); ok("material by click", P.until("studio.S.b.setup?.material?.yield_MPa === 276", 10), P.js("studio.S.b.setup?.material")); p.keyboard.press("Escape")
    insert("Support", "Fixed", 6); ok("a support on the face that was clicked", P.until("studio.S.b.setup?.bcs?.length === 1", 10) and "6" in json.dumps(setup()["bcs"] + [setup().get("regions")]), setup()); ok("its face is coloured on the model", P.until("studio.viewer.marks.children.some((m) => [0x1d4ed8, 0x3b73ff].includes(m.material?.color?.getHex()))", 5)); p.keyboard.press("Escape")
    p.locator("#tools").get_by_role("button", name="Load").click(); p.locator("#pop").get_by_text("Force", exact=True).first.click(); time.sleep(0.3); p.mouse.click(*p.evaluate(AT, 6))
    ok("a load on the held face is refused at the click, in a sentence", P.until("document.body.innerText.includes('already held by a fixed support')", 5) and not P.js("studio.S.picking?.faces.length"), P.text("body")[-400:]); p.keyboard.press("Escape")
    button("Check", "#top"); ok("Check says what is missing, and starts nothing", P.until("document.querySelector('#bar').innerText.includes('Add a load')", 5) and not P.js("!!studio.S.checking"), P.text("#bar"))
    insert("Load", "Force", 7); ok("the size of the load is asked right away", P.until("document.activeElement?.id === 'c-vector'", 5), P.js("document.activeElement?.id")); ok("nothing is written before Apply", not setup().get("loads"), setup().get("loads"))
    p.keyboard.type("800"); p.keyboard.press("Enter"); ok("Enter applies it: 800 N into the face", P.until("studio.S.b.setup?.loads?.length === 1", 10) and round(sum(x * x for x in setup()["loads"][0]["vector"]) ** 0.5) == 800, setup().get("loads"))
    ok("live numbers by themselves, with ~ and no verdict", P.until(refined, 90) and re.search(r"SF ~\d", P.text("#chip")), P.text("#chip")); sf = P.js("studio.S.head.sf")
    # edit, a wrong value, undo, off and on
    p.locator("#c-vector").fill("1600"); p.keyboard.press("Enter"); ok("twice the load, half the safety factor", P.until(f"{refined} && Math.abs(studio.S.head.sf / {sf} - 0.5) < 0.03", 60), (sf, P.js("studio.S.head.sf"))); ok("History says it in plain words", "Force 800 N → 1,600 N" in P.text("#hist"), P.text("#hist"))
    p.locator("#c-vector").fill("a lot"); p.keyboard.press("Enter"); ok("a wrong value is refused under the field", P.until("document.querySelector('#item [role=alert]')", 5) and round(sum(x * x for x in setup()["loads"][0]["vector"]) ** 0.5) == 1600, P.text("#item")); button("Cancel", "#item") if p.locator("#item").get_by_role("button", name="Cancel", exact=True).count() else None
    p.locator("#hist").get_by_role("button", name=re.compile("^Take back")).click(); ok("undo by click", P.until("studio.S.b.setup?.loads?.[0] && Math.round(Math.hypot(...studio.S.b.setup.loads[0].vector)) === 800", 10), setup()["loads"])
    # other units: the page reads and shows them, the setup stays in N
    p.locator("#top .units").click(); p.locator("#pop").get_by_text("in, lbf, psi").click(); row("Force") if not p.locator("#c-vector").count() else None; ok("the load reads 179.8 lbf", P.until("document.querySelector('#c-vector')?.value === '179.8'", 5) and "psi" in P.text("#readout"), (p.locator("#c-vector").input_value(), P.text("#readout"))); p.locator("#c-vector").fill("200"); p.keyboard.press("Enter")
    ok("200 lbf typed is 889.6 N in the setup", P.until("Math.abs(Math.hypot(...studio.S.b.setup.loads[0].vector) - 889.644) < 0.01", 10), setup()["loads"]); p.keyboard.press("Escape"); p.keyboard.press("Control+k"); P.until("document.activeElement?.id === 'cmdq'", 5); p.keyboard.type("units mm"); p.keyboard.press("Enter"); ok("the command list sets them back", P.until("document.querySelector('#readout').innerText.includes('MPa')", 5), P.text("#readout"))
    p.locator("#hist").get_by_role("button", name=re.compile("^Take back")).click(); P.until("Math.round(Math.hypot(...studio.S.b.setup.loads[0].vector)) === 800", 10)
    # another analysis: nothing is shown that was not solved
    p.locator("#apick").click(); ok("every analysis can be chosen", P.until("document.querySelectorAll('#pop .an:not(:disabled)').length >= 10", 20), P.text("#pop")); p.locator("#pop .an", has_text="Natural frequencies").first.click(); ok("frequencies: no old stress number stays on screen", P.until("studio.S.b.setup?.analysis === 'modal' && !document.querySelector('#readout').innerText.includes('Peak stress')", 10), P.text("#readout"))
    ok("one step, without the numbers each analysis compares by itself", "Analysis Static stress → Natural frequencies" in P.text("#hist") and "Mesh comparison" not in P.text("#hist"), P.text("#hist"))
    p.locator("#apick").click(); p.locator("#pop .an", has_text="Buckling").first.click(); ok("buckling counts at the click, and says at what force it folds", P.until("studio.S.b.setup?.analysis === 'buckle' && document.querySelector('#readout').innerText.includes('Folds at')", 60) and not P.js("!!studio.S.draft"), P.text("#readout")); p.locator("#apick").click(); p.locator("#pop .an", has_text="Buckling").first.click(); time.sleep(.4); ok("chosen again it opens no card, the list stays where it is", not P.js("!!studio.S.pop") and P.js("studio.S.sel") != "analysis", P.js("[studio.S.pop, studio.S.sel]")); p.locator("#hist").get_by_role("button", name=re.compile("^Take back")).click(); P.until("studio.S.b.setup?.analysis === 'modal'", 15)
    p.locator("#hist").get_by_role("button", name=re.compile("^Take back")).click(); P.until(f"(studio.S.b.setup?.analysis ?? 'static') === 'static' && {refined}", 60)
    # the verdict, on a coarser mesh so the check takes a minute
    p.locator("#tree").get_by_text("More").first.click(); row("Mesh"); p.locator("#c-mesh-size_mm").fill("7"); p.keyboard.press("Enter"); ok("the mesh size by click", P.until(f"studio.S.b.setup?.mesh?.size_mm === 7 && {refined}", 60), setup().get("mesh"))
    # another program holds the engine: the check waits and says so, and the clock redraws the page under the keys
    os.environ["ENGINE_LOCK"] = str(C.tmp / "engine.lock"); sys.path.insert(0, str(HERE)); import oskit
    lock = oskit.open_lock(oskit.lock_path()); t = time.time()
    while not (held := oskit.try_lock(lock)) and time.time() - t < 60: time.sleep(0.2)   # the quick numbers give the engine back a moment after they are on the page
    ok("the engine is free after the quick numbers", held); (C.tmp / "engine.lock.run").write_text(str(time.time()))
    button("Check", "#top"); seen = []
    for _ in range(12): time.sleep(0.4); seen.append(P.text("#chip").replace("\n", " "))
    ok("a check that waits for the engine says so, and never that it is solving", "Waiting for its turn" in seen[-1] and not any(re.search("Meshing|Solving", t) for t in seen), seen)
    button("Setup", "#top"); row("Force"); box = p.locator("#c-vector"); box.click(click_count=3); p.keyboard.type("12345", delay=400)
    ok("typing is not disturbed while the page redraws", box.input_value() == "12345" and P.js("document.activeElement?.id") == "c-vector", (box.input_value(), P.js("document.activeElement?.id"))); p.keyboard.press("Escape"); lock.close()
    ok("Check gives a verdict in the one place for it", P.until("['pass', 'fail', 'notproven'].includes(studio.verdict().state)", 400) and ("~" in P.text("#chip")) == (P.js("studio.verdict().state") == "notproven"), P.text("#chip")); print("     verdict:", P.text("#chip").replace("\n", " "))
    button("Results", "#top"); ok("the reaction is the load", P.until("document.querySelector('#tree').innerText.includes('Support forces')", 10) and abs(P.js("studio.act.reactions()[0].total") - 800) < 8, P.text("#tree")); p.locator("#tools").get_by_role("button", name="Probe").click(); p.mouse.click(*p.evaluate(AT, 7)); ok("a probe reads the checked stress", P.until("/\\d MPa/.test(document.querySelector('#tags .pr')?.innerText)", 5), P.js("[studio.S.probes.length, document.querySelector('#tags')?.innerText]"))
    # a face that is gone: said in words, solved only after it is settled
    S = setup(); L = S["loads"][0]; gone = {"faces": [99]}
    if isinstance(L["region"], str): S["regions"][L["region"]] = gone
    else: L["region"] = gone
    (C.parts / pid / "setup.json").write_text(json.dumps(S)); ok("a face that is gone is said on the page, and the old verdict goes", P.until("document.body.innerText.includes('lost its face')", 20) and P.js("studio.verdict().state") not in ("pass", "fail"), (P.js("studio.verdict()"), P.js("studio.S.b.lost_faces")))
    button("Remove it"); ok("Remove it settles it", P.until("!studio.S.b.setup?.loads?.length && !document.body.innerText.includes('lost its face')", 10), P.js("studio.S.b.setup?.loads"))
    # a moment is called a moment before it has a size, and is typed in N·m as engineers write it (tester round 2: 600 typed in an N·mm field is a load 1000 times too small)
    button("Setup", "#top"); insert("Load", "Moment", 7); ok("the card of a new moment says Moment and N·m", P.until("document.activeElement?.id === 'c-moment'", 5) and "Moment" in P.text("#item") and "Remote force" not in P.text("#tree") and "N·m" in P.text("#item") and "N·mm" not in P.text("#item"), (P.text("#item"), P.text("#tree")))
    p.keyboard.type("6 Nm"); p.keyboard.press("Enter"); ok("6 Nm typed is 6,000 N mm in the setup, and the list says 6 N·m", P.until("studio.S.b.setup?.loads?.length === 1", 10) and round(sum(x * x for x in setup()["loads"][0]["moment"]) ** 0.5) == 6000 and "6 N·m" in P.text("#tree"), (setup().get("loads"), P.text("#tree"))); p.keyboard.press("Escape")
    # a setup file a power cut damaged: one line, one button
    good = setup(); (C.parts / pid / "setup.json").write_text('{"bcs": [') ; ok("a damaged setup is said in one line with one button", P.until("document.querySelector('#bar').innerText.includes('damaged')", 20) and P.js("document.querySelectorAll('#bar button').length") == 1 and "damaged" in P.text("#chip"), (P.text("#bar"), P.text("#chip")))
    button("Put it back", "#bar"); ok("the button puts the last good setup back", P.until("studio.S.b.setup?.bcs?.length === 1 && !document.querySelector('#bar').innerText.includes('damaged')", 15) and setup() == good, P.text("#bar"))
    ok("no error on the page", not P.bad, P.bad)


def main():
    if not sync_playwright: print("SKIP: this Python has no Playwright"); return 0
    C = Con()
    try:
        C.req("POST", "/api/examples/rocker-arm", {})
        with sync_playwright() as pw:
            P = Page(pw, C.url + "/studio.html?part=rocker-arm")
            try: tests(C, P)
            finally: P.b.close()
    finally: C.stop()
    print(f"{len(FAIL)} failed" if FAIL else "all passed"); return 1 if FAIL else 0


if __name__ == "__main__": sys.exit(main())
