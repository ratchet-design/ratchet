"""Make in Studio, clicked in a real browser: the process comes from a list, how the part is made is looked at by itself, files carry the part's name.
Run from app/ with a Python that has Playwright and chromium: python tests/test_studio_make.py [part of a section's name ...]
SHOTS=<folder> also saves a picture after each step, in both sizes and both themes."""
import io, json, os, re, subprocess, sys, time, urllib.error, urllib.request, zipfile
from pathlib import Path
import test_studio_page as T
from test_studio_page import HERE, Page, ok
from test_studio_app import rocker, shot

SECTIONS = []
def section(f): SECTIONS.append(f); return f


@section
def process(C, pw):
    """Nothing chosen: one click looks. A choice looks by itself, and so does every check from then on. An unknown process is refused by name."""
    P = rocker(C, pw); d = C.parts / "rocker-arm"; brief = json.loads((d / "brief.json").read_text(encoding="utf-8")); [brief.pop(k, None) for k in ("process", "process_key")]; (d / "brief.json").write_text(json.dumps(brief), encoding="utf-8"); (d / "dfm.json").unlink(missing_ok=True)
    P.p.reload(); P.until("window.studio?.S.M && studio.S.sees === 'live'", 90); P.p.locator("#top").get_by_role("button", name="Make", exact=True).click(); tree = lambda: P.text("#tree"); row = lambda n: P.p.locator("#tree").get_by_role("button", name=re.compile(n))
    ok("the row of the process says that none is chosen", P.until("/Process\\s*Not chosen/.test(document.querySelector('#tree').innerText)", 10), tree()); shot(P, "make-1-new")
    row("^Process").first.click(); ok("the list has every process with its plain name", P.until("document.querySelectorAll('#proc option').length === 10", 5), P.text("#item")); ok("the plain names are the same on the page and on the server", P.js("import('/studio/ui/make.js').then((m) => Object.entries(studio.S.b.make.processes).every(([k, n]) => m.PROCESS[k] === n))")); shot(P, "make-2-list")
    P.p.keyboard.press("Escape"); row("^Check for 3-axis milling").click(); ok("one click looks at it", P.until("/No problem found for 3-axis milling|Rule|corner|wall/i.test(document.querySelector('#tree').innerText) && !!studio.S.b.dfm", 90), tree()); ok("and chooses that process", C.req("GET", "/api/parts/rocker-arm")["make"]["chosen"]); shot(P, "make-3-looked")
    row("^3-axis milling").first.click(); P.p.select_option("#proc", "profile_2d"); ok("another process is looked at by itself", P.until("studio.S.b.dfm?.process === 'profile_2d'", 90), P.js("JSON.stringify([studio.S.b.make.process, studio.S.b.dfm_run, studio.S.toast])")); ok("the text for a shop names it", "Flat cutting" in P.js("import('/studio/ui/make.js').then((m) => m.orderText())")); shot(P, "make-4-other")
    try: C.req("POST", "/api/parts/rocker-arm/brief", {"process": "banana"}); code, why = 200, ""
    except urllib.error.HTTPError as e: code, why = e.code, e.read().decode()
    ok("an unknown process is refused by name", code == 422 and "banana" in why and "3-axis milling" in why, (code, why))
    before = (d / "dfm.json").stat().st_mtime; wall = P.p.locator("#lim-min_wall_mm"); wall.fill("3.5"); wall.press("Tab"); kept = lambda: json.loads((d / "brief.json").read_text(encoding="utf-8")).get("dfm"); ok("a shop's own limit is kept and the part is looked at again", P.until("studio.S.b.brief?.dfm?.min_wall_mm === 3.5", 20) and kept() == {"min_wall_mm": 3.5} and any((d / "dfm.json").is_file() and (d / "dfm.json").stat().st_mtime > before or time.sleep(0.5) for _ in range(180)), (kept(), tree()))
    wall = P.p.locator("#lim-min_wall_mm"); wall.fill(""); wall.press("Tab"); ok("an empty field goes back to the usual number", P.until("!studio.S.b.brief?.dfm", 20) and kept() is None, kept()); P.until("!!studio.S.b.dfm", 90)
    before = (d / "dfm.json").stat().st_mtime; P.p.get_by_role("button", name=re.compile("^Check")).first.click(); ok("a check starts", P.until("studio.S.checking", 20)); ok("it ends", P.until("!studio.S.checking", 600)); ok("it looked at how the part is made too", (d / "dfm.json").stat().st_mtime > before and P.until("studio.S.b.dfm?.process === 'profile_2d'", 10), P.js("JSON.stringify(studio.S.b.dfm_run)"))
    R = Page(pw, C.url + "/report.html?part=rocker-arm"); ok("the report says it", R.until("/Make rules/.test(document.body.innerText)", 20), R.text("body")[:1500]); R.b.close(); ok("no error on the page", not P.bad, P.bad)
    ok("a file is named after the part", P.until("[...document.querySelectorAll('#tree a[download]')].some((a) => a.download === 'rocker-arm.step')", 10), tree())
    with P.p.expect_download() as got: P.p.locator("#tree a[download='rocker-arm.step']").first.click()
    ok("and so is the download", got.value.suggested_filename == "rocker-arm.step", got.value.suggested_filename)
    with urllib.request.urlopen(C.url + "/api/parts/rocker-arm/deliverable.zip", timeout=60) as r: names = zipfile.ZipFile(io.BytesIO(r.read())).namelist()
    ok("and the one in the zip", "rocker-arm/export/rocker-arm.step" in names and "rocker-arm/export/part.step" not in names, names); shot(P, "make-5-checked")
    row("^Make drawing").click(); there = "['pdf', 'dxf'].every((x) => [...document.querySelectorAll('#tree a[download]')].some((a) => a.download === 'rocker-arm-drawing.' + x))"; ok("one click makes a drawing", P.until(there, 90), tree()); shot(P, "make-6-drawing")
    with P.p.expect_download() as got: P.p.locator("#tree a[download='rocker-arm-drawing.pdf']").click()
    ok("the drawing is a PDF named after the part", got.value.suggested_filename == "rocker-arm-drawing.pdf" and Path(got.value.path()).read_bytes().startswith(b"%PDF"), got.value.suggested_filename)
    with urllib.request.urlopen(C.url + "/api/parts/rocker-arm/deliverable.zip", timeout=60) as r: names = zipfile.ZipFile(io.BytesIO(r.read())).namelist()
    ok("it is in the zip", {"rocker-arm/export/rocker-arm-drawing.pdf", "rocker-arm/export/rocker-arm-drawing.dxf"} <= set(names), names)
    P.js("studio.act.setProcess('cnc_3axis')"); ok("made another way, its title block is wrong: it is gone and can be made again", P.until(f"!({there}) && /Make drawing/.test(document.querySelector('#tree').innerText)", 90), tree())
    ok("with its results there is a report and a zip", P.until("!!document.querySelector('#tree a[href$=\"deliverable.zip\"]') && !!studio.S.b.report", 30), tree()); s = C.req("GET", "/api/parts/rocker-arm")["setup"]; s["loads"] = [{k: [2 * x for x in v] if k in ("vector", "force") else v for k, v in l.items()} for l in s["loads"]]; C.req("POST", "/api/parts/rocker-arm/setup", {"setup": s})
    ok("after another load they keep their place and say what to do", P.until("/Run Check again to order this version/.test(document.querySelector('#tree').innerText) && document.querySelectorAll('#tree button[disabled][title*=\"Run Check again\"]').length === 2 && !document.querySelector('#tree a[href$=\"deliverable.zip\"]')", 30), tree()); row("^Order online").click(); ok("and so does the order", P.until("/earlier version. Run Check again/.test(document.querySelector('#item').innerText)", 5), P.text("#item")); shot(P, "make-7-lapsed")
    (d / "cad" / "params.json").touch(); later = time.time() + 60; os.utime(d / "cad" / "params.json", (later, later)); b = C.req("GET", "/api/parts/rocker-arm"); ok("a later shape counts as not looked at", b["dfm"] is None and b["dfm_old"], (b["dfm"], b["dfm_old"])); P.b.close()


@section
def groups(C, pw):
    """Three groups: how it is made, the files, the order. The process stands first, every file is a row, the number of pieces is asked once."""
    P = rocker(C, pw); P.p.locator("#top").get_by_role("button", name="Make", exact=True).click(); P.until("!!document.querySelector('#qty')", 20); tree = lambda: P.text("#tree")
    ok("three groups", P.js("[...document.querySelectorAll('#tree .hd h2')].map((x) => x.textContent)") == ["Can it be made", "Files", "Order"], tree()); ok("the process is the first row", P.js("document.querySelector('#tree .rb').dataset.do") == "select:process", tree())
    P.p.locator("#qty").fill("5"); P.p.keyboard.press("Enter"); ok("the shop files are for that many", P.until("/order.zip.qty=5$/.test(document.querySelector('#tree a[href*=\"order.zip\"]')?.href)", 10), tree())
    P.p.locator("#tree").get_by_role("button", name=re.compile("^Order online")).click(); ok("the open order asks for the number once", P.until("!!document.querySelector('#item .ordr')", 10) and P.js("document.querySelectorAll('#tree #qty, #item #qty').length") == 1, P.text("#item")); shot(P, "make-groups"); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def strap(C, pw):
    """A long flat strap seen from its end: the view on the screen shows the end, in the middle of the free part."""
    from test_studio_results import block
    block(C, "strap", text="from build123d import Box\npart = Box(240, 30, 4)\n", regions={"A": {"plane": {"axis": "x", "at": -120}}, "B": {"plane": {"axis": "x", "at": 120}}}, loads=[{"type": "force", "region": "B", "vector": [0, 0, -10]}]); P = Page(pw, C.url + "/studio.html?part=strap"); ok("the page draws it", P.until("!!window.studio?.S.M", 90))
    part = """async (src) => { const i = new Image(); i.src = src; await i.decode(); const c = document.createElement('canvas'), w = c.width = i.width, h = c.height = i.height, g = c.getContext('2d'); g.drawImage(i, 0, 0); const d = g.getImageData(0, 0, w, h).data; let x0 = w, x1 = 0, y0 = h, y1 = 0;
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (d[4 * (y * w + x) + 3] > 128) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } return [(x1 - x0) / w, (y1 - y0) / h, (x0 + x1) / 2 / w]; }"""
    P.js("studio.viewer.marks.visible = false; studio.act.look('right')"); time.sleep(.8); a = P.js(f"({part})((studio.viewer.now(), studio.viewer.r.domElement.toDataURL('image/png')))"); mid = P.js("(({ inset: i, w }) => (i.l + (w - i.l - i.r) / 2) / w)(studio.viewer)"); ok("the view from the right shows the end, all of it, in the middle of the free part", 0.15 < max(a[:2]) < 0.97 and abs(a[2] - mid) < 0.02, (a, mid)); shot(P, "strap-right")
    ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def order(C, pw):
    """What a shop gets: one STEP file and the words with it. Without a material nothing is offered. Another process is a step in History."""
    P = rocker(C, pw); d = C.parts / "rocker-arm"; P.p.locator("#top").get_by_role("button", name="Make", exact=True).click(); row = lambda n: P.p.locator("#tree").get_by_role("button", name=re.compile(n)); item = lambda: P.text("#item"); zipped = lambda q="": urllib.request.urlopen(C.url + "/api/parts/rocker-arm/order.zip" + q, timeout=60)
    P.js("studio.act.setProcess('turning')"); ok("another process is a step in History", P.until("/Process: .*Turning/.test(document.querySelector('#hist').innerText)", 30), P.text("#hist")); row("^Order online").click(); ok("the order names material, process, tolerance and revision", P.until("['Material: ', 'Process: Turning', 'Quantity: 1', 'General tolerance: none given', 'Revision: '].every((t) => document.querySelector('#item .ordr')?.innerText.includes(t))", 10), item())
    P.p.locator("#qty").fill("25"); P.p.keyboard.press("Enter"); ok("the link asks for that many", P.until("/order.zip.qty=25$/.test(document.querySelector('#item a[download]')?.href)", 5), item()); shot(P, "order-1-ready")
    with P.p.expect_download() as got: P.p.locator("#item a[download]").click()
    z = zipfile.ZipFile(got.value.path()); names = z.namelist(); t = z.read("ORDER.txt").decode() if "ORDER.txt" in names else ""; ok("one STEP file with the part's name", got.value.suggested_filename == "rocker-arm-order.zip" and [n for n in names if n.lower().endswith((".step", ".stp"))] == ["rocker-arm.step"], (got.value.suggested_filename, names))
    ok("and a short text with the order", all(x in t for x in ("Process: Turning", "Quantity: 25", "General tolerance: none given", "Revision: ")) and C.req("GET", "/api/parts/rocker-arm")["make"]["order"]["material"] in t and t.splitlines() == P.js("import('/studio/ui/make.js').then((m) => m.orderText())").splitlines(), t)
    P.js("studio.act.undo()"); ok("undo takes the process back", P.until("studio.S.b.make.process !== 'turning'", 30), P.js("studio.S.b.make.process"))
    for f in ("setup.json", "brief.json"): b = json.loads((d / f).read_text(encoding="utf-8")); b.pop("material", None); (d / f).write_text(json.dumps(b), encoding="utf-8")
    P.p.reload(); P.until("window.studio?.S.M && studio.S.sees === 'live'", 90); P.p.locator("#top").get_by_role("button", name="Make", exact=True).click(); row("^Order online").click(); ok("no material: it says so and offers no order", P.until("/The material is missing/.test(document.querySelector('#item').innerText) && !document.querySelector('#item .ordr, #item .vend, #item a[download]')", 10), item()); shot(P, "order-2-no-material")
    try: zipped(); code = 200
    except urllib.error.HTTPError as e: code = e.code
    ok("and the server gives none", code == 409, code); P.p.locator("#item").get_by_role("button", name="Choose the material").click(); ok("one click leads to the materials", P.until("studio.S.sel === 'material' || /Material/.test(document.querySelector('#item').innerText)", 10), item()); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def flat_stock(C, pw):
    """A square bar is no sheet and no plate: refused in plain words, and no shop for it. Milling is still open to it."""
    C.req("POST", "/api/examples/bar-that-yields", {}); P = Page(pw, C.url + "/studio.html?part=bar-that-yields"); P.until("window.studio?.S.M && studio.S.sees === 'live'", 90); P.p.locator("#top").get_by_role("button", name="Make", exact=True).click(); row = lambda n: P.p.locator("#tree").get_by_role("button", name=re.compile(n))
    for key, name in (("sheet_metal", "Sheet metal"), ("profile_2d", "Flat cutting")):
        P.js(f"studio.act.setProcess('{key}')"); ok(f"{name} is refused", P.until(f"studio.S.b.dfm?.process === '{key}' && /Not a flat piece/.test(document.querySelector('#tree').innerText)", 90), P.text("#tree")); row("^Not a flat piece").click()
        ok("its card says why", P.until("/two parallel faces/.test(document.querySelector('#item').innerText)", 5), P.text("#item")); shot(P, f"flat-1-{key}"); row("^Order online").click(); ok("no shop is offered", P.until("/cannot make this shape/.test(document.querySelector('#item').innerText) && !document.querySelector('#item .vend')", 5), P.text("#item")); shot(P, f"flat-2-{key}")
    P.js("studio.act.setProcess('cnc_3axis')"); ok("milling has shops", P.until("studio.S.b.dfm?.process === 'cnc_3axis' && !!document.querySelector('#item .vend')", 90), P.text("#item")); ok("no error on the page", not P.bad, P.bad); P.b.close()


@section
def cad(_, pw):
    """The CAD programs are stand-ins (test_cadlink.py serve). Closed: a quiet sentence. Open: a new part from the list, the new shape and changed dimensions on the part, the setup stays."""
    q = subprocess.Popen([T.PY, "tests/test_cadlink.py", "serve"], cwd=HERE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        while not (ln := q.stdout.readline()).startswith("{"): assert ln, "the stand-in console did not start"
        at = json.loads(ln); model = Path(at["model"]); sw = lambda **k: model.write_text(json.dumps({**json.loads(model.read_text()), **k})); P = Page(pw, at["url"] + "/parts.html")
        P.p.locator("[data-do=cad]").click(); ok("closed SOLIDWORKS is a plain sentence", P.until("/SOLIDWORKS is not running/.test(document.querySelector('#cads').innerText)", 20), P.text("body")[:600]); shot(P, "cad-1-closed")
        sw(running=True); P.js("dispatchEvent(new Event('focus'))"); ok("back on the page, the open part is named", P.until("/Bar.SLDPRT is open/.test(document.querySelector('#cads').innerText)", 20), P.text("#cads")); shot(P, "cad-2-open"); P.p.locator("[data-do='take:solidworks']").click()
        ok("it opens as a new part", P.until("location.search === '?part=bar' && !!window.studio?.S.M", 90), P.js("location.href")); ok("with its link in the tree", P.until("/From SOLIDWORKS/.test(document.querySelector('#tree').innerText)", 10), P.text("#tree"))
        req = lambda m, p, b=None: json.loads(urllib.request.urlopen(urllib.request.Request(at["url"] + p, None if b is None else json.dumps(b).encode(), {"Content-Type": "application/json", "Origin": at["url"]}, method=m), timeout=60).read())
        ends = [f["id"] for f in req("GET", "/api/parts/bar")["faces"] if abs(f["area_mm2"] - 200) < 1]; ok("two end faces", len(ends) == 2, ends)
        req("POST", "/api/parts/bar/setup", {"setup": {"analysis": "static", "mesh": {"size_mm": 5, "refine": 1.5}, "convergence": {"probes": ["vm"], "tol_pct": 5}, "probes": {"vm": {"field": "S", "comp": "mises", "reduce": "max", "region": "ALL"}}, "criteria": {"stress_probe": "vm", "sf_required": 2}, "material": {"name": "6061-T6", "E_MPa": 68900, "nu": 0.33, "yield_MPa": 276, "density_t_mm3": 2.7e-9}, "regions": {"HELD": {"faces": [ends[0]]}, "TIP": {"faces": [ends[1]]}}, "bcs": [{"region": "HELD", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -50]}]}})
        P.p.reload(); P.until("!!window.studio?.S.M", 60); row = P.p.locator("#tree").get_by_role("button", name=re.compile("^From SOLIDWORKS")); row.click(); ok("the card says it is the same shape", P.until("/same shape/.test(document.querySelector('#item').innerText)", 20), P.text("#item")); shot(P, "cad-3-card")
        sw(dims={"D1@Bar": 160, "D2@Bar": 10}); P.js("dispatchEvent(new Event('focus'))"); ok("changed there: the row and the card say it", P.until("/changed/.test(document.querySelector('#tree').innerText) && /32,000/.test(document.querySelector('#item').innerText)", 20), P.text("#item")); shot(P, "cad-4-changed")
        P.p.get_by_role("button", name="Update shape").click(); vol = lambda v, t=60: P.until(f"Math.abs((studio.S.b?.props?.volume_mm3 || 0) - {v}) < 1", t); ok("one click takes the new shape", vol(32000), P.text("#item")); s = req("GET", "/api/parts/bar")["setup"]; ok("the support and the load are still there", len(s["bcs"]) == 1 and len(s["loads"]) == 1, s)
        P.p.locator("#cad-1").fill("12"); P.p.keyboard.press("Enter"); ok("a dimension changed here is set there", vol(38400) and json.loads(model.read_text())["dims"]["D2@Bar"] == 12, P.text("#item")); P.p.locator("#cad-0").fill("700"); P.p.keyboard.press("Enter")
        ok("a rebuild that fails is said, the shape stays", P.until("/could not rebuild/.test(document.querySelector('#item .no')?.innerText || '')", 30) and vol(38400, 2), P.text("#item")); shot(P, "cad-5-refused")
        P.js("document.activeElement.blur()"); P.p.keyboard.press("Control+z"); ok("Undo goes back to the shape before, and says what SOLIDWORKS still has to follow", vol(32000) and P.until("/You undid a change here/.test(document.querySelector('#item').innerText)", 10), P.text("#item")); shot(P, "cad-6-undone")
        sw(path="C:\\tmp\\Other.SLDPRT"); P.js("dispatchEvent(new Event('focus'))"); ok("another part in front is said", P.until("/Another part is in front/.test(document.querySelector('#item').innerText)", 20), P.text("#item")); sw(running=False); P.js("dispatchEvent(new Event('focus'))"); ok("closed again: a plain sentence", P.until("/not running/.test(document.querySelector('#item .mut').innerText)", 20), P.text("#item")); ok("no error on the page", not P.bad, P.bad); P.b.close()
    finally: q.terminate(); q.wait(20)


if __name__ == "__main__": sys.exit(T.run_sections(SECTIONS))  # run_tests.py knows a browser test by the word playwright
