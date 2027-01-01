"""The Studio page in a real browser: open, drag, let go, a shape that cannot be made, History, a change by the AI, a change that waits for a yes.
Run from app/ with a Python that has Playwright and chromium: python tests/test_studio_page.py   (the console runs in the pixi environment and solves the rocker arm for real)"""
import json, os, re, shutil, socket, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
try: from playwright.sync_api import sync_playwright
except ImportError: sync_playwright = None

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "tests")); import testkit; from testkit import FAIL, ok
PY = testkit.pixi_python()


class Con:
    """A console of its own: its own port, data folder and engine lock."""
    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="studio-page-")); self.parts = self.tmp / "parts"; self.parts.mkdir()
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
        self.env = {**os.environ, "RATCHET_HOME": str(self.tmp), "DATA_HOME": str(self.tmp), "PARTS_DIR": str(self.parts), "PORT": str(self.port), "CONSOLE_PORT": str(self.port), "ENGINE_LOCK": str(self.tmp / "engine.lock"), "RATCHET_NO_UPDATE_CHECK": "1"}; self.env.pop("ENGINE_LOCK_HELD", None)
        self.url = f"http://127.0.0.1:{self.port}"; self.log = open(self.tmp / "console.txt", "wb")
        self.p = subprocess.Popen([PY, "console/server.py"], cwd=HERE, env=self.env, stdin=subprocess.PIPE, stdout=self.log, stderr=self.log)
        for _ in range(300):
            try: self.req("GET", "/api/version"); break
            except OSError: time.sleep(0.2)
    def req(self, method, path, body=None):
        r = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Origin": self.url}, method=method)
        with urllib.request.urlopen(r, timeout=60) as f: return json.loads(f.read())
    def ai(self, part, **change):
        """What the AI's tools do: the same call into events.py, from another process. Returns the event and when it was written (the clock of this PC)."""
        code = "import sys, json, time; sys.path.insert(0, '.'); import events; a = json.load(sys.stdin); t = time.time(); e = events.change(a.pop('pd'), 'ai', **a); print(json.dumps([e, t]))"
        r = subprocess.run([PY, "-c", code], cwd=HERE, env=self.env, input=json.dumps({"pd": str(self.parts / part), **change}), capture_output=True, text=True, timeout=60)
        if r.returncode: raise RuntimeError(r.stderr[-600:])
        return json.loads(r.stdout.strip().splitlines()[-1])
    def stop(self):
        if os.name == "nt": subprocess.run(["taskkill", "/PID", str(self.p.pid), "/T", "/F"], capture_output=True)  # this console and what it started, by its own number
        else: self.p.terminate()
        self.p.wait(20); self.log.close(); shutil.rmtree(self.tmp, ignore_errors=True)


# The page keeps a number and its unit together with a no-break space; a check reads it as a space, in the page and here
SPACES = """for (const [P, k] of [[HTMLElement.prototype, 'innerText'], [Node.prototype, 'textContent']]) { const d = Object.getOwnPropertyDescriptor(P, k);
Object.defineProperty(P, k, { ...d, get() { return d.get.call(this)?.replaceAll(String.fromCharCode(160), ' ') ?? null; } }); }"""


class Page:
    def __init__(self, pw, url, size=(1440, 900)):
        self.b = pw.chromium.launch(args=["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"] if os.name == "nt" else []); self.p = self.b.new_context(viewport={"width": size[0], "height": size[1]}).new_page(); self.p.add_init_script(SPACES); self.p.set_default_timeout(10000)
        self.bad = []; self.p.on("pageerror", lambda e: self.bad.append(str(e)[:300])); self.p.on("console", lambda m: self.bad.append(m.text[:300]) if m.type == "error" and "409" not in m.text and "422" not in m.text else None)
        self.p.goto(url, wait_until="domcontentloaded")
    def js(self, s):
        for left in range(20, -1, -1):
            try: return self.p.evaluate(s)
            except Exception as e:  # the page goes to another address in this moment: ask the new page, which may not be there yet
                if "context was destroyed" not in str(e) or not left: raise
                self.p.wait_for_load_state("domcontentloaded"); time.sleep(0.05)
    def until(self, s, t=30):
        e = time.time() + t
        while time.time() < e:
            if v := self.js(s): return v
            time.sleep(0.03)
        return self.js(s)
    def text(self, sel): return self.js(f"new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r(document.querySelector({json.dumps(sel)})?.innerText || ''))))")   # what stands there once the page has drawn its last change


def drag_slider(P, dim, to, steps=6, up=True):
    """The user's own way: press on the slider of a dimension, move, let go."""
    P.until(f"document.querySelector('#r-' + studio.S.rows.findIndex((r) => r.name === '{dim}'))?.getBoundingClientRect().width > 0", 10)   # the panel is drawn a moment after the click that opened it
    r = P.js(f"(() => {{ const e = document.querySelector('#r-' + studio.S.rows.findIndex((r) => r.name === '{dim}')), b = e.getBoundingClientRect(); return [b.left, b.top + b.height / 2, b.width, +e.min, +e.max, +e.value]; }})()"); m = P.p.mouse
    x = lambda v: r[0] + 6 + (r[2] - 12) * (v - r[3]) / (r[4] - r[3])
    m.move(x(r[5]), r[1]); m.down()
    for i in range(1, steps + 1): m.move(x(r[5] + (to - r[5]) * i / steps), r[1]); time.sleep(0.02)
    if up: m.up()


def tests(C, P):
    pid = "rocker-arm"; pd = C.parts / pid
    ok("the page opens and shows stress without a click", P.until("window.studio?.S.M && studio.S.sees === 'live' && studio.S.head?.max_MPa", 90), P.js("window.studio && studio.S.sees"))
    P.until("studio.S.head?.level === 'refined'", 60); sf0 = P.js("studio.S.head.sf")
    said = [(P.js(f"studio.S.head.stiff = {v}; studio.act.toggle('eachMass'); studio.act.toggle('eachMass')"), "The real deflection is probably larger" in P.text("#readout"))[1] for v in ("true", "false")]; ok("a mesh too coarse to bend like the part: the deflection says that it is too small, else not", any(t in P.text("#readout") for t in ("Deflection", "Move in")) and said == [True, False], (said, P.text("#readout")))
    was = P.js("studio.S.head.level"); seen = [(P.js(f"Object.assign(studio.S.head, {{ level: 'live', coarse: {c}, sf: {sf} }}); studio.act.toggle('eachMass'); studio.act.toggle('eachMass')"), P.text("#chip"), "rough mesh" in P.text("#readout"))[1:] for c, sf in (("true", 9), ("true", .5), ("false", 9))]; P.js(f"Object.assign(studio.S.head, {{ level: '{was}', coarse: false, sf: {sf0} }}); studio.act.toggle('eachMass'); studio.act.toggle('eachMass')")
    ok("a quick mesh too coarse at the peak: its stress with ~ and why, no safety factor; one already too low stays", re.search(r"~\d+ \S+\s+rough mesh", seen[0][0]) and "SF" not in seen[0][0] and seen[0][1] and "SF ~0.50" in seen[1][0] and "SF ~9.00" in seen[2][0] and not seen[2][1], seen)
    ok("no verdict before a check: the number has ~ and its level", re.search(r"SF ~\d\.\d\d\s+refined", P.text("#chip")), P.text("#chip"))
    top = P.text("#legend"); drag_slider(P, "T", 11, up=False)
    ok("new numbers while the pointer is still down", P.until("studio.S.head?.drag && studio.S.head.sf", 30), P.js("studio.S.head?.level")); ok("the colour scale stands still in a drag", P.text("#legend") == top, (top, P.text("#legend")))
    ok("the quick mesh names no range, the finer number comes after letting go", "% higher" not in P.text("#readout") and "Quick mesh" in P.text("#readout"), P.text("#readout"))
    ok("a thicker plate is safer, live", P.js("studio.S.head.sf") > sf0, (sf0, P.js("studio.S.head.sf"))); ok("nothing is written before letting go", not (pd / "cad" / "params.json").exists() or "T" not in json.loads((pd / "cad" / "params.json").read_text()))
    P.p.mouse.up(); t = time.time(); ok("letting go refines and makes one step", P.until("studio.S.head?.level === 'refined' && !studio.S.head.drag && studio.S.hist.length === 1", 120), (P.js("[studio.S.head?.level, studio.S.head?.drag, studio.S.head?.event, studio.S.waiting, studio.S.hist.length]"), (pd / ".mcp" / "page.json").read_text(), (pd / "log.jsonl").read_text(encoding="utf-8")[-600:])); print(f"     refined {time.time() - t:.0f} s after letting go"); T = json.loads((pd / "cad" / "params.json").read_text())["T"]
    ok("the finer mesh names no range either: the check decides", "% higher" not in P.text("#readout") and "Finer mesh" in P.text("#readout") and "check decides" in P.text("#readout"), P.text("#readout"))
    ok("the step says what changed", f"Plate thickness 8.0 → {T:.1f}" in P.text("#hist"), P.text("#hist"))
    n = P.js("studio.S.hist.length"); drag_slider(P, "R_LIGHT", 24, steps=1, up=False); ok("a shape that cannot be made says why", P.until("studio.S.bad?.why", 30), P.js("studio.S.bad")); P.p.mouse.up(); time.sleep(0.5)
    ok("the model stays the last that worked, and nothing is saved", P.js("studio.S.shown.R_LIGHT") == 6 and P.js("studio.S.hist.length") == n, P.js("[studio.S.shown, studio.S.hist.length]"))
    P.p.get_by_role("button", name=re.compile("^Go back to")).click(); ok("one click goes back to the last good value", P.until("!studio.S.bad && studio.S.dims.R_LIGHT === 6", 10), P.js("[studio.S.bad, studio.S.dims.R_LIGHT]"))
    P.p.get_by_role("button", name=re.compile("^Take back")).click(); ok("undo by click", P.until("studio.S.dims.T === 8", 10), P.js("studio.S.dims.T")); P.p.get_by_role("button", name=re.compile("^Forward again")).click(); ok("redo by click", P.until(f"studio.S.dims.T === {T}", 10), P.js("studio.S.dims.T"))
    P.until("!studio.S.waiting && studio.S.head?.level === 'refined'", 40)
    P.js("window.seenAt = 0; { const f = () => { if (studio.S.ai.moving) window.seenAt ||= Date.now() / 1000; else requestAnimationFrame(f); }; f(); }")
    e, t0 = C.ai(pid, params={"PUSH": 66}, reason="<img src=x onerror=window.hit=1> mount moved out"); at = P.until("window.seenAt", 10); print(f"     AI change -> first frame that shows it: {round((at - t0) * 1000)} ms")
    ok("a change by the AI moves the same model, with its reason as plain text", P.until("studio.S.dims.PUSH === 66", 5) and "<img src=x" in P.text("#ai") and not P.js("window.hit"), P.text("#ai")); ok("its step says AI", P.until("document.querySelector('#hist li.on .ai, #hist li.on [class*=ai]')", 5), P.text("#hist"))
    live = P.until(f"studio.S.head?.params?.PUSH === 66 && studio.S.head.sf", 5)  # the MCP tool solves it itself; the bare event does not have to
    P.p.get_by_role("button", name=re.compile("^Keep mine")).click(); ok("Keep mine takes it back and locks it", P.until("studio.S.dims.PUSH === 60 && studio.S.locks.includes('PUSH')", 10), P.js("[studio.S.dims.PUSH, studio.S.locks]"))
    try: C.ai(pid, params={"PUSH": 66}); no = "not refused"
    except RuntimeError as x: no = str(x)
    ok("the AI cannot change a locked dimension", "Refused" in no, no)
    S = json.loads((pd / "setup.json").read_text()); S["loads"][0]["force"] = [0, 0, 7000]; C.ai(pid, setup=S, reason="Landing load")
    ok("a load change by the AI waits, old and new in plain words", P.until("studio.S.pending.length === 1 && document.querySelector('#ai').innerText.includes('5,000 N → 7,000 N')", 15) and "loads[0]" not in P.text("#ai"), P.text("#ai"))
    P.p.get_by_role("button", name="Keep 5,000 N").press("Enter"); ok("no: the file is as it was", P.until("!studio.S.pending.length", 5) and json.loads((pd / "setup.json").read_text())["loads"][0]["force"][2] == 5000); ok("the button is gone, the keyboard goes on in the list", P.until("!!document.activeElement.closest('#tree')", 5), P.js("document.activeElement.outerHTML.slice(0, 200)")); C.ai(pid, setup=S, reason="Landing load again"); P.until("studio.S.pending.length === 1", 5)
    P.p.get_by_role("button", name="Change", exact=True).click(); ok("yes: the load is in the setup, and it is one step", P.until("!studio.S.pending.length && studio.S.b.setup.loads[0].force[2] === 7000", 10) and json.loads((pd / "setup.json").read_text())["loads"][0]["force"][2] == 7000 and P.until("document.querySelector('#hist').innerText.includes('5,000 N → 7,000 N')", 5), P.text("#hist"))
    P.until("!studio.S.waiting && !studio.S.drag", 40); n = P.js("studio.S.hist.length"); t = P.js("studio.S.dims.T"); r = P.p.locator("#r-" + str(P.js("studio.S.rows.findIndex((r) => r.name === 'T')"))); r.focus()
    for _ in range(4): r.press("ArrowRight"); time.sleep(0.15)
    ok("four arrow presses on a slider are one step", P.until(f"studio.S.hist.length > {n} && !studio.S.drag", 30) and not time.sleep(1.5) and P.js("studio.S.hist.length") == n + 1 and P.js("studio.S.dims.T") > t, P.js("[studio.S.hist.length, studio.S.dims.T]") + [n, t])
    P.js("void studio.act.offRow('load/0')"); ok("a load turned off is called that in History", P.until("/turned off/.test(document.querySelector('#hist').innerText)", 15), P.text("#hist")); P.js("void studio.act.offRow('load/0')"); P.until("/turned on/.test(document.querySelector('#hist').innerText)", 15)
    ok("no error on the page", not P.bad, P.bad)


def start(C, P):
    """The start page: the examples with what the textbook says, and what a report says about its writer. This page allows no eval, so everything waits through a locator."""
    p = P.p; seen = lambda sel, **k: p.locator(sel, **k).first.wait_for(timeout=10000) or True; p.goto(C.url + "/"); p.get_by_role("button", name="Examples", exact=True).click(); seen("#list .plist.ex tbody tr"); T = "#list .plist.ex tbody tr"
    want = C.req("GET", "/api/examples"); ok("every example has its row", p.locator(T).count() == len(want) >= 20, (p.locator(T).count(), len(want)))
    p.locator("#find").fill("buckling"); time.sleep(0.3); ok("the find field looks through them", 0 < p.locator(T).count() < len(want) and "Buckling" in p.locator(T).first.inner_text(), p.locator("#list").inner_text()); title = p.locator(T + " b").first.inner_text()
    p.locator(T + " button").first.click(); p.wait_for_url("**/studio.html?part=**", timeout=20000); ok("one click makes it a part and opens it", P.until("window.studio?.S.b?.setup?.analysis === 'buckle'", 30), (title, p.url))
    p.goto(C.url + "/settings.html"); seen("#onreport input"); box = p.locator("#onreport input"); box.nth(0).fill("Bracket Works"); box.nth(0).press("Tab"); box.nth(1).fill("A. Person"); box.nth(1).press("Tab"); p.locator("#say", has_text="Saved").wait_for(timeout=5000); time.sleep(0.5); S = C.req("GET", "/api/settings")["settings"]; ok("company and author are kept", (S["company"]["value"], S["author"]["value"]) == ("Bracket Works", "A. Person"), S)
    ok("no error on the start page", not P.bad, P.bad)


def run_sections(sections):  # the main of a studio test: one console per section, the ones named on the command line or all
    if not sync_playwright: print("SKIP: this Python has no Playwright"); return 0
    want = sys.argv[1:]
    with sync_playwright() as pw:
        for f in sections:
            if want and not any(w in f.__name__ for w in want): continue
            print("==", f.__name__, flush=True); C = Con()
            try: f(C, pw)
            except Exception as e: ok(f"{f.__name__} ran to its end", False, repr(e)[:900]); print((C.tmp / "console.txt").read_text(errors="replace")[-1200:])
            finally: C.stop()
    print(f"{len(FAIL)} failed" if FAIL else "all passed"); return 1 if FAIL else 0


def run_blocks(blocks):  # the same for a table of blocks
    if not sync_playwright: print("SKIP: this Python has no Playwright"); return 0
    for n in sys.argv[1:] or blocks:
        print(f"-- {n}", flush=True); C = Con()
        try:
            with sync_playwright() as pw: blocks[n](C, pw)
        except Exception as e: ok(f"{n} ran to its end", False, f"{type(e).__name__}: {str(e)[:600]}")
        finally: C.stop()
    print("\n".join([*(f"FAILED: {x}" for x in FAIL), f"{len(FAIL)} failed"]) if FAIL else "all passed"); return 1 if FAIL else 0


def main():
    if not sync_playwright: print("SKIP: this Python has no Playwright"); return 0
    C = Con()
    try:
        C.req("POST", "/api/examples/rocker-arm", {}); f = C.parts / "rocker-arm" / "cad" / "part.py"; t = f.read_text(encoding="utf-8"); f.write_text(re.sub(r'("name": "R_LIGHT".*?"max": )9\.0', r"\g<1>30.0", t), encoding="utf-8")  # a hole this big cuts the pushrod bore
        with sync_playwright() as pw:
            P = Page(pw, C.url + "/studio.html?part=rocker-arm")
            try: tests(C, P); start(C, P)
            finally: P.b.close()
    finally: C.stop()
    print(f"{len(FAIL)} failed" if FAIL else "all passed"); return 1 if FAIL else 0


if __name__ == "__main__": sys.exit(main())
