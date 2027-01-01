"""The live page's routes and the MCP tools that write the same event log. Run from the repository folder: pixi run python tests/test_studio.py
Part 1 runs the console in this process with a stand-in for the solver, so what is solved, and when, is known. Part 2 starts the MCP server as its
own process and solves the rocker arm for real."""
import asyncio, http.client, json, multiprocessing, os, re, shutil, socket, subprocess, sys, tempfile, threading, time
from pathlib import Path
from testkit import FAIL, free_port, ok

HERE = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="studio-test-")); PARTS = TMP / "parts"; PARTS.mkdir()


PORT, MCP = free_port(), free_port()
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), PORT=str(PORT), MCP_PORT=str(MCP), ENGINE_LOCK=str(TMP / "engine.lock"), RATCHET_NO_UPDATE_CHECK="1"); os.environ.pop("ENGINE_LOCK_HELD", None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit
import dims, events, jobs, live, studio, surface
import server as con



def until(f, s=10):
    t = time.time() + s
    while time.time() < t:
        if v := f(): return v
        time.sleep(0.01)
    return f()


ORIGIN = f"http://127.0.0.1:{PORT}"
def req(method, path, body=None, origin=ORIGIN, raw=False):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    c.request(method, path, None if body is None else json.dumps(body).encode(), {**({"Content-Type": "application/json"} if body is not None else {}), **({"Origin": origin} if origin else {})})
    r = c.getresponse(); b = r.read(); c.close()
    return r.status, b if raw else json.loads(b)


class Listener:
    """A page: reads the part's event stream in a thread. got: [(kind, data, id, time received)]"""
    def __init__(self, pid, last=None):
        self.got = []; self.c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
        self.c.request("GET", f"/api/parts/{pid}/events", headers={"Last-Event-ID": str(last)} if last is not None else {})
        self.sock = self.c.sock; self.r = self.c.getresponse(); self.t = threading.Thread(target=self.run, daemon=True); self.t.start()
        until(lambda: self.kind("hello")); self.key = self.kind("hello")[0]["page"]
    def run(self):
        d = {}
        try:
            for l in self.r:
                l = l.decode("utf-8").rstrip("\n")
                if l.startswith(":"): continue
                if l: k, v = l.split(": ", 1); d[k] = v
                elif d: self.got.append((d["event"], json.loads(d["data"]), int(d["id"]) if "id" in d else None, time.time())); d = {}
        except (OSError, ValueError, AttributeError): pass
    def kind(self, k): return [d for n, d, i, t in self.got if n == k]
    def close(self):
        try: self.sock.shutdown(socket.SHUT_RDWR)
        except OSError: pass
        self.sock.close(); self.r.close()


BLOCK = '''import json
DIMS = [{"name": "W", "value": 20, "min": 5, "max": 60, "step": 1}, {"name": "H", "label": "Height", "value": 10, "min": 5, "max": 30, "step": 0.5, "handle": {"faces": [6], "dir": [0, 0, 1]}}]
P = {**{d["name"]: d["value"] for d in DIMS}, **json.load(open("params.json"))}
from build123d import Box
part = Box(100, P["W"], P["H"])
'''
SETUP = {"material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 5}, "regions": {"A": {"faces": [1]}, "B": {"faces": [2]}},
         "bcs": [{"region": "A", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "B", "vector": [0, 0, -500]}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}}


def part(n):
    pd = PARTS / n
    for d in ("cad", "inputs", ".mcp"): (pd / d).mkdir(parents=True)
    (pd / "cad" / "part.py").write_text(BLOCK, encoding="utf-8"); (pd / "cad" / "params.json").write_text("{}"); con.wj(pd / "setup.json", SETUP)
    con.wj(pd / "brief.json", {"part": n, "title": n, "objective": "analysis"}); return pd


# ---------------------------------------------------------------- part 1: the stand-in solver
SOLVED, GATE, real = [], threading.Event(), live.request
def fake(job, on_level=None, timeout=600):
    SOLVED.append(job.get("params") or dims.values(job["part"])); GATE.wait(20)
    P = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, len(SOLVED)]]; T = [[0, 1, 2], [0, 1, 3]]
    import numpy as np
    pd = Path(job["part"]); surface.write(str(pd / ".mcp" / "live.bin"), {"level": "live", "topology": "same", "drag": bool(job.get("drag")), "params": SOLVED[-1]}, np.array(P, "f4"), np.arange(4, dtype="f4"), np.array(T, "u4"), np.array([1, 2], "i4"))
    return {"rc": 0, "level": {"probes": {"vm": 1.0}, "sf": 2.0}, "refined": None, "error": None, "log": [], "times": {}}


def page_tests():
    live.request = fake; GATE.set(); pd = part("block"); U = "/api/parts/block"
    s, b = req("GET", U + "/dims"); ok("dims route: the declared list", s == 200 and [(d["name"], d["value"], d["max"]) for d in b["dims"]] == [("W", 20, 60), ("H", 10, 30)], b)
    s, b = req("POST", U + "/dims", {"params": {"H": 40}}); ok("dims route: a value outside the limits is refused with one sentence", s == 422 and b["error"] == "Height (H) must be between 5 and 30 mm, so 40 mm was not applied.", b)
    con.wj(pd / "cad" / "faces.json", [{"id": 1}, {"id": 3}]); con.wj(pd / "cad" / "facemap.json", {"lost": {"2": "face 2 (plane at [1.5, -2.0, 30.0] mm, area 40 mm2) has no partner"}}); lf = req("GET", U)[1]["lost_faces"]
    ok("a load whose face is gone is named, with the place the face had", len(lf) == 1 and (lf[0]["id"], lf[0]["key"], lf[0]["faces"], lf[0]["at"]) == ("load/0", "scope", [2], [1.5, -2.0, 30.0]), lf); [(pd / "cad" / f).unlink() for f in ("faces.json", "facemap.json")]
    ok("a foreign origin is refused", req("POST", U + "/dims", {"params": {"H": 12}}, origin="http://evil.example")[0] == 403 and dims.values(pd)["H"] == 10)
    L = Listener("block"); ok("hello carries a page key and the last id", L.key and L.kind("hello")[0]["last_id"] == 0, L.got)
    ok("page open is read from the connection", until(lambda: events.page_open(pd)))
    s, b = req("POST", U + "/dims", {"params": {"H": 12}}); ok("a release changes the part", s == 200 and b["event"]["what"] == "Height 10 -> 12" and dims.values(pd)["H"] == 12, b)
    ok("the page hears of it, then of its result", until(lambda: [c for c in L.kind("change") if c.get("of") == b["event"]["id"] and c["result"]["ok"]]), L.got)
    ok("the page hears of the live surface", until(lambda: L.kind("live")) and L.kind("live")[-1]["level"] == "live", L.got)

    # an overtaken drag: the solver is busy with the first value while four more arrive
    until(lambda: not studio._WAIT); time.sleep(0.1); SOLVED.clear(); GATE.clear(); n = events.last_id(pd)
    for h in (13, 14, 15, 16, 17): req("POST", U + "/drag", {"params": {"H": h}}); h == 13 and until(lambda: SOLVED)
    ok("a drag writes nothing to the part or its log", dims.values(pd)["H"] == 12 and events.last_id(pd) == n)
    try: events.change(pd, "ai", params={"H": 20}); got = "changed"
    except events.Refused as ex: got = str(ex)
    ok("the AI cannot change what the user is dragging", "The user is changing H right now" in got, got)
    GATE.set(); until(lambda: len(SOLVED) == 2); time.sleep(0.2)
    ok("overtaken values are never solved", [x["H"] for x in SOLVED] == [13, 17], SOLVED)
    GATE.clear(); req("POST", U + "/drag", {"params": {"H": 18}}); until(lambda: len(SOLVED) == 3); req("POST", U + "/drag", {"params": {"H": 19}}); s, b = req("POST", U + "/dims", {"params": {"H": 19}}); GATE.set()
    until(lambda: len(SOLVED) == 4); time.sleep(0.2); ok("the release replaces the drag value that still waits", [x["H"] for x in SOLVED] == [13, 17, 18, 19] and events.dragging(pd) == [], SOLVED)
    # the last value of a drag is still being read when the pointer is let go: it must not come back as a drag after the release
    until(lambda: not studio._WAIT); SOLVED.clear(); check, late, seen = dims.check, threading.Event(), threading.Event()
    def slow(pd_, P, *a, **k): P == {"H": 18} and (seen.set(), late.wait(10)); return check(pd_, P, *a, **k)
    req("POST", U + "/drag", {"params": {"H": 17}}); until(lambda: len(SOLVED) == 1); dims.check = slow; T = threading.Thread(target=req, args=("POST", U + "/drag", {"params": {"H": 18}})); T.start(); seen.wait(10); req("POST", U + "/dims", {"params": {"H": 19}}); late.set(); T.join(); dims.check = check
    until(lambda: len(SOLVED) == 2); time.sleep(0.2); ok("a drag value that is late is dropped: the part is no longer dragged, and the release is solved last", [x["H"] for x in SOLVED] == [17, 19] and events.dragging(pd) == [], (SOLVED, events.dragging(pd)))

    # a page is opened while a change still waits for the solver: the change keeps its place and gets its numbers
    until(lambda: not studio._WAIT); time.sleep(0.2); SOLVED.clear(); GATE.clear(); req("POST", U + "/dims", {"params": {"H": 20}}); until(lambda: SOLVED); s, b = req("POST", U + "/dims", {"params": {"H": 21}}); studio.opened(con, pd); GATE.set(); e = b["event"]["id"]
    ok("a page that opens does not take the place of a change that waits", until(lambda: [x for x in events.lines(pd) if x.get("of") == e]) and [x["result"] for x in events.lines(pd) if x.get("of") == e][0]["ok"], [x for x in events.lines(pd) if x.get("of") == e])
    req("POST", U + "/dims", {"params": {"H": 19}}); until(lambda: not studio._WAIT); time.sleep(0.2)

    # the quick result of an earlier change is logged while a later one is being solved: that one brings the finer numbers itself
    time.sleep(2.5); until(lambda: not studio._WAIT); e = events.last_id(pd); SOLVED.clear(); GATE.clear(); req("POST", U + "/dims", {"params": {"H": 22}}); until(lambda: SOLVED); events.result(pd, e, {"ok": True, "level": "live"}); time.sleep(2.6); GATE.set(); time.sleep(0.8)
    ok("a change that is being solved is not solved a second time", len(SOLVED) == 1, SOLVED); req("POST", U + "/dims", {"params": {"H": 19}}); until(lambda: not studio._WAIT); time.sleep(0.2)

    # an update that failed on a fault, not on the part's shape: asked again by itself once, and only what failed twice is said
    def falls(n, rc=2):  # the next n updates fail
        def f(job, on_level=None, timeout=600):
            if len(SOLVED) >= n: return fake(job, on_level, timeout)
            SOLVED.append(job.get("params") or dims.values(job["part"])); return {"rc": rc, "error": "It fell over.", "level": None, "log": [], "times": {}}
        return f
    said = lambda e: [x["result"].get("ok") for x in events.lines(pd) if x.get("of") == e and x.get("result")]; t0 = len(L.kind("trouble"))
    SOLVED.clear(); live.request = falls(1); e = req("POST", U + "/dims", {"params": {"H": 23}})[1]["event"]["id"]; ok("an update that failed is asked for again by itself, and nobody hears of the first try", until(lambda: said(e)) and said(e) == [True] and len(SOLVED) == 2 and len(L.kind("trouble")) == t0, (said(e), SOLVED, L.kind("trouble")[t0:]))
    SOLVED.clear(); live.request = falls(9); e = req("POST", U + "/dims", {"params": {"H": 24}})[1]["event"]["id"]; ok("the second failure is said, with the word that it was the second", until(lambda: len(L.kind("trouble")) > t0) and L.kind("trouble")[-1].get("again") is True and said(e) == [False], (said(e), L.kind("trouble")[t0:])); time.sleep(studio.AGAIN_S + 1); ok("and there is no third try", len(SOLVED) == 2 and len(L.kind("trouble")) == t0 + 1, SOLVED)
    SOLVED.clear(); live.request = falls(1); e = req("POST", U + "/dims", {"params": {"H": 25}})[1]["event"]["id"]; until(lambda: SOLVED); time.sleep(0.2); e2 = req("POST", U + "/dims", {"params": {"H": 26}})[1]["event"]["id"]; ok("a change of the part takes the place of the second try", until(lambda: said(e2)) and said(e2) == [True] and said(e) == [None] and [x["H"] for x in SOLVED] == [25, 26], (said(e), said(e2), SOLVED))
    SOLVED.clear(); live.request = falls(1, 5); e = req("POST", U + "/dims", {"params": {"H": 27}})[1]; ok("what was refused for a reason is said at once, not tried again", until(lambda: len(L.kind("trouble")) == t0 + 2) and "again" not in L.kind("trouble")[-1] and len(SOLVED) == 1, (e, SOLVED, L.kind("trouble")[t0:]))
    live.request = fake; req("POST", U + "/dims", {"params": {"H": 19}}); until(lambda: not studio._WAIT); time.sleep(0.2)
    e, e2 = (events.change(pd, "user", params={"H": h}) for h in (20, 21)); live.request = lambda *a, **k: {"rc": 0, "event": e2["id"], "refined": {"probes": {"vm_max": 7.0}, "mass_kg": 1.0, "refined": True}}; live.run_change(pd, e, refine=True); live.request = fake
    ok("the finer numbers of an update that read a later change go to that change", said(e["id"]) == [None] and [l["result"] for l in events.lines(pd) if l.get("of") == e2["id"] and l["result"].get("level") == "refined" and l["result"]["probes"] == {"vm_max": 7.0}], events.lines(pd)[-4:])

    half = {"rc": 0, "event": e2["id"], "sure": False, "refined": {"probes": {"vm_max": 9.0}, "mass_kg": 2.0, "refined": True}}; n = len(events.lines(pd)); live.request = lambda *a, **k: half; studio._refine(pd, e2["id"]); live.run_change(pd, e2, refine=True); live.request = fake
    ok("numbers of a shape that was still being written go to no step", [l["result"] for l in events.lines(pd)[n:]] == [{"ok": None, "overtaken": True}], events.lines(pd)[n:])

    # a long update holds the solver when a check starts: the check gets it within seconds, and the numbers come without another change
    py = lambda code, *a: subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(HERE)!r}); import jobs, oskit, time; " + code, *a], stdout=subprocess.PIPE, text=True); worker, ends = live._worker, []
    def busy():
        p = py("f = oskit.open_lock(); oskit.lock(f); print(1, flush=True); time.sleep(60)"); p.stdout.readline(); a, b = multiprocessing.Pipe(); b.send(("turn", None)); ends.append(b); live._W.update(p=p, c=a); return a
    live._worker = busy
    for whose, want in ((pd, [None]), (PARTS / "another", [True])):
        until(lambda: not studio._WAIT); SOLVED.clear(); ends.clear(); first = [real]; live.request = lambda *a, **k: (first.pop() if first else fake)(*a, **k)
        e = req("POST", U + "/dims", {"params": {"H": 28 if whose is pd else 29}})[1]["event"]["id"]; until(lambda: ends); t0 = time.time(); p = py("jobs.wait_turn(pd=sys.argv[1]); print('has it')", str(whose)); out = p.communicate(timeout=90)[0]; dt = time.time() - t0
        ok(f"a check of {'this' if whose is pd else 'another'} part gets the solver from a long update", "has it" in out and dt < 25, (dt, out)); ok("and the update comes again after it", until(lambda: SOLVED and said(e), 40) and said(e) == want, (said(e), SOLVED))
    live._worker = worker; live.stop(); live.request = fake; req("POST", U + "/dims", {"params": {"H": 19}}); until(lambda: not studio._WAIT); time.sleep(0.2)

    # a setup that still lacks what its analysis needs is waited for: a solve of it could only fail
    f = pd / "setup.json"; full = con.rj(f); go = lambda **k: (con.wj(f, {**{x: v for x, v in full.items() if x not in ("loads", "bcs", "criteria")}, **k}), studio.solvable(con, pd))[1]; hot = {"region": "ALL", "temperature_C": 20}; held = {"region": "ALL", "dofs": [1, 2, 3]}
    got = [go(analysis="thermal", bcs=[]), go(analysis="thermal", bcs=[hot]), go(analysis="thermal", bcs=[], time={"end_s": 9, "dt_s": 1}), go(analysis="modal", bcs=[]), go(analysis="modal", bcs=[], modes=8), go(analysis="modal", bcs=[held]), go(analysis="thermal_stress", bcs=[hot]), go(analysis="thermal_stress", bcs=[hot, held])]; con.wj(f, full)
    ok("no heat run without a temperature, no frequencies or heat stress without a support", got == [False, True, True, False, True, True, False, True], got)

    # the binary surface
    s, b = req("GET", U + "/live", raw=True); h, A = surface.arrays(b); ok("live surface: positions, stress, triangles, faces", s == 200 and set(A) == {"positions", "stress", "triangles", "faces"} and A["positions"].shape == (4, 3) and "verdict" not in h, h)
    def twice():  # a refined result may land between the two reads: then both are read again
        b = req("GET", U + "/live", raw=True)[1]; b2 = req("GET", U + "/live?topology=same", raw=True)[1]; return (b, b2) if surface.header(b)[0]["version"] == surface.header(b2)[0]["version"] else None
    b, b2 = until(twice); (h, _), (h2, A2) = surface.arrays(b), surface.arrays(b2); ok("same mesh structure: only positions and stress", set(A2) == {"positions", "stress"} and h2["version"] == h["version"] and len(b2) < len(b), h2)
    ok("another structure: everything again", set(surface.arrays(req("GET", U + "/live?topology=old", raw=True)[1])[1]) == set(A))
    ok("no checked level without a full run", req("GET", U + "/live?level=checked")[0] == 404)
    # a check starts between the word that there is a checked result and the page's request for it
    q = PARTS / "again"; shutil.copytree(HERE / "console/fixtures/demo-part", q); now = time.time(); [os.utime(f, (now, now)) for f in sorted(q.rglob("*"), key=lambda f: f.name == "results.json") if f.is_file()]
    more = ["/api/parts/again/series", "/api/parts/again/frames", "/api/parts/again/frames/fine"]; was = [req("GET", x, raw=True) for x in more]
    a, had = req("GET", "/api/parts/again/live?level=checked", raw=True); jobs.set_aside(q); (q / "viz" / "fine.json").write_text("{}"); shutil.rmtree(q / ".mcp" / "frames"); now = [req("GET", x, raw=True) for x in more]; ok("its curves and pictures stay too while the check runs", [x[0] for x in was] == [200] * 3 and now == was, [(x[0], len(x[1])) for x in was + now])
    s, b = req("GET", "/api/parts/again/live?level=checked", raw=True)
    ok("the checked result is still there for the page while the next check runs", a == s == 200 and b == had, (a, s))
    # the page reads the part while the check takes its pictures away
    P, moved, stat = "/api/parts/again", [], Path.stat
    def going(f, **k):
        if f.suffix == ".png" and not moved: moved.append(f); f.unlink()
        return stat(f, **k)
    shutil.copytree(q / ".mcp/prev/pics", q / "pics", dirs_exist_ok=True); Path.stat = going
    try: s, b = req("GET", P)
    finally: Path.stat = stat
    ok("a picture that goes while the part is read does not fail the read", s == 200 and moved, (s, b, moved))
    time.sleep(0.05); events.change(q, "user", setup={**json.loads((q / "setup.json").read_text(encoding="utf-8")), "temperature_C": 80}); s, b = req("GET", "/api/parts/again/live?level=checked", raw=True); ok("but not once the setup is another one", s == 404, s)
    shutil.rmtree(q)

    # a lost connection: what happened meanwhile arrives after the reconnect, once
    last = max(i for k, d, i, t in L.got if i); L.close()
    ok("the lost connection closes the page", until(lambda: not events.page_open(pd)))
    events.change(pd, "ai", params={"W": 25}, reason="stiffer"); c = events.change(pd, "ai", params={"W": 26})
    L = Listener("block", last); until(lambda: len(L.kind("change")) >= 2)
    ok("catch-up after a lost connection", [d["id"] for d in L.kind("change")] == list(range(last + 1, c["id"] + 1)) and L.kind("change")[0]["reason"] == "stiffer", L.kind("change"))

    # the AI's setup change waits for the click
    S2 = {**SETUP, "loads": [{"type": "force", "region": "B", "vector": [0, 0, -900]}]}; e = events.change(pd, "ai", setup=S2)
    ok("a load change waits as a card", e["status"] == "pending" and until(lambda: [p for d in L.kind("state") for p in d["pending"] if p["id"] == e["id"]]), e)
    A_ = f"{U}/changes/{e['id']}/approve"
    ok("approve needs the page's own key", req("POST", A_, {})[0] == 403 and req("POST", A_, {"page": "x"})[0] == 403 and req("POST", A_, {"page": L.key}, origin=None)[0] == 403)
    s, b = req("POST", A_, {"page": L.key}); ok("the click makes the change", s == 200 and json.loads((pd / "setup.json").read_text())["loads"][0]["vector"][2] == -900 and b["event"]["who"] == "ai" and b["event"]["confirmed"] == "click", b)
    s, b = req("POST", U + "/undo", {}); ok("undo takes it back", s == 200 and json.loads((pd / "setup.json").read_text()) == SETUP, b)
    s, b = req("POST", U + "/undo", {"to": 0}); ok("go to the first step", s == 200 and dims.values(pd) == {"W": 20, "H": 10}, b)
    ok("no such step", req("POST", U + "/undo", {"to": 9999})[0] == 422)
    ok("pause needs the page's key", req("POST", U + "/pause", {"on": True})[0] == 403 and req("POST", U + "/pause", {"on": True, "page": L.key})[0] == 200 and events.paused(pd))
    ok("the AI hears of the undo", "Back to the start" in events.news(pd)); e = events.change(pd, "ai", params={"W": 30}); ok("paused: a dimension waits too", e["status"] == "pending" and dims.values(pd)["W"] == 20)
    req("POST", U + "/pause", {"on": False, "page": L.key})
    n = len(SOLVED); s, b = req("POST", U + "/setup", {"setup": S2}); ok("a setup saved on the page is an event and is solved again", s == 200 and until(lambda: len(SOLVED) > n) and until(lambda: any(re.search(r"^(Remote f|F)orce on .* -> ", c.get("what", "")) and c["who"] == "user" for c in L.kind("change"))), b)

    # two writers at once, over the routes and in the module
    t = [threading.Thread(target=lambda i=i: req("POST", U + "/dims", {"params": {"W": 30 + i}}) if i % 2 else events.change(pd, "engine", params={"H": 10 + i})) for i in range(10)]
    [x.start() for x in t]; [x.join() for x in t]; ids = [l["id"] for l in events.lines(pd)]
    ok("two writers at once: one gapless order", ids == list(range(1, len(ids) + 1))); st = {"W": 20, "H": 10}
    for l in events.lines(pd):
        if "of" not in l and l["status"] == "done": [st.pop(k, None) for k in l["before"].get("params", {})]; st.update(l["after"].get("params", {}))
    ok("replaying the log gives the part", {**{"W": 20, "H": 10}, **st} == dims.values(pd), (st, dims.values(pd)))
    # a check that waits in the queue: the stream asks how far it is every 0.4 s, and one look remembers what it read
    q = part("waits"); con.wj(q / ".mcp" / "job.json", {**oskit.process(), "started": time.time()}); (q / ".mcp" / "engine.out").write_text("[queue] waiting for another part's run to finish\n")
    look, read, N = studio.check, Path.read_text, []
    def counted(c, pd_):
        if pd_ != q.resolve() or N: return look(c, pd_)
        me, n = threading.get_ident(), [0]
        def reading(self, *a, **k): n[0] += threading.get_ident() == me; return read(self, *a, **k)
        Path.read_text = reading
        try: got = look(c, pd_); as_run = n[0]; memo, c._MEMO.d = getattr(c._MEMO, "d", None), None; n[0] = 0; plain = look(c, pd_); c._MEMO.d = memo
        finally: Path.read_text = read
        N.extend([got["state"], plain["state"], as_run, n[0]]); return got
    studio.check = counted; W = Listener("waits"); until(lambda: N); studio.check = look; W.close()
    ok("the stream's look at a queued check opens less than half the files it does without the memory", N[:2] == ["queued", "queued"] and N[2] * 2 < N[3], N)
    L.close(); live.request = real


# ---------------------------------------------------------------- part 2: a real MCP client and a real solve
async def mcp_tests():
    import httpx2
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client
    async def call(c, tool, **a):
        r = await c.call_tool(tool, a); return bool(getattr(r, "is_error", getattr(r, "isError", False))), "\n".join(x.text for x in r.content if x.type == "text")
    th = asyncio.to_thread
    s, b = await th(req, "POST", "/api/examples/rocker-arm", {}); pid = b.get("part"); ok("the rocker arm opens as a part", s == 201 and pid, b)
    pd = PARTS / pid; U = f"/api/parts/{pid}"; L = await th(Listener, pid)
    async with Client(streamable_http_client(f"http://127.0.0.1:{MCP}/mcp", http_client=httpx2.AsyncClient(timeout=300))) as c:
        bad, t = await call(c, "get_dimensions", part_id=pid); ok("get_dimensions", not bad and {d["name"] for d in json.loads(t)} >= {"T", "R_IN"}, t)
        bad, t = await call(c, "update_part", part_id=pid, params={"T": 999}); ok("update_part: limits", bad and "must be between" in t, t)
        t0 = time.time(); job = asyncio.create_task(call(c, "update_part", part_id=pid, params={"T": 9}, reason="Less stress in the web"))
        ev = await th(until, lambda: [(d, t) for k, d, i, t in L.got if k == "change" and d.get("who") == "ai"]); dt = ev[0][1] - t0 if ev else None
        print(f"     update_part call -> listening page: {dt and round(dt * 1000)} ms")
        ok("an update_part call reaches the page within 0.2 s", dt is not None and dt < 0.2, dt)
        ok("its event says who, what and why", ev and (ev[0][0]["what"], ev[0][0]["reason"]) == ("Plate thickness 8 -> 9", "Less stress in the web"), ev)
        s, b = await th(req, "POST", U + "/dims", {"params": {"R_LIGHT": 7}}); ok("the user edits while the AI's update runs", s == 200, b)
        bad, t = await job; ok("update_part answers with the preview, and with what the user changed", not bad and "vm_max" in t and "the user changed this part: Lightening hole radius 6 -> 7" in t, t)
        ok("the page gets the solved surface", await th(until, lambda: [d for d in L.kind("live") if d["level"] in ("live", "refined")], 60), L.got[-3:])
        bad, t = await call(c, "update_part", part_id=pid, params={"T": 10}); eid = events.history(pd)[-1]["id"]
        ok("a quick result is refined by itself while a page is open", not bad and await th(until, lambda: [e for e in events.lines(pd) if e.get("of") == eid and (e.get("result") or {}).get("level") == "refined"], 300), (t, events.lines(pd)[-3:]))   # five times the preview's work: minutes on a busy machine
        S = json.loads((pd / "setup.json").read_text()); S["loads"] = [{**l, "force": [2 * x for x in l["force"]]} for l in S["loads"]]; was = (pd / "setup.json").read_bytes()
        bad, t = await call(c, "inspect_part", part_id=pid); ok("inspect_part reads a part with its own part.py", not bad and "14 faces" in t, t)
        bad, t = await call(c, "submit_job", part_id=pid, setup=S, reason="Double load"); P = events.pending(pd); ok("submit_job: a load change waits for the click, and its card names only what differs", not bad and P and [x[0] for x in P[0]["lines"]] == ["loads[0].force"] and "material" not in P[0]["what"] and "only when the user clicks" in t and (pd / "setup.json").read_bytes() == was, t)
        bad, t = await call(c, "submit_job", part_id=pid, setup=S, confirm=P[0]["id"] if P else 1); ok("the AI cannot confirm its own change while the page is open", bad and "only the user's click there counts" in t and (pd / "setup.json").read_bytes() == was, t)
        L.close(); await th(until, lambda: not events.page_open(pd))
        bad, t = await call(c, "submit_job", part_id=pid, setup=S, confirm=P[0]["id"] if P else 1); ok("a card made for the page is not confirmed in the chat later", bad or "ask" in t and (pd / "setup.json").read_bytes() == was, t)
        bad, t = await call(c, "submit_job", part_id=pid, setup=S); P = events.pending(pd); ok("no page open: the reply asks for the chat", not bad and P and f"confirm={P[-1]['id']}" in t, t)
        bad, t = await call(c, "submit_job", part_id=pid, setup=S, confirm=P[-1]["id"]); E = events.history(pd); ok("confirmed in the chat: marked and submitted", not bad and t.startswith("Submitted") and any(e.get("confirmed") == "chat" for e in E), t)
        await call(c, "cancel_job", part_id=pid); f = pd / "setup.json"; good = json.loads(f.read_text()); await th(until, lambda: not con.job_live(pd), 30)
        f.write_bytes(b"\0" * f.stat().st_size)  # what a power cut can leave
        bad, t = await call(c, "get_setup", part_id=pid); ok("a damaged setup: get_setup names it and gives the last good one", "setup.json of this part is damaged" in t and json.dumps(good, indent=1) in t, t[:300])
        bad, t = await call(c, "get_dimensions", part_id=pid); ok("a damaged setup: every reply about the part says so", not bad and "is damaged" in t, t[-300:])
        bad, t = await call(c, "update_part", part_id=pid, params={"T": 9}); ok("a damaged setup: no run starts on it", bad and "Nothing was started" in t and dims.values(pd)["T"] == 10, t)
        s, b = await th(req, "GET", U); ok("a damaged setup: the page is told, with the offer", s == 200 and [(d["file"], d["good"]) for d in b["damaged"]] == [("setup.json", good)], b.get("damaged"))
        s, b = await th(req, "POST", U + "/solve", {"mode": "coarse"}); ok("a damaged setup: the console's solve names it", s == 409 and "is damaged" in b["error"], (s, b))
        s, b = await th(req, "POST", U + "/restore", {}); ok("a damaged setup: put back", s == 200 and json.loads(f.read_text()) == good, (s, b))
        bad, t = await call(c, "get_setup", part_id=pid); ok("a damaged setup: whole again", "cannot be read" not in t and "\"loads\"" in t, t[:300])


if __name__ == "__main__":
    srv = con.Server(("127.0.0.1", PORT), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    log = open(TMP / "mcp.log", "w"); m = subprocess.Popen([sys.executable, str(HERE / "mcp_server.py")], cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    try:
        page_tests()
        if "--no-solve" not in sys.argv:
            until(lambda: socket.socket().connect_ex(("127.0.0.1", MCP)) == 0, 90); asyncio.run(mcp_tests())
    finally:
        live.stop(); oskit.kill_tree(m.pid)
    print(f"\n{'FAILED' if FAIL else 'ok'}: {len(FAIL)} failure(s)"); sys.exit(bool(FAIL))
