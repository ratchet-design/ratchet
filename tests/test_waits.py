"""What the page does and says while there is no finished result: the server does not answer, a check is stopped or waits its turn. The page's own functions in node, without a browser or a solve.
Run from app/: python tests/test_waits.py"""
import json, shutil, subprocess, sys
from pathlib import Path
from testkit import FAIL, ok

HERE = Path(__file__).resolve().parents[1]

JS = r"""
const el = () => new Proxy(function () {}, { get: (t, k) => (k === Symbol.toPrimitive ? () => '' : k === 'then' ? undefined : k === 'length' ? 0 : k === Symbol.iterator ? [][Symbol.iterator].bind([]) : el()), apply: () => el(), set: () => true });
Object.assign(globalThis, { localStorage: { getItem: () => null, setItem() {} }, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {}, ResizeObserver: class { observe() {} }, requestAnimationFrame: (f) => setTimeout(f, 0), location: { search: '', href: '' } }); globalThis.window = globalThis; globalThis.document = el();
let mode = 'off'; const J = (status, d) => ({ ok: status < 300, status, headers: { get: () => 'application/json' }, json: async () => d, text: async () => '', arrayBuffer: async () => new ArrayBuffer(0) });
globalThis.fetch = async (url) => { if (mode === 'off') throw new Error('off'); if (mode === 'bad') return J(500, { error: 'The disk is full.' }); if (/parts\/none/.test(url)) return J(404, { error: 'x' }); if (/\/dims$/.test(url)) return J(200, { dims: [] }); return J(200, { ok: true, setup: null }); };
const wait = (ms) => new Promise((r) => setTimeout(r, ms)), out = {}, { S, act, begin } = await import('./console/static/studio/store.js');
"""
def node(js):
    r = subprocess.run(["node", "--input-type=module", "-e", JS + js + "\nconsole.log('@' + JSON.stringify(out)); process.exit(0);"], cwd=HERE, capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode: return {"error": r.stderr[-900:]}
    return json.loads(r.stdout.rsplit("@", 1)[1])


def opening():
    o = node("""let done = false; const p = begin('arm').then(() => { done = true; }); await wait(300); out.off = [done, S.cannot]; mode = 'bad'; await wait(2300); out.bad = [done, S.cannot]; mode = 'on'; await wait(2300); out.on = [done, S.cannot, !!S.b];
      S.b = null; await begin('none'); out.none = [S.gone, S.cannot];
      let all = ''; const any = document, page = (q) => new Proxy({ clientWidth: 900 }, { get: (o, p) => (p in o ? o[p] : any[p]), set: (o, p, v) => { if (p === '_h') { all += v; throw new Error('drawn'); } return true; } });
      const { topbar } = await import('./console/static/studio/ui/topbar.js'), { toolbar } = await import('./console/static/studio/ui/toolbar.js'); S.parts = []; S.pid = 'none'; globalThis.document = new Proxy({}, { get: (t, k) => (k === 'querySelector' ? page : any[k]), set: () => true });
      for (const f of [topbar, toolbar]) try { f(); } catch (e) { if (e.message !== 'drawn') throw e; }
      out.bar = [/Loading/.test(all), ...['setMode:setup', 'setMode:results', 'setMode:make', 'openPop:verdict', 'check', 'openPop:insert-support', 'openPop:insert-load'].filter((x) => !all.includes(`data-do="${x}"`) || !new RegExp(`data-do="${x}"[^>]* disabled`).test(all))];""")
    ok("opened while Ratchet is off: it says so and tries again until the part is there", o.get("off") == [False, "Ratchet does not answer. Is it still running?"] and o["bad"] == [False, "The disk is full."] and o["on"] == [True, "", True], o)
    ok("only a part that is not there is called gone", o.get("none") == [True, ""], o)
    ok("on its page nothing loads and nothing can be pressed that needs a part", o.get("bar") == [False], o)


def size():
    o = node("""act.editOf = () => null; Object.assign(S, { b: { setup: null }, rows: [{ name: 'T', label: 'Plate', min: 1, max: 20, step: 0.5, value: 8, default: 8 }], dims: { T: 8 } });
      await act.setDim('T', 9.3); out.off = [S.dims.T, S.refused, S.toast]; mode = 'on'; await act.sendAgain?.(); out.on = [S.dims.T, S.refused];""")
    r = (o.get("off") or [0, 0, 0])[1] or {}
    ok("a size that did not reach Ratchet stays in its field with the reason", o.get("off") and o["off"][0] == 8 and r.get("text") == "9.3" and "does not answer" in r.get("why", "") and (o["off"][2]["button"] or {}).get("todo") == "sendAgain", o)
    ok("and Try again sends it", o.get("on") == [9.3, None], o)


def stop():
    o = node("""mode = 'on'; Object.assign(S, { b: { setup: null }, checking: { state: 'running' } }); await act.stopCheck(); out.none = S.toast.t; S.b.results = {}; await act.stopCheck(); out.had = S.toast.t;""")
    ok("Stop speaks of a last result only when there is one", o == {"none": "Stopped. There is no result yet.", "had": "Stopped. The last finished result stays."}, o)


def line():
    o = node("""const { runLine } = await import('./console/static/studio/ui/topbar.js'); S.pid = 'arm'; S.b = { setup: null }; S.checking = { state: 'queued', phase: 'queued', label: 'Queued: 1 job(s) ahead', seconds: 9 };
      S.jobs = [{ part: 'arm', what: 'waiting' }, { part: 'box', title: 'Gear <box>', what: '' }]; out.turn = runLine(); S.jobs = []; out.alone = runLine(); S.checking = { state: 'running', phase: 'solve', seconds: 10, most: 60 }; out.run = runLine(); S.connected = false; out.off = runLine(); S.connected = true;
      const { chip } = await import('./console/static/studio/ui/topbar.js'), say = (x) => chip({ state: 'checking', phase: 'solve', seconds: 360, ...x })[1].replace(/<[^>]*>/g, ''); out.chip = [say({ most: 1200 }), say({ most: 1200, left: 300 }), say({ most: 480, expect: '7 to 8 min' }), say({ most: 300 }), say({})];""")
    ok("a check in the queue names the part it waits for", o.get("turn") == "Waiting for the check of Gear &lt;box&gt; to end." and o["alone"] == "Waiting for its turn.", o)
    ok("without a connection no time left is claimed", o.get("run") == "Solving. Up to 50 s left." and o["off"] == "Not connected. The check may still run.", o)

    ok("the header names the time left of a check that has only a forecast", o.get("chip") == ["6:00, up to 14 min left Solving", "6:00, 5 min left Solving", "6:00 of 7 to 8 min Solving", "6:00 Solving", "6:00 Solving"], o.get("chip"))
    sys.path.insert(0, str(HERE)); import types, estimate, studio
    con, pd = types.SimpleNamespace(progress_of=lambda pd: {"phase": "solve", "started": 1, "elapsed_s": 9, "pct": 20}, solve_state=lambda pd: {"mode": "full"}, rj=lambda p: None), Path("no-such-part"); real, got = estimate.forecast, []
    for e in ({"most_s": 900, "say": "8 to 15 min", "timed": False}, {"most_s": 900, "say": "8 to 15 min", "timed": True}, None):
        estimate.forecast = lambda pd: e; studio._FORECAST.clear(); d = studio.check(con, pd); got.append((d.get("expect"), d.get("most")))
    estimate.forecast = real; ok("a first check sends its longest forecast, the range only of a part timed before, nothing without a forecast", got == [(None, 900), ("8 to 15 min", 900), (None, None)], got)


def file():
    o = node("""const O = await import('./console/static/studio/open.js'), said = []; out.said = said; if (O.during) { const real = Date.now, t = real(), si = globalThis.setInterval; let tick; globalThis.setInterval = (f) => { tick = f; return 0; };
      let end; const p = O.during('Opening Arm.', (x) => said.push(x), () => new Promise((r) => { end = r; })); Date.now = () => t + 20000; tick(); Date.now = () => t + 200000; tick(); await O.during('Opening Box.', (x) => said.push(x), () => said.push('twice')); end(); await p; Date.now = real; globalThis.setInterval = si; }""")
    ok("a file on its way in is said with its time until it is there, and a second one waits", o.get("said", [])[:4] == ["Opening Arm.", "Opening Arm. 20 s so far.", "Opening Arm. 3 min so far.", "Opening Arm. Wait until it is there."] and "twice" not in o["said"], o)


def busy():
    o = node("""let text = ''; globalThis.fetch = async () => J(409, { error: text }); S.b = { setup: null }; const { ask } = await import('./console/static/studio/store.js'), says = async (t) => { text = t; await ask('/restore', {}); return S.toast.button?.label ?? null; };
      out.said = [await says('The files are being written already.'), await says('A solve is running for this part. Stop it first.')];""")
    ok("Stop the check is offered only where a check is in the way", o.get("said") == [None, "Stop the check"], o)


def crash(rc):   # what jobs.py itself writes for this exit code
    import contextlib, io; sys.path.insert(0, str(HERE)); import jobs
    with contextlib.redirect_stdout(io.StringIO()) as b: jobs.crashed(rc)
    return b.getvalue().split("ERROR: ")[1].strip()


def failed():
    o = node("const real = " + json.dumps(crash(137)) + """; const { notice } = await import('./console/static/studio/ui/notice.js'); S.pid = 'arm'; S.checked = {}; S.b = { setup: null, results: {}, solve: { state: 'failed', mode: 'full', end: 'x', msg: real } }; out.bar = notice();""")
    ok("the bar of a failed check says the cause, not only that it failed", "memory was full" in o.get("bar", ""), o)


def memory():
    said = {hex(rc): "memory was full" in crash(rc) for rc in (137, 0xC0000017, 0xC000012D, 0xC0000005)}
    ok("a run that Windows ended for want of memory says so, another crash does not", list(said.values()) == [True, True, True, False], said)


if __name__ == "__main__":
    if not shutil.which("node"): print("SKIP: no node here"); sys.exit()
    want = sys.argv[1:]; [f() for f in (opening, size, stop, line, file, busy, failed, memory) if not want or f.__name__ in want]
    print("FAILED: " + ", ".join(FAIL) if FAIL else "ALL PASS"); sys.exit(bool(FAIL))
