"""Nothing the user made is lost: what Undo, Redo and an AI's change do to rows that setup.json does not hold (switched off, no face yet), and which step Redo goes to. No solve, no server, no browser.
Run from app/: python tests/test_undo.py"""
import copy, json, shutil, sys, tempfile, time, types
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(HERE), str(HERE / "console"), str(HERE / "tests")]
import events, server as con
from test_waits import FAIL, node, ok

UI = ".console/setup-ui.json"
ROOT = Path(tempfile.mkdtemp(prefix="ratchet-undo-")); con.PARTS = ROOT; con.check.run = lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="", stderr="")
A = {"type": "force", "name": "A", "region": {"faces": [1]}, "F": [0, 0, 10]}; B = {**A, "name": "B", "region": {"faces": [2]}}
BASE = {"material": {"name": "steel"}, "bcs": [{"name": "Hold", "region": {"faces": [3]}, "dofs": [1, 2, 3]}], "loads": [A, B], "mesh": {"size_mm": 3}}


def part(n):
    pd = ROOT / n; (pd / "cad").mkdir(parents=True); (pd / "cad" / "part.py").write_text("DIMS = []\n", encoding="utf-8"); (pd / "brief.json").write_text(json.dumps({"part": n})); (pd / "setup.json").write_text(json.dumps(BASE)); events.step(pd); return pd
def save(pd, loads, what=""):   # as the page saves: the rows that are off only in ui
    ui = {**BASE, "loads": loads}; S = {**BASE, "loads": [l for l in loads if not l.get("suppressed")]}
    c, r = con.save_setup(pd.name, copy.deepcopy({"setup": S, **({"ui": ui} if S != ui else {}), "what": what})); assert c == 200, r; return r["event"]
def rows(pd): S = con.ui_setup(pd) or con.rj(pd / "setup.json"); return [(l["name"], l["F"][2], bool(l.get("suppressed"))) for l in S.get("loads", [])]
OFF = {**B, "suppressed": True}
def f(l, z): return {**l, "F": [0, 0, z]}


def off_rows():
    pd = part("off"); a = save(pd, [A, OFF], "B turned off"); b = save(pd, [f(A, 20), OFF]); events.undo(pd)
    ok("a load that is off is still there after Undo of a later change", rows(pd) == [("A", 10, False), ("B", 10, True)], rows(pd))
    events.go_to(pd, b); ok("and after Redo", rows(pd) == [("A", 20, False), ("B", 10, True)], rows(pd))
    events.go_to(pd, 0); ok("at the start it is on", rows(pd) == [("A", 10, False), ("B", 10, False)], rows(pd))
    events.go_to(pd, a); ok("and off again at its step", rows(pd) == [("A", 10, False), ("B", 10, True)], rows(pd))


def off_gone():
    pd = part("gone"); save(pd, [f(A, 20), OFF]); e = save(pd, [f(A, 20)]); w = events.history(pd)[-1]["what"]; ok("to delete a row that is off is a step of its own, said in words", e and "removed" in w and "20" not in w, (e, w))
    events.undo(pd); ok("Undo brings that row back and nothing else", rows(pd) == [("A", 20, False), ("B", 10, True)], rows(pd))
    events.undo(pd); ok("the next Undo takes the change before it", rows(pd) == [("A", 10, False), ("B", 10, False)], rows(pd))


def off_ai():
    pd = part("ai"); save(pd, [A, OFF]); S = con.rj(pd / "setup.json")
    events.change(pd, "user", setup={**S, "mesh": {"size_mm": 2}}); ok("another mesh from elsewhere keeps the row that is off", rows(pd) == [("A", 10, False), ("B", 10, True)], rows(pd))
    (pd / "setup.json").write_text(json.dumps({**S, "loads": [f(A, 30)]})); events.step(pd); ok("so do other loads written by a program", rows(pd) == [("A", 30, False), ("B", 10, True)], rows(pd))
    n = events.last_id(pd); events.step(pd); ok("and that is one step", events.last_id(pd) == n, events.lines(pd)[-1])
    events.undo(pd); events.undo(pd); ok("two times Undo: as it was", rows(pd) == [("A", 10, False), ("B", 10, True)] and con.rj(pd / "setup.json") == S, rows(pd))


def plain():
    pd = part("plain"); save(pd, [f(A, 20), B]); events.undo(pd); ok("without such rows nothing else is written", not (pd / UI).exists() and con.ui_setup(pd) is None and "off" not in events.lines(pd)[-1]["after"], events.lines(pd)[-1])


def new_shape():
    pd = part("shape"); save(pd, [A, OFF]); (pd / "setup.json").unlink(); events.step(pd); events.change(pd, "user", setup={**BASE, "loads": [A]}); ok("a setup that starts anew does not get the rows of the one before", rows(pd) == [("A", 10, False)], rows(pd))


def analyses():
    pd = part("kinds"); g = lambda: con.rj(pd / ".console" / "setup-kept.json"); go = lambda an, K: con.save_setup(pd.name, {"setup": {**BASE, "analysis": an}, "kept": K})[1]["event"]
    go("modal", {"loads": ["spin"], "own": {"static": 1}}); b = go("static", {"loads": [], "own": {"modal": 1}}); events.undo(pd)
    ok("Undo brings back what the other analyses had at that step", g() == {"loads": ["spin"], "own": {"static": 1}}, g()); events.go_to(pd, b); ok("Redo too", g() == {"loads": [], "own": {"modal": 1}}, g()); events.go_to(pd, 0); ok("at the start nothing was kept", g() is None, g())


def second_part():
    pd = part("two"); con.step_error = lambda d: None; con.filetypes.as_step = lambda d, n="": (d, None); up = lambda d: con.upload_mating(pd.name, "PLATE", d)[1].get("name"); one = up(b"one"); again = up(b"one"); two = up(b"two")
    ok("another file of the same name does not go over the first, which a step back still needs", one == again == "PLATE" and two == "PLATE_2" and (pd / "inputs/PLATE.step").read_bytes() == b"one" and (pd / "inputs/PLATE_2.step").read_bytes() == b"two", (one, again, two))


def said_undo():
    pd = part("said"); a = save(pd, [f(A, 20), B]); b = save(pd, [f(A, 30), B])
    try: events.undo(pd, only=a); no = ""
    except events.Refused as ex: no = str(ex)
    ok("the Undo of a message takes back its own change only", "History" in no and rows(pd)[0][1] == 30, no); events.undo(pd, only=b); ok("and does so while it is the last one", rows(pd)[0][1] == 20, rows(pd))


PAGE = """const ev = (id, z, more = {}) => ({ id, who: 'user', what: 'x', status: 'done', before: { setup: { loads: z } }, after: { setup: { loads: z + 1 } }, ...more }); let n = 0;
  const { from, nextStep } = await import('./console/static/studio/store.js'), sent = []; S.pid = 'arm'; S.b = { setup: { analysis: 'harmonic' } }; const put = (more) => from.change(ev(++n, n, more)); mode = 'on';
"""
def redo():
    o = node(PAGE + """put(); put(); put({ undo: 2 }); out.plain = nextStep()?.id; put(); put({ undo: 4 }); out.last = [S.at, nextStep()?.id]; put({ to: 2 }); put({ to: 1 }); out.went = nextStep()?.id; put({ to: 4 }); out.end = nextStep()?.id ?? null; put({ to: 0 }); out.start = nextStep()?.id;""")
    ok("Redo goes to the step that was taken back", o.get("plain") == 2, o); ok("not to one given up before it", o.get("last") == [1, 4], o); ok("and follows the last way", o.get("went") == 2 and o["end"] is None and o["start"] == 1, o)


def open_card():
    o = node(PAGE + """const real = globalThis.fetch; globalThis.fetch = async (u, q) => { if (/undo/.test(u)) sent.push(q.body); return real(u, q); }; put(); S.undo = { id: 1 }; S.draft = { loads: [] }; await act.undo(); await act.goTo(0); out.open = [sent.length, !!S.draft, S.toast?.button?.todo]; S.draft = null; S.toast = null; await act.undoOnce(1); out.own = sent;""")
    ok("with a card half filled in nothing is taken back behind it", o.get("open") == [0, True, "cancelDraft"], o); ok("the Undo of a message names its change", o.get("own") and json.loads(o["own"][0]).get("only") == 1, o)



def old_result():
    pd = part("old"); g = lambda: con.bundle(pd); R = lambda z: (pd / "results.json").write_text(json.dumps({"analysis": "static", "sf": {"value": 2}, "loads": [{"step": None, "region": None, "vector": [0, 0, z]}]})); v = lambda z: {**A, "vector": [0, 0, z]}; save(pd, [v(20)])
    time.sleep(.02); R(20); time.sleep(.02); ok("a result of the setup of now is its result", g()["results"] and "earlier" not in g(), g().get("results_off")); save(pd, [v(30)]); e = g()
    ok("after another force the page gets it as the earlier one", e["results"] is None and (e.get("earlier") or {}).get("results", {}).get("sf") == {"value": 2} and e["earlier"].get("flags") == [], e.get("earlier"))
    R(30); (pd / ".console" / "setup-unsolved.json").unlink(missing_ok=True); time.sleep(.02); events.undo(pd); ok("also after Undo of a setup that was checked", (g().get("earlier") or {}).get("results"), g().get("results_off"))
    save(pd, [v(40)]); kept = (pd / "setup.json").read_bytes(); save(pd, [v(50)]); time.sleep(.02); R(40); (pd / ".mcp").mkdir(exist_ok=True); (pd / ".mcp" / "solved-setup.json").write_bytes(kept); (pd / ".console" / "setup-unsolved.json").unlink(missing_ok=True)
    ok("a force changed while the check ran: the result is the earlier one", (g().get("earlier") or {}).get("results"), g().get("results_off")); (pd / ".mcp" / "solved-setup.json").unlink()
    R(99); time.sleep(.02); ok("a result that was never of this part's setup stays out", "earlier" not in g(), g().get("earlier"))


def out_of_date():
    o = node(PAGE + """const { from: F, verdict } = await import('./console/static/studio/store.js'); const real = globalThis.fetch, B = { ...S.b, setup: { analysis: 'nonlinear', material: { name: 'steel', E_MPa: 200000, nu: 0.3, yield_MPa: 300 }, bcs: [{ name: 'Hold', region: { faces: [3] }, dofs: [1, 2, 3] }], loads: [{ type: 'force', name: 'A', region: { faces: [1] }, vector: [0, 0, 10] }] }, results: null, earlier: { results: { analysis: 'nonlinear', sf: { value: 2 } }, flags: [] } };
    S.told = null; S.b = { ...B, results: { analysis: 'nonlinear', sf: { value: 2 } } }; S.head = null; S.checked = null; F.state?.({ pending: [] }); out.first = verdict().state; S.heard = true; S.told = null; out.typed = verdict().state;
    globalThis.fetch = async (u) => J(200, B); await STORE.readPart(); out.force = [verdict().state, S.b.results?.sf?.value];""".replace("STORE", "(await import('./console/static/studio/store.js'))"))
    ok("until the server was heard the page says Loading", o.get("first") == "loading", o); ok("a field that was typed in does not bring Loading back", o.get("typed") == "stale", o); ok("another force: out of date, not never checked", o.get("force") == ["stale", 2], o)


if __name__ == "__main__":
    try:
        for t in (off_rows, off_gone, off_ai, plain, new_shape, analyses, second_part, said_undo, old_result, *((redo, open_card, out_of_date) if shutil.which("node") else ())):
            try: t()
            except Exception as ex: ok(t.__name__, False, repr(ex))
    finally: shutil.rmtree(ROOT, ignore_errors=True)
    print("FAILED: " + ", ".join(FAIL) if FAIL else "ALL PASS"); sys.exit(bool(FAIL))
