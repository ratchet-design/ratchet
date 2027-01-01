"""The event log (events.py) and the dimension list (dims.py) without an engine: limits, one order for two writers, Undo and steps, who may change what.
Usage (from app/): pixi run python tests/test_events.py   Exit 1 on any failure."""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
APP = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(APP))
import dims, events, oskit

fails = 0
def ok(name, cond, note=""):
    global fails; fails += not cond; print(("PASS " if cond else "FAIL ") + name + (f"  {note}" if note != "" and not cond else ""), flush=True)


def refuses(f, *a, **k):
    try: f(*a, **k); return ""
    except (events.Refused, dims.DimsError) as ex: return str(ex)


PART = 'DIMS = [{"name": "t", "value": 5, "min": 2, "max": 9, "step": 0.5, "handle": {"faces": [1], "dir": [0, 0, 2]}}, {"name": "w", "value": 40, "min": 30, "max": 60, "step": 1}]\npart = None\n'
SETUP = {"material": {"name": "steel"}, "regions": {"A": {"faces": [1]}, "B": {"faces": [2]}}, "bcs": [{"region": "A", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "B", "F": [0, 0, 10]}], "mesh": {"size_mm": 3}}
ROOT = Path(tempfile.mkdtemp(prefix="ratchet-events-"))


def part(name, setup=SETUP):
    pd = ROOT / name; (pd / "cad").mkdir(parents=True); (pd / "cad" / "part.py").write_text(PART, encoding="utf-8")
    if setup: (pd / "setup.json").write_text(json.dumps(setup), encoding="utf-8")
    return pd


def P(pd): return dims.params(pd)
def S(pd): return json.loads((pd / "setup.json").read_text(encoding="utf-8"))
def load(z): return {**SETUP, "loads": [{**SETUP["loads"][0], "F": [0, 0, z]}]}


def page(pd):  # what the console holds while a page listens
    (pd / ".mcp").mkdir(exist_ok=True); h = oskit.open_lock(pd / events.PAGE_LOCK); assert oskit.try_lock(h); return h


def test_dims():
    pd = part("dims"); D = dims.read(pd)
    ok("dims: read", [(d["name"], d["value"], d["min"], d["max"], d["unit"]) for d in D] == [("t", 5, 2, 9, "mm"), ("w", 40, 30, 60, "mm")] and D[0]["handle"] == {"faces": [1], "dir": [0, 0, 1], "scale": 1}, D)
    m = refuses(events.change, pd, "user", params={"t": 9.5})
    ok("dims: a value outside the limits is refused in one sentence, nothing written", m == "t (t) must be between 2 and 9 mm, so 9.5 mm was not applied." or m.count(".") <= 2 and "between 2 and 9 mm" in m, m)
    ok("dims: nothing written", P(pd) == {} and not events.lines(pd))
    ok("dims: unknown name", "no dimension named x" in refuses(events.change, pd, "ai", params={"x": 1}))
    ok("dims: a list with a calculation in it", "plain list" in refuses(dims.declared, "a = 1\nDIMS = [{'name': 't', 'value': a}]"))
    f = APP / "live_stress" / "models" / "rocker_arm.py"; R = dims.declared(f.read_text(encoding="utf-8"))
    ok("dims: rocker arm lists five with handles", [d["name"] for d in R] == ["T", "PUSH", "DAMP", "R_IN", "R_LIGHT"] and all(d["handle"] for d in R))


def test_two_writers():
    pd = part("two"); n = 40
    code = "import sys; sys.path.insert(0, sys.argv[1]); import events\nfor i in range(int(sys.argv[5])): events.change(sys.argv[2], sys.argv[3], params={sys.argv[4]: 31 + i % 20 if sys.argv[4] == 'w' else 2 + (i % 7)})"
    ps = [subprocess.Popen([sys.executable, "-c", code, str(APP), str(pd), who, k, str(n)]) for who, k in (("user", "w"), ("ai", "t"))]
    rc = [p.wait(60) for p in ps]; L = events.lines(pd); E = [e for e in L if "of" not in e]
    ok("two writers: both finished", rc == [0, 0], rc)
    ok("two writers: every change once, ids 1..n without a gap", [l["id"] for l in L] == list(range(1, 2 * n + 1)) and sum(e["who"] == "ai" for e in E) == n, len(L))
    st = {}
    for e in E:
        if any(st.get(k) != v for k, v in e["before"].get("params", {}).items()): ok("two writers: before is what stood there", False, e); break
        st.update(e["after"]["params"])
    ok("two writers: the log replayed is the file", st == P(pd), (st, P(pd)))


def test_undo():
    pd = part("undo"); a = events.change(pd, "user", params={"t": 6}); b = events.change(pd, "ai", params={"w": 50}, reason="wider"); c = events.change(pd, "user", setup=load(99))
    ok("undo: event fields", {"id", "time", "who", "what", "before", "after", "reason", "result"} <= set(b) and b["who"] == "ai" and b["reason"] == "wider" and a["what"] == "t 5 -> 6", (a, b))
    events.undo(pd); ok("undo: the load goes back", S(pd) == SETUP)
    events.undo(pd); ok("undo: the AI's width goes back, the first change stays", P(pd) == {"t": 6}, P(pd))
    events.go_to(pd, c["id"]); ok("go to: the third step again", P(pd) == {"t": 6, "w": 50} and S(pd) == load(99))
    events.undo(pd); ok("undo after go to takes back that step's last change", S(pd) == SETUP and P(pd) == {"t": 6, "w": 50})
    events.go_to(pd, 0); ok("go to the start", P(pd) == {} and S(pd) == SETUP and "nothing to undo" in refuses(events.undo, pd))
    ok("log is append only", [l["id"] for l in events.lines(pd)] == list(range(1, len(events.lines(pd)) + 1)))
    (pd / "cad" / "params.json").write_text('{"t": 7}', encoding="utf-8")  # edited by hand
    d = events.change(pd, "user", params={"w": 41}); o = events.lines(pd)[-2]
    ok("an edit past the log is logged as outside", o["who"] == "outside" and o["after"] == {"params": {"t": 7}} and d["before"] == {"params": {}})
    with events.writes(pd, "user", "new STEP"): (pd / "inputs").mkdir(); (pd / "inputs" / "part.step").write_text("A")
    ok("the shape on disk is the one of the last step", events.stands(pd))
    with events.writes(pd, "user", "new STEP"): os.replace(_tmp(pd, "B"), pd / "inputs" / "part.step"); ok("a shape still being written belongs to no step", not events.stands(pd))
    ok("written, it is the new step's", events.stands(pd))
    events.undo(pd); ok("undo puts a replaced STEP file back", (pd / "inputs" / "part.step").read_text() == "A")
    events.news(pd); e = events.change(pd, "ai", params={"t": 3, "w": 55}); events.change(pd, "user", params={"w": 33}); events.failed(pd, e, "the part cannot be built")
    ok("a change that cannot be built goes back, a later edit stays", P(pd) == {"t": 7, "w": 33}, P(pd))
    f = pd / "brief.json"; f.write_text(json.dumps({"title": "Arm", "process_key": "turning"}), encoding="utf-8"); events.news(pd); k = lambda: json.loads(f.read_text(encoding="utf-8")); old = events._read(pd / events.STATE); old["state"].pop("process", None); events._save(pd / events.STATE, old); n = len(events.lines(pd))
    with events.writes(pd, "user"): f.write_text(json.dumps({"title": "Arm", "process_key": "cnc_3axis"}), encoding="utf-8")
    ok("another process is one step, also after a state kept before there was one", [l["what"] for l in events.lines(pd)[n:]] == ["Process: turning -> cnc 3axis"] and events.revision(pd)[0] > 0, events.lines(pd)[n:]); r = events.revision(pd)[0]
    events.undo(pd); ok("undo brings the process back, the rest of the brief stays, the revision goes one back", k() == {"title": "Arm", "process_key": "turning"} and events.revision(pd)[0] < r, (k(), r, events.revision(pd)))
    with open(pd / events.LOG, "ab") as h: h.write(b'{"id": 999, "ti')  # a crash in the middle of a line
    n = events.last_id(pd); x = events.change(pd, "user", params={"t": 8}); ok("a cut-off last line does no harm", x["id"] == n + 1 and events.lines(pd)[-1] == x)


def _tmp(pd, s): f = pd / "inputs" / "part.new"; f.write_text(s); return f


def test_rights():
    pd = part("rights"); e = events.change(pd, "ai", params={"t": 6}); ok("rights: dimensions need no question", e["status"] == "done")
    ok("rights: mesh size neither", events.change(pd, "ai", setup={**SETUP, "mesh": {"size_mm": 2}})["status"] == "done"); events.undo(pd)
    lim = lambda sf, name="vm", **k: {**SETUP, "probes": {name: {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": name, "sf_required": sf, **k}}
    q = part("limits", lim(2)); say = lambda S: (events.change(q, "ai", setup=S) or {}).get("status")
    ok("rights: a lower safety factor waits", say(lim(1.2)) == "pending" and S(q) == lim(2) and events.pending(q)[-1]["what"], events.pending(q))
    ok("rights: leaving a face out of the verdict waits", say(lim(2, exclude=["A"])) == "pending" and S(q) == lim(2)); ok("rights: dropping the limit waits", say(SETUP) == "pending" and S(q) == lim(2))
    ok("rights: another name for the same stress does not", say(lim(2, "vm_max")) == "done")
    for k, a, b in (("random", {"direction": [0, 0, 1], "psd_g2_Hz": [[20, 0.04], [200, 0.04]]}, {"direction": [0, 0, 1], "psd_g2_Hz": [[20, 0.001], [200, 0.001]]}), ("damping", {"ratio": 0.02}, {"ratio": 0.2}), ("thermal", {"reference_C": 20}, {"reference_C": 90}),
                    ("shock", {"direction": [1, 0, 0], "spectrum_g": [[20, 9]]}, {"direction": [1, 0, 0], "spectrum_g": [[20, 1]]}), ("harmonic", {"f_min_Hz": 20, "f_max_Hz": 200}, {"f_min_Hz": 20, "f_max_Hz": 30}), ("preload", {"loads": load(20)["loads"]}, {"loads": load(2)["loads"]})):
        r = part("milder-" + k, {**SETUP, k: a}); ok(f"rights: a milder {k} waits", events.change(r, "ai", setup={**SETUP, k: b})["status"] == "pending" and S(r)[k] == a)
    c = events.change(pd, "ai", setup=load(20)); w = events.waiting_words(c, "call submit_job again")
    ok("rights: a load waits, nothing written", c["status"] == "pending" and c["asked"] == "chat" and S(pd) == SETUP and f"confirm={c['id']}" in w, w)
    ok("rights: another change does not pass on that confirmation", events.change(pd, "ai", setup=load(30), confirm=c["id"])["status"] == "pending")
    c = events.pending(pd)[-1]; d = events.change(pd, "ai", setup=load(30), confirm=c["id"])
    ok("rights: confirmed in the chat", d["status"] == "done" and d["confirmed"] == "chat" and S(pd) == load(30) and not events.pending(pd))
    c = events.change(pd, "ai", setup=load(40)); h = page(pd)
    m = refuses(events.change, pd, "ai", setup=load(40), confirm=c["id"]); ok("rights: with the page open the chat does not count", "only the user's click" in m and S(pd) == load(30), m)
    c2 = events.change(pd, "ai", setup=load(40)); ok("rights: it waits on the page instead", c2["asked"] == "page" and [x["id"] for x in events.pending(pd)] == [c2["id"]] and events.change(pd, "ai", setup=load(40))["id"] == c2["id"])
    m = refuses(events.change, pd, "ai", setup=load(40), confirm=c2["id"]); ok("rights: the AI cannot confirm its own card", "only the user's click" in m and S(pd) == load(30), m)
    a = events.decide(pd, c2["id"], True); ok("rights: the click applies it", S(pd) == load(40) and a["confirmed"] == "click" and not events.pending(pd) and events.change(pd, "ai", setup=load(40)) is None)
    c3 = events.change(pd, "ai", setup=load(50)); events.decide(pd, c3["id"], False); ok("rights: declined", S(pd) == load(40) and not events.pending(pd))
    rg = {**load(40), "regions": {"A": {"faces": [1]}, "B": {"faces": [3]}}}; ok("rights: moving a load by its region is a load change", events.change(pd, "ai", setup=rg)["status"] == "pending")
    c4 = events.pending(pd)[-1]; events.change(pd, "user", setup=load(60)); m = refuses(events.decide, pd, c4["id"], True); ok("rights: an approval still fits when another key changed", not m and S(pd) == {**load(60), "regions": rg["regions"]}, m or S(pd))
    h.close(); c5 = events.change(pd, "ai", params={"w": 44}); ok("rights: page closed again", not events.page_open(pd) and c5["status"] == "done")
    new = part("first", None); ok("rights: a part's first setup with no page runs", events.change(new, "ai", setup=SETUP)["status"] == "done")
    new = part("first2", None); h = page(new); ok("rights: a first setup with the page open waits", events.change(new, "ai", setup=SETUP)["status"] == "pending"); h.close()


def test_damaged():
    zero = lambda f: f.write_bytes(b"\0" * f.stat().st_size)  # what a power cut leaves of a file that was not forced to the disk
    pd = part("damaged"); events.change(pd, "user", params={"t": 6}); events.change(pd, "user", setup=load(20)); events.change(pd, "user", params={"w": 45})
    ok("damaged: a sound part names nothing", events.damaged(pd) == [])
    zero(pd / "setup.json"); D = events.damaged(pd)
    ok("damaged: the setup is named and the last good one offered", len(D) == 1 and D[0]["file"] == "setup.json" and D[0]["good"] == load(20) and "setup.json of this part is damaged" in D[0]["text"], D)
    n = events.last_id(pd); events.change(pd, "user", params={"t": 7}); L = events.lines(pd, n)
    ok("damaged: it does not count as emptied", [l["who"] for l in L] == ["user"] and "setup" not in L[0]["after"] and events.damaged(pd)[0]["good"] == load(20), L)
    e = events.restore(pd); ok("damaged: put back, in the history", S(pd) == load(20) and events.damaged(pd) == [] and "setup.json was damaged" in e["what"] and P(pd) == {"t": 7, "w": 45})
    ok("damaged: nothing to put back is said", "No file" in refuses(events.restore, pd))
    (pd / "setup.json").write_text(json.dumps(load(20))[:40]); ok("damaged: the same setup sent again is written", events.change(pd, "ai", setup=load(20)) is None and S(pd) == load(20))
    zero(pd / "cad" / "params.json"); ok("damaged: the dimensions too", events.damaged(pd)[0]["good"] == {"t": 7, "w": 45}); events.restore(pd); ok("damaged: dimensions put back", P(pd) == {"t": 7, "w": 45})
    (pd / events.STATE).unlink(); (pd / ".mcp" / "solved-setup.json").write_text(json.dumps(load(15))); zero(pd / "setup.json")
    ok("damaged: without a history the last finished run's setup", events.damaged(pd)[0]["good"] == load(15) and events.damaged(pd)[0]["from"] == "solved")
    # the history
    pd = part("lost"); [events.change(pd, "user", params={"t": t}) for t in (3, 4, 5, 6, 7)]
    b = (pd / events.LOG).read_bytes().splitlines(True); (pd / events.LOG).write_bytes(b"".join([b[0], b"\0" * len(b[1]) + b"\n", *b[2:]])); events._LINES.clear(); D = events.damaged(pd)
    ok("history: the lost entry is named", len(D) == 1 and D[0]["file"] == events.LOG and D[0]["missing"] == [(2, 2)] and "number 2" in D[0]["text"], D)
    ok("history: no way back over the gap, and one within the rest", "damaged" in refuses(events.go_to, pd, 1) and events.go_to(pd, 4)["to"] == 4 and P(pd) == {"t": 6})
    n = events.last_id(pd); b = (pd / events.LOG).read_bytes().splitlines(True); (pd / events.LOG).write_bytes(b"".join(b[:-2]) + b"\0" * 50); D = events.damaged(pd)
    ok("history: a lost end is named", D and D[0]["missing"] == [(2, 2), (n - 1, n)], D)
    e = events.change(pd, "user", params={"t": 8}); ok("history: a lost number is never given out again", e["id"] == n + 1 and events._known(pd)["params"] == {"t": 8}, e)


def test_user_wins():
    pd = part("wins"); events.change(pd, "ai", params={"t": 6}); events.news(pd)
    events.change(pd, "user", params={"t": 4}); m = refuses(events.change, pd, "ai", params={"t": 8})
    ok("user wins: the AI change is refused", "The user changed t" in m and P(pd)["t"] == 4, m)
    n = events.news(pd); ok("user wins: the next reply says what changed", "t 6 -> 4" in n and events.news(pd) == "", n)
    ok("user wins: after that the AI may", events.change(pd, "ai", params={"t": 8})["status"] == "done")
    h = page(pd); (pd / events.PAGE).write_text('{"drag": ["t"]}'); m = refuses(events.change, pd, "ai", params={"t": 7}); ok("user wins: a dimension being dragged", "changing t right now" in m, m); h.close()
    events.pause(pd, True); c = events.change(pd, "ai", params={"w": 50}); ok("pause: an AI change waits", c["status"] == "pending" and events.paused(pd) and "w" not in P(pd))
    m = refuses(events.change, pd, "ai", params={"w": 50}, confirm=c["id"]); ok("pause: the chat does not lift it", "paused" in m, m)
    ok("pause: the user goes on", events.change(pd, "user", params={"t": 5})["status"] == "done")
    events.pause(pd, False); events.decide(pd, c["id"], True); ok("pause: the card outlives it", P(pd)["w"] == 50); n = events.news(pd); ok("pause: the AI hears of it", "AI changes paused" in n and f"approved change {c['id']}" in n, n)


def test_said():
    pd = part("said"); (pd / "notes").mkdir(); (pd / "answers").mkdir(); events.news(pd); w = lambda n, d: (pd / f"{n}.json").write_text(json.dumps(d), encoding="utf-8")
    w("notes/n-001", {"id": "n-001", "text": "Can this be thinner?", "anchor": {"face": 12}}); w("answers/q-001", {"id": "q-001", "answer": "change", "reason": "8 mm"}); w("answers/q-002", {"id": "q-002", "answer": "B", "via": "chat"})
    n = events.news(pd); ok("said: a note with its face, and the answer from the page", 'about face 12: "Can this be thinner?"' in n and "note_id n-001" in n and "answered q-001: change (8 mm)" in n, n)
    ok("said: an answer from the chat is known there", "q-002" not in n, n); ok("said: told once", events.news(pd) == "")
    w("notes/n-002", {"id": "n-002", "text": "Never mind"}); w("notes/status", {"n-002": {"status": "withdrawn"}}); ok("said: a note taken back is not told", events.news(pd) == "")
    (pd / events.SEEN).write_text('{"id": 0}'); ok("said: notes from before this version are not told again", events.news(pd) == ""); w("notes/n-003", {"id": "n-003", "text": "New"}); n = events.news(pd); ok("said: the next one is", '"New"' in n and "thinner" not in n, n)


def test_setup_kept():
    pd = part("kept"); time.sleep(0.01); t = time.time(); time.sleep(0.01); kept = lambda: events.setup_kept_since(pd, t); held = {**SETUP, "bcs": [{"name": "other", "region": {"faces": [2]}, "dofs": [1, 2, 3]}]}
    ok("a check: counts for the setup it solved", kept()); events.change(pd, "user", setup={**SETUP, "probes": [{"name": "p"}]}); ok("a check: a new probe reads it, no more", kept())
    events.change(pd, "user", setup={**SETUP, "probes": [{"name": "p"}], "topology": {"volume_fraction": 0.5}, "optimize": {"params": {"H": [5, 9]}}}); ok("a check: a wish for another shape leaves it as it is", kept())
    events.change(pd, "user", setup=held); ok("a check: not after another support, with the same loads", not kept()); events.undo(pd); ok("a check: counts again after undo", kept())
    shape = lambda: events.setup_kept_since(pd, t, shape=True); f = pd / "cad" / "part.py"; events.step(pd); f.write_text(PART + "# another shape", encoding="utf-8"); ok("a check: not for another shape", not shape() and kept())
    events.undo(pd); ok("a check: counts again for the shape that was put back, whatever its date", shape() and f.stat().st_mtime > t)


if __name__ == "__main__":
    for f in (test_dims, test_two_writers, test_undo, test_rights, test_damaged, test_user_wins, test_said, test_setup_kept): f()
    import shutil; shutil.rmtree(ROOT, ignore_errors=True)
    print(f"\n{'FAILED' if fails else 'ok'}: {fails} failure(s)"); sys.exit(bool(fails))
