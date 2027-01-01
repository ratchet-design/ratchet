"""Going back in History gives back the face numbers that step had (events.py, engine.py faces_back). Run from the app folder: pixi run python tests/test_undo_faces.py
A cylinder's end face is moved so far that its wall no longer proves to be the same face: the wall gets a new number. Undo, "go back to" and a rebuild must bring the old one back."""
import http.client, json, os, socket, sys, tempfile, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]; TMP = Path(tempfile.mkdtemp(prefix="undofaces-")); PARTS = TMP / "parts"; PARTS.mkdir()
with socket.socket() as s_: s_.bind(("127.0.0.1", 0)); PORT = s_.getsockname()[1]
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), PORT=str(PORT), ENGINE_LOCK=str(TMP / "engine.lock"), RATCHET_NO_UPDATE_CHECK="1", RATCHET_EXTERNAL_SOLVER="off"); os.environ.pop("ENGINE_LOCK_HELD", None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import events, jobs, live
import server as con

FAIL = []
def ok(name, cond, got=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f": {str(got)[:900]}"), flush=True)
    if not cond: FAIL.append(name)


def req(path, body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=180); raw = isinstance(body, bytes)
    c.request("POST", path, body if raw else json.dumps(body).encode(), {"Origin": f"http://127.0.0.1:{PORT}", "Content-Type": "application/octet-stream" if raw else "application/json"})
    r = c.getresponse(); b = r.read(); c.close(); return r.status, json.loads(b)


def rj(pd, f): return json.loads((pd / f).read_text(encoding="utf-8"))
def ids(pd):
    """What each number stands for, and gmsh's numbers behind it."""
    m = rj(pd, "cad/facemap.json"); return {f["id"]: (f["type"], [round(x, 3) for x in f["centroid"]]) for f in rj(pd, "cad/faces.json")}, m["map"], m["next"]


def built(pd):
    t = con.STEP_JOBS.get(pd.name); t and t.join()
    if (pd / "setup.json").is_file(): time.sleep(0.2); live.request({"part": str(pd), "viz": False}, timeout=300)  # after the page's own update: one worker, one line


def part(name, solid):
    from build123d import export_step
    pd = PARTS / name; [(pd / d).mkdir(parents=True) for d in ("cad", "inputs", ".mcp")]; con.wj(pd / "brief.json", {"part": name, "title": name, "objective": "analysis"})
    export_step(solid, str(TMP / "s.step")); req(f"/api/parts/{name}/step", (TMP / "s.step").read_bytes()); built(pd); return pd, f"/api/parts/{name}"


def end(pd, z): return next((i for i, (k, c) in ids(pd)[0].items() if k == "Plane" and abs(c[2] - z) < 1e-3), None)


def cylinder():
    """The page tester's part: no loads yet, the numbers come from the plain rebuild (engine faces)."""
    from build123d import Cylinder, Pos
    pd, U = part("cylinder", Pos(0, 0, 10) * Cylinder(10, 20)); at0, top = ids(pd), end(pd, 20)
    s, b = req(U + "/edit", {"face": top, "by": 60}); built(pd); at1 = ids(pd); one = b["event"]["id"]; ok("the test gives the wall a number of its own", s == 200 and end(pd, 80) and 1 not in at1[0], (b, at0, at1))
    req(U + "/undo", {}); built(pd); ok("undo: the numbers are the ones before the move", ids(pd) == at0, (at0, ids(pd)))
    req(U + "/restore", {}); req(U + "/undo", {"to": one}); built(pd); ok("go back to the step after the move: its numbers", ids(pd) == at1, (at1, ids(pd)))
    new = end(pd, 80); s, b = req(U + "/edit", {"face": new, "by": 70}); built(pd); at2 = ids(pd); two = b["event"]["id"]
    req(U + "/undo", {"to": 0}); built(pd); ok("back to the start over two moves", ids(pd) == at0, (at0, ids(pd)))
    (pd / "cad" / "part.step").unlink(); con.export_step(pd.name); built(pd); ok("a rebuild from part.py keeps them", ids(pd) == at0, (at0, ids(pd)))
    req(U + "/undo", {"to": two}); built(pd); ok("forward again to the last step", ids(pd) == at2, (at2, ids(pd)))
    req(U + "/undo", {"to": one}); req(U + "/undo", {"to": 0}); req(U + "/undo", {"to": one}); built(pd); ok("three jumps without waiting for the shape", ids(pd) == at1, (at1, ids(pd)))
    # the same shape reached by a step forward is no step back: a load put on the new number keeps it
    n = [d for d in __import__("dims").read(pd)][0]["name"]; con.export_step(pd.name); built(pd); req(U + "/dims", {"params": {n: 0.001}}); built(pd); ok("a dimension set back by hand keeps today's numbers", end(pd, 20.001) and 1 not in ids(pd)[0], ids(pd))


def loaded():
    """With loads: the numbers come from the live update, and a load on the moved face stays on it through every step."""
    from build123d import Cylinder, Pos
    pd, U = part("rod", Pos(0, 0, 20) * Cylinder(10, 40)); at0 = ids(pd); top, foot = end(pd, 40), end(pd, 0)
    S = {"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 250, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 5}, "regions": {"FIX": {"faces": [top]}, "TIP": {"faces": [foot]}},
         "bcs": [{"region": "FIX", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -300]}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}}
    events.change(pd, "user", setup=S); built(pd)
    s, b = req(U + "/edit", {"face": top, "by": 5}); built(pd); at1 = ids(pd); ok("the support stays on the face that moved", rj(pd, "setup.json")["regions"]["FIX"] == {"faces": [end(pd, 45)]}, (at1, b))
    req(U + "/undo", {}); built(pd); ok("undo with loads: numbers and setup", ids(pd) == at0 and rj(pd, "setup.json")["regions"] == S["regions"], (at0, ids(pd)))
    # a run that was already on its way ends after the undo and writes the numbers of the shape that is gone
    s, b = req(U + "/edit", {"face": foot, "by": 6}); built(pd); late = {f: (pd / "cad" / f).read_bytes() for f in ("faces.json", "facemap.json")}
    late["facemap.json"] = json.dumps({**json.loads(late["facemap.json"]), "map": {"1": 7, "2": 8, "3": 9}, "next": 10}).encode(); late["faces.json"] = json.dumps([{**f, "id": f["id"] + 6} for f in json.loads(late["faces.json"])]).encode()
    events.undo(pd)
    for f, v in late.items(): (pd / "cad" / f).write_bytes(v)
    built(pd); ok("a late run does not bring its numbers back", ids(pd) == at0, (at0, ids(pd)))
    # a support on the wall, which gets another number when the part grows a lot: the big step is refused by its name, and the step back solves again
    S["regions"]["FIX"] = {"faces": [1]}; events.change(pd, "user", setup=S); built(pd); at0 = ids(pd); s, b = req(U + "/edit", {"face": top, "by": 120}); built(pd); con.export_step(pd.name); t = con.STEP_JOBS[pd.name]; t.join()
    ok("a big step gives the wall another number", 1 not in ids(pd)[0], (b, ids(pd))); req(U + "/undo", {}); built(pd); ok("undo: the support is on the wall again", ids(pd) == at0 and rj(pd, "setup.json")["regions"]["FIX"] == {"faces": [1]}, (at0, ids(pd)))
    r = live.request({"part": str(pd), "viz": False}, timeout=300); ok("and the part solves", r["rc"] == 0 and r["level"], r.get("error"))


def kept():
    """The setup of the last finished run and the dimensions before a size run come back with the numbers they were made with."""
    from build123d import Cylinder, Pos
    pd, U = part("pin", Pos(0, 0, 10) * Cylinder(10, 20)); at0 = ids(pd)
    S = {"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 250, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 5}, "regions": {"FIX": {"faces": [1]}, "TIP": {"faces": [end(pd, 20)]}},
         "bcs": [{"region": "FIX", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -300]}]}
    name = None
    def by_hand(v): (pd / "setup.json").unlink(missing_ok=True); req(U + "/dims", {"params": {name: v}}); con.export_step(pd.name); built(pd)
    def grown(): (pd / "setup.json").unlink(missing_ok=True); req(U + "/edit", {"face": end(pd, 20.001), "by": 60}); con.export_step(pd.name); built(pd)
    s, b = req(U + "/edit", {"face": end(pd, 20), "by": 0.001}); built(pd); name, v0 = next((d["name"], d["value"]) for d in __import__("dims").read(pd)); at0 = ids(pd)
    events.change(pd, "user", setup=S); (pd / "results.json").write_text("{}", encoding="utf-8"); jobs.solved_setup(pd, 0)
    grown(); by_hand(v0); wall = next(i for i, (k, _) in ids(pd)[0].items() if k == "Cylinder"); ok("the test: the same shape, the wall under another number", wall != 1, ids(pd))
    events.change(pd, "user", setup={**S, "regions": {**S["regions"], "FIX": {"faces": [wall]}}}); at1 = ids(pd)
    jobs.solved_setup(pd, 5); con.export_step(pd.name); built(pd); ok("a refused run: the kept setup is on its own faces", rj(pd, "setup.json")["regions"]["FIX"] == {"faces": [1]} and ids(pd) == at0, (at0, ids(pd)))
    req(U + "/undo", {}); built(pd); ok("that taken back: the setup and the numbers before it", rj(pd, "setup.json")["regions"]["FIX"] == {"faces": [wall]} and ids(pd) == at1, (at1, ids(pd)))
    jobs.set_aside(pd, "size"); (pd / "setup.json").unlink(); con.wj(pd / "cad" / "params.json", {name: v0 + 60}); con.export_step(pd.name); built(pd); ok("the test: a size run gave the wall another number", wall not in ids(pd)[0], ids(pd))
    jobs.keep_prev(pd); con.export_step(pd.name); built(pd); ok("a size run that ended with nothing: the numbers before it", ids(pd) == at1, (at1, ids(pd)))


if __name__ == "__main__":
    srv = con.Server(("127.0.0.1", PORT), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for f in (cylinder, loaded, kept):
            if f.__name__ in (sys.argv[1:] or [f.__name__]): f()
    finally: live.stop()
    print(f"\n{'FAILED' if FAIL else 'ok'}: {len(FAIL)} failure(s)"); os._exit(bool(FAIL))
