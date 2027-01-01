"""R18c (UX-879): Build mesh is a mesh-only run. Meshes a small block through the console's own start_solve (same queue, run record and jobs.py as a solve),
checks that nothing was solved, that the counts and the drawing are stored, that a repeat run and a later solve reuse the mesh, and that a changed
mesh setting does not. Run: pixi run python tests/test_mesh_build.py"""
import json, os, shutil, socket, sys, tempfile, time
from pathlib import Path
import testkit

APP = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="meshbuild-"))
os.environ["PARTS_DIR"] = str(TMP / "parts"); os.environ["RATCHET_NO_UPDATE_CHECK"] = "1"
(TMP / "parts").mkdir()
sys.path.insert(0, str(APP / "console")); sys.path.insert(0, str(APP))
import server  # noqa: E402

fails = 0
def check(name, ok, why=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": {why}"))
    fails += 0 if ok else 1

pd = testkit.copy_part("cantilever-01", TMP / "parts")
su = json.loads((pd / "setup.json").read_text()); su["mesh"]["size_mm"] = 6; (pd / "setup.json").write_text(json.dumps(su))
(pd / "results.json").write_text(json.dumps({"pass": True, "sentinel": 1}))  # an earlier result: a mesh-only run must leave it alone
(pd / "viz").mkdir(exist_ok=True); (pd / "viz" / "coarse.json").write_text(json.dumps({"tag": "coarse", "sentinel": "quick look"}))  # an earlier Quick look drawing
(pd / "fea" / "coarse").mkdir(parents=True, exist_ok=True); (pd / "fea" / "coarse" / "level.json").write_text(json.dumps({"sentinel": "quick look level"}))

def run_mesh():
    code, rec = server.start_solve("cantilever-01", {"mode": "mesh"})
    assert code == 200 and rec["mode"] == "mesh" and rec["state"] == "running", (code, rec)
    t0 = time.time()
    while time.time() - t0 < 300:
        s = server.rj(server.run_file(pd, "mesh"))  # a mesh-only run has its own record (meshrun.json), not the solve's
        if s and s.get("state") != "running": return s
        time.sleep(0.5)
    raise SystemExit("mesh run did not end")

try:
    t0 = time.time(); s1 = run_mesh(); t_first = time.time() - t0
    mj = json.loads((pd / ".console" / "mesh.json").read_text()) if (pd / ".console" / "mesh.json").is_file() else {}
    check("mesh run ends without a failed record", s1.get("state") != "failed", s1.get("msg"))
    check("counts stored (elements, nodes, size, quality)", mj.get("elements", 0) > 50 and mj.get("nodes", 0) > 50 and mj.get("size_mm") == 6 and mj.get("mesh_quality", {}).get("quality_min") is not None, mj)
    check("the mesh is drawn (viz/mesh.json with the wireframe and no result fields)", (pd / "viz" / "mesh.json").is_file() and json.loads((pd / "viz" / "mesh.json").read_text()).get("mesh_edges") and not json.loads((pd / "viz" / "mesh.json").read_text()).get("fields"))
    check("nothing was solved (no ccx job, no level.json, earlier result untouched)", not (pd / "fea" / "coarse" / "job.frd").exists() and json.loads((pd / "fea" / "coarse" / "level.json").read_text()) == {"sentinel": "quick look level"} and json.loads((pd / "results.json").read_text()) == {"pass": True, "sentinel": 1})
    check("the setup is not marked solved by a mesh-only run", not (pd / ".mcp" / "solved-setup.json").exists())
    check("the bundle carries the built mesh", (server.bundle(pd) or {}).get("mesh", {}).get("elements") == mj.get("elements"))
    check("the run record keeps a time for the next Build mesh estimate", "mesh" in (s1.get("took") or {}), s1)
    t0 = time.time(); s2 = run_mesh(); t_second = time.time() - t0
    log = (pd / ".console" / "solve.out").read_text(encoding="utf-8", errors="replace")
    check("a repeat build reuses the mesh (same shape and settings)", "reused the mesh built earlier" in log, log[-300:])
    time.sleep(3)  # the mesh workers of that run come up only after it has ended
    said = (pd / "log.jsonl").read_text(encoding="utf-8") + (pd / ".console" / "solve.out").read_text(encoding="utf-8", errors="replace")
    check("a repeat build that ends before its mesh workers connect reports no fault", "fault of Ratchet" not in said, said[-400:])
    # another size is another mesh
    su["mesh"]["size_mm"] = 5; (pd / "setup.json").write_text(json.dumps(su))
    s3 = run_mesh(); mj3 = json.loads((pd / ".console" / "mesh.json").read_text())
    check("a changed element size builds a new, finer mesh", mj3["size_mm"] == 5 and mj3["elements"] > mj["elements"], (mj["elements"], mj3["elements"]))
    check("Build mesh leaves the Quick look drawing and level alone (one source of truth for results)", json.loads((pd / "viz" / "coarse.json").read_text()).get("sentinel") == "quick look" and json.loads((pd / "fea" / "coarse" / "level.json").read_text()).get("sentinel") == "quick look level")
    bd = server.bundle(pd)
    check("the bundle lists the built mesh as its own view, the Quick look drawing and its level stay", "mesh" in bd["viz"] and "coarse" in bd["viz"] and (bd.get("coarse") or {}).get("sentinel") == "quick look level" and bd["results"] is not None, (bd["viz"], bd.get("coarse")))
    # a changed model (new STEP, block size, CAD rebuild): the old mesh is never shown
    time.sleep(1.2); (pd / "inputs").mkdir(exist_ok=True); (pd / "inputs" / "part.step").write_bytes((pd / "cad" / "part.step").read_bytes())
    bd = server.bundle(pd)
    check("a changed model hides the old mesh (counts, its view and the flag)", bd["mesh"] is None and "mesh" not in bd["viz"] and "mesh" not in bd["viz_stamp"] and bd["mesh_geom_old"] is True and "coarse" in bd["viz"], (bd["mesh"], bd["viz"]))
    s4 = run_mesh(); bd = server.bundle(pd)
    check("building again shows the mesh of the new model", bd["mesh"] and bd["mesh_geom_old"] is False and "mesh" in bd["viz"], bd["viz"])
    # no loads, no supports: the mesh is still built (the mesh does not depend on them)
    for k in ("loads", "bcs", "steps", "connections", "probes", "criteria"): su.pop(k, None)
    su["mesh"]["size_mm"] = 7; (pd / "setup.json").write_text(json.dumps(su))
    s5 = run_mesh(); mj5 = json.loads((pd / ".console" / "mesh.json").read_text())
    check("a setup with no loads and no supports still builds a mesh", s5.get("state") != "failed" and mj5["size_mm"] == 7 and mj5["elements"] > 50, s5)
    # a mesh worker that cannot reach its run says nothing itself; a run that is still there says it
    with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]  # closed again: nothing listens there
    was = (pd / "log.jsonl").read_bytes()
    r = testkit.run("engine.py", pd, "gmshworker", env={"RATCHET_GMSH_PORT": str(port), "RATCHET_GMSH_KEY": "00"}, timeout=60)
    check("a mesh worker whose run has ended stops with exit 1 and says nothing", r.returncode == 1 and not r.stdout + r.stderr and (pd / "log.jsonl").read_bytes() == was, (r.returncode, r.stdout + r.stderr))
    su["mesh"]["size_mm"] = 8; (pd / "setup.json").write_text(json.dumps(su))  # a new size, so a mesh is needed
    (TMP / "deaf.py").write_text(f"""import multiprocessing.connection as mc, runpy, sys
class Deaf:  # the run gives its workers a port that nobody listens at
    address = ("127.0.0.1", {port})
    def __init__(self, *a, **k): pass
    def accept(self): raise OSError
    def close(self): pass
mc.Listener = Deaf; sys.path.insert(0, {str(APP)!r}); sys.argv = ["engine.py", {str(pd)!r}, "mesh"]
runpy.run_path({str(APP / "engine.py")!r}, run_name="__main__")
""", encoding="utf-8")
    r = testkit.run(TMP / "deaf.py", env={"RATCHET_EXTERNAL_MESHER": "off"}, timeout=120)
    check("a run whose mesh workers cannot reach it ends with exit 2 and says so", r.returncode == 2 and "The mesh step did not start" in r.stdout and "fault of Ratchet" not in r.stdout, (r.returncode, (r.stdout + r.stderr)[-400:]))
    r = testkit.run("jobs.py", pd, "nonsense", timeout=60)
    check("an unknown mode is still refused", r.returncode == 5, r.returncode)
    print(f"first build {t_first:.1f} s ({mj.get('elements')} elements, {mj.get('nodes')} nodes), repeat {t_second:.1f} s, size 5 {mj3['elements']} elements")
finally:
    shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if fails else 0)
