"""meshers.py: which mesher a body goes to and why, the checks on an external mesher's file, the program that stays alive (refusal, crash, hang),
and engine runs with a missing, a refusing, a crashing and a working external mesher, against the same runs on Gmsh. The external
mesher here is this file itself (stand_in below). A real one is compared too when RATCHET_TEST_EXTERNAL_MESHER names its manifest.
Usage (from the repository folder): pixi run python tests/test_meshers.py [unit | alive | fallback | warm | works | real ...]   Exit 1 on any failure."""
import json, os, shutil, signal, struct, sys, tempfile, time
from pathlib import Path
import numpy as np

HERE = os.path.abspath(__file__)
TET = np.array([[0, 0, 0], [9, 0, 0], [0, 9, 0], [0, 0, 9]], dtype=float)  # a body of one element, its faces 1 to 4
X1 = np.vstack([TET, [(TET[a] + TET[b]) / 2 for a, b in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))]])  # C3D10 order
TRI1 = [[1, 2, 3, 1], [1, 2, 4, 2], [2, 3, 4, 3], [1, 3, 4, 4]]
MID1 = {(1, 2): 5, (2, 3): 6, (1, 3): 7, (1, 4): 8, (2, 4): 9, (3, 4): 10}
FN1 = sorted([f, n] for *c, f in TRI1 for n in c + [v for k, v in MID1.items() if set(k) <= set(c)])
BOX1 = {1: [0, 0, 0, 9, 9, 0], 2: [0, 0, 0, 9, 0, 9], 3: [0, 0, 0, 9, 9, 9], 4: [0, 0, 0, 0, 9, 9]}


def as_file(ids, X, en, tri, fn, magic=b"MESHFIL1", version=1, cut=0):  # the mesh file as CONTRACT.md defines it
    data = struct.pack("<8sIIQQQQ", magic, version, 0, len(ids), len(en), len(tri), len(fn)) + b"".join(np.asarray(a, k).tobytes() for a, k in ((ids, "<i8"), (X, "<f8"), (en, "<i8"), (tri, "<i8"), (fn, "<i8")))
    return data[:len(data) - cut]


def one(**over): return as_file(**{"ids": range(1, 11), "X": X1, "en": [range(1, 11)], "tri": TRI1, "fn": FN1, **over})


def by_gmsh(job):  # the stand-in's real mesh: Gmsh without local sizes
    import gmsh as g
    g.initialize(); g.option.setNumber("General.Terminal", 0); g.model.occ.importShapes(job["step"]); g.model.occ.synchronize()
    g.option.setNumber("Mesh.MeshSizeMax", job["size_mm"]); g.model.mesh.generate(3); g.model.mesh.setOrder(2)
    t, X, _ = g.model.mesh.getNodes(); en = np.array(g.model.mesh.getElementsByType(11)[1], dtype=np.int64).reshape(-1, 10)[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]
    t = np.asarray(t, dtype=np.int64); o = np.argsort(t); keep = np.isin(t[o], en); tri, fn = [], []
    for _, f in g.model.getEntities(2):
        c = (job.get("face_ids") or range(1, 9999))[f - 1]; r = np.array(g.model.mesh.getElementsByType(9, f)[1], dtype=np.int64).reshape(-1, 6)
        tri += [[*x, c] for x in r[:, :3].tolist()]; fn += [[c, n] for n in np.unique(r).tolist()]
    data = as_file(t[o][keep], np.asarray(X).reshape(-1, 3)[o][keep], en, tri, sorted(fn)); g.finalize(); return data


def stand_in(mode):  # an external mesher: `python test_meshers.py as-mesher <mode> --serve`
    for k, line in enumerate(sys.stdin.buffer):
        job, a, data = json.loads(line), {"code": 0, "moved": False}, b""
        if sys.stdin.buffer.read(job["step_bytes"]) != Path(job["step"]).read_bytes(): a = {"code": 1, "reason": "these are not the bytes of the CAD file"}
        if mode == "refuse" or (mode == "part only" and Path(job["step"]).name != "part.step") or (mode == "step only" and job["step"].endswith(".brep")): a = {"code": 3, "reason": "this stand-in meshes nothing"}
        if mode == "fail": a = {"code": 1, "reason": "ValueError: something"}
        if mode == "chat": print("hello", flush=True); continue
        if mode == "hang": time.sleep(600)
        if mode == "crash" or (mode == "crash once" and "keep" in job): os._exit(0xC0000005 - 2 ** 32) if os.name == "nt" else os.kill(os.getpid(), signal.SIGSEGV)
        if mode in ("one", "crash once"): data = one(); a["moved"] = k > 0
        if mode == "flat": d = bytearray(by_gmsh({**job, "size_mm": 1e3})); n = struct.unpack_from("<Q", d, 16)[0]; X = np.frombuffer(d, "<f8", 3 * n, 48 + 8 * n); X[0::3] *= -1; data = bytes(d)  # mirrored: every element inside out
        if mode in ("gmsh", "part only", "step only") and not a["code"]: data = by_gmsh(job)
        sys.stdout.buffer.write(json.dumps({**a, "mesh_bytes": len(data)}).encode() + b"\n" + data); sys.stdout.buffer.flush()
    return 0


if sys.argv[1:2] == ["as-mesher"]: sys.exit(stand_in(sys.argv[2]))
import testkit
from testkit import FAIL, ok as check
import meshers, solvers


def manifest(folder, mode="gmsh", **over):  # external-mesher.json in `folder` -> its path
    p = Path(folder, "external-mesher.json"); p.write_text(json.dumps({"format": 1, "name": "Stand-in", "version": "0.1", "program": sys.executable, "args": [HERE, "as-mesher", mode], **over}), encoding="utf-8"); return str(p)


def unit(tmp):
    env = os.environ
    def choice(**over): env["RATCHET_EXTERNAL_MESHER"] = manifest(tmp, **over); return meshers.external()
    m, why = choice(); check("an installed mesher is taken", m and m.title == "Stand-in 0.1" and why is None, why)
    for name, want, over in (("missing program", "the program of Stand-in is missing", {"program": "gone/mesher.exe"}), ("newer manifest", "the external mesher is made for a newer version of this app", {"format": 2}),
                             ("incomplete manifest", "the manifest of the external mesher is not complete", {"name": None, "program": None})): got = choice(**over); check(name, got == (None, want), got)
    Path(tmp, "external-mesher.json").write_text("{"); check("broken manifest", meshers.external() == (None, "the manifest of the external mesher cannot be read"), meshers.external())
    env["RATCHET_EXTERNAL_MESHER"] = "off"; check("switched off", meshers.external() == (None, meshers.OFF)); env["RATCHET_EXTERNAL_MESHER"] = str(Path(tmp, "none.json")); check("not installed", meshers.external() == (None, meshers.NONE))
    del env["RATCHET_EXTERNAL_MESHER"]; env["RATCHET_SOLVER_DIR"] = tmp; manifest(tmp); check("found in the solver folder", meshers.external()[0] is not None)
    was, solvers.NATIVE = solvers.NATIVE, Path(tmp, "native"); solvers.NATIVE.mkdir(); manifest(solvers.NATIVE); check("a build of the user's own goes before native/", meshers.external()[0].built_in is False)
    Path(tmp, "external-mesher.json").unlink(); check("the mesher in native/ is the default", meshers.external()[0] and meshers.external()[0].built_in); solvers.NATIVE = was; del env["RATCHET_SOLVER_DIR"]

    ids, X, et, en, fid, fn = meshers.read(one(), BOX1, 1e-3)
    check("a whole mesh file", ids.tolist() == list(range(1, 11)) and X.tolist() == X1.ravel().tolist() and len(et) == 1 and en.tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 10, 9] and fid == {tuple(t[:3]): t[3] for t in TRI1} and fn == {f: {n for g, n in FN1 if g == f} for f in BOX1}, (en, fid, fn))
    def verdict(**over):
        try: meshers.read(one(**over), BOX1, 1e-3); return ""
        except ValueError as ex: return str(ex)
    nan, far = X1.copy(), {**BOX1, 4: [1, 0, 0, 1, 9, 9]}; nan[3, 1] = np.nan
    for name, want, over in (("cut off", "the file is cut off", {"cut": 8}), ("another file", "the file is not in the agreed format", {"magic": b"something"[:8]}), ("a newer file", "the file has version 2, this app reads version 1", {"version": 2}), ("no elements", "it is empty", {"en": []}),
                             ("a node twice", "its node numbers are not in order", {"ids": [1, 1, *range(3, 11)]}), ("an unknown node", "it names a node that it does not have", {"en": [[*range(1, 10), 11]]}), ("not finite", "a coordinate is not finite", {"X": nan}), ("a face missing", "face 4 is missing or not known", {"fn": [r for r in FN1 if r[0] < 4]}),
                             ("two faces swapped", "face 1 is not where the CAD model has it", {"fn": sorted([{1: 2, 2: 1}.get(f, f), n] for f, n in FN1)})): got = verdict(**over); check(name, got == want, got)

    asked = []  # a box that is too small: the exact one decides, and it is asked for only then
    def again(boxes, exact):
        try: meshers.read(one(), boxes, 1e-3, lambda f: asked.append(f) or exact); return ""
        except ValueError as ex: return str(ex)
    small = {**BOX1, 3: [0, 0, 0, 9, 9, 8.9]}
    got = again(BOX1, {}), again(small, {3: BOX1[3]}), again(small, {3: small[3]}), again(small, {}); check("a node outside the quick box: the exact box decides", got == ("", "", *["face 3 is not where the CAD model has it"] * 2) and asked == [[3]] * 3, (got, asked))
    torus(tmp)

    E = meshers.info; m = choice()[0]
    check("mesher block", E({"PART": (m, None)}) == {"ran": "external", "name": "Stand-in", "version": "0.1", "why": "Stand-in 0.1 is installed and meshed every body"} and E({"PART": (None, "a")})["why"] == "a" and
          E({"PART": (m, None), "PIN": (None, "it refused")}) == {"ran": "mixed", "name": "Stand-in and Gmsh", "version": "0.1", "why": "Gmsh meshed PIN: it refused"}, E({"PART": (m, None), "PIN": (None, "it refused")}))
    env["RATCHET_EXTERNAL_MESHER"] = "off"
    j = [([3, 4], 1.0), ({"x": (0, 5)}, 2.0), ({"grid": "ab", "lo": (0, 0, 0), "d": 2.0, "v": np.arange(8.0).reshape(2, 2, 2)}, 0.0)]
    check("local sizes of a job", [meshers._local(e) for e in j] == [{"faces": [3, 4], "size_mm": 1.0}, {"box": {"x": [0.0, 5.0]}, "size_mm": 2.0}, {"grid": {"lo": [0.0, 0.0, 0.0], "step": 2.0, "counts": [2, 2, 2], "sizes": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]}}], [meshers._local(e) for e in j])


def torus(tmp):  # a piece of a torus whose own surface leaves the quick box that Gmsh gives for it
    import math, gmsh as g
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    p = str(Path(tmp, "torus.step")); w = STEPControl_Writer(); w.Transfer(BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 2, 3)), 20, 6, math.pi / 2, math.pi, math.radians(24)).Shape(), STEPControl_AsIs); w.Write(p)
    g.initialize(); g.option.setNumber("General.Terminal", 0); g.model.occ.importShapes(p); g.model.occ.synchronize(); quick, P = {}, {}
    for _, f in g.model.getEntities(2):
        quick[f] = g.model.getBoundingBox(2, f)
        P[f] = np.concatenate([np.reshape(g.model.getValue(1, e, np.linspace(*[b[0] for b in g.model.getParametrizationBounds(1, e)], 200)), (-1, 3)) for _, e in g.model.getBoundary([(2, f)], oriented=False)])  # points on its edges
    g.finalize(); out = lambda f, b: float(max((np.array(b[:3]) - P[f]).max(), (P[f] - b[3:]).max()))
    exact = meshers.exact_boxes(p, {100 + f: f for f in quick}, [100 + f for f in quick]); a, b = max(out(f, quick[f]) for f in quick), max(out(f, exact[100 + f]) for f in quick)
    check("a piece of a torus: the exact box holds its edges, the quick one does not", a > 0.1 and b < 1e-5, (a, b)); check("no exact box without a CAD file", meshers.exact_boxes(p + "x", {1: 1}, [1]) == {})


def alive(tmp):
    os.environ["RATCHET_HOME"] = tmp; step = Path(tmp, "part.step"); step.write_bytes(b"ISO-10303-21;\r\n\0" * 20000)
    def use(mode): meshers.stop(); meshers._PAUSE.update(bad=0, until=0.0, why=None); os.environ["RATCHET_EXTERNAL_MESHER"] = manifest(tmp, mode); return meshers.external()[0]
    def ask(m, **k):
        try: return meshers.mesh(m, step, 3.0, 12, boxes=BOX1, **k)[1]
        except meshers.Failed as ex: return str(ex)
    m = use("one"); a = ask(m), meshers._S["p"].pid; b = ask(m), meshers._S["p"].pid; check("one process for two jobs", a[0] is False and b[0] is True and a[1] == b[1], (a, b))
    for mode, want in (("refuse", "Stand-in refused this shape: this stand-in meshes nothing"), ("fail", "Stand-in failed (code 1): ValueError: something"), ("chat", "the answer of Stand-in cannot be read"), ("crash", f"Stand-in crashed (code {'0xc0000005' if os.name == 'nt' else -11}), see mesher.log in the data folder"), ("empty", "the mesh of Stand-in is not usable: there is no mesh")):
        got = ask(use(mode)); check(f"{mode}: says why", got == want, got)
    m = use("crash once"); got = ask(m), ask(m, keep="a"), ask(m); check("a crash: the next job runs again", got[0] is False and "crashed" in str(got[1]) and got[2] is False, got)
    m = use("crash"); ask(m); ask(m); t = time.perf_counter(); got = ask(m); check("two crashes in a row: not asked again", "crashed" in got and meshers._S["p"] is None and time.perf_counter() - t < 0.1, got)
    was = meshers.LIMIT_S, meshers.START_S; meshers.LIMIT_S, meshers.START_S = {None: 1}, 3
    m = use("hang"); t = time.perf_counter(); got = ask(m); check("a hang is stopped", got == "Stand-in did not finish within 1 s and was stopped" and 3 < time.perf_counter() - t < 20 and meshers._S["p"] is None, got)
    class Stop(Exception): pass
    import importlib.util  # a second copy of the module is the check, this one the live worker that lends its program
    spec = importlib.util.spec_from_file_location("meshers_check", meshers.__file__); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c); at = meshers.lend()
    def lent(m, address=None, **k):
        c.stop(); os.environ["RATCHET_MESHER"] = address or at
        try: return c.mesh(m, step, 3.0, 12, boxes=BOX1, **k)[1]
        except c.Failed as ex: return str(ex)
    meshers.LIMIT_S, meshers.START_S = was; m = use("one"); ask(m); pid = meshers._S["p"].pid; got = lent(m)
    check("a lent program: no second one", got is True and c._S["p"] is None and meshers._S["p"].pid == pid and meshers.lent_ago() < 5, got)
    got = lent(m, "1:00"), "RATCHET_MESHER" in os.environ; check("nobody lends: a program of its own", got == (False, False) and c._S["p"] is not None, got)
    got = lent(use("refuse")); check("a lent program refuses", got == "Stand-in refused this shape: this stand-in meshes nothing" and c._S["p"] is None, got)
    m = use("hang")
    try: got = lent(m, tick=lambda: (_ for _ in ()).throw(Stop()))
    except Stop: got = None
    end = time.perf_counter() + 5
    while meshers._S["p"] is not None and time.perf_counter() < end: time.sleep(0.05)
    check("a stopped check ends the lent job", got is None and meshers._S["p"] is None and c._S["p"] is None, got); c.stop(); os.environ.pop("RATCHET_MESHER", None); meshers.LIMIT_S, meshers.START_S = {None: 1}, 3
    def tick(): raise Stop
    m = use("hang"); t = time.perf_counter()
    try: meshers.mesh(m, step, 3.0, 12, tick=tick); got = "no Stop"
    except Stop: got = meshers._S["p"]
    check("a stopped run ends the program", got is None and time.perf_counter() - t < 3, got)
    meshers.LIMIT_S, meshers.START_S = was; meshers.stop()


def run(pd, man):  # one engine run -> (exit code, results.json, all it printed)
    r = testkit.run("engine.py", pd, env={"RATCHET_EXTERNAL_MESHER": man}); p = Path(pd, "results.json")
    return r.returncode, json.loads(p.read_text(encoding="utf-8")) if p.exists() else None, r.stdout + r.stderr


def part(tmp, name, size):  # a copy with a coarser mesh; its results on Gmsh
    pd = testkit.copy_part(name, tmp); sp = pd / "setup.json"; s = json.loads(sp.read_text(encoding="utf-8")); s["mesh"]["size_mm"] = size; sp.write_text(json.dumps(s), encoding="utf-8")
    rc, ref, out = run(pd, "off"); check(f"{name} on Gmsh: the result names no mesher", ref and "mesher" not in ref and "Mesher:" not in (pd / "report.md").read_text(encoding="utf-8"), out[-600:]); return pd, rc, ref


def decks(pd): return [(pd / "fea" / t / "job.inp").read_bytes() for t in ("coarse", "fine")]


def far(ref, res):  # the largest change of a probe on either level, relative
    return max(abs(res["levels"][t]["probes"][k] / v - 1) for t in ("coarse", "fine") for k, v in ref["levels"][t]["probes"].items() if abs(v) > 1e-9)


def fallback(tmp):
    pd, rc0, ref = part(tmp, "cantilever-01", 5); want = decks(pd)
    for name, mode, why, over in (("missing", "gmsh", "the program of Stand-in is missing", {"program": "gone/mesher.exe"}), ("refusing", "refuse", "Stand-in refused this shape: this stand-in meshes nothing", {}),
                                  ("crashing", "crash", f"Stand-in crashed (code {'0xc0000005' if os.name == 'nt' else -11}), see mesher.log in the data folder", {}), ("inverting", "flat", "the mesh of Stand-in is not usable: ", {})):
        shutil.rmtree(pd / "fea" / "meshcache", ignore_errors=True); rc, res, out = run(pd, manifest(tmp, mode, **over)); by = (res or {}).get("mesher") or {}
        check(f"{name} external mesher: Gmsh runs and says why", rc == rc0 and by.get("ran") == "gmsh" and by["why"].startswith(why) and f"Gmsh meshes this body: {why}" in out and f"Mesher: Gmsh ({why}" in (pd / "report.md").read_text(encoding="utf-8"), (rc, by, out[-900:]))
        check(f"{name} external mesher: same decks, same probes", res and decks(pd) == want and far(ref, res) == 0)
    pd, rc0, ref = part(tmp, "shell-lbracket-01", 5); want = decks(pd); shutil.rmtree(pd / "fea"); rc, res, out = run(pd, manifest(tmp)); by = (res or {}).get("mesher") or {}
    st = {k for f in (pd / "fea").glob("timing-*.json") for k in json.loads(f.read_text(encoding="utf-8"))["stages"]}
    check("a shell with an external mesher: Gmsh meshes it, in its own process", rc == rc0 and by.get("why") == "the skin of a shell is always meshed by Gmsh" and decks(pd) == want and far(ref, res) == 0 and {"coarse.mesh_worker_call", "fine.mesh_worker_call"} <= st, (rc, by, sorted(st), out[-600:]))


def warm(tmp):  # the same in the warm worker, where the program stays alive between two shapes
    os.environ.update(RATCHET_HOME=tmp, PARTS_DIR=str(Path(tmp, "parts")), ENGINE_LOCK=str(Path(tmp, "engine.lock"))); pd = testkit.block(tmp); updates = lambda man: testkit.updates(pd, "RATCHET_EXTERNAL_MESHER", man)
    by = lambda got: [(r[k] or {}).get("mesher") for r in got for k in ("level", "refined")]; end = lambda got: [(r["error"], r["log"][-5:]) for r in got]; ref = updates("off")
    check("warm updates on Gmsh: nothing is said about it", all(r["rc"] == 0 and r["refined"] for r in ref) and not any(by(ref)) and "made_by" not in testkit.head(pd), (by(ref), end(ref)))
    got = updates(manifest(tmp)); check("a warm worker meshes on the stand-in", all(b and b["ran"] == "external" for b in by(got)) and testkit.head(pd)["made_by"] == "Meshed by Stand-in and solved by CalculiX.", (by(got), testkit.head(pd), end(got)))
    for name, mode, why, over in (("missing", "gmsh", "the program of Stand-in is missing", {"program": "gone/mesher.exe"}), ("refusing", "refuse", "Stand-in refused this shape: this stand-in meshes nothing", {}),
                                  ("crashing", "crash", f"Stand-in crashed (code {'0xc0000005' if os.name == 'nt' else -11}), see mesher.log in the data folder", {})):
        shutil.rmtree(pd / "fea", ignore_errors=True); got = updates(manifest(tmp, mode, **over))
        check(f"warm, {name} external mesher: Gmsh runs and says why", all(b and b["ran"] == "gmsh" and b["why"] == why for b in by(got)) and testkit.head(pd)["made_by"] == f"Meshed by Gmsh and solved by CalculiX: {why}.", (by(got), testkit.head(pd), end(got)))
        check(f"warm, {name} external mesher: same results", all(a[k]["probes"] == (b[k] or {}).get("probes") for a, b in zip(ref, got) for k in ("level", "refined")), [(a[k]["probes"], (b[k] or {}).get("probes")) for a, b in zip(ref, got) for k in ("level", "refined")])


def works(tmp):
    pd, rc0, ref = part(tmp, "conn-contact-01", 6); why = "Stand-in 0.1 is installed and meshed every body"
    rc, res, out = run(pd, manifest(tmp)); by = (res or {}).get("mesher")
    check("an assembly on the stand-in", rc == rc0 and by == {"ran": "external", "name": "Stand-in", "version": "0.1", "why": why} and f"Mesher: Stand-in 0.1 ({why})" in (pd / "report.md").read_text(encoding="utf-8") and out.count("Stand-in 0.1 meshed this body") >= 4, (rc, by, out[-900:]))
    check("the assembly: results within 5 %", res and far(ref, res) < 0.05, res and far(ref, res))
    rc, res, out = run(pd, manifest(tmp, "crash")); check("its meshes are kept for the next run", rc == rc0 and res["mesher"]["ran"] == "external" and "meshed this body" not in out and "reused the mesh built earlier" in out, out[-900:])
    shutil.rmtree(pd / "fea" / "meshcache"); rc, res, out = run(pd, manifest(tmp, "part only")); by = (res or {}).get("mesher") or {}
    check("one body refused: only that body on Gmsh", rc == rc0 and by.get("ran") == "mixed" and by["name"] == "Stand-in and Gmsh" and by["why"].endswith(": Stand-in refused this shape: this stand-in meshes nothing") and "PART" not in by["why"], (rc, by, out[-900:]))


def real(tmp):
    man = os.environ.get("RATCHET_TEST_EXTERNAL_MESHER")
    if not man: return print("a real external mesher: SKIP (RATCHET_TEST_EXTERNAL_MESHER is not set)")
    for name, size in (("cantilever-01", 5), ("conn-contact-01", 6)):
        pd, rc0, ref = part(tmp, name, size); rc, res, out = run(pd, man); by = (res or {}).get("mesher") or {}
        check(f"{name} on the real external mesher", rc == rc0 and by.get("ran") == "external", (rc, by, out[-900:]))
        if res: d = far(ref, res); check(f"{name}: every probe within 5 % ({100 * d:.2f} %)", d < 0.05, (ref["levels"], res["levels"]))


for f in [unit, alive, fallback, warm, works, real]:
    if not sys.argv[1:] or f.__name__ in sys.argv[1:]:
        with tempfile.TemporaryDirectory(prefix="meshers-") as tmp_: f(tmp_)
sys.exit(1 if FAIL else 0)
