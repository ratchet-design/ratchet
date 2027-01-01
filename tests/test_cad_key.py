"""cad/cad.key: a part whose own script and files did not change is not built again, and any doubt or change builds it."""
import contextlib, json, os, pathlib, runpy, shutil, subprocess, sys, tempfile, time, types
from concurrent.futures import ThreadPoolExecutor
APP = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(APP))
import oskit, cadreads, contract, testkit, viz  # noqa: F401,E402
import numpy as np  # noqa: E402
PLAIN = "import json\nfrom build123d import Box\np = json.load(open('params.json'))\npart = Box(p['a'], 10, 10)\n"


def faces(pd):
    r = subprocess.run([sys.executable, str(APP / "engine.py"), str(pd), "faces"], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    return "not read again" in r.stdout, json.load(open(pd / "cad" / "props.json"))["volume_mm3"]


def part(t, name, text):
    pd = pathlib.Path(t) / name; (pd / "cad").mkdir(parents=True); (pd / "cad" / "part.py").write_text(text); (pd / "cad" / "params.json").write_text('{"a": 20}'); return pd, pd / "cad" / "part.py"


def reads(pd): return set(json.load(open(pd / "cad" / "cad.key"))["reads"])


def values(t):
    pd, src = part(t, "values", PLAIN)
    kept, v = faces(pd); assert not kept and abs(v - 2000) < 1e-6 and reads(pd) == {"part.py", "params.json"}
    t0 = time.perf_counter(); kept, v = faces(pd); assert kept and abs(v - 2000) < 1e-6; print(f"second run {time.perf_counter() - t0:.2f} s")
    (pd / "cad" / "params.json").write_text('{"a": 30}'); kept, v = faces(pd); assert not kept and abs(v - 3000) < 1e-6


def module(t):  # a module beside the script
    pd, src = part(t, "module", "import shape\nfrom build123d import Box\npart = Box(shape.L, 10, 10)\n")
    (pd / "cad" / "shape.py").write_text("L = 12\n"); kept, v = faces(pd); assert not kept and abs(v - 1200) < 1e-6
    assert faces(pd)[0]
    (pd / "cad" / "shape.py").write_text("L = 13\n"); kept, v = faces(pd); assert not kept and abs(v - 1300) < 1e-6


def upload(t):  # a file the CAD kernel reads itself
    pd, src = part(t, "upload", "from build123d import Box\npart = Box(13, 10, 10)\n"); faces(pd)
    (pd / "inputs").mkdir(); (pd / "inputs" / "part.step").write_bytes((pd / "cad" / "part.step").read_bytes())
    src.write_text("from build123d import *\npart = import_step('../inputs/part.step').solid() + Pos(0, 0, 10) * Box(13, 10, 10)\n")
    kept, v = faces(pd); assert not kept and abs(v - 2600) < 1e-6 and "../inputs/part.step" in reads(pd)
    assert faces(pd)[0]
    with open(pd / "inputs" / "part.step", "a") as f: f.write("\n")
    assert not faces(pd)[0]


def asked(t):  # the line CONTRACT.md tells every script to write
    pd, src = part(t, "asked", 'import json, os\nfrom build123d import Box\nP = {"a": 10}\nif os.path.exists("params.json"): P.update(json.load(open("params.json")))\npart = Box(P["a"], 10, 10)\n'); pj = pd / "cad" / "params.json"
    def then(kept, volume): k, v = faces(pd); assert k == kept and abs(v - volume) < 1e-6, (k, v, kept, volume)
    then(False, 2000); then(True, 2000); assert reads(pd) == {"part.py", "params.json"}
    pj.write_text('{"a": 30}'); then(False, 3000)
    pj.unlink(); then(False, 1000); then(True, 1000)
    pj.write_text('{"a": 40}'); then(False, 4000); then(True, 4000)


@contextlib.contextmanager
def locked(f):  # open for nobody else, as a virus scanner or a sync program does it. Elsewhere than on Windows a folder stands for a file that is there and cannot be read
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True); k.CreateFileW.restype = wintypes.HANDLE; k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]; k.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k.CreateFileW(str(f), 0x80000000, 0, None, 3, 0, None); assert h != wintypes.HANDLE(-1).value, ctypes.get_last_error()
        try: yield
        finally: k.CloseHandle(h)
    else:
        text = f.read_text(); f.unlink(); f.mkdir()
        try: yield
        finally: f.rmdir(); f.write_text(text)


ASK = 'import os\na = os.path.exists("params.json")\n'


def questions(t):  # what files() says of a script, without a shape: on the main thread, in the script's folder
    cadd = pathlib.Path(t) / "questions" / "cad"; cadd.mkdir(parents=True); other = pathlib.Path(t) / "elsewhere"; other.mkdir(); pj = cadd / "params.json"; home = os.getcwd(); sys.path.insert(0, str(cadd))
    def key(text, helper=None, folder=cadd, during=lambda: None):
        (cadd / "part.py").write_text(text); (cadd / "beside.py").write_text(helper or ""); sys.modules.pop("beside", None); os.chdir(cadd)
        try:
            with cadreads.Reading(folder) as r: runpy.run_path(str(cadd / "part.py"))
            during(); return r.files()
        finally: os.chdir(home); sys.modules.pop("beside", None)
    try:
        sys.dont_write_bytecode = True  # beside.py changes faster than its time stamp
        k = key(ASK); assert k["params.json"] is None and cadreads.same(k, cadd)  # not there
        pj.write_text("{}"); assert not cadreads.same(k, cadd)
        k = key(ASK); assert k["params.json"] == cadreads.sha(pj) and cadreads.same(k, cadd)
        with locked(pj): assert not cadreads.same(k, cadd) and key(ASK) is None
        pj.unlink(); assert not cadreads.same(k, cadd); k = key(ASK)
        with_file = lambda: pj.write_text("{}")
        assert key(ASK, during=with_file) is None  # it came while the script ran
        with locked(pj): assert not cadreads.same(k, cadd)  # locked is not missing
        k = key(ASK, folder=other); assert k and any(os.path.samefile(os.path.join(other, f), pj) for f in k), k  # the folder the script ran in, not the one named
        assert key("import beside\n" + ASK, "import os\nb = os.path.exists('params.json')\n")
        away = f"os.chdir({str(other)!r})\n"
        for text, helper in ((ASK.replace("a =", away + "a ="), None), ("import beside\n" + ASK, "import os\n" + away), ("import beside\n" + ASK, "import os\ndef go(): os.chdir('..')\n"), (ASK.replace("a =", f"getattr(os, 'ch' + 'dir')({str(other)!r})\na ="), None),
                             (ASK + "os = None\n", None), (ASK + "def f(os): pass\n", None), (ASK + "path = 1\n", None), (ASK + "p = os.path\nos.path = p\n", None), (ASK + "setattr(os, 'path', os.path)\n", None), (ASK + "import json as os\n", None),
                             (ASK + "try: 1 / 0\nexcept ZeroDivisionError as os: pass\n", None), ("import beside\n" + ASK, "import os\nos.path = os.path\n"), ("from beside import *\n" + ASK, "x = 1\n"), ("from beside import os\na = os.path.exists('params.json')\n", "import os\n"),
                             ("import os as o\na = o.path.exists('params.json')\n", None), ("from os.path import exists\na = exists('params.json')\n", None), ("import os.path\na = os.path.exists('params.json')\n", None), ("from pathlib import Path\na = Path('params.json').exists()\n", None),
                             ("import os\na = os.path.exists('x')\n", None), ("import os\na = os.path.exists('./params.json')\n", None), (ASK + "b = os.path.isfile('params.json')\n", None)):
            assert key(text, helper) is None, (text, helper)
    finally: sys.path.remove(str(cadd)); sys.dont_write_bytecode = False


def doubt(t, i, text):
    pd, src = part(t, f"doubt{i}", text); faces(pd); assert not (pd / "cad" / "cad.key").exists(), text


# --- a part that recon.py rebuilt from a topology layout: its script is always contract.PART_PY
def rebuilt(t, name, mode="mesh_3d", base="sketch", app=None):
    """Such a part, small: a 20 x 10 x 10 mm facet body whose middle ring moves with `smooth`, or a 60 x 40 x 10 mm plate with a cutout, its base drawn or read from cad/domain.step."""
    pd = pathlib.Path(t) / name; (pd / "cad").mkdir(parents=True); M = {"mode": mode, "rho": 7.85e-9, "ms": 4.0, "warnings": [], "cyclic": None, "mirror": []}
    if mode == "mesh_3d":
        M.update(params={"smooth": 1}, domain_volume_mm3=2000.0); ring = [(0, 0), (10, 0), (10, 10), (0, 10)]; v = [(x, *p) for x in (0, 10, 20) for p in ring]
        q = [(a + k, a + (k + 1) % 4, a + 4 + (k + 1) % 4, a + 4 + k) for a in (0, 4) for k in range(4)] + [(0, 3, 2, 1), (8, 9, 10, 11)]
        Z = {"verts": np.array(v, float), "tris": np.array([x for a, b, c, d in q for x in ((a, b, c), (a, c, d))]), "pinned": np.array([p[0] != 10 for p in v])}
    else:
        import shapely
        pl = {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]}; c = [[0, 0], [60, 0], [60, 40], [0, 40]]; gu, gw = np.linspace(-10, 70, 81), np.linspace(-10, 50, 61); GU, GW = np.meshgrid(gu, gw, indexing="ij")
        nodes = [{"id": "sk_base", "type": "sketch", "plane": pl, "loops": [[{"kind": "line", "p0": c[i - 1], "p1": c[i]} for i in range(4)]]}, {"id": "base", "type": "extrude", "sketch": "sk_base", "op": "new", "end": "blind", "depth": 10.0}]
        if base == "import":
            from build123d import Align, Box, export_step
            nodes = [{"id": "base", "type": "import", "step": "cad/domain.step"}]; export_step(Box(60, 40, 10, align=(Align.MIN,) * 3), str(pd / "cad" / "domain.step"))
        M.update(params={"iso": 0.5, "web_mm": 1.0, "corner_r_mm": 1.0}, limits={"min_web_mm": 1.0, "min_wall_mm": 1.0, "inside_corner_r_mm": 1.0, "min_slot_mm": 1.0, "min_hole_d_mm": 1.0}, domain_volume_mm3=24000.0, base=base, base_nodes=nodes, plane=pl)
        Z = {"F": np.where((GU > 20) & (GU < 40) & (GW > 12) & (GW < 28), 0.1, 1.0), "gu": gu, "gw": gw, "D": np.frombuffer(shapely.to_wkb(shapely.box(0, 0, 60, 40)), np.uint8), "K": np.frombuffer(shapely.to_wkb(shapely.box(0, 0, 5, 40)), np.uint8)}
    np.savez(pd / "cad" / "recon.npz", meta=np.array(json.dumps(M)), **Z); (pd / "cad" / "params.json").write_text(json.dumps(M["params"])); (pd / "recon.json").write_text(json.dumps({"mode": mode}))
    (pd / "cad" / "part.py").write_text(contract.PART_PY.format(date="2026-12-25T10:00:00+01:00", mode=mode, process="am_sls" if mode == "mesh_3d" else "profile_2d", knobs=contract.KNOBS[mode], params=json.dumps(M["params"]), app=str(app or APP)), encoding="utf-8"); return pd


def outputs(pd):
    props = json.load(open(pd / "cad" / "props.json")); props.pop("mass_kg", None)
    return viz.step_key(str(pd / "cad" / "part.step")), (pd / "cad" / "features.json").read_bytes(), (pd / "recon.json").read_bytes(), props


def recon_runs(t):  # the engine itself, run after run
    pd = rebuilt(t, "recon"); pj = pd / "cad" / "params.json"
    def then(kept, what): k, v = faces(pd); assert k == kept, what; return v, outputs(pd)
    v1, first = then(False, "first run"); assert "recon" in json.load(open(pd / "cad" / "cad.key"))
    t0 = time.perf_counter(); assert then(True, "nothing changed") == (v1, first); print(f"second run of a rebuilt part {time.perf_counter() - t0:.2f} s")
    pj.write_text('{"smooth": 6}'); v2, second = then(False, "another value"); assert abs(v2 - v1) > 1 and second != first
    # a build that is stopped once the script has written its files, before there is a STEP file; then the change is taken back
    pj.write_text('{"smooth": 1}'); subprocess.run([sys.executable, "-c", "import os, sys\nsys.path.insert(0, sys.argv[1])\nimport cadload\ncadload.kernel(); cadload.run('part.py'); os._exit(9)", str(APP)], cwd=pd / "cad")
    assert (pd / "cad" / "features.json").exists() and json.load(open(pd / "recon.json"))["params"] == {"smooth": 1}
    pj.write_text('{"smooth": 6}'); assert then(False, "a stopped build and an undo") == (v2, second)
    pj.write_text('{"smooth": 1}'); assert then(False, "undo") == (v1, first)
    (pd / "cad" / "features.json").unlink(); assert then(False, "no features.json") == (v1, first)


def recon_old_app(t):  # the app folder the part was made with is still there, with another recon.py
    old = pathlib.Path(t) / "old app"; old.mkdir(); (old / "recon.py").write_text("from build123d import Box\ndef build(P): return Box(3, 10, 10)\n")
    pd = rebuilt(t, "recon-old", app=old); kept, v = faces(pd); assert not kept and abs(v - 300) < 1e-6 and not (pd / "cad" / "cad.key").exists()


def recon_same(t, name, mode, base, run):  # the check with the key and without it: the same numbers and files
    a = rebuilt(t, name, mode, base); L = 20 if mode == "mesh_3d" else 60; S = json.loads(json.dumps(testkit.BLOCK_SETUP).replace('"at": 100', f'"at": {L}')); S["criteria"] = {"stress_probe": "vm", "sf_required": 1.5}
    (a / "setup.json").write_text(json.dumps(S)); (a / "brief.json").write_text(json.dumps({"part": name, "title": name})); faces(a); b = a.with_name(name + "-again"); shutil.copytree(a, b); (b / "cad" / "cad.key").unlink()
    def check(pd):
        r = subprocess.run([sys.executable, str(APP / "engine.py"), str(pd), *run], capture_output=True, text=True, encoding="utf-8"); assert r.returncode in (0, 1), r.stdout + r.stderr
        R = json.load(open(pd / "results.json")) if not run else {}; L = R["levels"] if R else {"coarse": json.load(open(pd / "fea" / "coarse" / "level.json"))}
        return "not read again" in r.stdout, outputs(pd), (pd / "cad" / "faces.json").read_bytes(), {n: {k: lv[k] for k in ("nodes", "elements", "probes")} for n, lv in L.items()}, {k: R.get(k) for k in ("pass", "sf", "checks", "change_pct", "converged")}
    (ka, *A), (kb, *B) = check(a), check(b); assert ka and not kb and A == B, (ka, kb, A[2:], B[2:]); assert run or A[3]["sf"], A


def recon_doubts(t):  # engine.cad_current after every kind of change, without a build
    import engine
    def current(pd): engine.P = str(pd); return engine.cad_current(engine.path("cad", "part.py"), engine.path("cad", "part.step"))
    pd = rebuilt(t, "recon-doubts"); faces(pd); cadd = pd / "cad"; assert current(pd)
    for f in ("cad/part.py", "cad/params.json", "cad/recon.npz", "cad/domain.step", "cad/part.step", "cad/features.json", "recon.json", "cad/props.json"):
        p = pd / f; b = p.read_bytes() if p.exists() else None
        for new in ([b.replace(b"0", b"1"), b + b"\n#", None] if b else [b"x"]):
            if new == b or f == "cad/props.json" and new == b + b"\n#": continue
            if new is None: p.unlink()
            else: p.write_bytes(new)
            assert not current(pd), (f, new and new[-30:])
        if b: p.write_bytes(b)
        else: p.unlink()
        assert current(pd), f
    src = (cadd / "part.py").read_text(encoding="utf-8")
    for a, b in (("build(P)", "build(P) "), ('{"smooth": 1}', '{"smooth": 1 + 1}'), (repr(str(APP)), repr(str(APP)) + " + ''"), ("2026-12-25T", "coding: x"), ("#   smooth", "import os\n#   smooth"), ("am_sls", 'x"\nP = 1'), ("# cad", "\ufeff# cad")):
        assert src.count(a) == 1 and cadreads._recon_script(src) and cadreads._recon_script(src.replace(a, b)) is None, (a, b)
    def refused(what): assert not current(pd) and cadreads.recon_reads(cadd) is None, what
    os.environ["DESIGNLOOP_APP"] = str(APP); refused("DESIGNLOOP_APP"); del os.environ["DESIGNLOOP_APP"]
    (cadd / "shapely.py").write_text(""); refused("a module beside the script"); (cadd / "shapely.py").unlink()
    was = cadreads._app; cadreads._app = lambda: {**was(), "recon": "x"}; refused("the app's files changed since this process loaded them"); cadreads._app = was
    mine = sys.modules.pop("recon", None); sys.modules["recon"] = types.ModuleType("recon"); sys.modules["recon"].__file__ = str(cadd / "recon.py"); refused("another app's recon.py is loaded"); del sys.modules["recon"]
    if mine: sys.modules["recon"] = mine
    assert current(pd)
    gone = pathlib.Path(t) / "gone"; pd = rebuilt(t, "recon-gone", app=gone); faces(pd); assert current(pd)  # made by an app folder that is not there: this app builds it
    gone.mkdir(); assert not current(pd)


def recon_live(t):  # the warm worker: a drag in its side folder, then the release
    import live
    pd = rebuilt(t, "recon-live"); v1 = faces(pd)[1]; key = (pd / "cad" / "cad.key").read_bytes(); d = live.side_folder(str(pd))
    assert live.geometry(d, {"smooth": 6}, measure=False)[0] == "rebuilt" and not os.path.exists(os.path.join(d, "cad", "cad.key")) and (pd / "cad" / "cad.key").read_bytes() == key
    assert faces(pd) == (True, v1)
    assert live.geometry(str(pd), {"smooth": 6})[0] == "rebuilt"; was = outputs(pd); kept, v = faces(pd); assert kept and abs(v - v1) > 1 and outputs(pd) == was
    (pd / "cad" / "cad.key").unlink(); assert faces(pd) == (False, v) and outputs(pd)[3] == was[3]


DOUBT = ("import time\nfrom build123d import Box\npart = Box(10, 10, 10)\n", "import os\nfrom build123d import Box\npart = Box(11 if os.path.exists('x') else 10, 10, 10)\n",
         "from build123d import Box\nopen('note.txt', 'w').write('x')\npart = Box(10, 10, 10)\n", "import numpy as np\nfrom build123d import Box\npart = Box(10 + np.random.rand(), 10, 10)\n")
with tempfile.TemporaryDirectory() as t, ThreadPoolExecutor(4) as ex:
    jobs = [ex.submit(f, t) for f in (values, asked, module, upload)] + [ex.submit(doubt, t, i, d) for i, d in enumerate(DOUBT)]
    jobs += [ex.submit(f, t) for f in (recon_runs, recon_old_app)] + [ex.submit(recon_same, t, *a) for a in (("recon-mesh", "mesh_3d", "", ["coarse"]), ("recon-import", "profile_2d", "import", ["coarse"]), ("recon-stress", "profile_2d", "sketch", []))]
    for j in jobs: j.result()
    questions(t)
    import live  # the warm worker leaves the same key
    pd, src = part(t, "warm", PLAIN); assert live.geometry(str(pd), {"a": 25})[0] == "rebuilt"
    kept, v = faces(pd); assert kept and abs(v - 2500) < 1e-6
    recon_live(t); sys.argv = ["engine.py", str(pd), "faces"]; recon_doubts(t)
print("test_cad_key OK")
