"""The live update's shortcuts: a drag solves on the quick mesh, and the release of the value it solved last reads those stresses again. Every change of the
shape, the setup or the solver solves. Run from the repository folder: pixi run python tests/test_live_reuse.py"""
import json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from testkit import FAIL, ok

HERE = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="live-reuse-test-")); PARTS = TMP / "parts"; PARTS.mkdir()
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), ENGINE_LOCK=str(TMP / "engine.lock")); os.environ.pop("ENGINE_LOCK_HELD", None)
for k in ("RATCHET_PREVIEW_NODES", "RATCHET_PREVIEW_MM", "RATCHET_PREVIEW_REFINE"): os.environ.pop(k, None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import events, live, zones


STEEL = {"name": "test steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "Sut_MPa": 500, "density_t_mm3": 7.85e-9}
A = "A = (Align.MIN, Align.MIN, Align.MIN)\n"
HEAD = '''import json
DIMS = [{"name": "H", "label": "H", "value": 10, "min": 5, "max": 30, "step": 0.5}]
P = {**{d["name"]: d["value"] for d in DIMS}, **json.load(open("params.json"))}
from build123d import *
''' + A
ONE = HEAD + 'part = Box(100, 20, P["H"], align=A) - Pos(40, 10, 0) * Cylinder(4, 60)\n'
TWO = HEAD + 'part = Compound(children=[Box(50, 20, P["H"], align=A) - Pos(20, 10, 0) * Cylinder(3, 60), Pos(50, 0, 0) * Box(50, 20, P["H"], align=A)])\n'
SETUP = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 5}, "regions": {"X0": {"plane": {"axis": "x", "at": 0}}, "END": {"plane": {"axis": "x", "at": 100}}}, "bcs": [{"region": "X0", "dofs": [1, 2, 3]}],
         "loads": [{"type": "force", "region": "END", "vector": [0, 0, -300]}], "probes": {"u": {"region": "END", "field": "U", "comp": "uz", "reduce": "mean"}, "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.2}}
JOINED = {**SETUP, "regions": {"X0": SETUP["regions"]["X0"], "END": {"plane": {"axis": "x", "at": 100}, "body": "SOLID_2"}, "J1": {"plane": {"axis": "x", "at": 50}}, "J2": {"plane": {"axis": "x", "at": 50}, "body": "SOLID_2"}}, "part_solid": 1,
          "mating_parts": [{"name": "SOLID_2", "solid": 2, "material": {**STEEL, "name": "test aluminium", "E_MPa": 70000}, "criteria": {"sf_required": 1}}], "connections": [{"name": "JOINT", "type": "bonded", "a": "J1", "b": "J2"}]}


def new(n, src, setup):
    pd = PARTS / n
    for d in ("cad", "inputs", ".mcp"): (pd / d).mkdir(parents=True)
    (pd / "brief.json").write_text(json.dumps({"part": n, "title": n, "objective": "analysis"})); (pd / "cad/part.py").write_text(src, encoding="utf-8"); (pd / "cad/params.json").write_text("{}"); (pd / "setup.json").write_text(json.dumps(setup)); return pd


def job(pd, **k): return live.request({"part": str(pd), "viz": False, **k})
def drag(pd, h): return job(pd, drag=True, params={"H": h})
def release(pd, h): return live.run_change(str(pd), events.change(pd, "user", params={"H": h}), refine=True)
def reused(r): return any("nothing to solve" in x and "[preview]" in x for x in r.get("log") or [])
def close(a, b, tol): return bool(a) and bool(b) and all(abs(a[k] / b[k] - 1) <= tol for k in b)


def shape(pd): return json.loads((pd / "cad/props.json").read_text())["volume_mm3"]


for n, src, setup in (("block", ONE, {**SETUP, "mesh": {"size_mm": 2.5}}), ("joined", TWO, JOINED)):
    pd = new(n, src, setup); r = job(pd, refine=True)
    ok(f"{n}: opens with a quick level and a refined one", r["rc"] == 0 and r["level"]["nodes"] <= 2 * live.QUICK_NODES and r["refined"]["nodes"] > r["level"]["nodes"], (r["error"], r.get("level") and r["level"]["nodes"], r.get("refined") and r["refined"]["nodes"]))
    d = drag(pd, 12); ok(f"{n}: the drag solves", d["rc"] == 0 and not reused(d) and d["level"]["nodes"] <= 2 * live.QUICK_NODES, d["error"])
    r = release(pd, 12)
    ok(f"{n}: the release of the same value reads the drag's stresses again", r["rc"] == 0 and reused(r) and r["level"]["probes"] == d["level"]["probes"] and r["level"]["nodes"] == d["level"]["nodes"], (r["error"], r["log"][-4:]))
    ok(f"{n}: and is refined", bool(r.get("refined")) and r["refined"]["nodes"] > r["level"]["nodes"])
    q = PARTS / f"{n}-fresh"; shutil.copytree(pd, q, ignore=shutil.ignore_patterns("fea", "viz", ".mcp", "part.step", "props.json", "faces.json", "facemap.json", "mesh", "log.jsonl")); (q / ".mcp").mkdir(exist_ok=True); f = job(q, refine=True)
    ok(f"{n}: the released shape is the one of a full rebuild", f["rc"] == 0 and abs(shape(pd) / shape(q) - 1) < 1e-9, (f["error"], shape(pd), shape(q)))
    ok(f"{n}: so is its deflection within 0.5%", f["rc"] == 0 and close({"u": r["refined"]["probes"]["u"]}, {"u": f["refined"]["probes"]["u"]}, 0.005), (r["refined"]["probes"], f["refined"] and f["refined"]["probes"]))
    if n == "joined": continue
    r = release(pd, 14); ok("another value than the drag's last is solved", r["rc"] == 0 and not reused(r), r["error"])
    drag(pd, 15); s = json.loads((pd / "setup.json").read_text()); s["loads"][0]["vector"][2] = -600; u = json.loads((pd / ".mcp/live/fea/preview/level.json").read_text())["probes"]; (pd / "setup.json").write_text(json.dumps(s)); r = release(pd, 15)
    ok("a load changed after the drag is solved: twice the load, twice the numbers", r["rc"] == 0 and not reused(r) and close(r["level"]["probes"], {k: 2 * v for k, v in u.items()}, 0.001), (r["error"], r["level"] and r["level"]["probes"], u))
    drag(pd, 16); f = pd / ".mcp/live/fea/preview" / zones.STAMP; st = json.loads(f.read_text()); st["deck"] = "another solver"; f.write_text(json.dumps(st)); r = release(pd, 16)
    ok("stresses of another model or solver are not read", r["rc"] == 0 and not reused(r), r["error"])
    r = job(pd, nodes=9000, refine=True); ok("a node count that was asked for is meshed, not the drag's mesh", r["rc"] == 0 and r["level"]["nodes"] > 4500, r["level"] and r["level"]["nodes"])
    r = job(pd, params={"H": 17}); ok("an update that is not refined keeps the engine's own mesh", r["rc"] == 0 and r["level"]["nodes"] > 3500, r["level"] and r["level"]["nodes"])
# a U with two equal inner fillets, clamped at one end and pulled at the other: the same stress in both. After an edit the preview has other elements than for the same shape made fresh, and only the fillet where it had its peak got the fine ones
U = HEAD + '''w = P["H"]; b = Box(w, 40, 8, align=A) + Box(8, 40, 60, align=A) + Pos(w - 8, 0, 0) * Box(8, 40, 60, align=A)
part = fillet(b.edges().filter_by(Axis.Y).filter_by(lambda e: min(abs(e.center().X - 8), abs(e.center().X - w + 8)) + abs(e.center().Z - 8) < 1e-6), 6)
'''
def pull(w): top = {"plane": {"axis": "z", "at": 60}}; return {**SETUP, "mesh": {"size_mm": 4}, "regions": {"X0": {"and": [top, {"box": {"x": [-1, 9]}}]}, "END": {"and": [top, {"box": {"x": [w - 9, w + 1]}}]}}, "loads": [{"type": "force", "region": "END", "vector": [500, 0, 0]}]}
for w in (100, 120):
    pd = new(f"twin-{w}", U, pull(80)); job(pd, params={"H": 80}, refine=True); (pd / "setup.json").write_text(json.dumps(pull(w))); r = job(pd, params={"H": w}, refine=True); q = job(new(f"twin-fresh-{w}", U, pull(w)), params={"H": w}, refine=True)
    v = [((x["refined"] or {}).get("probes") or {}).get("vm") or 0 for x in (r, q)]; ok(f"two equal fillets, {w} mm wide: the value after an edit is that of the same shape made fresh, within 2 %", v[1] > 0 and abs(v[0] / v[1] - 1) < 0.02, (v, r["error"], q["error"]))
# an angle with a small inner rounding: the coarse preview spans it with two flat elements, which read as a sharp corner, so the rounding got no fine ones and the value was 13 % low. 324.5 MPa with 0.6 mm elements there, settled within 0.6 %
ANGLE = HEAD + '''b = Box(100, 50, 12, align=A) + Pos(0, 0, 12) * Box(8, 50, 68, align=A)
part = fillet(b.edges().filter_by(Axis.Y).filter_by(lambda e: abs(e.center().X - 8) + abs(e.center().Z - 12) < 1e-6), 3)
'''
pz = lambda z: {"plane": {"axis": "z", "at": z}}
r = job(new("angle", ANGLE, {**SETUP, "mesh": {"size_mm": 4}, "regions": {"X0": pz(0), "END": pz(80)}, "loads": [{"type": "force", "region": "END", "vector": [1800, 0, 0]}]}), params={"H": 80}, refine=True)
v = ((r["refined"] or {}).get("probes") or {}).get("vm") or 0; ok("a small rounding is no sharp corner: its stress is right within 3 %", abs(v / 324.5 - 1) < 0.03, (v, r["error"]))
# the console builds the shape (engine.py faces) in processes of its own, often while the live worker writes the same files
pd = new("together", ONE, SETUP); r = job(pd); bad = [] if r["rc"] == 0 else [r["error"]]; h, n = 12, 0
for _ in range(2):
    ps = [subprocess.Popen([sys.executable, str(HERE / "engine.py"), str(pd), "faces"], cwd=HERE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") for _ in range(4)]
    while any(p.poll() is None for p in ps):
        h = 12 + (h - 11.5) % 6; n += 1; r = release(pd, h)
        if r["rc"]: bad.append(r["error"])
    bad += [t[-500:] for p in ps if (t := p.communicate()[0]) is not None and p.returncode]
ok(f"the shape's files hold when the console and the live worker write them at once ({n} live answers)", not bad and n and shape(pd) > 0 and not list((pd / "cad").glob("*.new*")), bad)
# loaded ahead of its use only while memory is free, and ended for a check that needs the memory
def there(want, limit):
    end = time.monotonic() + limit
    while (live._W["p"] is not None and live._W["p"].poll() is None) != want and time.monotonic() < end: time.sleep(0.05)
    return (live._W["p"] is not None and live._W["p"].poll() is None) == want


live.stop(); live._W["early"] = True; roomy = oskit.roomy; oskit.roomy = lambda: False; live.wake(); time.sleep(1)
ok("a full computer loads nothing ahead", live._W["p"] is None); oskit.roomy = roomy
live.wake(); ok("with memory free the live worker is loaded ahead", there(True, 60)); live.wake(True); env = live.lent(); time.sleep(0.5); ok("opening a part keeps it", there(True, 0))
os.environ["RATCHET_LIVE"] = env["RATCHET_LIVE"]; t = time.monotonic(); oskit.free_up(); t = time.monotonic() - t; os.environ.pop("RATCHET_LIVE")
ok("a check that needs the memory ends it", there(False, 0.5) and t < 1.9, t); time.sleep(3.2)
r = job(PARTS / "block"); ok("and the next change starts it again", r["rc"] == 0 and "worker_start_s" in r, r.get("error"))
live.stop(); shutil.rmtree(TMP, ignore_errors=True)
print("\nall passed" if not FAIL else f"\n{len(FAIL)} FAILED: " + "; ".join(FAIL)); sys.exit(bool(FAIL))
