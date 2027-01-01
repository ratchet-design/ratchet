"""python tests/test_shop_papers.py: what a shop gets (order.zip, ORDER.txt, the zip of the part) is of the shape the part has now, with exact sizes, every body's own material, and no process or tolerance nobody chose. No solve."""
import io, json, os, sys, tempfile, time, zipfile
from pathlib import Path
T = Path(tempfile.mkdtemp()); os.environ["PARTS_DIR"] = str(T / "parts"); APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import oskit  # noqa: F401  the DLL folders, before OCP loads
import server as con, picwait, referrals
con.log = lambda *a: None; picwait.wait = lambda pd: None
fails = []
def ok(name, cond, got=""):
    print("PASS" if cond else "FAIL", name, "" if cond else f": {str(got)[:500]}"); cond or fails.append(name)

pd = T / "parts" / "plate"; (pd / "cad").mkdir(parents=True)
part = lambda body: (pd / "cad" / "part.py").write_text(f"from build123d import *\npart = {body}\n", encoding="utf-8")
def length(data):  # of the STEP file in a zip, along X
    from build123d import import_step
    z = zipfile.ZipFile(io.BytesIO(data)); n = next(n for n in z.namelist() if n.endswith("plate.step")); f = T / "got.step"; f.write_bytes(z.read(n)); return round(import_step(str(f)).bounding_box().size.X, 3)
text = lambda data: zipfile.ZipFile(io.BytesIO(data)).read("ORDER.txt").decode()

(pd / "brief.json").write_text(json.dumps({"title": "Plate", "material": "4130"}), encoding="utf-8")
part("Box(40, 20, 3.175)"); code, z = con.order_zip(pd, 5); ok("a part never built is built for the order", code == 200, z); t = text(z)
ok("sizes keep their digits", "Size: 40 × 20 × 3.175 mm" in t, t); ok("no process nobody chose", "Process: not chosen" in t and con.draw_facts(pd)["process"].startswith("not chosen"), t)
ok("no tolerance nobody chose", "General tolerance: none given" in t and "ISO" not in t, t); ok("the pieces", "Quantity: 5" in t, t)

time.sleep(0.1); part("Box(60, 20, 3.175)"); late = time.time() + 5; os.utime(pd / "cad" / "part.py", (late, late))  # a changed size, not built yet; past the 2 s a zip's times may be off
ok("the file of the shape before is not offered", con.referrals.options(pd)["files"] == [], con.referrals.options(pd)["files"]); ok("and its size is not said", "Size:" not in con.order_text(pd)["text"], con.order_text(pd))
live, con.job_live = con.job_live, lambda pd: "running"; code, r = con.order_zip(pd, 1); con.job_live = live; ok("while it is built elsewhere the order waits", code == 409 and "still being built" in r["error"], r)
os.utime(pd / "cad" / "part.py"); code, z = con.order_zip(pd, 1); ok("the order is made of the shape now", code == 200 and length(z) == 60 and "Size: 60 × 20" in text(z), z if code != 200 else (length(z), text(z)))
part("Box(70, 20, 3.175)"); ok("the zip of the part too", (n := length(con.deliverable(pd))) == 70, n)
part("Box(70, 20, 3.175)"); code, z = con.order_zip(pd, 1); ok("a source written again unchanged does not block it", code == 200 and not referrals.step_old(pd), z)

part("Compound([Box(40, 20, 5), Pos(40, 0, 0) * Box(40, 20, 5), Pos(80, 0, 0) * Box(40, 20, 5)])")
(pd / "setup.json").write_text(json.dumps({"material": {"name": "A36"}, "part_solid": 1, "mating_parts": [{"name": "ALU", "solid": 2, "material": {"name": "6061-T6"}}]}), encoding="utf-8")
code, z = con.order_zip(pd, 2); t = text(z) if code == 200 else z; ok("every body with its own material", "Material: body 1 A36, body 2 6061-T6, body 3 not given" in t, t); ok("and how many bodies a piece has", "Quantity: 2, each of 3 bodies" in t, t)
ok("a metal without a grade says so", con.graded("steel") == "steel (grade not given)" and con.graded("A36") == "A36" and con.graded("Ti-6Al-4V") == "Ti-6Al-4V" and con.graded("PETG-print") == "PETG-print")
ok("three bodies, one without a material: the mass is not known", con.draw_facts(pd)["mass"] == "not known", con.draw_facts(pd))
(pd / "setup.json").write_text(json.dumps({"material": {"name": "A36"}, "part_solid": 1, "mating_parts": [{"name": n, "solid": i, "material": {"name": "6061-T6"}} for i, n in ((2, "B"), (3, "C"))]}), encoding="utf-8")
import assembly; assembly.survey(str(pd), con.rj(pd / "setup.json")); want = 4000 * (7.85e-9 + 2 * 2.7e-9) * 1e6; ok("several bodies: the mass is their sum", con.draw_facts(pd)["mass"] == f"{want:.3g} g", (con.draw_facts(pd), want))
own = {"material": {"name": "A36"}, "part_solid": 1, "mating_parts": [{"name": "BLOCK", "step": "inputs/x.step", "solid": 1, "material": "6061-T6"}]}
(pd / "setup.json").write_text(json.dumps(own), encoding="utf-8"); m = con.draw_facts(pd)["material"]; ok("a body of another file is no body of this one", m == "body 1 A36, body 2 not given, body 3 not given", m)
(pd / "setup.json").unlink()

part("Box(200, 100, 2)"); con.fresh_shape(pd); (pd / "setup.json").write_text(json.dumps({"material": {"name": "A36"}, "shell": {"faces": [6], "thickness_mm": 2}}), encoding="utf-8"); ok("a thin sheet has its mass", con.draw_facts(pd)["mass"] == "314 g", con.draw_facts(pd)); (pd / "setup.json").unlink()
part("Box(40, 40, 10) - [Pos(x, 0, 0) * Cylinder(2.5, 10) for x in (-10, 10)] - Pos(0, 12, 0) * Cylinder(4, 10)"); con.fresh_shape(pd); ok("the round sizes of the part", con.rounds(pd) == [{"d": "5", "n": 2}, {"d": "8", "n": 1}], con.rounds(pd))
ok("nothing given: the drawing's facts stay as they were", "order" not in con.draw_facts(pd)); code, r = con.save_brief("plate", {"order": {"tolerance": "ISO 2768-m", "finish": " Ra  3.2 ", "threads": {"5": "M6", "x": "M3"}, "qty": 25}}); ok("what the shop is told is kept", code == 200 and con.rj(pd / "brief.json")["order"] == {"tolerance": "ISO 2768-m", "finish": "Ra 3.2", "threads": {"5": "M6"}, "qty": 25}, (r, con.rj(pd / "brief.json")))
t = con.order_text(pd)["text"]; ok("and stands in the order", all(x in t for x in ("General tolerance: ISO 2768-m", "Surface finish: Ra 3.2", "Threads and fits: Ø5 (2×) M6", "Mass: ")) and "none given" not in t, t)
con.save_brief("plate", {"order": {"tolerance": "", "threads": {}}}); t = con.order_text(pd)["text"]; ok("taken back one by one", "General tolerance: none given" in t and "Threads, fits: none given" in t and "Ra 3.2" in t, t); ok("too long is refused", con.save_brief("plate", {"order": {"finish": "x" * 61}})[0] == 422); con.save_brief("plate", {"order": {"finish": "", "qty": 1}}); ok("empty again", "order" not in con.rj(pd / "brief.json"), con.rj(pd / "brief.json"))

# the engine and the drawing as they are, with something happening to the first build of the shape
real = con.subprocess.run
con.step_run = lambda part, a: con.subprocess.run(a, cwd=con.APP_DIR, capture_output=True, text=True, timeout=300)  # the builds go through the run that is changed here (stopping one: test_wait_stop.py)
def upset(how):
    left = [1]
    def run(a, *k, **kw):
        if a[-1] != "faces" or not left: return real(a, *k, **kw)
        left.clear(); return how(a, *k, **kw)
    con.subprocess.run = run
def during(body):  # changed after the engine read the source and before it wrote the shape
    def how(a, *k, **kw): t0 = time.time(); r = real(a, *k, **kw); part(body); os.utime(pd / "cad" / "part.py", (t0 + .01, t0 + .01)); return r
    return how
def late(a, *k, **kw): raise con.subprocess.TimeoutExpired(a, 300)
def bad(a, *k, **kw): return con.subprocess.CompletedProcess(a, 2, "", "")
wide = lambda: json.loads((pd / "cad" / "props.json").read_text(encoding="utf-8"))["bbox"]
def size(): lo, hi = wide(); return round(hi[0] - lo[0], 3)

part("Box(60, 20, 10)"); upset(during("Box(80, 20, 10)")); code, z = con.order_zip(pd, 1); ok("changed while it is built: no order of the old shape", code == 409 or length(z) == 80, code == 200 and length(z)); code, z = con.order_zip(pd, 1); ok("the next order is of the new one", code == 200 and length(z) == 80 and "Size: 80 ×" in text(z), z if code != 200 else text(z))
part("Box(61, 20, 10)"); upset(during("Box(81, 20, 10)")); code, r = con.write_drawing(pd); ok("nor a drawing of it", code == 409 and con.drawings(pd) == [], (code, r, size())); code, r = con.write_drawing(pd); ok("the next drawing is of the new one", code == 200 and len(r["files"]) == 2 and size() == 81, (code, r, size()))
part("Box(90, 20, 10)"); upset(late); code, r = con.write_drawing(pd); ok("a build that took too long makes no drawing", code == 409 and "stopped" in r["error"], (code, r))
upset(bad); code, r = con.order_zip(pd, 1); ok("a build that failed is not still being built", code == 409 and "could not be built" in r["error"], (code, r))
old = pd / "dfm.json"; old.unlink(missing_ok=True); upset(bad); con.look_dfm(pd); run = con.dfm_run(pd) or {}; ok("nor is the old shape looked at", not old.exists() and run.get("state") == "failed" and "could not be built" in run["msg"], run)
os.utime(pd / "cad" / "part.step", (time.time() - 60,) * 2); upset(bad); z = zipfile.ZipFile(io.BytesIO(con.deliverable(pd))); s = z.read("plate/START_HERE.txt").decode(); ok("the zip of the part says that its STEP file is missing", "no STEP file of the present shape" in s and not any(n.endswith("export/plate.step") for n in z.namelist()), s)
live, con.job_live = con.job_live, lambda p: "running"; con.look_dfm(pd, mine=True); con.job_live = live; ok("the part's own check builds it and looks", old.is_file() and size() == 90, con.dfm_run(pd)); con.subprocess.run = real

two = T / "parts" / "given"; (two / "cad").mkdir(parents=True); (two / "inputs").mkdir(); up = two / "inputs" / "part.step"; up.write_bytes((pd / "cad" / "part.step").read_bytes())  # the same file opened twice
(two / "cad" / "part.py").write_text("from pathlib import Path\nfrom build123d import import_step\npart = import_step(str(Path(__file__).parent.parent / 'inputs' / 'part.step'))\n", encoding="utf-8")
def build(): con.export_step("given"); con.STEP_JOBS["given"].join(100); return con.rj(two / ".console" / "step-export.json")
build(); past = time.time() - 30; [os.utime(f, (past, past)) for f in (two / "cad").iterdir() if f.is_file()]; os.utime(up); r = build()
ok("the same file opened again is there to order", r["state"] == "done" and referrals.files_for(two, "cnc_3axis") == ["cad/part.step"], (r, referrals.files_for(two, "cnc_3axis")))
print(f"FAILED: {fails}" if fails else "all passed"); sys.exit(bool(fails))
