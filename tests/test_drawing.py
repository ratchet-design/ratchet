"""python tests/test_drawing.py: the overview drawing of a plate and of a shaft (drawing.py) says their sizes and holes, measures true in the DXF, and says that the STEP file is the master."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
APP = Path(__file__).resolve().parent.parent; os.chdir(APP); sys.path.insert(0, str(APP))
import oskit  # noqa: F401  the DLL folders, before OCP loads
import ezdxf
from build123d import Axis, Box, Cone, Cylinder, Pos, Rot, SlotOverall, export_step, extrude, fillet

FAIL = []
def ok(name, cond, got=""):
    print("PASS" if cond else "FAIL", name, "" if cond else f": {got}")
    if not cond: FAIL.append(name)


def draw(d, name, shape):
    pd = Path(d) / name; (pd / "cad").mkdir(parents=True); export_step(shape, str(pd / "cad" / "part.step"))
    (pd / "facts.json").write_text(json.dumps({"name": f"{name} $5 {{x}}", "step": f"{name}.step", "material": "6061-T6", "process": "3-axis milling", "mass": "215 g", **({"order": {"tolerance": "ISO 2768-m", "threads": {"4": "M5"}, "finish": "Ra 3.2"}} if name == "many" else {})}), encoding="utf-8")
    r = subprocess.run([sys.executable, "drawing.py", str(pd), str(pd / "facts.json")], capture_output=True, text=True, encoding="utf-8"); ok(f"{name}: written", r.returncode == 0, r.stdout[-300:] + r.stderr[-900:])
    m = ezdxf.readfile(pd / "export" / "part-drawing.dxf").modelspace(); pdf = (pd / "export" / "part-drawing.pdf").read_bytes(); ok(f"{name}: one page as PDF", pdf.startswith(b"%PDF") and pdf.count(b"/Type /Page ") == 1, pdf[:20])
    return [t.dxf.text for t in m.query("TEXT")], m


with tempfile.TemporaryDirectory() as d:
    plate = Box(120, 70, 10) - [Pos(x, y, 0) * Cylinder(4.25, 10) for x in (-50, 50) for y in (-25, 25)] - Cylinder(12, 10) - Pos(0, 0, 3.5) * Cylinder(17, 3) - Pos(30, 0, 2) * Cylinder(3, 6) - Pos(40, 20, 0) * Rot(0, 90, 0) * Cylinder(2.5, 40)
    T, m = draw(d, "plate", plate)
    ok("outer sizes", {"120", "70", "10"} <= set(T), T); ok("holes with their count and depth", {"4× Ø8.5 THRU", "Ø24 THRU", "Ø34 × 3 DEEP", "Ø6 × 6 DEEP", "Ø5 × 40 DEEP"} <= set(T), T)
    ok("title block and the master", {"plate $5 {x}", "6061-T6", "3-axis milling", "215 g", "mm", "1:1 on ANSI B", "OVERVIEW FOR THE ORDER. THE STEP FILE IS THE MASTER.", "General tolerance: none given, agree it with the shop."} <= set(T), T)
    ok("the views are there", {"FRONT", "TOP", "RIGHT", "ISOMETRIC, NOT TO SCALE"} <= set(T), T); ok("a hole is a circle at its true size", sum(abs(c.dxf.radius - 4.25) < 1e-3 for c in m.query("CIRCLE[layer=='SEEN']")) == 4, [c.dxf.radius for c in m.query("CIRCLE")])
    rows = lambda T, no: [T[i:i + 5] for i, t in enumerate(T) if t == no and len(T) > i + 4][0]  # a line of the hole table
    ok("where the holes are, from the lower left corner", (rows(T, "A1"), rows(T, "A2"), rows(T, "A3"), rows(T, "A7"), rows(T, "C1")) == (["A1", "34", "3", "60", "35"], ["A2", "24", "THRU", "60", "35"], ["A3", "8.5", "THRU", "10", "10"], ["A7", "6", "6", "90", "35"], ["C1", "5", "40", "5", "55"]) and "FRONT: from the lower left corner" in T, T)
    ok("what has no sizes is said", any(t.startswith("No sizes here for: pockets, steps") for t in T), T)
    T, m = draw(d, "flange", Cylinder(40, 12) - [Rot(0, 0, a) * Pos(30, 0, 0) * Cylinder(3, 12) for a in (0, 90, 180, 270)] - Pos(0, 0, -4) * Cylinder(5, 4) - Pos(12, 0, 0) * Rot(0, 30, 0) * Cylinder(1, 60))
    ok("a round part: from the centre, a hole of the far side says so", "FRONT: from the centre" in T and rows(T, "A1") == ["A1", "10", "4, FAR SIDE", "0", "0"] and [rows(T, f"A{i}")[3:] for i in range(2, 6)] == [["-30", "0"], ["0", "-30"], ["0", "30"], ["30", "0"]], T); ok("a hole at an angle is named as not written", any("Ø2 at an angle" in t for t in T), T)
    T, m = draw(d, "many", Box(200, 100, 5) - [Pos(-95 + 10 * i, -40 + 20 * j, 0) * Cylinder(2, 5) for i in range(20) for j in range(5)])
    ok("a full table says how many are left out", (n := sum(t == "THRU" for t in T)) > 30 and f"{100 - n} more holes in the front view are not in the table: see the STEP file." in T, T)
    ok("tolerance, finish and thread are on the sheet", {"General tolerance: ISO 2768-m", "Surface finish: Ra 3.2", "Threads and fits: Ø4 M5", "100× Ø4 THRU, M5"} <= set(T), T)
    T, m = draw(d, "long shaft", Cylinder(30, 900) + Pos(0, 0, 300) * Cylinder(50, 80))
    ok("a shaft: its length, its largest diameter once", "900" in T and T.count("Ø100") == 1 and "100" not in T, T); ok("a scale to fit, and the DXF still true", any(t.startswith("1:") and t != "1:1 on ANSI B" for t in T) and any(abs(abs(l.dxf.start.x - l.dxf.end.x) - 710) < 0.01 or abs(abs(l.dxf.start.x - l.dxf.end.x) - 110) < 0.01 for l in m.query("LINE[layer=='SEEN']")), T)
    b = Box(120, 80, 10); b = fillet(b.edges().filter_by(Axis.Z), 12) - Pos(0, -20, 0) * extrude(SlotOverall(40, 8), 5, both=True) - Pos(0, 20, 5) * extrude(SlotOverall(30, 6), 4, both=True); T, m = draw(d, "slots", b)
    ok("slots and corner radii have their sizes", {"4× R12", "SLOT 8 × 40 THRU", "SLOT 6 × 30 × 4 DEEP"} <= set(T), T)
    b = Box(100, 60, 8) - [Pos(x, 20, 0) * Cylinder(2.5, 8) + Pos(x, 20, 2.75) * Cone(2.5, 5, 2.5) for x in (-40, 40)] - Pos(0, 15, 0) * Cylinder(3, 8) - Pos(0, 15, -3) * Cone(5, 3, 2) - Pos(20, 0, 2) * Cylinder(4, 4) - Pos(20, 0, -1) * Cone(2, 4, 2) - Pos(20, 0, -3) * Cylinder(2, 2); T, m = draw(d, "countersinks", b)
    ok("countersinks have their sizes, a step between two bores is none", sorted(t for t in T if "CSK" in t) == ["2× CSK Ø10 × 90°", "CSK Ø10 × 90°, FAR SIDE"], T)
print(f"FAILED: {FAIL}" if FAIL else "all passed"); sys.exit(bool(FAIL))
