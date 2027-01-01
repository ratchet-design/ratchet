"""sheet.py: which solids are one thin sheet of one thickness, how thick, and which faces are its two sides. Real shapes, drawn as the app draws them (viz.tessellate_step).
Usage (from the repository folder): pixi run python tests/test_sheet.py   Exit 1 on any failure."""
import os, sys, tempfile, time
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, APP)
import build123d as b, sheet, viz
from build123d import Axis, Box, Cylinder, Plane, Pos, Rot

bad = []
def ok(name, cond, detail=""): print("PASS" if cond else "FAIL", name, detail, flush=True); bad.extend([] if cond else [name])

def bent(t, sharp=False, z=False):  # an L (or a Z) of sheet t, legs 50, 30 wide
    with b.BuildLine() as l:
        if sharp: b.Polyline((0, 0), (50, 0), (50, 50))
        else:
            b.Line((0, 0), (44, 0)); b.RadiusArc((44, 0), (50, 6), 6); b.Line((50, 6), (50, 44))
            if z: b.RadiusArc((50, 44), (56, 50), -6); b.Line((56, 50), (100, 50))
    with b.BuildSketch(Plane.XZ) as s: b.trace(l.line, line_width=t)
    return b.extrude(s.sketch, amount=-30)

holes = lambda p: p - Pos(20, 20, 0) * Cylinder(5, 50) - Pos(80, 70, 0) * Cylinder(8, 50)
plate = Pos(50, 50, 1) * Box(100, 100, 2)
cone = b.Solid.make_cone(40, 20, 60) - b.Solid.make_cone(38, 18, 60)   # its wall across: 2 cos(atan(20/60))
SHEETS = {  # name: (shape, thickness, faces of each side, names)
    "plate": (plate, 2, (1, 1), ["The +Z side", "The −Z side"]), "plate with holes": (holes(plate), 2, (1, 1), None), "disc": (Cylinder(50, 1), 1, (1, 1), None),
    "bent": (bent(2), 2, (3, 3), ["Outside", "Inside"]), "bent, sharp corner": (bent(1, True), 1, (2, 2), None), "bent both ways": (bent(2, z=True), 2, (5, 5), None),
    "tube": (Cylinder(30, 80) - Cylinder(28.5, 80), 1.5, (1, 1), ["Outside", "Inside"]), "square tube": (Box(60, 40, 200) - Box(56, 36, 200), 2, (4, 4), None), "tilted plate": (Rot(20, 35, 10) * plate, 2, (1, 1), None),
    "rounded rim": (b.fillet(plate.edges().filter_by(Axis.Z), 10), 2, (1, 1), None), "cone": (cone, 1.897, (1, 1), ["Outside", "Inside"]), "dome": (b.Sphere(50) - b.Sphere(48) - Pos(0, 0, -50) * Box(200, 200, 100), 2, (1, 1), None)}
NOT = {  # name: (shape, what the sentence has to say)
    "block": (Box(100, 20, 10), "block"), "cube": (Box(20, 20, 20), ""), "shaft": (Cylinder(10, 100), ""), "plate with a boss": (plate + Pos(50, 50, 6) * Cylinder(10, 10), "one thickness"),
    "plate with a rib": (plate + Pos(50, 50, 10) * Box(100, 2, 20), ""), "plate with a pocket": (plate - Pos(50, 50, 2) * Box(40, 40, 2), "1 mm"), "wedge": (b.extrude(b.make_face(b.Polyline((0, 0), (100, 0), (100, 8), (0, 2), (0, 0))), 50), ""),
    "two plates of 2 and 4": (plate + Pos(150, 50, 2) * Box(100, 100, 4), "")}

def look(name, shape):
    with tempfile.TemporaryDirectory(prefix="sheet-") as d:
        p = os.path.join(d, "part.step"); b.export_step(shape if isinstance(shape, b.Solid) else shape.solid(), p); V, tr, fd = viz.tessellate_step(p); t = time.perf_counter(); r = sheet.measure({"vertices": V.round(4).ravel().tolist(), "triangles": tr.ravel().tolist(), "face_ids": fd.tolist()})
    return r, f"{len(tr)} triangles, {time.perf_counter() - t:.2f} s: {r}"

for name, (shape, t, n, words) in SHEETS.items():
    r, say = look(name, shape); S = r.get("sides") or [{"faces": [], "name": ""}] * 2
    ok(name, abs(r.get("thickness_mm", 0) - t) <= 0.01 * t and tuple(len(s["faces"]) for s in S) == n and (not words or [s["name"] for s in S] == words), say)
for name, (shape, word) in NOT.items():
    r, say = look(name, shape); ok(name, "why" in r and word in r["why"], say)
print("all passed" if not bad else f"{len(bad)} failed: {', '.join(bad)}"); sys.exit(bool(bad))
