"""The CAD kernel without the packages it seldom uses (cadload.py): they are not loaded with it, and everything that needs one of them works at its first use and at every later one.
All of it three times: as it is; with a garbage collector that finds no stand-in; with a build123d that cannot be imported with stand-ins. Then two part scripts in the engine's CAD child."""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import testkit  # noqa: F401
import cadload

HOW = sys.argv[1] if len(sys.argv) > 1 else "as it is"
if HOW == "blind":
    class gc_: get_referrers = staticmethod(lambda *a: [])
    cadload.gc = gc_
if HOW == "plain":
    init, seen = cadload.NotLoaded.__init__, []
    def fails(self, *a):
        init(self, *a); seen.append(1)
        if len(seen) == 20: raise TypeError("another build123d")
    cadload.NotLoaded.__init__ = fails
b = cadload.kernel(); bad = []
def check(what, ok): ok or bad.append(what)
def left(): return sorted({m.split(".")[0] for m in sys.modules} & set(cadload.LATER))
if HOW == "plain": check("the plain import: nothing is a stand-in", len(seen) == 20 and not cadload._OUT and "scipy" in left() and type(b.exporters.dxf_units.MM) is int)
else: check(f"loaded with the kernel: {left()}", not left())
check("a stand-in stays among the loaded modules", not any(type(m) is cadload.NotLoadedModule for m in sys.modules.values()))
d = tempfile.mkdtemp(); box = b.Box(10, 20, 5) - b.Pos(2, 2, 0) * b.Cylinder(2, 5)
b.export_step(box, f"{d}/a.step"); check("volume of the STEP", abs(b.import_step(f"{d}/a.step").volume - box.volume) < 1e-6); b.export_stl(box, f"{d}/a.stl")
check(f"loaded for a plain part: {left()}", HOW == "plain" or not left())
for n in (1, 2):  # the second time the real things stand where the stand-ins were
    x = b.ExportDXF(unit=b.Unit.MM); x.add_layer("cut", color="red"); x.add_shape(b.section(box, section_by=b.Plane.XY), layer="cut"); x.write(f"{d}/{n}.dxf")
    check(f"DXF units {n}", x._document.units == 4 and type(x._document.units) is int)
    s = b.import_dxf(f"{d}/{n}.dxf"); check(f"DXF back {n}: {s}", len(s.edges() if hasattr(s, "edges") else [e for w in s for e in w.edges()]) == 5)
try: open(f"{d}/no.dxf", "w").write("no drawing"); b.import_dxf(f"{d}/no.dxf"); check("a broken DXF is taken", False)
except Exception as e: check(f"a broken DXF: {type(e).__name__} {e}", "BaseException" not in str(e))
for n in (1, 2):
    v = b.ExportSVG(); v.add_layer("a", fill_color="red"); v.add_shape(b.Circle(3), layer="a"); v.write(f"{d}/{n}.svg"); check(f"SVG {n}", len(b.import_svg(f"{d}/{n}.svg")) > 0)
P = [(0, 0, 0), (9, 0, 0), (0, 9, 0), (0, 0, 9), (1, 1, 1)]
check("convex hull", abs(b.ConvexPolyhedron(P).volume - 121.5) < 1e-6)
check("hull of edges", b.make_hull(b.Pos(0, 0) * b.Circle(1).edges() + b.Pos(5, 0) * b.Circle(2).edges()).area > 12)
check("full round", b.full_round(b.Rectangle(10, 4).edges().sort_by(b.Axis.X)[-1]).area < 40)
check("text of a part", "Box" in repr(b.Box(1, 1, 1)) or "Part" in repr(b.Box(1, 1, 1)))
def gordon(b): return b.Face.make_gordon_surface([b.Spline((0, y, 0), (5, y, 2), (10, y, 0)) for y in (0, 10)], [b.Line((x, 0, 0), (x, 10, 0)) for x in (0, 10)])
check("Gordon surface", 100 < gordon(b).area < 125)
import scipy.optimize, ezdxf
check("a script's own import is the real one", scipy.optimize.brentq(lambda t: t - 2, 0, 5) == 2 and hasattr(ezdxf, "__version__"))
kept = [(m, k) for m, M in list(sys.modules.items()) if m.startswith("build123d") for k, v in vars(M).items() if type(v) in (cadload.NotLoaded, cadload.NotLoadedModule) and v.__dict__.get("_module", M.__name__).split(".")[0] in ("scipy", "ezdxf")]
check(f"stand-ins left after their package was loaded: {kept[:5]}", not kept)
if HOW == "as it is":
    for how in ("blind", "plain"):
        r = subprocess.run([sys.executable, os.path.abspath(__file__), how], capture_output=True, text=True); check(f"{how}: {(r.stdout + r.stderr)[-1500:]}", r.returncode == 0)
    app = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); text = open(f"{app}/engine.py", encoding="utf-8").read(); i = text.index('CAD_CHILD = """') + 15; child = text[i:text.index('"""', i)]
    ALL = """import scipy, scipy.spatial
from build123d import *
import scipy, scipy.optimize
assert scipy.optimize.brentq(lambda t: t - 2, 0, 5) == 2 and scipy.__version__
hull = make_hull(Pos(0, 0) * Circle(1).edges() + Pos(5, 0) * Circle(2).edges())
x = ExportDXF(unit=Unit.MM); x.add_shape(Rectangle(3, 4)); x.write("a.dxf"); assert len(import_dxf("a.dxf").edges()) == 4
v = ExportSVG(); v.add_shape(Circle(3)); v.write("a.svg"); assert len(import_svg("a.svg")) > 0
g = Face.make_gordon_surface([Spline((0, y, 0), (5, y, 2), (10, y, 0)) for y in (0, 10)], [Line((x, 0, 0), (x, 10, 0)) for x in (0, 10)]); assert 100 < g.area < 125
assert ConvexPolyhedron([(0, 0, 0), (9, 0, 0), (0, 9, 0), (0, 0, 9), (1, 1, 1)]).volume > 121
part = extrude(hull, 2)
"""
    ODD = """import build123d as b
part = b.Box(float(b.exporters.dxf_units.MM), 5, 5)
"""  # float() of a stand-in: the second run, with everything loaded, makes it
    for name, script, volume in (("all", ALL, None), ("odd", ODD, 100)):
        f = f"{d}/{name}"; os.makedirs(f); open(f"{f}/part.py", "w").write(script)
        r = subprocess.run([sys.executable, "-c", child, f"{f}/part.py", f"{f}/part.step", f"{f}/props.json", app], cwd=f, capture_output=True, text=True)
        ok = r.returncode == 0 and os.path.exists(f"{f}/props.json"); check(f"CAD child, {name}: {r.stderr[-1500:]}", ok)
        if ok: V = json.load(open(f"{f}/props.json"))["volume_mm3"]; check(f"CAD child, {name}: volume {V}", V > 20 if volume is None else abs(V - volume) < 1e-6)
print("\n".join(bad) or "ok"); sys.exit(1 if bad else 0)
