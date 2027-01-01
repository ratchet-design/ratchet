"""The generated parts of the test set (build123d, our own shapes): PARTS[name]() -> a solid or a list of solids."""
import math

from build123d import (Align, Axis, Box, Circle, Compound, Cone, Cylinder, Face, Line, Plane, Polyline, Pos, Rectangle, RectangleRounded, Rot, Sphere, Shell, Solid, Spline, Torus, Vector,
                       chamfer, extrude, fillet, loft, make_face, revolve, sweep)

PARTS = {}


def part(f):
    PARTS[f.__name__] = f
    return f


def _polar(shape, n, a0=0.0):
    return [Rot(0, 0, a0 + 360 * i / n) * shape for i in range(n)]


def _bent_sheet(pts, width, t, r):
    """Sheet along the XZ polyline pts (inner side) with bend radius r, thickness t, width along Y."""
    from build123d import FilletPolyline
    path = FilletPolyline(*[(x, 0, z) for x, z in pts], radius=r + t / 2)
    prof = Plane(origin=path @ 0, x_dir=(0, 1, 0), z_dir=path % 0) * Rectangle(width, t)
    return sweep(prof, path=path)


# --- sheet metal and thin walls
@part
def sheet_l_bracket():
    s = _bent_sheet([(0, 40), (0, 0), (60, 0)], 30, 1.5, 2)
    for p in ((20, -8), (45, -8), (20, 8), (45, 8)):
        s -= Pos(p[0], p[1], 0) * Cylinder(2.5, 10)
    return s - Pos(0, 0, 25) * Rot(0, 90, 0) * Cylinder(6, 10)


@part
def sheet_u_channel_slots():
    s = _bent_sheet([(-25, 30), (-25, 0), (25, 0), (25, 30)], 120, 1.2, 1.5)
    for y in range(-45, 46, 18):
        s -= Pos(0, y, 0) * extrude(RectangleRounded(30, 6, 2.9), 5, both=True)
    return s


@part
def sheet_z_bracket():
    s = _bent_sheet([(-30, 0), (0, 0), (0, 25), (30, 25)], 40, 2.0, 3)
    for x, z in ((-18, 0), (18, 25)):
        for y in (-12, 12):
            s -= Pos(x, y, z) * Cylinder(3, 12)
    return s


@part
def thin_enclosure():
    body = extrude(RectangleRounded(100, 70, 8), 30)
    s = body - Pos(0, 0, 1.5) * extrude(RectangleRounded(97, 67, 6.5), 30)
    for x in (-40, 40):
        for y in (-25, 25):
            boss = Pos(x, y, 1.5) * Cylinder(4, 20, align=(Align.CENTER, Align.CENTER, Align.MIN))
            s += boss
            s -= Pos(x, y, 6) * Cylinder(1.6, 20, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for x in range(-24, 25, 8):
        s -= Pos(x, 35, 18) * Box(3, 8, 14)
    return s


@part
def thin_perforated_panel():
    s = Box(150, 90, 0.8)
    holes = [Pos(-63 + 9 * i + (4.5 if j % 2 else 0), -33 + 8.2 * j, 0) * Cylinder(2.6, 2) for i in range(14) for j in range(9)]
    return s - Compound(holes)


@part
def thin_louvre_panel():
    s = Box(120, 80, 1.0)
    for y in range(-28, 29, 14):
        s -= Pos(0, y, 0) * Box(70, 6, 4)
        s += Pos(0, y - 3, 2.0) * Rot(30, 0, 0) * Box(70, 1.0, 5.5)
    return s + Pos(0, 39.5, 4) * Box(120, 1.0, 8) + Pos(0, -39.5, 4) * Box(120, 1.0, 8)


@part
def thin_duct_transition():
    a = loft([Pos(0, 0, 0) * RectangleRounded(80, 50, 6).face(), Pos(10, 0, 70) * Circle(20).face()])
    b = loft([Pos(0, 0, 0) * RectangleRounded(77, 47, 4.5).face(), Pos(10, 0, 70) * Circle(18.5).face()])
    return a - b


# --- turned
@part
def turned_stepped_shaft():
    pts = [(0, 0), (8, 0), (8, 18), (7, 18), (7, 20), (12, 20), (12, 55), (10.5, 55), (10.5, 57.2), (15, 57.2), (15, 70),
           (9, 70), (9, 100), (6, 100), (6, 118), (0, 118)]
    face = make_face(Polyline(*[(x, 0, z) for x, z in pts], close=True))
    s = revolve(face, axis=Axis.Z)
    s = chamfer(s.edges().filter_by_position(Axis.Z, -0.1, 0.1), 0.8)
    return s - Pos(0, 12, 38) * Box(6, 4, 24)


@part
def turned_flange():
    s = Cylinder(50, 12) + Pos(0, 0, 14) * Cylinder(25, 20) - Cylinder(14, 80)
    for c in _polar(Pos(37, 0, 0) * Cylinder(5, 40), 8):
        s -= c
    e = [e for e in s.edges() if abs(e.center().Z - 6) < 0.1 and abs(getattr(e, "radius", 0) - 25) < 0.1]
    return fillet(e, 3)


@part
def turned_laval_nozzle():
    inner = Spline((18, 0, 0), (7, 0, 30), (16, 0, 80), tangents=((0, 0, 1), (0.25, 0, 1)))
    outer = [(16, 0, 80), (20, 0, 80), (20, 0, 72), (14, 0, 60), (14, 0, 20), (24, 0, 6), (24, 0, 0), (18, 0, 0)]
    face = make_face([inner, Polyline(*outer)])
    return revolve(face, axis=Axis.Z)


@part
def turned_piston():
    s = Cylinder(40, 70) - Pos(0, 0, -8) * Cylinder(34, 66)
    for z in (27, 20, 13):
        s -= Pos(0, 0, z) * (Cylinder(41, 2.5) - Cylinder(37, 2.5))
    s -= Pos(0, 0, -10) * Rot(90, 0, 0) * Cylinder(11, 100)
    for y in (-28, 28):
        s += (Pos(0, y, -10) * Rot(90, 0, 0) * (Cylinder(16, 16) - Cylinder(11, 16))) & Cylinder(34.5, 70)
    return s


# --- freeform
def _airfoil(chord, thick, camber, z, twist, n=14):
    """Closed airfoil face at radius z of a blade along +Z (chord in X, thickness in Y), twisted about Z."""
    xs = [0.5 * (1 - math.cos(math.pi * i / n)) for i in range(n + 1)]
    def yt(x):
        return 5 * thick * (0.2969 * math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1015 * x ** 4)
    yc = lambda x: 4 * camber * x * (1 - x)
    a = math.radians(twist)
    def pt(x, y):
        X, Y = (x - 0.45) * chord, y * chord
        return Vector(X * math.cos(a) - Y * math.sin(a), X * math.sin(a) + Y * math.cos(a), z)
    up = Spline(*[pt(x, yc(x) + yt(x)) for x in xs])
    lo = Spline(*[pt(x, yc(x) - yt(x)) for x in reversed(xs)])
    edges = [up, lo]
    if (up @ 1 - lo @ 0).length > 1e-9:
        edges.append(Line(up @ 1, lo @ 0))
    return make_face(edges)


@part
def blade_turbine():
    secs = [_airfoil(30, 0.16, 0.08, z, tw) for z, tw in ((0, 35), (30, 25), (60, 12), (85, 4))]
    blade = loft(secs)
    root = Pos(0, 0, -5) * Box(40, 26, 10.2)
    neck = Pos(0, 0, -15) * Box(30, 14, 10.2)
    foot = Pos(0, 0, -23) * Box(36, 20, 6.2)
    s = blade + root + neck + foot
    return s - Pos(0, 0, -23) * Rot(0, 90, 0) * Cylinder(1.5, 50)


@part
def blade_impeller():
    hub = Cylinder(14, 16, align=(Align.CENTER, Align.CENTER, Align.MIN)) - Cylinder(4, 50)
    back = Pos(0, 0, -2) * Cylinder(40, 2.5, align=(Align.CENTER, Align.CENTER, Align.MIN)) - Cylinder(4, 50)
    secs = [_airfoil(16, 0.1, 0.12, r, tw) for r, tw in ((12, 20), (26, 35), (39, 55))]
    blade = loft(secs)
    blade = Pos(0, 0, 8) * Rot(0, 90, 0) * blade
    s = hub + back
    for b in _polar(blade, 7):
        s += b
    return s


@part
def blade_propeller():
    secs = [_airfoil(c, 0.11, 0.05, r, tw) for r, c, tw in ((7, 14, 50), (30, 26, 30), (60, 22, 18), (90, 9, 10))]
    blade = Rot(0, 90, 0) * loft(secs)
    s = Cylinder(10, 18) - Cylinder(3, 30)
    for b in _polar(blade, 3):
        s += b
    return s


@part
def free_ergo_grip():
    secs = []
    for z, a, b, dx in ((0, 17, 14, 0), (25, 13, 11, 2), (55, 18, 13, 0), (85, 14, 12, -3), (110, 19, 16, -1)):
        secs.append(make_face(Spline(*[(dx + a * math.cos(t), b * math.sin(t) * (1 + 0.12 * math.cos(2 * t)), z)
                                       for t in [2 * math.pi * i / 10 for i in range(10)]], periodic=True)))
    return loft(secs) - Pos(0, 0, -5) * Cylinder(5, 80, align=(Align.CENTER, Align.CENTER, Align.MIN))


@part
def free_spline_pipe():
    path = Spline((0, 0, 0), (40, 10, 15), (60, 45, 5), (30, 70, 30), (0, 60, 60))
    ring = Plane(origin=path @ 0, z_dir=path % 0) * (Circle(8) - Circle(6.5))
    return sweep(ring, path=path, is_frenet=True)


@part
def free_twisted_lever():
    secs = [Pos(x, 0, z) * Rot(0, 0, tw) * RectangleRounded(w, h, min(w, h) * 0.3).face()
            for x, z, w, h, tw in ((0, 0, 30, 20, 0), (5, 35, 16, 9, 30), (18, 70, 12, 8, 60), (22, 100, 22, 14, 90))]
    return loft(secs) - Pos(0, 0, 8) * Rot(90, 0, 0) * Cylinder(5, 60)


# --- many small fillets and tiny edges
@part
def fillet_pocket_grid():
    s = Box(80, 60, 10)
    for i in range(4):
        for j in range(3):
            s -= Pos(-28.5 + 19 * i, -18 + 18 * j, 3) * Box(15, 14, 8)
    s = fillet(s.edges().filter_by(Axis.Z), 1.5)
    return fillet(s.faces().sort_by(Axis.Z)[-1].edges(), 0.4)


@part
def fillet_keypad():
    s = Box(70, 50, 4)
    for i in range(5):
        for j in range(3):
            s += Pos(-26 + 13 * i, -15 + 15 * j, 3.5) * Box(9, 10, 3)
    top = [e for e in s.edges() if e.center().Z > 4.9]
    s = fillet(top, 0.8)
    return fillet([e for e in s.edges().filter_by(Axis.Z) if 2.1 < e.center().Z < 4.5], 0.5)


@part
def fillet_rounded_block():
    s = Box(50, 30, 20)
    s = chamfer(s.edges().filter_by(Axis.Z), 0.3)
    for x in (-15, 0, 15):
        s -= Pos(x, 0, 0) * Cylinder(5, 40)
    return fillet(s.faces().sort_by(Axis.Z)[-1].edges() + s.faces().sort_by(Axis.Z)[0].edges(), 0.2)


@part
def fillet_ribbed_boss():
    s = Box(60, 60, 4) + Pos(0, 0, 9) * Cylinder(10, 14)
    for r in _polar(Pos(16, 0, 6) * Box(14, 2, 8), 6):
        s += r
    s -= Cylinder(5, 60)
    return fillet(s.edges().filter_by_position(Axis.Z, 1.9, 2.1), 0.6)


# --- nasty
@part
def nasty_holed_sphere():
    s = Sphere(25) - Sphere(18)
    for r in (Rot(0, 0, 0), Rot(90, 0, 0), Rot(0, 90, 0)):
        s -= r * Cylinder(9, 70)
    return s


@part
def nasty_torus_cut():
    s = Torus(30, 7) - Torus(30, 5)
    s -= Pos(30, 0, 7) * Box(20, 20, 10)
    return s + Pos(-30, 0, 0) * Cylinder(9, 16) - Pos(-30, 0, 0) * Cylinder(3, 30)


@part
def nasty_membrane_on_block():
    s = Box(30, 30, 20) - Pos(0, 0, 0.2) * Box(24, 24, 20)
    return s + Pos(32, 0, -9.85) * Box(34, 30, 0.3)


@part
def nasty_sliver_steps():
    a = Box(40, 20, 8)
    b = Pos(40, 0.02, 0.015) * Box(40, 20, 8)
    s = a + b
    return s - Pos(20, 0, 0) * Cylinder(4, 20) - Pos(-10, 6.01, 0) * Cylinder(4, 20)


@part
def nasty_size_range():
    s = Cylinder(60, 8) + Pos(0, 0, 4) * Cylinder(3, 6, align=(Align.CENTER, Align.CENTER, Align.MIN))
    s += Pos(0, 0, 10) * Cylinder(0.25, 25, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for c in _polar(Pos(45, 0, 0) * Cylinder(0.3, 20), 6):
        s -= c
    return s


@part
def nasty_tangent_blend():
    s = Sphere(15) + Cylinder(15, 30, align=(Align.CENTER, Align.CENTER, Align.MIN))
    s += Pos(0, 0, 30) * Cone(15, 0.5, 30, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return s - Rot(0, 90, 0) * Cylinder(14.9, 60)


@part
def nasty_two_bodies():
    pin = Cylinder(5, 40)
    block = Box(30, 30, 20) - Cylinder(5, 40)
    return [block, pin]


@part
def nasty_three_washers():
    return [Pos(0, 0, 3 * i) * (Cylinder(12, 2) - Cylinder(6.5, 4)) for i in range(3)]


@part
def free_mouse_shell():
    def sec(x, w, h):
        pts = [(x, -w, 0), (x, -0.8 * w, 0.7 * h), (x, 0, h), (x, 0.8 * w, 0.7 * h), (x, w, 0)]
        return make_face([Spline(*pts), Line(pts[-1], pts[0])])
    outer = loft([sec(x, w, h) for x, w, h in ((0, 20, 16), (30, 30, 34), (65, 33, 38), (100, 22, 22))])
    inner = loft([sec(x, w, h) for x, w, h in ((2, 18, 13.5), (30, 28, 31.5), (65, 31, 35.5), (98, 20, 19.5))])
    return outer - inner - Pos(55, 0, 40) * Box(22, 8, 30)


@part
def free_bottle():
    def turned(pts, z_top):
        """The solid of revolution of the spline pts, from z of its first point up a neck to z_top."""
        prof = Spline(*pts, tangents=((1, 0, 1), (0, 0, 1)))
        a, b = prof @ 0, prof @ 1
        return revolve(make_face([prof, Polyline((b.X, 0, b.Z), (b.X, 0, z_top), (0, 0, z_top), (0, 0, a.Z), (a.X, 0, a.Z))]), axis=Axis.Z)

    outer = turned([(28, 0, 0), (32, 0, 30), (24, 0, 70), (31, 0, 110), (11, 0, 150)], 168)
    for c in _polar(Pos(40, 0, 30) * Sphere(9), 5):
        outer -= c
    inner = turned([(26.5, 0, 1.5), (30.5, 0, 30), (22.5, 0, 70), (29.5, 0, 110), (9.5, 0, 150)], 170)
    return outer - inner


@part
def free_volute():
    pts = [((22 + 16 * i / 12) * math.cos(math.radians(30 * i)), (22 + 16 * i / 12) * math.sin(math.radians(30 * i)), 0)
           for i in range(12)]
    path = Spline(*pts)
    secs = [Plane(origin=path @ t, z_dir=path % t) * Circle(3 + 9 * t) for t in (0, 0.25, 0.5, 0.75, 1)]
    scroll = sweep(secs, path=path, multisection=True)
    return scroll + Cylinder(22, 6) - Cylinder(12, 40)


@part
def free_manifold():
    s = Pos(0, 0, 3) * Box(120, 30, 6)
    plenum = Pos(0, 55, 55) * Rot(0, 90, 0) * Cylinder(16, 130)
    runners, bores = [], []
    for x in (-42, 0, 42):
        path = Spline((x, 0, 5), (x * 0.9, 12, 40), (x * 0.8, 50, 55), tangents=((0, 0, 1), (0, 1, 0)))
        base = Plane(origin=path @ 0, z_dir=path % 0)
        runners.append(sweep(base * Circle(11), path=path))
        bores.append(sweep(base * Circle(8.5), path=path))
    s += plenum
    for r in runners:
        s += r
    for b in bores:
        s -= b
    s -= Pos(0, 55, 55) * Rot(0, 90, 0) * Cylinder(13, 122)
    return s - Compound([Pos(x, 0, 3) * Cylinder(8.5, 8) for x in (-42, 0, 42)])


@part
def free_wavy_disc():
    ring = [Spline(*[(r * math.cos(t), r * math.sin(t), z0 + a * math.sin(3 * t)) for t in [2 * math.pi * i / 24 for i in range(24)]],
                   periodic=True) for r, z0, a in ((40, 0, 4), (25, 0, 2), (40, 3, 4), (25, 6, 2))]
    lo, hi = Face.make_surface_from_curves(ring[1], ring[0]), Face.make_surface_from_curves(ring[3], ring[2])
    out, inn = Face.make_surface_from_curves(ring[0], ring[2]), Face.make_surface_from_curves(ring[1], ring[3])
    return Solid(Shell([lo, hi, out, inn]))


@part
def free_bone():
    secs = []
    for z, a, b, dx in ((0, 16, 12, 0), (12, 17, 13, 0), (32, 8, 7, 1), (60, 6, 6, 3), (90, 9, 7, 1), (108, 15, 9, 0)):
        secs.append(make_face(Spline(*[(dx + a * math.cos(t), b * math.sin(t), z) for t in [2 * math.pi * i / 8 for i in range(8)]],
                                     periodic=True)))
    return loft(secs)


@part
def nasty_knife_edge():
    wedge = extrude(make_face(Polyline((0, 0, 0), (40, 0, 0), (0, 0, 3.5), close=True)), 12, dir=(0, 1, 0))
    return wedge + Pos(-9, 6, 8) * Box(18, 12, 16) - Pos(-9, 6, 8) * Rot(90, 0, 0) * Cylinder(0.4, 30)
