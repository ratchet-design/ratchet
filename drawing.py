"""Overview drawing of a part for an order: front, top, right and an isometric view of cad/part.step (third angle), outer sizes, round holes with their count and a table of where they are, title block.
CLI: python drawing.py <part_dir> <facts.json>   writes export/part-drawing.pdf (ANSI B, to print) and export/part-drawing.dxf (the same sheet, views at true size in mm).
facts.json: name, material, process, mass, step as they stand in the title block (console/server.py draw_facts; the page and export_part come through there).
It is an overview: the STEP file is the master, and the sheet says so. Exit: 0 written, 2 tool failure, 5 invalid input."""
import sys, os, json, math, datetime, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SHEET, EDGE, FOOT = (431.8, 279.4), 10.0, 50.0  # ANSI B, its margin and the strip of notes and title block, mm
SCALES = (50, 20, 10, 5, 2, 1, 1 / 2, 1 / 2.5, 1 / 4, 1 / 5, 1 / 10, 1 / 20, 1 / 25, 1 / 50, 1 / 100, 1 / 200, 1 / 500)
PEN = {"seen": (0.5, "-"), "soft": (0.18, "-"), "hidden": (0.25, (0, (6, 3))), "centre": (0.18, (0, (16, 3, 3, 3))), "dim": (0.18, "-"), "frame": (0.5, "-")}  # width mm, dash in widths
NAMED = 8  # hole sizes written at one view; more are counted in a note
TABLE, ROW = 80.0, 4.2  # width of the hole table at the right edge, height of a line in it, mm

def size(v): return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) >= 0.0005 else "0"  # to 0.001 mm: a sheet of 3.175 mm is not one of 3.2

NO_TOLERANCE = "General tolerance: none given, agree it with the shop."  # nobody chose one, so no paper names one (also ORDER.txt, console/server.py order_text)

def order_lines(o, n=None):
    """What the user tells the shop (brief "order"), a line each, and what is not given. n: {diameter: how many}."""
    T = o.get("threads") or {}; no = [t for k, t in (("threads", "threads, fits"), ("finish", "surface finish")) if not o.get(k)]; no = " and ".join(no) if len(no) > 1 else "".join(no)
    return [f"General tolerance: {o['tolerance']}" if o.get("tolerance") else NO_TOLERANCE, o.get("finish") and f"Surface finish: {o['finish']}", T and "Threads and fits: " + "; ".join(f"Ø{d}" + (f" ({n[d]}×)" if (n or {}).get(d, 1) > 1 else "") + f" {t}" for d, t in T.items()),
            o.get("note") and f"Note: {o['note']}", no and f"{no[0].upper()}{no[1:]}: none given. Ask before you add any."]

def project(shape, w, u):
    """Edges of the view from direction w with u to the right: (style, kind, geometry in view mm), hidden lines removed exactly from the solid."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepLib import BRepLib
    from OCP.GCPnts import GCPnts_TangentialDeflection
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    h = HLRBRep_Algo(); h.Add(shape); h.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*map(float, w)), gp_Dir(*map(float, u))))); h.Update(); h.Hide()
    s, out = HLRBRep_HLRToShape(h), []
    for style, got in (("hidden", (s.HCompound(), s.OutLineHCompound())), ("soft", (s.Rg1LineVCompound(),)), ("seen", (s.VCompound(), s.OutLineVCompound()))):
        for c in got:
            if c is None or c.IsNull(): continue
            BRepLib.BuildCurves3d_s(c); ex = TopExp_Explorer(c, TopAbs_EDGE)
            while ex.More():
                a = BRepAdaptor_Curve(TopoDS.Edge(ex.Current())); ex.Next(); t0, t1 = a.FirstParameter(), a.LastParameter(); at = lambda t: (a.Value(t).X(), a.Value(t).Y())
                if a.GetType() == GeomAbs_Line: out.append((style, "line", [at(t0), at(t1)]))
                elif a.GetType() == GeomAbs_Circle and abs(a.Circle().Axis().Direction().Z()) > 1 - 1e-9:
                    o = a.Circle().Location(); r = a.Circle().Radius(); an = [math.degrees(math.atan2(y - o.Y(), x - o.X())) for x, y in (at(t0), at(t1))]
                    if a.Circle().Axis().Direction().Z() < 0: an.reverse()
                    out.append((style, "arc", (o.X(), o.Y(), r, an[0], an[0] + (360 if t1 - t0 > 2 * math.pi - 1e-6 else (an[1] - an[0]) % 360))))
                else:
                    g = GCPnts_TangentialDeflection(a, 0.05, 0.01); out.append((style, "line", [(g.Value(i).X(), g.Value(i).Y()) for i in range(1, g.NbPoints() + 1)]))
    solid = [(kind, g) for style, kind, g in out if style != "hidden"]
    return [x for x in out if x[0] != "hidden" or not any(covers(x[1], x[2], *y) for y in solid)]

def covers(kind, g, k2, h, tol=0.01):
    """A hidden edge right behind a line that is seen is not drawn: its dashes only make that line ragged."""
    if kind != k2: return False
    if kind == "arc": return math.dist(g[:3], h[:3]) < tol and (h[4] - h[3] > 359.999 or (g[3] - h[3]) % 360 + g[4] - g[3] <= h[4] - h[3] + 0.1)
    if len(h) != 2: return len(g) == len(h) and max(map(math.dist, g, h)) < tol
    L = math.dist(*h)
    return L > tol and all(abs(math.dist(p, h[0]) + math.dist(p, h[1]) - L) < 1e-4 for p in g)

def holes(shape):
    """Round holes and round outsides that close all the way round: {(kind, diameter, length or None for through): [(point, axis, the way it opens along the axis: 1, -1 or 0), ...]}. An end is open when nothing stands behind its rim."""
    import numpy as np, dfm
    from build123d import Shape, Solid
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt
    got = {}
    for so in Shape.cast(shape).solids():
        inside = BRepClass3d_SolidClassifier(so.wrapped)
        for c in dfm.Geo(so).cylinders():
            if not c["full"]: continue
            d, r = np.asarray(c["d"]), c["r"]; e = dfm.unit(np.cross(d, np.eye(3)[np.argmin(abs(d))])); f = np.cross(d, e)
            def shut(z, way):
                n = 0
                for k in range(8):
                    p = c["o"] + d * (z + way * max(0.05, 0.1 * r)) + 0.97 * r * (math.cos(k * math.pi / 4) * e + math.sin(k * math.pi / 4) * f); inside.Perform(gp_Pnt(*map(float, p)), 1e-6); n += inside.State() == TopAbs_IN
                return n > 4
            lo, hi = shut(c["lo"], -1), shut(c["hi"], 1); through = c["concave"] and not lo and not hi
            got.setdefault(("hole" if c["concave"] else "round", round(2 * r, 3), None if through else round(c["len"], 3)), []).append((np.asarray(c["pt"]), d, int(lo) - int(hi)))
    return got

def arcs(shape):
    """The round faces that do not go all around, seen along their axis: ([(radius, axis direction, middle of the arc)], [(width, length over all, depth or None when it goes through, axis direction, middle of one end)]): corners, bends and rounded edges, and slots with round ends."""
    import numpy as np, dfm
    from build123d import Shape
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt
    R, S = [], []
    for so in Shape.cast(shape).solids():
        g = dfm.Geo(so); ft = g._face_tris(); L = []
        for c in g.cylinders():
            if c["full"]: continue
            ix = np.concatenate([ft[i] for i in c["faces"]]); d, r = np.asarray(c["d"]), c["r"]; rad = g.cen[ix] - c["o"]; rad = rad - (rad @ d)[:, None] * d; rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-12)
            m = (rad * g.area[ix][:, None]).sum(0) / g.area[ix].sum(); w = float(np.linalg.norm(m))  # 1 for a sliver of the circle, 2/pi for a half, 0 for all of it
            if w > 0.05: L.append((c, d, r, m / w, w, np.asarray(c["pt"])))
        used = set()
        for i, (c, d, r, m, w, p) in enumerate(L):
            for j in range(i + 1, len(L)):
                c2, d2, r2, m2, w2, p2 = L[j]; v = p2 - p; a = float(np.linalg.norm(v))
                if i in used or j in used or not (c["concave"] and c2["concave"]) or abs(r - r2) > 1e-3 or max(abs(w - 2 / math.pi), abs(w2 - 2 / math.pi)) > 0.02 or abs(c["len"] - c2["len"]) > 0.01 or a < 1e-3 or min(-(m @ v), m2 @ v) < 0.999 * a: continue
                used |= {i, j}; mid = (p + p2) / 2; mid = mid - (mid @ d) * d; inside = BRepClass3d_SolidClassifier(so.wrapped); shut = []
                for z in (c["lo"] - 0.05, c["hi"] + 0.05): inside.Perform(gp_Pnt(*map(float, mid + z * d)), 1e-6); shut.append(inside.State() == TopAbs_IN)
                S.append((2 * r, a + 2 * r, c["len"] if any(shut) else None, d, p + r * m if (p[0], p[1], p[2]) > (p2[0], p2[1], p2[2]) else p2 + r * m2))
        R += [(r, d, p + r * m) for i, (c, d, r, m, w, p) in enumerate(L) if i not in used]
    return R, S

def sinks(shape, found):
    """The countersinks: cones all around that widen from a round hole to its open end, [(outer diameter, angle in degrees, middle of the outer rim, the way it opens)]. A step between two bores and a slim taper are none."""
    import numpy as np
    from build123d import Shape
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cone
    got, out = {}, []
    for f in Shape.cast(shape).faces():
        a = BRepAdaptor_Surface(f.wrapped)
        if a.GetType() != GeomAbs_Cone: continue
        c = a.Cone(); xyz = lambda q: np.array([q.X(), q.Y(), q.Z()]); o, d, t = xyz(c.Axis().Location()), xyz(c.Axis().Direction()), c.SemiAngle()
        (r1, z1), (r2, z2) = sorted((abs(c.RefRadius() + v * math.sin(t)), v * math.cos(t)) for v in (a.FirstVParameter(), a.LastVParameter())); way = d * (1 if z2 > z1 else -1); rim = o + d * z2
        m = f.center(); n = np.array([*f.normal_at(m)]); m = np.array([*m]) - rim; m = m - (m @ way) * way
        if r1 < 0.05 or not 60 <= 2 * math.degrees(abs(t)) <= 130 or (np.linalg.norm(m) > 1e-6 and m @ n > 0): continue
        key = (round(2 * r2, 3), round(2 * math.degrees(abs(t)), 1), *(round(float(x), 2) + 0.0 for x in (*rim, *way))); u, *_ = got.get(key, (0,)); got[key] = (u + a.LastUParameter() - a.FirstUParameter(), r1, r2, rim, way)
    for key, (u, r1, r2, rim, way) in got.items():
        on = [k[1] / 2 for k, at in found.items() if k[0] == "hole" for p, d, _ in at if abs(abs(d @ way) - 1) < 1e-6 and np.linalg.norm(np.cross(p - rim, way)) < 0.01]
        if u > 6.28 and any(abs(x - r1) < 0.01 for x in on) and not any(abs(x - r2) < 0.01 for x in on): out.append((key[0], key[1], rim, way))
    return out

def hole_table(found, views, q):
    """Where the holes along the three directions are: {view: (measured from, zero point in the view, [(id, key, x, y, depth), ...])}. From the lower left corner of the outer sizes; from the centre line where the part is round all over."""
    ext, mid, out = q[1] - q[0], q.mean(0), {}
    centred = {j for k, at in found.items() if k[0] == "round" for _, d, _ in at for i in range(3) if abs(d[i]) > 1 - 1e-6 and all(abs(k[1] - ext[j]) < 0.02 for j in range(3) if j != i) for j in range(3) if j != i}
    for letter, (name, (n, r, up)) in zip("ABC", views.items()):
        cx, cy = (int(abs(a).argmax()) in centred for a in (r, up)); zero = tuple(float(mid @ a if c else min(q[0] @ a, q[1] @ a)) for a, c in ((r, cx), (up, cy))); rows = {}
        for k, at in found.items():
            for p, d, way in at if k[0] == "hole" else ():
                if abs(abs(d @ n) - 1) >= 1e-6: continue
                deep = "THRU" if k[2] is None else size(k[2]) + (", INSIDE" if not way else ", FAR SIDE" if way * (d @ n) < 0 else ""); row = (k, round(float(p @ r) - zero[0], 3), round(float(p @ up) - zero[1], 3), deep); rows[row] = rows.get(row, 0) + 1
        if rows: out[name] = ("from the centre" if cx and cy else "X from centre line, Y from lower edge" if cx else "X from left end, Y from centre line" if cy else "from the lower left corner", zero, [(f"{letter}{i}", k, x, y, (f"{rows[k, x, y, t]}× " if rows[k, x, y, t] > 1 else "") + t) for i, (k, x, y, t) in enumerate(sorted(rows, key=lambda a: (-a[0][1], a[3], a[1], a[2])), 1)])
    return out

def sheet(shape, facts):
    """The sheet as drawing marks in sheet mm, and its scale. facts: name, material, mass, process, date, step, order."""
    import dfm, numpy as np
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    b = Bnd_Box(); BRepBndLib.AddOptimal_s(shape, b, False, False); q = np.array([[b.CornerMin().X(), b.CornerMin().Y(), b.CornerMin().Z()], [b.CornerMax().X(), b.CornerMax().Y(), b.CornerMax().Z()]]); ext, E = q[1] - q[0], np.eye(3)
    iw = int(min(range(3), key=lambda i: (round(ext[i], 3), -i))); iu = int(max((i for i in range(3) if i != iw), key=lambda i: (round(ext[i], 3), -i)))  # the front shows the widest side, its longest edge level
    w, u = E[iw], E[iu]; v = np.cross(w, u); W, H, D = ext[iu], ext[3 - iw - iu], ext[iw]; mid = q.mean(0)
    found = holes(shape); table = hole_table(found, {"FRONT": (w, u, v), "TOP": (v, u, np.cross(v, u)), "RIGHT": (u, -w, np.cross(u, -w))}, q); right = SHEET[0] - EDGE - (TABLE if table else 0)
    corners, slots = arcs(shape); cones = sinks(shape, found); gap = 78 if any(way @ w < -0.9 for *_, way in cones) else 62 if slots or cones or (facts.get("order") or {}).get("threads") else 45  # room for the words between front and right view
    fit = lambda s: 18 + W * s + gap + max(D * s + gap, 100) <= right - EDGE and 14 + H * s + 26 + max(D * s, 60) <= SHEET[1] - 2 * EDGE - FOOT
    s = next((x for x in SCALES if fit(x)), None)
    if s is None: raise ValueError("the part is too large for this sheet")
    M, notes = [], []; line = lambda st, *p: M.append((st, "line", list(p))); text = lambda x, y, t, h=3.0, al="left", rot=0, bold=False: M.append(("dim", "text", (x, y, t, h, al, rot, bold)))
    fx, fy = EDGE + 18 + W * s / 2, EDGE + FOOT + 14 + H * s / 2; rx, ty = fx + W * s / 2 + gap + D * s / 2, fy + H * s / 2 + 26 + D * s / 2
    views = {"FRONT": (w, u, fx, fy, W, H), "TOP": (v, u, fx, ty, W, D), "RIGHT": (u, -w, rx, fy, D, H)}
    def put(marks, cx, cy, k, c, skip=()):
        for st, kind, g in marks:
            if st in skip: continue
            if kind == "line": M.append((st, kind, [(cx + (x - c[0]) * k, cy + (y - c[1]) * k) for x, y in g]))
            else: M.append((st, kind, (cx + (g[0] - c[0]) * k, cy + (g[1] - c[1]) * k, g[2] * k, g[3], g[4])))
    left = dict(found)
    whole = next((k for k, at in found.items() if k[0] == "round" and any(abs(abs(d @ u) - 1) < 1e-6 for _, d, _ in at) and abs(k[1] - H) < 0.02 and abs(k[1] - D) < 0.02), None)  # round all over: one diameter says two sizes
    if whole: left.pop(whole)
    for name, (n, r, cx, cy, vw, vh) in views.items():
        up = np.cross(n, r); c = (mid @ r, mid @ up); put(project(shape, n, r), cx, cy, s, c); text(cx, cy + vh * s / 2 + 3, name, 2.5, "center")
        here, rings = [], []
        for k in [k for k, at in left.items() if any(abs(abs(d @ n) - 1) < 1e-6 for _, d, _ in at)]:
            at = [(cx + (p @ r - c[0]) * s, cy + (p @ up - c[1]) * s) for p, d, _ in left[k] if abs(abs(d @ n) - 1) < 1e-6]; left[k] = [x for x in left[k] if abs(abs(x[1] @ n) - 1) >= 1e-6]
            if not left[k]: left.pop(k)
            rad = k[1] / 2 * s
            for x, y in {(round(x, 2), round(y, 2)) for x, y in at}: a = rad + 1.5; line("centre", (x - a, y), (x + a, y)); line("centre", (x, y - a), (x, y + a))
            tag = (f"{len(at)}× " if len(at) > 1 else "") + f"Ø{size(k[1])}" + (" THRU" if k[2] is None else f" × {size(k[2])} DEEP" if k[0] == "hole" else f" × {size(k[2])} LONG") + (f", {t}" if (t := ((facts.get("order") or {}).get("threads") or {}).get(size(k[1]))) else ""); here.append((max(at, key=lambda p: (p[0], p[1])), rad, tag, at)); rings += [(x, y, rad) for x, y in at]
        flat, group = lambda p: (cx + (p @ r - c[0]) * s, cy + (p @ up - c[1]) * s), {}
        for tag, d, p in [(f"SLOT {size(a)} × {size(b)}" + (" THRU" if t is None else f" × {size(t)} DEEP"), d, p) for a, b, t, d, p in slots] + [(f"R{size(a)}", d, p) for a, d, p in corners]:
            if abs(abs(d @ n) - 1) < 1e-6: group.setdefault(tag, {})[tuple(round(z, 1) for z in flat(p))] = group.get(tag, {}).get(tuple(round(z, 1) for z in flat(p)), 0) + 1
        here += [(max(at), 0.0, (f"{sum(at.values())}× " if sum(at.values()) > 1 else "") + tag, list(at)) for tag, at in group.items()]
        rims = {}
        for a, deg, p, way in cones:
            if abs(abs(way @ n) - 1) < 1e-6: rims.setdefault((a, f"CSK Ø{size(a)} × {size(deg)}°" + (", FAR SIDE" if way @ n < 0 else "")), []).append(flat(p))
        here += [(max(at), a / 2 * s, (f"{len(at)}× " if len(at) > 1 else "") + tag, at) for (a, tag), at in rims.items()]
        here.sort(key=lambda x: -x[0][1])
        if len(here) > NAMED: notes.append(f"{len(here) - NAMED} more round sizes and slots in the {name.lower()} view are not written: see the STEP file."); here = sorted(sorted(here, key=lambda x: (-x[1], "SLOT" not in x[2]))[:NAMED], key=lambda x: -x[0][1])
        x1 = cx + vw * s / 2 + 8; y1 = min(cy + vh * s / 2, here[0][0][1] + 6) if here else 0
        for (x, y), yt, rad, tag in leaders(here, rings, x1 - 3, y1, cy - vh * s / 2):
            a = math.atan2(yt - y, x1 - 3 - x); p = (x + rad * math.cos(a), y + rad * math.sin(a)); line("dim", p, (x1 - 3, yt), (x1, yt)); arrow(M, p, (p[0] - x1 + 3, p[1] - yt)); text(x1 + 1, yt - 1.1, tag)
    room = int((SHEET[1] - 2 * EDGE - FOOT - 22 - 7 * len(table)) / ROW); tx, y = right + 2, SHEET[1] - EDGE - 7; cols = (2, 11, 23, 48, 63)
    if table: text(tx + 2, y, "HOLES, MEASURED FROM THE RING", 2.5, bold=True); y -= 5.5; [text(tx + c, y, t, 2) for c, t in zip(cols, ("NO.", "Ø", "DEPTH", "X", "Y"))]; line("dim", (tx, y - 1.5), (right + TABLE - 2, y - 1.5)); y -= 1.5
    for name, (words, zero, rows) in table.items():
        if room < 1: notes.insert(0, f"{len(rows)} holes in the {name.lower()} view are not in the table: see the STEP file."); continue
        n, r, cx, cy, _, _ = views[name]; at = lambda x, y: (cx + (x + zero[0] - mid @ r) * s, cy + (y + zero[1] - mid @ np.cross(n, r)) * s); y -= 5; text(tx + 2, y, f"{name}: {words}", 2.2, bold=True); y -= 1; marks = {}
        if len(rows) > room: notes.insert(0, f"{len(rows) - room} more holes in the {name.lower()} view are not in the table: see the STEP file.")
        for no, k, X, Y, deep in rows[:room]: y -= ROW; [text(tx + c, y, t, 2.3) for c, t in zip(cols, (no, size(k[1]), deep, size(X), size(Y)))]; marks.setdefault((X, Y), []).append((no, k[1] / 2 * s))
        y -= 1.5; line("dim", (tx, y), (right + TABLE - 2, y)); room -= len(rows); o = at(0, 0); M.append(("dim", "arc", (*o, 1.2, 0, 360)))  # the ring is where X and Y are 0
        for (X, Y), m in marks.items(): a = 0.71 * max(r for _, r in m) + 0.5; o = at(X, Y); text(o[0] + a, o[1] - a - 2, ", ".join(no for no, _ in m), 2)
    def dim(p0, p1, off, t):  # a size with its extension lines, off mm away from the view: below it, or left of it when p0 and p1 stand above each other
        flat = abs(p0[1] - p1[1]) < 1e-9; e = (0, -1) if flat else (-1, 0); a, b_ = [(p[0] + e[0] * off, p[1] + e[1] * off) for p in (p0, p1)]
        for p, z in ((p0, a), (p1, b_)): line("dim", (p[0] + e[0] * 1.5, p[1] + e[1] * 1.5), (z[0] + e[0] * 2, z[1] + e[1] * 2))
        g = (b_[0] - a[0], b_[1] - a[1]); L = math.hypot(*g); out = L < 12  # too short for arrows inside
        line("dim", *((a[0] - g[0] / L * 6, a[1] - g[1] / L * 6), (b_[0] + g[0] / L * 6, b_[1] + g[1] / L * 6)) if out else (a, b_)); arrow(M, a, tuple(x if out else -x for x in g)); arrow(M, b_, tuple(-x if out else x for x in g))
        m = ((a[0] + b_[0]) / 2, (a[1] + b_[1]) / 2); wide = 2.6 * len(t)
        if L < wide + 2: m = (b_[0] + 7 + wide / 2, m[1] - 2.7) if flat else (m[0] + 2.7, b_[1] + 7 + wide / 2)  # no room between its lines: behind the outer arrow
        text(*((m[0], m[1] + 1) if flat else (m[0] - 1, m[1])), t, 3.5, "center", 0 if flat else 90)
    dim((fx - W * s / 2, fy - H * s / 2), (fx + W * s / 2, fy - H * s / 2), 9, size(W)); dim((fx - W * s / 2, fy - H * s / 2), (fx - W * s / 2, fy + H * s / 2), 9, ("Ø" if whole else "") + size(H))
    if not whole: dim((rx - D * s / 2, fy - H * s / 2), (rx + D * s / 2, fy - H * s / 2), 9, size(D))
    if left: notes.insert(0, "Not written: " + ", ".join(f"{len(a)}× Ø{size(k[1])}" for k, a in list(left.items())[:6]) + " at an angle to these views.")
    iso = dfm.unit(u + 0.8 * v + w); r = dfm.unit(np.cross(v, iso)); got = project(shape, iso, r); xy = np.array([p for st, kind, g in got if st != "hidden" for p in (g if kind == "line" else [(g[0] - g[2], g[1] - g[2]), (g[0] + g[2], g[1] + g[2])])]).reshape(-1, 2)
    if len(xy):  # a shape with no visible line in the isometric view gets none (and no division by its size)
        lo, hi = xy.min(0), xy.max(0); x0, y0 = fx + W * s / 2 + gap, fy + H * s / 2 + 22; bw, bh = right - 8 - x0, SHEET[1] - EDGE - 10 - y0; k = min(bw / (hi[0] - lo[0] or 1), bh / (hi[1] - lo[1] or 1), 2 * s); put(got, x0 + bw / 2, y0 + bh / 2, k, (lo + hi) / 2, ("hidden",)); text(x0 + bw / 2, SHEET[1] - EDGE - 6, "ISOMETRIC, NOT TO SCALE", 2.5, "center")
    frame(M, line, text, facts, s, notes); return M, s

def leaders(here, rings, x1, y1, low):
    """Which hole of its size each tag points at and at which height it stands, [(hole, height, radius, tag)]: so that no leader runs through another hole or over another leader, and the short way of those."""
    import numpy as np
    n = len(here)
    if not n: return []
    C = np.array(rings, float).reshape(-1, 3); Y = [y1 - 3 * i for i in range(max(2 * n - 1, min(60, int((y1 - low) / 3) + 1)))]; way = {}  # heights, half a line apart
    for i, (_, rad, _, at) in enumerate(here):
        for h, (x, y) in enumerate(sorted(at, key=lambda p: -p[0])[:24]):
            other = C[np.hypot(C[:, 0] - x, C[:, 1] - y) > 0.05]
            for j, yt in enumerate(Y):
                g = np.array([x1 - x, yt - y]); L = math.hypot(*g) or 1; p = np.array([x, y]) + g / L * rad; g = np.array([x1, yt]) - p; hit = 0
                if len(other): t = np.clip(((other[:, :2] - p) @ g) / max(g @ g, 1e-9), 0, 1); hit = int((np.hypot(*(p + t[:, None] * g - other[:, :2]).T) < other[:, 2] + 0.3).sum())
                way[i, h, j] = (100 * hit + L / 20 + 2 * abs(g[1]) / L, (*p, x1, yt), (x, y))
    side = lambda a, b, c, d, e, f: (c - a) * (f - b) - (d - b) * (e - a)
    over = lambda a, b: side(*a, *b[:2]) * side(*a, *b[2:]) < 0 and side(*b, *a[:2]) * side(*b, *a[2:]) < 0
    best = {i: [min((way[i, h, j][0], h) for h in range(24) if (i, h, j) in way)[1] for j in range(len(Y))] for i in range(n)}  # at each height the hole that is reached best
    def cost(at): W = [way[i, best[i][j], j] for i, j in enumerate(at)]; return sum(w[0] for w in W) + 50 * sum(over(W[a][1], W[b][1]) for a in range(n) for b in range(a))
    now = [2 * i for i in range(n)]; c = cost(now)
    for _ in range(12):  # one tag to another height, or two change places, while it gets better
        was = c
        for i in range(n):
            for j in range(len(Y)):
                new = [*now]; new[i] = j; k = next((k for k in range(n) if k != i and abs(now[k] - j) < 2), None)
                if k is not None: new[k] = now[i]
                if any(abs(new[a] - new[b]) < 2 for a in range(n) for b in range(a)): continue
                if (d := cost(new)) < c - 1e-9: now, c = new, d
        if c >= was - 1e-9: break
    return [(way[i, best[i][j], j][2], Y[j], here[i][1], here[i][2]) for i, j in enumerate(now)]

def arrow(M, p, way):  # its tip at p, pointing along way
    L = math.hypot(*way) or 1; c, d = way[0] / L, way[1] / L; M.append(("dim", "fill", [p, (p[0] - 3 * c - 0.5 * d, p[1] - 3 * d + 0.5 * c), (p[0] - 3 * c + 0.5 * d, p[1] - 3 * d - 0.5 * c)]))

def frame(M, line, text, F, s, more):
    x0, x1, y0, y1 = EDGE, SHEET[0] - EDGE, EDGE, SHEET[1] - EDGE; M.append(("frame", "line", [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])); a, h = x1 - 180, FOOT - 6
    M.append(("frame", "line", [(a, y0), (a, y0 + h), (x1, y0 + h)])); cut = lambda t, n: t if len(t) <= n else t[:n - 1] + "…"
    for y in (11, 22, 33): line("dim", (a, y0 + y), (x1, y0 + y))
    for x, lo, hi in ((90, 0, 22), (45, 0, 11), (135, 0, 11)): line("dim", (a + x, y0 + lo), (a + x, y0 + hi))
    def cell(x, y, head, t, h=3.2, bold=False): text(a + x + 2, y0 + y + 7.6, head, 1.9); text(a + x + 2, y0 + y + 2.4, t, h, bold=bold)
    cell(0, 33, "PART", cut(F["name"], 66), 3.6, True); cell(0, 22, "FILE (THE MASTER)", cut(F["step"], 80)); cell(0, 11, "MATERIAL", cut(F["material"], 64), 3.2 * min(1, 38 / max(1, min(64, len(F["material"]))))); cell(90, 11, "MADE BY", cut(F["process"], 38))
    cell(0, 0, "MASS", F["mass"]); cell(45, 0, "UNITS", "mm"); cell(90, 0, "SCALE", (f"{size(s)}:1" if s >= 1 else f"1:{size(1 / s)}") + " on ANSI B"); cell(135, 0, "DATE", F["date"])
    text(x0 + 3, y0 + h - 4, "OVERVIEW FOR THE ORDER. THE STEP FILE IS THE MASTER.", 3.5, bold=True)
    said = [f"All sizes in mm, third angle projection. A size not written here is taken from {cut(F['step'], 60)}.", *(cut(t, 135) for t in order_lines(F.get("order") or {}) if t), "No sizes here for: pockets, steps, chamfers, tapers, edges rounded along a curve, holes at an angle or not round.", *more]
    if len(said) > 8: said[7:] = [f"{len(said) - 7} more notes have no room here: see the STEP file."]
    for i, t in enumerate(said): text(x0 + 3, y0 + h - 9.5 - 4.6 * i, t, 2.7)
    cx, cy = x0 + 212, y0 + h - 5; line("dim", (cx - 14, cy - 2), (cx - 4, cy - 4), (cx - 4, cy + 4), (cx - 14, cy + 2), (cx - 14, cy - 2)); [M.append(("dim", "arc", (cx + 6, cy, r, 0, 360))) for r in (2, 4)]; line("centre", (cx - 16, cy), (cx + 12, cy)); line("centre", (cx + 6, cy - 6), (cx + 6, cy + 6))  # the sign of third angle projection

def write_pdf(M, out, title):
    import matplotlib; matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    from matplotlib.figure import Figure
    from matplotlib.patches import Arc, Polygon
    matplotlib.rcParams["pdf.fonttype"] = 42; fig = Figure(figsize=(SHEET[0] / 25.4, SHEET[1] / 25.4)); FigureCanvasPdf(fig); ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(0, SHEET[0]); ax.set_ylim(0, SHEET[1]); ax.axis("off"); P = 72 / 25.4
    for st, kind, g in M:
        lw, ls = PEN[st]
        if kind == "line": ax.plot([p[0] for p in g], [p[1] for p in g], color="k", lw=lw * P, ls=ls, solid_capstyle="round", solid_joinstyle="round")
        elif kind == "arc": ax.add_patch(Arc((g[0], g[1]), 2 * g[2], 2 * g[2], theta1=g[3], theta2=g[4], color="k", lw=lw * P, ls=ls))
        elif kind == "fill": ax.add_patch(Polygon(g, closed=True, fc="k", lw=0))
        else: ax.text(g[0], g[1], g[2].replace("$", r"\$"), fontsize=g[3] * P / 0.73, ha=g[4], va="baseline", rotation=g[5], rotation_mode="default", weight="bold" if g[6] else "normal") if g[5] == 0 else ax.text(g[0], g[1], g[2].replace("$", r"\$"), fontsize=g[3] * P / 0.73, ha="right", va="center", rotation=g[5])
    fig.savefig(out, format="pdf", metadata={"Title": title, "Creator": "Ratchet", "Author": None})

def write_dxf(M, s, out):
    """The same sheet divided by the scale, so that the three views measure true."""
    import ezdxf
    from ezdxf.enums import TextEntityAlignment as TA
    doc = ezdxf.new("R2010", setup=True); doc.units = ezdxf.units.MM; doc.header["$LTSCALE"] = 0.25 / s; m = doc.modelspace(); doc.styles.add("NOTE", font="arial.ttf")
    for k, (lw, _) in PEN.items(): doc.layers.add(k.upper(), color=1 if k == "centre" else 8 if k == "hidden" else 7, lineweight={0.5: 50, 0.25: 25}.get(lw, 18), linetype={"hidden": "DASHED", "centre": "CENTER"}.get(k, "CONTINUOUS"))
    k = 1 / s
    for st, kind, g in M:
        at = {"layer": st.upper()}
        if kind == "line": m.add_line((g[0][0] * k, g[0][1] * k), (g[1][0] * k, g[1][1] * k), at) if len(g) == 2 else m.add_lwpolyline([(x * k, y * k) for x, y in g], dxfattribs=at)
        elif kind == "arc": m.add_circle((g[0] * k, g[1] * k), g[2] * k, at) if g[4] - g[3] > 359.999 else m.add_arc((g[0] * k, g[1] * k), g[2] * k, g[3], g[4], dxfattribs=at)
        elif kind == "fill": m.add_solid([(x * k, y * k) for x, y in g], at)
        else: m.add_text(g[2], height=g[3] * k, rotation=g[5], dxfattribs={**at, "style": "NOTE"}).set_placement((g[0] * k, g[1] * k), align=TA.BOTTOM_CENTER if g[5] else {"left": TA.LEFT, "center": TA.CENTER}[g[4]])
    doc.saveas(out)

def main():
    for f in (sys.stdout, sys.stderr): f.reconfigure(encoding="utf-8", errors="replace")
    import oskit  # noqa: F401  the DLL folders of conda/pixi on PATH, before OCP loads
    if len(sys.argv) != 3 or not os.path.isdir(sys.argv[1]): print("usage: python drawing.py <part_dir> <facts.json>"); return 5
    pd = os.path.abspath(sys.argv[1]); step = os.path.join(pd, "cad", "part.step")
    if not os.path.isfile(step): print("[drawing] cad/part.step missing: run the engine first"); return 5
    with open(sys.argv[2], encoding="utf-8") as f: F = {**json.load(f), "date": datetime.date.today().isoformat()}
    try:
        import cadload; cadload.kernel()
        from build123d import import_step
        M, s = sheet(import_step(step).wrapped, F)
        out = os.path.join(pd, "export"); os.makedirs(out, exist_ok=True)
        for ext, write in (("pdf", lambda p: write_pdf(M, p, F["name"])), ("dxf", lambda p: write_dxf(M, s, p))):
            fd, tmp = tempfile.mkstemp(prefix=".drawing-", suffix="." + ext, dir=out); os.close(fd)
            try: write(tmp); os.replace(tmp, os.path.join(out, f"part-drawing.{ext}"))
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
        if os.path.isfile(os.path.join(out, "manifest.json")): import export; export.manifest(out)
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"[drawing] failed: {type(e).__name__}: {e}"); return 2
    print(f"[drawing] export/part-drawing.pdf and .dxf written, scale {size(s) + ':1' if s >= 1 else '1:' + size(1 / s)}"); return 0

if __name__ == "__main__": sys.exit(main())
