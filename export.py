"""Export: cad/part.step (+ optional cad/features.json) -> export/ (neutral CAD files, the IR reference rebuild check, native CAD rebuilds).
Usage: python export.py <part_dir> [targets...]   targets: neutral fusion onshape solidworks freecad (default neutral)
The native targets (fusion onshape solidworks freecad) are off by default. The FreeCAD script is run in FreeCAD by tests/test_freecad.py and the SOLIDWORKS
graph in SOLIDWORKS by tests/test_solidworks.py; the Fusion and Onshape ones are experimental: generated and checked here, but never run in those CAD programs.
Exit: 0 ok, 1 the IR rebuilt in build123d does not match cad/part.step (no native rebuild written), or a re-imported neutral file does not match (files written), 2 tool failure, 5 invalid input.
Without cad/features.json, neutral files are written from cad/part.step and the IR check and native rebuilds are skipped (native-only targets exit 5).

IR conventions (CONTRACT "Feature IR"): mm; an extrude goes along +plane.normal, "both" makes it symmetric and a blind "depth" is
then the total; loops in one sketch are even-odd (a loop inside another is a hole); an arc runs p0 -> p1 around center, ccw in
(u, v) with v = normal x x_dir; a spline interpolates its points, periodic when "closed"; circular_pattern = n instances
(seed included) over 360 deg; a pattern or mirror of a pattern copies all its instances; a revolve is always a full 360 deg about
an axis lying in its sketch plane; fillet {r} / chamfer {d} (equal distance) take "edges": points [x, y, z] (mm), each on exactly one
edge of the body as built so far (the edge within 1e-3 mm of it); the body is everything built before the node."""
import hashlib, json, math, os, re, shutil, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contract import log_line, splice_report

P = sys.argv[1].rstrip("/\\") if len(sys.argv) > 1 else ""
TARGETS = ("neutral", "fusion", "onshape", "solidworks", "freecad")
NATIVE = TARGETS[1:]
VOL_TOL, BBOX_TOL = 1e-3, 0.05   # IR rebuild and B-rep re-imports vs the analysed body (CONTRACT)
MESH_TOL, MESH_VOL_TOL = 0.01, 5e-3  # STL/3MF chord tolerance (mm) and the volume tolerance its facets need
EPS = 1e-6


def path(*a): return os.path.join(P, *a)
def inside(rel): return os.path.realpath(path(rel)).startswith(os.path.realpath(P) + os.sep)  # a file the IR names must stay in the part folder
def log(msg):
    log_line(path("log.jsonl"), "export", msg)
    print(f"[export] {msg}", flush=True)
def die(code, msg): log(msg); sys.exit(code)
class Bad(Exception): pass          # invalid input -> exit 5
class Unsupported(Exception): pass  # this native target cannot express the IR -> target skipped, README says why


# ---------- small vector helpers (also used by the emitters; no numpy needed) ----------
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def cross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
def unit(a):
    n = math.sqrt(dot(a, a))
    if n < EPS: raise Bad(f"zero-length vector {a}")
    return [x / n for x in a]
def frame(pl):
    o, n, x = [float(c) for c in pl["origin"]], unit(pl["normal"]), unit(pl["x_dir"])
    if abs(dot(n, x)) > 1e-9: raise Bad(f"plane x_dir {pl['x_dir']} is not perpendicular to normal {pl['normal']}")
    return o, x, cross(n, x), n
def at(fr, uv): o, x, y, _ = fr; return [o[i] + uv[0] * x[i] + uv[1] * y[i] for i in range(3)]
def axis_of(v):  # index of the coordinate axis v lies along, else None
    v = unit(v); i = max(range(3), key=lambda k: abs(v[k]))
    return i if abs(abs(v[i]) - 1) < 1e-9 else None
def arc_geo(s):  # radius, start angle, signed sweep, mid point of an IR arc
    c, a, b = s["center"], s["p0"], s["p1"]
    r = math.hypot(a[0] - c[0], a[1] - c[1])
    a0, a1 = math.atan2(a[1] - c[1], a[0] - c[0]), math.atan2(b[1] - c[1], b[0] - c[0])
    sw = ((a1 - a0) % (2 * math.pi) or 2 * math.pi) if s.get("ccw", True) else -((a0 - a1) % (2 * math.pi) or 2 * math.pi)
    m = a0 + sw / 2
    return r, a0, sw, [c[0] + r * math.cos(m), c[1] + r * math.sin(m)]


def nesting(loops):
    """Even-odd structure of a sketch: depth (number of enclosing loops) and parent per loop, from sampled polygons."""
    polys = []
    for loop in loops:
        pts = []
        for s in loop:
            k = s["kind"]
            if k == "line": pts.append(s["p0"])
            elif k == "arc":
                r, a0, sw, _ = arc_geo(s); c = s["center"]
                pts += [[c[0] + r * math.cos(a0 + sw * i / 12), c[1] + r * math.sin(a0 + sw * i / 12)] for i in range(12)]
            elif k == "circle": pts += [[s["center"][0] + s["r"] * math.cos(t), s["center"][1] + s["r"] * math.sin(t)] for t in (2 * math.pi * i / 48 for i in range(48))]
            else: pts += s["points"]
        polys.append(pts)
    def inside(p, poly):  # ray casting
        x, y, c = p[0], p[1], False
        for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
            if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0): c = not c
        return c
    probe = [pl[0] for pl in polys]  # ponytail: a loop's first vertex as its containment probe; loops that touch another loop would need a proper interior point
    enc = [[j for j in range(len(polys)) if j != i and inside(probe[i], polys[j])] for i in range(len(polys))]
    depth = [len(e) for e in enc]
    parent = [max(e, key=lambda j: depth[j]) if e else None for e in enc]
    groups = [[i] + [j for j in range(len(polys)) if parent[j] == i] for i in range(len(polys)) if depth[i] % 2 == 0]
    return depth, groups


# ---------- input validation (exit 5) ----------
def validate(ir):
    if not isinstance(ir, dict) or ir.get("version") != 1 or ir.get("units") != "mm":
        raise Bad("cad/features.json must be {version: 1, units: 'mm', nodes: [...]}")
    nodes = ir.get("nodes")
    if not isinstance(nodes, list) or not nodes: raise Bad("nodes must be a non-empty list")
    seen = {}
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    pt = lambda v, n=2: isinstance(v, list) and len(v) == n and all(num(c) for c in v)
    for i, nd in enumerate(nodes):
        nid, t = nd.get("id", f"#{i}") if isinstance(nd, dict) else f"#{i}", nd.get("type") if isinstance(nd, dict) else None
        if not isinstance(nid, str) or nid in seen: raise Bad(f"node {i}: id missing or duplicated")
        where = f"node {nid}"
        if t == "import":
            if i: raise Bad(f"{where}: import is only allowed as the first (base) node")
            if not isinstance(nd.get("step"), str) or not os.path.isfile(path(nd["step"])) or not inside(nd["step"]): raise Bad(f"{where}: step file {nd.get('step')!r} not found in the part folder")
        elif t == "sketch":
            pl = nd.get("plane") or {}
            if not all(pt(pl.get(k), 3) for k in ("origin", "normal", "x_dir")): raise Bad(f"{where}: plane needs origin, normal, x_dir as 3 numbers")
            frame(pl)
            loops = nd.get("loops")
            if not isinstance(loops, list) or not loops: raise Bad(f"{where}: loops must be a non-empty list")
            for li, loop in enumerate(loops):
                if not isinstance(loop, list) or not loop: raise Bad(f"{where} loop {li}: empty")
                for s in loop:
                    k = s.get("kind") if isinstance(s, dict) else None
                    ok = {"line": lambda: pt(s.get("p0")) and pt(s.get("p1")) and math.hypot(s["p1"][0] - s["p0"][0], s["p1"][1] - s["p0"][1]) > EPS,
                          "arc": lambda: pt(s.get("p0")) and pt(s.get("p1")) and pt(s.get("center")) and isinstance(s.get("ccw", True), bool),
                          "circle": lambda: pt(s.get("center")) and num(s.get("r")) and s["r"] > 0,
                          "spline": lambda: isinstance(s.get("points"), list) and len(s["points"]) >= 2 and all(pt(p) for p in s["points"])}.get(k)
                    if not ok or not ok(): raise Bad(f"{where} loop {li}: bad segment {json.dumps(s)[:120]}")
                single = [s for s in loop if s["kind"] == "circle" or (s["kind"] == "spline" and s.get("closed"))]
                if single and len(loop) > 1: raise Bad(f"{where} loop {li}: a circle or closed spline must be a loop on its own")
                if not single:  # open segments must chain end to start and close
                    ends = [(s["points"][0], s["points"][-1]) if s["kind"] == "spline" else (s["p0"], s["p1"]) for s in loop]
                    for (_, e), (b, _) in zip(ends, ends[1:] + ends[:1]):
                        if math.hypot(e[0] - b[0], e[1] - b[1]) > 1e-4: raise Bad(f"{where} loop {li}: segments do not chain ({e} -> {b})")
                for s in loop:
                    if s["kind"] == "arc":
                        c = s["center"]
                        if abs(math.hypot(s["p0"][0] - c[0], s["p0"][1] - c[1]) - math.hypot(s["p1"][0] - c[0], s["p1"][1] - c[1])) > 1e-4:
                            raise Bad(f"{where} loop {li}: arc ends are not equidistant from its center")
        elif t == "extrude":
            if seen.get(nd.get("sketch")) != "sketch": raise Bad(f"{where}: sketch {nd.get('sketch')!r} is not an earlier sketch node")
            op, end = nd.get("op"), nd.get("end", "blind")
            if op not in ("new", "cut", "add"): raise Bad(f"{where}: op must be new, cut or add")
            if (op == "new") != (i == 1 and nodes[0].get("type") == "sketch"): raise Bad(f"{where}: op new is the base (node 2 after the base sketch) and only that")
            if end not in ("blind", "through_all"): raise Bad(f"{where}: end must be blind or through_all")
            if end == "blind" and not (num(nd.get("depth")) and nd["depth"] > 0): raise Bad(f"{where}: blind needs depth > 0 (mm)")
            if end == "through_all" and op != "cut": raise Bad(f"{where}: through_all is for cuts only")
            if not isinstance(nd.get("both", False), bool): raise Bad(f"{where}: both must be true or false")
        elif t == "revolve":
            if seen.get(nd.get("sketch")) != "sketch": raise Bad(f"{where}: sketch {nd.get('sketch')!r} is not an earlier sketch node")
            if nd.get("op") not in ("new", "cut", "add"): raise Bad(f"{where}: op must be new, cut or add")
            if (nd["op"] == "new") != (i == 1 and nodes[0].get("type") == "sketch"): raise Bad(f"{where}: op new is the base (node 2 after the base sketch) and only that")
            ax, s_ = nd.get("axis") or {}, next(n_ for n_ in nodes if n_.get("id") == nd["sketch"])
            if not (pt(ax.get("origin"), 3) and pt(ax.get("dir"), 3)): raise Bad(f"{where}: axis needs origin and dir")
            o_, _, _, n_ = frame(s_["plane"])
            if abs(dot(unit(ax["dir"]), n_)) > 1e-6 or abs(dot([a - b for a, b in zip(ax["origin"], o_)], n_)) > 1e-6: raise Bad(f"{where}: the axis must lie in the sketch plane")
            if any(nesting(s_["loops"])[0]): raise Bad(f"{where}: revolve profile loops must not be nested (no holes in the profile)")
        elif t in ("fillet", "chamfer"):
            k_ = "r" if t == "fillet" else "d"
            if not (num(nd.get(k_)) and nd[k_] > 0): raise Bad(f"{where}: {k_} (mm) must be > 0")
            if not (isinstance(nd.get("edges"), list) and nd["edges"] and all(pt(p_, 3) for p_ in nd["edges"])): raise Bad(f"{where}: edges must be a non-empty list of [x, y, z] points, one on each edge")
        elif t in ("circular_pattern", "mirror"):
            if seen.get(nd.get("seed")) not in ("extrude", "circular_pattern", "mirror"): raise Bad(f"{where}: seed {nd.get('seed')!r} is not an earlier extrude/pattern/mirror")
            if nd["seed"] == nodes[1].get("id") and nodes[0].get("type") == "sketch": raise Bad(f"{where}: the base body cannot be the seed")
            if t == "circular_pattern":
                ax = nd.get("axis") or {}
                if not (pt(ax.get("origin"), 3) and pt(ax.get("dir"), 3)): raise Bad(f"{where}: axis needs origin and dir")
                unit(ax["dir"])
                if not (isinstance(nd.get("n"), int) and nd["n"] >= 2): raise Bad(f"{where}: n must be an integer >= 2")
            else:
                pl = nd.get("plane") or {}
                if not (pt(pl.get("origin"), 3) and pt(pl.get("normal"), 3)): raise Bad(f"{where}: plane needs origin and normal")
                unit(pl["normal"])
        else:
            raise Bad(f"{where}: type {t!r} is not supported by export v1 (import, sketch, extrude, revolve, fillet, chamfer, circular_pattern, mirror)")
        if i == 0 and t not in ("import", "sketch"): raise Bad("the first node must be an import or the base sketch")
        if i == 0 and t == "sketch" and (len(nodes) < 2 or nodes[1].get("op") != "new"): raise Bad("a base sketch must be followed by its extrude with op new")
        seen[nid] = t


# ---------- build123d / OCP side ----------
def tris_of(shape):
    """The shape's faces triangulated at MESH_TOL, outward-oriented, as an (n, 3, 3) array. Volumes and areas come from this,
    not from OCC's B-rep integrals (GProp): on recon's periodic-spline cutouts GProp is off by several % and changes with its eps."""
    import numpy as np
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.IMeshTools import IMeshTools_MeshAlgoType, IMeshTools_Parameters
    from OCP.Message import Message_ProgressRange
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    # Delabella first: OCC's usual way (Watson) keeps the circle around every triangle in a grid, and for a flat face with 720 holes that took over 4.5 GB. It leaves out some faces
    # with a spline edge: Watson then does those alone, along the same edge points. Still a face without triangles, or triangles that do not close: once more from nothing with Watson on one thread, then stop
    D, W = IMeshTools_MeshAlgoType.IMeshTools_MeshAlgoType_Delabella, IMeshTools_MeshAlgoType.IMeshTools_MeshAlgoType_Watson
    for way, parallel in ((D, True), (W, True), (W, False)):
        if not parallel: BRepTools.Clean_s(shape)
        how = IMeshTools_Parameters(); how.Deflection, how.Angle, how.InParallel, how.MeshAlgo = MESH_TOL, 0.1, parallel, way
        BRepMesh_IncrementalMesh(shape, how, Message_ProgressRange())
        got, miss, out, ex = [], [], [], TopExp_Explorer(shape, TopAbs_FACE)
        while ex.More():
            f = TopoDS.Face(ex.Current()); loc = TopLoc_Location(); tri = BRep_Tool.Triangulation_s(f, loc); got.append((f, loc.Transformation(), tri))
            if tri is None or not tri.NbTriangles(): miss.append((len(got), f))
            ex.Next()
        if miss: continue
        for f, tr, tri in got:
            V = np.array([[p.X(), p.Y(), p.Z()] for p in (tri.Node(k).Transformed(tr) for k in range(1, tri.NbNodes() + 1))])
            T = np.array([tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)]) - 1
            out.append(V[T[:, ::-1] if f.Orientation() == TopAbs_REVERSED else T])
        if not out: break
        N = np.concatenate([np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) for t in out])
        if np.abs(N.sum(0)).max() <= 1e-6 * np.linalg.norm(N, axis=1).sum(): break  # the area vectors of a closed surface add up to nothing. An open one gets the usual way
    BRepTools.Clean_s(shape)  # drop the triangulation again, so it does not end up in part.brep or set the STL mesh
    if miss:
        def at(f):
            bx = Bnd_Box(); BRepBndLib.Add_s(f, bx)
            if bx.IsVoid() or bx.IsOpen(): return ""
            a, b = bx.CornerMin(), bx.CornerMax(); return " near (" + ", ".join(f"{round((p + q) / 2, 3) + 0:.4g}" for p, q in ((a.X(), b.X()), (a.Y(), b.Y()), (a.Z(), b.Z()))) + ") mm"
        raise Bad(f"{len(miss)} of the part's {len(got)} faces cannot be triangulated, so its volume and mass would be wrong: " + ", ".join(f"face {k}{at(f)}" for k, f in miss[:5]) + (" ..." if len(miss) > 5 else "") + ". Rebuild or simplify the shape there in CAD, then save the STEP file again")
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def props(shape):
    """(volume mm3, bbox) of an OCP shape, from its triangulation."""
    return mesh_props(tris_of(shape))


def volume_of(shape):
    """Volume (mm3) of a build123d Shape or OCP TopoDS_Shape from its 0.01 mm triangulation (avoids OCCT BRepGProp drift on periodic B-splines)."""
    sh = getattr(shape, "wrapped", shape)
    t = tris_of(sh)
    return mesh_props(t)[0] if len(t) else float(getattr(shape, "volume", 0.0))


def area_of(shape):
    import numpy as np
    t = tris_of(shape)
    return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


def mesh_props(tris):  # tris: (n, 3, 3) array
    import numpy as np
    v = float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6)
    flat = tris.reshape(-1, 3)
    return v, [flat.min(0).tolist(), flat.max(0).tolist()]


def iges_vol_tol(area, vol):
    """Relative volume tolerance for the IGES re-import, from the tessellation. The analysed body and its re-import are each
    triangulated at MESH_TOL, so each boundary lies within MESH_TOL of its true surface and the two volumes can differ by at most
    about area * 2 * MESH_TOL. Assumes the IGES B-spline re-fit also stays within MESH_TOL (not measured)."""
    return 2 * area * MESH_TOL / vol if vol > 0 else VOL_TOL


def compare(got, ref, vol_tol=VOL_TOL):
    (v, bb), (v0, bb0) = got, ref
    dv = (v - v0) / v0 if v0 else float("inf")
    db = max(abs(a - b) for p, q in zip(bb, bb0) for a, b in zip(p, q))
    return {"volume_mm3": round(v, 4), "bbox": [[round(c, 5) for c in p] for p in bb], "d_volume_pct": round(100 * dv, 5),
            "d_bbox_mm": round(db, 5), "match": abs(dv) <= vol_tol and db <= BBOX_TOL}


def sketch_faces(s, shift=0.0):
    """The faces of an IR sketch's loops (one per loop, even-odd depth separately)."""
    from build123d import Edge, Face, Plane, Wire
    o, x, _, n = frame(s["plane"])
    pl = Plane(origin=o, x_dir=x, z_dir=n)
    P3 = lambda uv: pl.from_local_coords((uv[0], uv[1]))
    roll = lambda p: p[int(len(p) * shift):] + p[:int(len(p) * shift)] if shift else p
    def edge(g):
        k = g["kind"]
        if k == "line": return Edge.make_line(P3(g["p0"]), P3(g["p1"]))
        if k == "arc": return Edge.make_three_point_arc(P3(g["p0"]), P3(arc_geo(g)[3]), P3(g["p1"]))
        if k == "circle": return Edge.make_circle(g["r"], Plane(origin=P3(g["center"]), x_dir=x, z_dir=n))
        return Edge.make_spline([P3(p) for p in (roll(g["points"]) if g.get("closed") else g["points"])], periodic=bool(g.get("closed")))
    return [Face(Wire([edge(g) for g in loop])) for loop in s["loops"]]


def pick_edges(body, pts, where):
    """The edges of the body each point lies on (within 1e-3 mm); not found or ambiguous (a point on a vertex) raises Bad."""
    from build123d import Solid, Vertex
    sol = body if isinstance(body, Solid) else body.solids()[0]
    out = []
    for p in pts:
        hit = [e for e in sol.edges() if Vertex(*p).distance_to(e) < 1e-3]
        if len(hit) != 1: raise Bad(f"{where}: point {p} is on {len(hit)} edges of the body so far (need exactly 1; pick a point inside the edge, not at a vertex)")
        if not any(hit[0].is_same(e) for e in out): out.append(hit[0])
    return sol, out


def rebuild(ir, base_dir, cut_retry=None, picked=None):
    """The IR built with build123d, the same way every native emitter reads it. picked (a dict) takes the edges of each fillet and chamfer, by node id."""
    from build123d import Axis, Plane, Vector, extrude, import_step, revolve
    body, rec, sk = None, {}, {}
    def apply(op, tools):
        return tools[0] if op == "new" else body.cut(*tools) if op == "cut" else body.fuse(*tools)
    for nd in ir["nodes"]:
        t = nd["type"]
        if t == "import":
            body = import_step(os.path.join(base_dir, nd["step"]))
        elif t == "sketch":
            sk[nd["id"]] = nd
        elif t in ("extrude", "revolve"):
            s = sk[nd["sketch"]]; o, _, _, n = frame(s["plane"])
            if t == "revolve":
                faces = sketch_faces(s); ax = nd["axis"]; tool = None
                for f in faces:
                    r = revolve(f, Axis(ax["origin"], ax["dir"]), 360)
                    tool = r if tool is None else tool.fuse(r)
                body = apply(nd["op"], [tool]); rec[nd["id"]] = (nd["op"], [tool]); continue
            both = bool(nd.get("both"))
            depth, _ = nesting(s["loops"])
            shifts = (0.0, 0.25, 0.5, 0.75) if (cut_retry and nd["op"] == "cut") else (0.0,)
            for shift in shifts:
                faces = sketch_faces(s, shift)
                if nd.get("end", "blind") == "through_all":
                    bb = body.bounding_box()
                    amount = bb.diagonal + (Vector(o) - bb.center()).length + 1
                else:
                    amount = nd["depth"] / 2 if both else nd["depth"]
                prisms = [extrude(f, amount, dir=n, both=both) for f in faces]
                tool = None
                for d in sorted(set(depth)):  # even-odd: add depth 0, cut depth 1, add depth 2, ...
                    for i in (i for i in range(len(prisms)) if depth[i] == d):
                        tool = prisms[i] if tool is None else tool.fuse(prisms[i]) if d % 2 == 0 else tool.cut(prisms[i])
                new = apply(nd["op"], [tool])
                if not cut_retry or nd["op"] != "cut": break
                ok, new = cut_retry(body, new, tool, s, n, o)
                if ok: break
            else:
                raise Bad(f"{nd['id']}: the boolean cut left material inside a cutout (bad spline seam) at every retry; change params iso, web_mm or corner_r_mm slightly and rebuild")
            body = new; rec[nd["id"]] = (nd["op"], [tool])
        elif t in ("fillet", "chamfer"):
            sol, edges = pick_edges(body, nd["edges"], f"node {nd['id']}")
            if picked is not None: picked[nd["id"]] = edges
            body = sol.fillet(nd["r"], edges) if t == "fillet" else sol.chamfer(nd["d"], None, edges)
        elif t in ("circular_pattern", "mirror"):
            op, tools = rec[nd["seed"]]
            if t == "circular_pattern":
                ax = Axis(nd["axis"]["origin"], nd["axis"]["dir"])
                copies = [tl.rotate(ax, 360 * k / nd["n"]) for tl in tools for k in range(1, nd["n"])]
            else:
                mp = Plane(origin=nd["plane"]["origin"], z_dir=nd["plane"]["normal"])
                copies = [tl.mirror(mp) for tl in tools]
            body = apply(op, copies); rec[nd["id"]] = (op, tools + copies)
        else:
            raise Bad(f"unknown IR node type {t!r}")
    return body


def write_neutral(ref, out, ref_props):
    """part.step/.iges/.stl/.3mf/.brep from the analysed body, each re-imported and measured."""
    import numpy as np, struct, lib3mf
    from build123d import Mesher, export_brep, export_stl, import_brep, import_step
    from OCP.IGESControl import IGESControl_Reader, IGESControl_Writer
    from OCP.Interface import Interface_Static
    chk = {}
    shutil.copy(path("cad", "part.step"), os.path.join(out, "part.step"))
    chk["step"] = compare(props(import_step(os.path.join(out, "part.step")).wrapped), ref_props)
    Interface_Static.SetIVal_s("write.iges.brep.mode", 1)  # B-rep solids (MSBO), not trimmed surfaces
    w = IGESControl_Writer("MM", 1); w.AddShape(ref.wrapped); w.ComputeModel(); w.Write(os.path.join(out, "part.iges"))
    from OCP.Message import Message, Message_Gravity
    ps = Message.DefaultMessenger_s().Printers()  # the IGES reader's info line ("Total number of loaded entities N.") reached the job log after the last [export] line
    for i in range(1, ps.Length() + 1): ps.Value(i).SetTraceLevel(Message_Gravity.Message_Warning)
    r = IGESControl_Reader(); r.ReadFile(os.path.join(out, "part.iges")); r.TransferRoots()
    chk["iges"] = compare(props(r.OneShape()), ref_props, iges_vol_tol(area_of(ref.wrapped), ref_props[0]))
    export_brep(ref, os.path.join(out, "part.brep"))
    chk["brep"] = compare(props(import_brep(os.path.join(out, "part.brep")).wrapped), ref_props)
    export_stl(ref, os.path.join(out, "part.stl"), tolerance=MESH_TOL, angular_tolerance=0.1)
    data = open(os.path.join(out, "part.stl"), "rb").read()
    n = struct.unpack("<I", data[80:84])[0]
    tris = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)["v"].astype(float)
    chk["stl"] = compare(mesh_props(tris), ref_props, MESH_VOL_TOL)
    m = Mesher(); m.add_shape(ref, linear_deflection=MESH_TOL, angular_deflection=0.1); m.write(os.path.join(out, "part.3mf"))
    model = lib3mf.get_wrapper().CreateModel(); model.QueryReader("3mf").ReadFromFile(os.path.join(out, "part.3mf"))
    scale = {lib3mf.ModelUnit.MilliMeter: 1.0, lib3mf.ModelUnit.CentiMeter: 10.0, lib3mf.ModelUnit.Meter: 1000.0, lib3mf.ModelUnit.Inch: 25.4}.get(model.GetUnit(), 1.0)
    it, parts = model.GetMeshObjects(), []
    while it.MoveNext():
        o = it.GetCurrentMeshObject()
        V = np.array([v.Coordinates[0:3] for v in o.GetVertices()], float) * scale
        parts.append(V[np.array([t.Indices[0:3] for t in o.GetTriangleIndices()])])
    chk["3mf"] = compare(mesh_props(np.concatenate(parts)), ref_props, MESH_VOL_TOL)
    for k in ("step", "iges", "brep", "stl", "3mf"): chk[k] = {"file": f"part.{k}", **chk[k]}
    return chk


def write_dxf(ref, ir, out, ref_vol, profile_2d):
    """part.dxf for a 2D profile part (a prism along the first sketch's normal, or recon.json mode profile_2d, e.g. a plate with
    chamfered teeth): the mid-thickness section, true-size lines, arcs, circles and B-splines, layer OUTER for outer loops and
    CUTOUT for holes, mm. Returns its check entry or None (not a profile)."""
    import ezdxf
    from build123d import Compound, GeomType, Plane
    from OCP.BRep import BRep_Tool
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.GeomConvert import GeomConvert
    sk = next((nd for nd in ir["nodes"] if nd["type"] == "sketch"), None)
    if sk is None: return None
    o, x, _, n = frame(sk["plane"])
    loc = Plane(origin=o, x_dir=x, z_dir=n).to_local_coords(ref)
    bb = loc.bounding_box(); t = bb.max.Z - bb.min.Z
    faces = loc.intersect(Plane.XY.offset((bb.min.Z + bb.max.Z) / 2)) or []
    area = sum(area_of(f.wrapped) for f in faces)
    prism = bool(faces) and abs(area * t - ref_vol) <= VOL_TOL * ref_vol
    if not faces or not (prism or profile_2d): return None
    doc = ezdxf.new("R2010", setup=False); doc.units = ezdxf.units.MM
    doc.layers.add("OUTER", color=7); doc.layers.add("CUTOUT", color=1)
    msp, want = doc.modelspace(), {"OUTER": 0, "CUTOUT": 0}
    xy = lambda v: (v.X, v.Y)
    for f in faces:
        for w, layer in [(f.outer_wire(), "OUTER")] + [(iw, "CUTOUT") for iw in f.inner_wires()]:
            want[layer] += 1; a = {"layer": layer}
            for e in w.edges():
                gt = e.geom_type
                if gt == GeomType.LINE: msp.add_line(xy(e @ 0), xy(e @ 1), dxfattribs=a)
                elif gt == GeomType.CIRCLE and e.is_closed: msp.add_circle(xy(e.arc_center), e.radius, dxfattribs=a)
                elif gt == GeomType.CIRCLE:
                    c, s, m, q = e.arc_center, e @ 0, e @ 0.5, e @ 1
                    if (m.X - s.X) * (q.Y - m.Y) - (m.Y - s.Y) * (q.X - m.X) < 0: s, q = q, s  # DXF arcs run counter-clockwise
                    ang = lambda p: math.degrees(math.atan2(p.Y - c.Y, p.X - c.X))
                    msp.add_arc(xy(c), e.radius, ang(s), ang(q), dxfattribs=a)
                else:  # anything else (the IR's splines) as the exact B-spline of the edge
                    c0, c1 = BRep_Tool.Range_s(e.wrapped)
                    bs = GeomConvert.CurveToBSplineCurve_s(Geom_TrimmedCurve(BRep_Tool.Curve_s(e.wrapped, c0, c1), c0, c1))
                    if bs.IsPeriodic(): bs.SetNotPeriodic()
                    poles = [(bs.Pole(i).X(), bs.Pole(i).Y()) for i in range(1, bs.NbPoles() + 1)]
                    knots = [bs.Knot(i) for i in range(1, bs.NbKnots() + 1) for _ in range(bs.Multiplicity(i))]
                    if bs.IsRational(): msp.add_rational_spline(poles, [bs.Weight(i) for i in range(1, bs.NbPoles() + 1)], bs.Degree(), knots, dxfattribs=a)
                    else: msp.add_open_spline(poles, bs.Degree(), knots, dxfattribs=a)
    fn = os.path.join(out, "part.dxf"); doc.saveas(fn)
    # read it back: chain the flattened entities of each layer into loops, then check count, closure, net area and bbox
    from ezdxf import path as dpath
    key = lambda p: (round(p[0] * 1e3), round(p[1] * 1e3))
    got, net, closed, pts = {"OUTER": 0, "CUTOUT": 0}, 0.0, True, []
    for layer in got:
        segs = [[(v.x, v.y) for v in dpath.make_path(e).flattening(0.001)] for e in ezdxf.readfile(fn).modelspace().query(f'*[layer=="{layer}"]')]
        pts += [p for s in segs for p in s]
        at_end, used = {}, set()
        for i, s in enumerate(segs):
            for p in (s[0], s[-1]): at_end.setdefault(key(p), []).append(i)
        for i, s in enumerate(segs):
            if i in used: continue
            used.add(i); chain = list(s)
            while key(chain[-1]) != key(chain[0]):
                nxt = next((j for j in at_end.get(key(chain[-1]), []) if j not in used), None)
                if nxt is None: closed = False; break
                used.add(nxt); chain += segs[nxt][1:] if key(segs[nxt][0]) == key(chain[-1]) else segs[nxt][::-1][1:]
            a = abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(chain, chain[1:] + chain[:1]))) / 2
            got[layer] += 1; net += a if layer == "OUTER" else -a
    sb = [[min(p[0] for p in pts), min(p[1] for p in pts)], [max(p[0] for p in pts), max(p[1] for p in pts)]]
    fbb = Compound(faces).bounding_box()
    db = max(abs(a - b) for p, q in zip(sb, [[fbb.min.X, fbb.min.Y], [fbb.max.X, fbb.max.Y]]) for a, b in zip(p, q))
    return {"file": "part.dxf", "loops": got, "loops_expected": want, "closed": closed, "area_mm2": round(net, 4), "section_area_mm2": round(area, 4), "prismatic": prism,
            "thickness_mm": round(t, 5), "bbox_2d": sb, "d_bbox_mm": round(db, 5),
            "match": closed and got == want and abs(net - area) <= VOL_TOL * area and db <= BBOX_TOL}


# ---------- native emitters (pure Python: they write files from the IR) ----------
def same_file(a, b):
    return os.path.abspath(a) == os.path.abspath(b) or hashlib.sha256(open(a, "rb").read()).digest() == hashlib.sha256(open(b, "rb").read()).digest()


def is_assembly(step):  # a solid stored with a position: SOLIDWORKS opens such a file as an assembly, where no feature can follow
    return b"NEXT_ASSEMBLY_USAGE_OCCURRENCE" in open(step, "rb").read()


def write_base(src, dst):
    """The base STEP for the native rebuilds: the file itself, or its solid alone when the file is an assembly."""
    if not is_assembly(src): shutil.copy(src, dst); return
    from build123d import import_step
    from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
    w = STEPControl_Writer()
    for sol in import_step(src).solids(): w.Transfer(sol.wrapped, STEPControl_StepModelType.STEPControl_AsIs)
    w.Write(dst)


def native_data(ir, ref_props, title):
    """The IR as the native scripts read it: arcs get their mid point, sketches their even-odd groups, the base STEP is copied."""
    nodes = json.loads(json.dumps(ir["nodes"]))
    for nd in nodes:
        if nd["type"] == "sketch":
            for loop in nd["loops"]:
                for s in loop:
                    if s["kind"] == "arc": s["mid"] = arc_geo(s)[3]
            nd["depths"], nd["groups"] = nesting(nd["loops"])
        if nd["type"] == "extrude": nd.setdefault("end", "blind")
    sks = {nd["id"]: nd for nd in nodes if nd["type"] == "sketch"}
    for nd in nodes:
        if nd["type"] == "revolve":  # the axis in the sketch's (u, v), as a segment from its origin point, long enough to see
            o, x, y, _ = frame(sks[nd["sketch"]]["plane"]); d = unit(nd["axis"]["dir"]); r = [a - b for a, b in zip(nd["axis"]["origin"], o)]
            p0 = [dot(r, x), dot(r, y)]; L = 2 * max(1.0, max(abs(c) for lp in sks[nd["sketch"]]["loops"] for g in lp for c in (g.get("p0") or g.get("center") or g["points"][0])))
            nd["axis2d"] = sks[nd["sketch"]]["axis2d"] = {"p0": p0, "p1": [p0[0] + L * dot(d, x), p0[1] + L * dot(d, y)]}  # on the sketch too: FreeCAD sketches it as a construction line
    base = nodes[0]["step"] if nodes[0]["type"] == "import" else None
    return {"title": title, "units": "mm", "base_step": ("../part.step" if same_file(path(base), path("cad", "part.step")) and not is_assembly(path(base)) else "../base.step") if base else None, "base_src": base,
            "nodes": [nd for nd in nodes if nd["type"] != "import"],
            "expect": {"volume_mm3": round(ref_props[0], 4), "bbox": ref_props[1]}}


FUSION_PY = r'''"""Fusion 360 rebuild of __TITLE__ (generated by export.py from cad/features.json).
Run: Utilities > Add-Ins > Scripts and Add-Ins > Scripts tab > "+" > pick this folder > Run. It opens a new design (or the
base STEP), adds the sketches, extrudes, revolves, fillets, chamfers, circular patterns and mirrors to the timeline, writes rebuilt.step next to this
file and compares the body volume with the analysed one. Not run live yet: see README.md."""
import adsk.core, adsk.fusion, json, os, traceback

DATA = json.loads(__DATA__)
HERE = os.path.dirname(os.path.abspath(__file__))
CM = 0.1  # the Fusion API works in cm


def frame(pl):
    o, n, x = pl["origin"], pl["normal"], pl["x_dir"]
    return o, x, [n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0]], n


def at(fr, uv):
    o, x, y, _ = fr
    return adsk.core.Point3D.create(*[(o[i] + uv[0] * x[i] + uv[1] * y[i]) * CM for i in range(3)])


def plane(root, normal, origin):
    """Origin plane with this (axis-aligned) normal, offset to pass through origin."""
    i = max(range(3), key=lambda k: abs(normal[k]))
    base = [root.yZConstructionPlane, root.xZConstructionPlane, root.xYConstructionPlane][i]
    g = base.geometry.normal
    off = origin[0] * g.x + origin[1] * g.y + origin[2] * g.z  # mm along the origin plane's own normal
    if abs(off) < 1e-9:
        return base
    inp = root.constructionPlanes.createInput()
    inp.setByOffset(base, adsk.core.ValueInput.createByReal(off * CM))
    return root.constructionPlanes.add(inp)


def sketch(root, s, loops, name, axis=None):
    fr = frame(s["plane"])
    sk = root.sketches.add(plane(root, s["plane"]["normal"], s["plane"]["origin"]))
    sk.name = name
    S = lambda uv: sk.modelToSketchSpace(at(fr, uv))
    curves = sk.sketchCurves
    for loop in loops:
        ends = []  # (sketch point at p0, sketch point at p1) of each open segment
        for g in loop:
            k = g["kind"]
            if k == "circle":
                curves.sketchCircles.addByCenterRadius(S(g["center"]), g["r"] * CM)
                continue
            if k == "line":
                e = curves.sketchLines.addByTwoPoints(S(g["p0"]), S(g["p1"]))
            elif k == "arc":
                e = curves.sketchArcs.addByThreePoints(S(g["p0"]), S(g["mid"]), S(g["p1"]))
            else:
                pts = adsk.core.ObjectCollection.create()
                for p in g["points"]:
                    pts.add(S(p))
                e = curves.sketchFittedSplines.add(pts)
                if g.get("closed"):
                    e.isClosed = True
                    continue
            p0 = S(g["points"][0] if k == "spline" else g["p0"])
            a, b = e.startSketchPoint, e.endSketchPoint
            ends.append((a, b) if a.geometry.distanceTo(p0) <= b.geometry.distanceTo(p0) else (b, a))
        for (_, prev_end), (next_start, _) in zip(ends, ends[1:] + ends[:1]):
            try:
                prev_end.merge(next_start)
            except Exception:
                pass  # the points coincide anyway; Fusion finds the profile from the geometry
    if axis:  # construction line the revolve turns about
        ln = curves.sketchLines.addByTwoPoints(S(axis["p0"]), S(axis["p1"]))
        ln.isConstruction = True
        return sk, ln
    return sk, None


def pick_edges(root, pts):
    """The edges (of any body) each point lies on, within 1e-3 mm."""
    out = adsk.core.ObjectCollection.create()
    for p in pts:
        q = adsk.core.Point3D.create(*[c * CM for c in p])
        hit = []
        for b in range(root.bRepBodies.count):
            for e in root.bRepBodies.item(b).edges:
                ok, t = e.evaluator.getParameterAtPoint(q)
                ok2, r = e.evaluator.getPointAtParameter(t) if ok else (False, None)
                if ok2 and r.distanceTo(q) < 1e-3 * CM:
                    hit.append(e)
        if len(hit) != 1:
            raise RuntimeError("edge point %s is on %d edges" % (p, len(hit)))
        out.add(hit[0])
    return out


def extrude(root, sk, nd, n, op):
    profs = [sk.profiles.item(i) for i in range(sk.profiles.count)]
    if not profs:
        raise RuntimeError(sk.name + ": no closed profile")
    prof = max(profs, key=lambda p: p.profileLoops.count)  # the region with the holes in it (one even-odd group per sketch)
    F, D, V = adsk.fusion.FeatureOperations, adsk.fusion.ExtentDirections, adsk.core.ValueInput
    ext = root.features.extrudeFeatures
    inp = ext.createInput(prof, {"new": F.NewBodyFeatureOperation, "cut": F.CutFeatureOperation, "add": F.JoinFeatureOperation}[op])
    sn = sk.xDirection.crossProduct(sk.yDirection)
    side = D.PositiveExtentDirection if sn.x * n[0] + sn.y * n[1] + sn.z * n[2] > 0 else D.NegativeExtentDirection
    if nd["end"] == "through_all":
        inp.setAllExtent(D.SymmetricExtentDirection if nd.get("both") else side)
    elif nd.get("both"):
        inp.setSymmetricExtent(V.createByReal(nd["depth"] * CM), True)  # True: depth is the full length
    else:
        inp.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(V.createByReal(nd["depth"] * CM)), side)
    return ext.add(inp)


def revolve(root, sk, ln, op):
    profs = [sk.profiles.item(i) for i in range(sk.profiles.count)]
    if not profs:
        raise RuntimeError(sk.name + ": no closed profile")
    F = adsk.fusion.FeatureOperations
    inp = root.features.revolveFeatures.createInput(profs[0], ln, {"new": F.NewBodyFeatureOperation, "cut": F.CutFeatureOperation, "add": F.JoinFeatureOperation}[op])
    inp.setAngleExtent(False, adsk.core.ValueInput.createByString("360 deg"))
    return root.features.revolveFeatures.add(inp)


def run(context):
    app = adsk.core.Application.get()
    ui = app.userInterface
    try:
        if DATA["base_step"]:
            app.importManager.importToNewDocument(app.importManager.createSTEPImportOptions(os.path.join(HERE, DATA["base_step"])))
        else:
            app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
        design = adsk.fusion.Design.cast(app.activeProduct)
        design.designType = adsk.fusion.DesignTypes.ParametricDesignType
        root = design.rootComponent
        sketches, feats = {}, {}

        def coll(fs):
            c = adsk.core.ObjectCollection.create()
            for f in fs:
                c.add(f)
            return c
        for nd in DATA["nodes"]:
            t = nd["type"]
            if t == "sketch":
                sketches[nd["id"]] = nd
            elif t == "extrude":
                s = sketches[nd["sketch"]]
                feats[nd["id"]] = [extrude(root, sketch(root, s, [s["loops"][i] for i in grp], "%s_%d" % (s["id"], k))[0], nd, s["plane"]["normal"],
                                           "add" if nd["op"] == "new" and k else nd["op"]) for k, grp in enumerate(s["groups"])]
            elif t == "revolve":
                s = sketches[nd["sketch"]]
                fs = []
                for k, grp in enumerate(s["groups"]):  # one single-loop profile per group
                    sk, ln = sketch(root, s, [s["loops"][i] for i in grp], "%s_%d" % (s["id"], k), nd["axis2d"])
                    fs.append(revolve(root, sk, ln, "add" if nd["op"] == "new" and k else nd["op"]))
                feats[nd["id"]] = fs
            elif t == "fillet":
                ff = root.features.filletFeatures
                inp = ff.createInput()
                inp.addConstantRadiusEdgeSet(pick_edges(root, nd["edges"]), adsk.core.ValueInput.createByReal(nd["r"] * CM), True)
                feats[nd["id"]] = [ff.add(inp)]
            elif t == "chamfer":
                cf = root.features.chamferFeatures
                inp = cf.createInput2()
                inp.chamferEdgeSets.addEqualDistanceChamferEdgeSet(pick_edges(root, nd["edges"]), adsk.core.ValueInput.createByReal(nd["d"] * CM), True)
                feats[nd["id"]] = [cf.add(inp)]
            elif t == "circular_pattern":
                d = nd["axis"]["dir"]
                ax = [root.xConstructionAxis, root.yConstructionAxis, root.zConstructionAxis][max(range(3), key=lambda k: abs(d[k]))]
                cp = root.features.circularPatternFeatures
                inp = cp.createInput(coll(feats[nd["seed"]]), ax)
                inp.quantity = adsk.core.ValueInput.createByReal(nd["n"])
                inp.totalAngle = adsk.core.ValueInput.createByString("360 deg")
                inp.isSymmetric = False
                feats[nd["id"]] = feats[nd["seed"]] + [cp.add(inp)]
            elif t == "mirror":
                mf = root.features.mirrorFeatures
                inp = mf.createInput(coll(feats[nd["seed"]]), plane(root, nd["plane"]["normal"], nd["plane"]["origin"]))
                feats[nd["id"]] = feats[nd["seed"]] + [mf.add(inp)]
        vol = sum(root.bRepBodies.item(i).volume for i in range(root.bRepBodies.count)) * 1000  # cm3 -> mm3
        exp = DATA["expect"]["volume_mm3"]
        em = design.exportManager
        em.execute(em.createSTEPExportOptions(os.path.join(HERE, "rebuilt.step")))
        ok = abs(vol / exp - 1) <= 1e-3
        ui.messageBox("%s: rebuilt volume %.1f mm3, analysed %.1f mm3 (%+.3f %%): %s.\nrebuilt.step is next to the script."
                      % (DATA["title"], vol, exp, (vol / exp - 1) * 100, "MATCH" if ok else "MISMATCH, check the timeline"))
    except Exception:
        ui.messageBox("Rebuild failed:\n" + traceback.format_exc())
'''

FREECAD_PY = r'''"""FreeCAD rebuild of __TITLE__ (generated by export.py from cad/features.json): a PartDesign Body with the sketches,
pads/pockets, revolutions/grooves, fillets, chamfers, polar patterns and mirrors. Sketches carry named dimensions.
Run headless with `FreeCADCmd build_part.py`, or in FreeCAD: Macro > Macros... > this folder > build_part.py > Execute.
Writes rebuilt.FCStd (the part with its feature tree) and rebuilt.step next to this file.
Exit when headless: 0 the volume matches the analysed part within 0.1 %, 1 it does not, 2 a feature could not be built."""
import json, math, os, sys, traceback
import FreeCAD as App
import Part
import Sketcher

DATA = json.loads(__DATA__)
HERE = os.path.dirname(os.path.abspath(__file__))
V = lambda p: App.Vector(*(list(p) + [0.0] * (3 - len(p))))
Z = App.Vector(0, 0, 1)


def draw(sk, nd):
    """Adds the sketch's loops. Returns per loop a list of (segment, geometry number, point number at its p0, at its p1)."""
    loops = []
    for loop in nd["loops"]:
        segs = []
        for g in loop:
            k, p0, p1 = g["kind"], 1, 2
            if k == "line":
                geo = Part.LineSegment(V(g["p0"]), V(g["p1"]))
            elif k == "arc":  # FreeCAD arcs run counter-clockwise: a clockwise one starts at p1
                c, ccw = g["center"], g.get("ccw", True)
                a, b = (g["p0"], g["p1"]) if ccw else (g["p1"], g["p0"])
                t0, t1 = math.atan2(a[1] - c[1], a[0] - c[0]), math.atan2(b[1] - c[1], b[0] - c[0])
                while t1 <= t0:
                    t1 += 2 * math.pi
                geo = Part.ArcOfCircle(Part.Circle(V(c), Z, math.hypot(a[0] - c[0], a[1] - c[1])), t0, t1)
                p0, p1 = (1, 2) if ccw else (2, 1)
            elif k == "circle":
                geo = Part.Circle(V(g["center"]), Z, g["r"])
            else:
                geo = Part.BSplineCurve()
                geo.interpolate(Points=[V(p) for p in g["points"]], PeriodicFlag=bool(g.get("closed")))
            segs.append((g, sk.addGeometry(geo, False), p0, p1))
        loops.append(segs)
    return loops


def heading(g, at_end):  # unit direction of travel at an end of a line or arc
    if g["kind"] == "line":
        d = (g["p1"][0] - g["p0"][0], g["p1"][1] - g["p0"][1])
    else:
        p, c, s = g["p1" if at_end else "p0"], g["center"], 1 if g.get("ccw", True) else -1
        d = (-s * (p[1] - c[1]), s * (p[0] - c[0]))
    n = math.hypot(*d)
    return d[0] / n, d[1] / n


def keep(sk, con, name=None):
    """Adds a constraint only if it says something new: a redundant or conflicting one is taken out again."""
    n = sk.ConstraintCount
    try:
        sk.addConstraint(con)
    except Exception:
        return False
    if sk.solve() or sk.RedundantConstraints or sk.ConflictingConstraints or sk.MalformedConstraints or sk.PartiallyRedundantConstraints:
        sk.delConstraint(n)
        sk.solve()
        return False
    if name:
        sk.renameConstraint(n, name)
    return True


def dimension(sk, loops):
    """Joins the segments and names the dimensions: d1.. circle diameters with centres c1_x, c1_y; r1.. arc radii;
    x1.., y1.. point positions from the sketch origin. Splines are locked: their points have no dimensions."""
    C = Sketcher.Constraint
    lines, arcs, circles, splines = [], [], [], []
    for segs in loops:
        for seg in segs:
            {"line": lines, "arc": arcs, "circle": circles, "spline": splines}[seg[0]["kind"]].append(seg)
    for seg in splines:
        keep(sk, C("Block", seg[1]))
    for segs in loops:
        if segs[0][0]["kind"] == "circle" or (segs[0][0]["kind"] == "spline" and segs[0][0].get("closed")):
            continue
        for (a, i, _, iend), (b, j, jstart, _) in zip(segs, segs[1:] + segs[:1]):
            smooth = False
            if "arc" in (a["kind"], b["kind"]) and "spline" not in (a["kind"], b["kind"]):
                u, w = heading(a, True), heading(b, False)
                smooth = abs(u[0] * w[1] - u[1] * w[0]) < 1e-7 and u[0] * w[0] + u[1] * w[1] > 0
            if not (smooth and keep(sk, C("Tangent", i, iend, j, jstart))):
                keep(sk, C("Coincident", i, iend, j, jstart))
    for g, i, _, _ in lines:
        if abs(g["p0"][1] - g["p1"][1]) < 1e-9:
            keep(sk, C("Horizontal", i))
        elif abs(g["p0"][0] - g["p1"][0]) < 1e-9:
            keep(sk, C("Vertical", i))
    for k, (g, i, _, _) in enumerate(circles, 1):
        keep(sk, C("Diameter", i, 2.0 * g["r"]), "d%d" % k)
    for k, (g, i, _, _) in enumerate(arcs, 1):
        keep(sk, C("Radius", i, math.hypot(g["p0"][0] - g["center"][0], g["p0"][1] - g["center"][1])), "r%d" % k)
    count = {"x": 0, "y": 0}

    def place(geo, point, uv, names=None):  # position of a point from the sketch origin
        for axis, kind, value in (("x", "DistanceX", uv[0]), ("y", "DistanceY", uv[1])):
            name = "%s_%s" % (names, axis) if names else "%s%d" % (axis, count[axis] + 1)
            if keep(sk, C(kind, -1, 1, geo, point, float(value)), name) and not names:
                count[axis] += 1

    for g, i, p0, p1 in lines:
        place(i, p0, g["p0"])
        place(i, p1, g["p1"])
    for k, (g, i, _, _) in enumerate(circles, 1):
        place(i, 3, g["center"], "c%d" % k)
    for g, i, p0, p1 in arcs:
        place(i, 3, g["center"])
        place(i, p0, g["p0"])
        place(i, p1, g["p1"])


def make_sketch(body, nd):
    pl = nd["plane"]
    x, n = V(pl["x_dir"]), V(pl["normal"])
    for attempt in (True, False):
        sk = body.newObject("Sketcher::SketchObject", nd["id"])
        sk.Label = nd["id"]
        sk.MapMode = "Deactivated"
        sk.Placement = App.Placement(V(pl["origin"]), App.Rotation(x, n.cross(x), n, "ZXY"))  # sketch x, y = the IR's u, v
        loops = draw(sk, nd)
        if nd.get("axis2d"):  # construction line the revolve turns about: the sketch's first construction geometry = Axis0
            axis = sk.addGeometry(Part.LineSegment(V(nd["axis2d"]["p0"]), V(nd["axis2d"]["p1"])), True)
            keep(sk, Sketcher.Constraint("Block", axis))
        if not attempt:
            break
        sk.recompute()
        drawn = [v.Point for v in sk.Shape.Vertexes]
        dimension(sk, loops)
        sk.recompute()
        now = [v.Point for v in sk.Shape.Vertexes]
        if len(now) == len(drawn) and all((a - b).Length < 1e-6 for a, b in zip(drawn, now)):
            break
        print("sketch %s: left without dimensions, the sketch solver moved its points" % nd["id"])
        body.Document.removeObject(sk.Name)
    return sk


def two_sided(f, on):  # FreeCAD 1.1 and later: SideType; before: Midplane
    if "SideType" in f.PropertiesList:
        f.SideType = "Symmetric" if on else "One side"
    else:
        f.Midplane = on


def check(doc, f, nd):
    doc.recompute()
    if "Invalid" in f.State or "Error" in f.State:
        raise RuntimeError("%s (%s) could not be built: %s" % (nd["id"], nd["type"], f.getStatusString()))


def build(doc):
    body = doc.addObject("PartDesign::Body", "Body")
    if "AllowCompound" in body.PropertiesList:
        body.AllowCompound = True  # a part may be more than one solid
    base = None
    if DATA["base_step"]:
        base = doc.addObject("Part::Feature", "Base")
        shape = Part.read(os.path.join(HERE, DATA["base_step"]))
        base.Shape = shape.Solids[0] if len(shape.Solids) == 1 else shape
        body.BaseFeature = base
        print("base: imported solid from %s (no features of its own to edit)" % DATA["base_step"])
    sketches, made = {}, {}  # made: node id -> (features whose material is copied, pattern / mirror steps applied to them)

    def datum(kind, name, origin, direction):
        ref = body.newObject(kind, name)
        ref.MapMode = "Deactivated"
        ref.Placement = App.Placement(V(origin), App.Rotation(Z, V(direction)))
        ref.Visibility = False
        return ref

    def transform(step, name, inside):
        if step["type"] == "circular_pattern":
            ref = datum("PartDesign::Line", name + "_axis", step["axis"]["origin"], step["axis"]["dir"])
            f = inside("PartDesign::PolarPattern", name)
            f.Axis = (ref, [""])
            f.Angle = 360
            f.Occurrences = step["n"]
        else:
            ref = datum("PartDesign::Plane", name + "_plane", step["plane"]["origin"], step["plane"]["normal"])
            f = inside("PartDesign::Mirrored", name)
            f.MirrorPlane = (ref, [""])
        return f

    for nd in DATA["nodes"]:
        t = nd["type"]
        if t == "sketch":
            sketches[nd["id"]] = make_sketch(body, nd)
            continue
        if t == "extrude":
            f = body.newObject("PartDesign::Pocket" if nd["op"] == "cut" else "PartDesign::Pad", nd["id"])
            f.Profile = sketches[nd["sketch"]]
            if nd["end"] == "through_all":
                f.Type = "ThroughAll"
            else:
                f.Length = nd["depth"]
            two_sided(f, bool(nd.get("both")))
            f.Reversed = nd["op"] == "cut" and not nd.get("both")  # a Pocket cuts against the sketch normal unless reversed; the IR cuts along it
            made[nd["id"]] = ([f], [])
        elif t == "revolve":
            f = body.newObject("PartDesign::Groove" if nd["op"] == "cut" else "PartDesign::Revolution", nd["id"])
            f.Profile = sketches[nd["sketch"]]
            f.ReferenceAxis = (sketches[nd["sketch"]], ["Axis0"])
            f.Angle = 360
        elif t in ("fillet", "chamfer"):
            doc.recompute()
            prev = body.Tip or base
            names = []
            for p in nd["edges"]:  # the edge of the body so far each point lies on (within 1e-3 mm)
                hit = [i for i, e in enumerate(prev.Shape.Edges, 1) if e.distToShape(Part.Vertex(V(p)))[0] < 1e-3]
                if len(hit) != 1:
                    raise RuntimeError("%s (%s): point %s is on %d edges" % (nd["id"], t, p, len(hit)))
                names.append("Edge%d" % hit[0])
            f = body.newObject("PartDesign::Fillet" if t == "fillet" else "PartDesign::Chamfer", nd["id"])
            f.Base = (prev, names)
            if t == "fillet":
                f.Radius = nd["r"]
            else:
                f.Size = nd["d"]
        else:
            originals, steps = made[nd["seed"]]
            steps = steps + [nd]
            if len(steps) == 1:
                f = transform(nd, nd["id"], body.newObject)
                f.Originals = originals
            else:  # a pattern or mirror of a pattern: one MultiTransform repeating every step
                subs = [transform(step, "%s_step%d" % (nd["id"], k), doc.addObject) for k, step in enumerate(steps, 1)]
                f = body.newObject("PartDesign::MultiTransform", nd["id"])
                f.Originals = originals
                f.Transformations = subs
                for sub in subs:
                    body.addObject(sub)
            made[nd["id"]] = (originals, steps)
        f.Label = nd["id"]
        body.Tip = f  # FreeCAD does not move the tip to a pattern or mirror by itself; the next feature would go in before it
        check(doc, f, nd)
    return body


def main():
    doc = App.newDocument("rebuild")
    body = build(doc)
    doc.recompute()
    for o in doc.Objects:
        if o.TypeId == "Sketcher::SketchObject" or o is not body and o.TypeId.startswith("Part::"):
            o.Visibility = False
    if body.Tip:
        body.Tip.Visibility = True
    shape = body.Shape
    pts, tris = shape.tessellate(0.01)
    vol = abs(sum(pts[a].dot(pts[b].cross(pts[c])) for a, b, c in tris)) / 6.0 if tris else shape.Volume
    exp = DATA["expect"]["volume_mm3"]
    doc.saveAs(os.path.join(HERE, "rebuilt.FCStd"))
    shape.exportStep(os.path.join(HERE, "rebuilt.step"))
    ok = abs(vol / exp - 1) <= 1e-3
    print("%s: rebuilt volume %.1f mm3, analysed %.1f mm3 (%+.3f %%): %s; rebuilt.FCStd and rebuilt.step written"
          % (DATA["title"], vol, exp, (vol / exp - 1) * 100, "MATCH" if ok else "MISMATCH"))
    if App.GuiUp:
        import FreeCADGui
        FreeCADGui.SendMsgToActiveView("ViewFit")
    return 0 if ok else 1


try:
    code = main()
except Exception as e:
    traceback.print_exc()
    print("FreeCAD rebuild failed: %s" % e)
    code = 2
if not App.GuiUp:  # in the FreeCAD window a macro that exits would close the program
    sys.stdout.flush()
    sys.exit(code)
'''


PUSH_PY = r'''"""Push features.json into a new Onshape document, export it back as STEP and check its volume.
Usage: ONSHAPE_ACCESS_KEY=... ONSHAPE_SECRET_KEY=... python push.py
(ONSHAPE_BASE_URL defaults to https://cad.onshape.com. ONSHAPE_PUBLIC=1 makes the new document public: a free account may have no private ones.)
Exit: 0 volume matches the analysed part within 0.1 %, 1 mismatch, 2 API error. Stdlib only.
Generated by export.py; not run live yet. Endpoints are from onshape-public.github.io (Features, Import & Export, API Keys);
lines marked "unverified" are the guesses a first live run should confirm."""
import base64, hashlib, hmac, json, os, re, secrets, sys, time, urllib.error, urllib.request
from email.utils import formatdate
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("ONSHAPE_BASE_URL", "https://cad.onshape.com").rstrip("/")
AK, SK = os.environ.get("ONSHAPE_ACCESS_KEY", ""), os.environ.get("ONSHAPE_SECRET_KEY", "")


def base_bad():
    """Why BASE is refused, or None. The signed requests go there: never over plain http to another machine."""
    try:
        u = urlsplit(BASE)
        host = u.hostname
    except ValueError:
        host = None
    if not host:
        return "ONSHAPE_BASE_URL is not a valid URL."
    if u.scheme == "https" or u.scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        return None
    return f"ONSHAPE_BASE_URL must be https (http only on this PC), not {u.scheme}://{host}."


def call(method, path, body=None, ctype="application/json", raw=False):
    """One signed request: Authorization 'On <access>:HmacSHA256:<sig>' over method, nonce, date, content type, path, query (lowercased)."""
    if bad := base_bad():  # here too: a script that imports this file does not go through main()
        fail(bad)
    url = BASE + path
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    nonce, date = secrets.token_hex(13)[:25], formatdate(usegmt=True)
    u = urlsplit(url)
    sig = base64.b64encode(hmac.new(SK.encode(), ("\n".join([method, nonce, date, ctype, u.path, u.query]) + "\n").lower().encode(), hashlib.sha256).digest()).decode()
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Date": date, "On-Nonce": nonce, "Content-Type": ctype, "Authorization": f"On {AK}:HmacSHA256:{sig}",
        "Accept": "application/octet-stream" if raw else "application/json;charset=UTF-8; qs=0.09"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            out = r.read()
    except urllib.error.HTTPError as e:
        fail(f"{method} {path}: HTTP {e.code} {e.read()[:500].decode('utf-8', 'replace')}")
    return out if raw else json.loads(out or b"{}")


def fail(msg):
    print(msg, file=sys.stderr)
    sys.exit(2)


def wait(tid):
    for _ in range(300):
        t = call("GET", f"/api/v6/translations/{tid}")
        if t.get("requestState") != "ACTIVE":
            if t.get("requestState") != "DONE":
                fail(f"translation {tid}: {t.get('requestState')} {t.get('failureReason')}")
            return t
        time.sleep(2)
    fail(f"translation {tid}: still running after 10 min")


def studios(did, wid):
    return [e["id"] for e in call("GET", f"/api/v6/documents/d/{did}/w/{wid}/elements?elementType=PARTSTUDIO")]


def main():
    if bad := base_bad():
        fail(bad)
    if not (AK and SK):
        fail("set ONSHAPE_ACCESS_KEY and ONSHAPE_SECRET_KEY (Onshape Developer Portal > API keys)")
    spec = json.load(open(os.path.join(HERE, "features.json")))
    doc = call("POST", "/api/v6/documents", {"name": spec["title"], "isPublic": os.environ.get("ONSHAPE_PUBLIC") == "1"})
    did, wid = doc["id"], doc["defaultWorkspace"]["id"]
    print(f"document {BASE}/documents/{did}")
    eid = studios(did, wid)[0]
    if spec["base_step"]:
        before = set(studios(did, wid))
        bnd = "----designloop" + secrets.token_hex(8)
        parts = [(f'--{bnd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n').encode() for k, v in (("flattenAssemblies", "true"), ("translate", "true"), ("formatName", ""))]
        parts.append((f'--{bnd}\r\nContent-Disposition: form-data; name="file"; filename="base.step"\r\nContent-Type: application/octet-stream\r\n\r\n').encode()
                     + open(os.path.join(HERE, spec["base_step"]), "rb").read() + f"\r\n--{bnd}--\r\n".encode())
        t = call("POST", f"/api/v6/translations/d/{did}/w/{wid}", b"".join(parts), f"multipart/form-data; boundary={bnd}")
        wait(t["id"])
        new = [e for e in studios(did, wid) if e not in before]  # unverified: a STEP import lands in a new Part Studio, as the docs' Parasolid example shows
        if not new:
            fail("the STEP import made no new Part Studio")
        eid = new[0]
    ids = {}
    for f in spec["features"]:
        body = json.loads(re.sub(r"@([A-Za-z0-9_]+)", lambda m: ids[m.group(1)], json.dumps(f["feature"])))
        r = call("POST", f"/api/v9/partstudios/d/{did}/w/{wid}/e/{eid}/features", {"btType": "BTFeatureDefinitionCall-1406", "feature": body})
        st = (r.get("featureState") or {}).get("featureStatus")
        if st != "OK":
            fail(f"feature {f['key']}: status {st}: {json.dumps(r.get('featureState'))[:400]}")
        ids[f["key"]] = r["feature"]["featureId"]
        print(f"  {f['key']}: {ids[f['key']]} OK")
    mp = call("GET", f"/api/v6/partstudios/d/{did}/w/{wid}/e/{eid}/massproperties")
    bodies = mp.get("bodies") or fail(f"no bodies in mass properties: {json.dumps(mp)[:300]}")
    vol = (bodies.get("-all-") or next(iter(bodies.values())))["volume"][0] * 1e9  # m3 -> mm3; unverified: {"bodies": {"-all-": {"volume": [v, lo, hi]}}}
    t = call("POST", f"/api/v6/partstudios/d/{did}/w/{wid}/e/{eid}/translations", {"formatName": "STEP", "storeInDocument": False, "translate": True})
    t = wait(t["id"])
    open(os.path.join(HERE, "rebuilt.step"), "wb").write(call("GET", f"/api/v6/documents/d/{did}/externaldata/{t['resultExternalDataIds'][0]}", raw=True))
    exp = spec["expect"]["volume_mm3"]
    ok = abs(vol / exp - 1) <= 1e-3
    print(f"Onshape volume {vol:.1f} mm3, analysed {exp:.1f} mm3 ({(vol / exp - 1) * 100:+.3f} %): {'MATCH' if ok else 'MISMATCH'}; rebuilt.step written")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
'''


def emit_script(template, data, out):
    os.makedirs(out, exist_ok=True)
    src = template.replace("__TITLE__", data["title"].replace('"', "'")).replace("__DATA__", repr(json.dumps(data)))
    compile(src, "build_part.py", "exec")
    open(os.path.join(out, "build_part.py"), "w", newline="\n", encoding="utf-8").write(src)


def check_aligned(data, need_origin_axes):
    """Fusion, Onshape and SOLIDWORKS sketch on origin planes: normals axis-aligned; pattern axes (and SOLIDWORKS mirrors) through the origin."""
    for nd in data["nodes"]:
        if nd["type"] == "sketch" and axis_of(nd["plane"]["normal"]) is None: raise Unsupported(f"sketch {nd['id']}: normal {nd['plane']['normal']} is not along X, Y or Z")
        if nd["type"] == "mirror" and axis_of(nd["plane"]["normal"]) is None: raise Unsupported(f"mirror {nd['id']}: plane normal is not along X, Y or Z")
        if nd["type"] == "circular_pattern":
            if axis_of(nd["axis"]["dir"]) is None: raise Unsupported(f"pattern {nd['id']}: axis is not along X, Y or Z")
            if any(abs(c) > 1e-9 for c in cross(nd["axis"]["origin"], unit(nd["axis"]["dir"]))): raise Unsupported(f"pattern {nd['id']}: axis does not pass through the origin")
        if need_origin_axes and nd["type"] == "mirror" and abs(dot(nd["plane"]["origin"], unit(nd["plane"]["normal"]))) > 1e-9:
            raise Unsupported(f"mirror {nd['id']}: SolidPilot mirrors only about the origin planes")


def emit_fusion(data, out):
    check_aligned(data, False)
    emit_script(FUSION_PY, data, out)
    readme(out, "Fusion 360", [
        "Run `build_part.py` from Fusion: Utilities > Add-Ins > Scripts and Add-Ins > Scripts > + (add this folder) > Run. "
        "It builds a parametric timeline (sketches on origin planes or offsets of them, extrudes, circular patterns, mirrors), "
        "exports `rebuilt.step` next to itself and shows the volume against the analysed part.",
        "Headless route: Autodesk Platform Services Design Automation for Fusion (Automation API) runs the same script as a "
        "TypeScript/Python work item on a hosted Fusion; wrap `run()` in its script entry point and upload the base STEP with it.",
        "Not run live yet: the API calls follow Autodesk's Fusion API reference but no Fusion install has executed this file. "
        "Unverified: extent sign for Positive/Negative directions, the profile choice (the region with the most loops), and that "
        "a STEP opened with importToNewDocument puts its body in the root component (if it lands in a sub-component, activate it first)."], data)


def emit_freecad(data, out):
    emit_script(FREECAD_PY, data, out)
    lines = ["Run `build_part.py` from FreeCAD (Macro > Macros... > Execute) or headless with `FreeCADCmd build_part.py`. It builds a PartDesign Body, "
             "prints the volume against the analysed part and writes `rebuilt.FCStd` (the feature tree) and `rebuilt.step`. "
             "Headless exit: 0 match, 1 volume mismatch, 2 a feature could not be built (the output names it).",
             "Dimensions to change: in a sketch, d1.. are circle diameters (centres c1_x, c1_y), r1.. arc radii, x1.. and y1.. point positions from the sketch origin; "
             "on a feature, Pad/Pocket Length, Fillet Radius, Chamfer Size and pattern Occurrences. A dimension does not move with another one: change each that depends on it."]
    if any(g["kind"] == "spline" for nd in data["nodes"] if nd["type"] == "sketch" for loop in nd["loops"] for g in loop):
        lines.append("Spline curves are locked in their sketch: their points have no dimensions.")
    if not data["nodes"]:
        lines.append("cad/features.json holds only an imported solid: there are no features or dimensions to edit.")
    readme(out, "FreeCAD", lines, data)


def readme(out, cad, lines, data):
    os.makedirs(out, exist_ok=True)
    base = f"\n- The base body is `{data['base_step']}` (a STEP import; export/ holds the one copy, it is not duplicated per tool), so the rebuild starts from it." if data["base_step"] else ""
    open(os.path.join(out, "README.md"), "w", encoding="utf-8", newline="\n").write(
        f"# {cad} rebuild: {data['title']}\n\n"
        + ("" if lines[0].startswith("No native rebuild") else "- export.py's FreeCAD script is checked in FreeCAD 26.3 against the analysed body. It prints the same volume check for this part.\n" if cad == "FreeCAD"
           else "- export.py's feature graph is checked in SOLIDWORKS 2026 against the analysed body, on Ratchet's test parts. Check the rebuilt volume of this part too.\n" if cad.startswith("SOLIDWORKS")
           else f"- Experimental: export.py generates this rebuild, but it has never been run in {cad}. Check the rebuilt volume before you use it.\n")
        + "\n".join(f"- {l}" for l in lines) + base +
        f"\n- Analysed volume {data['expect']['volume_mm3']:.1f} mm3: a correct rebuild matches it within 0.1 %.\n")


def solidpilot_near(e, nodes):
    """The point SolidPilot knows edge e by: the middle of its chord, or for a full circle the point opposite its start. SOLIDWORKS starts a circle where the
    direction of its axis says (measured in SOLIDWORKS 2026 for extrudes and revolves along +-X, +-Y and +-Z)."""
    if not e.is_closed: return [(a + b) / 2 for a, b in zip(tuple(e.position_at(0)), tuple(e.position_at(1)))]
    if e.geom_type.name != "CIRCLE" or (i := axis_of(tuple(e.normal()))) is None: return list(tuple(e.position_at(0.5)))
    c, r, sks = list(tuple(e.arc_center)), e.radius, {nd["id"]: nd for nd in nodes if nd["type"] == "sketch"}
    on_axis = lambda o: math.dist([v for k, v in enumerate(o) if k != i], [v for k, v in enumerate(c) if k != i]) < 1e-3
    drawn = any(nd["type"] == "extrude" and axis_of(sks[nd["sketch"]]["plane"]["normal"]) == i and any(g["kind"] == "circle" and abs(g["r"] - r) < 1e-3 and on_axis(at(frame(sks[nd["sketch"]]["plane"]), g["center"]))
                for lp in sks[nd["sketch"]]["loops"] for g in lp) for nd in nodes)
    turned = any(nd["type"] == "revolve" and axis_of(nd["axis"]["dir"]) == i and nd["axis"]["dir"][i] > 0 and on_axis(nd["axis"]["origin"]) for nd in nodes)
    k, s = ((2, 1), (2, -1), (0, -1))[i]
    c[k] += r * (-s if turned and not drawn else s)
    return c


def dense(points, least=64):
    """More points on the closed spline through these points: SolidPilot's splines are open, so with few points the ends would bend it off its shape."""
    from build123d import Edge
    if len(points) >= least: return points
    e = Edge.make_spline([(p[0], p[1], 0) for p in points], periodic=True)
    return [[v.X, v.Y] for v in (e.position_at(i / least) for i in range(least))]


def emit_solidworks(data, out, diag, ir):
    """SolidPilot Feature Graph IR (meters). Sketches sit on the origin plane with the same normal (plus offset) and carry the
    IR's frame, so SolidPilot maps (u, v) into whatever frame SOLIDWORKS measures."""
    check_aligned(data, True)
    DATUM = {0: "right", 1: "top", 2: "front"}            # SOLIDWORKS origin planes by normal axis (+X, +Y, +Z)
    AXIS = {0: ["top", "front"], 1: ["front", "right"], 2: ["top", "right"]}  # two origin planes that meet on that axis
    m = lambda v: round(v / 1000, 9)
    nodes, sks, members, notes, picked = [], {}, {}, [], {}
    if any(nd["type"] in ("fillet", "chamfer") for nd in data["nodes"]):
        import recon
        recon.solid(ir, cad=path("cad"), picked=picked)
    def near(nd):
        before = data["nodes"][:next(i for i, x in enumerate(data["nodes"]) if x["id"] == nd["id"])]
        return [{"near": [m(c) for c in solidpilot_near(e, before)]} for e in picked[nd["id"]]]
    def levels(nd):
        """The sketch as sketches SOLIDWORKS can use in one feature each: it takes an outline with holes, but not an island inside a hole."""
        out = {}
        for g in nd["groups"]: out.setdefault(nd["depths"][g[0]], []).extend(nd["loops"][i] for i in g)
        return [{**nd, "id": nd["id"] + (f"_level{k}" if k else ""), "loops": out[d]} for k, d in enumerate(sorted(out))]
    def emit_sketch(nd, axis=None):
        o, x, y, n = frame(nd["plane"]); i = axis_of(n)
        prof = []
        if axis: prof.append({"kind": "line", "x1": m(axis["p0"][0]), "y1": m(axis["p0"][1]), "x2": m(axis["p1"][0]), "y2": m(axis["p1"][1]), "construction": True})
        for loop in nd["loops"]:
            for g in loop:
                k = g["kind"]
                if k == "line": prof.append({"kind": "line", "x1": m(g["p0"][0]), "y1": m(g["p0"][1]), "x2": m(g["p1"][0]), "y2": m(g["p1"][1])})
                elif k == "arc": prof.append({"kind": "arc", "cx": m(g["center"][0]), "cy": m(g["center"][1]), "x1": m(g["p0"][0]), "y1": m(g["p0"][1]),
                                              "x2": m(g["p1"][0]), "y2": m(g["p1"][1]), "dir": 1 if g.get("ccw", True) else -1})
                elif k == "circle": prof.append({"kind": "circle", "cx": m(g["center"][0]), "cy": m(g["center"][1]), "diameter": m(2 * g["r"])})
                else:
                    pts = dense(g["points"]) if g.get("closed") else g["points"]
                    if g.get("closed"): pts = pts + pts[:1]; notes.append(f"sketch {nd['id']}: a closed spline is written open with its first point repeated (SolidPilot splines have no periodic flag), through at least 64 points of the curve")
                    prof.append({"kind": "spline", "points": [m(c) for p in pts for c in p]})
        nodes.append({"id": nd["id"], "type": "sketch", "ref": {"datum": DATUM[i], "offset": m(o[i])},  # origin planes face +X/+Y/+Z
                      "frame": {"origin": [m(c) for c in o], "xdir": x, "ydir": y}, "profile": prof})
    for nd in data["nodes"]:
        t = nd["type"]
        if t == "sketch":
            sks[nd["id"]] = nd
        elif t == "extrude":
            n = frame(sks[nd["sketch"]]["plane"])[3]
            e = {"type": "extrude", "operation": "cut" if nd["op"] == "cut" else "boss"}
            if nd["end"] == "through_all" and nd.get("both"): e.update(end="mid_plane", depth=m(2 * diag))  # through all, both sides
            elif nd["end"] == "through_all": e.update(end="through_all")
            elif nd.get("both"): e.update(end="mid_plane", depth=m(nd["depth"]))
            else: e.update(end="blind", depth=m(nd["depth"]))
            if not nd.get("both") and n[axis_of(n)] < 0: e["reversed"] = True  # the IR normal points against the origin plane's normal
            members[nd["id"]] = []
            for k, sk in enumerate(levels(sks[nd["sketch"]])):
                emit_sketch(sk); i = nd["id"] + (f"_level{k}" if k else "")  # SolidPilot extrude consumes the immediately preceding sketch
                nodes.append({"id": i, "sketch": sk["id"], **e}); members[nd["id"]].append(i)
        elif t == "revolve":
            if nd["op"] == "cut": raise Unsupported(f"revolve {nd['id']}: SolidPilot revolve is boss-only (no revolved cut)")
            a = nd["axis2d"]; members[nd["id"]] = []
            for k, sk in enumerate(levels(sks[nd["sketch"]])):
                emit_sketch(sk, a); i = nd["id"] + (f"_level{k}" if k else "")
                nodes.append({"id": i, "type": "revolve", "sketch": sk["id"], "axis": {"x1": m(a["p0"][0]), "y1": m(a["p0"][1]), "x2": m(a["p1"][0]), "y2": m(a["p1"][1])}})
                members[nd["id"]].append(i)
        elif t == "fillet":
            nodes.append({"id": nd["id"], "type": "fillet", "radius": m(nd["r"]), "edges": near(nd)})
        elif t == "chamfer":
            nodes.append({"id": nd["id"], "type": "chamfer", "chamfer_type": "distance_angle", "distance": m(nd["d"]), "edges": near(nd)})
        elif t == "circular_pattern":
            if any("_level" in i for i in members[nd["seed"]]): raise Unsupported(f"pattern {nd['id']}: its sketch has an island inside a hole, which SOLIDWORKS builds as two features, and SolidPilot patterns one")
            nodes.append({"id": nd["id"], "type": "circular_pattern", "feature": nd["seed"], "axis": {"datums": AXIS[axis_of(nd["axis"]["dir"])]},
                          "count": nd["n"], "angle_deg": 360, "equal_spacing": True})
            members[nd["id"]] = members[nd["seed"]] + [nd["id"]]
        else:
            nodes.append({"id": nd["id"], "type": "mirror", "plane": {"datum": DATUM[axis_of(nd["plane"]["normal"])]}, "features": list(members[nd["seed"]])})
            members[nd["id"]] = members[nd["seed"]] + [nd["id"]]
    os.makedirs(out, exist_ok=True)
    json.dump({"schema_version": "0.7", "units": "meters", "source": "export.py", "nodes": nodes}, open(os.path.join(out, "feature_graph.json"), "w", encoding="utf-8"), indent=1)
    lines = ["SolidPilot is a separate MCP connector (not part of Ratchet) that lets an AI client drive SOLIDWORKS on Windows; this target needs it.",
             "`feature_graph.json` is SolidPilot's Feature Graph IR (meters): submit it with SolidPilot's `submit_feature_graph` / "
             "`rebuild_from_ir` on a PC with SOLIDWORKS and the SolidPilot connector, then export STEP and compare the volume.",
             "Sketches use the origin plane with the same normal (`ref.datum` + `offset`) and carry the IR's `frame`, so SolidPilot "
             "maps the sketch coordinates itself; an IR normal opposite the origin plane's normal sets `reversed` on one-sided extrudes.",
             "A revolve sketch carries its axis as a construction line and the revolve node names the same segment (SolidPilot revolve is boss-only and full-turn here). "
             "Fillet and chamfer edges are `near` points in meters in the IR's model frame (chamfer = equal distance, 45 deg): the middle of the edge's chord, or for a full circle the point opposite its start.",
             "A through-all cut to both sides is written as `mid_plane` with a depth of twice the part diagonal (SolidPilot has no through-all-both)."]
    if data["base_step"]:
        lines.append(f"SolidPilot's IR has no STEP-import node. Workaround: open `{data['base_step']}` in SOLIDWORKS (File > Open, as a part), "
                     "save it, then run the graph on that open part: it holds only the features after the base.")
    if any("_level" in i for ids in members.values() for i in ids):
        lines.append("Clear the selection before you export STEP: SOLIDWORKS writes only the selected body, and the last feature is still selected.")
    readme(out, "SOLIDWORKS (SolidPilot)", lines + sorted(set(notes)), data)


def emit_onshape(data, out):
    """REST payloads for Onshape's addPartStudioFeature (onshape/features.json) and push.py that posts them."""
    check_aligned(data, False)
    PLANES = {2: ("Top", [0, 0, 1], [1, 0, 0], [0, 1, 0]), 1: ("Front", [0, -1, 0], [1, 0, 0], [0, 0, 1]), 0: ("Right", [1, 0, 0], [0, 1, 0], [0, 0, 1])}  # unverified: origin-plane sketch axes
    key = lambda s: re.sub(r"[^A-Za-z0-9_]", "_", s)
    created = lambda k, et="FACE": f'query=qCreatedBy(makeId("@{k}"), EntityType.{et});'
    qlist = lambda pid, qs: {"btType": "BTMParameterQueryList-148", "parameterId": pid, "queries": [{"btType": "BTMIndividualQuery-138", "queryString": qs}]}
    enum = lambda pid, en, v: {"btType": "BTMParameterEnum-145", "parameterId": pid, "enumName": en, "value": v}
    qty = lambda pid, e: {"btType": "BTMParameterQuantity-147", "parameterId": pid, "expression": e}
    boo = lambda pid, v: {"btType": "BTMParameterBoolean-144", "parameterId": pid, "value": v}
    flist = lambda ks: {"btType": "BTMParameterFeatureList-1749", "parameterId": "instanceFunction", "featureIds": ["@" + k for k in ks]}
    feats, made = [], {}
    def add(k, f): feats.append({"key": k, "feature": {"btType": "BTMFeature-134", "name": k, **f}})
    def plane(origin, normal, k):  # (query string, origin-plane axes); an offset plane feature when it does not pass through 0
        name, pn, px, py = PLANES[axis_of(normal)]
        off, q = dot(origin, pn), f'query=qCreatedBy(makeId("{name}"), EntityType.FACE);'
        if abs(off) < 1e-9: return q, (pn, px, py)
        add(k, {"featureType": "cPlane", "parameters": [qlist("entities", q), enum("cplaneType", "CPlaneType", "OFFSET"),
                                                         qty("offset", f"{abs(off):.6g} mm"), boo("oppositeDirection", off < 0)]})
        return created(k), (pn, px, py)
    def sketch(k, q, axes, segs_of, fr, axis=None):
        pn, px, py = axes
        two = lambda uv: [dot(at(fr, uv), px) / 1000, dot(at(fr, uv), py) / 1000]  # meters in the origin plane's sketch axes
        flip = dot(pn, fr[3]) < 0
        ents, cons = [], []
        for li, loop in enumerate(segs_of):
            ends = []
            for si, g in enumerate(loop):
                e, kd = f"l{li}s{si}", g["kind"]
                if kd == "line":
                    a, b = two(g["p0"]), two(g["p1"]); L = math.hypot(b[0] - a[0], b[1] - a[1])
                    ents.append({"btType": "BTMSketchCurveSegment-155", "entityId": e, "startPointId": e + ".start", "endPointId": e + ".end", "startParam": 0, "endParam": L,
                                 "geometry": {"btType": "BTCurveGeometryLine-117", "pntX": a[0], "pntY": a[1], "dirX": (b[0] - a[0]) / L, "dirY": (b[1] - a[1]) / L}})
                    ends.append((e + ".start", e + ".end"))
                elif kd == "arc":
                    c, a, b = two(g["center"]), two(g["p0"]), two(g["p1"])
                    ccw = g.get("ccw", True) != flip
                    if not ccw: a, b = b, a  # Onshape arcs run counter-clockwise from startParam to endParam
                    t0, t1 = math.atan2(a[1] - c[1], a[0] - c[0]), math.atan2(b[1] - c[1], b[0] - c[0])
                    while t1 <= t0: t1 += 2 * math.pi
                    ents.append({"btType": "BTMSketchCurveSegment-155", "entityId": e, "startPointId": e + ".start", "endPointId": e + ".end", "centerId": e + ".center",
                                 "startParam": t0, "endParam": t1, "geometry": {"btType": "BTCurveGeometryCircle-115", "radius": math.hypot(a[0] - c[0], a[1] - c[1]),
                                                                                 "xCenter": c[0], "yCenter": c[1], "xDir": 1, "yDir": 0, "clockwise": False}})
                    ends.append((e + ".start", e + ".end") if ccw else (e + ".end", e + ".start"))
                elif kd == "circle":
                    c = two(g["center"])
                    ents.append({"btType": "BTMSketchCurve-4", "entityId": e, "centerId": e + ".center",
                                 "geometry": {"btType": "BTCurveGeometryCircle-115", "radius": g["r"] / 1000, "xCenter": c[0], "yCenter": c[1], "xDir": 1, "yDir": 0, "clockwise": False}})
                else:
                    geo = {"btType": "BTCurveGeometryInterpolatedSpline-116", "isPeriodic": bool(g.get("closed")), "interpolationPoints": [v for p in g["points"] for v in two(p)]}
                    if g.get("closed"): ents.append({"btType": "BTMSketchCurve-4", "entityId": e, "geometry": geo})
                    else:
                        ents.append({"btType": "BTMSketchCurveSegment-155", "entityId": e, "startPointId": e + ".start", "endPointId": e + ".end", "startParam": 0, "endParam": 1, "geometry": geo})
                        ends.append((e + ".start", e + ".end"))
            for ci, ((_, pe), (ns, _)) in enumerate(zip(ends, ends[1:] + ends[:1]) if len(ends) > 1 else []):
                cons.append({"btType": "BTMSketchConstraint-2", "constraintType": "COINCIDENT", "entityId": f"l{li}c{ci}",
                             "parameters": [{"btType": "BTMParameterString-149", "parameterId": "localFirst", "value": pe},
                                            {"btType": "BTMParameterString-149", "parameterId": "localSecond", "value": ns}]})
        if axis:  # construction line the revolve turns about; unverified: isConstruction on a segment
            a, b = two(axis["p0"]), two(axis["p1"]); L = math.hypot(b[0] - a[0], b[1] - a[1])
            ents.append({"btType": "BTMSketchCurveSegment-155", "entityId": "axis", "startPointId": "axis.start", "endPointId": "axis.end", "startParam": 0, "endParam": L, "isConstruction": True,
                         "geometry": {"btType": "BTCurveGeometryLine-117", "pntX": a[0], "pntY": a[1], "dirX": (b[0] - a[0]) / L, "dirY": (b[1] - a[1]) / L}})
        feats.append({"key": k, "feature": {"btType": "BTMSketch-151", "featureType": "newSketch", "name": k,
                                            "parameters": [qlist("sketchPlane", q)], "entities": ents, "constraints": cons}})
    sks = {}
    for nd in data["nodes"]:
        t, k = nd["type"], key(nd["id"])
        if t == "sketch": sks[nd["id"]] = nd
        elif t in ("extrude", "revolve"):
            s = sks[nd["sketch"]]; fr = frame(s["plane"])
            q, axes = plane(s["plane"]["origin"], s["plane"]["normal"], key(s["id"]) + "_plane")
            made[nd["id"]] = []
            for gi, grp in enumerate(s["groups"]):  # one sketch + feature per even-odd group, so qSketchRegion(.., true) is the region with its holes
                sk, ek = f"{key(s['id'])}_{gi}", f"{k}_{gi}" if len(s["groups"]) > 1 else k
                sketch(sk, q, axes, [s["loops"][i] for i in grp], fr, nd["axis2d"] if t == "revolve" else None)
                op = "ADD" if nd["op"] == "new" and gi else {"new": "NEW", "cut": "REMOVE", "add": "ADD"}[nd["op"]]
                prm = [enum("bodyType", "ExtendedToolBodyType", "SOLID"), enum("operationType", "NewBodyOperationType", op),
                       qlist("entities", f'query=qSketchRegion(makeId("@{sk}"), true);')]
                if t == "revolve": prm += [qlist("axis", f'query=sketchEntityQuery(makeId("@{sk}"), EntityType.EDGE, "axis");'), enum("revolveType", "RevolveType", "FULL")]
                else:
                    prm += [enum("endBound", "BoundingType", "THROUGH_ALL" if nd["end"] == "through_all" else "BLIND"),
                            boo("symmetric", bool(nd.get("both"))), boo("oppositeDirection", not nd.get("both") and dot(axes[0], fr[3]) < 0)]
                    if nd["end"] == "blind": prm.append(qty("depth", f"{nd['depth']:.6g} mm"))
                add(ek, {"featureType": t, "parameters": prm}); made[nd["id"]].append(ek)
        elif t in ("fillet", "chamfer"):  # unverified: qClosestTo on the solid's edges, one query per point
            ents = {"btType": "BTMParameterQueryList-148", "parameterId": "entities", "queries": [
                {"btType": "BTMIndividualQuery-138", "queryString": "query=qClosestTo(qOwnedByBody(qBodyType(qEverything(EntityType.BODY), BodyType.SOLID), EntityType.EDGE), "
                                                                    f"vector({p[0]:.9g}, {p[1]:.9g}, {p[2]:.9g}) * millimeter);"} for p in nd["edges"]]}
            add(k, {"featureType": t, "parameters": [ents, qty("radius", f"{nd['r']:.6g} mm")] if t == "fillet" else
                    [ents, enum("chamferType", "ChamferType", "EQUAL_OFFSET"), qty("width", f"{nd['d']:.6g} mm")]})
        elif t == "circular_pattern":
            d = unit(nd["axis"]["dir"]); i = axis_of(d)
            pi = 2 if i != 2 else 1  # an origin plane that contains the axis: Top for X/Y axes, Front for Z
            name, pn, px, py = PLANES[pi]
            ak = k + "_axis"
            feats.append({"key": ak, "feature": {"btType": "BTMSketch-151", "featureType": "newSketch", "name": ak,
                          "parameters": [qlist("sketchPlane", f'query=qCreatedBy(makeId("{name}"), EntityType.FACE);')], "constraints": [],
                          "entities": [{"btType": "BTMSketchCurveSegment-155", "entityId": "axis", "startPointId": "axis.start", "endPointId": "axis.end",
                                        "startParam": 0, "endParam": 0.01, "geometry": {"btType": "BTCurveGeometryLine-117", "pntX": 0, "pntY": 0, "dirX": dot(d, px), "dirY": dot(d, py)}}]}})
            add(k, {"featureType": "circularPattern", "parameters": [enum("patternType", "PatternType", "FEATURE"), flist(made[nd["seed"]]),
                     qlist("axis", created(ak, "EDGE")), qty("angle", "360 deg"), qty("instanceCount", str(nd["n"])), boo("equalSpace", True)]})
            made[nd["id"]] = made[nd["seed"]] + [k]
        else:
            q, _ = plane(nd["plane"]["origin"], nd["plane"]["normal"], k + "_plane")
            add(k, {"featureType": "mirror", "parameters": [enum("patternType", "MirrorType", "FEATURE"), flist(made[nd["seed"]]), qlist("mirrorPlane", q)]})
            made[nd["id"]] = made[nd["seed"]] + [k]
    os.makedirs(out, exist_ok=True)
    json.dump({"title": data["title"], "base_step": data["base_step"], "expect": data["expect"], "features": feats},
              open(os.path.join(out, "features.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(out, "push.py"), "w", newline="\n", encoding="utf-8").write(PUSH_PY)
    readme(out, "Onshape", [
        "`features.json` holds the Part Studio features in order as addPartStudioFeature bodies (BTMSketch-151 sketches, BTMFeature-134 "
        "cPlane/extrude/revolve/fillet/chamfer/circularPattern/mirror). `@key` strings stand for the featureId of an earlier entry; push.py fills them in.",
        "`ONSHAPE_ACCESS_KEY=... ONSHAPE_SECRET_KEY=... python push.py` (stdlib only, API keys from the Onshape Developer Portal) creates a "
        "document, imports the base STEP (`base_step`, relative to this folder) when there is one, adds the features, exports the Part Studio as `rebuilt.step` and prints its volume "
        "against the analysed one (exit 0 match, 1 mismatch, 2 API error).",
        "Not run live yet (no key here). Endpoints and payload shapes follow onshape-public.github.io (Features, Import & Export, API Keys) "
        "and the FeatureScript std library parameter names; the unverified parts are marked in push.py and here: origin-plane sketch axes "
        "(Top x=X y=Y, Front x=X y=Z, Right x=Y y=Z), line/arc startParam/endParam meaning, interpolated-spline fields, qCreatedBy on "
        "REST featureIds, the pattern axis as a sketch line edge, the revolve axis as a sketch construction line (isConstruction, sketchEntityQuery), fillet/chamfer edges by qClosestTo, and finding the Part Studio a STEP import creates."], data)


def manifest(out):
    files = []
    for root, _, fs in os.walk(out):
        for f in sorted(fs):
            fp = os.path.join(root, f); rel = os.path.relpath(fp, out).replace("\\", "/")
            if rel != "manifest.json":
                files.append({"path": rel, "bytes": os.path.getsize(fp), "sha256": hashlib.sha256(open(fp, "rb").read()).hexdigest()})
    json.dump({"part": os.path.basename(os.path.abspath(P)), "files": sorted(files, key=lambda x: x["path"])}, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), indent=1)
    return files


def report(chk, files):
    ir = chk.get("ir_rebuild")
    lines = ["## Export", ""]
    if ir:
        lines += [f"IR rebuild (build123d from cad/features.json) vs analysed cad/part.step: volume {ir['volume_mm3']:.6g} mm3 "
                  f"({ir['d_volume_pct']:+.4f} %), bbox within {ir['d_bbox_mm']:.4f} mm: **{'match' if ir['match'] else 'MISMATCH'}**. "
                  "Volumes are from a 0.01 mm triangulation.", ""]
    else:
        an = chk.get("analysed", {})
        lines += [f"Neutral export from cad/part.step only (no `cad/features.json`; IR rebuild check and native rebuilds skipped): "
                  f"analysed volume {an.get('volume_mm3', 0):.6g} mm3 (0.01 mm triangulation).", ""]
    if chk.get("analysed", {}).get("warning"): lines += [f"**Warning:** {chk['analysed']['warning']}.", ""]
    if chk.get("dxf") and not chk["dxf"]["prismatic"]: lines += ["part.dxf is the mid-thickness section; the part is not a pure prism "
                                                                  "(e.g. chamfered teeth), so those edges are a second operation.", ""]
    lines += [
             "| File | Bytes | Re-import volume (mm3) | d volume % | d bbox (mm) | Match |", "|---|---|---|---|---|---|"]
    size = {f["path"]: f["bytes"] for f in files}
    for k, c in chk.items():
        if k in ("ir_rebuild", "native", "analysed") or "file" not in c: continue
        if k == "dxf":
            lines.append(f"| {c['file']} | {size.get(c['file'], '')} | {c['loops']['OUTER']} outer + {c['loops']['CUTOUT']} cutout loops, "
                         f"area {c['area_mm2']:.6g} mm2 | {100 * (c['area_mm2'] / c['section_area_mm2'] - 1):+.4f} (area) | {c['d_bbox_mm']:.4f} | {'yes' if c['match'] else 'NO'} |")
        else:
            lines.append(f"| {c['file']} | {size.get(c['file'], '')} | {c['volume_mm3']:.6g} | {c['d_volume_pct']:+.4f} | {c['d_bbox_mm']:.4f} | {'yes' if c['match'] else 'NO'} |")
    nat = chk.get("native", {})
    lines += ["", "Native rebuilds: " + ("; ".join(f"{k} {v}" for k, v in nat.items()) if nat else "none requested") + "."]
    return "\n".join(lines)


def main():
    if not P or not os.path.isdir(P): sys.exit("usage: python export.py <part_dir> [neutral fusion onshape solidworks freecad]")
    targets = sys.argv[2:] or ["neutral"]  # native rebuilds only when asked for
    if set(targets) - set(TARGETS): die(5, f"unknown target(s) {sorted(set(targets) - set(TARGETS))}: use {', '.join(TARGETS)}")
    if not os.path.isfile(path("cad", "part.step")): die(5, "cad/part.step missing: run the engine first")
    ir, feat_path = None, path("cad", "features.json")
    if os.path.exists(feat_path):
        try: ir = json.load(open(feat_path, encoding="utf-8"))
        except (OSError, ValueError) as e: die(5, f"cad/features.json unreadable: {e}")
        try: validate(ir)
        except Bad as e: die(5, f"invalid cad/features.json: {e}")
        except Exception as e: die(5, f"invalid cad/features.json: {type(e).__name__}: {e}")  # a malformed IR (wrong JSON types) is exit 5, not an uncaught exit 1
    elif "neutral" not in targets:
        die(5, "cad/features.json missing: needed for native rebuilds (use target 'neutral' for STEP/IGES/STL/3MF/BREP)")
    brief = {}
    try: brief = json.load(open(path("brief.json"), encoding="utf-8"))
    except (OSError, ValueError): pass
    if not isinstance(brief, dict): brief = {}  # a brief that is not a JSON object is ignored, as an unreadable one is
    title = brief.get("title") if isinstance(brief.get("title"), str) and brief["title"] else os.path.basename(os.path.abspath(P))
    out = path("export")
    try:
        import cadload; cadload.kernel()
        from build123d import import_step
        ref = import_step(path("cad", "part.step"))
        ref_props = props(ref.wrapped)
        vb = ref.volume  # OCC's B-rep integral (unreliable on periodic B-spline cutouts; props.json uses the 0.01 mm triangulation)
        chk_analysed = {"volume_mm3": round(ref_props[0], 4), "volume_brep_mm3": round(vb, 4), "bbox": [[round(c, 5) + 0.0 for c in p_] for p_ in ref_props[1]]}  # rounded like compare() and inspect_part: no -3.3e-15
        # when the two volumes disagree, say which one is right and why; the triangulation's own error bound is area x chord tolerance
        tb_ = area_of(ref.wrapped) * MESH_TOL / ref_props[0] if ref_props[0] > 0 else None
        if abs(vb / ref_props[0] - 1) > max(VOL_TOL, tb_ or 0):
            chk_analysed["volume_note"] = (f"volume_mm3 is the part's volume: the closed {MESH_TOL} mm triangulation of cad/part.step (error bound about {100 * tb_:.2g} %). "
                                           f"volume_brep_mm3 is OCC's B-rep integral, {100 * (vb / ref_props[0] - 1):+.1f} % off: it drifts on spline faces (periodic B-spline cutouts), so it is not used")
        pj = None
        if os.path.isfile(path("cad", "props.json")):
            try: pj = json.load(open(path("cad", "props.json"), encoding="utf-8"))
            except (OSError, ValueError): pass
        vp = pj.get("volume_mm3") if isinstance(pj, dict) else None
        if vp and abs(vp / ref_props[0] - 1) > VOL_TOL:  # one volume for the built part: props.json (mass shown) takes the STEP's triangulated volume, mass scaled with it
            chk_analysed["props_volume_before_mm3"] = round(vp, 4)
            pj["volume_mm3"] = round(ref_props[0], 4)
            if pj.get("mass_kg"): pj["mass_kg"] = pj["mass_kg"] * ref_props[0] / vp
            json.dump(pj, open(path("cad", "props.json"), "w", encoding="utf-8"), indent=2)
            chk_analysed["warning"] = (f"cad/props.json volume was {vp:.6g} mm3, {100 * (vp / ref_props[0] - 1):+.2f} % off cad/part.step's "
                                       f"triangulated volume: refreshed to {ref_props[0]:.6g} mm3 (mass scaled to match)")
            log(chk_analysed["warning"])
        elif abs(vb / ref_props[0] - 1) > VOL_TOL:
            log(f"note: volume is the triangulated one ({ref_props[0]:.6g} mm3); OCC's B-rep integral ({vb:.6g} mm3, {100 * (vb / ref_props[0] - 1):+.1f} %) drifts on spline faces and is not used")  # one volume shown; say why
        os.makedirs(out, exist_ok=True)
        if set(targets) == set(TARGETS): shutil.rmtree(out); os.makedirs(out)
        for f in list(os.scandir(out)):  # files of an earlier geometry go, also those this run does not write again
            if f.stat().st_mtime < os.path.getmtime(path("cad", "part.step")): (shutil.rmtree if f.is_dir() else os.remove)(f.path)
        chk = {}
        if os.path.isfile(os.path.join(out, "check.json")):
            try: chk = json.load(open(os.path.join(out, "check.json"), encoding="utf-8"))
            except ValueError: chk = {}
        chk["analysed"] = chk_analysed
        if ir is not None:
            import recon  # the engine's build path: its cut retry (seam fuzzy cut) is what made cad/part.step, so the IR check must rebuild the same way
            try: chk["ir_rebuild"] = compare(props(recon.solid(ir, cad=path("cad")).wrapped), ref_props)
            except (Bad, ValueError) as e: die(5, f"invalid cad/features.json: {e}")
            log(f"IR rebuild of cad/features.json vs cad/part.step: volume {chk['ir_rebuild']['d_volume_pct']:+.4f} %, bbox {chk['ir_rebuild']['d_bbox_mm']:.4f} mm, "
                + ("match" if chk["ir_rebuild"]["match"] else "MISMATCH"))
        else:
            chk.pop("ir_rebuild", None)
            log("cad/features.json missing: writing neutral files from cad/part.step only; skipping IR rebuild check and native rebuilds")
        if "neutral" in targets:
            chk.update(write_neutral(ref, out, ref_props))
            chk.pop("dxf", None)
            if os.path.exists(os.path.join(out, "part.dxf")): os.remove(os.path.join(out, "part.dxf"))
            d = None
            ir_ok = ir is not None and chk["ir_rebuild"]["match"]  # a features.json that does not rebuild the analysed body is not shipped (it describes a different part)
            if ir_ok:
                recon = {}
                try: recon = json.load(open(path("recon.json"), encoding="utf-8"))
                except (OSError, ValueError): pass
                d = write_dxf(ref, ir, out, ref_props[0], recon.get("mode") == "profile_2d")
                if d: chk["dxf"] = d
                shutil.copy(feat_path, os.path.join(out, "features.json"))
            elif os.path.exists(os.path.join(out, "features.json")):
                os.remove(os.path.join(out, "features.json"))
            log("neutral files: " + ", ".join(f"{k} {'ok' if c['match'] else 'MISMATCH'}" for k, c in chk.items() if k not in ("ir_rebuild", "native", "analysed") and "file" in c)
                + ("" if d else " (no DXF: no cad/features.json)" if ir is None else " (no features.json or DXF shipped: the IR does not rebuild cad/part.step)" if not ir_ok else " (no DXF: not a 2D profile of the first sketch plane)"))
        native = chk.setdefault("native", {})
        for t in (NATIVE if ir is None else (t for t in NATIVE if t in targets)):
            if os.path.isdir(os.path.join(out, t)): shutil.rmtree(os.path.join(out, t))
        if ir is None:
            for t in NATIVE:
                if t in targets or t in native: native[t] = "skipped: cad/features.json missing (no feature history to rebuild; open part.step, one imported solid)"
            if any(t in targets for t in NATIVE):
                log("native rebuilds: " + "; ".join(f"{k} {v}" for k, v in native.items()))
        elif chk["ir_rebuild"]["match"]:
            data = native_data(ir, ref_props, title)
            if not os.path.isfile(os.path.join(out, "part.step")): shutil.copy(path("cad", "part.step"), os.path.join(out, "part.step"))  # the one STEP the tool folders point at
            if data["base_step"] == "../base.step": write_base(path(data["base_src"]), os.path.join(out, "base.step"))  # a base other than the analysed body
            bb = ref_props[1]; diag = math.dist(bb[0], bb[1]) + max(math.hypot(*c) for c in bb)
            emit = {"fusion": lambda: emit_fusion(data, os.path.join(out, "fusion")), "freecad": lambda: emit_freecad(data, os.path.join(out, "freecad")),
                    "solidworks": lambda: emit_solidworks(data, os.path.join(out, "solidworks"), diag, ir), "onshape": lambda: emit_onshape(data, os.path.join(out, "onshape"))}
            for t in (t for t in NATIVE if t in targets):
                try:
                    emit[t](); native[t] = "written (the script prints its own volume check)" if t == "freecad" else "written (compare the rebuilt volume)" if t == "solidworks" else "written (experimental: never run in the CAD program)"
                except Unsupported as e:
                    native[t] = f"skipped: {e}"
                    readme(os.path.join(out, t), t, [f"No native rebuild: {e}. Open `../part.step` instead (a dumb solid)."], data)
            log("native rebuilds: " + "; ".join(f"{k} {v}" for k, v in native.items()))
        else:
            for t in (t for t in NATIVE if t in targets): native[t] = "not written: the IR does not rebuild the analysed body"
        json.dump(chk, open(os.path.join(out, "check.json"), "w", encoding="utf-8"), indent=1)
        files = manifest(out)
        splice_report(path("report.md"), "export", report(chk, files))
    except SystemExit: raise
    except Exception as e:
        traceback.print_exc()
        die(2, f"export failed: {type(e).__name__}: {e}")
    bad = [k for k, c in chk.items() if k not in ("ir_rebuild", "native", "analysed") and "file" in c and not c["match"]]
    if ir is not None and not chk["ir_rebuild"]["match"]:
        die(1, f"cad/features.json rebuild does not match cad/part.step (volume {chk['ir_rebuild']['d_volume_pct']:+.4f} % off, bbox {chk['ir_rebuild']['d_bbox_mm']:.4f} mm): no native rebuild written, cad/features.json not shipped in export/")
    if bad:  # a neutral file off the analysed body is a warning on that file (exit 1: the files are written, check.json says which), not a tool failure
        die(1, "warning: re-imported files do not match the analysed body: " + ", ".join(f"{k} ({chk[k]['d_volume_pct']:+.3f} % volume, bbox {chk[k]['d_bbox_mm']:.4f} mm)" for k in bad)
            + "; use part.step (the analysed body) for manufacture")
    log(f"export/ written: {len(files) + 1} files (manifest.json included)")


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr): _s.reconfigure(encoding="utf-8", errors="replace")  # UTF-8 stdout whatever the Windows code page
    main()
