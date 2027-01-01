"""Direct edits of an uploaded STEP part: a flat face pushed or pulled, the diameter of a round hole, the radius of a rounded edge (CONTRACT.md, "STEP edits").

An edited part keeps its upload (inputs/part.step). Its cad/part.py is written here: DIMS with one dimension per edit, EDITS saying which face of the
upload each one works on, and one call of build(). So the page, the MCP tools, Undo and size.py treat an edit as they treat any other dimension.

What an edit does to the shape:
  push   the face moves along its normal. Neighbours at a right angle to it get longer or shorter; rounded, chamfered and sloping ones next to it
         move along as they are, up to the first right-angled one. The volume changes by exactly (area seen along the normal) x (distance).
  hole   the hole is made again at another diameter: a countersink, an edge rounding and a flat bottom keep their width, a drill point keeps its angle.
  round  the edge is rounded again at another radius: the rounding is taken away until its two neighbours meet in a sharp edge, and that edge is rounded anew.
An edit changes sizes and nothing else. One that would remove a face, cut one in two, break the solid or make a second one is refused (export.Bad, one sentence).

Every edit names its face by the upload's own face order, and the faces are followed through the edits by the CAD kernel's history, so an earlier edit
that moves a later edit's face does not confuse them. The CAD kernel is imported on first use: the servers import this module for its texts only."""
import ast, json, math, os

HEAD = "# Written by Ratchet (stepedit.py): the uploaded STEP file inputs/part.step with direct edits. One dimension per edit; at its default the part is as uploaded.\n"
TAIL = """P = {d["name"]: d["value"] for d in DIMS}
if os.path.exists("params.json"): P.update(json.load(open("params.json")))
part = stepedit.build("../inputs/part.step", EDITS, P)
"""
ANG = 1e-4  # sine of the angle below which two directions count as parallel


# ---------------------------------------------------------------- the text of an edited part's cad/part.py
def is_edit(src): return src.startswith(HEAD)


def source(D, E):
    """cad/part.py for the dimensions D and the edits E (same order)."""
    rows = lambda n, L: f"{n} = [\n" + "".join(f"    {json.dumps(x, ensure_ascii=False)},\n" for x in L) + "]\n"
    return HEAD + "import json, os\nimport stepedit\n" + rows("DIMS", D) + rows("EDITS", E) + TAIL


def edits(pd):
    """The direct edits of the part in words ("Face 6 moved by 2 mm"), for a text that says they go; [] when it has none."""
    import dims
    try: src = open(os.path.join(pd, "cad", "part.py"), encoding="utf-8").read()
    except OSError: return []
    V = dims.params(pd); return [f"{d['label']} {V.get(d['name'], d['value']):.6g} mm" for d in parsed(src)[0]] if is_edit(src) else []


def parsed(src):
    """(DIMS, EDITS) of such a file; ([], []) for the stand-in of a plain upload."""
    v = {t.id: ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name) and t.id in ("DIMS", "EDITS")}
    return v.get("DIMS", []), v.get("EDITS", [])


# ---------------------------------------------------------------- small geometry
def bad(t):
    import export
    return export.Bad(t)


def parts_of(shape, what, cast=None):
    from OCP.TopExp import TopExp
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as Map
    m = Map(); TopExp.MapShapes_s(shape, what, m); return [cast(m.FindKey(i)) if cast else m.FindKey(i) for i in range(1, m.Extent() + 1)]


def faces_of(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS
    return parts_of(shape, TopAbs_FACE, TopoDS.Face)


def edges_of(shape):
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS
    return parts_of(shape, TopAbs_EDGE, TopoDS.Edge)


def solids_of(shape):
    from OCP.TopAbs import TopAbs_SOLID
    return parts_of(shape, TopAbs_SOLID)


def kind(f):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    return BRepAdaptor_Surface(f).GetType().name.removeprefix("GeomAbs_")


def area_centre(f):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps(); BRepGProp.SurfaceProperties_s(f, g); c = g.CentreOfMass(); return g.Mass(), (c.X(), c.Y(), c.Z())


def volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps(); BRepGProp.VolumeProperties_s(shape, g); return g.Mass()


def diagonal(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box(); BRepBndLib.Add_s(shape, b); return math.sqrt(b.SquareExtent())


def normal_at(f, u, v):
    """The face's outward normal at (u, v), None where the surface has none (the tip of a cone)."""
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.gp import gp_Pnt, gp_Vec
    p, n = gp_Pnt(), gp_Vec(); BRepGProp_Face(f).Normal(u, v, p, n)
    return n.Normalized() if n.Magnitude() > 1e-12 else None


def samples(f, k=5):
    from OCP.BRepTools import BRepTools
    u0, u1, v0, v1 = BRepTools.UVBounds_s(f)
    return [n for i in range(k) for j in range(k) if (n := normal_at(f, u0 + (u1 - u0) * (i + .5) / k, v0 + (v1 - v0) * (j + .5) / k))]


def along(e, f, k=5):
    """The outward normals of face f at points along its edge e."""
    from OCP.BRep import BRep_Tool
    c = BRep_Tool.CurveOnSurface_s(e, f, 0.0, 0.0)
    a, b = BRep_Tool.Range_s(e); out = []
    for i in range(k):
        q = c.Value(a + (b - a) * (i + .5) / k)
        if n := normal_at(f, q.X(), q.Y()): out.append(n)
    return out


def neighbours(solid):
    """{edge: the faces on it} of a solid, as a function of an edge."""
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as Map
    m = Map(); TopExp.MapShapesAndAncestors_s(solid, TopAbs_EDGE, TopAbs_FACE, m)
    return lambda e: [TopoDS.Face(x) for x in m.FindFromKey(e)]


def has(L, s): return any(x.IsSame(s) for x in L)


# ---------------------------------------------------------------- the shape and its faces
class Model:
    """The part while it is edited: `solids` as they are now, `at` {the upload's face number: that face now}, `names` {face number: what messages call it}."""
    def __init__(self, shape):
        self.solids = solids_of(shape); self.diag = diagonal(shape); self.names = {}
        if not self.solids: raise bad("The uploaded STEP file holds no solid body, so its faces cannot be changed.")
        self.at = dict(enumerate(f for s in self.solids for f in faces_of(s)))

    def copy(self):
        m = object.__new__(Model); m.solids, m.at, m.diag, m.names = list(self.solids), dict(self.at), self.diag, self.names; return m

    def owner(self, f): return next(i for i, s in enumerate(self.solids) if has(faces_of(s), f))

    def label(self, k): return self.names.get(k) or "another face"

    def fresh(self, i):
        """Solid i becomes a copy that shares nothing with the shape it came from: what the edits write into edges and faces stays in this model."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
        old = faces_of(self.solids[i]); self.solids[i] = solids_of(BRepBuilderAPI_Copy(self.solids[i], True, False).Shape())[0]; new = faces_of(self.solids[i])
        self.at.update({k: new[j] for k, f in self.at.items() for j, x in enumerate(old) if x.IsSame(f)})

    def put(self, i, solid, at):
        """The edited solid i with its faces `at`, once it is a sound solid with exactly the faces of before."""
        from OCP.BRepCheck import BRepCheck_Analyzer
        G = faces_of(solid)
        for k, f in at.items():
            if not has(G, f): raise bad(f"{self.label(k)} would disappear")
        if len(G) != len(at): raise bad("a face would be cut in two or a new one would appear")
        if not BRepCheck_Analyzer(solid).IsValid(): raise bad("the solid would be broken")
        self.solids[i] = solid; self.at.update(at)

    def mine(self, i): F = faces_of(self.solids[i]); return [k for k, f in self.at.items() if has(F, f)]


class Swap:
    """A solid with some vertices, edges and faces exchanged and everything else, the order of the faces included, as it was."""
    def __init__(self, solid):
        from OCP.TopExp import TopExp
        from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as Map
        self.solid = solid; self.m = Map(); self.new = {}; TopExp.MapShapes_s(solid, self.m)

    def set(self, s, t):
        """t takes the place of s; both are given as if s pointed forward."""
        from OCP.TopAbs import TopAbs_FORWARD
        self.new[self.m.FindIndex(s)] = t.Oriented(TopAbs_FORWARD)

    def get(self, s):
        """What stands in for s, pointing as s does."""
        from OCP.BRep import BRep_Builder
        from OCP.TopAbs import TopAbs_FORWARD
        from OCP.TopoDS import TopoDS_Iterator
        j = self.m.FindIndex(s)
        if j not in self.new:
            kids = []; it = TopoDS_Iterator(s.Oriented(TopAbs_FORWARD))
            while it.More(): kids.append(it.Value()); it.Next()
            now = [self.get(k) for k in kids]; t = s.Oriented(TopAbs_FORWARD)
            if any(not a.IsSame(b) for a, b in zip(kids, now)):
                t = t.EmptyCopied(); B = BRep_Builder()
                for k in now: B.Add(t, k)
                t.Closed(s.Closed())
            self.new[j] = t
        return self.new[j].Oriented(s.Orientation())

    def face(self, f, surface):
        """Face f on another surface, its edges exchanged."""
        from OCP.BRep import BRep_Builder, BRep_Tool
        from OCP.TopAbs import TopAbs_FORWARD
        from OCP.TopLoc import TopLoc_Location
        from OCP.TopoDS import TopoDS_Face, TopoDS_Iterator
        t = TopoDS_Face(); B = BRep_Builder(); B.MakeFace(t, surface, TopLoc_Location(), BRep_Tool.Tolerance_s(f)); it = TopoDS_Iterator(f.Oriented(TopAbs_FORWARD))
        while it.More(): B.Add(t, self.get(it.Value())); it.Next()
        self.set(f, t)


def fwd(s):
    from OCP.TopAbs import TopAbs_FORWARD
    from OCP.TopoDS import TopoDS
    t = s.Oriented(TopAbs_FORWARD); return TopoDS.Edge(t) if t.ShapeType().name == "TopAbs_EDGE" else TopoDS.Face(t)


def ends(e):
    from OCP.TopExp import TopExp
    return TopExp.FirstVertex_s(fwd(e)), TopExp.LastVertex_s(fwd(e))


def edge_with(t, a, b, va, vb):
    """The bare edge t between the parameters a and b and the vertices va and vb."""
    from OCP.BRep import BRep_Builder
    from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
    B = BRep_Builder(); B.Add(t, va.Oriented(TopAbs_FORWARD)); B.Add(t, vb.Oriented(TopAbs_REVERSED)); B.Range(t, a, b); t.Closed(va.IsSame(vb)); return t


def lined(c, a, b):
    """2D curve c, drawn between a and b, as a true line when it is one: a spline ends where the old edge ended."""
    from OCP.Geom2d import Geom2d_Line
    from OCP.gp import gp_Dir2d, gp_Vec2d
    p = c.Value(a); w = gp_Vec2d(p, c.Value(b)); L = w.Magnitude() / (b - a)
    return Geom2d_Line(p.Translated(w.Multiplied(-a / (b - a))), gp_Dir2d(w)) if abs(L - 1) < 1e-6 and c.Value((a + b) / 2).Distance(p.Translated(w.Multiplied(.5))) < 1e-7 * (b - a) else c


def straight(t, e, faces):
    """Edge t, a longer copy of the straight edge e, gets true lines on its curved faces."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    for h in faces:
        if kind(h) != "Plane": BRep_Builder().UpdateEdge(t, *(lined(*curve_on(x, h)) for x in ((e, e.Reversed()) if BRep_Tool.IsClosed_s(e, h) else (e,))), fwd(h), BRep_Tool.Tolerance_s(e))


def trimmed(W, e, eps, faces):
    """Straight edge e, on these faces, between the new places of its two vertices; None when they no longer lie on its line, in its direction."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.ElCLib import ElCLib
    from OCP.TopoDS import TopoDS
    e = fwd(e); c = BRepAdaptor_Curve(e)
    if BRep_Tool.Degenerated_s(e) or c.GetType().name != "GeomAbs_Line": return None
    L = c.Line(); V = [W.get(v) for v in ends(e)]; P = [BRep_Tool.Pnt_s(TopoDS.Vertex(v)) for v in V]; a, b = (ElCLib.Parameter_s(L, p) for p in P)
    if b - a < eps or any(L.Distance(p) > 1e-6 + eps * 1e-2 for p in P): return None
    t = TopoDS.Edge(e.EmptyCopied()); straight(t, e, faces); return edge_with(t, a, b, *V)


def vertices_of(shape):
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopoDS import TopoDS
    return parts_of(shape, TopAbs_VERTEX, TopoDS.Vertex)


def common(a, b):
    """Volume that two solids share."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    op = BRepAlgoAPI_Common(a, b)
    if not op.IsDone(): raise bad("the CAD kernel could not check the space around it")
    return volume(op.Shape())


# ---------------------------------------------------------------- push or pull
def push_group(M, k):
    """(solid number, the outward normal, the faces that move with face k)."""
    from OCP.BRep import BRep_Tool
    f = M.at[k]
    if kind(f) != "Plane": raise bad(f"{M.label(k)} is not flat")
    i = M.owner(f); near = neighbours(M.solids[i]); n = samples(f, 1)[0]; group, todo = [f], [f]; c0 = area_centre(f)[1]
    level = lambda g: sum((a - b) * c for a, b, c in zip(area_centre(g)[1], c0, (n.X(), n.Y(), n.Z())))
    while todo:
        g = todo.pop()
        for e in edges_of(g):
            for h in near(e):
                if has(group, h) or BRep_Tool.Degenerated_s(e) or all(abs(x.Dot(n)) < ANG for x in along(e, h)): continue
                N = samples(h)
                if any(x.Dot(n) < -ANG for x in N): raise Leans
                if kind(h) == "Plane" and N[0].Dot(n) > 1 - ANG ** 2 and abs(level(h)) > 1e-6 * M.diag: raise Leans
                group.append(h); todo.append(h)
    return i, n, group


def push(M, k, d):
    """The face moves by d; what leans towards it moves along, and where that cannot be, sloping flat neighbours are made longer or shorter instead."""
    if abs(d) < 1e-9: return
    M.fresh(M.owner(M.at[k]))
    try: i, n, group = push_group(M, k)
    except Leans:
        try: return stretch(M, k, d)
        except NotFlat: raise bad("a face next to it slopes back or leads to another level of the part, so it cannot follow")
    slide(M, i, n, group, d)


class Leans(Exception):
    """A neighbour cannot move along."""


class NotFlat(Exception):
    """A neighbour is not flat, so it cannot be made longer either."""


def slid(e, t, h, x):
    """Edge t is edge e moved by the vector x; it gets its 2D curve on face h, whose surface runs along x."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt, gp_Vec, gp_Vec2d
    if kind(h) == "Plane": return
    if kind(h) not in ("Cylinder", "SurfaceOfExtrusion"): raise bad("the face next to it is a free-form surface that cannot be made longer")
    c, a, b = curve_on(e, h); q = c.Value((a + b) / 2); p, U, V = gp_Pnt(), gp_Vec(), gp_Vec(); BRepAdaptor_Surface(h).D1(q.X(), q.Y(), p, U, V); w = U.Crossed(V); z = w.SquareMagnitude()
    BRep_Builder().UpdateEdge(TopoDS.Edge(t), c.Translated(gp_Vec2d(x.Crossed(V).Dot(w) / z, U.Crossed(x).Dot(w) / z)), fwd(h), BRep_Tool.Tolerance_s(e))


def slide(M, i, n, group, d):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Trsf
    S = M.solids[i]; eps = 1e-4 * M.diag; over = d + math.copysign(5 * eps, d); swept = 0.0
    for g in group:  # what the faces sweep, and a little more, has to be empty (outward) or full (inward)
        p = BRepPrimAPI_MakePrism(g, n.Multiplied(over)).Shape(); V = volume(p); c = common(S, p); swept += V * d / over
        if (c if d > 0 else V - c) > 1e-6 * V + eps ** 3: raise bad(INTO if d > 0 else THROUGH)
    t = gp_Trsf(); t.SetTranslation(n.Multiplied(d)); T = TopLoc_Location(t); W = Swap(S); near = neighbours(S); mE = [e for g in group for e in edges_of(g)]; mV = [v for g in group for v in vertices_of(g)]
    for x in mV + mE + group: W.set(x, x.Moved(T))
    laterals(W, S, mE, mV, eps, near)
    for e in mE:
        for h in near(e):
            if not has(group, h): slid(e, W.get(fwd(e)), h, n.Multiplied(d))
    v0 = volume(S); out = TopoDS.Solid(W.get(S))
    if abs(volume(out) - v0 - math.copysign(swept, d)) > 1e-5 * swept + 1e-9 * v0: raise bad("the solid would be broken")
    M.put(i, out, {j: TopoDS.Face(W.get(M.at[j])) for j in M.mine(i)})


INTO, THROUGH = "it would run into another part of the shape", "it would come out on the other side or run into a hole or a pocket"


def laterals(W, S, mE, mV, eps, near):
    for e in edges_of(S):
        if has(mE, e) or not any(has(mV, v) for v in ends(e)): continue
        q = trimmed(W, e, eps, near(e))
        if q is None: raise bad("a face next to it would vanish, or ends in a curved edge there")
        W.set(e, q)


def stretch(M, k, d):
    """Face k moves alone; its corners run along the edges that meet it, so flat neighbours at any angle keep their own plane."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.Geom import Geom_Line, Geom_Plane
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Vertex
    from OCP.gp import gp_Dir, gp_Trsf, gp_Vec
    f = M.at[k]; i = M.owner(f); S = M.solids[i]; n = samples(f, 1)[0]; near = neighbours(S); mE, mV = edges_of(f), vertices_of(f); W = Swap(S); B = BRep_Builder(); eps = 1e-4 * M.diag
    side = lambda e: next((h for h in near(e) if not h.IsSame(f)), None)
    for e in mE:
        h = side(e)
        if h is None or (kind(h) != "Plane" and not all(abs(x.Dot(n)) < ANG for x in along(e, h))): raise NotFlat
    for v in mV:
        P = BRep_Tool.Pnt_s(v); to = []
        for e in edges_of(S):
            if has(mE, e) or not any(x.IsSame(v) for x in ends(e)): continue
            c = BRepAdaptor_Curve(e)
            if c.GetType().name != "GeomAbs_Line": raise bad("a face next to it ends in a curved edge there")
            u = gp_Vec(c.Line().Direction()); s = u.Dot(n)
            if abs(s) < .05: raise bad("a face next to it runs almost level with it")
            to.append(P.Translated(u.Multiplied(d / s)))
        if not to or any(q.Distance(to[0]) > 1e-6 + 1e-2 * eps for q in to): raise bad("the faces next to it do not meet in one corner there")
        t = TopoDS_Vertex(); B.MakeVertex(t, to[0], BRep_Tool.Tolerance_s(v)); W.set(v, t)
    for e in mE:
        V = [W.get(v) for v in ends(e)]
        if BRepAdaptor_Curve(e).GetType().name == "GeomAbs_Line":
            P = [BRep_Tool.Pnt_s(TopoDS.Vertex(v)) for v in V]; o = [BRep_Tool.Pnt_s(v) for v in ends(e)]; w = gp_Vec(*P)
            if w.Dot(gp_Vec(*o)) < 0 or w.Magnitude() < eps: raise bad("the face itself would vanish")
            if kind(side(e)) != "Plane": raise NotFlat
            t = TopoDS_Edge(); B.MakeEdge(t, Geom_Line(P[0], gp_Dir(w)), BRep_Tool.Tolerance_s(e)); W.set(e, edge_with(t, 0.0, w.Magnitude(), *V))
        else:
            m = gp_Trsf(); m.SetTranslation(n.Multiplied(d)); t = TopoDS.Edge(fwd(e).EmptyCopied().Moved(TopLoc_Location(m)))
            if any(BRep_Tool.Pnt_s(TopoDS.Vertex(a)).Distance(BRep_Tool.Pnt_s(b).Translated(n.Multiplied(d))) > 1e-6 + 1e-2 * eps for a, b in zip(V, ends(e))): raise NotFlat
            W.set(e, edge_with(t, *BRep_Tool.Range_s(e), *V)); slid(e, t, side(e), n.Multiplied(d))
    laterals(W, S, mE, mV, eps, near); W.face(f, Geom_Plane(BRepAdaptor_Surface(f).Plane().Translated(n.Multiplied(d)))); out = TopoDS.Solid(W.get(S)); a, b = volume(S), volume(out)
    if (b - a) * d <= 0: raise bad("the solid would be broken")
    M.put(i, out, {j: TopoDS.Face(W.get(M.at[j])) for j in M.mine(i)})
    if abs(common(S, out) - min(a, b)) > 1e-7 * a or crosses(out): raise bad(INTO if d > 0 else THROUGH)


def crosses(s):
    """True when faces of the solid run through each other."""
    from OCP.BOPAlgo import BOPAlgo_ArgumentAnalyzer
    a = BOPAlgo_ArgumentAnalyzer(); a.SetShape1(s); a.ArgumentTypeMode = False; a.SelfInterMode = True; a.Perform(); return a.HasFaulty()


def curve_on(e, f):
    """(the 2D curve of edge e on face f, its parameters); e counts with the side it lies on when f closes on itself there."""
    from OCP.BRep import BRep_Tool
    from OCP.TopoDS import TopoDS
    e = TopoDS.Edge(e); a, b = BRep_Tool.Range_s(e); return BRep_Tool.CurveOnSurface_s(e, fwd(f), 0.0, 0.0), a, b


# ---------------------------------------------------------------- holes
def same_axis(ax, b, tol):
    from OCP.gp import gp_Lin
    return b.Direction().IsParallel(ax.Direction(), ANG) and gp_Lin(ax).Distance(b.Location()) < tol


def hole_faces(M, k):
    """(solid number, axis, radius now, the wall faces) of the round hole that face k belongs to."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    f = M.at[k]
    if kind(f) != "Cylinder": raise bad(f"{M.label(k)} is not the round wall of a hole")
    c = BRepAdaptor_Surface(f).Cylinder(); ax, r = c.Axis(), c.Radius(); i = M.owner(f); near = neighbours(M.solids[i]); tol = 1e-6 * M.diag
    if out_from(ax, f): raise bad(f"{M.label(k)} is the outside of a round shape, not a hole")
    def same(g):
        if kind(g) != "Cylinder": return False
        q = BRepAdaptor_Surface(g).Cylinder(); return abs(q.Radius() - r) < tol and same_axis(ax, q.Axis(), tol)
    wall, todo = [f], [f]
    while todo:
        for e in edges_of(todo.pop()):
            for h in near(e):
                if not has(wall, h) and same(h): wall.append(h); todo.append(h)
    if sum((b := BRepTools.UVBounds_s(g))[1] - b[0] for g in wall) < 2 * math.pi - 1e-4: raise bad(f"{M.label(k)} is only part of a circle, not a round hole")
    return i, ax, r, wall


def across(ax, p):
    """The unit vector from the axis to the point p."""
    from OCP.gp import gp_Vec
    w = gp_Vec(ax.Location(), p); d = gp_Vec(ax.Direction()); w = w - d.Multiplied(w.Dot(d)); return w.Normalized() if w.Magnitude() > 1e-9 else w


def out_from(ax, f):
    """True when the material lies inside the round face (a shaft), False for a hole."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    u0, u1, v0, v1 = BRepTools.UVBounds_s(f); u, v = (u0 + u1) / 2, (v0 + v1) / 2; return normal_at(f, u, v).Dot(across(ax, BRepAdaptor_Surface(f).Value(u, v))) > 0


class Uneven(Exception):
    """The hole opens into a face that is not flat and square to it."""


def hole(M, k, D):
    if D <= 0: raise bad("a hole needs a diameter above 0")
    M.fresh(M.owner(M.at[k])); i, ax, r, wall = hole_faces(M, k)
    if abs(D / 2 - r) < 1e-9: return
    try: widen(M, i, ax, r, wall, D / 2 - r)
    except Uneven: recut(M, i, ax, r, wall, D / 2)


def widen(M, i, ax, r, wall, dr):
    """The same faces and edges on a wall of radius r + dr: roundings and countersinks move outward with it, a drill point keeps its angle."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.Geom import Geom_Circle, Geom_ConicalSurface, Geom_CylindricalSurface, Geom_Line, Geom_ToroidalSurface
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Vertex
    from OCP.gp import gp_Ax2, gp_Pnt, gp_Vec, gp_Vec2d
    S = M.solids[i]; W = Swap(S); near = neighbours(S); tol = 1e-6 * M.diag; eps = 1e-4 * M.diag; Z = gp_Vec(ax.Direction()); ident = TopLoc_Location(); B = BRep_Builder(); no = W.m.FindIndex
    zof = lambda p: gp_Vec(ax.Location(), p).Dot(Z)
    def ring(e):
        c = BRepAdaptor_Curve(e)
        if BRep_Tool.Degenerated_s(e) or c.GetType().name != "GeomAbs_Circle" or not same_axis(ax, c.Circle().Axis(), tol): return None
        return c.Circle().Radius(), zof(c.Circle().Location())
    def coaxial(h):
        s = BRepAdaptor_Surface(h); return kind(h) in ("Cone", "Torus", "Cylinder") and same_axis(ax, {"Cone": s.Cone, "Torus": s.Torus, "Cylinder": s.Cylinder}[kind(h)]().Axis(), tol)
    level = lambda h: kind(h) == "Plane" and BRepAdaptor_Surface(h).Plane().Axis().Direction().IsParallel(ax.Direction(), ANG)
    shift, rings, todo = {no(f): (f, dr, 0.0) for f in wall}, {}, []  # shift: {face: (it, outward, along the axis)}; rings: {edge: (it, outward, along the axis)}
    def leave(faces):
        for f in faces:
            for e in edges_of(f):
                if BRep_Tool.Degenerated_s(e) or all(has(faces, h) for h in near(e)) or no(e) in rings: continue
                if not (g := ring(e)): raise Uneven
                todo.append((e, *g, next(h for h in near(e) if not has(faces, h))))
    leave(wall)
    while todo:
        e, ro, z, h = todo.pop()
        if no(e) in rings: continue
        if level(h):
            R = [g[0] for x in edges_of(h) if (g := ring(x)) and abs(g[0] - ro) > tol]
            if any(ro < x <= ro + dr + eps for x in R): raise bad("it would become wider than the step it ends in")
            if any(ro + dr - eps <= x < ro for x in R): raise bad("the step it ends in would vanish")
            rings[no(e)] = (e, dr, 0.0); continue
        if kind(h) not in ("Cone", "Torus") or not coaxial(h): raise Uneven
        band, more = [h], [h]
        while more:
            for x in edges_of(more.pop()):
                for y in near(x):
                    if ring(x) is None and not BRep_Tool.Degenerated_s(x) and not has(band, y) and no(y) not in shift:
                        if kind(y) != kind(h) or not coaxial(y): raise Uneven
                        band.append(y); more.append(y)
        far = [(x, g) for y in band for x in edges_of(y) if (g := ring(x)) and (abs(g[0] - ro) > tol or abs(g[1] - z) > tol)]; here = [x for y in band for x in edges_of(y) if (g := ring(x)) and abs(g[0] - ro) < tol and abs(g[1] - z) < tol]
        if not far:
            if kind(h) != "Cone": raise bad("its rounded end cannot follow another diameter")
            c = BRepAdaptor_Surface(h).Cone(); rings.update({no(x): (x, dr, 0.0) for x in here}); shift.update({no(y): (y, 0.0, dr * (zof(c.Apex()) - z) / ro) for y in band}); continue
        R, zz = far[0][1]
        if any(abs(g[0] - R) > tol or abs(g[1] - zz) > tol for _, g in far): raise Uneven
        beyond = [y for x, _ in far for y in near(x) if not has(band, y)]
        if beyond and all(kind(y) == "Cylinder" and coaxial(y) for y in beyond):
            if kind(h) != "Cone" or abs(R - ro) < tol or not 0 < (ro + dr - R) / (ro - R): raise bad("it would become wider than the step it ends in" if dr > 0 and R > ro else "the step it ends in would vanish")
            rings.update({no(x): (x, dr, dr * (zz - z) / (R - ro)) for x in here}); continue
        rings.update({no(x): (x, dr, 0.0) for x in here}); shift.update({no(y): (y, dr, 0.0) for y in band}); leave(band)
    if dr > 0:  # the ring of material that goes has to be full
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
        g = [(ring(e)[1], ring(e)[1] + rings[no(e)][2]) for f in wall for e in edges_of(f) if no(e) in rings]; a, b = (max(min(x) for x in zip(*g)), min(max(x) for x in zip(*g))); A = gp_Ax2(ax.Location().Translated(Z.Multiplied(a)), ax.Direction())
        pipe = BRepAlgoAPI_Cut(BRepPrimAPI_MakeCylinder(A, r + dr + eps, b - a).Shape(), BRepPrimAPI_MakeCylinder(A, r, b - a).Shape()).Shape()
        if volume(pipe) - common(S, pipe) > 1e-6 * volume(pipe) + 10 * r * eps ** 2: raise bad("it would run into a neighbouring face or come out of the part")
    if r + dr < eps: raise bad("the hole would close")
    at = lambda p, a, b: p.Translated(across(ax, p).Multiplied(a) + Z.Multiplied(b)); go = {}
    for e, a, b in rings.values():
        for v in ends(e): go[no(v)] = (v, at(BRep_Tool.Pnt_s(v), a, b))
    for f, a, b in shift.values():
        for e in edges_of(f):
            if BRep_Tool.Degenerated_s(e): v = ends(e)[0]; go[no(v)] = (v, at(BRep_Tool.Pnt_s(v), a, b))
    for v, p in go.values(): t = TopoDS_Vertex(); B.MakeVertex(t, p, BRep_Tool.Tolerance_s(v)); W.set(v, t)
    surf = {}
    for j, (f, a, b) in shift.items():
        s = BRepAdaptor_Surface(f)
        if kind(f) == "Cylinder": q = s.Cylinder(); q.SetRadius(q.Radius() + a); surf[j] = Geom_CylindricalSurface(q)
        elif kind(f) == "Cone":
            q = s.Cone().Translated(Z.Multiplied(b))
            if q.RefRadius() + a < 0: raise bad("the hole would close")
            q.SetRadius(q.RefRadius() + a); surf[j] = Geom_ConicalSurface(q)
        else:
            q = s.Torus()
            if q.MajorRadius() + a < q.MinorRadius() - 1e-9 and q.MajorRadius() >= q.MinorRadius(): raise bad("its rounded edge has no room at that diameter")
            q.SetMajorRadius(q.MajorRadius() + a); surf[j] = Geom_ToroidalSurface(q)
    def attach(e, t, fresh_v):
        """The 2D curves of the new edge t on the faces of e; fresh_v(face, its shift) says how far they move along the surface."""
        done = []
        for h in near(e):
            j = no(h)
            if has(done, h) or (kind(h) == "Plane" and j not in shift): continue
            done.append(h); c = [lined(*curve_on(x, h)).Translated(gp_Vec2d(0.0, fresh_v(h))) for x in ((fwd(e), fwd(e).Reversed()) if BRep_Tool.IsClosed_s(e, h) else (fwd(e),))]
            B.UpdateEdge(t, *c, *((surf[j], ident) if j in surf else (fwd(h),)), BRep_Tool.Tolerance_s(e))
    for j, (e, a, b) in rings.items():
        c = BRepAdaptor_Curve(e).Circle().Translated(Z.Multiplied(b)); c.SetRadius(c.Radius() + a); t = TopoDS_Edge(); B.MakeEdge(t, Geom_Circle(c), BRep_Tool.Tolerance_s(e)); edge_with(t, *BRep_Tool.Range_s(e), *(W.get(v) for v in ends(e)))
        def dv(h):
            c, u, w = curve_on(e, h); q = c.Value((u + w) / 2); p, U, V = gp_Pnt(), gp_Vec(), gp_Vec(); BRepAdaptor_Surface(h).D1(q.X(), q.Y(), p, U, V); _, x, y = shift.get(no(h), (h, 0.0, 0.0))
            return (across(ax, p).Multiplied(a - x) + Z.Multiplied(b - y)).Dot(V) / V.SquareMagnitude()
        attach(e, t, dv); W.set(e, t)
    for e in edges_of(S):
        if no(e) in rings or not any(no(v) in go for v in ends(e)): continue
        H = near(e); mv = {shift[no(h)][1:] if no(h) in shift else None for h in H}
        if len(mv) > 1: raise Uneven
        mv = mv.pop()
        if mv is None:
            t = trimmed(W, e, eps, H)
            if t is None: raise bad("a face next to it would vanish")
            W.set(e, t); continue
        t = TopoDS_Edge(); V = [W.get(v) for v in ends(e)]; a, b = BRep_Tool.Range_s(e)
        if BRep_Tool.Degenerated_s(e): B.MakeEdge(t); B.Degenerated(t, True)
        else:
            c = BRepAdaptor_Curve(e); x = across(ax, c.Value((a + b) / 2)).Multiplied(mv[0]) + Z.Multiplied(mv[1])
            if c.GetType().name == "GeomAbs_Line":
                from OCP.ElCLib import ElCLib
                L = c.Line().Translated(x); a, b = (ElCLib.Parameter_s(L, BRep_Tool.Pnt_s(TopoDS.Vertex(v))) for v in V)
                if b - a < eps: raise bad("a face of the hole would vanish")
                B.MakeEdge(t, Geom_Line(L), BRep_Tool.Tolerance_s(e))
            elif c.GetType().name == "GeomAbs_Circle": B.MakeEdge(t, Geom_Circle(c.Circle().Translated(x)), BRep_Tool.Tolerance_s(e))
            else: raise Uneven
        attach(e, t, lambda h: 0.0); W.set(e, edge_with(t, a, b, *V))
    for j, (f, *_) in shift.items(): W.face(f, surf[j])
    out = TopoDS.Solid(W.get(S)); v0, v1 = volume(S), volume(out)
    if (v0 - v1) * dr <= 0: raise bad("the solid would be broken")
    M.put(i, out, {j: TopoDS.Face(W.get(M.at[j])) for j in M.mine(i)})
    if abs(common(S, out) - min(v0, v1)) > 1e-7 * v0: raise bad("it would run into a neighbouring face or come out of the part")


def images(M, op, L):
    """The faces L = {number: face} after the operation op of the CAD kernel, each still one face."""
    from OCP.TopoDS import TopoDS
    G = faces_of(op.Shape()); out = {}
    for k, f in L.items():
        c = [x for x in (list(op.Modified(f)) or ([] if op.IsDeleted(f) else [f])) if has(G, x)]
        if len(c) != 1: raise bad(f"{M.label(k)} would " + ("be cut in two" if c else "disappear"))
        out[k] = TopoDS.Face(c[0])
    return out


def recut(M, i, ax, r, wall, R):
    """A hole that opens into a slanted or round face: the part without it (only when it gets smaller), and then a new one of radius R."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Defeaturing, BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
    from OCP.BRepTools import BRepTools
    from OCP.gp import gp_Ax2, gp_Dir, gp_Vec
    S = M.solids[i]; near = neighbours(S); Z = gp_Vec(ax.Direction()); zof = lambda p: gp_Vec(ax.Location(), p).Dot(Z); old = M.mine(i); num = lambda f: next(k for k in old if M.at[k].IsSame(f))
    around = []
    for e in (e for f in wall for e in edges_of(f)):
        for h in near(e):
            if not has(wall, h) and not has(around, h): around.append(h)
    ends_ = [h for h in around if all(has(wall, g) or g.IsSame(h) for e in edges_of(h) for g in near(e))]; open_ = [h for h in around if not has(ends_, h)]
    if len(ends_) > 1 or (ends_ and (len(wall) > 1 or kind(ends_[0]) not in ("Plane", "Cone"))): raise bad("a hole with this kind of end cannot follow another diameter")
    if any(kind(h) in ("Torus", "Cone", "Sphere") for h in open_): raise bad("its edge is rounded or chamfered where it meets a slanted or round face")
    zs = [zof(BRepAdaptor_Surface(f).Value(0.0, v)) for f in wall for v in BRepTools.UVBounds_s(f)[2:]]; lo, hi = min(zs), max(zs)
    def span(h): z = [zof(BRep_Tool.Pnt_s(v)) for e in edges_of(h) if any(has(wall, g) for g in near(e)) for v in vertices_of(e)] + [zof(p) for e in edges_of(h) if any(has(wall, g) for g in near(e)) for p in points(e)]; return max(z) - min(z), (max(z) + min(z)) / 2
    out_ = max([span(h)[0] for h in open_] or [0.0]) * max(1.0, R / r) ** 2 + 0.2 * R; a, b, tip = lo - out_, hi + out_, None
    if ends_:
        z = span(ends_[0])[1]; down = abs(z - lo) < abs(z - hi)
        if down: a = z
        else: b = z
        if kind(ends_[0]) == "Cone": tip = (z, R * abs(zof(BRepAdaptor_Surface(ends_[0]).Cone().Apex()) - z) / r, Z.Reversed() if down else Z)
    tools = []
    for f in wall:
        u0, u1, *_ = BRepTools.UVBounds_s(f); p, q = (BRepAdaptor_Surface(f).Value(u0, v) for v in BRepTools.UVBounds_s(f)[2:]); A = gp_Ax2(ax.Location().Translated(Z.Multiplied(a)), ax.Direction(), gp_Dir(across(ax, p)))
        if gp_Vec(BRepAdaptor_Surface(f).Cylinder().Axis().Direction()).Dot(Z) < 0 or not BRepAdaptor_Surface(f).Cylinder().Position().Direct(): A = gp_Ax2(A.Location(), A.Direction(), gp_Dir(across(ax, BRepAdaptor_Surface(f).Value(u1, BRepTools.UVBounds_s(f)[2]))))
        tools.append(BRepPrimAPI_MakeCylinder(A, R, b - a, min(u1 - u0, 2 * math.pi)).Shape())
    if tip: tools.append(BRepPrimAPI_MakeCone(gp_Ax2(ax.Location().Translated(Z.Multiplied(tip[0])), gp_Dir(tip[2])), R, 0.0, tip[1]).Shape())
    tool = tools[0]
    for t in tools[1:]: tool = BRepAlgoAPI_Fuse(tool, t).Shape()
    gone = [num(f) for f in wall + ends_]; at = {k: M.at[k] for k in old if k not in gone}; base = S
    if R < r:
        d = BRepAlgoAPI_Defeaturing(); d.SetShape(S); d.SetRunParallel(False)
        for f in wall + ends_: d.AddFaceToRemove(f)
        d.Build()
        if not d.IsDone() or len(solids_of(d.Shape())) != 1 or volume(d.Shape()) <= volume(S): raise bad("the opening it leaves cannot be closed")
        at = images(M, d, at); base = solids_of(d.Shape())[0]
    op = BRepAlgoAPI_Cut(base, tool)
    if not op.IsDone() or len(solids_of(op.Shape())) != 1: raise bad("the solid would come apart")
    now = images(M, op, at); touched = [k for k in at if not now[k].IsSame(at[k])]
    if any(not has(open_, M.at[k]) for k in touched): raise bad("it would run into a neighbouring face or come out of the part")
    G = [g for g in faces_of(op.Shape()) if not has(list(now.values()), g)]
    for k in gone:
        f = M.at[k]; c = [g for g in G if kind(g) == kind(f)]
        if len(wall) > 1: m = across(ax, middle(f)); c.sort(key=lambda g: -across(ax, middle(g)).Dot(m)); c = c[:1]
        if len(c) != 1: raise bad(f"{M.label(k)} would " + ("be cut in two" if c else "disappear"))
        now[k] = c[0]
    out = in_order(solids_of(op.Shape())[0], [now[k] for k in old]); v0, v1 = volume(S), volume(out)
    if (v0 - v1) * (R - r) <= 0: raise bad("the solid would be broken")
    M.put(i, out, now)


def points(e, k=9):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    c = BRepAdaptor_Curve(e); a, b = c.FirstParameter(), c.LastParameter(); return [c.Value(a + (b - a) * j / (k - 1)) for j in range(k)]


def middle(f):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    u0, u1, v0, v1 = BRepTools.UVBounds_s(f); return BRepAdaptor_Surface(f).Value((u0 + u1) / 2, (v0 + v1) / 2)


def in_order(solid, faces):
    """The solid with its faces in this order (the numbers the app gives them stay), when it has one shell."""
    from OCP.BRep import BRep_Builder
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopoDS import TopoDS, TopoDS_Shell, TopoDS_Solid
    if len(parts_of(solid, TopAbs_SHELL)) != 1 or len(faces) != len(faces_of(solid)): return solid
    B = BRep_Builder(); h, s = TopoDS_Shell(), TopoDS_Solid(); B.MakeShell(h); B.MakeSolid(s)
    for f in faces: B.Add(h, next(g for g in faces_of(solid) if g.IsSame(f)))
    h.Closed(True); B.Add(s, h); return s if volume(s) > 0 else solid


def rounding(M, k):
    """(solid number, radius now, the two faces it joins, how far its middle moves per mm of radius) of the rounded edge that face k is."""
    f = M.at[k]; no = bad(f"{M.label(k)} is not a rounded edge between two faces")
    if kind(f) not in ("Cylinder", "Torus"): raise no
    r = radius_of(f); i = M.owner(f); near = neighbours(M.solids[i]); sides, turn = [], []
    for e in edges_of(f):
        for h in near(e):
            if h.IsSame(f): continue
            A, B = along(e, f), along(e, h)
            if A and B and len(A) == len(B) and all(p.Dot(q) > 1 - 1e-6 for p, q in zip(A, B)):   # it runs into this face without an edge
                if not has(sides, h): sides.append(h); turn.append(A[len(A) // 2])
    if len(sides) != 2 or any(kind(h) in ("Cylinder", "Torus", "Sphere") and abs(radius_of(h) - r) < 1e-6 * M.diag for h in sides): raise bad(f"{M.label(k)} runs on into another rounding, so it cannot change alone") if len(sides) > 2 else no
    half = turn[0].Angle(turn[1]) / 2
    if not 1e-3 < half < 1.5: raise no
    return i, r, sides, 1 / math.cos(half) - 1


def inner(M, f):
    """True when the rounding fills an inner corner: the part's outside lies on the side of its axis."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.gp import gp_Vec
    a = BRepAdaptor_Surface(f); u0, u1, v0, v1 = BRepTools.UVBounds_s(f); u, v = (u0 + u1) / 2, (v0 + v1) / 2; n = normal_at(f, u, v)
    if kind(f) == "Cylinder": return not out_from(a.Cylinder().Axis(), f)
    t = a.Torus(); p = a.Value(u, v); c = t.Axis().Location(); w = across(t.Axis(), p); m = c.Translated(gp_Vec(w).Multiplied(t.MajorRadius())); return gp_Vec(p, m).Dot(gp_Vec(n)) > 0


def radius_of(f):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    a = BRepAdaptor_Surface(f); return {"Cylinder": lambda: a.Cylinder().Radius(), "Torus": lambda: a.Torus().MinorRadius(), "Sphere": lambda: a.Sphere().Radius()}[kind(f)]()


def round_(M, k, R):
    if R <= 0: raise bad("a rounding needs a radius above 0")
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.TopoDS import TopoDS
    M.fresh(M.owner(M.at[k])); i, r, sides, _ = rounding(M, k)
    if abs(R - r) < 1e-9: return
    S = M.solids[i]; old = M.mine(i); two = [next(j for j in old if M.at[j].IsSame(h)) for h in sides]; near = neighbours(S); shared = [e for e in edges_of(sides[0]) if any(h.IsSame(sides[1]) for h in near(e))]
    d = BRepAlgoAPI_Defeaturing(); d.SetShape(S); d.SetRunParallel(False); d.AddFaceToRemove(M.at[k]); d.Build()
    if not d.IsDone() or len(solids_of(d.Shape())) != 1: raise bad("the faces beside it do not meet in one edge")
    at = images(M, d, {j: M.at[j] for j in old if j != k}); base = solids_of(d.Shape())[0]; near = neighbours(base); was = [x for e in shared for x in (list(d.Modified(e)) or [e])]
    edge = [e for e in edges_of(at[two[0]]) if any(h.IsSame(at[two[1]]) for h in near(e)) and not has(was, e)]
    if len(edge) != 1: raise bad("the faces beside it do not meet in one edge")
    op = BRepFilletAPI_MakeFillet(base); op.Add(R, edge[0]); op.Build()
    if not op.IsDone() or len(solids_of(op.Shape())) != 1: raise bad("there is no room for it")
    now = images(M, op, at); G = [g for g in faces_of(op.Shape()) if not has(list(now.values()), g)]
    if len(G) != 1: raise bad("it would run into a neighbouring face")
    now[k] = TopoDS.Face(G[0]); out = in_order(solids_of(op.Shape())[0], [now[j] for j in old]); v0, v1, v = volume(base), volume(S), volume(out)
    if (v - v0) * (v1 - v0) <= 0 or (abs(v - v0) - abs(v1 - v0)) * (R - r) <= 0: raise bad("the solid would be broken")   # a larger radius takes or fills more of the sharp edge, on the same side
    M.put(i, out, now)


OPS = {"push": push, "hole": hole, "round": round_}


# ---------------------------------------------------------------- the edited part
_READ = {}  # {upload: [its size and time, its Model, the import as it is]}: the warm worker builds the same upload for every value of a drag


def upload(file):
    from build123d import import_step
    f = os.path.abspath(file); s = os.stat(f); k = [s.st_size, s.st_mtime_ns]
    if _READ.get(f, [None])[0] != k: _READ.clear(); p = import_step(f); _READ[f] = [k, Model(p.wrapped), p]
    return _READ[f][1:]


def says(e, v, why):
    """The one sentence for an edit that cannot be done."""
    return bad((f"Face {e['id']} cannot move by {v:.6g} mm: " if e["op"] == "push" else f"The rounding at face {e['id']} cannot have a radius of {v:.6g} mm: " if e["op"] == "round" else f"The hole at face {e['id']} cannot have a diameter of {v:.6g} mm: ") + str(why).rstrip(".") + ".")


def run(M, edits, values):
    """The edits made on the model M, in their order. One that stays at its default does nothing."""
    import export
    M.names = {e["face"]: ("face %d" % e["id"]) for e in edits}
    for e in edits:
        v = values[e["name"]]
        if abs(v - e["was"]) < 1e-9: continue
        try: OPS[e["op"]](M, e["face"], v)
        except export.Bad as ex: raise says(e, v, ex)
        except Exception as ex: raise says(e, v, f"the CAD kernel could not build it ({type(ex).__name__})")
    return M


def build(file, edits, values):
    """What cad/part.py of an edited part calls: the uploaded part with its edits at these values."""
    from build123d import Compound, Solid
    M, p = upload(file)
    if all(abs(values[e["name"]] - e["was"]) < 1e-9 for e in edits): return p
    S = [Solid(s) for s in run(M.copy(), edits, values).solids]; return S[0] if len(S) == 1 else Compound(children=S)


# ---------------------------------------------------------------- a new edit
def find(M, row):
    """The upload's number of the face that this row of cad/faces.json describes, in the model as it stands."""
    tol = 1e-4 * M.diag + 1e-3
    for k, f in M.at.items():
        if kind(f) != row["type"]: continue
        a, c = area_centre(f)
        if math.dist(c, row["centroid"]) < tol and abs(a - row["area_mm2"]) < 1e-3 * a + 1e-3: return k
    raise bad(f"Face {row['id']} has moved: wait until the 3D model is built, then try again.")


def extent(M, n):
    from OCP.BRep import BRep_Tool
    z = [sum(a * b for a, b in zip((p.X(), p.Y(), p.Z()), n)) for s in M.solids for v in vertices_of(s) for p in [BRep_Tool.Pnt_s(v)]]; return max(z) - min(z) if z else M.diag


def reach(works, v, far, until):
    """How far from v towards `far` works(value) stays true: halved until it is, then two steps closer."""
    import time
    good, t = 0.0, 1.0
    for _ in range(8):
        if works(v + t * (far - v)): good = t; break
        t /= 2
        if time.monotonic() > until: break
    if 0 < good < 1:
        d = good / 2
        for _ in range(2):
            if time.monotonic() < until and works(v + (good + d) * (far - v)): good += d
            d /= 2
    return v + good * (far - v)


def nice(x):
    """1, 2 or 5 times a power of ten, not above x."""
    p = 10.0 ** math.floor(math.log10(x)); return next(m * p for m in (5, 2, 1) if m * p <= x * (1 + 1e-9))


LIMITS_S = 8  # seconds the search for a new dimension's limits may take


def propose(pd, face, by=None, diameter=None, radius=None):
    """The part with face `face` (its id in cad/faces.json) moved by `by` mm, the hole it belongs to at `diameter` mm or the rounding it is at `radius` mm: {"source": the new cad/part.py,
    "params": the one value, "what", "dim": the dimension}. Writes nothing. export.Bad: one sentence saying why not, and what would work."""
    import time, contract, dims, export
    cad = os.path.join(pd, "cad"); src = open(os.path.join(cad, "part.py"), encoding="utf-8").read()
    if not is_edit(src) and src != contract.STEP_STUB: raise bad("This part is built from its own dimensions (cad/part.py), so its faces are changed through those.")
    try: rows = json.load(open(os.path.join(cad, "faces.json"), encoding="utf-8"))
    except (OSError, ValueError): raise bad("The faces of this part are not known yet: wait until the 3D model is built, then try again.")
    row = next((r for r in rows if r["id"] == face), None)
    if row is None: raise bad(f"This part has no face {face}.")
    op = "push" if by is not None else "hole" if diameter is not None else "round"
    if row["type"] not in {"push": ("Plane",), "hole": ("Cylinder",), "round": ("Cylinder", "Torus")}[op]: raise bad({"push": f"Face {face} is not flat; only a flat face can be moved.", "hole": f"Face {face} is not the round wall of a hole.", "round": f"Face {face} is not a rounded edge."}[op])
    D, E = parsed(src); V = {**{d["name"]: d["value"] for d in D}, **{k: v for k, v in dims.params(pd).items() if any(d["name"] == k for d in D)}}
    M0, _ = upload(os.path.join(pd, "inputs", "part.step")); now = run(M0.copy(), E, V); k = find(now, row); f = now.at[k]
    if op == "push": n = samples(f, 1)[0]; dir_ = [n.X(), n.Y(), n.Z()]; same = [k]
    elif op == "round":
        now.names = {**now.names, k: f"Face {face}"}; _, r, sides, grow = rounding(now, k); n = samples(f, 1)[0]; same = [k]
        sign = 1 if inner(now, f) else -1; dir_ = [sign * x for x in (n.X(), n.Y(), n.Z())]
    else:
        now.names = {**now.names, k: f"Face {face}"}; _, ax, r, wall = hole_faces(now, k); dir_ = across(ax, middle(f)); dir_ = [dir_.X(), dir_.Y(), dir_.Z()]; same = [j for j, g in now.at.items() if has(wall, g)]
    j = next((i for i, e in enumerate(E) if e["op"] == op and e["face"] in same), None)
    if j is None:
        nm = {"push": "FACE_", "hole": "HOLE_", "round": "ROUND_"}[op] + str(face)
        while any(e["name"] == nm for e in E): nm += "_B"
        was = {"push": lambda: 0.0, "hole": lambda: round(2 * r, 9), "round": lambda: round(r, 9)}[op](); E = E + [{"name": nm, "op": op, "face": k, "id": face, "was": was}]; V[nm] = was; j = len(E) - 1; D = D + [None]
        D[j] = {"name": nm, "label": f"Face {face} moved by" if op == "push" else f"{'Hole' if op == 'hole' else 'Rounding'} {1 + sum(e['op'] == op for e in E[:-1])}, {'diameter' if op == 'hole' else 'radius'}", "unit": "mm", "value": was, "min": was, "max": was, "step": 1.0, "kind": {"push": "linear", "hole": "diameter", "round": "radius"}[op],
                "handle": {"faces": [face], "dir": [round(x, 9) for x in dir_], **({"push": {}, "hole": {"scale": 0.5}, "round": {"scale": round(grow, 6)} if op == "round" else {}}[op])}}
    e, d = E[j], dict(D[j]); at = V[e["name"]]; want = round(at + by, 9) if op == "push" else diameter if op == "hole" else radius; base = run(M0.copy(), E[:j], V); tried = {}
    def works(v):
        if v not in tried:
            try: run(base.copy(), E[j:], {**V, e["name"]: v}); tried[v] = None
            except export.Bad as ex: tried[v] = ex
        return tried[v] is None
    ok = works(want)
    if not ok or not d["min"] <= want <= d["max"]:
        t = time.monotonic(); L = 0.9 * extent(base, dir_); lo, hi = (at - L, at + max(0.25 * base.diag, 2 * abs(want - at))) if op == "push" else (0.3 * e["was"], max(2 * e["was"], 1.2 * want))
        if not ok: lo, hi = (max(lo, want), hi) if want < at else (lo, min(hi, want))
        if not ok:  # only the side that was asked for, and only a value that was tried: what lies beyond or between may still work
            end = reach(works, at, lo if want < at else hi, t + LIMITS_S); s = nice(max(abs(end - at), 1e-3) / 100); n = round((math.ceil(end / s - 1e-9) if want < at else math.floor(end / s + 1e-9)) * s, 9)
            raise bad(str(tried[want]) + (f" {n:.6g} mm works." if n != at and works(n) else ""))
        lo, hi = reach(works, at, lo, t + LIMITS_S / 2) if lo < at else at, reach(works, at, hi, t + LIMITS_S) if hi > at else at
        lo, hi = min(lo, want), max(hi, want)
        s = nice(max(hi - lo, 1e-3) / 100); inside = lambda x, up: round((math.ceil(x / s - 1e-9) if up else math.floor(x / s + 1e-9)) * s, 9); lo, hi = inside(lo, True), inside(hi, False)
        d.update(min=min(lo, want, at, d["value"]), max=max(hi, want, at, d["value"]), step=s)
    D[j] = d
    what = f"Face {e['id']} moved by {by:.6g} mm" if op == "push" else f"{d['label']} {at:.6g} -> {want:.6g} mm"
    return {"source": source(D, E), "params": {e["name"]: want}, "what": what, "dim": {**d, "value": want}}


def by_id(S, F, face):
    """The setup S with every region that finds this face by its place (a plane, a cylinder) naming its id instead, so a support or a load stays on the face when it moves; None when no region does. F: the rows of cad/faces.json."""
    f = next((g for g in F if g.get("id") == face), None); hit = []
    if f is None: return None
    tl0 = 1e-5 * math.dist([min(g["bbox"][i] for g in F) for i in range(3)], [max(g["bbox"][i + 3] for g in F) for i in range(3)])
    def ids(v):  # the faces this region holds, when the face is one of them
        k = next((k for k in ("plane", "cylinder") if isinstance(v.get(k), dict)), None); q = v.get(k) or {}; i = "xyz".find(str(q.get("axis")).lower())
        if not k or i < 0 or set(v) - {k, "tol", "body"} or v.get("body") not in (None, "PART") or q.get("inside"): return None
        try:
            if k == "plane": tl = max(v.get("tol") or 0, tl0); on = lambda g: g["type"] == "Plane" and all(abs(g["bbox"][j] - q["at"]) <= tl for j in (i, i + 3))
            else: on = lambda g: g["type"] == "Cylinder" and "axis_dir" in g and abs(g["axis_dir"][i]) > 1 - 1e-6 and abs(g["radius"] - q["radius"]) <= max(v.get("tol") or 0, 2e-3 * q["radius"]) and all(abs(g["axis_point"][j] - q["center"][j]) <= max(tl0, 2e-3 * q["radius"]) for j in range(3) if j != i)
            return [g["id"] for g in F if on(g)] if on(f) else None
        except (KeyError, TypeError, IndexError): return None
    def walk(v):
        if isinstance(v, list): return [walk(x) for x in v]
        if not isinstance(v, dict): return v
        if got := ids(v): hit.append(got); return {"faces": got, **{k: v[k] for k in ("body",) if k in v}}
        return {k: walk(x) for k, x in v.items()}
    new = {k: walk(v) if k in ("regions", "bcs", "loads", "steps", "connections", "probes") else v for k, v in S.items()}
    return new if hit else None


def make(pd, who, face, by=None, diameter=None, reason="", radius=None):
    """One direct edit of the part, made and logged as one change of `who`: the event. The CAD work runs in live.py's worker. events.Refused: one sentence, nothing changed."""
    from pathlib import Path
    import dims, events, live, oskit
    pd = Path(pd); py, now = pd / "cad" / "part.py", lambda: (py.read_bytes() if py.is_file() else b"", dims.params(pd))
    size = next((x for x in (by, diameter, radius) if x is not None), None); number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    if not isinstance(face, int) or isinstance(face, bool): raise events.Refused("Give the face as its number.")
    if sum(x is not None for x in (by, diameter, radius)) != 1 or not number(size): raise events.Refused("Give one of the three: by (mm, a flat face), diameter (mm, a hole) or radius (mm, a rounded edge).")
    if size == 0 or (by is None and size <= 0): raise events.Refused("The distance is 0, so nothing would change." if by is not None else f"A {'radius' if diameter is None else 'diameter'} is more than 0 mm.")
    if who == "ai": events.hold_ai(pd)
    if d := next((d for d in events.damaged(pd) if "good" in d), None): raise events.Refused(f"{d['text']} Nothing was changed.")  # the values of the earlier edits would be lost
    old = now(); r = live.request({"part": str(pd), "edit": {"face": face, "by": by, "diameter": diameter, "radius": radius}}, timeout=120)
    if r["rc"]: raise events.Refused(r["error"])
    p = r["edit"]; src = p["source"].encode("utf-8")
    with events.locked(pd):
        if now() != old: raise events.Refused("The part was changed while this edit was worked out, so it was not made; try again.")
        if who == "ai": events._user_wins(pd, {}, {"params": p["params"]})
        S, F = (events._read(pd / f) or {} for f in ("setup.json", "cad/faces.json"))
        with events.writes(pd, who, p["what"], reason, ("inputs/part.step",)) as w:
            if src != old[0]: oskit.save(py, src)
            events._save(pd / "cad" / "params.json", {**{n: v for n, v in old[1].items() if old[0].startswith(HEAD.encode("utf-8"))}, **p["params"]})
            if S := by_id(S, F, face): events._save(pd / "setup.json", S)
    return w["event"]
