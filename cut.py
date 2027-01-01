"""The inside of a solved part on a plane, for the section cut of the page (CONTRACT.md, "Section cut"): the cut area as triangles with the values of the result on them,
and the force and moment that pass through it.

A 10-node element is cut as eight flat ones over its corners and midside nodes, the same flat pieces the drawing shows on its faces, and a value goes straight from node to node.
The values at the nodes are those of the drawing files (viz.main), so the cut and the skin have one colour where they meet."""
import json, math, os, re, threading
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import parse_qs
import numpy as np
import events, oskit, surface

ROUTE = re.compile(r"/api/parts/([^/]+)/cut")
INSIDE = ".mcp/inside.npz"  # what a live answer keeps of its volume
MIDS = ((4, 6, 7), (4, 5, 8), (5, 6, 9), (7, 8, 9))  # beside each corner of a 10-node element: the middles of its three edges
EIGHT = np.array([(corner, *mids) for corner, mids in enumerate(MIDS)] + [(4, 9, 5 + i, 5 + (i + 1) % 4) for i in range(4)])  # its flat four-node pieces: one at each corner, four around the line from node 4 to node 9
ONE_OF = ("worst_case",)  # numbers of things: between two of them there is nothing
_LOCK, _HELD = threading.Lock(), {}  # the volume looked at last


class Hollow(Exception): pass  # there is no volume to cut


def plane(X, conn, d):
    """Where the elements `conn` meet the surface d = 0, with d a value per node: (a, b, t, triangles, element of each). A point lies t of the way from node a to node b."""
    if conn.shape[1] != 10: raise Hollow
    up = d >= 0; k = up[conn].sum(1); el = np.flatnonzero((k > 0) & (k < 10)); T = conn[el][:, EIGHT].reshape(-1, 4); el = np.repeat(el, 8)
    k = up[T].sum(1); on = (k > 0) & (k < 4); T, el, k = T[on], el[on], k[on]; T = np.take_along_axis(T, np.argsort(up[T], axis=1, kind="stable"), 1)  # those below first
    E, L = [], []
    for n, tris in ((1, [((0, 3), (1, 3), (2, 3))]), (3, [((0, 1), (0, 2), (0, 3))]), (2, [((0, 2), (0, 3), (1, 3)), ((0, 2), (1, 3), (1, 2))])):
        w = k == n
        for t in tris: E.append(T[w][:, np.array(t)]); L.append(el[w])
    E, el = np.concatenate(E).reshape(-1, 2), np.concatenate(L); lo, hi = E.min(1), E.max(1)
    key, inv = np.unique(lo.astype(np.int64) * len(X) + hi, return_inverse=True); a, b = key // len(X), key % len(X); tri = inv.reshape(-1, 3)
    return a, b, d[a] / (d[a] - d[b]), tri, el


def mix(v, a, b, t): t = t.reshape(-1, *[1] * (v.ndim - 1)); return v[a] * (1 - t) + v[b] * t


CORNERS = np.array([(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (.5, .5, 0, 0), (0, .5, .5, 0), (.5, 0, .5, 0), (.5, 0, 0, .5), (0, .5, 0, .5), (0, 0, .5, .5)])  # where the ten nodes of an element lie in it
SIX = [(w, np.roll((1 - 2 * g, g, g), i)) for w, g in ((0.223381589678011, 0.445948490915965), (0.109951743655322, 0.091576213509771)) for i in range(3)]  # points over a triangle, exact to the fourth power


def least(X, conn, S):
    """The smallest force worth a name: 0.5 % of what a cut carries on average, the stress over the whole volume by the length of the part. Below it is what the averaging at the nodes leaves."""
    c = X[conn[:, :4]]; v = np.abs(np.linalg.det(c[:, 1:] - c[:, :1])) / 6; s = np.nan_to_num(S[conn].mean(1).astype(float)); return 0.005 * float(v @ np.sqrt((s ** 2) @ [1, 1, 1, 2, 2, 2])) / max(float(np.linalg.norm(np.ptp(X, axis=0))), 1e-12)


def through(X, conn, S, cut, n):
    """What the material above a cut passes to the material below it: {"area", "at": the middle of the cut, "force", "moment": about that middle}. S: xx yy zz xy yz xz per node; n: the way up.
    Inside an element the stress is its own curved one, not the straight one of the picture: a coarse mesh would lose some of the force otherwise."""
    a, b, t, tri, el = cut
    if not len(tri): return None
    own = conn[el]; row = lambda v: (own[:, None, :] == v[tri][:, :, None]).argmax(2); t = t[tri][:, :, None]; L = CORNERS[row(a)] * (1 - t) + CORNERS[row(b)] * t  # the corners of the triangles, in their elements
    P = mix(X, a, b, cut[2])[tri]; A = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2; area = float(A.sum())
    if not area > 0: return None  # the cut only grazes the mesh: no face to carry a force
    at = (A[:, None] * P.mean(1)).sum(0) / area; F = M = 0
    for w, g in SIX:
        l = np.einsum("j,ijk->ik", g, L); p0, p1, p2, p3 = l.T; N = np.stack([*(l * (2 * l - 1)).T, 4 * p0 * p1, 4 * p1 * p2, 4 * p2 * p0, 4 * p0 * p3, 4 * p1 * p3, 4 * p2 * p3], 1)
        xx, yy, zz, xy, yz, xz = np.einsum("ij,ijk->ik", N, S[own].astype(float)).T; f = (w * A)[:, None] * np.stack([xx * n[0] + xy * n[1] + xz * n[2], xy * n[0] + yy * n[1] + yz * n[2], xz * n[0] + yz * n[1] + zz * n[2]], 1)
        F = F + f.sum(0); M = M + np.cross(np.einsum("j,ijk->ik", g, P) - at, f).sum(0)
    return {"area": area, "at": at.tolist(), "force": F.tolist(), "moment": M.tolist()}


# ---------------------------------------------------------------- the volume of a result
def checked(pd):
    """The volume of the last check, with the values viz.main draws at every node: {"X", "conn", "bodies", "frames": [{"id", "label", "fields", "move"}], "shown"}."""
    import rawout, solvers, viz
    if not solvers.solved(str(pd / "fea" / "fine")): raise Hollow
    try: (ids, X, conn, bodies), used = rawout.own_mesh(pd, json.loads((pd / "results.json").read_text(encoding="utf-8"))); su = rawout.solved_setup(pd)
    except rawout.NoResult: raise Hollow
    if conn.shape[1] != 10: raise Hollow
    kept = {}
    def shape(made):
        N = int(ids.max()) + 1; idx = np.full(N, -1, np.int64); idx[ids] = np.arange(len(ids)); row = np.full(N, -1, np.int64); row[used] = np.arange(len(used))
        kept.update(X=X[idx[used]], conn=row[conn], bodies=bodies or [("PART", 1, len(conn))]); none = np.zeros(0, np.int64)
        return ids, X, conn, bodies, N, idx, False, used[:1], np.stack([used] * 3, 1), np.tile([[1.0, 0.0, 0.0]], (len(used), 1)), {"vertices": none, "triangles": none, "face_ids": none}
    import views
    D = viz.main(str(pd), "fine", preloaded={"shape": shape, "inside": True, "setup": su}); V = [views.view(d) for d in D]; six = lambda f: f.pop("six").reshape(-1, 6) if "six" in f else None
    small = lambda a: None if a is None else np.asarray(a, np.float32)
    return {**kept, "shown": 0, "frames": [{"id": v["id"], "label": v["label"], "six": small(six(v["fields"])), "move": small(v["move"]), "fields": {k: small(a) for k, a in v["fields"].items()}} for v in V]}


def keep(part, at, v, p):
    """A live answer of a static analysis leaves its volume. at: the time in the head of its surface, which says that the two belong together."""
    ids, X, conn, bodies = v["mesh"]
    if conn.shape[1] != 10: return
    f = Path(part) / INSIDE; tmp = f.with_suffix(f".{os.getpid()}.tmp"); pid = np.asarray(p["ids"]); o = np.argsort(pid, kind="stable"); j = np.minimum(np.searchsorted(pid[o], conn), max(len(pid) - 1, 0))  # by id, without an array as long as the largest id
    row = np.where(pid[o][j] == conn, o[j], -1).astype(np.int32)
    with open(tmp, "wb") as h: np.savez(h, at=at, X=np.asarray(p["xyz"], np.float32), conn=row, bodies=json.dumps([[n, int(a), int(b)] for n, a, b in bodies or [("PART", 1, len(conn))]]), S=np.asarray(p["S"], np.float32), U=np.asarray([u for u in p.get("U") or [] if u is not None], np.float32))
    oskit.patient(os.replace, tmp, f)


def live(pd):
    from viz import mises, principal_stresses
    head = surface.read_header(pd / ".mcp" / "live.bin")
    with np.load(pd / INSIDE) as z:
        if not head or float(z["at"]) != head.get("at"): raise Hollow  # it is of another answer
        S, U, X, conn, bodies = z["S"], z["U"], z["X"].astype(float), z["conn"], json.loads(str(z["bodies"]))
    one = len(S) == 1; stress = np.max([mises(s.astype(float)) for s in S], axis=0)  # as the surface: the worst step at every node
    return {"X": X, "conn": conn, "bodies": bodies, "shown": 0, "frames": [{"id": "", "label": "", "six": S[0] if one else None, "move": U[0] if one and len(U) == 1 and U[0].shape == X.shape else None, "fields": {"stress": stress.astype(np.float32), **({"s1": principal_stresses(S[0].astype(float))[:, 2].astype(np.float32)} if one else {})}}]}


def volume(pd, level):
    f = [pd / "viz" / "fine.json", pd / "results.json"] if level == "checked" else [pd / INSIDE, pd / ".mcp" / "live.bin"]; more = [pd / "fea" / "fine" / "job.res", pd / "fea" / "fine" / "job.frd", pd / "mesh" / "part-fine.inp"] if level == "checked" else []
    key = str(pd), level, *(os.stat(x).st_mtime_ns for x in f), *(os.stat(x).st_mtime_ns if x.is_file() else 0 for x in more)  # a stopped run leaves the result and changes the solver files
    with _LOCK:
        if key not in _HELD: _HELD.clear(); _HELD[key] = checked(pd) if level == "checked" else live(pd)
        return _HELD[key]


# ---------------------------------------------------------------- the answer
def block(V, axis, at, field="stress", frame="", bend=0.0):
    """The cut across `axis` (0 to 2) at `at` mm, or with no axis the places where the field has the value `at`, of the shape bent `bend` times, as a block of surface.py."""
    f = next((x for x in V["frames"] if x["id"] == frame), None) if frame else V["frames"][V["shown"]]
    if f is None: raise Hollow
    U = f["move"]; X = V["X"] + bend * U if bend and U is not None else V["X"]; names = {"umag": lambda: np.linalg.norm(U, axis=1), "ux": lambda: U[:, 0], "uy": lambda: U[:, 1], "uz": lambda: U[:, 2]}; 
    value = lambda k: f["fields"].get(k) if k in f["fields"] else names[k]() if k in names and U is not None else None
    if axis is None and (field in ONE_OF or value(field) is None): raise Hollow
    d = X[:, axis] - at if axis is not None else np.nan_to_num(value(field).astype(float) - at, nan=-1.0); a, b, t, tri, el = plane(X, V["conn"], d); P = mix(X, a, b, t); c = P[tri]
    if axis is not None: P[:, axis] = at; up = np.eye(3)[axis]
    else: q, w = X[V["conn"][el]], d[V["conn"][el]]; up = -np.einsum("ij,ijk->ik", w - w.mean(1, keepdims=True), q - q.mean(1, keepdims=True))  # out of what lies above the value
    down = (np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) * up).sum(1) < 0; tri[down] = tri[down][:, [0, 2, 1]]; body = np.zeros(len(tri), np.int64)  # every triangle faces that way
    for i, (_, e0, e1) in enumerate(V["bodies"]): body[(el >= e0 - 1) & (el < e1)] = i
    out = {}
    for k in dict.fromkeys((field, *(("stress",) if field == "sf" else ()))):
        v = value(k)
        if v is not None: out[k] = v[np.where(t < 0.5, a, b)] if k in ONE_OF else mix(v, a, b, t)
    go = through(V["X"], V["conn"], f["six"], (a, b, t, tri, el), up) if f["six"] is not None and axis is not None else None
    if go: go["least"] = f["least"] = f["least"] if "least" in f else least(V["X"], V["conn"], f["six"])
    return surface.join({"units": "mm, MPa", "bodies": [b[0] for b in V["bodies"]], "axis": axis, "at": at, "through": go, "fields": list(out)},
                        [({"name": "positions"}, P.astype("<f4")), ({"name": "triangles"}, tri.astype("<u4")), ({"name": "body"}, body.astype("<i4")), *(({"name": k}, np.asarray(v, "<f4")) for k, v in out.items())])


def route(h, method, u):
    """GET /cut?level=&axis=&at=&field=&frame=&bend= of a part; False for every other request."""
    m = ROUTE.fullmatch(u.path)
    if not m or method != "GET": return False
    pd = h.part(m[1])
    if not pd: return True
    def num(v, k):  # a finite number or a 422, never NaN or inf into the cut
        x = float(v)
        if not math.isfinite(x): raise ValueError(f"{k} must be a finite number")
        return x
    q = {k: v[0] for k, v in parse_qs(u.query).items()}; level = "checked" if q.get("level") == "checked" else "live"
    try:
        with events.locked(pd) if level == "checked" else nullcontext(): V = volume(pd, level)  # a check that starts or ends moves the result under this lock
        h.send(200, block(V, None if q.get("axis") == "v" else "xyz".index(q.get("axis") or "z"), num(q.get("at", 0), "at"), q.get("field", "stress"), q.get("frame", ""), num(q.get("bend", 0), "bend")), "application/octet-stream")
    except (OSError, Hollow): h.send(404, {"error": "There is no inside to show here."})
    except ValueError as ex: h.send(422, {"error": str(ex)})
    return True
