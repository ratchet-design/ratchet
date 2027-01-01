"""One result surface as one binary block (CONTRACT.md, "Live surface"): positions, von Mises stress and triangles, ready for the page's buffers.

Layout: b"RLV1", uint32 length of the JSON header, the header, then the arrays the header names, all little endian and 4-byte aligned. Positions and
stress come first, so a page that already holds this mesh structure (the same "topology") gets the block without its triangles: what is left is the front part.
"triangles" index the nodes; a curved 6-node face is drawn as four flat triangles through its midside nodes. Blocks with other fields and more than one
picture (mode shapes, load steps, moments in time) use the same layout: views.py."""
import hashlib, json, os, struct, threading
import numpy as np
import oskit

MAGIC = b"RLV1"
TYPES = {"float32": "<f4", "uint32": "<u4", "int32": "<i4", "uint16": "<u2", "int16": "<i2"}
TOPOLOGY_KEPT = 4
_LOCK = threading.Lock()  # _TOPO is read and filled by the threads of the server
_TOPO = {}  # {key of the mesh structure: (surface node rows, triangles, face ids, topology id)}: a dragged part keeps its structure, so this work runs once per mesh


def _of(k, fid): return -(k + 4096 * np.maximum(fid, 0))  # the number of a triangle on body k: -k, with the face's own number above it when the body has one (a solid of the part's STEP). surface.js reads it


class _Rows:  # row[node ids] -> their rows in `ids` (-1 for none), without an array as long as the largest id
    def __init__(self, ids): self.ids = np.asarray(ids, np.int64); self.o = np.argsort(self.ids, kind="stable"); self.s = self.ids[self.o]
    def __getitem__(self, x):
        x = np.asarray(x, np.int64); j = np.minimum(np.searchsorted(self.s, x), max(len(self.s) - 1, 0))
        return np.where(self.s[j] == x, self.o[j], -1) if len(self.s) else np.full(x.shape, -1, np.int64)


def structure(ids, xyz, elems, bodies, tris):
    """(rows of `ids` on the surface, triangles over those rows, CAD face id per triangle (-1, -2 ...: the first, second ... mating part), topology id)."""
    h = hashlib.sha1(); [h.update(np.ascontiguousarray(a).tobytes()) for a in (elems, tris, ids)]; key = h.hexdigest()
    with _LOCK:
        if key in _TOPO: return _TOPO[key]
    row = _Rows(ids)
    def key3(t):  # one key per face, whatever the order of its three corners; past 2 million nodes n^3 does not fit an int64, so the key is the three rows' bytes
        s = np.sort(row[t], axis=1); n = len(ids)
        return (s[:, 0] * n + s[:, 1]) * n + s[:, 2] if n < 2_000_000 else np.ascontiguousarray(s.astype(">i8")).view("V24").ravel()
    if elems.shape[1] == 6:  # a shell: every element is one surface triangle
        T = np.asarray(tris, np.int64).reshape(-1, 4); c, m, el = elems[:, :3], elems[:, 3:], np.arange(1, len(elems) + 1); by = dict(zip(key3(T[:, :3]).tolist(), T[:, 3].tolist())); fid = [by.get(k, -1) for k in key3(c).tolist()]
    else:
        from viz import TET_FACES
        F = np.concatenate([elems[:, list(a)] for a, _, _ in TET_FACES]); M = np.concatenate([elems[:, list(b)] for _, b, _ in TET_FACES])
        opp = np.concatenate([elems[:, o] for _, _, o in TET_FACES]); el = np.tile(np.arange(1, len(elems) + 1), 4)
        T = np.asarray(tris, np.int64).reshape(-1, 4); k = key3(F); order = np.argsort(k); want = key3(T[:, :3]); pos = order[np.minimum(np.searchsorted(k[order], want), len(order) - 1)]
        if len(T) and (k[pos] != want).any(): raise ValueError("a surface triangle is no face of the mesh: the surface and the mesh are of two different runs")
        c, m, fid, el = F[pos], M[pos], T[:, 3], el[pos]
        p, q, r, o = (xyz[row[x]] for x in (c[:, 0], c[:, 1], c[:, 2], opp[pos])); flip = (np.einsum("ij,ij->i", np.cross(q - p, r - p), o - p) > 0)[:, None]  # wound so that the normal points out of the solid
        c, m = np.where(flip, c[:, [0, 2, 1]], c), np.where(flip, m[:, [2, 1, 0]], m)
    fid = np.asarray(fid, np.int64).copy()
    for k, (_, e0, e1) in enumerate((b for b in bodies or [] if b[0] != "PART"), 1): own = (el >= e0) & (el <= e1); fid[own] = _of(k, fid[own])
    a, b, d, ab, bd, da = row[c[:, 0]], row[c[:, 1]], row[c[:, 2]], row[m[:, 0]], row[m[:, 1]], row[m[:, 2]]
    tri = np.stack([a, ab, da, ab, b, bd, da, bd, d, ab, bd, da], axis=1).reshape(-1, 3)
    used, inv = np.unique(tri, return_inverse=True); tri = inv.reshape(-1, 3).astype("<u4"); fid = np.repeat(fid, 4).astype("<i4")
    out = (used, tri, fid, hashlib.sha1(tri.tobytes() + fid.tobytes()).hexdigest()[:16])
    with _LOCK:
        while len(_TOPO) >= TOPOLOGY_KEPT: _TOPO.pop(next(iter(_TOPO)))
        _TOPO[key] = out
    return out


def of_level(mesh, tris, ids, stresses, excluded):
    """(positions, stress, triangles, face ids, topology, highest counted stress) of one solved level. stresses: one (n, 6) array per step for the nodes `ids`; the worst step counts at each node."""
    from viz import mises
    all_ids, xyz, elems, bodies = mesh; used, tri, fid, topo = structure(all_ids, xyz, elems, bodies, tris)
    vm = np.max([mises(np.asarray(s, float)) for s in stresses], axis=0); at = np.minimum(np.searchsorted(ids, all_ids[used]), len(ids) - 1); hit = np.asarray(ids)[at] == all_ids[used]  # by exact id
    free = ~np.asarray(excluded, bool)[at] & hit; v = np.where(hit, vm[at], 0.0)  # a surface node with no stress shows 0 and does not count
    return xyz[used], v, tri, fid, topo, float(v[free].max()) if free.any() else None


def pack(head, positions, stress, triangles, faces, **more):
    """more: other values of the nodes, by name (float32), behind the four arrays every block has."""
    A = (("positions", np.asarray(positions, "<f4").reshape(-1, 3)), ("stress", np.asarray(stress, "<f4").ravel()), ("triangles", np.asarray(triangles, "<u4").reshape(-1, 3)), ("faces", np.asarray(faces, "<i4").ravel()), *((n, np.asarray(a, "<f4").ravel()) for n, a in more.items()))
    return join({**head, "units": "mm, MPa"}, [({"name": n}, a) for n, a in A])


def join(head, arrays_):
    """A block. arrays_: [(what the header says of it, the numpy array or, for one that is described already, its bytes)]."""
    A, B, at = [], [], 0
    for d, a in arrays_:
        if not isinstance(a, bytes):
            t = next((k for k, t in TYPES.items() if np.dtype(t) == a.dtype), None)
            if t is None: raise ValueError(f"a surface block has no type for {a.dtype} ({d.get('name')})")
            d = {**d, "type": t, "shape": list(a.shape)}; a = a.tobytes()
        a += b"\0" * (-len(a) % 4); A.append({**d, "at": at}); B.append(a); at += len(a)
    h = json.dumps({**head, "arrays": A}, separators=(",", ":")).encode(); h += b" " * (-len(h) % 4)
    return b"".join((MAGIC, struct.pack("<I", len(h)), h, *B))


def header(b):
    """(header, where the arrays start) of a block."""
    if len(b) < 8 or b[:4] != MAGIC: raise ValueError("not a surface block")
    n = struct.unpack("<I", b[4:8])[0]
    if 8 + n > len(b): raise ValueError("a surface block shorter than its header says")
    return json.loads(b[8:8 + n]), 8 + n


def length(a):
    """The bytes an array of the header takes, with the padding behind it."""
    n = int(np.prod(a["shape"])) * np.dtype(TYPES[a["type"]]).itemsize; return n + -n % 4


def slices(h, start):
    """[(array of the header, where it begins)]; blocks from before `at` have their arrays one behind the other too."""
    at = start
    for a in h["arrays"]: yield a, at; at += length(a)


def arrays(b):
    h, at = header(b); return h, {a["name"]: np.frombuffer(b, TYPES[a["type"]], int(np.prod(a["shape"])), i).reshape(a["shape"]) for a, i in slices(h, at) if a.get("frame") is None}


def without_structure(b):
    """The block for a page that already holds this mesh structure: all but the triangles and their faces."""
    h, at = header(b); return join(h, [(a, b[i:i + length(a)]) for a, i in slices(h, at) if a["name"] not in ("triangles", "faces")])


def read_header(f):
    """A block file's header, None when there is none."""
    try:
        if (b := oskit.own(f)) is not None: return header(b)[0]
        with open(f, "rb") as h: b = h.read(8); return json.loads(h.read(struct.unpack("<I", b[4:8])[0])) if b[:4] == MAGIC else None
    except (OSError, ValueError, struct.error): return None


def write(f, head, *arrays_, pack=pack, **more):
    """Replaces block file `f` in one step; its version is one above the file's before."""
    v = int((read_header(f) or {}).get("version", 0)) + 1; put(f, pack({"version": v, **head}, *arrays_, **more)); return v


def put(f, b):
    os.makedirs(os.path.dirname(f), exist_ok=True); tmp = f"{f}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as h: h.write(b)
    oskit.patient(os.replace, tmp, f); oskit.remember(f, b)  # Windows: a page may be reading it


def of_viz(d):
    """(positions, stress, triangles, face ids, topology) of a drawing file (viz/<tag>.json), for the checked level."""
    P = np.asarray(d["vertices"], "<f4").reshape(-1, 3); T = np.asarray(d["triangles"], "<u4").reshape(-1, 3); fid = np.asarray(F_ if (F_ := d.get("face_ids")) is not None and len(F_) else np.full(len(T), -1), "<i4")
    if d.get("tri_body") is not None and len(d["tri_body"]): tb = np.asarray(d["tri_body"], np.int64); fid = np.where(tb == 0, fid, _of(tb, fid)).astype("<i4")
    F = d.get("fields") or {}; S = F.get("mises"); return P, S, T, fid, hashlib.sha1(T.tobytes() + fid.tobytes()).hexdigest()[:16]
