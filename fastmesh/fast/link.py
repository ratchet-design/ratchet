"""The mesher behind its command line (../program.py): a job and a CAD file in, a mesh file out.

    --job job.json   one job, then the process ends. stdout: `@progress <0 to 100> <words>`, `@reason <sentence>`. Exit code: 0 meshed,
                     3 this shape or job is refused, 1 anything else.
    --serve          stays alive: one job (JSON) per line on stdin, one answer (JSON) per line on stdout, until stdin closes. The CAD file
                     follows the line of its job ("step_bytes"), the mesh file the line of its answer ("mesh_bytes"), and no file is opened:
                     on Windows the virus scanner holds up the first open of every new file. A job with "result" gets the mesh there.

The job, the answers and the mesh file are described for every mesher in the contract of the app ("Meshers"); write_mesh() is the format.
A job with "keep": "<name>" keeps its mesh under that name, and the next job with the same name and settings moves it onto its shape.
"""
import io
import json
import os
import struct
import sys
import time
import traceback

import numpy as np

from . import contender_fast as _D

FORMAT = 1  # of the job
MAGIC, VERSION = b"MESHFIL1", 1  # of the mesh file
KEYS = {"format", "step", "step_bytes", "result", "size_mm", "curvature_pts", "local", "split_planes", "face_ids", "keep"}
GAP_MAX = 0.01  # of the part's diagonal: how far an edge or a corner may lie off its face
KEPT_MAX = 8  # meshes kept for a move, the oldest goes first
MAX_STEP_BYTES = 1 << 30  # the largest STEP file the link takes: 1 GiB
STATE = ("curv", "split", "local", "anchor", "cache", "mesh", "anchor_lazy")
_KEPT = {}


class Refused(Exception):
    """This job gets no mesh here (code 3); the text says why."""


def read_shape(path, data=None):
    """The CAD file of a job: STEP, or BREP by its ending. data: its bytes, when they came with the job."""
    if path.lower().endswith(".brep"):
        from OCP.BRep import BRep_Builder
        from OCP.BRepTools import BRepTools
        from OCP.TopoDS import TopoDS_Shape
        s = TopoDS_Shape()
        done = BRepTools.Read_s(s, *((path,) if data is None else (io.BytesIO(data),)), BRep_Builder())  # from a file it says whether it worked, from bytes it says nothing (None)
        if done is False or s.IsNull(): raise Refused("the BREP file cannot be read")
        return s
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    r = STEPControl_Reader()
    if (r.ReadFile(path) if data is None else r.ReadStream(os.path.basename(path), io.BytesIO(data))) != IFSelect_RetDone: raise Refused("the STEP file cannot be read")
    r.TransferRoots(); s = r.OneShape()
    if s is None or s.IsNull(): raise Refused("the STEP file holds no shape")
    return s


def face_map(shape):
    """The faces of a shape: number k (from 1) is FindKey(k)."""
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as FaceMap
    m = FaceMap(); TopExp.MapShapes_s(shape, TopAbs_FACE, m)
    return m


def check_gaps(shape):
    """Refuse a part whose edges lie off their faces (a damaged file): its mesh would follow the edges here and the faces there, and nothing
    in the mesh itself shows it. The reader widens the tolerance of an edge or a corner to the gap it finds."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.ShapeAnalysis import ShapeAnalysis_ShapeTolerance
    gap = ShapeAnalysis_ShapeTolerance().Tolerance(shape, 1)
    if gap < 1e-3: return
    b = Bnd_Box(); BRepBndLib.Add_s(shape, b, False)
    diag = max(b.SquareExtent() ** 0.5 - 12 ** 0.5 * gap, 0.0)  # the box holds the tolerance too
    if gap > GAP_MAX * diag: raise Refused(f"edges and faces of the CAD part do not meet: they lie up to {gap:.3g} mm apart, its data is damaged")


def _local(entries, size, faces_of):
    """The job's `local` in the form of cold_mesh, sizes as parts of the global size."""
    out = []
    for e in entries:
        kind = next((k for k in ("faces", "box", "grid") if k in e), None)
        if kind is None or set(e) - {kind, "size_mm"}: raise Refused(f"it does not know this local size: {', '.join(sorted(e))}")
        if kind == "faces":
            bad = sorted(f for f in e["faces"] if f not in faces_of)
            if bad: raise Refused(f"local size: the shape has no face {', '.join(map(str, bad))}")
            w, s = [k for f in e["faces"] for k in faces_of[f]], e["size_mm"]
        elif kind == "box":
            w, s = {a: (float(lo), float(hi)) for a, (lo, hi) in e["box"].items()}, e["size_mm"]
        else:
            g = e["grid"]; v = np.asarray(g["sizes"], dtype=float).reshape(g["counts"])
            w, s = {"grid": 1, "lo": tuple(map(float, g["lo"])), "d": float(g["step"]), "v": v}, v.min()
        out.append((w, float(s) / size))
    return out


def mesh_job(job, say=lambda share, words: None, data=None):
    """Mesh one job. data: the bytes of its CAD file, None to open it. -> (the answer of a meshed job, its mesh file in pieces: none when the
    job names a file for it, which is then written). Raises Refused."""
    t0 = time.perf_counter()
    if not isinstance(job, dict): raise ValueError("the job is not a JSON object")
    if int(job.get("format", FORMAT)) > FORMAT: raise Refused("the job is made for a newer version of the mesher")
    if new := set(job) - KEYS: raise Refused(f"it does not know the job entry {', '.join(sorted(new))}")
    size = float(job["size_mm"]); target = job.get("result"); name = job.get("keep")
    if not size > 0: raise ValueError(f"size_mm {size:g}")
    say(5, "Reading the shape")
    shape = read_shape(job["step"], data); check_gaps(shape); faces = face_map(shape); nf = faces.Extent()
    ids = job.get("face_ids") or list(range(1, nf + 1))
    if len(ids) != nf: raise Refused(f"the job names {len(ids)} faces and the shape has {nf}")
    faces_of = {}
    for k, i in enumerate(ids, 1):
        if i is not None: faces_of.setdefault(int(i), []).append(k)
    key = json.dumps([size] + [job.get(k) or None for k in ("curvature_pts", "local", "split_planes")] + [ids], sort_keys=True)
    had = _KEPT.pop(name, None) if name else None
    S = _D._S; S.update(post=None, bodies=[], mates=None, anchor=None, cache=None, mesh=None, anchor_lazy=None, curv=int(job.get("curvature_pts") or 0),
                        split=job.get("split_planes") or [], local=_local(job.get("local") or [], size, faces_of))
    move = had is not None and had[0] == key
    if move: S.update(had[1])
    packed = had[2] if move else {}  # what the last job of this name worked out for its elements: pack_mesh() and whole_rounds()
    del had
    say(15, "Meshing")
    try:
        r = _D.mesh(shape, {"step": os.path.basename(job["step"]), "kind": "update" if move else "cold", "size_mm": size})
        if name:
            _KEPT[name] = (key, {k: S.get(k) for k in STATE}, packed)
            while len(_KEPT) > KEPT_MAX: del _KEPT[next(iter(_KEPT))]
    except _D.NotMeshed as ex:
        why = ex.__cause__
        if not isinstance(why, (RuntimeError, ValueError, ArithmeticError)): raise
        raise Refused((str(why).splitlines() or [""])[0][:200] or type(why).__name__) from ex
    finally:
        _D._drop()
    say(90, "Writing the mesh")
    topo = (r["conn"], r["tri"], r["tri_fid"], r["fn"])  # `moved` alone does not say that the elements are the old ones: a local remesh counts as moved too
    if not (len(r["X"]) == packed.get("n") and all(a is b for a, b in zip(topo, packed["topo"]))):  # the mesher hands back the same arrays when it only moved the nodes, and never writes into them
        packed.clear(); packed.update(n=len(r["X"]), topo=topo)
    r = {**r, "X": whole_rounds(faces, r["X"], *topo[:3], packed)}
    n, parts = pack_mesh(r, np.array([-1] + [-1 if i is None else int(i) for i in ids], dtype=np.int64), packed)
    if target:
        with open(target + ".tmp", "wb") as f: f.writelines(parts)
        os.replace(target + ".tmp", target); parts = []
    return {"code": 0, "moved": bool(S["moved"]), "nodes": n, "elements": len(r["conn"]), "mesh_bytes": sum(len(p) for p in parts),
            "seconds": round(time.perf_counter() - t0, 4), "note": r["note"]}, parts


def whole_rounds(faces, X, conn, tri, tri_fid, kept=None):
    """X with the middle nodes of cut rounds back at their true place. An inverted element gets straight sides (post_fast, move_fast and others), and a
    straight side over more than 100 degrees of a convex round runs through the material: a thin shaft loses much of its volume to a few of them, and
    nothing in the mesh shows it. With its true middle node the element is inverted again, so the caller sees it and asks for finer elements there. faces: face_map() of the shape.
    kept: a dict that lives as long as these very conn, tri and tri_fid; the edges of the curved faces stay in it, their radii are read anew each time."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt
    small = np.full(faces.Extent() + 1, np.inf)  # the smallest radius of each face
    for k in range(1, len(small)):
        face = TopoDS.Face(faces.FindKey(k)); a = BRepAdaptor_Surface(face, False); kind = a.GetType()
        if kind == GeomAbs_Plane: continue
        if kind == GeomAbs_Cylinder: small[k] = a.Cylinder().Radius(); continue
        if kind == GeomAbs_Sphere: small[k] = a.Sphere().Radius(); continue
        if kind == GeomAbs_Torus: small[k] = a.Torus().MinorRadius(); continue
        a = BRepAdaptor_Surface(face, True)  # with the bounds of the face, which cost more than the rest
        c = BRepLProp_SLProps(a, 2, 1e-9); most = 0.0
        for u in np.linspace(a.FirstUParameter(), a.LastUParameter(), 5).tolist():
            for v in np.linspace(a.FirstVParameter(), a.LastVParameter(), 5).tolist():
                c.SetParameters(u, v)
                if c.IsCurvatureDefined(): most = max(most, abs(c.MaxCurvature()), abs(c.MinCurvature()))
        small[k] = 0.5 / max(most, 1e-9)  # half of it: a free-form face bends more between those 5 x 5 places
    curved = np.isfinite(small)
    if not curved.any(): return X
    kept = {} if kept is None else kept
    if "edges" not in kept or not np.array_equal(kept["edges"][0], curved):  # a face can turn from flat to curved while the elements stay
        f = np.maximum(np.asarray(tri_fid, dtype=np.int64), 0); t = np.flatnonzero(curved[f])
        kept["edges"] = curved, np.asarray(tri)[t][:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), np.repeat(f[t], 3)
    _, e, f = kept["edges"]
    d = X[e[:, 0]] - X[e[:, 1]]; on = np.flatnonzero(np.einsum("ij,ij->i", d, d) > ((1.53 * small) ** 2)[f])  # a chord over 100 degrees is 1.53 radii long
    if not len(on): return X
    n = len(X); code = lambda q: q.min(1).astype(np.int64) * n + q.max(1)
    want, first = np.unique(code(e[on]), return_index=True); face = f[on][first]; ends = np.zeros(n, dtype=bool); ends[e[on]] = True
    el = np.flatnonzero(ends[conn[:, :4]].sum(1) > 1); out = X
    for i, j, k in ((0, 1, 4), (1, 2, 5), (0, 2, 6), (0, 3, 7), (1, 3, 8), (2, 3, 9)):
        q = conn[el][:, [i, j]]; at = np.minimum(np.searchsorted(want, code(q)), len(want) - 1); hit = np.flatnonzero(want[at] == code(q)); q = q[hit]
        M = X[conn[el[hit], k]]; L = np.linalg.norm(X[q[:, 0]] - X[q[:, 1]], axis=1)
        for h in np.flatnonzero(np.linalg.norm(M - (X[q[:, 0]] + X[q[:, 1]]) / 2, axis=1) < 1e-9 * L).tolist():
            pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*M[h].tolist()), BRep_Tool.Surface_s(TopoDS.Face(faces.FindKey(int(face[at[hit[h]]])))))
            if not pr.NbPoints() or pr.LowerDistance() <= 0.233 * L[h]: continue
            g = pr.NearestPoint(); p = np.array([g.X(), g.Y(), g.Z()]); row = conn[el[hit[h]]]
            if (p - M[h]) @ (M[h] - X[row[:4]].mean(0)) <= 0: continue  # the round of a hole: the chord runs through the air
            if out is X: out = X.copy()
            out[row[k]] = p
    return out


def pack_mesh(r, ids, kept=None):
    """(its nodes, the mesh file in pieces). Little endian: header, node numbers, coordinates, tet10 rows (node order of C3D10), outside triangles with their CAD
    face, and the nodes of each CAD face. ids: the number the caller gives to CAD face k, at place k (place 0 and faces without one: -1).
    kept: a dict that lives as long as the elements, the outside triangles, the face nodes and the ids of r stay the same: all but the coordinates is packed once into it."""
    if kept and "parts" in kept:
        n, used, parts = kept["parts"]; X = r["X"] if used is None else r["X"][used]
        return n, [*parts[:2], np.ascontiguousarray(X, dtype="<f8").tobytes(), *parts[2:]]
    X, conn, tri = r["X"], r["conn"], r["tri"]
    used = np.zeros(len(X), dtype=bool); used[conn] = True
    if used.all(): num = np.arange(1, len(X) + 1, dtype=np.int64)
    else: num = np.cumsum(used); X = X[used]
    tf = ids[np.maximum(np.asarray(r["tri_fid"], dtype=np.int64), 0)]
    n = len(X)
    keys = []  # one int64 per (face, node), face * (n + 1) + node: sorts as the pairs do, and a 1-D unique is many times faster than axis=0
    for f, nodes in r["fn"].items():
        i = int(ids[f]) if 0 < f < len(ids) else -1
        if i < 0: continue
        nodes = np.fromiter(nodes, np.int64, len(nodes)) if isinstance(nodes, (set, frozenset)) else np.asarray(nodes, dtype=np.int64)
        keys.append(i * (n + 1) + num[nodes[used[nodes]]])
    key = np.unique(np.concatenate(keys)) if keys else np.empty(0, dtype=np.int64)
    pairs = np.stack([key // (n + 1), key % (n + 1)], axis=1)
    parts = [struct.pack("<8sIIQQQQ", MAGIC, VERSION, 0, n, len(conn), len(tri), len(pairs))] + [
        np.ascontiguousarray(a, dtype=kind).tobytes() for a, kind in
        ((np.arange(1, n + 1), "<i8"), (X, "<f8"), (num[conn], "<i8"), (np.column_stack([num[tri], tf]), "<i8"), (pairs, "<i8"))]
    if kept is not None: kept["parts"] = n, None if used.all() else used, parts[:2] + parts[3:]
    return n, parts


def _answer(job, say=lambda share, words: None, data=None):
    """mesh_job(), and an answer without a mesh when there is none"""
    try: return mesh_job(job, say, data)
    except Refused as ex: return {"code": 3, "reason": str(ex)}, []
    except Exception as ex:  # not the shape's fault: the whole story goes to stderr
        traceback.print_exc()
        return {"code": 1, "reason": f"{type(ex).__name__}: {ex}".splitlines()[0][:200]}, []


def main(argv):
    out = os.fdopen(os.dup(1), "wb"); os.dup2(2, 1); sys.stdout = sys.stderr  # the CAD library prints on stdout

    def put(line, parts=()): out.write(line.encode() + b"\n"); out.writelines(parts); out.flush()

    if argv[:1] == ["--job"] and len(argv) == 2:
        _D.load()
        try:
            with open(argv[1], encoding="utf-8") as f: job = json.load(f)
            job["result"]
        except (OSError, ValueError, KeyError, TypeError) as ex: a = {"code": 1, "reason": f"the job file cannot be read ({type(ex).__name__})"}
        else: a, _ = _answer(job, lambda share, words: put(f"@progress {share} {words}"))
        put("@progress 100 Meshed" if not a["code"] else f"@reason {a['reason']}")
        return a["code"]
    if argv == ["--serve"]:
        _D.load(); _D.warm()
        for line in sys.stdin.buffer:
            if not line.strip(): continue
            try: job = json.loads(line); n = job.get("step_bytes")
            except (ValueError, AttributeError): put(json.dumps({"code": 1, "reason": "the job is not a JSON object"})); continue
            if n is not None and (type(n) is not int or not 0 <= n <= MAX_STEP_BYTES):
                # how many bytes follow is not known: the next line could be anywhere in them, so the link ends here
                put(json.dumps({"code": 1, "reason": f"step_bytes must be a whole number from 0 to {MAX_STEP_BYTES}"})); return 1
            data = None if n is None else sys.stdin.buffer.read(n)
            if data is not None and len(data) != n:
                put(json.dumps({"code": 1, "reason": f"the STEP file ended after {len(data)} of {n} bytes"})); return 1
            a, parts = _answer(job, data=data)
            put(json.dumps(a), parts)
        return 0
    print("use: --job <job.json> | --serve", file=sys.stderr)
    return 1
