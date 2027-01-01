"""Compare a mesher with Gmsh on the parts of parts100.json (fetch them first: fetch_parts.py).

Run with the app's environment:  pixi run --frozen --manifest-path <the app's pixi.toml> python fastmesh/bench/compare.py --mesher fastmesh

A mesher is "gmsh", "fastmesh" (= step_mesh), or "module[:function]" for fastmesh/fast/<module>.py. The function (default
mesh_step) takes (step_path, size_mm) and returns {"X": (n, 3) array, "conn": (m, 10) tet10 rows of X in Gmsh node order};
an optional "note" is kept in the row, and an optional warm() of the module is called before the clock starts.
Each part runs in its own process with a time limit. Gmsh rows are cached (same part, size, Gmsh version, metrics).
Outputs: <out>/<mesher>-<level>.jsonl (one row per part) and <out>/<mesher>-<level>.md (the table and the summary).

Bar per part: finished, worst and 1st-percentile quality not under Gmsh's, node count within 20 % of Gmsh's, no inverted
element. Where Gmsh itself fails, the part passes when it finishes without an inverted element.
"""
import argparse
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.environ.get("RATCHET_TESTPARTS") or os.path.join(os.path.expanduser("~"), "ratchet-testparts")
METRICS = "1"  # raise when a metric or the Gmsh reference changes: cached Gmsh rows are then run again
MID = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (2, 3): 8, (1, 3): 9}  # gmsh tet10 midside column per corner edge


# --- the Gmsh reference: what app/engine.py meshgmsh + meshbody do with the default setup (curvature_pts 0, serial Delaunay)
def gmsh_mesh(step_path, size_mm):
    import gmsh
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(os.path.abspath(step_path)); gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMin", size_mm); gmsh.option.setNumber("Mesh.MeshSizeMax", size_mm)
        for k in ("General.NumThreads", "Mesh.MaxNumThreads1D", "Mesh.MaxNumThreads2D", "Mesh.MaxNumThreads3D", "Mesh.Algorithm3D"):
            gmsh.option.setNumber(k, 1)
        for dim in (1, 2, 3):
            gmsh.model.mesh.generate(dim)
        gmsh.model.mesh.setOrder(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        en = gmsh.model.mesh.getElementsByType(11)[1]
    finally:
        gmsh.finalize()
    if not len(en):
        raise RuntimeError("gmsh produced no tet10 elements")
    tags = np.array(tags, dtype=np.int64); srt = np.argsort(tags)
    used, conn = np.unique(np.array(en, dtype=np.int64), return_inverse=True)
    X = np.array(xyz).reshape(-1, 3)[srt[np.searchsorted(tags[srt], used)]]
    conn = conn.reshape(-1, 10)
    n = 0  # the engine puts the midside nodes of an inverted curved tet back on its straight edges, and repeats
    for _ in range(6):
        bad = np.nonzero(inverted(X[conn]))[0]
        if not len(bad):
            break
        n += len(bad)
        for (i, j), k in MID.items():
            X[conn[bad, k]] = (X[conn[bad, i]] + X[conn[bad, j]]) / 2
    return {"X": X, "conn": conn, "note": f"{n} tets straightened" if n else ""}


# --- metrics
def _dn(points):
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    out = np.zeros((len(points), 10, 3))
    for p, L in enumerate(points):
        for i in range(4):
            out[p, i] = (4 * L[i] - 1) * dL[i]
        for (i, j), k in MID.items():
            out[p, k] = 4 * (L[j] * dL[i] + L[i] * dL[j])
    return out


def _dets(P, dn):  # (elements, points) Jacobian determinants
    return np.linalg.det(np.einsum("eni,pnj->epij", P, dn, optimize=True))


def _jacobian_points():  # corners, edge midpoints, centroid and CalculiX's 4 integration points (app/engine.py inverted)
    a, b = 0.5854101966, 0.1381966011
    e = np.eye(4)
    return [e[i] for i in range(4)] + [(e[i] + e[j]) / 2 for i, j in MID] + [np.full(4, .25)] + [np.roll([a, b, b, b], i) for i in range(4)]


def inverted(P, chunk=20000):  # P (elements, 10, 3): nonpositive or degenerate Jacobian anywhere it is sampled
    dn = _dn(_jacobian_points())
    bad = np.zeros(len(P), bool)
    for s in range(0, len(P), chunk):
        Q = P[s:s + chunk]
        vol6 = np.einsum("ij,ij->i", np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]), Q[:, 3] - Q[:, 0])
        l2 = np.maximum.reduce([((Q[:, j] - Q[:, i]) ** 2).sum(1) for i, j in MID])
        bad[s:s + chunk] = (vol6 <= 1e-6 * l2 * np.sqrt(l2)) | (_dets(Q, dn) <= 0).any(1)
    return bad


def volume(P, chunk=20000):  # of curved tet10: 5-point rule, exact for the cubic det J
    e = np.eye(4)
    pts = [np.full(4, .25)] + [np.full(4, 1 / 6) + e[i] / 3 for i in range(4)]
    w = np.array([-4 / 5] + [9 / 20] * 4) / 6
    dn = _dn(pts)
    return float(sum((_dets(P[s:s + chunk], dn) @ w).sum() for s in range(0, len(P), chunk)))


def shape_quality(C):  # corner tets (n, 4, 3): 1 regular, 0 flat, negative inverted (app/engine.py tet_quality)
    E = C[:, :, None, :] - C[:, None, :, :]
    sl6 = (E ** 2).sum(axis=(1, 2, 3)) / 2
    vol = np.einsum("ij,ij->i", C[:, 1] - C[:, 0], np.cross(C[:, 2] - C[:, 0], C[:, 3] - C[:, 0])) / 6
    den = np.sqrt(sl6 / 6) ** 3
    return np.divide(6 * np.sqrt(2) * vol, den, out=np.zeros_like(vol), where=den > 0)


def dihedrals(C):  # (n, 6) angles in degrees of the corner tets
    n = []
    for i in range(4):  # outward normal of the face opposite corner i (for a positive tet)
        a, b, c = [j for j in range(4) if j != i]
        v = np.cross(C[:, b] - C[:, a], C[:, c] - C[:, a])
        flip = np.einsum("ij,ij->i", v, C[:, i] - C[:, a]) > 0
        v[flip] = -v[flip]
        n.append(v / np.maximum(np.linalg.norm(v, axis=1), 1e-300)[:, None])
    return np.stack([np.degrees(np.arccos(np.clip(-(n[i] * n[j]).sum(1), -1, 1))) for i in range(4) for j in range(i + 1, 4)], 1)


def boundary_points(X, conn):
    """Points on the curved boundary of the mesh: its nodes, and 4 points inside every boundary face."""
    F = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    mid = {frozenset(e): k for e, k in MID.items()}
    tri = np.concatenate([conn[:, [a, b, c, mid[frozenset((a, b))], mid[frozenset((b, c))], mid[frozenset((c, a))]]] for a, b, c in F])
    key = np.sort(tri[:, :3], axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    tri = tri[cnt[inv.ravel()] == 1]
    pts = [X[np.unique(tri)]]
    for u, v in ((1 / 3, 1 / 3), (1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)):
        L = np.array([1 - u - v, u, v])
        N = np.concatenate([L * (2 * L - 1), 4 * L * np.roll(L, -1)])  # corners, then edges 01, 12, 20
        pts.append(np.einsum("n,fni->fi", N, X[tri]))
    return np.concatenate(pts)


def tessellate(shape, deflection):
    """Triangles (t, 3, 3) of the CAD surface, and how many faces OCC could not triangulate."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopLoc import TopLoc_Location
    BRepMesh_IncrementalMesh(shape.wrapped, deflection, False, 0.2, True)
    out, missing = [], 0
    for f in shape.faces():
        loc = TopLoc_Location()
        tr = BRep_Tool.Triangulation_s(f.wrapped, loc)
        if tr is None:
            missing += 1
            continue
        T = loc.Transformation()
        P = np.array([tr.Node(i).Transformed(T).Coord() for i in range(1, tr.NbNodes() + 1)])
        I = np.array([tr.Triangle(i).Get() for i in range(1, tr.NbTriangles() + 1)]) - 1
        out.append(P[I])
    return np.concatenate(out), missing


def _tri_dist2(P, A, B, C):
    """Squared distance of each point (p, 3) to each triangle (t, 3) -> (p, t). Ericson, Real-Time Collision Detection 5.1.5."""
    ab, ac = B - A, C - A
    ap = P[:, None, :] - A[None]
    d1 = (ap * ab).sum(-1); d2 = (ap * ac).sum(-1)
    aa = (ab * ab).sum(-1); bb = (ac * ac).sum(-1); c = (ab * ac).sum(-1)
    d3 = d1 - aa; d4 = d2 - c; d5 = d1 - c; d6 = d2 - bb
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(den == 0, 1, den)
    v = vb / den; w = vc / den  # inside the face
    def put(m, nv, nw):
        nonlocal v, w
        v = np.where(m, nv, v); w = np.where(m, nw, w)
    div = lambda a, b: a / np.where(b == 0, 1, b)
    s = div(d4 - d3, (d4 - d3) + (d5 - d6))
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), 1 - s, s)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 0, div(d2, d2 - d6))
    put((d6 >= 0) & (d5 <= d6), 0, 1)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), div(d1, d1 - d3), 0)
    put((d3 >= 0) & (d4 <= d3), 1, 0)
    put((d1 <= 0) & (d2 <= 0), 0, 0)
    q = ap - v[..., None] * ab[None] - w[..., None] * ac[None]
    return (q * q).sum(-1)


def max_distance(points, tri):
    """Largest of the points' distances to the triangle soup (a box tree, walked for all points at once)."""
    from scipy.spatial import cKDTree
    best = cKDTree(tri.reshape(-1, 3)).query(points)[0] ** 2  # upper bound: the nearest tessellation vertex
    cen = tri.mean(1)
    lo, hi = tri.min(1), tri.max(1)
    stack = [(np.arange(len(tri)), np.arange(len(points)))]
    while stack:
        t, p = stack.pop()
        a, b = lo[t].min(0), hi[t].max(0)
        g = np.maximum(np.maximum(a - points[p], points[p] - b), 0)
        p = p[((g * g).sum(1) < best[p]) & (best[p] > 1e-20)]
        if not len(p):
            continue
        if len(t) <= 48:
            for s in range(0, len(p), 2000):
                q = p[s:s + 2000]
                best[q] = np.minimum(best[q], _tri_dist2(points[q], tri[t, 0], tri[t, 1], tri[t, 2]).min(1))
            continue
        ax = int(np.argmax(np.ptp(cen[t], axis=0)))
        o = t[np.argsort(cen[t, ax], kind="stable")]
        stack += [(o[:len(o) // 2], p), (o[len(o) // 2:], p)]
    return float(np.sqrt(best.max()))


def measure(X, conn, step_path):
    from build123d import import_step
    P = X[conn]
    C = P[:, :4]
    q = shape_quality(C)
    ang = dihedrals(C)
    shape = import_step(step_path)
    cad_vol = float(sum(s.volume for s in shape.solids()))
    bb = shape.bounding_box()
    diag = float(np.linalg.norm([bb.size.X, bb.size.Y, bb.size.Z]))
    tri, missing = tessellate(shape, 2e-5 * diag)
    row = {"nodes": int(len(np.unique(conn))), "elements": int(len(conn)),
           "q_min": float(q.min()), "q_p1": float(np.percentile(q, 1)),
           "dih_min": float(ang.min()), "dih_max": float(ang.max()),
           "inverted": int(inverted(P).sum()),
           "vol_err_pct": 100 * abs(volume(P) - cad_vol) / cad_vol,
           "dist_mm": max_distance(boundary_points(X, conn), tri)}
    if missing:
        row["faces_not_tessellated"] = missing
    return row


# --- one part in its own process
def optout():
    """Both meshers run outside Windows power throttling, so their times compare."""
    sys.path.insert(0, os.path.dirname(HERE))
    import hq
    hq.optout()


def resolve(mesher):
    if mesher == "gmsh":
        import gmsh  # noqa: F401
        return gmsh_mesh
    mod, _, fn = ("step_mesh" if mesher == "fastmesh" else mesher).partition(":")
    m = importlib.import_module("fast." + mod)
    if hasattr(m, "warm"):
        m.warm()
    return getattr(m, fn or "mesh_step")


def child(mesher, step_path, size_mm, out):
    row = {"stage": "import"}

    def save():
        with open(out, "w", encoding="utf-8") as f:
            json.dump(row, f)
    try:
        save()
        optout()
        fn = resolve(mesher)
        from build123d import import_step  # noqa: F401 - both meshers' imports are outside the clock
        row["stage"] = "mesh"; save()
        t = time.perf_counter()
        r = fn(step_path, size_mm)
        row["time_s"] = time.perf_counter() - t
        X = np.asarray(r["X"], float); conn = np.asarray(r["conn"], np.int64).reshape(-1, 10)
        if r.get("note"):
            row["note"] = str(r["note"])[:100]
        if not len(conn):
            raise RuntimeError("no elements")
        row["finished"] = True; row["stage"] = "measure"; save()
        row.update(measure(X, conn, step_path))
        row["stage"] = "done"
    except BaseException as e:
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    save()


def run_part(mesher, step_path, size_mm, limit_s):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "row.json")
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", mesher, step_path, repr(size_mm), out],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=tmp)
        err = ""
        try:
            p.wait(limit_s)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
            err = f"time limit {limit_s:g} s"
        try:
            with open(out, encoding="utf-8") as f:
                row = json.load(f)
        except (OSError, ValueError):
            row = {"stage": "start"}
    if not err and row.get("stage") != "done" and "error" not in row:
        err = f"process died (exit {p.returncode})"
    if err:
        row["error"] = f"{err} in {row.get('stage')}"
    row.setdefault("finished", False)
    return row


# --- table
def bar(r, g):
    """'' when the row passes, else the reasons."""
    if not r.get("finished"):
        return "not finished"
    if r.get("stage") != "done":
        return "not measured"
    why = []
    if r["inverted"]:
        why.append(f"{r['inverted']} inverted")
    if g.get("stage") == "done":
        if r["q_min"] < g["q_min"] - 1e-9:
            why.append("worst q")
        if r["q_p1"] < g["q_p1"] - 1e-9:
            why.append("p1 q")
        if abs(r["nodes"] / g["nodes"] - 1) > 0.2:
            why.append(f"nodes {100 * (r['nodes'] / g['nodes'] - 1):+.0f} %")
    return ", ".join(why)


COLS = [("part", "name", "{}"), ("class", "class", "{}"), ("size mm", "size_mm", "{:.3g}"), ("fin", "finished", "{}"), ("time s", "time_s", "{:.2f}"),
        ("nodes", "nodes", "{}"), ("elements", "elements", "{}"), ("q min", "q_min", "{:.3f}"), ("q p1", "q_p1", "{:.3f}"),
        ("dih min", "dih_min", "{:.1f}"), ("dih max", "dih_max", "{:.1f}"), ("inv", "inverted", "{}"), ("dist mm", "dist_mm", "{:.3g}"),
        ("vol err %", "vol_err_pct", "{:.3g}"), ("bar", "bar", "{}")]


def report(mesher, level, rows):
    ok = [r for r in rows if r["bar"] == "pass"]
    done = [r for r in rows if r.get("stage") == "done"]
    med = lambda k: float(np.median([r[k] for r in done])) if done else float("nan")
    lines = [f"# {mesher} against Gmsh, {level} size, {len(rows)} parts", "",
             f"- pass {len(ok)} of {len(rows)}; finished {sum(bool(r['finished']) for r in rows)}; with inverted elements {sum(bool(r.get('inverted')) for r in rows)}",
             f"- medians over measured parts: time {med('time_s') if done else 0:.2f} s, worst q {med('q_min'):.3f}, p1 q {med('q_p1'):.3f}, volume error {med('vol_err_pct'):.3g} %",
             "- by class: " + ", ".join(f"{c} {sum(r['bar'] == 'pass' for r in rows if r['class'] == c)}/{sum(r['class'] == c for r in rows)}" for c in sorted({r['class'] for r in rows})),
             "", "| " + " | ".join(c[0] for c in COLS) + " |", "|" + "---|" * len(COLS)]
    for r in rows:
        cells = []
        for _, k, f in COLS:
            v = r.get(k)
            cells.append("" if v is None else ("yes" if v else "NO") if k == "finished" else f.format(v))
        if r.get("error"):
            cells[-1] += " (" + r["error"].replace("|", "/").replace("\n", " ")[:90] + ")"
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mesher", required=True)
    ap.add_argument("--level", choices=("preview", "fine"), default="preview")
    ap.add_argument("--parts", help="comma list of part names or classes (default: all)")
    ap.add_argument("--timeout", type=float, default=300, help="seconds per part, mesh and measure")
    ap.add_argument("--list", default=os.path.join(HERE, "parts100.json"))
    ap.add_argument("--out", default=os.path.join(STORE, "results"))
    ap.add_argument("--rerun-gmsh", action="store_true")
    ap.add_argument("--rerun", action="store_true", help="mesh again parts that already have a row (after changing the mesher)")
    a = ap.parse_args()
    with open(a.list, encoding="utf-8") as f:
        parts = json.load(f)["parts"]
    if a.parts:
        want = set(a.parts.split(","))
        parts = [p for p in parts if p["name"] in want or p["class"] in want]
    if not parts:
        sys.exit("no parts selected")
    os.makedirs(os.path.join(a.out, "gmsh-cache"), exist_ok=True)
    from importlib.metadata import version
    gmsh_ver = version("gmsh")
    rows, jl = [], os.path.join(a.out, f"{a.mesher.replace(':', '.')}-{a.level}.jsonl")
    done = {}   # rows of an earlier run: a part with one is not meshed again
    if os.path.isfile(jl):
        with open(jl, encoding="utf-8") as f:
            text = f.read()
        for line in text.splitlines():
            try:
                old = json.loads(line)
                done[old["name"]] = old
            except (ValueError, KeyError):
                pass   # the line a stopped run left half written
        if text and not text.endswith("\n"):
            with open(jl, "a", encoding="utf-8") as f:
                f.write("\n")
    for i, p in enumerate(parts):
        step = os.path.join(STORE, "parts", p["name"] + ".step")
        size = p["size_preview_mm" if a.level == "preview" else "size_fine_mm"]
        if not os.path.isfile(step):
            sys.exit(f"{step} is missing: run fetch_parts.py")
        with open(step, "rb") as f:
            data = re.sub(rb"FILE_NAME\(.*?\);", b"", f.read(), flags=re.S)   # its timestamp changes on a rebuild
            key = hashlib.sha1(data + f"|{size!r}|{gmsh_ver}|{METRICS}".encode()).hexdigest()
        cache = os.path.join(a.out, "gmsh-cache", key + ".json")
        if os.path.isfile(cache) and not a.rerun_gmsh:
            with open(cache, encoding="utf-8") as f:
                g = json.load(f)
        else:
            g = run_part("gmsh", step, size, a.timeout)
            if not g.get("error", "").startswith("time limit"):   # a longer limit or a quieter PC can still finish it
                with open(cache + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(g, f)
                os.replace(cache + ".tmp", cache)
        old = done.get(p["name"])
        kept = not a.rerun and old is not None and old.get("size_mm") == size and old.get("key", key) == key
        r = old if kept else dict(g) if a.mesher == "gmsh" else run_part(a.mesher, step, size, a.timeout)
        r.update(name=p["name"], size_mm=size, level=a.level, mesher=a.mesher, key=key)
        r["class"] = p["class"]
        r["bar"] = bar(r, g) or "pass"
        rows.append(r)
        if not kept:
            with open(jl, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
        print(f"[{i + 1}/{len(parts)}] {p['name']}: {r['bar']}" + (f" ({r['error']})" if r.get("error") else ""), flush=True)
    md = jl[:-6] + ".md"
    with open(md, "w", encoding="utf-8", newline="\n") as f:
        f.write(report(a.mesher, a.level, rows))
    print("pass", sum(r["bar"] == "pass" for r in rows), "of", len(rows), "->", md)


if __name__ == "__main__":
    main()
