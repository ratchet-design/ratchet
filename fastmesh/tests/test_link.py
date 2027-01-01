"""The mesher as the app uses it: a CAD file gives the same mesh whether it is opened or its bytes come with the job, a damaged one is refused,
a moved mesh, which is packed from kept pieces, is the file a fresh packing gives, and an assembly out of one STEP with two bodies is meshed by this mesher at every level, not by the free one that takes over without an error.
Usage: python fastmesh/tests/test_link.py   with the app's Python, the mesher built, and RATCHET_SOLVER_DIR = the folder of external-mesher.json
or python -m pytest fastmesh/tests/test_link.py, which leaves the assembly out when RATCHET_SOLVER_DIR is not set."""
import json, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = next(p for p in (ROOT / "app", ROOT) if (p / "engine.py").is_file())  # beside this folder, or the folder above it
sys.path[:0] = [str(ROOT / "fastmesh"), str(APP / "tests"), str(APP)]
fails = 0


def check(label, ok, note=""):
    global fails
    fails += not ok; print(f"  {label}: {'PASS' if ok else 'FAIL'} {note if not ok else ''}", flush=True)


def files(d):
    from build123d import Align, Box, Cylinder, Pos, export_brep, export_step
    lo = (Align.MIN,) * 3; two = [Box(50, 20, 10, align=lo) - Pos(20, 10, 0) * Cylinder(4, 40), Pos(50, 0, 0) * Box(50, 20, 10, align=lo)]
    export_step(two[0], f"{d}/body0.step"); out = [f"{d}/body0.step"]
    for k, s in enumerate(two): export_brep(s, f"{d}/body{k}.brep"); out.append(f"{d}/body{k}.brep")
    return out


def file_and_bytes(d):
    from fast import link
    link._D.load()
    def mesh(f, data):
        try: a, parts = link.mesh_job({"format": 1, "step": f, "size_mm": 5.0}, data=data); return a["elements"], b"".join(parts)
        except link.Refused as ex: return 0, str(ex)
    for f in files(d):
        n, name = Path(f).read_bytes(), os.path.basename(f); a, b = mesh(f, None), mesh(f, n)
        check(f"{name}: the same mesh from the file and from its bytes", a[0] > 0 and a == b, (a[0], b[0], b[1] if not b[0] else ""))
        if name.endswith(".brep"): continue  # the CAD kernel never comes back from half of one
        c = mesh(f, n[:len(n) // 2]); check(f"{name}: half of the file is refused", c[0] == 0 and "cannot be read" in str(c[1]), c[0] or c[1])


def moved(d):
    """Every tick of a drag: the kept pieces give the bytes of a fresh packing, also after a tick that changes the elements."""
    from build123d import Box, Cylinder, Pos, export_brep, export_step
    from fast import link
    link._D.load(); pack, rounds, seen = link.pack_mesh, link.whole_rounds, []
    def rounds_(faces, X, conn, tri, tri_fid, kept):
        out = rounds(faces, X, conn, tri, tri_fid, kept); seen.append([(out == rounds(faces, X, conn, tri, tri_fid)).all()]); return out
    def pack_(r, ids, kept):
        hit = "parts" in kept; n, parts = pack(r, ids, kept); m, fresh = pack(r, ids); seen[-1] += [hit, n == m and parts == fresh]; return n, parts
    plate = lambda t: Box(60, 30, t) - Pos(-15, 0, 0) * Cylinder(5, 60)
    shapes = [plate(t) for t in (10, 10.1, 10.2, 20, 20.1, 20.2)]  # 20: other elements under the same name and settings, with as many faces
    link.pack_mesh, link.whole_rounds = pack_, rounds_
    try:
        for ending, export in ((".step", export_step), (".brep", export_brep)):
            seen.clear(); ans = []
            for k, s in enumerate(shapes):
                f = f"{d}/plate{k}{ending}"; export(s, f)
                ans.append(link.mesh_job({"format": 1, "step": f, "size_mm": 3.0, "keep": "plate" + ending, "face_ids": [i + 10 for i in range(len(s.faces()))]}, data=Path(f).read_bytes())[0])
            check(f"{ending}: the jump in thickness gives other elements", ans[2]["elements"] != ans[3]["elements"], [a["elements"] for a in ans])
            hits = [h for _, h, _ in seen]
            check(f"{ending}: the drag moves the mesh", all(ans[k]["moved"] for k in (1, 2, 4, 5)), [a["note"] for a in ans])
            check(f"{ending}: the kept pieces are used when only the nodes move, and only then", hits == [False, True, True, False, True, True], hits)
            check(f"{ending}: the same bytes as a fresh packing", all(same for *_, same in seen), seen)
            check(f"{ending}: the same middle nodes with kept edges", all(s[0] for s in seen), seen)
    finally: link.pack_mesh, link.whole_rounds = pack, rounds; link._KEPT.clear()


def cut_round(d):
    """A straight side over 120 degrees of a shaft gets its middle node back, with and without kept edges."""
    import numpy as np
    from build123d import Cylinder
    from fast import link
    c, s = np.cos(np.radians(60)), np.sin(np.radians(60)); faces = link.face_map(Cylinder(5, 20).wrapped)
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopoDS import TopoDS
    side = next(k for k in range(1, 4) if BRepAdaptor_Surface(TopoDS.Face(faces.FindKey(k))).GetType() == GeomAbs_Cylinder)
    P = np.array([[5 * c, -5 * s, 0], [5 * c, 5 * s, 0], [5, 0, 6], [0, 0, 0]])
    X = np.vstack([P] + [(P[i] + P[j]) / 2 for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))]); conn = np.arange(10)[None]; kept = {}
    for name, a in (("fresh", (X, conn, conn[:, :3], np.array([side]))), ("kept", (X, conn, conn[:, :3], np.array([side]), kept)), ("kept again", (X, conn, conn[:, :3], np.array([side]), kept))):
        out = link.whole_rounds(faces, *a)
        check(f"{name}: the middle node is back on the round", np.allclose(out[4], [5, 0, 0]) and np.array_equal(np.delete(out, 4, 0), np.delete(X, 4, 0)), out[4])
    check("flat faces only: nothing changes", link.whole_rounds(faces, X, conn, conn[:, :3], np.array([side % 3 + 1])) is X)


def serve(d):
    """--serve takes the bytes of a BREP as it takes those of a STEP: the answers and meshes of this process, and the same part."""
    import numpy as np
    from fast import link
    link._D.load(); fs = files(d)[:2]; data = b""; own = []
    for f in fs:
        b = Path(f).read_bytes(); job = {"format": 1, "step": os.path.basename(f), "step_bytes": len(b), "size_mm": 5.0}
        data += json.dumps(job).encode() + b"\n" + b; own.append(b"".join(link.mesh_job(job, data=b)[1]))
    p = subprocess.run([sys.executable, "-I", str(ROOT / "fastmesh" / "program.py"), "--serve"], input=data, capture_output=True, timeout=120)
    rest, box = p.stdout, []
    for f, mine in zip(fs, own):
        line, _, rest = rest.partition(b"\n"); a = json.loads(line or b"{}"); n = a.get("mesh_bytes", 0); got, rest = rest[:n], rest[n:]
        check(f"--serve, {os.path.basename(f)}: meshed, as in this process", a.get("code") == 0 and n > 0 and got == mine, a or p.stderr[-300:])
        nodes = int.from_bytes(got[16:24], "little"); X = np.frombuffer(got, "<f8", 3 * nodes, 48 + 8 * nodes).reshape(-1, 3); box.append((X.min(0), X.max(0)))
    check("STEP and BREP: the same part", np.allclose(box[0], box[1], atol=1e-6) and not rest, box)


def assembly(d):
    os.environ.setdefault("RATCHET_EXTERNAL_MESHER", os.path.join(os.environ["RATCHET_SOLVER_DIR"], "external-mesher.json"))  # before the app's tests, which switch it off
    import test_assembly as T
    got, solve = [], T.solve
    def kept(pd): r = solve(pd); got.append((os.path.basename(pd), r[1])); return r
    T.solve = kept; T.bonded(d); check("the bonded bar agrees with the closed form", not T.fails, T.fails)
    for name, res in got:
        for tag, lv in ((res or {}).get("levels") or {}).items():
            m = lv.get("mesher") or {}; check(f"{name}, {tag}: every body is meshed by this mesher", m.get("ran") == "external", m)
    check("both ways to give the bodies were solved at two levels", len(got) == 2 and all(len(r["levels"]) >= 2 for _, r in got if r) and all(r for _, r in got))


def _pytest(f, d):
    before = fails; f(str(d)); assert fails == before, "see the FAIL lines above"


def test_file_and_bytes(tmp_path): _pytest(file_and_bytes, tmp_path)
def test_moved(tmp_path): _pytest(moved, tmp_path)
def test_cut_round(tmp_path): _pytest(cut_round, tmp_path)
def test_serve(tmp_path): _pytest(serve, tmp_path)


def test_assembly_link(tmp_path):
    import pytest
    if not os.environ.get("RATCHET_SOLVER_DIR"): pytest.skip("RATCHET_SOLVER_DIR is not set")
    _pytest(assembly, tmp_path)


if __name__ == "__main__":
    for f in (file_and_bytes, moved, cut_round, serve, assembly):
        print(f.__name__, flush=True)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d: f(d)
    print(f"{fails} failed" if fails else "all passed"); sys.exit(bool(fails))
