"""Two loads that move the same face as a rigid body: both reach the part. CalculiX keeps a node in its first *RIGID BODY and drops it from every later one
without a word, so of two forces on one face only the first one acted. Checked as a sum: the answer to both loads is the sum of the answers to each one."""
import json, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import testkit

BLOCK = "from build123d import Box, Align\npart = Box(40, 20, 10, align=(Align.MIN, Align.MIN, Align.MIN))\n"
face = lambda x: {"plane": {"axis": "x", "at": x}}
part = lambda lo, hi: {"box": {"x": [39.9, 41], "y": [lo, hi]}}
force = lambda v, r=None: {"type": "force", "region": r or face(40), "vector": v}
remote = lambda n, v, at, m=(0, 0, 0): {"type": "remote", "name": n, "region": face(40), "coupling": "kinematic", "force": v, "moment": list(m), "at": at}
bad = []; DONE = {}


def run(loads, bcs=None):  # the same loads on the same supports are solved once
    k = json.dumps([loads, bcs]); DONE[k] = DONE.get(k) or solve(loads, bcs); return DONE[k]


def solve(loads, bcs):
    with tempfile.TemporaryDirectory() as tmp:
        pd = Path(tmp) / "b"; (pd / "cad").mkdir(parents=True); (pd / "cad" / "part.py").write_text(BLOCK)
        (pd / "setup.json").write_text(json.dumps({"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350}, "mesh": {"size_mm": 8, "curvature_pts": 0},
            "bcs": bcs or [{"region": face(0), "dofs": [1, 2, 3]}], "loads": loads, "probes": {c: {"region": face(40), "field": "U", "comp": c, "reduce": "mean"} for c in ("ux", "uy", "uz")},
            "convergence": {"probes": ["uz"], "tol_pct": 50}}))
        r = testkit.run("engine.py", pd, "coarse"); f = pd / "fea" / "coarse" / "level.json"
        L = json.loads(f.read_text()) if f.is_file() else {}
        return r.returncode, [L["probes"][c] for c in ("ux", "uy", "uz")] if L.get("probes") else None, L.get("connections") or {}, r.stdout[-400:]


def check(name, ok, got=""):
    print("PASS" if ok else "FAIL", name, "" if ok else got, flush=True); bad.extend([] if ok else [name])


def adds(name, a, b, bcs=None):
    A, B, C = run([a], bcs), run([b], bcs), run([a, b], bcs)
    if not (A[1] and B[1] and C[1]): return check(name, False, [x[3] for x in (A, B, C) if not x[1]])
    s = [x + y for x, y in zip(A[1], B[1])]; check(name, max(abs(x - y) for x, y in zip(s, C[1])) < 0.01 * max(map(abs, s)), (s, C[1])); return A, B, C


adds("two forces on the same face", force([0, 0, -100]), force([0, 100, 0]))
adds("a force on a corner of a face that already has one", force([0, 0, -100]), force([0, 100, 0], part(-1, 3)))  # the corner has no node of its own left
r = adds("two rigid remote loads at different points of the same face", remote("A", [0, 0, -100], [40, 10, 5]), remote("B", [0, 100, 0], [60, 10, 5], (500, 0, 0)))
if r:
    u, a, b = (r[k][2].get("B", {}).get("static", {}) for k in (2, 0, 1)); check("each one reports the motion of its own point", bool(u) and abs(u["u"][1] - b["u"][1]) < 0.01 * abs(b["u"][1]), (u, b))
adds("a force and a rigid remote load", force([0, 0, -100]), remote("B", [0, 100, 0], [60, 10, 5]))
c = run([force([0, 0, -100], part(-1, 12)), force([0, 100, 0], part(8, 21))]); check("forces on two regions that share points", bool(c[1]) and c[1][1] > 0.0012 and c[1][2] < -0.004, c)
wall, end = {"region": face(0), "dofs": [1, 2, 3]}, {"region": face(40), "dofs": [1, 2, 3], "coupling": "kinematic", "name": "END"}
c = run([force([0, 0, -100])], [wall, {**end, "dofs": [1, 2, 3, 4, 5, 6]}]); check("a force on a face that a rigid support holds in every way is refused by name", c[0] == 5 and "END" in c[3], c)
c = run([remote("M", [0, 0, 0], [40, 10, 5], (0, 1000, 0))], [wall, end]); u = c[2].get("M", {}).get("static", {}); check("a moment turns a face that a rigid support lets turn", c[0] == 0 and bool(u) and abs(u["rot"][1]) > 1e-7, c)
print(f"{len(bad)} failed" if bad else "all passed"); sys.exit(bool(bad))
