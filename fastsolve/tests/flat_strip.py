"""Heat through a part of two metals whose mesh has very flat elements at the bond, where the heat solver's hierarchy stands still.

Builds the part heat-stress-two-metals of the app's tests/compare_solvers.py with the mesh below, then solves its fine deck twice: as always, and with
FS_TH_FACTOR_MB=1, which forbids the sparse factor that solves such a mesh. Both must give CalculiX's temperatures within 0.1 % of the largest;
only the second may end with an error instead (the app then takes CalculiX). Needs FASTSOLVE, CCX, and the app's Python and packages.

  python tests/flat_strip.py [WORKDIR] [--find NODES]     --find: looks for the mesh size that gives about NODES nodes and prints it
"""
import json, os, re, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from app_decks import APP; APP = Path(APP)
sys.path[:0] = [str(APP), str(APP / "tests")]
import numpy as np
import compare_solvers as C, test_app_decks as D

KIND, SHARE = "heat-stress-two-metals", 1.448222598496698  # the mesh sizes of the part, times this: about 16,360 nodes, 2 to 6 elements flatter than 0.01 (the mesher varies a little)


def scaled(mesh, f):
    m = {**mesh, "auto_passes": 0, "size_mm": (mesh.get("size_mm") or 3.0) * f}
    if m.get("local"): m["local"] = [{**r, "size_mm": r["size_mm"] * f} for r in m["local"]]
    if m.get("curvature_pts"): m["curvature_pts"] = max(8, round(m["curvature_pts"] / f))
    return m


def faces(wd, su, env):  # as the app does before it meshes: the mesh comes out otherwise without it
    (wd / "setup.json").write_text(json.dumps(su)); subprocess.run([sys.executable, str(APP / "engine.py"), str(wd), "faces"], capture_output=True, env=env, cwd=APP)


def find(wd, su, want, env):
    import estimate
    mesh, f = su["mesh"], 1.0
    for _ in range(12):
        su["mesh"] = scaled(mesh, f); faces(wd, su, env)
        g = (estimate.guess(wd)[0] / want) ** (1 / 3); f *= g
        if abs(g - 1) < .01: break
    return f


def flat(d):  # (nodes, elements, smallest height / longest edge, how many below 0.01)
    P, E, on, buf = {}, [], None, []; deck = (d / "job.inp").read_text()
    for f in [d / "job.inp"] + [(d / x.strip()).resolve() for x in re.findall(r"(?im)^\*INCLUDE,\s*INPUT=(.+)$", deck)]:
        for l in f.read_text().splitlines():
            if l.startswith("*"):
                u = l.upper().replace(" ", ""); on = "n" if re.match(r"\*NODE(,|$)", u) else "e" if u.startswith("*ELEMENT,") and "C3D10" in u.split("ELSET")[0] else None; buf = []
            elif on == "n": a = l.split(","); P[int(a[0])] = [float(x) for x in a[1:4]]
            elif on == "e":
                buf += [int(x) for x in l.split(",") if x.strip()]
                if len(buf) >= 11: E.append(buf[1:5]); buf = []
    Q = np.array([[P[i] for i in e] for e in E]); area = np.max([np.linalg.norm(np.cross(Q[:, b] - Q[:, a], Q[:, c] - Q[:, a]), axis=1) for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))], axis=0)
    vol = abs(np.einsum("ij,ij->i", np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]), Q[:, 3] - Q[:, 0])); edge = np.max([np.linalg.norm(Q[:, a] - Q[:, b], axis=1) for a in range(4) for b in range(a)], axis=0)
    q = vol / area / edge; return len(P), len(E), q.min(), int((q < .01).sum())


def main(top, want):
    env = dict(os.environ, RATCHET_NO_UPDATE_CHECK="1"); wd = Path(top) / KIND; su = json.loads(C.build(KIND, wd)); su.setdefault("mesh", {}); mesh = su["mesh"]
    f = find(wd, su, want, env) if want else SHARE; print("mesh sizes times", f, flush=True)
    su["mesh"] = scaled(mesh, f); faces(wd, su, env); C.run(wd, json.dumps(su), env, 1500); d = wd / "fea/fine"
    n, e, low, bad = flat(d); print(f"{n} nodes, {e} elements, flattest {low:.4f}, {bad} below 0.01", flush=True)
    D.solve_ccx(str(d)); ref = {}
    for name in D.refs(str(d)):
        ids, v = D.read_frd(str(d / (name + ".frd")))["NDTEMP"][-1]; ref.update(zip(ids.tolist(), v.reshape(len(ids), -1)[:, 0]))
    big = max(map(abs, ref.values())); wrong = 0 if bad else 1
    if not bad: print("NO FLAT ELEMENT: this mesh does not show the case")
    for name, more in (("as always", {}), ("without the factor", {"FS_TH_FACTOR_MB": "1"})):
        (d / "job.res").unlink(missing_ok=True); t = time.time()
        r = subprocess.run([os.environ["FASTSOLVE"], "--job", "job.json", "--verbose"], cwd=d, env={**env, **more}, capture_output=True, text=True); t = time.time() - t; o = r.stdout + r.stderr
        print("\n".join(l[:200] for l in o.splitlines() if "[heat]" in l or "[tie]" in l))
        if r.returncode:
            wrong += not more; print(f"{name}: exit code {r.returncode} after {t:.2f} s: {' / '.join([l for l in o.splitlines() if l.strip()][-2:])[:500]}", flush=True); continue
        T = next(v for k, v in D.read_res(str(d / "job.res")).items() if k[0] == "temperature"); off = np.array([abs(T[i][0] - x) for i, x in ref.items() if i in T]) / big
        wrong += off.max() > 1e-3; print(f"{name}: exit code 0 after {t:.2f} s, largest difference to CalculiX {100 * off.max():.4f} %, {(off > 1e-3).sum()} of {len(off)} nodes above 0.1 %", flush=True)
    print("WRONG" if wrong else "ok"); return int(wrong > 0)


if __name__ == "__main__":
    a = sys.argv[1:]; want = float(a.pop(a.index("--find") + 1)) if "--find" in a else None; a = [x for x in a if x != "--find"]
    with tempfile.TemporaryDirectory() as t: sys.exit(main(a[0] if a else t, want))
