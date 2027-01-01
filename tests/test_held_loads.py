"""A load that a support takes before it reaches the part: refused when nothing is left of it, a warning with the percentage when a part is lost,
silent for a face beside a held one. A block of 100 x 20 x 10 mm, held at x = 0.
Usage (from the repository folder): pixi run python tests/test_held_loads.py   Exit 1 on any failure."""
import json, os, sys, tempfile
from pathlib import Path
import testkit
from testkit import FAIL, ok as cond
import flags

STEEL = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}
BLOCK = "from build123d import Box, Align\npart = Box(100, 20, 10, align=(Align.MIN, Align.MIN, Align.MIN))\n"


def su(loads=(), dofs=(1, 2, 3), wall=None, **more):
    return {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 6, "refine": 1.5, "curvature_pts": 0}, "bcs": [{"name": "Wall", "region": wall or {"faces": [ROOT]}, "dofs": list(dofs)}],
            "loads": list(loads), "probes": {"u": {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}}, "convergence": {"probes": ["u"], "tol_pct": 50}, **more}


def check(s): r = testkit.run("engine.py", PD, "check", stdin=json.dumps(s)); return r.returncode, r.stdout + r.stderr


def coarse(s):
    (PD / "setup.json").write_text(json.dumps(s), encoding="utf-8"); f = PD / "fea" / "coarse" / "level.json"; f.unlink(missing_ok=True)
    r = testkit.run("engine.py", PD, "coarse"); L = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    return r.returncode, r.stdout + r.stderr, [p["msg"] for p in L.get("plausibility", []) if p["code"] == "load_held"], L


force = lambda f, v, t="force": {"type": t, "region": f if isinstance(f, (dict, str)) else {"faces": f}, "vector": v}
plane = lambda a, at: {"plane": {"axis": a, "at": at}}
with tempfile.TemporaryDirectory(prefix="held-") as tmp:
    PD = Path(tmp) / "block"; (PD / "cad").mkdir(parents=True); (PD / "cad" / "part.py").write_text(BLOCK, encoding="utf-8"); ROOT = 1
    r = testkit.run("engine.py", PD, "faces")
    F = {round(sum(f["centroid"][i] * k for i, k in enumerate((1, 1000, 1e6)))): f["id"] for f in json.loads((PD / "cad" / "faces.json").read_text(encoding="utf-8"))}
    at = lambda x, y, z: F[round(x + 1000 * y + 1e6 * z)]
    ROOT, TIP, TOP, SIDE = at(0, 10, 5), at(100, 10, 5), at(50, 10, 10), at(50, 0, 5)
    ok = force([TIP], [0, 0, -100])

    print("found in the setup, before any mesh")
    rc, o = check(su([force([ROOT], [500, 0, 0]), ok]))
    cond("a force on the held face is refused beside another load", rc == 5 and "500 N force" in o and f"Face {ROOT}" in o and "Wall" in o and "does nothing" in o, o[-400:])
    cond("... without a key path or JSON", "loads[" not in o and "{" not in o, o[-400:])
    rc, o = check({**su(), "loads": [], "steps": [{"name": "Lift", "loads": [ok]}, {"name": "Brake", "loads": [{"type": "pressure", "region": {"faces": [ROOT]}, "p_MPa": 2}]}]})
    cond("a second load case that is wholly held is refused and named", rc == 5 and "Load case Brake" in o and "2 MPa pressure" in o and "Lift" not in o, o[-400:])
    rc, o = check(su([force("END", [0, 0, 50]), ok], regions={"END": {"faces": [ROOT]}}))
    cond("the same face under a region's name", rc == 5 and "END" in o, o[-400:])
    rc, o = check(su([{"type": "remote", "region": {"faces": [ROOT]}, "moment": [0, 900, 0]}, ok]))
    cond("a moment on the held face", rc == 5 and "900 N mm moment" in o, o[-400:])
    for lab, s in {"a force along x on a face held only in z": su([force([ROOT], [500, 0, 0])], dofs=[3]), "a face beside the held one": su([force([TOP], [0, 0, -50]), {"type": "pressure", "region": {"faces": [SIDE]}, "p_MPa": 1}]),
                   "own weight": su([{"type": "gravity", "vector": [0, 0, -9810]}]), "a support that is moved": su([{"type": "move", "support": "Wall", "vector": [0, 0, 1]}]),
                   "a held face and a free one": su([force([ROOT, TIP], [0, 0, -50], "distributed")])}.items():
        rc, o = check(s); cond(f"allowed: {lab}", rc == 0, o[-400:])
    s = su([force([ROOT], [500, 0, 0]), ok]); s["bcs"][0]["coupling"] = "distributing"; rc, o = check(s); cond("allowed: a load at a coupling", rc == 0, o[-400:])

    print("found on the mesh")
    rc, o, w, _ = coarse(su([force(plane("x", 0), [500, 0, 0], "distributed"), ok]))
    cond("a load on the held face, picked in another way, is refused before the solve", rc == 5 and "does nothing" in o and "500 N force" in o, o[-500:])
    rc, o, w, _ = coarse(su([force(plane("x", 0), [500, 0, 0]), ok]))
    cond("... and as a rigid force", rc == 5 and "does nothing" in o, o[-500:])
    rc, o, w, L = coarse(su([force([ROOT, TIP], [0, 0, -80], "distributed")]))
    cond("half on the held face, half on a free one: a warning with 50 %", rc == 0 and len(w) == 1 and " 50 %" in w[0] and "Wall" in w[0], (rc, w, o[-300:]))
    cond("... and what the part shows is the other half", abs(L.get("probes", {}).get("u", 0) / (40 * 1e6 / (3 * 2e5 * 20 * 1000 / 12)) - 1) < 0.05, L.get("probes"))
    rc, o, w, _ = coarse(su([{"type": "remote", "region": {"faces": [ROOT, TIP]}, "force": [0, 60, 0]}]))
    cond("a remote force over both", rc == 0 and len(w) == 1 and " 50 %" in w[0], (rc, w, o[-300:]))
    rc, o, w, _ = coarse(su([force([ROOT, TIP], [30, 0, 40], "distributed")], dofs=[3], bcs=[{"name": "Wall", "region": {"faces": [ROOT]}, "dofs": [3]}, {"name": "Back", "region": {"faces": [SIDE]}, "dofs": [1, 2, 3]}]))
    cond("only the held direction counts: 0.8 x 0.8 / 2 = 32 %", rc == 0 and len(w) == 1 and " 32 %" in w[0], (rc, w, o[-300:]))
    near = [force([TOP], [0, 0, -50]), force([SIDE], [0, 20, 0], "distributed"), {"type": "pressure", "region": {"faces": [TOP]}, "p_MPa": 1}, {"type": "bearing", "region": {"faces": [TOP]}, "force": [0, 0, -9]},
            {"type": "pressure", "region": {"faces": [SIDE]}, "depth": {"from": [0, 0, 20], "MPa_per_mm": .1}}, {"type": "remote", "name": "a", "region": {"faces": [TOP]}, "force": [0, 0, -50]}, {"type": "remote", "name": "b", "region": {"faces": [SIDE]}, "force": [0, 9, 0], "moment": [0, 0, 500], "coupling": "kinematic"}]
    for k in range(3):
        rc, o, w, _ = coarse(su(near[:5] if k == 0 else [near[4 + k]])); cond(f"faces that share an edge with the held one stay quiet ({k + 1})", rc == 0 and not w, (rc, w, o[-500:]))

    rc, o, w, L = coarse(su([force([SIDE], [0, 0, -50])], bcs=[{"name": "Wall", "region": {"faces": [ROOT]}, "dofs": [1, 2, 3]}, {"name": "Rail", "region": {"faces": [SIDE]}, "dofs": [2]}]))
    cond("a force on a face held in another direction: the result says that it is spread evenly", rc == 0 and len(w) == 1 and "50 N force" in w[0] and "spread evenly" in w[0] and any("spread evenly" in r["text"] for r in flags.of(L)), (rc, w, o[-500:]))

    print("the held edge left out of the verdict")  # the bending is highest there: 200 N down and 300 N sideways at 100 mm ask 60 + 45 MPa of the held face, 3 mm further it has dropped by 3 %
    crit = lambda **k: {"probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"], "tol_pct": 50}, "criteria": {"stress_probe": "vm", "sf_required": 1.5, **k}}
    two = [force([TIP], [0, 0, -200]), force([TIP], [0, 300, 0])]; edge = [{"region": {"faces": [ROOT]}, "distance_mm": 3}]
    rc, o, w, L = coarse(su(two, **crit(exclude=edge)))
    cond("the bending the support carries still counts: 105 MPa", rc == 0 and abs(L["stress"] / 105 - 1) < 0.005 and L["stress_at"].get("root") is True and abs(L["stress_at"]["xyz"][0]) < 0.01, (rc, L.get("stress"), L.get("stress_at"), o[-500:]))
    rc, o, w, L = coarse(su(two, **crit())); cond("with nothing left out the mesh's own peak is judged", rc == 0 and L["stress"] > 90 and not L["stress_at"].get("root"), (rc, L.get("stress"), L.get("stress_at"), o[-500:]))
    rc, o, w, L = coarse({**su([force([TOP], [500, 0, 0])], **crit(exclude=[{"region": plane("z", 0), "distance_mm": 3}])), "bcs": [{"name": "Back", "region": plane("z", 0), "dofs": [1, 2, 3]}]})  # 100 x 20 mm held, 10 mm thick: no beam
    cond("a plate held on its whole back is judged by the picture, and the held edge is named", rc == 0 and not L["stress_at"].get("root") and L["stress_at"].get("bare") == ["Back"], (rc, L.get("stress"), L.get("stress_at"), o[-500:]))
    was, PD = PD, Path(tmp) / "ell"; (PD / "cad").mkdir(parents=True); (PD / "cad" / "part.py").write_text("from build123d import Box, Pos, Align\nA = (Align.MIN,) * 3\npart = Box(100, 20, 5, align=A) + Pos(0, 0, 5) * Box(100, 5, 15, align=A)\n", encoding="utf-8"); testkit.run("engine.py", PD, "faces")
    R = [(0, 20, 0, 5), (0, 5, 5, 20)]; I = lambda f: sum(f(*r) for r in R); A = I(lambda a, b, c, d: (b - a) * (d - c)); y0, z0 = I(lambda a, b, c, d: (b * b - a * a) * (d - c)) / 2 / A, I(lambda a, b, c, d: (b - a) * (d * d - c * c)) / 2 / A  # an angle profile by hand: its area, middle and second moments
    yy, zz, yz = I(lambda a, b, c, d: (b ** 3 - a ** 3) * (d - c)) / 3 - A * y0 ** 2, I(lambda a, b, c, d: (b - a) * (d ** 3 - c ** 3)) / 3 - A * z0 ** 2, I(lambda a, b, c, d: (b * b - a * a) * (d * d - c * c)) / 4 - A * y0 * z0
    k = 100 * 100 / (yy * zz - yz * yz); want = max(abs(k * (-yz * (y - y0) + yy * (z - z0))) for y, z in ((0, 0), (20, 0), (20, 5), (5, 20), (0, 20)))
    rc, o, w, L = coarse({**su([{"type": "remote", "region": plane("x", 100), "force": [0, 0, -100], "at": [100, 2.5, 2.5]}], **crit(exclude=[{"region": plane("x", 0), "distance_mm": 3}])), "bcs": [{"name": "Wall", "region": plane("x", 0), "dofs": [1, 2, 3]}]})
    cond(f"an angle profile bends about both of its own axes: {want:.4g} MPa", rc == 0 and L["stress_at"].get("root") and abs(L["stress"] / want - 1) < 0.01, (rc, L.get("stress"), L.get("stress_at"), o[-500:])); PD = was

    print("a shell")
    sh = {"thickness_mm": 2, "faces": [TOP]}
    rc, o, w, _ = coarse(su([force({"and": [plane("x", 0), plane("z", 10)]}, [0, 0, -5]), force({"and": [plane("x", 100), plane("z", 10)]}, [0, 0, -5])], dofs=range(1, 7), wall=plane("x", 0), shell=sh))
    cond("a force on the held edge is refused", rc == 5 and "does nothing" in o, o[-500:])
    rc, o, w, _ = coarse(su([{"type": "remote", "region": plane("x", 0), "force": [0, 0, -5]}], dofs=range(1, 7), wall=plane("x", 0), shell=sh)); cond("a remote force there too", rc == 5 and "does nothing" in o, o[-500:])
    rc, o, w, _ = coarse(su([{"type": "pressure", "region": {"faces": [TOP]}, "p_MPa": .01}], dofs=range(1, 7), wall=plane("x", 0), shell=sh)); cond("pressure on a sheet held at its edge stays quiet", rc == 0 and not w, (rc, w, o[-500:]))

    print("solids that nothing holds")
    P2 = Path(tmp) / "two"; (P2 / "cad").mkdir(parents=True); (P2 / "cad" / "part.py").write_text("from build123d import Box, Pos, Compound\npart = Compound([Box(40, 20, 10), Pos(0, 0, 30) * Box(40, 20, 10)])\n", encoding="utf-8"); testkit.run("engine.py", P2, "faces"); PD = P2
    def live(s):
        (PD / "setup.json").write_text(json.dumps(s), encoding="utf-8"); f = PD / "fea" / "preview" / "level.json"; f.unlink(missing_ok=True); r = testkit.run("engine.py", PD, "preview"); return r.returncode, r.stdout + r.stderr, f.is_file()
    end = lambda z: {"box": {"x": [-20.1, -19.9], "y": [-11, 11], "z": [z - 6, z + 6]}}; tip = force({"box": {"x": [19.9, 20.1], "y": [-11, 11], "z": [-6, 36]}}, [0, 0, -50]); one = su([tip], wall=end(0)); both = su([tip], wall=end(0)); both["bcs"].append({"name": "Wall 2", "region": end(30), "dofs": [1, 2, 3]})
    for how, go in (("live", live), ("coarse", coarse)): rc, o, *_ = go(one); cond(f"{how}: a second solid with no support stops the run in one sentence", rc == 5 and "Nothing holds the separate piece of the Part around" in o, (rc, o[-600:]))
    rc, o, f = live(both); cond("both held: they are solved", rc == 0 and f, (rc, o[-600:]))
    PD = Path(tmp) / "block"; rc, o, f = live(su([force([TIP], [0, 0, -50])], dofs=(1,))); lv = json.loads((PD / "fea" / "preview" / "level.json").read_text(encoding="utf-8")) if f else {}; cond("a part that can slide gives no safety factor", rc != 0 or flags.void(lv) and not flags.numbers(lv, "sf"), (rc, lv.get("sf"), lv.get("plausibility"), o[-600:]))
print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(bool(FAIL))
