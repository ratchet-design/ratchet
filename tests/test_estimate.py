"""estimate: a rough time and memory figure before the first check, from the CAD's volume and box and the element size,
corrected by what earlier runs on this PC really took; gone once the part has a result."""
import json, math, os, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import contract, estimate


parts = Path(tempfile.mkdtemp()) / "parts"


def part(name, setup=None, props=True, timing=None, results=None):
    pd = parts / name; (pd / "cad").mkdir(parents=True, exist_ok=True); (pd / "fea").mkdir(exist_ok=True)
    if props: (pd / "cad" / "props.json").write_text(json.dumps({"volume_mm3": 20000.0, "bbox": [[0, 0, 0], [100, 20, 10]]}))
    if setup is not None: (pd / "setup.json").write_text(json.dumps(setup))
    if timing: (pd / "fea" / "timing-full.json").write_text(json.dumps(timing))
    if results: (pd / "results.json").write_text(json.dumps(results))
    return pd


mesh = {"mesh": {"size_mm": 4, "refine": 1.5}}
estimate.ccx_exe, estimate.START_S = lambda: "ccx-mkl", 7  # a Windows PC with the fast solver, wherever this runs
bar = part("bar", mesh)
e = estimate.estimate(bar)
check("a bar: near the 9736 nodes it really meshes to", e and 7000 < e["nodes"] < 14000, e)
check("seconds and memory, marked rough", e["rough"] and 8 < e["time_s"] < 40 and 0.3 < e["memory_gb"] < 1.5 and e["from_runs"] == 0 and e["text"].startswith("Estimate: about "), e)
fine = estimate.estimate(part("small-elements", {"mesh": {"size_mm": 1}}))
check("smaller elements: more nodes, time and memory", fine["nodes"] > 20 * e["nodes"] and fine["time_s"] > 5 * e["time_s"] and fine["memory_gb"] > e["memory_gb"], fine)
check("no setup yet: the console's default size", estimate.estimate(part("no-setup"))["nodes"] > 0)
touch = estimate.estimate(part("touch", {**mesh, "connections": [{"type": "contact", "name": "c"}]}))
check("contact takes longer", touch["time_s"] > 1.5 * e["time_s"], touch)
check("no CAD yet: nothing", estimate.estimate(part("no-cad", mesh, props=False)) is None)
check("a setup that is nonsense: nothing", estimate.estimate(part("nonsense", {"mesh": {"size_mm": "four"}})) is None)

# runs that finished, of different types (2 cores: a container of 2 processors, measured 2026-12-22, the middle where there were two runs): solver library, processor cores, CAD numbers, setup -> fine nodes, seconds, mesh passes
def ring(r, z0, z1, i): return {"id": i, "type": "Cylinder", "radius": r, "area_mm2": 2 * math.pi * r * (z1 - z0), "bbox": [-r, -r, z0, r, r, z1]}


def flat(area, box, i): return {"id": i, "type": "Plane", "area_mm2": area, "bbox": box}
BALL = [{"id": 1, "type": "Sphere", "area_mm2": 157, "bbox": [0, 0, 0, 10, 10, 10]}, flat(78.5, [0, 0, 0, 0, 10, 10], 2), flat(78.5, [0, 0, 0, 10, 0, 10], 3), flat(78.5, [0, 0, 10, 10, 10, 10], 4)]  # an eighth of a ball, its lowest point at z 0


bush = [ring(20, -15, 15, 1), ring(10, -15, 15, 2), flat(942, [-20, -20, -15, 20, 20, -15], 3), flat(942, [-20, -20, 15, 20, 20, 15], 4)]
shaft = [ring(15, 0, 50, 1), ring(10, 52, 100, 2), {"id": 3, "type": "Torus", "area_mm2": 208, "bbox": [-12, -12, 50, 12, 12, 52]}, flat(707, [-15, -15, 0, 15, 15, 0], 4), flat(254, [-15, -15, 50, 15, 15, 50], 5), flat(314, [-10, -10, 100, 10, 10, 100], 6)]
lug = [{**ring(4.25, 0, 8, 1), "bbox": [15.75, 15.75, 0, 24.25, 24.25, 8]}, flat(3143, [0, 0, 0, 80, 40, 0], 2), flat(3143, [0, 0, 8, 80, 40, 8], 3), flat(640, [0, 0, 0, 80, 0, 8], 4), flat(640, [0, 40, 0, 80, 40, 8], 5), flat(320, [0, 0, 0, 0, 40, 8], 6), flat(320, [80, 0, 0, 80, 40, 8], 7)]
shear, lift = ({"loads": [{"type": "force", "region": "END", "vector": v}]} for v in ([1000, 0, 0], [0, 0, 3000]))
bolted = {"mating_parts": [{"name": "BASE"}], "connections": [{"type": "contact", "a": "UNDER", "b": "TOP"}, {"type": "bolt"}], "regions": {"UNDER": {"faces": [2]}, "TOP": {"plane": {"axis": "z", "at": 0}, "body": "BASE"}, "END": {"plane": {"axis": "x", "at": 80}}}}
lug_ = lambda size, **k: ([[0, 0, 0], [80, 40, 8]], lug, {**bolted, "mesh": {"size_mm": size}, **k})
over = {"analysis": "transient", "time": {"end_s": 0.015, "dt_s": 0.0005, "outputs": 30}, "mesh": {"size_mm": 5}}
beam = (10000, [[0, -5, -2.5], [200, 5, 2.5]], None)
RAN = [("rubber bushing", "ccx", 2, 28274, [[-20, -20, -15], [20, 20, 15]], bush, {"material": {"hyperelastic": {"model": "neo_hookean"}}, "mesh": {"size_mm": 3}}, 85721, 868, 2),
       ("rubber bushing, fast solver", "ccx-mkl", 2, 28274, [[-20, -20, -15], [20, 20, 15]], bush, {"material": {"hyperelastic": {"model": "neo_hookean"}}, "mesh": {"size_mm": 3}}, 85721, 500, 2),
       ("shaft, curved faces", "ccx-mkl", 2, 51000, [[-15, -15, 0], [15, 15, 100]], shaft, {"mesh": {"size_mm": 4, "curvature_pts": 24}, "steps": [{}, {}]}, 152968, 260, 1),
       ("bolted lug, shear and lift", "ccx-mkl", 2, 25146, *lug_(4, steps=[shear, lift]), 28334, 2687, 1),
       ("bolted lug, coarser", "ccx-mkl", 2, 25146, *lug_(7, steps=[shear, lift]), 7966, 261, 1),
       ("bolted lug, coarser, ordinary solver", "ccx", 2, 25146, *lug_(7, steps=[shear, lift]), 7966, 776, 1),
       ("bolted lug, lifted", "ccx-mkl", 2, 25146, *lug_(7, **lift), 7966, 189, 1),
       ("bolted lug, lifted, ordinary solver", "ccx", 2, 25146, *lug_(7, **lift), 7966, 874, 1),
       ("bolted lug, shear only", "ccx-mkl", 2, 25146, *lug_(7, **shear), 7966, 45, 1),
       ("bolted lug, shear only, ordinary solver", "ccx", 2, 25146, *lug_(7, **shear), 7966, 74, 1),
       ("transient", "ccx", 2, *beam, over, 6325, 107, 1),
       ("transient, fast solver", "ccx-mkl", 2, *beam, over, 6325, 35, 1),
       ("plasticity, fast solver", "ccx-mkl", 2, 10000, [[0, 0, 0], [100, 10, 10]], None, {"mesh": {"size_mm": 3.3}, "nonlinear": {"plasticity": True}, "steps": [{}, {}]}, 9644, 19, 1),
       ("transient, large deflection", "ccx", 2, *beam, {**over, "nonlinear": {"large_deflection": True}}, 6325, 79, 1),
       ("transient, large deflection, fast solver", "ccx-mkl", 2, *beam, {**over, "nonlinear": {"large_deflection": True}}, 6325, 69, 1),
       ("heat over time", "ccx", 16, 125000, [[0, 0, 0], [50, 50, 50]], None, {"analysis": "thermal", "mesh": {"size_mm": 6}, "time": {"end_s": 93.6, "dt_s": 1}}, 13965, 231, 1),
       ("heat sink over time, fast solver", "ccx-mkl", 2, 30000, [[0, 0, 0], [60, 60, 25]], [flat(20800, [0, 0, 0, 60, 60, 25], 1)], {"analysis": "thermal", "mesh": {"size_mm": 4}, "time": {"end_s": 300, "dt_s": 10}}, 26194, 41, 1),
       ("static", "ccx-mkl", 16, 20000, [[0, -5, -5], [200, 5, 5]], None, {"mesh": {"size_mm": 5}}, 6905, 9, 1),
       ("ball on a block, contact, local mesh", "ccx-mkl", 2, 522.9, [[0, 0, 0], [10, 10, 10]], BALL, {"mesh": {"size_mm": 1.5, "local": [{"box": {"x": [0, 0.7], "y": [0, 0.7], "z": [-0.6, 0.4]}, "size_mm": 0.1}]}, "mating_parts": [{"name": "BLOCK"}], "connections": [{"type": "contact", "a": {"box": {"z": [-0.01, 1]}}, "b": {"plane": {"axis": "z", "at": 0}, "body": "BLOCK"}}]}, 25855, 240, 1),
       ("plasticity", "ccx-mkl", 16, 4712, [[0, 0, 0], [40, 40, 5]], None, {"mesh": {"size_mm": 2.5}, "nonlinear": {"plasticity": True}, "steps": [{}, {}]}, 10023, 28, 1),
       ("harmonic", "ccx-mkl", 16, *beam, {"analysis": "harmonic", "modes": 12, "mesh": {"size_mm": 4}}, 5955, 13, 1),
       ("buckling", "ccx-mkl", 16, *beam, {"analysis": "buckle", "mesh": {"size_mm": 4}}, 5955, 12, 1),
       ("shell", "ccx-mkl", 16, 80000, [[0, 0, 0], [200, 200, 2]], None, {"mesh": {"size_mm": 8, "curvature_pts": 24}, "shell": {"faces": [6], "thickness_mm": 2}}, 6897, 14, 1)]
real, count, contract.cores = estimate.ccx_exe, os.cpu_count, lambda: os.cpu_count()  # the figures below name their cores
for name, ccx, cores, vol, box, faces, setup, nodes, took, ran in RAN:
    pd = part("ran-" + name.replace(" ", "-"), setup); (pd / "cad" / "props.json").write_text(json.dumps({"volume_mm3": vol, "bbox": box}))
    if faces: (pd / "cad" / "faces.json").write_text(json.dumps(faces))
    estimate.ccx_exe, os.cpu_count, estimate.START_S = (lambda: ccx), (lambda: cores), 7 if cores == 16 else 3  # 16 cores: a Windows PC
    try: n = estimate.guess(pd, ran)[0]; pull, round_ = estimate.pulled(pd, setup), estimate.rounded(pd, setup); s = sum(estimate.seconds(estimate.guess(pd, k)[0], setup, pull, k > 1, round_) for k in range(1, ran + 1))
    finally: estimate.ccx_exe, os.cpu_count = real, count
    check(f"{name}: time within a factor of 2, nodes of 2", took / 2 < s < took * 2 and (nodes is None or nodes / 2 < n < nodes * 2), f"nodes {n:.0f} (real {nodes}), {s:.0f} s (real {took})")
# the page's default settings on two assemblies, 4 cores and 8 GB (measured 2026-12-22): the finer mesh of the lap joint would take 10 minutes, so its given mesh is the finer one of the check
box6 = lambda x, y, z: [flat(x * y, [0, 0, 0, x, y, 0], 1), flat(x * y, [0, 0, z, x, y, z], 2), flat(x * z, [0, 0, 0, x, 0, z], 3), flat(x * z, [0, y, 0, x, y, z], 4), flat(y * z, [0, 0, 0, 0, y, z], 5), flat(y * z, [x, 0, 0, x, y, z], 6)]
hole = {**ring(4, 0, 8, 7), "bbox": [41, 11, 0, 49, 19, 8]}; bores = [{**ring(5, 0, 8, i), "bbox": [15, y, 23, 25, y + 8, 33]} for i, y in ((11, 0), (12, 22))]; inner = [flat(1201, [0, 22, 8, 40, 22, 40], 7), flat(560, [0, 8, 8, 40, 22, 8], 8), flat(1201, [0, 8, 8, 40, 8, 40], 9)]
JOINTS = [("bolted lap joint", 13998, [[0, 0, 0], [60, 30, 8]], [*box6(60, 30, 8), hole], {"mesh": {"size_mm": 2.4, "refine": 1.5}, "mating_parts": [{"name": "upper"}], "connections": [{"type": "contact", "a": {"faces": [2]}, "b": {"plane": {"axis": "z", "at": 8}, "body": "upper"}}, {"type": "bolt"}], "loads": [{"type": "distributed", "region": {"plane": {"axis": "x", "at": 90}, "body": "upper"}, "vector": [1000, 0, 0]}]}, 19936, 103),
          ("pin in a clevis", 28824, [[0, 0, 0], [40, 30, 40]], [*box6(40, 30, 40)[:1], *box6(40, 30, 40)[2:], *inner, *bores], {"mesh": {"size_mm": 3.1, "refine": 1.5}, "mating_parts": [{"name": "axle", "mesh_scale": 0.42}], "connections": [{"type": "contact", "a": {"faces": [i]}, "b": {"cylinder": {"center": [20, 4, 28], "axis": "y", "radius": 5}, "body": "axle"}} for i in (11, 12)], "loads": [{"type": "distributed", "region": {"cylinder": {"center": [20, 15, 28], "axis": "y", "radius": 4.5}, "body": "axle"}, "vector": [0, 0, -2000]}]}, 55105, 254)]
for name, vol, box, faces, setup, nodes, took in JOINTS:
    pd = part("joint-" + name.replace(" ", "-"), setup); (pd / "cad" / "props.json").write_text(json.dumps({"volume_mm3": vol, "bbox": box})); (pd / "cad" / "faces.json").write_text(json.dumps(faces))
    estimate.ccx_exe, contract.cores = lambda: "ccx-mkl", lambda: 4
    try: j = estimate.estimate(pd)
    finally: estimate.ccx_exe, contract.cores = real, lambda: os.cpu_count()
    check(f"{name} with default settings: time and nodes within a factor of 2, and no finer mesh by itself", took / 2 < j["time_s"] < took * 2 and nodes / 2 < j["nodes"] < nodes * 2 and "No finer mesh follows by itself" in j["text"], (j, nodes, took))
# two plates in one STEP (120 x 40 x 20, a bolt, friction 0.15): its volume and faces are of both, so the second plate is not counted again; with friction each load step took 9 or 10 solves at every size (2 cores, no fast library, measured 2026-12-23)
plate = lambda x, z, i: [{**f, "id": f["id"] + i, "bbox": [v + (x, 0, z)[k % 3] for k, v in enumerate(f["bbox"])]} for f in [*box6(80, 40, 10), {**ring(5.5, 0, 10, 7), "bbox": [54.5 - x / 2, 14.5, 0, 65.5 - x / 2, 25.5, 10]}]]
grip = {"part_solid": 1, "mating_parts": [{"name": "SOLID_2", "solid": 2}], "connections": [{"type": "contact", "a": {"plane": {"axis": "z", "at": 10}}, "b": {"plane": {"axis": "z", "at": 10}, "body": "SOLID_2"}, "friction": 0.15}, {"type": "bolt"}], "loads": [{"type": "force", "region": {"plane": {"axis": "x", "at": 120}, "body": "SOLID_2"}, "vector": [1800, 0, 0]}]}
estimate.ccx_exe, contract.cores = lambda: "ccx", lambda: 2
was = estimate.added
for size, nodes, took, fast in ((9, 11860, 70.5, None), (6, 19874, 131.3, 5.5), (4, 39839, 414.5, 9.5)):  # fast: with an external solver, 3 cores
    pd = part(f"plates-{size}", {**grip, "mesh": {"size_mm": size, "refine": 1.5, "curvature_pts": 16, "auto_passes": 0}}); (pd / "cad" / "props.json").write_text(json.dumps({"volume_mm3": 62100, "bbox": [[0, 0, 0], [120, 40, 20]]})); (pd / "cad" / "faces.json").write_text(json.dumps(plate(0, 0, 0) + plate(40, 10, 7))); j = estimate.estimate(pd)
    check(f"two bolted plates in one STEP, {size} mm: time and nodes within a factor of 2", took / 2 < j["time_s"] < took * 2 and nodes / 2 < j["nodes"] < nodes * 2, (j, nodes, took))
    if not fast: continue
    estimate.added, contract.cores = lambda: True, lambda: 3
    try: j = estimate.estimate(pd)
    finally: estimate.added, contract.cores = was, lambda: 2
    check(f"the same with an external solver, {size} mm", fast / 2 < j["time_s"] < fast * 2, (j, fast))
for cores, took in ((2, 6.3), (3, 4.4)):  # a clamped slab of 76,848 nodes
    estimate.added, contract.cores = lambda: True, lambda: cores
    try: t = estimate.seconds(76848, {})
    finally: estimate.added = was
    check(f"fewer cores start and mesh slower too: a slab with an external solver on {cores}", took / 1.6 < t < took * 1.6, (t, took))
estimate.ccx_exe, contract.cores = real, lambda: os.cpu_count()
# two parts whose highest stress settles only with a third mesh at a rounded face (4 cores, measured 2026-12-23): the seconds of the first check and of one after it with another load
strap = [*box6(200, 40, 8), {**ring(10, 0, 8, 7), "bbox": [90, 10, 0, 110, 30, 8]}]
angle = [flat(3200, [0, 0, 0, 80, 40, 0], 1), flat(2720, [12, 0, 10, 80, 40, 10], 2), {"id": 3, "type": "Cylinder", "radius": 2, "area_mm2": 126, "bbox": [10, 0, 10, 12, 40, 12]}, flat(2800, [0, 0, 0, 0, 40, 70], 4), flat(2320, [10, 0, 12, 10, 40, 70], 5), *(flat(1401, [0, y, 0, 80, y, 70], i) for i, y in ((6, 0), (7, 40))), flat(400, [80, 0, 0, 80, 40, 10], 8), flat(400, [0, 0, 70, 10, 40, 70], 9)]
estimate.ccx_exe, contract.cores, estimate.START_S = lambda: "ccx", lambda: 4, 3
for name, vol, box, faces, size, first, again, nodes, local, fine in (("strap with a hole", 61487, [200, 40, 8], strap, 6.8, 5.2, 3.9, 13223, 1.3333, 7), ("angle with a fillet", 56034, [80, 40, 70], angle, 3.8, 37.2, 35.2, 69439, 0.26667, 3)):
    pd = part("third-" + name.replace(" ", "-"), {"mesh": {"size_mm": size, "refine": 1.5}}); (pd / "cad" / "props.json").write_text(json.dumps({"volume_mm3": vol, "bbox": [[0, 0, 0], box]})); (pd / "cad" / "faces.json").write_text(json.dumps(faces)); q = estimate.estimate(pd)
    check(f"{name}, before the first check: a range that holds what it took", " to " in q["say"] and q["time_s"] / 1.5 < first < q["most_s"] * 1.5, (q, first))
    (pd / "fea" / "timing-full.json").write_text(json.dumps({"nodes": {"fine": nodes}, "total_s": first})); (pd / "results.json").write_text(json.dumps({"mesh_passes": {"run": 2, "start_size_mm": size, "passes": [{"coarse_mm": size}, {"coarse_mm": size, "local_mm": local, "local_faces": [fine]}]}})); estimate.record(pd); q = estimate.estimate(pd)
    check(f"{name}, after it: one number, with the third mesh in it", q["say"].startswith("about ") and again / 1.5 < q["time_s"] < again * 1.5, (q, again))
# the check after one that ended "not proven" (a tester: about 63 s were promised, it took 2:30): with smaller elements on the rounding, the number of passes is open again, so the page names a range from one pass to all three, each with its own points
pd = part("not-proven", {"mesh": {"size_mm": 3.8, "refine": 1.5}}); (pd / "cad" / "props.json").write_text(json.dumps({"volume_mm3": 56034, "bbox": [[0, 0, 0], [80, 40, 70]]})); (pd / "cad" / "faces.json").write_text(json.dumps(angle))
run2 = {"run": 2, "proven": False, "start_size_mm": 3.8, "passes": [{"coarse_mm": 3.8}, {"coarse_mm": 3.8, "local_mm": 0.26667, "local_faces": [3]}]}; stages = {"fine.ccx": 9.0, "fine.solve": 9.0}
(pd / "fea" / "timing-full.json").write_text(json.dumps({"nodes": {"fine": 69439}, "total_s": 37.2, "stages": stages, "passes": [{"stages": stages}] * 2})); (pd / "results.json").write_text(json.dumps({"converged": False, "mesh_passes": run2})); estimate.record(pd); room_, estimate.room = estimate.room, lambda: math.inf  # whatever memory this computer has
same_, own_ = estimate.estimate(pd), {"mesh": {"size_mm": 3.8, "refine": 1.5, "local": [{"faces": [3], "size_mm": 0.6}]}}; (pd / "setup.json").write_text(json.dumps(own_)); q = estimate.estimate(pd)
by_count = [estimate.whole(pd, own_, k, 0, [], json.loads((pd / ".mcp" / "took.json").read_text())["fix"]) for k in (1, 3)]
estimate.room = lambda: 1; tight = estimate.estimate(pd); estimate.room = room_
check("no room for a finer mesh: one pass, one number", tight["most_s"] == tight["time_s"], tight)
check("not proven, the same mesh again: as many passes as last time, one number", same_["say"].startswith("about "), same_)
check("not proven, then smaller elements on a face: from one pass to three, counted", abs(q["most_s"] / q["time_s"] / (by_count[1] / by_count[0]) - 1) < 0.1 and q["most_s"] > 3 * q["time_s"] and "finer meshes follow: up to" in q["text"], (q, by_count))
(pd / "setup.json").write_text(json.dumps({"mesh": {"size_mm": 3.8, "refine": 1.5}, "supports": [{"region": "x"}]})); estimate.room = lambda: math.inf; q = estimate.estimate(pd); estimate.room = room_
check("not proven, then another support with the same mesh: from one pass to three (a tester: about 4 s were promised, it took 85)", q["most_s"] > 3 * q["time_s"] and "The last check did not settle" in q["text"], q); (pd / "setup.json").write_text(json.dumps(own_))
kept_ = (pd / ".mcp" / "took.json").read_text(); (pd / "fea" / "timing-full.json").write_text(json.dumps({"nodes": {"fine": 69439}, "total_s": 4.0, "stages": stages})); estimate.record(pd)
check("a check that went on from the meshes of the one before: its few seconds are not taken for all its passes", (pd / ".mcp" / "took.json").read_text() == kept_)
(pd / "setup.json").write_text(json.dumps({**own_, "nonlinear": {"large_deflection": True}}))
check("large movement: no forecast", estimate.estimate(pd) is None)
(parts / ".run-history.json").unlink(); estimate.ccx_exe, contract.cores, estimate.START_S = real, lambda: os.cpu_count(), 7
check("what a further mesh pass takes is said, unless there is none", "a finer mesh follows: about " in e["text"] and "finer mesh" not in estimate.estimate(part("one-pass", {"mesh": {"size_mm": 4, "auto_passes": 0}}))["text"], e["text"])

# with an external solver (measured 2026-12-23, 4 cores): a check of 83,400 nodes took 2.9 s, one of a bolted joint with 28,900 nodes 2.7 s; its runs and those of CalculiX do not correct each other
was = estimate.added; estimate.added, contract.cores = lambda: True, lambda: 4
try:
    s1, s2 = estimate.seconds(83365, {}), estimate.seconds(28875, bolted, True); own = estimate.estimate(bar); two = [(estimate.seconds(n, su), t) for n, su, t in ((347886, {"steps": [{}, {}]}, 6.85), (101000, {**bolted, "steps": [{}, {}]}, 4.55), (281000, {"connections": [{"type": "contact"}]}, 6.56))]; estimate.record(part("done-added", mesh, timing={"nodes": {"fine": 9736}, "total_s": 9.0}, results={})); again = estimate.estimate(bar)
finally: estimate.added, contract.cores = was, lambda: os.cpu_count()
check("an external solver: seconds, not minutes", 1.4 < s1 < 5.8 and 1.4 < s2 < 5.8 and own["time_s"] < e["time_s"] and own["memory_gb"] < e["memory_gb"], (s1, s2, own))
check("an external solver: three measured checks within a factor of 1.6", all(t / 1.6 < s < t * 1.6 for s, t in two), two)
ends = lambda a: {"connections": [{"type": "contact", "a": a, "b": {"plane": {"axis": "z", "at": 0}, "body": "BLOCK"}}]}; low = {"box": {"z": [-0.01, 1]}}; ball, block = part("ball", {}), part("block", {})
(ball / "cad" / "faces.json").write_text(json.dumps(BALL)); (block / "cad" / "faces.json").write_text(json.dumps([*BALL, flat(100, [0, 0, 0, 10, 10, 0], 5)]))
check("a round face on a flat one is told from two flat ones", [estimate.rounded(pd, ends(a)) for pd, a in ((ball, low), (ball, {"faces": [1]}), (block, low), (block, {"faces": [5]}))] == [True, True, False, False])
check("its runs correct only its own estimate", again["from_runs"] == 1 and again["time_s"] > own["time_s"] and estimate.estimate(bar)["from_runs"] == 0, again)
(parts / ".run-history.json").unlink()

# a tester's first checks (2026-12-23): "about 3 s" took 14, "7 to 15 s" a minute, "2 to 5 min" 3.5 min. A short one gets a number only once checks were timed here, with what they take beside the engine
quick, long_ = part("quick", mesh), part("long", {**mesh, "steps": [{}] * 40})
check("a short first check: no time said; a long one: said", estimate.forecast(quick) is None and estimate.forecast(long_)["time_s"] >= 60, (estimate.estimate(quick), estimate.estimate(long_)))
ran = part("timed", mesh, timing={"nodes": {"fine": 9736}, "total_s": e["time_s"]}, results={"mesh": {}})
for _ in range(2): estimate.record(ran, e["time_s"] + 11)
check("this part was timed: its own time, from the click to the end", abs(estimate.forecast(ran)["time_s"] / (e["time_s"] + 11) - 1) < 0.1, (estimate.estimate(ran), e))
before_ = estimate.forecast(ran); (ran / ".mcp" / "prev").mkdir(); os.replace(ran / "results.json", ran / ".mcp" / "prev" / "results.json")
check("while its next check runs: the same forecast as before the click", before_["timed"] and estimate.forecast(ran) == before_ and not estimate.estimate(long_)["timed"], (before_, estimate.forecast(ran)))
os.replace(ran / ".mcp" / "prev" / "results.json", ran / "results.json")
two_ = estimate.forecast(quick); estimate.record(ran, e["time_s"] + 11); three = estimate.forecast(quick)
check("another part: said after three timed checks of its kind, not after two", two_ is None and three and 1 / 1.7 < three["time_s"] / (e["time_s"] + 11) < 1.7, (two_, three))
(parts / ".run-history.json").unlink()

# three finished runs that took 5 times the formula's seconds and 20 kB a node
done = part("done", mesh, timing={"nodes": {"coarse": 3370, "fine": 9736}, "total_s": 90.0}, results={"mesh": {"ccx_peak_bytes": 9736 * 20000}})
for _ in range(3): estimate.record(done)
check("after a check: what that one took, not the formula", 80 < estimate.estimate(done)["time_s"] < 100, estimate.estimate(done))
rows = json.loads((parts / ".run-history.json").read_text())
check("a run is written down without names", len(rows) == 3 and set(rows[0]) == {"nodes", "guess", "s", "formula_s", "peak", "contact"} and rows[0]["nodes"] == 9736, rows[:1])
after = estimate.estimate(bar)
check("corrected by this PC's runs", after["from_runs"] == 3 and after["time_s"] > 3 * e["time_s"] and "corrected by 3 earlier runs" in after["text"], after)
check("contact runs are not corrected by plain ones", estimate.estimate(parts / "touch")["from_runs"] == 0)
for _ in range(60): estimate.record(done)
check("the last 50 are kept", len(json.loads((parts / ".run-history.json").read_text())) == 50)
(parts / ".run-history.json").write_text("not json"); estimate.record(done)
check("a damaged history starts over", len(json.loads((parts / ".run-history.json").read_text())) == 1)
estimate.record(part("never-ran", mesh))
check("nothing to write down, no error", len(json.loads((parts / ".run-history.json").read_text())) == 1)

sys.exit(bool(FAIL))
