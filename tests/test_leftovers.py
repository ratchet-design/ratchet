"""Small fixes of 2026-12-22. Usage (from app/): pixi run python tests/test_leftovers.py
job_status says what the verdict is; a face that carries only a temperature is not called held; a plate with a hole is prismatic for topology.extrude;
check_dfm reads the last built geometry while a job runs, and writes nothing to the part."""
import ast, json, shutil, sys, tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import numpy as np, mcp_server as MS, zones
bad = []


def ok(name, good, got=""):
    print(f"{'PASS' if good else 'FAIL'}  {name}: {got}"); bad.extend([] if good else [name])


def verdict(R, rc):
    d = Path(tempfile.mkdtemp(prefix="left-"))
    try: (d / "results.json").write_text(json.dumps(R)); return MS.rc_meaning(d, rc)
    finally: shutil.rmtree(d, ignore_errors=True)


m = verdict({"analysis": "static", "pass": True, "converged": True}, 0)
ok("no criteria: checked, not 'passed'", "finished, checked: the setup sets no limit" in m and "passed" not in m, m)
m = verdict({"analysis": "static", "pass": False, "converged": False, "sf": {"value": 4.0, "required": 2, "pass": True, "probe": "s"}}, 1)
ok("mesh not converged: not proven", "not proven" in m, m)
m = verdict({"analysis": "static", "pass": True, "converged": True, "sf": {"value": 4.0, "required": 2, "pass": True, "probe": "s"}}, 0)
ok("a judged pass still says passed", m == "passed", m)


class Z:  # three nodes in a line, 1 mm apart; the peak is node 0, on region A
    X = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]]); T = None; brow = {"PART": (0, 3)}
    rm = staticmethod(lambda r, body=None: np.array([r == "A", False, False])); bmask = staticmethod(lambda b: np.ones(3, bool))


zones.gap, real = (lambda Z_, r, i: float(i)), zones.gap
suggest = lambda b: zones.suggest(Z(), {"bcs": [b]}, 0, 2.0, str)
got = suggest({"region": "A", "temperature_C": 100}); ok("a temperature alone is not a held region", got is None, got)
got = suggest({"region": "A", "dofs": [1]}); ok("a support is a held region", (got or {}).get("kind") == "held", got)
zones.gap = real
src = (APP / "topo.py").read_text(encoding="utf-8")  # topo.py is a script: take the one function out of it
fn = next((x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == "slab_volumes"), None); ns = {"np": np}
if fn: exec(compile(ast.Module([fn], []), "topo.py", "exec"), ns)
import gmsh


def plate(step, size=4):  # the tets of a 60 x 40 x 4 plate with a hole; step: the right half is only 1 thick (a real change of section)
    gmsh.clear(); o = gmsh.model.occ; b = o.addBox(0, 0, 0, 60, 40, 4)
    cut = [(3, o.addCylinder(15, 20, 0, 0, 0, 4, 8))] + ([(3, o.addBox(30, 0, 1, 30, 40, 3))] if step else []); o.cut([(3, b)], cut); o.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", size); gmsh.model.mesh.generate(3)
    ids, x, _ = gmsh.model.mesh.getNodes(); x = x.reshape(-1, 3); _, t = gmsh.model.mesh.getElementsByType(4)
    row = np.zeros(int(ids.max()) + 1, int); row[ids.astype(int)] = np.arange(len(ids)); X4 = x[row[t.astype(int)]].reshape(-1, 4, 3)
    return X4[:, :, 2], np.abs(np.einsum("ij,ij->i", np.cross(X4[:, 1] - X4[:, 0], X4[:, 2] - X4[:, 0]), X4[:, 3] - X4[:, 0])) / 6


gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 0)
for step in (False, True):
    h, V = plate(step); sv = ns["slab_volumes"](h, V, 8) if fn else np.zeros(8)
    name = "a stepped plate is not prismatic" if step else "a plate with a hole is prismatic"
    ok(name, fn is not None and abs(sv.sum() - V.sum()) < 1e-6 * V.sum() and (sv.min() < 0.6 * sv.max()) == step, np.round(sv / max(sv.max(), 1e-9), 3).tolist())
gmsh.finalize()
import asyncio
from build123d import Box, export_step

d = Path(tempfile.mkdtemp(prefix="left-dfm-")); (d / "cad").mkdir(); export_step(Box(40, 30, 5), str(d / "cad" / "part.step"))
(d / "brief.json").write_text(json.dumps({"part": "p"})); (d / "report.md").write_text("# report\n")
files = lambda: {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*") if p.is_file()}
MS.mine, MS.state = (lambda i: d), (lambda pd: ("running",)); before = files()
try: said = asyncio.run(MS.check_dfm("p", process="cnc_3axis"))
except Exception as ex: said = f"{type(ex).__name__}: {ex}"
ok("check_dfm runs while a job does and says which geometry it read", said.startswith("DFM cnc_3axis") and "a job is running" in said and "geometry built last" in said, said.split(chr(10))[:2])
ok("and writes nothing to the part", files() == before, sorted(files()))
shutil.rmtree(d, ignore_errors=True)
# the report: two loads of one kind on one face stay two, and the title block has the mass of the shape that was solved
import report, setuppic
force = lambda n: {"region": "TIP", "type": "force", "vector": [0, 0, -n]}
su = {"material": {"name": "steel", "density_t_mm3": 7.85e-9}, "regions": {"TIP": {"plane": {"at": 20, "axis": "x"}}},
      "loads": [{"region": "TIP", "type": "remote", "moment": [100000, 0, 0]}, force(1000), force(4448)]}
d = Path(tempfile.mkdtemp(prefix="left-rep-"))
def ctx(su, r):
    (d / "setup.json").write_text(json.dumps(su)); (d / "results.json").write_text(json.dumps(r)); return report.Ctx(d, "mm")
c = ctx(su, {"analysis": "static", "volume_mm3": 21656, "levels": {"fine": {"nodes": 10}}})
said = report.loads_text(c, None); whats = [m["what"] for m in c.marks]
ok("two forces on one face are two loads", len(c.marks) == 3 and "1,000 N" in said and "4,448 N" in said and not any("up to" in w for w in whats), [said, whats])
m = report.title(d, c)["mass"]; ok("the title block has the mass of the shape that was solved", m == "170 g", m)
m = report.title(d, ctx(su, {"analysis": "frame", "mass_kg": 2.5, "volume_mm3": 1}))["mass"]; ok("and the mass the result states, where it states one", m == "2.5 kg", m)
m = report.title(d, ctx({**su, "mating_parts": [{"name": "other"}]}, {"analysis": "static", "volume_mm3": 21656})); ok("an added part of unknown mass: the number is the first part's", m["mass"] == "170 g" and m["mass_first"] and not report.title(d, ctx(su, {"analysis": "static", "volume_mm3": 21656}))["mass_first"], m)
two = {**su, "loads": None, "steps": [{"name": "a", "loads": [force(1000), force(4448)]}, {"name": "b", "loads": [force(500)]}]}
c = ctx(two, {"analysis": "static"})
got = [report.loads_text(c, "a"), report.loads_text(c, "b"), [(m["what"], m["cases"]) for m in c.marks]]
ok("across cases each case says its own numbers", "1,000 N" in got[0] and "4,448 N" in got[0] and "500 N" in got[1] and "4,448" not in got[1] and len(c.marks) == 2, got)
ok("no mass, no volume: the field stays empty", report.title(d, c)["mass"] == "", report.title(d, c)["mass"])

# page 1 says the most any body moves, not what the main part does
two = {"PART": {"stress_max_MPa": 50.0, "umag_max_mm": 0.026}, "SOLID_2": {"stress_max_MPa": 50.0, "umag_max_mm": 0.097}}
got = report.checked(ctx(su, {"analysis": "static", "parts": two}), report.table("Load cases", [{"t": "Peak stress (MPa)", "num": True}, {"t": "Largest deflection (mm)", "num": True}], [["50", "0.026"]]))["results"]
ok("page 1 takes the highest of all bodies and names it", got[0] == ["Peak stress", "50 MPa"] and got[1][0].startswith("Largest deflection, ") and got[1][1] == "0.097 mm", got)

# every line of the report says something
t = report.table("t", ["a", "b", "c"], [["x", "–", "1"], ["y", "–", "–"]])
ok("a column of nothing but dashes is left out", [x["t"] for x in t["columns"]] == ["a", "c"] and t["rows"] == [["x", "1"], ["y", "–"]], t)
mesh = {"coarse": {"nodes": 5}, "fine": {"nodes": 10}}
said = " ".join(report.mesh_words(ctx(su, {"analysis": "static", "change_pct": {}, "levels": mesh})))
ok("a mesh that was not checked is said to be unchecked", "so a finer mesh may change it" in said, said)
said = report.mesh_words(ctx(su, {"analysis": "modal", "change_pct": {}, "levels": {"coarse": {"nodes": 5, "probes": {"f1": 102.2}}, "fine": {"nodes": 10, "probes": {"f1": 102.1}}}}))
ok("a table that shows a value on both meshes is not said to compare none", said == [], said)
sf = {"probe": "vm", "value": 2.0, "required": 1.5, "yield_MPa": 250, "stress_MPa": 125}
said = " ".join(report.mesh_words(ctx(su, {"analysis": "static", "change_pct": {"tip": 0.5}, "sf": sf, "levels": mesh})))
ok("and so is the stress of the safety factor where the check left it out", "not one of the values compared" in said, said)
c = ctx(su, {"analysis": "static", "change_pct": {"verdict": 0.5}, "sf": sf, "levels": mesh}); said, t = " ".join(report.mesh_words(c)), report.mesh(c)
ok("the engine's verdict entry is the stress of the safety factor", any("0.5%" in r for r in t["rows"]) and "not one of" not in said, (said, t))
zone = {**su, "loads": [force(1000)], "probes": {"vm": {"field": "S", "comp": "mises", "reduce": "max", "region": {"box": {"x": [20, 80]}}}}}
t = report.static_cases(ctx(zone, {"analysis": "static", "sf": sf, "levels": mesh}))
ok("a stress judged on a zone is not called the peak", t["columns"][2]["t"].startswith("Stress judged") and "X 20 to 80 mm" in t["note"] and "over the peak" not in t["note"], t)
(d / "cad").mkdir(exist_ok=True); (d / "cad" / "props.json").write_text(json.dumps({"bbox": [[0, 0, 0], [100, 10, 10]]})); zone["probes"]["vm"]["region"]["box"]["y"] = [-1, 11]
c = ctx(zone, {"analysis": "static", "sf": {**sf, "value": 5.0, "stress_MPa": 50.0, "at": {"xyz": [20, 0, 0], "step": "static"}}, "levels": mesh}); c._frames = {"static": {"stress": {"max": {"value": 80.0}}, "sf": {"min": {"value": 3.125}}}}; got = report.worst(c)["text"]
ok("the picture says that only one place is judged, and how high the stress is elsewhere", got.startswith("Judged only at X 20 to 80 mm. Elsewhere the stress reaches 80 MPa, safety factor 3.13. Worst judged place: x 20"), got)
(d / "cad" / "props.json").unlink()
got = [m["where"] for m in setuppic.marks({"regions": {"PIVOT": {"faces": [12]}, "FACE_3": {"faces": [3]}}, "bcs": [{"name": "damper", "region": {"faces": [13]}, "dofs": [2]}, {"region": "FACE_3", "dofs": [1]}], "loads": [{**force(5), "region": "PIVOT"}]})]
ok("a place with a name is called by it", got == ["Damper (face 13)", "face 3", "Pivot (face 12)"], got)
warm = {**su, "loads": None, "steps": [{"name": "a", "loads": [force(1000)]}, {"name": "b", "loads": []}]}
t = report.static_cases(ctx(warm, {"analysis": "static", "levels": {"fine": {"stress_steps": {"a": 250.0, "b": 1.346e-06}}}}))
ok("round-off stress reads 0", t["rows"][1][2] == "0", t["rows"])
(d / "results.json").write_text(json.dumps({"analysis": "harmonic"})); (d / "setup.json").write_text(json.dumps({**su, "analysis": "harmonic", "loads": [{"type": "base_accel", "accel_g": 1, "direction": [0, 0, 1]}]}))
got = [m["where"] for m in report.front(d, "mm")["setup"]["marks"]]
ok("a base shake acts on all supports", got == ["all supports"], got)
low = {"plane": {"axis": "z", "at": 10}}
got = setuppic.marks({"connections": [{"name": "C", "type": "bonded", "a": low, "b": {**low, "body": "UPPER"}}]})[0]["where"]
ok("a connection on one plane names it once", got == "Z = 10 mm", got)
note = "a held rotation of a shell also carries a moment, which CalculiX does not print"
t = report.reactions(ctx(su, {"analysis": "static", "levels": {"fine": {"equilibrium_note": note, "reactions": {"X0": {"static": {"force": [1, 2, 300], "moment": [500, -200, 0]}}}}}}))
ok("a shell's incomplete moments are not shown as its moments", not any(x["t"].startswith("M") for x in t["columns"]) and "moment" in t["note"], t)
bare = {"analysis": "frame", "material": {"E_MPa": 200000, "yield_MPa": 350}, "frame": {"nodes": {"A": [0, 0, 0], "B": [0, 0, 100]}, "material": {"yield_MPa": 350}, "members": [], "supports": [], "loads": []}}
got = report.title(d, ctx(bare, {"analysis": "frame"}))
ok("a frame's title block names its material and solver", "350 MPa" in got["material"] and "Euler-Bernoulli" in got["solver"], got)
t = report.zones(ctx(su, {"analysis": "static", "sf": {"zones": [{"name": "X0", "volume_pct": 0, "peak_MPa": 12}]}}))
ok("a face that is left out has no reach and no volume", [x["t"].split(" (")[0] for x in t["columns"]] == ["Zone", "Peak stress inside"], t)
shutil.rmtree(d, ignore_errors=True)
print(f"{len(bad)} failed"); sys.exit(1 if bad else 0)
