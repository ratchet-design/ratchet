"""Regression checks for the round-40 e2e findings. Run: python tests/test_r40_findings.py.
F1 the deliverable's report.md gives the DFM verdict too; F5 a zip taken during a rerun keeps the shown result and pictures;
F2 the mode_local advice refines from a mesh.local already there and says the mode stayed; F3 the node-limit refusal never calls its
margin size "the smallest"; F10 a plane support on no CAD face is refused; F11 an agent job with no gate reads Analysis."""
import importlib.util, io, json, math, os, re, sys, tempfile, zipfile
from pathlib import Path
from testkit import FAIL, seg, ok as check

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
src = (HERE / "engine.py").read_text(encoding="utf-8")

tmp = Path(tempfile.mkdtemp(prefix="r40-"))
os.environ["PARTS_DIR"] = str(tmp / "parts")
(tmp / "parts").mkdir()
spec = importlib.util.spec_from_file_location("srv_r40", HERE / "console" / "server.py")
srv = importlib.util.module_from_spec(spec); spec.loader.exec_module(srv)

# a passing FEA with a failed DFM check: the zip's report.md says FAIL (DFM), as job_results and START_HERE do
pd = tmp / "parts" / "dfm-part"; (pd / "pics").mkdir(parents=True)
R = {"analysis": "static", "pass": True, "sf": {"value": 4.9, "required": 2, "pass": True}, "levels": {"fine": {"nodes": 10}}}
(pd / "results.json").write_text(json.dumps(R))
(pd / "dfm.json").write_text(json.dumps({"pass": False, "process": "am_fdm", "violations": [{}] * 30}))
(pd / "report.md").write_text("# r\n<!-- engine:begin -->\nStatic, C3D10. Overall: **PASS**.\n<!-- engine:end -->\n", encoding="utf-8")
(pd / "pics" / "fine-sf.png").write_bytes(b"png")
z = zipfile.ZipFile(io.BytesIO(srv.deliverable(pd)))
rep = z.read("dfm-part/report.md").decode()
check("F1: zip report.md carries the DFM FAIL", "Overall: **FAIL** (breaks 30 make rules for 3D print (FDM); the FEA itself passed)" in rep and "**PASS**" not in rep, rep)
check("F1: report_md leaves a passing DFM alone", "Overall: **PASS**" in srv.report_md(pd, {**R, "pass": True}) if (pd / "dfm.json").write_text(json.dumps({"pass": True})) else False)

# a rerun is running: results.json and pics/ were set aside; the zip still holds them under their own names
(pd / "dfm.json").unlink()
import jobs
jobs.set_aside(pd)
srv.mcp_job = lambda p: ("running", "")
names = zipfile.ZipFile(io.BytesIO(srv.deliverable(pd))).namelist()
check("F5: zip during a rerun holds the shown results.json", "dfm-part/results.json" in names, names)
check("F5: zip during a rerun holds the shown pictures", "dfm-part/pics/fine-sf.png" in names, names)
check("F5: the Results panel's zip list names them", {"results.json", "pics/"} <= {k for k, _ in srv.zip_contents([r for _, r in srv.zip_files(pd)])})

# an agent job and no set_status: the gate reads Analysis, not Brief; a gate the agent set is kept
st = srv.job_status(pd, {"state": "running"})
check("F11: agent job without a gate reads analysis", st.get("gate") == "analysis", st)
check("F11: a set gate is kept", srv.job_status(pd, {"state": "running", "gate": "report"}).get("gate") == "report")

# mode_where refines from a mesh.local that already covers the spot, and says the mode stayed
import numpy as np
import viz  # engine.mode_where uses viz.clusters
ns = {"viz": viz, "np": np, "json": json}
exec(seg(src, "mode_where"), ns)
used = np.arange(1, 2001); X = np.column_stack([np.linspace(0, 100, 2000), np.zeros(2000), np.zeros(2000)])
blk = [[int(n), 0.0, 0.0, 0.0] for n in used]
for n, u in ((200, 1.0), (201, 0.8), (202, 0.5)): blk[n - 1][3] = u
fn = {83: {199, 200, 201, 202}}
w0 = ns["mode_where"](blk, X, used, fn, 2.5)
check("F2: first advice is a third of the mesh size", '"size_mm": 0.83' in w0 and "already there" not in w0, w0)
loc = [{"box": {"x": [5, 15], "y": [-1, 1], "z": [-1, 1]}, "size_mm": 0.83}]
w1 = ns["mode_where"](blk, X, used, fn, 2.5, loc)
check("F2: with that mesh.local there, the advice is finer", '"size_mm": 0.28' in w1 and '"size_mm": 0.83' not in w1, w1)
check("F2: and it says the mode stayed (likely CAD)", "already there and the mode stayed" in w1 and "CAD" in w1, w1)
far = [{"box": {"x": [50, 60], "y": [-1, 1], "z": [-1, 1]}, "size_mm": 0.83}]
check("F2: a mesh.local elsewhere changes nothing", ns["mode_where"](blk, X, used, fn, 2.5, far) == w0)
check("F2: a faces mesh.local on the mode's face counts", "already there" in ns["mode_where"](blk, X, used, fn, 2.5, [{"faces": [83], "size_mm": 1.0}]))

# the node-limit refusal: 1.5 mm gave 873886 fine nodes; 2.0 mm (453665) fits, so the message never calls its margin size the smallest
ns = {"os": os, "solvers": __import__("solvers"), "math": math, "json": json, "re": re, "np": np, "path": lambda *a: os.path.join(str(tmp), "__none__", *a)}
exec(src[src.index("def fit_size("):src.index("def cap_check(")], ns)
ns.update(mem_total=lambda: 64e9, NODES={"coarse": 873886 / 1.5 ** 1.9, "fine": 873886}, prev_fine=lambda: None)
os.environ["MAX_NODES"] = "500000"
sc = ns["sizes"](1.5, 1.5)[0]; e = ns["cap_edge"](1.5, 1.5); why = ns["capwhy"](1.5, 1.5)
check("F3: no 'smallest' claim", "smallest" not in why, why)
check("F3: the estimated edge is finer than the margin size and near 2.0 mm", e < sc and 1.9 <= e <= 2.1, (e, sc))
check("F3: the message names the margin and the edge", "15% margin" in why and f"{e:.1f} mm" in why, why)
os.environ.pop("MAX_NODES")

# validate refuses a plane support that lies on no CAD face (a line support), keeps one on a face
import subprocess
fp = tmp / "plane-part"; (fp / "cad").mkdir(parents=True)
bb = lambda x0, y0, z0, x1, y1, z1: [x0, y0, z0, x1, y1, z1]
faces = [{"id": 1, "type": "Plane", "bbox": bb(0, 5, 0, 8, 5, 40)}, {"id": 2, "type": "Plane", "bbox": bb(0, 95, 0, 8, 95, 40)},
         {"id": 3, "type": "Plane", "bbox": bb(0, 5, 0, 0, 95, 40)}, {"id": 4, "type": "Plane", "bbox": bb(8, 5, 0, 8, 95, 40)}]
(fp / "cad" / "faces.json").write_text(json.dumps(faces)); (fp / "cad" / "props.json").write_text(json.dumps({"bbox": [[0, 5, 0], [8, 95, 40]]}))
S = lambda at: {"material": {"E_MPa": 70000, "nu": 0.33}, "mesh": {"size_mm": 2}, "regions": {"PIVOT": {"plane": {"axis": "y", "at": at}}},
                "bcs": [{"region": "PIVOT", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": {"faces": [4]}, "vector": [0, 0, -1000]}]}
run = lambda at: subprocess.run([sys.executable, str(HERE / "engine.py"), str(fp), "check"], input=json.dumps(S(at)), capture_output=True, text=True, timeout=120)
r60 = run(60)
if "ModuleNotFoundError" in r60.stderr or "ImportError" in r60.stderr: print("F10: SKIP (engine needs the CAD libraries: the pixi environment has them)")
else:
    check("F10: a plane support at y=60 (on no face) is refused", "lies on no CAD face" in r60.stdout + r60.stderr, r60.stdout[-600:] + r60.stderr[-300:])
    r5 = run(5)
    check("F10: a plane support on face 1 (y=5) is accepted", "lies on no CAD face" not in r5.stdout + r5.stderr, r5.stdout[-600:])
print("FAILS:", len(FAIL)); sys.exit(1 if FAIL else 0)
