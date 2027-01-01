"""Regression checks for the round-43 e2e findings. Run from the repository folder: pixi run python tests/test_r43_findings.py
F1 a part file is streamed, and running out of memory gives a 503 with a reason, never a 500; F2 a plane outside the part gets one
message (no 'cuts through the solid'); F4 a local mode's spots are boxed one by one; F8 list_parts and the console read one gate."""
import errno, importlib.util, json, os, subprocess, sys, tempfile, threading, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from testkit import FAIL, ok as check

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

tmp = Path(tempfile.mkdtemp(prefix="r43-"))
os.environ["PARTS_DIR"] = str(tmp / "parts")
(tmp / "parts").mkdir()
spec = importlib.util.spec_from_file_location("srv_r43", HERE / "console" / "server.py")
srv = importlib.util.module_from_spec(spec); spec.loader.exec_module(srv)

# a large viz file comes back whole (streamed), and an out-of-memory read is a 503 with Retry-After, not a 500
pd = tmp / "parts" / "big-part"; (pd / "viz").mkdir(parents=True)
body = json.dumps({"v": list(range(400000))}).encode()
(pd / "viz" / "fine.json").write_bytes(body)
hs = ThreadingHTTPServer(("127.0.0.1", 0), srv.H); threading.Thread(target=hs.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{hs.server_address[1]}/parts/big-part/files/viz/fine.json"
try:
    with urllib.request.urlopen(url) as r: got = r.read(); code = r.status
except urllib.error.HTTPError as e: got, code = e.read(), e.code
check("F1: the viz file streams back whole (200)", code == 200 and got == body, (code, len(got), len(body)))
real_open = Path.open
def enomem(self, *a, **k):
    if self.name == "fine.json": raise OSError(errno.ENOMEM, "Cannot allocate memory")
    return real_open(self, *a, **k)
Path.open = enomem
try:
    with urllib.request.urlopen(url) as r: code, hdr, got = r.status, r.headers, r.read()
except urllib.error.HTTPError as e: code, hdr, got = e.code, e.headers, e.read()
finally: Path.open = real_open
check("F1: out of memory is a 503 with Retry-After and a reason", code == 503 and hdr.get("Retry-After") and "memory" in json.loads(got)["error"], (code, got[:200]))
try:
    with urllib.request.urlopen(url.replace("fine.json", "none.json")) as r: code = r.status
except urllib.error.HTTPError as e: code = e.code
check("F1: a missing file is still a 404", code == 404, code)
hs.shutdown()

# one gate rule for list_parts and the console: an agent job with no set_status is at Analysis
gp = tmp / "parts" / "gate-part"; (gp / ".mcp").mkdir(parents=True)
check("F8: no job, no gate", srv.gate_of(gp, {}) is None)
(gp / ".mcp" / "job.json").write_text(json.dumps({"pid": 1, "started": 1}))
check("F8: a submitted job with no gate reads analysis", srv.gate_of(gp, {}) == "analysis" and srv.job_status(gp, {"state": "running"}).get("gate") == "analysis")
check("F8: the agent's own gate wins", srv.gate_of(gp, {"gate": "report"}) == "report")

# a local mode that moves nodes at two far spots gets one small box per spot, the peak's spot first
import numpy as np
try:
    import viz
    P = np.array([[15, -25, 47], [15.5, -25, 47], [16, -24.6, 47.2], [13, 54, -3.9], [13.4, 54.3, -3.5]], float)
    sp = viz.clusters(P, 1, 2.0)
    check("F4: two spots, the peak's first", [sorted(x.tolist()) for x in sp] == [[0, 1, 2], [3, 4]], sp)
except ImportError as ex:
    print(f"F4: SKIP ({ex})")

# a plane outside the part gets the 'outside the part' line only, never the 'cuts through the solid' one
fp = tmp / "plane-part"; (fp / "cad").mkdir(parents=True)
bb = lambda x0, y0, z0, x1, y1, z1: [x0, y0, z0, x1, y1, z1]
faces = [{"id": 1, "type": "Plane", "bbox": bb(0, 5, 0, 8, 5, 40)}, {"id": 2, "type": "Plane", "bbox": bb(0, 95, 0, 8, 95, 40)},
         {"id": 3, "type": "Plane", "bbox": bb(0, 5, 0, 0, 95, 40)}, {"id": 4, "type": "Plane", "bbox": bb(8, 5, 0, 8, 95, 40)}]
(fp / "cad" / "faces.json").write_text(json.dumps(faces)); (fp / "cad" / "props.json").write_text(json.dumps({"bbox": [[0, 5, 0], [8, 95, 40]]}))
S = {"material": {"E_MPa": 70000, "nu": 0.33}, "mesh": {"size_mm": 2}, "regions": {"AIR": {"plane": {"axis": "x", "at": 50}}},
     "bcs": [{"region": "AIR", "dofs": [1]}, {"region": {"faces": [1]}, "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": {"faces": [4]}, "vector": [0, 0, -1000]}]}
r = subprocess.run([sys.executable, str(HERE / "engine.py"), str(fp), "check"], input=json.dumps(S), capture_output=True, text=True, timeout=120)
if "ModuleNotFoundError" in r.stderr or "ImportError" in r.stderr: print("F2: SKIP (engine needs the CAD libraries: the pixi environment has them)")
else:
    o = r.stdout + r.stderr
    check("F2: the plane outside the part is named once", "plane x=50 is outside the part (x 0 to 8)" in o and "cuts through the solid" not in o, o[-600:])
    S["regions"]["AIR"]["plane"]["at"] = 4
    o = (r2 := subprocess.run([sys.executable, str(HERE / "engine.py"), str(fp), "check"], input=json.dumps(S), capture_output=True, text=True, timeout=120)).stdout + r2.stderr
    check("F2: a plane inside the part on no face is still refused", "lies on no CAD face" in o, o[-600:])
# a buckle level whose rescale overshoots takes the load scale the other level found in range, not another 10x step
import ast
esrc = (HERE / "engine.py").read_text(encoding="utf-8")
fn = next(ast.get_source_segment(esrc, n) for n in ast.parse(esrc).body if isinstance(n, ast.FunctionDef) and n.name == "buckle_rescale")
def rescale(seq, ok):
    calls, scales = [], []
    g = {"BUCKLE_OK": ok, "BS": 1e-3, "log": lambda s, m: None, "jwrite": lambda *a: None, "path": lambda *p: "", "level_deck_job": lambda *a: None,
         "level_solve": lambda *a: (calls.append(1), scales.append(Z.bs)), "dat_table": lambda *a: seq[min(len(calls), len(seq) - 1)]}
    exec(fn, g); Z = type("Z", (), {"bs": 1e-3})()
    g["buckle_rescale"]({"buckle": 3, "mesh": {}}, "fine", 2.0, Z, None)
    return scales, len(calls)
sc, n = rescale([[1.2e7, 1.3e7, 1.4e7], [6.0, 6.2, 6.5]], {"scale": 41.32})
check("F3: the sibling level's in-range scale is used at once (one rescale)", n == 1 and sc == [41.32], (sc, n))
ok = {}; sc, n = rescale([[1.2e5, 1.3e5, 1.4e5], [3.0, 3.1, 3.2]], ok)
check("F3: a level landing in range shares its scale", n == 1 and ok.get("scale") == sc[0], (ok, sc))

# a submit_job with no bcs, no mesh.size_mm and no inspect_part lists all three problems in one refusal (needs the mcp SDK)
try:
    import mcp_server as ms  # noqa: E402 (mcp_server imports billing: fcntl, Linux only)
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError as ex:
    ms = None; check("F6: submit_job lists every setup problem at once (needs the mcp SDK: the pixi environment has them)", False, ex)
if ms:
    import shutil, tempfile
    tmp6 = Path(tempfile.mkdtemp(prefix="r43-f6-"))
    parts6 = tmp6 / "parts"; pd6 = parts6 / "bracket"; (pd6 / "inputs").mkdir(parents=True)
    (pd6 / "brief.json").write_text(json.dumps({"title": "B"})); (pd6 / "inputs" / "part.step").write_text("x")
    ms.console.PARTS = parts6
    try:
        ms.submit_job("bracket", {"material": {"E_MPa": 2e5, "nu": 0.3}, "bcs": [], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, 1]}]})
        msg6 = "no refusal"
    except ToolError as ex:
        msg6 = str(ex)
    shutil.rmtree(tmp6, ignore_errors=True)
    check("F6: bcs empty is named", "bcs is empty" in msg6, msg6)
    check("F6: mesh.size_mm missing is named", "mesh.size_mm is missing" in msg6, msg6)
    check("F6: inspect_part first is named", "call inspect_part first" in msg6, msg6)
print("FAILS:", len(FAIL)); sys.exit(1 if FAIL else 0)
