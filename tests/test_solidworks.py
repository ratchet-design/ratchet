"""SOLIDWORKS check, in two parts. link: a block made here is taken into the console, one dimension is changed there, and the new volume must be right;
a change SOLIDWORKS cannot rebuild must leave the last good part. rebuild: export.py's solidworks/feature_graph.json is built in SOLIDWORKS through SolidPilot's MCP server and exported as
rebuilt.step, which is compared with the analysed body: volume within 0.1 %, bounding box, centre of mass, number of solids.
Parts: those of test_freecad.py, plus a revolved boss (SolidPilot has no revolved cut, so own-revolve must be refused by name).
Works only on documents it makes: it stops when SOLIDWORKS already has a document open, and closes SOLIDWORKS only if it started it.
Skips when SolidPilot is not set up: SOLIDPILOT = the folder that holds adapters/claude/server.py and .venv.
Usage (from the repository folder): pixi run python tests/test_solidworks.py [--plan] [link] [part name ...]
--plan stops after SolidPilot's own check of the graph, which needs no SOLIDWORKS."""
import http.client, json, os, shutil, socket, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
import testkit
from test_freecad import OWN, differences, extrude, make_own, poly, rect, revolve, sketch, XY, XZ

REPO_MCP = os.path.join(os.path.dirname(testkit.APP), ".mcp.json")
REFUSED = {"own-revolve": "no revolved cut"}
PARTS = {**OWN, "own-revolve-add": [sketch("sk_base", XZ, poly((5, 0), (20, 0), (20, 6), (12, 6), (12, 25), (5, 25))), revolve("base", "sk_base", "new"),
                                    sketch("sk_flange", XZ, rect(11, 14, 16, 18)), revolve("collar", "sk_flange", "add")]}


def solidpilot():
    """(python, server.py) of SolidPilot, or None."""
    d = os.environ.get("SOLIDPILOT")
    if not d and os.path.exists(REPO_MCP):
        s = json.load(open(REPO_MCP, encoding="utf-8")).get("mcpServers", {}).get("solidpilot")
        if s: d = os.path.normpath(os.path.join(s["args"][-1], "..", "..", ".."))
    pair = d and (os.path.join(d, ".venv", "Scripts", "python.exe"), os.path.join(d, "adapters", "claude", "server.py"))
    return pair if pair and all(map(os.path.isfile, pair)) else None


class Pilot:
    """SolidPilot's MCP server over stdio."""
    def __init__(self, py, server):
        self.p = subprocess.Popen([py, server], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        self.n = 0
        self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}})
        self.send({"method": "notifications/initialized"})

    def send(self, m):
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", **m}) + "\n"); self.p.stdin.flush()

    def rpc(self, method, params):
        self.n += 1
        self.send({"id": self.n, "method": method, "params": params})
        for line in self.p.stdout:
            m = json.loads(line)
            if m.get("id") == self.n:
                if "error" in m: raise RuntimeError(m["error"])
                return m["result"]
        raise RuntimeError("SolidPilot ended")

    def __call__(self, tool, **args):
        """The tool's text; RuntimeError when it failed."""
        r = self.rpc("tools/call", {"name": tool, "arguments": args})
        t = "\n".join(c.get("text", "") for c in r["content"])
        if r.get("isError") or t.startswith("FAILED"): raise RuntimeError(f"{tool}: {t[:700]}")
        return t


def plan(py, server, graph):
    """What SolidPilot's own validation says against the graph file ('' = nothing)."""
    code = "import sys, json; sys.path.insert(0, sys.argv[1]); from pycompiler.ir_schema import validate; print(json.dumps(validate(json.load(open(sys.argv[2], encoding='utf-8')))))"
    root = os.path.normpath(os.path.join(os.path.dirname(server), "..", "..", "compiler", "solidworks"))
    r = subprocess.run([py, "-c", code, root, graph], capture_output=True, text=True)
    return "; ".join(json.loads(r.stdout)) if r.returncode == 0 else r.stderr[-400:]


def build(pilot, d, out, graph):
    """rebuilt.step of this graph, in a document of its own that is closed again."""
    base = next((f for f in ("base.step", "part.step") if os.path.exists(os.path.join(d, "export", f))), None) if json.load(open(os.path.join(d, "cad", "features.json")))["nodes"][0]["type"] == "import" else None
    step = os.path.join(out, "rebuilt.step")
    pilot("open_document", file_path=os.path.abspath(os.path.join(d, "export", base))) if base else pilot("open_new_part")
    try:
        if graph["nodes"]:
            t = pilot("submit_feature_graph", graph=json.dumps(graph), fresh_document=False)
            if "COMPLETED" not in t: raise RuntimeError(t[:700])
        # the bridge's own export: SolidPilot's writes only the selected body, and its last extrude is still selected
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(testkit.APP, "bridge", "ps", "sw.ps1"), "-Action", "export", "-Path", os.path.abspath(step)], capture_output=True, text=True)
        if not os.path.exists(step): raise RuntimeError((r.stdout + r.stderr)[-500:])
    finally:
        pilot("close_document")
    return step


def link(pilot, tmp):
    """What went wrong between SOLIDWORKS and the console, as a list."""
    parts = os.path.join(tmp, "console-parts"); os.makedirs(parts)
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    os.environ.update(PARTS_DIR=parts, DATA_HOME=tmp, PORT=str(port), ENGINE_LOCK=os.path.join(tmp, "engine.lock"), RATCHET_NO_UPDATE_CHECK="1")
    sys.path[:0] = [testkit.APP, os.path.join(testkit.APP, "console")]
    import cadlink, server as con
    srv = con.Server(("127.0.0.1", port), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()

    def page(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=400)
        c.request(method, path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"})
        r = c.getresponse(); b = r.read(); c.close()
        return r.status, json.loads(b)
    bad, near = [], lambda a, b: isinstance(a, (int, float)) and abs(a / b - 1) < 1e-3
    def ok(what, cond, got):
        print(("PASS " if cond else "FAIL ") + what + ("" if cond else f": {got}"), flush=True)
        if not cond: bad.append(what)
        return cond
    d = make_own("link-block", [sketch("sk", XY, rect(0, 0, 40, 20)), extrude("block", "sk", depth=10), sketch("sk2", XY, rect(40, 0, 50, 20)), extrude("wing", "sk2", "add", depth=5)], tmp); testkit.run("export.py", d, "solidworks")
    pilot("open_new_part")
    try:
        t = pilot("submit_feature_graph", graph=open(os.path.join(d, "export", "solidworks", "feature_graph.json"), encoding="utf-8").read(), fresh_document=False)
        if not ok("a block is made in SOLIDWORKS", "COMPLETED" in t, t[:500]): return bad
        U = "/api/parts/block/cad"; con.create_part({"part": "block", "title": "Block", "objective": "Link test", "sf_required": "2"}, [])
        s, b = page("POST", U + "/take", {"cad": "solidworks"})
        if not ok("it is taken in with the right volume", s == 200 and near(b["volume_mm3"], 9000), b): return bad
        dims = {x["name"]: x["value"] for x in b["link"]["dims"]}; print(f"     {dims}")
        name = next((n for n, v in dims.items() if v == 10), None)
        if not ok("its thickness is in the list", name, dims): return bad
        s, b = page("POST", U + "/dims", {"params": {name: 16}}); ok("16 mm set in the page comes back with the right volume", s == 200 and near(b["volume_mm3"], 13800), b)
        s, b = page("POST", U + "/dims", {"params": {name: -5}}); ok("a length SOLIDWORKS cannot take is refused with a message", s == 422 and "greater than 0" in b["error"], (s, b))
        value = lambda: {x["name"]: x["value"] for x in page("GET", U)[1]["link"]["dims"]}[name]
        ok("the part and SOLIDWORKS keep the last good value", value() == 16 and near(cadlink.bridge("solidworks", "")[0].tool("get_active_part")["volume_mm3"], 13800), value())
        there, L = lambda: page("GET", "/api/cad")[1]["links"][0]["open"]["shape"], page("GET", U)[1]["link"]; ok("the shape there is the one here", there() and there() == L["shape"], (there(), L["shape"]))
        wing = next(n for n, v in dims.items() if v == 5); B = cadlink.bridge("solidworks", "")[0]; B.tool("set_dimension", name=wing, value=9); B.tool("set_dimension", name=name, value=15); q = there()  # 800 mm2 of block, 200 mm2 of wing
        ok("a change in SOLIDWORKS that keeps the volume is another shape", near(q["volume_mm3"], 13800) and q["center_mm"] != L["shape"]["center_mm"] and q["inertia_mm2"] != L["shape"]["inertia_mm2"], (q, L["shape"])); B.tool("set_dimension", name=wing, value=5); B.tool("set_dimension", name=name, value=16)
        s, b = page("POST", "/api/parts/block/undo", {}); ok("Undo in the page takes the change back", s == 200 and value() == 10, (s, b))
    finally:
        pilot("close_document"); cadlink.close_all(); srv.shutdown()
    return bad


def running(exe="SLDWORKS.exe"):
    """The process ids of this program."""
    rows = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {exe}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout.splitlines()
    return {int(l.split('","')[1]) for l in rows if l.startswith(f'"{exe}"')}


HELPER = "SolidworksExecution.exe"  # SolidPilot starts it detached; while it lives it holds SOLIDWORKS open


def leave(own):
    """Closes the SOLIDWORKS this test started (its process ids), unless a document is open in it. A plain .ExitApp() fails: PowerShell does not find SOLIDWORKS's type library (see bridge/ps/sw.ps1)."""
    ps = """$ErrorActionPreference = 'Stop'; $sw = [Runtime.InteropServices.Marshal]::GetActiveObject('SldWorks.Application')
function C($m) { [System.__ComObject].InvokeMember($m, [Reflection.BindingFlags]'InvokeMethod, GetProperty', $null, $sw, @()) }
if (C 'GetDocumentCount') { throw 'a document is open' }; [void](C 'ExitApp')"""
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    for _ in range(20):
        if r.returncode or not running() & own: break
        time.sleep(1)
    if not r.returncode:  # it can stay behind without a window after ExitApp, with no document in it
        for pid in running() & own: subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
        time.sleep(3)
    print("SOLIDWORKS is closed" if not running() & own else f"SOLIDWORKS is still open: {r.stderr.strip()[:300]}", flush=True)


def main(args):
    sp = solidpilot()
    if not sp:
        print("SKIP: SolidPilot not found, so the SOLIDWORKS rebuild was not checked (set SOLIDPILOT to its folder)")
        return 0
    only, live = [a for a in args if a != "--plan"], "--plan" not in args
    parts = os.path.join(testkit.APP, "parts")
    repo = sorted(n for n in os.listdir(parts) if os.path.exists(os.path.join(parts, n, "cad", "features.json")))
    tmp = tempfile.mkdtemp(prefix="solidworks-")
    failed, rows, pilot, started, helpers, own = [], [], None, False, running(HELPER), set()
    try:
        do_link = live and (not only or "link" in only)
        dirs = {n: make_own(n, PARTS[n], tmp) if n in PARTS else str(testkit.copy_part(n, tmp)) for n in repo + list(PARTS) if not only or n in only}
        with ThreadPoolExecutor(3) as pool:  # before SOLIDWORKS is started, which takes 2 GB
            exports = dict(zip(dirs, pool.map(lambda d: testkit.run("export.py", d, "solidworks"), dirs.values())))
        if live:
            started = not running()
            pilot = Pilot(*sp)
            state = pilot("ensure_ready")
            print(state, flush=True); own = running()
            if not started and "active_document=None" not in state:
                print("STOP: SOLIDWORKS has a document open. Close it first: this test works only on documents it makes.")
                return 1
        if do_link:
            bad = link(pilot, tmp); rows.append(f"| link to the page | - | {'; '.join(bad) or 'right volumes'} |")
            if bad: failed.append("link")
        for name, d in dirs.items():
            out, dv, bad, r = os.path.join(d, "export", "solidworks"), None, [], exports[name]
            g, said = os.path.join(out, "feature_graph.json"), (r.stdout + r.stderr).strip()[-300:]
            if name in REFUSED:
                if REFUSED[name] not in said or os.path.exists(g): bad = [f"not refused: exit {r.returncode} {said}"]
            elif r.returncode or not os.path.exists(g):
                bad = [f"export.py exit {r.returncode}: {said}"]
            else:
                graph = json.load(open(g, encoding="utf-8"))
                wrong = plan(*sp, g) if graph["nodes"] else ""
                if wrong: bad = [wrong]
                elif live:
                    try: dv, bad = differences(build(pilot, d, out, graph), os.path.join(d, "cad", "part.step"))
                    except RuntimeError as e: bad = [str(e)]
            word = "refused by name" if name in REFUSED else "match" if live else "graph is valid"
            rows.append(f"| {name} | {'-' if dv is None else f'{dv:+.4f} %'} | {'; '.join(bad) or word} |")
            print(rows[-1], flush=True)
            if bad: failed.append(name)
    finally:
        if pilot:
            pilot.p.stdin.close(); pilot.p.wait(20)
            if started:  # nothing but our own closed documents was in it
                for pid in running(HELPER) - helpers: subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
                leave(own)
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n".join(["| part | volume difference | result |", "|---|---|---|"] + rows))
    print(f"SOLIDWORKS rebuild{'' if live else ' (plan only)'}: {len(rows) - len(failed)} of {len(rows)} parts pass" + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
