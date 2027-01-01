"""Native test helpers. The tests run app scripts with the
Python of the pixi environment (start the tests with `pixi run python tests/test_x.py`, so sys.executable is that Python)."""
import ast, asyncio, contextlib, functools, importlib.util, json, os, shutil, socket, subprocess, sys, time, urllib.request
from pathlib import Path

APP = Path(__file__).resolve().parents[1]  # the app folder, one level above tests/
sys.path.insert(0, str(APP))  # the app modules (engine.py, oskit.py, ...) are imported from there
# CalculiX and Gmsh are what the tests compare with: a solver in native/ of this PC changes nothing. A test that wants an external one names it.
for _k in ("RATCHET_EXTERNAL_SOLVER", "RATCHET_EXTERNAL_MESHER"): os.environ.setdefault(_k, "off")
PY = sys.executable
RUN_OUTPUTS = ("mesh", "fea", "viz", "export", "pics", "optimize", "analyses", ".mcp", ".console")  # never copied into a test part

FAIL = []  # the names of the failed checks; a test ends with sys.exit(bool(FAIL))


def ok(name, cond, got="", show=False):  # one check; the value got is printed on a fail, with show also on a pass
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f": {str(got)[:2000]}" if (show or not cond) and str(got) else ""), flush=True)
    if not cond: FAIL.append(name)
    return cond


shown = functools.partial(ok, show=True)


def free_port():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


def stop(proc):
    proc.terminate()
    try: proc.wait(10)
    except subprocess.TimeoutExpired: proc.kill()


@contextlib.contextmanager
def console(parts, log):
    """A console of its own on these parts, its output in the file log; gives its address."""
    base = f"http://127.0.0.1:{(port := free_port())}"
    with open(log, "wb") as out: proc = subprocess.Popen([PY, "console/server.py"], cwd=APP, env={**os.environ, "PARTS_DIR": str(parts), "PORT": str(port), "HOST": "127.0.0.1"}, stdout=out, stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            try:
                if urllib.request.urlopen(base + "/healthz", timeout=2).status == 200: break
            except OSError: time.sleep(0.3)
        else: raise RuntimeError("console did not start: " + Path(log).read_text(errors="replace")[-500:])
        yield base
    finally: stop(proc)


def mcp_server(env, log):
    """The body of a pytest fixture (yield from): mcp_server.py on env["MCP_PORT"], its output in the file log."""
    with open(log, "w") as out: srv = subprocess.Popen([PY, str(APP / "mcp_server.py")], env=env, cwd=APP, stdout=out, stderr=subprocess.STDOUT)
    for _ in range(120):
        try: socket.create_connection(("127.0.0.1", int(env["MCP_PORT"])), 1).close(); break
        except OSError: time.sleep(0.5)
    yield srv
    stop(srv)


def mcp_client(base):
    import httpx2
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client
    return Client(streamable_http_client(base + "/mcp", http_client=httpx2.AsyncClient(timeout=120)))


def mcp_call(base, tool, **a):  # (refused, text, number of pictures) of one tool call
    async def go():
        async with mcp_client(base) as c: r = await c.call_tool(tool, a)
        return r.is_error, "\n".join(x.text for x in r.content if x.type == "text"), sum(x.type == "image" for x in r.content)
    return asyncio.run(go())


def pixi_python():
    """The Python of the app's pixi environment for a test that itself runs in another Python (the browser tests), or None: RATCHET_PIXI_PY,
    this checkout's .pixi, this very Python when it has the app's packages, else the .pixi of a checkout next to this one."""
    rel = Path(".pixi", "envs", "default", *(("python.exe",) if os.name == "nt" else ("bin", "python")))
    near = [r / "app" / rel for r in APP.parents[:6]]
    own = [sys.executable] if importlib.util.find_spec("build123d") and importlib.util.find_spec("gmsh") else []
    for p in (os.environ.get("RATCHET_PIXI_PY"), APP / rel, *own, *near):
        if p and Path(p).is_file():
            return str(p)
    return next((str(p) for p in APP.parents[2].glob(f"*/*/app/{rel.as_posix()}")), None)

def run(script, *args, env=None, timeout=None, stdin=None):
    """Runs <script> with the environment's Python; returns the CompletedProcess (text, stdout and stderr captured)."""
    return subprocess.run([PY, str(APP / script), *map(str, args)], cwd=APP, input=stdin, capture_output=True, text=True,
                          env={**os.environ, **(env or {})}, timeout=timeout)


def seg(text, name):  # one top-level def or assignment of a module, as source
    for n in ast.parse(text).body:
        if isinstance(n, ast.FunctionDef) and n.name == name: return ast.get_source_segment(text, n)
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets): return ast.get_source_segment(text, n)
    raise KeyError(name)


def copy_part(name, dest_root, src_root=APP / "parts"):
    """Copies parts/<name> into dest_root without earlier run outputs; returns the copy's path."""
    dst = Path(dest_root) / name
    shutil.copytree(Path(src_root) / name, dst, ignore=shutil.ignore_patterns(*RUN_OUTPUTS), dirs_exist_ok=True)
    return dst


BLOCK = """import json
from build123d import *
A = (Align.MIN, Align.MIN, Align.MIN); H = {"H": 10, **json.load(open("params.json"))}["H"]
DIMS = [{"name": "H", "label": "H", "value": 10, "min": 5, "max": 30, "step": 0.5}]
part = Box(100, 20, H, align=A) - Pos(40, 10, 0) * Cylinder(4, 60)
"""
BLOCK_SETUP = {"analysis": "static", "material": {"name": "test steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "Sut_MPa": 500, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 5},
               "regions": {"X0": {"plane": {"axis": "x", "at": 0}}, "END": {"plane": {"axis": "x", "at": 100}}}, "bcs": [{"region": "X0", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "END", "vector": [0, 0, -300]}],
               "probes": {"u": {"region": "END", "field": "U", "comp": "uz", "reduce": "mean"}, "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.2}}


def block(folder):  # a part with one dimension, for the warm worker
    pd = Path(folder, "parts", "block")
    for d in ("cad", "inputs", ".mcp"): (pd / d).mkdir(parents=True)
    for f, s in (("brief.json", json.dumps({"part": "block", "title": "block", "objective": "analysis"})), ("cad/part.py", BLOCK), ("cad/params.json", "{}"), ("setup.json", json.dumps(BLOCK_SETUP))): (pd / f).write_text(s, encoding="utf-8")
    return pd


def head(pd):  # what the page is told beside the last live surface
    import surface
    return surface.read_header(Path(pd, ".mcp", "live.bin"))


def updates(pd, var, man, values=(10, 12)):  # the live results of these values of H, by a warm worker of its own that starts with the variable `var` = man
    import live
    live.stop(); os.environ[var] = man
    try: return [live.request({"part": str(pd), "refine": True, "params": {"H": h}}) for h in values]
    finally: live.stop()
