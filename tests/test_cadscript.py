"""CAD scripts of the user's AI (cadscript.py): create_part and rebuild_part. Run from the repository folder: pixi run python tests/test_cadscript.py
Parts, each alone as an argument: text (what a script may say), page (the user's click), mcp (create, correct, redesign with loads), rebuild (an uploaded STEP file, wrong and right)."""
import asyncio, json, math, os, socket, subprocess, sys, tempfile, threading, time
from pathlib import Path
from testkit import FAIL, ok

HERE = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="cadscript-test-")); PARTS = TMP / "parts"; PARTS.mkdir()
with socket.socket() as a, socket.socket() as b: a.bind(("127.0.0.1", 0)); b.bind(("127.0.0.1", 0)); PORT, MCP = a.getsockname()[1], b.getsockname()[1]
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), PORT=str(PORT), MCP_PORT=str(MCP), ENGINE_LOCK=str(TMP / "engine.lock"), RATCHET_NO_UPDATE_CHECK="1"); os.environ.pop("ENGINE_LOCK_HELD", None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import cadscript, contract, dims, events



def dim(n, v, lo, hi, step=1, **k): return {"name": n, "label": n, "value": v, "min": lo, "max": hi, "step": step, **k}
ARM = 'from build123d import *\nb = Pos(P["L"] / 2, 0, 0) * Box(P["L"], 30, P["T"])\npart = b - Pos(12, 0, 0) * Cylinder(P["D"] / 2, P["T"])'
ARM_D = [dim("L", 80, 60, 120), dim("T", 8, 4, 12, .5), dim("D", 10, 6, 16, .5, kind="diameter")]
PLATE = '''from build123d import *
L, T, D = P["L"], P["T"], P["D"]
b = Pos(L / 2, 20, T / 2) * Box(L, 40, T)
b = fillet(b.edges().filter_by(Axis.X).group_by(Axis.Z)[-1].sort_by(Axis.Y)[0], P["R"])
part = b - Pos(20, 20, T / 2) * Cylinder(D / 2, T) - Pos(55, 20, T / 2) * Cylinder(3, T) - Pos(55, 20, T - 2) * Cylinder(6, 4) - Pos(38, 30, T - 1.5) * Box(8, 8, 3)'''
PLATE_D = [dim("L", 80, 65, 120), dim("T", 10, 8, 15, .5), dim("D", 8, 4, 12, .5, kind="diameter"), dim("R", 2, 1, 4, .5, kind="radius")]


def text_tests():
    for name, s in (("a file", 'part = Box(1, 1, 1)\nopen("x", "w")'), ("os", "import os\npart = 1"), ("from os", "from os import path\npart = 1"), ("a module inside build123d", "import build123d\npart = build123d.importers.os"), ("numpy files", "import numpy as np\npart = np.save('a', 1)"),
                    ("eval", "part = eval('1')"), ("a hidden attribute", "part = (1).__class__.__bases__"), ("getattr", "part = getattr(1, 'x')"), ("a STEP file", 'from build123d import *\npart = import_step("../inputs/part.step")'), ("an export", 'from build123d import export_stl\npart = 1'),
                    ("P set", "P = {}\npart = 1"), ("no part", "x = 1"), ("a syntax error", "part = ("), ("nothing", " "), ("a long text", "part = 1\n" + "#" * 70000), ("a module under numpy", "import numpy.lib.npyio\npart = 1"), ("builtins", "part = __builtins__")):
        t = cadscript.trouble(s); ok(f"refused before it runs: {name}", t and "\n" not in t, t)
    ok("a usual script is taken", cadscript.trouble(PLATE) == cadscript.trouble(ARM) == cadscript.trouble("import math\nimport numpy as np\nfrom build123d import *\nwith BuildPart() as bp:\n    for _ in range(2): Box(1, 1, math.pi)\npart = bp.part") == "", cadscript.trouble(PLATE))
    def bad(D):
        try: cadscript.listed(D); return ""
        except dims.DimsError as ex: return str(ex)
    for name, D in (("none", []), ("a value outside its limits", [dim("L", 5, 6, 7)]), ("a name twice", [dim("L", 5, 1, 7)] * 2), ("a name that is no name", [dim("L; import os", 5, 1, 7)]), ("no step", [{"name": "L", "value": 1, "min": 0, "max": 2}]), ("text as a value", [dim("L", "5", 1, 7)]), ("too many", [dim(f"a{i}", 5, 1, 7) for i in range(30)])):
        t = bad(D); ok(f"dimensions refused: {name}", t and "\n" not in t, t)
    src = cadscript.source(cadscript.listed([dim("L", 5, 1, 7, label='"]\nimport os #')]), "part = 1"); ok("a label stays text", dims.declared(src)[0]["name"] == "L" and "\nimport os #" not in src, src)


def rows(pd): return {f["id"]: f for f in json.loads((pd / "cad" / "faces.json").read_text(encoding="utf-8"))}
def text(pd): return (pd / "cad" / "part.py").read_text(encoding="utf-8")
def vol(pd): return json.loads((pd / "cad" / "props.json").read_text(encoding="utf-8"))["volume_mm3"]
def face(F, kind, c): return min((f for f in F.values() if f["type"] == kind), key=lambda f: math.dist(f["centroid"], c))["id"]


def setup(F, tip, hole):
    return {"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 4},
            "regions": {"FIX": {"faces": [face(F, "Cylinder", hole)]}, "TIP": {"faces": [face(F, "Plane", tip)]}}, "bcs": [{"region": "FIX", "dofs": [1, 2, 3]}],
            "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -300]}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}}


async def session(f):
    import httpx2
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client
    async with Client(streamable_http_client(f"http://127.0.0.1:{MCP}/mcp", http_client=httpx2.AsyncClient(timeout=300))) as c:
        async def call(tool, **a): r = await c.call_tool(tool, a); return bool(getattr(r, "is_error", getattr(r, "isError", False))), "\n".join(x.text for x in r.content if x.type == "text")
        await f(call)


def rid(t): return int(t.split("(request ")[1].split(")")[0])


async def mcp_tests(call):
    n = len(list(PARTS.iterdir())); bad, t = await call("create_part", name="arm", script="import os\npart = 1", dimensions=ARM_D); ok("a script that is refused makes no part", bad and "Line 1" in t and len(list(PARTS.iterdir())) == n, t)
    bad, t = await call("create_part", name="arm", script=ARM, dimensions=ARM_D, reason="A plain arm"); pid = t.split("part_id: ")[1].split()[0]; pd = PARTS / pid
    ok("the first script waits, and the reply says what it is", not bad and "not run yet" in t and "read, change or delete their files" in t and "confirm=" in t and not (pd / "cad" / "part.py").exists(), t); r = rid(t)
    bad, t = await call("create_part", part_id=pid, script=ARM + "\n", dimensions=ARM_D, confirm=r); ok("a yes counts for the script it was given for", "not run yet" in t and not (pd / "cad" / "part.py").exists(), t); r = rid(t)
    bad, t = await call("create_part", part_id=pid, script=ARM + "\n", dimensions=ARM_D, confirm=r); want = 80 * 30 * 8 - math.pi * 25 * 8; ok("after the yes the part is made, and its faces are in the reply", not bad and "What inspect_part says" in t and "6 faces" not in t and "7 faces" in t and abs(vol(pd) / want - 1) < 1e-3, (t, want))
    bad, t = await call("get_dimensions", part_id=pid); D = {d["name"]: d for d in json.loads(t)}; F = rows(pd); tip, hole = face(F, "Plane", (80, 0, 0)), face(F, "Cylinder", (12, 0, 0))
    ok("the dimensions have drag handles on the faces they move", D["L"]["handle"]["faces"] == [tip] and D["L"]["handle"]["dir"] == [1, 0, 0] and D["L"]["handle"]["scale"] == 1 and D["D"]["handle"]["faces"] == [hole] and D["D"]["handle"]["scale"] == .5 and D["T"]["handle"]["scale"] == .5, D)
    v, src = vol(pd), (pd / "cad" / "part.py").read_bytes()
    for name, s, d, w in (("one that does not build", ARM.replace("part = b", "part = c"), ARM_D, "line 3"), ("a dimension that does nothing", ARM, ARM_D + [dim("X", 1, 0, 2)], "X changes nothing"), ("a dimension that fails at its limit", ARM + '\nif P["D"] > 15: raise ValueError("too wide")', ARM_D, "D = 16 (its max) does not build: line 4: too wide"), ("two bodies", ARM + "\npart = part + Pos(0, 0, 90) * Box(5, 5, 5)", ARM_D, "separate solids"), ("a builder", "from build123d import *\nwith BuildPart() as part: Box(P['L'], 5, 5)", ARM_D[:1], ".part")):
        bad, t = await call("create_part", part_id=pid, script=s, dimensions=d); ok(f"refused, and the part stays: {name}", bad and w in t and (pd / "cad" / "part.py").read_bytes() == src and vol(pd) == v, t)
    S = setup(F, (80, 0, 0), (12, 0, 0)); await asyncio.to_thread(events.change, pd, "user", setup=S)
    bad, t = await call("update_part", part_id=pid, params={"L": 100}); ok("update_part changes a dimension and previews", not bad and "vm = " in t, t)
    bad, t = await call("create_part", part_id=pid, script=ARM + " - Pos(50, 0, 0) * Cylinder(4, 20)", dimensions=ARM_D, reason="A lightening hole"); G = rows(pd)
    ok("a redesign runs without asking again and previews with the same loads", not bad and "vm = " in t and abs(G[tip]["centroid"][0] - 80) < 1e-3 and abs(G[hole]["radius"] - 5) < 1e-6 and json.loads((pd / "setup.json").read_text())["regions"] == S["regions"], (t, G.get(tip), G.get(hole)))
    bad, t = await call("create_part", part_id=pid, script='from build123d import *\npart = Pos(P["L"] / 2, 0, 0) * Box(P["L"], 30, 8)', dimensions=ARM_D[:1]); ok("a face with a support that is gone is named, never moved", bad and f"face {hole}" in t.lower().replace("faces", "face"), t)
    ok("and it can be undone", events.undo(pd)["what"].startswith("Undo") and "Cylinder" in (pd / "cad" / "part.py").read_text(encoding="utf-8"))
    events.pause(pd, True); bad, t = await call("create_part", part_id=pid, script=ARM, dimensions=ARM_D); ok("paused: no script runs", bad and "paused" in t, t)
    bad, t = await call("rebuild_part", part_id=pid, script=ARM, dimensions=ARM_D); ok("rebuild_part needs a STEP file", bad and "create_part" in t, t)


async def rebuild_tests(call):
    from build123d import export_step
    f = TMP / "plate.step"; ns = {"P": {d["name"]: d["value"] for d in PLATE_D}}; exec(PLATE, ns); export_step(ns["part"], str(f)); solid = ns["part"]
    bad, t = await call("import_step", path=str(f), name="plate"); pid = t.split("part_id: ")[1].split()[0]; pd = PARTS / pid; await call("inspect_part", part_id=pid); F, v = rows(pd), vol(pd); S = setup(F, (80, 20, 5), (20, 20, 5)); await asyncio.to_thread(events.change, pd, "user", setup=S)
    bad, t = await call("create_part", part_id=pid, script=PLATE, dimensions=PLATE_D); ok("create_part does not replace an uploaded part", bad and "rebuild_part" in t, t)
    wrong = PLATE.replace("Pos(38, 30,", "Pos(39, 30,").replace("Cylinder(3, T)", "Cylinder(3.2, T)"); bad, t = await call("rebuild_part", part_id=pid, script=wrong, dimensions=PLATE_D); r = rid(t); before = text(pd)
    bad, t = await call("rebuild_part", part_id=pid, script=wrong, dimensions=PLATE_D, confirm=r); floor, thin = face(F, "Plane", (38, 30, 7)), next(i for i, x in F.items() if x["type"] == "Cylinder" and abs(x["radius"] - 3) < 1e-6)
    ok("a rebuild that differs is refused and names the faces and sizes", bad and f"face {floor} " in t and "(39, 30, 7)" in t and f"face {thin} " in t and "radius 3.2" in t and text(pd) == before == contract.STEP_STUB, t)
    bad, t = await call("rebuild_part", part_id=pid, script=PLATE.replace("Box(L, 40, T)", "Box(L, 41, T)"), dimensions=PLATE_D); ok("and the volume and the bounding box", bad and "Volume" in t and "Bounding box: y max is 40.5 instead of 40 mm" in t, t)
    bad, t = await call("rebuild_part", part_id=pid, script=PLATE, dimensions=PLATE_D, reason="So that the thickness can change"); G = rows(pd)
    ok("the right one is taken", not bad and "matches the STEP file" in t and "vm = " in t and abs(vol(pd) / v - 1) < 1e-4 and len(G) == len(F), t)
    ok("loads and supports sit on the same faces", all(G[i]["type"] == F[i]["type"] and math.dist(G[i]["centroid"], F[i]["centroid"]) < 1e-3 for q in S["regions"].values() for i in q["faces"]) and json.loads((pd / "setup.json").read_text())["regions"] == S["regions"])
    bad, t = await call("update_part", part_id=pid, params={"T": 12, "D": 10}); G = rows(pd); ok("its dimensions work", not bad and "vm = " in t and abs(G[S["regions"]["FIX"]["faces"][0]]["radius"] - 5) < 1e-6, t)
    events.undo(pd); events.undo(pd); ok("Undo brings the STEP file back", text(pd) == contract.STEP_STUB)
    import copy; A = cadscript.facts(solid); ok("the same shape differs in nothing", cadscript.differs(solid, copy.copy(solid), list(F.values())) == [], A)


def page_tests():
    import http.client, server as con, studio  # noqa: F401
    srv = con.Server(("127.0.0.1", PORT), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    pd = PARTS / "leave"; [(pd / d).mkdir(parents=True) for d in ("cad", "inputs", ".mcp")]; con.wj(pd / "brief.json", {"part": "leave", "title": "leave", "objective": "analysis"})
    def post(path, body): c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60); c.request("POST", "/api/parts/leave" + path, json.dumps(body), {"Origin": f"http://127.0.0.1:{PORT}", "Content-Type": "application/json"}); r = c.getresponse(); return r.status, json.loads(r.read())
    s = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60); s.request("GET", "/api/parts/leave/events"); L = s.getresponse(); key = None
    while not key: key = (json.loads(l[5:]) if (l := L.readline()).startswith(b"data:") else {}).get("page")
    e = cadscript.leave(pd, ARM); ok("with the page open the script waits there", e["asked"] == "page" and e["script"] == ARM and "with your rights" in e["what"] and "click there counts" in cadscript.waiting(e, "x"), e)
    try: cadscript.leave(pd, ARM, confirm=e["id"]); t = ""
    except events.Refused as ex: t = str(ex)
    ok("a yes in the chat does not count then", "only the user's click" in t and not cadscript.allowed(pd), t); ok("the same script again is the same request", cadscript.leave(pd, ARM)["id"] == e["id"])
    c, b = post(f"/changes/{e['id']}/decline", {"page": key}); ok("declined: not allowed", c == 200 and not cadscript.allowed(pd), b)
    e = cadscript.leave(pd, ARM); c, b = post(f"/changes/{e['id']}/approve", {"page": "x"}); ok("another program's click does not count", c == 403 and not cadscript.allowed(pd), b)
    c, b = post(f"/changes/{e['id']}/approve", {"page": key}); ok("the click allows this part's scripts and solves nothing", c == 200 and cadscript.allowed(pd) and cadscript.leave(pd, ARM + "\n") is None and "leave" not in str(con.STEP_JOBS), b)
    ok("and the AI hears of it", "approved change" in events.news(pd)); s.close()


if __name__ == "__main__":
    only = sys.argv[1:] or ["text", "page", "mcp", "rebuild"]; m = None
    try:
        if "text" in only: text_tests()
        if "page" in only: page_tests()
        if {"mcp", "rebuild"} & set(only):
            m = subprocess.Popen([sys.executable, str(HERE / "mcp_server.py")], cwd=HERE, stdout=open(TMP / "mcp.log", "w"), stderr=subprocess.STDOUT); t = time.time() + 90
            while socket.socket().connect_ex(("127.0.0.1", MCP)) and time.time() < t: time.sleep(.1)
            if "mcp" in only: asyncio.run(session(mcp_tests))
            if "rebuild" in only: asyncio.run(session(rebuild_tests))
    finally:
        if m: oskit.kill_tree(m.pid)
    print(f"\n{'FAILED' if FAIL else 'ok'}: {len(FAIL)} failure(s)", flush=True); os._exit(bool(FAIL))
