"""Direct edits of an uploaded STEP part (stepedit.py). Run from the repository folder: pixi run python tests/test_stepedit.py
Part 1: the geometry against exact volumes, and what is refused. Part 2: the page's route, Undo, a new upload and the MCP tools on a real part with loads, solved for real.
A part's name as argument (geometry, page, mcp) runs that part alone, so they can run side by side."""
import asyncio, http.client, json, math, os, shutil, socket, subprocess, sys, tempfile, threading, time
from pathlib import Path
from testkit import FAIL, free_port, ok

HERE = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="stepedit-test-")); PARTS = TMP / "parts"; PARTS.mkdir()


PORT, MCP = free_port(), free_port()
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), PORT=str(PORT), MCP_PORT=str(MCP), ENGINE_LOCK=str(TMP / "engine.lock"), RATCHET_NO_UPDATE_CHECK="1"); os.environ.pop("ENGINE_LOCK_HELD", None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit
import contract, dims, events, export, live, stepedit
import server as con



def until(f, s=60):
    t = time.time() + s
    while time.time() < t:
        if v := f(): return v
        time.sleep(0.05)
    return f()


def req(method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120); raw = isinstance(body, bytes)
    c.request(method, path, body if raw or body is None else json.dumps(body).encode(), {"Origin": f"http://127.0.0.1:{PORT}", "Content-Type": "application/octet-stream" if raw else "application/json"})
    r = c.getresponse(); b = r.read(); c.close(); return r.status, json.loads(b)


# ---------------------------------------------------------------- the test part: a plate with a rounded edge, a through hole, a counterbore and a pocket
FILE = TMP / "plate.step"
def make_plate():
    from build123d import Box, Cylinder, Pos, export_step, fillet
    b = Pos(40, 20, 5) * Box(80, 40, 10); b = fillet(b.edges().filter_by(lambda e: abs(e.center().Z - 10) < 1e-6 and abs(e.center().Y) < 1e-6), 2)
    p = b - Pos(20, 20, 5) * Cylinder(4, 10) - Pos(55, 20, 5) * Cylinder(3, 10) - Pos(55, 20, 8) * Cylinder(6, 4) - Pos(38, 30, 8.5) * Box(8, 8, 3)
    export_step(p, str(FILE))


def geometry_tests():
    M, _ = stepedit.upload(str(FILE)); v0 = stepedit.volume(M.solids[0]); at = lambda k, c, tol=1e-6: next(i for i, f in M.at.items() if stepedit.kind(f) == k and math.dist(stepedit.area_centre(f)[1], c) < tol)
    wall = {4: at("Cylinder", (20, 20, 5)), 3: at("Cylinder", (55, 20, 3)), 6: at("Cylinder", (55, 20, 8))}
    end, floor = at("Plane", (80, 20 + 0, 5), 0.2), at("Plane", (38, 30, 7)); A = 40 * 10 - (4 - math.pi) * 2 * 2 / 4
    def dv(op, k, v): N = M.copy(); stepedit.OPS[op](N, k, v); return stepedit.volume(N.solids[0]) - v0, N
    def close(name, got, want): ok(name, abs(got / want - 1) < 1e-9, (got, want))
    close("push: the end face of a plate with a rounded edge", dv("push", end, 7.5)[0], 7.5 * A); close("pull: the same face", dv("push", end, -5)[0], -5 * A); close("pull: a pocket's floor", dv("push", floor, -2)[0], -2 * 64)
    close("hole: wider", dv("hole", wall[4], 11)[0], -math.pi * (5.5 ** 2 - 16) * 10); close("hole: smaller", dv("hole", wall[4], 5)[0], math.pi * (16 - 2.5 ** 2) * 10)
    close("counterbore: the wide part only", dv("hole", wall[6], 13)[0], -math.pi * (6.5 ** 2 - 36) * 4)
    d, N = dv("hole", wall[4], 11); ok("every face keeps its number", list(N.at) == list(M.at) and [stepedit.kind(f) for f in stepedit.faces_of(N.solids[0])] == [stepedit.kind(f) for f in stepedit.faces_of(M.solids[0])])
    def refused(op, k, v):
        try: dv(op, k, v); return ""
        except export.Bad as ex: return str(ex)
    for name, a in (("a hole wider than its counterbore", ("hole", wall[3], 12.5)), ("a hole into the part's edge", ("hole", wall[4], 39)), ("a floor through the bottom", ("push", floor, -7.5)), ("a floor above the top", ("push", floor, 3.5)), ("an end past a hole", ("push", end, -20))):
        t = refused(*a); ok(f"refused: {name}", t and "\n" not in t, t)

    # roundings: an inner corner and an outer edge of an angle, the ring round a boss
    from build123d import Axis, Box, Cylinder, Pos, export_step, fillet
    def part(name, p): export_step(p, str(TMP / name)); return stepedit.upload(str(TMP / name))[0]
    L = Pos(30, 20, 5) * Box(60, 40, 10) + Pos(5, 20, 30) * Box(10, 40, 60); E = lambda x, z: [e for e in L.edges().filter_by(Axis.Y) if math.dist((e.center().X, e.center().Z), (x, z)) < 1e-6]
    L = fillet(E(10, 10), 3); L = fillet(E(60, 10), 2); K = part("angle.step", L); q = (1 - math.pi / 4) * 40
    def size(M_, near, R): N = M_.copy(); k = min(N.at, key=lambda i: math.dist(stepedit.area_centre(N.at[i])[1], near)); stepedit.round_(N, k, R); return stepedit.volume(N.solids[0]) - stepedit.volume(M_.solids[0]), N, k
    for name, near, r, R, s in (("an inner corner larger", (11, 20, 11), 3, 5, 1), ("an inner corner smaller", (11, 20, 11), 3, 1, 1), ("an outer edge larger", (59.4, 20, 9.4), 2, 4, -1), ("an outer edge smaller", (59.4, 20, 9.4), 2, 0.5, -1)):
        d, N, k = size(K, near, R); close(f"rounding: {name}", d, s * q * (R * R - r * r)); ok(f"{name}: every face keeps its number", list(N.at) == list(K.at) and abs(stepedit.radius_of(N.at[k]) - R) < 1e-9 and [stepedit.kind(f) for f in N.at.values()] == [stepedit.kind(f) for f in K.at.values()])
    B = Pos(0, 0, 5) * Box(60, 60, 10) + Pos(0, 0, 20) * Cylinder(10, 20); B = fillet([e for e in B.edges() if str(e.geom_type).endswith("CIRCLE") and abs(e.center().Z - 10) < 1e-6], 2); B = part("boss.step", B)
    ring = next(i for i, f in B.at.items() if stepedit.kind(f) == "Torus"); N = B.copy(); stepedit.round_(N, ring, 4); add = lambda r: 2 * math.pi * r * r * ((10 + r / 2) - math.pi / 4 * (10 + r - 4 * r / (3 * math.pi))); close("rounding: the ring round a boss", stepedit.volume(N.solids[0]) - stepedit.volume(B.solids[0]), add(4) - add(2))
    def no(M_, near, R):
        try: size(M_, near, R); return ""
        except export.Bad as ex: return str(ex)
    t = no(K, (11, 20, 11), 80); ok("refused: a rounding larger than its faces", t and "\n" not in t, t); t = no(K, (30, 20, 0), 4); ok("refused: a flat face has no radius", "not a rounded edge" in t, t)
    C = Pos(0, 0, 5) * Box(40, 40, 10); C = part("all-round.step", fillet(C.edges(), 2)); t = no(C, (0, 19.4, 9.4), 3); ok("refused: a rounding that runs on into others", t and "\n" not in t, t)


# ---------------------------------------------------------------- the part in the app
def rows(pd): return {f["id"]: f for f in json.loads((pd / "cad" / "faces.json").read_text(encoding="utf-8"))}
def vol(pd): return json.loads((pd / "cad" / "props.json").read_text(encoding="utf-8"))["volume_mm3"]
def face(F, kind, c): return min((f for f in F.values() if f["type"] == kind), key=lambda f: math.dist(f["centroid"], c))["id"]


def upload(name):
    pd = PARTS / name; [(pd / d).mkdir(parents=True) for d in ("cad", "inputs", ".mcp")]; con.wj(pd / "brief.json", {"part": name, "title": name, "objective": "analysis"})
    s, b = req("POST", f"/api/parts/{name}/step", FILE.read_bytes()); built(pd); return pd


def built(pd): t = con.STEP_JOBS.get(pd.name); t and t.join(); return (con.step_state(pd) or {}).get("state")


def setup(F):
    return {"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 4},
            "regions": {"FIX": {"faces": [face(F, "Cylinder", (20, 20, 5))]}, "TIP": {"faces": [face(F, "Plane", (80, 20, 5))]}}, "bcs": [{"region": "FIX", "dofs": [1, 2, 3]}],
            "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -300]}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}}


def page_tests():
    pd = upload("plate"); U = "/api/parts/plate"; F = rows(pd); v0 = vol(pd); end, h = face(F, "Plane", (80, 20, 5)), face(F, "Cylinder", (20, 20, 5)); A = F[end]["area_mm2"]
    ok("an uploaded part has no dimensions", req("GET", U + "/dims")[1]["dims"] == [])
    s, b = req("POST", U + "/edit", {"face": end, "by": 6}); built(pd); ok("the page pushes a face", s == 200 and b["event"]["what"] == f"Face {end} moved by 6 mm" and b["event"]["who"] == "user", b)
    ok("the part grew by area x distance", abs((vol(pd) - v0) / (6 * A) - 1) < 1e-3, vol(pd) - v0)
    D = req("GET", U + "/dims")[1]["dims"]; ok("the edit is a dimension with limits and a handle", len(D) == 1 and D[0]["value"] == 6 and D[0]["default"] == 0 and D[0]["min"] < 0 < 6 < D[0]["max"] and D[0]["handle"]["faces"] == [end], D)
    s, b = req("POST", U + "/edit", {"face": h, "diameter": 9}); built(pd); ok("the page widens a hole", s == 200 and [d["value"] for d in req("GET", U + "/dims")[1]["dims"]] == [6, 9], b)
    G = rows(pd); ok("every face has its number still", set(G) == set(F) and all(G[i]["type"] == F[i]["type"] for i in F) and abs(G[h]["radius"] - 4.5) < 1e-6 and abs(G[end]["centroid"][0] - 86) < 1e-3, G.get(h))
    e = face(F, "Cylinder", (40, 0.6, 9.4)); s, b = req("POST", U + "/edit", {"face": e, "radius": 3}); built(pd); D3 = req("GET", U + "/dims")[1]["dims"][-1]; ok("the page rounds an edge anew", s == 200 and (D3["value"], D3["default"], D3["kind"], D3["label"]) == (3, 2, "radius", "Rounding 1, radius") and D3["min"] < 2 and D3["max"] > 3 and abs(rows(pd)[e]["radius"] - 3) < 1e-6, (b, D3))
    s, b = req("POST", U + "/undo", {}); built(pd)
    n, v = events.last_id(pd), vol(pd); s, b = req("POST", U + "/edit", {"face": h, "diameter": 45}); ok("an edit that breaks the part is refused with one sentence and what works", s == 422 and b["error"].startswith(f"The hole at face {h} cannot") and "mm works." in b["error"] and " to " not in b["error"], b)
    ok("and nothing changed", events.last_id(pd) == n and vol(pd) == v)
    for q in ({"face": h, "by": 2}, {"face": 999, "by": 2}, {"face": end}, {"face": end, "by": "2"}, {"face": True, "by": 2}, {"face": end, "by": 0}): s, b = req("POST", U + "/edit", q); ok(f"refused: {q}", s == 422 and b["error"], b)
    (pd / "cad" / "params.json").write_text('{"FA'); s, b = req("POST", U + "/edit", {"face": end, "by": 1}); ok("no edit on damaged dimensions: it would drop the other edits' values", s == 422 and "damaged" in b["error"], b)
    s, b = req("POST", U + "/restore", {}); built(pd); ok("the last good values come back", s == 200 and [d["value"] for d in dims.read(pd)] == [6, 9], b)
    s, b = req("POST", U + "/dims", {"params": {D[0]["name"]: -4}}); built(pd); ok("the dimension moves like any other", s == 200 and abs(rows(pd)[end]["centroid"][0] - 76) < 1e-3, b)
    for i in range(3): s, b = req("POST", U + "/undo", {}); built(pd)
    ok("Undo to the upload", (pd / "cad" / "part.py").read_text() == contract.STEP_STUB and not dims.params(pd) and abs(vol(pd) - v0) < 1e-6 * v0, (b, vol(pd), v0))
    con.step_run = lambda part, a: con.subprocess.run(a, cwd=con.APP_DIR, capture_output=True, text=True, timeout=300)  # the builds go through the run that is changed here (stopping one: test_wait_stop.py)
    run = con.subprocess.run  # Undo while the new shape is being built, after the engine read the script
    def late(*a, **k): r = run(*a, **k); con.subprocess.run = run; req("POST", U + "/undo", {}); return r
    con.subprocess.run = late; req("POST", U + "/edit", {"face": end, "by": 7}); s = built(pd); ok("Undo during a build reaches the shape", s == "done" and not dims.params(pd) and con.subprocess.run is run and abs(vol(pd) - v0) < 1e-6 * v0, (s, vol(pd), v0))
    req("POST", U + "/edit", {"face": end, "by": 3}); built(pd); s, b = req("POST", U + "/step", FILE.read_bytes()); built(pd); ok("a new upload replaces an edited part", s == 200 and not stepedit.edits(pd) and abs(vol(pd) - v0) < 1e-6 * v0, b)
    req("POST", U + "/undo", {}); built(pd); ok("Undo brings the edit back", stepedit.edits(pd) == [f"Face {end} moved by 3 mm"] and abs(vol(pd) - v0 - 3 * A) < 1, (stepedit.edits(pd), vol(pd) - v0))
    regs = lambda: json.loads((pd / "setup.json").read_text(encoding="utf-8"))["regions"]; S = setup(rows(pd)); S["regions"] = {"FIX": {"cylinder": {"center": [20, 20, 0], "axis": "z", "radius": 4}}, "TIP": {"and": [{"plane": {"axis": "x", "at": 83}}, {"box": {"z": [-1, 20]}}]}, "TOP": {"plane": {"axis": "z", "at": 10}}}; events.change(pd, "user", setup=S)
    req("POST", U + "/edit", {"face": end, "by": 2}); moved = lambda x: until(lambda: abs(rows(pd)[end]["centroid"][0] - x) < 1e-3, 60); ok("a load placed by a plane goes with the face that moves; other regions stay", regs() == {**S["regions"], "TIP": {"and": [{"faces": [end]}, {"box": {"z": [-1, 20]}}]}} and moved(85), (regs(), rows(pd)[end]["centroid"], dims.params(pd)))
    req("POST", U + "/edit", {"face": h, "diameter": 9}); built(pd); ok("a support placed by a cylinder goes with the hole", regs()["FIX"] == {"faces": [h]}, regs())
    old, now = json.loads(json.dumps(S)), regs(); old["regions"]["TOP"]["plane"]["at"] = 0; s, b = req("POST", U + "/setup", {"setup": old})
    ok("a setup from before the edits, sent again, keeps the faces; what is new in it counts", s == 200 and regs() == {**now, "TOP": old["regions"]["TOP"]}, (s, b, regs())); req("POST", U + "/undo", {})
    for i in range(2): req("POST", U + "/undo", {}); built(pd)
    ok("a plane that Undo brought back is no old one", events.renewed(pd, S) == (S, []), events.renewed(pd, S))
    ok("Undo brings the plane and the cylinder back", regs() == S["regions"], regs())


async def mcp_tests():
    import httpx2
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client
    async def call(c, tool, **a):
        r = await c.call_tool(tool, a); return bool(getattr(r, "is_error", getattr(r, "isError", False))), "\n".join(x.text for x in r.content if x.type == "text")
    async with Client(streamable_http_client(f"http://127.0.0.1:{MCP}/mcp", http_client=httpx2.AsyncClient(timeout=300))) as c:
        bad, t = await call(c, "import_step", path=str(FILE), name="arm"); pid = t.split("part_id: ")[1].split()[0]; pd = PARTS / pid; (pd / ".mcp" / "inspected").unlink()  # as after an upload; import_step reads the faces itself
        bad, t = await call(c, "edit_step", part_id=pid, face=1, by=2); ok("edit_step before inspect_part says what to do first", bad and "inspect_part" in t, t)
        await call(c, "inspect_part", part_id=pid); F = rows(pd); S = setup(F); end, h, v0 = S["regions"]["TIP"]["faces"][0], S["regions"]["FIX"]["faces"][0], vol(pd)
        bad, t = await call(c, "edit_step", part_id=pid, face=end, by=10, reason="A longer arm"); ok("edit_step without a setup", not bad and f"Face {end} moved by 10 mm" in t and "limits" in t and "Outer size now 90 x " in t and abs(vol(pd) - v0 - 10 * F[end]["area_mm2"]) < 2, t)
        con.wj(pd / "setup.json", S); await asyncio.to_thread(events.change, pd, "user", setup=S)
        bad, t = await call(c, "edit_step", part_id=pid, face=h, diameter=10); ok("edit_step with a setup answers with the preview", not bad and "vm = " in t and "A preview" in t, t); ok("and names the outer size", "Outer size now 90 x " in t, t)
        bad, t = await call(c, "edit_step", part_id=pid, face=end, by=2); ok("the size after a preview is the new one", not bad and "Outer size now 92 x " in t, t); bad, t = await call(c, "edit_step", part_id=pid, face=end, by=-2); vm = [l for l in t.splitlines() if l.startswith("vm = ")]
        M = stepedit.run(stepedit.upload(str(pd / "inputs" / "part.step"))[0].copy(), stepedit.parsed((pd / "cad" / "part.py").read_text(encoding="utf-8"))[1], dims.params(pd)); G = rows(pd)
        ok("loads and supports sit on the same faces", abs(G[end]["centroid"][0] - 90) < 1e-3 and abs(G[h]["radius"] - 5) < 1e-6 and json.loads((pd / "setup.json").read_text())["regions"] == S["regions"] and stepedit.find(M, G[h]) is not None, (G[end], G[h]))
        bad, t = await call(c, "get_dimensions", part_id=pid); D = json.loads(t) if not bad else []; ok("get_dimensions lists both edits", [d["value"] for d in D] == [10, 10], t)
        bad, t = await call(c, "update_part", part_id=pid, params={D[0]["name"]: 0}); ok("update_part changes an edit", not bad and [l for l in t.splitlines() if l.startswith("vm = ")] != vm, t)
        bad, t = await call(c, "edit_step", part_id=pid, face=end, by=-60); ok("edit_step: refused with the reason", bad and "cannot move" in t, t)
        bad, t = await call(c, "update_part", part_id=pid, step_path=str(FILE)); ok("a new STEP file says which edits it dropped", not bad and "replaced the old one with its direct edits" in t and not stepedit.edits(pd), t)


if __name__ == "__main__":
    make_plate(); srv = con.Server(("127.0.0.1", PORT), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    log = open(TMP / "mcp.log", "w"); m = subprocess.Popen([sys.executable, str(HERE / "mcp_server.py")], cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    try:
        only = sys.argv[1:] or ["geometry", "page", "mcp"]
        if "geometry" in only: geometry_tests()
        if "page" in only: page_tests()
        if "mcp" in only: until(lambda: socket.socket().connect_ex(("127.0.0.1", MCP)) == 0, 90); asyncio.run(mcp_tests())
    finally:
        live.stop(); oskit.kill_tree(m.pid)
    print(f"\n{'FAILED' if FAIL else 'ok'}: {len(FAIL)} failure(s)"); sys.exit(bool(FAIL))
