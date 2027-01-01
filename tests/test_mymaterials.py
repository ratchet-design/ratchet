"""The user's own materials (mymaterials.py): saved, used, changed and deleted from the page's routes and the AI tools, in a setup, a real solve, the report, the
table and a part's zip. A part keeps the numbers it was solved with. Run: pixi run --frozen python tests/test_mymaterials.py [store|routes|tools|solve]"""
import json, os, sys, tempfile, threading, urllib.error, urllib.request
from pathlib import Path
import testkit
tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True); os.environ.update(RATCHET_HOME=tmp.name, PARTS_DIR=os.path.join(tmp.name, "parts"), DATA_HOME=tmp.name); os.makedirs(os.environ["PARTS_DIR"])
sys.path.insert(0, str(testkit.APP / "console"))
import contract, materials, mymaterials as mine  # noqa: E402
fails = 0


def check(name, ok, got=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f"  {str(got)[:700]}" if got != "" and not ok else "")); fails += not ok


def refused(name, words, f, *a, **k):
    try: r = f(*a, **k); check(name, False, r)
    except (mine.Refused, *EXTRA) as ex: check(name, words in str(ex), ex)


EXTRA = ()
ALU = {"E_MPa": 70500, "nu": 0.33, "yield_MPa": 240, "Sut_MPa": 290, "density_t_mm3": 2.7e-9}
SRC = "Acme data sheet 14, May 2026"


def fresh(): mine.path().unlink(missing_ok=True)


def store():
    fresh(); x = mine.save("Acme  6082", ALU, SRC); day = x["source_date"]
    check("saved with source, date and sender", (x["name"], x["own"], x["source"], len(day), x["saved_by"]) == ("Acme 6082", True, SRC, 10, "page"), x)
    m = materials.fill({"name": "acme-6082"}); check("a setup gets its numbers", {k: m[k] for k in ALU} == ALU and m["own"] is True and m["source"] == SRC, m)
    check("resolve, echo and table know it", materials.resolve("ACME 6082") == "Acme 6082" and "your own material" in materials.echo("acme-6082") and f"your value, {day} | {SRC}" in materials.table().splitlines()[-1], materials.table()[-300:])
    n = materials.fill({"name": "Acme 6082", "yield_MPa": 200}); check("a number in the setup wins, and the source says so", n["yield_MPa"] == 200 and "(this setup differs in yield_MPa)" in n["source"], n)
    check("filling twice changes nothing", materials.fill(n) == n and materials.fill(m) == m, materials.fill(n))
    y = mine.save("ACME 6082", {"yield_MPa": 250, "Sut_MPa": None}, "test report 7", change=True); check("changed: the fields sent change, null removes", y["name"] == "Acme 6082" and y["yield_MPa"] == 250 and y["E_MPa"] == 70500 and "Sut_MPa" not in y, y)
    check("a part keeps the numbers it took", materials.fill(m) == m, materials.fill(m)); check("a new use gets the new ones", materials.fill("Acme 6082")["yield_MPa"] == 250)
    e = []; contract._check_material(e, m, "material", "static"); check("the setup check takes the filled material", not e, e)
    iron = mine.save("my iron", {"E_MPa": 110000, "nu": 0.25, "brittle": True, "Sut_MPa": 250, "Suc_MPa": 800}, "foundry"); check("a brittle one", iron["brittle"] is True and "BRITTLE" in materials.table().splitlines()[-1])
    refused("a library name is refused", "library material", mine.save, "steel", ALU, SRC); refused("no source", "where the numbers come from", mine.save, "a", ALU, " "); refused("twice the same name", "already have", mine.save, "acme 6082", ALU, SRC)
    refused("an unknown field", "unknown field", mine.save, "a", {**ALU, "youngs": 3}, SRC); refused("no yield", "yield_MPa must be", mine.save, "a", {"E_MPa": 1e4, "nu": 0.3}, SRC); refused("density in kg/m3", "t/mm3", mine.save, "a", {**ALU, "density_t_mm3": 2700}, SRC)
    refused("changing what is not there", "to change", mine.save, "nope", ALU, SRC, change=True); refused("stiffness as text", "E_MPa", mine.save, "a", {**ALU, "E_MPa": "70000"}, SRC)
    check("deleted", mine.delete("acme 6082")["name"] == "Acme 6082" and materials.resolve("Acme 6082") is None and materials.fill(m) == m); refused("deleting twice", "no material named", mine.delete, "acme 6082")
    try: materials.fill("Acme 6082"); check("its name is unknown now", False)
    except ValueError as ex: check("its name is unknown now, and the message lists the own ones", "my iron" in str(ex), ex)
    mine.path().write_text("{broken", encoding="utf-8"); check("a broken file stops nothing", mine.load() == {} and "6061-T6" in materials.table()); refused("and is not written over", "cannot be read", mine.save, "b", ALU, SRC); check("the broken file is still there", mine.path().read_text() == "{broken"); fresh()
    ts = [threading.Thread(target=mine.save, args=(f"mat {i}", ALU, SRC)) for i in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]; check("eight at once: all kept", len(mine.load()) == 8, list(mine.load()))


def routes():
    import server as con
    fresh(); con.log = lambda *a: None; srv = con.ThreadingHTTPServer(("127.0.0.1", 0), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start(); base = f"http://127.0.0.1:{srv.server_address[1]}"
    def call(path, body=None, origin=True):
        q = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json", "Origin": base if origin else "https://example.com"})
        try:
            with urllib.request.urlopen(q, timeout=60) as r: return r.status, json.loads(r.read())
        except urllib.error.HTTPError as ex: return ex.code, json.loads(ex.read())
    c, r = call("/api/materials", {"name": "Acme 6082", "material": ALU, "source": SRC}); check("page: saved", c == 200 and r["material"]["saved_by"] == "page" and r["materials"][-1]["key"] == "Acme 6082", (c, r))
    c, r = call("/api/materials"); check("page: in the list with source and date", r[-1]["own"] is True and r[-1]["source"] == SRC and r[-1]["yield_MPa"] == 240 and not r[0].get("own"), r[-1])
    c, r = call("/api/materials", {"name": "A36", "material": ALU, "source": SRC}); check("page: a library name is refused in words", c == 422 and "library material" in r["error"], (c, r))
    check("page: another site cannot save", call("/api/materials", {"name": "x", "material": ALU, "source": SRC}, origin=False)[0] == 403)
    c, r = call("/api/materials", {"name": "Acme 6082", "material": {"yield_MPa": 260}, "source": SRC, "change": True}); check("page: changed", c == 200 and r["material"]["yield_MPa"] == 260, (c, r))
    pd = con.PARTS / "arm"; (pd / "inputs").mkdir(parents=True); (pd / "brief.json").write_text(json.dumps({"part": "arm", "title": "Arm", "objective": "hold", "format": 2})); (pd / "inputs" / "part.step").write_bytes((testkit.APP / "console" / "static" / "sample-block.step").read_bytes())
    m = materials.fill("Acme 6082"); (pd / "setup.json").write_text(json.dumps({"material": m})); z = con.deliverable(pd)
    c, r = call("/api/materials/delete", {"name": "Acme 6082"}); check("page: deleted", c == 200 and not any(x.get("own") for x in r["materials"]), (c, r)); check("page: deleting twice", call("/api/materials/delete", {"name": "Acme 6082"})[0] == 422)
    q = urllib.request.Request(base + "/api/import", data=z, method="POST", headers={"Origin": base})
    with urllib.request.urlopen(q, timeout=60) as resp: new = json.loads(resp.read())["part"]
    got = json.loads((con.PARTS / new / "setup.json").read_text())["material"]; check("the material travels in the part's zip", got == m and materials.fill(got) == m, got); srv.shutdown()


def tools():
    global EXTRA
    import mcp_server as ms
    EXTRA = (ms.ToolError,); fresh(); save, dele = ms.save_material, ms.delete_material
    refused("chat: a confirmed save with no draft shown first", "first without confirmed", save, "Acme 6082", ALU, SRC, confirmed=True); check("chat: ... saves nothing", not mine.load())
    save("Acme 6082", ALU, SRC); refused("chat: a confirmed save of other numbers than shown", "first without confirmed", save, "Acme 6082", {**ALU, "E_MPa": 1}, SRC, confirmed=True)
    t = save("Acme 6082", ALU, SRC); check("chat: the first call saves nothing and shows the numbers", "NOT saved yet" in t and SRC in t and "70500" in t and not mine.load(), t)
    t = save("Acme 6082", ALU, SRC, confirmed=True); check("chat: saved after the yes", mine.load()["Acme 6082"]["saved_by"] == "chat" and "your value" in t, t); check("chat: list_materials shows it", "Acme 6082" in ms.list_materials())
    refused("chat: a library name", "library material", save, "6061-T6", ALU, SRC)
    t = dele("acme 6082"); check("chat: delete asks first", "NOT deleted yet" in t and mine.load(), t); t = dele("acme 6082", confirmed=True); check("chat: deleted", "Deleted" in t and not mine.load(), t)


def solve():
    fresh(); mine.save("Acme 6082", ALU, SRC); pd = Path(os.environ["PARTS_DIR"]) / "bar"; (pd / "cad").mkdir(parents=True); pl = lambda a, v: {"plane": {"axis": a, "at": v}}
    (pd / "cad" / "part.py").write_text("from build123d import Align, Box\npart = Box(10, 10, 60, align=(Align.CENTER, Align.CENTER, Align.MIN))\n")
    su = {"analysis": "static", "material": {"name": "acme 6082"}, "mesh": {"size_mm": 5}, "regions": {"BOT": pl("z", 0), "TOP": pl("z", 60), "MID": {"box": {"x": [-6, 6], "y": [-6, 6], "z": [25, 35]}}}, "bcs": [{"region": "BOT", "dofs": [1, 2, 3]}],
          "loads": [{"type": "force", "region": "TOP", "vector": [0, 0, 12000]}], "probes": {"vm": {"region": "MID", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": 1.5}}
    (pd / "setup.json").write_text(json.dumps(su)); r = testkit.run("engine.py", str(pd)); d = json.loads((pd / "results.json").read_text()) if (pd / "results.json").exists() else {}
    check("solved with its yield: 240 / 120", abs((d.get("sf") or {}).get("value", 0) / 2 - 1) < 0.02, (d.get("sf"), (r.stdout + r.stderr)[-1200:])); rep = (pd / "report.md").read_text(encoding="utf-8") if (pd / "report.md").exists() else ""
    check("the report says whose numbers they are", f"Own material: your value, {mine.load()['Acme 6082']['source_date']} | {SRC}." in rep, [x for x in rep.splitlines() if "aterial" in x])


for n in sys.argv[1:] or ("store", "routes", "tools", "solve"): globals()[n]()
print("FAILS:", fails) if fails else print("ALL PASS"); sys.exit(bool(fails))
