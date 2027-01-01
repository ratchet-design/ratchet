"""Sets of frames, curves, older steps and how a result updates (views.py), through the console's routes. Run from the app folder: pixi run python tests/test_views.py [made] [real]
made: results written by hand for every analysis, no solver. real: the engine solves heat, vibration modes, buckling, fatigue, contact and load steps on a small bar, in full and live."""
import http.client, json, os, shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path
from testkit import free_port
import numpy as np

HERE = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="views-test-")); PARTS = TMP / "parts"; PARTS.mkdir()
PORT = free_port()
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), PORT=str(PORT), MCP_PORT=str(free_port()), ENGINE_LOCK=str(TMP / "engine.lock"), RATCHET_NO_UPDATE_CHECK="1", RATCHET_EXTERNAL_SOLVER="off"); os.environ.pop("ENGINE_LOCK_HELD", None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import events, live, surface, views
import server as con

FAIL = []
def ok(name, cond, got=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f": {str(got)[:1800]}"), flush=True)
    if not cond: FAIL.append(name)
def get(path, raw=False):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60); c.request("GET", path); r = c.getresponse(); b = r.read(); c.close(); return r.status, b if raw else json.loads(b)
def post(path, d):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60); c.request("POST", path, json.dumps(d), {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{PORT}"}); r = c.getresponse(); b = r.read(); c.close(); return r.status, json.loads(b)
def put(f, d): f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(d), encoding="utf-8")
def near(a, b, tol): return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=tol, equal_nan=True)


STEEL = {"name": "test steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "Sut_MPa": 500, "density_t_mm3": 7.85e-9, "conductivity_W_mK": 50, "specific_heat_J_kgK": 480, "expansion_per_K": 1.2e-5}
BLOCK = '''import json
DIMS = [{"name": "H", "label": "Height", "value": 10, "min": 5, "max": 30, "step": 0.5}]
P = {**{d["name"]: d["value"] for d in DIMS}, **json.load(open("params.json"))}
from build123d import Box
part = Box(100, 20, P["H"])
'''
END = {"A": {"plane": {"axis": "x", "at": -50}}, "B": {"plane": {"axis": "x", "at": 50}}}
def part(n, S):
    pd = PARTS / n; (pd / "cad").mkdir(parents=True); (pd / "inputs").mkdir(); (pd / ".mcp").mkdir(); (pd / "cad" / "part.py").write_text(BLOCK, encoding="utf-8"); (pd / "cad" / "params.json").write_text("{}")
    put(pd / "setup.json", {"material": STEEL, "mesh": {"size_mm": 5, "auto_passes": 0}, "regions": END, "bcs": [{"region": "A", "dofs": [1, 2, 3]}], "loads": [], "probes": {}, **S}); put(pd / "brief.json", {"part": n, "title": n, "objective": "analysis"}); return pd


# ---------------------------------------------------------------- results written by hand
V, T = [[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10], [20, 0, 0], [30, 0, 0], [20, 10, 0]], [[0, 1, 2], [0, 1, 3], [4, 5, 6]]
def drawing(pd, labels, fields, shown=0, **more):
    """viz/fine.json and one file for every other frame, as viz.main writes them. fields: per frame {name: a value per vertex}."""
    ids = ["fine" if k == shown else f"fine--{k}" for k in range(len(labels))]; base = {"triangles": sum(T, []), "face_ids": [1, 2, 7], "tri_body": [0, 0, 1], "bodies": ["PART", "LID"], "excluded": [1], "vertices": sum(V, [])}
    for i, l, F in zip(ids, labels, fields):
        put(pd / "viz" / f"{i}.json", {**base, "tag": i, "step": l, "fields": F, "ranges": {k: [min(x for x in v if x is not None), max(x for x in v if x is not None)] for k, v in F.items()}, **({"steps": [{"id": a, "label": b} for a, b in zip(ids, labels)]} if i == "fine" and len(labels) > 1 else {}), **more})
def disp(k): u = np.outer(np.arange(7.0), [0.1, 0, -0.2]) * k; return {"ux": u[:, 0].tolist(), "uy": u[:, 1].tolist(), "uz": u[:, 2].tolist(), "umag": np.linalg.norm(u, axis=1).tolist()}


def made():
    pd = part("steps", {"steps": [{"name": "press", "loads": []}, {"name": "pull", "loads": []}, {"name": "third", "loads": []}]}); U = "/api/parts/steps"
    ok("no result yet: said so", get(U + "/frames")[1]["sets"] == [] and get(U + "/frames/fine")[0] == 404 and get(U + "/series")[0] == 404 and get(U + "/frames/fine?event=3")[0] == 404)
    F = [{"mises": [k * 10.0 + i * 1.37 for i in range(7)], **disp(k), "mises_worst": [7.5] * 7, "worst_case": [0, 1, 2, 1, 0, 2, 1]} for k in (1, 3, 2)]; drawing(pd, ["press", "pull", "third"], F, 1, cases=["press", "pull", "third"])
    s, b = get(U + "/frames"); S = b["sets"][0]; ok("the list: fields, frames, the governing one", s == 200 and [f["name"] for f in S["fields"]] == ["stress", "move", "mises_worst", "worst_case"] and [(f["label"], f["kind"]) for f in S["frames"]] == [("press", "step"), ("pull", "step"), ("third", "step")] and S["shown"] == 1 and S["cases"] == ["press", "pull", "third"], b)
    ok("one range over all frames", S["fields"][0]["range"] == [10.0, 30.0 + 6 * 1.37] and S["fields"][0]["unit"] == "MPa", S["fields"])
    s, b = get(U + "/frames/fine?frames=all", True); h, at = surface.header(b)
    ok("every frame's values come back within half a step of 16 bits", all(near(views.values(b, "stress", k), F[k]["mises"], 7e-5) and near(views.values(b, "move", k), np.outer(np.arange(7.0), [.1, 0, -.2]) * (1, 3, 2)[k], 6e-5) for k in range(3)))
    ok("a value of the whole history is stored once, whole numbers exactly", [a["frame"] for a in h["arrays"] if a["name"] == "worst_case"] == [None] and views.values(b, "worst_case").tolist() == [0, 1, 2, 1, 0, 2, 1])
    ok("the mesh of all bodies", near(views.values(b, "positions"), V, 0) and views.values(b, "triangles").tolist() == T and views.values(b, "faces").tolist() == [1, 2, -(1 + 4096 * 7)] and h["bodies"] == ["PART", "LID"] and views.values(b, "excluded").tolist() == [1], h)
    ok("every array starts at a multiple of 4, where the header says", all(i % 4 == 0 for _, i in surface.slices(h, at)) and all("at" in a for a in h["arrays"]))
    s, c = get(U + f"/frames/fine?frames=2&fields=stress&topology={h['topology']}", True); hc = surface.header(c)[0]; ok("one value of one frame, the triangles held", {(a["name"], a.get("frame")) for a in hc["arrays"]} == {("positions", None), ("excluded", None), ("excluded_move", None), ("stress", 2)} and near(views.values(c, "stress", 2), F[2]["mises"], 7e-5), hc["arrays"])
    s, c = get(U + f"/frames/fine?fields=stress&version={h['version']}", True); ok("the same set held: only the values, of the governing frame", [(a["name"], a["frame"]) for a in surface.header(c)[0]["arrays"]] == [("stress", 1)])
    ok("a wrong frame or value is refused in one sentence", get(U + "/frames/fine?frames=9")[0] == 422 and "frames 0 to 2 with stress" in get(U + "/frames/fine?fields=T")[1]["error"] and get(U + "/frames/fine?frames=x")[0] == 422)
    ok("other sets, parts and folders: 404", get(U + "/frames/coarse")[0] == 404 and get("/api/parts/none/frames")[0] == 404 and get(U + "/frames/fine?of=..")[0] == 404)
    F[1]["mises"][0] = 99.0; drawing(pd, ["press", "pull", "third"], F, 1); ok("a new result: a new set and version", abs(views.values(get(U + "/frames/fine", True)[1], "stress", 1)[0] - 99) < 1e-2 and get(U + "/frames")[1]["sets"][0]["version"] != h["version"])

    # an older step stays what it was
    put(pd / "results.json", {"levels": {"fine": {"probes": {}}}, "pass": True}); views.keep_checked(pd); old = get(U + "/frames/fine?frames=all", True)[1]
    e = events.change(pd, "user", params={"H": 14}); F[1]["mises"][0] = 55.0; drawing(pd, ["press", "pull", "third"], F, 1); views.keep_checked(pd); s = get(U + "/frames")[1]["steps"]
    ok("the steps with a surface are listed", s == [{"event": 0, "live": False, "checked": True}, {"event": e["id"], "live": False, "checked": True}], s)
    ok("an older checked step: byte for byte what the page showed then", get(U + "/frames/fine?event=0&frames=all", True)[1] == old and get(U + "/frames/fine", True)[1] == get(U + f"/frames/fine?event={e['id']}", True)[1] != old)
    now = json.loads((pd / "results.json").read_text()); put(pd / "results.json", {**now, "pass": False}); (pd / "report.md").write_text("the later one"); time.sleep(1.2); fits = lambda: views.path(pd, "fine") == pd / "viz" / "fine.rlv"
    s, b = post(U + "/undo", {"to": 0}); ok("back to a step that was checked: its result counts again, with its surface, and not the later one", s == 200 and json.loads((pd / "results.json").read_text()) == now and con.studio.current(con, pd) and fits() and not (pd / "report.md").exists() and get(U + "/frames/fine?frames=all", True)[1][-400:] == old[-400:], (s, b))
    d = pd / views.CHECKED; views.keep_checked(pd); at = (d / "0.zip").stat().st_mtime_ns; time.sleep(.02); views.keep_checked(pd); ok("asked for twice, a step is kept once", (d / "0.zip").stat().st_mtime_ns == at)
    whole = (d / "0.zip").read_bytes(); put(pd / "results.json", {**now, "pass": False}); write = views.zipfile.ZipFile.write
    def cut(z, *a): write(z, *a); raise KeyboardInterrupt
    views.zipfile.ZipFile.write = cut
    try: views.keep_checked(pd)
    except KeyboardInterrupt: pass
    finally: views.zipfile.ZipFile.write = write
    ok("ended while it was keeping a step: the copy before it is whole", (d / "0.zip").read_bytes() == whole and json.loads((d / "0.json").read_text())["results"] == now)
    with views.zipfile.ZipFile(d / "0.zip") as z: old = {k: z.read(k) for k in z.namelist()}
    with views.zipfile.ZipFile(d / "0.zip", "w", views.zipfile.ZIP_DEFLATED) as z: [z.writestr(k, b) for k, b in old.items()]
    ok("a step kept compressed, as before, still comes back", views.put_back(pd) and json.loads((pd / "results.json").read_text()) == now and old and all((pd / k).read_bytes() == b for k, b in old.items()))
    (d / "7.new").write_bytes(b"half"); put(pd / "results.json", {**now, "pass": False}); views.keep_checked(pd); ok("what a cut run left behind goes with the next kept step", not list(d.glob("*.new")) and json.loads((d / "0.json").read_text())["results"]["pass"] is False)
    import jobs; S = json.loads((pd / "setup.json").read_text()); put(pd / ".mcp" / "solved-setup.json", {"of": "a later step"}); back = views.put_back(pd); put(pd / "setup.json", {**S, "refused": 1}); jobs.solved_setup(pd, 5)
    ok("a run that is refused after that goes back to the setup of the result that is shown", back and json.loads((pd / "setup.json").read_text()) == S, json.loads((pd / "setup.json").read_text()))
    for i in range(1, 30): shutil.copyfile(pd / views.CHECKED / "0.rlv", pd / views.CHECKED / f"{100 + i}.rlv")
    views.prune(pd / views.CHECKED); ok("at most 20 older steps stay", len(list((pd / views.CHECKED).glob("*.rlv"))) <= views.KEEP)

    # mode shapes
    pd = part("modes", {"analysis": "modal", "modes": 3}); drawing(pd, ["Mode 1 (f 212.4 Hz)", "Mode 2 (f 1.032e+03 Hz)"], [disp(1), disp(2)]); H = get("/api/parts/modes/frames")[1]["sets"][0]
    ok("mode shapes: number and frequency, a form without a size", [(f["kind"], f["mode"], f["value"], f["unit"]) for f in H["frames"]] == [("mode", 1, 212.4, "Hz"), ("mode", 2, 1032.0, "Hz")] and H["fields"] == [{"name": "move", "label": "Displacement", "unit": "", "range": H["fields"][0]["range"], "whole": False}], H)

    # moments in time, with the history as a curve that knows its pictures
    pd = part("warm", {"analysis": "thermal", "time": {"end_s": 60}, "probes": {"tip": {"field": "T"}, "q": {"field": "HFL"}}, "criteria": {"T_max_C": 80}}); drawing(pd, ["t=0 s", "t=30 s", "t=60 s"], [{"T": [20.0 + k * i for i in range(7)]} for k in (0, 5, 9)], 2)
    put(pd / "results.json", {"levels": {"fine": {"history": {"times_s": [0, 10, 30, 60], "probes": {"tip": [20, 30, 50, 74], "q": [0, 3, 2, 1]}, "T_max_C": [20, 31, 51, 75], "T_min_C": [20, 20, 20, 20]}}}})
    C = get("/api/parts/warm/series")[1]["series"]; c = C[0]; ok("value over time: one plot per quantity, the limit, the pictures", [x["id"] for x in C] == ["history-T", "history-HFL"] and [l["name"] for l in c["lines"]] == ["tip", "Hottest point", "Coldest point"] and c["marks"] == [{"kind": "limit", "name": "Limit", "y": 80}] and c["cursor"] == [{"x": 0.0, "frame": 0}, {"x": 30.0, "frame": 1}, {"x": 60.0, "frame": 2}] and c["y"]["unit"] == "°C", C)

    # vibration, as CONTRACT.md of the vibration work writes it
    pd = part("shaken", {"analysis": "harmonic", "probes": {"tip": {"field": "A"}, "vm": {"field": "S"}}}); drawing(pd, ["f=212.4 Hz", "f=900 Hz", "combined peak"], [{"mises": [1.0 * k] * 7, "amag": [2.0 * k] * 7, **disp(k)} for k in (1, 2, 3)], 0)
    put(pd / "results.json", {"levels": {"fine": {"modes": [{"mode": 1, "f_Hz": 212.4}, {"mode": 2, "f_Hz": 5000}], "response": {"freqs_Hz": [20, 212.4, 2000], "probes": {"tip": {"amplitude": [1, 40, 0.1], "phase_deg": [0, -90, -180]}, "vm": {"amplitude": [2, 80, 0.3], "phase_deg": [0, -90, -180]}}}, "peaks": [{"probe": "tip", "f_Hz": 212.4, "amplitude": 40}]}}})
    C = {c["id"]: c for c in get("/api/parts/shaken/series")[1]["series"]}; c = C.get("response-A", {}); ok("response over frequency: amplitude and phase per quantity, peak and natural frequency marked", set(C) == {"response-A", "phase-A", "response-S", "phase-S"} and c["x"]["scale"] == c["y"]["scale"] == "log" and [(m["kind"], m["x"]) for m in c["marks"]] == [("peak", 212.4), ("mode", 212.4)] and c["cursor"] == [{"x": 212.4, "frame": 0}, {"x": 900.0, "frame": 1}], C)
    H = get("/api/parts/shaken/frames")[1]["sets"][0]; ok("frames at a frequency and the combined one", [f["kind"] for f in H["frames"]] == ["frequency", "frequency", "peak"] and [f["name"] for f in H["fields"]] == ["stress", "move", "amplitude", "amag"], H)
    pd = part("noise", {"analysis": "random", "random": {"psd_g2_Hz": [[20, 0.01], [2000, 0.04]]}}); put(pd / "results.json", {"levels": {"fine": {"modes": [{"mode": 1, "f_Hz": 100}]}}}); c = get("/api/parts/noise/series")[1]["series"]
    ok("random vibration: the shaking put in", len(c) == 1 and c[0]["lines"][0] == {"id": "input", "name": "Shaking put in", "x": [20, 2000], "y": [.01, .04], "role": "input"} and c[0]["marks"][0]["x"] == 100, c)

    # nonlinear: load over displacement, plastic strain
    pd = part("bent", {"nonlinear": {"large_deflection": True}, "steps": [{"name": "half", "loads": []}, {"name": "full", "loads": []}]}); x = lambda v: {"extremes": {"umag": {"max": {"value": v}, "min": {"value": 0}}}}
    drawing(pd, ["half", "full"], [{"mises": [100.0] * 7, "peeq": [0.0] * 6 + [0.001], **disp(1)}] * 2, 1)
    for i, v in (("fine--0", 1.5), ("fine", 4.0)): d = json.loads((pd / "viz" / f"{i}.json").read_text(encoding="utf-8")); put(pd / "viz" / f"{i}.json", {**d, **x(v)})
    put(pd / "results.json", {"levels": {"fine": {"nonlinear": {"steps": {"half": {"load_factor": 1}, "full": {"load_factor": 0.8}}}, "equilibrium": {"half": {"applied_force": [0, 0, -500]}, "full": {"applied_force": [0, 0, -1000]}}}}})
    c = get("/api/parts/bent/series")[1]["series"]; ok("load over displacement, up to the load it reached", len(c) == 1 and c[0]["lines"][0]["x"] == [0, 1.5, 4.0] and c[0]["lines"][0]["y"] == [0, 500, 800], c)
    su = lambda *L: {"steps": [{"name": n, "loads": l} for n, l in zip("ab", L)]}; F = [{"label": n, "extremes": {"move": {"max": {"value": v}}}} for n, v in (("a", 2.0), ("b", 0.5))]; R = {"levels": {"fine": {"nonlinear": {"steps": {"a": {"load_factor": 1.0}, "b": {"load_factor": 1.0}}}}}}; M = {"type": "remote", "region": "B", "moment": [0, 5, 0]}
    y = [views.series(R, su(*L), F)[0] for L in (([M], []), ([M], [M]))]; ok("a moment that is taken off ends at no load, one that stays does not", [c["lines"][0]["y"] for c in y] == [[0, 1, 0], [0, 1, 1]] and y[0]["y"]["name"] == "Load reached", y)
    ok("plastic strain is a field like the others", [f["name"] for f in get("/api/parts/bent/frames")[1]["sets"][0]["fields"]] == ["stress", "move", "peeq"])

    # how a result updates
    how = {n: get(f"/api/parts/{n}/frames")[1]["update"] for n in ("steps", "modes", "warm", "shaken", "noise", "bent")}; ok("static live, modes and heat on release, the rest on a check", how == {"steps": "live", "modes": "release", "warm": "release", "shaken": "check", "noise": "check", "bent": "check"}, how)
    pd = PARTS / "modes"; su = json.loads((pd / "setup.json").read_text()); views.took(pd, su, 0.8); a = views.update(pd); views.took(pd, su, 0.9); views.took(pd, su, 1.9); b = views.update(pd); views.took(pd, su, 1.8); ok("answers under 1.5 s make it live, one slow answer changes nothing, two do", a == {"update": "live", "answer_s": 0.8} and b["update"] == "live" and views.update(pd) == {"update": "release", "answer_s": 1.8}, (a, b))
    v = np.array([1.0, np.nan, 3.0, np.inf]); a, q = views.small(v); ok("no value stays no value", q[1] == q[3] == views.NONE and a["lo"] == 1 and q[0] != views.NONE)
    a, q = views.small(np.full(5, 3.7)); ok("a field with one value", a["lo"] == a["hi"] == 3.7 and set(q) == {0}, (a, q))


# ---------------------------------------------------------------- the engine's own results
PUSH = [{"type": "force", "region": "B", "vector": [0, 0, -500]}]; TWO = [{"name": "down", "loads": PUSH}, {"name": "up", "loads": [{"type": "force", "region": "B", "vector": [0, 0, 900]}]}]; VM = {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}; TIP = {"T": {"region": "B", "field": "T", "comp": "T", "reduce": "max"}}
SHAKEN = {"tip": {"region": "B", "field": "A", "comp": "az", "reduce": "mean"}, **VM}
HEAT = {"bcs": [{"region": "A", "temperature_C": 20}], "loads": [{"type": "heat_power", "body": "PART", "power_W": 20}], "probes": TIP}
CASES = {"static": {"loads": PUSH, "probes": VM}, "fatigue": {"loads": [], "steps": TWO, "probes": VM, "fatigue": {"steps": ["down", "up"], "Sf_MPa": 200, "Sut_MPa": 500}}, "modal": {"analysis": "modal", "modes": 4}, "buckle": {"analysis": "buckle", "buckle": 1, "loads": [{"type": "force", "region": "B", "vector": [-1000, 0, 0]}]},
         "thermal": {"analysis": "thermal", **HEAT}, "heat-time": {"analysis": "thermal", "time": {"end_s": 60, "dt_s": 5}, "thermal": {"initial_C": 20}, **HEAT}, "heat-stress": {"analysis": "thermal_stress", **HEAT, "bcs": [{"region": "A", "temperature_C": 20, "dofs": [1, 2, 3]}], "probes": {**TIP, **VM}},
         "harmonic": {"analysis": "harmonic", "modes": 6, "harmonic": {"f_min_Hz": 500, "f_max_Hz": 6000, "points": 10}, "damping": {"ratio": 0.02}, "loads": [{"type": "base_accel", "accel_g": 1, "direction": [0, 0.6, 0.8]}], "probes": SHAKEN},
         "random": {"analysis": "random", "modes": 6, "random": {"direction": [0, 0, 1], "psd_g2_Hz": [[20, 0.01], [5000, 0.01]]}, "damping": {"ratio": 0.02}, "probes": SHAKEN}, "shock": {"analysis": "shock", "modes": 6, "shock": {"direction": [0, 0, 1], "spectrum_g": [[20, 10], [5000, 10]]}, "damping": {"ratio": 0.02}, "probes": SHAKEN},
         "two-steps": {"loads": [], "steps": TWO, "probes": VM},
         "plastic": {"material": {**STEEL, "plastic_curve": [[350, 0], [450, 0.02]]}, "nonlinear": {"plasticity": True}, "regions": {**END, "P": {"point": [-50, -10, -5]}, "Q": {"point": [-50, 10, -5]}}, "bcs": [{"region": "A", "dofs": [1]}, {"region": "P", "dofs": [2, 3]}, {"region": "Q", "dofs": [3]}], "loads": [], "probes": VM,
                     "steps": [{"name": "pull", "loads": [{"type": "distributed", "region": "B", "vector": [80000, 0, 0]}]}, {"name": "let go", "loads": []}, {"name": "again", "loads": [{"type": "distributed", "region": "B", "vector": [40000, 0, 0]}]}]},
         "joint": {"regions": {"A": END["A"], "S": END["B"], "M": {**END["B"], "body": "LID"}, "E": {"plane": {"axis": "x", "at": 60}, "body": "LID"}, "Y": {"plane": {"axis": "y", "at": -10}, "body": "LID"}, "Z": {"plane": {"axis": "z", "at": -5}, "body": "LID"}}, "connections": [{"name": "J", "type": "contact", "a": "S", "b": "M", "friction": 0}], "mating_parts": [{"name": "LID", "step": "inputs/lid.step", "material": STEEL}],
                   "bcs": [{"region": "A", "dofs": [1, 2, 3]}, {"region": "Y", "dofs": [2]}, {"region": "Z", "dofs": [3]}], "loads": [{"type": "pressure", "region": "E", "p_MPa": 10}], "probes": VM}}


def full(pd):
    r = subprocess.run([sys.executable, str(HERE / "engine.py"), str(pd), "full"], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=HERE, env={**os.environ, "ENGINE_LOCK": str(pd / "lock"), "PYTHONUTF8": "1"})
    ok(f"{pd.name}: full run", r.returncode in (0, 1) and (pd / "viz" / "fine.rlv").is_file(), (r.stdout + r.stderr)[-1500:].strip().splitlines()[-9:]); return None if r.returncode not in (0, 1) else json.loads((pd / "viz" / "fine.json").read_text(encoding="utf-8"))


def real(names=()):
    from concurrent.futures import ThreadPoolExecutor
    N = names or list(CASES); P = {n: part(n, CASES[n]) for n in N}
    if "joint" in P:
        subprocess.run([sys.executable, "-c", f"from build123d import Box, Pos, export_step\nexport_step(Pos(55, 0, 0) * Box(10, 20, 10), r'{P['joint'] / 'inputs' / 'lid.step'}')"], check=True)
    with ThreadPoolExecutor(3) as ex: D = {n: d for n, d in zip(P, ex.map(full, P.values())) if d}
    for n, d in D.items():
        U = f"/api/parts/{n}"; b = get(U + "/frames/fine?frames=all", True)[1]; h = surface.header(b)[0]; files = [json.loads((P[n] / "viz" / f"{s['id']}.json").read_text(encoding="utf-8")) for s in d.get("steps") or [{"id": "fine"}]]; bad = []
        for i, x in enumerate(files):
            for k, v in x["fields"].items():
                if k in ("ux", "uy", "uz") or k == "umag" and h["frames"][i]["kind"] != "frequency": continue
                m = "amplitude" if k == "umag" else views.NEW.get(k, k); w = views.values(b, m, None if m in views.WHOLE else i); v = np.array(v, float); tol = np.nanmax(np.abs(v)) * 1e-3 + 1e-9
                if not near(w, v, tol): bad.append((i, k))
            if "ux" in x["fields"]: u = np.column_stack([x["fields"][k] for k in ("ux", "uy", "uz")]).astype(float); near(views.values(b, "move", i), u, np.abs(u).max() * 1e-3 + 1e-12) or bad.append((i, "move"))
        ok(f"{n}: every value of every frame is that of the drawing files ({len(files)} frames, {len(b) // 1024} KiB, JSON {sum((P[n] / 'viz' / (x['tag'] + '.json')).stat().st_size for x in files) // 1024} KiB)", not bad and len(h["frames"]) == len(files), (bad, h["frames"]))
        if n in ("modal", "buckle"): ok(f"{n}: every shape says its frequency or factor, a single one too", all(f["kind"] == "mode" and f["value"] for f in h["frames"]), h["frames"])
        if (P[n] / "viz" / "fine.rlv").is_file(): f = views.path(P[n], "fine"); ok(f"{n}: the engine's own file is the one served", f == P[n] / "viz" / "fine.rlv", f)
    if "heat-time" in D:
        c = get("/api/parts/heat-time/series")[1]["series"]; ok("heat over time: the history as a curve, each picture on it", c and c[0]["id"] == "history-T" and all(p["x"] in c[0]["lines"][0]["x"] or min(abs(p["x"] - x) for x in c[0]["lines"][0]["x"]) < 1e-2 * p["x"] for p in c[0]["cursor"]) and len(c[0]["cursor"]) == len(D["heat-time"]["steps"]), c)
    if "plastic" in D:  # by hand: 400 MPa on 200 mm2 is 0.2 % elastic and 1 % plastic over 100 mm, so 1.2 mm; let go 1.0 mm stays; 200 MPa again gives 1.1 mm
        c = [c for c in get("/api/parts/plastic/series")[1]["series"] if c["id"] == "load-displacement"]; l = c[0]["lines"][0] if c else {"x": [], "y": []}
        ok(f"plastic: load over displacement goes up, back to no load with 1 mm left, and up again {l['x']} mm, {l['y']} N", len(c) == 1 and c[0]["y"]["unit"] == "N" and near(l["y"], [0, 80000, 0, 40000], 40) and near(l["x"], [0, 1.2, 1.0, 1.1], 0.012) and [m["name"] for m in c[0]["marks"]] == ["pull", "let go", "again"], c)
    for n in {"harmonic", "random", "shock"} & set(D):
        lv = json.loads((P[n] / "results.json").read_text(encoding="utf-8"))["levels"]["fine"]; h = get(f"/api/parts/{n}/frames")[1]["sets"][0]; F, U = h["frames"], {f["name"]: f["unit"] for f in h["fields"]}; C = {c["id"]: c for c in get(f"/api/parts/{n}/series")[1]["series"]}; sh = [f for f in F if f["kind"] == "mode"]
        ok(f"{n}: the responses first, then the six shapes with their frequencies", h["shown"] == 0 and len(sh) == 6 and F[-6:] == sh and {f["kind"] for f in F[:-6]} == {"frequency" if n == "harmonic" else "peak"} and all(abs(f["value"] / m["f_Hz"] - 1) < 1e-3 for f, m in zip(sh, lv["modes"])) and U["move"] == "mm", [(f["label"], f["kind"]) for f in F])
        if n == "harmonic":
            c = C.get("response-A") or {"lines": [{"x": [0], "y": [0]}]}; l = c["lines"][0]; top = max(l["y"]); pk = [m for m in c["marks"] if m["kind"] == "peak"]
            ok(f"harmonic: the curves, the peak {top:.4g} g on its line, every response picture on the curve", set(C) == {"response-A", "phase-A", "response-S"} and len(pk) == 1 and pk[0]["y"] == top and pk[0]["x"] == l["x"][l["y"].index(top)] and [p["frame"] for p in c["cursor"]] == list(range(len(F) - 6)) and all(min(abs(p["x"] / x - 1) for x in l["x"]) < 1e-3 for p in c["cursor"]), (list(C), c["marks"], c["cursor"]))
            g = max(range(len(F) - 6), key=lambda i: F[i]["ranges"]["stress"][1]); ok("harmonic: the highest stress of the pictures is the peak of the stress curve", abs(F[g]["ranges"]["stress"][1] / max(C["response-S"]["lines"][0]["y"]) - 1) < 1e-3, (F[g]["ranges"], max(C["response-S"]["lines"][0]["y"])))
        else: ok(f"{n}: what was put in, as a curve with the natural frequencies in its range", set(C) == {f"{n}-input"} and C[f"{n}-input"]["lines"][0]["role"] == "input" and len(C[f"{n}-input"]["marks"]) == sum(20 <= m["f_Hz"] <= 5000 for m in lv["modes"]), C); ok(f"{n}: the picture's highest stress is the probe", abs(F[0]["ranges"]["stress"][1] / lv["probes"]["vm"] - 1) < 1e-3, (F[0]["ranges"], lv["probes"]))
    if "joint" in D:
        b = get("/api/parts/joint/frames/fine?fields=contact", True)[1]; p = views.values(b, "contact", 0); X = views.values(b, "positions"); on = np.isfinite(p); m = float(np.nanmean(p)) if on.any() else 0
        ok(f"contact pressure: only where the faces touch, {m:.3g} MPa in the mean (10 MPa pressed on)", on.any() and np.abs(X[on, 0] - 50).max() < 1e-3 and 8 < m < 12, (int(on.sum()), m))

    # the same analyses solved live
    for n in D:
        pd = P[n]; t = []
        if views.update(pd)["update"] == "check": ok(f"{n}: only on a check", n in ("harmonic", "random", "shock", "plastic")); continue
        for h in (10.5, 11):
            e = events.change(pd, "user", params={"H": h}); r = live.request({"part": str(pd), "viz": False, "refine": False}); t.append((r.get("times") or {}).get("first_result_s"))
            if r["rc"]: break
        hd = surface.header((pd / views.LIVE).read_bytes())[0] if (pd / views.LIVE).is_file() else {}
        ok(f"{n}: solved live, first answer {t} s", not r["rc"] and hd.get("params", {}).get("H") == 11, (r.get("error"), (r.get("log") or [])[-5:], hd.get("params")))
        if r["rc"]: continue
        b = get(f"/api/parts/{n}/live", True)[1]; h = surface.header(b)[0]
        ok(f"{n}: the reply says how it updates", h["update"] == views.update(pd)["update"] and h["update"] in ("live", "release"), h.get("update"))
        if n in ("static", "fatigue"):
            A = surface.arrays(b)[1]; ok(f"{n}: the live surface as before" + (", with the fatigue factor" if n == "fatigue" else ""), set(A) == {"positions", "stress", "triangles", "faces"} | ({"fatigue_n"} if n == "fatigue" else set()), set(A))
            if n == "fatigue": at = h["fatigue"]["n_min"]; ok("the lowest fatigue factor is that of the numbers", abs(A["fatigue_n"].min() - at) < 0.02 * at, (float(A["fatigue_n"].min()), h["fatigue"]))
        elif "analysis" in CASES[n]:
            d = {f["name"]: f for f in h["fields"]}; z = views.values(b, "move" if n in ("modal", "buckle") else "T", h["shown"])
            ok(f"{n}: live frames {[f['label'] for f in h['frames']][:3]}", np.isfinite(z).all() and len(z) == len(views.values(b, "positions")) and [f["label"].split(" (")[0] for f in h["frames"]][:2] == [f["label"].split(" (")[0] for f in surface.read_header(views.path(pd, "fine"))["frames"]][:2], (d, h["frames"]))
            if n == "buckle": x = views.values(b, "positions")[:, 0]; m = np.linalg.norm(z, axis=1); ok("buckle: a bar held at one end folds with its free end moving most", x[m.argmax()] > 49, (float(x[m.argmax()]), h["frames"]))
            if "T" in d: ok(f"{n}: the hottest point of the picture is that of the numbers", abs(np.nanmax(z) - h["probes"]["T"]) < 0.01 * abs(h["probes"]["T"]), (float(np.nanmax(z)), h["probes"]))
        st = get(f"/api/parts/{n}/live?event={e['id']}", True); ok(f"{n}: the step stays what the page showed", st == (200, b), st[0]); ok(f"{n}: and the step before it is another", (lambda st, x: st == 200 and x != b)(*get(f"/api/parts/{n}/live?event={e['id'] - 1}", True)) and any(x["live"] for x in get(f"/api/parts/{n}/frames")[1]["steps"]))
    live.stop()


if __name__ == "__main__":
    threading.Thread(target=con.Server(("127.0.0.1", PORT), con.H).serve_forever, daemon=True).start()
    try:
        what = sys.argv[1:] or ["made", "real"]
        if "made" in what: made()
        if "real" in what: real([x for x in what if x in CASES])
    finally: live.stop(); shutil.rmtree(TMP, ignore_errors=True)
    print(f"{len(FAIL)} failed" + (": " + "; ".join(FAIL) if FAIL else ""), flush=True); os._exit(bool(FAIL))
