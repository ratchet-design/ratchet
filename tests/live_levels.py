"""How far are the live and the refined number of the page from the full Check? Every part goes the way a user's part goes: uploaded through the console, a simple
setup, the live level, the refined one, the Check. Run from the repository folder:
  pixi run python tests/live_levels.py --parts parts.zip --group 1/3 [--check NAME ...] [--examples NAME ...] [--out live-levels-out]
One file per part in the output folder, written after every step, so a stopped run goes on where it was. tests/live_levels_table.py makes the tables.
The setup: the largest flat face is held (no large one: the largest round face), the farthest flat or round face pushed across the line between them, steel. "plain" is
that setup; "judged" leaves the held and the pushed face with the app's own distance around them out of the verdict, as the page advises, so there is a stress that settles."""
import argparse, http.client, json, math, os, shutil, socket, sys, tempfile, threading, time, traceback, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="live-levels-")); PARTS = TMP / "parts"; PARTS.mkdir()
with socket.socket() as s_: s_.bind(("127.0.0.1", 0)); PORT = s_.getsockname()[1]
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), PORT=str(PORT), RATCHET_NO_UPDATE_CHECK="1"); os.environ.setdefault("ENGINE_LOCK", str(TMP / "engine.lock")); os.environ.pop("ENGINE_LOCK_HELD", None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import numpy as np
import live, surface
import server as con

CHECK_S = 1800  # a Check that takes longer is stopped and run again with a node cap and a coarser start
STEEL = {"name": "Structural steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 250, "density_t_mm3": 7.85e-9}
jread = lambda f: json.loads(Path(f).read_text(encoding="utf-8")) if Path(f).is_file() else None


def req(method, path, body=None, kind="application/json"):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=180); b = body if isinstance(body, bytes) else None if body is None else json.dumps(body).encode()
    c.request(method, path, b, {"Origin": f"http://127.0.0.1:{PORT}", **({"Content-Type": kind} if b is not None else {})})
    r = c.getresponse(); d = r.read(); c.close()
    try: return r.status, json.loads(d)
    except ValueError: return r.status, {"error": d[:300].decode("utf-8", "replace")}


def built(pd, limit=900):
    end = time.time() + limit
    while time.time() < end:
        s = con.step_state(pd)
        if isinstance(s, dict) and s.get("state") != "running": return s
        time.sleep(0.1)
    return {"state": "failed", "msg": f"no answer in {limit} s"}


def upload(pid, data):
    """The page's way in: a new part, then the file. Returns what the user sees."""
    t = time.time(); form = b"".join(f'--x\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in (("part", pid), ("title", pid), ("objective", "Test part"))) + b"--x--\r\n"
    st, d = req("POST", "/api/parts", form, "multipart/form-data; boundary=x")
    if st != 201: return {"ok": False, "at": "new part", "status": st, "msg": d}
    st, d = req("POST", f"/api/parts/{pid}/step?name={pid}.step", data, "application/octet-stream")
    if st != 200: return {"ok": False, "at": "upload", "status": st, "msg": d.get("error")}
    s = built(PARTS / pid); return {"ok": s.get("state") == "done", "at": "build", "msg": s.get("msg"), "s": round(time.time() - t, 2)}


def simple_setup(pd):
    F = jread(pd / "cad" / "faces.json"); bb = (jread(pd / "cad" / "props.json") or {}).get("bbox"); total = sum(f["area_mm2"] for f in F)
    flat, rnd = ([f for f in F if f["type"] == t] for t in ("Plane", "Cylinder")); big = lambda L: max(L, key=lambda f: f["area_mm2"])
    hold = big(flat) if flat and big(flat)["area_mm2"] > 0.03 * total else big(rnd) if rnd else big(flat or F)
    c = np.array(hold["centroid"]); far = lambda f: float(np.linalg.norm(np.array(f["centroid"]) - c)); rest = [f for f in F if f["id"] != hold["id"]]
    for least in (0.02, 0.005, 0):
        L = [f for f in rest if f in flat + rnd and f["area_mm2"] >= least * hold["area_mm2"]]
        if L: break
    load = max(L or rest, key=far); d = np.abs(np.array(load["centroid"]) - c); v = [0, 0, 0]; v[int(np.argmin(np.round(d, 6)))] = -float(f"{load['area_mm2']:.3g}")  # 1 MPa on the face, across the line between the two
    dia = math.hypot(*[b - a for a, b in zip(*bb)]) if bb else 150
    return {"analysis": "static", "material": STEEL, "mesh": {"size_mm": float(f"{dia / 30:.2g}") or 5, "refine": 1.5}, "criteria": {"stress_probe": "vm_max", "sf_required": 1.5}, "regions": {"HELD": {"faces": [hold["id"]]}, "PUSHED": {"faces": [load["id"]]}},
            "bcs": [{"region": "HELD", "dofs": [1, 2, 3]}], "loads": [{"type": "distributed", "region": "PUSHED", "vector": v}],
            "probes": {"vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}, "umax": {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}}, "convergence": {"probes": ["vm_max", "umax"], "tol_pct": 2}}


def judged(su): return {**su, "criteria": {**su["criteria"], "exclude": [{"region": r, "distance_mm": "auto"} for r in ("HELD", "PUSHED")]}}


# ---- where the page says the peak is (console/static/studio/items.js peakPlace), from the same surface block ----
def pred(r, su, eps):
    while isinstance(r, str) and r != "ALL": r = su["regions"][r]
    if r == "ALL": return lambda P: np.ones(len(P), bool)
    ax = lambda c: "xyz".index(c) if isinstance(c, str) else c
    if "and" in r: L = [pred(q, su, eps) for q in r["and"]]; return lambda P: np.all([f(P) for f in L], 0)
    if "or" in r: L = [pred(q, su, eps) for q in r["or"]]; return lambda P: np.any([f(P) for f in L], 0)
    if "not" in r: f = pred(r["not"], su, eps); return lambda P: ~f(P)
    if "plane" in r: p = r["plane"]; return lambda P: np.abs(P[:, ax(p["axis"])] - p["at"]) < eps
    if "box" in r: return lambda P: np.all([(P[:, ax(a)] >= lo - eps) & (P[:, ax(a)] <= hi + eps) for a, (lo, hi) in r["box"].items()] or [np.ones(len(P), bool)], 0)
    if "cylinder" in r:
        c = r["cylinder"]; a = ax(c["axis"]); o = [i for i in range(3) if i != a]; ce = c["center"]; ce = [ce[i] for i in o] if len(ce) == 3 else ce
        return lambda P: np.abs(np.hypot(P[:, o[0]] - ce[0], P[:, o[1]] - ce[1]) - c["radius"]) < 20 * eps
    return lambda P: np.zeros(len(P), bool)


def faces_of(r, su, P, T, F):
    q = r
    while isinstance(q, str) and q != "ALL": q = (su.get("regions") or {}).get(q)
    if q in (None, "ALL"): return set()
    if isinstance(q, dict) and isinstance(q.get("faces"), list): return {int(f) for f in q["faces"]}
    on = pred(q, su, 1e-4 * float(np.linalg.norm(np.ptp(P, 0))))(P)[T].all(1); return {int(f) for f in np.unique(F) if on[F == f].mean() > 0.5}


def place(pd, su):
    h, A = surface.arrays((pd / ".mcp" / "live.bin").read_bytes()); P, S, T, F = A["positions"].astype(float), A["stress"], A["triangles"].astype(int), A["faces"]; top = h.get("max_MPa")
    if top is None: return None
    i = int(np.argmax(np.where(S <= top * 1.0005, S, -np.inf))); p = P[i]; D = np.linalg.norm(P - p, axis=1); eps = 1e-6 * float(np.linalg.norm(np.ptp(P, 0)))
    mine = np.flatnonzero(D[T].min(1) <= eps); hh = float(D[T[mine]].max()); near = {int(f) for f in np.unique(F[D[T].min(1) <= 2 * hh + eps])}; is_ = ""
    N = np.cross(P[T[mine, 1]] - P[T[mine, 0]], P[T[mine, 2]] - P[T[mine, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]; C = P[T[mine]].mean(1) - p; diff = F[mine][:, None] != F[mine][None]
    loads = [*(su.get("loads") or []), *(l for s in su.get("steps") or [] for l in s.get("loads") or [])]
    if any(near & faces_of(b.get("region"), su, P, T, F) for b in su["bcs"]): is_ = "a support"
    elif any(near & faces_of(c[k], su, P, T, F) for c in su.get("connections") or [] for k in ("a", "b", "head", "thread") if k in c): is_ = "a joint"
    elif any(l.get("at") and np.linalg.norm(np.array(l["at"]) - p) <= 2 * hh for l in loads): is_ = "a point load"
    elif (diff & (N @ C.T > 0.4 * np.linalg.norm(C, axis=1)[None])).any(): is_ = "a sharp corner"
    return {"place": is_, "xyz": [round(float(x), 3) for x in p], "faces": sorted(int(f) for f in np.unique(F[mine])), "h_mm": round(hh, 4), "max_MPa": top}


def levels(pd, su, **job):
    """Live and refined numbers with the place of the peak, as they arrive on the page."""
    got, t0 = {}, time.time()
    def on(lv, t_s):
        k = "refined" if lv.get("refined") else "live"
        got[k] = {"t_s": round(time.time() - t0, 3), "engine_s": t_s, **{x: lv.get(x) for x in ("sf", "stress", "mass_kg", "nodes", "size_mm", "size_min_mm", "curvature_pts", "probes", "spread_pct", "too_coarse", "stiff_pct")}, "stress_at": {x: (lv.get("stress_at") or {}).get(x) for x in ("xyz", "faces", "support", "connection", "zone_edge", "step", "corner_deg")}}
        try: got[k]["page"] = place(pd, su)
        except Exception: got[k]["page_error"] = traceback.format_exc()[-400:]
    r = live.request({"part": str(pd), "viz": False, "refine": True, **job}, on)
    return {**got, "rc": r["rc"], "error": r.get("error"), "total_s": round(time.time() - t0, 2), "times": {k: v for k, v in (r.get("times") or {}).items() if k != "stages"}, "warn": [l for l in r.get("log") or [] if "WARN" in l][:4]}


def full_check(pd, su):
    pid, note, t = pd.name, None, time.time()
    for coarse in (False, True):
        if coarse:
            os.environ["MAX_NODES"] = "200000"; note = f"over {CHECK_S // 60} min: run again with at most 200,000 nodes from a 1.5 x coarser mesh"
            req("POST", f"/api/parts/{pid}/setup", {"setup": {**su, "mesh": {**su["mesh"], "size_mm": su["mesh"]["size_mm"] * 1.5}}})
        t = time.time(); st, d = req("POST", f"/api/parts/{pid}/solve", {"mode": "full"})
        if st >= 300: os.environ.pop("MAX_NODES", None); return {"state": "refused", "msg": d}
        while (s := jread(pd / ".console" / "solve.json") or {}).get("state") in (None, "running", "queued"):
            if time.time() - t > CHECK_S and not coarse or time.time() - t > 1.5 * CHECK_S: req("POST", f"/api/parts/{pid}/solve/stop", {}); s = {"state": "stopped"}; time.sleep(3); break
            time.sleep(0.5)
        if s.get("state") != "stopped": break
    os.environ.pop("MAX_NODES", None); r = jread(pd / "results.json") if s.get("rc") in (0, 1) else None; o = {"state": s.get("state"), "rc": s.get("rc"), "msg": s.get("msg"), "note": note, "s": round(time.time() - t, 1)}
    if r: o.update(sf=(r.get("sf") or {}).get("value"), stress=(r.get("sf") or {}).get("stress_MPa"), at={k: v for k, v in ((r.get("sf") or {}).get("at") or {}).items() if k != "near_excluded"}, mass_kg=r.get("mass_kg") or (jread(pd / "cad" / "props.json") or {}).get("mass_kg"), converged=r.get("converged"), change_pct=r.get("change_pct"), passes=r.get("mesh_passes"),
                   levels={k: {x: v.get(x) for x in ("nodes", "stress", "probes")} for k, v in r["levels"].items()})
    return o


def example(name):
    pd = PARTS / name; shutil.copytree(HERE / "parts" / name, pd, ignore=shutil.ignore_patterns("fea", "viz", "pics", "results.json", "report.md", "log.jsonl")); t = time.time(); st, d = con.export_step(name)
    if st != 200: return {"ok": False, "at": "build", "msg": d}
    s = built(pd); return {"ok": s.get("state") == "done", "at": "build", "msg": s.get("msg"), "s": round(time.time() - t, 2)}


def one(name, data, check, out):
    f = out / f"{name}.json"; R = jread(f) or {"part": name, "example": data is None}; save = lambda: f.write_text(json.dumps(R, indent=1), encoding="utf-8")
    want = ["plain"] if data is None else ["plain", "judged"]
    if R.get("done") and (not check or all("check" in R[v] or "check_left_out" in R[v] or "setup_error" in R[v] for v in want if v in R)): return R
    pid = name.replace("_", "-"); pd = PARTS / pid; R.pop("failed", None)
    try:
        R["open"] = upload(pid, data) if data is not None else example(name); save()
        if (pd / "cad" / "props.json").is_file(): P = jread(pd / "cad" / "props.json"); R["cad"] = {"solids": P.get("solids"), "volume_mm3": P.get("volume_mm3"), "bbox": P.get("bbox"), "faces": len(jread(pd / "cad" / "faces.json") or [])}
        if R["open"]["ok"]:
            su = simple_setup(pd) if data is not None else jread(pd / "setup.json")
            half = json.loads(json.dumps(su))  # the first answer after an upload has its mesh size from the volume alone; the next change starts from what that mesh had. Half the load, so nothing is read again
            for l in [*(half.get("loads") or []), *(l for t in half.get("steps") or [] for l in t.get("loads") or [])]: l.update({k: [x / 2 for x in l[k]] for k in ("vector", "force", "moment") if isinstance(l.get(k), list)}, **({"p_MPa": l["p_MPa"] / 2} if "p_MPa" in l else {}))
            # levels3k: the mesh the page gets once a dimension has changed (live.QUICK_NODES; an upload may keep a first mesh of up to twice that).
            R["first_scale"] = 2 if half.get("loads") != su.get("loads") or half.get("steps") != su.get("steps") else 1
            for run in ("first", "levels", "levels3k", "check"):
                if run == "check" and not check: continue
                for v in want[::-1] if run == "check" else want:
                    V = R.setdefault(v, {})
                    if run == "check" and v == "plain" and data is not None and all((q.get("page") or {}).get("place") for L in (V.get("levels"), V.get("levels3k")) for q in ((L or {}).get(k) for k in ("live", "refined")) if q): V["check_left_out"] = "the page names no range: the peak is at a support or a sharp corner at every level"; continue
                    if run in V or "setup_error" in V or run == "first" and v == "judged": continue
                    S = half if run == "first" else judged(su) if v == "judged" else su; st, d = req("POST", f"/api/parts/{pid}/setup", {"setup": S}); S = jread(pd / "setup.json") or S
                    if data is not None and run == "levels": V["setup"] = S
                    if st != 200: V["setup_error"] = d; save(); continue
                    V[run] = full_check(pd, S) if run == "check" else levels(pd, S, **{"levels3k": {"nodes": live.QUICK_NODES, "refine": live.FINE_NODES}}.get(run, {})); save()
        R["done"] = True
    except Exception: R["failed"] = traceback.format_exc()[-1500:]
    save(); shutil.rmtree(pd, ignore_errors=True); return R


def short(R):
    g = lambda *k: __import__("functools").reduce(lambda a, b: (a or {}).get(b) if isinstance(a, dict) else None, k, R); n = lambda x: "-" if x is None else f"{x:.4g}" if isinstance(x, (int, float)) else str(x)
    return " | ".join([R["part"], "open" if g("open", "ok") else f"NOT OPEN: {g('open', 'msg')}", *(f"{v}: {n(g(v, 'levels', 'live', 'stress'))} [{g(v, 'levels', 'live', 'page', 'place') or 'free'}] {n(g(v, 'levels', 'live', 't_s'))}s -> {n(g(v, 'levels', 'refined', 'stress'))} -> {n(g(v, 'check', 'stress'))} conv={g(v, 'check', 'converged')} {n(g(v, 'check', 's'))}s {g(v, 'levels', 'error') or ''}{g(v, 'setup_error') or ''}" for v in ("plain", "judged") if v in R), R.get("failed", "")[-300:]])


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--parts", help="a zip or a folder of STEP files"); a.add_argument("--group", default="1/1"); a.add_argument("--only", nargs="*"); a.add_argument("--check", nargs="*", default=[]); a.add_argument("--examples", nargs="*", default=[]); a.add_argument("--out", default="live-levels-out"); a.add_argument("--minutes", type=float, default=1e9); a.add_argument("--levels-only", action="store_true", help="no Check, not even for the examples"); a.add_argument("--resume", help="a zip with the files of an earlier run")
    o = a.parse_args(); out = Path(o.out); out.mkdir(parents=True, exist_ok=True); T0 = time.time(); files = {}
    if o.resume and Path(o.resume).is_file():
        with zipfile.ZipFile(o.resume) as z: [(out / Path(n).name).write_bytes(z.read(n)) for n in z.namelist() if n.endswith(".json")]
    if o.parts and o.parts.endswith(".zip"):
        with zipfile.ZipFile(o.parts) as z: files = {Path(n).stem: z.read(n) for n in z.namelist() if n.endswith(".step")}
    elif o.parts: files = {f.stem: f.read_bytes() for f in Path(o.parts).glob("*.step")}
    if o.only is not None: files = {k: v for k, v in files.items() if k in o.only}
    i, n = map(int, o.group.split("/")); names = sorted(files); todo = [(k, files[k]) for k in sorted(names, key=lambda k: (k not in o.check, k))] + [(k, None) for k in o.examples]
    srv = con.Server(("127.0.0.1", PORT), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for k, d in todo[i - 1::n]:
            if time.time() - T0 > 60 * o.minutes: print("time is up; run again to go on", flush=True); break
            print(short(one(k, d, not o.levels_only and (k in o.check or d is None), out)), flush=True)
        else: print("ALL DONE", flush=True)
    finally: live.stop(); srv.shutdown(); shutil.rmtree(TMP, ignore_errors=True)
