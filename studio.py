"""The console's routes for a page that works on one part live (CONTRACT.md, "Events" and "Live surface"): its dimensions, one stream of what happens to
the part, dragging, undo, the user's click on waiting AI changes, and the stress surface as binary. console/server.py hands every request here
after its own Host and Origin check.

Solving: one thread, and one waiting job per part. A newer value replaces the waiting one, so an overtaken value is never solved."""
import hashlib, json, math, os, re, secrets, select, socket, subprocess, sys, threading, time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs
import assembly, contract, cut, dims, estimate, events, flags, jobs, lighten, live, oskit, sheet, views
from events import current

ROUTE = re.compile(r"/api/parts/([^/]+)/(dims|drag|edit|events|undo|restore|pause|lock|live|lighten|lightest|try|marks|shape|sheet|solids|halt|changes/(\d+)/(approve|decline))")
EXAMPLES = Path(__file__).resolve().parent / "live_stress" / "models"
LIVE = ".mcp/live.bin"
TICK_S, PING_S = 0.05, 10
CHECK_S = 0.4  # how often a check is looked at for the stream when none of its files changed
FINER_S = 2  # a quick result of a change made elsewhere is refined after this much quiet, while a page is open
AGAIN_S = 3  # an update that failed on a fault, not on the part, is asked for again once after this
BUSY = "A solve is running for this part. Stop it first."


def route(h, method, u, con):
    """Answers the request when it is one of these routes; False leaves it to the console. con: the console's module."""
    if views.route(h, method, u, con) or cut.route(h, method, u): return True
    if u.path == "/api/examples/rocker-arm" and method == "POST": h.send(*example(con)); return True
    m = ROUTE.fullmatch(u.path)
    if not m or method not in ("GET", "POST") or (method == "GET") != (m[2] in ("events", "live", "shape", "sheet") or (m[2] == "dims" and method == "GET")): return False
    pd = h.part(m[1])
    if not pd: return True
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    if m[2] == "events": stream(h, pd, con, q); return True
    if m[2] == "live": surface_block(h, pd, con, q); return True
    if m[2] == "shape": h.send(*shape(con, pd, q.get("name", ""))); return True
    if method == "POST":
        body = h.json_body()
        if body is None: return True
    try:
        if m[2] == "sheet": h.send(200, thin(pd))
        elif method == "GET": h.send(200, {"dims": dims.read(pd)})
        elif m[2] in ("pause", "lock") or m[3]:  # what the user decides about the AI: a click on an open page, never a stray call. No proof against a program that sets out to forge it (docs/terminal-security.md)
            if not clicked(h, pd, body): h.send(403, {"error": "Only a click on the part's open page counts."})
            elif m[2] == "pause": h.send(200, {"event": events.pause(pd, body.get("on", True) is not False)})
            elif m[2] == "lock": h.send(200, {"event": events.lock(pd, str(body.get("name")), body.get("on", True) is not False)})
            else:
                if m[4] == "approve": not_busy(con, pd)
                e = events.decide(pd, int(m[3]), m[4] == "approve")
                if m[4] == "approve" and (e["before"] or e["after"]): refresh(con, pd, e)  # leave for a CAD script changes nothing yet
                h.send(200, {"event": e})
        elif m[2] == "drag": h.send(200, drag(con, pd, body))
        elif m[2] == "lighten": h.send(*lighter(con, pd, body))
        elif m[2] == "lightest": h.send(*lightest(con, pd, body))
        elif m[2] == "try": h.send(200, tried(con, pd, body))
        elif m[2] == "halt": h.send(200, halt(pd))
        elif m[2] == "solids": h.send(*settle_solids(pd, body))
        elif m[2] == "marks": mark(pd, body.get("face"), ""); h.send(200, {"marks": marks(pd)})  # Hide on the page
        elif m[2] == "restore":  # the last good version over a damaged setup.json or cad/params.json (bundle "damaged")
            not_busy(con, pd); e = events.restore(pd); refresh(con, pd, e); h.send(200, {"event": e})
        elif m[2] == "undo":
            not_busy(con, pd); to = body.get("to")
            e = events.undo(pd, only=body.get("only")) if to is None else events.go_to(pd, to)
            if not current(con, pd): views.put_back(pd)
            refresh(con, pd, e); h.send(200, {"event": e})
        elif m[2] == "edit":  # a direct edit of an uploaded part: {"face", "by", "diameter" or "radius"}
            import stepedit
            not_busy(con, pd); end_drag(pd); e = stepedit.make(pd, "user", body.get("face"), body.get("by"), body.get("diameter"), str(body.get("reason") or "")[:500], body.get("radius"))
            refresh(con, pd, e); h.send(200, {"event": e})
        else:
            not_busy(con, pd); was = end_drag(pd); e = events.change(pd, "user", params=numbers(body), reason=str(body.get("reason") or "")[:500])
            if e or was: refresh(con, pd, e)  # a drag that ends where it began: the page shows a dragged surface, so the part's own comes back
            h.send(200, {"event": e})
    except Busy as ex: h.send(409, {"error": str(ex)})
    except (events.Refused, dims.DimsError, ValueError) as ex: h.send(422, {"error": str(ex)})
    return True


_THIN, _THINS = {}, threading.Lock()  # part folder -> (the shape on file, what was measured)
def thin(pd):  # how thick the part is and which faces make up its two sides, for the card "Thin sheet"
    import numpy as np, viz
    f = pd / "cad" / "part.step"; wait = {"why": "The shape of this part is not built yet, so its thickness cannot be measured.", "again": True}   # the shape of now: viz/cad.json is drawn with the first run and not again for each dragged size
    try: s = json.loads((pd / "setup.json").read_text(encoding="utf-8")); split, k = s.get("mesh", {}).get("split_planes") or [], s.get("part_solid")
    except (OSError, ValueError, AttributeError): split, k = [], None
    own = [x for x in (assembly.load(str(pd)) or {}).get("solids") or [] if x["file"] == "PART"]   # of a file with several solids only the one that is used
    if not k and len(own) > 1: return {"why": f"This file has {len(own)} solids, and a thin sheet can be only one. Choose “Use only one” first."}
    if k and not (own := [x for x in own if x["solid"] == k]): return wait
    try:
        if json.loads((pd / "cad" / "props.json").read_text(encoding="utf-8")).get("solids") == 0: return {"surface": True}   # a file without a solid is the sheet itself, wherever it lies and however it is bent: nothing to measure
    except (OSError, ValueError, AttributeError): pass
    with _THINS:
        try: at = (f.stat().st_mtime_ns, (m := pd / "cad" / "facemap.json").is_file() and m.stat().st_mtime_ns, json.dumps([split, k]))
        except OSError: return wait
        if _THIN.get(str(pd), (0,))[0] != at:
            try: viz.face_map(str(f)); r = viz.tessellate_step(str(f), split, cache=str(pd / ".mcp" / "sheet.npz"))
            except viz.FaceMapError: return wait   # the faces of the new shape are being matched with the ones before
            if r and k: on = np.isin(r[2], own[0]["faces"]); used, t_ = np.unique(np.asarray(r[1])[on], return_inverse=True); r = np.asarray(r[0])[used], t_.reshape(-1, 3), np.asarray(r[2])[on]
            m = sheet.measure(d := {"vertices": r[0], "triangles": r[1], "face_ids": r[2].tolist()}) if r else {"why": "The surface of this part could not be drawn, so its thickness cannot be measured."}
            if m.get("sides"): m = {**m, "shape": {k: np.asarray(v).ravel().tolist() for k, v in d.items()}}   # a result has the calculated side only; loads and supports are set on the whole part
            _THIN[str(pd)] = (at, m)
        return _THIN[str(pd)][1]


class Busy(Exception): pass


def not_busy(con, pd):
    if con.job_live(pd): raise Busy(BUSY)


def numbers(body):
    P = body.get("params")
    if not isinstance(P, dict) or not P: raise dims.DimsError("Send the dimensions to change as params, a number for each name.")
    return P


def lighter(con, pd, body):
    """Remove material: the topology job on the part as it stands, one History step that Undo takes back whole."""
    not_busy(con, pd); T, process, S = body.get("topology"), str(body.get("process")), con.rj(pd / "setup.json")
    if not isinstance(S, dict) or S.get("analysis", "static") != "static" or con.is_frame(pd): raise ValueError("Only a stress analysis can remove material. Switch to Static stress first.")
    if lighten.built(pd): raise ValueError("This part was made lighter already. Undo that step first, then choose another share.")
    if not checked(con, pd): raise ValueError("Check this shape first, so its loads and supports are known to work.")
    lighten.check(T, S); lighten.check_process(T, process); end_drag(pd)
    lighten.ready(pd, T, process, "user", f"Remove material: keep {dims.fmt(round(T['volume_fraction'] * 100, 1))} %")
    return con.start_solve(pd.name, {}, job="topology")


def stressed(con, pd):
    """The setup of a part whose stress and dimensions are known; ValueError in one sentence for any other."""
    S = con.rj(pd / "setup.json")
    if not isinstance(S, dict) or S.get("analysis", "static") != "static" or S.get("shell") or con.is_frame(pd): raise ValueError("This works from the safety factor of a solid part. Switch the analysis to Static stress first.")
    return S


def kept(S, L):
    """The limits of the card "Find the lightest" ([{"probe", "min"?, "max"?}], probe "" = the deflection of the whole part) written into the setup, beside those an AI gave a second setup file."""
    P, out = dict(S.get("probes") or {}), []; O = S.get("optimize") if isinstance(S.get("optimize"), dict) else {}
    if not isinstance(L, list) or not all(isinstance(l, dict) for l in L): raise ValueError("The limits could not be read.")
    for l in L:
        n, lim = l.get("probe"), {k: l[k] for k in ("min", "max") if l.get(k) is not None}
        if n == "": n = next(k for k in ("umax", "deflection", *(f"deflection_{i}" for i in range(2, 99))) if k not in P); P[n] = {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}
        if n not in P and not (S.get("analysis") == "modal" and re.fullmatch(r"f[1-9]\d*", str(n)) and int(n[1:]) <= (S.get("modes") or 0)): raise ValueError("One limit is about a probe this part does not have.")
        if not lim or not all(dims.num(x) for x in lim.values()) or lim.get("min", -math.inf) > lim.get("max", math.inf): raise ValueError("A limit needs a range from a smaller to a larger value.")
        out.append({"probe": n, **lim})
    out += [l for l in O.get("limits") or [] if isinstance(l, dict) and l.get("setup")]
    return {**S, "probes": P, "optimize": {**{k: v for k, v in O.items() if k != "limits"}, **({"limits": out} if out else {})}}


def lightest(con, pd, body):
    """Find the lightest: size.py over the ranges the user gave ({"params": {name: [from, to]}, "limits": what else must hold (kept)}). The ranges are one History step, the sizes it finds the next."""
    not_busy(con, pd); S, P = con.rj(pd / "setup.json"), body.get("params"); kind = (S.get("analysis") or "static") if isinstance(S, dict) else None
    if kind not in ("modal", "buckle"): S = stressed(con, pd)
    elif S.get("shell") or con.is_frame(pd): raise ValueError("This works for a solid part.")
    D = {d["name"]: d["label"] for d in dims.read(pd)}
    if not isinstance(P, dict) or not P: raise ValueError("Tick at least one dimension that may change.")
    for n, v in P.items():
        if not (isinstance(v, list) and len(v) == 2 and all(dims.num(x) for x in v) and v[0] < v[1]): raise ValueError(f"{D.get(n, n)} needs a range that goes from a smaller to a larger size.")
    for i in (0, 1): dims.check(pd, {n: v[i] for n, v in P.items()})
    R = body.get("round") or {}
    if not isinstance(R, dict) or set(R) - set(P): raise ValueError("The rounding could not be read.")
    for n, r in R.items():
        try: dims.sizes(*P[n], r)
        except ValueError as ex: raise ValueError(f"{D.get(n, n)} {ex}")
    if kind == "buckle" and not (S.get("criteria") or {}).get("buckle_required"): raise ValueError("Set the buckling factor it needs first. The lightest part is the one that just holds.")
    if kind in (None, "static") and not (S.get("criteria") or {}).get("sf_required") and not S.get("fatigue"): raise ValueError("Set the safety factor it needs first. The lightest part is the one that just holds.")
    if not checked(con, pd): raise ValueError("Check this shape first, so its loads and supports are known to work.")
    if "limits" in body: S = kept(S, body["limits"])
    if kind == "modal" and not any(l.get("min") for l in (S.get("optimize") or {}).get("limits") or []): raise ValueError("Say first which frequency it must reach.")
    old = S.get("optimize") if isinstance(S.get("optimize"), dict) else {}; runs = min(40, max(12, 4 * len(P))); end_drag(pd)  # size.py needs more tries for more dimensions
    events.change(pd, "user", setup={**S, "optimize": {**{k: old[k] for k in ("limits", "confirm") if k in old}, "params": P, "runs": runs, **({"round": R} if R else {})}}, what=f"Find the lightest: {', '.join(D[n] for n in P)}" + (f", with {len(L)} limit{'s' * (len(L) > 1)}" if (L := old.get("limits") or []) else ""))
    (pd / "optimize" / "size.json").unlink(missing_ok=True); return con.start_solve(pd.name, {}, job="size")


def marks(pd):
    """The notes the AI pinned to faces on the user's screen (MCP mark_face): [{"face", "text", "at"}]."""
    try: L = json.loads((pd / ".mcp" / "marks.json").read_text(encoding="utf-8")); return L if isinstance(L, list) else []
    except (OSError, ValueError): return []


def mark(pd, face, text):
    """One note per face, the newest 12; an empty text takes it away."""
    L = [x for x in marks(pd) if x.get("face") != face] + ([{"face": face, "text": text[:300], "at": time.time()}] if text else [])
    f = pd / ".mcp" / "marks.json"; f.parent.mkdir(exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(json.dumps(L[-12:]), encoding="utf-8"); os.replace(t, f)


def tried(con, pd, body):
    """The quick result with other values of some dimensions, for the chart over one size. Solved beside the part: nothing of it is kept and the page's surface stays."""
    P = numbers(body); not_busy(con, pd); stressed(con, pd); dims.check(pd, P)
    r = live.request({"part": pd, "params": P, "viz": False, "drag": True, "quiet": True, "nodes": live.QUICK_NODES, "refine": live.FINE_NODES}); lv = r.get("refined") or r.get("level") or {}
    bad = flags.void(lv); return {"params": P, **({"sf": None} if bad else live.lowest(lv, pd)), "mass_kg": lv.get("mass_kg"), **({"error": dims.trouble(pd, P, r["error"])} if r["rc"] else {"error": flags.words(bad)} if bad else {})}


# ---------------------------------------------------------------- dragging and solving
def drag(con, pd, body):
    """One value of a drag. It is solved in a side folder: the part, its files and its log change on the release (POST dims).
    A value that came before the release and is only read through after it is dropped: it would leave the part marked as dragged, which no refined result follows."""
    at = time.perf_counter()
    if body.get("cancel"):
        if end_drag(pd): refresh(con, pd, None)
        return {"dragging": []}
    P = numbers(body); not_busy(con, pd); dims.check(pd, P)
    how = views.update(pd); go = how["update"] == "live" and solvable(con, pd)
    with _CV:
        if at < _ENDED.get(str(pd), 0): return {"dragging": [], **how}
        if (events._read(pd / events.PAGE) or {}).get("drag") != list(P): events._write(pd / events.PAGE, {"drag": list(P)})
        old = _put(pd, {"drag": True, "params": P}) if go else None
    _overtaken(pd, old)
    return {"dragging": list(P), **how}


def end_drag(pd):
    """Takes the drag's mark and its waiting value away; True when there was a drag."""
    with _CV:
        _ENDED[str(pd)] = time.perf_counter(); d = events._read(pd / events.PAGE); was = bool(isinstance(d, dict) and d.get("drag"))
        if was: events._write(pd / events.PAGE, {})
        if _WAIT.get(str(pd), {}).get("drag"): del _WAIT[str(pd)]
    return was


def _no_face(r):
    if r.get("suppressed") or r.get("coupling") or r.get("cyl") or r.get("type") in ("remote", "centrifugal", "gravity", "move", "base_accel") or r.get("type") == "heat_power" and r.get("body"): return False
    g = r.get("region"); return g is None or isinstance(g, dict) and "faces" in g and not g["faces"]


def solvable(con, pd):
    """The part has all a live result needs: a material, for stress a support and a load, and every row on the screen is finished. An unfinished setup is waited for, not solved: the numbers would belong to another one."""
    s = con.rj(pd / "setup.json") if (pd / "setup.json").is_file() and not con.is_frame(pd) else None
    if not isinstance(s, dict) or views.update(pd)["update"] == "check" or contract.no_material(s) or contract.unfinished(s) or contract.material_gaps(s): return False
    if s.get("analysis") == "modal" and any(isinstance(c, dict) and c.get("type") != "bonded" for c in s.get("connections") or []): return False  # a load has to close the joint first
    rows = lambda s, *ks: [r for x in [s, *(s.get("steps") or [])] if isinstance(x, dict) for k in ks for r in x.get(k) or [] if isinstance(r, dict)]
    if isinstance(ui := getattr(con, "ui_setup", lambda pd: None)(pd), dict) and any(_no_face(r) for r in rows(ui, "bcs", "loads")): return False  # setup.json leaves out a row that waits for its faces, the page shows it
    if assembly.undecided(pd, s): return False  # a STEP with several solids nobody has joined or chosen from: the page asks first
    if s.get("mating_parts") and s.get("analysis") != "thermal":
        try:
            if assembly.loose(s): return False  # a body that nothing holds or joins would float away
        except (KeyError, TypeError, AttributeError): return False  # a file nobody checked: Check says what is wrong with it
    an, bcs = s.get("analysis", "static"), [b for b in s.get("bcs") or [] if isinstance(b, dict)]
    if an == "thermal": return not contract.no_level(s)
    if an == "modal": return bool(bcs) or (s.get("modes") or 0) >= 7
    if an == "thermal_stress": return any("dofs" in b for b in bcs) and not contract.no_level(s)
    if an not in ("static", "buckle"): return True
    return bool(bcs) and (bool(rows(s, "loads")) or any(isinstance(c, dict) and c.get("type") == "bolt" for c in s.get("connections") or []))


def opened(con, pd):
    """A page opened the part: its live result is made when there is none or when the part changed after it."""
    import surface
    if not solvable(con, pd) or not any((pd / n).is_file() for n in ("cad/part.py", "cad/part.step", "inputs/part.step")) or con.progress_of(pd): return
    d = surface.read_header(pd / LIVE); at = max((x[0] / 1e9 for n in ("setup.json", "cad/params.json", "cad/part.py", "inputs/part.step") if (x := _stat(pd / n))), default=0)
    if not d or d.get("drag") or d.get("at", 0) < at: submit(pd, {"event": None, "refine": True})


def refresh(con, pd, e):
    """The part changed (event e, None after a dropped drag): its geometry and live result follow."""
    if solvable(con, pd): submit(pd, {"event": e, "refine": True})
    elif (pd / "cad" / "part.py").is_file() and (e is None or "params" in {**e["before"], **e["after"]} or "files" in {**e["before"], **e["after"]}): con.export_step(pd.name, e)


_FINER = {}  # {part dir: the last change that was refined this way}


def finer(con, pd):
    """The part stands at a change that was solved with the quick mesh only (an AI's update_part): solved again with the finer one, once per change."""
    import surface
    L = events.lines(pd); st = events._stacks(L)[1]; d = surface.read_header(pd / LIVE)
    if not st or not d or d.get("level") != "live" or d.get("drag") or d.get("analysis", "static") != "static" or _FINER.get(str(pd)) == st[-1] or not solvable(con, pd) or con.progress_of(pd): return
    _FINER[str(pd)] = st[-1]; submit(pd, {"finer": st[-1]})


def _refine(pd, eid):
    r = live.request({"part": pd, "viz": False, "refine": True}); lv = r.get("refined"); st = events._stacks(events.lines(pd))[1]
    if r["rc"] == 0 and r.get("sure", True) and lv and st and st[-1] == eid: events.result(pd, eid, {"ok": True, "level": "refined", **live.said(lv, pd)})
    return r if "room_for" in r or "halted" in r else {"rc": 0}  # the quick result stands when this one does not work out


def setup_saved(con, pd, e):
    """The console saved a setup (event e, None when nothing differs): solved again at once when a live page is open."""
    if e and _OPEN.get(str(pd), {}).get("keys"): refresh(con, pd, e)


_WAIT, _CV, _T = {}, threading.Condition(), []  # {part dir: its one waiting job; "at": not before this time}
_NOW = [None]  # the part dir whose job is being solved
_ENDED = {}  # {part dir: when its last drag ended}
_LEFT = set()  # the parts whose live update made room for their own check: made again when the check ends without a result
_TROUBLE = {}  # {part dir: [number, what went wrong]} of the last live update that gave no surface


def submit(pd, job): _overtaken(pd, _put(pd, job))


def _put(pd, job):
    """Makes this the part's waiting job. Returns the one it replaces. A solve that no change asked for (a page opened, a finer result) leaves a waiting one alone: that one reads the part as it stands too, and its change gets the numbers."""
    with _CV:
        old = _WAIT.get(str(pd))
        if old and not old.get("drag") and not job.get("drag") and not job.get("event"): return None
        _WAIT.pop(str(pd), None); _WAIT[str(pd)] = job; _CV.notify()
        if not _T or not _T[0].is_alive(): _T[:] = [threading.Thread(target=_solve, daemon=True)]; _T[0].start()
    return old


def _overtaken(pd, old):  # outside _CV: the log's lock can be held for seconds
    if old and old.get("event"): events.result(pd, old["event"]["id"], {"ok": None, "overtaken": True})


def _again(k, job, tried=True):
    """An update that failed on a fault waits for its second try, one that made room for another part's check (tried=False) for its first. A change or a drag that came meanwhile takes its place: it reads the part as it stands too."""
    with _CV:
        w = _WAIT.get(k); new = bool(w and (w.get("event") or w.get("drag")))
        if not new: _WAIT[k] = {**job, **({"again": True} if tried else {}), "at": time.monotonic() + AGAIN_S}
    if new: threading.Thread(target=_overtaken, args=(k, job), daemon=True).start()  # the log can be locked, or the part gone: the solving goes on


def halt(pd):
    """The user stops this part's quick solve, the one under way and the one that waits. Its change stays; the next one, or a check, solves the part again."""
    k = str(pd)
    with _CV:
        old = _WAIT.pop(k, None); runs = _NOW[0] == k
        if runs: live.HALT.add(os.path.abspath(k))
    _overtaken(pd, old)
    if old or runs: _TROUBLE[k] = [_TROUBLE.get(k, [0])[0] + 1, {"stopped": True}]
    return {"stopped": bool(old or runs)}


def _solve():
    while True:
        with _CV:
            while not (due := [k for k, j in _WAIT.items() if j.get("at", 0) <= time.monotonic()]): _CV.wait(max(0.0, min(j["at"] for j in _WAIT.values()) - time.monotonic()) if _WAIT else None)
            k = _NOW[0] = due[0]; job = _WAIT.pop(k); live.HALT.discard(os.path.abspath(k))
        try: r = live.request({"part": k, "viz": False, "drag": True, "params": job["params"]}) if job.get("drag") else _refine(k, job["finer"]) if job.get("finer") else live.run_change(k, job.get("event"), refine=True, last=bool(job.get("again")))
        except Exception as ex: r = {"rc": 2, "error": repr(ex)}
        new = job.get("params") or ((job.get("event") or {}).get("after") or {}).get("params")
        if r.get("halted"): _NOW[0] = None; live.wake(True); continue  # halt() has told the page
        if "room_for" in r:  # a check waited for the engine: this part's own one gives the numbers, after another part's the update comes again
            if job.get("drag"): pass
            elif os.path.abspath(k) == r["room_for"]: _LEFT.add(k); threading.Thread(target=_overtaken, args=(k, job), daemon=True).start()
            else: _again(k, job, False)
            _NOW[0] = None; continue
        if r["rc"] not in (0, 5) and not r.get("late") and not job.get("drag") and not job.get("again"): _again(k, job); _NOW[0] = None; continue
        if r["rc"]: _TROUBLE[k] = [_TROUBLE.get(k, [0])[0] + 1, {"error": dims.trouble(k, new, r["error"]), "drag": bool(job.get("drag")), "params": new, **({"again": True} if job.get("again") else {})}]
        _NOW[0] = None


# ---------------------------------------------------------------- the surface
def checked(con, pd, aside=None):
    """The last full run's level when it belongs to the part as it stands now: {"level": "checked", "version"}, else None."""
    f = (aside or pd) / "results.json"
    if not (con.is_frame(pd) or ((aside or pd) / "viz" / "fine.json").is_file()) or not current(con, pd, aside): return None
    return {"level": "checked", "version": int(f.stat().st_mtime * 1000)}


_SHAPE = threading.Lock()


def shape(con, pd, name):
    """The shape of one mating part as a drawing file without results, so its faces can be picked before anything is solved. Drawn once for each STEP file."""
    S = con.rj(pd / "setup.json"); mp = next((m for m in (S.get("mating_parts") if isinstance(S, dict) else None) or [] if isinstance(m, dict) and m.get("name") == name), {"step": f"inputs/{name}.step"})  # uploaded a moment ago, not in the setup yet
    src = (pd / str(mp.get("step"))).resolve()
    if not src.is_relative_to(pd.resolve()) or not src.is_file(): return 404, {"error": "The setup has no such part."}
    out = estimate.shape_file(pd, src); size = out.with_suffix(".size")
    with _SHAPE:
        if not out.is_file() or not size.is_file():
            try: r = subprocess.run([sys.executable, "-m", "engine", str(pd.resolve()), "shape", src.relative_to(pd.resolve()).as_posix(), out.relative_to(pd).as_posix()], cwd=con.APP_DIR, capture_output=True, text=True, timeout=120); bad = (r.stdout + r.stderr)[-300:] if r.returncode else ""
            except subprocess.TimeoutExpired: bad = "timeout"
            if bad or not out.is_file(): con.log("shape of a mating part failed", pd.name, name, bad); return 422, {"error": f"The STEP file of {name} could not be drawn. Export it again as one solid."}
    return 200, {**con.rj(out), **con.rj(size, {})}


def surface_block(h, pd, con, q):
    import surface
    try:
        if q.get("level") == "checked":
            with events.locked(pd):  # a check that starts or ends moves the result under this lock
                aside = None if (pd / "results.json").exists() else jobs.aside(pd)  # a check began after the page was told of this result: it stays the part's result until the check has its own
                head = checked(con, pd, aside); d = head and con.rj((aside or pd) / "viz" / "fine.json")
            if not d: raise FileNotFoundError
            P, S, T, F, topo = surface.of_viz(d); b = surface.pack({**head, "topology": topo}, P, S, T, F)
        elif "event" in q: b = (pd / LIVE).with_name("steps").joinpath(f"{int(q['event'])}.bin").read_bytes()  # an older step, for Compare
        else: b = (pd / LIVE).read_bytes()
    except (OSError, ValueError): return h.send(404, {"error": "This part has no such result yet."})
    if surface.header(b)[0]["topology"] == q.get("topology"): b = surface.without_structure(b)
    h.send(200, b, "application/octet-stream")


# ---------------------------------------------------------------- the stream
_OPEN, _OL = {}, threading.Lock()  # {part dir: {"keys": the open pages' keys, "lock": the open .mcp/page.lock}}


def clicked(h, pd, body):
    """True for a POST from the part's open page: it has the page's Origin and the key the page got on its event stream (docs/terminal-security.md says what this does not stop)."""
    with _OL: keys = set(_OPEN.get(str(pd), {}).get("keys", ()))
    return bool(h.headers.get("Origin")) and isinstance(body, dict) and body.get("page") in keys


@contextmanager
def page(pd):
    """A page that listens. While one does, this server holds the part's page lock, which is how every other process knows (events.page_open)."""
    key = secrets.token_hex(16); k = str(pd)
    with _OL: o = _OPEN.setdefault(k, {"keys": set(), "lock": None}); first = not o["keys"]; o["keys"].add(key)
    if first: end_drag(pd)  # a drag that a lost connection cut off
    hold(pd)
    try: yield key
    finally:
        with _OL:
            o["keys"].discard(key); last = not o["keys"]
            if last and o["lock"]: o["lock"].close(); o["lock"] = None
        if last and pd.is_dir(): end_drag(pd)


def hold(pd):
    if _OPEN[str(pd)]["lock"]: return  # held already: no waiting for a writer that keeps the part for seconds (cadlink.place)
    with events.locked(pd), _OL:
        o = _OPEN[str(pd)]
        if o["lock"] or not o["keys"]: return
        f = oskit.open_lock(pd / events.PAGE_LOCK)
        if oskit.try_lock(f): o["lock"] = f
        else: f.close()  # another console on the same parts folder has the page open


def state(pd):
    L = events.lines(pd); st = events._stacks(L)[1]; e = next((x for x in L if st and x["id"] == st[-1]), None)
    return {"last_id": L[-1]["id"] if L else 0, "paused": events.paused(pd), "locks": events.locks(pd), "pending": events.pending(pd), **views.update(pd), "undo": e and {"id": e["id"], "what": e["what"]}}


SLOW_S, OVER = 50, 2  # nothing is said before SLOW_S; a check past OVER times its longest forecast says so
_FORECAST = {}  # part folder -> (start of its run, the longest forecast in seconds or None, the forecast in words, the seconds the page counts down from: none where the forecast is only a lower end, neither for a guess): made once, while the setup is still the one that runs


_PACE = {}  # part folder -> (start of its run, [(seconds, percent)] at each new percent)
STEADY, GREW = 12, 6  # the pace is told after so many seconds and percent of the solve


def left(pd, p):
    """Seconds the check still takes at the pace of its solve so far, or None while that says nothing: before the coarser mesh is done (the finer one goes at another pace), too early, or in a later round, which the percent does not count."""
    at, s, pct = p.get("started"), p.get("elapsed_s") or 0, p.get("pct") or 0
    if _PACE.get(str(pd), (None,))[0] != at: _PACE[str(pd)] = (at, [])
    seen = _PACE[str(pd)][1]
    if p.get("phase") != "solve" or p.get("first") is None or ((p.get("pass") or {}).get("n") or 1) > 1: return None
    if not seen or pct > seen[-1][1]: seen.append((s, pct))
    s0, p0 = next((x for x in reversed(seen) if pct - x[1] >= GREW and s - x[0] >= STEADY), (None, None))  # the newest stretch that is long enough: the last part of a contact goes slower than the first
    return None if s0 is None else max(1, round((95 - pct) * (s - s0) / (pct - p0)))


def slow(con, pd, p):
    """What the page says about a check that gets nowhere or takes far longer than forecast, and what to change; None while all is as expected."""
    s, at = p.get("elapsed_s") or 0, p.get("started")
    if p.get("phase") == "queued" or (con.solve_state(pd) or {}).get("mode", "full") != "full": return None
    if _FORECAST.get(str(pd), (None,))[0] != at:
        f, e = (con.solve_state(pd) or {}).get("finer_s"), estimate.forecast(pd) or {}
        _FORECAST[str(pd)] = (at, f, f"at least {estimate.words(f)}", None) if f else (at, e.get("most_s"), e.get("say") if e.get("timed") else None, e.get("most_s"))
    if s < SLOW_S: return None
    S, tries = con.rj(pd / "setup.json") or {}, 0  # tries: failed ones of a mesh that has no finished increment yet
    if p.get("phase") == "solve" and estimate.contact(S):
        import nonlinear  # lazy: numpy and the solver's reader, which the window's first answer does not wait for
        for t in ("coarse", "fine"):
            d = pd / "fea" / t
            try: I = nonlinear.increments((d / "job.sta").read_text(encoding="utf-8", errors="replace"), [1.0]) if (d / "job.inp").stat().st_mtime >= (at or 0) - 1 else None
            except OSError: continue
            if I and not any(i["increments"] for i in I.values()): tries = max(tries, sum(i["cutbacks"] for i in I.values()))
    if tries > 1:  # one is normal, and a big joint may only be slow
        rubs = any(c.get("type") == "contact" and c.get("friction") for c in S.get("connections") or [])
        return f"The contact does not settle: {tries} failed tries, no result yet. Stop the check, then " + ("set friction to 0 or a larger element size." if rubs else "set a larger element size.") + " A bond also settles, but use it only where the parts cannot slide."
    most = _FORECAST[str(pd)][1]
    if most and s > OVER * most: return f"Longer than forecast: {estimate.words(s)} so far, about {estimate.words(most)} expected. Let it run, or stop it and set a larger element size."
    return None


def ahead(con, pd):
    """The check of another part that holds the solver while this one waits: {"title", "left": the seconds it still takes, or None}. None when no part of this Ratchet holds it."""
    n = con.queue_info().get("part"); o = con.PARTS / n if n and n != pd.name else None; p = con.progress_of(o) if o else None
    if not p: return None
    s = left(o, p)
    if s is None:
        k, at = f"ahead {o}", p.get("started")
        if _PACE.get(k, (None,))[0] != at: _PACE[k] = (at, (estimate.forecast(o) or {}).get("most_s") if (con.solve_state(o) or {}).get("mode", "full") == "full" else None)
        s = _PACE[k][1] - (p.get("elapsed_s") or 0) if _PACE[k][1] else None
    return {"title": con.title_of(o.name, con.rj(o / "brief.json")), "left": round(s) if s and s > 0 else None}


def check(con, pd):
    """The full run of this part for the stream: how far it is while it runs, else idle. "stamp" changes when a run ends."""
    p = con.progress_of(pd)
    if p: return {"slow": slow(con, pd, p), "left": left(pd, p), "first": p.get("first"), "ahead": ahead(con, pd) if p.get("phase") == "queued" else None, "state": "queued" if p.get("phase") == "queued" else "running", "phase": p.get("phase"), "label": p.get("label"), **({"expect": e[2], "most": e[3]} if (e := _FORECAST.get(str(pd)) if (con.solve_state(pd) or {}).get("mode", "full") == "full" and p.get("phase") != "queued" else None) and (e[2] or e[3]) else {}), "share": (p.get("pct") or 0) / 100, "seconds": p.get("elapsed_s"), "pass": p.get("pass")}
    return {"state": "idle", "stamp": [_stat(pd / n) for n in (".console/solve.json", ".mcp/rc", "results.json")]}


def solids(con, pd):
    """What the page says about a STEP with several solids (assembly.choice), None for one solid."""
    A = assembly.load(pd) if (pd / "cad" / "assembly.json").is_file() and not con.is_frame(pd) else None
    return assembly.choice(A, con.rj(pd / "setup.json")) if A else None


def settle_solids(pd, body):
    """POST /solids {"setup", "only": a solid's number or nothing, "joins": {"1-2": "contact" or "bonded"}, "leave": [solids the model does without]}: that setup after the choice, for the page to save as one step. Writes nothing."""
    A, S, k, J = assembly.load(pd), body.get("setup"), body.get("only"), body.get("joins") or {}; out = body.get("leave") or []
    if not A or not assembly.choice(A): return 409, {"error": "This part is one solid."}
    if not isinstance(S, dict) or k is not None and type(k) is not int: return 400, {"error": "setup must be an object, and only the number of a solid"}
    if not isinstance(J, dict) or not set(map(str, J.values())) <= {"contact", "bonded"}: return 400, {"error": "joins says contact or bonded for each pair"}
    if not isinstance(out, list) or any(type(x) is not int for x in out): return 400, {"error": "leave is a list of solids by their numbers"}
    try: s, said = assembly.settle(S, A, k, J, out)
    except assembly.AssemblyError as ex: return 409, {"error": str(ex)}
    return 200, {"setup": s, "said": said}


def lost_faces(con, pd):
    """The loads, supports and connections of the setup that name a face the part no longer has: {id, name, faces, at, text} each. `at`: where the face was."""
    S, F = con.rj(pd / "setup.json"), con.rj(pd / "cad" / "faces.json")
    if not isinstance(S, dict) or not F: return []
    import areas, facematch
    have, why = {f["id"] for f in F}, (con.rj(pd / "cad" / "facemap.json") or {}).get("lost") or {}; out = []
    rows = [(f"bc/{i}", b, "support") for i, b in enumerate(S.get("bcs") or [])] + [(f"load/{i}", x, "load") for i, x in enumerate(S.get("loads") or [])]
    rows += [(f"step/{j}/load/{i}", x, "load") for j, t in enumerate(S.get("steps") or []) for i, x in enumerate(t.get("loads") or [])] + [(f"conn/{i}", c, "connection") for i, c in enumerate(S.get("connections") or [])]
    same = [{"name": m.get("name"), "step": m.get("step")} for m in S.get("mating_parts") or [] if isinstance(m, dict)]  # says whose face ids are the part's own
    apart = {areas.key(x["was"]): x for x in areas.of(pd, S) if x["why"]}  # circles and boxes whose place on the new shape nobody can tell
    for i, r, kind in rows:
        ends = {k: (S.get("regions") or {}).get(r[k]) if isinstance(r.get(k), str) else r.get(k) for k in ("region", "a", "b", "head", "thread")}
        for key, v in ends.items():
            if isinstance(v, dict) and (x := apart.pop(areas.key(v), None)): out.append({"id": i, "key": "scope" if key == "region" else key, "kind": kind, "name": r.get("name") or (r[key] if isinstance(r.get(key), str) else kind), "faces": [areas.read({}, v)[0]], "at": None, "area": v, "text": areas.lost(x)}); continue
            if not (bad := sorted(facematch.face_refs({"at": v, "mating_parts": same}) - have)): continue
            m = re.search(r"at \[([-\d., e+]+)\] mm", str(why.get(str(bad[0])) or ""))
            out.append({"id": i, "key": "scope" if key == "region" else key, "kind": kind, "name": r.get("name") or (r[key] if isinstance(r.get(key), str) else kind), "faces": bad, "at": [float(x) for x in m[1].split(",")] if m else None,
                        "text": f"The shape changed and this {kind} lost its face. Pick another face or remove the {kind}; checks wait until then."})
    return out + [{"id": None, "key": None, "kind": "support", "name": "Region", "faces": [areas.read({}, x["was"])[0]], "at": None, "area": x["was"], "text": areas.lost(x)} for x in apart.values()]


def files_stamp(pd):
    """Changes when one of the part's own files does (its logs and the live worker's folder left out), so the page knows when to read the part again."""
    out = []
    try:
        for x in os.scandir(pd):
            if x.name not in (".mcp", events.LOG, "log.jsonl", "fea", "solve.out"): out.append((x.name, x.stat().st_mtime_ns))
    except OSError: pass
    return sorted(out), _stat(pd / ".console" / "solve.json"), _stat(pd / ".console" / "dfm-run.json"), _stat(pd / ".mcp" / "job.json"), _stat(pd / ".mcp" / "rc")


def stamp(pd):
    """files_stamp in a few letters: the page compares it with the one its last reading of the part came with, and reads again only when they differ."""
    return hashlib.sha1(repr(files_stamp(pd)).encode()).hexdigest()[:16]


def _stat(f):
    try: s = os.stat(f); return s.st_mtime_ns, s.st_size
    except OSError: return None


def gone(sock):
    """Waits one tick; True when the page closed the connection."""
    if not select.select([sock], [], [], TICK_S)[0]: return False
    try: return not sock.recv(4096)  # an event stream's client sends nothing more
    except OSError: return True


def stream(h, pd, con, q):
    """Server-sent events until the page goes: hello, then every line of the log after the last one the page has (Last-Event-ID, or ?since=), and what is live."""
    try: since = int(h.headers.get("Last-Event-ID") or q.get("since") or 0)
    except ValueError: since = 0
    h.sent = True; h.close_connection = True; h.send_response(200)
    for k, v in (("Content-Type", "text/event-stream; charset=utf-8"), ("Cache-Control", "no-store"), ("Content-Security-Policy", con.CSP), ("Referrer-Policy", "no-referrer"), ("X-Content-Type-Options", "nosniff")): h.send_header(k, v)
    h.end_headers()
    if h.command == "HEAD": return
    h.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    def put(kind, d, i=None): h.wfile.write((f"id: {i}\n" if i else "").encode() + f"event: {kind}\ndata: {json.dumps(con.json_safe(d), ensure_ascii=False)}\n\n".encode("utf-8"))
    log, files = pd / events.LOG, [pd / n for n in ("results.json", "setup.json", "cad/params.json", "cad/part.py", "inputs/part.step")]
    try:
        with page(pd) as key:
            import surface
            if since > events.last_id(pd): since = 0
            put("hello", {"page": key, "stamp": stamp(pd), **state(pd)}); seen = {"trouble": _TROUBLE.get(str(pd), [0])[0]}; ping = held = time.monotonic(); looked = quick = 0; opened(con, pd)
            while pd.is_dir():
                if (s := _stat(log)) != seen.get("log"):
                    seen["log"] = s; L = events.lines(pd, since)
                    for l in L: put("change", l, l["id"]); since = l["id"]
                    if L: put("state", state(pd)); quick = time.monotonic() if (L[-1].get("result") or {}).get("level") == "live" else 0
                if (s := _stat(pd / LIVE)) != seen.get("live"):
                    seen["live"] = s
                    if d := surface.read_header(pd / LIVE): put("live", {k: v for k, v in d.items() if k not in ("arrays", "units", "series")})
                if (s := [_stat(f) for f in files]) != seen.get("files"):
                    c = oskit.steady(checked, con, pd)
                    if _stat(log) == seen.get("log"):  # else a change was logged meanwhile (an Undo writes the files first): said before the result that belongs to it, or the page waits for a solve
                        seen["files"] = s
                        if c != seen.get("checked"): put("live", {**(c or {"level": "checked", "version": None}), "stamp": stamp(pd)})
                        seen["checked"] = c
                if (t := _TROUBLE.get(str(pd), [0])) and t[0] != seen["trouble"]: seen["trouble"] = t[0]; put("trouble", t[1])
                now = time.monotonic()
                if quick and now - quick > FINER_S and str(pd) not in (_NOW[0], live.serving()): quick = 0; finer(con, pd)  # an update under way may bring the finer numbers itself
                if (s := [_stat(pd / n) for n in (".mcp/progress.json", ".mcp/rc", ".console/solve.json")]) != seen.get("run"): seen["run"] = s; looked = 0  # a step of the check or its end: said now, not at the next look
                if now - looked > CHECK_S:
                    looked = now
                    with con.read_memo(): c = check(con, pd)  # only this look: the stamps after it must see every change
                    s = files_stamp(pd); a = _stat(pd / ".mcp" / "agent.json")
                    if c != seen.get("check"): seen["check"] = c; put("check", {**c, "stamp": stamp(pd)})
                    if c["state"] == "idle" and str(pd) in _LEFT and str(pd) != _NOW[0]:
                        _LEFT.discard(str(pd))
                        if not checked(con, pd): refresh(con, pd, None)
                    if s != seen.get("part"):
                        if "part" in seen: put("part", {})
                        seen["part"] = s
                    if a and a != seen.get("agent"): seen["agent"] = a; put("agent", con.rj(pd / ".mcp" / "agent.json") or {})
                if now - ping > PING_S: h.wfile.write(b": still here\n\n"); ping = now
                if now - held > 1: hold(pd); held = now
                if gone(h.connection): break
    except OSError: pass  # the page went


# ---------------------------------------------------------------- the example
def example(con):
    """A new part made from the rocker arm (live_stress/models/rocker_arm.py), with its dimensions and setup, ready to drag."""
    n = "rocker-arm" if not (con.PARTS / "rocker-arm").exists() else con.free_part_id("rocker-arm")
    code, r = con.create_part({"part": n, "title": "Rocker arm", "objective": "A suspension rocker arm to try the dimensions on", "material": "4130 steel", "sf_required": "1.5"}, [])
    if code >= 400: return code, r
    pd = con.PARTS / n; (pd / "cad").mkdir(exist_ok=True)
    (pd / "cad" / "part.py").write_bytes((EXAMPLES / "rocker_arm.py").read_bytes()); con.wj(pd / "setup.json", json.loads((EXAMPLES / "rocker_arm.setup.json").read_text(encoding="utf-8")))
    con.export_step(n); return 201, {"part": n}
