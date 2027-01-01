"""Results with more than one picture or other values than stress, for the page (CONTRACT.md, "Frames", "Curves" and "How a result updates"): mode shapes, load
steps, moments in time, frequencies; stress, temperature, plastic strain, contact pressure and the rest, on the surface of all bodies.

A set is one block of surface.py: the mesh once, then every value of every frame as an array of its own, so a request takes only what it shows. viz.main
leaves viz/<tag>.rlv beside its drawing files; for a result without one (an older run) it is made from the drawing files and kept in .mcp/frames/. The live
surface of an analysis other than static has the same form. Values are stored in 16 bits between the smallest and the largest of their array.

The module also holds the curves of a result (series), the surfaces of older steps (.mcp/steps, .mcp/checked) and whether an analysis is solved live."""
import json, math, os, re, shutil, threading, zipfile
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import parse_qs
import numpy as np
import events, oskit, surface

ROUTE = re.compile(r"/api/parts/([^/]+)/(frames|series)(?:/([A-Za-z0-9_-]+))?")
LIVE, STEPS, CHECKED, SPEED, MADE = ".mcp/live.bin", ".mcp/steps", ".mcp/checked", ".mcp/speed.json", ".mcp/frames"
MESH = ("positions", "triangles", "faces", "excluded", "excluded_move")
FIELDS = {"stress": ("Von Mises stress", "MPa"), "s1": ("Max principal stress", "MPa"), "sf": ("Static safety factor", ""), "move": ("Displacement", "mm"), "amplitude": ("Displacement, amplitude", "mm"), "T": ("Temperature", "°C"), "peeq": ("Plastic strain", ""), "contact": ("Contact pressure", "MPa"),
          "amag": ("Acceleration", "g"), "mises_worst": ("Von Mises stress, worst load case", "MPa"), "worst_case": ("Governing load case", ""), "fatigue_n": ("Fatigue safety factor", ""), "fdm_n": ("Layer safety factor", "")}
WHOLE = ("mises_worst", "worst_case", "fatigue_n", "fdm_n")  # one value for the whole history: the same in every frame, so stored once
NEW = {"mises": "stress", "umag": "move"}  # the drawing file's name: the name here
NONE = 65535  # "no value here" in a uint16 array
KEEP, KEEP_BYTES = 20, 1 << 30  # older steps kept, and the most the checked ones take together


# ---------------------------------------------------------------- the block
def small(v):
    """(what the header says of the array, uint16 values): v = lo + q (hi - lo) / 65534. Whole numbers come back exactly; a value that is not finite is NONE."""
    v = np.asarray(v, float).ravel(); ok = np.isfinite(v); lo, hi = (float(v[ok].min()), float(v[ok].max())) if ok.any() else (0.0, 0.0)
    if hi - lo <= 65534 and (v[ok] == np.floor(v[ok])).all(): hi = lo + 65534
    q = np.full(len(v), NONE, "<u2"); q[ok] = np.round((v[ok] - lo) / (hi - lo or 1) * 65534); return {"lo": lo, "hi": hi}, q


def moves(u):
    """(what the header says of the array, int16 x, y, z): displacement = q scale."""
    u = np.asarray(u, float).reshape(-1, 3); u = np.where(np.isfinite(u), u, 0.0)  # a place without a value does not move, and does not set the scale
    s = float(np.abs(u).max()) / 32767 if u.size else 0.0
    return {"scale": s}, np.round(u / s).astype("<i2") if s > 0 else np.zeros(u.shape, "<i2")


def values(b, name, frame=None):
    """One array of a block as numbers: float, NaN for no value (the page does the same)."""
    h, at = surface.header(b); a, i = next((a, i) for a, i in surface.slices(h, at) if a["name"] == name and a.get("frame") == frame)
    q = np.frombuffer(b, surface.TYPES[a["type"]], int(np.prod(a["shape"])), i).reshape(a["shape"])
    return q * a["scale"] if "scale" in a else np.where(q == NONE, np.nan, a["lo"] + q * ((a["hi"] - a["lo"]) / 65534)) if "lo" in a else q


def what(label):
    """What a frame is, from the name viz.py gives it: {"kind": time | frequency | mode | peak | step, "value", "unit"}."""
    if m := re.fullmatch(r"t=(\S+) s", label): return {"kind": "time", "value": float(m[1]), "unit": "s"}
    if m := re.fullmatch(r"f=(\S+) Hz", label): return {"kind": "frequency", "value": float(m[1]), "unit": "Hz"}
    if m := re.fullmatch(r"[Mm]ode (\d+)(?: \((bf|f) (\S+?)(?: Hz)?\))?", label): return {"kind": "mode", "mode": int(m[1]), "value": float(m[3]) if m[3] else None, "unit": "" if m[2] == "bf" else "Hz"}
    return {"kind": "peak" if label in ("RMS (1 sigma)", "combined peak") else "step", "value": None, "unit": ""}


def span(rs):
    rs = [r for r in rs if r and all(isinstance(x, (int, float)) and math.isfinite(x) for x in r)]; return [min(r[0] for r in rs), max(r[1] for r in rs)] if rs else None


def block(head, mesh, views, shown=0):
    """A set as bytes. mesh: (positions, triangles, face ids, topology, vertices left out of the stress verdict, those left out of the displacement).
    views, one per frame: {"id", "label", "fields": {name: a value per vertex}, "move": n x 3 or None, "ranges": {name: [min, max]}, and what else the page may say of it}."""
    P, T, F, topo, ex, exm = mesh; whole = [k for k in WHOLE if views and k in views[0]["fields"]]; A = [({"name": n}, np.asarray(a, t).reshape(s)) for n, a, t, s in (("positions", P, "<f4", (-1, 3)), ("triangles", T, "<u4", (-1, 3)), ("faces", F, "<i4", -1), ("excluded", ex, "<u4", -1), ("excluded_move", exm, "<u4", -1))]
    names = sorted({k for v in views for k in v["fields"]} | {"move" for v in views if v.get("move") is not None}, key=lambda k: list(FIELDS).index(k) if k in FIELDS else 99)
    def add(name, frame, d_a): A.append(({"name": name, "frame": frame, **d_a[0]}, d_a[1]))
    for k in whole: add(k, None, small(views[0]["fields"][k]))
    for i, v in enumerate(views):
        for k in names:
            if k == "move" and v.get("move") is not None: add(k, i, moves(v["move"]))
            elif k in v["fields"] and k not in whole: add(k, i, small(v["fields"][k]))
    shape = {v["id"] for v in views if what(v["label"])["kind"] == "mode"}  # a mode shape has a form and no size: its largest movement is 1
    return surface.join({**head, "topology": topo, "units": "mm", "fields": [{"name": k, "label": FIELDS.get(k, (k, ""))[0], "unit": "" if k == "move" and len(shape) == len(views) else FIELDS.get(k, (k, ""))[1], "range": span([v["ranges"].get(k) for v in views if k != "move" or v["id"] not in shape or len(shape) == len(views)]), "whole": k in whole} for k in names],
                         "frames": [{"id": v["id"], "label": v["label"], **what(v["label"]), **{k: x for k, x in v.items() if k not in ("id", "label", "fields", "move")}} for v in views], "shown": shown}, A)


# ---------------------------------------------------------------- a set from the drawing files
def renamed(d): return {NEW.get(k, k): v for k, v in (d or {}).items() if k not in ("ux", "uy", "uz")}


def view(d):
    F = d["fields"]; steps = {s["id"]: s["label"] for s in d.get("steps") or []}; label = steps.get(d["tag"]) or d.get("step") or (f"Mode {d['mode']}" if d.get("mode") else ""); r = renamed(d.get("ranges"))
    swing = {"amplitude": F["umag"]} if what(label)["kind"] == "frequency" and "umag" in F else {}  # under a swinging load move is one instant: a point out of step with the rest reaches its largest movement at another
    return {"id": d["tag"], "label": label, "fields": {**{NEW.get(k, k): v for k, v in F.items() if k not in ("ux", "uy", "uz", "umag")}, **swing},
            "move": np.column_stack([F["ux"], F["uy"], F["uz"]]) if "ux" in F else None, "ranges": {**r, **({"amplitude": r["move"]} if swing and "move" in r else {})}, "extremes": renamed(d.get("extremes")), **{k: d[k] for k in ("spread", "parts") if k in d}}


def stamp(f): s = os.stat(f); return [s.st_mtime_ns, s.st_size]


def make(pd, tag, views, contact=None, at=None):
    """The set of one level. views: its drawing files as viz.main writes them, the governing one first; contact: {frame label: contact pressure per vertex}."""
    d = views[0]; P, _, T, fid, topo = surface.of_viz(d); order = [s["id"] for s in d.get("steps") or []]; V = sorted((view(x) for x in views), key=lambda v: order.index(v["id"]) if v["id"] in order else -1)
    for v in V:
        p = (contact or {}).get(v["label"], next(iter(contact.values())) if contact and len(contact) == len(V) == 1 else None)  # a result with one frame has no name for it
        if p is not None: v["fields"]["contact"] = p; v["ranges"]["contact"] = [0.0, float(np.nanmax(p)) if np.isfinite(p).any() else 0.0]
    f = Path(at or pd) / "viz" / f"{tag}.json"; s = stamp(f)
    try: an = json.loads((Path(pd) / "setup.json").read_text(encoding="utf-8")).get("analysis", "static")
    except (OSError, ValueError): an = None
    return block({"level": "checked" if tag == "fine" else tag, "tag": tag, "analysis": an, "version": s[0] // 10 ** 6, "of": s, "bodies": d.get("bodies") or ["PART"], **({"cases": d["cases"]} if d.get("cases") else {})},
                 (P, T, fid, topo, d.get("excluded") or [], d.get("excluded_umag") or []), V, next(i for i, v in enumerate(V) if v["id"] == tag))


def save(pd, tag, views, contact=None): surface.put(str(Path(pd) / "viz" / f"{tag}.rlv"), make(pd, tag, views, contact))


def contact_pressure(cx, dat, steps):
    """{step: (nodes, MPa)} on the faces that touch, from the contact pressures the solver printed; a face's corners take the mean of the midside nodes beside them, which carry the pressure."""
    import connections
    out, I = {}, [it for it in cx.items if it["type"] == "contact"]
    for k, sn in enumerate(steps, 1):
        b = [d for t, d in dat.get(("cstr", ""), []) if k - 1 < t <= k + 1e-9]; n, p = [], []
        for it in I:
            m = connections.pressures(it, b[-1] if b else {}); n += [it["mids"].ravel(), it["corners"].ravel()]; p += [m.ravel(), ((m + np.roll(m, 1, axis=1)) / 2).ravel()]  # corner i lies between midsides i-1 and i
        if n: u, inv = np.unique(np.concatenate(n), return_inverse=True); out[sn] = (u, np.bincount(inv.ravel(), np.concatenate(p)) / np.bincount(inv.ravel()))
    return out


def on_vertices(contact, blend, n):
    """The same on the drawn surface, NaN off the faces that touch. blend: viz.main's step from the values of all nodes to its vertices."""
    out = {}
    for k, (i, p) in (contact or {}).items(): has, v = np.zeros(n), np.zeros(n); has[i] = 1; v[i] = p; w = blend(has); out[k] = np.where(w > 0.5, blend(v) / np.maximum(w, 0.5), np.nan)
    return out


_MAKING = threading.Lock()


def path(pd, tag, at=None):
    """The set file of a level that fits its drawing file, made when there is none; None without a drawing. at: where the result stands when a check set it aside (jobs.aside)."""
    pd = Path(pd); at = at or pd; j = at / "viz" / f"{tag}.json"; made = pd / MADE / f"{tag}.rlv"
    fits = lambda f: f if (surface.read_header(f) or {}).get("of") == stamp(j) else None
    if not j.is_file(): return None
    with _MAKING:
        if f := fits(at / "viz" / f"{tag}.rlv") or fits(made): return f
        read = lambda f: json.loads(f.read_text(encoding="utf-8")); d = read(j)
        if not d.get("fields"): return None  # a picture of the CAD or the mesh alone
        more = [at / "viz" / f"{s['id']}.json" for s in d.get("steps") or [] if s["id"] != tag]
        surface.put(str(made), make(pd, tag, [d, *(read(f) for f in more if f.is_file())], at=at)); return made


def part(f, q):
    """The bytes for a request: ?frames= (numbers, or all; without it the governing one), ?fields= (names; without it all), ?topology= and ?version= of what the page holds."""
    with open(f, "rb") as h:
        b = h.read(8); n = int.from_bytes(b[4:8], "little"); head = json.loads(h.read(n)); N = len(head["frames"])
        want = range(N) if q.get("frames") == "all" else [int(x) for x in q["frames"].split(",")] if q.get("frames") else [head["shown"]]; names = q["fields"].split(",") if q.get("fields") else [x["name"] for x in head["fields"]]
        if any(not 0 <= i < N for i in want) or set(names) - {x["name"] for x in head["fields"]}: raise ValueError(f"This result has frames 0 to {N - 1} with {', '.join(x['name'] for x in head['fields'])}.")
        held = MESH if q.get("version") == str(head["version"]) else ("triangles", "faces") if q.get("topology") == head["topology"] else (); A = []
        for a, at in surface.slices(head, 8 + n):
            if a["name"] in MESH and a["name"] not in held or a["name"] in names and (a["frame"] is None or a["frame"] in want): h.seek(at); A.append((a, h.read(surface.length(a))))
    return surface.join(head, A)


# ---------------------------------------------------------------- the live surface of the other analyses
def level(v, lv):
    """(mesh, views, governing frame) of a level solved live, for block(). v: what the engine hands to the drawing (mesh, surface, setup, result blocks), lv: its numbers."""
    import connections, thermal
    from viz import mises
    su, B = v["setup"], v["frd"]; an = su.get("analysis", "static"); ids, xyz, el, bodies = v["mesh"]; used, tri, fid, topo = surface.structure(ids, xyz, el, bodies, v["surf"]); nodes = ids[used]; skip = np.isin(nodes, v["excluded"]); V = []
    def at(b, k): o = np.argsort(b[:, 0]); r = o[np.minimum(np.searchsorted(b[o, 0], nodes), len(o) - 1)]; return np.where((b[r, 0] == nodes)[:, None], b[r, 1:1 + k], np.nan)
    def rng(a, m): a = a[m & np.isfinite(a)] if (m & np.isfinite(a)).any() else a[np.isfinite(a)]; return [float(a.min()), float(a.max())] if a.size else None
    full = np.ones(len(nodes), bool)
    if an in ("modal", "buckle"):
        k0, n = ("bf", su["buckle"]) if an == "buckle" else ("f", su["modes"])
        for k, d in enumerate(v.get("shapes") or B["DISP"][-n:], 1):  # a buckling run solves more modes than were asked for, and the last ones are the highest
            m = np.linalg.norm(d[:, 1:4], axis=1); top = float(m[np.isfinite(m)].max(initial=0.0))
            if top > 0: V.append({"id": f"mode-{k}", "label": f"Mode {k} ({k0} {lv['probes'][f'{k0}{k}']:.{4 if an == 'buckle' else 5}g}{'' if an == 'buckle' else ' Hz'})", "fields": {}, "move": at(d, 3) / top, "ranges": {"move": [0.0, 1.0]}})
        return (xyz[used], tri, fid, topo, np.flatnonzero(skip), []), V, 0
    names = thermal.frame_names(su) if an in thermal.ANALYSES else connections.step_names(su) or ["static"]; D, S, T = (B.get(k, []) for k in ("DISP", "STRESS", "NDTEMP")); n = len(names); top = []
    for k in range(n):
        vm = mises(at(S[k], 6)) if S else None; t = at(T[k], 1)[:, 0] if T and an in thermal.ANALYSES else None; u = at(D[k], 3) if D else None
        F = {**({"stress": vm} if S else {}), **({"T": t} if t is not None else {})}; R = {**{x: rng(a, ~skip) for x, a in F.items()}, **({"move": rng(np.linalg.norm(u, axis=1), ~skip)} if D else {})}
        V.append({"id": f"frame-{k}", "label": names[k] if n > 1 else "", "fields": F, "move": u, "ranges": R}); top.append((R.get("stress") or R.get("T") or R.get("move") or [0.0, 0.0])[1])
    g = int(np.argmax(top)); keep = sorted({g, *(round(i * (n - 1) / (thermal.SHOWN - 1)) for i in range(thermal.SHOWN))})  # as the drawing: at most thermal.SHOWN result times and the governing one
    return (xyz[used], tri, fid, topo, np.flatnonzero(skip), []), [V[k] for k in keep], keep.index(g)


# ---------------------------------------------------------------- live, on release or on a check
LIVE_S = 1.5  # an answer that comes sooner keeps up with a dragged value
RELEASE = ("modal", "buckle", "thermal", "thermal_stress")  # and static with fatigue: solved after each change, during a drag too when this part's answers take under LIVE_S


def nonlinear(su): return any((su.get("nonlinear") or {}).get(k) for k in ("plasticity", "large_deflection")) or any((m or {}).get("hyperelastic") for m in (su.get("material"), *(p.get("material") for p in su.get("mating_parts") or [])) if isinstance(m, dict))


def kind(su): return su.get("analysis", "static") + ("+fatigue" if su.get("fatigue") else "")


def update(pd):
    """How the numbers of this part follow a change: {"update": "live" (while a value is dragged), "release" or "check" (only a full run), "answer_s": what its answers take: the middle one of the last three, so one slow answer changes nothing}."""
    su = events._read(Path(pd) / "setup.json"); k = kind(su) if isinstance(su, dict) else None; t = (events._read(Path(pd) / SPEED) or {}).get(k); s = sorted(t)[len(t) // 2] if t else None
    if k is None or nonlinear(su) or su.get("preload") or su.get("analysis", "static") not in ("static", *RELEASE): return {"update": "check", "answer_s": None}
    if k == "static": return {"update": "live", "answer_s": s}
    return {"update": "live" if s is not None and s <= LIVE_S else "release", "answer_s": s}


def took(pd, su, s):
    f = Path(pd) / SPEED; d = events._read(f) or {}; events._write(f, {**d, kind(su): [*d.get(kind(su), [])[-2:], round(s, 3)]})


# ---------------------------------------------------------------- older steps
def step_id(pd, eid):
    """The step of the history the part stood at after event `eid` (0: the start)."""
    at = events._stacks(events.lines(pd))[0]; st = at[max((i for i in at if i <= eid), default=0)]; return st[-1] if st else 0


def prune(d, most=None):
    steps, size = set(), 0
    for f in sorted(d.iterdir(), key=lambda x: -x.stat().st_mtime_ns):
        if f.suffix != ".json": steps.add(f.stem)
        size += f.stat().st_size
        if len(steps) > KEEP or most and size > most and len(steps) > 1: oskit.patient(f.unlink, True)


def keep_live(pd, eid):
    """A released change was solved: its surface stays under its step, byte for byte what the page shows."""
    d = Path(pd) / STEPS; d.mkdir(parents=True, exist_ok=True); shutil.copyfile(Path(pd) / LIVE, d / f"{step_id(pd, eid)}.bin"); prune(d)


def keep_checked(pd):
    """A full run ended with a result: its set, its numbers and the setup it solved stay under the step the part stands at."""
    pd = Path(pd); d = pd / CHECKED; f = path(pd, "fine")
    import contract, jobs
    if (ran := events._read(contract.ran_setup(pd))) and ran != events._read(pd / "setup.json"): raise ValueError("the setup was changed while it ran")  # the step the part stands at now is not the one these numbers are of
    d.mkdir(parents=True, exist_ok=True); n = step_id(pd, events.last_id(pd))
    more = [g for g in jobs.result_files(pd) if g.is_file() and g.suffix != ".rlv" and g.name != "results.json"]
    r = {"results": events._read(pd / "results.json"), "setup": events._read(pd / "setup.json"), "files": {g.relative_to(pd).as_posix(): g.stat().st_mtime_ns for g in more}}  # the set fits its drawing file by that file's time
    z, new = d / f"{n}.zip", d / f"{n}.new"
    if z.is_file() and events._read(d / f"{n}.json") == r and (d / f"{n}.rlv").is_file() == bool(f): return  # the run kept it; the page asks once more when the process has ended
    for x in d.glob("*.new"): oskit.patient(x.unlink, True)  # of a run that was cut while it wrote
    with zipfile.ZipFile(new, "w") as o:  # not compressed: that took 0.5 s of every check at 117,000 nodes, and prune bounds the folder
        for g in more: o.write(g, g.relative_to(pd).as_posix())
    for x in (".json", ".rlv"): oskit.patient((d / f"{n}{x}").unlink, True)  # without its numbers a step does not count, so a run that is cut here leaves no mix of two results
    oskit.patient(os.replace, new, z)
    if f:
        try: os.link(f, d / f"{n}.rlv")  # a set is replaced by a new file, never written into, so a second name costs no disk space
        except OSError: shutil.copyfile(f, d / f"{n}.rlv")
        os.utime(d / f"{n}.rlv")
    oskit.save(d / f"{n}.json", json.dumps(r)); prune(d, KEEP_BYTES)


def put_back(pd):
    """The part went back to a step that was checked: that check's result counts again, with its report, pictures and surfaces, so nothing is solved twice. True when there was one."""
    import jobs
    pd = Path(pd); d = pd / CHECKED
    with events.locked(pd):
        n = step_id(pd, events.last_id(pd)); r = events._read(d / f"{n}.json"); z = d / f"{n}.zip"; asked = lambda S: {k: v for k, v in (S or {}).items() if k not in ("probes", "topology", "optimize")}
        if not isinstance(r, dict) or not r.get("results") or not z.is_file() or jobs.aside(pd) or asked(r["setup"]) != asked(events._read(pd / "setup.json")): return False
        for g in jobs.result_files(pd):
            if g.is_file(): oskit.patient(g.unlink, True)
        with zipfile.ZipFile(z) as f:
            for k, at in r["files"].items(): g = pd / k; g.parent.mkdir(parents=True, exist_ok=True); g.write_bytes(f.read(k)); os.utime(g, ns=(at, at))
        if (d / f"{n}.rlv").is_file(): shutil.copyfile(d / f"{n}.rlv", pd / "viz" / "fine.rlv")
        m = pd / ".mcp"; m.mkdir(exist_ok=True); oskit.save(m / "solved-setup.json", json.dumps(r["setup"], indent=1)); oskit.save(m / "solved-faces.json", json.dumps(events.mark(pd)))  # a later run that fails goes back to this setup (jobs.restore_solved)
        oskit.save(pd / "results.json", json.dumps(r["results"])); return True  # last: it says that there is a result


def kept(pd):
    """[{"event", "live", "checked"}]: the steps with a surface that Compare can show, and which."""
    have = {k: {int(f.stem) for f in (Path(pd) / d).glob(f"*{x}") if f.stem.isdigit()} for k, d, x in (("live", STEPS, ".bin"), ("checked", CHECKED, ".rlv"))}
    return [{"event": i, **{k: i in s for k, s in have.items()}} for i in sorted(have["live"] | have["checked"])]


# ---------------------------------------------------------------- curves
QUANTITY = {"T": ("Temperature", "°C"), "HFL": ("Heat flux", "W/m²"), "A": ("Acceleration", "g"), "E": ("Strain", "mm/mm"), "PE": ("Plastic strain", "mm/mm"), "U": ("Displacement", "mm"), "S": ("Stress", "MPa")}


def resting(su):
    """The names of the load steps in which nothing pulls on the part (a step that lets go), when another step does."""
    on = {st.get("name"): any(np.any(l.get(k) or 0) for l in st.get("loads") or [] for k in ("vector", "force", "moment", "p_MPa", "omega_rad_s", "rpm")) for st in su.get("steps") or []}
    return {n for n, x in on.items() if not x} if any(on.values()) else set()


def axis(name, unit, scale="linear"): return {"name": name, "unit": unit, "scale": scale}


def series(R, su, frames=()):
    """The curves of a result, all in one form. R: results.json (or {"levels": {"fine": a level's numbers}}), frames: those of its set, so the page can link a point to a picture."""
    lv = ((R or {}).get("levels") or {}).get("fine") or {}; an = su.get("analysis", "static"); out = []; pr = su.get("probes") or {}; cr = su.get("criteria") or {}
    link = lambda k: [{"x": f["value"], "frame": i} for i, f in enumerate(frames) if f.get("kind") == k and f.get("value") is not None]
    def groups(names):  # one plot per quantity: a stress and a movement share no axis
        g = {}
        for n in names: g.setdefault((pr.get(n) or {}).get("field"), []).append(n)
        return g.items()
    def put(id_, name, x, y, lines, marks=(), cursor=()): out.append({"id": id_, "name": name, "analysis": an, "x": x, "y": y, "lines": lines, "marks": list(marks), "cursor": list(cursor)})
    line = lambda n, x, y, role="result", name=None: {"id": n, "name": name or n, "x": x, "y": y, "role": role}
    if h := lv.get("history"):
        t = h["times_s"]; G = dict(groups(h.get("probes") or {})); ends = [("T_max_C", "Hottest point"), ("T_min_C", "Coldest point")]
        if h.get("T_max_C"): G = {"T": G.pop("T", []), **G}
        for f, ns in G.items():
            q = QUANTITY.get(f, (f or "Value", "")); lim = cr.get("T_max_C") if f == "T" else None
            put(f"history-{f}", f"{q[0]} over time", axis("Time", "s"), axis(*q), [line(n, t, h["probes"][n]) for n in ns] + [line(k, t, h[k], name=w) for k, w in ends if f == "T" and h.get(k)], [{"kind": "limit", "name": "Limit", "y": lim}] if lim is not None else (), link("time"))
    modes = [{"kind": "mode", "name": f"Mode {m['mode']}", "x": m["f_Hz"], "mode": m["mode"]} for m in lv.get("modes") or (lv.get("shock") or {}).get("modes") or []]; within = lambda x: [m for m in modes if min(x) <= m["x"] <= max(x)]
    log = lambda x: "log" if min(x) > 0 and max(x) >= 10 * min(x) else "linear"
    if (r := lv.get("response")) and (x := r["freqs_Hz"]):
        for f, ns in groups(r["probes"]):
            q = QUANTITY.get(f, (f or "Value", "")); P = r["probes"]; Y = [v for n in ns for v in P[n]["amplitude"]]
            put(f"response-{f}", f"{q[0]} over frequency", axis("Frequency", "Hz", log(x)), axis(f"{q[0]}, amplitude", q[1], log(Y)), [line(n, x, P[n]["amplitude"]) for n in ns],
                [{"kind": "peak", "name": f"{p['probe']} {p['f_Hz']:.4g} Hz", "x": p["f_Hz"], "y": p["amplitude"], "line": p["probe"]} for p in lv.get("peaks") or [] if p["probe"] in ns] + within(x), link("frequency"))
            if ph := [n for n in ns if P[n].get("phase_deg")]: put(f"phase-{f}", f"{q[0]}, phase over frequency", axis("Frequency", "Hz", log(x)), axis("Phase", "°"), [line(n, x, P[n]["phase_deg"]) for n in ph], within(x), link("frequency"))
    for k, tab, name, y in (("random", (su.get("random") or {}).get("psd_g2_Hz"), "Shaking put in", ("Acceleration density", "g²/Hz")), ("shock", (su.get("shock") or {}).get("spectrum_g"), "Shock put in", ("Peak acceleration", "g"))):
        if an == k and tab: x, Y = [float(p[0]) for p in tab], [float(p[1]) for p in tab]; put(f"{k}-input", name, axis("Frequency", "Hz", "log"), axis(*y, "log"), [line("input", x, Y, "input", name)], within(x))
    n = (lv.get("nonlinear") or {}).get("steps"); eq = lv.get("equilibrium") or {}
    if n:  # the loads of a nonlinear run over how far the part moved: one point at the end of each step
        top = {f["label"] or "static": ((f.get("extremes") or {}).get("move") or {}).get("max", {}).get("value") for f in frames}; P = []; rest = resting(su)
        for s, d in n.items():
            F = math.dist((eq.get(s) or {}).get("applied_force") or (0, 0, 0), (0, 0, 0)); u = top.get(s, top.get("static") if len(n) == 1 else None)
            if u is not None: P.append((u, F, 0.0 if s in rest and not F else d["load_factor"], s))
        force = any(p[1] > 0 for p in P) and all(p[1] > 0 or p[3] in rest for p in P); y = [0.0] + [p[1] * p[2] if force else p[2] for p in P]
        if P: put("load-displacement", "Load over displacement", axis("Largest displacement", "mm"), axis("Load", "N") if force else axis("Load reached", "of its full value"), [line("load", [0.0] + [p[0] for p in P], y, name="Load")], [{"kind": "step", "name": p[3], "x": p[0], "y": v} for p, v in zip(P, y[1:])])
    return out


# ---------------------------------------------------------------- the routes
def route(h, method, u, con):
    """GET /frames, /frames/<set> and /series of a part; False for every other request."""
    m = ROUTE.fullmatch(u.path)
    if not m or method != "GET": return False
    pd = h.part(m[1])
    if not pd: return True
    q = {k: v[0] for k, v in parse_qs(u.query).items()}; none = (404, {"error": "This part has no such result yet."})
    try:
        if q.get("of"):  # an analysis kept beside the part's own (analyses/<name>)
            if not re.fullmatch(r"[A-Za-z0-9_-]+", q["of"]): raise FileNotFoundError
            pd = pd / "analyses" / q["of"]
        own = not ("event" in q or q.get("of") or q.get("level") == "live")
        with events.locked(pd) if own else nullcontext():  # a check that starts or ends moves the result under this lock
            import jobs
            at = own and not (pd / "results.json").exists() and jobs.aside(pd) or pd  # what a check under way set aside stays the part's result until the check has its own
            if m[2] == "series" and not m[3]: a = 200, {"series": curves(pd, q, at)}
            elif m[2] == "series": a = none
            elif not m[3]: a = 200, index(con, pd, at)
            else:
                f = pd / CHECKED / f"{int(q['event'])}.rlv" if "event" in q else path(pd, m[3], at)
                if not f: raise FileNotFoundError
                a = 200, part(f, q), "application/octet-stream"
        h.send(*a)
    except OSError: h.send(404, {"error": f"No checked result was kept for step {q['event']}."} if "event" in q else none[1])
    except ValueError as ex: h.send(422, {"error": str(ex)})
    return True


def index(con, pd, at):
    import studio
    heads = [surface.read_header(f) for t in ("fine", "coarse") if (f := path(pd, t, at))]; c = studio.checked(con, pd, None if at == pd else at)
    return {**update(pd), "sets": [{"set": h["tag"], "current": bool(c) if h["tag"] == "fine" else None, **{k: v for k, v in h.items() if k not in ("arrays", "tag", "of")}} for h in heads], "steps": kept(pd)}


def curves(pd, q, at):
    if q.get("level") == "live": return (surface.read_header(pd / LIVE) or {}).get("series") or []
    if "event" in q: d = json.loads((pd / CHECKED / f"{int(q['event'])}.json").read_text(encoding="utf-8")); R, su, f = d["results"], d["setup"], pd / CHECKED / f"{int(q['event'])}.rlv"
    else: R, su, f = json.loads((at / "results.json").read_text(encoding="utf-8")), json.loads((pd / "setup.json").read_text(encoding="utf-8")), path(pd, "fine", at)
    return series(R, su, (f and surface.read_header(f) or {}).get("frames") or [])
