"""A part whose cad/part.py the user's AI wrote (CONTRACT.md, "CAD scripts"): a new parametric part (MCP tool create_part), or an uploaded STEP file rebuilt as one
(rebuild_part). A script is taken only when it passes the checks here; until then the part is as it was.

  text      only the modules in MODULES, no reading, writing or starting of anything, at most 64 kB. This reads the text, it is no locked room: a script is a program.
  leave     the first script of a part runs only after the user's click on the open page, or their yes in the chat when no page is open.
  build     in a side folder and its own process, 120 s at most: one valid solid, and every dimension changes the part and builds at its value, min and max.
  match     a rebuild has the STEP file's volume (0.1 %), bounding box (0.05 mm) and faces (type, centre, area); the answer lists what differs.

Server side: submit(). Child process: `python cadscript.py <side folder>` runs the script and writes try.json. The CAD kernel is imported only there."""
import ast, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

HEAD = "# Written by Ratchet (cadscript.py) around a script of the user's AI. DIMS are the part's dimensions, P their values now.\n"
MARK = "# ---------------- the AI's script\n"
READ = 'P = {d["name"]: d["value"] for d in DIMS}\nif os.path.exists("params.json"): P.update(json.load(open("params.json")))\n'
MAX_TEXT, MAX_DIMS, LIMIT_S, DIMS_S, FACES_S = 64 * 1024, 24, 120, 70, 300  # DIMS_S: seconds after which the child stops trying the dimensions' limits
MODULES = {"build123d", "math", "numpy", "itertools", "functools"}
NO_NAME = set("open exec eval compile input globals locals vars getattr setattr delattr breakpoint help exit quit memoryview".split())
NO_PART = set("""Mesher ExportSVG ExportDXF Drawing save savez savez_compressed savetxt load loadtxt genfromtxt fromfile tofile fromregex memmap open_memmap DataSource ctypeslib f2py testing
    distutils lib os sys io subprocess shutil pathlib ctypes importlib builtins socket tempfile inspect pickle logging multiprocessing
    exporters exporters3d importers mesher persistence topology""".split())  # what build123d and numpy hold that reads, writes or starts something
AREA_TOL, CENTRE_TOL, CENTRE_MM = 5e-3, 1e-3, 0.02  # faces of a rebuild: area (relative), centre (share of the part's diagonal, and at least this many mm)
ASK = "Run your AI's CAD script for this part. It is a program that runs on this PC with your rights: it could read, change or delete your files. Later versions for this part then run without asking"


def is_script(src): return src.startswith(HEAD)


# ---------------------------------------------------------------- the text
def trouble(script):
    """Why this script is not taken, in one sentence, from its text alone; "" when there is nothing against it."""
    if not isinstance(script, str) or not script.strip(): return "The script is empty."
    if len(script.encode("utf-8", "replace")) > MAX_TEXT: return f"The script is longer than {MAX_TEXT // 1024} kB."
    try: tree = ast.parse(script)
    except (SyntaxError, ValueError) as ex: return f"The script cannot be read (line {getattr(ex, 'lineno', '?')}: {getattr(ex, 'msg', ex)})."
    no = lambda n: n.startswith("_") or n in NO_PART or n.startswith(("import_", "export_"))
    sets = set()
    for n in ast.walk(tree):
        at = f"Line {getattr(n, 'lineno', '?')}: "
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            if getattr(n, "level", 0) or any(m.split(".")[0] not in MODULES for m in mods): return f"{at}only {', '.join(sorted(MODULES))} can be imported."
            if b := next((x for m in mods for x in m.split(".") if no(x)), None) or next((a.name for a in n.names if isinstance(n, ast.ImportFrom) and no(a.name)), None): return f"{at}{b} is not allowed: a script draws the part and reads, writes or starts nothing."
        elif isinstance(n, ast.Attribute) and no(n.attr): return f"{at}{n.attr} is not allowed: a script draws the part and reads, writes or starts nothing."
        elif isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load) and (n.id in NO_NAME or no(n.id) and n.id not in sets and n.id != "_"): return f"{at}{n.id} is not allowed: a script draws the part and reads, writes or starts nothing."
            if not isinstance(n.ctx, ast.Load):
                if n.id in ("P", "DIMS"): return f"{at}{n.id} is given to the script (the dimensions' values as P[\"name\"]); it cannot be set."
                if n.id.startswith("__"): return f"{at}{n.id} is not allowed."
                sets.add(n.id)
    if "part" not in sets: return 'The script must set `part` to the finished solid, for example part = Box(P["L"], 20, 5).'
    return ""


def listed(dimensions):
    """The dimension rows of a script as the AI gave them, checked. dims.DimsError: one sentence."""
    import dims
    if not isinstance(dimensions, list) or not dimensions: raise dims.DimsError("Give at least one dimension: a list of {name, label, value, min, max, step}; the script reads it as P[\"name\"].")
    if len(dimensions) > MAX_DIMS: raise dims.DimsError(f"{len(dimensions)} dimensions are more than the {MAX_DIMS} a part can have; keep the ones the user would change.")
    out = []
    for d in dimensions:
        if not isinstance(d, dict): raise dims.DimsError("Each dimension is an object with name, label, value, min, max and step.")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", str(d.get("name", ""))): raise dims.DimsError(f"{d.get('name')!r} is not a usable dimension name (a letter, then letters, digits and _, at most 32).")
        k = d.get("kind") if d.get("kind") in ("radius", "diameter") else "linear"
        out.append({"name": d["name"], "label": str(d.get("label") or d["name"])[:60], "unit": str(d.get("unit", "mm"))[:8], **{x: d.get(x) for x in ("value", "min", "max", "step")}, "kind": k})
    dims.declared(f"DIMS = {out!r}\n"); return out


def source(D, script):
    """cad/part.py: the dimensions, their values now, and the script."""
    return HEAD + "import json, os\nDIMS = [\n" + "".join(f"    {d!r},\n" for d in D) + "]\n" + READ + MARK + script.replace("\r\n", "\n").rstrip() + "\n"


# ---------------------------------------------------------------- the user's leave
def allowed(pd):
    """True once the user let a script of this part run."""
    import events
    return any(e.get("script") and e["status"] == "approved" for e in events.history(pd))


def leave(pd, script, confirm=0, reason="", numbers=()):
    """None when the script may run; else the event that waits for the user. `numbers`: what it makes of the part's dimensions, [label, value before or None, value, unit] each."""
    import events; numbers = [list(n) for n in numbers]; as_is = lambda e: e["script"] == script and e["numbers"] == numbers
    with events.locked(pd):
        events.hold_ai(pd)
        if allowed(pd): return None
        is_open = events.page_open(pd); W = [e for e in events.pending(pd) if e.get("script")]
        if confirm:
            if is_open: raise events.Refused(f"The page of this part is open, so only the user's click there counts; request {confirm} waits for it.")
            e = next((e for e in W if e["id"] == confirm), None)
            if e is None: raise events.Refused(f"There is no open request {confirm} on this part; send the script without confirm first.")
            if e["asked"] == "chat" and as_is(e):
                events._append(pd, who="ai", what=e["what"], before={}, after={}, reason="", result=None, status="done", closes=confirm, confirmed="chat"); return None
        asked = "page" if is_open else "chat"
        for e in W:
            if as_is(e) and e["asked"] == asked: return e
            events._append(pd, of=e["id"], status="replaced")
        return events._append(pd, who="ai", what=ASK, before={}, after={}, reason=reason or "", result=None, status="pending", asked=asked, script=script, numbers=numbers)


def waiting(e, again):
    """The tool reply for a script that waits for the user. `again`: how to send it once more."""
    w = f"The script was not run yet (request {e['id']}). A CAD script is a program: it runs on this PC with the user's own rights, so it could read, change or delete their files. Ratchet reads its text first and refuses file access and other modules, but that is no guarantee."
    if e["asked"] == "page": return f"{w} The request waits on the user's open page as a card, and only their click there counts. Tell them so. After they approve, {again} with the same script."
    return f"{w} Tell the user this, say in plain words what the script draws, show it when they ask, and ask whether your scripts may run for this part. After they say yes, {again} with the same script and confirm={e['id']}. Later versions for this part then run without asking."


# ---------------------------------------------------------------- taking a script
def submit(pd, script, dimensions, reason="", confirm=0, rebuild=False):
    """The AI's script as the part's cad/part.py: {"wait": event} when the user has to allow it first, else {"event", "log": lines for the reply}. events.Refused or
    dims.DimsError: what is wrong, nothing changed."""
    import contract, dims, events, oskit, stepedit
    pd = Path(pd); py = pd / "cad" / "part.py"; read = lambda f: f.read_bytes() if f.is_file() else b""
    if t := trouble(script): raise events.Refused(t)
    if d := next((d for d in events.damaged(pd) if "good" in d), None): raise events.Refused(f"{d['text']} Nothing was changed.")
    D = listed(dimensions); state = lambda: [read(pd / f) for f in ("cad/part.py", "cad/params.json")] + [(s.st_size, s.st_mtime_ns) for f in [pd / "inputs" / "part.step"] if f.is_file() for s in [f.stat()]]
    old = state(); src = old[0].decode("utf-8", "replace").replace("\r\n", "\n"); edited = stepedit.is_edit(src); ref = pd / "inputs" / "part.step"
    if src and src != contract.STEP_STUB and not edited and not is_script(src): raise events.Refused("This part has a cad/part.py that did not come from a script of yours, so it is not replaced; make a new part with create_part.")
    if rebuild and not ref.is_file(): raise events.Refused("This part has no STEP file to rebuild; create_part makes a part from a script alone.")
    if not rebuild and src and not is_script(src): raise events.Refused("This part is an uploaded STEP file; rebuild_part turns it into a parametric part.")
    kept = {d["name"]: d["value"] for d in D}; now = {d["name"]: d["value"] for d in dims.read(pd)}; events.unlocked(pd, [n for n, v in now.items() if kept.get(n) != v])  # a locked dimension stays, at its value
    if e := leave(pd, script, confirm, reason, [[d["label"], now.get(d["name"]), d["value"], d.get("unit") or "mm"] for d in D if now.get(d["name"]) != d["value"]]): return {"wait": e}
    side = pd / ".mcp" / "script"; shutil.rmtree(side, ignore_errors=True); [(side / d).mkdir(parents=True) for d in ("cad", "inputs")]
    for n in ("cad/faces.json", "cad/facemap.json", "cad/part.step", "cad/props.json", "setup.json", "brief.json"):
        if (pd / n).is_file(): shutil.copy2(pd / n, side / n)
    if rebuild: shutil.copy2(pd / "cad" / "part.step" if edited and (pd / "cad" / "part.step").is_file() else ref, side / "inputs" / "part.step")  # a part with direct edits is rebuilt as it stands
    (side / "cad" / "part.py").write_text(source(D, script), encoding="utf-8", newline="\n")
    r = tried(side)
    if r.get("error"): raise events.Refused(r["error"])
    p = subprocess.Popen([sys.executable, str(Path(__file__).with_name("engine.py")), str(side), "faces"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try: out, err = p.communicate(timeout=FACES_S)
    except subprocess.TimeoutExpired: oskit.kill_tree(p.pid); p.wait(); raise events.Refused(f"The part builds, but listing its faces took longer than {FACES_S} s and was stopped. Make the shape simpler.") from None
    if p.returncode: raise events.Refused("The part builds, but its faces could not be listed: " + " ".join((out + err).strip().splitlines()[-2:])[-400:])
    rows = json.loads((side / "cad" / "faces.json").read_text(encoding="utf-8")); tol = 1e-4 * r["diag"] + 2e-3
    for d in D:
        h = r["handles"].get(d["name"]); f = h and min((x for x in rows if x["type"] == h["type"]), key=lambda x: math.dist(x["centroid"], h["centre"]), default=None)
        if f and math.dist(f["centroid"], h["centre"]) < tol: d["handle"] = {"faces": [f["id"]], "dir": h["dir"], "scale": h["scale"]}
    new = source(D, script).encode("utf-8"); what = "Rebuilt as a parametric part by the AI" if rebuild else "Part made by the AI's script" if not src else "The AI's CAD script changed"
    with events.locked(pd):
        if state() != old: raise events.Refused("The part was changed while the script was checked, so it was not taken; look at the part and send it again.")
        with events.writes(pd, "ai", what + f" ({len(D)} dimension{'s' if len(D) > 1 else ''})", reason, ("cad/part.py", "inputs/part.step")) as w:
            if rebuild and edited: oskit.save(ref, (side / "inputs" / "part.step").read_bytes())
            oskit.save(py, new); (pd / "cad" / "params.json").unlink(missing_ok=True)
        if not (pd / "setup.json").is_file():  # what the engine just made of the same script is the part's now; with a setup the preview builds it
            (pd / "viz").mkdir(exist_ok=True); (pd / "cad" / "cad.key").unlink(missing_ok=True)
            for n in ("cad/part.step", "cad/props.json", "cad/faces.json", "cad/facemap.json", "viz/cad.json"):
                if (side / n).is_file(): oskit.save(pd / n, (side / n).read_bytes())
    lost = [l for l in out.splitlines() if l.startswith("[faces]")]; shutil.rmtree(side, ignore_errors=True)
    return {"event": w["event"], "log": r["notes"] + lost}


def tried(side):
    """Runs the child on the side folder: its try.json, or {"error"}."""
    import oskit
    p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(side)], cwd=side / "cad", stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try: err = p.communicate(timeout=LIMIT_S)[1]
    except subprocess.TimeoutExpired: oskit.kill_tree(p.pid); p.wait(); return {"error": f"The script ran longer than {LIMIT_S} s and was stopped. Make it simpler, or give fewer dimensions."}
    try: return json.loads((side / "try.json").read_text(encoding="utf-8"))
    except (OSError, ValueError): return {"error": "The script's process ended without an answer: " + " ".join(err.decode("utf-8", "replace").strip().splitlines()[-2:])[-400:]}


# ---------------------------------------------------------------- the child: runs the script
class No(Exception): pass


def fact(f):
    """What one face is: its type, area, centre, and for a flat or round one where it points."""
    import stepedit as S
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    a, c = S.area_centre(f); k = S.kind(f); d = {"type": k, "area": a, "centre": list(c)}; v = lambda q: [q.X(), q.Y(), q.Z()]
    if k == "Plane": d["n"] = v(S.samples(f, 1)[0])
    if k == "Cylinder":
        s = BRepAdaptor_Surface(f).Cylinder(); d["r"] = s.Radius(); m = S.middle(f); d["mid"] = v(m)
        try: d["out"] = v(S.across(s.Axis(), m))
        except Exception: pass
    return d


def facts(shape):
    import stepedit as S
    return [fact(f) for f in S.faces_of(getattr(shape, "wrapped", shape))]


def diagonal(s): b = s.bounding_box(); return math.dist((b.min.X, b.min.Y, b.min.Z), (b.max.X, b.max.Y, b.max.Z))


def built(cadd, values, lines):
    """The script's part at these values: one or more valid solids. No: the reason."""
    import live, traceback
    from build123d import Shape
    live.jwrite(os.path.join(cadd, "params.json"), values)
    try: p, _ = live.build(cadd)
    except Exception as ex:
        t = [x.lineno - lines for x in traceback.extract_tb(ex.__traceback__) if x.filename.endswith("part.py") and x.lineno > lines]
        raise No((f"line {t[-1]}: " if t else "") + (" ".join(str(ex).split())[:300] or "no message") + f" ({type(ex).__name__})")
    if not isinstance(p, Shape): raise No("`part` is a " + type(p).__name__ + ", not a solid" + ("; use part = that builder's .part" if hasattr(p, "part") else ""))
    if not p.solids(): raise No("`part` holds no solid")
    if not p.is_valid or p.volume <= 0: raise No("the solid has faults (faces that cross or do not close)")
    return p


def words(f):
    c = "(" + ", ".join(f"{x + 0.0:.6g}" for x in (round(y, 3) for y in f["centre"])) + ")"
    k = {"Plane": "flat", "Cylinder": "cylinder"}.get(f["type"], f["type"].replace("Surface", " surface").lower())
    return f"{k}, area {f['area']:.5g} mm2, centre {c}" + (f", radius {f['r']:.5g}" if "r" in f else f", facing ({', '.join(f'{x + 0.0:.3g}' for x in (round(y, 3) for y in f['n']))})" if "n" in f else "")


def differs(p, ref, rows):
    """What the part p differs in from the STEP file's shape `ref`, as lines; [] when it matches. rows: cad/faces.json, for the face ids the AI knows."""
    import copy, export
    out = []; v, v0 = p.volume, ref.volume; dv = v - v0; n, n0 = len(p.solids()), len(ref.solids()); b = [[list(getattr(s.bounding_box(), m)) for m in ("min", "max")] for s in (p, ref)]
    if n != n0: out.append(f"The rebuild has {n} solids, the STEP file {n0}.")
    if abs(dv) > export.VOL_TOL * v0: out.append(f"Volume {v:.7g} mm3 instead of {v0:.7g}: {abs(dv):.4g} mm3 ({100 * abs(dv) / v0:.3g} %) too {'much' if dv > 0 else 'little'}; {100 * export.VOL_TOL:g} % is allowed.")
    for i, m in enumerate(("min", "max")):
        for j, x in enumerate("xyz"):
            if abs(b[0][i][j] - b[1][i][j]) > export.BBOX_TOL: out.append(f"Bounding box: {x} {m} is {b[0][i][j]:.6g} instead of {b[1][i][j]:.6g} mm.")
    whole = lambda s: facts(copy.copy(s).clean())  # a CAD program may split a face that is one here: both sides are joined first
    try: A, B = whole(p), whole(ref)
    except Exception: A, B = facts(p), facts(ref)
    diag = diagonal(ref); tol = max(CENTRE_MM, CENTRE_TOL * diag); plain = ("Plane", "Cylinder", "Cone", "Sphere", "Torus"); same = lambda f, g: f["type"] == g["type"] or not (f["type"] in plain and g["type"] in plain)
    left = list(A); missing = []
    for g in sorted(B, key=lambda g: g["area"]):
        L = [f for f in left if same(f, g) and math.dist(f["centre"], g["centre"]) <= tol and abs(f["area"] - g["area"]) <= max(AREA_TOL * g["area"], 1e-3) and ("r" not in f or "r" not in g or abs(f["r"] - g["r"]) <= tol)]
        if L: f = min(L, key=lambda f: math.dist(f["centre"], g["centre"]) + abs(f["area"] - g["area"]) / g["area"]); left = [x for x in left if x is not f]
        else: missing.append(g)
    def name(g):
        r = next((r for r in rows if r["type"] == g["type"] and math.dist(r["centroid"], g["centre"]) < tol and abs(r["area_mm2"] - g["area"]) < 0.01 * g["area"]), None)
        return f"face {r['id']} ({words(g)})" if r else f"a face ({words(g)})"
    lines = []
    for g in missing:
        near = min((f for f in left if same(f, g)), key=lambda f: math.dist(f["centre"], g["centre"]) + math.sqrt(abs(f["area"] - g["area"])), default=None)
        if near and math.dist(near["centre"], g["centre"]) < 0.1 * diag: left = [x for x in left if x is not near]; lines.append(f"STEP {name(g)}: the rebuild has {words(near)}.")
        else: lines.append(f"STEP {name(g)}: the rebuild has no such face.")
    lines += [f"The rebuild has a face the STEP file has not: {words(f)}." for f in left]
    return out + lines[:20] + ([f"And {len(lines) - 20} more faces that differ."] if len(lines) > 20 else [])


def grip(A, B, h, kind):
    """Where the drag handle of a dimension sits, from the faces before (A) and after (B) it grew by h: the face that moved, which way, and how far per unit (0.1 mm at least, else a drag is of no use)."""
    if [f["type"] for f in A] == [f["type"] for f in B]: pairs = list(zip(A, B))
    else: pairs = [(f, min((g for g in B if g["type"] == f["type"]), key=lambda g: math.dist(f["centre"], g["centre"]), default=None)) for f in A]
    L = []
    for f, g in pairs:
        if g is None: continue
        t = [y - x for x, y in zip(f["centre"], g["centre"])]
        if f["type"] == "Plane" and math.dist(f["n"], g["n"]) < 1e-6: d, u, flat = sum(a * b for a, b in zip(t, f["n"])), f["n"], True
        elif f["type"] == "Cylinder" and "out" in f and "mid" in g:
            m = [y - x for x, y in zip(f["mid"], g["mid"])]; flat = False
            if abs(f["r"] - g["r"]) > 1e-9: d, u = sum(a * b for a, b in zip(m, f["out"])), f["out"]
            else:
                d = math.hypot(*t)
                if d < 1e-6 or abs(f["area"] - g["area"]) > 1e-6 * f["area"]: continue  # cut elsewhere, not moved
                u = [x / d for x in t]
        else: continue
        s = d / h
        if abs(s) >= 0.1: L.append(((flat == (kind == "linear"), abs(abs(s) - (0.5 if kind == "diameter" else 1)) < 1e-3, f["area"]), {"type": f["type"], "centre": f["centre"], "dir": [round(x * (1 if s > 0 else -1), 6) + 0.0 for x in u], "scale": round(abs(s), 6)}))
    return max(L, key=lambda x: x[0])[1] if L else None


def child(side):
    import dims
    t0 = time.monotonic(); cadd = os.path.join(side, "cad"); src = open(os.path.join(cadd, "part.py"), encoding="utf-8").read(); lines = src[:src.index(MARK) + len(MARK)].count("\n"); D = dims.declared(src); base = {d["name"]: d["default"] for d in D}
    kinds = {d["name"]: d.get("kind", "linear") for d in next(ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n, ast.Assign) and n.targets[0].id == "DIMS")}
    try: p = built(cadd, base, lines)
    except No as ex: return {"error": f"The script does not build: {ex}."}
    F = facts(p); n = len(p.solids()); ref = os.path.join(side, "inputs", "part.step")
    if os.path.exists(ref):
        from build123d import import_step
        try: rows = json.load(open(os.path.join(cadd, "faces.json"), encoding="utf-8"))
        except (OSError, ValueError): rows = []
        if L := differs(p, import_step(ref), rows): return {"error": "The rebuild does not match the STEP file yet, so it was not taken. What differs:\n" + "\n".join("- " + x for x in L)}
    elif n != 1: return {"error": f"The script makes {n} separate solids; a part is one solid, so join them or make each its own part."}
    bad, notes, H, late = [], [], {}, []
    def at(d, v, name):
        try: q = built(cadd, {**base, d["name"]: v}, lines)
        except No as ex: bad.append(f"{d['name']} = {v:.6g} ({name}) does not build: {ex}."); return None
        if len(q.solids()) != n: bad.append(f"{d['name']} = {v:.6g} ({name}): the part falls into {len(q.solids())} pieces."); return None
        return q
    for d in D:
        h = d["step"] if d["default"] + d["step"] <= d["max"] else -d["step"] if d["default"] - d["step"] >= d["min"] else (d["max"] - d["default"] or d["min"] - d["default"])
        q = at(d, d["default"] + h, "one step from its value")
        if q is None: continue
        G = facts(q)
        if len(F) == len(G) and all(f["type"] == g["type"] and abs(f["area"] - g["area"]) < 1e-9 * max(1, f["area"]) and math.dist(f["centre"], g["centre"]) < 1e-9 for f, g in zip(F, G)): bad.append(f"{d['name']} changes nothing: the script has to use P[\"{d['name']}\"]."); continue
        if g := grip(F, G, h, kinds[d["name"]]): H[d["name"]] = g
        for v, name in ((d["min"], "its min"), (d["max"], "its max")):
            if time.monotonic() - t0 > DIMS_S: late.append(f"{d['name']} at {name}"); continue
            if v != d["default"] and (q := at(d, v, name)) and (k := len(facts(q))) != len(F): notes.append(f"{d['name']} = {v:.6g} ({name}) gives {k} faces instead of {len(F)}: a face there is gone, split or new, and a load on it would be lost.")
    if bad: return {"error": "The part builds, but not every dimension works, so the script was not taken. Correct the script or the limits:\n" + "\n".join("- " + x for x in bad)}
    if late: notes.append("Not tried, because the script is slow: " + ", ".join(late) + ".")
    b = p.bounding_box(); notes.insert(0, f"Volume {p.volume:.6g} mm3, size {b.size.X:.6g} x {b.size.Y:.6g} x {b.size.Z:.6g} mm, {len(F)} faces.")
    return {"diag": diagonal(p), "handles": H, "notes": notes}


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import oskit  # noqa: F401  (the environment's DLL folders)
    R = child(sys.argv[1]); os.remove(os.path.join(sys.argv[1], "cad", "params.json")); json.dump(R, open(os.path.join(sys.argv[1], "try.json"), "w", encoding="utf-8"))
