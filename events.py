"""One path for every change of a part, whoever makes it (CONTRACT.md, "Events").

A part's state here is its dimensions (cad/params.json), its setup (setup.json), its two geometry sources (inputs/part.step, cad/part.py) and how it is made (PROCESS in brief.json).
A change is written and logged under one lock per part, so two writers never interleave and the log's order is the order on disk. The log,
events.jsonl, is append only. A line without "of" is an event; a line with "of" adds a result or a status to the event of that id. Every line has
its own id (1, 2, 3 ...), so a reader that knows the last id it saw can ask for the rest, and a number that is not there is a line that was lost.

The console and any number of MCP servers use this module at the same time, each in its own process: the lock is an OS file lock."""
import hashlib, json, os, shutil, threading, time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import changes, dims, materials, oskit

LOG, STATE, SEEN = "events.jsonl", ".mcp/events.state.json", ".mcp/ai_seen.json"
PAGE_LOCK, PAGE = ".mcp/page.lock", ".mcp/page.json"
FILES = ("inputs/part.step", "cad/part.py", "cad/recon.npz")  # the geometry sources (recon.npz: the outline of a part made lighter, which its part.py reads): the state holds their hashes, .mcp/kept/<hash> their contents
JSONS = {"params": "cad/params.json", "setup": "setup.json"}
PROCESS = ("process", "process_key")  # what brief.json says about how the part is made, the state's section "process"
PRINT = ("dfm", "dfm_by_check")  # and about how it is printed (which way the layers stack, whether supports are allowed), next to the rules somebody changed for this part: the section "print"
BRIEF = {"process": PROCESS, "print": PRINT}
UI, ROWS = ".console/setup-ui.json", ("bcs", "loads", "connections", "steps", "preload")  # the page's copy of the setup, with the rows that are switched off or have no face yet: setup.json leaves them out. What it has of ROWS beyond setup.json is the section "off", so a step back brings such a row back too
KEPT = ".console/setup-kept.json"  # what the other analyses of this part had (static/studio/switch.js), the section "kept": a step back brings that back too
GUARDED = ("material", "bcs", "loads", "steps", "combinations", "connections", "mating_parts", "criteria", "preload", "thermal", "harmonic", "random", "shock", "damping")  # what the user confirms before an AI change counts, plus the ones guarded() picks out of frame, fatigue and fdm
NEWS_MAX = 10  # user changes named in one tool reply


class Refused(Exception):
    """The change was not made: one plain sentence for whoever asked."""


# ---------------------------------------------------------------- files
def _read(f):
    for i in range(50):
        try: return oskit.load(f)
        except PermissionError: time.sleep(0.005)  # Windows: another process is replacing the file
        except (OSError, ValueError): return None
    return None


def _bad(f):
    """The file is there but holds no JSON object any more: a power cut or a disk error damaged it."""
    return not isinstance(_read(f), dict) and Path(f).exists()


def _save(f, obj):
    """The part's own data: after a power cut the file is the old one or the new one."""
    f = Path(f); f.parent.mkdir(parents=True, exist_ok=True); oskit.save(f, json.dumps(obj, indent=1))


def _write(f, obj):  # small marks, written many times during a drag: not forced to the disk
    f = Path(f); f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_name(f"{f.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    b = json.dumps(obj, indent=1).encode(); tmp.write_bytes(b)
    oskit.patient(os.replace, tmp, f); oskit.remember(f, b)


_HELD, _GUARD = {}, threading.Lock()  # {part dir: [RLock, depth, open lock file]}


@contextmanager
def locked(pd):
    """The part's change lock, across threads and processes. The same thread may take it again."""
    k = os.path.abspath(pd)
    with _GUARD: h = _HELD.setdefault(k, [threading.RLock(), 0, None])
    with h[0]:
        if h[1] == 0:
            (Path(pd) / ".mcp").mkdir(parents=True, exist_ok=True)
            h[2] = oskit.open_lock(Path(pd) / ".mcp" / "events.lock"); oskit.lock(h[2], 0.002)
        h[1] += 1
        try: yield
        finally:
            h[1] -= 1
            if h[1] == 0: h[2].close(); h[2] = None


_SHA = {}
def _sha(f):
    try: s = os.stat(f)
    except OSError: return None
    k = (str(f), s.st_mtime_ns, s.st_size)
    if k in _SHA: return _SHA[k]
    h = hashlib.sha1(Path(f).read_bytes()).hexdigest()
    if time.time_ns() - s.st_mtime_ns > 100_000_000: _SHA[k] = h  # a file this young can be replaced within the same tick of the file clock (Linux: up to 10 ms) and look unchanged
    return h


def _keep(pd, files):
    """The contents behind the state's file hashes, kept once each, so an Undo can put a replaced STEP or part.py back."""
    for n, sha in files.items():
        k = Path(pd) / ".mcp" / "kept" / sha
        if k.exists(): continue
        k.parent.mkdir(parents=True, exist_ok=True); src = Path(pd) / n
        try:
            if n.endswith(".step"): os.link(src, k); continue  # an upload replaces the file, never writes into it, so a second name costs no disk space
        except OSError: pass
        oskit.save(k, src.read_bytes())


# ---------------------------------------------------------------- face numbers
# The numbers of a part's faces (cad/faces.json, cad/facemap.json, written by the engine) come from the shape before by matching, so the same shape has other
# numbers after another way to it. A step back brings the setup of that step, which names faces by the numbers of then: they come back with it. Every event that
# changes the shape names the face table before it ("faces", kept like the geometry sources), and the known state the one its shape comes from ("faces"; "back":
# the part went back to it, and the engine has not built the shape from it yet).
TABLE = ("cad/faces.json", "cad/facemap.json")


def _table(pd):
    """(name, cad/facemap.json) of the face table on disk, its content kept; (None, {}) when there is none."""
    pd = Path(pd); s = [_sha(pd / n) for n in TABLE]
    if None in s: return None, {}
    n = hashlib.sha1("".join(s).encode()).hexdigest(); k = pd / ".mcp" / "kept" / f"faces-{n}.json"; F, m = (_read(pd / f) for f in TABLE)
    if not isinstance(F, list) or not isinstance(m, dict) or m.get("map") and {f["id"] for f in F} != set(m["map"].values()): return None, {}  # between the two writes of the engine
    if not k.exists(): _write(k, {"faces": F, "facemap": m})
    return n, m


def _faces(pd, d):
    """{"faces", "back"} of the known state `d` now: the table on disk, unless the part went back and that table is of a shape after the step it went to."""
    was = {k: d[k] for k in ("faces", "back") if d.get(k)}; n, m = _table(pd)
    return was if n is None or was.get("back") and was["faces"] not in (n, m.get("from")) else {"faces": n}


def faces_back(pd):
    """For the engine, before it matches the faces of a new shape: {"from": name, "faces", "facemap"} of the table to start from after a step back; None: the one on disk is right."""
    d = _read(Path(pd) / STATE) or {}; n = d.get("faces")
    if not (n and d.get("back")) or _table(pd)[1].get("from") == n: return None
    t = _read(Path(pd) / ".mcp" / "kept" / f"faces-{n}.json"); return {**t, "from": n} if isinstance(t, dict) else None


def mark(pd):
    """Where the part stands now, for a setup kept beside it: the step, the shape and the face table its numbers come from. table_of() reads it."""
    with locked(pd):
        cur, _ = _sync(pd); return {"id": last_id(pd), "faces": _faces(pd, _read(Path(pd) / STATE) or {}).get("faces"), "params": cur["params"], "files": cur["files"]}


def table_of(pd, m, uses=()):
    """The face table (its name) that has to come back with a setup kept at mark `m` that `uses` these faces, for writes(faces=); None when today's numbers go on from that one:
    the shape changed since, but the part never went back and has all those faces, so a number still means the same face."""
    if not isinstance(m, dict) or not m.get("faces"): return None
    cur = _snap(pd); same = (cur["params"], cur["files"]) == (m.get("params"), m.get("files"))
    now = {f["id"] for f in F} if isinstance(F := _read(Path(pd) / TABLE[0]), list) else set()
    return m["faces"] if same or set(uses) - now or any({"undo", "to"} & {*l} for l in lines(pd, m.get("id") or 0)) else None


def _shape(e): return bool({"params", "files"} & {*e["before"], *e["after"]})


# ---------------------------------------------------------------- the log
_LINES, _KEPT = {}, 64  # {log path: [bytes read, lines, sha1 of those bytes, the file as it was then]}: a reader parses only what was added; the parts read last are kept


def lines(pd, since=0):
    """The log's lines with an id above `since`, oldest first. A last line still being written is left for the next call."""
    f = str(Path(pd) / LOG)
    with _GUARD:
        c = _LINES.pop(f, None) or [0, [], hashlib.sha1(), None]; _LINES[f] = c  # the newest at the end
        while len(_LINES) > _KEPT: del _LINES[next(iter(_LINES))]
        try: s = os.stat(f); now = (s.st_ino, s.st_mtime_ns, s.st_size)
        except OSError: now = None; c[:] = [0, [], hashlib.sha1(), None]
        if now and now != c[3]:
            b = Path(f).read_bytes()
            if hashlib.sha1(b[:c[0]]).digest() != c[2].digest(): c[:] = [0, [], hashlib.sha1(), None]  # another file is there now (a restored part), or its lines were changed: not only added to
            c[3] = now if time.time_ns() - s.st_mtime_ns > 100_000_000 else None  # a file this young can change again within the same tick of the file clock (_sha)
            b = b[c[0]:b.rfind(b"\n") + 1]; c[0] += len(b); c[2].update(b)
            for raw in b.splitlines():
                try: l = json.loads(raw)
                except ValueError: continue  # a damaged line: missing() counts it
                if isinstance(l, dict) and isinstance(l.get("id"), int): c[1].append(l)
        L = c[1]
        return L[:] if since <= 0 else [x for x in L if x["id"] > since]


def last_id(pd):
    L = lines(pd); return L[-1]["id"] if L else 0


def _top(pd):
    """The highest id this part ever gave out, also when the log lost its last lines: the known state and the AI's mark name theirs."""
    n = [d["id"] for f in (STATE, SEEN) if isinstance(d := _read(Path(pd) / f), dict) and isinstance(d.get("id"), int)]  # read before the log, which is written first
    return max(last_id(pd), *n, 0)


def missing(pd):
    """[(first id, last id)] of the lines a damaged log lost; [] for a whole one."""
    top = _top(pd); ids = sorted({0, top + 1, *(l["id"] for l in lines(pd))}); return [(a + 1, b - 1) for a, b in zip(ids, ids[1:]) if b - a > 1]


def _append(pd, **d):
    f = Path(pd) / LOG
    with open(f, "ab+") as h:
        if n := h.seek(0, 2):
            h.seek(n - 1)
            if h.read(1) != b"\n": h.write(b"\n"); h.flush()  # a line cut off by a crash ends here, so the next one stands on its own
        e = {"id": _top(pd) + 1, "time": datetime.now().isoformat(timespec="milliseconds"), **d}
        h.write(json.dumps(e, ensure_ascii=False).encode("utf-8") + b"\n"); h.flush(); os.fsync(h.fileno())
    return e


def history(pd):
    """Every event with its latest status and result filled in, oldest first."""
    E = {}
    for l in lines(pd):
        if "of" not in l: E[l["id"]] = dict(l)
        elif l["of"] in E: E[l["of"]].update({k: l[k] for k in ("status", "result") if k in l})
        if l.get("closes") in E: E[l["closes"]]["status"] = "approved"
    return list(E.values())


def pending(pd): return [e for e in history(pd) if e["status"] == "pending"]


def paused(pd): return next((l["paused"] for l in reversed(lines(pd)) if "paused" in l), False)


def locks(pd):
    """The names of the dimensions the user locked: an AI change of one is refused."""
    L = {}
    for l in lines(pd): L.update(l.get("lock") or {})
    return [n for n, on in L.items() if on]


def lock(pd, name, on):
    """The user's lock on dimension `name`, on or off."""
    with locked(pd):
        d = next((x for x in dims.read(pd) if x["name"] == name), None)
        if d is None: raise Refused(f"This part has no dimension named {name}.")
        v = f"{d['label']} ({name})"
        return _append(pd, who="user", what=f"{v} locked at {dims.fmt(d['value'])} {d['unit']}, do not change it" if on else f"{v} unlocked", before={}, after={}, reason="", result=None, status="done", lock={name: bool(on)})


def unlocked(pd, names):
    """Refuses an AI change of a locked dimension."""
    if k := [n for n in names if n in locks(pd)]: raise Refused(f"The user locked {', '.join(k)} on this part, so this change was not made; work with the other dimensions, or ask them to unlock it.")


def result(pd, eid, res):
    """What came of event `eid`, once known (numbers, or an error)."""
    with locked(pd): return _append(pd, of=eid, result=res)


# ---------------------------------------------------------------- state and patches
def _bare(v):
    """A list of rows without the page's note on how a load is typed (defineBy): that alone is no difference."""
    return [_bare(x) for x in v] if isinstance(v, list) else {k: _bare(x) for k, x in v.items() if k != "defineBy"} if isinstance(v, dict) else v


def _off(off, was, S):
    """The section "off" of a setup `was`, now that the setup is `S`. Where somebody else changed the rows (the AI, a program), the ones that are off or wait for a face stay behind the new ones."""
    waits = lambda x: isinstance(x, dict) and (x.get("suppressed") or isinstance(x.get("region"), dict) and x["region"].get("faces") == []); out = {}
    for k, v in off.items():
        a = S.get(k)
        if a == was.get(k): out[k] = v
        elif k in ("bcs", "loads", "connections") and isinstance(v, list) and isinstance(a or [], list) and (L := [x for x in v if waits(x)]): out[k] = [*(a or []), *L]
        elif k == "steps" and isinstance(v, list) and isinstance(a, list) and len(a) == len(v) and all(isinstance(x, dict) for x in [*a, *v]):
            L = [[r for r in x.get("loads") or [] if waits(r)] for x in v]
            if any(L): out[k] = [{**x, "loads": [*(x.get("loads") or []), *l]} if l else x for x, l in zip(a, L)]
    return out


def shown(pd, S, read=_read):
    """(ui, off): the page's copy of the setup `S` that is on disk, with its rows that are off, and what it has beyond S. (None, {}) without any."""
    if not S: return None, {}  # no setup any more: the next one starts without the rows of this one
    u = read(Path(pd) / UI); was, ui = (u.get("setup"), u.get("ui")) if isinstance(u, dict) else (None, None)
    if not (isinstance(was, dict) and isinstance(ui, dict) and isinstance(S, dict)): return None, {}
    off = _off({k: ui[k] for k in ROWS if k in ui and _bare(ui[k]) != _bare(was.get(k))}, was, S)
    return ui if was == S else {**S, **off} if off else None, off


def _snap(pd, read=_read):
    """The part as it stands on disk. A damaged file counts as unchanged: nobody took its values away."""
    pd = Path(pd); d = {s: read(pd / f) for s, f in JSONS.items()}
    if any(not isinstance(v, dict) and (pd / JSONS[s]).exists() for s, v in d.items()): was = _known(pd) or {}; d = {s: v if isinstance(v, dict) else was.get(s) if (pd / JSONS[s]).exists() else None for s, v in d.items()}
    b = read(pd / "brief.json"); return {**{s: v or {} for s, v in d.items()}, "off": shown(pd, d["setup"] or {}, read)[1], "kept": k if isinstance(k := read(pd / KEPT), dict) else {}, "files": {n: s for n in FILES if (s := _sha(pd / n))}, **{s: {k: b[k] for k in K if b.get(k)} if isinstance(b, dict) else (_known(pd) or {}).get(s, {}) for s, K in BRIEF.items()}}


def _diff(a, b):
    """(before, after): per section only the keys that differ. A key missing in `before` was not there, a key missing in `after` is gone."""
    A, B = {}, {}
    for s in ("params", "setup", "off", "kept", "files", *BRIEF):
        if s not in a or s not in b: continue  # a state kept before that section was part of it
        ks = [k for k in {**a[s], **b[s]} if a[s].get(k) != b[s].get(k) or (k in a[s]) != (k in b[s])]
        if ks: A[s], B[s] = {k: a[s][k] for k in ks if k in a[s]}, {k: b[s][k] for k in ks if k in b[s]}
    return A, B


def _patched(state, frm, to):
    """`state` with a patch applied: the keys of `to` set, the keys only `frm` has removed."""
    out = {s: dict(v) for s, v in state.items()}
    for s in {**frm, **to}:
        out.setdefault(s, {})
        for k in frm.get(s, {}): out[s].pop(k, None)
        out[s].update(to.get(s, {}))
    return out


def _known(pd):
    """The state after the log's last event (None: this part was never logged). Kept in a file; events newer than the file are applied to it."""
    d = _read(Path(pd) / STATE)
    if not d: return None
    st = d["state"]
    for l in lines(pd, d["id"]):
        if l.get("status") == "done": st = _patched(st, l["before"], l["after"])
    return st


def stands(pd):
    """Whether the shape on disk is the one after the log's last event. Not while a new shape is being written: it has no event yet, and what is solved from it belongs to no step."""
    old = _known(pd); new = old and _snap(pd); return not old or old["files"] == new["files"] and all(new["params"].get(k) == v for k, v in old["params"].items())


def solved(pd, f, read=_read):
    """The setup the result file `f` was solved with, as its run read it (jobs.solved_setup): a change made while it ran is not in it. None when none was kept for it: a run
    without jobs.py, or a result put back from History."""
    k = Path(pd) / ".mcp" / "solved-setup.json"; return read(k) if k.is_file() and k.stat().st_mtime_ns >= f.stat().st_mtime_ns else None


def current(con, pd, aside=None):
    """True when the part's own last result was solved for the shape and the setup it has now. aside: the folder where a check under way put it (jobs.aside)."""
    f = (aside or pd) / "results.json"
    return f.is_file() and (aside is not None or con.own_results(pd) is not None) and setup_kept_since(pd, f.stat().st_mtime, shape=bool(con.geom_newer(pd, aside is not None)), read=con.rj, solved=solved(pd, f, con.rj))


def _at(pd, t, now):
    """The part's state at time `t`, going back from its state `now`."""
    at = datetime.fromtimestamp(t).isoformat(timespec="milliseconds")
    for l in reversed([l for l in lines(pd) if l.get("status") == "done" and l["time"] > at]): now = _patched(now, l["after"], l["before"])
    return now


def setup_of(pd, f):
    """The setup the result file `f` belongs to: the one its run kept, else the one the part had when it was written."""
    S = solved(pd, f); return S if isinstance(S, dict) else _at(pd, f.stat().st_mtime, _snap(pd)).get("setup")


def setup_kept_since(pd, t, shape=False, read=_read, solved=None):
    """Whether the setup still says what it said at time `t` (seconds since 1970). Probes only read a result; topology and optimize are wishes for the next shape. None of them counts.
    shape: the dimensions and the geometry sources too, by what they hold and not by when they were written, so a part that was put back counts as kept.
    read: reads a JSON file, for a caller that keeps what one request has read. solved: the setup itself, when the run kept it (solved()): then the log is asked for the shape only."""
    if shape:
        with locked(pd): _sync(pd)
    new = _snap(pd, read); old = _at(pd, t, new); own = lambda s: {k: v for k, v in s["setup"].items() if k not in ("probes", "topology", "optimize")}
    if isinstance(solved, dict): old = {**old, "setup": solved}
    return own(old) == own(new) and (not shape or (old["params"], old["files"]) == (new["params"], new["files"]))


def renewed(pd, S):
    """(S, names): the setup S as it has to be saved now. A region or load that still says the plane or the cylinder by which an edit of the shape found its face (stepedit.by_id) gets the face
    numbers that edit gave it: S is a copy from before the edit, and its place may be another face today. names: what was renewed."""
    was, names = {}, []; place = lambda v: isinstance(v, dict) and bool({"plane", "cylinder"} & {*v}); key = lambda at, v: (at, json.dumps(v, sort_keys=True))
    def pairs(a, b, at, shape):
        if place(b): was.pop(key(at, b), None)  # said again, for example by an undo: it is no old copy
        if shape and place(a) and isinstance(b, dict) and "faces" in b and not place(b): was[key(at, a)] = b
        elif isinstance(a, dict) or isinstance(b, dict):
            a, b = (x if isinstance(x, dict) else {} for x in (a, b))
            for k in {**a, **b}: pairs(a.get(k), b.get(k), (*at, k), shape)
        elif isinstance(a, list) or isinstance(b, list):
            a, b = (x if isinstance(x, list) else [] for x in (a, b))
            for i in range(max(len(a), len(b))): pairs(a[i] if i < len(a) else None, b[i] if i < len(b) else None, (*at, i), shape)
    for l in lines(pd):
        if l.get("status") != "done": continue
        if "inputs/part.step" in {**l["before"].get("files", {}), **l["after"].get("files", {})}: was.clear()  # another file: a place is one in the new file
        pairs(l["before"].get("setup"), l["after"].get("setup"), (), _shape(l))
    def walk(v, at):
        if place(v) and (b := was.get(key(at, v))): names.append(".".join(map(str, at))); return b
        return {k: walk(x, (*at, k)) for k, x in v.items()} if isinstance(v, dict) else [walk(x, (*at, i)) for i, x in enumerate(v)] if isinstance(v, list) else v
    return (walk(S, ()) if was else S), names


def _put(pd, old, new):
    """Writes the sections of `new` that differ from `old`."""
    pd = Path(pd)
    for n in FILES:
        a, b = old["files"].get(n), new["files"].get(n)
        if a == b: continue
        if b is None: (pd / n).unlink(missing_ok=True); continue
        k = pd / ".mcp" / "kept" / b
        if not k.exists() or hashlib.sha1(k.read_bytes()).hexdigest() != b: raise Refused(f"The {n.split('/')[-1]} of that step is no longer kept, so it cannot be put back.")
        (pd / n).parent.mkdir(exist_ok=True); tmp = pd / (n + ".new"); shutil.copyfile(k, tmp); oskit.flush(tmp); oskit.patient(os.replace, tmp, pd / n)
    for s, f in JSONS.items():
        if old[s] == new[s]: continue
        if new[s] or s == "params": _save(pd / f, new[s])  # no value left is a change of the shape too: a file that is gone has no time, so a result of the values before would still count
        else: (pd / f).unlink(missing_ok=True)
    if (old["setup"], old.get("off")) != (new["setup"], new.get("off")):
        if new.get("off"): _save(pd / UI, {"setup": new["setup"], "ui": {**new["setup"], **new["off"]}})
        else: (pd / UI).unlink(missing_ok=True)
    if old.get("kept") != new.get("kept"):
        if new.get("kept"): _save(pd / KEPT, new["kept"])
        else: (pd / KEPT).unlink(missing_ok=True)
    if (S := [s for s in BRIEF if old[s] != new[s]]) and isinstance(b := _read(pd / "brief.json"), dict): _save(pd / "brief.json", {**{k: v for k, v in b.items() if not any(k in BRIEF[s] for s in S)}, **{k: v for s in S for k, v in new[s].items()}})


def _log(pd, who, what, old, new, reason="", faces=None, **more):
    """Appends the event for old -> new (already on disk) and moves the known state on. None when nothing differs. faces: the face table of the step the part goes back to."""
    A, B = _diff(old, new); d = _read(Path(pd) / STATE) or {}; F = {k: d[k] for k in ("faces", "back") if d.get(k)}
    if F and (faces or _shape({"before": A, "after": B})): more["faces"] = F["faces"]
    if faces: F = {"faces": faces, "back": True}
    if not (A or B):
        if faces: _save(Path(pd) / STATE, {**d, **F})  # the same shape under other numbers
        return None
    e = _append(pd, who=who, what=what or words(pd, A, B, who=who), before=A, after=B, reason=reason or "", result=None, status="done", **({"lines": lines_of(A, B)} if "setup" in {**A, **B} else {}), **more)
    if "setup" in {**A, **B} and not faces and not {"undo", "to"} & {*more}: import areas; areas.placed(pd, new["setup"], old["setup"], _shape(e))  # a step back brings an area back where it was put then
    _keep(pd, new["files"]); _save(Path(pd) / STATE, {"id": e["id"], "state": new, **F})
    return e


def _sync(pd, who="outside", what="", reason="", opens=False, faces=None):
    """The state on disk, after logging what differs from the last known one. The first call of a part only records where it stands. So does its first shape when it is a file that was opened (opens) or put there from outside: History starts there."""
    cur, old = _snap(pd), _known(pd)
    if old is None or (opens or who == "outside") and not old["files"] and cur["files"] and not last_id(pd): _keep(pd, cur["files"]); _save(Path(pd) / STATE, {"id": last_id(pd), "state": cur, **_faces(pd, {})}); return cur, None
    if new := {s: cur[s] for s in ("off", "kept", *BRIEF) if s not in old}: old.update(new); d = _read(Path(pd) / STATE); _save(Path(pd) / STATE, {**d, "state": {**d["state"], **new}})
    if not _shape(dict(zip(("before", "after"), _diff(old, cur)))):  # the shape is the known one, so the table on disk is its own
        d = _read(Path(pd) / STATE); F = _faces(pd, d)
        if F != {k: d[k] for k in ("faces", "back") if d.get(k)}: _save(Path(pd) / STATE, {"id": d["id"], "state": d["state"], **F})
    return cur, _log(pd, who, what, old, cur, reason, faces)


# ---------------------------------------------------------------- damaged files
def damaged(pd):
    """The part's files that cannot be read any more, [] for a sound part: {"file", "text": one or two sentences, "good": the last good content, None when none
    is kept, "from"} for the setup and the dimensions, {"file", "text", "missing"} for the history."""
    pd = Path(pd); out = []
    for s, f in JSONS.items():
        if not _bad(pd / f): continue
        what, src = "dimensions" if s == "params" else "setup", "history"; g = (_known(pd) or {}).get(s)
        if not g and s == "setup": g, src = _read(pd / ".mcp" / "solved-setup.json"), "solved"
        g = g if isinstance(g, dict) and g else None
        out.append({"file": f, "good": g, "from": g and src, "text": f"{f} of this part is damaged and cannot be read, for example after a power cut. " + (f"No earlier {what} {'is' if s == 'setup' else 'are'} kept, so save the {what} again." if g is None else
            f"The last good {what}{', the one of the last finished run,' if src == 'solved' else ''} can be put back.")})
    if m := missing(pd):
        n = sum(b - a + 1 for a, b in m)
        out.append({"file": LOG, "missing": m, "text": f"The history of this part ({LOG}) is damaged: {n} {'entry' if n == 1 else 'entries'} cannot be read (number {', '.join(str(a) if a == b else f'{a} to {b}' for a, b in m)}). "
            "The part itself is whole and the other entries are kept; it cannot go back to a step before the lost ones."})
    return out


def restore(pd, who="user"):
    """Puts the last good setup and dimensions back over damaged files. Returns the event."""
    with locked(pd):
        D = [d for d in damaged(pd) if "good" in d]; G = [d for d in D if d["good"]]
        if not G: raise Refused(D[0]["text"] if D else "No file of this part is damaged.")
        old, _ = _sync(pd)
        for d in G: _save(Path(pd) / d["file"], d["good"])
        A, B = _diff(old, new := _snap(pd))
        e = _append(pd, who=who, what=f"{' and '.join(d['file'] for d in G)} was damaged: the last good one put back", before=A, after=B, reason="", result=None, status="done")
        _save(Path(pd) / STATE, {**(_read(Path(pd) / STATE) or {}), "id": e["id"], "state": new}); return e


# ---------------------------------------------------------------- words
def _leaves(a, b, at):
    """[(path, old, new)] of the values that differ, None for one that is not there."""
    if isinstance(a, dict) and isinstance(b, dict): return [x for k in {**a, **b} if a.get(k) != b.get(k) for x in _leaves(a.get(k), b.get(k), f"{at}.{k}" if at else str(k))]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and not all(dims.num(x) for x in a + b): return [x for i, (p, q) in enumerate(zip(a, b)) if p != q for x in _leaves(p, q, f"{at}[{i}]")]
    return [(at, a, b)]


def _filled(S):
    """A setup with the numbers the library has for each material name, so a name alone and the same name with its library numbers are one and the same."""
    def m(x):
        try: return {**x, "material": materials.fill(x["material"])} if isinstance(x, dict) and isinstance(x.get("material"), (str, dict)) else x
        except (ValueError, TypeError): return x
    return {**m(S), **({"mating_parts": [m(x) for x in S["mating_parts"]]} if isinstance(S.get("mating_parts"), list) else {})}


def _pair(a, b):
    """Both halves of a setup change, filled. A usual value that one of them leaves out and the other writes down is no change, unless nothing else is there to tell."""
    a, b = _filled(a), _filled(b); A, B = dict(a), dict(b)
    if isinstance(a.get("mesh"), dict) and isinstance(b.get("mesh"), dict): A["mesh"], B["mesh"] = ({"refine": 1.5, **x["mesh"]} for x in (a, b))
    if a and (a.get("analysis") or "static") == (b.get("analysis") or "static"): A.pop("analysis", None); B.pop("analysis", None)
    return (A, B) if A != B else (a, b)


def lines_of(before, after):
    """[[path, old, new]] of the setup values that really differ between two halves of an event, for a card that must not hide one."""
    return [list(x) for x in _leaves(*_pair(before.get("setup", {}), after.get("setup", {})), "")]


FILE_WORDS = {"inputs/part.step": "Uploaded shape", "cad/part.py": "Shape script", "cad/recon.npz": "Outline of the lighter shape"}
def words(pd, before, after, most=6, who=None):
    """A change in one line, in the words of the page (changes.py): "Plate thickness 8 -> 9", "Force on Face 6 500 N -> 600 N". who: "user" for a change made on the page."""
    try: D = dims.read(pd)  # a dimension cad/params.json does not name has its default
    except dims.DimsError: D = []
    R = (_read(Path(pd) / JSONS["setup"]) or {}); R = R.get("regions") if isinstance(R, dict) else {}; a, b = before.get("setup", {}), after.get("setup", {})
    out = changes.params(D, before.get("params", {}), after.get("params", {})) + (changes.setup(*_pair(a, b), R if isinstance(R, dict) else {}, who == "user") if _filled(a) != _filled(b) else [])
    if "off" in {**before, **after} and not (a or b): S = _read(Path(pd) / JSONS["setup"]) or {}; out += changes.setup({**S, **before.get("off", {})}, {**S, **after.get("off", {})}, R if isinstance(R, dict) else {}, who == "user")
    F, G = before.get("files", {}), after.get("files", {}); out += [f"{FILE_WORDS.get(n, 'A file of the part')} {'replaced' if n in F else 'added'}" for n in G] + [f"{FILE_WORDS.get(n, 'A file of the part')} removed" for n in F if n not in G]
    if "process" in {**before, **after}: p, q = ((x.get("process") or {}).get("process") or (x.get("process") or {}).get("process_key", "").replace("_", " ") for x in (before, after)); out += [f"Process: {p} -> {q or 'none chosen'}" if p else f"Process: {q}"]
    if "print" in {**before, **after}: out += changes.printed(before.get("print", {}), after.get("print", {}), b)
    if not out: return "Material numbers from the library added" if "setup" in after else "Values written down, none changed"
    return "; ".join(out[:most]) + (f"; and {len(out) - most} more" if len(out) > most else "")


# ---------------------------------------------------------------- who may change what
def _open(f):  # held open by nobody else -> None
    h = oskit.open_lock(f)
    try: return oskit.try_lock(h)
    finally: h.close()


def page_open(pd):
    """True while a page holds a live event stream of this part: its server holds the lock file for as long, and the OS lets go of it if that server dies.
    Call it with the part's change lock held, so two that ask at once do not take each other for a page."""
    f = Path(pd) / PAGE_LOCK
    return f.exists() and not _open(f)


def dragging(pd):
    """The names of the dimensions the user is dragging on an open page now."""
    d = _read(Path(pd) / PAGE); n = d.get("drag") if isinstance(d, dict) else None
    return list(n) if n and page_open(pd) else []


def guarded(S):
    """The part of a setup the user confirms: loads (heat, shaking and shock too), supports, material and the limits the part has to meet, with every region name replaced by the region it stands for."""
    S = _filled(S); R = S.get("regions") if isinstance(S.get("regions"), dict) else {}
    def w(v, seen=()):
        if isinstance(v, str) and v in R and v not in seen: return w(R[v], seen + (v,))
        if isinstance(v, list): return [w(x, seen) for x in v]
        return {k: x if k in ("name", "type") else w(x, seen) for k, x in v.items()} if isinstance(v, dict) else v
    out = {k: w(S[k]) for k in GUARDED if S.get(k)}
    for k, sub in (("frame", ("supports", "loads")), ("fatigue", ("Sf_MPa", "Sut_MPa", "sf_required")), ("fdm", ("sf_required",))):  # a tube frame's supports and loads, the material strengths of a fatigue block, and the factors these two need
        if isinstance(S.get(k), dict): out.update({f"{k}.{n}": S[k][n] for n in sub if S[k].get(n)})
    c, P = out.get("criteria"), S.get("probes")
    if isinstance(c, dict) and isinstance(P, dict) and isinstance(n := c.get("stress_probe"), str) and n in P: out["criteria"] = {**c, "stress_probe": w(P[n])}  # what the stress is read from, not what it is called
    return out


def _keys(e): return {(s, k) for p in (e["before"], e["after"]) for s, v in p.items() if s not in ("off", "kept") for k in v}  # a row that is off follows the setup


def _user_wins(pd, A, B):
    """An AI change never lands on something the user changed after the AI last looked, or is dragging now."""
    mine = _keys({"before": A, "after": B}); unlocked(pd, [k for s, k in mine if s == "params"])
    if d := [n for n in dragging(pd) if ("params", n) in mine]: raise Refused(f"The user is changing {', '.join(d)} right now, so this change was not made; call again when they are done.")
    seen = (_read(Path(pd) / SEEN) or {}).get("id", 0)
    for e in reversed(lines(pd, seen)):
        if e.get("who") == "user" and e.get("status") == "done" and (both := _keys(e) & mine):
            raise Refused(f"The user changed {', '.join(sorted(k for _, k in both))} since you last looked at this part ({e['what']}), so your change was not made; ask them before you change it again.")


def hold_ai(pd):
    """Refuses an AI step that cannot wait on a card (a new STEP file, an optimisation) while the user has AI changes paused."""
    if paused(pd): raise Refused("The user paused AI changes on this part, so nothing was changed; wait until they resume.")


# ---------------------------------------------------------------- changes
def change(pd, who, params=None, setup=None, what="", reason="", confirm=0, **more):
    """The one way to change dimensions (`params`: only the changed ones) or the setup (`setup`: the whole new one). Returns the event: status "done", or
    "pending" when an AI change has to wait for the user; None when nothing differs. Refused or dims.DimsError: nothing was changed."""
    with locked(pd):
        cur, _ = _sync(pd)
        new = {**cur, "params": {**cur["params"], **(params or {})}, "setup": cur["setup"] if setup is None else json.loads(json.dumps(setup))}; new["off"] = _off(cur["off"], cur["setup"], new["setup"])
        if params: dims.check(pd, params)
        A, B = _diff(cur, new); again = [s for s, v in (("params", params), ("setup", setup)) if v is not None and _bad(Path(pd) / JSONS[s])]  # damaged on disk: written although the values are the last good ones
        if not (A or B):
            for s in again: _save(Path(pd) / JSONS[s], new[s])
            return None
        if who == "ai":
            _user_wins(pd, A, B)
            is_open, held = page_open(pd), paused(pd)
            ask = held or ("setup" in {**A, **B} and guarded(cur["setup"]) != guarded(new["setup"]) and (bool(cur["setup"]) or is_open))
            card = next((e for e in pending(pd) if e["id"] == confirm), None) if confirm else None
            if confirm and ask:
                if is_open: raise Refused(f"The page of this part is open, so only the user's click there counts; change {confirm} waits for it.")
                if held: raise Refused("The user paused AI changes on this part, so a confirmation in the chat does not count; wait until they resume.")
                if card is None: raise Refused(f"There is no open change {confirm} on this part; send the change without confirm first.")
                if card["asked"] == "chat" and (card["before"], card["after"]) == (A, B): ask, more = False, {**more, "closes": confirm, "confirmed": "chat"}
            if ask:
                asked = "page" if is_open or held else "chat"
                for e in pending(pd):
                    if (e["before"], e["after"], e["asked"]) == (A, B, asked): return e  # the same change again: the card that already waits
                    if _keys(e) & _keys({"before": A, "after": B}): _append(pd, of=e["id"], status="replaced")
                return _append(pd, who=who, what=what or words(pd, A, B, who=who), before=A, after=B, reason=reason or "", result=None, status="pending", asked=asked, lines=lines_of(A, B), **({"held": True} if held else {}), **more)
        _put(pd, cur, new)
        for s in again: _save(Path(pd) / JSONS[s], new[s])
        return _log(pd, who, what, cur, new, reason, **more)


@contextmanager
def writes(pd, who, what="", reason="", files=(), opens=False, faces=None):
    """Around code that writes the part's files itself: what it changed is one event of `who`, in the yielded dict under "event" afterwards. An AI block does
    not start while AI changes are paused, or when it replaces one of `files` that the user changed since the AI last looked. opens: a STEP file is opened; the first one is where History starts, no step.
    faces: the face table that comes back with what the code puts back (table_of)."""
    out = {"event": None}
    with locked(pd):
        if who == "ai": hold_ai(pd)
        _sync(pd)
        if who == "ai": _user_wins(pd, {}, {"files": dict.fromkeys(files)})
        try: yield out
        finally: out["event"] = _sync(pd, who, what, reason, opens, faces)[1]


def record(pd, who, what=""):
    """Logs what a long run changed in the part's files, after it ended; None when it changed nothing."""
    with locked(pd): return _sync(pd, who, what)[1]


def decide(pd, eid, yes):
    """The user's click on a waiting change. Approved: the change is made now. Returns the new event or status line."""
    with locked(pd):
        cur, _ = _sync(pd); e = next((x for x in pending(pd) if x["id"] == eid), None)
        if e is None: raise Refused(f"Change {eid} is not waiting any more.")
        if not yes: return _append(pd, of=eid, status="declined", who="user")
        if e.get("script"): return _append(pd, who=e["who"], what=e["what"], before={}, after={}, reason="", result=None, status="done", closes=eid, confirmed="click")  # leave to run the AI's CAD script (cadscript.py)
        if any(cur[s].get(k) != e["before"].get(s, {}).get(k) for s, k in _keys(e)):
            _append(pd, of=eid, status="replaced"); raise Refused("The part changed since this was suggested, so it was not applied. Ask your AI to suggest it again.")
        dims.check(pd, e["after"].get("params", {}))
        new = _patched(cur, e["before"], e["after"]); new["off"] = _off(cur["off"], cur["setup"], new["setup"]); _put(pd, cur, new)
        return _log(pd, e["who"], e["what"], cur, new, e["reason"], closes=eid, confirmed="click")


def pause(pd, on):
    with locked(pd): return _append(pd, who="user", what="AI changes paused" if on else "AI changes resumed", before={}, after={}, reason="", result=None, status="done", paused=bool(on))


def _stacks(L):
    """({event id: the changes in effect after it, oldest first}, the last one): an Undo takes one out, going to a step takes that step's."""
    at, st = {0: ()}, ()
    for e in L:
        if e.get("status") != "done" or not (e["before"] or e["after"]): continue
        st = at.get(e["to"], ()) if "to" in e else tuple(i for i in st if i != e["undo"]) if "undo" in e else st + (e["id"],)
        at[e["id"]] = st
    return at, st


def undo(pd, who="user", only=None):
    """Takes back the last change still in effect. only: the change a message offered to take back, refused when another one came after it."""
    with locked(pd):
        cur, _ = _sync(pd); L = lines(pd); st = _stacks(L)[1]
        if not st: raise Refused("There is nothing to undo.")
        if only is not None and st[-1] != only: raise Refused("The part changed again after this. Go back to a step in History instead.")
        e = next(x for x in L if x["id"] == st[-1]); new = _patched(cur, e["after"], e["before"]); _put(pd, cur, new)
        return _log(pd, who, f"Undo: {e['what']}", cur, new, faces=e.get("faces"), undo=e["id"])


def now_at(pd):
    """The change the part stands at, the one the page shows as its step: the last one still in effect, 0 without any."""
    with locked(pd): _sync(pd); return (_stacks(lines(pd))[1] or (0,))[-1]


def step(pd):
    """The step the part stands at now (0: before the first one), for go_to."""
    with locked(pd): _sync(pd); return max(_stacks(lines(pd))[0])


def revision(pd):
    """(number, time) of the step the part stands at, as History counts them; (0, "") at the start."""
    L = lines(pd); st = _stacks(L)[1]; E = [e for e in L if e.get("status") == "done" and (e["before"] or e["after"]) and not {"undo", "to"} & {*e}]
    return next(((i, e["time"][:16].replace("T", " ")) for i, e in enumerate(E, 1) if st and e["id"] == st[-1]), (0, ""))


def go_to(pd, eid, who="user", what=""):
    """Puts the part back as it stood right after event `eid` (0: before the first one)."""
    with locked(pd):
        cur, _ = _sync(pd); L = [e for e in lines(pd) if e.get("status") == "done"]; at = _stacks(L)[0]
        if any(b > eid for _, b in missing(pd)): raise Refused(f"The history after step {eid} is damaged, so the part cannot go back to it.")
        if eid not in at: raise Refused(f"There is no step {eid} to go to.")
        new = cur
        for e in reversed(L):
            if e["id"] > eid: new = _patched(new, e["after"], e["before"])
        _put(pd, cur, new)
        faces = next((e.get("faces") for e in L if e["id"] > eid and (_shape(e) or e.get("faces"))), None)  # the table before the first change of the shape after that step
        return _log(pd, who, what or (f"Back to step {eid}" if eid else "Back to the start"), cur, new, faces=faces, to=eid)


def failed(pd, e, why):
    """The geometry could not be built with change `e` (`why`: one sentence): the dimensions that still hold its values go back. Dimensions changed again since then stay."""
    with locked(pd):
        cur, _ = _sync(pd); A, B = e["before"].get("params", {}), e["after"].get("params", {}); ks = [k for k in B if cur["params"].get(k) == B[k]]
        _append(pd, of=e["id"], result={"ok": False, "error": why})
        if not ks: return None
        new = _patched(cur, {"params": {k: B[k] for k in ks}}, {"params": {k: A[k] for k in ks if k in A}}); _put(pd, cur, new)
        return _log(pd, "engine", f"Put back: {e['what']}", cur, new, why, **({"undo": e["id"]} if len(ks) == len(B) else {}))


# ---------------------------------------------------------------- what the AI is told
def _said(pd, seen, shown=()):
    """What the user wrote or answered on the page since the AI's last call: (sentences, the names now seen). An answer given in the chat is known there, and what the tool's own reply lists (`shown`) too."""
    P = Path(pd); names = sorted(f"{d}/{f.stem}" for d, g in (("notes", "n-*.json"), ("answers", "q-*.json")) for f in (P / d).glob(g)); new = [n for n in names if n not in seen]; out = []
    gone = (_read(P / "notes/status.json") or {}) if new else {}
    for n in new:
        d, i = n.split("/"); r = _read(P / f"{n}.json") or {}
        if d in shown: continue
        if d == "answers" and r.get("via") != "chat": out.append(f"The user answered {i}: {r.get('answer')}" + (f" ({r['reason']})" if r.get("reason") else "") + ".")
        elif d == "notes" and i not in gone:
            a = r.get("anchor") or {}; at = f" about face {a['face']}" if "face" in a else f" about the point {a['point']}" if "point" in a else ""
            out.append(f"The user {'says' if r.get('kind') else 'asks'}{at}: \"{str(r.get('text'))[:2000]}\"{' It holds until the user takes it back.' if r.get('kind') else ''} Answer it with reply_to_note, note_id {i}.")
    return out, names


def news(pd, shown=()):
    """What the user changed, decided, asked or answered since the AI's last call, for its next tool reply ("" when nothing), and the AI has now seen it."""
    with locked(pd):
        f = Path(pd) / SEEN; was = _read(f) or {}; since = was.get("id", 0); L = lines(pd, since) if (Path(pd) / LOG).exists() else []; said, names = _said(pd, set(was.get("said") or []), shown)
        if was and "said" not in was: said = []  # seen by an earlier version, which did not keep these
        if not L and names == was.get("said"): return ""
        E = {e["id"]: e for e in history(pd)} if L else {}; out = []
        for l in L:
            if l.get("confirmed") == "click": out.append(f"approved change {l['closes']} ({l['what']})")
            elif l.get("status") == "declined" and l["of"] in E: out.append(f"declined change {l['of']} ({E[l['of']]['what']})")
            elif l.get("who") == "user" and "of" not in l: out.append(l["what"])
            elif l.get("who") == "outside": out.append(f"{l['what']} (edited outside Ratchet)")
        _write(f, {"id": L[-1]["id"] if L else since, "said": names})
        if not out: return "\n".join(said)
        return "".join(f"{x}\n" for x in said) + "Since your last call the user changed this part: " + "; ".join(out[-NEWS_MAX:]) + (f" (and {len(out) - NEWS_MAX} earlier changes)" if len(out) > NEWS_MAX else "") + ". Keep these; ask before you change them back."


def waiting_words(e, again):
    """The tool reply for a change that waits. `again`: how to send it once more."""
    w = f"Change {e['id']} was not made yet: {e['what']}."
    if e.get("held"): return f"{w} The user paused AI changes on this part; it waits on their page as a card. Do not repeat it; the reply to your next call says what they decided."
    if e["asked"] == "page": return f"{w} Loads, supports and material change only when the user clicks: it waits on their open page as a card. Tell them, and do not confirm it yourself; a confirmation in the chat does not count while the page is open. After they approve, {again} to run it."
    return f"{w} Loads, supports and material change only when the user agrees: show them this change in the chat and ask. After they say yes, {again} with confirm={e['id']}."
