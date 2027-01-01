"""The pictures of a result are drawn when somebody asks for the first one (the report, a download, an AI): most checks are only looked at in the 3D view, and
the drawing takes some seconds and 280 MB. pics/.want names the pictures that are still owed; the process that draws them (pics.py) holds .mcp/pics.lock.
Whoever needs a picture calls wait(): it starts the drawing when nobody draws yet, and returns when the picture is there. A check from the page or over MCP starts a drawing process
at its end (soon), which loads matplotlib and waits for the first call; it keeps no file of the part open. Without matplotlib."""
import json, os, subprocess, sys, threading, time
from pathlib import Path
import oskit

WANT, LOCK, READY = ".want", "pics.lock", "pics.ready"
SETUP = "setup-pic.lock"  # held by whoever draws pics/setup.png: the drawing process after the result pictures (pics.setup_too), or the report
READY_S = 60  # so long a loaded drawing process waits for somebody to open the results; it holds some 150 MB
_DRAWS, _LOCK = {}, threading.Lock()  # {part folder: (what its last drawing was started for, the process)}
_CALLED = {}  # {part folder: when this process called a loaded drawing process}
FIELDS = ("sf", "fatigue_n", "mises", "umag", "T", "peeq", "fdm_n")  # the results that get a picture, in the order of the report


def owed(pd):
    """The names of the pictures the last result still owes, all of them until the last one is drawn."""
    try: return list(json.loads((Path(pd) / "pics" / WANT).read_text(encoding="utf-8"))["names"])
    except (OSError, ValueError, KeyError, TypeError): return []


def since(pd):
    """The time from which on the last result owes its pictures."""
    try: return (Path(pd) / "pics" / WANT).stat().st_mtime
    except OSError: return 0.0


def lock(pd, name=LOCK):
    d = Path(pd) / ".mcp"; d.mkdir(exist_ok=True); return oskit.open_lock(d / name)


def _draw(pd):
    """Starts the drawing of what is owed, once: pictures that a drawing did not bring are not owed any more, so nobody asks for them at every look."""
    want = pd / "pics" / WANT
    with _LOCK:
        try: token = json.loads(want.read_text(encoding="utf-8"))["by"]
        except (OSError, ValueError, KeyError, TypeError): want.unlink(missing_ok=True); return
        was, p = _DRAWS.get(str(pd), (None, None))
        if p is not None and p.poll() is None: return  # it is starting, or ends at its next picture
        if was == token and p.returncode: want.unlink(missing_ok=True); return  # it failed; one that stopped for a new run is drawn when its result was put back
        _DRAWS[str(pd)] = token, _run(pd, "--owed")


def _run(pd, how):
    with open(pd / ".mcp" / "pics.log", "wb") as log:
        return subprocess.Popen([sys.executable, str(Path(__file__).with_name("pics.py")), str(pd), how], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def soon(pd):
    """The solving is over and the page shows the result in a moment: a drawing process that loads now and waits READY_S for a call. Never fatal."""
    try: _run(Path(pd), "--ready")
    except OSError: pass


def stand_by(pd):
    """The drawing process says that it is there; the answer is its own mark, which a later one replaces."""
    f = Path(pd) / ".mcp" / READY; f.write_text(str(os.getpid()), encoding="utf-8"); return f.stat().st_mtime_ns


def called(pd, mark, limit=READY_S):
    """The drawing process waits for its call: True when somebody took its mark away, False when nobody came or a later process waits here."""
    f, end = Path(pd) / ".mcp" / READY, time.monotonic() + limit
    while True:
        try:
            if f.stat().st_mtime_ns != mark: return False
            if time.monotonic() > end: f.unlink(); return False
        except FileNotFoundError: return True
        except OSError: pass  # Windows: somebody is taking it away right now
        time.sleep(0.02)


def _call(pd):
    """Calls the loaded drawing process. True when there was one, or when one was called a moment ago and may not hold the lock yet."""
    try: (pd / ".mcp" / READY).unlink(); _CALLED[str(pd)] = time.monotonic(); return True
    except OSError: return time.monotonic() - _CALLED.get(str(pd), -9) < 1.5


def start(pd):
    """Has the owed pictures drawn without waiting for them: somebody opened the results and may open the report next."""
    pd = Path(pd)
    if not owed(pd): return
    with lock(pd) as f: free = oskit.try_lock(f)
    if free and not _call(pd): _draw(pd)


def wait(pd, name=None, limit=120, draw=True):
    """Waits for the pictures of the last result, or for one of them (its file name). draw=False: only for a process that is drawing."""
    pd, end = Path(pd), time.monotonic() + limit
    while (names := owed(pd)) and (name is None or name in names and not (pd / "pics" / name).is_file()) and time.monotonic() < end:
        with lock(pd) as f: free = oskit.try_lock(f)
        if free:
            if not draw: return
            try: _call(pd) or _draw(pd)
            except OSError: return
        time.sleep(0.03)


def base(vz):
    """The start of a drawing's picture names: fine-mode-1-umag.png, fine-mode-2-umag.png, fine-rev-umag.png (no double dash). Mode 1 is named like the other modes, not fine-umag.png."""
    return f"{vz['tag']}-mode-{vz['mode']}" if vz.get("mode") and "--" not in vz["tag"] else vz["tag"].replace("--", "-")


def shown(vz, fields=FIELDS):
    """The results of one drawing (viz/<tag>.json) that get a picture. No extremes: every node is excluded, there is nothing to label."""
    return [f for f in fields if len(vz.get("fields", {}).get(f, ())) and f in (vz.get("extremes") or {})]


def names(files):
    """The pictures of a result, in the order of pics.tags: the drawing itself, its modes, then the deflection of each other load step. files: what viz.main writes, the drawing itself first."""
    first, *more = files; mode = lambda v: int(v["tag"].rsplit("--mode-", 1)[1]); steps = [v for v in more if "--mode-" not in v["tag"]]
    order = [(v, FIELDS) for v in (first, *sorted((v for v in more if "--mode-" in v["tag"]), key=mode))] + [(v, ("umag",)) for v in sorted(steps, key=lambda v: v["tag"] + ".json")]
    return [f"{base(v)}-{f}.png" for v, fields in order for f in shown(v, fields)]


def owe(pd, names):
    """The end of a check says which pictures its result has: wait() has them drawn."""
    f = Path(pd) / "pics" / WANT; f.parent.mkdir(exist_ok=True); oskit.save(f, json.dumps({"by": f"{os.getpid()} {time.time_ns()}", "names": names}))


def wanted(pd, token):
    """A call that says whether that drawing is still wanted: not once a new run has cleared the pictures."""
    f = Path(pd) / "pics" / WANT
    def still():
        try: return json.loads(f.read_text(encoding="utf-8"))["by"] == token
        except (OSError, ValueError, KeyError, TypeError): return False
    return still
