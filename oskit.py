"""Cross-platform helpers for the local app (Windows, macOS, Linux): the one-run-at-a-time engine lock, child process
groups and their cleanup, and the localhost check both web servers apply to every request.
engine.py, topo.py, jobs.py, mcp_server.py and console/server.py use these instead of fcntl, killpg or sh."""
import functools, json, os, subprocess, sys, threading, time
from pathlib import Path

import contract

# Ratchet's own Python only makes small products and small solves. Shared out over threads (OMP_NUM_THREADS set to 2 or more for the solver), each of them waits for a helper, and with
# other programs on every core thousands of them took minutes. Read at the first product of each thread, so it is for the engine and the live worker, which start from here, and once more for a kept process that takes over
# somebody's environment (check.become). The solver's threads are its own setting
def few_threads(): os.environ.setdefault("BLIS_NUM_THREADS", "1")
few_threads()
def _no_wmi(*_): raise OSError("not asked")
if os.name == "nt": import platform; platform._wmi_query = _no_wmi; platform._syscmd_ver = lambda system="", release="", *_: (system, release, "%d.%d.%d" % sys.getwindowsversion()[:3])  # Python names the Windows version through a service (0.3 s and more), else through a cmd window, and `import gmsh` asks for it in every engine and mesher process. Without both it reads the number from Windows itself, at once
LOOPBACK = ("localhost", "127.0.0.1", "[::1]")


@functools.cache  # asking takes 12 ms
def physical_cores():
    """The computer's cores without hyper-threads, 0 when nobody knows."""
    try: import psutil; return int(psutil.cpu_count(logical=False) or 0)
    except Exception: return 0


def env_dll_dirs(prefix=None):
    """The folders `conda activate` / `pixi run` put first on PATH for an environment: its own DLLs (numpy's BLAS/LAPACK shims, mkl, gmsh, ccx)
    live in Library/bin, never next to python.exe. Empty off Windows, and for a Python that is not an environment (no Library/bin)."""
    if os.name != "nt":
        return []
    p = Path(prefix or sys.prefix)
    if not (p / "Library" / "bin").is_dir() and prefix is None and getattr(sys, "base_prefix", None):
        p = Path(sys.base_prefix)
    if not (p / "Library" / "bin").is_dir():
        return []
    return [str(d) for d in (p, p / "Library" / "mingw-w64" / "bin", p / "Library" / "usr" / "bin", p / "Library" / "bin", p / "Scripts", p / "bin") if d.is_dir()]


def env_bin_dirs(prefix=None):
    """Linux and macOS: an environment's programs (ccx, node) are in <env>/bin, which `pixi run` puts on PATH and a menu entry or an AI client's
    start of <env>/bin/python does not. Empty on Windows (env_dll_dirs), and for a Python that is not a conda environment."""
    p = Path(prefix or sys.prefix)
    return [str(p / "bin")] if os.name != "nt" and (p / "conda-meta").is_dir() else []


_DLL_HANDLES = []
_DLL_ADDED = set()


def fix_dll_path(prefix=None):
    """Makes an environment's python work without activation (started as <env>/python.exe or <env>/bin/python, not under `pixi run`): without Library/bin on PATH
    every numpy BLAS/LAPACK call dies with exit code 3228369023 (0xC06D007F, delay-load procedure not found). Puts the env's DLL folders first on
    PATH (every child process inherits it: the engine, the mesher, a restart) and registers them for this process. Safe to call twice.
    On Linux and macOS the env's bin folder goes first, so ccx is found.
    Runs when oskit is imported, so every program imports oskit before numpy. Returns the folders put first."""
    dirs = env_dll_dirs(prefix) or env_bin_dirs(prefix)
    if not dirs:
        return []
    old = [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    os.environ["PATH"] = os.pathsep.join(dirs + [d for d in old if os.path.normcase(d) not in {os.path.normcase(x) for x in dirs}])
    for d in dirs:
        k = os.path.normcase(d)
        if k in _DLL_ADDED:
            continue
        try:
            _DLL_HANDLES.append(os.add_dll_directory(d))
            _DLL_ADDED.add(k)
        except (OSError, AttributeError):
            pass
    load_openmp(dirs)
    return dirs


def load_openmp(dirs):
    """Windows: MKL looks for its OpenMP library by name at the first product that is worth several threads. In an environment whose folder has a long name (Ratchet in a folder of 110
    characters) it is not found any more once the CAD kernel has drawn a shape, and the process dies with 0xC06D007F. Loaded here by its full path, it is there already (1.4 ms)."""
    import ctypes
    for d in dirs if os.name == "nt" else []:
        for n in ("libomp.dll", "libiomp5md.dll"):
            if os.path.isfile(f := os.path.join(d, n)):
                try: _DLL_HANDLES.append(ctypes.WinDLL(f))
                except OSError: pass  # numpy asks again


fix_dll_path()


def lock_path():
    """The engine lock file: ENGINE_LOCK, else <data home>/engine.lock."""
    p = Path(os.environ.get("ENGINE_LOCK") or contract.data_home() / "engine.lock")
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def open_lock(path=None):
    """Opens (creating) the lock file; keep the returned file open for as long as the lock must be held."""
    return open(path or lock_path(), "a+", encoding="utf-8")


def try_lock(f):
    """Takes the exclusive lock on an open lock file without waiting; True when this process now holds it."""
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:  # BlockingIOError on POSIX, PermissionError on Windows: someone else holds it
        return False


def lock(f, poll_s=0.5):
    """Waits for the exclusive lock. It is released when the file is closed or the process exits."""
    if os.name != "nt":
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX)
        return
    while not try_lock(f):  # msvcrt has no blocking wait without a retry limit
        time.sleep(poll_s)


def lock_first(f, who):
    """Waits for the engine lock like lock(), for a run the user asked for: while it waits, a file beside the lock says so, and a live update that holds the lock makes room for it (live.request)."""
    want, t, said = lock_path() + ".want", time.time(), 0.0
    while not try_lock(f):
        if time.time() - said > 0.5:  # written again and again: a waiting run that was stopped is not waited for
            said = time.time()
            try: Path(want).write_text(f"{t}\n{who}", encoding="utf-8")
            except OSError: pass
        time.sleep(0.05)
    try: os.remove(want)
    except OSError: pass


def wanted():
    """(seconds a run has waited for the engine lock, its part folder), or None when none waits."""
    want = lock_path() + ".want"
    try:
        if time.time() - os.path.getmtime(want) > 3: return None
        t, who = Path(want).read_text(encoding="utf-8").split("\n"); return time.time() - float(t), who
    except (OSError, ValueError): return None


ROOM = 2e9  # bytes of memory that must be free for a program loaded ahead of its use


def roomy():
    """True while enough memory is free to load a program before somebody needs it."""
    try: import psutil; return psutil.virtual_memory().available >= ROOM
    except Exception: return False  # unknown: it is loaded when it is needed


def free_up():
    """A check is about to need more memory than is free: every idle live worker ends (room_asked). It waits for the one that started with this check (live.lent names it)."""
    try: Path(lock_path() + ".room").write_text("", encoding="utf-8")
    except OSError: return
    try: who = json.loads(os.environ.get("RATCHET_LIVE") or "null")
    except ValueError: return
    end = time.monotonic() + 2
    while time.monotonic() < end and alive(who): time.sleep(0.05)


def room_asked():
    """True for some seconds after a check asked for memory."""
    try: return time.time() - os.path.getmtime(lock_path() + ".room") < 3
    except OSError: return False


def cad_lock(pd):
    """One writer at a time for the files of a part's shape (cad/part.step, props.json, faces.json, facemap.json, viz/cad.json). The server's build of the shape, every engine run and
    the live worker write them from processes of their own, often at the same moment after one change. Held for the writing alone, never while something is built. Close the file to let go."""
    d = Path(pd) / ".mcp"; d.mkdir(parents=True, exist_ok=True); f = open_lock(d / "cad.lock"); lock(f, 0.01); return f


def ahead():
    """Popen keyword arguments for a short solve a user waits for. Its threads wait for each other at every step, so with other programs on every core one of them
    that loses its core holds up all: the same 4,261 node solve took 0.5 s on a free PC, 3.5 s on a full one, and 1.0 s on a full one at this priority (Windows; elsewhere only root may raise it)."""
    return {"creationflags": subprocess.ABOVE_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {}


def new_group(first=False):
    """Popen keyword arguments that start a child in its own process group, so kill_tree can stop it and its children. first: with the priority of ahead()."""
    return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | (ahead()["creationflags"] if first else 0)} if os.name == "nt" else {"start_new_session": True}


def kill_tree(pid):
    """Kills a process and every child it started (the engine, gmsh, ccx). True when the process existed."""
    import psutil
    try:
        root = psutil.Process(pid)
        try: procs = [root] + root.children(recursive=True)  # the parent first: an engine that sees its solver end starts CalculiX in its place
        except psutil.AccessDenied: procs = [root]  # its children cannot be listed: it goes alone
        if pid == os.getpid(): procs.reverse()  # a process that ends itself goes last
    except psutil.NoSuchProcess:  # also when it ends between the two lines
        return False
    killed = []
    for p in procs:
        try: p.kill(); killed.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied): pass  # it has ended, or Windows refuses this one: the others still go
    psutil.wait_procs(killed, timeout=5)
    return True


def process(pid=None):
    """What names one process for good, for a record another process reads later: {"pid", "born"}. A pid alone is given out again."""
    import psutil
    try: return {"pid": pid or os.getpid(), "born": psutil.Process(pid).create_time()}
    except psutil.NoSuchProcess: return {"pid": pid, "born": 0}  # it ended at once


def alive(who):
    """True while the very process a record names (process()) still runs."""
    import psutil
    pid, born = (who.get("pid"), who.get("born")) if isinstance(who, dict) else (None, None)
    if not isinstance(pid, int) or isinstance(pid, bool) or not isinstance(born, (int, float)): return False
    try: p = psutil.Process(pid); return abs(p.create_time() - born) < 2 and (os.name == "nt" or p.status() != psutil.STATUS_ZOMBIE)  # Windows has no zombies, and there status() reads the list of all processes: 12 ms
    except (psutil.Error, ValueError): return False


def patient(fn, *a):
    """fn(*a), tried again for a second while Windows refuses it because a reader has the file open."""
    for i in range(100):
        try: return fn(*a)
        except PermissionError:
            if i == 99: raise
            time.sleep(0.01)


def steady(fn, *a):
    """fn(*a), which reads a whole folder, done again for a second while files go from under it: a run that starts or ends moves the result and its pictures."""
    for i in range(50):
        try: return fn(*a)
        except FileNotFoundError:
            if i == 49: raise
            time.sleep(0.02)


def flush(path):
    """Forces a written file to the disk, so a power cut cannot leave it empty or half written."""
    with open(path, "r+b") as f: os.fsync(f.fileno())


def save(path, data):
    """Writes a file so that a crash or a power cut leaves the old one or the new one, never half of one. data: text or bytes."""
    path = Path(path); tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")  # several processes write the same files
    try:
        with open(tmp, "wb") as f: f.write(data.encode("utf-8") if isinstance(data, str) else data); f.flush(); os.fsync(f.fileno())
        patient(os.replace, tmp, path)
    except BaseException: tmp.unlink(missing_ok=True); raise  # a full disk too: the half file would take the last room


# --- what this process wrote itself ---
# On Windows the virus scanner reads a new file before its first open returns: 7 to 20 ms a file, whatever its size. A live update writes and reads back about fifteen files, which was a
# third of its time. So a process keeps the bytes it has just written, and reads them from memory for as long as the file on the disk is still that one.
_OWN, _OWN_LOCK, OWN_BYTES = {}, threading.Lock(), 16 << 20  # {path: (its stamp, its bytes)}, the oldest first; all of them together stay under OWN_BYTES


def _stamp(path): s = os.stat(path); return s.st_mtime_ns, s.st_size, s.st_ino


def remember(path, data):
    """The file holds `data` (bytes) now, because this process has just put it there: read() takes it from memory."""
    k = os.path.abspath(path)
    with _OWN_LOCK:
        _OWN.pop(k, None)
        try: st = _stamp(k)
        except OSError: return
        if st[1] != len(data) or len(data) > OWN_BYTES: return
        _OWN[k] = st, data; n = sum(len(b) for _, b in _OWN.values())
        while n > OWN_BYTES: n -= len(_OWN.pop(next(iter(_OWN)))[1])


def write(path, data):
    """Writes a file that this process reads again. data: text, bytes, or its pieces (bytes) one after the other: then a large file never lies in memory as a whole."""
    own, n = [], 0
    with open(path, "wb") as f:
        for b in [data.encode("utf-8")] if isinstance(data, str) else [data] if isinstance(data, (bytes, bytearray)) else data:
            f.write(b); n += len(b); own.append(b)
            if n > OWN_BYTES: own.clear()
    remember(path, (own[0] if len(own) == 1 else b"".join(own)) if n <= OWN_BYTES else b"")


def own(path):
    """The bytes of a file this process wrote and nobody changed since, else None."""
    k = os.path.abspath(path); was = _OWN.get(k)
    try:
        if was and _stamp(k) == was[0]: return was[1]
    except OSError: pass
    with _OWN_LOCK: _OWN.pop(k, None)
    return None


def read(path):
    """The bytes of a file."""
    if (b := own(path)) is not None: return b
    with open(path, "rb") as f: return f.read()


def pieces(path, size=1 << 20):
    """The bytes of a file, one piece after the other."""
    if (b := own(path)) is not None: yield b; return
    with open(path, "rb") as f:
        while b := f.read(size): yield b


def trim_memory():
    """Memory that was freed goes back to the system. Only the C library of Linux keeps it (Windows and macOS give large pieces back at once): there a check of 350,000 nodes held 250 MB that nothing used."""
    if sys.platform.startswith("linux"):
        import ctypes
        try: ctypes.CDLL(None).malloc_trim(0)
        except (OSError, AttributeError): pass  # another C library


def load(path):
    """What a JSON file says."""
    return json.loads(read(path))


def same_path(a, b):
    """True when a and b name the same folder or file as text: slash direction, case (Windows) and 8.3 short names (realpath expands them) do not matter."""
    n = lambda x: os.path.normcase(os.path.realpath(str(x)))
    return n(a) == n(b)


def cmdline_runs(pid, script, folder):
    """True when the live process pid runs `<script> <folder> ...`: one argument is the script's file name and another names this exact folder
    (compared as a path, so an 8.3 short or long form, either slash or any case on Windows all match, and part-1 never matches part-10)."""
    import psutil
    if type(pid) is not int: return False  # a damaged job file: psutil may refuse such a pid with a TypeError
    try: args = psutil.Process(pid).cmdline()
    except (psutil.NoSuchProcess, psutil.AccessDenied): return False
    return any(os.path.basename(x) == script for x in args) and any(same_path(x, folder) for x in args if x)


def local_request_ok(host, origin, port):
    """The local servers have no sign-in, so they answer only requests that come from this computer.
    host: the Host header (a page that rebinds its own name to 127.0.0.1 still sends its own name, so it is refused);
    origin: the Origin header, if any (a web page on another site sends its own origin, so it is refused)."""
    names = {f"{h}:{port}" for h in LOOPBACK} | (set(LOOPBACK) if int(port) == 80 else set())
    if (host or "").lower() not in names:
        return False
    return not origin or origin.lower() in {f"http://{n}" for n in names}
