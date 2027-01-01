"""How long Ratchet takes from the click to a usable window: every stage and every process, in 1 + 3 starts.

    <environment>/python.exe app/tests/start_times.py --out <folder>/start-windows [--part] [--starts 4]

Run it with the environment's own python, not through pixi: the Start menu entry does the same. It writes <out>.txt and <out>.json.
It copies app/ and launch.pyw into a temporary folder laid out like an installed Ratchet and starts that, with its own ports, data folder
and browser storage, so an open Ratchet, your parts and your settings are never touched. One Ratchet window at a time comes up and goes
away again. The app's code stays as it is: HOOK below, which Python loads by itself from the temporary folder, notes the moments
inside the processes. At the end the script stops, by process id and creation time, only what it started, and deletes the folder.
The whole run stops after LIMIT_S. On Linux ratchet.py is started directly, as launch.pyw is for Windows."""
import argparse
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

APP = Path(__file__).resolve().parent.parent
LAUNCH = APP.parent / "installer" / "windows" / "launch.pyw"
WINDOWS = os.name == "nt"
WORK_S, LIMIT_S, START_S = 135, 155, 40  # nothing new begins after WORK_S; at LIMIT_S everything is stopped; the longest single start
now = time.perf_counter  # one clock for all processes of a PC, on Windows and Linux

HOOK = r'''
import os, sys, time
if os.environ.get("START_MARKS"):
    _now = time.perf_counter
    _out = open(os.path.join(os.environ["START_MARKS"], "%d.txt" % os.getpid()), "a", buffering=1, encoding="utf-8")
    def mark(what, took=None, more=""):
        _out.write("%.6f\t%s\t%s\t%s\n" % (_now(), what, "" if took is None else "%.6f" % took, more))
    mark("python up", more=" ".join(sys.orig_argv[1:4]).replace("\n", " ")[:300])

    def around(owner, name, what, more=lambda a, k: ""):
        """Notes the end of each call of owner.name and how long it took."""
        whole = getattr(owner, name)
        def call(*a, **k):
            t = _now()
            mark(what + " begins", more=more(a, k))
            try: return whole(*a, **k)
            finally: mark(what, _now() - t, more(a, k))
        setattr(owner, name, call)
    if os.name == "nt":
        import _winapi
        around(_winapi, "CreateProcess", "create process", lambda a, k: str(a[1])[-120:].replace("\n", " "))
    else:
        import _posixsubprocess
        around(_posixsubprocess, "fork_exec", "create process", lambda a, k: " ".join(os.fsdecode(x) for x in a[0])[-120:].replace("\n", " "))

    def http(m):
        def more(a, k):
            h = getattr(a[0], "headers", None)
            return "%s %s %s" % (getattr(a[0], "path", ""), a[1] if len(a) > 1 else "", (h.get("User-Agent") or "")[:20] if h else "")
        around(m.BaseHTTPRequestHandler, "log_request", "answer", more)
    def edge(m):
        around(m.EdgeChrome, "__init__", "WebView2 asked for")
        around(m.EdgeChrome, "on_webview_ready", "WebView2 created")
    AFTER = {"numpy": None, "cadlink": None, "webview": lambda m: around(m, "start", "window loop"), "webview.platforms.winforms": None, "webview.platforms.gtk": None,
             "clr": None, "mcp": None, "mcp.server.mcpserver": None, "build123d": None, "http.server": http, "webview.platforms.edgechromium": edge}
    class Finder:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name not in AFTER: return None
            after = AFTER.pop(name)
            spec = next((s for f in sys.meta_path if f is not Finder and (s := f.find_spec(name, path, target))), None)
            if spec is None or not hasattr(spec.loader, "exec_module"): return spec
            run = spec.loader.exec_module
            def timed(module):
                t = _now()
                run(module)
                mark("import " + name, _now() - t)
                if after: after(module)
            try: spec.loader.exec_module = timed
            except AttributeError: pass  # a loader that takes no new attribute: this import goes unmeasured
            return spec
    sys.meta_path.insert(0, Finder)
'''
# the same few seconds of a library file, read or mapped as code twice; without its other libraries and without running it
MAP = r'''
import ctypes, sys, time
k = ctypes.WinDLL("kernel32", use_last_error=True); k.LoadLibraryExW.restype = ctypes.c_void_p; k.LoadLibraryExW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint32]; k.FreeLibrary.argtypes = [ctypes.c_void_p]
for _ in range(2):
    t = time.perf_counter(); h = k.LoadLibraryExW(sys.argv[1], None, 1); print(time.perf_counter() - t if h else "nan"); h and k.FreeLibrary(h)
'''
SITE = "Lib/site-packages" if WINDOWS else "lib/python3*/site-packages"
LIBRARIES = (f"{SITE}/OCP/OCP*.pyd", f"{SITE}/OCP/OCP*.so", f"{SITE}/numpy/_core/_multiarray_umath*.pyd", f"{SITE}/numpy/_core/_multiarray_umath*.so", "Library/bin/gmsh*.dll")
UNUSED = "Library/bin/mkl_def.3.dll"  # 40 MB that no start of Ratchet loads on a CPU with AVX2: its first read here shows the disk
BARE = (("python -c pass", "pass"), ("python, window toolkit loaded", "from webview.guilib import initialize; initialize()"))
STAGES = ("launch.pyw: Python up", "launch.pyw: loaded, starts ratchet.py", "ratchet.py: Python up", "ratchet.py: loaded, starts the console", "console: Python up", "console: numpy loaded",
          "console: cadlink loaded (with numpy)", "console: port open", "ratchet.py: window toolkit loaded", "ratchet.py: window loop starts", "window: WebView2 asked for", "window: first browser process",
          "window: WebView2 created", "page: first byte", "page: list of parts there = usable", "MCP server: Python up", "MCP server: mcp package loaded", "MCP server answers")
ABORT = {}  # what the time limit has to clean up


def answers(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def free_ports():
    with socket.socket() as a, socket.socket() as b:
        a.bind(("127.0.0.1", 0))
        b.bind(("127.0.0.1", 0))
        return a.getsockname()[1], b.getsockname()[1]


def lay_out(root, with_part):
    """An installed Ratchet in root: launch.pyw, app/ (its Python files compiled, as after an installation) and the mark of the
    installer, which keeps the browser storage in the data folder."""
    shutil.copytree(APP, root / "app", ignore=shutil.ignore_patterns(".pixi", ".env", "tests", "node_modules", "__pycache__", ".git*"))
    subprocess.run([sys.executable, "-m", "compileall", "-q", str(root / "app")], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=60)
    if WINDOWS:
        shutil.copy2(LAUNCH, root / "launch.pyw")
    (root / "install.json").write_text("{}", encoding="utf-8")
    (root / "hook").mkdir()
    (root / "hook" / "sitecustomize.py").write_text(HOOK, encoding="utf-8")
    (root / "data" / "parts").mkdir(parents=True)
    if with_part:
        shutil.copytree(APP / "examples" / "plate-hole-fatigue", root / "data" / "parts" / "plate")


def remove(root):
    for _ in range(20):
        shutil.rmtree(root, ignore_errors=True)
        if not root.exists():
            return
        time.sleep(0.3)  # Windows lets a file go a moment after its process has ended
    print(f"Left behind, please delete it: {root}")


def label(cmd, name):
    """A short name for a process: the script or the module it runs, else its program and, for the browser, its role."""
    for i, a in enumerate(cmd[1:], 1):
        if a.endswith((".py", ".pyw")):
            return " ".join([Path(a).name, *cmd[i + 1:i + 2]])[:40]
    role = next((a[7:] for a in cmd if a.startswith("--type=")), "")
    return " ".join([Path(cmd[0]).name if cmd else name, role]).strip()[:40]


class Tree:
    """Every process under the first one, noted while they come and go: name, command, start, CPU seconds and bytes read over time."""

    def __init__(self, first, t0, home):
        self.t0, self.home, self.seen, self.end = t0, str(home), {}, threading.Event()
        self.first = psutil.Process(first.pid)
        self.zero = self.first.create_time()
        self.seen[self.first] = {"looks": 0, "use": []}
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def look(self):
        try:
            for p in self.first.children(recursive=True):
                self.seen.setdefault(p, {"looks": 0, "use": []})
        except psutil.Error:
            pass
        for p, v in list(self.seen.items()):
            if v.get("gone"):
                continue
            try:
                if v["looks"] < 3:  # three times: a new process can show its parent's command line at first
                    v["name"] = p.name()
                    v["start"] = p.create_time() - self.zero
                    try:
                        v["cmd"] = p.cmdline()
                    except (psutil.Error, OSError):
                        v.setdefault("cmd", [])
                    v["looks"] += 1
                c = p.cpu_times()
                v["use"].append((now() - self.t0, c.user + c.system))
                v["read_mb"] = p.io_counters().read_bytes / 1e6
            except psutil.NoSuchProcess:
                v["gone"] = True
            except (psutil.Error, OSError):
                pass

    def watch(self):
        while not self.end.wait(0.04):
            self.look()

    def strays(self):
        """Processes whose parent has gone: ours when they carry this run's own data folder in their environment."""
        out = []
        for p in psutil.process_iter():
            try:
                if p.pid != os.getpid() and p.environ().get("RATCHET_HOME") == self.home:
                    out.append(p)
            except (psutil.Error, OSError):
                pass
        return out

    def stop(self):
        """Ends everything of this start. The first process goes first: launch.pyw shows a message box when ratchet.py ends before it."""
        self.end.set()
        self.thread.join(5)
        self.look()
        for _ in range(3):
            left = [p for p in dict.fromkeys([self.first, *self.seen, *self.strays()]) if p.is_running() and p.status() != psutil.STATUS_ZOMBIE]
            if not left:
                return
            for p in left:
                try:
                    p.kill()  # psutil compares the creation time first, so a number that went to another program is left alone
                except psutil.Error:
                    pass
            psutil.wait_procs(left, timeout=4)
        raise SystemExit(f"These processes of the measurement could not be stopped: {[p.pid for p in left]}")


def read_marks(folder, t0):
    """[[seconds, pid, what, how long it took or None, more]] of the processes of one start, in order."""
    rows = []
    for f in folder.glob("*.txt"):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            t, what, took, more = (line.split("\t") + ["", "", ""])[:4]
            if what:
                rows.append([round(float(t) - t0, 4), int(f.stem), what, float(took) if took else None, more])
    return sorted(rows)


def stages(marks, tree, port_at, mcp_at):
    who = {}
    for _, pid, what, _, more in marks:
        if what == "python up":
            who[pid] = next((n for n in ("launch.pyw", "ratchet.py", "mcp_server.py", "server.py") if n in more), "")

    def first(script, what, more=""):
        return next((t for t, pid, w, _, m in marks if who.get(pid) == script and w == what and re.search(more, m)), None)

    def begun(script, child):
        return first(script, "create process begins", re.escape(child))
    browser = [v["start"] for v in tree.seen.values() if "webview2" in v.get("name", "").lower() or "webkit" in v.get("name", "").lower()]
    page = r"^/ 200 (?!Python)"
    return dict(zip(STAGES, (
        first("launch.pyw", "python up"), begun("launch.pyw", "ratchet.py"), first("ratchet.py", "python up"), begun("ratchet.py", "server.py"), first("server.py", "python up"), first("server.py", "import numpy"),
        first("server.py", "import cadlink"), port_at, first("ratchet.py", "import webview.platforms.winforms" if WINDOWS else "import webview.platforms.gtk"), first("ratchet.py", "window loop begins"),
        first("ratchet.py", "WebView2 asked for"), min(browser, default=None), first("ratchet.py", "WebView2 created begins"), first("server.py", "answer", page),
        first("server.py", "answer", r"^/api/parts 200"), first("mcp_server.py", "python up"), first("mcp_server.py", "import mcp.server.mcpserver"), mcp_at)))


def processes(marks, tree, until):
    """One row for each process: start, what CreateProcess took, Python up after, CPU and waiting seconds until the list was there, MB read."""
    up = {pid: t for t, pid, what, _, _ in marks if what == "python up"}
    made = [(t - took, took, more) for t, _, what, took, more in marks if what == "create process"]
    out = []
    for p, v in tree.seen.items():
        if "start" not in v:
            continue
        name = label(v.get("cmd", []), v["name"])
        script = name.split(" ")[0]
        call = min((c for c in made if script in c[2] and abs(c[0] - v["start"]) < 0.5), key=lambda c: abs(c[0] - v["start"]), default=None)
        cpu = next((c for t, c in reversed(v["use"]) if t <= until), None)
        out.append({"name": name, "pid": p.pid, "start": round(v["start"], 3), "create_s": call and round(call[1], 4), "up_after": round(up[p.pid] - v["start"], 3) if p.pid in up else None,
                    "cpu": cpu, "waiting": None if cpu is None else round(until - max(0, v["start"]) - cpu, 3), "cpu_end": v["use"][-1][1] if v["use"] else None,
                    "read_mb": v.get("read_mb") and round(v["read_mb"], 1), "command": " ".join(v.get("cmd", []))[:600]})
    count = {}
    for r in sorted(out, key=lambda r: r["start"]):
        count[r["name"]] = count.get(r["name"], 0) + 1
        if count[r["name"]] > 1:
            r["name"] += f" ({count[r['name']]})"
    return sorted(out, key=lambda r: r["start"])


def one_start(root, ports, number, limit):
    if any(answers(p) for p in ports):
        raise SystemExit(f"Something already answers on port {ports[0]} or {ports[1]}, so this start would reach another program: stopped.")
    home, log, marks = root / "data", root / "data" / "logs" / "ratchet.log", root / f"marks-{number}"
    log.parent.mkdir(exist_ok=True)
    marks.mkdir()
    log.touch()
    offset, text, port_at, mcp_at, done, error = log.stat().st_size, "", None, None, None, None
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RATCHET_", "PIXI_", "CONDA_", "PYTHON"))}
    env.update(RATCHET_HOME=str(home), DATA_HOME=str(home), PARTS_DIR=str(home / "parts"), ENGINE_LOCK=str(home / "engine.lock"), PORT=str(ports[0]), MCP_PORT=str(ports[1]),
               RATCHET_NO_UPDATE_CHECK="1", PYTHONPATH=str(root / "hook"), START_MARKS=str(marks),
               WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS="--disable-background-networking --disable-component-update --disable-domain-reliability --no-pings")
    if WINDOWS:
        command, out = [str(Path(sys.executable).with_name("pythonw.exe")), str(root / "launch.pyw")], None
    else:
        command, out = [sys.executable, str(root / "app" / "ratchet.py")], open(log, "ab")
        env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    t0 = now()
    first = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out)
    took, tree = now() - t0, None
    try:
        tree = ABORT["tree"] = Tree(first, t0, home)
        with open(log, "rb") as f:
            f.seek(offset)
            while not (done and now() > done + 1.5):  # 1.5 s more, for the processes that come late
                if now() > t0 + limit:
                    error = None if done else f"not finished after {limit:.0f} s"
                    break
                if new := f.read():
                    text += new.decode("utf-8", "replace")
                    if port_at is None and "Ratchet Console on http://" in text:
                        port_at = now() - t0
                    if mcp_at is None and re.search(r'"GET /mcp HTTP/[\d.]+" \d+', text):
                        mcp_at = now() - t0
                if port_at and mcp_at and not done and '"GET /api/parts HTTP/1.1" 200' in text:
                    done = now()
                inner = [v for v in list(tree.seen.values()) if any(a.endswith("ratchet.py") for a in v.get("cmd", []))]
                if first.poll() is not None or (inner and all(v.get("gone") for v in inner)):
                    error = "Ratchet ended by itself"
                    break
                time.sleep(0.004)
    finally:
        if tree:
            tree.stop()
        else:
            first.kill()
        ABORT.pop("tree", None)
        first.wait(10)
        if out:
            out.close()
    if error:
        error += "; the end of its log: " + " | ".join(text.strip().splitlines()[-4:])
    rows = read_marks(marks, t0)
    at = stages(rows, tree, port_at, mcp_at)
    usable = at[STAGES[14]] or now() - t0
    procs = processes(rows, tree, usable)
    storage = {a.split("=", 1)[1].strip('"') for v in tree.seen.values() if "webview2" in v.get("name", "").lower() for a in v.get("cmd", []) if a.startswith("--user-data-dir=")}
    if any(str(root).lower() not in s.lower() for s in storage):
        raise SystemExit("The window used a browser storage that is not this measurement's own: stopped.")
    return {"stages": {n: None if v is None else round(v, 3) for n, v in at.items()}, "first_create_s": round(took, 4), "processes": procs, "marks": rows, "browser_storage": sorted(storage), "error": error}


def seconds(do):
    t = now()
    do()
    return round(now() - t, 4)


def read_all(path):
    with open(path, "rb", buffering=0) as f:
        while f.read(1 << 20):
            pass


def libraries(root, left):
    """Large library files of the app: a fresh copy read, and another one mapped as code, for the first and the second time."""
    prefix, rows = Path(sys.executable).parent if WINDOWS else Path(sys.executable).parent.parent, []
    if (prefix / UNUSED).is_file():
        rows.append([f"{Path(UNUSED).name} where it is: read", *(seconds(lambda: read_all(prefix / UNUSED)) for _ in range(2))])
    for pattern in LIBRARIES:
        for f in sorted(prefix.glob(pattern))[:1]:
            if left() < 25:
                return rows
            name = f"{f.name.split('.')[0]}, {f.stat().st_size / 1e6:.0f} MB, new copy"
            copy = root / f"read-{f.name}"
            shutil.copyfile(f, copy)
            rows.append([f"{name}: read", *(seconds(lambda: read_all(copy)) for _ in range(2))])
            if WINDOWS:
                other = root / f"load-{f.name}"
                shutil.copyfile(f, other)
                said = subprocess.run([sys.executable, "-c", MAP, str(other)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=max(5, left())).stdout.split()
                rows.append([f"{name}: loaded", *(round(float(x), 4) for x in said)])
    return rows


def bare(code, left):
    t = now()
    rc = subprocess.run([sys.executable, "-c", code], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=max(1, left())).returncode
    return round(now() - t, 3) if rc == 0 else None


def middle(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def table(result):
    lines, starts = [], result["starts"]

    def row(name, values, digits=2, width=8):
        lines.append(f"{name:<44}" + "".join(f"{'-' if v is None else format(v, f'.{digits}f'):>{width}}" for v in values))
    lines.append(f"Start of Ratchet on {result['system']}, {result['cores']} threads, {'one part' if result['part'] else 'no parts'} in the list, {result['when']}")
    lines.append("Seconds from the first process. Start 1 is only as cold as this PC happened to be: files read earlier today are still in memory.")
    if not starts:
        return "\n".join(lines) + "\nno start\n"
    lines.append(f"\n{'STAGE, start':<44}" + "".join(f"{i:>8}" for i in range(1, len(starts) + 1)))
    for n in STAGES:
        row(n, [s["stages"][n] for s in starts])
    lines.append("\nIMPORTS, how long each took")
    names = ("ratchet.py", "server.py", "mcp_server.py", "live.py", "check.py", "jobs.py")
    took = {}
    for i, s in enumerate(starts):
        who = {pid: next((n for n in ("mcp_server.py", *names) if n in more), None) for _, pid, what, _, more in s["marks"] if what == "python up"}
        for _, pid, what, t, _ in s["marks"]:
            if what.startswith("import ") and who.get(pid):
                took.setdefault(f"{who[pid]}: {what[7:]}", [None] * len(starts))[i] = t
    for n, values in sorted(took.items(), key=lambda q: -(middle(q[1]) or 0)):
        row("  " + n, values)
    lines.append("\nPROCESSES: start 1, then the middle value of the later starts. create = the call that makes the process; up = until its Python runs;")
    lines.append("cpu and wait = its CPU seconds and the rest of the time until the list of parts was there; MB = read until its end")
    lines.append(f"{'':<30}" + f"{'start':>7}{'create':>8}{'up':>7}{'cpu':>7}{'wait':>7}{'MB':>7}   |" + f"{'start':>7}{'create':>8}{'up':>7}{'cpu':>7}{'wait':>7}{'MB':>7}")
    keys = ("start", "create_s", "up_after", "cpu", "waiting", "read_mb")
    by = [{r["name"]: r for r in s["processes"]} for s in starts]

    def cells(values):
        return "".join(f"{'-' if v is None else format(v, '.3f' if k == 'create_s' else '.0f' if k == 'read_mb' else '.2f'):>{8 if k == 'create_s' else 7}}" for k, v in zip(keys, values))
    for n in sorted({n for b in by for n in b}, key=lambda n: min(b[n]["start"] for b in by if n in b)):
        one = [by[0].get(n, {}).get(k) for k in keys]
        lines.append(f"{n[:29]:<30}{cells(one)}   |{cells([middle([b[n][k] for b in by[1:] if n in b]) for k in keys])}")
    lines.append(f"the first process of all: its create call {', '.join(format(s['first_create_s'], '.3f') for s in starts)} s")
    lines.append("\nFILES, first and second time (a new copy is already in memory: what the first time costs more is the virus scanner, not the disk)")
    for n, *values in result["libraries"]:
        row("  " + n, values, 3)
    lines.append("\nBARE COST, 3 times each")
    for n, values in result["bare"].items():
        row("  " + n, values)
    if WINDOWS:
        own = all(s["browser_storage"] for s in starts)
        lines.append(f"\nBrowser storage of the window: {'the own temporary folder in every start' if own else 'NOT SEEN in every start'}")
    lines += [f"start {i}: {s['error']}" for i, s in enumerate(starts, 1) if s["error"]]
    return "\n".join(lines) + "\n"


def too_late():
    """The hard limit: whatever hangs, everything of this run is stopped and removed."""
    print(f"Stopped at the limit of {LIMIT_S} s.", flush=True)
    try:
        try:
            if tree := ABORT.get("tree"):
                tree.stop()
        finally:
            remove(ABORT["root"])
    finally:
        os._exit(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--starts", type=int, default=4)
    ap.add_argument("--part", action="store_true", help="one example part in the list: Ratchet then loads its live worker beside the page, as it does for a user with parts")
    ap.add_argument("--out", type=Path, default=Path("start-times"), help="path of the two result files without their ending")
    a = ap.parse_args()
    begin = now()

    def left():
        return begin + WORK_S - now()
    root = ABORT["root"] = Path(tempfile.mkdtemp(prefix="ratchet-start-")).resolve()
    guard = threading.Timer(LIMIT_S, too_late)
    guard.daemon = True
    guard.start()
    result = {"system": sys.platform, "cores": os.cpu_count(), "part": a.part, "when": time.strftime("%Y-%m-%d %H:%M"), "starts": [], "libraries": [], "bare": {}}
    try:
        lay_out(root, a.part)
        ports = free_ports()
        for i in range(a.starts):
            if left() < 15:
                break
            result["starts"].append(one_start(root, ports, i + 1, min(START_S, left())))
            if result["starts"][-1]["error"]:
                break
        for name, code in BARE:
            result["bare"][name] = [bare(code, left) if left() > 5 else None for _ in range(3)]
        result["libraries"] = libraries(root, left)
    except subprocess.TimeoutExpired as e:
        print(f"Took too long and was left out: {str(e)[:200]}")
    finally:
        guard.cancel()
        remove(root)
    result["whole_run_s"] = round(now() - begin, 1)
    text = table(result) + f"whole run: {result['whole_run_s']} s\n"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(result), encoding="utf-8")
    a.out.with_suffix(".txt").write_text(text, encoding="utf-8")
    print(text)
    return 1 if len(result["starts"]) < a.starts or any(s["error"] for s in result["starts"]) else 0


if __name__ == "__main__":
    sys.exit(main())
