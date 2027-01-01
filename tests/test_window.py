"""The window program: a stop asked twice ends without a traceback; the app window asks before it closes while a run is going, not
otherwise, and never when the servers are already gone; it carries Ratchet's icon; the Linux window asks the same."""
import os, signal, sys, tempfile, threading, types
from pathlib import Path
from testkit import FAIL, ok as check

T = Path(tempfile.mkdtemp()); os.environ["PARTS_DIR"] = str(T / "parts"); os.environ["RATCHET_HOME"] = str(T / "home")
APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import ratchet


class Proc:  # a server that runs until it is asked about: the question is when the signal arrives
    returncode, args = 0, ["python", "server.py"]
    def __init__(self, on_poll=None): self.on_poll = on_poll
    def poll(self):
        if self.on_poll: self.on_poll()


# --- a second stop signal while the first is being handled (an update kills every Ratchet process, the window's own stop included)
was = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
stopped = []
real = ratchet.start_server, ratchet.wait_until_up, ratchet.port_free, ratchet.stop_servers, ratchet.webbrowser.open
ratchet.start_server = lambda script, env: Proc(lambda: signal.raise_signal(signal.SIGTERM) if not stopped else None)
ratchet.wait_until_up = lambda *a: None
ratchet.port_free = lambda p: True
ratchet.webbrowser.open = lambda u: True


def stopping(procs):
    stopped.append(True)
    signal.raise_signal(signal.SIGTERM); signal.raise_signal(signal.SIGINT)
    stopped.append("done")


ratchet.stop_servers = stopping
try:
    rc = ratchet.main(["--browser"])
except KeyboardInterrupt:
    rc = "KeyboardInterrupt left main()"
check("a second stop signal does not cut the stop off", rc == 0 and stopped == [True, "done"], (rc, stopped))
signal.signal(signal.SIGTERM, was[0]); signal.signal(signal.SIGINT, was[1])
ratchet.start_server, ratchet.wait_until_up, ratchet.port_free, ratchet.stop_servers, ratchet.webbrowser.open = real

# --- the app window
import desktop


# the Linux window comes back where and as large as it was left
class Gtk:
    def __init__(self, x, y, w, h, big=False): self.at, self.size, self.big = (x, y), (w, h), big
    def is_maximized(self): return self.big
    def get_position(self): return self.at
    def get_size(self): return self.size


one_screen = [(0, 0, 1920, 1080)]
check("first start: no place is kept", desktop.window_place(one_screen) == {})
desktop.save_place(Gtk(300, 150, 1100, 700))
check("size and place come back", desktop.window_place(one_screen) == {"width": 1100, "height": 700, "x": 300, "y": 150, "maximized": False}, desktop.window_place(one_screen))
desktop.save_place(Gtk(0, 0, 1920, 1040, big=True))
check("maximized comes back maximized, with the size it has when it is not", desktop.window_place(one_screen) == {"width": 1100, "height": 700, "x": 300, "y": 150, "maximized": True}, desktop.window_place(one_screen))
desktop.save_place(Gtk(2500, 100, 1100, 700))
check("a place on a monitor that is gone is forgotten, the size stays", desktop.window_place(one_screen) == {"width": 1100, "height": 700, "maximized": False}, desktop.window_place(one_screen))

# a second start finds the open window
import socket, time
from importlib.util import find_spec
if hasattr(socket, "AF_UNIX"):
    os.environ["XDG_RUNTIME_DIR"] = str(T / "run")
    check("no window open: the start goes on", desktop.front_window(18080) is False)
    one, fronted = desktop.OneWindow(18080), []
    one.front = fronted.append
    os.environ["DESKTOP_STARTUP_ID"] = "launch-1_TIME42"
    check("a second start brings the open window forward", desktop.front_window(18080) is True and fronted == ["launch-1_TIME42"], fronted)
    one.closing = True
    threading.Timer(0.7, one.close).start()
    began = time.monotonic()
    check("a second start waits for a window that is closing, then starts", desktop.front_window(18080) is False and time.monotonic() - began >= 0.6 and len(fronted) == 1)
    Path(desktop.window_socket(18080)).touch()  # left by a process that was killed
    two = desktop.OneWindow(18080)
    two.front = fronted.append
    check("what a killed Ratchet left is taken over", desktop.front_window(18080) is True)
    two.close()
    check("nothing is left behind", not os.path.exists(desktop.window_socket(18080)))
    del os.environ["DESKTOP_STARTUP_ID"]

# while GTK's loop runs, a stop signal still ends the window (without GTK there is no window: nothing to check)
if sys.platform == "linux" and find_spec("gi"):
    from gi.repository import GLib
    loop, heard = GLib.MainLoop(), []
    signal.signal(signal.SIGTERM, lambda *_: None)  # as ratchet.py has a Python handler, which GTK's loop would not run
    desktop.stop_on_signals(lambda: (heard.append(1), loop.quit()))
    GLib.timeout_add(100, lambda: os.kill(os.getpid(), signal.SIGTERM))
    GLib.timeout_add_seconds(5, loop.quit)
    loop.run()
    check("a stop signal reaches Ratchet inside GTK's loop", heard == [1])


# dark follows the desktop, and the connection that hears a change is kept: a dropped one hears nothing
import gc, weakref
class Bus:
    def signal_subscribe(self, *a): pass
    def call_sync(self, *a): return types.SimpleNamespace(unpack=lambda: (1,))
def bus_get_sync(*a):
    bus = Bus()
    made.append(weakref.ref(bus))
    return bus
made, look = [], types.SimpleNamespace(props=types.SimpleNamespace(gtk_application_prefer_dark_theme=False))
none = types.SimpleNamespace(NONE=0, SESSION=0)
fake = types.ModuleType("gi.repository")
fake.Gio = types.SimpleNamespace(bus_get_sync=bus_get_sync, BusType=none, DBusSignalFlags=none, DBusCallFlags=none)
fake.GLib = types.SimpleNamespace(Variant=lambda *a: None)
fake.Gtk = types.SimpleNamespace(Settings=types.SimpleNamespace(get_default=lambda: look))
real = {name: sys.modules.get(name) for name in ("gi", "gi.repository")}
sys.modules["gi"], sys.modules["gi.repository"] = types.ModuleType("gi"), fake
sys.modules["gi"].repository = fake
desktop.follow_dark()
gc.collect()
check("Linux window: dark as the desktop says, and a later change is still heard", look.props.gtk_application_prefer_dark_theme is True and made[0]() is not None)
desktop.PORTAL_BUS = None
for name, module in real.items():
    if module is None: del sys.modules[name]
    else: sys.modules[name] = module


# a save dialog starts in a folder that is there, also for an account that names no Downloads folder
check("save dialog folder: the named one, else a real one", desktop.download_folder(str(Path(__file__).parent)) == str(Path(__file__).parent)
      and all(os.path.isdir(desktop.download_folder(n)) for n in (None, "/no/such/folder")))


# the Linux window holds pywebview to the page's policy: what it puts into the page compiles no string
import webview.util
desktop.keep_page_policy(types.SimpleNamespace(run_js=lambda script: seen_js.append(script)))
seen_js = []
page = types.SimpleNamespace(uid="w", js_api_endpoint=None, text_select=False, easy_drag=False, zoomable=False, draggable=False, frameless=False, state={})
js = webview.util.load_js_files(page, "gtkwebkit2")[0]
check("Linux window: pywebview puts no string-compiled code into the page", "new Function(" not in js and "eval(" not in js and "_jsApiCallback(name" in js,
      [i for i in ("new Function(", "eval(") if i in js])
import server as con
con.log = lambda *a: None
srv = con.ThreadingHTTPServer(("127.0.0.1", 0), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_address[1]}"
pd = con.PARTS / "bar"; pd.mkdir(parents=True); (pd / "brief.json").write_text('{"part": "bar"}')
going = {"bar": None}
con.job_live = lambda pd: going.get(pd.name)
check("no run: nothing to ask", desktop.runs_going(URL) == 0)
going["bar"] = "running"
check("a run is counted", desktop.runs_going(URL) == 1)
check("no console: nothing to ask", desktop.runs_going("http://127.0.0.1:9") == 0)

seen = {}


class Event(list):
    def __iadd__(self, f): self.append(f); return self


class Events:
    def __init__(self): self.closing, self.shown = Event(), Event()


class Window:
    def __init__(self): self.events, self.confirm_close, self.native = Events(), False, types.SimpleNamespace(Handle=types.SimpleNamespace(ToInt64=lambda: 1234))
    def expose(self, *f): pass
    def destroy(self): self.close("destroyed")
    def close(self, how):
        for f in self.events.closing: f()
        seen[how] = self.confirm_close
    def get_current_url(self): return URL + "/"


def create_window(*a, **k):
    seen["window"] = Window(); seen["kw"] = k
    return seen["window"]


def start(**k):
    w = seen["window"]
    for f in w.events.shown: f()
    going["bar"] = "running"; w.close("during a run")
    going["bar"] = None; w.close("idle")
    going["bar"] = "queued"; w.close("queued")


sys.modules["webview"] = types.SimpleNamespace(settings={}, create_window=create_window, start=start)
icons = []
desktop.set_window_icon = icons.append
desktop.stop_on_signals = lambda stop: None  # the window is a stand-in, so there is no GTK loop either
ratchet.run_window(URL, lambda closed: (closed.wait(30), 0)[1])
check("closing during a run asks", seen["during a run"] is True and seen["queued"] is True, seen)
check("closing with nothing running does not", seen["idle"] is False, seen)
check("the question names the run", "run" in (seen["kw"].get("localization") or {}).get("global.quitConfirmation", ""), seen["kw"])
check("the window gets Ratchet's icon (Windows)", icons == ([1234] if os.name == "nt" else []), icons)

# a server that stopped for good closes the window without a question, though a run is still on record
def start_and_wait(**k):
    destroyed.wait(30)


destroyed = threading.Event()
sys.modules["webview"].start = start_and_wait
going["bar"] = "running"; seen.pop("destroyed", None)
Window.destroy = lambda self: (self.close("destroyed"), destroyed.set())
rc = ratchet.run_window(URL, lambda closed: 1)
check("a stopped server closes the window without asking", rc == 1 and seen.get("destroyed") is False, (rc, seen.get("destroyed")))

# --- the Linux window (installer/linux/launch.py, run from a copy laid out as installed)
import importlib.util, shutil, subprocess, tkinter
from tkinter import messagebox
src = APP.parent / "installer" / "linux" / "launch.py"
if src.is_file() and (os.name == "nt" or os.environ.get("DISPLAY")):
    inst = T / "inst"; inst.mkdir()
    shutil.copy(src, inst / "launch.py")
    tkinter.PhotoImage(master=(r := tkinter.Tk()), width=16, height=16).write(str(inst / "ratchet.png"), format="png"); r.destroy()
    shutil.copytree(APP, inst / "app", ignore=shutil.ignore_patterns(".pixi", "parts", "__pycache__", "tests", "solvers"))
    spec = importlib.util.spec_from_file_location("launch", inst / "launch.py"); launch = importlib.util.module_from_spec(spec); spec.loader.exec_module(launch)
    asked, ended, texts = [], [], []

    class Running:
        def poll(self): return None
        def terminate(self): ended.append("terminate")
        def wait(self, timeout=None): return 0

    launch.already_open = lambda port: False
    launch.window_possible = lambda log: False  # the small window is what shows where no Ratchet window can be made
    launch.subprocess = types.SimpleNamespace(Popen=lambda *a, **k: Running(), DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired)
    answers = iter([False, True])
    messagebox.askyesno = lambda title, text, **k: asked.append(text) or next(answers)
    sys.modules["desktop"].runs_going = lambda url: 1

    def mainloop(root, *a):
        texts.extend(str(w.cget("text")) for box in root.winfo_children() for w in box.winfo_children())
        close = root.protocol("WM_DELETE_WINDOW")
        root.tk.call(close); asked.append(("after no", list(ended)))
        root.tk.call(close)

    tkinter.Tk.mainloop = mainloop
    was = signal.getsignal(signal.SIGTERM)
    launch.main()
    signal.signal(signal.SIGTERM, was)
    check("Linux window: asks during a run, No keeps it open, Yes stops it",
          len(asked) == 3 and "run" in asked[0] and asked[1] == ("after no", []) and ended == ["terminate"], (asked, ended))

    check("Linux small window: says that Ratchet's own window cannot open, and where the reason is",
          any("cannot open" in t and "ratchet.log" in t for t in texts), texts)

    started, shown_errors = [], []
    launch.window_possible = lambda log: True
    launch.desktop.front_window = lambda port: False
    launch.subprocess.Popen = lambda cmd, **k: started.append([Path(c).name for c in cmd[1:]]) or types.SimpleNamespace(wait=lambda: 0, terminate=lambda: None)
    was = signal.getsignal(signal.SIGTERM)
    rc = launch.main()
    signal.signal(signal.SIGTERM, was)
    check("Linux menu entry: Ratchet starts in its own window, not in the browser", rc == 0 and started == [["ratchet.py"]], (rc, started))
    launch.desktop.front_window = lambda port: True
    check("Linux menu entry, second time: the open window comes forward and nothing new starts", launch.main() == 0 and len(started) == 1, started)

# --- the installer on a Linux that is too old for the window's packages: it says so before anything is downloaded
install = APP.parent / "installer" / "linux" / "install.sh"
if install.is_file() and sys.platform == "linux":
    old = T / "old"; old.mkdir()
    (old / "install.sh").write_text(install.read_text().replace("# @ui", "fail() { echo \"$1\"; exit 1; }"))
    said = {}
    for libc in ("2.31", "2.35"):
        (old / "getconf").write_text(f"#!/bin/sh\necho glibc {libc}\n"); (old / "getconf").chmod(0o755)
        said[libc] = subprocess.run(["sh", str(old / "install.sh")], capture_output=True, text=True,
                                    env={"PATH": f"{old}:{os.environ['PATH']}", "HOME": str(old)}).stdout
    check("Linux installer: a glibc older than 2.34 is named, a newer one passes", "too old" in said["2.31"] and "2.31" in said["2.31"] and "too old" not in said["2.35"], said)

srv.shutdown()
print(f"{len(FAIL)} failures"); sys.exit(1 if FAIL else 0)
