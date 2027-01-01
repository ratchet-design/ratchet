"""Ratchet on your PC: starts the console (http://127.0.0.1:8080) and the MCP server (http://127.0.0.1:8081/mcp),
waits until both answer, shows the console in its own Ratchet window and prints how to connect an AI client.
Closing the window (or Ctrl+C, or terminating this process) stops both servers.

Run from the repository folder:  pixi run start   (or: python ratchet.py)
  --browser   open the console in your web browser instead of a window (also used when no GUI backend is installed)
  --check     start both servers on free ports, load the libraries a part needs, stop: what setup runs after an update
Settings: PORT (console, 8080), MCP_PORT (MCP, 8081), RATCHET_HOME, RATCHET_CCX, RATCHET_EXTERNAL_SOLVER, RATCHET_EXTERNAL_MESHER, RUN_TIME_LIMIT_MIN.
They come from the environment, or from a .env file next to this script (values already set in the environment win)."""
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

APP = Path(__file__).resolve().parent
STARTUP_TIMEOUT_S = 120
RESTART_EXIT = 75  # the console exits with this after an update it applied (console/server.py UPDATE_EXIT): start both again


sys.path.insert(0, str(APP))
import oskit  # first: the environment's DLL folders go on PATH for this launcher and every child it starts (oskit.fix_dll_path)
import desktop
from console import terminal
from contract import ccx_exe, data_home, load_env_file, port_answers, port_free  # one .env reader for every program (contract.py also applies it at import)


class ChildJob:
    """Windows: the servers join a job object that kills them when ratchet.py exits, even if it is terminated."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        class BasicLimit(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in ("ReadOperationCount", "WriteOperationCount",
                        "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class ExtendedLimit(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimit), ("IoInfo", IoCounters),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32.CreateJobObjectW.restype = wintypes.HANDLE
        self._k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self._k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self._handle = self._k32.CreateJobObjectW(None, None)
        info = ExtendedLimit()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        self._k32.SetInformationJobObject(self._handle, 9, ctypes.byref(info), ctypes.sizeof(info))  # 9 = ExtendedLimitInformation

    def add(self, proc):
        if not self._k32.AssignProcessToJobObject(self._handle, int(proc._handle)):
            print(f"warning: could not tie {proc.args[1]} to ratchet.py; stop it by hand if ratchet.py is killed", flush=True)


def start_server(script, env):
    global WINDOW_KEY
    kwargs = {"cwd": APP, "env": env}
    if "RATCHET_WINDOW" in env:
        kwargs["stdin"] = subprocess.PIPE
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # Ctrl+C reaches only ratchet.py, which stops the servers
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen([sys.executable, str(APP / script)], **kwargs)
    if JOB is not None:
        JOB.add(proc)
    if "RATCHET_WINDOW" in env:
        WINDOW_KEY = terminal.give_key(proc.stdin)
    return proc


def wait_until_up(url, proc, name, stop=None):
    """Returns when the server answers, or when stop is set; a server that ends or stays silent raises RuntimeError."""
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline and not (stop and stop.is_set()):
        if proc.poll() is not None:
            raise RuntimeError(f"{name} stopped during startup (exit code {proc.returncode}); see the messages above")
        try:
            if port_answers(urllib.parse.urlsplit(url).port, 0.05):  # never port_free: it could hold the port just as the server takes it
                urllib.request.urlopen(url, timeout=2).close()
                return
        except urllib.error.HTTPError:
            return  # it answers, with an HTTP error status: it is up
        except OSError:
            pass
        time.sleep(0.02)
    if stop and stop.is_set():
        return
    raise RuntimeError(f"{name} did not answer at {url} within {STARTUP_TIMEOUT_S} s")


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stop_servers(procs):
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def gui_available():
    """True when pywebview finds a GUI backend (WebView2 on Windows, GTK or Qt on Linux, Cocoa on macOS)."""
    try:
        from webview import logger
        from webview.guilib import initialize
        level = logger.level
        logger.setLevel("CRITICAL")  # else it prints a traceback for each backend that is not there
        try:
            initialize()
        finally:
            logger.setLevel(level)
        return True
    except Exception as e:  # pywebview raises WebViewException when no backend is installed
        print(f"note: no GUI backend for the Ratchet window ({e}); opening the console in your browser", flush=True)
        return False


def run_window(console_url, serve, one=None):
    """Show the console in a Ratchet window while serve(window_closed) watches the servers.
    Returns 0 when the window closes, or serve's code when a server stops for good."""
    import webview
    webview.settings["ALLOW_DOWNLOADS"] = True            # downloads go through a Save As dialog
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True  # links to other sites open in the system browser
    desktop.set_app_id()  # before the first window: the taskbar shows Ratchet, not Python
    linux = sys.platform == "linux"
    place = {}
    if linux:
        desktop.window_env()
        desktop.window_name()
        desktop.follow_dark()
        place = desktop.window_place(desktop.screens())  # where it was left
    window = webview.create_window("Ratchet", console_url, **{"width": 1280, "height": 860, **place}, min_size=(900, 600),
                                   localization={"global.quitConfirmation": desktop.CLOSE_ASK})

    def terminal_token():
        """What the page in this window calls for each terminal session (console/terminal.py). Another page in it gets nothing."""
        return terminal.new_token(WINDOW_KEY) if WINDOW_KEY and (window.get_current_url() or "").startswith(console_url + "/") else None
    window.expose(terminal_token)
    if linux:
        desktop.keep_page_policy(window)
    result = {"code": 0}
    window_closed = threading.Event()
    gone = threading.Event()  # a server stopped for good: the window closes without a question

    def closing():
        if linux: desktop.save_place(window.native)
        window.confirm_close = not gone.is_set() and bool(desktop.runs_going(console_url))  # pywebview asks when this is set
    window.events.closing += closing

    def end():  # without the question about a run
        if not gone.is_set():
            gone.set()
            window.destroy()

    def shown():
        if os.name == "nt": desktop.set_window_icon(window.native.Handle.ToInt64())
        if linux:
            desktop.save_downloads()
            desktop.stop_on_signals(end)
        if one: one.window = window.native
    window.events.shown += shown

    def watch():
        result["code"] = serve(window_closed)  # returns right after the window closes, or when a server stops for good
        if not window_closed.is_set():
            end()
    watcher = threading.Thread(target=watch, daemon=True)  # daemon: it must not keep the process alive after the window closes
    watcher.start()
    # private_mode=False keeps site storage between runs, as the browser did. An installed copy keeps it with the user's data, not in a folder all pywebview apps share
    try:
        webview.start(private_mode=False, storage_path=str(data_home() / "webview") if (APP.parent / "install.json").is_file() else None,
                      icon=str(APP / "docs" / "ratchet-logo.png") if linux else None)
    finally:
        if one: one.closing, one.window = True, None
        window_closed.set()  # also when a stop signal ends the window: the watcher must not take the stopping servers for a crash
    watcher.join()  # a restart after an update finishes first, so the caller stops the servers that are really running
    return result["code"]


def main(argv=None):
    global JOB
    argv = sys.argv[1:] if argv is None else argv
    check = "--check" in argv
    use_browser = "--browser" in argv
    load_env_file(APP / ".env")
    console_port = int(os.environ.get("PORT") or 8080)
    mcp_port = int(os.environ.get("MCP_PORT") or 8081)
    if check:  # beside whatever runs on the usual ports
        console_port, mcp_port = free_port(), free_port()
    elif not use_browser and desktop.front_window(console_port):
        print("Ratchet is already open: its window is in front.", flush=True)
        return 0
    for port, name in ((console_port, "PORT"), (mcp_port, "MCP_PORT")):
        if not port_free(port):
            sys.exit(f"Port {port} is used by another program. Close that program, or write {name}={port + 10} in the file {APP / '.env'}, then start Ratchet again.")
    use_window = not check and not use_browser  # until gui_available() says no, below
    one = desktop.OneWindow(console_port) if use_window else None  # a second start while the servers come up finds it

    console_url = f"http://localhost:{console_port}"
    mcp_url = f"http://127.0.0.1:{mcp_port}/mcp"
    env = dict(os.environ, PORT=str(console_port), MCP_PORT=str(mcp_port),
               MCP_URL=f"http://127.0.0.1:{mcp_port}", CONSOLE_URL=console_url,
               RATCHET_LAUNCHER="1")  # tells the console it runs under this script, which restarts it after an update (exit RESTART_EXIT)
    env.pop("RATCHET_WINDOW", None)  # set below for the console alone, and only when it is shown in the window
    JOB = ChildJob() if os.name == "nt" else None

    stops = [s for s in (getattr(signal, "SIGTERM", None), signal.SIGINT) if s is not None]

    def on_term(signum, frame):
        for s in stops:  # one stop is enough: an update signals every Ratchet process, and the window's own stop comes on top
            signal.signal(s, signal.SIG_IGN)
        raise KeyboardInterrupt  # SIGTERM takes the same clean stop path as Ctrl+C
    for s in stops:
        signal.signal(s, on_term)

    procs = []  # the running console and MCP server, in that order

    def start_both():
        procs.clear()
        procs.append(start_server("console/server.py", dict(env, RATCHET_WINDOW="1") if use_window else env))
        procs.append(start_server("mcp_server.py", env))

    def ready(wait_mcp=True, stop=None):
        wait_until_up(f"http://127.0.0.1:{console_port}", procs[0], "console", stop)  # not localhost: Windows tries IPv6 first, for 2 s
        if wait_mcp:
            wait_until_up(mcp_url, procs[1], "MCP server", stop)

    def serve(window_closed=None):
        """Watch the servers: returns 1 when one stops for good, 0 when the Ratchet window closes.
        A console that exits with RESTART_EXIT applied an update: both start again and the open console page reloads itself."""
        try:
            ready(stop=window_closed)  # the window opened as soon as the console answered
        except RuntimeError as e:
            print(f"error: {e}", flush=True)
            return 1
        while True:
            if window_closed.wait(1) if window_closed else time.sleep(1):
                return 0
            for name, p in zip(("console", "MCP server"), procs):
                if p.poll() is None:
                    continue
                if name != "console" or p.returncode != RESTART_EXIT:
                    print(f"{name} stopped (exit code {p.returncode}); stopping the other server.", flush=True)
                    return 1
                print("Ratchet was updated; starting both servers again.", flush=True)
                stop_servers(procs)
                try:
                    start_both()
                    ready()
                except RuntimeError as e:
                    print(f"error: {e}", flush=True)
                    return 1
                print("Ratchet is running again.", flush=True)
                break

    try:
        start_both()
        if use_window and not gui_available():  # looked for while the servers start; the console was started for the window
            use_window = False
            one.close()
            one = None
            stop_servers(procs[:1])
            procs[0] = start_server("console/server.py", env)
        ready(wait_mcp=not use_window)
        if check:
            import tkinter
            import build123d, gmsh, webview  # noqa: F401  what the first part and the window need
            tkinter.Tcl()  # the connect window
            if not shutil.which(ccx_exe()):
                raise RuntimeError("the solver (ccx) was not found")
            print("Ratchet starts.", flush=True)
            return 0
        print("\nRatchet is running.", flush=True)
        print(f"  Page:       {console_url}   ({'in the Ratchet window' if use_window else 'opening in your browser'})", flush=True)
        print(f"  MCP URL:    {mcp_url}", flush=True)
        print("\nConnect an AI client:", flush=True)
        print(f"  Claude Code:       claude mcp add --scope user --transport http ratchet {mcp_url}", flush=True)
        print("  Claude Desktop, Codex, Cursor, VS Code, Antigravity:  pixi run python connect_ai.py   (or Settings, Your AI on the page)", flush=True)
        print(f"  Other HTTP MCP:    add a server with the URL {mcp_url}", flush=True)
        print("  Stdio MCP clients: pixi run mcp-stdio   (from the repository folder)", flush=True)
        print("\nPress Ctrl+C to stop both servers.\n", flush=True)
        if use_window:
            return run_window(console_url, serve, one)
        webbrowser.open(console_url)
        return serve()
    except KeyboardInterrupt:
        print("\nStopping Ratchet...", flush=True)
        return 0
    except RuntimeError as e:
        print(f"error: {e}", flush=True)
        return 1
    finally:
        stop_servers(procs)
        if one: one.close()
        print("Both servers stopped.", flush=True)


JOB = None
WINDOW_KEY = None  # the key shared with the console shown in the window; terminal tokens are made from it

if __name__ == "__main__":
    sys.exit(main())
