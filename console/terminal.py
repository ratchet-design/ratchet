"""Terminal pane: runs the user's own AI program (Claude Code, Codex or Antigravity CLI) in a real terminal inside the Ratchet window.

The program is the unmodified one the user installed. It signs in through its own flow. This file never reads, stores or asks for a
login, and it never writes what is typed or shown to a log or a file. Threat note: docs/terminal-security.md.

Two routes, both under /api/terminal (server.py hands them to handle()):
  GET /api/terminal          what the pane needs to know: is it available, which programs are installed
  GET /api/terminal/socket   a WebSocket that is one terminal session; it ends when the socket ends
The window proves itself with a one-time token: ratchet.py makes a key for each console it starts for a window, hands it over on the
console's stdin (never in the environment, a URL or a file), and gives the page in that window a fresh token per session. In browser
mode there is no key, so every request is refused here.
Page -> server: binary frames are typed bytes, text frames are JSON {"type": "start" | "resize" | "ack", ...}.
Server -> page: binary frames are terminal output, text frames are JSON {"type": "started" | "exit" | "error", ...}.

Only the standard library: ConPTY through ctypes on Windows, a pty on Linux and macOS. Run as a script this file is the pty guard."""
import base64
import hashlib
import hmac
import json
import os
import queue
import re
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
PROTOCOL = "ratchet-terminal"  # the WebSocket subprotocol; the token is offered beside it, so it never shows in a URL
TOKEN_TTL_S = 30
START_WAIT_S = 10  # a socket that does not say what to start by then is closed
END_WAIT_S = 2  # how long a program gets to end by itself before it is killed
MAX_MESSAGE = 1 << 20  # bytes in one message from the page (the pane sends a paste in smaller pieces)
MAX_UNSHOWN = 1 << 19  # output bytes sent but not yet drawn by the page; the program waits beyond this
HELP = ("No AI program found. Install Claude Code (claude.com/claude-code), Codex (developers.openai.com/codex/cli) or "
        "Antigravity CLI (antigravity.google/download), then press Try again.")
WINDOW_ONLY = "The terminal works only in the Ratchet window. Start Ratchet without --browser to use it."

_KEY = None  # set only when ratchet.py shows this console in its own window
_USED = {}  # nonce -> expiry of every token already used
_LOCK = threading.Lock()
_ONE = threading.Semaphore(1)  # one session at a time
_CURRENT = None  # the running session's terminal


# ---------- one-time token ----------
def new_token(key):
    """A token for one session, valid TOKEN_TTL_S seconds. Made by ratchet.py for the page in its window."""
    body = f"{int(time.time()) + TOKEN_TTL_S}.{secrets.token_urlsafe(18)}"
    return f"{body}.{hmac.new(key, body.encode(), hashlib.sha256).hexdigest()}"


def take_token(token):
    """True the first time a genuine, unexpired token is shown; False for anything else."""
    parts = (token or "").split(".")
    if _KEY is None or len(parts) != 3 or not token.isascii():
        return False
    if not hmac.compare_digest(hmac.new(_KEY, f"{parts[0]}.{parts[1]}".encode(), hashlib.sha256).hexdigest(), parts[2]):
        return False
    t = time.time()
    with _LOCK:
        for n in [n for n, end in _USED.items() if end < t]:
            del _USED[n]
        if int(parts[0]) < t or parts[1] in _USED:
            return False
        _USED[parts[1]] = int(parts[0])
    return True


def give_key(stdin):
    """ratchet.py's side of the hand-over: writes a new key to the console it just started and returns it. The pipe stays open:
    its end tells the console that ratchet.py is gone."""
    key = secrets.token_bytes(32)
    stdin.write(key.hex().encode() + b"\n")
    stdin.flush()
    return key


def listen_to_launcher():
    """The console's side, called once at start. Without RATCHET_WINDOW (browser mode, or server.py run by hand) nothing is enabled."""
    global _KEY
    if os.environ.pop("RATCHET_WINDOW", None) != "1":
        return
    pipe = os.fdopen(os.dup(0), "rb", buffering=0)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)  # the engine and other children get an empty stdin, not this pipe
    os.close(null)
    try:
        key = bytes.fromhex(pipe.readline(200).decode("ascii").strip())
    except ValueError:
        return
    if len(key) != 32:
        return
    _KEY = key

    def watch():
        global _KEY
        try:
            while pipe.read(1):
                pass
        except OSError:
            pass
        _KEY = None  # the window's launcher is gone: no new session, and the running one ends
        if _CURRENT:
            _CURRENT.close()
    threading.Thread(target=watch, daemon=True).start()


# ---------- who may open a session ----------
def refusal(h):
    """Why this request may not open a terminal, or None. The token is spent only when everything else is right."""
    import oskit
    if _KEY is None:
        return WINDOW_ONLY
    if not (h.client_address[0].startswith("127.") and h.server.server_address[0].startswith("127.")):
        return "the terminal answers only this computer"
    host, origin = h.headers.get_all("Host") or [], h.headers.get_all("Origin") or []
    if len(host) != 1 or not oskit.local_request_ok(host[0], None, h.server.server_address[1]):
        return "wrong Host"
    if len(origin) != 1 or origin[0].lower() != f"http://{host[0].lower()}":  # a browser always sends it with a WebSocket, so a missing one is refused too
        return "wrong Origin"
    offered = [p.strip() for p in (h.headers.get("Sec-WebSocket-Protocol") or "").split(",")]
    if len(offered) != 2 or offered[0] != PROTOCOL or not take_token(offered[1]):
        return "the terminal token is missing, expired or already used"
    return None


# ---------- the user's programs ----------
def _write_mcp(path, entry):
    """Puts Ratchet's server into an MCP config file in Ratchet's own data folder and keeps every other entry of that file."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(data, dict) or not isinstance(data.setdefault("mcpServers", {}), dict):
        raise ValueError
    data["mcpServers"]["ratchet"] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _claude_mcp(url, home):  # claude --help: "--mcp-config <configs...>  Load MCP servers from JSON files or strings", for this session only
    return ["--mcp-config", str(_write_mcp(home / ".terminal" / "claude-mcp.json", {"type": "http", "url": url}))]


def _codex_mcp(url, home):  # learn.chatgpt.com/docs/codex/cli reference: "-c key=value", overrides one setting for this run
    return ["-c", f"mcp_servers.ratchet.url={url}"]


def _agy_mcp(url, home):  # antigravity.google/docs/mcp: <workspace>/.agents/mcp_config.json applies only to that workspace, here Ratchet's data folder
    _write_mcp(home / ".agents" / "mcp_config.json", {"serverUrl": url})
    return []


# the only programs the page can start; it names one by id and never sends a command
PROGRAMS = {"claude": ("Claude Code", "claude", _claude_mcp),
            "codex": ("Codex", "codex", _codex_mcp),
            "agy": ("Antigravity CLI", "agy", _agy_mcp)}


def search_path():
    """The user's PATH without the folders of Ratchet's own Python environment (its python and node are not the user's), plus the places
    a program installed after Ratchet started lands in. Absolute folders only: a program in the current folder is never picked up."""
    out = os.environ.get("PATH", "").split(os.pathsep)
    env = Path(sys.prefix)
    if ".pixi" in env.parts or env.is_relative_to(APP_DIR):
        out = [d for d in out if d and not Path(os.path.realpath(d)).is_relative_to(os.path.realpath(env))]
    if os.name == "nt":
        import winreg
        for root, sub in ((winreg.HKEY_CURRENT_USER, "Environment"),
                          (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
            try:
                with winreg.OpenKey(root, sub) as k:
                    out += os.path.expandvars(winreg.QueryValueEx(k, "Path")[0]).split(os.pathsep)
            except OSError:
                pass
    else:
        out += [str(Path.home() / ".local" / "bin"), "/usr/local/bin", "/opt/homebrew/bin"]
    seen, keep = set(), []
    for d in out:
        d = d.strip().strip('"')
        k = os.path.normcase(os.path.normpath(d))
        if os.path.isabs(d) and k not in seen:
            seen.add(k)
            keep.append(d)
    return keep


def find_program(command, folders):
    """Full path of an installed program, or None. On Windows a .exe or a .cmd/.bat (npm installs those)."""
    for d in folders:
        for ext in (".exe", ".cmd", ".bat") if os.name == "nt" else ("",):
            f = os.path.join(d, command + ext)
            if os.path.isfile(f) and os.access(f, os.X_OK):
                return f
    return None


def installed():
    folders = search_path()
    return {i: f for i, (_, command, _) in PROGRAMS.items() if (f := find_program(command, folders))}


def child_env():
    """The user's environment as a new terminal would have it: without what ratchet.py, pixi and a surrounding AI session put in."""
    drop = {"RATCHET_LAUNCHER", "RATCHET_WINDOW", "PORT", "MCP_PORT", "MCP_URL", "CONSOLE_URL", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"}
    pixi = ".pixi" in Path(sys.prefix).parts
    env = {k: v for k, v in os.environ.items() if k.upper() not in drop and not (pixi and k.upper().startswith(("CONDA_", "PIXI_")))}
    env["PATH"] = os.pathsep.join(search_path())
    env["COLORTERM"] = "truecolor"
    if os.name != "nt":
        env["TERM"] = "xterm-256color"
    return env


def command_line(argv):
    """(program, command line) for CreateProcess. A .cmd or .bat runs through cmd.exe, where quotes and % cannot be escaped safely.
    npm's .cmd for a program that is an .exe only passes the arguments on, and after a Ctrl+C it asks "Terminate batch job (Y/N)?"
    when the program ends, so that .exe is started directly."""
    if argv[0].lower().endswith((".cmd", ".bat")):
        shim = Path(argv[0])
        target = re.search(r'^"%dp0%\\([^"%]+\.exe)"\s+%\*\s*\Z', shim.read_text(encoding="utf-8", errors="replace"), re.M | re.I)
        if target and (shim.parent / target[1].lstrip("\\")).is_file():
            argv = [str(shim.parent / target[1].lstrip("\\")), *argv[1:]]
    if not argv[0].lower().endswith((".cmd", ".bat")):
        return argv[0], subprocess.list2cmdline(argv)
    if any(c in a for a in argv for c in '"%\r\n'):
        raise ValueError
    cmd = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "cmd.exe")
    return cmd, f'"{cmd}" /d /s /c "' + " ".join(f'"{a}"' for a in argv) + '"'


# ---------- terminals: read() until b"", write(), resize(), close(), code ----------
class WindowsTerminal:
    """ConPTY. The program starts inside a job object that Windows empties when the job's last handle closes, so nothing it started
    outlives the session, not even when this console is killed."""

    def __init__(self, argv, cwd, env, cols, rows):
        import ctypes
        import msvcrt
        from ctypes import wintypes as w
        k = self._k = ctypes.WinDLL("kernel32", use_last_error=True)
        H, P, D = w.HANDLE, ctypes.c_void_p, w.DWORD
        for name, res, args in (
                ("CreatePipe", w.BOOL, [ctypes.POINTER(H), ctypes.POINTER(H), P, D]),
                ("CreatePseudoConsole", ctypes.c_long, [D, H, H, D, ctypes.POINTER(P)]),  # a COORD is passed as one 32-bit value
                ("ResizePseudoConsole", ctypes.c_long, [P, D]), ("ClosePseudoConsole", None, [P]),
                ("CreateJobObjectW", H, [P, w.LPCWSTR]), ("SetInformationJobObject", w.BOOL, [H, ctypes.c_int, P, D]),
                ("QueryInformationJobObject", w.BOOL, [H, ctypes.c_int, P, D, P]), ("TerminateJobObject", w.BOOL, [H, w.UINT]),
                ("InitializeProcThreadAttributeList", w.BOOL, [P, D, D, ctypes.POINTER(ctypes.c_size_t)]),
                ("UpdateProcThreadAttribute", w.BOOL, [P, D, ctypes.c_size_t, P, ctypes.c_size_t, P, P]),
                ("DeleteProcThreadAttributeList", None, [P]),
                ("CreateProcessW", w.BOOL, [w.LPCWSTR, w.LPWSTR, P, P, w.BOOL, D, P, w.LPCWSTR, P, P]),
                ("WaitForSingleObject", D, [H, D]), ("GetExitCodeProcess", w.BOOL, [H, ctypes.POINTER(D)]), ("CloseHandle", w.BOOL, [H]),
                ("SetConsoleCtrlHandler", w.BOOL, [P, w.BOOL])):
            f = getattr(k, name)
            f.restype, f.argtypes = res, args

        class StartupInfoEx(ctypes.Structure):
            _fields_ = [("cb", D), ("r1", w.LPWSTR), ("desktop", w.LPWSTR), ("title", w.LPWSTR)] + \
                       [(n, D) for n in ("x", "y", "xs", "ys", "xc", "yc", "fill", "flags")] + \
                       [("show", w.WORD), ("cb2", w.WORD), ("r2", P), ("si", H), ("so", H), ("se", H), ("attributes", P)]

        class ProcessInfo(ctypes.Structure):
            _fields_ = [("process", H), ("thread", H), ("pid", D), ("tid", D)]

        def need(ok):
            if not ok:
                raise ctypes.WinError(ctypes.get_last_error())
        program, line = command_line(argv)
        self._ct, self.code, self._lock, self._closing, self._ended = ctypes, None, threading.Lock(), False, threading.Event()
        in_r, in_w, out_r, out_w, pc = H(), H(), H(), H(), P()
        self._job = k.CreateJobObjectW(None, None)
        need(self._job)
        limits = (ctypes.c_ubyte * (144 if ctypes.sizeof(P) == 8 else 112))()  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        struct.pack_into("<I", limits, 16, 0x2000)  # LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        need(k.SetInformationJobObject(self._job, 9, limits, len(limits)))
        need(k.CreatePipe(in_r, in_w, None, 0) and k.CreatePipe(out_r, out_w, None, 0))
        hr = k.CreatePseudoConsole(self._size(cols, rows), in_r, out_w, 0, pc)
        k.CloseHandle(in_r)
        k.CloseHandle(out_w)
        self._in, self._out = msvcrt.open_osfhandle(in_w.value, 0), msvcrt.open_osfhandle(out_r.value, os.O_RDONLY)
        info = ProcessInfo()
        try:
            if hr != 0:
                raise OSError("CreatePseudoConsole failed")
            size = ctypes.c_size_t()
            k.InitializeProcThreadAttributeList(None, 2, 0, size)
            attributes = ctypes.create_string_buffer(size.value)
            need(k.InitializeProcThreadAttributeList(attributes, 2, 0, size))
            jobs = (H * 1)(self._job)
            need(k.UpdateProcThreadAttribute(attributes, 0, 0x00020016, pc, ctypes.sizeof(P), None, None)  # PSEUDOCONSOLE
                 and k.UpdateProcThreadAttribute(attributes, 0, 0x0002000D, jobs, ctypes.sizeof(jobs), None, None))  # JOB_LIST: in the job from its first instruction
            si = StartupInfoEx(cb=ctypes.sizeof(StartupInfoEx), flags=0x100)  # STARTF_USESTDHANDLES with no handles: not this server's own stdout
            si.attributes = ctypes.cast(attributes, P)
            block = ctypes.create_unicode_buffer("".join(f"{a}={b}\0" for a, b in sorted(env.items(), key=lambda e: e[0].upper())) + "\0")
            k.SetConsoleCtrlHandler(None, False)  # ratchet.py starts this server ignoring Ctrl+C, and a child would inherit that
            try:
                need(k.CreateProcessW(program, ctypes.create_unicode_buffer(line), None, None, False, 0x00080400,  # EXTENDED_STARTUPINFO | UNICODE_ENVIRONMENT
                                      block, str(cwd), ctypes.byref(si), ctypes.byref(info)))
            finally:
                k.SetConsoleCtrlHandler(None, True)
            k.DeleteProcThreadAttributeList(attributes)
        except OSError:
            if hr == 0:
                k.ClosePseudoConsole(pc)
            k.CloseHandle(self._job)
            os.close(self._in)
            os.close(self._out)
            raise
        k.CloseHandle(info.thread)
        self._pc, self._process = pc, info.process
        threading.Thread(target=self._wait, daemon=True).start()

    @staticmethod
    def _size(cols, rows):
        return cols | rows << 16

    def _wait(self):
        self._k.WaitForSingleObject(self._process, 0xFFFFFFFF)
        code = self._ct.wintypes.DWORD()
        self._k.GetExitCodeProcess(self._process, code)
        self.code = code.value
        self.close()

    def read(self):
        try:
            data = os.read(self._out, 65536)
        except OSError:
            data = b""
        if not data:
            os.close(self._out)
        return data

    def write(self, data):
        while data and not self._closing:
            data = data[os.write(self._in, data):]

    def end_input(self):
        os.close(self._in)

    def resize(self, cols, rows):
        with self._lock:
            if not self._closing:
                self._k.ResizePseudoConsole(self._pc, self._size(cols, rows))

    def close(self):
        """Ends the session: the program is told its terminal closed, then the whole job is killed. Returns when nothing is left."""
        with self._lock:
            first, self._closing = not self._closing, True
        if not first:
            self._ended.wait(END_WAIT_S * 5)
            return
        k = self._k
        closer = threading.Thread(target=k.ClosePseudoConsole, args=(self._pc,), daemon=True)  # older Windows 10 blocks here until the program is gone
        closer.start()
        k.WaitForSingleObject(self._process, END_WAIT_S * 1000)
        k.TerminateJobObject(self._job, 1)
        account = (self._ct.c_ulong * 12)()  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION; ActiveProcesses is number 10
        for _ in range(250):
            if not k.QueryInformationJobObject(self._job, 1, account, 48, None) or not account[10]:
                break
            time.sleep(0.02)
        closer.join(END_WAIT_S)
        k.CloseHandle(self._job)
        self._ended.set()


class PosixTerminal:
    """A pty whose program runs under guard() below, a small process of our own that ends everything the program started."""

    def __init__(self, argv, cwd, env, cols, rows):
        import fcntl
        self._fcntl, self.code, self._lock, self._closing = fcntl, None, threading.Lock(), False
        self._out, slave = os.openpty()
        self._in = os.dup(self._out)
        os.set_blocking(self._out, False)
        self.resize(cols, rows)
        alive, self._alive = os.pipe()  # the guard ends the session when this pipe closes, so also when this console is killed
        try:
            self._guard = subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), str(slave), str(alive), *argv],
                                           pass_fds=(slave, alive), start_new_session=True, cwd=cwd, env=env,
                                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            for fd in (self._out, self._in, self._alive):
                os.close(fd)
            raise
        finally:
            os.close(slave)
            os.close(alive)

    def read(self):
        import select
        while True:
            select.select([self._out], [], [])
            try:
                data = os.read(self._out, 65536)
            except BlockingIOError:
                continue
            except OSError:  # EIO: the last program on this terminal is gone
                data = b""
            if not data:
                self.close()
                with self._lock:
                    os.close(self._out)
                    self._out = -1
            return data

    def write(self, data):
        import select
        while data and not self._closing:
            if select.select([], [self._in], [], 0.2)[1]:
                try:
                    data = data[os.write(self._in, data):]
                except BlockingIOError:
                    time.sleep(0.02)

    def end_input(self):
        os.close(self._in)

    def resize(self, cols, rows):
        import termios
        with self._lock:
            if self._out >= 0:
                self._fcntl.ioctl(self._out, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def close(self):
        """Ends the session through the guard. Returns when nothing is left."""
        with self._lock:
            first, self._closing = not self._closing, True
        if first:
            os.close(self._alive)
        try:
            self.code = self._guard.wait(END_WAIT_S * 5)
        except subprocess.TimeoutExpired:
            self._guard.kill()  # closing the terminal then hangs up on whatever is left


def guard(slave, alive, argv):
    """POSIX: starts argv on the terminal `slave` and waits until it exits or the pipe `alive` closes, then ends every process it started.
    As a subreaper it also inherits the ones that detached themselves (Linux)."""
    import ctypes
    import fcntl
    import select
    import termios

    import psutil
    prctl = ctypes.CDLL(None).prctl if sys.platform == "linux" else None
    if prctl:
        prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
    pid = os.fork()
    if pid == 0:
        try:
            if prctl:
                prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG: ends with this guard
            os.setsid()
            fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
            for fd in (0, 1, 2):
                os.dup2(slave, fd)
            os.closerange(3, 1024)
            # Python ignores the first two, and a Ratchet started in the background (script, nohup) the others; the program must not inherit that
            for s in (signal.SIGPIPE, signal.SIGXFSZ, signal.SIGINT, signal.SIGQUIT, signal.SIGHUP, signal.SIGTERM, signal.SIGTSTP):
                signal.signal(s, signal.SIG_DFL)
            os.execv(argv[0], argv)
        except BaseException:  # noqa: BLE001  never return into the guard's own code
            pass
        os._exit(127)
    os.close(slave)
    code = None

    def reap():
        nonlocal code
        try:
            while (got := os.waitpid(-1, os.WNOHANG))[0]:
                if got[0] == pid:
                    code = os.waitstatus_to_exitcode(got[1])
        except ChildProcessError:
            pass
    while code is None and not select.select([alive], [], [], 0.05)[0]:
        reap()
    me, end = psutil.Process(), time.monotonic() + END_WAIT_S
    told = set()
    while left := me.children(recursive=True):
        late = time.monotonic() > end
        for p in left:
            if late or p.pid not in told:
                told.add(p.pid)
                try:
                    p.send_signal(signal.SIGKILL if late else signal.SIGHUP)
                    if not late:
                        p.send_signal(signal.SIGCONT)  # a stopped program cannot act on the hang-up
                except psutil.Error:
                    pass
        time.sleep(0.02)
        reap()
    os._exit(code if code is not None and 0 <= code < 256 else 128 - (code or 0))


# ---------- WebSocket (RFC 6455), server side ----------
class Socket:
    def __init__(self, h):
        self._in, self._sock, self._lock = h.rfile, h.connection, threading.Lock()

    def _exactly(self, n):
        data = self._in.read(n)
        if len(data) != n:
            raise ConnectionError
        return data

    def receive(self):
        """The next message as (is_text, bytes), or None when the page closed the socket. Raises OSError or ValueError on a broken one."""
        message, text = b"", None
        while True:
            a, b = self._exactly(2)
            op, n = a & 15, b & 127
            if n == 126:
                n = struct.unpack(">H", self._exactly(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._exactly(8))[0]
            if not b & 128 or a & 0x70 or n + len(message) > MAX_MESSAGE or (op >= 8 and (n > 125 or not a & 128)):
                raise ValueError  # an unmasked, extended or oversized frame
            mask = self._exactly(4)
            data = self._exactly(n)
            if n:
                data = (int.from_bytes(data, "big") ^ int.from_bytes((mask * (n // 4 + 1))[:n], "big")).to_bytes(n, "big")
            if op == 8:
                return None
            if op == 9:
                self.send(data, 10)
            if op >= 8:
                continue
            if (op == 0) == (text is None) or op > 2:
                raise ValueError
            if op:
                text = op == 1
            message += data
            if a & 128:
                return text, message

    def send(self, data, op=2):
        n = len(data)
        head = bytes([128 | op]) + (bytes([n]) if n < 126 else struct.pack(">BH", 126, n) if n < 65536 else struct.pack(">BQ", 127, n))
        with self._lock:
            self._sock.sendall(head + data)

    def tell(self, **message):
        self.send(json.dumps(message).encode(), 1)

    def end(self):
        try:
            self.send(struct.pack(">H", 1000), 8)
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


# ---------- one session ----------
def _number(value, low, high):
    if type(value) is not int:
        raise ValueError
    return max(low, min(high, value))


def start_program(want, mcp_url):
    """Opens the terminal the page asked for: {"program": id, "cols": n, "rows": n, "ratchet": bool}."""
    import contract
    found = installed()
    if want.get("program") not in found:
        raise LookupError
    argv, home = [found[want["program"]]], contract.data_home()
    home.mkdir(parents=True, exist_ok=True)
    if want.get("ratchet") is True:
        argv += PROGRAMS[want["program"]][2](mcp_url, home)
    make = WindowsTerminal if os.name == "nt" else PosixTerminal
    return make(argv, home, child_env(), _number(want.get("cols"), 2, 500), _number(want.get("rows"), 2, 300))


def run_session(ws, h, mcp_url):
    """Runs one terminal until the program or the page ends it."""
    global _CURRENT
    h.connection.settimeout(START_WAIT_S)
    first = ws.receive()
    if not first or not first[0]:
        return
    try:
        want = json.loads(first[1])
    except ValueError:
        return
    if not isinstance(want, dict) or want.get("type") != "start":
        return
    h.connection.settimeout(None)
    try:
        term = start_program(want, mcp_url)
    except LookupError:
        return ws.tell(type="error", message="That program is not installed.")
    except (OSError, ValueError):
        return ws.tell(type="error", message="The program could not be started.")
    _CURRENT = term
    if _KEY is None:  # ratchet.py went away while the program started
        term.close()
        while term.read():  # frees the output side
            pass
        term.end_input()
        _CURRENT = None
        return ws.tell(type="error", message="Ratchet is closing.")
    typed, drawn = queue.Queue(), threading.Condition()
    unshown = 0

    def output():
        nonlocal unshown
        try:
            while data := term.read():
                with drawn:
                    unshown += len(data)
                    while unshown > MAX_UNSHOWN and not term._closing:
                        drawn.wait(0.5)
                ws.send(data)
            term.close()
            ws.tell(type="exit", code=term.code)
        except OSError:  # the page is gone; the terminal is read while it closes, or a program that prints hangs until it is killed
            threading.Thread(target=term.close, daemon=True).start()
            while data and term.read():  # not after its end: the handle is closed then
                pass
        ws.end()

    def keys():
        try:
            while (data := typed.get()) is not None:
                term.write(data)
        except OSError:
            pass
        term.end_input()
    threads = [threading.Thread(target=f, daemon=True) for f in (output, keys)]
    try:
        for t in threads:  # first: they also free the terminal's handles at its end
            t.start()
        ws.tell(type="started")
        while message := ws.receive():
            text, data = message
            if not text:
                typed.put(data)
                continue
            try:  # a broken message is dropped, the terminal goes on
                m = json.loads(data)
                if not isinstance(m, dict):
                    continue
                if m.get("type") == "resize":
                    term.resize(_number(m.get("cols"), 2, 500), _number(m.get("rows"), 2, 300))
                elif m.get("type") == "ack":
                    gone = _number(m.get("bytes"), 0, MAX_UNSHOWN * 4)
                    with drawn:
                        unshown = max(0, unshown - gone)
                        drawn.notify_all()
            except ValueError:
                continue
    finally:
        typed.put(None)
        term.close()
        _CURRENT = None


def handle(h, method, path, mcp_url):
    """The /api/terminal routes of server.py's request handler h."""
    if method != "GET" or path not in ("/api/terminal", "/api/terminal/socket"):
        return h.send(404, {"error": "not found"})
    if path == "/api/terminal":
        found = installed() if _KEY else {}
        return h.send(200, {"available": bool(_KEY), "reason": None if _KEY else WINDOW_ONLY, "help": HELP, "busy": bool(_CURRENT),
                            "programs": [{"id": i, "name": PROGRAMS[i][0]} for i in found],
                            "windows_build": sys.getwindowsversion().build if os.name == "nt" else None})
    if why := refusal(h):
        return h.send(403, {"error": why})
    key = h.headers.get("Sec-WebSocket-Key") or ""
    if h.headers.get("Upgrade", "").lower() != "websocket" or h.headers.get("Sec-WebSocket-Version") != "13" or not key:
        return h.send(400, {"error": "a WebSocket is expected here"})
    if not _ONE.acquire(timeout=END_WAIT_S * 3):  # a reloaded page waits for its old session to end
        return h.send(409, {"error": "a terminal session is already running"})
    try:
        h.sent = h.close_connection = True
        h.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # an echoed key is a few bytes and must not wait
        accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
        h.connection.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                              f"Sec-WebSocket-Accept: {accept}\r\nSec-WebSocket-Protocol: {PROTOCOL}\r\n\r\n").encode())
        ws = Socket(h)
        try:
            run_session(ws, h, mcp_url)
        except (OSError, ValueError, KeyError, TypeError):  # a closed or broken socket; nothing of it goes to the log
            pass
        ws.end()
    finally:
        _ONE.release()


if __name__ == "__main__":
    guard(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:])
