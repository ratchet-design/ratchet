"""console/terminal.py: a session in the Ratchet window works, and everybody else is refused. No AI runs here: folders on PATH hold
stand-ins named claude, codex and agy that start tests/fake_ai.py, so the real finding, starting and ending code is what is tested.
Run: python -m pytest -q tests/test_terminal.py   (Windows and Linux)"""
import base64
import http.client
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from testkit import free_port

import psutil
import pytest

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))
import ratchet  # noqa: E402
from console import terminal  # noqa: E402

FAKE = Path(__file__).resolve().parent / "fake_ai.py"


def fake_programs(folder, names=("claude", "codex", "agy")):
    """Stand-ins as npm installs a program: a .cmd on Windows, an executable script elsewhere."""
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        if os.name == "nt":
            (folder / f"{n}.cmd").write_text(f'@SETLOCAL\r\n@endLocal & goto #_undefined_# 2>NUL || "{sys.executable}" "{FAKE}" %*\r\n', encoding="utf-8")
        else:
            (folder / n).write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n', encoding="utf-8")
            (folder / n).chmod(0o755)
    return folder


class Console:
    """A console started the way ratchet.py starts it, for its window or for a browser."""

    def __init__(self, tmp, window=True):
        self.port, self.home, self.log = free_port(), tmp / "home & co", tmp / "console.log"
        env = dict(os.environ, PORT=str(self.port), MCP_URL="http://127.0.0.1:18081", RATCHET_HOME=str(self.home), RATCHET_LAUNCHER="1",
                   RATCHET_NO_UPDATE_CHECK="1", PYTHONUTF8="1", PATH=str(fake_programs(tmp / "programs")) + os.pathsep + os.environ["PATH"])
        env.pop("PARTS_DIR", None)
        if window:
            env["RATCHET_WINDOW"] = "1"
        real, ratchet.WINDOW_KEY = subprocess.Popen, None
        with open(self.log, "wb") as out:
            ratchet.subprocess = types.SimpleNamespace(**{**vars(subprocess), "Popen": lambda *a, **k: real(*a, stdout=out, stderr=out, **k)})
            try:
                self.proc = ratchet.start_server("console/server.py", env)
            finally:
                ratchet.subprocess = subprocess
        self.key = ratchet.WINDOW_KEY
        ratchet.wait_until_up(f"http://127.0.0.1:{self.port}/healthz", self.proc, "console")

    def token(self):
        return terminal.new_token(self.key)

    def get(self, path="/api/terminal"):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", path)
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def open(self, token, host=None, origin="same", extra=()):
        """The WebSocket handshake. Returns (HTTP status, socket)."""
        host = host or f"localhost:{self.port}"
        lines = ["GET /api/terminal/socket HTTP/1.1", f"Host: {host}", "Upgrade: websocket", "Connection: Upgrade", "Sec-WebSocket-Version: 13",
                 "Sec-WebSocket-Key: " + base64.b64encode(os.urandom(16)).decode(), *extra]
        if origin:
            lines.append("Origin: " + (f"http://{host}" if origin == "same" else origin))
        lines.append("Sec-WebSocket-Protocol: ratchet-terminal" + (f", {token}" if token else ""))
        s = socket.create_connection(("127.0.0.1", self.port), 10)
        s.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head and (b := s.recv(1)):
            head += b
        return int(head.split()[1]), s

    def session(self, program="claude", **start):
        status, s = self.open(self.token())
        assert status == 101, status
        t = Session(s)
        OPEN.append(s)
        t.tell(type="start", program=program, **{"cols": 100, "rows": 30, "ratchet": False, **start})
        return t

    def stop(self):
        self.proc.kill()
        self.proc.wait(10)


class Session:
    """The page's side of the WebSocket."""

    def __init__(self, s):
        self.s, self.buf, self.text, self.messages, self.closed, self.acks = s, b"", "", [], False, True

    def frame(self, op, data):
        mask, n = os.urandom(4), len(data)
        head = bytes([128 | op]) + (bytes([128 | n]) if n < 126 else struct.pack(">BH", 254, n) if n < 65536 else struct.pack(">BQ", 255, n))
        self.s.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def tell(self, **m):
        self.frame(1, json.dumps(m).encode())

    def type(self, text):
        self.frame(2, text.encode())

    def pump(self, wait):
        """Reads one frame if it comes within `wait` seconds."""
        self.s.settimeout(wait)
        try:
            while True:
                b = self.buf
                if len(b) >= 2:
                    n, at = b[1], 2
                    if n == 126:
                        n, at = (struct.unpack(">H", b[2:4])[0], 4) if len(b) >= 4 else (1 << 60, 4)
                    elif n == 127:
                        n, at = (struct.unpack(">Q", b[2:10])[0], 10) if len(b) >= 10 else (1 << 60, 10)
                    if len(b) >= at + n:
                        op, data, self.buf = b[0] & 15, b[at:at + n], b[at + n:]
                        break
                got = self.s.recv(65536)
                if not got:
                    self.closed = True
                    return
                self.buf += got
        except TimeoutError:
            return
        except OSError:
            self.closed = True
            return
        if op == 1:
            self.messages.append(json.loads(data))
        elif op == 2:
            self.text += data.decode("utf-8", "replace")
            if self.acks:
                self.tell(type="ack", bytes=len(data))
        elif op == 8:
            self.closed = True

    def wait(self, pattern, seconds=20):
        """Reads until the plain text (colours and cursor moves removed) matches; returns the match and forgets the text before it."""
        end = time.monotonic() + seconds
        while True:
            plain = re.sub(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[\[(][0-9;?]*[ -/]*[@-~]", "", self.text)
            if m := re.search(pattern, plain):
                self.text = ""
                return m
            self.text = self.text[-20000:]
            assert time.monotonic() < end and not self.closed, (pattern, plain[-600:], self.messages)
            self.pump(0.5)

    def wait_closed(self, seconds=20):
        end = time.monotonic() + seconds
        while not self.closed and time.monotonic() < end:
            self.pump(0.5)
        assert self.closed


OPEN = []


@pytest.fixture(autouse=True)
def close_sessions():
    yield
    while OPEN:
        OPEN.pop().close()


def running(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def gone(pids, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not any(running(p) for p in pids):
            return True
        time.sleep(0.1)
    return False


@pytest.fixture(scope="module")
def con():
    with tempfile.TemporaryDirectory(prefix="terminal-", ignore_cleanup_errors=True) as d:
        c = Console(Path(d))
        yield c
        c.stop()


@pytest.fixture
def own():
    """A console of the test's own, for tests that end it."""
    with tempfile.TemporaryDirectory(prefix="terminal-", ignore_cleanup_errors=True) as d:
        c = Console(Path(d))
        yield c
        c.stop()


# ---------- it works ----------
def test_colours_typing_resize_and_exit_code(con):
    t = con.session()
    end = time.monotonic() + 20
    while "truecolour" not in t.text and time.monotonic() < end:
        t.pump(0.5)
    assert re.search(r"\x1b\[[0-9;]*31m", t.text) and "38;2;255;107;26" in t.text, repr(t.text)
    t.wait(r"\u2500\u2502 caf\u00e9 \u2713[\s\S]*ready>")
    t.type("hello caf\u00e9\r")
    t.wait(r"you typed 10: hello caf\u00e9")
    t.type("size\r")
    t.wait("size=100x30")
    t.tell(type="resize", cols=72, rows=20)
    time.sleep(0.5)
    t.type("size\r")
    t.wait("size=72x20")
    t.type("exit 3\r")
    t.wait_closed()
    assert t.messages[0] == {"type": "started"} and t.messages[-1] == {"type": "exit", "code": 3}, t.messages


def test_broken_messages_are_dropped_and_the_session_goes_on(con):
    t = con.session()
    t.wait("ready>")
    for bad in (b"not json", b"[1, 2]", b"null", b'{"type": "resize", "cols": "x"}', b'{"type": "ack"}'):
        t.frame(1, bad)
    t.type("size\r")
    t.wait("size=100x30")
    t.type("exit 0\r")
    t.wait_closed()


def test_ctrl_c_interrupts_and_the_session_goes_on(con):
    t = con.session()
    t.wait("ready>")
    t.type("sleep\r")
    t.wait("sleeping")
    t.type("\x03")
    t.wait(r"got ctrl\+c", 10)
    t.type("again\r")
    t.wait("you typed 5: again")
    t.type("exit 0\r")
    t.wait_closed()
    assert t.messages[-1] == {"type": "exit", "code": 0}


def test_a_page_that_does_not_draw_makes_the_program_wait(con):
    t = con.session()
    t.wait("ready>")
    t.acks = False
    t.type("flood\r")
    end, size = time.monotonic() + 4, 0
    while time.monotonic() < end:
        t.pump(0.3)
    size = len(t.text)
    assert size < terminal.MAX_UNSHOWN * 1.5 and "flood-done" not in t.text, size
    t.acks = True
    t.tell(type="ack", bytes=size)
    t.wait("flood-done", 40)
    t.s.close()


def test_starts_in_the_data_folder_with_a_clean_environment(con):
    t = con.session()
    t.wait("ready>")
    t.tell(type="resize", cols=400, rows=30)
    t.type("cwd\r")
    assert Path(t.wait("cwd=(.*?) end-cwd")[1]).samefile(con.home)
    for name in ("MCP_URL", "PORT", "RATCHET_LAUNCHER", "RATCHET_WINDOW"):
        t.type(f"env {name}\r")
        assert t.wait(f"env {name}=(.*?) end-env")[1] == "(none)", name
    t.s.close()


@pytest.mark.parametrize("program", ["claude", "codex", "agy"])
def test_ratchet_tools_are_connected_without_touching_a_global_config(con, program):
    agy = con.home / ".agents" / "mcp_config.json"
    if program == "agy":  # the user's own entry in that file stays
        agy.parent.mkdir(parents=True, exist_ok=True)
        agy.write_text('{"mcpServers": {"mine": {"serverUrl": "http://x"}}}', encoding="utf-8")
    t = con.session(program, ratchet=True, cols=400)
    t.wait("ready>")
    t.type("args\r")
    args = t.wait("args=(.*?) end-args")[1]
    t.s.close()
    url = "http://127.0.0.1:18081/mcp"
    if program == "claude":
        flag, file = args.split("|")
        assert flag == "--mcp-config" and Path(file).is_relative_to(con.home)
        assert json.loads(Path(file).read_text(encoding="utf-8")) == {"mcpServers": {"ratchet": {"type": "http", "url": url}}}
    elif program == "codex":
        assert args == f"-c|mcp_servers.ratchet.url={url}"
    else:
        assert args == "" and json.loads(agy.read_text(encoding="utf-8"))["mcpServers"] == {"mine": {"serverUrl": "http://x"}, "ratchet": {"serverUrl": url}}


def test_only_known_programs_start(con):
    for program in ("sh", "cmd", "../claude", "claude & calc", None, 3):
        t = con.session(program)
        t.wait_closed()
        assert t.messages == [{"type": "error", "message": "That program is not installed."}], (program, t.messages)


def test_info_lists_what_is_installed(con):
    s, d = con.get()
    assert s == 200 and d["available"] and d["busy"] is False and d["help"].endswith("then press Try again.") and [p["id"] for p in d["programs"]] == ["claude", "codex", "agy"]


# ---------- nothing is left behind ----------
def pids_of(t):
    t.wait("ready>")
    t.type("spawn\r")
    pids = [int(p) for p in t.wait(r"pids=(\d+,\d+);")[1].split(",")]
    assert all(psutil.pid_exists(p) for p in pids)
    return pids


def test_closing_the_page_ends_every_process(con):
    t = con.session()
    pids = pids_of(t)
    t.s.close()
    assert gone(pids)
    con.session().wait("ready>")  # and the next session can start


def test_a_program_that_prints_when_the_page_closes_ends_by_itself(con):
    t = con.session()
    t.wait("ready>")
    t.acks = False
    t.type("flood\r")
    t.pump(1)
    time.sleep(1)  # the page no longer draws, so the program waits in the middle of its output
    start = time.monotonic()
    t.s.close()
    status, s = con.open(con.token())  # is answered when the old session is over
    took = time.monotonic() - start
    s.close()
    assert status == 101 and took < terminal.END_WAIT_S * 0.75, took  # after END_WAIT_S it is killed


def test_the_program_ending_ends_what_it_started(con):
    t = con.session()
    pids = pids_of(t)
    t.type("exit 0\r")
    t.wait_closed()
    assert gone(pids) and t.messages[-1] == {"type": "exit", "code": 0}


def test_killing_the_console_ends_every_process(own):
    pids = pids_of(own.session())
    own.proc.kill()
    assert gone(pids)


def test_the_launcher_going_away_ends_the_session_and_disables_it(own):
    pids = pids_of(own.session())
    own.proc.stdin.close()  # what the console sees when ratchet.py dies
    assert gone(pids)
    assert own.open(own.token())[0] == 403 and own.get()[1]["available"] is False


# ---------- everybody else is refused ----------
def test_token_missing_reused_expired_or_forged(con, monkeypatch):
    assert con.open(None)[0] == 403
    token = con.token()
    status, s = con.open(token)
    assert status == 101
    s.close()
    assert con.open(token)[0] == 403, "a token works once"
    good = con.token()
    for bad in (good[:-1] + ("0" if good[-1] != "0" else "1"), good.replace(".", "", 1), "a.b.c", "", good + ", " + con.token(),
                terminal.new_token(b"x" * 32), str(int(good.split(".")[0]) + 60) + good[good.index("."):]):
        assert con.open(bad)[0] == 403, bad
    monkeypatch.setattr(terminal, "TOKEN_TTL_S", -1)
    assert con.open(con.token())[0] == 403, "expired"
    assert con.open(good)[0] == 101, "the untouched one still works"


def test_wrong_origin(con):
    for origin in (None, "null", "https://evil.example", f"http://localhost:{con.port + 1}", f"https://localhost:{con.port}",
                   f"http://127.0.0.1:{con.port}", f"http://localhost:{con.port}.evil.example", "http://localhost"):
        assert con.open(con.token(), origin=origin)[0] == 403, origin
    assert con.open(con.token(), extra=("Origin: https://evil.example",))[0] == 403, "two Origin headers"


def test_wrong_host(con):
    for host in ("evil.example", f"evil.example:{con.port}", f"localhost:{con.port + 1}", f"localhost.evil.example:{con.port}", "localhost"):
        assert con.open(con.token(), host=host)[0] == 403, host


def test_refused_requests_do_not_spend_the_token(con):
    token = con.token()
    assert con.open(token, origin="https://evil.example")[0] == 403
    assert con.open(token)[0] == 101


def test_non_local_address(con, monkeypatch):
    """The console listens on 127.0.0.1 only, and a request that came from another address is refused all the same."""
    lan = [a.address for i in psutil.net_if_addrs().values() for a in i if a.family == socket.AF_INET and not a.address.startswith(("127.", "169.254."))]
    assert lan, "this machine has no other address to try"
    for a in lan:
        with pytest.raises(OSError):
            socket.create_connection((a, con.port), 1.5)
    key = b"k" * 32
    monkeypatch.setattr(terminal, "_KEY", key)

    def why(client, bound):
        h = http.client.HTTPMessage()
        for k, v in (("Host", "localhost:8080"), ("Origin", "http://localhost:8080"), ("Sec-WebSocket-Protocol", "ratchet-terminal, " + terminal.new_token(key))):
            h[k] = v
        return terminal.refusal(types.SimpleNamespace(client_address=(client, 5), server=types.SimpleNamespace(server_address=(bound, 8080)), headers=h))
    assert why("127.0.0.1", "127.0.0.1") is None
    assert "only this computer" in why("192.168.1.20", "127.0.0.1") and "only this computer" in why("127.0.0.1", "0.0.0.0")


def test_browser_mode_is_refused():
    with tempfile.TemporaryDirectory(prefix="terminal-", ignore_cleanup_errors=True) as d:
        c = Console(Path(d), window=False)
        try:
            s, info = c.get()
            assert s == 200 and info["available"] is False and info["programs"] == [] and "only in the Ratchet window" in info["reason"]
            assert c.key is None and c.open(terminal.new_token(b"\0" * 32))[0] == 403 and c.open(None)[0] == 403
        finally:
            c.stop()


def test_the_launcher_marks_only_the_console_and_only_for_the_window(monkeypatch):
    """RATCHET_WINDOW set by hand must not turn browser mode into window mode, and the MCP server never gets it."""
    import test_ratchet_restart as R
    monkeypatch.setenv("RATCHET_WINDOW", "1")
    for window in (False, True):
        marked = {}
        monkeypatch.setattr(ratchet, "gui_available", lambda: window)
        monkeypatch.setattr(ratchet, "run_window", lambda url, serve, one: 0)

        with monkeypatch.context() as m:
            real = m.setattr
            m.setattr = lambda obj, name, value: real(obj, name, (lambda script, env: marked.update({script: "RATCHET_WINDOW" in env}) or value(script, env))
                                                      if name == "start_server" else value)
            R.run_main(m, [1], argv=() if window else ("--browser",))
        assert marked == {"console/server.py": window, "mcp_server.py": False}, marked


def test_other_methods_and_paths(con):
    for method in ("POST", "PUT", "OPTIONS", "HEAD"):
        c = http.client.HTTPConnection("127.0.0.1", con.port, timeout=10)
        c.request(method, "/api/terminal/socket")
        assert c.getresponse().status >= 400, method
    assert con.get("/api/terminal/token")[0] == 404


# ---------- nothing is written down ----------
def test_what_is_typed_and_shown_is_never_logged(con):
    t = con.session()
    t.wait("ready>")
    t.type("SECRET-4711\r")
    t.wait("SECRET-4711")
    t.frame(1, b"SECRET-4711 is not JSON")  # a broken message must not reach the log either; the session goes on
    t.type("exit 0\r")
    t.wait_closed()
    time.sleep(0.3)
    files = [con.log, *(p for p in con.home.rglob("*") if p.is_file())]
    for f in files:
        assert b"SECRET-4711" not in f.read_bytes(), f
    assert con.key.hex().encode() not in con.log.read_bytes()


# ---------- small parts ----------
def test_programs_in_the_current_folder_are_not_picked_up(tmp_path, monkeypatch):
    fake_programs(tmp_path, ("codex",))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join([".", "", "relative"]))
    assert all(os.path.isabs(d) for d in terminal.search_path())
    assert terminal.find_program("codex", terminal.search_path()) != str(tmp_path / "codex.cmd")


@pytest.mark.skipif(os.name != "nt", reason="cmd.exe")
def test_npm_shim_of_an_exe_is_skipped(tmp_path):
    shim, exe = tmp_path / "claude.cmd", tmp_path / "node_modules" / "x" / "claude.exe"
    shim.write_text('@ECHO off\r\nSETLOCAL\r\n"%dp0%\\node_modules\\x\\claude.exe"   %*\r\n', encoding="utf-8")
    assert terminal.command_line([str(shim), "-c"])[0].lower().endswith("cmd.exe"), "the target is not there"
    exe.parent.mkdir(parents=True)
    exe.touch()
    assert terminal.command_line([str(shim), "--mcp-config", "a b"]) == (str(exe), subprocess.list2cmdline([str(exe), "--mcp-config", "a b"]))


@pytest.mark.skipif(os.name != "nt", reason="cmd.exe")
def test_batch_files_refuse_what_cmd_cannot_quote(tmp_path):
    shim = tmp_path / "a b.cmd"
    shim.touch()
    assert terminal.command_line([str(shim), "-c", "u=http://h/p"])[1].endswith(f'/d /s /c ""{shim}" "-c" "u=http://h/p""')
    for bad in ('a"b', "%PATH%", "a\nb"):
        with pytest.raises(ValueError):
            terminal.command_line([str(shim), bad])
