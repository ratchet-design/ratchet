"""ratchet.py: a console exit with code 75 (an applied update) starts both servers again; any other exit stops Ratchet."""
import sys
import types
from pathlib import Path
from unittest import mock

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))
import ratchet  # noqa: E402


class FakeProc:
    def __init__(self, script, returncode=None):
        self.script = script
        self.returncode = returncode
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


def run_main(monkeypatch, console_codes, mcp_code=None, argv=("--browser",), starts=None):
    """Runs ratchet.main() with fake servers: console_codes[i] is the console's exit code on start i (None: runs on)."""
    monkeypatch.setenv("PORT", "18080")
    monkeypatch.setenv("MCP_PORT", "18081")
    monkeypatch.setattr(ratchet, "port_free", lambda port: True)
    monkeypatch.setattr(ratchet, "wait_until_up", lambda *a: None)
    monkeypatch.setattr(ratchet, "stop_servers", lambda procs: [p.terminate() for p in procs if p.poll() is None])
    monkeypatch.setattr(ratchet.time, "sleep", lambda s: None)
    monkeypatch.setattr(ratchet.signal, "signal", lambda *a: None)
    monkeypatch.setattr(ratchet.webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setattr(ratchet, "ChildJob", lambda: None)
    opened, starts, procs = [], ([] if starts is None else starts), []
    codes = list(console_codes)

    def fake_start(script, env):
        starts.append((script, env.get("RATCHET_LAUNCHER")))
        if script == "console/server.py":
            p = FakeProc(script, codes.pop(0) if codes else 0)
        else:
            p = FakeProc(script, mcp_code)
        procs.append(p)
        return p
    monkeypatch.setattr(ratchet, "start_server", fake_start)
    return ratchet.main(list(argv)), opened, starts, procs


def test_console_exit_75_stops_mcp_and_starts_both_again(monkeypatch):
    # run 1: console exits 75 (update applied); run 2: console then exits 0, so main returns 1
    code, opened, starts, procs = run_main(monkeypatch, [ratchet.RESTART_EXIT, 0])
    assert code == 1
    assert starts == [("console/server.py", "1"), ("mcp_server.py", "1"), ("console/server.py", "1"), ("mcp_server.py", "1")], starts
    assert procs[1].terminated, "the MCP server of run 1 is stopped before the restart"
    assert opened == ["http://localhost:18080"], "the browser opens once, not again after the restart"


def test_other_console_exit_stops_ratchet(monkeypatch):
    code, opened, starts, procs = run_main(monkeypatch, [1])
    assert code == 1 and len(starts) == 2 and procs[1].terminated


def test_mcp_exit_75_does_not_restart(monkeypatch):
    code, opened, starts, procs = run_main(monkeypatch, [None], mcp_code=ratchet.RESTART_EXIT)
    assert code == 1 and len(starts) == 2


def test_window_stays_open_while_an_update_restarts_both(monkeypatch):
    starts, destroyed = [], []

    def show():  # the fake window stays open until both servers were started twice, then the user closes it
        while len(starts) < 4:
            ratchet.threading.Event().wait(0.05)
    fake = types.SimpleNamespace(settings={}, start=lambda **kw: show(),
                                 create_window=lambda *a, **kw: types.SimpleNamespace(destroy=lambda: destroyed.append(1), expose=lambda *f: None, events=mock.MagicMock()))
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr(ratchet, "gui_available", lambda: True)
    code, opened, starts, procs = run_main(monkeypatch, [ratchet.RESTART_EXIT, None], argv=(), starts=starts)
    assert code == 0 and len(starts) == 4 and procs[1].terminated
    assert not opened and not destroyed, "no browser tab, and the window is not closed by the restart"
