"""POST /api/update (console/server.py update_now): the checks, the git steps (fake git here, no network), the restart choice."""
import http.client
import os
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP / "console"))
sys.path.insert(0, str(APP))
import server as srv  # noqa: E402


class FakeGit:
    """Answers git calls from a table: answers[first arg] = (code, stdout, stderr). Records every call."""

    def __init__(self, **answers):
        self.calls = []
        self.answers = {"rev-parse": (0, "true\n", ""), "status": (0, "", ""), "fetch": (0, "", ""),
                        "diff": (0, "", ""), "checkout": (0, "", "")}
        self.answers.update(answers)

    def __call__(self, *args):
        self.calls.append(args)
        return self.answers[args[0]]


@pytest.fixture
def world(monkeypatch):
    """Everything update_now() touches, replaced: git, the release lookup, the job check, the restart timer."""
    monkeypatch.delenv("RATCHET_LAUNCHER", raising=False)
    monkeypatch.setattr(srv.contract, "version", lambda: "0.1.0")
    monkeypatch.setattr(srv, "latest_version", lambda: "0.2.0")
    monkeypatch.setattr(srv, "job_running", lambda: False)
    restarts = []
    monkeypatch.setattr(srv, "schedule_restart_exit", lambda: restarts.append(True))
    fake = FakeGit()
    monkeypatch.setattr(srv, "git", fake)
    return type("W", (), {"git": fake, "restarts": restarts, "mp": monkeypatch})


def test_newer_than_is_numeric_and_strict():
    assert srv.newer_than("0.1.0", "0.1.1") and srv.newer_than("0.9.0", "0.10.0")
    assert srv.newer_than("v1.2.0", "1.2.1") and srv.newer_than("1.2", "1.2.1")
    assert not srv.newer_than("1.2.0", "1.2.0") and not srv.newer_than("1.3.0", "1.2.9")
    assert not srv.newer_than("1.2.0", None) and not srv.newer_than("x.y", "1.0.0")


def test_not_a_checkout_refuses_before_any_fetch(world):
    world.git.answers["rev-parse"] = (128, "", "fatal: not a git repository")
    code, body = srv.update_now()
    assert code == 409 and "cannot update itself" in body["error"], body
    assert world.git.calls == [("rev-parse", "--is-inside-work-tree")] and not world.restarts


def test_running_job_refuses_with_no_git_call(world):
    world.mp.setattr(srv, "job_running", lambda: True)
    code, body = srv.update_now()
    assert code == 409 and "solve or AI run is going" in body["error"], body
    assert world.git.calls == [] and not world.restarts


def test_modified_tracked_files_refuse(world):
    world.git.answers["status"] = (0, " M ratchet.py\n", "")
    code, body = srv.update_now()
    assert code == 409 and "changed Ratchet's files" in body["error"]
    assert world.git.calls[-1] == ("status", "--porcelain", "--untracked-files=no")
    assert not any(c[0] == "fetch" for c in world.git.calls)


def test_no_newer_version_refuses(world):
    world.mp.setattr(srv, "latest_version", lambda: "0.1.0")
    assert srv.update_now() == (409, {"error": "No newer version is available."})
    world.mp.setattr(srv, "latest_version", lambda: None)  # offline: no answer from the site
    assert srv.update_now()[0] == 409
    assert not any(c[0] == "fetch" for c in world.git.calls)


def test_fetch_failure_is_502_with_last_stderr_line(world):
    world.git.answers["fetch"] = (128, "", "fatal: could not read from remote\nfatal: unable to access 'https://x/': Could not resolve host\n")
    assert srv.update_now() == (502, {"error": "fatal: unable to access 'https://x/': Could not resolve host"})
    assert world.git.calls[-1] == ("fetch", "--tags", "origin") and not world.restarts


def test_checkout_failure_is_502(world):
    world.git.answers["checkout"] = (1, "", "error: pathspec 'v0.2.0' did not match\n")
    assert srv.update_now() == (502, {"error": "error: pathspec 'v0.2.0' did not match"})
    assert world.git.calls[-1] == ("checkout", "--quiet", "v0.2.0")


def test_success_with_launcher_and_same_lock_restarts_automatically(world):
    world.mp.setenv("RATCHET_LAUNCHER", "1")
    assert srv.update_now() == (200, {"updated": True, "version": "0.2.0", "restart": "auto"})
    assert ("fetch", "--tags", "origin") in world.git.calls
    assert ("diff", "--name-only", "HEAD", "v0.2.0", "--", "pixi.lock") in world.git.calls
    assert world.git.calls[-1] == ("checkout", "--quiet", "v0.2.0")
    assert world.restarts == [True]


def test_success_without_launcher_is_manual(world):
    assert srv.update_now() == (200, {"updated": True, "version": "0.2.0", "restart": "manual"})
    assert not world.restarts


def test_changed_pixi_lock_is_manual_even_under_launcher(world):
    world.mp.setenv("RATCHET_LAUNCHER", "1")
    world.git.answers["diff"] = (0, "pixi.lock\n", "")
    assert srv.update_now() == (200, {"updated": True, "version": "0.2.0", "restart": "manual"})
    assert not world.restarts and world.git.calls[-1] == ("checkout", "--quiet", "v0.2.0")


def test_failed_lock_diff_is_502_and_no_checkout(world):
    world.mp.setenv("RATCHET_LAUNCHER", "1")
    world.git.answers["diff"] = (128, "", "fatal: bad revision 'v0.2.0'\n")
    assert srv.update_now() == (502, {"error": "fatal: bad revision 'v0.2.0'"})
    assert not any(c[0] == "checkout" for c in world.git.calls) and not world.restarts


def test_second_update_while_one_runs_is_409(world):
    assert srv.UPDATE_LOCK.acquire(blocking=False)
    try:
        assert srv.update_now() == (409, {"error": "An update is already running."})
    finally:
        srv.UPDATE_LOCK.release()
    assert world.git.calls == []


def test_job_running_sees_a_live_mcp_job_and_ignores_a_finished_one(tmp_path, monkeypatch):
    import json
    part = tmp_path / "p1"
    (part / ".mcp").mkdir(parents=True)
    monkeypatch.setattr(srv, "part_dirs", lambda: [part])
    (part / ".mcp" / "job.json").write_text(json.dumps(srv.oskit.process()))
    assert srv.job_running() is True
    (part / ".mcp" / "rc").write_text("0")
    assert srv.job_running() is False
    (part / ".mcp" / "rc").unlink()
    (part / ".mcp" / "job.json").write_text(json.dumps({"pid": 2 ** 30}))  # a pid that is not alive
    assert srv.job_running() is False


def test_restart_exit_is_scheduled_one_second_out_with_code_75(monkeypatch):
    calls = []

    class FakeTimer:
        def __init__(self, secs, fn):
            calls.append(secs); self.fn = fn

        def start(self):
            calls.append("started"); self.fn()
    monkeypatch.setattr(srv.threading, "Timer", FakeTimer)
    monkeypatch.setattr(srv, "stop_children", lambda: calls.append("children stopped"))
    monkeypatch.setattr(srv.os, "_exit", lambda code: calls.append(("exit", code)))
    srv.schedule_restart_exit()
    assert calls == [1.0, "started", "children stopped", ("exit", 75)] and srv.UPDATE_EXIT == 75


def test_route_is_post_only_and_guarded(world):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    try:
        def req(method, origin=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            h = {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"}
            if origin:
                h["Origin"] = origin
            c.request(method, "/api/update", b"{}", h)
            r = c.getresponse()
            data = r.read()
            c.close()
            return r.status, data

        world.git.answers["rev-parse"] = (128, "", "fatal: not a git repository")
        status, data = req("POST")
        assert status == 409 and b"cannot update itself" in data, (status, data)
        n = len(world.git.calls)
        assert req("POST", origin="http://evil.example")[0] == 403, "a page on another site is refused"
        assert len(world.git.calls) == n, "a refused request runs no git"
        assert req("GET")[0] == 404, "update is POST only"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_installed_copy_points_to_the_installer_and_runs_no_git(world, tmp_path):
    mark = tmp_path / "install.json"
    mark.write_text("{}")
    world.mp.setattr(srv, "INSTALL_MARK", mark)
    code, body = srv.update_now()
    assert code == 409 and "newest installer" in body["error"], body
    assert world.git.calls == [] and not world.restarts
