"""S1 run status: a setup check or a STEP build that times out because the PC is busy runs once more before the user is told,
and the words the user then reads are plain sentences. Run: python -m pytest -q console/test_s1_retry.py"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
TMP = Path(tempfile.mkdtemp(prefix="console-s1-"))
os.environ["PARTS_DIR"] = str(TMP / "parts")
os.environ["RATCHET_NO_UPDATE_CHECK"] = "1"
(TMP / "parts" / "p1").mkdir(parents=True)
import server  # noqa: E402


def fake_run(outcomes, calls):
    def run(*a, **k):
        calls.append(1)
        o = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
        if o == "timeout": raise subprocess.TimeoutExpired("engine.py", 60)
        return subprocess.CompletedProcess(a, 0, stdout="", stderr="")
    return run


def test_setup_check_timeout_is_retried_once_then_plain(monkeypatch):
    calls = []
    monkeypatch.setattr(server.check, "run", fake_run(["timeout", "ok"], calls))
    code, body = server.save_setup("p1", {"setup": {"analysis": "static"}, "check_only": True})
    assert len(calls) == 2 and code != 500, (code, body)  # one timeout is no fault of the user: the console tried again
    calls.clear()
    monkeypatch.setattr(server.check, "run", fake_run(["timeout", "timeout"], calls))
    code, body = server.save_setup("p1", {"setup": {"analysis": "static"}, "check_only": True})
    assert len(calls) == 2 and code == 500  # told only after the second try
    assert body["error"][0].isupper() and "PC is busy" in body["error"] and "60 s" not in body["error"], body


def test_build_timeout_wording_names_no_script():
    msg = server.build_error(TMP / "parts" / "p1", 2, "part.py timed out after 120 s")
    assert "part.py" not in msg and "busy" in msg and msg[0].isupper(), msg
    assert server.TIMEOUT_RE.search("part.py timed out after 120 s")


def test_queue_info_names_when_the_holder_started(monkeypatch):
    lock = TMP / "engine.lock"
    monkeypatch.setattr(server.oskit, "lock_path", lambda: lock)
    Path(str(lock) + ".run").write_text("1000.0")
    q = server.queue_info()
    assert q["since"] == 1000.0 and q["outside"] is True and "head_min" in q  # the page names who holds the engine, and since when
