"""R19n: a run's phase (starting, queued, running) is read from one function for every run kind, and "Starting" ends on the worker's own
state write (.mcp/progress.json), not on a printed line and not on a clock. Kinds: console full / coarse / mesh, an AI job (submit_job),
a topology chain, a frame job (no queue wait, no engine line). Run: python -m pytest -q tests/test_r19n_phase.py"""
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
os.environ.setdefault("RATCHET_NO_UPDATE_CHECK", "1")
import contract  # noqa: E402
import oskit  # noqa: E402
import server as console  # noqa: E402


@pytest.fixture
def pd(tmp_path, monkeypatch):
    monkeypatch.setattr(console, "_alive", lambda *a, **k: True)  # the engine process and its watcher are "alive"
    d = tmp_path / "p"; (d / ".console").mkdir(parents=True); (d / ".mcp").mkdir()
    return d


def progress(d):
    (d / ".mcp" / "progress.json").write_text(json.dumps({"pct": 0, "label": "Starting the run", "phase": "mesh", "step": 0, "steps": 0, "started": time.time(), "updated": time.time()}))


@pytest.mark.parametrize("mode", ["full", "coarse", "mesh"])
def test_console_run_kinds(pd, mode):
    (pd / ".console" / ("meshrun.json" if mode == "mesh" else "solve.json")).write_text(json.dumps({"state": "running", "mode": mode, "at": console.now(), "took": {}}))
    assert console.run_phase(pd) == "starting" and console.solve_state(pd)["starting"] is True
    progress(pd)  # the worker left the queue: its own state write, no engine line printed
    assert console.run_phase(pd) == "running" and not console.solve_state(pd).get("starting")
    (pd / ".mcp" / "progress.json").unlink()
    (pd / ".console" / "solve.out").write_text(f"[queue] {contract.QUEUE_WAIT_MSG}\n")
    assert console.run_phase(pd) == "queued"


@pytest.mark.parametrize("mode", ["", "topology", "frame"])
def test_ai_job_kinds(pd, mode):
    (pd / ".mcp" / "job.json").write_text(json.dumps({**oskit.process(), "started": time.time(), **({"mode": mode} if mode else {})}))
    assert console.run_phase(pd) == "starting" and console.queue_of(pd) == "starting"
    if mode != "frame":  # a queued job names its wait; a frame job never queues
        (pd / ".mcp" / "engine.out").write_text(f"[queue] {contract.QUEUE_WAIT_MSG}\n")
        assert console.run_phase(pd) == "queued" and console.queue_of(pd) == "queued"
        (pd / ".mcp" / "engine.out").write_text("")
    progress(pd)  # a frame job prints no line at all: the state write alone ends Starting
    assert console.run_phase(pd) == "running" and console.queue_of(pd) == "started"
    (pd / ".mcp" / "rc").write_text("0")
    assert console.run_phase(pd) is None


def test_done_of_which_run(pd):  # the process of a run lives a moment longer than its result: "Done" stays until then, and the "Done" of the run before does not show
    t = time.time(); (pd / ".mcp" / "job.json").write_text(json.dumps({**oskit.process(), "started": t})); f = pd / ".mcp" / "progress.json"
    done = {"pct": 100, "label": "Done", "phase": "done", "step": 1, "steps": 1, "started": t}
    f.write_text(json.dumps({**done, "updated": t + 1})); assert console.progress_of(pd)["label"] == "Done"
    f.write_text(json.dumps({**done, "updated": t - 0.5})); assert console.progress_of(pd)["label"] == "Starting the run"


def test_no_run_no_phase(pd):
    assert console.run_phase(pd) is None


def test_every_launch_clears_the_last_runs_state_write():
    # a stale progress.json would end Starting at once: both launchers remove it before the worker starts
    src = (APP / "console" / "server.py").read_text(encoding="utf-8"); msrc = (APP / "mcp_server.py").read_text(encoding="utf-8")
    assert re.search(r'for n in \("progress\.json", "cancel"[^:]*: .*\.unlink\(missing_ok=True\).*\n\s*if mode != "mesh": run_file', src)
    assert re.search(r'for f in \(m / "rc", m / "engine\.out", m / "progress\.json"', msrc)
    jobs = (APP / "jobs.py").read_text(encoding="utf-8")  # the worker writes it for every kind, right after the queue (frame skips the queue)
    assert re.search(r'wait_turn\(.*\n\s*contract\.write_progress\(pd, 0, "Starting the run", "mesh", reset=True\)', jobs)


def test_parts_list_row_carries_the_phase(pd, monkeypatch):
    monkeypatch.setattr(console, "PARTS", pd.parent)
    (pd / "brief.json").write_text(json.dumps({"title": "P"}))
    (pd / ".console" / "solve.json").write_text(json.dumps({"state": "running", "mode": "full", "at": console.now(), "took": {}}))
    assert console.summary(pd)["phase"] == "starting"
    progress(pd)
    assert console.summary(pd)["phase"] == "running"


def test_mcp_state_word_follows_the_one_phase(pd, monkeypatch):
    """mcp_server.state() (job_status, list_parts, the one-job-at-a-time refusals) never calls a Starting or Queued job "running"."""
    import mcp_server
    monkeypatch.setattr(mcp_server, "queue_note", lambda *a, **k: "")
    (pd / ".mcp" / "job.json").write_text(json.dumps({**oskit.process(), "started": time.time()}))
    assert mcp_server.state(pd)[0] == "starting" and console.run_phase(pd) == "starting"
    with pytest.raises(Exception, match="starting"):
        mcp_server.not_busy(pd)  # a starting job still refuses a second submit
    (pd / ".mcp" / "engine.out").write_text(f"[queue] {contract.QUEUE_WAIT_MSG}\n")
    assert mcp_server.state(pd)[0] == "queued" and console.run_phase(pd) == "queued"
    (pd / ".mcp" / "engine.out").write_text(""); progress(pd)
    assert mcp_server.state(pd)[0] == "running" and console.run_phase(pd) == "running"
    # the console's own solve, as the AI sees it
    (pd / ".mcp" / "job.json").unlink(); (pd / ".mcp" / "progress.json").unlink()
    (pd / ".console" / "solve.json").write_text(json.dumps({"state": "running", "mode": "full", "at": console.now(), "took": {}}))
    assert mcp_server.state(pd)[0] == "starting"
    progress(pd)
    assert mcp_server.state(pd)[0] == "running"
