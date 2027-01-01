"""One run at a time, and no run that takes the last finished result with it: a run of the page and a run of the AI are each ended by Stop job, by cancel_job and by a crash
(the app and the run's processes are killed), and the last finished result is there again, whole, with every surface saying the same state.
Run: pixi run --frozen python -m pytest tests/test_run_control.py"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

import psutil, pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("RUN_CONTROL_ROOT") or tempfile.mkdtemp(prefix="run-control-")); PARTS = ROOT / "parts"; PARTS.mkdir(exist_ok=True)
os.environ.update(RUN_CONTROL_ROOT=str(ROOT), PARTS_DIR=str(PARTS), DATA_HOME=str(ROOT), ENGINE_LOCK=str(ROOT / "engine.lock"))
sys.path[:0] = [str(HERE), str(HERE / "console"), str(HERE / "tests")]
import oskit, testkit
import mcp_server as ms
import server as console
import picwait

rj = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def start(kind, pd):
    """A run as the page or submit_job starts it, with a setup that is not the one of the finished result."""
    s = rj(pd / "setup.json"); s["loads"][0]["vector"] = [0, 0, -400]; console.wj(pd / "setup.json", s)
    if kind == "page": code, r = console.start_solve(pd.name, {"mode": "full"}); assert code == 200, r
    else: ms.launch(pd); ms.to_analysis(pd)


def result(pd):
    """What shows the finished result, as {file: checksum}."""
    fs = [pd / "results.json", pd / "report.md", *(pd / "pics").glob("*"), *(f for f in (pd / "viz").glob("*.json") if f.stem not in ("mesh", "cad"))]
    return {f.relative_to(pd).as_posix(): hashlib.md5(f.read_bytes()).hexdigest() for f in fs if f.is_file()}


def states(pd):
    """The part's state on each surface: the parts list and the part page, job_status, list_parts, the last run the page shows."""
    st, b = console.summary(pd)["state"], console.bundle(pd); page = b["solve"] if (b["solve"] or {}).get("state") == "running" else b["status"]  # the page shows its own run from "solve" while it goes
    row = next(l for l in ms.list_parts().splitlines() if l.startswith(pd.name + " |"))
    return {"page": st, "bundle": page["state"], "phase": console.run_phase(pd), "job_status": ms.status_text(pd).split()[1], "list_parts": row.split(" | ")[2].split(" (")[0]}


@pytest.fixture(scope="module")
def solved():
    d = testkit.copy_part("cantilever-01", ROOT)
    s = rj(d / "setup.json"); s["mesh"]["auto_passes"] = 0; (d / "setup.json").write_text(json.dumps(s), encoding="utf-8")
    r = testkit.run("jobs.py", d); assert (d / "results.json").is_file(), r.stdout[-1500:] + r.stderr[-800:]
    picwait.wait(d); until((d / "pics" / "setup.png").is_file); assert len(result(d)) > 5 and list((d / "pics").glob("*.png")) and not list((d / "pics").glob("*.tmp"))  # they are drawn when asked for
    return d


def test_loaded_pair(solved):
    """The pair that check.py keeps loaded: it becomes the run of the page, one that died does not stop a run, a run refused by the engine is said as such, and no process is left when the app ends."""
    import check
    def pair():
        check.warm(); p = until(lambda: check._IDLE and check._IDLE[0]); kid = until(lambda: psutil.Process(p.pid).children())[0]; assert check.run(PARTS, {}).returncode == 5 and check._IDLE == [p]; return p, kid.pid
    for p in check._IDLE: check.end(p)
    check._IDLE.clear(); pd = part(solved, "pair"); p, kid = pair(); m = [psutil.Process(q).memory_full_info() for q in (p.pid, kid)]; print("own memory of the pair, MB:", [round(getattr(x, "uss", x.rss) / 2**20, 1) for x in m])
    start("page", pd); assert console.SOLVES[pd.name] is p and rj(pd / ".console/solve.json")["run"]["pid"] == p.pid
    until(lambda: rj(pd / ".console/solve.json")["state"] != "running"); r = rj(pd / ".console/solve.json"); assert r["state"] == "done", (r, (pd / ".console/solve.out").read_text(encoding="utf-8")[-1500:])
    t = rj(pd / "fea/timing-full.json"); print("seconds to the engine's start:", t["start_s"]); assert 0 <= t["start_s"] < 5 and not alive(kid)
    p2 = until(lambda: check._IDLE and check._IDLE[0]); assert p2 is not p; oskit.kill_tree(p2.pid); start("page", pd)  # the next pair came by itself, and died
    assert console.SOLVES[pd.name] is not p2; until(lambda: rj(pd / ".console/solve.json")["state"] != "running"); assert rj(pd / ".console/solve.json")["state"] == "done"
    p, kid = until(lambda: check._IDLE and check._IDLE[0]), None; psutil.Process(until(lambda: psutil.Process(p.pid).children())[0].pid).kill(); until(lambda: p.poll() is not None)  # half of it died: all of it goes
    check._IDLE.clear(); p, kid = pair(); p.stdin.close(); until(lambda: p.poll() is not None and not alive(kid)); check._IDLE.clear()  # the app ended
    p, kid = pair(); (pd / "setup.json").write_text("{", encoding="utf-8"); ms.launch(pd); assert ms.JOBS[pd.name] is p and p.wait() == 5 and "ERROR" in (pd / ".mcp/engine.out").read_text(encoding="utf-8")


def test_ai_run_loads_the_drawing(solved, monkeypatch):
    """A run started over MCP carries RATCHET_LOOK, as one from the page does: the process that draws its pictures loads as the check ends."""
    pd = part(solved, "look"); envs = []; real = ms.check.launch; (pd / "setup.json").write_text("{", encoding="utf-8")  # it ends at once
    monkeypatch.setattr(ms.check, "launch", lambda pd, args, env, out: (envs.append(env), real(pd, args, env, out))[1]); ms.launch(pd); ms.JOBS[pd.name].wait()
    assert [e.get("RATCHET_LOOK") for e in envs] == ["1"] and "RATCHET_LOOK" not in os.environ and not ms.live._W["early"]


def test_pictures_owed(solved):
    """A result whose pictures were not finished (the PC went off): whoever asks for one gets it, the report names no other, and a failed drawing is not tried at every look."""
    pd = part(solved, "owed"); names = sorted(p.name for p in (pd / "pics").glob("fine-*.png")); one = names[0]; was = (pd / "pics" / one).read_bytes()
    assert names == sorted(re.findall(r"\]\(pics/([^)]+)\)", (pd / "report.md").read_text(encoding="utf-8")))
    (pd / "pics" / one).unlink(); (pd / "pics" / picwait.WANT).write_text(json.dumps({"by": "gone", "names": names}), encoding="utf-8")
    assert one in [p["name"] for p in console.bundle(pd)["pics"]]
    with picwait.lock(pd) as f:  # somebody draws: a new run waits for it, but not for long and without drawing
        assert oskit.try_lock(f); picwait.wait(pd, limit=0.2); assert picwait.owed(pd) == names
    n = len(picwait._DRAWS); picwait.start(pd); picwait.start(pd); assert len(picwait._DRAWS) == n + 1  # the results were opened: the drawing runs, once, and nobody waited
    picwait.wait(pd, one); assert (pd / "pics" / one).read_bytes() == was; picwait.wait(pd); assert not picwait.owed(pd) and sorted(p.name for p in (pd / "pics").glob("fine-*.png")) == names
    (pd / "pics" / picwait.WANT).write_text(json.dumps({"by": "gone", "names": ["none.png"]}), encoding="utf-8"); (pd / "viz" / "fine.json").write_text("{"); picwait.wait(pd); assert not picwait.owed(pd)


def test_setup_picture_drawn_along(solved, monkeypatch):
    """The process that draws the result pictures draws the report's setup picture too: the same bytes as the report's own drawing, once, never an outdated one, and nothing into the folder of a new check."""
    import threading, jobs, pics, report, setuppic
    pd = part(solved, "setup-pic"); out, su = pd / "pics" / "setup.png", pd / "setup.json"; look = lambda: report.picture(pd, "mm", "setup").read_bytes(); own, drawn = report.subprocess.run, []
    monkeypatch.setattr(report.subprocess, "run", lambda *a, **k: (drawn.append(1), own(*a, **k))[1]); out.unlink(missing_ok=True); cold = look(); assert drawn == [1]; out.unlink()
    (pd / "pics" / picwait.WANT).write_text(json.dumps({"by": "gone", "names": [next((pd / "pics").glob("fine-*.png")).name]}), encoding="utf-8"); picwait.start(pd)
    until(out.is_file); assert look() == cold and drawn == [1] and out.stat().st_mtime_ns == max(f.stat().st_mtime_ns for f in (su, pd / "viz" / "fine.json"))
    real = setuppic.run
    def during(do): monkeypatch.setattr(setuppic, "run", lambda *a, **k: (real(*a, **k), do())[0]); out.unlink(missing_ok=True); pics.setup_too(pd)
    def edit(): s = rj(su); s["loads"][0]["vector"] = [0, 0, -400]; su.write_text(json.dumps(s), encoding="utf-8")
    was = su.read_bytes(); during(edit); assert not out.exists(); new = look(); assert new != cold and len(drawn) == 2  # the setup was edited meanwhile
    during(lambda: None); assert out.read_bytes() == new; time.sleep(0.05); su.write_bytes(was); assert look() == cold and len(drawn) == 3  # and after it
    got = []; t = threading.Thread(target=lambda: got.append(look())); during(lambda: (t.start(), time.sleep(0.5))); t.join(20); assert got == [cold] and len(drawn) == 3  # the report was opened meanwhile
    out.unlink(); p = subprocess.Popen([sys.executable, "-c", "import sys, time, oskit, picwait; f = picwait.lock(sys.argv[1], picwait.SETUP); oskit.lock(f); print(1, flush=True); time.sleep(60)", str(pd)], cwd=HERE, stdout=subprocess.PIPE)
    p.stdout.readline(); t = threading.Thread(target=lambda: got.append(look())); t.start(); time.sleep(0.5); assert len(got) == 1 and len(drawn) == 3
    p.kill(); p.wait(); t.join(60); assert got == [cold, cold] and len(drawn) == 4  # the drawing process died
    during(lambda: jobs.set_aside(pd)); assert not (pd / "pics").exists(); pics.setup_too(pd); assert not (pd / "pics").exists()  # a new check began
    assert jobs.keep_prev(pd) and list((pd / "pics").glob("fine-*.png"))


def part(solved, name, gate="report"):
    pd = PARTS / name; shutil.copytree(solved, pd)
    (pd / "status.json").write_text(json.dumps({"gate": gate, "state": "done", "updated": console.now()}), encoding="utf-8")
    return pd


def alive(pid):  # a killed process whose new parent does not collect it (process 1 of a container) stays in the list as a zombie: it is gone
    try: return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess: return False


def until(what, s=120):
    t = time.time()
    while time.time() - t < s:
        if r := what(): return r
        time.sleep(0.1)
    raise AssertionError("waited too long")


def solving(kind, pd):  # the run is past the queue and at its mesh: its own files are being written
    out = pd / (".console/solve.out" if kind == "page" else ".mcp/engine.out")
    return out.is_file() and "[mesh]" in out.read_text(encoding="utf-8", errors="replace")


def procs(kind, pd):
    """The processes of a run: the job's, which was loaded before and does not name the part (check.py), and all it started."""
    pid = rj(pd / ".console/solve.json")["run"]["pid"] if kind == "page" else rj(pd / ".mcp/job.json")["pid"]
    try: return [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]
    except psutil.NoSuchProcess: return []


def whole(pd, before, setup, kind, state):
    assert states(pd) == {"page": state, "bundle": state, "phase": None, "job_status": state, "list_parts": state}
    assert result(pd) == before
    if rj(pd / "status.json")["gate"] == "analysis": assert rj(pd / "status.json")["state"] == state  # the submit moved the part to its Analysis step: that step is over too
    ms.not_busy(pd)  # the AI is let onto the part again
    assert (rj(pd / "setup.json") == setup) == (kind == "mcp")  # the user's own setup edits stay, the AI's run leaves the setup of the result
    text = ms.job_results(pd.name)[0]; assert "PREVIOUS finished result" in text or "previous finished result" in text, text[:300]


@pytest.mark.parametrize("kind", ["page", "mcp"])
@pytest.mark.parametrize("by", ["stop", "cancel"])
@pytest.mark.parametrize("when", ["queued", "solving"])
def test_stopped_run_leaves_the_last_result(solved, kind, by, when):
    pd = part(solved, f"{kind}-{by}-{when}", "setup" if when == "queued" else "report"); before, setup = result(pd), rj(pd / "setup.json")
    lk = oskit.open_lock(os.environ["ENGINE_LOCK"]); oskit.lock(lk) if when == "queued" else None
    try:
        start(kind, pd); until((lambda: ms.state(pd)[0] == "queued") if when == "queued" else (lambda: solving(kind, pd)))
        pids = [p.pid for p in procs(kind, pd)]; assert pids
        if by == "stop": code, r = console.stop_solve(pd.name, {}); assert code == 200, r
        else: assert "Cancelled" in ms.cancel_job(pd.name)
        until(lambda: not any(map(alive, pids)), 20)  # the run is really gone
    finally: lk.close()
    time.sleep(1); whole(pd, before, setup, kind, "stopped")


@pytest.mark.parametrize("kind", ["page", "mcp"])
def test_crash_leaves_the_last_result(solved, kind):
    pd = part(solved, f"{kind}-crash"); before, setup = result(pd), rj(pd / "setup.json")
    app = subprocess.Popen([sys.executable, __file__, kind, str(pd)], cwd=HERE)
    until(lambda: solving(kind, pd)); mid = states(pd); assert set(mid.values()) == {"running"}, mid  # another process says the same while it runs
    for p in [psutil.Process(app.pid), *procs(kind, pd)]: oskit.kill_tree(p.pid)
    app.wait(20); whole(pd, before, setup, kind, "failed")
    start(kind, pd); ms.cancel_job(pd.name); whole(pd, before, rj(pd / ".mcp" / "solved-setup.json"), kind, "stopped")


def test_run_that_outlives_the_app_ends_as_its_own_result(solved):
    pd = part(solved, "page-outlives"); before = result(pd)
    app = subprocess.Popen([sys.executable, __file__, "page", str(pd)], cwd=HERE)
    until(lambda: solving("page", pd)); psutil.Process(app.pid).kill(); app.wait()  # only the app: the run is in its own process group
    assert set(states(pd).values()) == {"running"}
    until(lambda: (pd / ".mcp" / "rc").is_file()); until(lambda: ms.state(pd)[0] not in ms.BUSY)
    assert set(states(pd).values()) == {"done", None} and (pd / "results.json").is_file() and result(pd) != before and not (pd / ".mcp" / "prev").exists()


if __name__ == "__main__":  # the app that starts a run and is then killed
    if len(sys.argv) == 1: sys.exit(pytest.main([__file__, "-q"]))
    start(sys.argv[1], Path(sys.argv[2])); time.sleep(600)
