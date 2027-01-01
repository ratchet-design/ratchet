"""jobs.py tests, run natively: pixi run python -m pytest -q tests/test_jobs.py
A real cantilever run (needs ccx), a refused setup, stub-script chains, kept results, queue lines (oskit lock), killed engines and the rc file."""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
import pytest
import oskit, testkit

HERE = testkit.APP
tmp = Path(tempfile.mkdtemp(prefix="jobs-test-")); parts = tmp / "parts"; parts.mkdir()
ENV = {**os.environ, "PARTS_DIR": str(parts), "DATA_HOME": str(tmp), "ENGINE_LOCK": str(tmp / "engine.lock")}
ENV.pop("ENGINE_LOCK_HELD", None)


def make(name, edit=None):
    pd = testkit.copy_part("cantilever-01", parts); final = parts / name; pd.rename(final)
    if edit:
        s = json.loads((final / "setup.json").read_text()); edit(s); (final / "setup.json").write_text(json.dumps(s))
    return final


def jobs(pd, code=None):
    cmd = [sys.executable, str(HERE / "jobs.py"), str(pd)] if not code else [sys.executable, "-c", code, str(pd)]
    return subprocess.run(cmd, env=ENV, cwd=HERE, capture_output=True, text=True, timeout=900)


STUBS = tmp / "stubs"; STUBS.mkdir()
STUB_SRC = "import sys, os, pathlib\nrc = int(os.environ.get('RC_' + pathlib.Path(__file__).stem, '0')); print('stub', pathlib.Path(__file__).stem, rc); sys.exit(rc)\n"
for n in ("s1", "s2", "s3"): (STUBS / f"{n}.py").write_text(STUB_SRC)
CHAIN = ("import sys, pathlib, jobs; sys.path.insert(0, 'console'); import server; jobs.CHAINS['topology'] = ('s1', 's2', 's3'); jobs.HERE = pathlib.Path(sys.argv[2]); "
         "jobs.main([sys.argv[1], 'topology'])")  # HERE moves after the console import: only the stage scripts move


def cjobs(pd, chain=CHAIN, **e): return subprocess.run([sys.executable, "-c", chain, str(pd), str(STUBS)], env={**ENV, **e}, cwd=HERE, capture_output=True, text=True, timeout=120)


def stage(pd): return (pd / ".mcp" / "stage").read_text()
def rc_file(pd): return (pd / ".mcp" / "rc").read_text()


@pytest.fixture(scope="module")
def solved():
    pd = make("local-01"); r = jobs(pd)
    return pd, r


def test_real_run_passes_and_writes_rc(solved):
    pd, r = solved
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-600:]
    assert (pd / "results.json").is_file() and (pd / "viz" / "fine.json").is_file()
    assert rc_file(pd) == "0"
    assert (pd / ".mcp" / "solved-setup.json").is_file()


def test_bad_setup_exits_5(solved):
    bad = make("bad-01", lambda s: s["material"].update(E_MPa=0)); r = jobs(bad)
    assert r.returncode == 5, r.stdout[-400:] + r.stderr[-400:]
    assert rc_file(bad) == "5"


def test_no_stale_pictures_after_run():
    sp = make("stale-01"); (sp / "pics").mkdir(exist_ok=True); (sp / "pics" / "stale-fea.png").write_bytes(b"old")
    r = jobs(sp)
    assert r.returncode == 0 and not (sp / "pics" / "stale-fea.png").exists(), r.stdout[-300:] + r.stderr[-300:]
    assert not (sp / ".mcp" / "prev").exists()


def test_chain_whitelist():
    import jobs as J
    assert J.CHAINS == {"topology": ("topo", "recon", "engine", "dfm", "export"), "frame": ("frame",), "size": ("size",)}


@pytest.mark.parametrize("rcs,want_rc,want_stage,absent", [
    ({}, 0, "done", None),
    ({"RC_s2": "2"}, 2, "s2", "stage s3"),  # a stage tool failure stops the chain
    ({"RC_s2": "6"}, 5, "s2", "stage s3"),  # recon's refused layout counts as 5
    ({"RC_s3": "1"}, 1, "s3", None),  # a failed check
    ({"RC_s1": "9"}, 2, "s1", "stage s2"),  # an unexpected code counts as 2
])
def test_chain_exit_codes(rcs, want_rc, want_stage, absent):
    pd = make("chain-" + "-".join(f"{k}{v}" for k, v in rcs.items()) if rcs else "chain-ok"); r = cjobs(pd, **rcs)
    assert r.returncode == want_rc and stage(pd) == want_stage and rc_file(pd) == str(want_rc), f"{r.returncode} {r.stdout[-300:]}{r.stderr[-300:]}"
    if absent: assert absent not in r.stdout
    if want_rc == 0: assert "stub s3 0" in r.stdout


def test_engine_stage_exit_1_lets_post_solve_run():
    import jobs as J
    ran = []
    codes = {"topo": 0, "recon": 0, "engine": 1, "dfm": 0, "export": 0}
    orig = J.run_stage
    J.run_stage = lambda cmd, **k: (ran.append(Path(cmd[1]).stem), codes[Path(cmd[1]).stem])[1]
    try: rc, st = J.run_chain(tmp, "topology")
    finally: J.run_stage = orig
    assert (rc, st) == (1, "engine") and ran == ["topo", "recon", "engine", "dfm", "export"]


def test_post_solve_tool_failure_becomes_exit_1():
    import jobs as J
    orig = J.run_stage
    J.run_stage = lambda cmd, **k: 2 if Path(cmd[1]).stem == "dfm" else 0
    try: rc, st = J.run_chain(tmp, "topology")
    finally: J.run_stage = orig
    assert (rc, st) == (1, "dfm")


def test_refused_run_keeps_previous_result(solved):
    pd0, _ = solved; RL = json.loads((pd0 / "results.json").read_text())
    kp = make("keep-01", lambda s: s["material"].update(E_MPa=0)); (kp / "results.json").write_text(json.dumps(RL))
    (kp / "pics").mkdir(exist_ok=True); (kp / "pics" / "fine-mises.png").write_bytes(b"prev")
    r = jobs(kp)
    assert r.returncode == 5, r.stdout[-400:]
    assert json.loads((kp / "results.json").read_text()) == RL and (kp / ".mcp" / "kept-prev").exists()
    assert (kp / "pics" / "fine-mises.png").read_bytes() == b"prev" and "previous finished result is kept" in r.stdout


def test_chain_sets_pictures_aside_and_puts_them_back():
    pk = make("chain-pics"); (pk / "results.json").write_text("{}")
    (pk / "pics").mkdir(exist_ok=True); (pk / "pics" / "fine-sf.png").write_bytes(b"prev")
    (STUBS / "peek.py").write_text("import sys, pathlib; p = pathlib.Path(sys.argv[1]); print('peek', (p / '.mcp' / 'prev' / 'pics' / 'fine-sf.png').is_file(), (p / 'pics').exists())\n")
    r = cjobs(pk, chain=CHAIN.replace("('s1', 's2', 's3')", "('peek', 's2')"), RC_s2="2")
    assert "peek True False" in r.stdout and (pk / "pics" / "fine-sf.png").read_bytes() == b"prev", r.stdout[-400:] + r.stderr[-300:]


@pytest.mark.parametrize("change", ["S['material']['E_MPa'] = 1000", "S['frame']['loads'][0]['force'] = [0, 0, -7]", ""])
def test_setup_changed_while_the_run_goes(change):
    import rawout
    pd = testkit.copy_part("frame-cantilever", parts); pd = pd.rename(parts / f"late-{len(change)}"); S = json.loads((pd / "setup.json").read_text(encoding="utf-8"))
    (STUBS / "late.py").write_text("""import json, pathlib, sys
sys.path.insert(0, %r)
import events, frame
f, solve = pathlib.Path(sys.argv[1]) / 'setup.json', frame.analyse
def late(M):  # a save of the page, after frame.py read the setup and before it writes the result
    S = json.loads(f.read_text(encoding='utf-8')); %s
    with events.writes(f.parent, 'user'): f.write_text(json.dumps(S), encoding='utf-8')
    return solve(M)
frame.analyse = late; sys.exit(frame.main())
""" % (str(HERE), change or "pass"), encoding="utf-8")
    r = cjobs(pd, chain=CHAIN.replace("CHAINS['topology'] = ('s1', 's2', 's3')", "CHAINS['frame'] = ('late',)").replace("'topology'])", "'frame'])"))
    assert r.returncode in (0, 1) and (json.loads((pd / "setup.json").read_text(encoding="utf-8")) == S) == (not change), r.stdout[-600:] + r.stderr[-600:]
    assert rawout.solved_setup(pd) == S  # not the one on disk now
    kept = [json.loads(f.read_text(encoding="utf-8")) for f in (pd / ".mcp").rglob("*.json") if f.parent.name == "checked"]
    assert all(k["setup"] == S for k in kept) and bool(kept) == (not change)
    says = subprocess.run([sys.executable, "-c", "import sys, json, pathlib; sys.path.insert(0, 'console'); import server as s, studio; pd = pathlib.Path(sys.argv[1]); "
                           "print(json.dumps([s.events.current(s, pd), studio.checked(s, pd) is not None, s.summary(pd)['stale']]))", str(pd)], env=ENV, cwd=HERE, capture_output=True, text=True, timeout=60)
    assert json.loads(says.stdout.splitlines()[-1]) == [not change, not change, bool(change)], says.stdout + says.stderr[-600:]


def test_queue_lines_while_lock_is_held():
    f = oskit.open_lock(ENV["ENGINE_LOCK"]); assert oskit.try_lock(f)
    qd = make("chain-queue"); qo = tmp / "queue.out"
    with open(qo, "w") as fo: qp = subprocess.Popen([sys.executable, "-c", CHAIN, str(qd), str(STUBS)], env=ENV, cwd=HERE, stdout=fo, stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            if "[queue] " in qo.read_text(): break
            time.sleep(0.5)
        early = qo.read_text()
    finally: f.close()  # releases the lock
    qp.wait(timeout=90); late = qo.read_text()
    assert "[queue] waiting" in early and "stage s1" not in early
    assert late.find("[queue] our turn") != -1 and late.find("[queue] our turn") < late.find("stage s1") and qp.returncode == 0, early + "|" + late[-300:]


def test_frame_mode_skips_the_queue():
    f = oskit.open_lock(ENV["ENGINE_LOCK"]); assert oskit.try_lock(f)
    try:
        pd = make("frame-q"); r = subprocess.run([sys.executable, "-c", CHAIN.replace("'topology'", "'frame'"), str(pd), str(STUBS)],
                                                env={**ENV, "RC_s1": "0"}, cwd=HERE, capture_output=True, text=True, timeout=60)
    finally: f.close()
    assert r.returncode == 0 and "[queue]" not in r.stdout, f"{r.returncode} {r.stdout[-300:]}{r.stderr[-300:]}"


@pytest.mark.parametrize("code_", [-9, 137, 3])
def test_killed_engine_is_exit_2(code_):
    kd = make(f"killed-{abs(code_)}")
    r = jobs(kd, code=f"import sys, subprocess, jobs; subprocess.call = lambda *a, **k: {code_}; jobs.main(sys.argv[1:])")
    assert r.returncode == 2 and "unexpected exit code" in r.stdout and rc_file(kd) == "2", f"{r.returncode} {r.stdout[-300:]}{r.stderr[-300:]}"
    from console import server  # the page and the chat name the crash, not the engine's last line before it
    why = server.fail_cause("[metric] top_uz=0.01\n" + r.stdout); assert "ended unexpectedly" in why and "exit code" not in why, why


def test_queue_sets_engine_lock_held_for_children():
    import jobs as J
    old = os.environ.pop("ENGINE_LOCK_HELD", None); os.environ["ENGINE_LOCK"] = str(tmp / "held.lock")
    try:
        f = J.wait_turn(); assert os.environ.get("ENGINE_LOCK_HELD") == "1"; f.close()
    finally:
        os.environ.pop("ENGINE_LOCK_HELD", None); os.environ.pop("ENGINE_LOCK", None)
        if old: os.environ["ENGINE_LOCK_HELD"] = old
