"""solvers.py: when the GPU program of an external solver runs instead of its CPU program, what happens when it fails, and what results.json says of it
(CONTRACT.md, "GPU"). No GPU is needed: the programs here are this file itself (mock below); the engine runs let tests/test_solvers.py solve with CalculiX.
Usage: python -m pytest -q tests/test_gpu_dispatch.py"""
import json, os, struct, subprocess, sys, threading, time
from pathlib import Path
HERE = os.path.abspath(__file__)
SAID = {"backend": "ocl", "mem": {"device": {"name": "mock", "peak_mb": 812.34}}}


def mock(mode):  # `python test_gpu_dispatch.py mock <mode> [--backend ocl] --job job.json`, in fea/<tag>
    if mode == "crash": print("clBuildProgram failed", file=sys.stderr); return 1
    if mode == "oom": print("@reason out of device memory"); return 5
    if mode == "hang": time.sleep(120)
    job = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
    if "factors" in job: return series(job, mode)
    if mode in ("solve", "solve-cpu"):  # a real result
        code = subprocess.run([sys.executable, str(Path(HERE).with_name("test_solvers.py")), "as-solver", "solve", "--job", "job.json"]).returncode
        if code: return code
    print(json.dumps({"backend": "cpu"} if mode == "solve-cpu" else {"backend": "ocl", "mem": {"total_mb": 5}} if mode == "no-gpu" else SAID, indent=1))
    return 0


def series(job, mode):  # its strain energy is 1 for each element from the GPU program and 2 from the CPU program
    n = int(Path("elements").read_text()); print("@ready", flush=True)
    for i, _ in enumerate(sys.stdin):
        if mode == "series-half" and i == 1: return 6
        rec = lambda name, rows, nc: struct.pack("<IIIIIIdQ", len(name), 1, 0, nc, 2, 8, 0.0, rows) + name
        Path(job["result"]).write_bytes(struct.pack("<8sIIQ", b"SOLVRES1", 1, 0, 0) + rec(b"element_energy", n, 1) + struct.pack(f"<{n}d", *[2.0 if mode == "series-cpu" else 1.0] * n) + rec(b"end", 0, 0)); print("@done", flush=True)
    return 0


def stay(mode):
    for line in sys.stdin.buffer:
        j = json.loads(line); [sys.stdin.buffer.read(n) for n in j["sizes"]]; os.chdir(j["dir"]); print(json.dumps(SAID)); print(f"@done {7 if mode == 'crash' else 0}", flush=True)
    return 0


if __name__ == "__main__" and sys.argv[1:2] == ["mock"]:
    sys.exit((stay if sys.argv[-1] == "--serve" else mock)(sys.argv[2]))

import numpy as np
import pytest
import testkit
import contract, settings, solvers

BIG, SMALL = 1_000_000, 5_000  # mesh nodes: 3,000,000 and 15,000 unknowns
WORDS = ["static", "steps", "rigid_body", "equation", "materials", "centrif", "contact_pair", "nlgeom", "plastic", "frequency", "buckle", "heat_transfer_steady", "dynamic", "expansion", "element_s6",
         "perturbation", "buckle_preload", "hyperelastic", "spring", "element_springa", "tie", "heat_transfer", "conductivity", "specific_heat", "film", "dflux", "boundary_value", "initial_conditions", "gap_conductance", "uncoupled_temperature-displacement", "temperature"]
STATIC, PRELOAD = "*STATIC", "*STATIC\n*END STEP\n*STEP, PERTURBATION\n"
FROM_20 = "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL, 20\n"
KINDS = [("frequency", 600_000, 3, "*FREQUENCY\n3", ""), ("frequency", 600_000, 3, PRELOAD + "*FREQUENCY\n3", ""),  # kind, unknowns, unknowns per node, deck
         ("buckle", 1_000_000, 3, "*BUCKLE\n3", ""), ("buckle", 1_000_000, 3, PRELOAD + "*BUCKLE\n3", ""),
         ("heat", 2_500_000, 1, "*HEAT TRANSFER, STEADY STATE\n*BOUNDARY\nALL, 11, 11, 100\n*FILM\nS, F1, 20, 1", ""), ("heat", 2_500_000, 1, "*CONDUCTIVITY\n1\n*SPECIFIC HEAT\n1\n" + FROM_20 + "*HEAT TRANSFER\n1, 10\n*DFLUX\nS, S1, 1", ""),
         ("nlgeom", 900_000, 3, STATIC, ", NLGEOM"), ("nlgeom", 900_000, 3, "*HYPERELASTIC, NEO HOOKE\n1, 0.1\n*STATIC", ", NLGEOM"), ("nlgeom", 900_000, 3, "*SPRING, ELSET=S\n\n1\n*ELEMENT, TYPE=SPRINGA\n1, 1, 2\n*STATIC", ", NLGEOM")]
NEVER = ["*PLASTIC\n1, 0\n", "*CONTACT PAIR\n", "*EXPANSION\n1\n", "*ELEMENT, TYPE=S6\n", "*DYNAMIC\n"]
SWITCHES = {"nlgeom": {"MOCK_NL": "1", "MOCK_NL_MIN": "{min_dof}"}, "force": {"MOCK_MODES": "1", "MOCK_HEAT": "1"}, "min_dof": {"MOCK_BUCKLE_MIN": "{min_dof}", "MOCK_HEAT_MIN": "{min_dof}"}}  # gpu_env of the manifest
DECK = "*MATERIAL, NAME=A\n*ELASTIC\n1, 0\n*STEP{step}\n{card}\n*END STEP\n"


@pytest.fixture
def install(tmp_path, monkeypatch):  # install(gpu mode, cpu mode, **manifest) installs a solver; install.pick(card) is what choose() returns for a deck
    monkeypatch.delenv("RATCHET_GPU_MIN_DOF", raising=False); monkeypatch.setenv("RATCHET_GPU", "auto")
    monkeypatch.setenv("RATCHET_HOME", str(tmp_path)); monkeypatch.setitem(solvers._REST, "until", 0.0)
    f = tmp_path / "external.json"; monkeypatch.setenv("RATCHET_EXTERNAL_SOLVER", str(f))
    def put(gpu="ok", cpu="ok", /, **over):
        man = {"format": 1, "name": "Mock", "version": "1", "program": sys.executable, "args": [HERE, "mock", cpu], "can": WORDS, "fields": ["displacement", "stress", "reactions", "element_energy"], **({"gpu_cmd": [sys.executable, HERE, "mock", gpu]} if gpu else {})}
        f.write_text(json.dumps({**man, **over}), encoding="utf-8"); return str(f)
    def pick(card="*STATIC", nodes=BIG, step=""):
        (tmp_path / "job.inp").write_text(DECK.format(card=card, step=step)); return solvers.choose(str(tmp_path / "job.inp"), nodes, ["displacement"])
    put.pick, put.dir = pick, tmp_path; yield put
    solvers.stop()


def gpu(s): return isinstance(s, solvers.Gpu)


def test_size_decides(install, monkeypatch):
    install(); assert not gpu(install.pick(nodes=SMALL)) and gpu(install.pick(nodes=BIG))
    assert not gpu(install.pick(nodes=833_333)) and gpu(install.pick(nodes=833_334))  # 2,499,999 and 2,500,002 unknowns
    monkeypatch.setenv("RATCHET_GPU_MIN_DOF", "15000"); assert gpu(install.pick(nodes=5000)) and not gpu(install.pick(nodes=4999))
    monkeypatch.setenv("RATCHET_GPU_MIN_DOF", "many"); assert not gpu(install.pick(nodes=SMALL)) and gpu(install.pick())


@pytest.mark.parametrize("card, step", [(n + c, s) for n in NEVER for c, s in dict.fromkeys([(STATIC, "")] + [(k[3], k[4]) for k in KINDS])]
                         + [(PRELOAD + "*FREQUENCY\n3", ", NLGEOM"), (PRELOAD + "*BUCKLE\n3", ", NLGEOM"), ("*UNCOUPLED TEMPERATURE-DISPLACEMENT", ""), ("*GAP CONDUCTANCE\n1\n*HEAT TRANSFER", ""), ("*TEMPERATURE\nALL, 9\n*STATIC", ", NLGEOM")])
@pytest.mark.parametrize("mode", ["auto", "force"])
def test_never_on_the_gpu(install, monkeypatch, card, step, mode):
    monkeypatch.setenv("RATCHET_GPU", mode); install(); s = install.pick(card, 10**6, step); assert s.ran == "external" and not gpu(s)


@pytest.mark.parametrize("kind, dof, per_node, card, step", KINDS)
def test_each_analysis_has_its_size(install, monkeypatch, kind, dof, per_node, card, step):
    install(); n = -(-dof // per_node); s = install.pick(card, n, step); assert gpu(s) and solvers.gpu_kind(s.words) == kind and not gpu(install.pick(card, n - 1, step))
    monkeypatch.setenv("RATCHET_GPU_MIN_DOF", "15000"); n = 15_000 // per_node; assert gpu(install.pick(card, n, step)) and not gpu(install.pick(card, n - 1, step))
    monkeypatch.setenv("RATCHET_GPU", "force"); assert gpu(install.pick(card, 10, step))
    monkeypatch.setenv("RATCHET_GPU", "off"); assert not gpu(install.pick(card, 10**6, step))


def test_the_program_knows_the_sizes(install, monkeypatch):  # it has limits of its own, and solves large deflection on the GPU only when it is told to
    told = lambda s: {k: v for k, v in s.env(4).items() if k.startswith("MOCK_")}; on = {"gpu_env": SWITCHES}
    install(); assert told(install.pick(step=", NLGEOM")) == {}  # a manifest without them
    install(**on); s = install.pick(); assert told(s) == told(s.cpu) == {}
    big = lambda: install.pick(step=", NLGEOM"); assert told(big()) == {"MOCK_NL": "1", "MOCK_NL_MIN": "900000"} and told(big().cpu) == {}
    monkeypatch.setenv("RATCHET_GPU_MIN_DOF", "9000"); assert told(big()) == {"MOCK_NL": "1", "MOCK_NL_MIN": "9000", "MOCK_BUCKLE_MIN": "9000", "MOCK_HEAT_MIN": "9000"}
    monkeypatch.setenv("RATCHET_GPU", "force"); assert told(big()) == {"MOCK_NL": "1", "MOCK_NL_MIN": "0", "MOCK_MODES": "1", "MOCK_HEAT": "1"}
    monkeypatch.setenv("MOCK_NL", "0"); assert told(big())["MOCK_NL"] == "0"  # the user's own word stays
    monkeypatch.delenv("MOCK_NL"); install(serve=True, **on); assert told(install.pick())["MOCK_NL"] == "1"  # one that stays gets decks of every kind


def test_force_and_off(install, monkeypatch):
    install(); spin = "*STATIC\n*DLOAD\nPART, CENTRIF, 1.0"; assert not gpu(install.pick(spin))  # its CPU code solves this one, also in the GPU program
    monkeypatch.setenv("RATCHET_GPU", "force"); assert gpu(install.pick(spin)) and gpu(install.pick(nodes=10))
    for off in ("off", "OFF", "yes"): monkeypatch.setenv("RATCHET_GPU", off); assert not gpu(install.pick())


def test_which_program(install, monkeypatch):
    install(None); s = install.pick(); assert not gpu(s) and solvers.info(s) == {"ran": "external", "name": "Mock", "version": "1", "why": s.why}  # as before there was a GPU program
    exe = ".exe" if os.name == "nt" else ""; [((f := install.dir / f"{n}{exe}").write_bytes(b""), f.chmod(0o755)) for n in ("mocksolve", "mocksolve_ocl", "other")]; ocl = str(install.dir / f"mocksolve_ocl{exe}")
    own = {"program": f"mocksolve{exe}", "args": ["-q"]}; install(None, **own); s = install.pick(); assert gpu(s) and s.program == ocl and s.args == ["-q"]  # beside the program
    install(None, **own, gpu_cmd=False); assert not gpu(install.pick())
    for key in ("gpu", "gpu_cmd"): install(None, **own, **{key: f"other{exe}"}); s = install.pick(); assert gpu(s) and s.program == str(install.dir / f"other{exe}") and s.args == []
    for bad in ("gone.exe", 5, [], ["x", 1]): install(None, **own, gpu_cmd=bad); s = install.pick(); assert not gpu(s) and solvers.info(s)["gpu_note"]


def test_commands(install):
    install(); s = install.pick(); job = {"want": []}
    assert s.prepare(str(install.dir), job)[-4:] == ["--backend", "ocl", "--job", "job.json"] and "--backend" not in s.cpu.prepare(str(install.dir), job)
    own = s.args
    for a in (["--backend", "ocl"], ["--backend=ocl"]): s.args = [*own, *a]; assert sum(x.startswith("--backend") for x in s.prepare(str(install.dir), job)) == 1


def test_bare_name_on_path(install, monkeypatch):
    name = "gpusolve.exe" if os.name == "nt" else "gpusolve"; far = install.dir / "bin"; far.mkdir(); (far / name).write_bytes(b""); (far / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(far)); install(None, gpu_cmd=[name, "-q"]); s = install.pick(); assert gpu(s) and os.path.samefile(s.program, far / name) and s.args == ["-q"]
    install(None, gpu_cmd="./" + name); assert not gpu(install.pick())  # a path is not looked up
    (install.dir / name).write_bytes(b""); (install.dir / name).chmod(0o755); install(None, gpu_cmd=name); assert install.pick().program == str(install.dir / name)  # beside the manifest comes first


def test_not_executable(install, monkeypatch):  # as on Linux and macOS, where a file needs the right to be run
    (install.dir / "gpusolve").write_bytes(b""); (install.dir / "gpusolve").chmod(0o755); install(None, gpu_cmd="gpusolve"); s = solvers.external()[0]; assert gpu(solvers.gpu_of(s)[0])
    class Posix:
        name, access = "posix", staticmethod(lambda p, how: False)
        def __getattr__(self, k): return getattr(os, k)
    monkeypatch.setattr(solvers, "os", Posix()); g, why = solvers.gpu_of(s); assert g is None and "not executable" in why


def serve(s, d):
    (d / "said").write_text(""); j = s.serve(s.prepare(str(d), {"want": []}), str(d), str(d / "said")); return j, j.wait(60)


def test_warm(install):
    install(serve=True); (install.dir / "job.inp").write_text(""); small = install.pick(nodes=SMALL); assert not gpu(small); j, code = serve(small, install.dir); assert code == 0
    assert not gpu(install.pick(nodes=SMALL))  # only the CPU program is alive
    g = install.pick(); assert gpu(g); k, code = serve(g, install.dir); assert code == 0 and k.pid != j.pid and solvers._R["p"].poll() is None
    assert solvers._G["cmd"][-1] == "--serve" and "--backend" not in solvers._G["cmd"]
    again = install.pick(nodes=SMALL); assert gpu(again) and serve(again, install.dir)[0].pid == k.pid  # it is alive and free
    k.returncode = None; solvers._G["job"] = k; assert not gpu(install.pick(nodes=SMALL))  # busy
    solvers.stop(); assert solvers._G["p"] is None and solvers._R["p"] is None and not gpu(install.pick(nodes=SMALL))


def test_warm_failure(install):
    install("crash", serve=True); g = install.pick(); assert serve(g, install.dir)[1] == 7 and not g.warm()


@pytest.mark.parametrize("said, backend, mb", [(SAID, "ocl", 812.3), ({"backend": "ocl", "device_mb": 5}, "ocl", 5.0), ({"backend": "ocl", "mem": {"total_mb": 5}}, "cpu", None), ({"backend": "ocl", "device_mb": "x"}, "ocl", None), ({"backend": "ocl", "device_mb": 0}, "ocl", None), (None, "ocl", None)])
def test_telemetry(install, said, backend, mb):
    install(); s = install.pick(); s.done("@progress 100\n{broken\n" + (json.dumps(said, indent=2) if said else "") + "\n@done 0\n"); i = solvers.info(s)
    assert i["backend"] == backend and i.get("device_mb") == mb and ("device_mb" in i) == (mb is not None) and ("gpu_note" in i) == (backend == "cpu")


def test_after_a_failure_it_rests(install):
    install(); s, note = install.pick().fell("Mock crashed"); assert not gpu(s) and "Mock crashed" in note and solvers.info(s)["gpu_note"] == note
    s = install.pick(); assert not gpu(s) and s.gpu_note == note and install.pick(nodes=SMALL).gpu_note is None
    solvers._REST["until"] = 0.0; assert gpu(install.pick())


@pytest.mark.parametrize("mode, first, calls", [("ok", 1, "gpu"), ("crash", 2, "cpu"), ("series-half", 1, "cpu"), ("hang", 2, "cpu")])
def test_series_changes_solver(install, monkeypatch, mode, first, calls):
    monkeypatch.setattr(solvers.Gpu, "limit", lambda s, nodes, left: 3 if mode == "hang" else 60)
    install(mode, "series-cpu"); (install.dir / "elements").write_text("4"); s = install.pick(); assert gpu(s)
    run = solvers.Series(s, str(install.dir), BIG, 4, 1, 1, time.time())
    try: a, b = run.solve(np.ones(4)), run.solve(np.ones(4))
    finally: run.close()
    assert a.tolist() == [[first] * 4] and b.tolist() == [[1 if calls == "gpu" else 2] * 4] and gpu(run.solver) == (calls == "gpu")
    assert (install.dir / "external-gpu.log").exists() == (calls == "cpu")
    if mode == "hang": assert "did not finish on the GPU in 3 s" in run.solver.gpu_note


def test_late_timer(install, monkeypatch):  # the time limit fires when the answer is there already, and just before it is read
    timers, killed, kill = [], [], solvers.oskit.kill_tree
    class Timer(threading.Timer):
        def __init__(self, s, f, args=()): super().__init__(s, f, args); timers.append((f, args))
    monkeypatch.setattr(solvers.threading, "Timer", Timer); monkeypatch.setattr(solvers.oskit, "kill_tree", lambda pid: (killed.append(pid), kill(pid)))
    install("ok", "series-cpu"); (install.dir / "elements").write_text("4"); s = install.pick(); run = solvers.Series(s, str(install.dir), BIG, 4, 1, 1, time.time())
    late = lambda: [f(*a) for f, a in timers if f.__name__ == "_slow"]
    try:
        run.solve(np.ones(4)); assert len(late()) == 2 and not s.slow and not killed and run.proc.poll() is None
        assert run.solve(np.ones(4)).tolist() == [[1] * 4] and gpu(run.solver)  # it is alive and goes on
        real = run.proc.stdout
        class Out:  # the timer runs between the answer and its reading
            def __iter__(self):
                for l in real:
                    if l.strip() == "@done" and not killed: late()
                    yield l
            def close(self): real.close()
        run.proc.stdout = Out(); pid = run.proc.pid; assert run.solve(np.ones(4)).tolist() == [[2] * 4]
        assert killed == [pid] and s.slow and not gpu(run.solver) and "did not finish on the GPU" in run.solver.gpu_note
    finally: run.close()
    s.slow = 0; late(); assert not s.slow and killed == [pid]  # after close()


def test_series_without_any_solver_left(install):
    install("crash", "crash"); s = install.pick()
    with pytest.raises(solvers.Failed): solvers.Series(s, str(install.dir), BIG, 4, 1, 1, time.time())


def test_only_when_the_user_switched_it_on(install, monkeypatch):
    monkeypatch.delenv("RATCHET_GPU"); install(); assert not gpu(install.pick())
    settings.save({"gpu": True}); assert gpu(install.pick()) and not gpu(install.pick(nodes=SMALL))
    monkeypatch.setenv("RATCHET_GPU", "off"); assert not gpu(install.pick())


@pytest.mark.parametrize("named", [{"backend": "ocl", "device_mb": 0}, {}])  # the report of a vibration or heat run does not name it
def test_it_took_the_processor_itself(install, named):  # the model is too small for the card: no failure, so the GPU program is asked again
    install(); s = install.pick(); s.done(json.dumps({**named, "mem": {"device": {"name": "", "used": False, "peak_mb": 0}}}))
    assert solvers.info(s)["backend"] == "cpu" and not {"device_mb", "gpu_note"} & set(solvers.info(s)) and gpu(install.pick())


def test_env_keys(): assert {"RATCHET_GPU", "RATCHET_GPU_MIN_DOF"} <= set(contract.ENV_KEYS)


@pytest.mark.parametrize("mode, backend, why", [("solve", "ocl", None), ("oom", "cpu", "Mock failed (exit code 5): out of device memory"), ("ok", "cpu", "there is no result file")])
def test_engine(install, mode, backend, why):  # whole runs: the GPU program solves; it fails; it ends well without a result
    pd = testkit.block(install.dir); r = testkit.run("engine.py", pd, env={"RATCHET_EXTERNAL_SOLVER": install(mode, "solve-cpu"), "RATCHET_GPU": "force"}, timeout=300)
    assert (pd / "results.json").exists(), r.stdout[-1500:] + r.stderr[-1500:]
    res = json.loads((pd / "results.json").read_text(encoding="utf-8")); s = res["solver"]; assert s["ran"] == "external" and s["backend"] == backend and "CalculiX solves" not in r.stdout, s
    if why: assert why in s["gpu_note"] and "device_mb" not in s and "the GPU did not solve this" in r.stdout
    else: assert s["device_mb"] == 812.3 and "gpu_note" not in s and "812 MB" in r.stdout


if __name__ == "__main__": sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", HERE]))  # run_tests.py starts this file as a script
