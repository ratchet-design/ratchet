"""Load steps that CalculiX does not solve because they repeat an earlier one with factor 0, 1 or -1 (solvers.repeats, solvers.fill_in): which decks qualify,
the filled-in result files against a real solve of every step, and what a run that fails or is stopped leaves. Run: pixi run --frozen python -m pytest tests/test_repeated_steps.py"""
import json, os, re, shutil, subprocess, sys, time

import numpy as np
import pytest
import contract, oskit, solvers, testkit

HEAD = "*NODE\n1, 0, 0, 0\n*MATERIAL, NAME=MAT\n*ELASTIC\n200000, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n*BOUNDARY\nROOT, 1, 3\n"
OUT = "*NODE PRINT, NSET=ROOT, FREQUENCY=1000\nRF\n*NODE FILE\nU\n*EL FILE\nS\n"
step = lambda *rows, dload=(), out=OUT, top="*STEP\n*STATIC\n": top + "".join(f"{c}, OP=NEW\n" + "".join(r + "\n" for r in rs) for c, rs in (("*CLOAD", rows), ("*DLOAD", dload)) if rs) + out + "*END STEP\n"
PUSH, PULL, REST = step("7, 1, 15000", "8, 1, -2.5"), step("7, 1, -15000", "8, 1, 2.5"), step("7, 1, 0", "8, 1, 0")
GRAV, DOWN, UP = "EALL, GRAV, 9810, 0, 0, -1", "E5, P2, 3.5", "E5, P2, -3.5"


@pytest.fixture(autouse=True)
def stock(monkeypatch):  # the CalculiX of the environment: a build with MKL keeps its factorization, so nothing is left out there
    monkeypatch.setenv("RATCHET_CCX", shutil.which("ccx") or ""); monkeypatch.setenv("OMP_NUM_THREADS", "1")
    if not os.environ["RATCHET_CCX"] or contract.fast_ccx(): pytest.skip("no CalculiX without MKL here")


def plan(tmp, *steps, head=HEAD):
    (tmp / "job.inp").write_text(head + "".join(steps), newline="\n"); r = solvers.repeats(str(tmp / "job.inp"))
    if r: assert r[0].decode() == head + "".join(steps[r[1].index((k, 1))] for k in range(max(i for i, _ in r[1]) + 1)) and r[2] == steps[0].count("*NODE PRINT")
    return r and r[1]


def test_decks_with_a_step_to_leave_out(tmp_path):
    p = lambda *s: plan(tmp_path, *s)
    assert p(PUSH, PULL) == [(0, 1), (0, -1)] and p(PUSH, REST) == [(0, 1), (0, 0)] and p(REST, PUSH) == [(0, 0), (0, 1)] and p(PUSH, PUSH) == [(0, 1), (0, 1)]
    assert p(REST, PUSH, PULL, REST) == [(0, 0), (0, 1), (0, -1), (0, 0)]
    other = step("7, 1, 100", "8, 1, 2.5"); assert p(PUSH, other, PULL) == [(0, 1), (1, 1), (0, -1)]
    assert p(step(dload=[DOWN]), step(dload=[UP])) == [(0, 1), (0, -1)] and p(step("7, 1, 5", dload=[GRAV]), step("7, 1, -5", dload=[GRAV.replace("9810", "-9810")])) == [(0, 1), (0, -1)]


NO = {"one step": [PUSH], "every step at rest": [REST, REST], "half the load": [PUSH, step("7, 1, 7500", "8, 1, -1.25")], "other loads": [PUSH, step("7, 1, -15000", "8, 1, -2.5")],
      "last digit": [PUSH, step("7, 1, -15000.001", "8, 1, 2.5")], "other direction": [PUSH, step("7, 2, -15000", "8, 1, 2.5")], "reversed bearing load": [PUSH, step("9, 1, -15000", "10, 1, 2.5")],
      "gravity and a reversed force": [step("7, 1, 5", dload=[GRAV]), step("7, 1, -5", dload=[GRAV])], "a pressure that stays on": [step("7, 1, 5", dload=[DOWN]), step("7, 1, -5", dload=[DOWN])],
      "speed with a sign": [step(dload=["EALL, CENTRIF, 9000000, 0, 0, 0, 0, 0, 1"]), step(dload=["EALL, CENTRIF, -9000000, 0, 0, 0, 0, 0, 1"])],
      "missing load card": [PUSH, step()], "a load card less": [step("7, 1, 5", dload=[DOWN]), step("7, 1, 0")], "loads that add up": [PUSH, PULL.replace("*CLOAD, OP=NEW", "*CLOAD")],
      "moving support": [s.replace("*CLOAD", "*BOUNDARY, OP=NEW\nROOT, 3, 3, 0.1\n*CLOAD") for s in (PUSH, PULL)], "temperature": [s.replace("*CLOAD", "*TEMPERATURE\nNALL, 80\n*CLOAD") for s in (PUSH, PULL)],
      "large deflection": [s.replace("*STEP", "*STEP, NLGEOM", 1) for s in (PUSH, PULL)], "load in parts": [s.replace("*STATIC", "*STATIC\n0.1, 1") for s in (PUSH, PULL)], "amplitude": [s.replace("*CLOAD, OP=NEW", "*CLOAD, OP=NEW, AMPLITUDE=A") for s in (PUSH, PULL)],
      "totals": [s.replace("FREQUENCY=1000", "FREQUENCY=1000, TOTALS=ONLY") for s in (PUSH, PULL)], "strain energy": [s.replace("\nS\n", "\nS, ENER\n") for s in (PUSH, PULL)], "strain": [s.replace("\nS\n", "\nS, E\n") for s in (PUSH, PULL)],
      "other output": [PUSH, PULL.replace("RF\n", "U\n")], "a card behind the output": [s.replace("*END STEP", "*CONTACT FILE\nCDIS\n*END STEP") for s in (PUSH, PULL)]}


@pytest.mark.parametrize("why", NO)
def test_decks_solved_in_full(tmp_path, why): assert plan(tmp_path, *NO[why]) is None


@pytest.mark.parametrize("card", ["*PLASTIC\n350, 0", "*HYPERELASTIC, NEO HOOKE\n1, 0.1", "*EXPANSION\n1.2E-5", "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20", "*AMPLITUDE, NAME=A\n0, 0, 1, 1",
                                  "*SURFACE INTERACTION, NAME=I\n*CONTACT PAIR, INTERACTION=I, TYPE=NODE TO SURFACE\nA, B", "*PRE-TENSION SECTION, SURFACE=CUT, NODE=9\n1, 0, 0", "*BOUNDARY\nROOT, 1, 1, 0.1",
                                  "*CLOAD\n9, 1, 5", "*DLOAD\nE5, P2, 1", "*BOUNDARY\n** a comment\nROOT, 1, 1, 0.1", "*spring, nonlinear, ELSET=S\n0, 0", "*SPRING, Nonlinear, ELSET=S\n0, 0"])
def test_models_solved_in_full(tmp_path, card):
    assert plan(tmp_path, PUSH, PULL, head=HEAD + card + "\n") is None
    (tmp_path / "more.inp").write_text(card + "\n", newline="\n"); assert plan(tmp_path, PUSH, PULL, head=HEAD + "*INCLUDE, INPUT=more.inp\n") is None


def test_a_crash_says_which_step_of_the_whole_deck(tmp_path):
    (tmp_path / "job.inp").write_text(HEAD + PUSH + PULL + step("7, 1, 100", "8, 1, 2.5"), newline="\n"); sv = solvers.CalculiX(""); assert sv.prepare(str(tmp_path), None)[-1] == "short"
    row = "     %d          1     1     1  0.100000E+01  0.100000E+01  0.100000E+01\n"; (tmp_path / "short.sta").write_text(" SUMMARY OF JOB INFORMATION\n  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME\n" + row % 1 + row % 2, newline="\n")
    assert sv.done("") is None and not left(tmp_path) and solvers.ccx_progress(tmp_path / "job.sta") == "step 3, increment 1, 100% of the step"


def part(tmp, name, steps, region="TIP", kind="force", **over):  # a coarse copy of parts/<name> with the load steps {name: vector}
    d = testkit.copy_part(name, tmp); s = json.loads((d / "setup.json").read_text(encoding="utf-8")); s.pop("loads", None)
    for p in s["probes"].values(): p.pop("step", None)
    s["steps"] = [{"name": k, "loads": [{"type": kind, "region": region, **({"vector": v} if kind == "force" else {"force": v, "coupling": "distributing"})}]} for k, v in steps.items()]
    s["mesh"].update(size_mm=10, auto_passes=0); s.update(over); s["checks"] = []
    if "fatigue" in s: s["fatigue"]["steps"] = list(steps)[:2]
    (d / "setup.json").write_text(json.dumps(s), encoding="utf-8"); return d


def command(d, patch, *a, name="engine.py"):  # a program of the app on d with a line of Python before it
    return [testkit.PY, "-c", f"import sys, runpy; sys.path.insert(0, {str(testkit.APP)!r}); sys.argv = {[name, str(d), *a]!r}\nimport contract, solvers\n{patch}\nrunpy.run_path({str(testkit.APP / name)!r}, run_name='__main__')"]


def engine(d, patch="", *a): return subprocess.run(command(d, patch, *a), cwd=testkit.APP, capture_output=True, text=True, timeout=300)


ALL = "solvers.repeats = lambda p: None"  # every step is solved, as before
count = lambda d: (d / "ccx.log").read_text().count("Factoring")
left = lambda d: [f.name for f in d.glob("short.*")]


def blocks(f):  # [(its text without numbers, its numbers)] of the tables of job.frd or job.dat
    out = []
    for b in re.split(r"(?=    1PSTEP|(?:forces|displacements) \()", re.sub(r" +1U(?:TIME|DATE).*", "", f.read_text())):
        rows = [l for l in b.splitlines() if re.match(r" -1| +\d+ +-?\d\.\d{6}E", l)]
        out.append((re.sub(r"(?m)^(?: -1| +\d+ +-?\d\.\d{6}E).*", "#", b), np.array([[float(x) for x in re.findall(r"-?\d\.\d+E[+-]\d+", l)] for l in rows if l.count(".") == rows[0].count(".")] or [[0.0]])))
    return out


def same_files(a, b):
    for f, unit in (("job.frd", 1e-5), ("job.dat", 1e-6)):  # one unit of the last digit printed, of the largest number of the table
        A, B = blocks(a / f), blocks(b / f); assert len(A) == len(B) > 1
        for (s, x), (t, y) in zip(A, B): assert s == t and x.shape == y.shape and np.abs(x - y).max() <= 1.5 * unit * np.abs(y).max(), (f, s[:200], np.abs(x - y).max(), np.abs(y).max())


F, B, O = [15000, 0, 0], [-15000, 0, 0], [0, 0, 0]; HOLED = [{"region": "HOLE", "dofs": [1, 2, 3], "cyl": {"axis": "z", "center": [60, 20, 0]}}]
REAL = {"push, pull": ("plate-hole-fatigue-01", dict(push=F, pull=B), {}), "push, rest": ("plate-hole-fatigue-01", dict(push=F, rest=O), {}), "rest first": ("plate-hole-fatigue-01", dict(rest=O, push=F), {}),
        "three steps": ("plate-hole-fatigue-01", dict(push=F, pull=B, rest=O), {}), "shell": ("shell-strip-01", dict(up=[0, 0, 10], down=[0, 0, -10], rest=O), {}),
        "two solved steps": ("plate-hole-fatigue-01", dict(a=F, b=[0, 900, 70], c=B, d=[0, -900, -70], rest=O), {}),
        "cylindrical support": ("plate-hole-fatigue-01", dict(push=[9000, 500, 70], pull=[-9000, -500, -70], rest=O), {"bcs": HOLED}), "bonded assembly": ("conn-bonded-01", dict(up=[0, 0, 500], down=[0, 0, -500], rest=O), {}),
        "shared supports and a remote load": ("conn-shaft-01", dict(up=[0, 0, 1000], down=[0, 0, -1000], rest=O), {"region": "MID", "kind": "remote"})}


@pytest.mark.parametrize("case", REAL)
def test_files_as_if_every_step_was_solved(tmp_path, case):
    name, steps, over = REAL[case]; d = part(tmp_path, name, steps, **over); r = engine(d, "", "coarse"); assert r.returncode in (0, 1), r.stdout[-1500:] + r.stderr[-800:]
    co = d / "fea" / "coarse"; full = d / "fea" / "full"; full.mkdir(); shutil.copy(co / "job.inp", full)
    assert count(co) == (2 if case == "two solved steps" else 1) and not left(co) and (co / "job.inp").read_text().count("*STEP") == len(steps)  # one matrix for each load; job.inp has all the steps
    p = subprocess.run([contract.ccx_exe(), "-i", "job"], cwd=full, capture_output=True, text=True, timeout=120); assert p.stdout.count("Factoring") == len(steps)
    same_files(co, full)


def near(a, b, at=""):  # two results.json: the same keys, words and numbers, but for what the clock and the machine say
    if isinstance(a, dict): assert a.keys() == b.keys(), at; [near(a[k], b[k], f"{at}/{k}") for k in a if not re.search(r"time|date|seconds|(^|_)s$|hash|run|made|memory|peak", k)]
    elif isinstance(a, list): assert len(a) == len(b), at; [near(x, y, f"{at}/{i}") for i, (x, y) in enumerate(zip(a, b))]
    elif isinstance(a, float) and isinstance(b, float): assert abs(a - b) <= 2e-5 * max(abs(a), abs(b), 1e-3), (at, a, b)
    else: assert a == b, (at, a, b)


@pytest.mark.parametrize("second", ["pull", "rest"])
def test_full_check_with_fatigue(tmp_path, second):
    R = []
    for i, patch in enumerate(("", ALL)):
        d = part(tmp_path / str(i), "plate-hole-fatigue-01", {"push": F, second: B if second == "pull" else O}); r = engine(d, patch); assert r.returncode in (0, 1), r.stdout[-1500:] + r.stderr[-800:]
        assert [count(d / "fea" / t) for t in ("coarse", "fine")] == [1 + i] * 2
        R.append(json.loads((d / "results.json").read_text(encoding="utf-8")))
    assert R[0]["fatigue"] and set(R[0]["levels"]["fine"]["steps"]) == {"push", second}; near(*R)
    if second == "pull":  # the raw download of the check that left a step out has both
        d = tmp_path / "0" / "plate-hole-fatigue-01"; r = testkit.run("rawout.py", d); assert r.returncode == 0, r.stdout + r.stderr
        raw = d / "export" / "raw"; assert (raw / f"{d.name}.inp").read_text().count("*STEP") == 2 and all(f"von Mises MPa [{s}]".encode() in (raw / f"{d.name}.vtu").read_bytes() for s in ("push", "pull"))


SLOW = """def prepare(self, d, job, real=solvers.CalculiX.prepare):
    cmd = real(self, d, job); assert cmd[-1] == 'short'; open(d + '/short.frd', 'w').write('half'); return [sys.executable, '-c', %r]
solvers.CalculiX.prepare = prepare
"""
WAIT = SLOW % "import time; time.sleep(60)"


def whole(d, short=False):  # what a run without a result leaves: the whole deck and no result file
    co = d / "fea" / "coarse"; assert (co / "job.inp").read_text().count("*STEP") == 2 and not (co / "job.frd").exists() and not (co / "job.dat").exists() and (short or not left(co))


def test_a_run_without_a_result_leaves_the_whole_deck(tmp_path):
    d = part(tmp_path, "plate-hole-fatigue-01", dict(push=F, pull=B)); co = d / "fea" / "coarse"
    r = engine(d, SLOW % "import sys; print(' *ERROR in spooles: no'); sys.exit(1)", "coarse"); assert r.returncode == 2 and "ERROR" in r.stdout, r.stdout + r.stderr; whole(d)
    r = engine(d, WAIT + "contract.RUN_LIMIT_S = 1", "coarse"); assert r.returncode == 2 and "time limit" in r.stdout, r.stdout + r.stderr; whole(d)
    with open(tmp_path / "out", "w") as f: p = subprocess.Popen(command(d, WAIT, "coarse"), cwd=testkit.APP, stdout=f, stderr=f)
    end = time.time() + 60
    while not (co / "short.frd").exists() and p.poll() is None and time.time() < end: time.sleep(0.1)
    assert p.poll() is None; oskit.kill_tree(p.pid); p.wait(); whole(d, short=True)  # stopped from outside: the next run removes the rest
    r = engine(d, "", "coarse"); assert r.returncode in (0, 1) and count(co) == 1 and not left(co), r.stdout + r.stderr
    full = d / "fea" / "full"; full.mkdir(); shutil.copy(co / "job.inp", full); subprocess.run([contract.ccx_exe(), "-i", "job"], cwd=full, capture_output=True, timeout=120); same_files(co, full)


SPOILED = {"a block less": (".frd", lambda b: b[:b.rindex(b"\n    1PSTEP")] + b"\n 9999\n"), "a row less": (".frd", lambda b: re.sub(rb"(?s)(1PSTEP.*?)\n -1         2 [^\n]+", rb"\1", b, count=1)), "cut off": (".frd", lambda b: b[:len(b) // 2]),
           "a number too wide": (".frd", lambda b: re.sub(rb"(?s)(1PSTEP.*?\n -1         2 [^\n]+)", rb"\1 ", b, count=1)), "no table": (".dat", lambda b: b""), "an unknown line": (".dat", lambda b: b + b" total force 1 2 3\n")}


def test_unexpected_files_mean_a_full_solve(tmp_path):
    d = part(tmp_path, "plate-hole-fatigue-01", dict(push=F, pull=B)); co = d / "fea" / "coarse"; assert engine(d, "", "coarse").returncode in (0, 1)
    for why, (kind, spoil) in SPOILED.items():
        for f in ("job.frd", "job.dat"): (co / f).unlink(missing_ok=True)
        sv = solvers.CalculiX(""); r = subprocess.run(sv.prepare(str(co), None), cwd=co, capture_output=True, text=True, timeout=120)
        f = co / ("short" + kind); f.write_bytes(spoil(f.read_bytes()))
        assert sv.done(r.stdout) is False and not left(co) and not (co / "job.frd").exists() and sv.prepare(str(co), None)[-1] == "job" and not left(co), why
    r = engine(d, "def no(*a): raise ValueError\nsolvers.fill_in = no", "coarse"); assert r.returncode in (0, 1) and count(co) == 2 and "solves every load step" in r.stdout, r.stdout + r.stderr


def test_topology_leaves_the_same_steps_out(tmp_path):  # the layout, its numbers and its picture are those of a run that solves every step; with an external solver too
    man = tmp_path / "external.json"; man.write_text(json.dumps({"format": 1, "name": "Stand-in", "version": "0.1", "program": sys.executable, "args": [str(testkit.APP / "tests" / "test_solvers.py"), "as-solver", "series"], "can": ["static", "rigid_body", "materials"], "fields": ["displacement", "stress", "element_energy"]}), encoding="utf-8")
    R = {}
    for how, patch in (("short", ""), ("whole", ALL), ("external", "")):
        (tmp_path / how).mkdir(); d = part(tmp_path / how, "topo-cantilever-01", dict(down=[0, -1000, 0], up=[0, 1000, 0], rest=[0, 0, 0]), region="LOADBOX", mesh={"size_mm": 8, "auto_passes": 0}, topology={"volume_fraction": 0.7, "keep": ["LOADBOX"], "filter_mm": 12})
        r = subprocess.run(command(d, patch, name="topo.py"), cwd=testkit.APP, capture_output=True, text=True, timeout=300, env={**os.environ, "RATCHET_EXTERNAL_SOLVER": str(man) if how == "external" else "off"}); assert r.returncode in (0, 1), r.stdout[-1500:] + r.stderr[-800:]
        T, V = (json.loads((d / f / "topo.json").read_text(encoding="utf-8")) for f in ("fea/topo", "viz")); assert T["solver"]["ran"] == ("external" if how == "external" else "calculix"), r.stdout[-1500:]
        assert (d / "fea" / "topo" / "job.inp").read_text().count("*STEP") == (3 if how == "whole" else 1) and (d / "fea" / "coarse" / "job.inp").read_text().count("*STEP") == 3
        R[how] = T, (d / "fea" / "topo" / "density.json").read_text(), V["fields"]["umag"]
    (T, shape, u), (T0, shape0, u0), (X, _, ux) = R.values()
    assert shape == shape0 and [h["vf"] for h in T["history"]] == [h["vf"] for h in T0["history"]] and np.allclose([h["compliance"] for h in T["history"]], [h["compliance"] for h in T0["history"]], rtol=1e-6)
    assert max(u) > 0 and np.allclose(u, u0, rtol=1e-3) and max(ux) > 0  # not the last load case, which moves nothing here
    assert abs(X["compliance0"] / T0["compliance0"] - 1) < 1e-5  # the whole domain, both load cases counted
