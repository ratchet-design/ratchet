"""solvers.py: which solver a deck goes to and why, the checks on an external solver's result file, and engine runs with a missing, a refusing,
a crashing and a working external solver, against the same runs on CalculiX. The external solver here is this file itself (stand_in below).
A real one is compared too when RATCHET_TEST_EXTERNAL_SOLVER names its manifest.
Usage (from the repository folder): pixi run python tests/test_solvers.py [unit | lines | order | alive | fallback | limit | half | nothing | topology | stop | warm | contact | real | friction ...]   Exit 1 on any failure."""
import json, os, re, signal, struct, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import testkit
from testkit import FAIL, ok as check
import connections, contract, nonlinear, oskit, solvers, viz

HERE = os.path.abspath(__file__)
STATIC = ["displacement", "stress"]


def write_res(path, nodes, records, end=True):  # job.res as CONTRACT.md defines it; records: (name, step, index, value, None = the header's nodes | node numbers | "table", rows)
    out = [struct.pack("<8sIIQ", b"SOLVRES1", 1, 0, len(nodes)), np.asarray(nodes, "<i8").tobytes()]
    for name, step, index, value, at, rows in records + ([("end", 0, 0, 0, "table", np.zeros((0, 0)))] if end else []):
        rows = np.asarray(rows, "<f8"); where = 0 if at is None else 2 if isinstance(at, str) else 1
        out += [struct.pack("<IIIIIIdQ", len(name), step, index, rows.shape[1], where, 8, value, len(rows)), name.encode()] + ([np.asarray(at, "<i8").tobytes()] if where == 1 else []) + [rows.tobytes()]
    Path(path).write_bytes(b"".join(out))


def lines(tmp):  # the integration points of two results in job.dat, with the line ends of Linux and of Windows
    from types import SimpleNamespace as NS
    row = lambda i, k: f"{1:10d}{i + 1:4d}" + "".join(f"{x:14.6E}" for x in k); S = {"analysis": "static", "nonlinear": {"plasticity": True}}; m = {"plastic_curve": [[350, 0], [450, 0.02]]}
    said = "".join(f"\n {head} for set EALL and time  {t:.7E}\n\n" + "\n".join(row(i, [t * (i + 1)] * n) for i in range(4)) + "\n" for t in (0.5, 1.0) for head, n in (("stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz)", 6), ("equivalent plastic strain (elem, integ.pnt.,pe)", 1)))
    Z = NS(used=np.arange(1, 11), mats=[("P", m)], bel={"P": (0, 1)}, conn=np.arange(1, 11)[None], row=lambda ids: np.asarray(ids) - 1)
    for word, end in (("Linux", b"\n"), ("Windows", b"\r\n")):
        d = Path(tmp, word); d.mkdir(); (d / solvers.DAT).write_bytes(said.encode().replace(b"\n", end)); why = ""
        try: nonlinear.points_read(str(d), S, Z); got = np.load(d / solvers.JUDGED)["strain"][:, :4].tolist()
        except ValueError as e: got, why = None, e
        check(f"job.dat with two results, line ends of {word}", got == [[0.5, 1, 1.5, 2], [1, 2, 3, 4]], (got, why))


def stand_in(mode):  # an external solver: `python test_solvers.py as-solver <mode> --job job.json` in fea/<tag>
    if mode == "refuse": print("@reason this stand-in solves nothing"); return 3
    if mode == "crash":
        print("@progress 40 solving", flush=True)
        os._exit(0xC0000005 - 2 ** 32) if os.name == "nt" else os.kill(os.getpid(), signal.SIGSEGV)
    if mode == "hang": Path("job.res.tmp").write_bytes(b"SOLVRES1"); Path("pid").write_text(str(os.getpid())); print("@progress 40 solving", flush=True); time.sleep(600)
    job = json.load(open("job.json", encoding="utf-8"))
    if "factors" in job: return series(job, mode)
    # "solve": CalculiX under another job name, its files turned into job.res
    Path("other.inp").write_bytes(Path(job["deck"]).read_bytes()); print("@progress 10 solving", flush=True)
    subprocess.run([contract.ccx_exe(), "-i", "other"], stdout=subprocess.DEVNULL, check=True)
    B, dat = viz.read_frd("other.frd"), connections.read_dat("other.dat"); nodes = B["DISP"][0][:, 0]; rec = []
    for s, (u, sig) in enumerate(zip(B["DISP"], B["STRESS"]), 1): rec += [("displacement", s, 0, 0, u[:, 0], u[:, 1:4]), ("stress", s, 0, 0, sig[:, 0], sig[:, 1:7])]
    for (kind, name), blocks in dat.items():
        for s, (_, d) in enumerate(blocks, 1):
            if kind == "forces" and name == "EQ_RF": rec.append(("reactions", s, 0, 0, list(d), list(d.values())))
            if kind == "cstr": rec.append(("contact_pressure", s, 1, 0, list(d), [v[:1] for v in d.values()])); slave = list(d)[:1]
    for s, (_, d) in enumerate(dat.get(("total", "BODY_PART"), []), 1): rec.append(("contact_force", s, 1, 0, slave, [[-x for x in d[0]]]))  # conn-contact-01: the slave body is PART, which has no other contact
    if mode in ("still", "unheld"): rec = [(n, *a, np.asarray(v) * (1e-20 if mode == "still" or n == "reactions" else 1)) for n, *a, v in rec]  # a solve that failed without a word: round-off for a result
    write_res(job["result"], nodes, rec); f = Path(job["result"])
    if mode == "cut" or mode == "cut-fine" and Path.cwd().name == "fine": f.write_bytes(f.read_bytes()[:-1000])
    for f in Path(".").glob("other.*"): f.unlink()
    return 0


def stay(mode):  # the same program kept alive: `... as-solver <mode> --serve`
    for line in sys.stdin.buffer:
        j = json.loads(line); os.chdir(j["dir"]); print("process", os.getpid())
        if any(sys.stdin.buffer.read(n) != Path(f).read_bytes() for f, n in zip(j["files"], j["sizes"], strict=True)) or j["files"][0] != j["job"]: print("@reason these are not the files of the job\n@done 1", flush=True); continue
        if mode == "hang": print("@progress 5 waiting", flush=True); time.sleep(600)
        if mode == "word": print("@reason " + json.load(open(j["job"]))["word"] + "\n@done 0", flush=True); continue
        print(f"@done {stand_in(mode)}", flush=True)
    return 0


def series(job, mode):  # one deck, a new stiffness factor per element for each line on stdin; "series-half" ends at the fourth
    deck = Path(job["deck"]).read_text(encoding="utf-8"); E, nu = re.search(r"\*ELASTIC.*\n([^,\n]+),([^,\n]+)", deck).groups(); print("@ready", flush=True)
    for i, _ in enumerate(sys.stdin):
        if i == 3 and mode == "series-half": print("@reason this stand-in is tired"); return 9
        x = np.fromfile(job["factors"], "<f8"); mats, secs = [], []
        for k, v in enumerate(np.unique(x)):
            e = np.nonzero(x == v)[0] + 1; mats += [f"*MATERIAL, NAME=F{k}", "*ELASTIC", f"{float(E) * v:.12g}, {nu}", f"*ELSET, ELSET=F{k}"] + [", ".join(map(str, e[j:j + 16])) for j in range(0, len(e), 16)]; secs.append(f"*SOLID SECTION, ELSET=F{k}, MATERIAL=F{k}")
        t = re.sub(r"^\*SOLID SECTION, ELSET=EALL.*$", "\n".join(mats + secs), deck, flags=re.M).replace("*END STEP", "*EL PRINT, ELSET=EALL\nELSE\n*END STEP"); Path("other.inp").write_text(t, encoding="utf-8")
        subprocess.run([contract.ccx_exe(), "-i", "other"], stdout=subprocess.DEVNULL, check=True)
        u = viz.read_frd("other.frd")["DISP"][-1]; w = [float(l.split()[1]) for l in open("other.dat", encoding="utf-8") if len(l.split()) == 2 and l.split()[0].isdigit()]; assert len(w) == len(x)
        write_res(job["result"], u[:, 0], [("displacement", 1, 0, 0, None, u[:, 1:4]), ("element_energy", 1, 0, 0, "table", np.array(w)[:, None])]); print("@done", flush=True)
    return 0


def manifest(folder, **over):  # external.json in `folder` -> its path
    man = {"format": 1, "name": "Stand-in", "version": "0.1", "program": sys.executable, "args": [HERE, "as-solver", "solve"], "can": ["static", "rigid_body", "materials", "contact_pair"],
           "fields": STATIC + ["reactions", "contact_pressure", "contact_force"]}
    p = Path(folder, "external.json"); p.write_text(json.dumps({**man, **over}), encoding="utf-8"); return str(p)


def diff(a, b, tol, at=""):  # where two results differ by more than tol (relative, numbers under 1e-9 count as 0)
    if isinstance(a, dict) and isinstance(b, dict): return [x for k in {**a, **b} for x in (diff(a[k], b[k], tol, f"{at}.{k}") if k in a and k in b else [f"{at}.{k} only in one"])]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b): return [x for i, (p, q) in enumerate(zip(a, b)) for x in diff(p, q, tol, f"{at}[{i}]")]
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b)): return [] if abs(a - b) <= tol * max(abs(a), abs(b)) + 1e-9 else [f"{at}: {a} / {b}"]
    return [] if a == b else [f"{at}: {a} / {b}"]


def unit(tmp):
    keep = contract.fast_ccx; got = []
    for fast in (True, False): contract.fast_ccx = lambda: fast; got += [solvers.CalculiX.threads(c, n) for c, n in ((8, 8300), (8, 25000), (1, 8300))]
    contract.fast_ccx = keep; check("a small model takes few threads, a larger one every core", got == [4, 8, 1, 2, 8, 1], got)
    deck = Path(tmp, "job.inp"); Path(tmp, "mesh.inp").write_text("*NODE\n1, 0, 0, 0\n*ELEMENT, TYPE=C3D10, ELSET=PART\n*ELEMENT, TYPE=S6\n")
    body = "*INCLUDE, INPUT=mesh.inp\n** *TIE in a comment\n*MATERIAL, NAME=A\n*ELASTIC\n1, 0\n*Contact Pair, INTERACTION=I\n*STEP, NLGEOM\n*STATIC\n*DLOAD\nPART, CENTRIF, 1.0\n*NODE FILE\nU\n*END STEP\n"
    deck.write_text(body); check("deck words", solvers.deck_words(deck) == {"element_s6", "contact_pair", "nlgeom", "static", "centrif"}, solvers.deck_words(deck))
    deck.write_text(body + "*MATERIAL, NAME=B\n*ELASTIC, TYPE=ORTHO\n*STEP, NLGEOM=NO\n*HEAT TRANSFER, STEADY STATE\n*END STEP\n")
    more = solvers.deck_words(deck) - {"element_s6", "contact_pair", "nlgeom", "static", "centrif"}; check("deck words of two steps", more == {"steps", "materials", "elastic_ortho", "heat_transfer_steady"}, more)

    deck.write_text("*STEP\n*STATIC\n*END STEP\n"); env = os.environ
    def choice(must=STATIC, nodes=10, **over): env["RATCHET_EXTERNAL_SOLVER"] = manifest(tmp, **over); return solvers.choose(deck, nodes, must)
    s = choice(); check("a solver that can is taken", s.ran == "external" and s.why == "Stand-in 0.1 is installed and can run this model", s.why)
    for name, want, over in (("too many nodes", "Stand-in takes at most 5 nodes and this mesh has 10", {"max_nodes": 5}), ("a word it cannot read", "Stand-in cannot run: static analysis", {"can": ["contact_pair"]}),
                             ("a field it cannot write", "Stand-in does not give: reactions", {"must": STATIC + ["reactions"], "fields": STATIC}), ("missing program", "the program of Stand-in is missing", {"program": "gone/solver.exe"}),
                             ("newer manifest", "the external solver is made for a newer version of this app", {"format": 2}), ("incomplete manifest", "the manifest of the external solver is not complete", {"can": None})):
        s = choice(**over); check(name, (s.ran, s.why) == ("calculix", want), s.why)
    # peaks CalculiX really took (nodes, bytes, shell): the estimate is above each and not over twice the nearest
    for n, b, sh in ((25694, 0.636e9, 0), (33773, 1.791e9, 1), (46142, 1.262e9, 0), (51276, 1.887e9, 0), (107493, 3.751e9, 0), (141441, 4.907e9, 0), (179270, 6.626e9, 0), (197824, 8.786e9, 0), (224387, 7.453e9, 0)):
        check(f"CalculiX's memory at {n} nodes", b < solvers.ccx_bytes(n, shell=sh) < 2 * b, (b, solvers.ccx_bytes(n, shell=sh)))
    check("the nodes that fit into it", abs(solvers.ccx_nodes(solvers.ccx_bytes(1e5)) - 1e5) < 1)
    check("memory without a number", choice().memory(1000) == 40e6); by = {"any": [5000, 0.5], "static": [8000, 0], "frequency": [90000, 1]}; s = choice(bytes_per_node_by=by)
    check("memory by kind of model, growing with its size", (s.memory(1000), round(s.memory(800e3))) == (8e6, 16e9), (s.memory(1000), s.memory(800e3)))
    choice()
    Path(env["RATCHET_EXTERNAL_SOLVER"]).write_text("{"); check("broken manifest", solvers.external() == (None, "the manifest of the external solver cannot be read"), solvers.external())
    env["RATCHET_EXTERNAL_SOLVER"] = "off"; check("switched off", solvers.external() == (None, solvers.OFF)); env["RATCHET_EXTERNAL_SOLVER"] = str(Path(tmp, "none.json")); check("not installed", solvers.external() == (None, solvers.NONE))
    was, solvers.NATIVE = solvers.NATIVE, Path(tmp, "native"); own = Path(tmp, "own"); solvers.NATIVE.mkdir(); own.mkdir(); del env["RATCHET_EXTERNAL_SOLVER"]; env["RATCHET_SOLVER_DIR"] = str(own)
    found = lambda: (lambda s, why: s and (s.name, s.built_in))(*solvers.external())
    check("nothing in native/ and no build of the user's own", solvers.external() == (None, solvers.NONE)); manifest(solvers.NATIVE, name="Native"); check("the solver in native/ is the default", found() == ("Native", True), found())
    manifest(own, name="Own"); check("a build of the user's own goes first", found() == ("Own", False), found()); env["RATCHET_EXTERNAL_SOLVER"] = manifest(tmp, name="Named"); check("the environment variable goes before both", found() == ("Named", False), found())
    env["RATCHET_EXTERNAL_SOLVER"] = "off"; check("off also switches native/ off", solvers.external() == (None, solvers.OFF)); solvers.NATIVE = was; del env["RATCHET_SOLVER_DIR"]

    nodes, U, S = [3, 1, 2], np.arange(9.0).reshape(3, 3), np.arange(18.0).reshape(3, 6); s = choice()
    job = {"must": STATIC, "steps": 1}; good = [("displacement", 1, 0, 0, None, U), ("displacement", 1, 0, 0, [9], [[7, 7, 7]]), ("stress", 1, 0, 0, None, S), ("extra", 1, 0, 0, None, U)]
    def verdict(rec=good, code=0, text="", must=STATIC, steps=1, modes=0, refs=(9,), end=True):
        write_res(Path(tmp, "job.res"), nodes, rec, end); return s.problem(code, text, tmp, {"must": must, "steps": steps}, nodes, refs, modes) or ""
    check("a whole result", verdict() == "", verdict())
    r = solvers.Results(Path(tmp, "job.res")); d = r.series("displacement")[0][1]
    check("rows by node number", d.tolist() == [[1, 3, 4, 5], [2, 6, 7, 8], [3, 0, 1, 2]] and r.at("displacement", [9, 3, 5], 1).tolist() == [[7, 7, 7], [0, 1, 2], [0, 0, 0]], d)
    bad = "the result of Stand-in is not usable: "; nan = U.copy(); nan[1, 1] = np.nan
    for name, got, want in (("cut off", verdict(end=False), bad + "the result file is cut off"), ("second step missing", verdict(steps=2), bad + "it has no displacement for step 2"), ("no stress", verdict(good[:2]), bad + "it has no stress for step 1"),
                            ("a node missing", verdict([*good[:2], ("stress", 1, 0, 0, [1, 2], S[:2])]), bad + "it has no stress for some nodes"), ("reference node missing", verdict([good[0], *good[2:]]), bad + "it has no displacement for some nodes"),
                            ("not finite", verdict([("displacement", 1, 0, 0, None, nan), *good[1:]]), bad + "the displacement is not finite"), ("a wrong record", verdict([("displacement", 1, 0, 0, None, U[:2])]), bad + "the result file has a wrong record"), ("all zero", verdict([("displacement", 1, 0, 0, None, 0 * U), good[2]], refs=()), bad + "the displacements are all zero"),
                            ("too few modes", verdict([("eigenvalues", 0, 0, 0, "table", [[5.0]])], must=["eigenvalues", "mode_shape"], modes=2), bad + "it has 1 of 2 modes"),
                            ("exit 3", verdict(code=3, text="x\n@reason no contact\n"), "Stand-in refused this model: no contact"),
                            ("exit 7", verdict(code=7), "Stand-in failed (exit code 7)"), ("signal", verdict(code=-11), "Stand-in crashed (code -11)"), ("Windows exception", verdict(code=0xC0000005), "Stand-in crashed (code 0xc0000005)")):
        check(name, got == want, got)
    top = {"type": "contact", "surf": "S1", "n_out": [0, 0, 1], "A": [2.0], "sb": "TOP", "fb": "PART"}  # a movement over time: every result time has its own contact and support forces
    over = [r for i, at in ((1, 0.5), (2, 1.0)) for r in (("displacement", 2, i, at, None, U), ("reactions", 2, i, at, None, i * U), ("contact_pressure", 2, 1, at, [3], [[i]]), ("contact_force", 2, 1, at, [3], [[0, 0, 10 * i]]))]
    def moving(rec): write_res(Path(tmp, "job.res"), nodes, rec); return solvers.Results(Path(tmp, "job.res"))
    got = moving(over).prints([top], {"PIN": [2]})
    check("tables over time", got == {("forces", "PIN"): [(0.5, {2: [6, 7, 8]}), (1.0, {2: [12, 14, 16]})], ("displacements", "PIN"): [(0.5, {2: [6, 7, 8]}), (1.0, {2: [6, 7, 8]})], ("cstr", ""): [(0.5, {3: [1]}), (1.0, {3: [2]})], ("cstr", "S1"): [(0.5, {3: [1]}), (1.0, {3: [2]})],
                                      ("section", "S1"): [(0.5, [[0, 0, 10], [], [], [2, 10, 0]]), (1.0, [[0, 0, 20], [], [], [2, 20, 0]])], ("pair", "S1"): [(0.5, {3: [0, 0, 10]}), (1.0, {3: [0, 0, 20]})], ("total", "BODY_PART"): [(0.5, [[0, 0, 10]]), (1.0, [[0, 0, 20]])]}, got)
    must = ["displacement", "contact_pressure", "contact_force"]; got = [moving(r).problem(must, nodes, (), 2, 0, times=2) for r in (over, over[:-1], [r for r in over if r[:4] != ("contact_pressure", 2, 1, 0.5)])]
    check("contact missing at one result time", got == [None, "it has no contact force for result time 2", "it has no contact pressure for result time 1"], got)
    Path(tmp, "job.res").write_bytes(b"something else that is long enough"); got = s.problem(0, "", tmp, job, nodes, (), 0); check("another file", got == bad + "the result file is not in the agreed format", got)
    verdict([*good, ("increments", 0, 0, 2, "table", [[4, 11, 1, 1.0], [2, 5, 0, 1.0]])]); got = nonlinear.read_increments(tmp, [1.0, 1.0])
    check("how each step was solved", got == {1: {"increments": 4, "iterations": 11, "cutbacks": 1, "load_factor": 1.0}, 2: {"increments": 2, "iterations": 5, "cutbacks": 0, "load_factor": 1.0}}, got)
    verdict(); check("a solver that does not tell", nonlinear.read_increments(tmp, [1.0]) == {})
    os.remove(Path(tmp, "job.res")); got = s.problem(0, "", tmp, job, nodes, (), 0); check("no file", got == bad + "there is no result file", got)
    check("a buckling run that turned the pressure", solvers.pressure_turns("@progress 1 a\n@note pressure_turns\n") and not solvers.pressure_turns("@note other\n"))
    check("a pressure whose edge has no clear direction keeps its direction, as with CalculiX", solvers.pressure_turns("@note pressure_turns_unclear\n", "pressure_turns_unclear") and not solvers.pressure_turns("@progress 1 a\n@note pressure_turns_unclear\n"))
    got = solvers.friction_path("@progress 40 solving\n@note friction_path step=2 turn=0.051 held=0.97\n@note other step=1\n@reason x\n"); check("friction whose path matters", got == [{"step": 2, "turn": 0.051, "held": 0.97}] and solvers.friction_path("@progress 1 a\n") == [], got)
    check("progress lines", s.progress("@progress 10 reading\nnoise\n@progress 42 step 2 of 4\n") == (0.42, "step 2 of 4") and s.where("", "@progress 42 step 2 of 4\n") == "42%, step 2 of 4", s.progress("@progress 42 step 2 of 4\n"))


def alive(tmp):
    os.environ["RATCHET_HOME"] = tmp; d = Path(tmp, "a folder \u00e9 \U0001f600"); d.mkdir(); out = d / "said.tmp"
    def use(mode, **over): os.environ["RATCHET_EXTERNAL_SOLVER"] = manifest(tmp, args=[HERE, "as-solver", mode], serve=True, **over); return solvers.external()[0]
    def ask(s, word="", wait=60):  # -> (exit code, what it said, the job)
        (d / "job.json").write_text(json.dumps({"word": word})); out.write_text(""); j = s.serve(["x", "--job", "job.json"], str(d), str(out)); return j and j.wait(wait), out.read_text(), j
    s = use("word"); a, b = ask(s, "one"), ask(s, "two"); check("one process for two jobs", a[0] == b[0] == 0 and "@reason one" in a[1] and "@reason two" in b[1] and "one" not in b[1] and a[2].pid == b[2].pid, (a, b))
    s = use("refuse"); a, b = ask(s), ask(s); check("a refused job does not end it", a[0] == b[0] == 3 and "@reason this stand-in solves nothing" in b[1] and a[2].pid == b[2].pid, (a, b))
    s = use("crash"); a, b = ask(s), ask(s); check("a crash: its exit code, and the next job starts it again", "crashed" in s.problem(a[0], a[1], tmp, {}, [], [], 0) and "@progress 40" in a[1] and a[2].pid != b[2].pid and b[0] == a[0], (a, b))
    s = use("hang"); (d / "job.json").write_text("{}"); j = s.serve(["x", "--job", "job.json"], str(d), str(out)); t = time.perf_counter()
    try: j.wait(0.2); got = "ended"
    except subprocess.TimeoutExpired: got = ""
    check("a job goes on until it is done, and a second one meanwhile needs a process of its own", got == "" and s.serve(["x", "--job", "job.json"], str(d), str(out)) is None, got)
    j.kill(); got = j.wait(20); check("a stopped job ends at once", got not in (None, 0) and time.perf_counter() - t < 20, got)
    s = solvers.External(json.loads(Path(manifest(tmp)).read_text()), Path(tmp)); check("a program without this mode gets one process per job", s.serve(["x", "--job", "job.json"], str(d), str(out)) is None and not s.start())
    s = use("word", program=str(Path(tmp, "external.json"))); check("a program that cannot start: one process per job, which says why", s.serve(["x", "--job", "job.json"], str(d), str(out)) is None); solvers.stop()


def run(pd, man):  # one engine run -> (exit code, results.json, all it printed)
    r = testkit.run("engine.py", pd, env={"RATCHET_EXTERNAL_SOLVER": man}); p = Path(pd, "results.json")
    return r.returncode, json.loads(p.read_text(encoding="utf-8")) if p.exists() else None, r.stdout + r.stderr


def bare(res): return {**{k: v for k, v in res.items() if k not in ("solver", "setup_hash", "mesh", "made_by")}, "levels": {t: {k: v for k, v in l.items() if k != "solver"} for t, l in res["levels"].items()}}


REF = {}
def part(tmp, name, size):  # a copy with a coarser mesh; its results on CalculiX, solved once per part and size
    pd = testkit.copy_part(name, tmp); sp = pd / "setup.json"; s = json.loads(sp.read_text(encoding="utf-8")); s["mesh"]["size_mm"] = size; sp.write_text(json.dumps(s), encoding="utf-8")
    if (name, size) not in REF: rc, ref, out = run(pd, "off"); check(f"{name} on CalculiX", ref and ref["solver"]["ran"] == "calculix" and ref["solver"]["version"] and ref["solver"]["why"] == solvers.OFF, out[-600:]); REF[name, size] = rc, ref; (pd / "results.json").unlink(missing_ok=True)
    return pd, *REF[name, size]


def fallback(tmp):
    pd, rc0, ref = part(tmp, "cantilever-01", 5)
    for name, why, over in (("missing", "the program of Stand-in is missing", {"program": "gone/solver.exe"}), ("refusing", "Stand-in refused this model: this stand-in solves nothing", {"args": [HERE, "as-solver", "refuse"]}),
                            ("crashing", "Stand-in crashed (code " + ("0xc0000005)" if os.name == "nt" else "-11)"), {"args": [HERE, "as-solver", "crash"]}),
                            ("result cut off", "the result of Stand-in is not usable: the result file is cut off", {"args": [HERE, "as-solver", "cut"]})):
        rc, res, out = run(pd, manifest(tmp, **over)); sv = res["solver"] if res else {}
        check(f"{name} external solver: CalculiX runs and says why", rc == rc0 and sv.get("ran") == "calculix" and sv.get("why") == why and why in res.get("made_by", "") and f"CalculiX solves this level: {why}" in out and why in (pd / "report.md").read_text(encoding="utf-8"), (rc, sv, out[-500:]))
        d = diff(bare(ref), bare(res), 1e-6) if res else ["no results.json"]; check(f"{name} external solver: same results", not d, d)
        left = [f for t in ("coarse", "fine") for f in (solvers.RESULT, solvers.RESULT + ".tmp") if (pd / "fea" / t / f).exists()]; check(f"{name} external solver: no result file left", not left, left)


def limit(tmp):  # no balance above a share of the load, and no result file: the run ends with that share, and CalculiX does not search the same load again
    from types import SimpleNamespace as NS
    said = "error: nonlinear step 1: no balance above the limit load at t=0.1504/1: balanced at 15.04 % of the load, not at 15.1 %, and the stiffness is down to 0.1 %. Whole sections yield there"
    check("limit load: the words are known", all(p.search(said) for p in (nonlinear.LIMIT, nonlinear.STOPPED)) and not any(p.search(said) for p in (nonlinear.RAN_OUT, nonlinear.WENT_THROUGH)) and not nonlinear.LIMIT.search("no convergence"))
    metal = {"analysis": "static", "nonlinear": {"plasticity": True}}; joint = {"analysis": "static", "connections": [{"name": "J", "type": "contact", "a": "A", "b": "B"}]}; cx = NS(items=[{"name": "J", "type": "contact", "K": 1e5}])
    t = nonlinear.stopped(metal, said, tmp, ["static"], NS(cx=None)); check("limit load: a part that yields, its share of the load", "stopped at 15% of the load" in (t or "") and "limit load" in t, t)
    t = nonlinear.contact_stopped(joint, said, tmp, ["static"], NS(cx=cx)); check("limit load: parts in contact, their share of the load", "stopped at 15% of the load" in (t or ""), t)
    src = Path(HERE).parent.parent.joinpath("engine.py").read_text(encoding="utf-8"); code = "def pick_solver" + src.split("\ndef pick_solver")[1].split("\ndef ")[0]  # the engine itself runs on import
    def pick(su, out, cx=None):  # -> (how it ended, why the external solver is off afterwards)
        def die(code, step, msg, *_): raise SystemExit(f"{code} {msg}")
        sv = NS(ran="external", why="", name="Stand-in", short="Stand-in", cpu=None, memory=lambda n: 0, problem=lambda *a: "Stand-in failed"); off = [None]
        E = dict(os=os, path=lambda *a: tmp, solvers=NS(choose=lambda *a: sv, needs=lambda *a: ([], []), CalculiX=lambda why: "CalculiX", NONE="none", OFF="off"), nonlinear=nonlinear, prebuckle=None, thermal=NS(ANALYSES=()), vibration=NS(REF="REF"), EXT_OFF=off,
                 external_cores=lambda *a: 1, mem_free=lambda: 0, run_solver=lambda *a: subprocess.CompletedProcess([], 1, "", out), die=die, log=lambda *a: None)
        exec(code, E); Z = NS(AN="static", used=[1], cx=cx, modes=0, stp=[{"name": "static"}], must=[], pre=0, nt=None, su=su, sets={})
        try: return E["pick_solver"]("fine", 5, Z, 1)[0], off[0]
        except SystemExit as e: return str(e.code), off[0]
    for name, su, c in (("yielding", metal, None), ("contact", joint, cx)): got = pick(su, said, c); check(f"limit load, {name}: the run ends there, without CalculiX", got[0].startswith("2 [fine] The ") and "15% of the load" in got[0] and got[1] is None, got)
    got = pick(metal, "error: nonlinear step 1: did not converge (dt=0.002 < dt_min=0.003)"); check("another failure still goes to CalculiX", got == ("CalculiX", "Stand-in failed"), got)


def half(tmp):  # the coarse level is good, the fine one is not
    pd, rc0, ref = part(tmp, "cantilever-01", 5); why = "the result of Stand-in is not usable: the result file is cut off"
    rc, res, out = run(pd, manifest(tmp, args=[HERE, "as-solver", "cut-fine"])); sv = res["solver"] if res else {}
    check("one level each: said so", rc == rc0 and sv.get("ran") == "calculix" and sv.get("mixed") is True and sv.get("why") == why and res["levels"]["coarse"]["solver"]["ran"] == "external", (rc, sv, out[-500:]))
    d = diff(bare({**ref, "solver": 0}), bare(res), 1e-6) if res else ["no results.json"]; check("one level each: same results", not d, d)


def nothing(tmp):  # about zero under a real load is a solve that failed, not a result and not "not proven"
    pd, _, _ = part(tmp, "cantilever-01", 5)
    for mode, say in (("still", "The part did not move although "), ("unheld", "The supports carry nothing although ")):
        rc, res, out = run(pd, manifest(tmp, args=[HERE, "as-solver", mode])); check(f"{mode}: an error in plain words", rc == 2 and res is None and say in out and "so this solve went wrong" in out, (rc, res and res["pass"], out[-600:]))


def topology(tmp):  # a series: every iteration on the stand-in, one that gives up half way, one that refuses
    pd = testkit.copy_part("topo-cantilever-01", tmp); sp = pd / "setup.json"; s = json.loads(sp.read_text(encoding="utf-8")); s["mesh"]["size_mm"] = 4; s["topology"]["er"] = 0.1; s["topology"]["method"] = "beso"; sp.write_text(json.dumps(s), encoding="utf-8"); R = {}
    for mode, ran, why in (("off", "calculix", solvers.OFF), ("series", "external", "Stand-in 0.1 is installed and can run this model"), ("series-half", "calculix", "Stand-in failed (exit code 9): this stand-in is tired"), ("refuse", "calculix", "Stand-in refused this model: this stand-in solves nothing")):
        r = testkit.run("topo.py", pd, env={"RATCHET_EXTERNAL_SOLVER": mode if mode == "off" else manifest(tmp, args=[HERE, "as-solver", mode], fields=STATIC + ["element_energy"])}); f = pd / "fea" / "topo" / "topo.json"
        T = json.loads(f.read_text(encoding="utf-8")) if r.returncode == 0 else {}; f.unlink(missing_ok=True); sv = T.get("solver", {}); R[mode] = T.get("compliance", 0); said = f"CalculiX solves the iterations: {why}" in r.stdout
        check(f"topology, {mode}: who solved it and why", sv.get("ran") == ran and sv.get("why") == why and said == (mode not in ("off", "series")), (r.returncode, sv, r.stdout[-700:], r.stderr[-300:]))
        check(f"topology, {mode}: a shape as stiff as with CalculiX alone", R[mode] and abs(R[mode] / R["off"] - 1) < 0.05, (R, T.get("volume_fraction")))


def order(tmp):  # stop ends the parent before its children: an engine that sees its solver end starts CalculiX in its place
    d = Path(tmp); code = "import subprocess, sys; from pathlib import Path\nps = [subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']) for _ in range(20)]\nPath('up').touch(); ps[0].wait(); Path('seen').touch()"
    for i in range(5):
        (d / "up").unlink(missing_ok=True); p = subprocess.Popen([testkit.PY, "-c", code], cwd=d, **oskit.new_group()); end = time.time() + 30
        while time.time() < end and not (d / "up").exists(): time.sleep(0.02)
        time.sleep(0.1); oskit.kill_tree(p.pid); p.wait()
        if (d / "seen").exists(): break
    check("stop: no parent sees its child end first", (d / "up").exists() and not (d / "seen").exists(), i)


def stop(tmp):  # the stop button while the external solver runs: every process ends, CalculiX does not take over, no result
    pd, _, _ = part(tmp, "cantilever-01", 5); env = {**os.environ, "RATCHET_EXTERNAL_SOLVER": manifest(tmp, args=[HERE, "as-solver", "hang"])}
    import psutil

    def runs(pid):  # in a container nobody collects an ended process: its number stays, as a zombie
        try: return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess: return False

    for i in range(5):  # a race: more than one try
        for f in pd.glob("fea/*/pid"): f.unlink()
        with open(pd / "run.log", "w", encoding="utf-8") as log: p = subprocess.Popen([testkit.PY, str(testkit.APP / "engine.py"), str(pd), "full"], cwd=testkit.APP, env=env, stdout=log, stderr=log, **oskit.new_group())
        end = time.time() + 120
        while time.time() < end and p.poll() is None and not all((pd / "fea" / t / "pid").exists() and (pd / "fea" / t / "pid").read_text() for t in ("coarse", "fine")): time.sleep(0.02)
        pids = [int(f.read_text()) for f in pd.glob("fea/*/pid")]; oskit.kill_tree(p.pid); p.wait(); time.sleep(1)
        out = (pd / "run.log").read_text(encoding="utf-8"); mine = [q.pid for q in psutil.process_iter(["cwd"]) if q.info["cwd"] and Path(q.info["cwd"]).is_relative_to(pd)]
        if not (ok := len(pids) == 2 and not any(map(runs, pids)) and not mine and "CalculiX solves" not in out and not (pd / "results.json").exists()): break
    check("stopped while the external solver runs", ok, (i, pids, mine, out[-600:]))
    rc, res, out = run(pd, "off"); check("stopped: the next run is a whole one", res and res["solver"]["ran"] == "calculix" and "mixed" not in res["solver"], out[-500:])


def warm(tmp):
    os.environ.update(RATCHET_HOME=tmp, PARTS_DIR=str(Path(tmp, "parts")), ENGINE_LOCK=str(Path(tmp, "engine.lock"))); pd = testkit.block(tmp); updates = lambda man: testkit.updates(pd, "RATCHET_EXTERNAL_SOLVER", man); ref = updates("off")
    check("warm updates on CalculiX", all(r["rc"] == 0 and r["level"]["solver"]["ran"] == "calculix" and r["refined"] for r in ref), [(r["error"], r["log"][-3:]) for r in ref]); check("without an external program nothing is said about it", "made_by" not in testkit.head(pd), testkit.head(pd)); far = lambda got: [d for a, b in zip(ref, got) for k in ("level", "refined") for d in diff(a[k]["probes"], (b.get(k) or {}).get("probes"), 1e-6)]
    man = lambda mode, **over: manifest(tmp, args=[HERE, "as-solver", mode], serve=True, **over)
    got = updates(man("solve")); by = [(r[k] or {}).get("solver") for r in got for k in ("level", "refined")]; pid = {l for t in ("preview", "refined") for l in (pd / "fea" / t / "external.log").read_text().splitlines() if l.startswith("process")}
    check("a warm worker keeps the external solver alive", all(b and b["ran"] == "external" for b in by) and len(pid) == 1 and testkit.head(pd)["made_by"] == "Meshed by Gmsh and solved by Stand-in.", (by, pid, got[-1]["error"], got[-1]["log"][-5:])); check("its results are those of CalculiX", not far(got), far(got))
    for name, mode, why, over in (("missing", "solve", "the program of Stand-in is missing", {"program": "gone/solver.exe"}), ("refusing", "refuse", "Stand-in refused this model: this stand-in solves nothing", {}), ("crashing", "crash", "Stand-in crashed (code " + ("0xc0000005)" if os.name == "nt" else "-11)"), {})):
        got = updates(man(mode, **over)); by = [(r[k] or {}).get("solver") for r in got for k in ("level", "refined")]
        check(f"warm, {name} external solver: CalculiX runs and says why", all(b and b["ran"] == "calculix" and b["why"] == why for b in by) and all(any(f"CalculiX solves this level: {why}" in l for l in r["log"]) and testkit.head(pd)["made_by"] == f"Meshed by Gmsh and solved by CalculiX: {why}." for r in got), (by, testkit.head(pd), got[-1]["error"], got[-1]["log"][-5:])); check(f"warm, {name} external solver: same results", not far(got), far(got))


def contact(tmp):
    pd, rc0, ref = part(tmp, "conn-contact-01", 6); rc, res, out = run(pd, manifest(tmp)); sv = res["solver"] if res else {}
    check("contact on the stand-in", rc == rc0 and sv == {"ran": "external", "name": "Stand-in", "version": "0.1", "why": "Stand-in 0.1 is installed and can run this model"} and "Solver: Stand-in 0.1" in (pd / "report.md").read_text(encoding="utf-8"), (rc, sv, out[-800:]))
    for l in [l for r in (ref, res) if r for l in r["levels"].values()]: l["connections"]["INTERFACE"]["static"].pop("moment")  # the stand-in puts the whole contact force on one node, so only the force can be the same
    d = diff(bare(ref), bare(res), 1e-6) if res else ["no results.json"]; check("contact: same results from either result file", not d, d)
    check("contact: only the result of the solver that ran", all((pd / "fea" / t / "job.res").exists() and not (pd / "fea" / t / "job.frd").exists() for t in ("coarse", "fine")))


def real(tmp):
    man = os.environ.get("RATCHET_TEST_EXTERNAL_SOLVER")
    if not man: return print("a real external solver: SKIP (RATCHET_TEST_EXTERNAL_SOLVER is not set)")
    pd, rc0, ref = part(tmp, "cantilever-01", 2.5); rc, res, out = run(pd, man); check("cantilever on the real external solver", rc == rc0 and res and res["solver"]["ran"] == "external" and "mixed" not in res["solver"], (rc, res and res["solver"], out[-600:]))
    for t in ("coarse", "fine") if res else ():
        a, b = ref["levels"][t]["probes"], res["levels"][t]["probes"]; e = {k: abs(b[k] / a[k] - 1) for k in a}
        check(f"{t}: displacement and peak von Mises within 1e-3 " + ", ".join(f"{k} {v:.1e}" for k, v in e.items()), max(e.values()) <= 1e-3, (a, b))


def friction(tmp):  # a lug clamped to a base by one bolt and located by a dowel in a soft bushing: pulled along x, then to the side, so the friction under it turns while it slides
    man = os.environ.get("RATCHET_TEST_EXTERNAL_SOLVER")
    if not man: return print("friction whose path matters, a whole run: SKIP (RATCHET_TEST_EXTERNAL_SOLVER is not set)")
    from build123d import Box, Cylinder, Pos, export_step
    pd = Path(tmp, "lug"); [(pd / d).mkdir(parents=True) for d in ("cad", "inputs")]; export_step(Pos(30, 15, -5) * Box(80, 50, 10) - Pos(15, 15, -5) * Cylinder(4, 10) - Pos(45, 15, -5) * Cylinder(3, 10), str(pd / "inputs/base.step"))
    (pd / "cad/part.py").write_text("from build123d import Box, Cylinder, Pos\npart = Pos(30, 15, 4) * Box(60, 30, 8) - Pos(15, 15, 4) * Cylinder(4.5, 8) - Pos(45, 15, 4) * Cylinder(3, 8)\n", encoding="utf-8")
    st = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-09}; plane = lambda a, v, **b: {"plane": {"axis": a, "at": v}, **b}; hole = lambda x, r, **b: {"cylinder": {"center": [x, 15, 0], "axis": "z", "radius": r}, **b}; B = {"body": "BASE"}
    su = {"analysis": "static", "material": st, "mesh": {"size_mm": 6}, "mating_parts": [{"name": "BASE", "step": "inputs/base.step", "material": st}],
          "regions": {"FOOT": plane("z", -10, **B), "SOLE": plane("z", 0), "TOPB": plane("z", 0, **B), "END": plane("x", 60), "HOLE": hole(15, 4.5), "TAP": hole(15, 4, **B), "DW": hole(45, 3), "DB": hole(45, 3, **B)},
          "connections": [{"name": "C1", "type": "contact", "a": "SOLE", "b": "TOPB", "friction": 0.2}, {"name": "B1", "type": "bolt", "head": "HOLE", "thread": "TAP", "threaded": True, "d_mm": 8, "preload_N": 4000, "E_MPa": 200000},
                          {"name": "DOWEL", "type": "pin", "a": "DW", "b": "DB", "dofs": [1, 2], "k_N_per_mm": 2000}],
          "bcs": [{"region": "FOOT", "dofs": [1, 2, 3]}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": 1.0},
          "steps": [{"name": n, "loads": [{"type": "distributed", "region": "END", "vector": v}]} for n, v in (("along", [1000, 0, 0]), ("side", [0, 1000, 0]))]}
    def go(need): su["criteria"]["sf_required"] = need; (pd / "setup.json").write_text(json.dumps(su), encoding="utf-8"); rc, r, out = run(pd, man); return rc, r or {}, out
    said = lambda r: ("fail" if contract.fails(r) else "not proven" if contract.not_proven(r) else "pass" if r.get("pass") else "none", (r.get("friction") or {}).get("pass", "no note"), (r.get("friction") or {}).get("words", ""))
    rc, far, out = go(1.0); note = ((far.get("levels") or {}).get("fine") or {}).get("friction_path"); v, sf = said(far), (far.get("sf") or {}).get("value") or 0
    check("friction: the solver's note is in levels.fine, for the load case that turns", bool(note) and [x["step"] for x in note] == ["side"] and far["solver"]["ran"] == "external", (rc, note, far.get("solver"), out[-600:]))
    check(f"friction: SF {sf:.3f} of 1.0 needed is a Pass with the note", sf > 1.2 and v[:2] == ("pass", True) and "load case side" in v[2] and "to spare" not in v[2], v)
    if not sf: return
    rc, near, out = go(need := round(sf / 1.1, 3)); v = said(near)
    check(f"friction: SF {sf:.3f} of {need} needed is Not proven", v[:2] == ("not proven", None) and "The safety factor has less than 20 % to spare" in v[2], (rc, v, out[-600:])); print("  " + v[2])


if sys.argv[1:2] == ["as-solver"]: sys.exit((stay if sys.argv[-1] == "--serve" else stand_in)(sys.argv[2]))
for f in [unit, lines, alive, fallback, limit, half, nothing, topology, order, stop, warm, contact, real, friction]:
    if not sys.argv[1:] or f.__name__ in sys.argv[1:]:
        with tempfile.TemporaryDirectory(prefix="solvers-", ignore_cleanup_errors=True) as tmp_: f(tmp_)
sys.exit(1 if FAIL else 0)
