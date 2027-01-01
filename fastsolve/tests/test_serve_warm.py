"""--serve keeps the last deck's Model between jobs (the warm cache of --batch). Every job here is run twice, once by a
server with the cache and once by one without it (FS_SERVE_NO_WARM=1), and their results must agree.
Run: python -m pytest -q tests/test_serve_warm.py"""
import json, math, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_cli import EXE, bar, deck, read_job_result
import test_heat_jobs
import test_nonlinear


class Server:
    def __init__(self, warm):
        env = dict(os.environ, OMP_NUM_THREADS="2")
        if not warm: env["FS_SERVE_NO_WARM"] = "1"
        self.p = subprocess.Popen([EXE, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)

    def job(self, d, held=None):  # held: {name: bytes} sent with the job instead of read from the disk
        names = list(held or {})
        data = [held[n] for n in names]
        self.p.stdin.write(json.dumps({"dir": d, "job": "job.json", **({"files": names, "sizes": [len(b) for b in data]} if held else {})}).encode() + b"\n" + b"".join(data))
        self.p.stdin.flush()
        said = [self.p.stdout.readline().decode().rstrip()]
        while said[-1] and not said[-1].startswith("@done"): said.append(self.p.stdout.readline().decode().rstrip())
        return int(said[-1].split()[1]), said

    def close(self):
        self.p.stdin.close()
        assert self.p.wait(30) == 0
        self.p.kill()


def folder(text, root, name, **job):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "job.inp"), "w").write(text)
    json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "threads": 2, **job}, open(os.path.join(d, "job.json"), "w"))
    return d


def fields(d):
    rec, nodes = read_job_result(os.path.join(d, "job.res"))
    return {k: [(n, row) for _, ids, rows in v for n, row in zip(ids or nodes, rows)] for k, v in rec.items()}


def biggest_gap(a, b):
    assert a.keys() == b.keys()
    worst = 0.0
    for k in a:
        top = max((abs(x) for _, r in a[k] for x in r), default=0.0) or 1.0
        assert [n for n, _ in a[k]] == [n for n, _ in b[k]], k
        worst = max([worst] + [abs(x - y) / top for (_, r), (_, s) in zip(a[k], b[k]) for x, y in zip(r, s)])
    return worst


def both(jobs):
    """jobs: (folder, held files or None, the exit code wanted). Runs them in turn on a warm server and a cold one; the result fields of each job, warm and cold."""
    out = []
    for warm in (True, False):
        s, got = Server(warm), []
        try:
            for d, held, rc in jobs:
                code, said = s.job(d, held)
                assert code == rc, (d, said, s.p.stderr.read1().decode() if code else "")
                got.append(fields(d) if rc == 0 else None)
                if rc == 0: os.remove(os.path.join(d, "job.res"))
            s.close()
        finally:
            s.p.kill()
        out.append(got)
    return list(zip(*out))


def test_same_job_again_and_a_load_change():  # the deck again (all of it reused), then other loads on the same mesh, then the first again
    root = tempfile.mkdtemp(prefix="fs-serve-warm-")
    a = folder(deck(), root, "a")
    b = folder(deck().replace("6, 3, 1\n9, 3, 1\n10, 3, 1", "6, 3, 2\n9, 3, 2.5\n10, 3, 1"), root, "b")
    for w, c in both([(a, None, 0), (a, None, 0), (b, None, 0), (a, None, 0)]): assert biggest_gap(w, c) < 1e-10


def test_held_files_are_hashed_from_their_bytes():  # the deck comes with the job and differs from the one on the disk: the cache must see the bytes that came
    root = tempfile.mkdtemp(prefix="fs-serve-warm-")
    a = folder(deck(), root, "a")
    other = deck().replace("6, 3, 1\n9, 3, 1\n10, 3, 1", "6, 3, 3\n9, 3, 3\n10, 3, 3").encode()
    held = {"job.json": open(os.path.join(a, "job.json"), "rb").read(), "job.inp": other}
    (w1, c1), (w2, c2), (w3, c3) = both([(a, None, 0), (a, held, 0), (a, None, 0)])
    assert biggest_gap(w2, c2) < 1e-10 and biggest_gap(w1, c1) < 1e-10 and biggest_gap(w3, c3) < 1e-10
    u1, u2 = (max(abs(v) for _, r in f["displacement", 1, 0] for v in r) for f in (w1, w2))
    assert abs(u2 / u1 - 3) < 1e-9  # the held deck was solved, not the one on the disk, and the next job has the disk's again


def test_same_name_in_two_folders():  # two folders with a job.inp each: one is not taken for the other
    root = tempfile.mkdtemp(prefix="fs-serve-warm-")
    a = folder(deck(), root, "a")
    b = folder(deck().replace("6, 3, 1\n9, 3, 1\n10, 3, 1", "6, 3, 2\n9, 3, 2\n10, 3, 2"), root, "b")
    (wa, ca), (wb, cb), (wa2, _) = both([(a, None, 0), (b, None, 0), (a, None, 0)])
    assert biggest_gap(wa, ca) < 1e-10 and biggest_gap(wb, cb) < 1e-10 and biggest_gap(wa2, ca) < 1e-10
    ua, ub = (max(abs(v) for _, r in f["displacement", 1, 0] for v in r) for f in (wa, wb))
    assert abs(ub / ua - 2) < 1e-9


def test_coupled_heat_and_stress_job():  # a coupled temperature-displacement deck is solved as a single run solves it, between cached jobs
    root = tempfile.mkdtemp(prefix="fs-serve-warm-")
    must = ["temperature", "heat_flux", "displacement", "stress", "reactions"]
    h = folder(test_heat_jobs.deck("*UNCOUPLED TEMPERATURE-DISPLACEMENT", test_heat_jobs.ELASTIC, False), root, "heat", must=must, steps=1)
    a = folder(deck(), root, "a")
    for w, c in both([(a, None, 0), (h, None, 0), (h, None, 0), (a, None, 0)]): assert biggest_gap(w, c) < 1e-10


def test_a_failed_job_leaves_no_half_cache():  # a bad deck between good ones: the next good job is solved as by a fresh server
    root = tempfile.mkdtemp(prefix="fs-serve-warm-")
    a = folder(deck(), root, "a")
    bad = folder(deck().replace("*SOLID SECTION, ELSET=EALL, MATERIAL=MAT", "*SOLID SECTION, ELSET=EALL, MATERIAL=NONE"), root, "bad")
    b = folder(deck().replace("6, 3, 1\n9, 3, 1\n10, 3, 1", "6, 3, 2\n9, 3, 2.5\n10, 3, 1"), root, "b")
    res = both([(a, None, 0), (bad, None, 3), (a, None, 0), (b, None, 0)])
    for w, c in res:
        if w is not None: assert biggest_gap(w, c) < 1e-10


def test_contact_job_and_a_load_change():  # the nonlinear contact path (its coarse space is cached too): the same answers warm and cold
    root = tempfile.mkdtemp(prefix="fs-serve-warm-")
    kw = dict(contact_type="SURFACE TO SURFACE", slave_type="ELEMENT", po_card="*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.0\n", nlgeom=False, load_mode="force", dt0=1.0)
    a = folder(test_nonlinear._make_two_contact_blocks(fz_total=-50.0, **kw), root, "a", must=["displacement", "stress"])
    b = folder(test_nonlinear._make_two_contact_blocks(fz_total=-80.0, **kw), root, "b", must=["displacement", "stress"])
    for w, c in both([(a, None, 0), (a, None, 0), (b, None, 0), (a, None, 0)]): assert biggest_gap(w, c) < 1e-10


BAR = bar(16, 6)


def moved_bar(tick, e=200000, held="HELD, 1, 3", drop=0, load=1.0):  # a bar that gets thinner in the middle with every tick; drop: that many elements fewer at the free end
    xyz, el = BAR
    f = lambda x: 1 - 0.01 * tick * math.sin(math.pi * x / 16)
    top = max(p[0] for p in xyz)
    el = el[:len(el) - drop]
    used = {n for x in el for n in x}
    lines = lambda rows: "\n".join(", ".join(map(str, r)) for r in rows) + "\n"
    return ("*NODE\n" + lines([i, x, 3 + (y - 3) * f(x), 3 + (z - 3) * f(x)] for i, (x, y, z) in enumerate(xyz, 1) if i in used)
            + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + lines([i, *x] for i, x in enumerate(el, 1))
            + "*NSET, NSET=HELD\n" + lines([i] for i, p in enumerate(xyz, 1) if p[0] == 0)
            + f"*MATERIAL, NAME=MAT\n*ELASTIC\n{e}, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n*BOUNDARY\n{held}\n*STEP\n*STATIC\n*CLOAD\n"
            + lines([i, 3, load] for i, p in enumerate(xyz, 1) if p[0] == top and i in used) + "*NODE FILE\nU\n*END STEP\n")


def ticks(texts, must=("displacement", "stress")):
    """The decks in turn, all from one folder as the app sends them: per deck (summary, fields) of the warm server and of the cold one."""
    root = tempfile.mkdtemp(prefix="fs-serve-warm-")
    out = []
    for warm in (True, False):
        s, got = Server(warm), []
        try:
            for t in texts:
                d = folder(t, root, "tick", must=list(must))
                s.p.stdin.write(json.dumps({"dir": d, "job": "job.json"}).encode() + b"\n")
                s.p.stdin.flush()
                said = [s.p.stdout.readline().decode().rstrip()]
                while not said[-1].startswith("@done"): said.append(s.p.stdout.readline().decode().rstrip())
                assert said[-1] == "@done 0", said
                text = "\n".join(l for l in said if not l.startswith("@"))
                got.append((json.loads(text[text.index("{"):text.rindex("}") + 1]), {k: sorted(v) for k, v in fields(d).items()}))  # by node: the order of moved nodes is that of the first mesh
                os.remove(os.path.join(d, "job.res"))
            s.close()
        finally:
            s.p.kill()
        out.append(got)
    return list(zip(*out))


def pmg(summary):  # what became of the preconditioner: kept, refreshed, rebuilt, cold or fallback
    return dict(x.split("=") for x in summary["batch"].split() if "=" in x).get("pmg")


def same_answer(w, c, tol=1e-4):
    (jw, fw), (jc, fc) = w, c
    for k in ("u_max", "vm_peak_per_step"):
        for a, b in zip(jw[k], jc[k]): assert abs(a / b - 1) < tol, (k, a, b)
    assert biggest_gap(fw, fc) < tol


def test_moved_nodes_start_from_the_last_solve():  # the nodes move with every job: few iterations from the last displacements, the answers of a cold solve
    res = ticks([moved_bar(t) for t in range(6)])
    assert pmg(res[0][0][0]) == "cold" and "batch" not in res[0][1][0]
    for w, c in res[1:]:
        assert "model=moved" in w[0]["batch"] and pmg(w[0]) in ("kept", "refreshed"), w[0]["batch"]
        assert w[0]["iters"] <= 0.7 * c[0]["iters"], (w[0]["iters"], c[0]["iters"])
        same_answer(w, c)


def test_moved_nodes_and_a_large_jump():  # a move too large for the kept coarse values: they are made again
    res = ticks([moved_bar(0), moved_bar(25), moved_bar(26)])
    assert [pmg(w[0]) for w, _ in res][:2] == ["cold", "refreshed"], [w[0]["batch"] for w, _ in res]
    assert res[1][0][0]["iters"] < res[1][1][0]["iters"]  # made at the new places of the nodes, not at the old ones
    for w, c in res: same_answer(w, c)


def test_moved_nodes_with_reactions_and_loads():  # the loads change with the nodes and the support forces are asked for: they still balance the load
    res = ticks([moved_bar(t, load=1 + t) for t in range(4)], must=("displacement", "stress", "reactions"))
    held = {i for i, p in enumerate(BAR[0], 1) if p[0] == 0}
    end = sum(p[0] == 16 for p in BAR[0])
    for t, (w, c) in enumerate(res):
        assert pmg(w[0]) in (("cold",) if t == 0 else ("kept", "refreshed"))
        same_answer(w, c)
        total = sum(r[2] for n, r in w[1]["reactions", 1, 0] if n in held)
        assert abs(total / (-(1 + t) * end) - 1) < 1e-6, total


def test_other_supports_material_or_mesh_start_anew():  # with the nodes moved as well: nothing of the last solve is used, and the next move starts from the new one
    res = ticks([moved_bar(0), moved_bar(1), moved_bar(2, held="HELD, 1, 1\n1, 2, 3\n3, 2, 3\n20, 2, 3"), moved_bar(3), moved_bar(4, e=70000), moved_bar(5, e=70000),
                 moved_bar(6, e=70000, drop=6), moved_bar(7, e=70000, drop=6), moved_bar(8, e=70000)])
    got = [pmg(w[0]) for w, _ in res]
    assert [g == "cold" for g in got] == [True, False, True, True, True, False, True, False, True], got
    for (w, c), g in zip(res, got): same_answer(w, c, 1e-4 if g != "cold" else 1e-7)


def test_supports_change_on_the_same_nodes():  # nodes and elements the same, the supports not
    a, b = moved_bar(1), moved_bar(1, held="HELD, 1, 2\n1, 3, 3\n3, 3, 3")
    res = ticks([a, b, a, moved_bar(2)])
    assert [pmg(w[0]) for w, _ in res][:3] == ["cold"] * 3 and pmg(res[3][0][0]) in ("kept", "refreshed")
    for w, c in res[:3]: same_answer(w, c, 1e-7)
    same_answer(*res[3])


def test_turned_support_axes_start_anew():  # the axes of the held nodes turn while other nodes move: nothing of the last solve is used
    def skew(tick, y):
        return moved_bar(tick, held="HELD, 1, 2\n1, 3, 3\n3, 3, 3").replace("*BOUNDARY", f"*TRANSFORM, NSET=HELD, TYPE=R\n1, {y}, 0, {-y}, 1, 0\n*BOUNDARY")
    res = ticks([skew(0, 0.2), skew(1, 0.2), skew(2, 0.3), skew(3, 0.3)])
    got = [pmg(w[0]) for w, _ in res]
    assert got[0] == got[2] == "cold" and "cold" not in (got[1], got[3]), got
    for w, c in res: same_answer(w, c)


def test_other_jobs_between_moves():  # a failed job and a nonlinear one drop the last solve
    big = moved_bar(2).replace("*STEP\n", "*STEP, NLGEOM\n")
    res = ticks([moved_bar(0), moved_bar(1), big, moved_bar(3), moved_bar(4)])
    assert pmg(res[1][0][0]) in ("kept", "refreshed") and pmg(res[3][0][0]) == "cold" and pmg(res[4][0][0]) in ("kept", "refreshed")
    for w, c in res: same_answer(w, c)
    root = tempfile.mkdtemp(prefix="fs-serve-warm-")
    jobs = [(folder(t, root, str(i)), None, rc) for i, (t, rc) in enumerate(((moved_bar(0), 0), (moved_bar(1).replace("MATERIAL=MAT", "MATERIAL=NONE"), 3), (moved_bar(1), 0)))]
    for w, c in both(jobs):
        if w is not None: assert biggest_gap(w, c) < 1e-7


def test_dofs_without_stiffness_do_not_force_a_refresh():  # fixed dofs and a node of no element have no stiffness of their own: the mean change of the diagonal stays a number, and a small move keeps the preconditioner
    loose = lambda t: moved_bar(t).replace("*ELEMENT", f"{len(BAR[0]) + 1}, 50, 50, 50\n*ELEMENT", 1)
    res = ticks([loose(t) for t in range(3)])
    assert [pmg(w[0]) for w, _ in res] == ["cold", "kept", "kept"], [w[0]["batch"] for w, _ in res]
    for w, c in res: same_answer(w, c)


def test_a_held_file_included_twice():  # it is not on the disk: the second *INCLUDE reads the bytes that came with the job too, and the next job does not see them
    root = tempfile.mkdtemp(prefix="fs-serve-warm-")
    rows = "1, 2, 3, 5, 6, 7\n"
    text = deck().replace("*NSET, NSET=BASE\n" + rows, "*NSET, NSET=BASE\n*INCLUDE, INPUT=rows.inc\n*NSET, NSET=AGAIN\n*INCLUDE, INPUT=rows.inc\n")
    assert text.count("*INCLUDE") == 2
    a, b = folder(deck(), root, "a"), folder(text, root, "b")
    held = {"rows.inc": rows.encode()}
    res = both([(a, None, 0), (b, held, 0), (b, held, 0), (b, None, 3)])
    for i in (1, 2):
        for f in res[i]: assert biggest_gap(f, res[0][1]) < 1e-10


def test_a_bad_job_line_is_refused():  # the bytes behind it cannot be told from the next job line: a reason, @done 1 and the end of the process, no job run
    d = folder(deck(), tempfile.mkdtemp(prefix="fs-serve-warm-"), "a")
    for files, sizes, word in ((["job.inp"], [], "1 files but 0 sizes"), (["job.inp"], [0, 0], "1 files but 2 sizes"), (["job.inp"], [-1], "size -1"),
                               (["job.inp"], [(2 << 30) + 1], "size 2147483649"), (["job.inp"], [10 ** 30], "size 9223372036854775807")):
        lines = json.dumps({"dir": d, "job": "job.json", "files": files, "sizes": sizes}) + "\n" + json.dumps({"dir": d, "job": "job.json"}) + "\n"
        r = subprocess.run([EXE, "--serve"], input=lines.encode(), capture_output=True, timeout=30)
        said = r.stdout.decode().splitlines()
        assert r.returncode == 1 and len(said) == 2 and said[0].startswith("@reason ") and word in said[0] and said[1] == "@done 1", (sizes, r.returncode, said, r.stderr)
        assert not os.path.exists(os.path.join(d, "job.res"))
