"""Command line checks of fastsolve.exe with hand-worked answers. Run: python -m pytest -q tests (or python tests/test_cli.py).

One straight tet10 with corners (0,0,0) (1,0,0) (0,1,0) (0,0,1) under uniaxial stress s = 6 along z, E = 1000, nu = 0.25:
the base z = 0 holds uz, the slanted face x+y+z = 1 (area sqrt(3)/2, normal (1,1,1)/sqrt(3)) carries the traction (0,0,s/sqrt(3)),
a total of s/2 = 3 along z, which a quadratic face puts on its 3 mid-side nodes only: 1 each. Exact answer (a linear field, so the
element reproduces it): uz = s z / E, ux = -nu s x / E, uy = -nu s y / E. Largest displacement uz = 0.006 at the apex, von Mises = 6."""
import json, os, struct, subprocess, tempfile

from test_modal import fmt_ids, make_c3d10_block

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "..", "build", "fastsolve.exe" if os.name == "nt" else "fastsolve")

NODES = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, 0, 0), (.5, .5, 0), (0, .5, 0), (0, 0, .5), (.5, 0, .5), (0, .5, .5)]
DECK = "*NODE\n" + "".join(f"{i + 1}, {x}, {y}, {z}\n" for i, (x, y, z) in enumerate(NODES)) + """*ELEMENT, TYPE=%(type)s, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
*NSET, NSET=BASE
1, 2, 3, 5, 6, 7
*MATERIAL, NAME=MAT
*ELASTIC
1000, 0.25
*SOLID SECTION, ELSET=EALL, MATERIAL=MAT
*BOUNDARY
BASE, 3, 3%(bval)s
1, 1, 2
2, 2
%(extra)s*STEP
*STATIC
*CLOAD
6, 3, 1
9, 3, 1
10, 3, 1
*NODE FILE
U
*END STEP
"""
BC = "BASE, 3, 3\n1, 1, 2\n2, 2\n"  # the supports of DECK
SIX = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]  # six dofs that hold exactly the six rigid body modes


def deck(type="C3D10", bval="", extra=""):
    return DECK % dict(type=type, bval=bval, extra=extra)


def run(deck_text, *args):
    d = tempfile.mkdtemp(prefix="fastsolve-test-")
    p = os.path.join(d, "job.inp")
    open(p, "w").write(deck_text)
    return subprocess.run([EXE, p, *[a.replace("@", d) for a in args]], capture_output=True, text=True), d


def test_uniaxial_tet_amg():
    r, d = run(deck(), "--method", "amg", "--tol", "1e-12", "--threads", "2")
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["n_nodes"] == 10 and j["n_elems"] == 1 and j["n_dof"] == 30 - 6 - 2 - 1 and j["method"] == "amg" and j["backend"] == "cpu" and j["threads"] == 2
    assert abs(j["u_max"][0] - 0.006) < 1e-9 and abs(j["vm_peak_per_step"][0] - 6.0) < 1e-6 and j["rel_res"] <= 1e-12
    for k in ("iters", "t_read", "t_setup", "t_solve", "t_stress", "t_total", "peak_rss_mb"): assert isinstance(j[k], (int, float)), k


def test_uniaxial_tet_pmg():
    r, d = run(deck(), "--method", "pmg", "--tol", "1e-12", "--threads", "2")
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["n_dof"] == 21 and j["method"] == "pmg"
    assert abs(j["u_max"][0] - 0.006) < 1e-9 and abs(j["vm_peak_per_step"][0] - 6.0) < 1e-6 and j["rel_res"] <= 1e-12


# exact field of the uniaxial case: u = (-nu s/E x, -nu s/E y, s/E z) with s = 6
EXACT = [c for (x, y, z) in NODES for c in (-0.0015 * x, -0.0015 * y, 0.006 * z)]


def test_write_u_ref_u_and_unused_node():  # node 11 belongs to no element: it stays at rest in both methods
    text = deck().replace("*ELEMENT", "11, 5, 5, 5\n*ELEMENT", 1)
    for method in ("amg", "pmg"):
        r, d = run(text, "--method", method, "--tol", "1e-12", "--write-u", "@/u.f64")
        assert r.returncode == 0, r.stderr
        assert json.loads(r.stdout)["n_dof"] == 21
        u = struct.unpack("<33d", open(os.path.join(d, "u.f64"), "rb").read())  # deck node order
        assert max(abs(a - b) for a, b in zip(u, EXACT + [0, 0, 0])) < 1e-9, method
    ref = os.path.join(d, "ref.f64")
    open(ref, "wb").write(struct.pack("<33d", *[v / 1.01 for v in EXACT + [0, 0, 0]]))
    r, _ = run(text, "--method", "pmg", "--tol", "1e-12", "--ref-u", ref)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert abs(j["u_err_rel"] - 0.01) < 1e-6 and abs(j["vm_peak_err_rel"] - 0.01) < 1e-6 and abs(j["vm_peak_ref"] - 6 / 1.01) < 1e-6 and abs(j["vm_peak"] - 6) < 1e-6
    open(ref, "wb").write(b"\0" * 100)
    r, _ = run(text, "--method", "pmg", "--ref-u", ref)
    assert r.returncode == 1 and "shorter than" in r.stderr, r.stderr


def test_defaults_and_write_vm():  # no --method, no --tol: pmg at the default tolerance
    r, d = run(deck(), "--write-vm", "@/vm.f64", "--backend", "cpu")
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["method"] == "pmg" and j["tol"] == 1e-6 and j["t_init"] == 0 and j["t_write"] >= 0 and j["t_total"] >= j["t_setup"] + j["t_solve"]
    vm = struct.unpack("<10d", open(os.path.join(d, "vm.f64"), "rb").read())
    assert max(abs(v - 6) for v in vm) < 1e-3 and abs(j["u_max"][0] - 0.006) < 1e-6


def test_json_and_dump_files():
    r, d = run(deck(), "--method", "amg", "--json", "@/o.json", "--dump", "@")
    assert r.returncode == 0, r.stderr
    assert json.load(open(os.path.join(d, "o.json"))) == json.loads(r.stdout)
    xyz = struct.unpack("<30d", open(os.path.join(d, "coords.f64"), "rb").read())
    assert [tuple(xyz[3 * i:3 * i + 3]) for i in range(10)] == [tuple(map(float, n)) for n in NODES]
    assert struct.unpack("<10i", open(os.path.join(d, "tets.i32"), "rb").read()) == tuple(range(10))
    m = json.load(open(os.path.join(d, "meta.json")))
    assert m["n_nodes"] == 10 and m["n_elems"] == 1 and m["E"] == 1000 and m["nu"] == 0.25


def test_frd_compare():  # a result file with the exact answer at the apex and a 1 % smaller stress
    d = tempfile.mkdtemp(prefix="fastsolve-test-")
    f = os.path.join(d, "job.frd")
    row = lambda i, v: " -1%10d" % i + "".join("%12.5E" % x for x in v) + "\n"
    open(f, "w").write(" -4  DISP        4    1\n" + row(4, (0, 0, 0.006)) + " -3\n -4  STRESS      6    1\n" + row(4, (0, 0, 6 / 1.01, 0, 0, 0)) + " -3\n")
    r, _ = run(deck(), "--method", "amg", "--tol", "1e-12", "--frd", f)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["u_err_rel"] < 1e-8 and abs(j["vm_peak"] - 6) < 1e-6 and abs(j["vm_peak_ccx"] - 6 / 1.01) < 1e-4 and abs(j["vm_peak_err_rel"] - 0.01) < 1e-4


def expect_error(text, needle, *args):
    r, _ = run(text, *(args or ("--method", "amg")))
    assert r.returncode == 1 and r.stderr.startswith("fastsolve: error:") and needle in r.stderr, r.stderr


def test_errors():
    expect_error(deck(type="C3D4"), "only C3D10, S6, B31, B32, B33, SPRING1, SPRING2, SPRINGA are handled")
    expect_error(deck(extra="*DLOAD\nEALL, P1, 1\n"), "*DLOAD outside a *STEP")
    expect_error(deck(extra="*PLASTIC\n100, 0\n"), "*PLASTIC outside a *MATERIAL")
    expect_error(deck(extra="*CONTACT PAIR, INTERACTION=SI\nS1, S2\n"), "does not exist")
    expect_error(deck(extra="*SHELL SECTION, ELSET=EALL, MATERIAL=MAT\n1.0\n"), "*SHELL SECTION needs shell elements")
    expect_error(deck(extra="*TIE, NAME=T1\nS1, S2\n"), "does not exist")
    expect_error(deck().replace("*STATIC", "*FREQUENCY\n5"), "*DENSITY")
    expect_error(deck().replace("6, 3, 1", "6, 4, 1"), "*CLOAD on dof 4")
    expect_error(deck().replace("BASE, 3, 3", "NOPE, 3, 3"), "'NOPE' does not exist")
    expect_error(deck().replace("BASE, 3, 3", "BASE, 3, x"), "the last dof is not a number")
    expect_error(deck().replace("1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10", "1, 1, 3, 2, 4, 7, 6, 5, 8, 10, 9"), "non-positive Jacobian")  # corners 2 and 3 swapped: mirrored
    expect_error(deck(), "--method must be pmg or amg", "--method", "lu")
    expect_error(deck(), "--backend ocl is not built", "--backend", "ocl")


def test_threads_by_size():  # OMP_NUM_THREADS is a limit for the threads the size of the model asks for, --threads sets them
    old = os.environ.pop("OMP_NUM_THREADS", None)
    m = make_c3d10_block(8, 8, 8, 1.0, 1.0, 1.0)
    big = "*NODE\n" + m["nodes_str"] + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + m["elems_str"] + "*NSET, NSET=BASE\n" + fmt_ids(m["nset_face"]("zmin")) + "*MATERIAL, NAME=MAT\n*ELASTIC\n1000, 0.25\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n" \
        "*BOUNDARY\nBASE, 1, 3\n*STEP\n*STATIC\n*CLOAD\n" + "".join(f"{n}, 1, 0.01\n" for n in m["nset_face"]("zmax")) + "*NODE FILE\nU\n*END STEP\n"

    def threads(text, limit=None, *args):
        if limit: os.environ["OMP_NUM_THREADS"] = str(limit)
        else: os.environ.pop("OMP_NUM_THREADS", None)
        r, d = run(text, *args)
        assert r.returncode == 0, r.stderr
        j = json.loads(r.stdout)
        return j["threads"], j["u_max"][0]

    try:
        assert threads(deck())[0] == threads(deck(), 3)[0] == 1  # 21 dofs
        assert threads(deck(), None, "--threads", "2")[0] == threads(deck(), 3, "--threads", "2")[0] == 2
        got = [threads(big, k) for k in (1, 2, 3, 8)]  # 13,872 dofs ask for 4
        assert [t for t, _ in got] == [1, 2, 3, 4]
        assert max(u for _, u in got) - min(u for _, u in got) < 1e-6 * got[0][1]
    finally:
        os.environ.pop("OMP_NUM_THREADS", None)
        if old is not None: os.environ["OMP_NUM_THREADS"] = old


def test_rigid_mode_equations_dense_coarsest():
    # Six one-term equations that hold exactly the six rigid body modes (node 1: x y z, node 2: y z, node 3: z) leave a
    # singular stiffness; the solve is consistent and must give the field of the same six dofs fixed by *BOUNDARY.
    # The coarsest AMG level of a singular model is solved by a dense shifted Cholesky factorization (FS_AMG_DENSE=0:
    # smoothed as before); both must agree with the supported deck.
    assert BC in deck()
    fixed = deck().replace(BC, "".join(f"{n}, {d}, {d}\n" for n, d in SIX))
    eqs = deck(extra="*EQUATION\n" + "".join(f"1\n{n}, {d}, 1.0\n" for n, d in SIX)).replace("*BOUNDARY\n" + BC, "")
    r, d = run(fixed, "--method", "amg", "--tol", "1e-12", "--threads", "2")
    assert r.returncode == 0, r.stderr
    ref = json.loads(r.stdout)
    assert ref["equations"] == "plain" and ref["u_max"][0] > 0
    old = os.environ.pop("FS_AMG_DENSE", None)
    try:
        for dense in ("1", "0"):
            os.environ["FS_AMG_DENSE"] = dense
            for method in ("pmg", "amg"):
                r, d = run(eqs, "--method", method, "--tol", "1e-12", "--threads", "2", "--maxiter", "200")
                assert r.returncode == 0, r.stderr
                j = json.loads(r.stdout)
                assert j["equations"] == "rigid-mode equations" and j["rel_res"] <= 1e-12, (dense, method, j["rel_res"])
                assert abs(j["u_max"][0] - ref["u_max"][0]) <= 1e-8 * ref["u_max"][0], (dense, method)
                assert abs(j["vm_peak_per_step"][0] - ref["vm_peak_per_step"][0]) <= 1e-7 * ref["vm_peak_per_step"][0], (dense, method)
    finally:
        os.environ.pop("FS_AMG_DENSE", None)
        if old is not None: os.environ["FS_AMG_DENSE"] = old


def test_rigid_mode_check_verdict():
    # The null-vector check behind "rigid-mode equations": yes on a free part held by six equations (singular stiffness),
    # no on six equations with the *BOUNDARY supports kept (the stiffness then holds the modes itself).
    eq = lambda dofs: "*EQUATION\n" + "".join(f"1\n{n}, {d}, 1.0\n" for n, d in dofs)
    free = deck(extra=eq(SIX)).replace("*BOUNDARY\n" + BC, "")
    held = deck(extra=eq([(8, 1), (8, 2), (8, 3), (4, 1), (4, 2), (3, 1)]))  # they also hold every rigid motion, on free dofs
    for text, rigid in ((free, True), (held, False)):
        r, d = run(text, "--method", "pmg", "--tol", "1e-10", "--threads", "2", "--maxiter", "400")
        assert r.returncode == 0, r.stderr
        assert (json.loads(r.stdout)["equations"] == "rigid-mode equations") == rigid


def test_distributing_remote_pilot_node():
    # Auxiliary pilot node 11 (outside all elements) coupled to face mid-side nodes 6, 9, 10 via *EQUATION
    # and loaded with total force 3 along z: distributes 1 each to nodes 6, 9, 10 (identical uniaxial stress s = 6)
    # and recovers pilot displacement uz_11 = (uz_6 + uz_9 + uz_10) / 3 = (0 + 0.003 + 0.003) / 3 = 0.002.
    eq = "*EQUATION\n4\n6, 3, 0.3333333333333333, 9, 3, 0.3333333333333333, 10, 3, 0.3333333333333333, 11, 3, -1.0\n"
    text = (deck(extra=eq)
            .replace("*ELEMENT", "11, 0.5, 0.5, 0.5\n*ELEMENT", 1)
            .replace("6, 3, 1\n9, 3, 1\n10, 3, 1", "11, 3, 3"))
    for method in ("amg", "pmg"):
        r, d = run(text, "--method", method, "--tol", "1e-12", "--write-u", "@/u.f64")
        assert r.returncode == 0, r.stderr
        j = json.loads(r.stdout)
        assert j["equations"] == "plain" and j["n_dof"] == 21
        assert abs(j["u_max"][0] - 0.006) < 1e-9 and abs(j["vm_peak_per_step"][0] - 6.0) < 1e-6
        u = struct.unpack("<33d", open(os.path.join(d, "u.f64"), "rb").read())
        assert max(abs(a - b) for a, b in zip(u, EXACT + [0.0, 0.0, 0.002])) < 1e-9, (method, u[30:33])
    # Also check --warm-deck reusing the same mesh with a doubled pilot load
    text2 = text.replace("11, 3, 3", "11, 3, 6")
    d2 = tempfile.mkdtemp(prefix="fastsolve-test-")
    p2 = os.path.join(d2, "job2.inp")
    open(p2, "w").write(text2)
    r, d = run(text, "--method", "pmg", "--tol", "1e-12", "--warm-deck", p2, "--write-u", "@/u2.f64")
    assert r.returncode == 0, r.stderr
    u2 = struct.unpack("<33d", open(os.path.join(d, "u2.f64"), "rb").read())
    assert max(abs(a - 2 * b) for a, b in zip(u2, EXACT + [0.0, 0.0, 0.002])) < 1e-8, u2[30:33]


def read_job_result(path):  # {(name, step, index): (value, node numbers or None, rows)}, header nodes
    b = open(path, "rb").read()
    magic, ver, _, n = struct.unpack_from("<8sIIQ", b, 0)
    assert magic == b"SOLVRES1" and ver == 1
    nodes, at, out = struct.unpack_from(f"<{n}q", b, 24), 24 + 8 * n, {}
    while True:
        nl, step, index, nc, where, size, value, count = struct.unpack_from("<IIIIIIdQ", b, at); at += 40
        name = b[at:at + nl].decode(); at += nl
        if name == "end": assert at == len(b); return out, nodes
        ids = nodes if where == 0 else None
        if where == 1: ids = struct.unpack_from(f"<{count}q", b, at); at += 8 * count
        v = struct.unpack_from(f"<{count * nc}{'f' if size == 4 else 'd'}", b, at); at += count * nc * size
        out.setdefault((name, step, index), []).append((value, ids, [v[nc * i:nc * i + nc] for i in range(count)]))


def run_job(text, **job):
    d = tempfile.mkdtemp(prefix="fastsolve-test-")
    open(os.path.join(d, "job.inp"), "w").write(text)
    json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "threads": 2, **job}, open(os.path.join(d, "job.json"), "w"), indent=1)
    return subprocess.run([EXE, "--job", "job.json"], cwd=d, capture_output=True, text=True), os.path.join(d, "job.res")


def bar(nx=16, n=4):  # a bar nx x n x n of unit cubes, six tet10 each: nodes, elements (numbers from 1)
    from itertools import permutations
    no, xyz, el = {}, [], []
    def node(p):  # p: twice the coordinates
        if p not in no: no[p] = len(no) + 1; xyz.append([v / 2 for v in p])
        return no[p]
    for i in range(nx):
        for j in range(n):
            for k in range(n):
                for o in permutations(range(3)):
                    q = [[2 * i, 2 * j, 2 * k]]
                    for a in o: q.append([v + 2 * (c == a) for c, v in enumerate(q[-1])])
                    if o in ((0, 2, 1), (1, 0, 2), (2, 1, 0)): q[1], q[2] = q[2], q[1]
                    el.append([node(tuple(p)) for p in q] + [node(tuple((u + v) // 2 for u, v in zip(q[a], q[b]))) for a, b in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))])
    return xyz, el


def test_job_support_forces():  # the iteration stops early on purpose: force and moment of the supports still balance the load
    xyz, el = bar(); held = [i for i, p in enumerate(xyz, 1) if p[0] == 0]; end = [i for i, p in enumerate(xyz, 1) if p[0] == 16]
    lines = lambda rows: "\n".join(", ".join(map(str, r)) for r in rows) + "\n"
    text = ("*NODE\n" + lines([i, *p] for i, p in enumerate(xyz, 1)) + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + lines([i, *e] for i, e in enumerate(el, 1)) + "*NSET, NSET=HELD\n" + lines([i] for i in held)
            + "*MATERIAL, NAME=MAT\n*ELASTIC\n200000, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n*BOUNDARY\nHELD, 1, 3\n*STEP\n*STATIC\n*CLOAD\n" + lines([i, 3, 1] for i in end) + "*NODE FILE\nU\n*END STEP\n")
    os.environ["FS_CG_ETOL"] = "1e-2"
    try: r, res = run_job(text, must=["displacement", "stress", "reactions"])
    finally: del os.environ["FS_CG_ETOL"]
    assert r.returncode == 0, r.stdout + r.stderr
    rec, nodes = read_job_result(res); (_, _, f), = rec["reactions", 1, 0]; f = dict(zip(nodes, f))
    total = [sum(f[i][c] for i in held) for c in range(3)]; turn = sum(xyz[i - 1][2] * f[i][0] - xyz[i - 1][0] * f[i][2] for i in held); want = 16 * len(end)
    assert max(abs(a - b) for a, b in zip(total, (0, 0, -len(end)))) < 1e-6 * len(end) and abs(turn + want * -1) < 1e-6 * want, (total, turn, len(end))


def test_job():  # the app's call (app/CONTRACT.md, "Solvers"): result file, progress lines, exit codes
    text = deck().replace("*ELEMENT", "11, 5, 5, 5\n*ELEMENT", 1)  # node 11 belongs to no element: not in the header, in a record of its own
    two = text.replace("*END STEP\n", "*END STEP\n*STEP\n*STATIC\n*CLOAD\n6, 3, 2\n9, 3, 2\n10, 3, 2\n*NODE FILE\nU\n*END STEP\n")
    for t, steps in ((text, 1), (two, 2)):
        r, res = run_job(t)
        assert r.returncode == 0 and "@progress 10 solving" in r.stdout, r.stdout + r.stderr
        rec, nodes = read_job_result(res)
        assert sorted(nodes) == list(range(1, 11)) and set(rec) == {(f, s, 0) for f in ("displacement", "stress") for s in range(1, steps + 1)}
        for s in range(1, steps + 1):
            (_, _, u), (_, extra, u11) = rec["displacement", s, 0]
            (_, _, sig), = rec["stress", s, 0]
            assert max(abs(a - s * b) for n, row in zip(nodes, u) for a, b in zip(row, EXACT[3 * n - 3:3 * n])) < 1e-7 and extra == (11,) and u11 == [(0, 0, 0)]
            assert max(abs(c - (6 * s if k == 2 else 0)) for row in sig for k, c in enumerate(row)) < 1e-3
        assert not os.path.exists(res + ".tmp")
    r, res = run_job(text.replace("*ELASTIC", "*DENSITY\n1e-9\n*ELASTIC").replace("*STATIC\n*CLOAD\n6, 3, 1\n9, 3, 1\n10, 3, 1\n", "*FREQUENCY\n2\n"), analysis="modal")
    assert r.returncode == 0, r.stdout + r.stderr
    rec, _ = read_job_result(res)
    (_, _, f), = rec["eigenvalues", 0, 0]
    assert len(f) == 2 and 0 < f[0][0] <= f[1][0] and [rec["mode_shape", 1, k][0][0] for k in (1, 2)] == [f[0][0], f[1][0]]
    r, res = run_job(text.replace("*STEP\n", "*STEP, NLGEOM\n"))  # how each step was solved: increments, iterations, cutbacks, share of the load
    assert r.returncode == 0, r.stdout + r.stderr
    (_, _, how), = read_job_result(res)[0]["increments", 0, 0]
    assert len(how) == 1 and how[0][0] >= 1 and how[0][1] >= how[0][0] and how[0][2:] == (0, 1), how
    soft = deck().replace("*STEP\n", "*STEP, NLGEOM\n").replace("6, 3, 1\n9, 3, 1\n10, 3, 1", "6, 3, -1e6\n9, 3, -1e6\n10, 3, -1e6")  # crushed far past any balance: the reason is a sentence, the numbers stay in the log
    r, res = run_job(soft)
    assert r.returncode == 1 and "@reason the solution did not converge in step 1\n" in r.stdout and "dt=" in r.stderr and not os.path.exists(res), r.stdout + r.stderr
    r, res = run_job(deck(type="C3D8"))
    assert r.returncode == 3 and "@reason " in r.stdout and not os.path.exists(res), r.stdout + r.stderr


def test_serve():  # many of the app's calls in one process: the results and exit codes of --job, a bad job does not end it, the end of stdin does
    d = tempfile.mkdtemp(prefix="fastsolve test \u00e9 ")
    text = {"a": deck(), "b": deck(type="C3D8"), "d": deck(), "f": deck(), "c": deck().replace("6, 3, 1\n9, 3, 1\n10, 3, 1", "6, 3, 2\n9, 3, 2\n10, 3, 2")}
    for k, t in text.items():
        os.mkdir(os.path.join(d, k)); open(os.path.join(d, k, "job.inp"), "w").write(t)
        json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "threads": 2, **({"factors": "f.f64"} if k == "f" else {})}, open(os.path.join(d, k, "job.json"), "w"), indent=1)
    p = subprocess.Popen([EXE, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    data = [open(os.path.join(d, "d", "job.json"), "rb").read(), b"*INCLUDE, INPUT=../mesh.inp\r\n" + text["d"][text["d"].index("*MATERIAL"):].encode(), text["d"][:text["d"].index("*MATERIAL")].encode()]
    for f in ("job.json", "job.inp"): os.remove(os.path.join(d, "d", f))  # the files of this job come with it, and none is on the disk
    more = {"files": ["job.json", "job.inp", "../mesh.inp"], "sizes": [len(b) for b in data]}
    try:
        for k, want, with_files in (("a", 0, 0), ("b", 3, 0), ("none", 1, 0), ("none", 1, 1), ("d", 0, 1), ("d", 1, 0), ("f", 3, 0), ("c", 0, 0), ("a", 0, 0)):
            p.stdin.write(json.dumps({"dir": os.path.join(d, k), "job": "job.json", **(more if with_files else {})}).encode() + b"\n" + b"".join(data if with_files else [])); p.stdin.flush()
            said = [p.stdout.readline().decode().rstrip()]
            while said[-1] and not said[-1].startswith("@done"): said.append(p.stdout.readline().decode().rstrip())
            assert said[-1] == f"@done {want}" and (want == 1 or any(x.startswith("@reason " if want else "@progress ") for x in said)), (k, said)
        p.stdin.close(); assert p.wait(20) == 0 and p.stdout.read() == b""
    finally:
        p.kill()
    for k, times in (("a", 1), ("d", 1), ("c", 2)):
        rec, nodes = read_job_result(os.path.join(d, k, "job.res"))
        (_, _, u), = rec["displacement", 1, 0]
        assert max(abs(a - times * b) for n, row in zip(nodes, u) for a, b in zip(row, EXACT[3 * n - 3:3 * n])) < 1e-7
    assert not os.path.exists(os.path.join(d, "b", "job.res"))


def test_serve_empty_file_and_escaped_names():  # a file of 0 bytes first: the bytes of the next ones still follow; "sub\\job.inp" is the name sub\job.inp in the list and in job.json
    d = tempfile.mkdtemp(prefix="fastsolve test ")
    os.mkdir(os.path.join(d, "a")); open(os.path.join(d, "a", "job.inp"), "w").write(deck())
    json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "threads": 2}, open(os.path.join(d, "a", "job.json"), "w"))
    job = json.dumps({"format": 1, "deck": "sub\\job.inp", "result": "job.res", "threads": 2}).encode()
    data = [b"", job, deck().encode()]
    p = subprocess.Popen([EXE, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        for k, more in (("b", {"files": ["empty.txt", "job.json", "sub\\job.inp"], "sizes": [len(x) for x in data]}), ("a", {})):
            os.makedirs(os.path.join(d, k), exist_ok=True)
            p.stdin.write(json.dumps({"dir": os.path.join(d, k), "job": "job.json", **more}).encode() + b"\n" + (b"".join(data) if more else b"")); p.stdin.flush()
            said = [p.stdout.readline().decode().rstrip()]
            while said[-1] and not said[-1].startswith("@done"): said.append(p.stdout.readline().decode().rstrip())
            assert said[-1] == "@done 0", (k, said)
        p.stdin.close(); assert p.wait(20) == 0 and p.stdout.read() == b""
    finally:
        p.kill()
    for k in ("a", "b"):
        rec, nodes = read_job_result(os.path.join(d, k, "job.res"))
        (_, _, u), = rec["displacement", 1, 0]
        assert max(abs(a - b) for n, row in zip(nodes, u) for a, b in zip(row, EXACT[3 * n - 3:3 * n])) < 1e-7


def test_series():  # one deck, a stiffness factor per element, new for every solve: as with two materials, and the element energies add up to the work of the load
    xyz, el = bar(4, 2); held = [i for i, p in enumerate(xyz, 1) if p[0] == 0]; end = [i for i, p in enumerate(xyz, 1) if p[0] == 4]; lines = lambda rows: "\n".join(", ".join(map(str, r)) for r in rows) + "\n"
    soft = [k % 2 == 0 for k in range(len(el))]; numbered = [[i, *e] for i, e in enumerate(el, 1)]
    head = "*NODE\n" + lines([i, *p] for i, p in enumerate(xyz, 1)); tail = "*BOUNDARY\nHELD, 1, 3\n*STEP\n*STATIC\n*CLOAD\n" + lines([i, 3, 1] for i in end) + "*NODE FILE\nU\n*END STEP\n"; held = "*NSET, NSET=HELD\n" + lines([i] for i in held)
    mat = lambda name, E: f"*MATERIAL, NAME={name}\n*ELASTIC\n{E}, 0.3\n*SOLID SECTION, ELSET=E{name}, MATERIAL={name}\n"; part = lambda name, rows: f"*ELEMENT, TYPE=C3D10, ELSET=E{name}\n" + lines(rows)
    r, res = run_job(head + part("A", [e for e, s in zip(numbered, soft) if not s]) + part("B", [e for e, s in zip(numbered, soft) if s]) + held + mat("A", 200000) + mat("B", 2000) + tail); assert r.returncode == 0, r.stdout + r.stderr
    rec, nodes = read_job_result(res); two = dict(zip(nodes, rec["displacement", 1, 0][0][2]))
    d = tempfile.mkdtemp(prefix="fastsolve-test-"); f = os.path.join(d, "f.f64"); open(os.path.join(d, "job.inp"), "w").write(head + part("A", numbered) + held + mat("A", 200000) + tail)
    json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "threads": 2, "must": ["displacement", "element_energy"], "factors": "f.f64"}, open(os.path.join(d, "job.json"), "w"))
    with subprocess.Popen([EXE, "--job", "job.json"], cwd=d, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as p:
        def wait(word):
            said = []
            for l in p.stdout:
                if l.strip() == word: return
                said.append(l)
            assert False, f"ended before {word}: {said}"
        wait("@ready")
        for v in ([1.0] * len(el), [.01 if s else 1 for s in soft], [1.0] * len(el), [.01 if s else 1 for s in soft]):
            open(f, "wb").write(struct.pack(f"<{len(v)}d", *v)); p.stdin.write("solve\n"); p.stdin.flush(); wait("@done")
            rec, nodes = read_job_result(os.path.join(d, "job.res")); u = dict(zip(nodes, rec["displacement", 1, 0][0][2])); w = [x[0] for x in rec["element_energy", 1, 0][0][2]]
            assert len(w) == len(el) and min(w) > 0 and abs(sum(w) / (sum(u[i][2] for i in end) / 2) - 1) < 1e-4
            if min(v) == 1: even = u
            else: assert max(abs(a - b) for n in nodes for a, b in zip(u[n], two[n])) < 1e-4 * max(abs(a) for x in two.values() for a in x)
        assert max(abs(a - b) for n in nodes for a, b in zip(even[n], two[n])) > 1e-3 * max(abs(a) for x in two.values() for a in x)
        p.stdin.close(); assert p.wait(20) == 0
        open(f, "wb").write(b"12345678")
    r = subprocess.run([EXE, "--job", "job.json"], cwd=d, input="solve\n", capture_output=True, text=True); assert r.returncode == 1 and "@reason " in r.stdout and "@done" not in r.stdout, r.stdout


def series_run(d, lines, env=None):  # the series of job.json in d, one factor file per line: [(compliance, displacements, stderr line)]
    out, f = [], os.path.join(d, "f.f64")
    with open(os.path.join(d, "err.txt"), "w") as err, subprocess.Popen([EXE, "--job", "job.json"], cwd=d, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=dict(os.environ, **(env or {}))) as p:
        def wait(word):
            said = []
            for l in p.stdout:
                if l.strip() == word: return
                said.append(l)
            assert False, f"ended before {word}: {said}"
        wait("@ready")
        for v, line in lines:
            open(f, "wb").write(struct.pack(f"<{len(v)}d", *v)); p.stdin.write(line + "\n"); p.stdin.flush(); wait("@done")
            rec, nodes = read_job_result(os.path.join(d, "job.res")); u = rec["displacement", 1, 0][0][2]
            out.append((2 * sum(x[0] for x in rec["element_energy", 1, 0][0][2]), [a for row in u for a in row]))
        p.stdin.close(); assert p.wait(60) == 0
    said = [l for l in open(os.path.join(d, "err.txt")) if " iterations, " in l]
    return [(c, u, s) for (c, u), s in zip(out, said)]


def test_series_warm():  # repeated solves keep and refresh the preconditioner: converged answers as cold ones, one V cycle a step when asked, and faster
    import math, random, time
    xyz, el = bar(24, 6); lines = lambda rows: "\n".join(", ".join(map(str, r)) for r in rows) + "\n"; end = [i for i, p in enumerate(xyz, 1) if p[0] == 24]
    text = ("*NODE\n" + lines([i, *p] for i, p in enumerate(xyz, 1)) + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + lines([i, *e] for i, e in enumerate(el, 1)) + "*NSET, NSET=HELD\n" + lines([i] for i, p in enumerate(xyz, 1) if p[0] == 0)
            + "*MATERIAL, NAME=A\n*ELASTIC\n200000, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=A\n*BOUNDARY\nHELD, 1, 3\n*STEP\n*STATIC\n*CLOAD\n" + lines([i, 2, -1] for i in end) + "*NODE FILE\nU\n*END STEP\n")
    d = tempfile.mkdtemp(prefix="fastsolve-test-"); open(os.path.join(d, "job.inp"), "w").write(text)
    json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "threads": 2, "must": ["displacement", "element_energy"], "factors": "f.f64"}, open(os.path.join(d, "job.json"), "w"))
    rnd = random.Random(7); goal = [rnd.uniform(.05, 1) for _ in el]; steps = 12  # densities that drift step by step from solid to a mixed layout, as in an optimisation
    fac = [[1e-6 + (1 - 1e-6) * (1 + (g - 1) * min(1, k / 8)) ** 3 for g in goal] for k in range(steps)]
    exact = lambda: [(v, "solve tol=1e-10") for v in fac]
    t = time.perf_counter(); cold = series_run(d, exact(), {"FS_SERIES_COLD": "1"}); t_cold = time.perf_counter() - t
    t = time.perf_counter(); warm = series_run(d, exact()); t_warm = time.perf_counter() - t
    assert len(cold) == len(warm) == steps and all("preconditioner cold" in s for _, _, s in cold) and "preconditioner built" in warm[0][2]
    for (c0, u0, _), (c1, u1, s) in zip(cold, warm):  # converged warm solves are the cold answer
        assert abs(c1 / c0 - 1) < 1e-6 and max(abs(a - b) for a, b in zip(u0, u1)) < 1e-6 * max(map(abs, u0)), s
    it = lambda run: sum(int(s.split()[0]) for _, _, s in run[1:])
    assert it(warm) < it(cold) and t_warm < t_cold, (it(warm), it(cold), t_warm, t_cold)
    plain = series_run(d, [(v, "solve") for v in fac])  # the old protocol line: converged, as before
    assert all(abs(c / c0 - 1) < 1e-4 for (c, _, _), (c0, _, _) in zip(plain, cold))
    for refresh in ("ops", "full", "diag", "auto"):  # one V cycle a step from the step before: close to the converged answer once the drift stops
        one = series_run(d, [(fac[0], "solve")] + [(v, f"solve cycles=1 refresh={refresh}") for v in fac[1:]] + [(fac[-1], "solve cycles=1 refresh=diag")] * 20)
        assert all(s.startswith("1 iterations") for _, _, s in one[1:]) and all(math.isfinite(c) and c > 0 for c, _, _ in one), [s for _, _, s in one]
        assert abs(one[-1][0] / cold[-1][0] - 1) < 1e-3, (refresh, one[-1][0], cold[-1][0])
    f = os.path.join(d, "f.f64"); open(f, "wb").write(struct.pack(f"<{len(el)}d", *fac[-1]))  # disp=0: the element energies only
    r = subprocess.run([EXE, "--job", "job.json"], cwd=d, input="solve cycles=1 disp=0\n", capture_output=True, text=True); assert r.returncode == 0 and "@done" in r.stdout, r.stdout + r.stderr
    rec, _ = read_job_result(os.path.join(d, "job.res")); assert not any(k[0] == "displacement" for k in rec) and abs(2 * sum(x[0] for x in rec["element_energy", 1, 0][0][2]) / cold[-1][0] - 1) < 1e-6
    for bad in ("solve cycles=-1", "solve refresh=most", "solve tol=0", "solve speed=9", "solve disp=2"):  # an option it does not know is an error, not a silent full solve
        r = subprocess.run([EXE, "--job", "job.json"], cwd=d, input=bad + "\n", capture_output=True, text=True); assert r.returncode == 1 and "@reason " in r.stdout and "@done" not in r.stdout, (bad, r.stdout)


def test_distributing_pilot_with_rigid_mode_equations():
    # Six rigid-mode equations holding the tet + a distributing remote pilot node carrying the load:
    # pilot equation is eliminated, leaving the 6 rigid-mode equations active.
    eq_sup = "".join(f"1\n{n}, {d}, 1.0\n" for n, d in SIX)
    eq_rem = "4\n6, 3, 0.3333333333333333, 9, 3, 0.3333333333333333, 10, 3, 0.3333333333333333, 11, 3, -1.0\n"
    # Reference: fixed 6 dofs with direct loads on 6, 9, 10
    fixed = deck().replace(BC, "".join(f"{n}, {d}, {d}\n" for n, d in SIX))
    r_ref, _ = run(fixed, "--method", "amg", "--tol", "1e-12")
    assert r_ref.returncode == 0, r_ref.stderr
    ref = json.loads(r_ref.stdout)
    text = (deck(extra="*EQUATION\n" + eq_sup + eq_rem)
            .replace("*BOUNDARY\n" + BC, "")
            .replace("*ELEMENT", "11, 0.5, 0.5, 0.5\n*ELEMENT", 1)
            .replace("6, 3, 1\n9, 3, 1\n10, 3, 1", "11, 3, 3"))
    for method in ("pmg", "amg"):
        r, _ = run(text, "--method", method, "--tol", "1e-12", "--maxiter", "200")
        assert r.returncode == 0, r.stderr
        j = json.loads(r.stdout)
        assert j["equations"] == "rigid-mode equations", j["equations"]
        assert abs(j["u_max"][0] - ref["u_max"][0]) <= 1e-8 * ref["u_max"][0]
        assert abs(j["vm_peak_per_step"][0] - ref["vm_peak_per_step"][0]) <= 1e-7 * ref["vm_peak_per_step"][0]


def test_rigid_face_moves_the_same_in_any_direction():
    # A bar with a rigid end face, written as *EQUATION with nine digits: turned about y, it moves as before, only turned.
    # The rows of the face depend on each other, and what their rounding leaves of a turn must never be divided by.
    # The reference point lies beside the middle of the face, on a line of nodes: these leave one turn open.
    import math
    xyz, el = bar(8, 4); N = len(xyz); held = [i for i, p in enumerate(xyz, 1) if p[0] == 0]
    end = [i for i, p in enumerate(xyz, 1) if p[0] == 8]
    lines = lambda rows: "\n".join(", ".join(f"{v:.9g}" if isinstance(v, float) else str(v) for v in r) for r in rows) + "\n"
    def moved(angle):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle)); turn = lambda v: [c * v[0] + s * v[2], float(v[1]), c * v[2] - s * v[0]]
        X = [turn(p) for p in xyz + [(8, 2.3, 2)]]; eq = ""; force, moment = turn((50, 100, 30)), turn((200, 300, 100))
        for i in end:
            r = [a - b for a, b in zip(X[i - 1], X[N])]
            for d in range(3):
                a, b = (d + 1) % 3, (d + 2) % 3  # u = U + R x r
                t = [(i, d, 1.0), (N + 1, d, -1.0), (N + 2, a, -r[b]), (N + 2, b, r[a])]; t = [x for x in t if x[2]]
                eq += f"{len(t)}\n" + ", ".join(f"{n}, {k + 1}, {v:.9g}" for n, k, v in t) + "\n"
        text = ("*NODE\n" + lines([i, *p] for i, p in enumerate(X + [X[N]], 1)) + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + lines([i, *e] for i, e in enumerate(el, 1)) + "*NSET, NSET=HELD\n" + lines([i] for i in held)
                + "*MATERIAL, NAME=MAT\n*ELASTIC\n200000, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n*EQUATION\n" + eq + "*BOUNDARY\nHELD, 1, 3\n*STEP\n*STATIC\n*CLOAD\n"
                + lines([N + 1, d + 1, force[d]] for d in range(3)) + lines([N + 2, d + 1, moment[d]] for d in range(3)) + "*NODE FILE\nU\n*END STEP\n")
        r, d = run(text, "--tol", "1e-10", "--maxiter", "2000", "--write-u", "@/u.f64")
        assert r.returncode == 0, r.stderr
        u = struct.unpack(f"<{3 * N + 6}d", open(os.path.join(d, "u.f64"), "rb").read())[:3 * N]
        return [v for i in range(0, 3 * N, 3) for v in (c * u[i] - s * u[i + 2], u[i + 1], c * u[i + 2] + s * u[i])]
    as_is = moved(0); size = max(map(abs, as_is))
    for angle in (10, 30, 77): assert max(abs(a - b) for a, b in zip(moved(angle), as_is)) < 1e-6 * size, angle


def test_warm_second_step_with_a_small_load_across():
    """A bar pulled with 1000 N, then the same with 0.7 N across: that bends its end by more than the pull stretches it, although it is 0.07 % of the load. The second step is no multiple of the first."""
    m = make_c3d10_block(20, 2, 2, 100.0, 5.0, 5.0); nodes, elems, nid = m["nodes_str"], m["elems_str"], m["nid"]
    face = lambda i: [nid(i, j, k) for j in range(5) for k in range(5)]
    step = lambda *loads: "*STEP\n*STATIC\n*CLOAD, OP=NEW\n" + "".join(f"END, {d}, {f / 25:.12g}\n" for d, f in loads) + "*NODE FILE\nU\n*END STEP\n"
    text = (f"*NODE\n{nodes}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{elems}*NSET, NSET=FIX\n{fmt_ids(face(0))}*NSET, NSET=END\n{fmt_ids(face(40))}"
            "*MATERIAL, NAME=M\n*ELASTIC\n200000, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=M\n*BOUNDARY\nFIX, 1, 3\n" + step((1, 1000)) + step((1, 1000), (3, 0.7)))
    p = os.path.join(tempfile.mkdtemp(prefix="fastsolve-test-"), "b.inp"); open(p, "w").write(text)
    cold, warm = [json.loads(r.stdout)["u_max"] for r in (run(text, "--method", "pmg", "--tol", "1e-8")[0], run(text, "--method", "pmg", "--tol", "1e-3", "--warm-deck", p)[0])]
    print(cold, warm)
    assert cold[1] > 1.1 * cold[0] and abs(warm[1] / cold[1] - 1) < 0.02, (cold, warm)


def test_warm_deck_has_its_own_supports():  # all supports are in the step; the first deck also holds the tip, which the second must not inherit
    bc = "*BOUNDARY\nBASE, 3, 3\n1, 1, 2\n2, 2\n"
    text = lambda more: deck().replace(bc, "").replace("*STATIC\n", "*STATIC\n" + bc + more)
    p = os.path.join(tempfile.mkdtemp(prefix="fastsolve-test-"), "b.inp"); open(p, "w").write(text(""))
    r = run(text("4, 1, 3\n"), "--tol", "1e-10", "--warm-deck", p)[0]
    assert r.returncode == 0, r.stderr
    assert abs(json.loads(r.stdout)["u_max"][0] - 0.006) < 1e-8, r.stdout


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"): v(); print("ok", k)
