"""Natural frequencies of a preloaded part: *STEP, PERTURBATION with *FREQUENCY after static steps (src/dynamics.cpp).
References: the beam formula with axial force and the rod on an end spring (Blevins, "Formulas for Natural Frequency and Mode Shape",
tables 8-8 and 8-16) and CalculiX."""
import json, math, os, re, subprocess, sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_app_decks as decks
from test_modal import CCX, fmt_ids, make_c3d10_block, run_ccx_modal, run_fastsolve

needs_ccx = pytest.mark.skipif(not os.path.exists(CCX), reason="ccx not found")
FACES = {1: (0, 1, 2), 2: (0, 1, 3), 3: (1, 2, 3), 4: (0, 2, 3)}  # corner nodes of the C3D10 faces S1..S4


def ccx_hz(deck):
    return ccx_table(run_ccx_modal(deck)[0])


def ccx_table(dat):
    """The frequencies of the *FREQUENCY step; with friction CalculiX's table has a column less."""
    s = open(dat, encoding="utf-8", errors="replace").read()
    s = s[s.index("E I G E N V A L U E"):].split("P A R T")[0]
    return [float(x[3] if len(x) > 4 else x[2]) for x in (l.split() for l in s.splitlines() if re.match(r" +\d+ ", l))]


def fs_hz(deck):
    r, _ = run_fastsolve(deck)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["freq_hz"]


def near(got, want, tol):
    assert len(got) >= len(want), (got, want)
    err = [abs(g / w - 1) for g, w in zip(got, want)]
    print("Hz", np.round(got, 3), np.round(want, 3), "worst %.2e" % max(err))
    assert max(err) <= tol, (got, want)


BEAM = make_c3d10_block(10, 1, 1, 200.0, 10.0, 10.0)


def beam(P, base="*STEP", freq="*STEP, PERTURBATION", n=6, load=None):
    end = BEAM["nset_face"]("xmax"); load = load or f"*CLOAD\nEND, 1, {P / len(end):.8g}\n"
    return (f"*NODE\n{BEAM['nodes_str']}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{BEAM['elems_str']}*NSET, NSET=FIX\n{fmt_ids(BEAM['nset_face']('xmin'))}"
            f"*NSET, NSET=END\n{fmt_ids(end)}*MATERIAL, NAME=S\n*ELASTIC\n200000.0, 0.3\n*DENSITY\n7.85e-9\n*SOLID SECTION, ELSET=EALL, MATERIAL=S\n"
            f"*BOUNDARY\nFIX, 1, 3\n{base}\n*STATIC\n{load}*NODE FILE\nU\n*END STEP\n"
            f"{freq}\n*FREQUENCY\n{n}\n*NODE FILE\nU\n*END STEP\n")


@needs_ccx
@pytest.mark.parametrize("P,base", [(50000.0, "*STEP"), (50000.0, "*STEP, NLGEOM"), (-8000.0, "*STEP")])
def test_cantilever_with_axial_load_matches_ccx(P, base):
    deck = beam(P, base)
    near(fs_hz(deck), ccx_hz(deck), 1e-4)


@needs_ccx
def test_without_perturbation_the_preload_is_left_out():
    deck = beam(50000.0, freq="*STEP")
    near(fs_hz(deck), ccx_hz(deck), 1e-4)


@needs_ccx
@pytest.mark.parametrize("base", ["*STEP", "*STEP, NLGEOM"])
def test_pressure_turns_with_the_surface(base):
    """3 MPa on the top of the cantilever: its load stiffness and the bending stress enter the modes."""
    top = set(BEAM["nset_face"]("zmax")); rows = ([int(x) for x in l.replace(",", " ").split()] for l in BEAM["elems_str"].strip().splitlines())
    faces = "".join(f"{v[0]}, P{s}, 3.0\n" for v in rows for s, c in FACES.items() if all(v[1 + k] in top for k in c))
    deck = beam(0, base, load="*DLOAD\n" + faces)
    near(fs_hz(deck), ccx_hz(deck), 1e-4)


@needs_ccx
def test_buckling_after_a_pressure():
    """50 MPa on the free end of the cantilever, half its buckling load, then a push that grows. The pressure turns with the end: does that count
    in CalculiX's buckling step as it does in its modes? The same preload as forces of fixed direction shows how much it makes."""
    from test_buckle import parse_dat_factors, run_ccx, run_fastsolve as fast_buckle
    end = set(BEAM["nset_face"]("xmax")); rows = ([int(x) for x in l.replace(",", " ").split()] for l in BEAM["elems_str"].strip().splitlines())
    faces = "".join(f"{v[0]}, P{s}, 50.0\n" for v in rows for s, c in FACES.items() if all(v[1 + k] in end for k in c)); assert faces
    grow = f"*STEP, PERTURBATION\n*BUCKLE\n2\n*CLOAD\nEND, 1, {-1 / len(end):.10g}\n*NODE FILE\nU\n*END STEP\n"; head = lambda d: d[:d.index("*STEP, PERTURBATION")] + grow
    def ours(d): r, _, res = fast_buckle(d); assert r.returncode == 0, r.stderr; return res["buckling_factors"]
    turning, fixed = head(beam(0, load="*DLOAD\n" + faces)), head(beam(-5000.0)); want = parse_dat_factors(run_ccx(turning)[1])[:2]
    print("forces of fixed direction", ours(fixed)); near(ours(turning), want, 1e-3)


SPIN = 600.0  # rad/s about z through the clamped end


@needs_ccx
def test_spinning_beam_matches_ccx():
    deck = beam(0, load=f"*DLOAD\nEALL, CENTRIF, {SPIN**2:g}, 0., 0., 0., 0., 0., 1.\n")
    near(fs_hz(deck), ccx_hz(deck), 1e-4)


def test_spin_softens_only_across_the_axis():
    """The first mode in the plane of rotation and the first one along the axis: w_in^2 = w_out^2 - spin^2 (same beam, square section)."""
    deck = beam(0, load=f"*DLOAD\nEALL, CENTRIF, {SPIN**2:g}, 0., 0., 0., 0., 0., 1.\n")
    a, b = fs_hz(deck)[:2]
    assert abs((b**2 - a**2) * (2 * math.pi / SPIN) ** 2 - 1) < 0.01, (a, b)


def test_above_the_buckling_load_is_an_error():
    with pytest.raises(AssertionError, match="buckling load"):
        fs_hz(beam(-15000.0))  # Euler load of the cantilever: pi^2 E I / (4 L^2) = 10281 N


@pytest.mark.parametrize("across", [1, 2])
@pytest.mark.parametrize("way", ["1", "2"])
def test_held_in_all_but_one_turn(way, across, monkeypatch):
    """Clamped along a line only, the beam swings about it. A pull along the beam or a spin holds it there: its modes are those of the iteration.
    A push across it does not, and that must be said. A factor in single precision alone does not see the free turn
    (two elements across: 332.7 Hz instead of 330.0)."""
    monkeypatch.setitem(globals(), "BEAM", make_c3d10_block(10, across, across, 200.0, 10.0, 10.0))
    line = [int(v[0]) for v in (l.split(",") for l in BEAM["nodes_str"].strip().splitlines()) if abs(float(v[1])) < 1e-9 and abs(float(v[3]) - 5.0) < 1e-6]
    end = BEAM["nset_face"]("xmax")
    hinge = lambda deck: re.sub(r"NSET=FIX\n[^*]*", "NSET=FIX\n" + fmt_ids(line), deck)
    monkeypatch.setenv("FS_MODAL_DIRECT", "0")
    want = fs_hz(hinge(beam(50000.0, n=4)))
    monkeypatch.setenv("FS_MODAL_DIRECT", way)
    near(fs_hz(hinge(beam(50000.0, n=4))), want, 1e-4)
    spin = f"*DLOAD\nEALL, CENTRIF, {SPIN**2:g}, 0., 0., 0., 0., 0., 1.\n"
    monkeypatch.setenv("FS_MODAL_DIRECT", "0")
    want = fs_hz(hinge(beam(0, load=spin, n=4)))
    monkeypatch.setenv("FS_MODAL_DIRECT", way)
    near(fs_hz(hinge(beam(0, load=spin, n=4))), want, 1e-3)
    with pytest.raises(AssertionError, match="not held"):
        fs_hz(hinge(beam(0, load=f"*CLOAD\nEND, 3, {50.0 / len(end):.8g}\n")))


def linear_beam(across, held, load, tied=None):
    """The *STATIC step alone; held: which nodes (x, y, z), load: the *CLOAD direction on the end face; tied: the nodes that
    *EQUATION rows set equal to a fixed node of no element."""
    b = make_c3d10_block(10, across, across, 200.0, 10.0, 10.0)
    n, e, face = b["nodes_str"], b["elems_str"], b["nset_face"]
    at = {int(v[0]): tuple(float(c) for c in v[1:4]) for v in (l.split(",") for l in n.strip().splitlines())}
    fix = "".join(f"{i}, {k}, {l}\n" for test, k, l in held for i, x in at.items() if test(*x))
    end = face("xmax")
    ties = ""
    if tied:
        ref = max(at) + 1
        n += f"{ref}, 0.0, 5.0, 5.0\n"
        fix += f"{ref}, 1, 3\n"
        ties = "".join(f"*EQUATION\n2\n{i}, {k}, 1.0, {ref}, {k}, -1.0\n" for i, x in at.items() if tied(*x) for k in (1, 2, 3))
    return (f"*NODE\n{n}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{e}*NSET, NSET=END\n{fmt_ids(end)}*MATERIAL, NAME=S\n*ELASTIC\n200000.0, 0.3\n"
            f"*SOLID SECTION, ELSET=EALL, MATERIAL=S\n{ties}*BOUNDARY\n{fix}*STEP\n*STATIC\n*CLOAD\nEND, {load}, {50.0 / len(end):.8g}\n*NODE FILE\nU\n*END STEP\n")


@pytest.mark.parametrize("direct", ["0", "1000000"])
@pytest.mark.parametrize("load", [3, 1])  # 3 turns the beam about the line; 1 pulls along it and does not
@pytest.mark.parametrize("across", [1, 2, 3])
def test_a_static_part_free_to_turn_is_refused(across, load, direct):
    """Held along one line only: the turn costs the factor a little rounding and no more, so the solve itself ends well. One more
    node held across it is enough."""
    line = lambda x, y, z: abs(x) < 1e-9 and abs(z - 5.0) < 1e-6
    r, _ = run_fastsolve(linear_beam(across, [(line, 1, 3)], load), env_extra={"FS_DIRECT_MAX": direct})
    assert r.returncode == 1 and "step 1: The part is not held: it can still turn about an axis along y through the point (0, 5, 5)" in r.stderr, (r.returncode, r.stdout[-300:], r.stderr)
    assert "Add a support, or a contact" in r.stderr and ("the load pushes it that way" in r.stderr) == (load == 3), r.stderr
    hook = lambda x, y, z: x > 199.9 and y < 1e-9 and z < 1e-9
    r, _ = run_fastsolve(linear_beam(across, [(line, 1, 3), (hook, 3, 3)], load), env_extra={"FS_DIRECT_MAX": direct})
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("direct", ["0", "1000000"])
def test_rows_to_a_fixed_node_hold_a_static_part(direct):
    """The supports reach the beam only through *EQUATION rows whose other node is fixed: the rows of a line leave the turn about it,
    those of the whole face hold everything, with the answer of the face held directly."""
    line, face = lambda x, y, z: abs(x) < 1e-9 and abs(z - 5.0) < 1e-6, lambda x, y, z: abs(x) < 1e-9
    env = {"FS_DIRECT_MAX": direct}
    r, _ = run_fastsolve(linear_beam(2, [], 3, tied=line), env_extra=env)
    assert r.returncode == 1 and "The part is not held: it can still turn about an axis along y through the point (0, 5, 5)" in r.stderr, (r.returncode, r.stdout[-300:], r.stderr)
    (r, u), (s, v) = (run_fastsolve(d, "--tol", "1e-10", "--write-u", "@/u.bin", env_extra=env) for d in (linear_beam(2, [], 3, tied=face), linear_beam(2, [(face, 1, 3)], 3)))
    assert r.returncode == 0 and s.returncode == 0, (r.stderr, s.stderr)
    a, b = (abs(np.fromfile(os.path.join(d, "u.bin"))).max() for d in (u, v))
    assert abs(a / b - 1) < 1e-6, (a, b)


@needs_ccx
def test_held_by_the_mean_of_a_face_only():
    """The end is held by six equations (mean move and mean turn of the face, as a remote support that lets the face deform) and pulled:
    without the equations the part is free, and the search for its modes did not settle."""
    at = {int(v[0]): np.array([float(x) for x in v[1:]]) for v in (l.split(",") for l in BEAM["nodes_str"].splitlines())}; face = BEAM["nset_face"]("xmin"); c = np.mean([at[n] for n in face], axis=0)
    A = np.hstack([np.vstack([np.eye(3), np.cross(np.eye(3), at[n] - c).T / 10]) for n in face]); own = [] # 6 equations over the 3 dofs of each node
    for i in range(6): # each row gets a dof of its own, which no other row has
        A[i:] = A[i:][np.argsort(-abs(A[i:]).max(1))]; p = int(abs(A[i]).argmax()); own.append(p); A[i] /= A[i, p]
        for k in range(6):
            if k != i: A[k] -= A[k, p] * A[i]
    eqs = ""
    for i, p in enumerate(own):
        t = [p] + [int(j) for j in np.flatnonzero(abs(A[i]) > 1e-9) if j != p]; eqs += f"*EQUATION\n{len(t)}\n"
        eqs += "".join(", ".join(f"{face[j // 3]}, {j % 3 + 1}, {A[i, j]:.10g}" for j in t[k:k + 4]) + "\n" for k in range(0, len(t), 4))
    deck = beam(50000.0).replace("*BOUNDARY\nFIX, 1, 3\n", eqs); assert "FIX, 1" not in deck
    near(fs_hz(deck), ccx_hz(deck), 1e-3)


def test_moment_on_a_rigid_end_with_large_deflection():
    """A moment bends the beam by 10 degrees before the modes: their search met a stiffness that is not symmetric and did not settle. Reference: the same
    moment as two couples of forces of fixed direction, half on levers across the beam and half along it, whose stiffness has no such part.
    The forces stand square to their levers in the bent state (turn M L / (E I) of the 180 mm that bend): there the couples are the moment itself."""
    at = [[float(x) for x in l.split(",")] for l in BEAM["nodes_str"].splitlines()]; body = [int(v[0]) for v in at if v[1] > 179.9]; F = 7500.0
    pick = lambda ok: [int(v[0]) for v in at if v[1] > 179.9 and ok(v)]; put = lambda ids, d, f: "".join(f"{n}, {d}, {f / len(ids):.10g}\n" for n in ids)
    a = 20 * F * 180 / (200000 * 10**4 / 12); c, d = math.cos(a), math.sin(a); push = lambda ids, x, z: put(ids, 1, x) + put(ids, 3, z)
    forces = (push(pick(lambda v: v[1] > 199.9 and v[3] > 9.9), F * c, -F * d) + push(pick(lambda v: v[1] > 199.9 and v[3] < 0.1), -F * c, F * d)
              + push(pick(lambda v: v[1] > 199.9), -F / 2 * d, -F / 2 * c) + push(pick(lambda v: v[1] < 180.1), F / 2 * d, F / 2 * c))
    hz = lambda load: fs_hz(beam(0, "*STEP, NLGEOM, INC=100", load="*CLOAD\n" + load, n=4).replace("*NSET, NSET=END\n", f"*NODE\n9001, 200, 5, 5\n9002, 200, 5, 5\n*NSET, NSET=BODY\n{fmt_ids(body)}*RIGID BODY, NSET=BODY, REF NODE=9001, ROT NODE=9002\n*NSET, NSET=END\n"))
    near(hz(f"9002, 2, {20 * F}\n"), hz(forces), 1e-3)


def test_a_run_that_does_not_settle_is_refused(tmp_path):
    """Exit code 3 with one sentence and no result file, so the app can turn to another solver. The tolerance is out of reach here."""
    (tmp_path / "job.inp").write_text(beam(50000.0), encoding="utf-8")
    job = {"format": 1, "deck": "job.inp", "result": "job.res", "analysis": "modal", "must": ["displacement", "eigenvalues", "mode_shape"], "want": [], "threads": 4}
    (tmp_path / "job.json").write_text(json.dumps(job))
    r = subprocess.run([decks.FAST, "--tol", "1e-30", "--job", "job.json"], cwd=tmp_path, capture_output=True, text=True)
    why = [l for l in r.stdout.splitlines() if l.startswith("@reason ")]
    assert r.returncode == 3 and len(why) == 1 and "did not settle" in why[0] and not (tmp_path / "job.res").exists(), (r.returncode, r.stdout, r.stderr)


def test_pinned_beam_formula():
    """f_n = n^2 pi / (2 L^2) sqrt(E I / m) sqrt(1 + P / (n^2 P_cr)), held on the mid lines of the end faces."""
    L, b, h, E, rho = 200.0, 5.0, 4.0, 200000.0, 7.85e-9
    m = make_c3d10_block(24, 1, 1, L, b, h)
    xyz = {int(p[0]): [float(v) for v in p[1:]] for p in (l.split(",") for l in m["nodes_str"].strip().splitlines())}
    mid = lambda x: [n for n, c in xyz.items() if abs(c[0] - x) < 1e-6 and abs(c[2] - h / 2) < 1e-6]
    ends = {x: m["nset_face"](f) for x, f in ((0.0, "xmin"), (L, "xmax"))}
    EI, mass = E * b * h ** 3 / 12, rho * b * h
    Pcr = math.pi ** 2 * EI / L ** 2
    for P in (-0.5 * Pcr, 0.8 * Pcr):
        deck = (f"*NODE\n{m['nodes_str']}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}*NSET, NSET=A\n{fmt_ids(mid(0.0))}*NSET, NSET=B\n{fmt_ids(mid(L))}"
                f"*NSET, NSET=E0\n{fmt_ids(ends[0.0])}*NSET, NSET=E1\n{fmt_ids(ends[L])}*NSET, NSET=NALL\n{fmt_ids(sorted(xyz))}"
                f"*MATERIAL, NAME=S\n*ELASTIC\n{E}, 0.0\n*DENSITY\n{rho}\n*SOLID SECTION, ELSET=EALL, MATERIAL=S\n"
                f"*BOUNDARY\nA, 1, 1\nA, 3, 3\nB, 3, 3\nNALL, 2, 2\n*STEP\n*STATIC\n*CLOAD\nE0, 1, {-P / len(ends[0.0]):.9g}\nE1, 1, {P / len(ends[L]):.9g}\n*END STEP\n"
                f"*STEP, PERTURBATION\n*FREQUENCY\n2\n*NODE FILE\nU\n*END STEP\n")
        near(fs_hz(deck), [n * n * math.pi / (2 * L * L) * math.sqrt(EI / mass) * math.sqrt(1 + P / (n * n * Pcr)) for n in (1, 2)], 0.01)


def block_on_contact(mu, sideways, F=0.0, K=100.0, d=0.1, ks=2000.0):
    """A block (20 mm cube, no Poisson effect) pressed 0.1 mm into a contact of K N/mm^3 on a rigid plate, free to move along z only, or
    sideways along x only: pushed by F there and held by springs of ks N/mm in all."""
    lo, up, off, eoff = make_c3d10_block(4, 3, 1, 40.0, 30.0, 10.0), make_c3d10_block(2, 2, 2, 20.0, 20.0, 20.0, origin=(10.7, 4.3, 10.0)), 10000, 5000
    rows = lambda m: [[int(x) for x in l.replace(",", " ").split()] for l in m["elems_str"].strip().splitlines()]
    ids = lambda m: [int(l.split(",")[0]) for l in m["nodes_str"].strip().splitlines()]
    un = "".join("%d,%s\n" % (int(l.split(",")[0]) + off, l.split(",", 1)[1]) for l in up["nodes_str"].strip().splitlines())
    ue = "".join(", ".join(map(str, [v[0] + eoff] + [x + off for x in v[1:]])) + "\n" for v in rows(up))
    faces = lambda m, side, d: [(v[0] + d, s) for v in rows(m) for s, c in FACES.items() if all(v[1 + k] in set(m["nset_face"](side)) for k in c)]
    surf = lambda f: "".join(f"{e}, S{s}\n" for e, s in f)
    xs = [i + off for i in up["nset_face"]("xmin")]
    deck = (f"*NODE\n{lo['nodes_str']}{un}*ELEMENT, TYPE=C3D10, ELSET=ELO\n{lo['elems_str']}*ELEMENT, TYPE=C3D10, ELSET=EUP\n{ue}"
            f"*NSET, NSET=PLATE\n{fmt_ids(ids(lo))}*NSET, NSET=BLOCK\n{fmt_ids([i + off for i in ids(up)])}"
            "*MATERIAL, NAME=S\n*ELASTIC\n200000.0, 0.0\n*DENSITY\n7.85e-9\n*SOLID SECTION, ELSET=ELO, MATERIAL=S\n*SOLID SECTION, ELSET=EUP, MATERIAL=S\n"
            f"*SURFACE, NAME=SL\n{surf(faces(up, 'zmin', eoff))}*SURFACE, NAME=MA\n{surf(faces(lo, 'zmax', 0))}"
            f"*SURFACE INTERACTION, NAME=SI\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n{K:g}, 0.01\n" + (f"*FRICTION\n{mu:g}, {K:g}\n" if mu else "")
            + "*CONTACT PAIR, INTERACTION=SI, TYPE=NODE TO SURFACE\nSL, MA\n")
    if sideways:
        deck += "*ELEMENT, TYPE=SPRING1, ELSET=SPR\n" + "".join(f"{90000 + k}, {n}\n" for k, n in enumerate(xs)) + f"*SPRING, ELSET=SPR\n1\n{ks / len(xs):.8e}\n"
    deck += "*BOUNDARY\nPLATE, 1, 3\nBLOCK, 2, 2\n" + ("" if sideways else "BLOCK, 1, 1\n") + "*STEP\n*STATIC\n0.25, 1.\n"
    if sideways: deck += f"*BOUNDARY\nBLOCK, 3, 3, {-d:g}\n*DLOAD\nEUP, GRAV, {F / (7.85e-9 * 8000):.8g}, 1., 0., 0.\n"
    else: deck += "*DLOAD\n" + "".join(f"{e}, P{s}, {K * d:g}\n" for e, s in faces(up, "zmax", eoff))
    return deck + "*NODE FILE\nU\n*END STEP\n*STEP, PERTURBATION\n*FREQUENCY\n1\n*NODE FILE\nU\n*END STEP\n"


@pytest.mark.parametrize("mu,sideways,F", [(0.0, 0, 0.0), (0.1, 0, 0.0), (0.0, 1, 200.0), (0.1, 1, 100.0), (0.1, 1, 1200.0)], ids=["normal", "normal-friction", "free", "holds", "slid"])
def test_contact_holds_as_a_spring(mu, sideways, F):
    """b L tan(b L) = k L / (S A), f = b c / (2 pi): a rod of stiffness S = E (or G, sideways) and wave speed c = sqrt(S / rho) on the end
    spring k = K_contact A. Sideways the friction holds with its stick slope, also after sliding in the preload (0.1 * 4000 N < 1200 N)."""
    L, A, S = 20.0, 400.0, 100000.0 if sideways else 200000.0
    r = ((2000.0 if sideways else 0.0) + (100.0 * A if mu or not sideways else 0.0)) * L / (S * A)
    lo, hi = 0.0, math.pi / 2
    for _ in range(60):
        x = (lo + hi) / 2
        lo, hi = (x, hi) if x * math.tan(x) < r else (lo, x)
    near(fs_hz(block_on_contact(mu, sideways, F)), [lo / L * math.sqrt(S / 7.85e-9) / (2 * math.pi)], 0.01)


@pytest.fixture(scope="module")
def app_parts(tmp_path_factory):
    """Decks of parts as the app writes them: two plates in contact without and with friction, bolted plates and a bolted lug that slides."""
    top = str(tmp_path_factory.mktemp("m")); names = ["contact", "contact_friction", "bolt_clamp", "bolt_lug", "distributed"]
    r = subprocess.run([decks.PIXI, "run", "--frozen", "python", os.path.join(decks.HERE, "app_decks.py"), top, *names], cwd=decks.APP, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return top


def app_part_hz(d, preload=True):
    p = os.path.join(d, "job.inp"); t = open(p, encoding="utf-8").read().rstrip() + f"\n*STEP{', PERTURBATION' * preload}\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n"
    if "*DENSITY" not in t: t = re.sub(r"(\*ELASTIC\n[^*]*)", r"\1*DENSITY\n7.85e-9\n", t)
    open(p, "w", encoding="utf-8", newline="\n").write(t)
    r = subprocess.run([decks.FAST, "job.inp"], cwd=d, capture_output=True, text=True); assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)["freq_hz"]


@needs_ccx
@pytest.mark.parametrize("preload", [False, True], ids=["plain", "preloaded"])
def test_part_on_ground_springs_matches_ccx(app_parts, preload):
    """A support with a stiffness as the app writes it (*ELEMENT, TYPE=SPRING1): it alone holds the part in one direction."""
    decks.edited(app_parts, "spring_support_only"); d = os.path.join(app_parts, "spring_support_only", "fea", "coarse")
    if not preload:
        p = os.path.join(d, "job.inp"); t = open(p).read(); open(p, "w").write(t[:t.index("*STEP")])
    got = app_part_hz(d, preload); decks.solve_ccx(d)
    near(got, ccx_table(os.path.join(d, "ref.dat")), 0.005)


@needs_ccx
@pytest.mark.parametrize("name", ["contact", "contact_friction", "bolt_clamp"])
def test_app_part_matches_ccx(app_parts, name):
    """Frequencies after all load steps of an app part, with its contacts, friction and locked bolts."""
    d = os.path.join(app_parts, name, "fea", "coarse"); got = app_part_hz(d); decks.solve_ccx(d)
    near(got, ccx_table(os.path.join(d, "ref.dat")), 0.005)


def test_app_part_that_slides(app_parts):
    """Contacts that slid in the preload hold when the modes start. No comparison: CalculiX gives them a part of that stiffness, which depends
    on the load increments (up to 1.9 % between two runs; MODAL.md)."""
    assert len(app_part_hz(os.path.join(app_parts, "bolt_lug", "fea", "coarse"))) == 6


def test_stiff_contact_springs_do_not_stall_the_modes():
    """A block pressed on a plate through contact and friction springs of 1e9 N/mm^3. The multigrid needed 883 iterations for one solve
    and the modes stood still after 406 ("did not converge"); now the factor of the stiffness takes its place. The block hardly moves on
    springs of 1e7 already, so the frequencies are at most 2 % higher and never lower."""
    from test_nonlinear import _make_two_contact_blocks

    def deck(spring):
        text = _make_two_contact_blocks(
            n1_div=(5, 4, 1), n2_div=(4, 2, 2), size1=(32.0, 24.0, 6.0), size2=(20.0, 10.0, 10.0), offset2=(6.0, 7.0), contact_type="NODE TO SURFACE",
            po_card=f"*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n{spring}\n*FRICTION\n0.25, {spring}\n", load_mode="force", E1=200000.0, E2=200000.0)
        head = text[:text.index("*STEP")].replace("TOP2, 1, 2\n", "").replace("200000.0, 0.3\n", "200000.0, 0.3\n*DENSITY\n7.85e-9\n")
        top = [int(n) for n in head.split("NSET=TOP2\n")[1].split("*")[0].replace(",", " ").split()]
        return (head + "*STEP, INC=200\n*STATIC\n1., 1., 0.003, 1.\n*CLOAD\n" + "".join(f"{n}, 3, {-2000 / len(top):.12g}\n" for n in top)
                + "*END STEP\n*STEP, PERTURBATION\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n")

    soft, stiff = fs_hz(deck("1e7")), fs_hz(deck("1e9"))
    ratio = np.array(stiff) / soft
    assert len(stiff) == 6 and 1.0 <= ratio.min() and ratio.max() < 1.02, (soft, stiff)
