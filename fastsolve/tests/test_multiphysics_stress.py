"""Hard mixtures against CalculiX, and on the graphics card against the processor.

- two bolts through two plates, one of them oblique (*TRANSFORM): friction, heat, yielding, large deflection, the load turned round;
- a rib tied to a pad that slides on a block: friction, nonlinear springs, a rigid top, materials that change with temperature;
- the pad pressed on and heated: near the middle friction has no direction of its own, and every iteration used to cut the faces anew;
- a held cube that is heated past yield with large deflection;
- heat that flows through a contact with friction while the parts yield;
- the same decks on the GPU program, with a count of what the card did.

CalculiX 2.24 breaks off with a memory error where heat flows through a contact with friction. There the temperatures of
fastsolve go to CalculiX as given ones, and the stresses are compared.

Run (under two minutes, most of it CalculiX):
    python -m pytest -q fastsolve/tests/test_multiphysics_stress.py
"""
import concurrent.futures
import functools
import json
import math
import os
import re
import subprocess
import tempfile

import numpy as np
import pytest

from test_app_decks import read_frd, read_res
from test_multiphysics import ALU, EXE, FACES, OCL, STEEL, T0, equation, plate, rows
from test_nonlinear import run_ccx
from test_path_solver import Box, cload, ids

RADII, HALF, THICK, HEAD = (5.5, 9.0, 13.5), 20.0, 6.0, 9.0
MIDS = {(int(p[0]), int(p[1])): 4 + k for k, p in enumerate("01 12 02 03 13 23".split())}
CARD = {"FS_NL_GPU": "1", "FS_NL_GPU_MIN": "0", "FS_NL_GPU_MIN_CONTACT": "0", "FS_NL_GPU_WAIT": "60", "FS_NL_DIRECT": "0", "FS_DIRECT_MAX": "0"}


# ---------------------------------------------------------------- both programs, and what differs

POOL = concurrent.futures.ThreadPoolExecutor(2)  # more CalculiX at once runs out of memory on 16 GB


@functools.lru_cache(None)
def started(deck):
    return POOL.submit(lambda: read_frd(run_ccx(deck)[0]))


def reference(deck):
    """CalculiX: {block: [(node numbers, values) of every result]}"""
    return started(deck).result()


@pytest.fixture(scope="module", autouse=True)
def calculix_ahead(request):
    """The long runs of CalculiX start at once, for the tests that were chosen."""
    chosen = {i.name for i in request.session.items}
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OMP_NUM_THREADS", "2")  # more hardly help at this size
        for test, cases, case in (("test_two_bolts_one_oblique", BOLTS, bolt_case), ("test_tie_contact_springs_and_heat", RIBS, rib_case)):
            for k in cases:
                if f"{test}[{k}]" in chosen:
                    started(case(k)[0])
        yield
        POOL.shutdown(cancel_futures=True)


def run(deck, exe=EXE, env=None, must=("displacement", "stress"), **job):
    """(return code, results or None, the log)"""
    d = tempfile.mkdtemp(prefix="fastsolve-ms-")
    with open(os.path.join(d, "job.inp"), "w") as f:
        f.write(deck)
    with open(os.path.join(d, "job.json"), "w") as f:
        json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "must": list(must), "want": ["reactions", "plastic_strain", "contact_pressure", "contact_force"], "threads": 4, **job}, f)
    r = subprocess.run([os.path.abspath(exe), *(["--backend", "ocl"] if exe == OCL else []), "--tol", "1e-8", "--job", "job.json"], cwd=d,
                       env={**os.environ, "FS_NL_TRACE": "1", **(env or {})}, capture_output=True, text=True)
    out = os.path.join(d, "job.res")
    return r.returncode, read_res(out) if os.path.exists(out) else None, r.stdout + r.stderr


@functools.lru_cache(None)
def solved(deck):
    rc, res, log = run(deck)
    assert rc == 0, log[-3000:]
    return res


def mises(s):
    return np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) + 3 * (s[:, 3:] ** 2).sum(1))


def against_calculix(deck, nodes):
    """Per step the differences at these nodes, and the reactions of both."""
    F, R, out = reference(deck), solved(deck), []
    for i in range(deck.count("*END STEP")):
        def pick(block, name):
            ids, v = F[block][i]
            v, ids = v[np.isin(ids, nodes)], ids[np.isin(ids, nodes)]
            return v, np.array([np.atleast_1d(R[name, i + 1, 0][n]) for n in ids.tolist()])
        (u, u1), (s, s1), (pe, pe1) = pick("DISP", "displacement"), pick("STRESS", "stress"), pick("PE", "plastic_strain")
        v, v1 = mises(s), mises(s1)
        rf = dict(zip(F["FORC"][i][0].tolist(), F["FORC"][i][1]))
        out.append(dict(u=np.abs(u1 - u).max() / np.abs(u).max(), vm_peak=abs(v1.max() - v.max()) / v.max(), vm_max=np.abs(v1 - v).max() / v.max(), vm_rms=np.sqrt(np.mean((v1 - v) ** 2)) / v.max(),
                        pe_diff=np.abs(pe1 - pe).max(), pe=(pe.max(), pe1.max()), rf=(rf, R["reactions", i + 1, 0])))
    return out


def card_solves(log):  # linear solves done on the card
    return len(re.findall(r"\[G\] (?:cg|gmres) float\d+: \d+ iterations", log))


def on_the_card(deck, **job):
    """The results of the GPU program with the card forced; skips without a card."""
    if not os.path.exists(OCL):
        pytest.skip("fastsolve_ocl is not built")
    rc, res, log = run(deck, OCL, CARD, **job)
    if "no OpenCL GPU" in log:
        pytest.skip("no OpenCL GPU")
    assert rc == 0, log[-3000:]
    assert "no GPU solver" not in log, log[-3000:]  # its kernels must compile
    return res, card_solves(log), log


def card_difference(cpu, gpu):
    assert set(cpu) == set(gpu)
    out = {}
    for name, *at in cpu:
        if name in ("displacement", "stress", "plastic_strain", "temperature"):
            a, b = (np.array([r[(name, *at)][n] for n in cpu[(name, *at)]]) for r in (cpu, gpu))
            out[name] = max(out.get(name, 0.0), np.abs(a - b).max() / max(np.abs(a).max(), 1e-30))
    return out


# ---------------------------------------------------------------- two plates, two bolts

def tile(around, start, z0, n0, e0, tilt, shrink):
    """Half of a plate: a square with a hole about (-HALF, 0), its side at x = 0. tilt: (x, y) per z, the way the axis of the hole
    leans about z = THICK. shrink: the three free sides move in by this share."""
    X, E = plate(around, start, RADII, 2, z0, n0, e0, HALF)
    def place(p):
        r = math.hypot(p[0], p[1])
        s = min(max((r - HEAD) / (HALF * r / max(abs(p[0]), abs(p[1])) - HEAD), 0.0), 1.0)  # 0 about the bolt, 1 at the sides
        lean = (p[2] - THICK) * (1 - s)
        return np.array([p[0] * (1 - shrink * s * (p[0] < 0)) + lean * tilt[0] - HALF, p[1] * (1 - shrink * s) + lean * tilt[1], p[2]])
    Y = {n: place(X[n]) for c in E.values() for n in c[:4]}
    for c in E.values():
        for (a, b), m in MIDS.items():
            Y[c[m]] = (Y[c[a]] + Y[c[b]]) / 2
    return Y, E


def two_tiles(around, start, z0, n0, e0, tilt, shrink):
    """The plate over both bolts; the second half is the mirror image of the first but for the tilt."""
    X, E = tile(around, start, z0, n0, e0, (0.0, 0.0), shrink)
    Y, G = tile(around, start, z0, n0, e0, (-tilt[0], tilt[1]), shrink)
    at = {tuple(np.round(x, 6) + 0.0): n for n, x in X.items() if abs(x[0]) < 1e-9}
    new = {n: at.get(tuple(np.round(x, 6) + 0.0), n + 5000) for n, x in Y.items()}
    assert sum(k < n0 + 5000 for k in new.values()) == len(at)
    X.update({new[n]: x * (-1, 1, 1) for n, x in Y.items() if new[n] >= n0 + 5000})
    E.update({e + 5000: [new[c[k]] for k in (0, 2, 1, 3, 6, 5, 4, 7, 9, 8)] for e, c in G.items()})
    return X, E


def side(X, E, z):  # (element, face, corners, midsides) in the plane z
    return [(e, f + 1, [c[k] for k in q], [c[MIDS[tuple(sorted((q[a], q[b])))]] for a, b in ((0, 1), (1, 2), (0, 2))])
            for e, c in E.items() for f, q in enumerate(FACES) if all(abs(X[c[k]][2] - z) < 1e-9 for k in q)]


def seat(X, E, z, centre):
    """Weights of the midside nodes under a bolt head: their mean displacement is that of the head."""
    w = {}
    for _, _, corners, mids in side(X, E, z):
        p = [X[n] for n in corners]
        if all(np.hypot(*(x[:2] - centre)) < HEAD + 1e-6 for x in p):
            for n in mids:
                w[n] = w.get(n, 0.0) + np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
    total = sum(w.values())
    assert np.allclose(sum(a / total * X[n] for n, a in w.items())[:2], centre)
    return {n: a / total for n, a in w.items()}


TILT = (math.tan(math.radians(12)), math.tan(math.radians(5)))
PRELOADS = (20000.0, 15000.0)


def two_bolts(contact, dt, loads, mu=0.2, inc=400):
    """dt: increment of every step. loads: per step after the preload ((heat of the steel, of the aluminium), (force on the far side of the upper plate))."""
    Xl, El = two_tiles(12, 15.0, 0.0, 0, 0, TILT, 0.0)
    Xu, Eu = two_tiles(16, 0.0, THICK, 10000, 10000, TILT, 0.05)
    X = {**Xl, **Xu}
    held = [n for n, x in Xl.items() if abs(x[0] + 2 * HALF) < 1e-9]
    pulled = [n for n, x in Xu.items() if abs(x[0] - max(y[0] for y in Xu.values())) < 1e-9]
    t = "*NODE\n" + "".join(f"{n}, {x[0]:.12g}, {x[1]:.12g}, {x[2]:.12g}\n" for n, x in X.items())
    eq = springs = ends = ""
    for b, tilt in enumerate(((0.0, 0.0), TILT)):
        mid = np.array([HALF * (2 * b - 1), 0.0])
        top, low = (np.array([*(mid + dz * np.array(tilt)), THICK + dz]) for dz in (THICK, -THICK))
        H, T, C, P = (20001 + 10 * b + k for k in range(4))
        t += "".join(f"{n}, {x[0]:.12g}, {x[1]:.12g}, {x[2]:.12g}\n" for n, x in ((H, top), (T, low), (C, top), (P, top)))
        axis = (top - low) / np.linalg.norm(top - low)
        if b:  # the first local direction of P is the axis of the bolt
            y = np.cross([0.0, 0.0, 1.0], axis)
            y /= np.linalg.norm(y)
            Q = np.array([axis, y, np.cross(axis, y)])
            ends += f"*NSET, NSET=NP{b}\n{P}\n*TRANSFORM, NSET=NP{b}, TYPE=R\n" + ", ".join(f"{v:.15g}" for v in [*Q[0], *Q[1]]) + "\n"
        else:
            Q = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        for d in (1, 2, 3):
            for ref, part, z, c in ((H, (Xu, Eu), 2 * THICK, top), (T, (Xl, El), 0.0, low)):
                eq += equation([(ref, d, -1.0), *((n, d, a) for n, a in seat(*part, z, c[:2]).items())])
            eq += equation([(C, d, 1.0), (H, d, -1.0), *((P, k + 1, -Q[k][d - 1]) for k in range(3) if abs(Q[k][d - 1]) > 1e-14)])
        k = 200000.0 * math.pi / 4 * 9.0 ** 2 / np.linalg.norm(top - low)
        springs += f"*ELEMENT, TYPE=SPRINGA, ELSET=BOLT{b}\n{30001 + b}, {C}, {T}\n*SPRING, ELSET=BOLT{b}\n\n{k:.8e}\n"
    for name, E in (("LOWER", El), ("UPPER", Eu)):
        t += f"*ELEMENT, TYPE=C3D10, ELSET={name}\n" + "".join(f"{e}, {', '.join(map(str, c))}\n" for e, c in E.items())
    ref = [20001 + 10 * b + k for b in (0, 1) for k in range(4)]
    for name, nodes in (("HELD", held), ("PULLED", pulled), ("NLOWER", Xl), ("NUPPER", Xu), ("ALL", [*X, *ref]), ("PRE", ref[3::4])):
        t += f"*NSET, NSET={name}\n" + rows(nodes)
    for (name, E, nu, alpha, curve), part in ((STEEL, "LOWER"), (ALU, "UPPER")):
        t += f"*MATERIAL, NAME={name}\n*ELASTIC\n{E}, {nu}\n*EXPANSION, ZERO={T0}\n{alpha}\n*PLASTIC\n" + "".join(f"{s}, {e}\n" for s, e in curve) + f"*SOLID SECTION, ELSET={part}, MATERIAL={name}\n"
    t += springs + ends + eq
    t += "*SURFACE, NAME=S, TYPE=ELEMENT\n" + "".join(f"{e}, S{f}\n" for e, f, *_ in side(Xu, Eu, THICK))
    t += "*SURFACE, NAME=M, TYPE=ELEMENT\n" + "".join(f"{e}, S{f}\n" for e, f, *_ in side(Xl, El, THICK))
    t += f"*SURFACE INTERACTION, NAME=SI\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n2e5\n*FRICTION\n{mu}, 2e4\n*CONTACT PAIR, INTERACTION=SI, TYPE={contact} TO SURFACE\nS, M\n"
    t += f"*BOUNDARY\nHELD, 1, 3\nPRE, 2, 3\n*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL, {T0}\n"
    for i, s in enumerate([None, *loads]):
        t += f"*STEP, INC={inc}, NLGEOM\n*STATIC\n{dt[i]}, 1., 1e-5, {dt[i]}\n"
        if s is None:
            t += "*CLOAD, OP=NEW\n" + "".join(f"{p}, 1, {f}\n" for p, f in zip(ref[3::4], PRELOADS))
        else:
            t += "*BOUNDARY, FIXED\nPRE, 1, 1\n" * (i == 1) + f"*TEMPERATURE\nNLOWER, {T0 + s[0][0]}\nNUPPER, {T0 + s[0][1]}\n"
            t += "*CLOAD, OP=NEW\n" + "".join(f"PULLED, {d + 1}, {f / len(pulled):.9g}\n" for d, f in enumerate(s[1]))
        t += "*NODE FILE, FREQUENCY=1000\nU, RF\n*EL FILE, FREQUENCY=1000\nS, PEEQ\n*END STEP\n"
    return t, dict(solid=list(X), held=held, pulled=pulled, bolts=(ref[2], ref[6]))


LOADS = (((60, 110), (3000.0, 900.0, -300.0)), ((0, 0), (-2000.0, -500.0, 150.0)))


# ---------------------------------------------------------------- a rib tied to a pad that slides on a block, with springs

RIB_MATERIALS = (  # name, (E, nu, T), (expansion, T), hardening, (stress, plastic strain, T)
    ("BLOCK", ((210000, 0.28, 20), (180000, 0.32, 220)), ((1.1e-5, 20), (1.4e-5, 220)), "KINEMATIC", ((180, 0, 20), (330, 0.05, 20), (140, 0, 220), (250, 0.05, 220))),
    ("PAD", ((70000, 0.33, 20), (58000, 0.35, 220)), ((2.3e-5, 20),), "ISOTROPIC", ((110, 0, 20), (180, 0.05, 20), (70, 0, 220), (120, 0.05, 220))),
    ("RIB", ((200000, 0.3, 20),), ((1.6e-5, 20),), "KINEMATIC", ((200, 0, 20), (320, 0.05, 20))),
)


def material(name, elastic, expansion, hardening, curve):
    """Without an expansion: at 20 degrees only."""
    if not expansion:
        return f"*MATERIAL, NAME={name}\n*ELASTIC\n{elastic[0][0]}, {elastic[0][1]}\n*PLASTIC\n" + "".join(f"{s}, {e}\n" for s, e, T in curve if T == 20)
    if hardening == "KINEMATIC":  # CalculiX is wrong for kinematic hardening on the isotropic card (test_materials.py)
        G = [E / (2 * (1 + nu)) for E, nu, _ in elastic]
        card = "*ELASTIC, TYPE=ENGINEERING CONSTANTS\n" + "".join(f"{E}, {E}, {E}, {nu}, {nu}, {nu}, {g:.10g}, {g:.10g}\n{g:.10g}, {T}\n" for (E, nu, T), g in zip(elastic, G))
    else:
        card = "*ELASTIC\n" + "".join(f"{E}, {nu}, {T}\n" for E, nu, T in elastic)
    return (f"*MATERIAL, NAME={name}\n{card}*EXPANSION, ZERO=20\n" + "".join(f"{a}, {T}\n" for a, T in expansion)
            + f"*PLASTIC, HARDENING={hardening}\n" + "".join(f"{s}, {e}, {T}\n" for s, e, T in curve))


HEAT = "*CONDUCTIVITY\n50, 20\n38, 220\n*SPECIFIC HEAT\n4.8e8\n*DENSITY\n7.85e-9\n"
TIMES = (1.0, 3.0, 5.0, 10.0, 15.0, 20.0, 25.0, 27.0, 30.0, 35.0, 40.0, 50.0, 60.0)


def heat_step(top, mids, side_load, flow, press):
    """Pressed, heated from the top and pushed sideways at once: CalculiX breaks off in the second coupled step of a contact with friction."""
    out = "*NODE FILE{0}\nU, NT, RF\n*EL FILE{0}\nS, PEEQ\n*END STEP\n"
    t = "*NSET, NSET=HOT\n" + ids(top.nodes(2, 1))
    if flow == "timed":
        t += "*AMPLITUDE, NAME=WARM\n0, 20, 25, 190, 60, 50\n*AMPLITUDE, NAME=PUSH\n0, 0, 5, 1, 60, 1\n*AMPLITUDE, NAME=TURN\n0, 0, 5, 0, 25, 1, 60, -1\n"
        t += "*TIME POINTS, NAME=TP\n" + "".join(f"{x}\n" for x in TIMES) + "*STEP, INC=4000\n*UNCOUPLED TEMPERATURE-DISPLACEMENT\n0.5, 60., 1e-5, 0.5\n"
        t += "*BOUNDARY\nFIX, 11, 11, 20\n*BOUNDARY, AMPLITUDE=WARM\nHOT, 11, 11, 1\n"
        t += cload(mids, (None, None, -press)).replace("*CLOAD", "*CLOAD, AMPLITUDE=PUSH")
        return t + cload(mids, (side_load, -0.3 * side_load, None)).replace("*CLOAD", "*CLOAD, AMPLITUDE=TURN") + out.format(", TIME POINTS=TP")
    t += "*STEP, INC=400\n*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE\n0.05, 1., 1e-5, 0.05\n*BOUNDARY\nFIX, 11, 11, 20\nHOT, 11, 11, 190\n"
    return t + cload(mids, (side_load, -0.3 * side_load, -press)) + out.format(", FREQUENCY=1000")


RIB_STEPS = ((14000.0, 0.0, (20, 20, 20)), (14000.0, 1500.0, (60, 150, 190)), (11000.0, -1500.0, (25, 30, 30)))


def rib_on_pad(contact, dt, nlgeom, springs=True, tie=True, rigid=False, side_load=1500.0, flow=None, press=30000.0, stiffness=2e5, cold=False, steps=RIB_STEPS):
    """Pressed on; heated and pushed sideways; cooled and pushed back. rigid: the top of the rib is rigid and turned by a moment.
    flow: None: the temperatures are given; "steady", "timed": one step, the heat flows from the top through the contact to the foot.
    cold: no temperatures at all, which leaves the elements to the card.
    steps: per step (force down, force sideways, temperatures of block, pad and rib).
    Returns the deck and the nodes of the solids, without the ends of the springs: CalculiX takes a stress of 0 from the
    spring into the mean of the node."""
    block = Box((6, 5, 2), (40.0, 32.0, 10.0))
    pad = Box((4, 4, 2), (22.0, 18.0, 6.0), (9.0, 7.0, 10.0), None, len(block.xyz), len(block.conn))
    boxes = [block, pad]
    if tie:
        boxes.append(Box((5, 2, 3), (18.0, 6.0, 10.0), (11.0, 13.0, 16.0), None, pad.node0 + len(pad.xyz), pad.elem0 + len(pad.conn)))
    top = boxes[-1]
    n0 = top.node0 + len(top.xyz)
    t = "*NODE\n" + "".join(f"{b.node0 + i + 1}, {x:.12g}, {y:.12g}, {z:.12g}\n" for b in boxes for i, (x, y, z) in enumerate(b.xyz.tolist()))
    for name, b in zip(("BLOCK", "PAD", "RIB"), boxes):
        t += f"*ELEMENT, TYPE=C3D10, ELSET={name}\n" + "".join(f"{b.elem0 + i + 1}, " + ", ".join(map(str, c)) + "\n" for i, c in enumerate((b.conn + b.node0 + 1).tolist()))
        t += f"*NSET, NSET=N{name}\n{b.node0 + 1}\n" + ids(range(b.node0 + 1, b.node0 + len(b.xyz)))
    for name, card in (("S", pad.faces(2, 0)), ("M", block.faces(2, 1)), ("TM", pad.faces(2, 1)), *([("TS", top.faces(2, 0))] if tie else [])):
        t += f"*SURFACE, NAME={name}, TYPE=ELEMENT\n" + card[0]
    t += "*NSET, NSET=FIX\n" + ids(block.nodes(2, 0))
    held, ends = "FIX, 1, 3\n", []
    if springs:  # an oblique one to the ground, one between the parts, one to the ground, all but the last with a table
        near = lambda b, p: b.node0 + 1 + int(np.argmin(((b.xyz - p) ** 2).sum(1)))
        g = n0 + 1
        t += f"*NODE\n{g}, -5, 16, 40\n"
        ends = [(g, near(top, (11, 16, 26 if tie else 16))), (near(pad, (9, 16, 13)), near(block, (0, 16, 10))), (near(pad, (31, 16, 13)),)]
        n0 += 1
        for i, (kind, e) in enumerate(zip(("SPRINGA", "SPRING2", "SPRING1"), ends)):
            t += f"*ELEMENT, TYPE={kind}, ELSET=SP{i}\n{900001 + i}, " + ", ".join(map(str, e)) + "\n"
        t += "*SPRING, ELSET=SP0, NONLINEAR\n\n-900.0, -0.3\n0.0, 0.0\n400.0, 0.05\n900.0, 0.3\n*SPRING, ELSET=SP1, NONLINEAR\n1, 1\n-1500.0, -0.3\n0.0, 0.0\n500.0, 0.1\n*SPRING, ELSET=SP2\n1\n3000.0\n"
        held += f"{g}, 1, 3\n"
    if rigid:
        t += f"*NODE\n{n0 + 1}, 20, 16, 26\n{n0 + 2}, 20, 16, 26\n*NSET, NSET=TOP\n" + ids(top.nodes(2, 1)) + f"*RIGID BODY, NSET=TOP, REF NODE={n0 + 1}, ROT NODE={n0 + 2}\n"
    t += "".join(material(*m[:2], () if cold else m[2], "ISOTROPIC" if flow else m[3], m[4]) + HEAT * bool(flow) for m in RIB_MATERIALS[:len(boxes)]) + "".join(f"*SOLID SECTION, ELSET={n}, MATERIAL={n}\n" for n, _ in zip(("BLOCK", "PAD", "RIB"), boxes))
    t += "*TIE, NAME=T1, POSITION TOLERANCE=0.1\nTS, TM\n" * tie
    t += f"*SURFACE INTERACTION, NAME=SI\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n{stiffness}\n*FRICTION\n0.25, 2e4\n{'*GAP CONDUCTANCE' + chr(10) + '0.5' + chr(10) if flow else ''}*CONTACT PAIR, INTERACTION=SI, TYPE={contact} TO SURFACE\nS, M\n"
    t += "*NSET, NSET=NALL\n" + "".join(f"N{n}\n" for n, _ in zip(("BLOCK", "PAD", "RIB"), boxes)) + "".join(f"{n}\n" for n in (*([g] if springs else []), *([n0 + 1, n0 + 2] if rigid else []))) + f"*BOUNDARY\n{held}*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20\n"
    face, solid = top.faces(2, 1), sorted(set(range(1, top.node0 + len(top.xyz) + 1)) - {n for e in ends for n in e})
    if flow:
        return t + heat_step(top, face[1], side_load, flow, press), solid
    for i, (down, across, heat) in enumerate(steps):
        t += "*STEP, INC=400" + ", NLGEOM" * nlgeom + f"\n*STATIC\n{dt[i]}, 1., 1e-5, {dt[i]}\n"
        if not cold:
            t += "*TEMPERATURE\n" + "".join(f"N{n}, {v}\n" for (n, _), v in zip(zip(("BLOCK", "PAD", "RIB"), boxes), heat))
        if rigid:
            t += f"*CLOAD, OP=NEW\n{n0 + 1}, 1, {across}\n{n0 + 1}, 2, {-0.3 * across}\n{n0 + 1}, 3, {-down}\n{n0 + 2}, 2, {4 * across}\n{n0 + 2}, 3, {3 * across}\n"
        else:
            t += cload(face[1], (across, -0.3 * across, -down)).replace("*CLOAD", "*CLOAD, OP=NEW")
        t += "*NODE FILE, FREQUENCY=1000\nU, RF\n*EL FILE, FREQUENCY=1000\nS, PEEQ\n*END STEP\n"
    return t, solid


# ---------------------------------------------------------------- the tests

def close(steps, u, peak, rms=5e-3, pe=1e-3):
    for i, s in enumerate(steps):
        print(i + 1, {k: np.round(v, 6).tolist() for k, v in s.items() if k != "rf"})
    for s in steps:
        assert s["u"] < u and s["vm_peak"] < peak and s["vm_rms"] < rms and s["pe_diff"] < pe, {k: v for k, v in s.items() if k != "rf"}


def increments(log):  # of every step
    return json.loads(re.search(r'"increments_per_step": (\[.*?\])', log)[1])


@functools.lru_cache(None)
def heated(contact, flow):
    """The deck of heat through the contact, how it is run, and the results of the processor."""
    deck, _ = rib_on_pad(contact, None, 0, springs=False, tie=False, flow=flow, side_load=4000.0, stiffness=5e3)
    job = dict(must=("displacement", "stress", "temperature"), **(dict(steps=1, times=len(TIMES)) if flow == "timed" else {}))
    rc, res, log = run(deck, **job)
    assert rc == 0, log[-3000:]
    return deck, job, res


RIB_DT = (0.5, 0.25, 0.25)
COLD = dict(springs=False, tie=False, cold=True)  # one temperature and isotropic hardening: the elements go to the card too


def pushed(down, across):
    return dict(COLD, steps=tuple((f, s, (20, 20, 20)) for f, s in ((down, 0.0), (down, across), (0.8 * down, -across))))


ON_THE_CARD = {  # contact, large deflection, options, the least plastic strain
    "tie-springs-nlgeom": ("SURFACE", 1, dict(), 0.0),
    "node-springs-nlgeom": ("NODE", 1, dict(), 0.0),
    "contact-heat-nlgeom": ("SURFACE", 1, dict(springs=False, tie=False), 0.0),
    "elements-elastic-nlgeom": ("SURFACE", 1, COLD, 0.0),
    "elements-yield-nlgeom": ("SURFACE", 1, pushed(40000.0, 6000.0), 4e-3),
    "elements-yield-node": ("NODE", 0, pushed(40000.0, 6000.0), 4e-3),
    "elements-yield-surface": ("SURFACE", 0, pushed(48000.0, 8000.0), 3e-2),
}


@pytest.mark.parametrize("name", ON_THE_CARD)
def test_the_card_gives_the_result_of_the_processor(name):
    # Friction and yielding once followed the way of an increment on the processor only: 0.3 % between the two
    contact, nlgeom, options, yields = ON_THE_CARD[name]
    deck, _ = rib_on_pad(contact, RIB_DT, nlgeom, **options)
    gpu, solves, log = on_the_card(deck)
    worst = card_difference(solved(deck), gpu)
    print(solves, worst)
    assert solves >= 20 and "back to the host" not in log
    assert (" nodes each, at most " in log) == options.get("cold", False)  # the elements too
    assert max(np.max(list(v.values())) for k, v in gpu.items() if k[0] == "plastic_strain") >= yields
    assert max(worst.values()) < 1e-5, worst


@pytest.mark.parametrize("flow", ["steady", "timed"])
def test_the_card_with_heat_through_a_contact(flow):
    deck, job, cpu = heated("SURFACE", flow)
    gpu, solves, log = on_the_card(deck, **job)
    worst = card_difference(cpu, gpu)
    print(solves, worst)
    assert solves >= 20 and "back to the host" not in log
    assert set(worst) == {"temperature", "displacement", "stress", "plastic_strain"} and max(worst.values()) < 1e-5, worst


# ---------------------------------------------------------------- against CalculiX, which has been at work on the long ones meanwhile

def test_pressed_pad_that_grows_in_all_directions():
    # Ended at t = 0.77 after 400 increments
    deck, nodes = rib_on_pad("SURFACE", (0.5, 0.1), 0, springs=False, tie=False, stiffness=3e4, steps=((30000.0, 0.0, (20, 20)), (30000.0, 0.0, (40, 170))))
    close(against_calculix(deck, nodes), 2e-3, 2e-3)
    assert increments(run(deck)[2])[1] == 10


def test_heated_past_yield_with_large_deflection():
    # The volume that the heat adds was missing in the stress of the general plastic law: 1 % here
    b = Box((1, 1, 1), (10.0, 10.0, 10.0))
    t = "*NODE\n" + "".join(f"{i + 1}, {x}, {y}, {z}\n" for i, (x, y, z) in enumerate(b.xyz.tolist()))
    t += "*ELEMENT, TYPE=C3D10, ELSET=E\n" + "".join(f"{i + 1}, " + ", ".join(map(str, c)) + "\n" for i, c in enumerate((b.conn + 1).tolist()))
    t += material(*RIB_MATERIALS[1]) + "*SOLID SECTION, ELSET=E, MATERIAL=PAD\n*NSET, NSET=N\n" + ids(range(len(b.xyz))) + "*BOUNDARY\n"
    t += "".join(f"{n + 1}, {d + 1}, {d + 1}\n" for d, far in ((0, 0), (1, 0), (2, 0), (2, 1)) for n in b.nodes(d, far))
    t += "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nN, 20\n*STEP, INC=400, NLGEOM\n*STATIC\n0.02, 1., 1e-5, 0.02\n*TEMPERATURE\nN, 170\n"
    s, = against_calculix(t + "*NODE FILE, FREQUENCY=1000\nU, RF\n*EL FILE, FREQUENCY=1000\nS, PEEQ\n*END STEP\n", range(len(b.xyz) + 1))
    close([s], 1e-3, 1e-3)
    assert s["pe"][0] > 1e-3


def test_a_beam_among_solids_is_refused():
    # A result without the beam or the contact would look like an answer
    deck, _ = rib_on_pad("SURFACE", (0.5, 0.5, 0.5), 0, springs=False)
    a, b = deck.split("*SURFACE", 1)
    rc, res, log = run(f"{a}*ELEMENT, TYPE=B31, ELSET=BEAM\n900001, 1, 2\n*BEAM SECTION, ELSET=BEAM, MATERIAL=RIB, SECTION=RECT\n1., 1.\n0., 0., 1.\n*SURFACE{b}")
    assert rc == 3 and res is None, (rc, log[-500:])


def with_given_temperatures(deck, res, flow):
    """The deck of `heated` as plain steps from one result time to the next, the temperatures those of fastsolve."""
    head, step = re.sub(r"\*(?:CONDUCTIVITY|SPECIFIC HEAT|DENSITY|GAP CONDUCTANCE)\n(?:[\d.][^\n]*\n)+", "", deck).split("*STEP", 1)
    head = re.sub(r"\*TIME POINTS[^*]*", "", head).replace("*AMPLITUDE,", "*AMPLITUDE, TIME=TOTAL TIME,")
    loads, before = "".join(re.findall(r"\*CLOAD[^*]*", step)), 0.0
    for k, end in zip(sorted(k for k in res if k[0] == "temperature"), TIMES if flow == "timed" else (1.0,)):
        dt = (end - before) / (10 if flow == "timed" else 20)
        head += f"*STEP, INC=400\n*STATIC\n{dt}, {end - before}, 1e-5, {dt}\n*TEMPERATURE\n" + "".join(f"{n}, {np.ravel(v)[0]:.9g}\n" for n, v in res[k].items())
        head += loads + "*NODE FILE, FREQUENCY=1000\nU, RF\n*EL FILE, FREQUENCY=1000\nS, PEEQ\n*END STEP\n"
        before = end
    return head


@pytest.mark.parametrize("contact, flow", [("SURFACE", "steady"), ("NODE", "steady"), ("NODE", "timed")])
def test_heat_through_a_contact_with_friction_and_yielding(contact, flow):
    deck, _, res = heated(contact, flow)
    ref = reference(with_given_temperatures(deck, res, flow))
    times = sorted(k[1:] for k in res if k[0] == "displacement")
    assert len(times) == len(ref["DISP"])
    for i, at in enumerate(times):
        u, s, pe = ((v, np.array([np.atleast_1d(res[(name, *at)][n]) for n in nodes.tolist()])) for (nodes, v), name in
                    ((ref["DISP"][i], "displacement"), (ref["STRESS"][i], "stress"), (ref["PE"][i], "plastic_strain")))
        v, v1 = mises(s[0]), mises(s[1])
        err = np.abs(u[1] - u[0]).max() / np.abs(u[0]).max(), abs(v1.max() / v.max() - 1), np.sqrt(np.mean((v1 - v) ** 2)) / v.max(), np.abs(np.ravel(pe[1]) - np.ravel(pe[0])).max()
        print(at, np.round(err, 6))
        assert err[0] < 1e-2 and err[1] < 5e-3 and err[2] < 5e-3 and err[3] < 5e-4, (at, err)
    assert np.ravel(pe[0]).max() > 5e-3


BOLTS = {"SURFACE": ((0.5, 0.25, 0.1), 2e-2), "NODE": ((0.1, 0.1, 0.1), 1e-2)}  # increments, the limit on the displacements


def bolt_case(contact):
    return two_bolts(contact, BOLTS[contact][0], LOADS)


@pytest.mark.parametrize("contact", BOLTS)
def test_two_bolts_one_oblique(contact):
    (deck, at), u = bolt_case(contact), BOLTS[contact][1]
    steps = against_calculix(deck, at["solid"])
    close(steps, u, 1e-2)
    assert steps[1]["pe"][0] > 5e-3
    for s, load in zip(steps, [(0.0, 0.0, 0.0), *(x[1] for x in LOADS)]):
        ref, got = s["rf"]
        assert np.allclose(sum(np.array(got[n]) for n in at["held"]), -np.array(load), atol=0.01)
        for n, preload in zip(at["bolts"], PRELOADS):  # the force of the bolt on its head, in space
            assert np.linalg.norm(np.subtract(got[n], ref[n])) < 1e-2 * preload, (n, got[n], ref[n])


RIBS = {  # contact, large deflection, the limit on the displacements, options
    "surface-springs-rigid-nlgeom": ("SURFACE", True, 1e-2, dict(rigid=True, steps=RIB_STEPS[:2])),  # all three take CalculiX 40 s
    "node-springs": ("NODE", False, 2e-2, dict()),
    "surface-tie": ("SURFACE", False, 2e-2, dict(springs=False)),
}


def rib_case(name):
    contact, nlgeom, _, options = RIBS[name]
    return rib_on_pad(contact, (0.5, 0.1, 0.1), nlgeom, **options)


@pytest.mark.parametrize("name", RIBS)
def test_tie_contact_springs_and_heat(name):
    # The sweeps of the tie once counted as iterations of a hard increment: it was cut until the step ran out of increments
    deck, nodes = rib_case(name)
    close(against_calculix(deck, nodes), RIBS[name][2], 1e-2)
