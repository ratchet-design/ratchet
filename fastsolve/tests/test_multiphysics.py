"""Everything at once, against CalculiX: a preloaded bolt, contact with friction, thermal expansion and yielding, with small strains and
with large deflection, over up to three steps; the same decks on the GPU program and in the app's choice of the solver.

The joint: an aluminium plate on a steel plate (6 mm each, 38 x 38 on 40 x 40 mm, meshes that do not match), an M10 bolt through both, written as the
app writes it (app/connections.py, Conn.bolt). The steel plate is held at x = -20, the loads pull on the far
side of the aluminium plate. Its hole is 0.5 mm wider and its edge 1 mm further in than those of the steel plate. The flush joint has
both the same: there node to surface contact lets go of the nodes at the rim that lie more than 1e-3 sqrt(area) past the edge of the steel
plate, with large deflection the edge as it has moved (209 MPa where small strains, with the edge where it was, give 727).

Surface to surface contact is held to the 8e-3 of test_nonlinear.py: the gap comes with the mesh, 2.7e-3 in the clamped joint and 4.0e-4
with elements of half the size. Node to surface has no such gap and is held tighter. But it hangs on to a node by a small tension up to a
clearance of 1e-3 sqrt(area), the balance often holds with and without it, and in the hot step that tips a corner of the steel plate:
CalculiX with increments of 0.25 is 8e-2 (u) from CalculiX with 0.025, with 0.1 up to 3e-2, with 0.05 1.4e-3. So its increments are small.

Run:
    python -m pytest -q fastsolve/tests/test_multiphysics.py
"""
import functools
import json
import math
import os
import subprocess
import tempfile
import time

import numpy as np
import pytest

from app_decks import APP
from test_app_decks import read_frd, read_res
from test_nonlinear import EXE, HERE, run_ccx

OCL = os.path.join(HERE, "..", "ocl", "build", "fastsolve_ocl.exe" if os.name == "nt" else "fastsolve_ocl")
FACES = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))  # corners of S1 to S4
HOLE, HEAD, HALF, THICK = 5.5, 9.0, 20.0, 6.0  # radius of the hole and of the bolt head, half the width, thickness of one plate, mm
PRELOAD, D, E_BOLT, MU, K_CONTACT = 20000.0, 10.0, 200000.0, 0.2, 2e5
T0 = 20.0
STEEL = ("STEEL", 210000.0, 0.3, 1.2e-5, ((240.0, 0.0), (300.0, 0.02), (400.0, 0.15)))
ALU = ("ALU", 70000.0, 0.33, 2.3e-5, ((130.0, 0.0), (170.0, 0.02), (240.0, 0.15)))


def plate(around, start, radii, nz, z0, n0, e0, half=HALF):
    """A square plate with a round hole: rings of bricks, each cut into 5 C3D10. Returns ({node: xyz}, {element: 10 nodes})."""
    nr = len(radii)  # rings of bricks: the last one ends on the square
    def at(i, r, k):
        a = math.radians(start) + 2 * math.pi * i / around
        c = np.array([math.cos(a), math.sin(a)])
        return np.array([*(c * radii[r] if r < nr else c * half / abs(c).max()), z0 + THICK * k / nz])
    ids, nodes, elems = {}, {}, {}
    def node(p, q):  # a corner (p = q) or the middle of an edge
        key = (min(p, q), max(p, q))
        if key not in ids:
            ids[key] = n0 + len(ids) + 1
            nodes[ids[key]] = (at(*p) + at(*q)) / 2
        return ids[key]
    for i in range(around):
        for r in range(nr):
            for k in range(nz):
                j = (i + 1) % around
                v = [(i, r, k), (i, r + 1, k), (j, r + 1, k), (j, r, k), (i, r, k + 1), (i, r + 1, k + 1), (j, r + 1, k + 1), (j, r, k + 1)]
                even = ((0, 1, 2, 5), (0, 2, 3, 7), (0, 4, 5, 7), (2, 5, 6, 7), (0, 2, 5, 7))
                odd = ((0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6))
                for t in even if (i + r + k) % 2 == 0 else odd:
                    a, b, c, d = (v[x] for x in t)
                    if np.linalg.det([at(*x) - at(*a) for x in (b, c, d)]) < 0:
                        b, c = c, b
                    elems[e0 + len(elems) + 1] = [node(*x) for x in ((a, a), (b, b), (c, c), (d, d), (a, b), (b, c), (c, a), (a, d), (b, d), (c, d))]
    return nodes, elems


def rows(v, n=10):
    v = list(v)
    return "".join(", ".join(map(str, v[i:i + n])) + "\n" for i in range(0, len(v), n))


def faces(X, elems, z):  # (element, face number, its corners) of the faces in the plane z
    return [(e, f + 1, [c[k] for k in q]) for e, c in elems.items() for f, q in enumerate(FACES) if all(abs(X[c[k]][2] - z) < 1e-9 for k in q)]


def coupling(X, elems, z, axis_z):
    """The seat of the bolt as the app writes it: area weights of the midside nodes, and the mean displacement of the seat carried to its
    reference point by the mean turn. The seats are symmetric about the bolt, so the middle of the seat is the reference point."""
    w = {}
    for e, f, corners in faces(X, elems, z):
        if all(np.hypot(*X[n][:2]) < HEAD + 1e-6 for n in corners):
            p = [X[n] for n in corners]
            area = np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) / 2
            c, q = elems[e], FACES[f - 1]
            mids = {p: 4 + n for n, p in enumerate(((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)))}
            for a, b in ((0, 1), (1, 2), (0, 2)):
                n = c[mids[tuple(sorted((q[a], q[b])))]]
                w[n] = w.get(n, 0.0) + area / 3
    total = sum(w.values())
    w = {n: a / total for n, a in w.items()}
    middle = sum(a * X[n] for n, a in w.items())
    assert np.hypot(*middle[:2]) < 1e-9 and abs(middle[2] - axis_z) < 1e-9
    return w


def equation(terms):
    return f"*EQUATION\n{len(terms)}\n" + "".join(", ".join(f"{n}, {d}, {c:.9g}" for n, d, c in terms[i:i + 4]) + "\n" for i in range(0, len(terms), 4))


def joint(steps, nlgeom, yields=True, mu=MU, dt=0.25, contact="SURFACE", hole=HOLE + 0.5, half=HALF - 1):
    """The deck. steps: per step after the preload {"dT": (steel, aluminium), "F": (Fx, Fy, Fz)}. Returns (deck, {name: nodes})."""
    Xl, El = plate(12, 15.0, (HOLE, HEAD, 13.5), 2, 0.0, 0, 0)
    Xu, Eu = plate(16, 0.0, (hole, HEAD, 13.5), 2, THICK, 10000, 10000, half)
    X = {**Xl, **Xu}
    held = [n for n, x in Xl.items() if abs(x[0] + HALF) < 1e-9]
    pulled = [n for n, x in Xu.items() if abs(x[0] - half) < 1e-9]
    head, nut = coupling(Xu, Eu, 2 * THICK, 2 * THICK), coupling(Xl, El, 0.0, 0.0)
    H, T, C, P = 20001, 20002, 20003, 20004
    length = 2 * THICK
    k = E_BOLT * math.pi / 4 * (0.9 * D) ** 2 / length
    t = "*NODE\n" + "".join(f"{n}, {x[0]:.12g}, {x[1]:.12g}, {x[2]:.12g}\n" for n, x in X.items())
    t += "".join(f"{n}, 0, 0, {z}\n" for n, z in ((H, length), (T, 0), (C, length), (P, length)))
    for name, E in (("LOWER", El), ("UPPER", Eu)):
        t += f"*ELEMENT, TYPE=C3D10, ELSET={name}\n" + "".join(f"{e}, {', '.join(map(str, c))}\n" for e, c in E.items())
    t += f"*ELEMENT, TYPE={'SPRINGA' if nlgeom else 'SPRING2'}, ELSET=BOLT\n30001, {C}, {T}\n"
    t += "*NSET, NSET=HELD\n" + rows(held) + "*NSET, NSET=PULLED\n" + rows(pulled) + "*NSET, NSET=NLOWER\n" + rows(Xl) + "*NSET, NSET=NUPPER\n" + rows(Xu)
    t += f"*NSET, NSET=ALL\nNLOWER, NUPPER\n{H}, {T}, {C}, {P}\n" + f"*NSET, NSET=BN\n{C}, {T}\n"
    for (name, E, nu, alpha, curve), part in ((STEEL, "LOWER"), (ALU, "UPPER")):
        t += f"*MATERIAL, NAME={name}\n*ELASTIC\n{E}, {nu}\n*EXPANSION, ZERO={T0}\n{alpha}\n"
        t += "*PLASTIC\n" + "".join(f"{s}, {e}\n" for s, e in curve) if yields else ""
        t += f"*SOLID SECTION, ELSET={part}, MATERIAL={name}\n"
    t += "*SPRING, ELSET=BOLT\n" + ("" if nlgeom else "3, 3\n") + f"{k:.8e}\n"
    for d in (1, 2, 3):
        t += equation([(H, d, -1.0), *((n, d, a) for n, a in head.items())]) + equation([(T, d, -1.0), *((n, d, a) for n, a in nut.items())])
        t += equation([(C, d, 1.0), (H, d, -1.0)] + [(P, 1, -1.0)] * (d == 3))
    # The finer side follows; the friction slope lets the faces creep by mu p / slope before they slip, as in the app
    t += "*SURFACE, NAME=S, TYPE=ELEMENT\n" + "".join(f"{e}, S{f}\n" for e, f, _ in faces(Xu, Eu, THICK))
    t += "*SURFACE, NAME=M, TYPE=ELEMENT\n" + "".join(f"{e}, S{f}\n" for e, f, _ in faces(Xl, El, THICK))
    t += f"*SURFACE INTERACTION, NAME=SI\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n{K_CONTACT:.8e}\n" + (f"*FRICTION\n{mu}, {K_CONTACT / 10:.8e}\n" if mu else "")
    t += f"*CONTACT PAIR, INTERACTION=SI, TYPE={contact} TO SURFACE\nS, M\n"
    t += "*BOUNDARY\nHELD, 1, 3\n" + f"{P}, 2, 3\n" + f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL, {T0}\n"
    for i, s in enumerate([None, *steps]):
        t += "*STEP, INC=400" + ", NLGEOM" * nlgeom + f"\n*STATIC\n{dt}, 1., 1e-5, {dt}\n"
        if i == 1:
            t += f"*BOUNDARY, FIXED\n{P}, 1, 1\n"
        if s is None:
            t += f"*CLOAD, OP=NEW\n{P}, 1, {PRELOAD}\n"
        else:
            t += f"*TEMPERATURE\nNLOWER, {T0 + s['dT'][0]}\nNUPPER, {T0 + s['dT'][1]}\n"
            t += "*CLOAD, OP=NEW\n" + "".join(f"PULLED, {d + 1}, {f / len(pulled):.9g}\n" for d, f in enumerate(s["F"]) if f or d == 0)
        t += "*NODE FILE, FREQUENCY=1000\nU\n*EL FILE, FREQUENCY=1000\nS\n*END STEP\n"
    return t, dict(held=held, pulled=pulled, C=C)


HOT = {"dT": (60, 110), "F": (2500.0, 600.0, -250.0)}
BACK = {"dT": (0, 0), "F": (-1500.0, 0.0, 100.0)}  # cold again, pulled the other way


def solve(exe, deck, *args, **env):
    """The result file of a run as the app starts it, and the report it prints."""
    d = tempfile.mkdtemp(prefix="fastsolve-mp-")
    with open(os.path.join(d, "job.inp"), "w") as f:
        f.write(deck)
    want = ["reactions", "plastic_strain", "contact_pressure", "contact_force"]
    with open(os.path.join(d, "job.json"), "w") as f:
        json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "must": ["displacement", "stress"], "want": want, "threads": 6}, f)
    t0 = time.time()
    r = subprocess.run([os.path.abspath(exe), *args, "--tol", "1e-8", "--job", "job.json"], cwd=d, env={**os.environ, **env}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return read_res(os.path.join(d, "job.res")), r, time.time() - t0


@functools.lru_cache(None)
def both(nlgeom, contact, flush=False):
    """The deck solved by both programs: per step the differences and what the joint does."""
    n = 3 if nlgeom or flush else 2
    dt = 0.25 if contact == "SURFACE" else 0.025  # where CalculiX no longer depends on it
    deck, at = joint([HOT, BACK][:n - 1], nlgeom, dt=dt, contact=contact, **(dict(hole=HOLE, half=HALF) if flush else {}))
    ref = deck.replace("\nU\n", "\nU, RF\n").replace("\nS\n*END STEP", "\nS, PEEQ\n*CONTACT FILE, FREQUENCY=1000\nCDIS, CSTR\n*END STEP")
    t0 = time.time()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OMP_NUM_THREADS", "6")
        frd, _ = run_ccx(ref)
    t_ccx = time.time() - t0
    F, (R, _, t_fs) = read_frd(frd), solve(EXE, deck)
    vm = lambda s: np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) + 3 * (s[:, 3:] ** 2).sum(1))
    out = []
    for i in range(n):
        def pick(block, name):  # at the nodes of the plates: CalculiX also writes stresses at the ends of the spring
            ids, v = F[block][i]
            v = v[ids < 20000]
            ids = ids[ids < 20000]
            assert len(ids) > 1700
            return v, np.array([np.atleast_1d(R[name, i + 1, 0][n]) for n in ids.tolist()])
        (u, u1), (s, s1), (pe, pe1) = pick("DISP", "displacement"), pick("STRESS", "stress"), pick("PE", "plastic_strain")
        v, v1 = vm(s), vm(s1)
        rf = dict(zip(F["FORC"][i][0].tolist(), F["FORC"][i][1]))
        force = lambda r, nodes: np.sum([r[n] for n in nodes], 0)
        held, held1 = force(rf, at["held"]), force(R["reactions", i + 1, 0], at["held"])
        ids = F["STRESS"][i][0]
        aluminium = ids[ids < 20000] > 10000
        c = F["CONTACT"][i][1]
        carries = {n for n, p in zip(F["CONTACT"][i][0].tolist(), c[:, 3]) if abs(p) > 1e-9}, {n for n, p in R["contact_pressure", i + 1, 1].items() if n > 10000 and abs(p) > 1e-9}
        out.append(dict(u=np.abs(u1 - u).max() / np.abs(u).max(), vm_peak=abs(v1.max() - v.max()) / v.max(), vm_rms=np.sqrt(np.mean((v1 - v) ** 2)) / v.max(),
                        pe=(pe.max(), pe1.max()), vm_alu=(v[aluminium].max(), v1[aluminium].max()), bolt=(rf[at["C"]][2], R["reactions", i + 1, 0][at["C"]][2]),
                        held=(held, held1), slip=np.abs(c[:, 1:3]).max(), shut=(c[:, 3] > 0).mean(), touch=sum(R["contact_force", i + 1, 1].values()),
                        carry=len(carries[0]), others=len(carries[0] ^ carries[1])))
        print(f"{contact} nlgeom={nlgeom} flush={flush} step {i + 1}:", {k: np.round(x, 7).tolist() for k, x in out[-1].items()})
    print(f"ccx {t_ccx:.1f} s, fastsolve {t_fs:.2f} s")
    return out


def agree(steps, contact):
    # Both programs also give the same bolt force and the same force on the held side
    tol_u, tol_vm = (8e-3, 8e-3) if contact == "SURFACE" else (5e-3, 1e-3)
    for i, s in enumerate(steps):
        assert s["u"] < tol_u and s["vm_peak"] < tol_vm and s["vm_rms"] < tol_vm, (i + 1, s)
        assert s["bolt"][1] == pytest.approx(s["bolt"][0], rel=2e-3), (i + 1, s)
        assert np.abs(s["held"][1] - s["held"][0]).max() < 1e-3 * PRELOAD, (i + 1, s)


def works(steps):
    # The preload is there, the heat adds to it, the aluminium yields, the plates stay pressed together and slip in places
    clamp, hot = steps[:2]
    for k in (0, 1):  # CalculiX, fastsolve
        assert clamp["bolt"][k] == pytest.approx(PRELOAD, rel=1e-3)
        assert hot["bolt"][k] > 1.2 * PRELOAD
        assert hot["vm_alu"][k] > ALU[4][0][0] and hot["pe"][k] > 5e-3 and hot["pe"][k] > 10 * clamp["pe"][k]
    for s in steps:
        assert 0 < s["shut"] < 1 and abs(s["touch"][2]) > 0.5 * PRELOAD, s
    assert hot["slip"] > 0.02 and np.hypot(*hot["touch"][:2]) > 1000, hot  # and friction carries the side load over


@pytest.mark.parametrize("contact", ["SURFACE", "NODE"])
def test_bolt_friction_heat_and_yielding_with_small_strains(contact):
    steps = both(False, contact)
    agree(steps, contact)
    works(steps)


@pytest.mark.parametrize("contact", ["SURFACE", "NODE"])
def test_bolt_friction_heat_and_yielding_with_large_deflection(contact):
    steps = both(True, contact)[:2]
    agree(steps, contact)
    works(steps)


@pytest.mark.parametrize("contact", ["SURFACE", "NODE"])
def test_cooled_and_pulled_back(contact):
    steps = both(True, contact)
    agree(steps, contact)
    works(steps)
    hot, back = steps[1:]
    for k in (0, 1):
        assert back["pe"][k] == pytest.approx(hot["pe"][k], rel=1e-3)  # it unloads elastically
        assert 0.3 * PRELOAD < back["bolt"][k] < 0.95 * PRELOAD  # what yielded is missing in the preload
    assert hot["touch"][0] * back["touch"][0] < 0  # friction turned round


@pytest.mark.parametrize("nlgeom", [False, True], ids=["small_strain", "nlgeom"])
def test_flush_edges_node_to_surface(nlgeom):
    # Every node that carries in CalculiX carries in fastsolve and no other does, at the rim and where the plates begin to gape
    steps = both(nlgeom, "NODE", flush=True)
    assert [s["others"] for s in steps] == [0, 0, 0], steps
    assert all(s["carry"] > 100 for s in steps)
    agree(steps, "NODE")
    works(steps)


@pytest.mark.skipif(not os.path.exists(OCL), reason="no OpenCL build of fastsolve")
@pytest.mark.parametrize("least", [None, "0"], ids=["as_shipped", "no_least_size"])
def test_gpu_program_gives_the_cpu_result(least):
    # The equations of the bolt keep this deck on the processor whatever its size; test_multiphysics_stress.py has decks that the card solves
    deck, _ = joint([HOT, BACK], True)
    env = {"FS_NL_GPU": "1", **({"FS_NL_GPU_MIN": least, "FS_NL_GPU_MIN_CONTACT": least} if least else {})}
    cpu, gpu = solve(EXE, deck)[0], solve(OCL, deck, "--backend", "ocl", **env)[0]
    assert set(cpu) == set(gpu)
    for step in (1, 2, 3):
        for name in ("displacement", "stress"):
            a, b = (np.array([r[name, step, 0][n] for n in cpu[name, step, 0]]) for r in (cpu, gpu))
            err = np.abs(a - b).max() / np.abs(a).max()
            print(least, step, name, err)
            assert err < 1e-6, (step, name, err)


@pytest.mark.parametrize("nlgeom", [False, True], ids=["small_strain", "nlgeom"])
@pytest.mark.parametrize("mode", ["auto", "force"])
def test_app_keeps_the_joint_on_the_processor(tmp_path, monkeypatch, nlgeom, mode):
    monkeypatch.syspath_prepend(APP)
    import solvers
    (tmp_path / "job.inp").write_text(joint([HOT, BACK], nlgeom)[0])
    monkeypatch.setenv("RATCHET_GPU", mode)
    monkeypatch.setitem(solvers._REST, "until", 0.0)
    words = solvers.deck_words(tmp_path / "job.inp")
    monkeypatch.setattr(solvers, "gpu_of", lambda s: ("GPU", None))
    class Cpu:
        gpu_note = None
    s = Cpu()
    s.words = {"static"}
    if mode == "force":
        assert solvers.routed(s, 10 ** 6) == "GPU"  # a plain deck does go there
    s.words = words
    assert {"contact_pair", "plastic", "expansion"} <= set(words)
    assert solvers.routed(s, 10 ** 6) is s
